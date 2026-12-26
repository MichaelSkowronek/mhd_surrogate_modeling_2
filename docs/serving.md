# Serving and deployment

Promotion, the forecast API, serve parity, the image, Kubernetes, continuous
deployment and monitoring.

## Serving

The canonical model is served from the MLflow Model Registry on the tracking
server (see [Tracking stack](infrastructure.md#tracking-stack)), not from
the experiment store it was trained in, by a FastAPI service that streams
forecasts, deployed to a local Kubernetes cluster that Argo CD keeps in the
state `main` describes, and monitored by Prometheus and Grafana.

### Promotion

```bash
docker compose up -d                  # the tracking server holding the registry
uv run dvc repro                      # in the pull request: train, evaluate, gate
git commit dvc.lock models/ ...
uv run scripts/serving/promote.py     # register the gated checkpoint, pin it
git commit deploy/k8s/overlays/kind/kustomization.yaml
```

Making a model canonical and deploying it is one pull request: the one
that switches the canonical model or retrains it also promotes and pins it.
`scripts/serving/promote.py` puts the DVC pipeline's gated checkpoint
(`models/latent_flow/model`) into the registered model `mhd-surrogate` on the
tracking server as a new version (`src/mhd_surrogate/serving/promotion.py`)
and pins that version, together with the checkpoint's hash as `dvc.lock`
records it, in the overlay Argo CD deploys. It refuses anything but the
gated checkpoint:

- the pipeline up to the `gate` stage is up to date (`dvc status --with-deps
  gate` is empty), so the checkpoint, its scores and the gate's verdict on
  disk are the ones `dvc.lock` records, and the gate ran on that checkpoint;
- `dvc.lock`, `metrics.json` and `gate.json` are committed (the promotion
  run is tagged with the commit and its tree: on a pull request the head
  commit, whose tree is the one the squash commit on `main` gets);
- the gate passed.

**Why in the same pull request.** The server loads the checkpoint with the
image's code, and every merge deploys a new image. The gate checked one
pair, a checkpoint and the code at that commit (`test_dvc_lock.py` makes a
change to the canonical model's code retrain and re-gate it in the same
pull request). Promoting later, from `main`, left a window in which the
cluster ran the new code with the previous checkpoint, a pair nothing had
checked. Now CI checks that the pinned checkpoint is `dvc.lock`'s
(`test_the_deployed_overlay_pins_the_checkpoint_this_commit_gated`), so a
pull request that changes the canonical checkpoint can't merge without
pinning a registered version of exactly it, and the fetch refuses a version
not tagged with the pinned hash (`checkpoint_dvc_md5`). A retrain that
reproduces the checkpoint bit for bit (the stages run with deterministic
ops) changes neither the hash nor the pin.

**`champion` names what serves.** Promotion doesn't move the alias: the
deployment's post-sync check does, once it has verified the version serving
(see [Continuous deployment](#continuous-deployment)). A version registered
by a pull request that never merged is never pinned and never gets the
alias.

It also attaches the training data's normalization statistics to the
version (`reference_stats`), the reference the server measures input drift
against (see [Monitoring](#monitoring)).

**Why a second store.** The experiment store (the local sqlite one) holds
every sweep's runs and models; the registry holds only what was promoted, on
the stack built to be shared (Postgres, S3 artifacts, an HTTP API a cluster
can reach) -- separate experiment and production registries, the "deploy
models" pattern. Open-source MLflow can't copy a model version between
stores (`copy_model_version` stays within one registry), so promotion copies
the logged model itself: it finds the experiment store's logged model
holding the checkpoint by content hash (`checkpoint_sha256`, which every
training run tags, see [Experiment tracking
(MLflow)](training.md#experiment-tracking-mlflow)), downloads it, hashes the
checkpoint again and uploads it as a new logged model on the server. Only
the identity fields of its MLmodel (model id, run id, artifact location) are
rewritten to the copy's; the checkpoint, the code, the pinned requirements
and the signature are the source's, byte for byte. The registry serves the
artifact that was trained and gated, not a rebuild of it.

**Lineage.** The copy is logged by a run in the server's
`mhd-surrogate-promotions` experiment. The copy and its registered version
are tagged with where it came from (`promoted_from.tracking_uri`,
`promoted_from.model_id`, `promoted_from.run_id` -- the training run in the
experiment store); the run's params are the data version
(`data_version.*`, from `dvc.lock`), its artifacts the files that justified
the promotion (`dvc.lock`, `metrics.json`, `gate.json`), and the validation
and gate scores are metrics linked to the copy, so its model page shows what
it scored.

Promoting a checkpoint that is registered already (same `checkpoint_sha256`)
copies nothing: it keeps its version, and only the tags are refreshed.
Promoting takes seconds (~9 for Hankel DMD's 865 MB). A smoke run passes
`--no-pin` with a dated registered model and experiment (`--name
smoke-mhd-surrogate-<date> --experiment smoke-tests-<date>`), deleted
afterwards like any smoke run.

### Forecast API

```bash
docker compose --profile serve up -d       # fetch @champion, serve it on localhost:8000
curl -s localhost:8000/v1/model            # what is served
JAX_PLATFORMS=cpu uv run scripts/serving/check_parity.py   # served == offline forecast
```

A FastAPI service (`src/mhd_surrogate/serving/app.py`):

| Endpoint | |
|---|---|
| `POST /v1/forecast?n_steps=837&members=2&block_steps=100` | body: the context as `.npy` (`application/x-npy`), float32 frames in raw units; response: the forecast streamed as `.npy` records (`application/x-npy-stream`); `seeds=4&seeds=9` instead of `members` chooses the members' seeds |
| `GET /v1/model` | what is served: registered name and version, logged model, checkpoint hash, `window`, frame shape, whether it's stochastic, training and image commits, the request limits |
| `GET /healthz` | liveness |
| `GET /metrics` | Prometheus metrics (see [Monitoring](#monitoring)) |

```python
from mhd_surrogate.serving.client import ForecastClient

client = ForecastClient("http://localhost:8000")
forecast = client.forecast(context, n_steps=837)  # one member
forecast.frames  # (1, 837, C, Nx, Ny)
forecast.seeds  # [its seed], derived from the context
```

- **Arrays as `.npy`, streamed.** A frame is 2x1151x127 float32 (1.17 MB),
  an 837-step forecast ~1 GB. JSON (or base64) would inflate that and hold
  the whole forecast in one document -- which is also why this isn't `mlflow
  models serve`, whose `/invocations` takes and returns JSON without
  streaming. The request body is one `.npy` record, the response a stream of
  them (`serving/stream.py`): the forecast's blocks as `rollout_blocks`
  produces them, member after member, so the server holds one block (100
  frames, ~117 MB, by default), and a model's streamed forecast is the one
  it is scored on. The headers give the members and their seeds, steps and
  block size (`X-Members`, `X-Seeds`, `X-Steps`, `X-Block-Steps`) and the
  model version. NumPy reads the stream record by record;
  `serving/client.py`'s `ForecastClient` does, and raises if a stream ends
  before every frame arrived (the status is already 200 when a forecast
  fails mid-stream).
- **Validated input.** pydantic validates the parameters
  (`serving/schemas.py`), and the context is checked against the served
  model: float32, frames of its signature's shape, at least `window` of
  them (extra leading frames are ignored, as under the forecast protocol),
  at most 80 (the protocol's context length), finite. A refusal says why
  (400, 413, 415, 422). `.npy` records holding pickles are refused both ways.
- **The gate sets the horizon.** `max_steps` is the length of the pooled
  rollouts the model's gate judged (`gate.rollout_steps`, which promotion
  logs on the model; 3000): the service doesn't forecast further than the
  gate looked. Within it, how often a forecast stays usable is the gate's
  to say (at least 80% of those rollouts), and a blow-up in service fires
  `ForecastBlowUp` ([Monitoring](#monitoring)). Until 2026-12-18 it was
  their median stable steps, which reads like a measured horizon but is
  the rollouts' length for any model that passes (at least 80% of them
  stable over all of it); a low quantile instead would add a stability
  number no decision rests on. `MHD_SERVE_MAX_STEPS` overrides it, and is
  required for a model that was never gated.
- **Ensembles.** `seeds` are a stochastic model's members
  (`evaluation/protocol.py`'s `ensemble_size`); a deterministic model
  forecasts one member whatever the seeds, and says so (`X-Members: 1`).
- **Seeds from the context** (2026-12-01). A request without `seeds` gets
  `members` (1 by default) seeds derived from its context: consecutive
  32-bit seeds from the SHA-256 of the frames the model sees, its last
  `window` (`schemas.context_seeds`), returned as `X-Seeds` (the client's
  `Forecast.seeds`). A step's noise comes from the seed and the step's
  index, so the old default, seed 0 for every request, replayed one noise
  sequence from every context, and failures follow the seed: flow matching
  run 1's seed 0 blew up within 3000 steps from 10 of 16 starts, twice
  the average seed's rate. Derived from the context, every context draws
  its own noise, as the final scoring's pooled rollouts sample it (each
  start its own seeds), so a default forecast is the average draw the
  gate measured; and the same context still gets the same forecast, which
  `X-Seeds` as `seeds` reproduces. A client choosing its own seeds gets
  them as given; one seed reused for every context replays one noise sequence.
  With the canonical model such forecasts also run into each other: from the 31
  validation starts with one seed, two of them are 0.7 std apart after 100
  steps, 0.25 after 500 and 0.1 after 1000, where with seeds of their own they
  stay 1.2-1.5 apart. So starts are compared with seeds of their own, which a
  request without seeds gives them. Serve parity (`serve_parity`,
  `check_parity.py`) asks for seed 0 explicitly, the protocol's member it
  compares with.
- **One forecast at a time per pod.** A forecast keeps every core busy, so
  a server runs `MHD_SERVE_MAX_INFLIGHT` (1) at a time and answers more with
  503 and `Retry-After`; it scales by replicas, each one uvicorn worker (a
  worker holds the model). Forecasts run in a worker thread, so `/healthz`
  answers within milliseconds during one.
- **Fetched, not looked up.** The server never talks to the registry.
  `scripts/serving/fetch_model.py` (`serving/fetch.py`) resolves the model
  URI (a version, an alias or a logged model), downloads the logged model,
  checks its checkpoint against the version's `checkpoint_sha256` and
  records what it is (`serving.json`); the server only loads that
  directory, so it needs no registry credentials and serves the version it
  started with. In Kubernetes that's an init container, in compose the
  one-shot `serve-fetch` service before `serve`. The model is loaded before
  the server listens, so a server that answers `/healthz` is ready.
- **The image's code loads the model.** The checkpoint is loaded with the
  image's `models/registry.py`, not `mlflow.pyfunc.load_model`: a pyfunc's
  `code_paths` copy of the package only goes on `sys.path`, behind the
  `mhd_surrogate` the process has imported already, so it would never take
  effect (checked in MLflow 3.16). The image must therefore read the served
  checkpoint's format; `/v1/model` shows both commits.

Measured on this machine's CPU with the canonical flow matching
(2026-12-25):

- A step takes 42 ms, a 3000-step forecast (3.5 GB) 2.1 min, its first
  100-step block 5 s; `/healthz` answers within 0.07 s meanwhile. Hankel
  DMD, a matrix product a block, took 11 s for the 3000 steps.
- A request's members are forecast one after another, and others get 503
  until it ends, so the deployment limits members times steps
  (`MHD_SERVE_MAX_TOTAL_STEPS`) to 12,000, about 8.5 min: 4 members of 3000
  steps, or all 16 a request may have of 750. Without it 16 of 3000 would
  take 34 min. A limit on the members alone, 4 (#151), also refused the
  ensemble the skill scores describe, 8 members of 237 steps, which takes 80
  s. A client that wants more sends several requests with seeds of its own
  (without seeds the same context gets the same members again). One that
  gives up frees the pod within a block (4 s).
- The server is ready 4-6 s after it starts and holds 1.9 GiB. It peaks at
  2.6 GiB streaming 100-step blocks and at 3.7 GiB in the largest a request
  may ask for (500 steps).
- Its 3000-step forecast from the validation context equals the GPU's
  one-call forecast to 6.2e-6 of the truth's standard deviation: rounding,
  the device's and that of decoding it in blocks ([Serve
  parity](#serve-parity)). (Hankel DMD's equalled the host's to 5.2e-6,
  through the kind cluster's service too.)

### Serve parity

The server loads the checkpoint with the image's code, so the gate, which
checked the checkpoint with the training code, says nothing about the
serving code: a change to the app, the stream or the client could serve
another forecast than the model's while every check so far passed (CI's
smoke deploy serves a toy model; the post-sync check only that the forecast
is finite and shaped right). The DVC stage `serve_parity` checks it against
the real model instead (`src/mhd_surrogate/serving/parity.py`): it serves
the canonical checkpoint's forecast from the validation dataset's context
through the service in process -- the app with the deployment's defaults,
the `.npy` stream, the client reading it back -- for every step a request
may ask for, the gate's 3000 (`evaluation.rollouts.steps`; the service's
limit is the length of the rollouts the gate judged), and compares it,
block by block as it streams, with the model's forecast of those steps in
one call, seed 0 (`parity.offline_forecast`): the forecast its streamed
ones must equal, the served one and the gate's first pooled rollout, from
the same context with seed 0
([Pooled rollouts](evaluation.md#pooled-rollouts)). Until 2026-12-08
it compared the 837 steps the validation truth covers, so the last 2163
steps a request may ask for went unchecked.

- **The serving code is a dependency.** The stage's deps are what it runs
  (all of `serving/`, plus what it imports; checked like the other stages'
  by `tests/training/test_dvc_train_stage.py`), so a pull request that
  changes them leaves the stage stale until `dvc repro serve_parity` (about 5
  min) re-runs it, which CI's `dvc.lock` check enforces, and the committed
  verdict must say `passed` (`tests/data/test_dvc_lock.py`). The serving code
  is checked against the canonical model before it merges.
- **On the CPU**, as the deployed pod forecasts (`JAX_PLATFORMS=cpu` in the
  stage's command), where it is deterministic too: a re-run writes the
  same bytes.
- **The tolerance** is 1e-4 of the truth's standard deviation, anywhere in
  the forecast (`configs/serving/default.yaml`, `parity_tolerance`): over
  ten times the 8.7e-6 by which the canonical flow matching's forecast in
  the service's 100-step blocks rounds differently from one call, and about
  20 times Hankel DMD's 5.2e-6, which set it. Each block's matrix product
  has another row count, and the rounding doesn't compound: flow matching
  feeds nothing back from the frames it decodes, and Hankel DMD computes
  every frame from the starting state. So a change to the block arithmetic
  passes and a change in what is served doesn't. Measured: a serving change
  that scales every frame by 1.001 fails it at 3.9e-3.
- **Memory.** The one-call forecast is held whole (3.5 GB for 3000
  steps, more with its temporaries), and the in-process transport
  (FastAPI's `TestClient`) hands the served response over only once it is
  complete (3.5 GB more). The stage peaks at 13.6 GB.
- **A neural model's state matches exactly.** Its rollout can be chaotic,
  so a rounding difference at a block boundary could grow over the
  forecast's thousands of steps, but there is none: its `predict_blocks`
  hands the next block its state as it is (the U-Net the window as the
  network sees it, a latent model its latents), and on the CPU a step's
  result doesn't depend on the block length. Measured: the U-Net baseline's
  frames differ by exactly 0 over the 837 steps the check then covered, and
  flow matching's latents are the same bits, its frames differing by their
  decoding alone (above). A neural model that fails the stage serves another
  forecast for real (one restarted from its own output frames at every
  boundary would, late in a long forecast), to fix in its `predict_blocks`,
  not by loosening the tolerance.
- **Where a model is served decides where the stage runs.** The U-Net takes
  about 2.9 s a step on the CPU, 2.4 h for 3000 steps, too slow to serve
  there; flow matching takes 42 ms and is. On a GPU, which compiles each
  block length separately and doesn't reproduce bits across compiles, exact
  parity would have to be measured again.

It replaced a different design: storing a reference forecast with each
registered version and checking it when a pod starts. That would have
caught a bad pair only after the merge, on a 20-step sample, at the cost of
extra artifacts per version and a check at every start; the stage catches
it before the merge, on the whole forecast, with the machinery that already
guards the model.

### Image publishing

The serving image is the Dockerfile's `runtime` target without the extras
(no Ray, no tracking-server drivers: 1.9 GB instead of 2.3 GB), published
to GitHub's container registry as
`ghcr.io/michaelskowronek/mhd-surrogate-serve:<tag>` by the `docker`
workflow. The repository is public and so is the image, so a cluster pulls
it without credentials.

**Tagged by content, pushed before the merge.** The tag is a hash of the
image's inputs (`scripts/serving/image_tag.py`): the files the Dockerfile
copies into it (`src/`, `scripts/`, `configs/`, `pyproject.toml`,
`uv.lock`; a test checks the list against the Dockerfile), the
Dockerfile and `.dockerignore`, and the build arguments that change what's
in it, all as git's index has them. Not a commit hash, which covers the
whole tree and exists only once the commit does: the content hash is known
while the change is made, so the deployment can pin it in the same pull
request, and it is the same for the pull request's head and the squash
commit that lands on `main` (branch protection makes them the same tree).
The workflow pushes the image under it on the pull request, before the
merge, so by the time `main` changes, the image the deployment names exists
and is the one CI built from that code -- the tested artifact, not a
rebuild after the merge. A tag is never overwritten: if it exists, the
inputs are the same and the build is skipped. That also keeps a tag's image
fixed although the base image (`python:3.14-slim`) floats. The image is
labeled with the pull request's head commit (`MHD_GIT_COMMIT`, which
`/v1/model` reports as `image_commit`), a commit of the same tree as the one
on `main`. `README.md` is deliberately not an input: `pyproject.toml`
declares no readme, which would copy the README into the package's
metadata and so into the image. A pull request that only changes the
README keeps the tag: no new image is pushed, and Argo CD has nothing to
roll out. Pull requests from forks don't push: they get no token that can.

### Kubernetes

```bash
deploy/install-tools.sh          # kind, kubectl, helm, kubeconform, argocd, promtool, amtool: pinned, checksummed
docker compose up -d             # the tracking server the cluster fetches models from
deploy/kind/create-cluster.sh    # the kind cluster `mhd`
deploy/argocd/bootstrap.sh       # Argo CD; from then on the cluster follows main
curl -s localhost:8080/v1/model  # the forecast service (Argo CD's UI: localhost:8081)
```

A local cluster (kind, Kubernetes 1.37, one node) runs the forecast service
as a production cluster would, and Argo CD keeps it in the state `main`
describes (see [Continuous deployment](#continuous-deployment)).

**Manifests** (`deploy/k8s/`, Kustomize). `base/` is the service, free of
anything environment-specific: namespace `mhd-serving`, Deployment,
Service; `smoke-check/` the post-sync check (see [Continuous
deployment](#continuous-deployment)).
The overlays pin what varies: `overlays/kind/` is the deployed one,
`overlays/ci/` CI's smoke deploy, built on it. Kustomize rather than a Helm
chart: one service in two environments is a few patches on plain YAML, and a
chart would add a templating language with nothing to template; Helm earns
its keep for third-party charts (the monitoring stack). `deploy/validate.sh`
checks every rendered manifest against the Kubernetes 1.37 API (kubeconform,
strict: an unknown field is an error), in CI too.

**The pod.**
- An init container (`scripts/serving/fetch_model.py`) fetches the pinned
  registry version into an emptyDir and checks its checkpoint hash; the
  server container loads it from there, so only the init container talks to
  the registry. A restarted container finds the model in place; a new pod
  fetches it again.
- A startup probe covers the model load (up to 5 minutes), readiness and
  liveness probe `/healthz`, which answers during a forecast.
- One forecast at a time per pod (see [Forecast API](#forecast-api)), so it
  scales by replicas. Requests 2 CPUs and 3 GiB, a 5 GiB memory limit (the
  largest request peaks at 3.7), no CPU limit: a forecast uses every core it
  gets, and a limit would only throttle it.
- A rollout starts the new pod before the old one goes
  (`maxUnavailable: 0`), so the service answers throughout, and a new pod
  that can't fetch its model (the tracking stack is down) leaves the old one
  serving. The old one gets 10 minutes to finish the forecast it is
  streaming (`terminationGracePeriodSeconds`), enough for the longest a
  request may ask for; Kubernetes' default of 30 s would cut one of 3000
  steps.
- Non-root, a read-only root filesystem (`/tmp` and the JAX cache are
  emptyDirs), no capabilities, the runtime's default seccomp profile.

**Three pins, all in git.** The kind overlay pins
- the image tag: the content hash of the image's inputs (see [Image
  publishing](#image-publishing)), which the pre-commit hook
  `serving-image-pin` writes and a test checks
  (`test_the_deployed_overlay_pins_the_image_built_from_this_commit`), so a
  commit's overlay names the image CI built from that commit's code;
- the model version, `models:/mhd-surrogate/1`, not the alias: pods that
  resolve `@champion` as they start would serve two versions once the alias
  moves, a deployment change nobody reviewed. Through `configMapGenerator`,
  a new version is a ConfigMap with a new name, which changes the Deployment
  and so rolls it;
- next to it, the checkpoint's hash as `dvc.lock` records it
  (`MHD_MODEL_CHECKPOINT_MD5`): CI checks it is this commit's canonical
  checkpoint and the init container that the registry's version is tagged
  with it (see [Promotion](#promotion)).

**Reaching the tracking server.** The registry runs on the host (the compose
stack, port 5000). kind's node is a container on a Docker network whose
gateway is the host, so `create-cluster.sh` creates that network itself,
with a fixed subnet (172.30.0.0/16; kind uses an existing `kind` network as
it is), and the overlay maps `mlflow` to the gateway with `hostAliases` --
`mlflow:5000` being a host the server's `--allowed-hosts` already accepts.
A selector-less Service with an EndpointSlice would be the textbook way, but
Argo CD doesn't sync EndpointSlices (they're on its default exclusion
list). With the tracking stack in the cluster, its Service would replace
this.

**No Ingress.** kind maps the NodePorts to localhost (8080: the service,
8081: Argo CD, 8082: Grafana). ingress-nginx, the usual local ingress
controller, was retired in March 2026, and a Gateway API controller would
route a single service on a single machine.

**Image cleanup.** Every deployment of a new image leaves the old one on
the node (~1.3 GB unpacked), and kind turns the kubelet's cleanup off
(`imageGCHighThresholdPercent: 100`: the threshold would measure the host's
disk). After two months, 49 unused serving images took 62 GB.
`deploy/kind/cluster.yaml` therefore sets `imageMaximumGCAge: 2h`: an image
no pod has used for two hours is deleted, however full the disk is.
- Two hours, because the kubelet counts from its own start and this machine
  is shut down daily: of its last 39 sessions (median 4.7 h), 28 were long
  enough for a limit of 2 h, 9 for 6 h and 1 for 12 h.
- A rollback to a deleted image pulls it from GHCR again.
- Only a new cluster reads `cluster.yaml`. A running one gets the setting
  without being recreated, and its pods keep running:

```bash
docker exec mhd-control-plane sed -i 's/^imageMaximumGCAge: .*/imageMaximumGCAge: 2h0m0s/' /var/lib/kubelet/config.yaml
docker exec mhd-control-plane systemctl restart kubelet
```

Measured with Hankel DMD: the kind overlay rolls out in ~11 s (fetching the
865 MB model from the compose stack and loading it); the smoke check and the
parity check (5e-6, as under compose) pass against `localhost:8080`.

### Continuous deployment

Argo CD (`deploy/argocd/`) runs in the cluster and pulls: it polls the
repository (every 3 minutes) and makes the cluster match `main`. Pushing
from GitHub Actions can't work here -- GitHub's runners can't reach a
cluster on this machine -- and pulling is the better design anyway: no
cluster credentials in CI, and a change made in the cluster by hand is
reverted (`selfHeal`).

- **App of apps.** `bootstrap.sh` installs Argo CD
  (`deploy/argocd/install`: the upstream v3.5.6 manifest, plain HTTP on
  localhost) and applies a single Application, `root`, whose manifests are
  the other Applications (`deploy/argocd/apps/`): `serving`, the kind
  overlay, and `argocd`, Argo CD's own installation, so upgrading it is a
  pull request too (never pruned: a broken render mustn't delete Argo CD).
  Two commands rebuild the cluster from git.
- **A rollout is a merged pull request.** Code: changing an image input
  re-pins the image tag (the pre-commit hook); on the pull request, CI
  builds and pushes that image and deploys it with the CI overlay to a
  throwaway kind cluster (`deploy-smoke` in the `docker` workflow: a
  throwaway tracking server with a tiny model,
  `scripts/serving/smoke_model.py`, then `scripts/serving/smoke_check.py`
  through the NodePort), and only then can it merge; Argo CD then rolls out
  that very image. Model: the pull request that makes a model canonical or
  retrains it runs `promote.py`, which registers the gated checkpoint and
  pins its version and hash in the kind overlay (see
  [Promotion](#promotion)); merging it deploys the new code and the
  checkpoint it gated together. Rollback is `git revert`.
- **Checked after every sync.** A PostSync hook (`deploy/k8s/smoke-check`, a
  Job running `scripts/serving/smoke_check.py` in the cluster) checks the
  service as deployed: it answers, serves the version the overlay pins
  (`--expect-model-uri=$(MHD_MODEL_URI)`, from the same ConfigMap the pod
  fetched with) and forecasts. Then it points the registry's `champion`
  alias at that version, so `@champion` always names the version verified in
  service (for anyone reading the registry: notebooks, the compose `serve`
  service). A failed check fails the sync in Argo CD and leaves the alias
  where it was; it doesn't roll back (Argo CD doesn't), a `git revert` does.
  It lives apart from `base/` because the base's labels go into selectors,
  which a Job's must not have, and its pod mustn't carry the server's
  labels, or the Service would route requests to it. CI applies it too,
  without Argo CD, where it runs once.
- **What runs is what git says.** Every deployed image and model version is
  a line in `main`'s history, and Argo CD shows whether the cluster matches
  it.
- **Limits.** The cluster is this machine's, so deploys converge only while
  it runs; pointed at a real cluster, the same Applications would change only
  in how pods reach the tracking server.

### Monitoring

```bash
open http://localhost:8082        # Grafana: "MHD surrogate: forecast service", user admin, password:
kubectl -n monitoring get secret monitoring-grafana -o jsonpath='{.data.admin-password}' | base64 -d
kubectl -n monitoring port-forward svc/monitoring-kube-prometheus-prometheus 9090   # Prometheus
curl -s localhost:8080/metrics    # what the service exposes
install -D -m 600 /dev/null ~/.config/mhd-surrogate/smtp-password   # paste a Gmail app password into it
deploy/argocd/smtp-secret.sh      # Alertmanager's SMTP password, from that file (bootstrap.sh runs it too)
kubectl -n monitoring exec alertmanager-monitoring-kube-prometheus-alertmanager-0 -c alertmanager -- \
  amtool alert add TestEmail team=mhd-surrogate --end="$(date -u -d '+5 min' +%FT%TZ)" \
  --alertmanager.url=http://localhost:9093   # a test email
```

The service exposes Prometheus metrics at `/metrics`
(`src/mhd_surrogate/serving/metrics.py`); the cluster runs
kube-prometheus-stack (Prometheus, Grafana, Alertmanager and the Prometheus
operator), an Argo CD Application from the chart's Helm repository, pinned
(`deploy/argocd/apps/monitoring.yaml`). The service brings what monitoring
needs from it itself (`deploy/k8s/monitoring`): a ServiceMonitor, so
Prometheus scrapes it every 15 s, and its Grafana dashboard, JSON in git
(`dashboards/forecast-service.json`) that Grafana's sidecar loads from a
labeled ConfigMap.

- **Service.** Requests by route, method and status
  (`mhd_serve_requests_total`; the matched route's template, so the label
  set stays bounded; not called `endpoint`, the label the Prometheus
  operator gives every scraped series), time to a response's start,
  forecasts in flight, their duration and frames, forecasts that failed
  after their response started, and which model is served
  (`mhd_model_info`). Counted by a plain ASGI middleware: Starlette's
  `BaseHTTPMiddleware` would pass every streamed forecast chunk through a
  queue of its own.
- **Model, by proxy.** A served forecast has no truth to be scored against,
  so two proxies stand in, with what they measure on known data:
  - *Input drift*: each context's per-channel mean and standard deviation,
    in units of the training data's (`mhd_context_mean_shift`,
    `mhd_context_std_ratio`), the training set's normalization statistics,
    which promotion attaches to the registered version (`reference_stats`)
    and fetch hands the server. Every 8-frame window (the canonical
    model's) of the training and validation datasets stays within +-0.03
    training stds of the mean (-0.024 to +0.023) and at 0.78-1.22 times
    the std; a channel's 5th and 95th percentiles over those windows, which
    the alerts read, are within +-0.018 and 0.88-1.12. (Hankel DMD's
    4-frame windows: +-0.03 and 0.78-1.24, percentiles +-0.019 and
    0.88-1.12.)
  - *Forecast energy*: each streamed block's mean kinetic energy over the
    context's (`mhd_forecast_energy_ratio`), the quantity the selection
    rule's stability check bounds. A request's context may end anywhere,
    so the basis is measured from many starts: the real flow's 100-step
    blocks stay at 0.97-1.05 times their context's from every frame of the
    validation dataset and 0.91-1.07 from every frame of the training
    datasets; the canonical model's 62 pooled rollouts, 3000 steps from the
    selection rule's 31 validation starts, at 0.81-1.55 (4.7% of their
    blocks above 1.25, one rollout above 1.5), each one's median block at
    0.91-1.14. A blow-up grows it. (Hankel DMD's forecasts damped to ~0.7
    and never exceeded 0.93.)
  - *Probes stay out.* Synthetic requests -- the post-sync smoke check, any
    `ForecastClient(...).forecast(..., probe=True)` -- carry an `X-Probe`
    header: they count as service traffic but not in the two proxies,
    since their made-up contexts would read as drift (the smoke check's
    random frames did, at 2.4 times the training std of `u_y`, until it
    was marked).
- **Alerts** (`deploy/k8s/monitoring/alerts.yaml`, a PrometheusRule). The
  model alerts' thresholds are a decision of the same kind as the selection
  rule's guardrails, set on the measured basis above:

  | Alert | Fires when | Basis |
  |---|---|---|
  | `ForecastServiceDown` (critical) | no server answered a scrape for 5 min | |
  | `ForecastsFailing` | a forecast failed mid-stream within 15 min | |
  | `ForecastServiceSaturated` | over 20% of forecast requests got 503 in 15 min | one forecast per pod: add replicas |
  | `ForecastBlowUp` (critical) | a block had over 2x its context's energy in 15 min | the stability check's 2x; real flows <= 1.07x (every start), the canonical model <= 1.55x (62 rollouts) |
  | `ForecastCollapse` | the median block energy fell below 0.5x the context's in 1 h | the canonical model's median block 0.91-1.14x (62 rollouts), real flows >= 0.91x (every start) |
  | `ForecastInputDrift` | a channel's 5th/95th percentile mean shift beyond +-0.1 training stds in 1 h | train and val windows within +-0.03 (5th/95th percentiles +-0.018) |
  | `ForecastInputScaleDrift` | a channel's 5th/95th percentile std ratio outside 0.7-1.5 in 1 h | train and val windows at 0.78-1.22 (5th/95th percentiles 0.88-1.12) |

  The switch to flow matching (2026-12-25) re-measured the basis and left
  every threshold where it was.

  `tests/serving/test_alert_rules.py` runs promtool's rule unit tests on
  synthetic series of the server's own metrics -- its buckets, its label
  formatting -- so each alert is checked to fire when it should and to stay
  quiet otherwise (a threshold moved from 2x to 3x fails it); CI installs
  promtool, of the Prometheus version the stack runs. Live, on the cluster,
  Prometheus loads all seven, healthy and quiet under real validation
  traffic.
- **Notifications.** Alertmanager mails the service's alerts through
  Gmail's SMTP server: every rule carries `team: mhd-surrogate`, the one
  route to the `email` receiver (`deploy/argocd/apps/monitoring.yaml`),
  grouped by alert, sent again every 12 h while it fires and once more when
  it resolves. The chart's own alerts reach no receiver: kind trips several
  of them (`KubePodNotReady` for its static control-plane pods after a
  restart), and an outage of the service is `ForecastServiceDown`'s. The
  SMTP password, a Gmail app password, is the one Secret not in git
  (`alertmanager-smtp`, created by `deploy/argocd/smtp-secret.sh` from
  `~/.config/mhd-surrogate/smtp-password`; `bootstrap.sh` runs it, so a
  rebuilt cluster has it again). Sealed Secrets or External Secrets would
  keep it in git encrypted, but their key would be one more secret outside
  git for every rebuilt cluster to restore: worth it for several secrets,
  not for one. `tests/serving/test_alert_routing.py` checks the config with
  amtool: every rule reaches email, the chart's alerts don't, and the
  password is read from the mounted Secret, never written inline.
- **kind specifics.** The chart's scrapes of etcd, the controller manager,
  the scheduler and kube-proxy are off: kind runs those bound to localhost,
  where Prometheus can't reach them, and they would only fail. Prometheus
  keeps 7 days in an emptyDir (gone with the pod). Grafana's NodePort is
  mapped to localhost:8082 (`deploy/kind/cluster.yaml`; a cluster created
  before that mapping needs recreating: `kind delete cluster --name mhd`,
  then the two commands under [Kubernetes](#kubernetes)).
