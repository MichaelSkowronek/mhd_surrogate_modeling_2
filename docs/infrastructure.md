# Infrastructure

Tests, logging, parallel backends and the Docker images and tracking stack.

## Tests

```bash
uv run pytest
```

Unit tests live in `tests/`, which mirrors the pipeline stages of
`src/mhd_surrogate/` (`tests/data/`, `tests/analysis/`, ...), covering the
pure computational logic: the package's modules plus the computational core
functions inside the
`check_*.py`/`make_video.py` scripts (e.g. `per_timestep_stats`,
`field_acf`, `spectrum_sum`, `divergence_stats`, `vorticity_stats`,
`compute_field`) — the `scripts/**/*.py` files aren't part of the installed
package, so `tests/conftest.py` adds each `scripts/` subdirectory to
`sys.path` to import them directly.
Several of these tests convert ad-hoc checks done during development into
permanent regression tests: a synthetic AR(1) process with a known
autocorrelation `phi^lag` (autocorrelation), a synthetic sine wave with
known variance and peak wavenumber (spectrum), and analytic velocity fields
with known divergence/vorticity (e.g. solid-body rotation `u_x=-y, u_y=x`
has constant vorticity 2 everywhere, since both fields are linear so finite
differences are exact).

**Two pytest runs.** CI runs the suite twice, deliberately: `tests.yml`
against an editable install, `docker.yml` against the image's non-editable
one. The two installs can diverge: `parallel.SCRIPTS_DIR`'s old lookup,
`parents[3]` from `__file__`, worked under the editable install and
silently broke non-editably, inside the image. CI's runners have no GPU,
so device-dependent failures of a JAX model (like TF32 rounding) show only
in a local run with the GPU visible.

What's deliberately **not** tested here: the CLI/argparse/plotting glue in
each script, and whether a result is *physically* reasonable for the real
DNS data (e.g. "is a ~36% divergence residual acceptable for a quasi-2D
slice?") — that's a human judgement call made by reading the printed stats
and looking at the plots, not something to assert on in a test.

`src/mhd_surrogate/`'s coverage is gated at 95% in CI (`pyproject.toml`'s
`[tool.coverage]`; `uv run pytest --cov --cov-report=term-missing` to check
locally) — deliberately scoped away from `scripts/`, where the untested
CLI/plotting glue above would make a coverage number meaningless (33-50%
per file there, by design, not a problem to fix). Not wired into pytest's
default `addopts`, so a local subset run (`pytest tests/foo.py`) stays fast
and isn't gated on partial coverage; only the full-suite CI run is.

### Data contract tests

`tests/data/test_data_contract.py` is different from the rest of `tests/`: it
runs against the real zarr store (the datasets and store path listed in
`configs/analysis/split.yaml`) rather than synthetic data, checking objective,
storage-agnostic structural invariants — every configured dataset exists,
shape is `(T, 2, Nx, Ny)`, dtype is `float32`, all values are finite, values
stay within a broad sanity bound (`MAX_ABS_VALUE = 100`, meant to catch
corrupted data, not enforce a tight physical range), and spatial shape is
consistent across datasets. It does **not** check statistical
representativeness or physical plausibility — that stays with
`check_split.py` and the other `check_*.py` scripts.

It reads the zarr store path from config rather than a hardcoded local one,
and reads in chunks rather than loading full arrays, so it keeps working
unchanged if the store moves from local disk to object storage (S3/GCS)
later — zarr supports both through the same API. Since the ~9GB store isn't
checked into git, these tests skip themselves automatically when it isn't
present locally, including in CI.

`tests/analysis/test_pipeline_integration.py` is the same idea, one level
up: instead of checking the raw data's structural contract, it runs the real
CLI entry point as a subprocess -- `scripts/analysis/run_all_checks.py`'s
six check scripts against one dataset -- and checks the *pipeline* still
wires together, not that any result is correct or physically reasonable
(still a human judgement call, unchanged). Concretely: every script runs
without error, and the comparison table's `n_steps` column is cross-checked
against the dataset's actual length read straight from the zarr store, since
each script already has thorough unit tests in isolation but nothing
previously checked the wiring between them -- which is exactly how a real
bug (`run_all_checks.py` silently reading the wrong manifest key after an
earlier schema refactor, reporting the wrong step count) slipped through
unnoticed until caught by hand. That was against the now-retired per-dataset
split manifest (see [Earlier: a per-dataset time split
(retired)](eda.md#earlier-a-per-dataset-time-split-retired)); the test still
guards against the same class of bug in the current, simpler pipeline. Same
skip-if-store-absent behavior as the data contract tests above.

## Logging

Every `scripts/**/*.py` CLI script accepts `--log-level` (`DEBUG`/`INFO`/
`WARNING`/`ERROR`, default `INFO`).
`src/mhd_surrogate/utils/logging_config.py`'s `setup_logging` is called once
at the start of each script's `main()`.

Status/progress/diagnostic messages (warnings like "skipping this dataset,
wrong shape", orchestration progress like `run_all_checks.py`'s per-job
`[ok]`/`[FAILED]` lines) go through `logging`. The actual computed results —
the per-dataset stat lines, comparison tables, "plot: ..."/"summary: ..."
path confirmations — stay as plain `print()`, since they're formatted report
output meant to be read directly or piped/redirected, not log records.

Two things worth knowing about `setup_logging`:

- **Root logger stays quiet.** `logging.basicConfig` configures the root
  logger, which every third-party dependency (matplotlib, zarr, mlflow, ...)
  inherits from — setting it straight to `DEBUG`/`INFO` leaked their internal
  logging as noise (e.g. matplotlib logging an INFO line per ffmpeg frame
  written). So the root stays at `WARNING` or the requested level, whichever
  is quieter, and only this project's own loggers (`__main__` for a script
  run directly, `mhd_surrogate` for library code like `parallel.py`) get the
  requested level. Requesting `ERROR` still quiets third-party `WARNING`s
  too, since that's stricter than the `WARNING` floor.
- **stdout is reconfigured to line-buffer.** `print()` (stdout) and
  `logging` (stderr by default) interleave correctly in a terminal, but
  stdout is fully block-buffered rather than line-buffered once
  redirected/piped, so a script's printed report could appear to arrive
  "late" relative to its own logged status lines under redirection without
  this.

Training entry points log through Hydra's `job_logging` instead, and send
their metrics to MLflow (see [Experiment tracking
(MLflow)](training.md#experiment-tracking-mlflow)).

## Parallel backends

The preprocessing stages and the analysis suite share one parallel layer,
`mhd_surrogate.utils.parallel`, with three interchangeable backends selected
by `--backend` (and `--workers`):

| backend | what it does |
|---|---|
| `sequential` | a plain loop; the baseline |
| `processes` (default) | a process pool (`map_tasks`) or, for subprocess jobs, a thread pool whose threads block on `subprocess.run` (`run_parallel`) |
| `ray` | [Ray](https://www.ray.io) tasks on a local runtime |

Two shapes of work go through it: `run_parallel` for independent
`python script.py ...` jobs (the analysis suite, video rendering), and
`map_tasks` for a Python function over a list of arguments (conversion and
statistics: one task per dataset). Ray is the optional `ray` extra (it's in
the Docker image and in CI, but not required for the other backends).
`scripts/data/convert_to_zarr.py`, `compute_stats.py`,
`scripts/analysis/run_all_checks.py` and `make_all_videos.py` all take
`--backend`/`--workers`.

**Measured** with `scripts/analysis/benchmark_backends.py` on this machine
(12 cores; WSL was capped at 16 GB for the first measurements and later
raised to 24 GB, both noted below; wall seconds, median of n runs after an
untimed warmup, backends interleaved so the OS page cache doesn't favor one;
it times the real scripts as subprocesses, so Ray's startup is included):

| workload | sequential | processes | ray |
|---|---|---|---|
| `compute_stats` (7 datasets, n=3) | 19.8 | **7.8** (2.5x) | 11.7 (1.7x) |
| `convert_to_zarr` (9 files, n=2) | 49.8 | **12.1** (4.1x) | 16.9 (2.9x) |

| analysis suite, 48 jobs | WSL RAM | workers | wall (s) | vs sequential |
|---|---|---|---|---|
| sequential (n=1) | - | 1 | 451.0 | 1.0x |
| processes (n=2) | 16 GB | 5 | 163.2 | 2.8x |
| ray, memory-aware (n=2) | 16 GB | 5 | 166.6 | 2.7x |
| ray, memory-aware (n=2) | 16 GB | 12 | 148.1 | 3.0x |
| processes (n=3) | 24 GB | 12 | **120.4** | **3.7x** |
| ray, memory-aware (n=3) | 24 GB | 12 | 125.2 | 3.6x |

What this says, honestly:

- **For the preprocessing, Ray is slower than a process pool**, by its fixed
  ~4 s runtime startup, on a workload that finishes in 8-12 s. The work is
  7-9 uneven tasks on one machine, which is exactly what a process pool is for;
  the speedup is capped well below 12x by the task count and the size spread
  (1248 vs ~900 steps). Default stays `processes`.
- **For the suite, memory can be the constraint, and that's where Ray earns
  its place — but not speed.** The six checks differ hugely in peak memory
  (measured on the largest dataset): `check_autocorrelation` 2.2 GB, the other
  five 0.2-0.4 GB. Run 12 at a time script by script, 8 autocorrelation jobs at
  once need ~16 GB: the first attempt at this benchmark exhausted a 16 GB
  machine and had to be killed. A thread/process pool runs `--workers` jobs
  regardless, so under a tight memory cap it has to be sized by hand (5 workers
  in the 16 GB rows). Ray schedules against a declared per-job memory
  (`JOB_MEMORY_GB` in `run_all_checks.py`: 2.5 GB for autocorrelation, 0.5 GB
  for the rest), so it can be given all 12 workers and still not overcommit
  memory; under the 16 GB cap that made it the fastest configuration (148 s),
  and at equal workers the backends tie (166.6 vs 163.2 s).
- **With enough RAM the advantage disappears.** After raising WSL's limit to
  24 GB, 12 `processes` workers (with the dataset-major ordering below) finish
  in 120.4 s against Ray's 125.2 s: the process pool is ~4% faster, about the
  size of Ray's startup, and the run-to-run ranges don't overlap. Available
  memory bottomed out at ~7.5 GB of ~21.6 GB, so peak use was roughly 14 GB
  (inferred from that minimum): 12 workers would have been tight on 16 GB even
  with the better ordering. Ray's value here is that it adapts to whatever the
  memory limit is without hand-tuning `--workers`, not that it is faster.
- **Job order matters too.** The suite used to queue jobs script by script,
  putting all 8 autocorrelation jobs back to back; it now runs dataset by
  dataset, which spreads the heavy script out and is what makes the 5-worker
  `processes` run safe. Both fixes are needed for a backend without memory
  awareness.
- The n is small (2-3 runs, one machine); read these as orders of magnitude and
  the memory finding, not as precise ratios.

**Reproducibility is unaffected by the backend.** Per-dataset moments are merged
in a fixed order (`pool_moments`) regardless of which task finishes first, and
each conversion task writes only its own array, so every backend produces
byte-identical output: `dvc repro` through the parallel path left the hashes of
the zarr store and the stats file in `dvc.lock` unchanged, and a test asserts
the stats file is byte-identical across backends.

**Ray notes.**

- When the driver runs under `uv run`, Ray's uv integration starts the workers
  in a copy of the working directory (without git-ignored files, such as the
  data) and in an environment uv builds there: 1.2 GB per session in
  `/tmp/ray`, and after a plain `uv run` without the `ray` extra, so that no
  worker comes up and the driver waits forever. `utils.parallel` disables it
  (`RAY_ENABLE_UV_RUN_RUNTIME_ENV=0`, set before Ray is imported) — don't call
  `ray.init` yourself; use the layer's helper. `tests/conftest.py` sets it too,
  since a test may import Ray first.
- Functions run by Ray or a process pool must be importable by the workers,
  which is why the conversion core lives in `src/mhd_surrogate/data/
  conversion.py` instead of the script, and why Ray refuses builtins like
  `pow` as tasks.
- In a container Ray's object store needs shared memory (`/dev/shm` is 64 MB by
  default); compose sets `shm_size: 1gb`. The `ray` extra adds ~0.3 GB to the
  image (2.0 -> 2.3 GB).
- Ray is not warranted at this data size for its own sake. It earns its keep
  here through memory-aware scheduling, runs the hyperparameter search
  (Ray Tune, see [Hyperparameter
  search](models.md#hyperparameter-search-ray-tune-optuna--asha)), and is
  the step to a cluster scheduler (KubeRay).

Reproduce:

```bash
uv run scripts/analysis/benchmark_backends.py --workload stats --repeats 3
uv run scripts/analysis/benchmark_backends.py --workload convert --repeats 2
# the suite is memory-heavy: pick --workers to fit your RAM for non-ray backends
uv run scripts/analysis/benchmark_backends.py --workload suite --backend processes --workers 5
```

## Docker

The project ships as a container image so the exact environment (Python
3.14, the locked dependency set, the bundled ffmpeg) is reproducible on any
machine, and serving has a unit to deploy (see [Image
publishing](serving.md#image-publishing)).

- **`Dockerfile`** — multi-stage. `builder` installs the locked dependencies
  with uv (in their own cached layer, so source edits don't reinstall
  everything), then the project non-editable. `runtime` (default) copies only
  the finished virtualenv plus `scripts/` and `configs/` into a fresh
  `python:3.14-slim`: no uv, no dev tools, runs as a non-root user.
  `test` adds the dev group, `tests/` and the DVC pointer files its tests
  parse (`dvc.yaml`, `dvc.lock`, `data/raw.dvc`), and runs pytest.
- **Data is never in the image.** The zarr store is ~9 GB and changes
  independently of the code, so `data/`, `reports/`, and `outputs/` are bind
  mounts, as is the JAX compilation cache (`.jax_cache/`), so the container
  doesn't recompile on every run. `.dockerignore` keeps them out of the
  build context too.
- **`docker-compose.yml`** — the app container plus a full MLflow tracking
  stack (below), and the forecast service (`serve-fetch`, `serve`; see
  [Forecast API](serving.md#forecast-api)).
- **The source commit is baked in, not read from git.** The image has no git
  and no `.git`, so MLflow can't detect a run's commit itself. Mounting `.git`
  wouldn't fix that properly: it shows the checkout's *current* commit, which
  needn't be the one the image's code was built from, and a wrong tag is
  worse than none. Instead the `GIT_COMMIT` build arg becomes the
  `MHD_GIT_COMMIT` env var (and the `org.opencontainers.image.revision`
  label), and `tracked_run` sets it as `mlflow.source.git.commit` on new
  runs. CI passes `github.sha`; locally, build with the variable set (it's
  empty otherwise, and runs go untagged).

```bash
GIT_COMMIT=$(git rev-parse HEAD) docker compose build
docker compose up -d                          # tracking stack; UI on http://localhost:5000
docker compose run --rm app                   # train.py, logging to the stack
docker compose run --rm --no-deps app python scripts/analysis/run_all_checks.py
docker compose run --rm test                  # pytest inside the image
docker compose --profile serve up -d          # the forecast service (see [Forecast API](serving.md#forecast-api))
docker compose down                           # stop; all state stays in ./mlflow
```

(`--no-deps` skips starting the tracking stack for scripts that don't log to
it.)

### GPU image

`docker compose run --rm app-gpu` runs the same entrypoint on an NVIDIA GPU.
It is a separate service (profile `gpu`) rather than a change to `app`, so the
default image and CI stay CPU-only:

- The `Dockerfile` takes a `UV_EXTRAS` build argument (default
  `--extra server --extra ray`); `app-gpu` builds `mhd-surrogate:gpu` with
  `--extra gpu` added. The CUDA libraries come from the pip wheels, so the
  base image is still `python:3.14-slim` (the image is ~8.7 GB vs ~2.3 GB for
  the CPU one).
- `docker-compose.yml` reserves the host GPU for the service
  (`deploy.resources.reservations.devices`).
- The host needs the [NVIDIA Container
  Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html)
  registered with Docker (`sudo nvidia-ctk runtime configure
  --runtime=docker`). Under WSL2 the Windows driver provides the GPU; don't
  install a Linux driver inside WSL. Check with `docker run --rm --gpus all
  ubuntu nvidia-smi`.
- Verify the image sees the GPU: `docker compose run --rm --no-deps app-gpu
  python -c "import jax; print(jax.devices())"`.
- CI doesn't build this image (no GPU on the runners, and the CUDA layers are
  large); `docker compose config -q` still validates the service.

CI (`.github/workflows/docker.yml`) builds both image targets, lints the
`Dockerfile` with hadolint, runs the `test` image, validates
`docker-compose.yml`, and brings the tracking stack up with `--wait` to
check the services' healthchecks. It doesn't run `app`, since that needs
`data/`, which isn't present in CI.

### Tracking stack

```
app ──HTTP──▶ mlflow server ──SQL──▶ postgres     runs, params, metrics
                    └────S3 API────▶ seaweedfs    artifacts (config.json, ...)
```

This is the layout MLflow recommends for real deployments, run locally:

- **Postgres** is the backend store. SQLite (used for plain local runs, see
  [Experiment tracking (MLflow)](training.md#experiment-tracking-mlflow))
  can't handle concurrent writers, which parallel training runs would be.
- **SeaweedFS** provides an S3-compatible object store for artifacts. Model
  checkpoints and plots don't belong in a relational database. It stands in
  for S3/GCS: because MLflow talks to it over the standard S3 API, pointing
  the same stack at real S3 later is a config change, not a code change.
  (MinIO would be the usual choice, but it no longer publishes container
  images and its repository is archived, so it isn't a sound dependency.)
- The MLflow server runs with `--serve-artifacts`: clients upload artifacts
  to the server, which writes them to the object store, so training code
  needs no S3 credentials or endpoint. Host validation is on
  (`--allowed-hosts`), with the in-network name `mlflow:5000` allow-listed.
- A one-shot `s3-init` container creates the buckets: `mlflow` for artifacts
  and `dvc` for the data remote (see [Data versioning
  (DVC)](data.md#data-versioning-dvc)).
- The server's extra dependencies (`psycopg2`, `boto3`) live in the `server`
  extra in `pyproject.toml`; training clients don't need them. The image
  also installs the `ray` extra (for `--backend ray`; see [Parallel
  backends](#parallel-backends)), and compose gives the containers
  `shm_size: 1gb` for Ray's object store.

**Persistence.** All state lives in bind mounts inside the project —
`mlflow/postgres/` and `mlflow/seaweedfs/` (gitignored, with tracked
`.gitkeep` placeholders) — rather than Docker-managed volumes, so
`docker compose down -v` or a volume prune can't delete your run history
(verified: runs and artifacts survive `down -v`). Back it up by copying
`mlflow/`, with the stack stopped. The services run as your host user
(`HOST_UID`/`HOST_GID`, default 1000), so the files are yours and need no
`sudo` to manage. Delete `mlflow/postgres/*` and `mlflow/seaweedfs/*` to
reset tracking.

**Restarts.** Postgres, SeaweedFS and the MLflow server have `restart:
unless-stopped`: they come back with the Docker daemon, after a reboot too,
unless they were stopped on purpose (`docker compose stop`/`down`, then
`docker compose up -d` again). The kind cluster's serving pods fetch their
model from the registry when they start, so a reboot that left it down
would leave them stuck in their init container (it did once: serving was
down for 6 hours until the stack was started by hand). Docker doesn't honor
`depends_on` when it restarts containers itself; the MLflow server retries
its database until Postgres is up, and the one-shot `s3-init` isn't needed
again (the buckets persist in `mlflow/seaweedfs/`).

**Configuration.** Credentials default to local-development values in
`docker-compose.yml`; copy `.env.example` to `.env` to override them. They
are not meant for anything reachable beyond your machine.

**Using the stack from the host.** With the stack up, `uv run
scripts/training/train.py mlflow=server` logs to it via `localhost:5000`
(the `mlflow/server.yaml` config); the default `mlflow=local` still uses the
SQLite file and needs no containers.

**Large artifacts from outside the stack.** For an artifact of 500 MB or
more, the MLflow server (3.16, on an S3 store) advertises presigned
multipart transfers: the client sends or fetches the parts straight from the
object store, at the address the server knows it by, `seaweedfs:8333`, which
resolves only inside the compose network. A client outside it -- the host, a
Kubernetes pod -- sets `MLFLOW_ENABLE_PROXY_MULTIPART_UPLOAD=false` and
`MLFLOW_ENABLE_PROXY_MULTIPART_DOWNLOAD=false`, so these go through the
server like every smaller artifact; `scripts/serving/promote.py` sets both.
Without them an upload fails on the unresolvable name and a download keeps
retrying it. `train.py mlflow=server` from the host with a checkpoint that
large (the canonical model's codec alone is 878 MB) needs them exported too.

The default image is CPU-only; `app-gpu` adds the CUDA build of JAX (see
[GPU image](#gpu-image)).

`scripts/` is located relative to the working directory (`/app` in the
container), not relative to the installed package, since in the image the
package lives in `site-packages`. Keep bind-mount source directories tracked
(`.gitkeep`): Docker creates missing ones as root, which the non-root
container user can't write to.
