# Data and pipeline

Where the data comes from, how it is stored and versioned, and the DVC
pipeline that trains, scores and gates the canonical model.

## Data

Raw `.npy` files are not stored in git; they're versioned with
[DVC](#data-versioning-dvc) (`data/raw.dvc`). Fetch them with `uv run dvc
pull` (see below) before running any scripts, which puts them in `data/raw/`:

```
data/raw/re16k_t400_0.npy
```

Each file is a single time series of shape `(T, 2, H, W)`, channel-first
float32:

- axis 0: time steps (`re16k_t400_0.npy` has 1248)
- axis 1: velocity components, `u_x` then `u_y`
- axes 2, 3: the 2D spatial grid (`re16k_t400_0.npy` is 1151 x 127)

`re16k_t400_7.npy` and `re16k_t400_8.npy` are excluded from the dataset
(known data quality issues) — only indices 0-6, 9, and 10 exist.

### Origin: from the 3D DNS to this dataset

The data comes from a 3D direct numerical simulation (DNS) of an MHD flow on
a grid of 2301 x 121 x 481 points (x, y, z), uniform in x and non-uniform in
y and z. The 2D dataset used here is derived from it as follows:

| axis | DNS points | DNS spacing | processing | this dataset |
|------|-----------:|-------------|------------|-------------:|
| x    | 2301 | uniform | subsampled (1151 = every second point of 2301, i.e. a stride of 2) | 1151 |
| y    | 121  | non-uniform | linear (k = 1) spline interpolation onto a uniform grid | 127 |
| z    | 481  | non-uniform | central slice taken, axis removed | (single plane) |

The domain size of the DNS is `Lx = 25`, `Ly = 2` and `Lz = 7` (an earlier
value of `Lx = 12*pi` ~37.70, from "ratiox = 12.0 in pi units", was
corrected -- that reading of the DNS setup was inconsistent).
Only `Lx` and `Ly` enter the analyses (see the Grid section), since z is not
part of the dataset.

- **z (slice):** the flow varies little along z, the axis along which the
  magnetic field keeps it close to uniform, except in the thin Hartmann
  layers at the z boundaries. Taking the central slice avoids those layers
  and is the basis of the 2D (quasi-2D) hypothesis of this project. Hartmann
  layers, and any variation along z, are therefore not represented.
- **y (interpolation):** the uniform grid has slightly more points (127) than
  the DNS (121), so the interpolation adds no information. Where the DNS
  spacing is finer than `dy` (presumably near the walls) information is lost,
  and y-derivatives are piecewise constant.
- **x (subsampling):** the stride of 2 halves the x resolution and the
  Nyquist wavenumber. Whether a low-pass filter was applied first is not
  known; without one, energy above the new Nyquist wavenumber is aliased into
  the resolved range.
- **t (warm-up):** the DNS was run for a warm-up (spin-up) phase of 400 time
  steps before the saved time series begins; `t400` in the filenames refers
  to this. The recorded snapshots (1248 for `re16k_t400_0.npy`) therefore
  start after the warm-up, not at initialization. Whether "time steps" here
  is the same unit as the snapshot spacing used elsewhere in these documents
  (autocorrelation lags, `buffer_steps`) is not known — it may be the DNS's
  internal integration steps, which are not necessarily saved 1:1 with
  snapshots. This is consistent with the [Stationarity
  check](eda.md#stationarity-check) section, which directly compares the
  first and second half of train+val and finds no meaningful shift in mean
  or dominant period across all 9 datasets -- no early-time transient is
  visible, though a slow, small drift in variance is (see that section for
  the full picture).

### Grid

The domain lengths are in `configs/analysis/grid.yaml` and are used by every
derivative-based or wavenumber-based analysis: `Lx = 25` along axis 2 and
`Ly = 2` along axis 3, with uniform spacing `dx = 25/1150` (~0.02174) and
`dy = 2/126` (~0.01587).

The DNS grid is uniform in x but **non-uniform in y**. The values in the data
were mapped onto the uniform y grid with a linear (k = 1) spline
interpolation. Consequences to keep in mind: y-derivatives (divergence,
vorticity) are piecewise-constant approximations, and small scales in y,
especially near the walls where the DNS is presumably refined, are smoothed
or lost by the interpolation.

## Exploring the data

```bash
uv run scripts/data/explore_data.py
```

Prints shape, dtype, value range, and NaN/Inf counts for each `.npy` file in
`data/raw/` but the test dataset's, and saves a preview plot per file to
`reports/figures/`.

## Converting to zarr

```bash
uv run scripts/data/convert_to_zarr.py
```

(`--backend`/`--workers` choose how the files are converted in parallel; see
[Parallel backends](infrastructure.md#parallel-backends).) Writes all
simulations in `data/raw/` into a single zarr store at
`data/processed/re16k_t400.zarr` (also gitignored). Since each simulation
has a different number of time steps on the same spatial grid, they are
stored as separate arrays within one group rather than stacked into one
array:

```python
import zarr

root = zarr.open_group("data/processed/re16k_t400.zarr", mode="r")
root["re16k_t400_0"]  # shape (1248, 2, 1151, 127)
```

## Data versioning (DVC)

The raw `.npy` files (~10 GB) are versioned with [DVC](https://dvc.org): git
holds a small pointer (`data/raw.dvc`, a content hash of the directory) and
the bytes live in a DVC remote, so any commit identifies exactly which data it
was run against, and a fresh clone can fetch it. Only the raw files are
tracked as data; everything derived from them is a pipeline output.

**Remote.** The SeaweedFS S3 gateway already in the compose stack (see
[Tracking stack](infrastructure.md#tracking-stack)) serves a second bucket,
`dvc`, next to MLflow's `mlflow` one; `s3-init` creates both and the gateway
is published on `127.0.0.1:8333`. Because it speaks the S3 API, pointing the
remote at real S3 later is a one-line change. Its files live in the
bind-mounted `mlflow/seaweedfs/`, i.e. on the same disk as the working copy,
so for now it guards against accidental deletion and gives the versioning
workflow, not against disk loss.

```bash
docker compose up -d seaweedfs s3-init        # remote up, buckets created
# credentials stay out of git (.dvc/config.local is gitignored); the defaults
# match docker-compose.yml / .env.example:
uv run dvc remote modify --local seaweedfs access_key_id mlflow
uv run dvc remote modify --local seaweedfs secret_access_key mlflow-secret
uv run dvc pull                               # raw data -> data/raw/
uv run dvc repro                              # raw -> zarr -> normalization stats
uv run dvc push                               # after changing tracked data
```

**Pipeline (`dvc.yaml`).** `convert_to_zarr` turns `data/raw` into the zarr
store, and `compute_stats` turns the zarr store plus the train split into
`data/processed/normalization_stats.json`; `compute_climatology` turns the
same into `data/processed/climatology.json`, the real flow's range of its
domain-mean velocity that the drift band judges rollouts against and the
level of its energy and enstrophy that a rollout's are reported against (see
[Usable
rollouts](evaluation.md#usable-rollouts-and-the-climatological-drift-band));
and `reference_crps` (`scripts/evaluation/`) turns the training datasets'
frames and the validation dataset into `data/processed/reference_crps.json`,
the probabilistic climatology's CRPS that the skill scores are read against,
and `context_reference_crps` the validation dataset alone into
`data/processed/context_reference_crps.json`, the context climatology's (see
[Against a probabilistic
climatology](evaluation.md#against-a-probabilistic-climatology) and [Against
the context](evaluation.md#against-the-context)). DVC re-runs a stage only
when its dependencies changed: the stats stage depends on just the
`train_datasets` and `zarr_store` keys of `configs/data/re16k.yaml` (via
`params`), so editing the val/test names doesn't invalidate it. `dvc.lock`
pins the hash of every input and output, so which data and which stats a
commit used is recorded in git. The stats file embeds no timestamp, so
re-running the stage on the same inputs reproduces it byte for byte (the
lock file doesn't change).

The lock is only true if it's refreshed with every change to what a stage
depends on. `tests/data/test_dvc_lock.py` asks DVC for the status of every
stage's code and params deps (not the data, which CI doesn't have; ~0.5 s)
and fails if any changed since `dvc.lock` was written, so a PR that edits,
say, the evaluation code without re-running the `evaluate` stage fails CI
instead of leaving the canonical model's `metrics.json` claiming code that
no longer exists (#52 slipped through exactly that way; #54 refreshed the
lock). The deps that come from other stages (the checkpoint, `metrics.json`)
it checks within the lock instead, plus the metrics files against git (see
"A retrain has to pass the gate" below).

Design choices:

- **Raw only.** The zarr store is `cache: false`: it's a regenerable ~9 GB
  derivative, so it isn't copied into DVC's cache or pushed to the remote
  (its hash is still in `dvc.lock`, and `dvc repro` rebuilds it in about a
  minute). The small stats file *is* cached and pushed, so `dvc pull` gets the
  exact stats without re-downloading the raw data.
- **Directory, not per-file.** `data/raw` is tracked as one directory, so
  `data/raw/.gitkeep` is gone and the old `.gitignore` entries for it were
  dropped; DVC writes `data/.gitignore` instead.
- **Hardlinked cache.** DVC copies by default, which would store the 10 GB
  twice; this machine's `.dvc/config.local` sets `cache.type =
  hardlink,copy` (a per-machine choice, not committed). The cache files are
  read-only, so don't edit raw files in place.
- **The test dataset.** `re16k_t400_5.npy` is in the tracked directory:
  `dvc pull`/`dvc add` move its bytes around, and `convert_to_zarr` copies
  them into the store. That's versioning, not reading: no stage that runs
  computes anything from it (the frozen `test_evaluation` records its one
  read), `compute_stats` and `compute_climatology` read only
  `train_datasets`, `reference_crps` those and the validation dataset, and
  `context_reference_crps` the validation dataset.
- **Not in the container.** DVC is a dev dependency, so the runtime image has
  no `dvc`; run `dvc pull`/`repro` on the host, and the container sees the
  results through the `data/` bind mount (and `dvc.lock`, mounted read-only,
  which the provenance logging below reads).

**Staying in sync is the workflow's job.** Nothing in `train.py` checks that
the zarr store and stats on disk match `dvc.lock`; the way to be sure is to
produce them with `dvc repro`, which re-runs exactly the stages whose inputs
changed (and `dvc status` shows what's out of date). That's the usual DVC
division of labor, and for the canonical model the `train` and `evaluate`
stages below make
it hold by construction. An enforcing
check inside the training script was tried and dropped: it needed a
DVC-only image and a compose dependency to cover the container, and could
still be bypassed by starting the image directly, so it was a guarantee that
only held on some paths.

**Provenance in MLflow.** Each run logs the hashes `dvc.lock` pins as params
(`data_version.raw_md5`, `.zarr_md5`, `.stats_md5`, searchable in the UI) and
uploads `dvc.lock` and the normalization stats file as artifacts. Together
with MLflow's own git-commit tag, a run can be traced to the code, raw data
and statistics it was started against. These are the hashes the lock *pins*,
not a verification of what was on disk: they're right when the pipeline was
run through `dvc repro`, and wrong if the data was changed behind its back.

CI doesn't pull data (the remote is local), but `tests.yml` runs `dvc dag`
so a malformed `dvc.yaml` fails the PR.

### Training and evaluation stages

```bash
uv run dvc repro            # re-runs only the stages whose inputs changed
uv run dvc metrics show     # the canonical model's validation (and train) scores
uv run dvc metrics diff     # ... compared with the last commit
```

DVC is more than data versioning: `dvc.yaml` is a pipeline of stages with
declared dependencies, parameters and outputs, and four stages extend it
from the data to the **canonical model** and how it is served -- since
2026-12-25 latent flow matching, the served seed of the search's winner (see
[The switch](models.md#the-switch-2026-12-25)):

- **`train`** fits the model (`train.py ... evaluation.final=false`) and
  stores its checkpoint at a fixed path (`export.dir`): `models/<model>/model`,
  cached and pushed like the stats. Its deps are the data, the stats, the
  code `train.py` imports, the config keys that change the fitted model
  (the model's own, the split, and for a model trained iteratively what early
  stopping scores on) and a latent model's codec, by its folder in the
  experiment store (`mlruns/`). That store isn't in git or DVC, so a fresh
  clone can score and serve the canonical model, whose checkpoint `dvc pull`
  brings with a copy of the codec, but can't retrain it.
- **`evaluate`** scores that stored checkpoint
  (`scripts/evaluation/evaluate_checkpoint.py`) exactly as a training run
  scores itself at the end, and writes `models/<model>/metrics.json`,
  declared as DVC metrics and kept in git, so `dvc metrics diff` shows how a
  change moved the scores between commits. Its deps are the checkpoint, the
  data, the climatology, the evaluation code and the evaluation config. It
  rolls the model out from every multi-start start (the pooled rollouts,
  see [Pooled rollouts](evaluation.md#pooled-rollouts)).
- **`gate`** checks that the stored checkpoint's scores still meet the bar
  that made it canonical (`scripts/evaluation/gate_checkpoint.py`), and
  fails `dvc repro` if they don't. It reads `metrics.json` alone -- the
  rollouts it judges are `evaluate`'s -- and writes its verdict to
  `models/<model>/gate.json` (also DVC metrics, kept in git): `passed` and
  the horizon it validated (the pooled rollouts' length and median stable
  steps, which the server caps forecasts at).
- **`serve_parity`** checks the serving code against that checkpoint
  (`scripts/serving/serve_parity.py`, see [Serve
  parity](serving.md#serve-parity) under Serving): the forecast the service
  serves must be the model's own. It writes
  `models/<model>/serve_parity.json`, kept in git, which must say `passed`.

The split is about what a change touches. A new score or a fix in the
diagnostics re-runs `evaluate` on the stored checkpoint instead of refitting
the model, and the `metrics.json` diff then shows the change's effect on the
*same* model. (It doesn't save time for the canonical flow matching, whose
`evaluate` samples each forecast alone: 34 min on the GPU, against 5 for
`train`.) What early stopping needs from the evaluation code
(`evaluation/selection.py`: the selection score, the stability check and the
rollouts' drift band, with the climatology it reads) is a `train` dep, and so
are the gate's and the challenger condition's upper limits it holds a
validation to (`gate.max_scores` and `challenger.max_scores` are `train` params
too; [The limits in the ranking](evaluation.md#the-limits-in-the-ranking)); the
rest (diagnostics, ensemble scores, the full `evaluate`) is only `evaluate`'s,
because `run.py` imports the final scoring (`training/scoring.py`) by name and
only when a run scores itself, which the `train` stage doesn't. Both stages
still log to MLflow like any run: the `train` run tags itself and its logged
model with the checkpoint's content hash (`checkpoint_sha256`), and the
`evaluate` run finds that logged model by it and links its scores to it. A
re-run that reproduces the checkpoint bit for bit doesn't log it again: it
reuses the logged model of identical content (see "Logged models" in
[Experiment tracking (MLflow)](training.md#experiment-tracking-mlflow)), so
re-running the pipeline doesn't store another copy each time (1.1 GB, most of
it the codec).

**A retrain has to pass the gate.** A retrain that doesn't reproduce the
last network is a new draw of its recipe: a deterministic retrain of the
noise-0.1 U-Net (2026-10-08) came out stable for only 400 of the 837
validation steps, where three earlier draws of the same recipe had been
stable throughout (see [Robustness across
seeds](models.md#robustness-across-seeds-2026-10-08)), and nothing
in `train` or `evaluate` would have noticed -- whatever the retrain produced
would have become the canonical model, `metrics.json` and all. The `gate`
stage applies the gate of [the selection
rule](evaluation.md#the-selection-rule) to the canonical model itself
(`evaluation/gate.py`), on the final scoring's [pooled
rollouts](evaluation.md#pooled-rollouts), with the limits in
`configs/evaluation/default.yaml`'s `gate`. When it fails, the command
exits non-zero: `dvc repro` stops and
the stage stays stale in `dvc status`, while `gate.json` and the printed
failures say what went wrong. That alone doesn't keep the failed model out
of a commit: DVC locks each stage as it finishes, so `train` and `evaluate`
are already locked with the new checkpoint and `metrics.json`, both on disk.
CI closes that gap from `dvc.lock` and git alone, no data needed
(`tests/data/test_dvc_lock.py`): every stage must have run on the version of
an upstream output its producer locked (the failed `gate` still records the
old checkpoint and scores), the committed metrics files must be the ones the
lock records, and `gate.json` must say `passed`. So a commit is green only if
the gate passed on exactly the committed model and scores.

The limits are **frozen when a model becomes canonical** (from its
recipe's validation scores then: [the present
ones](evaluation.md#the-gates-limits-at-a-switch)), not taken from the last
`metrics.json`: limits that followed each retrain would let every retrain be a
margin worse than the one before, and the bar would drift down. Replacing the
canonical model stays a decision made on validation runs; the gate only checks
that a retrain of it still meets the bar that decision set. The retrain that
makes an iterative model canonical isn't a new draw: it reproduces the served
seed ([The served seed in the pipeline](#the-served-seed-in-the-pipeline)). One
after a change to training is, and may well fail, since a recipe is promotable
with 3 of its 5 seeds passing. The deployed model then stays, and what answers
the failure is what chose the model: seeds 0-4 of the changed recipe and the
seed rule ([Recipes, not checkpoints](evaluation.md#recipes-not-checkpoints)),
not retrying until the gate is green. (The gate itself takes a second: the
rollouts it judges are the `evaluate` stage's.)

**Deps are exactly what's imported.** Each stage's code deps are the modules
its entry point imports, transitively -- not the whole package -- so editing
an unrelated module (`analysis/pod.py`, say) doesn't make either stale. A
test (`tests/training/test_dvc_train_stage.py`) computes those import sets
and fails if a module isn't covered, and that the `train` stage really
leaves scoring to `evaluate`. Only the canonical model's modules are deps,
not all of `models/` (and none of the gate's, which loads no model):
`models/registry.py` maps each model name to an import path and imports a
model's module only when it's built or loaded, so editing another model
doesn't mark the stages stale (the test adds the trained model's module
itself, from the `train` stage's `model=` override). A second test
(`tests/data/test_dvc_lock.py`) asks DVC whether any stage's code or params
changed since `dvc.lock` was written, so a PR can't merge with a stale lock.
`.dvcignore` excludes `__pycache__`, which importing the package would
otherwise change. When only the dep *list* changes, not the code, `uv run
dvc commit -f <stage>` records the new deps without re-running.

**Re-runs reproduce their outputs.** The model stages run with deterministic
GPU kernels (`jax.deterministic_ops=true`, see [Training config
(Hydra)](training.md#training-config-hydra)), so on the same GPU and
software stack a re-run produces the same checkpoint and the same
`metrics.json`, bit for bit, and a re-run after a change that shouldn't
alter the model (a refactor) is a regression test: anything but an unchanged
`metrics.json` means it did. Since identical checkpoints share a cache
entry, an unchanged re-run doesn't grow the cache either; a real change adds
one entry per checkpoint version, which `uv run dvc gc --workspace
--all-commits` prunes to what some commit references (not `--cloud` without
thinking: that deletes from the remote too). `metrics.json` is still rounded
to 6 significant digits, as a margin against float noise from other sources.
(Use `dvc repro -f -s train` to force a refit: `-f` alone re-runs the whole
chain leading to the stage, data stages included.)

**When to re-run, and what it doesn't touch.** Re-running on a new commit
never changes an earlier result: every commit's `dvc.lock` pins the exact
data, code, config and checkpoint, and its `metrics.json` holds the scores.
Re-run in the PR whose change touches a stage's deps (the lock test insists),
so its `metrics.json` diff sits next to the code that caused it.

**Division of labor with MLflow.** MLflow is the experiment record: every
run, sweep and model, with its metric histories -- exploration happens
there, through Hydra multiruns and Ray Tune. DVC answers a different
question for the few canonical artifacts: exactly what produced this, and is
it still up to date? `dvc exp run` is deliberately not used for sweeps, so
there aren't two experiment systems to look in.

**The test evaluation's report is a stage too,** `test_evaluation`, marked
`frozen: true` ([The test evaluation](evaluation.md#the-test-evaluation)).
DVC (3.67.1) never runs a frozen stage's command, not even with `-f`, so
`dvc repro` can't read the test dataset again.
`scripts/evaluation/evaluate_finalists.py` was run by hand, and
`uv run dvc commit -f test_evaluation` recorded the report and what it was
made from: the code, the configs and the data of that day. The entry stays
as it is while the code moves on, so the lock test leaves this stage out,
except that the committed report must be the recorded one. Forcing the stage
(`dvc repro -f`) would record the present code instead. The script itself
refuses a second read, which it finds in MLflow even when the report is
gone.

The stage's third output is the forecasts that the read saved for pictures
and videos ([Forecast videos](eda.md#forecast-videos)). The report is in
git; these 1.6 GB can't be made again, so DVC caches and pushes them. If they
go missing, `dvc repro` stops at this stage ("missing data 'source'") and
`uv run dvc checkout test_evaluation` brings them back.

### The served seed in the pipeline

When an iterative model becomes canonical, the decision has chosen one
network: the served seed, one training run of the winning recipe
([Recipes, not checkpoints](evaluation.md#recipes-not-checkpoints)). Its
checkpoint is the one the decision and the test evaluation describe, so it
is the one deployed. The switch's `train` stage retrains it, and must
reproduce it bit for bit:

- its command is the served seed's run: the same overrides (model, codec,
  hyperparameters, `seed`, `jax.deterministic_ops=true`), plus the limits
  early stopping held that run to where the switch re-freezes them
  (`evaluation.gate.max_scores.rollout_energy_rel_error` and
  `..._enstrophy_rel_error`, the only ones a validation reads that a switch
  changes; the challenger condition's move into the gate unchanged): under
  tighter limits early stopping could keep another epoch;
- and `export.expect_sha256=<the run's checkpoint_sha256>`: a checkpoint
  with another content hash stops the run before it is logged
  (`run.check_expected`), so `dvc repro` locks nothing and CI's lock test
  keeps the pull request red. A checkpoint that reproduces is the served
  run's logged model, which the `train` run reuses, so the promotion
  copies that model and names the served run as its source.

The served seed can be reproduced because every challenger's seed is
trained with deterministic kernels in one uninterrupted run:
`check_sensitivity.py` refuses another (`finalists.check_reproducible`).
Measured (2026-12-22): noise 0.03's seed 1 retrained at a commit 13 days
and a GPU driver update (595.99.02 to 595.112.07) after it came out with
every logged loss, gradient norm and validation score of its 30 epochs
bit for bit, the same kept epoch and identical weights. Its checkpoint's
hash still differed, through its metadata alone: it stored the kept
validation's selection score, whose scale #142 changed. A checkpoint now
keeps only what describes the network, not the run (`base.checkpoint_info`;
the selection score, the usable fraction and the epoch a run resumed at
stay MLflow metrics).

At the switch of 2026-12-25 the `train` stage gave the winner's seed 0 back
bit for bit in 5 minutes, and `evaluate` its run's scores to all 6 digits.

Between training the seeds and the switch, nothing that changes training
lands: no change to a `train` dependency's behaviour and no upgrade of the
locked JAX and CUDA packages or of the GPU driver. If the retrain still
doesn't reproduce, a cause that can be undone is undone; one that can't is
answered by deploying the served checkpoint itself, imported from its
logged model and checked against its hash in place of the retrain. Never by
the new draw, and nothing is decided again: the network the decision chose
is the one served.

The packages and the driver stayed as they were beyond the switch, until the
test read ([The test evaluation](evaluation.md#the-test-evaluation)): the
dry run before it fails unless the finalists' validation scores come out
again, and a driver update has moved scores in the 6th digit.

The expected hash and the limit overrides stay after the switch, and a
`train` dependency's change then must still reproduce the served seed: a
refactor does. A pull request whose retrain can't, because it changes what
training does, removes both together and says so: from then on the canonical
model is a new draw that the gate alone has judged, not the network the test
evaluation read. A retrain that doesn't reproduce although nothing was meant to
change training (a library or driver update) is no reason for a new draw: the
served checkpoint stays, imported as at the switch.

### Reproducibility

"Reproducing our results" means three different things, and the pipeline is
built to deliver each to the extent it can be delivered:

1. **Our numbers, from our model.** `git checkout <commit> && uv run dvc
   pull` restores that commit's exact data, stats and checkpoint; `uv.lock`
   (or the Docker image) the environment; `uv run dvc repro evaluate`
   re-scores the checkpoint. On our GPU that gives `metrics.json` bit for
   bit. On another GPU the kernels differ, so the bits do too, but scoring
   a fixed checkpoint is numerically tame: across four differently compiled
   runs of the noise-0.1 U-Net, RMSE at lead 10 varied in the 4th digit
   (0.4154-0.4170), and the skill horizon and stable steps not at all.
2. **Our model, from our recipe.** Re-running `train` elsewhere gives a new
   draw, not our checkpoint: a different GPU (or cuDNN, or jax version)
   rounds differently, and an autoregressive network trained on a chaotic
   flow amplifies that into a different model, the way another seed would.
   No deep-learning framework promises more; this one doesn't either.
3. **Our conclusions, from our recipe.** What has to hold for any such draw
   is the claim the decisions rest on -- e.g. "input noise 0.1 makes the
   U-Net stable" -- and that is a statistical statement: it is backed by
   several seeds, not by one checkpoint's score, and a retrain elsewhere
   should land within that seed-to-seed spread. Which is also why the number
   of seeds matters: 3 of 3 stable turned into 4 of 5 with two more seeds
   and one deterministic retrain (see [Robustness across
   seeds](models.md#robustness-across-seeds-2026-10-08)).

Bit-for-bit reproduction on our own machine (point 1 and the deterministic
stages) is what makes `dvc repro` a regression test and `metrics.json` diffs
meaningful; points 2 and 3 are what someone else can check, and the
committed checkpoint is the artifact that makes point 1 possible for them at
all. "Our own machine" means its whole software stack, GPU driver included:
after a driver update (to 595.99.02, 2026-10-19) the deterministic `train`
stage gave a new Hankel DMD checkpoint, its scores moved in the 6th digit
and it still passed the gate, while cold compiles under the new driver again
agreed with each other bit for bit.
