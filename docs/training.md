# Training

The Hydra training config, normalization statistics and experiment tracking.

## Training config (Hydra)

```bash
uv run scripts/training/train.py                     # model=mean_field
uv run scripts/training/train.py model=persistence
uv run --extra gpu scripts/training/train.py        # on the GPU (see the README's Setup)
```

The data and analysis scripts ([Data and pipeline](data.md), [Exploratory
data analysis](eda.md)) stay on plain argparse + PyYAML
(`configs/analysis/split.yaml`, `configs/analysis/grid.yaml`) — they are
finished, standalone tools and don't need config composition. New
training/model code uses [Hydra](https://hydra.cc) instead, since that will
need config groups (model, optimizer, trainer, ...) that compose, with CLI
overrides and later multirun sweeps. `configs/config.yaml` is the root
config (`data`, `dataset`, `normalization`, `model`, `evaluation`, `mlflow`,
`seed` and `jax`); `configs/data/re16k.yaml` holds the zarr store path and
the dataset-level split (`train_datasets`, `val_dataset`, `test_dataset` --
see [Train / val / test split](evaluation.md#train--val--test-split)),
selected via the `data` default.

Model code is in [JAX](https://jax.readthedocs.io), on the GPU when the
`gpu` extra is installed (see [Setup](../README.md#setup)); each run logs
which backend it used as the `jax_backend` param.

JAX compiles each jitted function on its first call in every process, and
on the GPU that includes autotuning the matmuls -- for (Hankel) DMD's Gram
matrix alone ~45 s, paid again by every run. `configs/config.yaml`'s `jax`
key turns on JAX's persistent compilation cache
(`src/mhd_surrogate/utils/jax_cache.py`, also used by the forecast-video
script): compiled executables and XLA's autotuning results go to
`.jax_cache/` (gitignored, capped at 2 GB, least recently used evicted
first) and later runs load them instead of recompiling. With a warm cache
the canonical Hankel DMD fit takes 93 s instead of 141 s, the whole
`train.py` run 182 s instead of 224 s. Entries are keyed by the program,
its shapes, the device, the compile flags and the jax version, so an
upgrade or a different GPU misses rather than reuses a stale entry.

A cache hit reuses exactly the executable some earlier cold compile built
-- which is not the same as saying every cold compile builds the same one.
For Hankel DMD it does (its `train` stage reproduces byte-identical outputs
with a cold and a warm cache), but on the GPU XLA *autotunes* convolutions
and matmuls at compile time, timing candidate kernels that don't all round
the same way, and which one wins varies from compile to compile. For the
U-Net that's visible from the first forecast step: four cold compiles of
one checkpoint gave RMSE at lead 10 of 0.4154, 0.4168, 0.4168 and 0.4170,
while every process reusing one warm cache entry reproduced 0.4164 bit for
bit, and two cold-compiled 2-epoch trainings of the same config already
disagreed on the validation skill horizon (8 vs 9). A warm cache hides
that on one machine but not across machines, cache evictions or jax
upgrades.

**Deterministic GPU kernels** (`jax.deterministic_ops`,
`utils/jax_determinism.py`): `--xla_gpu_deterministic_ops=true` restricts
XLA to deterministic kernels, so every compile on a given GPU and software
stack produces the same bits -- measured: identical checkpoints and
forecasts across cold compiles, for ~50% more time per U-Net training
epoch (47 -> 71 s) and ~8% per forecast (5.1 -> 5.5 s). Turning autotuning
off instead (`--xla_gpu_autotune_level=0`) falls back to kernels so slow an
837-step forecast hadn't finished after 17 minutes. Off by default, which
keeps exploration (sweeps, searches) fast; on for whatever must reproduce
(the DVC stages that produce the canonical model and its scores). It is
part of the cache key, so the two kinds of compile never share an entry.
Bit-identical results across *different* GPU models are out of reach
either way.

XLA's own per-fusion autotuning cache, which JAX keeps in the same
directory, is *not* keyed on the flag, so deterministic runs turn it off
(the compilation cache stays on). Found the hard way: after a smoke run of
the POD codec (an autotuned compile of the same Gram matrix matmul) the
`train` stage's Hankel DMD came out ~1e-6 off the canonical checkpoint --
its deterministic compile had reused the kernel the autotuned one stored
there. With the autotuning cache off it reproduces the checkpoint bit for
bit, whatever an exploration run left in `.jax_cache/`.

So the cache stays a performance knob: deleting `.jax_cache/` is always
safe, and with deterministic ops on, a cold and a warm cache give the same
outputs. JAX reads the cache config on its first compile and XLA its flags
when the backend starts, so entry points set both before anything is
jitted; `jax.compilation_cache_dir=null` turns the cache off.

`configs/dataset/` holds sample-windowing config (`window`/`horizon`/
`stride`), selected via the `dataset` default.
`src/mhd_surrogate/data/dataset.py`'s `WindowedDataset` turns one region
into fixed-size samples: `window` consecutive time steps as input, the
following `horizon` steps as target, a new sample every `stride` steps. It
reads directly from the zarr array (no data is preloaded into memory);
`load_full_dataset` builds one over a dataset's entire recorded length, for
a dataset used wholesale (every train and val dataset now, since there's no
more internal region to bound reads by -- only whole-dataset exclusion,
`test_dataset`, matters). `windowed.yaml`'s `window=4, horizon=1, stride=1`
are placeholder defaults (short history, one-step-ahead prediction), not
tied to any model yet. Values are normalized on the fly when a `Normalizer`
is passed (see "Normalization statistics" below), otherwise returned as
stored, float32.

`scripts/training/train.py` fits the model selected by the `model` group on
the train datasets, saves its checkpoint, and scores it on the validation
dataset (see [Baselines](models.md#baselines) for what it logs). It
deliberately never opens `test_dataset`, not even for a shape check. Each
run's resolved config and logs are written to `outputs/<date>/<time>/`
(gitignored, like the other run artifacts). `hydra.job.chdir` is set to
`false` so the working directory stays the repo root; without it, Hydra's
default of chdir-ing into the run directory would break every relative path
used throughout this project (`data/raw/...`, `configs/...`, etc.).

### Normalization statistics

`src/mhd_surrogate/data/normalization.py` computes the per-channel mean and
standard deviation used to normalize the fields. Decisions, and why:

- **Train datasets only.** The statistics are computed from `train_datasets`
  and nothing else; using val or test would leak held-out information into
  the model's inputs, which is exactly what the dataset-level split exists to
  prevent.
- **Per channel, global over time and space.** The flow is statistically
  homogeneous, so per-pixel statistics would only encode a spatial pattern
  that doesn't generalize, and per-timestep ones would remove the dynamics
  being predicted. The channels differ a lot (`u_x` has mean ~1, std ~0.8:
  the flow travels in x; `u_y` has mean ~0, std ~0.42), so each channel gets
  its own mean. Whether the std is per-channel or one shared scalar is a
  config option (below).
- **Streaming, float64.** Moments are accumulated `chunk_t` time steps at a
  time with the parallel (Chan et al.) update, so the 8.8 GB store is never
  loaded into memory, and pooled across datasets so the std includes
  between-dataset mean shifts. It's the population std (ddof=0).
- **Stored raw, normalized on the fly.** The zarr stays unnormalized; the
  transform is applied at load time from the stats artifact.

The statistics are written once and read back by other processes (training,
evaluation, inference), so `NormalizationStats` is a pydantic model rather
than a bare dict: loading a JSON file validates that channel names, mean and
std agree in length, std is finite and positive, and the source datasets are
non-empty and unique. `check_compatible(channel_names, train_datasets,
test_dataset)` then refuses stats whose channel order differs, that were
computed from a different set of datasets than the current training split,
or that include `test_dataset`. Hydra configs stay as they are; pydantic is
used only for this persisted artifact.

#### Computing and applying them

```bash
uv run scripts/data/compute_stats.py
```

Reads only `train_datasets`, prints per-dataset and pooled mean/std, and
writes `data/processed/normalization_stats.json` (gitignored with the rest of
`data/processed/`). The per-dataset rows are the check that the statistics are
a stable property of the flow rather than of one realization. On this data the
`u_x` mean is 1.000 and the `u_y` mean 0.000 in every training dataset, `u_x`
std is 0.81-0.82 and `u_y` std 0.41-0.43, and the pooled values are
(1.0001, 0.8151) and (0.0001, 0.4206).

`configs/normalization/` is a Hydra group with one option per std mode,
selected with e.g. `normalization=shared`:

- `per_channel` (default): each channel divided by its own std, which keeps
  `u_y` (about half the std of `u_x`) from being under-weighted in an MSE loss.
- `shared`: all channels divided by one scalar, the RMS of the per-channel
  stds. The channels' relative amplitudes are preserved, so the loss stays
  proportional to physical kinetic-energy error.

Means are per channel in both modes. `Normalizer.from_stats(stats, std_mode)`
builds the `(x - mean) / std` transform (and its `inverse`, for turning
predictions back into physical units); `WindowedDataset`/`load_full_dataset`
take it as an optional `normalizer`. `train.py` loads the stats file, runs
`check_compatible` against the configured channels, train datasets and test
dataset, and fails with a pointer to `compute_stats.py` if the file is
missing; it uses the effective std to scale the validation RMSE.

### Experiment tracking (MLflow)

```bash
uv run scripts/training/train.py
uv run mlflow ui --backend-store-uri sqlite:///mlruns.db  # view runs at http://127.0.0.1:5000
# or, with the Docker stack running (see [Docker](infrastructure.md#docker)): train.py mlflow=server
```

Each run also records the data version it was started against (hashes from
`dvc.lock` as params, `dvc.lock` and the stats file as artifacts); see [Data
versioning (DVC)](data.md#data-versioning-dvc).

`configs/mlflow/local.yaml` (selected via the `mlflow` default) points at a
local, self-hosted MLflow backend — no external account needed. It uses a
SQLite database (`mlruns.db`, gitignored) rather than the classic `./mlruns`
file store: MLflow has deprecated the file store in favor of a database
backend, so SQLite is the current recommended approach.
`src/mhd_surrogate/training/mlflow_utils.py`'s `flatten_for_mlflow` turns
the resolved (nested) Hydra config into the flat key-value pairs
`mlflow.log_params` expects (e.g. `data.dataset`, `dataset.window`). Runs
are named after their model (`mean_field`, `persistence`, ...) instead of
MLflow's random names; the scores are described under
[Baselines](models.md#baselines).

**Logged models.** The fitted model is logged as an MLflow *model*, not just
as files: `src/mhd_surrogate/training/mlflow_model.py` wraps the checkpoint
in a `pyfunc` model named after the model, so it shows in the runs table's
Models column and gets its own page in the UI, with the model config and its
parameter count (`n_parameters`, see [Baselines](models.md#baselines)) as
its params and every `val.*`/`train.*` score linked to it (the Models tab
compares models directly). The logged model is self-contained -- the
checkpoint as an artifact, this package's source as `code_paths`, pinned
`numpy`/`jax`/`mlflow` requirements, and a signature (a stack of `(C, Nx,
Ny)` float32 frames in and out, `n_steps` as a parameter) -- so it loads
anywhere with

```python
model = mlflow.pyfunc.load_model(f"models:/{model_id}")
forecast = model.predict(context, params={"n_steps": 837})  # last `window` frames are used
```

and `mlflow models serve` could serve it. The project's own service loads
the checkpoint with the image's code instead (see
[Serving](serving.md#serving)). A checkpoint is logged once per experiment:
a run whose checkpoint is identical to an already logged model's (same
`checkpoint_sha256`, which every run tags itself with) reuses that model
instead of storing another copy (`training/mlflow_utils.py`'s
`log_checkpoint_once`; codecs too) -- it's tagged `reused_logged_model`,
lists the model among its outputs and links its scores to it. That's every
re-run of the deterministic DVC `train` stage, which had stored another ~900
MB copy of Hankel DMD's checkpoint each time (seven identical copies of the
current one by 2026-10-21). The model belongs to the run that logged it, so
pruning that run's checkpoint also takes it from any run reusing it. Models
are not registered in the Model Registry automatically: registering every
experiment would bury the meaningful versions, so only the shortlist and the
test-set finalists (see [The test
evaluation](evaluation.md#the-test-evaluation)) get registered,
deliberately. The model that is served is registered in a registry of its
own, on the tracking server (see [Promotion](serving.md#promotion)). No
input example is logged: one real frame is ~1 MB as JSON, and the signature
already pins the shapes.

`src/mhd_surrogate/training/tracking.py`'s `tracked_run` owns the run
lifecycle so entry points don't repeat it: it selects the experiment, starts
the run, logs the resolved config (flattened params plus a `config.json`
artifact) and, whether the run finishes or crashes, uploads the per-run log
file as an artifact, so a run that died overnight keeps its post-mortem
record next to its metrics. A training loop that sees a NaN/blown-up loss
raises `DivergenceError`: the traceback is logged, the run is tagged
`diverged=true` (filterable in the UI) and MLflow marks it FAILED.

What goes where: *metrics* (loss, LR, grad norm, throughput) go to MLflow
via `mlflow.log_metrics(..., step=...)`, never into log files; the log file
holds *events* ("checkpoint saved", "resumed from ...", warnings,
tracebacks); params, config and checkpoints are MLflow params/artifacts.
Logging for training runs is Hydra's own `job_logging`, selected in
`config.yaml` with a project config
(`configs/hydra/job_logging/project.yaml`) instead of Hydra's default: the
root logger stays at `WARNING` so third-party libraries stay quiet, and this
project's loggers get `DEBUG`. The console shows `INFO` and up
(`hydra.job_logging.handlers.console.level=DEBUG` changes that);
`train.log`, written into the run's `outputs/<date>/<time>/` directory,
always records `DEBUG` and up. `tracked_run` uploads it to MLflow.

**Dependency note:** `hydra-core` is pinned to the `1.4.0.dev9` pre-release.
The latest stable release (1.3.7) is broken on Python 3.14 (this project's
Python version) — an upstream bug
([facebookresearch/hydra#3121](https://github.com/facebookresearch/hydra/issues/3121)):
its CLI parser fails under Python 3.14's stricter `argparse` validation
before any user code runs. `1.4.0.dev9` fixes it and was verified to resolve
config and run cleanly via a plain `uv sync` (no `--prerelease` flag needed,
since the version is pinned exactly). Swap for the stable 1.4.0 release once
it ships.
