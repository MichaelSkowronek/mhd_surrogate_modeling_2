# mhd_surrogate_modeling_2

Surrogate modeling of a magnetohydrodynamic (MHD) flow. This second project is
independent work on the same data as the first one (mhd_surrogate_modeling).

The data is a 2D slice of a 3D direct numerical simulation (DNS) of an MHD
flow. Working with a 2D slice is itself a research hypothesis: the imposed
magnetic field drives the flow toward a near-uniform state along one of the
three spatial axes, so a 2D slice is treated as a reasonable stand-in for the
full 3D field. There are 9 datasets (`re16k_t400_0.npy` through
`re16k_t400_10.npy`, excluding two known-bad ones): the same DNS run
(Re=16000 for all nine) restarted, with enough small randomness in each
restart that the nine are distinct, not identical, realizations of the
same regime. Since it's one regime, not different ones, the split is at
the dataset level (`configs/data/re16k.yaml`): 7 datasets for training
(used in full), 1 held out in full for validation, 1 (`re16k_t400_5`) held
out in full as the final test set -- see [Train / val / test split](docs/evaluation.md#train--val--test-split).
The analysis suite (`configs/analysis/split.yaml`) runs across the 8
non-test datasets; `re16k_t400_5` is excluded from it entirely and must
never be read by any script, analysis included.

## Status

Exploratory data analysis is done (tagged
[`v0.1.0-eda-complete`](https://github.com/MichaelSkowronek/mhd_surrogate_modeling_2/releases/tag/v0.1.0-eda-complete)),
and the dataset-level train/val/test split is implemented and verified
against real data. The forecast-evaluation protocol and metrics are in place
(see [Forecast scores](docs/evaluation.md#forecast-scores)), and the two baselines every model has to beat --
persistence and the mean field -- are fitted, checkpointed and scored on the
validation dataset through the training entry point (see [Baselines](docs/models.md#baselines)). The
first model with dynamics, DMD, beats both (see [DMD](docs/models.md#dmd)), and time-delay
(Hankel) DMD with 4 frames of context beats DMD (see [Hankel DMD](docs/models.md#hankel-dmd)) -- it is
the canonical model. The first neural network, a U-Net, is built and
trained, with early stopping on validation, resumable training and a Ray
Tune hyperparameter search (Optuna + ASHA; see [U-Net](docs/models.md#u-net)); stabilized by
noise on its training inputs, it is the neural baseline. Candidates are
judged from many starts (see [The selection rule](docs/evaluation.md#the-selection-rule)): the skill
horizon from 31 starts on the validation dataset, every 20 frames, and
stability and the physics guardrails on 3000-step rollouts from each, a
rollout counting only if it stays bounded and its bulk flow stays within
the training records' range. Under that rule the U-Net fails the gate
(its bulk flow leaves that range in all 31 rollouts), while a linear
model in a POD codec's latent space passes it and outranks Hankel DMD
(skill horizon 11 against 9; see [Latent models](docs/models.md#latent-models)). The first generative
model, latent flow matching, reaches horizons of 68-77, and one of its
three kept checkpoints has the gate's 80% of usable rollouts (60 of 62;
see [Pooled rollouts](docs/evaluation.md#pooled-rollouts)). Its hyperparameter search is next; Hankel DMD
stays canonical until the switch is decided after it. Serving is built: the
canonical model is promoted from the experiment store to a model registry
on the tracking server and served by a FastAPI service that streams
forecasts, on a local Kubernetes cluster that Argo CD deploys from
`main`, monitored by Prometheus, its alerts mailed (see [Serving](docs/serving.md#serving)).

## Documentation

This README is the overview. The design record lives in `docs/`, one
document per topic. Each document explains its decisions with the
measurements behind them.

| document | covers |
|---|---|
| [Data and pipeline](docs/data.md) | the DNS the data comes from, the grid, the zarr store, DVC and the pipeline that trains, scores and gates the canonical model, reproducibility |
| [Exploratory data analysis](docs/eda.md) | the analysis suite's checks (incompressibility, spectra, autocorrelation, stationarity, DMD, POD, SPOD), running it, videos |
| [Evaluation and model selection](docs/evaluation.md) | the train / val / test split, the forecast scores, how candidates are ranked and gated, the sensitivity check, the relation to the literature |
| [Training](docs/training.md) | the Hydra config, normalization statistics, experiment tracking |
| [Models](docs/models.md) | the baselines, DMD, Hankel DMD, the U-Net and its searches, the codecs, the latent models |
| [Serving and deployment](docs/serving.md) | promotion, the forecast API, serve parity, the image, Kubernetes, continuous deployment, monitoring |
| [Infrastructure](docs/infrastructure.md) | tests, logging, parallel backends, Docker and the tracking stack |

Comments in the code that cite a section as `README, "<section>"`
predate this split. Every such section now lives in one of the documents
above, under the same name, except three in `docs/evaluation.md`: "How
candidates are ranked" is now "The selection rule", "Forecast evaluation"
is "Forecast scores", and "The stride" is part of "Skill from many
starts".

## Setup

This project uses [uv](https://docs.astral.sh/uv/) for dependency management.

```bash
uv sync
uv run pre-commit install
```

**GPU.** A plain `uv sync` installs the CPU build of JAX. For training on an
NVIDIA GPU add the `gpu` extra (CUDA 13 wheels, a few GB; needs a recent
driver, no separate CUDA toolkit):

```bash
uv sync --extra gpu          # add --extra ray if you use the Ray backend:
                             # `uv sync` is exact and removes unlisted extras
uv run python -c "import jax; print(jax.devices())"   # [CudaDevice(id=0)]
```

The default Docker image is CPU-only; see [GPU image](docs/infrastructure.md#gpu-image) under Docker.

**Kubernetes.** `deploy/install-tools.sh` installs the pinned kind, kubectl,
helm, kubeconform, argocd and promtool into `~/.local/bin`, each checked
against its release's checksum (see [Kubernetes](docs/serving.md#kubernetes) under Serving).
`train.py` sets `XLA_PYTHON_CLIENT_PREALLOCATE=false` (and `app-gpu` sets it in
the container): JAX's default of preallocating 75% of GPU memory fails under
WSL with the desktop on the same GPU, and retries with a burst of
out-of-memory errors.

Pre-commit hooks ([pre-commit-hooks](https://github.com/pre-commit/pre-commit-hooks):
whitespace/EOF/YAML-TOML-JSON/large-file/merge-conflict/case-conflict checks,
plus [ruff](https://docs.astral.sh/ruff/) lint + format) run automatically on
`git commit`. Run them on demand with:

```bash
uv run pre-commit run --all-files
```

## Project layout

```
src/mhd_surrogate/   importable package, split by pipeline stage
  data/              dataset, grid, normalization, climatology, versioning, conversion
  analysis/          fields, summary, spectral
  training/          mlflow_utils, tracking, startup, export, mlflow_model, run, scoring, gating, trainer, tuning,
                     mlflow_codec, codec_run
  evaluation/        protocol, metrics, quantities, stability, usable, selection, rollout, gate, diagnostics, ensemble, pooled, evaluate,
                     bootstrap, reconstruction, reference, sensitivity
  models/            base (interface), baselines, snapshots, dmd, hankel_dmd, neural, unet, registry,
                     codec (codec interface + registry), pod_codec, latent, latent_linear, flow, latent_flow
  serving/           promotion, fetch, stream, schemas, app, client, metrics
  utils/             logging_config, parallel, jax_cache, jax_determinism, hydra_resolvers
scripts/             CLI entry points, same split (plus viz/)
  data/              explore_data, convert_to_zarr, compute_stats, compute_climatology
  analysis/          check_*.py, run_all_checks, benchmark_backends
  viz/               make_video, make_all_videos, make_forecast_video
  training/          train, tune, train_codec
  evaluation/        check_rollout_stability, evaluate_checkpoint, gate_checkpoint, compare_multistart, compute_reference_crps,
                     compute_context_reference_crps, check_sensitivity
  serving/           promote, fetch_model, check_parity, image_tag, smoke_model, smoke_check
tests/               mirrors src/ and scripts/ (data/, analysis/, training/, evaluation/, models/, serving/, utils/, viz/)
deploy/              Kubernetes: kind/ (the local cluster), k8s/ (Kustomize base, overlays,
                     smoke-check, monitoring),
                     argocd/ (Argo CD install + Applications), install-tools.sh, validate.sh
dvc.yaml, dvc.lock  data pipeline (raw -> zarr -> stats, climatology, the references' CRPS) and its pinned hashes
data/raw.dvc         DVC pointer to the raw .npy files (.dvc/ holds the remote config)
docs/                the design record, one document per topic (see "Documentation")
configs/             Hydra tree: config.yaml (tune.yaml for the search, train_codec.yaml for codecs) + data/, dataset/, normalization/, model/, codec/, evaluation/, mlflow/, search/ groups
  analysis/          plain-YAML configs (split.yaml, grid.yaml)
```

New code goes under the subpackage/subdirectory matching its pipeline stage,
with its tests in the mirrored `tests/` subdirectory. `configs/analysis/` is
the home for the plain-YAML (non-Hydra) configs the data/analysis scripts
read directly — including `split.yaml`, which every `scripts/analysis/*.py`
script consumes — while everything Hydra composes for training lives in the
rest of `configs/`. Scripts are run from the repo root (`uv run
scripts/analysis/check_split.py`), since data and config paths are relative
to it.
