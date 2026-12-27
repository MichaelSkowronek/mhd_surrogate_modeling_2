# Models

The baselines, DMD, Hankel DMD, the U-Net, the codecs and the latent models,
with their sweeps and searches.

## Where the models stand

| model | role | where |
|---|---|---|
| persistence, mean field | the baselines every model has to beat | [Baselines](#baselines) |
| DMD, rank 750 | the first model with dynamics, replaced by Hankel DMD | [DMD](#dmd) |
| Hankel DMD, 4 delays, rank 1000 | canonical until 2026-12-25, the model flow matching had to beat | [Hankel DMD](#hankel-dmd) |
| U-Net, input noise 0.1 | the neural baseline; fails the gate, its bulk flow leaving the drift band in all 31 pooled rollouts | [U-Net](#u-net) |
| POD codec, rank 750 | the latent space of the canonical model; its rank was chosen by the models trained on it | [Codecs](#codecs-latent-spaces) |
| latent_linear, window 4 | passed Hankel DMD's gate and outranked it (mean CRPS 0.450 against 0.466), but couldn't replace it: it fails the [challenger condition](evaluation.md#the-challenger-condition), decaying like Hankel DMD and worse than the context climatology (-0.065) | [Latent models](#latent-models) |
| latent flow matching | **canonical** since 2026-12-25: the DVC pipeline's model, the one served. The winner of its [search](#the-flow-matching-search), all 5 of whose recipe's seeds pass, at a median mean CRPS of 0.321; the served one, seed 0, has 0.318 ([The switch](#the-switch-2026-12-25)) | [Latent flow matching](#latent-flow-matching) |

Their current scores, by the current rule, are in [Reference
checkpoints](evaluation.md#reference-checkpoints), and those on the test
dataset in [The outcome](evaluation.md#the-outcome).

The sections below are a record, each result judged by the rule of its
date ([decision log](evaluation.md#decision-log)): the skill horizon
counted leads under an RMSE of 0.5 until 2026-10-27, the skill came from
the one forecast from frame 80 until 2026-11-25, stability from that
837-step forecast until 2026-11-27 and the guardrails until 2026-12-01,
and stable candidates ranked by the skill horizon until 2026-12-09. A
sweep's "Selected" line follows its date's rule; DMD's rank and Hankel
DMD's delays and rank, chosen that way, haven't been re-ranked under the
current one.

## Baselines

Every model implements one interface (`src/mhd_surrogate/models/base.py`):
`fit` on the train datasets, `predict(context, n_steps)` under the forecast
protocol, and `save`/`load` of a checkpoint directory (`model.json` naming the
model, plus its arrays), so `models/registry.py` can build a model from its
`model` config group or load any checkpoint by name. Models take and return
raw velocity fields; one that wants normalized inputs normalizes internally,
so every model is scored in the same units.

`parameter_count()` answers "how many parameters does it have": the numbers
the model learned from the training data and forecasts with -- a network's
weights, DMD's modes and dynamics (complex entries count twice), the mean
field's field. Normalization statistics don't count, as a network's input
normalization usually doesn't. Every run logs it as `n_parameters`, both as a
metric (a sortable column in the runs table) and as a param of the logged
model, next to the model config it follows from.

The two baselines bracket what a real model has to do:

- **Persistence** (`model=persistence`) repeats the last context frame. It is
  the best simple forecast one step ahead and useless once the flow has
  decorrelated.
- **Mean field** (`model=mean_field`, the default) predicts the per-pixel
  temporal mean of all 7,115 training steps at every lead time --
  "climatology". Its parameters are the mean field, so it is fitted, saved
  and logged like any other model, not computed as a data-pipeline output. The
  fit streams the train datasets in chunks and sums them on JAX's default
  device (the GPU with the `gpu` extra): 13 s, almost all of it zarr reads.

`train.py` logs, per run: the checkpoint as a logged MLflow model (see
[Experiment tracking (MLflow)](training.md#experiment-tracking-mlflow)),
`fit_seconds`, `n_parameters`, every scalar score as a `val.*` metric (and
`train.<dataset>.*`, below), and the RMSE curve as the `val.rmse` history
with step = lead time (one batched request rather than 837); on validation
also the pooled rollouts' scores (`val.rollouts`,
`val.usable_rollout_fraction`, the `val.rollout_*` medians; since
2026-11-27), their CRPS to the end of the data as the `val.rollout_crps`
history (with `val.rollout_crps_starts`) and every rollout's own scores as
the artifact `rollouts/val.json`. Scores that are undefined for a model (the
oscillation period of a forecast with no oscillation) are left out and named
in the log. Each scored dataset also gets two timings:
`<prefix>.eval_seconds`, the whole evaluation (reading the targets,
forecasting, scoring), and `<prefix>.forecast_seconds_per_frame`, the
model's `predict` call alone divided by the number of forecast frames -- the
surrogate's cost per step, comparable across datasets of different lengths
and against the solver's. The timings are MLflow metrics only, not part of
the scores written to the DVC stage's `metrics.json`: wall-clock times
differ from run to run, and that file must reproduce exactly.

Validation results (`re16k_t400_6`, 837 scored steps; RMSE in units of the
training std):

| | persistence | mean field | different realization* | probabilistic climatology† | context climatology‡ |
|---|---|---|---|---|---|
| RMSE at lead 1 / 10 / 40 | 0.51 / 1.40 / 1.23 | 0.91 / 0.90 / 0.89 | -- | -- | -- |
| RMSE, mean over all leads | 1.24 | 0.96 | -- | -- | -- |
| CRPS (absolute error) at lead 1 / 10 / 40 | 0.28 / 0.98 / 0.84 | 0.64 / 0.64 / 0.65 | -- | 0.45 / 0.45 / 0.45 | 0.45 / 0.45 / 0.41 |
| energy / enstrophy error | 2% / 11% | 29% / 76% | <1% / <3% | -- | -- |
| divergence ratio | 1.14 | 0.16 | ~1 | -- | -- |
| spatial spectrum distance (x / y) | 0.08 / 0.05 | 3.9 / 2.6 | 0.02-0.03 / 0.01-0.03 | -- | -- |
| `u_y` period error / peak power ratio | undefined / 0 | undefined / 0 | 0.15-0.19 / 0.95-1.14 | -- | -- |

\* train datasets 0 and 10 scored against the validation targets, from
[Forecast scores](evaluation.md#forecast-scores): the right dynamics, the wrong phase.
† every 10th frame of the training datasets as an ensemble, its fair CRPS
(not an absolute error) at the same frames: the reference of the CRPS skill
score, not a model (see [Against a probabilistic climatology](evaluation.md#against-a-probabilistic-climatology)). Against it
persistence scores a skill score of ~0.37 at lead 1 and the mean field
~-0.43 at every lead: a point forecast pays for having no spread.
‡ the context's 80 frames as an ensemble, its fair CRPS at the same
frames: the reference of the context skill score, which a challenger has
to beat ([The challenger condition](evaluation.md#the-challenger-condition)),
not a model (see [Against the context](evaluation.md#against-the-context)). From this start it is no better than the
climatology over the first 10 leads, and a skill score of ~0.09 better
past lead 40.

**Sanity check on training data.** The same evaluation also runs on the
training datasets listed in `evaluation.train_datasets` (`re16k_t400_0` by
default; ~35-50 s each), logged as `train.<dataset>.*`. It answers what
validation alone can't: whether a model can fit its own training data at all
(if not, it's a bug or too little capacity, and tuning is pointless) and how
large the train/validation gap is (memorizing trajectories instead of
learning dynamics). It is a diagnostic, not a basis for decisions (see
[Train / val / test split](evaluation.md#train--val--test-split)). The flow
is chaotic, so even on its own training trajectories a rollout decorrelates
after a few dozen steps: the gap shows at short lead times and in the
physics scores, not in late-lead RMSE. For the baselines it is a plumbing
check, and comes out as expected:

| | persistence, train / val | mean field, train / val |
|---|---|---|
| RMSE at lead 1 | 0.47 / 0.51 | 0.96 / 0.91 |
| RMSE, mean over all leads | 1.20 / 1.24 | 0.95 / 0.96 |
| energy error | 1% / 2% | 29% / 29% |
| spatial spectrum distance (x) | 0.09 / 0.08 | 3.9 / 3.9 |

The mean field, which averages over this dataset among the 7, is only
marginally better on it, and persistence, which has nothing to fit, scores
the same on both: neither has anything to memorize, so neither has a gap.

Neither baseline had any skill at the RMSE threshold of 0.5 (persistence was
already at 0.51 one step ahead); on the CRPS, at 0.32, persistence has one
step (0.28) and the mean field none. Persistence beats the mean field only
at lead 1 and keeps realistic snapshot statistics but no dynamics; the mean
field has the lower pointwise error from lead ~2 on but no small scales,
almost no divergence and no oscillation. A useful surrogate has to beat
persistence early and the mean field late while scoring near the "different
realization" column on the diagnostics.

## DMD

```bash
uv run --extra gpu scripts/training/train.py model=dmd             # rank 750
uv run --extra gpu scripts/training/train.py model=dmd model.rank=100
```

Dynamic Mode Decomposition (`src/mhd_surrogate/models/dmd.py`) fits the best
linear operator `A` (least squares, `z_{t+1} ~= A z_t`) to the training
snapshots and forecasts by applying it repeatedly -- the simplest model with
dynamics, between the baselines (none) and a nonlinear network. The EDA
already showed DMD capturing the flow's coherent ~24-40 step oscillation; as a
forecaster it can carry that forward, but not the turbulence.

- **State:** each frame as a fluctuation about the pooled training mean,
  scaled per channel by the fluctuation's RMS so `u_x` and `u_y` weigh the
  same in the SVD, channels and space flattened (~292k entries). The mean and
  the scale are fitted by the model itself.
- **Fit:** projected exact DMD over the 7 training datasets, with snapshot
  pairs formed within each dataset only (7,108 pairs, never across a dataset
  boundary). The snapshot matrix is too large to factorize directly, so it
  uses the method of snapshots: the 7,115 x 7,115 Gram matrix of all frames
  gives the POD basis (truncated to `rank`) and the reduced operator. The
  Gram matrix is computed with JAX on the GPU in column blocks of equal width
  (the last zero-padded), so the matmul is compiled and autotuned once
  (~45 s), not once per block shape. The Gram matrix squares the singular
  values, so with float32 frames they're resolved only down to ~3e-4 of the
  largest; values below 1e-3 are treated as zero.
- **Forecast:** the last context frame (window 1) is projected onto the basis,
  evolved with the reduced operator's eigendecomposition, and mapped back.
  Eigenvalues outside the unit circle would blow the forecast up over 837
  steps, so `stabilize` moves them onto it (none needed it at rank 100).
- **Cost:** the fit holds all training frames in RAM (8.3 GB, ~14 GB peak)
  and takes ~105 s, mostly the one-off compile and the eigendecomposition of
  the Gram matrix; it logs `fit.rank`, `fit.explained_variance` (0.90 at rank
  100), `fit.unstable_modes` and `fit.n_pairs`.

At rank 100, its first fit (the default is now rank 750, selected by the
sweep below), DMD is the first model with skill (an RMSE horizon of 4,
where both baselines have none) and beats both baselines in pointwise
error at every lead (RMSE 0.37 / 0.65 / 0.80 at leads 1 / 10 / 40), and
the first whose forecast oscillates: its `u_y` period is off by 0.20, at
the edge of what a different realization of the flow scores (0.15-0.19),
but at 22% of the true power the oscillation is strongly damped. Being
linear and rank-truncated, it predicts a smoothed version of the
large-scale vortex street and none of the small scales (spectrum distance
2.9, energy 26% low, enstrophy 73%) -- the forecast video shows exactly
that. The training-set check shows a real gap at short leads and in the
oscillation (RMSE horizon 9 on the training dataset, period error 0.04
against 0.20): the fitted modes describe the training realizations'
oscillation better than an unseen one's.

### Rank sweep

```bash
uv run --extra gpu scripts/training/train.py -m model=dmd model.rank=25,50,100,150,200,300,500
uv run --extra gpu scripts/training/train.py -m model=dmd model.rank=750,1000
```

A Hydra multirun (`-m`): one training run per rank, in one process, each
logged to MLflow as its own run named after its overrides (`dmd
model.rank=50`) and tagged with the sweep (`tags.sweep`, the timestamp of its
`outputs/multirun/<date>/<time>/` directory, plus `tags.sweep_job`), so the
UI's filter `tags.sweep = '...'` shows one sweep side by side. The jobs share
the process, so the Gram matmul is compiled once: the first fit takes ~95 s,
the rest ~55 s, and the 7 ranks ran in ~15 minutes; the trend was still
improving at 500, so 750 and 1000 followed in a second sweep. Validation
results:

| rank | explained variance | RMSE lead 1 / 10 / 40 | RMSE mean | skill horizon | spectrum distance (x) | `u_y` period error / peak ratio |
|---|---|---|---|---|---|---|
| 25 | 0.77 | 0.53 / 0.68 / 0.73 | 0.80 | 0 | 3.09 | 0.16 / 0.30 |
| 50 | 0.85 | 0.45 / 0.65 / 0.82 | 0.84 | 3 | 2.95 | 0.19 / 0.35 |
| 100 | 0.90 | 0.37 / 0.65 / 0.80 | 0.83 | 4 | 2.92 | 0.20 / 0.22 |
| 150 | 0.93 | 0.32 / 0.68 / 0.80 | 0.84 | 4 | 2.85 | 0.18 / 0.27 |
| 200 | 0.94 | 0.30 / 0.68 / 0.83 | 0.85 | 4 | 2.84 | 0.19 / 0.24 |
| 300 | 0.96 | 0.28 / 0.64 / 0.78 | 0.83 | 4 | 2.76 | 0.18 / 0.21 |
| 500 | 0.97 | 0.26 / 0.64 / 0.71 | 0.82 | 5 | 2.71 | 0.17 / 0.17 |
| **750** | 0.98 | 0.26 / 0.62 / 0.68 | 0.81 | 5 | 2.66 | 0.14 / 0.16 |
| 1000 | 0.99 | 0.26 / 0.63 / 0.65 | 0.80 | 4 | 2.61 | 0.14 / 0.18 |

What the sweep shows:

- **Short leads improve with rank up to ~500, then saturate** (lead 1: 0.53
  -> 0.26, flat from 500 on), and the small-scale content keeps improving
  slowly (spectrum distance 3.09 -> 2.61) -- more modes start the forecast
  closer to the true state. **Past ~500 overfitting begins:** on the training
  dataset lead-1 RMSE keeps falling (0.22 -> 0.20 -> 0.19 at 500/750/1000)
  while validation stays at 0.26, and rank 1000 loses a skill step. The extra
  modes fit the training realizations, not the dynamics.
- **The mean RMSE over all leads barely moves (0.80-0.85), and the lowest
  rank scores best.** After a few dozen steps every forecast has
  decorrelated, and a smoother, lower-rank forecast sits closer to the mean,
  which is what pointwise error rewards there. Selecting by mean RMSE would
  pick the model with the least structure -- the reason mean RMSE isn't a
  selection metric ([The CRPS, averaged over the
  leads](evaluation.md#the-crps-averaged-over-the-leads)).
- **The oscillation scores don't separate the ranks.** The period error
  (0.16-0.20) is within what a different realization scores (0.15-0.19), and
  the peak power ratio (0.17-0.35) moves without a trend: on a single
  validation realization those differences are noise.
- Energy error (~26%) doesn't depend on rank: the missing energy is in the
  turbulence no linear model carries forward, not in the truncated modes.

**Selected: rank 750**, by the ranking rule of the time (the skill horizon,
then the RMSE at lead 10): 500 and 750 tie on skill horizon (5), 750 wins
the tie-break on RMSE at lead 10 (0.62 vs 0.64), and its physics scores stay
within the guardrails of the previous default, rank 100 (energy +0.002,
enstrophy -0.001, spectra better). The margin over 500 is small enough to be
realization noise; the rule, not the margin, decides. The cost is size: the
rank-750 checkpoint and logged model are ~880 MB (rank 500: ~590 MB, rank
100: ~117 MB).

## Hankel DMD

```bash
uv run --extra gpu scripts/training/train.py model=hankel_dmd    # 4 delays, rank 1000
uv run --extra gpu scripts/training/train.py model=hankel_dmd model.delays=32 model.rank=1500
```

Time-delay (Hankel) DMD (`src/mhd_surrogate/models/hankel_dmd.py`) is DMD on
the last `delays` frames instead of one: the model's `window` is `delays`.
Plain DMD has to read where the flow is going from a single frame, and a
snapshot of a standing pattern doesn't say whether its amplitude is rising or
falling; a few frames of history do. It answers the question the protocol's
80-step context was sized for -- does more context help? -- so `delays` can
go up to 80.

- **POD first, then delays.** Delay-embedding the raw frames would make the
  state `delays` x ~292k entries and its POD basis ~880 MB *per delay* at rank
  750 (~70 GB at 80 delays, in RAM and as a checkpoint). Instead each frame is
  reduced to its coefficients in plain DMD's POD basis (`spatial_rank` modes,
  750 by default, plain DMD's selected rank), and the delays are taken of
  those: a state of at most 80 x 750 = 60k entries. Only the one spatial
  basis is stored at full size; the delay basis is `delays` x `spatial_rank`
  x `rank` (12 MB at the defaults, ~360 MB at 80 delays and rank 1500). The
  price is that the delays see each frame's 750-mode projection, not the
  frame -- 98% of the variance; the rest is small-scale content no linear
  model carries forward anyway. This is the usual way to apply Hankel DMD to
  high-dimensional fields.
- **Fit, from the same Gram matrix.** Everything comes from the one Gram
  matrix plain DMD computes, in one pass over the frames: the spatial basis,
  every frame's coefficients (`G[:, before] V S^-1`, no second pass), and the
  delay states' Gram matrix as a sum of shifted blocks of the coefficients'
  inner products -- the (pairs x 60k) delay matrix is never formed. Delay
  states never reach across a dataset boundary, so each dataset loses its
  first `delays - 1` frames as starting points (at 80 delays, 553 of the
  7,108 pairs). Then projected exact DMD on the delay states, truncated to
  `rank`, and `stabilize` as in DMD. It logs `fit.spatial_explained_variance`
  (of the frames, kept by the spatial basis) and
  `fit.delay_explained_variance` (of the delay states, kept by the delay
  basis), besides `fit.rank`, `fit.delays`, `fit.unstable_modes` and
  `fit.n_pairs`.
- **Two exact checks.** With `delays=1` it is plain DMD at
  `min(rank, spatial_rank)` exactly (the coefficients of the "before" frames
  are already orthogonal, so the delay POD changes nothing); a test checks
  that, and on the real data `delays=1, rank=750` reproduces plain DMD rank
  750's validation scores. A second test is a standing wave -- one pattern
  whose amplitude oscillates -- which no one-frame linear model can forecast
  and two delays forecast exactly.
- **Two ranks.** `spatial_rank` bounds what any frame can represent; `rank`
  is the dynamics' dimension, now over `delays` x `spatial_rank` features fit
  from ~7k pairs, so it has to be truncated (plain DMD already overfit past
  rank ~500).

### Delay sweep

```bash
uv run --extra gpu scripts/training/train.py -m model=hankel_dmd \
    model.delays=2,4,8,16,32,80 model.rank=250,500,750,1000,1500
```

The two axes interact -- more delays need more modes to hold the same
information -- so the sweep is a grid, not one axis at a time: 30 runs in
one Hydra multirun (~3.4 min each, ~1 h 40 min; the fit is ~2 min, the rest
scoring), `spatial_rank` fixed at 750. `delays=1` isn't in the grid: it is
plain DMD, checked separately (above). Validation results, with the
incumbent, plain DMD rank 750, for reference:

| delays | rank | RMSE lead 1 / 10 / 40 | RMSE mean | skill horizon | skill on train | energy / enstrophy error | spectrum distance (x) | `u_y` period error / peak ratio |
|---|---|---|---|---|---|---|---|---|
| *1 (plain DMD)* | *750* | *0.26 / 0.619 / 0.68* | *0.81* | *5* | *11* | *0.27 / 0.73* | *2.66* | *0.14 / 0.16* |
| 2 | 250 | 0.31 / 0.679 / 0.80 | 0.85 | 4 | 12 | 0.26 / 0.73 | 2.79 | 0.20 / 0.21 |
| 2 | 500 | 0.29 / 0.604 / 0.66 | 0.81 | 4 | 11 | 0.26 / 0.73 | 2.70 | 0.14 / 0.22 |
| 2 | 750 | 0.27 / 0.579 / 0.62 | 0.79 | 6 | 12 | 0.26 / 0.73 | 2.66 | 0.11 / 0.21 |
| 2 | 1000 | 0.25 / 0.574 / 0.61 | 0.78 | 7 | 13 | 0.26 / 0.72 | 2.63 | 0.12 / 0.22 |
| 2 | 1500 | 0.23 / 0.612 / 0.58 | 0.78 | 7 | 14 | 0.26 / 0.72 | 2.66 | 0.07 / 0.12 |
| 4 | 250 | 0.36 / 0.681 / 0.80 | 0.85 | 3 | 13 | 0.27 / 0.74 | 2.80 | 0.19 / 0.14 |
| 4 | 500 | 0.32 / 0.575 / 0.65 | 0.79 | 5 | 10 | 0.26 / 0.73 | 2.66 | 0.10 / 0.13 |
| 4 | 750 | 0.30 / 0.600 / 0.62 | 0.79 | 6 | 13 | 0.26 / 0.73 | 2.63 | 0.09 / 0.15 |
| **4** | **1000** | 0.28 / 0.571 / 0.58 | 0.78 | **7** | 13 | 0.26 / 0.73 | 2.62 | 0.04 / 0.17 |
| 4 | 1500 | 0.25 / 0.618 / 0.66 | 0.80 | 6 | 15 | 0.26 / 0.73 | 2.63 | 0.01 / 0.09 |
| 8 | 250 | 0.39 / 0.674 / 0.66 | 0.80 | 4 | 10 | 0.26 / 0.73 | 2.73 | 0.14 / 0.12 |
| 8 | 500 | 0.35 / 0.624 / 0.61 | 0.78 | 4 | 10 | 0.26 / 0.72 | 2.67 | 0.10 / 0.17 |
| 8 | 750 | 0.34 / 0.627 / 0.60 | 0.76 | 4 | 12 | 0.23 / 0.69 | 2.59 | 0.09 / 0.21 |
| 8 | 1000 | 0.32 / 0.629 / 0.58 | 0.75 | 5 | 14 | 0.24 / 0.70 | 2.55 | 0.10 / 0.28 |
| 8 | 1500 | 0.29 / 0.627 / 0.59 | 0.75 | 6 | 24 | 0.25 / 0.71 | 2.54 | 0.10 / 0.25 |
| 16 | 250 | 0.43 / 0.672 / 0.71 | 0.77 | 2 | 8 | 0.25 / 0.71 | 2.61 | 0.19 / 0.12 |
| 16 | 500 | 0.39 / 0.656 / 0.67 | 0.76 | 4 | 12 | 0.24 / 0.69 | 2.60 | 0.13 / 0.39 |
| 16 | 750 | 0.36 / 0.628 / 0.55 | 0.73 | 3 | 14 | 0.23 / 0.68 | 2.51 | 0.06 / 0.44 |
| 16 | 1000 | 0.35 / 0.628 / 0.59 | 0.74 | 4 | 14 | 0.24 / 0.69 | 2.47 | 0.08 / 0.25 |
| 16 | 1500 | 0.34 / 0.626 / 0.62 | 0.75 | 4 | 15 | 0.23 / 0.68 | 2.38 | 0.07 / 0.26 |
| 32 | 250 | 0.47 / 0.666 / 0.76 | 0.77 | 2 | 12 | 0.21 / 0.65 | 2.45 | 0.04 / 0.21 |
| 32 | 500 | 0.44 / 0.618 / 0.62 | 0.75 | 3 | 18 | 0.21 / 0.65 | 2.40 | 0.11 / 0.36 |
| 32 | 750 | 0.42 / 0.648 / 0.58 | 0.77 | 3 | 15 | 0.23 / 0.67 | 2.35 | 0.16 / 0.39 |
| 32 | 1000 | 0.40 / 0.637 / 0.72 | 0.79 | 3 | 14 | 0.25 / 0.70 | 2.33 | 0.19 / 0.22 |
| 32 | 1500 | 0.38 / 0.634 / 0.54 | 0.74 | 3 | 32 | 0.22 / 0.65 | 2.21 | 0.13 / 0.57 |
| 80 | 250 | 0.53 / 0.625 / 0.73 | 0.92 | 0 | 14 | 0.23 / 0.66 | 2.31 | 0.21 / 0.34 |
| 80 | 500 | 0.49 / 0.632 / 0.77 | 0.92 | 1 | 15 | 0.21 / 0.64 | 2.14 | 0.22 / 0.28 |
| 80 | 750 | 0.47 / 0.653 / 0.70 | 0.85 | 2 | 25 | 0.21 / 0.62 | 2.03 | 0.20 / 0.44 |
| 80 | 1000 | 0.47 / 0.609 / 0.61 | 0.80 | 2 | 46 | 0.17 / 0.59 | 1.97 | 0.04 / 0.68 |
| 80 | 1500 | 0.45 / 0.627 / 0.70 | 0.82 | 2 | 55 | 0.21 / 0.62 | 1.87 | 0.19 / 0.28 |

What the sweep shows:

- **A little context helps.** Two or four delays lift the skill horizon from 5
  to 7 and RMSE at lead 10 from 0.62 to 0.57 -- the first real step beyond
  plain DMD -- provided the rank grows with them (at rank 250 and 500 they
  don't beat it). The history tells the linear operator which way the
  coherent oscillation is moving, which a single frame doesn't.
- **More context hurts the short horizon.** At a fixed rank, lead-1 RMSE
  rises steadily with the delays (rank 1000: 0.25 at 2 delays, 0.47 at 80)
  and the skill horizon falls to 0-2 at 80: the modes are spent on history
  instead of resolving the current state. Raising the rank doesn't buy it
  back, it **overfits**: at 80 delays the training dataset's skill horizon
  climbs to 46-55 while validation stays at 2, the same pattern as plain DMD
  past rank 500, much stronger.
- **More context helps the long horizon and the physics.** Long-delay models
  stay closer to the attractor: spectrum distance 2.66 -> 1.87, energy error
  0.27 -> 0.17, enstrophy 0.73 -> 0.59, mean RMSE down to 0.73 at 16 delays.
  The pointwise track is lost early, but the forecast keeps more of the
  flow's small scales instead of relaxing to a smooth mean. Under the
  selection rule the physics scores are guardrails, not objectives, so this
  doesn't pick the model -- but it's the trade-off a nonlinear model would
  have to break, and worth remembering when choosing its window.
- **Rank 250 is too few** at 2-8 delays: the spectrum distance is more than
  0.05 worse than the incumbent's, failing the guardrail. Stabilization was
  needed only at 80 delays and the two lowest ranks (1-2 modes); every other
  fit was stable as fitted.

**Selected: 4 delays, rank 1000**, by the ranking rule of the time (the
skill horizon, then the RMSE at lead 10): three runs tie on skill horizon
(7) -- 2 delays at rank 1000 and 1500, 4 delays at rank 1000 -- and 4 delays
wins the tie-break on RMSE at lead 10 (0.571 vs 0.574 and 0.612). Its
physics scores are all within the guardrails of the incumbent, plain DMD
rank 750 (energy -0.002, enstrophy -0.004, spectra slightly better). As with
the rank sweep, the margin over 2 delays is realization noise; the rule, not
the margin, decides. It replaced plain DMD as the canonical model (the DVC
`train` stage) until 2026-12-25, when flow matching replaced it ([The
switch](#the-switch-2026-12-25)); the checkpoint is ~890 MB, the rank-750
spatial basis plus a 12 MB delay basis. That makes it the largest model here by
parameter count: 224M, 98% of them the spatial basis (292k entries x 750
modes), against the default U-Net's 7.8M. A linear model of a 292k-entry state
pays for its modes in full resolution; the network shares its 3x3 kernels
across the grid.

## U-Net

```bash
uv run --extra gpu scripts/training/train.py model=unet
uv run --extra gpu scripts/training/train.py model=unet model.rollout_steps=4 model.training.batch_size=4
uv run --extra gpu scripts/training/train.py model=unet resume=outputs/<date>/<time>  # after a crash
```

The first neural surrogate: a U-Net that maps the last `window` frames to
the next one and forecasts autoregressively, feeding its predictions back
in. The code is split so a second network (an FNO, say) only adds the
network:

- `models/unet.py`: the network (`UNet`) and `UNetSurrogate`, which plugs it
  into the shared machinery.
- `models/neural.py`: `AutoregressiveSurrogate`, everything that isn't the
  network (normalization, constant pixels, residual update, rollout loss,
  forecasting, checkpoint).
- `training/trainer.py`: the training loop (optimizer, batches, early
  stopping, resumable state, divergence checks), generic over the network.

**The network.** An encoder-decoder of (3x3 conv, GroupNorm, GELU) blocks,
`depth` levels with `base_channels * 2**level` channels, max-pooling down,
transposed convolutions up, skip connections between levels of the same
resolution. GroupNorm rather than BatchNorm: no running statistics, and it
works at the batch sizes these frames force (8). At the defaults (base 32,
depth 4) it has 7.8M parameters, and its bottleneck (72 x 8 cells) sees most
of the domain.

**The surrogate.**
- *Input:* the last `window` normalized frames stacked as channels, plus two
  coordinate channels. Convolutions are translation-equivariant, but this
  domain isn't homogeneous: it has an inlet, an outlet and two walls.
  Frames are padded from 1151 x 127 to a multiple of `2**depth` (1152 x 128)
  by repeating the edge (zero velocity at a wall), and cropped back after.
- *Output:* the change from the newest frame (`next = last + network(...)`).
  The output layer is zero-initialized, so the untrained model *is*
  persistence, the sane baseline, rather than noise.
- *Normalization* is fitted in `fit`, like DMD's: each channel's mean and std
  over every training frame and pixel. The loss is then in the same
  per-channel units the forecast RMSE is scored in.
- *Constant pixels:* pixels that never change in the training data (both
  walls; the inlet's u_y) are reset to their value after every step. The
  boundary conditions then hold exactly over an 840-step rollout instead of
  drifting, and the loss isn't spent on them.

**Training** (`model.training.*`, `training/trainer.py`):
- *Loss:* the MSE of a `rollout_steps`-step autoregressive rollout from
  `window` true frames. `rollout_steps=1` is one-step teacher forcing.
  Longer rollouts show the model its own compounding errors, which is what
  matters over a long forecast. Each step is rematerialized
  (`jax.checkpoint`), so memory grows by one step's activations at most, but
  time grows linearly (1.3 s/step for 4 steps at batch 8, vs 0.32 s for
  one).
- *Input noise* (`input_noise_std`, normalized units, 0.1 by default; see
  [Input noise](#input-noise-2026-10-07) for why that value):
  Gaussian noise on each training window's true input frames, the targets
  left clean, so the network learns to pull a perturbed state back toward
  the flow instead of carrying the perturbation on. A rollout feeds on its
  own imperfect outputs; training on slightly-off inputs is the standard
  cheap counter to the drift that follows (Sanchez-Gonzalez et al. 2020;
  Stachenfeld et al. 2022 for turbulence), much cheaper than a longer
  rollout loss. Constant pixels get none. The noise is drawn from a key the
  trainer derives from the seed and the step count, so a run is still
  reproducible and a resumed one draws the same noise.
- *Optimizer:* AdamW with gradients clipped by global norm; the learning
  rate warms up linearly, then decays by cosine over `max_epochs`.
- *Weight averaging* (`training.ema_decay`, off by default): an exponential
  moving average of the weights, updated after every optimizer step, is
  what's validated, early-stopped on, checkpointed and returned; the
  optimizer keeps training the raw weights. The raw weights move with every
  noisy batch, and for an autoregressive model that's enough to flip a long
  rollout between stable and unstable from one epoch to the next (see [Input
  noise](#input-noise-2026-10-07)); the average moves smoothly. It's part of
  the resumable training state.
- *Epochs* are `samples_per_epoch` windows (2048 of ~7k by default) drawn
  without replacement. An epoch is the unit of validation and
  checkpointing, so it's kept short enough that early stopping (and the
  hyperparameter search's pruning) can follow the curve.
- *Early stopping on validation:* every `eval_every` epochs the model is
  scored as [the selection rule](evaluation.md#the-selection-rule) scores a
  validation during training (the multi-start skill, and 8 rollouts of 3000
  steps judged with its neighbours'), as one number
  (`evaluation.metrics.selection_score`, whose docstring derives it). A
  validation's score is provisional until its 2 later neighbours are in, so
  its network is kept until then (with the best one already final); a
  stable epoch can still lose its lead to an unstable one after it.
  Training stops once the best validation so far is `patience` validations
  old, and the best one's network is the result. These are the same scores
  models are compared by, so early stopping is another decision made on
  validation. Of the windows that reach the usable threshold, those whose
  pooled rollouts are within the gate's and the challenger condition's
  limits rank first ([The limits in the
  ranking](evaluation.md#the-limits-in-the-ranking)); the spectra are left
  out because they're too slow to score every epoch. The final model is
  scored in full like every model.
- *Divergence:* a non-finite loss, or one above `max_loss`, raises
  `DivergenceError`, so the run is tagged `diverged`.
- *Speed:* `compute_dtype: bfloat16` runs the network in bf16 (parameters,
  optimizer and the residual sum stay float32): 177 vs 321 ms/step at
  batch 8 on the RTX 3060, peak GPU memory 2.2 vs 3.7 GB. Training frames
  stay in host RAM as float16 (`host_dtype`, ~4 GB for the 7 datasets) and a
  background thread moves the next batch to the GPU during the current step.
- *Reproducible:* the same config gives the same losses and scores, run to
  run, on the GPU (checked).

**What's logged.** Training curves go to MLflow with the optimizer step as
the step: `loss`, `grad_norm`, `lr` and `samples_per_second` every
`log_every` steps, and `epoch_loss`, `epoch_seconds` and
`val_monitor.{multistart_crps_mean,multistart_crps_skill_horizon,multistart_crps_lead_<n>,crps_skill_horizon,crps_lead_<n>,rollout_stable_steps,rollout_peak_ratio,rollouts,usable_rollouts,in_band_rollouts,selection_score,members}`
every epoch (the leads `evaluation.report_leads`, 1, 10, 40 and 100) with
the rollouts' logged medians (`rollout_<channel>_clim_offset`,
`rollout_windows_in_band`, `rollout_u_x_slow_std_ratio`, ...), with the
run's best validation so far (`best_epoch`, `best_selection_score`,
`best_usable_fraction`). After training, the model is checkpointed, logged
and scored like every model (`val.*`, `train.<dataset>.*`, `fit.*`, where
`fit.best_epoch`, `fit.usable_fraction` and `fit.stopped_early` come from
training), and `n_parameters` is the network's weights. Older runs log other
names: the `multistart_*` scores start on 2026-11-24 and the `rollout_*`
ones on 2026-11-27, which replaced `stable_steps`, `forecast_steps`,
`stable_members` and `best_stable_fraction`; the report leads were lead 10
alone until 2026-12-09; from 2026-11-27 to 2026-12-04 the scoring copied
`fit.usable_fraction` into `val.usable_fraction`, which the gate read; and
runs before #68 logged `n_parameters` as `fit.parameters`.

**Resuming.** Training state is saved after every epoch into the run's
output directory, `training_state/`. It holds the network, the optimizer
state, the batch sampler's RNG and the early-stopping bookkeeping, with
`state.json` written last and atomically. `resume=<output dir>` (with the
original overrides) puts Hydra back into that directory and continues from
the last completed epoch: the same MLflow run (tagged `resumed`), the log file
appended to, and the same batches an uninterrupted run would have drawn.
A resume with a different config is refused, both by the run record
(`training_state/mlflow_run.json`) and by the trainer's own fingerprint,
since the saved weights would belong to another run. Checked on the real data
by `kill -9`-ing a run after epoch 1 and resuming it.

**Costs.** Loading the training frames takes ~15 s and the first compile
~20 s; the persistent compilation cache removes the compile on later runs.
A cold compile can log CUDA out-of-memory warnings: XLA's convolution
autotuner tries algorithms with large workspaces, and they're harmless.
A validation's multi-start skill takes 37.5 s
([What it costs](evaluation.md#what-it-costs)). Host RAM, measured when a
validation was one 837-step forecast: ~6 GB while training (the float16
frames), ~8 GB during a validation, ~10 GB peak overall.

**Status.** Trained (precision check below), searched once (see [First
search](#first-search-2026-10-06)) and stabilized with input noise (see
[Input noise](#input-noise-2026-10-07)). Before the noise: on the short
horizon it beat Hankel DMD by a wide margin (skill horizon 15 vs 7), but
its long rollouts were unstable and it failed the physics guardrails. With
noise 0.1 it was stable over 3000-step rollouts (3 seeds of 3, then 4 of
5) and passed the guardrails of the time with skill horizon 10-12 on 3
draws of 5, so Hankel DMD stayed canonical (see [Robustness across
seeds](#robustness-across-seeds-2026-10-08)). Judged from every start, as
candidates are since 2026-11-27, it fails the gate: its bulk flow loses
~7%, so none of its 31 pooled rollouts stays in the climatological drift
band (mean CRPS 0.912, skill horizon 17; see [Usable
rollouts](evaluation.md#usable-rollouts-and-the-climatological-drift-band)).
The defaults in `configs/model/unet.yaml` are the hand-picked starting
point plus input noise 0.1 and the full 30-epoch schedule for every run
(patience 30, so early stopping never ends a run: stable steps flip between
epochs, and an early stop keeps an early lucky epoch and misses the
annealed ones; the best epoch is still the one kept). The
U-Net isn't a DVC stage: only the canonical model is.

### Precision check (bf16 vs float32)

```bash
uv run --extra gpu scripts/training/train.py model=unet model.training.max_epochs=15 seed=0
uv run --extra gpu scripts/training/train.py model=unet model.training.max_epochs=15 seed=1
uv run --extra gpu scripts/training/train.py model=unet model.training.max_epochs=15 seed=0 \
    model.compute_dtype=float32 model.host_dtype=float32
```

Before spending a search on bf16, a check that it doesn't cost quality: the
default config trained for 15 epochs in bf16 with two seeds (the
seed-to-seed spread is the yardstick) and fully in float32 (network compute
and the host frames) with the first seed. Validation:

| run | skill horizon | RMSE lead 1 / 10 / 40 | best epoch | energy / enstrophy error | spectrum distance (x / y) | skill on train | train time |
|---|---|---|---|---|---|---|---|
| bf16, seed 0 | **15** | 0.079 / 0.394 / 1.07 | 10 | 22.3 / 50.7 | 0.69 / 1.17 | 11 | 833 s (46 s/epoch) |
| bf16, seed 1 | 13 | 0.087 / 0.404 / 0.94 | 7 | 14.5 / 57.1 | 0.90 / 2.75 | 12 | 827 s (46 s/epoch) |
| float32, seed 0 | 13 | 0.076 / 0.368 / 0.73 | 15 | 11.0 / 65.3 | 0.83 / 2.48 | 12 | 1456 s (83 s/epoch) |
| *Hankel DMD (canonical)* | *7* | *0.281 / 0.571 / 0.58* | | *0.26 / 0.73* | *2.62 / 2.10* | *13* | |

**Verdict: bf16 stays.** On what the search and early stopping select by,
float32 is inside the bf16 spread: its selection score (12.73) ties seed 1's
(12.71), below seed 0's (14.72); so are both spectrum distances and the
train/validation gap. It falls outside the two seeds' range on RMSE at lead
10 and the energy error (better) and the enstrophy error (worse), but a
two-seed range is a weak yardstick -- a third bf16 seed would land outside
the range of the first two with probability 2/3 on any one metric -- and the
signs are mixed, which a systematic precision loss wouldn't give. The energy
and enstrophy errors also measure a rollout that has already blown up (see
below), where 11 vs 22 is a growth rate, not an accuracy. float32 costs 1.75x
per epoch, which in a fixed search budget is ~4 fewer trials.

**What the check showed about the model.** On the short horizon the U-Net
is far ahead of everything so far: skill horizon 13-15 against Hankel DMD's
7, RMSE at lead 1 0.08 against 0.28. But its **long rollouts are unstable**:
the energy error is 11-22 (Hankel DMD: 0.26) and the mean RMSE 4-6. Rolled
out past the validation dataset from its context (`seed 0` above), the
domain energy is 1.2x the true level in the first 100 steps, 6x by step 300
and still growing at step 1500, with no NaN: the classic drift of a network
trained only on one-step errors, which never sees its own outputs. Two other
things: the validation score is noisy from epoch to epoch (seed 0: 8.7,
7.6, 7.6, 9.7, 8.7, 9.7, 9.7, 7.6, 11.7, 14.7, ...), so early stopping picks
partly on noise; and the training dataset's skill (11-12) is no higher than
validation's, so the model isn't overfitting at this budget.

### Hyperparameter search (Ray Tune: Optuna + ASHA)

```bash
uv run --extra gpu --extra ray scripts/training/tune.py                          # flow matching
uv run --extra gpu --extra ray scripts/training/tune.py search=unet model=unet   # the U-Net, 24 trials
uv run --extra gpu --extra ray scripts/training/tune.py search=unet model=unet search.num_samples=8 \
    model.training.max_epochs=30 search.time_budget_s=9000                       # capped at 2.5 h
```

`scripts/training/tune.py` searches the space of a `configs/search/` file
with Ray Tune: by default `latent_flow.yaml`'s ([The flow-matching
search](#the-flow-matching-search)), or `unet.yaml`'s (learning rate,
weight decay, width, depth, window, rollout steps). Its root config,
`configs/tune.yaml`, is `config.yaml` plus a `search` group. Any training
override works as it does for train.py. A test composes every search config
and builds its model with the values it can propose
(`tests/training/test_tuning.py`): a mistyped key would otherwise first show
as failed trials.

- **A trial is a training run.** `train.py`'s body moved to
  `training/run.py`'s `run_training`, and each trial calls it with the
  sampled values applied as dotted overrides
  (`training/tuning.py:run_trial`). A trial is therefore exactly what
  `train.py model=unet <overrides>` would do: the same data provenance,
  early stopping, checkpoint, logged model and full validation scores.
  (Code that runs on Ray workers has to be importable from `src/`, which is
  why the run body moved there.) Only the training dataset's scores, a
  sanity check, are left out (`configs/tune.yaml`).
- **Settings that only work together are one choice.** The values of a
  `choice` in the search's `space` may be named settings, each of several
  config keys set together (`training/tuning.py:trial_settings`): the
  flow-matching search chooses the codec and the network's width this way,
  since a network [narrower than the codec's rank](#latent-flow-matching)
  can't forecast. The result table shows the name.
- **A trial's result is its final scoring** (since 2026-12-17). The last
  thing a trial reports to Tune is the selection rule as one number on its
  kept network's final scoring (`training/tuning.py:final_report`), read
  back from MLflow by the code that judges the finalists' seeds
  (`training/finalists.py`), and the trials are ranked by it ([Which trials
  become finalists](evaluation.md#which-trials-become-finalists)). A trial
  that fails the gate or the challenger condition scores below every one
  that passes, as the result table and the pick order them, so the sampler
  learns where finalists can come from ([The limits in the
  ranking](evaluation.md#the-limits-in-the-ranking)). While it
  trains, it reports its best validation so far as early stopping ranks it.
  Until then that was its result: the best of ~30 draws, judged by other
  rollouts than a finalist. A trial stopped or ended by an error before its
  final scoring has no result. The searches below ran under earlier
  versions of the rule.
- **Optuna proposes, ASHA may prune.** Optuna's TPE sampler (seeded) models
  which regions of the space score well, from the trials so far, and samples
  the next configuration there instead of uniformly at random. With
  `search.pruning` set, ASHA (asynchronous successive halving) compares
  trials at rungs of 4, 12 and 36 validations (`grace_period` x
  `reduction_factor`^k; with the default 30 epochs, 4 and 12) by their best
  validation so far, and stops those below the top third of what reached the
  rung: a bad learning rate is dropped after 4 epochs, not 30. A trial's best
  so far, not its latest score: a trial keeps its best epoch, and the score
  flips between epochs (trial 5 of the first search, below, was pruned at a
  dip). With `pruning: null`, the default, every trial runs to its end:
  before a network is stable, its validations say little about where it
  ends ([the measurement](evaluation.md#which-trials-become-finalists)). A
  search that prunes is exploratory: it picks no finalists, and `tune.py`
  says so when it starts. Ray hands
  Optuna the last report of a pruned trial as if it were its result;
  `training/tuning.py:final_score_optuna` drops it, so that Optuna gets the
  trial as pruned, which TPE ranks below every finished one. (Not HyperOpt:
  Optuna is its maintained TPE successor and integrates with Tune the same
  way.)
- **It ends with the finalists.** The result table lists the trials best
  first, the ones that pass the gate and the challenger condition before the
  others, and below it the 3 trials whose recipes get seeds 0-4 and the 3
  that follow if none of those is promotable (`evaluation.finalist_trials`),
  unless the search pruned.
- **The first trials can be given** (`training/tuning.py:first_points`,
  passed as `points_to_evaluate`). With `search.evaluate_defaults` (on for
  the U-Net), Optuna's first proposal is the config's own values of the
  searched keys: the hand-picked defaults are measured under the same budget
  as everything else, and the search has a baseline to beat.
  `search.start_points` lists configurations known to be good, which the
  flow-matching search [starts from](#the-flow-matching-search). Both count
  among the `num_samples`, and a point outside the space is refused (a
  sampler can't evaluate it).
- **Every trial has a seed of its own**, drawn from its id
  (`training/tuning.py:trial_seed`): with one seed for all, the search
  would find what passes with that seed ([Which trials become
  finalists](evaluation.md#which-trials-become-finalists)).
- **MLflow.** The search is a parent run (`unet search`), holding the
  search config and, at the end, the best trial's values and scores
  (`best.*`), its run id (`best_run_id` tag), the result table
  (`trials.json`) and the finalists' run ids (tags `finalists` and
  `finalists_next`). Each trial is a nested child run, tagged with
  the search's `sweep` name like a Hydra multirun and with whether it passes
  (`finalist_checks`: `passes`, or what it fails), so that the finalists can
  be read off the runs table if the driver dies. A pruned trial's process
  is ended by Ray mid-training, so its run can't close itself: the driver
  marks it KILLED, tags it `pruned=true` and uploads its log. ASHA would also
  stop a trial that reaches its `max_t` iterations, which at the last
  validation would kill it before its final checkpoint and scoring, so
  `max_t` is set one past the last validation.
- **Time cap.** `search.time_budget_s` (seconds; `null`, the default, is
  no cap) is Ray Tune's own `TuneConfig(time_budget_s=...)`: when the
  search has run that long, Tune stops the running trials and starts none
  of the remaining samples. It is a backstop, not the way to size a search:
  a trial stopped by it ends mid-training like a pruned one, with no final
  checkpoint or full scores, so `num_samples` and `max_epochs` should be
  chosen to finish within it. Tune reports a trial stopped by ASHA and one
  stopped by the budget the same way, so the scheduler records the trials
  ASHA stopped (`training/tuning.py:recording_asha`), and the driver tags
  the others' runs `time_budget=true` instead of `pruned=true` (and the
  parent run `time_budget_reached=true`): a budget-stopped trial was cut
  short, not judged worse than the others. Checked with a toy trainable:
  ASHA's stops are recorded under the same trial ids the results carry, the
  trial running at the deadline isn't among them, and the samples not yet
  started are dropped from the results.
- **Resources.** One trial at a time by default (`max_concurrent_trials:
  1`, 1 GPU, 10 GB memory budget per trial). On one GPU, concurrent trials
  split it rather than add throughput, and each trial peaks at ~10 GB of
  host RAM on a 23 GB machine. Ray still earns its place here through
  Optuna and ASHA behind one interface, a per-trial resource budget, and the
  fact that the same script scales to more GPUs or a cluster (KubeRay) by
  changing `resources_per_trial` and `max_concurrent_trials`. Ray is started
  through `utils/parallel.py`'s `init_ray`, as everywhere else.
- **Output.** `outputs/tune/<date>/<time>/` holds the driver's log,
  `trials/<trial id>/` (each trial's log) and `ray/` (Tune's own results).
  A scored trial's checkpoint is kept once, as its logged model: its local
  copy and its training state are deleted. A latent model's run stores
  ~2.0 GB, 838 MB of it the rank-750 codec, twice; kept once it is 0.9 GB,
  and 24 trials that all finish take ~21 GB instead of ~47. For a search of
  a hundred trials or more that is still too much, so since 2026-12-23 the
  codec inside a scored trial's logged model is a hard link to the logged
  codec's own file, the same bytes (`training/tuning.py:share_codec`): a
  trial adds its network alone, 20-270 MB. Every checkpoint stays complete,
  and deleting one leaves the others' codec.

Smoke-tested on the real data (4 trials, 4 epochs of 64 windows,
`grace_period=1, reduction_factor=2`): two trials ran to the end with full
scores and two were pruned (KILLED, tagged, log uploaded). The same seed
proposed the same configurations on a rerun. Choosing the checkpoint to
keep from a real search, and pruning the losers', follows CLAUDE.md's
sweep rules.

#### First search (2026-10-06)

The U-Net's was the only search then, so its commands don't name it.

```bash
uv run --extra gpu --extra ray scripts/training/tune.py search.num_samples=10 \
    model.training.max_epochs=30 search.time_budget_s=8100 \
    'search.space={model.base_channels:{type:choice,values:[16,32]}}'
```

Sized for a ~2.25 h budget: 10 samples, 30 epochs, the time cap as a
backstop, and width 48 dropped from the space for this run (2.2x the cost
of width 32 per epoch, and 4 epochs at width 48 with a 4-step rollout would
have cost ~30 min before ASHA could judge it). bf16, per the precision
check. The cap was reached: 8 of the 10 samples ran. Validation (sweep
`tune-2026-10-06-17-08-15`), in order of Optuna's proposals:

| # | learning rate | weight decay | width / depth | window | rollout steps | outcome | validations | best val score | skill horizon | RMSE lead 1 / 10 / 40 | energy / enstrophy error | spectrum distance (x / y) | skill on train |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 (defaults) | 1e-3 | 1e-4 | 32 / 4 | 4 | 1 | early-stopped (best epoch 10) | 18 | 12.72 | 13 | 0.080 / 0.392 / 0.89 | 25.6 / 62.5 | 0.93 / 2.59 | 13 |
| 2 | 6.5e-4 | 1.4e-4 | 16 / 4 | 4 | 1 | early-stopped (best 17) | 25 | 11.71 | 12 | 0.083 / 0.405 / 1.03 | 583 / 1122 | 2.62 / 4.58 | 11 |
| 3 | 2.3e-3 | 1.6e-6 | 16 / 3 | 2 | 1 | pruned at rung 12 | 12 | 8.66 | | | | | |
| **4** | **1.6e-4** | **6.8e-4** | **16 / 4** | **8** | **4** | early-stopped (best 17) | 25 | **14.74** | **15** | 0.143 / **0.359** / 0.74 | 330 / 1782 | 2.07 / 3.49 | 14 |
| 5 | 1.0e-3 | 1.2e-5 | 32 / 4 | 1 | 2 | pruned at rung 12 | 12 | 13.72 | | | | | |
| 6 | 2.9e-3 | 2.0e-6 | 16 / 3 | 1 | 1 | pruned at rung 4 | 4 | 9.68 | | | | | |
| 7 | 3.5e-4 | 2.9e-4 | 32 / 4 | 2 | 2 | GPU out of memory (epoch 3) | 2 | 9.67 | | | | | |
| 8 | 2.7e-4 | 2.3e-6 | 32 / 4 | 1 | 2 | stopped by the time budget | 11 | 11.72 | | | | | |
| *Hankel DMD (canonical)* | | | | *4* | | | | *6.64* | *7* | *0.281 / 0.571 / 0.58* | *0.26 / 0.73* | *2.62 / 2.10* | *13* |

Pruned and budget-stopped trials have no final scores (only the selection
score each validation reports). Trial 5's best (13.72, at epoch 10) was
above the rung-12 cut, but ASHA judges the score *at* the rung (10.7), which
the validation noise makes a coin toss.

**Best trial: #4** (`9fc8ffad`, lr 1.6e-4, weight decay 6.8e-4, width 16,
depth 4, window 8, 4-step rollout loss, 1.9M parameters, ~110 s/epoch).
Against Hankel DMD under the selection rule:

- **Ranking:** skill horizon 15 vs 7, RMSE at lead 10 0.359 vs 0.571. The
  U-Net ranks first by a wide margin.
- **Guardrails:** energy error 330 vs 0.26 and enstrophy error 1782 vs 0.73
  (tolerance +0.03), spectrum distance along y 3.49 vs 2.10 (tolerance
  +0.05) -- **failed**, by orders of magnitude. Spectrum distance along x
  passes (2.07 vs 2.62). **It does not replace Hankel DMD**, and no trial
  of this search would: every finished one fails the energy and enstrophy
  guardrails.

**Long rollouts are unstable**, for every U-Net trained so far. Rolled out
from the validation context past the dataset's length (the model's own
`predict` in 100-step blocks, domain-mean energy per block against the true
validation range, 0.91-0.95; see [Long
rollouts](evaluation.md#long-rollouts) under [Forecast
scores](evaluation.md#forecast-scores)):

| steps | 0-100 | 100-200 | 200-300 | 500-600 | 900-1000 | 1400-1500 |
|---|---|---|---|---|---|---|
| best trial (#4, 4-step loss): energy | 0.97 | 7.1 | 40 | 410 | 1234 | 3140 |
| precision run (defaults, 1-step loss): energy | 1.15 | 2.9 | 6.1 | 28 | 88 | 226 |
| Hankel DMD: energy (500-step blocks) | 0.70 (0-500) | | | 0.65 (500-1000) | | 0.65 (1000-1500) |

(Regenerated with `scripts/evaluation/check_rollout_stability.py`, which
replaced the scratch check; the U-Net rows came out within ~10-30% of the
scratch numbers, which an unstable rollout amplifies from rounding.)
No NaN within 1500 steps, but the energy grows without bound in both U-Nets,
while Hankel DMD's settles at a damped, smooth state (energy 0.65, enstrophy
6 vs the true 27). Training on a 4-step rollout keeps the first ~100 steps
at about the truth's energy (0.97) and makes the forecast more accurate at lead
10-40, but it diverges *faster* after that, not slower: a 4-step horizon
teaches it nothing about step 100.

What the search shows:

- **The selection score alone picks unstable models.** The search, early
  stopping and the ranking all optimize the short horizon (skill horizon,
  RMSE at lead 10), which a model can win while blowing up later; the
  guardrails catch it only after training. The physics are checked once, at
  the end, because they're too slow for every epoch. *Since fixed:* the
  selection rule now ranks by stable steps first, a check cheap enough for
  every validation (see [The selection
  rule](evaluation.md#the-selection-rule)). Re-scored under it, the best
  trial is stable for 100 of the 837 validation steps (energy peak 995x the
  truth's, enstrophy 4408x) and Hankel DMD for all 837 (peaks 0.81x and
  0.38x), so Hankel DMD now ranks first by the rule itself, not only by the
  guardrails.
- **The validation score is noisy** (±2 between consecutive epochs of the
  same run), so early stopping and ASHA's rung comparisons decide partly on
  noise. Trial 5 was pruned at a rung where its score happened to dip.
  *Since fixed:* Tune compares trials by their best score so far, so a dip
  at the rung no longer prunes a trial whose earlier epoch was good (see
  "One metric, the selection rule" in [Hyperparameter
  search](#hyperparameter-search-ray-tune-optuna--asha)).
- **Small and slow-learning won:** the best trial is the narrower network
  (width 16) with the lowest learning rate, so capacity isn't the
  bottleneck at this budget.
- **One trial hit a GPU out-of-memory** inside the validation forecast at
  its third validation, after two that succeeded with the same shapes:
  transient pressure on the shared 12 GB GPU (WSL shares it with the
  desktop), not the configuration's size. Ray recorded it as an errored
  trial (its run is FAILED) and went on.
- The time cap worked as designed: the trial running at the deadline was
  stopped and tagged `time_budget=true`, the three ASHA stopped
  `pruned=true`.

The losing trials' checkpoints were pruned after the search (CLAUDE.md's
sweep rules): trials 1 and 2's logged models and `model/` directories (runs
tagged `checkpoint_pruned`), and every losing trial's `training_state/`.
The best trial's checkpoint is kept.

### Input noise (2026-10-07)

```bash
uv run --extra gpu scripts/training/train.py -m model=unet \
    'model.input_noise_std=0.1,0.3,0.03,0.0' model.training.max_epochs=30
uv run --extra gpu scripts/evaluation/check_rollout_stability.py \
    --checkpoint outputs/multirun/<date>/<time>/<n>/model --steps 3000
```

With the selection rule now ranking by stable steps first, the U-Net was
retried with the cheapest standard fix for autoregressive drift: Gaussian
noise on the training inputs (`model.input_noise_std`, see [U-Net](#u-net)). The
defaults otherwise (width 32, depth 4, window 4, one-step loss, lr 1e-3),
seed 42, 30 epochs, patience 8; sweep `12-15-40`. Validation, at each run's
selected epoch, plus a 3000-step rollout of its checkpoint
(`check_rollout_stability.py`, 100-step blocks):

| input noise | selected / last epoch | stable steps (val) | skill horizon | RMSE lead 1 / 10 / 40 | energy / enstrophy error | spectrum distance (x / y) | stable steps (train dataset) | 3000-step rollout |
|---|---|---|---|---|---|---|---|---|
| 0 (control) | 10 / 18 | 200 | 13 | 0.080 / 0.392 / 0.89 | 25.6 / 62.5 | 0.93 / 2.59 | 200 | unstable from 200 (energy 1650x by 3000) |
| 0.03 | 20 / 28 | 837 | 11 | 0.072 / 0.440 / 0.87 | 0.165 / 0.547 | 0.81 / 0.63 | 300 | unstable from 300 |
| **0.1** | **5 / 13** | **837** | **10** | 0.091 / **0.486** / 0.93 | **0.129 / 0.244** | **1.35 / 0.73** | **1168 (all)** | **stable** (energy 0.95-1.25x the truth's) |
| 0.3 | 7 / 15 | 837 | 7 | 0.108 / 0.705 / 1.28 | 0.317 / 0.021 | 0.62 / 0.69 | 300 | stable, damped (energy 0.47-0.88x) |
| *Hankel DMD (canonical)* | | *837* | *7* | *0.281 / 0.571 / 0.58* | *0.264 / 0.728* | *2.62 / 2.10* | *1168* | *stable, damped (0.68-0.81x)* |

**Noise makes the U-Net stable.** Without it, no epoch of any U-Net so far
stayed bounded past 200-300 validation steps (500 with the full schedule,
below). With noise 0.1, the selected model stays on the attractor for the
whole validation forecast, the training dataset's (1168 steps) and a
3000-step rollout, its energy within 25% of the truth's throughout -- the
first U-Net that does. Under the
selection rule it ranks above Hankel DMD (equal stable steps, skill
horizon 10 vs 7, RMSE at lead 10 0.486 vs 0.571) and passes every
guardrail with a margin: energy and enstrophy error 0.13 and 0.24 against
Hankel DMD's 0.26 and 0.73, spectrum distances 1.35 / 0.73 against 2.62 /
2.10. The price is short-horizon accuracy: skill 10 against the noise-free
U-Net's 13-15, because the network now also learns to undo perturbations.
Too much noise (0.3) damps the flow; too little (0.03) leaves it only
marginally stable.

**Stability on one validation forecast can be luck.** Stable steps flip
between consecutive epochs of the same run (noise 0.1: 0, 837, 0, 200, 837,
100, 0, ...), and noise 0.03's selected epoch, stable over the validation
forecast, diverges from step 300 in the block-wise rollout, whose only
difference is float rounding where the blocks join, and in the training
dataset's forecast. A marginally stable model passes or fails the check
depending on which trajectory it happens to take. Two consequences: early
stopping on a flipping score keeps an early lucky epoch and stops before the
learning rate has decayed (noise 0.1 stopped at epoch 13 of 30), and a
candidate should also pass the long rollout before it replaces the
incumbent. (Both are part of the rule now: every validation rolls out 3000
steps and is judged with its neighbours' rollouts, see [An epoch is judged
with its neighbours](evaluation.md#an-epoch-is-judged-with-its-neighbours).)

**The domain-mean `u_y` drifts.** The truth's domain-mean cross-stream
velocity stays at 0 +- 0.006, oscillating with the EDA's ~25-step period.
The forecasts of these four models drift away from it (time means of
0.06-0.64 over the validation forecast; noise 0.1's is 0.10, a quarter of
`u_y`'s per-pixel std of 0.42 and ~20x the amplitude of the truth's coherent
oscillation). The temporal scores show it as `u_y_period_error` 6.806, which
every U-Net ever trained has: the slow drift puts the Welch peak in the
lowest-frequency bin, which `interpolated_peak` returns unrefined (period
200, the segment length; 200 / 25.6 - 1 = 6.806). It is a spurious net
cross-stream flow, not an oscillation, and neither the stability check nor
the guardrails see it. (The fully trained models below drift far less; see
there. Since then the period error is `nan` for a drift and
`u_y_mean_offset` / `u_y_mean_std_ratio` measure it, see [Forecast
scores](evaluation.md#forecast-scores).)

**Seeds and the full schedule** (sweep `13-40-27`). Two questions the
first sweep left open: is noise 0.1's stability luck of one seed, and is it
the noise or just the learning rate decaying (the noise-free run had
stopped early, at epoch 18)? Each setting again with seeds 0 and 1, all 30
epochs (`model.training.patience=30`, so early stopping can't end a run
before the cosine schedule has decayed; the best epoch is still the one
kept):

| input noise | seed | selected epoch | stable steps (val) | skill horizon | RMSE lead 1 / 10 / 40 | energy / enstrophy error | spectrum distance (x / y) | stable steps (train dataset) | 3000-step rollout |
|---|---|---|---|---|---|---|---|---|---|
| 0 | 0 | 23 | 500 | 14 | 0.071 / 0.369 / 0.65 | 0.073 / 2.13 | 0.66 / 1.03 | 200 | unstable from 400 (energy 556x by 3000) |
| 0 | 1 | 21 | 400 | 11 | 0.071 / 0.452 / 0.81 | 0.970 / 3.87 | 0.59 / 1.57 | 400 | unstable from 400 (54x) |
| 0.03 | 0 | 22 | 837 | 13 | 0.069 / 0.418 / 0.75 | 0.230 / 0.362 | 0.72 / 0.79 | 1168 | stable (energy 0.71-0.88x, enstrophy 0.97-1.24x) |
| 0.03 | 1 | 21 | 600 | 12 | 0.072 / 0.420 / 0.76 | 0.126 / 1.01 | 0.77 / 0.75 | 800 | over 2x from 700 (enstrophy up to 5.3x, then back to ~1.4x) |
| **0.1** | **0** | **25** | **837** | **12** | 0.073 / **0.416** / 1.05 | **0.162 / 0.306** | **0.69 / 0.78** | **1168** | **stable** (energy 0.65-1.14x, enstrophy 0.88-1.94x) |
| 0.1 | 1 | 12 | 837 | 11 | 0.080 / 0.475 / 0.89 | 0.240 / 0.625 | 1.28 / 0.74 | 1168 | stable (energy 1.13-1.33x, enstrophy 1.14-1.84x) |

Over the three seeds (42, 0, 1), the selected checkpoint survives the
3000-step rollout **3 of 3 times with noise 0.1, 1 of 3 with 0.03 and 0 of
3 without noise**. The full schedule alone doesn't do it: the noise-free
runs' late epochs blow up more slowly (energy peaks of 1.3-40x instead of
hundreds), but none stays bounded over the validation forecast, and their
enstrophy -- the small scales -- runs away first (13-15x at the selected
epochs). Noise 0.1 is the setting that works, and it is now the default
(`configs/model/unet.yaml`). What it doesn't fix completely is the small
scales: seed 1's late epochs keep their energy within 1.4x of the truth's
but carry 4.5-7.5x its enstrophy, so its best stable epoch is an early one
(12), and its spectrum distance along x is the worst of the three.

The fully trained noise models also mostly lose the domain-mean `u_y`
drift: their time means are -0.030 (noise 0.03, seed 0), -0.0002 and 0.006
(noise 0.1, seeds 0 and 1) instead of 0.06-0.64. It still wanders slowly,
though, with 2-4x the truth's variability (std 0.011-0.021 against 0.0055),
and the lowest frequencies dominate its spectrum instead of the truth's
25.6-step oscillation -- hence the same 6.806 period error.

**Against Hankel DMD.** By the selection rule the top checkpoint is noise
0.03, seed 0 (skill horizon 13), then noise 0.1, seed 0 (12, RMSE at lead 10
0.416): both stable over the validation forecast, both through every
guardrail by a wide margin (energy and enstrophy error 0.23 / 0.36 and 0.16
/ 0.31 against Hankel DMD's 0.26 / 0.73; spectrum distances 0.7-0.8 against
2.1-2.6), both stable over 3000 steps. Every noise-0.1 checkpoint, and both
noise-0.03 ones stable over the validation forecast (seed 42's included,
though it diverges in the long rollout), would replace Hankel DMD under the
rule as written. **The canonical model is unchanged** -- that switch is a
separate decision, and three things argue for making it deliberately rather
than by the letter of the rule:

- Noise 0.03's checkpoint is the top one by luck of its seed (its recipe
  holds 1 time in 3); noise 0.1, seed 0 is the robust recipe's best.
- A stable validation forecast is necessary but, as noise 0.03 at seed 42
  showed, not sufficient: the long rollout should be part of the
  guardrails before a switch, and its length and threshold need choosing.
  Rolled out for 10000 steps, noise 0.1, seed 0 never runs away (energy
  0.65-1.45x the truth's throughout, 0.70-0.86x over the last 1000 steps),
  but 9 of its 100 blocks have bursts of small-scale activity just over
  the 2x line (enstrophy 2.05-2.73x, from step 3300 on), each of which
  recovers: by the letter of the check it is stable for 3300 steps, by eye
  it stays on a slightly too energetic attractor.
- The U-Nets' domain-mean `u_y` wanders slowly instead of oscillating
  (above), which the temporal scores flag but no score decides on.

Cost: ~57 s per epoch including its validation, ~31 min for 30 epochs and
the final scoring; a 3000-step rollout check takes ~35 s on the GPU (it
needs one: an 837-step U-Net forecast on the CPU hadn't finished after 45
minutes).

The losing checkpoints of both sweeps were pruned (CLAUDE.md's sweep
rules); the kept ones were noise 0.1 at seeds 42, 0 and 1 and noise 0.03 at
seed 0 (the stable candidates). Since the robustness sweep below, only noise
0.1, seed 0 is kept.

### Robustness across seeds (2026-10-08)

"3 of 3" was a small sample, and the next draw broke it: a retrain of noise
0.1, seed 0 with deterministic GPU kernels (the way the DVC stage would
train it, a different trajectory from the same seed) came out stable for
only 400 of the 837 validation steps, at every epoch. So the switch to the
U-Net was dropped, and two candidate fixes for the recipe's robustness were
tried against more seeds of the default, all with the full 30-epoch
schedule and every selected checkpoint rolled out for 3000 steps (sweeps
`14-45-17`, `16-50-42`, `18-55-12`):

- **Weight averaging** (EMA of the weights, decay 0.999, validated and kept
  instead of the raw weights; `model.training.ema_decay`, added for this):
  averaging over the late epochs' flips in and out of stability might
  land in between.
- **More noise** (0.2): a wider margin from the edge of stability.

| setting | seed | selected epoch | stable steps (val) | skill horizon | RMSE lead 10 | energy / enstrophy error | spectrum distance (x / y) | `u_y` mean offset / std ratio | stable steps (train dataset) | 3000-step rollout |
|---|---|---|---|---|---|---|---|---|---|---|
| noise 0.1 + EMA | 0 | 24 | 837 | 12 | 0.449 | 0.127 / 0.627 | 0.78 / 0.78 | 12.0 / 5.9 | 300 | unstable from 400 (energy 250x) |
| noise 0.1 + EMA | 1 | 11 | 837 | 12 | 0.431 | 0.189 / 0.336 | 0.96 / 0.95 | 0.30 / 2.2 | 1168 | over 2x from 1700 (enstrophy up to 9.3x) |
| noise 0.1 + EMA | 2 | 18 | 837 | 12 | 0.449 | 0.173 / 0.547 | 0.78 / 0.78 | 9.0 / 8.1 | 800 | over 2x from 400 (enstrophy up to 3.3x) |
| noise 0.1 + EMA | 3 | 11 | 837 | 11 | 0.451 | 0.228 / 0.114 | 0.99 / 0.96 | 2.5 / 6.9 | 1168 | unstable from 900 (energy 78x) |
| noise 0.2 | 0 | 23 | 837 | 8 | 0.566 | 0.390 / 0.267 | 0.80 / 0.65 | 11.7 / 6.3 | 1168 | stable (energy <= 0.82x, enstrophy <= 1.81x) |
| noise 0.2 | 1 | 30 | 837 | 9 | 0.533 | 0.276 / 0.040 | 0.69 / 0.63 | 4.1 / 5.8 | 1168 | stable (<= 0.99x, <= 1.14x) |
| noise 0.2 | 2 | 15 | 300 | 7 | 0.661 | 2.59 / 7.21 | 0.57 / 0.57 | 85 / 52 | 300 | unstable from 300 (energy 548x) |
| noise 0.2 | 3 | 22 | 500 | 10 | 0.470 | 0.149 / 0.560 | 0.81 / 0.58 | 12.4 / 5.6 | 200 | unstable from 1200 (energy 15x) |
| noise 0.1 | 2 | 25 | 837 | 12 | 0.435 | 0.041 / 0.207 | 0.63 / 0.61 | 5.6 / 7.4 | 1168 | stable (<= 1.08x, <= 1.92x) |
| noise 0.1 | 3 | 9 | 837 | 9 | 0.554 | 0.364 / 0.380 | 0.86 / 0.68 | 1.7 / 2.7 | 1168 | stable (<= 0.76x, <= 0.71x) |
| noise 0.1, deterministic kernels | 0 | 30 | 400 | 12 | 0.439 | 0.829 / 3.62 | 0.56 / 0.66 | -- | 300 | -- (fails validation) |

Counting a draw as robust when its selected checkpoint is stable over the
validation forecast *and* the 3000-step rollout, with the full-schedule
runs of the previous sweep included:

- **Noise 0.1 (the default): 4 of 5** (seeds 0-3; the deterministic-kernel
  retrain fails). Through the other guardrails as well (against Hankel
  DMD's scores): **3 of 5** -- seed 3's best stable epoch is an early one
  (9), which damps the flow and misses the energy guardrail (0.364 against
  0.294).
- **Noise 0.2: 2 of 4**, at a lower skill horizon (8-9 instead of 11-12);
  1 of 4 through every guardrail.
- **EMA: 0 of 4.** Every averaged checkpoint is stable over the validation
  forecast and every one blows up in the long rollout. EMA doesn't change
  the training trajectory -- the raw weights train identically, the
  training losses of seeds 2 and 3 are bit for bit the plain noise-0.1
  runs' over all 30 epochs -- so
  this is a clean comparison: the raw weights of seeds 2 and 3 survive 3000
  steps, their averages don't. An average of weights that move in and out
  of stability passes the 837-step check and fails the long one.

Neither fix makes the recipe more robust; both make it worse, and noise 0.1
stays the default. And the domain-mean `u_y` drift, measured since #61, is
far outside the truth's band for every U-Net (offset 0.3-85 truth stds, std
ratio 2.2-8; a different realization scores <= 0.15 and 0.98-1.02, Hankel
DMD 0.07 and 0.41): a spurious net cross-stream flow. It became a guardrail
against the truth's band, which no U-Net passes, and is now judged against
the training records' range (the climatological drift band, [Usable
rollouts](evaluation.md#usable-rollouts-and-the-climatological-drift-band)).
(The domain-mean `u_x`, measured later on the surviving baseline, drifts as
far: its bulk flow ends up 17 truth stds low, so the band covers both
channels.)

**Decision: Hankel DMD stays canonical**, and the U-Net stays the neural
baseline (noise 0.1, seed 0, run `2cbc89f9`; every other checkpoint of these
sweeps was pruned). A recipe that passes on 3 of 5 draws isn't reproducible
as a single training run; if a U-Net were to become canonical, robustness
would have to come from the procedure -- train several seeds and select on
validation, guardrails included (at 3 in 5 per draw, three seeds give at
least one passing draw ~94% of the time) -- which would make the DVC `train`
stage a multi-seed one. (That is the procedure now, without the multi-seed
stage: seeds are trained and one is chosen on validation, which the `train`
stage then reproduces: [Recipes, not
checkpoints](evaluation.md#recipes-not-checkpoints).) With the drift failing
for every U-Net, that's not worth building for this architecture; the next
candidates are generative (flow matching), where seeds and ensembles are
part of the model anyway. The DVC pipeline's `gate` stage (see [Training and
evaluation stages](data.md#training-and-evaluation-stages)) is what this
episode added to the pipeline: a retrain that comes out like the
deterministic one now fails `dvc repro` instead of becoming the canonical
model.

## Codecs (latent spaces)

```bash
uv run --extra gpu scripts/training/train_codec.py                     # codec=pod, rank 750
uv run --extra gpu scripts/training/train_codec.py -m codec.rank=250,1500
```

Latent generative models -- latent flow matching or diffusion, say -- forecast
in a compressed latent space instead of on the 292k-entry grid. The map into
that space and back is a **codec** (`src/mhd_surrogate/models/codec.py`): an
`encode`/`decode` pair on raw frames, normalizing internally like a model.
"Codec", not "autoencoder", because the slot isn't one architecture: POD is a
(linear) codec, and so are an autoencoder, a VAE or a VQ-VAE.

- **Fitted on its own.** A codec is fitted, logged and referenced as a
  component of its own, not as a first stage inside a latent model's `fit`.
  Otherwise every trial of a latent model's sweep, and every seed, would refit
  it -- costly, and its own variance would confound comparisons between the
  latent models. Each run stays single-stage, so `FitHooks`, the trainer and
  resuming don't change. This is also how latent diffusion is usually built:
  the autoencoder is trained first and frozen.
- **Its own selection rule, deliberately narrow.** A codec forecasts nothing,
  so it isn't ranked by `selection_score`. A codec trained iteratively
  early-stops on validation reconstruction RMSE: with the frame given, the
  RMSE-optimal reconstruction is the frame itself, so the mean-reversion that
  makes forecast RMSE a bad selection metric doesn't arise. Choosing *between*
  codecs (latent size, architecture, a VAE's KL weight) is still choosing a
  forecaster, by the `selection_score` of a latent model trained on each:
  reconstruction RMSE always favors the larger latent space and says nothing
  about how forecastable that space is. The reconstruction's physics scores
  are reported, not gated: what the reconstruction loses, the latent model's
  forecasts lose too, and a latent model is held to the usual guardrails
  anyway, so a codec that loses too much fails through its latent models.
- **Its own entry point and experiment.** `scripts/training/train_codec.py`
  (root config `configs/train_codec.yaml`: the training config with a
  `codec/` group in place of the model) fits the codec on the train datasets,
  logs it as an MLflow model (`training/mlflow_codec.py`; its pyfunc
  `predict` is the reconstruction) and scores its reconstruction
  (`evaluation/reconstruction.py`) on validation and on
  `evaluation.train_datasets`: `reconstruction_rmse` (in training stds, as a
  forecast's RMSE) and the physics scores a forecast gets. A latent model
  references the codec by its logged model's id, `models:/<model id>`. It
  starts like the other entry points (`training/startup.py`: JAX config,
  data version, checked stats), and logs to its own experiment,
  `mhd-codecs`, so the forecasting models' runs table holds one kind of run.
- **Own registry and checkpoint format.** Codecs are registered by import
  path in `codec.py`'s `CODECS` (imported only when built or loaded, as models
  are), and a codec checkpoint has `codec.json` instead of `model.json`, so it
  can't be loaded as a model by mistake.
- **A finalist keeps its codec.** With no train + val refit (dropped
  2026-12-04, [No refit on train +
  val](evaluation.md#no-refit-on-train--val)), a latent finalist is scored
  on test with the codec it was trained and validated with, fit on the
  training datasets only. Its seeds share that codec, so their spread is the
  latent model's, the codec held fixed.

**POD codec** (`models/pod_codec.py`, name `pod`): a frame's latent is its
coefficients in the leading `rank` POD modes of the training frames -- of all
rank-`rank` linear codecs, the one that reconstructs the (normalized)
training frames best, in closed form. It is the basis DMD's dynamics live in,
computed by the same code (`models/snapshots.py`: loading, normalization,
the Gram matrix and its POD on the GPU), but from all training frames
rather than DMD's "before" frames. Its training latents are uncorrelated,
each with its mode's variance; `decode(encode(x))` is the orthogonal
projection of `x` onto the basis, so what it loses is the trailing modes'
variance, the small scales, which no latent model on it can forecast. It is
the first codec because it needs no GPU training and exercises the latent
plumbing, and it makes a "POD + neural dynamics" baseline possible.

### POD rank sweep (2026-10-21)

```bash
uv run --extra gpu scripts/training/train_codec.py -m codec.rank=100,250,750,1500
```

What a POD codec of each rank costs before any latent model is trained on
it (validation dataset; RMSE in training stds; runs in the `mhd-codecs`
experiment, sweep `08-53-54`):

| rank | variance kept (train) | reconstruction RMSE (val / train) | energy / enstrophy error | spectrum distance x / y | `u_y` peak power ratio / period error | parameters | fit |
|---|---|---|---|---|---|---|---|
| 100 | 90.2% | 0.286 / 0.281 | 0.032 / 0.336 | 1.73 / 1.52 | 0.90 / 0.003 | 29M | 47 s |
| 250 | 95.1% | 0.209 / 0.199 | 0.017 / 0.268 | 1.33 / 1.21 | 0.94 / 0.001 | 73M | 46 s |
| 750 | 98.2% | 0.138 / 0.119 | 0.007 / 0.178 | 0.84 / 0.81 | 0.95 / 0.002 | 219M | 47 s |
| 1500 | 99.2% | 0.108 / 0.081 | 0.004 / 0.129 | 0.56 / 0.55 | 0.96 / 0.001 | 439M | 67 s |

- **The codec isn't the bottleneck.** Even rank 100 loses less in its
  reconstruction than Hankel DMD's forecast does: its spectrum
  distance (1.73) and enstrophy error (0.34) are well under Hankel DMD's
  validation scores (2.62, 0.73), and the coherent `u_y` oscillation
  survives every rank (period error <= 0.003, 90-96% of its peak power).
  What a linear forecast loses, it loses in the dynamics, not in the basis
  -- so a nonlinear latent model on a few hundred POD modes has room to do
  better than DMD before the codec limits it.
- **For the vorticity it is one now** (2026-12-27), with flow matching. On
  validation, past the jets and off the walls, the truth passed through the
  750 modes keeps 82-85% of the vorticity's rms, but its round swirls come
  out as patches: a kurtosis of 3.4-4.6 against the truth's 8-13 (a Gaussian
  field has 3). Two samples of the served model, from frame 80, have 75-89%
  and 3.2-3.8, so a perfect forecast of these latents would look nearly as
  blurry. No score shows it: the CRPS compares velocities, and the enstrophy
  limits hold the amount of vorticity, not its shape. A model that should
  keep the swirls needs another codec.
- **Small scales are what the trailing modes hold.** Enstrophy (a
  gradient quantity) is lost much faster than energy (0.34 vs 0.03 at rank
  100), and the reconstruction's divergence is lower than the truth's at
  every rank (ratio 0.44-0.67): the DNS field's own small-scale divergence
  on this grid lives in the trailing modes.
- **The trailing modes start to fit the training realizations.** The
  train/val gap in reconstruction RMSE grows with rank (0.005 at rank 100,
  0.027 at rank 1500): beyond a few hundred modes the basis describes the
  training datasets' particular small scales better than an unseen one's.
- **Which rank to use is not decided here.** Per the codec selection rule,
  it is the downstream latent model's `selection_score` that picks a codec,
  not its reconstruction (which always prefers the larger rank). Since
  2026-12-16 a limit comes before the score, though: a challenger's
  later-window enstrophy error may be at most 0.234 ([The challenger
  condition](evaluation.md#the-challenger-condition)), and the codec alone
  loses 0.336 at rank 100 and 0.268 at 250. So the flow-matching search
  chooses between 750 and 1500. The four
  codecs stay logged for that comparison; at ~1.2 MB per mode each run
  stores 0.1-1.8 GB twice (logged model and Hydra output), ~6 GB in all.

## Latent models

```bash
uv run --extra gpu scripts/training/train.py model=latent_linear model.codec=models:/<codec model id>
uv run --extra gpu scripts/training/train.py model=latent_linear model.codec=models:/<id> model.window=4
```

A latent model (`src/mhd_surrogate/models/latent.py`, `LatentSurrogate`)
encodes its context with a codec, forecasts the next latents and decodes
them: raw frames in and out, so it is trained by `train.py`, scored, gated,
streamed and served like any model, and a new one supplies only its latent
dynamics (`fit_latents`, `forecast_latents`; a generative one
`sample_latents`, see [Latent flow matching](#latent-flow-matching)).

- **The codec by reference.** The config names the codec,
  `codec: models:/<model id>` of a `train_codec.py` run (or a codec
  checkpoint directory); being part of the model config, the reference is
  logged as the run's `model.codec` param. `fit` loads the codec frozen and
  encodes the training datasets with it; the latent model never changes it.
- **The checkpoint carries the codec.** `save` writes a copy of the codec
  into the checkpoint (`codec/`), so loading the model, its pyfunc model,
  serving and the DVC stages need nothing but the checkpoint -- the
  reference may since have been pruned. Its `parameter_count` includes the
  codec's: the model forecasts with both.
- **Streaming keeps the latent window.** `predict_blocks` carries the latent
  window from block to block. Restarting from its own decoded frames, the
  model would encode them again, which is the latent it forecast only for a
  codec with `encode(decode(z)) == z` (POD, up to rounding; not an
  autoencoder).

**`latent_linear`** (`models/latent_linear.py`) is the reference latent
model: a vector autoregression, the next latent a linear function of the
last `window` ones (centered on the training latents' mean), fitted in
closed form by least squares over pairs within each dataset, with an
optional ridge penalty. On a POD codec with `window=1` it is DMD without the
eigenvalue stabilization (a test checks it forecasts a known linear system
like DMD), and with more it's the latent analog of Hankel DMD without the
delay truncation; `fit.spectral_radius` and `fit.unstable_modes` show
whether a long forecast can grow. It was built to exercise the latent
path end to end, not as a contender; on the real data (a smoke run on the
POD codec at rank 750) it trains in ~30 s, and its checkpoint, codec
included, streams a stable 3000-step rollout. Judged from many starts it
turned out a contender after all: with a 4-frame window it outranks
Hankel DMD (all 31 pooled rollouts usable, mean CRPS 0.450 against 0.466,
skill horizon 11 against 9) and passed the gate frozen from it.

### Latent flow matching

```bash
uv run --extra gpu scripts/training/train.py model=latent_flow model.codec=models:/<codec model id>
uv run --extra gpu scripts/training/train.py model=latent_flow model.codec=models:/<id> model.sampling_steps=1
```

**`latent_flow`** (`models/latent_flow.py`) is the first generative model
and, since 2026-12-25, the canonical one. It was built as a deliberately
cheap one, the project's probabilistic baseline, to put the ensemble machinery
(the CRPS, member medians, the gate's seeded rollouts, seeded serving) to work
on a real sampler before anything expensive was built on it. It samples the
next step of a codec's latents by flow matching (`models/flow.py`; Lipman et
al. 2023, "Flow Matching for Generative Modeling"; Liu et al. 2023, "Flow
Straight and Fast") and rolls the forecast out autoregressively, one sample per
step; a seed is one forecast, an ensemble the seeds 0, 1, ...

- **What it samples.** The change of each latent mode over one step, in
  units of its RMS over the training pairs: d = (a_{t+1} - a_t) / s. The
  change rather than the latent, as for the U-Net's residual update (a step
  changes the state little, and d = 0 is persistence); per mode, because
  POD modes' variances fall off by orders of magnitude, and in the codec's
  own units the loss would be the leading modes' alone, the trailing ones
  -- the small scales -- sampled from whatever the network happened to do
  with them. The context is the last `window` latents, standardized per
  mode.
- **Flow matching.** Noise z ~ N(0, I) and a target d are joined by the
  straight path x_t = (1 - t) z + t d, and a network v(x_t, t, context) is
  regressed onto that path's velocity d - z at random points of random
  paths. It learns the expected velocity, the field whose flow carries the
  noise to the distribution of d given the context; a sample integrates the
  flow from a fresh z with `sampling_steps` Euler steps.
- **t uniform, so one step is the conditional mean.** Every sample starts
  at t = 0 whatever the step count, and there x_0 = z says nothing about d:
  the optimal velocity is E[d | context] - z, and one Euler step lands on
  E[d | context]. With `sampling_steps=1` the model is the conditional-mean
  forecaster its network learned (deterministic as far as it learned that
  field), so the ladder latent_linear -> one sampling step -> several
  separates the nonlinear dynamics from what sampling adds. A logit-normal
  t, the image-generation choice, would rarely train the very point every
  sample starts from.
- **Euler; the step count is a sampling setting.** Training doesn't depend
  on `sampling_steps`, so one trained network can be scored at several; how
  its scores change with the count measures the sampler's error. A
  higher-order sampler (Heun, two network calls a step) is worth it only if
  they still change at many steps, and would re-score the same network, not
  retrain it.
- **Each step's noise comes from the seed.** Step k of the member for seed
  s starts its sample from noise drawn with `fold_in(key(s), k)`
  (`flow.step_noise`), not from a key split along the rollout: a forecast
  streamed in blocks draws the same noise as one call, and a member sampled
  in a batch (`predict_members`, one vectorized call for several seeds) the
  same as alone.
- **It streams exactly.** The state carried from step to step is the
  latents themselves (float32), standardized afresh for each network call,
  so the latent window `predict_blocks` carries between blocks is that
  state: a streamed forecast's latents are one call's bit for bit on the
  CPU, not up to a round trip through the standardization, which a long
  chaotic rollout would amplify (and `serve_parity` would catch). Only the
  frames differ, by the rounding of decoding them a block at a time (below
  1e-5 std), and nothing is fed back from them.
- **The network.** A residual MLP: a linear layer from the flattened context
  and x_t to `width` features, `depth` blocks (LayerNorm, a scale and shift
  from Fourier features of the flow time -- FiLM -- and two linear layers
  with a GELU), and a LayerNorm and a zero-initialized linear head back to
  the latent size: ~9.9M parameters at width 1024, depth 2, window 4 on the
  rank-750 codec, 53.2M at the canonical model's width 2048, depth 4 and
  window 8. Untrained, its velocity is zero, so each mode random-walks
  with its own step RMS.
- **At least as wide as the codec's rank.** A sample starts as unit noise
  in all of the codec's modes, and the velocity that takes it out again (the
  -z of d - z) comes through one linear layer from `width` features: a
  narrower network can remove it in `width` directions at most, and what
  it leaves is added to the forecast at every step. Zheng et al. 2025
  (arXiv 2510.11690) found the same for diffusion transformers. Measured
  2026-12-23 in the latents alone (noise 0.03, the other settings the
  defaults, 5 epochs; 8 rollouts of 3000 steps from validation starts, the
  largest 100-step mean of their fluctuation energy over the truth's
  largest, 2 being the stability limit):

  | codec rank | width | sampled change's mean square / the true one's | peak energy ratio, median | rollouts under 2 |
  |---|---|---|---|---|
  | 750 | 256 | 1.30 | 421 | 0 of 8 |
  | 750 | 512 | 1.21 | 351 | 0 |
  | 750 | 512, 15 epochs | 1.26 | 398 | 0 |
  | 750 | 1024 | 1.03 | 2.6 | 1 |
  | 750 | 1024, 15 epochs | 1.06 | 1.5 | 6 |
  | 750 | 2048 | 0.94 | 8.1 | 0 |
  | 1500 | 512 | 1.32 | 515 | 0 |
  | 1500 | 1024 | 1.28 | 358 | 0 |
  | 1500 | 2048 | 1.10 | 1.2 | 8 |

  Below the rank more training doesn't help. Above it a network can be
  stable, and the settings decide whether it is.
- **Rounding, batches and devices.** With the default recipe a forecast
  amplifies rounding (the canonical network's doesn't: below), so a member
  reproduces exactly only when it is computed the same way. The
  measurement used a briefly trained network (10 epochs at the defaults,
  no validation), seed 0 for 3000 steps from the validation context, in
  float32:

  | Member 0 against itself | Bitwise | First over 1e-3 std | First over 1 std |
  |---|---|---|---|
  | on the CPU, in another process | yes | never | never |
  | on the CPU, streamed in blocks of 100 | yes | never | never |
  | on the GPU | no | step 183 | step 403 |
  | on the GPU, in another process (no deterministic ops) | no | step 207 | step 428 |
  | in a batch of 8, on the CPU | no | step 156 | step 362 |
  | in a batch of 8, on the GPU | no | step 162 | step 376 |

  The std is each mode's over the training latents, taken for the worst
  mode at each step. A difference of ~1e-6 at step 1 doubles about every
  20 steps. So such a network's member is the one served for its seed only
  when it is sampled alone on the CPU, as serving samples it. On the GPU or
  in a batch, after a few hundred steps it is another sample of the same
  distribution. The network still asks for float32 in every matmul
  (`jax.default_matmul_precision`), because with TF32, the GPU's default,
  even a short forecast depends on its batch: untrained, member 0 in a
  batch of 8 was 1e-3 of a step RMS from itself alone by step 3. Float32
  costs nothing for a member alone, whose sampling is memory-bound
  (1.0 s), 8% for 8 batched (1.75 -> 1.88 s), and ~0.2 s per training
  epoch (2.6 -> 3.4 ms per step).
- **The canonical network forgets such differences** (2026-12-25). With the
  same seed, noise of 1e-6 std added to the context leaves a difference of
  3e-7 std from step 100 on, and noise of 0.1 std one of 0.008 at step 100
  and 0.002 at step 800. The networks of its recipe's other four seeds
  forget the small one too; noise 0.03's seed 1 is 1.3 std off after it by
  step 400. So all 62 of the canonical network's pooled rollouts are the
  same on the CPU and on the GPU: over the 3000 steps no mode differs by
  more than 9.3e-6 std, and sampled in a batch by ~3e-7. That is why its
  `evaluate` stage runs on the GPU (34 min instead of about 5 h) and still
  judges the forecasts the CPU serves. It forgets its start as well, within
  about 1000 steps: from then on two forecasts differ by their noise, not by
  where they began (seeds from the context, under [Forecast
  API](serving.md#forecast-api)). The likely cause is its strong input noise
  (0.28 of a step's RMS against 0.03), which trains a network to undo a
  disturbance of its context; it wasn't tested. The next canonical network
  has to be measured again.
- **Training.** `training/trainer.py`, unchanged: one-step pairs (a window
  and the step after it) from the training datasets' latents, ~20 MB for
  all 7 at rank 750; early stopping on the validation selection score of
  `evaluation.monitor_members` members; resumable.
- **Input noise** (`input_noise_std`, off by default): the U-Net's recipe
  (see [Input noise](#input-noise-2026-10-07)) in latent units, since flow
  matching trains on true contexts only, while a forecast conditions on its
  own samples. Gaussian noise perturbs the context latents, and the target
  is the change from the perturbed newest latent to the true next one. So
  the network learns to undo a perturbation, as the U-Net's update does: it
  is added to the perturbed newest frame and scored against the true next
  one. Scored against the true change instead, the network would learn to
  ignore the perturbation, and the forecast would carry it on all the same.
  The noise is in each mode's step RMS, and the U-Net's 0.1 says little
  about its value. Measured on the rank-750 codec's training latents:
  - Per normalized pixel, all but 0.25% of the U-Net's noise lands in the
    small scales the codec drops. In the codec's modes it is 0.5-3% of a
    typical step (0.1% of a leading mode's std).
  - A mode's std is about one typical step for most modes (median 0.8-1.1
    beyond the 50th), but ~5 steps for the 10 leading ones (35 for the
    first). In std units, the leading modes would be perturbed by ~5 times
    as many of their steps as the rest, and the target would ask for the
    whole correction in one step.
- **The latent contract it needed.** A latent model trained iteratively
  sets `iterative = True` and gets the `FitHooks` in `fit_latents`; a
  generative one builds on `StochasticLatentSurrogate` (`models/latent.py`)
  and supplies `sample_latents(window, n_steps, seeds, first_step)`, on
  which its `predict`, `predict_members` and `predict_blocks` are all
  built, so a member draws the same noise whichever of them asks for it.

#### The flow-matching search

```bash
uv run --extra gpu --extra ray scripts/training/tune.py
```

`configs/search/latent_flow.yaml` (2026-12-23;
[results](#results-of-the-search-2026-12-24)): 200 trials over eight
settings, each trained to its end and scored in full ([Hyperparameter
search](#hyperparameter-search-ray-tune-optuna--asha)). What it looks for is
less overfitting that keeps the long rollouts usable: the recipes trained so
far fit the training datasets' short leads twice as well as validation's
([Every lead weighs alike](evaluation.md#the-crps-averaged-over-the-leads)),
and the 7 datasets have only ~7,100 one-step pairs.

| setting | values | why |
|---|---|---|
| `network`: codec and width | rank 750 with 1024 or 2048, rank 1500 with 2048 | of the 0.234 of the enstrophy a challenger may lose in its later windows, the codec alone takes 0.178 and 0.129; ranks 250 and 100 take more than all of it ([POD rank sweep](#pod-rank-sweep-2026-10-21)). One choice, since the width can't be below the rank ([above](#latent-flow-matching)) |
| `depth` | 1-4 | the default, 2, was never varied |
| `window` | 1, 2, 4, 8 | the default, 4, is Hankel DMD's: fewer frames are fewer inputs to overfit, more tell more about what the codec leaves out |
| `input_noise_std` | 0.01-0.3, log | with 0.03, 4 of 5 seeds pass; without noise neither of 2 did; 0.1 and 0.3 were only judged on forecasts from frame 80 |
| `training.max_epochs` | 2-30, whole, log | the length of the schedule: trained for 3 epochs instead of 30, seed 42 was better at every lead |
| `training.learning_rate` | 5e-4 to 5e-3, log | around the default, 1e-3, and up, since a short schedule needs larger steps |
| `training.weight_decay` | 0.01-1, log | at the default, 1e-4, it does nothing: even 0.01 shrinks the weights by 4% over 30 epochs, 0.3 by 69%, 1 by 98% |

**Where the ranges come from.** The same day 42 configurations were tried
in the latents alone, about a minute each: trained as a trial is, without
validations, and judged by the rule's own checks, since a POD forecast's
energy, enstrophy and mean velocity follow from its latents (noise 0.03's
seeds come out as in their final scoring). Depth 2, window 4, noise 0.04,
weight decay 0.3:

| network | epochs, learning rate | usable | mean CRPS | enstrophy error, later windows (limit 0.234) |
|---|---|---|---|---|
| rank 750, width 1024 | 3, 3e-3 | 1.00 | 0.366 | 0.19, passes |
| rank 750, width 1024 | 5, 3e-3 | 1.00 | 0.328 | 0.30 |
| rank 750, width 1024 | 8, 2e-3 | 1.00 | 0.325 | 0.36 |
| rank 750, width 2048 | 5, 3e-3 | 1.00 | 0.323 | 0.31 |
| rank 1500, width 2048 | 5, 3e-3 | 1.00 | 0.363 | 0.09, passes |
| rank 1500, width 2048 | 8, 2e-3 | 1.00 | 0.325 | 0.19, passes |
| rank 1500, width 3072 | 8, 2e-3 | 1.00 | 0.325 | 0.19, passes |

Schedules of 5 to 8 epochs are usable, and more skilful than noise 0.03's
30 (0.337-0.343 for its passing seeds). But a network loses enstrophy as it
trains, and rank 750, whose codec already takes 0.178, has little to spare:
14 of its 24 configurations were usable, and 12 of those over the limit, by
0.02-0.13. Of rank 1500's 18, 15 were usable and 1 of those over it; 11
pass. A width of 3072 gained nothing over 2048. Run as real trials, the
first row came out at 0.362 and rank 1500 with 8 epochs at 0.321, both with
62 of 62 rollouts usable and within every limit.

The ranges reach past the best of rank 1500 (8 epochs) on both sides. Varied
one at a time from there, noise 0.02 or 0.1 and depth 1 changed little
(0.324-0.327, all passing); 12 epochs, depth 3 and window 2 missed a limit;
at window 8 no rollout was usable; and a weight decay of 1 cost 0.06 of CRPS.

**It starts from four of them** (`start_points`): rank 1500 with 8 epochs as
in the table, the same at depth 1, and at noise 0.02 and 0.1, all that
passed in the space with a better CRPS than noise 0.03. They are where to
start, not finalists: close to the later-window energy limit, the first of
them passes with only 2 of the seeds 0-4 ([Which trials become
finalists](evaluation.md#which-trials-become-finalists)).

Left out: the sampling steps (8; nothing is trained on them, so the
winner's network can be scored at other counts afterwards) and weight
averaging (it gained the U-Net [nothing](#robustness-across-seeds-2026-10-08),
and its average starts from the untrained network, most of which a
schedule of 2 epochs, 512 steps, would keep). No trial runs the config's
own defaults: they have no input noise, and noise 0.03, the recipe trained
before the search, is a finalist whatever the search finds.

**Size and time.** One trial at a time: the largest network's scoring takes 9.8
of the GPU's 12 GB, and two trials would only share it. A trial takes 3 to
40 minutes: up to a minute to encode the datasets, 19 s per epoch for the
smallest network and 73 s for the largest, nearly all of it the validation,
and 1.5 to 3.5 minutes for the final scoring in batches. That is 9 minutes
on average over the space, so 200 trials were expected to take 30 to 40
hours; they took 21, most of them on short schedules. There is no time cap.
[Which trials become finalists](evaluation.md#which-trials-become-finalists)
has why 200 and not 24. A trial needs up to 9.4 GB of host memory and adds
its network to the disk, 38 GB for all of them.

**While it runs**, leave the checkout alone: every trial is a new process
that imports the code as it is then, so an edit, another branch or a plain
`uv sync` (it removes the GPU packages) would change the later trials. Other
work goes in a git worktree, off the GPU. Ctrl+C, once, ends the search
early: the running trial is lost, the finished ones are ranked and the
finalists picked from them.

##### Results of the search (2026-12-24)

All 200 trials ran to their end in 21 hours (MLflow run 2f3dc6e9, sweep
`tune-2026-12-23-23-26-36`): 121 pass, 65 have enough usable rollouts but
miss a limit (the later-window energy in 42 of them, the enstrophy in 31, the
skill over the context in 2), and 14 fall short of 80% usable. The three
finalists and the three that follow if none of their recipes is promotable,
all at rank 750, width 2048 and window 8:

| | trial | depth | input noise | epochs | learning rate | weight decay | mean CRPS | later energy (0.118) | later enstrophy (0.234) | strict fraction |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 83a49139 | 4 | 0.278 | 4 | 3.2e-3 | 0.16 | 0.3157 | 0.086 | 0.199 | 0.98 |
| 2 | 8a09a0a3 | 4 | 0.297 | 5 | 3.4e-3 | 0.15 | 0.3167 | 0.107 | 0.171 | 0.95 |
| 3 | 96820df8 | 4 | 0.274 | 5 | 4.6e-3 | 0.09 | 0.3168 | 0.1175 | 0.156 | 0.90 |
| 4 | 24c8e037 | 3 | 0.199 | 5 | 3.0e-3 | 0.26 | 0.3173 | 0.099 | 0.226 | 0.98 |
| 5 | c3653fe5 | 3 | 0.270 | 4 | 3.8e-3 | 0.02 | 0.3177 | 0.083 | 0.213 | 1.00 |
| 6 | da7b5d38 | 3 | 0.218 | 5 | 2.6e-3 | 0.38 | 0.3178 | 0.090 | 0.230 | 0.92 |

All 62 rollouts of each of the six are usable. Noise 0.03's passing seeds
have a mean CRPS of 0.337-0.343, the starting points 0.322-0.325 (the first
of them fails, its energy error at 0.198).

**What the search found** is another region than the runs that sized it: a
long window (8) with strong input noise (0.2-0.3), a deeper network and 4 or
5 epochs. In those runs rank 1500 with window 8 at noise 0.04 had no usable
rollout, and rank 750's skilful networks lost too much enstrophy; at window 8
they lose less the stronger the noise (median error 0.23 at noise 0.15-0.2,
0.17 from 0.28).

**What to expect of the finalists.** Each score is the best of many draws.
Of the 45 trials close to them (depth 4, window 8, noise from 0.24, 4 or 5
epochs) 35 pass, 25 of 29 with 4 epochs and 10 of 16 with 5, at a median CRPS
of 0.323. So a finalist's seeds should come out nearer to 0.32 than to 0.316.
The three are nearly one recipe, and the third sits on the energy limit.

**What it leaves open**, for a later search:

- The best trials lie at the edge of three ranges: window 8, depth 4 and
  noise 0.3 are the largest values it could try. For depth and noise there is
  no sign that more would help. Of the 122 trials at window 8 with a good
  schedule (4 or 5 epochs, learning rate from 2e-3, weight decay under 0.5),
  depth 4 scores like depth 3 (median CRPS 0.3233 against 0.3230, 90%
  interval of the difference -0.003 to +0.001) and noise from 0.25 like less
  (0.3226 against 0.3238, -0.003 to +0.002), though more of its trials pass
  (75% against 66%). Longer windows are an open question: the last 150
  trials all had window 8, so nothing shows whether the score was still
  improving.
- From its 33rd trial on the sampler proposed nothing but rank 750 with width
  2048. Rank 1500 got 17 trials, one of them at window 8 (noise 0.06, no
  usable rollout), so rank 1500 with a long window and strong noise is
  untested. Width 1024 was never tried. Replayed on the logged scores, the
  sampler proposes the same 200 trials: it is its choice, not a fault.
- Early stopping has little to go by on short schedules. The training
  window pools the validations of 5 epochs, so the half-trained network's
  rollouts are still in it: the kept epoch counted as outside the limits in
  199 trials, 121 of which pass their final scoring, and in 88 trials an
  epoch before the last was kept.

How skill and reliability went together over the trials is in [Which trials
become finalists](evaluation.md#which-trials-become-finalists).

##### The switch (2026-12-25)

Each finalist was trained with seeds 0-4, and the [seed
rule](evaluation.md#recipes-not-checkpoints) decided between them, noise 0.03
and Hankel DMD, the incumbent. The scores are medians over a recipe's seeds
that pass:

| recipe | seeds that pass | mean CRPS | skill horizon | CRPS at leads 1 / 10 / 40 / 100 / 237 | strict fraction |
|---|---|---|---|---|---|
| **1 (83a49139)** | 5 of 5 | **0.3211** | 100 | 0.110 / 0.241 / 0.288 / 0.319 / 0.373 | 0.95 |
| 2 (8a09a0a3) | 3 of 5 | 0.3235 | 93 | 0.112 / 0.244 / 0.288 / 0.324 / 0.373 | 0.94 |
| 3 (96820df8) | 2 of 5, not promotable | 0.3280 | 92.5 | 0.112 / 0.246 / 0.288 / 0.325 / 0.385 | 0.96 |
| noise 0.03 | 4 of 5 | 0.3377 | 65.5 | 0.123 / 0.268 / 0.303 / 0.340 / 0.389 | 0.99 |
| Hankel DMD | its one fit | 0.4665 | 9 | 0.151 / 0.326 / 0.411 / 0.476 / 0.541 | 1.00 |

**Finalist 1 wins and serves its seed 0.** Finalist 2 is within the 0.005
that ties recipes, neither is 0.08 behind on the strict fraction and neither
is the incumbent, so the lower CRPS decides. Seed 0 has the lowest CRPS of
the winner's seeds (0.3183, a skill horizon of 105), and all its 62 rollouts
are usable by the strict limit too. All eight neighbouring settings of the
rule give the same winner and the same seed. The finalists' medians lie
0.005-0.011 above their trials' scores, each of which was the best of many
draws.

**The steps that led there**, each one network on the validation dataset:

| | usable rollouts | mean CRPS | skill horizon | CRPS at leads 1 / 10 / 40 / 100 / 237 |
|---|---|---|---|---|
| latent_linear, the best linear model | 31 of 31 | 0.450 | 11 | 0.126 / 0.312 / 0.394 / 0.456 / 0.525 |
| flow matching at its defaults (run 1) | 31 of 62 | 0.332 | 77 | 0.121 / 0.268 / 0.300 / 0.333 / 0.379 |
| with input noise 0.03 (seed 1) | 62 of 62 | 0.337 | 72 | 0.123 / 0.272 / 0.308 / 0.335 / 0.389 |
| the search's winner (seed 0) | 62 of 62 | 0.318 | 105 | 0.110 / 0.240 / 0.287 / 0.317 / 0.365 |

Sampling a nonlinear model brought the skill, input noise the stability, and
the search a better forecast at every lead. The winner also overfits less: at
leads 1 and 10 its CRPS on the validation dataset is 1.4 times that on a
training dataset (`re16k_t400_0`), noise 0.03's 1.8 and 2.0 times (medians
over the seeds that pass).

**Eight sampling steps are enough.** The winner's network scored again with
other numbers of Euler steps (a report: another number is another recipe):

| sampling steps | usable rollouts | mean CRPS | skill horizon | later energy (0.118) | later enstrophy (0.234) |
|---|---|---|---|---|---|
| 4 | 55 of 62 | 0.329 | 93 | 0.411 | 0.427 |
| **8** | 62 of 62 | 0.318 | 105 | 0.080 | 0.187 |
| 16 | 62 of 62 | 0.322 | 97 | 0.083 | 0.221 |

With 4 the rollouts run hot: their energy peaks at 1.6 times the truth's
(median), against 1.2 with 8. With 16 they lose a little more enstrophy, and
the forecast takes twice as long for a CRPS 0.0035 higher, a small difference
next to those between the recipe's seeds (0.318-0.346). The search chose this
network by its scores at 8.

**Its limit: the real flow is chaotic, this network isn't.** In a chaotic
flow a small disturbance grows. With the same noise, a context disturbed by
1% of a std is only 0.006 std off after 100 steps and 0.003 after 800 here
(noise 0.03's seed 1: 0.7 and 1.1). Its forecasts vary through the noise
drawn at every step, not through differences that grow. The scores judge them
with that noise, so they hold, but how a disturbance of the flow develops
can't be studied with this network.

**For a later search: early stopping hardly sees which epoch is best on so
short a schedule.** All 4 or 5 validations share one window, which the
half-trained network's rollouts keep under 80% usable (44% for the served
seed), so an epoch's own 8 rollouts decide, by how many are usable and
whether their medians are within the limits. The seven networks kept at epoch
4 all pass, at a mean CRPS of 0.318-0.325; of the eight kept at epoch 3 or 5
three pass, and the eight have 0.325-0.366. The validations' own CRPS is
lowest at epoch 4 in 14 of the 15 seeds. Of the winner's, seeds 1 and 4 were
kept at epoch 3 (0.342 and 0.346), the others at epoch 4 (0.318-0.321).
