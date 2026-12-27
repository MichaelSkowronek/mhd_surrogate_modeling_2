# Evaluation and model selection

How the data is split, how a forecast is scored, how candidates are ranked
and gated, and how the test dataset was read. The rule is stated in
[The selection rule](#the-selection-rule), and the code cites it there.
The sections after it say why each part is there, with the measurements
behind it, and the [decision log](#decision-log) lists what each part
replaced and when. CLAUDE.md's "Data analysis" restates the rule in short,
as instructions for working in the repository.

## Train / val / test split

The split is at the *dataset* level, not a per-dataset time split:
`configs/data/re16k.yaml` designates 7 of the 9 datasets for training (used
in full), 1 (`re16k_t400_6`) held out in full for validation, and 1
(`re16k_t400_5`) held out in full as the final test set. All 9 datasets are
the same DNS run (Re=16000) restarted with small randomness: different
realizations of one regime, not different physical parameters (see
[Origin](data.md#origin-from-the-3d-dns-to-this-dataset)). So training on
several realizations is the natural default, and holding out whole
datasets tests generalization to an unseen realization rather than
forecasting further into one the model already saw part of. Validation and
test were chosen by a seeded random draw over all 9
(`np.random.default_rng(0).choice(datasets, size=2, replace=False)`), not
cherry-picked. The per-dataset time split this replaced is described in
[the EDA document](eda.md#earlier-a-per-dataset-time-split-retired).

**`re16k_t400_5` (the test set) must never be read by any script, for any
purpose, including this project's own analysis suite.** Its one read, the
[test evaluation](#the-test-evaluation), is done. It's excluded from
`configs/analysis/split.yaml`'s `datasets` list for exactly this reason --
don't add it back -- and the scripts that take a dataset by name refuse it.
`re16k_t400_6` (validation) stays in that list: validation data is fair
game during development, test data isn't. It wasn't always so: [What the
EDA saw of the test dataset](#what-the-eda-saw-of-the-test-dataset).

Every decision is made on validation: hyperparameters, early stopping, and
comparisons *between* models (architecture, window length, ...). Choosing
between models is tuning at a higher level, so choosing by test score would
bias the winner's test score upward, the more so the more candidates are
compared that way.

Validation is one realization of the flow, so decisions made on it are
noisy: a different realization with perfect dynamics already scores a
`u_y` period error of 0.15-0.19 against it
([How big a score is "perfect"?](#how-big-a-score-is-perfect)), and two
models closer than that aren't reliably different. The multi-start
skill uses the one 917-frame trajectory better, not more: its starts'
events are that trajectory's events. Leave-one-dataset-out
cross-validation over the 8 non-test datasets would give a spread instead
of a single number. At one training per fold it stays outside the
decision: where the rule can't tell two finalists apart, the decision
records it ([Does the decision survive its
numbers?](#does-the-decision-survive-its-numbers)). A second validation
dataset would cost a seventh of the training data and reset every
comparison.

### What the EDA saw of the test dataset

The rule dates from the draw, 2026-09-30. Until then `re16k_t400_5` was a
dataset like the others, and the exploratory analysis read it:

- From 2026-09-24 to 2026-09-29, in full: five checks (split statistics,
  divergence, vorticity, spatial spectrum, autocorrelation), which compared
  each dataset's trailing fifth with the rest, the data contract test, and
  a vorticity video of the whole series.
- From 2026-09-29 to the draw, the first 54-66% of every dataset, the part
  before the test region of the [split of that
  time](eda.md#earlier-a-per-dataset-time-split-retired): the same checks
  again, and the later ones (temporal and space-time spectra,
  stationarity, POD).

The draw was seeded and over all 9 datasets, so nothing seen in this one
made it the test set, and its figures, summaries and video were deleted
then. From the draw to the test evaluation nothing read it; the
`convert_to_zarr` stage copies it into the store with the others.
`explore_data.py` and `make_video.py` didn't refuse it until 2026-12-17,
but there is no output of either for it. No model had been trained before
the draw, so no model choice has seen it.

What the analysis did shape is the protocol: the 80-frame context (about
twice the longest oscillation, ~40 frames), the lead time of 40 among the
reported ones and the climatology's members 10 frames apart rest on ranges
measured over all 9 datasets. The other 8 alone support the same numbers:
their dominant periods are 25-36 frames, their fields decorrelate within
7-10. The numbers in the [EDA document](eda.md) that cover "all 9
datasets" include this one, and the retired split's manifest, in the git
history, records its length, which wasn't used to plan the test
evaluation.

### The test evaluation

**Read once, on 2026-12-26, and both questions fixed in advance are answered
yes:** all 62 rollouts of the served checkpoint are usable on the test
dataset, and its recipe's mean CRPS is 0.353 against Hankel DMD's 0.505
([The outcome](#the-outcome)).

What follows fixed the read before it happened. The test dataset is read
once, at the end:

1. Freeze the finalists: the baselines plus the recipes chosen on
   validation (a search's: [Which trials become
   finalists](#which-trials-become-finalists)).
2. Fix what each is scored as, before any test score exists. A
   closed-form finalist (DMD, the mean field) is the model fit on the
   training datasets and validated, the same on every fit. An iterative
   one is its recipe's seeds 0-4 ([Recipes, not
   checkpoints](#recipes-not-checkpoints)), each trained on the training
   datasets and early-stopped on validation, the served checkpoint among
   them. Their checkpoints are exempt from pruning until the test
   evaluation has scored them. One run is one draw, and a stable epoch is
   often a lucky one: the U-Net baseline's stable fraction in training was
   0.2, so a single run of it would come out stable about one time in
   five, and on that draw the table would show it beating Hankel DMD
   against all the validation evidence; on the others, a rerun with
   another seed would be choosing after seeing test.
3. Score all of them on test in one evaluation, and report that table.
   For an iterative finalist it gives the share of its seeds whose pooled
   rollouts on test are at least 80% usable, as the gate requires on
   validation (beside that share on validation, the prediction), and each
   score's median over the seeds, every seed's test scores listed beside
   its validation ones; a mean would be meaningless once one seed's energy
   error is in the hundreds. No seed is picked: the served one is marked,
   not chosen here. The medians are also given over the seeds that passed
   on validation, whose median mean CRPS is the skill the finalists were
   ranked by. A generative finalist's seeds are training seeds; each one's
   ensemble is scored as on validation. Nothing is changed or chosen after
   seeing the table.

**The finalists** (`configs/finalists/test.yaml`) are 25 checkpoints: seeds
0-4 of the four flow-matching recipes that the decision of 2026-12-25 was
made between ([The switch](models.md#the-switch-2026-12-25)), the served
seed among them; Hankel DMD, which the winner replaced; and latent_linear,
DMD, the mean field and persistence, as fit. The U-Net isn't one: none of
its 31 pooled rollouts on validation is usable, one checkpoint is left where
five would be scored, and training them would take an estimated 11 hours
for an outcome that is known. DMD's rank and Hankel DMD's delays stay as an
older rule chose them: no closed-form model meets the challenger condition,
so choosing again would move their own rows only.

The test evaluation applies the validation protocol unchanged, written
down before it exists: its starts by the rule (every 20 frames from the
context's end, as many as are followed by 237 frames of truth), the same
pooled rollouts from them, stability judged against the test truth's own
scored frames, and the climatology and the scoring units (the training
std) from the DVC pipeline's training datasets: they are references the
scores are read against. The CRPS skill scores are computed then against
the same training members on the test truth and against each test start's
own context. The test dataset's length wasn't looked up to plan the
read. Reporting every finalist's test score side by side is the
point of step 3; what would spoil the test set is going back to iterate
after looking at it.

**Only its noise is its own.** A member's seed is numbered by its start
alone ([Members and seeds](#members-and-seeds)), so the test dataset's
k-th start would draw the noise of validation's k-th. The canonical network
forgets where it started, and so would nearly repeat its validation
rollouts. Measured with `re16k_t400_0` in the test dataset's place, from
31 starts each (the distance is the median, in training stds):

| its seeds | k-th rollouts apart at step 500 / 1000 / 3000 | 100-step block energies correlate, to step 800 / after |
|---|---|---|
| validation's | 0.16 / 0.06 / 0.01 | 0.92 / 0.995 |
| its own | 1.20 / 1.24 / 1.24 | 0.13 / 0.02 |

With validation's the first question below would have been answered on
validation. So the test dataset's seeds are the protocol's plus 1,000,000
(`final_evaluation.TEST_SEED_OFFSET`), past every seed another dataset's
starts draw.

**What counts as a failed test.** Two questions are fixed in advance, so
that the table can't be read to taste:

- Does the served checkpoint still give usable rollouts: at least 80% of
  its pooled rollouts on test, the gate's absolute limit?
- Is its recipe still more skilful than the model it replaced: the median
  mean CRPS on test over the seeds that passed on validation lower by more
  than 0.005, the margin within which finalists tie? (Not asked if the
  canonical model stayed.)

Both are expected to hold: on validation all 62 rollouts are usable and the
lead is 0.145. What the read adds is how large the scores are on unseen
data.

The read comes after the switch is deployed, so the served checkpoint it
scores is the deployed one, the same bytes ([The served seed in the
pipeline](data.md#the-served-seed-in-the-pipeline)).

A no to either is a failed test, reported as such here and in the README's
status. It changes nothing: the served model stays deployed until a
decision made on validation replaces it. Rolling back on a failure, even
by a rule fixed in advance, would make the test dataset one more gate; the
price of not doing so is that a model that failed can stay in service,
labelled so. Either way the dataset is spent after the read: a later
model's scores on it are no clean test.

The gate's relative limits aren't among the questions. They are a model's
validation scores plus margins, and another dataset shifts every model's
scores: on `re16k_t400_3`, one of its training datasets, Hankel DMD's
x-spectrum distance is 2.769, over the limit of 2.741 its own validation
scores had set, at a lower mean CRPS than on validation (0.429 against
0.466). For the same reason a CRPS is compared between finalists on one
dataset, never with its validation value.

**The code is `scripts/evaluation/evaluate_finalists.py`**
(`training/final_evaluation.py`), written and run before any finalist was
frozen, so that the one read isn't the first time it runs. It takes the
finalists from a file (`configs/finalists/`): per recipe the MLflow runs
that scored its checkpoints on validation and the seeds that passed there,
the served checkpoint, and the model it replaced. It finds each run's
checkpoint and checks it against the content hash the run was tagged with
before it opens any data, then scores them all with the function that
scored them on validation, on the same device, the GPU, where a search's
seeds and the canonical model's `evaluate` stage are scored too. It
refuses the test dataset unless the finalists are marked `frozen`, every
change is committed and no earlier read exists. A read that stops before
its report, say on an out-of-memory error, may be repeated, but only with
the same finalists, since some of their test scores are logged by then;
a finished read is never repeated, whether its report is still in
`report_dir` or not (a fresh clone lacks it). The record is in MLflow,
beside the scores: before a read opens the data, its run is tagged with the
finalists' content hash (`finalists_sha256`), and a read is refused if
an earlier one, in any experiment and deleted or not, finished or carries
another hash. One that stopped before opening the data, say on a pruned
checkpoint, binds nothing. The report is recorded as the output of a DVC
stage marked `frozen: true` ([Training and evaluation
stages](data.md#training-and-evaluation-stages)).

**It also saves three forecasts as fields,** since nothing may read the test
dataset later and pictures and videos need more than scores: two members of
the served checkpoint and Hankel DMD's forecast, from the end of the context
to the end of the record, with the truth ([Forecast
videos](eda.md#forecast-videos)). Which ones they are is fixed here, so none
is picked for its looks, and nothing is scored or chosen from them. They are
saved before the scoring, so that a failure there costs a minute, not the
night, in the run's output directory (`forecasts.zarr`, 1.6 GB). Those of the
test dataset can't be made again, so the report's DVC stage records them too,
and DVC keeps a copy.

On any other dataset it is a dry run, which fails unless every score that
the finalists' runs logged for that dataset comes out again. The first
were run before the search (2026-12-17, #139). The ones of the finalists'
25 checkpoints (2026-12-26):

| stand-in | known beforehand | outcome |
|---|---|---|
| `re16k_t400_6` (validation), as the test dataset is scored but for the seeds | every score, both references | the references equal the DVC stages' files, and all 2281 logged scores come out bit for bit |
| `re16k_t400_0` (training, 1248 frames, 47 starts), with the test dataset's seeds, members in batches of 128 | the closed-form models' skill scores | all 193 logged scores come out bit for bit; the flow-matching finalists' are new, as are the rollouts and the CRPS skill scores, against references without this dataset |

On `re16k_t400_0` both questions would be answered yes: all 94 rollouts of
the served checkpoint are usable, and its recipe's mean CRPS is 0.322
against Hankel DMD's 0.468. The models trained on this dataset, so this
says that the code runs on another length and with other seeds, not how
test will turn out.

### The outcome

The test dataset was read in the night from 2026-12-26 to 2026-12-27, from
commit 04174ea, in one run of 6 h 43 min without an interruption (MLflow run
`645856b8`). It gives 31 starts, as many as validation. Every checkpoint's
scores are in
[`reports/test_evaluation/report.md`](../reports/test_evaluation/report.md).

Both questions are answered yes:

1. All 62 rollouts of the served checkpoint are usable; 80% were asked for.
2. Its recipe's mean CRPS is 0.353 against Hankel DMD's 0.505. It had to be
   lower by more than 0.005 and is by 0.152, on validation by 0.145.

Validation had made both answers likely. What the read adds is how good the
forecasts are on a dataset that nothing was trained or chosen on (validation /
test; medians over the seeds that passed on validation, and a closed-form
model's one fit):

| model | checkpoints with usable rollouts | mean CRPS | skill against the climatology | skill against the context | skill horizon | energy error | enstrophy error |
|---|---|---|---|---|---|---|---|
| flow matching, search finalist 1 (served) | 5 / 5 of 5 | 0.321 / 0.353 | 0.330 / 0.224 | 0.240 / 0.255 | 100 / 58 | 0.040 / 0.042 | 0.141 / 0.167 |
| flow matching, search finalist 2 | 5 / 5 of 5 | 0.324 / 0.357 | 0.325 / 0.217 | 0.234 / 0.249 | 93 / 58 | 0.046 / 0.044 | 0.132 / 0.187 |
| flow matching, search finalist 3 | 5 / 5 of 5 | 0.328 / 0.347 | 0.316 / 0.237 | 0.224 / 0.268 | 92 / 64 | 0.048 / 0.043 | 0.140 / 0.192 |
| flow matching, noise 0.03 | 4 / 4 of 5 | 0.338 / 0.372 | 0.295 / 0.182 | 0.200 / 0.215 | 66 / 40 | 0.045 / 0.049 | 0.125 / 0.201 |
| Hankel DMD (replaced) | 1 / 1 of 1 | 0.466 / 0.505 | 0.027 / -0.109 | -0.104 / -0.064 | 9 / 8 | 0.228 / 0.242 | 0.685 / 0.702 |
| latent_linear | 1 / 1 of 1 | 0.450 / 0.500 | 0.062 / -0.098 | -0.065 / -0.054 | 11 / 10 | 0.224 / 0.238 | 0.681 / 0.700 |
| DMD | 1 / 1 of 1 | 0.472 / 0.520 | 0.015 / -0.143 | -0.118 / -0.097 | 9 / 9 | 0.226 / 0.239 | 0.684 / 0.699 |
| mean field | 1 / 1 of 1 | 0.703 / 0.672 | -0.466 / -0.475 | -0.663 / -0.415 | 0 / 0 | 0.287 / 0.290 | 0.765 / 0.771 |
| persistence | 0 / 0 of 1 | 0.833 / 0.881 | -0.737 / -0.935 | -0.971 / -0.857 | 1 / 1 | 0.009 / 0.011 | 0.051 / 0.045 |

**Every model that uses its context forecasts this dataset less well.** The
served recipe's mean CRPS is 10% higher than on validation, noise 0.03's too,
and those of the three linear models 8-11%. None of these four came out of the
search, and the linear models have no early stopping either, so most of the
rise is the dataset's, not the price of having chosen on validation. It grows
with the lead: for the served recipe it is 2% at 10 steps, 5% at 40 and 14% at
100 and at 237. This flow moves further from where a forecast starts: the
context climatology, which repeats the context's frames, is 2% worse than on
validation at 1 step and 18% at 237.

**The served recipe's skill holds against one climatology and falls against
the other.** Against the start's own context it is 0.255 (validation: 0.240).
Against the training datasets it falls from 0.330 to 0.224: the forecasts are
worse, and that climatology fits this dataset 5% better than validation. The
skill horizon falls from 100 steps to 58. No closed-form model beats either
climatology here.

**The rollouts keep the flow's statistics as on validation.** Their energy,
enstrophy and spectrum scores change little, and the served checkpoint's are
within every limit of the gate.

**The search's third finalist does better here than the served recipe**, 0.347
against 0.353, and each of its five seeds better than each of the served
recipe's. On validation it was 0.007 behind. The rule's margin of 0.005 is the
noise between seeds; from one realization of the flow to another, two close
recipes can differ by more, which is the price of deciding on one ([Train /
val / test split](#train--val--test-split)). It changes nothing: only 2 of this
finalist's 5 seeds pass on validation, so it couldn't have been promoted, and
test scores choose nothing. The other models rank as on validation.

### No refit on train + val

Refitting each finalist on train + val before the test evaluation (an
iterative one for the epoch count of its tuned run) would add one
realization to learn from, ~13% more frames. It would make a worse test:

- The served model is trained on the training datasets only, because the
  gate judges it on validation. A refit's test score would describe a
  model nobody serves, and nothing measured on validation would vouch for
  it.
- A refit can't be checked before test. With no held-out data left, an
  iterative refit stops at a fixed epoch count, and whether that epoch's
  network comes out usable is a draw that only test would reveal.
- It would be a code path run once: a learning-rate schedule that decays
  over the fixed epoch count trains differently from the run that chose
  it, and both would be exercised for the first time on test's behalf.
- The skill limit of an iterative canonical model needs the spread over
  training seeds on validation, which the validated runs give and refits
  wouldn't.

The normalization stats stay the training datasets' (`compute_stats`), as
the served model's are.

## Forecast scores

A surrogate is scored by forecasting a held-out dataset's whole series (917
steps for the validation dataset), so that every model -- one-step
autoregressive, whole-series, or a baseline that ignores its input -- is
scored on the same targets. The code is in `src/mhd_surrogate/evaluation/`.
This section says what each score measures; which of them decide is
[The selection rule](#the-selection-rule)'s.

### Protocol

`protocol.py`. The first `context_steps = 80` steps of the dataset
(`configs/data/re16k.yaml`) are context only and are never scored; the
model is scored on steps 80 onward (837 for validation). Eighty is about
twice the longest characteristic oscillation (~40 steps) found in the EDA,
so a model can be given a full period or two of input, and "does more
input help?" is a comparison on identical targets. A model declares how
many of the most recent context steps it reads (`window`, 0 for none);
`forecast` hands it exactly those, and rejects a window longer than the
context since it would see scored targets.

The selection rule scores forecasts from many starts, not only from the
context's end: a start every 20 frames from frame 80, each followed by 237
frames of truth ([Skill from many starts](#skill-from-many-starts)), and
3000-step rollouts from each ([Pooled rollouts](#pooled-rollouts)). The
forecast from the context's end keeps its scores under their old names
(`crps_skill_horizon`, `crps_lead_<n>`, its physics and stability scores,
...), reported.

### Metrics

They come in groups, because the flow is chaotic: pointwise error saturates
after some lead time for *any* model, so a low final-step error is neither
achievable nor the only thing worth measuring.

- *Short horizon* (`metrics.py`): RMSE and CRPS per lead time, scaled per
  channel by the training std. The CRPS of a deterministic model is its
  absolute error ([Ensembles](#ensembles)). The skill horizon is how many
  leads the CRPS stays at or below 0.32; a NaN error counts as over it, so
  a forecast that blows up loses its skill there instead of scoring the
  whole length.
- *Long horizon* (`diagnostics.py`): does the forecast stay on the
  attractor? Relative error of the time-averaged kinetic energy and
  enstrophy, the ratio of RMS divergence to the true field's (the DNS field
  is only approximately divergence-free on this grid, so the target's own
  value is the reference, not zero), and the log-spectral distance of the
  x and y spectra. A model that regresses toward the mean keeps a modest
  pointwise error but loses the small scales, which these catch.
- *Stability* (`stability.py`): how long does the forecast stay bounded?
  The forecast is cut into 100-step blocks, and a block fails when its
  mean kinetic energy or enstrophy exceeds 2x the truth's largest mean
  over any 100 consecutive scored frames (`evaluation.stability` in
  `configs/evaluation/default.yaml`). `stable_steps` is where the first
  failing block starts, and `energy_peak_ratio` / `enstrophy_peak_ratio`
  are the forecast's largest block mean over that reference, i.e. how far
  it strayed. The truth's own 100-frame means vary by ~4% (energy) and
  ~14% (enstrophy) on the validation dataset, and across the 7 training
  records and the validation one (~8,000 frames) no 100 consecutive
  frames' mean exceeds 1.03 times the validation truth's largest, so a 2x
  excess is a blow-up, not noise. The check is one-sided: a forecast that
  damps toward a smooth state is bounded, just wrong, and the guardrails
  judge that.
- *Long horizon, in time* (`diagnostics.temporal_scores`): the spatial
  scores look at each snapshot, so they can't see a forecast that has the
  right structure at every instant but the wrong dynamics. The EDA's most
  robust feature is the coherent ~24-40 step oscillation, a single sharp
  peak in the Welch spectrum of the *domain-averaged* `u_y`, so the
  temporal scores use the domain-averaged velocity: log-spectral distance
  per channel, the relative error of `u_y`'s dominant period (peak refined
  between the coarse bins by a parabola) and the ratio of predicted to
  true power at that peak (below 1 when the oscillation is damped). Welch
  uses the EDA's 200-step segments, so a held-out series gives ~7 of them:
  noisy, coarse estimates. A forecast with no oscillation at all (e.g.
  persistence, or the mean field) has an undefined period (`nan`) and a
  peak ratio of 0; so does one whose spectrum peaks in the lowest bin
  where the truth's doesn't -- a slow drift, not a period.
- *Bulk flow*: `u_y_mean_offset` is how far the time mean of the
  forecast's domain-mean `u_y` lies from the truth's, and
  `u_y_mean_std_ratio` how much it varies, both in units of the truth's
  own variability over time (~0 and ~1 for a forecast on the truth's
  statistics); `u_x_mean_offset` and `u_x_mean_std_ratio` do the same for
  the bulk streamwise flow. Against the truth they are reported for the
  forecast from the context's end, the one like-for-like comparison with
  it; the selection rule judges a rollout's bulk flow against the training
  records' range instead ([Usable rollouts and the climatological drift
  band](#usable-rollouts-and-the-climatological-drift-band)).

SPOD would give mode shapes rather than a score (it needs mode matching
between prediction and truth and an eigendecomposition per frequency), so
it stays a plotting diagnostic.

### Ensembles

`protocol.py`, `ensemble.py`. A generative surrogate (flow matching,
diffusion) samples its forecast, which is a distribution. A model with
`stochastic = True` takes `predict(context, n_steps, seed=...)` and returns
its sample for that seed; an ensemble is the samples for a start's seeds
(8 when scored, [Members and seeds](#members-and-seeds)), and a
deterministic model is a one-member ensemble. Every score of a trajectory
-- RMSE, the long-horizon and temporal scores, stability -- is the median
over the members (each one trajectory, as `predict` gives it; the ensemble
*mean* would be smooth and fail the physics), a member that produced NaN
counting as the worst. Each member's own scores of the forecast from the
context's end are kept too (`val.member_<seed>`), reported. The ensemble
adds:

- *CRPS* per lead time (`crps_mean`, `crps_lead_<n>`): E|X - y| - E|X -
  X'|/2 over members X, X' and truth y, per pixel. A proper score -- it is
  minimized by forecasting the true distribution -- so unlike a member's
  own error it doesn't reward collapsing toward the mean. For one member it
  *is* the absolute error, so deterministic and generative models share a
  score.
- *Spread vs error* (`spread_skill_lead_<n>`, more than one member):
  sqrt((M + 1) / M) times the ensemble's spread over the RMSE of its mean,
  ~1 for a calibrated ensemble of M members (Fortin et al. 2014), below 1
  for an overconfident one; over the multi-start forecasts,
  `multistart_spread_skill_lead_<n>`. Reported, not ranked or gated: the
  CRPS already penalizes an overconfident ensemble, and a limit would
  reject every flow-matching model so far (run 1: 0.29 at lead 1, 0.57 at
  lead 10; the canonical model 0.68 and 0.74, then 0.95 at lead 40 and
  1.05 at 100).

The members advance through the forecast together, a block of lead times
at a time (an 837-step member is ~1 GB), and the pairwise terms use the
cycle of members, consecutive pairs plus the one from the last back to the
first, each an independent pair, so they're unbiased like all M (M - 1) / 2
pairs, with some more variance. Like all pairs, and unlike the consecutive
ones alone, the cycle keeps the CRPS from going negative: each member is in
two pairs, and |X - X'| <= |X - y| + |X' - y|. With consecutive pairs only,
one blown-up member among 8 would drive the CRPS far below 0 at every lead
after it, and a broken ensemble would look skillful. MLflow gets the
per-lead `crps` curve (and `spread`, `ensemble_mean_rmse` for an ensemble),
and the logged pyfunc model takes `seed` as a parameter next to `n_steps`,
so a server can sample an ensemble one call per seed.

A model can also sample several members per call (`predict_members`;
`evaluation.member_batch`, 1 by default), for a GPU with room to spare.
Member k of a batch must be the sample for its own seed whatever else is in
the batch (randomness drawn per seed, not split from a shared key), so
batching only changes throughput -- up to float rounding, which GPU kernels
can vary with the batch shape. The scoring stays at one, since a member is
the one served for its seed only when sampled alone (see [Latent flow
matching](models.md#latent-flow-matching)). A search's trials, whose
networks are never served, are scored in batches of 128 (`configs/tune.yaml`,
since 2026-12-23): noise 0.03's seeds 1 and 4 come out the same, their
mean CRPS within 0.0001 and 62 and 10 of their 62 rollouts usable (one at
a time 62 and 12), in 68 s instead of 369. The search's largest network
takes 3.5 minutes; one trajectory at a time it hadn't finished after 14.
The validations during training need only the members' scores too, so they
batch theirs (`evaluation.monitor_batch`, 128): a flow-matching step of 2
members costs 2.0 ms against 1.2 ms for one, of 32 members 4.7 ms and of 64
4.8 ms (RTX 3060).

### Long rollouts

`scripts/evaluation/check_rollout_stability.py`. The scoring judges a
model on its pooled 3000-step rollouts from every start, whose scores give
each rollout's stable steps but not where or how it left the truth's range.
This script looks at one start: the context's end, or any multi-start start
(`--start`, a frame; each pooled rollout's is in `rollouts/val.json`). It
rolls a model out for `--steps` steps (3000 by default), one block at a
time (only one block in memory), and prints each block's mean energy and
enstrophy and their ratio to the truth's largest 100-frame mean -- the
selection rule's reference, the same for every start. A stochastic model
is rolled out once per member (`--members`, 8 by default) by the start's
scoring seeds, its first two the start's pooled rollouts, a summary line
per member, with the share stable against the 80% of the pooled rollouts
the gate needs usable:

```bash
uv run --extra gpu scripts/evaluation/check_rollout_stability.py --checkpoint models/latent_flow/model
uv run --extra gpu scripts/evaluation/check_rollout_stability.py --model-id m-... \
    --start 380 --members 2
uv run --extra gpu scripts/evaluation/check_rollout_stability.py --model-id m-... \
    --steps 5000 --block-steps 500
```

Where it computes a rollout as the scoring did, it reproduces it: Hankel
DMD's from frames 380 and 680 give their recorded peak ratios, and on the
CPU a generative model's stream doesn't depend on its block length (flow
matching run 1: the same frames in 32- and 100-step blocks). On the GPU a
later run needn't reproduce a generative model's scored rollout: run 1 from
frame 140, stable for 1300 and 2300 steps in its scoring, held 900 and 1900
here. The block length isn't why (on the GPU it changes the decoded frames
by ~5e-6, not the latents they come from); run 1's rollout amplifies any
rounding difference between two runs. The canonical model's doesn't
([Rounding, batches and devices](models.md#latent-flow-matching)), so there
a later run gives the scored rollout on either device.

The blocks come from `rollout.py`'s `rollout_blocks`, which streams any
forecast too long to hold at once (a served one too). A model with
`predict_blocks` streams the forecast its one `predict` call would make,
so its long rollouts are exactly the forecast it's scored on. The neural
networks carry their window from block to block as they see it, normalized
and padded; (Hankel) DMD carries its mode amplitudes. Any other model is
restarted at every block from the last `window` frames of the forecast so
far, which is the same forecast only if those frames are all of its state;
a restarted stochastic model samples each block with its own seed (the
member's for the first, then one derived from it and the block). Hankel DMD
shows how far off a restart can be: its forecast frames are the newest
blocks of its delay states, whose older blocks needn't be the frames
before, so restarting from its own last frames starts from another state,
~1e-4 of the field's RMS off on the validation dataset (a rounding error
would be ~1e-7). A model whose state is more than its last frames -- a
recurrent or reservoir network's hidden state, a generative model's random
key -- implements `predict_blocks`, or its long rollouts would quietly be a
different forecast from the one it's scored on. The test dataset is
refused, like in the forecast videos.

### On the device

Every forecast is scored where it is produced: as it streams, a block of
lead times at a time (`protocol.MemberBlocks`,
`rollout.rollout_device_blocks`), each block is reduced on the device to
what the scores need -- per step its energy, enstrophy, RMS divergence and
domain-mean velocity and the block's spectra (`stability.DeviceQuantities`,
`diagnostics.DeviceSeriesSummary`), per lead time the members' errors and
pairwise terms (`metrics.DeviceCrpsAccumulator`, `metrics.DeviceRmse`,
`ensemble.DeviceEnsembleAccumulator`) -- and only those come back; the
scores are computed from them on the host in float64. A JAX model
implements `predict_device_blocks`, so its frames never reach the host: the
U-Net streams its frames on the device, and a latent model keeps its
latents there (2.5 MB for an 837-step member at rank 750, against ~1 GB of
frames) and decodes a block of them when it's read
(`PODCodec.device_decode`). Other models (Hankel DMD, the baselines) are
scored on their `predict` frames, copied to the device a block at a time.
Scored on the host instead, a 3000-step flow-matching rollout took 16.5
s: 3.6 s of sampling, 5.1 s decoding the latents and 5.9 s the float64
energy and enstrophy. Decoded and reduced on the device, those last two
take 0.2 s.

The reductions run in float32. Against the float64 NumPy versions, which
stay as the reference the tests compare them with, they agree to ~1e-7
relative on the validation data (energy 1.5e-7, enstrophy 2.5e-7, RMS
divergence 1.3e-7, spectra 3e-7 in log10, on the GPU and on the CPU
alike), with two exceptions handled explicitly. The domain-mean `u_x` is
~1 and varies by ~0.4% over time, which the drift scores measure: one
float32 mean would be off by 5e-5 of that variation, so it is a float32
reference plus a float32 correction summed in float64 (good to ~1e-7 of
that variation). And a GPU computes a float32 matmul in TF32 by default,
whose 10-bit mantissa put the decoded frames' energy 2e-4 off: the decoding
asks for full float32 (`jax.lax.Precision.HIGHEST`), which agrees with the
host's decoding to ~1e-5 of the field's std.

### How big a score is "perfect"?

Scoring a different realization of the same flow (train datasets 0 and 10
against the validation targets) -- right dynamics, wrong phase -- bounds
what the metrics can resolve: spatial spectrum distances of 0.01-0.03,
energy and enstrophy errors under 3%, divergence ratio ~1, but temporal
spectrum distances of ~0.2, a `u_y` period error of 0.15-0.19 and a peak
power ratio of 0.95-1.14 (the true validation peak is at period 25.6, with
38% of the `u_y` power). A model's temporal scores are meaningfully off
only when they clearly exceed those values; a period error under ~0.2 is
indistinguishable from simply being a different realization.

### Against a probabilistic climatology

`reference.py`. A CRPS says how far a forecast is from the truth, not
whether that is any good; for that it needs a reference forecast that knows
nothing of the context. The mean field is one for a point forecast (its
CRPS is its absolute error, 0.64), but a weak one for an ensemble, whose
spread term a point forecast can't earn: an ensemble drawn from the flow's
own distribution scores 0.48. That ensemble, the *probabilistic
climatology*, is the standard reference of the CRPS skill score, CRPSS =
1 - CRPS / the climatology's CRPS: 1 for a perfect forecast, 0 for one no
better than knowing the flow's statistics, below 0 for a worse one
(WeatherBench 2's reference for ensembles, Rasp et al. 2024; ECMWF's
headline ensemble score is the lead time at which the CRPSS of 850 hPa
temperature falls to 25%). Its members here are every 10th frame of every
training dataset, 714 frames, the same ensemble at every lead and start
(`evaluation.reference.member_stride`). WeatherBench 2 takes the same date
of 30 past years, since the atmosphere has a seasonal cycle; this flow has
none (see [Stationarity check](eda.md#stationarity-check)), so the members
need no aligning, which the training records couldn't give anyway (the
shortest has 907 frames, the validation dataset 917). The field
decorrelates within 6-11 frames, so frames 10 apart are nearly independent
draws: with every 20th frame a validation frame's CRPS moved by at most
0.003. Its CRPS against every scored validation frame, the fair estimate
with every distinct pair of members (exact from the members sorted, not
714^2 differences), is the `reference_crps` DVC stage's output, from the
training data only.

It averages 0.477 over frames 80-916 (0.439-0.514 per frame), so the skill
threshold 0.32 is a CRPSS of 0.33 on the validation dataset, near ECMWF's
25%. The scoring reads every forecast against it at the same frames
(`multistart_crpss_mean`, one minus the multi-start curve's mean over the
reference's; `multistart_crpss_lead_<n>`; `multistart_crpss_horizon`, the
leads the curve stays below the reference's, capped at 237, NaN ending it;
per lead `val.multistart_crpss` and, from the pooled rollouts to the end
of the data, `val.rollout_crpss`), reported, neither ranked nor gated. The
reference checkpoints, from their logged curves:

| | `multistart_crpss_mean` | at lead 1 / 10 / 40 / 100 | `multistart_crpss_horizon` | pooled rollouts' curve above 0 up to lead |
|---|---|---|---|---|
| Hankel DMD | 0.027 | 0.68 / 0.32 / 0.14 / 0.01 | 104 | 104 |
| latent_linear | 0.062 | 0.74 / 0.35 / 0.18 / 0.05 | 132 | 132 |
| U-Net baseline | -0.90 | 0.94 / 0.58 / -0.37 / -1.24 | 27 | 27 |
| flow matching run 1 | 0.308 | 0.75 / 0.44 / 0.37 / 0.31 | 237 (the cap) | 645 |
| flow matching seed 43 | 0.277 | 0.75 / 0.43 / 0.37 / 0.27 | 237 | 837 (all) |
| flow matching noise 0.03 | 0.313 | 0.75 / 0.44 / 0.37 / 0.31 | 237 | 830 |
| flow matching, canonical | 0.336 | 0.77 / 0.50 / 0.40 / 0.34 | 237 | 837 (all) |

Flow matching stays better than the climatology at every one of the 237
leads, a skill score of 0.37-0.40 at lead 40 and 0.27-0.34 at lead 100, and its
pooled rollouts' curve (which averages ever fewer, earlier starts past
lead 237) stays above it to lead 645-837 of 837. The linear models fall to it at
leads 104 and 132, and their damped forecasts head on toward the mean
field's ~-0.4 (theirs is ~-0.2 by lead 500). The U-Net, the sharpest at
lead 1, is worse than the climatology from lead 27 and at -1.2 from lead
~100, its bulk flow lost (see [Input
noise](models.md#input-noise-2026-10-07)). The two horizons ask different
things: the skill horizon asks for a CRPS a third below the climatology's,
the skill score's only for any improvement, so Hankel DMD's damped forecast
has 9 leads of the one and 104 of the other.

### Against the context

`reference.py`. The climatology is unconditional, and the validation
realization isn't a random draw from it, so part of a forecast's skill
against it can be the realization's own slow state (its bulk flow's level,
say), which the context gives away, rather than dynamics. The *context
climatology* measures the skill beyond that: for each start, an ensemble of
the 80 frames of context before it, the same at every lead -- a forecast
that knows the context's statistics but not where the flow goes from there.
Its members are consecutive frames, some 10 independent draws (the field
decorrelates within 6-11 frames), but all 80 are what the forecaster is
given, and the fair estimate treats them as draws like any ensemble's (with
80 members its correction is 1/79 of the pair term). Averaged over a
frame's elements, both terms of the fair CRPS are mean distances between
two frames, so one matrix of distances between the validation dataset's
frames gives every start's ensemble at every frame: the
`context_reference_crps` DVC stage, from the validation dataset alone, its
starts the multi-start rule's. The scores against it are
`multistart_context_crpss_*` and, per lead, `val.multistart_context_crpss`
and `val.rollout_context_crpss`, reported like the climatology's; the
mean is also one of the challenger condition's scores ([The challenger
condition](#the-challenger-condition)).

Over the multi-start frames it averages 0.422 against the climatology's
0.479, a skill score of +0.12 (+0.08 to +0.14 per start), about the same at
every lead (+0.10 over leads 1-10, +0.12 over leads 100-237): the latest
frame is one member of 80, so the context helps through the realization's
state, not by being close to the next frames. Against it the skill
threshold 0.32 is a skill score of 0.24.

| | `multistart_context_crpss_mean` | at lead 1 / 10 / 40 / 100 | `multistart_context_crpss_horizon` | pooled rollouts' curve above 0 up to lead |
|---|---|---|---|---|
| Hankel DMD | -0.104 | 0.64 / 0.25 / 0.03 / -0.16 | 44 | 44 |
| latent_linear | -0.065 | 0.70 / 0.28 / 0.08 / -0.11 | 68 | 68 |
| U-Net baseline | -1.16 | 0.93 / 0.54 / -0.54 / -1.61 | 23 | 23 |
| flow matching run 1 | 0.215 | 0.71 / 0.38 / 0.29 / 0.19 | 237 (the cap) | 316 |
| flow matching seed 43 | 0.179 | 0.71 / 0.38 / 0.29 / 0.15 | 237 | 377 |
| flow matching noise 0.03 | 0.221 | 0.71 / 0.38 / 0.30 / 0.19 | 237 | 497 |
| flow matching, canonical | 0.246 | 0.74 / 0.45 / 0.33 / 0.23 | 237 | 523 |

Flow matching's skill over the 237 leads is mostly dynamics: it stays
better than the context climatology at every one of them, at a skill score
of 0.15-0.23 at lead 100, and keeps 65-73% of its mean skill score against
the climatology (0.18-0.25 of 0.28-0.34). Its long rollouts are another
matter: their pooled curve falls to the context climatology's at leads
316-523, where against the climatology it held to 645-837, so past there
they know the realization's statistics, not its course. The linear models
fall to the context climatology at leads 44 and 68 instead of 104 and 132:
their skill between those leads was the context's state, not dynamics. The
U-Net falls to it at lead 23 instead of 27. In both tables the canonical
model's row and Hankel DMD's are their DVC `evaluate` stages'; the others
are computed as the scoring computes them from the per-start curves their
evaluate runs of 2026-12-01 logged (Hankel DMD's run gives its stage's
numbers to every digit).

Hankel DMD, canonical until 2026-12-25, is worse than the context
climatology over the 237 leads, at every one of the 31 starts (-0.135 to
-0.074 over them, 5-95%): its skill over the context ends at lead 44, and
its damped point forecast pays for that after. It was served as the
baseline a learned model had to replace, not as a forecast that cleared the
bar a challenger had to: a seed must score at least 0.02 against the
context climatology, which a forecast replaying its context reaches only by
chance ([The challenger condition](#the-challenger-condition)).

## The selection rule

This is the rule early stopping, the search, the choice between finalists
and the gate apply. `metrics.selection_score` is the rule as one number,
the gate's and the challenger condition's limits a key of it; the choice
between finalists requires them and adds what no one checkpoint's score
can carry, the seed rule and the ties within the CRPS margin.

**Frozen from 2026-12-23 to 2026-12-26**, from the pull request that added
the flow-matching search's config until the test evaluation had read the
test dataset: only a bug that made a score wrong could change the rule.
Whatever else the search, the decision, the switch and the test showed was
reported, and changes a later search at most.

**Usable rollouts.** A rollout runs 3000 steps from a multi-start start.
It is *stable* if none of its 100-step blocks exceeds 2x the truth's
largest 100-frame mean of energy or enstrophy ([Metrics](#metrics)), *in
band* if over its first 837 steps each channel's domain-mean velocity has
a mean within 1 unit of the training records' level and a std over time
of at most 2 units (the *climatological drift band*), and *usable* if
both. The unit is the median std over time of the training records'
837-frame windows (u_x: 0.36% of the bulk flow; `data/climatology.py`, the
`compute_climatology` DVC stage, from the training datasets only).

**Ranking.** Candidates are ordered by:

1. the usable fraction of their rollouts against 0.8: every candidate
   reaching it ranks above every one that doesn't, these by their
   fraction;
2. of those reaching it, whether they are within the limits a finalist's
   seed has to meet, the gate's and the challenger condition's (below):
   every one within them above every one that isn't;
3. their rollouts' median stable steps (3000 for a stable candidate);
4. a stable candidate by its skill, the multi-start mean CRPS, lower
   first; an unstable one by its peak ratio (the rollouts' largest
   100-step block mean of energy or enstrophy over the truth's largest
   100-frame mean), lower first.

**Skill.** A forecast starts every 20 frames from the context's end, as
many as are followed by 237 frames of truth (31 on the validation dataset,
frames 80 to 680; `evaluation.multistart`, `protocol.skill_starts`), each
scored against the truth at the same frames. The skill is their CRPS
averaged over the starts and the 237 leads (`multistart_crps_mean`). A
generative model forecasts 8 members per start when scored and 4 at a
validation during training (`evaluation.monitor_members`), each start's
members with seeds of their own and a validation's never the scored ones
(`protocol.start_seeds`).

**During training** (early stopping, and the pruning of an exploratory
search). Each validation rolls the model out 8 times, every 80 frames
from frame 80 (`evaluation.rollouts`), with new seeds at every validation
(`protocol.rollout_seed`). It is judged by:

- the usable fraction and the median stable steps of the rollouts of the
  5 validations nearest its epoch (2 either side, shifted inward at the
  ends of the run; `evaluation.stability.neighbors`), all 40 pooled
  (`evaluation/selection.py`'s `RunSelection`);
- whether those 40 rollouts' medians are within the gate's and the
  challenger condition's upper limits on pooled rollout scores, all of
  them but the spectra's, which a validation doesn't score
  (`selection.monitored_limits`; [The limits in the
  ranking](#the-limits-in-the-ranking));
- its own skill;
- its own rollouts: an epoch fewer than 7 of whose own 8 are usable (short
  of 0.8) ranks by its window's fraction as if below the threshold, still
  above every window that is (`metrics.usable_fraction_bonus`), and
  validations sharing a window (the first and last 3 of a run) are told
  apart by their own rollouts and skill.

**The final scoring** (`evaluation/pooled.py`). Every multi-start start is
rolled out for 3000 steps on the validation dataset, a generative model by
its first two scoring seeds per start (62 rollouts,
`evaluation.rollouts.members`), a deterministic one once (31). Each is
judged as above and scored over its first 837 steps against the validation
truth's statistics over frames 80-916, the same reference for every start:
the energy and enstrophy errors, the divergence ratio, the spatial spectrum
distances and the time spectra of the domain-mean velocity. The checks pool
them: the share usable (`usable_rollout_fraction`), and for every other
score the median over the rollouts (`rollout_<name>`), the counts alongside
(`rollouts`, `stable_rollouts`, `in_band_rollouts`, `usable_rollouts`). A
checkpoint is judged on these pooled rollouts, its network's own, not on its
training window, which only estimates them. The training dataset gets the
multi-start skill only (47 starts on `re16k_t400_0`), so the train/val gap
compares like with like.

**The gate** (`evaluation/gate.py`, the DVC `gate` stage, on `metrics.json`
alone). A candidate replaces the incumbent, and the canonical model stays
canonical, only if:

- at least 80% of its pooled rollouts are usable (absolute);
- the median over its pooled rollouts of the energy and enstrophy errors
  and of the x and y spectrum distances is within limits relative to the
  incumbent's, with margins of 0.03 on the errors and 0.05 on the
  distances;
- once an iterative model is canonical (since 2026-12-25), its multi-start
  mean CRPS is within a relative limit too, with a margin of 0.005, and it
  meets what the incumbent met as a challenger (below).

A relative limit is the median of the score over the canonical recipe's
seeds that pass plus the larger of the margin and three standard
deviations over those seeds (`evaluation.gate_freeze`,
`sensitivity.frozen_limits`). A closed-form model's is its one fit's score
plus the margin, and it has no skill limit: a retrain reproduces it. The
limits are frozen when a model becomes canonical, as `gate.max_scores` and
`gate.min_scores` in `configs/evaluation/default.yaml`. They change only
with the next switch, or when what a score measures changes (then
re-frozen from the same model's scores), never to match a retrain ([The
gate's limits at a switch](#the-gates-limits-at-a-switch) has the present
ones).

**The challenger condition** (`evaluation.challenger`). A challenger, any
finalist but the incumbent, passes only if, besides the gate:

- the median over its pooled rollouts of the energy and of the enstrophy
  error in their later windows against the real flow's level is at most
  0.118 and 0.234 (`rollout_energy_later_clim_error`,
  `rollout_enstrophy_later_clim_error`: each rollout's largest |mean /
  level - 1| over the 837-step windows after its first), from flow
  matching noise 0.03's seeds that pass the gate: the median of their
  medians plus 0.03;
- the median over its pooled rollouts of each channel's largest bulk-flow
  offset from the training records' level over the 4 windows covering a
  rollout is at most 5 units (`rollout_u_x_largest_clim_offset`,
  `rollout_u_y_largest_clim_offset`), from the real records: above any
  continuation of the bulk flow's decline through them;
- its multi-start skill score against the context climatology
  (`multistart_context_crpss_mean`) is at least 0.02, three standard
  deviations of the score of a forecast that only replays its context
  frames, 0 in expectation: its dynamics add something to the context.

The limits were frozen before the search and change only when what a
score measures changes, never to pass a challenger. Once a challenger that
met them is canonical, they move into the gate as they are and hold for it
and its retrains too. That is so since 2026-12-25: they are among
`gate.max_scores` and `gate.min_scores`, and `evaluation.challenger` is
empty. Until then the incumbent was exempt: Hankel DMD's rollouts decay to
0.70 of the energy level and 0.22 of the enstrophy's (0.298 and 0.776),
and its damped forecast is worse than the context climatology's (-0.104),
as every closed-form model's are (latent_linear: 0.30, 0.78 and -0.065),
so it would have failed them (all but the bulk flow's: 0.05 units), and no
closed-form challenger could have replaced it.

**From trials to finalists** (`training/tuning.py`'s `pick_finalists`). A
search trains each configuration once, at a seed that isn't one of a
finalist's, and a trial's result is its final scoring: the ranking above on
its pooled rollouts, the gate's and the challenger condition's limits
included, which its sampler learns from too. Of the trials that pass what a
finalist's seed has to, the gate and the challenger condition, the 3 with
the lowest mean CRPS become finalists. If none of their recipes ends up
promotable (below), the next 3 trials that pass do too, once
(`evaluation.finalist_trials`). The flow-matching search's decision has one
more finalist, noise 0.03, the recipe trained with seeds 0-4 before it,
which doesn't count towards calling for the next 3. Trials are not pruned
on their validation scores: a search that prunes (`search.pruning`) is
exploratory and picks no finalists ([Which trials become
finalists](#which-trials-become-finalists)).

**Finalists are recipes** (`evaluation/sensitivity.py`). An iterative
model's finalist is its recipe trained with seeds 0-4; a closed-form
model's is its one fit. Each seed's checkpoint is judged by the ranking
above on its pooled rollouts, and against the gate and, a challenger's,
the challenger condition: below, a seed *passes* if it meets both. The
seed rule (`evaluation.finalist_seeds`): a recipe is promotable if at
least 3 of its 5 seeds pass; a closed-form model's one fit passes or
doesn't. The incumbent is a finalist in every decision: its CRPS is the
skill a challenger has to beat, the gate's limit on it being looser. A
recipe's skill is the median mean CRPS of its seeds that pass, and a
seed's *strict fraction* the share of its pooled rollouts usable under a
stability limit of 1.5 instead of 2. The promotable recipes rank by their
skill, lower first, except that those within 0.005 of the best one's are
tied (`evaluation.finalist_ties`) and rank by:

1. their median strict fraction over their seeds that pass, but only by a
   lead of at least 0.08 (5 of 62 rollouts): a tied recipe that far below
   the highest ranks below the others;
2. the incumbent first;
3. their skill.

The other recipes rank below them, the ones short of promotable by the
share of their seeds that pass, then by the median of their seeds'
scores. The winner is the best-ranked promotable recipe. It serves, of its
seeds that pass, the one with the lowest mean CRPS among those whose
strict fraction isn't 0.08 or more below the highest of theirs.

**The sensitivity check** (`scripts/evaluation/check_sensitivity.py`).
Before a search's winner is promoted, the decision between its finalists
is re-made with each of the rule's numbers moved a step either side, one
at a time: the usable threshold (0.8 to 0.7 and 0.9), the stability limit
(2 to 1.5 and 3), the band offset (1 to 0.75 and 1.25) and the CRPS
margin (0.005 to 0.0025 and 0.0075; the evaluation config's
`sensitivity`). The base rule decides. If another finalist wins under any
neighbour, the finalists are inseparable at the rule's resolution, and
the promotion's pull request records it. It is never answered by the
setting that gives the preferred winner, and the neighbours aren't moved
after a result.

**Reported, neither ranked nor gated:**

- the skill horizon, the headline number: the leads the multi-start CRPS
  averaged per lead over the starts stays at or below 0.32, capped at 237
  (`multistart_crps_skill_horizon`), with a 5-95% interval over the starts
  (`_p05`/`_p95`, as for the mean CRPS);
- the CRPS skill scores against the probabilistic climatology and,
  beyond the challenger condition's mean, against the context
  climatology, and the spread-skill ratio ([Forecast
  scores](#forecast-scores));
- each rollout's energy and enstrophy against the real flow's level,
  beyond the challenger condition's medians ([Energy and enstrophy
  against the real flow](#energy-and-enstrophy-against-the-real-flow));
- the pooled rollouts' time spectra (`val.rollout_temporal_*`,
  `val.rollout_u_y_*`), the drift band over the 4 windows covering a
  rollout and the slow-variability ratio (at a switch too: [Usable
  rollouts and the climatological drift
  band](#usable-rollouts-and-the-climatological-drift-band)), the CRPS to
  the end of the data
  (`val.rollout_crps`), each rollout's scores (the artifact
  `rollouts/val.json`) and their signed offset from the climatology's level
  (`<channel>_clim_signed_offset`);
- the scores of the forecast from the context's end, including its
  bulk-flow band against the truth (`u_x_mean_offset`, ...);
- the mean RMSE over all leads, which is not a selection metric: it
  rewards forecasts smoothed toward the mean ([The CRPS, averaged over the
  leads](#the-crps-averaged-over-the-leads)).

## Why the rule is built this way

### Stability first

A surrogate is useful for as long as its forecast stays close to the
truth, and only if it stays bounded after that. Short-horizon scores can't
see a blow-up: the first U-Net search picked, by skill horizon alone,
models whose energy is 1000x the truth's by the end of the validation
forecast (see [First search](models.md#first-search-2026-10-06)). So the
usable fraction comes first and the skill last.

Among unstable candidates, lasting longer wins, then straying less. Most
unstable forecasts last 0 or 100 steps (362 of the U-Net runs' 524
unstable validations) while their peaks range from 3x to 60,000x; skill
can't tell a forecast that strays 3x from one that blows up 1000x, and
optimizing it among unstable models is what picked the first search's
blow-ups. With the peak ratio, early stopping and the search are pushed
toward stability even while nothing is stable yet. A stable forecast's
peak ratio isn't used: below the truth's range it means damping, which the
stability check is deliberately one-sided about.

### An epoch is judged with its neighbours

Early stopping keeps a run's best validation, the best of ~30 draws, and a
validation's own rollouts are few, drawn anew each time. Judged by its own
8 alone, a recipe whose rollouts are usable 52% of the time (flow matching
run 1's pooled rollouts) would have 7 of them usable at some validation in 3
runs of 4, and that epoch would rank on skill like a stable one's.
Neighbouring windows share most of their rollouts, so a run's windows are
far fewer independent chances, and an isolated epoch whose 8 rollouts came
out usable by luck doesn't reach the threshold: its neighbours' failures
count against it. Before rollouts were judged, the median U-Net run was
stable on the validation forecast at 2 of its 30 epochs, mostly isolated
ones, and only 1 of 21 runs ended on a stable epoch.

The pooled fraction speaks for the neighbours' networks, though, and an
epoch's own rollouts are the only direct look at its network, while among
the epochs at the threshold the best skill is where a less stable network
would win. Hence the guard: an epoch whose own 8 fall short of 0.8 is kept
only if no epoch reaches the threshold with its own rollouts too.

How often a run's *best* window reaches 0.8 by luck, simulated for a
recipe whose rollouts are usable with probability p at every epoch, 30
validations per run:

| rollouts per validation, guard | p = 0.52 | 0.6 | 0.65 | 0.7 | 0.75 | 0.8 | 0.9 |
|---|---|---|---|---|---|---|---|
| 2, one of its own usable (until 2026-12-04) | 0.60 | 0.86 | 0.95 | 0.99 | 1.00 | 1.00 | 1.00 |
| 8, its own at least 0.8 | 0.00 | 0.06 | 0.26 | 0.63 | 0.94 | 1.00 | 1.00 |

With 8, half the runs reach it at p = 0.69, a little below 0.8, which errs
toward keeping a recipe at 0.8 (it reaches the threshold in every
simulated run); the gate then holds the kept network itself to 0.8 on its
pooled rollouts. More rollouts without the window don't do it: 16 per
validation judged alone still let p = 0.52 through in 38% of runs (30
independent looks). And the guard is what tells networks apart within a
run: in runs whose epochs alternate at random between networks usable 50%
and 95% of the time, the kept epoch is a 95% one in 97% of runs (64% with
2 rollouts and the old guard). The guard demotes a good network's epoch
more often (one usable 90% of the time has 7 of 8 usable at 81% of its
epochs), which costs only skill: the pick moves to another of its epochs
at the threshold.

### Skill from many starts

One trajectory's skill swings on its own events. Every model's CRPS from
frame 80 has a hump at leads 23-26 (Hankel DMD 0.46, latent_linear 0.47,
the flow-matching runs 0.36-0.40), an event of that trajectory: a model
~0.04 better at leads 13-28 would clear it and jump from a horizon of ~12
to ~140. And frame 80 is the hardest of the starts for every flow-matching
model: horizon 10-12 against a median start's 42-50, one model's
per-start horizons spanning ~10-150 (Hankel DMD: 7, median 9). Averaged
over the 31 starts, the CRPS per lead has no hump left (its largest dip
0.007). Two disjoint halves of 16 starts (every 40 frames from 80 and
from 100) ranked three flow-matching runs alike (horizons 71/85, 64/77 and
85/91), where frame 80 alone had put the worst of them first by CRPS at
lead 10.

**237 leads** is 917 - 680: every start reaches it, so every lead averages
all 31. Past it only the earliest starts would be left, one fewer every 20
leads, and they aren't typical: at leads 151-200 the early 8 of 16 starts
(every 40 frames) score 0.02 worse than the late 8 for every flow-matching
model and 0.02 better for both linear models, so the average would drift
by ~0.01 as the late starts dropped out -- ~50 leads of horizon on flow
matching's flat curve there -- in opposite directions for the two
families. So
the mean is over 237 leads, every start weighing alike. The rule defines
the starts, not a list of frames, so the test dataset gets its own without
being read before the final evaluation.

**The stride** is 20 frames, for two reasons. Every start adds its own
members' draws, so the per-epoch skill's noise halves against a stride of
40 (the final scoring's interval is no narrower, being bounded by the one
trajectory, not by how many starts sample it). And the starts' phases
spread on any dataset. The flow's coherent oscillation, the domain-mean
`u_y` the EDA found, has a period of 24.8-36.3 frames on the readable
datasets (25.1 on validation), and its phase drifts little, so a stride
near a whole period bunches the starts at a few phases: 40 would for any
period of ~38 or more, beyond what the 8 datasets show but not excluded,
and the test dataset's period can't be looked at. 20 frames advance
0.5-0.83 cycles for any period of 24-40. The starts' mean resultant length
(1 = one phase, ~0.16 for 31 random ones) is 0.00-0.08 at stride 20 and
0.05-0.21 at 40 on the 8 datasets; 44, the other stride between whole
periods, reaches 0.55. That is insurance, not a measured bias: over the 31
starts the phase explains 2-20% of a start's CRPS at lead 10 (one model of
six at p < 0.05).

**Intervals.** The 5-95% interval of the mean CRPS and of the horizon is a
circular block bootstrap over the starts (`evaluation/bootstrap.py`: runs
of 8 consecutive starts, 160 frames, which share the trajectory's events,
1000 resamples, seeded), reported, not ranked on. Each start's members
having seeds of their own, resampling the starts resamples their draws
too: the interval covers which starts and which members, not which network
a retrain with another seed gives. Checkpoints closer than their intervals
are compared on the same resampled starts:
`scripts/evaluation/compare_multistart.py RUN_ID RUN_ID` reads the runs'
per-start curves (the run artifact `multistart/val.json`) and prints how
often each ranks first by the mean CRPS, with the interval of the
difference. It compares networks (epochs, seeds), never recipes ([Recipes,
not checkpoints](#recipes-not-checkpoints)).

### The CRPS, averaged over the leads

**The CRPS, not a pointwise error.** Pointwise error penalizes a realistic
forecast twice once it has lost the truth's phase -- for missing the
truth's features and for placing its own where the truth has none -- while
a forecast smoothed toward the mean pays once: the U-Net's RMSE saturates
at ~1.45, Hankel DMD's damped forecast's at ~0.82. A member's RMSE would
rank a generative model's realistic samples below the smooth forecasts
they're meant to beat; the CRPS is proper, its spread term credits an
ensemble whose members disagree as much as they miss, and two members
estimate it without bias. For the same reason the mean RMSE over all leads
isn't used: after a few dozen steps every forecast of this chaotic flow has
decorrelated, and from there pointwise error favors whatever sits closest
to the mean (in the DMD rank sweep it ranks the smoothest, lowest-rank
model first). Skill horizons in [Models](models.md) from before 2026-10-27
are RMSE ones (`skill_horizon`, at an RMSE of 0.5); since then they are
CRPS ones (`crps_skill_horizon`), and the two never share a name.

**The mean, not the horizon.** On flow matching's averaged curves the
horizon tells candidates apart poorly: where they cross 0.32 they rise
0.0006-0.0009 a lead (the linear models' ~0.01), and 25-34 of the 237
leads lie within 0.01 of it (Hankel DMD's 2), so a hundredth of CRPS moves
the horizon by tens of leads. The CRPS averaged over all 237 leads resolves
far more. Paired over the same resampled starts, the difference between
two checkpoints over its bootstrap sd:

| pair (first named better) | horizon | CRPS at lead 10 | mean CRPS |
|---|---|---|---|
| flow matching run 1 vs seed 43 | 1.9 | 0.7 | 6.2 |
| noise 0.03 vs seed 43 | 1.7 | 1.0 | 9.0 |
| noise 0.03 vs run 1 | 0.1 | 0.6 | 1.3 |
| latent_linear vs Hankel DMD | 3.4 | 5.8 | 10.8 |

Within one validation it is the same: over 8 groups of a validation's 4
member seeds per start, one network's horizon moves by 6-10% and its mean
CRPS by 0.8-1.2% (0.0025-0.0041), against a difference of 0.015 between
two seeds of one recipe. Wherever the horizon was sure of an order, the
mean agrees. And the horizon sees only the leads before it: the U-Net
baseline's 17 beats the linear models' 9 and 11, while its mean CRPS, its
bulk flow lost, is twice theirs (0.91 against 0.45-0.47).

The mean has a cost on deterministic models. For an ensemble the CRPS is
proper at every lead: on average no forecast scores better than the true
distribution, a smoothed one included. For a single member it is the
absolute error, whose best forecast is the conditional median, once the
phase is lost a smooth field. Measured on noise 0.03's 8 members from the
31 starts, their mean as one forecast scores 0.49 over the 237 leads, one
member alone 0.67 and the ensemble 0.33 (horizons 6, 5 and 75). So the
mean doesn't rank a smoothed forecast above a generative model's ensemble,
but among deterministic candidates (a DMD rank, a U-Net's epochs) it
rewards damping, here by about a quarter of the error. The gate's physics
guardrails bound it.

**Every lead weighs alike** (2026-12-22, review 2's C6), and 197 of the
237 lie past the 40th, so the mean ranks flow-matching models mostly by
their later leads, where they differ most. Over the first 40 all eight
flow-matching checkpoints lie within 0.0053 of each other, and noise
0.03's seed 1, the one that recipe would serve, is last, by more than the
starts' noise: paired over the same starts, a difference between two of
the recipe's passing seeds has a bootstrap sd of 0.0011-0.0015 there
(0.003-0.006 over leads 41-237), and seed 1 trails seed 3 by 0.0053 (3.9
sd) and seed 2 by 0.0049 (4.3 sd), while over all 237 leads the passing
seeds lie within 1.5 sd of each other. Whether such a gap is the network's
or this realization's, no dataset that may be read can tell. The one other
realization scored, `re16k_t400_0`, is a training dataset, and over its
first 40 leads the five seeds come in the order of the epochs early
stopping kept, as a fit to their own training data would (but for two
0.0002 apart): seed 2, kept at epoch 17 of 30, is last there by
0.008-0.015, though second on validation.

Between recipes the early leads do say something the mean hides
(corrected 2026-12-23; the text had them add nothing). Noise 0.03 and no
noise, at the same seed, differ over the first 40 by 0.0030 (sd 0.0027),
and Hankel DMD trails noise 0.03's seed 1 there by 0.076 (sd 0.002), as at
every lead. But the U-Net leads flow matching over leads 1-14, and flow
matching overfits them: over leads 1-10 its CRPS on validation is 2.0-2.4
times the one on the training dataset `re16k_t400_0` (latent_linear, on
the same codec: 1.47; Hankel DMD 1.14, the U-Net 0.96), and noise 0.03's
seeds are best at lead 10 after 2 or 3 epochs and 10-13% worse after 30.
Early skill alone the mean can't see: as good as the U-Net over leads
1-14, flow matching would gain 0.005 in it, the tie margin. What cures the
overfitting it does see: trained for 3 epochs instead of 30, seed 42 is
better at every lead, by 0.011-0.012 in the mean without input noise. So
the early leads still get no score of their own, and the search varies the
length of the schedule ([The flow-matching
search](models.md#the-flow-matching-search)). Early skill is reported at
leads 1, 10 and 40 (`multistart_crps_lead_<n>`), where seed 1 is the worst
of the five at leads 10 and 40.

**The horizon's threshold, 0.32,** is a CRPS skill score of 0.33 against the
probabilistic climatology, measured over every scored frame (ECMWF's
headline score uses 0.25, which would be 0.358 here). It was first set as
half the mean field's CRPS from frame 80 (0.64 over the first 40 leads), as
the RMSE threshold of 0.5 was about half its RMSE; averaged over the 31
starts that would be 0.35, and 0.32 was kept because run 1's and noise
0.03's averaged curves cross it more steeply (0.0006-0.0007 a lead, against
0.0003-0.0004 at 0.35), so their horizons' 5-95% intervals over the starts
are half as wide (31 and 35 leads, against 70 and 61). Persistence has one
step of skill from every start (0.24-0.31 at lead 1), the mean field none at
any scored frame (0.63-0.75).

### Members and seeds

**Four members per start** at a validation, because two made the
per-epoch skill noisy on flow matching's flat curves: over 8 groups of
member seeds, four give a horizon sd of 4.4-7.4 leads, two 6.6-18, and a
mean CRPS sd of 0.0025-0.0041. A validation's seeds are the same at every
epoch, so each draws the same noise, which keeps similar networks'
forecasts comparable while they stay close. Early stopping carries the
remaining noise; the final scoring's 8 members, other seeds than the
validations', measure again, and a search ranks its trials by that.

**Each start's own seeds.** Member m of the k-th start (the context's end
is the 0th) has seed 1000 k + m when scored, so the forecast from the
context's end keeps seeds 0-7, and 1000 k + 500 + m at a validation. A
generative model draws each step's noise from the seed and the step's
index (`flow.step_noise`), so one seed at every start would replay one
noise sequence from each, and that matters. Rolled out 3000 steps from 16
starts with seeds 0-7 at each, run 1's 39 failures of 128 clustered by seed
(10, 1, 5, 1, 5, 1, 4 and 12 per seed; p < 0.001 in a permutation test) and
not by start (p = 0.49), seed 0 failing in the same block from 6 starts:
128 such rollouts would have been 8 draws. And the starts' average then
carries a noise common to all of them, which a bootstrap over the starts
can't see: with seeds 0-7 at every start, run 1 against noise 0.03 came
out 71 against 85, noise 0.03 first in 96% of the resamples, where 128
members per start tie them (71, 72). For the same reason the pooled
rollouts during training draw new seeds at every validation
(`protocol.rollout_seed`): with the same seeds at every validation a
window's fraction would measure those seeds. And the test dataset's starts
draw none of validation's ([The test evaluation](#the-test-evaluation)).

**A validation's seeds are never the scored ones,** because early stopping
keeps the epoch whose members look best, and scored again they would
flatter it. The kept flow-matching runs, selected before this rule on
seeds 0 and 1 from frame 80, show it: at their kept epochs those two seeds
scored 0.7-1.2 sd better at lead 10 than 31 fresh pairs (ranks 5, 7 and 12
of 32), while on what the rule had not looked at, the CRPS over all 237
leads, they ranked 18, 19 and 11. Diluted among the 8 members scored, of
which they were two, the flattering was 0.002-0.004 of CRPS at lead 10,
against differences of ~0.01 between epochs.

### Usable rollouts and the climatological drift band

Stability used to come from the validation forecast from the context's
end, and the 3000-step rollout a served forecast may need was checked only
on a finished candidate, so early stopping and the search could keep an
epoch whose rollouts blow up. So every validation rolls out 3000 steps,
and the rule counts usable rollouts.

**Why a climatology.** The validation truth exists for frames 80-916 only.
A rollout from the context's end covers them in its first 837 steps, one
from frame 400 covers 517 of them, and the real bulk flow declines through
every record (all 8 readable ones, by 0.02-1.27 units per 1000 frames;
validation 0.94), so a fixed truth window would judge later starts against
frames they don't cover: a model tracking the truth exactly would start
0.3 units off from frame 400 and 0.56 from frame 680. The climatology
judges every start's rollout alike; the first 837 steps only, because
later ones reach times since the records' start that no record shows
(whether the decline goes on past 1248 frames can't be checked). 1 unit is
~2.6x the largest real window's offset (u_x: 0.34 in the 66 training
windows, 0.30-0.38 in the validation ones; u_y at most 0.09), and a std
ratio of 2 against real windows' 0.85-1.19.

On the reference checkpoints' 3000-step rollouts from all 31 starts with
the scoring's seeds (62 per flow-matching run, 31 per deterministic model;
measured 2026-11-26):

| model | stable over 3000 | in the band | usable |
|---|---|---|---|
| Hankel DMD | 100% | 100% | 100% |
| latent_linear | 100% | 100% | 100% |
| flow matching run 1 | 52% | 98% | 52% |
| flow matching seed 43 | 92% | 73% | 65% |
| flow matching noise 0.03 | 98% | 98% | 97% |
| U-Net baseline | 77% | 0% | 0% |

Seed 43's bulk flow sits ~0.6 units above the climatology (up to 1.9),
where no real window passes 0.38; a band around the validation truth hid
that, the validation trajectory's own level being 0.30 above the
climatology. The U-Net's 7% loss of bulk flow is ~46 units.

**The later windows and slow variability** (decided 2026-12-21). Two more
of a rollout's scores are logged, neither ranked nor gated, at a switch
either: the band over the 4 windows covering a rollout
(`windows_in_band`), and the slow-variability ratio
(`<channel>_slow_std_ratio`: the std of the bulk flow's 100-step block
means within 837-step windows from step 300, over the real windows'). They
had been left to be decided at the canonical switch, which would have
taken their numbers from the winner, as a guardrail on the later energy
would have ([The challenger condition](#the-challenger-condition)).
Neither can be gated on what the records show:

- **The band over the later windows** holds the bulk flow to a level the
  records contradict. It declines in all 8 readable records, at rates
  that depend on the fit over records of 907-1248 frames (0.02-1.27 units
  per 1000 frames above; by least squares over each record's frames
  0.03-1.50, validation 1.15). A forecast that went on declining at the
  validation record's least-squares rate would end its largest window
  2.2-2.9 units off from the 31 starts, none of its rollouts with all 4
  windows in the band, while flow matching's rollouts return to the
  training level (the pooled median of their largest offset is 0.32-1.01
  for every network measured but noise 0.03's seed 4, whose rollouts blow
  up). The band would reject the forecast the records point to. And the share of the usable rollouts
  with all 4 windows in it spreads over noise 0.03's own networks (seeds
  0-3: 0.90, 1.00, 0.98 and 1.00; the October seed-42 network 0.77), so a
  threshold would sit inside one recipe's seed spread.
- **The slow-variability ratio** of the real training windows spans
  0.42-1.62 (the validation record's 0.76-1.56). Flow matching's pooled
  medians, 1.07-1.55, lie inside it (but noise 0.03's seed 4, whose
  rollouts blow up: 1.72), three of them within 0.1 of the top: a limit
  from the records would sit at the models' own level, where seed noise
  decides. A lower one would only repeat the challenger condition's
  verdict on damped models (Hankel DMD: 0.01). And the wandering it
  measures is small: the real windows' block means spread by 0.13% of the
  bulk flow, flow matching's by up to about 0.2%.

What the band over the later windows was there to catch, a bulk flow that
drifts away after its first window, is held instead to a looser limit,
one the records don't contradict ([The challenger
condition](#the-challenger-condition)). The two are revisited only if a
record longer than a rollout shows whether the decline goes on, not at a
switch.

### Energy and enstrophy against the real flow

Usable says a rollout stays bounded and keeps its bulk flow in the band;
it doesn't say the rollout keeps the real flow's energy. The climatology
also records the real energy and enstrophy level, the mean of the training
records' 837-frame window means (0.924 and 27.28), and every rollout
reports its first window's mean over it (`energy_clim_ratio`,
`enstrophy_clim_ratio`) and the largest |mean / level - 1| over its later
covering windows (`energy_later_clim_error`, `enstrophy_later_clim_error`),
pooled as medians like its other scores (`rollout_*`; at every validation
`val_monitor.rollout_*`). The real flow's own windows stay within
0.993-1.006 of the energy level and 0.977-1.014 of the enstrophy's (the
validation record's 0.996-1.000 and 0.999-1.009). The reference
checkpoints' rollouts from the 31 starts (re-run on the GPU in batches, so
statistically like the scored ones, not the same draws):

| model | usable | energy, first window (10-90%) | energy, later error | enstrophy, first window | enstrophy, later error |
|---|---|---|---|---|---|
| Hankel DMD | 100% | 0.77 (0.75-0.78) | 0.30 | 0.32 | 0.78 |
| latent_linear | 100% | 0.78 (0.76-0.79) | 0.30 | 0.32 | 0.78 |
| flow matching noise 0.03 | 95% | 1.03 (0.94-1.18) | 0.10 | 0.94 | 0.18 |
| flow matching seed 43 | 71% | 1.01 (0.96-1.14) | 0.09 | 0.95 | 0.18 |
| flow matching run 1 | 56% | 1.02 (0.97-1.18) | 0.46 | 0.97 | 0.55 |
| U-Net baseline | 0% | 0.81 (0.78-0.95) | 0.22 | 1.33 | 0.46 |

The linear models decay toward the mean flow (energy 0.5 of 0.92 is the
mean flow's), every rollout of theirs usable. Flow matching's median
rollout keeps the level within a few percent, but its rollouts' first
windows spread from 0.94 to 1.18 of it (10th to 90th percentile), where the
real records' windows stay within 0.7%, and run 1's heat up as they go
(its windows' medians 1.02, 1.13, 1.27, 1.36). No band from the real flow
fits that: a few times its 0.7% and 2.3% leaves no model usable, the
incumbent included, so the gate would fail and no candidate reach the
rule's threshold (noise 0.03 at ±5%, 10% and 15% on every window: 0%, 5%
and 24% usable), and a looser one would be set by the models. A band on
one side only would let a rollout that lost 78% of its enstrophy pass and
fail one 15% too energetic. So no band holds each rollout to the real
level; a challenger's typical rollout is held, over its later windows, to
the level a flow-matching recipe measured before the search reaches
([The challenger condition](#the-challenger-condition)).

The later windows assume more than the first. No record shows the flow
past 1248 frames (they start after the simulation's 400-step spin-up), and
a rollout from frame 80 runs to frame 3080, so they compare the rollout
with a level that may have moved since. Within the records it holds: the
energy level's least-squares trend is -4.8% to +3.6% per 1000 frames, mixed
in sign and at most about three standard errors (of 100-frame block
means), +0.5% pooled; its mean-flow part declines in every record (the bulk
flow's decline, -0.27% of the energy per 1000 frames). The enstrophy is
noisier, -9% to +13%, 6 of 8 records rising, +2.9% pooled. Continued to a
rollout's end, those trends would move the level by about +1.5% and +8%,
beside later errors of 0.09-0.46 and 0.18-0.78. The first window is the
comparison the records support (from starts after frame 411 it too passes
frame 1248, as the drift band's does), so it is reported apart. And the
spread of flow matching's rollouts doesn't rest on the level at all: from
the same steps they disagree with each other by far more than the records,
at the same times since their starts, do.

### Pooled rollouts

The final scoring and the gate judge a model on rollouts from every start,
not on the forecast from the context's end, because one trajectory's scores
swing with its own events and draws. Hankel DMD's energy error is 0.264
from frame 80, the worst of its 31 starts (0.206-0.264, median 0.228), its
enstrophy error 0.728 against a median of 0.685, so limits frozen on it
would sit ~0.04 looser than its typical start, more than the 0.03 margin. A
flow-matching model's members vary more than its starts, so one start's
8-member median carries noise of the margin's size. And many contexts with
seeds of their own estimate how often a served forecast is broken, across
the contexts and seeds serving faces, where 8 members from one context
sample one context. At a per-rollout survival of 0.9 the share of 62 has a
standard error of ~0.04.

| Hankel DMD | from the context's end | pooled (median over 31) |
|---|---|---|
| energy error | 0.2635 | 0.2276 |
| enstrophy error | 0.7276 | 0.6854 |
| spectrum x distance | 2.623 | 2.691 |
| spectrum y distance | 2.097 | 2.147 |

All 31 of its rollouts are usable, and until the switch of 2026-12-25 the
gate's relative limits were its pooled medians plus the margins, rounded by
hand to the nearest third decimal: 0.258, 0.715, 2.741 and 2.197. So the
enstrophy and x-spectrum limits lay 0.0004 and 0.0001 under their sums
(0.7154 and 2.7411); `gate_freeze`, which came later (#136), rounds up, to
the fourth. The noise-0.03 flow-matching checkpoint has 60 of its 62 rollouts
usable (all 62 stable, 60 in the band; medians 0.049, 0.099, 0.79, 0.74).

A rollout counts only if it passes every absolute check: one that blows up
or drifts is a broken forecast, served to whoever asks for that context and
seed, whichever check it fails. Were each rollout broken with probability
q, a generative model's 62 would reach 80% usable 99% of the time at q =
0.1, 53% at q = 0.2 and 4% at q = 0.3 (a deterministic model's 31: 97%,
57%, 14%). The relative guardrails take the median over the rollouts, so no
single trajectory, lucky or blown up, decides. Each rollout's time spectra
are scored as the forecast from the context's end's are (a spectrum is a
statistic, not a phase, so the truth's frames serve every start), which
removes one start's draw from them: the noise-0.03 model's 62 rollouts
span a `u_y` period error of 0.0003-0.48, its forecast from the context's
end 0.27, their median 0.15, the spread a different realization with
perfect dynamics scores (0.15-0.19). The bulk-flow band against the truth
is left out of them, the truth's frames being a later start's past.

| | Hankel DMD, from the context's end | Hankel DMD, pooled | noise 0.03, from the context's end | noise 0.03, pooled |
|---|---|---|---|---|
| `temporal_u_x_lsd` | 4.31 | 4.40 | 1.14 | 1.13 |
| `temporal_u_y_lsd` | 4.04 | 4.08 | 0.37 | 0.38 |
| `u_y_period_error` | 0.039 | 0.065 | 0.27 | 0.15 |
| `u_y_peak_power_ratio` | 0.17 | 0.29 | 1.03 | 0.89 |

Hankel DMD damps the domain-mean flow (its spectra ~4 decades off), flow
matching keeps the oscillation's power within ~10% at the median. The time
spectra need the scored window to be at least Welch's 200-step segments,
which `pooled_rollouts` checks.

### The guardrails

The physics scores are guardrails, not objectives: optimizing one directly
invites gaming it. The relative margins, 0.03 on the energy and enstrophy
errors and 0.05 on the spectrum distances, are about the spread a
different realization of the flow scores (energy <1%, enstrophy <3%,
spectrum 0.01-0.03; [How big a score is
"perfect"?](#how-big-a-score-is-perfect)), so a candidate isn't rejected
for a difference that is noise. Against an iterative incumbent the spread
of its seeds is part of that noise ([The gate's limits at a
switch](#the-gates-limits-at-a-switch)).

The bulk-flow band is absolute, not relative to the incumbent: a limit
relative to an incumbent that damps the domain mean (Hankel DMD: 0.19 and
0.17 on `u_x`, 0.07 and 0.41 on `u_y` against the validation truth) would
fail a model with the truth's own variability. Its unit is small: the
truth's domain-mean `u_x` stays at 1 +- 0.0042 and `u_y` at 0 +- 0.0055
(against per-pixel stds of 0.82 and 0.44), an empirical property of this
flow -- the domain has an inlet and walls and is a slice of a 3D run, so
no conservation law pins them. `u_y`'s fluctuation is the ~25-step
oscillation the EDA found; `u_x`'s has no such peak, only a broad
low-frequency bump. A different realization scores at most 0.15 and
0.98-1.02 on `u_y`, at most 0.33 and 0.76-0.96 on `u_x` (all 7 train
datasets against the validation truth), so the limits sit 3-7x and 2x
above that noise floor. On the scale of the field they are strict (1 truth
std is ~0.5% (`u_x`) and ~1.2% (`u_y`) of a point's typical velocity,
where the energy error tolerates tens of percent). The bulk flow's own
scale is chosen because a drift beyond it swamps the oscillation in `u_y`,
the one coherent temporal signal established in this flow, and is a wrong
bulk flow in `u_x`. The energy error sees neither: `u_y`'s mean enters it
squared, and the U-Net baseline loses 7% of its bulk flow (domain-mean
`u_x` 0.930, 17 truth stds low) with an energy error of 1%, the lost
mean-flow energy made up by extra fluctuation energy. Outside the band a
forecast carries a spurious net flow (see [Input
noise](models.md#input-noise-2026-10-07)); the limits are one-sided like
the stability check, since a still mean is harmless.

The other oscillation scores (period error, peak power ratio) are reported
but not used to decide: on a single validation realization their noise
(period error 0.15-0.19 for perfect dynamics) is as large as the
differences between models so far.

### The limits in the ranking

A finalist's seed has to pass the gate and the challenger condition as
well as reach 0.8 usable. Until 2026-12-21 only the final scoring checked
them: early stopping kept the most skilful epoch of those reaching the
threshold, and a search's sampler learned the same order, while the
result table and the pick put the trials that fail them last. Early
stopping could keep a network that fails where another epoch of its run
passes, and the sampler could spend its trials around a configuration
none of whose trials can become a finalist. Now the ranking holds every
candidate to them, an epoch, a trial or a seed: of those reaching the
threshold, the ones within the limits come first.

It matters because of where the limits sit. The usable check lets a
rollout run up to 2x the truth's level, while the challenger condition's
later-window limits lie just above the recipe they were frozen from:
noise 0.03's passing seeds' pooled medians are 0.075-0.091 and
0.188-0.215 against 0.118 and 0.234. A recipe a little hotter stays usable
and fails, and its skill, over the first 237 leads, can't see its later
windows. The other limits leave flow matching room: energy and enstrophy
errors 0.04-0.05 and 0.11-0.15 against 0.258 and 0.715, bulk-flow offsets
at most 0.6 against 5, the context skill score about 0.20 against 0.02,
the spectra about 0.78 against 2.7.

**Early stopping** judges the limits as it judges the usable fraction, on
the pooled rollouts of an epoch's window: their medians over 40 rollouts,
where an epoch's own 8 swing (the later-window enstrophy error of noise
0.03's seeds ranges over 0.12-0.23 between their epochs at the threshold,
their windows' over 0.17-0.21). There is no guard on an epoch's own
rollouts. The fraction's guard answers a measured trade, the most skilful window
reaching the threshold being where a less stable network wins; skill and
the later-window errors don't trade that way (across those epochs of
seeds 0-3 their correlation is +0.14, the more skilful epochs if anything
cooler). A validation scores everything the limits read except the
spectra, too slow to score every epoch, and the scores that aren't
medians over rollouts (the context skill score; once an iterative model
is canonical, its CRPS limit): the final scoring judges those alone
(`selection.monitored_limits`). They left flow matching ~3.5x and ~10x
room under Hankel DMD's limits. The switch froze the spectra's near flow
matching's own (0.979 and 0.955), and validations still don't score them:
of the search's 200 trials only 2 lie over one of the two, and both miss an
enstrophy or energy limit that validations do check.

A switch also re-freezes limits early stopping reads: the one of 2026-12-25
set the energy and enstrophy errors' at 0.0705 and 0.3045, from 0.258 and
0.715. The served seed was early-stopped under the limits before the switch
(every run logs them, in its `config.json`), so a `train` stage that
retrains it under the new ones could keep another epoch. The switch's
`train` stage settles it: it retrains the served seed under the limits
early stopping held that seed to, so that it keeps the same epoch, and must
reproduce its checkpoint ([The served seed in the
pipeline](data.md#the-served-seed-in-the-pipeline)). For this winner the
limits made no difference: of its epochs only the last had enough usable
rollouts of its own (8 of 8, after 6 of 8).

The final scoring stays an independent check: its 62 rollouts start
elsewhere and draw other seeds, so choosing the epoch on the validations'
rollouts doesn't flatter it, just as for the usable fraction. And a limit
stays pass/fail: within it nothing rewards a lower error, so no guardrail
turns into an objective ([The guardrails](#the-guardrails)).

On noise 0.03's seeds 0-4 it changes nothing (their logged validations,
a window's medians taken as the median of its validations' medians):
every epoch reaching the threshold is within every limit, the closest the
later-window enstrophy error at 0.211 and energy error at 0.108, so seeds
0-3 keep epochs 28, 24, 17 and 25, and seed 4 has none at the threshold.
Their runs stand as the recipe's seeds.

**The search** learns the same order. A trial that reaches the threshold
but fails the gate or the challenger condition scores below every one that
passes and above every one short of the threshold, the order the result
table and the pick already used (`metrics.usable_fraction_bonus`). Optuna's
TPE sampler ranks the finished trials by their result and models the best
tenth apart from the rest, 1-3 of 24 trials: a usable trial running hot
in its later windows, the most skilful, would be that tenth, and the next
proposals would cluster around a configuration none of whose trials can
become finalists. Optuna's own constraint handling
(`Trial.set_constraint`) was the alternative, but it ranks a trial that
violates a constraint below even an unscored one, orders such trials by
the sum of their violations, here in different units, and Ray Tune's
Optuna searcher tells Optuna nothing but a trial's result.

### Which trials become finalists

A search's budget goes to three things: how many configurations it tries,
how well it measures each, and how many of them it trains again with the
finalists' seeds. The numbers below come from flow matching noise 0.03's
seeds 0-4 ([Recipes, not checkpoints](#recipes-not-checkpoints)), whose
differences are all seed noise:

| seed | window at validation 4 | at 12 | best window first at 0.8 | kept epoch's mean CRPS | final scoring's | pooled rollouts usable |
|---|---|---|---|---|---|---|
| 0 | 0.03 | 0.45 | validation 18 | 0.332 | 0.343 | 61 of 62 |
| 1 | 0.00 | 0.70 | 17 | 0.328 | 0.337 | 62 |
| 2 | 0.09 | 0.50 | 18 | 0.339 | 0.339 | 61 |
| 3 | 0.00 | 0.58 | 22 | 0.331 | 0.337 | 62 |
| 4 | 0.03 | 0.58 | never | 0.332 | 0.329 | 12 |

(Window: the usable fraction of the best validation so far, judged with
its neighbours.)

**No pruning on validation scores.** Successive halving would compare
trials at validations 4 and 12 (`configs/search/unet.yaml`'s rungs), before
any of these networks is stable. At validation 4 the rule orders the seeds
2, 4, 0, 1, 3: keeping the top third drops 1 and 3, the two that end best.
At validation 12 those two lead, but seed 4, the one that fails, comes
before two that pass (1, 3, 4, 2, 0). One recipe's seeds can't show whether
a rung tells recipes apart, but the ten flow-matching runs of October 2026
(judged by the rule of then) hint at it: validation 4 put the one-step
sampler last, the one that never becomes stable, and noise 0.03, of the
three re-scored since the only one with at least 80% of its pooled rollouts
usable, 7th of 10. It finds what is broken, not what is good, and it favors
whatever learns fast: a high learning rate, or a short schedule if its
length is searched.

The loss is small either way. Simulated at equal GPU time (54 trials of
which 18 finish, against 24 that all do), pruning makes the winner's true
CRPS 0.001 worse if the rung says nothing about a recipe's final score and
0.001 better if it correlates with it at 0.6, a fifth of the [tie
margin](#recipes-not-checkpoints). So the search doesn't take on a bias for
it. A diverging run still ends at once (`DivergenceError`). ASHA stays in
the code for an exploratory search, one that sets `search.pruning`, and
such a search picks no finalists: `tune.py` says so when it starts and
tags none.

**A trial's result is its final scoring.** Its kept epoch is the best of
many validations, and looks it: scored again with other seeds, the five
networks come out between 0.003 better and 0.011 worse (sd 0.006, twice the
0.003 by which the passing seeds themselves differ). The bonus also grows
with the epochs at the threshold, so it rewards stabilizing early. And what
a finalist's seeds have to pass, the gate and the challenger condition,
only the final scoring measures in full ([The limits in the
ranking](#the-limits-in-the-ranking)). It took a third of a trial, and takes
1.5 to 3.5 minutes since trials are scored in batches
([Ensembles](#ensembles)). Scoring only the best 8 of 33 trials in the same
time does as well in the simulation below, but then the sampler learns from
the training scores, and somebody has to run the second step.

**Three, then three more.** A trial that passes is one draw of its recipe,
and its recipe then has to pass with three of five seeds. Of the
flow-matching recipes trained more than once, noise 0.03 passed with 5 of 6
seeds (seed 42 and 0-4) and no noise with 0 of 2. How often at least one
finalist of 24 trials is promotable, simulated for recipes whose seeds pass
a third, half and two thirds of the time on average, and the GPU time of
search and seeds together:

| finalists | a third pass | half | two thirds | hours |
|---|---|---|---|---|
| 1 | 50% | 65% | 80% | ~9 |
| 3 | 87% | 96% | 99% | ~12 |
| 6 | 98% | 100% | 100% | ~17 |
| **3, then 3 more if none is promotable** | **98%** | **100%** | **100%** | 12-13 |

The second three cost their time only when the first three fail, and give
the chance of six for the price of three. The number is fixed before the
search, and so is its end: a third round would be drawing until something
passes. (The simulation: 40,000 searches; recipes' true CRPS spread by
0.005 (sd) and their seeds by 0.003; the share of a recipe's seeds that
pass drawn from a beta distribution with parameters (1, 2), (2, 2) or (4,
2), independently of its CRPS (but see *Skill against reliability* below);
configurations drawn at random, where the real sampler learns; 17.5 min a
trial and 20 min a seed.)

**One seed per trial, its own.** Two seeds for each of 12 configurations,
in the same time, leave half as many candidates: the recipe found is 0.003
of CRPS worse, and where a third of the seeds pass one is found in 74% of
the searches, not 98%. The trial's own run isn't counted among its recipe's
seeds 0-4: it was picked for coming out well. Its seed is drawn from its id
(`training/tuning.py`'s `trial_seed`; until 2026-12-23 every trial had the
config's, 42). With one seed for all of them, neighbouring configurations
share its luck: the sampler looks for what passes with that seed, not for
what passes often, and the finalists may all fail together.

**200 trials, not 24** (2026-12-23), since the machine is free for 33
hours and more. In the simulation above a search of 200 trials serves a
recipe that is truly 0.004-0.005 of CRPS better than one of 24 does (one
of 90, 0.003). The finalists stay three, then three more: they hold a
promotable recipe in 98, 100 and 100% of the searches of 200 trials too.
Only if skill and reliability pull apart (see *Skill against reliability*
below) do the best of more trials come from less reliable recipes: at a
correlation of 0.5 it is 88, 96 and 100%, at 0.8 68, 84 and 97%. Noise
0.03, a finalist whatever the search finds, is there for that case.

**The most skilful configurations sit at a limit** (2026-12-23). One of
the best configurations found in sizing the search (rank 1500, 8 epochs;
[The flow-matching search](models.md#the-flow-matching-search)) was run as a
real trial with six seeds. It passes with seed 42, but with only 2 of the
seeds 0-4: their later-window energy errors are 0.150, 0.131, 0.099, 0.075
and 0.123 against the limit of 0.118, at a mean CRPS of 0.319-0.326. So
passing there is partly luck, and the simulation above, which draws its
configurations at random, doesn't show what that does to a search. A second
one does: a toy landscape through the runs that sized the search, its
effects uncertain by about 30% and the seeds' energy errors scattering by
12-35%, searched by Optuna's own sampler, 200 trials, 40 searches per row
and scatter. Served is the best promotable recipe, or noise 0.03 (0.338)
where none beats it:

| the search | a promotable recipe among 3 + 3 | true CRPS of the recipe served |
|---|---|---|
| seed 42 for every trial, the sampler alone | 93-94% | 0.331-0.332 |
| a seed of its own for each trial | 94-98% | 0.331 |
| seed 42, starting from the four best quick runs | 94-97% | 0.326-0.328 |
| **its own seed, starting from the four best quick runs** | **97-100%** | **0.326-0.327** |
| the same, a third group of three finalists | 99-100% | 0.326-0.327 |
| the same, the trials held to limits 10% tighter | 99-100% | 0.330-0.331 |
| the same, two seeds per trial that both have to pass | 100% | 0.328-0.330 |

Left alone the sampler settles where it first finds trials that pass, short
schedules at rank 750: in 28 of 40 searches at least two of the best three
trials are there, with a true CRPS of 0.345. Started from four
configurations that are better (`search.start_points`), it does so in 3 of
40. Tighter limits and more seeds per trial make the finalists more reliable
than they have to be, at the price of skill, and a third group adds next to
nothing. The seeds of their own matter less than the starting points, but
cost nothing. The runs behind the landscape were scored on fewer rollouts,
and real trials' energy errors come out about 20% lower; lowered by as
much, the search as it was finds a promotable recipe in 95% of the cases
(0.331), the one chosen in all of them (0.325).

No tie rule enters the pick. Trials within the CRPS margin are as
undecided as finalists, but nothing is replaced on the strength of it: the
seeds decide.

**Skill against reliability.** The simulation draws the share of a
recipe's seeds that pass independently of its skill. Within one recipe the
two pull apart. Of noise 0.03's six seeds the two most skilful, 42 and 4
(both 0.329), run hottest: their members spread the most (spread-skill
ratio over the 31 starts' 237 leads 1.01 and 1.02, against 0.95-0.98 for
seeds 0, 1 and 3; [Ensembles](#ensembles)) and their usable rollouts peak
the highest (median peak ratio 1.26 and 1.25, against 1.06-1.11). Seed 4
blows up, and seed 42 has the lowest strict fraction of the seeds that
pass (53 of 62). Across the eight flow-matching checkpoints the mean CRPS
falls as the spread rises (rank correlation -0.76) and the spread rises
with the peaks (+0.87): a network that runs hotter spreads its members
more, which the CRPS rewards while the ensemble is slightly overconfident,
and runs nearer the stability limit. Between recipes nothing shows it
yet: no noise, the only other recipe trained twice, passes with neither
seed but isn't more skilful (0.332 and 0.347, against 0.329-0.343).
If recipes differ in how hot they run (the input noise, the learning rate,
the schedule's length), the passing trials with the lowest CRPS come from
the recipes whose seeds pass least often. The search still finds one: with
a correlation of 0.5 between a recipe's CRPS and the share of its seeds
that pass (a Gaussian copula; otherwise the simulation above), three, then
three more, hold a promotable recipe in 97, 99 and 100% of the searches,
and at 0.8 in 95, 98 and 100%.

The pick stays by the CRPS. A trial says little about its recipe's share:
every passing seed of noise 0.03 has 97-100% of its pooled rollouts
usable, and the strict fraction varies within the recipe by more than the
tie-break's gap (seeds 42 and 2 lie 0.15 and 0.10 below seeds 1 and 3), so
the tie-break, applied to trials, would set back two of its five passing
seeds.

What the search's report measures of it is fixed now: the rank
correlation between the scored trials' mean CRPS and their pooled usable
fraction; among the trials that pass, between the mean CRPS and the
spread-skill ratio and between the mean CRPS and the strict fraction; and,
for each finalist by its rank, how many of its seeds pass. It changes
nothing in this search, whose pick, second three and end are fixed; a
later search reruns the simulation with what it shows before fixing its
number of finalists.

Measured on the 200 trials (2026-12-24; rank correlations, with 5-95%
bootstrap intervals over the trials, which aren't independent draws):

| mean CRPS against | trials | correlation |
|---|---|---|
| the usable fraction | all 200 | -0.41 (-0.50 to -0.31) |
| the spread-skill ratio | the 121 that pass | +0.21 (+0.04 to +0.35) |
| the strict fraction | the 121 that pass | -0.26 (-0.40 to -0.11) |

Over the whole search skill and reliability don't pull apart: the trials with
the lower CRPS have more usable rollouts, by the strict limit too. The first
part of the worry does show among the skilful ones, a split made after seeing
the results: of the 76 that pass with a CRPS under 0.33, the lower ones spread
their members more (-0.46, -0.62 to -0.27), as the eight checkpoints did. But
their strict fraction isn't lower for it (-0.10, -0.29 to +0.09).

By the finalists' rank in the search, 5, 3 and 2 of their seeds 0-4 pass
(2026-12-25): the trial with the lowest CRPS came from the most reliable
recipe of the three. The five seeds that fail aren't broken: at least 61 of
the 62 rollouts of each of the 15 networks are usable. They miss a
later-window limit, four the energy's (0.119-0.146 against 0.118) and one
the enstrophy's (0.242 against 0.234).

**The recipe measured before the search is a finalist** (since
2026-12-23). Noise 0.03, with 4 of its 5 seeds passing, is promotable
before the search has run a trial. Were it left out, whatever the search
found would only have to beat Hankel DMD: simulated as above, the recipe
served would truly be worse than noise 0.03 in up to 14% of the searches
if the search's recipes are as good as it on average, and in up to 45% if
they are 0.004 worse; with noise 0.03 as a finalist, in at most 4 and 9%.
Switching to it first would rule that out too, but at the price of a
recipe about 0.001 worse on average, since the incumbent keeps its place
against any lead within the margin, and of new limits for early stopping
before the search. So the search comes first, and one decision after it
chooses among its finalists, noise 0.03 and Hankel DMD, the incumbent.
Noise 0.03 meets the challenger condition's later-window limits by
construction, since they were frozen from its seeds; its other checks
don't come from it.

### Recipes, not checkpoints

A checkpoint is one training run, and a run is one draw of its recipe. Seeds
42 and 43 of one recipe (flow matching run 1 and seed 43) score a mean CRPS
of 0.332 and 0.347, ~6 times the paired start bootstrap's sd apart, and 31
and 40 of 62 rollouts usable. To see how far one recipe's draws spread, flow
matching noise 0.03 was trained with seeds 0-4 (deterministic ops, each
early-stopped on validation under the current rule and scored in full):

| seed | kept epoch | window fraction in training | usable (of 62) | mean CRPS [90%] | gate |
|---|---|---|---|---|---|
| 0 | 28 | 1.0 | 61 | 0.343 [0.340, 0.346] | passes |
| 1 | 24 | 0.975 | 62 | 0.337 [0.328, 0.345] | passes |
| 2 | 17 | 0.8 | 61 | 0.339 [0.333, 0.346] | passes |
| 3 | 25 | 1.0 | 62 | 0.337 [0.329, 0.346] | passes |
| 4 | 21 | 0.625 | 12 | 0.329 [0.320, 0.338] | fails (50 rollouts blow up, peak ratio median 30) |

The most skilful seed is the one that blows up: judged by one checkpoint,
the recipe would have been unusable (seed 4) or usable with a mean CRPS
anywhere from 0.337 to 0.343, depending on the seed. Training saw it
coming: no window of seed 4's reached the threshold (its validations' own
rollouts swing between 0 and 8 of 8 stable from one epoch to the next).
Among the passing seeds the skill differs by about the start noise
(paired, seeds 1 and 3 come first in 49% and 51% of the resamples, seed 0
is behind seed 1 in 93%); with seed 4, the seeds' mean CRPS spreads by
0.005 (sd), and seed 4 is ahead of the others in 95-100%. Seeds of one
recipe differ as much as the recipes a search compares, so the finalists
are recipes, judged by their seeds (the ones the test evaluation scores).

**The seed rule** (since 2026-12-23): at least 3 of a recipe's 5 seeds
pass. What is served isn't another draw of the recipe but one of its seeds'
own networks, which the switch reproduces bit for bit (below), and that
network's own rollouts judge it, 62 at the decision and again in the
`evaluate` stage, at least 80% of them usable. (The second 62 are others
only for a network that amplifies rounding, on another device; the one
promoted on 2026-12-25 gives the same rollouts again: [Rounding, batches
and devices](models.md#latent-flow-matching).) What they say of a network
holds beyond their starts: over the 94 rollouts of the final evaluation's dry
run on a training dataset, seeds 0-3 are 100, 100, 93 and 100% usable and seed
4 11%. How many of the recipe's other seeds pass says nothing about it. The
rule before asked for nearly all of them (5 of 5, or 4 of 5 and then 8 of 10
with seeds 5-9), because the switch's retrain was another draw then. Three are
most of a recipe's seeds, and enough for the median its skill is and the spread
its gate limits are frozen from. In the simulation
[above](#which-trials-become-finalists) (where a third, half and two thirds of
the seeds pass):

| rule | promotes a recipe whose seeds pass with p = 0.6 / 0.8 / 0.95 | the first three finalists hold a promotable one | a new draw of the winner fails the gate |
|---|---|---|---|
| 5 of 5, or 4 of 5 and 8 of 10 (before) | 17 / 63 / 97% | 48 / 65 / 85% | 24 / 22 / 18% |
| 4 of 5 | 34 / 74 / 98% | 64 / 79 / 93% | 29 / 26 / 21% |
| **3 of 5 (the rule)** | 68 / 94 / 100% | 87 / 96 / 99% | 36 / 31 / 24% |

The last column is the price, up to 41% if the skilful recipes are the
fragile ones (a correlation of 0.5). It is paid only by a later change to
training that makes the canonical model a new draw: the gate then stops a
draw that fails, the deployed model stays, and seeds 0-4 of the changed
recipe answer it under this rule ([A retrain has to pass the
gate](data.md#training-and-evaluation-stages)).

The change makes noise 0.03 promotable, and its seeds were known when it
was made, as they were when the rule before it was set (#125, [decision
log](#decision-log)). Its reason is what the switch deploys, the same for
every recipe, not that result.

**A recipe's skill: the median of its passing seeds.** The median over a
recipe's seeds is what its training typically gives, but a seed that fails
the gate is never served. Noise 0.03's failing seed 4 is its most skilful
(0.329): counted, it moves the median from 0.3377 to 0.3366, crediting the
recipe with skill only an unusable network has. How often a recipe's seeds
pass is the seed rule's to judge, so its skill is the median over the
seeds that pass.

**Ties within the noise.** Above the usable threshold, extra stability
counts for nothing, so the CRPS alone would decide, however small the
difference. The noise in it is large. The four passing seeds' mean CRPS
spreads by 0.0029 (sd), about what the start noise alone gives two
networks: the paired start bootstrap between two of them puts it at
0.002-0.004 per seed, and seeds 1 and 3, 0.00008 apart, come first in 49%
and 51% of the resamples. Seed 4, which blows up, widens the five seeds'
spread to 0.005. The median of n draws has a standard error of about 0.535
sd for five (0.55 for four, 0.67 for three), so two recipes' medians over
five seeds differ by noise of about 0.535 x 0.003 x sqrt(2) = 0.0023 (sd).
The margin, 0.005, is two of those (1.8 if only three seeds of each pass).
Within it the CRPS can't order recipes, and what does is how reliably and
how far from the edge their networks stay usable:

| seed | mean CRPS | usable of 62, limit 2 | limit 1.5 (strict) | limit 1.25 | usable rollouts > 20% off the energy level later |
|---|---|---|---|---|---|
| 0 | 0.3428 | 61 | 61 | 59 | 0 |
| 1 | 0.3366 | 62 | 62 | 62 | 0 |
| 2 | 0.3388 | 61 | 56 | 37 | 8 (up to 69%) |
| 3 | 0.3366 | 62 | 62 | 59 | 0 |

Seed 2, the one early stopping kept with its window exactly at the
threshold (0.8), looks like the others under the stability limit of 2 and
runs hot under 1.5: 8 of its usable rollouts sit 22-69% above the real
flow's energy level in a later window (peak ratios 1.36-1.91), where the
other passing seeds stay within 17%. The strict fraction's limit is the
stability limit's lower neighbour, a stricter "usable" that no real flow
comes near; under 1.25 and 1.75 too, seed 1 comes first and seed 2 last.

**A tie-break acts only beyond its own noise** (since 2026-12-16). A strict
fraction is a share of 62 rollouts (31 for a deterministic model), so it
has noise of its own: 61 against 62 is one rollout, and would otherwise
overturn a CRPS lead of up to 0.005. Seed 2's six strict failures come from
six different starts, so the rollouts count as independent draws. Against a
seed with all 62, Fisher's exact test puts 56 of 62 at p = 0.03, 58 at 0.12
and 59 at 0.24, and two binomial standard errors of the difference between
two shares of 62 are 0.078 at a usable rate of 0.95 (0.061 at 0.97). A
strict fraction therefore breaks the tie only when it leads by 0.08 or
more: 5 of 62 rollouts, 3 of 31. Below that the incumbent stays, so that a
switch never rests on a lead within the noise, and failing that the CRPS
decides, small as its lead is, since nothing else separates them. Seed 2's
lag, 0.097, clears the gap; a lag of one to four rollouts doesn't. The
share of a recipe's seeds that pass doesn't break ties at all: 5 of 5
against 3 of 5 gives Fisher p = 0.44, and it doesn't describe the network
served. The later-window energy and enstrophy errors could break ties too,
but they reach beyond every record ([Energy and enstrophy against the real
flow](#energy-and-enstrophy-against-the-real-flow)) and runs scored before
2026-12-09 don't log them. The margin is one of the rule's numbers, and the
sensitivity check moves it to one and three standard errors: a decision
that changes with it is one where the CRPS and a tie-break lead beyond its
noise disagree. The gap and the strict limit aren't moved: between recipes
they act only inside the margin, which is, and otherwise they only choose
which of the winner's seeds serves.

**The served seed** (since 2026-12-23): of the passing seeds whose strict
fraction is less than 0.08 below the highest of theirs, the one with the
lowest CRPS. How far from the edge a network's long rollouts stay comes
first, whatever the lead in CRPS. Until then a seed more than 0.005 behind
the best CRPS was out before its strict fraction counted, so a larger lead
would have served a network that runs hot. But that margin is sized to
medians over five seeds, not to two networks, and within a recipe the CRPS
rewards running hot (*Skill against reliability*,
[above](#which-trials-become-finalists)). Seed 42, were it one of the
finalists' seeds, would lead seed 1 by 0.008, 1.3-1.6 standard deviations
of the start noise between them, with 53 of 62 rollouts usable under the
strict limit against 62 (Fisher p = 0.003). Noise 0.03 serves seed 1 under
any gap: it is both the most skilful of the passing seeds and one of the
two whose rollouts all meet the strict limit. The test evaluation lists
every seed beside it.

**The served seed is the one deployed** (2026-12-22, review 2's C2). The
decision, the served seed's choice and the test evaluation's first
question are about one network, so the switch deploys that network, not
another draw of its recipe: the canonical model's `train` stage retrains
it and must reproduce its checkpoint bit for bit ([The served seed in the
pipeline](data.md#the-served-seed-in-the-pipeline)). That is possible
only for a run trained with deterministic kernels in one go, so a
challenger's seeds are refused otherwise (`finalists.check_reproducible`,
in `check_sensitivity.py`): a seed trained without them is trained again,
before any decision rests on it. Measured, a retrain reproduces such a
seed: noise 0.03's seed 1 came out with identical weights after 13 days of
commits and a GPU driver update. A retrain that doesn't reproduce has a
fallback fixed in advance, the served checkpoint itself, never the new
draw.

### The challenger condition

The condition has three parts, all frozen before the search: the energy
and enstrophy of a challenger's rollouts in their later windows, its skill
over the context, and its bulk flow over all its windows. Since the switch
of 2026-12-25 its limits are the gate's; what follows is how they were set,
with Hankel DMD as the incumbent.

The gate's relative limits are the incumbent's scores plus margins, and
Hankel DMD's are no bar for flow matching: noise 0.03's passing seeds'
medians are 0.039-0.049 against an energy limit of 0.258, 0.109-0.147
against 0.715 for the enstrophy, and 0.78-0.81 and 0.73-0.76 against
2.741 and 2.197 for the spectra, and no usable rollout of theirs exceeds
a limit even alone. Nothing judged a rollout's energy and enstrophy
after its first 837 steps. A recipe that heats as it goes, as flow
matching run 1 does (its windows' median energy 1.02, 1.13, 1.27 and 1.36
of the level), but with 80% of its rollouts under the stability limit,
would pass the gate, be served for 3000-step forecasts running ~30% hot,
and once canonical set the limits from its own scores. The relative
guardrail had been left for the switch to a flow-matching incumbent, its
numbers then, which would have chosen them after seeing the winner. So
the condition was frozen before the search (2026-12-16), from a recipe
measured before it:

| | energy, later error | enstrophy, later error |
|---|---|---|
| noise 0.03 seeds 0-3, each one's pooled median | 0.0880, 0.0746, 0.0912, 0.0878 | 0.2146, 0.2036, 0.1881, 0.2039 |
| their median (sd) | 0.0879 (0.0074) | 0.2038 (0.0109) |
| one seed's median, start bootstrap sd | 0.003-0.007 | 0.004-0.011 |
| **the limit**, their median + 0.03 | **0.118** | **0.234** |
| noise 0.03 seed 4 (12 of 62 rollouts usable) | 9.19 | 12.23 |
| Hankel DMD, the incumbent (exempt) | 0.298 | 0.776 |

- **The anchor.** Noise 0.03's level is flow matching's typical one, not
  a lucky draw: seed 43 and the October noise-0.03 network score 0.09-0.10
  and 0.18 ([Energy and enstrophy against the real
  flow](#energy-and-enstrophy-against-the-real-flow)); only run 1, which
  heats, is far off (0.46 and 0.55). The real flow can't anchor it, its
  windows staying within 0.7% and 2.3% of the level, which no model comes
  near; nor can the incumbent, whose 0.298 would admit a recipe 30% too
  energetic.
- **The margin.** 0.03 is the gate's margin on the energy and enstrophy
  errors, and 4 and 2.7 times the sd of the reference seeds' medians,
  about half of it the rollouts' own noise (the start bootstrap within one
  network): another seed of the reference recipe fails it about once in 300
  at most. The limits aren't a sensitivity knob, as the gate's aren't: each
  seed is checked, so a recipe near a limit fails in some of its seeds,
  and the seed rule weighs that.
- **The statistic.** The median over a seed's pooled rollouts, a blown-up
  one counting with its error, as the gate's relative scores are pooled
  (`val.rollout_<quantity>_later_clim_error`, logged since 2026-12-09; a
  run scored before is refused as a challenger until re-scored). Taken
  over the usable rollouts only, seeds 0-3's would move by 0.003 at most.
  A few rollouts running hot pass it, as seed 2's eight do; the strict
  fraction tells such seeds apart within a tie ([Recipes, not
  checkpoints](#recipes-not-checkpoints)).
- **The level it assumes.** The later windows reach past every record,
  where the level may have moved by about +1.5% (energy) and +8%
  (enstrophy) ([Energy and enstrophy against the real
  flow](#energy-and-enstrophy-against-the-real-flow)). For the energy that
  is half the margin. For the enstrophy it is more, and the reference runs
  cold: in 47-54 of the 61-62 usable rollouts of seeds 0, 1 and 3 the
  farthest later window lies below the level (their peak ratio can't reach
  the level plus that error). A challenger that damps more is compared on
  the same side, where a moved level cancels; one that runs hot isn't, and
  if the enstrophy keeps rising as the records' pooled trend does, the
  condition is stricter on it than the true level would be, by up to that
  shift. The energy limit carries no such doubt.
- **The first window.** The gate's own four scores, over the first 837
  steps, keep Hankel DMD's limits. Limits anchored on the reference seeds
  the same way (their median plus the margin or twice their sd, the
  larger: 0.075, 0.157, 0.839 and 0.797) would pass seeds 0-3 as well, but
  the first-window enstrophy error carries a start noise of 0.013-0.017
  within one network, so about 2% of a reference-quality recipe's seeds
  would fail by chance; and an energy or enstrophy offset present from
  the start adds to the later errors anyway.
- **Closed-form challengers.** Every linear model decays toward the mean
  flow (latent_linear like Hankel DMD: 0.30 and 0.78), so none could have
  replaced Hankel DMD, which stayed as the incumbent only: a new served
  model has to keep the real flow's level over its whole forecast.

On the runs logged by then the condition failed nothing the gate passed: of
the reference runs only seed 4 and run 1 fail it, and both fail the usable
threshold. It was there to guard the search, and did: 65 of its 200 trials
had enough usable rollouts and missed one of its limits ([Results of the
search](models.md#results-of-the-search-2026-12-24)).

**Skill over the context** (2026-12-16). While the canonical model is
closed-form the gate has no skill limit, and the only skill a challenger
has to beat is the incumbent's, in the ranking: a mean CRPS more than the
margin below Hankel DMD's 0.4665. That bar is low. Hankel DMD's damped
point forecast is worse than the context climatology over the 237 leads
(-0.104; [Against the context](#against-the-context)), so a forecaster
with no dynamics at all would clear it: one that replays its own 80
context frames as its members scores the context climatology's CRPS,
0.422, in expectation, and its rollouts, real frames of the realization,
are stable, in the band, at the real level and within every physics
limit. Without this part it would replace Hankel DMD. So a challenger's
seed also needs a multi-start skill score against the context
climatology (`multistart_context_crpss_mean`: 1 minus its mean CRPS over
the context climatology's at the same starts and leads) of at least 0.02
(`challenger.min_scores`). Measured from the validation dataset's
distances between frames, each replay drawing 8 of a start's 80 context
frames per lead:

| | skill score against the context climatology |
|---|---|
| replaying the context, members drawing their frames anew at every lead (400 replays) | 0 (sd 0.0012, 99th percentile 0.003) |
| replaying the context, members keeping their frames over all leads (400 replays) | 0 (sd 0.0068, 99th percentile 0.014) |
| the last 1, 8 and 32 context frames as the ensemble | -0.97, -0.36, -0.025 |
| **the limit**, three sd of the noisier replay | **0.02** |
| noise 0.03 seeds 0-4 | 0.188, 0.203, 0.198, 0.203, 0.221 |
| latent_linear | -0.065 |
| Hankel DMD, the incumbent (exempt) | -0.104 |

- **The reference.** The context climatology is the strongest forecast
  without dynamics measured here: ensembles of the latest context frames,
  persistence, are all worse over the 237 leads, the latest frames helping
  at the first few leads only. On validation it beats the probabilistic
  climatology at every start and every lead, so a challenger that passes
  beats that too.
- **The limit.** A forecast that adds nothing to its context scores 0
  only in expectation: at a limit of 0 a replay would pass half the time.
  Three standard deviations of the noisier replay, whose members keep
  their frames over all the leads, leave it about one chance in 700.
  Flow matching lies ~0.17 above the limit, 25 times the sd of noise
  0.03's passing seeds' scores, so no seed of that quality fails it by
  chance. Like the later-window limits it isn't a sensitivity knob: no
  candidate measured lies near it.
- **The statistic.** The score the final scoring logs
  (`val.multistart_context_crpss_mean`, since 2026-12-03; a run scored
  before is refused as a challenger until re-scored, as it is for the
  later windows). It is the ranked skill against a fixed reference, so on
  validation the limit is a mean CRPS of 0.414; as a skill score it reads
  the same on any dataset.
- **Deterministic challengers.** Once a point forecast has lost the
  phase, its CRPS is its absolute error, about 1.4 times the ensemble's
  for a forecast damped to the mean and twice for a realistic field out of
  phase (persistence: -0.97), so a deterministic challenger needs much
  skill early to average above the limit; latent_linear, 0.017 ahead of
  Hankel DMD on the CRPS, scores -0.065. That is the ranking's own
  judgement made absolute: the rule ranks a probabilistic score.
- **The incumbent.** Hankel DMD was exempt and stayed canonical, the
  baseline a learned model had to replace. The incumbent is in every
  decision (`check_sensitivity.py` requires `--incumbent`), since its CRPS
  is the skill a challenger has to beat.

This part binds only while the canonical model is closed-form: an
iterative incumbent's skill limit (0.3623 since the switch, a skill score
of 0.14 against the context climatology) and its CRPS in the ranking lie
far beyond it.

**The bulk flow in the later windows** (2026-12-21). The band judges a
rollout's bulk flow over its first 837 steps only, and after them the
energy barely sees it: the mean flow carries about half the energy (0.5
of 0.92), so a u_x drift moves the energy by about as much as it moves
the bulk flow, and the later-window energy limit notices one of roughly
10% of it (~30 units) in a typical rollout; a u_y drift it doesn't see at
all (40 units move the energy by 2.6%). A drift that starts inside the
band, or a mean mode that grows slowly after the first window, would pass
every other check up to that size. So a challenger's seed also needs the
median over its pooled rollouts of each channel's largest offset from the
training records' level over the 4 windows covering a rollout
(`rollout_u_x_largest_clim_offset`, `rollout_u_y_largest_clim_offset`, in
the band's units, the first window's included) to be at most 5 units (for
u_x, 1.8% of the bulk flow):

| | u_x | u_y |
|---|---|---|
| the validation record, its decline continued at its own rate (1.15 units per 1000 frames), from the 31 starts | 2.2-2.9 (median 2.5) | 0.10-0.15 |
| the same at the steepest rate a record's fit gives (re16k_t400_4: 1.50 by least squares over its frames, 1.87 by the difference of its halves) | 2.8-3.7 and 3.4-4.6 (medians 3.2 and 4.0) | |
| **the limit** | **5** | **5** |
| noise 0.03 seeds 0-3, each one's pooled median | 0.60, 0.32, 0.45, 0.42 | 0.065-0.080 |
| noise 0.03 seed 4 (12 of 62 rollouts usable) | 1.96 | 0.52 |
| the October noise-0.03 network, seed 43, run 1 | 0.82, 1.01, 0.68 | 0.065, 0.065, 0.34 |
| Hankel DMD, the incumbent (exempt); latent_linear | 0.054; 0.045 | 0.044; 0.042 |
| U-Net baseline | 54 | 5.5 |

- **The anchor.** The records, not a model. The bulk flow declines
  through all of them, and whether it goes on past 1248 frames can't be
  checked, so the limit lies above any continuation of the decline from
  any start, the steepest fit's included, and fails only a drift beyond
  what the records explain. Anchored on noise 0.03's seeds, as the later
  energy is (their median plus a margin, about 0.6), it would reject a
  forecast that went on declining at the validation record's own rate.
  u_y moves in no record (at most 0.2 units per 1000 frames by either
  fit), so there the limit is loose: one number for both channels, as the
  band has.
- **The statistic.** The median over a seed's pooled rollouts, a blown-up
  one counting as the worst, as for the later energy and enstrophy
  (logged since 2026-11-27, `val.rollout_<channel>_largest_clim_offset`;
  every reference run has it). A limit on each rollout, making one that
  drifts unusable, would change the usable fraction, the rule's first
  key, under its name, for a check that flips none of the logged
  rollouts: of the 35 runs that logged them, no usable rollout's largest
  offset exceeds 1.59 units.
- **What it binds on.** Nothing measured: flow matching's networks lie
  2.5-15 times below it, and the only model beyond it, the U-Net baseline,
  has no usable rollout. Like the condition's other limits it isn't a
  sensitivity knob, and it moves into the gate at a switch.

### The gate's limits at a switch

When a challenger becomes canonical, the gate's limits are re-frozen from
its recipe (2026-12-17, before any iterative model was canonical; until
then the rule took the served seed's physics scores plus the margins, and
the median CRPS over all the finalist seeds plus twice their sd).
`check_sensitivity.py` prints them for a winning challenger, as the config
takes them.

**The present limits** (2026-12-25) come from the flow-matching search's
winner, whose seeds 0-4 all pass. In bold is what each limit adds to the
median, the margin or three standard deviations:

| | seeds 0, 1, 2, 3, 4 | median | margin | 3 sd | limit | before |
|---|---|---|---|---|---|---|
| energy error | 0.045, 0.045, 0.032, 0.038, 0.041 | 0.0405 | **0.03** | 0.016 | 0.0705 | 0.258 |
| enstrophy error | 0.150, 0.055, 0.141, 0.174, 0.061 | 0.1409 | 0.03 | **0.164** | 0.3045 | 0.715 |
| spectrum x distance | 0.842, 0.757, 0.843, 0.841, 0.758 | 0.8405 | 0.05 | **0.138** | 0.979 | 2.741 |
| spectrum y distance | 0.799, 0.704, 0.799, 0.802, 0.705 | 0.7986 | 0.05 | **0.157** | 0.9553 | 2.197 |
| mean CRPS | 0.318, 0.342, 0.319, 0.321, 0.346 | 0.3211 | 0.005 | **0.041** | 0.3623 | none |

The challenger condition's five came with them unchanged: 0.118 and 0.234 on
the later windows' energy and enstrophy errors, 5 units on each channel's
bulk-flow offset, at least 0.02 of skill over the context. No limit got
looser, but they are wide: seeds 1 and 4 kept an earlier epoch than the
others ([The switch](models.md#the-switch-2026-12-25)), which spreads four
of the five scores, and 119 of the search's 121 trials that passed before
pass these too. They stop a broken network or a much worse one. One a little
less skilful loses in the ranking, against the incumbent's own CRPS.

The limits judge two things afterwards: the canonical model whenever the
pipeline retrains it, and the next decision, where they hold for every
challenger's seed and for the incumbent's own seeds again. A retrain
reproduces the served seed until a change to training makes it a new draw
of its recipe ([The served seed in the
pipeline](data.md#the-served-seed-in-the-pipeline)). So the noise is the
spread between seeds of one recipe, not only the spread between
realizations of the flow that the margins are sized to. For noise 0.03's
passing seeds:

| | seeds 0, 1, 2, 3 | median (sd) | margin, in sd | limit |
|---|---|---|---|---|
| energy error | 0.039, 0.044, 0.049, 0.045 | 0.0445 (0.0038) | 0.03, 7.9 | 0.0746 |
| enstrophy error | 0.123, 0.147, 0.109, 0.128 | 0.1254 (0.0157) | 0.03, 1.9 | **0.1727** |
| spectrum x distance | 0.781, 0.793, 0.811, 0.786 | 0.7893 (0.0134) | 0.05, 3.7 | 0.8393 |
| spectrum y distance | 0.734, 0.751, 0.763, 0.742 | 0.7465 (0.0120) | 0.05, 4.2 | 0.7965 |
| mean CRPS | 0.343, 0.337, 0.339, 0.337 | 0.3377 (0.0029) | 0.005, 1.7 | **0.3466** |

The limits are what a switch to noise 0.03 would have frozen. In bold, the
ones the seeds' spread sets. The enstrophy's is wide partly because one
network's median over 62 rollouts already has a noise of about 0.010.

- **The seeds' median, not the served seed.** With the served seed's
  score plus the margin, the limit depends on which seed is served: 0.139
  on the enstrophy had it been seed 2, which fails seed 1 of the same
  recipe. On the CRPS the served seed is near the best of its recipe by
  construction, below a typical seed.
- **The seeds that pass.** A failing seed is never served and can be
  arbitrarily far off: with seed 4, whose rollouts blow up, the sd of the
  later-window energy error is 4.07 instead of 0.007. A promotable recipe
  has three to five that pass.
- **Three standard deviations, not two.** The served seed needs the room
  where its next scoring draws other rollouts than the one the limits came
  from, as a network that amplifies rounding does on another device. Noise
  0.03's seed 1 is one: its enstrophy error, 0.147, becomes a new draw with
  a noise of 0.009, above a limit at two sd (0.157) in up to 14% of draws
  and at three in 0.3%. (The network canonical since 2026-12-25 isn't: its
  `evaluate` stage gives the decision's scores again.) The incumbent's seeds
  are judged against the limits again in the next decision, and at three every
  one of them passes: no value of three, four or five can lie more than 1.73,
  2.00 or 2.31 sd above their median.
- **The larger of it and the margin.** Five seeds estimate an sd to about a
  third, three to a half, and seeds that happen to agree would set a limit
  no new draw meets. On the CRPS the floor is the margin finalists tie
  within.
- **The challenger condition as it is.** The later-window limits, the bulk
  flow's and the skill over the context become limits of the gate
  unchanged, as the usable fraction is: absolute, so that the winner
  doesn't set its own bar on them. The seeds that pass have just met them,
  and they no longer need to spare an incumbent that can't. The skill over
  the context is then implied by the skill limit and kept for simplicity.

What each way of setting the limits does, simulated with normal scores of
the sds above (100,000 recipes, the limits from 5 passing seeds unless
noted, the later-window limits fixed, and every seed usable, so that each
failure counted is a false one):

| | served seed + margin, CRPS median + 2 sd | median + the larger of margin and 2 sd | **and 3 sd (the rule)** |
|---|---|---|---|
| a new draw of the recipe fails the gate | 17% | 8% | **4%** |
| the same, from 3 passing seeds | 20% | 9% | **6%** |
| one of the incumbent's own seeds fails | 30% | 7% | **0%** |
| an equally good recipe is promotable against it | 91% | 99% | **100%** |
| a recipe 0.03 worse on the enstrophy error is | 45% | 57% | **78%** |

The last row is the price, of the limits and of the seed rule (54% when
nearly every seed had to pass): the gate lets most recipes pass that are
somewhat worse on the enstrophy, though one still has to win the ranking on
skill. The sds rest on four seeds of one recipe; were they 1.5 times as
large, the rule's 4% would be 6%. The numbers aren't sensitivity knobs,
since they set the gate after a decision, not the decision.

**No cap at the present limits** (2026-12-18). A recipe whose seeds spread
more gets looser limits than the ones it replaces: at twice noise 0.03's
spread, an enstrophy limit of about 0.21 instead of 0.173. Holding each
limit to at most its predecessor was considered and declined:

- At the first switch a cap can't bind. The limits it replaces are Hankel
  DMD's (enstrophy 0.715), and even at three times noise 0.03's spread no
  frozen limit came out above them. A cap tight enough to bind there, such
  as noise 0.03's own 0.173, could fail the winner's own seeds, which only
  had to pass 0.715: what the three standard deviations are there to
  prevent.
- Between two flow-matching models it keeps the lowest of noisy limits: a
  new draw as good as the last would fail the gate in 5.5, 7 and 8.5% of
  cases after one, two and three switches where it applied, against 3.4%
  without it (simulated as above).
- What it would guard against is drift over several switches. Without it
  the later-window limits still don't move (the spectrum distances have
  none), a challenger still has to win on the CRPS, and one switch is
  planned.

Instead the loosening is shown: `check_sensitivity.py` prints each frozen
limit beside the one it replaces (`sensitivity.limit_changes`) and names
those that got looser, and the promotion's pull request names them too. A
second switch between flow-matching models is the time to reconsider a
cap.

### Does the decision survive its numbers?

The rule's numbers were each set by a judgement on the data at hand. The
sensitivity check re-makes the decision with each moved a step either
side:

| number | base | neighbours | the step |
|---|---|---|---|
| usable threshold | 0.8 | 0.7, 0.9 | about two standard errors of the pooled share at 0.8 (0.05 for a generative finalist's 62 rollouts, 0.07 for a deterministic one's 31) |
| stability limit | 2 | 1.5, 3 | half and twice the allowed excess over the truth's largest 100-frame mean; no real flow comes near 1.5, blow-ups go far past 3 |
| band offset | 1 | 0.75, 1.25 | about the bulk-flow drift that fails seed 43's rollouts: 32 / 40 / 51 of its 62 usable |
| CRPS margin | 0.005 | 0.0025, 0.0075 | one and three standard errors of the difference between two recipes' medians over five seeds, where the base is two ([Recipes, not checkpoints](#recipes-not-checkpoints)) |

The skill itself has no threshold to move: it is the mean CRPS over every
lead every start reaches. The margin says which of its differences decide,
and moving it shows a decision where the CRPS and the tie-break disagree: a
recipe 0.08 or more ahead on the strict fraction and behind on the CRPS by
0.0025 to 0.0075 wins under some of the three margins and loses under the
others. The strict fraction's limit (1.5) and gap (0.08) aren't moved:
between recipes they act only inside the margin, and under limits of 1.25
and 1.75 and gaps of 0.05 and 0.11 too the reference seeds' served one
stays the same. The stability limit's neighbours rest on a measurement: no
real flow's 100-frame mean exceeds 1.03 times the validation truth's
largest, blow-ups go far past 3 (the U-Net's reach 30 times here), and flow
matching sits in between: half of run 1's rollouts peak above 1.99, running
hot for 3000 steps rather than blowing up.

Re-deciding takes no forecast, only logged scores: the final scoring's
per-start CRPS curves (`multistart/val.json`) give the mean CRPS, the same
under every variant; each pooled rollout's peak ratio, stable steps and
band scores (`rollouts/val.json`) re-judge it under another stability
limit or band, and its strict fraction; the pooled fraction meets another
threshold, in the ranking and in the gate; and the skills are compared
within another margin. Under another limit, whether a rollout stays
stable over all its steps is exact (its peak ratio is over the whole
rollout); how long a failing one stays stable is only bounded, and with it
the median stable steps, which ranks only checkpoints that fail the gate,
so the winner never rests on a bound.

The check is conditional on the checkpoints the base rule kept: early
stopping kept one epoch per run, so a variant can re-rank the finalists but
not re-choose their epochs. Before any variant, the base rule must
reproduce every checkpoint's logged pooled fraction and mean CRPS, or the
script stops: then its inputs aren't the decision's. The finalists'
rollouts must have been judged against the same stability reference:
each pooled rollout records its own, and the script refuses finalists whose
references differ, or a run scored before the reference became the truth's
largest 100-frame mean (2026-12-08), which records none: its checkpoint
needs re-scoring.

The same winner serving another of its seeds under a neighbour is
reported, not a flip. A decision that holds doesn't make the winner better
than its scores.

**What a flip calls for** (since 2026-12-23): a record. The base rule
decides, and the promotion's pull request names the neighbours under which
another finalist would have won. The recipes in a flip used to get seeds
5-9 and one re-run, after which the base rule decided anyway. Five seeds
each already put the truly better of two recipes first in 82% of cases at a
true CRPS gap of 0.002 and in 97% at 0.004 (ten: 91 and 100%), and a real
trade-off between skill and the long rollouts more seeds only measure
better: the margin was chosen for it. Cross-validation over the
realizations, at one training per fold and not built, stays outside the
decision.

Re-decided at the recipe level on the runs there are (`check_sensitivity.py
--finalist noise003=<five runs> --finalist hankel_dmd=<run> --incumbent
hankel_dmd`), noise 0.03 wins under the base rule and every neighbour, 0.13
ahead of Hankel DMD, far outside any margin, and serves seed 1 each time.
No seed's verdict changes: the four passing seeds stay at 0.90 or above,
seed 4 at 0.21 or below.

The decision after the search (2026-12-25), between its three finalists,
noise 0.03 and Hankel DMD, holds too: the first finalist wins and serves its
seed 0 under the base rule and all eight neighbours ([The
switch](models.md#the-switch-2026-12-25)).

## Reference checkpoints

The canonical model, the closed-form baselines and the kept checkpoints the
rule was measured on, scored on the validation dataset by the current rule
(mean CRPS and skill horizon with their 5-95% interval over the starts):

| checkpoint | usable pooled rollouts | mean CRPS | skill horizon |
|---|---|---|---|
| flow matching, the search's winner (canonical) | 62 of 62 | 0.318 (0.313-0.324) | 105 (81-113) |
| Hankel DMD (canonical until 2026-12-25) | 31 of 31 | 0.466 (0.461-0.472) | 9 (8-10) |
| latent_linear | 31 of 31 | 0.450 (0.445-0.456) | 11 (10-11) |
| DMD, rank 750 | 31 of 31 | 0.472 (0.467-0.478) | 9 (8-9) |
| mean field | 31 of 31 | 0.703 (0.693-0.711) | 0 |
| persistence | 13 of 31 | 0.833 (0.823-0.843) | 1 |
| U-Net baseline | 0 of 31 | 0.912 (0.906-0.919) | 17 (16-19) |
| flow matching run 1 | 31 of 62 | 0.332 (0.324-0.340) | 77 (64-95) |
| flow matching seed 43 | 40 of 62 | 0.347 (0.338-0.356) | 68 (44-74) |
| flow matching noise 0.03 (seed 42) | 60 of 62 | 0.329 (0.321-0.338) | 75 (63-98) |

Run 1 and seed 43 are one recipe (seeds 42 and 43); noise 0.03 differs from
run 1 only in its input noise, but the noise changes every training draw
after the first, so their gap mixes the recipe's effect with another
seed's. These October checkpoints kept their epochs under that month's rule
(2 rollouts per validation from one start, the skill horizon, no drift
band), so the seed-42 noise 0.03 run isn't a sixth seed of the table in
[Recipes, not checkpoints](#recipes-not-checkpoints): its gap to those
mixes the seed with the rule. Ranked by the mean CRPS, noise 0.03 comes
first against run 1 in 90% of the paired resamples (60% by the horizon and
its tie-break).

Run 1's scoring logged 32 of 62 usable (0.516, the 52% of the
measurements above from before 2026-12-08). It ran on 2026-12-01, before
the stability reference became the truth's largest 100-frame mean (#120);
against that reference one of its rollouts (from frame 100, seed 1001)
peaks at 2.06 times the enstrophy's instead of 1.96 and isn't stable. The
table re-judges it from its logged peak ratios; seed 43's and noise 0.03's
counts come out the same either way.

## What it costs

On an RTX 3060, warm, with deterministic ops:

| work | time |
|---|---|
| multi-start skill of a validation, flow matching (31 starts x 4 members in one call, `predict_device_batch`; 32 trajectories take 2.8 s in one call against 12.2 s one by one) | 8.8 s (run 1), ~4.5 min of a 30-epoch fit |
| multi-start skill of a validation, U-Net (at most 16 trajectories per call, `max_device_batch`; 31 ran out of memory) | 37.5 s |
| 8 rollouts of 3000 steps per validation, flow matching | 10.5 s (2 took 7.0 s), +3.5 s or ~22% of an epoch over 2 |
| final scoring's multi-start skill, each of 248 trajectories alone, as served | flow matching run 1 ~107 s on the GPU, 9.5 min on the CPU; Hankel DMD 20 s |
| final scoring's pooled rollouts and skill | Hankel DMD 182 s, flow matching noise 0.03 377 s, or 68 s in batches of 128, as a search's trials are scored |
| a flow-matching run with its final scoring (30 epochs, noise 0.03's seeds 0-4) | 19-21 min: 10-12 to fit, 6-7 to score on validation, 3 on the training dataset, which a search's trials skip |
| the same with the canonical model's network (5.4 times the weights, 4 epochs) | 37 min: 4 to fit, 24 on validation, 10 on the training dataset; its scoring on validation takes 2 min in batches of 128 |
| the canonical model's DVC stages `train`, `evaluate`, `serve_parity` | 5, 34 and 5 min |
| `reference_crps`, `context_reference_crps` DVC stages | ~5 min, ~2.5 min |
| the final evaluation's dry run on validation (25 checkpoints, [The test evaluation](#the-test-evaluation)) | 6 h 56 min: 7 min for the references, ~24 per seed of the search's finalists, 6.5 per seed of noise 0.03, 9 for the five closed-form models |
| the test evaluation, the same 25 checkpoints from 31 starts | 6 h 43 min |

What is left is mostly the forecast itself: Hankel DMD's is computed on the
host, the U-Net's forward pass takes 5.7 ms a step, and a latent-flow
member 1.2 ms a step alone (8 network evaluations), ~5.5 ms with the
canonical model's larger network.

## Relation to the literature

No published protocol fits this project whole. Benchmarks score forecasts;
none says how to early-stop, rank a search's trials or decide whether a
generative surrogate whose forecasts must stay usable for 3000 steps may
replace the served one, and half of the scheme is that. The one with MHD
data, The Well (Ohana et al. 2024), averages a pointwise error (VRMSE) over
rollout steps 6-30, the kind of score that saturates on a chaotic flow and
then favors a forecast smoothed toward the mean ([The CRPS, averaged over
the leads](#the-crps-averaged-over-the-leads)). The fields that do fit are
weather forecast verification and machine learning for chaotic systems, and
most of the pieces are their standard methods under the names this project
grew them with:

| here | standard name |
|---|---|
| CRPS with an unbiased pair term (the cycle of members; every pair for the climatology) | the fair CRPS (Gneiting & Raftery 2007; Ferro 2014), WeatherBench 2's estimator |
| spread vs error, with sqrt((M + 1) / M) | spread-skill ratio (Fortin et al. 2014) |
| skill from many starts, every 20 frames | rolling-origin evaluation (Tashman 2000); WeatherBench 2 scores a year of start times |
| mean CRPS over the 237 leads, ranked | an average over lead times, as The Well averages its VRMSE over steps 6-30, but of a proper score |
| skill horizon: the leads the CRPS stays at or below 0.32, reported | ECMWF's headline score, the lead time at which the CRPSS of 850 hPa temperature falls to 25%; valid prediction time (Vlachas et al. 2020: an error threshold of 0.5, over 100 initial conditions) |
| CRPS skill score against every 10th training frame | CRPSS against a probabilistic climatology (WeatherBench 2: the same date of 30 past years) |
| a challenger's CRPS skill score against its own context frames at least 0.02 | a skill score against a reference forecast without dynamics, climatology or persistence, positive only for a forecast better than it; here the stronger of the two measured, with a margin over what the reference reaches by chance |
| energy, enstrophy and spectrum distances | physical-consistency checks; WeatherBench 2 uses spectra to expose blurring |
| usable 3000-step rollouts, climatological drift band; a challenger's energy, enstrophy and bulk flow in the later windows | long-run stability, as climate emulators are judged (ACE, Watt-Meyer et al. 2023); ACE also scores the bias of the whole run's time-mean fields, which here only the bulk flow's band (the first 837 steps) and the challenger condition (the energy and enstrophy levels later, the bulk flow loosely) approach |
| bootstrap interval over the starts | circular block bootstrap (Künsch 1989; Politis & Romano 1992) |
| decide on validation, read test once, report every seed | selection bias in model evaluation (Cawley & Talbot 2010); variance in ML benchmarks (Bouthillier et al. 2021) |
| the gate against the incumbent, with margins | a champion/challenger comparison with non-inferiority margins |
| finalists within a CRPS margin tied, the tie broken by how reliably they stay usable | the one-standard-error rule (Breiman et al. 1984; Hastie et al. 2009), which takes the simplest model within one standard error of the best; here the margin is two standard errors of a difference and the tie-break robustness, not simplicity |
| cross-validation over the realizations, in reserve | grouped cross-validation (Roberts et al. 2017) |
| the decision re-made with each of the rule's numbers moved a step | a sensitivity (multiverse) analysis of the analyst's choices (Steegen et al. 2016) |

Where it departs from them, and why:

- **One order, not a table.** A benchmark reports its scores side by side;
  early stopping and a search need one order, so the rule is lexicographic
  (`selection_score`): the usable fraction against 0.8, the gate's and the
  challenger condition's limits, the stable steps, then skill. Constraints
  first and an objective after is common. Judging
  an epoch by the pooled rollouts of the 5 validations around it, and
  demoting one whose own rollouts fall short, is this project's own, the
  fix for the measured problem that a run's best epoch is the best of many
  draws ([An epoch is judged with its
  neighbours](#an-epoch-is-judged-with-its-neighbours)).
- **A mean over the leads, not a horizon, ranks.** A horizon is the
  headline score of weather and chaotic-system forecasting, and it is
  reported here, but on flow matching's flat curves it separates candidates
  3-5 times less clearly than the CRPS averaged over the leads, and it
  misses every lead after it. Averaged over the leads, the CRPS stays
  proper for an ensemble; for a deterministic model it is the mean absolute
  error, with the pull toward a smoothed forecast that The Well's averaged
  VRMSE has, which the guardrails bound. No threshold is left in the
  ranking.
- **An absolute threshold, not a skill score, for the horizon.** It counts
  the leads the CRPS stays at or below 0.32 training stds, as valid
  prediction time counts them under an error threshold; ECMWF's counts them
  on the skill score. On the validation dataset the two read alike (0.32 is
  a CRPSS of 0.33), and the threshold predates the reference, so the skill
  score is reported beside it. Published thresholds are no less arbitrary
  (ECMWF's 25%; valid prediction time at 0.4, 0.5 or 0.9; PDE-Refiner's
  correlation time at 0.8 or 0.9, Lippe et al. 2023); this one was set as
  half the mean field's CRPS from one start and is kept as a skill score
  of a third, and the guardrails' margins are the spread a different
  realization scores.
- **The CRPS, not a pointwise error.** Valid prediction time uses a
  normalized RMSE and The Well a VRMSE; once the phase is lost both favor a
  forecast smoothed toward the mean.
- **Stability before skill, over 3000 steps.** Short-horizon benchmarks
  can't see a blow-up after their last step, and climate emulators are
  judged on long runs, not on short-lead skill. A served forecast is rolled
  out for as long as it's asked for, so both are judged, the long run
  first.
- **A drift band from the training records, not the truth.** Long-run
  bias is usually judged against the truth's statistics; the validation
  truth covers 837 frames, through which its bulk flow declines, so a later
  start's rollout would be judged against frames it doesn't cover.
- **An unconditional climatology**: this flow has no seasonal cycle to
  align the members by.
- **One validation realization.** Vlachas et al. use 100 initial
  conditions and WeatherBench 2 a year of start times; the 31 starts here
  share one 917-frame trajectory's events. That is the largest gap, one of
  sample size rather than of metrics. Cross-validation over the
  realizations is the remedy, at one training per fold, kept outside the
  decision; the sensitivity check marks one the rule can't resolve.

One criticism from that literature applies here. The rule grew pull request
by pull request ([decision log](#decision-log)), each change a response to
what some model did on the same validation trajectory. Every change was
tested and none was made with the test dataset, which only the EDA had read,
before it was the test set ([What the EDA saw of the test
dataset](#what-the-eda-saw-of-the-test-dataset)), so the test scores are
unbiased by it, but it is the kind of researcher degree of freedom that
McGreivy & Hakim (2024) name, with weak baselines, as behind overoptimistic
results in machine learning for fluid PDEs: of the 76 papers they found
claiming to beat a standard numerical method, 60 compared against a weak
one. The baselines here are meant to be hard to beat. A challenger has to
beat the canonical model's CRPS and has to add something to its context:
its skill score against the context climatology, the strongest forecast
without dynamics measured here, has to clear what a forecast replaying
its context reaches by chance, which beats the probabilistic climatology
too ([The challenger condition](#the-challenger-condition)). Hankel DMD
itself, a damped point forecast, beats the probabilistic climatology only
narrowly (+0.027) and the context climatology not at all (-0.104): it was
the baseline to replace, not the bar. The model that replaced it scores
+0.336 and +0.246. The rule's numbers are the other half: the sensitivity check
re-makes a search's decision with each of them moved a step, so a winner that
owes its place to where a line was drawn shows up before it's promoted.

References: Bouthillier et al. (2021), *Accounting for variance in machine
learning benchmarks*, MLSys; Breiman, Friedman, Olshen & Stone (1984),
*Classification and Regression Trees*, Wadsworth; Cawley & Talbot (2010),
*On over-fitting in model selection and subsequent selection bias in
performance evaluation*, JMLR; Ferro (2014), *Fair scores for ensemble
forecasts*, QJRMS; Fortin et al. (2014), *Why should ensemble spread match
the RMSE of the ensemble mean?*, J. Hydrometeorology; Gneiting & Raftery
(2007), *Strictly proper scoring rules, prediction, and estimation*, JASA;
Hastie, Tibshirani & Friedman (2009), *The Elements of Statistical
Learning*, 2nd ed., Springer, section 7.10; Künsch (1989), *The jackknife
and the bootstrap for general stationary observations*, Ann. Statist.;
Lippe et al. (2023),
[PDE-Refiner](https://arxiv.org/abs/2308.05732); McGreivy & Hakim (2024),
[*Weak baselines and reporting biases lead to overoptimism in machine
learning for fluid-related partial differential
equations*](https://arxiv.org/abs/2407.07218), Nature Machine
Intelligence; Ohana et al. (2024), [The
Well](https://arxiv.org/abs/2412.00568); Politis & Romano (1992), *A
circular block-resampling procedure for stationary data*; Rasp et al.
(2024), [WeatherBench 2](https://arxiv.org/abs/2308.15560); Roberts et al.
(2017), *Cross-validation strategies for data with temporal, spatial,
hierarchical, or phylogenetic structure*, Ecography; Steegen et al.
(2016), *Increasing transparency through a multiverse analysis*,
Perspectives on Psychological Science; Tashman (2000), *Out-of-sample
tests of forecasting accuracy: an analysis and review*, Int. J.
Forecasting; Vlachas et al. (2020),
[arXiv:1910.05266](https://arxiv.org/abs/1910.05266); Watt-Meyer et al.
(2023), [ACE](https://arxiv.org/abs/2310.02074); ECMWF's headline scores,
[ecmwf.int/node/37615](https://www.ecmwf.int/node/37615).

## Decision log

What each part of the rule replaced, oldest first. The superseded designs'
measurements are in the pull requests and in this document's history.

| date | PR | change | why |
|---|---|---|---|
| 2026-10-26 | #94 | The domain-mean `u_x` is held to the truth's band too, not only `u_y`. | The U-Net baseline lost 7% of its bulk flow at an energy error of 1%. |
| 2026-10-26 | #95-#98 | Each validation is judged with the 5 nearest (the *stable fraction* of their 837-step validation forecasts), gated at 0.8; unstable candidates rank by their peak ratio, not skill. | Isolated stable epochs are lucky draws; skill can't tell a 3x excursion from a 1000x blow-up. |
| 2026-10-27 | #101 | The skill horizon counts leads under a CRPS of 0.32, not an RMSE of 0.5 (`skill_horizon` became `crps_skill_horizon`); generative models are judged as ensembles, 2 members per validation. | Pointwise error ranks smooth forecasts above realistic ones. |
| 2026-11-23 | #108 | Forecasts are reduced on the device as they stream, not scored on the host. | A flow-matching model's final scoring took 185 s, now 11 s. |
| 2026-11-25 | #109 | The skill comes from 16 starts every 40 frames, 237 leads, the horizon capped and tie-broken by the CRPS at lead 10 and the mean at the cap; each start's members have seeds of their own; 4 members per validation, not 2. | One trajectory's skill swings on its own events, and frame 80 is the hardest start. |
| 2026-11-25 | #110 | Starts every 20 frames (31), not 40. | The per-epoch noise halves, and the starts' phases spread on any dataset. |
| 2026-11-27 | #111 | Training judges usable 3000-step rollouts (2 per validation, from frames 80 and 400) with the climatological drift band, not the stable fraction of 837-step forecasts. | The stable fraction didn't predict long rollouts: of the U-Net checkpoints kept by stable steps and skill alone, seven isolated ones at 0.2 passed the 3000-step rollout and three of the EMA runs' long stable stretches, at 0.6, didn't. |
| 2026-12-01 | #112 | The guardrails and the gate judge pooled rollouts from every start, not the forecast from the context's end; the gate's limits were re-frozen from Hankel DMD's pooled medians (0.294, 0.758, 2.673, 2.147 became 0.258, 0.715, 2.741, 2.197); the bulk-flow band against the truth is reported, not gated. | One start's scores swing by more than the margins. |
| 2026-12-01 | #113 | The pooled rollouts' time spectra are reported. | One trajectory's period error is mostly its own draw. |
| 2026-12-02, -03 | #115, #116 | CRPS skill scores against the probabilistic and the context climatology are reported. | A CRPS needs a reference to read as good or bad. |
| 2026-12-03 | #117 | The sensitivity check. | The rule's numbers are judgements. |
| 2026-12-04 | #119 | The train + val refit is dropped; the training window leaves the gate; 8 rollouts per validation, not 2, and an epoch's own rollouts must reach 0.8 (it was one of its own usable). | With 2, a recipe usable 52% of the time reached the threshold in 60% of runs. |
| 2026-12-08 | #120 | Stability is judged against the truth's largest mean over any 100 consecutive frames, not its largest block counted from frame 80; the skill threshold stays 0.32, on the skill score's basis. | The blocks from frame 80 end in a 37-frame remainder that held the truth's largest mean. |
| 2026-12-09 | #123 | Stable candidates rank by the mean CRPS over the 237 leads, not the horizon; the threshold, the cap and the tie-break leave the ranking, and the skill threshold leaves the sensitivity check's numbers. | The horizon separated checkpoints 3-5 times less clearly. |
| 2026-12-09 | #124 | Rollouts' energy and enstrophy against the real flow's level are reported. | No band from the real flow fits any model. |
| 2026-12-14 | #125 | Finalists are recipes judged by their seeds. The seed rule was first 4 of 5, with the passing share a sensitivity knob (neighbours 3 and 5 of 5, set before the seeds were trained); on the seeds the 5-of-5 neighbour flipped the decision to Hankel DMD, and the knob was then dropped for a reason true of every recipe at 4 of 5, but after seeing it flip, the move the check forbids. The extra-seed rule replaced both before any search used them. | Seeds of one recipe differ as much as recipes do. |
| 2026-12-15 | #132 | A recipe's skill is the median CRPS of its seeds that pass the gate, not of all of them; promotable recipes within 0.005 of the best tie and rank by the share of their seeds that pass, the strict fraction (usable under a stability limit of 1.5), the incumbent, then the CRPS; the served seed is chosen the same way among the passing seeds within the margin, not as the one with the lowest CRPS; the margin is a sensitivity knob (0.0025, 0.0075). | Among passing seeds the CRPS differs by start noise, while their long rollouts don't; the most skilful seed was the one that fails. |
| 2026-12-16 | #133 | Within the CRPS margin a strict fraction breaks the tie only by a lead of 0.08 or more (5 of 62 rollouts), for the recipes and the served seed; the share of a recipe's seeds that pass no longer breaks ties; a flip calls for the extra seeds of the recipes in it that lack them and one re-run, then the base rule decides, a remaining flip recorded with the promotion (cross-validation leaves the procedure). | A one-rollout lead could overturn a CRPS lead, and 5 of 5 against 8 of 10 seeds is no difference beyond the noise (Fisher p = 0.52); the flips the margin adds called for cross-validation that isn't built, with no bound on what they cost. |
| 2026-12-16 | #134 | A challenger's seeds must keep the median over their pooled rollouts of the later-window energy and enstrophy errors against the real flow's level within 0.118 and 0.234, frozen from flow matching noise 0.03's passing seeds (their median plus 0.03); the incumbent is exempt. The guardrail on these scores had been left for the switch to a flow-matching incumbent, its numbers then. | Hankel DMD's limits can't bind on flow matching, and a guardrail set at the switch would take its numbers from the winner. |
| 2026-12-16 | #135 | A challenger's seeds must also score at least 0.02 against the context climatology (`multistart_context_crpss_mean`), three standard deviations of a forecast replaying its context frames; the canonical model is a finalist in every decision (`--incumbent` required). The skill scores against both climatologies had been reported only. | Hankel DMD is worse than the context climatology (-0.104), so the only skill bar at the switch, its CRPS, admitted a forecast without dynamics: replaying the context would have replaced it. |
| 2026-12-17 | #136 | At a switch the gate's relative limits are the median over the new canonical recipe's seeds that pass plus the larger of the margin and three standard deviations over them, the mean CRPS's (margin 0.005) among them; the challenger condition's limits move into the gate unchanged. They were the served seed's physics scores plus the margins, and the median CRPS of all the finalist seeds plus twice their sd; what became of the challenger condition was open. | Seeds of one recipe differ by more than the enstrophy's margin, so the limits would have depended on which seed is served, and the incumbent's own seeds could have failed them in the next decision. |
| 2026-12-17 | #137 | A search's trials are ranked by their final scoring, not by their best validation, and aren't pruned on validation scores (ASHA stays an option of the search config); the 3 best that pass the gate and the challenger condition become finalists, the next 3 if none of those is promotable. Trials had been ranked by their best validation and pruned at validations 4 and 12, and how many become finalists was open. | Before a network is stable its validations say little about where it ends; the best validation flatters a run by up to 0.011 of CRPS; and one finalist would be promotable in fewer than half of the searches. |
| 2026-12-17 | #139 | What counts as a failed test is fixed (the served checkpoint's usable rollouts under 80%, or its recipe's lead over the replaced model's mean CRPS within 0.005), and that a failure is reported and changes nothing; the report also gives the medians over the seeds that passed on validation. Neither question had been settled, and the code for the test evaluation didn't exist. | The one read would have run new code on the test dataset's behalf, with its reading left to whoever saw the scores. |
| 2026-12-18 | #140 | At a switch `check_sensitivity.py` shows each frozen limit beside the one it replaces, and the promotion's pull request names every one that got looser; no limit is capped at its predecessor. A looser limit had gone unremarked. | A recipe whose seeds spread more loosens the gate; a cap can't bind at the first switch, would fail the winner's own seeds where it could, and keeps the lowest of noisy limits between flow-matching models. |
| 2026-12-21 | #141 | A challenger's seeds must also keep the median over their pooled rollouts of each channel's largest bulk-flow offset over the windows covering a rollout within 5 units, above any continuation of the records' decline; the band over the later windows and the slow-variability ratio stay reported only, at a switch too. Both had been left to be decided at the canonical switch, and nothing limited the bulk flow after a rollout's first 837 steps. | Decided at the switch, their numbers would have come from the winner; neither can be gated on what the records show (the bulk flow declines through every record, and flow matching's slow variability lies within the real windows'), while a drift after the first window passed every check up to about 10% of the bulk flow. |
| 2026-12-21 | #142 | Of the candidates reaching 0.8 usable, those within the gate's and the challenger condition's limits rank above the others, at every level the rule ranks: early stopping holds an epoch's window to the limits its rollouts measure (all but the spectra's), a search's trial that fails either ranks below every one that passes, and a search that prunes is exploratory and picks no finalists. The limits were checked by the final scoring alone, early stopping and the sampler ranked by skill past the threshold, and the only search config pruned while the rule said trials aren't pruned. | The challenger condition's later-window limits sit just above the reference recipe's seeds while a usable rollout may run to twice the truth's level, so a hot but skilful epoch or trial ranked first and was then refused; with the rule frozen before the search, early stopping's choice can't be revisited after it. |
| 2026-12-21 | #143 | The finalists stay the passing trials with the lowest mean CRPS, and what the search's report measures of skill against reliability is fixed before it. The simulation behind the number of finalists had assumed a recipe's skill and the share of its seeds that pass independent, unstated. | Within a recipe the CRPS rewards the draws that run hot, nearest the stability limit; between recipes a correlation would make a promotable recipe rarer (87% to 76% at 0.5), but a trial gives no usable sign of its recipe's share, and even knowing it would cost skill. |
| 2026-12-22 | #144 | The switch deploys the served seed's own network: the canonical model's `train` stage retrains it under the limits it was early-stopped under and fails unless its checkpoint's hash is the served run's (`export.expect_sha256`), a fallback fixed in advance being the served checkpoint itself; a challenger's seeds must have been trained with deterministic kernels in one uninterrupted run; a checkpoint no longer stores its run's selection score, usable fraction or resume point; the test evaluation reads after the switch is deployed. Nothing required the seeds to be reproducible, said how the switch's `train` stage gets the served seed, or compared the deployed checkpoint with it. | A retrain that came out another network would have been deployed with only the gate's judgement, while the served-seed choice and the test evaluation's first question described the seed; measured, a deterministic seed retrains bit for bit even across a GPU driver update, and only its stored selection score kept the hash from matching. |
| 2026-12-22 | #145 | A test read that stopped is repeated only with the same finalists, and a finished one never, its report there or not: the read's MLflow run is tagged with the finalists' content hash before it opens the data, and every earlier read in the tracking store, deleted runs and experiments included, is checked first. The CRPS over the first 40 leads gets no score of its own. Only the report file had recorded a read, and nothing compared a repeat's finalists with the first attempt's. | Some test scores are logged before the report, which nothing commits; between recipes the first 40 leads add nothing to the mean, and between a recipe's seeds their gaps lie beyond the starts' noise on validation, but no dataset that may be read tells whether they are the network's, and the reported lead scores show them already. |
| 2026-12-23 | #147 | A recipe is promotable if at least 3 of its seeds 0-4 pass; it took 5 of 5, or 8 of 10 with seeds 5-9 after 4 of 5. The served seed is, of the passing seeds less than 0.08 behind the best strict fraction, the one with the lowest CRPS; seeds more than 0.005 behind the best CRPS were out before that. A sensitivity flip is recorded and the base rule decides; the recipes in it got seeds 5-9 first. The search comes before any switch, and its decision has flow matching noise 0.03 as a finalist beside Hankel DMD. One run of an iterative model is refused as a finalist. | Since #144 the switch deploys the served seed's own network, so the share of its recipe's seeds that pass doesn't describe what is served, while asking for nearly all of them would have left 15-52% of searches without a promotable recipe among the first three finalists. It makes noise 0.03 promotable, whose seeds were known, as they were at #125. The price: a later new draw of the winner fails the gate more often (24-41% against 18-26%), which leaves the deployed model in place. |
| 2026-12-23 | #149 | The rule is frozen from here until the test evaluation has read the test dataset. The flow-matching search runs 200 trials over eight settings; 24 were planned, over six. It starts from four configurations of quick runs, each trial has a seed of its own instead of 42, and its trials are scored in batches. Corrected: the early leads do tell recipes apart, though they still get no score of their own. | What the search shows can't bend the rule it is judged by. The machine is free for 33 hours, and by the simulation 200 trials find a recipe 0.004-0.005 better than 24 do. The most skilful configurations sit at the energy limit, where passing is partly luck, and with one seed for all trials the finalists would share it. A trial's network is never served, and batches give the same scores in a fifth of the time. Flow matching overfits the early leads, and a shorter schedule, which the search tries, improves every lead. |
| 2026-12-25 | #151 | The rule doesn't change. By it the search's first finalist replaces Hankel DMD and serves its seed 0 ([The switch](models.md#the-switch-2026-12-25)): the gate's limits are frozen from its seeds, and the challenger condition's move into the gate. The canonical model's `evaluate` stage runs on the GPU; a generative model's was to run on the serving device. | The serving device was for a network that amplifies rounding: scored on another one, the gate would judge other forecasts than the ones served. This network's pooled rollouts are the same on both to 1e-5 std, and on the CPU the stage would take about 5 hours instead of 34 minutes, at every later change of the evaluation code. |
| 2026-12-26 | #153 | The rule doesn't change. The test evaluation's finalists are frozen, 25 checkpoints of nine models ([The test evaluation](#the-test-evaluation)), and the test dataset's rollouts draw noise seeds of their own. Its k-th start was to draw the noise of validation's k-th, unremarked. | The canonical network forgets where it started: with the same noise a stand-in's rollouts came within 0.01 std of validation's, so whether 80% of the test rollouts are usable would have been answered by validation's 62 of 62. |
| 2026-12-27 | #155 | The rule doesn't change, and its freeze of 2026-12-23 ends: the test dataset is read. Both questions are answered yes ([The outcome](#the-outcome)): all 62 test rollouts of the served checkpoint are usable, and its recipe's mean CRPS is 0.353 against Hankel DMD's 0.505. | The dataset is spent: a model changed or chosen because of its scores would have no clean test left. That holds for the search's third finalist too, which has the lowest mean CRPS there, by 0.006, but only 2 of 5 seeds that pass on validation. |

Results of the sensitivity check before the recipe level, on single
checkpoints: on 2026-12-03 latent_linear over Hankel DMD held under all
eight neighbours (the flow-matching checkpoints then lacked the logged
band scores the window needed); on 2026-12-04, judged on pooled rollouts
alone, noise 0.03 won under all eight, but between run 1 and noise 0.03
the skill threshold alone flipped the order (77 against 75 leads at 0.32,
110 against 112 at 0.34); on 2026-12-09, ranked by the mean CRPS, noise
0.03 won under every neighbour and the threshold's flip was gone with the
threshold.
