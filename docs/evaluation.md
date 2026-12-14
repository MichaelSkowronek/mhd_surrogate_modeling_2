# Evaluation and model selection

The train / val / test split, how a forecast is scored, how candidates are ranked and gated, and how the test dataset will be read.

## Train / val / test split

The split is at the *dataset* level, not a per-dataset time split:
`configs/data/re16k.yaml` designates 7 of the 9 datasets for training (used
in full), 1 (`re16k_t400_6`) held out in full for validation, and 1
(`re16k_t400_5`) held out in full as the final test set. All 9 datasets are
the same DNS run (Re=16000) restarted with small randomness -- different
realizations of one regime, not different physical parameters (see [Origin](data.md#origin-from-the-3d-dns-to-this-dataset)) -- so training on multiple realizations is the natural default, and
holding out whole datasets is what actually tests generalization to an
unseen realization, rather than just forecasting further into one the model
already saw part of. val/test were chosen via a seeded random draw over all
9 (`np.random.default_rng(0).choice(datasets, size=2, replace=False)`), not
cherry-picked.

**`re16k_t400_5` (the test set) must never be read by any script, for any
purpose, including this project's own analysis suite below.** It's excluded
from `configs/analysis/split.yaml`'s `datasets` list for exactly this
reason -- don't add it back. `re16k_t400_6` (val) stays in that list; val
data is fair game to look at during development, unlike test.

**How validation and test are used.** Validation is where every decision is
made: hyperparameters, early stopping, and also comparisons *between* models
(architecture, window length, ...). Choosing between models is tuning at a
higher level, so choosing by test score would bias the winner's test score
upward, by more the more candidates are compared that way. The test set is
read once, at the end:

1. Freeze the finalists: the baselines plus the learned models chosen on
   validation.
2. Fix what each is scored as, before any test score exists. A
   closed-form finalist (DMD, the mean field) is the model fit on the
   training datasets and validated, the same on every fit. An iteratively
   trained one is the runs of its recipe the seed rule called for (seeds
   0-4, and 5-9 for a recipe at 4 of 5, see "Recipes, not checkpoints"),
   each trained on the training datasets and early-stopped on validation, the served
   checkpoint among them; their checkpoints are exempt from pruning until
   the test evaluation has scored them. One run is one draw, and a stable validation
   epoch is often a lucky one (see the usable fraction below): the U-Net
   baseline's stable fraction is 0.2, so a single run of it would come out
   stable about one time in five, and on that draw the table would show it
   beating Hankel DMD against all the validation evidence; on the others,
   a rerun with another seed would be choosing after seeing test. Nothing
   is refit on train + val (below).
3. Score all of them on test in one evaluation, and report that table. For
   an iterative finalist it gives the share of its seeds whose pooled
   rollouts on test are at least 80% usable, as the gate requires on
   validation (beside that share on validation, the prediction), and each
   score's median over the seeds, every seed's test scores listed beside
   its validation ones; a mean would be meaningless once one seed's energy
   error is in the hundreds. No seed is picked. A generative finalist's
   seeds are training seeds; each one's ensemble is scored as on
   validation. Nothing is changed or chosen after seeing it.

The test evaluation applies the validation protocol unchanged, written
down before it exists: its starts by the rule (every 20 frames from the
context's end, as many as are followed by 237 frames of truth; "Skill
from many starts"), the same pooled rollouts from them, stability judged
against the test truth's own scored frames, and the climatology and the
scoring units (the training std) from the DVC pipeline's training
datasets: they are references the scores are read against. The test
dataset's length isn't documented here and isn't read to plan it.

Reporting every finalist's test score side by side is the point of step 3;
what would spoil the test set is going back to iterate after looking at it.

**No refit on train + val** (dropped 2026-12-04, before any finalist
existed). The plan had been to refit each finalist on train + val, an
iterative one for the epoch count of its tuned run, and score the refits
on test: one more realization to learn from, ~13% more frames. It would
have made a worse test:

- The served model is trained on the training datasets only, because the
  gate judges it on validation. A refit's test score would describe a
  model nobody serves, and nothing measured on validation would vouch for
  it.
- A refit can't be checked before test. With no held-out data left, an
  iterative refit stops at a fixed epoch count, and whether that epoch's
  network comes out usable is a draw (below) that only test would reveal.
- It would be a code path run once: a learning-rate schedule that decays
  over the fixed epoch count trains differently from the run that chose
  it, whose schedule ran longer, and stopping inside a longer one is new
  code, both exercised for the first time on test's behalf.
- A skill limit for an iterative canonical model, and a margin a
  challenger must beat the incumbent by, need the spread over training
  seeds on validation, which the five validated runs give and refits
  wouldn't.

The normalization stats stay the training datasets' (`compute_stats`),
as the served model's are. The window around the kept epoch (below),
which also vouched for the refit's epoch count, stays in training on its
other grounds, but left the gate.

**How candidates are ranked.** A surrogate is useful for as long as its
forecast stays close to the truth, and only if it stays bounded after that.
The primary criterion is the **usable fraction** of the candidate's
3000-step rollouts: the share that stay bounded over all their steps (see
"Forecast evaluation") and, over their first 837, in the climatological
drift band (see "Usable rollouts" below), as a threshold at 0.8 -- every
candidate reaching it ranks above every one that doesn't, these by their
fraction. Then the rollouts' **stable steps** (their median: how many
leading steps stay bounded, 3000 for a stable one), then the validation
**mean CRPS**, averaged over 31 starts and their 237 leads, lower first
(see "Skill from many starts" and "The mean, not the horizon" below; the
skill horizon, the lead steps with CRPS <= 0.32, which ranked until
2026-12-09, is reported).
During training, a validation of an iterative (neural) run rolls out 8
times (every 80 frames from frame 80) and is judged with the rollouts of
the 5 validations nearest its epoch (2 either side, shifted inward at the
ends of the run; `evaluation.stability.neighbors`), all 40 pooled for the
fraction and the stable steps, while the skill is its own; validations
sharing a window (the first and last 3 of a run) are told apart by their
own rollouts and skill, and an epoch fewer than 7 of whose own 8 are
usable (short of 0.8) doesn't count as reaching the threshold, whatever
its window's fraction. Stability comes first because the short-horizon
scores can't see a blow-up: the first
U-Net search picked, by skill horizon alone, models whose energy is 1000x
the truth's by the end of the validation forecast (see [First search](models.md#first-search-2026-10-06)).
Among stable candidates, which is what a usable one has to be, the
rule is usable fraction and mean CRPS; among unstable ones,
lasting longer wins, then straying less: the **peak ratio** (the
rollouts' largest 100-step block mean of energy or enstrophy over the
truth's largest 100-frame mean), lower first, in place of skill. Most
unstable forecasts last 0 or 100 steps (362 of the U-Net runs' 524
unstable validations) while
their peaks range from 3x to 60,000x; skill can't tell a forecast that
strays 3x from one that blows up 1000x, and optimizing it among unstable
models is what picked the first search's blow-ups. So early stopping and
the search are pushed toward stability even while nothing is stable yet.
A stable forecast's peak ratio isn't used: below the truth's range it
means damping, which the stability check is deliberately one-sided about.
The window is there because early stopping and the search keep a run's
best validation, the best of ~30 draws, and a validation's own rollouts
are few, drawn anew each time. Judged by its own 8 alone, a recipe whose
rollouts are usable 52% of the time (flow matching run 1's pooled
rollouts) would have 7 of them usable at some validation in 3 runs of 4,
and that epoch would rank on skill like a stable one's. Neighboring
windows share most of their rollouts, so a run's windows are far fewer
independent chances; and a network usable at an isolated epoch, which a
retrain (a new draw of the recipe, as the DVC pipeline's is) is unlikely
to repeat, doesn't reach the threshold: its neighbors' failures count
against it. Before rollouts were judged, the median U-Net run was stable
on the validation forecast at 2 of its 30 epochs, mostly isolated ones,
and only 1 of 21 runs ended on a stable epoch. The pooled fraction speaks
for the neighbors' networks, though, and an epoch's own rollouts are the
only direct look at its network, while among the epochs at the threshold
the best skill is where a less stable network would win. So an epoch
whose own 8 fall short of 0.8 is ranked by its window's fraction as if
below the threshold, still above every window that is: it is kept only if
no epoch reaches the threshold with its own rollouts too. The fraction
around the kept epoch is how often its neighborhood gives a usable
network (until 2026-11-27 it was the **stable fraction**, the share of
the window's 837-step validation forecasts stable, which did not predict
long rollouts: of the U-Net checkpoints kept by stable steps and skill
alone, seven isolated ones, fraction 0.2, passed the 3000-step rollout and
three of the EMA runs' long stable stretches, 0.6, didn't). It estimates,
from few rollouts of neighboring networks, what the final scoring's
pooled rollouts measure of the kept network itself, which is why the gate
reads those instead (until 2026-12-04 it read both, the window vouching
for the train + val refit's epoch count). A closed-form fit (DMD) has no
epochs: it is judged by its pooled rollouts alone.

**8 rollouts per validation** (2, from frames 80 and 400, until
2026-12-04). What matters is how often a run's *best* window reaches 0.8
by luck. Simulated for a recipe whose rollouts are usable with
probability p at every epoch, 30 validations per run, the share of runs
whose best window reaches it:

| rollouts per validation, guard | p = 0.52 | 0.6 | 0.65 | 0.7 | 0.75 | 0.8 | 0.9 |
|---|---|---|---|---|---|---|---|
| 2, one of its own usable (until 2026-12-04) | 0.60 | 0.86 | 0.95 | 0.99 | 1.00 | 1.00 | 1.00 |
| 8, its own at least 0.8 | 0.00 | 0.06 | 0.26 | 0.63 | 0.94 | 1.00 | 1.00 |

With 2, a recipe whose rollouts are usable 65% of the time (flow
matching seed 43's) reached the threshold in 95% of runs, and half of
all runs reached it at p = 0.5, not 0.8: the search ranked such trials on
skill as if they were usable, for the final scoring to reject. With 8,
half reach it at p = 0.69, a little below 0.8, which errs toward keeping
a recipe at 0.8 (it reaches the threshold in every simulated run); the
gate then holds the kept network itself to 0.8 on its pooled rollouts.
More rollouts without the window don't do it: 16 per validation judged
alone still let p = 0.52 through in 38% of runs (30 independent looks). And the guard on an epoch's own 8 is what tells
networks apart within a run: in runs whose epochs alternate at random
between networks usable 50% and 95% of the time, the kept epoch is a 95%
one in 64% of runs with 2 rollouts, 71% with 8 and the old guard, and 97%
with 8 and the new one. The guard now demotes a good network's epoch more
often (one usable 90% of the time has 7 of 8 usable at 81% of its
epochs), which costs only skill: the pick moves to another of its epochs
at the threshold. Rollouts batch on the GPU: on latent flow matching (RTX
3060) a validation took 13.4 s, 7.0 s of it its 2 rollouts; 8 take
10.5 s, +3.5 s or ~22% of an epoch with its ~2.2 s of training (4 take
8.0 s, 16 14.5 s).

The skill is measured on the **CRPS** (2026-10-27; it was the RMSE
before, `<= 0.5`, and the skill horizons in the result tables further down
that predate it are RMSE ones). The two never share a name in MLflow: runs
before the change logged the RMSE one as `skill_horizon`, runs since log
`crps_skill_horizon`, so a comparison across the change can't happen
silently (the threshold is a run param too, `evaluation.skill_threshold`).
Older runs with a logged `crps` curve (the U-Net runs since the ensemble
scores) can be compared from it; others need re-scoring. For a deterministic model the CRPS is the
absolute error; for a generative one it scores the ensemble. Pointwise
error penalizes a realistic forecast twice once it has lost the truth's
phase -- for missing the truth's features and for placing its own where
the truth has none -- while a forecast smoothed toward the mean pays once:
the U-Net's RMSE saturates at ~1.45, Hankel DMD's damped forecast's at
~0.82. A member's RMSE would rank a generative model's realistic samples
below the smooth forecasts they're meant to beat; the CRPS is proper, its
spread term credits an ensemble whose members disagree as much as they
miss, and two members estimate it without bias. 0.32 was set as half the
mean field's CRPS from frame 80, the one start scored then (0.64 over the
first 40 leads), as RMSE 0.5 was about half its RMSE (0.9). The absolute
error of the logged U-Net and Hankel DMD runs is 0.51-0.65x their RMSE at
their RMSE horizon, so at 0.32 Hankel DMD kept its horizon of 7 and the
U-Nets gained 0 to 3 steps (their sharper forecasts have heavier-tailed
errors, which the RMSE squares). Persistence now has one step of skill
(CRPS 0.28 at lead 1, RMSE 0.51), the mean field none.

Once the skill came from many starts (below), the anchor turned out to
rest on frame 80, the mean field's easiest start. Averaged over the 31
starts its CRPS over the first 40 leads is 0.70 (0.65-0.74 per start), so
half of it would be 0.35. The threshold stays at 0.32 (2026-12-08) on
another basis, the CRPS skill score against the probabilistic
climatology ("Against a probabilistic climatology"): 0.32 is a skill
score of 0.33, measured over every scored frame rather than one start's
first leads (ECMWF's headline score uses 0.25, which would be 0.358
here). It also measures flow matching more finely than 0.35. Where run
1's and noise 0.03's averaged curves cross 0.32 they rise 0.0006-0.0007 a
lead, against 0.0003-0.0004 at 0.35, so their horizons' 5-95% intervals
over the starts are half as wide (31 and 35 leads, against 70 and 61;
seed 43's are 30 at both). Persistence keeps its one step from every
start (0.24-0.31 at lead 1), and the mean field has none at any scored
frame (0.63-0.75).

**Skill from many starts** (2026-11-24). Until then the skill horizon was
that of one forecast, from the end of the context (frame 80), and one
trajectory's skill swings on its own events. Every model's CRPS from frame
80 has a hump at leads 23-26 (Hankel DMD 0.46, latent_linear 0.47, the
flow-matching runs 0.36-0.40), an event of that trajectory: the 0.32
cutoff sat on the rise before it, so a model ~0.04 better at leads 13-28
would clear the hump and jump from a horizon of ~12 to ~140. And frame 80
is the hardest of 32 starts (every 20 frames) for every flow-matching
model: horizon 10-12 against a median start's 42-50, one model's
per-start horizons spanning ~10-150 (Hankel DMD: 7, median 9). So the
skill is now measured from many starts (`evaluation.multistart`,
`protocol.skill_starts`): one every 20 frames from the end of the
context, as many as are followed by 237 frames of truth (31 on the
validation dataset, frames 80 to 680; every 40 frames until 2026-11-25,
see "The stride" below), each forecast for 237 leads (8
members when scored, 4 at a validation during training) and scored
against the truth at the same frames. The CRPS averaged per lead over the
starts has no hump left (its largest dip 0.007), and the horizon is that
curve's: the leads it stays at or below 0.32, capped at 237. Until
2026-12-09 the rule ranked by it, ties broken by its CRPS at lead 10
below the cap and by its mean over all 237 leads at it; since then it
ranks by that mean alone ("The mean, not the horizon" below). Two
disjoint halves of 16 starts (every 40 frames from 80 and from 100) ranked
three flow-matching runs alike (horizons 71/85, 64/77 and 85/91), where
frame 80 alone had put the worst of them first by CRPS at lead 10.

237 is 917 - 680: every start reaches it, so every lead averages all 31.
Past it only the earliest starts would be left, one fewer every 20 leads,
and they aren't typical: at leads 151-200 the early 8 of stride 40's 16
starts score 0.02 worse than the late 8 for every flow-matching model and
0.02 better for both linear models, so the average would drift by ~0.01 as
the late starts dropped out -- ~50 leads of horizon on flow matching's
flat curve there (it rises ~0.0002 a lead), in opposite directions for the
two families. So the mean is over 237 leads too, every start weighing
alike. The rule defines the starts, not a list of frames, so the test
dataset will get its own without being read before the final evaluation.

The final scoring logs the result under new names, `multistart_*` (MLflow
and `metrics.json`): `multistart_crps_mean` (what the rule ranks by),
`multistart_crps_skill_horizon`, `multistart_crps_lead_<n>` at the report
leads and `multistart_starts`. The forecast from the
context's end keeps its scores under their old names
(`crps_skill_horizon`, `crps_lead_<n>`, its physics and stability scores,
...), reported, neither ranked on nor gated: the stability check and the
guardrails judged it until 2026-11-27 and judge the pooled rollouts from
every start since ("Usable rollouts" and "Pooled rollouts" below);
`selection_score`, the rule as one number, changes with the rule as it
always has. Scored this way on the validation dataset, horizon (5-95% over
the starts; from frame 80 alone): Hankel DMD 9 (8-10; 7), latent_linear 11
(10-11; 7), the U-Net baseline 17 (16-19; 13), and the flow-matching runs:
run 1 77 (64-95; 10), seed 43 68 (44-74; 12), noise 0.03 75 (63-98; 11),
each start with its own seeds (below). At stride 40 they were 71 (62-93),
66 (57-72) and 80 (68-97); with seeds 0-7 at every start, as the
overhaul's test had them, 71, 64 and 85; and with 128 members per start
(stride 40) 71, 66 and 72. The interval is a circular block bootstrap over
the starts (`evaluation/bootstrap.py`: runs of 8 consecutive starts, 160
frames, which share the trajectory's events, 1000 resamples, seeded:
`_p05`/`_p95`), reported, not ranked on; the mean CRPS gets one too
(`multistart_crps_mean_p05`/`_p95`, since 2026-12-09). Each start's members having seeds
of their own, resampling the starts resamples their draws too: the
interval covers which starts and which members, not which network a
retrain with another seed gives (run 1 and seed 43 are one recipe, 71 and
66 with 128 members per start). The averaged curve of flow matching is
flat near the cutoff
(0.28-0.31 from lead 15 to 80, where 0.01 of CRPS is 25-50 leads of
horizon), so finalists closer than their intervals are compared on the
same resampled starts: `scripts/evaluation/compare_multistart.py RUN_ID
RUN_ID` reads the runs' per-start curves (the run artifact
`multistart/val.json`) and prints how often each ranks first by the rule
(by the mean CRPS since 2026-12-09, with the interval of the
difference).
Calibration over the same forecasts is reported too
(`multistart_spread_skill_lead_<n>`, the spread and the ensemble mean's
error pooled over the starts), not ranked or gated: the CRPS already
penalizes an overconfident ensemble, and a limit would reject every
flow-matching model so far (run 1: 0.29 at lead 1, 0.57 at lead 10). The
training dataset gets the same protocol (47 starts on `re16k_t400_0`), so
the train/val gap compares like with like.

**The mean, not the horizon** (2026-12-09). The rule ranked stable
candidates by the skill horizon until a review of the evaluation measured
how well it tells them apart. On flow matching's averaged curves it can't
tell much: where they cross 0.32 they rise 0.0006-0.0009 a lead (the
linear models' ~0.01), and 25-34 of the 237 leads lie within 0.01 of it
(Hankel DMD's 2), so a hundredth of CRPS moves the horizon by tens of
leads. The CRPS averaged over all 237 leads, logged all along as
`multistart_crps_mean`, resolves far more. Paired over the same resampled
starts, the difference between two checkpoints over its bootstrap sd:

| pair (first named better) | horizon | CRPS at lead 10 | mean CRPS |
|---|---|---|---|
| flow matching run 1 vs seed 43 | 1.9 | 0.7 | 6.2 |
| noise 0.03 vs seed 43 | 1.7 | 1.0 | 9.0 |
| noise 0.03 vs run 1 | 0.1 | 0.6 | 1.3 |
| latent_linear vs Hankel DMD | 3.4 | 5.8 | 10.8 |

Within one validation it is the same: over 8 groups of a validation's 4
member seeds per start, one network's horizon moves by 6-10% and its mean
CRPS by 0.8-1.2% (0.0025-0.0041), against a difference of 0.015 between
seeds 42 and 43 of one recipe. Wherever the horizon was sure of an order,
the mean agrees. And the horizon sees only the leads before it: on skill
the U-Net baseline's 17 beat the linear models' 9 and 11, while its mean
CRPS, its bulk flow lost, is twice theirs (0.91 against 0.45-0.47). So
the rule ranks by the mean, lower first (`metrics.selection_score`'s
`crps_term`), and the horizon is reported, the headline number; the
threshold, the cap and the tie-break left the ranking, and the skill
threshold the sensitivity check's knobs. Re-ranked from their logs, the
reference checkpoints keep their order (mean CRPS, 5-95% over the starts):
noise 0.03 0.329 (0.321-0.338), run 1 0.332 (0.324-0.340), seed 43 0.347
(0.338-0.356), latent_linear 0.450 (0.445-0.456), Hankel DMD 0.467
(0.461-0.472), the U-Net 0.912 (0.906-0.919). Noise 0.03 comes first
against run 1 in 90% of the resamples, against 60% by the horizon and its
tie-break.

The mean costs something on deterministic models. For an ensemble the
CRPS is proper at every lead: on average no forecast scores better than
the true distribution, a smoothed one included. For a single member it
is the absolute error, whose best forecast is the conditional median,
once the phase is lost a smooth field: the pull for which the mean RMSE
isn't used (below). Measured on noise 0.03's 8 members from the 31
starts, their mean as one forecast scores 0.49 over the 237 leads, one
member alone 0.67 and the ensemble 0.33 (horizons 6, 5 and 75). So the
mean doesn't rank a smoothed forecast above a generative model's
ensemble, but among deterministic candidates (a DMD rank, a U-Net's
epochs) it rewards damping, here by about a quarter of the error, far
more than the horizon did. The gate's physics guardrails, the energy,
enstrophy and spectra against the incumbent's, bound it.

What it costs: a validation during training forecasts 124 trajectories
more (31 starts x 4 members) of 237 leads. For flow matching they are
one call (`predict_device_batch`, several starts at once, up to
`evaluation.monitor_batch`, 128), so run 1's validation takes 8.8 s (2.1
s before the starts; 9.7 s in two calls of 64; 32 trajectories take 2.8 s
in one call against 12.2 s one by one): ~4.5 min of a 30-epoch fit. The
U-Net holds its forecasts' frames on the device and fills the GPU with
one, so it forecasts at most 16 per call (`max_device_batch`; 31 ran out
of memory) and takes 37.5 s per validation (5.1 s before the starts).
The final scoring forecasts each of the 248 trajectories (31 starts x 8
members) alone, as served: run 1's takes ~107 s on the GPU (11 s before
the starts) and 9.5 min on the CPU, Hankel DMD's 20 s (1.7 s); the
training dataset, with 47 starts, Hankel DMD 33 s.

Four members per start, because two made the per-epoch horizon noisy
on flow matching's flat curves: for one network at stride 40, disjoint
pairs of members (seeds 0-1, 2-3, ..., 14-15 at every start) give
horizons of 62-93 (run 1), 36-94 (seed 43) and 63-144 (noise 0.03), a
spread of ~19 leads (sd), against ~11 for four members
(`evaluation.monitor_members`); with each start's own seeds, 8 groups of
four give 9-14, one group high for all three networks (99, 89 and 111:
similar networks draw alike from the same seeds). At stride 20, twice
the starts, each with its own draws, halve it: four members give
4.4-7.4 over 8 groups, two 6.6-18. The CRPS at lead 10 varies by
~0.004, and the mean CRPS, which the rule ranks by since 2026-12-09, by
0.0025-0.0041 (0.8-1.2%, where the horizon varies by 6-10%). A
validation's seeds are the same at every epoch, so each draws the same
noise, which keeps similar networks' forecasts comparable only while
they stay close. Early stopping and the search's ranking of trials
carry the remaining noise; the final scoring's 8 members, other seeds
than the validations', and the paired bootstrap of finalists measure
again.

**The stride** (2026-11-25): 20 frames instead of 40, for two reasons.
The per-epoch skill's noise halves (above): every start adds its own
members' draws. The final scoring's interval is no narrower (run 1: 77
(64-95) against 71 (62-93)), being bounded by the one trajectory, not by
how many starts sample it. And the starts' phases spread on any dataset.
The flow's coherent oscillation, the domain-mean u_y the EDA found, has
a period of 24.8-36.3 frames on the readable datasets (25.1 on
validation), and its phase drifts little, so a stride near a whole
period bunches the starts at a few phases: 40 would for any period of
~38 or more, beyond what the 8 datasets show but not excluded by the
rule, and the test dataset's period can't be looked at. 20 frames
advance 0.5-0.83 cycles for any period of 24-40. The starts' mean
resultant length (1 = one phase, ~0.16 for 31 random ones) is 0.00-0.08
at stride 20 and 0.05-0.21 at 40 on the 8 datasets; 44, the other
stride between whole periods, reaches 0.55. That is insurance, not a
measured bias: a first look at stride 40's 16 starts suggested the phase
explains a third of a start's CRPS at lead 10, but over the 31 starts it
explains 2-20% (one model of six at p < 0.05), the 15 new starts not
bearing the 16 out. What it costs is above: +2.7 s per flow-matching
validation and +15 s per U-Net one, and the final scoring takes ~1.7
times as long.

**Seeds.** Each start draws its own members, and the validations during
training draw other ones than the scoring (`protocol.start_seeds`): member
m of the k-th start (the context's end is the 0th) has seed 1000 k + m
when scored, so the forecast from the context's end keeps seeds 0-7,
the members it was always scored with (seed 0 was also the one served by
default until 2026-12-01, see [Seeds from the context](serving.md) under Serving); and
1000 k + 500 + m at a validation, the same at every validation. A generative model
draws each step's noise from the seed and the step's index
(`flow.step_noise`), so one seed at every start would replay one noise
sequence from each, and that matters. Rolled out 3000 steps from stride
40's 16 starts with seeds 0-7, run 1's 39 failures of 128 clustered by
seed (10, 1, 5, 1, 5, 1, 4 and 12 per seed; p < 0.001 in a permutation
test) and not by start (p = 0.49), seed 0 failing in the same block from 6
starts: 128 such rollouts would have been 8 draws. And the starts' average
then carries a noise common to all of them, which a bootstrap over the
starts can't see: with seeds 0-7 at every start, run 1 against noise 0.03
came out 71 against 85, noise 0.03 first in 96% of the resamples, where
128 members per start tie them (71, 72); over 16 groups of 8 seeds such a
comparison gave a verdict of 90% or more in 6 groups, one of them the
other way, and with each start's own seeds in 1. The validations' seeds
are their own because early stopping keeps the epoch whose members look
best, and scored again they would flatter it. The kept flow-matching runs,
selected before this change on seeds 0 and 1 from frame 80, show it: at
their kept epochs those two scored 0.7-1.2 sd better at lead 10 than 31
fresh pairs (ranks 5, 7 and 12 of 32), while on what the rule had not
looked at, the CRPS over all 237 leads, they ranked 18, 19 and 11. Diluted
among the 8 members scored, of which they were two, the flattering was
0.002-0.004 of CRPS at lead 10, against differences of ~0.01 between
epochs.

**Usable rollouts** (2026-11-27). The stable steps used to come from the
837-step validation forecast from the context's end, and the 3000-step
rollout the guardrails require was checked only on a finished candidate
(`check_rollout_stability.py`), so early stopping and the search could keep
an epoch whose rollouts blow up. Every validation now rolls the model out
3000 steps from 8 of the multi-start starts, every 80 frames from frame
80 (`evaluation.rollouts`; 2, from frames 80 and 400, until 2026-12-04,
see "How candidates are ranked"), with new seeds at each validation
(`protocol.rollout_seed`): failures follow the seed (above), so with the
same seeds at every validation a window's fraction would measure those
seeds. A rollout is **usable** if it is stable over all 3000 steps and its
bulk flow stays in the **climatological drift band** over its first 837
steps: each channel's domain-mean velocity within 1 unit of the training
records' level and its std over time at most 2 units, the unit the median
std over time of the training records' 837-frame windows (u_x: 0.36% of
the bulk flow; `data/climatology.py`, the `compute_climatology` DVC stage,
from the training datasets only).

Why a climatology: the validation truth exists for frames 80-916 only. A
rollout from the context's end covers them in its first 837 steps, one
from frame 400 covers 517 of them, and the real bulk flow declines
through every record (all 8 readable ones, by 0.02-1.27 units per 1000
frames; validation 0.94), so a fixed truth window would judge later
starts against frames they don't cover: a model tracking the truth
exactly would start 0.3 units off from frame 400 and 0.56 from frame 680.
The climatology judges every start's rollout alike; the first 837 steps
only, because later ones reach times since the records' start that no
record shows (whether the decline goes on past 1248 frames can't be
checked). The limits keep the old band's numbers, now against the
climatology: 1 unit is ~2.6x the largest real window's offset (u_x: 0.34
in the 66 training windows, 0.30-0.38 in the validation ones; u_y at most
0.09), as the old limit was ~3x a different realization's, and a std
ratio of 2 against real windows' 0.85-1.19. On the kept checkpoints'
3000-step rollouts from all 31 starts with the scoring's seeds (62 per
flow-matching run, 31 per deterministic model):

| model | stable over 3000 | in the band | usable |
|---|---|---|---|
| Hankel DMD | 100% | 100% | 100% |
| latent_linear | 100% | 100% | 100% |
| flow matching run 1 | 52% | 98% | 52% |
| flow matching seed 43 | 92% | 73% | 65% |
| flow matching noise 0.03 | 98% | 98% | 97% |
| U-Net baseline | 77% | 0% | 0% |

Seed 43's bulk flow sits ~0.6 units above the climatology (up to 1.9),
where no real window passes 0.38; the old validation reference hid that,
the validation trajectory's own level being 0.30 above the climatology.
The U-Net's 7% loss of bulk flow is ~46 units. Logged, neither ranked nor
gated (decided at the canonical switch, its numbers then): the band over
the 4 windows covering a rollout (all 4 in it for the stable rollouts:
run 1 97%, seed 43 49%, noise 0.03 75%), the slow-variability ratio (the
std of the bulk flow's 100-step block means within 837-step windows from
step 300, over the real windows': flow matching 1.35-1.54, the real
validation windows 0.76-1.57, so at the top of the real range), and the
energy and enstrophy errors over the first 837 steps, as
`val_monitor.rollout_*`. What it costs: two 3000-step rollouts per
validation, in one call for flow matching: run 1's validation takes 14.2 s
(8.8 s before), ~7 min of a 30-epoch fit, the U-Net's 63 s (37.5 s).

**Energy and enstrophy against the real flow** (2026-12-09). Usable
says a rollout stays bounded (no 100-step block over twice the truth's
largest 100-frame mean) and keeps its bulk flow in the band; it doesn't
say the rollout keeps the real flow's energy. A review of the evaluation
measured how far from it the rollouts run. The climatology now also
records the real energy and enstrophy level, the mean of the training
records' 837-frame window means (0.924 and 27.28), and every rollout
reports its first window's mean over it (`energy_clim_ratio`,
`enstrophy_clim_ratio`) and the largest |mean / level - 1| over its later
covering windows (`energy_later_clim_error`,
`enstrophy_later_clim_error`), pooled as medians like its other scores
(`rollout_*`; at every validation `val_monitor.rollout_*`). The real
flow's own windows stay within 0.993-1.006 of the energy level and
0.977-1.014 of the enstrophy's (the validation record's 0.996-1.000 and
0.999-1.009). The reference checkpoints' rollouts from the 31 starts
(re-run on the GPU in batches, so statistically like the scored ones, not
the same draws):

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
windows spread from 0.94 to 1.18 of it (10th to 90th percentile), where
the real records' windows stay within 0.7%, and run 1's heat up as they
go (its windows' medians 1.02, 1.13, 1.27, 1.36). No band
from the real flow fits that: a few times its 0.7% and 2.3% leaves no
model usable, the incumbent included, so the gate would fail and no
candidate reach the rule's threshold (noise 0.03 at ±5%, 10% and 15% on
every window: 0%, 5% and 24% usable), and a looser one would be set by
the models. A band on one side only would let a rollout that lost 78% of
its enstrophy pass and fail one 15% too energetic. So the scores are
reported, neither ranked nor gated; a relative guardrail on them (a
challenger no more than a margin worse than the incumbent) is for the
switch to a flow-matching incumbent, its numbers then.

The later windows assume more than the first. No record shows the flow
past 1248 frames (they start after the simulation's 400-step spin-up),
and a rollout from frame 80 runs to frame 3080, so they compare the
rollout with a level that may have moved since. Within the records it
holds: the energy level's least-squares trend is -4.8% to +3.6% per 1000
frames, mixed in sign and at most about three standard errors (of
100-frame block means), +0.5% pooled; its mean-flow part declines in every record (the
bulk flow's decline, -0.27% of the energy per 1000 frames). The
enstrophy is noisier, -9% to +13%, 6 of 8 records rising, +2.9% pooled.
Continued to a rollout's end, those trends would move the level by about
+1.5% and +8%, beside later errors of 0.09-0.46 and 0.18-0.78. The first
window is the comparison the records support (from starts after frame
411 it too passes frame 1248, as the drift band's does), so it is
reported apart. And the spread of flow matching's rollouts doesn't rest
on the level at all: from the same steps they disagree with each other by
far more than the records, at the same times since their starts, do.

**Pooled rollouts** (2026-11-27). The final scoring and the gate judged a
model by one start: the forecast from the context's end (its stability,
its drift band against the truth, the relative physics scores, the
median over a generative model's 8 members) and one 3000-step rollout
from there per member. Now every multi-start start is rolled out for
3000 steps on the validation dataset (`evaluation/pooled.py`): a
generative model by its first two scoring seeds per start (members 0 and
1, `evaluation.rollouts.members`; their first leads are two of the
skill's members), a deterministic one once, 62 and 31 rollouts. Each is
judged as early stopping judges its own (stable over all 3000 steps, in
the climatological drift band over its first 837, usable if both) and
scored over its first 837 steps against the validation truth's
statistics over frames 80-916, the same reference for every start (after
~100 steps a forecast is in its own climate): the energy and enstrophy
errors, the divergence ratio, the spatial spectrum distances and, since
2026-12-01, the time spectra of the domain-mean velocity (below). The checks pool them: the
share usable (`usable_rollout_fraction`), and for every other score the
median over the rollouts (`rollout_<name>`), the counts alongside
(`rollouts`, `stable_rollouts`, `in_band_rollouts`, `usable_rollouts`).

Why: one trajectory's scores swing with its own events and draws.
Hankel DMD's energy error is 0.264 from frame 80, the worst of its 31
starts (0.206-0.264, median 0.228), its enstrophy error 0.728 against a
median of 0.685, so the limits frozen on it sat ~0.04 looser than its
typical start, more than the 0.03 margin. A flow-matching model's members
vary more than its starts, so one start's 8-member median carries
noise of the margin's size. And many contexts with seeds of their own
estimate how often a served forecast is broken, across the contexts and
seeds serving faces, where 8 members from one context sample one context.
At a per-rollout survival of 0.9 the share of 62 has a standard error of
~0.04.

| | from the context's end | pooled (median over 31) |
|---|---|---|
| energy error | 0.2635 | 0.2276 |
| enstrophy error | 0.7276 | 0.6854 |
| spectrum x distance | 2.623 | 2.691 |
| spectrum y distance | 2.097 | 2.147 |

(Hankel DMD; all 31 of its rollouts usable.) The gate's relative limits
are re-frozen from the pooled medians plus the same margins, 0.258,
0.715, 2.741 and 2.197 (were 0.294, 0.758, 2.673 and 2.147): the errors
tighten by 0.036 and 0.043, the spectra loosen by 0.07 and 0.05, frame 80
being Hankel DMD's best start for the spectra. The same model and margins
under the scores' new definition, not a loosening to pass a retrain. The
noise-0.03 flow-matching checkpoint has 60 of its 62 rollouts usable (all
62 stable, 60 in the band; medians 0.049, 0.099, 0.79, 0.74). The other
two kept flow-matching checkpoints would fail the gate's 80% on the same
seeds (usable 52% and 65%, measured 2026-11-26, "Usable rollouts").

Reported, not gated: the CRPS to the end of the data, from the rollouts
(`val.rollout_crps`, averaged per lead over the starts whose truth
reaches it, `val.rollout_crps_starts` of them: 31 up to lead 237, one
from lead 818), each rollout's scores (the artifact `rollouts/val.json`)
and their signed offset from the climatology's level
(`<channel>_clim_signed_offset`, whether later starts' bulk flow sits off
the way the records decline), and the domain-mean band against the truth
of the forecast from the context's end (`u_x_mean_offset`, ...,
`val.member_<seed>` for each member): the one like-for-like comparison
with the truth, which gated would judge a model on one start. The gate
reads `metrics.json` alone, so it no longer rolls out or loads the model
(`check_rollout_stability.py` stays, to look at one rollout's blocks).
What it costs: Hankel DMD's validation scoring takes 182 s on the GPU (19
s before), the noise-0.03 model's 377 s (~107 s). The training dataset
gets the skill only.

**Time spectra of the pooled rollouts** (2026-12-01). Each rollout's
first 837 steps also get the oscillation scores of the forecast from the
context's end (`diagnostics.temporal_scores`: the Welch spectra of the
domain-mean `u_x` and `u_y` against the truth's, `u_y`'s period error and
peak power ratio), pooled as medians like the others
(`val.rollout_temporal_u_x_lsd`, `val.rollout_temporal_u_y_lsd`,
`val.rollout_u_y_period_error`, `val.rollout_u_y_peak_power_ratio`), and
reported, not gated. A spectrum is a statistic, not a phase, so the
truth's frames serve every start as for the spatial spectra; the truth's
own domain-mean band (`u_*_mean_offset`) is left out, being a later
start's past. One trajectory's period error is mostly its own draw: the
noise-0.03 model's 62 rollouts span 0.0003-0.48, its forecast from the
context's end 0.27, their median 0.15, the spread a different
realization with perfect dynamics scores (0.15-0.19).

| | Hankel DMD, from the context's end | Hankel DMD, pooled | noise 0.03, from the context's end | noise 0.03, pooled |
|---|---|---|---|---|
| `temporal_u_x_lsd` | 4.31 | 4.40 | 1.14 | 1.13 |
| `temporal_u_y_lsd` | 4.04 | 4.08 | 0.37 | 0.38 |
| `u_y_period_error` | 0.039 | 0.065 | 0.27 | 0.15 |
| `u_y_peak_power_ratio` | 0.17 | 0.29 | 1.03 | 0.89 |

Hankel DMD damps the domain-mean flow (its spectra ~4 decades off),
flow matching keeps the oscillation's power within ~10% at the median.
They need the band's window to be at least Welch's 200-step segments,
which `pooled_rollouts` checks; they add a few seconds to the scoring.

One limit stays: all of this rests on one 917-frame validation
trajectory. The starts use it better, not more: their events are its
events. A second validation dataset would cost a seventh of the training
data and reset every comparison, so it stays out unless finalists turn
out inseparable.

A **generative** model is judged as an ensemble, by the same rule. Its
skill is its ensemble's CRPS. Its pooled rollouts are two per start
(62): a rollout that fails any absolute check is a
broken forecast, served to whoever asks for that context and seed, so a
rollout counts only if it passes them all (usable), and at least 80% of
them must. Were each rollout broken with probability q, 62 would pass 99%
of the time at q = 0.1, 53% at q = 0.2 and 4% at q = 0.3 (a deterministic
model's 31: 97%, 57%, 14%). Its relative guardrails (energy, enstrophy,
spectra, a typical rollout against the incumbent) are the median over the
rollouts, and the reported scores of its forecast from the context's end
the median over its members, so no single trajectory, lucky or blown up,
decides. In training, its usable fraction pools the rollouts of the
validations around its epoch, each validation's drawing new seeds (a
usable sample is as much a lucky draw as a usable epoch): 40 rollouts,
and 0.8 means 32 of them. During training each validation forecasts 4
members for the skill (`evaluation.monitor_members`, the same seeds at
every validation, so epochs differ only by the network, and never the
scored ones; why 4 and why seeds of their own, see "Skill from many
starts"). After training, the gate and the finalists' ranking count its
pooled rollouts, iterative or closed-form. The evaluation writes each
member's own scores of the forecast from the context's end as
`val.member_<seed>` (in MLflow and `metrics.json`), reported.

The mean RMSE over all leads is deliberately not used:
after a few dozen steps every forecast of this chaotic flow has decorrelated,
and from there pointwise error favors whatever sits closest to the mean -- in
the DMD rank sweep it ranks the smoothest, lowest-rank model first. The
mean CRPS, which the rule ranks by, doesn't for an ensemble, but for a
deterministic model it is the mean absolute error and has the same pull
("The mean, not the horizon" above), which the guardrails bound. The
physics scores are **guardrails**, not objectives (optimizing one directly
invites gaming it), judged on the pooled rollouts (above): a candidate
replaces the incumbent only if at least 80% of them are usable (stable
over 3000 steps, no 100-step block over 2x the truth's largest 100-frame
energy or enstrophy mean, and in the climatological drift band) and the
median over its pooled rollouts of the energy and enstrophy errors is no
more than 0.03 worse
and of the x/y spectrum distances no more than 0.05 worse than the
incumbent's. Those tolerances are about the spread a different
realization of the flow scores (energy <1%, enstrophy <3%, spectrum
0.01-0.03, see "Forecast evaluation"), so a candidate isn't rejected for a
difference that is noise. The domain-mean velocity's band is the
climatological one ("Usable rollouts"), its limits the old truth band's
numbers: `u_x_mean_offset` and `u_y_mean_offset` at most 1,
`u_x_mean_std_ratio` and `u_y_mean_std_ratio` at most 2, which the
forecast from the context's end still reports against the truth. Those
limits are absolute, not relative to the incumbent: a limit relative to an
incumbent that damps the domain mean (Hankel DMD: 0.19 and 0.17 on `u_x`,
0.07 and 0.41 on `u_y`) would fail a model with the truth's own
variability. They are in units of the truth's own variability over time,
which is small: its domain-mean `u_x` stays at 1 +- 0.0042 and `u_y` at
0 +- 0.0055 (against per-pixel stds of 0.82 and 0.44), an empirical
property of this flow -- the domain has an inlet and walls and is a slice
of a 3D run, so no conservation law pins them. `u_y`'s fluctuation is the
~25-step oscillation the EDA found; `u_x`'s has no such peak, only a broad
low-frequency bump, so an 837-step time mean of it is noisier. A different
realization scores at most 0.15 and 0.98-1.02 on `u_y`, at most 0.33 and
0.76-0.96 on `u_x` (all 7 train datasets against the validation truth),
so the limits sit 3-7x and 2x above that noise floor. On the scale of the
field they are strict (1 truth std is ~0.5% (`u_x`) and ~1.2% (`u_y`) of
a point's typical velocity, where the energy error tolerates tens of
percent); the truth's band is the scale chosen because a drift beyond it
swamps the oscillation in `u_y`, the one coherent temporal signal
established in this flow, and is a wrong bulk flow in `u_x`. The energy
error sees neither: `u_y`'s mean enters it squared, and the U-Net baseline
loses 7% of its bulk flow (domain-mean `u_x` 0.930, 17 truth stds low)
with an energy error of 1%, the lost mean-flow energy made up by extra
fluctuation energy. Outside the band a forecast carries a spurious net
flow (see [Input noise](models.md#input-noise-2026-10-07)); the limits are one-sided like the stability
check, since a still mean is harmless. The
other oscillation scores are reported but not used to decide: on a single validation realization their noise (period error
0.15-0.19 for perfect dynamics) is as large as the differences between
models so far. The pooled rollouts report them too, as medians over every
start ("Time spectra of the pooled rollouts"), which removes the one
start's draw but not the single realization's spread.

One caveat: validation is a single realization of the flow, so decisions made
on it are noisy. Scoring a different realization with perfect dynamics
against it already gives a `u_y` period error of 0.15-0.19 (see "Forecast
evaluation"), so two models closer than that spread are not reliably
different. For decisions that matter, such as the final architecture,
leave-one-dataset-out cross-validation over the 8 non-test datasets gives a
spread instead of a single number; at one training per fold it is reserved
for the shortlist, not every experiment.

## Forecast evaluation

A surrogate is scored by forecasting a held-out dataset's whole series (917
steps for the validation dataset), so that every model -- one-step
autoregressive, whole-series, or a baseline that ignores its input -- is
scored on the same targets. The selection rule judges it from many starts:
its skill from a forecast every 20 frames ("Skill from many starts"), its
stability and physics on 3000-step rollouts from each ("Pooled
rollouts"); the forecast from the context's end is reported. The code is
in `src/mhd_surrogate/evaluation/`.

**Protocol** (`protocol.py`). The first `context_steps = 80` steps of the
dataset (`configs/data/re16k.yaml`) are context only and are never scored; the
model is scored on steps 80 onward (837 for validation). Eighty is about twice
the longest characteristic oscillation (~40 steps) found in the EDA, so a model
can be given a full period or two of input, and "does more input help?" is a
comparison on identical targets. A model declares how many of the most recent
context steps it reads (`window`, 0 for none); `forecast` hands it exactly
those, and rejects a window longer than the context since it would see scored
targets. The same protocol applies to the test dataset, but that is read only
once, for the final evaluation.

**Metrics** come in two groups, because the flow is chaotic: pointwise error
saturates after some lead time for *any* model, so a low final-step error is
neither achievable nor the only thing worth measuring.

- *Short horizon* (`metrics.py`): RMSE and CRPS per lead time, optionally
  scaled per channel by the training std, and the skill horizon: how many
  steps the CRPS stays under a threshold (0.32), the CRPS of a deterministic
  model being its absolute error (see "Ensembles" below and "How candidates
  are ranked"). The selection rule's is measured from 31 starts, every 20
  frames, its CRPS averaged per lead over them (`multistart_*`, see "Skill
  from many starts"); against a probabilistic climatology and against the
  context's own frames it is also a CRPS skill score, reported (see
  "Against a probabilistic climatology" and "Against the context" below). A
  NaN error counts as over it, so a forecast that blows up
  loses its skill there instead of scoring the whole length.
- *Long horizon* (`diagnostics.py`): does the forecast stay on the attractor?
  Relative error of the time-averaged kinetic energy and enstrophy, the ratio
  of RMS divergence to the true field's (the DNS field is only approximately
  divergence-free on this grid, so the target's own value is the reference, not
  zero), and the log-spectral distance of the x and y spectra. A model that
  regresses toward the mean keeps a modest pointwise error but loses the small
  scales, which these catch. They are computed from per-step quantities the
  forecast is reduced to on the device as it streams (see "On the device"
  below).
- *Stability* (`stability.py`): how long does the forecast stay bounded?
  The forecast is cut into 100-step blocks, and a block fails when its mean
  kinetic energy or enstrophy exceeds 2x the truth's largest mean over 100
  consecutive scored frames (`evaluation.stability` in
  `configs/evaluation/default.yaml`). `stable_steps` is where the first
  failing block starts, and `energy_peak_ratio` / `enstrophy_peak_ratio`
  are the forecast's largest block mean over that reference, i.e. how far
  it strayed. Of the forecast from the context's end they are reported
  (`stable_steps` all 837 steps if no block fails); the rule judges
  3000-step rollouts from every start by the same blocks (their median
  `rollout_stable_steps` and the share usable, see "Usable rollouts" and
  "Pooled rollouts"). The truth's
  own 100-frame means vary by ~4% (energy) and ~14% (enstrophy) on the
  validation dataset, so a 2x excess is a blow-up, not noise. The
  reference is the truth's largest window wherever it starts (since
  2026-12-08), not its largest block counted from its first scored frame.
  Those blocks end in a remainder, 37 frames on the validation dataset (its
  length set by the dataset's, unknown for the test dataset), whose mean
  strays further than a whole block's: it held the validation truth's
  largest, 0.6% (energy) and 5.1% (enstrophy) above any 100 consecutive
  frames'. A validation forecast's peak ratios rose by as much, and the
  window makes no difference to whether a rollout is usable but for one of
  flow matching run 1's 62 pooled rollouts (31 usable, from 32), re-judged
  from the kept checkpoints' logged peak ratios. The pooled rollouts
  record the reference they were judged against (`rollouts/val.json`),
  and the finalists' sensitivity check refuses rollouts judged against
  another (below). The check
  is one-sided: a forecast that damps toward a smooth state is bounded, just
  wrong, and the guardrails below judge that. Its energy and enstrophy are
  reduced on the device with the rest, cheap enough for every validation
  during training.
- *Long horizon, in time* (`diagnostics.temporal_scores`): the spatial scores
  look at each snapshot, so they can't see a forecast that has the right
  structure at every instant but the wrong dynamics. The EDA's most robust
  feature is the coherent ~24-40 step oscillation, a single sharp peak in the
  Welch spectrum of the *domain-averaged* `u_y`, so the temporal scores use the
  domain-averaged velocity: log-spectral distance per channel, the relative
  error of `u_y`'s dominant period (peak refined between the coarse bins by a
  parabola) and the ratio of predicted to true power at that peak (below 1 when
  the oscillation is damped). Welch uses the EDA's 200-step segments, so a
  held-out series gives ~7 of them: noisy, coarse estimates. A forecast with no
  oscillation at all (e.g. persistence, or the mean field) has an undefined
  period (`nan`) and a peak ratio of 0; so does one whose spectrum peaks in
  the lowest bin where the truth's doesn't -- a slow drift, not a period
  (every U-Net's used to read 200 / 25.6 - 1 = 6.806, see [Input noise](models.md#input-noise-2026-10-07)).
  That drift is measured directly: `u_y_mean_offset` is how far the time
  mean of the forecast's domain-mean `u_y` lies from the truth's, and
  `u_y_mean_std_ratio` how much it varies, both in units of the truth's own
  variability over time (~0 and ~1 for a forecast on the truth's statistics);
  `u_x_mean_offset` and `u_x_mean_std_ratio` do the same for the bulk
  streamwise flow. They were guardrails (at most 1 and 2) until
  2026-11-27; now they are reported for the forecast from the context's
  end, the one like-for-like comparison with the truth, and the rollouts'
  bulk flow is judged against the training records' range instead (the
  climatological drift band, see "Usable rollouts"). SPOD would give mode shapes rather than
  a score (it needs mode matching between prediction and truth and an
  eigendecomposition per frequency), so it stays a plotting diagnostic.

**Long rollouts** (`scripts/evaluation/check_rollout_stability.py`). A
surrogate is meant to be rolled out for as long as one likes; the scoring
judges that on its pooled 3000-step rollouts from every start ("Pooled
rollouts"), whose scores give each rollout's stable steps but not where
or how it left the truth's range. This script looks at one start: the
context's end, or any multi-start start (`--start`, a frame; each pooled
rollout's is in `rollouts/val.json`). It rolls a model out for `--steps`
steps (the pooled rollouts' 3000 by default; 1500 until 2026-12-08), one
block at a time (only one block in memory), and prints each block's mean
energy and enstrophy and their ratio to the truth's largest 100-frame
mean -- the selection rule's reference, the same for every start. A
stochastic model is rolled out once per member (`--members`, the
evaluation's 8 by default) by the start's scoring seeds
(`protocol.start_seeds`: 1000k + m for member m of the k-th start, so 0,
1, ... at the context's end), its first two the start's pooled rollouts,
a summary line per member, with the share stable against the 80% of the
pooled rollouts the gate needs usable:

```bash
uv run scripts/evaluation/check_rollout_stability.py --checkpoint models/hankel_dmd/model
uv run --extra gpu scripts/evaluation/check_rollout_stability.py --model-id m-... \
    --start 380 --members 2
uv run --extra gpu scripts/evaluation/check_rollout_stability.py --model-id m-... \
    --steps 5000 --block-steps 500
```

Where it computes a rollout as the scoring did, it reproduces it: Hankel
DMD's from frames 380 and 680 give their recorded peak ratios, and on the
CPU, where a canonical generative model is scored, a generative model's
stream doesn't depend on its block length (flow matching run 1: the same
frames in 32- and 100-step blocks). On the GPU a later run needn't
reproduce a generative model's scored rollout: run 1 from frame 140,
stable for 1300 and 2300 steps in its scoring, held 900 and 1900 here.
The block length isn't why (on the GPU it changes the decoded frames by
~5e-6, not the latents they come from); a chaotic rollout amplifies any
rounding difference between two runs.

The blocks come from `rollout.py`'s `rollout_blocks`, which streams any
forecast too long to hold at once (a served one too). A model with
`predict_blocks` streams the forecast its one `predict` call would make,
so its long rollouts are exactly the forecast it's scored on. The neural
networks carry their window from block to block as they see it, normalized
and padded; (Hankel) DMD carries its mode amplitudes. Any other model is
restarted at every block from the last `window` frames of the forecast so
far, which is the same forecast only if those frames are all of its state; a
restarted stochastic model samples each block with its own seed (the
member's for the first, then one derived from it and the block). Hankel DMD
shows how far off a restart can be: its forecast frames are the newest
blocks of its delay states, whose older blocks needn't be the frames before
(the operator isn't constrained to shift them), so restarting from its own
last frames starts from another state, ~1e-4 of the field's RMS off on the
validation dataset (a rounding error would be ~1e-7). A model whose state is
more than its last frames -- a recurrent or reservoir network's hidden
state, a generative model's random key -- implements `predict_blocks`, or
its long rollouts would quietly be a different forecast from the one it's
scored on. The check reduces each block on the device as it comes
(`rollout_device_blocks`): a JAX model's never leaves it
(`predict_device_blocks`, see "On the device"), any other's is copied
over. The test dataset is refused, like in the forecast videos.

**Ensembles** (`protocol.py`, `ensemble.py`). The deterministic models
so far have one answer per context; a generative surrogate (flow matching,
diffusion) samples one, and its forecast is a distribution. The contract is
ready for it without changing anything for the others: a model with
`stochastic = True` takes `predict(context, n_steps, seed=...)` and returns
its sample for that seed, an ensemble is the samples for seeds 0, 1, ...,
`evaluation.ensemble_size` (8; from the context's end, each start of the
multi-start skill having its own, see "Skill from many starts"), and a
deterministic model is a one-member
ensemble. Every score of a trajectory above -- RMSE, the long-horizon and
temporal scores, stability -- is the median over the members (each one
trajectory, as `predict` gives it; the ensemble *mean* would be smooth and
fail the physics), a member that produced NaN counting as the worst, and
each member's own scores are kept too (`val.member_<seed>`), reported: the
gate's absolute check counts the pooled rollouts from every start instead
(see "Pooled rollouts"). The ensemble adds:

- *CRPS* per lead time (`crps_mean`, `crps_lead_<n>`): E|X - y| - E|X -
  X'|/2 over members X, X' and truth y, per pixel. A proper score -- it is
  minimized by forecasting the true distribution -- so unlike a member's
  own error it doesn't reward collapsing toward the mean. For one member it
  *is* the absolute error, so deterministic and generative models share a
  score, and the skill horizon is measured on it.
- *Spread vs error* (`spread_skill_lead_<n>`, more than one member):
  sqrt((M + 1) / M) times the ensemble's spread over the RMSE of its mean,
  ~1 for a calibrated ensemble of M members (Fortin et al. 2014), below 1
  for an overconfident one; over the multi-start skill's forecasts,
  `multistart_spread_skill_lead_<n>`.

A model can also sample several members per call (`predict_members`;
`evaluation.member_batch`, 1 by default), for a GPU with room to spare --
a bigger cloud GPU, or a small model that leaves this one idle. Member k of
a batch must be the sample for its own seed whatever else is in the batch
(randomness drawn per seed, not split from a shared key), so batching only
changes throughput -- up to float rounding, which GPU kernels can vary with
the batch shape, so the batch size is part of what reproduces an
ensemble's scores. A model without it gets one call per member. The
scoring stays at one, since a member is the one served for its seed only
when sampled alone (see [Latent flow matching](models.md#latent-flow-matching)). The validations during
training don't need the served members, only their scores, so they batch
theirs (`evaluation.monitor_batch`, 128): a flow-matching step of 2
members costs 2.0 ms against 1.2 ms for one, of 32 members 4.7 ms and of
64 4.8 ms (RTX 3060).

The members advance through the forecast together, a block of lead times
at a time (an 837-step member is ~1 GB; the device holds a block of the
members being compared, see "On the device"), and the pairwise terms use
the cycle of members, consecutive pairs plus the one
from the last back to the first, each an independent pair, so they're
unbiased like all M (M - 1) / 2 pairs, with some more variance. Like all
pairs, and unlike the consecutive ones alone, the cycle keeps the CRPS from
going negative: each member is in two pairs, and |X - X'| <= |X - y| +
|X' - y|. With consecutive pairs only, one blown-up member among 8 would
drive the CRPS far below 0 at every lead after it, and a broken ensemble
would look skillful. MLflow gets the per-lead `crps` curve (and `spread`,
`ensemble_mean_rmse` for an ensemble), and the logged pyfunc model takes
`seed` as a parameter next to `n_steps`, so a server can sample an ensemble
one call per seed. How an ensemble is ranked is in "How candidates are
ranked".

**On the device** (2026-11-23). Every forecast is scored where it is
produced: as it streams, a block of lead times at a time
(`protocol.MemberBlocks`, `rollout.rollout_device_blocks`), each block
is reduced on the device to what the scores need -- per step its energy,
enstrophy, RMS divergence and domain-mean velocity and the block's
spectra (`stability.DeviceQuantities`, `diagnostics.DeviceSeriesSummary`),
per lead time the members' errors and pairwise terms
(`metrics.DeviceCrpsAccumulator`, `metrics.DeviceRmse`,
`ensemble.DeviceEnsembleAccumulator`) -- and only those come back; the
scores are computed from them on the host in float64, as before. A JAX
model implements `predict_device_blocks`, so its frames never reach the
host: the U-Net streams its frames on the device, and a latent model
keeps its latents there (2.5 MB for an 837-step member at rank 750,
against ~1 GB of frames) and decodes a block of them when it's read
(`PODCodec.device_decode`). Either way the forecast is the one the
model's `predict` (`predict_members`) call made before, the same samples
bit for bit (only the decoding rounds differently). Other models (Hankel
DMD, the baselines) are scored on their `predict` frames, copied to the
device a block at a time.

It used to be the other way round: a forecast was copied to the host and
scored there in float64 NumPy. A 3000-step flow-matching rollout took
16.5 s of which 3.6 s were the sampling on the GPU (in one call or in
100-step blocks alike, and with or without deterministic ops), 5.1 s
decoding the latents on the host and 5.9 s the float64 energy and
enstrophy; decoded and reduced on the device, those last two take 0.2 s.

The reductions run in float32. Against the float64 NumPy versions, which
stay as the reference the tests compare them with, they agree to ~1e-7
relative on the validation data (energy 1.5e-7, enstrophy 2.5e-7, RMS
divergence 1.3e-7, spectra 3e-7 in log10, on the GPU and on the CPU
alike), with two exceptions handled explicitly. The domain-mean `u_x` is
~1 and varies by ~0.4% over time, which the drift scores measure: one
float32 mean would be off by 5e-5 of that variation, so it is a float32
reference plus a float32 correction summed in float64 (good to ~1e-7 of
that variation).
And a GPU computes a float32 matmul in TF32 by default, whose 10-bit
mantissa put the decoded frames' energy 2e-4 off: the decoding asks for
full float32 (`jax.lax.Precision.HIGHEST`), which agrees with the host's
decoding to ~1e-5 of the field's std. Re-scored this way, with the same
forecasts, the kept checkpoints' scores moved by at most 6.6e-6 relative
(latent_linear; the flow-matching runs, the U-Net and Hankel DMD by at most
2.5e-6), besides drift offsets near zero (~0.001-0.002 truth stds, three
flow-matching members), which moved by ~3e-8 truth stds. The time per
scoring on the validation dataset, main's NumPy scoring against the device
scoring (warm; RTX 3060, deterministic ops), for a flow-matching model of
8 members in the final scoring and 2 in a validation during training:

| | final scoring | validation | 3000-step rollout |
|---|---|---|---|
| Hankel DMD | 33.9 s -> 1.7 s | 6.2 s -> 1.5 s | 13.1 s -> 6.3 s |
| latent_linear | 40.4 s -> 0.7 s | 8.8 s -> 0.4 s | 19.8 s -> 1.0 s |
| U-Net | 41.4 s -> 5.3 s | 10.1 s -> 5.1 s | 27.6 s -> 17.2 s |
| latent flow (run 1) | 184.8 s -> 11.2 s | 15.1 s -> 2.5 s (2.1 s batched) | 21.6 s -> 4.1 s |

What is left is mostly the forecast itself: Hankel DMD's is computed on
the host, the U-Net's forward pass takes 5.7 ms a step, and a latent-flow
member 1.2 ms a step alone (8 network evaluations).

**How big a score is "perfect"?** Scoring a different realization of the same
flow (train datasets 0 and 10 against the validation targets) -- right
dynamics, wrong phase -- bounds what the metrics can resolve: spatial spectrum
distances of 0.01-0.03, energy and enstrophy errors under 3%, divergence ratio
~1, but temporal spectrum distances of ~0.2, a `u_y` period error of 0.15-0.19
and a peak power ratio of 0.95-1.14 (the true validation peak is at period
25.6, with 38% of the `u_y` power). A model's temporal scores are meaningfully
off only when they clearly exceed those values; a period error under ~0.2 is
indistinguishable from simply being a different realization.

**Against a probabilistic climatology** (`reference.py`, 2026-12-02). A
CRPS says how far a forecast is from the truth, not whether that is any
good; for that it needs a reference forecast that knows nothing of the
context. The mean field is one for a point forecast (its CRPS is its
absolute error, 0.64), but a weak one for an ensemble, whose spread term
a point forecast can't earn: an ensemble drawn from the flow's own
distribution scores 0.48. That ensemble, the *probabilistic climatology*,
is the standard reference of the CRPS skill score, CRPSS = 1 - CRPS /
the climatology's CRPS: 1 for a perfect forecast, 0 for one no better than
knowing the flow's statistics, below 0 for a worse one (WeatherBench 2's
reference for ensembles, Rasp et al. 2024; ECMWF's headline ensemble
score is the lead time at which the CRPSS of 850 hPa temperature falls
to 25%). Its members here are every 10th frame of every training
dataset, 714 frames, the same ensemble at every lead and start
(`evaluation.reference.member_stride`). WeatherBench 2 takes the same
date of 30 past years, since the atmosphere has a seasonal cycle; this
flow has none (see [Stationarity check](eda.md#stationarity-check)), so the members need no
aligning, which the training records couldn't give anyway (the shortest
has 907 frames, the validation dataset 917). The field decorrelates
within 6-11 frames, so frames 10 apart are nearly independent draws: with
every 20th frame a validation frame's CRPS moved by at most 0.003. Its
CRPS against every scored validation frame, the fair estimate with every
distinct pair of members (exact from the members sorted, not 714^2
differences), is the `reference_crps` DVC stage's output, from the
training data only; ~5 min.

It averages 0.477 over frames 80-916 (0.439-0.514 per frame), so the
skill threshold 0.32 is a CRPSS of 0.33 on the validation dataset, near
ECMWF's 25%. The scoring reads every forecast against it at the same
frames (`multistart_crpss_mean`, one minus the multi-start curve's mean
over the reference's; `multistart_crpss_lead_<n>`;
`multistart_crpss_horizon`, the leads the curve stays below the
reference's, capped at 237, NaN ending it; per lead `val.multistart_crpss`
and, from the pooled rollouts to the end of the data, `val.rollout_crpss`),
reported, neither ranked nor gated. The re-scored checkpoints, from their
logged curves:

| | `multistart_crpss_mean` | at lead 1 / 10 / 40 / 100 | `multistart_crpss_horizon` | pooled rollouts' curve above 0 up to lead |
|---|---|---|---|---|
| Hankel DMD | 0.027 | 0.68 / 0.32 / 0.14 / 0.01 | 104 | 104 |
| latent_linear | 0.062 | 0.74 / 0.35 / 0.18 / 0.05 | 132 | 132 |
| U-Net baseline | -0.90 | 0.94 / 0.58 / -0.37 / -1.24 | 27 | 27 |
| flow matching run 1 | 0.308 | 0.75 / 0.44 / 0.37 / 0.31 | 237 (the cap) | 645 |
| flow matching seed 43 | 0.277 | 0.75 / 0.43 / 0.37 / 0.27 | 237 | 837 (all) |
| flow matching noise 0.03 | 0.313 | 0.75 / 0.44 / 0.37 / 0.31 | 237 | 830 |

Flow matching stays better than the climatology at every one of the 237
leads, a skill score of ~0.37 at lead 40 and 0.27-0.31 at lead 100, and
its pooled rollouts' curve (which averages ever fewer, earlier starts
past lead 237) stays above it to lead 645-837 of 837. The linear models
fall to it at leads 104 and 132, and their damped forecasts head on
toward the mean field's ~-0.4 (theirs is ~-0.2 by lead 500). The U-Net,
the sharpest at lead 1, is worse than the climatology from lead 27 and
at -1.2 from lead ~100, its bulk flow lost (see [Input noise](models.md#input-noise-2026-10-07)). The two
horizons ask different things: the rule's asks for a CRPS a third below
the climatology's, the skill score's only for any improvement, so Hankel
DMD's damped forecast has 9 leads of the one and 104 of the other. The
Hankel DMD row is the DVC `evaluate` stage's (`metrics.json`); the others
are computed as the scoring computes them from the per-start curves their
evaluate runs of 2026-12-01 logged (Hankel DMD's run gives its stage's
numbers to every digit).

**Against the context** (`reference.py`, 2026-12-02). The climatology is
unconditional, and the validation realization isn't a random draw from
it, so part of a forecast's skill against it can be the realization's own
slow state (its bulk flow's level, say, see "Usable rollouts"), which the
context gives away, rather than dynamics. The *context climatology*
measures the skill beyond that: for each start, an ensemble of the 80
frames of context before it, the same at every lead -- a forecast that
knows the context's statistics but not where the flow goes from there.
Its members are consecutive frames, some 10 independent draws (the field
decorrelates within 6-11 frames), but all 80 are what the forecaster is
given, and the fair estimate treats them as draws like any ensemble's
(with 80 members its correction is 1/79 of the pair term). Averaged over
a frame's elements, both terms of the fair CRPS are mean distances
between two frames, so one matrix of distances between the validation
dataset's frames gives every start's ensemble at every frame: the
`context_reference_crps` DVC stage, ~2.5 min, from the validation dataset
alone, its starts the multi-start rule's. The scores against it are
`multistart_context_crpss_*` and, per lead, `val.multistart_context_crpss`
and `val.rollout_context_crpss`, reported like the climatology's.

Over the multi-start frames it averages 0.422 against the climatology's
0.479, a skill score of +0.12 (+0.08 to +0.14 per start), about the same
at every lead (+0.10 over leads 1-10, +0.12 over leads 100-237): the
latest frame is one member of 80, so the context helps through the
realization's state, not by being close to the next frames. Against it
the skill threshold 0.32 is a skill score of 0.24.

| | `multistart_context_crpss_mean` | at lead 1 / 10 / 40 / 100 | `multistart_context_crpss_horizon` | pooled rollouts' curve above 0 up to lead |
|---|---|---|---|---|
| Hankel DMD | -0.104 | 0.64 / 0.25 / 0.03 / -0.16 | 44 | 44 |
| latent_linear | -0.065 | 0.70 / 0.28 / 0.08 / -0.11 | 68 | 68 |
| U-Net baseline | -1.16 | 0.93 / 0.54 / -0.54 / -1.61 | 23 | 23 |
| flow matching run 1 | 0.215 | 0.71 / 0.38 / 0.29 / 0.19 | 237 (the cap) | 316 |
| flow matching seed 43 | 0.179 | 0.71 / 0.38 / 0.29 / 0.15 | 237 | 377 |
| flow matching noise 0.03 | 0.221 | 0.71 / 0.38 / 0.30 / 0.19 | 237 | 497 |

Flow matching's skill over the 237 leads is mostly dynamics: it stays
better than the context climatology at every one of them, at a skill
score of 0.15-0.19 at lead 100, and keeps 65-71% of its mean skill score
against the climatology (0.18-0.22 of 0.28-0.31). Its long rollouts are
another matter: their pooled curve falls to the context climatology's at
leads 316-497, where against the climatology it held to 645-837, so past
there they know the realization's statistics, not its course. The linear
models fall to the context climatology at leads 44 and 68 instead of 104
and 132: their skill between those leads was the context's state, not
dynamics. The U-Net falls to it at lead 23 instead of 27. The Hankel DMD
row is again the `evaluate` stage's, the others from the logged curves.

### Does the decision survive its numbers?

The rule's numbers were each set by a judgement on the data at hand: the
usable fraction's 0.8, the stability limit of 2 and the drift band's 1
unit. (The skill has none since 2026-12-09: the mean CRPS over every
lead every start reaches; the skill threshold, 0.32, moved to 0.30 and
0.34 until then.) So before a search's winner is promoted, the decision
between its finalists is re-made with each number moved a step either
side, one at a time (`scripts/evaluation/check_sensitivity.py`,
`evaluation/sensitivity.py`; the steps are the evaluation config's
`sensitivity`):

| number | base | neighbours | the step |
|---|---|---|---|
| usable threshold | 0.8 | 0.7, 0.9 | about two standard errors of the pooled share at 0.8 (0.05 for a generative finalist's 62 rollouts, 0.07 for a deterministic one's 31) |
| stability limit | 2 | 1.5, 3 | half and twice the allowed excess over the truth's largest 100-frame mean; no real flow comes near 1.5, blow-ups go far past 3 |
| band offset | 1 | 0.75, 1.25 | about the bulk-flow drift that fails seed 43's rollouts: 32 / 40 / 51 of its 62 usable |

Re-deciding takes no forecast, only logged scores:

- The final scoring's per-start CRPS curves (`multistart/val.json`) give
  the mean CRPS, the same under every variant.
- Each pooled rollout's peak ratio, stable steps and band scores
  (`rollouts/val.json`) re-judge it under another stability limit or
  band.
- The pooled fraction meets another threshold, in the ranking and in the
  gate.

The stability limit's neighbours rest on a measurement. Across the 7
training records and the validation one, about 8,000 frames, no 100
consecutive frames' energy or enstrophy mean exceeds 1.03 times the
validation truth's largest, so a real flow passes even 1.5 with room to
spare. Blow-ups go far past 3 (the U-Net's reach 30 times here). Flow
matching sits in between: half of run 1's rollouts peak above 1.99, and
they aren't blowing up but running hot for 3000 steps.

The check compares finalists' logged rollouts, so they must have been
judged against the same stability reference: each finalist's pooled
rollouts record theirs, and the script refuses finalists whose references
differ, or a run scored before the reference became the truth's largest
100-frame mean (2026-12-08), which records none: its checkpoint needs
re-scoring.

Under another limit, whether a rollout stays stable over all its steps
is exact: its peak ratio is over the whole rollout. How long a failing
one stays stable is only bounded, and with it the median stable steps.
That median ranks only finalists that fail the gate. A finalist that
passes has most of its ranked rollouts usable (the threshold is above a
half), so their median is all 3000 steps, and the winner never rests on
a bound.

The check is conditional on the checkpoints the base rule kept. Early stopping kept
one epoch per run, so a variant can re-rank the finalists but not
re-choose their epochs. Before any variant, the base rule must reproduce
every finalist's logged pooled fraction and mean CRPS, or the script stops: then
its inputs aren't the decision's.

A finalist is a recipe (since 2026-12-09, "Recipes, not checkpoints"
below): an iterative model's seed runs, a closed-form model's one fit. Each of its checkpoints is judged the way the rule ranks
candidates, on what it reads after the final scoring:

1. the usable fraction of its pooled rollouts, the one the gate checks,
   against the threshold;
2. those rollouts' median stable steps;
3. the final scoring's multi-start mean CRPS, lower first. A checkpoint
   short of full stability goes by its median peak ratio instead.

Iterative or closed-form, a checkpoint's pooled rollouts are its own
network's, rolled out from every start by the final scoring. Neither its
training window nor early stopping's guard on an epoch's own rollouts
enters: both estimate, in training, what the pooled rollouts measure. So
among the checkpoints that pass the gate, which all reach the threshold
and stay stable over a median of all 3000 steps, the mean CRPS decides.
Steps 1 and 2 order the checkpoints that fail.

Whether a recipe is promotable follows the seed rule
(`evaluation.finalist_seeds`): all of seeds 0-4 pass the gate; or 4 of
them do, seeds 5-9 are trained, and at least 8 of the 10 pass; 3 of 5 or
fewer is not promotable. A closed-form model's one fit passes or doesn't.
While a recipe at 4 of 5 lacks its extra seeds there is no decision:
its median would move with them. The promotable recipes rank by their
seeds' median mean CRPS, lower first, the others below them by the share
of their seeds that pass, then by the median of their seeds' scores. The
winner is the best-ranked promotable recipe, and it serves its
best-ranked seed that passes the gate.

The base rule decides. Suppose another finalist wins under some
neighbour. Then the finalists are inseparable at the rule's resolution,
and that calls for more evidence (cross-validation over the
realizations), not for the setting that gives the preferred answer. A
decision that holds doesn't make the winner better than its scores, and
the neighbours aren't moved after a result. The same winner serving
another of its seeds under a neighbour is reported, not a flip; a
neighbour that puts a recipe at 4 of 5 without its extra seeds leaves no
winner there, a flip whose evidence is those seeds.

Run on the kept reference checkpoints (2026-12-03), the decision held
under all eight neighbours: latent_linear (horizon 11) over Hankel DMD
(9), the only two that passed the gate. Both stay within 0.93 of the
truth's peak. The three flow-matching checkpoints were trained before the
validations' band scores were logged, so they had no window fraction and
failed that check whatever the setting.

Judged on their pooled rollouts alone (since 2026-12-04, when the window
left the gate), all six are checkable, and the decision holds under all
eight neighbours again (2026-12-04), now with flow matching noise 0.03
the winner (horizon 75; 39 at the 0.30 threshold, 112 at 0.34):

- noise 0.03 passes the 0.8 check under every setting (86% with the 1.5
  stability limit, 94-98% otherwise);
- seed 43 passes only with the 1.25 band (82%), its horizon 68 still
  short of noise 0.03's;
- run 1 passes under none: 52%, 37% at the 1.5 limit, 74% at 3.

Between run 1 and noise 0.03, the threshold alone would flip the order:
77 against 75 leads at 0.32, but 110 against 112 at 0.34. Had both passed
the gate, the check would have called them inseparable. These are
reference checkpoints, not a search's finalists: the result promotes
nothing.

Ranked by the mean CRPS (2026-12-09; re-decided from the logged scores,
since `check_sensitivity.py` now refuses the five runs scored before
2026-12-08), the winner is noise 0.03 under every neighbour again: it
passes under each, and the finalists passing with it have a higher mean
CRPS (seed 43 at the 1.25 band: 0.347 against 0.329; latent_linear and
Hankel DMD: 0.450, 0.467). The flip between run 1 and noise 0.03 is gone
with the threshold; noise 0.03 comes first in 90% of the paired
resamples, so the two would still be close.

**Recipes, not checkpoints** (2026-12-09). Each of those checkpoints is
one training run, and a run is one draw of its recipe. Seeds 42 and 43
of one recipe (run 1 and seed 43) score a mean CRPS of 0.332 and 0.347,
~6 times the paired start bootstrap's sd apart, and 31 and 40 of 62
rollouts usable. Noise 0.03 and run 1 differ only in the input noise, but
the noise changes every training draw after the first, so their gap mixes
the recipe's effect with another seed's. To see how far one recipe's
draws spread, noise 0.03 was retrained with seeds 0-4 (deterministic ops,
each early-stopped on validation under today's rule and scored in full).
The October checkpoints kept their epochs under that month's rule (2
rollouts per validation from one start, the skill horizon, no drift band;
run 1 and seed 43 alike, so their comparison holds), so noise 0.03's
seed-42 run (59 of 62 usable, mean CRPS 0.329) isn't a sixth seed of this
table: its gap to these mixes the seed with the rule.

| seed | kept epoch | window fraction in training | usable (of 62) | mean CRPS [90%] | gate |
|---|---|---|---|---|---|
| 0 | 28 | 1.0 | 61 | 0.343 [0.340, 0.346] | passes |
| 1 | 24 | 0.975 | 62 | 0.337 [0.328, 0.345] | passes |
| 2 | 17 | 0.8 | 61 | 0.339 [0.333, 0.346] | passes |
| 3 | 25 | 1.0 | 62 | 0.337 [0.329, 0.346] | passes |
| 4 | 21 | 0.625 | 12 | 0.329 [0.320, 0.338] | fails (50 rollouts blow up, peak ratio median 30) |

The most skilful seed is the one that blows up: judged by one checkpoint,
the recipe would have been unusable (seed 4) or usable with a mean CRPS
anywhere from 0.337 to 0.343, depending on the seed. Training saw it coming: no window of seed 4's reached the
threshold (its validations' own rollouts swing between 0 and 8 of 8
stable from one epoch to the next). Among the passing seeds the skill
differs by about the start noise (paired, seeds 1 and 3 come first in
49% and 51% of the resamples, seed 0 is behind seed 1 in 93%); with seed
4, seeds' mean CRPS spread by 0.005 (sd), and seed 4 ahead of the others
in 95-100%.

So the finalists are recipes, judged by their seeds (the ones the test
evaluation scores). Five seeds can't tell a recipe that passes the gate
95% of the time from one that passes 60%: 4 passes in 5 leave anything
from 0.34 to 0.99 in a 90% interval. The seed rule
(`evaluation.finalist_seeds`) trains more seeds only where that matters:
all of seeds 0-4 passing promotes a recipe, 3 or fewer don't, and at 4
seeds 5-9 are trained and 8 of the 10 must pass. How often each rule
promotes a recipe whose seeds pass with probability p:

| rule | p = 0.6 | p = 0.8 | p = 0.95 | seeds trained |
|---|---|---|---|---|
| 4 of 5 | 34% | 74% | 98% | 5 |
| 5 of 5 | 8% | 33% | 77% | 5 |
| 5 of 5, or 4 of 5 and 8 of 10 (the rule) | 17% | 63% | 97% | 6-7 on average |

A recipe whose retrains fail the gate 2 times in 5 is promoted half as
often as with 4 of 5 alone, and one passing 95% of the time still almost
always.

The rule came out of a mistake (2026-12-09, replaced 2026-12-14). It was
first 4 of 5, with the passing share a sensitivity knob whose neighbours,
3 and 5 of 5, were set before the seeds above were trained. On them the
5-of-5 neighbour flipped the decision to Hankel DMD, and the knob was
then dropped, for a reason true of every recipe at 4 of 5 (it flips
under 5 of 5 whatever its seeds) but after seeing it flip: the move the
check forbids. The extra seeds replace both, fixed before any search used
them: a recipe at the line gets the evidence a flip would call for. While
a recipe needs them there is no decision, since its median would move
with them.

The median over the seeds (0.337 for noise 0.03's five) is what a retrain
can expect; the median of five is known to about 0.003, so recipes whose
medians differ by less than ~0.008 are close. The served seed is the best
passing one on validation: the choice between passing seeds rests mostly
on start noise, costs nothing, and the test evaluation lists every seed
beside it. Its own score is the best of the passing seeds', below a
typical draw, which is why an iterative incumbent's skill limit is the
recipe's median plus twice the seeds' sd (0.347 for noise 0.03's five),
not the served seed's score plus a margin. The start bootstrap
(`compare_multistart.py`) compares networks, epochs or seeds, never
recipes.

Re-decided at the recipe level (`check_sensitivity.py --finalist
noise003=<five runs> --finalist hankel_dmd=<run>`), there is no decision
yet: noise 0.03 is at 4 of 5 under the base rule and every neighbour (no
seed's verdict changes: the four passing seeds stay at 0.90 or above,
seed 4 at 0.21 or below), so it needs seeds 5-9 before it could replace
Hankel DMD. These are reference runs, not a search's finalists: the
result promotes nothing either way.

### Relation to the literature

No published protocol fits this project whole. Benchmarks score
forecasts; none says how to early-stop, rank a search's trials or decide
whether a generative surrogate whose forecasts must stay usable for 3000
steps may replace the served one, and half of the scheme is that. The
one with MHD data, The Well (Ohana et al. 2024), averages a pointwise
error (VRMSE) over rollout steps 6-30, the kind of score that saturates
on a chaotic flow and then favors a forecast smoothed toward the mean
(see "How candidates are ranked"). The fields that do fit are weather
forecast verification and machine learning for chaotic systems, and most
of the pieces are their standard methods under the names this README
grew them with:

| here | standard name |
|---|---|
| CRPS with an unbiased pair term (the cycle of members; every pair for the climatology) | the fair CRPS (Gneiting & Raftery 2007; Ferro 2014), WeatherBench 2's estimator |
| spread vs error, with sqrt((M + 1) / M) | spread-skill ratio (Fortin et al. 2014) |
| skill from many starts, every 20 frames | rolling-origin evaluation (Tashman 2000); WeatherBench 2 scores a year of start times |
| mean CRPS over the 237 leads, ranked | an average over lead times, as The Well averages its VRMSE over steps 6-30, but of a proper score |
| skill horizon: the leads the CRPS stays at or below 0.32, reported | ECMWF's headline score, the lead time at which the CRPSS of 850 hPa temperature falls to 25%; valid prediction time (Vlachas et al. 2020: an error threshold of 0.5, over 100 initial conditions) |
| CRPS skill score against every 10th training frame | CRPSS against a probabilistic climatology (WeatherBench 2: the same date of 30 past years) |
| energy, enstrophy and spectrum distances | physical-consistency checks; WeatherBench 2 uses spectra to expose blurring |
| usable 3000-step rollouts, climatological drift band | long-run stability and bias of the long-term mean, as climate emulators are judged (ACE, Watt-Meyer et al. 2023) |
| bootstrap interval over the starts | circular block bootstrap (Künsch 1989; Politis & Romano 1992) |
| decide on validation, read test once, report every seed | selection bias in model evaluation (Cawley & Talbot 2010); variance in ML benchmarks (Bouthillier et al. 2021) |
| the gate against the incumbent, with margins | a champion/challenger comparison with non-inferiority margins |
| cross-validation over the realizations, in reserve | grouped cross-validation (Roberts et al. 2017) |
| the decision re-made with each of the rule's numbers moved a step | a sensitivity (multiverse) analysis of the analyst's choices (Steegen et al. 2016) |

Where it departs from them, and why:

- **One order, not a table.** A benchmark reports its scores side by
  side; early stopping and a search need one order, so the rule is
  lexicographic (`selection_score`): the usable fraction against 0.8,
  the stable steps, then skill. A constraint first and an objective after
  is common. Judging an epoch by the pooled rollouts of the 5 validations
  around it, and demoting one whose own rollouts fall short, is this
  project's own, the fix for the measured problem that a run's best epoch
  is the best of many draws ("How candidates are ranked").
- **A mean over the leads, not a horizon, ranks.** A horizon is the
  headline score of weather and chaotic-system forecasting, and it is
  reported here, but on flow matching's flat curves it separates
  candidates 3-5 times less clearly than the CRPS averaged over the
  leads, and it misses every lead after it ("The mean, not the horizon",
  2026-12-09). Averaged over the leads, the CRPS stays proper for an
  ensemble; for a deterministic model it is the mean absolute error, with
  the pull toward a smoothed forecast that The Well's averaged VRMSE has,
  which the guardrails bound. No threshold is left in the ranking.
- **An absolute threshold, not a skill score, for the horizon.** It
  counts the leads the CRPS stays at or below 0.32 training stds, as
  valid prediction time counts them under an error threshold; ECMWF's
  counts them on the skill score. On the validation dataset the two read
  alike (0.32 is a CRPSS of 0.33, above), and the threshold predates the
  reference, so the skill score is reported beside it. Published
  thresholds are no less arbitrary (ECMWF's 25%; valid prediction time
  at 0.4, 0.5 or 0.9; PDE-Refiner's correlation time at 0.8 or 0.9,
  Lippe et al. 2023); this one was set as half the mean field's CRPS
  from one start and is kept as a skill score of a third, and the
  guardrails' margins are the spread a different realization scores.
- **The CRPS, not a pointwise error.** Valid prediction time uses a
  normalized RMSE and The Well a VRMSE; once the phase is lost both favor
  a forecast smoothed toward the mean, which is why the skill moved to
  the CRPS (2026-10-27, "How candidates are ranked").
- **Stability before skill, over 3000 steps.** Short-horizon benchmarks
  can't see a blow-up after their last step, and climate emulators are
  judged on long runs, not on short-lead skill. A served forecast is
  rolled out for as long as it's asked for, so both are judged, the long
  run first.
- **A drift band from the training records, not the truth.** Long-run
  bias is usually judged against the truth's statistics; the validation
  truth covers 837 frames, through which its bulk flow declines, so a
  later start's rollout would be judged against frames it doesn't cover
  ("Usable rollouts").
- **An unconditional climatology** (above): this flow has no seasonal
  cycle to align the members by.
- **One validation realization.** Vlachas et al. use 100 initial
  conditions and WeatherBench 2 a year of start times; the 31 starts here
  share one 917-frame trajectory's events. That is the largest gap, one
  of sample size rather than of metrics. Cross-validation over the
  realizations is the remedy, kept for finalists the rule can't tell
  apart (the sensitivity check above says when), at one training per
  fold.

One criticism from that literature applies here. The rule grew pull
request by pull request (#95 to #112), each change a response to what
some model did on the same validation trajectory. Every change was
tested and the test dataset was never read, so the test scores stay
unbiased by it, but it is the kind of researcher degree of freedom that
McGreivy & Hakim (2024) name, with weak baselines, as behind
overoptimistic results in machine learning for fluid PDEs: of the 76
papers they found claiming to beat a standard numerical method, 60
compared against a weak one. The baselines here are strong on purpose: a closed-form
Hankel DMD stays canonical until a learned model passes its gate, the
probabilistic climatology is what an ensemble has to beat, and the
context climatology what its dynamics have to add to the context.
The rule's numbers are the other half: the sensitivity check re-makes a
search's decision with each of them moved a step, so a winner that owes
its place to where a line was drawn shows up before it's promoted.

References: Bouthillier et al. (2021), *Accounting for variance in
machine learning benchmarks*, MLSys; Cawley & Talbot (2010), *On
over-fitting in model selection and subsequent selection bias in
performance evaluation*, JMLR; Ferro (2014), *Fair scores for ensemble
forecasts*, QJRMS; Fortin et al. (2014), *Why should ensemble spread
match the RMSE of the ensemble mean?*, J. Hydrometeorology; Gneiting &
Raftery (2007), *Strictly proper scoring rules, prediction, and
estimation*, JASA; Künsch (1989), *The jackknife and the bootstrap for
general stationary observations*, Ann. Statist.; Lippe et al. (2023),
[PDE-Refiner](https://arxiv.org/abs/2308.05732); McGreivy & Hakim (2024),
[*Weak baselines and reporting biases lead to overoptimism in machine
learning for fluid-related partial differential
equations*](https://arxiv.org/abs/2407.07218), Nature Machine
Intelligence; Ohana et al. (2024), [The
Well](https://arxiv.org/abs/2412.00568); Politis & Romano (1992), *A
circular block-resampling procedure for stationary data*; Rasp et al.
(2024), [WeatherBench 2](https://arxiv.org/abs/2308.15560); Roberts et
al. (2017), *Cross-validation strategies for data with temporal,
spatial, hierarchical, or phylogenetic structure*, Ecography; Steegen et
al. (2016), *Increasing transparency through a multiverse analysis*,
Perspectives on Psychological Science; Tashman
(2000), *Out-of-sample tests of forecasting accuracy: an analysis and
review*, Int. J. Forecasting; Vlachas et al. (2020),
[arXiv:1910.05266](https://arxiv.org/abs/1910.05266); Watt-Meyer et al.
(2023), [ACE](https://arxiv.org/abs/2310.02074); ECMWF's headline scores,
[ecmwf.int/node/37615](https://www.ecmwf.int/node/37615).
