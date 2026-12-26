# CLAUDE.md

Guidance for Claude Code when working in this repository.

## Project goal

This is a portfolio project to demonstrate MLOps skills, not a project sized
to only what the data strictly requires. When choosing between a minimal
solution and a more "proper"/industry-standard MLOps tool or practice
(orchestration, experiment tracking, CI/CD, containerization, distributed
compute, etc.), prefer the latter even if it's arguably overkill for the
current data size or team of one — as long as it's implemented correctly and
its purpose is explained, not just bolted on for a résumé keyword. This
doesn't override writing correct, working code, or the testing/logging
conventions below; it shifts which tools are worth reaching for at all.

## Layout

- Organize code by pipeline stage. Under `src/mhd_surrogate/` the
  subpackages are `data/`, `analysis/`, `models/`, `training/`,
  `evaluation/`, `serving/` and `utils/`; under `scripts/` the subdirectories are
  `data/`, `analysis/`, `viz/`, `training/`, `evaluation/` and `serving/`. Put new code in the one
  matching its stage rather than at the top level of `src/mhd_surrogate/` or
  `scripts/`, and add a new subpackage/subdirectory only when a genuinely new
  stage appears.
- Mirror that structure in `tests/` (`tests/data/`, `tests/analysis/`, ...).
  The test directories have no `__init__.py`, so a test module's basename
  must be unique across `tests/` (`tests/serving/test_serving_metrics.py`,
  not a second `test_metrics.py`).
- The Kubernetes side lives in `deploy/`: `kind/` (the local cluster),
  `k8s/` (Kustomize base, overlays and the service's own monitoring and
  smoke-check pieces), `argocd/` (Argo CD's installation and Applications).
- Hydra configs live in the `configs/` tree (`config.yaml` plus its groups).
  Plain-YAML configs read directly by the data/analysis scripts live in
  `configs/analysis/`; don't put them inside a Hydra group directory, where
  Hydra would treat them as group options.
- Scripts are run from the repo root and use paths relative to it. When
  moving files, update the things coupled to the layout: imports, Hydra's
  `config_path` (relative to the script), `parallel.SCRIPTS_DIR`-relative
  job paths, `tests/conftest.py`, and path references in the docs.
- See the README's "Project layout" section for the full tree.
- `README.md` is the overview: status, the list of documents, setup and
  layout. The design record lives in `docs/`, one document per topic
  (`data`, `eda`, `evaluation`, `training`, `models`, `serving`,
  `infrastructure`). A decision's rationale goes in its topic's document,
  and a reference to a section of another document is a link.

## Data analysis

The selection rule is stated once, in `docs/evaluation.md`'s "The
selection rule"; the reasons and measurements behind each part follow it
there. What code and decisions must respect:

- The rule is frozen since 2026-12-23 (the pull request with the
  flow-matching search's config) until the test read: only a bug that makes
  a score wrong changes it. What the rule itself prescribes goes on, such
  as the limits a switch freezes. Any other idea or finding is reported and
  waits for a later search.
- The split is at the dataset level (`configs/data/re16k.yaml`): 7
  datasets for training and 1 for validation, each used in full, and 1
  (`re16k_t400_5`) as the final held-out test set. `re16k_t400_5` must
  never be read by any script, for any purpose, including this project's
  own analysis suite -- it's excluded from `configs/analysis/split.yaml`'s
  `datasets` list for exactly this reason; don't add it back.
- Every decision is made on the validation dataset: hyperparameters, early
  stopping, and comparisons between models (architecture, window length,
  ...), since choosing between models is tuning too.
- The test dataset is read once, at the end, by one evaluation of the
  frozen finalists (baselines included), trained on the training datasets
  only and fixed in advance: a closed-form one as fit, an iterative one as
  its recipe's seeds 0-4, each early-stopped on validation, the served
  checkpoint among them. For an iterative finalist it reports the share of
  its seeds whose pooled rollouts pass the gate's usable check on test and
  each score's median over them, every seed's test scores beside its
  validation ones, none picked. It answers two questions fixed in advance:
  at least 80% of the served checkpoint's pooled rollouts usable, and its
  recipe's median mean CRPS over the seeds that passed on validation below
  the replaced model's by more than 0.005. A failed test is reported and
  changes nothing, no rollback either: nothing is changed or chosen after
  seeing test scores. There is no train + val refit (dropped 2026-12-04): the
  served model must be the one the gate judged on validation.
- The test evaluation applies the validation protocol unchanged: its
  starts by the rule (the rule, not a list of frames, defines them, so the
  test dataset gets its own without being read before), the same pooled
  rollouts, stability judged against
  the test truth's own scored frames, the climatology and the scoring
  units (the training std) from the DVC pipeline's training datasets, and
  the CRPS skill scores against references computed then on the test
  dataset (the same training members against the test truth, each test
  start's own context). Only its noise seeds are its own
  (`final_evaluation.TEST_SEED_OFFSET`): the canonical network forgets its
  start, so with validation's seeds it would nearly repeat its validation
  rollouts. The test dataset's length isn't documented and
  must not be read to plan it (the retired split's manifest, in the git
  history, has it: don't use it).
- The test evaluation is `scripts/evaluation/evaluate_finalists.py` with
  the frozen finalists' `configs/finalists/` file; nothing else reads
  `re16k_t400_5`. It refuses that dataset unless the file says `frozen:
  true`, everything is committed, `report_dir` has no report and no
  earlier read in the MLflow store (deleted runs and experiments included)
  finished or opened it for other finalists (`finalists_sha256`): a read
  that stopped is repeated with the same finalists only. Don't loosen a
  guard or delete a report or a run to get past it. Any other dataset is a
  dry run, which fails unless the finalists' logged scores come out again.
  A change to what the final scoring or the script does is dry-run on a
  stand-in (validation, `re16k_t400_0`) before the read, to a smoke
  experiment. It also saves three forecasts and the truth as fields
  (`forecasts.zarr`), for pictures and videos only: nothing is scored,
  chosen or trained from them.
- The rule in short: candidates rank first by the usable fraction of
  their 3000-step rollouts against 0.8 (usable: stable over all 3000
  steps, `evaluation/usable.py`, and over their first 837 in the
  climatological drift band, `data/climatology.py`, a DVC output from the
  training datasets only), then, of those reaching it, by whether they are
  within the gate's and the challenger condition's limits (below), then by
  those rollouts' median stable steps, then a stable candidate by its
  multi-start mean CRPS (`multistart_crps_mean`, lower first;
  `evaluation.multistart`, `protocol.skill_starts`), an unstable one by
  its peak ratio. `evaluation.metrics.selection_score` is the rule as one
  number, at every level the rule ranks (an epoch, a trial, a seed); the
  choice between finalists requires the limits and adds the seed rule and
  the CRPS margin (below).
- During training each validation rolls out 8 times with new seeds
  (`evaluation.rollouts`, `protocol.rollout_seed`) and is judged with the
  rollouts of the validations nearest its epoch pooled
  (`evaluation/selection.py`'s `RunSelection`), since a run's best
  validation is the best of many draws; an epoch whose own rollouts fall
  short of the threshold doesn't count as reaching it
  (`metrics.usable_fraction_bonus`). The window's pooled medians are held
  to the gate's and the challenger condition's upper limits on pooled
  rollout scores, all but the spectra's, which a validation doesn't score
  (`selection.monitored_limits`): the train stage's params include them.
- A generative model is judged as an ensemble: 8 members per start when
  scored, 4 at each validation, each start's members with seeds of their
  own and a validation's never the scored ones (`protocol.start_seeds`): a
  seed shared by the starts replays one noise sequence from each, and
  members early stopping chose an epoch on would flatter it if scored
  again.
- The final scoring and the gate judge a model's pooled rollouts
  (`evaluation/pooled.py`): every multi-start start rolled out for 3000
  steps on the validation dataset (62 rollouts for a generative model, 31
  for a deterministic one), not the forecast from the context's end, whose
  scores keep their old names (`crps_skill_horizon`, ...) and are
  reported.
- Reported, neither ranked nor gated: the skill horizon, the CRPS skill
  scores against the probabilistic and (beyond the challenger condition's
  mean, below) the context climatology (`evaluation/reference.py`; the
  `reference_crps` and `context_reference_crps` DVC stages), the
  spread-skill ratio, the rollouts' energy and enstrophy against the real
  flow's level (beyond the challenger condition's medians, below), their
  time spectra, the domain-mean band against the validation truth, and
  the drift band over a rollout's later windows and the slow-variability
  ratio (`usable.py`'s `windows_in_band`, `<channel>_slow_std_ratio`; not
  gated at a switch either, since the bulk flow declines through every
  record: revisited only if a record longer than a rollout shows whether
  the decline goes on).
  The mean RMSE is not a selection metric: it rewards forecasts smoothed
  toward the mean. The mean CRPS doesn't for an
  ensemble, but a deterministic model's is its absolute error, which does
  once the phase is lost; the physics guardrails bound it. Making a
  reported score ranked or gated is a change to the rule.
- The gate (`evaluation/gate.py`, on `metrics.json` alone): a candidate
  replaces the incumbent only if at least 80% of its pooled rollouts are
  usable (absolute; a rollout that blows up or drifts is a broken
  forecast, whichever check it fails; the training window isn't gated)
  and the median over them of the energy and enstrophy errors and of the
  spectrum distances is within its relative limit. An iterative canonical
  model's multi-start mean CRPS has a relative limit too (a closed-form
  one's has none).
- When a model becomes canonical, the DVC `gate` stage's limits
  (`configs/evaluation/default.yaml`, `gate.max_scores` and
  `gate.min_scores`) are frozen from its recipe: a relative one is the
  median over its seeds that pass plus the larger of the margin (0.03 on
  the errors, 0.05 on the distances, 0.005 on the CRPS) and three standard
  deviations over those seeds (`evaluation.gate_freeze`; never the served
  seed's own score), so that every one of them passes it in the next
  decision; a closed-form model's is its one fit's score plus the margin.
  The challenger condition's limits (below) move into the gate unchanged,
  leaving `evaluation.challenger` empty. `check_sensitivity.py` prints
  them all for a winning challenger: copy them, don't work them out by
  hand. It also prints each beside the one it replaces: a relative limit
  can come out looser (a recipe whose seeds spread more) and isn't capped,
  and the promotion's pull request names every one that did. They change
  only with the next switch or when what a score measures changes
  (re-frozen from the same model's scores under the new definition), never
  to match a retrain: a new draw of the recipe that fails the gate leaves
  the deployed model in place and is answered by seeds 0-4 and the seed
  rule (below), not by looser limits or by retrying until it passes. The
  same pull request promotes and pins the model (see "Serving and
  deployment").
- The challenger condition: since the switch to flow matching (2026-12-25)
  its limits are the gate's, for the canonical model as for a candidate,
  and `evaluation.challenger` is empty. A seed passes only if the median
  over its pooled rollouts of the energy and enstrophy errors in their later
  windows against the real flow's level (`rollout_<quantity>_later_clim_error`)
  is at most 0.118 and 0.234 (flow matching noise 0.03's passing seeds' median
  plus 0.03), the median over them of each channel's largest bulk-flow offset
  over the windows covering a rollout (`rollout_<channel>_largest_clim_offset`)
  is at most 5 units (from the real records, above any continuation of the bulk
  flow's decline through them), and its multi-start skill score against the
  context climatology (`multistart_context_crpss_mean`) is at least 0.02 (three
  standard deviations of a forecast replaying its context frames, 0 in
  expectation). Frozen before the search so that its winner didn't set its own
  bar, and changed, like the gate's limits, only when what a score measures
  changes. No closed-form model meets them, decaying like Hankel DMD (0.298,
  0.776, 0.05 and -0.104), which was exempt as the incumbent. The incumbent is
  a finalist in every decision (`check_sensitivity.py`'s required
  `--incumbent`): its CRPS is the skill a challenger has to beat, the gate's
  limit on it being looser.
- A search's trials (`training/tuning.py`) are ranked by their final
  scoring, never by their best validation, a trial that fails the gate or
  the challenger condition below every one that passes, and a search that
  picks finalists doesn't prune on validation scores (`search.pruning:
  null`): before a network is stable they say little about where it ends.
  A search that prunes (ASHA) is exploratory and picks no finalists. Of
  the trials that pass the gate and the challenger condition, the 3 with
  the lowest mean CRPS become finalists (`evaluation.finalist_trials`);
  only if none of their recipes ends up promotable, the next 3 do, once.
  The flow-matching search comes before any switch, and flow matching
  noise 0.03, trained with seeds 0-4 before it, is a finalist in its
  decision too (it doesn't count towards calling for the next 3). One seed
  per trial, its own (`tuning.trial_seed`), which isn't one of a finalist's:
  the trial's own run is never counted among its recipe's seeds.
- A finalist is a recipe, not a checkpoint: an iterative model's seeds
  0-4, a closed-form model's one fit. Each seed is judged on its pooled
  rollouts (its network's own; no training window, no guard on an epoch's
  own rollouts) and against the gate and, a challenger's, the challenger
  condition ("pass" below means both). The seed rule
  (`evaluation.finalist_seeds`, `evaluation/sensitivity.py`'s `SeedRule`):
  a recipe is promotable if at least 3 of its 5 seeds pass. No more than
  that, since the switch deploys the served seed's own network, not
  another draw. A recipe's skill is the median mean CRPS of its seeds that
  pass (a failing seed is never served). The promotable recipes rank by
  it, except that those within `evaluation.finalist_ties.crps_margin`
  (0.005, two standard errors of the difference between two 5-seed
  medians) of the best are tied. A tied recipe whose median strict
  fraction over its passing seeds (pooled rollouts usable under a
  stability limit of 1.5) lies `strict_min_gap` (0.08, 5 of 62 rollouts)
  or more below the highest ranks below the others, which rank with the
  incumbent first, then by the skill: a tie-break acts only on a
  difference beyond its own noise, and the share of seeds that pass
  doesn't break ties. The winner serves, of its passing seeds not 0.08
  behind the best of them on the strict fraction, the one with the lowest
  CRPS: reliability first, whatever the lead in CRPS. The start bootstrap
  (`evaluation/bootstrap.py`, `compare_multistart.py`) compares networks,
  never recipes. A challenger's seeds are trained with
  `jax.deterministic_ops=true` in one uninterrupted run, so that the
  served one can be retrained bit for bit (`check_sensitivity.py` refuses
  another, `finalists.check_reproducible`: train it again).
- Before a search's winner is promoted, the decision between its
  finalists is re-made with each of the rule's numbers (usable threshold,
  stability limit, band offset, CRPS margin) moved to its neighbours in
  `configs/evaluation/default.yaml`'s `sensitivity`, one at a time
  (`scripts/evaluation/check_sensitivity.py`, from logged scores only;
  each validation logs its rollouts' band scores, `selection_scores`, so a
  run's windows can be re-judged). The base rule decides. If another
  finalist wins under any neighbour, the finalists are inseparable at the
  rule's resolution, and the promotion's pull request records the flip. It
  isn't answered by the setting that gives the preferred winner, by more
  seeds or by cross-validation over the realizations, and the neighbours
  aren't moved after a result. Another seed of the winner served under a
  neighbour is reported.
- `scripts/analysis/*.py` scripts read `configs/analysis/split.yaml` (via
  `--config`) and analyze each configured dataset's full recorded length
  (`arr.shape[0]`): datasets are held out whole, so no region within a
  dataset needs bounding. When adding a new check script, follow the same
  pattern: `zarr_store`/`datasets` from the config, `filter_datasets` for
  `--dataset`.
- See `docs/evaluation.md` for the full rationale, and `docs/eda.md`'s
  "Earlier: a per-dataset time split" for the trailing split the
  dataset-level one replaced and why.

## Data versioning

- The raw `.npy` files are versioned with DVC (`data/raw.dvc`); the
  pipeline is `dvc.yaml`, run with `uv run dvc repro`: the zarr store, the
  normalization stats, the climatology and the two reference CRPSs, then
  the canonical model's `train` (the checkpoint), `evaluate`
  (`metrics.json`), `gate` and `serve_parity` stages (`docs/data.md`,
  "Training and evaluation stages"). Don't
  rebuild the zarr, the stats or the canonical model by running the scripts
  by hand and leave `dvc.lock` out of date: a new pipeline step or
  dependency goes in `dvc.yaml`, and `dvc.lock` is committed with the change
  that produced it (`tests/data/test_dvc_lock.py` fails CI when a stage's
  code or params changed without the re-run, when a stage ran on another
  version of an upstream output -- e.g. a failed `gate` after `train` and
  `evaluate` relocked -- or when the committed gate verdict isn't a
  pass). Exploration (sweeps, other models) stays in Hydra/MLflow, not
  `dvc exp`.
- The zarr store stays `cache: false` (a regenerable ~9 GB derivative, not
  stored in DVC's cache or the remote). The raw data, small outputs like the
  stats file, and the canonical model's checkpoint are cached and pushed.
- The test dataset rule applies to the pipeline too: no stage may read
  `re16k_t400_5`, `compute_stats` and `compute_climatology` read
  `train_datasets` only, `reference_crps` those and the validation
  dataset, and `context_reference_crps` the validation dataset. DVC moving
  the raw directory's bytes (it includes that file) and `convert_to_zarr`
  copying them into the store are versioning, not reading.
- Training entry points log the data version they were started against
  (`data_provenance`'s `dvc.lock` hashes as MLflow params, plus `dvc.lock`
  and the stats file as artifacts), as `train.py` does. They don't verify it
  against disk: staying in sync is the workflow's job (`dvc repro`), and an
  in-script check was deliberately dropped (`docs/data.md`, "Provenance in
  MLflow").
- Once a sweep's winner is selected, prune the losing runs' checkpoints (each
  run stores ~1-2 GB twice: its MLflow logged model and the Hydra output's
  `model/` directory). Delete the logged model
  (`MlflowClient.delete_logged_model`, then its artifact directory) and the
  `model/` directory, and tag the run `checkpoint_pruned`; keep the run
  record itself (params, metrics, log, small artifacts) -- the sweep tables
  in `docs/models.md` and later comparisons rely on it. The same goes for a
  Ray Tune search's trials (`scripts/training/tune.py`), the finalists' too
  once their recipes' seeds are trained, since a trial's own network is
  never served or tested: prune the ones that became neither finalists nor
  the next three before training the seeds. A scored trial has
  deleted its local `model/` and `training_state/` itself, so only its logged
  model is left, its codec a hard link to the logged codec's own file
  (`tuning.share_codec`; pruning it frees the network alone, and a file in
  the store is never edited in place); one that ended before that still has
  them. Trials ASHA
  stopped have no logged model; they're already KILLED and tagged `pruned`,
  which is distinct from `checkpoint_pruned`. The same goes for a trial the
  search's time budget (`search.time_budget_s`) stopped, tagged `time_budget`
  instead: it was cut short, not judged worse. A finalist's seed runs, which
  the test evaluation scores, keep their checkpoints until it has run.
- Codecs aren't pruned by reconstruction scores alone (the latent models
  choose between them). Once no latent model will train on a codec any
  more, its checkpoint may go, since latent checkpoints carry a copy, but
  its run record stays: latent runs' `model.codec` param points to it. The
  canonical model's codec stays as long as that model is canonical: its
  folder in `mlruns/` is a dep of the `train` stage.
- Never use `mlflow gc`, not even with `--run-ids`: besides the given runs,
  it permanently purges every deleted logged model in the store (including
  the pruned ones' records). To delete a run outright, delete its logged
  model as above, then `MlflowClient.delete_run` (a soft delete) and remove
  its artifact directory. A soft delete doesn't unlink the metrics a run
  logged to another run's logged model (an evaluate run's `model_id=`
  metrics stay on the trained model, attributed to the deleted run, and
  MLflow has no API to remove them), so say so before deleting such a run.
- Smoke runs (checking that code works, not producing results) log to a
  dated experiment, `mlflow.experiment_name=smoke-tests-<YYYY-MM-DD>`, not
  the main `mhd-surrogate` one. Delete them as above once the change is
  verified. A deleted experiment's name stays reserved (MLflow only
  soft-deletes it), hence the date.
- Wall-clock timings (`fit_seconds`, `eval_seconds`,
  `forecast_seconds_per_frame`, ...) are MLflow metrics only, never in a DVC
  stage's metrics/outputs (e.g. `Evaluation.scores`, which becomes
  `metrics.json`): they differ run to run, and DVC outputs must reproduce
  byte-identically.
- A logged score keeps its meaning: when what a metric measures changes
  (not just a threshold, which is a run param), it gets a new name in
  MLflow and `metrics.json`, and the docs say so. The RMSE-based
  `skill_horizon` became the CRPS-based `crps_skill_horizon` this way
  (#101): runs before and after can't be compared silently, and no old run
  needs re-scoring or tagging. `selection_score` is the deliberate
  exception: it is the current selection rule as one number, compared only
  within a run or a search.
- To re-run a stage from a git worktree (e.g. `.claude/worktrees/<name>`),
  don't regenerate the data there: point it at the main checkout's cache
  (`uv run dvc cache dir --local <main>/.dvc/cache`, which writes the
  untracked `.dvc/config.local`), symlink the zarr store into
  `data/processed/`, `dvc checkout` the stats, and run
  `dvc repro --single-item <stage>` once the main checkout's `dvc status` is
  clean. Sync the worktree's fresh `.venv` with `uv sync --extra gpu` first:
  without it JAX silently falls back to CPU, whose float32 results differ
  from the GPU-produced canonical outputs (a spurious `metrics.json` diff and
  a new ~GB checkpoint in the cache). The `train` stage runs in the main
  checkout only: it takes the codec from the MLflow store there.
- See `docs/data.md`'s "Data versioning (DVC)" section for the full
  rationale.

## Models

- New models implement `src/mhd_surrogate/models/base.py`'s interface,
  register in `models/registry.py` with a `configs/model/` file, and take and
  return raw fields (normalizing internally), so every model is scored in the
  same units. A checkpoint saves what describes the fitted model, not the
  run (`base.checkpoint_info`; `base.RUN_INFO`, such as the kept
  validation's selection score, stays an MLflow metric), so that the same
  network trained again is the same checkpoint.
- A generative model sets `stochastic = True` and takes
  `predict(context, n_steps, seed=...)` (optionally `predict_members` for
  batches, each member drawing the same noise as alone); code that
  forecasts goes through `evaluation/protocol.py` (`predict_member`,
  `forecast`, `forecast_members`) rather than calling `model.predict`, so
  the seed reaches a stochastic model and a deterministic one gets none.
- A forecast streamed in blocks goes through `evaluation/rollout.py`'s
  `rollout_blocks`; a model whose state is more than its last `window`
  frames implements `predict_blocks`, or its streamed forecast differs
  from its scored one.
- Code that scores a forecast reduces it on the device as it streams, a
  block of lead times at a time (`evaluation/protocol.py`'s
  `MemberBlocks`, `evaluation/rollout.py`'s `rollout_device_blocks`), in
  JAX float32, next to the NumPy float64 versions (`quantities.py`,
  `diagnostics.py`, `metrics.py`, `ensemble.py`), which stay as the tests'
  references; only per-step and per-lead values reach the host, where the
  scores are computed in float64. A JAX model implements
  `predict_device_blocks` (the forecast of its `predict` or
  `predict_members` call, left on the device), so its frames never reach
  the host. A matmul whose output gets scored, like a codec's
  `device_decode`, asks for full float32 (`jax.lax.Precision.HIGHEST`):
  with the GPU's default TF32 the decoded energy was 2e-4 off.
- Register a model by import path (`"module:Class"` in `MODELS`), not by
  importing it in the registry: the registry imports a model only when it's
  built or loaded, so the DVC `train` stage depends only on the canonical
  model's code and editing another model doesn't mark it stale.
- A latent model builds on `models/latent.py`'s `LatentSurrogate` (a new
  one supplies only its latent dynamics) and names its codec in its config
  as `codec: models:/<model id>` of a `train_codec.py` run; its checkpoint
  carries a copy of the codec. New codecs implement `models/codec.py` and
  register in its `CODECS` with a `configs/codec/` file.
- A generative latent model builds on `StochasticLatentSurrogate` and
  draws each forecast step's noise from the member's seed and the step's
  index (`flow.step_noise`), never from a key carried along the rollout;
  its carried state is the latents it returns. Streamed blocks then equal
  one call bitwise, which `serve_parity` relies on.
- A forecast can amplify rounding: with the default recipe a `latent_flow`
  member 1e-6 apart at step 1 is a whole std apart by step ~400, whether
  the difference comes from the device or from sampling in a batch, so a
  member is the one served for its seed only when sampled alone
  (`evaluation.member_batch: 1`) on the device that serves it. The
  canonical network forgets such differences: its pooled rollouts are the
  same to 1e-5 std on the CPU, which serves it, and on the GPU, where its
  `evaluate` stage runs. Measure that again whenever the canonical network
  changes: one whose rollouts differ is scored on the serving device,
  since the gate would otherwise check other forecasts than the ones
  served. The validations during training batch their members
  (`evaluation.monitor_batch`): early stopping needs their scores, not the
  served members, so several starts' trajectories share a call where the
  model implements `predict_device_batch`. A search's trials, whose networks
  are never served, are scored in batches too (`configs/tune.yaml`); every
  other scoring forecasts each trajectory alone. `latent_flow`'s network
  still asks for float32 matmuls
  (`jax.default_matmul_precision("float32")`): with TF32, the GPU's
  default, even a short forecast depends on its batch.
- Neural models build on `models/neural.py`'s `AutoregressiveSurrogate` (a
  new network supplies only `build_network` and `pad_multiple`) and train
  with `training/trainer.py`. An iteratively trained model sets
  `iterative = True` and takes `fit(datasets, hooks)` (`base.FitHooks`:
  validation scores, MLflow training curves, a resumable state directory).
  Early stopping (on the validations) and the hyperparameter search (on each
  trial's final scoring) maximize `evaluation.metrics.selection_score`, the
  selection rule as one number, never a training loss or another metric. The
  one exception is a codec (`models/codec.py`, the encode/decode pair a
  latent model works in), which forecasts nothing: it early-stops on
  validation reconstruction RMSE, whose optimum, the frame being given, is
  the frame itself, not a smoothed mean. Choosing between codecs (latent
  size, architecture, a VAE's KL weight) is still choosing a forecaster, by
  the `selection_score` of a latent model trained on each, never by
  reconstruction RMSE, which always favors the larger latent space.
- Training entry points share `training/run.py`'s `run_training`
  (`train.py` and every Ray Tune trial call it). A change to what a run
  does goes there, not into `train.py`. The DVC `train` stage's deps are
  exactly what `train.py` imports for the canonical model, not the search's
  code (`training/tuning.py`) or the other models (checked by
  `tests/training/test_dvc_train_stage.py`, which does the same for the
  `evaluate`, `gate` and `serve_parity` stages' entry points). Code
  early stopping needs goes in `evaluation/selection.py` (and what it
  imports); evaluation-only code (diagnostics, the ensemble's spread) must
  stay out of `train.py`'s imports -- `run.py` reaches the final scoring
  (`training/scoring.py`) only by name -- so changing it re-scores the
  stored checkpoint instead of retraining.
- JAX entry points call `utils/jax_cache.py`'s `enable_compilation_cache`
  before anything is jitted (JAX ignores cache config changes after its
  first compile). The cache is a performance knob, not a DVC param. But a
  cold GPU compile autotunes kernels and doesn't reproduce bits across
  compiles (for the U-Net it changes scores in the 3rd digit), so anything
  that must reproduce -- the DVC stages that produce the canonical model and
  its scores -- runs with `jax.deterministic_ops=true`
  (`utils/jax_determinism.py`, also set before the backend starts);
  exploration leaves it off for speed.
- See `docs/models.md` for each model's design and results, its
  "Where the models stand" for their current roles.

## Parallelism

- Parallel work goes through `src/mhd_surrogate/utils/parallel.py`
  (`run_parallel` for subprocess jobs, `map_tasks` for functions), with
  `--backend sequential|processes|ray` and `--workers` added via
  `add_backend_args`; don't add ad-hoc pools or call `ray.init` directly
  (the layer disables Ray's `uv run` integration, which would otherwise start
  the workers in a copy of the repo with an environment uv builds there: 1.2
  GB per session, and without the `ray` extra the driver waits forever).
- Functions run on a pool or Ray must live in `src/` (importable by workers)
  and be plain Python functions of picklable arguments.
- Anything merged from parallel tasks must merge in a fixed order (see
  `pool_moments`): DVC outputs must be byte-identical on every backend.
- Memory-heavy jobs: order the jobs so heavy ones aren't adjacent, and give
  Ray a per-script memory request (`JOB_MEMORY_GB` in `run_all_checks.py`);
  the suite runs ~2.5 GB jobs and exhausted a 16 GB machine at 12 workers.
- See `docs/infrastructure.md`'s "Parallel backends" section for
  measurements and rationale.

## Docker

- The project is containerized (`Dockerfile`, `docker-compose.yml`). Keep
  it in sync with things that change it:
  - New runtime dependencies or dependency groups/extras in `pyproject.toml`
    need `uv sync` re-run in the image (cache-only effect if `uv.lock` is
    unchanged, otherwise a new locked dependency to install).
  - New top-level directories the app reads/writes at run time (like
    `data/`, `reports/`, `outputs/`) need a bind mount in
    `docker-compose.yml`, and, if git-tracked as empty, a `.gitkeep` so
    Docker doesn't create them as root before the container's non-root user
    can write to them.
  - Layout moves affecting `scripts/`, `configs/`, or `src/` need matching
    `COPY` paths in the `Dockerfile`.
  - New services the app talks to at run time (databases, object stores,
    ...) belong in `docker-compose.yml`, bind-mounted for persistence like
    the existing MLflow stack (`postgres/`, `seaweedfs/` under `mlflow/`),
    not a Docker-managed named volume that a `down -v` or volume prune can
    silently delete.
- Build the image with `GIT_COMMIT=$(git rev-parse HEAD) docker compose
  build`: the image has no git, so runs started in it get their MLflow
  source-commit tag from that build arg (`tracked_run`); without it they're
  untagged. Don't add git or mount `.git` instead: the checkout's current
  commit needn't be the one the image was built from.
- The compose tracking stack restarts with Docker (`restart:
  unless-stopped`), after a reboot too: the kind cluster's pods fetch their
  model from it. Once stopped on purpose (`docker compose stop`/`down`), it
  stays down until `docker compose up -d`; start it before anything that
  needs the registry.
- See `docs/infrastructure.md`'s "Docker" section for the full rationale
  and the tracking-stack architecture.

## Serving and deployment

- The cluster follows `main`: Argo CD syncs `deploy/argocd/apps` into the
  kind cluster and reverts manual changes (`selfHeal`). Don't `kubectl
  apply` into Argo-managed namespaces to change them; to try a branch on
  the cluster, remove `automated` from the `root` Application's and the
  app's sync policy, apply, and restore with `kubectl apply -f
  deploy/argocd/root.yaml`.
- The kind overlay's pins are written by tools, never by hand: the image
  tag by the `serving-image-pin` pre-commit hook (the content hash of the
  image's inputs; `image_tag.INPUTS` must match what the Dockerfile copies,
  which a test checks), the model version and its checkpoint hash by
  `scripts/serving/promote.py`.
- Making a model canonical, or retraining it, and deploying it are one pull
  request: after `dvc repro`, run `promote.py` in the pull request and
  commit the pin it writes. CI fails unless the pinned checkpoint is
  `dvc.lock`'s, so the merge deploys the checkpoint its own code gated.
  Promotion doesn't move the `champion` alias: the deployment's post-sync
  check does, once the version serves. In a stacked pull request, promote
  only after the rebase onto `main`. Smoke promotions use `--no-pin` with
  `--name smoke-mhd-surrogate-<date> --experiment smoke-tests-<date>`, and
  are deleted afterwards like any smoke run.
- When an iterative model becomes canonical, the `train` stage retrains
  the served seed and must reproduce it bit for bit: its run's overrides,
  the first-window energy and enstrophy limits it was early-stopped under
  (which the switch re-freezes), and `export.expect_sha256=<its run's
  checkpoint_sha256>`, which fails the stage otherwise. Between training
  the seeds and the switch nothing that changes training lands (a `train`
  dependency's behaviour, the locked JAX/CUDA packages, the GPU driver);
  the packages and the driver stay until the test read, whose dry run
  fails unless the validation scores come out again.
  A retrain that still doesn't reproduce is answered by importing the
  served checkpoint (its logged model, checked against its hash), never by
  deploying the new draw; after the switch too, where nothing was meant to
  change training (a library or driver update). A later pull request that
  does change it, so that its retrain can't reproduce the served seed,
  removes the expectation and the overrides together and says the
  canonical model is then a new draw. The test read comes after
  the switch is deployed. See `docs/data.md`, "The served seed in the
  pipeline".
- The server loads a checkpoint with the image's code, not the pyfunc's
  `code_paths` copy, so the image must read the served checkpoint's format.
- The serving code is a DVC dependency: all of `serving/` is a dep of the
  `serve_parity` stage, which serves the canonical model's forecast from
  the validation dataset's context in process, for every step a request
  may ask for (the gate's rollout length, `evaluation.rollouts.steps`), and
  fails unless it equals the model's one-call forecast within
  `serving.parity_tolerance` (1e-4 of the truth's std). A request without
  seeds gets seeds derived from its context (`schemas.context_seeds`: each
  context draws its own noise, as the pooled rollouts measure, where a
  fixed default seed replays one noise sequence everywhere), so code that
  compares a served forecast with a scored member asks for that member's
  seed explicitly (the parity checks: seed 0). A pull request that
  changes serving code runs `dvc repro serve_parity` and commits `dvc.lock`
  and the verdict with it; a new serving module needs no dvc.yaml edit.
  `parity_tolerance` is not loosened to pass a model: a neural model's
  state matches exactly on the CPU (the U-Net baseline: 0; a latent model's
  frames differ by the rounding of decoding them in blocks, 8.7e-6), so a
  failure is a real difference, fixed in the model's `predict_blocks`.
- MLflow clients outside the compose network (the host, pods) set
  `MLFLOW_ENABLE_PROXY_MULTIPART_UPLOAD=false` and
  `MLFLOW_ENABLE_PROXY_MULTIPART_DOWNLOAD=false`: for artifacts of 500 MB or
  more the server hands out presigned URLs to `seaweedfs:8333`, which only
  resolves inside it.
- Synthetic requests to the service (smoke checks, probes) pass
  `probe=True` (the `X-Probe` header), so the ML metrics see only real
  traffic.
- Don't name a metric label `endpoint`, `job`, `namespace`, `pod`,
  `service`, `instance` or `container`: the Prometheus operator gives every
  scraped series those, and pushes the metric's own aside
  (`exported_endpoint`).
- Thresholds of the model alerts (`deploy/k8s/monitoring/alerts.yaml`) are
  decisions like the selection rule's guardrails: proposed with their
  measured basis, never changed to silence an alert. The basis covers the
  contexts a request may send (every window of the training and
  validation datasets; a model's rollouts from the multi-start starts),
  not one forecast or some of the datasets. Every alert has
  promtool cases (`tests/serving/test_alert_rules.py`) that it fires when
  it should and not otherwise.
- Every alert rule carries `team: mhd-surrogate`, its only route to email
  (`tests/serving/test_alert_routing.py` checks it). The SMTP password is
  the one Secret outside git (`deploy/argocd/smtp-secret.sh`); a second
  secret is the point to revisit Sealed Secrets.
- See `docs/serving.md` for the full rationale.

## Code style

- Write Python code following PEP8.

## Testing

- Cover pure computational logic (in `src/mhd_surrogate/` and the
  computational core functions inside `scripts/**/*.py`) with unit tests,
  using synthetic or analytic cases with a known correct answer where
  possible (e.g. a field with known analytic divergence/vorticity, a
  synthetic AR(1) process with known autocorrelation).
- Don't test CLI/argparse/plotting glue, or whether a result is physically
  reasonable for the real data — that stays a human judgement call from the
  printed output and plots.
- pytest runs twice in CI, `tests.yml` against an editable install and
  `docker.yml` against the image's non-editable one: the two installs can
  diverge (`docs/infrastructure.md`, "Tests"). Don't remove either on the
  assumption they're the same check.
- CI's runners have no GPU: before pushing a change to a JAX model, run
  the full suite locally with the GPU visible, where device-dependent
  failures (like TF32 rounding) show up.
- `tests.yml`'s pytest run is coverage-gated at 95% (`pyproject.toml`'s
  `[tool.coverage]`), scoped to `src/mhd_surrogate/` only — not `scripts/`,
  where CLI/argparse/plotting glue (deliberately untested, per above) would
  make a coverage number meaningless. Not in pytest's default `addopts`, so
  a local `pytest tests/foo.py` subset run stays fast and isn't gated on
  partial coverage; only the full-suite CI run is. If new `src/` code drops
  coverage below 95%, add the missing test rather than lowering the gate.
- See `docs/infrastructure.md`'s "Tests" section for the full rationale
  and examples.

## Logging

- Use `logging` (via `src/mhd_surrogate/utils/logging_config.py`'s `setup_logging`,
  called once at the start of `main()`, plus `add_log_level_arg` for a
  `--log-level` flag), not `print`, for status/progress/diagnostic messages
  in `scripts/**/*.py`.
- Keep the actual computed results (per-dataset stats, comparison tables) as
  plain `print()` — they're formatted report output meant to be read
  directly or piped, not log records.
- Don't set the root logger's level directly (`logging.basicConfig(level=...)`
  alone) — every third-party dependency inherits from it and leaks internal
  logging as noise. Set the level on this project's own loggers instead
  (`setup_logging` already does this).
- Training metrics (loss, LR, grad norm, throughput) go to MLflow via
  `mlflow.log_metrics(..., step=...)`, never into log files or `print`; the
  log file holds events (checkpoint saved, resumed from, warnings,
  tracebacks). Training entry points use `training/tracking.py`'s
  `tracked_run` (uploads the per-run log file even on a crash) and raise
  `DivergenceError` on NaN/blown-up loss. Their logging is Hydra's
  `job_logging` with the project config
  (`configs/hydra/job_logging/project.yaml`: DEBUG file in the run's output
  directory, INFO console), not `setup_logging`, which is for the argparse
  scripts.
- See `docs/infrastructure.md`'s "Logging" section for the full
  rationale.

## Git workflow

- Trunk-based: `main` only, no long-lived `develop`. Work happens on
  short-lived branches (`feat/...`, `fix/...`, `refactor/...`,
  `experiment/...`) branched from `main`, opened as a pull request back
  into `main`, and squash-merged -- `main`'s history ends up one commit per
  PR. Delete the branch after merge.
- Keep PRs small: one script, one feature, or one coherent change per PR --
  roughly the granularity of a single "commit this" request in a session,
  not a batch of unrelated work.
- CI (`tests.yml`, `docker.yml`, `pre-commit.yml`) runs on PRs into `main`
  and on push to `main`; branch protection on `main` requires a PR and a
  green CI run before merging.
- Merge with `gh pr merge --squash --auto`: GitHub merges once the required
  checks pass, so the next piece doesn't wait on CI. Branch it from the
  pending PR's branch, not `main`, so it builds on and is tested against
  that change; after the squash-merge, `git rebase --onto origin/main
  <old-branch>` (a plain rebase would re-apply the commits the squash
  already contains). Branch protection's up-to-date requirement makes the
  squash commit's tree identical to the old branch's, so the rebase changes
  no files and earlier testing stays valid -- unless the pending PR needed
  a fix to pass CI, in which case rebase onto the fix and re-test. Start
  MLflow runs meant to be kept only after the rebase, so their logged
  commit is on `main`. Don't enable `--auto` on the stacked PR until then:
  up to date with `main` and green, it would merge first and carry the
  pending PR's changes into its own squash commit (#40 swallowed #39 this
  way). Push it and open the PR, but enable auto-merge only after the
  rebase.
- Tag milestones with an annotated git tag (e.g. `v0.1.0-eda-complete`)
  paired with a GitHub Release summarizing what the milestone covers -- not
  strict semver, since this project has no release artifact in the
  traditional sense yet.

## Maintaining this file

- Documentation goes in the pull request of the work it documents, not
  a follow-up: one squash commit carries both. Before committing a piece
  of work, consider whether it introduced a standing convention,
  architectural decision, or non-obvious constraint (like the ones
  already in this file) that would trip up future work if left
  undocumented, and if so add it here and its rationale to its topic's
  document in `docs/`.
  Don't add it silently: name it when reporting the finished work and in
  the pull request description, and let the user decide whether it stays.
  Only what surfaces after the merge (a rollout, runs started after it)
  gets a follow-up.
- Don't propose documenting things the code/git history already makes
  obvious, or one-off details that only matter to the current task.

## Licensing (Apache 2.0)

- This project is licensed under Apache 2.0. If you vendor or adapt Apache-licensed third-party code into this repo, retain its original copyright notice and add a note describing what was changed.
