"""Hyperparameter search with Ray Tune: Optuna proposes, ASHA may prune.

`scripts/training/tune.py` is the entry point; this module holds what runs
in the Ray workers (`run_trial`, importable from `src/`) and the pure pieces
around it.

- Every trial is an ordinary training run (`training/run.py`, as
  `train.py` does it) with the sampled hyperparameters applied to the
  config as dotted overrides (`model.training.learning_rate`, ...): its own
  MLflow run, nested under the search's parent run and tagged with the
  search's `sweep` name, with a logged model and full validation scores if
  it finishes.
- A trial's result is its final scoring, not its best validation. Its last
  report is the selection rule as one number (`evaluation.metrics.
  selection_score`) on its kept network's pooled rollouts and multi-start
  skill, drawn with other seeds than the validations' (`final_report`): what
  a finalist's seeds are judged by. A trial that reaches the usable
  threshold but fails the gate's other limits or the challenger condition
  scores below every one that passes them, so the sampler learns the order
  the finalists are picked in. The best validation's score, the best of
  many draws, is the metric only while the trial trains. A trial without a
  final scoring (stopped, or ended by an error) has no result: Optuna
  doesn't learn its last validation as one (`final_score_optuna`), and it
  can't become a finalist.
- The finalists are picked from the trials that pass what a finalist's seed
  has to, the gate and the challenger condition, by the mean CRPS
  (`pick_finalists`; docs/evaluation.md, "Which trials become finalists").
- Optuna's TPE sampler proposes the next configuration from the finished
  ones. ASHA (asynchronous successive halving), if the search config asks
  for it (`pruning`), stops trials whose best validation so far, judged with
  its nearest neighbors (`evaluation.selection.RunSelection`), scores below
  the top 1/`reduction_factor` of the trials that got to `grace_period`,
  `grace_period * reduction_factor`, ... validations. The run's best, not
  the latest validation's score: a trial keeps its best epoch, and its
  stable steps flip between epochs. A pruned search is exploratory: it
  picks no finalists (`scripts/training/tune.py`), which only a search
  whose trials all ran to their final scoring can.
- The search can be capped in wall-clock time (`time_budget_s`, Ray Tune's
  own): when it runs out, Tune stops the running trials and starts no new
  ones.
- A trial stopped by ASHA or by the time budget has its process ended by
  Ray mid-training, so its MLflow run can't close itself:
  `close_stopped_runs` marks it KILLED, tags it `pruned=true` (ASHA, which
  `recording_asha` records) or `time_budget=true`, and uploads its log,
  from the driver.
"""

from __future__ import annotations

import copy
import filecmp
import logging
import math
import os
import shutil
import zlib
from collections.abc import Collection, Mapping, Sequence
from pathlib import Path
from typing import Any

from mlflow.exceptions import MlflowException
from mlflow.utils.file_utils import local_file_uri_to_path
from mlflow.utils.uri import is_local_uri

from mhd_surrogate.evaluation.sensitivity import CRPS, FRACTION
from mhd_surrogate.training.finalists import FinalistRule, load_checkpoint
from mhd_surrogate.training.mlflow_utils import run_models

log = logging.getLogger(__name__)

# What Tune compares trials by: the score of a trial's final scoring, in its
# last report, which `FINAL` marks; while it trains, its best validation's so
# far. The two are weighted for different numbers of rollouts
# (`metrics.selection_score`'s n_forecasts), so they don't compare.
METRIC = "trial_score"
FINAL = "final_scored"
# The trainer's report of the best validation so far, as early stopping ranks it.
BEST_SCORE = "best_selection_score"
MODE = "max"
TRIAL_LOG = "train.log"
# What a finished trial leaves in its directory that MLflow has (the
# checkpoint, as the logged model) or nothing needs any more (the weights to
# resume from): ~1.1 GB of a latent model's ~2 GB, most of it the codec's copy.
LOCAL_COPIES = ("model", "training_state")
# Files smaller than this aren't worth a hard link (`link_copies`).
MIN_LINKED_BYTES = 1_000_000
# The outcome (`summary_rows`) of a trial a finalist's seed could be.
PASSES = "passes"


def search_space(space: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    """Ray Tune sampling domains from the search config's `space`:
    {dotted.key: {type: loguniform|uniform|choice|randint|lograndint, ...}}.
    A choice whose `values` are a mapping is between its names
    (`trial_settings`)."""
    from ray import tune

    builders = {
        "loguniform": lambda s: tune.loguniform(s["low"], s["high"]),
        "uniform": lambda s: tune.uniform(s["low"], s["high"]),
        "randint": lambda s: tune.randint(s["low"], s["high"]),
        "lograndint": lambda s: tune.lograndint(s["low"], s["high"]),
        "choice": lambda s: tune.choice(list(s["values"])),
    }
    domains = {}
    for key, spec in space.items():
        if spec.get("type") not in builders:
            raise ValueError(
                f"{key}: unknown type {spec.get('type')!r}, expected {sorted(builders)}"
            )
        domains[key] = builders[spec["type"]](spec)
    return domains


def trial_settings(
    params: Mapping[str, Any], space: Mapping[str, Mapping[str, Any]]
) -> dict[str, Any]:
    """The config keys a trial's sampled `params` set, {dotted.key: value}.
    A parameter of the `space` is such a key itself, unless it is a choice
    between named settings, whose `values` map each name to several keys set
    together, for values that only work in combination (a network's width
    and the rank of its codec)."""
    settings: dict[str, Any] = {}
    for name, value in params.items():
        values = space[name].get("values")
        settings.update(values[value] if isinstance(values, Mapping) else {name: value})
    return settings


def default_point(
    config: Mapping[str, Any], space: Mapping[str, Mapping[str, Any]]
) -> dict[str, Any]:
    """The configuration's own values of the searched keys, as a point for
    the search to evaluate first (so the hand-picked defaults are a trial,
    and the search has a baseline to beat)."""
    point = {}
    for dotted in space:
        node: Any = config
        for part in dotted.split("."):
            if not isinstance(node, Mapping) or part not in node:
                raise KeyError(f"{dotted}: not a key of the config")
            node = node[part]
        point[dotted] = node
    return checked_point(point, space)


def checked_point(
    point: Mapping[str, Any], space: Mapping[str, Mapping[str, Any]]
) -> dict[str, Any]:
    """`point`, {parameter: value}, if the search can evaluate it: a value
    for every parameter of the `space` and for nothing else, each in its
    domain. A sampler can't evaluate a point outside it, and would draw a
    value for a parameter the point leaves out."""
    if set(point) != set(space):
        raise ValueError(f"a point needs exactly the parameters {list(space)}, got {list(point)}")
    for name, spec in space.items():
        value = point[name]
        if spec.get("type") == "choice":
            inside = value in spec["values"]
        else:  # an integer range's high is exclusive; the floats' isn't
            exclusive = spec.get("type") in ("randint", "lograndint")
            inside = spec["low"] <= value and (
                value < spec["high"] if exclusive else value <= spec["high"]
            )
        if not inside:
            raise ValueError(f"{name}: {value!r} is outside the search space {dict(spec)}")
    return dict(point)


def first_points(config: Mapping[str, Any], search: Mapping[str, Any]) -> list[dict[str, Any]]:
    """The points a search evaluates before its sampler proposes any, from
    its settings `search`: the values of the `config` itself
    (`evaluate_defaults`; `default_point`), then its `start_points`,
    configurations known to be good, which the sampler learns from like from
    its own (`checked_point`)."""
    space = search["space"]
    points = [default_point(config, space)] if search["evaluate_defaults"] else []
    return points + [checked_point(point, space) for point in search["start_points"]]


def trial_seed(trial_id: str) -> int:
    """The training seed of a search's trial: its own, drawn from its id.
    With one seed for all of them, neighbouring configurations share its
    luck, and the search looks for what passes with that seed rather than
    for what passes often. At least 1000, so never one of the seeds a
    finalist's recipe is trained with (`evaluation.finalist_seeds`)."""
    return 1000 + zlib.crc32(trial_id.encode()) % 1_000_000


def apply_overrides(config: Mapping[str, Any], params: Mapping[str, Any]) -> dict[str, Any]:
    """A copy of the nested `config` with each dotted key in `params` set.
    Every key must already exist: a typo would otherwise tune nothing."""
    out = copy.deepcopy(dict(config))
    for dotted, value in params.items():
        *parents, leaf = dotted.split(".")
        node = out
        for part in parents:
            if not isinstance(node.get(part), dict):
                raise KeyError(f"{dotted}: no config section {part!r}")
            node = node[part]
        if leaf not in node:
            raise KeyError(f"{dotted}: not a key of the config")
        node[leaf] = value
    return out


def trial_name(model_name: str, params: Mapping[str, Any]) -> str:
    """The run name: the model plus its sampled values, like train.py's
    overrides (`unet model.window=4 ...`); floats to 3 significant digits."""
    shown = [f"{k}={v:.3g}" if isinstance(v, float) else f"{k}={v}" for k, v in params.items()]
    return " ".join([model_name, *shown])


def setup_trial_logging(log_file: Path) -> logging.Handler:
    """In a Ray worker there is no Hydra job logging: write this project's
    DEBUG records to the trial's own log file (uploaded by tracked_run)."""
    log_file.parent.mkdir(parents=True, exist_ok=True)
    handler = logging.FileHandler(log_file, encoding="utf-8")
    handler.setLevel(logging.DEBUG)
    handler.setFormatter(
        logging.Formatter("%(asctime)s %(levelname)-7s %(name)s: %(message)s", "%Y-%m-%d %H:%M:%S")
    )
    project = logging.getLogger("mhd_surrogate")
    project.setLevel(logging.DEBUG)
    project.addHandler(handler)
    return handler


def run_trial(
    params: dict[str, Any],
    *,
    base_config: dict[str, Any],
    space: dict[str, dict[str, Any]],
    root: str,
    output_dir: str,
    tags: dict[str, str],
) -> None:
    """One Ray Tune trial: a training run with `params`, sampled from the
    search's `space`, and a seed of its own (`trial_seed`) applied to
    `base_config`, reporting every validation to Tune and, last, its final
    scoring (`final_report`). Its MLflow run is
    tagged with whether it passes what a finalist's seed has to
    (`finalist_checks`), and once it is scored its local copies of what
    MLflow stores are deleted (`LOCAL_COPIES`) and its logged model shares
    the codec's file (`share_codec`): without pruning every trial of a search
    ends with a checkpoint.

    Runs in a Ray worker: works from the repo `root` (paths in the config
    are relative to it), and writes to `<output_dir>/<trial id>/`.
    """
    os.chdir(root)
    os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
    from omegaconf import OmegaConf
    from ray import tune

    from mhd_surrogate.training.run import run_training
    from mlflow import MlflowClient

    context = tune.get_context()
    trial_dir = Path(output_dir) / context.get_trial_id()
    log_file = trial_dir / TRIAL_LOG
    setup_trial_logging(log_file)
    # `base_config` is resolved: the model's seed no longer follows the run's.
    seed = trial_seed(context.get_trial_id())
    seeds = {"seed": seed, "model.seed": seed}
    cfg = OmegaConf.create(apply_overrides(base_config, trial_settings(params, space) | seeds))
    rule = search_rule(cfg)
    ids: dict[str, str] = {}

    def report(scores: dict[str, float], run_id: str) -> None:
        ids.update(mlflow_run_id=run_id, trial_dir=str(trial_dir))
        tune.report({**scores, METRIC: scores[BEST_SCORE], FINAL: False, **ids})

    run_training(
        cfg,
        trial_dir,
        log_file,
        trial_name(cfg.model.name, params),
        tags={**tags, "trial_id": context.get_trial_id()},
        on_validation=report,
    )
    if not ids:
        raise ValueError(
            f"{cfg.model.name} reported no validation: a search needs an iterative model"
        )
    client = MlflowClient(tracking_uri=cfg.mlflow.tracking_uri)
    final = final_report(client, ids["mlflow_run_id"], rule, cfg.mlflow.tracking_uri)
    checks = f"fails: {final['failures']}" if final["failures"] else PASSES
    client.set_tag(ids["mlflow_run_id"], "finalist_checks", checks)
    for name in LOCAL_COPIES:
        shutil.rmtree(trial_dir / name, ignore_errors=True)
    share_codec(client, ids["mlflow_run_id"], cfg.model.get("codec"))
    tune.report({**final, **ids})


def share_codec(client: Any, run_id: str, codec: str | None) -> None:
    """Store the codec of a latent model once for all of a search's trials:
    the copy in the logged model of the MLflow run `run_id` becomes a hard
    link to the file of the logged codec it was trained on (`codec`, its
    `models:/<model id>`), the same bytes (`link_copies`). The copy is 0.9
    GB at POD rank 750 and 1.8 at 1500, ~20 times the network, so a search
    of a hundred trials would store a hundred of them. Nothing is lost: each
    checkpoint stays complete, and deleting one leaves the others' file.
    Skipped for a model without a logged codec and for an artifact store
    that isn't this machine's disk; an error is only logged, since the trial
    is trained and scored by now."""
    if not codec or not codec.startswith("models:/"):
        return
    try:
        original = _artifact_directory(client, codec.removeprefix("models:/"))
        for model_id in run_models(run_id):
            directory = _artifact_directory(client, model_id)
            if original is not None and directory is not None:
                freed = link_copies(directory, original)
                log.info("codec of logged model %s shared: %d MB freed", model_id, freed // 10**6)
    except OSError, MlflowException:
        log.warning("the codec's copy of run %s wasn't shared", run_id, exc_info=True)


def _artifact_directory(client: Any, model_id: str) -> Path | None:
    """Where the logged model `model_id` keeps its artifacts on this
    machine's disk; None if that is elsewhere."""
    location = client.get_logged_model(model_id).artifact_location
    return Path(local_file_uri_to_path(location)) if is_local_uri(location) else None


def link_copies(directory: Path, originals: Path) -> int:
    """Replace every file under `directory` that is a copy of one under
    `originals` (the same name and bytes, at least `MIN_LINKED_BYTES`) by a
    hard link to it; returns the bytes freed."""
    by_name = {
        p.name: p
        for p in originals.rglob("*")
        if p.is_file() and p.stat().st_size >= MIN_LINKED_BYTES
    }
    freed = 0
    for path in [p for p in directory.rglob("*") if p.is_file() and p.name in by_name]:
        original = by_name[path.name]
        if path.samefile(original) or not filecmp.cmp(original, path, shallow=False):
            continue
        # Linked beside the copy, then moved over it: the file is never missing.
        link = path.with_name(f"{path.name}.link")
        link.hardlink_to(original)
        link.replace(path)
        freed += original.stat().st_size
    return freed


def search_rule(cfg: Any) -> FinalistRule:
    """The rule a search's trials are judged by at the end, from the run's
    config `cfg`. Refused without the final scoring (`evaluation.final`),
    which is a trial's result."""
    if not cfg.evaluation.final:
        raise ValueError("a search needs evaluation.final=true: a trial's result is its scoring")
    return FinalistRule.from_config(cfg.evaluation, cfg.data)


def final_report(client: Any, run_id: str, rule: FinalistRule, tracking_uri: str) -> dict[str, Any]:
    """A finished trial's last report, from its final scoring (its MLflow
    run `run_id`'s): its `METRIC`, the selection rule as one number on its
    pooled rollouts and skill; their usable fraction, `usable_fraction`; the
    mean CRPS, `crps`; and why it would fail as a finalist's seed, the gate's
    limits and the challenger condition's it misses (`failures`, empty if it
    passes; a trial that misses one scores below every trial that passes,
    `metrics.selection_score`'s limits). A network whose forecasts are NaN
    within the skill's leads, so
    that its run has no mean CRPS, gets the worst score there is, as
    `selection_score` gives it: a result Optuna learns from, unlike an
    error."""
    metrics = client.get_run(run_id).data.metrics
    if f"val.{CRPS}" not in metrics:
        return {
            METRIC: -math.inf,
            FINAL: True,
            "usable_fraction": metrics[f"val.{FRACTION}"],
            "crps": math.nan,
            "failures": f"no {CRPS}: NaN within the skill's leads",
        }
    checkpoint, _ = load_checkpoint(client, run_id, run_id, rule.settings, tracking_uri)
    judgement = rule.judge_challenger(checkpoint)
    return {
        METRIC: judgement.score,
        FINAL: True,
        "usable_fraction": judgement.usable_fraction,
        "crps": judgement.crps,
        "failures": "; ".join(judgement.failures),
    }


def recording_asha(**kwargs: Any):
    """Ray Tune's `ASHAScheduler(**kwargs)`, recording the ids of the trials
    it stops in `.stopped`: Tune reports a trial ASHA stopped and one the
    time budget stopped the same way, and only the first is pruned. It
    compares trials by their validations only: a final scoring's report,
    whose score doesn't compare with theirs, reaches no rung, whichever
    iteration early stopping brings it at."""
    from ray.tune.schedulers import ASHAScheduler, TrialScheduler

    class RecordingASHA(ASHAScheduler):
        def __init__(self, **kwargs: Any) -> None:
            super().__init__(**kwargs)
            self.stopped: set[str] = set()

        def on_trial_result(self, tune_controller, trial, result):
            if result.get(FINAL):
                return TrialScheduler.CONTINUE
            decision = super().on_trial_result(tune_controller, trial, result)
            if decision == TrialScheduler.STOP:
                self.stopped.add(trial.trial_id)
            return decision

        def on_trial_complete(self, tune_controller, trial, result):
            if not result.get(FINAL):
                super().on_trial_complete(tune_controller, trial, result)

    return RecordingASHA(**kwargs)


def final_score_optuna(**kwargs: Any):
    """Ray Tune's `OptunaSearch(**kwargs)`, told a trial's result only if it
    is its final scoring's: Ray hands a searcher the last report of a trial
    stopped early as if it were its result, and Optuna would learn the score
    of, say, its fourth validation as what its configuration reaches. Without
    one the trial is Optuna's `PRUNED`, which its TPE sampler knows how to
    read (by the validations it reported, below every finished trial)."""
    from ray.tune.search.optuna import OptunaSearch

    class FinalScoreOptuna(OptunaSearch):
        def on_trial_complete(self, trial_id, result=None, error=False):
            final = result if result and result.get(FINAL) else None
            super().on_trial_complete(trial_id, result=final, error=error)

    return FinalScoreOptuna(**kwargs)


def close_stopped_runs(
    results: Sequence[Any], tracking_uri: str, pruned_trials: Collection[str]
) -> dict[str, list[str]]:
    """Mark the MLflow runs of trials Ray stopped mid-training as KILLED,
    with their log uploaded: tagged `pruned=true` if ASHA stopped the trial
    (its id is in `pruned_trials`), `time_budget=true` otherwise (the search
    ran out of time). A trial that finished (early stopping included) closed
    its own run; one that errored is left FAILED. `results` are Ray Tune
    `Result`s; returns the closed run ids, as {"pruned": [...],
    "time_budget": [...]}."""
    from mlflow import MlflowClient

    client = MlflowClient(tracking_uri)
    closed: dict[str, list[str]] = {"pruned": [], "time_budget": []}
    for result in results:
        run_id = (result.metrics or {}).get("mlflow_run_id")
        if run_id is None or result.error is not None:
            continue
        run = client.get_run(run_id)
        if run.info.status == "FINISHED":
            continue
        log_file = Path(result.metrics["trial_dir"]) / TRIAL_LOG
        if log_file.is_file():
            client.log_artifact(run_id, str(log_file))
        reason = "pruned" if result.metrics.get("trial_id") in pruned_trials else "time_budget"
        client.set_tag(run_id, reason, "true")
        client.set_terminated(run_id, status="KILLED")
        closed[reason].append(run_id)
    return closed


def summary_rows(results: Sequence[Any], params: Sequence[str]) -> list[dict[str, Any]]:
    """One row per trial, best first: its sampled `params`, how many
    validations it reported, its final scoring's score, mean CRPS and usable
    fraction, its MLflow run and its `outcome`: whether it passes what a
    finalist's seed has to, or why not (`final_report`), "unscored" if it was
    stopped before its final scoring, "error" if it ended with one. The
    passing trials come first, then the other scored ones, both by their
    score (which orders the passing ones by the CRPS), then the rest."""
    rows = []
    for result in results:
        metrics = result.metrics or {}
        scored = bool(metrics.get(FINAL)) and result.error is None
        if scored:
            outcome = f"fails: {metrics['failures']}" if metrics["failures"] else PASSES
        else:
            outcome = "unscored" if result.error is None else "error"
        rows.append(
            {
                **{p: (result.config or {}).get(p) for p in params},
                # The final scoring's report counts as an iteration too.
                "validations": metrics.get("training_iteration", 0) - bool(metrics.get(FINAL)),
                "score": metrics[METRIC] if scored else None,
                "crps": metrics["crps"] if scored else None,
                "usable_fraction": metrics["usable_fraction"] if scored else None,
                "run_id": metrics.get("mlflow_run_id"),
                "outcome": outcome,
            }
        )
    rows.sort(
        key=lambda r: (
            r["outcome"] != PASSES,
            r["score"] is None,
            -(r["score"] if r["score"] is not None else -math.inf),
        )
    )
    return rows


def pick_finalists(
    rows: Sequence[Mapping[str, Any]], first: int, extra: int
) -> tuple[list[Mapping[str, Any]], list[Mapping[str, Any]]]:
    """The trials of `summary_rows` whose recipes are trained with the
    finalists' seeds: the `first` best of those that pass, and the next
    `extra`, whose recipes get theirs only if none of the first ends up
    promotable. Fewer if fewer pass: a trial that fails is never one."""
    passing = [r for r in rows if r["outcome"] == PASSES]
    return passing[:first], passing[first : first + extra]
