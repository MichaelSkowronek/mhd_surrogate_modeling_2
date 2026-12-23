"""What the choice of a search's finalists, and the decision between them,
read of a scored run: its final scoring, from MLflow.

`training/scoring.py` logs a checkpoint's final scoring (the `val.*`
metrics, the per-start curves and the pooled rollouts' scores as
artifacts); this module reads it back as the `evaluation.sensitivity`
module's `Checkpoint` (`load_checkpoint`) and judges it under the rule as
the config states it (`FinalistRule`). A search's trials
(`training/tuning.py`) and the finalists' seeds
(`scripts/evaluation/check_sensitivity.py`) are judged by the same code, so
a trial is carried on for what its recipe's seeds then have to show. A
recipe's runs are put in seed order by `recipe_runs`, for the decision and
for the final evaluation (`training/final_evaluation.py`). A challenger's
seed must be one the DVC `train` stage can retrain bit for bit, should it
be served (`check_reproducible`): its training run used deterministic GPU
kernels and wasn't resumed.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

import mlflow
from mhd_surrogate.evaluation.sensitivity import (
    CRPS,
    FRACTION,
    Checkpoint,
    Judgement,
    RuleSettings,
    judge,
)
from mhd_surrogate.evaluation.usable import UsableCheck
from mlflow import MlflowClient

# The logged params of the limits a checkpoint's rollouts are re-judged
# against: every run must have scored its rollouts under the config's own.
LIMITS = ("evaluation.stability.max_ratio", "evaluation.drift_band.max_offset")
# What a seed's training run logged that a bit-for-bit retrain needs: the
# deterministic GPU kernels' switch (a param) and the epoch it resumed at
# (a metric, 0 for an uninterrupted run). Only an iterative fit logs the
# epoch, so it also tells a seed from a closed-form model's one fit.
DETERMINISTIC = "jax.deterministic_ops"
RESUMED = "fit.resumed_at_epoch"


@dataclass(frozen=True)
class FinalistRule:
    """The rule's numbers a scored checkpoint is judged by, as the config
    states them: the `settings`, the usable `check`, the gate's limits
    (`gate_min` without the usable fraction's, which is the settings'
    threshold) and the challenger condition's."""

    settings: RuleSettings
    check: UsableCheck
    gate_max: Mapping[str, float]
    gate_min: Mapping[str, float]
    challenger_max: Mapping[str, float]
    challenger_min: Mapping[str, float]

    @classmethod
    def from_config(cls, evaluation, data) -> FinalistRule:
        """The rule of the `evaluation` config, its climatology computed
        from `data`'s training datasets (`UsableCheck.from_config`). Refused
        unless the gate's limit on the usable fraction is the usable
        threshold, the one number a variant of the rule moves for both."""
        settings = RuleSettings(
            evaluation.usable_threshold,
            evaluation.stability.max_ratio,
            evaluation.drift_band.max_offset,
            evaluation.finalist_ties.crps_margin,
            evaluation.finalist_ties.strict_max_ratio,
            evaluation.finalist_ties.strict_min_gap,
        )
        gate_min = dict(evaluation.gate.min_scores)
        fraction = gate_min.pop(FRACTION, None)
        if fraction != settings.usable_threshold:
            raise ValueError(
                f"the gate's limit on {FRACTION} ({fraction}) isn't the usable threshold "
                f"{settings.usable_threshold}, which a variant moves"
            )
        return cls(
            settings,
            UsableCheck.from_config(evaluation, data),
            dict(evaluation.gate.max_scores),
            gate_min,
            dict(evaluation.challenger.max_scores),
            dict(evaluation.challenger.min_scores),
        )

    def judge_challenger(self, checkpoint: Checkpoint) -> Judgement:
        """`checkpoint` as a challenger's, on its own: against the gate and
        the challenger condition (`sensitivity.judge`). Scores compare
        between checkpoints with as many pooled rollouts."""
        return judge(
            checkpoint,
            self.settings,
            self.check,
            self.gate_max,
            len(checkpoint.pooled),
            self.challenger_max,
            self.challenger_min,
            self.gate_min,
        )


def recipe_runs(client: MlflowClient, name: str, run_ids: Sequence[str]) -> list[tuple[str, str]]:
    """The recipe `name`'s checkpoints as (name, run id) in seed order:
    `<name>/seed <seed>` by the `seed` their training runs logged
    (`training_run`), which must be 0 to n - 1, or `<name>` for the one run
    of a closed-form model. One run of an iterative model is refused: it is
    one seed of its recipe, not the recipe."""
    if len(run_ids) == 1:
        if RESUMED in training_run(client, run_ids[0]).data.metrics:
            raise ValueError(
                f"{name}: run {run_ids[0]} is one seed of an iterative model, and only a "
                "closed-form model's fit stands alone: name the runs of all its seeds"
            )
        return [(name, run_ids[0])]
    by_seed = {}
    for run_id in run_ids:
        seed = training_run(client, run_id).data.params.get("seed")
        if seed is None or not seed.isdigit() or int(seed) in by_seed:
            raise ValueError(f"{name}: run {run_id} has no seed of its own ({seed!r})")
        by_seed[int(seed)] = run_id
    if sorted(by_seed) != list(range(len(run_ids))):
        raise ValueError(f"{name}: its runs are seeds {sorted(by_seed)}, not 0-{len(run_ids) - 1}")
    return [(f"{name}/seed {seed}", by_seed[seed]) for seed in sorted(by_seed)]


def training_run(client: MlflowClient, run_id: str):
    """The MLflow run that trained the checkpoint the run `run_id` scored:
    the run itself, or for an `evaluate` run (`training/scoring.py`, which
    re-scores a stored checkpoint) the run that logged the model it
    evaluates. A re-scoring's params are its scoring's, not the training's."""
    run = client.get_run(run_id)
    if run.data.tags.get("stage") != "evaluate":
        return run
    model_id = run.data.tags.get("evaluates_model_id")
    if model_id is None:
        raise ValueError(
            f"run {run_id} scored a checkpoint that no logged model holds: "
            "the run that trained it is unknown"
        )
    return client.get_run(client.get_logged_model(model_id).source_run_id)


def check_reproducible(client: MlflowClient, name: str, run_id: str) -> None:
    """Raise unless the checkpoint the run `run_id` scored (named `name`)
    can be retrained bit for bit: its training run (`training_run`) used
    deterministic GPU kernels and ran uninterrupted. A served seed is
    retrained by the DVC `train` stage, which must reproduce it
    (docs/data.md, "The served seed in the pipeline"); a resumed run's
    network may be the same, but nothing has shown it."""
    run = training_run(client, run_id)
    trained = run.info.run_id
    if run.data.params.get(DETERMINISTIC) != "True":
        raise ValueError(
            f"{name}: run {trained} trained it without deterministic GPU kernels "
            f"({DETERMINISTIC}={run.data.params.get(DETERMINISTIC)}), so no retrain "
            "reproduces it: train the seed again with jax.deterministic_ops=true"
        )
    resumed = run.data.metrics.get(RESUMED)
    if resumed != 0:
        raise ValueError(
            f"{name}: run {trained} was resumed ({RESUMED}={resumed}): train the seed "
            "again from scratch, in one run"
        )


def load_checkpoint(
    client: MlflowClient, name: str, run_id: str, base: RuleSettings, tracking_uri: str
) -> tuple[Checkpoint, dict[str, float]]:
    """The checkpoint scored in full by the MLflow run `run_id` (named
    `name`), and what that scoring logged that the `base` rule must
    reproduce. Refused if it was scored under other stability or band
    limits than the base rule's, or against another kind of stability
    reference."""
    run = client.get_run(run_id)
    _check_limits(name, run, base)
    multistart = _artifact(run_id, "multistart/val.json", tracking_uri)
    pooled = _artifact(run_id, "rollouts/val.json", tracking_uri)
    if "stability_reference" not in pooled:
        raise ValueError(
            f"{name}: run {run_id} judged its rollouts against the truth's 100-step blocks "
            "counted from its first scored frame, before the reference became its largest "
            "100-step mean (2026-12-08): re-score the checkpoint"
        )
    logged = {key: run.data.metrics[f"val.{key}"] for key in (FRACTION, CRPS)}
    checkpoint = Checkpoint(
        name=name,
        curves=np.asarray(multistart["crps"], dtype=np.float64),
        pooled=pooled["rollouts"],
        steps=int(pooled["steps"]),
        reference=pooled["stability_reference"],
        scores={
            key.removeprefix("val."): value
            for key, value in run.data.metrics.items()
            if key.startswith("val.")
        },
    )
    return checkpoint, logged


def _artifact(run_id: str, path: str, tracking_uri: str) -> dict:
    local = mlflow.artifacts.download_artifacts(
        run_id=run_id, artifact_path=path, tracking_uri=tracking_uri
    )
    return json.loads(Path(local).read_text())


def _check_limits(name: str, run, base: RuleSettings) -> None:
    """Raise unless `run` scored its rollouts under the base rule's
    stability and band limits (where it logged them)."""
    expected = dict(zip(LIMITS, (base.max_ratio, base.max_offset), strict=True))
    for key, value in expected.items():
        logged = run.data.params.get(key)
        if logged is not None and float(logged) != value:
            raise ValueError(
                f"{name}: run {run.info.run_id} scored under {key}={logged}, the config's is "
                f"{value:g}: its logged rollouts don't re-judge from the base rule"
            )
