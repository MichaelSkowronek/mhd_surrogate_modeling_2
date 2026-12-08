"""Re-check the decision between a search's finalists under neighbouring
settings of the rule's numbers, one at a time
(`mhd_surrogate.evaluation.sensitivity`; the neighbours are the evaluation
config's `sensitivity`).

Each finalist is named by the MLflow run that scored it in full -- an
`evaluate_checkpoint.py` run, or a training run with `evaluation.final=true`
-- whose artifacts hold its multi-start curves (`multistart/val.json`) and
pooled rollouts (`rollouts/val.json`). Iterative or closed-form, a finalist
is judged on those alone: the pooled rollouts are its own network's.
Logged scores only: no model is loaded and no data is read, the
climatology aside (the band's channels and its other limit).

Every run must have been scored under the config's stability and band
limits (its logged params), its rollouts judged against the same stability
reference as every other finalist's (recorded with them since 2026-12-08,
when the reference became the truth's largest 100-step mean; a run scored
before has none and is refused: re-score its checkpoint), and before the
variants the base rule must reproduce what the scoring logged (every
finalist's pooled usable fraction and skill horizon), or the inputs aren't
the decision's.

Usage:
    uv run scripts/evaluation/check_sensitivity.py \\
        --finalist hankel_dmd=<run id> --finalist flow_1=<run id> ...
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
from hydra import compose, initialize_config_dir

import mhd_surrogate.utils.hydra_resolvers  # noqa: F401  (before the config resolves)
import mlflow
from mhd_surrogate.evaluation.sensitivity import (
    FRACTION,
    Finalist,
    RuleSettings,
    SensitivityReport,
    sensitivity,
)
from mhd_surrogate.evaluation.usable import UsableCheck
from mhd_surrogate.utils.logging_config import add_log_level_arg, setup_logging
from mlflow import MlflowClient

CONFIGS = Path(__file__).resolve().parents[2] / "configs"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--finalist",
        action="append",
        required=True,
        metavar="NAME=RUN_ID",
        help="a finalist and the MLflow run that scored it in full (repeat for each)",
    )
    parser.add_argument("--tracking-uri", default="sqlite:///mlruns.db")
    parser.add_argument(
        "--override", action="append", default=[], help="a Hydra override of the config"
    )
    add_log_level_arg(parser)
    return parser.parse_args()


def artifact(run_id: str, path: str, tracking_uri: str) -> dict:
    local = mlflow.artifacts.download_artifacts(
        run_id=run_id, artifact_path=path, tracking_uri=tracking_uri
    )
    return json.loads(Path(local).read_text())


HORIZON = "multistart_crps_skill_horizon"
# The logged params of the limits a variant re-judges rollouts against:
# every run must have scored its rollouts under the config's own.
LIMITS = ("evaluation.stability.max_ratio", "evaluation.drift_band.max_offset")


def check_limits(name: str, run, base: RuleSettings) -> None:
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


def load_finalist(
    client: MlflowClient, name: str, run_id: str, base: RuleSettings, tracking_uri: str
) -> tuple[Finalist, dict[str, float]]:
    """The finalist scored by `run_id`, and what that scoring logged that
    the base rule must reproduce."""
    run = client.get_run(run_id)
    check_limits(name, run, base)
    multistart = artifact(run_id, "multistart/val.json", tracking_uri)
    pooled = artifact(run_id, "rollouts/val.json", tracking_uri)
    if "stability_reference" not in pooled:
        raise ValueError(
            f"{name}: run {run_id} judged its rollouts against the truth's 100-step blocks "
            "counted from its first scored frame, before the reference became its largest "
            "100-step mean (2026-12-08): re-score the checkpoint"
        )
    logged = {key: run.data.metrics[f"val.{key}"] for key in (FRACTION, HORIZON)}
    finalist = Finalist(
        name=name,
        curves=np.asarray(multistart["crps"], dtype=np.float64),
        pooled=pooled["rollouts"],
        steps=int(pooled["steps"]),
        reference=pooled["stability_reference"],
    )
    return finalist, logged


def check_reproduced(report: SensitivityReport, logged: dict[str, dict[str, float]]) -> None:
    """Raise unless the base rule reproduces every finalist's logged
    pooled usable fraction and skill horizon."""
    base = report.base.judgements
    mismatches = []
    for name, scores in logged.items():
        judged = {FRACTION: base[name].usable_fraction, HORIZON: base[name].horizon}
        for key, value in scores.items():
            if not math.isclose(judged[key], value, rel_tol=1e-9, abs_tol=1e-12):
                mismatches.append(f"{name}: {key} {judged[key]:g}, logged {value:g}")
    if mismatches:
        raise ValueError("the base rule doesn't reproduce the scoring: " + "; ".join(mismatches))


def print_report(report: SensitivityReport) -> None:
    for label, decision in report.decisions:
        print(f"\n{label}: winner {decision.winner or 'none (no finalist passes the gate)'}")
        print(f"  {'finalist':<20} {'fraction':>8} {'stable':>7} {'horizon':>7}  gate")
        for name in decision.order:
            j = decision.judgements[name]
            gate = "passes" if j.passes else "fails: " + "; ".join(j.failures)
            stable = f"{j.stable_steps:g}" if j.stable_steps_known else f">={j.stable_steps:g}"
            print(f"  {name:<20} {j.usable_fraction:>8.3f} {stable:>7} {j.horizon:>7d}  {gate}")
    flips = report.flips()
    print()
    if flips:
        print(
            f"the decision flips under {', '.join(flips)}: the finalists are inseparable at "
            "the rule's resolution (cross-validation over the realizations)"
        )
    else:
        print(f"the decision holds under all {len(report.decisions) - 1} neighbouring settings")
    for label, names in report.verdict_changes().items():
        print(f"gate verdicts change under {label}: {', '.join(names)}")


def main() -> None:
    args = parse_args()
    setup_logging(args.log_level)
    with initialize_config_dir(config_dir=str(CONFIGS)):
        cfg = compose("config", overrides=args.override)
    evaluation = cfg.evaluation
    base = RuleSettings(
        evaluation.skill_threshold,
        evaluation.usable_threshold,
        evaluation.stability.max_ratio,
        evaluation.drift_band.max_offset,
    )
    if dict(evaluation.gate.min_scores) != {FRACTION: base.usable_threshold}:
        raise ValueError(
            f"the gate's min_scores {dict(evaluation.gate.min_scores)} aren't the usable "
            f"threshold {base.usable_threshold} on {FRACTION}, which a variant moves"
        )
    check = UsableCheck.from_config(evaluation, cfg.data)
    client = MlflowClient(tracking_uri=args.tracking_uri)

    finalists, logged = [], {}
    for spec in args.finalist:
        name, sep, run_id = spec.partition("=")
        if not sep or not name or not run_id:
            raise ValueError(f"--finalist {spec!r} is not NAME=RUN_ID")
        finalist, logged[name] = load_finalist(client, name, run_id, base, args.tracking_uri)
        finalists.append(finalist)
    neighbours = {knob: list(values) for knob, values in evaluation.sensitivity.items()}
    report = sensitivity(
        finalists,
        base,
        neighbours,
        check,
        dict(evaluation.gate.max_scores),
        evaluation.tie_break_lead,
    )
    check_reproduced(report, logged)
    print(
        f"base rule: skill threshold {base.skill_threshold:g}, usable threshold "
        f"{base.usable_threshold:g}, stability limit {base.max_ratio:g}, band offset "
        f"{base.max_offset:g}; neighbours one at a time: {neighbours}"
    )
    print(
        "fraction and stable: the pooled rollouts' usable fraction and median stable steps "
        "('>=': only bounded under another stability limit, which orders failing finalists "
        "only)"
    )
    print_report(report)


if __name__ == "__main__":
    main()
