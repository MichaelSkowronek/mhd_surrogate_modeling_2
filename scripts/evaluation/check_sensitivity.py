"""Re-check the decision between a search's finalists under neighbouring
settings of the rule's numbers, one at a time
(`mhd_surrogate.evaluation.sensitivity`; the neighbours are the evaluation
config's `sensitivity`).

A finalist is a recipe: an iterative model's seed runs (seeds 0-4, or
0-9 once the seed rule, `evaluation.finalist_seeds`, called for its extra
seeds), or a closed-form model's one fit. Each run is named by the MLflow
run that scored it in full -- an `evaluate_checkpoint.py` run, or a
training run with `evaluation.final=true` -- whose artifacts hold its
multi-start curves (`multistart/val.json`) and pooled rollouts
(`rollouts/val.json`), and is judged on those alone: the pooled rollouts
are its own network's. A recipe's runs must be seeds 0 to n - 1 (their
logged `seed` param), in any order. Logged scores only: no model is loaded
and no data is read, the climatology aside (the band's channels and its
other limit). While a recipe at the line lacks its extra seeds there is no
decision: the report names the seeds to train. A flip calls for the extra
seeds of the recipes in it that lack them, which the report names too;
with them in, re-run once, and the base rule decides. The canonical
model is a finalist in every decision, named with --incumbent (required):
while the gate has no skill limit, its skill is the one a challenger has
to beat, and tied with a challenger whose strict fraction leads by less
than the gap, it stays (`evaluation.finalist_ties`). Every other finalist
is a challenger, whose seeds must meet the challenger condition besides
the gate (`evaluation.challenger`: their pooled rollouts' later-window
energy and enstrophy errors against the real flow's level and largest
bulk-flow offset over all windows, and their multi-start skill score
against the context climatology, as their scoring logged it); a run
scored before those were logged (2026-12-09) is refused as a challenger:
re-score its checkpoint. If a challenger wins
and no flip calls for extra seeds, the report ends with the limits the
gate gets if it becomes canonical, from its seeds that pass
(`evaluation.gate_freeze`, `sensitivity.frozen_limits`), as the config's
`gate` and `challenger`, then each beside the one it replaces
(`sensitivity.limit_changes`), those that got looser named: the
promotion's pull request names them too.

A challenger's seeds must be ones the DVC `train` stage can retrain bit
for bit should one be served (`finalists.check_reproducible`): their
training runs used deterministic GPU kernels (`jax.deterministic_ops=true`)
and weren't resumed; another is refused: train it again. The served seed's
retrain must reproduce its checkpoint (docs/data.md, "The served seed in
the pipeline").

Every run must have been scored under the config's stability and band
limits (its logged params), its rollouts judged against the same stability
reference as every other run's (recorded with them since 2026-12-08, when
the reference became the truth's largest 100-step mean; a run scored
before has none and is refused: re-score its checkpoint), and before the
variants the base rule must reproduce what the scoring logged (every run's
pooled usable fraction and mean CRPS), or the inputs aren't the
decision's.

Usage:
    uv run scripts/evaluation/check_sensitivity.py \\
        --finalist hankel_dmd=<run id> --incumbent hankel_dmd \\
        --finalist flow=<run id>,<run id>,<run id>,<run id>,<run id> ...
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import yaml
from hydra import compose, initialize_config_dir

import mhd_surrogate.utils.hydra_resolvers  # noqa: F401  (before the config resolves)
from mhd_surrogate.evaluation.sensitivity import (
    CRPS,
    FRACTION,
    Finalist,
    LimitChange,
    RuleSettings,
    SeedRule,
    SensitivityReport,
    frozen_limits,
    limit_changes,
    sensitivity,
)
from mhd_surrogate.training.finalists import (
    FinalistRule,
    check_reproducible,
    load_checkpoint,
    recipe_runs,
)
from mhd_surrogate.utils.logging_config import add_log_level_arg, setup_logging
from mlflow import MlflowClient

CONFIGS = Path(__file__).resolve().parents[2] / "configs"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--finalist",
        action="append",
        required=True,
        metavar="NAME=RUN_ID[,RUN_ID...]",
        help="a finalist and the MLflow runs that scored its seeds in full, one for a "
        "closed-form model (repeat for each finalist)",
    )
    parser.add_argument(
        "--incumbent",
        required=True,
        metavar="NAME",
        help="the finalist that is the canonical model's, a finalist in every decision",
    )
    parser.add_argument("--tracking-uri", default="sqlite:///mlruns.db")
    parser.add_argument(
        "--override", action="append", default=[], help="a Hydra override of the config"
    )
    add_log_level_arg(parser)
    return parser.parse_args()


def load_finalist(
    client: MlflowClient,
    spec: str,
    base: RuleSettings,
    tracking_uri: str,
    incumbent: str,
) -> tuple[Finalist, dict[str, dict[str, float]]]:
    """The finalist `spec` names (NAME=RUN_ID[,RUN_ID...]), its runs in seed
    order, each checkpoint named `<name>/seed <seed>` (`<name>` for a
    closed-form model's one run), the incumbent if it is named `incumbent`,
    and what their scorings logged. A challenger's seeds must be
    reproducible (`check_reproducible`)."""
    name, sep, ids = spec.partition("=")
    run_ids = [run_id for run_id in ids.split(",") if run_id]
    if not sep or not name or not run_ids:
        raise ValueError(f"--finalist {spec!r} is not NAME=RUN_ID[,RUN_ID...]")
    seeds = name != incumbent and len(run_ids) > 1
    checkpoints, logged = [], {}
    for checkpoint_name, run_id in recipe_runs(client, name, run_ids):
        if seeds:
            check_reproducible(client, checkpoint_name, run_id)
        checkpoint, logged[checkpoint_name] = load_checkpoint(
            client, checkpoint_name, run_id, base, tracking_uri
        )
        checkpoints.append(checkpoint)
    return Finalist(name, checkpoints, incumbent=name == incumbent), logged


def check_reproduced(report: SensitivityReport, logged: dict[str, dict[str, float]]) -> None:
    """Raise unless the base rule reproduces every run's logged pooled
    usable fraction and mean CRPS."""
    base = {
        name: judgement
        for recipe in report.base.judgements.values()
        for name, judgement in recipe.checkpoints.items()
    }
    mismatches = []
    for name, scores in logged.items():
        judged = {FRACTION: base[name].usable_fraction, CRPS: base[name].crps}
        for key, value in scores.items():
            if not math.isclose(judged[key], value, rel_tol=1e-9, abs_tol=1e-12):
                mismatches.append(f"{name}: {key} {judged[key]:g}, logged {value:g}")
    if mismatches:
        raise ValueError("the base rule doesn't reproduce the scoring: " + "; ".join(mismatches))


def print_report(report: SensitivityReport, seeds: SeedRule) -> None:
    extra = f"seeds {seeds.first}-{seeds.first + seeds.extra - 1}"
    for label, decision in report.decisions:
        if decision.pending:
            winner = f"none yet: train {extra} of {', '.join(decision.pending)}"
        elif decision.winner:
            winner = f"{decision.winner}, serving {decision.served}"
        else:
            winner = "none (no finalist promotable)"
        print(f"\n{label}: winner {winner}")
        if len(decision.tied) > 1:
            print(f"  tied within the CRPS margin: {', '.join(decision.tied)}")
        print(
            f"  {'finalist / checkpoint':<26} {'fraction':>8} {'strict':>7} {'stable':>7} "
            f"{'CRPS':>7}  gate"
        )
        for name in decision.order:
            recipe = decision.judgements[name]
            shown = f"{name} (incumbent)" if recipe.incumbent else name
            print(
                f"  {shown:<26} {'':>8} {recipe.strict_fraction:>7.3f} {'':>7} "
                f"{recipe.crps:>7.4f}  {recipe.passing} of {len(recipe.checkpoints)} pass: "
                f"{recipe.verdict}"
            )
            if len(recipe.checkpoints) == 1 and name in recipe.checkpoints:
                rows = [("  (its one fit)", recipe.checkpoints[name])]
            else:
                rows = [(f"  {c}", j) for c, j in recipe.checkpoints.items()]
            for label_, j in rows:
                gate = "passes" if j.passes else "fails: " + "; ".join(j.failures)
                stable = f"{j.stable_steps:g}" if j.stable_steps_known else f">={j.stable_steps:g}"
                print(
                    f"  {label_:<26} {j.usable_fraction:>8.3f} {j.strict_fraction:>7.3f} "
                    f"{stable:>7} {j.crps:>7.4f}  {gate}"
                )
    flips = report.flips()
    print()
    if report.base.pending:
        print(
            f"no decision yet: train {extra} of {', '.join(report.base.pending)} "
            "(the seed rule), then re-run"
        )
    needed = report.extra_seeds_needed(seeds)
    if flips and needed:
        print(
            f"the decision flips under {', '.join(flips)}: the finalists are inseparable at "
            f"the rule's resolution; train {extra} of {', '.join(needed)}, then re-run once"
        )
    elif flips and not report.base.pending:
        print(
            f"the decision flips under {', '.join(flips)} with every recipe's extra seeds in: "
            f"the base rule's winner, {report.base.winner}, stands; record the flips with the "
            "promotion"
        )
    elif not report.base.pending:
        print(f"the decision holds under all {len(report.decisions) - 1} neighbouring settings")
    served = report.served_changes()
    if served:
        print(f"the winner serves another seed under {', '.join(served)}")
    for label, names in report.verdict_changes().items():
        print(f"gate verdicts change under {label}: {', '.join(names)}")


def print_frozen_limits(
    report: SensitivityReport, finalists: list[Finalist], seeds: SeedRule, evaluation
) -> None:
    """The gate's limits if the winner becomes canonical, for a challenger
    that won with no extra seeds called for."""
    name = report.base.winner
    winner = next((f for f in finalists if f.name == name), None)
    if winner is None or winner.incumbent or report.extra_seeds_needed(seeds):
        return
    recipe = report.base.judgements[name]
    upper, lower = frozen_limits(
        winner,
        recipe,
        dict(evaluation.gate_freeze.margins),
        evaluation.gate_freeze.seed_sds,
        dict(evaluation.gate.max_scores),
        dict(evaluation.gate.min_scores),
        dict(evaluation.challenger.max_scores),
        dict(evaluation.challenger.min_scores),
    )
    frozen = {
        "gate": {"max_scores": upper, "min_scores": lower},
        "challenger": {"max_scores": {}, "min_scores": {}},
    }
    print(
        f"\nif {name} becomes canonical, the evaluation config's limits (frozen from its "
        f"{recipe.passing} checkpoints that pass):\n{yaml.safe_dump(frozen, sort_keys=False)}"
    )
    changes = limit_changes(
        upper,
        lower,
        dict(evaluation.gate.max_scores),
        dict(evaluation.gate.min_scores),
        dict(evaluation.challenger.max_scores),
        dict(evaluation.challenger.min_scores),
    )
    print(format_limit_changes(changes))


def format_limit_changes(changes: list[LimitChange]) -> str:
    """Each frozen limit beside the one it replaces, the looser ones
    marked and named at the end: the promotion's pull request names them."""
    width = max(len(c.key) for c in changes)
    lines = ["against the present limits:"]
    for c in changes:
        bound = "at most" if c.upper else "at least"
        before = "none" if c.present is None else f"{c.present:g}"
        if c.source == "challenger":
            before += " (challenger condition)"
        after = "none" if c.frozen is None else f"{c.frozen:g}"
        mark = "  LOOSER" if c.looser else "  new" if c.present is None else ""
        lines.append(f"  {c.key:<{width}}  {bound:<8}  {before} -> {after}{mark}")
    looser = [c.key for c in changes if c.looser]
    lines.append(
        f"looser: {', '.join(looser)} (name each in the promotion's pull request)"
        if looser
        else "looser: none"
    )
    return "\n".join(lines)


def main() -> None:
    args = parse_args()
    setup_logging(args.log_level)
    with initialize_config_dir(config_dir=str(CONFIGS)):
        cfg = compose("config", overrides=args.override)
    evaluation = cfg.evaluation
    rule = FinalistRule.from_config(evaluation, cfg.data)
    base = rule.settings
    seeds = SeedRule(**evaluation.finalist_seeds)
    client = MlflowClient(tracking_uri=args.tracking_uri)

    finalists, logged = [], {}
    for spec in args.finalist:
        finalist, scores = load_finalist(client, spec, base, args.tracking_uri, args.incumbent)
        finalists.append(finalist)
        logged.update(scores)
    if not any(f.incumbent for f in finalists):
        raise ValueError(f"--incumbent {args.incumbent!r} names none of the finalists")
    neighbours = {knob: list(values) for knob, values in evaluation.sensitivity.items()}
    report = sensitivity(
        finalists,
        base,
        neighbours,
        seeds,
        rule.check,
        rule.gate_max,
        rule.challenger_max,
        rule.challenger_min,
        rule.gate_min,
    )
    check_reproduced(report, logged)
    print(
        f"base rule: usable threshold {base.usable_threshold:g}, stability limit "
        f"{base.max_ratio:g}, band offset {base.max_offset:g}, CRPS margin "
        f"{base.crps_margin:g} (ties broken by a lead of at least {base.strict_min_gap:g} in "
        f"the strict fraction at {base.strict_max_ratio:g}, then the incumbent, then the "
        "CRPS); neighbours one at a "
        f"time: {neighbours}; seed rule: all {seeds.first} seeds pass, or {seeds.extend_at} "
        f"and {seeds.min_total} of {seeds.first + seeds.extra} with the extra ones; a "
        f"challenger's seeds also within {rule.challenger_max} and at least "
        f"{rule.challenger_min}"
    )
    print(
        "fraction and stable: a checkpoint's pooled rollouts' usable fraction and median "
        "stable steps ('>=': only bounded under another stability limit, which orders failing "
        "checkpoints only); strict: their share usable under the strict limit; CRPS: the "
        "multi-start skill's mean, lower first; a finalist's strict and CRPS: the medians "
        "over its checkpoints that pass the gate"
    )
    print_report(report, seeds)
    print_frozen_limits(report, finalists, seeds, evaluation)


if __name__ == "__main__":
    main()
