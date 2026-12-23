"""Hyperparameter search: Ray Tune trials of train.py, proposed by Optuna.

Each trial is a full training run (`training/run.py`, as train.py does it)
with hyperparameters sampled from `configs/search/<name>.yaml`'s space by
Optuna's TPE sampler. Its result is its final scoring, what a finalist's
seeds are judged by. Everything is decided on the validation dataset; the
test dataset is never read.

At the end it prints the trials, best first, and the finalists: the trials
whose recipes get seeds 0-4 next (`evaluation.finalist_trials`;
docs/evaluation.md, "Which trials become finalists"). A trial's own run
isn't one of its recipe's seeds.

If the search config asks for pruning (`search.pruning`), ASHA stops the
trials whose best validation so far falls behind (see
`training/tuning.py`), and the search is exploratory: it picks no
finalists, since early validations say little about where a network ends.

MLflow: the search is a parent run (`<model> search`, holding the search
config and, at the end, the best trial's values and scores, the table of the
trials, `trials.json`, and the finalists' run ids as the tags `finalists` and
`finalists_next`), each trial a nested child run tagged with the search's
`sweep` name, like a Hydra multirun's, and with whether it passes
(`finalist_checks`). Pruned trials' runs are marked KILLED and tagged
`pruned`; a trial still running when the search's time budget
(`search.time_budget_s`) ran out is marked KILLED and tagged `time_budget`.

Usage:
    uv run --extra gpu --extra ray scripts/training/tune.py
    uv run --extra gpu --extra ray scripts/training/tune.py search=unet model=unet \\
        search.num_samples=8 model.training.max_epochs=30 search.time_budget_s=9000
"""

from __future__ import annotations

import logging
import math
import os
from pathlib import Path

# As in train.py: the trials share the GPU with the desktop (and each
# other), so JAX allocates on demand. Ray workers inherit the environment.
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

import hydra  # noqa: E402
from hydra.core.hydra_config import HydraConfig  # noqa: E402
from omegaconf import DictConfig, OmegaConf  # noqa: E402

import mhd_surrogate.utils.hydra_resolvers  # noqa: E402, F401  (before @hydra.main resolves)
import mlflow  # noqa: E402
from mhd_surrogate.training.tracking import tracked_run  # noqa: E402
from mhd_surrogate.training.tuning import (  # noqa: E402
    METRIC,
    MODE,
    PASSES,
    close_stopped_runs,
    default_point,
    final_score_optuna,
    pick_finalists,
    recording_asha,
    run_trial,
    search_rule,
    search_space,
    summary_rows,
    trial_settings,
)
from mhd_surrogate.utils.parallel import init_ray  # noqa: E402

log = logging.getLogger(__name__)


@hydra.main(config_path="../../configs", config_name="tune")
def main(cfg: DictConfig) -> None:
    hydra_cfg = HydraConfig.get()
    output_dir = Path(hydra_cfg.runtime.output_dir).resolve()
    log_file = output_dir / f"{hydra_cfg.job.name}.log"
    search = cfg.search
    # Every trial builds the rule too: fail here, not in each of them.
    search_rule(cfg)
    if search.pruning:
        log.warning("ASHA prunes this search's trials: it is exploratory and picks no finalists")
    resolved = OmegaConf.to_container(cfg, resolve=True)
    resolved.pop("resume")
    # What each trial trains from: the training config without the search.
    base_config = {k: v for k, v in resolved.items() if k != "search"}
    sweep = f"tune-{output_dir.parent.name}-{output_dir.name}"

    with tracked_run(
        cfg.mlflow.tracking_uri,
        cfg.mlflow.experiment_name,
        resolved,
        log_file=log_file,
        run_name=f"{cfg.model.name} search",
    ) as parent:
        mlflow.set_tags({"sweep": sweep, "search": "true"})
        results, pruned = _search(cfg, base_config, output_dir, sweep, parent.info.run_id)

        closed = close_stopped_runs(results, cfg.mlflow.tracking_uri, pruned)
        if search.pruning:
            log.info("%d of %d trials pruned by ASHA", len(closed["pruned"]), len(results))
        if closed["time_budget"]:
            log.warning(
                "time budget of %s s reached: %d running trial(s) stopped before the end",
                search.time_budget_s,
                len(closed["time_budget"]),
            )
            mlflow.set_tag("time_budget_reached", "true")
        space = OmegaConf.to_container(search.space)
        params = list(space)
        rows = summary_rows(results, params)
        mlflow.log_dict({"trials": rows}, "trials.json")
        _print_table(rows)
        if not rows or rows[0]["score"] is None:
            log.warning("no trial reached its final scoring")
            return
        best = rows[0]
        mlflow.log_params({f"best.{k}": best[k] for k in params})
        mlflow.log_metrics(
            {
                "best.selection_score": best["score"],
                "best.multistart_crps_mean": best["crps"],
                "best.usable_rollout_fraction": best["usable_fraction"],
            }
        )
        mlflow.set_tag("best_run_id", best["run_id"])
        if search.pruning:
            print("\nno finalists: a pruned search is exploratory")
            return
        _report_finalists(rows, space, cfg.evaluation.finalist_trials)


def _report_finalists(rows: list[dict], space: dict[str, dict], trials: DictConfig) -> None:
    """Print the trials whose recipes get the finalists' seeds, and tag the
    search's run with their runs."""
    first, after = pick_finalists(rows, trials.first, trials.extra)
    passing = sum(r["outcome"] == PASSES for r in rows)
    print(f"\n{passing} of {len(rows)} trials pass the gate and the challenger condition")
    for tag, heading, picked in (
        ("finalists", "finalists, trained with seeds 0-4 next", first),
        ("finalists_next", "next, only if none of those ends up promotable", after),
    ):
        mlflow.set_tag(tag, ",".join(r["run_id"] for r in picked))
        print(f"{heading}: {'none' if not picked else ''}")
        for row in picked:
            settings = trial_settings({name: row[name] for name in space}, space)
            overrides = " ".join(f"{k}={v}" for k, v in settings.items())
            print(f"  {row['run_id']}  CRPS {row['crps']:.4f}  {overrides}")


def _search(cfg: DictConfig, base_config: dict, output_dir: Path, sweep: str, parent_id: str):
    """Run the trials; returns their Ray Tune results and the ids of the
    ones ASHA stopped."""
    search = cfg.search
    resources = search.resources_per_trial
    ray = init_ray()
    try:
        from ray import tune

        space = OmegaConf.to_container(search.space)
        trainable = tune.with_resources(
            tune.with_parameters(
                run_trial,
                base_config=base_config,
                space=space,
                root=str(Path.cwd()),
                output_dir=str(output_dir / "trials"),
                tags={"sweep": sweep, "mlflow.parentRunId": parent_id},
            ),
            {
                "cpu": resources.cpu,
                "gpu": resources.gpu,
                "memory": int(resources.memory_gb * 1024**3),
            },
        )
        asha = None
        if search.pruning:
            # One Tune iteration per validation. ASHA also stops a trial that
            # reaches max_t, which at the last validation would kill it before
            # its final checkpoint and scoring: one past the last one, it never
            # does (and the rungs are the same).
            training = cfg.model.training
            max_t = math.ceil(training.max_epochs / training.eval_every) + 1
            asha = recording_asha(
                time_attr="training_iteration",
                max_t=max_t,
                grace_period=min(search.pruning.grace_period, max_t - 1),
                reduction_factor=search.pruning.reduction_factor,
            )
        tuner = tune.Tuner(
            trainable,
            param_space=search_space(space),
            tune_config=tune.TuneConfig(
                metric=METRIC,
                mode=MODE,
                # Optuna's first trial is the configuration's own values, so
                # the defaults are one of the trials.
                search_alg=final_score_optuna(
                    points_to_evaluate=[default_point(base_config, space)]
                    if search.evaluate_defaults
                    else None,
                    seed=search.seed,
                ),
                scheduler=asha,  # None: every trial runs to its end
                num_samples=search.num_samples,
                max_concurrent_trials=search.max_concurrent_trials,
                # Tune's own wall-clock cap: when it runs out, the running
                # trials are stopped and no new ones are started.
                time_budget_s=search.time_budget_s,
            ),
            run_config=tune.RunConfig(storage_path=str(output_dir / "ray"), name="search"),
        )
        return tuner.fit(), asha.stopped if asha else set()
    finally:
        ray.shutdown()


def _print_table(rows: list[dict]) -> None:
    """The search's result table, best first (report output, not logging)."""
    if not rows:
        return
    columns = list(rows[0])

    def fmt(value) -> str:
        if isinstance(value, float):
            return f"{value:.4g}"
        return str(value)

    widths = {c: max(len(c), *(len(fmt(r[c])) for r in rows)) for c in columns}
    print("  ".join(c.ljust(widths[c]) for c in columns))
    for row in rows:
        print("  ".join(fmt(row[c]).ljust(widths[c]) for c in columns))


if __name__ == "__main__":
    main()
