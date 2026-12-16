"""Compare runs' multi-start skill with a paired block bootstrap over the
starts.

A run's final scoring logs every start's CRPS curve as the artifact
`multistart/<dataset>.json` (src/mhd_surrogate/training/scoring.py). For
networks whose skills are closer than their intervals (epochs of a run,
seeds of a recipe), this resamples the same starts for every run
(src/mhd_surrogate/evaluation/bootstrap.py) and prints how often each ranks
first by the selection rule's skill, the lower CRPS averaged over the
starts and the leads, with the interval of their difference. It compares
networks, never recipes: two seeds of one recipe can differ by many times
what the bootstrap resolves (flow matching run 1 and seed 43: six times its
sd), so finalist recipes are compared by their seeds
(src/mhd_surrogate/evaluation/sensitivity.py). Each run's reported skill
horizon is printed too, with its interval. The horizon's threshold and the
bootstrap come from configs/evaluation/default.yaml, as the scoring's did.

Usage:
    uv run scripts/evaluation/compare_multistart.py RUN_ID RUN_ID [RUN_ID ...]
    uv run scripts/evaluation/compare_multistart.py RUN_ID RUN_ID --dataset train.re16k_t400_0
"""

from __future__ import annotations

import argparse
import itertools
import logging
import sys
from pathlib import Path

import numpy as np
import yaml

import mlflow
from mhd_surrogate.evaluation.bootstrap import BlockBootstrap
from mhd_surrogate.evaluation.metrics import skill_horizon
from mhd_surrogate.utils.logging_config import add_log_level_arg, setup_logging
from mlflow import MlflowClient

log = logging.getLogger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("runs", nargs="+", help="MLflow run ids (at least two)")
    parser.add_argument("--dataset", default="val", help="val or train.<dataset>")
    parser.add_argument("--tracking-uri", default="sqlite:///mlruns.db")
    parser.add_argument("--config", type=Path, default=Path("configs/evaluation/default.yaml"))
    add_log_level_arg(parser)
    args = parser.parse_args()
    setup_logging(args.log_level)
    if len(args.runs) < 2:
        sys.exit("compare at least two runs")

    config = yaml.safe_load(args.config.read_text())
    threshold = config["skill_threshold"]
    bootstrap = BlockBootstrap(**config["multistart"]["bootstrap"])
    mlflow.set_tracking_uri(args.tracking_uri)
    client = MlflowClient(args.tracking_uri)
    names, curves, starts = [], [], None
    for run_id in args.runs:
        path = f"multistart/{args.dataset}.json"
        log.info("reading %s of run %s", path, run_id)
        record = mlflow.artifacts.load_dict(f"runs:/{run_id}/{path}")
        if starts is not None and record["starts"] != starts:
            sys.exit(f"run {run_id} was scored from other starts: {record['starts']}")
        starts = record["starts"]
        names.append(f"{client.get_run(run_id).info.run_name} ({run_id[:8]})")
        curves.append(np.asarray(record["crps"]))

    print(
        f"{args.dataset}: {len(starts)} starts ({starts[0]}-{starts[-1]}), "
        f"{curves[0].shape[1]} leads; {bootstrap.resamples} resamples of runs of "
        f"{bootstrap.block} starts"
    )
    for name, curve in zip(names, curves):
        averaged = curve.mean(axis=0)
        mean_low, mean_high = bootstrap.mean_interval(curve)
        low, high = bootstrap.interval(curve, threshold)
        print(
            f"  {name}: mean CRPS {averaged.mean():.4f} [{mean_low:.4f}, {mean_high:.4f}], "
            f"horizon {skill_horizon(averaged, threshold)} [{low:g}, {high:g}]"
        )
    for (a, curve_a), (b, curve_b) in itertools.combinations(zip(names, curves), 2):
        result = bootstrap.compare(curve_a, curve_b)
        low, high = result.difference
        print(
            f"  {a} vs {b}: first in {result.a_first:.0%} / {result.b_first:.0%} of the "
            f"resamples, mean CRPS difference [{low:+.4f}, {high:+.4f}]"
        )


if __name__ == "__main__":
    main()
