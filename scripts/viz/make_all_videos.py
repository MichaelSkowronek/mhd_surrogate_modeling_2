"""Render a video for every dataset, in parallel.

Each dataset's video is completely independent, so this dispatches them in
parallel via mhd_surrogate.utils.parallel (see its docstring for how, and
docs/infrastructure.md's "Parallel backends" for which backend suits which
workload).

Dataset names come from configs/analysis/split.yaml (same source as
scripts/analysis/run_all_checks.py), not from --store directly, so the set of
datasets stays consistent with the rest of the suite (and re16k_t400_5, the
model's held-out test set, stays excluded).

Usage:
    uv run scripts/viz/make_all_videos.py
    uv run scripts/viz/make_all_videos.py --field speed --stride 2 --fps 30
    uv run scripts/viz/make_all_videos.py --dataset re16k_t400_0 --workers 2
"""

from __future__ import annotations

import argparse
import logging
import os
import time
from pathlib import Path

import yaml

from mhd_surrogate.analysis.summary import filter_datasets
from mhd_surrogate.utils.logging_config import add_log_level_arg, setup_logging
from mhd_surrogate.utils.parallel import add_backend_args, log_failures, run_parallel

log = logging.getLogger(__name__)

DEFAULT_CONFIG = Path("configs/analysis/split.yaml")
DEFAULT_STORE = Path("data/processed/re16k_t400.zarr")
DEFAULT_OUT_DIR = Path("reports/videos")
FIELDS = ["vorticity", "u_x", "u_y", "speed"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument(
        "--dataset",
        action="append",
        default=None,
        help="Limit to this dataset (repeatable); default: all configured datasets",
    )
    parser.add_argument("--store", type=Path, default=DEFAULT_STORE)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--field", choices=FIELDS, default="vorticity")
    parser.add_argument("--stride", type=int, default=1, help="Render every Nth time step")
    parser.add_argument("--fps", type=int, default=24)
    add_backend_args(parser)
    add_log_level_arg(parser)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    setup_logging(args.log_level)
    config = yaml.safe_load(args.config.read_text())
    dataset_names = filter_datasets(config["datasets"], args.dataset)
    workers = args.workers or os.cpu_count()

    jobs = [
        (
            "viz/make_video.py",
            [
                "--dataset",
                name,
                "--store",
                str(args.store),
                "--out-dir",
                str(args.out_dir),
                "--field",
                args.field,
                "--stride",
                str(args.stride),
                "--fps",
                str(args.fps),
            ],
            name,
        )
        for name in dataset_names
    ]
    log.info(
        "rendering %d videos (field=%s) with %d workers (%s backend)...",
        len(jobs),
        args.field,
        workers,
        args.backend,
    )

    start = time.monotonic()
    results = run_parallel(jobs, workers, args.backend)
    elapsed = time.monotonic() - start

    failures = log_failures(results)
    log.info("%d/%d videos ok in %.1fs", len(results) - len(failures), len(results), elapsed)

    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
