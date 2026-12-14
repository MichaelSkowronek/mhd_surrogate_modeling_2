"""Run the full analysis suite across datasets, in parallel, and build a
cross-dataset comparison table from the JSON summaries each check writes.

Each (script, dataset) pair is completely independent, so this dispatches
them in parallel via mhd_surrogate.utils.parallel, on a choice of backend
(--backend sequential|processes|ray; see its docstring, and
docs/infrastructure.md's "Parallel backends" for measured timings).

Usage:
    uv run scripts/analysis/run_all_checks.py
    uv run scripts/analysis/run_all_checks.py --dataset re16k_t400_0 --dataset re16k_t400_1
    uv run scripts/analysis/run_all_checks.py --script check_split.py --workers 4
    uv run scripts/analysis/run_all_checks.py --backend ray
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import os
import time
from pathlib import Path
from typing import Any

import yaml

from mhd_surrogate.analysis.summary import DEFAULT_SUMMARY_DIR, filter_datasets
from mhd_surrogate.utils.logging_config import add_log_level_arg, setup_logging
from mhd_surrogate.utils.parallel import add_backend_args, log_failures, run_parallel

log = logging.getLogger(__name__)

SCRIPTS = [
    "check_split.py",
    "check_divergence.py",
    "check_vorticity.py",
    "check_spectrum.py",
    "check_autocorrelation.py",
    "check_stationarity.py",
]
DEFAULT_CONFIG = Path("configs/analysis/split.yaml")
# Subdirectory of scripts/ holding the SCRIPTS above; --script takes bare filenames.
SCRIPTS_SUBDIR = "analysis"
# Peak memory per job, measured on the largest dataset (re16k_t400_0, 1248
# steps): check_autocorrelation peaks at 2.2 GB, the other five at 0.2-0.4 GB.
# Used by the Ray backend to cap how many jobs run at once by memory (12
# autocorrelation jobs at once would exceed a 16 GB machine); see
# utils.parallel.run_parallel. Margins included.
HEAVY_JOB_GB = {"check_autocorrelation.py": 2.5}
LIGHT_JOB_GB = 0.5
JOB_MEMORY_GB = {
    f"{SCRIPTS_SUBDIR}/{script}": HEAVY_JOB_GB.get(script, LIGHT_JOB_GB) for script in SCRIPTS
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument(
        "--dataset",
        action="append",
        default=None,
        help="Limit to this dataset (repeatable); default: all configured datasets",
    )
    parser.add_argument(
        "--script",
        action="append",
        default=None,
        choices=SCRIPTS,
        help="Limit to this check script (repeatable); default: all of them",
    )
    parser.add_argument("--summary-dir", type=Path, default=DEFAULT_SUMMARY_DIR)
    add_backend_args(parser)
    add_log_level_arg(parser)
    return parser.parse_args()


def discover_dataset_names(summary_dir: Path) -> list[str]:
    """Dataset names with at least one summary on disk, from `<dataset>__<script>.json`.

    Used for the comparison table so a partial/subset run (e.g. re-checking
    one dataset) extends the table with fresh numbers for that dataset
    rather than silently dropping every other dataset's row.
    """
    names = {path.name.split("__", 1)[0] for path in summary_dir.glob("*__*.json")}
    return sorted(names)


def build_comparison_table(dataset_names: list[str], summary_dir: Path) -> list[dict[str, Any]]:
    """One row per dataset, pulling headline scalars out of each check's
    summary; the full nested detail stays in the JSON files themselves.
    """
    rows = []
    for name in dataset_names:
        row: dict[str, Any] = {"dataset": name}
        summaries = {}
        for script in SCRIPTS:
            path = summary_dir / f"{name}__{Path(script).stem}.json"
            if path.exists():
                summaries[Path(script).stem] = json.loads(path.read_text())

        split = summaries.get("check_split")
        if split:
            row["n_steps"] = split["n_steps"]

        vorticity = summaries.get("check_vorticity")
        if vorticity:
            row["enstrophy_mean"] = round(vorticity["enstrophy"]["mean"], 4)

        divergence = summaries.get("check_divergence")
        if divergence:
            row["div_normalized_mean"] = round(divergence["normalized_mean"], 4)

        autocorr = summaries.get("check_autocorrelation")
        if autocorr:
            row["ux_tau_int"] = round(autocorr["field"]["u_x"]["tau_int"], 2)
            n_eff = autocorr["field"]["u_x"]["n_eff"]
            row["ux_n_eff"] = round(n_eff, 1) if n_eff is not None else None

        stationarity = summaries.get("check_stationarity")
        if stationarity:
            before = stationarity["first"]["u_x"]["mean"]
            after = stationarity["second"]["u_x"]["mean"]
            row["ux_mean_half_change"] = round((after - before) / abs(before), 4)

        rows.append(row)
    return rows


def _sorted_columns(rows: list[dict[str, Any]]) -> list[str]:
    columns = {key for row in rows for key in row}
    return sorted(columns, key=lambda c: (c != "dataset", c))


def print_table(rows: list[dict[str, Any]]) -> None:
    if not rows:
        print("no summaries found")
        return
    columns = _sorted_columns(rows)
    widths = {c: max(len(c), max(len(str(row.get(c, ""))) for row in rows)) for c in columns}
    print("  ".join(c.ljust(widths[c]) for c in columns))
    for row in rows:
        print("  ".join(str(row.get(c, "")).ljust(widths[c]) for c in columns))


def write_csv(rows: list[dict[str, Any]], path: Path) -> None:
    if not rows:
        return
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=_sorted_columns(rows))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    args = parse_args()
    setup_logging(args.log_level)
    config = yaml.safe_load(args.config.read_text())
    dataset_names = filter_datasets(config["datasets"], args.dataset)
    scripts = args.script or SCRIPTS
    workers = args.workers or os.cpu_count()

    jobs = [
        (
            f"{SCRIPTS_SUBDIR}/{script}",
            [
                "--config",
                str(args.config),
                "--dataset",
                name,
                "--summary-dir",
                str(args.summary_dir),
            ],
            name,
        )
        # Dataset-major order: all checks for one dataset, then the next. The
        # backends without memory-aware scheduling run jobs in this order, and
        # script-major order would queue every memory-heavy autocorrelation
        # job back to back and run many at once.
        for name in dataset_names
        for script in scripts
    ]
    log.info(
        "running %d jobs (%d scripts x %d datasets) with %d workers (%s backend)...",
        len(jobs),
        len(scripts),
        len(dataset_names),
        workers,
        args.backend,
    )

    start = time.monotonic()
    results = run_parallel(jobs, workers, args.backend, JOB_MEMORY_GB)
    elapsed = time.monotonic() - start

    failures = log_failures(results)
    log.info("%d/%d jobs ok in %.1fs", len(results) - len(failures), len(results), elapsed)

    print("\n=== comparison table ===")
    # Every dataset with a summary on disk, not just this run's (possibly a
    # subset): a partial run refreshes its rows without dropping the rest.
    rows = build_comparison_table(discover_dataset_names(args.summary_dir), args.summary_dir)
    print_table(rows)
    csv_path = args.summary_dir / "comparison.csv"
    write_csv(rows, csv_path)
    log.info("wrote %s", csv_path)

    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
