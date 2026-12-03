"""Compute the context climatology's CRPS from every multi-start start to
the end of the validation dataset: the reference of the
`multistart_context_crpss_*` skill scores
(`mhd_surrogate.evaluation.reference`), the `context_reference_crps` DVC
stage.

Each start's members are the data config's `context_steps` frames of its
`val_dataset` before it, the context its forecast is given; the starts are
the multi-start rule's (`protocol.skill_starts`, the evaluation config's
`multistart`); the truth is in units of the normalization stats' std. Only
the validation dataset is read (the final evaluation computes the test
dataset's own then). Prints the reference's mean over the multi-start
frames and what the skill threshold is as a skill score against it, and
writes it as a JSON artifact for the scoring to load.

Usage:
    uv run scripts/evaluation/compute_context_reference_crps.py
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import yaml
import zarr

from mhd_surrogate.data.normalization import NormalizationStats
from mhd_surrogate.evaluation.protocol import skill_starts
from mhd_surrogate.evaluation.reference import context_reference_crps
from mhd_surrogate.utils.logging_config import add_log_level_arg, setup_logging

log = logging.getLogger(__name__)

DEFAULT_DATA = Path("configs/data/re16k.yaml")
DEFAULT_EVALUATION = Path("configs/evaluation/default.yaml")
DEFAULT_NORMALIZATION = Path("configs/normalization/per_channel.yaml")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--evaluation", type=Path, default=DEFAULT_EVALUATION)
    parser.add_argument("--normalization", type=Path, default=DEFAULT_NORMALIZATION)
    add_log_level_arg(parser)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    setup_logging(args.log_level)

    cfg = yaml.safe_load(args.config.read_text())
    evaluation = yaml.safe_load(args.evaluation.read_text())
    normalization = yaml.safe_load(args.normalization.read_text())
    val, context_steps = cfg["val_dataset"], cfg["context_steps"]
    if val == cfg["test_dataset"] or val in cfg["train_datasets"]:
        raise ValueError("val_dataset must be neither the test dataset nor a training dataset")

    stats = NormalizationStats.load(normalization["stats_path"])
    if set(stats.source_datasets) != set(cfg["train_datasets"]):
        raise ValueError(f"{normalization['stats_path']} is stale: recompute it (dvc repro)")
    scale = stats.effective_std(normalization["std_mode"])

    truth = zarr.open_group(store=cfg["zarr_store"], mode="r")[val]
    multistart = evaluation["multistart"]
    starts = skill_starts(truth.shape[0], context_steps, multistart["stride"], multistart["leads"])
    log.info("%d starts of %s, %d frames of context each", len(starts), val, context_steps)
    reference = context_reference_crps(truth, val, context_steps, starts, scale)

    crps = reference.at(starts, multistart["leads"])
    threshold = evaluation["skill_threshold"]
    print(f"{val}: {len(starts)} starts, frames {starts[0]}-{starts[-1]}, {context_steps} members")
    print(
        f"context climatology CRPS over the multi-start frames: mean {crps.mean():.4f}, "
        f"per start {crps.mean(axis=1).min():.4f}-{crps.mean(axis=1).max():.4f}, "
        f"lead 1 {crps[:, 0].mean():.4f}"
    )
    print(f"skill threshold {threshold}: skill score {1 - threshold / crps.mean():.3f} against it")

    path = Path(evaluation["context_reference"]["path"])
    reference.save(path)
    log.info("wrote %s", path)


if __name__ == "__main__":
    main()
