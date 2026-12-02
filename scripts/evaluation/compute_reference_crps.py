"""Compute the probabilistic climatology's CRPS against every scored frame of
the validation dataset: the reference of the CRPS skill scores
(`mhd_surrogate.evaluation.reference`), the `reference_crps` DVC stage.

The members are every `reference.member_stride`-th frame of the data
config's `train_datasets`; the truth is its `val_dataset` from
`context_steps` on, in units of the normalization stats' std. The test
dataset is never read (the final evaluation computes its own reference
against the test truth then). Prints the reference's range and what the
skill threshold is as a CRPS skill score against it, and writes it as a
JSON artifact for the scoring to load.

Usage:
    uv run scripts/evaluation/compute_reference_crps.py
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import numpy as np
import yaml
import zarr

from mhd_surrogate.data.normalization import NormalizationStats
from mhd_surrogate.evaluation.reference import read_members, reference_crps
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
    train, val = cfg["train_datasets"], cfg["val_dataset"]
    if cfg["test_dataset"] in train or val in train or val == cfg["test_dataset"]:
        raise ValueError("train_datasets, val_dataset and test_dataset must be disjoint")

    stats = NormalizationStats.load(normalization["stats_path"])
    if set(stats.source_datasets) != set(train):
        raise ValueError(f"{normalization['stats_path']} is stale: recompute it (dvc repro)")
    scale = stats.effective_std(normalization["std_mode"])
    stride = evaluation["reference"]["member_stride"]

    root = zarr.open_group(store=cfg["zarr_store"], mode="r")
    members = read_members([root[name] for name in train], stride, scale)
    log.info("%d members, every %d frames of %s", len(members), stride, ", ".join(train))
    reference = reference_crps(members, root[val], val, cfg["context_steps"], scale, stride, train)

    crps = np.asarray(reference.crps)
    threshold = evaluation["skill_threshold"]
    print(f"{val}: {len(crps)} frames from {reference.first_frame}, {reference.n_members} members")
    print(f"climatology CRPS: mean {crps.mean():.4f}, range {crps.min():.4f}-{crps.max():.4f}")
    print(f"skill threshold {threshold}: CRPS skill score {1 - threshold / crps.mean():.3f}")

    path = Path(evaluation["reference"]["path"])
    reference.save(path)
    log.info("wrote %s", path)


if __name__ == "__main__":
    main()
