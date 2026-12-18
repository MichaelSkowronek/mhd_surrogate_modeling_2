"""Gate a stored checkpoint's scores: the DVC `gate` stage.

Runs after the `evaluate` stage and fails (exit status 1, so `dvc repro`
stops and leaves the stage stale) unless the checkpoint's validation scores
in `<export.dir>/metrics.json` still meet the bar that made it canonical:
`evaluation.gate.min_scores` (the absolute limits: the share of the
pooled rollouts usable) and `evaluation.gate.max_scores` (the relative
physics scores, medians over the pooled rollouts; see
src/mhd_surrogate/evaluation/gate.py). Writes the verdict, with the length
of the rollouts it judged, the server's limit, to `<export.dir>/gate.json`
either way. Reads nothing but the scores: the `evaluate` stage rolled the
model out.

Usage:
    uv run dvc repro gate
    uv run scripts/evaluation/gate_checkpoint.py export.dir=models/unet
"""

from __future__ import annotations

import logging
import sys

import hydra
from omegaconf import DictConfig

import mhd_surrogate.utils.hydra_resolvers  # noqa: F401  (before @hydra.main resolves)
from mhd_surrogate.training.gating import run_gate

log = logging.getLogger(__name__)


@hydra.main(config_path="../../configs", config_name="config")
def main(cfg: DictConfig) -> None:
    result = run_gate(cfg)
    scores = result.scores
    if "rollouts" in scores:
        print(
            f"{scores['usable_rollouts']:g} of {scores['rollouts']:g} pooled "
            f"{scores['rollout_steps']:g}-step rollouts usable "
            f"({scores['stable_rollouts']:g} stable, {scores['in_band_rollouts']:g} in the "
            "drift band)"
        )
    if result.passed:
        print("gate passed")
        return
    for failure in result.failures:
        print(f"gate failed: {failure}")
    sys.exit(1)


if __name__ == "__main__":
    main()
