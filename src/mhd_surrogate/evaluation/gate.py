"""The canonical model's gate: does a retrain still meet the bar?

The DVC pipeline retrains the canonical model whenever its code or params
change, and a retrain that doesn't reproduce the last network is a new draw
of its recipe, which can come out unstable (a deterministic retrain of the
noise-0.1 U-Net did, 2026-10-08). The `gate` stage
(`scripts/evaluation/gate_checkpoint.py`, after `evaluate`) fails `dvc
repro` unless the stored checkpoint's scores (`metrics.json`'s `val`) still
pass what made it canonical (docs/evaluation.md, "The selection rule"):

- every score in `min_scores` at or above its limit: the absolute check,
  the share of the final scoring's pooled rollouts usable
  (`usable_rollout_fraction`, `evaluation.pooled`: stable over all their
  steps and in the climatological drift band), the stored network's own
  rollouts from every start. (The training window around an iterative
  model's kept epoch isn't checked: it estimates, from few rollouts of
  neighboring networks, what the pooled rollouts measure of the network
  itself.)
- every score in `max_scores` at or below its limit: the relative physics
  scores, the median over the pooled rollouts.

Once an iterative model is canonical, `max_scores` also limit its mean CRPS
and the absolute limits it met as a challenger join both (the later
windows' energy and enstrophy errors, the bulk flow's largest window
offset, the skill score against the context).

The gate reads `metrics.json` alone: the `evaluate` stage's rollouts are
what it judges, so it neither loads the model nor reads the data.

The absolute check counts rollouts rather than taking a typical one: a
rollout that blows up or drifts is a broken forecast, served to whoever
asks for that context and seed, whichever check it fails. The `max_scores`
limits are relative to the canonical model's scores, a typical rollout's
against it, so they're checked on the medians.

The limits are frozen when a model becomes canonical
(`sensitivity.frozen_limits`): the relative ones from its validation scores
then, the median over its recipe's seeds that pass plus the larger of the
margin a replacement may be worse by (0.03 on the energy and enstrophy
errors, 0.05 on the spectrum distances, 0.005 on the mean CRPS) and three
standard deviations over those seeds (a closed-form model's one fit: its
score plus the margin, and none on the CRPS), and the absolute ones as they
are. Not the latest `metrics.json`: limits that followed every
retrain would let each one get a margin worse than the last. Replacing the
canonical model stays a human decision; this checks that a retrain of it
still meets the bar that decision set.

The evaluate stage writes each member's own scores of the forecast from the
context's end to `metrics.json` too, in groups `val.member_<seed>`
(`member_group`), for an ensemble of more than one: reported, not gated.
"""

from __future__ import annotations

import math
from collections.abc import Mapping


def member_group(prefix: str, seed: int) -> str:
    """The `metrics.json` group of an ensemble member's own scores."""
    return f"{prefix}.member_{seed}"


def gate_failures(
    val_scores: Mapping[str, float],
    max_scores: Mapping[str, float],
    min_scores: Mapping[str, float] | None = None,
) -> list[str]:
    """Why the model fails the gate, one line per failed check; empty if it
    passes. `val_scores` are its validation scores (`metrics.json`'s
    `val`). A score that is missing or NaN (undefined, e.g. left out of
    `metrics.json`) fails its check."""
    failures: list[str] = []
    for key, limit in (min_scores or {}).items():
        value = val_scores.get(key, math.nan)
        if not value >= limit:
            failures.append(
                f"{key} {value:.4g} under its limit {limit:g}" + _counts(key, val_scores)
            )
    for key, limit in max_scores.items():
        value = val_scores.get(key, math.nan)
        if not value <= limit:
            failures.append(f"{key} {value:.4g} over its limit {limit:g}")
    return failures


def _counts(key: str, scores: Mapping[str, float]) -> str:
    """For the pooled rollouts' share: how many of them failed which check."""
    if key != "usable_rollout_fraction" or "rollouts" not in scores:
        return ""
    return (
        f" ({scores.get('usable_rollouts', math.nan):g} of {scores['rollouts']:g} rollouts "
        f"usable: {scores.get('stable_rollouts', math.nan):g} stable over "
        f"{scores.get('rollout_steps', math.nan):g} steps, "
        f"{scores.get('in_band_rollouts', math.nan):g} in the drift band)"
    )
