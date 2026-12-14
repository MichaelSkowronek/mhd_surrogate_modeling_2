"""How much of the multi-start skill is noise: a block bootstrap over the
starts.

The multi-start skill (`selection.start_ensembles`) averages a CRPS curve
over a dataset's starts, every 20 frames of one trajectory of the flow.
Neighbouring starts share its events, so their curves aren't independent
draws; a circular block bootstrap (Politis & Romano 1992) resamples them in
runs of `block` consecutive starts, wrapping around the last, which keeps
that dependence: a resample is ceil(S / block) such runs, cut to the S
starts. Seeded, so a score computed from it reproduces.

- `BlockBootstrap.mean_interval`: the spread over the resamples of the
  CRPS averaged over the starts and the leads, the selection rule's skill
  (the final scoring's `multistart_crps_mean_p05` and `_p95`).
- `BlockBootstrap.interval`: the same of the capped skill horizon
  (`multistart_crps_skill_horizon_p05` and `_p95`), reported, not
  selected on.
- `BlockBootstrap.compare`: two networks' per-start curves resampled
  together, the same starts in every resample, and how often each ranks
  first by the selection rule's skill, the lower mean CRPS: for networks
  closer than their intervals (`scripts/evaluation/compare_multistart.py`).

The bootstrap measures one network's skill on the validation dataset's
starts, not what a recipe gives: retraining with another seed moves the
mean CRPS by several times its interval, so recipes are compared by their
seeds (`sensitivity.py`), never by this.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from mhd_surrogate.evaluation.metrics import skill_horizon


@dataclass(frozen=True)
class BlockBootstrap:
    """`resamples` circular block resamples of runs of `block` consecutive
    starts, drawn from `seed` (the defaults: configs/evaluation's
    `multistart.bootstrap`)."""

    block: int = 8
    resamples: int = 1000
    seed: int = 0

    def __post_init__(self) -> None:
        for name in ("block", "resamples"):
            if getattr(self, name) < 1:
                raise ValueError(f"{name} must be >= 1, got {getattr(self, name)}")

    def indices(self, n_starts: int) -> np.ndarray:
        """The starts of every resample, (resamples, n_starts) indices."""
        if n_starts < 1:
            raise ValueError(f"no starts to resample, got {n_starts}")
        runs = -(-n_starts // self.block)
        rng = np.random.default_rng(self.seed)
        first = rng.integers(0, n_starts, size=(self.resamples, runs, 1))
        indices = (first + np.arange(self.block)) % n_starts
        return indices.reshape(self.resamples, -1)[:, :n_starts]

    def averaged(self, curves: np.ndarray) -> np.ndarray:
        """Each resample's curve averaged over its starts, (resamples, L),
        from per-start `curves`, (S, L)."""
        curves = np.asarray(curves, dtype=np.float64)
        return curves[self.indices(len(curves))].mean(axis=1)

    def means(self, curves: np.ndarray) -> np.ndarray:
        """Each resample's CRPS averaged over its starts and the leads,
        (resamples,), from per-start `curves`, (S, L)."""
        return self.averaged(curves).mean(axis=1)

    def mean_interval(
        self, curves: np.ndarray, percentiles: tuple[float, float] = (5, 95)
    ) -> tuple[float, float]:
        """The `percentiles` of the CRPS averaged over the starts and the
        leads over the resamples of the per-start `curves`."""
        low, high = np.percentile(self.means(curves), percentiles)
        return float(low), float(high)

    def interval(
        self, curves: np.ndarray, threshold: float, percentiles: tuple[float, float] = (5, 95)
    ) -> tuple[float, float]:
        """The `percentiles` of the skill horizon of the averaged curve, capped
        at its length, over the resamples of the per-start `curves`."""
        horizons = [skill_horizon(curve, threshold) for curve in self.averaged(curves)]
        low, high = np.percentile(horizons, percentiles)
        return float(low), float(high)

    def compare(
        self,
        curves_a: np.ndarray,
        curves_b: np.ndarray,
        percentiles: tuple[float, float] = (5, 95),
    ) -> Comparison:
        """How two models' multi-start skills compare over the same
        resamples of their per-start `curves`, (S, L) each, from the same
        starts and leads (`Comparison`). A NaN mean (a forecast that blew
        up) ranks below any other and ties another NaN."""
        curves_a, curves_b = (np.asarray(c, dtype=np.float64) for c in (curves_a, curves_b))
        if curves_a.shape != curves_b.shape:
            raise ValueError(
                f"curves of shapes {curves_a.shape} and {curves_b.shape}: not the same starts"
            )
        a, b = self.means(curves_a), self.means(curves_b)
        # Lower first, NaN last: a NaN ranks as an infinite CRPS.
        a_rank, b_rank = (np.where(np.isnan(m), np.inf, m) for m in (a, b))
        low, high = np.percentile(a - b, percentiles)
        return Comparison(
            a_first=float(np.mean(a_rank < b_rank)),
            b_first=float(np.mean(a_rank > b_rank)),
            difference=(float(low), float(high)),
        )


@dataclass(frozen=True)
class Comparison:
    """Of the resamples: the share where model a ranks first by the
    selection rule's skill (the lower mean CRPS), where b does (the rest
    tie), and the `percentiles` of a's mean CRPS minus b's (NaN if either
    blew up in any resample)."""

    a_first: float
    b_first: float
    difference: tuple[float, float]
