"""The final scoring's pooled rollouts (docs/evaluation.md, "Pooled
rollouts"): long rollouts from every multi-start start, what the absolute
guardrails and the relative physics scores are judged on.

Every start of the multi-start skill (`protocol.skill_starts`) is rolled out
for `check.steps` steps, past the data, by its first members' scoring seeds
(`protocol.start_seeds`: members 0 and 1 of a stochastic model, whose first
leads are also two of the skill's members; a deterministic model's one
trajectory). Each rollout is scored as early stopping scores its own
(`usable.rollout_scores`: stable over all its steps, in the climatological
drift band over its first `window_steps`, usable if both) and, over those
first steps, by the relative physics scores against the validation truth's
statistics over its scored frames (`RELATIVE`: the energy and enstrophy
errors, the divergence ratio, the spatial spectrum distances, and the time
spectra of the domain-mean velocity, `diagnostics.temporal_scores`), the
same reference for every start, since after ~100 steps a forecast is in its
own climate (a spectrum is a statistic, not a phase). The scores are
pooled over all the rollouts: the absolute checks as the share that pass
them, the rest as medians (`metrics.member_median`).

Pooled because one trajectory's scores swing with its own events and
draws: Hankel DMD's energy error was 0.264 from frame 80, its worst start,
against a median of 0.225 over 16 starts, and a flow-matching model's
members vary more than its starts. Many starts with seeds of their own
estimate how often a served forecast is broken across contexts and seeds,
which is what serving faces, rather than 8 members from one context.

Also from the rollouts, reported only: the CRPS against the truth up to the
end of the data, averaged per lead over the starts whose truth reaches it
(their number per lead alongside: later leads average fewer, earlier
starts), and each rollout's signed offset from the climatology's level
(`<channel>_clim_signed_offset`), which shows whether later starts' bulk
flow sits off the way the records decline.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass

import numpy as np

from mhd_surrogate.evaluation.diagnostics import (
    DEFAULT_CHUNK_T,
    NPERSEG,
    DeviceSeriesSummary,
    compare_summaries,
)
from mhd_surrogate.evaluation.metrics import DeviceCrpsAccumulator, member_median
from mhd_surrogate.evaluation.protocol import ForecastModel, StartBlocks
from mhd_surrogate.evaluation.quantities import to_device
from mhd_surrogate.evaluation.stability import QUANTITIES, stability_reference
from mhd_surrogate.evaluation.usable import DeviceRolloutQuantities, UsableCheck, rollout_scores

# The relative scores of a rollout's first window against the validation
# truth (`diagnostics.compare_summaries`). The truth-relative drift band
# (`<channel>_mean_offset`, `_mean_std_ratio`) is left out: the truth's
# frames are a later start's past, and the climatological band judges
# every start alike.
RELATIVE = (
    "energy_rel_error",
    "enstrophy_rel_error",
    "divergence_ratio",
    "spectrum_x_lsd",
    "spectrum_y_lsd",
    "temporal_u_x_lsd",
    "temporal_u_y_lsd",
    "u_y_period_error",
    "u_y_peak_power_ratio",
)
# A rollout's identity and its pass/fail flags: counted, not medians.
_NOT_MEDIANS = ("start", "seed", "in_band", "usable")


@dataclass(frozen=True)
class PooledRollouts:
    """The rollouts of `steps` steps from `starts` (frames), by each start's
    `seeds`: every rollout's scores (`rollouts`, with its `start` frame and
    `seed`), the CRPS against the truth per lead (index 0 = lead 1, as
    far as the earliest start's truth reaches) averaged over the starts
    whose truth reaches it, `crps_starts` of them, and the
    `stability_reference` every rollout's block means were judged against
    (`stability.stability_reference`: the truth's largest mean of each
    quantity over a block's steps), so that rollouts re-judged together
    (`sensitivity.py`) can be checked to share it."""

    steps: int
    starts: list[int]
    seeds: list[list[int]]
    rollouts: list[dict[str, float]]
    crps: np.ndarray
    crps_starts: np.ndarray
    stability_reference: dict[str, float]

    @property
    def usable_fraction(self) -> float:
        """The share of the rollouts usable."""
        return float(np.mean([r["usable"] for r in self.rollouts]))

    def scores(self) -> dict[str, float]:
        """The pooled scores: how many rollouts there are and how many are
        stable over all `steps`, in the band and usable
        (`usable_rollout_fraction`, the absolute check's share), and the
        median over the rollouts of each of their scores, as
        `rollout_<name>` (`rollout_peak_ratio` the larger of each one's
        energy and enstrophy peak ratios, NaN if either is)."""
        scores = {
            "rollouts": float(len(self.rollouts)),
            "rollout_steps": float(self.steps),
            "stable_rollouts": float(sum(r["stable_steps"] >= self.steps for r in self.rollouts)),
            "in_band_rollouts": float(sum(r["in_band"] for r in self.rollouts)),
            "usable_rollouts": float(sum(r["usable"] for r in self.rollouts)),
            "usable_rollout_fraction": self.usable_fraction,
        }
        for key in self.rollouts[0]:
            if key not in _NOT_MEDIANS:
                scores[f"rollout_{key}"] = member_median([r[key] for r in self.rollouts])
        scores["rollout_peak_ratio"] = member_median(
            [np.max([r["energy_peak_ratio"], r["enstrophy_peak_ratio"]]) for r in self.rollouts]
        )
        return scores

    def as_dict(self) -> dict:
        """Everything, JSON-ready (the scoring run's artifact)."""
        return {
            "steps": self.steps,
            "starts": list(self.starts),
            "seeds": [list(seeds) for seeds in self.seeds],
            "rollouts": [dict(r) for r in self.rollouts],
            "crps": self.crps.tolist(),
            "crps_starts": self.crps_starts.tolist(),
            "stability_reference": dict(self.stability_reference),
        }


def pooled_rollouts(
    model: ForecastModel,
    frames,
    context_steps: int,
    starts: Sequence[int],
    seeds: Sequence[Sequence[int]],
    check: UsableCheck,
    truth: Mapping[str, np.ndarray],
    scale: np.ndarray,
    dx: float,
    dy: float,
    batch_size: int = 1,
    chunk_t: int = DEFAULT_CHUNK_T,
    nperseg: int = NPERSEG,
) -> PooledRollouts:
    """Roll `model` out for `check.steps` steps from each of `starts`,
    frames of `frames` after `context_steps`, by that start's `seeds`, and
    score every rollout (see the module docstring) as it streams on the
    device (`protocol.StartBlocks`, `batch_size` trajectories per call where
    the model can; 1 for the scoring, each as served). `truth` is the
    `diagnostics.series_summary` of the truth's scored frames (from
    `context_steps` on): the reference of the stability check and the
    relative scores. The CRPS is in units of `scale`, the training std; the
    time spectra are Welch's, in segments of `nperseg` steps."""
    early = [s for s in starts if s < context_steps]
    if early:
        raise ValueError(f"starts {early} are inside the {context_steps}-frame context")
    window = check.climatology.window_steps
    if window < nperseg:
        raise ValueError(
            f"the band's {window}-step window is shorter than the time spectra's "
            f"{nperseg}-step Welch segments"
        )
    n_frames = frames.shape[0]
    seeds = [list(own) for own in seeds]
    stream = StartBlocks(model, frames, starts, check.steps, seeds, chunk_t, batch_size)
    quantities = [[DeviceRolloutQuantities(dx, dy) for _ in own] for own in seeds]
    summaries = [[DeviceSeriesSummary(dx, dy) for _ in own] for own in seeds]
    # Leads with truth, per start: up to the end of the data.
    scored = [min(check.steps, n_frames - start) for start in stream.starts]
    accumulators = [DeviceCrpsAccumulator(n, scale) for n in scored]
    first = min(stream.starts)
    truth_frames = to_device(np.asarray(frames[first:]))
    for block in stream:
        for k, ensemble in block.ensembles.items():
            members = _tracked(
                ensemble, block.first, window, quantities[k], summaries[k], scored[k]
            )
            steps = min(block.steps, scored[k] - block.first)
            if steps > 0:
                lead = stream.starts[k] - first + block.first
                accumulators[k].add_block(block.first, truth_frames[lead : lead + steps], members)
            else:  # past the data: the rollout's own scores only
                deque(members, maxlen=0)
    reference = {q: truth[q] for q in QUANTITIES}
    level = np.array(check.climatology.level)
    unit = np.array(check.climatology.unit)
    rollouts = []
    for k, start in enumerate(stream.starts):
        for seed, q, summary in zip(seeds[k], quantities[k], summaries[k]):
            series = q.series()
            scores = {"start": float(start), "seed": float(seed)}
            scores.update(rollout_scores(series, reference, check))
            relative = compare_summaries(summary.summary(), truth, nperseg)
            scores.update({name: relative[name] for name in RELATIVE})
            signed = (series["mean_velocity"][:window].mean(axis=0) - level) / unit
            for name, value in zip(check.climatology.channel_names, signed):
                scores[f"{name}_clim_signed_offset"] = float(value)
            rollouts.append(scores)
    crps, counts = _pooled_curve([a.crps() for a in accumulators])
    return PooledRollouts(
        steps=check.steps,
        starts=list(stream.starts),
        seeds=seeds,
        rollouts=rollouts,
        crps=crps,
        crps_starts=counts,
        stability_reference=stability_reference(reference, check.block_steps),
    )


def _tracked(
    ensemble,
    first: int,
    window: int,
    quantities: list[DeviceRolloutQuantities],
    summaries: list[DeviceSeriesSummary],
    scored: int,
) -> Iterator:
    """Each member's frames of a block (lead times `first + 1` on), reduced
    into its rollout quantities and, within the first `window` steps, its
    summary, then yielded as far as the truth reaches (`scored` steps)."""
    for frames, q, summary in zip(ensemble, quantities, summaries, strict=True):
        q.add(frames)
        if first < window:
            summary.add(frames[: window - first])
        yield frames[: max(scored - first, 0)]


def _pooled_curve(curves: Sequence[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """Per lead, the mean of the curves that reach it and how many do."""
    length = max(len(c) for c in curves)
    total, count = np.zeros(length), np.zeros(length)
    for curve in curves:
        total[: len(curve)] += curve
        count[: len(curve)] += 1
    return total / count, count
