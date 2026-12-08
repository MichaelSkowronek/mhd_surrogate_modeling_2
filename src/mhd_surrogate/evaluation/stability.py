"""Rollout stability: how long does a forecast stay bounded?

An autoregressive model can track the flow closely for tens of steps and
then blow up, its energy growing without bound, while the short-horizon
scores (skill horizon, CRPS at lead 10) never notice. This check catches it
from the scored forecast itself: the forecast is cut into consecutive blocks
of `block_steps` steps, and a block fails when its mean kinetic energy or
enstrophy exceeds `max_ratio` times the truth's largest mean of the same
quantity over `block_steps` consecutive steps (`largest_window_mean`). The
forecast is stable up to the first failing block.

Block means rather than single steps, so a short excursion doesn't fail a
block; the default threshold (2x) sits well above the truth's own
variability (its 100-step means vary by ~4% in energy and ~14% in
enstrophy on the validation dataset). The truth's side is its largest mean
over any `block_steps` consecutive steps, not over its blocks counted from
its first step, as until 2026-12-08. Those end in a shorter remainder (37
steps of the validation truth's 837), whose mean strays further than a
whole block's: it held the validation truth's largest, its enstrophy 5%
above any 100 consecutive steps'. And where they fall depends on the
dataset's length, so a test dataset's reference would rest on a remainder
of a length no one chose. One-sided on purpose: a forecast that damps
toward a smooth state (Hankel DMD's enstrophy settles at ~0.2x the truth's)
is bounded, just wrong, and the physics guardrails judge that.
"""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np

from mhd_surrogate.evaluation.quantities import (
    DEFAULT_CHUNK_T,
    device_energy_and_enstrophy,
    enstrophy,
    kinetic_energy,
)

QUANTITIES = ("energy", "enstrophy")


def energy_and_enstrophy(
    series, dx: float, dy: float, chunk_t: int = DEFAULT_CHUNK_T
) -> dict[str, np.ndarray]:
    """Per-step domain-mean kinetic energy and enstrophy of a (T, 2, Nx, Ny)
    series, shape (T,) each, computed `chunk_t` steps at a time in float64.
    The reference `DeviceQuantities` is tested against."""
    energy, ens = [], []
    for start in range(0, series.shape[0], chunk_t):
        block = np.asarray(series[start : start + chunk_t], dtype=np.float64)
        energy.append(kinetic_energy(block))
        ens.append(enstrophy(block, dx, dy))
    return {"energy": np.concatenate(energy), "enstrophy": np.concatenate(ens)}


class DeviceQuantities:
    """`energy_and_enstrophy` of a series fed to it a block of frames on
    the device at a time, in order (`add`; `quantities.to_device` puts
    host frames there), each block reduced there as it comes. `series()`
    returns them as `energy_and_enstrophy` does, float64 on the host; the
    per-step values stay on the device until then, so the device isn't
    waited for block by block."""

    def __init__(self, dx: float, dy: float) -> None:
        self.dx, self.dy = dx, dy
        self._blocks: list = []

    def add(self, frames) -> None:
        self._blocks.append(device_energy_and_enstrophy(frames, self.dx, self.dy))

    def series(self) -> dict[str, np.ndarray]:
        if not self._blocks:
            raise ValueError("no frames added")
        return {
            quantity: np.concatenate([np.asarray(block[i], np.float64) for block in self._blocks])
            for i, quantity in enumerate(QUANTITIES)
        }


def block_means(values: np.ndarray, block_steps: int) -> np.ndarray:
    """Means of consecutive `block_steps`-step blocks of a (T,) series; the
    last block holds the remainder, so it may be shorter."""
    if block_steps < 1:
        raise ValueError(f"block_steps must be >= 1, got {block_steps}")
    values = np.asarray(values, dtype=np.float64)
    return np.array(
        [values[s : s + block_steps].mean() for s in range(0, len(values), block_steps)]
    )


def largest_window_mean(values: np.ndarray, window_steps: int) -> float:
    """The largest mean of `window_steps` consecutive steps of a (T,) series,
    over every such window (the whole series' mean if it is shorter)."""
    if window_steps < 1:
        raise ValueError(f"window_steps must be >= 1, got {window_steps}")
    values = np.asarray(values, dtype=np.float64)
    if values.ndim != 1 or len(values) == 0:
        raise ValueError(f"expected a non-empty (T,) series, got shape {values.shape}")
    if len(values) <= window_steps:
        return float(values.mean())
    windows = np.lib.stride_tricks.sliding_window_view(values, window_steps)
    return float(windows.mean(axis=1).max())


def stability_reference(true: Mapping[str, np.ndarray], block_steps: int) -> dict[str, float]:
    """What a forecast's block means are judged against: for each of
    `QUANTITIES`, the truth's largest mean over `block_steps` consecutive
    steps of its per-step series (`largest_window_mean`)."""
    return {q: largest_window_mean(true[q], block_steps) for q in QUANTITIES}


def first_failing_step(
    ratios: Mapping[str, np.ndarray], block_steps: int, max_ratio: float, n_steps: int
) -> int:
    """The first step of the first block where any quantity's ratio (block
    mean over the truth's `stability_reference`, one value per block)
    exceeds `max_ratio` or is NaN; `n_steps` if none does."""
    failed = np.zeros(-(-n_steps // block_steps), dtype=bool)
    for ratio in ratios.values():
        failed |= ~(np.asarray(ratio) <= max_ratio)  # NaN fails too
    first = np.flatnonzero(failed)
    return int(first[0]) * block_steps if first.size else n_steps


def stability_scores(
    predicted: Mapping[str, np.ndarray],
    true: Mapping[str, np.ndarray],
    block_steps: int,
    max_ratio: float,
) -> dict[str, float]:
    """Stability of a forecast against its targets. `predicted` and `true`
    map each of `QUANTITIES` to its per-step series, shape (T,) (as returned
    by `energy_and_enstrophy`).

    - `stable_steps`: the first step of the first failing block, i.e. how many
      leading steps stay bounded; the whole length T if no block fails. A
      block fails when a quantity's block mean exceeds `max_ratio` times the
      truth's largest `block_steps`-step mean (`stability_reference`), or
      is NaN (a forecast that blew up).
    - `energy_peak_ratio`, `enstrophy_peak_ratio`: the forecast's largest
      block mean over that reference, i.e. how far it strayed (at most ~1
      for a forecast within the truth's range; NaN if it produced NaN).
    """
    n_steps = len(true[QUANTITIES[0]])
    for quantity in QUANTITIES:
        if len(predicted[quantity]) != n_steps or len(true[quantity]) != n_steps:
            raise ValueError(f"{quantity}: predicted and true series must have {n_steps} steps")
    reference = stability_reference(true, block_steps)
    ratios = {q: block_means(predicted[q], block_steps) / reference[q] for q in QUANTITIES}
    stable = first_failing_step(ratios, block_steps, max_ratio, n_steps)
    return {
        "stable_steps": float(stable),
        **{f"{q}_peak_ratio": float(ratio.max()) for q, ratio in ratios.items()},
    }
