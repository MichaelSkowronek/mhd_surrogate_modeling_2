"""Long rollouts: a forecast streamed in blocks, and whether it stays bounded.

A surrogate is meant to be rolled out for as long as one likes, longer than
a forecast that fits in memory (an 837-step one is ~1 GB), so a long
forecast is streamed a block at a time (`rollout_blocks`): for the rollout
check here, and for a served forecast. `rollout_stability` rolls a model
out for any number of steps from any context and rates each block against
the truth with the selection rule's blocks, reference and threshold (a
stochastic model one member at a time), for a look at where and how a
rollout blows up (`scripts/evaluation/check_rollout_stability.py`); the
rule's own rollouts, during training and in the final scoring, are
streamed from many starts at once (`protocol.StartBlocks`,
`selection.monitor_rollouts`, `pooled.pooled_rollouts`). Kept out of
`stability.py`, which early stopping imports, so the DVC `train` stage
doesn't depend on it.

The rollout checks reduce each block on the device as it comes
(`rollout_device_blocks`): a model with `predict_device_blocks` leaves its
frames there, any other's are copied over, a block at a time.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass

import jax
import numpy as np

from mhd_surrogate.evaluation.protocol import ForecastModel, is_stochastic, predict_member
from mhd_surrogate.evaluation.quantities import DEFAULT_CHUNK_T, to_device
from mhd_surrogate.evaluation.stability import (
    QUANTITIES,
    DeviceQuantities,
    first_failing_step,
    stability_reference,
)


def rollout_blocks(
    model: ForecastModel, context: np.ndarray, n_steps: int, block_steps: int, seed: int = 0
) -> Iterator[np.ndarray]:
    """An `n_steps` forecast from the last `window` frames of `context`,
    yielded `block_steps` frames at a time (the last block may be shorter),
    so only one block is held at once; a stochastic model's is its sample
    for `seed`.

    A model with `predict_blocks` streams the forecast its one `predict`
    call would make (see `models/base.py`). Any other is restarted at every
    block from the last `window` frames of the forecast so far: for a model
    whose state is just those frames the same forecast, up to float
    rounding at the block boundaries, for any other not. Restarted, a
    stochastic model samples each block with its own seed (`block_seed`).
    """
    if block_steps < 1:
        raise ValueError(f"block_steps must be >= 1, got {block_steps}")
    window = np.asarray(context[len(context) - model.window :])
    sizes = [min(block_steps, n_steps - start) for start in range(0, n_steps, block_steps)]
    if hasattr(model, "predict_blocks"):
        seeded = {"seed": seed} if is_stochastic(model) else {}
        blocks = model.predict_blocks(window, n_steps, block_steps, **seeded)
    else:
        blocks = _restarted(model, window, sizes, seed)
    for n, block in zip(sizes, blocks, strict=True):
        block = np.asarray(block)
        expected = (n, *window.shape[1:])
        if block.shape != expected:
            raise ValueError(f"model yielded a block of shape {block.shape}, expected {expected}")
        yield block


def block_seed(seed: int, block: int) -> int:
    """The seed a restarted rollout samples block `block` of member `seed`
    with: `seed` itself for the first block, so it starts as the member's
    `predict` does, then one drawn from both (`SeedSequence`), so no two
    blocks of any members share a seed but by a ~2**-32 chance."""
    if block == 0:
        return seed
    return int(np.random.SeedSequence([seed, block]).generate_state(1)[0])


def _restarted(
    model: ForecastModel, window: np.ndarray, sizes: list[int], seed: int
) -> Iterator[np.ndarray]:
    for k, n in enumerate(sizes):
        block = np.asarray(predict_member(model, window, n, block_seed(seed, k)))
        if model.window:
            window = np.concatenate([window, block])[-model.window :]
        yield block


def rollout_device_blocks(
    model: ForecastModel, context: np.ndarray, n_steps: int, block_steps: int, seed: int = 0
) -> Iterator[jax.Array]:
    """`rollout_blocks`' forecast on the device, a block at a time: a model
    with `predict_device_blocks` leaves its frames there (its `predict`
    forecast, which its `predict_blocks` streams up to rounding), any
    other's blocks are copied over."""
    if not hasattr(model, "predict_device_blocks"):
        for block in rollout_blocks(model, context, n_steps, block_steps, seed=seed):
            yield to_device(block)
        return
    if block_steps < 1:
        raise ValueError(f"block_steps must be >= 1, got {block_steps}")
    window = np.asarray(context[len(context) - model.window :])
    seeded = {"seeds": [seed]} if is_stochastic(model) else {}
    sizes = [min(block_steps, n_steps - start) for start in range(0, n_steps, block_steps)]
    blocks = model.predict_device_blocks(window, n_steps, block_steps, **seeded)
    for n, block in zip(sizes, blocks, strict=True):
        frames = block.frames(0)
        expected = (n, *window.shape[1:])
        if len(block) != 1 or tuple(frames.shape) != expected:
            raise ValueError(f"model yielded a block of shape {frames.shape}, expected {expected}")
        yield frames


def rollout_block_means(
    model: ForecastModel,
    context: np.ndarray,
    n_steps: int,
    block_steps: int,
    dx: float,
    dy: float,
    chunk_t: int = DEFAULT_CHUNK_T,
    seed: int = 0,
) -> dict[str, np.ndarray]:
    """Block means of the energy and enstrophy of an `n_steps` rollout from
    `context` (`rollout_device_blocks`; a stochastic model's sample for
    `seed`), one value per `block_steps`-step block (the last may be
    shorter), for rollouts longer than a dataset. Each block is reduced on
    the device, `chunk_t` steps at a time."""
    quantities = DeviceQuantities(dx, dy)
    sizes = []
    for block in rollout_device_blocks(model, context, n_steps, block_steps, seed=seed):
        for start in range(0, len(block), chunk_t):
            quantities.add(block[start : start + chunk_t])
        sizes.append(len(block))
    edges = np.cumsum([0, *sizes])
    return {
        q: np.array([values[a:b].mean() for a, b in zip(edges[:-1], edges[1:])])
        for q, values in quantities.series().items()
    }


@dataclass(frozen=True)
class RolloutStability:
    """A long rollout's block means against the truth's.

    `blocks` maps each of `QUANTITIES` to the rollout's block means (one per
    `block_steps`-step block of its `n_steps`), `reference` to the truth's
    largest `block_steps`-step mean over the scored steps
    (`stability.stability_reference`); a block's ratio is its mean over
    that, the same reference the selection rule's `stable_steps` uses, so
    the first blocks reproduce it.
    """

    blocks: dict[str, np.ndarray]
    reference: dict[str, float]
    n_steps: int
    block_steps: int
    max_ratio: float

    @property
    def ratios(self) -> dict[str, np.ndarray]:
        return {q: self.blocks[q] / self.reference[q] for q in QUANTITIES}

    @property
    def stable_steps(self) -> int:
        return first_failing_step(self.ratios, self.block_steps, self.max_ratio, self.n_steps)

    def scores(self) -> dict[str, float]:
        """`stable_steps` and each quantity's peak ratio (NaN if the rollout
        produced NaN), as `stability_scores` names them."""
        return {
            "stable_steps": float(self.stable_steps),
            **{f"{q}_peak_ratio": float(np.max(r)) for q, r in self.ratios.items()},
        }


def rollout_stability(
    model: ForecastModel,
    context: np.ndarray,
    targets,
    n_steps: int,
    block_steps: int,
    max_ratio: float,
    dx: float,
    dy: float,
    chunk_t: int = DEFAULT_CHUNK_T,
    seed: int = 0,
) -> RolloutStability:
    """Roll `model` out for `n_steps` from `context` (`rollout_block_means`;
    a stochastic model's sample for `seed`) and compare its block means
    with the largest mean of `targets`, a dataset's scored steps: the
    stability reference, the same for a rollout from any of its starts, as
    for the pooled rollouts."""
    truth = DeviceQuantities(dx, dy)
    for start in range(0, targets.shape[0], chunk_t):
        truth.add(to_device(targets[start : start + chunk_t]))
    truth = truth.series()
    return RolloutStability(
        blocks=rollout_block_means(model, context, n_steps, block_steps, dx, dy, chunk_t, seed),
        reference=stability_reference(truth, block_steps),
        n_steps=n_steps,
        block_steps=block_steps,
        max_ratio=max_ratio,
    )
