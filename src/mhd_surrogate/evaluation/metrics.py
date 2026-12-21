"""Pointwise forecast-error metrics.

Arrays are (T, C, Nx, Ny): T forecast steps, C velocity channels. The flow is
chaotic, so pointwise error saturates after some lead time for any model;
these metrics are the short-horizon half of the evaluation, and
`diagnostics` is the long-horizon half (does the forecast stay on the
attractor). The CRPS (`CrpsAccumulator`) scores a forecast as an ensemble,
a deterministic one as a single member; the selection rule ranks by it,
averaged over many starts and their leads (`selection_score`), and the
skill horizon reported is measured on it (`skill_horizon`).

The scoring computes them on the device as a forecast streams
(`DeviceCrpsAccumulator`, `DeviceRmse`), from per-channel float32 means over
the pixels that are combined in float64 on the host; `CrpsAccumulator` and
`rmse_per_step`, in NumPy and float64, are the reference they are tested
against.
"""

from __future__ import annotations

import math
from collections.abc import Iterable

import jax
import jax.numpy as jnp
import numpy as np

from mhd_surrogate.evaluation.quantities import DEFAULT_CHUNK_T

AXES = (1, 2, 3)  # channels and space


def rmse_per_step(
    prediction: np.ndarray, target: np.ndarray, scale: np.ndarray | None = None
) -> np.ndarray:
    """RMSE over channels and space at every lead time, shape (T,).

    `scale` is an optional per-channel (C,) divisor (e.g. the training std),
    so the error is relative to the flow's natural amplitude and channels of
    different magnitude count equally.
    """
    error = np.asarray(prediction, dtype=np.float64) - np.asarray(target, dtype=np.float64)
    if scale is not None:
        error = error / np.asarray(scale, dtype=np.float64).reshape(1, -1, 1, 1)
    return np.sqrt((error**2).mean(axis=AXES))


class CrpsAccumulator:
    """The CRPS of an ensemble forecast per lead time: feed it the members
    with `add`, then read `crps()`, shape (T,), index 0 = lead time 1.

    CRPS (continuous ranked probability score): E|X - y| - E|X - X'| / 2 for
    members X, X' and truth y, averaged over channels and pixels, each
    channel divided by its `scale` (C,) like `rmse_per_step`. A proper
    score -- it is minimized by forecasting the true distribution -- so
    unlike a member's own error it doesn't reward collapsing toward the
    mean: a realistic member that has lost the truth's phase is penalized
    twice, for missing the truth's features and for placing its own where
    the truth has none, and the second term credits an ensemble whose
    members disagree as much as they miss. For a single member it *is* the
    absolute error, so deterministic and generative models share the score.

    Members of an 837-step validation forecast are ~1 GB each, so they're
    never all held at once: the pairwise term uses the cycle of members,
    the consecutive pairs (X_k, X_{k-1}) and, from three members on, (X_0,
    X_{M-1}) closing it -- M pairs (one for two members), each of two
    independent members, so an unbiased estimate of E|X - X'| as all
    M (M - 1) / 2 pairs would be, at the cost of some variance. Each member
    is in two of them and |X - X'| <= |X - y| + |X' - y|, so like all pairs
    the term never exceeds the first and the estimate is never negative;
    the consecutive pairs alone would be, far below 0 for an ensemble with
    one member blown up. Memory is the targets and three members (the
    first, the last and the one being added); work is done `chunk_t` lead
    times at a time, so float64 temporaries stay small.
    """

    PAIR_TERMS = ("abs",)

    def __init__(self, targets: np.ndarray, scale: np.ndarray, chunk_t: int = DEFAULT_CHUNK_T):
        self.targets = targets
        self.scale = np.asarray(scale, dtype=np.float64).reshape(1, -1, 1, 1)
        self.chunk_t = chunk_t
        self.size = 0
        self.abs_error = np.zeros(len(targets))
        # The pairwise terms' sums over the consecutive pairs.
        self.pair_sums = {name: np.zeros(len(targets)) for name in self.PAIR_TERMS}
        self.first: np.ndarray | None = None
        self.previous: np.ndarray | None = None

    def _chunks(self):
        return range(0, len(self.targets), self.chunk_t)

    def _scaled(self, array: np.ndarray, start: int) -> np.ndarray:
        return np.asarray(array[start : start + self.chunk_t], dtype=np.float64) / self.scale

    def _pair_terms(self, difference: np.ndarray) -> dict[str, np.ndarray]:
        """The `PAIR_TERMS` of two members, per lead time, from their scaled
        `difference` over a chunk of lead times."""
        return {"abs": np.abs(difference).mean(axis=AXES)}

    def _add_pair(self, sums: dict[str, np.ndarray], a: np.ndarray, b: np.ndarray) -> None:
        for t in self._chunks():
            difference = self._scaled(a, t) - self._scaled(b, t)
            leads = slice(t, t + len(difference))
            for name, value in self._pair_terms(difference).items():
                sums[name][leads] += value

    def add(self, member: np.ndarray) -> None:
        member = np.asarray(member)
        if member.shape != self.targets.shape:
            raise ValueError(f"member shape {member.shape}, expected {self.targets.shape}")
        for t in self._chunks():
            x = self._scaled(member, t)
            self.abs_error[t : t + len(x)] += np.abs(x - self._scaled(self.targets, t)).mean(
                axis=AXES
            )
        if self.previous is not None:
            self._add_pair(self.pair_sums, member, self.previous)
        if self.first is None:
            self.first = member
        self.previous = member
        self.size += 1

    def _cycle(self) -> tuple[dict[str, np.ndarray], int]:
        """The pairwise terms' sums over the cycle of members and how many
        pairs it has."""
        if self.size == 0:
            raise ValueError("no members added")
        if self.size < 3:
            return self.pair_sums, max(self.size - 1, 1)
        sums = {name: values.copy() for name, values in self.pair_sums.items()}
        self._add_pair(sums, self.first, self.previous)
        return sums, self.size

    def _crps(self, sums: dict[str, np.ndarray], pairs: int) -> np.ndarray:
        return self.abs_error / self.size - 0.5 * sums["abs"] / pairs

    def crps(self) -> np.ndarray:
        return self._crps(*self._cycle())


@jax.jit
def device_abs_means(a: jax.Array, b: jax.Array) -> jax.Array:
    """The mean over the pixels of |a - b| per step and channel, (t, C), of
    two (t, C, Nx, Ny) arrays on the device, in float32."""
    return jnp.mean(jnp.abs(a - b), axis=(2, 3))


@jax.jit
def device_squared_means(a: jax.Array, b: jax.Array) -> jax.Array:
    """The mean over the pixels of (a - b)^2 per step and channel, (t, C)."""
    return jnp.mean((a - b) ** 2, axis=(2, 3))


def scaled_lead_means(means, scale: np.ndarray, power: int = 1) -> np.ndarray:
    """Per-step, per-channel means of an error (`device_abs_means`, or with
    `power` 2 `device_squared_means`), (t, C), in units of `scale` (C,) per
    channel and averaged over the channels, in float64: the error over
    channels and space at every lead time, as the NumPy scores take it."""
    return (np.asarray(means, np.float64) / scale**power).mean(axis=1)


class DeviceRmse:
    """`rmse_per_step` of a forecast fed to it a block of lead times at a
    time (`add`), its frames and the truth's on the device; `curve()`
    returns it, float64 on the host."""

    def __init__(self, n_steps: int, scale: np.ndarray) -> None:
        self.n_steps = n_steps
        self.scale = np.asarray(scale, dtype=np.float64)
        self._blocks: list = []

    def add(self, first: int, frames, target) -> None:
        self._blocks.append((first, device_squared_means(frames, target)))

    def curve(self) -> np.ndarray:
        return np.sqrt(per_lead(self._blocks, self.n_steps, self.scale, 2))


def per_lead(blocks: list, n_steps: int, scale: np.ndarray, power: int = 1) -> np.ndarray:
    """(first lead, per-channel means) of consecutive blocks as one
    `scaled_lead_means` curve over all `n_steps` lead times, which they must
    cover."""
    curve, covered = np.zeros(n_steps), np.zeros(n_steps, dtype=bool)
    for first, means in blocks:
        values = scaled_lead_means(means, scale, power)
        curve[first : first + len(values)] = values
        covered[first : first + len(values)] = True
    if not covered.all():
        missing = np.flatnonzero(~covered)
        raise ValueError(f"lead times {missing[0] + 1}-{missing[-1] + 1} were never added")
    return curve


def _summed(values: list, zero: np.ndarray) -> np.ndarray:
    """Device arrays summed in float64 on the host (`zero` if none)."""
    return sum((np.asarray(v, np.float64) for v in values), zero)


class DeviceCrpsAccumulator:
    """`CrpsAccumulator` for a forecast streamed on the device: fed a block
    of lead times at a time with every member's frames for it
    (`add_block`), it reduces them there and gives the same CRPS per lead
    time, from the same cycle of member pairs, float64 on the host
    (`crps()`). A member of a block is read once, as the block's members
    are produced, so at most three of them are on the device at a time
    (the first, the previous and the current one), each only for the block's
    lead times; a NaN member's errors are NaN, as in NumPy.

    `CrpsAccumulator`, in NumPy and float64, is the reference it is tested
    against: per-channel means over the pixels in float32, ~1e-7 relative,
    are divided by `scale` and averaged over the channels and the members
    in float64."""

    # Pairwise terms and the power of `scale` that makes each unitless.
    PAIR_TERMS = {"abs": 1}

    def __init__(self, n_steps: int, scale: np.ndarray) -> None:
        self.n_steps = n_steps
        self.scale = np.asarray(scale, dtype=np.float64)
        self.size: int | None = None
        self._blocks: list = []

    def _pair_terms(self, a, b) -> dict:
        return {"abs": device_abs_means(a, b)}

    def add_block(self, first: int, target, members: Iterable) -> None:
        """Lead times `first` onward of every member against the truth's
        `target` for them, (t, C, Nx, Ny) on the device: `members` yields
        each member's frames for them, in the same (seed) order every
        block, and is consumed as they come."""
        errors, pairs = [], {name: [] for name in self.PAIR_TERMS}
        head = previous = None
        count = 0
        for frames in members:
            errors.append(device_abs_means(frames, target))
            if previous is not None:
                for name, value in self._pair_terms(frames, previous).items():
                    pairs[name].append(value)
            head = frames if head is None else head
            previous = frames
            count += 1
        if count >= 3:
            # The pair closing the cycle (see `CrpsAccumulator`).
            for name, value in self._pair_terms(head, previous).items():
                pairs[name].append(value)
        if count == 0 or count != (self.size or count):
            raise ValueError(f"a block of {count} members, expected {self.size or 'some'}")
        self.size = count
        self._blocks.append((first, errors, pairs))

    def _sums(self) -> tuple[np.ndarray, dict[str, np.ndarray]]:
        """Per lead time: the members' absolute errors summed, and each
        pairwise term summed over the cycle's pairs (0 for one member)."""
        if self.size is None:
            raise ValueError("no members added")
        errors, pair_terms = [], {name: [] for name in self.PAIR_TERMS}
        for first, block_errors, pairs in self._blocks:
            zero = np.zeros(np.shape(block_errors[0]))
            errors.append((first, _summed(block_errors, zero)))
            for name in self.PAIR_TERMS:
                pair_terms[name].append((first, _summed(pairs[name], zero)))
        sums = {
            name: per_lead(pair_terms[name], self.n_steps, self.scale, power)
            for name, power in self.PAIR_TERMS.items()
        }
        return per_lead(errors, self.n_steps, self.scale), sums

    @property
    def n_pairs(self) -> int:
        """How many pairs the cycle has (one for two members)."""
        return self.size if self.size >= 3 else max(self.size - 1, 1)

    def crps(self) -> np.ndarray:
        error, sums = self._sums()
        return error / self.size - 0.5 * sums["abs"] / self.n_pairs


def member_median(values) -> np.ndarray | float:
    """The median over an ensemble's members (axis 0) of a score each member
    has, a NaN (a member that blew up) counting as larger than any value --
    the worst, for an error or a peak ratio: the median is NaN only if it
    falls on one. For a single member, its own score."""
    ordered = np.sort(np.asarray(values, dtype=np.float64), axis=0)  # NaN sorts last
    n = len(ordered)
    median = (ordered[(n - 1) // 2] + ordered[n // 2]) / 2
    return float(median) if median.ndim == 0 else median


def skill_horizon(curve: np.ndarray, threshold: float) -> int:
    """Number of leading steps whose error stays at or below `threshold`
    (the whole length if it never exceeds it). A NaN error counts as above
    it: a forecast that blew up has no skill from there on."""
    above = np.flatnonzero(~(np.asarray(curve) <= threshold))
    return int(above[0]) if above.size else len(curve)


def selection_score(
    crps: float,
    stable_steps: float,
    n_steps: int,
    peak_ratio: float,
    usable_fraction: float = 0.0,
    threshold: float = 0.8,
    n_forecasts: int = 1,
    own_fraction: float | None = None,
    within_limits: bool = True,
) -> float:
    """One number that ranks candidates like the selection rule
    (docs/evaluation.md, "The selection rule"): first by whether the
    `usable_fraction` of the rollouts a candidate is judged with reaches
    `threshold` -- every one that does above every one that doesn't, these
    by their fraction; a candidate judged with others' rollouts too counts
    as reaching it only if its own rollouts' usable fraction,
    `own_fraction`, does as well -- and, among those that reach it, by
    whether they are `within_limits`, the gate's and the challenger
    condition's, which a finalist's seed has to meet too: every one that is
    above every one that isn't. Then by those rollouts' stable steps (how
    long they stay bounded, `evaluation.usable`) and, for a stable
    candidate, by its skill, the `crps` of its multi-start skill averaged
    over the starts and the leads, lower first (`crps_term`), for an
    unstable one by its peak ratio, lower first. A higher score is a better
    candidate under the rule; early stopping and the hyperparameter search
    maximize it.

    `stable_steps` and `peak_ratio` are the median over the rollouts the
    candidate is judged with (`selection.RunSelection`: those of the
    validations nearest it in its training run), `usable_fraction` their
    share usable, of at most `n_forecasts`; `crps` the candidate's own, and
    `own_fraction` the share of its own rollouts usable, None if it is
    judged by its own rollouts alone (`usable_fraction_bonus`). The default
    fraction 0 scores a candidate by its stability and skill alone. A NaN
    `crps` (a forecast that produced NaN within the skill's leads) scores
    -inf, the worst of all.

    The skill's term lies in [0, n_steps] (`crps_term`), so weighting the
    stable steps by n_steps + 1 makes one more stable step outweigh any
    skill; these terms span less than (n_steps + 1)^2, which the fraction's
    tier outweighs (`usable_fraction_bonus`). Scores are therefore
    comparable only between rollouts of the same length.

    `peak_ratio` is how far the rollouts strayed: their largest block mean
    of energy or enstrophy over the truth's (the larger of the two; NaN for
    a rollout that produced NaN). An unstable candidate is ranked by it
    instead of by skill: the stable steps of most unstable forecasts are 0
    or 100 while their peaks range over decades (3x to 60,000x in the U-Net
    runs), and a forecast that strays 3x is far closer to a usable one than
    one that blows up 1000x, whatever its short-range skill. Its term
    (`peak_ratio_term`) lies in [0, n_steps] too, so one more stable step
    still outweighs it, and an unstable candidate never outscores a stable
    one with the same fraction. A stable candidate's peak ratio isn't used:
    below the truth's range it means damping, which the stability check
    deliberately doesn't reward.

    Scores are comparable only for the same `n_forecasts` and `threshold`
    too, and only under the same rule: the score follows the rule as it
    changes (the stable fraction, the peak ratio, the CRPS, the multi-start
    skill, the usable fraction and its guard on a candidate's own rollouts,
    the mean CRPS in place of the skill horizon, the limits each changed
    it), so runs scored before a change don't compare with runs after."""
    tier = usable_fraction_bonus(
        usable_fraction, threshold, n_steps, n_forecasts, own_fraction, within_limits
    )
    if math.isnan(crps):
        return float("-inf")
    if stable_steps < n_steps:
        return tier + float(stable_steps) * (n_steps + 1) + peak_ratio_term(peak_ratio, n_steps)
    return tier + float(stable_steps) * (n_steps + 1) + crps_term(crps, n_steps)


def crps_term(crps: float, n_steps: int) -> float:
    """What `selection_score` adds for a stable candidate's skill, its CRPS
    averaged over the multi-start skill's starts and leads: n_steps / (1 +
    crps), in [0, n_steps] and decreasing as the CRPS grows (a CRPS rounded
    a hair below 0 counts as 0); 0 for an infinite one. Only its order
    matters, not its shape; spread over n_steps, it keeps CRPS differences
    of ~2e-8 apart in a score as large as the fraction's tier makes it."""
    if math.isinf(crps):
        return 0.0
    return n_steps / (1.0 + max(crps, 0.0))


def peak_ratio_term(peak_ratio: float, n_steps: int) -> float:
    """What `selection_score` adds for an unstable forecast's peak ratio:
    n_steps / (1 + log10 peak_ratio), in [0, n_steps] and decreasing as the
    peak grows (a peak ratio at most 1 counts as 1); 0 for a NaN or
    infinite one, the worst. Only its order matters, not its shape."""
    if not math.isfinite(peak_ratio):
        return 0.0
    return n_steps / (1.0 + math.log10(max(peak_ratio, 1.0)))


def usable_fraction_bonus(
    usable_fraction: float,
    threshold: float,
    n_steps: int,
    n_forecasts: int,
    own_fraction: float | None = None,
    within_limits: bool = True,
) -> float:
    """What `selection_score` adds for a usable fraction, its first key, and
    for the limits, its second: W = 2 (n_steps + 1)^2 n_forecasts^2 if the
    fraction reaches `threshold`, whatever it is, and the candidate is
    `within_limits`, so such candidates rank by stability and skill alone;
    W - (n_steps + 1)^2 if it reaches the threshold but isn't within them;
    the fraction times W if it doesn't reach it. Distinct fractions of at
    most `n_forecasts` rollouts differ by at least 1 / n_forecasts^2 and a
    fraction below 1 is at most 1 - 1 / n_forecasts, so the bonus orders
    candidates below the threshold by fraction, at least 2 (n_steps + 1)^2
    apart, and the highest of them lies at least 2 (n_steps + 1)^2
    n_forecasts below W: every candidate that reaches the threshold ranks
    above them, the ones within the limits above the others, each time by
    more than the stability and skill terms span, (n_steps + 1)^2.

    A candidate judged with its neighbors' rollouts too
    (`selection.RunSelection`'s window) whose own rollouts' usable fraction
    `own_fraction` falls short of the threshold gets the fraction times W
    even when the window's reaches it. The window's fraction then speaks
    for its neighbors' networks, while its own rollouts are the only direct
    evidence about its network, and the highest skill among the candidates
    reaching the threshold is where a less stable network would win. Its
    fraction still puts it above every candidate below the threshold, so it
    is kept only if no candidate reaches the threshold with its own
    rollouts too. (Its own falling short, its window's fraction is below
    1.) `own_fraction` None: the candidate is judged by its own rollouts
    alone, `usable_fraction`.

    Below the threshold the limits don't count: the fraction already ranks
    such a candidate below every one that could become a finalist."""
    if not 0.0 <= usable_fraction <= 1.0:
        raise ValueError(f"usable_fraction must be in [0, 1], got {usable_fraction}")
    if not 0.0 < threshold <= 1.0:
        raise ValueError(f"threshold must be in (0, 1], got {threshold}")
    if n_forecasts < 1:
        raise ValueError(f"n_forecasts must be >= 1, got {n_forecasts}")
    own = usable_fraction if own_fraction is None else own_fraction
    if not 0.0 <= own <= 1.0:
        raise ValueError(f"own_fraction must be in [0, 1], got {own}")
    if usable_fraction == 1.0 and own < 1.0:
        raise ValueError("a usable fraction of 1 includes all of the candidate's own rollouts")
    span = float((n_steps + 1) ** 2)
    weight = 2.0 * span * n_forecasts**2
    if usable_fraction >= threshold and own >= threshold:
        return weight if within_limits else weight - span
    return usable_fraction * weight
