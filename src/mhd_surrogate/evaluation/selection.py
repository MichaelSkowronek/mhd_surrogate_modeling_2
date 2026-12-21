"""The selection rule's scores, cheap enough to run every epoch.

Early stopping and the hyperparameter search score a model in training by
`selection_scores`, and choose between a run's validations with
`RunSelection`, held to the gate's and the challenger condition's limits
that a validation can judge (`monitored_limits`); `evaluate.evaluate`
scores the final model in full, its multi-start skill by the same
`start_ensembles`. In a module of its own
(with `metrics`, `protocol`, `stability`, `usable` and `quantities`), so
that training -- and the DVC `train` stage's dependencies -- reach only
this part of the evaluation code: a change to the diagnostics or the
ensemble's spread re-runs the `evaluate` stage on the stored checkpoint
instead of retraining the model.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence
from typing import Any

import numpy as np

from mhd_surrogate.evaluation.metrics import (
    DeviceCrpsAccumulator,
    member_median,
    selection_score,
    skill_horizon,
)
from mhd_surrogate.evaluation.protocol import (
    ForecastModel,
    StartBlocks,
    ensemble_size,
    rollout_seed,
    skill_starts,
    split_context,
    start_seeds,
)
from mhd_surrogate.evaluation.quantities import DEFAULT_CHUNK_T, to_device
from mhd_surrogate.evaluation.stability import DeviceQuantities
from mhd_surrogate.evaluation.usable import (
    DeviceRolloutQuantities,
    UsableCheck,
    band_keys,
    rollout_scores,
)

# A rollout's scores counted rather than averaged over a validation's rollouts.
_COUNTED = ("stable_steps", "in_band", "usable")
# What RunSelection needs of a validation to judge it with its window.
_WINDOW_KEYS = (
    "multistart_crps_mean",
    "rollout_steps",
    "rollouts",
    "usable_rollouts",
)
# The pooled scores the gate limits that a validation doesn't compute: the
# final scoring's spatial spectra (`evaluation/pooled.py`). Their limits are
# judged at the final scoring only.
FINAL_ONLY = ("rollout_spectrum_x_lsd", "rollout_spectrum_y_lsd")
POOLED = "rollout_"


def monitored_limits(evaluation: Any) -> dict[str, float]:
    """The limits early stopping holds a validation to, from the
    `evaluation` config: the upper limits of the gate
    (`gate.max_scores`) and of the challenger condition
    (`challenger.max_scores`) on the median of a score over the rollouts
    (`rollout_<score>`), the lower one where both limit a score -- what a
    finalist's seed has to meet, as far as a validation's rollouts measure
    it. Not the spectra's (`FINAL_ONLY`), nor a limit on another score (the
    multi-start skill's, the context skill score's lower one), which the
    final scoring alone judges: a validation scores no spectra, and its
    skill is a smaller ensemble's from other seeds. While a closed-form
    model is canonical the challenger condition's limits bind, after a
    switch the gate's, into which they move."""
    limits: dict[str, float] = {}
    for section in (evaluation.gate, evaluation.challenger):
        for key, limit in (section.get("max_scores") or {}).items():
            if key.startswith(POOLED) and key not in FINAL_ONLY:
                limits[key] = min(float(limit), limits.get(key, float("inf")))
    return limits


def within_limits(
    rollouts: Sequence[Mapping[str, float]], limits: Mapping[str, float], name: str = "pooled"
) -> bool:
    """Whether the median over `rollouts` (each a rollout's scores, as
    `usable.rollout_scores` gives them) of every score `limits` names
    (`rollout_<score>`) is at most its limit, a NaN counting as the worst
    (`metrics.member_median`). Refused if a rollout lacks one of them."""
    for key, limit in limits.items():
        score = key.removeprefix(POOLED)
        missing = sum(score not in r for r in rollouts)
        if missing:
            raise ValueError(
                f"{name}: {missing} of {len(rollouts)} rollouts don't score {score}, "
                f"which {key} limits"
            )
        if not member_median([r[score] for r in rollouts]) <= limit:
            return False
    return True


def selection_scores(
    model: ForecastModel,
    series,
    context_steps: int,
    scale: np.ndarray,
    skill_threshold: float,
    report_leads: Sequence[int],
    dx: float,
    dy: float,
    stride: int,
    leads: int,
    check: UsableCheck,
    rollout_starts: Sequence[int] = (0,),
    validation: int = 0,
    threshold: float = 0.8,
    members: int = 1,
    member_batch: int = 1,
    chunk_t: int = DEFAULT_CHUNK_T,
    limits: Mapping[str, float] | None = None,
) -> dict[str, float]:
    """The scores the selection rule ranks by: the multi-start skill, the
    rollouts' stability and drift band, whether they are within the
    `limits` (`monitored_limits`; `within_limits`, 1.0 or 0.0), their
    combination `selection_score` (of this validation judged alone, by its
    own rollouts' usable fraction against `threshold` and their medians
    against the limits; `RunSelection` judges it with its neighbors'
    rollouts too) and what `RunSelection` needs. Cheap enough to run during
    training (early stopping, the hyperparameter search); `evaluate` scores
    the final model in full.
    Every forecast is scored on the device as it streams, `chunk_t` lead
    times at a time, so its frames never reach the host.

    The skill comes from many starts (docs/evaluation.md, "Skill from many
    starts"): every `stride` frames from the context's end, as many as fit
    `leads` lead times (`protocol.skill_starts`), each forecast for those
    leads and scored against the truth at the same frames
    (`start_ensembles`). Its CRPS averaged over the starts and the leads,
    `multistart_crps_mean`, is what the rule ranks by; averaged per lead
    over the starts it gives the reported `multistart_crps_skill_horizon`
    (at most `skill_threshold`, capped at `leads`) and
    `multistart_crps_lead_<n>` at the `report_leads` among the leads. The
    first start is the context's end: its own skill is reported under the
    old names (`crps_skill_horizon`, `crps_lead_<n>`).

    The stability comes from rollouts of `check.steps` steps
    (`monitor_rollouts`), one from each of `rollout_starts` frames after
    the context's end, each scored by `usable.rollout_scores`:
    `rollout_stable_steps` and `rollout_peak_ratio` (the larger of a
    rollout's two, NaN if either is) are the median over them
    (`metrics.member_median`), the rest of their scores logged as
    `rollout_<name>` medians, and `rollouts`, `usable_rollouts` and
    `in_band_rollouts` count them; each one's `rollout_<k>_stable_steps`
    and `rollout_<k>_peak_ratio` are kept for `RunSelection`, which pools
    them over a window, as are its scores the `limits` name
    (`rollout_<k>_<score>`), and its band scores (`rollout_<k>_<channel>_
    clim_offset` and `_clim_std_ratio`, `usable.band_scores`), so that a
    run's rollouts can be re-judged under another band. A limit on a score
    the rollouts don't have is refused.

    A stochastic model is scored as an ensemble of `members` at every start
    (the validations' seeds, `protocol.start_seeds`: each start's own, never
    the scoring's, the same at every validation; a deterministic model has
    one member, whatever `members`), and rolled out with a new seed at each
    `validation` (`protocol.rollout_seed`), sampled `member_batch` per call
    where the model can (several starts' at once by a model with
    `predict_device_batch`)."""
    starts = skill_starts(series.shape[0], context_steps, stride, leads)
    size = ensemble_size(model, members)
    seeds = start_seeds(len(starts), size, monitor=True)
    curves = [
        start.crps()
        for start in start_ensembles(
            model, series, starts, leads, seeds, scale, DeviceCrpsAccumulator, member_batch, chunk_t
        )
    ]
    averaged = np.mean(curves, axis=0)
    crps = float(averaged.mean())
    rollouts = monitor_rollouts(
        model,
        series,
        context_steps,
        stride,
        rollout_starts,
        validation,
        size,
        check,
        dx,
        dy,
        member_batch,
        chunk_t,
    )
    limits = dict(limits or {})
    within = within_limits(rollouts, limits, "a validation")
    limited = [key.removeprefix(POOLED) for key in limits]
    peaks = [float(np.max([r["energy_peak_ratio"], r["enstrophy_peak_ratio"]])) for r in rollouts]
    stable = member_median([r["stable_steps"] for r in rollouts])
    peak = member_median(peaks)
    usable = sum(r["usable"] for r in rollouts)
    logged = {
        f"rollout_{key}": member_median([r[key] for r in rollouts])
        for key in rollouts[0]
        if key not in _COUNTED
    }
    shown = [lead for lead in report_leads if 1 <= lead <= leads]
    return {
        "multistart_crps_mean": crps,
        "multistart_crps_skill_horizon": float(skill_horizon(averaged, skill_threshold)),
        **{f"multistart_crps_lead_{lead}": float(averaged[lead - 1]) for lead in shown},
        "crps_skill_horizon": float(skill_horizon(curves[0], skill_threshold)),
        **{f"crps_lead_{lead}": float(curves[0][lead - 1]) for lead in shown},
        **logged,
        "rollout_stable_steps": float(stable),
        "rollout_peak_ratio": float(peak),
        "rollout_steps": float(check.steps),
        **{f"rollout_{k}_stable_steps": r["stable_steps"] for k, r in enumerate(rollouts)},
        **{f"rollout_{k}_peak_ratio": value for k, value in enumerate(peaks)},
        **{
            f"rollout_{k}_{key}": r[key]
            for k, r in enumerate(rollouts)
            for key in [*band_keys(check.climatology.channel_names), *limited]
        },
        "rollouts": float(len(rollouts)),
        "in_band_rollouts": float(sum(r["in_band"] for r in rollouts)),
        "usable_rollouts": float(usable),
        "within_limits": float(within),
        "selection_score": selection_score(
            crps,
            stable,
            check.steps,
            peak,
            usable / len(rollouts),
            threshold,
            n_forecasts=len(rollouts),
            within_limits=within,
        ),
        "members": float(size),
    }


def monitor_rollouts(
    model: ForecastModel,
    series,
    context_steps: int,
    stride: int,
    offsets: Sequence[int],
    validation: int,
    members: int,
    check: UsableCheck,
    dx: float,
    dy: float,
    batch_size: int = 1,
    chunk_t: int = DEFAULT_CHUNK_T,
) -> list[dict[str, float]]:
    """A validation's rollouts: one of `check.steps` steps from each of
    `offsets` frames after the context's end of `series` (multiples of
    `stride`, so each starts at the k-th multi-start start and draws from
    its seeds: `protocol.rollout_seed` for `validation`, past the `members`
    skill members), streamed on the device (`protocol.StartBlocks`,
    `batch_size` per call where the model can) and scored against the
    truth's scored frames (`usable.rollout_scores`)."""
    if not offsets:
        raise ValueError("no rollout starts")
    starts, seeds = [], []
    for offset in offsets:
        if offset < 0 or offset % stride:
            raise ValueError(
                f"a rollout {offset} frames after the context's end starts at no multi-start "
                f"start (every {stride} frames)"
            )
        starts.append(context_steps + offset)
        seeds.append([rollout_seed(offset // stride, members, validation)])
    _, targets = split_context(series, context_steps)
    truth = DeviceQuantities(dx, dy)
    for first in range(0, targets.shape[0], chunk_t):
        truth.add(to_device(targets[first : first + chunk_t]))
    truth = truth.series()
    quantities = [DeviceRolloutQuantities(dx, dy) for _ in starts]
    for block in StartBlocks(model, series, starts, check.steps, seeds, chunk_t, batch_size):
        for k, ensemble in block.ensembles.items():
            for frames in ensemble:
                quantities[k].add(frames)
    return [rollout_scores(q.series(), truth, check) for q in quantities]


def start_ensembles(
    model: ForecastModel,
    frames,
    starts: Sequence[int],
    leads: int,
    seeds: Iterable[Iterable[int]],
    scale: np.ndarray,
    accumulator: Callable = DeviceCrpsAccumulator,
    batch_size: int = 1,
    chunk_t: int = DEFAULT_CHUNK_T,
) -> list:
    """The multi-start skill's forecasts, scored: an `accumulator(leads,
    scale)` per start of `starts` (`metrics.DeviceCrpsAccumulator`, or
    `ensemble.DeviceEnsembleAccumulator` for the spread too), fed that
    start's members for its own `seeds` (a list per start,
    `protocol.start_seeds`) over `leads` lead times against the truth
    at the same frames of `frames`, as they stream on the device
    (`protocol.StartBlocks`, `batch_size` trajectories per call where the
    model can)."""
    late = [s for s in starts if s + leads > frames.shape[0]]
    if late:
        raise ValueError(
            f"starts {late} have no truth for {leads} leads in {frames.shape[0]} frames"
        )
    stream = StartBlocks(model, frames, starts, leads, seeds, chunk_t, batch_size)
    accumulators = [accumulator(leads, scale) for _ in stream.starts]
    # Every start's truth on the device at once (837 frames on the
    # validation dataset, ~1 GB): copied a block per start instead, the
    # starts' overlapping leads would move ~4.7 GB per validation (~1 s).
    first = min(starts)
    truth = to_device(frames[first : max(starts) + leads])
    for block in stream:
        for k, members in block.ensembles.items():
            lead = stream.starts[k] - first + block.first
            accumulators[k].add_block(block.first, truth[lead : lead + block.steps], members)
    return accumulators


class RunSelection:
    """The selection rule over one training run's validations: which one's
    network early stopping keeps, and a search's trial's score while it
    trains (which ASHA prunes on where a search prunes; a trial's result is
    its final scoring, `training/tuning.py`).

    A validation's own rollouts are few (`evaluation.rollouts`'
    `monitor_starts`: 8), drawn anew at every validation, and early
    stopping keeps a run's best validation, the best of many draws: judged
    by its own 8 alone, a recipe whose rollouts are usable 52% of the time
    has at least 7 of them usable at some validation in 3 of 4
    30-validation runs, and its best validation would then rank on skill
    like a stable one. So a validation is judged with the
    `2 * neighbors + 1` validations nearest it (itself included), shifted
    inward at the ends of the run so that every validation is judged with as
    many (fewer only while the run has fewer), their rollouts pooled: its
    `usable_fraction` is the share of them usable (stable over their whole
    length and in the drift band, `usable.rollout_scores`), and its score is
    `metrics.selection_score` with that fraction against `threshold` as the
    first key, then the median of those rollouts' stable steps (and, for an
    unstable median, of their peak ratios), then the validation's own skill
    -- its members' seeds are the same at every validation, so on skill
    epochs compare like with like. Neighboring windows share most of their
    rollouts, so a run's windows are far fewer independent chances to get
    lucky than its validations; and a network usable at an isolated epoch,
    which a retrain (a new draw of the recipe) is unlikely to repeat,
    doesn't reach the threshold: its neighbors' failures count against it. A
    validation whose own rollouts' usable fraction falls short of the
    threshold doesn't count as reaching it
    (`metrics.usable_fraction_bonus`): its window's fraction speaks for its
    neighbors' networks, its own rollouts for its own, and the best skill
    among the windows reaching it is where a less stable network would win.
    It is kept only if no validation reaches the threshold with its own
    rollouts too.

    Of the validations that reach the threshold, those whose window's
    pooled rollouts are within the `limits` (`monitored_limits`: the
    median of each limited score over them at most its limit) rank above
    those that aren't, whatever their skill: what the final scoring holds a
    finalist's seed to, early stopping holds the kept network to, as far as
    a validation measures it, and the window's 40 rollouts estimate those
    medians far better than a validation's own 8 (no guard on its own
    here: a median isn't a share a lucky epoch reaches).

    Each validation's scores need `selection_score` and, to be judged with
    a window (`neighbors` above 0), `multistart_crps_mean`, `rollout_steps`,
    `rollouts`, `usable_rollouts` and every rollout's
    `rollout_<k>_stable_steps`, `rollout_<k>_peak_ratio` and
    `rollout_<k>_<score>` of each score the limits name
    (`selection_scores` gives them all, given the same limits). With
    `neighbors` 0 a validation is judged alone: its `selection_score`.

    Validations with the same window (the first and the last `neighbors +
    1` of a run share theirs) are ordered by their scores alone (`rank`).

    A validation's window settles once `neighbors` more validations follow
    it (and the run has a full window); until then a later validation can
    still change its score, so the best validation so far is provisional:
    the one early stopping would keep if the run ended now.
    """

    def __init__(
        self,
        neighbors: int,
        history: Iterable[Mapping[str, float]] = (),
        threshold: float = 0.8,
        limits: Mapping[str, float] | None = None,
    ) -> None:
        if neighbors < 0:
            raise ValueError(f"neighbors must be >= 0, got {neighbors}")
        if not 0.0 < threshold <= 1.0:
            raise ValueError(f"threshold must be in (0, 1], got {threshold}")
        self.neighbors = neighbors
        self.threshold = threshold
        self.limits = dict(limits or {})
        self.history = [dict(scores) for scores in history]

    def __len__(self) -> int:
        return len(self.history)

    def add(self, scores: Mapping[str, float]) -> None:
        """Record the next validation's scores."""
        self.history.append(dict(scores))

    @property
    def size(self) -> int:
        """How many validations a full window holds."""
        return 2 * self.neighbors + 1

    def window(self, index: int) -> range:
        """The validations `index` is judged with, as they stand."""
        m = min(self.size, len(self))
        start = min(max(index - self.neighbors, 0), len(self) - m)
        return range(start, start + m)

    def settled(self, index: int) -> bool:
        """Whether `index`'s window (so its score) is final."""
        return len(self) >= max(self.size, index + self.neighbors + 1)

    def rollouts(self, index: int) -> tuple[float, float]:
        """(usable rollouts, rollouts) of validation `index`."""
        scores = self.history[index]
        return scores["usable_rollouts"], scores["rollouts"]

    def usable_fraction(self, index: int) -> float:
        counts = [self.rollouts(i) for i in self.window(index)]
        return sum(usable for usable, _ in counts) / sum(total for _, total in counts)

    def pooled(self, index: int) -> list[dict[str, float]]:
        """The rollouts of validation `index`'s window, each as the scores
        its validation kept of it: `stable_steps`, `peak_ratio` and those
        the limits name."""
        scores = ["stable_steps", "peak_ratio", *(k.removeprefix(POOLED) for k in self.limits)]
        rollouts = []
        for i in self.window(index):
            other = self.history[i]
            for k in range(int(other["rollouts"])):
                missing = [s for s in scores if f"rollout_{k}_{s}" not in other]
                if missing:
                    raise ValueError(
                        f"validation {i} kept no {missing} of its rollout {k} to be judged "
                        "with its window"
                    )
                rollouts.append({s: other[f"rollout_{k}_{s}"] for s in scores})
        return rollouts

    def meets_limits(self, index: int) -> bool:
        """Whether validation `index`'s window's pooled rollouts are within
        the limits (always, without limits); judged alone (`neighbors` 0),
        its own."""
        if self.neighbors == 0:
            return bool(self.history[index].get("within_limits", 1.0))
        return within_limits(self.pooled(index), self.limits, f"validation {index}'s window")

    def score(self, index: int) -> float:
        """The validation's `selection_score`, judged with its window."""
        scores = self.history[index]
        if self.neighbors == 0:
            return scores["selection_score"]
        missing = [k for k in _WINDOW_KEYS if k not in scores]
        if missing:
            raise ValueError(f"validation {index} lacks {missing} to be judged with its window")
        pooled = self.pooled(index)
        return selection_score(
            scores["multistart_crps_mean"],
            member_median([r["stable_steps"] for r in pooled]),
            int(scores["rollout_steps"]),
            member_median([r["peak_ratio"] for r in pooled]),
            self.usable_fraction(index),
            self.threshold,
            # Rollouts in a full window: the run's rollouts per validation
            # are fixed.
            n_forecasts=self.size * int(scores["rollouts"]),
            own_fraction=scores["usable_rollouts"] / scores["rollouts"],
            within_limits=within_limits(pooled, self.limits, f"validation {index}'s window"),
        )

    def rank(self, index: int) -> tuple[float, float]:
        """What the validations are ordered by: the `score` and, between
        validations judged on the same window (at the ends of a run the
        first and last `neighbors + 1` share theirs), the score of the
        validation alone, its own rollouts and skill -- only there do its
        own draws decide."""
        return self.score(index), self.history[index]["selection_score"]

    def best(self) -> int:
        """The best validation so far (the first, on a tie of `rank`)."""
        if not self.history:
            raise ValueError("no validations recorded")
        return max(range(len(self)), key=lambda i: (self.rank(i), -i))
