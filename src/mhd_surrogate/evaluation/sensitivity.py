"""The finalists' sensitivity check (CLAUDE.md, "Data analysis"; README,
"Does the decision survive its numbers?"): does the decision between a
search's finalists hold when one of the rule's numbers moves to a
neighbouring value?

The rule's numbers -- the skill threshold, the usable fraction's threshold,
the stability limit, the drift band's offset limit -- were each set by a
judgement on the data at hand. A decision that holds when any of them moves
a little rests on the models; one that changes rests on where a line was
drawn, and at the rule's resolution the finalists are inseparable.
Re-deciding takes no forecast, only logged scores:

- the skill horizon and its tie-break at another threshold, from the final
  scoring's per-start CRPS curves (`multistart/val.json`);
- every rollout re-judged usable under another stability limit or band
  (`rejudged`), from its peak ratio, stable steps and band scores: the
  final scoring's pooled rollouts (`rollouts/val.json`) and, for an
  iterative finalist, the rollouts of the validations around its kept
  epoch (`window_rollouts`, logged per validation by
  `selection.selection_scores`);
- the fractions against another threshold, in the ranking and the gate.

Under another stability limit, whether a rollout stays stable over all its
steps is exact (its peak ratio is over the whole rollout), but how many
steps one that fails stays stable is only bounded, and with it the median
stable steps that rank a finalist short of the usable threshold. The
winner's never is: a finalist that passes the gate has most of its ranked
rollouts usable (the threshold is above a half), so their median is all
the steps. Only the order among finalists that fail the gate can be
uncertain (`Judgement.stable_steps_known`).

It is conditional on the checkpoints the base rule kept: early stopping
kept one network per run and dropped the rest, so a variant re-ranks the
finalists but can't re-choose their epochs.

The decision (`decide`) ranks the finalists by `metrics.selection_score` on
what the rule reads after the final scoring: the usable fraction the gate
checks (`evaluate.candidate_fraction`: an iterative finalist's window
around its kept epoch, a closed-form fit's pooled rollouts) against the
threshold, then those rollouts' median stable steps, then the final
scoring's multi-start skill horizon (8 members per start) with its
tie-break -- or, short of full stability, their median peak ratio --
without early stopping's guard against an epoch none of whose own
rollouts is usable (`metrics.usable_fraction_bonus`'s `own_usable`). In
training those two rollouts are the only direct look at the epoch's
network; a finalist's network has since been rolled out from every start
by the final scoring, whose rollouts the gate checks. So among the
finalists that pass the gate, all reaching the threshold with a median of
all the steps, the skill horizon and its tie-break decide. The winner is
the best-ranked finalist that passes the gate
(`gate.gate_failures`: both fractions at least the threshold, the pooled
rollouts' relative physics medians within the limits); the incumbent is a
finalist like the others and passes its own limits by construction. An
iterative finalist trained before its window's band scores were logged
has no fraction to show: it fails that check, as the gate fails a missing
score, and ranks as if none of its rollouts were usable.

The base rule decides. A different winner under a neighbouring setting
says the finalists are inseparable at the rule's resolution, which calls
for more evidence (cross-validation over the realizations), not for the
setting that gives the preferred answer.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace

import numpy as np

from mhd_surrogate.evaluation.gate import gate_failures
from mhd_surrogate.evaluation.metrics import capped_skill, member_median, selection_score
from mhd_surrogate.evaluation.selection import RunSelection
from mhd_surrogate.evaluation.usable import UsableCheck, band_keys, in_band

# The rule's numbers a variant may move (`RuleSettings`' fields, the names
# the evaluation config's `sensitivity` lists their neighbours under).
KNOBS = ("skill_threshold", "usable_threshold", "max_ratio", "max_offset")
# The gate's absolute checks: the fractions, both against the usable threshold.
FRACTIONS = ("usable_rollout_fraction", "usable_fraction")


@dataclass(frozen=True)
class RuleSettings:
    """The numbers a variant of the rule moves: the skill threshold (a
    CRPS), the threshold of the usable fraction (in the ranking and both of
    the gate's fractions), the stability limit (`UsableCheck.max_ratio`)
    and the drift band's offset limit."""

    skill_threshold: float
    usable_threshold: float
    max_ratio: float
    max_offset: float

    def __post_init__(self) -> None:
        # Above a half, a finalist reaching it has its median stable steps
        # known under any stability limit (the module docstring).
        if not 0.5 < self.usable_threshold <= 1.0:
            raise ValueError(f"usable_threshold must be in (0.5, 1], got {self.usable_threshold}")
        for name in ("skill_threshold", "max_ratio", "max_offset"):
            if not getattr(self, name) > 0:
                raise ValueError(f"{name} must be > 0, got {getattr(self, name)}")


@dataclass(frozen=True)
class Finalist:
    """What the decision reads of one finalist, all of it logged: `curves`,
    the final scoring's multi-start CRPS per start (row) and lead; `pooled`,
    its pooled rollouts' scores (`pooled.PooledRollouts.rollouts`); `steps`,
    the rollouts' length; and for an `iterative` finalist, `window`, the
    rollouts its usable fraction pools (`window_rollouts`; None if they
    weren't logged)."""

    name: str
    curves: np.ndarray
    pooled: list[dict[str, float]]
    steps: int
    iterative: bool = False
    window: list[dict[str, float]] | None = None


@dataclass(frozen=True)
class Judgement:
    """One finalist under one setting: its usable fraction (NaN if unknown)
    and its pooled rollouts', the median stable steps of the rollouts it is
    ranked on (a lower bound unless `stable_steps_known`, see `rejudged`),
    its skill horizon and tie-break, its `selection_score` (on that bound)
    and why it fails the gate (empty if it passes)."""

    usable_fraction: float
    pooled_fraction: float
    stable_steps: float
    stable_steps_known: bool
    horizon: int
    tie_break: float
    score: float
    failures: list[str]

    @property
    def passes(self) -> bool:
        return not self.failures


@dataclass(frozen=True)
class Decision:
    """The finalists under one setting: each one's `judgements`, their
    `order` (best first) and the `winner`, the best that passes the gate
    (None if none does)."""

    judgements: dict[str, Judgement]
    order: list[str]
    winner: str | None


@dataclass(frozen=True)
class SensitivityReport:
    """The decision under the base rule and under each variant (`label`,
    decision), the base first."""

    decisions: list[tuple[str, Decision]] = field(default_factory=list)

    @property
    def base(self) -> Decision:
        return self.decisions[0][1]

    def flips(self) -> list[str]:
        """The variants under which another finalist wins (or none does)."""
        return [label for label, d in self.decisions[1:] if d.winner != self.base.winner]

    def verdict_changes(self) -> dict[str, list[str]]:
        """Per variant, the finalists whose gate verdict differs from the
        base rule's (variants with none left out)."""
        changes = {}
        for label, decision in self.decisions[1:]:
            changed = [
                name
                for name, judgement in decision.judgements.items()
                if judgement.passes != self.base.judgements[name].passes
            ]
            if changed:
                changes[label] = changed
        return changes


def variants(
    base: RuleSettings, neighbours: Mapping[str, Sequence[float]]
) -> list[tuple[str, RuleSettings]]:
    """The base rule and, one knob at a time, each of its `neighbours`
    (values by knob, `KNOBS`), labelled `<knob> <value>`."""
    unknown = sorted(set(neighbours) - set(KNOBS))
    if unknown:
        raise ValueError(f"unknown knobs {unknown}: the rule's are {list(KNOBS)}")
    out = [("base", base)]
    for knob in KNOBS:
        for value in neighbours.get(knob, ()):
            if value == getattr(base, knob):
                raise ValueError(f"{knob} {value:g} is the base rule's own")
            out.append((f"{knob} {value:g}", replace(base, **{knob: float(value)})))
    return out


def rejudged(
    rollouts: Sequence[Mapping[str, float]],
    check: UsableCheck,
    steps: int,
    scored_ratio: float,
) -> list[dict[str, float]]:
    """Each rollout of `steps` steps, logged under the stability limit
    `scored_ratio`, judged anew under `check`:

    - `stable`: stable over all its steps, its `peak_ratio` (over the whole
      rollout; NaN fails) within `check.max_ratio` -- exact, since the
      check fails the first block above the limit;
    - `stable_steps` and `stable_steps_high`, the bounds of how long it
      stays stable: all its steps if it does; the logged count under the
      limit it was scored under; otherwise, failing somewhere before its
      last block, no later than logged under a tighter limit (from 0) and
      no earlier under a looser one;
    - `in_band` (`usable.in_band`) and `usable`, stable and in the band.
    """
    last_block = (steps - 1) // check.block_steps * check.block_steps
    out = []
    for rollout in rollouts:
        logged = float(rollout["stable_steps"])
        stable = peak_ratio(rollout) <= check.max_ratio  # NaN fails
        if stable:
            low = high = float(steps)
        elif check.max_ratio == scored_ratio:
            low = high = logged
        elif check.max_ratio < scored_ratio:
            low, high = 0.0, min(logged, last_block)
        else:
            low, high = logged, float(last_block)
        banded = in_band(rollout, check)
        out.append(
            {
                **rollout,
                "stable": float(stable),
                "stable_steps": low,
                "stable_steps_high": high,
                "in_band": float(banded),
                "usable": float(banded and stable),
            }
        )
    return out


def peak_ratio(rollout: Mapping[str, float]) -> float:
    """A rollout's peak ratio as the rule reads it: the larger of its energy
    and enstrophy ones (NaN if either is), or the one logged already."""
    if "peak_ratio" in rollout:
        return float(rollout["peak_ratio"])
    return float(np.max([rollout["energy_peak_ratio"], rollout["enstrophy_peak_ratio"]]))


def judge(
    finalist: Finalist,
    settings: RuleSettings,
    check: UsableCheck,
    max_scores: Mapping[str, float],
    tie_break_lead: int,
    n_forecasts: int,
) -> Judgement:
    """`finalist` under `settings` (see the module docstring): `check`,
    the one its rollouts were scored under, with the setting's stability
    and offset limits, the gate's relative limits `max_scores` (on the
    pooled rollouts' medians), the tie-break at `tie_break_lead` below the
    cap, and the fraction's tier weighted for up to `n_forecasts` rollouts
    (the most any finalist is ranked on, so that every finalist is weighted
    alike)."""
    scored_ratio = check.max_ratio
    check = replace(check, max_ratio=settings.max_ratio, max_offset=settings.max_offset)
    pooled = rejudged(finalist.pooled, check, finalist.steps, scored_ratio)
    pooled_fraction = float(np.mean([r["usable"] for r in pooled]))
    if not finalist.iterative:
        ranked, fraction = pooled, pooled_fraction
    elif finalist.window is not None:
        ranked = rejudged(finalist.window, check, finalist.steps, scored_ratio)
        fraction = float(np.mean([r["usable"] for r in ranked]))
    else:
        ranked, fraction = pooled, math.nan
    horizon, tie_break = capped_skill(
        np.asarray(finalist.curves, dtype=np.float64).mean(axis=0),
        settings.skill_threshold,
        tie_break_lead,
    )
    stable_steps = member_median([r["stable_steps"] for r in ranked])
    known = stable_steps == member_median([r["stable_steps_high"] for r in ranked])
    score = selection_score(
        horizon,
        tie_break,
        stable_steps,
        finalist.steps,
        member_median([peak_ratio(r) for r in ranked]),
        0.0 if math.isnan(fraction) else fraction,
        settings.usable_threshold,
        n_forecasts=n_forecasts,
    )
    gated = {"usable_rollout_fraction": pooled_fraction, "usable_fraction": fraction}
    for key in max_scores:
        gated[key] = member_median([r[key.removeprefix("rollout_")] for r in pooled])
    failures = gate_failures(gated, max_scores, dict.fromkeys(FRACTIONS, settings.usable_threshold))
    return Judgement(
        fraction, pooled_fraction, stable_steps, known, horizon, tie_break, score, failures
    )


def decide(
    finalists: Sequence[Finalist],
    settings: RuleSettings,
    check: UsableCheck,
    max_scores: Mapping[str, float],
    tie_break_lead: int,
) -> Decision:
    """The decision between `finalists` under `settings`: each one
    `judge`d, ranked by its score (on a tie, the one listed first), and the
    best that passes the gate the winner. The order among finalists that
    fail the gate can rest on a bound of their stable steps (see the module
    docstring); the winner's never does."""
    names = [f.name for f in finalists]
    if not finalists or len(set(names)) != len(names):
        raise ValueError(f"the finalists need distinct names, got {names}")
    if len({f.steps for f in finalists}) != 1:
        raise ValueError("the finalists' rollouts differ in length: their scores don't compare")
    n_forecasts = max(
        len(f.window if f.iterative and f.window is not None else f.pooled) for f in finalists
    )
    judgements = {
        f.name: judge(f, settings, check, max_scores, tie_break_lead, n_forecasts)
        for f in finalists
    }
    order = sorted(names, key=lambda name: -judgements[name].score)
    winner = next((name for name in order if judgements[name].passes), None)
    return Decision(judgements, order, winner)


def sensitivity(
    finalists: Sequence[Finalist],
    base: RuleSettings,
    neighbours: Mapping[str, Sequence[float]],
    check: UsableCheck,
    max_scores: Mapping[str, float],
    tie_break_lead: int,
) -> SensitivityReport:
    """The decision between `finalists` under the base rule and each of its
    one-knob `variants`."""
    return SensitivityReport(
        [
            (label, decide(finalists, settings, check, max_scores, tie_break_lead))
            for label, settings in variants(base, neighbours)
        ]
    )


def validations(metrics: Mapping[str, Sequence[tuple[int, float]]]) -> list[dict[str, float]]:
    """A training run's validations in order, from its logged metric
    histories (`metrics[key]`, (step, value) pairs, the `val_monitor.`
    prefix dropped, plus `epoch`): every key's value at each step where a
    `selection_score` was logged, the step order being the validations'."""
    if "selection_score" not in metrics:
        raise ValueError("no validation scores (selection_score) in the run's history")
    steps = sorted({step for step, _ in metrics["selection_score"]})
    by_step: dict[int, dict[str, float]] = {step: {} for step in steps}
    for key, history in metrics.items():
        for step, value in history:
            if step in by_step:
                by_step[step][key] = float(value)
    return [by_step[step] for step in steps]


def kept_index(history: Sequence[Mapping[str, float]], epoch: int) -> int:
    """The index of the validation at `epoch` (the run's kept one)."""
    matches = [i for i, scores in enumerate(history) if scores.get("epoch") == epoch]
    if len(matches) != 1:
        raise ValueError(f"{len(matches)} validations at epoch {epoch}, expected 1")
    return matches[0]


def window_rollouts(
    history: Sequence[Mapping[str, float]],
    index: int,
    neighbors: int,
    channel_names: Sequence[str],
) -> list[dict[str, float]] | None:
    """The rollouts an iterative finalist's usable fraction pools: those of
    the validations around its kept validation `index` in its run's
    `history` (`selection.RunSelection`'s window, the run being over), each
    with its stable steps, peak ratio and band scores. None if the run
    didn't log their band scores (trained before `selection_scores` did)."""
    keys = ["stable_steps", "peak_ratio", *band_keys(channel_names)]
    rollouts = []
    for i in RunSelection(neighbors, history).window(index):
        scores = history[i]
        if "rollouts" not in scores:
            return None
        for k in range(int(scores["rollouts"])):
            if any(f"rollout_{k}_{key}" not in scores for key in keys):
                return None
            rollouts.append({key: scores[f"rollout_{k}_{key}"] for key in keys})
    return rollouts
