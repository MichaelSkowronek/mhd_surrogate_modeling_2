"""The finalists' sensitivity check (docs/evaluation.md, "Does the
decision survive its numbers?"): does the decision between a search's
finalists hold when one of the rule's numbers moves to a neighbouring
value?

The rule's numbers -- the usable fraction's threshold, the stability limit,
the drift band's offset limit and the CRPS margin within which finalists
tie -- were each set by a judgement on the data at hand. A decision that
holds when any of them moves a little rests on the models; one that
changes rests on where a line was drawn, and at the rule's resolution the
finalists are inseparable. The skill itself has no threshold: the rule
ranks by the CRPS averaged over the multi-start skill's starts and leads
(every lead every start reaches), from the final scoring's per-start curves
(`multistart/val.json`), the same under every variant; the margin says
which of its differences decide. Re-deciding takes no forecast, only
logged scores:

- every rollout of the final scoring's pooled rollouts (`rollouts/val.json`)
  re-judged usable under another stability limit or band (`rejudged`),
  from its peak ratio, stable steps and band scores;
- their usable fraction against another threshold, in the ranking and the
  gate;
- the finalists' skills compared within another margin.

A decision the margin's neighbours flip is one where the CRPS and the
tie-break disagree on differences the margin can't resolve.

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

A finalist is a recipe (since 2026-12-09): an iterative model's runs, seeds
0-4 and, if the seed rule calls for them, 5-9, or the one fit of a
closed-form model (a `Finalist` of `Checkpoint`s). Seeds of one recipe
differ by as much as the recipes a search compares (flow matching noise
0.03's seeds 0-4: a mean CRPS of 0.329-0.343, and 12 to 62 of 62 rollouts
usable, the most skilful seed the one that blows up), so one checkpoint per
finalist would judge a draw, not the recipe.

Each checkpoint is judged (`judge`) by `metrics.selection_score` on what
the rule reads after the final scoring: the usable fraction of the pooled
rollouts, the one the gate checks, against the threshold, then those
rollouts' median stable steps, then the final scoring's multi-start
skill, its mean CRPS (8 members per start) -- or, short of full
stability, their median peak ratio -- and against the gate
(`gate.gate_failures`: the pooled usable fraction at least the threshold,
the pooled rollouts' relative physics medians, and an iterative canonical
model's other limits, within theirs). For the
tie-break it also gets the share of its pooled rollouts usable under a
stricter stability limit (`Judgement.strict_fraction`), which tells
apart the checkpoints the usable fraction counts alike: above the
threshold a network can still run hot in some of its rollouts.
Iterative or closed-form, a checkpoint's pooled rollouts are its
network's own, from every start, so neither its training window nor
early stopping's guard on an epoch's own rollouts enters.

A challenger's checkpoint, any finalist's but the incumbent's, also
meets the challenger condition or fails (`evaluation.challenger`; since
2026-12-16):

- the median over its pooled rollouts of the energy and the enstrophy
  error in their later windows against the real flow's level
  (`usable.rollout_scores`' `<quantity>_later_clim_error`) within limits
  frozen before the search from a reference recipe's seeds, so that the
  search's winner doesn't set its own bar (`challenger_max_scores`);
- the median over its pooled rollouts of each channel's largest bulk-flow
  offset from the climatology's level over the windows covering a rollout
  (`<channel>_largest_clim_offset`) within a limit frozen before the
  search from the real records, above any continuation of the bulk flow's
  decline through them: a drift after the first window, which the band
  doesn't see and the energy barely does (also `challenger_max_scores`,
  since 2026-12-21);
- its multi-start skill score against the context climatology
  (`multistart_context_crpss_mean`, as its final scoring logged it,
  `Checkpoint.scores`) at least a limit above the score's noise for a
  forecast that only replays its context, whose expectation is 0
  (`challenger_min_scores`): its dynamics add something to the context.

The incumbent is exempt: Hankel DMD's rollouts decay to a fraction of the
real level, as every closed-form model's do, and its damped forecast
scores below the context climatology's, which is also why the condition
isn't one of the gate's limits while it is canonical; it becomes part of
them at the switch (below). A checkpoint that
fails the condition fails as one that fails the gate does: it counts
against its recipe under the seed rule and is never served.

The decision (`decide`) is between the recipes. Whether a recipe is
promotable follows the seed rule (`SeedRule`, fixed before any search
used it): all of seeds 0-4 pass the gate, or 4 of them do and, with seeds
5-9 trained too, at least 8 of the 10; 3 of 5 or fewer is not. Five seeds
can't tell a recipe that passes 95% of the time from one that passes 60%
(4 of 5 leaves anything from 0.34 to 0.99 in a 90% interval); the extra
seeds decide only the recipes at the line, and promote one passing 60% of
the time half as often as 4 of 5 alone (17% against 34%) while keeping
one passing 95% at 97%. The share is no sensitivity knob: the rule
itself gets the evidence a neighbour would call for. While a recipe needs
its extra seeds there is no decision (`Decision.pending`): its median
would move with them.

A recipe's skill is the median mean CRPS of its checkpoints that pass the
gate (since 2026-12-15): a seed that fails is never served, and noise
0.03's failing seed was its most skilful, so counting it would credit the
recipe with skill it can't serve; how often its seeds pass is the seed
rule's to judge. The promotable recipes whose skill lies within the CRPS
margin of the best one's are tied (`Decision.tied`): the margin is two
standard errors of the difference between two recipes' medians over five
seeds, so the CRPS can't order them. A tie-break acts only on a
difference beyond its own noise (since 2026-12-16): a tied recipe whose
median strict fraction over its passing checkpoints lies at least the
strict gap below the highest of theirs (`strict_contenders`; 0.08, 5 of
62 rollouts) ranks below the others, which rank with the incumbent first
(a challenger tied with it in every respect doesn't replace it on a lead
within the noise), then by their skill. The share of a recipe's
checkpoints that pass doesn't break ties: among promotable recipes it is
5 of 5, 9 of 10 or 8 of 10, no difference beyond its noise. The other
promotable recipes follow by their skill, then the pending ones the same
way, the others last by the share that pass, then the median of their
checkpoints' selection scores. The winner is the first promotable recipe,
and it serves, of its checkpoints that pass the gate and lie within the
margin of the best of them, the ones whose strict fraction lies less than
the gap below the highest of theirs, and of those the most skilful
(`RecipeJudgement.served`): choosing between a recipe's seeds on
validation is validation's to do, and the test evaluation lists every
seed. The incumbent is a finalist like the others, in every decision (it
is the skill a challenger has to beat while the gate has no skill limit,
so `check_sensitivity.py` requires it), judged against the gate's limits,
which a switch freezes so that its own seeds pass them.

If a challenger wins, the gate's limits are re-frozen from it
(`frozen_limits`; since 2026-12-17). A relative one, on the first
window's physics scores and, for an iterative model, the mean CRPS, is the
median over its checkpoints that pass plus the larger of the score's
margin and three standard deviations over them (`evaluation.gate_freeze`).
Not the served checkpoint's score plus the margin: seeds of one recipe
differ by about the enstrophy's margin, so a retrain, or an equally good
challenger's seed, would fail by which seed is served. Three and not two:
the incumbent's seeds are judged against these limits in the next
decision, where one that fails can leave it without a verdict or not
promotable, and no value of five to eight lies three standard deviations
above their median. A failing checkpoint's scores don't enter: a blown-up
one's would make the spread meaningless. The challenger condition's
limits move into the gate as they are, absolute: the winner doesn't set
its own bar on them, and as the incumbent it is no longer exempt. A
relative limit can come out looser than the one it replaces, from a recipe
whose seeds spread more: `limit_changes` puts each limit beside the one it
replaces, so that the promotion names those that got looser. They aren't
capped at their predecessors (since 2026-12-18): at the first switch those
are Hankel DMD's, far above any flow-matching seed, and a cap that binds
would fail the winner's own seeds, which the three standard deviations are
there to prevent.

The base rule decides. A different winning recipe under a neighbouring
setting (or none, a recipe pending there) says the finalists are
inseparable at the rule's resolution, which calls for more evidence, not
for the setting that gives the preferred answer. The evidence is fixed in
advance (`SensitivityReport.extra_seeds_needed`): each recipe in a flip
that lacks its extra seeds gets them, and once every one has them the
base rule decides, a flip that remains recorded with the promotion. Extra
seeds settle a flip that noise made, not a real trade-off between skill
and the long rollouts, which more seeds only measure better, so the
procedure stops there. Another seed of the winner served is reported
apart (`SensitivityReport.served_changes`).
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace

import numpy as np

from mhd_surrogate.evaluation.gate import gate_failures
from mhd_surrogate.evaluation.metrics import member_median, selection_score
from mhd_surrogate.evaluation.usable import UsableCheck, in_band

# The rule's numbers a variant may move (`RuleSettings`' fields, the names
# the evaluation config's `sensitivity` lists their neighbours under).
KNOBS = ("usable_threshold", "max_ratio", "max_offset", "crps_margin")
# The gate's absolute check: the pooled rollouts' usable fraction, against
# the usable threshold.
FRACTION = "usable_rollout_fraction"
# The ranked skill, as the final scoring logs it: the gate limits an
# iterative canonical model's.
CRPS = "multistart_crps_mean"
# A recipe's verdict under the seed rule (`SeedRule.verdict`).
PROMOTABLE = "promotable"
PENDING = "needs its extra seeds"
NOT_PROMOTABLE = "not promotable"
# How far two checkpoints' stability references may lie apart and still be
# the same truth's under the same definition: each is reduced in float32 on
# the device its checkpoint was scored on (the CPU's and the GPU's validation
# references agree to 1e-8, 2026-12-08).
REFERENCE_RTOL = 1e-6
# How far below the strict gap a lag may lie from rounding alone (1 - 0.92
# is 0.07999999999999996 in float64).
GAP_ROUNDING = 1e-12
# The decimals a frozen limit is rounded up to.
LIMIT_DECIMALS = 4


@dataclass(frozen=True)
class RuleSettings:
    """The rule's numbers the decision reads (`evaluation.finalist_ties`
    for the last two): the threshold of the usable fraction (in the ranking
    and the gate), the stability limit (`UsableCheck.max_ratio`), the drift
    band's offset limit, the CRPS margin within which finalists tie
    (`crps_margin`), the stricter stability limit of the strict fraction
    that breaks the tie (`strict_max_ratio`, at most the stability limit)
    and how far one strict fraction must lie below another to lose the tie
    (`strict_min_gap`). A variant moves one of the `KNOBS`; the strict
    limit and gap aren't: they act only inside the margin, which is."""

    usable_threshold: float
    max_ratio: float
    max_offset: float
    crps_margin: float
    strict_max_ratio: float
    strict_min_gap: float

    def __post_init__(self) -> None:
        # Above a half, a checkpoint reaching it has its median stable steps
        # known under any stability limit (the module docstring).
        if not 0.5 < self.usable_threshold <= 1.0:
            raise ValueError(f"usable_threshold must be in (0.5, 1], got {self.usable_threshold}")
        for name in ("max_ratio", "max_offset"):
            if not getattr(self, name) > 0:
                raise ValueError(f"{name} must be > 0, got {getattr(self, name)}")
        if not self.crps_margin >= 0:
            raise ValueError(f"crps_margin must be >= 0, got {self.crps_margin}")
        if not 0 < self.strict_max_ratio <= self.max_ratio:
            raise ValueError(
                f"strict_max_ratio must be in (0, max_ratio = {self.max_ratio:g}], got "
                f"{self.strict_max_ratio}"
            )
        if not 0 < self.strict_min_gap <= 1:
            raise ValueError(f"strict_min_gap must be in (0, 1], got {self.strict_min_gap}")


@dataclass(frozen=True)
class SeedRule:
    """When an iterative recipe is promotable (`evaluation.finalist_seeds`):
    all of its `first` seeds (0 to first - 1) pass the gate; or, with at
    least `extend_at` of them passing but not all, its `extra` seeds more
    are trained and at least `min_total` of all of them pass. A
    closed-form model's one fit passes or doesn't."""

    first: int
    extend_at: int
    extra: int
    min_total: int

    def __post_init__(self) -> None:
        if not 0 < self.extend_at < self.first:
            raise ValueError(
                f"extend_at must be in (0, first = {self.first}), got {self.extend_at}"
            )
        if self.extra < 1:
            raise ValueError(f"extra must be >= 1, got {self.extra}")
        if not self.extend_at < self.min_total <= self.first + self.extra:
            raise ValueError(
                f"min_total must be in (extend_at, first + extra] = ({self.extend_at}, "
                f"{self.first + self.extra}], got {self.min_total}"
            )

    def verdict(self, passes: Sequence[bool]) -> str:
        """`PROMOTABLE`, `PENDING` or `NOT_PROMOTABLE` for a recipe whose
        checkpoints pass the gate as `passes`, in seed order: one (a
        closed-form fit), its first seeds, or those and its extra ones. The
        first seeds decide unless they sit at the line, so extra seeds
        count only then (under a variant of the rule a recipe trained with
        them may not)."""
        n = len(passes)
        if n == 1:
            return PROMOTABLE if passes[0] else NOT_PROMOTABLE
        if n not in (self.first, self.first + self.extra):
            raise ValueError(
                f"a recipe has 1 checkpoint (a closed-form fit), {self.first} or "
                f"{self.first + self.extra} (its seeds), got {n}"
            )
        first = sum(map(bool, passes[: self.first]))
        if first == self.first:
            return PROMOTABLE
        if first < self.extend_at:
            return NOT_PROMOTABLE
        if n == self.first:
            return PENDING
        return PROMOTABLE if sum(map(bool, passes)) >= self.min_total else NOT_PROMOTABLE


@dataclass(frozen=True)
class Checkpoint:
    """What the decision reads of one trained network (or closed-form fit),
    all of it logged: `curves`, the final scoring's multi-start CRPS per
    start (row) and lead; `pooled`, its pooled rollouts' scores
    (`pooled.PooledRollouts.rollouts`); `steps`, the rollouts' length;
    `reference`, the stability reference their peak ratios are over
    (`PooledRollouts.stability_reference`); and `scores`, the final
    scoring's validation scores by name (without `val.`), of which the
    gate and the challenger condition read the ones that aren't pooled
    medians."""

    name: str
    curves: np.ndarray
    pooled: list[dict[str, float]]
    steps: int
    reference: Mapping[str, float]
    scores: Mapping[str, float] = field(default_factory=dict)


@dataclass(frozen=True)
class Finalist:
    """A finalist recipe: its `checkpoints`, one per seed of an iterative
    model in seed order (seeds 0-4, or 0-9 with its extra seeds) or the
    one fit of a closed-form model; `incumbent` if it is the canonical
    model's."""

    name: str
    checkpoints: Sequence[Checkpoint]
    incumbent: bool = False


@dataclass(frozen=True)
class Judgement:
    """One checkpoint under one setting: its pooled rollouts' usable fraction
    and median stable steps (a lower bound unless `stable_steps_known`, see
    `rejudged`), the share of them usable under the stricter stability limit
    of the tie-break (`strict_fraction`), its skill (`crps`, the
    multi-start CRPS averaged over the starts and the leads), its
    `selection_score` (on that bound) and why it fails the gate (empty if
    it passes)."""

    usable_fraction: float
    stable_steps: float
    stable_steps_known: bool
    strict_fraction: float
    crps: float
    score: float
    failures: list[str]

    @property
    def passes(self) -> bool:
        return not self.failures


@dataclass(frozen=True)
class RecipeJudgement:
    """One finalist under one setting: its `checkpoints`' judgements (by
    name, in seed order), how many of them pass the gate (`passing`), its
    `verdict` under the seed rule, its skill (`crps`, the median mean CRPS
    of the ones that pass) and their median `strict_fraction` (both NaN if
    none does), whether it is the `incumbent`, and the checkpoint it would
    serve (`served`, see `served_checkpoint`; None if none passes)."""

    checkpoints: dict[str, Judgement]
    passing: int
    verdict: str
    crps: float
    strict_fraction: float
    incumbent: bool
    served: str | None

    @property
    def promotable(self) -> bool:
        return self.verdict == PROMOTABLE

    @property
    def pending(self) -> bool:
        return self.verdict == PENDING

    @property
    def passing_share(self) -> float:
        return self.passing / len(self.checkpoints)


@dataclass(frozen=True)
class Decision:
    """The finalists under one setting: each one's `judgements`, their
    `order` (best first), the promotable ones tied within the CRPS margin
    of the best (`tied`, in their order), the ones that need their extra
    seeds before there is a decision (`pending`) and the `winner`, the
    best promotable one (None if none is, or while any is pending)."""

    judgements: dict[str, RecipeJudgement]
    order: list[str]
    tied: list[str]
    pending: list[str]
    winner: str | None

    @property
    def served(self) -> str | None:
        """The checkpoint the winner serves (None without a winner)."""
        return None if self.winner is None else self.judgements[self.winner].served


@dataclass(frozen=True)
class SensitivityReport:
    """The decision under the base rule and under each variant (`label`,
    decision), the base first."""

    decisions: list[tuple[str, Decision]] = field(default_factory=list)

    @property
    def base(self) -> Decision:
        return self.decisions[0][1]

    def flips(self) -> list[str]:
        """The variants under which another finalist wins (or none does,
        or a recipe needs its extra seeds)."""
        return [label for label, d in self.decisions[1:] if d.winner != self.base.winner]

    def extra_seeds_needed(self, seeds: SeedRule) -> list[str]:
        """The recipes a flip calls for the extra seeds of, in the base
        rule's order: the base winner and each flip's winner, or the
        recipes pending under it, that have only their first seeds (a
        closed-form fit has none to add). Empty, the flips that remain
        don't change the decision: the base rule's stands."""
        involved = set()
        for _, decision in self.decisions[1:]:
            if decision.winner != self.base.winner:
                involved.update({self.base.winner, decision.winner, *decision.pending})
        return [
            name
            for name in self.base.order
            if name in involved and len(self.base.judgements[name].checkpoints) == seeds.first
        ]

    def served_changes(self) -> list[str]:
        """The variants under which the same finalist wins but serves
        another checkpoint."""
        return [
            label
            for label, d in self.decisions[1:]
            if d.winner == self.base.winner and d.served != self.base.served
        ]

    def verdict_changes(self) -> dict[str, list[str]]:
        """Per variant, the checkpoints whose gate verdict differs from the
        base rule's (variants with none left out)."""
        base = {
            name: judgement
            for recipe in self.base.judgements.values()
            for name, judgement in recipe.checkpoints.items()
        }
        changes = {}
        for label, decision in self.decisions[1:]:
            changed = [
                name
                for recipe in decision.judgements.values()
                for name, judgement in recipe.checkpoints.items()
                if judgement.passes != base[name].passes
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
    checkpoint: Checkpoint,
    settings: RuleSettings,
    check: UsableCheck,
    max_scores: Mapping[str, float],
    n_forecasts: int,
    challenger_max_scores: Mapping[str, float] | None = None,
    challenger_min_scores: Mapping[str, float] | None = None,
    min_scores: Mapping[str, float] | None = None,
) -> Judgement:
    """`checkpoint` under `settings` (see the module docstring): `check`,
    the one its rollouts were scored under, with the setting's stability
    and offset limits, the gate's limits `max_scores` and, besides the
    usable fraction's, which is the setting's threshold, `min_scores` (on
    its `limited_score`s), and the fraction's tier weighted for up to
    `n_forecasts` rollouts (the most any checkpoint is ranked on, so that
    every one is weighted alike). Its strict fraction is the share of its
    rollouts in the setting's band whose peak ratio is within
    `settings.strict_max_ratio`. A challenger's checkpoint also fails if a
    score exceeds its `challenger_max_scores` limit or falls short of its
    `challenger_min_scores` one (the challenger condition; none for the
    incumbent's), each such failure marked as the condition's. Its score is
    `selection_score` within the limits only if it fails none of them but
    the usable fraction's, which the score's first key ranks by."""
    scored_ratio = check.max_ratio
    check = replace(check, max_ratio=settings.max_ratio, max_offset=settings.max_offset)
    pooled = rejudged(checkpoint.pooled, check, checkpoint.steps, scored_ratio)
    fraction = float(np.mean([r["usable"] for r in pooled]))
    strict = float(
        np.mean([bool(r["in_band"]) and peak_ratio(r) <= settings.strict_max_ratio for r in pooled])
    )
    crps = float(np.asarray(checkpoint.curves, dtype=np.float64).mean(axis=0).mean())
    stable_steps = member_median([r["stable_steps"] for r in pooled])
    known = stable_steps == member_median([r["stable_steps_high"] for r in pooled])
    gate_min = dict(min_scores or {})
    gated = {key: limited_score(checkpoint, pooled, key) for key in {**gate_min, **max_scores}}
    limits_failed = gate_failures(gated, max_scores, gate_min)
    upper, lower = dict(challenger_max_scores or {}), dict(challenger_min_scores or {})
    conditioned = {key: limited_score(checkpoint, pooled, key) for key in {**lower, **upper}}
    limits_failed += [
        f"challenger condition: {f}" for f in gate_failures(conditioned, upper, lower)
    ]
    score = selection_score(
        crps,
        stable_steps,
        checkpoint.steps,
        member_median([peak_ratio(r) for r in pooled]),
        fraction,
        settings.usable_threshold,
        n_forecasts=n_forecasts,
        within_limits=not limits_failed,
    )
    failures = gate_failures({FRACTION: fraction}, {}, {FRACTION: settings.usable_threshold})
    return Judgement(fraction, stable_steps, known, strict, crps, score, failures + limits_failed)


def limited_score(checkpoint: Checkpoint, pooled: Sequence[Mapping[str, float]], key: str) -> float:
    """The score `key` of `checkpoint` that the gate or the challenger
    condition limits: a pooled one (`rollout_<score>`) the median over its
    `pooled` rollouts (`pooled_median`), any other the one its final
    scoring logged (`Checkpoint.scores`), refused if it logged none: scored
    before the score existed, the checkpoint needs re-scoring."""
    if key.startswith("rollout_"):
        return pooled_median(checkpoint.name, pooled, key)
    if key not in checkpoint.scores:
        raise ValueError(
            f"{checkpoint.name}: its scoring logged no {key} (scored before it was): re-score "
            "the checkpoint"
        )
    return float(checkpoint.scores[key])


def pooled_median(name: str, rollouts: Sequence[Mapping[str, float]], key: str) -> float:
    """The pooled score `key` (`rollout_<score>`) of the checkpoint `name`:
    the median over its `rollouts` of each one's `<score>`, a NaN counting
    as the worst (`metrics.member_median`, as the scoring pools them).
    Refused if a rollout doesn't log it: scored before the score existed,
    the checkpoint needs re-scoring."""
    score = key.removeprefix("rollout_")
    missing = sum(score not in r for r in rollouts)
    if missing:
        raise ValueError(
            f"{name}: {missing} of its {len(rollouts)} pooled rollouts don't log {score} "
            "(scored before it was): re-score the checkpoint"
        )
    return member_median([r[score] for r in rollouts])


def decide(
    finalists: Sequence[Finalist],
    settings: RuleSettings,
    seeds: SeedRule,
    check: UsableCheck,
    max_scores: Mapping[str, float],
    challenger_max_scores: Mapping[str, float] | None = None,
    challenger_min_scores: Mapping[str, float] | None = None,
    min_scores: Mapping[str, float] | None = None,
) -> Decision:
    """The decision between `finalists` under `settings` and the seed rule
    `seeds` (see the module docstring): every checkpoint `judge`d against
    the gate's `max_scores` and `min_scores` (the latter without the usable
    fraction, whose limit is the setting's threshold), a challenger's
    (every finalist's but the incumbent's) under the challenger condition
    `challenger_max_scores` and `challenger_min_scores` too, each recipe
    `recipe_judgement`, the promotable recipes within the CRPS margin of
    the best first (`tied_recipes`), the rest after them (`recipe_rank`; on
    a tie, the one listed first), and the first promotable one the winner,
    unless a recipe is pending. The order among checkpoints that fail the
    gate can rest on a bound of their stable steps; the served one's never
    does."""
    names = [f.name for f in finalists]
    if not finalists or len(set(names)) != len(names):
        raise ValueError(f"the finalists need distinct names, got {names}")
    if sum(f.incumbent for f in finalists) > 1:
        raise ValueError("at most one finalist is the incumbent")
    upper, lower = dict(challenger_max_scores or {}), dict(challenger_min_scores or {})
    gate_min = dict(min_scores or {})
    if FRACTION in gate_min:
        raise ValueError(f"{FRACTION}'s limit is the setting's usable threshold, not min_scores'")
    shared = sorted((set(upper) | set(lower)) & {*max_scores, *gate_min, FRACTION})
    if shared:
        raise ValueError(
            f"{shared} are limits of both the gate and the challenger condition: one score, "
            "one limit"
        )
    checkpoints = [c for f in finalists for c in f.checkpoints]
    if any(not f.checkpoints for f in finalists):
        raise ValueError("every finalist needs a checkpoint")
    if len({c.name for c in checkpoints}) != len(checkpoints):
        raise ValueError("the checkpoints need distinct names")
    if len({c.steps for c in checkpoints}) != 1:
        raise ValueError("the checkpoints' rollouts differ in length: their scores don't compare")
    if not same_reference([c.reference for c in checkpoints]):
        raise ValueError(
            "the checkpoints' rollouts were judged against different stability references: "
            "their peak ratios don't compare"
        )
    n_forecasts = max(len(c.pooled) for c in checkpoints)
    judgements = {
        f.name: recipe_judgement(
            {
                c.name: judge(
                    c,
                    settings,
                    check,
                    max_scores,
                    n_forecasts,
                    None if f.incumbent else upper,
                    None if f.incumbent else lower,
                    gate_min,
                )
                for c in f.checkpoints
            },
            seeds,
            settings.crps_margin,
            settings.strict_min_gap,
            incumbent=f.incumbent,
        )
        for f in finalists
    }
    tied = tied_recipes(judgements, settings.crps_margin, settings.strict_min_gap)
    rest = sorted((n for n in names if n not in tied), key=lambda n: recipe_rank(judgements[n]))
    order = tied + rest
    pending = [name for name in order if judgements[name].pending]
    winner = None
    if not pending:
        winner = next((name for name in order if judgements[name].promotable), None)
    return Decision(judgements, order, tied, pending, winner)


def recipe_judgement(
    judgements: Mapping[str, Judgement],
    seeds: SeedRule,
    margin: float,
    min_gap: float,
    incumbent: bool = False,
) -> RecipeJudgement:
    """A recipe from its checkpoints' `judgements` (in seed order): its
    verdict under `seeds`, its skill the median mean CRPS of the ones that
    pass the gate (a NaN, a forecast that blew up, counting as the worst),
    their median strict fraction (both NaN if none passes), and the
    checkpoint it serves (`served_checkpoint` within `margin`, by
    `min_gap`)."""
    passing = [j for j in judgements.values() if j.passes]
    return RecipeJudgement(
        checkpoints=dict(judgements),
        passing=len(passing),
        verdict=seeds.verdict([j.passes for j in judgements.values()]),
        crps=member_median([j.crps for j in passing]) if passing else math.nan,
        strict_fraction=member_median([j.strict_fraction for j in passing])
        if passing
        else math.nan,
        incumbent=incumbent,
        served=served_checkpoint(judgements, margin, min_gap),
    )


def served_checkpoint(
    judgements: Mapping[str, Judgement], margin: float, min_gap: float
) -> str | None:
    """The checkpoint a recipe serves: of its `judgements` that pass the
    gate, the ones whose mean CRPS lies within `margin` of the lowest of
    theirs, of those the `strict_contenders` (their strict fraction less
    than `min_gap` below the highest of theirs), and of those the one with
    the lowest mean CRPS (on a tie, the one listed first); None if none
    passes."""
    passing = [name for name, j in judgements.items() if j.passes]
    if not passing:
        return None
    best = min(_skill(judgements[name].crps) for name in passing)
    within = [name for name in passing if _skill(judgements[name].crps) <= best + margin]
    strict = {name: judgements[name].strict_fraction for name in within}
    contenders = strict_contenders(strict, min_gap)
    return min(contenders, key=lambda name: _skill(judgements[name].crps))


def tied_recipes(
    recipes: Mapping[str, RecipeJudgement], margin: float, min_gap: float
) -> list[str]:
    """The promotable `recipes` whose skill lies within `margin` of the
    best of theirs: the `strict_contenders` among them (their strict
    fraction less than `min_gap` below the highest of theirs) first, the
    incumbent first among those, then by their skill; the rest after them
    the same way (on a tie, the one listed first). Empty if none is
    promotable."""
    promotable = [name for name, recipe in recipes.items() if recipe.promotable]
    if not promotable:
        return []
    best = min(_skill(recipes[name].crps) for name in promotable)
    tied = [name for name in promotable if _skill(recipes[name].crps) <= best + margin]
    contenders = strict_contenders({name: recipes[name].strict_fraction for name in tied}, min_gap)
    return sorted(
        tied,
        key=lambda name: (
            name not in contenders,
            not recipes[name].incumbent,
            _skill(recipes[name].crps),
        ),
    )


def strict_contenders(strict: Mapping[str, float], min_gap: float) -> list[str]:
    """Of the candidates' `strict` fractions (by name), the ones that lie
    less than `min_gap` below the highest: a smaller lead is within the
    rollouts' noise, a larger one isn't (the module docstring). In the
    order given; a lag equal to the gap up to rounding counts as reaching
    it."""
    top = max(strict.values())
    return [name for name, value in strict.items() if top - value < min_gap - GAP_ROUNDING]


def recipe_rank(recipe: RecipeJudgement) -> tuple:
    """A recipe's sort key outside the tie, best first: promotable ones by
    their skill (lower first, a NaN last), then pending ones the same way;
    then the rest by the share of their checkpoints that pass the gate,
    then by the median of their selection scores (the rule as one
    number)."""
    if recipe.promotable or recipe.pending:
        return (0 if recipe.promotable else 1, _skill(recipe.crps))
    score = member_median([-j.score for j in recipe.checkpoints.values()])
    return (2, -recipe.passing_share, score)


def _skill(crps: float) -> float:
    """A mean CRPS as the ranking reads it: a NaN, a forecast that blew up,
    is infinitely bad."""
    return math.inf if math.isnan(crps) else crps


def frozen_limits(
    winner: Finalist,
    recipe: RecipeJudgement,
    margins: Mapping[str, float],
    seed_sds: float,
    max_scores: Mapping[str, float],
    min_scores: Mapping[str, float],
    challenger_max_scores: Mapping[str, float] | None = None,
    challenger_min_scores: Mapping[str, float] | None = None,
) -> tuple[dict[str, float], dict[str, float]]:
    """The gate's limits once `winner`, judged as `recipe`, is canonical:
    its `max_scores` and `min_scores` (see the module docstring).

    - The relative ones, the scores of `margins` (all better lower): the
      median over the winner's checkpoints that pass plus the larger of the
      score's margin and `seed_sds` standard deviations over them, rounded
      up (to `LIMIT_DECIMALS`), so that rounding fails no checkpoint. A
      closed-form model's one fit has no spread, so its score plus the
      margin, and no limit on the skill (`CRPS`): a retrain reproduces it.
    - The absolute ones as they stand: the present gate's `max_scores`
      without a margin and its `min_scores` (the usable fraction's
      included), and the challenger condition's, which the winner met and
      from now on has to keep.
    """
    if not recipe.promotable:
        raise ValueError(
            f"{winner.name} isn't promotable ({recipe.verdict}): no gate is frozen from it"
        )
    passing = [c for c in winner.checkpoints if recipe.checkpoints[c.name].passes]
    closed_form = len(winner.checkpoints) == 1
    upper = {}
    for key, margin in margins.items():
        if closed_form and key == CRPS:
            continue
        scores = [limited_score(c, c.pooled, key) for c in passing]
        spread = 0.0 if closed_form else float(np.std(scores, ddof=1))
        upper[key] = _round_up(float(np.median(scores)) + max(margin, seed_sds * spread))
    absolute = {**max_scores, **(challenger_max_scores or {})}
    upper.update({key: limit for key, limit in absolute.items() if key not in margins})
    return upper, {**min_scores, **(challenger_min_scores or {})}


@dataclass(frozen=True)
class LimitChange:
    """One of the gate's limits at a switch (`limit_changes`): on `key`,
    an upper limit (`upper`) or a lower one, the `present` one it replaces
    (None if the score has none yet) and where that one is (`source`:
    "gate" or "challenger", None if there is none), and the `frozen` one
    (None if the score loses its limit)."""

    key: str
    upper: bool
    present: float | None
    source: str | None
    frozen: float | None

    @property
    def looser(self) -> bool:
        """Whether the frozen limit lets through a score the present one
        doesn't: a higher upper limit, a lower lower one, or none at all
        where there was one. A score that gets its first limit isn't."""
        if self.present is None:
            return False
        if self.frozen is None:
            return True
        return self.frozen > self.present if self.upper else self.frozen < self.present


def limit_changes(
    frozen_max: Mapping[str, float],
    frozen_min: Mapping[str, float],
    max_scores: Mapping[str, float],
    min_scores: Mapping[str, float],
    challenger_max_scores: Mapping[str, float] | None = None,
    challenger_min_scores: Mapping[str, float] | None = None,
) -> list[LimitChange]:
    """The gate's limits frozen at a switch (`frozen_limits`' `frozen_max`
    and `frozen_min`) beside the ones they replace: the present gate's
    (`max_scores`, `min_scores`), or else the challenger condition's, which
    moves into the gate. A present limit with no frozen one comes last, as
    one the score loses. Upper limits first, each in the frozen limits'
    order."""
    present = {
        True: (max_scores, challenger_max_scores or {}),
        False: (min_scores, challenger_min_scores or {}),
    }
    changes = []
    for upper, frozen in ((True, frozen_max), (False, frozen_min)):
        gate, challenger = present[upper]
        for key, limit in frozen.items():
            if key in gate:
                changes.append(LimitChange(key, upper, gate[key], "gate", limit))
            elif key in challenger:
                changes.append(LimitChange(key, upper, challenger[key], "challenger", limit))
            else:
                changes.append(LimitChange(key, upper, None, None, limit))
    for upper, frozen in ((True, frozen_max), (False, frozen_min)):
        for source, limits in zip(("gate", "challenger"), present[upper], strict=True):
            changes.extend(
                LimitChange(key, upper, limit, source, None)
                for key, limit in limits.items()
                if key not in frozen
            )
    return changes


def _round_up(limit: float) -> float:
    """`limit` rounded up to `LIMIT_DECIMALS`, float noise aside."""
    scale = 10**LIMIT_DECIMALS
    return math.ceil(round(limit * scale, 6)) / scale


def same_reference(references: Sequence[Mapping[str, float]]) -> bool:
    """Whether every one of `references` (quantity -> value) names the same
    quantities with the same values, within `REFERENCE_RTOL`."""
    first = references[0]
    return all(
        set(other) == set(first)
        and all(math.isclose(other[q], first[q], rel_tol=REFERENCE_RTOL) for q in first)
        for other in references[1:]
    )


def sensitivity(
    finalists: Sequence[Finalist],
    base: RuleSettings,
    neighbours: Mapping[str, Sequence[float]],
    seeds: SeedRule,
    check: UsableCheck,
    max_scores: Mapping[str, float],
    challenger_max_scores: Mapping[str, float] | None = None,
    challenger_min_scores: Mapping[str, float] | None = None,
    min_scores: Mapping[str, float] | None = None,
) -> SensitivityReport:
    """The decision between `finalists` under the base rule and each of its
    one-knob `variants`, the seed rule `seeds`, the gate's `max_scores` and
    `min_scores` and the challenger condition `challenger_max_scores` and
    `challenger_min_scores` the same in all (no variant moves a score
    these limits read, nor the limits; the usable fraction's is the
    setting's)."""
    return SensitivityReport(
        [
            (
                label,
                decide(
                    finalists,
                    settings,
                    seeds,
                    check,
                    max_scores,
                    challenger_max_scores,
                    challenger_min_scores,
                    min_scores,
                ),
            )
            for label, settings in variants(base, neighbours)
        ]
    )
