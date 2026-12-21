"""The finalists' sensitivity check (src/mhd_surrogate/evaluation/sensitivity.py)."""

import math
from dataclasses import replace

import numpy as np
import pytest

from mhd_surrogate.data.climatology import Climatology
from mhd_surrogate.evaluation.metrics import selection_score
from mhd_surrogate.evaluation.sensitivity import (
    CRPS,
    FRACTION,
    KNOBS,
    NOT_PROMOTABLE,
    PENDING,
    PROMOTABLE,
    Checkpoint,
    Finalist,
    LimitChange,
    RuleSettings,
    SeedRule,
    decide,
    frozen_limits,
    judge,
    limit_changes,
    peak_ratio,
    rejudged,
    same_reference,
    sensitivity,
    variants,
)
from mhd_surrogate.evaluation.usable import UsableCheck

CLIMATOLOGY = Climatology(
    channel_names=["u_x", "u_y"],
    window_steps=10,
    stride=5,
    block_steps=5,
    level=[1.0, 0.0],
    unit=[0.1, 0.2],
    slow_std=[0.05, 0.1],
    max_window_offset=[0.3, 0.1],
    std_ratio_range=[(0.9, 1.1), (0.95, 1.05)],
    quantity_level={"energy": 0.5, "enstrophy": 2.0},
    quantity_window_range={"energy": (0.99, 1.01), "enstrophy": (0.98, 1.02)},
    n_windows=4,
    source_datasets=["a"],
)
CHECK = UsableCheck(CLIMATOLOGY, steps=20, block_steps=5, max_ratio=2.0, slow_from=0)
BASE = RuleSettings(
    usable_threshold=0.8,
    max_ratio=2.0,
    max_offset=1.0,
    crps_margin=0.005,
    strict_max_ratio=1.5,
    strict_min_gap=0.08,
)
# All of seeds 0-4, or 4 of them and 8 of seeds 0-9.
SEEDS = SeedRule(first=5, extend_at=4, extra=5, min_total=8)
MAX_SCORES = {"rollout_energy_rel_error": 0.3}
NEIGHBOURS = {
    "usable_threshold": [0.7, 0.9],
    "max_ratio": [1.5, 3.0],
    "max_offset": [0.75, 1.25],
    "crps_margin": [0.0025, 0.0075],
}


def rollout(stable=20, offset=0.5, std=0.5, peaks=None, energy_error=0.1):
    """A pooled rollout's scores: `offset` and `std` both channels' band
    scores, its energy and enstrophy `peaks` by default within the limit
    of 2 if it is stable over all 20 steps, above it if not."""
    if peaks is None:
        peaks = (1.0, 1.0) if stable >= 20 else (3.0, 1.0)
    return {
        "stable_steps": float(stable),
        "energy_peak_ratio": peaks[0],
        "enstrophy_peak_ratio": peaks[1],
        "u_x_clim_offset": offset,
        "u_x_clim_std_ratio": std,
        "u_y_clim_offset": offset,
        "u_y_clim_std_ratio": std,
        "energy_rel_error": energy_error,
    }


def rising(first=0.105, step=0.01, leads=41, starts=2):
    """Multi-start curves whose average rises by `step` a lead from
    `first`, its mean over the 41 leads first + 20 step (0.305 by
    default)."""
    curve = first + step * np.arange(leads)
    return np.stack([curve - 0.01, curve + 0.01][:starts]) if starts == 2 else curve[None]


REFERENCE = {"energy": 0.9439, "enstrophy": 29.52}


def checkpoint(name, pooled, curves=None, reference=REFERENCE, scores=None):
    curves = rising() if curves is None else curves
    return Checkpoint(name, curves, pooled, 20, reference, scores or {})


def closed(name, pooled, curves=None, reference=REFERENCE):
    """A closed-form finalist: one checkpoint, named as it is."""
    return Finalist(name, [checkpoint(name, pooled, curves, reference)])


def seeds(name, *checkpoints):
    """A finalist recipe of `checkpoints` (pooled, curves) pairs, its seeds
    named `<name>/<k>`."""
    return Finalist(name, [checkpoint(f"{name}/{k}", *c) for k, c in enumerate(checkpoints)])


def judged(decision, name):
    """A closed-form finalist's one checkpoint's judgement."""
    return decision.judgements[name].checkpoints[name]


def test_the_variants_move_one_knob_at_a_time_in_the_rules_order():
    labels = [label for label, _ in variants(BASE, NEIGHBOURS)]

    assert labels == [
        "base",
        "usable_threshold 0.7",
        "usable_threshold 0.9",
        "max_ratio 1.5",
        "max_ratio 3",
        "max_offset 0.75",
        "max_offset 1.25",
        "crps_margin 0.0025",
        "crps_margin 0.0075",
    ]
    assert dict(variants(BASE, NEIGHBOURS))["max_offset 1.25"] == RuleSettings(
        0.8, 2.0, 1.25, 0.005, 1.5, 0.08
    )
    assert dict(variants(BASE, NEIGHBOURS))["crps_margin 0.0075"].crps_margin == 0.0075
    assert list(KNOBS) == ["usable_threshold", "max_ratio", "max_offset", "crps_margin"]


def test_a_variant_must_move_a_known_knob_off_the_base():
    with pytest.raises(ValueError, match="unknown knobs"):
        variants(BASE, {"block_steps": [50]})
    # The skill has no threshold to move since it is the mean CRPS.
    with pytest.raises(ValueError, match="unknown knobs"):
        variants(BASE, {"skill_threshold": [0.30]})
    with pytest.raises(ValueError, match="base rule's own"):
        variants(BASE, {"max_ratio": [2.0]})
    # The seed rule gets its own evidence at the line: no variant moves it.
    with pytest.raises(ValueError, match="unknown knobs"):
        variants(BASE, {"min_passing": [0.6, 1.0]})
    # The strict limit and gap act only inside the margin, which is a knob.
    with pytest.raises(ValueError, match="unknown knobs"):
        variants(BASE, {"strict_max_ratio": [1.25, 1.75]})
    with pytest.raises(ValueError, match="unknown knobs"):
        variants(BASE, {"strict_min_gap": [0.05, 0.11]})


def test_a_rollout_is_rejudged_from_its_stable_steps_and_band_scores():
    rollouts = [rollout(), rollout(offset=0.9), rollout(stable=15), rollout(std=2.5)]

    base = rejudged(rollouts, CHECK, 20, 2.0)
    narrow = rejudged(rollouts, replace(CHECK, max_offset=0.75), 20, 2.0)

    assert [r["usable"] for r in base] == [1.0, 1.0, 0.0, 0.0]
    assert [r["in_band"] for r in base] == [1.0, 1.0, 1.0, 0.0]
    assert [r["usable"] for r in narrow] == [1.0, 0.0, 0.0, 0.0]


def test_under_another_stability_limit_a_rollout_is_stable_by_its_peak_ratio():
    rollouts = [
        rollout(peaks=(1.2, 1.8)),  # stable at 2, 1.8 above the truth's peak
        rollout(stable=10, peaks=(2.5, 1.0)),  # failed at step 10 under 2
        rollout(stable=5, peaks=(float("nan"), 1.0)),  # blew up
    ]

    def judged(max_ratio):
        out = rejudged(rollouts, replace(CHECK, max_ratio=max_ratio), 20, scored_ratio=2.0)
        return [(r["stable"], r["stable_steps"], r["stable_steps_high"]) for r in out]

    # Under its own limit the logged steps are exact.
    assert judged(2.0) == [(1.0, 20, 20), (0.0, 10, 10), (0.0, 5, 5)]
    # Tighter: the first fails somewhere before its last block (step 15),
    # the second no later than it did.
    assert judged(1.5) == [(0.0, 0, 15), (0.0, 0, 10), (0.0, 0, 5)]
    # Looser: the second is stable throughout, a NaN never is.
    assert judged(3.0) == [(1.0, 20, 20), (1.0, 20, 20), (0.0, 5, 15)]
    assert [r["usable"] for r in rejudged(rollouts, replace(CHECK, max_ratio=3.0), 20, 2.0)] == [
        1.0,
        1.0,
        0.0,
    ]


def test_a_finalist_reaching_the_threshold_has_its_median_stable_steps_known():
    """At 1.5, one hot rollout of four leaves the median at all 20 steps;
    two of four leave it between their bounds."""
    one_hot = closed("one", [rollout()] * 3 + [rollout(peaks=(1.8, 1.0))])
    two_hot = closed("two", [rollout()] * 2 + [rollout(peaks=(1.8, 1.0))] * 2)
    tight = replace(BASE, max_ratio=1.5)

    one = judge(one_hot.checkpoints[0], tight, CHECK, MAX_SCORES, n_forecasts=4)
    two = judge(two_hot.checkpoints[0], tight, CHECK, MAX_SCORES, n_forecasts=4)

    assert one.usable_fraction == 0.75 and one.stable_steps == 20 and one.stable_steps_known
    assert two.usable_fraction == 0.5 and two.stable_steps == 10 and not two.stable_steps_known
    # Ranked on the bound, below a stable one.
    assert two.score == pytest.approx(selection_score(0.305, 10, 20, 1.4, 0.5, 0.8, n_forecasts=4))
    assert judge(one_hot.checkpoints[0], BASE, CHECK, MAX_SCORES, 4).usable_fraction == 1.0


def test_the_rule_settings_must_make_sense():
    with pytest.raises(ValueError, match="usable_threshold"):
        replace(BASE, usable_threshold=0.5)
    with pytest.raises(ValueError, match="max_ratio"):
        replace(BASE, max_ratio=0.0)
    with pytest.raises(ValueError, match="crps_margin"):
        replace(BASE, crps_margin=-0.001)
    # The strict limit is at most the stability limit (equal under its
    # tighter neighbour).
    with pytest.raises(ValueError, match="strict_max_ratio"):
        replace(BASE, max_ratio=1.25)
    assert replace(BASE, max_ratio=1.5).strict_max_ratio == 1.5
    for gap in (0.0, 1.5):
        with pytest.raises(ValueError, match="strict_min_gap"):
            replace(BASE, strict_min_gap=gap)


def test_a_rollouts_peak_ratio_is_the_larger_of_its_two_or_the_logged_one():
    assert peak_ratio(rollout(peaks=(1.5, 3.0))) == 3.0
    assert math.isnan(peak_ratio(rollout(peaks=(float("nan"), 3.0))))
    assert peak_ratio({"peak_ratio": 2.0}) == 2.0


def test_a_finalist_is_judged_on_its_pooled_rollouts():
    pooled = [rollout()] * 3 + [rollout(offset=1.1)]

    judgement = judge(checkpoint("dmd", pooled), BASE, CHECK, MAX_SCORES, n_forecasts=4)

    assert judgement.usable_fraction == 0.75
    assert judgement.crps == pytest.approx(0.305)
    # 0.75 is under 0.8: ranked by its fraction, and failing the gate's
    # absolute check.
    assert judgement.score == pytest.approx(
        selection_score(0.305, 20, 20, 1.0, 0.75, 0.8, n_forecasts=4)
    )
    assert [f.split()[0] for f in judgement.failures] == [FRACTION] == ["usable_rollout_fraction"]


def test_a_finalist_reaching_the_threshold_needs_no_rollout_of_a_given_start():
    # No guard on its first rollouts (early stopping's on an epoch's own):
    # its pooled rollouts are all its network's own.
    first_failed = checkpoint("flow", [rollout(stable=5)] * 2 + [rollout()] * 8)

    judgement = judge(first_failed, BASE, CHECK, MAX_SCORES, n_forecasts=10)

    assert judgement.usable_fraction == 0.8 and judgement.passes
    assert judgement.score == pytest.approx(
        selection_score(0.305, 20, 20, 1.0, 0.8, 0.8, n_forecasts=10)
    )


def test_finalists_with_more_or_fewer_pooled_rollouts_are_weighted_alike():
    """A deterministic finalist pools one rollout per start, a generative
    one two: both fractions' tiers are weighted for the larger count, and
    the more skilful one short of the threshold ranks below the other."""
    deterministic = closed("dmd", [rollout()] * 3 + [rollout(offset=1.1)], rising(0.055))
    generative = closed("flow", [rollout()] * 7 + [rollout(offset=1.1)])

    decision = decide([deterministic, generative], BASE, SEEDS, CHECK, MAX_SCORES)

    assert decision.order == ["flow", "dmd"] and decision.winner == "flow"
    assert judged(decision, "dmd").score == pytest.approx(
        selection_score(0.255, 20, 20, 1.0, 0.75, 0.8, n_forecasts=8)
    )


def test_the_gate_reads_the_pooled_rollouts_relative_medians():
    worse = [rollout(energy_error=0.4)] * 2 + [rollout()]

    judgement = judge(checkpoint("worse", worse), BASE, CHECK, MAX_SCORES, n_forecasts=3)

    assert judgement.usable_fraction == 1.0
    assert judgement.failures == ["rollout_energy_rel_error 0.4 over its limit 0.3"]


def test_the_winner_is_the_best_ranked_finalist_that_passes_the_gate():
    skilled_but_drifting = closed("drifting", [rollout(offset=1.1)] * 4, rising(0.055))
    steady = closed("steady", [rollout()] * 4)
    weaker = closed("weaker", [rollout()] * 4, rising(0.205))

    decision = decide([weaker, skilled_but_drifting, steady], BASE, SEEDS, CHECK, MAX_SCORES)

    assert decision.order == ["steady", "weaker", "drifting"]
    assert decision.winner == "steady" and decision.served == "steady"
    assert decision.judgements["weaker"].crps == pytest.approx(0.405)


def test_without_a_passing_finalist_there_is_no_winner_and_ties_keep_the_listed_order():
    a = closed("a", [rollout(offset=1.1)] * 4)
    b = closed("b", [rollout(offset=1.1)] * 4)

    decision = decide([b, a], BASE, SEEDS, CHECK, MAX_SCORES)

    assert decision.order == ["b", "a"] and decision.winner is None and decision.served is None


def test_finalists_need_distinct_names_and_rollouts_of_one_length():
    a = closed("a", [rollout()])
    with pytest.raises(ValueError, match="distinct names"):
        decide([a, a], BASE, SEEDS, CHECK, MAX_SCORES)
    with pytest.raises(ValueError, match="distinct names"):
        decide([], BASE, SEEDS, CHECK, MAX_SCORES)
    longer = Finalist("b", [Checkpoint("b", rising(), [rollout()], 30, REFERENCE)])
    with pytest.raises(ValueError, match="length"):
        decide([a, longer], BASE, SEEDS, CHECK, MAX_SCORES)
    with pytest.raises(ValueError, match="needs a checkpoint"):
        decide([a, Finalist("b", [])], BASE, SEEDS, CHECK, MAX_SCORES)
    with pytest.raises(ValueError, match="checkpoints need distinct names"):
        decide([a, Finalist("b", [checkpoint("a", [rollout()])])], BASE, SEEDS, CHECK, MAX_SCORES)


def test_finalists_judged_against_different_stability_references_dont_compare():
    """Blocks counted from the first scored frame, as until 2026-12-08, put
    the validation truth's enstrophy reference 5% higher."""
    a = closed("a", [rollout()])
    old = closed("b", [rollout()], reference={"energy": 0.9496, "enstrophy": 31.03})

    with pytest.raises(ValueError, match="stability references"):
        decide([a, old], BASE, SEEDS, CHECK, MAX_SCORES)


def test_the_same_reference_reduced_on_another_device_is_the_same():
    """Within `REFERENCE_RTOL`: float32 reductions differ in their last digits."""
    other_device = {q: value * (1 + 1e-8) for q, value in REFERENCE.items()}

    assert same_reference([REFERENCE, other_device, REFERENCE])
    assert not same_reference([REFERENCE, {**REFERENCE, "enstrophy": 29.52 * 1.001}])
    assert not same_reference([REFERENCE, {"energy": 0.9439}])


def test_a_flip_names_the_setting_that_changes_the_winner():
    """`drifting` is the more skilful, 1.1 units off in 3 rollouts of 4:
    only a band of 1.25 lets it pass, and win."""
    drifting = closed("drifting", [rollout(offset=1.1)] * 3 + [rollout()], rising(0.055))
    steady = closed("steady", [rollout()] * 4)

    report = sensitivity([steady, drifting], BASE, NEIGHBOURS, SEEDS, CHECK, MAX_SCORES)

    assert report.base.winner == "steady"
    assert report.flips() == ["max_offset 1.25"] and report.served_changes() == []
    assert report.verdict_changes() == {"max_offset 1.25": ["drifting"]}
    assert dict(report.decisions)["max_offset 1.25"].winner == "drifting"


def test_a_tighter_stability_limit_can_drop_a_hotter_finalist():
    """`hot` is the more skilful, its rollouts stable at 2 but running 1.8
    times the truth's peak: at 1.5 it fails the gate and `steady` wins."""
    hot = closed("hot", [rollout(peaks=(1.8, 1.2))] * 4, rising(0.055))
    steady = closed("steady", [rollout()] * 4)

    report = sensitivity([steady, hot], BASE, NEIGHBOURS, SEEDS, CHECK, MAX_SCORES)

    assert report.base.winner == "hot"
    assert report.flips() == ["max_ratio 1.5"]
    assert report.verdict_changes() == {"max_ratio 1.5": ["hot"]}
    assert judged(dict(report.decisions)["max_ratio 1.5"], "hot").usable_fraction == 0.0


def test_a_decision_on_a_clear_margin_holds_under_every_neighbour():
    steady = closed("steady", [rollout()] * 4)
    weaker = closed("weaker", [rollout()] * 4, rising(0.205))

    report = sensitivity([weaker, steady], BASE, NEIGHBOURS, SEEDS, CHECK, MAX_SCORES)

    assert [d.winner for _, d in report.decisions] == ["steady"] * 9
    assert report.flips() == [] and report.verdict_changes() == {}


def test_the_mean_crps_counts_every_lead_and_no_variant_moves_it():
    """`early` is the sharper at the first leads and loses the truth fast
    (the longer horizon at 0.32: 11 leads against none), `late` stays close
    to it throughout (the lower mean CRPS): `late` wins, under every
    variant alike."""
    early = closed("early", [rollout()] * 4, rising(0.05, 0.025))
    late = closed("late", [rollout()] * 4, rising(0.33, 0.0))

    report = sensitivity([early, late], BASE, NEIGHBOURS, SEEDS, CHECK, {})

    assert [d.winner for _, d in report.decisions] == ["late"] * 9
    for _, decision in report.decisions:
        assert judged(decision, "early").crps == pytest.approx(0.55)
        assert judged(decision, "late").crps == pytest.approx(0.33)


GOOD = ([rollout()] * 4, rising(0.105))
DRIFTING = ([rollout(offset=1.1)] * 4, rising(0.055))


@pytest.mark.parametrize(
    ("passes", "verdict"),
    [
        ([True] * 5, PROMOTABLE),
        ([True, True, False, True, True], PENDING),
        ([True, False, True, False, True], NOT_PROMOTABLE),
        # At the line, then 8 of 10, or 7.
        ([True] * 4 + [False] + [True] * 4 + [False], PROMOTABLE),
        ([True] * 4 + [False] + [True] * 3 + [False] * 2, NOT_PROMOTABLE),
        # Extra seeds count only at the line (a variant can move the first
        # five off it).
        ([True] * 5 + [False] * 5, PROMOTABLE),
        ([True] * 3 + [False] * 2 + [True] * 5, NOT_PROMOTABLE),
        # A closed-form fit.
        ([True], PROMOTABLE),
        ([False], NOT_PROMOTABLE),
    ],
)
def test_the_seed_rule_promotes_all_first_seeds_or_enough_of_them_all(passes, verdict):
    assert SEEDS.verdict(passes) == verdict


def test_the_seed_rule_needs_a_recipe_of_one_fit_or_its_seeds():
    for n in (0, 2, 6, 11):
        with pytest.raises(ValueError, match="checkpoint"):
            SEEDS.verdict([True] * n)


def test_the_seed_rule_must_make_sense():
    with pytest.raises(ValueError, match="extend_at"):
        SeedRule(first=5, extend_at=5, extra=5, min_total=8)
    with pytest.raises(ValueError, match="extend_at"):
        SeedRule(first=5, extend_at=0, extra=5, min_total=8)
    with pytest.raises(ValueError, match="extra"):
        SeedRule(first=5, extend_at=4, extra=0, min_total=8)
    with pytest.raises(ValueError, match="min_total"):
        SeedRule(first=5, extend_at=4, extra=5, min_total=11)
    with pytest.raises(ValueError, match="min_total"):
        SeedRule(first=5, extend_at=4, extra=5, min_total=4)


def test_a_recipe_at_the_line_leaves_the_decision_pending_until_its_extra_seeds():
    """Four of five pass: no winner, not even the passing incumbent, until
    seeds 5-9 are in; with 8 of 10 passing the recipe wins on the median of
    those eight."""
    incumbent = closed("dmd", [rollout()] * 4, rising(0.355))
    first = [GOOD, GOOD, DRIFTING, GOOD, GOOD]

    pending = decide([incumbent, seeds("flow", *first)], BASE, SEEDS, CHECK, MAX_SCORES)
    extra = [GOOD, ([rollout()] * 4, rising(0.205))] * 2 + [DRIFTING]
    decided = decide([incumbent, seeds("flow", *first, *extra)], BASE, SEEDS, CHECK, MAX_SCORES)

    flow = pending.judgements["flow"]
    assert flow.verdict == PENDING and flow.passing == 4
    assert pending.pending == ["flow"] and pending.winner is None and pending.served is None
    assert pending.order == ["dmd", "flow"]
    recipe = decided.judgements["flow"]
    assert recipe.verdict == PROMOTABLE and recipe.passing == 8
    # Of the eight that pass, six at 0.305 and two at 0.405; the two that
    # drift (0.255) don't count.
    assert recipe.crps == pytest.approx(0.305)
    assert decided.pending == [] and decided.winner == "flow"


def test_promotable_recipes_rank_by_their_seeds_median_crps_not_their_best_seed():
    """`lucky` has the most skilful seed (0.205) but a median of 0.405;
    `steady`'s seeds sit at 0.305: `steady` wins."""
    lucky = seeds(
        "lucky",
        *[([rollout()] * 4, rising(first)) for first in (0.005, 0.205, 0.205, 0.255, 0.305)],
    )
    steady = seeds("steady", *[GOOD] * 5)

    decision = decide([lucky, steady], BASE, SEEDS, CHECK, MAX_SCORES)

    assert decision.judgements["lucky"].crps == pytest.approx(0.405)
    assert decision.judgements["steady"].crps == pytest.approx(0.305)
    assert decision.order == ["steady", "lucky"] and decision.winner == "steady"


def test_the_winner_serves_its_best_seed_that_passes_the_gate():
    """Seed 0 is the most skilful but drifts; with 9 of 10 passing the
    winner serves seed 7, the best of the rest."""
    recipe = seeds(
        "flow",
        ([rollout(offset=1.1)] * 4, rising(0.005)),
        *[([rollout()] * 4, rising(first)) for first in (0.205, 0.155, 0.255, 0.155)],
        *[([rollout()] * 4, rising(first)) for first in (0.305, 0.155, 0.105, 0.205, 0.255)],
    )

    decision = decide([recipe], BASE, SEEDS, CHECK, MAX_SCORES)

    assert decision.judgements["flow"].passing == 9
    assert decision.winner == "flow" and decision.served == "flow/7"


def test_recipes_short_of_promotable_rank_by_their_passing_share():
    """Neither recipe is promotable: the one with more passing seeds ranks
    first, whatever its skill."""
    good = ([rollout()] * 4, rising(0.205))
    bad = ([rollout(offset=1.1)] * 4, rising(0.005))
    two_pass = seeds("two", good, good, bad, bad, bad)
    one_pass = seeds("one", ([rollout()] * 4, rising(0.005)), bad, bad, bad, bad)

    decision = decide([one_pass, two_pass], BASE, SEEDS, CHECK, MAX_SCORES)

    assert decision.order == ["two", "one"] and decision.winner is None
    assert decision.pending == [] and decision.judgements["two"].served == "two/0"


def test_a_closed_form_finalist_competes_with_recipes_as_its_one_fit():
    incumbent = closed("dmd", [rollout()] * 4, rising(0.355))
    recipe = seeds("flow", *[GOOD] * 5)

    decision = decide([incumbent, recipe], BASE, SEEDS, CHECK, MAX_SCORES)

    assert decision.judgements["dmd"].passing == 1
    assert decision.order == ["flow", "dmd"] and decision.served == "flow/0"


def test_pending_recipes_rank_below_promotable_ones_by_their_median():
    incumbent = closed("dmd", [rollout()] * 4, rising(0.355))
    worse = seeds("worse", *[([rollout()] * 4, rising(0.205))] * 4, DRIFTING)
    better = seeds("better", *[GOOD] * 4, DRIFTING)

    decision = decide([worse, incumbent, better], BASE, SEEDS, CHECK, MAX_SCORES)

    assert decision.order == ["dmd", "better", "worse"]
    assert decision.pending == ["better", "worse"] and decision.winner is None


def test_a_variant_putting_a_recipe_at_the_line_flips_the_decision():
    """Seed 0 runs 1.8 times the truth's peak: at a stability limit of 1.5
    it fails, the recipe needs its extra seeds there, and there's no
    winner."""
    recipe = seeds("flow", ([rollout(peaks=(1.8, 1.0))] * 4, rising(0.005)), *[GOOD] * 4)
    incumbent = closed("dmd", [rollout()] * 4, rising(0.355))

    report = sensitivity([incumbent, recipe], BASE, NEIGHBOURS, SEEDS, CHECK, MAX_SCORES)

    assert report.base.winner == "flow"
    assert report.flips() == ["max_ratio 1.5"]
    assert dict(report.decisions)["max_ratio 1.5"].pending == ["flow"]
    # The evidence the flip calls for: the recipe's extra seeds.
    assert report.extra_seeds_needed(SEEDS) == ["flow"]


def test_a_variant_can_change_the_seed_served_without_flipping_the_winner():
    """Seed 0, the more skilful, runs 1.8 times the truth's peak: at a
    stability limit of 1.5 it fails, and the recipe, 9 of 10 with its extra
    seeds, serves seed 1."""
    hot = ([rollout(peaks=(1.8, 1.0))] * 4, rising(0.005))
    recipe = seeds("flow", hot, *[GOOD] * 9)
    incumbent = closed("dmd", [rollout()] * 4, rising(0.355))

    report = sensitivity([incumbent, recipe], BASE, NEIGHBOURS, SEEDS, CHECK, MAX_SCORES)

    assert report.base.served == "flow/0"
    assert report.flips() == [] and report.served_changes() == ["max_ratio 1.5"]
    assert report.verdict_changes() == {"max_ratio 1.5": ["flow/0"]}


def test_a_promotable_recipe_whose_skill_blew_up_ranks_last_among_them():
    blown = closed("blown", [rollout()] * 4, np.full((2, 41), np.nan))
    steady = closed("steady", [rollout()] * 4, rising(0.305))

    decision = decide([blown, steady], BASE, SEEDS, CHECK, MAX_SCORES)

    assert math.isnan(decision.judgements["blown"].crps)
    assert decision.order == ["steady", "blown"]


HOT = rollout(peaks=(1.8, 1.0))  # stable at 2, not under the strict 1.5


def test_the_strict_fraction_counts_rollouts_in_the_band_and_within_the_strict_limit():
    pooled = [rollout(), rollout(peaks=(1.2, 1.5)), HOT, rollout(offset=1.1)]

    judgement = judge(checkpoint("flow", pooled), BASE, CHECK, MAX_SCORES, n_forecasts=4)

    assert judgement.usable_fraction == 0.75
    assert judgement.strict_fraction == 0.5
    # A NaN peak (a blow-up) is never within it.
    blown = judge(
        checkpoint("blown", [rollout(stable=5, peaks=(float("nan"), 1.0))]),
        BASE,
        CHECK,
        MAX_SCORES,
        n_forecasts=1,
    )
    assert blown.strict_fraction == 0.0


def test_a_recipes_skill_is_the_median_of_its_seeds_that_pass():
    """Seed 0 is the most skilful and drifts: the median of the four that
    pass is 0.38, where all five's would be 0.355."""
    recipe = seeds(
        "flow",
        ([rollout(offset=1.1)] * 4, rising(-0.095)),
        *[([rollout()] * 4, rising(first)) for first in (0.105, 0.155, 0.205, 0.255)],
    )

    decision = decide([recipe], BASE, SEEDS, CHECK, MAX_SCORES)

    flow = decision.judgements["flow"]
    assert flow.passing == 4 and flow.pending
    assert flow.crps == pytest.approx(0.38)
    assert flow.strict_fraction == 1.0


def test_a_recipe_without_a_passing_seed_has_no_skill_to_rank_by():
    recipe = seeds("flow", *[DRIFTING] * 5)

    decision = decide([recipe], BASE, SEEDS, CHECK, MAX_SCORES)

    flow = decision.judgements["flow"]
    assert math.isnan(flow.crps) and math.isnan(flow.strict_fraction)
    assert flow.served is None and decision.tied == [] and decision.winner is None


def five(first, pooled=(rollout(),) * 4):
    """Five seeds, each `pooled` and its skill `first` + 0.2."""
    return [(list(pooled), rising(first))] * 5


def test_recipes_within_the_margin_tie_and_the_cooler_one_wins():
    """`hot` is 0.003 more skilful, one rollout in four of each of its seeds
    running 1.8 times the truth's peak: within the margin of 0.005 `cool`
    wins on its strict fraction; under the margin's lower neighbour, 0.0025,
    the CRPS decides, and the decision flips."""
    hot = seeds("hot", *five(0.100, (rollout(),) * 3 + (HOT,)))
    cool = seeds("cool", *five(0.103))

    report = sensitivity([hot, cool], BASE, NEIGHBOURS, SEEDS, CHECK, MAX_SCORES)

    assert report.base.tied == ["cool", "hot"] and report.base.order == ["cool", "hot"]
    assert report.base.judgements["hot"].strict_fraction == 0.75
    assert report.base.winner == "cool" and report.base.served == "cool/0"
    assert report.flips() == ["crps_margin 0.0025"]
    assert dict(report.decisions)["crps_margin 0.0025"].tied == ["hot"]
    # Both recipes in the flip get their extra seeds, listed in the base
    # rule's order.
    assert report.extra_seeds_needed(SEEDS) == ["cool", "hot"]


def test_a_flip_that_remains_with_every_recipes_extra_seeds_leaves_the_base_decision():
    """The same two recipes, each with seeds 0-9: the flip under the margin's
    lower neighbour remains, no further seeds are called for, and the base
    rule's winner stands."""
    hot = seeds("hot", *five(0.100, (rollout(),) * 3 + (HOT,)) * 2)
    cool = seeds("cool", *five(0.103) * 2)

    report = sensitivity([hot, cool], BASE, NEIGHBOURS, SEEDS, CHECK, MAX_SCORES)

    assert report.base.winner == "cool"
    assert report.flips() == ["crps_margin 0.0025"]
    assert report.extra_seeds_needed(SEEDS) == []


def test_a_decision_without_a_flip_calls_for_no_extra_seeds():
    better = seeds("better", *five(0.100))
    worse = seeds("worse", *five(0.110))

    report = sensitivity([better, worse], BASE, NEIGHBOURS, SEEDS, CHECK, MAX_SCORES)

    assert report.flips() == [] and report.extra_seeds_needed(SEEDS) == []


def test_a_strict_lead_within_the_rollouts_noise_doesnt_break_the_tie():
    """`hot` is 0.003 more skilful, one rollout of each seed's running 1.8
    times the truth's peak. Of 13 rollouts that leaves `cool` 1/13 = 0.077
    ahead, below the gap of 0.08: the CRPS decides. Of 12, 0.083 ahead, and
    of 25 with two hot, 0.08 ahead up to rounding: `cool` wins."""

    def winner(n, n_hot):
        pooled = (rollout(),) * (n - n_hot) + (HOT,) * n_hot
        hot = seeds("hot", *five(0.100, pooled))
        cool = seeds("cool", *five(0.103, (rollout(),) * n))
        return decide([hot, cool], BASE, SEEDS, CHECK, MAX_SCORES).winner

    assert winner(13, 1) == "hot"
    assert winner(12, 1) == "cool"
    assert winner(25, 2) == "cool"


def test_recipes_outside_the_margin_rank_by_their_skill_alone():
    hot = seeds("hot", *five(0.100, (rollout(),) * 3 + (HOT,)))
    cool = seeds("cool", *five(0.110))

    decision = decide([cool, hot], BASE, SEEDS, CHECK, MAX_SCORES)

    assert decision.tied == ["hot"] and decision.order == ["hot", "cool"]
    assert decision.winner == "hot"


def test_within_the_margin_the_share_of_passing_seeds_doesnt_break_the_tie():
    """`ten` passes 9 of 10 and is 0.002 more skilful than `five`, all of
    whose seeds pass: 5 of 5 against 9 of 10 is no difference beyond the
    noise, and the CRPS decides."""
    all_five = seeds("five", *five(0.107))
    ten = seeds("ten", DRIFTING, *[GOOD] * 9)

    decision = decide([all_five, ten], BASE, SEEDS, CHECK, MAX_SCORES)

    assert decision.judgements["ten"].passing_share == 0.9
    assert decision.tied == ["ten", "five"] and decision.winner == "ten"


def test_a_challenger_tied_with_the_incumbent_within_the_noise_doesnt_replace_it():
    """The challenger is 0.003 more skilful, and its strict fraction 1/13
    ahead, below the gap: the incumbent stays; not marked as the incumbent,
    the same model would lose on its skill, as it does under the margin's
    lower neighbour."""
    challenger = seeds("flow", *five(0.100, (rollout(),) * 13))
    incumbent = Finalist(
        "dmd", closed("dmd", [rollout()] * 12 + [HOT], rising(0.103)).checkpoints, True
    )

    report = sensitivity([challenger, incumbent], BASE, NEIGHBOURS, SEEDS, CHECK, MAX_SCORES)
    plain = decide([challenger, replace(incumbent, incumbent=False)], BASE, SEEDS, CHECK, {})

    assert report.base.tied == ["dmd", "flow"] and report.base.winner == "dmd"
    assert report.base.judgements["dmd"].incumbent
    assert report.flips() == ["crps_margin 0.0025"]
    assert plain.winner == "flow"
    # A closed-form fit has no seeds to add.
    assert report.extra_seeds_needed(SEEDS) == ["flow"]


def test_a_challenger_tied_with_the_incumbent_replaces_it_on_a_tie_break():
    challenger = seeds("flow", *five(0.103))
    incumbent = Finalist(
        "dmd", closed("dmd", [rollout()] * 3 + [HOT], rising(0.100)).checkpoints, True
    )

    decision = decide([incumbent, challenger], BASE, SEEDS, CHECK, MAX_SCORES)

    assert decision.tied == ["flow", "dmd"] and decision.winner == "flow"


def test_at_most_one_finalist_is_the_incumbent():
    a = Finalist("a", [checkpoint("a", [rollout()])], incumbent=True)
    b = Finalist("b", [checkpoint("b", [rollout()])], incumbent=True)

    with pytest.raises(ValueError, match="incumbent"):
        decide([a, b], BASE, SEEDS, CHECK, MAX_SCORES)


def test_the_winner_serves_its_coolest_passing_seed_within_the_margin():
    """Seed 0 is the most skilful (0.300), one rollout in five running hot;
    seed 1 is 0.003 behind with none: within the margin of 0.005, seed 1 is
    served; seed 2, 0.010 behind with none, is outside it. Under the
    margin's lower neighbour seed 0 is served, the winner the same."""
    plain = [rollout()] * 5
    recipe = seeds(
        "flow",
        ([rollout()] * 4 + [HOT], rising(0.100)),
        (plain, rising(0.103)),
        (plain, rising(0.110)),
        (plain, rising(0.120)),
        (plain, rising(0.120)),
    )

    report = sensitivity([recipe], BASE, NEIGHBOURS, SEEDS, CHECK, MAX_SCORES)

    assert report.base.served == "flow/1"
    assert report.flips() == [] and report.served_changes() == ["crps_margin 0.0025"]
    assert dict(report.decisions)["crps_margin 0.0025"].served == "flow/0"


def test_a_seeds_strict_lead_within_the_rollouts_noise_doesnt_choose_the_one_served():
    """Seed 0 is the most skilful, one rollout in 13 running hot; seed 1 is
    0.003 behind with none, 1/13 ahead, below the gap: seed 0 is served."""
    plain = [rollout()] * 13
    recipe = seeds(
        "flow",
        ([rollout()] * 12 + [HOT], rising(0.100)),
        (plain, rising(0.103)),
        *[(plain, rising(0.120))] * 3,
    )

    decision = decide([recipe], BASE, SEEDS, CHECK, MAX_SCORES)

    assert decision.served == "flow/0"


def test_passing_seeds_tied_in_every_respect_serve_the_one_listed_first():
    recipe = seeds("flow", DRIFTING, *[GOOD] * 4, *[GOOD] * 5)

    decision = decide([recipe], BASE, SEEDS, CHECK, MAX_SCORES)

    assert decision.served == "flow/1"


# The challenger condition: limits on the pooled rollouts' later-window
# energy and enstrophy errors against the real flow's level.
CHALLENGER = {"rollout_energy_later_clim_error": 0.12, "rollout_enstrophy_later_clim_error": 0.23}


def later(energy=0.09, enstrophy=0.2, **kwargs):
    """A pooled rollout (`rollout(**kwargs)`) with its later windows'
    energy and enstrophy errors against the real flow's level."""
    return {
        **rollout(**kwargs),
        "energy_later_clim_error": energy,
        "enstrophy_later_clim_error": enstrophy,
    }


def test_a_challenger_must_keep_the_real_level_in_its_later_windows_the_incumbent_neednt():
    """The challenger is more skilful and passes the gate, but its rollouts
    run 20% hot in their later windows: all five seeds fail the condition,
    under every variant. The incumbent, decaying to 0.3 and 0.78 of the
    level off, is exempt; the same model as a challenger would fail too."""
    hot = seeds("flow", *five(0.100, (later(energy=0.2),) * 4))
    decaying = [later(energy=0.3, enstrophy=0.78)] * 4
    incumbent = Finalist("dmd", closed("dmd", decaying, rising(0.355)).checkpoints, True)

    report = sensitivity([hot, incumbent], BASE, NEIGHBOURS, SEEDS, CHECK, MAX_SCORES, CHALLENGER)
    without = decide([hot, incumbent], BASE, SEEDS, CHECK, MAX_SCORES)
    as_challenger = decide(
        [replace(incumbent, incumbent=False)], BASE, SEEDS, CHECK, MAX_SCORES, CHALLENGER
    )

    assert all(d.winner == "dmd" for _, d in report.decisions)
    flow = report.base.judgements["flow"]
    assert flow.passing == 0 and flow.verdict == NOT_PROMOTABLE
    assert flow.checkpoints["flow/0"].failures == [
        "challenger condition: rollout_energy_later_clim_error 0.2 over its limit 0.12"
    ]
    assert judged(report.base, "dmd").passes
    assert without.winner == "flow"
    assert judged(as_challenger, "dmd").failures == [
        "challenger condition: rollout_energy_later_clim_error 0.3 over its limit 0.12",
        "challenger condition: rollout_enstrophy_later_clim_error 0.78 over its limit 0.23",
    ]


def test_the_challenger_condition_reads_the_median_rollout_not_the_worst():
    """One rollout in five far off the level in a later window (a NaN
    counting as the worst): the median is still within the limits; three
    in five aren't."""
    tail = [later(energy=0.69), later(energy=math.nan)] + [later()] * 3
    hot = [later(energy=0.69)] * 3 + [later()] * 2

    one = judge(checkpoint("tail", tail), BASE, CHECK, MAX_SCORES, 5, CHALLENGER)
    other = judge(checkpoint("hot", hot), BASE, CHECK, MAX_SCORES, 5, CHALLENGER)

    assert one.passes
    assert other.failures == [
        "challenger condition: rollout_energy_later_clim_error 0.69 over its limit 0.12"
    ]


def test_a_challenger_whose_bulk_flow_drifts_after_its_first_window_fails():
    """Every rollout is usable, its first window in the band, and keeps the
    real energy level later, but its bulk flow ends 6 units off: only the
    challenger condition's limit on the largest window offset sees it. One
    whose bulk flow ends as far off as the records' decline, continued,
    would take it passes, and so does the exempt incumbent."""
    limits = {
        **CHALLENGER,
        "rollout_u_x_largest_clim_offset": 5.0,
        "rollout_u_y_largest_clim_offset": 5.0,
    }

    def drifting(largest):
        return {**later(), "u_x_largest_clim_offset": largest, "u_y_largest_clim_offset": 0.5}

    far = judge(checkpoint("far", [drifting(6.0)] * 5), BASE, CHECK, MAX_SCORES, 5, limits)
    declining = judge(
        checkpoint("declining", [drifting(4.5)] * 5), BASE, CHECK, MAX_SCORES, 5, limits
    )
    exempt = judge(checkpoint("far", [drifting(6.0)] * 5), BASE, CHECK, MAX_SCORES, 5)

    assert far.usable_fraction == 1.0
    assert far.failures == [
        "challenger condition: rollout_u_x_largest_clim_offset 6 over its limit 5"
    ]
    assert declining.passes and exempt.passes


def test_a_seed_failing_the_challenger_condition_counts_against_its_recipe_and_isnt_served():
    """Seed 0 is the most skilful and runs hot later: 4 of 5 pass, so the
    recipe waits for seeds 5-9; with them it wins, served by another seed."""
    incumbent = Finalist("dmd", closed("dmd", [later()] * 4, rising(0.355)).checkpoints, True)
    first = [([later(energy=0.2)] * 4, rising(0.090))] + five(0.105, (later(),) * 4)[:4]

    pending = decide([incumbent, seeds("flow", *first)], BASE, SEEDS, CHECK, MAX_SCORES, CHALLENGER)
    decided = decide(
        [incumbent, seeds("flow", *first, *five(0.105, (later(),) * 4))],
        BASE,
        SEEDS,
        CHECK,
        MAX_SCORES,
        CHALLENGER,
    )

    assert pending.judgements["flow"].verdict == PENDING and pending.winner is None
    assert decided.winner == "flow" and decided.served == "flow/1"
    assert decided.judgements["flow"].crps == pytest.approx(0.305)


def test_a_challenger_scored_before_its_later_windows_were_logged_is_refused():
    """A run scored before 2026-12-09 logs no later-window errors: as a
    challenger it needs re-scoring; as the incumbent it is judged as
    before."""
    old = closed("old", [rollout()] * 4)

    with pytest.raises(ValueError, match="old: 4 of its 4 pooled rollouts don't log "):
        decide([old], BASE, SEEDS, CHECK, MAX_SCORES, CHALLENGER)
    decision = decide([replace(old, incumbent=True)], BASE, SEEDS, CHECK, MAX_SCORES, CHALLENGER)
    assert decision.winner == "old"


def test_a_score_is_limited_by_the_gate_or_the_challenger_condition_not_both():
    with pytest.raises(ValueError, match="one score, one limit"):
        decide(
            [closed("a", [later()] * 4)],
            BASE,
            SEEDS,
            CHECK,
            MAX_SCORES,
            {**CHALLENGER, "rollout_energy_rel_error": 0.2},
        )
    with pytest.raises(ValueError, match="one score, one limit"):
        decide(
            [closed("a", [later()] * 4)],
            BASE,
            SEEDS,
            CHECK,
            MAX_SCORES,
            CHALLENGER,
            {FRACTION: 0.9},
        )


# The challenger condition's lower limit: the multi-start skill score
# against the context climatology, as the scoring logged it.
CONTEXT = {"multistart_context_crpss_mean": 0.02}


def skilful(name, crpss, curves=None, pooled=None):
    """A checkpoint whose scoring logged a skill score of `crpss` against
    the context climatology, its pooled rollouts within the later-window
    limits by default."""
    pooled = [later()] * 4 if pooled is None else pooled
    return checkpoint(name, pooled, curves, scores={"multistart_context_crpss_mean": crpss})


def test_a_challenger_must_add_skill_to_its_context_the_incumbent_neednt():
    """The challenger beats the incumbent's CRPS and passes the gate and the
    later-window limits, but scores no better against the context
    climatology than a forecast replaying its context does by chance: it
    fails under every variant, and the incumbent, exempt at -0.104, stays.
    The same incumbent as a challenger fails; a challenger at the limit
    passes."""
    replay = Finalist("replay", [skilful("replay", 0.01)])
    incumbent = Finalist("dmd", [skilful("dmd", -0.104, rising(0.355))], incumbent=True)
    at_limit = Finalist("flow", [skilful("flow", 0.02)])

    report = sensitivity(
        [replay, incumbent], BASE, NEIGHBOURS, SEEDS, CHECK, MAX_SCORES, CHALLENGER, CONTEXT
    )
    without = decide([replay, incumbent], BASE, SEEDS, CHECK, MAX_SCORES, CHALLENGER)
    as_challenger = decide(
        [replace(incumbent, incumbent=False)], BASE, SEEDS, CHECK, MAX_SCORES, CHALLENGER, CONTEXT
    )
    passing = decide([at_limit, incumbent], BASE, SEEDS, CHECK, MAX_SCORES, CHALLENGER, CONTEXT)

    assert all(d.winner == "dmd" for _, d in report.decisions)
    assert judged(report.base, "replay").failures == [
        "challenger condition: multistart_context_crpss_mean 0.01 under its limit 0.02"
    ]
    assert judged(report.base, "dmd").passes
    assert without.winner == "replay"
    assert judged(as_challenger, "dmd").failures == [
        "challenger condition: multistart_context_crpss_mean -0.104 under its limit 0.02"
    ]
    assert passing.winner == "flow"


def test_a_challenger_failing_both_limits_of_the_condition_is_told_both():
    """A blown-up forecast's skill score is NaN, which fails its limit; the
    lower limit's failure comes first."""
    blown = skilful("blown", math.nan, pooled=[later(energy=0.2)] * 4)

    judgement = judge(blown, BASE, CHECK, MAX_SCORES, 4, CHALLENGER, CONTEXT)

    assert judgement.failures == [
        "challenger condition: multistart_context_crpss_mean nan under its limit 0.02",
        "challenger condition: rollout_energy_later_clim_error 0.2 over its limit 0.12",
    ]


def test_a_seed_adding_nothing_to_its_context_counts_against_its_recipe():
    """Seed 0 is the most skilful by its CRPS, but its scoring logged no
    skill over the context: 4 of 5 pass, so the recipe waits for its extra
    seeds."""
    incumbent = Finalist("dmd", [skilful("dmd", -0.104, rising(0.355))], incumbent=True)
    recipe = Finalist(
        "flow",
        [skilful("flow/0", 0.0, rising(0.090))]
        + [skilful(f"flow/{k}", 0.2, rising(0.105)) for k in range(1, 5)],
    )

    decision = decide([incumbent, recipe], BASE, SEEDS, CHECK, MAX_SCORES, CHALLENGER, CONTEXT)

    assert decision.judgements["flow"].verdict == PENDING and decision.winner is None
    assert not decision.judgements["flow"].checkpoints["flow/0"].passes


def test_a_challenger_scored_before_its_context_skill_was_logged_is_refused():
    """A run scored before 2026-12-03 logs no skill score against the
    context climatology: as a challenger it needs re-scoring; as the
    incumbent it is judged as before."""
    old = closed("old", [later()] * 4)

    with pytest.raises(
        ValueError, match="old: its scoring logged no multistart_context_crpss_mean"
    ):
        decide([old], BASE, SEEDS, CHECK, MAX_SCORES, CHALLENGER, CONTEXT)
    decision = decide(
        [replace(old, incumbent=True)], BASE, SEEDS, CHECK, MAX_SCORES, CHALLENGER, CONTEXT
    )
    assert decision.winner == "old"


# The gate's limits once a challenger is canonical (`frozen_limits`).
MARGINS = {"rollout_energy_rel_error": 0.03, "rollout_enstrophy_rel_error": 0.03, CRPS: 0.005}
GATE_MAX = {"rollout_energy_rel_error": 0.26, "rollout_enstrophy_rel_error": 0.72}
GATE_MIN = {FRACTION: 0.8}


def scored(name, energy=0.04, enstrophy=0.12, crps=0.3, crpss=0.2, usable=True):
    """A checkpoint whose pooled rollouts all have these first-window
    errors, its curves and its scoring's logged mean CRPS agreeing; an
    unusable one's rollouts all blow up."""
    one = {**later(stable=20 if usable else 5, energy_error=energy)}
    one["enstrophy_rel_error"] = enstrophy
    logged = {CRPS: crps, "multistart_context_crpss_mean": crpss}
    return checkpoint(name, [one] * 4, rising(crps - 0.2), scores=logged)


def recipe_of(enstrophies, crpss, incumbent=False, name="flow"):
    """A recipe whose seeds differ in their enstrophy errors and CRPS."""
    return Finalist(
        name,
        [
            scored(f"{name}/{k}", enstrophy=e, crps=c)
            for k, (e, c) in enumerate(zip(enstrophies, crpss, strict=True))
        ],
        incumbent,
    )


def frozen(finalist, max_scores=GATE_MAX, min_scores=GATE_MIN, challenger=CHALLENGER, seed_sds=3):
    """The limits frozen from `finalist`, judged against `max_scores`, as a
    challenger if there is a `challenger` condition."""
    context = CONTEXT if challenger else {}
    extra = {key: limit for key, limit in min_scores.items() if key != FRACTION}
    decision = decide([finalist], BASE, SEEDS, CHECK, max_scores, challenger, context, extra)
    recipe = decision.judgements[finalist.name]
    return frozen_limits(
        finalist, recipe, MARGINS, seed_sds, max_scores, min_scores, challenger, context
    )


def test_a_relative_limit_is_the_seeds_median_plus_the_margin_or_three_of_their_sds():
    """The enstrophy errors spread by sd 0.02 sqrt(2.5), three of which
    exceed the margin of 0.03; the energy errors don't spread, and three sd
    of the CRPS, 0.001 sqrt(2.5), lie within its margin of 0.005."""
    steps = np.arange(-2, 3)

    upper, _ = frozen(recipe_of(0.12 + 0.02 * steps, 0.3 + 0.001 * steps))

    assert upper["rollout_energy_rel_error"] == pytest.approx(0.07)
    assert upper["rollout_enstrophy_rel_error"] == pytest.approx(0.2149)  # 0.21487 rounded up
    assert upper[CRPS] == pytest.approx(0.305)


def test_the_absolute_limits_move_into_the_gate_as_they_are():
    """The usable fraction and the challenger condition, whatever the
    winner scored; at the next switch they are the gate's own and stay."""
    recipe = recipe_of([0.12] * 5, [0.3] * 5)

    upper, lower = frozen(recipe)
    again = frozen(recipe, upper, lower, challenger={})

    assert {key: upper[key] for key in CHALLENGER} == CHALLENGER
    assert set(upper) == {*MARGINS, *CHALLENGER}
    assert lower == {FRACTION: 0.8, "multistart_context_crpss_mean": 0.02}
    assert again == (upper, lower)


def test_a_seed_that_fails_doesnt_enter_the_frozen_limits():
    """Seeds 0 and 1 blow up, their scores far off: the limits are those of
    the eight that pass."""
    blown = [scored(f"flow/{k}", 9.0, 12.0, crps=0.2, usable=False) for k in (0, 1)]
    passing = [scored(f"flow/{k}") for k in range(2, 10)]
    # 4 of seeds 0-4 pass, then 8 of 10.
    recipe = Finalist("flow", [blown[0], *passing[:4], blown[1], *passing[4:]])

    upper, _ = frozen(recipe)

    assert {key: upper[key] for key in MARGINS} == pytest.approx(
        {"rollout_energy_rel_error": 0.07, "rollout_enstrophy_rel_error": 0.15, CRPS: 0.305}
    )


def test_every_seed_passes_the_limits_frozen_from_them():
    """As the incumbent of the next decision the recipe stays promotable,
    even with one seed as far off as one of five can be (2.31 sd above
    their median); limits at two sd fail that seed, which leaves the
    incumbent pending and the decision open."""
    errors = [0.1, 0.1, 0.1, 0.15, 0.3]
    recipe = recipe_of(errors, [0.3] * 5)
    incumbent = replace(recipe, incumbent=True)

    def next_decision(seed_sds):
        upper, lower = frozen(recipe, seed_sds=seed_sds)
        extra = {key: limit for key, limit in lower.items() if key != FRACTION}
        return decide([incumbent], BASE, SEEDS, CHECK, upper, min_scores=extra)

    assert next_decision(3).winner == "flow"
    assert next_decision(2).pending == ["flow"]


def test_a_closed_form_models_limits_are_its_scores_plus_the_margins_without_a_skill_limit():
    """Hankel DMD's pooled medians and the limits frozen from them."""
    dmd = Finalist("dmd", [scored("dmd", 0.227579, 0.685397, crps=0.4665)], incumbent=True)

    upper, lower = frozen(dmd, challenger={})

    assert upper == {"rollout_energy_rel_error": 0.2576, "rollout_enstrophy_rel_error": 0.7154}
    assert lower == GATE_MIN


def test_no_gate_is_frozen_from_a_recipe_that_isnt_promotable():
    recipe = Finalist(
        "flow", [scored("flow/0", usable=False)] + [scored(f"flow/{k}") for k in range(1, 5)]
    )

    with pytest.raises(ValueError, match=r"flow isn't promotable \(needs its extra seeds\)"):
        frozen(recipe)


def test_each_frozen_limit_is_shown_beside_the_one_it_replaces():
    """At the first switch: the relative limits tighten, the CRPS gets its
    first, and the challenger condition's move into the gate unchanged."""
    steps = np.arange(-2, 3)
    upper, lower = frozen(recipe_of(0.12 + 0.02 * steps, 0.3 + 0.001 * steps))

    changes = limit_changes(upper, lower, GATE_MAX, GATE_MIN, CHALLENGER, CONTEXT)

    energy, enstrophy = "rollout_energy_rel_error", "rollout_enstrophy_rel_error"
    later_energy, later_enstrophy = CHALLENGER
    assert changes == [
        LimitChange(energy, True, 0.26, "gate", pytest.approx(0.07)),
        LimitChange(enstrophy, True, 0.72, "gate", pytest.approx(0.2149)),
        LimitChange(CRPS, True, None, None, pytest.approx(0.305)),
        LimitChange(later_energy, True, 0.12, "challenger", 0.12),
        LimitChange(later_enstrophy, True, 0.23, "challenger", 0.23),
        LimitChange(FRACTION, False, 0.8, "gate", 0.8),
        LimitChange("multistart_context_crpss_mean", False, 0.02, "challenger", 0.02),
    ]
    assert not any(change.looser for change in changes)


def test_a_limit_from_seeds_that_spread_more_comes_out_looser():
    """At a switch between two iterative models: the challenger's seeds all
    pass the enstrophy limit frozen from the incumbent's, but spread more,
    so the limit frozen from them is looser (not capped at the present
    one); its other limits are the same."""
    upper, lower = frozen(recipe_of([0.10] * 5, [0.3] * 5))
    wide = recipe_of([0.08, 0.09, 0.10, 0.11, 0.12], [0.3] * 5, name="wide")

    new_upper, new_lower = frozen(wide, upper, lower, challenger={})
    changes = limit_changes(new_upper, new_lower, upper, lower)

    assert upper["rollout_enstrophy_rel_error"] == pytest.approx(0.13)
    assert new_upper["rollout_enstrophy_rel_error"] == pytest.approx(0.1475)  # 0.14743
    assert [change.key for change in changes if change.looser] == ["rollout_enstrophy_rel_error"]
    assert {change.source for change in changes} == {"gate"}


def test_a_lower_limit_lowered_or_a_limit_lost_is_looser_a_first_one_isnt():
    changes = limit_changes(
        {"same": 1.0, "first": 3.0}, {"lowered": 0.5}, {"same": 1.0, "lost": 2.0}, {"lowered": 0.6}
    )

    assert [(c.key, c.present, c.frozen, c.looser) for c in changes] == [
        ("same", 1.0, 1.0, False),
        ("first", None, 3.0, False),
        ("lowered", 0.6, 0.5, True),
        ("lost", 2.0, None, True),
    ]


def test_the_gates_limits_on_logged_scores_hold_the_incumbent_too():
    """An iterative canonical model's gate also limits its mean CRPS and the
    skill over the context, from what the scoring logged: the incumbent
    isn't exempt, and a score it didn't log is refused."""
    incumbent = Finalist("flow", [scored("flow", crps=0.36, crpss=0.01)], incumbent=True)
    upper = {**GATE_MAX, CRPS: 0.35}

    decision = decide([incumbent], BASE, SEEDS, CHECK, upper, min_scores=CONTEXT)

    assert judged(decision, "flow").failures == [
        "multistart_context_crpss_mean 0.01 under its limit 0.02",
        "multistart_crps_mean 0.36 over its limit 0.35",
    ]
    with pytest.raises(ValueError, match="its scoring logged no multistart_crps_mean"):
        decide([closed("old", [rollout()] * 4)], BASE, SEEDS, CHECK, {CRPS: 0.35})


def test_the_usable_fractions_limit_is_the_settings_threshold_alone():
    with pytest.raises(ValueError, match="usable_rollout_fraction's limit is the setting's"):
        decide([closed("a", [rollout()] * 4)], BASE, SEEDS, CHECK, {}, min_scores={FRACTION: 0.9})


def test_a_checkpoint_failing_a_limit_scores_below_every_one_that_passes():
    """Both reach the usable threshold; the more skilful one runs hot in its
    later windows, so it scores below the other, but above one short of
    the threshold. Short of it, the limits don't move the score."""
    hot = judge(
        checkpoint("hot", [later(energy=0.2)] * 5, rising(0.05)), BASE, CHECK, {}, 5, CHALLENGER
    )
    cool = judge(checkpoint("cool", [later()] * 5), BASE, CHECK, {}, 5, CHALLENGER)
    short = judge(
        checkpoint("short", [later()] * 3 + [later(stable=10)] * 2, rising(0.05)),
        BASE,
        CHECK,
        {},
        5,
        CHALLENGER,
    )
    short_hot = judge(
        checkpoint("short", [later(energy=0.2)] * 3 + [later(stable=10)] * 2, rising(0.05)),
        BASE,
        CHECK,
        {},
        5,
        CHALLENGER,
    )

    assert hot.usable_fraction == cool.usable_fraction == 1.0 and hot.crps < cool.crps
    assert cool.score > hot.score > short.score
    assert short_hot.score == short.score
    assert short_hot.failures == [
        "usable_rollout_fraction 0.6 under its limit 0.8",
        "challenger condition: rollout_energy_later_clim_error 0.2 over its limit 0.12",
    ]
