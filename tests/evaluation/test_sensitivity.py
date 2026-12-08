"""The finalists' sensitivity check (src/mhd_surrogate/evaluation/sensitivity.py)."""

import math
from dataclasses import replace

import numpy as np
import pytest

from mhd_surrogate.data.climatology import Climatology
from mhd_surrogate.evaluation.metrics import selection_score
from mhd_surrogate.evaluation.sensitivity import (
    FRACTION,
    KNOBS,
    Finalist,
    RuleSettings,
    decide,
    judge,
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
    n_windows=4,
    source_datasets=["a"],
)
CHECK = UsableCheck(CLIMATOLOGY, steps=20, block_steps=5, max_ratio=2.0, slow_from=0)
BASE = RuleSettings(skill_threshold=0.32, usable_threshold=0.8, max_ratio=2.0, max_offset=1.0)
MAX_SCORES = {"rollout_energy_rel_error": 0.3}
NEIGHBOURS = {
    "skill_threshold": [0.30, 0.34],
    "usable_threshold": [0.7, 0.9],
    "max_ratio": [1.5, 3.0],
    "max_offset": [0.75, 1.25],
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
    `first`: at 0.32 the horizon is the leads up to it (22 by default)."""
    curve = first + step * np.arange(leads)
    return np.stack([curve - 0.01, curve + 0.01][:starts]) if starts == 2 else curve[None]


REFERENCE = {"energy": 0.9439, "enstrophy": 29.52}


def closed(name, pooled, curves=None, reference=REFERENCE):
    return Finalist(name, rising() if curves is None else curves, pooled, 20, reference)


def test_the_variants_move_one_knob_at_a_time_in_the_rules_order():
    labels = [label for label, _ in variants(BASE, NEIGHBOURS)]

    assert labels == [
        "base",
        "skill_threshold 0.3",
        "skill_threshold 0.34",
        "usable_threshold 0.7",
        "usable_threshold 0.9",
        "max_ratio 1.5",
        "max_ratio 3",
        "max_offset 0.75",
        "max_offset 1.25",
    ]
    assert dict(variants(BASE, NEIGHBOURS))["max_offset 1.25"] == RuleSettings(0.32, 0.8, 2.0, 1.25)
    assert list(KNOBS) == ["skill_threshold", "usable_threshold", "max_ratio", "max_offset"]


def test_a_variant_must_move_a_known_knob_off_the_base():
    with pytest.raises(ValueError, match="unknown knobs"):
        variants(BASE, {"block_steps": [50]})
    with pytest.raises(ValueError, match="base rule's own"):
        variants(BASE, {"skill_threshold": [0.32]})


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

    one = judge(one_hot, tight, CHECK, MAX_SCORES, 10, n_forecasts=4)
    two = judge(two_hot, tight, CHECK, MAX_SCORES, 10, n_forecasts=4)

    assert one.usable_fraction == 0.75 and one.stable_steps == 20 and one.stable_steps_known
    assert two.usable_fraction == 0.5 and two.stable_steps == 10 and not two.stable_steps_known
    # Ranked on the bound, below a stable one.
    assert two.score == pytest.approx(
        selection_score(22, 0.195, 10, 20, 1.4, 0.5, 0.8, n_forecasts=4)
    )
    assert judge(one_hot, BASE, CHECK, MAX_SCORES, 10, n_forecasts=4).usable_fraction == 1.0


def test_the_rule_settings_must_make_sense():
    with pytest.raises(ValueError, match="usable_threshold"):
        replace(BASE, usable_threshold=0.5)
    with pytest.raises(ValueError, match="max_ratio"):
        replace(BASE, max_ratio=0.0)


def test_a_rollouts_peak_ratio_is_the_larger_of_its_two_or_the_logged_one():
    assert peak_ratio(rollout(peaks=(1.5, 3.0))) == 3.0
    assert math.isnan(peak_ratio(rollout(peaks=(float("nan"), 3.0))))
    assert peak_ratio({"peak_ratio": 2.0}) == 2.0


def test_a_finalist_is_judged_on_its_pooled_rollouts():
    pooled = [rollout()] * 3 + [rollout(offset=1.1)]

    judgement = judge(closed("dmd", pooled), BASE, CHECK, MAX_SCORES, 10, n_forecasts=4)

    assert judgement.usable_fraction == 0.75
    assert judgement.horizon == 22
    # 0.75 is under 0.8: ranked by its fraction, and failing the gate's
    # absolute check.
    assert judgement.score == pytest.approx(
        selection_score(22, 0.195, 20, 20, 1.0, 0.75, 0.8, n_forecasts=4)
    )
    assert [f.split()[0] for f in judgement.failures] == [FRACTION] == ["usable_rollout_fraction"]


def test_a_finalist_reaching_the_threshold_needs_no_rollout_of_a_given_start():
    # No guard on its first rollouts (early stopping's on an epoch's own):
    # its pooled rollouts are all its network's own.
    first_failed = closed("flow", [rollout(stable=5)] * 2 + [rollout()] * 8)

    judgement = judge(first_failed, BASE, CHECK, MAX_SCORES, 10, n_forecasts=10)

    assert judgement.usable_fraction == 0.8 and judgement.passes
    assert judgement.score == pytest.approx(
        selection_score(22, 0.195, 20, 20, 1.0, 0.8, 0.8, n_forecasts=10)
    )


def test_finalists_with_more_or_fewer_pooled_rollouts_are_weighted_alike():
    """A deterministic finalist pools one rollout per start, a generative
    one two: both fractions' tiers are weighted for the larger count, and
    the more skilful one short of the threshold ranks below the other."""
    deterministic = closed("dmd", [rollout()] * 3 + [rollout(offset=1.1)], rising(0.055))
    generative = closed("flow", [rollout()] * 7 + [rollout(offset=1.1)])

    decision = decide([deterministic, generative], BASE, CHECK, MAX_SCORES, 10)

    assert decision.order == ["flow", "dmd"] and decision.winner == "flow"
    assert decision.judgements["dmd"].score == pytest.approx(
        selection_score(27, 0.145, 20, 20, 1.0, 0.75, 0.8, n_forecasts=8)
    )


def test_the_gate_reads_the_pooled_rollouts_relative_medians():
    worse = [rollout(energy_error=0.4)] * 2 + [rollout()]

    judgement = judge(closed("worse", worse), BASE, CHECK, MAX_SCORES, 10, n_forecasts=3)

    assert judgement.usable_fraction == 1.0
    assert judgement.failures == ["rollout_energy_rel_error 0.4 over its limit 0.3"]


def test_the_winner_is_the_best_ranked_finalist_that_passes_the_gate():
    skilled_but_drifting = closed("drifting", [rollout(offset=1.1)] * 4, rising(0.055))
    steady = closed("steady", [rollout()] * 4)
    weaker = closed("weaker", [rollout()] * 4, rising(0.205))

    decision = decide([weaker, skilled_but_drifting, steady], BASE, CHECK, MAX_SCORES, 10)

    assert decision.order == ["steady", "weaker", "drifting"]
    assert decision.winner == "steady"
    assert decision.judgements["weaker"].horizon == 12


def test_without_a_passing_finalist_there_is_no_winner_and_ties_keep_the_listed_order():
    a = closed("a", [rollout(offset=1.1)] * 4)
    b = closed("b", [rollout(offset=1.1)] * 4)

    decision = decide([b, a], BASE, CHECK, MAX_SCORES, 10)

    assert decision.order == ["b", "a"] and decision.winner is None


def test_finalists_need_distinct_names_and_rollouts_of_one_length():
    a = closed("a", [rollout()])
    with pytest.raises(ValueError, match="distinct names"):
        decide([a, a], BASE, CHECK, MAX_SCORES, 10)
    with pytest.raises(ValueError, match="distinct names"):
        decide([], BASE, CHECK, MAX_SCORES, 10)
    longer = Finalist("b", rising(), [rollout()], 30, REFERENCE)
    with pytest.raises(ValueError, match="length"):
        decide([a, longer], BASE, CHECK, MAX_SCORES, 10)


def test_finalists_judged_against_different_stability_references_dont_compare():
    """Blocks counted from the first scored frame, as until 2026-12-08, put
    the validation truth's enstrophy reference 5% higher."""
    a = closed("a", [rollout()])
    old = closed("b", [rollout()], reference={"energy": 0.9496, "enstrophy": 31.03})

    with pytest.raises(ValueError, match="stability references"):
        decide([a, old], BASE, CHECK, MAX_SCORES, 10)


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

    report = sensitivity([steady, drifting], BASE, NEIGHBOURS, CHECK, MAX_SCORES, 10)

    assert report.base.winner == "steady"
    assert report.flips() == ["max_offset 1.25"]
    assert report.verdict_changes() == {"max_offset 1.25": ["drifting"]}
    assert dict(report.decisions)["max_offset 1.25"].winner == "drifting"


def test_a_tighter_stability_limit_can_drop_a_hotter_finalist():
    """`hot` is the more skilful, its rollouts stable at 2 but running 1.8
    times the truth's peak: at 1.5 it fails the gate and `steady` wins."""
    hot = closed("hot", [rollout(peaks=(1.8, 1.2))] * 4, rising(0.055))
    steady = closed("steady", [rollout()] * 4)

    report = sensitivity([steady, hot], BASE, NEIGHBOURS, CHECK, MAX_SCORES, 10)

    assert report.base.winner == "hot"
    assert report.flips() == ["max_ratio 1.5"]
    assert report.verdict_changes() == {"max_ratio 1.5": ["hot"]}
    assert dict(report.decisions)["max_ratio 1.5"].judgements["hot"].usable_fraction == 0.0


def test_a_decision_on_a_clear_margin_holds_under_every_neighbour():
    steady = closed("steady", [rollout()] * 4)
    weaker = closed("weaker", [rollout()] * 4, rising(0.205))

    report = sensitivity([weaker, steady], BASE, NEIGHBOURS, CHECK, MAX_SCORES, 10)

    assert [d.winner for _, d in report.decisions] == ["steady"] * 9
    assert report.flips() == [] and report.verdict_changes() == {}


def test_the_skill_threshold_moves_the_horizons_and_can_reorder_them():
    """`early` rises fast from a low start, `late` slowly from higher up:
    at 0.30 `early` has the longer horizon, at 0.32 and 0.34 `late`."""
    early = closed("early", [rollout()] * 4, rising(0.091, 0.02))
    late = closed("late", [rollout()] * 4, rising(0.281, 0.002))

    report = sensitivity([early, late], BASE, {"skill_threshold": [0.30, 0.34]}, CHECK, {}, 10)

    horizons = {
        label: (d.judgements["early"].horizon, d.judgements["late"].horizon)
        for label, d in report.decisions
    }
    assert horizons == {
        "base": (12, 20),
        "skill_threshold 0.3": (11, 10),
        "skill_threshold 0.34": (13, 30),
    }
    assert [d.winner for _, d in report.decisions] == ["late", "early", "late"]
    assert report.flips() == ["skill_threshold 0.3"]
