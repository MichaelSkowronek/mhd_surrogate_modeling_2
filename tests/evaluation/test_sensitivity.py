"""The finalists' sensitivity check (src/mhd_surrogate/evaluation/sensitivity.py)."""

import math
from dataclasses import replace

import numpy as np
import pytest

from mhd_surrogate.data.climatology import Climatology
from mhd_surrogate.evaluation.metrics import selection_score
from mhd_surrogate.evaluation.selection import RunSelection
from mhd_surrogate.evaluation.sensitivity import (
    KNOBS,
    Finalist,
    RuleSettings,
    decide,
    judge,
    kept_index,
    peak_ratio,
    rejudged,
    sensitivity,
    validations,
    variants,
    window_rollouts,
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


def closed(name, pooled, curves=None):
    return Finalist(name, rising() if curves is None else curves, pooled, steps=20)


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


def test_a_closed_form_finalist_is_judged_on_its_pooled_rollouts():
    pooled = [rollout()] * 3 + [rollout(offset=1.1)]

    judgement = judge(closed("dmd", pooled), BASE, CHECK, MAX_SCORES, 10, n_forecasts=4)

    assert judgement.usable_fraction == judgement.pooled_fraction == 0.75
    assert judgement.horizon == 22
    # 0.75 is under 0.8: ranked by its fraction, and failing both checks.
    assert judgement.score == pytest.approx(
        selection_score(22, 0.195, 20, 20, 1.0, 0.75, 0.8, n_forecasts=4)
    )
    assert [f.split()[0] for f in judgement.failures] == [
        "usable_rollout_fraction",
        "usable_fraction",
    ]


def test_the_gate_reads_the_pooled_rollouts_relative_medians():
    worse = [rollout(energy_error=0.4)] * 2 + [rollout()]

    judgement = judge(closed("worse", worse), BASE, CHECK, MAX_SCORES, 10, n_forecasts=3)

    assert judgement.pooled_fraction == 1.0
    assert judgement.failures == ["rollout_energy_rel_error 0.4 over its limit 0.3"]


def window(usable, offset=0.5):
    """A window of rollouts, usable or not: the kept validation's own two
    first, then its neighbors'."""
    return [
        {
            "stable_steps": 20.0 if u else 5.0,
            "peak_ratio": 1.0 if u else 3.0,
            **{f"{c}_clim_{s}": offset for c in ("u_x", "u_y") for s in ("offset", "std_ratio")},
        }
        for u in usable
    ]


def test_an_iterative_finalist_is_ranked_on_its_window_and_gated_on_both():
    kept = Finalist("flow", rising(), [rollout()] * 4, 20, True, window([1] * 8 + [0] * 2))

    judgement = judge(kept, BASE, CHECK, MAX_SCORES, 10, n_forecasts=10)

    assert judgement.usable_fraction == 0.8 and judgement.pooled_fraction == 1.0
    assert judgement.passes
    assert judgement.score == pytest.approx(
        selection_score(22, 0.195, 20, 20, 1.0, 0.8, 0.8, n_forecasts=10)
    )


def test_a_finalist_is_not_demoted_for_its_kept_epochs_own_rollouts():
    # Neither of the kept validation's own two rollouts is usable, which
    # early stopping's guard would hold against it; the final scoring's
    # pooled rollouts, all usable here, are its network's own.
    own_failed = Finalist(
        "own_failed", rising(), [rollout()] * 4, 20, True, window([0, 0] + [1] * 8)
    )
    steady = Finalist("steady", rising(first=0.205), [rollout()] * 4, 20, True, window([1] * 10))

    decision = decide([steady, own_failed], BASE, CHECK, MAX_SCORES, 10)

    assert decision.judgements["own_failed"].usable_fraction == 0.8
    assert decision.judgements["own_failed"].score == pytest.approx(
        selection_score(22, 0.195, 20, 20, 1.0, 0.8, 0.8, n_forecasts=10)
    )
    assert decision.winner == "own_failed"


def test_an_iterative_finalist_without_its_window_fails_the_fraction_check():
    old = Finalist("old", rising(), [rollout()] * 4, 20, iterative=True, window=None)

    judgement = judge(old, BASE, CHECK, MAX_SCORES, 10, n_forecasts=4)

    assert math.isnan(judgement.usable_fraction)
    assert [f.split()[0] for f in judgement.failures] == ["usable_fraction"]
    assert judgement.score == pytest.approx(
        selection_score(22, 0.195, 20, 20, 1.0, 0.0, 0.8, n_forecasts=4)
    )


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
    longer = Finalist("b", rising(), [rollout()], steps=30)
    with pytest.raises(ValueError, match="length"):
        decide([a, longer], BASE, CHECK, MAX_SCORES, 10)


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
    assert dict(report.decisions)["max_ratio 1.5"].judgements["hot"].pooled_fraction == 0.0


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


def test_the_validations_are_the_steps_with_a_selection_score_in_order():
    metrics = {
        "selection_score": [(20, 2.0), (10, 1.0)],
        "rollouts": [(10, 2.0), (20, 2.0)],
        "epoch": [(5, 1.0), (10, 2.0), (15, 3.0), (20, 4.0)],
    }

    history = validations(metrics)

    assert history == [
        {"selection_score": 1.0, "rollouts": 2.0, "epoch": 2.0},
        {"selection_score": 2.0, "rollouts": 2.0, "epoch": 4.0},
    ]
    assert kept_index(history, 4) == 1
    with pytest.raises(ValueError, match="0 validations at epoch 3"):
        kept_index(history, 3)
    with pytest.raises(ValueError, match="selection_score"):
        validations({"epoch": [(5, 1.0)]})


def validation(epoch, usable):
    """A validation's logged scores, its rollouts usable or not."""
    scores = {"epoch": float(epoch), "rollouts": float(len(usable)), "rollout_steps": 20.0}
    scores["usable_rollouts"] = float(sum(usable))
    for k, u in enumerate(usable):
        scores[f"rollout_{k}_stable_steps"] = 20.0 if u else 5.0
        scores[f"rollout_{k}_peak_ratio"] = 1.0 if u else 3.0
        for c in ("u_x", "u_y"):
            scores[f"rollout_{k}_{c}_clim_offset"] = 0.5
            scores[f"rollout_{k}_{c}_clim_std_ratio"] = 0.5
    return scores


def test_the_window_rejudged_under_the_base_rule_is_the_runs_own_fraction():
    usable = [[0, 0], [1, 0], [1, 1], [1, 1], [0, 1], [1, 1], [0, 0]]
    history = [validation(epoch, u) for epoch, u in enumerate(usable, start=1)]

    rollouts = window_rollouts(history, 3, 2, ["u_x", "u_y"])

    assert len(rollouts) == 10
    assert set(rollouts[0]) == {
        "stable_steps",
        "peak_ratio",
        *(f"{c}_clim_{s}" for c in ("u_x", "u_y") for s in ("offset", "std_ratio")),
    }
    assert np.mean([r["usable"] for r in rejudged(rollouts, CHECK, 20, 2.0)]) == pytest.approx(
        RunSelection(2, history).usable_fraction(3)
    )
    # At the end of the run the window shifts inward.
    assert len(window_rollouts(history, 6, 2, ["u_x", "u_y"])) == 10


def test_a_run_that_logged_no_band_scores_has_no_window():
    history = [validation(1, [1, 1]), validation(2, [1, 1])]
    del history[1]["rollout_1_u_y_clim_std_ratio"]
    old = [{"epoch": 1.0, "selection_score": 1.0}]

    assert window_rollouts(history, 0, 2, ["u_x", "u_y"]) is None
    assert window_rollouts(old, 0, 2, ["u_x", "u_y"]) is None
