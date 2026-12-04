import math

import pytest

from mhd_surrogate.evaluation.gate import gate_failures, member_group

MAX_SCORES = {"rollout_energy_rel_error": 0.3, "rollout_spectrum_x_lsd": 2.5}
MIN_SCORES = {"usable_rollout_fraction": 0.8}
SCORES = {
    "rollout_energy_rel_error": 0.2,
    "rollout_spectrum_x_lsd": 2.0,
    "usable_rollout_fraction": 1.0,
    "rollouts": 62.0,
    "usable_rollouts": 62.0,
    "stable_rollouts": 62.0,
    "in_band_rollouts": 62.0,
    "rollout_steps": 3000.0,
}


def failures(**changed):
    return gate_failures({**SCORES, **changed}, MAX_SCORES, MIN_SCORES)


def test_a_model_meeting_every_check_passes():
    assert failures() == []


def test_each_failed_check_is_reported():
    assert failures(
        rollout_energy_rel_error=0.4, rollout_spectrum_x_lsd=2.6, usable_rollout_fraction=0.5
    ) == [
        "usable_rollout_fraction 0.5 under its limit 0.8 (62 of 62 rollouts usable: "
        "62 stable over 3000 steps, 62 in the drift band)",
        "rollout_energy_rel_error 0.4 over its limit 0.3",
        "rollout_spectrum_x_lsd 2.6 over its limit 2.5",
    ]


def test_the_pooled_rollouts_share_says_which_checks_they_failed():
    assert failures(
        usable_rollout_fraction=0.75,
        usable_rollouts=46.0,
        stable_rollouts=50.0,
        in_band_rollouts=55.0,
    ) == [
        "usable_rollout_fraction 0.75 under its limit 0.8 (46 of 62 rollouts usable: "
        "50 stable over 3000 steps, 55 in the drift band)"
    ]


def test_a_missing_or_undefined_score_fails_its_check():
    scores = {k: v for k, v in SCORES.items() if k != "rollout_spectrum_x_lsd"}

    assert gate_failures(scores, MAX_SCORES, MIN_SCORES) == [
        "rollout_spectrum_x_lsd nan over its limit 2.5"
    ]
    assert failures(rollout_energy_rel_error=math.nan) == [
        "rollout_energy_rel_error nan over its limit 0.3"
    ]
    # Without the rollout counts, the fraction's message is its value alone.
    unscored = {"rollout_energy_rel_error": 0.2, "rollout_spectrum_x_lsd": 2.0}
    assert gate_failures(unscored, MAX_SCORES, MIN_SCORES) == [
        "usable_rollout_fraction nan under its limit 0.8"
    ]


@pytest.mark.parametrize("value, passes", [(0.8, True), (0.79, False)])
def test_a_score_at_its_minimum_passes(value, passes):
    assert (failures(usable_rollout_fraction=value) == []) is passes


def test_no_minimums_checks_the_maximums_alone():
    assert gate_failures({**SCORES, "usable_rollout_fraction": 0.0}, MAX_SCORES) == []


def test_member_groups_are_named_by_seed():
    assert member_group("val", 3) == "val.member_3"
