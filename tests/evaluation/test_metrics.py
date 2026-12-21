import math

import numpy as np
import pytest

from mhd_surrogate.evaluation.metrics import (
    CrpsAccumulator,
    crps_term,
    member_median,
    peak_ratio_term,
    rmse_per_step,
    selection_score,
    skill_horizon,
)


def test_rmse_per_step_of_a_constant_offset_is_that_offset_at_every_step():
    target = np.zeros((5, 2, 3, 4))
    prediction = target + 2.0

    assert rmse_per_step(prediction, target) == pytest.approx(np.full(5, 2.0))


def test_rmse_per_step_is_computed_separately_for_each_lead_time():
    target = np.zeros((3, 2, 3, 4))
    prediction = target.copy()
    prediction[1] += 1.0
    prediction[2] += 3.0

    assert rmse_per_step(prediction, target) == pytest.approx([0.0, 1.0, 3.0])


def test_rmse_per_step_scale_divides_each_channel_by_its_own_amplitude():
    target = np.zeros((1, 2, 3, 4))
    prediction = target.copy()
    prediction[:, 0] = 2.0  # channel 0 off by 2, scale 2 -> 1
    prediction[:, 1] = 6.0  # channel 1 off by 6, scale 3 -> 2

    got = rmse_per_step(prediction, target, scale=np.array([2.0, 3.0]))

    assert got == pytest.approx([np.sqrt((1.0**2 + 2.0**2) / 2)])


def test_skill_horizon_counts_steps_before_the_threshold_is_first_exceeded():
    curve = np.array([0.1, 0.2, 0.5, 0.3, 0.9])

    assert skill_horizon(curve, 0.4) == 2
    assert skill_horizon(curve, 0.5) == 4  # equal to the threshold still counts as skill
    assert skill_horizon(curve, 1.0) == 5  # never exceeded: the whole length
    assert skill_horizon(curve, 0.0) == 0


def test_skill_horizon_treats_a_nan_error_as_no_skill():
    """A forecast that blew up must not score the whole length."""
    assert skill_horizon(np.array([0.1, 0.2, np.nan, 0.1]), 0.5) == 2
    assert skill_horizon(np.array([np.nan, np.nan]), 0.5) == 0


SHAPE = (6, 2, 40, 30)  # 6 lead times, 2400 values per lead


def crps_of(targets, members, scale=(1.0, 1.0), chunk_t=4):
    accumulator = CrpsAccumulator(targets, np.array(scale), chunk_t)
    for member in members:
        accumulator.add(member)
    return accumulator.crps()


def test_the_crps_of_a_single_member_is_its_absolute_error():
    rng = np.random.default_rng(0)
    targets = rng.normal(size=SHAPE)
    member = targets + rng.normal(size=SHAPE)

    assert crps_of(targets, [member]) == pytest.approx(
        np.abs(member - targets).mean(axis=(1, 2, 3))
    )


@pytest.mark.parametrize("m", [2, 3, 6])
def test_the_crps_of_a_calibrated_gaussian_ensemble_is_the_analytic_one(m):
    """Truth and members drawn from the same N(0, s^2): expected CRPS
    s / sqrt(pi), with two members as with more."""
    rng = np.random.default_rng(m)
    s = 0.7
    shape = (3, 2, 200, 100)
    targets = s * rng.normal(size=shape)

    crps = crps_of(targets, [s * rng.normal(size=shape) for _ in range(m)])

    assert crps == pytest.approx(np.full(3, s / math.sqrt(math.pi)), rel=0.02)


def test_the_crps_pairs_the_members_in_a_cycle_never_going_negative():
    """Two exact members around one far off: consecutive pairs alone would
    count the far one twice against once in the error, -E/6; the cycle
    closes with the exact pair, and all three pairs give the fair CRPS, 0."""
    rng = np.random.default_rng(5)
    targets = rng.normal(size=SHAPE)
    far = targets + 1e6

    assert crps_of(targets, [targets, far, targets]) == pytest.approx(np.zeros(6), abs=1e-6)
    many = [targets + rng.normal(size=SHAPE) for _ in range(4)] + [far]
    assert np.all(crps_of(targets, many) >= 0)


def test_identical_members_have_the_crps_of_one():
    rng = np.random.default_rng(3)
    targets = rng.normal(size=SHAPE)
    member = rng.normal(size=SHAPE)

    assert crps_of(targets, [member] * 3) == pytest.approx(crps_of(targets, [member]))


def test_the_crps_is_scaled_per_channel_and_does_not_depend_on_the_chunk():
    rng = np.random.default_rng(4)
    targets = rng.normal(size=SHAPE)
    members = [targets + rng.normal(size=SHAPE) for _ in range(3)]
    factor = np.array([2.0, 5.0])[None, :, None, None]

    reference = crps_of(targets, members, chunk_t=1)
    scaled = crps_of(targets * factor, [x * factor for x in members], (2.0, 5.0), chunk_t=4)

    assert scaled == pytest.approx(reference)


def test_the_crps_refuses_a_member_of_the_wrong_shape_and_an_empty_ensemble():
    accumulator = CrpsAccumulator(np.zeros(SHAPE), np.ones(2))

    with pytest.raises(ValueError, match="no members"):
        accumulator.crps()
    with pytest.raises(ValueError, match="shape"):
        accumulator.add(np.zeros((5, 2, 40, 30)))


def test_member_median_of_one_member_is_its_own_score_exactly():
    assert member_median([0.1 + 0.2]) == 0.1 + 0.2
    assert math.isnan(member_median([math.nan]))  # undefined stays undefined


def test_member_median_averages_the_middle_two_of_an_even_count():
    assert member_median([4.0, 1.0, 3.0]) == 3.0
    assert member_median([4.0, 1.0, 3.0, 2.0]) == 2.5


def test_member_median_counts_a_nan_member_as_the_worst():
    """A member that blew up (NaN) doesn't decide unless half of them did."""
    assert member_median([1.0, math.nan, 2.0]) == 2.0
    assert member_median([1.0, math.nan, 2.0, 3.0]) == 2.5
    assert math.isnan(member_median([1.0, math.nan, math.nan]))
    assert math.isnan(member_median([1.0, math.nan]))


def test_member_median_of_curves_is_taken_per_lead():
    curves = [np.array([1.0, 5.0]), np.array([3.0, math.nan]), np.array([2.0, 4.0])]

    assert member_median(curves) == pytest.approx([2.0, 5.0])


# A stable forecast's peak ratio (unused) and an unstable one's.
WITHIN, BLOWN_UP = 0.9, 50.0


def test_selection_score_ranks_a_stable_forecast_by_its_lower_mean_crps():
    crps = [0.0, 0.3, 0.3001, 5.0, 1e9, math.inf]
    scores = [selection_score(c, 20, 20, WITHIN) for c in crps]

    assert scores == sorted(scores, reverse=True)
    assert len(set(scores)) == len(scores)


def test_crps_differences_far_below_a_skill_lead_survive_the_largest_tier():
    # The pooled rollouts' tier for 62 rollouts of 3000 steps, ~3.5e10.
    def score(crps):
        return selection_score(crps, 3000, 3000, WITHIN, 1.0, 0.8, n_forecasts=62)

    assert score(0.33) > score(0.33 + 1e-7)


def test_selection_score_ranks_stable_steps_above_any_peak_and_crps():
    n_steps = 20
    # One more stable step beats the lowest peak and the least CRPS
    # possible.
    ranked = [
        (20, math.inf, 1e6),
        (19, 0.0, 1.0),
        (19, 9.0, 1e6),
        (5, 0.1, 2.5),
        (0, 0.0, 2.5),
    ]
    scores = [selection_score(crps, stable, n_steps, peak) for stable, crps, peak in ranked]

    assert scores == sorted(scores, reverse=True)
    assert len(set(scores)) == len(scores)
    assert selection_score(1e9, 6, n_steps, math.nan) > selection_score(0.0, 5, n_steps, 1.0)


def test_selection_score_ranks_unstable_forecasts_by_their_peak_ratio_not_skill():
    def score(crps, peak):
        return selection_score(crps, 100, 837, peak)

    ranked = [score(9.0, 2.1), score(0.0, 3.0), score(0.0, 1000.0), score(0.0, math.inf)]

    assert ranked == sorted(ranked, reverse=True)
    assert len(set(ranked)) == len(ranked)
    assert score(9.0, math.nan) == score(0.0, math.inf)  # blew up to NaN: the worst peak


def test_peak_ratio_term_decreases_from_n_steps_to_zero():
    terms = [peak_ratio_term(p, 20) for p in (0.5, 1.0, 2.0, 1e3, 1e30, math.inf, math.nan)]

    assert terms[0] == terms[1] == 20  # at most 1 counts as 1
    assert terms[1] > terms[2] > terms[3] > terms[4] > 0
    assert terms[5] == terms[6] == 0


def test_crps_term_decreases_from_n_steps_to_zero():
    terms = [crps_term(c, 20) for c in (-1e-17, 0.0, 0.3, 1.0, 1e6, math.inf)]

    assert terms[0] == terms[1] == 20  # rounded a hair below 0 counts as 0
    assert terms[1] > terms[2] > terms[3] > terms[4] > 0
    assert terms[2] == pytest.approx(20 / 1.3)
    assert terms[5] == 0


def test_selection_score_of_a_fully_stable_forecast_orders_like_its_crps():
    stable = selection_score(0.5, 20, 20, WITHIN)

    assert stable == pytest.approx(20 * 21 + 20 / 1.5)
    assert selection_score(0.5, 20, 20, 1.9) == stable  # its peak isn't used


def test_selection_score_of_a_nan_crps_is_the_worst_possible():
    assert selection_score(math.nan, 20, 20, WITHIN) == -math.inf
    assert selection_score(math.nan, 5, 20, 1.5, 1.0, 0.8, 5) == -math.inf


def test_selection_score_accepts_a_crps_rounded_a_hair_below_zero():
    assert selection_score(-1e-17, 20, 20, WITHIN) == pytest.approx(20 * 21 + 20)


def test_selection_score_ranks_windows_at_the_usable_threshold_by_skill_alone():
    n_steps, m = 20, 5

    def score(fraction, crps):
        return selection_score(crps, n_steps, n_steps, WITHIN, fraction, 0.8, n_forecasts=m)

    # At or above the threshold the fraction no longer counts: skill decides.
    assert score(0.8, 0.0) > score(1.0, 0.1)
    assert score(1.0, 0.2) == score(0.8, 0.2)
    # Below it, the fraction first (of up to 5 rollouts 2/3 and 3/5 are the
    # closest distinct pair), then skill, and every window at the threshold
    # above them.
    ranked = [(0.8, 9.0), (3 / 4, 0.0), (3 / 4, 9.0), (2 / 3, 0.0), (3 / 5, 0.0)]
    scores = [score(*candidate) for candidate in ranked]
    assert scores == sorted(scores, reverse=True)
    assert score(0.8, math.inf) > score(3 / 4, 0.0)
    assert score(2 / 3, math.inf) > score(3 / 5, 0.0)


def test_with_a_threshold_of_one_only_every_rollout_usable_ranks_by_skill():
    def score(fraction, crps):
        return selection_score(crps, 20, 20, WITHIN, fraction, 1.0, n_forecasts=5)

    assert score(1.0, 9.0) > score(4 / 5, 0.0) > score(3 / 4, 0.0)


def test_a_candidate_whose_own_rollouts_fall_short_does_not_reach_the_threshold():
    n_steps, m = 20, 40

    def score(fraction, crps, own=None):
        return selection_score(crps, n_steps, n_steps, WITHIN, fraction, 0.8, m, own)

    # A window at the threshold with its own 8 usable 6 times: below every
    # window reaching it with its own at the threshold too, whatever its
    # skill...
    assert score(0.8, 0.0, own=6 / 8) < score(0.8, 9.0, own=7 / 8)
    # ...but above every window below the threshold.
    assert score(0.8, 9.0, own=6 / 8) > score(0.775, 0.0, own=1.0)
    # Below the threshold its fraction counts as before.
    assert score(0.7, 0.3, own=0.0) == score(0.7, 0.3, own=1.0)
    # Its own at the threshold or above: the window's fraction decides.
    assert score(0.8, 0.3, own=0.8) == score(0.8, 0.3, own=1.0) == score(1.0, 0.3, own=1.0)
    # Without an own fraction it is judged by its own rollouts alone.
    assert score(0.8, 0.3) == score(0.8, 0.3, own=0.8)


@pytest.mark.parametrize("n_forecasts", [1, 2, 5, 40, 62])
def test_outside_the_limits_a_candidate_ranks_below_every_one_within_them(n_forecasts):
    """Between the candidates that pass the threshold and those that don't,
    whatever their stability and skill, for any count of rollouts."""
    n_steps, threshold = 20, 1.0

    def score(fraction, stable, crps, within=True, peak=WITHIN):
        return selection_score(
            crps, stable, n_steps, peak, fraction, threshold, n_forecasts, within_limits=within
        )

    best_outside = score(1.0, n_steps, 0.0, within=False)
    worst_within = score(1.0, n_steps, math.inf)
    worst_outside = score(1.0, 0, 0.0, within=False, peak=math.inf)
    best_short = score(1 - 1 / n_forecasts, n_steps, 0.0)
    assert worst_within > best_outside > worst_outside > best_short
    # Outside them, skill orders them as before.
    assert score(1.0, n_steps, 0.3, within=False) > score(1.0, n_steps, 0.4, within=False)


def test_short_of_the_threshold_the_limits_dont_count():
    def score(fraction, within, own=None):
        return selection_score(0.3, 20, 20, WITHIN, fraction, 0.8, 40, own, within_limits=within)

    assert score(0.7, within=False) == score(0.7, within=True)
    # A window reaching it whose own rollouts don't is short of it too.
    assert score(0.8, within=False, own=6 / 8) == score(0.8, within=True, own=6 / 8)
    assert score(0.8, within=False) < score(0.8, within=True)


def test_a_fraction_of_one_includes_all_of_the_candidates_own_rollouts():
    with pytest.raises(ValueError, match="all of the candidate's own rollouts"):
        selection_score(0.5, 20, 20, WITHIN, 1.0, 0.8, 10, own_fraction=0.5)
    with pytest.raises(ValueError, match="own_fraction"):
        selection_score(0.5, 20, 20, WITHIN, 0.5, 0.8, 10, own_fraction=1.5)


def test_the_usable_fraction_ranks_before_stability():
    # A larger fraction outranks the median's stability (both below 0.8).
    unstable = selection_score(0.5, 19, 20, BLOWN_UP, 3 / 5, n_forecasts=5)
    stable = selection_score(0.0, 20, 20, WITHIN, 2 / 5, n_forecasts=5)
    assert unstable > stable
    # With the same fraction (or none) stability first: a stable median
    # outscores any unstable one, whatever its CRPS.
    assert selection_score(math.inf, 20, 20, WITHIN) > selection_score(0.0, 19, 20, 1.0)
    same = selection_score(math.inf, 20, 20, WITHIN, 2 / 5, n_forecasts=5)
    assert same > selection_score(0.0, 19, 20, 1.0, 2 / 5, n_forecasts=5)


@pytest.mark.parametrize(
    "fraction, threshold, n_forecasts",
    [(-0.1, 0.8, 1), (1.1, 0.8, 1), (0.5, 0.8, 0), (0.5, 0.0, 1), (0.5, 1.5, 1)],
)
def test_selection_score_rejects_an_impossible_fraction_threshold_or_count(
    fraction, threshold, n_forecasts
):
    with pytest.raises(ValueError):
        selection_score(0.5, 20, 20, WITHIN, fraction, threshold, n_forecasts)
