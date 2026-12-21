import math

import pytest
from omegaconf import OmegaConf

from mhd_surrogate.evaluation.metrics import member_median, selection_score
from mhd_surrogate.evaluation.selection import RunSelection, monitored_limits, within_limits

N_STEPS = 10


def validation(
    usable: int, rollouts: int = 2, crps: float = 0.5, stable: int | None = None
) -> dict[str, float]:
    """A validation as `selection_scores` gives it: its first `usable`
    rollouts usable, the next ones up to `stable` (default `usable`) stable
    but outside the drift band, the rest blowing up at step 5 (peak 5x)."""
    stable = usable if stable is None else stable
    steps = [float(N_STEPS if k < stable else N_STEPS // 2) for k in range(rollouts)]
    peaks = [1.0 if k < stable else 5.0 for k in range(rollouts)]
    own = selection_score(
        crps,
        member_median(steps),
        N_STEPS,
        member_median(peaks),
        usable / rollouts,
        n_forecasts=rollouts,
    )
    return {
        "selection_score": own,
        "multistart_crps_mean": crps,
        "rollout_stable_steps": member_median(steps),
        "rollout_steps": float(N_STEPS),
        "rollouts": float(rollouts),
        "usable_rollouts": float(usable),
        **{f"rollout_{k}_stable_steps": s for k, s in enumerate(steps)},
        **{f"rollout_{k}_peak_ratio": p for k, p in enumerate(peaks)},
    }


def run(pattern: str, neighbors: int = 1, crps=None, threshold: float = 0.8) -> RunSelection:
    """A run of one rollout per validation, usable where `pattern` has an S,
    each with its `crps` (0.5 by default)."""
    crps = crps or [0.5] * len(pattern)
    history = [validation(int(c == "S"), 1, k) for c, k in zip(pattern, crps)]
    return RunSelection(neighbors, history, threshold)


def test_a_window_is_the_nearest_validations_shifted_inward_at_the_ends():
    selection = run("." * 7, neighbors=2)

    assert selection.window(3) == range(1, 6)
    assert selection.window(0) == range(0, 5)
    assert selection.window(1) == range(0, 5)
    assert selection.window(6) == range(2, 7)


def test_a_short_run_judges_every_validation_with_all_of_them():
    selection = run("...", neighbors=2)

    assert [selection.window(i) for i in range(3)] == [range(0, 3)] * 3


def test_a_window_settles_once_its_neighbors_follow_and_it_is_full():
    selection = run("....", neighbors=1)

    assert [selection.settled(i) for i in range(4)] == [True, True, True, False]
    assert not run("..", neighbors=1).settled(0)  # 2 validations: no full window yet


def test_the_usable_fraction_is_the_share_of_the_windows_usable_rollouts():
    selection = run(".S.SSS", neighbors=1)

    assert [selection.usable_fraction(i) for i in range(6)] == pytest.approx(
        [1 / 3, 1 / 3, 2 / 3, 2 / 3, 1.0, 1.0]
    )


def test_a_windows_fraction_pools_its_validations_rollouts():
    selection = RunSelection(1, [validation(k) for k in (2, 2, 0, 1, 2)])

    # Windows of 3 validations, shifted inward at the ends: 6 rollouts each.
    assert [selection.usable_fraction(i) for i in range(5)] == pytest.approx(
        [4 / 6, 4 / 6, 3 / 6, 3 / 6, 3 / 6]
    )


def test_the_score_pools_the_windows_rollouts_but_keeps_the_validations_skill():
    history = [validation(1, 1, 0.2), validation(1, 1, 0.4), validation(0, 1)]
    selection = RunSelection(1, history, threshold=0.6)

    # One window for all three: stable steps 10, 10, 5 (median 10), 2 of 3
    # usable, so each is judged stable, by its own skill.
    for index, crps in enumerate([0.2, 0.4]):
        assert selection.score(index) == pytest.approx(
            selection_score(crps, N_STEPS, N_STEPS, 1.0, 2 / 3, 0.6, n_forecasts=3)
        )
    # The third's own rollout blew up: it doesn't count as reaching the
    # threshold, but the window's median still judges it stable.
    assert selection.score(2) == pytest.approx(
        selection_score(0.5, N_STEPS, N_STEPS, 1.0, 2 / 3, 0.6, 3, own_fraction=0.0)
    )
    assert selection.score(2) > history[2]["selection_score"]


def test_an_epoch_whose_own_rollouts_both_failed_does_not_win_on_its_neighbors():
    crps = (0.5, 0.3, 0.1, 0.4, 0.5)
    history = [validation(k, crps=c) for k, c in zip((2, 2, 0, 2, 2), crps)]
    selection = RunSelection(2, history)

    # One window of 8 of 10 usable rollouts, at the threshold: skill decides
    # between the epochs with a usable rollout of their own, and the best
    # skill, whose own two failed, doesn't count as reaching it.
    assert all(selection.usable_fraction(i) == pytest.approx(0.8) for i in range(5))
    assert selection.best() == 1
    assert selection.score(2) < min(selection.score(i) for i in (0, 1, 3, 4))


def test_an_epoch_whose_own_rollouts_fall_short_does_not_win_on_its_neighbors():
    crps = (0.5, 0.3, 0.1, 0.4, 0.5)
    history = [validation(k, 8, crps=c) for k, c in zip((8, 8, 6, 8, 8), crps)]
    selection = RunSelection(2, history)

    # One window of 38 of 40 usable rollouts, well above the threshold; the
    # best skill's own are usable 6 times of 8, short of it.
    assert all(selection.usable_fraction(i) == pytest.approx(38 / 40) for i in range(5))
    assert selection.best() == 1
    # With 7 of its own 8 usable it reaches the threshold, and wins.
    history[2] = validation(7, 8, crps=0.1)
    assert RunSelection(2, history).best() == 2


def test_an_epoch_whose_own_rollouts_failed_is_kept_if_no_other_reaches_the_threshold():
    usable, crps = (0, 2, 2, 0, 2, 2, 0), (0.1, 0.1, 0.1, 0.5, 0.1, 0.1, 0.1)
    selection = RunSelection(2, [validation(k, crps=c) for k, c in zip(usable, crps)])

    # Only epoch 3's window (1-5) reaches 8 of 10; the others hold 6.
    assert [selection.usable_fraction(i) for i in range(7)] == pytest.approx(
        [0.6, 0.6, 0.6, 0.8, 0.6, 0.6, 0.6]
    )
    assert selection.best() == 3


def test_below_the_threshold_the_windows_pooled_stability_comes_next():
    # No rollout usable; 0 and 1's window holds 4 stable (out of band) of 6,
    # 3's (2-4) 2 of 6.
    history = [validation(0, stable=2), validation(0, stable=2), validation(0), validation(0)]
    selection = RunSelection(1, history)

    assert selection.usable_fraction(0) == selection.usable_fraction(3) == 0.0
    assert selection.score(0) > selection.score(3)
    assert selection.best() == 0


def test_a_usable_stretch_beats_a_lone_usable_validation_with_more_skill():
    crps = [0.5, 0.1, 0.5, 0.4, 0.4, 0.3]
    selection = run(".S.SSS", neighbors=1, crps=crps)

    assert selection.best() == 5
    assert run(".S.SSS", neighbors=0, crps=crps).best() == 1


def test_windows_at_the_threshold_rank_by_skill_whatever_their_fraction():
    usable, crps = (2, 2, 2, 1, 2), (0.5, 0.5, 0.1, 0.5, 0.5)
    selection = RunSelection(1, [validation(k, crps=c) for k, c in zip(usable, crps)])

    # Validation 2's window holds 5 of 6 usable, validation 0's all 6: both
    # reach 0.8, so 2's skill decides.
    assert selection.usable_fraction(0) == 1.0
    assert selection.usable_fraction(2) == pytest.approx(5 / 6)
    assert selection.best() == 2
    # With a threshold of 1, validation 2's window falls short and 0's wins.
    strict = RunSelection(1, selection.history, threshold=1.0)
    assert strict.best() == 0


def test_a_pooled_fraction_is_weighted_for_every_rollout_of_a_full_window():
    selection = RunSelection(1, [validation(2, crps=0.2), validation(1), validation(2)])

    # Stable steps 10, 10, 10, 5, 10, 10: the median stable.
    assert selection.score(0) == pytest.approx(
        selection_score(0.2, N_STEPS, N_STEPS, 1.0, 5 / 6, 0.8, n_forecasts=6)
    )


def test_judged_alone_a_validation_keeps_its_own_score():
    history = [validation(1), validation(2, crps=0.3)]
    selection = RunSelection(0, history)

    assert [selection.score(i) for i in range(2)] == [h["selection_score"] for h in history]
    assert selection.best() == 1
    # Only the score is needed then.
    assert RunSelection(0, [{"selection_score": 1.0}, {"selection_score": 3.0}]).best() == 1


def test_a_window_needs_the_validations_components():
    selection = RunSelection(1, [{"selection_score": 1.0}, {"selection_score": 3.0}])

    with pytest.raises(ValueError, match="lacks .* to be judged with its window"):
        selection.best()


def test_the_best_so_far_is_provisional_until_its_window_settles():
    selection = run(".S", neighbors=1)
    assert selection.usable_fraction(1) == 0.5

    selection.add(validation(0, 1))

    assert selection.usable_fraction(1) == pytest.approx(1 / 3)


def test_validations_sharing_a_window_are_ordered_by_their_own_scores():
    # All three share the run's one window (unstable pooled median): the
    # one whose own rollout is usable goes first.
    selection = run(".S.", neighbors=1)

    assert selection.score(0) == selection.score(1) == selection.score(2)
    assert selection.best() == 1
    assert selection.rank(1) > selection.rank(0)


def test_a_tie_goes_to_the_first_validation():
    assert run("SSS", neighbors=1).best() == 0


def test_neighbors_and_the_threshold_must_make_sense_and_best_needs_a_validation():
    with pytest.raises(ValueError, match="neighbors"):
        RunSelection(-1)
    for threshold in (0.0, 1.5):
        with pytest.raises(ValueError, match="threshold"):
            RunSelection(1, threshold=threshold)
    with pytest.raises(ValueError, match="no validations"):
        RunSelection(1).best()


# -- the limits ----------------------------------------------------------------

OFFSET = "u_x_largest_clim_offset"
LIMITS = {f"rollout_{OFFSET}": 5.0}


def drifting(offsets, crps=0.5):
    """A validation whose rollouts are all usable, each with its largest
    bulk-flow offset of `offsets`."""
    return {
        **validation(len(offsets), len(offsets), crps),
        **{f"rollout_{k}_{OFFSET}": offset for k, offset in enumerate(offsets)},
    }


def test_the_monitored_limits_are_the_gates_and_the_challengers_on_pooled_scores():
    evaluation = OmegaConf.create(
        {
            "gate": {
                "max_scores": {
                    "rollout_energy_rel_error": 0.3,
                    "rollout_spectrum_x_lsd": 2.7,
                    "multistart_crps_mean": 0.35,
                },
                "min_scores": {"usable_rollout_fraction": 0.8},
            },
            "challenger": {
                "max_scores": {"rollout_energy_rel_error": 0.2, f"rollout_{OFFSET}": 5},
                "min_scores": {"multistart_context_crpss_mean": 0.02},
            },
        }
    )

    # The spectra and the skill are the final scoring's; of two limits on
    # one score, the lower.
    assert monitored_limits(evaluation) == {
        "rollout_energy_rel_error": 0.2,
        f"rollout_{OFFSET}": 5.0,
    }
    evaluation.challenger = {}
    assert monitored_limits(evaluation) == {"rollout_energy_rel_error": 0.3}


def test_rollouts_are_within_the_limits_by_their_median_a_nan_the_worst():
    rollouts = [{OFFSET: 1.0}, {OFFSET: 9.0}, {OFFSET: 2.0}]

    assert within_limits(rollouts, LIMITS)
    assert not within_limits([*rollouts, {OFFSET: 9.0}], LIMITS)  # median 5.5
    assert not within_limits([{OFFSET: 1.0}, {OFFSET: math.nan}], LIMITS)
    assert within_limits(rollouts, {})
    with pytest.raises(ValueError, match="2 of 2 rollouts don't score u_x_largest_clim_offset"):
        within_limits([{}, {}], LIMITS)


def test_a_window_outside_the_limits_ranks_below_every_one_within_them():
    # Every rollout usable; the last three validations' drift 9 units.
    offsets = [1.0, 1.0, 1.0, 9.0, 9.0, 9.0]
    crps = [0.5, 0.4, 0.45, 0.1, 0.2, 0.3]
    history = [drifting([o, o], c) for o, c in zip(offsets, crps)]

    held = RunSelection(1, history, 0.8, LIMITS)

    # Validation 2's window pools [1, 1, 1, 1, 9, 9]: within.
    assert [held.meets_limits(i) for i in range(6)] == [True] * 3 + [False] * 3
    assert held.best() == 1
    assert held.score(3) < held.score(2)
    # Without the limits, skill alone decides.
    assert RunSelection(1, history, 0.8).best() == 3


def test_a_window_is_held_to_the_limits_by_its_pooled_rollouts_not_its_own():
    history = [drifting([9.0, 9.0]), drifting([1.0, 1.0]), drifting([9.0, 9.0])]

    held = RunSelection(1, history, 0.8, LIMITS)

    assert not held.meets_limits(1)
    assert held.score(1) == pytest.approx(RunSelection(1, history, 0.8).score(1) - 11**2)


def test_a_window_needs_its_rollouts_limited_scores():
    selection = RunSelection(1, [validation(1), validation(1)], 0.8, LIMITS)

    with pytest.raises(ValueError, match="kept no .*u_x_largest_clim_offset"):
        selection.score(0)


def test_judged_alone_a_validation_meets_the_limits_by_its_own_rollouts():
    alone = RunSelection(
        0, [{"selection_score": 1.0, "within_limits": 0.0}, {"selection_score": 1.0}]
    )

    assert not alone.meets_limits(0) and alone.meets_limits(1)
