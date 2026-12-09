import pytest
from check_rollout_stability import rollout_seeds

from mhd_surrogate.evaluation.protocol import start_seeds

STARTS = [80, 100, 120, 140]


def test_the_contexts_end_rolls_out_seeds_0_1_and_so_on():
    assert rollout_seeds(80, STARTS, 3) == [0, 1, 2]


def test_a_later_start_rolls_out_its_own_scoring_seeds():
    assert rollout_seeds(120, STARTS, 2) == [2000, 2001]


def test_its_first_members_are_the_starts_pooled_rollouts():
    # evaluate.py rolls out each start's first `rollouts.members` scoring seeds.
    pooled = [own[:2] for own in start_seeds(len(STARTS), 8)]

    assert [rollout_seeds(s, STARTS, 8)[:2] for s in STARTS] == pooled


def test_a_frame_that_isnt_a_start_is_refused():
    with pytest.raises(
        ValueError, match="frame 90 isn't a multi-start start: frames 80 to 140, every 20"
    ):
        rollout_seeds(90, STARTS, 2)
