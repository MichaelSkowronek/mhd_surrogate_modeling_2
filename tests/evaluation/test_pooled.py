import json
import math

import numpy as np
import pytest

from mhd_surrogate.data.climatology import Climatology
from mhd_surrogate.evaluation.pooled import PooledRollouts, pooled_rollouts
from mhd_surrogate.evaluation.usable import UsableCheck
from mhd_surrogate.models.baselines import Persistence


def rollout(stable, in_band=1.0, energy=0.1, peaks=(1.0, 1.0)):
    return {
        "start": 10.0,
        "seed": 0.0,
        "stable_steps": float(stable),
        "energy_peak_ratio": peaks[0],
        "enstrophy_peak_ratio": peaks[1],
        "in_band": float(in_band),
        "usable": float(in_band and stable >= 20),
        "energy_rel_error": energy,
    }


REFERENCE = {"energy": 0.9439, "enstrophy": 29.52}


def pooled(*rollouts):
    return PooledRollouts(20, [10], [[0]], list(rollouts), np.zeros(3), np.ones(3), REFERENCE)


def test_the_pooled_scores_count_the_checks_and_take_the_medians():
    scores = pooled(
        rollout(20, energy=0.1),
        rollout(20, in_band=0.0, energy=0.3),
        rollout(5, energy=math.nan, peaks=(math.nan, 2.0)),
        rollout(20, energy=0.2, peaks=(1.5, 1.2)),
    ).scores()

    assert scores["rollouts"] == 4 and scores["rollout_steps"] == 20
    assert scores["stable_rollouts"] == 3 and scores["in_band_rollouts"] == 3
    assert scores["usable_rollouts"] == 2 and scores["usable_rollout_fraction"] == 0.5
    assert scores["rollout_stable_steps"] == 20
    # A blown-up rollout's NaN counts as the worst: the median of 0.1, 0.2,
    # 0.3 and NaN is 0.25.
    assert scores["rollout_energy_rel_error"] == pytest.approx(0.25)
    # The larger peak of each, NaN if either: 1, 1, 1.5, NaN.
    assert scores["rollout_peak_ratio"] == pytest.approx(1.25)
    # The rollouts' identity and flags are no medians.
    assert not {"rollout_start", "rollout_seed", "rollout_usable", "rollout_in_band"} & set(scores)


def test_pooled_rollouts_are_json_ready():
    rollouts = pooled(rollout(20))

    record = json.loads(json.dumps(rollouts.as_dict()))

    assert record["steps"] == 20 and record["starts"] == [10] and record["seeds"] == [[0]]
    assert record["rollouts"] == [rollout(20)]
    assert record["crps"] == [0.0, 0.0, 0.0] and record["crps_starts"] == [1.0, 1.0, 1.0]
    assert record["stability_reference"] == REFERENCE


def test_pooled_rollouts_start_after_the_context():
    climatology = Climatology(
        channel_names=["u_x", "u_y"],
        window_steps=5,
        stride=5,
        block_steps=5,
        level=[0.0, 0.0],
        unit=[1.0, 1.0],
        slow_std=[1.0, 1.0],
        max_window_offset=[0.1, 0.1],
        std_ratio_range=[(1.0, 1.0), (1.0, 1.0)],
        quantity_level={"energy": 1.0, "enstrophy": 1.0},
        quantity_window_range={"energy": (1.0, 1.0), "enstrophy": (1.0, 1.0)},
        n_windows=1,
        source_datasets=["a"],
    )
    frames = np.zeros((20, 2, 4, 4))

    with pytest.raises(ValueError, match=r"starts \[5\] are inside the 10-frame context"):
        pooled_rollouts(
            Persistence(),
            frames,
            10,
            [5, 10],
            [[0], [1000]],
            UsableCheck(climatology, steps=10, block_steps=5),
            {},
            np.ones(2),
            0.5,
            0.5,
        )
