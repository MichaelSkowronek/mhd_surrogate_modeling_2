"""The probabilistic climatology, the reference of the CRPS skill scores
(src/mhd_surrogate/evaluation/reference.py)."""

import json
from itertools import combinations
from types import SimpleNamespace

import numpy as np
import pytest

from mhd_surrogate.evaluation import reference as reference_module
from mhd_surrogate.evaluation.metrics import CrpsAccumulator
from mhd_surrogate.evaluation.pooled import _pooled_curve
from mhd_surrogate.evaluation.reference import (
    CLIMATOLOGY,
    CONTEXT,
    ContextReferenceCrps,
    ReferenceCrps,
    climatology_crps,
    context_crps,
    context_reference_crps,
    frame_crps,
    frame_distances,
    half_pair_term,
    read_members,
    reference_crps,
    reference_skill,
    references_from_config,
    skill_score,
)


def numbered(n, shape=(2, 3, 2)):
    """n frames whose every value is the frame's index."""
    return np.broadcast_to(np.arange(n, dtype=np.float32)[:, None, None, None], (n, *shape)).copy()


def brute_force_crps(members, frame):
    """The fair CRPS from its definition: the members' mean |X - y| less
    half their mean |X - X'| over every distinct pair."""
    error = np.mean([np.abs(x - frame) for x in members], axis=0)
    pairs = np.mean([np.abs(a - b) for a, b in combinations(members, 2)], axis=0)
    return float((error - pairs / 2).mean())


def make_reference(crps, first_frame=2, **kwargs):
    fields = dict(
        dataset="v",
        first_frame=first_frame,
        crps=list(crps),
        scale=[1.0, 2.0],
        member_stride=10,
        n_members=5,
        source_datasets=["a", "b"],
    )
    return ReferenceCrps(**{**fields, **kwargs})


def make_context_reference(crps=([1.0, 2.0, 3.0, 4.0], [5.0, 6.0]), starts=(2, 4), **kwargs):
    fields = dict(
        dataset="v",
        context_steps=2,
        starts=list(starts),
        crps=[list(curve) for curve in crps],
        scale=[1.0, 2.0],
    )
    return ContextReferenceCrps(**{**fields, **kwargs})


@pytest.mark.parametrize("chunk_t", [1, 3, 32])
def test_members_are_every_strideth_frame_of_each_dataset_from_frame_0(chunk_t):
    a, b = numbered(10), 100 + numbered(7)

    members = read_members([a, b], stride=3, scale=[1.0, 2.0], chunk_t=chunk_t)

    assert members.dtype == np.float32
    assert members[:, 0, 0, 0].tolist() == [0, 3, 6, 9, 100, 103, 106]
    # Each channel in units of its scale.
    assert members[:, 1, 0, 0].tolist() == [0, 1.5, 3, 4.5, 50, 51.5, 53]


def test_members_need_a_positive_stride():
    with pytest.raises(ValueError, match="stride"):
        read_members([numbered(4)], stride=0, scale=[1.0, 1.0])


def test_the_pair_term_is_half_the_mean_difference_over_every_distinct_pair():
    members = np.random.default_rng(0).normal(size=(7, 2, 4, 3))

    expected = np.mean([np.abs(a - b) for a, b in combinations(members, 2)], axis=0) / 2

    assert half_pair_term(members) == pytest.approx(expected, rel=1e-12)


def test_the_pair_term_needs_two_members():
    with pytest.raises(ValueError, match="2 members"):
        half_pair_term(np.zeros((1, 2)))


def test_three_members_score_their_known_crps():
    """Members 0, 1, 2 against a truth of 0: E|X - y| = 1, the pairs differ
    by 1, 2 and 1 (mean 4/3), so the CRPS is 1 - 2/3 = 1/3."""
    members = numbered(3)

    assert frame_crps(members, half_pair_term(members), np.zeros((2, 3, 2))) == pytest.approx(1 / 3)


def test_the_climatologys_crps_is_the_fair_estimate_of_every_frame():
    rng = np.random.default_rng(1)
    members = rng.normal(size=(6, 2, 4, 3)).astype(np.float32)
    truth = rng.normal(size=(9, 2, 4, 3)).astype(np.float32)

    crps = climatology_crps(members, truth, first_frame=2, scale=[1.0, 1.0], chunk_t=4)

    assert crps.shape == (7,)
    assert crps == pytest.approx([brute_force_crps(members, y) for y in truth[2:]], rel=1e-6)


def test_the_truth_is_scored_in_units_of_the_scale():
    truth = np.full((2, 2, 3, 2), 2.0, dtype=np.float32)
    members = read_members([numbered(3)], 1, scale=[1.0, 2.0])

    crps = climatology_crps(members, truth, first_frame=0, scale=[1.0, 2.0])

    # Channel 0 (members 0, 1, 2 against 2) scores 1/3 like against 0;
    # channel 1 (members 0, 0.5, 1 against 1) half that.
    assert crps == pytest.approx([0.25, 0.25])


def test_with_two_members_it_is_the_ensembles_crps_as_a_forecast_is_scored():
    """The cycle of two members is their one pair, so a two-member ensemble
    of constant forecasts scores what the forecasts' own CRPS does."""
    rng = np.random.default_rng(2)
    members = rng.normal(size=(2, 2, 4, 3)).astype(np.float32)
    truth = rng.normal(size=(5, 2, 4, 3)).astype(np.float32)
    accumulator = CrpsAccumulator(truth, scale=np.ones(2))
    for member in members:
        accumulator.add(np.broadcast_to(member, truth.shape))

    crps = climatology_crps(members, truth, first_frame=0, scale=[1.0, 1.0])

    assert crps == pytest.approx(accumulator.crps(), rel=1e-6)


def test_the_reference_records_what_it_scored_and_round_trips(tmp_path):
    members = read_members([numbered(10), numbered(8)], 2, scale=[1.0, 2.0])
    truth = np.random.default_rng(3).normal(size=(6, 2, 3, 2)).astype(np.float32)

    reference = reference_crps(members, truth, "v", 2, [1.0, 2.0], 2, ["a", "b"])
    reference.save(tmp_path / "ref.json")

    assert reference.first_frame == 2
    assert reference.n_members == 9
    assert len(reference.crps) == 4
    assert reference.mean == pytest.approx(np.mean(reference.crps))
    assert ReferenceCrps.load(tmp_path / "ref.json") == reference


def test_the_saved_reference_keeps_its_field_order():
    """The DVC output's bytes: a field of the shared base would come first."""
    assert list(json.loads(make_reference([0.5]).model_dump_json())) == [
        "dataset",
        "first_frame",
        "crps",
        "scale",
        "member_stride",
        "n_members",
        "source_datasets",
    ]
    assert list(json.loads(make_context_reference().model_dump_json())) == [
        "dataset",
        "context_steps",
        "starts",
        "crps",
        "scale",
    ]


@pytest.mark.parametrize(
    "fields, match",
    [
        (dict(crps=[]), "crps"),
        (dict(crps=[0.5, float("nan")]), "crps"),
        (dict(crps=[0.5, 0.0]), "crps"),
        (dict(scale=[1.0, -1.0]), "scale"),
        (dict(source_datasets=[]), "source_datasets"),
        (dict(source_datasets=["a", "v"]), "scored dataset"),
    ],
)
def test_an_inconsistent_reference_is_refused(fields, match):
    with pytest.raises(ValueError, match=match):
        make_reference(**{"crps": [0.5, 0.5], **fields})


def test_the_members_must_be_exactly_the_training_datasets_and_never_test():
    reference = make_reference([0.5])

    reference.check_source(["b", "a"], "t")
    with pytest.raises(ValueError, match="test dataset"):
        make_reference([0.5], source_datasets=["a", "t"]).check_source(["a", "t"], "t")
    with pytest.raises(ValueError, match="training datasets"):
        reference.check_source(["a", "b", "c"], "t")


def test_it_must_score_the_forecasts_frames_in_their_units():
    reference = make_reference([0.5, 0.5, 0.5], first_frame=2)

    reference.check_scores(5, 2, np.array([1.0, 2.0]))
    with pytest.raises(ValueError, match="frames"):
        reference.check_scores(6, 2, [1.0, 2.0])
    with pytest.raises(ValueError, match="frames"):
        reference.check_scores(5, 3, [1.0, 2.0])
    with pytest.raises(ValueError, match="units"):
        reference.check_scores(5, 2, [1.0, 1.0])


def test_from_config_refuses_another_dataset_or_member_stride(tmp_path):
    make_reference([0.5]).save(tmp_path / "ref.json")
    data = SimpleNamespace(train_datasets=["a", "b"], test_dataset="t", val_dataset="v")

    def evaluation(stride=10):
        return SimpleNamespace(
            reference=SimpleNamespace(path=tmp_path / "ref.json", member_stride=stride)
        )

    assert ReferenceCrps.from_config(evaluation(), data).dataset == "v"
    with pytest.raises(ValueError, match="validation dataset"):
        ReferenceCrps.from_config(
            evaluation(), SimpleNamespace(**{**vars(data), "val_dataset": "w"})
        )
    with pytest.raises(ValueError, match="every 10 frames"):
        ReferenceCrps.from_config(evaluation(20), data)
    with pytest.raises(ValueError, match="training datasets"):
        ReferenceCrps.from_config(
            evaluation(), SimpleNamespace(**{**vars(data), "train_datasets": ["a"]})
        )


def test_at_gives_the_crps_at_each_starts_leads():
    reference = make_reference([1.0, 2.0, 3.0, 4.0, 5.0], first_frame=10)

    np.testing.assert_array_equal(reference.at([10, 12], 3), [[1, 2, 3], [3, 4, 5]])
    with pytest.raises(ValueError, match="run past"):
        reference.at([12], 4)
    with pytest.raises(ValueError, match="outside"):
        reference.at([9], 2)


def test_to_the_end_pools_the_starts_as_the_rollouts_crps_does():
    crps = np.arange(1.0, 9.0)
    reference = make_reference(crps, first_frame=10)
    starts = [10, 13, 16]

    expected, count = _pooled_curve([crps[s - 10 :] for s in starts])
    mean, n = reference.to_the_end(starts, steps=100)

    assert mean == pytest.approx(expected)
    np.testing.assert_array_equal(n, count)
    np.testing.assert_array_equal(n, [3, 3, 2, 2, 2, 1, 1, 1])
    with pytest.raises(ValueError, match="outside"):
        reference.to_the_end([18], steps=100)


def test_to_the_end_stops_where_rollouts_shorter_than_the_data_do():
    reference = make_reference(np.arange(1.0, 9.0), first_frame=10)

    mean, n = reference.to_the_end([10, 13, 16], steps=4)

    # Each start's first 4 leads (start 16 has only 2 frames left).
    np.testing.assert_array_equal(n, [3, 3, 2, 2])
    assert mean == pytest.approx([(1 + 4 + 7) / 3, (2 + 5 + 8) / 3, (3 + 6) / 2, (4 + 7) / 2])


def test_the_skill_score_is_one_for_a_perfect_forecast_and_zero_for_the_reference():
    assert skill_score([0.0, 0.5, 1.0, np.nan], [0.5, 0.5, 0.5, 0.5]) == pytest.approx(
        [1.0, 0.0, -1.0, np.nan], nan_ok=True
    )


def test_reference_skill_scores_the_averaged_curve_against_the_same_frames():
    reference = make_reference(np.full(10, 0.5), first_frame=0)
    crps = np.array([[0.1, 0.2, 0.4, 0.6], [0.1, 0.2, 0.4, 0.4]])

    skill = reference_skill(reference, [0, 2], crps, report_leads=[1, 3, 9])

    assert skill.multistart == pytest.approx([0.8, 0.6, 0.2, 0.0])
    assert skill.rollouts is None
    assert skill.scores == pytest.approx(
        {
            "multistart_crpss_mean": 1 - 0.3 / 0.5,
            # Lead 4 is no better than the reference: the skill ends there.
            "multistart_crpss_horizon": 3,
            "multistart_crpss_lead_1": 0.8,
            "multistart_crpss_lead_3": 0.2,
        }
    )


def test_a_forecast_better_at_every_lead_reaches_the_cap_and_a_blown_up_one_stops():
    reference = make_reference(np.full(6, 0.5), first_frame=0)

    better = reference_skill(reference, [0], np.array([[0.1, 0.2, 0.3]]), [])
    blown = reference_skill(reference, [0], np.array([[0.1, np.nan, 0.3]]), [])

    assert better.scores["multistart_crpss_horizon"] == 3
    assert blown.scores["multistart_crpss_horizon"] == 1
    assert np.isnan(blown.scores["multistart_crpss_mean"])


def test_reference_skill_scores_the_rollouts_curve_against_the_same_starts():
    reference = make_reference(np.arange(1.0, 9.0), first_frame=10)
    starts = [10, 13, 16]
    expected, count = reference.to_the_end(starts, steps=100)
    rollouts = SimpleNamespace(starts=starts, steps=100, crps=expected / 2, crps_starts=count)

    skill = reference_skill(reference, starts, np.ones((3, 2)), [], rollouts)

    assert skill.rollouts == pytest.approx(np.full(8, 0.5))
    with pytest.raises(ValueError, match="pool"):
        reference_skill(
            reference,
            starts,
            np.ones((3, 2)),
            [],
            SimpleNamespace(**{**vars(rollouts), "crps_starts": count + 1}),
        )


@pytest.mark.parametrize("chunk", [2, 64])
def test_the_frame_distances_are_the_mean_absolute_differences_of_every_early_pair(
    chunk, monkeypatch
):
    monkeypatch.setattr(reference_module, "MEMBER_CHUNK", chunk)
    frames = np.random.default_rng(4).normal(size=(7, 2, 3, 2)).astype(np.float32)

    distances = frame_distances(frames, rows=3)

    for i, j in np.ndindex(7, 7):
        if i == j or min(i, j) < 3:
            assert distances[i, j] == pytest.approx(np.abs(frames[i] - frames[j]).mean(), rel=1e-6)
        else:
            assert np.isnan(distances[i, j])


@pytest.mark.parametrize("chunk", [2, 64])
def test_each_starts_context_climatology_is_the_ensemble_of_its_context(chunk, monkeypatch):
    """Against the climatology's computation with the context's frames as
    its members, the start's own frame first."""
    monkeypatch.setattr(reference_module, "MEMBER_CHUNK", chunk)
    truth = np.random.default_rng(5).normal(size=(14, 2, 4, 3)).astype(np.float32)
    scale = [1.0, 2.0]

    reference = context_reference_crps(truth, "v", 3, [3, 5, 9], scale)

    assert reference.n_frames == 14
    for start, curve in zip(reference.starts, reference.crps):
        members = read_members([truth[start - 3 : start]], 1, scale)
        assert curve == pytest.approx(climatology_crps(members, truth, start, scale), rel=1e-6)


def test_a_context_needs_two_frames_before_its_start():
    distances = frame_distances(numbered(6), rows=6)

    with pytest.raises(ValueError, match="2 members"):
        context_crps(distances, [3], 1)
    with pytest.raises(ValueError, match="no 3 frames"):
        context_crps(distances, [2], 3)
    with pytest.raises(ValueError, match="no 3 frames"):
        context_crps(distances, [6], 3)


def test_the_context_reference_records_what_it_scored_and_round_trips(tmp_path):
    reference = make_context_reference()
    reference.save(tmp_path / "context.json")

    assert reference.n_frames == 6
    assert ContextReferenceCrps.load(tmp_path / "context.json") == reference


@pytest.mark.parametrize(
    "fields, match",
    [
        (dict(starts=[], crps=[]), "starts"),
        (dict(starts=[2]), "starts"),
        (dict(starts=[4, 2], crps=[[5.0, 6.0], [1.0, 2.0, 3.0, 4.0]]), "increase"),
        (dict(starts=[1, 4], crps=[[1.0] * 5, [5.0, 6.0]]), "increase"),
        (dict(crps=[[1.0, 2.0, 3.0], [5.0, 6.0]]), "end of the dataset"),
        (dict(crps=[[1.0, 2.0, 0.0, 4.0], [5.0, 6.0]]), "crps"),
        (dict(crps=[[1.0, 2.0, 3.0, 4.0], [5.0, float("inf")]]), "crps"),
        (dict(scale=[1.0, 0.0]), "scale"),
    ],
)
def test_an_inconsistent_context_reference_is_refused(fields, match):
    with pytest.raises(ValueError, match=match):
        make_context_reference(**fields)


def test_the_context_reference_must_score_the_forecasts_dataset_and_contexts_in_its_units():
    reference = make_context_reference()

    reference.check_scores(6, 2, np.array([1.0, 2.0]))
    with pytest.raises(ValueError, match="6-frame dataset"):
        reference.check_scores(7, 2, [1.0, 2.0])
    with pytest.raises(ValueError, match="contexts"):
        reference.check_scores(6, 3, [1.0, 2.0])
    with pytest.raises(ValueError, match="units"):
        reference.check_scores(6, 2, [1.0, 1.0])


def test_the_context_reference_gives_each_starts_own_curve():
    reference = make_context_reference()

    np.testing.assert_array_equal(reference.at([4, 2], 2), [[5, 6], [1, 2]])
    with pytest.raises(ValueError, match="no ensemble for start 3"):
        reference.at([3], 1)
    with pytest.raises(ValueError, match="run past"):
        reference.at([2, 4], 3)
    mean, count = reference.to_the_end([2, 4], steps=100)
    assert mean == pytest.approx([3, 4, 3, 4])
    np.testing.assert_array_equal(count, [2, 2, 1, 1])
    mean, count = reference.to_the_end([2, 4], steps=1)
    assert mean == pytest.approx([3])
    np.testing.assert_array_equal(count, [2])


def test_the_context_reference_from_config_must_score_the_validation_contexts(tmp_path):
    make_context_reference().save(tmp_path / "context.json")
    make_reference([0.5] * 4).save(tmp_path / "ref.json")
    evaluation = SimpleNamespace(
        reference=SimpleNamespace(path=tmp_path / "ref.json", member_stride=10),
        context_reference=SimpleNamespace(path=tmp_path / "context.json"),
    )
    data = SimpleNamespace(
        train_datasets=["a", "b"], test_dataset="t", val_dataset="v", context_steps=2
    )

    references = references_from_config(evaluation, data)

    assert list(references) == [CLIMATOLOGY, CONTEXT]
    assert isinstance(references[CONTEXT], ContextReferenceCrps)
    for changed in (dict(val_dataset="w"), dict(context_steps=3)):
        with pytest.raises(ValueError, match="recompute"):
            ContextReferenceCrps.from_config(
                evaluation, SimpleNamespace(**{**vars(data), **changed})
            )


def test_the_skill_scores_are_named_for_their_reference():
    reference = make_context_reference()

    skill = reference_skill(
        reference, [2, 4], np.array([[0.5, 1.0], [2.5, 3.0]]), [2], name=CONTEXT
    )

    # The averaged curve 1.5, 2 against the starts' 3, 4.
    assert skill.multistart == pytest.approx([0.5, 0.5])
    assert skill.scores == pytest.approx(
        {
            "multistart_context_crpss_mean": 0.5,
            "multistart_context_crpss_horizon": 2,
            "multistart_context_crpss_lead_2": 0.5,
        }
    )
