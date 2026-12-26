"""The final evaluation of the frozen finalists, end to end on synthetic
datasets (src/mhd_surrogate/training/final_evaluation.py)."""

import json
import math
import shutil
import subprocess
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
import zarr
from hydra import compose, initialize_config_dir
from mlflow.entities import RunStatus
from mlflow.store.entities.paged_list import PagedList
from mlflow.utils.mlflow_tags import MLFLOW_GIT_COMMIT
from omegaconf import OmegaConf
from test_run import ROLLOUTS, ROOT, TRAIN, config, wave, workspace  # noqa: F401

import mlflow
from mhd_surrogate.evaluation.sensitivity import CRPS, FRACTION, SeedRule
from mhd_surrogate.training import final_evaluation
from mhd_surrogate.training.final_evaluation import (
    FINALISTS_TAG,
    TEST_SEED_OFFSET,
    Finalists,
    Located,
    Recipe,
    build_report,
    check_dataset,
    check_earlier_reads,
    check_references,
    check_reproduced,
    finalists_digest,
    render,
    run_final_evaluation,
    save_forecasts,
    seed_median,
)
from mhd_surrogate.training.run import run_training
from mlflow import MlflowClient

DATA = {"train_datasets": ["a", "b"], "val_dataset": "v", "test_dataset": "t"}


def finalists(frozen=True, replaced="dmd", passed=(0, 1, 3)):
    return Finalists(
        (Recipe("dmd", ("r",), (0,)), Recipe("flow", ("r0", "r1", "r2", "r3"), passed)),
        ("flow", 1),
        replaced,
        frozen,
    )


@pytest.fixture
def committed(monkeypatch):
    monkeypatch.setattr(final_evaluation, "uncommitted_changes", lambda: "")


def test_the_finalists_must_name_a_served_seed_that_passed_and_another_replaced_model():
    with pytest.raises(ValueError, match="flow/seed 1 isn't a seed that passed"):
        finalists(passed=(0, 3))
    with pytest.raises(ValueError, match=r"passed \[4\] aren't seeds"):
        finalists(passed=(1, 4))
    with pytest.raises(ValueError, match="isn't another finalist"):
        finalists(replaced="flow")
    with pytest.raises(ValueError, match="no checkpoint that passed"):
        Finalists((Recipe("a", ("r",), (0,)), Recipe("b", ("s",), ())), ("a", 0), "b", True)
    with pytest.raises(ValueError, match="distinct names"):
        Finalists((Recipe("a", ("r",), (0,)),) * 2, ("a", 0), None, True)
    with pytest.raises(ValueError, match="distinct runs"):
        Recipe("a", ("r", "r"), (0,))


def test_frozen_recipes_have_the_checkpoints_the_seed_rule_calls_for():
    finalists().check_seeds(SeedRule(count=4, min_passing=3))  # 1 and 4 checkpoints

    with pytest.raises(ValueError, match=r"flow has 4 checkpoints, not \(1, 5\)"):
        finalists().check_seeds(SeedRule(count=5, min_passing=3))


def test_the_test_dataset_is_read_for_frozen_finalists_by_committed_code_and_once(
    tmp_path, monkeypatch
):
    changes = []
    monkeypatch.setattr(final_evaluation, "uncommitted_changes", lambda: "\n".join(changes))
    check_dataset("t", DATA, finalists(), tmp_path)

    with pytest.raises(ValueError, match="aren't frozen"):
        check_dataset("t", DATA, finalists(frozen=False), tmp_path)
    changes.append(" M src/x.py")
    with pytest.raises(ValueError, match="commit everything first:\n M src/x.py"):
        check_dataset("t", DATA, finalists(), tmp_path)
    changes.clear()
    (tmp_path / "report.json").write_text("{}")
    with pytest.raises(ValueError, match="has its report already"):
        check_dataset("t", DATA, finalists(), tmp_path)


def test_a_stand_in_is_a_validation_or_training_dataset_whatever_the_state(tmp_path):
    (tmp_path / "report.json").write_text("{}")
    for name in ("v", "a"):
        check_dataset(name, DATA, finalists(frozen=False), tmp_path)

    with pytest.raises(ValueError, match="not a validation or training dataset"):
        check_dataset("x", DATA, finalists(), tmp_path)


@pytest.mark.skipif(shutil.which("git") is None, reason="the image has no git")
def test_git_status_is_what_says_everything_is_committed(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    subprocess.run(["git", "init", "-q"], check=True)
    assert final_evaluation.uncommitted_changes() == ""

    (tmp_path / "new.py").write_text("")
    assert final_evaluation.uncommitted_changes() == "?? new.py"


def test_without_git_the_test_dataset_isnt_read(monkeypatch):
    monkeypatch.setenv("PATH", "")

    with pytest.raises(ValueError, match="read from a git checkout"):
        final_evaluation.uncommitted_changes()


def test_the_finalists_hash_is_their_content_not_the_files_layout():
    group = {
        "frozen": True,
        "recipes": {"dmd": {"runs": ["r"], "passed": [0]}, "flow": {"runs": ["s"], "passed": [0]}},
        "served": {"recipe": "flow", "seed": 0},
        "replaced": "dmd",
    }
    reordered = {
        "replaced": "dmd",
        "served": {"seed": 0, "recipe": "flow"},
        "recipes": {"flow": {"passed": [0], "runs": ["s"]}, "dmd": {"passed": [0], "runs": ["r"]}},
        "frozen": True,
    }
    digest = finalists_digest(OmegaConf.create(group))
    assert finalists_digest(OmegaConf.create(reordered)) == digest

    group["recipes"]["flow"]["runs"] = ["t"]
    assert finalists_digest(OmegaConf.create(group)) != digest


def earlier_read(client, experiment, status, dataset="t", digest=None):
    """A final evaluation's parent run as `run_final_evaluation` leaves it:
    tagged with the finalists' hash if it got as far as opening the data."""
    tags = {"stage": "final_evaluation", "evaluated_dataset": dataset, MLFLOW_GIT_COMMIT: "c0ffee"}
    run = client.create_run(experiment, tags=tags | ({FINALISTS_TAG: digest} if digest else {}))
    if status != "RUNNING":  # a killed process leaves it running
        client.set_terminated(run.info.run_id, status)
    return run.info.run_id


def test_a_test_read_that_stopped_is_repeated_with_the_same_finalists_only(tmp_path):
    client = MlflowClient(f"sqlite:///{tmp_path / 'mlruns.db'}")
    experiment = client.create_experiment("e")
    check_earlier_reads(client, "t", "a")  # the first read

    earlier_read(client, experiment, "FAILED")  # stopped before opening the data
    earlier_read(client, experiment, "FAILED", digest="a")
    earlier_read(client, experiment, "RUNNING", digest="a")
    earlier_read(client, experiment, "FINISHED", dataset="v", digest="b")  # a stand-in
    check_earlier_reads(client, "t", "a")

    with pytest.raises(ValueError, match=r"run \w+ \(commit c0ffee\) opened it for other"):
        check_earlier_reads(client, "t", "b")
    finished = earlier_read(client, experiment, "FINISHED", digest="a")
    with pytest.raises(ValueError, match=f"run {finished} read it already"):
        check_earlier_reads(client, "t", "a")


def test_a_deleted_test_read_still_counts(tmp_path):
    client = MlflowClient(f"sqlite:///{tmp_path / 'mlruns.db'}")
    experiment = client.create_experiment("smoke")
    client.delete_run(earlier_read(client, experiment, "FAILED", digest="a"))
    with pytest.raises(ValueError, match="opened it for other finalists"):
        check_earlier_reads(client, "t", "b")
    client.delete_run(earlier_read(client, experiment, "FINISHED", digest="b"))
    with pytest.raises(ValueError, match="read it already"):
        check_earlier_reads(client, "t", "b")

    client.delete_experiment(experiment)
    with pytest.raises(ValueError, match="read it already"):
        check_earlier_reads(client, "t", "b")


def test_every_page_of_a_search_counts():
    pages = {None: PagedList([1, 2], "next"), "next": PagedList([3], None)}

    assert final_evaluation._all_pages(pages.__getitem__) == [1, 2, 3]


def test_an_undefined_score_is_the_worst_of_its_seeds():
    nan = math.nan
    assert seed_median("rollout_energy_rel_error", [0.1, nan, 0.3]) == 0.3
    assert seed_median("multistart_crpss_mean", [0.1, nan, 0.3]) == 0.1
    assert math.isnan(seed_median("multistart_crpss_mean", [0.1, nan, nan]))


RULE = SimpleNamespace(settings=SimpleNamespace(usable_threshold=0.8, crps_margin=0.005))


def located(name, seed, passed, fraction, crps):
    recipe = name.partition("/")[0]
    validation = {FRACTION: fraction, CRPS: crps}
    logged = {f"val.{key}": value for key, value in validation.items()}
    return Located(name, recipe, seed, passed, f"run-{name}", "m", None, "sha", validation, logged)


CHECKPOINTS = [
    located("dmd", 0, True, 1.0, 0.47),
    located("flow/seed 0", 0, True, 0.98, 0.34),
    located("flow/seed 1", 1, True, 1.0, 0.33),
    located("flow/seed 2", 2, False, 0.2, 0.32),
    located("flow/seed 3", 3, True, 0.9, 0.35),
]


def scored(dmd=0.46, served=0.9):
    values = [(1.0, dmd), (0.7, 0.40), (served, 0.42), (0.1, 0.30), (0.95, math.nan)]
    return {
        c.name: {FRACTION: fraction, CRPS: crps, "multistart_crpss_mean": 1 - crps}
        for c, (fraction, crps) in zip(CHECKPOINTS, values, strict=True)
    }


def test_the_report_counts_usable_seeds_and_takes_medians_over_all_and_over_those_that_passed():
    report = build_report(finalists(), CHECKPOINTS, scored(), RULE, "t", True)

    flow = report["recipes"]["flow"]
    assert (flow["checkpoints"], flow["passed_on_validation"]) == (4, 3)
    assert (flow["usable_on_validation"], flow["usable"]) == (3, 2)
    # All four seeds, then those that passed on validation: 0, 1 and 3, whose
    # undefined CRPS counts as the worst.
    assert flow["medians"][CRPS] == {
        "validation": pytest.approx(0.335),
        "scored": pytest.approx(0.41),
    }
    assert flow["medians_of_passed"][CRPS] == {"validation": 0.34, "scored": 0.42}
    seed = report["checkpoints"]["flow/seed 2"]
    assert not seed["passed_on_validation"] and seed["run"] == "run-flow/seed 2"
    assert seed["scores"][FRACTION] == {"validation": 0.2, "scored": 0.1}
    assert math.isnan(seed["scores"]["multistart_crpss_mean"]["validation"])  # not logged


@pytest.mark.parametrize(
    ("dmd", "served", "holds"),
    [
        (0.46, 0.9, [True, True]),
        (0.46, 0.79, [False, True]),  # 0.42 over the seeds that passed
        (0.424, 0.8, [True, False]),  # below the model it replaced, within the margin
        (math.nan, 0.8, [True, False]),  # nothing to beat is no lead
    ],
)
def test_the_verdicts_are_the_served_checkpoints_rollouts_and_its_recipes_lead(dmd, served, holds):
    report = build_report(finalists(), CHECKPOINTS, scored(dmd, served), RULE, "t", True)

    assert [v["holds"] for v in report["verdicts"]] == holds
    assert report["verdicts"][0]["value"] == served


def test_without_a_replaced_model_there_is_one_question():
    report = build_report(finalists(replaced=None), CHECKPOINTS, scored(), RULE, "t", True)

    assert len(report["verdicts"]) == 1


def test_the_tables_show_every_recipe_and_checkpoint_as_validation_and_test():
    text = render(build_report(finalists(), CHECKPOINTS, scored(served=0.5), RULE, "t", True))

    assert "- **Fails**: share of the served checkpoint's pooled rollouts usable" in text
    assert "- Holds: its recipe's mean CRPS below dmd's by more than 0.005: 0.04." in text
    assert "| flow | 3 / 1 of 4 | 3 | 0.34 / 0.42 |" in text
    assert "| mean CRPS | 0.47 / 0.46 | 0.335 / 0.41 |" in text
    assert "| flow/seed 1 (served) | yes | 1 / 0.5 | 0.33 / 0.42 |" in text
    assert "| flow/seed 2 | no | 0.2 / 0.1 | 0.32 / 0.3 |" in text
    assert "stand-in" not in text and "the exploratory analysis read it" in text


class Echo:
    """A model whose forecast is its seed (a stochastic one) or -1."""

    window = 1

    def __init__(self, name, stochastic):
        self.name, self.stochastic = name, stochastic

    def predict(self, context, n_steps, seed=-1):
        return np.full((n_steps, *context.shape[1:]), seed, dtype=np.float32)


def test_the_served_and_the_replaced_models_forecasts_are_saved_with_the_truth(
    tmp_path, monkeypatch
):
    series = np.random.default_rng(0).normal(size=(12, 2, 3, 4)).astype(np.float32)
    cfg = OmegaConf.create(
        {"data": {"context_steps": 4}, "evaluation": {"rollouts": {"members": 2}}}
    )
    checkpoints = [replace(c, path=c.recipe) for c in CHECKPOINTS]
    monkeypatch.setattr(
        final_evaluation, "load_model", lambda path: Echo(f"a {path}", stochastic=path == "flow")
    )

    save_forecasts(checkpoints, finalists(), series, cfg, 100, tmp_path / "forecasts.zarr")

    saved = zarr.open_group(store=str(tmp_path / "forecasts.zarr"), mode="r")
    np.testing.assert_allclose(saved["truth"][:], series[4:], rtol=1e-3, atol=1e-6)
    # Of the flow's four seeds the served one alone, its first members' seeds shifted.
    assert saved.attrs["forecasts"] == [
        {"array": "dmd_0", "model": "a dmd", "member": 0},
        {"array": "flow_0", "model": "a flow", "member": 0},
        {"array": "flow_1", "model": "a flow", "member": 1},
    ]
    assert [np.unique(saved[name]).tolist() for name in ("dmd_0", "flow_0", "flow_1")] == [
        [-1],
        [100],
        [101],
    ]
    assert saved["flow_1"].shape == saved["truth"].shape


def test_a_stand_in_must_reproduce_the_logged_scores():
    again = {c.name: {**c.validation, "new_score": 1.0} for c in CHECKPOINTS}
    check_reproduced(CHECKPOINTS, again, "val")

    again["flow/seed 2"][CRPS] *= 1 + 1e-5
    with pytest.raises(ValueError, match="1 of 10 logged scores .* flow/seed 2 multistart_crps"):
        check_reproduced(CHECKPOINTS, again, "val")
    with pytest.raises(ValueError, match="0 of 0 logged"):
        check_reproduced(CHECKPOINTS, again, "train.a")


def test_a_stand_ins_references_must_be_the_pipelines():
    check_references({"crpss": 1, "context_crpss": 2}, {"crpss": 1, "context_crpss": 2})

    with pytest.raises(ValueError, match="the context_crpss references"):
        check_references({"crpss": 1, "context_crpss": 2}, {"crpss": 1, "context_crpss": 3})


# End to end: the baselines, trained and scored on validation by run_training,
# then scored again here.


# Persistence repeats one frame, which is far from the waves' mean: a band
# wide enough for both baselines to be usable.
BAND = "evaluation.drift_band.max_offset=1000"


@pytest.fixture
def scored_runs(workspace):  # noqa: F811
    """The workspace with the test dataset `t`, shorter than validation, and
    the runs that scored persistence and the mean field."""
    store = zarr.open_group(store=str(workspace / "data.zarr"), mode="a")
    store.create_array("t", data=wave(206, 3.0))
    runs = {}
    for model in ("persistence", "mean_field"):
        run_training(config(workspace, f"model={model}", BAND), workspace / model, None, model)
        runs[model] = mlflow.last_active_run().info.run_id
    return workspace, runs


def final_config(scored_runs, dataset, frozen=False, **changes):
    space, runs = scored_runs
    training = config(space, BAND)
    with initialize_config_dir(config_dir=str(ROOT / "configs"), version_base=None):
        cfg = compose("evaluate_finalists")
    for group in ("data", "normalization", "mlflow", "evaluation"):
        cfg[group] = training[group]
    cfg.data.test_dataset = "t"
    cfg.jax = {"compilation_cache_dir": None, "deterministic_ops": False}
    cfg.scored_dataset = dataset
    cfg.report_dir = str(space / "report")
    OmegaConf.set_struct(cfg, False)
    cfg.finalists = {
        "frozen": frozen,
        "recipes": {name: {"runs": [run], "passed": [0]} for name, run in runs.items()},
        "served": {"recipe": "persistence", "seed": 0},
        "replaced": "mean_field",
        **changes,
    }
    return cfg


def children(space):
    client = MlflowClient(f"sqlite:///{space / 'mlruns.db'}")
    experiment = client.get_experiment_by_name("test").experiment_id
    runs = client.search_runs([experiment])
    return client, [r for r in runs if "mlflow.parentRunId" in r.data.tags]


def test_a_dry_run_on_validation_reproduces_every_score_and_links_none(scored_runs):
    space, _ = scored_runs
    before = len(MlflowClient(f"sqlite:///{space / 'mlruns.db'}").search_logged_models(["1"]))

    report = run_final_evaluation(final_config(scored_runs, "v"), space / "out", None)

    assert not report["test"] and not (space / "report").exists()
    for checkpoint in report["checkpoints"].values():
        for key, both in checkpoint["scores"].items():
            if not math.isnan(both["validation"]):
                assert both["scored"] == pytest.approx(both["validation"], rel=1e-6, abs=1e-9)
    text = (space / "out" / "report.md").read_text()
    assert "a stand-in for the test dataset" in text and "own noise" not in text
    client, runs = children(space)
    assert {r.info.run_name for r in runs} == {"persistence on v", "mean_field on v"}
    assert all("standin.v.multistart_crps_mean" in r.data.metrics for r in runs)
    models = client.search_logged_models(["1"])
    assert len(models) == before
    assert not any(m.key.startswith("standin") for model in models for m in model.metrics)


def drawn_seeds(space, prefix):
    """Each scored checkpoint's seeds per start, as its run recorded them."""
    return [
        mlflow.artifacts.load_dict(f"{run.info.artifact_uri}/multistart/{prefix}.json")["seeds"]
        for run in children(space)[1]
    ]


def test_a_stand_in_can_draw_the_test_datasets_seeds(scored_runs, monkeypatch):
    space, runs = scored_runs
    cfg = final_config(scored_runs, "v")
    cfg.test_seeds = True
    monkeypatch.setattr(final_evaluation, "is_stochastic", lambda model: model.name == "mean_field")
    client = MlflowClient(f"sqlite:///{space / 'mlruns.db'}")
    client.log_metric(runs["mean_field"], f"val.{CRPS}", 9.0)  # other seeds, another score

    report = run_final_evaluation(cfg, space / "out", None)

    assert report["seed_offset"] == TEST_SEED_OFFSET
    starts = report["checkpoints"]["persistence"]["scores"]["multistart_starts"]["scored"]
    expected = [[TEST_SEED_OFFSET + 1000 * k] for k in range(int(starts))]
    assert drawn_seeds(space, "standin.v") == [expected] * 2
    # A deterministic finalist's scores don't depend on the seeds.
    client.log_metric(runs["persistence"], f"val.{CRPS}", 9.0)
    with pytest.raises(ValueError, match="logged scores not reproduced: persistence"):
        run_final_evaluation(cfg, space / "out", None)


def test_a_training_stand_in_is_scored_against_the_other_training_datasets(
    scored_runs, monkeypatch
):
    space, _ = scored_runs
    built = []
    original = final_evaluation.reference_crps
    monkeypatch.setattr(
        final_evaluation,
        "reference_crps",
        lambda *args: built.append(original(*args)) or built[-1],
    )

    report = run_final_evaluation(final_config(scored_runs, "a"), space / "out", None)

    assert built[0].source_datasets == ["b"]
    scores = report["checkpoints"]["persistence"]["scores"]
    assert scores["rollouts"]["scored"] == 10  # rolled out, as training runs don't on it


def test_the_test_dataset_gets_its_report_once_with_its_scores_linked(scored_runs, committed):
    space, _ = scored_runs
    cfg = final_config(scored_runs, "t", frozen=True)

    report = run_final_evaluation(cfg, space / "out", None)

    assert report["test"] and report["dataset"] == "t"
    # Never validation's noise, without a setting to forget.
    assert drawn_seeds(space, "test") == [[[TEST_SEED_OFFSET + 1000 * k] for k in range(10)]] * 2
    assert "draw their own noise" in (space / "report" / "report.md").read_text()
    # The fields for its pictures are kept: persistence repeats the context's last frame.
    fields = zarr.open_group(store=str(space / "out" / "forecasts.zarr"), mode="r")
    assert fields["truth"].shape[0] == 202
    np.testing.assert_allclose(fields["persistence_0"][-1], wave(206, 3.0)[3], rtol=1e-3, atol=1e-6)
    written = json.loads((space / "report" / "report.json").read_text())
    assert written["served"] == "persistence" and len(written["verdicts"]) == 2
    # 206 frames, 4 of context, 20 leads, every 20 frames: starts 4 to 184.
    assert written["checkpoints"]["persistence"]["scores"]["multistart_starts"]["scored"] == 10
    client, runs = children(space)
    assert all("test.multistart_crps_mean" in r.data.metrics for r in runs)
    linked = {m.key for model in client.search_logged_models(["1"]) for m in model.metrics}
    assert "test.multistart_crps_mean" in linked
    with pytest.raises(ValueError, match="has its report already"):
        run_final_evaluation(cfg, space / "out", None)


def test_the_test_dataset_is_refused_before_any_run_starts(scored_runs, committed):
    space, _ = scored_runs
    with pytest.raises(ValueError, match="aren't frozen"):
        run_final_evaluation(final_config(scored_runs, "t"), space / "out", None)

    assert children(space)[1] == []


def reads(space):
    client = MlflowClient(f"sqlite:///{space / 'mlruns.db'}")
    experiment = client.get_experiment_by_name("test").experiment_id
    return client.search_runs([experiment], "tags.evaluated_dataset = 't'")


def test_a_read_that_stopped_is_repeated_with_its_finalists_and_a_finished_one_never(
    scored_runs, committed, monkeypatch
):
    space, _ = scored_runs
    cfg = final_config(scored_runs, "t", frozen=True)
    score = final_evaluation.score_dataset

    def out_of_memory(*args):
        raise MemoryError("out of memory")

    monkeypatch.setattr(final_evaluation, "score_dataset", out_of_memory)
    with pytest.raises(MemoryError):
        run_final_evaluation(cfg, space / "out", None)
    (stopped,) = reads(space)
    assert stopped.data.tags[FINALISTS_TAG] == finalists_digest(cfg.finalists)
    other = final_config(scored_runs, "t", frozen=True, replaced=None)
    with pytest.raises(ValueError, match="opened it for other finalists"):
        run_final_evaluation(other, space / "out", None)
    assert len(reads(space)) == 1  # refused before its run started

    monkeypatch.setattr(final_evaluation, "score_dataset", score)
    run_final_evaluation(cfg, space / "out", None)
    (space / "report" / "report.json").unlink()  # as in a fresh clone
    with pytest.raises(ValueError, match="read it already"):
        run_final_evaluation(cfg, space / "out", None)


def test_a_changed_or_pruned_checkpoint_is_found_before_the_data_is_read(
    scored_runs, committed, monkeypatch
):
    space, runs = scored_runs
    monkeypatch.setattr(final_evaluation, "open_data", lambda cfg: pytest.fail("data read"))
    cfg = final_config(scored_runs, "t", frozen=True)
    client = MlflowClient(f"sqlite:///{space / 'mlruns.db'}")
    experiment = client.get_experiment_by_name("test").experiment_id
    (model,) = [
        m
        for m in client.search_logged_models([experiment])
        if m.source_run_id == runs["mean_field"]
    ]
    files = mlflow.artifacts.download_artifacts(artifact_uri=model.artifact_location)
    meta = final_evaluation.checkpoint_path(files) / "model.json"
    meta.write_text(meta.read_text() + "\n")
    with pytest.raises(ValueError, match="isn't the checkpoint run"):
        run_final_evaluation(cfg, space / "out", None)

    client.delete_logged_model(model.model_id)
    with pytest.raises(ValueError, match="is in no logged model"):
        run_final_evaluation(cfg, space / "out", None)
    failed = [
        r
        for r in client.search_runs([experiment])
        if r.data.tags.get("stage") == "final_evaluation"
    ]
    assert [r.info.status for r in failed] == [RunStatus.to_string(RunStatus.FAILED)] * 2
    # Stopped before opening the data: the finalists can still be corrected.
    assert not any(FINALISTS_TAG in r.data.tags for r in failed)
    check_earlier_reads(client, "t", "other finalists")


def test_a_seed_that_isnt_usable_on_validation_cant_have_passed(scored_runs):
    space, _ = scored_runs
    cfg = final_config(scored_runs, "v")
    cfg.evaluation.usable_threshold = 1.0
    cfg.evaluation.gate.min_scores.usable_rollout_fraction = 1.0
    client = MlflowClient(f"sqlite:///{space / 'mlruns.db'}")
    for run_id in scored_runs[1].values():
        client.log_metric(run_id, "val.usable_rollout_fraction", 0.9)

    with pytest.raises(ValueError, match="persistence can't have passed"):
        run_final_evaluation(cfg, space / "out", None)
