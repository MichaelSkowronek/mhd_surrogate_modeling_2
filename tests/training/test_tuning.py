import logging
import math
from types import SimpleNamespace

import pytest
from omegaconf import OmegaConf

import mlflow
from mhd_surrogate.training import run as run_module
from mhd_surrogate.training import tuning
from mhd_surrogate.training.tuning import (
    FINAL,
    METRIC,
    TRIAL_LOG,
    apply_overrides,
    close_stopped_runs,
    default_point,
    final_report,
    final_score_optuna,
    pick_finalists,
    recording_asha,
    run_trial,
    search_rule,
    search_space,
    setup_trial_logging,
    summary_rows,
    trial_name,
)
from mlflow import MlflowClient

# -- search space and overrides -------------------------------------------------


def test_search_space_builds_each_domain_type():
    from ray.tune.search.sample import Categorical, Float, Integer

    space = search_space(
        {
            "a.lr": {"type": "loguniform", "low": 1e-4, "high": 1e-2},
            "a.x": {"type": "uniform", "low": 0.0, "high": 1.0},
            "a.n": {"type": "randint", "low": 1, "high": 5},
            "a.c": {"type": "choice", "values": [16, 32]},
        }
    )

    assert isinstance(space["a.lr"], Float) and space["a.lr"].lower == 1e-4
    assert isinstance(space["a.x"], Float)
    assert isinstance(space["a.n"], Integer) and space["a.n"].upper == 5
    assert isinstance(space["a.c"], Categorical) and space["a.c"].categories == [16, 32]


def test_search_space_rejects_an_unknown_type():
    with pytest.raises(ValueError, match="unknown type 'normal'"):
        search_space({"a": {"type": "normal"}})


SPACE = {
    "model.training.learning_rate": {"type": "loguniform", "low": 1e-4, "high": 3e-3},
    "model.depth": {"type": "randint", "low": 3, "high": 5},
    "model.window": {"type": "choice", "values": [1, 2, 4]},
}


def test_default_point_takes_the_configs_values_of_the_searched_keys():
    config = {"model": {"window": 4, "depth": 4, "training": {"learning_rate": 1e-3}}}

    point = default_point(config, SPACE)

    assert point == {"model.training.learning_rate": 1e-3, "model.depth": 4, "model.window": 4}


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("window", 8),  # not one of the choices
        ("depth", 5),  # randint's high is exclusive
        ("learning_rate", 1e-2),  # above the float range
    ],
)
def test_default_point_rejects_a_default_outside_the_space(key, value):
    config = {"model": {"window": 4, "depth": 4, "training": {"learning_rate": 1e-3}}}
    section = config["model"]["training"] if key == "learning_rate" else config["model"]
    section[key] = value

    with pytest.raises(ValueError, match="outside the search space"):
        default_point(config, SPACE)


def test_default_point_accepts_the_float_ranges_upper_end():
    config = {"model": {"window": 4, "depth": 3, "training": {"learning_rate": 3e-3}}}

    assert default_point(config, SPACE)["model.training.learning_rate"] == 3e-3


@pytest.mark.parametrize(
    ("config", "key"), [({"model": {"depth": 4}}, "model.window"), ({"model": 1}, "model.depth")]
)
def test_default_point_rejects_a_key_the_config_lacks(config, key):
    with pytest.raises(KeyError, match="not a key"):
        default_point(config, {key: {"type": "choice", "values": [1]}})


def test_apply_overrides_sets_dotted_keys_on_a_copy():
    config = {"model": {"window": 4, "training": {"learning_rate": 1e-3}}, "seed": 1}

    out = apply_overrides(config, {"model.training.learning_rate": 3e-4, "seed": 2})

    assert out == {"model": {"window": 4, "training": {"learning_rate": 3e-4}}, "seed": 2}
    assert config["model"]["training"]["learning_rate"] == 1e-3


@pytest.mark.parametrize("key", ["model.windw", "modl.window", "model.window.x"])
def test_apply_overrides_rejects_keys_that_do_not_exist(key):
    with pytest.raises(KeyError):
        apply_overrides({"model": {"window": 4}}, {key: 1})


def test_trial_name_shows_the_sampled_values_compactly():
    name = trial_name("unet", {"model.window": 4, "model.training.learning_rate": 0.000123456})

    assert name == "unet model.window=4 model.training.learning_rate=0.000123"


def test_trial_logging_writes_project_debug_records_to_the_file(tmp_path):
    handler = setup_trial_logging(tmp_path / "trial" / TRIAL_LOG)
    try:
        logging.getLogger("mhd_surrogate.test").debug("epoch 1 done")
        handler.flush()
    finally:
        logging.getLogger("mhd_surrogate").removeHandler(handler)
        handler.close()

    assert "epoch 1 done" in (tmp_path / "trial" / TRIAL_LOG).read_text()


# -- the trial ------------------------------------------------------------------


@pytest.fixture
def uri(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)  # run_trial changes directory; restore it after
    uri = f"sqlite:///{tmp_path / 'mlruns.db'}"
    mlflow.set_tracking_uri(uri)
    mlflow.set_experiment("exp")
    return uri


def open_run(status=None, metrics=None):
    run = mlflow.start_run()
    mlflow.log_metrics(metrics or {})
    mlflow.end_run(status) if status else mlflow.end_run()
    return run.info.run_id


@pytest.fixture
def trial(tmp_path, uri, monkeypatch):
    """Runs a trial of `run_trial` with a faked training run, which reports
    `validations` (each its scores) and leaves a checkpoint, and a faked
    final scoring, `final`; returns what it trained with and reported."""
    from ray import tune

    run_id = open_run()

    def start(validations=({"best_selection_score": 3.0},), final=None):
        calls, reports = [], []
        monkeypatch.setattr(tune, "get_context", lambda: SimpleNamespace(get_trial_id=lambda: "t1"))
        monkeypatch.setattr(tune, "report", reports.append)

        def fake_run_training(cfg, output_dir, log_file, run_name, tags, on_validation):
            calls.append((cfg, output_dir, log_file, run_name, tags))
            for name in ("model", "training_state"):
                (output_dir / name).mkdir()
                (output_dir / name / "weights").write_text("w")
            for scores in validations:
                on_validation(scores, run_id)

        def fake_final_report(client, scored_run, rule, tracking_uri):
            assert (scored_run, rule, tracking_uri) == (run_id, "the rule", uri)
            return {METRIC: 9.0, FINAL: True, "crps": 0.3, "usable_fraction": 1.0, **(final or {})}

        monkeypatch.setattr(run_module, "run_training", fake_run_training)
        monkeypatch.setattr(tuning, "search_rule", lambda cfg: "the rule")
        monkeypatch.setattr(tuning, "final_report", fake_final_report)
        try:
            run_trial(
                {"model.window": 2},
                base_config={
                    "model": {"name": "unet", "window": 4},
                    "mlflow": {"tracking_uri": uri},
                },
                root=str(tmp_path),
                output_dir=str(tmp_path / "trials"),
                tags={"sweep": "s"},
            )
        finally:
            for handler in list(logging.getLogger("mhd_surrogate").handlers):
                if isinstance(handler, logging.FileHandler):
                    logging.getLogger("mhd_surrogate").removeHandler(handler)
                    handler.close()
        return calls, reports

    return SimpleNamespace(start=start, run_id=run_id, dir=tmp_path / "trials" / "t1")


def test_run_trial_reports_each_validation_and_last_its_final_scoring(trial):
    validations = [
        {"selection_score": 2.5, "best_selection_score": 2.5},
        {"selection_score": 1.0, "best_selection_score": 2.5},
    ]

    ((cfg, output_dir, log_file, run_name, tags),), reports = trial.start(
        validations, {"failures": ""}
    )

    assert cfg.model.window == 2
    assert output_dir == trial.dir
    assert log_file == output_dir / TRIAL_LOG
    assert run_name == "unet model.window=2"
    assert tags == {"sweep": "s", "trial_id": "t1"}
    ids = {"mlflow_run_id": trial.run_id, "trial_dir": str(output_dir)}
    assert reports == [
        {"selection_score": 2.5, "best_selection_score": 2.5, METRIC: 2.5, FINAL: False, **ids},
        {"selection_score": 1.0, "best_selection_score": 2.5, METRIC: 2.5, FINAL: False, **ids},
        {METRIC: 9.0, FINAL: True, "crps": 0.3, "usable_fraction": 1.0, "failures": "", **ids},
    ]


@pytest.mark.parametrize(
    ("failures", "tag"), [("", "passes"), ("a 1 over its limit 0", "fails: a 1 over its limit 0")]
)
def test_a_scored_trial_keeps_its_log_and_its_verdict_not_its_weights(uri, trial, failures, tag):
    trial.start(final={"failures": failures})

    assert [p.name for p in trial.dir.iterdir()] == [TRIAL_LOG]
    assert MlflowClient(uri).get_run(trial.run_id).data.tags["finalist_checks"] == tag


def test_a_trial_that_reports_no_validation_is_refused(trial):
    with pytest.raises(ValueError, match="unet reported no validation"):
        trial.start(validations=())


def test_a_search_needs_the_final_scoring():
    cfg = OmegaConf.create({"evaluation": {"final": False}})

    with pytest.raises(ValueError, match="evaluation.final=true"):
        search_rule(cfg)


def test_the_final_report_is_the_runs_scoring_judged_as_a_finalists_seed(uri, monkeypatch):
    run_id = open_run(metrics={"val.multistart_crps_mean": 0.3, "val.usable_rollout_fraction": 1.0})
    judgement = SimpleNamespace(score=5.0, usable_fraction=1.0, crps=0.3, failures=["a", "b"])
    rule = SimpleNamespace(
        settings="settings", judge_challenger=lambda c: judgement if c == "checkpoint" else None
    )

    def load(client, name, scored_run, settings, tracking_uri):
        assert (scored_run, settings, tracking_uri) == (run_id, "settings", uri)
        return "checkpoint", {}

    monkeypatch.setattr(tuning, "load_checkpoint", load)

    assert final_report(MlflowClient(uri), run_id, rule, uri) == {
        METRIC: 5.0,
        FINAL: True,
        "usable_fraction": 1.0,
        "crps": 0.3,
        "failures": "a; b",
    }


def test_a_network_whose_skill_is_nan_gets_the_worst_result_not_an_error(uri):
    run_id = open_run(metrics={"val.usable_rollout_fraction": 0.25})  # MLflow gets no NaN

    report = final_report(MlflowClient(uri), run_id, None, uri)

    assert report[METRIC] == -math.inf and report[FINAL] and math.isnan(report["crps"])
    assert report["usable_fraction"] == 0.25 and "NaN" in report["failures"]


# -- the searcher and the scheduler ---------------------------------------------


def test_recording_asha_records_the_trials_it_stops():
    from ray.tune.schedulers import TrialScheduler

    asha = recording_asha(
        metric="score", mode="max", time_attr="it", max_t=10, grace_period=1, reduction_factor=2
    )
    good, bad = SimpleNamespace(trial_id="good"), SimpleNamespace(trial_id="bad")
    for trial in (good, bad):
        asha.on_trial_add(None, trial)

    first = asha.on_trial_result(None, good, {"it": 1, "score": 1.0})
    second = asha.on_trial_result(None, bad, {"it": 1, "score": 0.0})

    assert (first, second) == (TrialScheduler.CONTINUE, TrialScheduler.STOP)
    assert asha.stopped == {"bad"}


def test_asha_compares_no_final_scoring_with_the_validations():
    """Early stopping can bring a trial's final scoring at a rung, where its
    score, weighted for other rollouts, would set the cutoff."""
    from ray.tune.schedulers import TrialScheduler

    asha = recording_asha(
        metric="score", mode="max", time_attr="it", max_t=10, grace_period=2, reduction_factor=2
    )
    early, later = SimpleNamespace(trial_id="early"), SimpleNamespace(trial_id="later")
    for trial in (early, later):
        asha.on_trial_add(None, trial)
    asha.on_trial_result(None, early, {"it": 1, "score": 1.0, FINAL: False})
    final = {"it": 2, "score": 100.0, FINAL: True}

    assert asha.on_trial_result(None, early, final) == TrialScheduler.CONTINUE
    asha.on_trial_complete(None, early, final)

    result = {"it": 2, "score": 1.0, FINAL: False}
    assert asha.on_trial_result(None, later, result) == TrialScheduler.CONTINUE
    asha.on_trial_complete(None, later, result)  # stopped as it trained: ASHA's as usual
    assert asha.stopped == set()


def test_optuna_learns_only_final_scorings_as_results():
    from optuna.trial import TrialState
    from ray import tune

    search = final_score_optuna(seed=0)
    search.set_search_properties(METRIC, "max", {"x": tune.uniform(0, 1)})
    for trial_id in ("scored", "stopped", "failed"):
        search.suggest(trial_id)
        report = {METRIC: 1.0, FINAL: False, "training_iteration": 1}
        search.on_trial_result(trial_id, report)
    search.on_trial_complete("scored", {METRIC: 5.0, FINAL: True, "training_iteration": 2})
    search.on_trial_complete("stopped", report)
    search.on_trial_complete("failed", error=True)

    trials = search._ot_study.trials
    assert [t.state for t in trials] == [TrialState.COMPLETE, TrialState.PRUNED, TrialState.FAIL]
    assert trials[0].value == 5.0


# -- after the search -----------------------------------------------------------


def result(metrics, error=None, config=None):
    return SimpleNamespace(metrics=metrics, error=error, config=config)


def test_close_stopped_runs_kills_only_unfinished_runs_of_trials_without_error(uri, tmp_path):
    finished = open_run()
    pruned = open_run("RUNNING")  # ASHA ended it mid-training
    out_of_time = open_run("RUNNING")  # running when the time budget ran out
    errored = open_run("FAILED")
    (tmp_path / "t2").mkdir()
    (tmp_path / "t2" / TRIAL_LOG).write_text("epoch 2\n")

    def trial(trial_id, run_id, **kwargs):
        dir_ = str(tmp_path / trial_id)
        return result({"trial_id": trial_id, "mlflow_run_id": run_id, "trial_dir": dir_}, **kwargs)

    results = [
        trial("t1", finished),
        trial("t2", pruned),
        trial("t3", out_of_time),
        trial("t4", errored, error="boom"),
        result({}),  # failed before its first validation
    ]

    closed = close_stopped_runs(results, uri, pruned_trials={"t2"})

    client = MlflowClient(uri)
    assert closed == {"pruned": [pruned], "time_budget": [out_of_time]}
    run = client.get_run(pruned)
    assert run.info.status == "KILLED"
    assert run.data.tags["pruned"] == "true" and "time_budget" not in run.data.tags
    assert TRIAL_LOG in [a.path for a in client.list_artifacts(pruned)]
    run = client.get_run(out_of_time)
    assert run.info.status == "KILLED"
    assert run.data.tags["time_budget"] == "true" and "pruned" not in run.data.tags
    assert client.get_run(finished).info.status == "FINISHED"
    assert client.get_run(errored).info.status == "FAILED"


def finished(run_id, score, crps=0.3, fraction=1.0, failures=""):
    """The last report of a trial that reached its final scoring after 30
    validations."""
    return {
        "training_iteration": 31,
        METRIC: score,
        FINAL: True,
        "crps": crps,
        "usable_fraction": fraction,
        "failures": failures,
        "mlflow_run_id": run_id,
    }


def training(run_id, score, validations):
    """The last report of a trial stopped while it trained."""
    return {
        "training_iteration": validations,
        METRIC: score,
        FINAL: False,
        "mlflow_run_id": run_id,
    }


def test_summary_rows_put_passing_trials_first_and_unscored_ones_last():
    results = [
        result({}, error="boom", config={"w": 1}),
        result(training("b", 99.0, 4), config={"w": 2}),  # its score is no result
        result(finished("c", 3.0, fraction=0.5, failures="too few usable"), config={"w": 3}),
        result(finished("d", 8.0, failures="too hot"), config={"w": 4}),
        result(finished("e", 7.0, crps=0.34), config={"w": 5}),
        result(finished("f", 7.5, crps=0.33), config={"w": 6}),
        result(finished("g", -math.inf, crps=math.nan, failures="NaN"), config={"w": 7}),
    ]

    rows = summary_rows(results, ["w"])

    assert [r["w"] for r in rows] == [6, 5, 4, 3, 7, 1, 2]
    assert rows[0] == {
        "w": 6,
        "validations": 30,
        "score": 7.5,
        "crps": 0.33,
        "usable_fraction": 1.0,
        "run_id": "f",
        "outcome": "passes",
    }
    assert rows[2]["outcome"] == "fails: too hot"
    assert rows[5]["outcome"] == "error"
    assert rows[6] == {
        "w": 2,
        "validations": 4,
        "score": None,
        "crps": None,
        "usable_fraction": None,
        "run_id": "b",
        "outcome": "unscored",
    }


def test_the_finalists_are_the_best_passing_trials_and_the_next_ones_wait():
    results = [result(finished(name, score)) for name, score in zip("abcde", (1, 5, 3, 2, 4))]
    results.append(result(finished("f", 9.0, failures="too hot")))
    rows = summary_rows(results, [])

    first, after = pick_finalists(rows, 3, 3)

    assert [r["run_id"] for r in first] == ["b", "e", "c"]
    assert [r["run_id"] for r in after] == ["d", "a"]  # only five pass
    assert pick_finalists(summary_rows(results[-1:], []), 3, 3) == ([], [])
