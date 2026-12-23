import logging
import math
from pathlib import Path
from types import SimpleNamespace

import pytest
from hydra import compose, initialize_config_dir
from mlflow.entities import LoggedModelOutput
from omegaconf import OmegaConf

import mhd_surrogate.utils.hydra_resolvers  # noqa: F401  (the configs' resolvers)
import mlflow
from mhd_surrogate.models.registry import build_model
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
    first_points,
    link_copies,
    pick_finalists,
    recording_asha,
    run_trial,
    search_rule,
    search_space,
    setup_trial_logging,
    share_codec,
    summary_rows,
    trial_name,
    trial_seed,
    trial_settings,
)
from mlflow import MlflowClient

CONFIGS = Path(__file__).resolve().parents[2] / "configs"

# -- search space and overrides -------------------------------------------------


def test_search_space_builds_each_domain_type():
    from ray.tune.search.sample import Categorical, Float, Integer

    space = search_space(
        {
            "a.lr": {"type": "loguniform", "low": 1e-4, "high": 1e-2},
            "a.x": {"type": "uniform", "low": 0.0, "high": 1.0},
            "a.n": {"type": "randint", "low": 1, "high": 5},
            "a.e": {"type": "lograndint", "low": 2, "high": 31},
            "a.c": {"type": "choice", "values": [16, 32]},
        }
    )

    assert isinstance(space["a.lr"], Float) and space["a.lr"].lower == 1e-4
    assert isinstance(space["a.x"], Float)
    assert isinstance(space["a.n"], Integer) and space["a.n"].upper == 5
    assert isinstance(space["a.e"], Integer) and space["a.e"].upper == 31
    draws = [space["a.e"].sample() for _ in range(500)]
    assert min(draws) >= 2 and max(draws) <= 30
    # Up to 7: half of a log scale's draws, a fifth of a linear one's.
    assert sum(n <= 7 for n in draws) > 150
    assert isinstance(space["a.c"], Categorical) and space["a.c"].categories == [16, 32]


def test_search_space_rejects_an_unknown_type():
    with pytest.raises(ValueError, match="unknown type 'normal'"):
        search_space({"a": {"type": "normal"}})


SPACE = {
    "model.training.learning_rate": {"type": "loguniform", "low": 1e-4, "high": 3e-3},
    "model.depth": {"type": "randint", "low": 3, "high": 5},
    "model.window": {"type": "choice", "values": [1, 2, 4]},
}


NAMED = {
    "network": {
        "type": "choice",
        "values": {
            "small": {"model.codec": "rank 8", "model.width": 16},
            "large": {"model.codec": "rank 32", "model.width": 64},
        },
    },
    "model.window": {"type": "choice", "values": [2, 4]},
}


def test_a_choice_between_named_settings_samples_names_and_sets_their_keys():
    assert search_space(NAMED)["network"].categories == ["small", "large"]
    assert trial_settings({"network": "large", "model.window": 2}, NAMED) == {
        "model.codec": "rank 32",
        "model.width": 64,
        "model.window": 2,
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


def test_default_point_excludes_a_log_integer_ranges_upper_end():
    space = {"model.epochs": {"type": "lograndint", "low": 2, "high": 31}}

    assert default_point({"model": {"epochs": 30}}, space) == {"model.epochs": 30}
    with pytest.raises(ValueError, match="outside the search space"):
        default_point({"model": {"epochs": 31}}, space)


def test_a_search_starts_from_the_defaults_and_then_its_start_points():
    config = {"model": {"window": 4}}
    space = {"model.window": {"type": "choice", "values": [2, 4, 8]}}
    search = {"space": space, "evaluate_defaults": True, "start_points": [{"model.window": 8}]}

    assert first_points(config, search) == [{"model.window": 4}, {"model.window": 8}]
    assert first_points(config, search | {"evaluate_defaults": False}) == [{"model.window": 8}]
    assert first_points(config, search | {"evaluate_defaults": False, "start_points": []}) == []


@pytest.mark.parametrize(
    ("point", "message"),
    [
        ({"network": "medium", "model.window": 2}, "network: 'medium' is outside"),
        ({"network": "small"}, "exactly the parameters"),
        ({"network": "small", "model.window": 2, "model.depth": 1}, "exactly the parameters"),
    ],
)
def test_a_start_point_the_search_cannot_evaluate_is_refused(point, message):
    with pytest.raises(ValueError, match=message):
        first_points({}, {"space": NAMED, "evaluate_defaults": False, "start_points": [point]})


def test_each_trial_trains_with_a_seed_of_its_own():
    seeds = [trial_seed(f"{n:08x}") for n in range(200)]

    assert trial_seed("db5b4d9f") == trial_seed("db5b4d9f")
    assert len(set(seeds)) > 195
    assert all(1000 <= seed < 2**31 for seed in seeds)  # never a finalist's 0-4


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
                {"network": "large", "model.window": 2},
                base_config={
                    "seed": 42,
                    "model": {"name": "unet", "codec": None, "width": 8, "window": 4, "seed": 42},
                    "mlflow": {"tracking_uri": uri},
                },
                space=NAMED,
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

    sampled = {"codec": "rank 32", "width": 64, "window": 2}
    assert cfg.seed == trial_seed("t1")
    assert cfg.model == {"name": "unet", **sampled, "seed": trial_seed("t1")}
    assert output_dir == trial.dir
    assert log_file == output_dir / TRIAL_LOG
    assert run_name == "unet network=large model.window=2"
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


def write(path, content):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content)
    return path


BASIS = b"codec basis " * 100_000  # 1.2 MB


def test_link_copies_links_the_large_files_with_the_same_name_and_bytes(tmp_path):
    original = write(tmp_path / "codec" / "pod.npz", BASIS)
    write(tmp_path / "codec" / "codec.json", b"{}")
    copy = write(tmp_path / "model" / "codec" / "pod.npz", BASIS)
    small = write(tmp_path / "model" / "codec" / "codec.json", b"{}")
    other = write(tmp_path / "other" / "pod.npz", BASIS[::-1])

    assert link_copies(tmp_path / "model", tmp_path / "codec") == len(BASIS)

    assert copy.samefile(original) and copy.read_bytes() == BASIS
    assert not small.samefile(tmp_path / "codec" / "codec.json")
    assert sorted(p.name for p in copy.parent.iterdir()) == ["codec.json", "pod.npz"]
    # A second time there is nothing left to link, and another codec isn't touched.
    assert link_copies(tmp_path / "model", tmp_path / "codec") == 0
    assert link_copies(tmp_path / "other", tmp_path / "codec") == 0
    assert other.read_bytes() == BASIS[::-1]
    # Deleting a checkpoint leaves the codec.
    copy.unlink()
    assert original.read_bytes() == BASIS


def log_model_files(client, name, run_id=None, **files):
    """A logged model holding `files` ({name: bytes}); an output of `run_id`."""
    experiment = client.get_experiment_by_name("exp").experiment_id
    model = client.create_logged_model(experiment, name=name)
    source = Path(f"{name}-files")
    for path, content in files.items():
        write(source / path, content)
    client.log_model_artifacts(model.model_id, str(source))
    if run_id is not None:
        client.log_outputs(run_id, [LoggedModelOutput(model.model_id, 0)])
    location = client.get_logged_model(model.model_id).artifact_location
    return model.model_id, Path(location.removeprefix("file://"))


def test_share_codec_stores_the_codec_of_a_runs_model_once(uri):
    client, run_id = MlflowClient(uri), open_run()
    codec, codec_dir = log_model_files(client, "pod", **{"codec/pod.npz": BASIS})
    _, model_dir = log_model_files(
        client, "flow", run_id, **{"model/codec/pod.npz": BASIS, "model/network.eqx": b"weights"}
    )

    share_codec(client, run_id, f"models:/{codec}")

    assert (model_dir / "model/codec/pod.npz").samefile(codec_dir / "codec/pod.npz")
    assert (model_dir / "model/network.eqx").read_bytes() == b"weights"


@pytest.mark.parametrize("codec", [None, "outputs/codec/model"])
def test_share_codec_leaves_a_model_without_a_logged_codec(uri, codec):
    client, run_id = MlflowClient(uri), open_run()
    _, model_dir = log_model_files(client, "flow", run_id, **{"model/codec/pod.npz": BASIS})

    share_codec(client, run_id, codec)

    assert (model_dir / "model/codec/pod.npz").stat().st_nlink == 1


def test_a_codec_that_cannot_be_shared_does_not_fail_the_trial(uri, monkeypatch, caplog):
    client, run_id = MlflowClient(uri), open_run()
    codec, _ = log_model_files(client, "pod", **{"codec/pod.npz": BASIS})
    _, model_dir = log_model_files(client, "flow", run_id, **{"model/codec/pod.npz": BASIS})

    def across_devices(*args):
        raise OSError("Invalid cross-device link")

    monkeypatch.setattr(Path, "hardlink_to", across_devices)
    with caplog.at_level(logging.WARNING, logger="mhd_surrogate"):
        share_codec(client, run_id, f"models:/{codec}")

    assert "wasn't shared" in caplog.text
    assert (model_dir / "model/codec/pod.npz").read_bytes() == BASIS

    caplog.clear()
    with caplog.at_level(logging.WARNING, logger="mhd_surrogate"):
        share_codec(client, run_id, "models:/m-deleted")

    assert "wasn't shared" in caplog.text


def test_share_codec_skips_a_store_on_another_machine(monkeypatch):
    remote = SimpleNamespace(artifact_location="mlflow-artifacts:/1/models/m-1/artifacts")
    client = SimpleNamespace(get_logged_model=lambda model_id: remote)
    monkeypatch.setattr(tuning, "run_models", lambda run_id: {"m-2"})

    share_codec(client, "run", "models:/m-1")  # nothing to link, and no error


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


# -- the search configs ----------------------------------------------------------


@pytest.mark.parametrize("name", sorted(p.stem for p in (CONFIGS / "search").glob("*.yaml")))
def test_every_value_a_search_config_can_propose_builds_its_model(name):
    """A search named as its model: a mistyped key or a value the model
    refuses would otherwise first show as the search's failed trials."""
    with initialize_config_dir(config_dir=str(CONFIGS), version_base=None):
        cfg = compose("tune", overrides=[f"search={name}", f"model={name}"])
    config, space = (OmegaConf.to_container(c, resolve=False) for c in (cfg, cfg.search.space))
    search_space(space)

    def ends(spec):
        if spec["type"] == "choice":
            return list(spec["values"])
        return [spec["low"], spec["high"] - spec["type"].endswith("randint")]

    points = [{key: value} for key, spec in space.items() for value in ends(spec)]
    points.append({key: ends(spec)[-1] for key, spec in space.items()})
    for point in points:
        # The searched keys without a default (a codec) take their first value.
        tried = {key: ends(spec)[0] for key, spec in space.items()} | point
        tried = apply_overrides(config, trial_settings(tried, space))
        build_model(OmegaConf.to_container(OmegaConf.create(tried).model))
    # The trials that come before the sampler's.
    search = OmegaConf.to_container(cfg.search)
    for point in first_points(config, search):
        tried = apply_overrides(config, trial_settings(point, space))
        build_model(OmegaConf.to_container(OmegaConf.create(tried).model))


def test_the_default_search_is_flow_matchings_and_picks_finalists():
    with initialize_config_dir(config_dir=str(CONFIGS), version_base=None):
        cfg = compose("tune")

    assert cfg.model.name == "latent_flow"
    assert cfg.search.pruning is None  # a search that prunes picks none
    assert cfg.evaluation.final  # a trial's result
    assert cfg.evaluation.member_batch > 1  # its network is never served
