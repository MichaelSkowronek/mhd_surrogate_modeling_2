"""run_training end to end on a tiny synthetic zarr store: the same code path
as `scripts/training/train.py` and every Ray Tune trial."""

import json
import shutil
from pathlib import Path

import numpy as np
import pytest
import zarr
from hydra import compose, initialize_config_dir

import mhd_surrogate.utils.hydra_resolvers  # noqa: F401
import mlflow
from mhd_surrogate.data.climatology import climatology_from_series, record_series
from mhd_surrogate.data.grid import grid_spacing
from mhd_surrogate.data.normalization import NormalizationStats, compute_normalization_stats
from mhd_surrogate.evaluation.protocol import skill_starts
from mhd_surrogate.evaluation.reference import (
    context_reference_crps,
    read_members,
    reference_crps,
)
from mhd_surrogate.training import startup
from mhd_surrogate.training.export import checkpoint_digest
from mhd_surrogate.training.run import ValidationMonitor, run_training
from mhd_surrogate.training.scoring import run_evaluation
from mlflow import MlflowClient

ROOT = Path(__file__).resolve().parents[2]
SHAPE = (2, 8, 6)
TRAIN = ["a", "b"]
# The drift band's windows (steps, stride, block) and the rollouts: as
# short as the time spectra's 200-step Welch segments allow.
BAND_WINDOW = (200, 10, 20)
ROLLOUTS = [
    "evaluation.drift_band.window_steps=200",
    "evaluation.drift_band.stride=10",
    "evaluation.drift_band.block_steps=20",
    "evaluation.drift_band.slow_from=0",
    "evaluation.rollouts.steps=200",
    "evaluation.rollouts.monitor_starts=[0,20]",
]


def wave(n, phase):
    t = np.arange(n)[:, None, None]
    x = np.arange(SHAPE[1])[None, :, None]
    y = np.sin(np.pi * np.arange(SHAPE[2]) / (SHAPE[2] - 1))[None, None, :]
    u = np.sin(0.5 * (x - t) + phase) * y
    return np.stack([1.0 + u, 0.5 * np.cos(0.5 * (x - t) + phase) * y], axis=1).astype(np.float32)


@pytest.fixture
def workspace(tmp_path, monkeypatch):
    """A repo-like working directory: zarr store, stats, grid config and a
    tracking store, with the data version stubbed (no dvc.lock pins here)."""
    monkeypatch.chdir(tmp_path)
    store = zarr.open_group(store=str(tmp_path / "data.zarr"), mode="w")
    store.attrs["channel_names"] = ["u_x", "u_y"]
    series = {"a": wave(210, 0.0), "b": wave(210, 1.0), "v": wave(210, 2.0)}
    for name, frames in series.items():
        store.create_array(name, data=frames)
    stats = compute_normalization_stats({k: series[k] for k in TRAIN}, ["u_x", "u_y"])
    stats.save(tmp_path / "stats.json")
    dx, dy = grid_spacing(*SHAPE[1:], ROOT / "configs" / "analysis" / "grid.yaml")
    climatology = climatology_from_series(
        {k: record_series(series[k], dx, dy) for k in TRAIN}, ["u_x", "u_y"], *BAND_WINDOW
    )
    climatology.save(tmp_path / "climatology.json")
    scale = stats.effective_std("per_channel")
    members = read_members([series[k] for k in TRAIN], 10, scale)
    reference = reference_crps(members, series["v"], "v", 4, scale, 10, TRAIN)
    reference.save(tmp_path / "reference.json")
    # The multi-start starts of the configs' 4 frames of context and 20 leads.
    starts = skill_starts(len(series["v"]), 4, 20, 20)
    context = context_reference_crps(series["v"], "v", 4, starts, scale)
    context.save(tmp_path / "context_reference.json")
    (tmp_path / "configs" / "analysis").mkdir(parents=True)
    shutil.copy(ROOT / "configs" / "analysis" / "grid.yaml", tmp_path / "configs" / "analysis")
    (tmp_path / "dvc.lock").write_text("schema: '2.0'\n")
    monkeypatch.setattr(startup, "data_provenance", lambda: {"raw": "stub"})
    return tmp_path


def config(workspace, *overrides):
    with initialize_config_dir(config_dir=str(ROOT / "configs"), version_base=None):
        return compose(
            "config",
            overrides=[
                f"data.zarr_store={workspace / 'data.zarr'}",
                f"data.train_datasets={TRAIN}",
                "data.val_dataset=v",
                "data.test_dataset=never_opened",
                "data.context_steps=4",
                f"normalization.stats_path={workspace / 'stats.json'}",
                f"mlflow.tracking_uri=sqlite:///{workspace / 'mlruns.db'}",
                "mlflow.experiment_name=test",
                "evaluation.train_datasets=[a]",
                "evaluation.report_leads=[1,2]",
                "evaluation.multistart.leads=20",
                "jax.compilation_cache_dir=null",
                f"evaluation.drift_band.climatology={workspace / 'climatology.json'}",
                f"evaluation.reference.path={workspace / 'reference.json'}",
                f"evaluation.context_reference.path={workspace / 'context_reference.json'}",
                *ROLLOUTS,
                *overrides,
            ],
        )


UNET = [
    "model=unet",
    "model.window=2",
    "model.base_channels=4",
    "model.depth=1",
    "model.compute_dtype=float32",
    "model.training.max_epochs=2",
    "model.training.batch_size=4",
    "model.training.samples_per_epoch=16",
    "model.training.prefetch=0",
]


def only_run(workspace):
    client = MlflowClient(f"sqlite:///{workspace / 'mlruns.db'}")
    (run,) = client.search_runs([mlflow.get_experiment_by_name("test").experiment_id])
    return run, client


def test_a_closed_form_model_is_fitted_scored_and_tracked(workspace):
    scores = run_training(
        config(workspace, "model=persistence"), workspace / "out", None, "persistence"
    )

    assert set(scores) == {"val", "train.a"}
    assert scores["val"]["rmse_lead_1"] > 0
    run, client = only_run(workspace)
    assert run.info.run_name == "persistence"
    assert run.data.params["data_version.raw"] == "stub"
    assert "val.crps_skill_horizon" in run.data.metrics
    assert run.data.metrics["n_parameters"] == 0
    assert not (workspace / "out" / "training_state").exists()
    assert (workspace / "out" / "model" / "model.json").exists()
    # The multi-start skill: its scores, the averaged curve and, as an
    # artifact, every start's curve (210 frames, 4 of context, 20 leads,
    # every 20 frames: starts 4 to 184).
    assert scores["val"]["multistart_starts"] == 10
    curve = client.get_metric_history(run.info.run_id, "val.multistart_crps")
    assert [m.step for m in curve] == list(range(1, 21))
    starts = mlflow.artifacts.load_dict(f"{run.info.artifact_uri}/multistart/val.json")
    assert starts["starts"] == list(range(4, 185, 20)) and starts["members"] == 1
    assert np.mean(starts["crps"], axis=0) == pytest.approx([m.value for m in curve])
    assert mlflow.artifacts.load_dict(f"{run.info.artifact_uri}/multistart/train.a.json")


def test_deterministic_ops_are_enabled_before_the_run_when_configured(workspace, monkeypatch):
    calls = []
    monkeypatch.setattr(startup, "enable_deterministic_ops", lambda: calls.append(1))

    run_training(config(workspace, "model=persistence"), workspace / "a", None, "p")
    assert calls == []
    run_training(
        config(workspace, "model=persistence", "jax.deterministic_ops=true"),
        workspace / "b",
        None,
        "p",
    )
    assert calls == [1]


def test_an_iterative_model_reports_every_validation_and_records_its_run(workspace):
    reported = []

    scores = run_training(
        config(workspace, *UNET),
        workspace / "out",
        None,
        "unet",
        tags={"sweep": "s1"},
        on_validation=lambda scores, run_id: reported.append((scores, run_id)),
    )

    run, client = only_run(workspace)
    assert len(reported) == 2
    assert {run_id for _, run_id in reported} == {run.info.run_id}
    assert "selection_score" in reported[0][0]
    # With the run's best so far, judged with its neighbors (configs/evaluation).
    assert {"best_selection_score", "best_epoch", "best_usable_fraction"} <= set(reported[-1][0])
    assert run.data.tags["sweep"] == "s1"
    assert "val_monitor.selection_score" in run.data.metrics
    assert {"val_monitor.rollout_stable_steps", "val_monitor.usable_rollouts"} <= set(
        run.data.metrics
    )
    assert "fit.usable_fraction" in run.data.metrics
    # The kept window's usable fraction is the training run's: the final
    # scoring reports the network's own pooled rollouts instead.
    assert "usable_fraction" not in scores["val"] and "usable_rollout_fraction" in scores["val"]
    record = json.loads((workspace / "out" / "training_state" / "mlflow_run.json").read_text())
    assert record["run_id"] == run.info.run_id
    assert "resume" not in record["config"]
    assert np.isfinite(scores["val"]["rmse_lead_1"])


class Noisy:
    """A stochastic model: the last context frame plus noise from `seed`."""

    window = 1
    stochastic = True

    def __init__(self):
        self.seeds = []

    def predict(self, context, n_steps, seed=0):
        self.seeds.append(seed)
        noise = np.random.default_rng(seed).normal(size=(n_steps, *context.shape[1:]))
        return context[-1] + 0.01 * noise


def test_the_validation_monitor_scores_a_stochastic_model_on_its_monitor_members(workspace):
    model = Noisy()
    monitor = ValidationMonitor(wave(30, 2.0), np.ones(2), config(workspace))

    scores = monitor(model, 0)

    # configs/evaluation: monitor_members from the one start 30 frames fit
    # (20 leads, the test config's), with the validations' seeds, never the
    # scoring's (protocol.start_seeds); then the rollouts from frames 4 and
    # 24 (the test config's monitor_starts), past those members.
    assert model.seeds == [500, 501, 502, 503, 504, 1504]
    assert scores["members"] == 4 and scores["rollouts"] == 2
    # Validation 2's rollouts draw new seeds.
    monitor(model, 2)
    assert model.seeds[-2:] == [506, 1506]
    assert scores["multistart_crps_skill_horizon"] <= 20


class BatchedNoisy(Noisy):
    def __init__(self):
        super().__init__()
        self.batches = []

    def predict_members(self, context, n_steps, seeds):
        self.batches.append(list(seeds))
        return np.stack([Noisy.predict(self, context, n_steps, seed=s) for s in seeds])


@pytest.mark.parametrize("batch, calls", [(None, [[500, 501, 502, 503], [504], [1504]]), (1, [])])
def test_the_validation_monitor_samples_its_members_monitor_batch_per_call(workspace, batch, calls):
    model = BatchedNoisy()
    overrides = [] if batch is None else [f"evaluation.monitor_batch={batch}"]
    monitor = ValidationMonitor(wave(30, 2.0), np.ones(2), config(workspace, *overrides))

    monitor(model, 0)

    assert model.batches == calls  # configs/evaluation: monitor_batch 128
    assert sorted(model.seeds) == [500, 501, 502, 503, 504, 1504]


def test_an_ensembles_members_are_scored_one_group_each_on_validation(workspace):
    from mhd_surrogate.training.scoring import score_and_log

    cfg = config(workspace, "evaluation.ensemble_size=3")
    root = zarr.open_group(store=str(workspace / "data.zarr"), mode="r")
    mlflow.set_tracking_uri(cfg.mlflow.tracking_uri)
    mlflow.set_experiment(cfg.mlflow.experiment_name)
    # In the stats' units, as the reference of the CRPS skill scores is.
    scale = np.asarray(
        NormalizationStats.load(workspace / "stats.json").effective_std("per_channel")
    )
    with mlflow.start_run() as run:
        scores = score_and_log(Noisy(), root, cfg, scale, None)

    # The skill scores against both references, and their curves per lead.
    client = mlflow.MlflowClient(tracking_uri=cfg.mlflow.tracking_uri)
    for name in ("crpss", "context_crpss"):
        assert f"multistart_{name}_mean" in scores["val"]
        assert len(client.get_metric_history(run.info.run_id, f"val.multistart_{name}")) == 20
        assert client.get_metric_history(run.info.run_id, f"val.rollout_{name}")
    members = ["val.member_0", "val.member_1", "val.member_2"]
    assert [group for group in scores if ".member_" in group] == members
    assert scores["val"]["rmse_mean"] == pytest.approx(
        np.median([scores[group]["rmse_mean"] for group in members])
    )
    assert scores["val"]["ensemble_size"] == 3
    assert "ensemble_size" not in scores["val.member_0"]


def test_resume_continues_the_recorded_run(workspace):
    run_training(config(workspace, *UNET), workspace / "out", None, "unet")

    run_training(
        config(workspace, *UNET, f"resume={workspace / 'out'}"), workspace / "out", None, "x"
    )

    run, client = only_run(workspace)
    assert run.data.tags["resumed"] == "true"
    assert run.info.run_name == "unet"
    # Its training was over, so it saved the checkpoint it already logged:
    # the same one, the run's resume point being no part of it.
    (model,) = client.search_logged_models([run.info.experiment_id])
    assert model.source_run_id == run.info.run_id
    assert "reused_logged_model" not in run.data.tags


def test_resume_is_refused_for_a_closed_form_model(workspace):
    from mhd_surrogate.training.tracking import save_run_record

    cfg = config(workspace, "model=persistence", f"resume={workspace / 'out'}")
    resolved = mhd_surrogate_config(cfg)
    save_run_record(workspace / "out" / "training_state", _start_run(workspace), resolved)

    with pytest.raises(ValueError, match="isn't trained iteratively"):
        run_training(cfg, workspace / "out", None, "persistence")


def test_export_dir_gets_the_checkpoint_and_metrics(workspace):
    run_training(
        config(workspace, "model=persistence", f"export.dir={workspace / 'export'}"),
        workspace / "out",
        None,
        "persistence",
    )

    metrics = json.loads((workspace / "export" / "metrics.json").read_text())
    assert set(metrics) == {"val", "train.a"}
    # Validation is rolled out from every multi-start start (frames 4, 24,
    # ..., 184 for 20 leads every 20 frames), 200 steps each; the training
    # dataset gets the skill only.
    val = metrics["val"]
    assert val["rollouts"] == 10 and val["rollout_steps"] == 200
    assert "rollout_temporal_u_y_lsd" in val and "rollout_u_y_mean_offset" not in val
    assert val["usable_rollout_fraction"] == val["usable_rollouts"] / 10
    assert "usable_fraction" not in val
    assert "rollouts" not in metrics["train.a"] and "usable_fraction" not in metrics["train.a"]
    assert (workspace / "export" / "model" / "model.json").exists()
    run, client = only_run(workspace)
    (artifact,) = [a.path for a in client.list_artifacts(run.info.run_id, "rollouts")]
    assert artifact == "rollouts/val.json"
    history = client.get_metric_history(run.info.run_id, "val.rollout_crps_starts")
    assert [m.value for m in history][:1] == [10.0]


def test_a_non_scoring_run_exports_only_the_checkpoint_tagged_with_its_digest(workspace):
    export = workspace / "export"

    scores = run_training(
        config(workspace, "model=persistence", f"export.dir={export}", "evaluation.final=false"),
        workspace / "out",
        None,
        "persistence",
    )

    assert scores == {}
    assert (export / "model" / "model.json").exists()
    assert not (export / "metrics.json").exists()
    run, client = only_run(workspace)
    assert not any(key.startswith("val.") for key in run.data.metrics)
    digest = checkpoint_digest(export / "model")
    assert run.data.tags["checkpoint_sha256"] == digest
    (model,) = client.search_logged_models([run.info.experiment_id])
    assert model.tags["checkpoint_sha256"] == digest


def test_a_run_expecting_its_checkpoint_passes_only_with_that_checkpoint(workspace):
    """As the DVC `train` stage after a switch, which retrains the served
    seed: the same checkpoint goes on to be logged, another one stops the
    run before it is logged."""
    export = workspace / "export"
    overrides = ["model=persistence", f"export.dir={export}", "evaluation.final=false"]
    run_training(config(workspace, *overrides), workspace / "first", None, "persistence")
    digest = checkpoint_digest(export / "model")

    run_training(
        config(workspace, *overrides, f"export.expect_sha256={digest}"),
        workspace / "second",
        None,
        "persistence",
    )
    with pytest.raises(ValueError, match="isn't the checkpoint this run must reproduce"):
        run_training(
            config(workspace, *overrides, "export.expect_sha256=" + "0" * 64),
            workspace / "third",
            None,
            "persistence",
        )

    client = MlflowClient(f"sqlite:///{workspace / 'mlruns.db'}")
    experiment = mlflow.get_experiment_by_name("test").experiment_id
    runs = sorted(client.search_runs([experiment]), key=lambda r: r.info.start_time)
    assert [r.info.status for r in runs] == ["FINISHED", "FINISHED", "FAILED"]
    assert runs[1].data.tags["checkpoint_sha256"] == digest
    assert "checkpoint_sha256" not in runs[2].data.tags
    assert len(client.search_logged_models([experiment])) == 1


def test_a_rerun_with_an_identical_checkpoint_reuses_its_logged_model(workspace):
    """As the DVC `train` stage's re-runs do: one copy of the checkpoint in
    MLflow, linked to both runs (and the second run's scores linked to it)."""
    cfg = config(workspace, "model=persistence")
    run_training(cfg, workspace / "first", None, "persistence")
    run_training(cfg, workspace / "second", None, "persistence")

    client = MlflowClient(f"sqlite:///{workspace / 'mlruns.db'}")
    experiment = mlflow.get_experiment_by_name("test").experiment_id
    (model,) = client.search_logged_models([experiment])
    first, second = sorted(client.search_runs([experiment]), key=lambda r: r.info.start_time)
    assert model.source_run_id == first.info.run_id
    assert second.data.tags["reused_logged_model"] == model.model_id
    linked = {m.key for m in client.get_logged_model(model.model_id).metrics}
    assert "val.crps_skill_horizon" in linked
    assert any(
        m.run_id == second.info.run_id for m in client.get_logged_model(model.model_id).metrics
    )


def test_evaluating_a_stored_checkpoint_scores_it_like_the_end_of_a_run(workspace):
    export = workspace / "export"
    trained = config(workspace, "model=persistence", f"export.dir={export}")
    in_run = run_training(trained, workspace / "out", None, "persistence")
    (export / "metrics.json").rename(workspace / "in_run.json")

    scores = run_evaluation(
        config(workspace, f"checkpoint={export / 'model'}", f"export.dir={export}"), None
    )

    assert scores.keys() == in_run.keys()
    for prefix, values in in_run.items():  # nan_ok: undefined scores, e.g. a period
        assert scores[prefix] == pytest.approx(values, nan_ok=True)
    assert json.loads((export / "metrics.json").read_text()) == json.loads(
        (workspace / "in_run.json").read_text()
    )
    client = MlflowClient(f"sqlite:///{workspace / 'mlruns.db'}")
    experiment = mlflow.get_experiment_by_name("test").experiment_id
    evaluation = [r for r in client.search_runs([experiment]) if r.data.tags.get("stage")]
    (model,) = client.search_logged_models([experiment])
    assert evaluation[0].info.run_name == "evaluate persistence"
    assert evaluation[0].data.tags["evaluates_model_id"] == model.model_id
    assert "val.crps_skill_horizon" in evaluation[0].data.metrics
    assert "model.name" not in evaluation[0].data.params  # the checkpoint's, not the config's


def test_a_checkpoint_without_a_logged_model_is_still_scored(workspace, tmp_path):
    from mhd_surrogate.models.baselines import Persistence

    Persistence().save(tmp_path / "foreign")

    scores = run_evaluation(config(workspace, f"checkpoint={tmp_path / 'foreign'}"), None)

    assert set(scores) == {"val", "train.a"}


def test_evaluation_needs_a_checkpoint(workspace):
    with pytest.raises(ValueError, match="checkpoint"):
        run_evaluation(config(workspace), None)


def mhd_surrogate_config(cfg):
    from omegaconf import OmegaConf

    resolved = OmegaConf.to_container(cfg, resolve=True)
    resolved.pop("resume")
    return resolved


def _start_run(workspace):
    mlflow.set_tracking_uri(f"sqlite:///{workspace / 'mlruns.db'}")
    mlflow.set_experiment("test")
    with mlflow.start_run() as run:
        pass
    return run.info.run_id
