"""run_codec_training end to end on a tiny synthetic zarr store: the code
path of `scripts/training/train_codec.py`, and of a latent model trained
on the codec it logged."""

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
from mhd_surrogate.data.normalization import compute_normalization_stats
from mhd_surrogate.evaluation.protocol import skill_starts
from mhd_surrogate.evaluation.reference import (
    context_reference_crps,
    read_members,
    reference_crps,
)
from mhd_surrogate.models.latent_linear import LatentLinear
from mhd_surrogate.models.registry import load_model
from mhd_surrogate.training import startup
from mhd_surrogate.training.codec_run import run_codec_training
from mhd_surrogate.training.export import checkpoint_digest
from mhd_surrogate.training.mlflow_codec import load_logged_codec
from mhd_surrogate.training.mlflow_model import load_logged_surrogate
from mhd_surrogate.training.run import run_training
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
            "train_codec",
            overrides=[
                f"data.zarr_store={workspace / 'data.zarr'}",
                f"data.train_datasets={TRAIN}",
                "data.val_dataset=v",
                "data.test_dataset=never_opened",
                f"normalization.stats_path={workspace / 'stats.json'}",
                f"mlflow.tracking_uri=sqlite:///{workspace / 'mlruns.db'}",
                "evaluation.train_datasets=[a]",
                "jax.compilation_cache_dir=null",
                *overrides,
            ],
        )


def training_config(workspace, *overrides):
    """train.py's config on the same workspace."""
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


def test_a_codec_is_fitted_scored_logged_and_loadable_by_its_model_id(workspace):
    """The waves' fluctuations span two modes, so one mode loses some."""
    scores = run_codec_training(
        config(workspace, "codec.rank=1"), workspace / "out", None, "pod codec.rank=1"
    )

    assert set(scores) == {"val", "train.a"}
    assert 0 < scores["val"]["reconstruction_rmse"] < 1
    client = MlflowClient(f"sqlite:///{workspace / 'mlruns.db'}")
    (run,) = client.search_runs([mlflow.get_experiment_by_name("mhd-codecs").experiment_id])
    assert run.info.run_name == "pod codec.rank=1"
    assert run.data.params["codec.rank"] == "1"
    assert run.data.params["data_version.raw"] == "stub"
    assert "model.name" not in run.data.params
    assert run.data.metrics["latent_size"] == 1
    assert run.data.metrics["val.reconstruction_rmse"] == pytest.approx(
        scores["val"]["reconstruction_rmse"]
    )
    checkpoint = workspace / "out" / "codec"
    assert run.data.tags["checkpoint_sha256"] == checkpoint_digest(checkpoint)

    (model,) = mlflow.search_logged_models(
        experiment_ids=[run.info.experiment_id], output_format="list"
    )
    codec = load_logged_codec(f"models:/{model.model_id}")
    assert codec.latent_shape == (1,)


def test_scoring_a_dataset_that_isnt_a_training_dataset_as_train_is_refused(workspace):
    with pytest.raises(ValueError, match="not in data.train_datasets"):
        run_codec_training(
            config(workspace, "codec.rank=2", "evaluation.train_datasets=[v]"),
            workspace / "out",
            None,
            "pod",
        )


def test_a_latent_model_trains_on_a_codec_referenced_by_its_logged_model(workspace):
    """The waves are a rotation in the plane of two POD modes, so linear
    dynamics in that codec's latent space forecast them closely (not
    exactly: the datasets aren't whole periods, so the pooled mean the codec
    centers on is off the rotation's center)."""
    run_codec_training(config(workspace, "codec.rank=2"), workspace / "codec_run", None, "pod")
    experiment = mlflow.get_experiment_by_name("mhd-codecs").experiment_id
    (codec,) = mlflow.search_logged_models(experiment_ids=[experiment], output_format="list")
    uri = f"models:/{codec.model_id}"

    scores = run_training(
        training_config(workspace, "model=latent_linear", f"model.codec={uri}"),
        workspace / "out",
        None,
        "latent_linear",
    )

    assert scores["val"]["rmse_lead_1"] < 0.05
    client = MlflowClient(f"sqlite:///{workspace / 'mlruns.db'}")
    (run,) = client.search_runs([mlflow.get_experiment_by_name("test").experiment_id])
    assert run.data.params["model.codec"] == uri
    assert (workspace / "out" / "model" / "codec" / "codec.json").exists()
    (model,) = mlflow.search_logged_models(
        experiment_ids=[run.info.experiment_id], output_format="list"
    )
    logged, _ = load_logged_surrogate(model.model_id)
    assert logged.name == "latent_linear" and logged.codec.latent_shape == (2,)
    # The same as a model fitted on the codec's checkpoint directly.
    root = zarr.open_group(store=str(workspace / "data.zarr"), mode="r")
    direct = LatentLinear(str(workspace / "codec_run" / "codec"))
    direct.fit({name: root[name] for name in TRAIN})
    context = np.asarray(root["v"][:4])
    assert (logged.predict(context, 5) == direct.predict(context, 5)).all()


def test_a_generative_latent_model_validates_and_is_scored_as_an_ensemble(workspace):
    run_codec_training(config(workspace, "codec.rank=2"), workspace / "codec_run", None, "pod")
    experiment = mlflow.get_experiment_by_name("mhd-codecs").experiment_id
    (codec,) = mlflow.search_logged_models(experiment_ids=[experiment], output_format="list")
    overrides = [
        "model=latent_flow",
        f"model.codec=models:/{codec.model_id}",
        "model.window=2",
        "model.width=8",
        "model.depth=1",
        "model.sampling_steps=2",
        "model.training.max_epochs=2",
        "model.training.batch_size=8",
        "model.training.samples_per_epoch=64",
        "model.training.prefetch=0",
        "evaluation.ensemble_size=3",
    ]

    scores = run_training(
        training_config(workspace, *overrides), workspace / "out", None, "latent_flow"
    )

    assert scores["val"]["ensemble_size"] == 3
    members = [group for group in scores if group.startswith("val.member_")]
    assert members == ["val.member_0", "val.member_1", "val.member_2"]
    client = MlflowClient(f"sqlite:///{workspace / 'mlruns.db'}")
    (run,) = client.search_runs([mlflow.get_experiment_by_name("test").experiment_id])
    # Every validation during training forecasts evaluation.monitor_members.
    assert run.data.metrics["val_monitor.members"] == 4
    assert "fit.usable_fraction" in run.data.metrics
    (model,) = mlflow.search_logged_models(
        experiment_ids=[run.info.experiment_id], output_format="list"
    )
    logged, _ = load_logged_surrogate(model.model_id)
    saved = load_model(workspace / "out" / "model")
    root = zarr.open_group(store=str(workspace / "data.zarr"), mode="r")
    context = np.asarray(root["v"][:4])
    np.testing.assert_array_equal(
        logged.predict(context, 5, seed=1), saved.predict(context, 5, seed=1)
    )
