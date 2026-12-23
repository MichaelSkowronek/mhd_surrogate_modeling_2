"""Scored runs read back from MLflow and judged as finalists' seeds
(src/mhd_surrogate/training/finalists.py)."""

import numpy as np
import pytest
from omegaconf import OmegaConf

import mlflow
from mhd_surrogate.data.climatology import Climatology
from mhd_surrogate.evaluation.sensitivity import RuleSettings
from mhd_surrogate.training.finalists import (
    LIMITS,
    FinalistRule,
    check_reproducible,
    load_checkpoint,
    recipe_runs,
    training_run,
)
from mlflow import MlflowClient

CLIMATOLOGY = Climatology(
    channel_names=["u_x", "u_y"],
    window_steps=10,
    stride=5,
    block_steps=5,
    level=[1.0, 0.0],
    unit=[0.1, 0.2],
    slow_std=[0.05, 0.1],
    max_window_offset=[0.3, 0.1],
    std_ratio_range=[(0.9, 1.1), (0.95, 1.05)],
    quantity_level={"energy": 0.5, "enstrophy": 2.0},
    quantity_window_range={"energy": (0.99, 1.01), "enstrophy": (0.98, 1.02)},
    n_windows=4,
    source_datasets=["a"],
)


def configs(tmp_path, gate_fraction=0.8):
    """The `evaluation` and `data` configs the rule reads."""
    path = tmp_path / "climatology.json"
    CLIMATOLOGY.save(path)
    evaluation = OmegaConf.create(
        {
            "usable_threshold": 0.8,
            "rollouts": {"steps": 20},
            "stability": {"block_steps": 5, "max_ratio": 2.0},
            "drift_band": {
                "climatology": str(path),
                "window_steps": 10,
                "max_offset": 1.0,
                "max_std_ratio": 2.0,
                "slow_from": 0,
            },
            "finalist_ties": {
                "crps_margin": 0.005,
                "strict_max_ratio": 1.5,
                "strict_min_gap": 0.08,
            },
            "gate": {
                "max_scores": {"rollout_energy_rel_error": 0.3},
                "min_scores": {"usable_rollout_fraction": gate_fraction, "other_score": 0.1},
            },
            "challenger": {
                "max_scores": {"rollout_energy_later_clim_error": 0.1},
                "min_scores": {"multistart_context_crpss_mean": 0.02},
            },
        }
    )
    data = OmegaConf.create({"train_datasets": ["a"], "test_dataset": "t"})
    return evaluation, data


def rollout(stable=20, later=0.05):
    peak = 1.0 if stable >= 20 else 3.0
    return {
        "stable_steps": float(stable),
        "energy_peak_ratio": peak,
        "enstrophy_peak_ratio": 1.0,
        "u_x_clim_offset": 0.5,
        "u_x_clim_std_ratio": 0.5,
        "u_y_clim_offset": 0.5,
        "u_y_clim_std_ratio": 0.5,
        "energy_rel_error": 0.1,
        "energy_later_clim_error": later,
    }


@pytest.fixture
def uri(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    uri = f"sqlite:///{tmp_path / 'mlruns.db'}"
    mlflow.set_tracking_uri(uri)
    mlflow.set_experiment("exp")
    return uri


def scored_run(rollouts, crps=0.3, params=None, reference=True, context_crpss=0.2):
    """A run's final scoring, as `training/scoring.py` logs it."""
    pooled = {"steps": 20, "rollouts": rollouts}
    if reference:
        pooled["stability_reference"] = {"energy": 0.9, "enstrophy": 29.5}
    with mlflow.start_run() as run:
        mlflow.log_params(params or {})
        mlflow.log_metrics(
            {
                "val.usable_rollout_fraction": np.mean([r["stable_steps"] >= 20 for r in rollouts]),
                "val.multistart_crps_mean": crps,
                "val.multistart_context_crpss_mean": context_crpss,
                "val.other_score": 0.5,
                "fit_seconds": 3.0,
            }
        )
        mlflow.log_dict({"crps": [[crps - 0.1, crps + 0.1]] * 3}, "multistart/val.json")
        mlflow.log_dict(pooled, "rollouts/val.json")
    return run.info.run_id


SETTINGS = RuleSettings(0.8, 2.0, 1.0, 0.005, 1.5, 0.08)


def test_the_rule_is_the_configs(tmp_path):
    rule = FinalistRule.from_config(*configs(tmp_path))

    assert rule.settings == SETTINGS
    assert (rule.check.steps, rule.check.climatology) == (20, CLIMATOLOGY)
    assert rule.gate_max == {"rollout_energy_rel_error": 0.3}
    assert rule.gate_min == {"other_score": 0.1}  # the fraction's is the threshold
    assert rule.challenger_max == {"rollout_energy_later_clim_error": 0.1}
    assert rule.challenger_min == {"multistart_context_crpss_mean": 0.02}


def test_the_gates_fraction_must_be_the_usable_threshold(tmp_path):
    with pytest.raises(ValueError, match=r"\(0.7\) isn't the usable threshold 0.8"):
        FinalistRule.from_config(*configs(tmp_path, gate_fraction=0.7))


def test_a_scored_run_is_read_back_as_its_scoring_logged_it(uri):
    run_id = scored_run([rollout(), rollout(5)], params=dict(zip(LIMITS, (2.0, 1.0), strict=True)))

    checkpoint, logged = load_checkpoint(MlflowClient(uri), "flow/seed 0", run_id, SETTINGS, uri)

    assert checkpoint.name == "flow/seed 0"
    assert checkpoint.curves.mean() == pytest.approx(0.3)
    assert checkpoint.pooled == [rollout(), rollout(5)] and checkpoint.steps == 20
    assert checkpoint.reference == {"energy": 0.9, "enstrophy": 29.5}
    assert checkpoint.scores["other_score"] == 0.5 and "fit_seconds" not in checkpoint.scores
    assert logged == {"usable_rollout_fraction": 0.5, "multistart_crps_mean": 0.3}


def test_a_run_scored_under_another_limit_or_reference_is_refused(uri):
    client = MlflowClient(uri)
    other = scored_run([rollout()], params={LIMITS[0]: 3.0})
    old = scored_run([rollout()], reference=False)

    with pytest.raises(ValueError, match="max_ratio=3.0, the config's is 2"):
        load_checkpoint(client, "flow", other, SETTINGS, uri)
    with pytest.raises(ValueError, match="re-score the checkpoint"):
        load_checkpoint(client, "flow", old, SETTINGS, uri)


@pytest.mark.parametrize(
    ("stable", "later", "context_crpss", "failures"),
    [
        (20, 0.05, 0.2, []),
        (5, 0.05, 0.2, ["usable_rollout_fraction"]),
        (20, 0.2, 0.2, ["challenger condition: rollout_energy_later_clim_error"]),
        (20, 0.05, 0.0, ["challenger condition: multistart_context_crpss_mean"]),
    ],
)
def test_a_checkpoint_is_judged_by_the_gate_and_the_challenger_condition(
    tmp_path, uri, stable, later, context_crpss, failures
):
    rule = FinalistRule.from_config(*configs(tmp_path))
    run_id = scored_run([rollout(stable, later)] * 4, context_crpss=context_crpss)
    checkpoint, _ = load_checkpoint(MlflowClient(uri), "flow", run_id, rule.settings, uri)

    judgement = rule.judge_challenger(checkpoint)

    assert judgement.passes == (not failures)
    assert [f.rsplit(" ", 5)[0] for f in judgement.failures] == failures


def seeds(uri, *values):
    ids = []
    for seed in values:
        with mlflow.start_run() as run:
            if seed is not None:
                mlflow.log_param("seed", seed)
        ids.append(run.info.run_id)
    return MlflowClient(uri), ids


def test_a_recipes_runs_are_its_seeds_from_0_in_seed_order(uri):
    client, (two, zero, one) = seeds(uri, 2, 0, 1)

    assert recipe_runs(client, "flow", [two, zero, one]) == [
        ("flow/seed 0", zero),
        ("flow/seed 1", one),
        ("flow/seed 2", two),
    ]
    # A closed-form model's one fit has no seed to its name.
    assert recipe_runs(client, "dmd", [two]) == [("dmd", two)]


@pytest.mark.parametrize(
    ("values", "problem"),
    [((0, 0), "no seed of its own"), ((0, None), "no seed of its own"), ((0, 42), r"\[0, 42\]")],
)
def test_runs_that_arent_seeds_0_to_n_are_refused(uri, values, problem):
    client, ids = seeds(uri, *values)

    with pytest.raises(ValueError, match=problem):
        recipe_runs(client, "flow", ids)


def trained(seed=0, deterministic=True, resumed=0.0):
    """A training run that scored itself, as `training/run.py` logs it, and
    its logged model."""
    with mlflow.start_run() as run:
        mlflow.log_params({"seed": seed, "jax.deterministic_ops": deterministic})
        if resumed is not None:
            mlflow.log_metric("fit.resumed_at_epoch", resumed)
    client = MlflowClient()
    model = client.create_logged_model(run.info.experiment_id, source_run_id=run.info.run_id)
    return run.info.run_id, model.model_id


def evaluated(model_id):
    """An `evaluate` run of a stored checkpoint (`training/scoring.py`),
    linked to the logged model holding it when there is one."""
    with mlflow.start_run() as run:
        mlflow.log_param("jax.deterministic_ops", True)
        mlflow.set_tag("stage", "evaluate")
        if model_id is not None:
            mlflow.set_tag("evaluates_model_id", model_id)
    return run.info.run_id


def test_a_rescored_checkpoints_training_run_is_the_one_that_logged_it(uri):
    client = MlflowClient(uri)
    run_id, model_id = trained(seed=3)

    assert training_run(client, run_id).info.run_id == run_id
    assert training_run(client, evaluated(model_id)).info.run_id == run_id
    with pytest.raises(ValueError, match="the run that trained it is unknown"):
        training_run(client, evaluated(None))


def test_a_rescored_seed_is_named_by_its_training_runs_seed(uri):
    client = MlflowClient(uri)
    one, _ = trained(seed=1)
    _, model_id = trained(seed=0)
    rescored = evaluated(model_id)

    assert recipe_runs(client, "flow", [one, rescored]) == [
        ("flow/seed 0", rescored),
        ("flow/seed 1", one),
    ]


def test_one_run_of_an_iterative_model_isnt_a_closed_form_fit(uri):
    """A single run stands for a whole recipe only if it is a closed-form
    fit, whose training logs no epoch it resumed at; one seed of an
    iterative recipe is refused, also through a re-scoring of it."""
    client = MlflowClient(uri)
    fit, fit_model = trained(resumed=None)
    seed, seed_model = trained(resumed=0.0)
    rescored = evaluated(fit_model)

    assert recipe_runs(client, "dmd", [fit]) == [("dmd", fit)]
    assert recipe_runs(client, "dmd", [rescored]) == [("dmd", rescored)]
    for run_id in (seed, evaluated(seed_model)):
        with pytest.raises(ValueError, match="flow: run .* is one seed of an iterative model"):
            recipe_runs(client, "flow", [run_id])


def test_a_seed_trained_deterministically_in_one_run_is_reproducible(uri):
    client = MlflowClient(uri)
    run_id, model_id = trained()

    check_reproducible(client, "flow/seed 0", run_id)
    check_reproducible(client, "flow/seed 0", evaluated(model_id))


@pytest.mark.parametrize(
    ("deterministic", "resumed", "problem"),
    [
        (False, 0.0, "without deterministic GPU kernels"),
        (True, 4.0, r"was resumed \(fit.resumed_at_epoch=4.0\)"),
        (True, None, "was resumed"),
    ],
)
def test_a_seed_no_retrain_can_reproduce_is_refused(uri, deterministic, resumed, problem):
    client = MlflowClient(uri)
    run_id, model_id = trained(deterministic=deterministic, resumed=resumed)

    with pytest.raises(ValueError, match=problem):
        check_reproducible(client, "flow/seed 0", run_id)
    # Not even through a re-scoring, whose own params are its scoring's.
    with pytest.raises(ValueError, match=problem):
        check_reproducible(client, "flow/seed 0", evaluated(model_id))
