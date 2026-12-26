"""run_gate end to end on a metrics.json: the DVC `gate` stage's code path,
with the project's frozen limits."""

import json
from pathlib import Path

import pytest
from hydra import compose, initialize_config_dir

import mhd_surrogate.utils.hydra_resolvers  # noqa: F401
from mhd_surrogate.serving.fetch import VALIDATED_STEPS_METRIC
from mhd_surrogate.training.gating import run_gate

ROOT = Path(__file__).resolve().parents[2]
VAL_SCORES = {
    "rollout_energy_rel_error": 0.05,
    "rollout_enstrophy_rel_error": 0.1,
    "rollout_spectrum_x_lsd": 0.1,
    "rollout_spectrum_y_lsd": 0.1,
    "multistart_crps_mean": 0.3,
    "multistart_context_crpss_mean": 0.2,
    "rollout_energy_later_clim_error": 0.1,
    "rollout_enstrophy_later_clim_error": 0.1,
    "rollout_u_x_largest_clim_offset": 0.3,
    "rollout_u_y_largest_clim_offset": 0.1,
    "usable_rollout_fraction": 1.0,
    "rollouts": 31.0,
    "usable_rollouts": 31.0,
    "stable_rollouts": 31.0,
    "in_band_rollouts": 31.0,
    "rollout_steps": 3000.0,
}


@pytest.fixture
def export(tmp_path):
    """An export directory with the evaluate stage's metrics.json, and no
    checkpoint or data: the gate reads the scores alone."""
    write_val_scores(tmp_path, VAL_SCORES)
    return tmp_path


def write_val_scores(export, scores):
    (export / "metrics.json").write_text(json.dumps({"val": scores, "train.a": {}}))


def config(export, *overrides):
    with initialize_config_dir(config_dir=str(ROOT / "configs"), version_base=None):
        return compose("config", overrides=[f"export.dir={export}", *overrides])


def verdict(export):
    return json.loads((export / "gate.json").read_text())


def test_scores_within_the_frozen_limits_pass(export):
    result = run_gate(config(export))

    assert result.passed and result.scores == VAL_SCORES
    assert verdict(export) == {"val": {"passed": 1.0, "rollout_steps": 3000.0}}


def test_the_verdict_records_the_horizon_the_server_caps_forecasts_at(export):
    write_val_scores(export, {**VAL_SCORES, "rollout_stable_steps": 3000.0})

    run_gate(config(export))

    # The rollouts' length, not their median stable steps (that length for
    # any model that passes); promotion logs it as `gate.rollout_steps`.
    assert verdict(export)["val"] == {"passed": 1.0, "rollout_steps": 3000.0}
    assert VALIDATED_STEPS_METRIC == "gate.rollout_steps"


def test_the_gates_usable_fraction_is_the_rules_threshold(export):
    """The 0.8 is stated twice in the config, as the rule's threshold and as
    the gate's limit: they must agree (`FinalistRule` refuses otherwise, but
    the gate stage and training read one each)."""
    evaluation = config(export).evaluation

    assert evaluation.gate.min_scores.usable_rollout_fraction == evaluation.usable_threshold


def test_a_score_over_its_frozen_limit_fails_and_still_writes_the_verdict(export):
    limit = config(export).evaluation.gate.max_scores.rollout_enstrophy_rel_error
    write_val_scores(export, {**VAL_SCORES, "rollout_enstrophy_rel_error": 3.6})

    result = run_gate(config(export))

    assert result.failures == [f"rollout_enstrophy_rel_error 3.6 over its limit {limit:g}"]
    assert verdict(export)["val"]["passed"] == 0.0


def test_too_few_usable_pooled_rollouts_fail(export):
    write_val_scores(
        export,
        {
            **VAL_SCORES,
            "usable_rollout_fraction": 0.71,
            "usable_rollouts": 22.0,
            "in_band_rollouts": 22.0,
        },
    )

    result = run_gate(config(export))

    assert result.failures == [
        "usable_rollout_fraction 0.71 under its limit 0.8 (22 of 31 rollouts usable: "
        "31 stable over 3000 steps, 22 in the drift band)"
    ]


@pytest.mark.skipif(
    not (ROOT / ".git").exists(), reason="metrics.json is git's (the image has no models/)"
)
def test_the_evaluate_stage_writes_every_score_a_switch_will_gate(tmp_path):
    """The limits a switch freezes are on scores the gate finds in
    metrics.json, where it would fail a missing one."""
    evaluation = config(tmp_path).evaluation
    limits = evaluation.gate, evaluation.challenger
    metrics = json.loads((ROOT / "models/latent_flow/metrics.json").read_text())["val"]

    frozen = {
        *evaluation.gate_freeze.margins,
        *(score for section in limits for score in section.max_scores),
        *(score for section in limits for score in section.min_scores),
    }

    assert frozen <= set(metrics)


def test_a_training_window_fraction_is_not_gated(export):
    # An iterative model's window around its kept epoch, as metrics.json
    # held it until 2026-12-04: the pooled rollouts are what the gate judges.
    write_val_scores(export, {**VAL_SCORES, "usable_fraction": 0.6})

    assert run_gate(config(export)).passed


def test_the_gate_needs_an_export_dir(export):
    with pytest.raises(ValueError, match="export.dir"):
        run_gate(config(export, "export.dir=null"))
