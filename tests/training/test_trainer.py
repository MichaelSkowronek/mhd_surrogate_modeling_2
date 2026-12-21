import json

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mhd_surrogate.evaluation.metrics import selection_score
from mhd_surrogate.models.base import FitHooks
from mhd_surrogate.training.tracking import DivergenceError
from mhd_surrogate.training.trainer import (
    STATE_FILE,
    TrainerConfig,
    WindowSampler,
    make_optimizer,
    prefetch,
    train,
)


class Gain(eqx.Module):
    """x_{t+1} = gain * x_t: one parameter to learn."""

    gain: jax.Array

    def __call__(self, x):
        return self.gain * x


def decay_series(lengths=(12, 9), factor=0.5):
    """Datasets of x_t = x_0 * factor**t, so the right gain is `factor`."""
    rng = np.random.default_rng(0)
    return [
        (rng.uniform(1, 2, size=(1, 3)) * factor ** np.arange(n)[:, None]).astype(np.float32)
        for n in lengths
    ]


def one_step_loss(network, batch, key):
    return jnp.mean((network(batch[:, 0]) - batch[:, 1]) ** 2)


def noisy_loss(network, batch, key):
    """The one-step loss with the input perturbed by noise from `key`."""
    noise = 0.3 * jax.random.normal(key, batch[:, 0].shape)
    return jnp.mean((network(batch[:, 0] + noise) - batch[:, 1]) ** 2)


def config(**kwargs):
    defaults = dict(
        max_epochs=4,
        batch_size=2,
        learning_rate=0.1,
        warmup_steps=0,
        log_every=1,
        prefetch=0,
        weight_decay=0.0,
    )
    return TrainerConfig(**{**defaults, **kwargs})


class Recorder:
    def __init__(self):
        self.records = []

    def __call__(self, metrics, step):
        self.records.append((step, dict(metrics)))

    def keys(self):
        return set().union(*(m for _, m in self.records))


# -- configuration --------------------------------------------------------------


@pytest.mark.parametrize("field", ["max_epochs", "batch_size", "patience", "eval_every"])
def test_config_rejects_non_positive_counts(field):
    with pytest.raises(ValueError, match=field):
        TrainerConfig(**{field: 0})


def test_learning_rate_warms_up_linearly_then_decays_to_the_final_fraction():
    _, schedule = make_optimizer(
        TrainerConfig(learning_rate=1.0, warmup_steps=10, final_lr_fraction=0.1), 100
    )

    assert float(schedule(0)) == 0.0
    assert float(schedule(5)) == pytest.approx(0.5)
    assert float(schedule(10)) == pytest.approx(1.0)
    assert float(schedule(100)) == pytest.approx(0.1)
    assert float(schedule(55)) < float(schedule(20))


# -- sampling -------------------------------------------------------------------


def test_sampler_windows_never_cross_a_dataset_boundary():
    arrays = [np.zeros((5, 1)), np.ones((3, 1))]
    sampler = WindowSampler(arrays, span=3)

    # 3 windows in the first dataset, 1 in the second.
    assert len(sampler) == 4
    for batch in sampler.epoch(np.random.default_rng(0), batch_size=1):
        assert np.all(batch == batch[0, 0])


def test_sampler_epoch_uses_every_window_once_and_drops_the_partial_batch():
    arrays = [np.arange(10.0)[:, None], 100 + np.arange(7.0)[:, None]]
    sampler = WindowSampler(arrays, span=2)  # 9 + 6 = 15 windows

    batches = list(sampler.epoch(np.random.default_rng(0), batch_size=4))

    assert len(batches) == 3 == sampler.steps_per_epoch(4, None)
    starts = [float(window[0, 0]) for batch in batches for window in batch]
    assert len(set(starts)) == 12
    for batch in batches:
        np.testing.assert_array_equal(batch[:, 1] - batch[:, 0], 1.0)


def test_sampler_cycles_through_fresh_permutations_for_a_longer_epoch():
    sampler = WindowSampler([np.arange(4.0)[:, None]], span=1)

    starts = [float(b[0, 0, 0]) for b in sampler.epoch(np.random.default_rng(0), 1, 10)]

    assert len(starts) == 10
    assert sorted(starts[:4]) == sorted(starts[4:8]) == [0.0, 1.0, 2.0, 3.0]


def test_sampler_is_reproducible_from_the_generator_state():
    sampler = WindowSampler(decay_series(), span=2)
    a = list(sampler.epoch(np.random.default_rng(7), 2))
    b = list(sampler.epoch(np.random.default_rng(7), 2))

    for x, y in zip(a, b, strict=True):
        np.testing.assert_array_equal(x, y)


def test_sampler_rejects_data_too_short_for_a_window():
    with pytest.raises(ValueError, match="3 frames"):
        WindowSampler([np.zeros((2, 1))], span=3)


def test_sampler_rejects_an_epoch_without_a_full_batch():
    sampler = WindowSampler([np.zeros((5, 1))], span=1)

    with pytest.raises(ValueError, match="no full batch"):
        next(sampler.epoch(np.random.default_rng(0), batch_size=8))


@pytest.mark.parametrize("size", [0, 1, 3])
def test_prefetch_yields_every_batch_in_order(size):
    batches = [np.full((2,), i) for i in range(5)]

    out = [np.asarray(x) for x in prefetch(iter(batches), size)]

    assert [x[0] for x in out] == [0, 1, 2, 3, 4]


def test_prefetch_reraises_an_error_from_the_producer():
    def failing():
        yield np.zeros(1)
        raise RuntimeError("bad batch")

    with pytest.raises(RuntimeError, match="bad batch"):
        list(prefetch(failing(), 2))


# -- training -------------------------------------------------------------------


def run(
    tmp_path=None,
    validate=None,
    network=None,
    loss=one_step_loss,
    neighbors=0,
    report=None,
    limits=None,
    **kwargs,
):
    log = Recorder()
    hooks = FitHooks(
        log_metrics=log,
        state_dir=tmp_path,
        neighbors=neighbors,
        limits=limits or {},
        **({"report": report} if report else {}),
    )
    result = train(
        network or Gain(jnp.array(1.0)),
        loss,
        WindowSampler(decay_series(), span=2),
        config(**kwargs),
        hooks,
        validate,
    )
    return result, log


def test_learns_the_decay_factor():
    result, log = run(max_epochs=30)

    assert float(result.network.gain) == pytest.approx(0.5, abs=0.02)
    losses = [m["epoch_loss"] for _, m in log.records if "epoch_loss" in m]
    assert losses[-1] < losses[0] / 10


def test_logs_step_and_epoch_metrics_at_increasing_steps():
    result, log = run(max_epochs=2, log_every=2)

    assert {"loss", "grad_norm", "lr", "samples_per_second", "epoch", "epoch_loss"} <= log.keys()
    steps = [step for step, _ in log.records]
    assert steps == sorted(steps)
    # 9 + 6 windows of 2 frames -> 18 // 2 = 9 steps per epoch.
    assert result.info["steps"] == 18
    assert result.info["epochs"] == 2


class ScriptedValidation:
    """Returns the scores in `script`, one per call, and remembers the gain
    and validation index it was shown each time."""

    def __init__(self, script):
        self.script = list(script)
        self.gains = []
        self.indices = []

    def __call__(self, network, index):
        self.gains.append(float(network.gain))
        self.indices.append(index)
        return {"selection_score": self.script[len(self.gains) - 1], "crps_skill_horizon": 1.0}


class ScriptedStability:
    """Scores like `selection_scores` for one 10-step rollout, from
    `script`'s (usable, skill) pairs, one per call (a usable rollout stable,
    an unusable one blowing up at step 5; a skill s a mean CRPS of 1 / s,
    so more skill ranks higher); remembers the gain it was shown."""

    def __init__(self, script):
        self.script = list(script)
        self.gains = []

    def __call__(self, network, index=0):
        self.gains.append(float(network.gain))
        stable, skill = self.script[len(self.gains) - 1]
        crps = 1.0 / skill
        steps, peak, usable = (10.0, 1.0, 1.0) if stable else (5.0, 5.0, 0.0)
        return {
            "selection_score": selection_score(crps, steps, 10, peak, usable),
            "multistart_crps_mean": crps,
            "rollout_stable_steps": steps,
            "rollout_steps": 10.0,
            "rollouts": 1.0,
            "usable_rollouts": usable,
            "rollout_0_stable_steps": steps,
            "rollout_0_peak_ratio": peak,
        }


# A lone stable epoch with the most skill (2), then a stable stretch (4-6).
STRETCH = [(False, 1), (True, 9), (False, 1), (True, 2), (True, 2), (True, 3)]
DRIFT = "u_x_largest_clim_offset"


class ScriptedDrift(ScriptedStability):
    """`ScriptedStability` whose rollout's bulk flow drifts `drifts[k]`
    units at the k-th call."""

    def __init__(self, script, drifts):
        super().__init__(script)
        self.drifts = list(drifts)

    def __call__(self, network, index=0):
        scores = super().__call__(network, index)
        return {**scores, f"rollout_0_{DRIFT}": self.drifts[len(self.gains) - 1]}


def test_early_stopping_returns_the_best_network_after_patience_runs_out():
    validate = ScriptedValidation([1.0, 2.0, 2.0, 1.5, 9.0])

    result, log = run(validate=validate, max_epochs=5, patience=2)

    # Epoch 2 is best; 3 (a tie is no improvement) and 4 don't improve: stop.
    assert len(validate.gains) == 4
    assert result.info["stopped_early"] == 1.0
    assert result.info["best_epoch"] == 2
    assert result.info["best_selection_score"] == 2.0
    assert float(result.network.gain) == validate.gains[1]
    assert "val_monitor.selection_score" in log.keys()


def test_early_stopping_keeps_a_stable_stretch_over_a_lone_stable_epoch():
    alone, _ = run(validate=ScriptedStability(STRETCH), max_epochs=6, patience=10)
    validate = ScriptedStability(STRETCH)
    judged, log = run(validate=validate, max_epochs=6, patience=10, neighbors=1)

    # Alone, epoch 2's skill wins; with its neighbors (1 of 3 usable, short of
    # the threshold) it loses to epoch 6 (3 of 3, its window shifted inward
    # at the end of the run).
    assert alone.info["best_epoch"] == 2
    assert "usable_fraction" not in alone.info
    assert judged.info["best_epoch"] == 6
    assert judged.info["usable_fraction"] == 1.0
    assert float(judged.network.gain) == validate.gains[5]
    assert {"best_selection_score", "best_epoch", "best_usable_fraction"} <= log.keys()


def test_early_stopping_keeps_a_network_within_the_limits_over_a_more_skilful_one():
    script = [(True, 2), (True, 3), (True, 2), (True, 9), (True, 9), (True, 9)]
    drifts = [1.0, 1.0, 1.0, 9.0, 9.0, 9.0]
    limits = {f"rollout_{DRIFT}": 5.0}

    held, log = run(
        validate=ScriptedDrift(script, drifts),
        max_epochs=6,
        patience=10,
        neighbors=1,
        limits=limits,
    )
    free, _ = run(validate=ScriptedDrift(script, drifts), max_epochs=6, patience=10, neighbors=1)

    # Epochs 4-6 are more skilful, but their windows' bulk flow drifts 9
    # units: held to the limit, epoch 2 is kept.
    assert held.info["best_epoch"] == 2 and free.info["best_epoch"] == 4
    assert [m["best_within_limits"] for _, m in log.records if "best_within_limits" in m][-1] == 1


def test_every_validation_is_reported_with_the_runs_best_so_far():
    reports = []

    run(
        validate=ScriptedStability(STRETCH[:3]),
        max_epochs=3,
        patience=10,
        neighbors=1,
        report=reports.append,
    )

    # Epochs 1-3 share their window (shifted inward at the start), whose
    # pooled rollouts are unstable: on that tie epoch 2's own usable one wins.
    assert [r["best_epoch"] for r in reports] == [1, 2, 2]
    # Epoch 2's window grows from epochs 1-2 to 1-3: provisional until then.
    assert [r["best_usable_fraction"] for r in reports] == pytest.approx([0.0, 0.5, 1 / 3])
    assert [r["rollout_stable_steps"] for r in reports] == [5.0, 10.0, 5.0]


def test_early_stopping_counts_patience_from_the_best_validation_so_far():
    validate = ScriptedStability([(True, 3), (True, 1), (False, 1), (False, 1), (True, 9)])

    result, _ = run(validate=validate, max_epochs=5, patience=2, neighbors=1)

    # Epoch 1 stays best (2 of its 2 nearest usable, then 2 of 3 like epoch
    # 2's window, which it outranks on skill): stop at 3, before epoch 5's
    # skill is ever seen.
    assert len(validate.gains) == 3
    assert result.info["stopped_early"] == 1.0
    assert result.info["best_epoch"] == 1


def test_validates_every_eval_every_epochs_and_after_the_last():
    validate = ScriptedValidation([1.0, 2.0, 3.0])

    result, _ = run(validate=validate, max_epochs=5, eval_every=2)

    assert len(validate.gains) == 3  # epochs 2, 4 and 5
    assert validate.indices == [0, 1, 2]  # the validations', not the epochs'
    assert result.info["best_epoch"] == 5


def test_without_validation_the_last_network_is_returned():
    result, _ = run(max_epochs=3)

    assert result.info["best_epoch"] == 0
    assert "best_selection_score" not in result.info


@pytest.mark.parametrize("bad", [jnp.nan, 1e6])
def test_a_non_finite_or_blown_up_loss_is_divergence(bad):
    def loss(network, batch, key):
        return one_step_loss(network, batch, key) * 0 + bad

    with pytest.raises(DivergenceError, match="diverged"):
        train(
            Gain(jnp.array(1.0)),
            loss,
            WindowSampler(decay_series(), 2),
            config(log_every=100),
            FitHooks(),
        )


class Interrupt(Exception):
    pass


def test_resume_continues_exactly_where_an_interrupted_run_stopped(tmp_path):
    uninterrupted, _ = run(tmp_path / "a", validate=ScriptedValidation([1, 2, 3, 4]))

    def crash_at_epoch_3(network, index, calls=[]):  # noqa: B006 -- counts calls
        calls.append(1)
        if len(calls) == 3:
            raise Interrupt
        return {"selection_score": float(len(calls))}

    with pytest.raises(Interrupt):
        run(tmp_path / "b", validate=crash_at_epoch_3)
    state = json.loads((tmp_path / "b" / STATE_FILE).read_text())
    assert state["epoch"] == 2

    validate = ScriptedValidation([3, 4])
    resumed, log = run(tmp_path / "b", validate=validate)

    assert resumed.info["resumed_at_epoch"] == 2
    assert float(resumed.network.gain) == float(uninterrupted.network.gain)
    # The validations' count goes on from the interruption (what a
    # validation's rollouts draw their seeds from).
    assert validate.indices == [2, 3]
    assert min(step for step, _ in log.records) > state["step"]


def test_a_random_loss_gets_a_new_key_every_step_derived_from_the_seed():
    first, _ = run(loss=noisy_loss, max_epochs=2)
    again, _ = run(loss=noisy_loss, max_epochs=2)
    other_seed, _ = run(loss=noisy_loss, max_epochs=2, seed=1)

    assert float(first.network.gain) == float(again.network.gain)
    assert float(first.network.gain) != float(other_seed.network.gain)


def test_a_resumed_random_loss_draws_the_keys_an_uninterrupted_run_would(tmp_path):
    uninterrupted, _ = run(
        tmp_path / "a", loss=noisy_loss, max_epochs=3, validate=ScriptedValidation([1, 2, 3])
    )

    def crash_at_epoch_2(network, index, calls=[]):  # noqa: B006 -- counts calls
        calls.append(1)
        if len(calls) == 2:
            raise Interrupt
        return {"selection_score": 1.0}

    with pytest.raises(Interrupt):
        run(tmp_path / "b", loss=noisy_loss, max_epochs=3, validate=crash_at_epoch_2)
    resumed, _ = run(
        tmp_path / "b", loss=noisy_loss, max_epochs=3, validate=ScriptedValidation([2, 3])
    )

    assert resumed.info["resumed_at_epoch"] == 1
    assert float(resumed.network.gain) == float(uninterrupted.network.gain)


def test_ema_decay_must_be_a_fraction():
    for bad in (0.0, 1.0, 1.5):
        with pytest.raises(ValueError, match="ema_decay"):
            config(ema_decay=bad)


def test_the_weight_average_is_what_training_returns():
    """At the limits: a decay near 1 barely moves the average off the initial
    weights, a decay near 0 makes it the last weights."""
    raw, _ = run(max_epochs=3)
    slow, _ = run(max_epochs=3, ema_decay=1 - 1e-9)
    fast, _ = run(max_epochs=3, ema_decay=1e-9)

    assert float(raw.network.gain) == pytest.approx(0.5, abs=0.15)  # it did train
    assert float(slow.network.gain) == pytest.approx(1.0, abs=1e-6)
    assert float(fast.network.gain) == pytest.approx(float(raw.network.gain), rel=1e-6)


def test_one_step_of_the_weight_average_is_the_weighted_sum():
    raw, _ = run(max_epochs=1, samples_per_epoch=2)  # one optimizer step
    averaged, _ = run(max_epochs=1, samples_per_epoch=2, ema_decay=0.9)

    expected = 0.9 * 1.0 + 0.1 * float(raw.network.gain)
    assert float(averaged.network.gain) == pytest.approx(expected, rel=1e-6)


def test_validation_and_early_stopping_see_the_weight_average():
    validate = ScriptedValidation([1.0, 2.0])

    result, _ = run(validate=validate, max_epochs=2, ema_decay=1 - 1e-9)

    assert validate.gains == pytest.approx([1.0, 1.0], abs=1e-6)
    assert float(result.network.gain) == pytest.approx(1.0, abs=1e-6)


def test_a_resumed_run_continues_the_weight_average(tmp_path):
    uninterrupted, _ = run(
        tmp_path / "a", validate=ScriptedValidation([1, 2, 3]), max_epochs=3, ema_decay=0.95
    )

    def crash_at_epoch_2(network, index, calls=[]):  # noqa: B006 -- counts calls
        calls.append(1)
        if len(calls) == 2:
            raise Interrupt
        return {"selection_score": 1.0}

    with pytest.raises(Interrupt):
        run(tmp_path / "b", validate=crash_at_epoch_2, max_epochs=3, ema_decay=0.95)
    assert sorted(p.name for p in (tmp_path / "b").glob("ema-*.eqx")) == ["ema-epoch-0001.eqx"]
    resumed, _ = run(
        tmp_path / "b", validate=ScriptedValidation([2, 3]), max_epochs=3, ema_decay=0.95
    )

    assert float(resumed.network.gain) == float(uninterrupted.network.gain)


def test_resume_keeps_the_best_network_from_before_the_interruption(tmp_path):
    run(tmp_path, validate=ScriptedValidation([5.0, 1.0]), max_epochs=2)
    first = Gain(jnp.array(1.0))

    resumed, _ = run(tmp_path, validate=ScriptedValidation([]), max_epochs=2, network=first)

    # Already finished: nothing is trained, the epoch-1 best comes back.
    assert resumed.info["best_epoch"] == 1
    assert float(resumed.network.gain) != 1.0


def test_state_dir_keeps_only_the_current_weights(tmp_path):
    run(tmp_path, validate=ScriptedValidation([1.0, 3.0, 2.0]), max_epochs=3)

    state = json.loads((tmp_path / STATE_FILE).read_text())
    files = sorted(p.name for p in tmp_path.glob("*.eqx"))
    assert files == ["candidate-epoch-0002.eqx", "latest-epoch-0003.eqx"]
    assert {*state["candidate_files"].values(), state["latest_file"]} == set(files)


def test_state_dir_keeps_the_networks_whose_window_is_still_open(tmp_path):
    run(tmp_path, validate=ScriptedStability(STRETCH[:4]), max_epochs=4, neighbors=1)

    # Epochs 1-3 have their final windows, and 3 is the best of them (its
    # window, epochs 2-4, 2 of 3 usable against 1 of 3 for 1's and 2's);
    # epoch 4 would gain a neighbor from a 5th validation.
    state = json.loads((tmp_path / STATE_FILE).read_text())
    assert state["candidate_files"] == {
        "2": "candidate-epoch-0003.eqx",
        "3": "candidate-epoch-0004.eqx",
    }
    files = sorted(p.name for p in tmp_path.glob("*.eqx"))
    assert files == [
        "candidate-epoch-0003.eqx",
        "candidate-epoch-0004.eqx",
        "latest-epoch-0004.eqx",
    ]


def test_resume_keeps_a_network_whose_window_closes_after_the_interruption(tmp_path):
    # Epoch 3 is best (3 of 3 stable around it), settled only by epoch 4.
    script = [(False, 1), (True, 5), (True, 9), (True, 9), (False, 1)]
    uninterrupted = ScriptedStability(script)
    expected, _ = run(tmp_path / "a", validate=uninterrupted, max_epochs=5, neighbors=1)

    def crash_at_epoch_4(network, index, calls=ScriptedStability(script)):  # noqa: B008
        if len(calls.gains) == 3:
            raise Interrupt
        return calls(network, index)

    with pytest.raises(Interrupt):
        run(tmp_path / "b", validate=crash_at_epoch_4, max_epochs=5, neighbors=1)
    resumed, _ = run(
        tmp_path / "b", validate=ScriptedStability(script[3:]), max_epochs=5, neighbors=1
    )

    assert expected.info["best_epoch"] == resumed.info["best_epoch"] == 3
    assert float(resumed.network.gain) == float(expected.network.gain) == uninterrupted.gains[2]


def test_resume_refuses_different_neighbors(tmp_path):
    run(tmp_path, max_epochs=1)

    with pytest.raises(ValueError, match="different configuration"):
        run(tmp_path, max_epochs=1, neighbors=1)


def test_resume_refuses_different_limits(tmp_path):
    run(tmp_path, max_epochs=1)

    with pytest.raises(ValueError, match="different configuration"):
        run(tmp_path, max_epochs=1, limits={f"rollout_{DRIFT}": 5.0})


def test_resume_refuses_a_different_configuration(tmp_path):
    run(tmp_path, max_epochs=1)

    with pytest.raises(ValueError, match="different configuration"):
        run(tmp_path, max_epochs=1, learning_rate=0.5)
