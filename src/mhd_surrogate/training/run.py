"""One training run: fit the configured model, then score it on validation.

The body of `scripts/training/train.py`, in the package so that the
hyperparameter search (`scripts/training/tune.py`) runs exactly the same
thing in each Ray Tune trial (code run on Ray workers has to be importable
from `src/`). See train.py's docstring for what a run does; the entry points
only differ in where the output directory, run name and tags come from.
"""

from __future__ import annotations

import importlib
import logging
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import jax
import numpy as np
from omegaconf import DictConfig, OmegaConf

import mlflow
from mhd_surrogate.data.grid import grid_spacing
from mhd_surrogate.evaluation.selection import monitored_limits, selection_scores
from mhd_surrogate.evaluation.usable import UsableCheck
from mhd_surrogate.models.base import FitHooks, fit_model
from mhd_surrogate.models.registry import build_model
from mhd_surrogate.training.export import checkpoint_digest, write_metrics
from mhd_surrogate.training.mlflow_model import log_surrogate
from mhd_surrogate.training.mlflow_utils import log_checkpoint_once
from mhd_surrogate.training.startup import configure_process, log_data_version, open_data
from mhd_surrogate.training.tracking import resumed_run_id, save_run_record, tracked_run

log = logging.getLogger(__name__)

# Called with a validation's scores plus the run's best so far
# (`FitHooks.report`) and the MLflow run id (e.g. to report them to Ray Tune).
OnValidation = Callable[[dict[str, float], str], None]


def run_training(
    cfg: DictConfig,
    output_dir: Path,
    log_file: Path | None,
    run_name: str,
    *,
    tags: dict[str, Any] | None = None,
    on_validation: OnValidation | None = None,
) -> dict[str, dict[str, float]]:
    """Fit and score `cfg.model` in an MLflow run; returns the scores by
    prefix (`val`, `train.<dataset>`), none with `evaluation.final=false`
    (the DVC `train` stage, whose `evaluate` stage scores the checkpoint).

    `output_dir` gets the checkpoint (unless `cfg.export.dir` is set) and,
    for an iterative model, `training_state/`; with `cfg.resume` set, the run
    recorded there is continued. `tags` are set on the MLflow run;
    `on_validation` is called after every validation during training.
    """
    log.info("resolved config:\n%s", OmegaConf.to_yaml(cfg))
    configure_process(cfg)

    # `resume` only says where to continue; it isn't part of what's trained
    # (and MLflow wouldn't let a resumed run's params change).
    resolved = OmegaConf.to_container(cfg, resolve=True)
    resolved.pop("resume", None)
    state_dir = output_dir / "training_state"
    run_id = resumed_run_id(state_dir, resolved) if cfg.get("resume") else None
    with tracked_run(
        cfg.mlflow.tracking_uri,
        cfg.mlflow.experiment_name,
        resolved,
        log_file=log_file,
        run_name=run_name,
        run_id=run_id,
    ) as run:
        if tags:
            mlflow.set_tags(tags)
        log_data_version(cfg.normalization.stats_path)
        mlflow.log_param("jax_backend", jax.default_backend())
        log.info("jax devices: %s", jax.devices())

        root, stats = open_data(cfg)
        model = build_model(OmegaConf.to_container(cfg.model, resolve=True))
        train = {name: root[name] for name in cfg.data.train_datasets}
        scale = np.asarray(stats.effective_std(cfg.normalization.std_mode))
        hooks = FitHooks()
        if getattr(model, "iterative", False):
            if run_id is None:
                save_run_record(state_dir, run.info.run_id, resolved)
            report = {}
            if on_validation is not None:
                report["report"] = lambda scores: on_validation(scores, run.info.run_id)
            hooks = FitHooks(
                validate=ValidationMonitor(root[cfg.data.val_dataset], scale, cfg),
                neighbors=cfg.evaluation.stability.neighbors,
                usable_threshold=cfg.evaluation.usable_threshold,
                limits=monitored_limits(cfg.evaluation),
                log_metrics=lambda metrics, step: mlflow.log_metrics(metrics, step=step),
                state_dir=state_dir,
                **report,
            )
        elif run_id is not None:
            raise ValueError(f"resume: {model.name} isn't trained iteratively")
        start = time.perf_counter()
        fit_model(model, train, hooks)
        fit_seconds = time.perf_counter() - start
        mlflow.log_metric("fit_seconds", fit_seconds)
        # A metric, so the runs table sorts by it; the logged model also has
        # it as a param, next to the architecture (`log_surrogate`).
        n_parameters = model.parameter_count()
        mlflow.log_metric("n_parameters", n_parameters)
        # Model-specific fit diagnostics (e.g. DMD's explained variance), if any.
        fit_info = getattr(model, "fit_info", {})
        if fit_info:
            mlflow.log_metrics({f"fit.{k}": v for k, v in fit_info.items()})
        log.info("fitted %s (%d parameters) in %.1f s", model.name, n_parameters, fit_seconds)

        # The DVC `train` stage sets export.dir so the checkpoint and metrics
        # land at a fixed path (dvc.yaml outs); otherwise the run's directory.
        export_dir = Path(cfg.export.dir) if cfg.export.dir else None
        checkpoint = (export_dir or output_dir) / "model"
        model.save(checkpoint)
        check_expected(checkpoint, cfg.export.get("expect_sha256"))
        frame_shape = tuple(next(iter(train.values())).shape[1:])
        # Tagged with the checkpoint's content hash, which ties a later
        # evaluation of it (the DVC `evaluate` stage) back to the logged
        # model; a checkpoint already logged in the experiment isn't logged again.
        model_id = log_checkpoint_once(
            checkpoint,
            lambda: log_surrogate(model, checkpoint, frame_shape, params=resolved["model"]),
        )
        log.info("checkpoint saved to %s, logged as model %s", checkpoint, model_id)

        scores: dict[str, dict[str, float]] = {}
        if cfg.evaluation.final:
            # By name: see training/scoring.py for why.
            scoring = importlib.import_module("mhd_surrogate.training.scoring")
            scores = scoring.score_and_log(model, root, cfg, scale, model_id)
        if export_dir is not None and scores:
            write_metrics(export_dir / "metrics.json", scores)
        if export_dir is not None:
            log.info("exported to %s", export_dir)
        return scores


def check_expected(checkpoint: Path, expected: str | None) -> None:
    """Raise unless the checkpoint directory `checkpoint` has the content
    hash `expected` (`export.expect_sha256`; None: any). The DVC `train`
    stage after a switch retrains the served seed and expects its run's
    `checkpoint_sha256`, so a checkpoint that isn't it stops the stage
    before it is logged, and `dvc repro` locks nothing (docs/data.md,
    "The served seed in the pipeline")."""
    if not expected:
        return
    digest = checkpoint_digest(checkpoint)
    if digest != expected:
        raise ValueError(
            f"the checkpoint {checkpoint} has content hash {digest}, not the expected "
            f"{expected} (export.expect_sha256): it isn't the checkpoint this run must "
            "reproduce"
        )


class ValidationMonitor:
    """`FitHooks.validate` for an iterative model: its selection scores on
    the validation dataset (`evaluation.selection_scores`: the skill from
    the starts of `evaluation.multistart`, a stochastic model's on
    `evaluation.monitor_members` members per start; the rollouts of
    `evaluation.rollouts` from `monitor_starts`, judged against the
    stability threshold and the climatological drift band of
    `evaluation.drift_band`, their medians against the gate's and the
    challenger condition's limits, `selection.monitored_limits`), sampled
    up to `evaluation.monitor_batch` per call. The validation dataset is
    read into memory on first use (~1 GB) instead of from zarr at every
    evaluation; the climatology is loaded once, and refused unless it was
    computed from exactly the training datasets with the band's window (a
    stale one: `dvc repro`)."""

    def __init__(self, series, scale: np.ndarray, cfg: DictConfig) -> None:
        self.series = series
        self.frames: np.ndarray | None = None
        self.scale = scale
        self.dx, self.dy = grid_spacing(series.shape[2], series.shape[3])
        self.context_steps = cfg.data.context_steps
        self.skill_threshold = cfg.evaluation.skill_threshold
        self.report_leads = list(cfg.evaluation.report_leads)
        self.multistart = cfg.evaluation.multistart
        self.members = cfg.evaluation.monitor_members
        self.monitor_batch = cfg.evaluation.monitor_batch
        self.threshold = cfg.evaluation.usable_threshold
        self.rollout_starts = list(cfg.evaluation.rollouts.monitor_starts)
        self.check = UsableCheck.from_config(cfg.evaluation, cfg.data)
        self.limits = monitored_limits(cfg.evaluation)

    def __call__(self, model, index: int) -> dict[str, float]:
        if self.frames is None:
            self.frames = np.asarray(self.series)
        return selection_scores(
            model,
            self.frames,
            self.context_steps,
            self.scale,
            self.skill_threshold,
            self.report_leads,
            self.dx,
            self.dy,
            self.multistart.stride,
            self.multistart.leads,
            self.check,
            rollout_starts=self.rollout_starts,
            validation=index,
            threshold=self.threshold,
            members=self.members,
            member_batch=self.monitor_batch,
            limits=self.limits,
        )
