"""Shared helpers for logging to MLflow."""

from __future__ import annotations

import logging
import math
import time
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

from mlflow.entities import LoggedModelOutput, Metric
from mlflow.models.model import ModelInfo

import mlflow
from mhd_surrogate.training.export import checkpoint_digest

log = logging.getLogger(__name__)

# MLflow's limit on metrics per log_batch call.
MAX_BATCH = 1000


def flatten_for_mlflow(data: dict[str, Any], prefix: str = "") -> dict[str, Any]:
    """Flatten a nested dict into dot-separated keys, for `mlflow.log_params`.

    `mlflow.log_params` takes a flat mapping; a resolved Hydra/OmegaConf
    config is nested (e.g. `{"data": {"dataset": "re16k_t400_0"}}`), so this
    turns that into `{"data.dataset": "re16k_t400_0"}`.
    """
    flat: dict[str, Any] = {}
    for key, value in data.items():
        full_key = f"{prefix}.{key}" if prefix else str(key)
        if isinstance(value, dict):
            flat.update(flatten_for_mlflow(value, full_key))
        else:
            flat[full_key] = value
    return flat


def finite_metrics(metrics: Mapping[str, float]) -> tuple[dict[str, float], list[str]]:
    """Split `metrics` into the finite ones and the names of the rest.

    NaN/inf mark a metric that's undefined for this run (e.g. the oscillation
    period of a forecast with no oscillation); they're left out of MLflow,
    where they would break sorting and plotting, and reported by name instead.
    """
    finite = {k: float(v) for k, v in metrics.items() if math.isfinite(v)}
    return finite, [k for k in metrics if k not in finite]


def log_metric_series(
    key: str, values: Sequence[float], start_step: int = 0, model_id: str | None = None
) -> None:
    """Log `values` as one metric's history, value i at step `start_step + i`,
    in batches rather than one request per step; `model_id` links it to a
    logged model as well as the run."""
    run_id = mlflow.active_run().info.run_id
    timestamp = int(time.time() * 1000)
    metrics = [
        Metric(key, float(v), timestamp, start_step + i, model_id=model_id, run_id=run_id)
        for i, v in enumerate(values)
    ]
    client = mlflow.MlflowClient()
    for i in range(0, len(metrics), MAX_BATCH):
        client.log_batch(run_id, metrics=metrics[i : i + MAX_BATCH])


def logged_model_with_digest(experiment_id: str, digest: str) -> str | None:
    """The newest logged model in the experiment whose checkpoint has
    content hash `digest` (its `checkpoint_sha256` tag), if any."""
    models = mlflow.search_logged_models(
        experiment_ids=[experiment_id],
        filter_string=f"tags.checkpoint_sha256 = '{digest}'",
        order_by=[{"field_name": "creation_time", "ascending": False}],
        max_results=1,
        output_format="list",
    )
    return models[0].model_id if models else None


def run_models(run_id: str) -> set[str]:
    """The logged models the run `run_id` has among its outputs: the ones
    it logged and the ones it reused."""
    outputs = mlflow.MlflowClient().get_run(run_id).outputs
    return {output.model_id for output in (outputs.model_outputs if outputs else [])}


def log_checkpoint_once(checkpoint: Path, log_model: Callable[[], ModelInfo]) -> str:
    """The id of the logged model holding `checkpoint`, logged with
    `log_model()` in the active run -- unless the run's experiment already
    has a logged model of identical content, which the run then reuses
    instead of storing another copy (a DVC re-run reproduces the canonical
    checkpoint bit for bit, ~900 MB each time).

    The run is tagged with the checkpoint's content hash (`checkpoint_sha256`,
    a new logged model too); a reusing run is tagged `reused_logged_model`
    and gets the model as one of its outputs, as if it had logged it. A
    run that has the model among its outputs already (resumed after
    logging it) just returns it."""
    digest = checkpoint_digest(checkpoint)
    mlflow.set_tag("checkpoint_sha256", digest)
    run = mlflow.active_run()
    existing = logged_model_with_digest(run.info.experiment_id, digest)
    if existing is not None and existing in run_models(run.info.run_id):
        # A resumed run saving the checkpoint it already holds (one that
        # stopped after logging it, say in its final scoring).
        log.info("checkpoint identical to this run's logged model %s", existing)
        return existing
    if existing is not None:
        mlflow.set_tag("reused_logged_model", existing)
        mlflow.MlflowClient().log_outputs(run.info.run_id, [LoggedModelOutput(existing, 0)])
        log.info("checkpoint identical to logged model %s: reused, not logged again", existing)
        return existing
    model_id = log_model().model_id
    mlflow.set_logged_model_tags(model_id, {"checkpoint_sha256": digest})
    return model_id
