"""Serve parity: the forecast the service serves is the model's own.

The body of the DVC `serve_parity` stage (`scripts/serving/serve_parity.py`).
It serves the canonical checkpoint's forecast from the validation dataset's
context through the forecast service in process -- the FastAPI app with the
deployment's defaults, the `.npy` stream, the client reading it back
(`serving/app.py`, `stream.py`, `client.py`) -- for every step a request may
ask for: the gate's rollout length (`evaluation.rollouts.steps`), past the
data, which is the service's limit for a gated model. Block by block as it
streams, it compares the forecast with the model's own, its forecast of the
same steps in one call (`offline_forecast`, seed 0 for a generative model),
which the streamed ones must equal: this one, and the gate's first pooled
rollout (`evaluation/pooled.py`, from the same context with seed 0). The
stage's deps are the serving code it runs, so a change to that code re-runs
it (CI's dvc.lock check) and must pass: the serving code is checked against
the real model before it merges, where CI's smoke deploy only has a toy one.

It forecasts on the CPU (the stage runs with JAX_PLATFORMS=cpu), as the
deployed pod does. The service streams the forecast in blocks, and a neural
model's blocks carry its state exactly (`predict_blocks`): what it forecasts
is the same bits (the U-Net baseline's frames, a latent model's latents). A
latent model's frames are decoded a block at a time, which rounds differently
from decoding the whole forecast at once: 8.7e-6 of the truth's standard
deviation for the canonical flow matching, and nothing feeds back from the
frames, so it doesn't compound. (Hankel DMD's blocks: 5.2e-6, every frame
computed from the starting state.) The tolerance (1e-4,
`configs/serving/default.yaml`) is over ten times that, so a change to the
block arithmetic passes and a change in what the service serves doesn't: a
model that fails here serves another forecast for real, and the fix is in its
`predict_blocks`, not the tolerance.
The test dataset is never opened.
"""

from __future__ import annotations

import logging
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import zarr
from fastapi.testclient import TestClient
from omegaconf import DictConfig, OmegaConf

from mhd_surrogate.evaluation.protocol import (
    ForecastModel,
    check_readable,
    check_window,
    predict_member,
    split_context,
)
from mhd_surrogate.models.registry import load_model
from mhd_surrogate.serving.app import create_app
from mhd_surrogate.serving.client import ForecastClient
from mhd_surrogate.serving.fetch import FetchedModel
from mhd_surrogate.serving.schemas import ServeSettings
from mhd_surrogate.training.export import write_metrics
from mhd_surrogate.training.startup import configure_process

log = logging.getLogger(__name__)

VERDICT_FILE = "serve_parity.json"


@dataclass(frozen=True)
class ParityResult:
    """The largest difference between the served and the offline forecast,
    in units of the truth's standard deviation, over `steps` steps."""

    max_difference: float
    tolerance: float
    steps: int

    @property
    def passed(self) -> bool:
        return self.max_difference <= self.tolerance

    def verdict(self) -> dict[str, float]:
        return {
            "passed": float(self.passed),
            "max_difference": self.max_difference,
            "tolerance": self.tolerance,
            "steps": float(self.steps),
        }


def offline_forecast(model: ForecastModel, context: np.ndarray, n_steps: int) -> np.ndarray:
    """`model`'s forecast of `n_steps` from the last `window` frames of
    `context` in one call, as the evaluation protocol makes it (seed 0 for
    a stochastic model, `protocol.predict_member`): the forecast its
    streamed ones (`evaluation/rollout.py`'s `rollout_blocks`) must equal."""
    visible = np.asarray(context[len(context) - model.window :])
    prediction = np.asarray(predict_member(model, visible, n_steps, seed=0))
    expected = (n_steps, *np.shape(context)[1:])
    if prediction.shape != expected:
        raise ValueError(f"model predicted shape {prediction.shape}, expected {expected}")
    return prediction


def largest_difference(served: Iterable[np.ndarray], offline: np.ndarray, scale: float) -> float:
    """The largest pointwise difference between a forecast `served` in
    consecutive blocks and `offline`, in units of `scale`, each block
    compared as it comes, so the served forecast is never held whole. NaN
    in either makes it NaN, which no tolerance passes."""
    largest = 0.0
    first, steps = 0, len(offline)
    for block in served:
        last = first + len(block)
        if last > steps:
            raise ValueError(f"the served forecast runs past the offline one's {steps} steps")
        largest = np.maximum(largest, np.max(np.abs(block - offline[first:last]), initial=0.0))
        first = last
    if first != steps:
        raise ValueError(f"the served forecast has {first} of the offline one's {steps} steps")
    return float(largest) / scale


def served_blocks(
    model: ForecastModel, frame_shape: tuple[int, ...], context: np.ndarray, n_steps: int
) -> Iterator[np.ndarray]:
    """`model`'s forecast of `n_steps` from `context` as the service serves
    it, block by block: through the app (in process; FastAPI's TestClient is
    its ASGI transport, which hands over the response once it is complete),
    with the deployment's settings but the step limit, streamed and read
    back by the client. One member, seed 0, the protocol's
    (`offline_forecast`), asked for explicitly: a request without seeds gets
    seeds derived from its context."""
    fetched = FetchedModel(
        model_uri="in-process",
        name=model.name,
        version=None,
        model_id="in-process",
        model_type=model.name,
        checkpoint_sha256="",
        source_commit=None,
        validated_steps=n_steps,
        frame_shape=frame_shape,
    )
    settings = ServeSettings(model_dir=".", max_context_frames=max(len(context), 1))
    with TestClient(create_app(model, fetched, settings)) as http:
        for _, block in ForecastClient(http=http).forecast_blocks(context, n_steps, seeds=[0]):
            yield block


def serve_parity(
    model: ForecastModel, series, context_steps: int, n_steps: int, tolerance: float
) -> ParityResult:
    """Compare `model`'s served forecast of `n_steps` from the end of the
    first `context_steps` steps of `series` with its one-call forecast
    (`offline_forecast`), in units of the standard deviation of the truth,
    the rest of `series`; `n_steps` may run past it."""
    check_window(model.window, context_steps)
    context, targets = split_context(series, context_steps)
    scale = float(np.std(np.asarray(targets)))
    context = np.asarray(context, dtype=np.float32)
    offline = offline_forecast(model, context, n_steps)
    served = served_blocks(model, tuple(series.shape[1:]), context, n_steps)
    return ParityResult(largest_difference(served, offline, scale), tolerance, n_steps)


def run_parity(cfg: DictConfig) -> ParityResult:
    """Check the checkpoint `cfg.checkpoint` from the validation dataset's
    context over the gate's rollout length (`cfg.evaluation.rollouts.steps`)
    and write the verdict to `<cfg.export.dir>/serve_parity.json`, failing
    or not."""
    if not cfg.checkpoint or not cfg.export.dir:
        raise ValueError("checkpoint=<checkpoint directory> and export.dir=<dir> are required")
    configure_process(cfg)
    dataset = cfg.data.val_dataset
    check_readable(dataset, OmegaConf.to_container(cfg.data, resolve=True))
    model = load_model(Path(cfg.checkpoint))
    check_window(model.window, cfg.data.context_steps)
    series = zarr.open_group(store=cfg.data.zarr_store, mode="r")[dataset]
    n_steps = cfg.evaluation.rollouts.steps
    log.info("serving %s's %d-step forecast from %s's context", model.name, n_steps, dataset)
    result = serve_parity(
        model, series, cfg.data.context_steps, n_steps, cfg.serving.parity_tolerance
    )
    path = Path(cfg.export.dir) / VERDICT_FILE
    write_metrics(path, {"val": result.verdict()})
    log.info("wrote %s", path)
    return result
