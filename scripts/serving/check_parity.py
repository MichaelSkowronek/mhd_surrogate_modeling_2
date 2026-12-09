"""Check that a running forecast service serves the model's own forecast.

Sends the validation dataset's context (its first `context_steps` frames,
configs/data/re16k.yaml) to the service, streams back the forecast of
`--steps` steps (by default the most the service allows, its model's
gate-validated horizon), and compares it block by block as it streams with
the forecast the same fetched model makes offline in one call
(`serving/parity.py`'s `offline_forecast`, seed 0). Both must run on the
same JAX backend to agree beyond float rounding: the service in the image
runs on the CPU, so run this with `JAX_PLATFORMS=cpu`. Exits 1 if they
differ by more than `--tolerance` (relative to the truth's standard
deviation; by default the DVC stage's `serving.parity_tolerance`). The DVC
`serve_parity` stage makes the same check in process, on every change to
the serving code (scripts/serving/serve_parity.py); this one is for a
deployed service, over HTTP. The test dataset is never read.

Usage:
    JAX_PLATFORMS=cpu uv run scripts/serving/check_parity.py --model-dir models/served
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import numpy as np
import yaml
import zarr

from mhd_surrogate.evaluation.protocol import check_window, split_context
from mhd_surrogate.models.registry import load_model
from mhd_surrogate.serving.client import ForecastClient
from mhd_surrogate.serving.fetch import MODEL_DIR, checkpoint_path, load_fetched
from mhd_surrogate.serving.parity import largest_difference, offline_forecast
from mhd_surrogate.utils.logging_config import add_log_level_arg, setup_logging

log = logging.getLogger(__name__)


DEFAULT_SERVING_CONFIG = Path("configs/serving/default.yaml")


def parse_args() -> argparse.Namespace:
    serving = yaml.safe_load(DEFAULT_SERVING_CONFIG.read_text())
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--url", default="http://localhost:8000")
    parser.add_argument("--model-dir", type=Path, default=Path("models/served"))
    parser.add_argument("--data-config", type=Path, default=Path("configs/data/re16k.yaml"))
    parser.add_argument(
        "--steps", type=int, default=None, help="Default: the most the service allows"
    )
    parser.add_argument("--block-steps", type=int, default=None)
    parser.add_argument(
        "--tolerance",
        type=float,
        default=serving["parity_tolerance"],
        help="In the truth's stds (default: the serve_parity stage's, %(default)g)",
    )
    add_log_level_arg(parser)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    setup_logging(args.log_level)
    data = yaml.safe_load(args.data_config.read_text())
    series = zarr.open_group(store=data["zarr_store"], mode="r")[data["val_dataset"]]
    context_steps = data["context_steps"]

    fetched = load_fetched(args.model_dir)
    client = ForecastClient(args.url)
    info = client.model_info()
    if info.model_id != fetched.model_id:
        sys.exit(f"the service serves {info.model_id}, {args.model_dir} holds {fetched.model_id}")

    model = load_model(checkpoint_path(args.model_dir / MODEL_DIR))
    check_window(model.window, context_steps)
    n_steps = args.steps or info.limits.max_steps
    context, truth = split_context(series, context_steps)
    scale = float(np.std(np.asarray(truth)))
    context = np.asarray(context, dtype=np.float32)
    offline = offline_forecast(model, context, n_steps)
    log.info("requesting %d steps from %s", n_steps, args.url)
    # Seed 0, the protocol's: without seeds the server derives them from the context.
    blocks = client.forecast_blocks(context, n_steps, seeds=[0], block_steps=args.block_steps)

    difference = largest_difference((block for _, block in blocks), offline, scale)
    print(f"{info.name} version {info.version} ({info.model_id}), {n_steps} steps")
    print(f"max |served - offline| / std(truth): {difference:.3g}")
    if not difference <= args.tolerance:  # NaN included
        sys.exit(f"the served forecast differs from the offline one by more than {args.tolerance}")
    print("parity: ok")


if __name__ == "__main__":
    main()
