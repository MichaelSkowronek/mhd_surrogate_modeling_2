"""Render the forecasts the final evaluation saved as fields: a picture of
them under the truth at a few lead times, and a video.

`training/final_evaluation.py` saves them (`save_forecasts`) while it has the
dataset open: no later script may read the test dataset, so its forecasts
can't be made again (`make_forecast_video.py` does that for the others). They
are the served checkpoint's members and the replaced model's forecast, from
the end of the context. All panels share the truth's color scale, fixed for
the whole video, so that decay or blow-up stays visible.

Usage:
    uv run scripts/viz/make_saved_forecast_video.py \\
        outputs/final_evaluation/<date>/<time>/forecasts.zarr --name test
    uv run scripts/viz/make_saved_forecast_video.py <...>/forecasts.zarr --name test \\
        --field u_y --max-steps 1000 --stride 2 --fps 24
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import imageio_ffmpeg
import matplotlib

matplotlib.rcParams["animation.ffmpeg_path"] = imageio_ffmpeg.get_ffmpeg_exe()

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import zarr  # noqa: E402
from make_forecast_video import forecast_limits  # noqa: E402
from matplotlib.animation import FFMpegWriter  # noqa: E402

from mhd_surrogate.analysis.fields import FIELDS, compute_field  # noqa: E402
from mhd_surrogate.data.grid import grid_spacing  # noqa: E402
from mhd_surrogate.utils.logging_config import add_log_level_arg, setup_logging  # noqa: E402

log = logging.getLogger(__name__)

LABELS = {"latent_flow": "flow matching", "hankel_dmd": "Hankel DMD"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("forecasts", type=Path, help="The run's forecasts.zarr")
    parser.add_argument("--name", required=True, help="Of the files: <name>_forecasts_<field>")
    parser.add_argument("--field", choices=sorted(FIELDS), default="vorticity")
    parser.add_argument(
        "--leads", type=int, nargs="+", default=[1, 10, 40, 100, 237], help="The picture's"
    )
    parser.add_argument("--max-steps", type=int, default=237, help="The video's length in steps")
    parser.add_argument("--stride", type=int, default=1, help="Render every Nth lead time")
    parser.add_argument("--fps", type=int, default=12)
    parser.add_argument("--color-sample", type=int, default=30, help="Frames sampled for limits")
    parser.add_argument("--out-dir", type=Path, default=Path("reports"))
    add_log_level_arg(parser)
    return parser.parse_args()


def panel_labels(forecasts: list[dict]) -> list[str]:
    """What each saved forecast is called: its model, numbered where the
    model has several members."""
    models = [forecast["model"] for forecast in forecasts]
    return [
        LABELS.get(model, model)
        + (f", sample {forecast['member'] + 1}" if models.count(model) > 1 else "")
        for model, forecast in zip(models, forecasts, strict=True)
    ]


def main() -> None:
    args = parse_args()
    setup_logging(args.log_level)
    group = zarr.open_group(store=str(args.forecasts), mode="r")
    saved = group.attrs["forecasts"]
    panels = {"truth": group["truth"]}
    panels |= {
        label: group[forecast["array"]]
        for label, forecast in zip(panel_labels(saved), saved, strict=True)
    }
    n_steps, _, nx, ny = group["truth"].shape
    dx, dy = grid_spacing(nx, ny)

    def frame(series, lead: int) -> np.ndarray:
        """The field at `lead` steps after the context, as an image."""
        block = np.asarray(series[lead - 1 : lead]).astype(np.float32)
        return np.rot90(compute_field(block, args.field, dx, dy)[0])

    last = min(args.max_steps, n_steps)
    sampled = np.linspace(1, last, min(args.color_sample, last), dtype=int)
    truth_sample = np.stack([frame(group["truth"], lead) for lead in sampled])
    low, high, _ = forecast_limits(truth_sample, FIELDS[args.field]["symmetric"])
    style = {
        "cmap": FIELDS[args.field]["cmap"],
        "vmin": low,
        "vmax": high,
        "aspect": "auto",
        "interpolation": "antialiased",
    }

    stem = f"{args.name}_forecasts_{args.field}"
    picture = args.out_dir / "figures" / f"{stem}.png"
    video = args.out_dir / "videos" / f"{stem}.mp4"
    for path in (picture, video):
        path.parent.mkdir(parents=True, exist_ok=True)
    draw_picture(panels, frame, [lead for lead in args.leads if lead <= n_steps], style, picture)
    log.info("wrote %s", picture)
    draw_video(panels, frame, range(1, last + 1, args.stride), style, args, video)
    log.info("wrote %s", video)


def stacked_axes(fig, grid, labels):
    """One panel per label, stacked full width: the domain is nine times as
    long as it is wide."""
    axes = [fig.add_subplot(cell) for cell in grid]
    for ax, label in zip(axes, labels, strict=True):
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_ylabel(label, rotation=0, ha="right", va="center", labelpad=8)
    return axes


def draw_picture(panels, frame, leads, style, path: Path) -> None:
    """The truth and every forecast, a block of panels per lead time."""
    fig = plt.figure(figsize=(11, 0.95 * len(leads) * len(panels) + 0.3 * len(leads)))
    blocks = fig.add_gridspec(
        len(leads), 1, hspace=0.12, left=0.18, right=0.99, top=0.985, bottom=0.01
    )
    for block, lead in zip(blocks, leads, strict=True):
        grid = block.subgridspec(len(panels), 1, hspace=0.05)
        axes = stacked_axes(fig, grid, panels)
        axes[0].set_title(f"{lead} step{'s' if lead > 1 else ''} ahead", loc="left", fontsize=11)
        for ax, series in zip(axes, panels.values(), strict=True):
            ax.imshow(frame(series, lead), **style)
    fig.savefig(path, dpi=120)
    plt.close(fig)


def draw_video(panels, frame, leads, style, args, path: Path) -> None:
    """The same panels over the lead times."""
    fig = plt.figure(figsize=(14, 1.45 * len(panels) + 0.5))
    grid = fig.add_gridspec(
        len(panels), 1, hspace=0.06, left=0.14, right=0.99, top=0.93, bottom=0.02
    )
    axes = stacked_axes(fig, grid, panels)
    images = [
        ax.imshow(frame(series, leads[0]), **style)
        for ax, series in zip(axes, panels.values(), strict=True)
    ]
    title = fig.suptitle("")
    writer = FFMpegWriter(fps=args.fps)
    with writer.saving(fig, str(path), dpi=100):
        for lead in leads:
            for image, series in zip(images, panels.values(), strict=True):
                image.set_data(frame(series, lead))
            title.set_text(f"{args.field}, {lead} steps ahead")
            writer.grab_frame()
    plt.close(fig)


if __name__ == "__main__":
    main()
