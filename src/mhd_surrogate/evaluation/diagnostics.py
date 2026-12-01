"""Long-horizon physics diagnostics: does a forecast stay on the attractor?

Compare scalar summaries of the predicted and true series that a model can
get wrong even while its pointwise error is no worse than the unavoidable
decorrelation: kinetic energy, enstrophy, how incompressible the field stays
and whether the small scales survive (smoothing toward the mean kills them).

The spatial spectra check each snapshot's structure; the temporal ones check
the dynamics. The EDA's most robust feature is a coherent, domain-wide
oscillation of ~24-40 steps that shows up as a single sharp peak in the Welch
spectrum of the *domain-averaged* u_y (30-51% of its power in every dataset),
so the temporal scores are computed on the domain-averaged velocity: a model
can have the right spatial statistics at every instant and still drift, damp
or mistime that oscillation. (Welch with the EDA's segment length, since a
held-out series is only ~840 steps long: ~7 segments, so the estimates are
noisy and the frequency resolution coarse.)

Everything works on (T, 2, Nx, Ny) arrays processed `chunk_t` steps at a time,
so a long series is never held in memory in float64 at once. The scoring
summarizes a forecast on the device as it streams (`DeviceSeriesSummary`, a
block of frames at a time, in float32); `series_summary`, in NumPy and
float64, is the reference it is tested against. The scores themselves are
computed from the summaries on the host, in float64.
"""

from __future__ import annotations

import math
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np

from mhd_surrogate.analysis.fields import divergence
from mhd_surrogate.analysis.spectral import interpolated_peak, spectrum_sum, welch_spectrum
from mhd_surrogate.evaluation.quantities import (
    DEFAULT_CHUNK_T,
    device_domain_mean,
    device_energy_and_enstrophy,
    device_gradient,
    enstrophy,
    kinetic_energy,
)

# Re-exported; device_domain_mean lives in quantities.py since the rollouts
# early stopping scores need it too (evaluation/usable.py).
__all__ = ["DEFAULT_CHUNK_T", "device_domain_mean", "enstrophy", "kinetic_energy"]
# Welch segment length in steps, as in the EDA's temporal spectra
# (scripts/analysis/check_spatial_mean_spectrum.py); overlap defaults to half.
NPERSEG = 200
# Channel order of the data; u_x is the streamwise (bulk) flow, u_y carries
# the coherent oscillation.
U_X = 0
U_Y = 1
# Spectral power below this fraction of the true spectrum's peak counts as
# zero. A relative floor (not an absolute epsilon) so a flat forecast, whose
# power is ~0 everywhere, scores a bounded "several decades off" rather than a
# number set by an arbitrary constant.
SPECTRUM_FLOOR_RATIO = 1e-10


def rms_divergence(block: np.ndarray, dx: float, dy: float) -> np.ndarray:
    """Spatial RMS of the divergence per step, shape (t,)."""
    return np.sqrt((divergence(block, dx, dy) ** 2).mean(axis=(1, 2)))


def series_summary(series, dx: float, dy: float, chunk_t: int = DEFAULT_CHUNK_T) -> dict:
    """Per-step energy, enstrophy and RMS divergence (arrays of shape (T,)),
    the per-step domain-averaged velocity (T, C), plus the time-averaged 1D
    spectra along x and y, shape (C, K) each."""
    n = series.shape[0]
    energy, ens, div, mean_velocity = [], [], [], []
    sums = {"x": 0.0, "y": 0.0}
    for start in range(0, n, chunk_t):
        block = np.asarray(series[start : start + chunk_t], dtype=np.float64)
        energy.append(kinetic_energy(block))
        ens.append(enstrophy(block, dx, dy))
        div.append(rms_divergence(block, dx, dy))
        mean_velocity.append(block.mean(axis=(2, 3)))
        sums["x"] = sums["x"] + spectrum_sum(block, 2, dx)
        sums["y"] = sums["y"] + spectrum_sum(block, 3, dy)
    return {
        "energy": np.concatenate(energy),
        "enstrophy": np.concatenate(ens),
        "rms_divergence": np.concatenate(div),
        "mean_velocity": np.concatenate(mean_velocity),
        "spectrum_x": sums["x"] / n,
        "spectrum_y": sums["y"] / n,
    }


def device_spectrum_sum(frames: jax.Array, axis: int, spacing: float) -> jax.Array:
    """`analysis.spectral.spectrum_sum` of (t, C, Nx, Ny) frames on the
    device: the one-sided spectrum along `axis`, averaged over the other
    spatial axis and summed over the t steps, (C, K), in float32."""
    n = frames.shape[axis]
    shape = [1, 1, 1, 1]
    shape[axis] = n
    window = np.hanning(n)
    # Per-cycle PSD as a density per unit angular wavenumber, and the
    # negative frequencies folded onto the positive ones, as in NumPy.
    factor = np.full(n // 2 + 1, spacing / (window**2).sum() / (2 * math.pi))
    factor[1 : -1 if n % 2 == 0 else None] *= 2
    detrended = frames - jnp.mean(frames, axis=axis, keepdims=True)
    transform = jnp.fft.rfft(detrended * window.reshape(shape).astype(np.float32), axis=axis)
    power = jnp.moveaxis(jnp.abs(transform) ** 2, axis, -1) * factor.astype(np.float32)
    return jnp.sum(jnp.mean(power, axis=2), axis=0)


@partial(jax.jit, static_argnames=("dx", "dy"))
def device_frame_summary(frames: jax.Array, dx: float, dy: float) -> dict[str, jax.Array]:
    """What `series_summary` needs of (t, 2, Nx, Ny) frames, reduced on the
    device in float32: per step the energy, enstrophy, RMS divergence and
    domain-mean velocity (`device_domain_mean`'s two parts), and the x and
    y spectra summed over the steps."""
    frames = frames.astype(jnp.float32)
    energy, ens = device_energy_and_enstrophy(frames, dx, dy)
    div = device_gradient(frames[:, 0], dx, 1) + device_gradient(frames[:, 1], dy, 2)
    reference, correction = device_domain_mean(frames)
    return {
        "energy": energy,
        "enstrophy": ens,
        "rms_divergence": jnp.sqrt(jnp.mean(div**2, axis=(1, 2))),
        "mean_reference": reference,
        "mean_correction": correction,
        "spectrum_x": device_spectrum_sum(frames, 2, dx),
        "spectrum_y": device_spectrum_sum(frames, 3, dy),
    }


class DeviceSeriesSummary:
    """`series_summary` of a series fed to it a block of frames on the
    device at a time, in order (`add`), each block reduced there as it
    comes (`device_frame_summary`); `summary()` returns it as
    `series_summary` does, float64 on the host, the spectra summed over the
    blocks in float64. The reductions stay on the device until then."""

    def __init__(self, dx: float, dy: float) -> None:
        self.dx, self.dy = dx, dy
        self._blocks: list[dict] = []

    def add(self, frames) -> None:
        self._blocks.append(device_frame_summary(frames, self.dx, self.dy))

    def summary(self) -> dict[str, np.ndarray]:
        if not self._blocks:
            raise ValueError("no frames added")
        blocks = [jax.tree.map(lambda a: np.asarray(a, np.float64), b) for b in self._blocks]
        n = sum(len(block["energy"]) for block in blocks)

        def steps(key: str) -> np.ndarray:
            return np.concatenate([block[key] for block in blocks])

        return {
            "energy": steps("energy"),
            "enstrophy": steps("enstrophy"),
            "rms_divergence": steps("rms_divergence"),
            "mean_velocity": steps("mean_reference") + steps("mean_correction"),
            "spectrum_x": sum(block["spectrum_x"] for block in blocks) / n,
            "spectrum_y": sum(block["spectrum_y"] for block in blocks) / n,
        }


def log_spectral_distance(predicted: np.ndarray, true: np.ndarray) -> float:
    """Mean |log10(P_pred / P_true)| over channels and nonzero wavenumbers of
    (C, K) spectra: 0 for a perfect spectrum, 0.3 for a factor-2 error.

    Power below `SPECTRUM_FLOOR_RATIO` of each channel's true peak is raised
    to that floor in both spectra, which bounds the distance of a spectrum
    that is (nearly) empty to about 10.
    """
    predicted, true = predicted[:, 1:], true[:, 1:]
    floor = SPECTRUM_FLOOR_RATIO * true.max(axis=1, keepdims=True)
    ratio = np.log10(np.maximum(predicted, floor) / np.maximum(true, floor))
    return float(np.abs(ratio).mean())


def temporal_scores(
    predicted: np.ndarray, true: np.ndarray, nperseg: int = NPERSEG, noverlap: int | None = None
) -> dict[str, float]:
    """Scores comparing the Welch spectra of two (T, C) domain-averaged
    velocity series:

    - `temporal_u_x_lsd`, `temporal_u_y_lsd`: log-spectral distance per channel.
    - `u_y_period_error`: relative error of the dominant period of u_y (the
      EDA's coherent oscillation), peak refined between bins; nan if the
      forecast has no oscillation (zero power) or its spectrum peaks at the
      lowest nonzero frequency (the longest period a segment resolves) where
      the truth's doesn't: that is a slow drift, not a period (it used to
      read as 200 / 25.6 - 1 = 6.806 for every drifting U-Net).
    - `u_y_peak_power_ratio`: predicted over true power at that peak, below 1
      when the oscillation is damped.
    - `u_x_mean_offset`, `u_y_mean_offset`: |time mean of the predicted
      domain-mean velocity minus the truth's|, per channel, in units of the
      truth's own std over time -- how far the forecast's bulk streamwise
      flow (u_x) or net cross-stream flow (u_y) has drifted (~0 for a
      forecast on the truth's mean; for u_y, the truth's coherent
      oscillation is 1 std).
    - `u_x_mean_std_ratio`, `u_y_mean_std_ratio`: the predicted domain-mean
      velocity's std over time over the truth's: above 1 when it wanders
      more than the truth varies, below 1 when it is damped.
    """
    noverlap = nperseg // 2 if noverlap is None else noverlap
    omega, pred_power = None, []
    true_power = []
    for c in range(predicted.shape[1]):
        omega, p = welch_spectrum(predicted[:, c], nperseg, noverlap)
        pred_power.append(p)
        true_power.append(welch_spectrum(true[:, c], nperseg, noverlap)[1])
    pred_power, true_power = np.stack(pred_power), np.stack(true_power)

    pred_omega, pred_peak = interpolated_peak(omega, pred_power[U_Y])
    true_omega, true_peak = interpolated_peak(omega, true_power[U_Y])
    # A forecast peaking in the lowest nonzero bin where the truth doesn't is
    # drifting rather than oscillating.
    drifting = int(np.argmax(pred_power[U_Y][1:])) == 0 < int(np.argmax(true_power[U_Y][1:]))
    if pred_peak <= SPECTRUM_FLOOR_RATIO * true_peak or drifting:
        # No oscillation at all, or only a drift: the period is undefined.
        period_error = float("nan")
    else:
        # period = 2 pi / omega, so the relative period error is |true/pred - 1|.
        period_error = float(abs(true_omega / pred_omega - 1.0))
    return {
        "temporal_u_x_lsd": log_spectral_distance(pred_power[:1], true_power[:1]),
        "temporal_u_y_lsd": log_spectral_distance(pred_power[U_Y:], true_power[U_Y:]),
        "u_y_period_error": period_error,
        "u_y_peak_power_ratio": float(pred_peak / true_peak),
        **mean_drift_scores(predicted[:, U_X], true[:, U_X], "u_x"),
        **mean_drift_scores(predicted[:, U_Y], true[:, U_Y], "u_y"),
    }


def mean_drift_scores(predicted: np.ndarray, true: np.ndarray, channel: str) -> dict[str, float]:
    """`<channel>_mean_offset` and `<channel>_mean_std_ratio` (see
    `temporal_scores`) of two (T,) domain-mean series of `channel`."""
    predicted = np.asarray(predicted, dtype=np.float64)
    true = np.asarray(true, dtype=np.float64)
    scale = true.std()
    return {
        f"{channel}_mean_offset": float(abs(predicted.mean() - true.mean()) / scale),
        f"{channel}_mean_std_ratio": float(predicted.std() / scale),
    }


def compare_diagnostics(
    prediction,
    target,
    dx: float,
    dy: float,
    chunk_t: int = DEFAULT_CHUNK_T,
    nperseg: int = NPERSEG,
) -> dict[str, float]:
    """Flat dict of long-horizon scores (ready for `mlflow.log_metrics`):

    - `energy_rel_error`, `enstrophy_rel_error`: |mean_pred - mean_true| /
      mean_true of the time-averaged value.
    - `divergence_ratio`: predicted over true time-mean RMS divergence (the
      DNS field is only approximately divergence-free on this grid, so the
      target's own value is the reference, not zero).
    - `spectrum_x_lsd`, `spectrum_y_lsd`: log-spectral distance of the
      time-averaged spectra.
    - the `temporal_scores` of the domain-averaged velocity (Welch segments of
      `nperseg` steps).
    """
    pred = series_summary(prediction, dx, dy, chunk_t)
    true = series_summary(target, dx, dy, chunk_t)
    return compare_summaries(pred, true, nperseg)


def compare_summaries(pred: dict, true: dict, nperseg: int = NPERSEG) -> dict[str, float]:
    """`compare_diagnostics` of two `series_summary` results, for a caller
    that also needs the summaries themselves."""
    return {
        **field_scores(pred, true),
        **temporal_scores(pred["mean_velocity"], true["mean_velocity"], nperseg),
    }


def field_scores(pred: dict, true: dict) -> dict[str, float]:
    """The scores of `compare_diagnostics` that compare the fields' own
    statistics, of two `series_summary` results of any length: the energy
    and enstrophy errors, the divergence ratio and the spectrum distances
    (not the `temporal_scores` of the domain-mean series, whose Welch
    segments need `nperseg` steps)."""

    def rel_error(key: str) -> float:
        return float(abs(pred[key].mean() - true[key].mean()) / true[key].mean())

    return {
        "energy_rel_error": rel_error("energy"),
        "enstrophy_rel_error": rel_error("enstrophy"),
        "divergence_ratio": float(pred["rms_divergence"].mean() / true["rms_divergence"].mean()),
        "spectrum_x_lsd": log_spectral_distance(pred["spectrum_x"], true["spectrum_x"]),
        "spectrum_y_lsd": log_spectral_distance(pred["spectrum_y"], true["spectrum_y"]),
    }
