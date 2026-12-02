"""The probabilistic climatology: the reference forecast of the CRPS skill
score (CRPSS), reported, not ranked (CLAUDE.md, "Data analysis"; README,
"Forecast evaluation").

A CRPS says how far a forecast is from the truth; whether that is good
depends on what a forecast that knows nothing of the context would score.
The mean field (`models/baselines.py`) answers that for a point forecast
but is a weak reference for an ensemble: as one member its CRPS is its
absolute error (0.64 on the validation dataset), where an ensemble drawn
from the flow's climatological distribution scores 0.48. That ensemble is
the standard reference of a CRPSS (WeatherBench 2's "probabilistic
climatology"; ECMWF's headline ensemble score is the lead time at which
the CRPSS of 850 hPa temperature falls to 25%): `skill_score` is
1 - CRPS / the climatology's, above 0 where the forecast beats it.

Its members are every `member_stride`-th frame of every training dataset,
from frame 0, the same ensemble at every lead time and start: an
unconditional climatology. WeatherBench 2 conditions its members on the
date (the same day of 30 past years), since the atmosphere has a seasonal
cycle; this flow has none (README, "Stationarity check"), so its members
need no aligning, which the training records couldn't give anyway (the
shortest has 907 frames, the validation dataset 917). The field
decorrelates within 6-11 frames (README, "Temporal autocorrelation"), so
frames 10 apart are nearly independent draws and denser ones add little:
with every 20th frame instead of every 10th, a validation frame's CRPS
moved by at most 0.003.

Its CRPS against every scored frame of a held-out dataset (`ReferenceCrps`,
from the `reference_crps` DVC stage) is the fair estimate (Ferro 2014): the
members' mean E|X - y| less half their mean |X - X'| over every distinct
pair, unbiased for the CRPS of the distribution they are drawn from, like
a forecast's (`metrics.CrpsAccumulator`, which uses the cycle of its
members), so an ensemble of any size is compared with the same reference.
The pair term is exact, computed from the members sorted per element
(`half_pair_term`); the differences are taken in float32 and summed in
float64, and both are averaged over channels and pixels in units of the
training std, as the forecasts' CRPS is.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, model_validator

# Frames read from the store at a time (the zarr store's chunks hold 32).
DEFAULT_CHUNK_T = 32
# Members per step of E|X - y|: bounds its float32 temporary (64 frames of
# the validation grid are ~75 MB).
MEMBER_CHUNK = 64


def read_members(
    arrays: Sequence, stride: int, scale, chunk_t: int = DEFAULT_CHUNK_T
) -> np.ndarray:
    """Every `stride`-th frame, from frame 0, of each (T, C, Nx, Ny) array in
    turn, divided by the per-channel `scale`: the climatology's members,
    (M, C, Nx, Ny) float32, read `chunk_t` frames at a time."""
    if stride < 1:
        raise ValueError(f"stride must be >= 1, got {stride}")
    scale = np.asarray(scale, dtype=np.float32).reshape(1, -1, 1, 1)
    parts = []
    for array in arrays:
        for start in range(0, array.shape[0], chunk_t):
            block = np.asarray(array[start : start + chunk_t], dtype=np.float32)
            parts.append(block[(-start) % stride :: stride] / scale)
    return np.concatenate(parts)


def half_pair_term(members: np.ndarray) -> np.ndarray:
    """Half the members' mean absolute difference over every distinct pair,
    per element: sum over i < j of |x_i - x_j|, over M (M - 1), in float64.
    From the members sorted along axis 0, where that sum is
    sum_i (2i - M - 1) x_(i) for i = 1..M, so it costs a sort, not M^2
    differences."""
    m = len(members)
    if m < 2:
        raise ValueError(f"the pair term needs at least 2 members, got {m}")
    ordered = np.sort(members, axis=0)
    total = np.zeros(members.shape[1:])
    for i, member in enumerate(ordered):
        total += (2 * i + 1 - m) * member.astype(np.float64)
    return total / (m * (m - 1))


def frame_crps(members: np.ndarray, half_pairs: np.ndarray, frame: np.ndarray) -> float:
    """The fair CRPS of the ensemble `members` (M, ...) against one `frame`
    (...), both already scaled, given the members' `half_pair_term`:
    averaged over the frame's elements."""
    error = np.zeros(frame.shape)
    for k in range(0, len(members), MEMBER_CHUNK):
        error += np.abs(members[k : k + MEMBER_CHUNK] - frame).sum(axis=0, dtype=np.float64)
    return float((error / len(members) - half_pairs).mean())


def climatology_crps(
    members: np.ndarray, truth, first_frame: int, scale, chunk_t: int = DEFAULT_CHUNK_T
) -> np.ndarray:
    """The CRPS of the ensemble `members` (`read_members`) against every
    frame of `truth` (T, C, Nx, Ny) from `first_frame` on, divided by the
    same `scale`: (T - first_frame,), index 0 = frame `first_frame`."""
    half_pairs = half_pair_term(members)
    scale = np.asarray(scale, dtype=np.float32).reshape(1, -1, 1, 1)
    crps = []
    for start in range(first_frame, truth.shape[0], chunk_t):
        block = np.asarray(truth[start : start + chunk_t], dtype=np.float32) / scale
        crps.extend(frame_crps(members, half_pairs, frame) for frame in block)
    return np.array(crps)


def skill_score(crps, reference) -> np.ndarray:
    """The CRPS skill score 1 - crps / reference, elementwise: 1 for a
    perfect forecast, 0 for one as good as the reference, below 0 for a
    worse one; NaN where the forecast's CRPS is (it blew up)."""
    return 1.0 - np.asarray(crps, dtype=np.float64) / np.asarray(reference, dtype=np.float64)


class ReferenceCrps(BaseModel):
    """The probabilistic climatology's CRPS (see the module docstring)
    against every frame of `dataset` from `first_frame` on (`crps`, index
    0 = frame `first_frame`), in units of the per-channel `scale`, its
    `n_members` members every `member_stride`-th frame of
    `source_datasets`."""

    model_config = ConfigDict(frozen=True)

    dataset: str
    first_frame: int = Field(ge=0)
    crps: list[float]
    scale: list[float]
    member_stride: int = Field(gt=0)
    n_members: int = Field(ge=2)
    source_datasets: list[str]

    @model_validator(mode="after")
    def _check_consistent(self) -> ReferenceCrps:
        if not self.crps or not all(math.isfinite(v) and v > 0 for v in self.crps):
            raise ValueError("crps must be non-empty, finite and > 0")
        if not self.scale or not all(math.isfinite(v) and v > 0 for v in self.scale):
            raise ValueError("scale must be non-empty, finite and > 0")
        if not self.source_datasets:
            raise ValueError("source_datasets must not be empty")
        if self.dataset in self.source_datasets:
            raise ValueError(f"the members include the scored dataset {self.dataset!r}")
        return self

    def check_source(self, train_datasets: Sequence[str], test_dataset: str) -> None:
        """Raise ValueError unless the members came from exactly the
        training datasets, and never from the held-out test dataset."""
        if test_dataset in self.source_datasets:
            raise ValueError(f"the reference's members include the test dataset {test_dataset!r}")
        if set(train_datasets) != set(self.source_datasets):
            raise ValueError(
                f"the reference's members came from {sorted(self.source_datasets)}, but the "
                f"training datasets are {sorted(train_datasets)}"
            )

    def check_scores(self, n_frames: int, first_frame: int, scale) -> None:
        """Raise ValueError unless it scores what a forecast of an
        `n_frames`-frame dataset with `first_frame` frames of context is
        scored on, in the same units (a stale reference: `dvc repro`)."""
        if first_frame != self.first_frame or n_frames - first_frame != len(self.crps):
            raise ValueError(
                f"the reference covers frames {self.first_frame}-"
                f"{self.first_frame + len(self.crps) - 1}, the forecast is scored on "
                f"{first_frame}-{n_frames - 1}"
            )
        if not np.array_equal(np.asarray(scale, dtype=np.float64), np.asarray(self.scale)):
            raise ValueError(f"the reference is in units of {self.scale}, the scores of {scale}")

    def at(self, starts: Sequence[int], leads: int) -> np.ndarray:
        """Its CRPS at the frames a forecast from each of `starts` scores at
        lead times 1..`leads` (row per start), the start's own frame being
        lead 1; raises if they run past its frames."""
        crps = np.asarray(self.crps)
        index = np.asarray(starts)[:, None] - self.first_frame + np.arange(leads)[None, :]
        if index.size and (index.min() < 0 or index.max() >= len(crps)):
            raise ValueError(f"starts {list(starts)} x {leads} leads run past the reference")
        return crps[index]

    def to_the_end(self, starts: Sequence[int], steps: int) -> tuple[np.ndarray, np.ndarray]:
        """Per lead, from lead 1 to the end of its frames from the earliest
        of `starts` (at most `steps` leads), its CRPS averaged over the
        starts whose frames reach that lead, and how many do: the reference
        of a curve of `steps`-step rollouts pooled the same way
        (`pooled.PooledRollouts.crps`)."""
        crps = np.asarray(self.crps)
        offsets = np.asarray(starts) - self.first_frame
        if offsets.min() < 0 or offsets.max() >= len(crps):
            raise ValueError(f"starts {list(starts)} lie outside the reference's frames")
        lengths = np.minimum(len(crps) - offsets, steps)
        total, count = np.zeros(lengths.max()), np.zeros(lengths.max())
        for offset, length in zip(offsets, lengths):
            total[:length] += crps[offset : offset + length]
            count[:length] += 1
        return total / count, count

    @property
    def mean(self) -> float:
        """Its CRPS averaged over every scored frame."""
        return float(np.mean(self.crps))

    def save(self, path: Path | str) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(self.model_dump_json(indent=2) + "\n")

    @classmethod
    def load(cls, path: Path | str) -> ReferenceCrps:
        return cls.model_validate_json(Path(path).read_text())

    @classmethod
    def from_config(cls, evaluation, data) -> ReferenceCrps:
        """The reference the `evaluation` config's `reference.path` names,
        refused unless it scores `data`'s validation dataset with members
        from exactly its training datasets."""
        reference = cls.load(evaluation.reference.path)
        reference.check_source(data.train_datasets, data.test_dataset)
        if reference.dataset != data.val_dataset:
            raise ValueError(
                f"{evaluation.reference.path} scores {reference.dataset!r}, the validation "
                f"dataset is {data.val_dataset!r}: recompute it (dvc repro)"
            )
        if reference.member_stride != evaluation.reference.member_stride:
            raise ValueError(
                f"{evaluation.reference.path} has members every {reference.member_stride} "
                f"frames, the config {evaluation.reference.member_stride}: recompute it (dvc repro)"
            )
        return reference


def reference_crps(
    members: np.ndarray,
    truth,
    dataset: str,
    first_frame: int,
    scale,
    member_stride: int,
    source_datasets: Sequence[str],
) -> ReferenceCrps:
    """The `ReferenceCrps` of `members` (`read_members` of
    `source_datasets` every `member_stride` frames, in units of `scale`)
    against `truth`, the frames of `dataset`, from `first_frame` on."""
    return ReferenceCrps(
        dataset=dataset,
        first_frame=first_frame,
        crps=climatology_crps(members, truth, first_frame, scale).tolist(),
        scale=[float(v) for v in scale],
        member_stride=member_stride,
        n_members=len(members),
        source_datasets=list(source_datasets),
    )


@dataclass(frozen=True)
class ReferenceSkill:
    """A forecast's CRPS skill score against the probabilistic climatology
    per lead (index 0 = lead 1): of the multi-start skill's averaged curve
    (`multistart`, over its leads) and of the pooled rollouts' curve to the
    end of the data (`rollouts`, None without them), each against the
    reference's CRPS at the same starts' frames; and the scalar `scores`
    (`reference_skill`)."""

    multistart: np.ndarray
    rollouts: np.ndarray | None
    scores: dict[str, float]


def reference_skill(
    reference: ReferenceCrps,
    starts: Sequence[int],
    crps: np.ndarray,
    report_leads: Sequence[int],
    rollouts=None,
) -> ReferenceSkill:
    """The CRPS skill scores of a forecast against `reference`, from the
    multi-start skill's per-start curves `crps` (starts x leads, from
    `starts`) and, if given, the pooled rollouts' CRPS to the end of the
    data (`pooled.PooledRollouts`, from the same starts):

    - `multistart_crpss_mean`: 1 - the averaged curve's mean over its leads
      over the reference's at the same frames (the skill score of the mean
      CRPS, as a skill score averages);
    - `multistart_crpss_lead_<n>`: the averaged curve's at the
      `report_leads` that fit;
    - `multistart_crpss_horizon`: how many leads the averaged curve stays
      below the reference's (a NaN, a blown-up forecast, ends it), capped
      at its leads -- where its skill over knowing nothing of the context
      ends, if it does within them.

    The rollouts' per-lead skill score goes with them, a curve rather than
    a score: its later leads average ever fewer, earlier starts."""
    crps = np.asarray(crps, dtype=np.float64)
    curve = crps.mean(axis=0)
    expected = reference.at(starts, crps.shape[1]).mean(axis=0)
    skill = skill_score(curve, expected)
    worse = np.flatnonzero(~(curve < expected))
    scores = {
        "multistart_crpss_mean": float(1.0 - curve.mean() / expected.mean()),
        "multistart_crpss_horizon": float(worse[0] if worse.size else len(curve)),
    }
    for lead in report_leads:
        if 1 <= lead <= len(curve):
            scores[f"multistart_crpss_lead_{lead}"] = float(skill[lead - 1])
    rollout_skill = None
    if rollouts is not None:
        expected, count = reference.to_the_end(rollouts.starts, rollouts.steps)
        if not np.array_equal(count, np.asarray(rollouts.crps_starts)):
            raise ValueError("the rollouts' CRPS doesn't pool the reference's starts per lead")
        rollout_skill = skill_score(rollouts.crps, expected)
    return ReferenceSkill(multistart=skill, rollouts=rollout_skill, scores=scores)
