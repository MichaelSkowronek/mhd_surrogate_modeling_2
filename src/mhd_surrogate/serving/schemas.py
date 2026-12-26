"""The forecast API's request parameters, responses and settings.

Shared by the server (`serving/app.py`) and its client (`serving/client.py`),
so both validate against the same definitions.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
from pydantic import BaseModel, Field, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

# Seeds are 32-bit, like the seeds `rollout.block_seed` draws.
MAX_SEED = 2**32 - 1
# Marks a synthetic request (a smoke check), kept out of the ML metrics.
PROBE_HEADER = "X-Probe"


class ForecastParams(BaseModel):
    """`POST /v1/forecast` query parameters: `n_steps` frames for each of
    `seeds` (a stochastic model's samples; a deterministic model forecasts
    one member whatever the seeds), or, without seeds, for `members` (1 if
    None) seeds derived from the context (`context_seeds`), streamed
    `block_steps` frames per record (the server's default if None)."""

    n_steps: int = Field(ge=1)
    seeds: list[int] | None = Field(default=None, min_length=1)
    members: int | None = Field(default=None, ge=1)
    block_steps: int | None = Field(default=None, ge=1)

    @field_validator("seeds")
    @classmethod
    def _distinct_32_bit(cls, seeds: list[int] | None) -> list[int] | None:
        if seeds is None:
            return seeds
        if len(set(seeds)) != len(seeds):
            raise ValueError("seeds must be distinct")
        if not all(0 <= seed <= MAX_SEED for seed in seeds):
            raise ValueError(f"seeds must be between 0 and {MAX_SEED}")
        return seeds

    @model_validator(mode="after")
    def _seeds_or_members(self) -> ForecastParams:
        if self.seeds is not None and self.members is not None:
            raise ValueError("give seeds or members, not both")
        return self

    @property
    def n_members(self) -> int:
        """How many seeds the request asks for."""
        return len(self.seeds) if self.seeds is not None else self.members or 1


def context_seeds(frames: np.ndarray, n: int) -> list[int]:
    """The seeds of a request without any: `n` consecutive 32-bit seeds
    from the SHA-256 of `frames`, the context frames the model sees (its
    last `window`), as little-endian float32 with their shape.

    A step's noise comes from the seed and the step's index, so one seed
    for every request -- the old default, seed 0 -- replays one noise
    sequence from every context, and a model's failures follow the seed
    (flow matching run 1's seed 0 failed 3000 steps from 10 of 16 starts,
    about twice the average seed's rate). Derived from the context, each
    context draws its own noise, as the final scoring's pooled rollouts
    sample it (every start its own seeds), and the same context gets the
    same forecast. Consecutive, so the first `m` of a larger ensemble are
    the ensemble of `m`. The server returns them (`X-Seeds`): a request
    with them as `seeds` reproduces the forecast."""
    frames = np.ascontiguousarray(frames, dtype="<f4")
    digest = hashlib.sha256(repr(frames.shape).encode() + frames.tobytes()).digest()
    first = int.from_bytes(digest[:4], "little")
    return [(first + m) % (MAX_SEED + 1) for m in range(n)]


class Limits(BaseModel):
    """What one request may ask for: `max_steps` forecast steps (by default
    the length of the rollouts the model's gate judged), `max_members`
    seeds, `max_total_steps` steps over all the members it forecasts (None:
    no such limit), `max_context_frames` context frames (extra leading
    frames are ignored, as under the forecast protocol), `max_block_steps`
    frames per streamed record (`default_block_steps` if not asked)."""

    max_steps: int
    max_members: int
    max_total_steps: int | None = None
    max_context_frames: int
    default_block_steps: int
    max_block_steps: int


class ModelInfo(BaseModel):
    """`GET /v1/model`: the model served (see `serving/fetch.py`'s
    `FetchedModel`), what it needs as context (`window` frames of
    `frame_shape`, float32, raw units), whether seeds give different
    members (`stochastic`), the commits of its training run and of the
    server's image, and the request limits."""

    name: str
    version: str | None
    model_id: str
    model_type: str
    checkpoint_sha256: str
    window: int
    frame_shape: tuple[int, int, int]
    stochastic: bool
    source_commit: str | None
    image_commit: str | None
    limits: Limits


class ServeSettings(BaseSettings):
    """The server's settings, from `MHD_SERVE_*` environment variables.

    `model_dir` is where `serving/fetch.py` fetched the model to.
    `max_steps` overrides the gate's validated horizon (required for a model
    without one). `max_total_steps` limits how long one request can hold the
    server, whose members are forecast one after another; how long that is
    depends on the model and the machine, so the deployment sets it.
    `max_inflight` forecasts run at a time; more get 503: a forecast keeps
    every CPU core busy, so a pod serves one at a time and scales by
    replicas. `jax_cache_dir` enables JAX's persistent compilation cache
    there (`utils/jax_cache.py`).
    """

    model_config = SettingsConfigDict(env_prefix="MHD_SERVE_")

    model_dir: Path
    max_steps: int | None = Field(default=None, ge=1)
    max_members: int = Field(default=16, ge=1)
    max_total_steps: int | None = Field(default=None, ge=1)
    max_context_frames: int = Field(default=80, ge=0)
    default_block_steps: int = Field(default=100, ge=1)
    max_block_steps: int = Field(default=500, ge=1)
    max_inflight: int = Field(default=1, ge=1)
    jax_cache_dir: Path | None = None
    log_level: str = "INFO"
