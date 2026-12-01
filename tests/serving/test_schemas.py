import hashlib

import numpy as np
import pytest

from mhd_surrogate.serving.schemas import MAX_SEED, ForecastParams, context_seeds


def frames(n=2, offset=0.0):
    return np.random.default_rng(0).normal(size=(n, 2, 5, 4)).astype(np.float32) + offset


def test_context_seeds_are_consecutive_from_the_frames_hash():
    context = frames()
    digest = hashlib.sha256(repr(context.shape).encode() + context.tobytes()).digest()
    first = int.from_bytes(digest[:4], "little")

    assert context_seeds(context, 3) == [(first + m) % 2**32 for m in range(3)]
    # The same context, the same seeds; the first of a larger ensemble are
    # a smaller one's.
    assert context_seeds(context.copy(), 5)[:3] == context_seeds(context, 3)


def test_context_seeds_depend_on_every_frame_and_on_the_shape_and_wrap_at_32_bits():
    context = frames()
    changed = context.copy()
    changed[0, 1, 2, 3] += 1e-6

    assert context_seeds(changed, 1) != context_seeds(context, 1)
    assert context_seeds(context.reshape(2, 2, 4, 5), 1) != context_seeds(context, 1)
    # Little-endian float32 whatever the input's dtype or byte order.
    assert context_seeds(context.astype(">f4"), 2) == context_seeds(context, 2)
    assert context_seeds(context.astype(np.float64), 2) == context_seeds(context, 2)
    assert all(0 <= seed <= MAX_SEED for seed in context_seeds(context, 2**10))


def test_seeds_come_by_wrapping_past_the_largest_32_bit_seed(monkeypatch):
    class Digest:
        def digest(self):
            return (MAX_SEED).to_bytes(4, "little") + bytes(28)

    monkeypatch.setattr(hashlib, "sha256", lambda data: Digest())

    assert context_seeds(frames(), 3) == [MAX_SEED, 0, 1]


def test_a_request_asks_for_seeds_or_members():
    assert ForecastParams(n_steps=1).n_members == 1
    assert ForecastParams(n_steps=1, seeds=None).n_members == 1
    assert ForecastParams(n_steps=1, members=4).n_members == 4
    assert ForecastParams(n_steps=1, seeds=[3, 5]).n_members == 2
    with pytest.raises(ValueError, match="seeds or members, not both"):
        ForecastParams(n_steps=1, seeds=[3], members=1)
