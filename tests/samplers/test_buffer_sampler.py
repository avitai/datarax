"""Tests for BufferSampler — replay/reservoir-buffer semantics.

The buffer stores PyTree records (not indices); ``next(value, mask)`` writes
+ samples atomically; the entire body is JIT-traceable through
``jax.lax.cond`` so the buffer composes with ``nnx.jit``-wrapped pipelines.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from flax import nnx

from datarax.core import Maybe
from datarax.samplers.buffer_sampler import BufferSampler, BufferSamplerConfig


def _scalar_spec() -> dict:
    """Element spec for a single scalar float32 record."""
    return {"x": jax.ShapeDtypeStruct(shape=(), dtype=jnp.float32)}


def _scalar(value: float) -> dict:
    return {"x": jnp.asarray(value, dtype=jnp.float32)}


def test_buffer_records_are_stored_then_replayed() -> None:
    """After prefill writes, ``next`` returns a chunk drawn from the buffered records.

    Two-phase semantics:
    1. Pre-warmup (count < prefill): ``next(value)`` returns the input value
       as a length-1 chunk (passthrough).
    2. Post-warmup (count >= prefill): each ``next(value)`` first writes value
       into the buffer (FIFO/reservoir), then samples from the *updated*
       buffer.

    For FIFO + sequential, the post-warmup buffer-write-before-read means each
    sequential read returns the slot just written (slot 0 cycle).
    """
    config = BufferSamplerConfig(
        capacity=4, prefill=4, sample_size=1, read_mode="sequential", write_mode="fifo"
    )
    sampler = BufferSampler(config, element_spec=_scalar_spec(), rngs=nnx.Rngs(0))

    # Warmup: 4 writes to fill the buffer.
    for v in [10.0, 20.0, 30.0, 40.0]:
        sampler.next(_scalar(v))

    # Post-warmup: each next writes value at write_index then reads at read_index.
    # write_index advances 0,1,2,3,0,1,...; read_index advances 0,1,2,3,0,1,...
    # First post-warmup call with v=99 writes 99→slot 0, then reads slot 0 (=99).
    chunk, mask = sampler.next(_scalar(99.0))
    assert float(chunk["x"][0]) == 99.0
    assert bool(mask[0]) is True

    # Buffer after first post-warmup write: [99, 20, 30, 40]; read_index now 1.
    chunk, _ = sampler.next(_scalar(88.0))
    # Second write goes to slot 1 (88), then reads slot 1 (=88).
    assert float(chunk["x"][0]) == 88.0


def test_buffer_fifo_overwrites_oldest_after_capacity() -> None:
    """FIFO write mode evicts the oldest record on overflow (ring-buffer semantics)."""
    config = BufferSamplerConfig(
        capacity=4, prefill=4, sample_size=1, read_mode="sequential", write_mode="fifo"
    )
    sampler = BufferSampler(config, element_spec=_scalar_spec(), rngs=nnx.Rngs(0))

    # 6 writes into capacity=4: positions wrap around, last 4 written are [3,4,5,6].
    for v in [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]:
        sampler.next(_scalar(v))

    # The buffer ring slots 0..3 should hold values [5, 6, 3, 4] after 6 writes
    # at write positions 0,1,2,3,0,1 (FIFO ring overwrites slots 0 and 1).
    contents = sorted(np.asarray(sampler.buffer["x"]).tolist())
    assert contents == [3.0, 4.0, 5.0, 6.0]


def test_buffer_index_spec_returns_chunk_shape() -> None:
    """``index_spec`` declares ``(sample_size, *leaf.shape)`` per leaf — chunk-shaped output."""
    config = BufferSamplerConfig(capacity=8, prefill=4, sample_size=4)
    sampler = BufferSampler(
        config,
        element_spec={"feature": jax.ShapeDtypeStruct(shape=(3,), dtype=jnp.float32)},
        rngs=nnx.Rngs(0),
    )

    spec = sampler.index_spec()

    assert "feature" in spec
    assert spec["feature"].shape == (4, 3)
    assert spec["feature"].dtype == jnp.float32


def test_buffer_next_is_jit_compatible() -> None:
    """The full ``next(value, mask)`` body compiles under ``jax.jit``.

    This is the load-bearing JIT contract — write/read mode branching uses
    ``jax.lax.cond`` so the entire ``next`` body is JIT-traceable.
    """
    config = BufferSamplerConfig(
        capacity=4, prefill=4, sample_size=1, read_mode="sequential", write_mode="fifo"
    )
    sampler = BufferSampler(config, element_spec=_scalar_spec(), rngs=nnx.Rngs(0))

    @nnx.jit
    def jitted_next(buffer_sampler: BufferSampler, value: dict) -> tuple:
        return buffer_sampler.next(value, mask=jnp.array(True))

    # Should not raise during tracing.
    for v in [1.0, 2.0, 3.0, 4.0, 5.0]:
        chunk, mask = jitted_next(sampler, _scalar(v))

    # Final state still consistent.
    assert sampler.count[...] == 4


def test_buffer_invalid_mask_skips_write() -> None:
    """When the input mask is False, the write is skipped entirely (state unchanged)."""
    config = BufferSamplerConfig(
        capacity=4, prefill=4, sample_size=1, read_mode="sequential", write_mode="fifo"
    )
    sampler = BufferSampler(config, element_spec=_scalar_spec(), rngs=nnx.Rngs(0))

    sampler.next(_scalar(1.0), mask=jnp.array(True))
    sampler.next(_scalar(2.0), mask=jnp.array(False))  # should NOT advance

    # Only one valid write happened; count stays at 1.
    assert int(sampler.count[...]) == 1


def test_buffer_rejects_invalid_capacity() -> None:
    with pytest.raises(ValueError, match="capacity"):
        BufferSamplerConfig(capacity=0, prefill=1, sample_size=1)


def test_buffer_rejects_prefill_below_sample_size() -> None:
    """Invariant: ``prefill >= sample_size`` (warmup must cover one full sample)."""
    with pytest.raises(ValueError, match="prefill"):
        BufferSamplerConfig(capacity=10, prefill=2, sample_size=5)


def test_buffer_rejects_sample_size_above_capacity() -> None:
    """Invariant: ``sample_size <= capacity`` (cannot draw more than the buffer holds)."""
    with pytest.raises(ValueError, match="sample_size"):
        BufferSamplerConfig(capacity=4, prefill=4, sample_size=8)


def test_a_missing_capable_field_is_buffered_with_its_presence() -> None:
    """A ``Maybe`` record is two leaves to the buffer: value and presence are replayed together.

    Its spec sits in the sampler's static configuration, so it compares and hashes as a spec.
    """
    spec = {
        "depth": Maybe(jax.ShapeDtypeStruct((2,), jnp.float32), jax.ShapeDtypeStruct((), jnp.bool_))
    }
    config = BufferSamplerConfig(
        capacity=2, prefill=2, sample_size=1, read_mode="sequential", write_mode="fifo"
    )
    sampler = BufferSampler(config, element_spec=spec, rngs=nnx.Rngs(0))
    step = nnx.jit(lambda s, v: s.next(v))

    def record(value: float, present: bool) -> dict:
        return {"depth": Maybe(jnp.full((2,), value, jnp.float32), jnp.asarray(present))}

    step(sampler, record(1.0, True))
    step(sampler, record(0.0, False))
    chunk, _ = step(sampler, record(3.0, True))

    field = chunk["depth"]
    assert isinstance(field, Maybe)
    np.testing.assert_array_equal(field.value, [[3.0, 3.0]])
    np.testing.assert_array_equal(field.present, [True])
    np.testing.assert_array_equal(sampler.buffer.get_value()["depth"].present, [True, False])


def test_buffer_nan_float_mask_is_treated_as_false_under_jit_and_strict_mode() -> None:
    """Float masks containing NaN must drop the record instead of evaluating truthy."""
    config = BufferSamplerConfig(
        capacity=4, prefill=4, sample_size=1, read_mode="sequential", write_mode="fifo"
    )
    sampler = BufferSampler(config, element_spec=_scalar_spec(), rngs=nnx.Rngs(0))

    @nnx.jit
    def step(buf: BufferSampler, record: dict, mask: jax.Array):
        return buf.next(record, mask=mask)

    valid_input = jnp.array(1.0, dtype=jnp.float32)
    nan_input = jnp.array(jnp.nan, dtype=jnp.float32)
    zero_input = jnp.array(0.0, dtype=jnp.float32)

    with (
        jax.debug_nans(True),
        jax.debug_infs(True),
        jax.numpy_dtype_promotion("strict"),
    ):
        _, valid_mask = step(sampler, _scalar(1.0), valid_input)
        _, nan_mask = step(sampler, _scalar(2.0), nan_input)
        _, zero_mask = step(sampler, _scalar(3.0), zero_input)

    assert bool(valid_mask[0]) is True
    assert bool(nan_mask[0]) is False
    assert bool(zero_mask[0]) is False
    assert int(sampler.count[...]) == 1
    assert int(sampler.seen[...]) == 1
