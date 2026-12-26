"""Contract tests pinning shared ``substrax.validation`` integer checks across datarax (#154)."""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from flax import nnx

from datarax.batching.default_batcher import DefaultBatcher, DefaultBatcherConfig
from datarax.checkpoint.iterators import IteratorCheckpoint
from datarax.control.prefetcher import create_prefetch_stream
from datarax.core.batcher import BatcherModule
from datarax.core.config import SamplerConfig, StructuralConfig
from datarax.core.element_batch import Element
from datarax.core.host_resources import HostResources
from datarax.core.sampler import SamplerModule
from datarax.core.spec import batched_spec
from datarax.core.temporal import TimeSeriesSpec
from datarax.operators.modality.image.patch_dropout_operator import PatchDropoutOperatorConfig
from datarax.pipeline.epochs import EpochPlan
from datarax.pipeline.host_stage import HostStage
from datarax.pipeline.materialization import materialize
from datarax.samplers._validation import validate_sampler_bounds
from datarax.samplers.buffer_sampler import BufferSamplerConfig
from datarax.samplers.shuffle_sampler import ShuffleSamplerConfig
from datarax.samplers.sliding_window_sampler import SlidingWindowSamplerConfig
from datarax.samplers.temporal_split import temporal_split
from datarax.sources._config_base import StreamingSourceConfigBase
from datarax.sources.memory_source import MemorySource, MemorySourceConfig
from datarax.sources.stream_iterator import StreamBatches, StreamChunk
from datarax.sources.streaming_disk_source import DiskColumn
from datarax.utils.multirate import multirate_align


class _StubBatcher(BatcherModule):
    pass


class _TinyStream:
    def open(self) -> Iterator[StreamChunk]:
        return iter(())


def test_default_batcher_uses_shared_positive_int_validator() -> None:
    batcher = DefaultBatcher(DefaultBatcherConfig(), rngs=nnx.Rngs(0))
    elems = [Element(data={"x": jnp.array(i)}) for i in range(4)]
    batches = list(batcher.process(iter(elems), batch_size=jnp.int32(2)))  # type: ignore[arg-type]
    assert len(batches) == 2
    with pytest.raises(TypeError, match="batch_size must be an integer, not bool"):
        list(batcher.process(iter(elems[:1]), batch_size=True))
    with pytest.raises(ValueError, match="batch_size must be a positive integer >= 1"):
        list(batcher.process(iter(elems[:1]), batch_size=0))


def test_base_batcher_uses_shared_positive_int_validator() -> None:
    batcher = _StubBatcher(StructuralConfig(), rngs=nnx.Rngs(0))
    with pytest.raises(NotImplementedError):
        batcher.process([], batch_size=np.int64(2))  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="batch_size must be an integer, not bool"):
        batcher.process([], batch_size=True)
    with pytest.raises(ValueError, match="batch_size must be a positive integer >= 1"):
        batcher.process([], batch_size=0)


def test_batched_spec_uses_shared_positive_int_validator() -> None:
    spec = {"x": jax.ShapeDtypeStruct((3,), jnp.float32)}
    batched = batched_spec(spec, batch_size=jnp.int32(4))  # type: ignore[arg-type]
    assert batched["x"].shape == (4, 3)
    with pytest.raises(TypeError, match="batch_size must be an integer, not bool"):
        batched_spec(spec, batch_size=True)
    with pytest.raises(ValueError, match="batch_size must be a positive integer >= 1"):
        batched_spec(spec, batch_size=0)


def test_iterator_checkpoint_interval_uses_shared_positive_int_validator(tmp_path: Any) -> None:
    cp = IteratorCheckpoint(tmp_path)
    assert cp.save_if_due(object(), step=1, interval=np.int64(2)) is None  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="interval must be an integer, not bool"):
        cp.save_if_due(object(), step=1, interval=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="interval must be a positive integer >= 1"):
        cp.save_if_due(object(), step=1, interval=0)  # type: ignore[arg-type]


def test_time_series_spec_uses_shared_positive_int_validator() -> None:
    spec = TimeSeriesSpec(
        driver_length=np.int64(12),  # type: ignore[arg-type]
        solution_length=jnp.int32(4),  # type: ignore[arg-type]
    )
    assert spec.driver_length == 12 and type(spec.driver_length) is int
    assert spec.solution_length == 4 and type(spec.solution_length) is int
    with pytest.raises(TypeError, match="solution_length must be an integer, not bool"):
        TimeSeriesSpec(driver_length=12, solution_length=True)
    with pytest.raises(ValueError, match="solution_length must be a positive integer >= 1"):
        TimeSeriesSpec(driver_length=12, solution_length=0)


def test_patch_dropout_config_uses_shared_int_validators() -> None:
    cfg = PatchDropoutOperatorConfig(
        field_key="image",
        stochastic=True,
        stream_name="dropout",
        num_patches=jnp.int32(0),  # type: ignore[arg-type]
        patch_size=(np.int64(4), jnp.int32(8)),  # type: ignore[arg-type]
    )
    assert cfg.num_patches == 0 and type(cfg.num_patches) is int
    assert cfg.patch_size == (4, 8) and all(type(d) is int for d in cfg.patch_size)
    with pytest.raises(TypeError, match="num_patches must be an integer, not bool"):
        PatchDropoutOperatorConfig(
            field_key="image", stochastic=True, stream_name="dropout", num_patches=True
        )
    with pytest.raises(ValueError, match="num_patches must be a non-negative integer >= 0"):
        PatchDropoutOperatorConfig(
            field_key="image", stochastic=True, stream_name="dropout", num_patches=-1
        )
    with pytest.raises(TypeError, match="patch_size\\[0\\] must be an integer, not bool"):
        PatchDropoutOperatorConfig(
            field_key="image", stochastic=True, stream_name="dropout", patch_size=(True, 8)
        )
    with pytest.raises(ValueError, match="patch_size\\[1\\] must be a positive integer >= 1"):
        PatchDropoutOperatorConfig(
            field_key="image", stochastic=True, stream_name="dropout", patch_size=(8, 0)
        )


def test_epoch_plan_uses_shared_positive_int_validator() -> None:
    plan = EpochPlan(
        length=10,
        batch_size=np.int64(2),  # type: ignore[arg-type]
        drop_last=False,
        num_epochs=jnp.int32(3),  # type: ignore[arg-type]
    )
    assert plan.batch_size == 2 and type(plan.batch_size) is int
    assert plan.num_epochs == 3 and type(plan.num_epochs) is int
    stream_plan = EpochPlan(length=None, batch_size=2, drop_last=False, num_epochs=None)
    assert stream_plan.num_epochs is None
    with pytest.raises(TypeError, match="batch_size must be an integer, not bool"):
        EpochPlan(length=10, batch_size=True, drop_last=False, num_epochs=1)
    with pytest.raises(ValueError, match="batch_size must be a positive integer >= 1"):
        EpochPlan(length=10, batch_size=0, drop_last=False, num_epochs=1)
    with pytest.raises(TypeError, match="num_epochs must be an integer, not bool"):
        EpochPlan(length=10, batch_size=2, drop_last=False, num_epochs=True)
    with pytest.raises(ValueError, match="num_epochs must be a positive integer >= 1"):
        EpochPlan(length=10, batch_size=2, drop_last=False, num_epochs=0)


def test_validate_sampler_bounds_uses_shared_validator_with_infinite_sentinel() -> None:
    validate_sampler_bounds(np.int64(10), jnp.int32(2))  # type: ignore[arg-type]
    validate_sampler_bounds(10, -1)
    with pytest.raises(ValueError, match="num_records is required"):
        validate_sampler_bounds(None, 1)
    with pytest.raises(TypeError, match="num_records must be an integer, not bool"):
        validate_sampler_bounds(True, 1)
    with pytest.raises(ValueError, match="num_records must be a positive integer >= 1"):
        validate_sampler_bounds(0, 1)
    with pytest.raises(TypeError, match="num_epochs must be an integer, not bool"):
        validate_sampler_bounds(10, True)
    with pytest.raises(ValueError, match="num_epochs"):
        validate_sampler_bounds(10, 0)
    with pytest.raises(ValueError, match="num_epochs"):
        validate_sampler_bounds(10, -2)


def test_buffer_sampler_config_uses_shared_positive_int_validator() -> None:
    cfg = BufferSamplerConfig(
        capacity=np.int64(8),  # type: ignore[arg-type]
        prefill=jnp.int32(4),  # type: ignore[arg-type]
        sample_size=np.int64(2),  # type: ignore[arg-type]
    )
    assert cfg.capacity == 8 and type(cfg.capacity) is int
    assert cfg.prefill == 4 and type(cfg.prefill) is int
    assert cfg.sample_size == 2 and type(cfg.sample_size) is int
    with pytest.raises(TypeError, match="capacity must be an integer, not bool"):
        BufferSamplerConfig(capacity=True, prefill=1, sample_size=1)
    with pytest.raises(ValueError, match="capacity must be a positive integer >= 1"):
        BufferSamplerConfig(capacity=0, prefill=1, sample_size=1)
    with pytest.raises(TypeError, match="prefill must be an integer, not bool"):
        BufferSamplerConfig(capacity=4, prefill=True, sample_size=1)
    with pytest.raises(ValueError, match="sample_size must be a positive integer >= 1"):
        BufferSamplerConfig(capacity=4, prefill=2, sample_size=0)


def test_sliding_window_sampler_config_uses_shared_positive_int_validator() -> None:
    cfg = SlidingWindowSamplerConfig(
        num_records=np.int64(10),  # type: ignore[arg-type]
        window_size=jnp.int32(3),  # type: ignore[arg-type]
        stride=np.int64(2),  # type: ignore[arg-type]
    )
    assert cfg.window_size == 3 and type(cfg.window_size) is int
    assert cfg.stride == 2 and type(cfg.stride) is int
    with pytest.raises(TypeError, match="window_size must be an integer, not bool"):
        SlidingWindowSamplerConfig(window_size=True, stride=1)
    with pytest.raises(ValueError, match="window_size must be a positive integer >= 1"):
        SlidingWindowSamplerConfig(window_size=0, stride=1)
    with pytest.raises(TypeError, match="stride must be an integer, not bool"):
        SlidingWindowSamplerConfig(window_size=2, stride=False)
    with pytest.raises(ValueError, match="stride must be a positive integer >= 1"):
        SlidingWindowSamplerConfig(window_size=2, stride=0)


def test_temporal_split_uses_shared_int_validators() -> None:
    split = temporal_split(
        np.int64(20),  # type: ignore[arg-type]
        window_size=jnp.int32(4),  # type: ignore[arg-type]
        stride=np.int64(1),  # type: ignore[arg-type]
        gap=jnp.int32(0),  # type: ignore[arg-type]
        validation_fraction=0.2,
        test_fraction=0.2,
    )
    assert len(split.train) > 0
    with pytest.raises(TypeError, match="num_steps must be an integer, not bool"):
        temporal_split(True, window_size=4, validation_fraction=0.2, test_fraction=0.2)
    with pytest.raises(ValueError, match="window_size must be a positive integer >= 1"):
        temporal_split(20, window_size=0, validation_fraction=0.2, test_fraction=0.2)
    with pytest.raises(ValueError, match="stride must be a positive integer >= 1"):
        temporal_split(20, window_size=4, stride=0, validation_fraction=0.2, test_fraction=0.2)
    with pytest.raises(ValueError, match="gap must be a non-negative integer >= 0"):
        temporal_split(20, window_size=4, gap=-1, validation_fraction=0.2, test_fraction=0.2)


def test_streaming_source_config_uses_shared_positive_int_validator() -> None:
    cfg = StreamingSourceConfigBase(
        name="d",
        split="train",
        shuffle_buffer_size=jnp.int32(16),  # type: ignore[arg-type]
    )
    assert cfg.shuffle_buffer_size == 16 and type(cfg.shuffle_buffer_size) is int
    with pytest.raises(TypeError, match="shuffle_buffer_size must be an integer, not bool"):
        StreamingSourceConfigBase(name="d", split="train", shuffle_buffer_size=True)
    with pytest.raises(ValueError, match="shuffle_buffer_size must be a positive integer >= 1"):
        StreamingSourceConfigBase(name="d", split="train", shuffle_buffer_size=0)


def test_stream_batches_uses_shared_positive_int_validator() -> None:
    kwargs = {"key": None, "with_provenance": False, "drop_last": False}
    it = StreamBatches(
        _TinyStream(),  # type: ignore[arg-type]
        batch_size=np.int64(2),  # type: ignore[arg-type]
        num_passes=jnp.int32(1),  # type: ignore[arg-type]
        read_size=jnp.int32(2),  # type: ignore[arg-type]
        **kwargs,
    )
    assert it._batch_size == 2 and type(it._batch_size) is int
    with pytest.raises(TypeError, match="batch_size must be an integer, not bool"):
        StreamBatches(_TinyStream(), batch_size=True, num_passes=1, read_size=None, **kwargs)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="batch_size must be a positive integer >= 1"):
        StreamBatches(_TinyStream(), batch_size=0, num_passes=1, read_size=None, **kwargs)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="read_size must be an integer, not bool"):
        StreamBatches(_TinyStream(), batch_size=2, num_passes=1, read_size=True, **kwargs)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="num_passes must be a positive integer >= 1"):
        StreamBatches(_TinyStream(), batch_size=2, num_passes=0, read_size=None, **kwargs)  # type: ignore[arg-type]


def test_multirate_align_uses_shared_positive_int_validator() -> None:
    aligned = multirate_align({"a": np.array([1.0, 2.0])}, {"a": jnp.int32(2)})  # type: ignore[dict-item]
    assert aligned["a"].shape == (4,)
    with pytest.raises(TypeError, match="rate_factors\\['a'\\] must be an integer, not bool"):
        multirate_align({"a": np.array([1.0])}, {"a": True})
    with pytest.raises(ValueError, match="rate_factors\\['a'\\] must be a positive integer >= 1"):
        multirate_align({"a": np.array([1.0])}, {"a": 0})


class _StubSampler(SamplerModule[int]):
    def _sample_impl(self, n: int) -> list[int]:
        return list(range(n))


def test_create_prefetch_stream_uses_shared_positive_int_validator() -> None:
    items = list(create_prefetch_stream(iter([1, 2]), mode="none", size=jnp.int32(2)))  # type: ignore[arg-type]
    assert items == [1, 2]
    with pytest.raises(TypeError, match="size must be an integer, not bool"):
        create_prefetch_stream(iter([1]), mode="none", size=True)
    with pytest.raises(TypeError, match="size must be an integer"):
        create_prefetch_stream(iter([1]), mode="none", size=1.5)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="size must be a positive integer >= 1"):
        create_prefetch_stream(iter([1]), mode="none", size=0)


def test_host_resources_uses_shared_int_validators() -> None:
    res = HostResources(
        ram_budget_bytes=np.int64(1024),  # type: ignore[arg-type]
        max_workers=jnp.int32(1),  # type: ignore[arg-type]
        worker_bytes=jnp.int32(0),  # type: ignore[arg-type]
        shm_budget_bytes=np.int64(256),  # type: ignore[arg-type]
    )
    assert res.ram_budget_bytes == 1024 and type(res.ram_budget_bytes) is int
    assert res.max_workers == 1 and type(res.max_workers) is int
    assert res.worker_bytes == 0 and type(res.worker_bytes) is int
    assert res.shm_budget_bytes == 256 and type(res.shm_budget_bytes) is int
    with pytest.raises(TypeError, match="ram_budget_bytes must be an integer, not bool"):
        HostResources(ram_budget_bytes=True, max_workers=1)
    with pytest.raises(TypeError, match="max_workers must be an integer, not bool"):
        HostResources(ram_budget_bytes=1024, max_workers=True)
    with pytest.raises(TypeError, match="worker_bytes must be an integer, not bool"):
        HostResources(ram_budget_bytes=1024, max_workers=1, worker_bytes=False)
    with pytest.raises(TypeError, match="shm_budget_bytes must be an integer, not bool"):
        HostResources(ram_budget_bytes=1024, max_workers=1, shm_budget_bytes=True)
    with pytest.raises(ValueError, match="ram_budget_bytes must be a positive integer >= 1"):
        HostResources(ram_budget_bytes=0, max_workers=1)
    with pytest.raises(ValueError, match="max_workers must be a positive integer >= 1"):
        HostResources(ram_budget_bytes=1024, max_workers=0)


def test_host_stage_chunk_uses_shared_positive_int_validator() -> None:
    stage = HostStage(end_epoch=None)
    with pytest.raises(TypeError, match="chunk must be an integer, not bool"):
        stage.batches(object(), chunk=True, max_chunk_bytes=None, with_provenance=False)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="chunk must be an integer"):
        stage.batches(object(), chunk=1.5, max_chunk_bytes=None, with_provenance=False)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="chunk must be a positive integer >= 1"):
        stage.batches(object(), chunk=0, max_chunk_bytes=None, with_provenance=False)  # type: ignore[arg-type]


def test_materialize_unit_records_uses_shared_positive_int_validator() -> None:
    src = MemorySource(MemorySourceConfig(), data={"x": np.arange(4, dtype=np.float32)})
    mat = materialize(src, unit_records=jnp.int32(2))  # type: ignore[arg-type]
    assert len(mat) == 4
    with pytest.raises(TypeError, match="unit_records must be an integer, not bool"):
        materialize(src, unit_records=True)
    with pytest.raises(TypeError, match="unit_records must be an integer"):
        materialize(src, unit_records=1.5)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="unit_records must be a positive integer >= 1"):
        materialize(src, unit_records=0)


def test_shuffle_sampler_config_dataset_size_uses_shared_non_negative_int_validator() -> None:
    cfg = ShuffleSamplerConfig(dataset_size=jnp.int32(10))  # type: ignore[arg-type]
    assert cfg.dataset_size == 10 and type(cfg.dataset_size) is int
    with pytest.raises(TypeError, match="dataset_size must be an integer, not bool"):
        ShuffleSamplerConfig(dataset_size=True)
    with pytest.raises(TypeError, match="dataset_size must be an integer"):
        ShuffleSamplerConfig(dataset_size=2.5)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="dataset_size must be a non-negative integer >= 0"):
        ShuffleSamplerConfig(dataset_size=-1)


def test_memory_source_config_uses_shared_int_validators() -> None:
    cfg = MemorySourceConfig(
        num_workers=np.int64(2),  # type: ignore[arg-type]
        shard_id=jnp.int32(1),  # type: ignore[arg-type]
        prefetch_size=np.int64(4),  # type: ignore[arg-type]
    )
    assert cfg.num_workers == 2 and type(cfg.num_workers) is int
    assert cfg.shard_id == 1 and type(cfg.shard_id) is int
    assert cfg.prefetch_size == 4 and type(cfg.prefetch_size) is int
    assert MemorySourceConfig(num_workers=2, shard_id=0).shard_id == 0
    assert MemorySourceConfig(num_workers=1, shard_id=0).shard_id == 0
    assert MemorySourceConfig(prefetch_size=0).prefetch_size == 0
    five_records = {"x": np.arange(5, dtype=np.int32)}
    shard0_src = MemorySource(MemorySourceConfig(num_workers=2, shard_id=0), five_records)
    shard1_src = MemorySource(MemorySourceConfig(num_workers=2, shard_id=1), five_records)
    assert [int(rec["x"]) for rec in shard0_src] == [0, 2, 4]
    assert [int(rec["x"]) for rec in shard1_src] == [1, 3]

    with pytest.raises(TypeError, match="num_workers must be an integer, not bool"):
        MemorySourceConfig(num_workers=True)
    with pytest.raises(TypeError, match="num_workers must be an integer"):
        MemorySourceConfig(num_workers=2.5)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="num_workers must be a positive integer >= 1"):
        MemorySourceConfig(num_workers=0)

    with pytest.raises(ValueError, match="shard_id must be a non-negative integer >= 0"):
        MemorySourceConfig(num_workers=2, shard_id=-1)
    with pytest.raises(TypeError, match="shard_id must be an integer, not bool"):
        MemorySourceConfig(num_workers=2, shard_id=True)
    with pytest.raises(TypeError, match="shard_id must be an integer"):
        MemorySourceConfig(num_workers=2, shard_id=1.5)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="shard_id \\(3\\) must be < num_workers \\(1\\)"):
        MemorySourceConfig(num_workers=1, shard_id=3)
    with pytest.raises(ValueError, match="shard_id \\(2\\) must be < num_workers \\(2\\)"):
        MemorySourceConfig(num_workers=2, shard_id=2)

    with pytest.raises(ValueError, match="prefetch_size must be a non-negative integer >= 0"):
        MemorySourceConfig(prefetch_size=-3)
    with pytest.raises(TypeError, match="prefetch_size must be an integer, not bool"):
        MemorySourceConfig(prefetch_size=True)
    with pytest.raises(TypeError, match="prefetch_size must be an integer"):
        MemorySourceConfig(prefetch_size=1.5)  # type: ignore[arg-type]


def test_disk_column_offset_uses_shared_non_negative_int_validator() -> None:
    col = DiskColumn(name="x", file="x.npy", offset=jnp.int32(0), dtype="float32", shape=(4,))  # type: ignore[arg-type]
    assert col.offset == 0 and type(col.offset) is int
    with pytest.raises(TypeError, match="offset must be an integer, not bool"):
        DiskColumn(name="x", file="x.npy", offset=True, dtype="float32", shape=(4,))
    with pytest.raises(TypeError, match="offset must be an integer"):
        DiskColumn(name="x", file="x.npy", offset=1.5, dtype="float32", shape=(4,))  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="offset must be a non-negative integer >= 0"):
        DiskColumn(name="x", file="x.npy", offset=-1, dtype="float32", shape=(4,))


def test_sampler_module_call_n_uses_shared_non_negative_int_validator() -> None:
    sampler = _StubSampler(SamplerConfig(), rngs=nnx.Rngs(0))
    assert sampler(jnp.int32(3)) == [0, 1, 2]  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="n must be an integer, not bool"):
        sampler(True)
    with pytest.raises(TypeError, match="n must be an integer"):
        sampler(1.5)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="n must be a non-negative integer >= 0"):
        sampler(-1)
