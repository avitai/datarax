"""Datarax data sources; the ArrayRecord, TFDS and HuggingFace names load on first use."""

__all__: list[str]

from ._disk_provenance import DiskProvenance as DiskProvenance
from ._source_base import StreamingSourceBase as StreamingSourceBase
from ._tfrecord import (
    DamagedRecordError as DamagedRecordError,
    iter_tfrecord_records as iter_tfrecord_records,
    payload as payload,
    record_index as record_index,
    ShardIndex as ShardIndex,
)
from .array_record_source import (
    ArrayRecordSourceConfig as ArrayRecordSourceConfig,
    ArrayRecordSourceModule as ArrayRecordSourceModule,
)
from .decoded_copy import open_decoded_copy as open_decoded_copy
from .eager_source import (
    EagerSource as EagerSource,
    host_rows as host_rows,
    HostColumns as HostColumns,
    low_words as low_words,
    named_batch as named_batch,
    read_host_batch as read_host_batch,
    run_words as run_words,
)
from .hf_source import (
    from_hf as from_hf,
    HFEagerConfig as HFEagerConfig,
    HFEagerSource as HFEagerSource,
    HFStreamingConfig as HFStreamingConfig,
    HFStreamingSource as HFStreamingSource,
)
from .memory_source import (
    MemorySource as MemorySource,
    MemorySourceConfig as MemorySourceConfig,
)
from .mixed_source import (
    MixDataSourcesConfig as MixDataSourcesConfig,
    MixDataSourcesNode as MixDataSourcesNode,
)
from .source_ops import resolve_wrapped_indices as resolve_wrapped_indices
from .stream_iterator import StreamChunk as StreamChunk
from .streaming_disk_source import (
    DiskColumn as DiskColumn,
    StreamingDiskSource as StreamingDiskSource,
    StreamingDiskSourceConfig as StreamingDiskSourceConfig,
)
from .tfds_source import (
    from_tfds as from_tfds,
    TFDSEagerConfig as TFDSEagerConfig,
    TFDSEagerSource as TFDSEagerSource,
)
from .tfds_streaming_source import (
    TFDSStreamingConfig as TFDSStreamingConfig,
    TFDSStreamingSource as TFDSStreamingSource,
)
