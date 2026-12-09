"""Tests for CRC32C-checked uncompressed and GZIP TFRecord shard reading."""

from __future__ import annotations

import gzip
import struct
from pathlib import Path

import pytest

from datarax.sources import (
    DamagedRecordError,
    iter_tfrecord_records,
    payload,
    record_index,
    ShardIndex,
)
from datarax.sources._tfrecord import masked_crc


def _encode_frame(data: bytes) -> bytes:
    header = struct.pack("<Q", len(data))
    return (
        header + struct.pack("<I", masked_crc(header)) + data + struct.pack("<I", masked_crc(data))
    )


def _write_shard(path: Path, records: list[bytes], *, compress: bool = False) -> Path:
    raw = b"".join(_encode_frame(rec) for rec in records)
    if compress:
        with gzip.open(path, "wb") as gz:
            gz.write(raw)
    else:
        path.write_bytes(raw)
    return path


class TestCheckedTFRecordReader:
    """CRC32C verification, GZIP detection, and corruption refusal for TFRecord shards."""

    def test_iter_and_index_uncompressed_shard_round_trip(self, tmp_path: Path) -> None:
        records = [b"", b"hello", b"\x00\x01\x02" * 100]
        shard = _write_shard(tmp_path / "data.tfrecord", records)
        assert list(iter_tfrecord_records(shard)) == records
        assert list(iter_tfrecord_records(shard, compression="none")) == records

        idx = record_index(str(shard))
        assert isinstance(idx, ShardIndex)
        assert len(idx.lengths) == len(records)
        with shard.open("rb", buffering=0) as f:
            recovered = [payload(f, str(shard), idx, i) for i in range(len(records))]
        assert recovered == records

    def test_iter_gzip_shard_auto_and_explicit_and_index_refusal(self, tmp_path: Path) -> None:
        records = [b"alpha", b"beta" * 50, b"gamma"]
        shard = _write_shard(tmp_path / "data.tfrecord.gz", records, compress=True)

        assert list(iter_tfrecord_records(shard, compression="auto")) == records
        assert list(iter_tfrecord_records(shard, compression="gzip")) == records
        with pytest.raises(ValueError, match="GZIP-compressed"):
            record_index(str(shard))

    def test_uncompressed_record_whose_length_matches_gzip_magic_is_not_misclassified(
        self, tmp_path: Path
    ) -> None:
        # 0x8b1f = 35615 -> little-endian uint64 starts with b"\x1f\x8b" (GZIP magic).
        magic_len_payload = b"x" * 0x8B1F
        shard = _write_shard(tmp_path / "magic_len.tfrecord", [magic_len_payload, b"tail"])
        assert shard.read_bytes()[:2] == b"\x1f\x8b"
        assert list(iter_tfrecord_records(shard, compression="auto")) == [
            magic_len_payload,
            b"tail",
        ]
        idx = record_index(str(shard))
        assert len(idx.lengths) == 2

    def test_corrupted_length_crc_raises_damaged_record_error(self, tmp_path: Path) -> None:
        raw = bytearray(_encode_frame(b"good") + _encode_frame(b"second"))
        # Flip a bit in the second record's length CRC.
        second_offset = len(_encode_frame(b"good"))
        raw[second_offset + 9] ^= 0x01
        shard = tmp_path / "bad_len_crc.tfrecord"
        shard.write_bytes(bytes(raw))

        with pytest.raises(DamagedRecordError, match="record 1 has a length that fails its CRC"):
            list(iter_tfrecord_records(shard))

    def test_corrupted_payload_crc_raises_on_both_raw_and_gzip(self, tmp_path: Path) -> None:
        raw = bytearray(_encode_frame(b"payload-bytes"))
        raw[14] ^= 0xFF  # Corrupt payload byte without updating CRC.
        raw_shard = tmp_path / "bad_payload.tfrecord"
        raw_shard.write_bytes(bytes(raw))
        gz_shard = tmp_path / "bad_payload.tfrecord.gz"
        with gzip.open(gz_shard, "wb") as gz:
            gz.write(bytes(raw))

        for shard in (raw_shard, gz_shard):
            with pytest.raises(
                DamagedRecordError, match="record 0 has a payload that fails its CRC"
            ):
                list(iter_tfrecord_records(shard))

    def test_truncated_header_and_truncated_payload_raise(self, tmp_path: Path) -> None:
        full = _encode_frame(b"1234567890")
        short_header = tmp_path / "short_hdr.tfrecord"
        short_header.write_bytes(full[:7])
        with pytest.raises(DamagedRecordError, match="cut short"):
            list(iter_tfrecord_records(short_header))

        short_payload = tmp_path / "short_body.tfrecord"
        short_payload.write_bytes(full[:-3])
        with pytest.raises(DamagedRecordError, match="cut short"):
            list(iter_tfrecord_records(short_payload))

    def test_invalid_compression_mode_raises_value_error(self, tmp_path: Path) -> None:
        shard = _write_shard(tmp_path / "empty.tfrecord", [])
        with pytest.raises(ValueError, match="compression must be one of"):
            list(iter_tfrecord_records(shard, compression="zstd"))  # type: ignore[arg-type]
