"""The memory a process occupies, now and at its peak, as a RAM budget counts it.

Linux reads the resident size. macOS reads the physical footprint, which also counts the pages
its memory compressor holds; its resident size leaves them out. The macOS path runs anywhere:
the platform is set to ``darwin`` and ``proc_pid_rusage`` is replaced by a recorder, checked
against xnu's ``rusage_info_v4`` (``bsd/sys/resource.h``). A macOS run checks the call itself.
"""

from __future__ import annotations

import ctypes
import errno
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import psutil
import pytest

from datarax.core import process_memory


class TestOnLinux:
    @pytest.mark.skipif(sys.platform != "linux", reason="reads Linux's resident size")
    def test_now_is_the_resident_size(self) -> None:
        before = psutil.Process().memory_info().rss
        now = process_memory.current_bytes()
        after = psutil.Process().memory_info().rss

        assert min(before, after) - (16 << 20) <= now <= max(before, after) + (16 << 20)

    @pytest.mark.skipif(sys.platform != "linux", reason="reads Linux VmHWM from /proc/self/status")
    def test_the_peak_is_never_below_now(self) -> None:
        assert process_memory.peak_bytes() >= process_memory.current_bytes() - (16 << 20)

    @pytest.mark.skipif(sys.platform != "linux", reason="reads Linux VmHWM from /proc/self/status")
    def test_spawned_child_peak_excludes_parent_memory_and_tracks_released_allocation(
        self, tmp_path: Path
    ) -> None:
        parent_bytes = 600 << 20
        child_alloc_bytes = 128 << 20
        script_path = tmp_path / "spawn_peak_check.py"
        script_path.write_text(
            f"""
import gc
import json
import multiprocessing
import numpy as np
from datarax.core import process_memory


def _child(report, alloc_bytes):
    peak_before = process_memory.peak_bytes()
    rss_before = process_memory.current_bytes()
    buf = np.ones(alloc_bytes, dtype=np.uint8)
    assert buf[-1] == 1
    del buf
    gc.collect()
    peak_after = process_memory.peak_bytes()
    rss_after = process_memory.current_bytes()
    report.send((peak_before, rss_before, peak_after, rss_after))
    report.close()


if __name__ == "__main__":
    parent_buf = np.ones({parent_bytes}, dtype=np.uint8)
    assert parent_buf[-1] == 1
    ctx = multiprocessing.get_context("spawn")
    recv, send = ctx.Pipe(duplex=False)
    proc = ctx.Process(target=_child, args=(send, {child_alloc_bytes}))
    proc.start()
    send.close()
    peak_before, rss_before, peak_after, rss_after = recv.recv()
    recv.close()
    proc.join()
    assert proc.exitcode == 0
    print(
        json.dumps(
            {{
                "peak_before": peak_before,
                "rss_before": rss_before,
                "peak_after": peak_after,
                "rss_after": rss_after,
            }}
        )
    )
""",
            encoding="utf-8",
        )
        env = {
            **os.environ,
            "JAX_PLATFORMS": "cpu",
            "XLA_PYTHON_CLIENT_PREALLOCATE": "false",
        }
        completed = subprocess.run(
            [sys.executable, str(script_path)],
            check=True,
            capture_output=True,
            text=True,
            env=env,
            timeout=120,
        )
        result = json.loads(completed.stdout.strip().splitlines()[-1])
        assert result["peak_before"] < parent_bytes
        # VmHWM starts at the import peak (slightly above rss_before) and Linux batches per-thread
        # RSS counters; after allocating and releasing child_alloc_bytes, peak_after must stay
        # elevated by the released allocation while rss_after drops back down.
        assert result["peak_after"] - result["rss_before"] >= child_alloc_bytes - (4 << 20)
        assert result["peak_after"] - result["rss_after"] >= child_alloc_bytes // 2

    @pytest.mark.skipif(sys.platform != "linux", reason="reads Linux VmHWM from /proc/self/status")
    def test_probe_worker_bytes_excludes_parent_memory(self, tmp_path: Path) -> None:
        parent_bytes = 600 << 20
        script_path = tmp_path / "probe_worker_check.py"
        script_path.write_text(
            f"""
import json
import numpy as np
from datarax.pipeline import host_workers


def _noop():
    return None


if __name__ == "__main__":
    parent_buf = np.ones({parent_bytes}, dtype=np.uint8)
    assert parent_buf[-1] == 1
    measured = host_workers.probe_worker_bytes(
        _noop, settings=host_workers.JaxSettings.current()
    )
    print(json.dumps({{"measured": measured}}))
""",
            encoding="utf-8",
        )
        env = {
            **os.environ,
            "JAX_PLATFORMS": "cpu",
            "XLA_PYTHON_CLIENT_PREALLOCATE": "false",
        }
        completed = subprocess.run(
            [sys.executable, str(script_path)],
            check=True,
            capture_output=True,
            text=True,
            env=env,
            timeout=180,
        )
        result = json.loads(completed.stdout.strip().splitlines()[-1])
        assert result["measured"] < parent_bytes

    def test_missing_vmhwm_raises_naming_the_field(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        status_file = tmp_path / "status"
        status_file.write_text("Name:\tpython\nVmRSS:\t12345 kB\n", encoding="utf-8")
        monkeypatch.setattr(sys, "platform", "linux")
        monkeypatch.setattr(process_memory, "_PROC_STATUS_PATH", status_file)

        with pytest.raises(RuntimeError, match="VmHWM"):
            process_memory.peak_bytes()


class TestOnMacOS:
    @pytest.fixture
    def on_darwin(self, monkeypatch: pytest.MonkeyPatch) -> list[tuple[int, int]]:
        calls: list[tuple[int, int]] = []

        def recorded(pid: int, flavor: int, buffer: Any) -> int:
            calls.append((pid, flavor))
            info = buffer._obj
            info.ri_resident_size = 100
            info.ri_phys_footprint = 300
            info.ri_lifetime_max_phys_footprint = 500
            return 0

        monkeypatch.setattr(sys, "platform", "darwin")
        monkeypatch.setattr(process_memory, "_proc_pid_rusage", lambda: recorded)
        return calls

    def test_now_is_the_physical_footprint(self, on_darwin: list[tuple[int, int]]) -> None:
        assert process_memory.current_bytes() == 300
        assert on_darwin == [(os.getpid(), 4)]  # RUSAGE_INFO_V4

    def test_the_peak_is_the_lifetime_maximum_footprint(
        self, on_darwin: list[tuple[int, int]]
    ) -> None:
        assert process_memory.peak_bytes() == 500

    def test_a_failed_read_is_refused_naming_the_call(
        self, monkeypatch: pytest.MonkeyPatch, on_darwin: list[tuple[int, int]]
    ) -> None:
        def refused(pid: int, flavor: int, buffer: Any) -> int:
            ctypes.set_errno(errno.EPERM)
            return -1

        monkeypatch.setattr(process_memory, "_proc_pid_rusage", lambda: refused)

        with pytest.raises(OSError, match="proc_pid_rusage") as raised:
            process_memory.current_bytes()
        assert raised.value.errno == errno.EPERM


def test_the_record_has_rusage_info_v4_s_layout() -> None:
    """A 16-byte uuid and 35 uint64 fields, the footprints at xnu's offsets."""
    record = process_memory._RusageInfoV4

    assert ctypes.sizeof(record) == 16 + 35 * 8
    assert record.ri_phys_footprint.offset == 16 + 7 * 8
    assert record.ri_lifetime_max_phys_footprint.offset == 16 + 28 * 8
