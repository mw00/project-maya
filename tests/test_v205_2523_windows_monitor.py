# SPDX-License-Identifier: MIT
# Spec: docs/maya-core/spec/web-ui.md
"""Regression tests for GitHub issue #2523: Windows 11 Monitor telemetry & NVML PCIe RX.

Verifies:
- Live Windows 11 zero-subprocess telemetry via kernel32.GlobalMemoryStatusEx,
  kernel32.GetSystemTimes, and non-elevated pdh.dll (plus IOCTL_DISK_PERFORMANCE fallback).
- Preservation of cached CPU and disk rates across < 0.5s rapid sub-polls (Windows and Linux).
- Omission of bogus motherboard ACPI cpu_temp on Windows.
- In-process ctypes NVML gpu_pcie_rx_mb (preserving 0.0 idle and exact MB/s active)
  and silent fail-open when NVML is absent.
"""

from __future__ import annotations

import ctypes
import math
import os
import subprocess
import sys
import time
import unittest
from pathlib import Path
from typing import Any
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from maya_app.serve import web_api  # noqa: E402


def _reset_monitor_caches() -> None:
    web_api._last_cards = (0.0, [])
    web_api._last_host = None
    web_api._last_host_rates.clear()
    web_api._nvml_state = None
    if isinstance(web_api._win_pdh_state, tuple):
        pdh, query, _counter = web_api._win_pdh_state
        try:
            pdh.PdhCloseQuery(query)
        except Exception:
            pass
    web_api._win_pdh_state = None
    web_api._win_k32_state = None


class _FakeFn:
    """Callable wrapper accepting ctypes argtypes/restype attribute assignment."""

    def __init__(self, fn: Any) -> None:
        self._fn = fn
        self.argtypes: Any = None
        self.restype: Any = None

    def __call__(self, *args: Any) -> Any:
        return self._fn(*args)


class _FakeKernel32:
    """Fake Win32 kernel32 DLL for cross-platform unit testing."""

    def __init__(
        self,
        *,
        total_phys: int = 64 * (1 << 30),
        avail_phys: int = 44 * (1 << 30),
        cpu_samples: list[tuple[int, int, int]] | None = None,
        ioctl_bytes: list[int] | None = None,
    ) -> None:
        self.total_phys = total_phys
        self.avail_phys = avail_phys
        self.cpu_samples = list(cpu_samples or [(1000, 1200, 200)])
        self.cpu_idx = 0
        self.ioctl_bytes = list(ioctl_bytes or [])
        self.ioctl_idx = 0
        self.create_file_calls: list[tuple[str, int]] = []
        self.ioctl_codes: list[int] = []

        self.GlobalMemoryStatusEx = _FakeFn(self._global_memory_status_ex)
        self.GetSystemTimes = _FakeFn(self._get_system_times)
        self.CreateFileW = _FakeFn(self._create_file_w)
        self.DeviceIoControl = _FakeFn(self._device_io_control)
        self.CloseHandle = _FakeFn(self._close_handle)

    def _global_memory_status_ex(self, ptr: Any) -> int:
        obj = ptr._obj
        obj.ullTotalPhys = self.total_phys
        obj.ullAvailPhys = self.avail_phys
        return 1

    def _get_system_times(self, idle_p: Any, kern_p: Any, user_p: Any) -> int:
        idx = min(self.cpu_idx, len(self.cpu_samples) - 1)
        self.cpu_idx += 1
        idle, kern, user = self.cpu_samples[idx]
        for target, val in ((idle_p._obj, idle), (kern_p._obj, kern), (user_p._obj, user)):
            target.dwLowDateTime = val & 0xFFFFFFFF
            target.dwHighDateTime = (val >> 32) & 0xFFFFFFFF
        return 1

    def _create_file_w(
        self,
        path: str,
        access: int,
        _share: int,
        _sec: Any,
        _disp: int,
        _flags: int,
        _tmpl: Any,
    ) -> int:
        self.create_file_calls.append((path, access))
        if path == r"\\.\PhysicalDrive0" and self.ioctl_bytes:
            return 0x1234
        return ctypes.c_void_p(-1).value

    def _device_io_control(
        self,
        _handle: Any,
        code: int,
        _in_buf: Any,
        _in_sz: int,
        out_buf: Any,
        _out_sz: int,
        _ret: Any,
        _ov: Any,
    ) -> int:
        self.ioctl_codes.append(code)
        if not self.ioctl_bytes:
            return 0
        idx = min(self.ioctl_idx, len(self.ioctl_bytes) - 1)
        self.ioctl_idx += 1
        out_buf._obj.BytesRead = self.ioctl_bytes[idx]
        return 1

    def _close_handle(self, _handle: Any) -> int:
        return 1


class _FakePdh:
    """Fake Win32 pdh.dll for cross-platform unit testing."""

    def __init__(self, rates_bytes_per_sec: list[float]) -> None:
        self.rates = list(rates_bytes_per_sec)
        self.rate_idx = 0
        self.counter_paths: list[str] = []
        self.collect_calls = 0
        self.closed = False

        self.PdhOpenQueryW = _FakeFn(self._open_query)
        self.PdhAddEnglishCounterW = _FakeFn(self._add_english_counter)
        self.PdhCollectQueryData = _FakeFn(self._collect)
        self.PdhGetFormattedCounterValue = _FakeFn(self._get_formatted)
        self.PdhCloseQuery = _FakeFn(self._close_query)

    def _open_query(self, _src: Any, _udata: int, q_ptr: Any) -> int:
        q_ptr._obj.value = 0x101
        return 0

    def _add_english_counter(self, _q: Any, path: str, _udata: int, c_ptr: Any) -> int:
        self.counter_paths.append(path)
        c_ptr._obj.value = 0x202
        return 0

    def _collect(self, _q: Any) -> int:
        self.collect_calls += 1
        return 0

    def _get_formatted(self, _c: Any, fmt: int, _ctype: Any, val_ptr: Any) -> int:
        if fmt != web_api._PDH_FMT_DOUBLE or self.collect_calls < 2:
            return -1
        idx = min(self.rate_idx, len(self.rates) - 1)
        self.rate_idx += 1
        val_ptr._obj.CStatus = 0
        val_ptr._obj.doubleValue = float(self.rates[idx])
        return 0

    def _close_query(self, _q: Any) -> int:
        self.closed = True
        return 0


class _FakeNvml:
    """Fake in-process NVML library returning configurable per-GPU KB/s."""

    def __init__(self, kb_per_sec_by_gpu: list[int], *, init_rc: int = 0) -> None:
        self.kb_by_gpu = list(kb_per_sec_by_gpu)
        self.init_rc = init_rc
        self.counter_args: list[int] = []
        self.nvmlInit_v2 = _FakeFn(self._init_v2)
        self.nvmlDeviceGetCount_v2 = _FakeFn(self._get_count_v2)
        self.nvmlDeviceGetHandleByIndex_v2 = _FakeFn(self._get_handle_v2)
        self.nvmlDeviceGetPcieThroughput = _FakeFn(self._get_pcie_throughput)

    def _init_v2(self) -> int:
        return self.init_rc

    def _get_count_v2(self, count_ptr: Any) -> int:
        count_ptr._obj.value = len(self.kb_by_gpu)
        return 0

    def _get_handle_v2(self, idx: Any, handle_ptr: Any) -> int:
        i = idx.value if hasattr(idx, "value") else int(idx)
        handle_ptr._obj.value = 0x1000 + i
        return 0

    def _get_pcie_throughput(self, handle: Any, counter: Any, out_ptr: Any) -> int:
        c = counter.value if hasattr(counter, "value") else int(counter)
        self.counter_args.append(c)
        h = handle.value if hasattr(handle, "value") else int(handle)
        idx = h - 0x1000
        out_ptr._obj.value = int(self.kb_by_gpu[idx])
        return 0


class TestWindowsHostTelemetryMocked(unittest.TestCase):
    def setUp(self) -> None:
        _reset_monitor_caches()

    def tearDown(self) -> None:
        _reset_monitor_caches()

    def test_windows_ram_cpu_pdh_disk_and_subpoll_cache(self) -> None:
        k32 = _FakeKernel32(
            total_phys=64 * (1 << 30),
            avail_phys=48 * (1 << 30),
            cpu_samples=[
                (1000, 1200, 200),  # total=1400, idle=1000
                (1750, 2100, 300),  # d_total=1000, d_idle=750 -> 25.0%
                (2750, 3100, 300),  # d_total=1000, d_idle=1000 -> 0.0% idle
            ],
        )
        pdh = _FakePdh([128.0 * 1048576.0, 0.0])
        clock = {"t": 100.0}

        def fake_win_dll(name: str, **_kwargs: Any) -> Any:
            if name == "kernel32":
                return k32
            if name == "pdh":
                return pdh
            raise OSError(name)

        with (
            mock.patch.object(web_api.os, "name", "nt"),
            mock.patch.object(web_api.ctypes, "WinDLL", side_effect=fake_win_dll, create=True),
            mock.patch.object(web_api.time, "monotonic", side_effect=lambda: clock["t"]),
            mock.patch.object(web_api, "_gpu_readings", return_value=[]),
            mock.patch.object(web_api, "_nvml_pcie_rx_mb_by_index", return_value={}),
            mock.patch.object(web_api.subprocess, "run", side_effect=AssertionError("zero subprocesses allowed")),
        ):
            # Poll 1: RAM immediately available, PDH primed, no bogus cpu_temp.
            r1 = web_api.monitor_readings({}, "qwen4moe")
            hw1 = r1["hardware"]
            self.assertEqual(hw1["ram_total"], 64 * (1 << 30))
            self.assertEqual(hw1["ram_used"], 16 * (1 << 30))
            self.assertNotIn("cpu_temp", hw1)
            self.assertEqual(pdh.counter_paths, [r"\PhysicalDisk(_Total)\Disk Read Bytes/sec"])

            # Poll 2 (+0.6s): active CPU 25.0% and active PDH disk 128.0 MB/s.
            clock["t"] = 100.6
            r2 = web_api.monitor_readings({}, "qwen4moe")
            hw2 = r2["hardware"]
            self.assertAlmostEqual(hw2["cpu"], 25.0, places=5)
            self.assertAlmostEqual(hw2["disk_read_mb"], 128.0, places=5)
            self.assertNotIn("cpu_temp", hw2)

            # Poll 3 (+0.1s, < 0.5s rapid sub-poll): cached CPU & disk preserved without flicker.
            clock["t"] = 100.7
            prev_collects = pdh.collect_calls
            r3 = web_api.monitor_readings({}, "qwen4moe")
            hw3 = r3["hardware"]
            self.assertAlmostEqual(hw3["cpu"], 25.0, places=5)
            self.assertAlmostEqual(hw3["disk_read_mb"], 128.0, places=5)
            self.assertEqual(pdh.collect_calls, prev_collects)

            # Poll 4 (+0.6s from Poll 2): idle 0.0% CPU and idle 0.0 MB/s disk preserved.
            clock["t"] = 101.2
            r4 = web_api.monitor_readings({}, "qwen4moe")
            hw4 = r4["hardware"]
            self.assertIn("cpu", hw4)
            self.assertEqual(hw4["cpu"], 0.0)
            self.assertIn("disk_read_mb", hw4)
            self.assertEqual(hw4["disk_read_mb"], 0.0)

    def test_windows_ioctl_disk_fallback_when_pdh_unavailable(self) -> None:
        k32 = _FakeKernel32(
            cpu_samples=[
                (1000, 1000, 0),
                (1500, 2000, 0),  # 50%
            ],
            ioctl_bytes=[
                10 * 1048576,
                42 * 1048576,  # +32 MB over 1.0s -> 32.0 MB/s
            ],
        )
        clock = {"t": 200.0}

        def fake_win_dll(name: str, **_kwargs: Any) -> Any:
            if name == "kernel32":
                return k32
            raise OSError("pdh unavailable")

        with (
            mock.patch.object(web_api.os, "name", "nt"),
            mock.patch.object(web_api.ctypes, "WinDLL", side_effect=fake_win_dll, create=True),
            mock.patch.object(web_api.time, "monotonic", side_effect=lambda: clock["t"]),
        ):
            hw1: dict[str, Any] = {}
            web_api._host_readings(hw1)
            self.assertEqual(hw1["ram_total"], 64 * (1 << 30))

            clock["t"] = 201.0
            hw2: dict[str, Any] = {}
            web_api._host_readings(hw2)
            self.assertAlmostEqual(hw2["cpu"], 50.0, places=5)
            self.assertAlmostEqual(hw2["disk_read_mb"], 32.0, places=5)
            self.assertIn((r"\\.\PhysicalDrive0", 0), k32.create_file_calls)
            self.assertIn(web_api._IOCTL_DISK_PERFORMANCE, k32.ioctl_codes)

    def test_linux_subpoll_preserves_cached_rates_without_flicker(self) -> None:
        clock = {"t": 50.0}
        stat_lines = [
            "cpu  100 0 100 800 0 0 0 0\n",  # total=1000, idle=800
            "cpu  150 0 150 900 0 0 0 0\n",  # d_total=200, d_idle=100 -> 50%
        ]
        disk_lines = [
            "   8 0 sda 0 0 2048 0 0 0 0 0 0 0 0\n",
            "   8 0 sda 0 0 6144 0 0 0 0 0 0 0 0\n",  # +4096 sectors = 2.0 MB over 1.0s
        ]
        call_idx = {"n": 0}

        class _FakePath:
            def __init__(self, p: str) -> None:
                self._p = p

            def __truediv__(self, other: str) -> "_FakePath":
                return _FakePath(f"{self._p}/{other}")

            def open(self) -> Any:
                import io

                idx = min(call_idx["n"], len(stat_lines) - 1)
                return io.StringIO(stat_lines[idx])

            def read_text(self) -> str:
                idx = min(call_idx["n"], len(disk_lines) - 1)
                call_idx["n"] += 1
                return disk_lines[idx]

            def exists(self) -> bool:
                return True

        with (
            mock.patch.object(web_api.os, "name", "posix"),
            mock.patch.object(web_api, "Path", _FakePath),
            mock.patch.object(web_api.time, "monotonic", side_effect=lambda: clock["t"]),
        ):
            hw1: dict[str, Any] = {}
            web_api._host_readings(hw1)

            clock["t"] = 51.0
            hw2: dict[str, Any] = {}
            web_api._host_readings(hw2)
            self.assertAlmostEqual(hw2["cpu"], 50.0, places=5)
            self.assertAlmostEqual(hw2["disk_read_mb"], 2.0, places=5)

            # Rapid < 0.5s re-poll preserves rates without touching /proc again.
            clock["t"] = 51.1
            prev_reads = call_idx["n"]
            hw3: dict[str, Any] = {}
            web_api._host_readings(hw3)
            self.assertAlmostEqual(hw3["cpu"], 50.0, places=5)
            self.assertAlmostEqual(hw3["disk_read_mb"], 2.0, places=5)
            self.assertEqual(call_idx["n"], prev_reads)


class TestNvmlPcieRxTelemetry(unittest.TestCase):
    def setUp(self) -> None:
        _reset_monitor_caches()

    def tearDown(self) -> None:
        _reset_monitor_caches()

    def test_nvml_pcie_rx_idle_zero_and_active_231_mb_s(self) -> None:
        fake_csv = "0, NVIDIA GeForce RTX 4090, 2048, 24576, 0, 40, 25.0, 450.0, 4, 4, 16, 16\n"
        fake_proc = subprocess.CompletedProcess(args=["nvidia-smi"], returncode=0, stdout=fake_csv, stderr="")

        # 1. Idle (0 KB/s -> 0.0 MB/s preserved, not omitted)
        nvml_idle = _FakeNvml([0])
        with (
            mock.patch.object(web_api.ctypes, "CDLL", return_value=nvml_idle),
            mock.patch.object(web_api.shutil, "which", return_value="nvidia-smi"),
            mock.patch.object(web_api.subprocess, "run", return_value=fake_proc) as run_mock,
            mock.patch.object(web_api, "_drm_cards", return_value=[]),
        ):
            r_idle = web_api.monitor_readings({}, "qwen4moe")
            hw_idle = r_idle["hardware"]
            self.assertIn("gpu_pcie_rx_mb", hw_idle)
            self.assertEqual(hw_idle["gpu_pcie_rx_mb"], 0.0)
            self.assertEqual(hw_idle["gpus"][0]["pcie_rx_mb"], 0.0)
            self.assertEqual(nvml_idle.counter_args, [1])
            for call in run_mock.call_args_list:
                self.assertNotIn("dmon", call[0][0])

        # 2. Active (231.0 MB/s = 236544 KB/s)
        _reset_monitor_caches()
        nvml_active = _FakeNvml([231 * 1024])
        with (
            mock.patch.object(web_api.ctypes, "CDLL", return_value=nvml_active),
            mock.patch.object(web_api.shutil, "which", return_value="nvidia-smi"),
            mock.patch.object(web_api.subprocess, "run", return_value=fake_proc),
            mock.patch.object(web_api, "_drm_cards", return_value=[]),
        ):
            r_active = web_api.monitor_readings({}, "qwen4moe")
            hw_active = r_active["hardware"]
            self.assertAlmostEqual(hw_active["gpu_pcie_rx_mb"], 231.0, places=5)
            self.assertAlmostEqual(hw_active["gpus"][0]["pcie_rx_mb"], 231.0, places=5)

    def test_nvml_multi_gpu_sum_and_stats_override_precedence(self) -> None:
        fake_csv = (
            "0, NVIDIA GeForce RTX 4090, 2048, 24576, 10, 45, 100.0, 450.0, 4, 4, 16, 16\n"
            "1, NVIDIA GeForce RTX 4090, 2048, 24576, 20, 47, 110.0, 450.0, 4, 4, 16, 16\n"
        )
        fake_proc = subprocess.CompletedProcess(args=["nvidia-smi"], returncode=0, stdout=fake_csv, stderr="")
        nvml_dual = _FakeNvml([100 * 1024, 131 * 1024])

        with (
            mock.patch.object(web_api.ctypes, "CDLL", return_value=nvml_dual),
            mock.patch.object(web_api.shutil, "which", return_value="nvidia-smi"),
            mock.patch.object(web_api.subprocess, "run", return_value=fake_proc),
            mock.patch.object(web_api, "_drm_cards", return_value=[]),
        ):
            r_sum = web_api.monitor_readings({}, "qwen4moe")
            self.assertAlmostEqual(r_sum["hardware"]["gpu_pcie_rx_mb"], 231.0, places=5)

            # Engine stats supplying gpu_pcie_rx_mb (even 0.0) takes precedence.
            r_stats = web_api.monitor_readings({"stats": {"gpu_pcie_rx_mb": 0.0}}, "qwen4moe")
            self.assertEqual(r_stats["hardware"]["gpu_pcie_rx_mb"], 0.0)

    def test_nvml_absent_or_driver_unloaded_fails_open_silently(self) -> None:
        with mock.patch.object(web_api.ctypes, "CDLL", side_effect=OSError("no nvml")):
            self.assertEqual(web_api._nvml_pcie_rx_mb_by_index(), {})
            self.assertIs(web_api._nvml_state, False)

        _reset_monitor_caches()
        nvml_no_driver = _FakeNvml([], init_rc=9)
        with mock.patch.object(web_api.ctypes, "CDLL", return_value=nvml_no_driver):
            self.assertEqual(web_api._nvml_pcie_rx_mb_by_index(), {})
            self.assertIs(web_api._nvml_state, False)


@unittest.skipUnless(os.name == "nt", "Live Windows 11 telemetry test runs on Windows")
class TestWindows11LiveMonitor(unittest.TestCase):
    def setUp(self) -> None:
        _reset_monitor_caches()

    def tearDown(self) -> None:
        _reset_monitor_caches()

    def test_live_windows11_monitor_readings(self) -> None:
        # Poll 1: immediate RAM populated, no bogus ACPI cpu_temp.
        r1 = web_api.monitor_readings({}, "qwen4moe")
        hw1 = r1["hardware"]
        self.assertIn("ram_total", hw1)
        self.assertIn("ram_used", hw1)
        self.assertTrue(math.isfinite(hw1["ram_total"]) and hw1["ram_total"] > 0)
        self.assertTrue(math.isfinite(hw1["ram_used"]) and 0 < hw1["ram_used"] <= hw1["ram_total"])
        self.assertNotIn("cpu_temp", hw1)

        # Wait >= 0.5s for 2nd sample.
        time.sleep(0.6)
        with mock.patch.object(web_api.subprocess, "run", side_effect=AssertionError("host polling must not spawn subprocesses")):
            hw_direct: dict[str, Any] = {}
            web_api._host_readings(hw_direct)
        self.assertIn("cpu", hw_direct)
        self.assertTrue(math.isfinite(hw_direct["cpu"]) and 0.0 <= hw_direct["cpu"] <= 100.0)
        self.assertIn("disk_read_mb", hw_direct)
        self.assertTrue(math.isfinite(hw_direct["disk_read_mb"]) and hw_direct["disk_read_mb"] >= 0.0)

        # Rapid < 0.5s re-poll via monitor_readings preserves cpu & disk_read_mb without flicker.
        r_fast = web_api.monitor_readings({}, "qwen4moe")
        hw_fast = r_fast["hardware"]
        self.assertIn("cpu", hw_fast)
        self.assertTrue(math.isfinite(hw_fast["cpu"]) and 0.0 <= hw_fast["cpu"] <= 100.0)
        self.assertIn("disk_read_mb", hw_fast)
        self.assertTrue(math.isfinite(hw_fast["disk_read_mb"]) and hw_fast["disk_read_mb"] >= 0.0)
        self.assertTrue(math.isfinite(hw_fast["ram_total"]) and hw_fast["ram_total"] > 0)
        self.assertTrue(math.isfinite(hw_fast["ram_used"]) and 0 < hw_fast["ram_used"] <= hw_fast["ram_total"])
        self.assertNotIn("cpu_temp", hw_fast)


if __name__ == "__main__":
    unittest.main(verbosity=2)
