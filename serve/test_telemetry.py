"""The GPU readings' NVML calls run in a reader process of their own (issue #136: a SIGSEGV inside
nvmlDeviceGetCurrPcieLinkGeneration took the whole server down).  These tests run the real reader loop
(telemetry._child_main) over a stand-in for the NVML library whose calls can crash the process for real (a NULL read),
hang, or be missing - no GPU or driver needed.  AmdSysfs: #269's amdgpu sysfs readings (a fake /sys)."""
import contextlib
import io
import json
import os
from pathlib import Path
import shutil
import sys
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from serve import telemetry as T  # noqa: E402

# the reader process over a fake NVML: argv[1] = {"crash": [calls], "hang": [calls], "absent": bool, "die": bool}
FAKE = r"""
import ctypes, faulthandler, json, os, sys, time
sys.path.insert(0, ROOT)
from serve import telemetry as T
spec = json.loads(sys.argv[1])

def crash():
    if os.name == "nt":
        ctypes.windll.kernel32.SetErrorMode(0x0001 | 0x0002 | 0x8000)
    getattr(faulthandler, "_sigsegv", os.abort)()     # a real access violation / SIGSEGV
    os.abort()

def boom(name):
    raise ValueError(name + " gave what the reading could not take")

class Fake:
    def __getattribute__(self, name):
        f = object.__getattribute__(self, name)
        if name in spec.get("crash", []):
            return lambda *a: crash()
        if name in spec.get("raise", []):      # a Python error in a reading, outside any call (its "~" written)
            return lambda *a: boom(name)
        if name in spec.get("hang", []):
            return lambda *a: time.sleep(3600)
        if name in spec.get("slow", {}):
            return lambda *a: (time.sleep(spec["slow"][name]), f(*a))[1]
        return f
    def nvmlInit_v2(self):
        return 0
    def nvmlDeviceGetCount_v2(self, n):
        n._obj.value = 2
        return 0
    def nvmlDeviceGetHandleByIndex_v2(self, i, h):
        h._obj.value = 100 + i.value
        return 0
    def nvmlDeviceGetUtilizationRates(self, d, u):
        u._obj.gpu = 42
        return 0
    def nvmlDeviceGetMemoryInfo(self, d, m):
        m._obj.total, m._obj.used = 32 << 30, (8 + d.value - 100) << 30
        return 0
    def _v(self, ref, v):
        ref._obj.value = v
        return 0
    def nvmlDeviceGetTemperature(self, d, s, v):
        return self._v(v, 60 + d.value - 100)
    def nvmlDeviceGetPowerUsage(self, d, v):
        return self._v(v, 150000)
    def nvmlDeviceGetEnforcedPowerLimit(self, d, v):
        return self._v(v, 250000)
    def nvmlDeviceGetCurrPcieLinkGeneration(self, d, v):
        return self._v(v, 4)
    def nvmlDeviceGetMaxPcieLinkGeneration(self, d, v):
        return self._v(v, 4)
    def nvmlDeviceGetCurrPcieLinkWidth(self, d, v):
        return self._v(v, 16)
    def nvmlDeviceGetPcieThroughput(self, d, which, v):
        return self._v(v, 2048)
    def nvmlDeviceGetComputeRunningProcesses_v3(self, d, n, buf):
        buf[0].pid, buf[0].used, n._obj.value = 4242, 1 << 30, 1
        return 0
    def nvmlDeviceGetPciInfo_v3(self, d, p):
        p._obj.domain, p._obj.bus, p._obj.device = 0, d.value - 99, 0
        return 0
    def nvmlDeviceGetName(self, d, buf, n):
        buf.value = b"Fake V100"
        return 0

if spec.get("die"):                  # a reader that ends at its first request, outside any NVML call
    sys.stdin.readline()
    os._exit(3)
if spec.get("die_idle"):             # a reader that answers once, then ends between two requests (a Python error)
    _readline, _n = sys.stdin.readline, [0]
    def _next_line():
        _n[0] += 1
        if _n[0] > 1:
            raise RuntimeError("gone between two requests")
        return _readline()
    sys.stdin = type("In", (), {"readline": staticmethod(_next_line)})()
if spec.get("absent"):               # no NVML library on this machine (not the real one either)
    T._open_nvml = lambda: None
    T._child_main(sys.argv[2:])
else:
    T._child_main(sys.argv[2:], lib=Fake())
"""


def reader(**spec):
    return T._Reader([sys.executable, "-I", "-u", "-c", "ROOT = " + repr(str(ROOT)) + "\n" + FAKE, json.dumps(spec)])


def quiet():
    return contextlib.redirect_stdout(io.StringIO())


class ReaderProcess(unittest.TestCase):
    def tearDown(self):
        for r in getattr(self, "readers", []):
            r._stop()

    def keep(self, r):
        self.readers = getattr(self, "readers", []) + [r]
        return r

    def test_readings(self):
        r = self.keep(reader())
        info = r.call({"op": "info", "idx": [0, 1]})
        self.assertEqual([(g["index"], g["pci"], g["name"]) for g in info["gpus"]],
                         [(0, "0000:01:00", "Fake V100"), (1, "0000:02:00", "Fake V100")])
        g = r.call({"op": "read", "idx": [0]})["gpus"][0]
        self.assertEqual((g["util"], g["mem_used"], g["temp"], g["power"], g["power_limit"], g["pcie_gen"],
                          g["pcie_width"], g["pcie_rx_mb"]), (42, 8 << 30, 60, 150.0, 250.0, 4, 16, 2.0))
        self.assertEqual(g["procs"], [[4242, 1 << 30]])
        self.assertEqual(r.call({"op": "pids"})["pids"], [4242])
        self.assertEqual((r.crashes, r.skip), (0, set()))

    def test_a_crashing_call_is_left_out(self):
        """The issue's crash: the reader dies inside one call; the server's side starts it again without that call,
        answers the same request with everything else, and keeps that reader."""
        r = self.keep(reader(crash=["nvmlDeviceGetCurrPcieLinkGeneration"]))
        with quiet() as out:
            g = r.call({"op": "read", "idx": [0]})["gpus"][0]
        self.assertIsNone(g["pcie_gen"])
        self.assertEqual((g["util"], g["power"], g["pcie_gen_max"]), (42, 150.0, 4))
        self.assertEqual((r.crashes, r.skip, r.off), (1, {"nvmlDeviceGetCurrPcieLinkGeneration"}, False))
        self.assertIn("nvmlDeviceGetCurrPcieLinkGeneration crashed", out.getvalue())
        pid = r.proc.pid
        for _ in range(3):
            self.assertEqual(r.call({"op": "read", "idx": [0]})["gpus"][0]["util"], 42)
        self.assertEqual((r.proc.pid, r.crashes), (pid, 1))

    def test_a_hanging_call_is_left_out(self):
        r = self.keep(reader(hang=["nvmlDeviceGetPowerUsage"]))
        r.TIMEOUT = 3.0
        with quiet():
            g = r.call({"op": "read", "idx": [0]})["gpus"][0]
        self.assertIsNone(g["power"])
        self.assertEqual((g["util"], g["pcie_gen"]), (42, 4))
        self.assertEqual(r.skip, {"nvmlDeviceGetPowerUsage"})

    def test_a_slow_init_and_a_slow_read_are_waited_for(self):
        """Each call has its own time (a slow call is not a hung one), nvmlInit a longer one (many GPUs)."""
        r = self.keep(reader(slow={"nvmlInit_v2": 3, "nvmlDeviceGetMemoryInfo": 1, "nvmlDeviceGetPowerUsage": 1}))
        r.TIMEOUT, r.INIT_TIMEOUT = 1.5, 6.0
        g = r.call({"op": "read", "idx": [0]})["gpus"][0]
        self.assertEqual((g["util"], g["mem_used"], g["power"]), (42, 8 << 30, 150.0))
        self.assertEqual((r.crashes, r.skip), (0, set()))

    def test_a_crash_in_the_process_list_falls_back(self):
        r = self.keep(reader(crash=["nvmlDeviceGetComputeRunningProcesses_v3"]))
        with quiet():
            g = r.call({"op": "read", "idx": [0]})["gpus"][0]
        self.assertIsNone(g["procs"])            # (the fake has no _v2 / v1 call to fall back to)
        self.assertEqual(g["util"], 42)

    def test_a_crash_in_init_turns_the_readings_off(self):
        r = self.keep(reader(crash=["nvmlInit_v2"]))
        with quiet():
            self.assertIsNone(r.call({"op": "read", "idx": [0]}))
        self.assertTrue(r.off)
        self.assertIsNone(r.proc)
        self.assertIsNone(r.call({"op": "pids"}))   # (nothing started again)
        self.assertIsNone(r.proc)

    def test_no_nvml(self):
        r = self.keep(reader(absent=True))
        with quiet() as out:
            self.assertIsNone(r.call({"op": "info", "idx": [0]}))
        self.assertTrue(r.off)
        self.assertEqual((r.crashes, out.getvalue()), (0, ""))   # (an AMD card: nothing to say)

    def test_a_reader_that_keeps_dying_is_given_up(self):
        r = self.keep(reader(die=True))
        with quiet() as out:
            for _ in range(4):
                self.assertIsNone(r.call({"op": "read", "idx": [0]}))
        self.assertTrue(r.off)
        self.assertEqual(r.crashes, r.MAX_CRASHES)
        self.assertIn("the GPU readings are off", out.getvalue())

    # each reading's calls (the info's: name, PCI address; the read's: the rest; the handle: every reading of the card)
    READ_CALLS = {"nvmlDeviceGetUtilizationRates": "util", "nvmlDeviceGetMemoryInfo": "mem_used",
                  "nvmlDeviceGetTemperature": "temp", "nvmlDeviceGetPowerUsage": "power",
                  "nvmlDeviceGetEnforcedPowerLimit": "power_limit", "nvmlDeviceGetCurrPcieLinkGeneration": "pcie_gen",
                  "nvmlDeviceGetMaxPcieLinkGeneration": "pcie_gen_max", "nvmlDeviceGetCurrPcieLinkWidth": "pcie_width",
                  "nvmlDeviceGetPcieThroughput": "pcie_rx_mb", "nvmlDeviceGetComputeRunningProcesses_v3": "procs"}

    def test_a_python_error_in_any_reading_leaves_that_value_out_and_the_reader_goes_on(self):
        """The report's crash loop (a Tesla P4 + a V100): a reading that raises a Python error once its NVML call has
        returned ended the reader with no call open - the server could not name a culprit, started it again, and it
        ended again until the readings went off.  Now the value is None, the error is said once, the reader stays."""
        for call, key in self.READ_CALLS.items():
            with self.subTest(call=call):
                r = self.keep(reader(**{"raise": [call]}))
                with quiet() as out:
                    gs = r.call({"op": "read", "idx": [0, 1]})["gpus"]
                    pid = r.proc.pid
                    again = r.call({"op": "read", "idx": [0, 1]})["gpus"]
                self.assertEqual((r.crashes, r.off, r.skip, r.proc.pid), (0, False, set(), pid))   # (the same reader)
                for g in gs + again:
                    self.assertIsNone(g.get(key))
                    if key != "util":
                        self.assertEqual(g["util"], 42)                     # (the others read)
                    if key != "temp":
                        self.assertIn(g["temp"], (60, 61))
                said = out.getvalue()
                n = 2 if call == "nvmlDeviceGetPcieThroughput" else 1         # (its rx and tx readings)
                self.assertEqual(said.count("a GPU reading failed"), 2 * n, said)   # (once a GPU, not each read)
                self.assertIn("a GPU reading failed on GPU 1 (Fake V100): ", said)
                self.assertIn(f"ValueError: {call} gave what", said)
                self.assertIn("left out", said)
                self.assertEqual({e["gpu"] for e in r.errors}, {0, 1})

    def test_a_python_error_in_the_info_and_the_process_list(self):
        for call, gone in (("nvmlDeviceGetName", "name"), ("nvmlDeviceGetPciInfo_v3", "pci"),
                           ("nvmlDeviceGetHandleByIndex_v2", "ok")):
            with self.subTest(call=call):
                r = self.keep(reader(**{"raise": [call]}))
                with quiet() as out:
                    info = r.call({"op": "info", "idx": [0, 1]})
                    pids = r.call({"op": "pids"})
                self.assertEqual((r.crashes, r.off), (0, False))
                self.assertEqual([bool(g[gone]) for g in info["gpus"]], [False, False])
                self.assertIn("a GPU reading failed on GPU 0", out.getvalue())
                if gone == "ok":                                   # (no handle: nothing on the card is read)
                    self.assertIsNone(pids["pids"])
                else:
                    self.assertEqual(info["gpus"][0]["ok"], True)
                    self.assertEqual(pids["pids"], [4242])

    def test_a_reader_that_ended_between_two_requests_says_how(self):
        """The report's line - "its pipe broke ([Errno 32] Broken pipe)" - with no hint of why: it now says how the
        reader ended and its last words (a Python error and where, or a native crash's fatal error)."""
        r = self.keep(reader(die_idle=True))
        self.assertEqual(r.call({"op": "read", "idx": [0]})["gpus"][0]["util"], 42)
        r.proc.wait(timeout=30)                                    # (it has ended before the next request is sent)
        with quiet() as out:
            g = r.call({"op": "read", "idx": [0]})["gpus"][0]      # (started again: answered)
        said = out.getvalue()
        self.assertEqual(g["util"], 42)
        self.assertEqual(r.crashes, 1)
        self.assertIn("it had ended, exit code 1", said)
        self.assertIn("its last words: RuntimeError: gone between two requests (in _next_line", said)

    def test_a_crash_says_its_last_words(self):
        r = self.keep(reader(crash=["nvmlDeviceGetPowerUsage"]))
        with quiet() as out:
            r.call({"op": "read", "idx": [0]})
        self.assertRegex(out.getvalue(), r"nvmlDeviceGetPowerUsage crashed their reader \(it ended, .*; its last words: "
                                         r"(Fatal Python error|Windows fatal exception)")

    def test_the_report_names_the_failed_reading(self):
        text = T.readings_report(reader(**{"raise": ["nvmlDeviceGetPowerUsage"]}))
        lines = text.splitlines()
        self.assertEqual(len(lines), 2, text)
        self.assertTrue(lines[0].startswith("GPU 0 Fake V100 (0000:01:00): 10 of 11 readings given; not given: power; "
                                            "FAILED: power (ValueError: nvmlDeviceGetPowerUsage gave what"), text)
        self.assertTrue(lines[1].startswith("GPU 1 Fake V100 (0000:02:00): 10 of 11"), text)
        ok = T.readings_report(reader())
        self.assertEqual(ok.splitlines()[0], "GPU 0 Fake V100 (0000:01:00): 11 of 11 readings given")
        crash = T.readings_report(reader(crash=["nvmlDeviceGetCurrPcieLinkGeneration"]))
        self.assertIn("not given: pcie_gen", crash)
        self.assertIn("left out by the reader (crashed or hung it): nvmlDeviceGetCurrPcieLinkGeneration", crash)
        self.assertEqual(T.readings_report(reader(absent=True)), "no NVML here (no NVIDIA driver): nothing to read")

    def test_last_words(self):
        tb = ["Traceback (most recent call last):", '  File "/m/serve/telemetry.py", line 600, in <module>',
              '  File "/m/serve/telemetry.py", line 290, in read', "TypeError: unsupported operand"]
        self.assertEqual(T._last_words(tb), "TypeError: unsupported operand (in read, telemetry.py line 290)")
        fh = ["Fatal Python error: Segmentation fault", "", "Current thread 0x7f (most recent call first):",
              '  File "/m/serve/telemetry.py", line 223 in _uint', '  File "/m/serve/telemetry.py", line 280 in read']
        self.assertEqual(T._last_words(fh), "Fatal Python error: Segmentation fault (in _uint, telemetry.py line 223)")
        self.assertEqual(T._last_words(["", "something else"]), "something else")
        self.assertEqual(T._last_words([]), "")
        if os.name != "nt":
            self.assertEqual(T._ended(-9), "killed by SIGKILL (the system's out-of-memory killer, or another program)")
        self.assertEqual(T._ended(3), "exit code 3")


class Sampler(unittest.TestCase):
    def test_sample_through_the_reader(self):
        r = reader(crash=["nvmlDeviceGetCurrPcieLinkGeneration"])
        self.addCleanup(r._stop)
        with quiet():
            t = T.Telemetry(gpu_indices=[0, 1], reader=r, start=False)
            s = t.sample()
        self.assertEqual(t.static["gpu_name"], "Fake V100 + Fake V100")
        self.assertEqual(t.static["gpu_count"], 2)
        self.assertEqual((s["gpu_util"], s["gpu_mem_used"], s["gpu_temp"], s["gpu_power"]), (42, 17 << 30, 61, 300.0))
        self.assertEqual([g["pcie_gen"] for g in s["gpus"]], [None, None])
        self.assertEqual([(v["index"], v["pci"], v["procs"]) for v in s["vram"]],
                         [(0, "0000:01:00", {4242: 1 << 30}), (1, "0000:02:00", {4242: 1 << 30})])
        self.assertNotIn("gpu_procs", s)
        self.assertIn("cpu_temp", s)
        json.dumps(t.snapshot())

    def test_without_nvml(self):
        r = reader(absent=True)
        # (nor an AMD card: AmdSysfs and AmdWindows have those)
        with mock.patch.object(T, "SYSFS", str(ROOT / "no-such-sysfs")), mock.patch.object(T, "WINDOWS", False):
            t = T.Telemetry(gpu_index=0, reader=r, start=False)
            s = t.sample()
        self.assertEqual((t.static["gpu_name"], t.static["gpu_count"], t.cards), (None, 1, []))
        self.assertNotIn("gpu_util", s)
        self.assertIn("ram_total", s)

    def test_an_idle_unwatched_server_samples_slower_and_wakes_at_a_look(self):
        """Issue #685: no request and nobody reading the numbers for a while: a reading every IDLE_S, not every second;
        a read of the numbers (snapshot), a request (touch) or work in hand brings back the second at once."""
        r = reader(absent=True)
        busy = [False]
        with mock.patch.object(T, "SYSFS", str(ROOT / "no-such-sysfs")), mock.patch.object(T, "WINDOWS", False):
            t = T.Telemetry(gpu_index=0, reader=r, start=False, busy=lambda: busy[0])
        self.assertEqual(t.pause(), 1.0)                       # (just started: watched)
        t.watched_at -= T.WATCH_S + 1
        self.assertEqual(t.pause(), T.IDLE_S)                  # unwatched and idle
        busy[0] = True
        self.assertEqual(t.pause(), 1.0)                       # a request runs
        busy[0] = False
        t.snapshot()
        self.assertEqual(t.pause(), 1.0)                       # somebody read the numbers
        self.assertEqual(T.Telemetry(gpu_index=0, reader=r, start=False).pause(), 1.0)   # no busy(): as before

    def test_the_loop_keeps_the_series_a_second_apart_and_wakes_from_its_long_pause(self):
        import threading
        import time
        r = reader(absent=True)
        with mock.patch.object(T, "SYSFS", str(ROOT / "no-such-sysfs")), mock.patch.object(T, "WINDOWS", False), \
             mock.patch.object(T, "IDLE_S", 3.0), mock.patch.object(T, "WATCH_S", 0.0):
            t = T.Telemetry(gpu_index=0, reader=r, start=False, busy=lambda: False, extra=lambda: {"tok_s": 7.0})
            time.sleep(0.01)
            threading.Thread(target=t._loop, daemon=True).start()
            for _ in range(500):                               # (the first reading; then it pauses IDLE_S - a loaded
                if t.hist["tok_s"]:                            # box can take longer than a fixed 0.2 s to get there)
                    break
                time.sleep(0.01)
            time.sleep(0.05)
            n = len(t.hist["tok_s"])
            self.assertGreaterEqual(n, 1)
            self.assertTrue(t._slow)
            t0 = time.monotonic()
            t.touch()                                          # a request: the next reading comes now, not in 3 s
            for _ in range(200):
                if len(t.hist["tok_s"]) > n:
                    break
                time.sleep(0.01)
            self.assertGreater(len(t.hist["tok_s"]), n)
            self.assertLess(time.monotonic() - t0, 2.0)        # (well under the 3 s pause)


    def test_gpu_pids(self):
        r = reader()
        self.addCleanup(r._stop)
        with mock.patch.object(T, "_READER", r):
            self.assertEqual(T.gpu_pids(), {4242})
        r2 = reader(absent=True)
        with mock.patch.object(T, "_READER", r2):
            self.assertIsNone(T.gpu_pids())

    def test_cpu_temperature_from_hwmon(self):
        """The CPU's own hwmon chip (k10temp here): its hottest sensor; another chip's reading is not the CPU's, and
        the ACPI zone is not used while the CPU's own chip answers."""
        import tempfile
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            for hwmon, chip, values in (("hwmon0", "nvme", ("90000",)), ("hwmon1", "k10temp", ("52500", "55000")),
                                        ("hwmon2", "acpitz", ("80000",))):
                (root / "class/hwmon" / hwmon).mkdir(parents=True)
                (root / "class/hwmon" / hwmon / "name").write_text(chip + "\n", encoding="utf-8")
                for i, value in enumerate(values, 1):
                    (root / "class/hwmon" / hwmon / f"temp{i}_input").write_text(value + "\n", encoding="utf-8")
            (root / "class/thermal/thermal_zone0").mkdir(parents=True)
            (root / "class/thermal/thermal_zone0/type").write_text("x86_pkg_temp\n", encoding="utf-8")
            (root / "class/thermal/thermal_zone0/temp").write_text("48000\n", encoding="utf-8")
            self.assertEqual(T.cpu_temp([d]), 55.0)

    def test_cpu_temperature_from_kernel_thermal_zone(self):
        """A Xeon whose DTS is only a thermal zone: Maya reads x86_pkg_temp directly; a PCH zone is not the CPU."""
        import tempfile
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            for zone, kind, value in (("thermal_zone0", "pch_skylake", "38000"),
                                      ("thermal_zone1", "x86_pkg_temp", "48000")):
                (root / "class/thermal" / zone).mkdir(parents=True)
                (root / "class/thermal" / zone / "type").write_text(kind + "\n", encoding="utf-8")
                (root / "class/thermal" / zone / "temp").write_text(value + "\n", encoding="utf-8")
            self.assertEqual(T.cpu_temp([d]), 48.0)

    def test_cpu_temperature_can_be_simulated_from_another_root(self):
        """MAYA_CPU_SENSOR_ROOT lets a VM read a sensor tree the host shares (here one simulated coretemp chip)."""
        import tempfile
        with tempfile.TemporaryDirectory() as sim, tempfile.TemporaryDirectory() as real:
            chip = Path(sim) / "hwmon" / "hwmon0"
            chip.mkdir(parents=True)
            (chip / "name").write_text("coretemp\n", encoding="utf-8")
            (chip / "temp1_input").write_text("42000\n", encoding="utf-8")
            with mock.patch.object(T, "CPU_SENSOR_ROOT", sim), mock.patch.object(T, "SYSFS", real):
                self.assertEqual(T.cpu_temp(), 42.0)

    def test_no_cpu_sensor_reads_no_other_chip(self):
        """A Linux box whose sysfs has no CPU sensor (a CI runner, a VM) - only an NVMe drive's: None, without reading
        the drive's temperature and without psutil's scan of every chip (each second, in every server's sampler: the
        drive reads queued up in the kernel and a test server ended minutes after SIGTERM - v1.1.82's CI)."""
        import builtins
        import tempfile
        with tempfile.TemporaryDirectory() as d:
            chip = Path(d) / "class/hwmon/hwmon0"
            chip.mkdir(parents=True)
            (chip / "name").write_text("nvme\n", encoding="utf-8")
            (chip / "temp1_input").write_text("41000\n", encoding="utf-8")
            zone = Path(d) / "class/thermal/thermal_zone0"
            zone.mkdir(parents=True)
            (zone / "type").write_text("iwlwifi_1\n", encoding="utf-8")
            (zone / "temp").write_text("39000\n", encoding="utf-8")
            read = []
            real_open = builtins.open

            def spy(path, *a, **kw):
                read.append(str(path))
                return real_open(path, *a, **kw)
            scan = mock.Mock(side_effect=AssertionError("psutil.sensors_temperatures() was called"))
            with mock.patch("builtins.open", spy), \
                    mock.patch.dict(sys.modules, {"psutil": mock.Mock(sensors_temperatures=scan)}):
                self.assertIsNone(T.cpu_temp([d]))
            scan.assert_not_called()
            self.assertEqual([p for p in read if p.endswith(("temp1_input", os.sep + "temp"))], [])

    def test_cpu_temperature_from_the_acpi_zone_or_a_device_folder(self):
        """What psutil's scan found before (it is no longer used on Linux): a board with only an ACPI thermal zone, and
        an older kernel's chip whose files are in hwmonN/device/."""
        import tempfile
        with tempfile.TemporaryDirectory() as d:
            for zone, kind, value in (("thermal_zone0", "acpitz", "51000"), ("thermal_zone1", "iwlwifi_1", "70000")):
                (Path(d) / "class/thermal" / zone).mkdir(parents=True)
                (Path(d) / "class/thermal" / zone / "type").write_text(kind + "\n", encoding="utf-8")
                (Path(d) / "class/thermal" / zone / "temp").write_text(value + "\n", encoding="utf-8")
            self.assertEqual(T.cpu_temp([d]), 51.0)
        with tempfile.TemporaryDirectory() as d:
            dev = Path(d) / "class/hwmon/hwmon0/device"
            dev.mkdir(parents=True)
            (dev / "name").write_text("coretemp\n", encoding="utf-8")
            (dev / "temp1_input").write_text("63000\n", encoding="utf-8")
            self.assertEqual(T.cpu_temp([d]), 63.0)

    def test_without_sysfs_psutil_answers(self):
        """No /sys at all (another OS): psutil's sensors, as before."""
        import tempfile
        row = mock.Mock(current=47.0)
        ps = mock.Mock(sensors_temperatures=mock.Mock(return_value={"coretemp": [row]}))
        with tempfile.TemporaryDirectory() as d, mock.patch.dict(sys.modules, {"psutil": ps}):
            self.assertEqual(T.cpu_temp([d]), 47.0)

    def test_stop_ends_the_sampler_thread(self):
        """stop(): the sampler's thread ends within its pause (a closed server's sampler no longer reads each second)."""
        import threading
        import time
        r = T._Reader()
        self.addCleanup(r._stop)
        before = set(threading.enumerate())
        t = T.Telemetry(gpu_index=0, reader=r)
        mine = [th for th in threading.enumerate() if th not in before and th.name != "nvml-reader"
                and th.name != "nvml-reader-err"]
        t.stop()
        end = time.monotonic() + 10
        while any(th.is_alive() for th in mine) and time.monotonic() < end:
            time.sleep(0.05)
        self.assertEqual([th for th in mine if th.is_alive()], [])

    def test_this_machine(self):
        """The real reader on this machine (NVML or none): it answers or says there is nothing - never raises."""
        r = T._Reader()
        self.addCleanup(r._stop)
        t = T.Telemetry(gpu_index=0, reader=r, start=False)
        s = t.sample()
        self.assertIsInstance(s, dict)
        pids = None if r.off else r.call({"op": "pids"})
        self.assertTrue(pids is None or isinstance(pids.get("pids"), (list, type(None))))


class AmdSysfs(unittest.TestCase):
    """#269: an AMD card on the HIP backend is read from the amdgpu sysfs files, in the server's own process (plain
    file reads); the NVML reader is not started for it.  A fake /sys: the KFD topology (a CPU node, then the GPU node
    with its render minor) and the card's files; on Linux the card sits behind a bridge chain with a Gen3 hop."""

    def setUp(self):
        import tempfile
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        root = Path(self.tmp.name)
        self.sysfs = str(root)

        def put(path, text):
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text, encoding="utf-8")
        nodes = root / "class/kfd/kfd/topology/nodes"
        put(nodes / "0/properties", "cpu_cores_count 16\nsimd_count 0\ngfx_target_version 0\n")
        put(nodes / "1/properties", "simd_count 192\ngfx_target_version 110000\ndrm_render_minor 128\n")
        hops = [("0000:00:01.1", "16.0 GT/s PCIe", 16), ("0000:01:00.0", "8.0 GT/s PCIe", 16),
                ("0000:02:00.0", "16.0 GT/s PCIe", 16), ("0000:03:00.0", "16.0 GT/s PCIe", 16)]
        d = root / "devices/pci0000:00"
        if os.name == "nt":                # (no ':' in a Windows file name: the card alone, its address not read)
            hops, d = [], root / "devices/card0"
        for name, speed, width in hops:
            d = d / name
            put(d / "max_link_speed", speed)
            put(d / "max_link_width", str(width))
        card = d
        for f, v in (("gpu_busy_percent", "37"), ("mem_info_vram_used", str(4 << 30)),
                     ("mem_info_vram_total", str(24 << 30)), ("product_name", "AMD Radeon RX 7900 XTX"),
                     ("current_link_speed", "16.0 GT/s PCIe"), ("current_link_width", "16"),
                     ("hwmon/hwmon3/temp1_input", "55000"), ("hwmon/hwmon3/power1_average", "120000000"),
                     ("hwmon/hwmon3/power1_cap", "300000000")):
            put(card / f, v)
        dev = root / "class/drm/renderD128/device"
        dev.parent.mkdir(parents=True)
        self.linked = False
        if os.name != "nt":                # (sysfs is Linux's: the card's path is a link into /sys/devices)
            try:
                os.symlink(card, dev)
                self.linked = True
            except OSError:
                pass
        if not self.linked:
            shutil.copytree(card, dev)

    def check(self, t, s):
        self.assertEqual((t.static["gpu_name"], t.static["gpu_count"]), ("AMD Radeon RX 7900 XTX", 1))
        self.assertEqual((s["gpu_util"], s["gpu_mem_used"], s["gpu_mem_total"], s["gpu_temp"], s["gpu_power"],
                          s["gpu_power_limit"]), (37, 4 << 30, 24 << 30, 55.0, 120.0, 300.0))
        self.assertIsNone(s["vram"][0]["procs"])
        if self.linked:                    # the card's own address; the Gen3 hop is the link it gets
            self.assertEqual(t.cards[0][1], "0000:03:00")
            self.assertEqual((s["gpu_pcie_gen"], s["gpu_pcie_own_gen"], s["gpu_pcie_path"]), (3, 4, "4/4"))

    def test_hip_backend(self):
        with mock.patch.object(T, "SYSFS", self.sysfs), \
                mock.patch.object(T, "_reader", side_effect=AssertionError("NVML for an AMD card")):
            t = T.Telemetry(gpu_index=0, amd=True, start=False)
            self.check(t, t.sample())
            self.assertEqual(T.free_vram_mib(0, amd=True), 20 << 10)
            self.assertIsNone(T.free_vram_mib(1, amd=True))      # (no second GPU node)

    def test_auto_detected_when_nvml_has_no_card(self):
        r = reader(absent=True)
        with mock.patch.object(T, "SYSFS", self.sysfs):
            t = T.Telemetry(gpu_index=0, reader=r, start=False)
            self.check(t, t.sample())

    def test_nvidia_card_keeps_nvml(self):
        r = reader()
        self.addCleanup(r._stop)
        with mock.patch.object(T, "SYSFS", self.sysfs):
            t = T.Telemetry(gpu_index=0, reader=r, start=False)
        self.assertIsNone(t.amd)
        self.assertEqual(t.static["gpu_name"], "Fake V100")
        self.assertEqual(t.static["gpu_backend"], "cuda")


class AmdThunderboltAndApu(unittest.TestCase):
    """Thunderbolt/USB4 eGPU tunnel hops, Gen3 bottlenecks behind TB, incomplete sysfs walks, and built-in AMD APUs
    with shared (GTT) memory."""

    def _put(self, path: Path, text: str):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")

    def _build_tb_sysfs(self, root: Path, *, root_speed="16.0 GT/s PCIe", slot_speed="16.0 GT/s PCIe",
                        tb_gen="4", tb_usb4_ver="2.0", tb_speed="40.0 Gb/s", tb_lanes="2",
                        with_tb_bus=True, drop_hop_speed=None, use_devlink=True):
        """Build Sun-like Barlow Ridge TB5 eGPU sysfs tree (8 PCI hops + TB NHI + optional /sys/bus/thunderbolt)."""
        nodes = root / "class/kfd/kfd/topology/nodes"
        self._put(nodes / "0/properties", "cpu_cores_count 32\nsimd_count 0\ngfx_target_version 0\n")
        self._put(nodes / "1/properties", "simd_count 192\ngfx_target_version 110000\ndrm_render_minor 130\n")
        self._put(nodes / "1/mem_banks/0/properties", f"heap_type 1\nsize_in_bytes {24 << 30}\n")

        hops = [
            ("0000:00:03.2", root_speed, 4, "0x060400", "0x1022"),
            ("0000:25:00.0", "16.0 GT/s PCIe", 4, "0x060400", "0x8086"),
            ("0000:26:03.0", "2.5 GT/s PCIe", 4, "0x060400", "0x8086"),   # host TB tunnel port (placeholder)
            ("0000:39:00.0", "2.5 GT/s PCIe", 4, "0x060400", "0x8086"),   # dock TB tunnel port (placeholder)
            ("0000:3a:00.0", slot_speed, 4, "0x060400", "0x8086"),        # dock PCIe slot port (real link)
            ("0000:3b:00.0", "16.0 GT/s PCIe", 16, "0x060400", "0x1002"),
            ("0000:3c:00.0", "16.0 GT/s PCIe", 16, "0x060400", "0x1002"),
            ("0000:3d:00.0", "16.0 GT/s PCIe", 16, "0x030000", "0x1002"),
        ]
        d = root / "devices/pci0000:00"
        hop_dirs = {}
        for bdf, speed, width, cls, vendor in hops:
            d = d / bdf
            hop_dirs[bdf] = d
            self._put(d / "class", cls + "\n")
            self._put(d / "vendor", vendor + "\n")
            if bdf != drop_hop_speed:
                self._put(d / "max_link_speed", speed + "\n")
                self._put(d / "max_link_width", f"{width}\n")
        card = d
        for f, v in (("gpu_busy_percent", "12"), ("mem_info_vram_used", str(23 << 30)),
                     ("mem_info_vram_total", str(24 << 30)), ("mem_info_gtt_used", str(20 << 20)),
                     ("mem_info_gtt_total", str(176 << 30)), ("mem_info_vram_vendor", "samsung"),
                     ("product_name", "AMD Radeon RX 7900 XTX"),
                     ("current_link_speed", "16.0 GT/s PCIe"), ("current_link_width", "16"),
                     ("hwmon/hwmon7/temp1_input", "43000"), ("hwmon/hwmon7/power1_average", "9000000"),
                     ("hwmon/hwmon7/power1_cap", "339000000")):
            self._put(card / f, v + "\n")

        # Thunderbolt NHI sibling (0000:25:00.0/0000:26:00.0/0000:27:00.0) with driver=thunderbolt and domain0
        nhi = hop_dirs["0000:25:00.0"] / "0000:26:00.0" / "0000:27:00.0"
        self._put(nhi / "class", "0x0c0340\n")
        self._put(nhi / "vendor", "0x8086\n")
        (nhi / "domain0").mkdir(parents=True, exist_ok=True)
        drv_dir = root / "bus/pci/drivers/thunderbolt"
        drv_dir.mkdir(parents=True, exist_ok=True)
        os.symlink(drv_dir, nhi / "driver")
        if use_devlink:
            devlink = hop_dirs["0000:26:03.0"] / "supplier:pci:0000:27:00.0"
            devlink.mkdir(parents=True, exist_ok=True)
            os.symlink(nhi, devlink / "supplier")

        if with_tb_bus:
            tb_dev = root / "bus/thunderbolt/devices"
            self._put(tb_dev / "0-0/generation", tb_gen + "\n")
            self._put(tb_dev / "0-0/uevent", f"DEVTYPE=thunderbolt_device\nUSB4_VERSION={tb_usb4_ver}\n")
            self._put(tb_dev / "0-3/generation", tb_gen + "\n")
            if tb_usb4_ver:
                self._put(tb_dev / "0-3/uevent", f"DEVTYPE=thunderbolt_device\nUSB4_VERSION={tb_usb4_ver}\n")
            if tb_speed:
                self._put(tb_dev / "0-3/rx_speed", tb_speed + "\n")
                self._put(tb_dev / "0-3/rx_lanes", tb_lanes + "\n")
                self._put(tb_dev / "0-3/tx_speed", tb_speed + "\n")
                self._put(tb_dev / "0-3/tx_lanes", tb_lanes + "\n")

        dev = root / "class/drm/renderD130/device"
        dev.parent.mkdir(parents=True, exist_ok=True)
        os.symlink(card, dev)

    def _add_apu(self, root: Path, node_num=1, render_minor=128, vram_used=256 << 20, vram_total=512 << 20,
                 gtt_used=109 << 30, gtt_total=176 << 30, with_uma=True):
        """Add a built-in AMD APU (Gorgon Halo style) under 0000:00:08.1 -> 0000:49:00.0."""
        nodes = root / "class/kfd/kfd/topology/nodes"
        if not (nodes / "0/properties").exists():
            self._put(nodes / "0/properties", "cpu_cores_count 32\nsimd_count 0\ngfx_target_version 0\n")
        self._put(nodes / f"{node_num}/properties",
                  f"simd_count 80\ngfx_target_version 110501\ndrm_render_minor {render_minor}\n")
        self._put(nodes / f"{node_num}/mem_banks/0/properties", f"heap_type 1\nsize_in_bytes {gtt_total}\n")
        bridge = root / "devices/pci0000:00/0000:00:08.1"
        self._put(bridge / "vendor", "0x1022\n")
        self._put(bridge / "class", "0x060400\n")
        self._put(bridge / "max_link_speed", "16.0 GT/s PCIe\n")
        self._put(bridge / "max_link_width", "16\n")
        card = bridge / "0000:49:00.0"
        for f, v in (("vendor", "0x1002"), ("device", "0x1586"), ("class", "0x038000"),
                     ("max_link_speed", "16.0 GT/s PCIe"), ("max_link_width", "16"),
                     ("current_link_speed", "16.0 GT/s PCIe"), ("current_link_width", "16"),
                     ("gpu_busy_percent", "5"),
                     ("mem_info_vram_used", str(vram_used)), ("mem_info_vram_total", str(vram_total)),
                     ("mem_info_gtt_used", str(gtt_used)), ("mem_info_gtt_total", str(gtt_total)),
                     ("hwmon/hwmon6/temp1_input", "36000"), ("hwmon/hwmon6/power1_average", "30000000")):
            self._put(card / f, v + "\n")
        if with_uma:
            self._put(card / "uma/carveout", "0\n")
        dev = root / f"class/drm/renderD{render_minor}/device"
        dev.parent.mkdir(parents=True, exist_ok=True)
        os.symlink(card, dev)

    @unittest.skipIf(os.name == "nt", "sysfs PCI paths use colons")
    def test_tb5_tunnel_hops_skipped_reports_real_pcie_and_tb_gen(self):
        """Sun's TB5 eGPU: placeholder 2.5 GT/s on 26:03.0 and 39:00.0 are skipped; real Gen4 x4 + TB5 reported."""
        import tempfile
        with tempfile.TemporaryDirectory() as d:
            self._build_tb_sysfs(Path(d))
            r = T._Amd(0, sysfs=d).read()
            self.assertEqual((r["pcie_gen"], r["pcie_gen_max"], r["pcie_own_gen"], r["pcie_width"], r["pcie_path"]),
                             (4, 4, 4, 4, "6/6"))
            self.assertTrue(r["pcie_tb"])
            self.assertEqual(r["pcie_tb_gen"], 5)
            self.assertNotIn("integrated", r)
            # discrete card with GTT present must NOT add GTT into VRAM
            self.assertEqual((r["mem_used"], r["mem_total"]), (23 << 30, 24 << 30))

    @unittest.skipIf(os.name == "nt", "sysfs PCI paths use colons")
    def test_tb4_tb3_and_unreadable_tb_bus(self):
        import tempfile
        for label, kw, want in (
            ("tb4", {"tb_gen": "4", "tb_usb4_ver": "1.0", "tb_speed": "20.0 Gb/s", "tb_lanes": "2"}, 4),
            ("tb3", {"tb_gen": "3", "tb_usb4_ver": "", "tb_speed": "20.0 Gb/s", "tb_lanes": "2"}, 3),
            ("no_bus", {"with_tb_bus": False}, None),
            ("sibling_fallback", {"use_devlink": False}, 5),
        ):
            with self.subTest(case=label), tempfile.TemporaryDirectory() as d:
                self._build_tb_sysfs(Path(d), **kw)
                r = T._Amd(0, sysfs=d).read()
                self.assertEqual((r["pcie_gen"], r["pcie_width"], r["pcie_tb"], r["pcie_tb_gen"]),
                                 (4, 4, True, want))

    @unittest.skipIf(os.name == "nt", "sysfs PCI paths use colons")
    def test_gen3_bottleneck_still_caught_behind_tb_tunnel(self):
        """A real Gen3 root port or Gen3 dock slot behind a TB tunnel is still reported as Gen3."""
        import tempfile
        for where, kw in (("root_port", {"root_speed": "8.0 GT/s PCIe"}),
                          ("dock_slot", {"slot_speed": "8.0 GT/s PCIe"})):
            with self.subTest(where=where), tempfile.TemporaryDirectory() as d:
                self._build_tb_sysfs(Path(d), **kw)
                r = T._Amd(0, sysfs=d).read()
                self.assertEqual((r["pcie_gen"], r["pcie_gen_max"], r["pcie_own_gen"], r["pcie_width"]),
                                 (3, 3, 4, 4))
                self.assertEqual((r["pcie_tb"], r["pcie_tb_gen"]), (True, 5))

    @unittest.skipIf(os.name == "nt", "sysfs PCI paths use colons")
    def test_incomplete_walk_falls_back_to_own_link(self):
        """An unreadable real hop leaves the walk incomplete: falls back to the card's own negotiated link."""
        import tempfile
        with tempfile.TemporaryDirectory() as d:
            self._build_tb_sysfs(Path(d), slot_speed="8.0 GT/s PCIe", drop_hop_speed="0000:00:03.2")
            r = T._Amd(0, sysfs=d).read()
            self.assertEqual((r["pcie_gen"], r["pcie_width"], r["pcie_path"]), (4, 16, "5/6"))
            self.assertTrue(r["pcie_tb"])

    @unittest.skipIf(os.name == "nt", "sysfs PCI paths use colons")
    def test_apu_counts_gtt_and_reports_built_in(self):
        """Built-in Gorgon Halo APU: counts VRAM + GTT shared memory and reports integrated (no PCIe link)."""
        import tempfile
        with tempfile.TemporaryDirectory() as d:
            self._add_apu(Path(d))
            a = T._Amd(0, sysfs=d)
            r = a.read()
            self.assertTrue(r["integrated"])
            self.assertEqual((r["mem_used"], r["mem_total"]), ((256 << 20) + (109 << 30), (512 << 20) + (176 << 30)))
            self.assertIsNone(r["pcie_gen"])
            self.assertIsNone(r["pcie_gen_max"])
            self.assertIsNone(r["pcie_width"])
            self.assertIsNone(r["pcie_path"])
            self.assertEqual(a.name(), "AMD Radeon (gfx1151)")

    @unittest.skipIf(os.name == "nt", "sysfs PCI paths use colons")
    def test_multi_gpu_apu_plus_tb5_egpu_totals_and_link(self):
        """Sun's split: GPU 0 = built-in APU (GTT), GPU 1 = TB5 RX 7900 XTX. Totals add up; top-level link = TB5."""
        import tempfile
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            # GPU 0 = APU (node 1), GPU 1 = TB5 XTX (node 2)
            self._build_tb_sysfs(root)
            # shift TB XTX from KFD node 1 to node 2, put APU at node 1
            nodes = root / "class/kfd/kfd/topology/nodes"
            shutil.move(str(nodes / "1"), str(nodes / "2"))
            self._add_apu(root, node_num=1, render_minor=128)
            with mock.patch.object(T, "SYSFS", d), \
                    mock.patch.object(T, "_reader", side_effect=AssertionError("NVML for AMD")):
                t = T.Telemetry(gpu_indices=[0, 1], amd=True, start=False)
                s = t.sample()
            self.assertEqual(t.static["gpu_backend"], "hip")
            self.assertEqual(s["gpu_mem_total"], (512 << 20) + (176 << 30) + (24 << 30))
            self.assertEqual(s["gpu_mem_used"], (256 << 20) + (109 << 30) + (23 << 30))
            self.assertTrue(s["gpus"][0]["integrated"])
            self.assertIsNone(s["gpus"][0]["pcie_gen"])
            self.assertNotIn("integrated", s["gpus"][1])
            self.assertEqual((s["gpus"][1]["pcie_tb"], s["gpus"][1]["pcie_tb_gen"],
                              s["gpus"][1]["pcie_gen"], s["gpus"][1]["pcie_width"]), (True, 5, 4, 4))
            # top-level summary inherits the discrete card's TB5 link instead of None from the APU
            self.assertEqual((s["gpu_pcie_tb"], s["gpu_pcie_tb_gen"], s["gpu_pcie_gen"], s["gpu_pcie_width"]),
                             (True, 5, 4, 4))
            self.assertNotIn("gpu_integrated", s)

    def test_amdgpu_ids_lookup(self):
        import tempfile
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            ids = root / "amdgpu.ids"
            self._put(ids, "# comment\n744C,\tC8,\tAMD Radeon RX 7900 XTX\n1586,\tC1,\tRadeon 8060S Graphics\n")
            xtx = root / "xtx"
            self._put(xtx / "device", "0x744c\n")
            self._put(xtx / "revision", "0xc8\n")
            self.assertEqual(T._amdgpu_id_name(str(xtx), (str(ids),)), "AMD Radeon RX 7900 XTX")
            halo = root / "halo"
            self._put(halo / "device", "0x1586\n")
            self._put(halo / "revision", "0xc1\n")
            self.assertEqual(T._amdgpu_id_name(str(halo), (str(ids),)), "AMD Radeon 8060S Graphics")
            self.assertIsNone(T._amdgpu_id_name(str(root / "missing"), (str(ids),)))


class HelperCards(unittest.TestCase):
    """The SYCL port's split: Intel cards run the model, AMD cards hold helper expert pools beside them.  The helpers
    are read as the HIP backend reads its own cards, with the driver's PCIe counters where it keeps them (each read by
    a thread of its card's own: the sampler takes the pair read last), and listed with the role "helper".  A fake /sys:
    two GPU nodes, the first with the counter file and a sensor, the second with neither."""

    class Trunk:
        def __init__(self, pci, used, copy_busy):
            self.at, self.used, self.copy_busy, self.told = pci, used, copy_busy, None

        def ok(self):
            return True

        def name(self):
            return "Intel Arc Pro B60"

        def pci(self):
            return self.at

        def note_total(self, total):
            self.told = total

        def read(self):
            return {"util": 94, "mem_used": self.used, "mem_total": self.told or 32 << 30, "temp": 43.0, "power": 104.0,
                    "copy_busy": self.copy_busy}

    def sampler(self, **more) -> T.Telemetry:
        """A sampler over a fake /sys (patched in for the test: the KFD topology with a CPU node and two GPU nodes,
        their render nodes linked to the cards) whose cards are two Intel ones -> what `more` asks Telemetry for."""
        import tempfile
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)

        def put(path, text):
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text, encoding="utf-8")
        nodes = root / "class/kfd/kfd/topology/nodes"
        put(nodes / "0/properties", "cpu_cores_count 16\nsimd_count 0\ngfx_target_version 0\n")
        for node, minor, addr, more_files in ((1, 128, "0000:0d:00.0", {"pcie_bw": "1024 4096 256",
                                                                 "hwmon/hwmon2/temp1_input": "41000"}),
                                              (2, 129, "0000:41:00.0", {"mem_info_vram_used": str(14 << 30),
                                                                       "gpu_busy_percent": "5"})):
            put(nodes / f"{node}/properties",
                f"simd_count 192\ngfx_target_version 110000\ndrm_render_minor {minor}\n")
            card = root / "devices/pci0000:00" / addr
            for f, v in {"product_name": "AMD Radeon Instinct MI50", "gpu_busy_percent": "12",
                         "mem_info_vram_used": str(15 << 30), "mem_info_vram_total": str(16 << 30),
                         **more_files}.items():
                put(card / f, v)
            dev = root / f"class/drm/renderD{minor}/device"
            dev.parent.mkdir(parents=True, exist_ok=True)
            if os.name != "nt":
                os.symlink(card, dev)                   # (sysfs is Linux's: the card's path is a link into /sys/devices)
            else:
                shutil.copytree(card, dev)
        trunk = [self.Trunk("0000:03:00", 21 << 30, 95.0), self.Trunk("0000:13:00", 22 << 30, 80.0)]
        for p in (mock.patch.object(T, "SYSFS", str(root)), mock.patch.object(T, "WINDOWS", False),
                  mock.patch.object(T, "intel_card", side_effect=lambda i: trunk[i]),
                  mock.patch.object(T, "_reader", side_effect=AssertionError("NVML beside Intel cards"))):
            p.start()
            self.addCleanup(p.stop)
        return T.Telemetry(start=False, **more)

    def test_helpers_are_sampled_with_the_engine_s_cards(self):
        # (the third helper: no such GPU node)
        t = self.sampler(gpu_indices=[0, 1], intel=True, helpers=[(0, 0), (1, 1), (2, 0)])
        self.assertEqual([(i, of, g.name()) for i, of, g in t.helpers],
                         [(0, 0, "AMD Radeon Instinct MI50"), (1, 1, "AMD Radeon Instinct MI50")])
        self.assertEqual((t.static["gpu_name"], t.static["gpu_count"], t.static["helper_names"]),
                         ("Intel Arc Pro B60 + Intel Arc Pro B60", 2, ["AMD Radeon Instinct MI50"] * 2))
        s = t.sample()
        # 21 + 22 GB on the Intel cards, 15 + 14 on the helpers; the mean load (94, 94, 12, 5), the hottest and the
        # busiest copy engines of the four
        self.assertEqual((s["gpu_mem_used"], s["gpu_mem_total"]), (72 << 30, 96 << 30))
        self.assertEqual((s["gpu_util"], s["gpu_temp"], s["gpu_power"], s["gpu_copy_busy"]), (51.25, 43.0, 208.0, 95.0))
        self.assertEqual([(g["index"], g["role"], g["helper_of"], g["mem_used"], g["copy_busy"]) for g in s["gpus"]],
                         [(0, "trunk", None, 21 << 30, 95.0), (1, "trunk", None, 22 << 30, 80.0),
                          (0, "helper", 0, 15 << 30, None), (1, "helper", 1, 14 << 30, None)])
        self.assertNotIn("gpu_role", s)                # (a card's place, not a series)
        if os.name != "nt":                # (a helper's HIP number is an engine card's number too: the address tells)
            self.assertEqual([g["pci"] for g in s["gpus"]], ["0000:03:00", "0000:13:00", "0000:0d:00", "0000:41:00"])
            self.assertEqual([v["pci"] for v in s["vram"]], ["0000:03:00", "0000:13:00", "0000:0d:00", "0000:41:00"])
        self.assertEqual([(v["index"], v["role"], v["used"], v["total"], v["procs"]) for v in s["vram"]],
                         [(0, "trunk", 21 << 30, 32 << 30, None), (1, "trunk", 22 << 30, 32 << 30, None),
                          (0, "helper", 15 << 30, 16 << 30, None), (1, "helper", 14 << 30, 16 << 30, None)])
        json.dumps(t.snapshot())
        t.stop()

    def test_the_pcie_counters(self):
        t = self.sampler(gpu_indices=[0, 1], intel=True, helpers=[(0, 0), (1, 1)])
        self.assertEqual(len(t.pcie_pollers), 1)        # (the driver keeps its counters for the first helper only)
        first = t.pcie_pollers[0]
        first.poll()                                    # 1,024 received and 4,096 sent packets of 256 bytes
        s = t.sample()
        self.assertEqual([(g["pcie_rx_mb"], g["pcie_tx_mb"]) for g in s["gpus"]],
                         [(None, None), (None, None), (0.25, 1.0), (None, None)])
        self.assertEqual((s["gpu_pcie_rx_mb"], s["gpu_pcie_tx_mb"]), (0.25, 1.0))
        self.assertEqual((s["gpus"][2]["temp"], s["gpus"][2]["power"]), (41.0, None))
        self.assertEqual((s["gpus"][3]["temp"], s["gpus"][3]["power"]), (None, None))
        thread = first._thread
        if thread is None:
            self.fail("the sample did not start the counters' thread")
        self.assertTrue(thread.is_alive())              # (the sample asked it for a reading: it waits for the next)
        t.stop()
        self.assertFalse(thread.is_alive())

    def test_the_hip_backend_s_own_cards_have_the_counters_too(self):
        t = self.sampler(gpu_index=0, amd=True)
        self.assertEqual(len(t.pcie_pollers), 1)
        t.pcie_pollers[0].poll()
        self.assertEqual((t.sample()["gpu_pcie_rx_mb"], t.sample()["gpu_pcie_tx_mb"]), (0.25, 1.0))
        t.stop()

    def test_the_engine_s_memory_sizes_reach_the_intel_cards(self):
        # (the engine's figure for the first card, none for the second, a helper's address that is not an engine card's)
        t = self.sampler(gpu_indices=[0, 1], intel=True, helpers=[(0, 0), (1, 1)],
                         totals={"0000:03:00": 25669140480, "0000:41:00": 1 << 30, "0000:13:00": None})
        s = t.sample()
        self.assertEqual([g["mem_total"] for g in s["gpus"]], [25669140480, 32 << 30, 16 << 30, 16 << 30])
        self.assertEqual(s["gpu_mem_total"], 25669140480 + (64 << 30))
        t.stop()


class AmdWindows(unittest.TestCase):
    """#102 (B): an AMD card on Windows, read from DXGI and Windows' GPU counters (_WinGpu; fake ones here - the
    real calls are checked on a Windows + AMD PC)."""
    LUID = "luid_0x00000000_0x0000d1a3"
    ADAPTERS = [("Intel(R) UHD Graphics", 0x8086, 128 << 20, 0, 0x1111),
                ("AMD Radeon(TM) 8060S Graphics", 0x1002, 96 << 30, 0, 0xD1A3)]

    class FakePdh:
        def __init__(self, values):
            self.v = values

        def ok(self):
            return True

        def values(self):
            return self.v

    VALUES = {
        "engine": [("pid_10_luid_0x00000000_0x0000D1A3_phys_0_eng_0_engtype_3D", 30.0),
                   ("pid_11_luid_0x00000000_0x0000D1A3_phys_0_eng_0_engtype_3D", 25.5),    # same engine: summed
                   ("pid_10_luid_0x00000000_0x0000D1A3_phys_0_eng_3_engtype_Compute", 40.0),
                   ("pid_12_luid_0x00000000_0x00001111_phys_0_eng_0_engtype_3D", 99.0)],   # another adapter
        "dedicated": [("luid_0x00000000_0x0000D1A3_phys_0", 90.0 * 2**30),
                      ("luid_0x00000000_0x00001111_phys_0", 1.0 * 2**20)],
        "shared": [("luid_0x00000000_0x0000D1A3_phys_0", 2.0 * 2**30)]}

    def test_reading_of_one_adapter(self):
        r = T.win_gpu_reading(self.VALUES, self.LUID)
        self.assertEqual(r, {"util": 55.5, "mem_used": 90 << 30, "mem_shared": 2 << 30})
        self.assertEqual(T.win_gpu_reading({}, self.LUID), {"util": None, "mem_used": None, "mem_shared": None})

    def test_card_by_amd_index(self):
        g = T._WinGpu(0, adapters=self.ADAPTERS, pdh=self.FakePdh(self.VALUES))
        self.assertTrue(g.ok())
        self.assertEqual((g.name(), g.pci(), g.luid), ("AMD Radeon(TM) 8060S Graphics", None, self.LUID))
        r = g.read()
        self.assertEqual((r["util"], r["mem_used"], r["mem_total"]), (55.5, 90 << 30, 96 << 30))
        self.assertFalse(T._WinGpu(1, adapters=self.ADAPTERS, pdh=self.FakePdh(self.VALUES)).ok())   # one AMD card
        self.assertFalse(T._WinGpu(0, adapters=[]).ok())

    # Radeon VII + 2x RX 6800 + Radeon VII: DXGI lists all four; HIP under ROCm 7 runs on the RX 6800s only
    MIXED = [("AMD Radeon VII", 0x1002, 16 << 30, 0, 0x10617), ("AMD Radeon RX 6800", 0x1002, 16 << 30, 0, 0x13F16),
             ("AMD Radeon RX 6800", 0x1002, 16 << 30, 0, 0x119A2), ("AMD Radeon VII", 0x1002, 16 << 30, 0, 0xE167)]
    BUS = {0x10617: 16, 0x13F16: 12, 0x119A2: 9, 0xE167: 6}
    HIPINFO = ("-" * 80 + "\ndevice#                           0\nName:                             AMD Radeon RX 6800\n"
               "pciBusID:                         12\npciDomainID:                      0\n"
               "gcnArchName:                      gfx1030\n" + "-" * 80 + "\n"
               "device#                           1\nName:                             AMD Radeon RX 6800\n"
               "pciBusID:                         9\nnon-peers:                        device#0 device#1\n")

    def test_hipinfo_buses(self):
        self.assertEqual(T.parse_hipinfo_buses(self.HIPINFO), {0: 12, 1: 9})
        self.assertEqual(T.parse_hipinfo_buses("hipInfo: no devices\n"), {})

    def test_card_by_hip_number_not_dxgi_order(self):
        def card(i):
            return T._WinGpu(i, adapters=self.MIXED, pdh=self.FakePdh({}), buses=T.parse_hipinfo_buses(self.HIPINFO),
                             bus_of=lambda hi, lo: self.BUS.get(lo))
        self.assertEqual((card(0).name(), card(0).luid), ("AMD Radeon RX 6800", "luid_0x00000000_0x00013f16"))
        self.assertEqual((card(1).name(), card(1).luid), ("AMD Radeon RX 6800", "luid_0x00000000_0x000119a2"))
        self.assertFalse(card(2).ok())                   # no HIP GPU 2: no card, not DXGI's third adapter
        # without hipInfo: DXGI's order, as before
        g = T._WinGpu(0, adapters=self.MIXED, pdh=self.FakePdh({}), buses={})
        self.assertEqual(g.luid, "luid_0x00000000_0x00010617")

    def test_hipinfo_without_adapter_buses_keeps_dxgi_order(self):
        """hipInfo answers but Windows gives no adapter's bus (a driver that refuses the address query): DXGI's order,
        as before #825 - not no card (a single Halo would otherwise show no GPU in the Monitor)."""
        buses = T.parse_hipinfo_buses(self.HIPINFO)
        g = T._WinGpu(0, adapters=self.ADAPTERS, pdh=self.FakePdh(self.VALUES), buses={0: 197},
                      bus_of=lambda hi, lo: None)
        self.assertTrue(g.ok())
        self.assertEqual((g.name(), g.luid), ("AMD Radeon(TM) 8060S Graphics", self.LUID))
        g = T._WinGpu(1, adapters=self.MIXED, pdh=self.FakePdh({}), buses=buses, bus_of=lambda hi, lo: None)
        self.assertEqual(g.luid, "luid_0x00000000_0x00013f16")   # DXGI's second AMD adapter, as before
        # one bus readable is enough to match by bus: an adapter whose bus is unknown is just not that card
        g = T._WinGpu(0, adapters=self.MIXED, pdh=self.FakePdh({}), buses=buses,
                      bus_of=lambda hi, lo: 12 if lo == 0x13F16 else None)
        self.assertEqual(g.luid, "luid_0x00000000_0x00013f16")

    def test_windows_picks_it_when_sysfs_has_no_card(self):
        fake = T._WinGpu(0, adapters=self.ADAPTERS, pdh=self.FakePdh(self.VALUES))
        with mock.patch.object(T, "SYSFS", "/nonexistent-sysfs"), mock.patch.object(T, "_WinGpu", return_value=fake), \
                mock.patch.object(T, "_reader", side_effect=AssertionError("NVML for an AMD card")):
            with mock.patch.object(T, "WINDOWS", True):
                t = T.Telemetry(gpu_index=0, amd=True, start=False)
                s = t.sample()
                self.assertEqual(T.free_vram_mib(0, amd=True), 6 << 10)
            self.assertEqual((t.static["gpu_name"], s["gpu_util"], s["gpu_mem_used"], s["gpu_mem_total"]),
                             ("AMD Radeon(TM) 8060S Graphics", 55.5, 90 << 30, 96 << 30))
            self.assertIsNone(s.get("gpu_temp"))
            # Linux keeps the sysfs reader only: no card there means no AMD readings
            with mock.patch.object(T, "WINDOWS", False):
                self.assertFalse(T.amd_card(0).ok())


if __name__ == "__main__":
    unittest.main()
