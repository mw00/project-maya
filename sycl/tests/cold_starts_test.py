"""sycl/tests/cold_starts.py's parts that need no server, no card and no kernel log: the kernel log's lines, the
delta of two readings, the driver's lines of trouble, the probe's line, the verdict, and the script's three exits
with the files each leaves.

    python3 -m unittest sycl.tests.cold_starts_test
"""
import json
import pathlib
import stat
import subprocess
import sys
import tempfile
import unittest
from typing import Any
from unittest.mock import patch

from sycl.tests import cold_starts

KERNEL = [
    "[    7.255929] archlinux kernel: Linux version 7.3.6-arch1-1",
    "[ 4487.367499] vibestation kernel: xe 0000:03:00.0: [drm] Tile0: GT0: ",
    "[ 4487.367501] vibestation kernel:                                            ASID: 521",
    "[ 4487.367503] vibestation kernel:                                           Faulted Address: 0x00007fce793b8000",
    "[ 4487.367505] vibestation kernel:                                           EngineClass: 5 ccs",
    "[ 4487.367520] vibestation kernel: xe 0000:03:00.0: [drm] Tile0: GT0: Fault response: Unsuccessful -EINVAL",
    "[ 4488.653026] vibestation kernel: pci 0000:00:00.0: Host bridge not in P2PDMA whitelist: 8086:6f00",
    "[ 4490.000000] vibestation kernel: pcieport 0000:00:01.0: PCIe Bus Error: severity=Correctable",
    "[ 4491.000000] vibestation kernel: xe 0000:13:00.0: cannot be used for peer-to-peer DMA as the client and "
    "provider (0000:03:00.0) do not share an upstream bridge or whitelisted host bridge",
    "a line of something else",
]


def bodies(lines: list[str]) -> list[str]:
    return [line.split(" kernel: ", 1)[1] for line in lines if " kernel: " in line]


class KernelLogTests(unittest.TestCase):
    def test_the_kernel_log_is_its_lines_without_stamps_and_hosts(self):
        done = subprocess.CompletedProcess([], 0, "\n".join(KERNEL) + "\n", "")
        with patch.object(cold_starts.subprocess, "run", return_value=done) as run:
            self.assertEqual(cold_starts.kernel_log(), bodies(KERNEL))
        run.assert_called_once_with(["journalctl", "-k", "--no-pager", "-o", "short-monotonic"], capture_output=True,
                                    text=True, timeout=120)

    def test_the_delta_is_what_came_counted_line_for_line_in_the_later_order(self):
        self.assertEqual(cold_starts.delta(["a", "a", "pcie", "gone"], ["a", "pcie", "pcie", "new", "a", "a", "a"]),
                         ["pcie", "new", "a", "a"])
        self.assertEqual(cold_starts.delta(["x"], ["x"]), [])
        self.assertEqual(cold_starts.delta([], ["x"]), ["x"])

    def test_trouble_is_the_driver_s_faults_errors_resets_and_hangs_and_its_dumps(self):
        trouble = cold_starts.trouble(bodies(KERNEL))
        self.assertEqual([line.strip() for line in trouble], [
            "ASID: 521", "Faulted Address: 0x00007fce793b8000", "EngineClass: 5 ccs",
            "xe 0000:03:00.0: [drm] Tile0: GT0: Fault response: Unsuccessful -EINVAL"])
        reset = "xe 0000:13:00.0: [drm] *ERROR* GT0: engine reset on ccs0"
        hung = "xe 0000:13:00.0: [drm] GT0: hung on ccs1, resetting"
        self.assertEqual(cold_starts.trouble([reset, hung]), [reset, hung])
        self.assertEqual(cold_starts.trouble(["sr 2:0:0:0: Power-on or device reset occurred", "",
                                              "pcieport 0000:00:01.0: PCIe Bus Error: severity=Correctable"]), [])


class FreeMemoryTests(unittest.TestCase):
    def test_each_card_s_free_memory_is_read_from_the_probe_s_line(self):
        line = ("[{}] lz=1 platform='Intel(R) oneAPI Unified Runtime over Level-Zero V2' name='Intel(R) Arc(TM) "
                "Pro B60 Graphics' driver='1.18.40196' mem=23.91GiB free={}GiB max_alloc=22.7GiB pci={}\n")
        with tempfile.TemporaryDirectory() as tmp:
            probe = pathlib.Path(tmp) / "sycl_probe"
            probe.write_text("#!/bin/sh\ncat <<'EOF'\ngpu devices: 2\n" + line.format(0, "1.14", "0000:03:00.0")
                             + line.format(1, "22.03", "0000:13:00.0") + "EOF\n")
            probe.chmod(probe.stat().st_mode | stat.S_IXUSR)
            self.assertEqual(cold_starts.free_memory(probe), {"0000:03:00.0": 1.14, "0000:13:00.0": 22.03})
            probe.write_text("#!/bin/sh\necho 'gpu devices: 0'\n")
            self.assertEqual(cold_starts.free_memory(probe), {})


def start(answered: bool = True, ended: bool = True, free: float = 1.25) -> dict[str, Any]:
    return {"status": 200, "text": "391" if answered else "", "free_gib": {"0000:03:00.0": free}, "seconds": 70,
            "engine_ended": ended}


class JudgeTests(unittest.TestCase):
    def test_starts_that_answered_ended_left_a_gib_free_and_kept_the_driver_quiet_pass(self):
        self.assertEqual(cold_starts.judge([start(), start(free=1.0)], [], 1.0), (True, []))

    def test_each_shortcoming_is_one_reason(self):
        starts = [start(), start(answered=False), start(ended=False), start(free=0.72)]
        passed, why = cold_starts.judge(starts, ["xe 0000:03:00.0: [drm] *ERROR* GT reset"], 1.0)
        self.assertFalse(passed)
        self.assertEqual(why, [
            "start 2 answered nothing (HTTP 200)",
            "start 3: its engine had not ended 180 s after the server's stop",
            "start 4: 0000:03:00.0 has 0.72 GiB free, under 1",
            "the kernel log gained 1 line(s) of the driver: xe 0000:03:00.0: [drm] *ERROR* GT reset",
            "xe 0000:03:00.0: [drm] *ERROR* GT reset"])

    def test_no_start_at_all_does_not_pass(self):
        self.assertEqual(cold_starts.judge([], [], 1.0), (False, []))


class MainTests(unittest.TestCase):
    def run_main(self, root: pathlib.Path, argv: list[str], starts: list[dict[str, Any]], logs: list[list[str]],
                 error: Exception | None = None) -> tuple[int, dict[str, Any] | None]:
        """Runs main() in `root` on two kernel-log readings; each cold start answers the next of `starts` or raises
        `error`."""
        readings: list[int] = []
        made: list[int] = []

        def fake_start(*_: Any) -> dict[str, Any]:
            if error is not None:
                raise error
            index = len(made)
            made.append(1)
            return starts[index]

        def fake_log() -> list[str]:
            readings.append(1)
            return logs[min(len(readings) - 1, len(logs) - 1)]

        config = root / "maya-glm-sycl.json"
        config.write_text(json.dumps({"exe": str(root / "build" / "maya")}))
        out = root / "out"
        with patch.object(sys, "argv", ["cold_starts.py", "--engine", f"sycl={config}", "--probe",
                                        str(root / "sycl_probe"), "--out", str(out), *argv]), \
             patch.object(cold_starts, "kernel_log", side_effect=fake_log), \
             patch.object(cold_starts, "cold_start", side_effect=fake_start), \
             patch("builtins.print"):
            code = cold_starts.main()
        return code, (json.loads((out / "cold-starts.json").read_text())
                      if (out / "cold-starts.json").is_file() else None)

    def test_two_clean_starts_pass_and_leave_the_three_files(self):
        clean = bodies(KERNEL[6:9])
        with tempfile.TemporaryDirectory() as tmp:
            out = pathlib.Path(tmp) / "out"
            code, facts = self.run_main(pathlib.Path(tmp), [], [start(), start(free=1.62)],
                                        [bodies(KERNEL[:1]), bodies(KERNEL[:1]) + clean])
            self.assertEqual(code, 0)
            assert facts is not None
            self.assertEqual((facts["pass"], len(facts["starts"]), facts["driver_lines"]), (True, 2, []))
            self.assertEqual((out / "dmesg-delta.log").read_text(), "".join(line + "\n" for line in clean))
            report = (out / "restart.log").read_text()
            self.assertIn("start 1: HTTP 200, answered yes in 70 s; free after the answer 0000:03:00.0 1.25 GiB; the "
                          "engine ended: yes; the answer: '391'", report)
            self.assertIn("start 2: HTTP 200, answered yes in 70 s; free after the answer 0000:03:00.0 1.62 GiB", report)
            self.assertIn("the kernel log gained 3 line(s); the driver's lines of fault, error, reset or hang: 0", report)
            self.assertTrue(report.endswith("PASS\n"), report)

    def test_a_fault_line_in_the_delta_fails_with_it_named(self):
        with tempfile.TemporaryDirectory() as tmp:
            code, facts = self.run_main(pathlib.Path(tmp), ["--starts", "1"], [start()], [[], bodies(KERNEL)])
            self.assertEqual(code, 1)
            assert facts is not None
            self.assertEqual((facts["pass"], len(facts["driver_lines"])), (False, 4))
            report = (pathlib.Path(tmp) / "out" / "restart.log").read_text()
            self.assertIn("the kernel log gained 9 line(s); the driver's lines of fault, error, reset or hang: 4", report)
            self.assertTrue(report.splitlines()[-1].startswith("FAIL: the kernel log gained 4 line(s) of the driver"),
                            report[-300:])

    def test_an_engine_left_running_or_a_card_run_low_fails_with_it_named(self):
        with tempfile.TemporaryDirectory() as tmp:
            code, facts = self.run_main(pathlib.Path(tmp), ["--starts", "1"], [start(ended=False, free=0.72)],
                                        [[], []])
            self.assertEqual(code, 1)
            assert facts is not None
            self.assertEqual(facts["why"][:2], [
                "start 1: its engine had not ended 180 s after the server's stop",
                "start 1: 0000:03:00.0 has 0.72 GiB free, under 1"])

    def test_a_server_that_did_not_come_up_exits_2_and_says_so(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = pathlib.Path(tmp) / "out"
            code, facts = self.run_main(pathlib.Path(tmp), ["--starts", "1"], [], [[]],
                                        error=RuntimeError("/health did not say ok in 1500 s"))
            self.assertEqual((code, facts), (2, None))
            self.assertEqual((out / "restart.log").read_text(),
                             "a server did not come up: /health did not say ok in 1500 s\n")

    def test_only_the_port_s_engine_is_taken(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(sys, "argv", [
                "cold_starts.py", "--engine", "reference=/x.json", "--probe", "/p", "--out", tmp]), \
                patch("builtins.print"), patch("sys.stderr"):
            self.assertEqual(cold_starts.main(), 2)


if __name__ == "__main__":
    unittest.main()
