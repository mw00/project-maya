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
        with patch.object(cold_starts.subprocess, "run", return_value=done) as run:
            self.assertEqual(cold_starts.kernel_log(since="2026-11-29 19:15:37"), bodies(KERNEL))
        run.assert_called_once_with(["journalctl", "-k", "--no-pager", "-o", "short-monotonic", "--since",
                                     "2026-11-29 19:15:37"], capture_output=True, text=True, timeout=120)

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

    def test_trouble_is_also_a_card_the_driver_could_not_wake(self):
        lines = ["xe 0000:12:00.0: Unable to change power state from D3hot to D0, device inaccessible",
                 "xe 0000:12:00.0: Unable to change power state from D3cold to D0, device inaccessible",
                 "xe 0000:12:00.0: not ready 1023ms after resume; giving up",
                 "xe 0000:12:00.0: Runtime PM usage count underflow!",
                 "xe 0000:12:00.0: [drm] PCI error: detected state = 3",
                 "xe 0000:12:00.0: Runtime PM usage count underflow!"]
        self.assertEqual(cold_starts.trouble(lines), lines)
        self.assertEqual(cold_starts.trouble(["xe 0000:03:00.0: [drm] ATM: MOC index 29 not supported for",
                                              "pcieport 0000:0f:08.0: Unable to change power state from D3cold to D0"]),
                         [])

    def test_what_the_driver_says_of_a_card_the_runtime_did_not_list_is_kept_apart(self):
        dump = " " * 44
        lines = ["xe 0000:03:00.0: [drm] Tile0: GT0: ", dump + "ASID: 521",
                 "xe 0000:12:00.0: Runtime PM usage count underflow!", "xe 0000:12:00.0: [drm] Tile0: GT0: ",
                 dump + "Faulted Address: 0x00007fce793b8000", "xe 0000:12:00.0: Runtime PM usage count underflow!",
                 "xe 0000:03:00.0: [drm] *ERROR* GT0: engine reset on ccs0",
                 "xe 0000:13:00.0: [drm] GT0: hung on ccs1, resetting"]
        self.assertEqual(cold_starts.attributed(lines, {"0000:03:00.0"}), (
            [dump + "ASID: 521", "xe 0000:03:00.0: [drm] *ERROR* GT0: engine reset on ccs0"],
            {"0000:12:00.0": ["xe 0000:12:00.0: Runtime PM usage count underflow!",
                              dump + "Faulted Address: 0x00007fce793b8000",
                              "xe 0000:12:00.0: Runtime PM usage count underflow!"],
             "0000:13:00.0": ["xe 0000:13:00.0: [drm] GT0: hung on ccs1, resetting"]}))
        self.assertEqual(cold_starts.attributed(lines, {"0000:03:00.0", "0000:12:00.0", "0000:13:00.0"}),
                         (cold_starts.trouble(lines), {}))
        self.assertEqual(cold_starts.attributed(lines, set()), (cold_starts.trouble(lines), {}))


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


class Held(unittest.TestCase):
    """A card held awake after the last stop (a desktop has it) and one that fell asleep and came back."""
    HELD = {"pci": "0000:03:00.0", "went_to_sleep": False, "power_state": "active", "after": 60.0}
    BACK = {"pci": "0000:03:00.0", "went_to_sleep": True, "power_state": "suspended", "after": 14.2, "woke": True,
            "free_gib_after_wake": 22.31}
    LOST = {"pci": "0000:12:00.0", "went_to_sleep": True, "power_state": "suspended", "after": 17.1, "woke": False,
            "free_gib_after_wake": None}


class JudgeTests(unittest.TestCase):
    def test_starts_that_answered_ended_left_a_gib_free_and_kept_the_driver_quiet_pass(self):
        self.assertEqual(cold_starts.judge([start(), start(free=1.0)], [], 1.0), (True, []))

    def test_a_card_held_awake_passes_and_one_that_did_not_come_back_fails_with_it_named(self):
        self.assertEqual(cold_starts.judge([start()], [], 1.0, [Held.HELD, Held.BACK]), (True, []))
        self.assertEqual(cold_starts.judge([start()], [], 1.0, [Held.HELD, Held.LOST]),
                         (False, ["the card at 0000:12:00.0 fell asleep after the last stop and did not come back when "
                                  "read"]))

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

    def test_a_profile_loaded_whose_order_did_not_fill_the_tiers_fails_with_it_named(self):
        wrong = start()
        wrong["engine_report"] = {"expert_profile_pairs": 13248, "tiers_fill_in": "identifier order"}
        right = start()
        right["engine_report"] = {"expert_profile_pairs": 13248, "tiers_fill_in": "the expert profile's order"}
        silent = start()
        silent["engine_report"] = {"expert_profile_pairs": 13248, "tiers_fill_in": None}
        self.assertEqual(cold_starts.judge([right, start()], [], 1.0), (True, []))
        self.assertEqual(cold_starts.judge([wrong, silent], [], 1.0), (False, [
            "start 1: the engine loaded an expert profile and says the tiers fill in identifier order",
            "start 2: the engine loaded an expert profile and said nothing on the order its tiers filled in"]))

    def test_no_start_at_all_does_not_pass(self):
        self.assertEqual(cold_starts.judge([], [], 1.0), (False, []))


class MainTests(unittest.TestCase):
    def run_main(self, root: pathlib.Path, argv: list[str], starts: list[dict[str, Any]], logs: list[list[str]],
                 error: Exception | None = None,
                 idle: list[dict[str, Any]] | None = None) -> tuple[int, dict[str, Any] | None]:
        """Runs main() in `root` on two kernel-log readings: the one before the first start, then what the kernel said
        during the run (read by time); each cold start answers the next of `starts` or raises `error`; the step after
        the last stop answers the first of `idle` or a card held awake."""
        readings: list[int] = []
        made: list[int] = []

        def fake_start(*_: Any) -> dict[str, Any]:
            if error is not None:
                raise error
            index = len(made)
            made.append(1)
            return starts[index]

        def fake_log(*_: Any, **__: Any) -> list[str]:
            readings.append(1)
            return logs[min(len(readings) - 1, len(logs) - 1)]

        config = root / "maya-glm-sycl.json"
        config.write_text(json.dumps({"exe": str(root / "build" / "maya")}))
        out = root / "out"
        with patch.object(sys, "argv", ["cold_starts.py", "--engine", f"sycl={config}", "--probe",
                                        str(root / "sycl_probe"), "--out", str(out), *argv]), \
             patch.object(cold_starts, "kernel_log", side_effect=fake_log), \
             patch.object(cold_starts, "cold_start", side_effect=fake_start), \
             patch.object(cold_starts, "idle_and_wake", side_effect=lambda *_: (idle or [Held.HELD])[0]), \
             patch("builtins.print"):
            code = cold_starts.main()
        return code, (json.loads((out / "cold-starts.json").read_text())
                      if (out / "cold-starts.json").is_file() else None)

    def test_two_clean_starts_pass_and_leave_the_three_files(self):
        clean = bodies(KERNEL[6:9])
        with tempfile.TemporaryDirectory() as tmp:
            out = pathlib.Path(tmp) / "out"
            code, facts = self.run_main(pathlib.Path(tmp), [], [start(), start(free=1.62)],
                                        [bodies(KERNEL[:1]), clean])
            self.assertEqual(code, 0)
            assert facts is not None
            self.assertEqual((facts["pass"], len(facts["starts"]), facts["driver_lines"]), (True, 2, []))
            self.assertEqual((out / "dmesg-delta.log").read_text(), "".join(line + "\n" for line in clean))
            self.assertEqual((out / "dmesg-before.log").read_text(),
                             "1 lines of the kernel's at the start; the last 200 of them, newest last:\n"
                             + "".join(line + "\n" for line in bodies(KERNEL[:1])))
            report = (out / "restart.log").read_text()
            self.assertIn("start 1: HTTP 200, answered yes in 70 s; free after the answer 0000:03:00.0 1.25 GiB; the "
                          "engine ended: yes; the answer: '391'", report)
            self.assertIn("start 2: HTTP 200, answered yes in 70 s; free after the answer 0000:03:00.0 1.62 GiB", report)
            self.assertIn("the kernel log gained 3 line(s); the driver's lines of fault, error, reset or hang: 0", report)
            self.assertTrue(report.endswith("PASS\n"), report)

    def test_what_the_kernel_said_during_a_run_is_read_by_time_so_a_repeated_line_is_not_lost(self):
        flood = ["xe 0000:12:00.0: Runtime PM usage count underflow!"] * 300
        with tempfile.TemporaryDirectory() as tmp:
            code, facts = self.run_main(pathlib.Path(tmp), ["--starts", "1"], [start()], [flood + ["older"], flood])
            self.assertEqual(code, 0)
            assert facts is not None
            self.assertEqual(facts["not_listed"], {"0000:12:00.0": {"lines": 300, "said": {flood[0]: 300}}})
            self.assertEqual((pathlib.Path(tmp) / "out" / "dmesg-delta.log").read_text().splitlines(), flood)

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

    def test_a_card_that_fell_asleep_and_did_not_come_back_fails_with_it_named(self):
        with tempfile.TemporaryDirectory() as tmp:
            code, facts = self.run_main(pathlib.Path(tmp), ["--starts", "1"], [start()], [[]], idle=[Held.LOST])
            self.assertEqual(code, 1)
            assert facts is not None
            self.assertEqual((facts["pass"], facts["idle"], facts["driver_lines"]), (False, [Held.LOST], []))
            report = (pathlib.Path(tmp) / "out" / "restart.log").read_text()
            self.assertIn("the card at 0000:12:00.0: fell asleep 17 s after the last stop and DID NOT come back when read",
                          report)
            self.assertTrue(report.splitlines()[-1].startswith(
                "FAIL: the card at 0000:12:00.0 fell asleep after the last stop and did not come back when read"),
                report[-300:])

    def test_a_card_the_runtime_did_not_list_is_reported_and_does_not_fail_the_run(self):
        dead = ["xe 0000:12:00.0: Runtime PM usage count underflow!", "xe 0000:12:00.0: Runtime PM usage count underflow!",
                "xe 0000:12:00.0: [drm] PCI error: detected state = 3",
                "pcieport 0000:00:01.0: PCIe Bus Error: severity=Correctable"]
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            code, facts = self.run_main(root, ["--starts", "1"], [start()], [[], dead])
            self.assertEqual(code, 0)
            assert facts is not None
            self.assertEqual((facts["pass"], facts["driver_lines"]), (True, []))
            self.assertEqual(facts["not_listed"], {"0000:12:00.0": {"lines": 3, "said": {
                "xe 0000:12:00.0: Runtime PM usage count underflow!": 2,
                "xe 0000:12:00.0: [drm] PCI error: detected state = 3": 1}}})
            report = (root / "out" / "restart.log").read_text()
            self.assertIn("the kernel log gained 4 line(s); the driver's lines of fault, error, reset or hang: 0", report)
            self.assertIn("the card at 0000:12:00.0, which the runtime did not list in this run (dead or gone before it "
                          "began): 3 of the driver's lines of trouble name it; not counted against the run:", report)
            self.assertIn("   2 x xe 0000:12:00.0: Runtime PM usage count underflow!", report)
            self.assertTrue(report.endswith("PASS\n"), report)
            same_card_listed = start()
            same_card_listed["free_gib"] = {"0000:03:00.0": 1.25, "0000:12:00.0": 20.0}
            code, facts = self.run_main(root, ["--starts", "1"], [same_card_listed], [[], dead])
            self.assertEqual(code, 1)
            assert facts is not None
            self.assertEqual((facts["pass"], facts["driver_lines"], facts["not_listed"]), (False, dead[:3], {}))

    def test_a_start_s_engine_account_is_in_its_report_line_with_the_order_its_tiers_filled_in(self):
        with tempfile.TemporaryDirectory() as tmp:
            served = start()
            served["engine_report"] = {"loaded_free_mib": 1558, "free_gib_after_the_prompt": 1.2,
                                       "expert_profile_pairs": 13248, "tiers_fill_in": "the expert profile's order"}
            code, facts = self.run_main(pathlib.Path(tmp), ["--starts", "1"], [served], [[], []])
            self.assertEqual(code, 0)
            assert facts is not None
            self.assertEqual(facts["starts"][0]["engine_report"]["tiers_fill_in"], "the expert profile's order")
            report = (pathlib.Path(tmp) / "out" / "restart.log").read_text()
            self.assertIn("; the engine's own account: 1558 MiB free with everything loaded, 1.2 GiB after the prompt; "
                          "the tiers fill in the expert profile's order", report)
            self.assertTrue(report.endswith("PASS\n"), report)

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


class EngineAccountTests(unittest.TestCase):
    def test_the_engine_s_account_is_taken_from_the_lines_of_its_start(self):
        lines = ("glm fast: CUDA0: 1524 MiB too soon\n"
                 "maya serve: CUDA0: 1558 MiB of VRAM free with everything loaded\n"
                 "glm vram: prompt 27 tokens read in 4.3 s; VRAM free CUDA0 1.5 of 23.9 GB before, 1.2 after\n"
                 "glm vram: prompt 26 tokens read in 3.4 s; VRAM free CUDA0 1.2 of 23.9 GB before, 1.2 after\n")
        self.assertEqual(cold_starts.engine_report(lines),
                         {"loaded_free_mib": 1558, "free_gib_after_the_prompt": 1.2, "expert_profile_pairs": None,
                          "tiers_fill_in": None})
        self.assertEqual(cold_starts.engine_report("nothing of the kind\n"),
                         {"loaded_free_mib": None, "free_gib_after_the_prompt": None, "expert_profile_pairs": None,
                          "tiers_fill_in": None})
        self.assertEqual(cold_starts.account(None), "")
        said = cold_starts.account(cold_starts.engine_report(lines))
        self.assertTrue(said.startswith("; ") and "1558 MiB" in said and "1.2 GiB" in said, said)
        self.assertNotIn("GiB", cold_starts.account(cold_starts.engine_report("CUDA0: 1558 MiB of VRAM free with "
                                                                     "everything loaded\n")))

    def test_the_profile_an_engine_loaded_and_the_order_its_tiers_filled_in_are_read_from_its_lines(self):
        profile = "glm fast: the expert profile /home/admin/code/project-maya/data/expert-profile-glm.bin ranks 13248 (layer, expert) pairs\n"
        for filled in ("the expert profile's order", "the pack's prior order (expert_prior.txt)",
                       "identifier order (no expert profile, and the pack has no expert_prior.txt)",
                       "this machine's usage order first, then the expert profile's order"):
            report = cold_starts.engine_report(profile + f"glm fast: CUDA1 the tiers fill in {filled}\n")
            self.assertEqual((report["expert_profile_pairs"], report["tiers_fill_in"]), (13248, filled))
            self.assertTrue(cold_starts.account(report).endswith(f"; the tiers fill in {filled}"))
        both = cold_starts.engine_report("glm fast: CUDA0 the tiers fill in the expert profile's order\n"
                                         "glm fast: CUDA1 the tiers fill in the expert profile's order\n")
        self.assertEqual((both["expert_profile_pairs"], both["tiers_fill_in"]), (None, "the expert profile's order"))
        self.assertEqual(cold_starts.account(both), "; the tiers fill in the expert profile's order")

    def test_an_engine_that_loaded_a_profile_fills_its_tiers_in_its_order_or_the_start_does_not_pass(self):
        profile = "glm fast: the expert profile /x/expert-profile-glm.bin ranks 13248 (layer, expert) pairs\n"

        def fill(order: str) -> dict[str, Any]:
            return cold_starts.engine_report(profile + f"glm fast: CUDA0 the tiers fill in {order}\n")

        self.assertEqual(cold_starts.wrong_order(fill("the expert profile's order")), "")
        self.assertEqual(cold_starts.wrong_order(fill("this machine's usage order first, then the expert profile's order")),
                         "")
        identifier = "identifier order (no expert profile, and the pack has no expert_prior.txt)"
        self.assertEqual(cold_starts.wrong_order(fill(identifier)),
                         f"the engine loaded an expert profile and says the tiers fill in {identifier}")
        self.assertEqual(cold_starts.wrong_order(cold_starts.engine_report(profile)),
                         "the engine loaded an expert profile and said nothing on the order its tiers filled in")
        no_profile = cold_starts.engine_report("glm fast: CUDA0 the tiers fill in the pack's prior order (expert_prior.txt)\n")
        self.assertEqual((no_profile["expert_profile_pairs"], cold_starts.wrong_order(no_profile)), (None, ""))
        self.assertEqual(cold_starts.wrong_order(None), "")


class IdleAndWakeTests(unittest.TestCase):
    def test_a_card_that_stays_awake_is_said_so_and_not_read_again(self):
        with tempfile.TemporaryDirectory() as tmp:
            status = pathlib.Path(tmp) / "runtime_status"
            status.write_text("active\n")
            probe = pathlib.Path(tmp) / "sycl_probe"
            probe.write_text("#!/bin/sh\nexit 3\n")
            probe.chmod(probe.stat().st_mode | stat.S_IXUSR)
            card = cold_starts.idle_and_wake("0000:03:00.0", probe, 0, status)
            self.assertEqual(cold_starts.idle_and_wake("0000:ff:00.0", probe, 0, pathlib.Path(tmp) / "none"),
                             {"pci": "0000:ff:00.0", "went_to_sleep": False, "power_state": "absent", "after": 0.0})
        self.assertEqual((card["went_to_sleep"], card["power_state"], "woke" in card), (False, "active", False))

    def test_a_card_that_fell_asleep_is_read_again(self):
        line = ("[{}] lz=1 platform='x' name='y' driver='z' mem=23.91GiB free={}GiB max_alloc=22.7GiB pci={}\n")
        with tempfile.TemporaryDirectory() as tmp:
            status = pathlib.Path(tmp) / "runtime_status"
            status.write_text("suspended\n")
            probe = pathlib.Path(tmp) / "sycl_probe"
            probe.write_text("#!/bin/sh\necho 'gpu devices: 1'\necho \"" + line.format(0, "22.31", "0000:03:00.0")
                             + "\"\n")
            probe.chmod(probe.stat().st_mode | stat.S_IXUSR)
            card = cold_starts.idle_and_wake("0000:03:00.0", probe, 0, status)
            probe.write_text("#!/bin/sh\necho 'gpu devices: 0'\n")
            probe.chmod(probe.stat().st_mode | stat.S_IXUSR)
            lost = cold_starts.idle_and_wake("0000:03:00.0", probe, 0, status)
        self.assertEqual((card["went_to_sleep"], card["woke"], card["free_gib_after_wake"]), (True, True, 22.31))
        self.assertEqual((lost["went_to_sleep"], lost["woke"], lost["free_gib_after_wake"]), (True, False, None))


class ReportLines(unittest.TestCase):
    def test_the_line_of_a_card_after_the_last_stop(self):
        self.assertEqual(cold_starts.after_the_last_stop(Held.HELD),
                         "did not fall asleep within 60 s of the last stop (its power state: active); not read again")
        back = cold_starts.after_the_last_stop(Held.BACK)
        self.assertTrue("14 s after the last stop" in back and "22.31 GiB free" in back, back)

    def test_the_lines_of_a_card_the_runtime_did_not_list(self):
        lines = cold_starts.not_listed_lines({"0000:12:00.0": ["underflow"] * 3 + ["PCI error"]})
        self.assertEqual(lines, ["the card at 0000:12:00.0, which the runtime did not list in this run (dead or gone "
                                 "before it began): 4 of the driver's lines of trouble name it; not counted against the run:",
                                 "   3 x underflow", "   1 x PCI error"])
        self.assertEqual(cold_starts.not_listed_lines({}), [])


if __name__ == "__main__":
    unittest.main()
