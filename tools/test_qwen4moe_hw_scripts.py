# SPDX-License-Identifier: Apache-2.0
# Project Maya - qwen4moe
"""tools/test_qwen4moe_hw_scripts.py - the per-PC scripts of the hardware validation (tools/qwen4/hw/, plan Step 9).

Without a GPU and without building anything: the files exist and are documented, no script names a machine, a user or
an address, --help works, the argument checks answer with their own exit codes, the three scripts print a plan with
--dry-run (the harness's dry run, so nothing is built or run), collect.py merges the report.json files of a folder of
runs into one report.md and report.json, and the PowerShell script declares the options its machine's rules need (its
syntax is parsed with pwsh when this PC has it; it cannot be installed from PyPI, so that check skips when it is
absent).

    python -m pytest tools/test_qwen4moe_hw_scripts.py -q
"""

from __future__ import annotations

import importlib.util
import json
import re
import shutil
import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HW = ROOT / "tools" / "qwen4" / "hw"
NVIDIA = HW / "run_linux_nvidia.sh"
AMD = HW / "run_linux_amd.sh"
WINDOWS = HW / "run_windows.ps1"
COLLECT = HW / "collect.py"
README = HW / "README.md"

SCRIPTS = (NVIDIA, AMD, WINDOWS, COLLECT)


def load_collect():
    spec = importlib.util.spec_from_file_location("hw_collect", COLLECT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def run(cmd, timeout=300, cwd=None):
    return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, cwd=cwd)


def have(*tools):
    return all(shutil.which(t) for t in tools)


def read(path):
    return Path(path).read_text(encoding="utf-8")


class TestFiles(unittest.TestCase):
    def test_the_folder_holds_what_the_readme_names(self):
        for p in SCRIPTS + (README,):
            self.assertTrue(p.is_file(), f"missing {p}")
        text = read(README)
        for p in SCRIPTS:
            self.assertIn(p.name, text, f"{p.name} is not in the README")

    def test_the_shell_scripts_are_bash(self):
        for p in (NVIDIA, AMD):
            self.assertTrue(read(p).startswith("#!/usr/bin/env bash"), p)

    def test_no_machine_user_or_address(self):
        """The brief's rule for these scripts: every value is an option, nothing names the owner's machines."""
        banned = re.compile(r"\b(jupiter|uranus|venus|neptune|mercury|sun)\b", re.IGNORECASE)
        ipv4 = re.compile(r"(?<![\w.])(\d{1,3}\.){3}\d{1,3}(?![\w.])")
        loopback = {"127.0.0.1", "0.0.0.0"}
        home = re.compile(r"/home/|/Users/|[A-Za-z]:\\Users\\")
        for p in SCRIPTS + (README,):
            text = read(p)
            hits = [("a machine name", m) for m in [banned.search(text)] if m]
            hits += [("an address", m) for m in ipv4.finditer(text) if m.group(0) not in loopback]
            hits += [("a home path", m) for m in [home.search(text)] if m]
            for what, hit in hits:
                line = text[:hit.start()].count("\n") + 1
                self.fail(f"{p.name}: {what} on line {line}: {hit.group(0)}")

    def test_no_system_administration(self):
        """Nothing here stops, restarts or reconfigures the owner's services or the machine."""
        dangerous = re.compile(r"\b(sudo|systemctl|service\s+\w+\s+(start|stop|restart)|reboot|shutdown\s+-|"
                               r"killall|pkill)\b")
        for p in SCRIPTS:
            text = read(p)
            self.assertIsNone(dangerous.search(text),
                              f"{p.name}: {dangerous.search(text).group(0) if dangerous.search(text) else ''}")

    def test_the_windows_script_declares_the_rules_of_its_machine(self):
        text = read(WINDOWS)
        self.assertTrue(text.startswith("# Project Maya - qwen4moe"))
        self.assertIn("#Requires -Version 5.1", text)
        for name in ("LockDir", "Gpus", "Rows", "MaxTemp", "WslDistro", "WslRepo", "WslconfigMemoryGb",
                     "SkipWindows", "SkipWsl", "ServerPort", "ServerInUseOk", "DryRun", "Resume", "Repo", "Out",
                     "NoLock", "LockHeldOk", "MinFreeGb", "WslModel", "WslMmproj"):
            self.assertRegex(text, rf"\[\s*\w+\s*\]\s*\${name}\b", f"the parameter {name} is not declared")
        self.assertRegex(text, r"\[string\[\]\]\$HotFlag", "the parameter HotFlag is not declared")
        # the .wslconfig rule: a backup first, and the original back at the end
        self.assertIn("wslconfig.orig", text)
        self.assertIn("Copy-Item", text)
        self.assertRegex(text, r"\.wslconfig restored")


class TestHelp(unittest.TestCase):
    def test_help_prints_the_options(self):
        for p in (NVIDIA, AMD):
            r = run(["bash", str(p), "--help"])
            self.assertEqual(r.returncode, 0, r.stderr)
            self.assertIn("Exit status", r.stdout)
            self.assertIn("--dry-run", r.stdout)
            self.assertIn("--lock-dir", r.stdout)

    def test_an_unknown_option_is_a_usage_error(self):
        for p in (NVIDIA, AMD):
            r = run(["bash", str(p), "--no-such-option"])
            self.assertEqual(r.returncode, 2, r.stdout + r.stderr)

    def test_a_gpu_the_machine_forbids_is_refused(self):
        r = run(["bash", str(NVIDIA), "--gpus", "0,3", "--never-gpu", "3", "--dry-run"])
        self.assertEqual(r.returncode, 2, r.stdout)
        self.assertIn("forbids", r.stderr)

    def test_collect_wants_a_folder_of_runs(self):
        self.assertEqual(run([sys.executable, str(COLLECT)]).returncode, 2)
        self.assertEqual(run([sys.executable, str(COLLECT), str(HW)]).returncode, 2)


@unittest.skipUnless(have("bash", "cmake", "ctest", "ninja"), "needs bash, cmake, ctest and ninja")
class TestDryRun(unittest.TestCase):
    """The plan of each Linux script, through the harness's own dry run: nothing is built, nothing is run."""

    def plan(self, script, tmp):
        r = run(["bash", str(script), "--dry-run", "--backends", "cpu", "--rows", "build", "--out", str(tmp),
                 "--python", sys.executable], timeout=180)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        logs = list(Path(tmp).glob("*/harness.log"))
        self.assertEqual(len(logs), 1, r.stdout)
        text = read(logs[0])
        self.assertIn("plan (dry run, nothing is run)", text)
        self.assertIn("expected time", text)
        self.assertIn("build-cpu", text)
        return r.stdout

    def test_nvidia(self):
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            out = self.plan(NVIDIA, tmp)
            self.assertIn("dry run: nothing was built or run", out)

    def test_amd(self):
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            out = self.plan(AMD, tmp)
            self.assertIn("dry run: nothing was built or run", out)

    def test_a_dry_run_plans_the_default_backends(self):
        """The default backends of each PC, on a machine whose port is busy and whose disk is small: a dry run
        prints the plan with a warning instead of stopping at a check that belongs to a real run."""
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            for script in (NVIDIA, AMD):
                r = run(["bash", str(script), "--dry-run", "--out", tmp, "--python", sys.executable], timeout=180)
                self.assertEqual(r.returncode, 0, script.name + ": " + r.stdout + r.stderr)
                self.assertIn("dry run: nothing was built or run", r.stdout)
            logs = sorted(Path(tmp).glob("*/harness.log"))
            self.assertEqual(len(logs), 2, r.stdout)   # one run folder per script
            for log in logs:
                text = read(log)
                self.assertIn("plan (dry run, nothing is run)", text)
                self.assertIn("backends:", text)

    def test_the_machines_own_lock_file_can_be_named(self):
        """Plan 9.0c names a lock file per machine: --lock takes it instead of the wrapper's <lock dir>/gpu<N>."""
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            lock = Path(tmp) / "locks" / "gpu-lock"
            r = run(["bash", str(AMD), "--dry-run", "--out", tmp, "--python", sys.executable,
                     "--lock", str(lock)], timeout=180)
            self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
            self.assertIn(str(lock), r.stdout)
            self.assertEqual(lock.parent.is_dir(), True)   # the wrapper made the folder the lock lives in

    def test_resume_reuses_the_folder_of_the_earlier_attempt(self):
        """A dropped run goes on where it stopped: the newest folder of the label, not a second one."""
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            base = ["bash", str(NVIDIA), "--dry-run", "--backends", "cpu", "--rows", "build", "--out", tmp,
                    "--python", sys.executable]
            first = run(base, timeout=180)
            self.assertEqual(first.returncode, 0, first.stdout + first.stderr)
            second = run(base + ["--resume"], timeout=180)
            self.assertEqual(second.returncode, 0, second.stdout + second.stderr)
            self.assertIn("continuing in", second.stdout)
            self.assertEqual(len(list(Path(tmp).glob("*/harness.log"))), 1, second.stdout)

    def test_the_two_folders_of_one_pc_merge(self):
        """collect.py on a folder of two runs: one report.md, one report.json, the items tagged with their run."""
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            for name, status in (("windows", "pass"), ("wsl", "known_fail")):
                d = tmp / name
                d.mkdir()
                rep = {"commit": "abc123", "machine": {"os": "Windows 11", "cpu": "x", "gpus": []},
                       "backends": ["sycl"], "rows": ["build"], "aborted": None, "restored": [],
                       "counts": {status: 1},
                       "items": [{"item": "build-sycl", "row": "build", "backend": "sycl", "status": status,
                                  "reason": "the reason of " + name}]}
                (d / "report.json").write_text(json.dumps(rep), encoding="utf-8")
            r = run([sys.executable, str(COLLECT), str(tmp)])
            self.assertEqual(r.returncode, 0, r.stderr)
            mod = load_collect()
            # the two harness items of each run, plus one not_run item per plan row the run did not measure:
            # a report cannot read as full Step 9 coverage when a row of plan 9.2 was never measured
            gaps = len(mod.PLAN_ROWS) + len(mod.HARNESS_ROWS) - 1   # build was asked for
            total = 2 + 2 * gaps   # one harness item per run
            merged = json.loads(read(tmp / "report.json"))
            self.assertEqual(len(merged["items"]), total)
            self.assertEqual({i["run"] for i in merged["items"]}, {"windows", "wsl"})
            self.assertEqual(merged["counts"], {"pass": 1, "known_fail": 1, "not_run": 2 * gaps})
            self.assertEqual(sum(sum(x["counts"].values()) for x in merged["runs"]), len(merged["items"]))
            md = read(tmp / "report.md")
            self.assertIn("| Row | `windows` | `wsl` |", md)
            self.assertIn("**windows / build-sycl** pass", md)
            self.assertIn("| e | not_run | not_run |", md)
            self.assertIn("no harness row yet", md)
            self.assertIn("not in this run's rows (build)", md)
            # a second run reads the same runs and not its own report: the count does not grow
            r = run([sys.executable, str(COLLECT), str(tmp)])
            self.assertEqual(r.returncode, 0, r.stderr)
            self.assertEqual(len(json.loads(read(tmp / "report.json"))["items"]), total)


@unittest.skipUnless(shutil.which("pwsh"), "no pwsh on this PC (it cannot be installed from PyPI)")
class TestPwshSyntax(unittest.TestCase):
    def test_the_windows_script_parses(self):
        cmd = ("$e = $null; [System.Management.Automation.Language.Parser]::ParseFile('" + str(WINDOWS) +
               "', [ref]$null, [ref]$e) | Out-Null; if ($e) { $e | ForEach-Object { Write-Output $_.Message }; "
               "exit 1 }")
        r = run(["pwsh", "-NoProfile", "-NonInteractive", "-Command", cmd], timeout=120)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)


if __name__ == "__main__":
    unittest.main()
