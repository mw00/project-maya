#!/usr/bin/env python3
# Project Maya - qwen4moe
"""Tests for the qwen4moe clean-room guard, tools/check_qwen4moe_clean.py.

1. The guard's self-test: temporary trees with violations of every rule (R1 to R6) must fail exactly where
   expected, and a clean tree must pass.
2. The guard on this repository must pass, in well under a minute.
3. Usage errors exit with status 2.

Standard library only, no pytest:   python3 tests/qwen4moe/test_clean_guard.py
or:                                 python3 -m unittest discover -s tests/qwen4moe -p "test_*.py"
The exit status is non-zero when a test fails.
"""

import json
import os
import subprocess
import sys
import time
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
GUARD = os.path.join(ROOT, "tools", "check_qwen4moe_clean.py")
TIME_LIMIT_S = 60.0


def run_guard(*args):
    return subprocess.run([sys.executable, GUARD, *args], capture_output=True, text=True, timeout=600)


class CleanGuardTest(unittest.TestCase):
    def test_1_self_test(self):
        r = run_guard("--self-test")
        last = r.stdout.strip().splitlines()[-1] if r.stdout.strip() else "(no output)"
        sys.stderr.write(f"\n  guard self-test: exit {r.returncode}, {last}\n")
        self.assertEqual(r.returncode, 0, f"the guard's self-test failed:\n{r.stdout}{r.stderr}")
        self.assertRegex(last, r"^self-test: (\d+)/\1 checks passed$")

    def test_2_repository_is_clean(self):
        t0 = time.monotonic()
        r = run_guard("--root", ROOT, "--json")
        elapsed = time.monotonic() - t0
        self.assertIn(r.returncode, (0, 1), f"the guard did not run (exit {r.returncode}):\n{r.stderr}")
        report = json.loads(r.stdout)
        found = "\n".join(f"{v['path']}:{v['line']}: {v['rule']}: {v['message']}" for v in report["violations"])
        sys.stderr.write(f"\n  guard on the repository: exit {r.returncode}, {len(report['violations'])} "
                         f"violations, {len(report['waived'])} waived, {elapsed:.2f} s\n")
        self.assertEqual(r.returncode, 0, "the clean-room guard found violations:\n" + found)
        self.assertTrue(report["ok"])
        self.assertEqual(sum(report["counts"].values()), 0)
        self.assertLess(elapsed, TIME_LIMIT_S, "the guard is too slow for CI")

    def test_3_usage_errors(self):
        self.assertEqual(run_guard("--root", os.path.join(ROOT, "no-such-directory-q4")).returncode, 2)
        self.assertEqual(run_guard("--no-such-option").returncode, 2)


if __name__ == "__main__":
    unittest.main(verbosity=2)
