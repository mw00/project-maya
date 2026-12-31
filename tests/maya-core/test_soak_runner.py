#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Spec: docs/maya-core/spec/contract-gates.md
"""Unit & live short-soak tests for tests/maya-core/soak_runner.py (Task #22)."""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
for p in (ROOT, ROOT / "tests" / "maya-core"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import soak_runner as sr  # noqa: E402
from maya_app.serve import SimpleTokenizer, create_server  # noqa: E402
from test_maya_app_serve_h16 import InProcessMockEngine  # noqa: E402


class TestSoakRunner(unittest.TestCase):
    def test_live_short_soak_flat_rss_vram_fds(self) -> None:
        tok = SimpleTokenizer()
        eng = InProcessMockEngine(
            parallel=4, token_delay=0.0,
            token_producer=lambda req, handle: tok.encode("Fair parallel response tokens " * 3),
        )
        httpd = create_server(eng, port=0, tokenizer=tok)
        host, port = httpd.start_background()
        base = f"http://{host}:{port}"
        try:
            with tempfile.TemporaryDirectory() as tmp:
                jout = Path(tmp) / "soak.json"
                rc = sr.main([
                    "--url", base,
                    "--duration-s", "2.5",
                    "--warmup-s", "0.5",
                    "--parallel", "4",
                    "--json-out", str(jout),
                ])
                self.assertEqual(rc, 0)
                rep = json.loads(jout.read_text(encoding="utf-8"))
                self.assertTrue(rep["passed"])
                self.assertGreaterEqual(rep["completed_requests"], 8)
                self.assertGreaterEqual(rep["disconnect_waves"], 1)
                self.assertLessEqual(rep["fd_drift"], 16)
                self.assertLessEqual(rep["rss_drift_mib"], 64.0)
        finally:
            httpd.stop()
            eng.close()

    def test_load_unload_cycle_failure_is_reported(self) -> None:
        rep = sr.run_soak(
            duration_s=0.3,
            warmup_s=0.0,
            load_unload_cmd=[sys.executable, "-c", "import sys; sys.exit(3)"],
        )
        self.assertFalse(rep.passed)
        self.assertTrue(any("rc=3" in e for e in rep.errors))


if __name__ == "__main__":
    unittest.main()
