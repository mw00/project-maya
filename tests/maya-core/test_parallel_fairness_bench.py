#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Spec: docs/maya-core/spec/test-runner.md
"""Unit & live local-HTTP tests for tools/parallel_fairness_bench.py (Task #23)."""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
for p in (ROOT, ROOT / "tools"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import parallel_fairness_bench as pfb  # noqa: E402
from maya_app.serve import SimpleTokenizer, create_server  # noqa: E402
from test_maya_app_serve_h16 import InProcessMockEngine  # noqa: E402


class TestParallelFairnessBench(unittest.TestCase):
    def test_live_http_1_2_4_8_clients_and_outputs(self) -> None:
        tok = SimpleTokenizer()
        eng = InProcessMockEngine(
            parallel=4, token_delay=0.002,
            token_producer=lambda req, handle: tok.encode("Fair parallel response tokens " * 3),
        )
        httpd = create_server(eng, port=0, tokenizer=tok)
        host, port = httpd.start_background()
        base = f"http://{host}:{port}"
        try:
            summaries = pfb.benchmark_endpoint(
                base,
                concurrencies=(1, 2, 4, 8),
                short_max_tokens=16,
                long_max_tokens=24,
            )
        finally:
            httpd.stop()
            eng.close()

        self.assertEqual([s.concurrency for s in summaries], [1, 2, 4, 8])
        for s in summaries:
            self.assertEqual(s.failures, 0)
            self.assertGreater(s.aggregate_decode_tps, 0.0)
            self.assertGreater(s.jain_fairness, 0.7)
            self.assertFalse(s.starved)

        rows, ok = pfb.compare_runs(summaries, summaries)
        self.assertTrue(ok)
        md = pfb.format_markdown(rows)
        self.assertIn("| 8 |", md)
        self.assertIn("PASS", md)

    def test_detects_latency_regression_and_starvation(self) -> None:
        core = [
            pfb.ConcurrencySummary(4, 4, 0, 50.0, 200.0, 220.0, 10.0, 15.0, 40.0, 6500.0, 0.45, True),
        ]
        legacy = [
            pfb.ConcurrencySummary(4, 4, 0, 40.0, 100.0, 110.0, 8.0, 12.0, 80.0, 120.0, 0.95, False),
        ]
        rows, ok = pfb.compare_runs(core, legacy)
        self.assertFalse(ok)
        flags = " ".join(rows[0]["flags"])
        self.assertIn("starvation", flags)
        self.assertIn("agg tok/s regression", flags)
        self.assertIn("TTFT p95 regression", flags)

        with tempfile.TemporaryDirectory() as tmp:
            cj = Path(tmp) / "core.json"
            lj = Path(tmp) / "leg.json"
            cj.write_text(json.dumps([core[0].__dict__]), encoding="utf-8")
            lj.write_text(json.dumps([legacy[0].__dict__]), encoding="utf-8")
            rc = pfb.main(["--core-json", str(cj), "--legacy-json", str(lj)])
            self.assertEqual(rc, 1)


if __name__ == "__main__":
    unittest.main()
