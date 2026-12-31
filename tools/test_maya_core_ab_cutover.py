#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Project Maya - Maya-Core
"""Unit tests for tools/maya_core_ab_cutover.py (Track 4)."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "tools") not in sys.path:
    sys.path.insert(0, str(ROOT / "tools"))

import maya_core_ab_cutover as AB  # noqa: E402


MOCK_SERVE_ENGINE = r"""
import sys

print("INFO engine=mock model=hy4 max_context=262144", flush=True)
print("STAT vram_used_mib=12400.5", flush=True)
print("READY", flush=True)
for raw in sys.stdin:
    s = raw.strip()
    if s.startswith("GEN"):
        for tok in (101, 202, 303, 404, 505):
            print(f"TOK {tok}", flush=True)
        print("DONE finish=stop prompt_tokens=128 prefill_ms=10.0 generated=5 decode_ms=25.0", flush=True)
    elif s == "QUIT":
        break
"""

MOCK_STOP_ENGINE = r"""
import sys, time

print("INFO engine=mock_stop", flush=True)
print("READY", flush=True)
for raw in sys.stdin:
    s = raw.strip()
    if s.startswith("GEN"):
        print("TOK 11", flush=True)
        print("TOK 22", flush=True)
        # Wait for STOP command from harness
        nxt = sys.stdin.readline().strip()
        if nxt == "STOP":
            print("DONE finish=cancel generated=2 decode_ms=5.0", flush=True)
        else:
            print("DONE finish=stop generated=2 decode_ms=5.0", flush=True)
    elif s == "QUIT":
        break
"""


class TestAbCutoverHarness(unittest.TestCase):
    def test_strict_six_model_scope(self):
        self.assertEqual(set(AB.IN_SCOPE_MODELS.keys()), {"qwen4moe", "ik2", "nemochonk", "glm53", "ds4", "hy4"})
        for ok in ("qwen4moe", "ik2", "nemochonk", "glm53", "ds4", "hy4", "HY4"):
            self.assertIn(AB.validate_model_id(ok), AB.IN_SCOPE_MODELS)
        for bad in ("mm3", "minimax", "ling", "qwen38", "glm53-744b", "ik2-small", "unknown-model"):
            with self.assertRaises(ValueError):
                AB.validate_model_id(bad)

    def test_kld_and_ab_evaluation(self):
        self.assertAlmostEqual(AB.kl_divergence([1.0, 2.0, 3.0], [1.0, 2.0, 3.0]), 0.0, places=12)
        small_kld = AB.kl_divergence([1.0, 2.0, 3.0], [1.001, 1.999, 3.0])
        self.assertGreater(small_kld, 0.0)
        self.assertLess(small_kld, 1e-5)

        leg = AB.RunMetrics(
            engine="maya-hy4",
            tokens=[10, 20, 30],
            logit_rows=[[0.1, 2.5, -0.3], [1.2, 0.4, 3.1]],
            prefill_tok_s=1000.0,
            decode_tok_s=100.0,
        )
        cor_ok = AB.RunMetrics(
            engine="maya-core",
            tokens=[10, 20, 30],
            logit_rows=[[0.101, 2.500, -0.299], [1.199, 0.401, 3.100]],
            prefill_tok_s=1120.0,
            decode_tok_s=104.0,
        )
        res = AB.evaluate_ab_pair("hy4", "greedy_single_gpu", leg, cor_ok)
        self.assertEqual(res.status, "PASS")
        self.assertTrue(res.greedy["exact_match"])
        self.assertEqual(res.top1_agreement, 1.0)
        self.assertAlmostEqual(res.decode_ratio, 1.04, places=4)

        # Speed regression + token mismatch fail loudly
        cor_bad = AB.RunMetrics(
            engine="maya-core",
            tokens=[10, 99, 30],
            logit_rows=[[5.0, -5.0, -5.0], [1.2, 0.4, 3.1]],
            prefill_tok_s=700.0,
            decode_tok_s=70.0,
        )
        res_bad = AB.evaluate_ab_pair("hy4", "greedy_single_gpu", leg, cor_bad)
        self.assertEqual(res_bad.status, "FAIL")
        self.assertGreaterEqual(len(res_bad.reasons), 3)

    def test_serve_probe_and_stop_cancel(self):
        with tempfile.TemporaryDirectory() as td:
            eng_py = Path(td) / "mock_eng.py"
            eng_py.write_text(MOCK_SERVE_ENGINE, encoding="utf-8")
            m = AB.run_serve_probe([sys.executable, str(eng_py)], [1, 2, 3], max_new=5, engine_label="mock")
            self.assertEqual(m.error, "")
            self.assertEqual(m.tokens, [101, 202, 303, 404, 505])
            self.assertAlmostEqual(m.prefill_tok_s, 12800.0, places=1)
            self.assertAlmostEqual(m.decode_tok_s, 200.0, places=1)
            self.assertAlmostEqual(m.vram_peak_mib, 12400.5, places=1)

            stop_py = Path(td) / "mock_stop.py"
            stop_py.write_text(MOCK_STOP_ENGINE, encoding="utf-8")
            ms = AB.run_serve_probe(
                [sys.executable, str(stop_py)],
                [1, 2],
                max_new=64,
                send_stop_after_tokens=2,
                engine_label="mock-stop",
            )
            self.assertEqual(ms.finish, "cancel")
            self.assertEqual(ms.tokens, [11, 22])

    def test_markdown_and_json_reports(self):
        with tempfile.TemporaryDirectory() as td:
            fake_dir = Path(td) / "hy4_pack"
            fake_dir.mkdir()
            (fake_dir / "Hy4.1-flash-INT4-drafter.dfly2").write_bytes(b"DFLY")
            ins = AB.inspect_artifact("maya-core", "hy4", fake_dir)
            self.assertTrue(ins["inspect_ok"])
            self.assertEqual(len(ins["companions"]), 1)

            leg = AB.RunMetrics(engine="maya-hy4", tokens=[1, 2], prefill_tok_s=1000.0, decode_tok_s=80.0)
            cor = AB.RunMetrics(engine="maya-core", tokens=[1, 2], prefill_tok_s=1050.0, decode_tok_s=84.0)
            res = [AB.evaluate_ab_pair("hy4", "greedy", leg, cor)]
            md = AB.format_markdown_report([ins], res)
            self.assertIn("`hy4`", md)
            self.assertIn("**PASS**", md)
            self.assertIn("EXACT", md)

            jpath = Path(td) / "report.json"
            AB.write_json_report(jpath, [ins], res)
            parsed = json.loads(jpath.read_text(encoding="utf-8"))
            self.assertEqual(len(parsed["in_scope_models"]), 6)
            self.assertEqual(parsed["results"][0]["status"], "PASS")


if __name__ == "__main__":
    unittest.main()
