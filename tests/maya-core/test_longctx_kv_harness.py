#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Spec: docs/maya-core/spec/test-runner.md
"""Unit tests for tools/longctx_kv_harness.py (Task #21)."""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))

import longctx_kv_harness as lc  # noqa: E402


class TestLongCtxKvHarness(unittest.TestCase):
    def test_kld_and_perplexity_math(self) -> None:
        ref = [[2.0, 0.5, -1.0, 0.0], [0.1, 3.0, -0.5, 0.2]]
        # Identical logits => KLD == 0.0
        self.assertAlmostEqual(lc.kl_divergence_rows(ref, ref), 0.0, places=9)
        # Shifted logits => positive KLD
        shifted = [[0.0, 2.0, 1.0, 0.0], [2.5, 0.1, -0.5, 0.2]]
        self.assertGreater(lc.kl_divergence_rows(ref, shifted), 0.5)
        # Confident target IDs => low PPL
        ppl = lc.perplexity_from_logits(ref, [0, 1])
        self.assertGreater(ppl, 1.0)
        self.assertLess(ppl, 2.0)

    def test_full_32k_to_1m_passing_curve(self) -> None:
        core_data = [
            {"ctx_len": 32768,   "kv_format": "f16", "kv_vram_mib": 1024, "spilled_mib": 0,    "prefill_tps": 1600, "decode_tps": 52.0, "ppl": 6.10, "kld_vs_fp16": 0.001},
            {"ctx_len": 65536,   "kv_format": "f16", "kv_vram_mib": 2048, "spilled_mib": 0,    "prefill_tps": 1480, "decode_tps": 46.0, "ppl": 6.12, "kld_vs_fp16": 0.002},
            {"ctx_len": 131072,  "kv_format": "fp8", "kv_vram_mib": 2048, "spilled_mib": 512,  "prefill_tps": 1310, "decode_tps": 39.0, "ppl": 6.15, "kld_vs_fp16": 0.008},
            {"ctx_len": 262144,  "kv_format": "fp8", "kv_vram_mib": 4096, "spilled_mib": 2048, "prefill_tps": 1120, "decode_tps": 31.0, "ppl": 6.18, "kld_vs_fp16": 0.012},
            {"ctx_len": 1048576, "kv_format": "fp8", "kv_vram_mib": 8192, "spilled_mib": 8192, "prefill_tps": 860,  "decode_tps": 22.0, "ppl": 6.21, "kld_vs_fp16": 0.019},
        ]
        legacy_data = [dict(x, decode_tps=x["decode_tps"] * 0.96, prefill_tps=x["prefill_tps"] * 0.95) for x in core_data]
        with tempfile.TemporaryDirectory() as tmp:
            inp = Path(tmp) / "curve.json"
            jout = Path(tmp) / "out.json"
            mout = Path(tmp) / "out.md"
            inp.write_text(json.dumps({"model": "qwen4moe", "core": core_data, "legacy": legacy_data}), encoding="utf-8")
            rc = lc.main(["--input", str(inp), "--json-out", str(jout), "--md-out", str(mout)])
            self.assertEqual(rc, 0)
            rep = json.loads(jout.read_text(encoding="utf-8"))
            self.assertTrue(rep["passed"])
            self.assertEqual(len(rep["rows"]), 5)
            md = mout.read_text(encoding="utf-8")
            for tok in ("`32K`", "`64K`", "`128K`", "`256K`", "`1M`"):
                self.assertIn(tok, md)

    def test_flags_kld_jump_and_throughput_cliff(self) -> None:
        pts = [
            lc.ContextPoint(32768, "core", "f16", 1024, 1500, 50.0, ppl=6.1, kld_vs_fp16=0.002),
            lc.ContextPoint(65536, "core", "fp8", 2048, 1200, 12.0, ppl=9.5, kld_vs_fp16=0.32),
        ]
        leg = [
            lc.ContextPoint(32768, "v1.2.38", "f16", 1024, 1500, 50.0, ppl=6.1, kld_vs_fp16=0.0),
            lc.ContextPoint(65536, "v1.2.38", "f16", 2048, 1300, 44.0, ppl=6.15, kld_vs_fp16=0.0),
        ]
        rows, ok = lc.evaluate_curve(pts, leg)
        self.assertFalse(ok)
        self.assertTrue(any("KLD jump" in f for f in rows[1].flags))
        self.assertTrue(any("PPL degradation" in f for f in rows[1].flags))
        self.assertTrue(any("throughput cliff" in f for f in rows[1].flags))


if __name__ == "__main__":
    unittest.main()
