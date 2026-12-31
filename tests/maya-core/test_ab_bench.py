#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Spec: docs/maya-core/spec/contract-gates.md
"""Unit tests for tools/maya_core_ab_bench.py across all 6 in-scope models."""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Mapping, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))

import maya_core_ab_bench as ab  # noqa: E402


class TestMayaCoreAbBench(unittest.TestCase):
    def test_all_six_in_scope_models_pass_and_isolate_profiles(self) -> None:
        seen_profiles = []

        def fake_runner(cmd: Sequence[str], env: Mapping[str, str]) -> Tuple[int, str, str]:
            idx = cmd.index("--profile")
            prof = Path(cmd[idx + 1])
            # Verify freshly isolated profile path does not pre-exist.
            self.assertFalse(prof.exists())
            self.assertEqual(env.get("MAYA_PROFILE_RESET"), "1")
            seen_profiles.append(str(prof))
            is_core = "maya-core" in cmd[0]
            payload = {
                "prefill_tps": 1450.0 if is_core else 1400.0,
                "decode_tps": 64.5 if is_core else 62.0,
                "vram_mib": 14200.0 if is_core else 14600.0,
                "tokens": [101, 202, 303, 404, 505],
                "logits": [0.1, -0.5, 2.3, 1.1, -0.2],
            }
            return 0, json.dumps(payload) + "\n", ""

        cfg = {
            "prompt_ids": [1, 2, 3, 4],
            "max_tokens": 5,
            "models": [
                {
                    "model": m,
                    "core_bin": "/bin/maya-core",
                    "legacy_bin": f"/bin/maya-{m}-v1238",
                    "model_path": f"/models/{m}.gguf",
                }
                for m in ab.IN_SCOPE_MODELS
            ],
        }
        reports, ok = ab.evaluate_suite(cfg, runner=fake_runner)
        self.assertTrue(ok)
        self.assertEqual(len(reports), 6)
        self.assertEqual(len(set(seen_profiles)), 12)
        md = ab.format_markdown(reports)
        for m in ab.IN_SCOPE_MODELS:
            self.assertIn(f"`{m}`", md)
            self.assertIn("PASS", md)

    def test_greedy_mismatch_exits_nonzero(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cfg_path = Path(tmp) / "cfg.json"
            json_out = Path(tmp) / "out.json"
            md_out = Path(tmp) / "out.md"
            cfg_path.write_text(
                json.dumps(
                    {
                        "models": [
                            {
                                "model": "qwen4moe",
                                "core_metrics": {
                                    "prefill_tps": 1000.0,
                                    "decode_tps": 80.0,
                                    "vram_mib": 10000.0,
                                    "tokens": [1, 2, 999],
                                    "logits": [1.0, 2.0, 3.0],
                                },
                                "legacy_metrics": {
                                    "prefill_tps": 1000.0,
                                    "decode_tps": 80.0,
                                    "vram_mib": 10000.0,
                                    "tokens": [1, 2, 3],
                                    "logits": [1.0, 2.0, 3.0],
                                },
                            }
                        ]
                    }
                ),
                encoding="utf-8",
            )
            rc = ab.main(["--config", str(cfg_path), "--json-out", str(json_out), "--md-out", str(md_out)])
            self.assertEqual(rc, 1)
            data = json.loads(json_out.read_text(encoding="utf-8"))
            self.assertFalse(data["passed"])
            self.assertEqual(data["reports"][0]["first_mismatch_idx"], 2)
            self.assertIn("DIFF@2", md_out.read_text(encoding="utf-8"))

    def test_throughput_regression_and_cosine_fail_closed(self) -> None:
        cfg = {
            "models": [
                {
                    "model": "hy4",
                    "core_metrics": {
                        "prefill_tps": 1000.0,
                        "decode_tps": 40.0,  # 20% slower than legacy 50.0
                        "vram_mib": 12000.0,
                        "tokens": [10, 20, 30],
                        "logits": [1.0, 0.0, 0.0],
                    },
                    "legacy_metrics": {
                        "prefill_tps": 1000.0,
                        "decode_tps": 50.0,
                        "vram_mib": 12000.0,
                        "tokens": [10, 20, 30],
                        "logits": [0.97, 0.24, 0.0],  # cos ~ 0.9707 < 0.999
                    },
                }
            ]
        }
        reports, ok = ab.evaluate_suite(cfg, min_cosine=0.999, max_regression_pct=10.0)
        self.assertFalse(ok)
        self.assertTrue(any("decode regression" in f for f in reports[0].failures))
        self.assertTrue(any("logit cosine" in f for f in reports[0].failures))

    def test_rejects_out_of_scope_model(self) -> None:
        with self.assertRaises(ValueError):
            ab.evaluate_suite({"models": [{"model": "legacy_out_of_scope"}]})

    def test_parse_text_engine_output(self) -> None:
        parsed = ab.parse_engine_output(
            "prefill: 1812.4 tok/s\ndecode: 74.2 tok/s\nvram: 15120.5 MiB\ntokens: [42, 43, 44]\n"
        )
        self.assertAlmostEqual(parsed["prefill_tps"], 1812.4)
        self.assertAlmostEqual(parsed["decode_tps"], 74.2)
        self.assertAlmostEqual(parsed["vram_mib"], 15120.5)
        self.assertEqual(parsed["tokens"], [42, 43, 44])


if __name__ == "__main__":
    unittest.main()
