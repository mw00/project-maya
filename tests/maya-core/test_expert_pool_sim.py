#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Spec: docs/maya-core/spec/test-runner.md
"""Unit tests for tools/expert_pool_sim.py (Task #25)."""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))

import expert_pool_sim as sim  # noqa: E402


class TestExpertPoolSim(unittest.TestCase):
    def test_sweep_all_four_moe_models_and_budgets(self) -> None:
        results = sim.run_sweep(
            models=("nemochonk", "hy4", "glm53", "ds4"),
            budgets_gb=(8, 12, 16, 24, 32),
            n_tokens=40,
            seed=7,
        )
        # 4 models * 5 budgets * 2 (cold/warm) * 4 policies = 160 rows
        self.assertEqual(len(results), 160)
        for r in results:
            self.assertGreaterEqual(r.hit_rate_pct, 0.0)
            self.assertLessEqual(r.hit_rate_pct, 100.0)
            self.assertEqual(r.hits + r.misses, r.total_lookups)
            self.assertGreaterEqual(r.h2d_total_gb, 0.0)

        # Higher VRAM budget must improve (or equal) hit rate for same model/policy.
        by_key = {(r.model, r.vram_gb, r.policy, r.warm_profile): r for r in results}
        for m in ("nemochonk", "hy4", "glm53", "ds4"):
            r8 = by_key[(m, 8, "lru", False)]
            r32 = by_key[(m, 32, "lru", False)]
            self.assertGreaterEqual(r32.hit_rate_pct, r8.hit_rate_pct)

    def test_warm_profile_reduces_cold_misses(self) -> None:
        spec = sim.MODEL_SPECS["nemochonk"]
        trace, priors = sim.generate_synthetic_trace(spec, n_tokens=30, seed=11, topic_shift_every=100)
        cold = sim.simulate_policy(spec, trace, 16.0, "freq_decay", warm_profile=False)
        warm = sim.simulate_policy(spec, trace, 16.0, "freq_decay", warm_profile=True, profile_priors=priors)
        self.assertGreater(warm.hit_rate_pct, cold.hit_rate_pct)
        self.assertLess(warm.h2d_total_gb, cold.h2d_total_gb)

    def test_jsonl_trace_and_cli_outputs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tpath = Path(tmp) / "trace.jsonl"
            tpath.write_text(
                "\n".join(
                    json.dumps({"experts": [[0, 1], [0, 2], [1, 3], [1, 4]]})
                    for _ in range(10)
                ) + "\n",
                encoding="utf-8",
            )
            jout = Path(tmp) / "out.json"
            mout = Path(tmp) / "out.md"
            rc = sim.main([
                "--models", "hy4",
                "--budgets", "8,16",
                "--trace", str(tpath),
                "--json-out", str(jout),
                "--md-out", str(mout),
            ])
            self.assertEqual(rc, 0)
            rows = json.loads(jout.read_text(encoding="utf-8"))
            self.assertEqual(len(rows), 8)
            self.assertIn("| `hy4` |", mout.read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
