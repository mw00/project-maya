# SPDX-License-Identifier: Apache-2.0
# Spec: docs/maya-core/spec/modules.md
"""Regression tests for GitHub Issue #2525 and full 6-family Maya quant catalog parity."""

from __future__ import annotations

import re
import unittest

from maya_app import pricing, registry
from maya_app.install import _hf_catalog, bootstrap, catalog, hf_models


HEX64 = re.compile(r"^[0-9a-f]{64}$")


class TestV205Issue2525HfCatalogTiers(unittest.TestCase):
    def test_ds4_maya_m_pinned_in_hf_catalog_and_pricing(self) -> None:
        self.assertIn("Maya-M", _hf_catalog.CATALOG["ds4"])
        self.assertIn("Maya-M", pricing.SUPPORTED_QUANT_IDS["ds4"])

        assets = _hf_catalog.CATALOG["ds4"]["Maya-M"]
        weights = [a for a in assets if a.role == "weight"]
        drafters = [a for a in assets if a.role == "drafter"]
        self.assertEqual(len(weights), 6)
        self.assertEqual(len(drafters), 2)

        expected_weights = [
            ("Maya-M/DeepSeek-V4.1-Flash-1214-Maya-M-IQ3_XXS-00001-of-00006.gguf", 47707670112,
             "b7787adac89be66b6b41f4234ab53c241d0fc6f1fba74a50ff972e22ae365a66"),
            ("Maya-M/DeepSeek-V4.1-Flash-1214-Maya-M-IQ3_XXS-00002-of-00006.gguf", 47979694464,
             "3aae760d3bdd7c6189537c9f295926e2e071bccfbba22d5d14cd826e266c6fc4"),
            ("Maya-M/DeepSeek-V4.1-Flash-1214-Maya-M-IQ3_XXS-00003-of-00006.gguf", 47976969120,
             "fde31aecc348d2b5f94686c198a265d8c65652a2b9d03ce93a6926a3548cbcd2"),
            ("Maya-M/DeepSeek-V4.1-Flash-1214-Maya-M-IQ3_XXS-00004-of-00006.gguf", 28300276576,
             "90e0486655b8154022f6c8c33dfce18d3c3bcdd1824a4f405c7e4e7ceeb6961e"),
            ("Maya-M/DeepSeek-V4.1-Flash-1214-Maya-M-IQ3_XXS-00005-of-00006.gguf", 80641295472,
             "8eed2ce41ba40ac28459bbecb7973ed6b4fb3973a1900cad31e9baa29eec3e71"),
            ("Maya-M/DeepSeek-V4.1-Flash-1214-Maya-M-IQ3_XXS-00006-of-00006.gguf", 80643503412,
             "98b00639b9d132890c37f01d899e9461d1fc5467e42601022d9840c19055ef2d"),
        ]
        for asset, (path, size, sha) in zip(weights, expected_weights):
            self.assertEqual(asset.source, ("peasantsmith/DeepSeek-V4.1-Flash-1214-Maya-GGUF",
                                            "75dcbe9759e3632d0d36cc6a437942a9d284c213"))
            self.assertEqual(asset.path, path)
            self.assertEqual(asset.size, size)
            self.assertEqual(asset.sha256, sha)

        drafter_map = {a.path: (a.size, a.sha256) for a in drafters}
        self.assertEqual(
            drafter_map["dspark/dspark-xs2.bin"],
            (4251725568, "eaed5796673b77b0b59fec15c05fa29e85dbecebbe6c8251cad0cf51043e8b9b"),
        )
        self.assertEqual(
            drafter_map["dspark/dspark-xs2.json"],
            (99146, "56d47ad12d6548a8d3d50a79be96451411f18d5b77064de7b8544bb2da22988f"),
        )

        # Verify Maya-S also uses its exact v1.2.48 revision pin.
        for asset in _hf_catalog.CATALOG["ds4"]["Maya-S"]:
            if asset.role == "weight":
                self.assertEqual(
                    asset.source[1],
                    "318f8d53de5c915e23bdbf1c9cb1d5e7336a256e",
                )

    def test_hy4_maya_l_pinned_in_hf_catalog_and_pricing(self) -> None:
        self.assertIn("Maya-L", _hf_catalog.CATALOG["hy4"])
        self.assertIn("Maya-L", pricing.SUPPORTED_QUANT_IDS["hy4"])

        assets = _hf_catalog.CATALOG["hy4"]["Maya-L"]
        self.assertEqual(len(assets), 1)
        a = assets[0]
        self.assertEqual(a.source, ("peasantsmith/Hy4.1-Flash-Maya-GGUF",
                                    "d6f9a0ef1fe3d755888ebb8c3c2ece3e3e753e9d"))
        self.assertEqual(a.path, "Maya-L/Hy4.1-Flash-Maya-L-IQ4_XS-00001-of-00002.gguf")
        self.assertEqual(a.size, 89512229920)
        self.assertEqual(a.sha256, "d5ba87e833d55151d1281e9ad7952263551362dfbeb1c456395b0d91f087cccb")
        self.assertEqual(a.role, "weight")

    def test_plan_download_and_bootstrap_picker_expose_new_tiers(self) -> None:
        ds4_plan = hf_models.plan_download("ds4", "Maya-M", vision=True, drafter=True)
        self.assertEqual(ds4_plan.model, "ds4")
        self.assertEqual(ds4_plan.quant, "Maya-M")
        self.assertEqual(len([f for f in ds4_plan.files if f.role == "weight"]), 6)
        self.assertEqual(len([f for f in ds4_plan.files if f.role == "drafter"]), 2)
        self.assertEqual(len([f for f in ds4_plan.files if f.role == "vision"]), 2)

        hy4_plan = hf_models.plan_download("hy4", "Maya-L", vision=True, drafter=True)
        self.assertEqual(hy4_plan.model, "hy4")
        self.assertEqual(hy4_plan.quant, "Maya-L")
        self.assertTrue(any(f.filename == "Hy4.1-Flash-Maya-L-IQ4_XS-00001-of-00002.gguf" for f in hy4_plan.files))
        self.assertTrue(any(f.filename == "Hy4.1-Flash-engram-00002-of-00002.gguf" for f in hy4_plan.files))

        ds4_entry = catalog.resolve_catalog_model("ds4")
        hy4_entry = catalog.resolve_catalog_model("hy4")
        self.assertIn("Maya-M", [q.quant_id for q in ds4_entry.quants])
        self.assertIn("Maya-L", [q.quant_id for q in hy4_entry.quants])

        ds4_est = bootstrap.estimate_model_requirements(ds4_entry, quant_id="Maya-M", vram_gb=24.0, ram_gb=256.0)
        self.assertEqual(ds4_est["quant_id"], "Maya-M")
        self.assertGreater(ds4_est["weights_gb"], 100.0)

        hy4_est = bootstrap.estimate_model_requirements(hy4_entry, quant_id="Maya-L", vram_gb=24.0, ram_gb=192.0)
        self.assertEqual(hy4_est["quant_id"], "Maya-L")
        self.assertGreater(hy4_est["weights_gb"], 100.0)

        ds4_defs = registry.resolve_model_defaults("ds4", quant_id="Maya-M", backend="hip")
        hy4_defs = registry.resolve_model_defaults("hy4", quant_id="Maya-L", backend="hip")
        self.assertIn("ctx_default", ds4_defs)
        self.assertIn("ctx_default", hy4_defs)

    def test_all_six_families_catalog_and_hf_pins_aligned(self) -> None:
        self.assertEqual(
            set(pricing.SUPPORTED_QUANT_IDS.keys()),
            {"qwen4moe", "ik2", "nemochonk", "glm53", "ds4", "hy4"},
        )
        for model_id, quant_ids in pricing.SUPPORTED_QUANT_IDS.items():
            entry = catalog.resolve_catalog_model(model_id)
            self.assertEqual(tuple(q.quant_id for q in entry.quants), quant_ids)
            self.assertIn(model_id, _hf_catalog.CATALOG)
            for qid in quant_ids:
                self.assertIn(qid, _hf_catalog.CATALOG[model_id])
                plan = hf_models.plan_download(model_id, qid, vision=True, drafter=True)
                self.assertGreater(plan.size, 0)
                for asset in plan.files:
                    self.assertGreater(asset.size, 0)
                    self.assertRegex(asset.sha256, HEX64)
                    self.assertTrue(len(asset.source[1]) == 40)


if __name__ == "__main__":
    unittest.main()
