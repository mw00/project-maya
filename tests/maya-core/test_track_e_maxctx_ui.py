# SPDX-License-Identifier: Apache-2.0
# Spec: docs/maya-core/spec/web-ui.md
"""Contract checks for Track E full max-context manifests, catalog, and UI endpoints."""
from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from maya_app import pricing
from maya_app.install import catalog
from maya_app.serve import web_api

ACTIVE_MODELS = ("qwen4moe", "ik2", "nemochonk", "glm53", "ds4", "hy4")


class TestTrackEMaxContextContracts(unittest.TestCase):
    def test_all_six_manifests_and_mirrors_expose_verified_1m_context(self) -> None:
        for mid in ACTIVE_MODELS:
            src_path = REPO_ROOT / "models" / mid / "manifest.json"
            res_path = REPO_ROOT / "maya_app" / "resources" / "models" / mid / "manifest.json"
            self.assertTrue(src_path.is_file(), f"missing {src_path}")
            self.assertTrue(res_path.is_file(), f"missing {res_path}")
            self.assertEqual(
                src_path.read_bytes(),
                res_path.read_bytes(),
                f"manifest mirror mismatch for {mid}",
            )
            data = json.loads(src_path.read_text(encoding="utf-8"))
            self.assertEqual(
                data.get("defaults", {}).get("ctx_max"),
                1048576,
                f"{mid} manifest defaults.ctx_max must be 1048576",
            )

    def test_pricing_catalog_and_web_api_expose_1m_max_context(self) -> None:
        for spec in pricing.CANONICAL_MODEL_SPECS:
            self.assertEqual(spec["max_context"], 1048576, f"pricing spec {spec['model_id']}")
        for entry in catalog.CATALOG:
            self.assertEqual(entry.max_context, 1048576, f"catalog entry {entry.model_id}")
        web_cat = web_api.build_in_scope_catalog()
        by_id = {m["id"]: m for m in web_cat["models"]}
        for mid in ACTIVE_MODELS:
            self.assertEqual(by_id[mid]["max_context"], 1048576, f"web_api {mid}")

    def test_pricing_alias_lookup_preserved(self) -> None:
        for alias, target in (
            ("glm", "glm53"),
            ("deepseek41", "ds4"),
            ("hy4.1-flash", "hy4"),
            ("nemochonk-nano", "nemochonk"),
        ):
            self.assertEqual(pricing.resolve_price_key_strict(alias), target)


if __name__ == "__main__":
    unittest.main()
