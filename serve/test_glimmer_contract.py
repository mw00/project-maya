# SPDX-License-Identifier: MIT
"""serve/test_glimmer_contract.py - maya-glimmer family registration and stdio server contract."""
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from tools import maya_quants as Q  # noqa: E402
from serve import models as M  # noqa: E402


class GlimmerRegistrationTests(unittest.TestCase):
    def test_family_registered_in_maya_quants(self):
        self.assertIn("glimmer", Q.FAMILIES)
        self.assertIn("glimmer", Q.MODEL)
        self.assertEqual(Q.family_of({"exe": "/build/maya-glimmer", "args": []}), "glimmer")
        self.assertEqual(Q.family_of({"exe": "/build/maya-glimmer.exe", "installer": {"family": "glimmer"}}), "glimmer")
        self.assertEqual(Q.config_stem("glimmer", ""), "maya-glimmer")

    def test_models_settings_and_pack_of(self):
        cfg = {
            "exe": "/b/maya-glimmer",
            "args": ["--model", "/models/Muse-Glimmer/Muse.gguf", "--max-context", "32768"],
            "installer": {"family": "glimmer"},
        }
        self.assertEqual(M.pack_of(cfg), Path("/models/Muse-Glimmer/maya-glimmer"))
        self.assertIn("glimmer", M.CONTEXT_TESTED)


if __name__ == "__main__":
    unittest.main()
