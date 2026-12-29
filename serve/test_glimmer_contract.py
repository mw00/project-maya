# SPDX-License-Identifier: MIT
"""serve/test_glimmer_contract.py - maya-glimmer family registration and stdio server contract."""
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from tools import maya_quants as Q  # noqa: E402
from serve import gpu_map  # noqa: E402
from serve import models as M  # noqa: E402
from serve import server as S  # noqa: E402


class GlimmerRegistrationTests(unittest.TestCase):
    def test_family_registered_in_maya_quants(self):
        self.assertIn("glimmer", Q.FAMILIES)
        self.assertIn("glimmer", Q.MODEL)
        self.assertEqual(Q.family_of({"exe": "/build/maya-glimmer", "args": []}), "glimmer")
        self.assertEqual(Q.family_of({"exe": "/build/maya-glimmer.exe", "installer": {"family": "glimmer"}}), "glimmer")
        self.assertEqual(Q.config_stem("glimmer", ""), "maya-glimmer")

    def test_models_settings_round_trip_and_apply(self):
        cfg = {
            "exe": "/b/maya-glimmer",
            "gpu": [0],
            "args": [
                "--serve", "--model", "/models/Muse-Glimmer/Muse.gguf",
                "--draft", "/models/Muse-Glimmer/dflash.gguf",
                "--max-context", "32768", "--kv", "q4", "--parallel", "4",
                "--reserve-gb", "2", "--draft-widths",
            ],
            "installer": {"family": "glimmer"},
        }
        self.assertEqual(M.pack_of(cfg), Path("/models/Muse-Glimmer/maya-glimmer"))
        self.assertIn("glimmer", M.CONTEXT_TESTED)
        self.assertEqual(M.drafter_of(cfg), Path("/models/Muse-Glimmer/dflash.gguf"))
        runs = M.runs_from(cfg)
        self.assertIn(Path("/models/Muse-Glimmer/Muse.gguf").resolve(), runs)
        self.assertIn(Path("/models/Muse-Glimmer/dflash.gguf").resolve(), runs)

        # Full settings_of -> apply round-trip must succeed (including images=False and float reserve_gb=2.0).
        s = M.settings_of(cfg)
        self.assertEqual(s["images"], False)
        self.assertEqual(s["reserve_gb"], 2.0)
        out = M.apply(cfg, s)
        self.assertIn("--reserve-gb", out["args"])
        self.assertEqual(M.flag(out["args"], "--reserve-gb"), "2")

        # Enabling images on text-only Glimmer raises a clear error.
        with self.assertRaises(ValueError):
            M.apply(cfg, {"images": True})

        # Disabling drafting must strip dangling --draft-widths so the engine can start.
        out_off = M.apply(cfg, {"draft": "none"})
        self.assertEqual(M.flag(out_off["args"], "--drafting"), "off")
        self.assertNotIn("--draft-widths", out_off["args"])

        # Requesting dflash2 without --draft must be rejected.
        cfg_nodraft = {
            "exe": "/b/maya-glimmer",
            "gpu": [0],
            "args": ["--serve", "--model", "/models/Muse-Glimmer/Muse.gguf", "--max-context", "32768"],
            "installer": {"family": "glimmer"},
        }
        with self.assertRaises(ValueError):
            M.apply(cfg_nodraft, {"draft": "dflash2"})

    def test_vram_stat_and_multi_gpu_engine_args_contract(self):
        # gpu_map.parse must accept maya-glimmer's integer-byte VRAM line.
        vram = ("VRAM dev=0 pci=0000:01:00.0 total=34359738368 free=15032385536 "
                "weights=16106127360 kv=2147483648 drafter=1073741824")
        parsed = gpu_map.parse(vram)
        self.assertIsNotNone(parsed)
        self.assertEqual(parsed["total"], 34359738368)
        self.assertEqual(parsed["weights"], 16106127360)
        self.assertEqual(parsed["kv"], 2147483648)

        # StrataEngine._parse_stat must parse maya-glimmer's key=value STAT line.
        eng = S.StrataEngine.__new__(S.StrataEngine)
        eng._parse_stat("STAT tok_s=123.4 ms_tok=8.10 active=2")
        self.assertAlmostEqual(eng.stat["tok_s"], 123.4, places=1)
        self.assertEqual(eng.stat["active"], 2.0)

        # engine_args must NOT append --layer-split for single-GPU maya-glimmer even when cfg lists >1 GPU.
        cfg = {
            "exe": "/b/maya-glimmer",
            "gpu": [0, 1],
            "args": ["--serve", "--model", "/m/Muse.gguf", "--max-context", "32768"],
            "installer": {"family": "glimmer"},
        }
        ea = S.engine_args(cfg)
        self.assertNotIn("--layer-split", ea)


if __name__ == "__main__":
    unittest.main()
