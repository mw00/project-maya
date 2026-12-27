"""tools/test_start_drafting.py - --drafting given on a start without --setup applies to the existing config
(matching --vram-reserve-mib, --mmap-experts, --fast-prefill, --mixed-gpus) or warns plainly when unsupported.

    python -m unittest tools.test_start_drafting
"""
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import maya  # noqa: E402


class StartDraftingTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)
        self.path = self.tmp / "maya-qwen4-35b-a3b-fitq.json"

    def tearDown(self):
        self._tmp.cleanup()

    def write_cfg(self, cfg: dict) -> Path:
        self.path.write_text(json.dumps(cfg, indent=1), encoding="utf-8")
        return self.path

    def run_start(self, *extra: str):
        seen = {}

        def fake_start(pick, a):
            seen["pick"] = pick
            seen["cfg"] = maya.read_json(pick)
            seen["drafting"] = a.drafting
            return 0

        with patch.dict(os.environ, MAYA_SH="1"), \
                patch.object(sys, "argv", ["maya.py", "--config", str(self.path), *extra]), \
                patch.object(maya, "stop_signals"), \
                patch.object(maya, "say"), \
                patch.object(maya, "ok") as ok_mock, \
                patch.object(maya, "warn") as warn_mock, \
                patch.object(maya, "start", side_effect=fake_start) as start_mock:
            rc = maya.main()
        return rc, seen, ok_mock, warn_mock, start_mock

    def test_nemochonk_start_with_parallel_drafting(self):
        self.path = self.tmp / "maya-nemochonk.json"
        self.write_cfg({"exe": "maya-nemochonk", "backend": "cuda", "gpu": [0],
                        "args": ["--serve", "--model", "model.gguf", "--parallel", "4", "--drafting", "off"],
                        "installer": {"family": "nemochonk", "drafting": "off"}})
        for mode in ("auto", "mtp", "lookup", "mtp+lookup", "off"):
            with self.subTest(mode=mode):
                rc, seen, _, warn, start = self.run_start("--parallel", "4", "--drafting", mode)
                self.assertEqual(rc, 0)
                start.assert_called_once()
                warn.assert_not_called()
                cfg = seen["cfg"]
                self.assertEqual(maya.flag_value(cfg["args"], "--drafting"), mode)
                self.assertEqual(cfg["installer"]["drafting"], mode)
                self.assertEqual(maya.parallel_of(cfg), 4)

    def test_qwen4moe_start_applies_drafting_off_on_measure(self):
        base = {
            "exe": "maya-qwen4moe",
            "backend": "cuda",
            "gpu": [0],
            "args": ["--serve", "--model", "model.fitq", "--drafting", "auto"],
            "installer": {"family": "qwen4moe", "drafting": "auto"},
        }
        for flag, expected in (("off", "off"), ("on", "mtp"), ("measure", "auto")):
            with self.subTest(flag=flag):
                self.write_cfg(base)
                rc, seen, ok_mock, warn_mock, start_mock = self.run_start("--drafting", flag)
                self.assertEqual(rc, 0)
                start_mock.assert_called_once()
                warn_mock.assert_not_called()
                ok_mock.assert_called()
                args = seen["cfg"]["args"]
                self.assertEqual(args.count("--drafting"), 1)
                self.assertEqual(args[args.index("--drafting") + 1], expected)
                self.assertEqual(seen["cfg"]["installer"]["drafting"], expected)

    def test_qwen4moe_intel_warns_on_drafting_on_and_keeps_config(self):
        base = {
            "exe": "maya-qwen4moe",
            "backend": "intel",
            "gpu": [0],
            "args": ["--serve", "--model", "model.fitq", "--drafting", "off"],
            "installer": {"family": "qwen4moe", "drafting": "off"},
        }
        self.write_cfg(base)
        rc, seen, _, warn_mock, start_mock = self.run_start("--drafting", "on")
        self.assertEqual(rc, 0)
        start_mock.assert_called_once()
        warn_mock.assert_called_once()
        self.assertIn("Intel", warn_mock.call_args[0][0])
        self.assertEqual(seen["cfg"]["args"][seen["cfg"]["args"].index("--drafting") + 1], "off")

    def test_other_families_apply_or_warn(self):
        # DeepSeek: --dspark none / on
        ds4 = {
            "exe": "maya-ds4",
            "backend": "cuda",
            "args": ["--pack", str(self.tmp / "no-pack"), "--dspark", "on"],
            "installer": {"family": "deepseek"},
        }
        put, why = maya.set_drafting(ds4, "off")
        self.assertIsNone(why)
        self.assertIn("--dspark none", put)
        self.assertEqual(ds4["args"][ds4["args"].index("--dspark") + 1], "none")
        self.assertEqual(ds4["installer"]["speed_calibration"]["kept"], "none")

        # DeepSeek pack without drafter warns on --drafting on
        pack = self.tmp / "pack-no-drafter"
        pack.mkdir()
        (pack / "tensors.txt").write_text("t blk.0.attn_q.weight\n", encoding="utf-8")
        ds4_no = {
            "exe": "maya-ds4",
            "backend": "cuda",
            "args": ["--pack", str(pack), "--dspark", "none"],
            "installer": {"family": "deepseek"},
        }
        put, why = maya.set_drafting(ds4_no, "on")
        self.assertIsNone(put)
        self.assertIn("no DSpark drafter", why)
        self.assertEqual(ds4_no["args"][ds4_no["args"].index("--dspark") + 1], "none")

        # Ling and Inkling 2
        ling = {"exe": "maya-ling", "backend": "cuda", "args": ["--drafting", "auto"], "installer": {"family": "ling"}}
        put, why = maya.set_drafting(ling, "off")
        self.assertIsNone(why)
        self.assertEqual(ling["args"][ling["args"].index("--drafting") + 1], "off")

        ik2 = {"exe": "maya-ik2", "backend": "cuda", "args": ["--drafting", "auto"], "installer": {"family": "ik2"}}
        put, why = maya.set_drafting(ik2, "on")
        self.assertIsNone(why)
        self.assertEqual(ik2["args"][ik2["args"].index("--drafting") + 1], "on")

        # Hy4
        hy4 = {"exe": "maya-hy4", "backend": "cuda", "args": ["--pack", "p", "--drafting", "auto"],
               "installer": {"family": "hy4", "hy4_quant": "maya-xs"}}
        put, why = maya.set_drafting(hy4, "off")
        self.assertIsNone(why)
        self.assertNotIn("--drafting", hy4["args"])
        self.assertNotIn("--mtp", hy4["args"])
        self.assertNotIn("--dfly2", hy4["args"])
        put, why = maya.set_drafting(hy4, "on")
        self.assertIsNone(why)
        self.assertEqual(hy4["args"][hy4["args"].index("--drafting") + 1], "on")

        # Metal warns plainly
        metal = {"exe": "maya", "backend": "metal", "args": ["--gguf", "m.gguf"], "installer": {"family": "glm"}}
        put, why = maya.set_drafting(metal, "off")
        self.assertIsNone(put)
        self.assertIn("Metal", why)

        # GLM without DFlash2 or one_gpu_drafting warns plainly
        glm = {"exe": "maya", "backend": "cuda", "args": ["--glm-pack", "p"], "installer": {"family": "glm"}}
        put, why = maya.set_drafting(glm, "off")
        self.assertIsNone(put)
        self.assertIn("--setup --drafting off", why)

        # GLM with DFlash2 removes --dflash on --drafting off
        glm_df = {"exe": "maya", "backend": "cuda", "args": ["--glm-pack", "p", "--dflash", "df.gguf"],
                  "installer": {"family": "glm", "draft": "dflash2"}}
        put, why = maya.set_drafting(glm_df, "off")
        self.assertIsNone(why)
        self.assertNotIn("--dflash", glm_df["args"])
        self.assertEqual(glm_df["installer"]["draft"], "mtp")


if __name__ == "__main__":
    unittest.main()
