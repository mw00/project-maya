import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import maya
import make_profile
from serve import model_pull


KEY = "ud-q6_k_xl"
MODEL = "qwen4-35b-a3b"
DIR = "Qwen4-35B-A3B-UD-Q6_K_XL"
REV = "85a51187d937d87d799be9a10fa30732ee31432c"
SHARDS = [f"{DIR}-{i:05d}-of-00002.gguf" for i in (1, 2)]


class Qwen4Setup(unittest.TestCase):
    def test_pick_qwen4_next_to_qwen38(self):
        a = SimpleNamespace(model=None, gguf_dir=None, draft=None, model_dir=None, yes=False)
        def pick(title, intro, rows, default, yes):
            labels = [r[0] for r in rows]
            i = labels.index("Qwen-3.8-Flash-Next") + 1
            self.assertEqual(labels[i], maya.Q.QWEN4)
            return i
        with patch.object(maya, "choose", pick), patch.object(maya.S, "gpus", return_value=[]):
            self.assertEqual((maya.choose_family(a, {}), a.qwen_quant), ("qwen", KEY))

    def test_cli_and_catalog(self):
        a = SimpleNamespace(model=MODEL)
        self.assertIsNone(maya.model_option(a))
        self.assertEqual((maya.choose_family(a, {}), a.qwen_quant), ("qwen", KEY))
        catalog = model_pull.catalog(Path("."), {}, {}, [86])
        row = next(row for row in catalog if row["id"] == MODEL)
        self.assertEqual(row["name"], "Qwen4-35B-A3B · unsloth UD-Q6_K_XL")
        self.assertIn(MODEL, model_pull.setup_command(MODEL, {}))

    def test_pinned_artifacts(self):
        model = maya.qwen_entry(KEY)
        self.assertEqual((model["repo"], model["revision"], list(model["files"])),
                         ("unsloth/Qwen4-35B-A3B-GGUF", REV, SHARDS))
        self.assertEqual(model["ngram"], SHARDS[1])
        self.assertIn("Apache", model["about"])
        self.assertTrue(maya.file_url(model, SHARDS[0]).endswith(f"{REV}/UD-Q6_K_XL/{SHARDS[0]}"))
        proj = maya.qwen_vision_model(KEY)
        self.assertTrue(maya.file_url(proj, "mmproj-F16.gguf").endswith(f"{REV}/mmproj-F16.gguf"))
        self.assertEqual(proj["files"]["mmproj-F16.gguf"], 899283200)

    def test_config_uses_its_own_defaults(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            pack = root / DIR / "pack"
            (pack / "mtp").mkdir(parents=True)
            (pack / "mtp/dense.txt").touch()
            a = SimpleNamespace(port=None, env=[], host=None, api_key=None)
            metadata = {"qwen4exp.block_count": 41, "qwen4exp.nextn_predict_layers": 1, "qwen4exp.expert_count": 256}
            with patch.object(maya, "ROOT", root), patch.object(maya, "write_run_script"), \
                    patch("gguf_reader.GGUFFile", return_value=SimpleNamespace(metadata=metadata)):
                p = maya.write_config_qwen(a, {"gpus": [{"index": 0}]}, {}, pack, root / SHARDS[0],
                                           32768, root, pack.parent, None, KEY, root / SHARDS[1])
            cfg = json.loads(p.read_text())
            self.assertEqual(p.stem, f"maya-{MODEL}")
            self.assertEqual((cfg["model_name"], cfg["reasoning_effort"]), (MODEL, "high"))
            self.assertEqual(cfg["args"][cfg["args"].index("--ple-gguf")+1], str(root / SHARDS[1]))
            profile = Path(cfg["args"][cfg["args"].index("--expert-profile") + 1])
            self.assertEqual(profile.parent, pack)
            self.assertEqual(make_profile.read_profile(profile, 256, 40),
                             [(layer, expert) for expert in range(256) for layer in range(40)])
            self.assertEqual(maya.Q.model_defaults(cfg)[1], "high")

    def test_setup_preserves_a_calibrated_profile(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            metadata = {"qwen4exp.block_count": 6, "qwen4exp.nextn_predict_layers": 1, "qwen4exp.expert_count": 3}
            profile = root / "expert-profile.bin"
            order = [(l, e) for l in reversed(range(5)) for e in reversed(range(3))]
            make_profile.write_profile(profile, order, 3, 5)
            with patch("gguf_reader.GGUFFile", return_value=SimpleNamespace(metadata=metadata)):
                self.assertEqual(maya.qwen4_profile(root, root / SHARDS[0]), profile)
            self.assertEqual(make_profile.read_profile(profile, 3, 5), order)

    def test_existing_hub_snapshot_uses_both_shards_and_root_projector(self):
        a = SimpleNamespace(no_vision=False)
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            shards = root / "UD-Q6_K_XL"
            shards.mkdir()
            for name in SHARDS:
                (shards / name).touch()
            (root / "mmproj-F16.gguf").touch()
            with patch.object(maya, "file_incomplete", side_effect=lambda m, p: not p.is_file()), \
                    patch.object(maya, "sha256_checked", return_value=True), \
                    patch.object(maya, "vision_encoder_ready", return_value=True), \
                    patch.object(maya, "offer_download", side_effect=AssertionError("unexpected download")):
                files = maya.qwen_model_step(a, root, KEY)
                self.assertEqual(files, [shards / name for name in SHARDS])
                vision = maya.qwen_vision_step(a, {}, {}, root, root, files[0], quant=KEY)
                self.assertEqual(vision["mmproj"], str(root / "mmproj-F16.gguf"))
                self.assertNotIn("model", vision)
