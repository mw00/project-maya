"""tools/test_local_model.py - universal local model detection, auto-discovery, Windows native picker, drag-and-drop
positional path, unified --local flag, and interactive TUI local-model flows.

No GPU, no network, no model downloads.

    python -m unittest tools.test_local_model -v
"""
from __future__ import annotations

import json
import os
import struct
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]
import local_model as LM  # noqa: E402
import maya  # noqa: E402


def write_min_gguf(path: Path, arch: str, *, kind: str | None = None, name: str | None = None,
                   n_tensors: int = 1, block_count: int | None = None, expert_count: int | None = None) -> Path:
    """Write a minimal readable GGUF header (just enough for fast header inspection)."""
    def gstr(s: str) -> bytes:
        b = s.encode("utf-8")
        return struct.pack("<Q", len(b)) + b

    kvs: list[bytes] = []
    kvs.append(gstr("general.architecture") + struct.pack("<I", 8) + gstr(arch))
    if kind is not None:
        kvs.append(gstr("general.type") + struct.pack("<I", 8) + gstr(kind))
    if name is not None:
        kvs.append(gstr("general.name") + struct.pack("<I", 8) + gstr(name))
    if block_count is not None:
        kvs.append(gstr(f"{arch}.block_count") + struct.pack("<II", 4, block_count))
    if expert_count is not None:
        kvs.append(gstr(f"{arch}.expert_count") + struct.pack("<II", 4, expert_count))
    path.parent.mkdir(parents=True, exist_ok=True)
    header = struct.pack("<IIQQ", LM.GGUF_MAGIC, 3, n_tensors, len(kvs)) + b"".join(kvs)
    path.write_bytes(header + b"\x00" * 64)
    return path


def write_exl3(folder: Path, model_type: str, shards: int = 2, missing_last: bool = False,
               bits: float = 3.05) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "config.json").write_text(json.dumps({
        "model_type": model_type,
        "quantization_config": {"quant_method": "exl3", "bits": bits},
    }), encoding="utf-8")
    names = [f"model-{i:05d}-of-{shards:05d}.safetensors" for i in range(1, shards + 1)]
    (folder / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {f"t{i}": n for i, n in enumerate(names)}}), encoding="utf-8")
    for i, n in enumerate(names):
        if missing_last and i == shards - 1:
            continue
        head = json.dumps({"t": {"dtype": "U8", "shape": [8], "data_offsets": [0, 8]}}).encode()
        (folder / n).write_bytes(struct.pack("<Q", len(head)) + head + b"\x00" * 8)
    return folder


class CleanPathTests(unittest.TestCase):
    def test_strips_quotes_and_powershell_prefix(self):
        self.assertEqual(LM.clean_path('  "D:\\My Models\\GLM"  '), Path("D:\\My Models\\GLM"))
        self.assertEqual(LM.clean_path("'D:\\My Models\\GLM'"), Path("D:\\My Models\\GLM"))
        self.assertEqual(LM.clean_path("& 'D:\\My Models\\GLM'"), Path("D:\\My Models\\GLM"))


class DetectionTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)

    def test_detects_all_gguf_families(self):
        cases = [
            ("glm-flash", "GLM-5.3-Flash-UD-IQ3_XXS.gguf", "glm5-next", {}, "glm", "flash"),
            ("glm-flash-alt", "GLM-5.3-Flash-Custom.gguf", "glm5next", {}, "glm", "flash"),
            ("glm53", "GLM-5.3-UD-IQ2_M.gguf", "glm-dsa", {}, "glm", "glm53"),
            ("ds4", "DeepSeek-V4.1-Flash-1017-Maya-XS-00001-of-00001.gguf", "deepseek41", {}, "deepseek", None),
            ("mm3", "MiniMax-M3.1-Flash-Maya-XS-IQ1_S-00001-of-00001.gguf", "minimax-m3", {}, "minimax", None),
            ("qwen", "CYBER-FROST-3.8-PS.gguf", "qwen4exp", {}, "qwen", None),
            ("hy4", "Hy4-Flash-Maya-XS.gguf", "hy_v4_flash", {}, "hy4", None),
            ("ik2-mini", "Inkling-2-Mini-Maya-L-NVFP4.gguf", "inkling2",
             {"block_count": 24, "expert_count": 128}, "ik2", "mini"),
            ("ik2-small", "Inkling-2-Small-IQ2_XXS-mix.gguf", "inkling2",
             {"block_count": 48, "expert_count": 384}, "ik2", "small"),
            ("ling", "Ling-3.2-air-Maya-S-IQ2_XXS.gguf", "bailingmoe3", {}, "ling", None),
        ]
        for folder, fname, arch, extra, want_fam, want_sub in cases:
            with self.subTest(folder=folder):
                p = write_min_gguf(self.root / folder / fname, arch, **extra)
                res = LM.inspect_path(p.parent, root=ROOT)
                self.assertTrue(res["ok"], res)
                self.assertEqual(len(res["models"]), 1)
                m = res["models"][0]
                self.assertEqual((m["family"], m["sub"], m["format"]), (want_fam, want_sub, "gguf"))
                self.assertTrue(m["complete"])

    def test_manifest_quant_matching(self):
        p = write_min_gguf(self.root / "ling" / "Ling-3.2-air-Maya-M-IQ2_S.gguf", "bailingmoe3")
        res = LM.inspect_path(p.parent, root=ROOT)
        self.assertEqual(res["models"][0]["quant"], "maya-m")

        p2 = write_min_gguf(self.root / "ik2" / "Inkling-2-Mini-UD-Q4_K_XL.gguf", "inkling2",
                            block_count=24, expert_count=128)
        res2 = LM.inspect_path(p2.parent, root=ROOT)
        self.assertEqual(res2["models"][0]["quant"], "ud-q4_k_xl")

        p3 = write_min_gguf(self.root / "ds4" / "DeepSeek-V4.1-Flash-1017-UD-Q8_K_XL-00001-of-00001.gguf",
                            "deepseek41")
        res3 = LM.inspect_path(p3.parent, root=ROOT)
        self.assertEqual(res3["models"][0]["quant"], "gguf-q8")

    def test_split_shards_and_missing_shard_detection(self):
        d = self.root / "split"
        s1 = write_min_gguf(d / "GLM-5.3-Flash-Custom-00001-of-00003.gguf", "glm5-next")
        s2 = write_min_gguf(d / "GLM-5.3-Flash-Custom-00002-of-00003.gguf", "glm5-next")
        # Pointing directly at shard 2 resolves shard 1 and detects shard 3 missing
        res = LM.inspect_path(s2, root=ROOT)
        self.assertTrue(res["ok"])
        m = res["models"][0]
        self.assertEqual(m["first_file"], s1.resolve())
        self.assertEqual((m["shards_have"], m["shards_total"]), (2, 3))
        self.assertEqual(m["missing_shards"], ["GLM-5.3-Flash-Custom-00003-of-00003.gguf"])
        self.assertFalse(m["complete"])
        # Adding shard 3 completes the set
        write_min_gguf(d / "GLM-5.3-Flash-Custom-00003-of-00003.gguf", "glm5-next")
        res2 = LM.inspect_path(d, root=ROOT)
        self.assertTrue(res2["models"][0]["complete"])
        self.assertEqual(res2["models"][0]["shards_have"], 3)

    def test_skips_aux_ggufs_and_detects_mmproj(self):
        d = self.root / "with-aux"
        write_min_gguf(d / "Ling-3.2-air-Custom.gguf", "bailingmoe3")
        write_min_gguf(d / "mmproj-BF16.gguf", "clip", kind="mmproj")
        write_min_gguf(d / "dspark-drafter.gguf", "dflash", kind="drafter")
        write_min_gguf(d / "Ling-refusal-direction.gguf", "controlvector")
        res = LM.inspect_path(d, root=ROOT)
        self.assertTrue(res["ok"])
        self.assertEqual(len(res["models"]), 1)
        self.assertEqual(res["models"][0]["family"], "ling")
        self.assertTrue(res["models"][0]["has_mmproj"])

    def test_exl3_detection_and_missing_shard(self):
        g = write_exl3(self.root / "glm-exl3", "glm5_next", shards=2, bits=3.05)
        res = LM.inspect_path(g, root=ROOT)
        self.assertTrue(res["ok"])
        self.assertEqual((res["models"][0]["family"], res["models"][0]["format"], res["models"][0]["bits"]),
                         ("glm", "exl3", 3.05))
        mm = write_exl3(self.root / "mm3-exl3", "minimax_m3_vl", shards=2, missing_last=True, bits=3.5)
        res2 = LM.inspect_path(mm / "config.json", root=ROOT)
        self.assertTrue(res2["ok"])
        self.assertEqual(res2["models"][0]["family"], "minimax")
        self.assertEqual(res2["models"][0]["missing_shards"], ["model-00002-of-00002.safetensors"])
        ds = write_exl3(self.root / "ds4-exl3", "deepseek_v41", shards=2, bits=2.25)
        res3 = LM.inspect_path(ds, root=ROOT)
        self.assertEqual((res3["models"][0]["family"], res3["models"][0]["quant"]), ("deepseek", "exl3-2.25"))

    def test_unsupported_architecture_reports_clear_error(self):
        p = write_min_gguf(self.root / "llama" / "llama-3.gguf", "llama")
        res = LM.inspect_path(p, root=ROOT)
        self.assertFalse(res["ok"])
        self.assertIn("llama", res["error"])

    def test_multi_model_directory_and_auto_discovery(self):
        models_dir = self.root / "Maya-data" / "models"
        g1 = write_min_gguf(models_dir / "GLM-Custom" / "GLM-5.3-Flash-Custom.gguf", "glm5-next")
        l1 = write_min_gguf(models_dir / "Ling-Custom" / "Ling-3.2-air-Custom.gguf", "bailingmoe3")
        # Create an existing config pointing at GLM-Custom so Ling-Custom is unconfigured
        cfg = self.root / "maya-GLM-Custom.json"
        cfg.write_text(json.dumps({"installer": {"gguf_dir": str(g1.parent)}, "args": []}), encoding="utf-8")
        found = LM.discover_local_models([models_dir], config_paths=[cfg], root=ROOT)
        self.assertEqual(len(found), 2)
        # Unconfigured model sorted first
        self.assertEqual(found[0]["family"], "ling")
        self.assertIsNone(found[0]["config"])
        self.assertEqual(found[1]["family"], "glm")
        self.assertEqual(found[1]["config"], cfg)
        self.assertEqual(l1.parent.resolve(), found[0]["dir"])


class NativePickerTests(unittest.TestCase):
    def test_tkinter_picker_and_windows_powershell_fallback(self):
        ok_proc = SimpleNamespace(returncode=0, stdout="D:\\Models\\MyGLM\n")
        with patch.object(LM, "native_picker_available", return_value=True), \
                patch.object(LM.subprocess, "run", return_value=ok_proc) as run:
            got = LM.pick_native_path("folder", title="Pick")
        self.assertEqual(got, "D:\\Models\\MyGLM")
        self.assertEqual(run.call_count, 1)

        # If tkinter subprocess fails on Windows, falls back cleanly to PowerShell STA picker
        fail_proc = SimpleNamespace(returncode=1, stdout="")
        ps_ok = SimpleNamespace(returncode=0, stdout="D:\\Models\\Model.gguf")
        with patch.object(LM, "WIN", True), patch.object(LM, "native_picker_available", return_value=True), \
                patch.object(LM.subprocess, "run", side_effect=[fail_proc, ps_ok]) as run:
            got = LM.pick_native_path("file", title="Pick GGUF")
        self.assertEqual(got, "D:\\Models\\Model.gguf")
        self.assertEqual(run.call_count, 2)
        self.assertEqual(run.call_args_list[1].args[0][0], "powershell")
        self.assertEqual(run.call_args_list[1].kwargs["env"]["MAYA_PICK_TITLE"], "Pick GGUF")


class MayaIntegrationTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        for name in ("say", "ok", "step", "warn"):
            p = patch.object(maya, name, lambda *a, **k: None)
            p.start()
            self.addCleanup(p.stop)

    def _ns(self, **kw):
        base = dict(model=None, gguf_dir=None, model_dir=None, models_dir=None, draft=None, backend="cuda",
                    yes=False, local=None, local_path=None, ds4_quant=None, mm3_quant=None, hy4_quant=None,
                    qwen_quant=None, ik2_quant=None, ling_quant=None)
        base.update(kw)
        return SimpleNamespace(**base)

    def test_positional_or_local_flag_routes_any_family(self):
        ling_file = write_min_gguf(self.root / "ling" / "Ling-3.2-air-Custom.gguf", "bailingmoe3")
        a = self._ns(local_path=str(ling_file.parent), yes=True)
        self.assertEqual(maya.choose_family(a, {}), "ling")
        self.assertEqual(a.model, maya.LING)
        self.assertEqual(Path(a.model_dir), ling_file.parent.resolve())

        glm_file = write_min_gguf(self.root / "glm" / "GLM-5.3-UD-IQ2_M.gguf", "glm-dsa")
        a2 = self._ns(local=str(glm_file), yes=True)
        self.assertEqual(maya.choose_family(a2, {}), "glm")
        self.assertEqual(a2.glm_part, "glm53")
        self.assertEqual(Path(a2.gguf_dir), glm_file.resolve())

    def test_model_dir_and_gguf_dir_auto_detect_family(self):
        ling_file = write_min_gguf(self.root / "ling2" / "Ling-3.2-air-Custom.gguf", "bailingmoe3")
        # Passing a Ling GGUF to --model-dir without --model now detects Ling instead of assuming DeepSeek
        a = self._ns(model_dir=str(ling_file.parent), yes=True)
        self.assertEqual(maya.choose_family(a, {}), "ling")
        self.assertEqual(a.model, maya.LING)

        # Passing a Ling GGUF to --gguf-dir also detects Ling instead of failing later as non-GLM
        a2 = self._ns(gguf_dir=str(ling_file), yes=True)
        self.assertEqual(maya.choose_family(a2, {}), "ling")
        self.assertEqual(a2.model, maya.LING)

    def test_interactive_choose_family_discovers_and_picks_local_model(self):
        models_dir = self.root / "models"
        g = write_min_gguf(models_dir / "MyGLM" / "GLM-5.3-Flash-Custom.gguf", "glm5-next")
        a = self._ns(models_dir=str(models_dir), yes=False)
        seen_menus = []

        def fake_choose(title, intro, options, default, yes, *rest):
            seen_menus.append((title, [(o[0], o[1]) for o in options]))
            if title == "Model?":
                # Pick the "Use a local model" row at the bottom
                return len(options) - 1
            # In "Use a local model", pick the first row (the auto-discovered model)
            return 0

        with patch.object(maya, "choose", side_effect=fake_choose), \
                patch.object(maya, "configs", return_value=[]), \
                patch.object(maya.S, "gpus", return_value=[]):
            fam = maya.choose_family(a, {})
        self.assertEqual(fam, "glm")
        self.assertEqual(Path(a.gguf_dir), g.resolve())
        self.assertEqual(seen_menus[0][0], "Model?")
        self.assertIn("Use a local model", seen_menus[0][1][-1][0])
        self.assertEqual(seen_menus[0][1][-1][1], "1 found on this PC")
        self.assertEqual(seen_menus[1][0], "Use a local model")
        self.assertIn("GLM-5.3-Flash", seen_menus[1][1][0][0])

    def test_interactive_browse_folder_via_native_picker(self):
        g = write_min_gguf(self.root / "picked" / "GLM-5.3-Flash-Picked.gguf", "glm5-next")
        a = self._ns(models_dir=str(self.root / "empty"), yes=False)

        def fake_choose(title, intro, options, default, yes, *rest):
            labels = [o[0] for o in options]
            if title == "Model?":
                return labels.index("Use a local model (files you already have)")
            return labels.index("Browse for a model folder...")

        with patch.object(maya, "choose", side_effect=fake_choose), \
                patch.object(maya, "configs", return_value=[]), \
                patch.object(maya.S, "gpus", return_value=[]), \
                patch.object(LM, "native_picker_available", return_value=True), \
                patch.object(LM, "pick_native_path", return_value=str(g.parent)) as picker:
            fam = maya.choose_family(a, {})
        self.assertEqual(fam, "glm")
        self.assertEqual(Path(a.gguf_dir), g.resolve())
        picker.assert_called_once()

    def test_choose_model_glm53_local_row_opens_picker_instead_of_failing(self):
        g53 = write_min_gguf(self.root / "g53" / "GLM-5.3-Mine.gguf", "glm-dsa")
        a = self._ns(glm_part="glm53", yes=False)

        def fake_choose(title, intro, options, default, yes, *rest):
            labels = [o[0] for o in options]
            if title.startswith("Which "):
                return next(i for i, lbl in enumerate(labels) if "already have" in lbl)
            return labels.index("Enter or paste a path...")

        with patch.object(maya, "choose", side_effect=fake_choose), \
                patch.object(maya, "ask_path", return_value=str(g53.parent)), \
                patch.object(maya, "configs", return_value=[]), \
                patch.object(maya.S, "gpus", return_value=[]), \
                patch.object(maya.S, "amd_gpus", return_value=[]), \
                patch.object(maya, "mem_gb", return_value=(256.0, 240.0)):
            got = maya.choose_model(a, self.root / "models", {})
        self.assertEqual(got, ("local", g53.resolve()))

    def test_main_drag_and_drop_launches_existing_config_or_starts_setup(self):
        g = write_min_gguf(self.root / "MyGLM" / "GLM-5.3-Flash-Custom.gguf", "glm5-next")
        cfg = self.root / "maya-MyGLM.json"
        cfg.write_text(json.dumps({"backend": "cuda", "installer": {"gguf_dir": str(g.parent)}, "args": []}),
                       encoding="utf-8")

        # Dragging an already-configured model folder launches its config directly without re-running setup
        with patch.object(sys, "argv", ["maya.py", str(g.parent)]), \
                patch.object(maya, "WIN", True), \
                patch.object(maya, "configs", return_value=[cfg]), \
                patch.object(maya, "start", return_value=0) as start_fn, \
                patch.object(maya, "set_up", side_effect=AssertionError("should not re-run setup")):
            self.assertEqual(maya.main(), 0)
        start_fn.assert_called_once()
        self.assertEqual(start_fn.call_args.args[0], cfg)

        # Dragging with --setup (or a brand-new folder) enters setup
        g_new = write_min_gguf(self.root / "NewLing" / "Ling-3.2-air-New.gguf", "bailingmoe3")
        with patch.object(sys, "argv", ["maya.py", str(g_new.parent), "--plain", "--no-start"]), \
                patch.object(maya, "WIN", True), \
                patch.object(maya, "configs", return_value=[cfg]), \
                patch.object(maya, "set_up", return_value=None) as setup_fn:
            self.assertEqual(maya.main(), 0)
        setup_fn.assert_called_once()
        self.assertEqual(setup_fn.call_args.args[0].local_path, str(g_new.parent))


if __name__ == "__main__":
    unittest.main()
