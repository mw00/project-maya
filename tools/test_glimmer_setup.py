# SPDX-License-Identifier: MIT
"""tools/test_glimmer_setup.py - unit tests for Muse Glimmer 1.5 discovery, args, and maya.py setup wiring."""
import argparse
import json
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

import glimmer_setup as GLS  # noqa: E402
import maya  # noqa: E402


def _gguf_str(s: str) -> bytes:
    b = s.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


def _write_min_gguf(path: Path, arch: str, embd: int = 6656) -> None:
    """Write a minimal valid GGUF v3 header carrying general.architecture and <arch>.embedding_length."""
    kvs = [
        ("general.architecture", 8, _gguf_str(arch)),  # GGUF_TYPE_STRING = 8
        (f"{arch}.embedding_length", 4, struct.pack("<I", embd)),  # GGUF_TYPE_UINT32 = 4
    ]
    buf = bytearray()
    buf += b"GGUF"
    buf += struct.pack("<IQQ", 3, 0, len(kvs))  # version=3, n_tensors=0, n_kv
    for k, ty, val in kvs:
        buf += _gguf_str(k)
        buf += struct.pack("<I", ty)
        buf += val
    path.write_bytes(bytes(buf))


class GlimmerSetupUnitTests(unittest.TestCase):
    def test_discovery_finds_model_and_matching_dflash_drafter(self):
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            m = d / "Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf"
            df = d / "dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf"
            other = d / "other-llama.gguf"
            _write_min_gguf(m, "muse-glimmer", 6656)
            _write_min_gguf(df, "dflash", 6656)
            _write_min_gguf(other, "llama", 4096)

            self.assertTrue(GLS.is_glimmer_gguf(m))
            self.assertFalse(GLS.is_glimmer_gguf(df))
            self.assertFalse(GLS.is_glimmer_gguf(other))
            self.assertTrue(GLS.is_dflash_gguf(df, 6656))
            self.assertFalse(GLS.is_dflash_gguf(df, 4096))

            found_m, found_df = GLS.find_glimmer_files(d)
            self.assertEqual(found_m, m.resolve())
            self.assertEqual(found_df, df.resolve())

            # Single-file input also discovers sibling drafter
            found_m2, found_df2 = GLS.find_glimmer_files(m)
            self.assertEqual(found_m2, m.resolve())
            self.assertEqual(found_df2, df.resolve())

    def test_kv_normalization_sizing_and_args(self):
        self.assertEqual(GLS.normalize_kv("q4_1"), "q4")
        self.assertEqual(GLS.normalize_kv("int8"), "q8")
        self.assertEqual(GLS.normalize_kv("fp16"), "f16")
        with self.assertRaises(ValueError):
            GLS.normalize_kv("bogus")

        self.assertLess(GLS.kv_bytes(32768, "q4", 1), GLS.kv_bytes(32768, "q8", 1))
        self.assertLess(GLS.kv_bytes(32768, "q8", 1), GLS.kv_bytes(32768, "f16", 1))

        # every lane has room for a whole context (the engine's default pool)
        self.assertEqual(GLS.kv_bytes(32768, "q4", 4), 4 * GLS.kv_bytes(32768, "q4", 1))

        args = GLS.build_args("/m/Muse.gguf", 65536, kv="q4", draft="/m/dflash.gguf", parallel=4)
        self.assertEqual(
            args,
            ["--serve", "--model", "/m/Muse.gguf", "--max-context", "65536", "--kv", "q4",
             "--parallel", "4", "--draft", "/m/dflash.gguf"],
        )
        args_off = GLS.build_args("/m/Muse.gguf", 32768, kv="f16", draft="/m/dflash.gguf", drafting="off", int4=True)
        self.assertIn("--drafting", args_off)
        self.assertIn("off", args_off)
        self.assertIn("--int4", args_off)

    def test_a_first_run_imports_maya_without_its_packages(self):
        # ./maya.sh starts maya.py in an empty venv: setup installs PY_PACKAGES itself, for every model
        code = ("import sys\n"
                "for m in ('numpy', 'jinja2', 'regex', 'yaml', 'tqdm', 'requests', 'PIL', 'psutil', 'jsonschema'):\n"
                "    sys.modules[m] = None\n"
                "import maya\n")
        r = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stderr)

    def test_maya_cli_and_family_wiring(self):
        self.assertIn("glimmer", maya.PARALLEL_FAMILIES)
        self.assertIn("maya-glimmer", maya.ENGINE_TARGETS)
        self.assertIn("maya-glimmer", maya.ENGINE_PROCESSES)
        self.assertEqual(maya.exe_for_target("maya-glimmer").stem, "maya-glimmer")

        ns = argparse.Namespace(model="glimmer", model_dir=None, gguf_dir=None, draft=None, backend="cuda")
        self.assertIsNone(maya.model_option(ns))
        self.assertEqual(ns.model, maya.GLIMMER)
        self.assertEqual(maya.choose_family(ns, {}), "glimmer")

        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            _write_min_gguf(d / "Muse-Glimmer.gguf", "muse-glimmer", 6656)
            ns2 = argparse.Namespace(model=None, model_dir=str(d), gguf_dir=None, draft=None, backend="cuda")
            self.assertEqual(maya.choose_family(ns2, {}), "glimmer")

    def test_write_config_glimmer_writes_valid_maya_json(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            gguf = root / "Muse-Glimmer-1.5.gguf"
            draft = root / "dflash-Muse-Glimmer-1.5.gguf"
            tok = root / "maya-glimmer" / "tokenizer"
            tok.mkdir(parents=True)
            _write_min_gguf(gguf, "muse-glimmer", 6656)
            _write_min_gguf(draft, "dflash", 6656)

            a = argparse.Namespace(
                port=8091, parallel=4, kv="q4", drafting="dflash2",
                vram_reserve_mib=None, env=None, host=None, api_key=None,
            )
            pc = {"backend": "cuda", "gpus": [{"index": 0, "arch": "120", "vram_gb": 32}]}
            with mock.patch.object(maya, "ROOT", root), \
                 mock.patch.object(maya, "write_run_script", return_value=root / "run.sh"):
                cfg_path = maya.write_config_glimmer(
                    a, pc, {"lib_dirs": []}, gguf, draft, tok, 32768, "q4", "dflash2", root, root, {},
                )
            cfg = maya.read_json(cfg_path)
            self.assertEqual(cfg_path.name, "maya-glimmer.json")
            self.assertEqual(cfg["installer"]["family"], "glimmer")
            self.assertEqual(cfg["backend"], "cuda")
            self.assertEqual(cfg["port"], 8091)
            self.assertIn("--model", cfg["args"])
            self.assertIn("--draft", cfg["args"])
            self.assertIn("--parallel", cfg["args"])
            self.assertEqual(maya.config_family(cfg), "glimmer")

    def test_a_setup_again_keeps_the_switches(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            gguf = root / "Muse-Glimmer-1.5.gguf"
            draft = root / "dflash-Muse-Glimmer-1.5.gguf"
            old = ["--serve", "--int4", "--no-graphs", "--reserve-gb", "2", "--no-slots"]
            (root / "maya-glimmer.json").write_text(json.dumps({"args": old}), encoding="utf-8")
            a = argparse.Namespace(port=8091, parallel=2, kv="q4", drafting="dflash2", vram_reserve_mib=None, env=None,
                                   host=None, api_key=None)
            with mock.patch.object(maya, "ROOT", root), \
                 mock.patch.object(maya, "write_run_script", return_value=root / "run.sh"):
                for _ in range(2):                                    # (and a third setup keeps what the second wrote)
                    maya.write_config_glimmer(a, {"backend": "hip", "gpus": [{"index": 0}]}, {"lib_dirs": []}, gguf,
                                              draft, root, 32768, "q4", "dflash2", root, root, {})
            got = maya.read_json(root / "maya-glimmer.json")["args"]
            self.assertEqual(got, GLS.build_args(gguf, 32768, draft=draft, parallel=2) +
                             ["--reserve-gb", "2", "--int4", "--no-graphs", "--no-slots"])

            # --draft-widths needs W4A8 + an active drafter: drop it when drafting is off or --int4/--no-w4a8 is kept
            for old_flags, drafting, keeps in (
                (["--serve", "--draft-widths"], "dflash2", True),
                (["--serve", "--draft-widths"], "off", False),
                (["--serve", "--int4", "--draft-widths"], "dflash2", False),
                (["--serve", "--no-w4a8", "--draft-widths"], "dflash2", False),
            ):
                (root / "maya-glimmer.json").write_text(json.dumps({"args": old_flags}), encoding="utf-8")
                with mock.patch.object(maya, "ROOT", root), \
                     mock.patch.object(maya, "write_run_script", return_value=root / "run.sh"):
                    maya.write_config_glimmer(a, {"backend": "hip", "gpus": [{"index": 0}]}, {"lib_dirs": []}, gguf,
                                              draft, root, 32768, "q4", drafting, root, root, {})
                self.assertEqual("--draft-widths" in maya.read_json(root / "maya-glimmer.json")["args"],
                                 keeps, (old_flags, drafting))

    def test_choose_gpus_glimmer_picks_single_largest_gpu(self):
        found = [
            {"index": 0, "name": "RTX 4090", "arch": "89", "vram_gb": 24.0},
            {"index": 1, "name": "RTX 5090", "arch": "120", "vram_gb": 32.0},
        ]
        a = argparse.Namespace(gpu=None, gpus=None, gpus_before=None, yes=True, check=False)
        picked = maya.choose_gpus(a, found, min_cc=80, family="glimmer")
        self.assertEqual(len(picked), 1)
        self.assertEqual(picked[0]["index"], 1)


if __name__ == "__main__":
    unittest.main()
