#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Spec: docs/maya-core/spec/contract-gates.md
"""Validation tests for pinned DeepSeek-V4.1-Flash-1214 EXL3 manifests (PR #1940)."""

from __future__ import annotations

import json
import re
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
TOOLS_DIR = REPO_ROOT / "tools"
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import maya_quants  # noqa: E402
from maya_app import registry  # noqa: E402
from tools import check_legacy_retirement as retirement  # noqa: E402

_HEX40_RE = re.compile(r"\A[0-9a-f]{40}\Z")
_HEX64_RE = re.compile(r"\A[0-9a-f]{64}\Z")
# Keep the short NemoChonk alias covered by the original manifest test.
_RETIRED_ENGINE_NAMES = retirement._RETIRED_BINARY_STEMS | {"maya-nc"}

_MANIFEST_EXPECTATIONS = (
    (
        "download-1214-2.9bpw.json",
        "LibertAIDAI/DeepSeek-V4.1-Flash-1214-EXL3-2.9bpw",
        "014871e1a8cb08053af54f803dca48f638f70a8d",
        45,
    ),
    (
        "download-1214-3.5bpw.json",
        "LibertAIDAI/DeepSeek-V4.1-Flash-1214-EXL3-3.5bpw",
        "b36649a8dac7a57674989fea542085fab65d1878",
        46,
    ),
)


class TestDS41214Exl3ManifestPins(unittest.TestCase):
    def test_retired_names_cover_original_manifest_checks(self) -> None:
        for family in ("ds4", "qwen4", "ik2", "nc", "glm53", "hy4"):
            with self.subTest(family=family):
                self.assertIn(f"maya-{family}", _RETIRED_ENGINE_NAMES)
        self.assertNotIn("maya-core", _RETIRED_ENGINE_NAMES)

    def test_pinned_manifests_exist_and_have_valid_hashes(self) -> None:
        ds4_dir = REPO_ROOT / "tools" / "ds4"
        for filename, expected_repo, expected_rev, shard_count in _MANIFEST_EXPECTATIONS:
            path = ds4_dir / filename
            self.assertTrue(path.is_file(), f"missing pinned manifest: {path}")
            raw_text = path.read_text(encoding="utf-8")
            self.assertNotIn("\u2013", raw_text, f"{filename} must not contain en dash")
            self.assertNotIn("\u2014", raw_text, f"{filename} must not contain em dash")
            for legacy_name in _RETIRED_ENGINE_NAMES:
                self.assertNotIn(legacy_name, raw_text, f"{filename} references retired engine {legacy_name!r}")

            data = json.loads(raw_text)
            self.assertEqual(data["name"], "DeepSeek-V4.1-Flash-1214")
            self.assertEqual(data["repo"], expected_repo)
            self.assertEqual(data["revision"], expected_rev)
            self.assertRegex(data["revision"], _HEX40_RE)
            self.assertEqual(data["license"], "MIT")

            files = data["files"]
            self.assertIsInstance(files, dict)
            for req_meta in (
                "config.json",
                "exl3_k_map.json",
                "model.safetensors.index.json",
                "quantization_config.json",
                "tokenizer.json",
                "tokenizer_config.json",
            ):
                self.assertIn(req_meta, files, f"{filename} missing {req_meta}")

            for shard_i in range(1, shard_count + 1):
                shard_name = f"model-{shard_i:05d}-of-{shard_count:05d}.safetensors"
                self.assertIn(shard_name, files, f"{filename} missing shard {shard_name}")

            for fname, entry in files.items():
                self.assertIsInstance(entry, list, f"{filename}:{fname} entry must be [size, sha256]")
                self.assertEqual(len(entry), 2, f"{filename}:{fname} entry must have 2 elements")
                size, digest = entry
                self.assertIs(type(size), int, f"{filename}:{fname} size must be int")
                self.assertGreater(size, 0, f"{filename}:{fname} size must be positive")
                self.assertIsInstance(digest, str)
                self.assertRegex(digest, _HEX64_RE, f"{filename}:{fname} invalid sha256 {digest!r}")

            engram = data["engram"]
            self.assertEqual(engram["repo"], "peasantsmith/DeepSeek-V4.1-Flash-1214-Maya-GGUF")
            self.assertEqual(engram["revision"], "a868d1ecdeaa7d88e41385741642980992134234")
            self.assertRegex(engram["revision"], _HEX40_RE)
            self.assertEqual(engram["folder"], "Engram-BF16")
            engram_files = engram["files"]
            self.assertEqual(
                sorted(engram_files.keys()),
                [
                    "model-00047-of-00048.safetensors",
                    "model-00048-of-00048.safetensors",
                ],
            )
            for ef_name, ef_entry in engram_files.items():
                self.assertEqual(len(ef_entry), 2)
                self.assertIs(type(ef_entry[0]), int)
                self.assertGreater(ef_entry[0], 100_000_000_000)
                self.assertRegex(ef_entry[1], _HEX64_RE, f"{filename}:engram:{ef_name} invalid sha256")

    def test_maya_quants_exl3_1214_aliases_resolve(self) -> None:
        self.assertEqual(
            maya_quants.DS4_1214_EXL3_QUANTS,
            (
                ("deepseek", "1214-exl3", "EXL3-2.9bpw", "deepseek-1214-exl3-2.9bpw"),
                ("deepseek", "1214-exl3-3.5", "EXL3-3.5bpw", "deepseek-1214-exl3-3.5bpw"),
            ),
        )
        for alias in maya_quants.DS4_1214_EXL3_29_ALIASES:
            self.assertEqual(maya_quants.resolve(alias), ("deepseek", "1214-exl3"))
        for alias in maya_quants.DS4_1214_EXL3_35_ALIASES:
            self.assertEqual(maya_quants.resolve(alias), ("deepseek", "1214-exl3-3.5"))

    def test_deepseek_exl3_directory_fails_closed_until_2467_binds_loader(self) -> None:
        with tempfile.TemporaryDirectory(prefix="tmp-exl3-pin-") as tmp:
            td = Path(tmp)
            (td / "config.json").write_text(
                json.dumps(
                    {
                        "model_type": "deepseek_v41",
                        "quantization_config": {"quant_method": "exl3"},
                    }
                ),
                encoding="utf-8",
            )
            (td / "exl3_k_map.json").write_text("{}", encoding="utf-8")
            (td / "model.safetensors.index.json").write_text(
                json.dumps({"weight_map": {}}), encoding="utf-8"
            )
            with self.assertRaisesRegex(registry.DeepSeekEXL3Error, "Engram.*drafter.*vision.*GGUF"):
                registry.validate_model_variant(file_path=td, require_positive_evidence=True)


if __name__ == "__main__":
    unittest.main()
