#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Spec: docs/maya-core/spec/test-runner.md
"""Exercise local GGUF selection with independent models in one directory."""
from __future__ import annotations

import struct
import tempfile
import unittest
from pathlib import Path

from maya_app.install.manager import InstallManager, ModelImportError


def _gguf(part: int | None = None, total: int = 2) -> bytes:
    """Build a tensor-free GGUF v3 header with zero-based split metadata."""
    def string(value: bytes) -> bytes:
        return struct.pack("<Q", len(value)) + value

    fields = [string(b"general.architecture") + struct.pack("<I", 8) + string(b"nemochonk")]
    if part is not None:
        fields.append(string(b"split.count") + struct.pack("<II", 4, total))
        fields.append(string(b"split.no") + struct.pack("<II", 4, part - 1))
    return b"GGUF" + struct.pack("<IQQ", 3, 0, len(fields)) + b"".join(fields) + bytes(64)


class LocalGgufScopeTests(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        self.manager = InstallManager(root / "app")
        self.weights = root / "weights"
        self.weights.mkdir()
        self.first = self.weights / "A-00001-of-00002.gguf"
        self.second = self.weights / "A-00002-of-00002.gguf"
        self.incomplete = self.weights / "B-00001-of-00002.gguf"
        self.first.write_bytes(_gguf(1))
        self.second.write_bytes(_gguf(2))
        self.incomplete.write_bytes(_gguf(1))

    def assert_only_a(self, selected: Path) -> None:
        entry = self.manager.import_model_dir(selected, commit=False)
        self.assertEqual([f["path"] for f in entry["gguf_files"]], [self.first.name, self.second.name])
        self.assertEqual(entry["shard_groups"], [{"dir": ".", "prefix": "A", "total": 2, "found": [1, 2]}])

    def test_select_first_shard_ignores_incomplete_sibling(self) -> None:
        self.assert_only_a(self.first)

    def test_select_second_shard_ignores_incomplete_sibling(self) -> None:
        self.assert_only_a(self.second)

    def test_select_incomplete_sibling_fails(self) -> None:
        with self.assertRaisesRegex(ModelImportError, "incomplete GGUF shard set for B-"):
            self.manager.import_model_dir(self.incomplete, commit=False)

    def test_directory_still_checks_incomplete_sibling(self) -> None:
        with self.assertRaisesRegex(ModelImportError, "incomplete GGUF shard set for 'B'"):
            self.manager.import_model_dir(self.weights, commit=False)

    def test_select_group_with_duplicate_index_fails(self) -> None:
        self.first.with_suffix(".gguf_file").write_bytes(_gguf(1))
        with self.assertRaisesRegex(ModelImportError, "shard .*for A-"):
            self.manager.import_model_dir(self.second, commit=False)

    def test_select_complete_group_ignores_duplicate_sibling_index(self) -> None:
        self.incomplete.with_suffix(".gguf_file").write_bytes(_gguf(1))
        self.assert_only_a(self.second)
        with self.assertRaisesRegex(ModelImportError, "duplicate GGUF shard index for 'B'"):
            self.manager.import_model_dir(self.weights, commit=False)

    def test_same_prefix_with_different_total_is_a_separate_group(self) -> None:
        (self.weights / "A-00001-of-00003.gguf").write_bytes(_gguf(1, 3))
        self.assert_only_a(self.second)

    def test_selected_pair_is_rechecked_against_verified_family(self) -> None:
        # These names allow Engram pairing at discovery, but the headers identify a different family.
        pair = self.weights / "pair"
        pair.mkdir()
        first = pair / "Hy4.1-Flash-Maya-Q4-00001-of-00002.gguf"
        first.write_bytes(_gguf(1))
        (pair / "Hy4.1-Flash-engram-00002-of-00002.gguf").write_bytes(_gguf(2))
        with self.assertRaisesRegex(ModelImportError, "incomplete GGUF shard set for 'Hy4"):
            self.manager.import_model_dir(first, commit=False)

    def test_select_unsplit_file_ignores_incomplete_sibling(self) -> None:
        single = self.weights / "C.gguf"
        single.write_bytes(_gguf())
        entry = self.manager.import_model_dir(single, commit=False)
        self.assertEqual([f["path"] for f in entry["gguf_files"]], [single.name])
        self.assertEqual(entry["shard_groups"], [])


if __name__ == "__main__":
    unittest.main()
