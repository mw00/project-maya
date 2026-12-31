#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Spec: docs/maya-core/spec/contract-gates.md
"""Unit tests for tools/check_windows_portability.py (Task #20)."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))

import check_windows_portability as wp  # noqa: E402


class TestWindowsPortability(unittest.TestCase):
    def test_live_maya_core_tree_passes_audit(self) -> None:
        findings = wp.audit_tree(ROOT)
        self.assertEqual(
            findings,
            [],
            "unexpected Windows MSVC portability findings:\n"
            + "\n".join(f"{f.file}:{f.line} [{f.rule}] {f.detail}" for f in findings),
        )

    def test_detects_unguarded_gcc_builtin_and_posix_header(self) -> None:
        bad_src = (
            "#include <unistd.h>\n"
            "int f(void *a, const void *b) {\n"
            "    __builtin_memcpy(a, b, 4);\n"
            "    return strcasecmp(\"a\", \"b\");\n"
            "}\n"
        )
        findings = wp.scan_source_text("maya-core/fake.cpp", bad_src)
        rules = {f.rule for f in findings}
        self.assertIn("unguarded-posix-header", rules)
        self.assertIn("unguarded-gcc-builtin", rules)
        self.assertIn("unguarded-posix-symbol", rules)

    def test_allows_properly_guarded_posix_and_gcc_branches(self) -> None:
        good_src = (
            "#ifdef _WIN32\n"
            "#include <windows.h>\n"
            "#else\n"
            "#include <unistd.h>\n"
            "int g(const char *a, const char *b) { return strcasecmp(a, b); }\n"
            "#endif\n"
            "#if defined(__GNUC__) || defined(__clang__)\n"
            "void h(void *a, const void *b) { __builtin_memcpy(a, b, 4); }\n"
            "#endif\n"
        )
        self.assertEqual(wp.scan_source_text("maya-core/good.cpp", good_src), [])

    def test_detects_unpaired_windows_mmap_handle(self) -> None:
        leaked = "void *p = MapViewOfFile(h, FILE_MAP_READ, 0, 0, 0);\n"
        findings = wp.scan_source_text("maya-core/leak.cpp", leaked)
        self.assertTrue(any(f.rule == "unpaired-windows-mmap" for f in findings))

    def test_wddm_headroom_profiles_and_rejection(self) -> None:
        ok = wp.plan_wddm_headroom("RTX 5060 Ti 16GB", 16.0, 32.0, requested_pinned_gib=4.0)
        self.assertTrue(ok.safe)
        self.assertGreaterEqual(ok.wddm_vram_reserve_gib, 1.5)
        self.assertLessEqual(ok.usable_vram_gib, 14.5)

        bad_pinned = wp.plan_wddm_headroom("RTX 3090 24GB", 24.0, 32.0, requested_pinned_gib=20.0)
        self.assertFalse(bad_pinned.safe)
        self.assertIn("WDDM safe cap", bad_pinned.reason)

        bad_vram = wp.plan_wddm_headroom("Tiny 2GB", 2.0, 16.0)
        self.assertFalse(bad_vram.safe)


if __name__ == "__main__":
    unittest.main()
