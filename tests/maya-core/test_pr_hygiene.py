# SPDX-License-Identifier: Apache-2.0
# Spec: docs/maya-core/spec/modules.md
"""Unit tests for tools/maya_core_pr_hygiene.py."""

from __future__ import annotations

import contextlib
import io
import json
import sys
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
TOOLS_DIR = REPO_ROOT / "tools"
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import maya_core_pr_hygiene as hygiene  # noqa: E402


class PrHygieneTests(unittest.TestCase):
    def test_repo_passes_all_hygiene_gates(self):
        ok, results = hygiene.run_all_checks(REPO_ROOT, rev_range="HEAD~1..HEAD")
        self.assertTrue(ok, [r.to_dict() for r in results if not r.ok])
        names = {r.name for r in results}
        self.assertIn("in_scope_manifests", names)
        self.assertIn("non_hardware_stubs", names)
        self.assertIn("licence_pack", names)
        self.assertIn("no_bot_trailers", names)
        self.assertIn("parity_inventory", names)

    def test_licence_pack_enforces_apache_mit_split_and_no_commercial_md(self):
        import tempfile
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "LICENSE").write_text("MIT License\n", encoding="utf-8")
            (root / "NOTICE").write_text("MayaEngine (maya-core)\nPeasant Smith / Project Maya\n", encoding="utf-8")
            (root / "TRADEMARKS.md").write_text("# MayaEngine and Project Maya\n", encoding="utf-8")
            (root / "COMMERCIAL.md").write_text("# Disallowed\n", encoding="utf-8")
            for rel in hygiene.APACHE2_LICENSE_COPIES:
                p = root / rel
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_text("not apache 2.0\n", encoding="utf-8")
            res = hygiene.check_licence_pack(root)
            self.assertFalse(res.ok)
            self.assertTrue(any("COMMERCIAL.md" in e for e in res.errors), res.errors)
            self.assertTrue(any("SHA-256" in e for e in res.errors), res.errors)

    def test_detects_disallowed_bot_trailers(self):
        clean = hygiene.check_commit_trailers([
            ("abc1234", "maya-core: fix unit test\n\nPlain commit body.\n"),
        ])
        self.assertTrue(clean.ok)

        dirty = hygiene.check_commit_trailers([
            ("def5678", "maya-core: change\n\nCo-Authored-By: " + "Cla" + "ude Opus <noreply@anthropic.com>\n"),
            ("fed9012", "maya-core: change2\n\nCo-Authored-By: GitHub Copilot <copilot@github.com>\n"),
        ])
        self.assertFalse(dirty.ok)
        self.assertEqual(len(dirty.errors), 2)

    def test_cli_json_output(self):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            rc = hygiene.main(["--repo", str(REPO_ROOT), "--json"])
        self.assertEqual(rc, 0)
        payload = json.loads(out.getvalue())
        self.assertTrue(payload["ok"])
        self.assertGreaterEqual(len(payload["checks"]), 5)


if __name__ == "__main__":
    unittest.main()
