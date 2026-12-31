# Spec: docs/maya-core/spec/test-runner.md
# SPDX-License-Identifier: Apache-2.0
"""Regression tests for Wave-4B Tier-1 H41e:
maya_app CLI forwarding of all 9 previously dropped flags and --draft dflash2 fix.
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from maya_app import cli, cli_aliases, registry  # noqa: E402


class TestCliForwardingH41e(unittest.TestCase):
    def setUp(self) -> None:
        self.reg = registry.load_registry(REPO_ROOT / "models")

    def test_all_nine_flags_forwarded_to_maya_core(self) -> None:
        argv = [
            "--model", "qwen4moe",
            "--model-path", "/models/qwen4.gguf",
            "--quant", "Q4_K_M",
            "--vision", "off",
            "--engram-table", "/models/engram.bin",
            "--mtp-mode", "on",
            "--ablate", "/models/ablate.gguf",
            "--ablate-default", "off",
            "--reserve-gb", "2.5,4.0",
            "--vram-reserve-mib", "1024",
            "--config", "/models/maya-qwen4.json",
        ]
        trans = cli_aliases.translate_cli_args(argv, registry=self.reg, reject_out_of_scope=True)
        cmd = cli.build_engine_command(Path("/usr/bin/maya-core"), trans.options, extra_engine_args=trans.passthrough)

        expected_pairs = [
            ("--quant", "Q4_K_M"),
            ("--vision", "off"),
            ("--ple", "/models/engram.bin"),
            ("--mtp-mode", "on"),
            ("--ablate", "/models/ablate.gguf"),
            ("--ablate-default", "off"),
            ("--reserve-gb", "2.5,4.0"),
            ("--vram-reserve-mib", "1024"),
            ("--config", "/models/maya-qwen4.json"),
        ]
        for flag, val in expected_pairs:
            with self.subTest(flag=flag):
                self.assertIn(flag, cmd, f"missing forwarded flag {flag} in {cmd}")
                idx = cmd.index(flag)
                self.assertEqual(cmd[idx + 1], val)

    def test_draft_dflash2_preserved_while_legacy_draft_maps_to_drafting(self) -> None:
        trans_df = cli_aliases.translate_cli_args(
            ["--model", "glm53", "--model-path", "/models/glm.gguf", "--draft", "dflash2", "--draft-model", "/models/df2.gguf"],
            registry=self.reg,
        )
        self.assertEqual(trans_df.options.get("draft"), "dflash2")
        self.assertNotIn("drafting", trans_df.options)
        self.assertEqual(trans_df.options.get("draft_model"), "/models/df2.gguf")
        self.assertEqual(trans_df.hits, [])

        cmd = cli.build_engine_command(Path("/usr/bin/maya-core"), trans_df.options, extra_engine_args=trans_df.passthrough)
        self.assertIn("--draft", cmd)
        self.assertEqual(cmd[cmd.index("--draft") + 1], "dflash2")
        self.assertIn("--draft-model", cmd)
        self.assertEqual(cmd[cmd.index("--draft-model") + 1], "/models/df2.gguf")
        self.assertNotIn("--drafting", cmd)

        # Legacy `--draft mtp` still maps to `--drafting mtp` with deprecation warning
        trans_legacy = cli_aliases.translate_cli_args(["--draft", "mtp"], registry=self.reg)
        self.assertEqual(trans_legacy.options.get("drafting"), "mtp")
        self.assertNotIn("draft", trans_legacy.options)
        self.assertEqual(len(trans_legacy.hits), 1)


if __name__ == "__main__":
    unittest.main()
