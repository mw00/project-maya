# SPDX-License-Identifier: Apache-2.0
# Spec: docs/maya-core/spec/test-runner.md
"""Check the engine command after editing Expert RAM in a reused setup."""

import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from maya_app import cli, config_store, tui_setup
from maya_app.install.bootstrap import BootstrapOptions, BootstrapRunner, SystemPreflight
from maya_app.install.manager import InstallManager
from maya_app.paths import resolve_paths


class ReusedExpertRamTests(unittest.TestCase):
    def _select_and_build(self, saved, ram_limit):
        doc = {"model_id": "glm53", "model_path": "model.gguf", **saved}
        paths = resolve_paths(data_dir="setup-data", env={})
        opts = BootstrapOptions(paths=paths, model_id=doc["model_id"], context_tokens=32768,
                                backend="cpu", allow_cpu=True, dry_run=True)
        preflight = SystemPreflight("linux-x64", "Linux", "x86_64", 8, 32, 100, paths.data_dir, True)
        ui = Mock()
        ui.choose.return_value = 0  # Reuse saved weights and accept the default host and ablation.
        ui.ask.return_value = "y"
        ui.input.side_effect = lambda prompt, default: ram_limit if prompt.startswith("Expert RAM") else default
        with patch.object(tui_setup, "run_preflight", return_value=preflight), \
                patch.object(InstallManager, "_detect_gpu_adapters", return_value=[]), \
                patch.object(BootstrapRunner, "_load_existing_config_once", return_value=(doc, "digest")):
            selected = tui_setup.select_options(opts, ui=ui)

        self.assertIsNotNone(selected.confirmed_saved_config)
        config_store.apply_setup_settings(doc, selected.model_settings)
        launch_opts = {}
        args = cli._merge_saved_config_into_opts(launch_opts, doc)
        command = cli.build_engine_command(Path("maya-core"), launch_opts, extra_engine_args=args)
        return doc, command

    def test_auto_clears_saved_ram_arguments(self):
        reserve = ["--vram-reserve-mib", "512"]
        for location in ("args", "extra_args", "settings.args", "settings.extra_args"):
            for tokens in (["--ram-gb", "0"], ["--ram-gb=4"]):
                with self.subTest(location=location, tokens=tokens):
                    parent, _, field = location.rpartition(".")
                    args = {field: [*tokens, *reserve]}
                    saved = {parent: args} if parent else args
                    doc, command = self._select_and_build(saved, "auto")
                    self.assertNotIn("--ram-gb", [arg.partition("=")[0] for arg in command])
                    self.assertNotIn("ram_gb", doc["settings"])
                    self.assertEqual(cli.select_effective_saved_args(doc), reserve)
                    self.assertEqual(command.count("--vram-reserve-mib"), 1)
                    self.assertEqual(command[command.index("--vram-reserve-mib") + 1], "512")

    def test_numeric_limit_replaces_saved_argument(self):
        doc, command = self._select_and_build({"args": ["--ram-gb", "0"]}, "8.5")
        self.assertEqual(doc["settings"]["ram_gb"], "8.5")
        self.assertEqual(command.count("--ram-gb"), 1)
        self.assertEqual(command[command.index("--ram-gb") + 1], "8.5")

    def test_auto_clears_structured_limit(self):
        doc, command = self._select_and_build({"settings": {"ram_gb": "4"}}, "auto")
        self.assertNotIn("ram_gb", doc["settings"])
        self.assertNotIn("--ram-gb", command)
