# SPDX-License-Identifier: Apache-2.0
# Spec: docs/maya-core/spec/test-runner.md
"""Saved model selection against a locally installed, signed release."""

import io
import json
import tempfile
import unittest
from contextlib import ExitStack, redirect_stdout
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

from maya_app import tui_setup
from maya_app.install import bootstrap, downloader, gui, hf_models, manager
from maya_app.install.repo_identity import CANONICAL_REPO_URL
from maya_app.paths import resolve_paths

if __package__:
    from .test_v2_phase6_r7_remed import _build_signed_offline_bundle, _write_gguf
else:
    from test_v2_phase6_r7_remed import _build_signed_offline_bundle, _write_gguf


class TestTuiReuse(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        temp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(temp.cleanup)
        cls.bundle, cls.key = _build_signed_offline_bundle(
            Path(temp.name), model_id="nemochonk", gguf_arch="nemochonk", pack_id="cuda12",
        )

    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        root = Path(stack.enter_context(tempfile.TemporaryDirectory())).resolve()
        self.paths = resolve_paths(data_dir=root / "app", env={})
        self.paths.ensure_dirs()
        self.weight = _write_gguf(root / "NemoChonk-Maya-XS.gguf", {"general.architecture": "nemochonk"})
        self.cfg = self.paths.managed_configs_dir / "nemochonk.json"
        self.cfg.write_text(json.dumps({
            "schema": 1, "model_id": "nemochonk", "model_path": str(self.weight),
            "quant": "Maya-XS", "backend": "cuda", "gpus": [0], "settings": {"ctx_max": 8192},
        }), encoding="utf-8")
        self.selection = self.paths.config_dir / "selected_model.json"
        self.manager = manager.InstallManager(self.paths.data_dir, public_key=self.key, production=False)
        self.manager.install_from_bundle(self.bundle, public_key=self.key, probe_binary=False)
        self.runner = bootstrap.BootstrapRunner(self.paths)
        self.opts = bootstrap.BootstrapOptions(
            paths=self.paths, public_key=self.key, production=False, probe_binary=False, model_id="nemochonk",
        )
        self.pf = bootstrap.SystemPreflight("linux-x64", "Linux", "x86_64", 8, 256, 1024, self.paths.data_dir, True)
        stack.enter_context(patch.object(bootstrap, "run_preflight", return_value=self.pf))
        stack.enter_context(patch.object(tui_setup, "run_preflight", return_value=self.pf))
        stack.enter_context(patch.object(manager.InstallManager, "_detect_gpu_vendors", return_value={"cuda"}))
        for target in ("maya_app.install.downloader.open_url_with_redirects", "socket.socket.connect"):
            request = stack.enter_context(patch(target, side_effect=AssertionError("unexpected network request")))
            stack.callback(request.assert_not_called)

    def choose_reuse(self, context="", **options):
        with patch("builtins.input", side_effect=["saved", context, "cuda", "y"]), redirect_stdout(io.StringIO()):
            chosen = tui_setup.select_options(replace(self.opts, **options))
        self.assertIsNotNone(chosen.confirmed_saved_config)
        self.assertIsNone(chosen.model_dir)
        self.assertFalse(chosen.download_weights)
        return chosen

    def assert_rejected(self, opts, mode, message):
        result = self.runner.run(opts)
        self.assertFalse(result.ok)
        self.assertEqual(result.mode, mode, result.error)
        self.assertIn(message, result.error)
        self.assertFalse(self.selection.exists())

    def test_tui_reuses_verified_release_without_a_source_or_network(self):
        chosen = self.choose_reuse(probe_binary=True)
        self.assertIsNone(chosen.index_url)
        self.assertIsNone(chosen.from_bundle)
        self.assertFalse(chosen.discover_official_if_unset)
        before = self.cfg.read_bytes()
        events = []
        with patch.object(manager, "probe_native_binary", return_value="cpu\ncuda12\n  cuda:0") as probe:
            result = self.runner.run(chosen, progress=lambda *event: events.append(event))
        self.assertTrue(result.ok, result.error)
        probe.assert_called_once()
        self.assertEqual(result.mode, "reuse")
        self.assertEqual(result.active_version, "2.0.0")
        self.assertEqual(result.core_binary, self.manager.active_core_binary())
        self.assertTrue(result.core_binary.is_file())
        self.assertEqual(result.packs, ("cuda12",))
        self.assertEqual(result.modules, ("nemochonk",))
        self.assertEqual(result.selected_model_id, "nemochonk")
        self.assertEqual(result.managed_config_path, self.cfg)
        self.assertIsNone(result.imported_model)
        self.assertEqual(self.cfg.read_bytes(), before)
        self.assertEqual(json.loads(self.selection.read_bytes())["config_file"], self.cfg.name)
        self.assertFalse(self.paths.library_file.exists())
        self.assertEqual(events[-1][:2], ("done", 1.0))

    def test_tui_applies_confirmed_context_change(self):
        result = self.runner.run(self.choose_reuse(context="4096"))
        self.assertTrue(result.ok, result.error)
        self.assertEqual(json.loads(self.cfg.read_bytes())["settings"]["ctx_max"], 4096)

    def test_wizard_can_defer_the_same_local_selection_until_launch(self):
        wizard = gui.MayaSetupWizard(replace(self.opts, backend="cuda", defer_selection_until_loaded=True))
        state = wizard.init_wizard_state(self.pf)
        state["index_url"] = ""
        chosen = wizard.build_submit_options(state)
        self.assertIsNone(chosen.index_url)
        self.assertIsNone(chosen.quant_id)
        result = self.runner.run(chosen)
        self.assertTrue(result.ok, result.error)
        self.assertEqual(result.pending_selection["launch_snapshot"], self.manager._snapshot_active_generation())
        self.assertFalse(self.selection.exists())

    def test_saved_config_alone_is_not_confirmation(self):
        self.assert_rejected(self.opts, "config", "No installation source provided")

    def test_missing_or_invalid_config_after_confirmation(self):
        chosen = self.choose_reuse()
        self.cfg.unlink()
        self.assert_rejected(chosen, "confirm_changed", "changed after confirmation")
        self.cfg.write_bytes(b"{")
        self.assert_rejected(chosen, "confirm_changed", "changed after confirmation")

    def test_invalid_weights_with_unchanged_config(self):
        chosen = self.choose_reuse()
        self.weight.write_bytes(b"")
        self.assert_rejected(chosen, "model_required", "no usable local model weights")

    def test_config_is_rechecked_after_the_native_probe(self):
        chosen = self.choose_reuse(probe_binary=True)

        def change_config(*args, **kwargs):
            self.cfg.write_bytes(self.cfg.read_bytes() + b"\n")
            return "cpu\ncuda12\n  cuda:0"

        with patch.object(manager, "probe_native_binary", side_effect=change_config):
            self.assert_rejected(chosen, "confirm_changed", "changed after confirmation")

    def test_unusable_saved_device(self):
        with patch.object(manager, "probe_native_binary", return_value="cpu\ncuda12\n  cuda:1"):
            self.assert_rejected(self.choose_reuse(probe_binary=True), "error", "no matching usable device")

    def test_active_release_disappeared_after_selection(self):
        chosen = self.choose_reuse()
        self.manager.active_release_path.unlink()
        self.assert_rejected(chosen, "error", "requires a verified active release")

    def test_corrupt_active_release(self):
        chosen = self.choose_reuse()
        self.manager.active_core_binary().write_bytes(b"damaged")
        self.assert_rejected(chosen, "error", "tampered file")

    def test_incompatible_core_pack_backend_and_module_pin(self):
        chosen = self.choose_reuse()
        for changes, message in (
            ({"version": "9.0.0"}, "requested core version"),
            ({"packs": ("cuda13",)}, "requested pack"),
            ({"backend": "hip"}, "unavailable in target pack set"),
            ({"modules": ("nemochonk@9.0.0",)}, "does not match installed version"),
        ):
            with self.subTest(changes=changes):
                self.assert_rejected(replace(chosen, **changes), "error", message)

    def test_model_family_missing_from_active_release(self):
        weight = _write_gguf(self.weight.parent / "Qwen4.gguf", {"general.architecture": "qwen4exp"})
        (self.paths.managed_configs_dir / "qwen4moe.json").write_text(json.dumps({
            "schema": 1, "model_id": "qwen4moe", "model_path": str(weight), "backend": "cuda", "gpus": [0],
        }), encoding="utf-8")
        self.assert_rejected(self.choose_reuse(model_id="qwen4moe"), "error", "required model family")

    def test_download_failure_does_not_fall_back_to_saved_weights(self):
        opts = replace(self.opts, download_weights=True, quant_id="Maya-XS")
        with patch.object(hf_models, "download_model", side_effect=downloader.DownloadError("download failed")):
            self.assert_rejected(opts, "error", "download failed")

    def test_explicit_bundle_still_installs(self):
        result = self.runner.run(self.choose_reuse(from_bundle=self.bundle))
        self.assertTrue(result.ok, result.error)
        self.assertEqual(result.mode, "offline")
        self.assertEqual(result.managed_config_path, self.cfg)

    def test_explicit_index_still_installs(self):
        index_url = f"{CANONICAL_REPO_URL}/releases/download/v2.0.0/index.json"

        def serve_fixture(url, **kwargs):
            path = self.bundle.parent / "signed-index.json" if url == index_url else (
                self.bundle.parent / "bundle-artifacts" / url.rsplit("/", 1)[-1]
            )
            response = io.BytesIO(path.read_bytes())
            response.status = 200
            response.headers = {"Content-Length": str(path.stat().st_size)}
            return response, url

        with patch.object(downloader, "open_url_with_redirects", side_effect=serve_fixture) as get:
            result = self.runner.run(self.choose_reuse(index_url=index_url))
        self.assertTrue(result.ok, result.error)
        self.assertEqual(get.call_args_list[0].args[0], index_url)
        self.assertEqual(result.mode, "online")
        self.assertEqual(result.managed_config_path, self.cfg)


if __name__ == "__main__":
    unittest.main()
