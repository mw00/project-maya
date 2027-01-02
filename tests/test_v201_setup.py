# SPDX-License-Identifier: MIT
# Spec: docs/maya-core/spec/web-ui.md
"""CPU-only regression tests. No native engine, real weights, or public downloads."""

import hashlib
import http.client
import io
import json
import os
import struct
import sys
import tempfile
import threading
import unittest
from contextlib import redirect_stdout
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from maya_app import cli, config_store, launch, legacy_upgrade, registry, tui_setup
from maya_app.install import downloader, gui, hf_models
from maya_app.install.bootstrap import BootstrapOptions, BootstrapResult, BootstrapRunner, SystemPreflight
from maya_app.install.catalog import CATALOG, check_retired_model, resolve_catalog_model
from maya_app.install.manager import InstallManager, ModelImportError, bind_probed_devices
from maya_app.paths import resolve_paths
from maya_app.serve.http_server import create_server
from maya_app.serve.web_api import PullManager


NEMO = "NemoChonk-Nano-95B-A7B-Preview-Maya-XS-IQ2_XXS.gguf"


def gguf(arch="nemochonk", tensors=(), **meta):
    def string(s):
        value = s.encode()
        return struct.pack("<Q", len(value)) + value

    data = {"general.architecture": arch, "general.name": "Test", **meta}
    body = b"GGUF" + struct.pack("<IQQ", 3, len(tensors), len(data))
    for key, value in data.items():
        body += string(key)
        if isinstance(value, str):
            body += struct.pack("<I", 8) + string(value)
        else:
            body += struct.pack("<II", 4, value)
    for name in tensors:
        body += string(name) + struct.pack("<IQQIQ", 2, 2, 2, 0, 0)
    return body + bytes(64)


class Response(io.BytesIO):
    def __init__(self, data, offset=0, truncate=False):
        super().__init__(data[offset:offset + 9] if truncate else data[offset:])
        self.status = 206 if offset else 200
        self.headers = {"Content-Length": str(len(data) - offset)}
        if offset:
            self.headers["Content-Range"] = f"bytes {offset}-{len(data)-1}/{len(data)}"


class SetupCase(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        self.paths = resolve_paths(data_dir=self.root / "app", env={})
        self.opts = BootstrapOptions(paths=self.paths, data_dir=self.paths.data_dir, production=False)
        self.pf = SystemPreflight("linux-x64", "Linux", "x86_64", 8, 256, 1024, self.paths.data_dir, True)
        self.weights = self.root / "weights"
        self.weights.mkdir()
        self.file = self.weights / NEMO
        self.file.write_bytes(gguf())
        self.manager = InstallManager(self.paths.data_dir)

    def test_tty_dispatch_and_noninteractive_overrides(self):
        with patch.object(tui_setup, "run_setup", return_value=0) as tui, \
                patch.object(sys.stdin, "isatty", return_value=True), \
                patch.object(sys.stdout, "isatty", return_value=True), \
                patch.dict(os.environ, {"MAYA_HEADLESS": ""}), \
                patch.object(launch, "run_launch", return_value=launch.LaunchOutcome(ok=True, action="test")) as run, \
                patch.object(launch, "run_wizard", return_value=BootstrapResult(
                    ok=True, mode="test", data_dir=self.paths.data_dir)) as wizard:
            self.assertEqual(cli.main([], paths=self.paths), 0)
            self.assertEqual(launch.main(["setup"], paths=self.paths), 0)
            self.assertEqual(launch.main([], paths=self.paths), 0)
            self.assertEqual(tui.call_count, 3)
            self.assertEqual(cli.main(["--gui"], paths=self.paths), 0)
            self.assertTrue(run.call_args.kwargs["force_wizard"])
            self.assertEqual(cli.main(["setup", "--gui"], paths=self.paths), 0)
            self.assertFalse(wizard.call_args.kwargs["headless"])
            self.assertEqual(cli.main(["setup", "--headless"], paths=self.paths), 0)
            self.assertTrue(wizard.call_args.kwargs["headless"])
            self.assertEqual(cli.main(["--headless"], paths=self.paths), 0)
            self.assertTrue(run.call_args.kwargs["headless"])
            with patch.object(sys.stdout, "isatty", return_value=False):
                self.assertEqual(cli.main([], paths=self.paths), 0)
            self.assertEqual(tui.call_count, 3)

    def test_keyboard_existing_and_download(self):
        custom_dl = (self.root / "custom-models").resolve()
        for answers, download, expected_models_dir in [
            (["3", "1", str(self.file), "8192", "1", "", "y"], False, self.paths.models_dir),
            (["3", "2", "1", "y", "", "8192", "1", "", "y"], True, self.paths.models_dir),
            (["3", "2", "1", "y", str(custom_dl), "8192", "1", "", "y"], True, custom_dl),
        ]:
            with self.subTest(download=download, models_dir=expected_models_dir), \
                    patch("builtins.input", side_effect=answers), \
                    patch.object(tui_setup, "run_preflight", return_value=self.pf), \
                    patch.object(InstallManager, "_detect_gpu_adapters", return_value=["cuda"]), \
                    patch.object(BootstrapRunner, "run", return_value=BootstrapResult(
                        ok=True, mode="test", data_dir=self.paths.data_dir)) as install, \
                    patch.object(launch, "run_launch", return_value=SimpleNamespace(ok=True)) as start, \
                    redirect_stdout(io.StringIO()):
                self.assertEqual(tui_setup.run_setup(self.opts, plain=True), 0)
                opts = install.call_args.args[0]
                self.assertEqual((opts.model_id, opts.quant_id, opts.context_tokens), ("nemochonk", "Maya-XS", 8192))
                self.assertEqual(opts.download_weights, download)
                self.assertEqual(opts.paths.models_dir, expected_models_dir)
                self.assertTrue(opts.index_url)
                self.assertEqual(opts.model_dir, None if download else self.file)
                self.assertEqual(start.call_args.kwargs["backend"], "cuda")

    def test_tui_cancel_before_install(self):
        with patch.object(tui_setup, "run_preflight", return_value=self.pf), \
                patch.object(InstallManager, "_detect_gpu_adapters", return_value=[]), \
                patch("builtins.input", return_value="q"), patch.object(BootstrapRunner, "run") as run:
            self.assertEqual(tui_setup.run_setup(self.opts, plain=True), 130)
            run.assert_not_called()

    def test_glm_flash_nextn_in_last_shard(self):
        root = self.root / "glm"
        root.mkdir()
        prefix = "GLM-5.3-Flash-Maya-S24-IQ2_XXS_S"
        first, last = [root / f"{prefix}-{n:05d}-of-00002.gguf" for n in (1, 2)]
        first.write_bytes(gguf("glm5-next", **{
            "glm5-next.block_count": 46, "glm5-next.expert_count": 288,
            "glm5-next.nextn_predict_layers": 1, "split.count": 2, "split.no": 0,
        }))
        last.write_bytes(gguf("glm5-next", tensors=["other", "blk.45.nextn.eh_proj.weight"],
                              **{"split.count": 2, "split.no": 1}))
        for path in (first, root):
            self.assertEqual(registry.validate_model_variant(file_path=path, require_positive_evidence=True), "glm53")
        imported = self.manager.import_model_dir(first, commit=False)
        self.assertEqual(imported["model_identity"]["canonical_family"], "glm53")
        self.assertEqual(imported["gguf_files"][0]["quant_id"], "Maya-S")
        opts = BootstrapOptions(model_id="glm53", quant_id="Maya-S24", model_dir=root, index_url="https://example.org")
        self.assertEqual(gui.normalize_wizard_options(opts).quant_id, "Maya-S")
        with self.assertRaises(ValueError):
            hf_models.plan_download("glm53", "Maya-S24")
        last.write_bytes(gguf("glm5-next", **{"split.count": 2, "split.no": 1}))
        with self.assertRaises(registry.RegistryError):
            registry.validate_model_variant(file_path=first, metadata={"has_blk45_nextn": True})

    def test_glm_flash_geometry_guards(self):
        path = self.root / "flash.gguf"
        proj = "blk.45.nextn.eh_proj.weight"
        for layers, nextn, experts, tensors, valid in (
            (45, 0, 288, [], True), (46, 1, 288, [proj], True),
            (45, 1, 288, [], False), (45, 0, 288, ["blk.44.nextn.eh_proj.weight"], False),
            (46, 0, 288, [proj], False), (46, 2, 288, [proj], False),
            (46, 1, 288, [proj + ".extra"], False), (46, 1, 256, [proj], False),
            (78, 1, 288, [proj], False),
        ):
            with self.subTest(layers=layers, nextn=nextn, experts=experts, tensors=tensors):
                path.write_bytes(gguf("glm53", tensors=tensors, **{
                    "glm53.block_count": layers, "glm53.expert_count": experts,
                    "glm53.nextn_predict_layers": nextn,
                }))
                if valid:
                    self.assertEqual(registry.validate_model_variant(file_path=path, require_positive_evidence=True), "glm53")
                else:
                    with self.assertRaises(registry.RegistryError):
                        registry.validate_model_variant(file_path=path, require_positive_evidence=True)

    def test_local_file_folder_header_and_isolation(self):
        (self.weights / "mmproj-Nemo.gguf").write_bytes(gguf("clip"))
        for p in (self.file, self.weights):
            entry = self.manager.import_model_dir(p, commit=False)
            self.assertEqual(entry["model_identity"]["canonical_family"], "nemochonk")
            self.assertEqual(entry["gguf_files"][0]["quant_id"], "Maya-XS")
            self.assertEqual(len(entry["companion_files"]), 1)
            scan = gui.MayaSetupWizard.scan_model_dir_once(p)
            self.assertEqual(scan["by_model"]["nemochonk"][0], "Maya-XS")
        (self.weights / "other.gguf").write_bytes(gguf("qwen4exp"))
        self.assertEqual(self.manager.import_model_dir(self.file)["gguf_files"][0]["path"], NEMO)
        with self.assertRaises(ModelImportError):
            self.manager.import_model_dir(self.file, model_id="ds4")
        with self.assertRaises(ModelImportError):
            self.manager.import_model_dir(self.file, approved_revisions={NEMO: ("0" * 64,)})

    def test_renamed_custom_metadata_and_missing_splits(self):
        custom = self.weights / "custom.gguf"
        custom.write_bytes(gguf(**{"general.file_type": 19}))
        entry = self.manager.import_model_dir(custom, commit=False)
        self.assertEqual(entry["gguf_files"][0]["quant_id"], "Maya-XS")
        custom.write_bytes(gguf())
        self.assertIsNone(self.manager.import_model_dir(custom, commit=False)["gguf_files"][0]["quant_id"])
        custom.write_bytes(gguf(**{"split.count": 2}))
        with self.assertRaises(ModelImportError):
            self.manager.import_model_dir(custom)
        first = self.weights / "test-00001-of-00002.gguf"
        first.write_bytes(gguf(**{"split.no": 0, "split.count": 2}))
        with self.assertRaisesRegex(ModelImportError, "incomplete"):
            self.manager.import_model_dir(first)
        second = self.weights / "test-00002-of-00002.gguf"
        second.write_bytes(gguf(**{"split.no": 1, "split.count": 2}))
        entry = self.manager.import_model_dir(second, commit=False)
        self.assertEqual(len(entry["gguf_files"]), 2)
        second.write_bytes(gguf(**{"split.no": 0, "split.count": 2}))
        with self.assertRaises(ModelImportError):
            self.manager.import_model_dir(first)

    def test_user_link_and_saved_launch(self):
        links = self.root / "links"
        links.mkdir()
        alias = links / "my-model.gguf"
        try:
            alias.symlink_to(self.file)
        except OSError as exc:
            if os.name == "nt" and exc.winerror == 1314:
                self.skipTest("Windows account lacks symlink privilege")
            raise
        for source in (alias, links):
            entry = self.manager.import_model_dir(source, commit=False, model_id="nemochonk")
            self.assertEqual(entry["gguf_files"][0]["size"], self.file.stat().st_size)
            self.assertEqual(gui.MayaSetupWizard.scan_model_dir_once(source)["detected_families"], ("nemochonk",))
        staged = BootstrapRunner(self.paths)._stage_managed_config_payload(
            self.paths, resolve_catalog_model("nemochonk"), entry, quant_id="Maya-XS", backend="cpu", allow_cpu=True)
        self.manager.commit_staged_bootstrap_state(staged)
        self.assertTrue(launch._reverify_model_shards_on_reuse(staged["config_doc"], self.paths))
        cfg, doc, status = launch._load_saved_model_selection(self.paths)
        self.assertEqual((cfg, doc["model_path"]), ("nemochonk.json", str(alias)), status)
        self.file.write_bytes(gguf("qwen4exp"))
        self.assertFalse(launch._reverify_model_shards_on_reuse(staged["config_doc"], self.paths))

    def test_retired_ids_and_variants(self):
        for name in ("mm3", "ling", "qwen38", "glm53-744b", "ik2-small"):
            self.assertIn("v1.2.48", check_retired_model(name).format_message())
            with self.assertRaisesRegex(ValueError, "v1.2.48"):
                hf_models.plan_download(name)
        for arch, meta in (("glm53", {"glm53.block_count": 78}), ("inkling2", {"inkling2.block_count": 48})):
            self.file.write_bytes(gguf(arch, **meta))
            with self.assertRaisesRegex(ModelImportError, "v1.2.48"):
                self.manager.import_model_dir(self.file)

    def test_gui_modes_and_headless(self):
        wizard = gui.MayaSetupWizard(self.opts)
        state = wizard.init_wizard_state(self.pf)
        self.assertTrue(wizard.build_submit_options(state).download_weights)
        state["mode"] = "offline"
        self.assertFalse(wizard.build_submit_options(state).download_weights)
        state["mode"] = "online"
        wizard.set_model_dir(state, str(self.file), self.pf)
        opts = wizard.build_submit_options(state)
        self.assertFalse(opts.download_weights)
        self.assertEqual((opts.model_id, opts.quant_id), ("nemochonk", "Maya-XS"))
        with patch.object(gui, "run_headless_bootstrap") as fallback, patch.object(gui, "has_gui_display", return_value=False):
            gui.run_wizard(self.opts)
            fallback.assert_called_once()

    @unittest.skipUnless(gui.has_gui_display(), "Tk display unavailable")
    def test_live_tk_minimum_geometry_actions_and_picker(self):
        import tkinter as tk

        def descendants(root):
            for widget in root.winfo_children():
                yield widget
                yield from descendants(widget)

        def inspect(root):
            try:
                self.assertEqual(root.minsize(), (780, 620))
                self.assertEqual(root.pack_slaves()[0].winfo_name(), "actions")
                actions = root.nametowidget(".actions")
                self.assertEqual(actions.pack_info()["side"], "bottom")
                # A non-interactive Windows login can hide the first ShowWindow call.
                root.update()
                root.deiconify()
                root.update()
                root.geometry("780x620")
                root.update()
                buttons = actions.winfo_children()
                self.assertEqual(len(buttons), 3)
                for button in buttons:
                    self.assertTrue(button.winfo_ismapped(), (root.state(), root.geometry(), actions.winfo_geometry()))
                    self.assertLessEqual(button.winfo_rooty() + button.winfo_height(),
                                         root.winfo_rooty() + root.winfo_height())
                    self.assertLessEqual(button.winfo_rootx() + button.winfo_width(),
                                         root.winfo_rootx() + root.winfo_width())
                canvas = next(w for w in descendants(root) if isinstance(w, tk.Canvas))
                self.assertGreater(canvas.bbox("all")[3], canvas.winfo_height())
                canvas.event_generate("<MouseWheel>", delta=-120)
                self.assertGreater(canvas.yview()[0], 0)
                picker = next(w for w in descendants(root) if isinstance(w, tk.Button) and w.cget("text") == ".gguf")
                with patch("tkinter.filedialog.askopenfilename", return_value="") as dialog:
                    picker.invoke()
                    self.assertEqual(dialog.call_args.kwargs["filetypes"][0][1], "*.gguf")
            finally:
                root.destroy()

        original = tk.Tk

        def scaled():
            root = original()
            root.tk.call("tk", "scaling", 1.9)
            return root

        with patch.object(tk, "Tk", side_effect=scaled), patch.object(original, "mainloop", inspect), \
                patch.object(gui, "run_preflight", return_value=self.pf):
            gui.MayaSetupWizard(self.opts).run_tk()

    def test_catalog_pins_cover_all_active_quants(self):
        self.assertEqual(set(hf_models.CATALOG), {entry.model_id for entry in CATALOG})
        for entry in CATALOG:
            for quant in entry.quants:
                plan = hf_models.plan_download(entry.model_id, quant.quant_id, drafter=True)
                self.assertTrue(any(f.role == "vision" for f in plan.files))
                self.assertEqual(any(f.role == "drafter" for f in plan.files), entry.model_id != "nemochonk")
                for f in plan.files:
                    self.assertRegex(f.source[1], "^[a-f0-9]{40}$")
                    self.assertRegex(f.sha256, "^[a-f0-9]{64}$")
                    self.assertGreater(f.size, 0)
                    self.assertFalse(f.filename.endswith("_file"))
        xs = hf_models.plan_download("nemochonk", "Maya-XS")
        self.assertEqual((xs.files[0].filename, xs.files[0].size), (NEMO, 28444141024))
        self.assertEqual(xs.files[1].size, 3339266208)
        self.assertFalse(any(f.role == "drafter" for f in hf_models.plan_download("glm53").files))

    def fixture_plan(self):
        data = self.file.read_bytes()
        src = ("example/repo", "a" * 40)
        asset = hf_models.Asset(src, "Maya-XS/" + NEMO, len(data), hashlib.sha256(data).hexdigest(), "weight")
        return hf_models.ModelPlan("nemochonk", "Maya-XS", (asset,)), data

    def test_resume_retry_progress_and_promotion(self):
        plan, data = self.fixture_plan()
        folder = self.paths.models_dir / plan.model / plan.quant
        folder.mkdir(parents=True)
        part = folder / (NEMO + ".part")
        part.write_bytes(data[:7])
        ranges = []
        events = []

        def transfer(url, *, headers, **kwargs):
            self.assertIn("huggingface.co/example/repo/resolve/" + "a" * 40, url)
            ranges.append(headers["Range"])
            return Response(data, int(headers["Range"][6:-1]), truncate=len(ranges) == 1), url

        with patch.object(downloader, "open_url_with_redirects", side_effect=transfer), \
                patch.object(downloader, "_interruptible_sleep"):
            result = hf_models.download_model(plan, self.paths.models_dir, progress=lambda *args: events.append(args))
            hf_models.download_model(plan, self.paths.models_dir)
        self.assertEqual(ranges, ["bytes=7-", "bytes=16-"])
        self.assertEqual(events[-1][:2], (len(data), len(data)))
        self.assertEqual((result.directory / NEMO).read_bytes(), data)
        self.assertFalse(part.exists())

    def test_bootstrap_signed_inventory_local_and_download(self):
        plan, data = self.fixture_plan()
        info = {"release_key": "test", "meta_sha256": "a", "inventory_sha256": "b", "version": "2.0.0",
                "packs": ["cuda12"], "modules": {"nemochonk": "2.0.0"}}
        runner = BootstrapRunner(self.paths)
        for downloading in (False, True):
            opts = BootstrapOptions(paths=self.paths, model_id="nemochonk", backend="cuda", probe_binary=False,
                                    production=False, context_tokens=8192, download_weights=downloading,
                                    model_dir=None if downloading else self.file, quant_id="Maya-XS")
            with self.subTest(downloading=downloading), \
                    patch.object(runner, "_build_manager", return_value=self.manager), \
                    patch.object(self.manager, "_snapshot_active_generation", return_value=("test", "a", "b")), \
                    patch.object(self.manager, "verify_active_release", return_value=info), \
                    patch("maya_app.install.bootstrap.run_preflight", return_value=self.pf), \
                    patch.object(hf_models, "plan_download", return_value=plan), \
                    patch.object(downloader, "open_url_with_redirects", return_value=(Response(data), "url")) as get:
                result = runner.run(opts)
                self.assertTrue(result.ok, result.error)
                self.assertEqual(get.call_count, int(downloading))
                cfg = json.loads(result.managed_config_path.read_bytes())
                self.assertEqual(cfg["settings"]["ctx_max"], 8192)
                self.assertEqual(bool(cfg.get("verified_revisions")), downloading)
                self.assertTrue(launch._reverify_model_shards_on_reuse(cfg, self.paths))

    def test_2492_confirmed_reuse_commits_without_discovery_or_network(self):
        runner = BootstrapRunner(self.paths)
        info = {"release_key": "test", "meta_sha256": "a", "inventory_sha256": "b", "version": "2.0.1",
                "packs": ["cuda12"], "modules": {"nemochonk": "2.0.1"}}
        opts = replace(self.opts, model_id="nemochonk", backend="cuda", probe_binary=False,
                       context_tokens=8192, model_dir=self.file, quant_id="Maya-XS")
        with patch.object(runner, "_build_manager", return_value=self.manager), \
                patch.object(self.manager, "_snapshot_active_generation", return_value=("test", "a", "b")), \
                patch.object(self.manager, "verify_active_release", return_value=info), \
                patch("maya_app.install.bootstrap.run_preflight", return_value=self.pf), \
                patch("socket.socket.connect", side_effect=AssertionError("network access")) as connect, \
                patch.object(downloader, "open_url_with_redirects", side_effect=AssertionError("HTTP")) as get:
            first = runner.run(opts)
            self.assertTrue(first.ok, first.error)
            config = first.managed_config_path
            before = config.read_bytes()
            selected = self.paths.config_dir / "selected_model.json"
            selected.unlink()
            digest = hashlib.sha256(before).hexdigest()
            reuse = replace(opts, model_dir=None, context_tokens=32768, discover_official_if_unset=True,
                            confirmed_saved_config=("nemochonk", digest, "Maya-XS"))
            for bad in (replace(reuse, version="9.9.9"),
                        replace(reuse, confirmed_saved_config=("nemochonk", "0" * 64, "Maya-XS"))):
                failed = runner.run(bad)
                self.assertFalse(failed.ok)
                self.assertEqual(before, config.read_bytes())
                self.assertFalse(selected.exists())
            with patch.object(self.manager, "commit_staged_bootstrap_state",
                              wraps=self.manager.commit_staged_bootstrap_state) as commit:
                result = runner.run(reuse)
                self.assertTrue(result.ok, result.error)
                self.assertEqual(result.mode, "reuse")
                self.assertEqual(commit.call_count, 1)
                self.assertEqual(commit.call_args.kwargs["expected_active_snapshot"], ("test", "a", "b"))
            self.assertEqual(result.managed_config_path, config)
            self.assertEqual(json.loads(config.read_bytes())["settings"]["ctx_max"], 32768)
            self.assertIn("nemochonk", selected.read_text())
            digest = hashlib.sha256(config.read_bytes()).hexdigest()
            changed = replace(reuse, confirmed_saved_config=("nemochonk", digest, "Maya-XS"), gpus=(1, 0),
                              model_settings={"parallel": 2, "kv": "q8", "ram_gb": "8.5", "ablate_default": "off"})
            self.assertTrue(runner.run(changed).ok)
            updated = json.loads(config.read_bytes())
            self.assertEqual(updated["gpus"], [1, 0])
            self.assertEqual(updated["settings"], {"ctx_max": 32768, **changed.model_settings})
            get.assert_not_called()
            connect.assert_not_called()

    def test_2498_bind_all_usable_devices_for_selected_vendor(self):
        output = "cpu\ncuda13\n  cuda:3 A\n  cuda:1 B\n  cuda:0 C\n  cuda:2 D\n  cuda:1 B\nhip-rocm7\n  hip:5 E"
        for selected, expected in ((None, [0, 1, 2, 3]), ([3, 1], [3, 1])):
            cfg = {"backend": "cuda", "gpus": selected}
            bind_probed_devices(cfg, ["cuda13", "hip-rocm7"], output)
            self.assertEqual(cfg["gpus"], expected)
        cfg = {"backend": "auto"}
        bind_probed_devices(cfg, ["cuda13"], "cpu\ncuda13\n  cuda:3 A\n  cuda:7 B")
        self.assertEqual(cfg, {"backend": "cuda", "gpus": [3, 7]})
        cfg = {"backend": "sycl", "model_id": "ik2"}
        bind_probed_devices(cfg, ["sycl"], "cpu\nsycl\n  sycl:0 A\n  sycl:1 B")
        self.assertEqual(cfg["gpus"], [0])

    def test_2497_recognize_deepseek_but_reject_unbound_exl3_before_activation(self):
        repo = self.root / "legacy"
        repo.mkdir()
        folder = self.root / "exl3"
        folder.mkdir()
        shard = folder / "model.safetensors"
        hdr = json.dumps({"w": {"dtype": "F16", "shape": [1], "data_offsets": [0, 2]}}).encode()
        shard.write_bytes(struct.pack("<Q", len(hdr)) + hdr + bytes(2))
        (folder / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {"w": shard.name}}))
        legacy = repo / "maya-1214.json"
        engram = repo / "engram.bin"
        legacy.write_text(json.dumps({"installer": {"family": "ds4"}, "model_dir": str(folder),
                                      "backend": "cuda", "args": ["--engram-table", str(engram),
                                      "--ablate-default", "off"], "ablate": {"default": "on"}}))
        self.paths.ensure_dirs()
        saved = self.paths.managed_configs_dir / "nemochonk.json"
        config_store.save_config(saved, {"model_id": "nemochonk", "backend": "cuda", "gpus": [0],
                                         "model_path": str(self.file)})
        selected = self.paths.config_dir / "selected_model.json"
        selected.write_text(json.dumps({"schema": 1, "model_id": "nemochonk", "config_file": saved.name}))
        before = (selected.read_bytes(), saved.read_bytes(), legacy.read_bytes())
        for arch in ("deepseek_v41", "deepseek_v41_text"):
            (folder / "config.json").write_text(json.dumps({
                "model_type": arch, "quantization_config": {"quant_method": "exl3"},
            }))
            self.assertEqual(registry.validate_model_variant(architecture=arch), "ds4")
            self.assertEqual(registry.inspect_safetensors_identity(folder)["architecture"], arch)
            for path in (folder, shard):
                with self.assertRaisesRegex(registry.RegistryError, "contradictory"):
                    registry.validate_model_variant(file_path=path, architecture="hy4")
                with self.assertRaisesRegex(registry.DeepSeekEXL3Error, "Engram.*drafter.*vision.*GGUF"):
                    registry.validate_model_variant(file_path=path, require_positive_evidence=True)
            with self.assertRaisesRegex(ModelImportError, "Engram"):
                self.manager.import_model_dir(folder)
            result = legacy_upgrade.import_legacy_repo(repo, self.paths, active_config=legacy)
            self.assertTrue(result.active_config_failed)
            self.assertIn("Engram", result.skipped_configs[0]["reason"])
            self.assertFalse(result.selected_written)
            self.assertFalse(legacy_upgrade.read_blocked_selection(self.paths))
            self.assertFalse(legacy_upgrade.read_in_progress_migration_plan(self.paths))
            self.assertEqual((selected.read_bytes(), saved.read_bytes(), legacy.read_bytes()), before)
            self.assertFalse(self.paths.library_file.exists())
            engram.write_bytes(b"presence alone is insufficient")
        (folder / "model-00047-of-00048.safetensors").write_bytes(shard.read_bytes())
        self.assertIsNone(registry.inspect_safetensors_identity(folder))
        with self.assertRaisesRegex(ModelImportError, "Engram"):
            self.manager.import_model_dir(folder)
        result = legacy_upgrade.import_legacy_repo(repo, self.paths, active_config=legacy)
        self.assertTrue(result.active_config_failed)
        self.assertIn("Engram", result.skipped_configs[0]["reason"])
        self.assertFalse(legacy_upgrade.read_blocked_selection(self.paths))
        self.assertEqual(selected.read_bytes(), before[0])
        selected.unlink()
        result = legacy_upgrade.import_legacy_repo(repo, self.paths, active_config=legacy)
        self.assertTrue(result.active_config_failed)
        self.assertIn("Engram", legacy_upgrade.read_blocked_selection(self.paths)["message"])
        self.assertFalse(selected.exists())

    def test_2494_legacy_direction_precedence_and_helium_repro(self):
        raw = {"model": "glm53", "model_path": "/tmp/glm53.gguf", "ctx_max": 32768,
               "ablate": {"path": "/tmp/dir.bin", "layer": 12, "scale": 1.0, "default": "on"}}
        for record, expected in (
            (raw["ablate"], ("/tmp/dir.bin", "on")),
            ({"file": "chosen", "path": "unused", "default": False}, ("chosen", "off")),
            ({"model": "GLM-5.3-Flash"}, ("fallback", "on")),
        ):
            with self.subTest(record=record):
                doc = dict(raw, ablate=record)
                if record is not raw["ablate"]:
                    doc["args"] = ["--ablate=fallback", "--ablate-default", "on"]
                cfg = config_store.migrate_legacy_config(doc, model_id="glm53").config
                self.assertEqual((cfg["settings"]["ablate"], cfg["settings"]["ablate_default"]), expected)
                self.assertEqual(cfg["args"], [])
                self.assertEqual(cfg["settings"]["ctx_max"], 32768)
        explicit = dict(raw, settings={"ablate": "manual", "ablate_default": "off"})
        cfg = config_store.migrate_legacy_config(explicit, model_id="glm53").config
        self.assertEqual(cfg["settings"]["ablate"], "manual")
        self.assertEqual(cfg["settings"]["ablate_default"], "off")
        with self.assertRaises(config_store.ConfigStoreError):
            config_store.migrate_legacy_config(dict(raw, settings={"ablate": {}}), model_id="glm53")

    def test_2494_import_hy41_and_glm53_v1_records(self):
        repo = self.root / "v1"
        repo.mkdir()
        for mid, label, arch, meta in (
            ("hy4", "Hy4.1-Flash", "hy4", {}),
            ("glm53", "GLM-5.3-Flash", "glm53",
             {"glm53.block_count": 45, "glm53.embedding_length": 4096, "glm53.expert_count": 288}),
        ):
            weight = self.weights / f"{label}-Maya-XS.gguf"
            weight.write_bytes(gguf(arch, **{"general.name": label, **meta}))
            direction = repo / f"{label}-refusal.gguf"
            direction.write_bytes(b"direction")
            record = {"file": direction.name, "model": label, "fitted_on": "Maya-XS"}
            if mid == "hy4":
                record["default"] = True
            raw = {"exe": "build/maya",
                   "backend": "cuda", "gpu": [0], "port": 18451, "host": "127.0.0.1",
                   "args": ["--model", str(weight), "--ctx", "32768", "--ablate", str(direction),
                            "--ablate-default", "off"],
                   "installer": {"family": mid, "gguf": str(weight), "ablate": "loaded"}, "ablate": record}
            (repo / f"maya-{mid}.json").write_text(json.dumps(raw), encoding="utf-8")
        original = {p: p.read_bytes() for p in repo.iterdir()}
        result = legacy_upgrade.import_legacy_repo(repo, self.paths)
        self.assertEqual(result.imported_count, 2, result.skipped_configs)
        self.assertEqual({p: p.read_bytes() for p in repo.iterdir()}, original)
        for mid, label, default in (("hy4", "Hy4.1-Flash", "on"), ("glm53", "GLM-5.3-Flash", "off")):
            doc = config_store.read_config(self.paths.managed_configs_dir / f"{mid}.json").config
            self.assertEqual(doc["settings"]["ablate"], str(repo / f"{label}-refusal.gguf"))
            self.assertEqual(doc["settings"]["ablate_default"], default)
            opts = {}
            args = cli._merge_saved_config_into_opts(opts, doc)
            cmd = cli.build_engine_command(Path("maya-core"), opts, extra_engine_args=args)
            self.assertEqual(cmd.count("--ablate"), 1)
            self.assertEqual(cmd.count("--ablate-default"), 1)
            self.assertEqual(cmd[cmd.index("--ablate-default") + 1], default)

    def test_2493_file_scoped_shards_ignore_only_unrelated_groups(self):
        first = self.weights / "Chosen-00001-of-00002.gguf"
        second = self.weights / "Chosen-00002-of-00002.gguf"
        for i, shard in enumerate((first, second)):
            shard.write_bytes(gguf(**{"split.count": 2, "split.no": i}))
        (self.weights / "Chosen-00001-of-00003.gguf").write_bytes(gguf())
        (self.weights / "Other-00001-of-00002.gguf").write_bytes(gguf())
        imported = self.manager.import_model_dir(first, commit=False)
        self.assertEqual({r["path"] for r in imported["gguf_files"]}, {first.name, second.name})
        with self.assertRaises(ModelImportError):
            self.manager.import_model_dir(self.weights, commit=False)
        duplicate = second.with_suffix(".gguf_file")
        duplicate.write_bytes(second.read_bytes())
        with self.assertRaises(ModelImportError):
            self.manager.import_model_dir(first, commit=False)
        duplicate.unlink()
        second.unlink()
        with self.assertRaises(ModelImportError):
            self.manager.import_model_dir(first, commit=False)

    def test_2493_hy4_pair_retains_directory_checks(self):
        self.file.unlink()
        first = self.weights / "Hy4.1-Flash-Maya-XS-8GB-00001-of-00002.gguf"
        engram = self.weights / "Hy4.1-Flash-engram-00002-of-00002.gguf"
        for path in (first, engram):
            path.write_bytes(gguf("hy4"))
        self.manager.import_model_dir(first, model_id="hy4", commit=False)
        (self.weights / "Other-00001-of-00003.gguf").write_bytes(gguf("hy4"))
        with self.assertRaises(ModelImportError):
            self.manager.import_model_dir(first, model_id="hy4", commit=False)

    def test_cancel_disk_space_and_hash_failure(self):
        plan, data = self.fixture_plan()
        ctrl = downloader.DownloadCancelController()
        ctrl.cancel()
        with self.assertRaises(downloader.DownloadCancelledError):
            hf_models.download_model(plan, self.paths.models_dir, controller=ctrl)
        with patch("shutil.disk_usage", return_value=SimpleNamespace(free=1)), \
                self.assertRaisesRegex(downloader.DownloadError, "disk space"):
            hf_models.download_model(plan, self.paths.models_dir)
        with patch.object(downloader, "open_url_with_redirects", return_value=(Response(bytes(len(data))), "url")), \
                self.assertRaises(downloader.DownloadIntegrityError):
            hf_models.download_model(plan, self.paths.models_dir)
        self.assertFalse((self.paths.models_dir / plan.model / plan.quant / NEMO).exists())

    def test_api_download_auth_status_and_registration(self):
        plan, data = self.fixture_plan()
        engine = SimpleNamespace(model_id="nemochonk", is_running=True, max_context=32768, parallel=1,
                                 info={"model": "nemochonk"}, health=lambda: {"running": True})
        server = create_server(engine, port=0, model_id="nemochonk", production=False, data_dir=self.paths.data_dir,
                               models_dir=self.paths.models_dir, configs_dir=self.paths.managed_configs_dir)
        headers = {"Content-Type": "application/json", "X-Maya-Requested-With": "MayaUI"}

        def request(method, route, body=None):
            conn = http.client.HTTPConnection("127.0.0.1", server.bound_port, timeout=8)
            try:
                conn.request(method, route, json.dumps(body) if body is not None else None, headers)
                resp = conn.getresponse()
                return resp.status, json.loads(resp.read())
            finally:
                conn.close()

        with server, patch.object(hf_models, "plan_download", return_value=plan) as select, \
                patch.object(downloader, "open_url_with_redirects", return_value=(Response(data), "url")):
            route = "/api/models/download"
            body = {"model_id": "nemochonk", "quant_id": "Maya-XS"}
            self.assertEqual(request("POST", route, body)[0], 403)
            _, session = request("POST", "/api/session", {})
            headers.update({"X-Maya-Session": session["session_token"], "X-Maya-CSRF": session["csrf_token"],
                            "Origin": f"http://127.0.0.1:{server.bound_port}", "Sec-Fetch-Site": "same-origin"})
            status, job = request("POST", route, body)
            self.assertEqual(status, 200, job)
            select.assert_called_once_with("nemochonk", "Maya-XS", vision=True, drafter=None)
            server.pull_manager._worker.join(8)
            _, state = request("GET", route + "/status")
            self.assertEqual(state["status"], "done", state)
            self.assertEqual(state["bytes_done"], len(data))
            self.assertEqual(request("GET", "/api/pull/status")[1], state)
            self.assertNotIn(str(self.root), str(state))
            self.assertTrue((self.paths.managed_configs_dir / state["file"]).is_file())
            self.assertFalse((self.paths.config_dir / "selected_model.json").exists())

    def test_cancel_excludes_overlapping_jobs(self):
        release = threading.Event()
        manager = PullManager(starter=lambda *_: release.wait(3) and {})
        manager.start("nemochonk", "Maya-XS")
        try:
            self.assertTrue(manager.cancel()["cancelled"])
            with self.assertRaisesRegex(ValueError, "already"):
                manager.start("nemochonk")
        finally:
            release.set()
            manager._worker.join(4)
        self.assertEqual(manager.status()["status"], "cancelled")


if __name__ == "__main__":
    unittest.main()
