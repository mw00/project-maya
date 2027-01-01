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
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from maya_app import cli, launch, tui_setup
from maya_app.install import downloader, gui, hf_models
from maya_app.install.bootstrap import BootstrapOptions, BootstrapResult, BootstrapRunner, SystemPreflight
from maya_app.install.catalog import CATALOG, check_retired_model, resolve_catalog_model
from maya_app.install.manager import InstallManager, ModelImportError
from maya_app.paths import resolve_paths
from maya_app.serve.http_server import create_server
from maya_app.serve.web_api import PullManager


NEMO = "NemoChonk-Nano-95B-A7B-Preview-Maya-XS-IQ2_XXS.gguf"


def gguf(arch="nemochonk", **meta):
    def string(s):
        value = s.encode()
        return struct.pack("<Q", len(value)) + value

    data = {"general.architecture": arch, "general.name": "Test", **meta}
    body = b"GGUF" + struct.pack("<IQQ", 3, 0, len(data))
    for key, value in data.items():
        body += string(key)
        if isinstance(value, str):
            body += struct.pack("<I", 8) + string(value)
        else:
            body += struct.pack("<II", 4, value)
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
        for answers, download in [
            (["3", "1", str(self.file), "8192", "1", "y"], False),
            (["3", "2", "1", "y", "8192", "1", "y"], True),
        ]:
            with self.subTest(download=download), patch("builtins.input", side_effect=answers), \
                    patch.object(tui_setup, "run_preflight", return_value=self.pf), \
                    patch.object(InstallManager, "_detect_gpu_vendors", return_value={"cuda"}), \
                    patch.object(BootstrapRunner, "run", return_value=BootstrapResult(
                        ok=True, mode="test", data_dir=self.paths.data_dir)) as install, \
                    patch.object(launch, "run_launch", return_value=SimpleNamespace(ok=True)) as start, \
                    redirect_stdout(io.StringIO()):
                self.assertEqual(tui_setup.run_setup(self.opts), 0)
                opts = install.call_args.args[0]
                self.assertEqual((opts.model_id, opts.quant_id, opts.context_tokens), ("nemochonk", "Maya-XS", 8192))
                self.assertEqual(opts.download_weights, download)
                self.assertTrue(opts.index_url)
                self.assertEqual(opts.model_dir, None if download else self.file)
                self.assertEqual(start.call_args.kwargs["backend"], "cuda")

    def test_tui_cancel_before_install(self):
        with patch.object(tui_setup, "run_preflight", return_value=self.pf), \
                patch.object(InstallManager, "_detect_gpu_vendors", return_value=set()), \
                patch("builtins.input", return_value="q"), patch.object(BootstrapRunner, "run") as run:
            self.assertEqual(tui_setup.run_setup(self.opts), 130)
            run.assert_not_called()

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
