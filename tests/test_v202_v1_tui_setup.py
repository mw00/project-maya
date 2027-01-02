# SPDX-License-Identifier: MIT
# Spec: docs/maya-core/spec/packs.md
"""Drive the real terminal and authenticated loopback controller without a GPU or downloads."""

import http.client
import io
import json
import subprocess
import os
import socket
import sys
import tempfile
import threading
import time
import unittest
from contextlib import redirect_stdout, redirect_stderr
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from maya_app import __version__, cli, config_store, launch, tui_setup
from maya_app.install.bootstrap import BootstrapOptions, BootstrapResult, BootstrapRunner, ProgressMessage, SystemPreflight
from maya_app.install.catalog import CATALOG
from maya_app.install.manager import InstallManager
from maya_app.paths import resolve_paths
from maya_app.serve.engine_process import EngineProcess
from maya_app.serve.http_server import create_server
from maya_app.tui import setup_flow
from maya_app.tui.bridge import Bridge

try:
    from rich.console import Console
    from maya_app.tui import app as screen, dash, look
except ModuleNotFoundError as exc:
    if exc.name not in ("textual", "rich"):
        raise
    screen = None


class Routes(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.paths = resolve_paths(data_dir=Path(temp.name).resolve(), env={})

    def test_source_and_installed_commands(self):
        with patch.object(tui_setup, "interactive", return_value=True), \
                patch.object(tui_setup, "run_setup", return_value=0) as tui:
            for main in (cli.main, launch.main):
                self.assertEqual(main([], paths=self.paths), 0)
                self.assertFalse(tui.call_args.kwargs["configured"])
            self.paths.active_release_file.parent.mkdir(parents=True, exist_ok=True)
            self.paths.active_release_file.touch()
            self.paths.managed_configs_dir.mkdir(parents=True, exist_ok=True)
            (self.paths.managed_configs_dir / "glm53.json").touch()
            for main in (cli.main, launch.main):
                for args in ([], ["launch"], ["--plain"], ["setup"], ["wizard"], ["--setup"], ["--plain", "--setup"]):
                    with self.subTest(main=main, args=args):
                        tui.reset_mock()
                        self.assertEqual(main(args, paths=self.paths), 0)
                        tui.assert_called_once()
                        self.assertEqual(tui.call_args.kwargs.get("configured", False),
                                         args in ([], ["launch"], ["--plain"]))
                        self.assertEqual(tui.call_args.kwargs["plain"], "--plain" in args)

    def test_setup_and_launch_flags_help_and_errors(self):
        base = [sys.executable, "-X", "utf8", str(Path(__file__).resolve().parents[1] / "maya.py"),
                "--data-dir", str(self.paths.data_dir)]
        flags = ["--gpus", "0,1", "--port", "19444", "--host", "0.0.0.0", "--max-context", "1048576",
                 "--no-browser", "--yes", "--ablation", "on", "--parallel", "3", "--kv", "q8",
                 "--vram-reserve-mib", "256,512", "--models-dir", str(self.paths.data_dir / "custom"),
                 "--download-model", "--model", "glm53"]
        for prefix in ([], ["--setup"], ["launch"]):
            help_text = subprocess.check_output([*base, *prefix, "--help"], text=True)
            for opt in [*flags, "--check", "--context"]:
                if opt.startswith("--"):
                    self.assertIn(opt, help_text)
        for prefix in ([], ["--setup"], ["launch"], ["--yes"], ["--plan"], ["--probe"], ["serve"]):
            bad = subprocess.run([*base, *prefix, "--not-a-real-flag"], capture_output=True, text=True, timeout=10)
            self.assertEqual(bad.returncode, 2, bad)
            self.assertNotIn("Traceback", bad.stderr)
        dry = subprocess.check_output([*base, "--setup", "--dry-run", *flags], text=True)
        plan = json.loads(dry)
        self.assertEqual((plan["gpus"], plan["host"], plan["port"]), ([0, 1], "0.0.0.0", 19444))
        self.assertEqual(plan["context_tokens"], 1048576)
        self.assertEqual(plan["models_dir"], str(self.paths.data_dir / "custom"))
        self.assertFalse(plan["open_browser"])
        self.assertTrue(plan["download_weights"])
        self.assertEqual(plan["settings"], {"kv": "q8", "parallel": 3, "ablate_default": "on",
                                            "vram_reserve_mib": "256,512"})
        self.assertFalse(self.paths.data_dir.joinpath("custom").exists())
        with patch.object(tui_setup, "interactive", return_value=True), \
                patch.object(launch, "run_wizard", return_value=BootstrapResult(
                    ok=True, mode="test", data_dir=self.paths.data_dir)) as wizard, \
                patch.object(launch, "run_launch", return_value=launch.LaunchOutcome(ok=True, action="test")) as start:
            self.assertEqual(cli.main(["--yes", "--setup", *flags], paths=self.paths), 0)
            self.assertTrue(wizard.call_args.kwargs["headless"])
            opts = wizard.call_args.args[0]
            self.assertEqual(opts.model_settings, plan["settings"])
            self.assertEqual(opts.context_tokens, 1048576)
            self.assertEqual(opts.gpus, (0, 1))
            self.assertTrue(opts.download_weights)
            self.assertEqual(cli.main(["launch", *flags], paths=self.paths), 0)
            self.assertFalse(start.call_args.kwargs["open_browser"])
            self.assertEqual(start.call_args.kwargs["model_settings"], dict(plan["settings"], ctx_max=1048576))
            self.assertEqual(start.call_args.kwargs["gpus"], (0, 1))

    def test_explicit_settings_override_only_matching_saved_flags(self):
        doc = {"settings": {"parallel": 2, "ram_gb": "10", "extra_args": ["--kv=q8", "--prefill=64"]},
               "args": ["--parallel", "2", "--kv=f16", "--ablate-default=off", "--ram-gb", "10",
                        "--ablate", "direction.bin", "--threads=2", "--threads=4"]}
        config_store.apply_setup_settings(doc, dict(parallel=1, kv="auto", ablate_default="on", ram_gb=None))
        opts = {}
        args = cli._merge_saved_config_into_opts(opts, doc)
        self.assertEqual(args, ["--ablate", "direction.bin", "--threads=2", "--threads=4"])
        self.assertEqual(opts, dict(parallel=1, kv="auto", ablate_default="on", extra_args=["--prefill=64"]))
        with self.assertRaises(config_store.ConfigStoreError):
            config_store.apply_setup_settings({"args": ["--kv", "--mcp-config"]}, {"kv": "q8"})

    def test_check_and_invalid_flags_never_install_or_launch(self):
        with patch.object(BootstrapRunner, "run", side_effect=AssertionError("install")), \
                patch.object(launch, "run_launch", side_effect=AssertionError("launch")), \
                redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            for main in (cli.main, launch.main):
                for prefix in (["--setup"], ["launch"]):
                    self.assertEqual(main([*prefix, "--check", "--context", "65536"], paths=self.paths), 0)
                    for args in (["--port", "0"], ["--host", "bad"], ["--context", "1048577"],
                                 ["--cpu", "--gpus", "1"], ["--gpus", "1,,2"], ["--parallel", "9"],
                                 ["--kv", "bad"], ["--ram-gb", "-1"], ["--vram-reserve-mib", "1_0"],
                                 ["--ablation", "maybe"], ["--gpus-extra", "2"]):
                        self.assertEqual(main([*prefix, *args], paths=self.paths), 2, args)

    def test_companion_prompts_follow_catalog_and_preserve_defaults(self):
        for entry in CATALOG:
            with self.subTest(model=entry.model_id):
                prompts = []
                def answer(prompt):
                    prompts.append(prompt)
                    return ""
                with patch("builtins.input", side_effect=answer), redirect_stdout(io.StringIO()), \
                        patch.object(InstallManager, "_detect_gpu_adapters", return_value=["cuda"]):
                    opts = tui_setup.select_options(BootstrapOptions(
                        paths=self.paths, model_id=entry.model_id, download_weights=True,
                        quant_id=entry.quants[0].quant_id, backend="cuda", context_tokens=32768))
                self.assertEqual(opts.include_vision, entry.supports_vision)
                expected = {"glm53": "DFlash2", "hy4": "DFly2", "ds4": "DSpark", "ik2": "DSpark"}
                if entry.model_id in expected:
                    self.assertIn(expected[entry.model_id], " ".join(prompts))
                    self.assertEqual(opts.include_drafter, entry.model_id != "glm53")
                self.assertFalse(any("GPU indices" in q for q in prompts))
        entry = replace(CATALOG[2], supports_vision=False)
        with patch.object(tui_setup, "resolve_catalog_model", return_value=entry), \
                patch.object(InstallManager, "_detect_gpu_adapters", return_value=[]), \
                patch("builtins.input", return_value="") as read, redirect_stdout(io.StringIO()):
            opts = tui_setup.select_options(BootstrapOptions(
                paths=self.paths, model_id=entry.model_id, download_weights=True,
                quant_id=entry.quants[0].quant_id, backend="cpu", allow_cpu=True, context_tokens=32768))
            self.assertFalse(opts.include_vision)
            self.assertNotIn("Include vision files?", str(read.call_args_list))

    def test_2498_fresh_four_gpu_default_and_saved_choices(self):
        opts = BootstrapOptions(paths=self.paths, model_id="ds4", backend="cuda", download_weights=True,
                                context_tokens=32768, include_drafter=False, include_vision=False)
        with patch.object(InstallManager, "_detect_gpu_adapters", return_value=["cuda"] * 4 + ["hip"]), \
                patch("builtins.input", return_value=""), redirect_stdout(io.StringIO()):
            self.assertEqual(tui_setup.select_options(opts).gpus, (0, 1, 2, 3))
        for saved in ([2], [3, 1], [0, 1, 2, 3]):
            result = tui_setup._select_gpus(4, lambda _, choices, default: choices[default][0],
                                            None, None, saved)
            self.assertEqual(result, tuple(saved))

    def test_gpu_and_advanced_choices_reach_worker_and_launch(self):
        direction = self.paths.data_dir / "direction.gguf"
        direction.touch()
        opts = BootstrapOptions(paths=self.paths, model_id="glm53", quant_id="Maya-S", backend="cuda",
                                download_weights=True, context_tokens=65536)
        answers = ["n", "y", "4", "2", "1,0", "y", "70000", "19191", "2", "q8", "3", "8.5", "2",
                   str(direction), ""]
        with patch.object(InstallManager, "_detect_gpu_adapters", return_value=["cuda", "cuda"]), \
                patch("builtins.input", side_effect=answers), redirect_stdout(io.StringIO()), \
                patch.object(BootstrapRunner, "run", return_value=BootstrapResult(
                    ok=True, mode="test", data_dir=self.paths.data_dir)) as install, \
                patch.object(launch, "run_launch", return_value=SimpleNamespace(ok=True)) as start:
            self.assertEqual(setup_flow.run_flow(opts, None, False, {"open_browser": False}), 0)
        selected = install.call_args.args[0]
        self.assertEqual(selected.gpus, (1, 0))
        self.assertFalse(selected.include_vision)
        self.assertTrue(selected.include_drafter)
        expected = dict(kv="q8", parallel=3, ram_gb="8.5", ablate_default="on", ablate=str(direction))
        self.assertEqual(selected.model_settings, expected)
        args = start.call_args.kwargs
        self.assertEqual((args["host"], args["port"], args["open_browser"]), ("0.0.0.0", 19191, False))
        self.assertEqual(args["gpus"], (1, 0))
        self.assertEqual(args["model_settings"], dict(expected, ctx_max=65536))
        command = cli.build_engine_command(Path("maya-core"), args["model_settings"])
        self.assertEqual(command[command.index("--ram-gb") + 1], "8.5")

    def test_plain_dumb_or_pipe_skips_textual(self):
        with patch.object(setup_flow, "run_flow", return_value=0) as flow:
            for tty, term, plain in [(False, "xterm", False), (True, "dumb", False), (True, "xterm", True)]:
                with patch.object(tui_setup, "interactive", return_value=tty), patch.dict(os.environ, TERM=term):
                    opts = BootstrapOptions(paths=self.paths)
                    self.assertEqual(tui_setup.run_setup(opts, plain=plain), 0)
                    flow.assert_called_with(opts, None, False, None)


@unittest.skipIf(screen is None, "Offline Textual wheels required")
class Pilot(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.paths = resolve_paths(data_dir=Path(temp.name).resolve(), env={})
        self.opts = BootstrapOptions(paths=self.paths, production=False)
        self.bridge = Bridge(self.paths.data_dir / "maya-setup.log")
        self.addCleanup(self.bridge.log.close)
        self.addCleanup(self.bridge.stop)

    async def until(self, pilot, check):
        deadline = time.monotonic() + 15
        while not check():
            self.assertIsNone(self.app.return_value)
            self.assertLess(time.monotonic(), deadline, (self.app.pending, list(self.bridge.entries)[-4:]))
            await pilot.pause(0.04)

    async def capture(self, pilot, name):
        folder = os.environ.get("MAYA_TUI_SCREENSHOTS")
        if folder:
            Path(folder).mkdir(parents=True, exist_ok=True)
            await pilot.pause(0.3)
            self.app.save_screenshot(name + ".svg", path=folder)

    async def test_early_log_header_input_hints_and_escape(self):
        from maya_app.tui.bridge import Back

        def body():
            self.bridge.events.put(("live", "ready: http://127.0.0.1:19762/"))
            try:
                self.bridge.input("File")
            except Back:
                return "back"

        self.app = screen.SetupApp(self.bridge, body, __version__, "maya", None)
        async with self.app.run_test(size=(132, 40)) as pilot:
            await self.until(pilot, lambda: self.app.pending)
            self.assertIsNone(self.app.serving)
            self.assertEqual(len(self.app.served), 1)
            self.assertEqual(screen.SetupApp.TITLE, "MayaEngine")
            self.assertIn("MayaEngine v" + __version__, look.header(__version__).plain)
            self.assertEqual(self.app.query_one("#main")._border_subtitle.plain,
                             "[Enter→ Confirm] [Esc→ Back] [Ctrl+C→ Stop]")
            self.assertEqual(self.app.query_one(dash.Dashboard).vertical_scrollbar.renderer.VERTICAL_BARS, [" "])
            await pilot.press("escape")
            await self.until(pilot, lambda: self.app.return_value)
        self.assertEqual(self.app.return_value, ("done", "back"))
        self.assertTrue(self.bridge.log.closed)
        self.assertEqual(dash.ctxfmt(1048576), "1M")
        state = dict(model="GLM", state="ready", context=1048576, since=time.monotonic(), speed=None,
                     api="", dashboard="")
        self.assertIn("1M context", look.serving_card(state, "").plain)

    async def test_local_path_input(self):
        self.app = screen.SetupApp(self.bridge, lambda: self.bridge.input("GGUF file or folder"),
                                   __version__, "maya", None)
        async with self.app.run_test() as pilot:
            await self.until(pilot, lambda: self.app.pending)
            await pilot.press(*"gpu1.gguf", "enter")
            await self.until(pilot, lambda: self.app.return_value)
        self.assertEqual(self.app.return_value, ("done", "gpu1.gguf"))

    def test_six_models_and_loopback_only(self):
        self.assertEqual({m.model_id for m in CATALOG}, {"qwen4moe", "ik2", "nemochonk", "glm53", "ds4", "hy4"})
        for model in CATALOG:
            self.assertEqual(model.max_context, 1_048_576)
            engine = dict(engine_kind=model.model_id, backend="cuda", experts=120, vram_slots=80, ram_slots=20)
            console = Console(width=80, color_system=None)
            with console.capture() as capture:
                console.print(dash.tiers({"engine": engine}, 55))
            self.assertIn("VRAM", capture.get())
        for url in ("http://example.org:4567", "https://127.0.0.1:4567", "http://127.0.0.1:3333"):
            with self.assertRaises(ValueError):
                dash.MetricsReader(SimpleNamespace(bound_port=4567), url, self.bridge)

    async def test_configured_launch_owns_controller_engine_and_shutdown(self):
        # Exercise the real launcher, engine handshake, controller and shutdown.
        # Only the release, local model metadata and native binary are fixtures.
        with socket.socket() as free:
            free.bind(("127.0.0.1", 0))
            port = free.getsockname()[1]
        root = self.paths.data_dir
        release = launch.VerifiedInstallation(__version__, root, Path(sys.executable), (), ("nemochonk",), None)
        doc = dict(model_id="nemochonk", model_path=str(root / "test.gguf"), backend="cpu", quant="Maya-XS",
                   settings={"ctx_max": 32768})
        child = ("import sys; print('INFO model=nemochonk experts=120 vram_slots=12 ram_slots=64'); "
                 "print('STAT vram_hit=0.7 ram_fetch=5 disk=1'); print('NOTE CPU fixture'); "
                 "print('READY 32768', flush=True); sys.stdin.readline()")
        options = dict(port=port, strict_port=True, open_browser=False, repo_root=root)
        ui = self.bridge
        self.app = screen.SetupApp(ui, lambda: setup_flow.run_flow(self.opts, ui, True, options),
                                   __version__, "maya", None, steps=False)
        with patch.object(launch, "verify_active_installation", return_value=release), \
                patch.object(launch, "_load_saved_model_selection", return_value=("nemochonk.json", doc, "ok")), \
                patch.object(EngineProcess, "build_command", return_value=[sys.executable, "-u", "-c", child]), \
                patch.object(cli, "_load_tokenizer_for_model", return_value=None), \
                patch.object(cli, "_resolve_dialect_for_serve", return_value=None), \
                patch.object(cli, "_build_template_renderer", return_value=None), \
                patch.object(tui_setup, "select_options", side_effect=AssertionError("unexpected setup")), \
                patch.object(dash, "_gpu_readings", return_value=[]):
            async with self.app.run_test(size=(100, 38)) as pilot:
                panel = self.app.query_one(dash.Dashboard)
                await self.until(pilot, lambda: panel.metrics or ui.failure)
                self.assertIsNone(ui.failure)
                reader = self.app.serving["reader"]
                self.assertEqual(reader.port, port)
                self.assertTrue(reader.server.engine.is_running)
                self.assertEqual(panel.metrics["engine"]["experts"], 120)
                self.assertEqual(panel.metrics["tiers"]["now"]["vram_hit"], 0.7)
                self.assertIn("CPU fixture", self.app.served)
                await pilot.press("ctrl+c", "ctrl+c")
            ui.thread.join(8)
            self.assertFalse(ui.thread.is_alive())
            self.assertFalse(reader.server.engine.is_running)
            self.assertEqual(reader.server.fileno(), -1)

    async def test_setup_download_live_dashboard_log_and_shutdown(self):
        info = dict(model="nemochonk", experts=19456, vram_slots=5248, ram_slots=11850, backend="cuda")
        stats = dict(tok_s=28.5, ms_tok=35.1, vram_hit=0.912, ram_fetch=0.62, disk=0.08, promo=0.21,
                     vram_used=5210, ram_used=11850, vram_gb=40.2, ram_gb=91.4)
        engine = SimpleNamespace(model_id="nemochonk", is_running=True, max_context=65536, parallel=1, info=info,
                                 health=lambda: dict(running=True, info=info, stats=stats, max_context=65536))
        server = create_server(engine, port=0, model_id=engine.model_id, production=False,
                               data_dir=self.paths.data_dir, models_dir=self.paths.models_dir,
                               configs_dir=self.paths.managed_configs_dir)
        controller_url = f"http://127.0.0.1:{server.bound_port}"
        tracker = server.live_tracker
        prior = tracker.begin_request(prompt_tokens=1533, max_tokens=512)
        tracker._active[prior]["started_at"] -= 17
        tracker.finish_request(prior, output_tokens=234, reused=256)
        active = tracker.begin_request(prompt_tokens=2048, max_tokens=600)
        tracker._active[active]["started_at"] -= 5
        tracker.update_token(active, generated=1)
        tracker._active[active]["first_token_at"] -= 10
        tracker._active[active]["started_at"] -= 10
        tracker.update_token(active, generated=285)
        gpu = dict(index=0, name="NVIDIA RTX A6000", util=74, mem_used=41 * 2**30, mem_total=48 * 2**30,
                   temp=61, power=216, power_limit=300, pcie_gen=4, pcie_gen_max=4, pcie_width=16)
        pf = SystemPreflight("linux-x64", "Linux", "x86_64", 32, 256, 1024, self.paths.data_dir, True,
                             vram_detected=True, vram_gb=48)
        finish = threading.Event()
        self.addCleanup(finish.set)

        def install(opts, progress, **kwargs):
            self.assertTrue(opts.download_weights)
            self.assertEqual(opts.model_id, "nemochonk")
            self.assertEqual(opts.backend, "cuda")
            progress("preflight", 0.05, "Checking the signed release and CUDA pack...")
            for done in (9_800_000_000, 9_810_000_000):
                progress("download", done / 25_000_000_000, ProgressMessage("Weights", key="", params=dict(
                    done=done, total=25_000_000_000, filename="NemoChonk-Nano-95B-A7B-Preview-Maya-XS-IQ2_XXS.gguf")))
                time.sleep(0.1)
            self.assertTrue(finish.wait(20))
            progress("done", 1, "Saved configuration.")
            return BootstrapResult(ok=True, mode="install", active_version=__version__, data_dir=self.paths.data_dir)

        def start(on_server_ready, terminal, **kwargs):
            self.assertTrue(kwargs["headless"])
            terminal.watch_engine(engine)
            engine._on_stderr_line("[maya-core] Loaded NemoChonk on CUDA")
            engine._on_stderr_line("[maya-core] 19,456 experts, 5,248 VRAM slots, 11,850 RAM slots")
            on_server_ready(server, controller_url, None)
            return SimpleNamespace(ok=True)

        ui = self.bridge
        self.app = screen.SetupApp(ui, lambda: setup_flow.run_flow(self.opts, ui, False),
                                   __version__, "maya", Path(ui.log.name))
        with server, patch.object(tui_setup, "run_preflight", return_value=pf), \
                patch.object(InstallManager, "_detect_gpu_adapters", return_value=["cuda"]), \
                patch.object(BootstrapRunner, "run", side_effect=install), \
                patch.object(launch, "run_launch", side_effect=start), patch.object(dash, "_gpu_readings", return_value=[gpu]):
            client = http.client.HTTPConnection("127.0.0.1", server.bound_port, timeout=3)
            try:
                client.request("GET", "/metrics")
                response = client.getresponse()
                response.read()
                self.assertIn(response.status, (401, 403))
            finally:
                client.close()
            async with self.app.run_test(size=(128, 48)) as pilot:
                await self.until(pilot, lambda: self.app.pending)
                self.assertEqual(self.app.query_one("#options").option_count, 6)
                await pilot.press("down", "down")
                await self.capture(pilot, "setup")
                for key in ("enter", "2", "1", "y", "enter", "enter", "enter", "y"):
                    await self.until(pilot, lambda: self.app.pending)
                    await pilot.press(key)
                await self.until(pilot, lambda: self.app.bar and "MB/s" in self.app.bar[1])
                self.assertIn("left", self.app.bar[1])
                await self.capture(pilot, "progress")
                finish.set()
                panel = self.app.query_one(dash.Dashboard)
                await self.until(pilot, lambda: panel.drawn and self.app.serving)
                self.assertIn("#dash-reqs", panel.puts)
                self.assertEqual(panel.drawn["live"]["requests"][0]["generated"], 285)
                self.assertEqual(panel.drawn["tiers"]["now"]["vram_hit"], 0.912)
                self.assertEqual(self.app.serving["dashboard"], controller_url + "/")
                self.assertNotIn("X-Maya-", str(self.app.served))
                await pilot.resize_terminal(128, 56)
                await self.until(pilot, lambda: panel.puts["#dash-reqs"] >= 2)
                await self.capture(pilot, "dashboard")
                await pilot.press("tab")
                self.assertEqual(self.app.view, screen.LOG)
                await self.capture(pilot, "log")
                await pilot.press("ctrl+c", "ctrl+c")
                await self.until(pilot, lambda: self.app.return_value)
            ui.thread.join(3)
            self.assertFalse(ui.thread.is_alive())
            self.assertFalse(panel.poll_thread.is_alive())
            self.assertTrue(ui.stopped.is_set())
