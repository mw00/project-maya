# SPDX-License-Identifier: Apache-2.0
# Spec: docs/maya-core/spec/web-ui.md
"""Regression tests for Issue #2458: ready_timeout defaults, progress-aware readiness, and CLI threading."""

from __future__ import annotations

import inspect
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

from maya_app import cli, launch
from maya_app.paths import resolve_paths
from maya_app.serve.engine_process import EngineProcess, EngineStartupError


class TestReadyTimeout(unittest.TestCase):
    def test_defaults_are_600_seconds(self) -> None:
        eng = EngineProcess([sys.executable, "-c", "pass"], auto_serve_flag=False)
        self.assertEqual(eng._ready_timeout, 600.0)

        spec_sig = inspect.signature(cli.build_launch_spec)
        self.assertEqual(spec_sig.parameters["ready_timeout"].default, 600.0)

        srv_sig = inspect.signature(cli.create_unified_runtime_server)
        self.assertEqual(srv_sig.parameters["ready_timeout"].default, 600.0)

        launch_sig = inspect.signature(launch.run_launch)
        self.assertEqual(launch_sig.parameters["ready_timeout"].default, 600.0)

        serve_ns = cli._build_serve_arg_parser().parse_args([])
        self.assertEqual(serve_ns.ready_timeout, 600.0)

        launch_ns = launch._parse_launch_args([])
        self.assertEqual(launch_ns.ready_timeout, 600.0)

    def test_delayed_ready_with_stderr_progress_succeeds_past_stall_timeout(self) -> None:
        script = (
            "import sys, time\n"
            "for i in range(6):\n"
            "    sys.stderr.write(f'loading shard {i}/6\\n')\n"
            "    sys.stderr.flush()\n"
            "    time.sleep(0.12)\n"
            "sys.stdout.write('INFO arch=ds4\\n')\n"
            "sys.stdout.write('READY 32768 stop\\n')\n"
            "sys.stdout.flush()\n"
            "line = sys.stdin.readline()\n"
        )
        t0 = time.monotonic()
        eng = EngineProcess(
            [sys.executable, "-u", "-c", script],
            ready_timeout=0.35,
            quit_timeout=0.5,
            auto_serve_flag=False,
        )
        self.addCleanup(eng.close)
        hs = eng.start()
        elapsed = time.monotonic() - t0
        self.assertEqual(hs.max_context, 32768)
        self.assertTrue(hs.can_stop)
        self.assertGreater(elapsed, 0.5)

    def test_delayed_ready_with_stdout_progress_succeeds_past_stall_timeout(self) -> None:
        script = (
            "import sys, time\n"
            "for i in range(6):\n"
            "    sys.stdout.write(f'NOTE progress {i}/6\\n')\n"
            "    sys.stdout.flush()\n"
            "    time.sleep(0.12)\n"
            "sys.stdout.write('READY 8192 stop\\n')\n"
            "sys.stdout.flush()\n"
            "line = sys.stdin.readline()\n"
        )
        eng = EngineProcess(
            [sys.executable, "-u", "-c", script],
            ready_timeout=0.35,
            quit_timeout=0.5,
            auto_serve_flag=False,
        )
        self.addCleanup(eng.close)
        hs = eng.start()
        self.assertEqual(hs.max_context, 8192)

    def test_silent_hang_times_out_promptly(self) -> None:
        eng = EngineProcess(
            [sys.executable, "-u", "-c", "import time; time.sleep(30)"],
            ready_timeout=0.3,
            quit_timeout=0.2,
            auto_serve_flag=False,
        )
        self.addCleanup(eng.close)
        t0 = time.monotonic()
        with self.assertRaises(EngineStartupError) as ctx:
            eng.start()
        elapsed = time.monotonic() - t0
        self.assertIn("timed out", str(ctx.exception))
        self.assertLess(elapsed, 2.5)
        self.assertFalse(eng.is_running)

    def test_spamming_hang_hits_upper_safety_cap(self) -> None:
        script = (
            "import sys, time\n"
            "while True:\n"
            "    sys.stderr.write('still loading...\\n')\n"
            "    sys.stderr.flush()\n"
            "    time.sleep(0.05)\n"
        )
        eng = EngineProcess(
            [sys.executable, "-u", "-c", script],
            ready_timeout=0.3,
            ready_max_timeout=0.7,
            quit_timeout=0.2,
            auto_serve_flag=False,
        )
        self.addCleanup(eng.close)
        t0 = time.monotonic()
        with self.assertRaises(EngineStartupError) as ctx:
            eng.start()
        elapsed = time.monotonic() - t0
        self.assertIn("max startup cap", str(ctx.exception))
        self.assertLess(elapsed, 3.0)
        self.assertFalse(eng.is_running)

    def test_ready_timeout_threads_through_launch_and_bare_maya(self) -> None:
        for argv in (["--ready-timeout", "900", "--dry-run"], ["launch", "--ready-timeout", "900", "--dry-run"]):
            with self.subTest(argv=argv):
                captured: dict[str, object] = {}

                def _fake_run_launch(**kwargs: object) -> launch.LaunchOutcome:
                    captured.update(kwargs)
                    return launch.LaunchOutcome(ok=True, action="ready", url="http://127.0.0.1:8080")

                with tempfile.TemporaryDirectory() as td:
                    paths = resolve_paths(data_dir=td)
                    with mock.patch.object(launch, "run_launch", side_effect=_fake_run_launch):
                        rc = launch.main(argv, paths=paths)
                self.assertEqual(rc, 0)
                self.assertEqual(captured.get("ready_timeout"), 900.0)

    def test_ready_timeout_threads_through_serve(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            fake_bin = td_path / "maya-core"
            fake_bin.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
            fake_bin.chmod(0o755)
            fake_model = td_path / "dummy.gguf"
            fake_model.write_bytes(b"GGUF")
            paths = resolve_paths(data_dir=td_path / "data")

            captured: dict[str, object] = {}

            class _StopNow(BaseException):
                pass

            def _fake_create_server(**kwargs: object):
                captured.update(kwargs)
                raise _StopNow("stop after capturing ready_timeout")

            with mock.patch.object(cli, "create_unified_runtime_server", side_effect=_fake_create_server):
                with self.assertRaises(_StopNow):
                    cli._cmd_serve(
                        [
                            "--allow-dev-binary",
                            "--core-bin",
                            str(fake_bin),
                            "--model-path",
                            str(fake_model),
                            "--ready-timeout",
                            "777",
                        ],
                        repo_root=cli.default_repo_root(),
                        paths=paths,
                        allow_dev_binary=True,
                    )
            self.assertEqual(captured.get("ready_timeout"), 777.0)


if __name__ == "__main__":
    unittest.main()
