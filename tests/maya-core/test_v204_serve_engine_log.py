# SPDX-License-Identifier: Apache-2.0
# Spec: docs/maya-core/spec/web-ui.md
"""Unit tests for bounded rotating maya-core serve stderr log persistence."""

from __future__ import annotations

import os
import sys
import tempfile
import textwrap
import time
import unittest
from pathlib import Path
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from maya_app.serve.engine_process import (  # noqa: E402
    ENGINE_LOG_BACKUP_COUNT,
    ENGINE_LOG_FILENAME,
    ENGINE_LOG_MAX_BYTES,
    EngineProcess,
    _RotatingEngineLog,
)


def _write_fake_engine(script_path: Path, *, stderr_lines: list[str], exit_after_ready: bool = False) -> Path:
    body = textwrap.dedent(
        f"""\
        import sys, time
        for line in {stderr_lines!r}:
            sys.stderr.write(line + "\\n")
        sys.stderr.flush()
        sys.stdout.write("INFO model=test-engine\\n")
        sys.stdout.write("READY 4096 stop parallel=1\\n")
        sys.stdout.flush()
        if {exit_after_ready!r}:
            sys.stderr.write("serve: exiting after ready\\n")
            sys.stderr.flush()
            sys.exit(0)
        for raw in sys.stdin:
            cmd = raw.strip()
            if cmd == "QUIT":
                sys.stderr.write("serve: clean shutdown\\n")
                sys.stderr.flush()
                break
        """
    )
    script_path.write_text(body, encoding="utf-8")
    return script_path


class TestServeEngineLogPersistence(unittest.TestCase):
    def test_defaults_are_bounded_5mib_with_single_backup(self) -> None:
        self.assertEqual(ENGINE_LOG_FILENAME, "engine.log")
        self.assertEqual(ENGINE_LOG_MAX_BYTES, 5 * 1024 * 1024)
        self.assertEqual(ENGINE_LOG_BACKUP_COUNT, 1)

    def test_persists_stderr_lines_and_closes_cleanly_for_os_remove(self) -> None:
        with tempfile.TemporaryDirectory(prefix="maya-englog-") as td:
            root = Path(td)
            script = _write_fake_engine(
                root / "fake_engine.py",
                stderr_lines=[
                    "serve: loaded model weights",
                    "STAT tok_s=42.5 rss_mib=128",
                    "serve: error sample line",
                ],
            )
            log_file = root / "logs" / "engine.log"
            proc = EngineProcess(
                [sys.executable, "-u", str(script)],
                auto_serve_flag=False,
                ready_timeout=15.0,
                log_path=log_file,
            )
            try:
                hs = proc.start()
                self.assertEqual(hs.max_context, 4096)
            finally:
                proc.close()

            self.assertTrue(log_file.is_file())
            content = log_file.read_text(encoding="utf-8")
            self.assertIn("serve: loaded model weights", content)
            self.assertIn("STAT tok_s=42.5 rss_mib=128", content)
            self.assertIn("serve: error sample line", content)
            self.assertIn("serve: clean shutdown", content)

            # Must be cleanly closed on close() so os.remove succeeds even on Windows.
            os.remove(log_file)
            self.assertFalse(log_file.exists())

    def test_resolves_engine_log_from_maya_data_dir_env(self) -> None:
        with tempfile.TemporaryDirectory(prefix="maya-englog-env-") as td:
            root = Path(td)
            data_dir = root / "data"
            script = _write_fake_engine(
                root / "fake_engine.py",
                stderr_lines=["serve: resolved from MAYA_DATA_DIR"],
            )
            proc = EngineProcess(
                [sys.executable, "-u", str(script)],
                env={"MAYA_DATA_DIR": str(data_dir)},
                auto_serve_flag=False,
                ready_timeout=15.0,
            )
            expected_log = data_dir / "logs" / "engine.log"
            self.assertEqual(proc.log_path, expected_log)
            try:
                proc.start()
            finally:
                proc.close()

            self.assertTrue(expected_log.is_file())
            self.assertIn("serve: resolved from MAYA_DATA_DIR", expected_log.read_text(encoding="utf-8"))
            os.remove(expected_log)
            self.assertFalse(expected_log.exists())

    def test_rotates_at_cap_into_single_backup_and_allows_os_remove(self) -> None:
        with tempfile.TemporaryDirectory(prefix="maya-englog-rot-") as td:
            root = Path(td)
            log_file = root / "logs" / "engine.log"
            backup_file = root / "logs" / "engine.log.1"
            lines = [f"serve: line {i:03d} " + ("x" * 60) for i in range(12)]
            script = _write_fake_engine(root / "fake_engine.py", stderr_lines=lines)
            proc = EngineProcess(
                [sys.executable, "-u", str(script)],
                auto_serve_flag=False,
                ready_timeout=15.0,
                log_path=log_file,
                log_max_bytes=256,
            )
            try:
                proc.start()
            finally:
                proc.close()

            self.assertTrue(log_file.is_file(), "active engine.log should exist after rotation")
            self.assertTrue(backup_file.is_file(), "engine.log.1 backup should exist after rotation")
            self.assertLessEqual(log_file.stat().st_size, 256)
            self.assertLessEqual(backup_file.stat().st_size, 256)
            self.assertIn("serve: clean shutdown", log_file.read_text(encoding="utf-8"))
            self.assertFalse((root / "logs" / "engine.log.2").exists())

            # Both active and rotated files must be removable on Windows and Linux.
            os.remove(log_file)
            os.remove(backup_file)
            self.assertFalse(log_file.exists())
            self.assertFalse(backup_file.exists())

    def test_process_exit_closes_log_handle_without_explicit_close(self) -> None:
        with tempfile.TemporaryDirectory(prefix="maya-englog-exit-") as td:
            root = Path(td)
            log_file = root / "logs" / "engine.log"
            script = _write_fake_engine(
                root / "fake_engine.py",
                stderr_lines=["serve: early stderr"],
                exit_after_ready=True,
            )
            proc = EngineProcess(
                [sys.executable, "-u", str(script)],
                auto_serve_flag=False,
                ready_timeout=15.0,
                log_path=log_file,
            )
            proc.start()
            deadline = time.monotonic() + 10.0
            while proc.is_running and time.monotonic() < deadline:
                time.sleep(0.05)
            # Wait briefly for stderr EOF thread to finish closing the file.
            if proc._stderr_thread is not None:
                proc._stderr_thread.join(timeout=5.0)

            self.assertTrue(log_file.is_file())
            self.assertIn("serve: exiting after ready", log_file.read_text(encoding="utf-8"))
            os.remove(log_file)
            self.assertFalse(log_file.exists())
            proc.close()

    def test_unwritable_directory_is_non_fatal(self) -> None:
        with tempfile.TemporaryDirectory(prefix="maya-englog-ro-") as td:
            root = Path(td)
            # A regular file at the parent path guarantees mkdir/open fails with OSError on both Linux and Windows.
            blocker = root / "not_a_dir"
            blocker.write_text("occupied", encoding="utf-8")
            bad_log = blocker / "engine.log"
            script = _write_fake_engine(
                root / "fake_engine.py",
                stderr_lines=["serve: should not crash on unwritable log dir"],
            )
            seen: list[str] = []
            proc = EngineProcess(
                [sys.executable, "-u", str(script)],
                auto_serve_flag=False,
                ready_timeout=15.0,
                log_path=bad_log,
                on_stderr_line=seen.append,
            )
            try:
                hs = proc.start()
                self.assertEqual(hs.max_context, 4096)
            finally:
                proc.close()

            self.assertIn("serve: should not crash on unwritable log dir", seen)

    def test_rotating_log_oserror_during_write_disables_gracefully(self) -> None:
        with tempfile.TemporaryDirectory(prefix="maya-englog-err-") as td:
            log_file = Path(td) / "engine.log"
            logger = _RotatingEngineLog(log_file, max_bytes=128)
            with mock.patch.object(Path, "open", side_effect=PermissionError("read-only")):
                logger.write_line("serve: first line")
                logger.write_line("serve: second line")
            logger.close()
            self.assertFalse(log_file.exists())


if __name__ == "__main__":
    unittest.main()
