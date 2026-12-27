"""Unit tests for watertight server crash logging, REPORT_LINES Hy4 matching, and exit-code diagnostics."""
from __future__ import annotations

import faulthandler
import io
import os
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from serve import server as SV


class TestTeeServerLog(unittest.TestCase):
    def setUp(self):
        self._orig_stdout = sys.stdout
        self._orig_stderr = sys.stderr
        self._orig_excepthook = sys.excepthook
        self._orig_thread_excepthook = threading.excepthook

    def tearDown(self):
        try:
            faulthandler.disable()
        except Exception:
            pass
        # Close any handle opened by tee_server_log before restoring streams.
        seen = set()
        for stream in (sys.stdout, sys.stderr):
            h = getattr(stream, "handle", None)
            if h is not None and id(h) not in seen:
                seen.add(id(h))
                try:
                    h.close()
                except Exception:
                    pass
        sys.stdout = self._orig_stdout
        sys.stderr = self._orig_stderr
        sys.excepthook = self._orig_excepthook
        threading.excepthook = self._orig_thread_excepthook

    def test_tees_stdout_stderr_and_uncaught_exceptions(self):
        with tempfile.TemporaryDirectory() as td:
            log_path = os.path.join(td, "server.log")
            cap_out = io.StringIO()
            cap_err = io.StringIO()
            sys.stdout = cap_out
            sys.stderr = cap_err

            SV.tee_server_log(log_path)
            try:
                print("[maya] hello stdout", flush=True)
                print("stderr diagnostic line", file=sys.stderr, flush=True)

                try:
                    raise RuntimeError("boom main thread")
                except RuntimeError:
                    sys.excepthook(*sys.exc_info())

                try:
                    raise ValueError("boom worker thread")
                except ValueError:
                    targs = SimpleNamespace(
                        exc_type=ValueError,
                        exc_value=sys.exc_info()[1],
                        exc_traceback=sys.exc_info()[2],
                        thread=SimpleNamespace(name="worker-7"),
                    )
                    threading.excepthook(targs)

                text = Path(log_path).read_text(encoding="utf-8")
                self.assertIn("[maya] hello stdout", text)
                self.assertIn("stderr diagnostic line", text)
                self.assertIn("[maya] uncaught exception:", text)
                self.assertIn("RuntimeError: boom main thread", text)
                self.assertIn("[maya] uncaught thread exception (worker-7):", text)
                self.assertIn("ValueError: boom worker thread", text)

                # Terminal output is preserved for both stdout and stderr.
                self.assertIn("[maya] hello stdout", cap_out.getvalue())
                self.assertIn("stderr diagnostic line", cap_err.getvalue())
                self.assertIn("RuntimeError: boom main thread", cap_err.getvalue())
                self.assertIn("ValueError: boom worker thread", cap_err.getvalue())
            finally:
                try:
                    faulthandler.disable()
                except Exception:
                    pass
                h = getattr(sys.stdout, "handle", None)
                if h is not None:
                    h.close()

    def test_faulthandler_guarded_when_handle_has_no_fileno(self):
        with tempfile.TemporaryDirectory() as td:
            log_path = os.path.join(td, "fake.log")
            fake_handle = io.StringIO()
            sys.stdout = io.StringIO()
            sys.stderr = io.StringIO()
            with mock.patch("builtins.open", return_value=fake_handle):
                SV.tee_server_log(log_path)
            print("stderr via fake handle", file=sys.stderr, flush=True)
            self.assertIn("stderr via fake handle", fake_handle.getvalue())


class TestReportLinesHy4(unittest.TestCase):
    def test_matches_maya_hy4_and_hy4_lines(self):
        for line in (
            "maya-hy4: fatal signal SIGSEGV (11)",
            "maya-hy4: fatal exception: std::bad_alloc",
            "maya-hy4: Engram I/O (mmap, LRU 64.0 MB): 128 lookups, 50.0% LRU hit",
            "hy4 placement: GPU0 24.0 GB",
            "hy4 prompt: 2330 tokens in 1.4 s",
        ):
            with self.subTest(line=line):
                self.assertIsNotNone(SV.REPORT_LINES.search(line))

    def test_maya_py_report_lines_matches_hy4(self):
        import maya
        for line in (
            "maya-hy4: fatal signal SIGSEGV (11)",
            "hy4 placement: GPU0 24.0 GB",
        ):
            with self.subTest(line=line):
                self.assertIsNotNone(maya.REPORT_LINES.search(line))


class TestDeathNoteExitCodeFormatting(unittest.TestCase):
    def _note(self, tail: str, rc: int | None) -> str:
        with tempfile.TemporaryDirectory() as td:
            log = os.path.join(td, "engine.log")
            Path(log).write_text(tail, encoding="utf-8")
            eng = SV.StrataEngine.__new__(SV.StrataEngine)
            eng.log_path = log
            eng.proc = SimpleNamespace(returncode=rc)
            return eng.death_note()

    def test_format_exit_code_helpers(self):
        self.assertEqual(SV.format_exit_code(None), "")
        self.assertEqual(SV.format_exit_code(1), "1")
        self.assertIn("0xC0000005", SV.format_exit_code(3221225477))
        self.assertIn("access violation", SV.format_exit_code(-1073741819))
        self.assertIn("0xC00000FD", SV.format_exit_code(0xC00000FD))
        self.assertIn("stack overflow", SV.format_exit_code(-1073741571))
        self.assertIn("0xC0000409", SV.format_exit_code(0xC0000409))
        self.assertIn("SIGSEGV", SV.format_exit_code(-11))

    def test_windows_ntstatus_and_empty_log_crash(self):
        note_av = self._note("", 0xC0000005)
        self.assertIn("0xC0000005", note_av)
        self.assertIn("No trailing error line", note_av)
        self.assertNotIn("out of RAM", note_av)

        note_so = self._note("", -1073741571)
        self.assertIn("0xC00000FD", note_so)
        self.assertIn("stack overflow", note_so)
        self.assertIn("No trailing error line", note_so)
        self.assertNotIn("out of RAM", note_so)

        note_ff = self._note("maya-hy4: starting\n", 0xC0000409)
        self.assertIn("0xC0000409", note_ff)
        self.assertIn("maya-hy4: starting", note_ff)
        self.assertNotIn("out of RAM", note_ff)

        note_empty_rc2 = self._note("", 2)
        self.assertIn("Exit code: 2", note_empty_rc2)
        self.assertIn("No error line was written to the engine log", note_empty_rc2)

        note_empty_sigkill = self._note("", -9)
        self.assertIn("SIGKILL (-9)", note_empty_sigkill)
        self.assertIn("running out of RAM", note_empty_sigkill)

    def test_early_exit_includes_exit_code_in_error_and_log(self):
        class DeadStart:
            def __init__(self, rc):
                self.stdout = iter(())
                self.returncode = rc

            def wait(self, timeout=None):
                return self.returncode

            def poll(self):
                return self.returncode

        buf = io.StringIO()
        with tempfile.TemporaryDirectory() as td:
            log = os.path.join(td, "early.log")
            with mock.patch("serve.server.subprocess.Popen", return_value=DeadStart(0xC0000005)), \
                    mock.patch("serve.server.track_spawned"), \
                    mock.patch("sys.stdout", buf):
                with self.assertRaises(RuntimeError) as cm:
                    SV.StrataEngine("maya-hy4", [], log=log)
        self.assertIn("exited before it was ready", str(cm.exception))
        self.assertIn("0xC0000005", str(cm.exception))
        self.assertIn("0xC0000005", buf.getvalue())


if __name__ == "__main__":
    unittest.main()
