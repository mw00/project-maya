"""CPU-only unit tests for serve/server.py HelperRelay and helper-fault mapping.

    python -m unittest serve.test_helper_relay -v
"""
import contextlib
import io
import tempfile
import unittest
from pathlib import Path

from serve import server


class FakeProc:
    def __init__(self, ended=True):
        self.ended = ended

    def poll(self):
        return 0 if self.ended else None


class HelperRelayTest(unittest.TestCase):
    def relay(self, text: str, offset: int = 0) -> list[str]:
        with tempfile.TemporaryDirectory() as d:
            log = Path(d) / "engine.log"
            log.write_text(text, encoding="utf-8")
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                server.relay_helper_lines(str(log), offset, FakeProc(), poll=0.01)
            return out.getvalue().splitlines()

    def test_start_ready_failed_relayed_with_prefix(self):
        lines = self.relay(
            "glm helper link: RAM tier block 12.00 GB in shared memory (fd 7)\n"
            "glm helper link: started /b/maya-glm-helper (pid 123) over 12.00 GB of shared RAM tier\n"
            "glm helper link: ready (pid 123)\n"
            "glm helper link prof: 10 calls, 3.00 experts a call\n"
            "glm helper link: FAILED: injected helper fault (MAYA_GLM_HELPER_FAULT_INJECT=3)\n"
            "[maya] glm helper link: ready (pid 123)\n"
            "glm window: something else\n"
        )
        self.assertEqual(lines, [
            "[maya] glm helper link: started /b/maya-glm-helper (pid 123) over 12.00 GB of shared RAM tier",
            "[maya] glm helper link: ready (pid 123)",
            "[maya] glm helper link: FAILED: injected helper fault (MAYA_GLM_HELPER_FAULT_INJECT=3)",
        ])

    def test_nothing_before_the_offset_and_no_helper_no_line(self):
        old = "glm helper link: started /b/h (pid 1) over 1.00 GB of shared RAM tier\n"
        self.assertEqual(self.relay(old + "glm window: ok\n", offset=len(old)), [])

    def test_a_line_without_its_newline_waits(self):
        self.assertEqual(self.relay("glm helper link: FAILED: x"), [])


class Engine:
    """Minimal StrataEngine stand-in for HelperRelay error and shutdown drain checks."""

    can_stop = False
    engine_error = server.StrataEngine.engine_error
    close = server.StrataEngine.close

    def _ask_end(self):
        pass


class _ShutdownProc:
    def __init__(self, log_path: Path):
        self.stdin = io.StringIO()
        self.stdout = io.StringIO("")
        self.log_path = log_path

    def poll(self):
        return 0

    def wait(self, timeout=None):
        with self.log_path.open("a", encoding="utf-8") as f:
            f.write("glm helper link: FAILED: shutdown fault\n")
        return 0


class EngineErrorTest(unittest.TestCase):
    def test_helper_failure_is_an_engine_fault_after_the_relay_catches_up(self):
        with tempfile.TemporaryDirectory() as d:
            log = Path(d) / "engine.log"
            log.write_text("glm helper link: started /b/h (pid 1) over 1.00 GB of shared RAM tier\n", encoding="utf-8")
            e = Engine()
            e.helper_relay = server.HelperRelay(str(log), 0, FakeProc(ended=False))
            with log.open("a", encoding="utf-8") as f:
                f.write("glm helper link: FAILED: glm helper: the prompt exchange failed\n")
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                exc = e.engine_error("glm helper link: FAILED: glm helper: the prompt exchange failed")
            # The FAILED line must be relayed before the exception is handed to HTTP response handling.
            self.assertIn("[maya] glm helper link: FAILED: glm helper: the prompt exchange failed", out.getvalue())
            self.assertIsInstance(exc, server.EngineFault)
            self.assertNotIsInstance(exc, ValueError)

    def test_other_engine_errors_stay_value_errors(self):
        e = Engine()
        e.helper_relay = None
        self.assertIsInstance(e.engine_error("the prompt is too long"), ValueError)

    def test_drain_says_a_line_once_and_waits_for_a_newline(self):
        with tempfile.TemporaryDirectory() as d:
            log = Path(d) / "engine.log"
            log.write_text("glm helper link: ready (pid 7)\nglm helper link: FAILED: x", encoding="utf-8")
            r = server.HelperRelay(str(log), 0, FakeProc(ended=False))
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                r.drain()
                r.drain()
                with log.open("a", encoding="utf-8") as f:
                    f.write("\n")
                r.drain()
                r.drain()
            self.assertEqual(
                out.getvalue().splitlines(),
                ["[maya] glm helper link: ready (pid 7)", "[maya] glm helper link: FAILED: x"],
            )

    def test_engine_fault_status_is_not_400(self):
        self.assertNotEqual(server.ENGINE_ERROR_STATUS, 400)
        self.assertEqual(server.ENGINE_ERROR_STATUS, 422)

    def test_close_drains_lines_written_during_shutdown(self):
        with tempfile.TemporaryDirectory() as d:
            log = Path(d) / "engine.log"
            initial = "glm helper link: ready (pid 4321)\n"
            log.write_text(initial, encoding="utf-8")
            e = Engine()
            e.proc = _ShutdownProc(log)
            e.helper_relay = server.HelperRelay(str(log), len(initial), e.proc)
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                e.close()
            self.assertEqual(e.proc.stdin.getvalue(), "QUIT\n")
            self.assertEqual(out.getvalue().splitlines(), ["[maya] glm helper link: FAILED: shutdown fault"])


if __name__ == "__main__":
    unittest.main()
