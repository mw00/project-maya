# Project Maya - qwen4moe
"""serve/test_qwen4moe_restart.py - the dashboard's context reload (Service._restart_with) ends a running engine with
QUIT (close(): it writes its kept conversations first) before the new start, and does not QUIT one that has ended
already (a failed start being retried with the old context)."""

from __future__ import annotations

import threading
import unittest
from types import SimpleNamespace

from serve.server import Service


class FakeProc:
    def __init__(self, code):
        self.code = code

    def poll(self):
        return self.code


class FakeEngine:
    def __init__(self, code=None, with_close=True):
        self.calls = []
        self.proc = FakeProc(code)
        if with_close:
            self.close = lambda: self.calls.append("close")

    def stop(self):
        self.calls.append("stop")

    def set_context(self, n):
        self.calls.append(f"set_context {n}")

    def restart(self):
        self.calls.append("restart")


class RestartWith(unittest.TestCase):
    def run_with(self, eng, n=4096):
        Service._restart_with(SimpleNamespace(engine=eng, _engine_start=threading.Lock()), n)  # type: ignore[arg-type]
        return eng.calls

    def test_close_runs_before_the_restart(self):
        self.assertEqual(self.run_with(FakeEngine()), ["close", "set_context 4096", "restart"])

    def test_an_ended_engine_is_not_closed(self):
        self.assertEqual(self.run_with(FakeEngine(code=1)), ["set_context 4096", "restart"])

    def test_an_engine_without_close_is_stopped(self):
        self.assertEqual(self.run_with(FakeEngine(with_close=False)), ["stop", "set_context 4096", "restart"])


if __name__ == "__main__":
    unittest.main()
