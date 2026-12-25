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


class SpawnPlan(unittest.TestCase):
    def test_preflight_validates_before_quit(self):
        from serve import server
        self.assertTrue(hasattr(server, 'engine_spawn_from_config'))
        with self.assertRaisesRegex(ValueError, 'missing'):
            server.engine_spawn_from_config({'exe':'/missing/maya-qwen4moe','args':[]})


class Supervisor(unittest.TestCase):
    def test_activation_uses_last_success_not_proxy(self):
        import maya
        from unittest import mock
        from pathlib import Path
        import os
        self.assertFalse(hasattr(maya, '_buffer_proxy_enabled'))
        with mock.patch.dict(os.environ, LISTEN_PID=str(os.getpid()), LISTEN_FDS='1', MAYA_MODEL_SWITCHING='1'), \
                mock.patch('serve.models.current_config', return_value=Path('maya-b.json')):
            self.assertEqual(maya.service_config(Path('maya-a.json')), Path('maya-b.json'))


    def test_supervisor_selects_last_ready_config_after_swap_process_dies(self):
        import select
        import subprocess
        import sys
        import tempfile
        from pathlib import Path
        from serve.models import remember_config

        with tempfile.TemporaryDirectory() as d:
            default, ready, target = (Path(d) / f"maya-{name}.json" for name in ('default', 'ready', 'target'))
            for path in (default, ready, target):
                path.write_text('{"exe": "engine"}', encoding='utf8')
            remember_config(ready)
            # A subprocess owns the real swap worker; stop it after drain but before READY.
            script = """
import sys, threading
from serve.residency import Residency

def swap(target):
    print(target, flush=True)
    threading.Event().wait()

Residency(sys.argv[1], swap).load(sys.argv[2])
threading.Event().wait()
"""
            with subprocess.Popen([sys.executable, '-c', script, ready.name, target.name],
                                  stdout=subprocess.PIPE, text=True) as proc:
                try:
                    self.assertTrue(select.select([proc.stdout], [], [], 5)[0], 'swap did not start')
                    self.assertEqual(proc.stdout.readline().strip(), target.name)
                finally:
                    proc.kill()
                    proc.wait(timeout=5)
            # Simulate the activation environment in a fresh supervisor process;
            # no systemd unit or actual engine is started.
            startup = """
import os, sys
from pathlib import Path
from maya import service_config
os.environ.update(LISTEN_PID=str(os.getpid()), LISTEN_FDS='1', MAYA_MODEL_SWITCHING='1')
print(service_config(Path(sys.argv[1])))
"""
            result = subprocess.run([sys.executable, '-c', startup, str(default)],
                                    check=True, capture_output=True, text=True, timeout=5)
            self.assertEqual(result.stdout.strip(), str(ready))

    def test_external_engine_without_weights_argument(self):
        import sys, tempfile
        from pathlib import Path
        from serve.server import engine_spawn_from_config
        with tempfile.TemporaryDirectory() as d:
            (Path(d)/'vocab.json').touch()
            self.assertEqual(engine_spawn_from_config({'exe': sys.executable, 'args':['1'],
                'tokenizer':d}, env={})[:2], (sys.executable, ['1']))
