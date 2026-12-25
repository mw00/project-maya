"""Offline socket handoff checks; no model process or GPU is started."""

import os
import socket
import subprocess
import sys
import tempfile
import time
import unittest
import urllib.request
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]


@unittest.skipUnless(os.name == "posix", "inherited sockets use POSIX descriptors")
class SocketActivation(unittest.TestCase):
    def test_inherited_listener_serves_without_rebinding(self):
        with socket.socket() as listener:
            listener.bind(("127.0.0.1", 0))
            listener.listen(8)
            port = listener.getsockname()[1]
            env = dict(os.environ, MAYA_LISTEN_FD=str(listener.fileno()))
            command = [sys.executable, str(ROOT / "serve" / "server.py"),
                       "--engine", "mock", "--host", "127.0.0.1", "--port", str(port)]
            proc = subprocess.Popen(command, env=env, pass_fds=(listener.fileno(),),
                                    stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
            try:
                url = f"http://127.0.0.1:{port}/health"
                deadline = time.monotonic() + 15
                while time.monotonic() < deadline:
                    if proc.poll() is not None:
                        self.fail("server exited before serving inherited listener: " +
                                  proc.stderr.read().decode(errors="replace")[-500:])
                    try:
                        with urllib.request.urlopen(url, timeout=1) as response:
                            self.assertEqual(response.status, 200)
                            return
                    except (OSError, TimeoutError):
                        time.sleep(0.1)
                self.fail("server did not serve inherited listener")
            finally:
                proc.terminate()
                try:
                    proc.communicate(timeout=10)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.communicate(timeout=10)

    def test_invalid_inherited_descriptor_fails_closed(self):
        env = dict(os.environ, MAYA_LISTEN_FD="999999")
        with subprocess.Popen([sys.executable, str(ROOT / "serve" / "server.py"),
                               "--engine", "mock", "--host", "127.0.0.1", "--port", "0"],
                              env=env, stdout=subprocess.DEVNULL,
                              stderr=subprocess.PIPE) as proc:
            _, stderr = proc.communicate(timeout=15)
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn(b"listening socket could not be taken over", stderr)

    def test_launcher_passes_fd_only_for_its_systemd_listener(self):
        # Exercise only the launch arguments; do not spawn the server.
        from maya import run_server
        class Started(Exception):
            pass
        with mock.patch.dict(os.environ, {"LISTEN_PID": str(os.getpid()), "LISTEN_FDS": "1"}):
            with mock.patch("subprocess.Popen", side_effect=Started) as popen:
                with self.assertRaises(Started):
                    run_server(["unused"])
                self.assertEqual(popen.call_args.kwargs["pass_fds"], (3,))
                self.assertEqual(popen.call_args.kwargs["env"]["MAYA_LISTEN_FD"], "3")
        with mock.patch.dict(os.environ, {"LISTEN_PID": "0", "LISTEN_FDS": "1"}):
            with mock.patch("subprocess.Popen", side_effect=Started) as popen:
                with self.assertRaises(Started):
                    run_server(["unused"])
                self.assertEqual(popen.call_args.kwargs["pass_fds"], ())
                self.assertNotIn("MAYA_LISTEN_FD", popen.call_args.kwargs["env"])

    def test_dashboard_refuses_port_change_under_socket_activation(self):
        from serve import server as SV
        from serve.frontend import ChatTemplate
        from serve.server import ByteTokenizer, MockEngine, Service
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "maya-test.json"
            path.write_text('{"port": 12345}', encoding="utf-8")
            tokenizer = ByteTokenizer()
            svc = Service(MockEngine(tokenizer, "ok"), tokenizer,
                          ChatTemplate(ROOT / "serve" / "chat_template.jinja"))
            svc.config_path = str(path)
            svc.listen = ("127.0.0.1", 12345)
            with mock.patch.object(SV, "_LISTEN_SOCK", object()), \
                    mock.patch.dict(os.environ, {"MAYA_RESTART_ON_UPDATE": "1"}):
                self.assertEqual(svc.port_info()["port"], 12345)
                self.assertFalse(svc.port_info()["saved"])
                self.assertFalse(svc.port_info()["restarts"])
                with self.assertRaisesRegex(ValueError, "managed by systemd"):
                    svc.set_port(23456)
            self.assertEqual(path.read_text(encoding="utf-8"), '{"port": 12345}')
