# SPDX-License-Identifier: Apache-2.0
# Spec: docs/maya-core/spec/web-ui.md
"""Unit tests verifying API keys are strictly optional and never required by default.

Covers:
  (a) Wildcard host="0.0.0.0", api_key=None serves Web UI (with injected session +
      CSRF meta tags), control session bootstrap (scope=="control"), /api/models,
      /settings, /v1/models, and /v1/chat/completions to a non-loopback client
      (192.168.1.99) on Host: 192.168.1.50:<port> with zero API key, while keeping
      /health instance challenge proof strictly loopback-only.
  (b) Explicit non-loopback host="192.168.1.50", api_key=None similarly serves
      Web UI, control endpoints, and /v1/* to 192.168.1.99 without any API key.
  (c) Loopback bind host="127.0.0.1", api_key=None still rejects foreign Host
      headers (192.168.1.50:<port>, evil.example:<port>) with 403, and wildcard
      0.0.0.0 still rejects cross-origin Origin: http://evil.example with 403
      and malformed/invalid-port/0.0.0.0 Host headers with 403.
  (d) Optional api_key="my-secret" still enforces 401 on unauthenticated /v1/*
      and requires the key for /api/session.
"""

from __future__ import annotations

import http.client
import json
import re
import sys
import tempfile
import threading
import types
import unittest
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from maya_app import paths as maya_paths, serve  # noqa: E402


def _http_req(
    port: int,
    method: str,
    path: str,
    *,
    headers: Optional[Dict[str, str]] = None,
    body: Optional[bytes] = None,
    host_header: Optional[str] = None,
    connect_host: str = "127.0.0.1",
) -> Tuple[int, Dict[str, str], bytes]:
    conn = http.client.HTTPConnection(connect_host, port, timeout=10.0)
    try:
        hdrs = dict(headers or {})
        hdrs.setdefault("Host", host_header or f"{connect_host}:{port}")
        if body is not None and "Content-Type" not in hdrs:
            hdrs["Content-Type"] = "application/json"
        conn.request(method, path, body=body, headers=hdrs)
        resp = conn.getresponse()
        raw = resp.read()
        resp_hdrs = {k.lower(): v for k, v in resp.getheaders()}
        return resp.status, resp_hdrs, raw
    finally:
        conn.close()


class _StubSlotHandle:
    def __init__(self) -> None:
        self.rid = 1
        self.slot_id = 0
        self.finished = threading.Event()
        self._stopped = False

    def stop(self) -> None:
        self._stopped = True

    def iter_events(self, timeout: float = 30.0) -> Any:
        _ = timeout
        yield types.SimpleNamespace(kind="tok", token_id=65)
        self.finished.set()
        yield types.SimpleNamespace(
            kind="done",
            done=serve.DoneStats(
                finish="stop",
                generated=1,
                prompt_ms=1.0,
                decode_ms=1.0,
            ),
        )


class _StubEngine:
    def __init__(self, *, running: bool = True, model_id: str = "qwen4moe") -> None:
        self._running = running
        self.closed = False
        self.info: Dict[str, Any] = {"arch": model_id}
        self.max_context = 4096
        self.parallel = 1
        self.command = ["maya-core", "--serve"]
        self.env: Dict[str, str] = {}

    @property
    def is_running(self) -> bool:
        return self._running

    def start(self) -> Any:
        self._running = True
        return serve.ReadyHandshake(max_context=4096, can_stop=True, can_pause=False, parallel=1, raw="READY", info={})

    def health(self) -> Dict[str, Any]:
        return {
            "status": "ok" if self._running else "unloaded",
            "running": self._running,
            "max_context": self.max_context,
            "parallel": self.parallel,
            "active_slots": 0,
        }

    def generate(self, req: Any, *, slot_timeout: float = 30.0) -> _StubSlotHandle:
        _ = (req, slot_timeout)
        return _StubSlotHandle()

    def close(self) -> None:
        self._running = False
        self.closed = True


def _override_client_address(srv: Any, fake_addr: Tuple[str, int]) -> None:
    """Wrap server.finish_request so handlers see a deterministic non-loopback client_address."""
    orig_finish = srv.finish_request

    def _finish_as_remote(request: Any, _client_address: Any) -> None:
        orig_finish(request, fake_addr)

    srv.finish_request = _finish_as_remote


class TestNoMandatoryApiKey(unittest.TestCase):
    """Permanent V1 rule: API keys are strictly optional and never required by default."""

    def test_wildcard_bind_no_api_key_allows_remote_webui_control_and_inference(self) -> None:
        with tempfile.TemporaryDirectory(prefix="maya-nokey-wild-") as td:
            paths = maya_paths.resolve_paths(data_dir=Path(td) / "v2-data")
            paths.ensure_dirs()
            eng = _StubEngine(running=True, model_id="qwen4moe")
            srv = serve.create_server(
                eng,
                host="0.0.0.0",
                port=0,
                model_id="qwen4moe",
                enable_web_ui=True,
                api_key=None,
                configs_dir=paths.managed_configs_dir,
                settings_file=paths.settings_file,
                models_dir=paths.models_dir,
                library_file=paths.library_file,
                data_dir=paths.data_dir,
                lazy_load=False,
                instance_token="priv-inst-token",
                release_key="rel-203",
                maya_version="2.0.3",
                require_control_session=True,
                production=False,
            )
            _override_client_address(srv, ("192.168.1.99", 54321))
            srv.start_background()
            try:
                bp = int(srv.bound_port)
                lan_host = f"192.168.1.50:{bp}"
                lan_origin = f"http://{lan_host}"

                # 1) GET / serves Web UI with injected session + CSRF meta tags on LAN Host from remote client.
                st_idx, _, raw_idx = _http_req(bp, "GET", "/", host_header=lan_host)
                self.assertEqual(st_idx, 200, raw_idx)
                html = raw_idx.decode("utf-8", errors="replace")
                m_sess = re.search(r'<meta\s+name="maya-session-token"\s+content="([^"]+)"', html)
                m_csrf = re.search(r'<meta\s+name="maya-csrf-token"\s+content="([^"]+)"', html)
                self.assertIsNotNone(m_sess, "missing injected maya-session-token meta tag")
                self.assertIsNotNone(m_csrf, "missing injected maya-csrf-token meta tag")

                # 2) POST /api/session with {} (no key) mints a control-scoped session.
                st_sess, _, raw_sess = _http_req(
                    bp,
                    "POST",
                    "/api/session",
                    headers={"Origin": lan_origin, "Sec-Fetch-Site": "same-origin"},
                    body=b"{}",
                    host_header=lan_host,
                )
                self.assertEqual(st_sess, 200, raw_sess)
                sdoc = json.loads(raw_sess.decode("utf-8"))
                self.assertTrue(sdoc["ok"])
                self.assertEqual(sdoc["scope"], "control")

                sess_hdrs = {
                    "X-Maya-Session": sdoc["session_token"],
                    "X-Maya-CSRF": sdoc["csrf_token"],
                    "Origin": lan_origin,
                    "Sec-Fetch-Site": "same-origin",
                }

                # 3) Control endpoints (/api/models and /settings) work with that session.
                st_m, _, raw_m = _http_req(bp, "GET", "/api/models", headers=sess_hdrs, host_header=lan_host)
                self.assertEqual(st_m, 200, raw_m)
                st_set, _, raw_set = _http_req(bp, "GET", "/settings", headers=sess_hdrs, host_header=lan_host)
                self.assertEqual(st_set, 200, raw_set)

                # 4) Inference endpoints (/v1/models and /v1/chat/completions) work with zero API key and zero session.
                st_v1m, _, raw_v1m = _http_req(bp, "GET", "/v1/models", host_header=lan_host)
                self.assertEqual(st_v1m, 200, raw_v1m)

                chat_body = json.dumps({
                    "model": "qwen4moe",
                    "messages": [{"role": "user", "content": "hello"}],
                    "stream": False,
                }).encode("utf-8")
                st_chat, _, raw_chat = _http_req(
                    bp, "POST", "/v1/chat/completions", body=chat_body, host_header=lan_host
                )
                self.assertEqual(st_chat, 200, raw_chat)
                cdoc = json.loads(raw_chat.decode("utf-8"))
                self.assertEqual(cdoc["choices"][0]["finish_reason"], "stop")

                # 5) /health stays 200 but NEVER leaks instance challenge proof to non-loopback clients.
                st_h, _, raw_h = _http_req(
                    bp,
                    "GET",
                    "/health",
                    headers={"X-Maya-Instance-Challenge": "deadbeef"},
                    host_header=lan_host,
                )
                self.assertEqual(st_h, 200, raw_h)
                hdoc = json.loads(raw_h.decode("utf-8"))
                self.assertNotIn("instance_proof", hdoc)
                self.assertNotIn("instance_pid", hdoc)
            finally:
                srv.stop()

    def test_explicit_non_loopback_bind_no_api_key_allows_remote_webui_control_and_inference(self) -> None:
        with tempfile.TemporaryDirectory(prefix="maya-nokey-lan-") as td:
            paths = maya_paths.resolve_paths(data_dir=Path(td) / "v2-data")
            paths.ensure_dirs()
            eng = _StubEngine(running=True, model_id="qwen4moe")
            srv = serve.create_server(
                eng,
                host="127.0.0.1",
                port=0,
                model_id="qwen4moe",
                enable_web_ui=True,
                api_key=None,
                configs_dir=paths.managed_configs_dir,
                settings_file=paths.settings_file,
                models_dir=paths.models_dir,
                library_file=paths.library_file,
                data_dir=paths.data_dir,
                lazy_load=False,
                require_control_session=True,
                production=False,
            )
            # Simulate explicit non-loopback bind (--host 192.168.1.50) without requiring that interface on test host.
            srv.config.host = "192.168.1.50"
            _override_client_address(srv, ("192.168.1.99", 54321))
            srv.start_background()
            try:
                bp = int(srv.bound_port)
                for req_host in (f"192.168.1.50:{bp}", f"workstation.lan:{bp}"):
                    req_origin = f"http://{req_host}"
                    st_idx, _, raw_idx = _http_req(bp, "GET", "/", host_header=req_host)
                    self.assertEqual(st_idx, 200, f"GET / failed for {req_host}: {raw_idx!r}")
                    html = raw_idx.decode("utf-8", errors="replace")
                    self.assertIn('name="maya-session-token"', html)
                    self.assertIn('name="maya-csrf-token"', html)

                    st_sess, _, raw_sess = _http_req(
                        bp,
                        "POST",
                        "/api/session",
                        headers={"Origin": req_origin, "Sec-Fetch-Site": "same-origin"},
                        body=b"{}",
                        host_header=req_host,
                    )
                    self.assertEqual(st_sess, 200, raw_sess)
                    sdoc = json.loads(raw_sess.decode("utf-8"))
                    self.assertEqual(sdoc["scope"], "control")

                    sess_hdrs = {
                        "X-Maya-Session": sdoc["session_token"],
                        "X-Maya-CSRF": sdoc["csrf_token"],
                        "Origin": req_origin,
                        "Sec-Fetch-Site": "same-origin",
                    }
                    st_m, _, _ = _http_req(bp, "GET", "/api/models", headers=sess_hdrs, host_header=req_host)
                    self.assertEqual(st_m, 200)
                    st_set, _, _ = _http_req(bp, "GET", "/settings", headers=sess_hdrs, host_header=req_host)
                    self.assertEqual(st_set, 200)

                    st_v1m, _, _ = _http_req(bp, "GET", "/v1/models", host_header=req_host)
                    self.assertEqual(st_v1m, 200)
                    chat_body = json.dumps({
                        "model": "qwen4moe",
                        "messages": [{"role": "user", "content": "hi"}],
                        "stream": False,
                    }).encode("utf-8")
                    st_chat, _, _ = _http_req(
                        bp, "POST", "/v1/chat/completions", body=chat_body, host_header=req_host
                    )
                    self.assertEqual(st_chat, 200)
            finally:
                srv.stop()

    def test_loopback_dns_rebinding_and_wildcard_cross_origin_still_blocked(self) -> None:
        with tempfile.TemporaryDirectory(prefix="maya-nokey-sec-") as td:
            paths = maya_paths.resolve_paths(data_dir=Path(td) / "v2-data")
            paths.ensure_dirs()

            # 1) Loopback bind (127.0.0.1, api_key=None) rejects foreign Host headers with 403.
            eng_lb = _StubEngine(running=True, model_id="qwen4moe")
            srv_lb = serve.create_server(
                eng_lb,
                host="127.0.0.1",
                port=0,
                model_id="qwen4moe",
                enable_web_ui=True,
                api_key=None,
                configs_dir=paths.managed_configs_dir,
                settings_file=paths.settings_file,
                models_dir=paths.models_dir,
                library_file=paths.library_file,
                data_dir=paths.data_dir,
                lazy_load=False,
                require_control_session=True,
                production=False,
            )
            srv_lb.start_background()
            try:
                lbp = int(srv_lb.bound_port)
                for foreign_host in (f"192.168.1.50:{lbp}", f"evil.example:{lbp}"):
                    for ep in ("/", "/v1/models", "/health"):
                        st, _, _ = _http_req(lbp, "GET", ep, host_header=foreign_host)
                        self.assertEqual(st, 403, f"expected 403 on loopback {ep} for Host {foreign_host}")
            finally:
                srv_lb.stop()

            # 2) Wildcard 0.0.0.0 (api_key=None) still blocks cross-origin browser requests and bad Host headers.
            eng_w = _StubEngine(running=True, model_id="qwen4moe")
            srv_w = serve.create_server(
                eng_w,
                host="0.0.0.0",
                port=0,
                model_id="qwen4moe",
                enable_web_ui=True,
                api_key=None,
                configs_dir=paths.managed_configs_dir,
                settings_file=paths.settings_file,
                models_dir=paths.models_dir,
                library_file=paths.library_file,
                data_dir=paths.data_dir,
                lazy_load=False,
                require_control_session=True,
                production=False,
            )
            srv_w.start_background()
            try:
                wp = int(srv_w.bound_port)
                lan_host = f"192.168.1.50:{wp}"
                chat_body = json.dumps({
                    "model": "qwen4moe",
                    "messages": [{"role": "user", "content": "hi"}],
                    "stream": False,
                }).encode("utf-8")

                st_xo_sess, _, _ = _http_req(
                    wp,
                    "POST",
                    "/api/session",
                    headers={"Origin": "http://evil.example", "Sec-Fetch-Site": "cross-site"},
                    body=b"{}",
                    host_header=lan_host,
                )
                self.assertEqual(st_xo_sess, 403)

                st_xo_chat, _, _ = _http_req(
                    wp,
                    "POST",
                    "/v1/chat/completions",
                    headers={"Origin": "http://evil.example"},
                    body=chat_body,
                    host_header=lan_host,
                )
                self.assertEqual(st_xo_chat, 403)

                for bad_host in (f"0.0.0.0:{wp}", "192.168.1.50:99999", f"bad host:{wp}"):
                    st_bad, _, _ = _http_req(wp, "GET", "/v1/models", host_header=bad_host)
                    self.assertEqual(st_bad, 403, f"expected 403 for malformed Host {bad_host!r}")
            finally:
                srv_w.stop()

    def test_optional_api_key_still_enforces_401_and_session_auth(self) -> None:
        with tempfile.TemporaryDirectory(prefix="maya-optkey-") as td:
            paths = maya_paths.resolve_paths(data_dir=Path(td) / "v2-data")
            paths.ensure_dirs()
            eng = _StubEngine(running=True, model_id="qwen4moe")
            srv = serve.create_server(
                eng,
                host="0.0.0.0",
                port=0,
                model_id="qwen4moe",
                enable_web_ui=True,
                api_key="my-secret",
                configs_dir=paths.managed_configs_dir,
                settings_file=paths.settings_file,
                models_dir=paths.models_dir,
                library_file=paths.library_file,
                data_dir=paths.data_dir,
                lazy_load=False,
                require_control_session=True,
                production=False,
            )
            srv.start_background()
            try:
                bp = int(srv.bound_port)
                # Unauthenticated /v1/* returns 401 on both loopback and LAN Host.
                st_lb_noauth, _, _ = _http_req(bp, "GET", "/v1/models", host_header=f"127.0.0.1:{bp}")
                self.assertEqual(st_lb_noauth, 401)
                st_lan_noauth, _, _ = _http_req(bp, "GET", "/v1/models", host_header=f"192.168.1.50:{bp}")
                self.assertEqual(st_lan_noauth, 401)

                # Valid API key succeeds on /v1/models.
                st_ok, _, _ = _http_req(
                    bp,
                    "GET",
                    "/v1/models",
                    headers={"Authorization": "Bearer my-secret"},
                    host_header=f"192.168.1.50:{bp}",
                )
                self.assertEqual(st_ok, 200)

                # /api/session without key returns 401; with key succeeds.
                st_sess_noauth, _, _ = _http_req(
                    bp,
                    "POST",
                    "/api/session",
                    headers={"Origin": f"http://127.0.0.1:{bp}", "Sec-Fetch-Site": "same-origin"},
                    body=b"{}",
                    host_header=f"127.0.0.1:{bp}",
                )
                self.assertEqual(st_sess_noauth, 401)

                st_sess_ok, _, raw_sess = _http_req(
                    bp,
                    "POST",
                    "/api/session",
                    headers={
                        "Authorization": "Bearer my-secret",
                        "Origin": f"http://127.0.0.1:{bp}",
                        "Sec-Fetch-Site": "same-origin",
                    },
                    body=b"{}",
                    host_header=f"127.0.0.1:{bp}",
                )
                self.assertEqual(st_sess_ok, 200, raw_sess)
                sdoc = json.loads(raw_sess.decode("utf-8"))
                self.assertEqual(sdoc["scope"], "inference")
            finally:
                srv.stop()


if __name__ == "__main__":
    unittest.main()
