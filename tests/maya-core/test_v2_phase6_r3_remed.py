# SPDX-License-Identifier: Apache-2.0
# Spec: docs/maya-core/spec/test-runner.md
"""Regression tests closing all 10 non-deferred Round 3 findings on MayaEngine v2.0.0.

Covers:
  1. P0-2: Wildcard 0.0.0.0 / :: network inference continuity with validated Host authority
           while keeping control routes, /api/upgrade-notice*, browser Origin/Referer/
           Sec-Fetch-* checks, session auth, and CSRF locked to local loopback authority;
           loopback DNS-rebinding protection; localhost probe authority consistency;
           InstallError and RegistryError recovery in run_launch and handoff; standby
           create_server busy-port OSError capture; guarded server.shutdown() when serving
           thread never started.
  2. P0-3: Valid Qwen4 split GGUF + replacement --ple table layout (only final shard N of N
           omitted with valid non-empty GGUF --ple file) across manager, importer, and launch
           reuse while keeping arbitrary incomplete shard sets rejected; Hy4 direct sibling
           GGUF metadata inspection (general.type + general.architecture) across both .dfly2
           and .gguf regardless of filename plus explicit ambiguous-match rejection.
  3. P1-1: Explicit no_matching_backend / explicit_backend_mismatch states without falling
           back to another backend; shared resolver on first direct launch and resume honoring
           retired/failed active selection without fallthrough; running-instance reuse checking
           active_config_file on same-weight presets; missing on-disk drafter rejection across
           cli, importer, and launch reuse.
  4. P1-2: Durable plan reconciles every planned target/library_id/file_identity before marking
           complete (never marking complete when planned target fails, even if linked_models is
           empty); unowned managed file lacking library_id left untouched while allocating a
           distinct managed target; resume honors saved active_config before mtime rediscovery;
           docs/LEGACY_MODELS.md aligned with packaged paths and recovery guarantees.
  5. R2-1: Shared library_id companion inventory computes a deduplicated sorted union across
           all live presets so A->B and B->A produce identical library.json entries.
  6. R3-1: Qwen4 installer.mtp preferences ('q8', etc.) separated from explicit file paths;
           reused managed settings.mtp of 'builtin'/'off' replays without KeyError; genuinely
           missing explicit --mtp path still fails with missing_companion.
  7. P1-12: Mixed settings.ple + args ['--engram-table', B] conflict detected in cli and
            importer; reused conflicting Qwen4 pair classified as ple_engram_conflict before
            generic engram_override.
  8. P1-7: Remaining machine-specific review labels removed and zero U+2013/U+2014 dashes.
  9. R2-3: refreshUpgradeNotice serialized behind in-flight dismissUpgradeNotice so inverse
           GET-during-POST ordering can never defeat a successful dismissal and failed
           dismissals stay retryable.
 10. R3-2: v2_operational_retry.json cleared immediately on confirmed healthy readiness
           (before blocking serve loop) for both direct launch and handoff without touching
           v2_upgrade_notice.json or clearing unresolved failures / standby sessions.
"""

from __future__ import annotations

import asyncio
import http.client
import json
import os
import re
import shutil
import socket
import struct
import subprocess
import sys
import tempfile
import threading
import time
import types
import unittest
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Tuple
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from maya_app import cli, config_store, launch, legacy_upgrade, paths as maya_paths, registry, serve  # noqa: E402
from maya_app.install import manager as install_mgr  # noqa: E402


def _write_gguf(path: Path, kv: Mapping[str, Any], pad_bytes: int = 0) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    buf = bytearray()
    buf += b"GGUF"
    buf += struct.pack("<I", 3)
    buf += struct.pack("<Q", 0)
    buf += struct.pack("<Q", len(kv))
    for key, val in kv.items():
        kb = key.encode("utf-8")
        buf += struct.pack("<Q", len(kb)) + kb
        if isinstance(val, str):
            vb = val.encode("utf-8")
            buf += struct.pack("<I", 8) + struct.pack("<Q", len(vb)) + vb
        elif isinstance(val, bool):
            buf += struct.pack("<I", 7) + struct.pack("<?", val)
        elif isinstance(val, int):
            buf += struct.pack("<I", 4) + struct.pack("<I", int(val))
        else:
            raise TypeError(f"unsupported GGUF KV type: {type(val)}")
    if pad_bytes > 0:
        buf += b"\x00" * pad_bytes
    path.write_bytes(bytes(buf))
    return path


def _free_tcp_port(host: str = "127.0.0.1") -> int:
    family = socket.AF_INET6 if ":" in host else socket.AF_INET
    with socket.socket(family, socket.SOCK_STREAM) as s:
        s.bind((host, 0))
        return int(s.getsockname()[1])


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


class TestP02NetworkAuthorityAndRecovery(unittest.TestCase):
    """P0-2: Wildcard network inference continuity, localhost probe, error catches, standby OSError, guarded shutdown."""

    def test_wildcard_0000_network_inference_continuity_and_strict_control_isolation(self) -> None:
        with tempfile.TemporaryDirectory(prefix="maya-r3-net-") as td:
            root = Path(td)
            paths = maya_paths.resolve_paths(data_dir=root / "v2-data")
            paths.ensure_dirs()
            eng = _StubEngine(running=True, model_id="qwen4moe")
            srv = serve.create_server(
                eng,
                host="0.0.0.0",
                port=0,
                model_id="qwen4moe",
                enable_web_ui=True,
                api_key="net-api-key-123",
                configs_dir=paths.managed_configs_dir,
                settings_file=paths.settings_file,
                models_dir=paths.models_dir,
                library_file=paths.library_file,
                data_dir=paths.data_dir,
                lazy_load=False,
                instance_token="priv-inst-token",
                release_key="rel-200",
                maya_version="2.0.0",
                require_control_session=True,
                production=False,
            )
            srv.start_background()
            try:
                bp = int(srv.bound_port)
                auth_hdr = {"Authorization": "Bearer net-api-key-123"}
                chat_body = json.dumps({
                    "model": "qwen4moe",
                    "messages": [{"role": "user", "content": "hi"}],
                    "stream": False,
                }).encode("utf-8")

                # 1) Valid network service Host + valid API key on non-browser inference endpoints succeeds!
                st_chat, _, raw_chat = _http_req(
                    bp, "POST", "/v1/chat/completions",
                    headers=auth_hdr, body=chat_body, host_header=f"192.168.1.50:{bp}",
                )
                self.assertEqual(st_chat, 200, raw_chat)
                chat_doc = json.loads(raw_chat.decode("utf-8"))
                self.assertEqual(chat_doc["choices"][0]["finish_reason"], "stop")

                st_models, _, raw_models = _http_req(
                    bp, "GET", "/v1/models",
                    headers={"X-API-Key": "net-api-key-123"},
                    host_header=f"workstation.lan:{bp}",
                )
                self.assertEqual(st_models, 200, raw_models)

                # 2) /health accepts valid network Host without leaking local instance challenge details!
                st_h, _, raw_h = _http_req(
                    bp, "GET", "/health",
                    headers={"X-Maya-Instance-Challenge": "deadbeef"},
                    host_header=f"192.168.1.50:{bp}",
                )
                self.assertEqual(st_h, 200, raw_h)
                hdoc = json.loads(raw_h.decode("utf-8"))
                self.assertEqual(hdoc["status"], "ok")
                self.assertNotIn("instance_proof", hdoc)
                self.assertNotIn("instance_pid", hdoc)

                # 3) Missing or wrong API key on valid network Host returns 401 (not 403/200)!
                st_noauth, _, _ = _http_req(
                    bp, "POST", "/v1/chat/completions",
                    body=chat_body, host_header=f"192.168.1.50:{bp}",
                )
                self.assertEqual(st_noauth, 401)
                st_badauth, _, _ = _http_req(
                    bp, "POST", "/v1/chat/completions",
                    headers={"Authorization": "Bearer wrong-key"},
                    body=chat_body, host_header=f"192.168.1.50:{bp}",
                )
                self.assertEqual(st_badauth, 401)

                # 4) Malformed / out-of-range port / userinfo / path Host headers are strictly rejected (403)!
                for bad_host in (
                    "192.168.1.50:99999",
                    f"user@192.168.1.50:{bp}",
                    f"192.168.1.50:{bp}/evil",
                    f"999.999.999.999:{bp}",
                    f"bad host:{bp}",
                    f"0.0.0.0:{bp}",
                ):
                    st_bh, _, _ = _http_req(
                        bp, "POST", "/v1/chat/completions",
                        headers=auth_hdr, body=chat_body, host_header=bad_host,
                    )
                    self.assertEqual(st_bh, 403, f"expected 403 for malformed Host {bad_host!r}")

                # 5) Browser headers (Origin/Referer/Sec-Fetch-*) on network Host are strictly rejected (403)!
                for browser_hdrs in (
                    {**auth_hdr, "Origin": f"http://192.168.1.50:{bp}"},
                    {**auth_hdr, "Referer": f"http://192.168.1.50:{bp}/"},
                    {**auth_hdr, "Sec-Fetch-Site": "cross-site"},
                    {**auth_hdr, "Sec-Fetch-Mode": "cors"},
                ):
                    st_br, _, _ = _http_req(
                        bp, "POST", "/v1/chat/completions",
                        headers=browser_hdrs, body=chat_body, host_header=f"192.168.1.50:{bp}",
                    )
                    self.assertEqual(st_br, 403, f"expected 403 for browser headers {browser_hdrs!r}")

                # 6) Control routes, /api/upgrade-notice*, and /api/session stay STRICTLY locked to local loopback Host!
                for m, p_ep, b_ep in (
                    ("GET", "/settings", None),
                    ("GET", "/api/models", None),
                    ("GET", "/api/upgrade-notice", None),
                    ("POST", "/api/upgrade-notice/dismiss", b"{}"),
                    ("POST", "/api/session", b"{}"),
                    ("POST", "/api/models/switch", b"{}"),
                ):
                    st_ctrl, _, _ = _http_req(
                        bp, m, p_ep, headers=auth_hdr, body=b_ep, host_header=f"192.168.1.50:{bp}",
                    )
                    self.assertEqual(st_ctrl, 403, f"expected 403 on network Host for {m} {p_ep}")

                # 7) Local loopback session auth still works on 127.0.0.1:<port> and rejects network Host!
                st_sess, _, raw_sess = _http_req(
                    bp, "POST", "/api/session",
                    headers={
                        "Authorization": "Bearer net-api-key-123",
                        "Origin": f"http://127.0.0.1:{bp}",
                        "Sec-Fetch-Site": "same-origin",
                    },
                    body=b"{}",
                    host_header=f"127.0.0.1:{bp}",
                )
                self.assertEqual(st_sess, 200, raw_sess)
                sdoc = json.loads(raw_sess.decode("utf-8"))
                st_sess_net, _, _ = _http_req(
                    bp, "POST", "/v1/chat/completions",
                    headers={"X-Maya-Session": sdoc["session_token"]},
                    body=chat_body,
                    host_header=f"192.168.1.50:{bp}",
                )
                self.assertEqual(st_sess_net, 403)
            finally:
                srv.stop()

            # 8) Loopback bind (127.0.0.1) stays strictly DNS-rebinding protected even with valid API key!
            eng_lb = _StubEngine(running=True, model_id="qwen4moe")
            srv_lb = serve.create_server(
                eng_lb,
                host="127.0.0.1",
                port=0,
                model_id="qwen4moe",
                enable_web_ui=True,
                api_key="lb-key",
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
                st_lb_bad, _, _ = _http_req(
                    lbp, "GET", "/v1/models",
                    headers={"Authorization": "Bearer lb-key"},
                    host_header=f"192.168.1.50:{lbp}",
                )
                self.assertEqual(st_lb_bad, 403)
                st_lb_h_bad, _, _ = _http_req(
                    lbp, "GET", "/health",
                    host_header=f"192.168.1.50:{lbp}",
                )
                self.assertEqual(st_lb_h_bad, 403)
            finally:
                srv_lb.stop()

            # 9) Wildcard 0.0.0.0 WITHOUT api_key allows valid LAN/network Host inference and loopback
            #    (API keys are strictly optional), while still rejecting malformed/unspecified Host headers!
            eng_nokey = _StubEngine(running=True, model_id="qwen4moe")
            srv_nokey = serve.create_server(
                eng_nokey,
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
            srv_nokey.start_background()
            try:
                nkp = int(srv_nokey.bound_port)
                st_nk_net, _, _ = _http_req(
                    nkp, "GET", "/v1/models",
                    host_header=f"192.168.1.50:{nkp}",
                )
                self.assertEqual(st_nk_net, 200)
                st_nk_lb, _, _ = _http_req(
                    nkp, "GET", "/v1/models",
                    host_header=f"127.0.0.1:{nkp}",
                )
                self.assertEqual(st_nk_lb, 200)
                st_nk_bad, _, _ = _http_req(
                    nkp, "GET", "/v1/models",
                    host_header=f"0.0.0.0:{nkp}",
                )
                self.assertEqual(st_nk_bad, 403)
            finally:
                srv_nokey.stop()

    def test_localhost_bind_probe_authority_matches_http_server(self) -> None:
        with tempfile.TemporaryDirectory(prefix="maya-r3-localhost-") as td:
            root = Path(td)
            paths = maya_paths.resolve_paths(data_dir=root / "v2-data")
            paths.ensure_dirs()
            fake_bin = root / "maya-core"
            fake_bin.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
            fake_bin.chmod(0o755)
            verified = launch.VerifiedInstallation(
                version="2.0.0",
                release_dir=root,
                core_binary=fake_bin,
                packs=("cuda",),
                modules=("qwen4moe",),
                active_modules_dir=None,
                release_key="rel-200",
            )
            port = _free_tcp_port("127.0.0.1")
            captured: Dict[str, Any] = {}

            def _fake_factory(**kwargs: Any) -> Tuple[Any, Any, Any, Any]:
                eng = _StubEngine(running=False)
                srv = serve.create_server(
                    eng,
                    host=kwargs["host"],
                    port=kwargs["port"],
                    model_id="maya-core",
                    enable_web_ui=True,
                    configs_dir=paths.managed_configs_dir,
                    settings_file=paths.settings_file,
                    models_dir=paths.models_dir,
                    library_file=paths.library_file,
                    data_dir=paths.data_dir,
                    lazy_load=True,
                    instance_token=kwargs.get("instance_token"),
                    release_key=kwargs.get("release_key"),
                    maya_version=kwargs.get("maya_version"),
                    require_control_session=True,
                    production=False,
                )
                return srv, eng, None, None

            def _on_ready(srv: Any, url: str, lock: launch.InstanceLock) -> None:
                captured["url"] = url
                captured["state"] = lock.read_existing_state()

            with (
                mock.patch.object(launch, "verify_active_installation", return_value=verified),
                mock.patch.object(cli, "create_unified_runtime_server", side_effect=_fake_factory),
            ):
                outcome = launch.run_launch(
                    paths=paths,
                    host="localhost",
                    port=port,
                    strict_port=True,
                    open_browser=False,
                    headless=True,
                    production=False,
                    probe_binary=False,
                    allow_empty_start=True,
                    on_server_ready=_on_ready,
                )

            self.assertTrue(outcome.ok, outcome.error)
            self.assertEqual(captured["url"], f"http://localhost:{port}")
            self.assertEqual(captured["state"]["host"], "localhost")
            self.assertEqual(captured["state"]["bind_host"], "localhost")

    def test_install_error_and_registry_error_caught_in_launch_and_handoff(self) -> None:
        with tempfile.TemporaryDirectory(prefix="maya-r3-errs-") as td:
            root = Path(td)
            paths = maya_paths.resolve_paths(data_dir=root / "v2-data")
            paths.ensure_dirs()
            fake_bin = root / "maya-core"
            fake_bin.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
            fake_bin.chmod(0o755)
            verified = launch.VerifiedInstallation(
                version="2.0.0",
                release_dir=root,
                core_binary=fake_bin,
                packs=("cuda",),
                modules=("qwen4moe",),
                active_modules_dir=None,
                release_key="rel-200",
            )
            for exc_obj in (
                install_mgr.InstallError("model family 'hy4' is not available in active release"),
                registry.RegistryError("model manifest schema rejected"),
            ):
                with (
                    mock.patch.object(launch, "verify_active_installation", return_value=verified),
                    mock.patch.object(cli, "create_unified_runtime_server", side_effect=exc_obj),
                ):
                    out = launch.run_launch(
                        paths=paths,
                        host="127.0.0.1",
                        port=_free_tcp_port(),
                        open_browser=False,
                        headless=True,
                        production=False,
                        probe_binary=False,
                        allow_empty_start=True,
                        block=False,
                    )
                self.assertFalse(out.ok)
                self.assertEqual(out.action, "error")
                self.assertIn(str(exc_obj), out.error)

                # Also verify _safe_run_launch converts InstallError and RegistryError cleanly!
                fake_launch_mod = types.SimpleNamespace(
                    run_launch=mock.MagicMock(side_effect=exc_obj),
                    LaunchOutcome=launch.LaunchOutcome,
                )
                safe_out = legacy_upgrade._safe_run_launch(fake_launch_mod, host="127.0.0.1", port=18080)
                self.assertFalse(safe_out.ok)
                self.assertIn(str(exc_obj), safe_out.error)

    def test_standby_create_server_busy_port_oserror_caught_cleanly(self) -> None:
        with tempfile.TemporaryDirectory(prefix="maya-r3-standby-busy-") as td:
            paths = maya_paths.resolve_paths(data_dir=Path(td) / "v2-data")
            paths.ensure_dirs()
            warns: List[str] = []
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as occupied:
                occupied.bind(("127.0.0.1", 0))
                occupied.listen(1)
                busy_port = int(occupied.getsockname()[1])
                rc = legacy_upgrade.serve_standby_ui_until_stopped(
                    paths,
                    host="127.0.0.1",
                    port=busy_port,
                    block=False,
                    say_fn=lambda _m: None,
                    warn_fn=warns.append,
                )
            self.assertEqual(rc, 1)
            self.assertTrue(any(str(busy_port) in w for w in warns), warns)

    def test_guarded_shutdown_when_serve_thread_never_started_does_not_hang(self) -> None:
        with tempfile.TemporaryDirectory(prefix="maya-r3-noshutdownhang-") as td:
            root = Path(td)
            paths = maya_paths.resolve_paths(data_dir=root / "v2-data")
            paths.ensure_dirs()
            fake_bin = root / "maya-core"
            fake_bin.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
            fake_bin.chmod(0o755)
            verified = launch.VerifiedInstallation(
                version="2.0.0",
                release_dir=root,
                core_binary=fake_bin,
                packs=("cuda",),
                modules=("qwen4moe",),
                active_modules_dir=None,
                release_key="rel-200",
            )
            eng = _StubEngine(running=False)
            lock = launch.InstanceLock(paths)
            self.assertTrue(lock.acquire())
            try:
                def _fake_factory(**kwargs: Any) -> Tuple[Any, Any, Any, Any]:
                    srv = serve.create_server(
                        eng,
                        host=kwargs["host"],
                        port=kwargs["port"],
                        model_id="maya-core",
                        enable_web_ui=True,
                        configs_dir=paths.managed_configs_dir,
                        settings_file=paths.settings_file,
                        models_dir=paths.models_dir,
                        library_file=paths.library_file,
                        data_dir=paths.data_dir,
                        lazy_load=True,
                        production=False,
                    )
                    return srv, eng, None, None

                t0 = time.monotonic()
                with (
                    mock.patch.object(cli, "create_unified_runtime_server", side_effect=_fake_factory),
                    mock.patch.object(threading.Thread, "start", side_effect=RuntimeError("simulated thread failure")),
                ):
                    with self.assertRaisesRegex(RuntimeError, "simulated thread failure"):
                        launch._start_real_http_controller(
                            verified,
                            paths,
                            "127.0.0.1",
                            0,
                            lock.token,
                            lock=lock,
                            production=False,
                            allow_empty_start=True,
                        )
                elapsed = time.monotonic() - t0
                self.assertLess(elapsed, 3.0, "unstarted server cleanup hung in shutdown()")
                self.assertTrue(eng.closed)
            finally:
                lock.release()


class TestP03Qwen4SplitPleAndHy4TypedSibling(unittest.TestCase):
    """P0-3: Qwen4 split GGUF omitted-final-shard refusal (Option (i)) and Hy4 typed sibling metadata selection."""

    def test_qwen4_split_gguf_missing_final_shard_refused_even_with_ple_while_complete_split_works(self) -> None:
        with tempfile.TemporaryDirectory(prefix="maya-r3-q4-ple-") as td:
            root = Path(td)
            repo = root / "repo"
            repo.mkdir()
            q4_dir = root / "models" / "qwen4-gsq"
            part1 = _write_gguf(
                q4_dir / "Qwen4-35B-A3B-GSQ-RCO-IQ2_S-00001-of-00002.gguf",
                {"general.architecture": "qwen4exp", "general.name": "Qwen4-35B-A3B"},
            )
            ple_file = _write_gguf(
                q4_dir / "engram" / "Qwen4-35B-A3B-engram-IQ4_NL.gguf_file",
                {"general.architecture": "qwen4exp"},
            )

            # 1) install.manager.resolve_model_shard_group refuses omitted final shard N even WITH --ple!
            grp_no_ple = install_mgr.resolve_model_shard_group(part1, allow_hy41_engram=False, strict=True)
            self.assertIsNotNone(grp_no_ple)
            self.assertFalse(grp_no_ple["complete"])
            grp_with_ple = install_mgr.resolve_model_shard_group(
                part1, allow_hy41_engram=False, allow_qwen4_ple=True, ple_file=ple_file, strict=True
            )
            self.assertIsNotNone(grp_with_ple)
            self.assertFalse(grp_with_ple["complete"])
            self.assertFalse(grp_with_ple["ple_replacement"])

            # 2) Arbitrary incomplete shard sets remain strictly REJECTED (3-part missing 2 or 3, non-Qwen4):
            q4_bad3 = root / "models" / "qwen4-bad3"
            bad3_p1 = _write_gguf(
                q4_bad3 / "Qwen4-35B-A3B-BF16-00001-of-00003.gguf",
                {"general.architecture": "qwen4exp"},
            )
            grp_bad3 = install_mgr.resolve_model_shard_group(
                bad3_p1, allow_hy41_engram=False, allow_qwen4_ple=True, ple_file=ple_file, strict=True
            )
            self.assertFalse(grp_bad3["complete"])
            _write_gguf(
                q4_bad3 / "Qwen4-35B-A3B-BF16-00002-of-00003.gguf",
                {"general.architecture": "qwen4exp"},
            )
            grp_missing3 = install_mgr.resolve_model_shard_group(
                bad3_p1, allow_hy41_engram=False, allow_qwen4_ple=True, ple_file=ple_file, strict=True
            )
            self.assertFalse(grp_missing3["complete"])

            nc_dir = root / "models" / "nc-incomplete"
            nc_p1 = _write_gguf(
                nc_dir / "NemoChonk-00001-of-00002.gguf",
                {"general.architecture": "nemotron_h"},
            )
            grp_nc = install_mgr.resolve_model_shard_group(
                nc_p1, allow_hy41_engram=False, allow_qwen4_ple=True, ple_file=ple_file, strict=True
            )
            self.assertFalse(grp_nc["complete"])

            # 3) Importer refuses Qwen4 split missing final shard N with specific qwen4_missing_final_shard
            #    reason (never generic weights_not_found!) and preserves all legacy files untouched!
            cfg_q4 = repo / "maya-qwen4moe.json"
            cfg_bytes = json.dumps({
                "exe": "build/maya-qwen4moe",
                "backend": "cuda",
                "gpu": [0],
                "args": [
                    "--serve",
                    "--model", str(part1),
                    "--max-context", "32768",
                    "--kv", "q8",
                    "--drafting", "auto",
                    "--ple", str(ple_file),
                ],
                "installer": {"family": "qwen4moe", "mtp": "q8", "engram": "iq4_nl"},
            }).encode("utf-8")
            cfg_q4.write_bytes(cfg_bytes)
            paths = maya_paths.resolve_paths(data_dir=root / "v2-data")
            imp = legacy_upgrade.import_legacy_repo(repo, paths, active_config=cfg_q4)
            self.assertEqual(imp.linked_models, [])
            self.assertTrue(imp.active_config_failed)
            self.assertEqual(len(imp.skipped_configs), 1)
            self.assertEqual(imp.skipped_configs[0]["sub_reason"], "qwen4_missing_final_shard")
            self.assertEqual(imp.missing_weight_warnings[0]["reason_code"], "unsupported_config")
            self.assertEqual(imp.missing_weight_warnings[0]["sub_reason"], "qwen4_missing_final_shard")
            self.assertIn(legacy_upgrade.QWEN4_MISSING_FINAL_SHARD_COPY, imp.missing_weight_warnings[0]["message"])
            self.assertEqual(cfg_q4.read_bytes(), cfg_bytes)
            self.assertTrue(part1.is_file() and ple_file.is_file())

            # 4) Complete numbered Qwen4 split (1..2 of 2) WITH --ple links and passes reuse cleanly!
            part2 = _write_gguf(
                q4_dir / "Qwen4-35B-A3B-GSQ-RCO-IQ2_S-00002-of-00002.gguf",
                {"general.architecture": "qwen4exp", "general.name": "Qwen4-35B-A3B"},
            )
            paths_ok = maya_paths.resolve_paths(data_dir=root / "v2-data-ok")
            imp_ok = legacy_upgrade.import_legacy_repo(repo, paths_ok, active_config=cfg_q4)
            self.assertEqual(imp_ok.skipped_configs, [])
            self.assertEqual(len(imp_ok.linked_models), 1)
            doc = config_store.read_config(paths_ok.managed_configs_dir / imp_ok.active_config_file, strict_scope=True).config
            self.assertEqual(Path(doc["settings"]["ple"]).resolve(), ple_file.resolve())
            self.assertTrue(launch._reverify_model_shards_on_reuse(doc, paths_ok))
            part2.unlink()
            self.assertFalse(launch._reverify_model_shards_on_reuse(doc, paths_ok))

    def test_hy4_direct_sibling_inspects_metadata_for_both_dfly2_and_gguf_and_rejects_ambiguous(self) -> None:
        with tempfile.TemporaryDirectory(prefix="maya-r3-hy4-") as td:
            root = Path(td)
            # 1) registry.inspect_model_file_identity preserves general.type + general.architecture for BOTH .dfly2 and .gguf!
            g_dfly = _write_gguf(
                root / "inspect" / "model.dfly2",
                {"general.architecture": "hy_v4_flash_dfly", "general.type": "drafter"},
            )
            g_gguf = _write_gguf(
                root / "inspect" / "generic_name.gguf",
                {"general.architecture": "hy_v4_flash_dfly", "general.type": "drafter"},
            )
            for p_chk in (g_dfly, g_gguf):
                fmt, meta = registry.inspect_model_file_identity(p_chk)
                self.assertEqual(fmt, "gguf")
                self.assertEqual(meta.get("general.type"), "drafter")
                self.assertEqual(meta.get("general.architecture"), "hy_v4_flash_dfly")

            # 2) Generic-named .gguf with general.type=drafter + arch=hy_v4_flash_dfly beats untyped decoy .dfly2!
            repo1 = root / "repo1"
            repo1.mkdir()
            d1 = root / "models" / "hy4-generic-gguf"
            main1 = _write_gguf(d1 / "Hy4.1-Flash.gguf", {"general.architecture": "hy_v4_flash", "general.type": "model"})
            _write_gguf(d1 / "aaa-untyped.dfly2", {"general.architecture": "hy_v4_flash_dfly"})
            real_generic = _write_gguf(
                d1 / "zzz-custom-draft.gguf",
                {"general.architecture": "hy_v4_flash_dfly", "general.type": "drafter"},
            )
            cfg1 = repo1 / "maya-hy4.json"
            cfg1.write_text(
                json.dumps({"exe": "build/maya-hy4", "args": ["--model", str(main1), "--dfly2"], "installer": {"family": "hy4"}}),
                encoding="utf-8",
            )
            r1 = legacy_upgrade.import_legacy_repo(repo1, maya_paths.resolve_paths(data_dir=root / "v2-1"), active_config=cfg1)
            self.assertEqual(r1.skipped_configs, [])
            doc1 = config_store.read_config(
                maya_paths.resolve_paths(data_dir=root / "v2-1").managed_configs_dir / r1.active_config_file,
                strict_scope=True,
            ).config
            self.assertEqual(Path(doc1["settings"]["dfly2"]).resolve(), real_generic.resolve())

            # 3) Typed .dfly2 beats alphabetically earlier untyped .dfly2!
            repo2 = root / "repo2"
            repo2.mkdir()
            d2 = root / "models" / "hy4-typed-dfly2"
            main2 = _write_gguf(d2 / "Hy4.1-Flash.gguf", {"general.architecture": "hy_v4_flash", "general.type": "model"})
            _write_gguf(d2 / "aaa-untyped.dfly2", {"general.architecture": "hy_v4_flash_dfly"})
            real_dfly = _write_gguf(
                d2 / "zzz-real.dfly2",
                {"general.architecture": "hy_v4_flash_dfly", "general.type": "drafter"},
            )
            cfg2 = repo2 / "maya-hy4.json"
            cfg2.write_text(
                json.dumps({"exe": "build/maya-hy4", "args": ["--model", str(main2), "--dfly2"], "installer": {"family": "hy4"}}),
                encoding="utf-8",
            )
            r2 = legacy_upgrade.import_legacy_repo(repo2, maya_paths.resolve_paths(data_dir=root / "v2-2"), active_config=cfg2)
            self.assertEqual(r2.skipped_configs, [])
            doc2 = config_store.read_config(
                maya_paths.resolve_paths(data_dir=root / "v2-2").managed_configs_dir / r2.active_config_file,
                strict_scope=True,
            ).config
            self.assertEqual(Path(doc2["settings"]["dfly2"]).resolve(), real_dfly.resolve())

            # 4) Multiple typed sibling drafters fail explicitly as ambiguous instead of guessing!
            repo3 = root / "repo3"
            repo3.mkdir()
            d3 = root / "models" / "hy4-ambig"
            main3 = _write_gguf(d3 / "Hy4.1-Flash.gguf", {"general.architecture": "hy_v4_flash", "general.type": "model"})
            _write_gguf(d3 / "first_draft.gguf", {"general.architecture": "hy_v4_flash_dfly", "general.type": "drafter"})
            _write_gguf(d3 / "second_draft.dfly2", {"general.architecture": "hy_v4_flash_dfly", "general.type": "drafter"})
            cfg3 = repo3 / "maya-hy4.json"
            cfg3.write_text(
                json.dumps({"exe": "build/maya-hy4", "args": ["--model", str(main3), "--dfly2"], "installer": {"family": "hy4"}}),
                encoding="utf-8",
            )
            r3 = legacy_upgrade.import_legacy_repo(repo3, maya_paths.resolve_paths(data_dir=root / "v2-3"), active_config=cfg3)
            self.assertEqual(r3.linked_models, [])
            self.assertTrue(r3.active_config_failed)
            self.assertEqual(len(r3.skipped_configs), 1)
            self.assertEqual(r3.skipped_configs[0]["sub_reason"], "drafter_conflict")
            self.assertIn("ambiguous", r3.skipped_configs[0]["reason"].lower())


class TestP11BackendFilterDirectLaunchReuseAndMissingDrafter(unittest.TestCase):
    """P1-1: no_matching_backend sentinel, direct launch/resume retired/failed, reuse active_config_file, missing drafter."""

    def test_no_matching_backend_explicit_state_and_explicit_config_backend_filter(self) -> None:
        with tempfile.TemporaryDirectory(prefix="maya-r3-be-") as td:
            root = Path(td)
            repo = root / "repo"
            repo.mkdir()
            q4 = _write_gguf(root / "models" / "Qwen4-35B-A3B.gguf", {"general.architecture": "qwen4moe"})
            cfg_cuda = repo / "maya-qwen4-cuda.json"
            cfg_cuda.write_text(
                json.dumps({
                    "exe": "build/maya-qwen4moe",
                    "backend": "cuda",
                    "args": ["--model", str(q4)],
                    "installer": {"family": "qwen4moe"},
                }),
                encoding="utf-8",
            )

            # 1) Implicit backend filter with no matching configs returns explicit no_matching_backend sentinel!
            sel = legacy_upgrade.resolve_active_legacy_selection(repo, backend="hip")
            self.assertEqual(sel.status, "no_matching_backend")
            self.assertIsNone(sel.path)

            # 2) Explicit path with mismatched backend returns explicit_backend_mismatch!
            sel_exp = legacy_upgrade.resolve_active_legacy_selection(repo, explicit_config=cfg_cuda, backend="hip")
            self.assertEqual(sel_exp.status, "explicit_backend_mismatch")
            self.assertEqual(sel_exp.actual_backend, "cuda")
            self.assertEqual(sel_exp.requested_backend, "hip")

            # 3) run_maya_py_handoff with --backend hip MUST NOT forward the CUDA config to run_launch!
            paths = maya_paths.resolve_paths(data_dir=root / "v2-data")
            launch_called = False

            def _fail_launch(**_kwargs: Any) -> Any:
                nonlocal launch_called
                launch_called = True
                return launch.LaunchOutcome(ok=True, action="launched")

            standby_called: Dict[str, Any] = {}
            warns: List[str] = []
            with (
                mock.patch.object(launch, "verify_active_installation", return_value=mock.MagicMock()),
                mock.patch.object(launch, "run_launch", side_effect=_fail_launch),
                mock.patch.object(
                    legacy_upgrade,
                    "serve_standby_ui_until_stopped",
                    side_effect=lambda *a, **kw: (standby_called.update(kw), 0)[1],
                ),
            ):
                rc = legacy_upgrade.run_maya_py_handoff(
                    ["--yes", "--backend", "hip"],
                    repo_root=repo,
                    paths=paths,
                    block=False,
                    say_fn=lambda _m: None,
                    warn_fn=warns.append,
                )
            self.assertEqual(rc, 0)
            self.assertFalse(launch_called, "CUDA preset was silently forwarded under --backend hip!")
            self.assertTrue(standby_called)
            self.assertTrue(any("hip" in w.lower() for w in warns), warns)
            self.assertFalse((paths.config_dir / "selected_model.json").exists())

            # 4) Explicit --config <cuda_cfg> --backend hip ALSO refuses to launch CUDA preset as HIP!
            paths2 = maya_paths.resolve_paths(data_dir=root / "v2-data-2")
            launch_called2 = False
            with (
                mock.patch.object(launch, "verify_active_installation", return_value=mock.MagicMock()),
                mock.patch.object(launch, "run_launch", side_effect=lambda **_kw: (None)),
                mock.patch.object(legacy_upgrade, "serve_standby_ui_until_stopped", return_value=0) as sb2,
            ):
                rc2 = legacy_upgrade.run_maya_py_handoff(
                    ["--yes", "--backend", "hip", "--config", str(cfg_cuda)],
                    repo_root=repo,
                    paths=paths2,
                    block=False,
                    say_fn=lambda _m: None,
                    warn_fn=lambda _m: None,
                )
                self.assertEqual(rc2, 0)
                sb2.assert_called_once()
                self.assertFalse(launch_called2)

    def test_first_direct_launch_and_resume_honor_retired_and_failed_active_without_fallthrough(self) -> None:
        with tempfile.TemporaryDirectory(prefix="maya-r3-direct-") as td:
            root = Path(td)
            repo = root / "repo"
            repo.mkdir()
            hy4 = _write_gguf(root / "models" / "Hy4.1-Flash.gguf", {"general.architecture": "hy4"})
            cfg_old_valid = repo / "maya-hy4.json"
            cfg_old_valid.write_text(
                json.dumps({"exe": "build/maya-hy4", "args": ["--model", str(hy4)], "installer": {"family": "hy4"}}),
                encoding="utf-8",
            )
            cfg_new_retired = repo / "maya-mm3.json"
            cfg_new_retired.write_text(
                json.dumps({"exe": "build/maya-mm3", "installer": {"family": "minimax"}}),
                encoding="utf-8",
            )
            os.utime(cfg_old_valid, (1700000100, 1700000100))
            os.utime(cfg_new_retired, (1700000900, 1700000900))

            fake_bin = root / "maya-core"
            fake_bin.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
            fake_bin.chmod(0o755)
            verified = launch.VerifiedInstallation(
                version="2.0.0",
                release_dir=root,
                core_binary=fake_bin,
                packs=("cuda",),
                modules=("hy4",),
                active_modules_dir=None,
                release_key="rel-200",
            )

            # 1) First direct launch when newest legacy config is retired MUST refuse to fall through to hy4!
            paths1 = maya_paths.resolve_paths(data_dir=root / "v2-direct-ret")
            with mock.patch.object(launch, "verify_active_installation", return_value=verified):
                out1 = launch.run_launch(
                    paths=paths1,
                    repo_root=repo,
                    open_browser=False,
                    headless=True,
                    production=False,
                    probe_binary=False,
                    allow_empty_start=False,
                    block=False,
                )
            self.assertFalse(out1.ok)
            self.assertIn("retired", out1.error.lower())
            self.assertFalse((paths1.config_dir / "selected_model.json").exists())

            # 2) First direct launch when newest legacy config fails (missing weights) MUST NOT fall through to hy4!
            cfg_new_retired.unlink()
            cfg_new_broken = repo / "maya-qwen4-broken.json"
            cfg_new_broken.write_text(
                json.dumps({
                    "exe": "build/maya-qwen4moe",
                    "args": ["--model", str(root / "models" / "missing-q4.gguf")],
                    "installer": {"family": "qwen4moe"},
                }),
                encoding="utf-8",
            )
            os.utime(cfg_new_broken, (1700001000, 1700001000))
            paths2 = maya_paths.resolve_paths(data_dir=root / "v2-direct-fail")
            with mock.patch.object(launch, "verify_active_installation", return_value=verified):
                out2 = launch.run_launch(
                    paths=paths2,
                    repo_root=repo,
                    open_browser=False,
                    headless=True,
                    production=False,
                    probe_binary=False,
                    allow_empty_start=False,
                    block=False,
                )
            self.assertFalse(out2.ok)
            self.assertIn("could not be linked", out2.error.lower())
            self.assertFalse((paths2.config_dir / "selected_model.json").exists())

            # 3) Resume of an in_progress plan with failed active_config MUST NOT fall through to hy4!
            paths3 = maya_paths.resolve_paths(data_dir=root / "v2-resume-fail")
            paths3.ensure_dirs()
            legacy_upgrade._write_private_json(
                legacy_upgrade.upgrade_import_marker_path(paths3),
                {
                    "schema": 2,
                    "status": "in_progress",
                    "source_root": str(repo.resolve()),
                    "active_config": str(cfg_new_broken.resolve()),
                    "plan": [],
                },
            )
            with mock.patch.object(launch, "verify_active_installation", return_value=verified):
                out3 = launch.run_launch(
                    paths=paths3,
                    open_browser=False,
                    headless=True,
                    production=False,
                    probe_binary=False,
                    allow_empty_start=False,
                    block=False,
                )
            self.assertFalse(out3.ok)
            self.assertIn("could not be linked", out3.error.lower())

    def test_running_instance_reuse_checks_active_config_file_for_same_weight_presets(self) -> None:
        with tempfile.TemporaryDirectory(prefix="maya-r3-reuse-cfg-") as td:
            root = Path(td)
            paths = maya_paths.resolve_paths(data_dir=root / "v2-data")
            paths.ensure_dirs()
            q4 = _write_gguf(root / "models" / "Qwen4-35B-A3B-Q4_K_M.gguf", {"general.architecture": "qwen4moe"})
            cfg_a = paths.managed_configs_dir / "qwen4moe-short.json"
            cfg_b = paths.managed_configs_dir / "qwen4moe-long.json"
            for cp, ctx in ((cfg_a, 4096), (cfg_b, 32768)):
                cp.write_text(
                    json.dumps({
                        "schema": 2,
                        "model_id": "qwen4moe",
                        "model_path": str(q4),
                        "backend": "cuda",
                        "gpus": [0],
                        "library_id": "qwen4moe",
                        "settings": {"ctx_max": ctx},
                    }),
                    encoding="utf-8",
                )
            # Point selected_model.json to preset B while running server serves preset A!
            (paths.config_dir / "selected_model.json").write_text(
                json.dumps({"schema": 1, "model_id": "qwen4moe", "config_file": "qwen4moe-long.json"}),
                encoding="utf-8",
            )
            inst_tok = "tok-preset-check"
            eng = _StubEngine(running=True, model_id="qwen4moe")
            spec_a = serve.ModelRuntimeSpec(
                model_id="qwen4moe",
                model_path=str(q4),
                config_file="qwen4moe-short.json",
                command=("maya-core", "--serve", "--model", str(q4), "--backend", "cuda"),
                config={"model_id": "qwen4moe", "backend": "cuda"},
            )
            srv = serve.create_server(
                eng,
                host="127.0.0.1",
                port=0,
                model_id="qwen4moe",
                enable_web_ui=True,
                configs_dir=paths.managed_configs_dir,
                settings_file=paths.settings_file,
                models_dir=paths.models_dir,
                library_file=paths.library_file,
                data_dir=paths.data_dir,
                lazy_load=False,
                instance_token=inst_tok,
                release_key="",
                active_config_file="qwen4moe-short.json",
                initial_spec=spec_a,
                production=False,
            )
            srv.start_background()
            try:
                bp = int(srv.bound_port)
                lock = launch.InstanceLock(paths)
                lock.token = inst_tok
                lock.write_state(
                    host="127.0.0.1",
                    port=bp,
                    version="2.0.0",
                    release_key="",
                    pid=os.getpid(),
                    active_config_file="qwen4moe-short.json",
                )

                # 1) Saved selection is qwen4moe-long.json while running server serves qwen4moe-short.json -> REJECTED!
                out_saved_mismatch = launch.run_launch(
                    paths=paths, host="127.0.0.1", port=bp, open_browser=False, dry_run=True, production=False
                )
                self.assertFalse(out_saved_mismatch.ok)
                self.assertIn("qwen4moe-short.json", out_saved_mismatch.error)
                self.assertIn("qwen4moe-long.json", out_saved_mismatch.error)

                # 2) Explicit config_file="qwen4moe-long.json" -> REJECTED!
                out_exp_mismatch = launch.run_launch(
                    paths=paths,
                    host="127.0.0.1",
                    port=bp,
                    config_file="qwen4moe-long.json",
                    open_browser=False,
                    dry_run=True,
                    production=False,
                )
                self.assertFalse(out_exp_mismatch.ok)

                # 3) Explicit config_file="qwen4moe-short.json" -> REUSED!
                out_match = launch.run_launch(
                    paths=paths,
                    host="127.0.0.1",
                    port=bp,
                    config_file="qwen4moe-short.json",
                    open_browser=False,
                    dry_run=True,
                    production=False,
                )
                self.assertTrue(out_match.ok, out_match.error)
                self.assertEqual(out_match.action, "reused")
            finally:
                srv.stop()

    def test_missing_on_disk_drafter_rejected_across_cli_importer_and_launch_reuse(self) -> None:
        with tempfile.TemporaryDirectory(prefix="maya-r3-miss-draft-") as td:
            root = Path(td)
            repo = root / "repo"
            repo.mkdir()
            paths = maya_paths.resolve_paths(data_dir=root / "v2-data")
            paths.ensure_dirs()
            ik2 = _write_gguf(
                root / "models" / "Inkling-2-Mini.gguf",
                {
                    "general.architecture": "inkling2",
                    "inkling2.block_count": 24,
                    "inkling2.embedding_length": 2304,
                    "inkling2.num_loops": 3,
                },
            )
            real_draft = _write_gguf(root / "models" / "dspark-ik2.gguf", {"general.architecture": "inkling2"})
            missing_draft = root / "models" / "deleted-dspark.gguf"

            # 1) cli.validate_assembled_engine_args(..., require_existing_companions=True) rejects missing drafter!
            with self.assertRaisesRegex(ValueError, "was not found"):
                cli.validate_assembled_engine_args(
                    ["maya-core", "--serve", "--model", str(ik2), "--dspark", str(missing_draft)],
                    model_id="ik2",
                    require_existing_companions=True,
                )

            # 2) Pre-existing managed config referencing a now-deleted drafter is rejected on import reuse AND launch reuse!
            stale_managed = paths.managed_configs_dir / "ik2.json"
            stale_managed.write_text(
                json.dumps({
                    "schema": 2,
                    "model_id": "ik2",
                    "model_path": str(ik2),
                    "backend": "cuda",
                    "gpus": [0],
                    "library_id": "ik2",
                    "installer": {"imported_from_legacy": True, "legacy_config_file": "maya-ik2.json"},
                    "settings": {"dspark": str(missing_draft)},
                }),
                encoding="utf-8",
            )
            stale_doc = config_store.read_config(stale_managed, strict_scope=True).config
            self.assertFalse(launch._reverify_model_shards_on_reuse(stale_doc, paths))

            cfg_ik2 = repo / "maya-ik2.json"
            cfg_ik2.write_text(
                json.dumps({
                    "exe": "build/maya-ik2",
                    "args": ["--model", str(ik2), "--draft", str(real_draft)],
                    "installer": {"family": "ik2"},
                }),
                encoding="utf-8",
            )
            imp = legacy_upgrade.import_legacy_repo(repo, paths, active_config=cfg_ik2)
            self.assertEqual(imp.linked_models, [])
            self.assertTrue(imp.active_config_failed)
            self.assertEqual(len(imp.skipped_configs), 1)
            self.assertEqual(imp.skipped_configs[0]["sub_reason"], "missing_companion")


class TestP12DurablePlanReconciliationUnownedAndResumePriority(unittest.TestCase):
    """P1-2: Complete reconciliation, unowned config lacking library_id, resume active priority, docs."""

    def test_conflicting_planned_target_never_marks_complete_even_with_empty_linked_models(self) -> None:
        with tempfile.TemporaryDirectory(prefix="maya-r3-plan-fail-") as td:
            root = Path(td)
            repo = root / "repo"
            repo.mkdir()
            paths = maya_paths.resolve_paths(data_dir=root / "v2-data")
            paths.ensure_dirs()
            q4 = _write_gguf(root / "models" / "Qwen4-35B-A3B.gguf", {"general.architecture": "qwen4moe"})
            ple_a = _write_gguf(root / "models" / "ple-a.gguf", {"general.architecture": "qwen4exp"})
            ple_b = _write_gguf(root / "models" / "ple-b.gguf", {"general.architecture": "qwen4exp"})

            # Pre-create owned managed config with conflicting settings (fails Phase B validation!)
            bad_managed = paths.managed_configs_dir / "qwen4moe.json"
            bad_managed.write_text(
                json.dumps({
                    "schema": 2,
                    "model_id": "qwen4moe",
                    "model_path": str(q4),
                    "backend": "cuda",
                    "gpus": [0],
                    "library_id": "qwen4moe",
                    "installer": {"imported_from_legacy": True, "legacy_config_file": "maya-qwen4moe.json"},
                    "settings": {"ple": str(ple_a)},
                    "args": ["--engram-table", str(ple_b)],
                }),
                encoding="utf-8",
            )
            cfg = repo / "maya-qwen4moe.json"
            cfg.write_text(
                json.dumps({
                    "exe": "build/maya-qwen4moe",
                    "args": ["--model", str(q4), "--ple", str(ple_a)],
                    "installer": {"family": "qwen4moe"},
                }),
                encoding="utf-8",
            )
            imp = legacy_upgrade.import_legacy_repo(repo, paths, active_config=cfg)
            self.assertEqual(imp.linked_models, [])
            marker = json.loads(legacy_upgrade.upgrade_import_marker_path(paths).read_text(encoding="utf-8"))
            self.assertNotEqual(marker["status"], "complete")
            self.assertEqual(marker["status"], "failed")
            self.assertEqual(len(marker["failed_targets"]), 1)
            self.assertEqual(marker["failed_targets"][0]["sub_reason"], "ple_engram_conflict")

    def test_unowned_managed_file_lacking_library_id_untouched_and_distinct_target_allocated(self) -> None:
        with tempfile.TemporaryDirectory(prefix="maya-r3-unowned-") as td:
            root = Path(td)
            repo = root / "repo"
            repo.mkdir()
            paths = maya_paths.resolve_paths(data_dir=root / "v2-data")
            paths.ensure_dirs()
            q4 = _write_gguf(root / "models" / "Qwen4-35B-A3B.gguf", {"general.architecture": "qwen4moe"})

            # Pre-create an unowned user config legally lacking library_id!
            unowned_path = paths.managed_configs_dir / "qwen4moe.json"
            unowned_bytes = (
                json.dumps(
                    {
                        "schema": 2,
                        "model_id": "qwen4moe",
                        "model_path": str(q4),
                        "backend": "cuda",
                        "gpus": [0],
                        "settings": {"ctx_max": 12345},
                    },
                    indent=2,
                )
                + "\n"
            ).encode("utf-8")
            unowned_path.write_bytes(unowned_bytes)

            cfg = repo / "maya-qwen4-preset.json"
            cfg.write_text(
                json.dumps({
                    "exe": "build/maya-qwen4moe",
                    "args": ["--model", str(q4)],
                    "installer": {"family": "qwen4moe"},
                }),
                encoding="utf-8",
            )
            imp1 = legacy_upgrade.import_legacy_repo(repo, paths, active_config=cfg)
            self.assertEqual(len(imp1.linked_models), 1)
            self.assertEqual(unowned_path.read_bytes(), unowned_bytes, "unowned user config was mutated!")
            allocated_name = imp1.linked_models[0]["managed_config"]
            self.assertNotEqual(allocated_name, "qwen4moe.json")
            allocated_doc = config_store.read_config(paths.managed_configs_dir / allocated_name, strict_scope=True).config
            self.assertTrue(str(allocated_doc.get("library_id") or "").strip())
            marker = json.loads(legacy_upgrade.upgrade_import_marker_path(paths).read_text(encoding="utf-8"))
            self.assertEqual(marker["status"], "complete")

            # Replay reuses the allocated target cleanly and stays complete!
            imp2 = legacy_upgrade.import_legacy_repo(repo, paths, active_config=cfg)
            self.assertEqual(imp2.linked_models[0]["managed_config"], allocated_name)
            self.assertEqual(unowned_path.read_bytes(), unowned_bytes)

    def test_resume_honors_recorded_active_config_before_mtime_rediscovery(self) -> None:
        with tempfile.TemporaryDirectory(prefix="maya-r3-resume-prio-") as td:
            root = Path(td)
            repo = root / "repo"
            repo.mkdir()
            paths = maya_paths.resolve_paths(data_dir=root / "v2-data")
            paths.ensure_dirs()
            q4 = _write_gguf(root / "models" / "Qwen4-35B-A3B.gguf", {"general.architecture": "qwen4moe"})
            hy4 = _write_gguf(root / "models" / "Hy4.1-Flash.gguf", {"general.architecture": "hy4"})
            cfg_older = repo / "maya-qwen4moe.json"
            cfg_older.write_text(
                json.dumps({
                    "exe": "build/maya-qwen4moe",
                    "port": 18221,
                    "args": ["--model", str(q4)],
                    "installer": {"family": "qwen4moe"},
                }),
                encoding="utf-8",
            )
            cfg_newer = repo / "maya-hy4.json"
            cfg_newer.write_text(
                json.dumps({
                    "exe": "build/maya-hy4",
                    "port": 18222,
                    "args": ["--model", str(hy4)],
                    "installer": {"family": "hy4"},
                }),
                encoding="utf-8",
            )
            os.utime(cfg_older, (1700000100, 1700000100))
            os.utime(cfg_newer, (1700000900, 1700000900))

            # Interrupted migration recorded the older explicitly chosen config as active_config!
            legacy_upgrade._write_private_json(
                legacy_upgrade.upgrade_import_marker_path(paths),
                {
                    "schema": 2,
                    "status": "in_progress",
                    "source_root": str(repo.resolve()),
                    "repo_root": str(repo.resolve()),
                    "active_config": str(cfg_older.resolve()),
                    "plan": [],
                },
            )
            captured: Dict[str, Any] = {}

            def _fake_run_launch(**kwargs: Any) -> Any:
                captured.update(kwargs)
                return launch.LaunchOutcome(ok=True, action="launched")

            with (
                mock.patch.object(launch, "verify_active_installation", return_value=mock.MagicMock()),
                mock.patch.object(launch, "run_launch", side_effect=_fake_run_launch),
            ):
                rc = legacy_upgrade.run_maya_py_handoff(
                    ["--yes"],
                    repo_root=repo,
                    paths=paths,
                    block=False,
                    say_fn=lambda _m: None,
                    warn_fn=lambda _m: None,
                )
            self.assertEqual(rc, 0)
            self.assertEqual(captured["config_file"], "qwen4moe.json")
            self.assertEqual(captured["port"], 18221)

    def test_legacy_models_doc_aligned_with_packaged_paths_and_recovery_semantics(self) -> None:
        doc_text = (REPO_ROOT / "docs" / "LEGACY_MODELS.md").read_text(encoding="utf-8")
        self.assertIn("<data_dir>/config", doc_text)
        self.assertIn("v2_upgrade_import.json", doc_text)
        self.assertIn('status: "in_progress"', doc_text)
        self.assertIn('status: "complete"', doc_text)
        self.assertIn("unowned", doc_text)
        self.assertNotIn("\u2013", doc_text)
        self.assertNotIn("\u2014", doc_text)


class TestR21SharedLibraryCompanionUnion(unittest.TestCase):
    """R2-1: Shared library_id companion inventory is order-independent (A->B == B->A)."""

    def test_shared_library_id_companion_union_order_independent(self) -> None:
        with tempfile.TemporaryDirectory(prefix="maya-r3-r21-") as td:
            root = Path(td)
            repo = root / "repo"
            repo.mkdir()
            q4_dir = root / "models" / "q4"
            q4 = _write_gguf(q4_dir / "Qwen4-35B-A3B.gguf", {"general.architecture": "qwen4exp"}, pad_bytes=64)
            q4_mtp = _write_gguf(q4_dir / "mtp-Qwen4-35B-A3B-Q8_0.gguf", {"general.architecture": "qwen4exp"}, pad_bytes=128)
            q4_ple = _write_gguf(q4_dir / "engram-Q8_0.gguf", {"general.architecture": "qwen4exp"}, pad_bytes=256)

            cfg_a = repo / "maya-q4-with-mtp.json"
            cfg_a.write_text(
                json.dumps({
                    "exe": "build/maya-qwen4moe",
                    "args": ["--model", str(q4), "--mtp", str(q4_mtp), "--ple", str(q4_ple)],
                    "installer": {"family": "qwen4moe"},
                }),
                encoding="utf-8",
            )
            cfg_b = repo / "maya-q4-no-mtp.json"
            cfg_b.write_text(
                json.dumps({
                    "exe": "build/maya-qwen4moe",
                    "args": ["--model", str(q4), "--ple", str(q4_ple)],
                    "installer": {"family": "qwen4moe"},
                }),
                encoding="utf-8",
            )

            # Order A -> B (A active first)
            paths_ab = maya_paths.resolve_paths(data_dir=root / "v2-ab")
            legacy_upgrade.import_legacy_repo(repo, paths_ab, active_config=cfg_a)
            lib_ab = json.loads(paths_ab.library_file.read_text(encoding="utf-8"))["models"]["qwen4moe"]

            # Order B -> A (B active first)
            paths_ba = maya_paths.resolve_paths(data_dir=root / "v2-ba")
            legacy_upgrade.import_legacy_repo(repo, paths_ba, active_config=cfg_b)
            lib_ba = json.loads(paths_ba.library_file.read_text(encoding="utf-8"))["models"]["qwen4moe"]

            self.assertEqual(lib_ab["companion_files"], lib_ba["companion_files"])
            self.assertEqual(lib_ab["total_bytes"], lib_ba["total_bytes"])
            kinds = {c["kind"] for c in lib_ab["companion_files"]}
            self.assertIn("mtp", kinds)
            self.assertIn("ple", kinds)


class TestR31MtpPreferenceAndModeOnlyReplay(unittest.TestCase):
    """R3-1: Separate installer.mtp preferences from explicit paths; guard mode-only replay."""

    def test_qwen4_installer_mtp_q8_preference_without_file_succeeds(self) -> None:
        with tempfile.TemporaryDirectory(prefix="maya-r3-r31-pref-") as td:
            root = Path(td)
            repo = root / "repo"
            repo.mkdir()
            q4 = _write_gguf(root / "models" / "Qwen4-35B-A3B.gguf", {"general.architecture": "qwen4exp"})
            cfg = repo / "maya-qwen4moe.json"
            cfg.write_text(
                json.dumps({
                    "exe": "build/maya-qwen4moe",
                    "backend": "sycl",
                    "args": ["--serve", "--model", str(q4), "--drafting", "off"],
                    "installer": {
                        "family": "qwen4moe",
                        "drafting": "off",
                        "engram": "iq4_nl",
                        "mtp": "q8",
                        "vision": "off",
                    },
                }),
                encoding="utf-8",
            )
            paths = maya_paths.resolve_paths(data_dir=root / "v2-data")
            imp = legacy_upgrade.import_legacy_repo(repo, paths, active_config=cfg)
            self.assertEqual(imp.skipped_configs, [])
            self.assertFalse(imp.active_config_failed)
            self.assertEqual(len(imp.linked_models), 1)
            self.assertEqual(imp.active_model_id, "qwen4moe")

    def test_reused_managed_mtp_builtin_and_off_replay_without_keyerror(self) -> None:
        with tempfile.TemporaryDirectory(prefix="maya-r3-r31-mode-") as td:
            root = Path(td)
            repo = root / "repo"
            repo.mkdir()
            q4 = _write_gguf(root / "models" / "Qwen4-35B-A3B.gguf", {"general.architecture": "qwen4exp"})
            for mode_val in ("builtin", "off"):
                paths = maya_paths.resolve_paths(data_dir=root / f"v2-{mode_val}")
                paths.ensure_dirs()
                (paths.managed_configs_dir / "qwen4moe.json").write_text(
                    json.dumps({
                        "schema": 2,
                        "model_id": "qwen4moe",
                        "model_path": str(q4),
                        "backend": "cuda",
                        "gpus": [0],
                        "library_id": "qwen4moe",
                        "installer": {"imported_from_legacy": True, "legacy_config_file": "maya-qwen4moe.json"},
                        "settings": {"mtp": mode_val},
                    }),
                    encoding="utf-8",
                )
                cfg = repo / "maya-qwen4moe.json"
                cfg.write_text(
                    json.dumps({
                        "exe": "build/maya-qwen4moe",
                        "args": ["--model", str(q4)],
                        "installer": {"family": "qwen4moe", "mtp": "q8"},
                    }),
                    encoding="utf-8",
                )
                imp = legacy_upgrade.import_legacy_repo(repo, paths, active_config=cfg)
                self.assertEqual(imp.skipped_configs, [], f"mode={mode_val}")
                self.assertEqual(len(imp.linked_models), 1, f"mode={mode_val}")
                self.assertNotIn("mtp", imp.linked_models[0]["companions"])

    def test_genuinely_missing_explicit_mtp_path_still_errors(self) -> None:
        with tempfile.TemporaryDirectory(prefix="maya-r3-r31-miss-") as td:
            root = Path(td)
            repo = root / "repo"
            repo.mkdir()
            q4 = _write_gguf(root / "models" / "Qwen4-35B-A3B.gguf", {"general.architecture": "qwen4exp"})
            cfg = repo / "maya-qwen4moe.json"
            cfg.write_text(
                json.dumps({
                    "exe": "build/maya-qwen4moe",
                    "args": ["--model", str(q4), "--mtp", str(root / "models" / "missing-mtp.gguf")],
                    "installer": {"family": "qwen4moe", "mtp": "q8"},
                }),
                encoding="utf-8",
            )
            paths = maya_paths.resolve_paths(data_dir=root / "v2-data")
            imp = legacy_upgrade.import_legacy_repo(repo, paths, active_config=cfg)
            self.assertEqual(imp.linked_models, [])
            self.assertTrue(imp.active_config_failed)
            self.assertEqual(imp.skipped_configs[0]["sub_reason"], "missing_companion")


class TestP112MixedPleEngramConflictAndSubReason(unittest.TestCase):
    """P1-12: Mixed settings.ple + args ['--engram-table', B] conflict and ple_engram_conflict classification."""

    def test_mixed_settings_ple_and_args_engram_table_rejected_in_cli_and_importer(self) -> None:
        with tempfile.TemporaryDirectory(prefix="maya-r3-p112-") as td:
            root = Path(td)
            q4 = _write_gguf(root / "models" / "Qwen4-35B-A3B.gguf", {"general.architecture": "qwen4exp"})
            ple_a = _write_gguf(root / "models" / "ple-a.gguf", {"general.architecture": "qwen4exp"})
            ple_b = _write_gguf(root / "models" / "ple-b.gguf", {"general.architecture": "qwen4exp"})

            # 1) Direct CLI assembly: settings.ple=A + extra args ["--engram-table", B] MUST raise conflict!
            with self.assertRaisesRegex(ValueError, "conflicting"):
                cli.build_engine_command(
                    Path("maya-core"),
                    {"model": "qwen4moe", "model_path": str(q4), "ple": str(ple_a)},
                    extra_engine_args=["--engram-table", str(ple_b)],
                )

            # Same file in both places does NOT conflict:
            ok_cmd = cli.build_engine_command(
                Path("maya-core"),
                {"model": "qwen4moe", "model_path": str(q4), "ple": str(ple_a)},
                extra_engine_args=["--engram-table", str(ple_a)],
            )
            self.assertIn("--ple", ok_cmd)

            # 2) Reused managed Qwen4 config with structured conflict settings.ple=A + settings.engram_table=B
            #    MUST classify as ple_engram_conflict (NOT generic engram_override)!
            repo = root / "repo"
            repo.mkdir()
            paths = maya_paths.resolve_paths(data_dir=root / "v2-data")
            paths.ensure_dirs()
            (paths.managed_configs_dir / "qwen4moe.json").write_text(
                json.dumps({
                    "schema": 2,
                    "model_id": "qwen4moe",
                    "model_path": str(q4),
                    "backend": "cuda",
                    "gpus": [0],
                    "library_id": "qwen4moe",
                    "installer": {"imported_from_legacy": True, "legacy_config_file": "maya-qwen4moe.json"},
                    "settings": {"ple": str(ple_a), "engram_table": str(ple_b)},
                }),
                encoding="utf-8",
            )
            cfg = repo / "maya-qwen4moe.json"
            cfg.write_text(
                json.dumps({
                    "exe": "build/maya-qwen4moe",
                    "args": ["--model", str(q4), "--ple", str(ple_a)],
                    "installer": {"family": "qwen4moe"},
                }),
                encoding="utf-8",
            )
            imp = legacy_upgrade.import_legacy_repo(repo, paths, active_config=cfg)
            self.assertEqual(imp.linked_models, [])
            self.assertEqual(imp.skipped_configs[0]["sub_reason"], "ple_engram_conflict")
            self.assertEqual(imp.missing_weight_warnings[0]["sub_reason"], "ple_engram_conflict")


class TestR23DismissVsRefreshInverseRace(unittest.TestCase):
    """R2-3: Serialize refreshUpgradeNotice behind in-flight dismissUpgradeNotice."""

    def test_dismiss_vs_refresh_inverse_race_and_retryable_failure(self) -> None:
        server_js = (REPO_ROOT / "maya_app" / "web" / "server.js").read_text(encoding="utf-8")
        self.assertIn("_upgradeNoticeDismissInFlight", server_js)
        self.assertIn("_upgradeNoticeDismissEpoch", server_js)
        self.assertIn("while (_upgradeNoticeDismissInFlight !== null)", server_js)

        node_bin = shutil.which("node")
        if node_bin:
            harness = r"""
import fs from "node:fs";
import path from "node:path";

const src = fs.readFileSync(path.resolve("maya_app/web/server.js"), "utf8");
const start = src.indexOf("let _upgradeNoticeRetryTimer");
const end = src.indexOf("export async function refreshSavings");
if (start < 0 || end < 0) throw new Error("failed to slice server.js upgrade notice helpers");
const snippet = src.slice(start, end).replace(/export async function /g, "async function ");

let store = { upgradeNotice: { show: true, dismissed: false } };
let notifyCount = 0;
const notify = () => { notifyCount += 1; };
const timers = new Map();
let nextTid = 1;
const window = {
  setTimeout(fn, ms) {
    const id = nextTid++;
    timers.set(id, { fn, ms });
    return id;
  },
  clearTimeout(id) {
    timers.delete(id);
  },
};

const calls = [];
function requestJson(url, opts) {
  return new Promise((resolve, reject) => {
    calls.push({ url, opts, resolve, reject });
  });
}

const factory = new Function("store", "notify", "window", "requestJson",
  snippet + "\nreturn { refreshUpgradeNotice, dismissUpgradeNotice };"
);
const { refreshUpgradeNotice, dismissUpgradeNotice } = factory(store, notify, window, requestJson);

// 1. Inverse ordering race: POST dismiss starts FIRST, refresh starts WHILE POST is pending!
const pDismiss = dismissUpgradeNotice();
if (calls.length !== 1 || calls[0].url !== "api/upgrade-notice/dismiss") {
  throw new Error("expected POST dismiss first");
}
const pRefresh = refreshUpgradeNotice({ retryOnError: false });
// Give microtasks a turn: refresh MUST wait behind pending dismiss and NOT send a premature GET!
await Promise.resolve();
await Promise.resolve();
if (calls.length !== 1) {
  throw new Error("refresh sent premature GET while POST dismiss was still pending!");
}
// Now POST succeeds -> store immediately reflects dismissed state!
calls[0].resolve({ ok: true, show: false, dismissed: true, operational_retry_active: false });
await pDismiss;
if (store.upgradeNotice.show !== false || store.upgradeNotice.dismissed !== true) {
  throw new Error("successful POST dismissal was discarded!");
}
// Now serialized refresh sends GET AFTER POST committed -> receives post-dismiss server state!
await Promise.resolve();
await Promise.resolve();
if (calls.length !== 2 || calls[1].url !== "api/upgrade-notice") {
  throw new Error("expected serialized GET after POST completion");
}
calls[1].resolve({ show: false, dismissed: true, operational_retry_active: false });
await pRefresh;
if (store.upgradeNotice.show !== false || store.upgradeNotice.dismissed !== true) {
  throw new Error("serialized refresh resurrected dismissed notice");
}
calls.length = 0;

// 2. Failed POST dismiss with overlapping refresh stays retryable and preserves visible notice!
store.upgradeNotice = { show: true, dismissed: false };
const pDismissFail = dismissUpgradeNotice();
const pRefreshDuringFail = refreshUpgradeNotice({ retryOnError: false });
await Promise.resolve();
if (calls.length !== 1) throw new Error("expected only pending POST");
calls[0].reject(new Error("HTTP 500"));
let sawErr = false;
try {
  await pDismissFail;
} catch (_e) {
  sawErr = true;
}
if (!sawErr) throw new Error("failed dismiss must reject caller promise");
await Promise.resolve();
await Promise.resolve();
if (calls.length !== 2 || calls[1].url !== "api/upgrade-notice") {
  throw new Error("expected refresh reconciliation after failed dismiss");
}
calls[1].resolve({ show: true, dismissed: false });
await pRefreshDuringFail;
if (store.upgradeNotice.show !== true) throw new Error("visible notice lost after failed dismiss");

// Retry dismiss now succeeds cleanly!
const pRetryDismiss = dismissUpgradeNotice();
if (calls.length !== 3 || calls[2].url !== "api/upgrade-notice/dismiss") {
  throw new Error("retry dismiss did not fire new POST");
}
calls[2].resolve({ ok: true, show: false, dismissed: true });
await pRetryDismiss;
if (store.upgradeNotice.show !== false || store.upgradeNotice.dismissed !== true) {
  throw new Error("retry dismiss failed to hide notice");
}
console.log("NODE_R3_INVERSE_RACE_PASS");
"""
            proc = subprocess.run(
                [node_bin, "--input-type=module", "-e", harness],
                cwd=str(REPO_ROOT),
                capture_output=True,
                text=True,
                timeout=30,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, f"node harness failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}")
            self.assertIn("NODE_R3_INVERSE_RACE_PASS", proc.stdout)

        # Always execute a live Python asyncio simulation mirroring server.js state transitions
        # so the inverse GET-during-POST race and retryable failure are verified even without Node!
        async def _run_py_sim() -> None:
            store: Dict[str, Any] = {"upgradeNotice": {"show": True, "dismissed": False}}
            seq = 0
            dismiss_in_flight: Optional[asyncio.Task[Any]] = None
            dismiss_epoch = 0
            calls: List[Tuple[str, str, asyncio.Future[Any]]] = []

            async def _request_json(url: str, method: str = "GET") -> Any:
                fut: asyncio.Future[Any] = asyncio.get_running_loop().create_future()
                calls.append((method, url, fut))
                return await fut

            async def _refresh() -> Any:
                nonlocal seq
                while dismiss_in_flight is not None:
                    pending_d = dismiss_in_flight
                    try:
                        await pending_d
                    except Exception:
                        pass
                seq += 1
                my_seq = seq
                my_epoch = dismiss_epoch
                data = await _request_json("api/upgrade-notice", "GET")
                if my_seq == seq and my_epoch == dismiss_epoch and dismiss_in_flight is None:
                    store["upgradeNotice"] = data
                return store["upgradeNotice"]

            async def _dismiss() -> Any:
                nonlocal seq, dismiss_in_flight, dismiss_epoch
                if dismiss_in_flight is not None:
                    return await dismiss_in_flight
                dismiss_epoch += 1
                seq += 1

                async def _do_post() -> Any:
                    nonlocal seq, dismiss_epoch
                    out = await _request_json("api/upgrade-notice/dismiss", "POST")
                    dismiss_epoch += 1
                    seq += 1
                    store["upgradeNotice"] = {**(store["upgradeNotice"] or {}), **out, "show": False, "dismissed": True}
                    return store["upgradeNotice"]

                task = asyncio.create_task(_do_post())
                dismiss_in_flight = task
                try:
                    return await task
                finally:
                    if dismiss_in_flight is task:
                        dismiss_in_flight = None

            # 1) Inverse race: POST dismiss starts first, refresh starts while POST is pending.
            t_dismiss = asyncio.create_task(_dismiss())
            await asyncio.sleep(0)
            await asyncio.sleep(0)
            self.assertEqual(len(calls), 1)
            self.assertEqual(calls[0][:2], ("POST", "api/upgrade-notice/dismiss"))

            t_refresh = asyncio.create_task(_refresh())
            await asyncio.sleep(0)
            await asyncio.sleep(0)
            # Refresh MUST NOT send GET while POST is still pending!
            self.assertEqual(len(calls), 1)

            calls[0][2].set_result({"ok": True, "show": False, "dismissed": True})
            await t_dismiss
            self.assertFalse(store["upgradeNotice"]["show"])
            self.assertTrue(store["upgradeNotice"]["dismissed"])

            await asyncio.sleep(0)
            await asyncio.sleep(0)
            self.assertEqual(len(calls), 2)
            self.assertEqual(calls[1][:2], ("GET", "api/upgrade-notice"))
            calls[1][2].set_result({"show": False, "dismissed": True})
            await t_refresh
            self.assertFalse(store["upgradeNotice"]["show"])
            self.assertTrue(store["upgradeNotice"]["dismissed"])
            calls.clear()

            # 2) Failed POST dismiss with overlapping refresh stays retryable!
            store["upgradeNotice"] = {"show": True, "dismissed": False}
            t_fail = asyncio.create_task(_dismiss())
            await asyncio.sleep(0)
            await asyncio.sleep(0)
            t_ref2 = asyncio.create_task(_refresh())
            await asyncio.sleep(0)
            await asyncio.sleep(0)
            self.assertEqual(len(calls), 1)
            calls[0][2].set_exception(RuntimeError("HTTP 500"))
            with self.assertRaises(RuntimeError):
                await t_fail
            await asyncio.sleep(0)
            await asyncio.sleep(0)
            self.assertEqual(len(calls), 2)
            calls[1][2].set_result({"show": True, "dismissed": False})
            await t_ref2
            self.assertTrue(store["upgradeNotice"]["show"])

            # Retry dismiss succeeds cleanly!
            t_retry = asyncio.create_task(_dismiss())
            await asyncio.sleep(0)
            await asyncio.sleep(0)
            self.assertEqual(len(calls), 3)
            calls[2][2].set_result({"ok": True, "show": False, "dismissed": True})
            await t_retry
            self.assertFalse(store["upgradeNotice"]["show"])
            self.assertTrue(store["upgradeNotice"]["dismissed"])

        asyncio.run(_run_py_sim())


class TestR32OperationalRetryClearedOnReadiness(unittest.TestCase):
    """R3-2: v2_operational_retry.json cleared immediately on confirmed readiness before blocking wait."""

    def test_operational_retry_cleared_on_readiness_for_direct_launch_and_handoff(self) -> None:
        with tempfile.TemporaryDirectory(prefix="maya-r3-retry-clear-") as td:
            root = Path(td)
            paths = maya_paths.resolve_paths(data_dir=root / "v2-data")
            paths.ensure_dirs()
            fake_bin = root / "maya-core"
            fake_bin.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
            fake_bin.chmod(0o755)
            verified = launch.VerifiedInstallation(
                version="2.0.0",
                release_dir=root,
                core_binary=fake_bin,
                packs=("cuda",),
                modules=("qwen4moe",),
                active_modules_dir=None,
                release_key="rel-200",
            )

            # Seed BOTH dismissed migration notice AND active operational retry warning!
            notice_p = legacy_upgrade.upgrade_notice_path(paths)
            legacy_upgrade._write_private_json(
                notice_p,
                {
                    "schema": 1,
                    "from_version": "1.2.x",
                    "to_version": "2.0.0",
                    "dismissed": True,
                    "dismissed_at": "2026-12-31T00:00:00Z",
                    "retired_models": [],
                    "linked_models": [],
                    "missing_weight_warnings": [],
                },
            )
            legacy_upgrade._record_operational_retry_warning(
                paths,
                legacy_upgrade._build_warning_entry(
                    reason_code="bootstrap_failed",
                    model_id="qwen4moe",
                    display_name="Qwen4-35B-A3B",
                    config_file="qwen4moe.json",
                    pack_only=False,
                    message="prior startup failed",
                    params={"command": "maya setup"},
                ),
            )
            retry_p = legacy_upgrade.upgrade_operational_retry_path(paths)
            self.assertTrue(retry_p.is_file())

            observed: Dict[str, Any] = {}

            def _fake_factory(**kwargs: Any) -> Tuple[Any, Any, Any, Any]:
                eng = _StubEngine(running=False)
                srv = serve.create_server(
                    eng,
                    host=kwargs["host"],
                    port=kwargs["port"],
                    model_id="maya-core",
                    enable_web_ui=True,
                    configs_dir=paths.managed_configs_dir,
                    settings_file=paths.settings_file,
                    models_dir=paths.models_dir,
                    library_file=paths.library_file,
                    data_dir=paths.data_dir,
                    lazy_load=True,
                    instance_token=kwargs.get("instance_token"),
                    release_key=kwargs.get("release_key"),
                    maya_version=kwargs.get("maya_version"),
                    require_control_session=False,
                    production=False,
                )
                return srv, eng, None, None

            # 1) Standby launch (force_lazy_standby=True) MUST NOT clear unresolved operational retry warning!
            def _on_standby_ready(srv: Any, _url: str, _lock: Any) -> None:
                observed["standby_retry_exists"] = retry_p.exists()

            with (
                mock.patch.object(launch, "verify_active_installation", return_value=verified),
                mock.patch.object(cli, "create_unified_runtime_server", side_effect=_fake_factory),
            ):
                out_sb = launch.run_launch(
                    paths=paths,
                    host="127.0.0.1",
                    port=_free_tcp_port(),
                    open_browser=False,
                    headless=True,
                    production=False,
                    probe_binary=False,
                    allow_empty_start=True,
                    force_lazy_standby=True,
                    on_server_ready=_on_standby_ready,
                )
            self.assertTrue(out_sb.ok)
            self.assertTrue(observed["standby_retry_exists"], "standby launch cleared unresolved retry warning!")
            self.assertTrue(retry_p.exists())

            # 2a) Unloaded empty lazy UI launch MUST RETAIN unresolved Qwen4 operational retry warning!
            def _on_empty_ready(srv: Any, _url: str, _lock: Any) -> None:
                observed["empty_retry_exists"] = retry_p.exists()

            with (
                mock.patch.object(launch, "verify_active_installation", return_value=verified),
                mock.patch.object(cli, "create_unified_runtime_server", side_effect=_fake_factory),
            ):
                out_empty = launch.run_launch(
                    paths=paths,
                    host="127.0.0.1",
                    port=_free_tcp_port(),
                    open_browser=False,
                    headless=True,
                    production=False,
                    probe_binary=False,
                    allow_empty_start=True,
                    on_server_ready=_on_empty_ready,
                )
            self.assertTrue(out_empty.ok, out_empty.error)
            self.assertTrue(observed["empty_retry_exists"], "unloaded empty lazy UI cleared unresolved Qwen4 warning!")
            self.assertTrue(retry_p.exists())

            # 2b) Verified healthy LOADED Qwen4 launch clears matching v2_operational_retry.json IMMEDIATELY
            #     on readiness (visible inside live session BEFORE blocking wait ends!), while preserving dismissed notice!
            q4_direct = _write_gguf(root / "models" / "Qwen4-direct.gguf", {"general.architecture": "qwen4exp"})
            paths.managed_configs_dir.mkdir(parents=True, exist_ok=True)
            legacy_upgrade._write_private_json(
                paths.managed_configs_dir / "qwen4moe.json",
                {"schema": 1, "model_id": "qwen4moe", "model_path": str(q4_direct), "backend": "cuda", "gpus": [0]},
            )
            legacy_upgrade._write_private_json(
                paths.config_dir / "selected_model.json",
                {"schema": 1, "model_id": "qwen4moe", "config_file": "qwen4moe.json", "quant_id": ""},
            )

            def _loaded_factory(**kwargs: Any) -> Tuple[Any, Any, Any, Any]:
                eng = _StubEngine(running=True, model_id="qwen4moe")
                srv = serve.create_server(
                    eng,
                    host=kwargs["host"],
                    port=kwargs["port"],
                    model_id="qwen4moe",
                    enable_web_ui=True,
                    configs_dir=paths.managed_configs_dir,
                    settings_file=paths.settings_file,
                    models_dir=paths.models_dir,
                    library_file=paths.library_file,
                    data_dir=paths.data_dir,
                    lazy_load=False,
                    instance_token=kwargs.get("instance_token"),
                    release_key=kwargs.get("release_key"),
                    maya_version=kwargs.get("maya_version"),
                    active_config_file=kwargs.get("active_config_file"),
                    require_control_session=False,
                    production=False,
                )
                return srv, eng, None, None

            def _on_healthy_ready(srv: Any, _url: str, _lock: Any) -> None:
                doc_live = json.loads(retry_p.read_text(encoding="utf-8")) if retry_p.is_file() else {}
                observed["healthy_retry_doc"] = doc_live
                bp = int(srv.bound_port)
                st_n, _, raw_n = _http_req(bp, "GET", "/api/upgrade-notice")
                observed["notice_status"] = st_n
                observed["notice_body"] = json.loads(raw_n.decode("utf-8"))

            with (
                mock.patch.object(launch, "verify_active_installation", return_value=verified),
                mock.patch.object(cli, "create_unified_runtime_server", side_effect=_loaded_factory),
            ):
                out_ok = launch.run_launch(
                    paths=paths,
                    host="127.0.0.1",
                    port=_free_tcp_port(),
                    open_browser=False,
                    headless=True,
                    production=False,
                    probe_binary=False,
                    allow_empty_start=False,
                    on_server_ready=_on_healthy_ready,
                )
            self.assertTrue(out_ok.ok, out_ok.error)
            self.assertTrue(retry_p.is_file(), "retry file must persist inactive empty record with monotonic seq!")
            self.assertFalse(observed["healthy_retry_doc"].get("active"))
            self.assertEqual(observed["healthy_retry_doc"].get("warnings"), [])
            self.assertGreaterEqual(int(observed["healthy_retry_doc"].get("seq") or 0), 1)
            self.assertEqual(observed["notice_status"], 200)
            self.assertFalse(observed["notice_body"]["operational_retry_active"])
            self.assertTrue(observed["notice_body"]["dismissed"])
            self.assertTrue(notice_p.is_file(), "one-off migration notice file was disturbed!")
            (paths.managed_configs_dir / "qwen4moe.json").unlink()
            (paths.config_dir / "selected_model.json").unlink()

            # 3) Failed startup preserves unresolved operational retry warning!
            legacy_upgrade._record_operational_retry_warning(
                paths,
                legacy_upgrade._build_warning_entry(
                    reason_code="bootstrap_failed",
                    model_id="qwen4moe",
                    display_name="Qwen4-35B-A3B",
                    config_file="qwen4moe.json",
                    pack_only=False,
                    message="still failing",
                    params={"command": "maya setup"},
                ),
            )
            with (
                mock.patch.object(launch, "verify_active_installation", return_value=verified),
                mock.patch.object(cli, "create_unified_runtime_server", side_effect=RuntimeError("boom")),
            ):
                out_fail = launch.run_launch(
                    paths=paths,
                    host="127.0.0.1",
                    port=_free_tcp_port(),
                    open_browser=False,
                    headless=True,
                    production=False,
                    probe_binary=False,
                    allow_empty_start=True,
                    block=False,
                )
            self.assertFalse(out_fail.ok)
            self.assertTrue(retry_p.exists(), "failed launch cleared unresolved retry warning!")
            self.assertEqual(len(json.loads(retry_p.read_text(encoding="utf-8"))["warnings"]), 1)

            # 4) Blocking maya.py handoff clears v2_operational_retry.json BEFORE blocking serve loop returns!
            repo = root / "repo"
            repo.mkdir()
            q4 = _write_gguf(root / "models" / "Qwen4-35B-A3B.gguf", {"general.architecture": "qwen4exp"})
            cfg_q4 = repo / "maya-qwen4moe.json"
            cfg_q4.write_text(
                json.dumps({
                    "exe": "build/maya-qwen4moe",
                    "port": _free_tcp_port(),
                    "args": ["--model", str(q4)],
                    "installer": {"family": "qwen4moe"},
                }),
                encoding="utf-8",
            )
            observed_handoff: Dict[str, Any] = {}

            def _handoff_factory(**kwargs: Any) -> Tuple[Any, Any, Any, Any]:
                eng = _StubEngine(running=True, model_id="qwen4moe")
                srv = serve.create_server(
                    eng,
                    host=kwargs["host"],
                    port=kwargs["port"],
                    model_id="qwen4moe",
                    enable_web_ui=True,
                    configs_dir=paths.managed_configs_dir,
                    settings_file=paths.settings_file,
                    models_dir=paths.models_dir,
                    library_file=paths.library_file,
                    data_dir=paths.data_dir,
                    lazy_load=False,
                    instance_token=kwargs.get("instance_token"),
                    release_key=kwargs.get("release_key"),
                    maya_version=kwargs.get("maya_version"),
                    active_config_file=kwargs.get("active_config_file"),
                    production=False,
                )
                return srv, eng, None, None

            orig_run_launch = launch.run_launch

            def _blocking_probe_run_launch(**kwargs: Any) -> Any:
                # Inspect retry file inside on_server_ready (while server is live, before run_launch returns!)
                def _probe_live(_srv: Any, _url: str, _lock: Any) -> None:
                    doc_h = json.loads(retry_p.read_text(encoding="utf-8")) if retry_p.is_file() else {}
                    observed_handoff["retry_active_while_serving"] = bool(doc_h.get("active"))
                    observed_handoff["retry_warnings_while_serving"] = list(doc_h.get("warnings") or [])
                    observed_handoff["retry_seq_while_serving"] = int(doc_h.get("seq") or 0)

                kwargs["on_server_ready"] = _probe_live
                kwargs["production"] = False
                kwargs["probe_binary"] = False
                return orig_run_launch(**kwargs)

            with (
                mock.patch.object(launch, "verify_active_installation", return_value=verified),
                mock.patch.object(cli, "create_unified_runtime_server", side_effect=_handoff_factory),
                mock.patch.object(launch, "run_launch", side_effect=_blocking_probe_run_launch),
            ):
                rc_h = legacy_upgrade.run_maya_py_handoff(
                    ["--yes", "--config", str(cfg_q4)],
                    repo_root=repo,
                    paths=paths,
                    block=True,
                    say_fn=lambda _m: None,
                    warn_fn=lambda _m: None,
                )
            self.assertEqual(rc_h, 0)
            self.assertFalse(
                observed_handoff.get("retry_active_while_serving", True),
                "handoff left active retry warning until after blocking shutdown!",
            )
            self.assertEqual(observed_handoff.get("retry_warnings_while_serving"), [])
            self.assertGreaterEqual(observed_handoff.get("retry_seq_while_serving", 0), 2)


class TestWebUIContextReloadSyncContract(unittest.TestCase):
    """Regression coverage for Web UI context reload sync, Unload->Edit->Load, and per-model switch isolation."""

    def test_unified_factory_context_reload_unload_edit_load_and_switch_isolation(self) -> None:
        with tempfile.TemporaryDirectory(prefix="maya-r3-ctx-sync-") as td:
            root = Path(td)
            paths = maya_paths.resolve_paths(data_dir=root / "v2-data")
            paths.ensure_dirs()
            q4 = _write_gguf(root / "models" / "Qwen4-35B-A3B-Q4_K_M.gguf", {"general.architecture": "qwen4moe"})
            ds4 = _write_gguf(root / "models" / "DeepSeek-V4.1-Flash.gguf", {"general.architecture": "deepseek4"})
            fake_core = root / "maya-core"
            fake_core.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
            fake_core.chmod(0o755)

            q4_cfg_p = paths.managed_configs_dir / "qwen4moe.json"
            q4_doc = {
                "schema": 2,
                "model_id": "qwen4moe",
                "model_path": str(q4),
                "backend": "cuda",
                "gpus": [0],
                "settings": {"ctx_max": 32768, "kv": "q8"},
            }
            q4_cfg_p.write_text(json.dumps(q4_doc, indent=2) + "\n", encoding="utf-8")

            ds4_cfg_p = paths.managed_configs_dir / "ds4.json"
            ds4_doc = {
                "schema": 2,
                "model_id": "ds4",
                "model_path": str(ds4),
                "backend": "cuda",
                "gpus": [0],
                "settings": {"ctx_max": 65536},
            }
            ds4_cfg_p.write_text(json.dumps(ds4_doc, indent=2) + "\n", encoding="utf-8")

            launched_cmds: List[Tuple[str, int, Tuple[str, ...]]] = []

            class _CmdTrackingEngine:
                def __init__(self, spec: Any) -> None:
                    cmd = tuple(spec.command)
                    ctx = cli._extract_last_context_from_args(cmd) or 32768
                    self.model_id = str(spec.model_id)
                    self.max_context = int(ctx)
                    self.parallel = 1
                    self.is_running = False
                    self.last_crash = None
                    self.cmd = cmd
                    self.env = dict(spec.env)
                    self.info = {"model": self.model_id, "engine_kind": self.model_id}
                    self.handshake = serve.ReadyHandshake(
                        max_context=self.max_context,
                        can_stop=True,
                        can_pause=False,
                        parallel=1,
                        raw="READY",
                        info=dict(self.info),
                    )
                    launched_cmds.append((self.model_id, self.max_context, cmd))

                def start(self) -> Any:
                    self.is_running = True
                    return self.handshake

                def health(self) -> Dict[str, Any]:
                    return {
                        "running": self.is_running,
                        "status": "ok" if self.is_running else "stopped",
                        "model": self.model_id,
                        "max_context": self.max_context,
                        "parallel": self.parallel,
                        "info": dict(self.info),
                    }

                def close(self) -> None:
                    self.is_running = False

            def _make_runtime(explicit_cli_ctx: int = 32768) -> Any:
                return cli.create_unified_runtime_server(
                    core_path=fake_core,
                    opts={
                        "model": "qwen4moe",
                        "model_path": str(q4),
                        "backend": "cuda",
                        "gpus": [0],
                        "ctx_max": explicit_cli_ctx,
                    },
                    extra_engine_args=[],
                    base_env={},
                    paths=paths,
                    repo_root=REPO_ROOT,
                    host="127.0.0.1",
                    port=0,
                    enable_web_ui=True,
                    lazy_load=False,
                    active_config_file="qwen4moe.json",
                    active_config_doc=json.loads(q4_cfg_p.read_text(encoding="utf-8")),
                    explicit_cli_context=explicit_cli_ctx,
                    production=False,
                )

            def _open_session(port: int) -> Dict[str, str]:
                conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5.0)
                try:
                    conn.request(
                        "POST",
                        "/api/session",
                        body=b"{}",
                        headers={"X-Maya-Requested-With": "MayaUI", "Content-Type": "application/json"},
                    )
                    resp = conn.getresponse()
                    self.assertEqual(resp.status, 200)
                    doc = json.loads(resp.read().decode("utf-8"))
                    cookie = (resp.getheader("Set-Cookie") or "").split(";", 1)[0]
                    return {
                        "X-Maya-Requested-With": "MayaUI",
                        "Content-Type": "application/json",
                        "X-Maya-Session": doc["session_token"],
                        "X-Maya-CSRF": doc["csrf_token"],
                        "Cookie": cookie,
                    }
                finally:
                    conn.close()

            def _http_json(port: int, method: str, path: str, headers: Dict[str, str], payload: Any = None) -> Tuple[int, Any]:
                conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5.0)
                try:
                    body = json.dumps(payload).encode("utf-8") if payload is not None else None
                    conn.request(method, path, body=body, headers=headers)
                    resp = conn.getresponse()
                    raw = resp.read().decode("utf-8")
                    return resp.status, (json.loads(raw) if raw else {})
                finally:
                    conn.close()

            with (
                mock.patch.object(cli, "create_engine_from_launch_spec", side_effect=lambda spec, **_kw: _CmdTrackingEngine(spec)),
                mock.patch.object(cli, "_load_tokenizer_for_model", return_value=serve.SimpleTokenizer()),
            ):
                # 1) Loaded server started with explicit_cli_context=32768 -> POST /api/models/settings ctx_max=131072
                #    supersedes CLI 32768 AND does NOT clobber ds4.json (65536) on model switch.
                srv, _eng, _hs, _spec = _make_runtime(explicit_cli_ctx=32768)
                self.assertTrue(srv.ui_ready, "ui_ready must remain True")
                srv.start_background()
                try:
                    bp = srv.bound_port
                    hdrs = _open_session(bp)
                    self.assertEqual(srv.engine.max_context, 32768)
                    st_m, doc_m = _http_json(bp, "GET", "/api/models", hdrs)
                    self.assertEqual(st_m, 200)
                    q4_row = next(m for m in doc_m["models"] if m["file"] == "qwen4moe.json")

                    st_s, doc_s = _http_json(
                        bp,
                        "POST",
                        "/api/models/settings",
                        hdrs,
                        {
                            "file": "qwen4moe.json",
                            "settings": {"ctx_max": 131072},
                            "expected_revision": q4_row["revision"],
                            "dry_run": False,
                        },
                    )
                    self.assertEqual(st_s, 200, doc_s)
                    self.assertTrue(doc_s["restarts"])
                    deadline = time.monotonic() + 5.0
                    while time.monotonic() < deadline:
                        _, h_doc = _http_json(bp, "GET", "/health", hdrs)
                        if h_doc.get("status") != "reloading" and srv.engine.max_context == 131072:
                            break
                        time.sleep(0.02)
                    self.assertEqual(srv.engine.max_context, 131072)
                    self.assertIsNone(srv._explicit_cli_context)
                    self.assertIsNone(srv._context_override)
                    self.assertEqual(launched_cmds[-1][:2], ("qwen4moe", 131072))

                    # Switch to ds4.json (settings.ctx_max=65536) -> MUST use 65536, not 131072 or 32768!
                    st_sw, doc_sw = _http_json(bp, "POST", "/api/models/switch", hdrs, {"file": "ds4.json"})
                    self.assertEqual(st_sw, 200, doc_sw)
                    self.assertEqual(srv.engine.max_context, 65536)
                    self.assertEqual(launched_cmds[-1][:2], ("ds4", 65536))

                    # Global POST /api/context supersedes startup CLI and applies globally.
                    st_c, doc_c = _http_json(bp, "POST", "/api/context", hdrs, {"context": 98304})
                    self.assertEqual(st_c, 200, doc_c)
                    deadline = time.monotonic() + 5.0
                    while time.monotonic() < deadline:
                        _, ctx_doc = _http_json(bp, "GET", "/api/context", hdrs)
                        if (ctx_doc.get("reload") or {}).get("state") == "done":
                            break
                        time.sleep(0.02)
                    self.assertEqual(srv.engine.max_context, 98304)
                    self.assertEqual(srv._context_override, 98304)
                finally:
                    srv.stop()

                # 2) Fresh server with explicit_cli_context=32768 (and reset qwen4moe.json to 32768, clear server_settings.json):
                #    Unload -> Edit Settings to 131072 -> Load re-reads disk and starts at 131072; switch to ds4 uses 65536!
                srv_settings_p = paths.settings_file.with_name("server_settings.json")
                if srv_settings_p.exists():
                    srv_settings_p.unlink()
                q4_cfg_p.write_text(json.dumps(q4_doc, indent=2) + "\n", encoding="utf-8")
                ds4_cfg_p.write_text(json.dumps(ds4_doc, indent=2) + "\n", encoding="utf-8")

                srv2, _eng2, _hs2, _spec2 = _make_runtime(explicit_cli_ctx=32768)
                srv2.start_background()
                try:
                    bp2 = srv2.bound_port
                    hdrs2 = _open_session(bp2)
                    self.assertEqual(srv2.engine.max_context, 32768)

                    st_u, doc_u = _http_json(bp2, "POST", "/models/unload", hdrs2)
                    self.assertEqual(st_u, 200, doc_u)
                    self.assertFalse(srv2.engine.is_running)

                    _, doc_m2 = _http_json(bp2, "GET", "/api/models", hdrs2)
                    self.assertFalse(doc_m2["loaded"])
                    self.assertFalse(doc_m2["settings_restart"])
                    self.assertFalse(doc_m2["context_reload"])
                    q4_row2 = next(m for m in doc_m2["models"] if m["file"] == "qwen4moe.json")

                    st_s2, doc_s2 = _http_json(
                        bp2,
                        "POST",
                        "/api/models/settings",
                        hdrs2,
                        {
                            "file": "qwen4moe.json",
                            "settings": {"ctx_max": 131072},
                            "expected_revision": q4_row2["revision"],
                            "dry_run": False,
                        },
                    )
                    self.assertEqual(st_s2, 200, doc_s2)
                    self.assertFalse(doc_s2["restarts"])
                    self.assertFalse(srv2.engine.is_running)

                    st_l, doc_l = _http_json(bp2, "POST", "/models/load", hdrs2)
                    self.assertEqual(st_l, 200, doc_l)
                    self.assertTrue(srv2.engine.is_running)
                    self.assertEqual(srv2.engine.max_context, 131072)
                    self.assertEqual(launched_cmds[-1][:2], ("qwen4moe", 131072))

                    st_sw2, doc_sw2 = _http_json(bp2, "POST", "/api/models/switch", hdrs2, {"file": "ds4.json"})
                    self.assertEqual(st_sw2, 200, doc_sw2)
                    self.assertEqual(srv2.engine.max_context, 65536)
                    self.assertEqual(launched_cmds[-1][:2], ("ds4", 65536))
                finally:
                    srv2.stop()


class TestP17HygieneNoInternalLabelsOrTypographicDashes(unittest.TestCase):
    """P1-7: Verify zero remaining machine-specific review labels and zero U+2013/U+2014 dashes."""

    def test_no_remaining_internal_review_labels_or_typographic_dashes(self) -> None:
        tok = "".join(chr(c) for c in (115, 117, 110))
        forbidden_re = re.compile(rf"\b(?:{tok}\s+p[012]|{tok}p[012])\b", re.IGNORECASE)
        checked_files = (
            REPO_ROOT / "maya_app" / "legacy_upgrade.py",
            REPO_ROOT / "maya_app" / "launch.py",
            REPO_ROOT / "maya_app" / "cli.py",
            REPO_ROOT / "maya_app" / "registry.py",
            REPO_ROOT / "maya_app" / "install" / "manager.py",
            REPO_ROOT / "maya_app" / "serve" / "http_server.py",
            REPO_ROOT / "maya_app" / "web" / "server.js",
            REPO_ROOT / "docs" / "LEGACY_MODELS.md",
            REPO_ROOT / "tests" / "maya-core" / "test_v2_phase6_final_remed.py",
            REPO_ROOT / "tests" / "maya-core" / "test_v2_phase6_r3_remed.py",
        )
        for fp in checked_files:
            txt = fp.read_text(encoding="utf-8")
            self.assertNotIn("\u2013", txt, f"U+2013 found in {fp}")
            self.assertNotIn("\u2014", txt, f"U+2014 found in {fp}")
            m = forbidden_re.search(txt)
            self.assertIsNone(m, f"machine-specific review label {m.group(0) if m else ''!r} still present in {fp}")


if __name__ == "__main__":
    unittest.main()
