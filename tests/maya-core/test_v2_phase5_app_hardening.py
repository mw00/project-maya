#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Spec: docs/maya-core/spec/web-ui.md
"""Adversarial Phase 5 hardening test suite covering every P0, P1, and P2 audit finding."""

from __future__ import annotations

import http.client
import json
import os
import socket
import struct
import subprocess
import sys
import tempfile
import threading
import time
import unittest
import urllib.error
import zipfile
import zlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Mapping
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import maya_app  # noqa: E402
from maya_app import cli, config_store, launch, paths, pricing, runtime_parity  # noqa: E402
from maya_app.chat.dialects import NemoChonkDialect  # noqa: E402
from maya_app.install import bootstrap, catalog, crypto, downloader, manager, release_index, repo_identity  # noqa: E402
from maya_app.serve import engine_process, http_server, models_control, supervisor, web_api  # noqa: E402
from maya_app.tok import gguf_loader  # noqa: E402


def _make_probe_bin(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("#!/bin/sh\necho 'packs: cpu'\nexit 0\n", encoding="utf-8")
    path.chmod(0o755)
    return path


def _http_req(
    port: int,
    method: str,
    path: str,
    body: bytes | str | Mapping[str, Any] | None = None,
    headers: Mapping[str, str] | None = None,
) -> tuple[int, dict[str, str], bytes]:
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    hdrs = dict(headers or {})
    raw: bytes | None = None
    if isinstance(body, Mapping):
        raw = json.dumps(body).encode("utf-8")
        hdrs.setdefault("Content-Type", "application/json")
    elif isinstance(body, str):
        raw = body.encode("utf-8")
    elif isinstance(body, bytes):
        raw = body
    conn.request(method, path, body=raw, headers=hdrs)
    resp = conn.getresponse()
    data = resp.read()
    resp_hdrs = {k.lower(): v for k, v in resp.getheaders()}
    conn.close()
    return resp.status, resp_hdrs, data


def _make_png(width: int, height: int, idat_payload: bytes) -> bytes:
    def _chunk(ctype: bytes, payload: bytes) -> bytes:
        crc = zlib.crc32(ctype + payload) & 0xFFFFFFFF
        return struct.pack(">I", len(payload)) + ctype + payload + struct.pack(">I", crc)

    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    return b"\x89PNG\r\n\x1a\n" + _chunk(b"IHDR", ihdr) + _chunk(b"IDAT", idat_payload) + _chunk(b"IEND", b"")


class _DummyEngine:
    def __init__(self, model_id: str = "qwen4moe", running: bool = True) -> None:
        self.is_running = running
        self.max_context = 32768
        self.parallel = 1
        self.active_slot_count = 0
        self.can_stop = True
        self.can_pause = False
        self.info = {"model": model_id, "api_key": "LEAK_ME_NEVER", "prompt": "SECRET_PROMPT"}
        self.stats: dict[str, Any] = {}
        self.restart_count = 0
        self.last_crash = None
        self.handshake = None
        self._closed = False

    def health(self) -> dict[str, Any]:
        return {
            "status": "ok" if self.is_running else "stopped",
            "running": self.is_running,
            "max_context": self.max_context,
            "parallel": self.parallel,
            "active_slots": 0,
            "info": dict(self.info),
            "stats": {},
            "restart_count": 0,
            "last_crash": {"summary": "secret_cmd --api-key TOPSECRET"},
        }

    def start(self) -> Any:
        self.is_running = True
        return None

    def close(self) -> None:
        self.is_running = False
        self._closed = True


class TestP008RealLauncher(unittest.TestCase):
    def test_dry_run_is_100_percent_write_free_before_bootstrap(self) -> None:
        with tempfile.TemporaryDirectory(prefix="maya-p008-dry-") as td:
            nonexistent = Path(td) / "never_created"
            out = launch.run_launch(
                data_dir=nonexistent,
                dry_run=True,
                open_browser=False,
                headless=True,
            )
            self.assertFalse(out.ok)
            self.assertFalse(nonexistent.exists(), "--dry-run must NOT create data_dir or write files")

    def test_default_launch_owns_real_server_holds_lock_and_challenges_health(self) -> None:
        with tempfile.TemporaryDirectory(prefix="maya-p008-live-") as td:
            p = paths.resolve_paths(data_dir=Path(td) / "data")
            p.ensure_dirs()
            art_dir = Path(td) / "arts"
            art_dir.mkdir()
            core_zip = art_dir / "core-2.0.0.zip"
            with zipfile.ZipFile(core_zip, "w") as zf:
                zi = zipfile.ZipInfo("maya-core")
                zi.external_attr = 0o100755 << 16
                zf.writestr(zi, "#!/bin/sh\necho 'packs: cpu'\nexit 0\n".encode("utf-8"))
                zf.writestr("core_manifest.json", json.dumps({"schema": 1, "version": "2.0.0", "entrypoint": "maya-core"}))
            _, pub_k = crypto.generate_ed25519_keypair(force_pure_python=True)
            mgr_st = manager.InstallManager(p.data_dir, public_key=pub_k)
            mgr_st._stage_and_activate_release_set(
                rel_ver="2.0.0",
                core_archive=core_zip,
                core_sha=crypto.sha256_file(core_zip),
                core_entrypoint="maya-core",
                pack_archives={},
                mod_archives={},
                source="test",
                probe_binary=True,
            )

            seen_during_live: dict[str, Any] = {}

            def _check_live(srv: Any, url: str, lock: launch.InstanceLock) -> None:
                port = srv.bound_port
                # 1. Lock MUST be held by the owning process while serving!
                second_lock = launch.InstanceLock(p)
                seen_during_live["second_lock_acquired"] = second_lock.acquire()
                if seen_during_live["second_lock_acquired"]:
                    second_lock.release()

                # 2. Unchallenged /health must NOT leak private instance_token, distinguishes ui_ready vs loaded.
                st, hdrs, raw = _http_req(port, "GET", "/health")
                doc = json.loads(raw.decode("utf-8"))
                seen_during_live["unchallenged_status"] = st
                seen_during_live["unchallenged_has_token"] = "instance_token" in doc
                seen_during_live["ui_ready"] = doc.get("ui_ready")
                seen_during_live["loaded"] = doc.get("loaded")

                # 3. Wrong challenge token MUST be rejected by probe_maya_http_health.
                seen_during_live["wrong_challenge"] = launch.probe_maya_http_health(
                    "127.0.0.1", port, expected_token="wrong-token"
                )
                # 4. Exact challenge token succeeds and echoes token.
                seen_during_live["good_challenge"] = launch.probe_maya_http_health(
                    "127.0.0.1", port, expected_token=lock.token
                )

            free_port = launch.find_available_port("127.0.0.1", 19123)
            outcome = launch.run_launch(
                data_dir=p.data_dir,
                host="127.0.0.1",
                port=free_port,
                open_browser=False,
                headless=True,
                dry_run=False,
                probe_binary=True,
                production=False,
                on_server_ready=_check_live,
            )
            self.assertTrue(outcome.ok, outcome.error)
            self.assertEqual(outcome.action, "launched")
            self.assertFalse(seen_during_live["second_lock_acquired"])
            self.assertEqual(seen_during_live["unchallenged_status"], 200)
            self.assertFalse(seen_during_live["unchallenged_has_token"])
            self.assertTrue(seen_during_live["ui_ready"])
            self.assertFalse(seen_during_live["loaded"])
            self.assertIsNone(seen_during_live["wrong_challenge"])
            self.assertIsNotNone(seen_during_live["good_challenge"])

    def test_health_probe_forbids_http_redirects_and_missing_token(self) -> None:
        class _RedirectHandler(BaseHTTPRequestHandler):
            def log_message(self, fmt: str, *args: Any) -> None:
                return

            def do_GET(self) -> None:
                if self.path == "/health":
                    self.send_response(302)
                    self.send_header("Location", "/real-health")
                    self.end_headers()
                    return
                body = json.dumps({"status": "ok", "service": "maya", "instance_token": "tok-1"}).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        srv = ThreadingHTTPServer(("127.0.0.1", 0), _RedirectHandler)
        th = threading.Thread(target=srv.serve_forever, daemon=True)
        th.start()
        try:
            self.assertIsNone(
                launch.probe_maya_http_health("127.0.0.1", srv.server_address[1], expected_token="tok-1")
            )
        finally:
            srv.shutdown()
            srv.server_close()

    def test_real_model_disk_and_memory_estimates_and_pinned_source(self) -> None:
        self.assertIn("1407997858", bootstrap.DEFAULT_OFFICIAL_RELEASE_SOURCE)
        q4 = catalog.resolve_catalog_model("qwen4moe")
        est = bootstrap.estimate_model_requirements(q4, context_tokens=65536)
        self.assertGreater(est["required_disk_gb"], 10.0)
        self.assertGreater(est["required_memory_gb"], 16.0)
        self.assertGreater(est["kv_context_gb"], 0.0)


class TestP0S1P106P0S2SecurityAndDeletion(unittest.TestCase):
    def test_host_cors_content_type_session_csrf_and_zero_secret_leak(self) -> None:
        with tempfile.TemporaryDirectory(prefix="maya-p0s1-") as td:
            p = paths.resolve_paths(data_dir=Path(td))
            p.ensure_dirs()
            secret_env_val = "ULTRA_SECRET_ENV_VALUE_98765"
            secret_arg_val = "ULTRA_SECRET_ARG_TOKEN_54321"
            cfg_path = p.managed_configs_dir / "maya-qwen4moe.json"
            config_store.save_config(
                cfg_path,
                {
                    "model_id": "qwen4moe",
                    "model_path": str(p.models_dir / "qwen4.gguf"),
                    "settings": {"ctx_max": 32768},
                    "env": {"HF_TOKEN": secret_env_val, "SAFE_VAR": "1"},
                    "args": ["--api-key", secret_arg_val],
                },
            )
            eng = _DummyEngine()
            srv = http_server.MayaHTTPServer(
                eng,  # type: ignore[arg-type]
                config=http_server.ServeConfig(
                    host="127.0.0.1",
                    port=0,
                    model_id="qwen4moe",
                    configs_dir=p.managed_configs_dir,
                    models_dir=p.models_dir,
                    settings_file=p.settings_file,
                    require_control_session=True,
                ),
            )
            _, port = srv.start_background()
            try:
                # 1. Foreign Host rejected (DNS rebinding guard)
                st, _, _ = _http_req(port, "GET", "/health", headers={"Host": "evil.attacker.test:8080"})
                self.assertEqual(st, 403)

                # 2. Blanket wildcard CORS removed; foreign Origin OPTIONS rejected with 403
                st, hdrs, _ = _http_req(port, "OPTIONS", "/api/models", headers={"Origin": "https://evil.example"})
                self.assertEqual(st, 403)
                self.assertNotIn("access-control-allow-origin", hdrs)

                same_origin = f"http://127.0.0.1:{port}"
                st, hdrs, _ = _http_req(port, "OPTIONS", "/api/models", headers={"Origin": same_origin})
                self.assertEqual(st, 204)
                self.assertEqual(hdrs.get("access-control-allow-origin"), same_origin)

                # 3. Unauthenticated browser/local control read & write rejected when require_control_session=True
                st, _, _ = _http_req(port, "GET", "/api/models", headers={"Origin": same_origin})
                self.assertEqual(st, 403)
                st, _, _ = _http_req(
                    port,
                    "POST",
                    "/settings",
                    body={"defaults": {"temperature": 0.5}},
                    headers={"Origin": "https://evil.example", "Sec-Fetch-Site": "cross-site"},
                )
                self.assertEqual(st, 403)

                # 4. Establish short-lived session via POST /api/session
                st, _, raw = _http_req(
                    port,
                    "POST",
                    "/api/session",
                    body={},
                    headers={"Origin": same_origin, "X-Maya-Requested-With": "MayaUI"},
                )
                self.assertEqual(st, 200)
                sess_doc = json.loads(raw.decode("utf-8"))
                sess_tok = sess_doc["session_token"]
                csrf_tok = sess_doc["csrf_token"]
                self.assertGreaterEqual(len(sess_tok), 32)

                # 5. Non-JSON Content-Type on JSON mutation MUST return 415 Unsupported Media Type
                st, _, _ = _http_req(
                    port,
                    "POST",
                    "/settings",
                    body='{"defaults": {"temperature": 0.5}}',
                    headers={
                        "Content-Type": "text/plain",
                        "Origin": same_origin,
                        "X-Maya-Session": sess_tok,
                        "X-Maya-CSRF": csrf_tok,
                        "X-Maya-Requested-With": "MayaUI",
                    },
                )
                self.assertEqual(st, 415)

                # 6. Authenticated control read succeeds AND strips ALL secrets from models_control & /health (P1-06)
                st, _, raw_models = _http_req(
                    port,
                    "GET",
                    "/api/models",
                    headers={
                        "Origin": same_origin,
                        "X-Maya-Session": sess_tok,
                        "X-Maya-CSRF": csrf_tok,
                        "X-Maya-Requested-With": "MayaUI",
                    },
                )
                self.assertEqual(st, 200)
                text_models = raw_models.decode("utf-8")
                self.assertNotIn(secret_env_val, text_models)
                self.assertNotIn(secret_arg_val, text_models)
                parsed_models = json.loads(text_models)
                self.assertNotIn("env", parsed_models["models"][0]["settings"])

                st, _, raw_health = _http_req(port, "GET", "/health")
                self.assertEqual(st, 200)
                text_health = raw_health.decode("utf-8")
                self.assertNotIn("LEAK_ME_NEVER", text_health)
                self.assertNotIn("SECRET_PROMPT", text_health)
                self.assertNotIn("TOPSECRET", text_health)

                # 7. index.html injects short-lived session token and strict CSP header (no inline script!)
                st, hdrs, raw_idx = _http_req(port, "GET", "/")
                self.assertEqual(st, 200)
                self.assertIn("script-src 'self'", hdrs.get("content-security-policy", ""))
                self.assertIn(b'meta name="maya-session-token"', raw_idx)
                self.assertNotIn(b"<script>\n", raw_idx)
            finally:
                srv.stop()

    def test_p0_s2_safe_model_and_leftover_deletion_refuses_symlinks_state_and_shared_shards(self) -> None:
        with tempfile.TemporaryDirectory(prefix="maya-p0s2-") as td:
            p = paths.resolve_paths(data_dir=Path(td))
            p.ensure_dirs()
            shared_gguf = p.models_dir / "shared.gguf"
            _k, _v = b"general.architecture", b"qwen4moe"
            shared_gguf.write_bytes(
                b"GGUF"
                + struct.pack("<IQQ", 3, 0, 1)
                + struct.pack("<Q", len(_k)) + _k
                + struct.pack("<I", 8)
                + struct.pack("<Q", len(_v)) + _v
            )
            outside_file = Path(td) / "victim.json"
            outside_file.write_text('{"important": true}', encoding="utf-8")
            active_ptr = p.managed_configs_dir / "active_release.json"
            active_ptr.write_text('{"version": "2.0.0"}', encoding="utf-8")
            sym_cfg = p.managed_configs_dir / "maya-sym.json"
            sym_cfg.symlink_to(outside_file)

            cfg_a = p.managed_configs_dir / "maya-a.json"
            cfg_b = p.managed_configs_dir / "maya-b.json"
            config_store.save_config(cfg_a, {"model_id": "qwen4moe", "model_path": str(shared_gguf)})
            config_store.save_config(cfg_b, {"model_id": "qwen4moe", "model_path": str(shared_gguf)})

            eng = _DummyEngine()
            srv = http_server.MayaHTTPServer(
                eng,  # type: ignore[arg-type]
                config=http_server.ServeConfig(
                    host="127.0.0.1",
                    port=0,
                    model_id="qwen4moe",
                    configs_dir=p.managed_configs_dir,
                    models_dir=p.models_dir,
                    settings_file=p.settings_file,
                    active_config_file="maya-a.json",
                    require_control_session=False,
                ),
            )
            _, port = srv.start_background()
            try:
                # 1. Refuse deleting active_release.json
                st, _, _ = _http_req(port, "POST", "/api/models/delete", body={"file": "active_release.json"})
                self.assertEqual(st, 403)
                self.assertTrue(active_ptr.exists())

                # 2. Refuse deleting symlink config, then remove symlink so fail-closed ref scan allows testing 3b
                st, _, _ = _http_req(port, "POST", "/api/models/delete", body={"file": "maya-sym.json"})
                self.assertEqual(st, 403)
                self.assertTrue(outside_file.exists())
                sym_cfg.unlink()

                # 3a. Deleting currently active maya-a.json MUST be refused (409) under P0-S2!
                st, _, _ = _http_req(port, "POST", "/api/models/delete", body={"file": "maya-a.json", "files": True})
                self.assertEqual(st, 409)
                self.assertTrue(cfg_a.exists())
                self.assertTrue(shared_gguf.exists())

                # 3b. Deleting non-active maya-b.json with files=True MUST preserve shared_gguf and report delete_weights=False!
                st, _, raw = _http_req(port, "POST", "/api/models/delete", body={"file": "maya-b.json", "files": True})
                self.assertEqual(st, 200)
                doc = json.loads(raw.decode("utf-8"))
                self.assertFalse(doc["delete_weights"])
                self.assertTrue(shared_gguf.exists(), "shared shard MUST NOT be deleted while referenced by maya-a.json")
                self.assertFalse(cfg_b.exists())

                # 4. Leftover delete refuses referenced shard, non-model extensions, and symlinks!
                st, _, _ = _http_req(port, "POST", "/api/models/leftovers", body={"path": str(shared_gguf)})
                self.assertEqual(st, 400)
                self.assertTrue(shared_gguf.exists())

                bad_txt = p.models_dir / "notes.txt"
                bad_txt.write_text("keep me", encoding="utf-8")
                st, _, _ = _http_req(port, "POST", "/api/models/leftovers", body={"path": str(bad_txt)})
                self.assertEqual(st, 400)
                self.assertTrue(bad_txt.exists())

                sym_w = p.models_dir / "link.gguf"
                sym_w.symlink_to(outside_file)
                st, _, _ = _http_req(port, "POST", "/api/models/leftovers", body={"path": str(sym_w)})
                self.assertEqual(st, 400)
                self.assertTrue(outside_file.exists())
            finally:
                srv.stop()


class TestP101P102SwitchAndLaunchSpec(unittest.TestCase):
    def test_launch_spec_unity_and_engine_factory_no_undefined_vars(self) -> None:
        spec = cli.build_launch_spec(
            Path("/opt/maya-core"),
            {"model": "qwen4moe", "model_path": "/m/a.gguf", "ctx_max": 32768},
            base_env={"MAYA_TEST": "1"},
            parallel=2,
            ready_timeout=15.0,
        )
        sw_spec = spec.with_target(model_id="glm53", model_path="/m/b.gguf", env_overrides={"EXTRA": "2"})
        self.assertIn("/m/b.gguf", sw_spec.command)
        self.assertNotIn("/m/a.gguf", sw_spec.command)
        self.assertEqual(sw_spec.env_dict(), {"EXTRA": "2", "MAYA_TEST": "1"})
        eng = cli.create_engine_from_launch_spec(sw_spec)
        self.assertIsInstance(eng, engine_process.EngineProcess)

    def test_supervisor_drain_failure_rollback_and_models_controller_no_false_commit(self) -> None:
        eng_a = _DummyEngine("qwen4moe", running=True)
        # Drain timeout aborts cleanly WITHOUT stopping eng_a!
        sup_busy = supervisor.EngineSupervisor(
            eng_a,  # type: ignore[arg-type]
            initial_spec=supervisor.ModelRuntimeSpec(model_id="qwen4moe"),
            drain_timeout=0.05,
            active_request_count=lambda: 2,
        )
        with self.assertRaises(supervisor.SwitchError) as ctx:
            sup_busy.switch(supervisor.ModelRuntimeSpec(model_id="glm53"))
        self.assertTrue(ctx.exception.rolled_back)
        self.assertTrue(eng_a.is_running)

        # ModelsController MUST NOT commit when _on_switch returns False or is None.
        with tempfile.TemporaryDirectory(prefix="maya-p101-") as td:
            cfg = Path(td) / "maya-glm53.json"
            config_store.save_config(cfg, {"model_id": "glm53", "model_path": "/m/glm53.gguf"})
            mc_none = models_control.ModelsController(active_model_id="qwen4moe", configs_dir=Path(td), on_switch=None)
            with self.assertRaises(models_control.ModelsControlError):
                mc_none.switch_model({"file": cfg.name})
            self.assertEqual(mc_none.active_model_id, "qwen4moe")

            mc_false = models_control.ModelsController(
                active_model_id="qwen4moe", configs_dir=Path(td), on_switch=lambda _p, _c: False
            )
            with self.assertRaises(models_control.ModelsControlError):
                mc_false.switch_model({"file": cfg.name})
            self.assertEqual(mc_false.active_model_id, "qwen4moe")

    def test_p1_02_explicit_keep_replace_delete_env_patch(self) -> None:
        with tempfile.TemporaryDirectory(prefix="maya-p102-") as td:
            cfg = Path(td) / "maya-qwen4moe.json"
            config_store.save_config(
                cfg,
                {
                    "model_id": "qwen4moe",
                    "model_path": "/m/q4.gguf",
                    "settings": {"ctx_max": 32768, "parallel": 2},
                    "env": {"KEEP_ME": "yes", "REPLACE_ME": "old", "DELETE_ME": "bye"},
                },
            )
            mc = models_control.ModelsController(active_model_id="qwen4moe", configs_dir=Path(td))
            rev = mc.list_models()["models"][0]["revision"]
            mc.update_model_settings(
                {
                    "file": cfg.name,
                    "expected_revision": rev,
                    "env_mode": "patch",
                    "settings": {"parallel": None, "env": {"REPLACE_ME": "new", "DELETE_ME": ""}},
                }
            )
            reloaded = config_store.read_config(cfg).config
            self.assertEqual(reloaded["env"]["KEEP_ME"], "yes")
            self.assertEqual(reloaded["env"]["REPLACE_ME"], "new")
            self.assertNotIn("DELETE_ME", reloaded["env"])
            self.assertNotIn("parallel", reloaded["settings"])


class TestP001ThroughP007AndInstallers(unittest.TestCase):
    def _run_repo_py(self, code: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [sys.executable, "-c", code],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            check=False,
        )

    def test_p0_02_cutover_rejects_summary_only_non_int_non_finite_stale_and_runs_both_modes(self) -> None:
        probe = (
            "import json, sys; sys.path.insert(0, '.'); "
            "from tools import maya_core_cutover as c; "
            "rep = c.build_status_report(include_evidence=False); "
            "e1 = c.validate_cutover_json(rep, require_all_ready=True); "
            "rep_full = c.build_status_report(include_evidence=True); "
            "rep_full['models'][0]['cutover_stage'] = True; "
            "e2 = c.validate_cutover_json(rep_full); "
            "rep_stale = c.build_status_report(include_evidence=True); "
            "rep_stale['evidence']['qwen4moe']['stale'] = True; "
            "e3 = c.validate_cutover_json(rep_stale); "
            "print(json.dumps({'e1': e1, 'e2': e2, 'e3': e3}))"
        )
        res = self._run_repo_py(probe)
        self.assertEqual(res.returncode, 0, res.stderr)
        data = json.loads(res.stdout)
        self.assertTrue(any("evidence" in e.lower() for e in data["e1"]), data["e1"])
        self.assertTrue(any("exact integer" in e for e in data["e2"]), data["e2"])
        self.assertTrue(any("stale" in e for e in data["e3"]), data["e3"])

        # Both --validate-docs AND --release-check run together (never short-circuit on valid docs!)
        cli_res = subprocess.run(
            [
                sys.executable,
                str(REPO_ROOT / "tools" / "maya_core_cutover.py"),
                "--validate-docs",
                "--release-check",
                "--root",
                str(REPO_ROOT),
            ],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(cli_res.returncode, 1)

    def test_p0_04_strict_json_pin_check_and_spec_exclusion(self) -> None:
        # Duplicate keys at nested depth rejected
        with self.assertRaises(ValueError):
            crypto.strict_json_loads('{"outer": {"a": 1, "a": 2}}')
        # Non-finite constant rejected
        with self.assertRaises(ValueError):
            crypto.strict_json_loads('{"x": NaN}')

        # Packager rejects derived pubkey mismatch against PINNED_RELEASE_PUBLIC_KEYS when enforce_pinned_key=True
        with tempfile.TemporaryDirectory(prefix="maya-p004-pin-") as td:
            fake_bin = Path(td) / "maya-core"
            fake_bin.write_bytes(b"\x7fELF" + b"\x00" * 64)
            code = (
                "import sys\nfrom pathlib import Path\nsys.path.insert(0, '.')\n"
                "from tools import maya_core_release_pack as p\n"
                f"td = Path({td!r})\n"
                "try:\n"
                "    p.stage_production_release(\n"
                "        out_dir=td / 'out', engine_bin=td / 'maya-core', version='2.0.0',\n"
                "        platform_id='linux-x64',\n"
                "        base_url='https://github.com/mw00/MayaEngine/releases/download/v2.0.0',\n"
                "        signing_seed=bytes([0x11]) * 32, key_id='maya-v2-release-2026', enforce_pinned_key=True,\n"
                "    )\n"
                "    sys.exit(2)\n"
                "except p.ReleasePackError:\n"
                "    sys.exit(0)\n"
            )
            res = self._run_repo_py(code)
            self.assertEqual(res.returncode, 0, res.stderr)

    def test_p0_05_release_set_rejects_duplicate_modules_and_latest_fallback(self) -> None:
        idx = {
            "schema": 2,
            "channel": "production",
            "version": "2.0.0",
            "core": {"2.0.0": {"sha256": "a" * 64, "url": "https://github.com/mw00/MayaEngine/releases/download/v2.0.0/c.zip", "size": 10}},
            "packs": {},
            "modules": {
                "qwen4moe": {"latest": "1.9.0", "1.9.0": {"sha256": "b" * 64, "url": "https://github.com/mw00/MayaEngine/releases/download/v2.0.0/m.zip", "size": 10}},
            },
            "releases": {"2.0.0": {"core": "2.0.0", "packs": [], "modules": {"qwen4moe": "2.0.0"}}},
        }
        with self.assertRaises(release_index.ReleaseIndexError):
            release_index.resolve_release_set(idx, version="2.0.0", modules=["qwen4moe", "qwen4moe"])
        with self.assertRaises(release_index.ReleaseIndexError):
            release_index.resolve_release_set(idx, version="2.0.0", modules=["qwen4moe"])

    def test_p0_07_numeric_repo_id_private_false_and_no_auto_redirect_opener(self) -> None:
        self.assertEqual(repo_identity.PRIVATE_DEV_SLUGS, ())
        # Missing or non-False 'private' MUST be rejected
        for bad_priv in (None, True, 0, "false"):
            payload: dict[str, Any] = {
                "id": repo_identity.PUBLIC_REPO_ID,
                "full_name": "mw00/MayaEngine",
                "owner": {"login": "mw00"},
            }
            if bad_priv is not None:
                payload["private"] = bad_priv
            with self.assertRaises(repo_identity.RepoIdentityError):
                repo_identity.verify_official_repo_payload(payload)

        # Explicit private=False passes
        ok = repo_identity.verify_official_repo_payload(
            {"id": repo_identity.PUBLIC_REPO_ID, "private": False, "full_name": "mw00/MayaEngine", "owner": {"login": "mw00"}}
        )
        self.assertEqual(ok["repo_id"], 1407997858)

        # Conflicting github_repo_id vs repo_id rejected
        with self.assertRaises(repo_identity.RepoIdentityError):
            repo_identity.verify_index_repo_identity(
                {"repo": "mw00/MayaEngine", "github_repo_id": 1407997858, "repo_id": 999999999}
            )

        # Cross-purpose CDN -> API redirect rejected
        hop_check = repo_identity.make_official_redirect_validator(allow_cdn=True, allow_api=True)
        with self.assertRaises(repo_identity.RepoIdentityError):
            hop_check(
                "https://objects.githubusercontent.com/release/asset.zip",
                "https://api.github.com/repositories/1407997858/releases/latest",
                302,
            )

        # Auto-following custom opener blocked when forbid_auto_redirect_opener=True
        class _AutoFollowResp:
            status = 200
            def geturl(self) -> str:
                return "https://github.com/mw00/MayaEngine/releases/download/v2.0.0/other.json"
            def close(self) -> None:
                pass

        class _AutoFollowOpener:
            def open(self, _req: Any, timeout: float = 30.0) -> Any:
                return _AutoFollowResp()

        cfg = downloader.DownloadConfig(forbid_auto_redirect_opener=True)
        with self.assertRaises(downloader.DownloadError):
            downloader.open_url_with_redirects(
                "https://github.com/mw00/MayaEngine/releases/download/v2.0.0/index.json",
                headers={},
                config=cfg,
                opener=_AutoFollowOpener(),
            )

    def test_p0_d1_d2_p1_d3_installers_and_packaging_checks(self) -> None:
        pyproj = (REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8")
        self.assertIn("[project.gui-scripts]", pyproj)
        self.assertIn("**/*.woff2", pyproj)
        self.assertIn("**/*.webmanifest", pyproj)
        self.assertIn("**/*.txt", pyproj)
        self.assertIn("[tool.setuptools.exclude-package-data]", pyproj)
        self.assertIn("**/*.spec", pyproj)

        linux_build = (REPO_ROOT / "packaging/linux/build-installer.sh").read_text(encoding="utf-8")
        self.assertIn("maya_app/web/icon-512.png", linux_build)
        self.assertNotIn("serve/web/icon-192.png", linux_build)
        self.assertIn("EXPECTED_PAYLOAD_SHA256", linux_build)
        self.assertNotIn('exec "$PY_BIN"', linux_build)

        win_inst = (REPO_ROOT / "packaging/windows/install-per-user.ps1").read_text(encoding="utf-8")
        self.assertNotIn("verified = $true", win_inst)
        self.assertIn("--data-dir", win_inst)

        win_iss = (REPO_ROOT / "packaging/windows/MayaEngine.iss").read_text(encoding="utf-8")
        self.assertIn("install-per-user.ps1", win_iss)
        self.assertIn("uninstall.ps1", win_iss)
        self.assertIn("CurUninstallStepChanged", win_iss)
        self.assertIn("ResultCode <> 0", win_iss)
        self.assertIn("maya-stage", win_iss)
        self.assertNotIn("[UninstallRun]", win_iss)

        # Linux install.py refuses unsigned payload/release/ and refuses tampered uninstall manifest targets
        inst_py = str(REPO_ROOT / "packaging" / "linux" / "install.py")
        with tempfile.TemporaryDirectory(prefix="maya-linux-inst-") as td:
            tdp = Path(td)
            payload = tdp / "payload"
            (payload / "app" / "maya_app").mkdir(parents=True)
            (payload / "app" / "maya_app" / "__init__.py").write_text('__version__ = "2.0.0"\n', encoding="utf-8")
            (payload / "release").mkdir()
            (payload / "release" / "maya-core").write_bytes(b"unsigned")
            bad_res = subprocess.run(
                [
                    sys.executable, inst_py,
                    "--payload-dir", str(payload),
                    "--prefix", str(tdp / "pref"),
                    "--bin-dir", str(tdp / "bin"),
                    "--desktop-dir", str(tdp / "desk"),
                ],
                capture_output=True, text=True, check=False,
            )
            self.assertNotEqual(bad_res.returncode, 0, "unsigned release payload must be rejected")

            # Clean install without unsigned release, then tamper manifest to point at an outside victim file
            (payload / "release" / "maya-core").unlink()
            (payload / "release").rmdir()
            ok_res = subprocess.run(
                [
                    sys.executable, inst_py,
                    "--payload-dir", str(payload),
                    "--prefix", str(tdp / "pref"),
                    "--bin-dir", str(tdp / "bin"),
                    "--desktop-dir", str(tdp / "desk"),
                ],
                capture_output=True, text=True, check=False,
            )
            self.assertEqual(ok_res.returncode, 0, ok_res.stderr)
            victim = tdp / "victim_do_not_delete.txt"
            victim.write_text("precious", encoding="utf-8")
            mpath = tdp / "pref" / "install_manifest.json"
            mdoc = json.loads(mpath.read_text(encoding="utf-8"))
            mdoc["icon_file"] = str(victim)
            mpath.write_text(json.dumps(mdoc), encoding="utf-8")
            un_res = subprocess.run(
                [sys.executable, inst_py, "--uninstall", "--prefix", str(tdp / "pref")],
                capture_output=True, text=True, check=False,
            )
            self.assertEqual(un_res.returncode, 0, un_res.stderr)
            self.assertTrue(victim.exists(), "uninstall MUST NOT delete non-owned files from tampered manifest")


class TestP1S3S4S5C10405AndP2(unittest.TestCase):
    def test_p1_s4_archive_preflight_png_bomb_and_static_symlink_rejection(self) -> None:
        with tempfile.TemporaryDirectory(prefix="maya-p1s4-") as td:
            tdp = Path(td)
            # 1. Duplicate normalised & case-colliding archive entries rejected
            z_case = tdp / "case.zip"
            with zipfile.ZipFile(z_case, "w") as zf:
                zf.writestr("Readme.txt", "a")
                zf.writestr("readme.txt", "b")
            with self.assertRaises(manager.InstallError):
                manager._safe_extract_archive(z_case, tdp / "out_case")

            # 2. Windows reserved name rejected
            z_res = tdp / "res.zip"
            with zipfile.ZipFile(z_res, "w") as zf:
                zf.writestr("sub/CON.txt", "bad")
            with self.assertRaises(manager.InstallError):
                manager._safe_extract_archive(z_res, tdp / "out_res")

            # 3. Byte budget cap enforced
            z_big = tdp / "big.zip"
            with zipfile.ZipFile(z_big, "w") as zf:
                zf.writestr("a.bin", b"A" * 2048)
            with self.assertRaises(manager.InstallError):
                manager._safe_extract_archive(z_big, tdp / "out_big", max_bytes=1024)

            # 4. PNG inflate bomb rejected before allocating gigabytes
            bomb_idat = zlib.compress(b"\x00" * 100000)
            png_bomb = _make_png(2, 2, bomb_idat)  # expects 2*(2*3+1) = 14 bytes, bomb expands to 100000!
            with self.assertRaises(ValueError):
                web_api.decode_image_bytes(png_bomb)

            # 5. Static asset symlink rejection (index.html and fonts/)
            wdir = tdp / "web"
            wdir.mkdir()
            secret = tdp / "secret.txt"
            secret.write_text("SECRET_STATIC", encoding="utf-8")
            (wdir / "index.html").symlink_to(secret)
            (wdir / "fonts").mkdir()
            (wdir / "fonts" / "evil.woff2").symlink_to(secret)
            eng = _DummyEngine()
            srv = http_server.MayaHTTPServer(
                eng,  # type: ignore[arg-type]
                config=http_server.ServeConfig(host="127.0.0.1", port=0, web_dir=wdir, enable_web_ui=True),
            )
            _, port = srv.start_background()
            try:
                st1, _, _ = _http_req(port, "GET", "/")
                self.assertEqual(st1, 404)
                st2, _, _ = _http_req(port, "GET", "/fonts/evil.woff2")
                self.assertEqual(st2, 404)
            finally:
                srv.stop()

    def test_p1_s5_resumable_stream_registry_owner_bounds_expiry_and_cursor_errors(self) -> None:
        reg = http_server._ResumableStreamRegistry(max_jobs=4, max_live_jobs=2, max_job_bytes=2048, max_readers_per_job=2, ttl_s=0.05)
        j1 = reg.create(owner_id="owner-a")
        self.assertGreaterEqual(len(j1.job_id), 32)
        j2 = reg.create(owner_id="owner-b")
        # Live job cap enforced
        with self.assertRaises(http_server.StreamRegistryError) as ctx_cap:
            reg.create(owner_id="owner-a")
        self.assertEqual(ctx_cap.exception.status, 429)

        # Cross-owner access & cancel rejected with 403
        with self.assertRaises(http_server.StreamRegistryError) as ctx_own:
            reg.get(j1.job_id, owner_id="owner-b")
        self.assertEqual(ctx_own.exception.status, 403)
        with self.assertRaises(http_server.StreamRegistryError) as ctx_can:
            reg.cancel(j1.job_id, owner_id="owner-b")
        self.assertEqual(ctx_can.exception.status, 403)

        # Ahead-of-tail cursor rejected explicitly instead of hanging
        j1.append({"delta": "hi"})
        with self.assertRaises(http_server.StreamRegistryError) as ctx_cur:
            list(j1.iter_from(99))
        self.assertEqual(ctx_cur.exception.code, "cursor_out_of_range")

        # Expire on lookup -> 410 stream_evicted
        j1.finish()
        j2.finish()
        time.sleep(0.08)
        with self.assertRaises(http_server.StreamRegistryError) as ctx_exp:
            reg.get(j1.job_id, owner_id="owner-a")
        self.assertEqual(ctx_exp.exception.status, 410)

    def test_p1_c1_shared_pricing_atomic_batch_and_restart_persistence(self) -> None:
        self.assertEqual(pricing.PRICES_AS_OF, "2026-12")
        self.assertEqual(catalog.DEFAULT_API_PRICES, pricing.DEFAULT_API_PRICES)
        self.assertEqual(web_api.DEFAULT_API_PRICES, pricing.DEFAULT_API_PRICES)
        with tempfile.TemporaryDirectory(prefix="maya-p1c1-") as td:
            pfile = Path(td) / "api_prices.json"
            t1 = web_api.SavingsTracker(prices_path=pfile)
            # Mixed valid + invalid batch MUST be atomic (qwen4moe MUST remain unchanged!)
            with self.assertRaises(ValueError):
                t1.update_prices(
                    {
                        "qwen4moe": {"input_per_m": 0.99},
                        "ds4": {"input_per_m": -5.0},
                    }
                )
            self.assertEqual(t1.savings_snapshot()["effective_prices"]["qwen4moe"]["input_per_m"], 0.06)

            # Valid update persists across restart AND keeps default_prices distinct from effective_prices!
            t1.update_prices({"qwen4moe": {"input_per_m": 0.12}})
            t2 = web_api.SavingsTracker(prices_path=pfile)
            snap = t2.savings_snapshot()
            self.assertEqual(snap["effective_prices"]["qwen4moe"]["input_per_m"], 0.12)
            self.assertEqual(snap["default_prices"]["qwen4moe"]["input_per_m"], 0.06)

    def test_p1_04_user_defined_type4_tokens_preserved_separately_from_control(self) -> None:
        kv = {
            "tokenizer.ggml.model": "unigram",
            "tokenizer.ggml.tokens": ["<unk>", "<s>", "</s>", "\u2581hello", "<|custom_user|>"],
            "tokenizer.ggml.scores": [0.0, 0.0, 0.0, -1.0, 0.0],
            "tokenizer.ggml.token_type": [2, 3, 3, 1, 4],  # 3=CONTROL, 4=USER_DEFINED
            "tokenizer.ggml.bos_token_id": 1,
            "tokenizer.ggml.eos_token_id": 2,
            "tokenizer.ggml.unknown_token_id": 0,
        }
        tok = gguf_loader.from_gguf(gguf_loader.GGUFMetadata(version=3, tensor_count=0, kv_count=len(kv), kv=kv))
        self.assertIn("<|custom_user|>", tok.added_tokens)
        self.assertNotIn("<|custom_user|>", tok.special_tokens)
        # Type-4 user-defined token still matches atomically when parse_special=False!
        ids = tok.encode("hello<|custom_user|>", parse_special=False)
        self.assertIn(4, ids)
        self.assertIn("<|custom_user|>", tok.decode(ids, skip_special_tokens=True))

    def test_p1_05_transactional_tool_call_never_commits_partial_args_on_later_error(self) -> None:
        dialect = NemoChonkDialect()
        # First arg valid ("a": 1), second arg malformed ("b": broken) -> MUST NOT commit partial {"a": 1},
        # AND MUST recover the valid sibling call!
        broken_later = (
            '[TOOL_CALLS]danger[ARGS]{"a": 1, "b": not_valid_json}'
            '[TOOL_CALLS]safe_op[ARGS]{"path": "ok.txt"}'
        )
        for chunk in (1, 4, len(broken_later)):
            res = dialect.parse(broken_later, chunk_size=chunk)
            self.assertEqual([(c.name, c.arguments) for c in res.tool_calls], [("safe_op", {"path": "ok.txt"})])
            self.assertIn("danger", res.content)

    def test_p2_version_hygiene_coverage_and_agent_bench_breakdown(self) -> None:
        version = (REPO_ROOT / "VERSION").read_text(encoding="utf-8").strip()
        self.assertEqual(maya_app.__version__, version)
        code = (
            "import json, sys; from pathlib import Path; sys.path.insert(0, '.'); "
            "from tools import check_legacy_retirement as clr, agent_bench as ab; "
            "root = Path('.').resolve(); "
            "files = sorted(p.relative_to(root).as_posix() for p in clr._iter_hygiene_files(root)); "
            "reqs = ["
            "  {'kind': 'turn', 't_send': 0.0, 't_first': 0.1, 't_done': 1.0, 'prompt_tokens': 10, 'output_tokens': 20},"
            "  {'kind': 'turn', 't_send': 0.5, 't_first': None, 't_done': None, 'error': 'timeout'},"
            "  {'kind': 'turn', 't_send': 0.8, 't_first': 0.9, 't_done': None},"
            "]; "
            "s = ab.summarize(reqs, warmup=0.0, duration=5.0); "
            "print(json.dumps({'files': files, 's': s}))"
        )
        res = subprocess.run([sys.executable, "-c", code], cwd=str(REPO_ROOT), capture_output=True, text=True, check=False)
        self.assertEqual(res.returncode, 0, res.stderr)
        out = json.loads(res.stdout)
        self.assertIn("maya_app/web/md.js", out["files"])
        self.assertIn("maya_app/web/theme-init.js", out["files"])
        s = out["s"]
        self.assertEqual(s["admitted"], 3)
        self.assertEqual(s["completed"], 1)
        self.assertEqual(s["incomplete"], 1)
        self.assertEqual(s["failed"], 1)
        self.assertEqual(s["admitted"], s["completed"] + s["incomplete"] + s["failed"])

    def test_p0_06_immutable_content_keyed_release_and_tampered_rollback_rejection(self) -> None:
        with tempfile.TemporaryDirectory(prefix="maya-p006-") as td:
            tdp = Path(td)
            data_dir = tdp / "data"
            art_dir = tdp / "arts"
            art_dir.mkdir()
            priv, pub = crypto.generate_ed25519_keypair()

            def _make_core_zip(ver: str, marker: bytes) -> tuple[Path, str]:
                zp = art_dir / f"core-{ver}-{marker.decode()}.zip"
                with zipfile.ZipFile(zp, "w") as zf:
                    zi = zipfile.ZipInfo("maya-core")
                    zi.external_attr = 0o100755 << 16
                    zf.writestr(zi, f"#!/bin/sh\necho 'packs: cpu {marker.decode()}'\nexit 0\n".encode("utf-8"))
                    zf.writestr("core_manifest.json", json.dumps({"schema": 1, "version": ver, "entrypoint": "maya-core"}))
                return zp, crypto.sha256_file(zp)

            z1, sha1 = _make_core_zip("2.0.0", b"buildA")
            z2, sha2 = _make_core_zip("2.0.1", b"buildB")
            mgr = manager.InstallManager(data_dir, public_key=pub)
            r1 = mgr._stage_and_activate_release_set(
                rel_ver="2.0.0",
                core_archive=z1,
                core_sha=sha1,
                core_entrypoint="maya-core",
                pack_archives={},
                mod_archives={},
                source="test",
                probe_binary=True,
                module_check_hook=None,
            )
            self.assertRegex(r1.release_dir.name, r"^2\.0\.0-[0-9a-f]{12}$")
            self.assertRegex(r1.release_key, r"^2\.0\.0-[0-9a-f]{12}$")
            self.assertTrue(mgr.release_meta_path(r1.release_key).is_file())
            self.assertFalse((r1.release_dir / "release_manifest.json").exists())

            r2 = mgr._stage_and_activate_release_set(
                rel_ver="2.0.1",
                core_archive=z2,
                core_sha=sha2,
                core_entrypoint="maya-core",
                pack_archives={},
                mod_archives={},
                source="test",
                probe_binary=True,
                module_check_hook=None,
            )
            self.assertRegex(r2.release_dir.name, r"^2\.0\.1-[0-9a-f]{12}$")
            self.assertNotEqual(r1.release_dir, r2.release_dir)

            # Tamper with previous release dir and verify rollback rejects it!
            (r1.release_dir / "maya-core").write_bytes(b"TAMPERED")
            with self.assertRaises(manager.RollbackError):
                mgr.rollback_release(probe_binary=False)

    def test_p1_06_engine_process_health_redacts_secrets_and_paths(self) -> None:
        ep = engine_process.EngineProcess(["/opt/maya-core", "--serve", "--api-key", "SECRET_CLI_VAL"])
        ep.info = {"model": "qwen4moe", "api_key": "SECRET_INFO_KEY", "prompt": "PRIVATE_PROMPT", "arch": "qwen4moe"}
        h = ep.health()
        dumped = json.dumps(h)
        self.assertNotIn("SECRET_CLI_VAL", dumped)
        self.assertNotIn("SECRET_INFO_KEY", dumped)
        self.assertNotIn("PRIVATE_PROMPT", dumped)
        self.assertEqual(h["info"]["model"], "qwen4moe")


if __name__ == "__main__":
    unittest.main()
