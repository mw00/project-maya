# SPDX-License-Identifier: Apache-2.0
# Spec: docs/maya-core/spec/test-runner.md
"""Regression tests closing all 12 non-deferred Round 2 findings on MayaEngine v2.0.0.

Covers:
  1. P0-2: 0.0.0.0 / :: wildcard bind probes loopback while preserving service bind and control policy;
           unsupported bind host reports actionable recovery; real startup exceptions caught cleanly
           after resource cleanup; installed handoff uses allow_empty_start=False.
  2. P1-1: Implicit active v1 selection (mtime + backend filter) never falls through to an older family
           when the newest config is retired or fails; exact config_file passed to run_launch;
           persisted selected_model.json verified; reused on-disk configs validated via assembly.
  3. R2-2: Same-weight presets reuse deterministic slugs by (legacy_config_file, file_identity) without
           multiplying -2/-3 suffixes across repeated or reversed imports.
  4. P1-2: Durable migration plan in v2_upgrade_import.json reconciles exact slugs and library IDs
           after real mid-migration interruption between config write and library replacement, plus
           packaged-install recovery docs in docs/LEGACY_MODELS.md.
  5. P0-3: Real v1 producer formats for all 6 families (ds4 --dspark on/none, ik2 GGUF + legacy
           mtp.safetensors rejection, glm53, hy4 pack/drafter/*.dfly2 + --vision off, qwen4moe,
           nemochonk), single-point GPU normalization & extra_args --gpus stripping across all paths,
           and single-external-drafter exclusivity validation.
  6. R2-1: Qwen4 valued --mtp <FILE> preserved in config, companions, library, and CLI emission
           distinctly from Hy4 bare --mtp.
  7. P1-12: Non-Qwen4 explicit Engram overrides never emit Qwen4-only --ple and stop before linking
            with localized subordinate reason code; Qwen4 PLE+Engram conflict rejected.
  8. P1-3: Operational retry failures never invent v2_upgrade_notice.json without legacy evidence,
           stay visible even when the one-off migration notice was previously dismissed, and
           maya_app.__version__ propagates consistently across cli.py serve and /api/upgrade-notice.
  9. R2-3: Monotonic _upgradeNoticeSeq ignores stale overlapping responses, settles canceled retry
           promises, preserves visible notices across transient errors, and never resurrects after
           dismissal (executed live in Node when available, plus structural assertions).
 10. P2-2: Structured subordinate reason codes translated across all 6 locales with matching key/
           placeholder sets and zero raw English exception interpolation.
 11. P1-5: Clean-start Quickstart consistency across all 6 READMEs plus v2.0.0 top sections and
           v1.2.48 legacy banners in docs/SETUP.md and docs/WINDOWS.md.
 12. P1-7: Trailing spaces removed in docs/AMD_MAYA.md and internal host/audit labels cleaned in
           tools/qwen4/SYCL_TOOLCHAIN.md, tools/intel_hy4_gate/nv.sh, tests/maya-core/CMakeLists.txt,
           and tests/maya-core/p5b_workers_jup_fixes_test.cpp.
"""

from __future__ import annotations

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
import time
import unittest
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Tuple
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import maya_app  # noqa: E402
from maya_app import cli, config_store, launch, legacy_upgrade, paths as maya_paths, serve  # noqa: E402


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
) -> Tuple[int, Dict[str, str], bytes]:
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10.0)
    try:
        hdrs = dict(headers or {})
        hdrs.setdefault("Host", host_header or f"127.0.0.1:{port}")
        if body is not None and "Content-Type" not in hdrs:
            hdrs["Content-Type"] = "application/json"
        conn.request(method, path, body=body, headers=hdrs)
        resp = conn.getresponse()
        raw = resp.read()
        resp_hdrs = {k.lower(): v for k, v in resp.getheaders()}
        return resp.status, resp_hdrs, raw
    finally:
        conn.close()


class _StubEngine:
    def __init__(self, *, running: bool = True) -> None:
        self._running = running
        self.closed = False
        self.info: Dict[str, Any] = {"arch": "qwen4moe"}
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

    def close(self) -> None:
        self._running = False
        self.closed = True


class TestP02HandoffReliability(unittest.TestCase):
    """P0-2: 0.0.0.0 bind separation, startup exception capture, and installed allow_empty_start=False."""

    def test_wildcard_0000_bind_probes_loopback_preserves_service_bind_and_control_policy(self) -> None:
        with tempfile.TemporaryDirectory(prefix="maya-r2-0000-") as td:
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
            port = _free_tcp_port("0.0.0.0")
            captured: Dict[str, Any] = {}

            def _fake_factory(**kwargs: Any) -> Tuple[Any, Any, Any, Any]:
                captured["factory_host"] = kwargs["host"]
                eng = _StubEngine(running=False)
                srv = serve.create_server(
                    eng,
                    host=kwargs["host"],
                    port=kwargs["port"],
                    model_id="maya-core",
                    enable_web_ui=True,
                    api_key=kwargs.get("api_key"),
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
                captured["server_addr"] = srv.server_address
                captured["ready_url"] = url
                captured["state_doc"] = lock.read_existing_state()
                # Verify control policy stays intact on wildcard 0.0.0.0 bind!
                bp = int(srv.bound_port)
                st_no_sess, _, _ = _http_req(bp, "GET", "/settings")
                captured["no_sess_status"] = st_no_sess
                # Mint inference session via api_key -> /settings MUST still return 403 (control scope intact)!
                st_sess, _, raw_sess = _http_req(
                    bp,
                    "POST",
                    "/api/session",
                    headers={
                        "Authorization": "Bearer wildcard-api-key",
                        "Origin": f"http://127.0.0.1:{bp}",
                        "Sec-Fetch-Site": "same-origin",
                        "X-Maya-Requested-With": "MayaUI",
                    },
                    body=b"{}",
                )
                captured["sess_status"] = st_sess
                sdoc = json.loads(raw_sess.decode("utf-8"))
                sess_hdrs = {
                    "X-Maya-Session": sdoc["session_token"],
                    "X-Maya-CSRF": sdoc["csrf_token"],
                    "Origin": f"http://127.0.0.1:{bp}",
                    "Sec-Fetch-Site": "same-origin",
                }
                st_inf_ctrl, _, _ = _http_req(bp, "GET", "/settings", headers=sess_hdrs)
                captured["inf_ctrl_status"] = st_inf_ctrl
                st_bad_host, _, _ = _http_req(
                    bp, "GET", "/settings", headers=sess_hdrs, host_header=f"evil.example:{bp}"
                )
                captured["bad_host_status"] = st_bad_host

            with (
                mock.patch.object(launch, "verify_active_installation", return_value=verified),
                mock.patch.object(cli, "create_unified_runtime_server", side_effect=_fake_factory),
            ):
                outcome = launch.run_launch(
                    paths=paths,
                    host="0.0.0.0",
                    port=port,
                    strict_port=True,
                    open_browser=False,
                    headless=True,
                    production=False,
                    probe_binary=False,
                    allow_empty_start=True,
                    api_key="wildcard-api-key",
                    on_server_ready=_on_ready,
                )

            self.assertTrue(outcome.ok, outcome.error)
            self.assertEqual(outcome.host, "0.0.0.0")
            self.assertEqual(outcome.url, f"http://127.0.0.1:{port}")
            self.assertEqual(captured["factory_host"], "0.0.0.0")
            self.assertEqual(captured["server_addr"][0], "0.0.0.0")
            self.assertEqual(captured["state_doc"]["host"], "127.0.0.1")
            self.assertEqual(captured["state_doc"]["bind_host"], "0.0.0.0")
            self.assertEqual(captured["no_sess_status"], 401)
            self.assertEqual(captured["sess_status"], 200)
            self.assertEqual(captured["inf_ctrl_status"], 403)
            self.assertEqual(captured["bad_host_status"], 403)

    def test_unsupported_non_loopback_bind_host_reports_actionable_recovery(self) -> None:
        with tempfile.TemporaryDirectory(prefix="maya-r2-badhost-") as td:
            root = Path(td)
            repo = root / "repo"
            repo.mkdir()
            paths = maya_paths.resolve_paths(data_dir=root / "v2-data")
            q4 = _write_gguf(root / "w" / "Qwen4.gguf", {"general.architecture": "qwen4moe"})
            (repo / "maya-qwen4moe.json").write_text(
                json.dumps({"exe": "build/maya-qwen4moe", "host": "192.0.2.55", "port": 18088, "args": ["--model", str(q4)]}),
                encoding="utf-8",
            )
            warns: List[str] = []
            with (
                mock.patch.object(launch, "verify_active_installation", return_value=None),
                mock.patch.object(cli, "find_maya_core_binary", return_value=None),
            ):
                rc = legacy_upgrade.run_maya_py_handoff(
                    ["--yes"],
                    repo_root=repo,
                    paths=paths,
                    block=False,
                    say_fn=lambda _m: None,
                    warn_fn=warns.append,
                )
            self.assertEqual(rc, 1)
            joined = " ".join(warns).lower()
            self.assertIn("192.0.2.55", joined)
            self.assertIn("maya serve --host 192.0.2.55", joined)
            self.assertNotIn("bootstrap failed", joined)
            self.assertNotIn("installation failed", joined)

    def test_real_startup_exceptions_caught_after_cleanup_in_launch_and_handoff(self) -> None:
        for exc_cls, exc_msg in (
            (serve.EngineStartupError, "timed out after 60.0s waiting for READY"),
            (RuntimeError, "Maya HTTP controller failed /health readiness"),
            (TimeoutError, "engine handshake timed out"),
            (OSError, "exec format error"),
        ):
            with self.subTest(exc=exc_cls.__name__):
                with tempfile.TemporaryDirectory(prefix="maya-r2-exc-") as td:
                    root = Path(td)
                    repo = root / "repo"
                    repo.mkdir()
                    paths = maya_paths.resolve_paths(data_dir=root / "v2-data")
                    q4 = _write_gguf(root / "w" / "Qwen4.gguf", {"general.architecture": "qwen4moe"})
                    (repo / "maya-qwen4moe.json").write_text(
                        json.dumps({"exe": "build/maya-qwen4moe", "args": ["--model", str(q4)]}),
                        encoding="utf-8",
                    )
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
                    standby_called: List[int] = []
                    warns: List[str] = []

                    def _fake_standby(*args: Any, **kwargs: Any) -> int:
                        standby_called.append(int(kwargs["port"]))
                        return 0

                    with (
                        mock.patch.object(launch, "verify_active_installation", return_value=verified),
                        mock.patch.object(cli, "create_unified_runtime_server", side_effect=exc_cls(exc_msg)),
                        mock.patch.object(legacy_upgrade, "serve_standby_ui_until_stopped", side_effect=_fake_standby),
                    ):
                        rc = legacy_upgrade.run_maya_py_handoff(
                            ["--yes", "--port", "18111"],
                            repo_root=repo,
                            paths=paths,
                            block=False,
                            say_fn=lambda _m: None,
                            warn_fn=warns.append,
                        )
                    self.assertEqual(rc, 0)
                    self.assertEqual(standby_called, [18111])
                    self.assertTrue(any(exc_msg in w for w in warns), warns)
                    # Instance lock must have been cleanly released so another acquire succeeds!
                    lk = launch.InstanceLock(paths)
                    self.assertTrue(lk.acquire())
                    lk.release()

    def test_installed_handoff_passes_allow_empty_start_false_and_config_file(self) -> None:
        with tempfile.TemporaryDirectory(prefix="maya-r2-inst-") as td:
            root = Path(td)
            repo = root / "repo"
            repo.mkdir()
            paths = maya_paths.resolve_paths(data_dir=root / "v2-data")
            q4 = _write_gguf(root / "w" / "Qwen4.gguf", {"general.architecture": "qwen4moe"})
            (repo / "maya-qwen4moe.json").write_text(
                json.dumps({"exe": "build/maya-qwen4moe", "args": ["--model", str(q4)]}),
                encoding="utf-8",
            )
            fake_bin = root / "maya-core"
            fake_bin.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
            verified = launch.VerifiedInstallation(
                version="2.0.0",
                release_dir=root,
                core_binary=fake_bin,
                packs=("cuda",),
                modules=("qwen4moe",),
                active_modules_dir=None,
                release_key="rel-200",
            )
            captured: Dict[str, Any] = {}

            def _capture_launch(**kwargs: Any) -> launch.LaunchOutcome:
                captured.update(kwargs)
                return launch.LaunchOutcome(ok=True, action="launched", host=kwargs["host"], port=kwargs["port"])

            with (
                mock.patch.object(launch, "verify_active_installation", return_value=verified),
                mock.patch.object(launch, "run_launch", side_effect=_capture_launch),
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
            self.assertFalse(captured["allow_empty_start"])
            self.assertEqual(captured["config_file"], "qwen4moe.json")


class TestP11AndR22SelectionReuseAndSameWeightPresets(unittest.TestCase):
    """P1-1 + R2-2: Exact v1 selection, no silent cross-family fallthrough, on-disk reuse validation, and same-weight presets."""

    def test_implicit_newest_retired_or_failed_does_not_fall_through_to_older_supported_family(self) -> None:
        with tempfile.TemporaryDirectory(prefix="maya-r2-sel-") as td:
            root = Path(td)
            repo = root / "repo"
            repo.mkdir()
            paths = maya_paths.resolve_paths(data_dir=root / "v2-data")
            q4 = _write_gguf(root / "w" / "Qwen4.gguf", {"general.architecture": "qwen4moe"})

            old_q4 = repo / "maya-qwen4moe.json"
            old_q4.write_text(
                json.dumps({"exe": "build/maya-qwen4moe", "port": 18081, "api_key": "q4-key", "args": ["--model", str(q4)]}),
                encoding="utf-8",
            )
            os.utime(old_q4, (1700000000, 1700000000))

            # Case A: Newest config is retired MiniMax -> MUST enter standby on MiniMax's port/key, NOT serve Qwen4!
            new_mm3 = repo / "maya-mm3.json"
            new_mm3.write_text(
                json.dumps({"exe": "build/maya-mm3", "port": 18082, "api_key": "mm3-key", "installer": {"family": "minimax"}}),
                encoding="utf-8",
            )
            os.utime(new_mm3, (1700000500, 1700000500))

            standby_calls: List[Dict[str, Any]] = []
            launch_calls: List[Dict[str, Any]] = []

            with (
                mock.patch.object(launch, "verify_active_installation", return_value=None),
                mock.patch.object(cli, "find_maya_core_binary", return_value=None),
                mock.patch.object(launch, "run_launch", side_effect=lambda **kw: launch_calls.append(kw)),
                mock.patch.object(
                    legacy_upgrade,
                    "serve_standby_ui_until_stopped",
                    side_effect=lambda *a, **kw: (standby_calls.append(kw), 0)[1],
                ),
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
            self.assertEqual(launch_calls, [])
            self.assertEqual(len(standby_calls), 1)
            self.assertEqual(standby_calls[0]["port"], 18082)
            self.assertEqual(standby_calls[0]["api_key"], "mm3-key")
            self.assertFalse((paths.config_dir / "selected_model.json").exists())

            # Case B: Newest config is a broken DS4 config (missing weights) -> MUST NOT fall through to Qwen4!
            new_mm3.unlink()
            broken_ds4 = repo / "maya-ds4.json"
            broken_ds4.write_text(
                json.dumps({"exe": "build/maya-ds4", "port": 18083, "api_key": "ds4-key", "args": ["--model", str(root / "missing.gguf")]}),
                encoding="utf-8",
            )
            os.utime(broken_ds4, (1700000900, 1700000900))
            standby_calls.clear()
            paths2 = maya_paths.resolve_paths(data_dir=root / "v2-data-2")

            with (
                mock.patch.object(launch, "verify_active_installation", return_value=None),
                mock.patch.object(cli, "find_maya_core_binary", return_value=None),
                mock.patch.object(launch, "run_launch", side_effect=lambda **kw: launch_calls.append(kw)),
                mock.patch.object(
                    legacy_upgrade,
                    "serve_standby_ui_until_stopped",
                    side_effect=lambda *a, **kw: (standby_calls.append(kw), 0)[1],
                ),
            ):
                rc2 = legacy_upgrade.run_maya_py_handoff(
                    ["--yes"],
                    repo_root=repo,
                    paths=paths2,
                    block=False,
                    say_fn=lambda _m: None,
                    warn_fn=lambda _m: None,
                )
            self.assertEqual(rc2, 0)
            self.assertEqual(launch_calls, [])
            self.assertEqual(len(standby_calls), 1)
            self.assertEqual(standby_calls[0]["port"], 18083)
            self.assertEqual(standby_calls[0]["api_key"], "ds4-key")

    def test_backend_filter_selects_matching_config_and_verifies_selected_model_json(self) -> None:
        with tempfile.TemporaryDirectory(prefix="maya-r2-befilt-") as td:
            root = Path(td)
            repo = root / "repo"
            repo.mkdir()
            paths = maya_paths.resolve_paths(data_dir=root / "v2-data")
            q4 = _write_gguf(root / "w" / "Qwen4.gguf", {"general.architecture": "qwen4moe"})
            nc = _write_gguf(root / "w" / "NemoChonk.gguf", {"general.architecture": "nemochonk"})

            hip_cfg = repo / "maya-nemochonk.json"
            hip_cfg.write_text(
                json.dumps({"exe": "build/maya-nemochonk", "backend": "hip", "port": 18085, "args": ["--model", str(nc)]}),
                encoding="utf-8",
            )
            os.utime(hip_cfg, (1700000100, 1700000100))

            cuda_cfg = repo / "maya-qwen4moe.json"
            cuda_cfg.write_text(
                json.dumps({"exe": "build/maya-qwen4moe", "backend": "cuda", "port": 18084, "args": ["--model", str(q4)]}),
                encoding="utf-8",
            )
            os.utime(cuda_cfg, (1700000500, 1700000500))

            picked = legacy_upgrade.resolve_active_legacy_config(repo, backend="hip")
            self.assertEqual(picked, hip_cfg)

            captured: Dict[str, Any] = {}
            with (
                mock.patch.object(launch, "verify_active_installation", return_value=None),
                mock.patch.object(cli, "find_maya_core_binary", return_value=None),
                mock.patch.object(
                    launch,
                    "run_launch",
                    side_effect=lambda **kw: (captured.update(kw), launch.LaunchOutcome(ok=True, action="launched", host=kw["host"], port=kw["port"]))[1],
                ),
            ):
                rc = legacy_upgrade.run_maya_py_handoff(
                    ["--yes", "--backend", "hip"],
                    repo_root=repo,
                    paths=paths,
                    block=False,
                    say_fn=lambda _m: None,
                    warn_fn=lambda _m: None,
                )
            self.assertEqual(rc, 0)
            self.assertEqual(captured["port"], 18085)
            self.assertEqual(captured["config_file"], "nemochonk.json")
            sel = json.loads((paths.config_dir / "selected_model.json").read_text(encoding="utf-8"))
            self.assertEqual(sel["model_id"], "nemochonk")
            self.assertEqual(sel["config_file"], "nemochonk.json")

    def test_reused_config_validated_on_disk_and_advertises_actual_companions(self) -> None:
        with tempfile.TemporaryDirectory(prefix="maya-r2-reuse-") as td:
            root = Path(td)
            repo = root / "repo"
            repo.mkdir()
            paths = maya_paths.resolve_paths(data_dir=root / "v2-data")
            q4 = _write_gguf(root / "w" / "Qwen4.gguf", {"general.architecture": "qwen4moe"})
            q4_mtp = _write_gguf(root / "w" / "Qwen4-mtp.gguf", {"general.architecture": "qwen4moe"})
            q4_ple = _write_gguf(root / "w" / "Qwen4-ple.gguf", {"general.architecture": "qwen4moe"})
            cfg_p = repo / "maya-qwen4moe.json"
            cfg_p.write_text(
                json.dumps({
                    "exe": "build/maya-qwen4moe",
                    "args": ["--model", str(q4), "--mtp", str(q4_mtp), "--ple", str(q4_ple)],
                }),
                encoding="utf-8",
            )

            r1 = legacy_upgrade.import_legacy_repo(repo, paths, active_config=cfg_p)
            self.assertEqual(len(r1.linked_models), 1)
            self.assertIn("mtp", r1.linked_models[0]["companions"])
            self.assertIn("ple", r1.linked_models[0]["companions"])

            # User edits reused on-disk config to remove mtp -> reimport must advertise ONLY actual on-disk companions!
            managed_p = paths.managed_configs_dir / "qwen4moe.json"
            doc = json.loads(managed_p.read_text(encoding="utf-8"))
            doc["settings"].pop("mtp", None)
            doc.pop("mtp_path", None)
            managed_p.write_text(json.dumps(doc, indent=2), encoding="utf-8")

            r2 = legacy_upgrade.import_legacy_repo(repo, paths, active_config=cfg_p)
            self.assertEqual(len(r2.linked_models), 1)
            self.assertNotIn("mtp", r2.linked_models[0]["companions"])
            self.assertIn("ple", r2.linked_models[0]["companions"])

            # Break reused on-disk config with conflicting dual external drafters -> assembly validation MUST reject it!
            doc["settings"]["dspark"] = str(q4_mtp)
            doc["settings"]["dfly2"] = str(q4_ple)
            managed_p.write_text(json.dumps(doc, indent=2), encoding="utf-8")

            r3 = legacy_upgrade.import_legacy_repo(repo, paths, active_config=cfg_p)
            self.assertEqual(r3.linked_models, [])
            self.assertTrue(r3.active_config_failed)
            self.assertEqual(r3.missing_weight_warnings[0]["sub_reason"], "drafter_conflict")

    def test_r22_same_weight_presets_reuse_deterministically_without_suffix_multiplication(self) -> None:
        with tempfile.TemporaryDirectory(prefix="maya-r2-presets-") as td:
            root = Path(td)
            repo = root / "repo"
            repo.mkdir()
            paths = maya_paths.resolve_paths(data_dir=root / "v2-data")
            shared_q4 = _write_gguf(root / "w" / "Qwen4-35B-A3B.gguf", {"general.architecture": "qwen4moe"})

            preset_fast = repo / "maya-qwen4-fast.json"
            preset_long = repo / "maya-qwen4-long.json"
            preset_fast.write_text(
                json.dumps({"exe": "build/maya-qwen4moe", "args": ["--model", str(shared_q4), "--max-context", "4096"]}),
                encoding="utf-8",
            )
            preset_long.write_text(
                json.dumps({"exe": "build/maya-qwen4moe", "args": ["--model", str(shared_q4), "--max-context", "32768"]}),
                encoding="utf-8",
            )
            os.utime(preset_fast, (1700000200, 1700000200))
            os.utime(preset_long, (1700000100, 1700000100))

            r1 = legacy_upgrade.import_legacy_repo(repo, paths, active_config=preset_fast)
            self.assertEqual(len(r1.linked_models), 2)
            map1 = {m["config_file"]: m["managed_config"] for m in r1.linked_models}
            self.assertEqual(len(list(paths.managed_configs_dir.glob("*.json"))), 2)

            # Edit user settings in BOTH managed configs.
            for cfg_name, custom_ctx in ((map1["maya-qwen4-fast.json"], 6144), (map1["maya-qwen4-long.json"], 65536)):
                mp = paths.managed_configs_dir / cfg_name
                d = json.loads(mp.read_text(encoding="utf-8"))
                d["settings"]["ctx_max"] = custom_ctx
                mp.write_text(json.dumps(d, indent=2), encoding="utf-8")

            # Re-import 3 times with reversed mtime order and alternating active_config!
            os.utime(preset_long, (1700000900, 1700000900))
            for act in (preset_long, preset_fast, None):
                r_next = legacy_upgrade.import_legacy_repo(repo, paths, active_config=act)
                map_next = {m["config_file"]: m["managed_config"] for m in r_next.linked_models}
                self.assertEqual(map_next, map1)
                self.assertEqual(r_next.imported_count, 0)
                self.assertEqual(len(list(paths.managed_configs_dir.glob("*.json"))), 2)

            # Both user edits preserved intact!
            self.assertEqual(
                json.loads((paths.managed_configs_dir / map1["maya-qwen4-fast.json"]).read_text(encoding="utf-8"))["settings"]["ctx_max"],
                6144,
            )
            self.assertEqual(
                json.loads((paths.managed_configs_dir / map1["maya-qwen4-long.json"]).read_text(encoding="utf-8"))["settings"]["ctx_max"],
                65536,
            )


class TestP12DurableMigrationPlanReplay(unittest.TestCase):
    """P1-2: Durable plan replay after real mid-migration interruption + packaged recovery docs."""

    def test_interrupt_between_config_write_and_library_replace_preserves_exact_ids_on_reversed_resume(self) -> None:
        with tempfile.TemporaryDirectory(prefix="maya-r2-p12-") as td:
            root = Path(td)
            repo = root / "repo"
            shared_dir = root / "models" / "Qwen4"
            repo.mkdir()
            paths = maya_paths.resolve_paths(data_dir=root / "v2-data")

            q4_small = _write_gguf(shared_dir / "Qwen4-Q4_K_M.gguf", {"general.architecture": "qwen4moe"}, pad_bytes=16)
            q4_large = _write_gguf(shared_dir / "Qwen4-Q8_0.gguf", {"general.architecture": "qwen4moe"}, pad_bytes=64)

            cfg_old = repo / "maya-qwen4-q4.json"
            cfg_new = repo / "maya-qwen4-q8.json"
            cfg_old.write_text(json.dumps({"exe": "build/maya-qwen4moe", "args": ["--model", str(q4_small)]}), encoding="utf-8")
            cfg_new.write_text(json.dumps({"exe": "build/maya-qwen4moe", "args": ["--model", str(q4_large)]}), encoding="utf-8")
            # Make cfg_new newer than cfg_old!
            os.utime(cfg_old, (1700000100, 1700000100))
            os.utime(cfg_new, (1700000500, 1700000500))

            # Simulate real crash AFTER managed configs are written and RIGHT BEFORE library.json replacement!
            orig_write = legacy_upgrade._write_private_json

            def _crash_on_library(path: Path, payload: Mapping[str, Any]) -> None:
                if Path(path).resolve() == paths.library_file.resolve():
                    raise OSError("simulated power loss before library replacement")
                orig_write(path, payload)

            with mock.patch.object(legacy_upgrade, "_write_private_json", side_effect=_crash_on_library):
                with self.assertRaises(OSError):
                    legacy_upgrade.import_legacy_repo(repo, paths, active_config=cfg_old, post_update=True)

            # Verify interrupted state: configs written, library.json absent, marker in_progress with full durable plan!
            self.assertFalse(paths.library_file.exists())
            self.assertFalse(legacy_upgrade.has_prior_v2_state(paths))
            plan_doc = legacy_upgrade.read_in_progress_migration_plan(paths)
            self.assertIsNotNone(plan_doc)
            self.assertEqual(plan_doc["status"], "in_progress")
            self.assertEqual(len(plan_doc["plan"]), 2)
            doc_primary_before = json.loads((paths.managed_configs_dir / "qwen4moe.json").read_text(encoding="utf-8"))
            self.assertEqual(doc_primary_before["library_id"], "qwen4moe")
            self.assertEqual(Path(doc_primary_before["model_path"]).resolve(), q4_small.resolve())

            # Resume with NO explicit active_config (recency scan puts cfg_new FIRST - reversed order!)
            r_resume = legacy_upgrade.import_legacy_repo(repo, paths)
            self.assertEqual(len(r_resume.linked_models), 2)
            self.assertTrue(legacy_upgrade.has_prior_v2_state(paths))

            # Verify EVERY config ID and library.json entry matches with ZERO reversal!
            lib_doc = json.loads(paths.library_file.read_text(encoding="utf-8"))
            self.assertEqual(Path(lib_doc["models"]["qwen4moe"]["primary_model_path"]).resolve(), q4_small.resolve())
            self.assertEqual(Path(lib_doc["models"]["qwen4moe-2"]["primary_model_path"]).resolve(), q4_large.resolve())
            for info in r_resume.linked_models:
                c_doc = config_store.read_config(paths.managed_configs_dir / info["managed_config"], strict_scope=True).config
                self.assertTrue(launch._reverify_model_shards_on_reuse(c_doc, paths), info)
            marker_done = json.loads(legacy_upgrade.upgrade_import_marker_path(paths).read_text(encoding="utf-8"))
            self.assertEqual(marker_done["status"], "complete")

    def test_packaged_recovery_documented_in_legacy_models_md(self) -> None:
        txt = (REPO_ROOT / "docs" / "LEGACY_MODELS.md").read_text(encoding="utf-8")
        self.assertIn("Packaged-Install Recovery", txt)
        self.assertIn("maya update --rollback", txt)
        self.assertIn("v2_upgrade_import.json", txt)
        self.assertNotIn("\u2013", txt)
        self.assertNotIn("\u2014", txt)


class TestP03R21P112RealProducerFormatsGpuMtpPle(unittest.TestCase):
    """P0-3 + R2-1 + P1-12: Real producer formats, GPU precedence, Qwen4 --mtp, and Engram/PLE rules."""

    def test_ds4_dspark_none_and_dspark_on_with_and_without_pack_asset(self) -> None:
        with tempfile.TemporaryDirectory(prefix="maya-r2-ds4-") as td:
            root = Path(td)
            repo = root / "repo"
            repo.mkdir()
            paths = maya_paths.resolve_paths(data_dir=root / "v2-data")

            ds4_dir = root / "models" / "ds4-quant"
            _write_gguf(ds4_dir / "DeepSeek-V4.1-Flash.gguf", {"general.architecture": "deepseek4"})
            ds4_pack = ds4_dir / "maya-ds4"
            ds4_pack.mkdir(parents=True)
            (ds4_pack / "ds4.txt").write_text(f"model_dir {ds4_dir}\n", encoding="utf-8")

            # 1) Real v1 --dspark none -> settings.drafting == "off", no --dspark emitted!
            cfg_none = repo / "maya-ds4-none.json"
            cfg_none.write_text(
                json.dumps({
                    "exe": "build/maya-ds4",
                    "backend": "cuda",
                    "gpu": [0],
                    "args": ["--pack", str(ds4_pack), "--max-context", "32768", "--tp", "1", "--threads", "on", "--dspark", "none"],
                    "installer": {"family": "deepseek"},
                }),
                encoding="utf-8",
            )
            r_none = legacy_upgrade.import_legacy_repo(repo, paths, active_config=cfg_none)
            self.assertEqual(r_none.skipped_configs, [])
            doc_none = config_store.read_config(paths.managed_configs_dir / r_none.active_config_file, strict_scope=True).config
            self.assertEqual(doc_none["settings"].get("drafting"), "off")
            self.assertNotIn("dspark", doc_none["settings"])
            opts_none: Dict[str, Any] = {}
            ex_none = cli._merge_saved_config_into_opts(opts_none, doc_none)
            cmd_none = cli.build_engine_command(Path("maya-core"), opts_none, extra_engine_args=ex_none)
            self.assertIn("--drafting", cmd_none)
            self.assertEqual(cmd_none[cmd_none.index("--drafting") + 1], "off")
            self.assertNotIn("--dspark", cmd_none)

            # 2) Real v1 --dspark on with NO external drafter asset on disk -> omits bare --dspark + records note!
            cfg_on_empty = repo / "maya-ds4-on-noasset.json"
            cfg_on_empty.write_text(
                json.dumps({
                    "exe": "build/maya-ds4",
                    "backend": "cuda",
                    "gpu": [0],
                    "args": ["--pack", str(ds4_pack), "--max-context", "32768", "--dspark", "on"],
                    "installer": {"family": "deepseek"},
                }),
                encoding="utf-8",
            )
            r_on_empty = legacy_upgrade.import_legacy_repo(repo, paths, active_config=cfg_on_empty)
            self.assertEqual(r_on_empty.skipped_configs, [])
            self.assertTrue(
                any("omitted bare --dspark" in n["note"] for n in r_on_empty.migration_notes),
                r_on_empty.migration_notes,
            )
            doc_on_empty = config_store.read_config(paths.managed_configs_dir / r_on_empty.active_config_file, strict_scope=True).config
            opts_oe: Dict[str, Any] = {}
            ex_oe = cli._merge_saved_config_into_opts(opts_oe, doc_on_empty)
            cmd_oe = cli.build_engine_command(Path("maya-core"), opts_oe, extra_engine_args=ex_oe)
            self.assertNotIn("--dspark", cmd_oe)

            # 3) Real v1 --dspark on WITH ../dspark/dspark.json + dspark.bin -> resolves valid XS2 pair!
            dspark_dir = ds4_dir.parent / "dspark"
            dspark_dir.mkdir(parents=True)
            ds_json = dspark_dir / "dspark.json"
            ds_bin = dspark_dir / "dspark.bin"
            ds_json.write_text('{"tensors": []}', encoding="utf-8")
            ds_bin.write_bytes(b"\x01\x02\x03\x04")
            (ds4_pack / "tensors.txt").write_text("file 0 DeepSeek-V4.1-Flash.gguf\nfile 1 ../dspark/dspark.bin\n", encoding="utf-8")

            paths_xs2 = maya_paths.resolve_paths(data_dir=root / "v2-data-xs2")
            cfg_on_asset = repo / "maya-ds4-on-asset.json"
            cfg_on_asset.write_text(
                json.dumps({
                    "exe": "build/maya-ds4",
                    "backend": "cuda",
                    "gpu": [0],
                    "args": ["--pack", str(ds4_pack), "--max-context", "32768", "--dspark", "on"],
                    "installer": {"family": "deepseek"},
                }),
                encoding="utf-8",
            )
            r_xs2 = legacy_upgrade.import_legacy_repo(repo, paths_xs2, active_config=cfg_on_asset)
            doc_xs2 = config_store.read_config(paths_xs2.managed_configs_dir / r_xs2.active_config_file, strict_scope=True).config
            opts_xs2: Dict[str, Any] = {}
            ex_xs2 = cli._merge_saved_config_into_opts(opts_xs2, doc_xs2)
            cmd_xs2 = cli.build_engine_command(Path("maya-core"), opts_xs2, extra_engine_args=ex_xs2)
            self.assertIn("--dspark", cmd_xs2)
            self.assertEqual(Path(cmd_xs2[cmd_xs2.index("--dspark") + 1]).resolve(), ds_json.resolve())

    def test_ik2_legacy_mtp_safetensors_rejected_before_linking_while_gguf_accepted(self) -> None:
        with tempfile.TemporaryDirectory(prefix="maya-r2-ik2-") as td:
            root = Path(td)
            repo = root / "repo"
            repo.mkdir()
            ik2_dir = root / "models" / "ik2"
            ik2_gguf = _write_gguf(
                ik2_dir / "Inkling-2-Mini.gguf",
                {
                    "general.architecture": "inkling2",
                    "general.name": "Inkling-2-Mini",
                    "inkling2.block_count": 24,
                    "inkling2.embedding_length": 2304,
                    "inkling2.loop_count": 3,
                },
            )
            mtp_st = ik2_dir / "mtp.safetensors"
            mtp_st.write_bytes(b"\x08\x00\x00\x00\x00\x00\x00\x00{}")
            dspark_gguf = _write_gguf(ik2_dir / "dspark-Inkling-2-Mini-Q8_0.gguf", {"general.architecture": "inkling2"})

            cfg_bad = repo / "maya-ik2-st.json"
            cfg_bad.write_text(
                json.dumps({
                    "exe": "build/maya-ik2",
                    "backend": "cuda",
                    "gpu": [0],
                    "args": ["--model", str(ik2_gguf), "--draft", str(mtp_st), "--drafting", "auto"],
                    "installer": {"family": "ik2"},
                }),
                encoding="utf-8",
            )
            paths = maya_paths.resolve_paths(data_dir=root / "v2-data")
            r_bad = legacy_upgrade.import_legacy_repo(repo, paths, active_config=cfg_bad)
            self.assertEqual(r_bad.linked_models, [])
            self.assertTrue(r_bad.active_config_failed)
            self.assertEqual(r_bad.missing_weight_warnings[0]["reason_code"], "unsupported_config")
            self.assertEqual(r_bad.missing_weight_warnings[0]["sub_reason"], "ik2_mtp_safetensors")

            # Direct CLI validation ALSO rejects .safetensors for --dspark!
            with self.assertRaises(ValueError):
                cli.build_engine_command(
                    Path("maya-core"),
                    {"model": "ik2", "model_path": str(ik2_gguf), "dspark": str(mtp_st)},
                )

            # Ordinary GGUF drafter still links cleanly!
            cfg_bad.unlink()
            cfg_ok = repo / "maya-ik2-gguf.json"
            cfg_ok.write_text(
                json.dumps({
                    "exe": "build/maya-ik2",
                    "backend": "cuda",
                    "gpu": [0],
                    "args": ["--model", str(ik2_gguf), "--draft", str(dspark_gguf), "--drafting", "auto"],
                    "installer": {"family": "ik2"},
                }),
                encoding="utf-8",
            )
            paths_ok = maya_paths.resolve_paths(data_dir=root / "v2-data-ok")
            r_ok = legacy_upgrade.import_legacy_repo(repo, paths_ok, active_config=cfg_ok)
            self.assertEqual(len(r_ok.linked_models), 1)
            doc_ok = config_store.read_config(paths_ok.managed_configs_dir / r_ok.active_config_file, strict_scope=True).config
            self.assertEqual(Path(doc_ok["settings"]["dspark"]).resolve(), dspark_gguf.resolve())

    def test_hy4_prefers_pack_metadata_and_drafter_subdir_plus_vision_off_and_engram_rejection(self) -> None:
        with tempfile.TemporaryDirectory(prefix="maya-r2-hy4-") as td:
            root = Path(td)
            repo = root / "repo"
            repo.mkdir()

            # 1) Pack metadata beats alphabetically earlier decoy sibling AND --vision off is preserved!
            hy4_dir = root / "models" / "hy4-pack-case"
            hy4_gguf = _write_gguf(hy4_dir / "Hy4.1-Flash.gguf", {"general.architecture": "hy4"})
            _write_gguf(hy4_dir / "aaa-decoy.dfly2", {"general.architecture": "hy_v4_flash_dfly"})
            real_dfly2 = _write_gguf(
                hy4_dir / "zzz-real-pack.dfly2",
                {"general.architecture": "hy_v4_flash_dfly", "general.type": "drafter"},
            )
            hy4_mmproj = _write_gguf(hy4_dir / "mmproj-hy4.gguf", {"general.architecture": "clip"})
            pack_dir = hy4_dir / "maya-hy4"
            pack_dir.mkdir(parents=True)
            (pack_dir / "hy4.txt").write_text(f"model_dir {hy4_dir}\ndfly_layers 3\n", encoding="utf-8")
            (pack_dir / "tensors.txt").write_text(f"file 0 Hy4.1-Flash.gguf\nfile 1 {real_dfly2.name}\n", encoding="utf-8")

            cfg_pack = repo / "maya-hy4-pack.json"
            cfg_pack.write_text(
                json.dumps({
                    "exe": "build/maya-hy4",
                    "backend": "cuda",
                    "gpu": [0],
                    "vision": {"mmproj": str(hy4_mmproj)},
                    "args": ["--pack", str(pack_dir), "--max-context", "32768", "--dfly2", "--vision", "off"],
                    "installer": {"family": "hy4"},
                }),
                encoding="utf-8",
            )
            paths1 = maya_paths.resolve_paths(data_dir=root / "v2-1")
            r1 = legacy_upgrade.import_legacy_repo(repo, paths1, active_config=cfg_pack)
            self.assertEqual(r1.skipped_configs, [])
            doc1 = config_store.read_config(paths1.managed_configs_dir / r1.active_config_file, strict_scope=True).config
            self.assertEqual(Path(doc1["settings"]["dfly2"]).resolve(), real_dfly2.resolve())
            self.assertEqual(doc1["settings"].get("vision"), "off")
            self.assertNotIn("mmproj", doc1["settings"])

            # 2) drafter/*.dfly2 beats arbitrary direct sibling when no pack metadata exists!
            hy4_dir2 = root / "models" / "hy4-sub-case"
            hy4_gguf2 = _write_gguf(hy4_dir2 / "Hy4.1-Flash.gguf", {"general.architecture": "hy4"})
            _write_gguf(hy4_dir2 / "aaa-sibling.dfly2", {"general.architecture": "hy_v4_flash_dfly"})
            sub_dfly2 = _write_gguf(
                hy4_dir2 / "drafter" / "official.dfly2",
                {"general.architecture": "hy_v4_flash_dfly", "general.type": "drafter"},
            )
            cfg_sub = repo / "maya-hy4-sub.json"
            cfg_sub.write_text(
                json.dumps({"exe": "build/maya-hy4", "args": ["--model", str(hy4_gguf2), "--dfly2"], "installer": {"family": "hy4"}}),
                encoding="utf-8",
            )
            paths2 = maya_paths.resolve_paths(data_dir=root / "v2-2")
            r2 = legacy_upgrade.import_legacy_repo(repo, paths2, active_config=cfg_sub)
            doc2 = config_store.read_config(paths2.managed_configs_dir / r2.active_config_file, strict_scope=True).config
            self.assertEqual(Path(doc2["settings"]["dfly2"]).resolve(), sub_dfly2.resolve())

            # 3) Explicit external --engram on Hy4 MUST NOT emit Qwen4-only --ple; rejected before linking!
            hy4_engram = hy4_dir2 / "hy4-engram.gguf"
            hy4_engram.write_bytes(b"ENGRAM")
            cfg_eng = repo / "maya-hy4-engram.json"
            cfg_eng.write_text(
                json.dumps({
                    "exe": "build/maya-hy4",
                    "args": ["--model", str(hy4_gguf2), "--engram", str(hy4_engram)],
                    "installer": {"family": "hy4"},
                }),
                encoding="utf-8",
            )
            paths3 = maya_paths.resolve_paths(data_dir=root / "v2-3")
            r3 = legacy_upgrade.import_legacy_repo(repo, paths3, active_config=cfg_eng)
            self.assertTrue(r3.active_config_failed)
            eng_warns = [w for w in r3.missing_weight_warnings if w.get("config_file") == cfg_eng.name]
            self.assertEqual(len(eng_warns), 1)
            self.assertEqual(eng_warns[0]["reason_code"], "unsupported_config")
            self.assertEqual(eng_warns[0]["sub_reason"], "engram_override")

    def test_qwen4_valued_mtp_preserved_plus_ple_conflict_and_gpu_precedence(self) -> None:
        with tempfile.TemporaryDirectory(prefix="maya-r2-q4-") as td:
            root = Path(td)
            repo = root / "repo"
            repo.mkdir()
            q4_dir = root / "models" / "q4"
            q4_gguf = _write_gguf(q4_dir / "Qwen4-35B-A3B.gguf", {"general.architecture": "qwen4moe"})
            q4_ple = _write_gguf(q4_dir / "Qwen4-engram-Q8_0.gguf", {"general.architecture": "qwen4moe"})
            q4_mtp = _write_gguf(q4_dir / "Qwen4-mtp-Q8_0.gguf", {"general.architecture": "qwen4moe"})
            q4_mm = _write_gguf(q4_dir / "mmproj-qwen4.gguf", {"general.architecture": "clip"})

            # Exact v1:tools/qwen4moe_setup.py producer layout: physical gpu=[2,3], cmdline local ordinals --gpus 0,1,
            # valued --mtp <FILE>, --ple <FILE>, --mmproj <FILE>!
            cfg_q4 = repo / "maya-qwen4moe.json"
            cfg_q4.write_text(
                json.dumps({
                    "exe": "build/maya-qwen4moe",
                    "backend": "cuda",
                    "gpu": [2, 3],
                    "args": [
                        "--serve",
                        "--model", str(q4_gguf),
                        "--max-context", "65536",
                        "--kv", "q8",
                        "--backend", "cuda",
                        "--gpus", "0,1",
                        "--drafting", "auto",
                        "--ple", str(q4_ple),
                        "--mtp", str(q4_mtp),
                        "--mmproj", str(q4_mm),
                    ],
                    "installer": {"family": "qwen4moe"},
                }),
                encoding="utf-8",
            )
            paths = maya_paths.resolve_paths(data_dir=root / "v2-data")
            res = legacy_upgrade.import_legacy_repo(repo, paths, active_config=cfg_q4)
            self.assertEqual(res.skipped_configs, [])
            self.assertEqual(Path(res.linked_models[0]["companions"]["mtp"]).resolve(), q4_mtp.resolve())
            self.assertEqual(Path(res.linked_models[0]["companions"]["ple"]).resolve(), q4_ple.resolve())

            doc = config_store.read_config(paths.managed_configs_dir / "qwen4moe.json", strict_scope=True).config
            self.assertEqual(doc["gpus"], [2, 3])
            self.assertNotIn("--gpus", doc["args"])
            self.assertEqual(Path(doc["settings"]["mtp"]).resolve(), q4_mtp.resolve())
            self.assertEqual(Path(doc["settings"]["ple"]).resolve(), q4_ple.resolve())

            opts: Dict[str, Any] = {}
            extra = cli._merge_saved_config_into_opts(opts, doc)
            cmd = cli.build_engine_command(Path("maya-core"), opts, extra_engine_args=extra)
            self.assertEqual(cmd.count("--gpus"), 1)
            self.assertEqual(cmd[cmd.index("--gpus") + 1], "2,3")
            self.assertIn("--mtp", cmd)
            self.assertEqual(Path(cmd[cmd.index("--mtp") + 1]).resolve(), q4_mtp.resolve())
            self.assertIn("--ple", cmd)
            self.assertEqual(Path(cmd[cmd.index("--ple") + 1]).resolve(), q4_ple.resolve())

            # Library companion inventory includes mtp!
            lib_doc = json.loads(paths.library_file.read_text(encoding="utf-8"))
            comp_kinds = {c["kind"] for c in lib_doc["models"]["qwen4moe"]["companion_files"]}
            self.assertIn("mtp", comp_kinds)

            # Missing explicit Qwen4 --mtp file fails pre-link check cleanly!
            cfg_miss = repo / "maya-qwen4-miss-mtp.json"
            cfg_miss.write_text(
                json.dumps({
                    "exe": "build/maya-qwen4moe",
                    "args": ["--model", str(q4_gguf), "--mtp", str(q4_dir / "missing-mtp.gguf")],
                    "installer": {"family": "qwen4moe"},
                }),
                encoding="utf-8",
            )
            r_miss = legacy_upgrade.import_legacy_repo(repo, maya_paths.resolve_paths(data_dir=root / "v2-miss"), active_config=cfg_miss)
            self.assertTrue(r_miss.active_config_failed)
            miss_w = [w for w in r_miss.missing_weight_warnings if w["config_file"] == cfg_miss.name]
            self.assertEqual(miss_w[0]["sub_reason"], "missing_companion")

            # Both --ple and --engram with different files on Qwen4 MUST NOT silently discard one!
            q4_eng2 = _write_gguf(q4_dir / "Qwen4-engram-other.gguf", {"general.architecture": "qwen4moe"})
            cfg_both = repo / "maya-qwen4-both.json"
            cfg_both.write_text(
                json.dumps({
                    "exe": "build/maya-qwen4moe",
                    "args": ["--model", str(q4_gguf), "--ple", str(q4_ple), "--engram", str(q4_eng2)],
                    "installer": {"family": "qwen4moe"},
                }),
                encoding="utf-8",
            )
            r_both = legacy_upgrade.import_legacy_repo(repo, maya_paths.resolve_paths(data_dir=root / "v2-both"), active_config=cfg_both)
            self.assertTrue(r_both.active_config_failed)
            both_w = [w for w in r_both.missing_weight_warnings if w["config_file"] == cfg_both.name]
            self.assertEqual(both_w[0]["sub_reason"], "ple_engram_conflict")

    def test_nemochonk_cuda_vs_sycl_gpu_precedence_extra_args_strip_and_single_drafter_exclusivity(self) -> None:
        with tempfile.TemporaryDirectory(prefix="maya-r2-nc-") as td:
            root = Path(td)
            repo = root / "repo"
            repo.mkdir()
            nc_gguf = _write_gguf(root / "w" / "NemoChonk.gguf", {"general.architecture": "nemochonk"})

            # 1) NemoChonk CUDA: physical gpu=[2,3], cmdline local ordinals --gpus 0,1 -> single --gpus 2,3!
            cfg_cuda = repo / "maya-nc-cuda.json"
            cfg_cuda.write_text(
                json.dumps({
                    "exe": "build/maya-nemochonk",
                    "backend": "cuda",
                    "gpu": [2, 3],
                    "args": ["--serve", "--model", str(nc_gguf), "--backend", "cuda", "--max-context", "32768", "--kv", "auto", "--gpus", "0,1", "--drafting", "auto"],
                    "installer": {"family": "nemochonk", "mtp": "builtin"},
                }),
                encoding="utf-8",
            )
            paths_c = maya_paths.resolve_paths(data_dir=root / "v2-c")
            rc = legacy_upgrade.import_legacy_repo(repo, paths_c, active_config=cfg_cuda)
            doc_c = config_store.read_config(paths_c.managed_configs_dir / rc.active_config_file, strict_scope=True).config
            self.assertEqual(doc_c["gpus"], [2, 3])
            self.assertNotIn("--gpus", doc_c["args"])
            opts_c: Dict[str, Any] = {}
            ex_c = cli._merge_saved_config_into_opts(opts_c, doc_c)
            cmd_c = cli.build_engine_command(Path("maya-core"), opts_c, extra_engine_args=ex_c)
            self.assertEqual(cmd_c.count("--gpus"), 1)
            self.assertEqual(cmd_c[cmd_c.index("--gpus") + 1], "2,3")

            # 2) NemoChonk SYCL: raw device IDs --gpus 1,2 preserved cleanly with single emission!
            cfg_sycl = repo / "maya-nc-sycl.json"
            cfg_sycl.write_text(
                json.dumps({
                    "exe": "build/maya-nemochonk",
                    "backend": "intel",
                    "gpu": [1, 2],
                    "args": ["--serve", "--model", str(nc_gguf), "--backend", "sycl", "--max-context", "32768", "--gpus", "1,2", "--drafting", "auto"],
                    "installer": {"family": "nemochonk", "mtp": "builtin"},
                }),
                encoding="utf-8",
            )
            paths_s = maya_paths.resolve_paths(data_dir=root / "v2-s")
            rs = legacy_upgrade.import_legacy_repo(repo, paths_s, active_config=cfg_sycl)
            doc_s = config_store.read_config(paths_s.managed_configs_dir / rs.active_config_file, strict_scope=True).config
            self.assertEqual(doc_s["gpus"], [1, 2])
            self.assertNotIn("--gpus", doc_s["args"])

            # 3) Direct build_engine_command strips conflicting --gpus from extra_engine_args!
            cmd_ov = cli.build_engine_command(
                Path("maya-core"),
                {"model": "nemochonk", "model_path": str(nc_gguf), "gpus": [3]},
                extra_engine_args=["--gpus", "0,1", "--profile", "/tmp/p.bin"],
            )
            self.assertEqual(cmd_ov.count("--gpus"), 1)
            self.assertEqual(cmd_ov[cmd_ov.index("--gpus") + 1], "3")

            # 4) Single-external-drafter exclusivity enforced (cannot combine --dspark and --dfly2)!
            d1 = _write_gguf(root / "w" / "d1.gguf", {"general.architecture": "nemochonk"})
            d2 = _write_gguf(root / "w" / "d2.dfly2", {"general.architecture": "hy_v4_flash_dfly"})
            with self.assertRaises(ValueError):
                cli.build_engine_command(
                    Path("maya-core"),
                    {"model": "nemochonk", "model_path": str(nc_gguf), "dspark": str(d1), "dfly2": str(d2)},
                )
            with self.assertRaises(ValueError):
                cli.build_engine_command(
                    Path("maya-core"),
                    {"model": "qwen4moe", "model_path": str(nc_gguf), "mtp": str(d1)},
                    extra_engine_args=["--dspark", str(d2)],
                )


class TestP13R23P22NoticesWebUiAndLocales(unittest.TestCase):
    """P1-3 + R2-3 + P2-2: Evidence gating, separate retry state, version propagation, JS sequencing, and locales."""

    @mock.patch.object(maya_app, "__version__", "2.0.0")
    def test_failure_without_legacy_evidence_never_invents_upgrade_notice_and_dismissed_notice_does_not_hide_retry(self) -> None:
        with tempfile.TemporaryDirectory(prefix="maya-r2-p13-") as td:
            root = Path(td)
            empty_repo = root / "fresh"
            empty_repo.mkdir()
            paths = maya_paths.resolve_paths(data_dir=root / "v2-fresh")

            # Fresh direct handoff with NO legacy evidence + failed bootstrap -> MUST NOT create v2_upgrade_notice.json!
            with (
                mock.patch.object(launch, "verify_active_installation", return_value=None),
                mock.patch.object(cli, "find_maya_core_binary", return_value=None),
                mock.patch.object(
                    launch,
                    "run_launch",
                    return_value=launch.LaunchOutcome(ok=False, action="error", error="offline"),
                ),
                mock.patch.object(legacy_upgrade, "serve_standby_ui_until_stopped", return_value=0),
            ):
                rc = legacy_upgrade.run_maya_py_handoff(
                    ["--yes", "--index", "https://example.invalid/index.json"],
                    repo_root=empty_repo,
                    paths=paths,
                    block=False,
                    say_fn=lambda _m: None,
                    warn_fn=lambda _m: None,
                )
            self.assertEqual(rc, 0)
            self.assertFalse(legacy_upgrade.upgrade_notice_path(paths).exists())
            notice_fresh = legacy_upgrade.load_upgrade_notice(paths)
            self.assertFalse(notice_fresh["exists"])
            self.assertFalse(notice_fresh["show"])
            self.assertTrue(notice_fresh["operational_retry_active"])
            self.assertEqual(notice_fresh["operational_warnings"][0]["reason_code"], "bootstrap_failed")

            # Real legacy upgrade -> dismiss one-off migration notice -> later failure keeps operational_retry_active=True!
            legacy_repo = root / "legacy"
            legacy_repo.mkdir()
            q4 = _write_gguf(root / "w" / "Qwen4.gguf", {"general.architecture": "qwen4moe"})
            (legacy_repo / "maya-qwen4moe.json").write_text(
                json.dumps({"exe": "build/maya-qwen4moe", "args": ["--model", str(q4)]}),
                encoding="utf-8",
            )
            paths2 = maya_paths.resolve_paths(data_dir=root / "v2-legacy")
            legacy_upgrade.import_legacy_repo(legacy_repo, paths2, post_update=True)
            legacy_upgrade.dismiss_upgrade_notice(paths2)
            n_before = legacy_upgrade.load_upgrade_notice(paths2)
            self.assertTrue(n_before["dismissed"])
            self.assertFalse(n_before["show"])
            self.assertFalse(n_before["operational_retry_active"])

            with (
                mock.patch.object(launch, "verify_active_installation", return_value=None),
                mock.patch.object(cli, "find_maya_core_binary", return_value=None),
                mock.patch.object(
                    launch,
                    "run_launch",
                    return_value=launch.LaunchOutcome(ok=False, action="error", error="retry needed"),
                ),
                mock.patch.object(legacy_upgrade, "serve_standby_ui_until_stopped", return_value=0),
            ):
                legacy_upgrade.run_maya_py_handoff(
                    ["--yes"],
                    repo_root=legacy_repo,
                    paths=paths2,
                    block=False,
                    say_fn=lambda _m: None,
                    warn_fn=lambda _m: None,
                )
            n_after = legacy_upgrade.load_upgrade_notice(paths2)
            self.assertTrue(n_after["dismissed"])
            self.assertFalse(n_after["show"])
            self.assertTrue(n_after["operational_retry_active"])
            self.assertEqual(n_after["operational_warnings"][0]["reason_code"], "bootstrap_failed")

            # Dismissing operational retry clears operational_retry_active cleanly.
            legacy_upgrade.dismiss_upgrade_notice(paths2)
            self.assertFalse(legacy_upgrade.load_upgrade_notice(paths2)["operational_retry_active"])

    def test_app_version_bump_propagates_across_cli_and_http_upgrade_notice(self) -> None:
        with tempfile.TemporaryDirectory(prefix="maya-r2-ver-") as td:
            root = Path(td)
            repo = root / "repo"
            repo.mkdir()
            paths = maya_paths.resolve_paths(data_dir=root / "v2-data")
            (repo / "maya-mm3.json").write_text(
                json.dumps({"exe": "build/maya-mm3", "installer": {"family": "minimax"}}),
                encoding="utf-8",
            )
            legacy_upgrade.import_legacy_repo(repo, paths, post_update=True, maya_version="2.0.0")
            self.assertTrue(legacy_upgrade.load_upgrade_notice(paths, maya_version="2.0.0")["show"])

            # App-only version bump (maya_app.__version__ = "2.0.1") suppresses notice even if server runtime is 2.0.0!
            with mock.patch.object(maya_app, "__version__", "2.0.1"):
                srv = serve.create_server(
                    _StubEngine(running=False),
                    host="127.0.0.1",
                    port=0,
                    lazy_load=True,
                    configs_dir=paths.managed_configs_dir,
                    settings_file=paths.settings_file,
                    models_dir=paths.models_dir,
                    library_file=paths.library_file,
                    data_dir=paths.data_dir,
                    maya_version="2.0.0",
                    require_control_session=False,
                    production=False,
                )
                with srv:
                    st, _, raw = _http_req(srv.bound_port, "GET", "/api/upgrade-notice")
                    self.assertEqual(st, 200, raw)
                    doc = json.loads(raw.decode("utf-8"))
                    self.assertFalse(doc["show"])
                    self.assertFalse(doc["version_eligible"])
                    self.assertEqual(doc["to_version"], "2.0.1")

                # Direct create_server() without maya_version inherits maya_app.__version__ ("2.0.1"), not literal "2.0.0"!
                srv_def = serve.create_server(
                    _StubEngine(running=False),
                    host="127.0.0.1",
                    port=0,
                    lazy_load=True,
                    require_control_session=False,
                    production=False,
                )
                self.assertEqual(srv_def.config.maya_version, "2.0.1")
                srv_def.server_close()

    def test_r23_monotonic_sequencing_settled_retries_and_dismissal_protection(self) -> None:
        server_js = (REPO_ROOT / "maya_app" / "web" / "server.js").read_text(encoding="utf-8")
        self.assertIn("_upgradeNoticeSeq", server_js)
        self.assertIn("_cancelPendingUpgradeNoticeRetry", server_js)
        self.assertIn("_hasVisibleUpgradeNotice", server_js)

        node_bin = shutil.which("node")
        if node_bin:
            # Run a real behavioral Node test exercising the exact refreshUpgradeNotice / dismissUpgradeNotice logic!
            harness = r"""
import fs from "node:fs";
import path from "node:path";

const src = fs.readFileSync(path.resolve("maya_app/web/server.js"), "utf8");
const start = src.indexOf("let _upgradeNoticeRetryTimer");
const end = src.indexOf("export async function refreshSavings");
if (start < 0 || end < 0) throw new Error("failed to slice server.js upgrade notice helpers");
const snippet = src.slice(start, end).replace(/export async function /g, "async function ");

let store = { upgradeNotice: null };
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

const pending = [];
let nextBehavior = null;
function requestJson(url, opts) {
  if (typeof nextBehavior === "function") return nextBehavior(url, opts);
  return new Promise((resolve, reject) => {
    pending.push({ url, opts, resolve, reject });
  });
}

const factory = new Function("store", "notify", "window", "requestJson",
  snippet + "\nreturn { refreshUpgradeNotice, dismissUpgradeNotice };"
);
const { refreshUpgradeNotice, dismissUpgradeNotice } = factory(store, notify, window, requestJson);

// 1. Overlapping GETs: stale first GET resolves AFTER newer second GET -> stale response ignored!
const p1 = refreshUpgradeNotice({ retryOnError: false });
const p2 = refreshUpgradeNotice({ retryOnError: false });
pending[1].resolve({ show: true, tag: "new" });
await p2;
if (!store.upgradeNotice || store.upgradeNotice.tag !== "new") throw new Error("expected new notice");
pending[0].resolve({ show: false, tag: "stale" });
await p1;
if (store.upgradeNotice.tag !== "new") throw new Error("stale GET overwrote newer result");
pending.length = 0;

// 2. Visible notice preserved across transient GET failure!
const pFail = refreshUpgradeNotice({ retryOnError: false });
pending[0].reject(new Error("transient network blip"));
await pFail;
if (!store.upgradeNotice || store.upgradeNotice.show !== true) throw new Error("transient error cleared visible notice");
pending.length = 0;

// 3. Canceled retry timer settles its original promise immediately (no hanging promise)!
store.upgradeNotice = null;
const pRetry = refreshUpgradeNotice({ retryOnError: true });
pending[0].reject(new Error("initial fail"));
await Promise.resolve();
await Promise.resolve();
if (timers.size !== 1) throw new Error("expected scheduled retry timer");
const pFresh = refreshUpgradeNotice({ retryOnError: false });
const settledRetry = await pRetry;
if (timers.size !== 0) throw new Error("retry timer was not cleared");
pending[1].resolve({ show: true, tag: "fresh" });
await pFresh;
if (settledRetry !== null && settledRetry?.tag !== "fresh") throw new Error("unexpected canceled retry settlement");
pending.length = 0;

// 4. Late GET can NEVER restore a notice after dismissal succeeds!
const pLate = refreshUpgradeNotice({ retryOnError: false });
const pDismiss = dismissUpgradeNotice();
pending[1].resolve({ ok: true, show: false, dismissed: true });
await pDismiss;
if (store.upgradeNotice.show !== false || store.upgradeNotice.dismissed !== true) {
  throw new Error("dismiss failed to hide notice");
}
pending[0].resolve({ show: true, dismissed: false, tag: "zombie" });
await pLate;
if (store.upgradeNotice.show !== false || store.upgradeNotice.dismissed !== true) {
  throw new Error("late GET resurrected dismissed notice");
}
console.log("NODE_R23_PASS");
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
            self.assertIn("NODE_R23_PASS", proc.stdout)

    def test_p22_subordinate_reason_codes_translated_across_all_6_locales_without_raw_reason_interpolation(self) -> None:
        locales_dir = REPO_ROOT / "maya_app" / "locales"
        en_doc = json.loads((locales_dir / "en.json").read_text(encoding="utf-8"))
        en_keys = set(en_doc.keys())
        placeholder_re = re.compile(r"\{[a-zA-Z0-9_]+\}")

        sub_keys = {
            "upgrade.warn.sub.malformed_json",
            "upgrade.warn.sub.registry_mismatch",
            "upgrade.warn.sub.ik2_mtp_safetensors",
            "upgrade.warn.sub.unsupported_drafter_format",
            "upgrade.warn.sub.engram_override",
            "upgrade.warn.sub.ple_engram_conflict",
            "upgrade.warn.sub.drafter_conflict",
            "upgrade.warn.sub.missing_companion",
            "upgrade.warn.sub.invalid_command",
            "upgrade.warn.sub.schema_invalid",
            "upgrade.warn.technicalDetail",
            "upgrade.retryTitle",
            "upgrade.retryIntro",
            "upgrade.retryDismiss",
        }
        self.assertTrue(sub_keys.issubset(en_keys))
        self.assertNotIn("{reason}", en_doc["upgrade.warn.unsupported_config"])

        for loc_name in ("en.json", "de.json", "es.json", "ja.json", "pt-BR.json", "zh-CN.json"):
            raw = (locales_dir / loc_name).read_text(encoding="utf-8")
            self.assertNotIn("\u2013", raw, loc_name)
            self.assertNotIn("\u2014", raw, loc_name)
            doc = json.loads(raw)
            self.assertEqual(set(doc.keys()), en_keys, f"key set mismatch in {loc_name}")
            self.assertNotIn("{reason}", doc["upgrade.warn.unsupported_config"], loc_name)
            for k in sub_keys | {"upgrade.warn.unsupported_config"}:
                self.assertEqual(
                    sorted(placeholder_re.findall(doc[k])),
                    sorted(placeholder_re.findall(en_doc[k])),
                    f"placeholder mismatch for {k} in {loc_name}",
                )

        app_js = (REPO_ROOT / "maya_app" / "web" / "app.js").read_text(encoding="utf-8")
        self.assertIn("UPGRADE_WARNING_SUB_REASON_KEYS", app_js)
        self.assertIn("technical_detail", app_js)


class TestP15AndP17DocsQuickstartAndHygiene(unittest.TestCase):
    """P1-5 + P1-7: Clean-start Quickstart across all 6 READMEs + SETUP/WINDOWS docs + hygiene items."""

    def test_p15_clean_start_quickstart_consistent_across_all_6_readmes_and_setup_windows_docs(self) -> None:
        for readme_name in ("README.md", "README.de.md", "README.es.md", "README.ja.md", "README.pt-BR.md", "README.zh-CN.md"):
            txt = (REPO_ROOT / readme_name).read_text(encoding="utf-8")
            self.assertNotIn("\u2013", txt, readme_name)
            self.assertNotIn("\u2014", txt, readme_name)
            self.assertIn('./setup.sh --from "$BUNDLE" --model glm53 --quant Maya-S --model-dir "$MODEL_DIR"', txt, readme_name)
            self.assertIn("--index <", txt, readme_name)
            self.assertIn("./maya.sh launch", txt, readme_name)
            # Standalone installer item must not be mixed with offline source script ./setup.sh --from!
            self.assertNotIn("For offline machines, pass a signed bundle: `./setup.sh --from", txt, readme_name)

        setup_md = (REPO_ROOT / "docs" / "SETUP.md").read_text(encoding="utf-8")
        self.assertIn("MayaEngine v2.0.0 Quickstart", setup_md)
        self.assertIn('./setup.sh --from "$BUNDLE" --model glm53 --quant Maya-S --model-dir "$MODEL_DIR"', setup_md)
        self.assertIn("Legacy `v1.2.48`", setup_md)
        self.assertNotIn("\u2013", setup_md)
        self.assertNotIn("\u2014", setup_md)

        win_md = (REPO_ROOT / "docs" / "WINDOWS.md").read_text(encoding="utf-8")
        self.assertIn("MayaEngine v2.0.0 on Windows", win_md)
        self.assertIn("MayaEngine-Setup-2.0.0-win-x64.exe", win_md)
        self.assertIn("Legacy `v1.2.48`", win_md)
        self.assertNotIn("\u2013", win_md)
        self.assertNotIn("\u2014", win_md)

    def test_p17_doc_and_tool_hygiene_closures(self) -> None:
        amd_lines = (REPO_ROOT / "docs" / "AMD_MAYA.md").read_text(encoding="utf-8").splitlines()
        self.assertTrue(amd_lines)
        self.assertFalse([n for n, line in enumerate(amd_lines, 1) if line != line.rstrip()])

        sycl_txt = (REPO_ROOT / "tools" / "qwen4" / "SYCL_TOOLCHAIN.md").read_text(encoding="utf-8")
        self.assertIn("## Windows + WSL (Intel Arc host)", sycl_txt)
        self.assertIn("<arc-host>", sycl_txt)

        self.assertFalse((REPO_ROOT / "tools" / "intel_hy4_gate").exists())
        build = (REPO_ROOT / "tools" / "qwen4" / "ci" / "build_backend.sh").read_text(encoding="utf-8")
        for backend in ("cuda", "hip", "sycl"):
            self.assertIn(backend, build)

        cmake_lines = (REPO_ROOT / "tests" / "maya-core" / "CMakeLists.txt").read_text(encoding="utf-8").splitlines()
        r2_lines = [ln for ln in cmake_lines if "Multi-GPU R2 Closure" in ln]
        self.assertTrue(r2_lines, "Expected Multi-GPU R2 Closure comment in tests/maya-core/CMakeLists.txt")
        for ln in r2_lines:
            self.assertNotIn("Audit Closure", ln)
        self.assertNotIn("Audit Closure", "\n".join(cmake_lines))

        jup_cpp = (REPO_ROOT / "tests" / "maya-core" / "p5b_workers_jup_fixes_test.cpp").read_text(encoding="utf-8")
        self.assertIn("Multi-GPU R2 Closure", jup_cpp)
        self.assertNotIn("Audit Closure", jup_cpp)


if __name__ == "__main__":
    unittest.main()
