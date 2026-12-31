# SPDX-License-Identifier: Apache-2.0
# Spec: docs/maya-core/spec/test-runner.md
"""Focused regression tests for Phase 6 R6 final sweep (P1-1, R5-1, HTTP dismissal lock)."""

from __future__ import annotations

import hashlib
import http.client
import json
import os
import socket
import struct
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Tuple
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from maya_app import cli, config_store, launch, legacy_upgrade, paths as maya_paths, serve
from maya_app.install import manager as install_mgr


def _free_tcp_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _write_gguf(path: Path, kv: Mapping[str, Any], pad_bytes: int = 64) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    buf = bytearray()
    buf += b"GGUF"
    buf += struct.pack("<IQQ", 3, 0, len(kv))
    for k, v in kv.items():
        kb = k.encode("utf-8")
        buf += struct.pack("<Q", len(kb)) + kb
        if isinstance(v, str):
            vb = v.encode("utf-8")
            buf += struct.pack("<IQ", 8, len(vb)) + vb
        elif isinstance(v, bool):
            buf += struct.pack("<IB", 7, 1 if v else 0)
        elif isinstance(v, int):
            buf += struct.pack("<II", 4, int(v))
        else:
            raise TypeError(f"unsupported GGUF KV type: {type(v)}")
    if pad_bytes > 0:
        buf += b"\x00" * pad_bytes
    path.write_bytes(bytes(buf))
    return path


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _http_req(
    port: int,
    method: str,
    path: str,
    body: Optional[bytes] = None,
    headers: Optional[Dict[str, str]] = None,
) -> Tuple[int, Dict[str, str], bytes]:
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    try:
        hdrs = dict(headers or {})
        conn.request(method, path, body=body, headers=hdrs)
        resp = conn.getresponse()
        raw = resp.read()
        return resp.status, {k.lower(): v for k, v in resp.getheaders()}, raw
    finally:
        conn.close()


class _StubEngine:
    def __init__(self, *, running: bool = True, model_id: str = "qwen4moe") -> None:
        self._running = running
        self.model_id = model_id
        self.info: Dict[str, Any] = {}

    @property
    def is_running(self) -> bool:
        return self._running

    def health(self) -> Dict[str, Any]:
        return {"running": self._running, "model": self.model_id}

    def close(self) -> None:
        self._running = False

    def stop(self) -> None:
        self._running = False


def _make_ok_server_factory(paths: maya_paths.MayaPaths, model_id: str = "qwen4moe"):
    def _factory(**kwargs: Any) -> Tuple[Any, Any, Any, Any]:
        eng = _StubEngine(running=True, model_id=model_id)
        eng.command = ("maya-core", "--model", str(kwargs["opts"].get("model_path") or ""))
        srv = serve.create_server(
            eng,
            host=kwargs["host"],
            port=kwargs["port"],
            model_id=model_id,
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

    return _factory


class TestP11FirstMissEmptyRootAndInPlaceBackendRepair(unittest.TestCase):
    """P1-1: Empty-root missing --config A persistence, same-name backend repair, and override reconciliation."""

    def test_first_miss_without_other_evidence_persists_block_without_notice(self) -> None:
        with tempfile.TemporaryDirectory(prefix="maya-r6-p11-empty-") as td:
            root = Path(td)
            repo = root / "empty-repo"
            repo.mkdir()
            fake_bin = root / ("maya-core.exe" if os.name == "nt" else "maya-core")
            fake_bin.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
            fake_bin.chmod(0o755)
            paths = maya_paths.resolve_paths(data_dir=root / "v2-data")
            paths.ensure_dirs()

            # Pre-seed an older managed preset B (selected_model.json -> B) before missing --config A!
            w_b = _write_gguf(root / "models" / "Hy4-B.gguf", {"general.architecture": "hy_v4_flash"})
            legacy_upgrade._write_private_json(
                paths.managed_configs_dir / "hy4.json",
                {
                    "schema": 1,
                    "model_id": "hy4",
                    "library_id": "hy4",
                    "model_path": str(w_b.resolve()),
                    "backend": "cuda",
                    "gpus": [0],
                },
            )
            legacy_upgrade._write_private_json(
                paths.config_dir / "selected_model.json",
                {"schema": 1, "model_id": "hy4", "config_file": "hy4.json", "quant_id": ""},
            )

            # Invocation 1: Explicit missing --config A in an EMPTY repo (zero other legacy configs or markers).
            missing_a = repo / "maya-A.json"
            sel1 = legacy_upgrade.resolve_active_legacy_selection(repo, explicit_config=missing_a)
            self.assertEqual(sel1.status, "explicit_missing")
            imp1 = legacy_upgrade.import_legacy_repo(
                repo,
                paths,
                active_config=missing_a,
                active_selection_status=sel1.status,
            )
            self.assertTrue(imp1.active_config_failed)
            self.assertFalse(imp1.detected_legacy)
            # One-off notice evidence gate stays respected (no notice created on empty root!).
            self.assertFalse(legacy_upgrade.upgrade_notice_path(paths).exists())
            # Refusal MUST be persisted into blocked_selection.json!
            blk1 = legacy_upgrade.read_blocked_selection(paths)
            self.assertIsNotNone(blk1)
            self.assertEqual(blk1["reason"], "active_config_failed")
            self.assertIn("maya-A.json", str(blk1.get("active_config") or ""))

            # Even if a different legacy config B appears later in the repo, unqualified launch stays refused!
            (repo / "maya-B.json").write_text(
                json.dumps({
                    "exe": "build/maya-hy4",
                    "backend": "cuda",
                    "args": ["--model", str(w_b)],
                    "installer": {"family": "hy4"},
                }),
                encoding="utf-8",
            )
            verified = launch.VerifiedInstallation(
                version="2.0.0",
                release_dir=root,
                core_binary=fake_bin,
                packs=("cuda",),
                modules=("qwen4moe", "hy4"),
                active_modules_dir=None,
                release_key="rel-200",
            )
            with mock.patch.object(launch, "verify_active_installation", return_value=verified):
                out_unq = launch.run_launch(
                    paths=paths,
                    host="127.0.0.1",
                    port=_free_tcp_port(),
                    open_browser=False,
                    headless=True,
                    production=False,
                    probe_binary=False,
                    repo_root=repo,
                    block=False,
                )
                self.assertFalse(out_unq.ok, "unqualified launch silently fell back to older/later B!")
                self.assertIsNotNone(legacy_upgrade.read_blocked_selection(paths))

                # Repair A on disk -> unqualified launch now links A, clears block, and selects A!
                w_a = _write_gguf(root / "models" / "Qwen4-A.gguf", {"general.architecture": "qwen4exp"})
                missing_a.write_text(
                    json.dumps({
                        "exe": "build/maya-qwen4moe",
                        "backend": "cuda",
                        "args": ["--model", str(w_a)],
                        "installer": {"family": "qwen4moe"},
                    }),
                    encoding="utf-8",
                )
                with mock.patch.object(
                    cli, "create_unified_runtime_server", side_effect=_make_ok_server_factory(paths, "qwen4moe")
                ):
                    out_rep = launch.run_launch(
                        paths=paths,
                        host="127.0.0.1",
                        port=_free_tcp_port(),
                        open_browser=False,
                        headless=True,
                        production=False,
                        probe_binary=False,
                        repo_root=repo,
                        on_server_ready=lambda _s, _u, _l: None,
                    )
                self.assertTrue(out_rep.ok, out_rep.error)
                self.assertIsNone(legacy_upgrade.read_blocked_selection(paths))
                sel_after = json.loads((paths.config_dir / "selected_model.json").read_text(encoding="utf-8"))
                self.assertEqual(sel_after["model_id"], "qwen4moe")

    def test_same_name_in_place_backend_repair_preserves_cuda_edit_and_selects_hip(self) -> None:
        with tempfile.TemporaryDirectory(prefix="maya-r6-p11-inplace-") as td:
            root = Path(td)
            repo = root / "repo"
            repo.mkdir()
            fake_bin = root / ("maya-core.exe" if os.name == "nt" else "maya-core")
            fake_bin.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
            fake_bin.chmod(0o755)
            q4 = _write_gguf(root / "models" / "Qwen4-35B-A3B.gguf", {"general.architecture": "qwen4exp"})
            legacy_cfg = repo / "maya-qwen4moe.json"
            legacy_cfg.write_text(
                json.dumps({
                    "exe": "build/maya-qwen4moe",
                    "backend": "cuda",
                    "args": ["--model", str(q4)],
                    "installer": {"family": "qwen4moe"},
                }),
                encoding="utf-8",
            )
            paths = maya_paths.resolve_paths(data_dir=root / "v2-data")
            verified = launch.VerifiedInstallation(
                version="2.0.0",
                release_dir=root,
                core_binary=fake_bin,
                packs=("cuda", "hip"),
                modules=("qwen4moe",),
                active_modules_dir=None,
                release_key="rel-200",
            )

            with mock.patch.object(launch, "verify_active_installation", return_value=verified):
                # Launch 1: HIP requested on CUDA-only legacy preset -> refused, persists HIP filter, imports CUDA preset.
                out1 = launch.run_launch(
                    paths=paths,
                    host="127.0.0.1",
                    port=_free_tcp_port(),
                    backend="hip",
                    open_browser=False,
                    headless=True,
                    production=False,
                    probe_binary=False,
                    repo_root=repo,
                    block=False,
                )
                self.assertFalse(out1.ok)
                self.assertIsNotNone(legacy_upgrade.read_blocked_selection(paths))
                cuda_managed = paths.managed_configs_dir / "qwen4moe.json"
                self.assertTrue(cuda_managed.is_file())
                # Record a user customization on the saved CUDA preset to verify it is preserved untouched.
                cuda_doc = json.loads(cuda_managed.read_text(encoding="utf-8"))
                cuda_doc.setdefault("settings", {})["max_context"] = 32768
                legacy_upgrade._write_private_json(cuda_managed, cuda_doc)
                cuda_bytes_before = cuda_managed.read_bytes()

                # Repair IN PLACE: edit the EXACT same legacy filename & weight from CUDA -> HIP!
                legacy_cfg.write_text(
                    json.dumps({
                        "exe": "build/maya-qwen4moe",
                        "backend": "hip",
                        "args": ["--model", str(q4)],
                        "installer": {"family": "qwen4moe"},
                    }),
                    encoding="utf-8",
                )

                # Plain unqualified retry (no --backend) carries HIP filter -> MUST select a HIP managed config,
                # NEVER silently select the saved CUDA qwen4moe.json!
                with mock.patch.object(
                    cli, "create_unified_runtime_server", side_effect=_make_ok_server_factory(paths, "qwen4moe")
                ):
                    out2 = launch.run_launch(
                        paths=paths,
                        host="127.0.0.1",
                        port=_free_tcp_port(),
                        open_browser=False,
                        headless=True,
                        production=False,
                        probe_binary=False,
                        repo_root=repo,
                        on_server_ready=lambda _s, _u, _l: None,
                    )
                self.assertTrue(out2.ok, out2.error)
                self.assertIsNone(legacy_upgrade.read_blocked_selection(paths))
                # Old CUDA managed preset and its user edit are preserved untouched!
                self.assertEqual(cuda_managed.read_bytes(), cuda_bytes_before)
                sel_doc = json.loads((paths.config_dir / "selected_model.json").read_text(encoding="utf-8"))
                self.assertNotEqual(sel_doc["config_file"], "qwen4moe.json")
                hip_cfg = config_store.read_config(
                    paths.managed_configs_dir / sel_doc["config_file"], strict_scope=True
                ).config
                self.assertEqual(hip_cfg.get("backend"), "hip")
                marker_doc = json.loads(legacy_upgrade.upgrade_import_marker_path(paths).read_text(encoding="utf-8"))
                self.assertEqual(marker_doc["status"], "complete")

    def test_explicit_override_reconciles_pending_plan_only_on_durable_load(self) -> None:
        with tempfile.TemporaryDirectory(prefix="maya-r6-p11-override-") as td:
            root = Path(td)
            repo = root / "repo"
            repo.mkdir()
            fake_bin = root / ("maya-core.exe" if os.name == "nt" else "maya-core")
            fake_bin.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
            fake_bin.chmod(0o755)
            q4 = _write_gguf(root / "models" / "Qwen4-35B-A3B.gguf", {"general.architecture": "qwen4exp"})
            (repo / "maya-qwen4moe.json").write_text(
                json.dumps({
                    "exe": "build/maya-qwen4moe",
                    "backend": "cuda",
                    "args": ["--model", str(q4)],
                    "installer": {"family": "qwen4moe"},
                }),
                encoding="utf-8",
            )
            paths = maya_paths.resolve_paths(data_dir=root / "v2-data")
            verified = launch.VerifiedInstallation(
                version="2.0.0",
                release_dir=root,
                core_binary=fake_bin,
                packs=("cuda", "hip"),
                modules=("qwen4moe",),
                active_modules_dir=None,
                release_key="rel-200",
            )

            with mock.patch.object(launch, "verify_active_installation", return_value=verified):
                # 1. Trigger HIP refusal + failed pending plan.
                out1 = launch.run_launch(
                    paths=paths,
                    host="127.0.0.1",
                    port=_free_tcp_port(),
                    backend="hip",
                    open_browser=False,
                    headless=True,
                    production=False,
                    probe_binary=False,
                    repo_root=repo,
                    block=False,
                )
                self.assertFalse(out1.ok)
                self.assertIsNotNone(legacy_upgrade.read_blocked_selection(paths))
                self.assertIsNotNone(legacy_upgrade.read_in_progress_migration_plan(paths))

                # 2. Dry-run explicit override does NOT clear the block or pending plan.
                out_dry = launch.run_launch(
                    paths=paths,
                    host="127.0.0.1",
                    port=_free_tcp_port(),
                    model_id="qwen4moe",
                    dry_run=True,
                    open_browser=False,
                    headless=True,
                    production=False,
                    probe_binary=False,
                )
                self.assertTrue(out_dry.ok, out_dry.error)
                self.assertIsNotNone(legacy_upgrade.read_blocked_selection(paths))
                self.assertIsNotNone(legacy_upgrade.read_in_progress_migration_plan(paths))

                # 3. Non-dry-run explicit override that loads model durably commits selection,
                #    clears blocked_selection.json, and supersedes the pending plan!
                with mock.patch.object(
                    cli, "create_unified_runtime_server", side_effect=_make_ok_server_factory(paths, "qwen4moe")
                ):
                    out_real = launch.run_launch(
                        paths=paths,
                        host="127.0.0.1",
                        port=_free_tcp_port(),
                        model_id="qwen4moe",
                        open_browser=False,
                        headless=True,
                        production=False,
                        probe_binary=False,
                        on_server_ready=lambda _s, _u, _l: None,
                    )
                self.assertTrue(out_real.ok, out_real.error)
                self.assertIsNone(legacy_upgrade.read_blocked_selection(paths))
                self.assertIsNone(legacy_upgrade.read_in_progress_migration_plan(paths))
                self.assertTrue(legacy_upgrade.has_prior_v2_state(paths))
                marker_sup = json.loads(legacy_upgrade.upgrade_import_marker_path(paths).read_text(encoding="utf-8"))
                self.assertEqual(marker_sup["status"], "superseded")

                # 4. Subsequent plain unqualified launch now succeeds cleanly using the committed selection!
                with mock.patch.object(
                    cli, "create_unified_runtime_server", side_effect=_make_ok_server_factory(paths, "qwen4moe")
                ):
                    out_next = launch.run_launch(
                        paths=paths,
                        host="127.0.0.1",
                        port=_free_tcp_port(),
                        open_browser=False,
                        headless=True,
                        production=False,
                        probe_binary=False,
                        repo_root=repo,
                        on_server_ready=lambda _s, _u, _l: None,
                    )
                self.assertTrue(out_next.ok, out_next.error)

            # Verify docs/LEGACY_MODELS.md aligns strictly with durable clearing outcomes.
            doc_txt = (REPO_ROOT / "docs" / "LEGACY_MODELS.md").read_text(encoding="utf-8")
            self.assertIn("durable outcome", doc_txt)
            self.assertIn("Dry-run previews", doc_txt)


class TestR51BindingRevisionReconciliation(unittest.TestCase):
    """R5-1: Preserve trusted baseline on mismatch; keep flag binding on retry until restored or reapproved."""

    def test_unchanged_retry_stays_refused_until_restored_or_reapproved(self) -> None:
        with tempfile.TemporaryDirectory(prefix="maya-r6-r51-") as td:
            root = Path(td)
            y_dir = root / "models" / "y-approved"
            w_y = _write_gguf(y_dir / "Qwen4-Y.gguf", {"general.architecture": "qwen4exp"}, pad_bytes=128)
            orig_bytes = w_y.read_bytes()
            orig_size = len(orig_bytes)
            sha_orig = _sha256_file(w_y)

            paths = maya_paths.resolve_paths(data_dir=root / "v2-data")
            paths.ensure_dirs()
            mgr = install_mgr.InstallManager(paths.data_dir, production=False)
            mgr.import_model_dir(
                y_dir,
                model_id="qwen4moe",
                name="Approved Qwen4 Y",
                approved_revisions={"Qwen4-Y.gguf": [sha_orig]},
                require_complete_shards=True,
                commit=True,
            )

            repo = root / "repo"
            repo.mkdir()
            cfg_y = repo / "maya-qwen4-y.json"
            cfg_y.write_text(
                json.dumps({
                    "exe": "build/maya-qwen4moe",
                    "args": ["--model", str(w_y)],
                    "installer": {"family": "qwen4moe"},
                }),
                encoding="utf-8",
            )

            # Mutate weight size on disk!
            _write_gguf(w_y, {"general.architecture": "qwen4exp"}, pad_bytes=512)
            altered_size = w_y.stat().st_size
            self.assertNotEqual(altered_size, orig_size)
            sha_altered = _sha256_file(w_y)

            # Attempt 1: Detects mismatch, sets revision_reconciliation_required=True, and NEVER overwrites baseline size!
            imp1 = legacy_upgrade.import_legacy_repo(repo, paths, active_config=cfg_y)
            self.assertTrue(imp1.active_config_failed)
            self.assertFalse((paths.config_dir / "selected_model.json").exists())
            lib1 = json.loads(paths.library_file.read_text(encoding="utf-8"))["models"]["qwen4moe"]
            self.assertTrue(lib1.get("revision_reconciliation_required"))
            self.assertEqual(lib1["gguf_files"][0]["size"], orig_size, "trusted baseline size was overwritten!")
            self.assertEqual(lib1["total_bytes"], orig_size)
            self.assertEqual(lib1["verified_revisions"], {"Qwen4-Y.gguf": sha_orig})
            marker1 = json.loads(legacy_upgrade.upgrade_import_marker_path(paths).read_text(encoding="utf-8"))
            self.assertEqual(marker1["status"], "failed")

            # Attempt 2 (UNCHANGED retry without repair or reapproval): MUST STILL FAIL!
            imp2 = legacy_upgrade.import_legacy_repo(repo, paths, active_config=cfg_y)
            self.assertTrue(imp2.active_config_failed, "unchanged second import cleared revision failure!")
            self.assertFalse((paths.config_dir / "selected_model.json").exists())
            lib2 = json.loads(paths.library_file.read_text(encoding="utf-8"))["models"]["qwen4moe"]
            self.assertTrue(lib2.get("revision_reconciliation_required"))
            self.assertEqual(lib2["gguf_files"][0]["size"], orig_size)
            marker2 = json.loads(legacy_upgrade.upgrade_import_marker_path(paths).read_text(encoding="utf-8"))
            self.assertEqual(marker2["status"], "failed")

            # Attempt 2b (same-size tampered bytes): size matches orig_size, but SHA-256 disagrees -> STILL FAILS!
            tampered = bytearray(orig_bytes)
            tampered[-1] ^= 0xFF
            w_y.write_bytes(bytes(tampered))
            self.assertEqual(w_y.stat().st_size, orig_size)
            imp2b = legacy_upgrade.import_legacy_repo(repo, paths, active_config=cfg_y)
            self.assertTrue(imp2b.active_config_failed, "same-size tampered bytes bypassed binding flag!")
            self.assertFalse((paths.config_dir / "selected_model.json").exists())

            # Attempt 3 (RESTORATION of original verified file): SUCCEEDS and clears binding flag!
            w_y.write_bytes(orig_bytes)
            imp3 = legacy_upgrade.import_legacy_repo(repo, paths, active_config=cfg_y)
            self.assertFalse(imp3.active_config_failed)
            self.assertTrue((paths.config_dir / "selected_model.json").exists())
            lib3 = json.loads(paths.library_file.read_text(encoding="utf-8"))["models"]["qwen4moe"]
            self.assertNotIn("revision_reconciliation_required", lib3)
            self.assertEqual(lib3["verified_revisions"], {"Qwen4-Y.gguf": sha_orig})
            marker3 = json.loads(legacy_upgrade.upgrade_import_marker_path(paths).read_text(encoding="utf-8"))
            self.assertEqual(marker3["status"], "complete")

            # Attempt 4 (EXPLICIT REAPPROVAL of new file): change file -> fails -> reapprove via InstallManager -> succeeds!
            _write_gguf(w_y, {"general.architecture": "qwen4exp"}, pad_bytes=512)
            self.assertEqual(_sha256_file(w_y), sha_altered)
            imp4_fail = legacy_upgrade.import_legacy_repo(repo, paths, active_config=cfg_y)
            self.assertTrue(imp4_fail.active_config_failed)

            mgr.import_model_dir(
                y_dir,
                model_id="qwen4moe",
                name="Approved Qwen4 Y v2",
                approved_revisions={"Qwen4-Y.gguf": [sha_altered]},
                require_complete_shards=True,
                commit=True,
            )
            imp4_ok = legacy_upgrade.import_legacy_repo(repo, paths, active_config=cfg_y)
            self.assertFalse(imp4_ok.active_config_failed)
            lib4 = json.loads(paths.library_file.read_text(encoding="utf-8"))["models"]["qwen4moe"]
            self.assertNotIn("revision_reconciliation_required", lib4)
            self.assertEqual(lib4["verified_revisions"], {"Qwen4-Y.gguf": sha_altered})
            self.assertEqual(lib4["gguf_files"][0]["size"], altered_size)
            marker4 = json.loads(legacy_upgrade.upgrade_import_marker_path(paths).read_text(encoding="utf-8"))
            self.assertEqual(marker4["status"], "complete")


class TestHttpDismissInstallErrorHandling(unittest.TestCase):
    """P2: POST /api/upgrade-notice/dismiss catches InstallError -> retryable 503 leaving files untouched."""

    def test_dismiss_lock_refusal_and_contention_return_503_and_preserve_files(self) -> None:
        with tempfile.TemporaryDirectory(prefix="maya-r6-dismiss-lock-") as td:
            root = Path(td)
            paths = maya_paths.resolve_paths(data_dir=root / "v2-data")
            paths.ensure_dirs()

            notice_p = legacy_upgrade.upgrade_notice_path(paths)
            retry_p = legacy_upgrade.upgrade_operational_retry_path(paths)
            legacy_upgrade._write_private_json(
                notice_p,
                {
                    "schema": 1,
                    "from_version": "1.2.x",
                    "to_version": "2.0.0",
                    "dismissed": False,
                    "detected_retired": ["ling"],
                    "linked_models": [],
                    "missing_weight_warnings": [],
                },
            )
            legacy_upgrade._record_operational_retry_warning(
                paths,
                {
                    "reason_code": "missing_weight",
                    "model_id": "hy4",
                    "config_file": "hy4.json",
                    "message": "hy4 missing weight",
                },
            )
            notice_before = notice_p.read_bytes()
            retry_before = retry_p.read_bytes()

            port = _free_tcp_port()
            api_key = "test-r6-dismiss-key"
            eng = _StubEngine(running=False, model_id="hy4")
            srv = serve.create_server(
                eng,
                host="127.0.0.1",
                port=port,
                model_id="hy4",
                api_key=api_key,
                enable_web_ui=True,
                configs_dir=paths.managed_configs_dir,
                settings_file=paths.settings_file,
                models_dir=paths.models_dir,
                library_file=paths.library_file,
                data_dir=paths.data_dir,
                lazy_load=True,
                maya_version="2.0.0",
                production=False,
            )
            th = threading.Thread(target=srv.serve_forever, daemon=True)
            th.start()
            try:
                st_s, rh_s, raw_s = _http_req(
                    port,
                    "POST",
                    "/api/session",
                    headers={
                        "Authorization": f"Bearer {api_key}",
                        "Content-Type": "application/json",
                        "Origin": f"http://127.0.0.1:{port}",
                        "Sec-Fetch-Site": "same-origin",
                        "X-Maya-Requested-With": "MayaUI",
                    },
                    body=b"{}",
                )
                self.assertEqual(st_s, 200, raw_s)
                sdoc = json.loads(raw_s.decode("utf-8"))
                auth_hdrs = {
                    "X-Maya-Session": sdoc["session_token"],
                    "X-Maya-CSRF": sdoc["csrf_token"],
                    "X-Maya-Requested-With": "MayaUI",
                    "Origin": f"http://127.0.0.1:{port}",
                    "Sec-Fetch-Site": "same-origin",
                }
                if "set-cookie" in rh_s:
                    auth_hdrs["Cookie"] = rh_s["set-cookie"].split(";", 1)[0]

                # 1. Refused lock path (InstallError raised during lock acquisition) -> structured 503, both files untouched!
                with mock.patch.object(
                    legacy_upgrade,
                    "_exclusive_install_lock",
                    side_effect=install_mgr.InstallError("install lock path refused (symlink/dir)"),
                ):
                    st1, _, raw1 = _http_req(port, "POST", "/api/upgrade-notice/dismiss", headers=auth_hdrs)
                self.assertEqual(st1, 503)
                body1 = json.loads(raw1.decode("utf-8"))
                self.assertEqual(body1.get("error", {}).get("type"), "service_unavailable")
                self.assertIn("refused", body1.get("error", {}).get("message", "").lower())
                self.assertEqual(notice_p.read_bytes(), notice_before)
                self.assertEqual(retry_p.read_bytes(), retry_before)

                # 2. Lock contention / timeout -> structured 503, both files untouched!
                with mock.patch.object(
                    legacy_upgrade,
                    "_exclusive_install_lock",
                    side_effect=install_mgr.InstallError("Timed out waiting for install lock"),
                ):
                    st2, _, raw2 = _http_req(port, "POST", "/api/upgrade-notice/dismiss", headers=auth_hdrs)
                self.assertEqual(st2, 503)
                body2 = json.loads(raw2.decode("utf-8"))
                self.assertEqual(body2.get("error", {}).get("type"), "service_unavailable")
                self.assertIn("timed out", body2.get("error", {}).get("message", "").lower())
                self.assertEqual(notice_p.read_bytes(), notice_before)
                self.assertEqual(retry_p.read_bytes(), retry_before)

                # 3. Once lock is available, retry returns 200 and persists dismissal cleanly!
                st3, _, raw3 = _http_req(port, "POST", "/api/upgrade-notice/dismiss", headers=auth_hdrs)
                self.assertEqual(st3, 200)
                body3 = json.loads(raw3.decode("utf-8"))
                self.assertTrue(body3.get("ok"))
                self.assertTrue(body3.get("dismissed"))
                self.assertTrue(json.loads(notice_p.read_text(encoding="utf-8")).get("dismissed"))
                self.assertTrue(json.loads(retry_p.read_text(encoding="utf-8")).get("dismissed"))
            finally:
                srv.shutdown()
                srv.server_close()
                th.join(timeout=3.0)


if __name__ == "__main__":
    unittest.main()
