# SPDX-License-Identifier: Apache-2.0
# Spec: docs/maya-core/spec/packs.md
"""Focused regression tests for MayaEngine v2.0.0 Round 7 Python app findings (Findings 3, 4, 5, 6)."""

from __future__ import annotations

import contextlib
import hashlib
import http.client
import io
import json
import os
import socket
import struct
import sys
import tempfile
import threading
import unittest
import zipfile
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Tuple
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from maya_app import cli, config_store, install, launch, legacy_upgrade, paths as maya_paths, serve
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


def _make_zip_bytes(entries: Mapping[str, bytes]) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for name, data in entries.items():
            zf.writestr(name, data)
    return buf.getvalue()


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
        eff_mid = str(kwargs.get("opts", {}).get("model") or model_id)
        eng = _StubEngine(running=True, model_id=eff_mid)
        eng.command = ("maya-core", "--model", str(kwargs["opts"].get("model_path") or ""))
        srv = serve.create_server(
            eng,
            host=kwargs["host"],
            port=kwargs["port"],
            model_id=eff_mid,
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


def _build_signed_offline_bundle(
    root: Path,
    *,
    model_id: str = "hy4",
    gguf_arch: str = "hy_v4_flash",
    pack_id: str = "cuda13",
) -> Tuple[Path, str]:
    """Create a real Ed25519-signed offline bundle .zip for setup --from testing."""
    priv_bytes, pub_bytes = install.generate_ed25519_keypair()
    pub_hex = pub_bytes.hex()
    artifacts_dir = root / "bundle-artifacts"
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    exe_name = "maya-core.exe" if os.name == "nt" else "maya-core"
    core_zip_bytes = _make_zip_bytes(
        {
            "core_manifest.json": json.dumps(
                {
                    "schema": 1,
                    "version": "2.0.0",
                    "abi": {"major": 1, "minor": 0},
                    "entrypoint": f"bin/{exe_name}",
                }
            ).encode("utf-8"),
            f"bin/{exe_name}": b"#!/bin/sh\necho maya-core 2.0.0\n",
        }
    )
    core_zip = artifacts_dir / "maya-core-2.0.0.zip"
    core_zip.write_bytes(core_zip_bytes)
    core_sha = install.sha256_bytes(core_zip_bytes)

    pack_lib = f"maya-backend-{pack_id}.dll" if os.name == "nt" else f"maya-backend-{pack_id}.so"
    pack_zip_bytes = _make_zip_bytes({pack_lib: b"ELF-stub-pack"})
    pack_zip = artifacts_dir / f"maya-pack-{pack_id}-2.0.0.zip"
    pack_zip.write_bytes(pack_zip_bytes)
    pack_sha = install.sha256_bytes(pack_zip_bytes)

    mod_lib = f"maya-model-{model_id}.dll" if os.name == "nt" else f"maya-model-{model_id}.so"
    mod_zip_bytes = _make_zip_bytes(
        {
            "manifest.json": json.dumps(
                {
                    "schema": 1,
                    "id": model_id,
                    "display_name": model_id.upper(),
                    "version": "2.0.0",
                    "module_abi": {"major": 1, "minor": 0},
                    "formats": ["gguf"],
                    "gguf_architecture": [gguf_arch],
                    "library": mod_lib,
                }
            ).encode("utf-8"),
            mod_lib: b"ELF-stub-module",
        }
    )
    mod_zip = artifacts_dir / f"maya-model-{model_id}-2.0.0.zip"
    mod_zip.write_bytes(mod_zip_bytes)
    mod_sha = install.sha256_bytes(mod_zip_bytes)

    index_obj = {
        "schema": 1,
        "repo": "mw00/MayaEngine",
        "repo_id": 1407997858,
        "canonical_repo": "mw00/MayaEngine",
        "verified_repo": "mw00/MayaEngine",
        "verified_repo_id": 1407997858,
        "core": {
            "latest": "2.0.0",
            "2.0.0": {
                "url": "https://github.com/mw00/MayaEngine/releases/download/v2.0.0/maya-core-2.0.0.zip",
                "filename": "maya-core-2.0.0.zip",
                "sha256": core_sha,
                "entrypoint": f"bin/{exe_name}",
            },
        },
        "packs": {
            pack_id: {
                "latest": "2.0.0",
                "2.0.0": {
                    "url": f"https://github.com/mw00/MayaEngine/releases/download/v2.0.0/maya-pack-{pack_id}-2.0.0.zip",
                    "filename": f"maya-pack-{pack_id}-2.0.0.zip",
                    "sha256": pack_sha,
                },
            }
        },
        "modules": {
            model_id: {
                "latest": "2.0.0",
                "2.0.0": {
                    "url": f"https://github.com/mw00/MayaEngine/releases/download/v2.0.0/maya-model-{model_id}-2.0.0.zip",
                    "filename": f"maya-model-{model_id}-2.0.0.zip",
                    "sha256": mod_sha,
                },
            }
        },
    }
    signed_index = install.sign_index(index_obj, priv_bytes)
    index_file = root / "signed-index.json"
    index_file.write_text(json.dumps(signed_index), encoding="utf-8")

    bundle_zip = root / "offline-bundle.zip"
    out_buf = io.StringIO()
    with contextlib.redirect_stdout(out_buf):
        rc_b = cli.main(
            [
                "bundle",
                "--data-dir",
                str(root / "bundle-builder-data"),
                "--out",
                str(bundle_zip),
                "--index",
                str(index_file),
                "--artifacts-dir",
                str(artifacts_dir),
                "--public-key",
                pub_hex,
                "--allow-dry-run-index",
            ],
            repo_root=REPO_ROOT,
        )
    if rc_b != 0:
        raise RuntimeError(f"bundle build failed rc={rc_b}: {out_buf.getvalue()}")
    return bundle_zip, pub_hex


class TestFinding3AutomaticLaunchPreservesPendingMigration(unittest.TestCase):
    """Finding 3 (P1-2): Automatic launch loaded readiness must NOT supersede an unresolved migration plan."""

    def test_automatic_launch_keeps_failed_plan_until_missing_sibling_restored(self) -> None:
        if os.name == "nt":
            self.skipTest("case-distinct POSIX filename test applies to case-sensitive filesystems")
        with tempfile.TemporaryDirectory(prefix="maya-r7-f3-auto-") as td:
            root = Path(td)
            repo = root / "repo"
            repo.mkdir()
            fake_bin = root / "maya-core"
            fake_bin.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
            fake_bin.chmod(0o755)

            cfg_upper = repo / "maya-A.json"
            cfg_lower = repo / "maya-a.json"
            w_upper = _write_gguf(root / "models" / "Qwen4-Upper.gguf", {"general.architecture": "qwen4exp"}, pad_bytes=64)
            w_lower = _write_gguf(root / "models" / "Hy4-Lower.gguf", {"general.architecture": "hy_v4_flash"}, pad_bytes=96)
            cfg_upper.write_text(
                json.dumps({
                    "exe": "build/maya-qwen4moe",
                    "backend": "cuda",
                    "args": ["--model", str(w_upper)],
                    "installer": {"family": "qwen4moe"},
                }),
                encoding="utf-8",
            )
            cfg_lower.write_text(
                json.dumps({
                    "exe": "build/maya-hy4",
                    "backend": "cuda",
                    "args": ["--model", str(w_lower)],
                    "installer": {"family": "hy4"},
                }),
                encoding="utf-8",
            )
            if cfg_upper.stat().st_ino == cfg_lower.stat().st_ino:
                self.skipTest("temp filesystem is case-insensitive")

            paths = maya_paths.resolve_paths(data_dir=root / "v2-data")
            paths.ensure_dirs()
            marker_p = legacy_upgrade.upgrade_import_marker_path(paths)
            legacy_upgrade._write_private_json(
                marker_p,
                {
                    "schema": 2,
                    "status": "in_progress",
                    "source_root": str(repo.resolve()),
                    "repo_root": str(repo.resolve()),
                    "active_config": str(cfg_upper.resolve()),
                    "plan": [
                        {
                            "config_file": "maya-A.json",
                            "model_id": "qwen4moe",
                            "managed_config": "qwen4moe.json",
                            "library_id": "qwen4moe",
                            "file_identity": [str(w_upper.resolve())],
                        },
                        {
                            "config_file": "maya-a.json",
                            "model_id": "hy4",
                            "managed_config": "hy4.json",
                            "library_id": "hy4",
                            "file_identity": [str(w_lower.resolve())],
                        },
                    ],
                },
            )

            saved_lower_bytes = cfg_lower.read_bytes()
            cfg_lower.unlink()

            verified = launch.VerifiedInstallation(
                version="2.0.0",
                release_dir=root,
                core_binary=fake_bin,
                packs=("cuda",),
                modules=("qwen4moe", "hy4"),
                active_modules_dir=None,
                release_key="rel-200",
            )

            with mock.patch.object(launch, "verify_active_installation", return_value=verified), mock.patch.object(
                cli, "create_unified_runtime_server", side_effect=_make_ok_server_factory(paths, "qwen4moe")
            ):
                # 1. Ordinary unqualified `maya launch`: active maya-A.json loads and reaches readiness,
                #    while missing sibling maya-a.json MUST keep marker status == "failed" (NOT "superseded")!
                out1 = launch.run_launch(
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
                self.assertTrue(out1.ok, out1.error)
                marker1 = json.loads(marker_p.read_text(encoding="utf-8"))
                self.assertEqual(
                    marker1["status"],
                    "failed",
                    f"automatic launch wrongly superseded unresolved migration: {marker1}",
                )
                self.assertEqual({r["config_file"] for r in marker1["plan"]}, {"maya-A.json", "maya-a.json"})
                self.assertTrue(
                    any(f["config_file"] == "maya-a.json" and f["sub_reason"] == "missing_source" for f in marker1["failed_targets"])
                )
                self.assertIsNotNone(legacy_upgrade.read_in_progress_migration_plan(paths))
                self.assertFalse(legacy_upgrade.has_prior_v2_state(paths))

                # 1b. Also check plain legacy handoff (`maya.py` without `--config`): still keeps status == "failed"!
                orig_run_launch = launch.run_launch
                handoff_launch_calls: list[dict[str, Any]] = []

                def _run_launch_nonblock(**kw: Any) -> launch.LaunchOutcome:
                    handoff_launch_calls.append(dict(kw))
                    kw["block"] = True
                    kw["on_server_ready"] = lambda _s, _u, _l: None
                    return orig_run_launch(**kw)

                with mock.patch.object(launch, "run_launch", side_effect=_run_launch_nonblock):
                    rc_h = legacy_upgrade.run_maya_py_handoff(
                        ["--no-browser", "--no-probe", "--allow-dry-run-index", "--port", str(_free_tcp_port())],
                        repo_root=repo,
                        paths=paths,
                        block=False,
                        say_fn=lambda _m: None,
                        warn_fn=lambda _m: None,
                    )
                self.assertEqual(rc_h, 0)
                self.assertEqual(len(handoff_launch_calls), 1)
                self.assertIs(handoff_launch_calls[0].get("explicit_target_override"), False)
                marker1b = json.loads(marker_p.read_text(encoding="utf-8"))
                self.assertEqual(marker1b["status"], "failed")

                # 2. Restore missing maya-a.json and run ordinary `maya launch`: resumes and completes BOTH rows!
                cfg_lower.write_bytes(saved_lower_bytes)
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
                marker2 = json.loads(marker_p.read_text(encoding="utf-8"))
                self.assertEqual(marker2["status"], "complete")
                self.assertEqual({r["config_file"] for r in marker2["plan"]}, {"maya-A.json", "maya-a.json"})
                self.assertTrue((paths.managed_configs_dir / "qwen4moe.json").is_file())
                self.assertTrue((paths.managed_configs_dir / "hy4.json").is_file())
                self.assertIsNone(legacy_upgrade.read_in_progress_migration_plan(paths))


class TestFinding4RefusalLifetimeAcrossEntryPoints(unittest.TestCase):
    """Finding 4 (P1-1): Refusal stays active through standby/failed verify, clears on loaded explicit override,
    repaired A, or explicit setup re-selection even with identical selected_model.json bytes."""

    def test_4a_legacy_handoff_override_keeps_refusal_through_standby_and_failed_verify(self) -> None:
        with tempfile.TemporaryDirectory(prefix="maya-r7-f4a-") as td:
            root = Path(td)
            repo = root / "repo"
            repo.mkdir()
            fake_bin = root / ("maya-core.exe" if os.name == "nt" else "maya-core")
            fake_bin.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
            fake_bin.chmod(0o755)
            paths = maya_paths.resolve_paths(data_dir=root / "v2-data")
            paths.ensure_dirs()

            # 1. Empty-root refusal of missing A.
            missing_a = repo / "maya-A.json"
            sel_a = legacy_upgrade.resolve_active_legacy_selection(repo, explicit_config=missing_a)
            self.assertEqual(sel_a.status, "explicit_missing")
            imp_a = legacy_upgrade.import_legacy_repo(
                repo,
                paths,
                active_config=missing_a,
                active_selection_status=sel_a.status,
            )
            self.assertTrue(imp_a.active_config_failed)
            self.assertIsNotNone(legacy_upgrade.read_blocked_selection(paths))
            self.assertFalse((paths.config_dir / "selected_model.json").exists())

            # 2. Add valid distinct B in the same root while A remains absent.
            w_b = _write_gguf(root / "models" / "Hy4-B.gguf", {"general.architecture": "hy_v4_flash"}, pad_bytes=64)
            cfg_b = repo / "maya-B.json"
            cfg_b.write_text(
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

            # 3. `maya.py --config B` in MAYA_UPGRADE_STANDBY_ONLY=1 MUST keep A refused!
            with mock.patch.dict(os.environ, {"MAYA_UPGRADE_STANDBY_ONLY": "1"}, clear=False):
                rc_sb = legacy_upgrade.run_maya_py_handoff(
                    ["--config", str(cfg_b), "--no-browser", "--no-probe", "--allow-dry-run-index", "--port", str(_free_tcp_port())],
                    repo_root=repo,
                    paths=paths,
                    block=False,
                    say_fn=lambda _m: None,
                    warn_fn=lambda _m: None,
                )
            self.assertEqual(rc_sb, 0)
            self.assertIsNotNone(legacy_upgrade.read_blocked_selection(paths), "standby-only cleared A refusal!")
            self.assertFalse((paths.config_dir / "selected_model.json").exists())

            with mock.patch.object(launch, "verify_active_installation", return_value=verified):
                out_plain_1 = launch.run_launch(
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
            self.assertFalse(out_plain_1.ok, "plain launch succeeded after standby-only --config B!")
            self.assertIsNotNone(legacy_upgrade.read_blocked_selection(paths))

            # 4. `maya.py --config B` with failed verify_active_installation MUST ALSO keep A refused!
            with mock.patch.dict(os.environ, {"MAYA_UPGRADE_STANDBY_ONLY": "0"}, clear=False), mock.patch.object(
                launch, "verify_active_installation", side_effect=install_mgr.InstallError("corrupt runtime")
            ):
                rc_vf = legacy_upgrade.run_maya_py_handoff(
                    ["--config", str(cfg_b), "--no-browser", "--no-probe", "--allow-dry-run-index", "--port", str(_free_tcp_port())],
                    repo_root=repo,
                    paths=paths,
                    block=False,
                    say_fn=lambda _m: None,
                    warn_fn=lambda _m: None,
                )
            self.assertEqual(rc_vf, 1)
            self.assertIsNotNone(legacy_upgrade.read_blocked_selection(paths), "failed verify cleared A refusal!")
            self.assertFalse((paths.config_dir / "selected_model.json").exists())

            with mock.patch.object(launch, "verify_active_installation", return_value=verified):
                out_plain_2 = launch.run_launch(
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
            self.assertFalse(out_plain_2.ok, "plain launch succeeded after failed verify_active_installation!")
            self.assertIsNotNone(legacy_upgrade.read_blocked_selection(paths))

            # 5. `maya.py --config B` with verified loaded readiness clears A refusal and selects B!
            orig_run_launch_4a = launch.run_launch
            loaded_calls_4a: list[dict[str, Any]] = []

            def _run_launch_loaded(**kw: Any) -> launch.LaunchOutcome:
                loaded_calls_4a.append(dict(kw))
                kw["block"] = True
                kw["on_server_ready"] = lambda _s, _u, _l: None
                return orig_run_launch_4a(**kw)

            with mock.patch.dict(os.environ, {"MAYA_UPGRADE_STANDBY_ONLY": "0"}, clear=False), mock.patch.object(
                launch, "verify_active_installation", return_value=verified
            ), mock.patch.object(
                cli, "create_unified_runtime_server", side_effect=_make_ok_server_factory(paths, "hy4")
            ), mock.patch.object(
                launch, "run_launch", side_effect=_run_launch_loaded
            ):
                rc_ok = legacy_upgrade.run_maya_py_handoff(
                    ["--config", str(cfg_b), "--no-browser", "--no-probe", "--allow-dry-run-index", "--port", str(_free_tcp_port())],
                    repo_root=repo,
                    paths=paths,
                    block=False,
                    say_fn=lambda _m: None,
                    warn_fn=lambda _m: None,
                )
            self.assertEqual(rc_ok, 0)
            self.assertEqual(len(loaded_calls_4a), 1)
            self.assertIs(loaded_calls_4a[0].get("explicit_target_override"), True)
            self.assertIsNone(legacy_upgrade.read_blocked_selection(paths))
            sel_after = json.loads((paths.config_dir / "selected_model.json").read_text(encoding="utf-8"))
            self.assertEqual(sel_after["model_id"], "hy4")

            # Follow-up plain launch now uses committed B cleanly!
            with mock.patch.object(launch, "verify_active_installation", return_value=verified), mock.patch.object(
                cli, "create_unified_runtime_server", side_effect=_make_ok_server_factory(paths, "hy4")
            ):
                out_plain_ok = launch.run_launch(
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
            self.assertTrue(out_plain_ok.ok, out_plain_ok.error)

    def test_4a_repaired_a_after_standby_b_clears_refusal_and_selects_a(self) -> None:
        with tempfile.TemporaryDirectory(prefix="maya-r7-f4a-repair-") as td:
            root = Path(td)
            repo = root / "repo"
            repo.mkdir()
            fake_bin = root / ("maya-core.exe" if os.name == "nt" else "maya-core")
            fake_bin.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
            fake_bin.chmod(0o755)
            paths = maya_paths.resolve_paths(data_dir=root / "v2-data")
            paths.ensure_dirs()

            missing_a = repo / "maya-A.json"
            sel_a = legacy_upgrade.resolve_active_legacy_selection(repo, explicit_config=missing_a)
            legacy_upgrade.import_legacy_repo(repo, paths, active_config=missing_a, active_selection_status=sel_a.status)
            self.assertIsNotNone(legacy_upgrade.read_blocked_selection(paths))

            w_b = _write_gguf(root / "models" / "Hy4-B.gguf", {"general.architecture": "hy_v4_flash"}, pad_bytes=64)
            cfg_b = repo / "maya-B.json"
            cfg_b.write_text(
                json.dumps({
                    "exe": "build/maya-hy4",
                    "backend": "cuda",
                    "args": ["--model", str(w_b)],
                    "installer": {"family": "hy4"},
                }),
                encoding="utf-8",
            )
            with mock.patch.dict(os.environ, {"MAYA_UPGRADE_STANDBY_ONLY": "1"}, clear=False):
                legacy_upgrade.run_maya_py_handoff(
                    ["--config", str(cfg_b), "--no-browser", "--no-probe", "--allow-dry-run-index", "--port", str(_free_tcp_port())],
                    repo_root=repo,
                    paths=paths,
                    block=False,
                    say_fn=lambda _m: None,
                    warn_fn=lambda _m: None,
                )
            self.assertIsNotNone(legacy_upgrade.read_blocked_selection(paths))

            # Repair A on disk -> plain launch clears refusal and selects A!
            w_a = _write_gguf(root / "models" / "Qwen4-A.gguf", {"general.architecture": "qwen4exp"}, pad_bytes=64)
            missing_a.write_text(
                json.dumps({
                    "exe": "build/maya-qwen4moe",
                    "backend": "cuda",
                    "args": ["--model", str(w_a)],
                    "installer": {"family": "qwen4moe"},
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
            with mock.patch.object(launch, "verify_active_installation", return_value=verified), mock.patch.object(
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

    def test_4b_explicit_setup_reselecting_identical_bytes_b_clears_refusal(self) -> None:
        with tempfile.TemporaryDirectory(prefix="maya-r7-f4b-") as td:
            root = Path(td)
            data_dir = root / "v2-data"
            paths = maya_paths.resolve_paths(data_dir=data_dir)
            paths.ensure_dirs()

            # 1. Build a real signed offline bundle and pre-seed a usable managed config for B (hy4).
            bundle_zip, pub_hex = _build_signed_offline_bundle(root, model_id="hy4", gguf_arch="hy_v4_flash", pack_id="cuda13")
            w_b = _write_gguf(root / "models" / "Hy4-B.gguf", {"general.architecture": "hy_v4_flash"}, pad_bytes=64)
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

            # First explicit setup selecting B via `setup --from <bundle> --model hy4`.
            out1 = io.StringIO()
            with contextlib.redirect_stdout(out1):
                rc1 = cli.main(
                    [
                        "setup",
                        "--data-dir",
                        str(data_dir),
                        "--from",
                        str(bundle_zip),
                        "--model",
                        "hy4",
                        "--public-key",
                        pub_hex,
                        "--allow-dry-run-index",
                        "--no-probe",
                    ],
                    repo_root=REPO_ROOT,
                )
            self.assertEqual(rc1, 0, out1.getvalue())
            sel_file = paths.config_dir / "selected_model.json"
            self.assertTrue(sel_file.is_file())
            sel_bytes_before = sel_file.read_bytes()

            # 2. Trigger empty-root refusal of A in between (persists selected_model_sha256 of B!).
            empty_repo = root / "empty-repo"
            empty_repo.mkdir()
            missing_a = empty_repo / "maya-A.json"
            sel_a = legacy_upgrade.resolve_active_legacy_selection(empty_repo, explicit_config=missing_a)
            imp_a = legacy_upgrade.import_legacy_repo(
                empty_repo,
                paths,
                active_config=missing_a,
                active_selection_status=sel_a.status,
            )
            self.assertTrue(imp_a.active_config_failed)
            self.assertIsNotNone(legacy_upgrade.read_blocked_selection(paths))

            # 3. Second explicit `setup --from <bundle> --model hy4` re-selecting identical-bytes B!
            out2 = io.StringIO()
            with contextlib.redirect_stdout(out2):
                rc2 = cli.main(
                    [
                        "setup",
                        "--data-dir",
                        str(data_dir),
                        "--from",
                        str(bundle_zip),
                        "--model",
                        "hy4",
                        "--public-key",
                        pub_hex,
                        "--allow-dry-run-index",
                        "--no-probe",
                    ],
                    repo_root=REPO_ROOT,
                )
            self.assertEqual(rc2, 0, out2.getvalue())
            # Confirm newly written selected_model.json bytes are IDENTICAL to the prior bytes!
            self.assertEqual(sel_file.read_bytes(), sel_bytes_before)
            # Refusal MUST now be cleared even though selected_model.json bytes did not change!
            self.assertIsNone(legacy_upgrade.read_blocked_selection(paths), "explicit setup re-selection left refusal active!")
            self.assertFalse(legacy_upgrade.blocked_selection_path(paths).exists())

            # 4. Subsequent plain launch succeeds cleanly with B!
            with mock.patch.object(
                cli, "create_unified_runtime_server", side_effect=_make_ok_server_factory(paths, "hy4")
            ):
                out_launch = launch.run_launch(
                    paths=paths,
                    host="127.0.0.1",
                    port=_free_tcp_port(),
                    open_browser=False,
                    headless=True,
                    production=False,
                    probe_binary=False,
                    on_server_ready=lambda _s, _u, _l: None,
                )
            self.assertTrue(out_launch.ok, out_launch.error)


class TestFinding5ManagerRefreshPreservesRevisionReconciliation(unittest.TestCase):
    """Finding 5 (P1): Unapproved manager refresh (direct commit AND staged bootstrap) must NOT erase
    revision_reconciliation_required or overwrite the flagged baseline."""

    def test_unapproved_direct_and_staged_refresh_refuse_until_restored_or_reapproved(self) -> None:
        with tempfile.TemporaryDirectory(prefix="maya-r7-f5-") as td:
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

            # Mutate Qwen4 file size -> importer flags revision_reconciliation_required.
            _write_gguf(w_y, {"general.architecture": "qwen4exp"}, pad_bytes=512)
            altered_size = w_y.stat().st_size
            self.assertNotEqual(altered_size, orig_size)
            sha_altered = _sha256_file(w_y)

            imp_fail = legacy_upgrade.import_legacy_repo(repo, paths, active_config=cfg_y)
            self.assertTrue(imp_fail.active_config_failed)
            lib_flagged_bytes = paths.library_file.read_bytes()
            lib_flagged = json.loads(lib_flagged_bytes.decode("utf-8"))["models"]["qwen4moe"]
            self.assertTrue(lib_flagged.get("revision_reconciliation_required"))
            self.assertEqual(lib_flagged["gguf_files"][0]["size"], orig_size)
            self.assertEqual(lib_flagged["verified_revisions"], {"Qwen4-Y.gguf": sha_orig})

            # 1. Plain same-owner manager rescan (approved_revisions=None, commit=True) MUST REFUSE!
            with self.assertRaises(install_mgr.ModelImportError):
                mgr.import_model_dir(
                    y_dir,
                    model_id="qwen4moe",
                    name="Unapproved Rescan",
                    approved_revisions=None,
                    require_complete_shards=True,
                    commit=True,
                )
            self.assertEqual(paths.library_file.read_bytes(), lib_flagged_bytes)

            # 2. Unapproved staged bootstrap commit (commit=False -> commit_staged_bootstrap_state) MUST ALSO REFUSE!
            staged_unapproved = mgr.import_model_dir(
                y_dir,
                model_id="qwen4moe",
                name="Unapproved Staged",
                approved_revisions=None,
                require_complete_shards=True,
                commit=False,
            )
            with self.assertRaises(install_mgr.InstallError):
                mgr.commit_staged_bootstrap_state(
                    {
                        "library_entry": staged_unapproved,
                        "config_path": paths.managed_configs_dir / "qwen4moe.json",
                        "config_doc": {
                            "schema": 1,
                            "model_id": "qwen4moe",
                            "library_id": "qwen4moe",
                            "model_path": str(w_y.resolve()),
                            "backend": "cuda",
                            "gpus": [0],
                        },
                        "selection_path": paths.config_dir / "selected_model.json",
                        "selection_doc": {
                            "schema": 1,
                            "model_id": "qwen4moe",
                            "library_id": "qwen4moe",
                            "config_file": "qwen4moe.json",
                            "quant_id": "",
                        },
                    },
                    require_active_release=False,
                )
            self.assertEqual(paths.library_file.read_bytes(), lib_flagged_bytes)
            self.assertFalse((paths.config_dir / "selected_model.json").exists())

            # 3. Subsequent legacy retry STILL blocks because flagged baseline is intact!
            imp_retry = legacy_upgrade.import_legacy_repo(repo, paths, active_config=cfg_y)
            self.assertTrue(imp_retry.active_config_failed)

            # 4. Restoring original verified bytes -> plain unapproved rescan re-verifies byte-for-byte,
            #    clears revision_reconciliation_required, and preserves original verified_revisions!
            w_y.write_bytes(orig_bytes)
            restored_entry = mgr.import_model_dir(
                y_dir,
                model_id="qwen4moe",
                name="Restored Qwen4 Y",
                approved_revisions=None,
                require_complete_shards=True,
                commit=True,
            )
            self.assertNotIn("revision_reconciliation_required", restored_entry)
            self.assertTrue(restored_entry.get("approved_revisions_checked"))
            self.assertEqual(restored_entry.get("verified_revisions"), {"Qwen4-Y.gguf": sha_orig})
            lib_restored = json.loads(paths.library_file.read_text(encoding="utf-8"))["models"]["qwen4moe"]
            self.assertNotIn("revision_reconciliation_required", lib_restored)
            self.assertEqual(lib_restored.get("verified_revisions"), {"Qwen4-Y.gguf": sha_orig})

            # 5. Re-trigger flag with altered bytes, then verify restored bytes ALSO succeed via staged bootstrap commit!
            _write_gguf(w_y, {"general.architecture": "qwen4exp"}, pad_bytes=512)
            imp_fail_2 = legacy_upgrade.import_legacy_repo(repo, paths, active_config=cfg_y)
            self.assertTrue(imp_fail_2.active_config_failed)
            w_y.write_bytes(orig_bytes)
            staged_restored = mgr.import_model_dir(
                y_dir,
                model_id="qwen4moe",
                name="Restored Staged",
                approved_revisions=None,
                require_complete_shards=True,
                commit=False,
            )
            mgr.commit_staged_bootstrap_state(
                {"library_entry": staged_restored},
                require_active_release=False,
            )
            lib_restored_2 = json.loads(paths.library_file.read_text(encoding="utf-8"))["models"]["qwen4moe"]
            self.assertNotIn("revision_reconciliation_required", lib_restored_2)
            self.assertEqual(lib_restored_2.get("verified_revisions"), {"Qwen4-Y.gguf": sha_orig})

            # 6. Re-trigger flag with altered bytes, then pass explicit verified approved_revisions -> succeeds!
            _write_gguf(w_y, {"general.architecture": "qwen4exp"}, pad_bytes=512)
            imp_fail_3 = legacy_upgrade.import_legacy_repo(repo, paths, active_config=cfg_y)
            self.assertTrue(imp_fail_3.active_config_failed)
            reapproved_entry = mgr.import_model_dir(
                y_dir,
                model_id="qwen4moe",
                name="Reapproved Qwen4 Y",
                approved_revisions={"Qwen4-Y.gguf": [sha_altered]},
                require_complete_shards=True,
                commit=True,
            )
            self.assertNotIn("revision_reconciliation_required", reapproved_entry)
            self.assertEqual(reapproved_entry.get("verified_revisions"), {"Qwen4-Y.gguf": sha_altered})
            imp_ok = legacy_upgrade.import_legacy_repo(repo, paths, active_config=cfg_y)
            self.assertFalse(imp_ok.active_config_failed)
            marker_ok = json.loads(legacy_upgrade.upgrade_import_marker_path(paths).read_text(encoding="utf-8"))
            self.assertEqual(marker_ok["status"], "complete")


class TestFinding6AtomicTwoFileDismissal(unittest.TestCase):
    """Finding 6 (P2): dismiss_upgrade_notice holds one shared lock, pre-validates both paths,
    and restores retry_p byte-for-byte on late notice_p write errors so HTTP returns 503 with both unchanged."""

    def _start_dismiss_server(self, paths: maya_paths.MayaPaths, api_key: str) -> Tuple[Any, threading.Thread, int, Dict[str, str]]:
        port = _free_tcp_port()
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
        return srv, th, port, auth_hdrs

    def test_symlink_notice_and_late_write_error_preserve_both_files_with_503(self) -> None:
        with tempfile.TemporaryDirectory(prefix="maya-r7-f6-") as td:
            root = Path(td)
            paths = maya_paths.resolve_paths(data_dir=root / "v2-data")
            paths.ensure_dirs()

            notice_p = legacy_upgrade.upgrade_notice_path(paths)
            retry_p = legacy_upgrade.upgrade_operational_retry_path(paths)
            legacy_upgrade._record_operational_retry_warning(
                paths,
                {
                    "reason_code": "missing_weight",
                    "model_id": "hy4",
                    "config_file": "hy4.json",
                    "message": "hy4 missing weight",
                },
            )
            retry_before = retry_p.read_bytes()

            # 1. Symlink notice_p -> HTTP 503 and retry_p + symlink target BOTH untouched byte-for-byte!
            outside_notice = root / "outside-notice.json"
            outside_notice.write_text(
                json.dumps({
                    "schema": 1,
                    "from_version": "1.2.x",
                    "to_version": "2.0.0",
                    "dismissed": False,
                    "detected_retired": ["ling"],
                    "linked_models": [],
                    "missing_weight_warnings": [],
                }),
                encoding="utf-8",
            )
            outside_before = outside_notice.read_bytes()
            notice_p.symlink_to(outside_notice)

            srv, th, port, auth_hdrs = self._start_dismiss_server(paths, "test-r7-dismiss-key")
            try:
                st_sym, _, raw_sym = _http_req(port, "POST", "/api/upgrade-notice/dismiss", headers=auth_hdrs)
                self.assertEqual(st_sym, 503, raw_sym)
                body_sym = json.loads(raw_sym.decode("utf-8"))
                self.assertEqual(body_sym.get("error", {}).get("type"), "service_unavailable")
                self.assertEqual(retry_p.read_bytes(), retry_before, "retry_p mutated before symlink check!")
                self.assertEqual(outside_notice.read_bytes(), outside_before)
                self.assertTrue(notice_p.is_symlink())

                # 2. Replace symlink with regular notice_p, then inject write error on notice_p ONLY!
                notice_p.unlink()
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
                notice_before = notice_p.read_bytes()
                orig_write = legacy_upgrade._write_private_json

                def _fail_on_notice(path: Path, payload: Mapping[str, Any], **kwargs: Any) -> None:
                    if Path(path) == notice_p:
                        raise OSError("injected disk full writing notice_p")
                    orig_write(path, payload, **kwargs)

                with mock.patch.object(legacy_upgrade, "_write_private_json", side_effect=_fail_on_notice):
                    st_err, _, raw_err = _http_req(port, "POST", "/api/upgrade-notice/dismiss", headers=auth_hdrs)
                self.assertEqual(st_err, 503, raw_err)
                body_err = json.loads(raw_err.decode("utf-8"))
                self.assertEqual(body_err.get("error", {}).get("type"), "service_unavailable")
                self.assertEqual(retry_p.read_bytes(), retry_before, "retry_p was NOT restored byte-for-byte!")
                self.assertEqual(notice_p.read_bytes(), notice_before, "notice_p was NOT preserved byte-for-byte!")

                # 3. Clean dismissal acquires ONE shared lock spanning BOTH writes and returns 200!
                lock_events: list[str] = []
                orig_lock = legacy_upgrade._exclusive_install_lock
                orig_write_2 = legacy_upgrade._write_private_json

                @contextlib.contextmanager
                def _tracked_lock(lp: Path, *args: Any, **kwargs: Any):
                    lock_events.append("enter")
                    with orig_lock(lp, *args, **kwargs):
                        yield
                    lock_events.append("exit")

                def _tracked_write(path: Path, payload: Mapping[str, Any], **kwargs: Any) -> None:
                    lock_events.append(f"write:{Path(path).name}")
                    orig_write_2(path, payload, **kwargs)

                with mock.patch.object(legacy_upgrade, "_exclusive_install_lock", side_effect=_tracked_lock), mock.patch.object(
                    legacy_upgrade, "_write_private_json", side_effect=_tracked_write
                ):
                    st_ok, _, raw_ok = _http_req(port, "POST", "/api/upgrade-notice/dismiss", headers=auth_hdrs)
                self.assertEqual(st_ok, 200, raw_ok)
                self.assertEqual(
                    lock_events,
                    ["enter", "write:v2_operational_retry.json", "write:v2_upgrade_notice.json", "exit"],
                )
                self.assertTrue(json.loads(retry_p.read_text(encoding="utf-8")).get("dismissed"))
                self.assertTrue(json.loads(notice_p.read_text(encoding="utf-8")).get("dismissed"))
            finally:
                srv.shutdown()
                srv.server_close()
                th.join(timeout=3.0)


if __name__ == "__main__":
    unittest.main()
