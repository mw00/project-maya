#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Spec: docs/maya-core/spec/test-runner.md
"""Phase 5A Application Hardening Round 8 Regression Suite.

Discriminating, non-tautological verification for all 23 Round 7 re-audit findings:
  P0 (11): N09, A02, A03, A04, A06, A13, A18, A23, A30, L1 P0-02, L1 P0-05
  P1 (9):  N08, A17, A24, L1 P1-02, L1 P1-05, L1 P1-08, N10, N11, I01
  P2 (3):  A16 + L1 P2-01, A28, N12
"""

from __future__ import annotations

import base64
import datetime as dt
import hashlib
import http.client
import importlib.util
import io
import json
import os
import shutil
import struct
import subprocess
import sys
import tarfile
import tempfile
import threading
import time
import unittest
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from maya_app import cli, config_store, launch, registry  # noqa: E402
from maya_app.install import bootstrap, crypto, manager as inst_mgr, release_index as ri, repo_identity  # noqa: E402
from maya_app.resources import (  # noqa: E402
    REQUIRED_APP_PYTHON_MODULES,
    REQUIRED_MODEL_MANIFESTS,
    REQUIRED_WEB_RESOURCES,
    validate_app_zip,
)
from maya_app.serve import http_server, models_control  # noqa: E402
if __package__:
    from . import test_v2_phase5_app_hardening_r9 as _r9  # noqa: E402
else:
    _THIS_DIR = str(Path(__file__).resolve().parent)
    if _THIS_DIR not in sys.path:
        sys.path.insert(0, _THIS_DIR)
    import test_v2_phase5_app_hardening_r9 as _r9  # noqa: E402

check_legacy_retirement = _r9.check_legacy_retirement
check_version_consistency = _r9.check_version_consistency
maya_core_cutover = _r9.maya_core_cutover
maya_core_release_pack = _r9.maya_core_release_pack
_load_linux_install_module = _r9._load_linux_install_module
_load_launcher_pyw_module = _r9._load_launcher_pyw_module


VERSION = (REPO_ROOT / "VERSION").read_text(encoding="utf-8").strip()


def _make_gguf(path: Path, *, arch: str = "qwen3moe", name: str = "TestModel") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    kvs = [
        ("general.architecture", arch),
        ("general.name", name),
    ]
    buf = bytearray()
    buf += b"GGUF"
    buf += struct.pack("<IQQ", 3, 0, len(kvs))
    for k, v in kvs:
        kb = k.encode("utf-8")
        vb = v.encode("utf-8")
        buf += struct.pack("<Q", len(kb)) + kb
        buf += struct.pack("<I", 8)
        buf += struct.pack("<Q", len(vb)) + vb
    buf += b"\x00" * 64
    path.write_bytes(bytes(buf))
    return path


def _make_fitq(
    path: Path,
    *,
    arch: str = "qwen4moe",
    name: str = "TestFitq",
    payload_bytes: bytes = b"\x11" * 128,
) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    tsha = {"w": hashlib.sha256(payload_bytes).hexdigest()}
    tensors = {
        "w": {
            "dtype": "F16",
            "kind": "exact",
            "layer": -1,
            "parts": {"data": [0, len(payload_bytes)]},
            "role": "exact_misc",
            "shape": [len(payload_bytes) // 2],
        }
    }
    w_in = json.dumps({"tensor_sha256": tsha, "tensors": tensors}, separators=(",", ":"), sort_keys=True)
    doc = {
        "format": "FITQ",
        "meta": {
            "model": {"architecture": arch, "name": name},
            "names": {
                "embedding": "model.embed_tokens.weight",
                "experts": "model.layers.%d.mlp.experts",
                "head": "lm_head.weight",
                "layers": "model.layers.%d",
            },
            "partial": None,
            "signature": "0" * 64,
            "tensor_sha256": tsha,
            "weights_sha256": hashlib.sha256(w_in.encode("utf-8")).hexdigest(),
        },
        "tensors": tensors,
        "version": 1,
    }
    raw_zero = json.dumps(doc, separators=(",", ":"), sort_keys=True)
    sig = hashlib.sha256(raw_zero.encode("utf-8")).hexdigest()
    raw_signed = raw_zero.replace('"signature":"' + ("0" * 64) + '"', f'"signature":"{sig}"', 1).encode("utf-8")
    pad = (64 - ((16 + len(raw_signed)) % 64)) % 64
    meta = raw_signed + (b" " * pad)
    hdr = b"FITQ" + struct.pack("<IQ", 1, len(meta)) + meta
    path.write_bytes(hdr + payload_bytes)
    return path


def _make_safetensors(
    path: Path,
    *,
    tensors: Mapping[str, Tuple[str, Sequence[int], bytes]],
    metadata: Optional[Mapping[str, str]] = None,
    override_offsets: Optional[Mapping[str, Tuple[int, int]]] = None,
) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    header: Dict[str, Any] = {}
    if metadata is not None:
        header["__metadata__"] = dict(metadata)
    data_chunks = bytearray()
    for tname, (dtype, shape, raw_bytes) in tensors.items():
        start = len(data_chunks)
        data_chunks += raw_bytes
        end = len(data_chunks)
        if override_offsets and tname in override_offsets:
            start, end = override_offsets[tname]
        header[tname] = {
            "dtype": dtype,
            "shape": list(shape),
            "data_offsets": [start, end],
        }
    hdr_bytes = json.dumps(header).encode("utf-8")
    path.write_bytes(struct.pack("<Q", len(hdr_bytes)) + hdr_bytes + bytes(data_chunks))
    return path


def _build_valid_wheel(
    dest: Path,
    *,
    version: str = VERSION,
    ui_version: Optional[str] = None,
    wheel_version: str = "1.0",
    root_is_purelib: str = "true",
    wheel_tag: str = "py3-none-any",
    include_record_self_row: bool = True,
    corrupt_init_version: bool = False,
    extra_entries: Optional[Mapping[str, bytes]] = None,
) -> Path:
    """Create a real valid (or intentionally malformed) maya_engine wheel from the repo tree."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    dist_info = f"maya_engine-{version}.dist-info"
    entries: Dict[str, bytes] = {}
    app_src = REPO_ROOT / "maya_app"
    for p in sorted(app_src.rglob("*")):
        if not p.is_file() or "__pycache__" in p.parts or p.suffix in (".pyc", ".pyo"):
            continue
        rel = p.relative_to(REPO_ROOT).as_posix()
        raw = p.read_bytes()
        if rel == "maya_app/__init__.py":
            if corrupt_init_version:
                raw = b'__version__ = "not-a-semver!!"\n'
            else:
                raw = raw.replace(f'"{VERSION}"'.encode("utf-8"), f'"{version}"'.encode("utf-8"))
        elif rel == "maya_app/web/settings.js":
            eff_ui = ui_version if ui_version is not None else version
            raw = raw.replace(f'"v{VERSION}"'.encode("utf-8"), f'"v{eff_ui}"'.encode("utf-8"))
        entries[rel] = raw

    if extra_entries:
        for k, v in extra_entries.items():
            entries[k] = v

    entries[f"{dist_info}/METADATA"] = (
        f"Metadata-Version: 2.1\nName: maya-engine\nVersion: {version}\n"
    ).encode("utf-8")
    entries[f"{dist_info}/WHEEL"] = (
        f"Wheel-Version: {wheel_version}\n"
        "Generator: maya-r8-test\n"
        f"Root-Is-Purelib: {root_is_purelib}\n"
        f"Tag: {wheel_tag}\n"
    ).encode("utf-8")
    entries[f"{dist_info}/entry_points.txt"] = (
        "[console_scripts]\n"
        "maya = maya_app.launch:main\n"
        "maya-gui = maya_app.launch:gui_main\n"
        "[gui_scripts]\n"
        "maya-gui = maya_app.launch:gui_main\n"
    ).encode("utf-8")

    rec_lines: List[str] = []
    for rel in sorted(entries):
        raw = entries[rel]
        digest = base64.urlsafe_b64encode(hashlib.sha256(raw).digest()).rstrip(b"=").decode("ascii")
        rec_lines.append(f"{rel},sha256={digest},{len(raw)}")
    if include_record_self_row:
        rec_lines.append(f"{dist_info}/RECORD,,")
    entries[f"{dist_info}/RECORD"] = ("\n".join(rec_lines) + "\n").encode("utf-8")

    with zipfile.ZipFile(dest, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for rel in sorted(entries):
            zf.writestr(rel, entries[rel])
    return dest


def _build_linux_payload_dir(payload_dir: Path, *, version: str = VERSION) -> Path:
    """Create a realistic Linux installer payload directory with app/maya_app and install.py."""
    app_dst = payload_dir / "app" / "maya_app"
    if app_dst.exists():
        shutil.rmtree(app_dst)
    shutil.copytree(REPO_ROOT / "maya_app", app_dst, ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "*.pyo"))
    payload_dir.mkdir(parents=True, exist_ok=True)
    (payload_dir / "install.py").write_bytes((REPO_ROOT / "packaging" / "linux" / "install.py").read_bytes())
    return payload_dir


def _stage_minimal_production_release(
    root: Path,
    *,
    version: str = VERSION,
    packs: Optional[Sequence[str]] = None,
    modules: Optional[Sequence[str]] = None,
    seed: Optional[bytes] = None,
    pub: Optional[bytes] = None,
    tag: str = "",
) -> Tuple[Path, bytes, bytes, str]:
    """Stage a genuine 6-model signed production release on disk (POSIX ELF)."""
    if seed is None or pub is None:
        seed, pub = crypto.generate_ed25519_keypair(force_pure_python=True)
    plat = ri.current_platform_id()
    elf = b"\x7fELF\x02\x01\x01\x00" + b"\x00" * 56
    uniq = tag or f"{version}_{len(packs or ())}"
    src_dir = root / f"stage_src_{uniq}"
    src_dir.mkdir(parents=True, exist_ok=True)
    eng_bin = src_dir / "maya-core"
    eng_bin.write_bytes(elf + uniq.encode("utf-8"))
    eng_bin.chmod(0o755)
    pack_names = list(packs or ("cuda13",))
    pack_map: Dict[str, Path] = {}
    for pid in pack_names:
        plib = src_dir / f"maya-backend-{pid}.so"
        plib.write_bytes(elf + pid.encode("utf-8") + uniq.encode("utf-8"))
        pack_map[pid] = plib
    mod_names = list(modules or maya_core_release_pack.IN_SCOPE_MODELS)
    mod_map: Dict[str, Path] = {}
    for mid in mod_names:
        mdir = src_dir / "mods" / mid
        mdir.mkdir(parents=True, exist_ok=True)
        cat_entry = next(m for m in ri.PRODUCTION_CATALOGUE_DOC["models"] if m["id"] == mid)
        mdoc = json.loads((REPO_ROOT / "models" / mid / "manifest.json").read_text(encoding="utf-8"))
        mdoc["module_version"] = cat_entry["module_version"]
        mdoc["formats"] = list(cat_entry["formats"])
        mdoc["gguf_architecture"] = list(cat_entry["gguf_architecture"])
        mdoc["hf_model_types"] = list(cat_entry["hf_model_types"])
        mdoc["build_id"] = f"{version}-{uniq}-{mid}"
        (mdir / "manifest.json").write_text(json.dumps(mdoc), encoding="utf-8")
        mlib = mdir / f"maya-model-{mid}.so"
        mlib.write_bytes(elf + mid.encode("utf-8") + uniq.encode("utf-8"))
        mod_map[mid] = mdir

    app_src_dir: Optional[Path] = None
    enforce_vc = True
    if version != VERSION:
        app_src_dir = root / f"app_wheel_{uniq}"
        _build_valid_wheel(app_src_dir / f"maya_engine-{version}-py3-none-any.whl", version=version)
        enforce_vc = False

    out_dir = root / f"staged_out_{uniq}"
    good_ver_proc = subprocess.CompletedProcess([str(eng_bin), "--version"], 0, f"maya-core {version}\n", "")
    with (
        mock.patch.dict(repo_identity.PINNED_RELEASE_PUBLIC_KEYS, {"maya-v2-release-2026": pub.hex()}, clear=False),
        mock.patch("tools.check_version_consistency.subprocess.run", return_value=good_ver_proc),
    ):
        maya_core_release_pack.stage_production_release(
            out_dir=out_dir,
            engine_bin=eng_bin,
            version=version,
            platform_id=plat,
            base_url=f"https://github.com/mw00/MayaEngine/releases/download/v{version}",
            signing_seed=seed,
            packs=pack_map,
            modules=mod_map,
            app_dir=app_src_dir,
            repo_root=REPO_ROOT,
            ed25519_backend="pure",
            enforce_version_consistency=enforce_vc,
        )
    return out_dir, seed, pub, plat


def _create_signed_offline_bundle(
    stage_dir: Path,
    bundle_zip: Path,
    *,
    pub: bytes,
    version: str = VERSION,
    pack_ids: Sequence[str],
    module_ids: Sequence[str],
) -> Path:
    """Create a real offline release-bundle.zip via InstallManager.create_bundle."""
    idx_doc = json.loads((stage_dir / "index.json").read_text(encoding="utf-8"))
    mgr = inst_mgr.InstallManager(bundle_zip.parent / "_bundle_tmp", public_key=pub, production=True)
    return mgr.create_bundle(
        bundle_zip,
        idx_doc,
        stage_dir,
        public_key=pub,
        core_versions=[version],
        pack_versions={pid: [version] for pid in pack_ids},
        module_versions={mid: [version] for mid in module_ids},
        include_app=True,
    )


class TestPhase5AppHardeningR8(unittest.TestCase):
    def setUp(self) -> None:
        for patcher in (
            mock.patch.object(inst_mgr.InstallManager, "_detect_gpu_vendors", return_value={"cuda", "hip"}),
            mock.patch.object(inst_mgr.InstallManager, "_detect_cuda_pack", return_value="cuda13"),
            mock.patch.object(inst_mgr.InstallManager, "_linux_rocm_available", return_value=True),
        ):
            patcher.start()
            self.addCleanup(patcher.stop)
    """All 23 Round 8 closures."""

    # ------------------------------------------------------------------
    # 1. P0 N09: Linux purge lock inode stability + fstat/lstat reverify
    # ------------------------------------------------------------------

    def test_p0_n09_linux_purge_lock_inode_stability_and_reverify(self) -> None:
        if os.name == "nt":
            self.skipTest("POSIX flock inode test")
        import fcntl

        linux_install = _load_linux_install_module()
        with tempfile.TemporaryDirectory(prefix="maya-r8-n09-") as td:
            root = Path(td)
            payload_dir = _build_linux_payload_dir(root / "payload")
            prefix = root / "prefix"
            data_dir = prefix  # co-located data root authorized by _allowed_purge_data_roots
            bin_dir = root / "bin"
            desktop_dir = root / "apps"
            linux_install.install_maya_linux(
                payload_dir=payload_dir,
                prefix=prefix,
                data_dir=data_dir,
                bin_dir=bin_dir,
                desktop_dir=desktop_dir,
                probe_binary=False,
            )
            lock_path = inst_mgr.shared_install_lock_path(data_dir)
            (data_dir / "active_release.json").write_text("{}", encoding="utf-8")
            (data_dir / "releases").mkdir(exist_ok=True)
            (data_dir / "releases" / "dummy.txt").write_text("x", encoding="utf-8")

            with inst_mgr._exclusive_install_lock(lock_path):
                initial_ino = (lock_path.stat().st_dev, lock_path.stat().st_ino)

            # Concurrent uninstall+purge + queued opener + subsequent opener sharing ONE lock inode!
            events: List[Tuple[str, Tuple[int, int]]] = []
            purge_entered = threading.Event()
            release_purge = threading.Event()
            orig_fsync = linux_install._fsync_dir

            def _slow_fsync(d: Path, *args: Any, **kwargs: Any) -> Any:
                if d.resolve() == data_dir.resolve() and not purge_entered.is_set():
                    st_p = lock_path.stat()
                    events.append(("purge_lock_held", (st_p.st_dev, st_p.st_ino)))
                    purge_entered.set()
                    release_purge.wait(timeout=5.0)
                return orig_fsync(d, *args, **kwargs)

            def _run_purge() -> None:
                with mock.patch.object(linux_install, "_fsync_dir", side_effect=_slow_fsync):
                    linux_install.uninstall_maya_linux(prefix=prefix, purge_user_data=True)

            def _run_queued_opener() -> None:
                self.assertTrue(purge_entered.wait(timeout=5.0))
                with inst_mgr._exclusive_install_lock(lock_path):
                    st = lock_path.stat()
                    events.append(("queued_opener", (st.st_dev, st.st_ino)))

            t_purge = threading.Thread(target=_run_purge)
            t_open = threading.Thread(target=_run_queued_opener)
            t_purge.start()
            t_open.start()
            self.assertTrue(purge_entered.wait(timeout=5.0))
            time.sleep(0.15)
            self.assertEqual([e[0] for e in events], ["purge_lock_held"], "N09: queued opener must stay blocked while purge holds .install.lock")
            release_purge.set()
            t_purge.join(timeout=10.0)
            t_open.join(timeout=10.0)

            with inst_mgr._exclusive_install_lock(lock_path):
                st_sub = lock_path.stat()
                events.append(("subsequent_opener", (st_sub.st_dev, st_sub.st_ino)))

            self.assertTrue(lock_path.exists(), "N09: .install.lock must NEVER be unlinked during purge")
            self.assertFalse((data_dir / "active_release.json").exists())
            self.assertEqual([e[0] for e in events], ["purge_lock_held", "queued_opener", "subsequent_opener"])
            for label, dev_ino in events:
                self.assertEqual(dev_ino, initial_ino, f"N09: {label} observed split lock inode!")

            # Verify fstat(fd) vs lstat(path) inode-reverify retry loop when external actor swaps lock path
            real_flock = fcntl.flock
            swapped = {"done": False, "attempts": 0}

            def _swap_on_first_flock(fd: int, op: int) -> None:
                real_flock(fd, op)
                if op == fcntl.LOCK_EX:
                    swapped["attempts"] += 1
                    if not swapped["done"]:
                        swapped["done"] = True
                        lock_path.unlink()
                        lock_path.write_bytes(b"")

            with mock.patch("fcntl.flock", side_effect=_swap_on_first_flock):
                with inst_mgr._exclusive_install_lock(lock_path):
                    live_st = lock_path.stat()
                    self.assertGreaterEqual(swapped["attempts"], 2, "N09: must detect inode split and retry flock")
                    self.assertNotEqual((live_st.st_dev, live_st.st_ino), initial_ino)

            # Static alignment check on Windows uninstall.ps1
            win_uninst = (REPO_ROOT / "packaging" / "windows" / "uninstall.ps1").read_text(encoding="utf-8")
            self.assertIn("FileShare]::ReadWrite", win_uninst)
            self.assertIn(".Lock(0, 1)", win_uninst)
            self.assertIn('".install.lock"', win_uninst)

    # ------------------------------------------------------------------
    # 2. P0 A02: Quarantine restore private temp, atomic publish & uncertain state
    # ------------------------------------------------------------------

    def test_p0_a02_restore_private_sibling_temp_atomic_publish_and_uncertainty(self) -> None:
        if os.name == "nt":
            self.skipTest("POSIX dir_fd / hard-link rollback test")

        class _DummyEng:
            is_running = False
            max_context = 4096
            parallel = 1
            info: Dict[str, Any] = {}
            cmd: Tuple[str, ...] = ()
            env: Dict[str, str] = {}
            def health(self) -> Dict[str, Any]:
                return {"running": False, "status": "stopped", "max_context": 4096, "parallel": 1}
            def close(self) -> None:
                pass

        def _run_delete_rollback(
            case_root: Path,
            *,
            fail_fsync_during_restore: bool = False,
            force_exdev_copy: bool = False,
        ) -> Tuple[int, Dict[str, Any], Path, Path, bool]:
            models_dir = case_root / "models"
            data_dir = case_root / "data"
            cfg_dir = case_root / "configs"
            models_dir.mkdir(parents=True)
            data_dir.mkdir(parents=True)
            cfg_dir.mkdir(parents=True)
            mfile1 = _make_gguf(models_dir / "A02-00001-of-00002.gguf", arch="qwen3moe", name="A02Model")
            mfile2 = _make_gguf(models_dir / "A02-00002-of-00002.gguf", arch="qwen3moe", name="A02Model")
            cfg_p = cfg_dir / "maya-qwen4moe.json"
            config_store.save_config(
                cfg_p,
                {"model_id": "qwen4moe", "model_path": str(mfile1), "backend": "cuda", "gpus": [0]},
                strict_scope=True,
            )

            srv = http_server.create_server(
                _DummyEng(),  # type: ignore[arg-type]
                host="127.0.0.1",
                port=0,
                data_dir=data_dir,
                configs_dir=cfg_dir,
                models_dir=models_dir,
                lazy_load=True,
                require_control_session=False,
                enable_web_ui=False,
            )
            th = threading.Thread(target=srv.serve_forever, daemon=True)
            th.start()
            try:
                port = srv.server_address[1]
                # Force os.rename on shard 2 to fail AFTER config & shard 1 are quarantined, triggering _restore_all()!
                real_rename = os.rename
                real_link = os.link
                real_fsync = os.fsync
                restore_phase = {"active": False, "seen_tmp_link": False}
                exdev = OSError(18, "Invalid cross-device link")
                exdev.errno = 18

                def _fail_shard2_rename(src: Any, dst: Any, **kw: Any) -> Any:
                    if mfile2.name in str(src):
                        restore_phase["active"] = True
                        raise OSError("simulated shard-2 quarantine failure")
                    return real_rename(src, dst, **kw)

                def _custom_link(src: Any, dst: Any, **kw: Any) -> Any:
                    if restore_phase["active"] and force_exdev_copy:
                        if ".maya-restore-" in str(src):
                            restore_phase["seen_tmp_link"] = True
                            return real_link(src, dst, **kw)
                        raise exdev
                    return real_link(src, dst, **kw)

                def _custom_fsync(fd: int) -> None:
                    if restore_phase["active"] and fail_fsync_during_restore:
                        # For copy-route final-check test, fail fsync AFTER os.link(tmp -> orig) published!
                        if (not force_exdev_copy) or restore_phase["seen_tmp_link"]:
                            raise OSError("simulated parent dir fsync failure during restore")
                    real_fsync(fd)

                with (
                    mock.patch("os.rename", side_effect=_fail_shard2_rename),
                    mock.patch("os.link", side_effect=_custom_link),
                    mock.patch("os.fsync", side_effect=_custom_fsync),
                ):
                    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10.0)
                    try:
                        raw = json.dumps({"file": cfg_p.name, "files": True}).encode("utf-8")
                        conn.request(
                            "POST",
                            "/api/models/delete",
                            body=raw,
                            headers={"Content-Type": "application/json"},
                        )
                        resp = conn.getresponse()
                        status = resp.status
                        body = json.loads(resp.read().decode("utf-8"))
                    finally:
                        conn.close()
                return status, body, mfile1, case_root, restore_phase["seen_tmp_link"]
            finally:
                srv.shutdown()
                srv.server_close()
                th.join(timeout=3.0)

        with tempfile.TemporaryDirectory(prefix="maya-r8-a02-") as td:
            root = Path(td)

            # Case 1: Cross-device copy fallback uses private sibling .maya-restore-*.tmp, verifies checksum,
            # publishes via no-replace os.link, retires quarantine ONLY after verification, leaves zero tmp!
            st1, body1, mf1, croot1, seen_tmp1 = _run_delete_rollback(
                root / "case_copy_ok",
                force_exdev_copy=True,
            )
            self.assertEqual(st1, 500, body1)
            self.assertTrue(seen_tmp1, "A02: copy fallback must publish from private sibling .maya-restore-*.tmp via os.link")
            self.assertTrue(mf1.is_file(), "A02: model file restored cleanly")
            self.assertEqual(list(mf1.parent.glob(".maya-restore-*.tmp")), [])
            self.assertEqual(list(croot1.rglob(".maya-del-q-*")), [])

            # Case 2: Failed final check on hard-link route (parent dir fsync fails AFTER link) ->
            # preserves quarantine source, NEVER unlinks destination, records destination_role='uncertain'!
            st2, body2, mf2, croot2, _ = _run_delete_rollback(
                root / "case_hl_uncertain",
                fail_fsync_during_restore=True,
            )
            self.assertEqual(st2, 500, body2)
            self.assertTrue(mf2.is_file(), "A02: destination must NOT be unlinked by name after publish")
            q_dirs2 = list(croot2.rglob(".maya-del-q-*"))
            self.assertTrue(q_dirs2, "A02: quarantine dir MUST be preserved on failed final check")
            rec2 = json.loads((q_dirs2[0] / "RECOVERY.json").read_text(encoding="utf-8"))
            roles2 = [u["destination_role"] for u in rec2["unresolved"]]
            self.assertIn("uncertain", roles2, f"A02: expected 'uncertain' role on failed final check, got {rec2}")
            self.assertNotIn("preexisting_occupant", roles2)

            # Case 3: Failed final check on copy route -> cleans up ONLY private temp, preserves quarantine, records 'uncertain'!
            st3, body3, mf3, croot3, seen_tmp3 = _run_delete_rollback(
                root / "case_copy_uncertain",
                force_exdev_copy=True,
                fail_fsync_during_restore=True,
            )
            self.assertEqual(st3, 500, body3)
            self.assertTrue(seen_tmp3)
            self.assertEqual(list(mf3.parent.glob(".maya-restore-*.tmp")), [], "A02: private temp must be cleaned")
            q_dirs3 = list(croot3.rglob(".maya-del-q-*"))
            self.assertTrue(q_dirs3, "A02: quarantine dir MUST be preserved on copy-route failed final check")
            rec3 = json.loads((q_dirs3[0] / "RECOVERY.json").read_text(encoding="utf-8"))
            self.assertIn("uncertain", [u["destination_role"] for u in rec3["unresolved"]])

    # ------------------------------------------------------------------
    # 3. P0 A03: Windows shortcut temp staging, durable undo & uncertain missing
    # ------------------------------------------------------------------

    def test_p0_a03_windows_shortcut_temp_durable_undo_and_uncertain_missing(self) -> None:
        ps1 = (REPO_ROOT / "packaging" / "windows" / "install-per-user.ps1").read_text(encoding="utf-8")
        idx_tmp = ps1.find(".MayaEngine.tmp.")
        idx_save = ps1.find("Save-ShortcutUndoLedger -Entries $ShortcutUndoEntries")
        idx_move = ps1.find("[System.IO.File]::Move($tmpScPath, $liveScPath)")
        self.assertGreater(idx_tmp, 0)
        self.assertGreater(idx_save, idx_tmp, "A03: undo entry must be saved after temp .lnk creation")
        self.assertGreater(idx_move, idx_save, "A03: durable undo entry must be written BEFORE promoting temp .lnk")
        self.assertIn("is missing during rollback (uncertain state)", ps1)
        self.assertIn("is unreadable during rollback (uncertain state)", ps1)

    # ------------------------------------------------------------------
    # 4. P0 A04: Prepared receipt before pointer + schema:2 pub_id + independent helper
    # ------------------------------------------------------------------

    def test_p0_a04_prepared_receipt_before_pointer_and_independent_rollback_helper(self) -> None:
        if os.name == "nt":
            self.skipTest("POSIX ELF staging test")
        with tempfile.TemporaryDirectory(prefix="maya-r8-a04-") as td:
            root = Path(td)
            stage_v1, seed, pub, _plat = _stage_minimal_production_release(root, version=VERSION, tag="v1")
            stage_v2, _, _, _ = _stage_minimal_production_release(root, version=VERSION, seed=seed, pub=pub, tag="v2")
            b1 = _create_signed_offline_bundle(
                stage_v1, root / "b1.zip", pub=pub, version=VERSION, pack_ids=["cuda13"], module_ids=list(maya_core_release_pack.IN_SCOPE_MODELS)
            )
            b2 = _create_signed_offline_bundle(
                stage_v2, root / "b2.zip", pub=pub, version=VERSION, pack_ids=["cuda13"], module_ids=list(maya_core_release_pack.IN_SCOPE_MODELS)
            )
            data_dir = root / "data"
            with mock.patch.dict(repo_identity.PINNED_RELEASE_PUBLIC_KEYS, {"maya-v2-release-2026": pub.hex()}, clear=False):
                mgr = inst_mgr.InstallManager(data_dir, public_key=pub, production=True)
                res1 = mgr.install_from_bundle(b1, probe_binary=False)
                self.assertEqual(res1.release_version, VERSION)
                v1_rkey = mgr.get_active_release()["release_key"]

                # Intercept right before active_release.json replacement during v2 install (empty bs_plan!):
                # BOTH prepared receipt (schema:2, status:"prepared", publication_id) AND .pending_commit.json MUST exist!
                receipt_path = root / "backup" / "activation_receipt.json"
                observed_prepared: Dict[str, Any] = {}
                real_atomic_write_bytes = inst_mgr.atomic_write_bytes

                def _spy_atomic_write_bytes(p: Path, payload: bytes, **kwargs: Any) -> Any:
                    if Path(p) == mgr.active_release_path and receipt_path.is_file():
                        observed_prepared["receipt"] = json.loads(receipt_path.read_text(encoding="utf-8"))
                        observed_prepared["pending_exists"] = mgr.pending_commit_path.is_file()
                    return real_atomic_write_bytes(p, payload, **kwargs)

                with mock.patch.object(inst_mgr, "atomic_write_bytes", side_effect=_spy_atomic_write_bytes):
                    res2 = mgr.install_from_bundle(b2, probe_binary=False, activation_receipt_path=receipt_path)
                self.assertEqual(res2.release_version, VERSION)
                v2_rkey = mgr.get_active_release()["release_key"]
                self.assertNotEqual(v2_rkey, v1_rkey)
                self.assertIn("receipt", observed_prepared, "A04: prepared receipt MUST exist BEFORE active_release.json write")
                self.assertEqual(observed_prepared["receipt"]["schema"], 2)
                self.assertEqual(observed_prepared["receipt"]["status"], "prepared")
                self.assertTrue(observed_prepared["receipt"]["publication_id"])
                self.assertTrue(observed_prepared["pending_exists"], "A04: .pending_commit.json must be written even when bs_plan is empty")

                committed_rec = json.loads(receipt_path.read_text(encoding="utf-8"))
                self.assertEqual(committed_rec["status"], "committed")
                self.assertEqual(committed_rec["publication_id"], observed_prepared["receipt"]["publication_id"])

                # Schema:2 receipt MUST require BOTH publication_id and published_digest!
                # Tampered publication_id with SAME digest is an inconsistent identity -> refuses overwrite AND refuses cleanup!
                bad_pub_rec = dict(committed_rec)
                bad_pub_rec["publication_id"] = "wrong-pub-id"
                rb_mismatch = mgr.rollback_activation_receipt(bad_pub_rec)
                self.assertFalse(rb_mismatch["classified"])
                self.assertFalse(rb_mismatch["restored"])
                self.assertFalse(rb_mismatch["cleanup_authorized"])
                self.assertEqual(rb_mismatch["action"], "inconsistent_publication_identity")
                self.assertEqual(mgr.get_active_release()["release_key"], v2_rkey)

                # Genuine distinct successor (different publication_id AND different published_digest) -> skipped_newer_generation!
                older_pub_rec = dict(committed_rec)
                older_pub_rec["publication_id"] = "distinct-older-pub-id"
                older_pub_rec["published_digest"] = "0" * 64
                rb_newer = mgr.rollback_activation_receipt(older_pub_rec)
                self.assertTrue(rb_newer["classified"])
                self.assertFalse(rb_newer["restored"])
                self.assertTrue(rb_newer["cleanup_authorized"])
                self.assertEqual(rb_newer["action"], "skipped_newer_generation")
                self.assertEqual(mgr.get_active_release()["release_key"], v2_rkey)

                # Missing publication_id on schema:2 receipt raises RollbackError!
                missing_pub_rec = dict(committed_rec)
                missing_pub_rec.pop("publication_id")
                with self.assertRaises(inst_mgr.RollbackError):
                    mgr.rollback_activation_receipt(missing_pub_rec)

                # Explicit legacy schema:1 digest-only rollback still works cleanly!
                legacy_rec = {
                    "schema": 1,
                    "published_digest": committed_rec["published_digest"],
                    "had_predecessor": True,
                    "predecessor_bytes_b64": committed_rec["predecessor_bytes_b64"],
                    "predecessor_sha256": committed_rec["predecessor_sha256"],
                }
                rb_leg = mgr.rollback_activation_receipt(legacy_rec)
                self.assertTrue(rb_leg["classified"])
                self.assertTrue(rb_leg["restored"])
                self.assertTrue(rb_leg["legacy_digest_only"])
                self.assertEqual(mgr.get_active_release()["release_key"], v1_rkey)

                # Re-install v2 and verify schema:2 rollback with both publication_id & published_digest
                res2b = mgr.install_from_bundle(b2, probe_binary=False, activation_receipt_path=receipt_path)
                self.assertEqual(res2b.release_version, VERSION)
                rec2b = json.loads(receipt_path.read_text(encoding="utf-8"))
                rb_v2 = mgr.rollback_activation_receipt(rec2b)
                self.assertTrue(rb_v2["classified"])
                self.assertTrue(rb_v2["restored"])
                self.assertFalse(rb_v2["legacy_digest_only"])
                self.assertEqual(mgr.get_active_release()["release_key"], v1_rkey)

            # Linux installer A04: independent .rollback_helper_app + isolated subprocess execution +
            # activation_rollback_pending set BEFORE rollback
            inst_src = (REPO_ROOT / "packaging" / "linux" / "install.py").read_text(encoding="utf-8")
            self.assertIn(".rollback_helper_app", inst_src)
            idx_pend = inst_src.find("activation_rollback_pending = True")
            idx_call = inst_src.find("rb_outcome = _run_isolated_activation_rollback")
            self.assertGreater(idx_pend, 0)
            self.assertGreater(idx_call, idx_pend, "A04: activation_rollback_pending must be marked BEFORE invoking rollback")
            self.assertIn('rb_outcome.get("classified") is True', inst_src)

    # ------------------------------------------------------------------
    # 5. P0 A06: Combined commit undo direction, parent dir fsync on retry & reopen recovery
    # ------------------------------------------------------------------

    def test_p0_a06_combined_commit_undo_direction_dir_sync_and_reopen_recovery(self) -> None:
        with tempfile.TemporaryDirectory(prefix="maya-r8-a06-") as td:
            root = Path(td)
            data_dir = root / "data"
            data_dir.mkdir(parents=True)
            cfg_dir = data_dir / "config"
            cfg_dir.mkdir(parents=True)
            active_p = data_dir / "active_release.json"
            target_p = cfg_dir / "model.json"
            prev_active = b'{"version":"2.0.0","release_key":"k1"}\n'
            new_active = b'{"version":"2.0.1","release_key":"k2"}\n'
            prev_target = b'{"model":"old"}\n'
            new_target = b'{"model":"new"}\n'
            active_p.write_bytes(new_active)
            target_p.write_bytes(prev_target)

            # Simulate failed pointer undo + already-restored target in a REAL phase="rollback" journal!
            mgr_a06 = inst_mgr.InstallManager(data_dir)
            j_commit = mgr_a06._write_pending_commit_journal_locked(
                targets=[(target_p, prev_target, hashlib.sha256(new_target).hexdigest())],
                active_prev_bytes=prev_active,
                active_expected_sha=hashlib.sha256(new_active).hexdigest(),
                phase="commit",
            )
            self.assertTrue(mgr_a06._mark_pending_commit_rollback_locked(j_commit, replaced_paths=[str(target_p)]))
            pc_path = mgr_a06.pending_commit_path
            saved_rollback_journal = pc_path.read_bytes()

            # Attempt 1: _fsync_dir fails on cfg_dir EVEN THOUGH target_p bytes are already prev_target!
            synced_dirs: List[Path] = []

            def _fail_cfg_fsync(d: Path) -> None:
                synced_dirs.append(d)
                if d.resolve() == cfg_dir.resolve():
                    raise OSError("simulated dir sync failure on already-restored target parent")

            with mock.patch.object(inst_mgr, "_fsync_dir", side_effect=_fail_cfg_fsync):
                with self.assertRaises(inst_mgr.InstallError):
                    inst_mgr.reconcile_pending_commit_under_lock(data_dir)
            self.assertTrue(pc_path.is_file(), "A06: journal must stay until ALL affected parent dirs fsync")
            self.assertIn(cfg_dir.resolve(), [d.resolve() for d in synced_dirs])

            # Attempt 2: _fsync_dir succeeds -> resolves cleanly back to predecessor, syncs all parents, clears journal!
            synced_dirs.clear()
            with mock.patch.object(inst_mgr, "_fsync_dir", side_effect=lambda d: synced_dirs.append(d)):
                inst_mgr.reconcile_pending_commit_under_lock(data_dir)
            self.assertEqual(active_p.read_bytes(), prev_active)
            self.assertEqual(target_p.read_bytes(), prev_target)
            self.assertFalse(pc_path.exists(), "A06: journal cleared after all parent dirs synced")
            synced_res = {d.resolve() for d in synced_dirs}
            self.assertIn(data_dir.resolve(), synced_res)
            self.assertIn(cfg_dir.resolve(), synced_res)

            # Unrelated newer generation in target_p MUST NOT be clobbered on rollback (fails closed & keeps target untouched)!
            unrelated_bytes = b'{"model":"user-edited-unrelated"}\n'
            target_p.write_bytes(unrelated_bytes)
            active_p.write_bytes(new_active)
            pc_path.write_bytes(saved_rollback_journal)
            with self.assertRaises(inst_mgr.InstallError):
                inst_mgr.reconcile_pending_commit_under_lock(data_dir)
            self.assertEqual(target_p.read_bytes(), unrelated_bytes, "A06: unrelated generation must stay untouched")

    # ------------------------------------------------------------------
    # 6. P0 A13: Real payload evidence, shard map with inline meta & FITQ stub
    # ------------------------------------------------------------------

    def test_p0_a13_real_payload_evidence_shard_map_with_inline_meta_and_fitq_stub(self) -> None:
        with tempfile.TemporaryDirectory(prefix="maya-r8-a13-") as td:
            root = Path(td)
            mgr = inst_mgr.InstallManager(root / "data_a13")

            # 1) Safetensors: positive shape [4, 4] with 0-byte span [0, 0] -> REJECTED!
            st_zero = _make_safetensors(
                root / "zero_span" / "model.safetensors",
                tensors={"blk.0.weight": ("F16", [4, 4], b"")},
                metadata={"architecture": "qwen3_moe"},
                override_offsets={"blk.0.weight": (0, 0)},
            )
            self.assertIsNone(registry.inspect_safetensors_files_identity([st_zero]))
            with self.assertRaises(inst_mgr.ModelImportError):
                mgr.import_model_dir(st_zero.parent)

            # 2) Safetensors: dtype width * shape != byte span (F16 * [4,4] = 32 bytes, give 16) -> REJECTED!
            st_bad_span = _make_safetensors(
                root / "bad_span" / "model.safetensors",
                tensors={"blk.0.weight": ("F16", [4, 4], b"\x00" * 16)},
                metadata={"architecture": "qwen3_moe"},
            )
            self.assertIsNone(registry.inspect_safetensors_files_identity([st_bad_span]))
            with self.assertRaises(inst_mgr.ModelImportError):
                mgr.import_model_dir(st_bad_span.parent)

            # 3) Safetensors: valid payload + inline __metadata__ PLUS shard map missing shard 2 -> REJECTED!
            sh_dir = root / "shard_inline"
            sh1 = _make_safetensors(
                sh_dir / "model-00001-of-00002.safetensors",
                tensors={"blk.0.weight": ("F16", [4, 4], b"\x01" * 32)},
                metadata={"architecture": "qwen3_moe"},
            )
            (sh_dir / "model.safetensors.index.json").write_text(
                json.dumps({
                    "weight_map": {
                        "blk.0.weight": "model-00001-of-00002.safetensors",
                        "blk.1.weight": "model-00002-of-00002.safetensors",
                    }
                }),
                encoding="utf-8",
            )
            self.assertIsNone(registry.inspect_safetensors_files_identity([sh1]))
            with self.assertRaises(inst_mgr.ModelImportError):
                mgr.import_model_dir(sh_dir)

            # 4) Bare 4-byte FITQ stub -> REJECTED!
            bad_fitq = root / "bare_fitq" / "stub.fitq"
            bad_fitq.parent.mkdir(parents=True)
            bad_fitq.write_bytes(b"FITQ")
            self.assertIsNone(registry.inspect_fitq_files_identity([bad_fitq]))
            with self.assertRaises(inst_mgr.ModelImportError):
                mgr.import_model_dir(bad_fitq.parent)

            # 5) Valid FITQ with real header + payload -> ACCEPTED!
            good_fitq = _make_fitq(root / "good_fitq" / "model.fitq", arch="qwen3moe")
            fitq_id = registry.inspect_fitq_files_identity([good_fitq])
            self.assertIsNotNone(fitq_id)
            assert fitq_id is not None
            self.assertEqual(registry.validate_model_variant(metadata=fitq_id, require_positive_evidence=True), "qwen4moe")

            # 6) Valid safetensors with exact dtype*shape byte span -> ACCEPTED!
            good_st = _make_safetensors(
                root / "good_st" / "model.safetensors",
                tensors={"blk.0.weight": ("F16", [4, 4], b"\x02" * 32)},
                metadata={"architecture": "qwen3moe"},
            )
            st_id = registry.inspect_safetensors_files_identity([good_st])
            self.assertIsNotNone(st_id)
            assert st_id is not None
            self.assertEqual(registry.validate_model_variant(metadata=st_id, require_positive_evidence=True), "qwen4moe")

    # ------------------------------------------------------------------
    # 7. P0 A18: CLI --data-dir (both forms) beats env & default BEFORE app selection
    # ------------------------------------------------------------------

    def test_p0_a18_cli_data_dir_both_forms_override_env_and_default_opposite_validity(self) -> None:
        if os.name == "nt":
            self.skipTest("POSIX shim test")
        linux_install = _load_linux_install_module()
        launcher_pyw = _load_launcher_pyw_module()

        with tempfile.TemporaryDirectory(prefix="maya-r8-a18-") as td:
            root = Path(td)
            stage_dir, _seed, pub, _plat = _stage_minimal_production_release(root, version=VERSION, tag="a18")
            b_ok = _create_signed_offline_bundle(
                stage_dir, root / "a18.zip", pub=pub, version=VERSION, pack_ids=["cuda13"], module_ids=list(maya_core_release_pack.IN_SCOPE_MODELS)
            )
            # Create TWO data roots with OPPOSITE validity!
            good_root = root / "good_data"
            bad_root = root / "bad_data"
            with mock.patch.dict(repo_identity.PINNED_RELEASE_PUBLIC_KEYS, {"maya-v2-release-2026": pub.hex()}, clear=False):
                mgr_good = inst_mgr.InstallManager(good_root, public_key=pub, production=True)
                res_g = mgr_good.install_from_bundle(b_ok, probe_binary=False)
                self.assertEqual(res_g.release_version, VERSION)
            bad_root.mkdir(parents=True)
            (bad_root / "active_release.json").write_text("{corrupt-json", encoding="utf-8")

            # Use a temporary overlay copy of maya_app with our test pubkey pinned so the shim verifies good_root genuinely!
            shim_app = root / "shim_app"
            shutil.copytree(REPO_ROOT / "maya_app", shim_app / "maya_app", ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
            ri_file = shim_app / "maya_app" / "install" / "repo_identity.py"
            ri_src = ri_file.read_text(encoding="utf-8")
            ri_file.write_text(
                ri_src + f'\nPINNED_RELEASE_PUBLIC_KEYS["maya-v2-release-2026"] = "{pub.hex()}"\n',
                encoding="utf-8",
            )
            # Active release check runs from shim_app using its pinned test key.
            shim = root / "bin" / "maya"
            shim.parent.mkdir(parents=True)
            shim.write_text(
                linux_install._render_shim(
                    app_dir=shim_app,
                    data_dir=bad_root,
                    python_exe=sys.executable,
                    entry="main",
                ),
                encoding="utf-8",
            )
            shim.chmod(0o755)

            # Case 1: env & default BOTH point to broken bad_root; explicit --data-dir good_root & --data-dir=good_root SUCCEED!
            env_bad = dict(os.environ)
            env_bad["MAYA_DATA_DIR"] = str(bad_root)
            for args in (
                ["paths", "--data-dir", str(good_root)],
                ["paths", f"--data-dir={good_root}"],
            ):
                proc = subprocess.run([str(shim)] + args, env=env_bad, capture_output=True, text=True, timeout=15)
                self.assertEqual(proc.returncode, 0, f"A18: {args} must succeed on valid explicit root: {proc.stderr}")
                self.assertIn(str(good_root.resolve()), proc.stdout)
            # Also verify --data-dir in position 0 (before --help; broken root fails BEFORE --help!)
            for args0 in (
                ["--data-dir", str(good_root), "--help"],
                [f"--data-dir={good_root}", "--help"],
            ):
                proc0 = subprocess.run([str(shim)] + args0, env=env_bad, capture_output=True, text=True, timeout=15)
                self.assertEqual(proc0.returncode, 0, f"A18: {args0} must succeed: {proc0.stderr}")

            # Case 2: env points to valid good_root; explicit --data-dir bad_root & --data-dir=bad_root FAIL closed!
            env_good = dict(os.environ)
            env_good["MAYA_DATA_DIR"] = str(good_root)
            for args in (
                ["paths", "--data-dir", str(bad_root)],
                ["paths", f"--data-dir={bad_root}"],
                ["--data-dir", str(bad_root), "--help"],
                [f"--data-dir={bad_root}", "--help"],
            ):
                proc = subprocess.run([str(shim)] + args, env=env_good, capture_output=True, text=True, timeout=15)
                self.assertNotEqual(proc.returncode, 0, f"A18: {args} must fail closed on broken explicit root")

            # Case 3: launch.py and launcher.pyw share identical CLI > env > default precedence and stop at '--'
            self.assertEqual(launch._extract_cli_data_dir(["--data-dir", str(good_root)]), str(good_root))
            self.assertEqual(launch._extract_cli_data_dir([f"--data-dir={good_root}"]), str(good_root))
            self.assertIsNone(launch._extract_cli_data_dir(["--", "--data-dir", str(good_root)]))
            self.assertEqual(launcher_pyw._parse_early_flags([f"--data-dir={good_root}"])[0], str(good_root))
            self.assertEqual(launcher_pyw._parse_early_flags(["--data-dir", str(good_root)])[0], str(good_root))
            self.assertIsNone(launcher_pyw._parse_early_flags(["--", f"--data-dir={good_root}"])[0])

    # ------------------------------------------------------------------
    # 8. P0 A23: Direct --module-check strictly requires len(modules) == 1
    # ------------------------------------------------------------------

    def test_p0_a23_direct_module_check_strict_single_row_rejects_extra_distinct_row(self) -> None:
        with tempfile.TemporaryDirectory(prefix="maya-r8-a23-") as td:
            root = Path(td)
            mod_dir = root / "qwen4moe"
            mod_dir.mkdir()
            ext = ".dll" if os.name == "nt" else ".so"
            lib_p = mod_dir / f"maya-model-qwen4moe{ext}"
            lib_p.write_bytes(b"\x7fELF\x02\x01\x01\x00" + b"\x00" * 56)
            (mod_dir / "manifest.json").write_text(
                json.dumps({"id": "qwen4moe", "library": lib_p.name, "abi": "1.0"}),
                encoding="utf-8",
            )
            fake_core = root / "maya-core"
            fake_core.write_bytes(b"\x7fELF\x02\x01\x01\x00" + b"\x00" * 56)

            # Extra distinct successful row -> MUST BE REJECTED!
            vdir = str(mod_dir.resolve())
            two_rows_json = json.dumps({
                "ok": True,
                "mode": "installed_dir",
                "expected_dir": vdir,
                "verified_dir": vdir,
                "modules": [
                    {"id": "qwen4moe", "ok": True},
                    {"id": "ik2", "ok": True},
                ],
            })
            with mock.patch.object(inst_mgr, "_run_binary_probe", return_value=two_rows_json):
                with self.assertRaises(inst_mgr.ModuleCheckError) as ctx:
                    inst_mgr._run_native_module_check_probe(fake_core, mod_dir, expected_module_id="qwen4moe", timeout=5.0)
                self.assertIn("strictly 1", str(ctx.exception).lower())

            # Wrong sole module id -> REJECTED!
            wrong_row_json = json.dumps({"ok": True, "mode": "installed_dir", "expected_dir": vdir, "verified_dir": vdir, "modules": [{"id": "ik2", "ok": True}]})
            with mock.patch.object(inst_mgr, "_run_binary_probe", return_value=wrong_row_json):
                with self.assertRaises(inst_mgr.ModuleCheckError):
                    inst_mgr._run_native_module_check_probe(fake_core, mod_dir, expected_module_id="qwen4moe", timeout=5.0)

            # Sole exact matching row -> ACCEPTED!
            exact_row_json = json.dumps({"ok": True, "mode": "installed_dir", "expected_dir": vdir, "verified_dir": vdir, "modules": [{"id": "qwen4moe", "ok": True}]})
            with mock.patch.object(inst_mgr, "_run_binary_probe", return_value=exact_row_json):
                inst_mgr._run_native_module_check_probe(fake_core, mod_dir, expected_module_id="qwen4moe", timeout=5.0)

    # ------------------------------------------------------------------
    # 9. P0 A30: Prefix lock, manifest preflight, backup digest check & no-replace creation
    # ------------------------------------------------------------------

    def test_p0_a30_prefix_lock_manifest_preflight_backup_digest_and_no_replace(self) -> None:
        if os.name == "nt":
            self.skipTest("POSIX Linux installer test")
        linux_install = _load_linux_install_module()
        with tempfile.TemporaryDirectory(prefix="maya-r8-a30-") as td:
            root = Path(td)
            # 1) Atomic no-replace helper MUST refuse to overwrite an already-present destination!
            src_f = root / "src.txt"
            dst_f = root / "dst.txt"
            src_f.write_text("new-content", encoding="utf-8")
            dst_f.write_text("preexisting-user-content", encoding="utf-8")
            with self.assertRaises(RuntimeError) as ctx_nr:
                linux_install._create_new_file_exclusive_from_src(src_f, dst_f)
            self.assertIsInstance(ctx_nr.exception.__cause__, FileExistsError)
            self.assertEqual(dst_f.read_text(encoding="utf-8"), "preexisting-user-content")

            # 2) Atomic text write with expect_absent=True refuses to overwrite existing file!
            with self.assertRaises(RuntimeError):
                linux_install._atomic_write_text(dst_f, "clobber", expect_absent=True)
            self.assertEqual(dst_f.read_text(encoding="utf-8"), "preexisting-user-content")

            # 3) Full install + .prefix.lock contention + captured backup digest mismatch abort!
            payload_dir = _build_linux_payload_dir(root / "payload")
            prefix = root / "prefix"
            data_dir = root / "data"
            bin_dir = root / "bin"
            desktop_dir = root / "apps"

            linux_install.install_maya_linux(
                payload_dir=payload_dir,
                prefix=prefix,
                data_dir=data_dir,
                bin_dir=bin_dir,
                desktop_dir=desktop_dir,
                probe_binary=False,
            )
            self.assertTrue((prefix / "install_manifest.json").is_file())
            prefix_lock = prefix / ".prefix.lock"
            self.assertTrue(prefix_lock.exists(), "A30: .prefix.lock must be created")

            # Prefix lock serializes concurrent installers!
            lfd = linux_install._acquire_inode_verified_flock(prefix_lock)
            try:
                t_entered = threading.Event()
                t_done = threading.Event()

                def _contend() -> None:
                    t_entered.set()
                    fd2 = linux_install._acquire_inode_verified_flock(prefix_lock)
                    linux_install._release_flock(fd2)
                    t_done.set()

                th = threading.Thread(target=_contend)
                th.start()
                self.assertTrue(t_entered.wait(timeout=3.0))
                time.sleep(0.1)
                self.assertFalse(t_done.is_set(), "A30: concurrent prefix locker must block while lock is held")
            finally:
                linux_install._release_flock(lfd)
            th.join(timeout=5.0)
            self.assertTrue(t_done.is_set())

            # Mutate an owned file right when copy2 runs -> captured backup digest differs from preflight -> MUST abort!
            target_abs = prefix / "app" / "maya_app" / "__init__.py"
            orig_bytes = target_abs.read_bytes()
            real_copy2 = shutil.copy2
            tampered_once = {"done": False}

            def _tamper_before_backup(s: Any, d: Any, *a: Any, **kw: Any) -> Any:
                if not tampered_once["done"] and Path(s) == target_abs:
                    tampered_once["done"] = True
                    target_abs.write_bytes(b"# user-race-edit\n")
                return real_copy2(s, d, *a, **kw)

            with mock.patch("shutil.copy2", side_effect=_tamper_before_backup):
                with self.assertRaises(RuntimeError) as ctx:
                    linux_install.install_maya_linux(
                        payload_dir=payload_dir,
                        prefix=prefix,
                        data_dir=data_dir,
                        bin_dir=bin_dir,
                        desktop_dir=desktop_dir,
                        probe_binary=False,
                    )
            self.assertIn("captured backup digest", str(ctx.exception))
            self.assertEqual(target_abs.read_bytes(), b"# user-race-edit\n", "A30: user race edit MUST NOT be clobbered")
            target_abs.write_bytes(orig_bytes)

    # ------------------------------------------------------------------
    # 10. P0 L1 P0-02: Stage-derived inventory, stage_id, canonical digest & measured vs shipped
    # ------------------------------------------------------------------

    def test_p0_l1_p002_stage_derived_inventory_stage_id_canonical_digest_and_measured_vs_shipped(self) -> None:
        if os.name == "nt":
            self.skipTest("POSIX ELF staging test")
        with tempfile.TemporaryDirectory(prefix="maya-r8-p002-") as td:
            root = Path(td)
            stage_dir, _seed, pub, plat = _stage_minimal_production_release(
                root, version=VERSION, packs=("cuda13", "hip"), tag="p002"
            )
            truth = maya_core_cutover.derive_stage_release_inventory(
                stage_dir, public_key=pub, production=True
            )
            self.assertEqual(truth["version"], VERSION)
            self.assertEqual(set(truth["release_inventory"]["packs"].keys()), {"cuda13", "hip"})
            self.assertEqual(len(truth["inventory_sha256"]), 64)

            now_iso = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
            inv = truth["release_inventory"]
            wmap = {m: f"{i:064x}" for i, m in enumerate(maya_core_cutover.CUTOVER_ORDER, 1)}
            ev: Dict[str, Any] = {}
            for mid in maya_core_cutover.CUTOVER_ORDER:
                ev[mid] = {
                    "exact_invariants": {k: True for k in maya_core_cutover.EXACT_SUITE_INVARIANTS},
                    "contract_gates": {k: True for k in maya_core_cutover.CONTRACT_GATES},
                    "sanitizer_errors": 0,
                    "kld_delta": 0.0005,
                    "hw_ceiling_pct": 85.0,
                    "core_tok_s": 120.0,
                    "v1243_tok_s": 100.0,
                    "cross_platform_checks": {k: True for k in maya_core_cutover.CROSS_PLATFORM_CHECKS},
                    "real_weight_verified": True,
                    "measured_at": now_iso,
                    "commit": "1234567890abcdef1234567890abcdef12345678",
                    "stage_id": truth["stage_id"],
                    "inventory_sha256": truth["inventory_sha256"],
                    "binary_sha256": truth["binary_sha256"],
                    "weight_sha256": wmap[mid],
                    "module_sha256": inv["modules"][mid],
                    "app_sha256": inv["app"],
                    "pack_id": "cuda13",
                    "pack_sha256": inv["packs"]["cuda13"],
                    "variant": f"{mid}-q4",
                    "platform": plat,
                    "workload": "p512_tg128",
                    "comparison_build": "v1.2.43",
                    "comparison_binary_sha256": "c" * 64,
                    "comparison_weight_sha256": wmap[mid],
                    "comparison_variant": f"{mid}-q4",
                    "comparison_platform": plat,
                    "comparison_workload": "p512_tg128",
                }
            rep = maya_core_cutover.build_status_report(
                ev,
                retirement_gate_results={
                    **{k: True for k in maya_core_cutover.RETIREMENT_GATE_CHECKS},
                    "files_scanned": {"hygiene": 40, "retired": 20, "urls": 25, "installed_tree": 80},
                    "retirement_mode": "retain-out-of-scope",
                    "retired_models_checked": list(maya_core_cutover.CUTOVER_ORDER),
                    "url_scope": "core",
                    "release_evidence_mode": True,
                    "distribution_approved": True,
                    "release_version": VERSION,
                    "stage_id": truth["stage_id"],
                    "staged_index_sha256": truth["staged_index_sha256"],
                },
            )
            rel = {
                "commit": "1234567890abcdef1234567890abcdef12345678",
                "version": VERSION,
                "stage_id": truth["stage_id"],
                "inventory_sha256": truth["inventory_sha256"],
                "binary_sha256": truth["binary_sha256"],
                "platform": plat,
                "weight_sha256_by_model": wmap,
                "allowed_variants_by_model": {m: [f"{m}-q4"] for m in maya_core_cutover.CUTOVER_ORDER},
                "workload": "p512_tg128",
                "release_inventory": inv,
                "measured_packs": ["cuda13"],
                "unmeasured_shipped_packs": ["hip"],
                "trusted_comparison_baselines": {"v1.2.43": {"binary_sha256": "c" * 64}},
            }
            with mock.patch.dict(repo_identity.PINNED_RELEASE_PUBLIC_KEYS, {"maya-v2-release-2026": pub.hex()}, clear=False):
                self.assertEqual(
                    maya_core_cutover.validate_cutover_json(
                        rep, require_all_ready=True, proposed_release=rel, staged_release_dir=stage_dir
                    ),
                    [],
                )

                # Wrong stage_id in evidence -> REJECTED!
                rep_bad_sid = json.loads(json.dumps(rep))
                rep_bad_sid["evidence"]["qwen4moe"]["stage_id"] = f"{VERSION}:other-stage"
                self.assertTrue(
                    maya_core_cutover.validate_cutover_json(
                        rep_bad_sid, require_all_ready=True, proposed_release=rel, staged_release_dir=stage_dir
                    )
                )

                # Wrong inventory_sha256 in evidence -> REJECTED!
                rep_bad_inv = json.loads(json.dumps(rep))
                rep_bad_inv["evidence"]["qwen4moe"]["inventory_sha256"] = "0" * 64
                self.assertTrue(
                    maya_core_cutover.validate_cutover_json(
                        rep_bad_inv, require_all_ready=True, proposed_release=rel, staged_release_dir=stage_dir
                    )
                )

                # Claiming unmeasured pack 'hip' as measured -> REJECTED!
                rel_bad_mp = json.loads(json.dumps(rel))
                rel_bad_mp["measured_packs"] = ["cuda13", "hip"]
                rel_bad_mp["unmeasured_shipped_packs"] = []
                self.assertTrue(
                    maya_core_cutover.validate_cutover_json(
                        rep, require_all_ready=True, proposed_release=rel_bad_mp, staged_release_dir=stage_dir
                    )
                )

                # Tampering a disk archive in stage_dir -> derive_stage_release_inventory FAILS!
                app_archive = next(maya_core_release_pack.resolve_stage_generation_dir(stage_dir).glob("maya-app-*.zip"))
                app_archive.write_bytes(b"TAMPERED")
                self.assertTrue(
                    maya_core_cutover.validate_cutover_json(
                        rep, require_all_ready=True, proposed_release=rel, staged_release_dir=stage_dir
                    )
                )

    # ------------------------------------------------------------------
    # 11. P0 L1 P0-05: Full 6-model compatibility catalogue, direct-child module lib & strict prefix
    # ------------------------------------------------------------------

    def test_p0_l1_p005_full_6_model_catalogue_direct_child_module_lib_and_strict_archive_prefix(self) -> None:
        if os.name == "nt":
            self.skipTest("POSIX ELF staging test")
        with tempfile.TemporaryDirectory(prefix="maya-r8-p005-") as td:
            root = Path(td)
            stage_dir, seed, pub, plat = _stage_minimal_production_release(root, version=VERSION, tag="p005")
            full_idx = json.loads((stage_dir / "index.json").read_text(encoding="utf-8"))

            # Remove 'ds4' from signed production index -> MUST be rejected by ALL production consumers!
            partial_idx = json.loads(json.dumps(full_idx))
            partial_idx["modules"].pop("ds4", None)
            partial_idx["releases"][VERSION]["modules"].pop("ds4", None)
            partial_idx.pop("signature", None)
            signed_partial = crypto.sign_index(partial_idx, seed, force_pure_python=True)
            partial_bytes = maya_core_release_pack.render_index_json(signed_partial)

            # 1) release_index.verify_release_index(production=True) rejects partial catalogue
            with self.assertRaises(ri.ReleaseIndexError):
                ri.verify_release_index(signed_partial, public_key=pub, production=True)

            # 2) InstallManager.verify_index(production=True) rejects partial catalogue
            mgr = inst_mgr.InstallManager(root / "data_p005", public_key=pub, production=True)
            with self.assertRaises(inst_mgr.InstallIndexError):
                mgr.verify_index(signed_partial, production=True)

            # 3) check_version_consistency rejects partial production stage
            bad_stage = root / "partial_stage"
            shutil.copytree(stage_dir, bad_stage)
            bad_gen = maya_core_release_pack.resolve_stage_generation_dir(bad_stage)
            (bad_gen / "index.json").write_bytes(partial_bytes)
            (bad_gen / "index.json.sig").write_text(str(signed_partial["signature"]) + "\n", encoding="ascii")
            with mock.patch.dict(repo_identity.PINNED_RELEASE_PUBLIC_KEYS, {"maya-v2-release-2026": pub.hex()}, clear=False):
                vc_res = check_version_consistency.check_version_consistency(
                    REPO_ROOT,
                    staged_release_dir=bad_stage,
                    production_index=True,
                )
            self.assertFalse(vc_res["passed"])
            self.assertTrue(any("ds4" in str(f) for f in vc_res["findings"]), vc_res["findings"])

            # 4) M1: Subset 1-module production bundle MUST be rejected fail-closed; full 6-module bundle succeeds!
            with self.assertRaises(inst_mgr.BundleError):
                _create_signed_offline_bundle(
                    stage_dir, root / "subset.zip", pub=pub, version=VERSION, pack_ids=["cuda13"], module_ids=["qwen4moe"]
                )
            b_full = _create_signed_offline_bundle(
                stage_dir,
                root / "full6.zip",
                pub=pub,
                version=VERSION,
                pack_ids=["cuda13"],
                module_ids=list(maya_core_release_pack.IN_SCOPE_MODELS),
            )
            with mock.patch.dict(repo_identity.PINNED_RELEASE_PUBLIC_KEYS, {"maya-v2-release-2026": pub.hex()}, clear=False):
                sub_res = mgr.install_from_bundle(b_full, probe_binary=False)
            self.assertEqual(sub_res.release_version, VERSION)
            self.assertEqual(sorted(m.item_id for m in sub_res.modules), sorted(maya_core_release_pack.IN_SCOPE_MODELS))

            # 5) verify_module_dir rejects nested or renamed .so BEFORE optional probe using schema-valid manifests!
            elf = b"\x7fELF\x02\x01\x01\x00" + b"\x00" * 56
            q4_cat = next(m for m in ri.PRODUCTION_CATALOGUE_DOC["models"] if m["id"] == "qwen4moe")
            base_m = json.loads(
                (REPO_ROOT / "maya_app" / "resources" / "models" / "qwen4moe" / "manifest.json").read_text(encoding="utf-8")
            )
            base_m["module_version"] = q4_cat["module_version"]
            base_m["formats"] = list(q4_cat["formats"])
            base_m["gguf_architecture"] = list(q4_cat["gguf_architecture"])
            base_m["hf_model_types"] = list(q4_cat["hf_model_types"])
            base_m["build_id"] = f"{VERSION}-r8-dc"
            nested_mod = root / "nested_mod"
            (nested_mod / "sub").mkdir(parents=True)
            m_nested = dict(base_m)
            m_nested["library"] = "sub/maya-model-qwen4moe.so"
            (nested_mod / "manifest.json").write_text(json.dumps(m_nested), encoding="utf-8")
            (nested_mod / "sub" / "maya-model-qwen4moe.so").write_bytes(elf)
            with self.assertRaises(inst_mgr.ModuleCheckError) as ctx_n:
                mgr.verify_module_dir(
                    nested_mod, module_id="qwen4moe", version=VERSION, require_library=True, core_binary=None
                )
            self.assertIn("direct-child", str(ctx_n.exception).lower())

            renamed_mod = root / "renamed_mod"
            renamed_mod.mkdir()
            m_renamed = dict(base_m)
            m_renamed["library"] = "wrong-name.so"
            (renamed_mod / "manifest.json").write_text(json.dumps(m_renamed), encoding="utf-8")
            (renamed_mod / "wrong-name.so").write_bytes(elf)
            with self.assertRaises(inst_mgr.ModuleCheckError) as ctx_r:
                mgr.verify_module_dir(
                    renamed_mod, module_id="qwen4moe", version=VERSION, require_library=True, core_binary=None
                )
            self.assertIn("direct-child", str(ctx_r.exception).lower())

            # 6) verify_staging_dir rejects module ZIP with manifest under supported modules/qwen4moe/ and .so at root!
            bad_mod_stage = root / "bad_mod_stage"
            shutil.copytree(stage_dir, bad_mod_stage)
            bad_mod_gen = maya_core_release_pack.resolve_stage_generation_dir(bad_mod_stage)
            idx2 = json.loads((bad_mod_gen / "index.json").read_text(encoding="utf-8"))
            q4_arc = bad_mod_gen / str(idx2["modules"]["qwen4moe"][VERSION]["filename"])
            m_raw = (REPO_ROOT / "maya_app" / "resources" / "models" / "qwen4moe" / "manifest.json").read_bytes()
            with zipfile.ZipFile(q4_arc, "w", compression=zipfile.ZIP_DEFLATED) as zf:
                zf.writestr("modules/qwen4moe/manifest.json", m_raw)
                zf.writestr("maya-model-qwen4moe.so", elf)
            bad_bytes = q4_arc.read_bytes()
            idx2["modules"]["qwen4moe"][VERSION]["sha256"] = hashlib.sha256(bad_bytes).hexdigest()
            idx2["modules"]["qwen4moe"][VERSION]["size"] = len(bad_bytes)
            idx2["modules"]["qwen4moe"][VERSION]["entries"] = ["maya-model-qwen4moe.so", "modules/qwen4moe/manifest.json"]
            idx2.pop("signature", None)
            signed_idx2 = crypto.sign_index(idx2, seed, force_pure_python=True)
            (bad_mod_gen / "index.json").write_bytes(maya_core_release_pack.render_index_json(signed_idx2))
            (bad_mod_gen / "index.json.sig").write_text(str(signed_idx2["signature"]) + "\n", encoding="ascii")
            with mock.patch.dict(repo_identity.PINNED_RELEASE_PUBLIC_KEYS, {"maya-v2-release-2026": pub.hex()}, clear=False):
                vres = maya_core_release_pack.verify_staging_dir(
                    bad_mod_stage, pub.hex(), production=True, ed25519_backend="pure", enforce_version_consistency=False
                )
            self.assertFalse(vres.ok, "L1 P0-05: archive with library outside manifest prefix MUST fail verification")
            self.assertTrue(
                any("modules/qwen4moe" in err or "direct-child" in err or "outside" in err for err in vres.errors),
                vres.errors,
            )

    # ------------------------------------------------------------------
    # 12. P1 N08: Centralized naming, strict dir fsync, recovery preservation & reopen
    # ------------------------------------------------------------------

    def test_p1_n08_centralized_naming_strict_dir_sync_recovery_preservation_and_reopen(self) -> None:
        if os.name == "nt":
            self.skipTest("POSIX purge test")
        linux_install = _load_linux_install_module()
        with tempfile.TemporaryDirectory(prefix="maya-r8-n08-") as td:
            root = Path(td)
            payload_dir = _build_linux_payload_dir(root / "payload")
            prefix = root / "prefix"
            data_dir = prefix  # co-located
            linux_install.install_maya_linux(
                payload_dir=payload_dir,
                prefix=prefix,
                data_dir=data_dir,
                bin_dir=root / "bin",
                desktop_dir=root / "apps",
                probe_binary=False,
            )

            # Centralized single-dot temp naming
            tmp_p = inst_mgr.atomic_temp_path(data_dir / ".pending_commit.json")
            self.assertTrue(tmp_p.name.startswith(".pending_commit.json.tmp."), tmp_p.name)

            # Seed genuine schema-1 manager.py journal through InstallManager's real writer + interrupted temp write!
            def _seed_genuine_pending_txn() -> None:
                seed_mgr = inst_mgr.InstallManager(data_dir)
                (data_dir / "active_release.json").write_text('{"version":"2.0.0"}\n', encoding="utf-8")
                (data_dir / "releases").mkdir(exist_ok=True)
                (data_dir / "releases" / "r1.bin").write_bytes(b"payload")
                with seed_mgr._locked():
                    seed_mgr._write_pending_commit_journal_locked(
                        targets=[],
                        active_prev_bytes=b'{"version":"2.0.0"}\n',
                        active_expected_sha=inst_mgr.sha256_bytes(b'{"version":"2.0.1"}\n'),
                    )
                tmp_p.write_text('{"partial":', encoding="utf-8")

            _seed_genuine_pending_txn()
            self.assertEqual(json.loads((data_dir / ".pending_commit.json").read_text(encoding="utf-8"))["schema"], 1)
            rec_bak = data_dir / ".backup-install-20261229"
            rec_bak.mkdir()
            (rec_bak / "RECOVERY.json").write_text(json.dumps({"incomplete": True}), encoding="utf-8")

            # If _fsync_dir fails on data_dir while retiring pending commit, purge MUST STOP BEFORE deleting active_release.json!
            orig_fsync = linux_install._fsync_dir

            def _fail_data_fsync(d: Path, *args: Any, **kwargs: Any) -> Any:
                if d.resolve() == data_dir.resolve():
                    raise OSError("dir fsync EIO")
                return orig_fsync(d, *args, **kwargs)

            with mock.patch.object(linux_install, "_fsync_dir", side_effect=_fail_data_fsync):
                with self.assertRaises(OSError):
                    linux_install.uninstall_maya_linux(prefix=prefix, purge_user_data=True)
            self.assertTrue((data_dir / "active_release.json").is_file(), "N08: failed retirement must stop target deletion")
            self.assertTrue((data_dir / "releases" / "r1.bin").is_file())

            # Re-install manifest (since uninstall removed owned files before purge) and run clean purge!
            linux_install.install_maya_linux(
                payload_dir=payload_dir,
                prefix=prefix,
                data_dir=data_dir,
                bin_dir=root / "bin",
                desktop_dir=root / "apps",
                probe_binary=False,
            )
            _seed_genuine_pending_txn()

            linux_install.uninstall_maya_linux(prefix=prefix, purge_user_data=True)
            self.assertFalse((data_dir / ".pending_commit.json").exists())
            self.assertFalse(tmp_p.exists())
            self.assertFalse((data_dir / "active_release.json").exists())
            self.assertFalse((data_dir / "releases").exists())
            self.assertTrue((rec_bak / "RECOVERY.json").is_file(), "N08: unresolved recovery backup MUST be preserved")
            self.assertTrue((data_dir / ".install.lock").exists(), "N09/N08: .install.lock stays intact")

            # Fresh reopen under lock succeeds cleanly with no active release!
            mgr = inst_mgr.InstallManager(data_dir)
            self.assertIsNone(mgr.get_active_release())

    # ------------------------------------------------------------------
    # 13. P1 A17: Single target pack set for new, reused & explicit GPU configs + ZIP-only
    # ------------------------------------------------------------------

    def test_p1_a17_single_target_pack_set_for_new_reused_explicit_and_zip_only(self) -> None:
        if os.name == "nt":
            self.skipTest("POSIX ELF staging test")
        with tempfile.TemporaryDirectory(prefix="maya-r8-a17-") as td:
            root = Path(td)
            stage_dir, _seed, pub, _plat = _stage_minimal_production_release(
                root, version=VERSION, packs=("hip",), tag="a17"
            )
            hip_bundle = _create_signed_offline_bundle(
                stage_dir, root / "hip-bundle.zip", pub=pub, version=VERSION, pack_ids=["hip"], module_ids=list(maya_core_release_pack.IN_SCOPE_MODELS)
            )
            model_dir = root / "weights"
            model_file = _make_gguf(model_dir / "q4.gguf", arch="qwen3moe")

            # 1) Non-ZIP TAR bundle MUST be refused (no unsupported TAR mismatch with manager.py)!
            tar_bundle = root / "unsupported.tar.gz"
            with tarfile.open(tar_bundle, "w:gz") as tf:
                ti = tarfile.TarInfo("index.json")
                ib = (stage_dir / "index.json").read_bytes()
                ti.size = len(ib)
                tf.addfile(ti, io.BytesIO(ib))
            with mock.patch.dict(repo_identity.PINNED_RELEASE_PUBLIC_KEYS, {"maya-v2-release-2026": pub.hex()}, clear=False):
                res_tar = bootstrap.run_headless_bootstrap(
                    bootstrap.BootstrapOptions(
                        data_dir=root / "d_tar",
                        from_bundle=tar_bundle,
                        model_dir=model_dir,
                        probe_binary=False,
                        public_key=pub,
                        production=True,
                    )
                )
            self.assertFalse(res_tar.ok, "A17: non-ZIP TAR bundle MUST be refused")

            # 2) New install with explicit cuda request on HIP-only bundle -> REFUSED before commit!
            d_new = root / "d_new_cuda"
            with mock.patch.dict(repo_identity.PINNED_RELEASE_PUBLIC_KEYS, {"maya-v2-release-2026": pub.hex()}, clear=False):
                res_new = bootstrap.run_headless_bootstrap(
                    bootstrap.BootstrapOptions(
                        data_dir=d_new,
                        from_bundle=hip_bundle,
                        model_dir=model_dir,
                        backend="cuda",
                        probe_binary=False,
                        public_key=pub,
                        production=True,
                    )
                )
            self.assertFalse(res_new.ok, f"A17: cuda override on HIP-only bundle must fail: {res_new}")
            self.assertFalse((d_new / "active_release.json").exists(), "A17: must refuse before commit")

            # 3) Reused existing config requesting cuda on HIP-only bundle -> REFUSED before commit!
            from maya_app import paths as _maya_paths

            d_reuse = root / "d_reuse_cuda"
            p_reuse = _maya_paths.resolve_paths(data_dir=d_reuse)
            p_reuse.managed_configs_dir.mkdir(parents=True, exist_ok=True)
            config_store.save_config(
                p_reuse.managed_configs_dir / "qwen4moe.json",
                {"model_id": "qwen4moe", "model_path": str(model_file), "backend": "cuda", "gpus": [0]},
                strict_scope=True,
            )
            with mock.patch.dict(repo_identity.PINNED_RELEASE_PUBLIC_KEYS, {"maya-v2-release-2026": pub.hex()}, clear=False):
                res_reuse = bootstrap.run_headless_bootstrap(
                    bootstrap.BootstrapOptions(
                        data_dir=d_reuse,
                        from_bundle=hip_bundle,
                        model_id="qwen4moe",
                        model_dir=None,
                        vram_gb=32.0,
                        probe_binary=False,
                        public_key=pub,
                        production=True,
                    )
                )
            self.assertFalse(res_reuse.ok, f"A17: reused cuda config on HIP-only bundle must fail: {res_reuse}")
            self.assertIn("cuda", res_reuse.error.lower())
            self.assertIn("hip", res_reuse.error.lower())
            self.assertFalse((d_reuse / "active_release.json").exists(), "A17: reused unavailable backend must fail before commit")

    # ------------------------------------------------------------------
    # 14. P1 A24: Shared per-flag bounds & final assembled extra-args revalidation
    # ------------------------------------------------------------------

    def test_p1_a24_shared_flag_bounds_and_final_assembled_extra_args_revalidation(self) -> None:
        with tempfile.TemporaryDirectory(prefix="maya-r8-a24-") as td:
            root = Path(td)
            core_exe = root / "maya-core"
            core_exe.write_bytes(b"#!/bin/sh\n")
            g_q4 = _make_gguf(root / "q4.gguf", arch="qwen3moe")
            draft_f = _make_gguf(root / "draft.gguf", arch="qwen3moe")
            cfg_dir = root / "configs"
            cfg_dir.mkdir()
            cfg_p = cfg_dir / "maya-qwen4moe.json"
            config_store.save_config(
                cfg_p,
                {"model_id": "qwen4moe", "model_path": str(g_q4), "backend": "cuda", "gpus": [0]},
                strict_scope=True,
            )
            ctrl = models_control.ModelsController(
                active_model_id="qwen4moe",
                active_file=cfg_p.name,
                configs_dir=cfg_dir,
                data_dir=root,
            )
            rev = hashlib.sha256(cfg_p.read_bytes()).hexdigest()[:16]

            # 1) layer_split >6 digits rejected
            with self.assertRaises(ValueError):
                cli.build_engine_command(
                    core_exe,
                    {"model_id": "qwen4moe", "model_path": str(g_q4), "layer_split": "1000000,1", "backend": "cuda"},
                )
            with self.assertRaises(models_control.ModelsControlError):
                ctrl.update_model_settings(
                    {"file": cfg_p.name, "settings": {"layer_split": "1000000,1"}, "expected_revision": rev, "dry_run": True}
                )

            # 2) ablate_layer = 0 rejected (must be >= 1)
            with self.assertRaises(ValueError):
                cli.build_engine_command(
                    core_exe,
                    {"model_id": "qwen4moe", "model_path": str(g_q4), "ablate_layer": 0, "backend": "cuda"},
                )
            with self.assertRaises(models_control.ModelsControlError):
                ctrl.update_model_settings(
                    {"file": cfg_p.name, "settings": {"ablate_layer": 0}, "expected_revision": rev, "dry_run": True}
                )

            # 3) kv_resident > INT32_MAX - 3 (2147483644) rejected; exact boundary 2147483644 accepted!
            with self.assertRaises(ValueError):
                cli.build_engine_command(
                    core_exe,
                    {"model_id": "qwen4moe", "model_path": str(g_q4), "kv_resident": 2147483645, "backend": "cuda"},
                )
            with self.assertRaises(models_control.ModelsControlError):
                ctrl.update_model_settings(
                    {"file": cfg_p.name, "settings": {"kv_resident": 2147483645}, "expected_revision": rev, "dry_run": True}
                )
            ok_cmd = cli.build_engine_command(
                core_exe,
                {"model_id": "qwen4moe", "model_path": str(g_q4), "kv_resident": 2147483644, "backend": "cuda"},
            )
            self.assertIn("2147483644", ok_cmd)

            # 4) Appended extra_engine_args smuggling out-of-bounds or incompatible draft -> REJECTED!
            for bad_extra in (
                ["--ablate-layer", "0"],
                ["--kv-resident", "2147483647"],
                ["--layer-split", "1234567,1"],
                ["--gpus", "1234567"],
                ["--draft", "dflash2", "--draft-model", str(draft_f)],
            ):
                with self.assertRaises(ValueError, msg=f"cli must reject extra_engine_args={bad_extra}"):
                    cli.build_engine_command(
                        core_exe,
                        {"model_id": "qwen4moe", "model_path": str(g_q4), "backend": "cuda"},
                        extra_engine_args=bad_extra,
                    )
                cfg_bad_p = cfg_dir / "maya-qwen4moe-extra.json"
                config_store.save_config(
                    cfg_bad_p,
                    {"model_id": "qwen4moe", "model_path": str(g_q4), "backend": "cuda", "gpus": [0], "args": bad_extra},
                    strict_scope=True,
                )
                rev_bad = hashlib.sha256(cfg_bad_p.read_bytes()).hexdigest()[:16]
                with self.assertRaises(
                    models_control.ModelsControlError, msg=f"models_control must reject saved args={bad_extra}"
                ):
                    ctrl.update_model_settings(
                        {"file": cfg_bad_p.name, "settings": {"parallel": 1}, "expected_revision": rev_bad, "dry_run": True}
                    )

    # ------------------------------------------------------------------
    # 15. P1 L1 P1-02: Cutover doc read/UTF-8 error handling & incompatible CLI options
    # ------------------------------------------------------------------

    def test_p1_l1_p102_cutover_doc_read_errors_json_and_incompatible_options(self) -> None:
        with tempfile.TemporaryDirectory(prefix="maya-r8-p102-") as td:
            root = Path(td)
            doc_dir = root / "docs" / "maya-core"
            doc_dir.mkdir(parents=True)
            # Invalid UTF-8 in CUTOVER_PARITY_RECORDS.md
            (doc_dir / "CUTOVER_PARITY_RECORDS.md").write_bytes(b"\xff\xfe\x80invalid-utf8")
            (doc_dir / "LEGACY_RETIREMENT_CHECKLIST.md").write_bytes(
                (REPO_ROOT / "docs" / "maya-core" / "LEGACY_RETIREMENT_CHECKLIST.md").read_bytes()
            )

            buf = io.StringIO()
            with mock.patch("sys.stdout", buf):
                rc = maya_core_cutover.main(["--validate-docs", "--root", str(root), "--json"])
            self.assertEqual(rc, 1)
            parsed = json.loads(buf.getvalue())
            self.assertFalse(parsed["passed"])
            self.assertTrue(any("CUTOVER_PARITY_RECORDS.md" in e for e in parsed["errors"]), parsed)

            # Invalid UTF-8 in LEGACY_RETIREMENT_CHECKLIST.md
            (doc_dir / "CUTOVER_PARITY_RECORDS.md").write_bytes(
                (REPO_ROOT / "docs" / "maya-core" / "CUTOVER_PARITY_RECORDS.md").read_bytes()
            )
            (doc_dir / "LEGACY_RETIREMENT_CHECKLIST.md").write_bytes(b"\xff\xfe\x80invalid-utf8")
            buf2 = io.StringIO()
            with mock.patch("sys.stdout", buf2):
                rc2 = maya_core_cutover.main(["--validate-docs", "--root", str(root), "--json"])
            self.assertEqual(rc2, 1)
            parsed2 = json.loads(buf2.getvalue())
            self.assertFalse(parsed2["passed"])
            self.assertTrue(any("LEGACY_RETIREMENT_CHECKLIST.md" in e for e in parsed2["errors"]), parsed2)

            # Incompatible options rejected BEFORE docs-only return!
            rel_file = root / "rel.json"
            rel_file.write_text("{}", encoding="utf-8")
            for bad_argv in (
                ["--validate-docs", "--release-record", str(rel_file), "--root", str(REPO_ROOT), "--json"],
                ["--validate-docs", "--release-check", "--root", str(REPO_ROOT), "--json"],
                ["--release-record", str(rel_file), "--json"],
            ):
                buf3 = io.StringIO()
                with mock.patch("sys.stdout", buf3):
                    rc3 = maya_core_cutover.main(bad_argv)
                self.assertEqual(rc3, 1, f"L1 P1-02: {bad_argv} must fail closed")
                p3 = json.loads(buf3.getvalue())
                self.assertFalse(p3.get("passed", True))

    # ------------------------------------------------------------------
    # 16. P1 L1 P1-05: Exact generated inventory (no broad runtime/bin exemption)
    # ------------------------------------------------------------------

    def test_p1_l1_p105_exact_generated_inventory_rejects_untracked_runtime_and_bin(self) -> None:
        linux_install = _load_linux_install_module()
        with tempfile.TemporaryDirectory(prefix="maya-r8-p105-") as td:
            root = Path(td)
            whl = _build_valid_wheel(root / f"maya_engine-{VERSION}-py3-none-any.whl", version=VERSION)
            bp_f, bp_hashes = check_legacy_retirement._inspect_built_package_with_hashes(REPO_ROOT, whl, VERSION)
            self.assertEqual(bp_f, [], bp_f)

            inst_tree = root / "installed"
            with zipfile.ZipFile(whl, "r") as zf:
                for name in zf.namelist():
                    if name.startswith("maya_app/"):
                        out_p = inst_tree / "app" / name
                        out_p.parent.mkdir(parents=True, exist_ok=True)
                        out_p.write_bytes(zf.read(name))
            uninst_py = inst_tree / "uninstall.py"
            uninst_py.write_bytes((REPO_ROOT / "packaging" / "linux" / "install.py").read_bytes())
            rt_py = inst_tree / "runtime" / "python" / "bin" / "python3"
            rt_py.parent.mkdir(parents=True)
            rt_py.write_bytes(b"#!/bin/sh\n")
            py_exe = str(rt_py.resolve())
            bin_maya = inst_tree / "bin" / "maya"
            bin_maya.parent.mkdir(parents=True)
            bin_maya.write_text(
                linux_install._render_shim(app_dir=inst_tree / "app", data_dir=inst_tree, python_exe=py_exe, entry="main"),
                encoding="utf-8",
            )
            bin_gui = inst_tree / "bin" / "maya-gui"
            bin_gui.write_text(
                linux_install._render_shim(app_dir=inst_tree / "app", data_dir=inst_tree, python_exe=py_exe, entry="gui_main"),
                encoding="utf-8",
            )
            manifest = {
                "schema": 4,
                "version": VERSION,
                "platform": "linux",
                "prefix": str(inst_tree),
                "data_dir": str(inst_tree),
                "bin_dir": str(inst_tree / "bin"),
                "python_exe": py_exe,
                "runtime_bundled": True,
                "owned_file_hashes": {
                    "uninstall.py": hashlib.sha256(uninst_py.read_bytes()).hexdigest(),
                    "runtime/python/bin/python3": hashlib.sha256(rt_py.read_bytes()).hexdigest(),
                    "bin/maya": hashlib.sha256(bin_maya.read_bytes()).hexdigest(),
                    "bin/maya-gui": hashlib.sha256(bin_gui.read_bytes()).hexdigest(),
                },
                "owned_external": {
                    "maya_bin": {"path": str(bin_maya), "sha256": hashlib.sha256(bin_maya.read_bytes()).hexdigest()},
                    "maya_gui_bin": {"path": str(bin_gui), "sha256": hashlib.sha256(bin_gui.read_bytes()).hexdigest()},
                },
            }
            (inst_tree / "install_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

            rt_expected = {"runtime/python/bin/python3": hashlib.sha256(rt_py.read_bytes()).hexdigest()}
            f_ok, _ = check_legacy_retirement.inspect_installed_tree(
                inst_tree,
                REPO_ROOT,
                canonical_version=VERSION,
                expected_package_hashes=bp_hashes,
                expected_runtime_hashes=rt_expected,
            )
            self.assertEqual(f_ok, [], f_ok)

            # Untracked rogue file in runtime/ -> FLAGGED!
            rogue_rt = inst_tree / "runtime" / "python" / "bin" / "rogue"
            rogue_rt.write_bytes(b"evil")
            f_rt, _ = check_legacy_retirement.inspect_installed_tree(
                inst_tree,
                REPO_ROOT,
                canonical_version=VERSION,
                expected_package_hashes=bp_hashes,
                expected_runtime_hashes=rt_expected,
            )
            self.assertTrue(
                any(f["kind"] in ("added_runtime_file", "unexpected_installed_file") and "rogue" in f["file"] for f in f_rt),
                f_rt,
            )
            rogue_rt.unlink()

            # Untracked rogue file in bin/ -> FLAGGED!
            rogue_bin = inst_tree / "bin" / "rogue"
            rogue_bin.write_bytes(b"evil")
            f_bin, _ = check_legacy_retirement.inspect_installed_tree(
                inst_tree,
                REPO_ROOT,
                canonical_version=VERSION,
                expected_package_hashes=bp_hashes,
                expected_runtime_hashes=rt_expected,
            )
            self.assertTrue(any(f["kind"] == "unexpected_installed_file" and "bin/rogue" in f["file"] for f in f_bin), f_bin)
            rogue_bin.unlink()

            # Tampered verified runtime file -> digest mismatch FLAGGED!
            rt_py.write_bytes(b"#!/bin/sh\necho tampered\n")
            f_tamper, _ = check_legacy_retirement.inspect_installed_tree(
                inst_tree,
                REPO_ROOT,
                canonical_version=VERSION,
                expected_package_hashes=bp_hashes,
                expected_runtime_hashes=rt_expected,
            )
            self.assertTrue(
                any(f["kind"] in ("changed_runtime_file", "installed_tree_digest_mismatch") for f in f_tamper),
                f_tamper,
            )

    # ------------------------------------------------------------------
    # 17. P1 L1 P1-08: Retirement gate scope, release identity, 6-model coverage & count consistency
    # ------------------------------------------------------------------

    def test_p1_l1_p108_retirement_gate_scope_identity_model_coverage_and_counts(self) -> None:
        if os.name == "nt":
            self.skipTest("POSIX ELF staging test")
        with tempfile.TemporaryDirectory(prefix="maya-r8-p108-") as td:
            root = Path(td)
            stage_dir, _seed, pub, plat = _stage_minimal_production_release(
                root, version=VERSION, packs=("cuda13",), tag="p108"
            )
            truth = maya_core_cutover.derive_stage_release_inventory(stage_dir, public_key=pub, production=True)
            now_iso = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
            wmap = {m: f"{i:064x}" for i, m in enumerate(maya_core_cutover.CUTOVER_ORDER, 1)}
            rel_inv = truth["release_inventory"]
            inv_sha = truth["inventory_sha256"]
            ev: Dict[str, Any] = {}
            for mid in maya_core_cutover.CUTOVER_ORDER:
                ev[mid] = {
                    "exact_invariants": {k: True for k in maya_core_cutover.EXACT_SUITE_INVARIANTS},
                    "contract_gates": {k: True for k in maya_core_cutover.CONTRACT_GATES},
                    "sanitizer_errors": 0,
                    "kld_delta": 0.0005,
                    "hw_ceiling_pct": 85.0,
                    "core_tok_s": 120.0,
                    "v1243_tok_s": 100.0,
                    "cross_platform_checks": {k: True for k in maya_core_cutover.CROSS_PLATFORM_CHECKS},
                    "real_weight_verified": True,
                    "measured_at": now_iso,
                    "commit": "1234567890abcdef1234567890abcdef12345678",
                    "stage_id": truth["stage_id"],
                    "inventory_sha256": inv_sha,
                    "binary_sha256": truth["binary_sha256"],
                    "weight_sha256": wmap[mid],
                    "module_sha256": rel_inv["modules"][mid],
                    "app_sha256": rel_inv["app"],
                    "pack_id": "cuda13",
                    "pack_sha256": rel_inv["packs"]["cuda13"],
                    "variant": f"{mid}-q4",
                    "platform": plat,
                    "workload": "p512_tg128",
                    "comparison_build": "v1.2.43",
                    "comparison_binary_sha256": "c" * 64,
                    "comparison_weight_sha256": wmap[mid],
                    "comparison_variant": f"{mid}-q4",
                    "comparison_platform": plat,
                    "comparison_workload": "p512_tg128",
                }
            rel = {
                "commit": "1234567890abcdef1234567890abcdef12345678",
                "version": VERSION,
                "stage_id": truth["stage_id"],
                "inventory_sha256": inv_sha,
                "binary_sha256": truth["binary_sha256"],
                "platform": plat,
                "weight_sha256_by_model": wmap,
                "allowed_variants_by_model": {m: [f"{m}-q4"] for m in maya_core_cutover.CUTOVER_ORDER},
                "workload": "p512_tg128",
                "release_inventory": rel_inv,
                "trusted_comparison_baselines": {"v1.2.43": {"binary_sha256": "c" * 64}},
            }
            good_rgr = {
                **{k: True for k in maya_core_cutover.RETIREMENT_GATE_CHECKS},
                "files_scanned": {"hygiene": 40, "retired": 20, "urls": 25, "installed_tree": 80},
                "retirement_mode": "retain-out-of-scope",
                "retired_models_checked": list(maya_core_cutover.CUTOVER_ORDER),
                "url_scope": "core",
                "release_evidence_mode": True,
                "distribution_approved": True,
                "release_version": VERSION,
                "stage_id": truth["stage_id"],
                "staged_index_sha256": truth["staged_index_sha256"],
            }
            with mock.patch.dict(repo_identity.PINNED_RELEASE_PUBLIC_KEYS, {"maya-v2-release-2026": pub.hex()}, clear=False):
                rep_ok = maya_core_cutover.build_status_report(ev, retirement_gate_results=good_rgr)
                self.assertEqual(
                    maya_core_cutover.validate_cutover_json(
                        rep_ok, require_all_ready=True, proposed_release=rel, staged_release_dir=stage_dir
                    ),
                    [],
                )

                r_1m = json.loads(json.dumps(good_rgr))
                r_1m["retired_models_checked"] = ["qwen4moe"]
                self.assertTrue(
                    maya_core_cutover.validate_cutover_json(
                        maya_core_cutover.build_status_report(ev, retirement_gate_results=r_1m),
                        require_all_ready=True,
                        proposed_release=rel,
                        staged_release_dir=stage_dir,
                    )
                )
                r_mode = json.loads(json.dumps(good_rgr))
                r_mode["retirement_mode"] = "full-1a"
                self.assertTrue(
                    maya_core_cutover.validate_cutover_json(
                        maya_core_cutover.build_status_report(ev, retirement_gate_results=r_mode),
                        require_all_ready=True,
                        proposed_release=rel,
                        staged_release_dir=stage_dir,
                    )
                )
                r_noid = json.loads(json.dumps(good_rgr))
                r_noid.pop("release_version")
                r_noid.pop("stage_id")
                r_noid.pop("staged_index_sha256")
                self.assertTrue(
                    maya_core_cutover.validate_cutover_json(
                        maya_core_cutover.build_status_report(ev, retirement_gate_results=r_noid),
                        require_all_ready=True,
                        proposed_release=rel,
                        staged_release_dir=stage_dir,
                    )
                )
                wrapped_rgr = {
                    "files_scanned": {"hygiene": 999, "retired": 20, "urls": 25, "installed_tree": 80},
                    "retirement_gate_results": dict(good_rgr),
                }
                self.assertTrue(
                    maya_core_cutover.validate_cutover_json(
                        maya_core_cutover.build_status_report(ev, retirement_gate_results=wrapped_rgr),
                        require_all_ready=True,
                        proposed_release=rel,
                        staged_release_dir=stage_dir,
                    )
                )

    # ------------------------------------------------------------------
    # 18. P1 N10: Receipt-based separation of static vs managed data (co-located + distinct)
    # ------------------------------------------------------------------

    def test_p1_n10_colocated_and_distinct_data_root_verified_modules_only(self) -> None:
        if os.name == "nt":
            self.skipTest("POSIX ELF staging test")
        with tempfile.TemporaryDirectory(prefix="maya-r8-n10-") as td:
            root = Path(td)
            stage_dir, _seed, pub, _plat = _stage_minimal_production_release(root, version=VERSION, tag="n10")
            b_full = _create_signed_offline_bundle(
                stage_dir,
                root / "bundle.zip",
                pub=pub,
                version=VERSION,
                pack_ids=["cuda13"],
                module_ids=list(maya_core_release_pack.IN_SCOPE_MODELS),
            )
            whl = _build_valid_wheel(root / f"maya_engine-{VERSION}-py3-none-any.whl", version=VERSION)
            bp_f, bp_hashes = check_legacy_retirement._inspect_built_package_with_hashes(REPO_ROOT, whl, VERSION)
            self.assertEqual(bp_f, [], bp_f)

            def _populate_prefix(prefix: Path, data_dir: Path) -> None:
                owned_hashes: Dict[str, str] = {}
                with zipfile.ZipFile(whl, "r") as zf:
                    for name in zf.namelist():
                        if name.startswith("maya_app/"):
                            out_p = prefix / "app" / name
                            out_p.parent.mkdir(parents=True, exist_ok=True)
                            raw = zf.read(name)
                            out_p.write_bytes(raw)
                            owned_hashes[f"app/{name}"] = hashlib.sha256(raw).hexdigest()
                uninst_b = (REPO_ROOT / "packaging" / "linux" / "install.py").read_bytes()
                (prefix / "uninstall.py").write_bytes(uninst_b)
                owned_hashes["uninstall.py"] = hashlib.sha256(uninst_b).hexdigest()
                with mock.patch.dict(repo_identity.PINNED_RELEASE_PUBLIC_KEYS, {"maya-v2-release-2026": pub.hex()}, clear=False):
                    mgr = inst_mgr.InstallManager(data_dir, public_key=pub, production=True)
                    res = mgr.install_from_bundle(b_full, probe_binary=False)
                    self.assertEqual(res.release_version, VERSION)
                manifest = {
                    "schema": 4,
                    "version": VERSION,
                    "platform": "linux",
                    "prefix": str(prefix),
                    "data_dir": str(data_dir),
                    "bin_dir": str(root / "ext_bin"),
                    "release_version": VERSION,
                    "active_release": str(data_dir / "active_release.json"),
                    "owned_file_hashes": owned_hashes,
                }
                (prefix / "install_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

            # Case 1: Co-located default prefix (data_dir == prefix) containing releases/<key>/modules/ds4 & hy4!
            coloc = root / "coloc_prefix"
            _populate_prefix(coloc, coloc)
            self.assertTrue(list(coloc.glob("releases/*/modules/ds4/maya-model-ds4.so")))
            with mock.patch.dict(repo_identity.PINNED_RELEASE_PUBLIC_KEYS, {"maya-v2-release-2026": pub.hex()}, clear=False):
                f_coloc, _ = check_legacy_retirement.inspect_installed_tree(
                    coloc, REPO_ROOT, canonical_version=VERSION, expected_package_hashes=bp_hashes, public_key=pub
                )
            self.assertEqual(f_coloc, [], f"N10: co-located default prefix must pass cleanly: {f_coloc}")

            # Case 2: Distinct --data-dir!
            sep_prefix = root / "sep_prefix"
            sep_data = root / "sep_data"
            _populate_prefix(sep_prefix, sep_data)
            with mock.patch.dict(repo_identity.PINNED_RELEASE_PUBLIC_KEYS, {"maya-v2-release-2026": pub.hex()}, clear=False):
                f_sep, _ = check_legacy_retirement.inspect_installed_tree(
                    sep_prefix,
                    REPO_ROOT,
                    canonical_version=VERSION,
                    expected_package_hashes=bp_hashes,
                    data_dir=sep_data,
                    public_key=pub,
                )
            self.assertEqual(f_sep, [], f"N10: distinct data_dir must pass cleanly: {f_sep}")

            # Unverified fake release path releases/fake/modules/ds4 MUST BE FLAGGED!
            fake_mod = coloc / "releases" / "fake_unverified" / "modules" / "ds4" / "maya-model-ds4.so"
            fake_mod.parent.mkdir(parents=True)
            fake_mod.write_bytes(b"fake")
            with mock.patch.dict(repo_identity.PINNED_RELEASE_PUBLIC_KEYS, {"maya-v2-release-2026": pub.hex()}, clear=False):
                f_fake, _ = check_legacy_retirement.inspect_installed_tree(
                    coloc, REPO_ROOT, canonical_version=VERSION, expected_package_hashes=bp_hashes, public_key=pub
                )
            self.assertTrue(
                any(f["kind"] in ("unexpected_managed_data_file", "installed_tree_retired_path") for f in f_fake),
                f_fake,
            )

    # ------------------------------------------------------------------
    # 19. P1 N11: Recursive nested weight discovery & cross-depth conflict rejection
    # ------------------------------------------------------------------

    def test_p1_n11_recursive_nested_discovery_and_cross_depth_conflict_rejection(self) -> None:
        with tempfile.TemporaryDirectory(prefix="maya-r8-n11-") as td:
            root = Path(td)
            mgr = inst_mgr.InstallManager(root / "data")

            # Nested-only GGUF under sub/deep/ imports cleanly!
            nested_gguf_dir = root / "nested_gguf"
            _make_gguf(nested_gguf_dir / "sub" / "deep" / "q4.gguf", arch="qwen3moe", name="NestedQ4")
            entry_g = mgr.import_model_dir(nested_gguf_dir)
            self.assertEqual(
                registry.validate_model_variant(metadata=entry_g["model_identity"], require_positive_evidence=True),
                "qwen4moe",
            )

            # Nested-only safetensors with local shard index + config.json inside sub/ imports cleanly!
            nested_st_dir = root / "nested_st"
            _make_safetensors(
                nested_st_dir / "sub" / "model.safetensors",
                tensors={"blk.0.weight": ("F16", [4, 4], b"\x03" * 32)},
                metadata={},
            )
            (nested_st_dir / "sub" / "model.safetensors.index.json").write_text(
                json.dumps({"weight_map": {"blk.0.weight": "model.safetensors"}}),
                encoding="utf-8",
            )
            (nested_st_dir / "sub" / "config.json").write_text(
                json.dumps({"model_type": "qwen3moe", "architectures": ["Qwen3MoeForCausalLM"]}),
                encoding="utf-8",
            )
            entry_s = mgr.import_model_dir(nested_st_dir)
            self.assertEqual(
                registry.validate_model_variant(metadata=entry_s["model_identity"], require_positive_evidence=True),
                "qwen4moe",
            )

            # Conflicting model identities at different depths (root=qwen4moe vs sub=hy4) -> REJECTED before writing library!
            conflict_dir = root / "conflict_depths"
            _make_gguf(conflict_dir / "root_q4.gguf", arch="qwen3moe", name="RootQ4")
            _make_gguf(conflict_dir / "nested" / "sub_hy4.gguf", arch="hunyuan", name="SubHy4")
            lib_before = (root / "data" / "library.json").read_bytes()
            with self.assertRaises(inst_mgr.ModelImportError):
                mgr.import_model_dir(conflict_dir)
            self.assertEqual((root / "data" / "library.json").read_bytes(), lib_before)

    # ------------------------------------------------------------------
    # 20. P1 I01: Atomic whole-generation staging & prior generation preservation
    # ------------------------------------------------------------------

    def test_p1_i01_atomic_whole_generation_staging_and_prior_generation_preservation(self) -> None:
        if os.name == "nt":
            self.skipTest("POSIX ELF staging test")
        with tempfile.TemporaryDirectory(prefix="maya-r8-i01-") as td:
            root = Path(td)
            seed, pub = crypto.generate_ed25519_keypair(force_pure_python=True)
            plat = ri.current_platform_id()
            elf = b"\x7fELF\x02\x01\x01\x00" + b"\x00" * 56
            src = root / "src"
            src.mkdir()
            eng_bin = src / "maya-core"
            eng_bin.write_bytes(elf)
            eng_bin.chmod(0o755)
            pack_lib = src / "maya-backend-cuda13.so"
            pack_lib.write_bytes(elf)
            all_mods = {}
            for mid in maya_core_release_pack.IN_SCOPE_MODELS:
                mdir = src / "mods" / mid
                mdir.mkdir(parents=True, exist_ok=True)
                cat_entry = next(m for m in ri.PRODUCTION_CATALOGUE_DOC["models"] if m["id"] == mid)
                mdoc = json.loads((REPO_ROOT / "models" / mid / "manifest.json").read_text(encoding="utf-8"))
                mdoc["module_version"] = cat_entry["module_version"]
                mdoc["formats"] = list(cat_entry["formats"])
                mdoc["gguf_architecture"] = list(cat_entry["gguf_architecture"])
                mdoc["hf_model_types"] = list(cat_entry["hf_model_types"])
                mdoc["build_id"] = f"{VERSION}-i01-{mid}"
                (mdir / "manifest.json").write_text(json.dumps(mdoc), encoding="utf-8")
                p = mdir / f"maya-model-{mid}.so"
                p.write_bytes(elf)
                all_mods[mid] = mdir

            out_dir = root / "release_out"
            good_ver = subprocess.CompletedProcess([str(eng_bin), "--version"], 0, f"maya-core {VERSION}\n", "")
            with (
                mock.patch.dict(repo_identity.PINNED_RELEASE_PUBLIC_KEYS, {"maya-v2-release-2026": pub.hex()}, clear=False),
                mock.patch("tools.check_version_consistency.subprocess.run", return_value=good_ver),
            ):
                maya_core_release_pack.stage_production_release(
                    out_dir=out_dir,
                    engine_bin=eng_bin,
                    version=VERSION,
                    platform_id=plat,
                    base_url=f"https://github.com/mw00/MayaEngine/releases/download/v{VERSION}",
                    signing_seed=seed,
                    packs={"cuda13": pack_lib},
                    modules=all_mods,
                    repo_root=REPO_ROOT,
                    ed25519_backend="pure",
                    enforce_version_consistency=True,
                )
            # N13 + I01: Unrelated user note MUST be preserved on allow_replace, while stale packer-owned
            # archives from gen1 (e.g. a pack removed in gen2) MUST be eliminated!
            user_note = out_dir / "USER-NOTES.txt"
            user_note.write_text("keep-me", encoding="utf-8")
            hip_lib = src / "maya-backend-hip.so"
            hip_lib.write_bytes(elf + b"hip")
            # Re-stage with cuda13+hip first (gen1b), then replace with cuda13-only (gen2) so hip archive is stale packer-owned!
            with (
                mock.patch.dict(repo_identity.PINNED_RELEASE_PUBLIC_KEYS, {"maya-v2-release-2026": pub.hex()}, clear=False),
                mock.patch("tools.check_version_consistency.subprocess.run", return_value=good_ver),
            ):
                maya_core_release_pack.stage_production_release(
                    out_dir=out_dir,
                    engine_bin=eng_bin,
                    version=VERSION,
                    platform_id=plat,
                    base_url=f"https://github.com/mw00/MayaEngine/releases/download/v{VERSION}",
                    signing_seed=seed,
                    packs={"cuda13": pack_lib, "hip": hip_lib},
                    modules=all_mods,
                    repo_root=REPO_ROOT,
                    ed25519_backend="pure",
                    enforce_version_consistency=True,
                    allow_replace=True,
                )
            hip_archive = next(out_dir.glob("maya-pack-hip-*.zip"))
            self.assertTrue(hip_archive.is_file())
            gen1_index_bytes = (out_dir / "index.json").read_bytes()

            real_replace = os.replace
            replace_calls = {"n": 0}

            def _fail_index_switch(a: Any, b: Any) -> None:
                if Path(b).name == ".current-generation":
                    replace_calls["n"] += 1
                    raise OSError("simulated atomic switch failure")
                real_replace(a, b)

            with (
                mock.patch.dict(repo_identity.PINNED_RELEASE_PUBLIC_KEYS, {"maya-v2-release-2026": pub.hex()}, clear=False),
                mock.patch("tools.check_version_consistency.subprocess.run", return_value=good_ver),
                mock.patch("os.replace", side_effect=_fail_index_switch),
            ):
                with self.assertRaises(OSError):
                    maya_core_release_pack.stage_production_release(
                        out_dir=out_dir,
                        engine_bin=eng_bin,
                        version=VERSION,
                        platform_id=plat,
                        base_url=f"https://github.com/mw00/MayaEngine/releases/download/v{VERSION}",
                        signing_seed=seed,
                        packs={"cuda13": pack_lib},
                        modules=all_mods,
                        repo_root=REPO_ROOT,
                        ed25519_backend="pure",
                        enforce_version_consistency=True,
                        allow_replace=True,
                    )
            self.assertEqual((out_dir / "index.json").read_bytes(), gen1_index_bytes, "I01: prior generation must remain intact")
            self.assertTrue(hip_archive.is_file())
            self.assertTrue(user_note.is_file())

            with (
                mock.patch.dict(repo_identity.PINNED_RELEASE_PUBLIC_KEYS, {"maya-v2-release-2026": pub.hex()}, clear=False),
                mock.patch("tools.check_version_consistency.subprocess.run", return_value=good_ver),
            ):
                maya_core_release_pack.stage_production_release(
                    out_dir=out_dir,
                    engine_bin=eng_bin,
                    version=VERSION,
                    platform_id=plat,
                    base_url=f"https://github.com/mw00/MayaEngine/releases/download/v{VERSION}",
                    signing_seed=seed,
                    packs={"cuda13": pack_lib},
                    modules=all_mods,
                    repo_root=REPO_ROOT,
                    ed25519_backend="pure",
                    enforce_version_consistency=True,
                    allow_replace=True,
                )
            self.assertFalse(hip_archive.exists(), "I01: stale packer-owned archive from prior generation must be cleaned up")
            self.assertTrue(user_note.is_file(), "N13: unrelated user file MUST be preserved across managed replacement")
            self.assertEqual(list(root.glob(f".{out_dir.name}.staging-*")), [])
            self.assertEqual(list(root.glob(f".{out_dir.name}.prev-*")), [])

    # ------------------------------------------------------------------
    # 21. P2 A16 + L1 P2-01: Stage vs distribution approval & real signed bundle verification
    # ------------------------------------------------------------------

    def test_p2_a16_l1_p201_stage_vs_distribution_approval_and_real_bundle_sig_verification(self) -> None:
        if os.name == "nt":
            self.skipTest("POSIX ELF staging test")
        with tempfile.TemporaryDirectory(prefix="maya-r8-a16-") as td:
            root = Path(td)
            stage_dir, seed, pub, _plat = _stage_minimal_production_release(root, version=VERSION, tag="a16")
            eng_bin = next(root.glob("stage_src_*/maya-core"))
            good_ver = subprocess.CompletedProcess([str(eng_bin), "--version"], 0, f"maya-core {VERSION}\n", "")

            # 1) Stage-only --release-gate: stage_approved=True, distribution_approved=False!
            with (
                mock.patch.dict(repo_identity.PINNED_RELEASE_PUBLIC_KEYS, {"maya-v2-release-2026": pub.hex()}, clear=False),
                mock.patch("tools.check_version_consistency.subprocess.run", return_value=good_ver),
            ):
                res_stage = check_version_consistency.check_version_consistency(
                    REPO_ROOT,
                    staged_release_dir=stage_dir,
                    core_bin=eng_bin,
                    release_gate=True,
                )
            self.assertTrue(res_stage["stage_approved"], res_stage["findings"])
            self.assertFalse(res_stage["distribution_approved"])
            self.assertTrue(res_stage["release_approved"])

            # 2) Requiring distribution approval without installers -> distribution_approved=False & nonzero CLI exit!
            with (
                mock.patch.dict(repo_identity.PINNED_RELEASE_PUBLIC_KEYS, {"maya-v2-release-2026": pub.hex()}, clear=False),
                mock.patch("tools.check_version_consistency.subprocess.run", return_value=good_ver),
            ):
                rc_nodist = check_version_consistency.main([
                    "--root", str(REPO_ROOT),
                    "--staged-release-dir", str(stage_dir),
                    "--core-bin", str(eng_bin),
                    "--release-gate",
                    "--require-distribution-approval",
                ])
            self.assertEqual(rc_nodist, 1)

            # 3) Signed exit-0 stub MUST BE REJECTED (A16 + L1 P2-01 negative case)!
            real_bundle = _create_signed_offline_bundle(
                stage_dir,
                root / "release-bundle.zip",
                pub=pub,
                version=VERSION,
                pack_ids=["cuda13"],
                module_ids=list(maya_core_release_pack.IN_SCOPE_MODELS),
            )
            tar_buf = io.BytesIO()
            with tarfile.open(fileobj=tar_buf, mode="w:gz") as tf:
                bbytes = real_bundle.read_bytes()
                ti = tarfile.TarInfo("release-bundle.zip")
                ti.size = len(bbytes)
                tf.addfile(ti, io.BytesIO(bbytes))
            payload = tar_buf.getvalue()
            stub_sh = root / f"MayaEngine-{VERSION}-stub.sh"
            hdr = (
                "#!/bin/sh\n"
                f'INSTALLER_VERSION="{VERSION}"\n'
                f'EXPECTED_PAYLOAD_SHA256="{hashlib.sha256(payload).hexdigest()}"\n'
                'BUILD_ALLOW_DEV="0"\n'
                "exit 0\n"
                "__MAYA_PAYLOAD_BELOW__\n"
            ).encode("utf-8")
            stub_bytes = hdr + payload
            stub_sh.write_bytes(stub_bytes)
            stub_sig = crypto.sign_ed25519(seed, stub_bytes, force_pure_python=True)
            (root / f"{stub_sh.name}.sig").write_text(stub_sig.hex() + "\n", encoding="ascii")
            with (
                mock.patch.dict(repo_identity.PINNED_RELEASE_PUBLIC_KEYS, {"maya-v2-release-2026": pub.hex()}, clear=False),
                mock.patch("tools.check_version_consistency.subprocess.run", return_value=good_ver),
            ):
                res_stub = check_version_consistency.check_version_consistency(
                    REPO_ROOT,
                    staged_release_dir=stage_dir,
                    core_bin=eng_bin,
                    linux_installer_path=stub_sh,
                    release_gate=True,
                    require_distribution_approval=True,
                )
            self.assertFalse(res_stub["installer_approved"], "A16: signed exit-0 stub MUST be rejected")
            self.assertFalse(res_stub["distribution_approved"])
            self.assertFalse(res_stub["release_approved"])

            # 4) REAL build-installer.sh output containing genuine signed bundle + detached .sig -> FULL approval!
            build_repo = root / "build_repo"
            build_repo.mkdir()
            shutil.copy2(REPO_ROOT / "VERSION", build_repo / "VERSION")
            shutil.copy2(REPO_ROOT / "LICENSE", build_repo / "LICENSE")
            shutil.copy2(REPO_ROOT / "LICENSES.md", build_repo / "LICENSES.md")
            shutil.copy2(REPO_ROOT / "NOTICE", build_repo / "NOTICE")
            shutil.copy2(REPO_ROOT / "TRADEMARKS.md", build_repo / "TRADEMARKS.md")
            (build_repo / "maya-core").mkdir(exist_ok=True)
            shutil.copy2(REPO_ROOT / "maya-core" / "LICENSE", build_repo / "maya-core" / "LICENSE")
            shutil.copytree(
                REPO_ROOT / "maya_app",
                build_repo / "maya_app",
                ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "*.pyo"),
            )
            shutil.copytree(REPO_ROOT / "packaging" / "linux", build_repo / "packaging" / "linux")
            ri_file = build_repo / "maya_app" / "install" / "repo_identity.py"
            ri_src = ri_file.read_text(encoding="utf-8")
            old_pin_hex = next(iter(repo_identity.PINNED_RELEASE_PUBLIC_KEYS.values()))
            ri_file.write_text(ri_src.replace(old_pin_hex, pub.hex()), encoding="utf-8")

            inst_sh = root / f"MayaEngine-{VERSION}-linux-x86_64.sh"
            key_file = root / "installer.seed"
            key_file.write_bytes(seed)
            build_proc = subprocess.run(
                [
                    "sh",
                    str(build_repo / "packaging" / "linux" / "build-installer.sh"),
                    "--out",
                    str(inst_sh),
                    "--signed-bundle",
                    str(real_bundle),
                    "--signing-key-file",
                    str(key_file),
                ],
                capture_output=True,
                text=True,
                timeout=120,
                check=False,
            )
            self.assertEqual(build_proc.returncode, 0, f"build-installer.sh failed: {build_proc.stderr}\n{build_proc.stdout}")

            with (
                mock.patch.dict(repo_identity.PINNED_RELEASE_PUBLIC_KEYS, {"maya-v2-release-2026": pub.hex()}, clear=False),
                mock.patch("tools.check_version_consistency.subprocess.run", return_value=good_ver),
            ):
                res_dist = check_version_consistency.check_version_consistency(
                    REPO_ROOT,
                    staged_release_dir=stage_dir,
                    core_bin=eng_bin,
                    linux_installer_path=inst_sh,
                    release_gate=True,
                    require_distribution_approval=True,
                )
            self.assertTrue(res_dist["passed"], res_dist["findings"])
            self.assertTrue(res_dist["stage_approved"])
            self.assertTrue(res_dist["installer_approved"])
            self.assertTrue(res_dist["distribution_approved"])
            self.assertTrue(res_dist["release_approved"])

            # 5) Removing both signatures must still prevent distribution approval.
            (root / f"{inst_sh.name}.sig").unlink()
            inst_sh.write_bytes(inst_sh.read_bytes()[:-check_version_consistency._LINUX_TRAILER_SIZE])
            with (
                mock.patch.dict(repo_identity.PINNED_RELEASE_PUBLIC_KEYS, {"maya-v2-release-2026": pub.hex()}, clear=False),
                mock.patch("tools.check_version_consistency.subprocess.run", return_value=good_ver),
            ):
                res_nosig = check_version_consistency.check_version_consistency(
                    REPO_ROOT,
                    staged_release_dir=stage_dir,
                    core_bin=eng_bin,
                    linux_installer_path=inst_sh,
                    release_gate=True,
                    require_distribution_approval=True,
                )
            self.assertFalse(res_nosig["installer_approved"])
            self.assertFalse(res_nosig["distribution_approved"])
            self.assertFalse(res_nosig["release_approved"])

    # ------------------------------------------------------------------
    # 22. P2 A28: Single shared validator parity across all 4 consumers
    # ------------------------------------------------------------------

    def test_p2_a28_single_shared_validator_parity_across_all_4_consumers(self) -> None:
        with tempfile.TemporaryDirectory(prefix="maya-r8-a28-") as td:
            root = Path(td)
            good_whl = _build_valid_wheel(root / "good.whl", version=VERSION)
            bad_variants = {
                "missing_record_self_row": _build_valid_wheel(
                    root / "no_rec_self.whl", version=VERSION, include_record_self_row=False
                ),
                "bad_wheel_version": _build_valid_wheel(
                    root / "bad_wv.whl", version=VERSION, wheel_version="2.0"
                ),
                "non_purelib": _build_valid_wheel(
                    root / "non_purelib.whl", version=VERSION, root_is_purelib="false"
                ),
                "bad_tag": _build_valid_wheel(
                    root / "bad_tag.whl", version=VERSION, wheel_tag="cp312-cp312-linux_x86_64"
                ),
                "mismatched_ui_version": _build_valid_wheel(
                    root / "bad_ui.whl", version=VERSION, ui_version="1.9.9"
                ),
                "corrupt_init_version": _build_valid_wheel(
                    root / "bad_init.whl", version=VERSION, corrupt_init_version=True
                ),
                "case_collision": _build_valid_wheel(
                    root / "case_col.whl",
                    version=VERSION,
                    extra_entries={"maya_app/Foo.txt": b"1", "maya_app/foo.txt": b"2"},
                ),
            }

            stage_a28, seed_a28, pub_a28, _plat_a28 = _stage_minimal_production_release(root, version=VERSION, tag="a28")
            mgr = inst_mgr.InstallManager(root / "a28_data")

            def _check_all_4(whl_path: Path, tag: str) -> Dict[str, bool]:
                app_stage_m = root / f"stage_mgr_{tag}"
                app_stage_m.mkdir(parents=True, exist_ok=True)
                shutil.copy2(whl_path, app_stage_m / whl_path.name)
                try:
                    mgr._validate_installed_app_dir(app_stage_m, app_ver=VERSION)
                    c1 = True
                except Exception:
                    c1 = False
                # Consumer 2: tools.check_version_consistency._inspect_staged_release_versions
                vc_dir = root / f"stage_vc_{tag}"
                shutil.copytree(stage_a28, vc_dir)
                vc_gen = maya_core_release_pack.resolve_stage_generation_dir(vc_dir)
                app_zip = next(vc_gen.glob("maya-app-*.zip"))
                with zipfile.ZipFile(app_zip, "w", compression=zipfile.ZIP_DEFLATED) as azf:
                    azf.writestr(f"app/{whl_path.name}", whl_path.read_bytes())
                ab = app_zip.read_bytes()
                idx_vc = json.loads((vc_gen / "index.json").read_text(encoding="utf-8"))
                idx_vc["app"][VERSION]["sha256"] = hashlib.sha256(ab).hexdigest()
                idx_vc["app"][VERSION]["size"] = len(ab)
                idx_vc["app"][VERSION]["entries"] = [f"app/{whl_path.name}"]
                idx_vc.pop("signature", None)
                s_idx_vc = crypto.sign_index(idx_vc, seed_a28, force_pure_python=True)
                (vc_gen / "index.json").write_bytes(maya_core_release_pack.render_index_json(s_idx_vc))
                (vc_gen / "index.json.sig").write_text(str(s_idx_vc["signature"]) + "\n", encoding="ascii")
                with mock.patch.dict(repo_identity.PINNED_RELEASE_PUBLIC_KEYS, {"maya-v2-release-2026": pub_a28.hex()}, clear=False):
                    _, c2_f = check_version_consistency._inspect_staged_release_versions(
                        REPO_ROOT, vc_dir, VERSION, production_index=True
                    )
                c2 = len(c2_f) == 0
                c3_f, _ = check_legacy_retirement._inspect_built_package_with_hashes(REPO_ROOT, whl_path, VERSION)
                c3 = len(c3_f) == 0
                app_stage_r = root / f"stage_rp_{tag}"
                app_stage_r.mkdir(parents=True, exist_ok=True)
                shutil.copy2(whl_path, app_stage_r / whl_path.name)
                try:
                    maya_core_release_pack._collect_app_entries(app_stage_r, expected_version=VERSION)
                    c4 = True
                except Exception:
                    c4 = False
                return {"manager": c1, "version_consistency": c2, "legacy_retirement": c3, "release_pack": c4}

            self.assertEqual(
                _check_all_4(good_whl, "good"),
                {"manager": True, "version_consistency": True, "legacy_retirement": True, "release_pack": True},
            )
            for label, bad_p in bad_variants.items():
                res = _check_all_4(bad_p, label)
                self.assertEqual(
                    res,
                    {"manager": False, "version_consistency": False, "legacy_retirement": False, "release_pack": False},
                    f"A28: all 4 consumers must reject {label!r}, got {res}",
                )

    # ------------------------------------------------------------------
    # 23. P2 N12: O(N) safetensors header parse count (no O(N^2) re-parsing)
    # ------------------------------------------------------------------

    def test_p2_n12_safetensors_linear_header_parse_count(self) -> None:
        with tempfile.TemporaryDirectory(prefix="maya-r8-n12-") as td:
            mdir = Path(td) / "sharded6"
            mdir.mkdir()
            n_shards = 6
            shards: List[Path] = []
            weight_map: Dict[str, str] = {}
            for idx in range(1, n_shards + 1):
                fname = f"model-{idx:05d}-of-{n_shards:05d}.safetensors"
                tname = f"blk.{idx}.weight"
                weight_map[tname] = fname
                shards.append(
                    _make_safetensors(
                        mdir / fname,
                        tensors={tname: ("F16", [4, 4], b"\x05" * 32)},
                        metadata={"architecture": "qwen3moe"},
                    )
                )
            (mdir / "model.safetensors.index.json").write_text(
                json.dumps({"weight_map": weight_map}), encoding="utf-8"
            )

            real_parse = registry._parse_safetensors_header_and_tensors
            calls = {"n": 0}

            def _counting_parse(path: Path) -> Any:
                calls["n"] += 1
                return real_parse(path)

            with mock.patch.object(registry, "_parse_safetensors_header_and_tensors", side_effect=_counting_parse):
                ident = registry.inspect_safetensors_files_identity(shards)
            self.assertIsNotNone(ident)
            assert ident is not None
            self.assertEqual(registry.validate_model_variant(metadata=ident, require_positive_evidence=True), "qwen4moe")
            self.assertEqual(calls["n"], n_shards, f"N12: expected exactly {n_shards} header parses (O(N)), got {calls['n']}")


if __name__ == "__main__":
    unittest.main()
