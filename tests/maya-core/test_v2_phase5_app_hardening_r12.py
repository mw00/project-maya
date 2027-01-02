#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Spec: docs/maya-core/spec/test-runner.md
"""Phase 5A Application Hardening Round 12 regression suite.

Discriminating positive and negative tests closing all 15 remaining Round 11
findings (4 P0, 10 P1, 1 P2), probe_results first-line polish, and the N16
expert_cache-alone coverage check:
  01. P0 N13: Single-step atomic move (renameat2/exclusive private dir, never link+unlink),
              failed-exchange undo retains second edit, interrupted snap byte verify,
              and flat-stage no-replace for initially absent .current-generation
  02. P0 A02: Keep verified private copy through final flush/check, verify rescue link
              identity via sameopenfile/(st_dev, st_ino) against open_fd on same-size
              concurrent replacement, and retain complete file-synced rescue on dir flush EIO
  03. P0 A04: Strict JSON type check for publication_id (no str() coercion of bool/int/
              float/list/dict/null) across live pointer and receipt
  04. P0 A30: Linux single-step atomic side-move (never link+unlink) and side-move-before-
              hash-and-delete rollback for newly created files on Linux (distinct O != E != N)
  05. P1 A24: Complete ASCII unsigned decimal + multiple-of-128 validation on --kv-tail,
              full native option table including --kv-kvarn-iters, and rejection of any
              untranslated combined --opt=val spelling
  06. P1 L1 P1-05: Compare full expected distribution runtime inventory even when receipt
                   sets runtime_bundled=false; reject self-referential and conflicting
                   --bundled-runtime-dir sources
  07. P1 L1 P1-08: Require installed prefix receipt in release-evidence mode to record a
                   usable non-empty data_dir even with external launchers; keep unpacked
                   package case explicit
  08. P1 I01: Genuine Round 9 two-field pointer + separate marker migration, durable A
              pointer before exposing B on flat conversion retry, migrate_stage_layout
              retry writing missing pointer, direct-generation create_bundle lease across
              A -> B -> C, and flat-stage read protection during first conversion
  09. P1 N15: Guard path lookup together with reads; skip dependent package/index comparisons
              after schema failure (JSON array index.json, non-mapping core) with valid JSON
              and zero tracebacks via subprocess
  10. P1 N19: Direct install_from_bundle verifies every archived member on the same open ZIP
              before accepting legacy selection and promotion, charging each member once
  11. P1 N20: Shared KV set strictly aligned with maya-core/q4_kv_config.h, canonicalised
              case before emission, auto omitted at launch, unsupported literals rejected
  12. P1 N21: Single-pass template expansion for Windows .cmd files so literal $ResolvedPy
              and $ResolvedPyW inside data_dir paths are never expanded twice
  13. P1 N23: Provisioned readable lease locks allow O_RDONLY shared flock on read-only
              fresh and pre-existing stages; immutable fallback when lock absent on RO stage;
              structured JSON errors with zero tracebacks when lock cannot be obtained
  14. P1 N25: Collect installer runtime inventory inside the single bounded pass of
              check_version_consistency (one open handle, outer size rejected before reads,
              member limits stop first pass, no separate pre-gate installer scan)
  15. P2 N24: Case-insensitive Windows path comparison applied only for Windows receipts;
              Linux sibling paths differing only by case remain distinct
  16. Polish probe_results + N16 follow-up: First-line core version extraction (rejecting
      'maya-core 12.0.0\\npackage 2.0.0' for '2.0.0') and expert_cache=10**400 alone
"""

from __future__ import annotations

import base64
import errno
import hashlib
import importlib.machinery
import importlib.util
import json
import os
import re
import shutil
import stat
import struct
import subprocess
import sys
import tarfile
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
_PY_REG_DIR = REPO_ROOT / "maya-core" / "python"
if str(_PY_REG_DIR) not in sys.path:
    sys.path.insert(0, str(_PY_REG_DIR))

from maya_app import cli as maya_cli
from maya_app import config_store
from maya_app.install import crypto, manager as inst_mgr, release_index as ri, repo_identity
from maya_app.resources import (
    REQUIRED_APP_PYTHON_MODULES,
    REQUIRED_LOCALE_FILES,
    REQUIRED_MODEL_MANIFESTS,
    REQUIRED_WEB_RESOURCES,
)
from maya_app.serve import http_server, models_control
if __package__:
    from . import test_v2_phase5_app_hardening_r9 as _r9  # noqa: E402
else:
    _THIS_DIR = str(Path(__file__).resolve().parent)
    if _THIS_DIR not in sys.path:
        sys.path.insert(0, _THIS_DIR)
    import test_v2_phase5_app_hardening_r9 as _r9  # noqa: E402

check_legacy_retirement = _r9.check_legacy_retirement
check_version_consistency = _r9.check_version_consistency
maya_core_release_pack = _r9.maya_core_release_pack
_load_linux_install_module = _r9._load_linux_install_module


VERSION = (REPO_ROOT / "VERSION").read_text(encoding="utf-8").strip()


def _make_gguf(path: Path, *, arch: str = "qwen3moe", name: str = "TestModel", pad_byte: int = 0) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    kvs = [("general.architecture", arch), ("general.name", name)]
    buf = bytearray()
    buf += b"GGUF"
    buf += struct.pack("<I", 3)
    buf += struct.pack("<Q", 0)
    buf += struct.pack("<Q", len(kvs))
    for k, v in kvs:
        kb = k.encode("utf-8")
        vb = v.encode("utf-8")
        buf += struct.pack("<Q", len(kb)) + kb
        buf += struct.pack("<I", 8)
        buf += struct.pack("<Q", len(vb)) + vb
    buf += bytes([pad_byte & 0xFF]) * 64
    path.write_bytes(bytes(buf))
    return path


def _build_valid_wheel(dest: Path, *, version: str = VERSION) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    dist_info = f"maya_engine-{version}.dist-info"
    entries: Dict[str, bytes] = {}
    for rel_py in REQUIRED_APP_PYTHON_MODULES:
        entries[f"maya_app/{rel_py}"] = (REPO_ROOT / "maya_app" / rel_py).read_bytes()
    for mid in REQUIRED_MODEL_MANIFESTS:
        entries[f"maya_app/resources/models/{mid}/manifest.json"] = (
            REPO_ROOT / "maya_app" / "resources" / "models" / mid / "manifest.json"
        ).read_bytes()
    for rel_web in REQUIRED_WEB_RESOURCES:
        entries[f"maya_app/web/{rel_web}"] = (REPO_ROOT / "maya_app" / "web" / rel_web).read_bytes()
    for lf in REQUIRED_LOCALE_FILES:
        entries[f"maya_app/locales/{lf}"] = (REPO_ROOT / "maya_app" / "locales" / lf).read_bytes()
    entries[f"{dist_info}/METADATA"] = f"Metadata-Version: 2.1\nName: maya-engine\nVersion: {version}\n".encode("utf-8")
    entries[f"{dist_info}/WHEEL"] = b"Wheel-Version: 1.0\nGenerator: test\nRoot-Is-Purelib: true\nTag: py3-none-any\n"
    entries[f"{dist_info}/entry_points.txt"] = (
        b"[console_scripts]\nmaya = maya_app.launch:main\nmaya-gui = maya_app.launch:gui_main\n"
    )
    rec_lines: List[str] = []
    for rel in sorted(entries):
        raw = entries[rel]
        digest = base64.urlsafe_b64encode(hashlib.sha256(raw).digest()).rstrip(b"=").decode("ascii")
        rec_lines.append(f"{rel},sha256={digest},{len(raw)}")
    rec_lines.append(f"{dist_info}/RECORD,,")
    entries[f"{dist_info}/RECORD"] = ("\n".join(rec_lines) + "\n").encode("utf-8")
    with zipfile.ZipFile(dest, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for rel in sorted(entries):
            zf.writestr(rel, entries[rel])
    return dest


def _build_linux_payload_dir(payload_dir: Path) -> Path:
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
    packs: Sequence[str] = ("cuda13",),
    modules: Optional[Sequence[str]] = None,
    seed: Optional[bytes] = None,
    pub: Optional[bytes] = None,
    tag: str = "",
    out_dir: Optional[Path] = None,
    allow_replace: bool = False,
    app_dir: Optional[Path] = None,
) -> Tuple[Path, bytes, bytes, str, Path]:
    if seed is None or pub is None:
        seed, pub = crypto.generate_ed25519_keypair(force_pure_python=True)
    plat = ri.current_platform_id()
    elf = b"\x7fELF\x02\x01\x01\x00" + b"\x00" * 56
    uniq = tag or f"{version}_{len(packs)}"
    src_dir = root / f"stage_src_{uniq}"
    src_dir.mkdir(parents=True, exist_ok=True)
    eng_bin = src_dir / "maya-core"
    eng_bin.write_bytes(elf + uniq.encode("utf-8"))
    eng_bin.chmod(0o755)
    pack_map: Dict[str, Path] = {}
    for pid in packs:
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

    dest = out_dir if out_dir is not None else (root / f"staged_out_{uniq}")
    good_ver = subprocess.CompletedProcess([str(eng_bin), "--version"], 0, f"maya-core {version}\n", "")
    with (
        mock.patch.dict(repo_identity.PINNED_RELEASE_PUBLIC_KEYS, {"maya-v2-release-2026": pub.hex()}, clear=False),
        mock.patch("tools.check_version_consistency.subprocess.run", return_value=good_ver),
    ):
        maya_core_release_pack.stage_production_release(
            out_dir=dest,
            engine_bin=eng_bin,
            version=version,
            platform_id=plat,
            base_url=f"https://github.com/mw00/MayaEngine/releases/download/v{version}",
            signing_seed=seed,
            packs=pack_map,
            modules=mod_map,
            app_dir=app_dir,
            repo_root=REPO_ROOT,
            ed25519_backend="pure",
            enforce_version_consistency=(version == VERSION),
            allow_replace=allow_replace,
        )
    return dest, seed, pub, plat, eng_bin


def _create_signed_offline_bundle(
    stage_dir: Path,
    bundle_zip: Path,
    *,
    pub: bytes,
    version: str = VERSION,
    pack_ids: Sequence[str],
    module_ids: Sequence[str],
    pass_direct_gen_dir: bool = True,
) -> Path:
    gen_dir = maya_core_release_pack.resolve_stage_generation_dir(stage_dir)
    idx_doc = json.loads((gen_dir / "index.json").read_text(encoding="utf-8"))
    mgr = inst_mgr.InstallManager(bundle_zip.parent / f"_bundle_tmp_{bundle_zip.stem}", public_key=pub, production=True)
    return mgr.create_bundle(
        bundle_zip,
        idx_doc,
        gen_dir if pass_direct_gen_dir else stage_dir,
        public_key=pub,
        core_versions=[version],
        pack_versions={p: [version] for p in pack_ids},
        module_versions={m: [version] for m in module_ids},
    )


def _http_req(port: int, method: str, path: str, body: Optional[Dict[str, Any]] = None) -> Tuple[int, Dict[str, Any]]:
    data = json.dumps(body).encode("utf-8") if body is not None else None
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}{path}",
        data=data,
        method=method,
        headers={"Content-Type": "application/json"} if data is not None else {},
    )
    try:
        with urllib.request.urlopen(req, timeout=10.0) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        try:
            raw = exc.read().decode("utf-8")
            code = exc.code
        finally:
            exc.close()
        try:
            return code, json.loads(raw)
        except ValueError:
            return code, {"raw": raw}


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
        return None


def _chmod_tree_writable(root: Path) -> None:
    if not root.exists():
        return
    try:
        os.chmod(str(root), 0o700)
    except OSError:
        pass
    for dirpath, dirnames, filenames in os.walk(str(root)):
        try:
            os.chmod(dirpath, 0o700)
        except OSError:
            pass
        for dn in dirnames:
            try:
                os.chmod(os.path.join(dirpath, dn), 0o700)
            except OSError:
                pass
        for fn in filenames:
            try:
                os.chmod(os.path.join(dirpath, fn), 0o600)
            except OSError:
                pass


def _build_signed_linux_installer_with_runtime(
    root: Path,
    stage: Path,
    *,
    seed: bytes,
    pub: bytes,
    packs: Sequence[str] = ("cuda13",),
    runtime_files: Optional[Mapping[str, bytes]] = None,
    extra_tar_members: Optional[Sequence[Tuple[str, bytes]]] = None,
) -> Path:
    """Build a real Linux installer .sh + .sig matching build-installer.sh, with optional runtime/* entries."""
    bundle = _create_signed_offline_bundle(
        stage,
        root / "release-bundle.zip",
        pub=pub,
        version=VERSION,
        pack_ids=packs,
        module_ids=maya_core_release_pack.IN_SCOPE_MODELS,
    )
    payload_tar = root / "payload.tar.gz"
    with tarfile.open(payload_tar, "w:gz") as tf:
        tf.add(REPO_ROOT / "packaging" / "linux" / "install.py", arcname="install.py")
        tf.add(bundle, arcname="release-bundle.zip")
        app_root = REPO_ROOT / "maya_app"
        for f in sorted(app_root.rglob("*")):
            if "__pycache__" in f.parts or f.suffix in (".pyc", ".pyo"):
                continue
            if f.is_file() and not f.is_symlink():
                tf.add(f, arcname="app/maya_app/" + f.relative_to(app_root).as_posix())
        if runtime_files:
            for rel_rt, rt_bytes in sorted(runtime_files.items()):
                ti = tarfile.TarInfo(name=rel_rt)
                ti.size = len(rt_bytes)
                ti.mode = 0o755 if rel_rt.endswith("python3") else 0o644
                import io as _io

                tf.addfile(ti, _io.BytesIO(rt_bytes))
        if extra_tar_members:
            import io as _io

            for rel_m, m_bytes in extra_tar_members:
                ti = tarfile.TarInfo(name=rel_m)
                ti.size = len(m_bytes)
                ti.mode = 0o644
                tf.addfile(ti, _io.BytesIO(m_bytes))

    payload_bytes = payload_tar.read_bytes()
    payload_sha = hashlib.sha256(payload_bytes).hexdigest()
    b_txt = (REPO_ROOT / "packaging" / "linux" / "build-installer.sh").read_text(encoding="utf-8")
    body_marker = "cat >> \"$OUT_FILE\" <<'HEADER_BODY_EOF'\n"
    body_end = "\n__MAYA_PAYLOAD_BELOW__\nHEADER_BODY_EOF"
    b_start = b_txt.index(body_marker) + len(body_marker)
    b_end = b_txt.index(body_end, b_start)
    body = b_txt[b_start:b_end]
    header = (
        "#!/bin/sh\n"
        f"# MayaEngine v{VERSION} single-file per-user Linux installer (zero root/git/compiler required).\n"
        "set -eu\n"
        "export PYTHONUTF8=1\n"
        "export PYTHONIOENCODING=utf-8\n"
        "export PYTHONDONTWRITEBYTECODE=1\n"
        f'INSTALLER_VERSION="{VERSION}"\n'
        f'EXPECTED_PAYLOAD_SHA256="{payload_sha}"\n'
        f'PINNED_ED25519_PUBKEYS="{pub.hex()}"\n'
        'DEFAULT_REQUIRE_AUTH="1"\n'
        'BUILD_ALLOW_DEV="0"\n'
        + body
        + "\n__MAYA_PAYLOAD_BELOW__\n"
    ).encode("utf-8")
    inst_sh = root / f"MayaEngine-{VERSION}-linux-x86_64.sh"
    full_bytes = header + payload_bytes
    inst_sh.write_bytes(full_bytes)
    inst_sh.chmod(0o755)
    sig_bytes = crypto.sign_ed25519(seed, full_bytes, force_pure_python=True)
    (root / f"{inst_sh.name}.sig").write_text(sig_bytes.hex() + "\n", encoding="ascii")
    return inst_sh


class TestPhase5AppHardeningR12(unittest.TestCase):
    def setUp(self) -> None:
        for patcher in (
            mock.patch.object(inst_mgr.InstallManager, "_detect_gpu_vendors", return_value={"cuda"}),
            mock.patch.object(inst_mgr.InstallManager, "_detect_cuda_pack", return_value="cuda13"),
            mock.patch.object(inst_mgr.InstallManager, "_linux_rocm_available", return_value=True),
        ):
            patcher.start()
            self.addCleanup(patcher.stop)
    # ------------------------------------------------------------------
    # 01. P0 N13: Atomic single-step move, failed-exchange undo retention,
    #             interrupted snap verification, and flat-stage no-replace
    # ------------------------------------------------------------------

    def test_01_p0_n13_single_step_move_exchange_undo_snap_verify_and_flat_pointer(self) -> None:
        if os.name == "nt":
            self.skipTest("POSIX Linux packer N13 test")
        with tempfile.TemporaryDirectory(prefix="maya-r12-n13-") as td:
            root = Path(td)

            # (a) _move_aside_exclusive NEVER uses os.link+unlink on a live source (both Linux renameat2 and ENOSYS fallback)!
            #     Simulate a save-by-rename racing right at displacement and verify edited bytes survive!
            live_dir = root / "move_check"
            live_dir.mkdir()
            for mode in ("renameat2", "private_dir_fallback"):
                target_f = live_dir / f"live_{mode}.dat"
                orig_bytes = b"ORIGINAL-PACKER-BYTES-" + mode.encode("ascii")
                edit_bytes = b"USER-SAVE-BY-RENAME-EDIT-" + mode.encode("ascii")
                target_f.write_bytes(orig_bytes)

                link_calls: List[Tuple[Any, Any]] = []
                real_link = os.link
                real_r2 = maya_core_release_pack._renameat2_noreplace
                real_replace = os.replace
                raced = {"done": False}

                def _spy_link(src: Any, dst: Any, *a: Any, **kw: Any) -> Any:
                    link_calls.append((src, dst))
                    return real_link(src, dst, *a, **kw)

                def _r2_hook(src_p: Path, dst_p: Path) -> None:
                    if mode == "private_dir_fallback":
                        raise OSError(errno.ENOSYS, "simulate no renameat2")
                    # Editor atomically renames a fresh save onto target_f right before move!
                    if not raced["done"]:
                        raced["done"] = True
                        ed_tmp = live_dir / ".ed_tmp"
                        ed_tmp.write_bytes(edit_bytes)
                        real_replace(ed_tmp, target_f)
                    return real_r2(src_p, dst_p)

                def _replace_hook(src: Any, dst: Any) -> None:
                    if mode == "private_dir_fallback" and not raced["done"] and str(src) == str(target_f):
                        raced["done"] = True
                        ed_tmp = live_dir / ".ed_tmp2"
                        ed_tmp.write_bytes(edit_bytes)
                        real_replace(ed_tmp, target_f)
                    return real_replace(src, dst)

                with (
                    mock.patch("os.link", side_effect=_spy_link),
                    mock.patch.object(maya_core_release_pack, "_renameat2_noreplace", side_effect=_r2_hook),
                    mock.patch("os.replace", side_effect=_replace_hook),
                ):
                    moved = maya_core_release_pack._move_aside_exclusive(target_f, "test")

                self.assertEqual(link_calls, [], f"N13 ({mode}): _move_aside_exclusive MUST NEVER call os.link")
                self.assertTrue(raced["done"], mode)
                self.assertEqual(moved.read_bytes(), edit_bytes, f"N13 ({mode}): rename-saved edit MUST survive in moved file")
                maya_core_release_pack._cleanup_side_moved(moved, live_dir, unlink_file=True)

            # (b) Failed-exchange undo: first edit triggers swap-back; SECOND edit lands on dst_file before swap-back!
            #     Assert FIRST edit is restored at dst_file AND SECOND edit is retained intact at tmp_dst (NOT deleted)!
            st_undo = root / "stage_undo"
            _, seed_u, pub_u, plat, _ = _stage_minimal_production_release(
                root, version=VERSION, packs=("cuda13",), tag="n13u1", out_dir=st_undo
            )
            target_zip_name = f"maya-core-{VERSION}-{plat}.zip"
            target_zip = st_undo / target_zip_name
            first_edit = b"FIRST-CONCURRENT-EDIT-N13"
            second_edit = b"SECOND-CONCURRENT-EDIT-BEFORE-UNDO-N13"
            real_exch = maya_core_release_pack._exchange_files_linux
            exch_state = {"count": 0, "tmp_path": None}

            def _exch_hook(src_p: Path, dst_p: Path) -> None:
                if dst_p.name == target_zip_name:
                    exch_state["count"] += 1
                    if exch_state["count"] == 1:
                        # Inject first edit right before initial exchange!
                        tmp_e1 = st_undo / ".e1.tmp"
                        tmp_e1.write_bytes(first_edit)
                        os.replace(tmp_e1, dst_p)
                        exch_state["tmp_path"] = src_p
                    elif exch_state["count"] == 2:
                        # Inject SECOND edit onto dst_p right before undo swap-back!
                        tmp_e2 = st_undo / ".e2.tmp"
                        tmp_e2.write_bytes(second_edit)
                        os.replace(tmp_e2, dst_p)
                return real_exch(src_p, dst_p)

            with mock.patch.object(maya_core_release_pack, "_exchange_files_linux", side_effect=_exch_hook):
                with self.assertRaises(maya_core_release_pack.ReleasePackError) as cm:
                    _stage_minimal_production_release(
                        root,
                        version=VERSION,
                        packs=("cuda13",),
                        seed=seed_u,
                        pub=pub_u,
                        tag="n13u2",
                        out_dir=st_undo,
                        allow_replace=True,
                    )
            self.assertEqual(exch_state["count"], 2, exch_state)
            self.assertEqual(target_zip.read_bytes(), first_edit, "N13: first edit must be restored at dst_file")
            preserved_tmp = exch_state["tmp_path"]
            self.assertIsNotNone(preserved_tmp)
            assert preserved_tmp is not None
            self.assertTrue(preserved_tmp.is_file(), f"N13: second edit at {preserved_tmp} MUST NOT be deleted on undo")
            self.assertEqual(preserved_tmp.read_bytes(), second_edit, "N13: retained undo temp must hold exact second edit bytes")
            self.assertIn(str(preserved_tmp), str(cm.exception))

            # (c) Interrupted snapshot cleanup: late edit to allowed basename inside interrupted snap dir survives!
            st_snap = root / "stage_snap"
            _, seed_s, pub_s, _, _ = _stage_minimal_production_release(
                root, version=VERSION, packs=("cuda13",), tag="n13s1", out_dir=st_snap
            )
            (st_snap / ".current-generation").unlink()
            prior_idx_sha = hashlib.sha256((st_snap / "index.json").read_bytes()).hexdigest()
            itmp = st_snap / ".generations" / f".gen-{prior_idx_sha[:16]}.snap-cafe01"
            itmp.mkdir(parents=True)
            snap_idx = itmp / "index.json"
            shutil.copy2(st_snap / "index.json", snap_idx)
            late_snap_edit = b"LATE-OPERATOR-EDIT-INSIDE-INTERRUPTED-SNAP"
            real_write_nr_snap = maya_core_release_pack._write_file_no_replace_durable
            snap_edited = {"done": False}

            def _edit_snap_after_publish_inspect(dst_p: Path, data: bytes) -> None:
                res = real_write_nr_snap(dst_p, data)
                if dst_p == st_snap / ".current-generation" and not snap_edited["done"]:
                    snap_edited["done"] = True
                    snap_idx.write_bytes(late_snap_edit)
                return res

            with mock.patch.object(
                maya_core_release_pack, "_write_file_no_replace_durable", side_effect=_edit_snap_after_publish_inspect
            ):
                _stage_minimal_production_release(
                    root,
                    version=VERSION,
                    packs=("cuda13",),
                    seed=seed_s,
                    pub=pub_s,
                    tag="n13s2",
                    out_dir=st_snap,
                    allow_replace=True,
                )
            self.assertTrue(snap_edited["done"])
            self.assertTrue(snap_idx.is_file(), "N13: late edited file inside interrupted snap MUST survive")
            self.assertEqual(snap_idx.read_bytes(), late_snap_edit)

            # (d) Initially absent .current-generation on a flat stage: refuse intervening occupant rather than replacing it!
            st_flat = root / "stage_flat_occ"
            _, seed_fl, pub_fl, _, _ = _stage_minimal_production_release(
                root, version=VERSION, packs=("cuda13",), tag="n13fl1", out_dir=st_flat
            )
            (st_flat / ".current-generation").unlink()
            shutil.rmtree(st_flat / ".generations")
            intervening_bytes = b'{"intervening":"occupant-must-not-be-replaced"}\n'
            real_write_nr = maya_core_release_pack._write_file_no_replace_durable

            def _inject_occupant(dst_p: Path, data: bytes) -> None:
                if dst_p == st_flat / ".current-generation":
                    dst_p.write_bytes(intervening_bytes)
                return real_write_nr(dst_p, data)

            with mock.patch.object(maya_core_release_pack, "_write_file_no_replace_durable", side_effect=_inject_occupant):
                with self.assertRaises(maya_core_release_pack.ReleasePackError):
                    _stage_minimal_production_release(
                        root,
                        version=VERSION,
                        packs=("cuda13",),
                        seed=seed_fl,
                        pub=pub_fl,
                        tag="n13fl2",
                        out_dir=st_flat,
                        allow_replace=True,
                    )
            self.assertEqual(
                (st_flat / ".current-generation").read_bytes(),
                intervening_bytes,
                "N13: intervening .current-generation occupant on flat stage MUST NOT be replaced",
            )

    # ------------------------------------------------------------------
    # 02. P0 A02: Rescue identity verification on same-size replacement
    #             & retaining complete file-synced rescue on dir flush failure
    # ------------------------------------------------------------------

    def test_02_p0_a02_same_size_concurrent_replacement_and_dir_flush_retain(self) -> None:
        if os.name == "nt":
            self.skipTest("POSIX dir_fd A02 test")
        with tempfile.TemporaryDirectory(prefix="maya-r12-a02-") as td:
            root = Path(td)

            # Case A: Same-size concurrent replacement at destination right as last private link is unlinked!
            #         Rescue MUST NOT link the same-size replacement; MUST stream EXACT original bytes from open_fd!
            case_a = root / "case_same_size"
            models_a, data_a, cfg_a = case_a / "models", case_a / "data", case_a / "configs"
            for d in (models_a, data_a, cfg_a):
                d.mkdir(parents=True)
            mf1 = _make_gguf(models_a / "A02R12-00001-of-00002.gguf", arch="qwen3moe", name="A02R12", pad_byte=0x11)
            mf2 = _make_gguf(models_a / "A02R12-00002-of-00002.gguf", arch="qwen3moe", name="A02R12", pad_byte=0x22)
            orig_bytes = mf1.read_bytes()
            replacement_bytes = bytes([0xAA]) * len(orig_bytes)
            self.assertEqual(len(replacement_bytes), len(orig_bytes))
            self.assertNotEqual(replacement_bytes, orig_bytes)
            config_store.save_config(
                cfg_a / "maya-qwen4moe.json",
                {"model_id": "qwen4moe", "model_path": str(mf1), "backend": "cpu"},
                strict_scope=True,
            )
            srv_a = http_server.create_server(
                _DummyEng(),  # type: ignore[arg-type]
                host="127.0.0.1",
                port=0,
                data_dir=data_a,
                configs_dir=cfg_a,
                models_dir=models_a,
                lazy_load=True,
                require_control_session=False,
                enable_web_ui=False,
            )
            th_a = threading.Thread(target=srv_a.serve_forever, daemon=True)
            th_a.start()
            try:
                port_a = srv_a.server_address[1]
                real_rename = os.rename
                real_unlink = os.unlink
                st_a_flag = {"restore": False, "replaced": False}

                def _fail_mf2(src: Any, dst: Any, **kw: Any) -> Any:
                    if mf2.name in str(src):
                        st_a_flag["restore"] = True
                        raise OSError("simulated shard-2 failure")
                    return real_rename(src, dst, **kw)

                def _swap_same_size_on_keep_unlink(path_arg: Any, *args: Any, **kw: Any) -> None:
                    real_unlink(path_arg, *args, **kw)
                    # Trigger during Phase 1 q_name unlink and remove .maya-keep-* to exercise _rescue_from_open_fd directly!
                    if st_a_flag["restore"] and not st_a_flag["replaced"] and mf1.name in str(path_arg) and "dir_fd" in kw:
                        st_a_flag["replaced"] = True
                        for kp in list(case_a.rglob(".maya-keep-*")):
                            try:
                                real_unlink(kp)
                            except OSError:
                                pass
                        # Another writer atomically replaces mf1 with a SAME-SIZE file (different inode)!
                        rep_tmp = models_a / ".concurrent_writer.tmp"
                        rep_tmp.write_bytes(replacement_bytes)
                        os.replace(rep_tmp, mf1)

                with (
                    mock.patch("os.rename", side_effect=_fail_mf2),
                    mock.patch("os.unlink", side_effect=_swap_same_size_on_keep_unlink),
                ):
                    code_a, body_a = _http_req(
                        port_a, "POST", "/api/models/delete", {"file": "maya-qwen4moe.json", "files": True}
                    )
            finally:
                srv_a.shutdown()
                srv_a.server_close()
                th_a.join(timeout=5.0)

            self.assertTrue(st_a_flag["replaced"], st_a_flag)
            self.assertEqual(code_a, 500, body_a)
            unres_a = (body_a.get("error") or {}).get("unresolved") or body_a.get("unresolved") or []
            mf1_ent = [u for u in unres_a if str(mf1) == u.get("original")][0]
            self.assertTrue(mf1_ent["rescue_attempted"], mf1_ent)
            self.assertTrue(mf1_ent["rescue_succeeded"], mf1_ent)
            self.assertTrue(mf1_ent["quarantine_exists"], mf1_ent)
            rescued_p = Path(mf1_ent["quarantine"])
            self.assertTrue(rescued_p.is_file(), mf1_ent)
            self.assertEqual(
                rescued_p.read_bytes(),
                orig_bytes,
                "A02: rescued bytes MUST be exact ORIGINAL bytes from open_fd, NEVER the same-size replacement!",
            )
            self.assertEqual(
                mf1.read_bytes(),
                replacement_bytes,
                "A02: concurrent writer's replacement at destination MUST remain untouched!",
            )

            # Case B: Streaming rescue completes + file-fsyncs, then quarantine DIRECTORY fsync fails!
            #         The complete file-synced rescue copy MUST be retained on disk (never unlinked)!
            case_b = root / "case_dir_fsync_fail"
            models_b, data_b, cfg_b = case_b / "models", case_b / "data", case_b / "configs"
            for d in (models_b, data_b, cfg_b):
                d.mkdir(parents=True)
            bf1 = _make_gguf(models_b / "A02B-00001-of-00002.gguf", arch="qwen3moe", name="A02B", pad_byte=0x33)
            bf2 = _make_gguf(models_b / "A02B-00002-of-00002.gguf", arch="qwen3moe", name="A02B", pad_byte=0x44)
            orig_b = bf1.read_bytes()
            config_store.save_config(
                cfg_b / "maya-qwen4moe.json",
                {"model_id": "qwen4moe", "model_path": str(bf1), "backend": "cpu"},
                strict_scope=True,
            )
            srv_b = http_server.create_server(
                _DummyEng(),  # type: ignore[arg-type]
                host="127.0.0.1",
                port=0,
                data_dir=data_b,
                configs_dir=cfg_b,
                models_dir=models_b,
                lazy_load=True,
                require_control_session=False,
                enable_web_ui=False,
            )
            th_b = threading.Thread(target=srv_b.serve_forever, daemon=True)
            th_b.start()
            try:
                port_b = srv_b.server_address[1]
                real_rename_b = os.rename
                real_unlink_b = os.unlink
                real_fsync_b = os.fsync
                st_b_flag = {"restore": False, "keep_unlinked": False, "dir_fsync_failed": False}

                def _fail_bf2(src: Any, dst: Any, **kw: Any) -> Any:
                    if bf2.name in str(src):
                        st_b_flag["restore"] = True
                        raise OSError("simulated shard-2 failure")
                    return real_rename_b(src, dst, **kw)

                def _unlink_bf1_on_keep(path_arg: Any, *args: Any, **kw: Any) -> None:
                    real_unlink_b(path_arg, *args, **kw)
                    if st_b_flag["restore"] and not st_b_flag["keep_unlinked"] and bf1.name in str(path_arg) and "dir_fd" in kw:
                        st_b_flag["keep_unlinked"] = True
                        for kp in list(case_b.rglob(".maya-keep-*")):
                            try:
                                real_unlink_b(kp)
                            except OSError:
                                pass
                        if bf1.exists():
                            real_unlink_b(bf1)

                def _fail_rescue_dir_fsync(fd: int) -> None:
                    if st_b_flag["keep_unlinked"] and not st_b_flag["dir_fsync_failed"]:
                        # Only fail directory fsyncs (NOT regular file fsyncs!), and only AFTER rescue file exists!
                        fst = os.fstat(fd)
                        if stat.S_ISDIR(fst.st_mode):
                            q_rescued = list(case_b.rglob("*.rescued-*"))
                            if q_rescued:
                                st_b_flag["dir_fsync_failed"] = True
                                raise OSError(errno.EIO, "simulated rescue dir flush EIO")
                    return real_fsync_b(fd)

                with (
                    mock.patch("os.rename", side_effect=_fail_bf2),
                    mock.patch("os.unlink", side_effect=_unlink_bf1_on_keep),
                    mock.patch("os.fsync", side_effect=_fail_rescue_dir_fsync),
                ):
                    code_b, body_b = _http_req(
                        port_b, "POST", "/api/models/delete", {"file": "maya-qwen4moe.json", "files": True}
                    )
            finally:
                srv_b.shutdown()
                srv_b.server_close()
                th_b.join(timeout=5.0)

            self.assertTrue(st_b_flag["dir_fsync_failed"], st_b_flag)
            self.assertEqual(code_b, 500, body_b)
            unres_b = (body_b.get("error") or {}).get("unresolved") or body_b.get("unresolved") or []
            bf1_ent = [u for u in unres_b if str(bf1) == u.get("original")][0]
            self.assertTrue(bf1_ent["rescue_attempted"], bf1_ent)
            self.assertFalse(bf1_ent["rescue_succeeded"], "A02: dir flush uncertainty must keep rescue_succeeded=False")
            self.assertTrue(bf1_ent["quarantine_exists"], bf1_ent)
            self.assertIn("directory flush failed", str(bf1_ent.get("rescue_error") or ""), bf1_ent)
            retained_p = Path(bf1_ent["quarantine"])
            self.assertTrue(retained_p.is_file(), "A02: complete file-synced rescue copy MUST be retained on dir flush EIO")
            self.assertEqual(retained_p.read_bytes(), orig_b)

    # ------------------------------------------------------------------
    # 03. P0 A04: Strict JSON type validation for publication_id
    # ------------------------------------------------------------------

    def test_03_p0_a04_malformed_json_publication_id_types_withhold_cleanup(self) -> None:
        if os.name == "nt":
            self.skipTest("POSIX ELF staging A04 test")
        with tempfile.TemporaryDirectory(prefix="maya-r12-a04-") as td:
            root = Path(td)
            s1, seed, pub, _, _ = _stage_minimal_production_release(root, version=VERSION, packs=("cuda13",), tag="a04r12v1")
            s2, _, _, _, _ = _stage_minimal_production_release(root, version=VERSION, packs=("cuda13",), seed=seed, pub=pub, tag="a04r12v2")
            s3, _, _, _, _ = _stage_minimal_production_release(root, version=VERSION, packs=("cuda13",), seed=seed, pub=pub, tag="a04r12v3")
            b1 = _create_signed_offline_bundle(s1, root / "b1.zip", pub=pub, version=VERSION, pack_ids=("cuda13",), module_ids=maya_core_release_pack.IN_SCOPE_MODELS)
            b2 = _create_signed_offline_bundle(s2, root / "b2.zip", pub=pub, version=VERSION, pack_ids=("cuda13",), module_ids=maya_core_release_pack.IN_SCOPE_MODELS)
            b3 = _create_signed_offline_bundle(s3, root / "b3.zip", pub=pub, version=VERSION, pack_ids=("cuda13",), module_ids=maya_core_release_pack.IN_SCOPE_MODELS)

            mgr = inst_mgr.InstallManager(root / "data", public_key=pub, production=True)
            with mock.patch.dict(repo_identity.PINNED_RELEASE_PUBLIC_KEYS, {"maya-v2-release-2026": pub.hex()}, clear=False):
                mgr.install_from_bundle(b1, probe_binary=False)
                res2 = mgr.install_from_bundle(b2, probe_binary=False, activation_receipt_path=root / "rec2.json")
                receipt2 = res2.activation_receipt
                assert receipt2 is not None
                orig_doc = json.loads(mgr.active_release_path.read_text(encoding="utf-8"))

                # Every non-string or blank JSON publication_id MUST withhold cleanup!
                for bad_pid in (True, False, 0, 123, 3.14, ["pub-next"], {"id": "pub-next"}, None, "", "   "):
                    mutated = dict(orig_doc)
                    mutated["publication_id"] = bad_pid
                    mgr.active_release_path.write_bytes((json.dumps(mutated, indent=2, sort_keys=True) + "\n").encode("utf-8"))
                    out = mgr.rollback_activation_receipt(receipt2)
                    self.assertFalse(out["cleanup_authorized"], f"A04: bad publication_id={bad_pid!r} MUST withhold cleanup: {out}")
                    self.assertFalse(out["classified"], f"A04: bad publication_id={bad_pid!r} MUST not classify: {out}")
                    self.assertFalse(out["verified_supersession"], f"A04: bad publication_id={bad_pid!r}: {out}")
                    self.assertEqual(out["action"], "unverified_replacement", out)

                # Malformed non-string publication_id in the receipt itself MUST raise RollbackError!
                for bad_rec_pid in (True, 42, ["x"], {"x": 1}, None):
                    bad_rec = dict(receipt2)
                    bad_rec["publication_id"] = bad_rec_pid
                    with self.assertRaises(inst_mgr.RollbackError, msg=f"A04: malformed receipt pid {bad_rec_pid!r}"):
                        mgr.rollback_activation_receipt(bad_rec)

                # Positive control: real successor publication v3 -> cleanup authorized!
                mgr.active_release_path.write_bytes((json.dumps(orig_doc, indent=2, sort_keys=True) + "\n").encode("utf-8"))
                mgr.install_from_bundle(b3, probe_binary=False)
                ok_out = mgr.rollback_activation_receipt(receipt2)
                self.assertEqual(ok_out["action"], "skipped_newer_generation", ok_out)
                self.assertTrue(ok_out["cleanup_authorized"])
                self.assertTrue(ok_out["verified_supersession"])

    # ------------------------------------------------------------------
    # 04. P0 A30: Linux single-step move + rollback side-move for newly created files
    # ------------------------------------------------------------------

    def test_04_p0_a30_linux_single_step_move_and_rollback_new_file_side_move(self) -> None:
        if os.name == "nt":
            self.skipTest("POSIX Linux installer A30 test")
        linux_install = _load_linux_install_module()
        with tempfile.TemporaryDirectory(prefix="maya-r12-a30-") as td:
            root = Path(td)

            # (a) _move_aside_exclusive_linux NEVER uses os.link+unlink (both renameat2 and ENOSYS fallback)!
            d = root / "mv"
            d.mkdir()
            for mode in ("renameat2", "private_dir"):
                f = d / f"file_{mode}.py"
                orig_b = b"# ORIGINAL-" + mode.encode("ascii") + b"\n"
                edit_b = b"# RENAME-SAVED-EDIT-" + mode.encode("ascii") + b"\n"
                f.write_bytes(orig_b)
                link_calls: List[Any] = []
                real_r2 = linux_install._renameat2_noreplace_path
                real_rep = os.replace
                swapped = {"done": False}

                def _r2_h(src: Path, dst: Path) -> None:
                    if mode == "private_dir":
                        raise OSError(errno.ENOSYS, "no renameat2")
                    if not swapped["done"]:
                        swapped["done"] = True
                        t = d / ".ed_tmp"
                        t.write_bytes(edit_b)
                        real_rep(t, f)
                    return real_r2(src, dst)

                def _rep_h(src: Any, dst: Any) -> None:
                    if mode == "private_dir" and not swapped["done"] and str(src) == str(f):
                        swapped["done"] = True
                        t = d / ".ed_tmp2"
                        t.write_bytes(edit_b)
                        real_rep(t, f)
                    return real_rep(src, dst)

                with (
                    mock.patch("os.link", side_effect=lambda *a, **kw: link_calls.append(a)),
                    mock.patch.object(linux_install, "_renameat2_noreplace_path", side_effect=_r2_h),
                    mock.patch("os.replace", side_effect=_rep_h),
                ):
                    moved = linux_install._move_aside_exclusive_linux(f, "disp")
                self.assertEqual(link_calls, [], f"A30 ({mode}): MUST NEVER use os.link on live file")
                self.assertEqual(moved.read_bytes(), edit_b)
                linux_install._cleanup_moved_aside_linux(moved, d, unlink_file=True)

            # (b) Forward upgrade displacement AND rollback removal of a NEWLY created file with distinct O != E != N!
            payload1 = _build_linux_payload_dir(root / "p1")
            pref = root / "prefix"
            data_dir = root / "data"
            bin_dir = root / "bin"
            desk_dir = root / "desk"
            linux_install.install_maya_linux(
                payload_dir=payload1, prefix=pref, data_dir=data_dir, bin_dir=bin_dir, desktop_dir=desk_dir, probe_binary=False
            )

            # Upgrade payload2 introduces a brand-new file app/maya_app/r12_new_mod.py (planned bytes N)
            # AND replaces an existing file, then fails at desktop replacement to trigger rollback!
            payload2 = _build_linux_payload_dir(root / "p2")
            planned_new_bytes = b"# PLANNED-NEW-BYTES-N\n"
            (payload2 / "app" / "maya_app" / "r12_new_mod.py").write_bytes(planned_new_bytes)
            edited_new_bytes = b"# USER-EDITED-NEW-FILE-E\n"
            later_occupant_bytes = b"# LATER-OCCUPANT-L\n"
            new_dst = pref / "app" / "maya_app" / "r12_new_mod.py"

            # Case B1: Edit saved onto newly created file BEFORE rollback side-move -> edit E restored at new_dst!
            real_rep_chk = linux_install._replace_file_reversible_checked
            b1_state = {"triggered": False}

            def _fail_at_desk_b1(dst: Path, **kw: Any) -> Any:
                if dst.name == "maya-engine.desktop" and not b1_state["triggered"]:
                    b1_state["triggered"] = True
                    # Save distinct edit E onto the newly created file before rollback runs!
                    tmp_e = new_dst.parent / ".ed_new.tmp"
                    tmp_e.write_bytes(edited_new_bytes)
                    os.replace(tmp_e, new_dst)
                    raise RuntimeError("simulated desktop publish failure for rollback")
                return real_rep_chk(dst, **kw)

            with mock.patch.object(linux_install, "_replace_file_reversible_checked", side_effect=_fail_at_desk_b1):
                with self.assertRaises(RuntimeError) as cm_b1:
                    linux_install.install_maya_linux(
                        payload_dir=payload2, prefix=pref, data_dir=data_dir, bin_dir=bin_dir, desktop_dir=desk_dir, probe_binary=False
                    )
            self.assertTrue(b1_state["triggered"])
            self.assertEqual(new_dst.read_bytes(), edited_new_bytes, "A30: edited newly created file MUST survive rollback")
            self.assertIn("preserving modified file", str(cm_b1.exception))

            # Clean up new_dst & backups so Case B2 tests the later-occupant conflict path cleanly!
            new_dst.unlink()
            for bk in list(pref.glob(".backup-install-*")):
                shutil.rmtree(bk)

            # Case B2: Edit E is side-moved during rollback, and a LATER occupant L arrives at new_dst before restore!
            #          MUST leave L untouched at new_dst AND preserve E at a reported retained path!
            payload3 = _build_linux_payload_dir(root / "p3")
            (payload3 / "app" / "maya_app" / "r12_new_mod.py").write_bytes(planned_new_bytes)
            real_restore_nr = linux_install._restore_moved_aside_no_replace_linux
            b2_state = {"triggered": False, "later_injected": False, "retained": None}

            def _fail_at_desk_b2(dst: Path, **kw: Any) -> Any:
                if dst.name == "maya-engine.desktop" and not b2_state["triggered"]:
                    b2_state["triggered"] = True
                    tmp_e = new_dst.parent / ".ed_new2.tmp"
                    tmp_e.write_bytes(edited_new_bytes)
                    os.replace(tmp_e, new_dst)
                    raise RuntimeError("simulated desktop publish failure for rollback b2")
                return real_rep_chk(dst, **kw)

            def _inject_later_occupant(disp_p: Path, dst_p: Path, orig_par: Path) -> None:
                if dst_p == new_dst and not b2_state["later_injected"]:
                    b2_state["later_injected"] = True
                    b2_state["retained"] = disp_p
                    dst_p.write_bytes(later_occupant_bytes)
                return real_restore_nr(disp_p, dst_p, orig_par)

            with (
                mock.patch.object(linux_install, "_replace_file_reversible_checked", side_effect=_fail_at_desk_b2),
                mock.patch.object(linux_install, "_restore_moved_aside_no_replace_linux", side_effect=_inject_later_occupant),
            ):
                with self.assertRaises(RuntimeError) as cm_b2:
                    linux_install.install_maya_linux(
                        payload_dir=payload3, prefix=pref, data_dir=data_dir, bin_dir=bin_dir, desktop_dir=desk_dir, probe_binary=False
                    )
            self.assertTrue(b2_state["later_injected"])
            self.assertEqual(new_dst.read_bytes(), later_occupant_bytes, "A30: later occupant MUST NOT be replaced")
            ret_p = b2_state["retained"]
            self.assertIsNotNone(ret_p)
            assert ret_p is not None
            self.assertTrue(ret_p.is_file(), "A30: displaced edited file MUST be retained when dst is re-occupied")
            self.assertEqual(ret_p.read_bytes(), edited_new_bytes)
            self.assertIn(str(ret_p), str(cm_b2.exception))

    # ------------------------------------------------------------------
    # 05. P1 A24: --kv-tail decimal+128 validation & full native option table
    # ------------------------------------------------------------------

    def test_05_p1_a24_kv_tail_strict_128_kvarn_iters_and_reject_combined(self) -> None:
        with tempfile.TemporaryDirectory(prefix="maya-r12-a24-") as td:
            q4 = _make_gguf(Path(td) / "qwen4.gguf", arch="qwen3moe", name="Qwen4")

            # Valid expansions into separate native two-token argv entries:
            cmd = maya_cli.build_engine_command(
                Path("/usr/bin/maya-core"),
                {"model_id": "qwen4moe", "model_path": str(q4), "backend": "cpu"},
                extra_engine_args=["--kv-tail=256", "--kv-kvarn-iters=8", "--kv-prefetch=on", "--prefix-sharing=on"],
            )
            self.assertFalse(any("=" in tok and tok.startswith("-") for tok in cmd), cmd)
            self.assertEqual(cmd[cmd.index("--kv-tail") + 1], "256")
            self.assertEqual(cmd[cmd.index("--kv-kvarn-iters") + 1], "8")
            self.assertEqual(cmd[cmd.index("--kv-prefetch") + 1], "on")
            self.assertEqual(cmd[cmd.index("--prefix-sharing") + 1], "on")

            # Invalid --kv-tail spellings (underscore, non-multiple of 128, sign, non-ASCII):
            for bad_extra in (
                ["--kv-tail=1_0"],
                ["--kv-tail", "1_0"],
                ["--kv-tail=128_0"],
                ["--kv-tail", "100"],
                ["--kv-tail-tokens=64"],
                ["--kv-tail", "-128"],
                ["--kv-tail", "+128"],
                ["--kv-tail", "\u0661\u0662\u0668"],
                ["--kv-kvarn-iters=12"],
                ["--kv-kvarn-iters", "8_0"],
                ["--kv-prefetch=maybe"],
                ["--unknown-combined=123"],
                ["--kv-tail-tokens=1_28"],
            ):
                with self.assertRaises(ValueError, msg=f"A24: build_engine_command must reject {bad_extra}"):
                    maya_cli.build_engine_command(
                        Path("/usr/bin/maya-core"),
                        {"model_id": "qwen4moe", "model_path": str(q4), "backend": "cpu"},
                        extra_engine_args=bad_extra,
                    )

            # Direct validate_assembled_engine_args rejects ANY untranslated --opt=val spelling!
            for raw_bad in (
                ["--kv-kvarn-iters=8"],
                ["--kv-tail=128"],
                ["--any-untranslated=foo"],
                ["--kv-tail", "1_0"],
            ):
                with self.assertRaises(ValueError, msg=f"A24: validate_assembled_engine_args must reject {raw_bad}"):
                    maya_cli.validate_assembled_engine_args(
                        ["maya-core", "--serve", "--model", str(q4), *raw_bad],
                        model_id="qwen4moe",
                    )

    # ------------------------------------------------------------------
    # 06. P1 L1 P1-05: Tampered runtime_bundled=false, self-ref, and conflict
    # ------------------------------------------------------------------

    def test_06_p1_l1_p105_tampered_runtime_bundled_false_self_ref_and_conflict(self) -> None:
        if os.name == "nt":
            self.skipTest("POSIX Linux P1-05 test")
        linux_install = _load_linux_install_module()
        with tempfile.TemporaryDirectory(prefix="maya-r12-p105-") as td:
            root = Path(td)
            whl = _build_valid_wheel(root / f"maya_engine-{VERSION}-py3-none-any.whl", version=VERSION)
            bp_f, bp_hashes = check_legacy_retirement._inspect_built_package_with_hashes(REPO_ROOT, whl, VERSION)
            self.assertEqual(bp_f, [])

            dist_rt = root / "dist_runtime"
            (dist_rt / "python" / "bin").mkdir(parents=True)
            (dist_rt / "python" / "bin" / "python3").write_bytes(b"\x7fELF-dist-py3")
            (dist_rt / "python" / "stdlib.zip").write_bytes(b"dist-stdlib")
            rt_hashes, rt_f = check_legacy_retirement._extract_runtime_hashes_from_dir(dist_rt)
            self.assertEqual(rt_f, [])

            pref = root / "installed_prefix"
            owned: Dict[str, str] = {}
            with zipfile.ZipFile(whl, "r") as zf:
                for n in zf.namelist():
                    if n.startswith("maya_app/"):
                        op = pref / "app" / n
                        op.parent.mkdir(parents=True, exist_ok=True)
                        raw = zf.read(n)
                        op.write_bytes(raw)
                        owned[f"app/{n}"] = hashlib.sha256(raw).hexdigest()
            ub = (REPO_ROOT / "packaging" / "linux" / "install.py").read_bytes()
            (pref / "uninstall.py").write_bytes(ub)
            owned["uninstall.py"] = hashlib.sha256(ub).hexdigest()
            shutil.copytree(dist_rt, pref / "runtime")
            for rf in sorted((pref / "runtime").rglob("*")):
                if rf.is_file():
                    owned[rf.relative_to(pref).as_posix()] = hashlib.sha256(rf.read_bytes()).hexdigest()
            py_exe = str((pref / "runtime" / "python" / "bin" / "python3").resolve())
            bdir = pref / "bin"
            bdir.mkdir(parents=True)
            mb = linux_install._render_shim(app_dir=pref / "app", data_dir=pref, python_exe=py_exe, entry="main").encode("utf-8")
            gb = linux_install._render_shim(app_dir=pref / "app", data_dir=pref, python_exe=py_exe, entry="gui_main").encode("utf-8")
            (bdir / "maya").write_bytes(mb)
            (bdir / "maya-gui").write_bytes(gb)
            owned["bin/maya"] = hashlib.sha256(mb).hexdigest()
            owned["bin/maya-gui"] = hashlib.sha256(gb).hexdigest()
            manifest = {
                "schema": 4,
                "version": VERSION,
                "platform": "linux",
                "prefix": str(pref),
                "data_dir": str(pref),
                "bin_dir": str(bdir),
                "python_exe": py_exe,
                "runtime_bundled": True,
                "owned_file_hashes": owned,
            }
            (pref / "install_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

            # Positive control: intact prefix + independent dist runtime passes!
            f_ok, _ = check_legacy_retirement.inspect_installed_tree(
                pref, REPO_ROOT, canonical_version=VERSION, expected_package_hashes=bp_hashes, expected_runtime_hashes=rt_hashes
            )
            self.assertEqual(f_ok, [], f_ok)

            # (a) Remove ENTIRE runtime/ directory + strip runtime/* receipt rows + flip runtime_bundled=False!
            shutil.rmtree(pref / "runtime")
            tampered_man = dict(manifest)
            tampered_man["runtime_bundled"] = False
            tampered_man["owned_file_hashes"] = {k: v for k, v in owned.items() if not k.startswith("runtime/")}
            (pref / "install_manifest.json").write_text(json.dumps(tampered_man), encoding="utf-8")
            f_switched_off, _ = check_legacy_retirement.inspect_installed_tree(
                pref, REPO_ROOT, canonical_version=VERSION, expected_package_hashes=bp_hashes, expected_runtime_hashes=rt_hashes
            )
            kinds = {f["kind"] for f in f_switched_off}
            self.assertIn("install_receipt_runtime_mismatch", kinds, f_switched_off)
            self.assertIn("missing_runtime_file", kinds, f_switched_off)
            self.assertIn("install_receipt_missing_output", kinds, f_switched_off)

            # (b) Self-referential --bundled-runtime-dir pointing inside installed_tree MUST be rejected!
            shutil.copytree(dist_rt, pref / "runtime")
            (pref / "install_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
            hy_self, _, _, _ = check_legacy_retirement._check_hygiene_detailed(
                REPO_ROOT,
                release_mode=True,
                built_package=whl,
                installed_tree=pref,
                bundled_runtime_dir=pref / "runtime",
            )
            self.assertTrue(any(f["kind"] == "self_referential_runtime_dir" for f in hy_self), hy_self)

            # (c) Conflicting --bundled-runtime-dir vs --linux-installer MUST be rejected!
            stage, seed, pub, _, eng_bin = _stage_minimal_production_release(
                root, version=VERSION, packs=("cuda13",), tag="p105c", app_dir=REPO_ROOT / "maya_app"
            )
            inst_sh = _build_signed_linux_installer_with_runtime(
                root,
                stage,
                seed=seed,
                pub=pub,
                runtime_files={"runtime/python/bin/python3": b"\x7fELF-installer-py3"},
            )
            other_rt = root / "other_rt"
            (other_rt / "python" / "bin").mkdir(parents=True)
            (other_rt / "python" / "bin" / "python3").write_bytes(b"\x7fELF-CONFLICTING-py3")
            good_ver = subprocess.CompletedProcess([str(eng_bin), "--version"], 0, f"maya-core {VERSION}\n", "")
            with (
                mock.patch.dict(repo_identity.PINNED_RELEASE_PUBLIC_KEYS, {"maya-v2-release-2026": pub.hex()}, clear=False),
                mock.patch("tools.check_version_consistency.subprocess.run", return_value=good_ver),
            ):
                hy_conf, _, _, _ = check_legacy_retirement._check_hygiene_detailed(
                    REPO_ROOT,
                    release_mode=True,
                    built_package=whl,
                    installed_tree=pref,
                    staged_release_dir=stage,
                    core_bin=eng_bin,
                    linux_installer=inst_sh,
                    bundled_runtime_dir=other_rt,
                    public_key=pub,
                )
            self.assertTrue(any(f["kind"] == "conflicting_runtime_inventory" for f in hy_conf), hy_conf)

    # ------------------------------------------------------------------
    # 07. P1 L1 P1-08: Missing/blank data_dir in receipt with external launchers
    # ------------------------------------------------------------------

    def test_07_p1_l1_p108_missing_data_dir_with_external_launchers_rejected(self) -> None:
        if os.name == "nt":
            self.skipTest("POSIX Linux P1-08 test")
        with tempfile.TemporaryDirectory(prefix="maya-r12-p108-") as td:
            root = Path(td)
            whl = _build_valid_wheel(root / f"maya_engine-{VERSION}-py3-none-any.whl", version=VERSION)
            bp_f, bp_hashes = check_legacy_retirement._inspect_built_package_with_hashes(REPO_ROOT, whl, VERSION)
            self.assertEqual(bp_f, [])

            # Stage and install active release into separate data root B!
            stage, seed, pub, _, _ = _stage_minimal_production_release(root, version=VERSION, packs=("cuda13",), tag="p108r12")
            bundle = _create_signed_offline_bundle(
                stage, root / "b.zip", pub=pub, version=VERSION, pack_ids=("cuda13",), module_ids=maya_core_release_pack.IN_SCOPE_MODELS
            )
            data_b = root / "data_B"
            with mock.patch.dict(repo_identity.PINNED_RELEASE_PUBLIC_KEYS, {"maya-v2-release-2026": pub.hex()}, clear=False):
                mgr = inst_mgr.InstallManager(data_b, public_key=pub, production=True)
                mgr.install_from_bundle(bundle, probe_binary=False)
            gen_dir = maya_core_release_pack.resolve_stage_generation_dir(stage)
            s_doc = json.loads((gen_dir / "index.json").read_text(encoding="utf-8"))
            stage_idx_sha = hashlib.sha256(crypto.canonical_json_bytes(s_doc)).hexdigest()

            # Prefix A with launchers & desktop OUTSIDE prefix A, and MISSING data_dir in install_manifest.json!
            pref_a = root / "prefix_A"
            ext_bin = root / "external_bin"
            ext_desk = root / "external_desk"
            ext_bin.mkdir()
            ext_desk.mkdir()
            owned: Dict[str, str] = {}
            with zipfile.ZipFile(whl, "r") as zf:
                for n in zf.namelist():
                    if n.startswith("maya_app/"):
                        op = pref_a / "app" / n
                        op.parent.mkdir(parents=True, exist_ok=True)
                        raw = zf.read(n)
                        op.write_bytes(raw)
                        owned[f"app/{n}"] = hashlib.sha256(raw).hexdigest()
            ub = (REPO_ROOT / "packaging" / "linux" / "install.py").read_bytes()
            (pref_a / "uninstall.py").write_bytes(ub)
            owned["uninstall.py"] = hashlib.sha256(ub).hexdigest()

            for bad_dd in (None, "", "   "):
                man: Dict[str, Any] = {
                    "schema": 4,
                    "version": VERSION,
                    "platform": "linux",
                    "prefix": str(pref_a),
                    "bin_dir": str(ext_bin),
                    "desktop_entry": str(ext_desk / "maya-engine.desktop"),
                    "python_exe": sys.executable,
                    "runtime_bundled": False,
                    "owned_file_hashes": owned,
                }
                if bad_dd is not None:
                    man["data_dir"] = bad_dd
                (pref_a / "install_manifest.json").write_text(json.dumps(man), encoding="utf-8")
                with mock.patch.dict(repo_identity.PINNED_RELEASE_PUBLIC_KEYS, {"maya-v2-release-2026": pub.hex()}, clear=False):
                    f_missing, _ = check_legacy_retirement.inspect_installed_tree(
                        pref_a,
                        REPO_ROOT,
                        canonical_version=VERSION,
                        expected_package_hashes=bp_hashes,
                        data_dir=data_b,
                        public_key=pub,
                        expected_staged_index_sha256=stage_idx_sha,
                        require_stage_release_binding=True,
                    )
                self.assertTrue(
                    any(f["kind"] == "install_receipt_missing_data_dir" for f in f_missing),
                    f"L1 P1-08: missing/blank data_dir={bad_dd!r} with external launchers MUST fail: {f_missing}",
                )

            # Positive control 1: Prefix A with matching recorded data_dir == data_b PASSES!
            man_ok = {
                "schema": 4,
                "version": VERSION,
                "platform": "linux",
                "prefix": str(pref_a),
                "data_dir": str(data_b),
                "bin_dir": str(ext_bin),
                "desktop_entry": str(ext_desk / "maya-engine.desktop"),
                "python_exe": sys.executable,
                "runtime_bundled": False,
                "owned_file_hashes": owned,
            }
            (pref_a / "install_manifest.json").write_text(json.dumps(man_ok), encoding="utf-8")
            with mock.patch.dict(repo_identity.PINNED_RELEASE_PUBLIC_KEYS, {"maya-v2-release-2026": pub.hex()}, clear=False):
                f_ok, _ = check_legacy_retirement.inspect_installed_tree(
                    pref_a,
                    REPO_ROOT,
                    canonical_version=VERSION,
                    expected_package_hashes=bp_hashes,
                    data_dir=data_b,
                    public_key=pub,
                    expected_staged_index_sha256=stage_idx_sha,
                    require_stage_release_binding=True,
                )
            self.assertEqual(f_ok, [], f_ok)

            # Positive control 2: Plain extracted package (NO install_manifest.json) with explicit data_dir=data_b PASSES!
            unpacked = root / "unpacked_wheel"
            with zipfile.ZipFile(whl, "r") as zf:
                zf.extractall(unpacked)
            with mock.patch.dict(repo_identity.PINNED_RELEASE_PUBLIC_KEYS, {"maya-v2-release-2026": pub.hex()}, clear=False):
                f_unp, _ = check_legacy_retirement.inspect_installed_tree(
                    unpacked,
                    REPO_ROOT,
                    canonical_version=VERSION,
                    expected_package_hashes=bp_hashes,
                    data_dir=data_b,
                    public_key=pub,
                    expected_staged_index_sha256=stage_idx_sha,
                    require_stage_release_binding=True,
                )
            self.assertEqual(f_unp, [], f_unp)

    # ------------------------------------------------------------------
    # 08. P1 I01: Real Round 9 two-field pointer, interrupted conversion retry,
    #             direct-gen create_bundle lease across A->B->C, flat-read protection
    # ------------------------------------------------------------------

    def test_08_p1_i01_round9_pointer_interrupted_conversion_and_bundle_leases(self) -> None:
        if os.name == "nt":
            self.skipTest("POSIX ELF staging I01 test")
        with tempfile.TemporaryDirectory(prefix="maya-r12-i01-") as td:
            root = Path(td)

            # (a) Genuine Round 9 two-field pointer ({generation_id, dir}) + separate .maya-release-stage.json marker!
            r9_dir = root / "r9_genuine"
            _, seed_r9, pub_r9, _, _ = _stage_minimal_production_release(root, version=VERSION, packs=("cuda13",), tag="r9gen", out_dir=r9_dir)
            shutil.rmtree(r9_dir / ".generations")
            idx_sha = hashlib.sha256((r9_dir / "index.json").read_bytes()).hexdigest()
            gen_id = idx_sha[:16]
            top_files = sorted(p.name for p in r9_dir.iterdir() if p.is_file())
            r9_marker = {
                "schema": 1,
                "packer": "maya_core_release_pack",
                "generation_id": gen_id,
                "owned_files": sorted(set(top_files) | {".maya-release-stage.json", ".current-generation"}),
            }
            r9_ptr = {"generation_id": gen_id, "dir": f".generations/gen-{gen_id}"}
            (r9_dir / ".maya-release-stage.json").write_text(json.dumps(r9_marker, indent=2, sort_keys=True) + "\n", encoding="utf-8")
            (r9_dir / ".current-generation").write_text(json.dumps(r9_ptr, sort_keys=True) + "\n", encoding="utf-8")

            # Reader rejects missing gen dir; migrate_stage_layout verifies identity and upgrades cleanly!
            with self.assertRaises(maya_core_release_pack.ReleasePackError):
                maya_core_release_pack.resolve_stage_generation_dir(r9_dir)
            mig_dir = maya_core_release_pack.migrate_stage_layout(r9_dir)
            self.assertEqual(maya_core_release_pack.resolve_stage_generation_dir(r9_dir), mig_dir)

            # Negative control: unexplained missing generation (Round 9 pointer with wrong generation_id) -> REFUSED!
            shutil.rmtree(r9_dir / ".generations")
            bad_r9_ptr = {"generation_id": "0" * 16, "dir": ".generations/gen-" + ("0" * 16)}
            (r9_dir / ".current-generation").write_text(json.dumps(bad_r9_ptr, sort_keys=True) + "\n", encoding="utf-8")
            with self.assertRaises(maya_core_release_pack.ReleasePackError):
                maya_core_release_pack.migrate_stage_layout(r9_dir)

            # (b) Interrupted flat-stage conversion failing when flushing .generations after exposing B ->
            #     pointer ALREADY durably points to A, and retry succeeds leaving valid pointer to B!
            flat_conv = root / "flat_conv"
            _, seed_fc, pub_fc, _, _ = _stage_minimal_production_release(root, version=VERSION, packs=("cuda13",), tag="fcA", out_dir=flat_conv)
            (flat_conv / ".current-generation").unlink()
            shutil.rmtree(flat_conv / ".generations")
            real_fsync_dir = inst_mgr._fsync_dir
            fc_state = {"failed": False}

            def _fail_gens_flush_after_b(d: Path) -> None:
                # Fail on the flush of .generations AFTER B was renamed in (i.e. >= 2 gen dirs exist)!
                if d == flat_conv / ".generations" and not fc_state["failed"]:
                    gen_dirs = [c for c in d.iterdir() if c.is_dir() and c.name.startswith("gen-")]
                    if len(gen_dirs) >= 2:
                        fc_state["failed"] = True
                        raise OSError(errno.EIO, "simulated crash flushing .generations after exposing B")
                return real_fsync_dir(d)

            with mock.patch.object(inst_mgr, "_fsync_dir", side_effect=_fail_gens_flush_after_b):
                with self.assertRaises(OSError):
                    _stage_minimal_production_release(
                        root, version=VERSION, packs=("cuda13",), seed=seed_fc, pub=pub_fc, tag="fcB", out_dir=flat_conv, allow_replace=True
                    )
            self.assertTrue(fc_state["failed"])
            # Durable pointer to A MUST already exist and resolve cleanly!
            self.assertTrue((flat_conv / ".current-generation").is_file())
            resolved_a = maya_core_release_pack.resolve_stage_generation_dir(flat_conv)
            self.assertTrue((resolved_a / "index.json").is_file())
            # Retry MUST recover cleanly and switch pointer to B!
            _stage_minimal_production_release(
                root, version=VERSION, packs=("cuda13",), seed=seed_fc, pub=pub_fc, tag="fcB_retry", out_dir=flat_conv, allow_replace=True
            )
            resolved_b = maya_core_release_pack.resolve_stage_generation_dir(flat_conv)
            self.assertNotEqual(resolved_b, resolved_a)

            # Also verify migrate_stage_layout retry after crash before writing .current-generation writes missing pointer!
            mig_retry = root / "mig_retry"
            _stage_minimal_production_release(root, version=VERSION, packs=("cuda13",), tag="mr1", out_dir=mig_retry)
            (mig_retry / ".current-generation").unlink()
            # Keep .generations/gen-<id> intact (exact state of a crash right before writing .current-generation)!
            mig_out = maya_core_release_pack.migrate_stage_layout(mig_retry)
            self.assertTrue((mig_retry / ".current-generation").is_file(), "I01: retry of migrate_stage_layout MUST write missing pointer")
            self.assertEqual(maya_core_release_pack.resolve_stage_generation_dir(mig_retry), mig_out)

            # (c) Manager create_bundle given a DIRECT generation path holds a reader lease across BOTH switches (A -> B -> C)!
            st_bnd = root / "stage_bundle_direct"
            _, seed_b, pub_b, _, _ = _stage_minimal_production_release(root, version=VERSION, packs=("cuda13",), tag="bndA", out_dir=st_bnd)
            gen_a_dir = maya_core_release_pack.resolve_stage_generation_dir(st_bnd)
            idx_a = json.loads((gen_a_dir / "index.json").read_text(encoding="utf-8"))
            mgr_b = inst_mgr.InstallManager(root / "bnd_mgr", public_key=pub_b, production=True)
            real_resolve_src = mgr_b._resolve_artifact_source
            switches_done = {"done": False}

            def _switch_bc_mid_bundle(*args: Any, **kwargs: Any) -> Path:
                if not switches_done["done"]:
                    switches_done["done"] = True
                    # Publish B AND C while create_bundle is actively reading from direct gen_a_dir!
                    _stage_minimal_production_release(
                        root, version=VERSION, packs=("cuda13",), seed=seed_b, pub=pub_b, tag="bndB", out_dir=st_bnd, allow_replace=True
                    )
                    _stage_minimal_production_release(
                        root, version=VERSION, packs=("cuda13",), seed=seed_b, pub=pub_b, tag="bndC", out_dir=st_bnd, allow_replace=True
                    )
                return real_resolve_src(*args, **kwargs)

            with mock.patch.object(mgr_b, "_resolve_artifact_source", side_effect=_switch_bc_mid_bundle):
                out_bundle = mgr_b.create_bundle(
                    root / "direct_gen_a.zip",
                    idx_a,
                    gen_a_dir,  # Direct generation path!
                    public_key=pub_b,
                    core_versions=[VERSION],
                    pack_versions={"cuda13": [VERSION]},
                    module_versions={m: [VERSION] for m in maya_core_release_pack.IN_SCOPE_MODELS},
                )
            self.assertTrue(switches_done["done"])
            self.assertTrue(gen_a_dir.is_dir(), "I01: direct generation path MUST stay alive across B->C during create_bundle")
            vres = mgr_b.verify_bundle(out_bundle, public_key=pub_b)
            self.assertTrue(vres["ok"], vres)

            # (d) Flat-stage reads protected during first conversion!
            flat_ro_lock = root / "flat_protected"
            _, seed_fp, pub_fp, _, _ = _stage_minimal_production_release(root, version=VERSION, packs=("cuda13",), tag="fpA", out_dir=flat_ro_lock)
            (flat_ro_lock / ".current-generation").unlink()
            shutil.rmtree(flat_ro_lock / ".generations")
            orig_flat_idx = (flat_ro_lock / "index.json").read_bytes()
            with maya_core_release_pack.acquire_stage_generation_lease(flat_ro_lock) as leased_flat:
                self.assertEqual(leased_flat, flat_ro_lock)
                with self.assertRaises(maya_core_release_pack.ReleasePackError):
                    _stage_minimal_production_release(
                        root, version=VERSION, packs=("cuda13",), seed=seed_fp, pub=pub_fp, tag="fpB", out_dir=flat_ro_lock, allow_replace=True
                    )
                self.assertEqual((flat_ro_lock / "index.json").read_bytes(), orig_flat_idx)
            # After reader lease ends, first conversion succeeds cleanly!
            _stage_minimal_production_release(
                root, version=VERSION, packs=("cuda13",), seed=seed_fp, pub=pub_fp, tag="fpB2", out_dir=flat_ro_lock, allow_replace=True
            )
            self.assertTrue((flat_ro_lock / ".current-generation").is_file())

    # ------------------------------------------------------------------
    # 09. P1 N15: Guard lookup+read & skip dependent comparisons on schema error
    # ------------------------------------------------------------------

    def test_09_p1_n15_json_array_and_non_mapping_core_and_permission_lookup(self) -> None:
        with tempfile.TemporaryDirectory(prefix="maya-r12-n15-") as td:
            root = Path(td)
            whl = _build_valid_wheel(root / f"maya_engine-{VERSION}-py3-none-any.whl", version=VERSION)
            inst_dir = root / "inst_dir"
            with zipfile.ZipFile(whl, "r") as zf:
                zf.extractall(inst_dir)

            # (a) Subprocess test: JSON array index.json AND non-mapping 'core' -> rc!=0, valid JSON, ZERO tracebacks!
            for label, payload_txt in (
                ("array_index", "[]\n"),
                ("string_core", '{"schema":2,"core":"not-a-dict","app":"not-a-dict"}\n'),
            ):
                bad_stage = root / f"stage_{label}"
                bad_stage.mkdir()
                (bad_stage / "index.json").write_text(payload_txt, encoding="utf-8")
                proc = subprocess.run(
                    [
                        sys.executable,
                        "-B",
                        str(REPO_ROOT / "tools" / "check_legacy_retirement.py"),
                        "--root",
                        str(REPO_ROOT),
                        "--release-mode",
                        "--built-package",
                        str(whl),
                        "--installed-tree",
                        str(inst_dir),
                        "--staged-release-dir",
                        str(bad_stage),
                        "--json",
                    ],
                    capture_output=True,
                    text=True,
                    check=False,
                )
                self.assertNotEqual(proc.returncode, 0, f"N15 ({label}): must exit non-zero")
                self.assertNotIn("Traceback", proc.stderr, f"N15 ({label}): stderr traceback: {proc.stderr}")
                self.assertNotIn("AttributeError", proc.stderr, f"N15 ({label}): AttributeError: {proc.stderr}")
                rep = json.loads(proc.stdout)
                self.assertFalse(rep["passed"], rep)
                self.assertTrue(rep["hygiene_findings"], rep)

            # (b) PermissionError raised from Path.is_file() during reference path lookup -> structured read_error!
            fake_pref = root / "fake_pref"
            fake_pref.mkdir()
            real_is_file = Path.is_file

            def _perm_on_ref_lookup(self_p: Path) -> bool:
                if self_p.name in ("install.py", "uninstall.ps1", "launcher.pyw", "install-per-user.ps1"):
                    raise PermissionError("simulated inaccessible reference parent directory")
                return real_is_file(self_p)

            with mock.patch.object(Path, "is_file", _perm_on_ref_lookup):
                _, f_lin = check_legacy_retirement._derive_expected_distribution_static_hashes(
                    REPO_ROOT, fake_pref, {"platform": "linux", "owned_file_hashes": {}}
                )
                _, f_win = check_legacy_retirement._derive_expected_distribution_static_hashes(
                    REPO_ROOT,
                    fake_pref,
                    {
                        "platform": "windows",
                        "data_dir": r"D:\Data",
                        "python_exe": r"C:\Py\python.exe",
                        "owned_file_hashes": {},
                    },
                )
            self.assertTrue(any(f["kind"] == "read_error" for f in f_lin), f_lin)
            self.assertTrue(any(f["kind"] == "read_error" for f in f_win), f_win)

    # ------------------------------------------------------------------
    # 10. P1 N19: Direct install_from_bundle verifies ALL archived members once
    # ------------------------------------------------------------------

    def test_10_p1_n19_direct_install_from_bundle_verifies_damaged_older_member_once(self) -> None:
        with tempfile.TemporaryDirectory(prefix="maya-r12-n19-") as td:
            root = Path(td)
            seed, pub = crypto.generate_ed25519_keypair(force_pure_python=True)
            plat = ri.current_platform_id()

            def _make_mod_zip(zp: Path, body: bytes) -> Tuple[Path, str, int]:
                man_bytes = (REPO_ROOT / "maya_app" / "resources" / "models" / "qwen4moe" / "manifest.json").read_bytes()
                with zipfile.ZipFile(zp, "w") as zf:
                    zf.writestr("modules/qwen4moe/manifest.json", man_bytes)
                    zf.writestr("modules/qwen4moe/lib.bin", body)
                raw = zp.read_bytes()
                return zp, hashlib.sha256(raw).hexdigest(), len(raw)

            z1, sha1, sz1 = _make_mod_zip(root / "m1.zip", b"v1-old-payload-AAAA")
            z2, sha2, sz2 = _make_mod_zip(root / "m2.zip", b"v2-new-payload-BBBB")

            idx_unsigned = {
                "schema": 1,
                "platform": plat,
                "repo": repo_identity.CANONICAL_REPO_SLUG,
                "public_key": pub.hex(),
                "modules": {
                    "qwen4moe": {
                        "latest": "2.0.0",
                        "1.0.0": {"filename": "maya-module-qwen4moe-1.0.0.zip", "sha256": sha1, "size": sz1},
                        "2.0.0": {"filename": "maya-module-qwen4moe-2.0.0.zip", "sha256": sha2, "size": sz2},
                    }
                },
            }
            idx_signed = crypto.sign_index(idx_unsigned, seed, force_pure_python=True)

            creator = inst_mgr.InstallManager(root / "creator_data", public_key=pub, production=False)
            bundle_ok = creator.create_bundle(
                root / "legacy_multi_ok.zip",
                idx_signed,
                {("module", "qwen4moe", "1.0.0"): z1, ("module", "qwen4moe", "2.0.0"): z2},
                public_key=pub,
                module_versions={"qwen4moe": ["1.0.0", "2.0.0"]},
            )

            # Same-length content damage ONLY to older version 1.0.0 while keeping newer 2.0.0 and manifest unchanged!
            bundle_dmg = root / "legacy_multi_dmg.zip"
            with zipfile.ZipFile(bundle_ok, "r") as zin, zipfile.ZipFile(bundle_dmg, "w") as zout:
                for info in zin.infolist():
                    raw = zin.read(info.filename)
                    if "/1.0.0/" in info.filename:
                        raw = bytes([raw[0] ^ 0xFF]) + raw[1:]
                        self.assertEqual(len(raw), sz1)
                    zout.writestr(info, raw)

            # 1) Direct install_from_bundle on damaged bundle MUST FAIL before promotion!
            dmg_data = root / "install_dmg_data"
            mgr_dmg = inst_mgr.InstallManager(dmg_data, public_key=pub, production=False)
            with self.assertRaises(inst_mgr.BundleError, msg="N19: damaged older legacy member MUST fail direct install_from_bundle"):
                mgr_dmg.install_from_bundle(bundle_dmg, public_key=pub, probe_binary=False)
            self.assertFalse((dmg_data / "modules").exists(), "N19: nothing may be promoted on damaged bundle")
            self.assertFalse((dmg_data / "active_release.json").exists())

            # 2) Intact bundle succeeds AND reads each archived artifact member EXACTLY ONCE!
            ok_data = root / "install_ok_data"
            mgr_ok = inst_mgr.InstallManager(ok_data, public_key=pub, production=False)
            opened_artifacts: List[str] = []
            real_zf_open = zipfile.ZipFile.open

            def _spy_open(self_zf: zipfile.ZipFile, name: Any, mode: str = "r", *a: Any, **kw: Any) -> Any:
                fname = name.filename if isinstance(name, zipfile.ZipInfo) else str(name)
                if fname.startswith("artifacts/"):
                    opened_artifacts.append(fname)
                return real_zf_open(self_zf, name, mode, *a, **kw)

            with mock.patch.object(zipfile.ZipFile, "open", _spy_open):
                res = mgr_ok.install_from_bundle(bundle_ok, public_key=pub, probe_binary=False)
            self.assertEqual(len(res.modules), 1)
            self.assertEqual(res.modules[0].version, "2.0.0")
            # Each of the 2 archived members (1.0.0 unselected + 2.0.0 selected) was opened EXACTLY ONCE!
            self.assertEqual(len(opened_artifacts), 2, opened_artifacts)
            self.assertEqual(len(set(opened_artifacts)), 2, opened_artifacts)

    # ------------------------------------------------------------------
    # 11. P1 N20: Shared KV set aligned with q4_kv_config.h, case-canonicalised,
    #             auto omitted, unsupported literals rejected
    # ------------------------------------------------------------------

    def test_11_p1_n20_kv_aligned_with_q4_kv_config_canonical_and_auto_omitted(self) -> None:
        # Cross-verify against maya-core/q4_kv_config.h literal values!
        kv_hdr = (REPO_ROOT / "maya-core" / "q4_kv_config.h").read_text(encoding="utf-8")
        expected_native = {
            "f16", "fp16", "f32", "q8", "int8", "q4", "q4_0", "k8v4",
            "nvfp4", "mla_fp4", "mlafp4", "rq4", "seal4",
            "kvarn2", "kvarn3", "kvarn4", "kvarn5", "kvarn6", "kvarn7", "kvarn8",
        }
        for tok in ("f16", "fp16", "f32", "q8", "int8", "q4_0", "q4", "k8v4", "nvfp4", "mla_fp4", "mlafp4", "rq4", "seal4", "kvarn"):
            self.assertIn(f'"{tok}"', kv_hdr)
        self.assertEqual(set(config_store.NATIVE_SERVE_KV_VALUES), expected_native)
        self.assertEqual(set(config_store.SUPPORTED_KV_VALUES), expected_native | {"auto"})

        with tempfile.TemporaryDirectory(prefix="maya-r12-n20-") as td:
            root = Path(td)
            cfg_dir = root / "configs"
            cfg_dir.mkdir()
            q4 = _make_gguf(root / "qwen4.gguf", arch="qwen3moe", name="Qwen4")

            # 1) Unsupported literals (bf16, q8_0, fp8, tq3) MUST be rejected EVERYWHERE!
            for bad_kv in ("bf16", "q8_0", "fp8", "tq3", "BF16", "Q8_0"):
                with self.assertRaises(config_store.ConfigStoreError, msg=f"N20: config_store must reject {bad_kv}"):
                    config_store.save_config(
                        cfg_dir / f"bad-{bad_kv}.json",
                        {"model_id": "qwen4moe", "model_path": str(q4), "backend": "cpu", "settings": {"kv": bad_kv}},
                        strict_scope=True,
                    )
                with self.assertRaises(ValueError, msg=f"N20: cli must reject {bad_kv}"):
                    maya_cli.build_engine_command(
                        Path("/usr/bin/maya-core"),
                        {"model_id": "qwen4moe", "model_path": str(q4), "kv": bad_kv},
                    )
                with self.assertRaises(ValueError, msg=f"N20: validate_assembled must reject {bad_kv}"):
                    maya_cli.validate_assembled_engine_args(
                        ["maya-core", "--serve", "--model", str(q4), "--kv", bad_kv],
                        model_id="qwen4moe",
                    )

            # 2) Uppercase valid literal 'F32' canonicalises to lowercase 'f32' before emission!
            cmd_f32 = maya_cli.build_engine_command(
                Path("/usr/bin/maya-core"),
                {"model_id": "qwen4moe", "model_path": str(q4), "kv": "F32"},
            )
            self.assertEqual(cmd_f32[cmd_f32.index("--kv") + 1], "f32")
            # Raw uppercase 'F32' or 'auto' directly in final argv MUST be rejected by validate_assembled_engine_args!
            for raw_bad_kv in ("F32", "auto"):
                with self.assertRaises(ValueError):
                    maya_cli.validate_assembled_engine_args(
                        ["maya-core", "--serve", "--model", str(q4), "--kv", raw_bad_kv],
                        model_id="qwen4moe",
                    )

            # 3) 'auto' accepted in config_store & ModelsController, and OMITTED (--kv absent) in command!
            auto_cfg = cfg_dir / "maya-qwen4moe.json"
            config_store.save_config(
                auto_cfg,
                {"model_id": "qwen4moe", "model_path": str(q4), "backend": "cpu", "settings": {"kv": "auto"}},
                strict_scope=True,
            )
            cmd_auto = maya_cli.build_engine_command(
                Path("/usr/bin/maya-core"),
                {"model_id": "qwen4moe", "model_path": str(q4), "kv": "auto"},
            )
            self.assertNotIn("--kv", cmd_auto)
            ctrl = models_control.ModelsController(
                active_model_id="qwen4moe", active_file="maya-qwen4moe.json", configs_dir=cfg_dir, data_dir=root
            )
            ent = ctrl.list_models()["models"][0]
            self.assertTrue(ent["ok"], ent)
            self.assertNotIn("--kv", ent["command"]["args"], ent)

            # 4) Every single value in NATIVE_SERVE_KV_VALUES builds a valid serve command!
            for kv_v in sorted(config_store.NATIVE_SERVE_KV_VALUES):
                c = maya_cli.build_engine_command(
                    Path("/usr/bin/maya-core"),
                    {"model_id": "qwen4moe", "model_path": str(q4), "kv": kv_v},
                )
                self.assertEqual(c[c.index("--kv") + 1], kv_v)

    # ------------------------------------------------------------------
    # 12. P1 N21: Single-pass Windows .cmd template expansion with literal placeholders
    # ------------------------------------------------------------------

    def test_12_p1_n21_single_pass_win_cmd_template_literal_placeholders(self) -> None:
        with tempfile.TemporaryDirectory(prefix="maya-r12-n21-") as td:
            root = Path(td)
            whl = _build_valid_wheel(root / f"maya_engine-{VERSION}-py3-none-any.whl", version=VERSION)
            bp_f, bp_hashes = check_legacy_retirement._inspect_built_package_with_hashes(REPO_ROOT, whl, VERSION)
            self.assertEqual(bp_f, [])

            # Literal $ResolvedPy and $ResolvedPyW inside Windows data_dir!
            literal_dd = r"D:\Data\$ResolvedPy\$ResolvedPyW"
            py_exe = r"C:\Python312\python.exe"
            pyw_exe = r"C:\Python312\pythonw.exe"

            # Independent fixture reproducing PowerShell expandable here-string single-pass expansion!
            maya_tpl, gui_tpl = check_legacy_retirement._extract_win_cmd_templates(
                REPO_ROOT / "packaging" / "windows" / "install-per-user.ps1"
            )
            # Build expected bytes by splitting on exact template positions (never chaining .replace)!
            p_m1, p_m2 = maya_tpl.split("$NormDataDir", 1)
            p_m2a, p_m2b = p_m2.split("$ResolvedPy", 1)
            ps_maya_bytes = (
                re.sub(r"\r?\n", "\r\n", p_m1 + literal_dd + p_m2a + py_exe + p_m2b) + "\r\n"
            ).encode("utf-8")

            p_g1, p_g2 = gui_tpl.split("$NormDataDir", 1)
            p_g2a, p_g2b = p_g2.split("$ResolvedPyW", 1)
            ps_gui_bytes = (
                re.sub(r"\r?\n", "\r\n", p_g1 + literal_dd + p_g2a + pyw_exe + p_g2b) + "\r\n"
            ).encode("utf-8")

            # Confirm the literal tokens survived intact inside MAYA_DEFAULT_DATA_DIR!
            self.assertIn(b'MAYA_DEFAULT_DATA_DIR=D:\\Data\\$ResolvedPy\\$ResolvedPyW"', ps_maya_bytes)
            self.assertIn(b'MAYA_DEFAULT_DATA_DIR=D:\\Data\\$ResolvedPy\\$ResolvedPyW"', ps_gui_bytes)

            win_pref = root / "win_pref"
            owned: Dict[str, str] = {}
            with zipfile.ZipFile(whl, "r") as zf:
                for n in zf.namelist():
                    if n.startswith("maya_app/"):
                        op = win_pref / "app" / n
                        op.parent.mkdir(parents=True, exist_ok=True)
                        raw = zf.read(n)
                        op.write_bytes(raw)
                        owned[f"app/{n}"] = hashlib.sha256(raw).hexdigest()
            for src_rel, dst_rel in (
                ("packaging/windows/uninstall.ps1", "uninstall.ps1"),
                ("packaging/windows/launcher.pyw", "launcher.pyw"),
            ):
                raw = (REPO_ROOT / src_rel).read_bytes()
                (win_pref / dst_rel).write_bytes(raw)
                owned[dst_rel] = hashlib.sha256(raw).hexdigest()
            (win_pref / "bin").mkdir(parents=True)
            (win_pref / "bin" / "maya.cmd").write_bytes(ps_maya_bytes)
            (win_pref / "bin" / "maya-gui.cmd").write_bytes(ps_gui_bytes)
            owned["bin\\maya.cmd"] = hashlib.sha256(ps_maya_bytes).hexdigest()
            owned["bin\\maya-gui.cmd"] = hashlib.sha256(ps_gui_bytes).hexdigest()

            manifest = {
                "schema": 4,
                "version": VERSION,
                "platform": "windows",
                "install_dir": r"D:\MayaTest\MayaEngine",
                "data_dir": literal_dd,
                "bin_dir": r"D:\MayaTest\MayaEngine\bin",
                "runtime_bundled": False,
                "python_exe": py_exe,
                "pythonw_exe": pyw_exe,
                "owned_file_hashes": owned,
            }
            (win_pref / "install_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

            f_ok, _ = check_legacy_retirement.inspect_installed_tree(
                win_pref, REPO_ROOT, canonical_version=VERSION, expected_package_hashes=bp_hashes
            )
            self.assertEqual(f_ok, [], f"N21: single-pass PowerShell bytes MUST pass: {f_ok}")

            # Negative control: double-expanded (corrupted) .cmd bytes MUST FAIL!
            double_exp = (
                re.sub(
                    r"\r?\n",
                    "\r\n",
                    maya_tpl.replace("$NormDataDir", literal_dd).replace("$ResolvedPy", py_exe),
                )
                + "\r\n"
            ).encode("utf-8")
            self.assertNotEqual(double_exp, ps_maya_bytes)
            (win_pref / "bin" / "maya.cmd").write_bytes(double_exp)
            manifest["owned_file_hashes"]["bin\\maya.cmd"] = hashlib.sha256(double_exp).hexdigest()
            (win_pref / "install_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
            f_bad, _ = check_legacy_retirement.inspect_installed_tree(
                win_pref, REPO_ROOT, canonical_version=VERSION, expected_package_hashes=bp_hashes
            )
            self.assertTrue(
                any("maya.cmd" in f["file"] for f in f_bad),
                f"N21: double-expanded .cmd bytes MUST fail: {f_bad}",
            )

    # ------------------------------------------------------------------
    # 13. P1 N23: Read-only stages (fresh provisioned & pre-existing lock / no lock)
    #             plus structured JSON error on unobtainable lock
    # ------------------------------------------------------------------

    def test_13_p1_n23_readonly_stage_verify_bundle_and_structured_lock_error(self) -> None:
        if os.name == "nt":
            self.skipTest("POSIX read-only permission N23 test")
        with tempfile.TemporaryDirectory(prefix="maya-r12-n23-") as td:
            root = Path(td)
            ro_stage = root / "ro_fresh_stage"
            _, seed, pub, _, eng_bin = _stage_minimal_production_release(
                root, version=VERSION, packs=("cuda13",), tag="n23a", out_dir=ro_stage, app_dir=REPO_ROOT / "maya_app"
            )
            good_ver = subprocess.CompletedProcess([str(eng_bin), "--version"], 0, f"maya-core {VERSION}\n", "")
            gen_dir = maya_core_release_pack.resolve_stage_generation_dir(ro_stage)
            lock_file = ro_stage / ".generations" / ".leases" / f"{gen_dir.name}.lock"
            self.assertTrue(lock_file.is_file(), "N23: publication MUST provision readable generation lease lock")
            self.assertEqual(stat.S_IMODE(lock_file.stat().st_mode) & 0o444, 0o444, "N23: lease lock must be readable")

            # Make the ENTIRE stage read-only (0o555 dirs, 0o444 files)!
            try:
                for dirpath, dirnames, filenames in os.walk(str(ro_stage), topdown=False):
                    for fn in filenames:
                        os.chmod(os.path.join(dirpath, fn), 0o444)
                    os.chmod(dirpath, 0o555)

                # (a) Fresh read-only stage with provisioned 0o444 lock -> verify_staging_dir & create_bundle SUCCEED!
                with (
                    mock.patch.dict(repo_identity.PINNED_RELEASE_PUBLIC_KEYS, {"maya-v2-release-2026": pub.hex()}, clear=False),
                    mock.patch("tools.check_version_consistency.subprocess.run", return_value=good_ver),
                ):
                    vres = maya_core_release_pack.verify_staging_dir(
                        ro_stage,
                        pub.hex(),
                        production=True,
                        core_bin=eng_bin,
                        repo_root=REPO_ROOT,
                    )
                self.assertTrue(vres.ok, vres.errors)
                idx_doc = json.loads((gen_dir / "index.json").read_text(encoding="utf-8"))
                mgr = inst_mgr.InstallManager(root / "out_data", public_key=pub, production=True)
                bnd = mgr.create_bundle(
                    root / "out_bundle" / "ro_bundle.zip",
                    idx_doc,
                    ro_stage,
                    public_key=pub,
                    core_versions=[VERSION],
                    pack_versions={"cuda13": [VERSION]},
                    module_versions={m: [VERSION] for m in maya_core_release_pack.IN_SCOPE_MODELS},
                )
                self.assertTrue(bnd.is_file())
            finally:
                _chmod_tree_writable(ro_stage)

            # (b) Legacy read-only stage with NO .leases/ dir at all -> still verifies & bundles cleanly!
            shutil.rmtree(ro_stage / ".generations" / ".leases")
            try:
                for dirpath, dirnames, filenames in os.walk(str(ro_stage), topdown=False):
                    for fn in filenames:
                        os.chmod(os.path.join(dirpath, fn), 0o444)
                    os.chmod(dirpath, 0o555)
                with (
                    mock.patch.dict(repo_identity.PINNED_RELEASE_PUBLIC_KEYS, {"maya-v2-release-2026": pub.hex()}, clear=False),
                    mock.patch("tools.check_version_consistency.subprocess.run", return_value=good_ver),
                ):
                    vres_no_lock = maya_core_release_pack.verify_staging_dir(
                        ro_stage,
                        pub.hex(),
                        production=True,
                        core_bin=eng_bin,
                        repo_root=REPO_ROOT,
                    )
                self.assertTrue(vres_no_lock.ok, vres_no_lock.errors)
                bnd2 = mgr.create_bundle(
                    root / "out_bundle" / "ro_bundle_nolock.zip",
                    idx_doc,
                    ro_stage,
                    public_key=pub,
                    core_versions=[VERSION],
                    pack_versions={"cuda13": [VERSION]},
                    module_versions={m: [VERSION] for m in maya_core_release_pack.IN_SCOPE_MODELS},
                )
                self.assertTrue(bnd2.is_file())
            finally:
                _chmod_tree_writable(ro_stage)

            # (c) Unobtainable lock (unreadable 0o000 lock file on writable stage, non-root or simulated OSError) ->
            #     CLI --verify --json MUST emit structured JSON error, rc!=0, ZERO traceback!
            if os.geteuid() != 0:
                leases_d = ro_stage / ".generations" / ".leases"
                leases_d.mkdir(parents=True, exist_ok=True)
                bad_lock = leases_d / f"{gen_dir.name}.lock"
                bad_lock.write_bytes(b"")
                os.chmod(str(bad_lock), 0o000)
                try:
                    proc = subprocess.run(
                        [
                            sys.executable,
                            "-B",
                            str(REPO_ROOT / "tools" / "maya_core_release_pack.py"),
                            "--verify",
                            str(ro_stage),
                            "--pubkey",
                            pub.hex(),
                            "--channel",
                            "dry-run",
                            "--allow-unpinned-test-key",
                            "--json",
                        ],
                        capture_output=True,
                        text=True,
                        check=False,
                    )
                    self.assertNotEqual(proc.returncode, 0)
                    self.assertNotIn("Traceback", proc.stderr)
                    parsed = json.loads(proc.stdout)
                    self.assertFalse(parsed["ok"])
                    self.assertTrue(parsed["errors"], parsed)
                finally:
                    os.chmod(str(bad_lock), 0o600)
            else:
                with mock.patch.object(
                    maya_core_release_pack,
                    "_open_lease_fd_at_path",
                    side_effect=OSError(errno.EACCES, "simulated lock denied"),
                ):
                    vres_err = maya_core_release_pack.verify_staging_dir(
                        ro_stage, pub.hex(), production=False, enforce_pinned_key=False, enforce_version_consistency=False
                    )
                self.assertFalse(vres_err.ok)
                self.assertTrue(vres_err.errors)

    # ------------------------------------------------------------------
    # 14. P1 N25: Single bounded installer pass enforces outer size BEFORE reads
    #             & member limits stop the first pass
    # ------------------------------------------------------------------

    def test_14_p1_n25_single_bounded_installer_pass_size_and_member_limits(self) -> None:
        if os.name == "nt":
            self.skipTest("POSIX Linux installer N25 test")
        with tempfile.TemporaryDirectory(prefix="maya-r12-n25-") as td:
            root = Path(td)

            # (a) Oversized installer WITHOUT marker is rejected BEFORE reading a single byte!
            oversized = root / "oversized.sh"
            oversized.write_bytes(b"X" * 4096)
            read_calls = {"count": 0}
            real_fdopen = os.fdopen

            class _CountingReader:
                def __init__(self, inner: Any) -> None:
                    self._inner = inner

                def fileno(self) -> int:
                    return self._inner.fileno()

                def read(self, n: int = -1) -> bytes:
                    read_calls["count"] += 1
                    return self._inner.read(n)

                def seek(self, *a: Any, **kw: Any) -> Any:
                    return self._inner.seek(*a, **kw)

                def __enter__(self) -> "_CountingReader":
                    return self

                def __exit__(self, *a: Any) -> Any:
                    return self._inner.__exit__(*a)

            with mock.patch("os.fdopen", side_effect=lambda fd, *a, **kw: _CountingReader(real_fdopen(fd, *a, **kw))):
                _chk, f_over, rt_over = check_version_consistency._inspect_linux_installer_bounded_with_runtime(
                    oversized, VERSION, root=REPO_ROOT, max_outer_bytes=1024
                )
            self.assertEqual(read_calls["count"], 0, "N25: oversized installer MUST be rejected BEFORE any payload read!")
            self.assertIsNone(rt_over)
            self.assertTrue(any(f.get("surface") == "linux_installer:size" for f in f_over), f_over)

            # (b) Valid installer with bundled runtime: collected in ONE pass, member limit stops first pass,
            #     AND retirement gate does NOT invoke _extract_runtime_hashes_from_linux_installer separately!
            stage, seed, pub, _, eng_bin = _stage_minimal_production_release(
                root, version=VERSION, packs=("cuda13",), tag="n25a", app_dir=REPO_ROOT / "maya_app"
            )
            rt_files = {
                "runtime/python/bin/python3": b"\x7fELF-n25-py3",
                "runtime/python/lib/a.bin": b"A" * 200,
                "runtime/python/lib/b.bin": b"B" * 200,
            }
            inst_sh = _build_signed_linux_installer_with_runtime(
                root, stage, seed=seed, pub=pub, runtime_files=rt_files
            )
            with mock.patch.dict(repo_identity.PINNED_RELEASE_PUBLIC_KEYS, {"maya-v2-release-2026": pub.hex()}, clear=False):
                # Member limit = 3 stops the VERY FIRST pass cleanly!
                _chk_lim, f_lim, rt_lim = check_version_consistency._inspect_linux_installer_bounded_with_runtime(
                    inst_sh, VERSION, root=REPO_ROOT, public_key=pub, max_tar_members=3
                )
                self.assertIsNone(rt_lim)
                self.assertTrue(any("member limit" in str(f.get("error")) for f in f_lim), f_lim)

                # Normal pass collects exact runtime hashes inside check_version_consistency!
                good_ver = subprocess.CompletedProcess([str(eng_bin), "--version"], 0, f"maya-core {VERSION}\n", "")
                with mock.patch("tools.check_version_consistency.subprocess.run", return_value=good_ver):
                    vres = check_version_consistency.check_version_consistency(
                        REPO_ROOT,
                        staged_release_dir=stage,
                        core_bin=eng_bin,
                        linux_installer_path=inst_sh,
                        public_key=pub,
                        release_gate=True,
                    )
                self.assertTrue(vres["passed"], vres["findings"])
                exp_rt = {k: hashlib.sha256(v).hexdigest() for k, v in rt_files.items()}
                self.assertEqual(vres["linux_installer_runtime_hashes"], exp_rt)

                # Retirement gate MUST NOT call _extract_runtime_hashes_from_linux_installer before version gate!
                whl = _build_valid_wheel(root / f"maya_engine-{VERSION}-py3-none-any.whl", version=VERSION)
                with (
                    mock.patch("tools.check_version_consistency.subprocess.run", return_value=good_ver),
                    mock.patch.object(
                        check_legacy_retirement,
                        "_extract_runtime_hashes_from_linux_installer",
                        side_effect=AssertionError("N25: pre-gate separate installer scan MUST NOT be called"),
                    ),
                ):
                    check_legacy_retirement._check_hygiene_detailed(
                        REPO_ROOT,
                        release_mode=True,
                        built_package=whl,
                        staged_release_dir=stage,
                        core_bin=eng_bin,
                        linux_installer=inst_sh,
                        public_key=pub,
                    )

    # ------------------------------------------------------------------
    # 15. P2 N24: Case-insensitive path comparison ONLY for Windows receipts
    # ------------------------------------------------------------------

    def test_15_p2_n24_linux_case_sensitive_paths_and_windows_receipt_from_linux(self) -> None:
        if os.name == "nt":
            self.skipTest("POSIX case-sensitive filesystem N24 test")
        with tempfile.TemporaryDirectory(prefix="maya-r12-n24-") as td:
            root = Path(td)
            whl = _build_valid_wheel(root / f"maya_engine-{VERSION}-py3-none-any.whl", version=VERSION)
            bp_f, bp_hashes = check_legacy_retirement._inspect_built_package_with_hashes(REPO_ROOT, whl, VERSION)
            self.assertEqual(bp_f, [])

            # (a) Two Linux siblings differing ONLY by case: <root>/Maya (prefix) vs <root>/maya/bin (external bin_dir)!
            pref_upper = root / "Maya"
            ext_lower_bin = root / "maya" / "bin"
            ext_lower_bin.mkdir(parents=True)
            owned: Dict[str, str] = {}
            with zipfile.ZipFile(whl, "r") as zf:
                for n in zf.namelist():
                    if n.startswith("maya_app/"):
                        op = pref_upper / "app" / n
                        op.parent.mkdir(parents=True, exist_ok=True)
                        raw = zf.read(n)
                        op.write_bytes(raw)
                        owned[f"app/{n}"] = hashlib.sha256(raw).hexdigest()
            ub = (REPO_ROOT / "packaging" / "linux" / "install.py").read_bytes()
            (pref_upper / "uninstall.py").write_bytes(ub)
            owned["uninstall.py"] = hashlib.sha256(ub).hexdigest()
            manifest_lin = {
                "schema": 4,
                "version": VERSION,
                "platform": "linux",
                "prefix": str(pref_upper),
                "data_dir": str(pref_upper),
                "bin_dir": str(ext_lower_bin),
                "python_exe": sys.executable,
                "runtime_bundled": False,
                "owned_file_hashes": owned,
            }
            (pref_upper / "install_manifest.json").write_text(json.dumps(manifest_lin), encoding="utf-8")

            self.assertIsNone(
                check_legacy_retirement._relative_subdir_portable(
                    str(ext_lower_bin), str(pref_upper), pref_upper, is_win=False
                )
            )
            f_lin, _ = check_legacy_retirement.inspect_installed_tree(
                pref_upper, REPO_ROOT, canonical_version=VERSION, expected_package_hashes=bp_hashes
            )
            self.assertEqual(f_lin, [], f"N24: Linux /Maya vs /maya/bin MUST NOT produce false missing-output findings: {f_lin}")

            # (b) Windows receipt inspected from Linux with mixed case (C:\Opt\Maya vs c:\opt\maya\Bin) resolves cleanly!
            self.assertEqual(
                check_legacy_retirement._relative_subdir_portable(
                    r"c:\opt\maya\Bin", r"C:\Opt\Maya", root / "win_tree", is_win=True
                ),
                "Bin",
            )

    # ------------------------------------------------------------------
    # 16. Polish probe_results (first-line core version) & N16 expert_cache alone
    # ------------------------------------------------------------------

    def test_16_probe_results_first_line_core_version_and_n16_expert_cache_alone(self) -> None:
        with tempfile.TemporaryDirectory(prefix="maya-r12-probe-n16-") as td:
            root = Path(td)

            # (a) probe_results: extract core version specifically from the first core version line!
            core_dir = root / "core"
            core_dir.mkdir()
            (core_dir / "maya-core").write_bytes(b"#!/bin/sh\necho ok\n")
            (core_dir / "maya-core").chmod(0o755)
            (core_dir / "core_manifest.json").write_text(
                json.dumps({"schema": 1, "version": "2.0.0", "engine_abi_major": 2, "entrypoint": "maya-core", "probe_args": ["--version"]}),
                encoding="utf-8",
            )
            mgr = inst_mgr.InstallManager(root / "data", production=False)

            for bad_out in (
                "maya-core 12.0.0\npackage 2.0.0\n",
                "maya-core 12.0.0 package 2.0.0\n",
                "package 2.0.0\n",
                "maya-core 2.0.0-rc1\npackage 2.0.0\n",
                "maya-core 2.0.0.1\npackage 2.0.0\n",
            ):
                with mock.patch.object(inst_mgr, "_run_binary_probe", return_value=bad_out):
                    with self.assertRaises(inst_mgr.ModuleCheckError, msg=f"probe_results must reject {bad_out!r}"):
                        mgr.verify_core_dir(core_dir, version="2.0.0", entrypoint="maya-core", probe_binary=True)

            for good_out in ("maya-core 2.0.0\npackage 9.9.9\n", "maya-core v2.0.0 (linux)\nAttribution\n"):
                with mock.patch.object(inst_mgr, "_run_binary_probe", return_value=good_out):
                    meta_out = mgr.verify_core_dir(core_dir, version="2.0.0", entrypoint="maya-core", probe_binary=True)
                probe_res = meta_out["_probe_outcome"]
                self.assertTrue(probe_res["ok"])
                self.assertEqual(probe_res["verified_ids"], ["2.0.0"])

            # (b) N16 follow-up: settings.expert_cache = 10**400 ALONE (no ablate_scale) isolates cleanly!
            cfg_dir = root / "configs"
            cfg_dir.mkdir()
            m_q4 = _make_gguf(root / "qwen4.gguf", arch="qwen3moe", name="Qwen4")
            m_ds4 = _make_gguf(root / "ds4.gguf", arch="deepseek2", name="DS4")
            config_store.save_config(
                cfg_dir / "maya-qwen4moe.json",
                {"model_id": "qwen4moe", "model_path": str(m_q4), "backend": "cpu"},
                strict_scope=True,
            )
            bad_raw = (
                json.dumps(
                    {
                        "schema_version": 1,
                        "engine": "maya-core",
                        "model_id": "ds4",
                        "model_path": str(m_ds4),
                        "backend": "cpu",
                        "settings": {"expert_cache": 10**400},
                    }
                )
                + "\n"
            ).encode("utf-8")
            (cfg_dir / "maya-ds4.json").write_bytes(bad_raw)
            exp_rev = hashlib.sha256(bad_raw).hexdigest()[:16]

            ctrl = models_control.ModelsController(
                active_model_id="ds4", active_file="maya-ds4.json", configs_dir=cfg_dir, data_dir=root
            )
            ctrl.loaded = True
            by_file = {m["file"]: m for m in ctrl.list_models()["models"]}
            self.assertTrue(by_file["maya-qwen4moe.json"]["ok"], by_file["maya-qwen4moe.json"])
            self.assertFalse(by_file["maya-ds4.json"]["ok"], by_file["maya-ds4.json"])
            self.assertTrue(by_file["maya-ds4.json"]["running"])
            self.assertTrue(by_file["maya-ds4.json"]["loaded"])
            self.assertEqual(by_file["maya-ds4.json"]["revision"], exp_rev)


if __name__ == "__main__":
    unittest.main()
