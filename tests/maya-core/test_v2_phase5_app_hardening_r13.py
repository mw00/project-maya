#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Spec: docs/maya-core/spec/test-runner.md
"""Phase 5A Application Hardening Round 13 regression suite.

Discriminating positive and negative tests closing all 16 remaining Round 12
findings (3 P0, 11 P1, 2 P2) plus the probe_results literal core prefix polish:
  01. P0 N13: Pointer presence recorded at inspection (rejecting pointer arrival
              before flat-conversion check) and verified per-file byte retirement
              under exclusive generation lease for both A and B undo paths
  02. P0 A02: Verified private copy retained through the very last fallible flush
              and destination check on ALL FOUR restore routes (lost/replaced dest
              + ENOSPC copy failure), flush failure after private hard-link without
              clearing saved name, and post-certification cleanup leftover reporting
  03. P0 A04: Malformed predecessor publication_id (bool, int, float, list, dict,
              null, blank) withholds backup cleanup both on write-back restoration
              and on retry (already_at_predecessor), while absent legacy field works
  04. P1 A24: Reject literal '--' separator in direct and saved extras, handle/reject
              optional-value native modes (--inspect, --plan, --bench-lane), reject
              underscore floats (1_0), and enforce exact model_bytes <= 2**62 - 1
  05. P1 L1 P1-05: Authoritative installer runtime reference compares every supplied
                   map including empty {}, and standalone Python/CLI runtime checks
                   run even without --built-package
  06. P1 L1 P1-08: Public check_hygiene forwards require_stage_release_binding when
                   release_mode + staged_release_dir are set, and receipt data_dir
                   must be absolute in its own OS format across working directories
  07. P1 I01: Explicit migrate_stage_layout waits on exclusive .flat-read.lock so a
              flat create_bundle reader spanning migration and a second publication
              reads exact original archive bytes
  08. P1 N15: Guarded entry-point is_dir/is_file/exists/stat/read handlers in both
              check_legacy_retirement and check_version_consistency emit valid JSON
              and non-zero exit with zero Python tracebacks
  09. P1 N19: Reject duplicate legacy --pack IDs before extraction so each distinct
              archive member is extracted and charged to the budget at most once
  10. P1 N23: Refuse lockless reads on mutable publisher-writable stages when EACCES
              prevents lock creation, permit confirmed immutable/readonly snapshots,
              and emit structured JSON on first directory lookup or lock creation error
  11. P1 N25: Stop before opening/walking TAR on failed required detached signature
              (returning no inventory), and count every skipped regular TAR member
              against the cumulative max_streamed_bytes cap
  12. P1 N26: Never chmod existing caller-owned parent directories (0o700 unchanged
              across both busy and successful flat-stage conversions)
  13. P1 N27: Track live displaced path immediately on Linux rollback for newly
              created files across first flush, digest read, and post-restore flush
              errors (Windows live PowerShell 5.1 check runs separately on Windows 11 host)
  14. P1 N28: Acquired lease descriptors wrapped immediately in try/finally before
              any path recheck across direct, pointer, and flat paths in both packer
              and InstallManager (subsequent exclusive lock succeeds in same process)
  15. P2 N24: Linux receipts compare POSIX path components case-sensitively before
              host-native Path.resolve on both Linux and Windows hosts
  16. P2 N29: Pre-publication staging checks keep private locks in a disposable work
              directory so repeated successful and failed runs leave zero orphan locks
  17. Polish probe_results: Require literal 'maya-core ' prefix on first non-empty
      version line (rejecting bare '2.0.0\\nmaya-core 12.0.0')
"""

from __future__ import annotations

import base64
import errno
import hashlib
import importlib.machinery
import importlib.util
import io
import json
import os
import shutil
import stat
import struct
import subprocess
import sys
import tarfile
import tempfile
import threading
import time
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
from maya_app.serve import http_server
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


def _make_legacy_flat_stage_from(stage: Path, flat_dir: Path) -> Path:
    gen_dir = maya_core_release_pack.resolve_stage_generation_dir(stage)
    flat_dir.mkdir(parents=True, exist_ok=True)
    for child in sorted(gen_dir.iterdir()):
        if child.name == ".maya-release-stage.json":
            continue
        if child.is_file():
            shutil.copy2(child, flat_dir / child.name)
    return flat_dir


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


def _build_signed_linux_installer_with_runtime(
    root: Path,
    stage: Path,
    *,
    seed: bytes,
    pub: bytes,
    packs: Sequence[str] = ("cuda13",),
    runtime_files: Optional[Mapping[str, bytes]] = None,
    extra_tar_members: Optional[Sequence[Tuple[str, bytes]]] = None,
    name: str = f"MayaEngine-{VERSION}-linux-x86_64.sh",
) -> Path:
    bundle = _create_signed_offline_bundle(
        stage,
        root / f"bundle_{name}.zip",
        pub=pub,
        version=VERSION,
        pack_ids=packs,
        module_ids=maya_core_release_pack.IN_SCOPE_MODELS,
    )
    payload_tar = root / f"payload_{name}.tar.gz"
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
                tf.addfile(ti, io.BytesIO(rt_bytes))
        if extra_tar_members:
            for rel_m, m_bytes in extra_tar_members:
                ti = tarfile.TarInfo(name=rel_m)
                ti.size = len(m_bytes)
                ti.mode = 0o644
                tf.addfile(ti, io.BytesIO(m_bytes))

    payload_bytes = payload_tar.read_bytes()
    payload_sha = hashlib.sha256(payload_bytes).hexdigest()
    b_txt = (REPO_ROOT / "packaging" / "linux" / "build-installer.sh").read_text(encoding="utf-8")
    body_marker = 'cat >> "$OUT_FILE" <<\'HEADER_BODY_EOF\'\n'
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
    inst_sh = root / name
    full_bytes = header + payload_bytes
    inst_sh.write_bytes(full_bytes)
    inst_sh.chmod(0o755)
    sig_bytes = crypto.sign_ed25519(seed, full_bytes, force_pure_python=True)
    (root / f"{inst_sh.name}.sig").write_text(sig_bytes.hex() + "\n", encoding="ascii")
    return inst_sh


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


class TestPhase5AppHardeningR13(unittest.TestCase):
    def setUp(self) -> None:
        for patcher in (
            mock.patch.object(inst_mgr.InstallManager, "_detect_gpu_vendors", return_value={"cuda"}),
            mock.patch.object(inst_mgr.InstallManager, "_detect_cuda_pack", return_value="cuda13"),
            mock.patch.object(inst_mgr.InstallManager, "_linux_rocm_available", return_value=True),
        ):
            patcher.start()
            self.addCleanup(patcher.stop)
    # ------------------------------------------------------------------
    # 01. P0 N13: Pointer arrival before flat-conversion check AND
    #             verified per-file byte retirement for both undo A and B
    # ------------------------------------------------------------------

    def test_01_p0_n13_pointer_arrival_before_2420_and_verified_undo_cleanup(self) -> None:
        if os.name == "nt":
            self.skipTest("POSIX N13 release_pack test")
        with tempfile.TemporaryDirectory(prefix="maya-r13-n13-") as td:
            root = Path(td)
            src_stage, seed, pub, plat, _ = _stage_minimal_production_release(
                root, version=VERSION, packs=("cuda13",), tag="n13a", app_dir=REPO_ROOT / "maya_app"
            )

            # (a) Intervening .current-generation arrives AFTER _inspect_verified_packer_stage
            #     and BEFORE the flat-conversion check: MUST reject and preserve intervening pointer!
            flat_a = _make_legacy_flat_stage_from(src_stage, root / "flat_before_2420")
            competing_ptr = b'{"custom_operator_pointer": true, "keep": "MUST-SURVIVE"}\n'
            ptr_file = flat_a / ".current-generation"
            self.assertFalse(ptr_file.exists())

            prior_insp = maya_core_release_pack._inspect_verified_packer_stage(flat_a)
            self.assertIsNotNone(prior_insp)
            assert prior_insp is not None
            self.assertFalse(prior_insp.pointer_existed)

            real_inspect = maya_core_release_pack._inspect_verified_packer_stage
            injected_early = {"calls": 0, "done": False}

            def _inspect_then_create_ptr(od: Path) -> Any:
                res = real_inspect(od)
                if od == flat_a and res is not None:
                    injected_early["calls"] += 1
                    # Call #1 is stage_production_release pre-check; call #2 is inside _publish_staged_generation
                    # right before the flat-conversion check! Create competing pointer right after call #2!
                    if injected_early["calls"] == 2 and not injected_early["done"]:
                        injected_early["done"] = True
                        ptr_file.write_bytes(competing_ptr)
                return res

            with mock.patch.object(
                maya_core_release_pack, "_inspect_verified_packer_stage", side_effect=_inspect_then_create_ptr
            ):
                with self.assertRaises(maya_core_release_pack.ReleasePackError) as cm_early:
                    _stage_minimal_production_release(
                        root,
                        version=VERSION,
                        packs=("cuda13",),
                        seed=seed,
                        pub=pub,
                        tag="n13b_early",
                        out_dir=flat_a,
                        allow_replace=True,
                        app_dir=REPO_ROOT / "maya_app",
                    )
            self.assertTrue(injected_early["done"])
            self.assertIn("intervening .current-generation", str(cm_early.exception))
            self.assertEqual(
                ptr_file.read_bytes(),
                competing_ptr,
                "N13: intervening pointer created after inspection MUST NOT be overwritten!",
            )

            # (b) Undo path A: edited known snapshot child inside newly snapshotted A BEFORE cleanup
            #     MUST be detected by verified byte retirement under exclusive lease and preserved!
            flat_undo_a = _make_legacy_flat_stage_from(src_stage, root / "flat_undo_a")
            edited_snap_a_bytes = b'{"operator_edited_snapshot_A": "KEEP-BYTES-A"}\n'
            real_write_nr = maya_core_release_pack._write_file_no_replace_durable
            undo_a_state: Dict[str, Any] = {"edited_path": None}

            def _collide_and_edit_snap_a(dst_p: Path, data: bytes) -> None:
                if dst_p == flat_undo_a / ".current-generation" and undo_a_state["edited_path"] is None:
                    gens = list((flat_undo_a / ".generations").glob("gen-*"))
                    self.assertEqual(len(gens), 1, gens)
                    target_child = gens[0] / "index.json"
                    target_child.write_bytes(edited_snap_a_bytes)
                    undo_a_state["edited_path"] = target_child
                    dst_p.write_bytes(competing_ptr)
                    raise FileExistsError(errno.EEXIST, "competing pointer arrived", str(dst_p))
                return real_write_nr(dst_p, data)

            with mock.patch.object(
                maya_core_release_pack, "_write_file_no_replace_durable", side_effect=_collide_and_edit_snap_a
            ):
                with self.assertRaises(maya_core_release_pack.ReleasePackError):
                    _stage_minimal_production_release(
                        root,
                        version=VERSION,
                        packs=("cuda13",),
                        seed=seed,
                        pub=pub,
                        tag="n13b_undo_a",
                        out_dir=flat_undo_a,
                        allow_replace=True,
                        app_dir=REPO_ROOT / "maya_app",
                    )
            ed_a = undo_a_state["edited_path"]
            self.assertIsNotNone(ed_a)
            assert ed_a is not None
            self.assertTrue(ed_a.is_file(), "N13 undo A: edited known snapshot child MUST survive cleanup")
            self.assertEqual(ed_a.read_bytes(), edited_snap_a_bytes)
            self.assertEqual((flat_undo_a / ".current-generation").read_bytes(), competing_ptr)

            # (c) Undo path B: pre-switch failure after gen-B rename when known child in gen-B was edited
            #     MUST preserve edited bytes via verified retirement under exclusive lease!
            stage_b_dir, seed_b, pub_b, _, _ = _stage_minimal_production_release(
                root, version=VERSION, packs=("cuda13",), tag="n13_b_init", app_dir=REPO_ROOT / "maya_app"
            )
            gen_a_name = maya_core_release_pack.resolve_stage_generation_dir(stage_b_dir).name
            edited_b_bytes = b'{"operator_edited_gen_B": "KEEP-BYTES-B"}\n'
            real_atomic = inst_mgr.atomic_write_bytes
            undo_b_state: Dict[str, Any] = {"edited_path": None}

            def _fail_switch_and_edit_b(path_arg: Path, data: bytes, **kw: Any) -> Any:
                if Path(path_arg) == stage_b_dir / ".current-generation" and undo_b_state["edited_path"] is None:
                    gens_b = [
                        g for g in (stage_b_dir / ".generations").iterdir()
                        if g.is_dir() and g.name.startswith("gen-") and g.name != gen_a_name
                    ]
                    self.assertEqual(len(gens_b), 1, gens_b)
                    target_child_b = gens_b[0] / "index.json"
                    target_child_b.write_bytes(edited_b_bytes)
                    undo_b_state["edited_path"] = target_child_b
                    raise OSError(errno.EIO, "simulated pre-switch atomic_write_bytes failure")
                return real_atomic(path_arg, data, **kw)

            with mock.patch.object(inst_mgr, "atomic_write_bytes", side_effect=_fail_switch_and_edit_b):
                with self.assertRaises(maya_core_release_pack.ReleasePackError) as cm_b:
                    _stage_minimal_production_release(
                        root,
                        version=VERSION,
                        packs=("cuda13",),
                        seed=seed_b,
                        pub=pub_b,
                        tag="n13_b_second",
                        out_dir=stage_b_dir,
                        allow_replace=True,
                        app_dir=REPO_ROOT / "maya_app",
                    )
            self.assertIn("UNCERTAIN_PUBLISH_STATE", str(cm_b.exception))
            ed_b = undo_b_state["edited_path"]
            self.assertIsNotNone(ed_b)
            assert ed_b is not None
            self.assertTrue(ed_b.is_file(), "N13 undo B: edited known gen-B child MUST survive cleanup")
            self.assertEqual(ed_b.read_bytes(), edited_b_bytes)

    # ------------------------------------------------------------------
    # 02. P0 A02: All four restore routes keep verified private copy alive
    #             through the last fallible flush/check + flush fail after link
    # ------------------------------------------------------------------

    def test_02_p0_a02_all_four_routes_private_copy_and_flush_fail_after_link(self) -> None:
        if os.name == "nt":
            self.skipTest("POSIX A02 four-route restore test")
        with tempfile.TemporaryDirectory(prefix="maya-r13-a02-") as td:
            root = Path(td)

            def _run_route_case(
                case_name: str,
                *,
                force_path_route: bool,
                force_copy_route: bool,
                scenario: str,
            ) -> Tuple[int, Dict[str, Any], Path, bytes, Path]:
                cdir = root / case_name
                models_d, data_d, cfg_d = cdir / "models", cdir / "data", cdir / "configs"
                for d in (models_d, data_d, cfg_d):
                    d.mkdir(parents=True)
                s1 = _make_gguf(models_d / "A02R13-00001-of-00002.gguf", arch="qwen3moe", name="A02R13", pad_byte=0x5A)
                s2 = _make_gguf(models_d / "A02R13-00002-of-00002.gguf", arch="qwen3moe", name="A02R13", pad_byte=0xA5)
                orig_bytes = s1.read_bytes()
                rep_bytes = bytes([0xCC]) * len(orig_bytes)
                config_store.save_config(
                    cfg_d / "maya-qwen4moe.json",
                    {"model_id": "qwen4moe", "model_path": str(s1), "backend": "cpu"},
                    strict_scope=True,
                )
                srv = http_server.create_server(
                    _DummyEng(),  # type: ignore[arg-type]
                    host="127.0.0.1",
                    port=0,
                    data_dir=data_d,
                    configs_dir=cfg_d,
                    models_dir=models_d,
                    lazy_load=True,
                    require_control_session=False,
                    enable_web_ui=False,
                )
                th = threading.Thread(target=srv.serve_forever, daemon=True)
                th.start()
                try:
                    port = srv.server_address[1]
                    real_rename = os.rename
                    real_replace = os.replace
                    real_link = os.link
                    real_unlink = os.unlink
                    real_open = os.open
                    real_fsync = os.fsync
                    st = {
                        "restore": False,
                        "keep_linked": False,
                        "keep_link_failed": False,
                        "triggered": False,
                        "enospc_guard": False,
                        "keep_path_seen": None,
                        "dir_fd_ops": 0,
                        "path_ops": 0,
                    }

                    def _fail_s2_rename(src: Any, dst: Any, **kw: Any) -> Any:
                        if st["restore"]:
                            if kw.get("src_dir_fd") is not None or kw.get("dst_dir_fd") is not None:
                                st["dir_fd_ops"] += 1
                            else:
                                st["path_ops"] += 1
                        if s2.name in str(src):
                            st["restore"] = True
                            raise OSError("simulated shard-2 quarantine failure")
                        return real_rename(src, dst, **kw)

                    def _fail_s2_replace(src: Any, dst: Any, **kw: Any) -> Any:
                        if st["restore"]:
                            st["path_ops"] += 1
                        if s2.name in str(src):
                            st["restore"] = True
                            raise OSError("simulated shard-2 quarantine failure (path)")
                        return real_replace(src, dst, **kw)

                    def _link_hook(src: Any, dst: Any, *args: Any, **kw: Any) -> Any:
                        dst_s = str(dst)
                        if st["restore"]:
                            if kw.get("src_dir_fd") is not None or kw.get("dst_dir_fd") is not None:
                                st["dir_fd_ops"] += 1
                            else:
                                st["path_ops"] += 1
                        # Force copy route by failing the first restore link to orig destination!
                        if force_copy_route and st["restore"] and dst_s.endswith(s1.name) and ".maya-restore-" not in str(src):
                            raise OSError(errno.EXDEV, "force copy route")
                        if scenario == "copy_nolink_lost_enospc" and st["restore"] and ".maya-keep-" in dst_s:
                            st["keep_link_failed"] = True
                            raise OSError(errno.EXDEV, "no hard links in quarantine")
                        if scenario in ("flush_after_keep_link", "flush_after_keep_link_and_unlink_fail") and st["restore"] and ".maya-keep-" in dst_s:
                            res = real_link(src, dst, *args, **kw)
                            st["keep_linked"] = True
                            st["keep_path_seen"] = dst_s
                            return res
                        return real_link(src, dst, *args, **kw)

                    def _unlink_hook(path_arg: Any, *args: Any, **kw: Any) -> Any:
                        p_s = str(path_arg)
                        if st["restore"]:
                            if kw.get("dir_fd") is not None:
                                st["dir_fd_ops"] += 1
                            else:
                                st["path_ops"] += 1
                        if scenario == "cleanup_unlink_fail" and st["restore"] and ".maya-keep-" in p_s:
                            st["triggered"] = True
                            raise OSError(errno.EACCES, "simulated post-certification cleanup unlink failure")
                        if (
                            scenario == "flush_after_keep_link_and_unlink_fail"
                            and st["keep_linked"]
                            and ".maya-keep-" in p_s
                        ):
                            raise OSError(errno.EACCES, "simulated keep cleanup unlink fail too")
                        res = real_unlink(path_arg, *args, **kw)
                        # On lost/replaced destination scenarios during Phase 1 (q_name unlink),
                        # mutate destination AND arm ENOSPC for any copy rescue!
                        if (
                            scenario in ("lost_dest_enospc", "replaced_dest_enospc")
                            and st["restore"]
                            and not st["triggered"]
                            and s1.name in p_s
                            and not p_s.endswith(f"/{s1.name}")
                            and ".maya-restore-" not in p_s
                        ):
                            st["triggered"] = True
                            st["enospc_guard"] = True
                            if scenario == "lost_dest_enospc" and s1.exists():
                                real_unlink(s1)
                            elif scenario == "replaced_dest_enospc":
                                rtmp = models_d / ".r13_same_size_rep.tmp"
                                rtmp.write_bytes(rep_bytes)
                                real_replace(rtmp, s1)
                        return res

                    def _fsync_hook(fd: int) -> Any:
                        if scenario in ("flush_after_keep_link", "flush_after_keep_link_and_unlink_fail") and st["keep_linked"] and not st["triggered"]:
                            fst = os.fstat(fd)
                            if stat.S_ISDIR(fst.st_mode):
                                st["triggered"] = True
                                raise OSError(errno.EIO, "simulated dir flush failure right after keep hard-link")
                        if scenario == "copy_nolink_lost_enospc" and st["keep_link_failed"] and not st["triggered"]:
                            # Armed strictly AFTER observing the failed .maya-keep- private link!
                            fst = os.fstat(fd)
                            if stat.S_ISDIR(fst.st_mode):
                                st["triggered"] = True
                                st["enospc_guard"] = True
                                real_unlink(s1)
                                raise OSError(errno.EIO, "simulated final dst flush fail after keep-link EXDEV with dest vanished")
                        return real_fsync(fd)

                    def _open_enospc_hook(path_arg: Any, flags: int, *args: Any, **kw: Any) -> int:
                        if st["restore"]:
                            if kw.get("dir_fd") is not None:
                                st["dir_fd_ops"] += 1
                            else:
                                st["path_ops"] += 1
                        if st["enospc_guard"] and ".rescued-" in str(path_arg):
                            raise OSError(errno.ENOSPC, "simulated volume full during copy rescue")
                        return real_open(path_arg, flags, *args, **kw)

                    patches = [
                        mock.patch("os.rename", side_effect=_fail_s2_rename),
                        mock.patch("os.replace", side_effect=_fail_s2_replace),
                        mock.patch("os.link", side_effect=_link_hook),
                        mock.patch("os.unlink", side_effect=_unlink_hook),
                        mock.patch("os.fsync", side_effect=_fsync_hook),
                        mock.patch("os.open", side_effect=_open_enospc_hook),
                        mock.patch.object(
                            http_server,
                            "_supports_dir_fd_quarantine",
                            return_value=(not force_path_route),
                        ),
                    ]

                    with (
                        patches[0],
                        patches[1],
                        patches[2],
                        patches[3],
                        patches[4],
                        patches[5],
                        patches[6],
                    ):
                        code, body = _http_req(
                            port, "POST", "/api/models/delete", {"file": "maya-qwen4moe.json", "files": True}
                        )
                    self.assertTrue(st["triggered"], f"A02({case_name}/{scenario}): fault hook did not fire: {st}")
                    if scenario == "copy_nolink_lost_enospc":
                        self.assertTrue(
                            st["keep_link_failed"],
                            f"N31({case_name}): keep-link EXDEV must be observed before flush fail: {st}",
                        )
                    if force_path_route:
                        self.assertEqual(
                            st["dir_fd_ops"],
                            0,
                            f"N31({case_name}): path route must not execute dir_fd ops: {st}",
                        )
                        self.assertGreater(
                            st["path_ops"],
                            0,
                            f"N31({case_name}): path route must execute path ops: {st}",
                        )
                    else:
                        self.assertGreater(
                            st["dir_fd_ops"],
                            0,
                            f"N31({case_name}): dir_fd route must execute dir_fd ops: {st}",
                        )
                    return code, body, s1, orig_bytes, cdir
                finally:
                    srv.shutdown()
                    srv.server_close()
                    th.join(timeout=5.0)

            routes = (
                ("dirfd_link", False, False),
                ("dirfd_copy", False, True),
                ("path_link", True, False),
                ("path_copy", True, True),
            )
            # (a) ALL FOUR routes with lost destination + ENOSPC copy failure AND same-size replaced dest + ENOSPC:
            #     original bytes MUST remain available in surviving_paths!
            for rname, is_path, is_copy in routes:
                for scen in ("lost_dest_enospc", "replaced_dest_enospc"):
                    with self.subTest(route=rname, scenario=scen):
                        code, body, s1_p, orig_b, _cdir = _run_route_case(
                            f"{rname}_{scen}",
                            force_path_route=is_path,
                            force_copy_route=is_copy,
                            scenario=scen,
                        )
                        self.assertEqual(code, 500, body)
                        unres = body.get("unresolved") or []
                        s1_ents = [u for u in unres if u.get("original") == str(s1_p)]
                        self.assertTrue(s1_ents, body)
                        ent = s1_ents[0]
                        self.assertTrue(ent["quarantine_exists"], ent)
                        self.assertTrue(ent["surviving_paths"], f"A02({rname}/{scen}): MUST have surviving path: {ent}")
                        found_orig = any(
                            Path(sp).is_file() and Path(sp).read_bytes() == orig_b
                            for sp in ent["surviving_paths"]
                        )
                        self.assertTrue(
                            found_orig,
                            f"A02({rname}/{scen}): exact original bytes MUST remain available on disk: {ent}",
                        )

            # (b) Copy routes (dir_fd and path): flush failure IMMEDIATELY AFTER private hard-link succeeds
            #     NEVER clears saved private name; original bytes survive & no unreported .maya-keep- orphan!
            for rname, is_path in (("dirfd_copy", False), ("path_copy", True)):
                for scen in ("flush_after_keep_link", "flush_after_keep_link_and_unlink_fail"):
                    with self.subTest(route=rname, scenario=scen):
                        code, body, s1_p, orig_b, cdir = _run_route_case(
                            f"{rname}_{scen}",
                            force_path_route=is_path,
                            force_copy_route=True,
                            scenario=scen,
                        )
                        self.assertEqual(code, 500, body)
                        unres = body.get("unresolved") or []
                        s1_ent = [u for u in unres if u.get("original") == str(s1_p)][0]
                        self.assertTrue(s1_ent["quarantine_exists"], s1_ent)
                        surv = [Path(p) for p in s1_ent["surviving_paths"]]
                        self.assertTrue(any(p.is_file() and p.read_bytes() == orig_b for p in surv), s1_ent)
                        # Any surviving .maya-keep-* file on disk MUST be reported in surviving_paths or
                        # surviving_cleanup_paths (zero hidden orphans)!
                        all_reported = set(s1_ent["surviving_paths"]) | set(body.get("surviving_cleanup_paths") or [])
                        for kp in cdir.rglob(".maya-keep-*"):
                            self.assertIn(
                                str(kp),
                                all_reported,
                                f"A02({rname}/{scen}): surviving .maya-keep- MUST be reported, never orphaned: {body}",
                            )

            # (c) Copy routes when hard-links in quarantine fail (EXDEV): q_name stays alive through final check!
            for rname, is_path in (("dirfd_copy", False), ("path_copy", True)):
                with self.subTest(route=rname, scenario="copy_nolink_lost_enospc"):
                    code, body, s1_p, orig_b, _cdir = _run_route_case(
                        f"{rname}_nolink_enospc",
                        force_path_route=is_path,
                        force_copy_route=True,
                        scenario="copy_nolink_lost_enospc",
                    )
                    self.assertEqual(code, 500, body)
                    s1_ent = [u for u in (body.get("unresolved") or []) if u.get("original") == str(s1_p)][0]
                    self.assertTrue(
                        any(Path(sp).is_file() and Path(sp).read_bytes() == orig_b for sp in s1_ent["surviving_paths"]),
                        s1_ent,
                    )

            # (d) Post-certification cleanup unlink failure reports surviving .maya-keep- path while dest is restored!
            code_cl, body_cl, s1_cl, orig_cl, _ = _run_route_case(
                "dirfd_link_cleanup_fail",
                force_path_route=False,
                force_copy_route=False,
                scenario="cleanup_unlink_fail",
            )
            self.assertEqual(code_cl, 500, body_cl)
            self.assertEqual(s1_cl.read_bytes(), orig_cl, "A02: destination must remain cleanly restored")
            self.assertTrue(body_cl.get("surviving_cleanup_paths"), body_cl)
            leftover = Path(body_cl["surviving_cleanup_paths"][0])
            self.assertTrue(leftover.is_file() and leftover.read_bytes() == orig_cl, body_cl)

    # ------------------------------------------------------------------
    # 03. P0 A04: Malformed predecessor publication_id withholds cleanup
    #             both before restoration AND on retry
    # ------------------------------------------------------------------

    def test_03_p0_a04_malformed_predecessor_publication_id_before_and_retry(self) -> None:
        with tempfile.TemporaryDirectory(prefix="maya-r13-a04-") as td:
            root = Path(td)
            malformed_vals: Sequence[Tuple[str, Any]] = (
                ("bool_true", True),
                ("bool_false", False),
                ("int", 42),
                ("float", 3.14),
                ("list", ["pub-old"]),
                ("dict", {"id": "pub-old"}),
                ("null", None),
                ("blank", "   "),
                ("empty", ""),
            )
            for label, bad_pid in malformed_vals:
                with self.subTest(malformed_type=label):
                    dd = root / f"data_{label}"
                    dd.mkdir()
                    mgr = inst_mgr.InstallManager(dd, production=False)
                    pred_doc = {"version": "2.0.0", "release_dir": str(dd / "rel1"), "publication_id": bad_pid}
                    pred_bytes = (json.dumps(pred_doc, sort_keys=True) + "\n").encode("utf-8")
                    pred_sha = hashlib.sha256(pred_bytes).hexdigest()

                    pub_doc = {"version": "2.0.0", "release_dir": str(dd / "rel2"), "publication_id": f"pub-new-{label}"}
                    pub_bytes = (json.dumps(pub_doc, sort_keys=True) + "\n").encode("utf-8")
                    pub_sha = hashlib.sha256(pub_bytes).hexdigest()
                    mgr.active_release_path.write_bytes(pub_bytes)

                    receipt = {
                        "schema": 2,
                        "publication_id": f"pub-new-{label}",
                        "published_digest": pub_sha,
                        "had_predecessor": True,
                        "predecessor_bytes_b64": base64.b64encode(pred_bytes).decode("ascii"),
                        "predecessor_sha256": pred_sha,
                    }

                    # 1) Before restoration (failed publication is live): restores bytes BUT withholds cleanup!
                    res1 = mgr.rollback_activation_receipt(receipt)
                    self.assertTrue(res1["restored"], res1)
                    self.assertFalse(res1["cleanup_authorized"], f"A04({label}): write-back MUST withhold cleanup: {res1}")
                    self.assertFalse(res1["classified"], res1)
                    self.assertEqual(mgr.active_release_path.read_bytes(), pred_bytes)

                    # 2) On retry (malformed predecessor bytes are already live): STILL withholds cleanup!
                    res2 = mgr.rollback_activation_receipt(receipt)
                    self.assertFalse(res2["restored"], res2)
                    self.assertFalse(res2["cleanup_authorized"], f"A04({label}): retry MUST withhold cleanup: {res2}")
                    self.assertFalse(res2["classified"], res2)

            # Positive control: absent legacy publication_id field STILL authorizes cleanup on restore + retry!
            dd_leg = root / "data_legacy_absent"
            dd_leg.mkdir()
            mgr_leg = inst_mgr.InstallManager(dd_leg, production=False)
            leg_pred_bytes = (json.dumps({"version": "1.9.0", "release_dir": str(dd_leg / "rel0")}, sort_keys=True) + "\n").encode("utf-8")
            leg_pred_sha = hashlib.sha256(leg_pred_bytes).hexdigest()
            leg_pub_bytes = (json.dumps({"version": "2.0.0", "release_dir": str(dd_leg / "rel1"), "publication_id": "pub-leg-new"}, sort_keys=True) + "\n").encode("utf-8")
            leg_pub_sha = hashlib.sha256(leg_pub_bytes).hexdigest()
            mgr_leg.active_release_path.write_bytes(leg_pub_bytes)
            leg_receipt = {
                "schema": 2,
                "publication_id": "pub-leg-new",
                "published_digest": leg_pub_sha,
                "had_predecessor": True,
                "predecessor_bytes_b64": base64.b64encode(leg_pred_bytes).decode("ascii"),
                "predecessor_sha256": leg_pred_sha,
            }
            r_leg1 = mgr_leg.rollback_activation_receipt(leg_receipt)
            self.assertEqual(r_leg1["action"], "restored_predecessor")
            self.assertTrue(r_leg1["cleanup_authorized"])
            r_leg2 = mgr_leg.rollback_activation_receipt(leg_receipt)
            self.assertEqual(r_leg2["action"], "already_at_predecessor")
            self.assertTrue(r_leg2["cleanup_authorized"])

    # ------------------------------------------------------------------
    # 04. P1 A24: Reject '--', optional-value modes, underscore floats,
    #             exact model_bytes upper bound < 2**62
    # ------------------------------------------------------------------

    def test_04_p1_a24_double_dash_optional_modes_underscore_floats_model_bytes(self) -> None:
        with tempfile.TemporaryDirectory(prefix="maya-r13-a24-") as td:
            root = Path(td)
            gguf = _make_gguf(root / "m.gguf", arch="qwen3moe", name="M")
            core = root / "maya-core"
            opts: Dict[str, Any] = {"model": "qwen4moe", "model_path": str(gguf), "backend": "cpu"}

            # (a) Literal '--' rejected in direct extra_engine_args, saved config args, AND validate_assembled_engine_args!
            for bad_dash in (
                ["--", "--kv-tail=128"],
                ["--", "--greedy"],
                ["--greedy", "--", "--kv-tail=100"],
            ):
                with self.assertRaises(ValueError, msg=f"A24: must reject {bad_dash}"):
                    maya_cli.build_engine_command(core, opts, extra_engine_args=bad_dash)
                with self.assertRaises(ValueError, msg=f"A24: direct validate must reject {bad_dash}"):
                    maya_cli.validate_assembled_engine_args([str(core), "--serve", "--model", str(gguf), *bad_dash])
                # Saved config path via _merge_saved_config_into_opts!
                merged_opts = dict(opts)
                saved_extra = maya_cli._merge_saved_config_into_opts(
                    merged_opts, {"model_id": "qwen4moe", "model_path": str(gguf), "args": list(bad_dash)}
                )
                with self.assertRaises(ValueError, msg=f"A24: saved extras must reject {bad_dash}"):
                    maya_cli.build_engine_command(core, merged_opts, extra_engine_args=saved_extra)

            # (b) Optional-value native non-serve flags (--inspect, --plan, --bench-lane) rejected with --serve
            #     and handled explicitly in non-serve standalone validation!
            for bad_mode in (
                ["--inspect"],
                ["--inspect", str(gguf)],
                [f"--inspect={gguf}"],
                ["--plan"],
                ["--plan", "qwen4moe"],
                ["--plan=qwen4moe"],
                ["--bench-lane"],
                ["--bench-lane", "0"],
                ["--bench-lane=0"],
            ):
                with self.assertRaises(ValueError, msg=f"A24: --serve command must reject {bad_mode}"):
                    maya_cli.build_engine_command(core, opts, extra_engine_args=bad_mode)
            # Standalone non-serve validation handles optional values explicitly AND still catches trailing bad tokens!
            maya_cli.validate_assembled_engine_args([str(core), "--inspect", str(gguf), "--json"])
            maya_cli.validate_assembled_engine_args([str(core), "--plan", "qwen4moe", "--model-bytes", str((1 << 62) - 1)])
            maya_cli.validate_assembled_engine_args([str(core), "--bench-lane", "0", "--model", str(gguf)])
            with self.assertRaises(ValueError):
                maya_cli.validate_assembled_engine_args([str(core), "--inspect", str(gguf), "--kv-tail=128"])

            # (c) Underscore floats rejected across ALL float flags (temperature, top-p, min-p, ablate-scale, spec-min-p, draft-floor)!
            for flg in ("--temperature", "--top-p", "--min-p", "--ablate-scale", "--spec-min-p", "--draft-floor"):
                for bad_f in ("1_0", "0_5", " 0.5", "0.5 ", "nan", "inf"):
                    with self.assertRaises(ValueError, msg=f"A24: must reject {flg} {bad_f!r}"):
                        maya_cli.build_engine_command(core, opts, extra_engine_args=[flg, bad_f])

            # (d) Exact native upper bound for --model-bytes: [-(2**62), 2**62 - 1]
            maya_cli.validate_engine_flag_value("model_bytes", str((1 << 62) - 1))
            maya_cli.validate_engine_flag_value("model_bytes", str(-(1 << 62)))
            for bad_mb in (str(1 << 62), 1 << 62, str(-(1 << 62) - 1)):
                with self.assertRaises(ValueError, msg=f"A24: model_bytes must reject {bad_mb!r}"):
                    maya_cli.validate_engine_flag_value("model_bytes", bad_mb)
                with self.assertRaises(ValueError):
                    maya_cli.build_engine_command(core, opts, extra_engine_args=["--model-bytes", str(bad_mb)])

            # (e) Assert complete returned command array on valid saved extras!
            merged_ok = dict(opts)
            saved_ok = maya_cli._merge_saved_config_into_opts(
                merged_ok,
                {
                    "model_id": "qwen4moe",
                    "model_path": str(gguf),
                    "args": ["--temperature=0.7", "--kv-tail=128", "--model-bytes", str((1 << 62) - 1)],
                },
            )
            cmd_ok = maya_cli.build_engine_command(core, merged_ok, extra_engine_args=saved_ok)
            self.assertEqual(
                cmd_ok,
                [
                    str(core),
                    "--serve",
                    "--model",
                    str(gguf),
                    "--backend",
                    "cpu",
                    "--temperature",
                    "0.7",
                    "--kv-tail",
                    "128",
                    "--model-bytes",
                    str((1 << 62) - 1),
                ],
            )

    # ------------------------------------------------------------------
    # 05. P1 L1 P1-05: Installer is authoritative even against explicit {},
    #                  and runtime comparison runs without --built-package
    # ------------------------------------------------------------------

    def test_05_p1_l1_p105_authoritative_installer_empty_map_and_standalone_runtime(self) -> None:
        if os.name == "nt":
            self.skipTest("POSIX Linux installer L1 P1-05 test")
        linux_install = _load_linux_install_module()
        with tempfile.TemporaryDirectory(prefix="maya-r13-p105-") as td:
            root = Path(td)
            whl = _build_valid_wheel(root / f"maya_engine-{VERSION}-py3-none-any.whl", version=VERSION)
            stage, seed, pub, _, eng_bin = _stage_minimal_production_release(
                root, version=VERSION, packs=("cuda13",), tag="p105r13", app_dir=REPO_ROOT / "maya_app"
            )
            rt_files = {"runtime/python/bin/python3": b"\x7fELF-r13-bundled-py3"}
            rt_hashes = {k: hashlib.sha256(v).hexdigest() for k, v in rt_files.items()}
            dist_rt = root / "dist_rt"
            (dist_rt / "python" / "bin").mkdir(parents=True)
            (dist_rt / "python" / "bin" / "python3").write_bytes(rt_files["runtime/python/bin/python3"])
            inst_sh = _build_signed_linux_installer_with_runtime(
                root, stage, seed=seed, pub=pub, runtime_files=rt_files
            )

            # Build installed prefix WITHOUT runtime/ and with tampered runtime_bundled=False!
            pref = root / "prefix"
            with zipfile.ZipFile(whl, "r") as zf:
                for info in zf.infolist():
                    if info.filename.startswith("maya_app/"):
                        dst = pref / "app" / info.filename
                        dst.parent.mkdir(parents=True, exist_ok=True)
                        dst.write_bytes(zf.read(info.filename))
            uninst_b = (REPO_ROOT / "packaging" / "linux" / "install.py").read_bytes()
            (pref / "uninstall.py").write_bytes(uninst_b)
            bdir = pref / "bin"
            bdir.mkdir()
            mb = linux_install._render_shim(app_dir=pref / "app", data_dir=pref, python_exe=sys.executable, entry="main").encode("utf-8")
            gb = linux_install._render_shim(app_dir=pref / "app", data_dir=pref, python_exe=sys.executable, entry="gui_main").encode("utf-8")
            (bdir / "maya").write_bytes(mb)
            (bdir / "maya-gui").write_bytes(gb)
            man = {
                "schema": 4,
                "version": VERSION,
                "platform": "linux",
                "prefix": str(pref),
                "data_dir": str(pref),
                "bin_dir": str(bdir),
                "python_exe": sys.executable,
                "runtime_bundled": False,
                "owned_file_hashes": {
                    "uninstall.py": hashlib.sha256(uninst_b).hexdigest(),
                    "bin/maya": hashlib.sha256(mb).hexdigest(),
                    "bin/maya-gui": hashlib.sha256(gb).hexdigest(),
                },
            }
            (pref / "install_manifest.json").write_text(json.dumps(man), encoding="utf-8")

            # (a) Explicit empty expected_runtime_hashes={} alongside --linux-installer MUST conflict
            #     AND still enforce the installer's authoritative runtime inventory!
            good_ver = subprocess.CompletedProcess([str(eng_bin), "--version"], 0, f"maya-core {VERSION}\n", "")
            with (
                mock.patch.dict(repo_identity.PINNED_RELEASE_PUBLIC_KEYS, {"maya-v2-release-2026": pub.hex()}, clear=False),
                mock.patch("tools.check_version_consistency.subprocess.run", return_value=good_ver),
            ):
                hy_f, _, it_f, _ = check_legacy_retirement._check_hygiene_detailed(
                    REPO_ROOT,
                    release_mode=True,
                    built_package=whl,
                    installed_tree=pref,
                    staged_release_dir=stage,
                    core_bin=eng_bin,
                    linux_installer=inst_sh,
                    expected_runtime_hashes={},
                    public_key=pub,
                )
            self.assertIn("conflicting_runtime_inventory", {f["kind"] for f in hy_f}, hy_f)
            it_kinds = {f["kind"] for f in it_f}
            self.assertIn("install_receipt_runtime_mismatch", it_kinds, it_f)
            self.assertIn("install_receipt_missing_output", it_kinds, it_f)
            self.assertIn("missing_runtime_file", it_kinds, it_f)

            # (b) Python inspect_installed_tree WITHOUT expected_package_hashes STILL compares supplied runtime!
            f_nopkg, _ = check_legacy_retirement.inspect_installed_tree(
                pref,
                REPO_ROOT,
                canonical_version=VERSION,
                expected_package_hashes=None,
                expected_runtime_hashes=rt_hashes,
            )
            nkinds = {f["kind"] for f in f_nopkg}
            self.assertIn("install_receipt_runtime_mismatch", nkinds, f_nopkg)
            self.assertIn("install_receipt_missing_output", nkinds, f_nopkg)
            self.assertIn("missing_runtime_file", nkinds, f_nopkg)

            # (c) Standalone CLI WITHOUT --built-package STILL compares --bundled-runtime-dir!
            proc = subprocess.run(
                [
                    sys.executable,
                    "-B",
                    str(REPO_ROOT / "tools" / "check_legacy_retirement.py"),
                    "--root",
                    str(REPO_ROOT),
                    "--installed-tree",
                    str(pref),
                    "--bundled-runtime-dir",
                    str(dist_rt),
                    "--json",
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertNotEqual(proc.returncode, 0, proc.stdout)
            self.assertNotIn("Traceback", proc.stderr)
            rep = json.loads(proc.stdout)
            cli_kinds = {f["kind"] for f in rep.get("installed_tree_findings") or []}
            self.assertIn("install_receipt_runtime_mismatch", cli_kinds, rep)
            self.assertIn("install_receipt_missing_output", cli_kinds, rep)
            self.assertIn("missing_runtime_file", cli_kinds, rep)

    # ------------------------------------------------------------------
    # 06. P1 L1 P1-08: check_hygiene forwards require_stage_release_binding
    #                  and relative receipt data_dir rejected across CWDs
    # ------------------------------------------------------------------

    def test_06_p1_l1_p108_check_hygiene_binding_and_absolute_data_dir_across_cwds(self) -> None:
        if os.name == "nt":
            self.skipTest("POSIX L1 P1-08 wrapper/CLI CWD test")
        with tempfile.TemporaryDirectory(prefix="maya-r13-p108-") as td:
            root = Path(td)
            whl = _build_valid_wheel(root / f"maya_engine-{VERSION}-py3-none-any.whl", version=VERSION)
            stage, seed, pub, _, eng_bin = _stage_minimal_production_release(
                root, version=VERSION, packs=("cuda13",), tag="p108r13", app_dir=REPO_ROOT / "maya_app"
            )
            bundle = _create_signed_offline_bundle(
                stage,
                root / "b.zip",
                pub=pub,
                version=VERSION,
                pack_ids=("cuda13",),
                module_ids=maya_core_release_pack.IN_SCOPE_MODELS,
            )
            data_b = root / "data_b"
            mgr = inst_mgr.InstallManager(data_b, public_key=pub, production=True)
            with mock.patch.dict(repo_identity.PINNED_RELEASE_PUBLIC_KEYS, {"maya-v2-release-2026": pub.hex()}, clear=False):
                mgr.install_from_bundle(bundle, public_key=pub, probe_binary=False)

            pref = root / "prefix_ext"
            ext_bin = root / "ext_bin"
            ext_bin.mkdir()
            with zipfile.ZipFile(whl, "r") as zf:
                for info in zf.infolist():
                    if info.filename.startswith("maya_app/"):
                        dst = pref / "app" / info.filename
                        dst.parent.mkdir(parents=True, exist_ok=True)
                        dst.write_bytes(zf.read(info.filename))
            uninst_b = (REPO_ROOT / "packaging" / "linux" / "install.py").read_bytes()
            (pref / "uninstall.py").write_bytes(uninst_b)
            owned = {"uninstall.py": hashlib.sha256(uninst_b).hexdigest()}
            good_ver = subprocess.CompletedProcess([str(eng_bin), "--version"], 0, f"maya-core {VERSION}\n", "")

            # (a) Public check_hygiene wrapper MUST enforce missing data_dir (matching CLI)!
            man_missing = {
                "schema": 4,
                "version": VERSION,
                "platform": "linux",
                "prefix": str(pref),
                "bin_dir": str(ext_bin),
                "python_exe": sys.executable,
                "runtime_bundled": False,
                "owned_file_hashes": owned,
            }
            (pref / "install_manifest.json").write_text(json.dumps(man_missing), encoding="utf-8")
            with (
                mock.patch.dict(repo_identity.PINNED_RELEASE_PUBLIC_KEYS, {"maya-v2-release-2026": pub.hex()}, clear=False),
                mock.patch("tools.check_version_consistency.subprocess.run", return_value=good_ver),
            ):
                wrap_missing = check_legacy_retirement.check_hygiene(
                    REPO_ROOT,
                    release_mode=True,
                    built_package=whl,
                    installed_tree=pref,
                    data_dir=data_b,
                    staged_release_dir=stage,
                    core_bin=eng_bin,
                    public_key=pub,
                )
            self.assertIn("install_receipt_missing_data_dir", {f["kind"] for f in wrap_missing}, wrap_missing)

            # (b) Relative data_dir "." MUST be rejected through BOTH check_hygiene AND CLI from BOTH CWDs
            #     (including cwd == data_b where Path(".").resolve() would falsely equal data_b)!
            man_rel = dict(man_missing, data_dir=".")
            (pref / "install_manifest.json").write_text(json.dumps(man_rel), encoding="utf-8")
            other_cwd = root / "other_cwd"
            other_cwd.mkdir()
            orig_cwd = os.getcwd()
            try:
                for test_cwd in (data_b, other_cwd):
                    os.chdir(str(test_cwd))
                    with (
                        mock.patch.dict(repo_identity.PINNED_RELEASE_PUBLIC_KEYS, {"maya-v2-release-2026": pub.hex()}, clear=False),
                        mock.patch("tools.check_version_consistency.subprocess.run", return_value=good_ver),
                    ):
                        wrap_rel = check_legacy_retirement.check_hygiene(
                            REPO_ROOT,
                            release_mode=True,
                            built_package=whl,
                            installed_tree=pref,
                            data_dir=data_b,
                            staged_release_dir=stage,
                            core_bin=eng_bin,
                            public_key=pub,
                        )
                    rkinds = {f["kind"] for f in wrap_rel}
                    self.assertIn("install_receipt_invalid_data_dir", rkinds, f"cwd={test_cwd}: {wrap_rel}")
                    self.assertIn("install_receipt_missing_data_dir", rkinds, f"cwd={test_cwd}: {wrap_rel}")

                    proc_rel = subprocess.run(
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
                            str(pref),
                            "--data-dir",
                            str(data_b),
                            "--staged-release-dir",
                            str(stage),
                            "--core-bin",
                            str(eng_bin),
                            "--public-key",
                            pub.hex(),
                            "--json",
                        ],
                        cwd=str(test_cwd),
                        capture_output=True,
                        text=True,
                        check=False,
                    )
                    self.assertNotEqual(proc_rel.returncode, 0)
                    rep_rel = json.loads(proc_rel.stdout)
                    cli_rk = {f["kind"] for f in rep_rel.get("installed_tree_findings") or []}
                    self.assertIn("install_receipt_invalid_data_dir", cli_rk, rep_rel)
            finally:
                os.chdir(orig_cwd)

            # (c) Positive control: absolute data_dir passes from both CWDs!
            man_abs = dict(man_missing, data_dir=str(data_b))
            (pref / "install_manifest.json").write_text(json.dumps(man_abs), encoding="utf-8")
            try:
                for test_cwd in (data_b, other_cwd):
                    os.chdir(str(test_cwd))
                    with (
                        mock.patch.dict(repo_identity.PINNED_RELEASE_PUBLIC_KEYS, {"maya-v2-release-2026": pub.hex()}, clear=False),
                        mock.patch("tools.check_version_consistency.subprocess.run", return_value=good_ver),
                    ):
                        wrap_ok = check_legacy_retirement.check_hygiene(
                            REPO_ROOT,
                            release_mode=True,
                            built_package=whl,
                            installed_tree=pref,
                            data_dir=data_b,
                            staged_release_dir=stage,
                            core_bin=eng_bin,
                            public_key=pub,
                        )
                    self.assertEqual(wrap_ok, [], f"cwd={test_cwd}: {wrap_ok}")
            finally:
                os.chdir(orig_cwd)

    # ------------------------------------------------------------------
    # 07. P1 I01: Flat create_bundle spans explicit migrate_stage_layout
    #             and second publication with intact final archive bytes
    # ------------------------------------------------------------------

    def test_07_p1_i01_flat_bundle_read_spans_explicit_migration_and_second_publish(self) -> None:
        if os.name == "nt":
            self.skipTest("POSIX I01 flat reader + migration thread lock test")
        with tempfile.TemporaryDirectory(prefix="maya-r13-i01-") as td:
            root = Path(td)
            stage_a_src, seed, pub, plat, _ = _stage_minimal_production_release(
                root, version=VERSION, packs=("cuda13",), tag="i01_a", app_dir=REPO_ROOT / "maya_app"
            )
            flat_stage = _make_legacy_flat_stage_from(stage_a_src, root / "flat_stage")
            idx_a = json.loads((flat_stage / "index.json").read_text(encoding="utf-8"))
            orig_core_zip_bytes = (flat_stage / idx_a["core"][VERSION]["filename"]).read_bytes()

            reader_entered = threading.Event()
            allow_reader_finish = threading.Event()
            mig_started = threading.Event()
            mig_done = threading.Event()
            mig_errors: List[BaseException] = []
            mig_result: List[Path] = []
            reader_errors: List[BaseException] = []
            bundle_out = root / "flat_bundle_a.zip"

            mgr = inst_mgr.InstallManager(root / "mgr_data", public_key=pub, production=True)
            real_locked_sources = mgr._create_bundle_locked_sources

            def _paused_locked_sources(*args: Any, **kwargs: Any) -> Path:
                reader_entered.set()
                self.assertTrue(allow_reader_finish.wait(timeout=10.0), "timed out waiting for release signal")
                return real_locked_sources(*args, **kwargs)

            def _run_reader() -> None:
                try:
                    with mock.patch.object(mgr, "_create_bundle_locked_sources", side_effect=_paused_locked_sources):
                        mgr.create_bundle(
                            bundle_out,
                            idx_a,
                            flat_stage,
                            public_key=pub,
                            core_versions=[VERSION],
                            pack_versions={"cuda13": [VERSION]},
                            module_versions={m: [VERSION] for m in maya_core_release_pack.IN_SCOPE_MODELS},
                        )
                except BaseException as exc:
                    reader_errors.append(exc)

            def _run_migration() -> None:
                try:
                    mig_started.set()
                    mig_result.append(maya_core_release_pack.migrate_stage_layout(flat_stage))
                except BaseException as exc:
                    mig_errors.append(exc)
                finally:
                    mig_done.set()

            t_reader = threading.Thread(target=_run_reader, daemon=True)
            t_reader.start()
            self.assertTrue(reader_entered.wait(timeout=5.0), "flat reader did not enter locked sources")

            t_mig = threading.Thread(target=_run_migration, daemon=True)
            t_mig.start()
            self.assertTrue(mig_started.wait(timeout=5.0))
            # Migration MUST WAIT on .flat-read.lock and NOT install .current-generation while flat reader holds lease!
            time.sleep(0.25)
            self.assertFalse(mig_done.is_set(), "I01: migrate_stage_layout MUST block while flat create_bundle holds lease")
            self.assertFalse((flat_stage / ".current-generation").exists(), "I01: pointer must not appear while flat reader active")

            # Let flat reader finish reading A and release .flat-read.lock -> migration unblocks cleanly!
            allow_reader_finish.set()
            t_reader.join(timeout=10.0)
            t_mig.join(timeout=10.0)
            self.assertEqual(reader_errors, [], reader_errors)
            self.assertEqual(mig_errors, [], mig_errors)
            self.assertTrue(mig_done.is_set())
            self.assertTrue((flat_stage / ".current-generation").is_file())

            # Run a second publication B (different packs/bytes) retiring stale top-level files of A!
            _stage_minimal_production_release(
                root,
                version=VERSION,
                packs=("cuda12",),
                seed=seed,
                pub=pub,
                tag="i01_b",
                out_dir=flat_stage,
                allow_replace=True,
                app_dir=REPO_ROOT / "maya_app",
            )
            self.assertFalse((flat_stage / idx_a["packs"]["cuda13"][VERSION]["filename"]).exists())

            # Verify the final bundle produced by the flat reader has 100% intact original A archive bytes!
            plan_a = mgr.inspect_bundle_release_plan(bundle_out, public_key=pub, verify_member_digests=True)
            self.assertEqual(plan_a["version"], VERSION)
            with zipfile.ZipFile(bundle_out, "r") as zf:
                core_arc = next(n for n in zf.namelist() if n.endswith(idx_a["core"][VERSION]["filename"]))
                self.assertEqual(zf.read(core_arc), orig_core_zip_bytes)

    # ------------------------------------------------------------------
    # 08. P1 N15: Structured JSON + non-zero exit + zero traceback on
    #             lookup, stat, and read errors across both CLI entry points
    # ------------------------------------------------------------------

    def test_08_p1_n15_entry_point_lookup_stat_read_errors_structured_json(self) -> None:
        if os.name == "nt":
            self.skipTest("POSIX chmod 0o000 N15 lookup/stat/read test")
        if os.geteuid() == 0:
            self.skipTest("root bypasses POSIX 0o000 lookup permissions")
        with tempfile.TemporaryDirectory(prefix="maya-r13-n15-") as td:
            root = Path(td)

            # (a) First lookup failure on packaging/ inside a temp repo root in --release-mode --json!
            fake_repo = root / "repo"
            (fake_repo / "packaging" / "linux").mkdir(parents=True)
            (fake_repo / "VERSION").write_text("2.0.0\n", encoding="utf-8")
            unreadable_pkg = root / "locked_dir" / "pkg.whl"
            unreadable_pkg.parent.mkdir()
            unreadable_pkg.write_bytes(b"zip")
            unreadable_inst = root / "locked_inst_dir" / "installed"
            unreadable_inst.parent.mkdir()
            unreadable_inst.mkdir()

            os.chmod(str(fake_repo / "packaging"), 0o000)
            os.chmod(str(unreadable_pkg.parent), 0o000)
            os.chmod(str(unreadable_inst.parent), 0o000)
            try:
                proc_clr = subprocess.run(
                    [
                        sys.executable,
                        "-B",
                        str(REPO_ROOT / "tools" / "check_legacy_retirement.py"),
                        "--root",
                        str(fake_repo),
                        "--release-mode",
                        "--built-package",
                        str(unreadable_pkg),
                        "--installed-tree",
                        str(unreadable_inst),
                        "--json",
                    ],
                    capture_output=True,
                    text=True,
                    check=False,
                )
                self.assertNotEqual(proc_clr.returncode, 0)
                self.assertNotIn("Traceback", proc_clr.stderr)
                parsed_clr = json.loads(proc_clr.stdout)
                self.assertFalse(parsed_clr["passed"])
                all_clr_f = (parsed_clr.get("hygiene_findings") or []) + (parsed_clr.get("installed_tree_findings") or [])
                self.assertTrue(all_clr_f, parsed_clr)

                # Standalone --installed-tree + --built-package lookup error!
                proc_sa = subprocess.run(
                    [
                        sys.executable,
                        "-B",
                        str(REPO_ROOT / "tools" / "check_legacy_retirement.py"),
                        "--root",
                        str(REPO_ROOT),
                        "--installed-tree",
                        str(unreadable_inst),
                        "--built-package",
                        str(unreadable_pkg),
                        "--json",
                    ],
                    capture_output=True,
                    text=True,
                    check=False,
                )
                self.assertNotEqual(proc_sa.returncode, 0)
                self.assertNotIn("Traceback", proc_sa.stderr)
                parsed_sa = json.loads(proc_sa.stdout)
                self.assertFalse(parsed_sa["passed"])

                # check_version_consistency --json with unreadable packaging/ directory and VERSION!
                proc_vc = subprocess.run(
                    [
                        sys.executable,
                        "-B",
                        str(REPO_ROOT / "tools" / "check_version_consistency.py"),
                        "--root",
                        str(fake_repo),
                        "--json",
                    ],
                    capture_output=True,
                    text=True,
                    check=False,
                )
                self.assertNotEqual(proc_vc.returncode, 0)
                self.assertNotIn("Traceback", proc_vc.stderr)
                parsed_vc = json.loads(proc_vc.stdout)
                self.assertFalse(parsed_vc["passed"])
                self.assertTrue(parsed_vc.get("findings"), parsed_vc)
            finally:
                os.chmod(str(fake_repo / "packaging"), 0o700)
                os.chmod(str(unreadable_pkg.parent), 0o700)
                os.chmod(str(unreadable_inst.parent), 0o700)

            # (b) Simulated first-lookup PermissionError on mandatory is_dir/is_file, later stat() failure on
            #     built_package, and read failure via in-process main() -> valid JSON, rc!=0, read_error!
            bp_file = root / "bp.whl"
            bp_file.write_bytes(b"PK\x05\x06" + b"\x00" * 18)
            real_is_dir = Path.is_dir
            real_stat = Path.stat

            def _fail_packaging_is_dir(self_p: Path) -> bool:
                if self_p == REPO_ROOT / "packaging" / "linux":
                    raise PermissionError(errno.EACCES, "simulated first lookup EACCES")
                return real_is_dir(self_p)

            buf_lookup = io.StringIO()
            with (
                mock.patch.object(Path, "is_dir", _fail_packaging_is_dir),
                mock.patch("sys.stdout", buf_lookup),
            ):
                rc_lk = check_legacy_retirement.main(["--root", str(REPO_ROOT), "--release-mode", "--json"])
            self.assertNotEqual(rc_lk, 0)
            rep_lk = json.loads(buf_lookup.getvalue())
            self.assertFalse(rep_lk["passed"])
            self.assertTrue(
                any(f.get("kind") == "read_error" for f in rep_lk.get("hygiene_findings") or []),
                rep_lk,
            )

            def _fail_bp_stat(self_p: Path, *a: Any, **kw: Any) -> Any:
                if self_p == bp_file:
                    raise PermissionError(errno.EACCES, "simulated stat EACCES")
                return real_stat(self_p, *a, **kw)

            buf_out = io.StringIO()
            with (
                mock.patch.object(Path, "stat", _fail_bp_stat),
                mock.patch("sys.stdout", buf_out),
            ):
                rc_st = check_legacy_retirement.main(
                    ["--root", str(REPO_ROOT), "--installed-tree", str(root), "--built-package", str(bp_file), "--json"]
                )
            self.assertNotEqual(rc_st, 0)
            rep_st = json.loads(buf_out.getvalue())
            self.assertFalse(rep_st["passed"])
            self.assertTrue(
                any(f.get("kind") == "read_error" for f in rep_st.get("installed_tree_findings") or []),
                rep_st,
            )

    # ------------------------------------------------------------------
    # 09. P1 N19: Duplicate legacy --pack ID rejected before extraction
    #             with budget equal to distinct members
    # ------------------------------------------------------------------

    def test_09_p1_n19_duplicate_legacy_pack_budget_equal_distinct_members(self) -> None:
        with tempfile.TemporaryDirectory(prefix="maya-r13-n19-") as td:
            root = Path(td)
            seed, pub = crypto.generate_ed25519_keypair(force_pure_python=True)
            plat = ri.current_platform_id()
            elf = b"\x7fELF\x02\x01\x01\x00" + b"\x00" * 56

            core_z = root / "core.zip"
            with zipfile.ZipFile(core_z, "w", compression=zipfile.ZIP_STORED) as zf:
                zf.writestr("maya-core", elf + b"CORE" * 2048)
                zf.writestr("core_manifest.json", json.dumps({"schema": 1, "version": "2.0.0", "entrypoint": "maya-core"}))
            pack_z = root / "pack.zip"
            with zipfile.ZipFile(pack_z, "w", compression=zipfile.ZIP_STORED) as zf:
                zf.writestr("maya-backend-cuda13.so", elf + b"PACK" * 4096)
            mod_z = root / "mod.zip"
            man_bytes = (REPO_ROOT / "maya_app" / "resources" / "models" / "qwen4moe" / "manifest.json").read_bytes()
            with zipfile.ZipFile(mod_z, "w", compression=zipfile.ZIP_STORED) as zf:
                zf.writestr("modules/qwen4moe/manifest.json", man_bytes)
                zf.writestr("modules/qwen4moe/maya-model-qwen4moe.so", elf + b"MOD" * 2048)

            def _ent(p: Path, fn: str, extra: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
                b = p.read_bytes()
                d = {"filename": fn, "sha256": hashlib.sha256(b).hexdigest(), "size": len(b)}
                if extra:
                    d.update(extra)
                return d

            idx_doc = crypto.sign_index(
                {
                    "schema": 1,
                    "platform": plat,
                    "repo": repo_identity.CANONICAL_REPO_SLUG,
                    "public_key": pub.hex(),
                    "core": {"latest": "2.0.0", "2.0.0": _ent(core_z, "maya-core-2.0.0.zip", {"entrypoint": "maya-core"})},
                    "packs": {"cuda13": {"latest": "2.0.0", "2.0.0": _ent(pack_z, "maya-pack-cuda13-2.0.0.zip")}},
                    "modules": {"qwen4moe": {"latest": "2.0.0", "2.0.0": _ent(mod_z, "maya-module-qwen4moe-2.0.0.zip")}},
                },
                seed,
                force_pure_python=True,
            )
            mgr_b = inst_mgr.InstallManager(root / "b_data", public_key=pub, production=False)
            bundle = mgr_b.create_bundle(
                root / "legacy_bundle.zip",
                idx_doc,
                {
                    ("core", "core", "2.0.0"): core_z,
                    ("pack", "cuda13", "2.0.0"): pack_z,
                    ("module", "qwen4moe", "2.0.0"): mod_z,
                },
                public_key=pub,
                core_versions=["2.0.0"],
                pack_versions={"cuda13": ["2.0.0"]},
                module_versions={"qwen4moe": ["2.0.0"]},
            )

            # Exact extraction budget for the 3 distinct outer zips + inner archive files + manifest/index!
            # (strictly LESS than charging pack_z twice!)
            outer_sum = core_z.stat().st_size + pack_z.stat().st_size + mod_z.stat().st_size
            with zipfile.ZipFile(bundle, "r") as zf:
                meta_sum = sum(
                    zi.file_size for zi in zf.infolist() if zi.filename in ("index.json", "bundle_manifest.json")
                )
            inner_sum = 0
            for iz in (core_z, pack_z, mod_z):
                with zipfile.ZipFile(iz, "r") as zf:
                    inner_sum += sum(zi.file_size for zi in zf.infolist())
            exact_distinct_budget = outer_sum + meta_sum + inner_sum
            self.assertLess(exact_distinct_budget, exact_distinct_budget + pack_z.stat().st_size)

            # (a) Repeated legacy --pack MUST be rejected BEFORE extraction (duplicate pack error, NOT budget exhaustion)!
            mgr_dup = inst_mgr.InstallManager(root / "inst_dup", public_key=pub, production=False)
            real_budget_cls = inst_mgr._ArchiveBudget

            def _tight_budget(*a: Any, **kw: Any) -> Any:
                return real_budget_cls(max_bytes=exact_distinct_budget)

            with mock.patch.object(inst_mgr, "_ArchiveBudget", side_effect=_tight_budget):
                with self.assertRaises(inst_mgr.BundleError) as cm_dup:
                    mgr_dup.install_from_bundle(
                        bundle, public_key=pub, packs=["cuda13", "cuda13"], probe_binary=False
                    )
            dup_msg = str(cm_dup.exception).lower()
            self.assertTrue(
                "duplicate pack" in dup_msg or "conflicting backend packs" in dup_msg,
                f"unexpected pre-extraction duplicate-pack error: {dup_msg!r}",
            )

            # (b) Distinct pack selection with the EXACT distinct-member budget SUCCEEDS cleanly!
            mgr_ok = inst_mgr.InstallManager(root / "inst_ok", public_key=pub, production=False)
            with mock.patch.object(inst_mgr, "_ArchiveBudget", side_effect=_tight_budget):
                bres = mgr_ok.install_from_bundle(bundle, public_key=pub, packs=["cuda13"], probe_binary=False)
            self.assertEqual([p.item_id for p in bres.packs], ["cuda13"])

    # ------------------------------------------------------------------
    # 10. P1 N23: Mutable stage missing lock fails closed even on EACCES;
    #             structured JSON on lookup and lock-creation errors
    # ------------------------------------------------------------------

    def test_10_p1_n23_mutable_stage_missing_lock_fails_closed_and_cli_json_errors(self) -> None:
        if os.name == "nt":
            self.skipTest("POSIX N23 permission / lock test")
        with tempfile.TemporaryDirectory(prefix="maya-r13-n23-") as td:
            root = Path(td)
            stage, seed, pub, plat, eng_bin = _stage_minimal_production_release(
                root, version=VERSION, packs=("cuda13",), tag="n23r13", app_dir=REPO_ROOT / "maya_app"
            )
            gen_dir = maya_core_release_pack.resolve_stage_generation_dir(stage)
            # Remove .leases/ while stage directories remain 0o755 (MUTABLE by publisher)!
            shutil.rmtree(stage / ".generations" / ".leases")
            os.chmod(str(stage), 0o755)
            os.chmod(str(stage / ".generations"), 0o755)
            idx_doc = json.loads((gen_dir / "index.json").read_text(encoding="utf-8"))

            # (a) Simulate a separate read-only account hitting EACCES trying to create the missing lock
            #     on a mutable 0o755 publisher-writable stage -> MUST FAIL CLOSED in BOTH packer & manager!
            real_open = os.open

            def _eacces_on_lock_create(path_s: Any, flags: int, *a: Any, **kw: Any) -> int:
                if ".leases" in str(path_s) and (flags & os.O_CREAT):
                    raise PermissionError(errno.EACCES, "non-owner reader cannot create lock in 0o755 dir")
                return real_open(path_s, flags, *a, **kw)

            with (
                mock.patch("os.open", side_effect=_eacces_on_lock_create),
                mock.patch("os.access", return_value=False),
            ):
                vres_mut = maya_core_release_pack.verify_staging_dir(
                    stage,
                    pub.hex(),
                    production=False,
                    enforce_pinned_key=False,
                    enforce_version_consistency=False,
                )
                self.assertFalse(vres_mut.ok, "N23: missing lock on mutable 0o755 stage MUST fail closed!")
                self.assertTrue(vres_mut.errors)

                mgr = inst_mgr.InstallManager(root / "mgr_mut", public_key=pub, production=True)
                with self.assertRaises(inst_mgr.BundleError):
                    mgr.create_bundle(
                        root / "mut_bundle.zip",
                        idx_doc,
                        stage,
                        public_key=pub,
                        core_versions=[VERSION],
                        pack_versions={"cuda13": [VERSION]},
                        module_versions={m: [VERSION] for m in maya_core_release_pack.IN_SCOPE_MODELS},
                    )

            # (b) Explicit readonly_snapshot=True allows lockless verification cleanly under full production policy!
            good_ver = subprocess.CompletedProcess([str(eng_bin), "--version"], 0, f"maya-core {VERSION}\n", "")
            with (
                mock.patch("os.open", side_effect=_eacces_on_lock_create),
                mock.patch("os.access", return_value=False),
                mock.patch.dict(repo_identity.PINNED_RELEASE_PUBLIC_KEYS, {"maya-v2-release-2026": pub.hex()}, clear=False),
                mock.patch("tools.check_version_consistency.subprocess.run", return_value=good_ver),
            ):
                vres_ro_flag = maya_core_release_pack.verify_staging_dir(
                    stage,
                    pub.hex(),
                    production=True,
                    core_bin=eng_bin,
                    repo_root=REPO_ROOT,
                    readonly_snapshot=True,
                )
            self.assertTrue(vres_ro_flag.ok, vres_ro_flag.errors)

            # (c) First directory lookup error in verify_staging_dir / CLI --verify --json -> valid JSON, zero traceback!
            if os.geteuid() != 0:
                locked_parent = root / "locked_parent"
                locked_parent.mkdir()
                locked_stage = locked_parent / "stage"
                locked_stage.mkdir()
                os.chmod(str(locked_parent), 0o000)
                try:
                    proc_v = subprocess.run(
                        [
                            sys.executable,
                            "-B",
                            str(REPO_ROOT / "tools" / "maya_core_release_pack.py"),
                            "--verify",
                            str(locked_stage),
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
                    self.assertNotEqual(proc_v.returncode, 0)
                    self.assertNotIn("Traceback", proc_v.stderr)
                    rep_v = json.loads(proc_v.stdout)
                    self.assertFalse(rep_v["ok"])
                    self.assertTrue(rep_v["errors"])
                finally:
                    os.chmod(str(locked_parent), 0o700)

            # (d) Lock creation OSError inside _provision_generation_lease_lock wrapped in ReleasePackError & JSON!
            with mock.patch("os.open", side_effect=PermissionError(errno.EACCES, "simulated lock mkdir/open fail")):
                with self.assertRaises(maya_core_release_pack.ReleasePackError):
                    maya_core_release_pack._provision_generation_lease_lock(stage / ".generations", gen_dir.name)

    # ------------------------------------------------------------------
    # 11. P1 N25: Failed required signature stops BEFORE opening TAR,
    #             and skipped regular TAR members count toward byte cap
    # ------------------------------------------------------------------

    def test_11_p1_n25_failed_sig_stops_before_tar_and_skipped_tar_members_counted(self) -> None:
        if os.name == "nt":
            self.skipTest("POSIX Linux installer N25 test")
        with tempfile.TemporaryDirectory(prefix="maya-r13-n25-") as td:
            root = Path(td)
            stage, seed, pub, _, _ = _stage_minimal_production_release(
                root, version=VERSION, packs=("cuda13",), tag="n25r13", app_dir=REPO_ROOT / "maya_app"
            )
            rt_files = {"runtime/python/bin/python3": b"\x7fELF-n25r13-py3"}
            inst_sh = _build_signed_linux_installer_with_runtime(
                root,
                stage,
                seed=seed,
                pub=pub,
                runtime_files=rt_files,
                extra_tar_members=[
                    ("MayaEngine.desktop", b"D" * 4096),
                    ("skipped_blob_1.dat", b"S" * 4096),
                    ("skipped_blob_2.dat", b"T" * 4096),
                    ("skipped_blob_3.dat", b"U" * 4096),
                ],
            )
            sig_p = root / f"{inst_sh.name}.sig"
            good_sig_txt = sig_p.read_text(encoding="ascii")

            # (a) Corrupt required detached Ed25519 signature (with matching payload SHA-256!):
            #     MUST stop BEFORE tarfile.open() and return runtime_hashes=None!
            sig_p.write_text(("00" * 64) + "\n", encoding="ascii")
            with (
                mock.patch.dict(repo_identity.PINNED_RELEASE_PUBLIC_KEYS, {"maya-v2-release-2026": pub.hex()}, clear=False),
                mock.patch("tarfile.open", side_effect=AssertionError("N25: TAR MUST NOT open after signature failure")),
            ):
                _chk_bad, f_bad, rt_bad = check_version_consistency._inspect_linux_installer_bounded_with_runtime(
                    inst_sh, VERSION, root=REPO_ROOT, public_key=pub, require_production=True
                )
            self.assertIsNone(rt_bad)
            self.assertTrue(any(f.get("surface") == "linux_installer:signature" for f in f_bad), f_bad)

            # Missing required sidecar with require_production=True also stops BEFORE tarfile.open()!
            sig_p.unlink()
            with (
                mock.patch.dict(repo_identity.PINNED_RELEASE_PUBLIC_KEYS, {"maya-v2-release-2026": pub.hex()}, clear=False),
                mock.patch("tarfile.open", side_effect=AssertionError("N25: TAR MUST NOT open when required sig missing")),
            ):
                _chk_miss, f_miss, rt_miss = check_version_consistency._inspect_linux_installer_bounded_with_runtime(
                    inst_sh, VERSION, root=REPO_ROOT, public_key=pub, require_production=True
                )
            self.assertIsNone(rt_miss)
            self.assertTrue(any(f.get("surface") == "linux_installer:signature" for f in f_miss), f_miss)

            # (b) Restore valid signature, then verify multiple skipped regular TAR files (each <= cap)
            #     that collectively exceed max_streamed_bytes trigger the cap and return runtime_hashes=None!
            sig_p.write_text(good_sig_txt, encoding="ascii")
            # Build a tiny installer with 4 skipped 64 KiB members (256 KiB total skipped) and set cap strictly below
            # total streamed size (accounting for install.py + release-bundle.zip + app + runtime + skipped) yet above
            # the sum WITHOUT the skipped files!
            base_inst = _build_signed_linux_installer_with_runtime(
                root,
                stage,
                seed=seed,
                pub=pub,
                runtime_files=rt_files,
                name="base_inst.sh",
            )
            base_bytes = base_inst.read_bytes()
            base_off = base_bytes.index(b"\n__MAYA_PAYLOAD_BELOW__\n") + len(b"\n__MAYA_PAYLOAD_BELOW__\n")
            with tarfile.open(fileobj=io.BytesIO(base_bytes[base_off:]), mode="r:gz") as tf_base:
                base_sum = sum(m.size for m in tf_base if m.isfile())

            skip_chunk_size = 64 * 1024
            padded_inst = _build_signed_linux_installer_with_runtime(
                root,
                stage,
                seed=seed,
                pub=pub,
                runtime_files=rt_files,
                extra_tar_members=[
                    ("MayaEngine.desktop", b"D" * skip_chunk_size),
                    ("extra_skip_1.dat", b"E" * skip_chunk_size),
                    ("extra_skip_2.dat", b"F" * skip_chunk_size),
                    ("extra_skip_3.dat", b"G" * skip_chunk_size),
                ],
                name="padded_inst.sh",
            )
            # Cap allows ALL non-skipped files plus ONE skipped file, so each skipped file individually fits
            # if skipped files weren't accumulated, yet their aggregate (4 * 64 KiB) exceeds the cap!
            cap_between = base_sum + skip_chunk_size + 1024
            with mock.patch.dict(repo_identity.PINNED_RELEASE_PUBLIC_KEYS, {"maya-v2-release-2026": pub.hex()}, clear=False):
                _chk_ok, f_ok, rt_ok = check_version_consistency._inspect_linux_installer_bounded_with_runtime(
                    base_inst, VERSION, root=REPO_ROOT, public_key=pub, max_streamed_bytes=cap_between
                )
                self.assertEqual(f_ok, [], f_ok)
                self.assertIsNotNone(rt_ok)

                _chk_pad, f_pad, rt_pad = check_version_consistency._inspect_linux_installer_bounded_with_runtime(
                    padded_inst, VERSION, root=REPO_ROOT, public_key=pub, max_streamed_bytes=cap_between
                )
            self.assertIsNone(rt_pad, "N25: aggregate skipped regular files exceeding cap MUST return no inventory")
            self.assertTrue(
                any("stream cap" in str(f.get("error")) for f in f_pad),
                f"N25: expected bounded stream cap finding for skipped files, got {f_pad}",
            )

    # ------------------------------------------------------------------
    # 12. P1 N26: Caller-owned parent dir mode (0o700) unchanged across
    #             both busy and successful flat-stage conversions
    # ------------------------------------------------------------------

    def test_12_p1_n26_caller_parent_dir_mode_0700_unchanged(self) -> None:
        if os.name == "nt":
            self.skipTest("POSIX 0o700 parent permission test")
        with tempfile.TemporaryDirectory(prefix="maya-r13-n26-") as td:
            root = Path(td)
            src_stage, seed, pub, _, _ = _stage_minimal_production_release(
                root, version=VERSION, packs=("cuda13",), tag="n26_src", app_dir=REPO_ROOT / "maya_app"
            )
            caller_parent = root / "private_0700_parent"
            caller_parent.mkdir(mode=0o700)
            os.chmod(str(caller_parent), 0o700)
            self.assertEqual(stat.S_IMODE(caller_parent.stat().st_mode), 0o700)

            flat_stage = _make_legacy_flat_stage_from(src_stage, caller_parent / "flat_stage")

            # (a) Busy conversion (reader holds shared flat lease): parent stays 0o700!
            with maya_core_release_pack.acquire_stage_generation_lease(flat_stage):
                with self.assertRaises(maya_core_release_pack.ReleasePackError):
                    _stage_minimal_production_release(
                        root,
                        version=VERSION,
                        packs=("cuda13",),
                        seed=seed,
                        pub=pub,
                        tag="n26_busy",
                        out_dir=flat_stage,
                        allow_replace=True,
                        app_dir=REPO_ROOT / "maya_app",
                    )
            self.assertEqual(
                stat.S_IMODE(caller_parent.stat().st_mode),
                0o700,
                "N26: busy conversion MUST NOT alter caller-owned 0o700 parent directory mode!",
            )

            # (b) Successful conversion: parent STILL stays 0o700!
            _stage_minimal_production_release(
                root,
                version=VERSION,
                packs=("cuda13",),
                seed=seed,
                pub=pub,
                tag="n26_ok",
                out_dir=flat_stage,
                allow_replace=True,
                app_dir=REPO_ROOT / "maya_app",
            )
            self.assertEqual(
                stat.S_IMODE(caller_parent.stat().st_mode),
                0o700,
                "N26: successful conversion MUST NOT alter caller-owned 0o700 parent directory mode!",
            )

            # (c) Explicit migrate_stage_layout on a fresh flat stage under 0o700 parent: STILL 0o700!
            flat_mig = _make_legacy_flat_stage_from(src_stage, caller_parent / "flat_mig")
            maya_core_release_pack.migrate_stage_layout(flat_mig)
            self.assertEqual(stat.S_IMODE(caller_parent.stat().st_mode), 0o700)

    # ------------------------------------------------------------------
    # 13. P1 N27: Linux rollback live displaced path tracking on first
    #             flush, digest read, and post-restore flush errors
    # ------------------------------------------------------------------

    def test_13_p1_n27_linux_rollback_new_file_live_path_on_flush_hash_restore_errors(self) -> None:
        if os.name == "nt":
            self.skipTest("POSIX Linux installer N27 test")
        linux_install = _load_linux_install_module()
        with tempfile.TemporaryDirectory(prefix="maya-r13-n27-") as td:
            root = Path(td)
            planned_bytes = b"# PLANNED-N27\n"
            planned_sha = hashlib.sha256(planned_bytes).hexdigest()
            edited_bytes = b"# USER-EDIT-N27\n"
            later_bytes = b"# LATER-OCCUPANT-N27\n"

            # (a1) First directory flush fails while dst is free -> restored to dst, retained_path == dst!
            d1 = root / "first_flush_free"
            d1.mkdir()
            f1 = d1 / "new_file.py"
            f1.write_bytes(edited_bytes)
            with mock.patch.object(linux_install, "_fsync_dir", side_effect=OSError(errno.EIO, "first flush EIO")):
                ok1, ret1, msg1 = linux_install._remove_new_file_verified_linux(f1, planned_sha)
            self.assertFalse(ok1)
            self.assertEqual(ret1, f1, msg1)
            self.assertTrue(f1.is_file() and f1.read_bytes() == edited_bytes)
            self.assertIn(str(f1), msg1)

            # (a2) First directory flush fails AND later occupant took dst -> retained at displaced path!
            d2 = root / "first_flush_occupied"
            d2.mkdir()
            f2 = d2 / "new_file.py"
            f2.write_bytes(edited_bytes)

            def _fail_first_flush_and_occupy(par: Path) -> None:
                if not f2.exists():
                    f2.write_bytes(later_bytes)
                raise OSError(errno.EIO, "first flush EIO with later occupant")

            with mock.patch.object(linux_install, "_fsync_dir", side_effect=_fail_first_flush_and_occupy):
                ok2, ret2, msg2 = linux_install._remove_new_file_verified_linux(f2, planned_sha)
            self.assertFalse(ok2)
            self.assertIsNotNone(ret2)
            assert ret2 is not None
            self.assertNotEqual(ret2, f2)
            self.assertTrue(ret2.is_file() and ret2.read_bytes() == edited_bytes)
            self.assertEqual(f2.read_bytes(), later_bytes)
            self.assertIn(str(ret2), msg2)

            # (b) Digest read fails -> restored to dst (free) OR retained at displaced path (occupied)!
            d3 = root / "hash_fail_free"
            d3.mkdir()
            f3 = d3 / "new_file.py"
            f3.write_bytes(edited_bytes)
            with mock.patch.object(linux_install, "_sha256_file", side_effect=OSError(errno.EIO, "digest read EIO")):
                ok3, ret3, msg3 = linux_install._remove_new_file_verified_linux(f3, planned_sha)
            self.assertFalse(ok3)
            self.assertEqual(ret3, f3, msg3)
            self.assertTrue(f3.is_file() and f3.read_bytes() == edited_bytes)
            self.assertIn(str(f3), msg3)

            d4 = root / "hash_fail_occupied"
            d4.mkdir()
            f4 = d4 / "new_file.py"
            f4.write_bytes(edited_bytes)

            def _fail_hash_and_occupy(_p: Path) -> str:
                f4.write_bytes(later_bytes)
                raise OSError(errno.EIO, "digest read EIO with occupant")

            with mock.patch.object(linux_install, "_sha256_file", side_effect=_fail_hash_and_occupy):
                ok4, ret4, msg4 = linux_install._remove_new_file_verified_linux(f4, planned_sha)
            self.assertFalse(ok4)
            self.assertIsNotNone(ret4)
            assert ret4 is not None
            self.assertTrue(ret4.is_file() and ret4.read_bytes() == edited_bytes)
            self.assertEqual(f4.read_bytes(), later_bytes)
            self.assertIn(str(ret4), msg4)

            # (c) Mismatch restore SUCCEEDS, THEN post-restore flush fails -> MUST report dst (NEVER vanished disp)!
            d5 = root / "post_restore_flush_fail"
            d5.mkdir()
            f5 = d5 / "new_file.py"
            f5.write_bytes(edited_bytes)
            real_fsync_dir = linux_install._fsync_dir
            flush_calls = {"n": 0}

            def _fail_second_flush(par: Path) -> None:
                flush_calls["n"] += 1
                if flush_calls["n"] == 2:
                    raise OSError(errno.EIO, "post-restore flush EIO")
                return real_fsync_dir(par)

            with mock.patch.object(linux_install, "_fsync_dir", side_effect=_fail_second_flush):
                ok5, ret5, msg5 = linux_install._remove_new_file_verified_linux(f5, planned_sha)
            self.assertFalse(ok5)
            self.assertEqual(ret5, f5, f"N27: post-restore flush error MUST report restored dst, got {ret5}: {msg5}")
            self.assertTrue(f5.is_file() and f5.read_bytes() == edited_bytes)
            self.assertIn(str(f5), msg5)
            self.assertNotIn(".rbnew", msg5, f"N27: MUST NOT falsely report vanished displaced name: {msg5}")

    # ------------------------------------------------------------------
    # 14. P1 N28: Lookup error right after lock acquisition NEVER leaks fd
    #             (subsequent exclusive lock succeeds in the same process)
    # ------------------------------------------------------------------

    def test_14_p1_n28_lease_fd_closed_on_immediate_recheck_error(self) -> None:
        if os.name == "nt":
            self.skipTest("POSIX N28 same-process flock leak test")
        with tempfile.TemporaryDirectory(prefix="maya-r13-n28-") as td:
            root = Path(td)
            stage, seed, pub, _, _ = _stage_minimal_production_release(
                root, version=VERSION, packs=("cuda13",), tag="n28_ptr", app_dir=REPO_ROOT / "maya_app"
            )
            gen_dir = maya_core_release_pack.resolve_stage_generation_dir(stage)
            gen_lock_p = stage / ".generations" / ".leases" / f"{gen_dir.name}.lock"
            flat_stage = _make_legacy_flat_stage_from(stage, root / "n28_flat")
            flat_lock_p = flat_stage.parent / f".{flat_stage.name}.flat-read.lock"

            def _assert_exclusive_lock_succeeds(lock_p: Path, label: str) -> None:
                ex_fd, _ = maya_core_release_pack._open_lease_fd_at_path(
                    lock_p, exclusive=True, nonblocking=True
                )
                self.assertIsNotNone(ex_fd, f"N28({label}): leaked shared lock prevented exclusive lock on {lock_p}!")
                assert ex_fd is not None
                maya_core_release_pack._unlock_and_close_lease_fd(ex_fd)

            # (a) Packer acquire_stage_generation_lease: direct, pointer, and flat paths!
            real_is_dir = Path.is_dir
            real_exists = Path.exists

            # Direct generation path recheck fails after lock acquired
            calls_d = {"n": 0}
            def _fail_direct_recheck(self_p: Path) -> bool:
                if self_p == gen_dir:
                    calls_d["n"] += 1
                    if calls_d["n"] == 2:
                        raise PermissionError(errno.EACCES, "simulated direct recheck EACCES")
                return real_is_dir(self_p)

            with mock.patch.object(Path, "is_dir", _fail_direct_recheck):
                with self.assertRaises(maya_core_release_pack.ReleasePackError):
                    with maya_core_release_pack.acquire_stage_generation_lease(gen_dir):
                        pass
            _assert_exclusive_lock_succeeds(gen_lock_p, "packer_direct")

            # Pointer generation path recheck fails after lock acquired
            calls_p = {"n": 0}
            def _fail_ptr_recheck(self_p: Path) -> bool:
                if self_p == gen_dir:
                    calls_p["n"] += 1
                    if calls_p["n"] == 2:
                        raise PermissionError(errno.EACCES, "simulated pointer recheck EACCES")
                return real_is_dir(self_p)

            with mock.patch.object(Path, "is_dir", _fail_ptr_recheck):
                with self.assertRaises(maya_core_release_pack.ReleasePackError):
                    with maya_core_release_pack.acquire_stage_generation_lease(stage):
                        pass
            _assert_exclusive_lock_succeeds(gen_lock_p, "packer_pointer")

            # Flat stage recheck (.current-generation.exists()) fails after lock acquired
            calls_f = {"n": 0}
            def _fail_flat_recheck(self_p: Path) -> bool:
                if self_p == flat_stage / ".current-generation":
                    calls_f["n"] += 1
                    if calls_f["n"] == 3:
                        raise PermissionError(errno.EACCES, "simulated flat recheck EACCES")
                return real_exists(self_p)

            with mock.patch.object(Path, "exists", _fail_flat_recheck):
                with self.assertRaises(maya_core_release_pack.ReleasePackError):
                    with maya_core_release_pack.acquire_stage_generation_lease(flat_stage):
                        pass
            _assert_exclusive_lock_succeeds(flat_lock_p, "packer_flat")

            # (b) InstallManager.create_bundle: direct, pointer, and flat paths!
            idx_doc = json.loads((gen_dir / "index.json").read_text(encoding="utf-8"))
            mgr = inst_mgr.InstallManager(root / "mgr_n28", public_key=pub, production=True)

            # Direct generation path in create_bundle
            def _fail_mgr_direct(self_p: Path) -> bool:
                if self_p == gen_dir:
                    raise PermissionError(errno.EACCES, "simulated mgr direct recheck EACCES")
                return real_is_dir(self_p)

            with mock.patch.object(Path, "is_dir", _fail_mgr_direct):
                with self.assertRaises(PermissionError):
                    mgr.create_bundle(root / "b1.zip", idx_doc, gen_dir, public_key=pub)
            _assert_exclusive_lock_succeeds(gen_lock_p, "manager_direct")

            # Pointer generation path in create_bundle
            calls_mp = {"n": 0}
            def _fail_mgr_ptr(self_p: Path) -> bool:
                if self_p == gen_dir:
                    calls_mp["n"] += 1
                    if calls_mp["n"] == 2:
                        raise PermissionError(errno.EACCES, "simulated mgr pointer recheck EACCES")
                return real_is_dir(self_p)

            with mock.patch.object(Path, "is_dir", _fail_mgr_ptr):
                with self.assertRaises(PermissionError):
                    mgr.create_bundle(root / "b2.zip", idx_doc, stage, public_key=pub)
            _assert_exclusive_lock_succeeds(gen_lock_p, "manager_pointer")

            # Flat stage path in create_bundle
            calls_mf = {"n": 0}
            def _fail_mgr_flat(self_p: Path) -> bool:
                if self_p == flat_stage / ".current-generation":
                    calls_mf["n"] += 1
                    if calls_mf["n"] == 2:
                        raise PermissionError(errno.EACCES, "simulated mgr flat recheck EACCES")
                return real_exists(self_p)

            with mock.patch.object(Path, "exists", _fail_mgr_flat):
                with self.assertRaises(PermissionError):
                    mgr.create_bundle(root / "b3.zip", idx_doc, flat_stage, public_key=pub)
            _assert_exclusive_lock_succeeds(flat_lock_p, "manager_flat")

    # ------------------------------------------------------------------
    # 15. P2 N24: Linux receipt path comparison is case-sensitive on BOTH
    #             Windows and POSIX hosts (runs on all OSes without skipping!)
    # ------------------------------------------------------------------

    def test_15_p2_n24_linux_receipt_case_sensitive_on_windows_and_posix(self) -> None:
        # Runs on BOTH Linux and Windows hosts (NO os.name skip!).
        with tempfile.TemporaryDirectory(prefix="maya-r13-n24-") as td:
            root = Path(td)
            inst_tree = root / "opt" / "Maya"
            inst_tree.mkdir(parents=True)

            # (a) Linux receipt on current host: /opt/Maya vs /opt/maya/bin MUST remain distinct!
            self.assertIsNone(
                check_legacy_retirement._relative_subdir_portable(
                    "/opt/maya/bin", "/opt/Maya", inst_tree, is_win=False
                )
            )
            self.assertEqual(
                check_legacy_retirement._relative_subdir_portable(
                    "/opt/Maya/bin", "/opt/Maya", inst_tree, is_win=False
                ),
                "bin",
            )

            # (b) Simulate Windows host (os.name == "nt") inspecting a Linux receipt even if
            #     host Path.resolve().relative_to would have case-folded D:\opt\Maya vs D:\opt\maya\bin!
            fake_win_tree = Path("D:/opt/Maya")
            fake_win_c_tree = Path("C:/Opt/Maya")
            with mock.patch.object(check_legacy_retirement.os, "name", "nt"):
                self.assertIsNone(
                    check_legacy_retirement._relative_subdir_portable(
                        "/opt/maya/bin", "/opt/Maya", fake_win_tree, is_win=False
                    ),
                    "N24: Linux receipt inspected on Windows MUST NOT case-fold /opt/Maya vs /opt/maya/bin!",
                )
                self.assertEqual(
                    check_legacy_retirement._relative_subdir_portable(
                        "/opt/Maya/bin", "/opt/Maya", fake_win_tree, is_win=False
                    ),
                    "bin",
                )
                # Windows receipt on Windows host remains case-insensitive!
                self.assertEqual(
                    check_legacy_retirement._relative_subdir_portable(
                        r"C:\Opt\maya\bin", r"C:\Opt\Maya", fake_win_c_tree, is_win=True
                    ),
                    "bin",
                )

            # (c) Windows receipt inspected from POSIX host remains case-insensitive!
            with mock.patch.object(check_legacy_retirement.os, "name", "posix"):
                self.assertEqual(
                    check_legacy_retirement._relative_subdir_portable(
                        r"C:\Opt\maya\bin", r"C:\Opt\Maya", inst_tree, is_win=True
                    ),
                    "bin",
                )

    # ------------------------------------------------------------------
    # 16. P2 N29: Repeated successful and failed staging runs leave ZERO
    #             orphaned lock files in the parent directory
    # ------------------------------------------------------------------

    def test_16_p2_n29_staging_runs_leave_zero_orphaned_lock_files(self) -> None:
        if os.name == "nt":
            self.skipTest("POSIX N29 staging parent directory listing test")
        with tempfile.TemporaryDirectory(prefix="maya-r13-n29-") as td:
            root = Path(td)
            parent = root / "stage_parent"
            parent.mkdir()
            out_dir = parent / "release_stage"

            before_names = sorted(p.name for p in parent.iterdir())
            self.assertEqual(before_names, [])

            # (a) Failed fresh production staging run (fails inside check_version_consistency):
            #     parent directory listing MUST be 100% unchanged!
            bad_ver = subprocess.CompletedProcess(["maya-core", "--version"], 0, "maya-core 9.9.9\n", "")
            seed, pub = crypto.generate_ed25519_keypair(force_pure_python=True)
            plat = ri.current_platform_id()
            src = root / "src"
            src.mkdir()
            elf = b"\x7fELF\x02\x01\x01\x00" + b"\x00" * 56
            eng_bin = src / "maya-core"
            eng_bin.write_bytes(elf + b"N29")
            eng_bin.chmod(0o755)
            plib = src / "maya-backend-cuda13.so"
            plib.write_bytes(elf + b"P")
            mods = {}
            for mid in maya_core_release_pack.IN_SCOPE_MODELS:
                mdir = src / "mods" / mid
                mdir.mkdir(parents=True, exist_ok=True)
                cat_entry = next(m for m in ri.PRODUCTION_CATALOGUE_DOC["models"] if m["id"] == mid)
                mdoc = json.loads((REPO_ROOT / "models" / mid / "manifest.json").read_text(encoding="utf-8"))
                mdoc["module_version"] = cat_entry["module_version"]
                mdoc["formats"] = list(cat_entry["formats"])
                mdoc["gguf_architecture"] = list(cat_entry["gguf_architecture"])
                mdoc["hf_model_types"] = list(cat_entry["hf_model_types"])
                mdoc["build_id"] = f"{VERSION}-n29-{mid}"
                (mdir / "manifest.json").write_text(json.dumps(mdoc), encoding="utf-8")
                ml = mdir / f"maya-model-{mid}.so"
                ml.write_bytes(elf + mid.encode("utf-8"))
                mods[mid] = mdir

            with (
                mock.patch.dict(repo_identity.PINNED_RELEASE_PUBLIC_KEYS, {"maya-v2-release-2026": pub.hex()}, clear=False),
                mock.patch("tools.check_version_consistency.subprocess.run", return_value=bad_ver),
            ):
                with self.assertRaises(maya_core_release_pack.ReleasePackError):
                    maya_core_release_pack.stage_production_release(
                        out_dir=out_dir,
                        engine_bin=eng_bin,
                        version=VERSION,
                        platform_id=plat,
                        base_url=f"https://github.com/mw00/MayaEngine/releases/download/v{VERSION}",
                        signing_seed=seed,
                        packs={"cuda13": plib},
                        modules=mods,
                        app_dir=REPO_ROOT / "maya_app",
                        repo_root=REPO_ROOT,
                        ed25519_backend="pure",
                        enforce_version_consistency=True,
                    )
            after_fail_fresh = sorted(p.name for p in parent.iterdir())
            self.assertEqual(
                after_fail_fresh,
                before_names,
                f"N29: failed fresh staging left orphan entries in parent: {after_fail_fresh}",
            )

            # (b) Repeated successful runs + failed --allow-replace run: ZERO orphan locks accumulate!
            _stage_minimal_production_release(
                root,
                version=VERSION,
                packs=("cuda13",),
                seed=seed,
                pub=pub,
                tag="n29_ok1",
                out_dir=out_dir,
                app_dir=REPO_ROOT / "maya_app",
            )
            after_ok1 = sorted(p.name for p in parent.iterdir())
            self.assertEqual(after_ok1, [".release_stage.publish.lock", "release_stage"], after_ok1)

            _stage_minimal_production_release(
                root,
                version=VERSION,
                packs=("cuda13",),
                seed=seed,
                pub=pub,
                tag="n29_ok2",
                out_dir=out_dir,
                allow_replace=True,
                app_dir=REPO_ROOT / "maya_app",
            )
            after_ok2 = sorted(p.name for p in parent.iterdir())
            self.assertEqual(after_ok2, after_ok1, f"N29: repeated staging leaked files: {after_ok2}")

            with (
                mock.patch.dict(repo_identity.PINNED_RELEASE_PUBLIC_KEYS, {"maya-v2-release-2026": pub.hex()}, clear=False),
                mock.patch("tools.check_version_consistency.subprocess.run", return_value=bad_ver),
            ):
                with self.assertRaises(maya_core_release_pack.ReleasePackError):
                    maya_core_release_pack.stage_production_release(
                        out_dir=out_dir,
                        engine_bin=eng_bin,
                        version=VERSION,
                        platform_id=plat,
                        base_url=f"https://github.com/mw00/MayaEngine/releases/download/v{VERSION}",
                        signing_seed=seed,
                        packs={"cuda13": plib},
                        modules=mods,
                        app_dir=REPO_ROOT / "maya_app",
                        repo_root=REPO_ROOT,
                        ed25519_backend="pure",
                        enforce_version_consistency=True,
                        allow_replace=True,
                    )
            after_fail2 = sorted(p.name for p in parent.iterdir())
            self.assertEqual(after_fail2, after_ok1, f"N29: failed replace staging leaked files: {after_fail2}")

    # ------------------------------------------------------------------
    # 17. Polish probe_results: Literal 'maya-core ' prefix mandatory
    # ------------------------------------------------------------------

    def test_17_probe_results_literal_maya_core_prefix_mandatory(self) -> None:
        with tempfile.TemporaryDirectory(prefix="maya-r13-probe-") as td:
            root = Path(td)
            core_dir = root / "core"
            core_dir.mkdir()
            exe = core_dir / "maya-core"
            exe.write_bytes(b"#!/bin/sh\necho ok\n")
            exe.chmod(0o755)
            (core_dir / "core_manifest.json").write_text(
                json.dumps({"schema": 1, "version": "2.0.0", "engine_abi_major": 2, "entrypoint": "maya-core", "probe_args": ["--version"]}),
                encoding="utf-8",
            )
            mgr = inst_mgr.InstallManager(root / "data", production=False)

            for bad_out in (
                "2.0.0\nmaya-core 12.0.0\n",
                "2.0.0\n",
                "v2.0.0\n",
                "other-binary 2.0.0\nmaya-core 2.0.0\n",
                "maya-core 12.0.0\n2.0.0\n",
            ):
                with mock.patch.object(inst_mgr, "_run_binary_probe", return_value=bad_out):
                    with self.assertRaises(inst_mgr.ModuleCheckError, msg=f"probe_results must reject {bad_out!r}"):
                        mgr.verify_core_dir(core_dir, version="2.0.0", entrypoint="maya-core", probe_binary=True)

            for good_out in ("maya-core 2.0.0\n", "maya-core v2.0.0 (linux)\nextra 9.9.9\n"):
                with mock.patch.object(inst_mgr, "_run_binary_probe", return_value=good_out):
                    meta_out = mgr.verify_core_dir(core_dir, version="2.0.0", entrypoint="maya-core", probe_binary=True)
                self.assertTrue(meta_out["_probe_outcome"]["ok"])
                self.assertEqual(meta_out["_probe_outcome"]["verified_ids"], ["2.0.0"])


if __name__ == "__main__":
    unittest.main()
