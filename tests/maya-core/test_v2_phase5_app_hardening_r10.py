#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Spec: docs/maya-core/spec/test-runner.md
"""Phase 5A App Hardening Round 10 regression and discriminating tests.
Covers all 20 Round 10 findings (7 P0 / 11 P1 / 2 P2) plus probe_results polish:
  P0 (7): N13, A02, A03, A04, A13, A18, A30
  P1 (11): N08, A17, A24, L1 P1-05, L1 P1-08, N10, I01, N15, N16, N17, N18
  P2 (2): A16 + L1 P2-01, A28
  Polish: probe_results exact command type, core_binary fallback, legacy module-only branch
"""

from __future__ import annotations

import base64
import datetime as dt
import errno
import hashlib
import http.client
import importlib.util
import io
import json
import os
import re
import shutil
import struct
import subprocess
import sys
import tarfile
import tempfile
import threading
import unittest
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from maya_app import cli as maya_cli  # noqa: E402
from maya_app import config_store  # noqa: E402
from maya_app import launch as maya_launch  # noqa: E402
from maya_app import registry  # noqa: E402
from maya_app.install import bootstrap as inst_boot  # noqa: E402
from maya_app.install import crypto  # noqa: E402
from maya_app.install import manager as inst_mgr  # noqa: E402
from maya_app.install import release_index as ri  # noqa: E402
from maya_app.install import repo_identity  # noqa: E402
from maya_app.resources import (  # noqa: E402
    REQUIRED_APP_PYTHON_MODULES,
    REQUIRED_LOCALE_FILES,
    REQUIRED_MODEL_MANIFESTS,
    REQUIRED_WEB_RESOURCES,
    validate_app_directory,
    validate_app_zip,
    validate_wheel_zip,
)
from maya_app.serve import http_server  # noqa: E402
from maya_app.serve import models_control  # noqa: E402
from tools import check_legacy_retirement  # noqa: E402
from tools import check_version_consistency  # noqa: E402
from tools import maya_core_cutover  # noqa: E402
from tools import maya_core_release_pack  # noqa: E402


def _load_module_from_path(name: str, path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _load_linux_install_module() -> Any:
    return _load_module_from_path("_maya_linux_install_r10", REPO_ROOT / "packaging" / "linux" / "install.py")


def _load_launcher_pyw_module() -> Any:
    import importlib.machinery

    p = REPO_ROOT / "packaging" / "windows" / "launcher.pyw"
    loader = importlib.machinery.SourceFileLoader("_maya_launcher_pyw_r10", str(p))
    spec = importlib.util.spec_from_loader(loader.name, loader)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


VERSION = (REPO_ROOT / "VERSION").read_text(encoding="utf-8").strip()


def _make_gguf(path: Path, *, arch: str = "qwen3moe", name: str = "Qwen4") -> Path:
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
        buf += struct.pack("<I", 8)  # GGUF_TYPE_STRING
        buf += struct.pack("<Q", len(vb)) + vb
    path.write_bytes(bytes(buf))
    return path


def _make_fitq_v1(
    path: Path,
    *,
    arch: str = "qwen4moe",
    name: str = "Qwen4",
    tensor_record: Optional[Dict[str, Any]] = None,
    include_null_source_files: bool = False,
    source_files: Optional[Dict[str, Dict[str, Any]]] = None,
) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload_bytes = b"\x11" * 128
    tsha = {"w": hashlib.sha256(payload_bytes).hexdigest()}
    rec = (
        dict(tensor_record)
        if tensor_record is not None
        else {
            "dtype": "BF16",
            "kind": "exact",
            "layer": -1,
            "parts": {"data": [0, len(payload_bytes)]},
            "role": "exact_misc",
            "shape": [len(payload_bytes) // 2],
        }
    )
    tensors = {"w": rec}
    w_in = json.dumps({"tensor_sha256": tsha, "tensors": tensors}, separators=(",", ":"), sort_keys=True)
    weights_sha = hashlib.sha256(w_in.encode("utf-8")).hexdigest()
    meta: Dict[str, Any] = {
        "names": {
            "embedding": "model.embed_tokens.weight",
            "experts": "model.layers.%d.mlp.experts",
            "head": "lm_head.weight",
            "layers": "model.layers.%d",
        },
        "partial": None,
        "signature": "0" * 64,
        "tensor_sha256": tsha,
        "weights_sha256": weights_sha,
        "model": {"architecture": arch, "name": name},
    }
    if include_null_source_files:
        meta["source_files"] = None
    elif source_files is not None:
        meta["source_files"] = dict(source_files)
    doc = {
        "format": "FITQ",
        "meta": meta,
        "tensors": tensors,
        "version": 1,
    }
    raw_zero = json.dumps(doc, separators=(",", ":"), sort_keys=True)
    sig = hashlib.sha256(raw_zero.encode("utf-8")).hexdigest()
    raw_signed = raw_zero.replace('"signature":"' + ("0" * 64) + '"', f'"signature":"{sig}"', 1).encode("utf-8")
    pad = (64 - ((16 + len(raw_signed)) % 64)) % 64
    hdr_bytes = raw_signed + (b" " * pad)
    path.write_bytes(b"FITQ" + struct.pack("<IQ", 1, len(hdr_bytes)) + hdr_bytes + payload_bytes)
    return path


def _build_valid_wheel(
    dest: Path,
    *,
    version: str = VERSION,
    wheel_bytes: Optional[bytes] = None,
    entry_points_bytes: Optional[bytes] = None,
    extra_entries: Optional[Mapping[str, bytes]] = None,
) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    dist_info = f"maya_engine-{version}.dist-info"
    entries: Dict[str, bytes] = {}
    for rel_py in REQUIRED_APP_PYTHON_MODULES:
        src = REPO_ROOT / "maya_app" / rel_py
        raw = src.read_bytes()
        if rel_py == "__init__.py" and version != VERSION:
            raw = raw.decode("utf-8").replace(f'__version__ = "{VERSION}"', f'__version__ = "{version}"').encode("utf-8")
        entries[f"maya_app/{rel_py}"] = raw
    for mid in REQUIRED_MODEL_MANIFESTS:
        src = REPO_ROOT / "maya_app" / "resources" / "models" / mid / "manifest.json"
        entries[f"maya_app/resources/models/{mid}/manifest.json"] = src.read_bytes()
    for rel_web in REQUIRED_WEB_RESOURCES:
        src = REPO_ROOT / "maya_app" / "web" / rel_web
        entries[f"maya_app/web/{rel_web}"] = src.read_bytes()
    for lf in REQUIRED_LOCALE_FILES:
        src = REPO_ROOT / "maya_app" / "locales" / lf
        entries[f"maya_app/locales/{lf}"] = src.read_bytes()
    if extra_entries:
        for k, v in extra_entries.items():
            entries[k] = v
    entries[f"{dist_info}/METADATA"] = f"Metadata-Version: 2.1\nName: maya-engine\nVersion: {version}\n".encode("utf-8")
    entries[f"{dist_info}/WHEEL"] = (
        wheel_bytes
        if wheel_bytes is not None
        else b"Wheel-Version: 1.0\nGenerator: test\nRoot-Is-Purelib: true\nTag: py3-none-any\n"
    )
    entries[f"{dist_info}/entry_points.txt"] = (
        entry_points_bytes
        if entry_points_bytes is not None
        else b"[console_scripts]\nmaya = maya_app.launch:main\nmaya-gui = maya_app.launch:gui_main\n"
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
    repo_root: Optional[Path] = None,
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
    use_repo = repo_root or REPO_ROOT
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
            repo_root=use_repo,
            ed25519_backend="pure",
            enforce_version_consistency=(version == VERSION and repo_root is None),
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
) -> Path:
    gen_dir = maya_core_release_pack.resolve_stage_generation_dir(stage_dir)
    idx_doc = json.loads((gen_dir / "index.json").read_text(encoding="utf-8"))
    mgr = inst_mgr.InstallManager(bundle_zip.parent / f"_bundle_tmp_{bundle_zip.stem}", public_key=pub, production=True)
    return mgr.create_bundle(
        bundle_zip,
        idx_doc,
        gen_dir,
        public_key=pub,
        core_versions=[version],
        pack_versions={pid: [version] for pid in pack_ids},
        module_versions={mid: [version] for mid in module_ids},
        include_app=True,
    )


def _build_real_signed_linux_installer(
    root: Path,
    *,
    bundle_zip: Path,
    seed: bytes,
    pub: bytes,
    out_sh: Path,
) -> Path:
    build_repo = root / f"build_repo_{out_sh.stem}"
    if build_repo.exists():
        shutil.rmtree(build_repo)
    build_repo.mkdir(parents=True)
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
    old_pin_hex = next(iter(repo_identity.PINNED_RELEASE_PUBLIC_KEYS.values()))
    ri_file.write_text(ri_file.read_text(encoding="utf-8").replace(old_pin_hex, pub.hex()), encoding="utf-8")
    key_file = root / "installer.seed"
    key_file.write_bytes(seed)
    proc = subprocess.run(
        [
            "sh",
            str(build_repo / "packaging" / "linux" / "build-installer.sh"),
            "--out",
            str(out_sh),
            "--signed-bundle",
            str(bundle_zip),
            "--signing-key-file",
            str(key_file),
        ],
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    if proc.returncode != 0:
        raise AssertionError(f"build-installer.sh failed ({proc.returncode}): {proc.stderr}\n{proc.stdout}")
    return out_sh


class TestPhase5AppHardeningR10(unittest.TestCase):
    def setUp(self) -> None:
        # These tests use synthetic signed bundles with CUDA/HIP packs and run on
        # CPU-only CI hosts. Pin the host detection used by the v2.0.2 pack-selection
        # guard so the tests do not depend on the machine's GPU or ROCm runtime.
        patches = (
            mock.patch.object(inst_mgr.InstallManager, "_detect_gpu_vendors", return_value={"cuda"}),
            mock.patch.object(inst_mgr.InstallManager, "_detect_cuda_pack", return_value="cuda13"),
            mock.patch.object(inst_mgr.InstallManager, "_linux_rocm_available", return_value=True),
        )
        for p in patches:
            p.start()
            self.addCleanup(p.stop)

    # ------------------------------------------------------------------
    # 1. P0 N13: Preserve .generations/notes/, refuse ambiguous .generations/,
    #            verify stale hashes before unlink, and exclusive temp names
    # ------------------------------------------------------------------

    def test_01_p0_n13_preserve_generations_notes_ambiguous_refusal_stale_hash_and_exclusive_tmp(self) -> None:
        if os.name == "nt":
            self.skipTest("POSIX ELF staging test")
        with tempfile.TemporaryDirectory(prefix="maya-r10-n13-") as td:
            root = Path(td)
            out_dir = root / "stage_n13"
            _, seed, pub, plat, _ = _stage_minimal_production_release(
                root, version=VERSION, packs=("cuda13", "hip"), tag="n13g1", out_dir=out_dir
            )
            # Fresh stage creates matching .generations/gen-<id>
            cur_ref = json.loads((out_dir / ".current-generation").read_text(encoding="utf-8"))
            self.assertTrue((out_dir / cur_ref["dir"]).is_dir())

            # Place operator notes BOTH at top level AND inside .generations/notes/!
            notes_dir = out_dir / ".generations" / "notes"
            notes_dir.mkdir(parents=True, exist_ok=True)
            notes_file = notes_dir / "release-notes.txt"
            notes_file.write_text("operator-owned-notes\n", encoding="utf-8")
            top_note = out_dir / "OPERATOR-README.txt"
            top_note.write_text("keep-top\n", encoding="utf-8")

            # Modify stale hip archive bytes on disk BEFORE replacing with cuda13-only (gen2):
            # Packer MUST verify stale file hash before unlink and preserve modified file!
            hip_zip = out_dir / f"maya-pack-hip-{VERSION}-{plat}.zip"
            self.assertTrue(hip_zip.is_file())
            modified_hip = b"operator-edited-hip-archive-bytes"
            hip_zip.write_bytes(modified_hip)

            # Replace twice (gen2 -> gen3) so gen1 is eligible for old-generation retirement!
            _stage_minimal_production_release(
                root, version=VERSION, packs=("cuda13",), seed=seed, pub=pub, tag="n13g2", out_dir=out_dir, allow_replace=True
            )
            _stage_minimal_production_release(
                root, version=VERSION, packs=("cuda13",), seed=seed, pub=pub, tag="n13g3", out_dir=out_dir, allow_replace=True
            )

            self.assertTrue(notes_file.is_file(), "N13: .generations/notes/ MUST NEVER be deleted!")
            self.assertEqual(notes_file.read_text(encoding="utf-8"), "operator-owned-notes\n")
            self.assertTrue(top_note.is_file())
            self.assertEqual(hip_zip.read_bytes(), modified_hip, "N13: externally modified stale file MUST be preserved")

            # Ambiguous directory: .generations/ exists WITHOUT .current-generation -> REFUSED!
            ambig = root / "ambig_stage"
            shutil.copytree(out_dir, ambig)
            (ambig / ".current-generation").unlink()
            with self.assertRaises(maya_core_release_pack.ReleasePackError):
                _stage_minimal_production_release(
                    root, version=VERSION, packs=("cuda13",), seed=seed, pub=pub, tag="n13amb", out_dir=ambig, allow_replace=True
                )

            # Exclusive temp sibling allocation when os.link fails: pre-existing sibling MUST NOT be overwritten!
            excl_dir = root / "excl_dir"
            excl_dir.mkdir()
            src_f = excl_dir / "src.bin"
            src_f.write_bytes(b"new-payload-data")
            pre_sibling = excl_dir / ".target.bin.pub-0000000000000000.tmp"
            pre_sibling.write_bytes(b"do-not-overwrite-me")
            toks = iter(["0000000000000000", "1111111111111111"])
            with (
                mock.patch("os.link", side_effect=OSError(errno.EXDEV, "cross-device link")),
                mock.patch.object(maya_core_release_pack.secrets, "token_hex", side_effect=lambda _n=8: next(toks)),
            ):
                created = maya_core_release_pack._stage_link_or_copy_exclusive(src_f, excl_dir, "target.bin")
            self.assertNotEqual(created, pre_sibling)
            self.assertEqual(pre_sibling.read_bytes(), b"do-not-overwrite-me")
            self.assertEqual(created.read_bytes(), b"new-payload-data")

    # ------------------------------------------------------------------
    # 2. P0 A02: Final parent + destination confirmation through source verify,
    #            parent rename, and rescue during quarantine unlink
    # ------------------------------------------------------------------

    def test_02_p0_a02_final_parent_and_dest_confirmation_and_rescue_on_concurrent_mutation(self) -> None:
        if os.name == "nt":
            self.skipTest("POSIX dir_fd + parent rename test")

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

        def _run_case(case_dir: Path, trigger: str) -> Tuple[int, Dict[str, Any], Path, Path, bytes]:
            models_dir = case_dir / "models"
            data_dir = case_dir / "data"
            cfg_dir = case_dir / "configs"
            models_dir.mkdir(parents=True)
            data_dir.mkdir(parents=True)
            cfg_dir.mkdir(parents=True)
            mfile1 = _make_gguf(models_dir / "A02R10-00001-of-00002.gguf", arch="qwen3moe", name="A02Model")
            mfile2 = _make_gguf(models_dir / "A02R10-00002-of-00002.gguf", arch="qwen3moe", name="A02Model")
            orig_bytes = mfile1.read_bytes()
            config_store.save_config(
                cfg_dir / "maya-qwen4moe.json",
                {"model_id": "qwen4moe", "model_path": str(mfile1), "backend": "cpu"},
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
                real_rename = os.rename
                real_open = os.open
                real_unlink = os.unlink
                restore_phase = {"active": False}
                injected = {"done": False}
                moved_dir = case_dir / "models_moved_away"

                def _fail_shard2_rename(src: Any, dst: Any, **kw: Any) -> Any:
                    if mfile2.name in str(src):
                        restore_phase["active"] = True
                        raise OSError("simulated shard-2 quarantine failure")
                    return real_rename(src, dst, **kw)

                def _patched_open(path_arg: Any, flags: int, *args: Any, **kwargs: Any) -> int:
                    fd = real_open(path_arg, flags, *args, **kwargs)
                    # Trigger right inside _verify_quarantined_handle (which opens q_name with dir_fd=q_dfd)!
                    if (
                        restore_phase["active"]
                        and not injected["done"]
                        and trigger in ("remove_during_source_verify", "parent_rename_during_verify")
                        and isinstance(path_arg, str)
                        and path_arg.endswith(mfile1.name)
                        and "dir_fd" in kwargs
                        and kwargs["dir_fd"] is not None
                        and path_arg != mfile1.name  # q_name has numeric prefix e.g. 0000_A02R10-...
                    ):
                        injected["done"] = True
                        if trigger == "remove_during_source_verify" and mfile1.exists():
                            real_unlink(mfile1)
                        elif trigger == "parent_rename_during_verify" and not moved_dir.exists():
                            real_rename(models_dir, moved_dir)
                            models_dir.mkdir()
                    return fd

                def _patched_unlink(path_arg: Any, *args: Any, **kwargs: Any) -> None:
                    real_unlink(path_arg, *args, **kwargs)
                    if (
                        restore_phase["active"]
                        and not injected["done"]
                        and trigger == "unlink_during_quarantine_unlink"
                        and isinstance(path_arg, str)
                        and path_arg.endswith(mfile1.name)
                        and path_arg != mfile1.name
                        and "dir_fd" in kwargs
                        and kwargs["dir_fd"] is not None
                    ):
                        injected["done"] = True
                        if mfile1.exists():
                            real_unlink(mfile1)

                with (
                    mock.patch("os.rename", side_effect=_fail_shard2_rename),
                    mock.patch("os.open", side_effect=_patched_open),
                    mock.patch("os.unlink", side_effect=_patched_unlink),
                ):
                    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=15.0)
                    try:
                        conn.request(
                            "POST",
                            "/api/models/delete",
                            body=json.dumps({"file": "maya-qwen4moe.json", "files": True}).encode("utf-8"),
                            headers={"Host": f"127.0.0.1:{port}", "Content-Type": "application/json"},
                        )
                        resp = conn.getresponse()
                        body = json.loads(resp.read().decode("utf-8"))
                        status = resp.status
                    finally:
                        conn.close()
                if trigger != "none":
                    self.assertTrue(injected["done"], f"A02: trigger {trigger} did not fire!")
                return status, body, models_dir, case_dir, orig_bytes
            finally:
                srv.shutdown()
                srv.server_close()
                th.join(timeout=5.0)

        with tempfile.TemporaryDirectory(prefix="maya-r10-a02-") as td:
            root = Path(td)
            for trig in ("remove_during_source_verify", "parent_rename_during_verify", "unlink_during_quarantine_unlink"):
                with self.subTest(trigger=trig):
                    st, body, _md, cdir, orig_b = _run_case(root / trig, trig)
                    self.assertEqual(st, 500, f"A02({trig}): must report 500 rollback failure: {body}")
                    rec_files = list(cdir.rglob("RECOVERY.json"))
                    self.assertTrue(rec_files, f"A02({trig}): RECOVERY.json must exist: {body}")
                    rec = json.loads(rec_files[0].read_text(encoding="utf-8"))
                    roles = [u["destination_role"] for u in rec.get("unresolved", [])]
                    self.assertIn("uncertain", roles, rec)
                    q_dir = rec_files[0].parent
                    q_copies = [p for p in q_dir.iterdir() if p.is_file() and p.name != "RECOVERY.json"]
                    self.assertTrue(q_copies, f"A02({trig}): recoverable quarantine file must exist in {q_dir}")
                    self.assertEqual(q_copies[0].read_bytes(), orig_b)

            # Positive control: clean rollback restores shard 1 and removes quarantine
            st_ok, _body_ok, md_ok, cdir_ok, orig_ok = _run_case(root / "clean_ok", "none")
            self.assertEqual(st_ok, 500)
            self.assertEqual((md_ok / "A02R10-00001-of-00002.gguf").read_bytes(), orig_ok)
            self.assertEqual(list(cdir_ok.rglob("RECOVERY.json")), [])

    # ------------------------------------------------------------------
    # 3. P0 A03: Windows move_uncertain handled BEFORE absent-live-name branch
    # ------------------------------------------------------------------

    def test_03_p0_a03_windows_move_uncertain_checked_before_absent_live_branch(self) -> None:
        ps1 = (REPO_ROOT / "packaging" / "windows" / "install-per-user.ps1").read_text(encoding="utf-8")
        idx_loop = ps1.find("for ($sIdx = $allScEntries.Count - 1")
        self.assertGreater(idx_loop, 0)
        loop_body = ps1[idx_loop : idx_loop + 4500]
        idx_unc = loop_body.find('$scState -eq "move_uncertain"')
        idx_absent = loop_body.find("if (-not $liveExists)")
        self.assertGreater(idx_unc, 0, "A03: shortcut undo loop must explicitly handle move_uncertain")
        self.assertGreater(idx_absent, 0)
        self.assertLess(
            idx_unc,
            idx_absent,
            "A03: move_uncertain MUST be handled BEFORE the absent-live-name branch so backup/ledger is never dropped",
        )
        unc_block = loop_body[idx_unc:idx_absent]
        self.assertIn("$RestoreFailed = $true", unc_block)
        self.assertIn("refusing cleanup", unc_block)

    # ------------------------------------------------------------------
    # 4. P0 A04: Explicit JSON null schema rejected & cleanup_authorized gating
    # ------------------------------------------------------------------

    def test_04_p0_a04_explicit_null_schema_and_cleanup_authorized_gating(self) -> None:
        if os.name == "nt":
            self.skipTest("POSIX ELF staging test")
        linux_install = _load_linux_install_module()
        with tempfile.TemporaryDirectory(prefix="maya-r10-a04-") as td:
            root = Path(td)
            s1, seed, pub, _, _ = _stage_minimal_production_release(root, version=VERSION, tag="a04v1")
            s2, _, _, _, _ = _stage_minimal_production_release(root, version=VERSION, seed=seed, pub=pub, tag="a04v2")
            s3, _, _, _, _ = _stage_minimal_production_release(root, version=VERSION, seed=seed, pub=pub, tag="a04v3")
            b1 = _create_signed_offline_bundle(s1, root / "b1.zip", pub=pub, version=VERSION, pack_ids=["cuda13"], module_ids=list(maya_core_release_pack.IN_SCOPE_MODELS))
            b2 = _create_signed_offline_bundle(s2, root / "b2.zip", pub=pub, version=VERSION, pack_ids=["cuda13"], module_ids=list(maya_core_release_pack.IN_SCOPE_MODELS))
            b3 = _create_signed_offline_bundle(s3, root / "b3.zip", pub=pub, version=VERSION, pack_ids=["cuda13"], module_ids=list(maya_core_release_pack.IN_SCOPE_MODELS))

            data_dir = root / "data"
            with mock.patch.dict(repo_identity.PINNED_RELEASE_PUBLIC_KEYS, {"maya-v2-release-2026": pub.hex()}, clear=False):
                mgr = inst_mgr.InstallManager(data_dir, public_key=pub, production=True)
                mgr.install_from_bundle(b1, probe_binary=False)
                rec_p = root / "rec_v2.json"
                mgr.install_from_bundle(b2, probe_binary=False, activation_receipt_path=rec_p)
                base_rec = json.loads(rec_p.read_text(encoding="utf-8"))

                # 1) Explicit JSON null "schema" MUST raise RollbackError (NOT fall into legacy!)
                null_rec = dict(base_rec)
                null_rec["schema"] = None
                null_rec.pop("publication_id", None)
                with self.assertRaises(inst_mgr.RollbackError):
                    mgr.rollback_activation_receipt(null_rec)

                # 2) Missing active_release.json with had_predecessor=True -> cleanup_authorized=False!
                act_v2_bytes = mgr.active_release_path.read_bytes()
                mgr.active_release_path.unlink()
                out_abs = mgr.rollback_activation_receipt(base_rec)
                self.assertEqual(out_abs["action"], "skipped_absent")
                self.assertFalse(out_abs["restored"])
                self.assertFalse(out_abs["cleanup_authorized"])

                # 3) Unverified / corrupt differing pointer -> action="unverified_replacement", cleanup_authorized=False!
                mgr.active_release_path.write_text('{"version":"9.9.9","release_key":"bogus"}\n', encoding="utf-8")
                out_unv = mgr.rollback_activation_receipt(base_rec)
                self.assertEqual(out_unv["action"], "unverified_replacement")
                self.assertFalse(out_unv["restored"])
                self.assertFalse(out_unv["cleanup_authorized"])

                # 4) Genuine valid newer generation (v3) -> skipped_newer_generation, cleanup_authorized=True, v3 intact!
                mgr.active_release_path.write_bytes(act_v2_bytes)
                mgr.install_from_bundle(b3, probe_binary=False)
                v3_key = json.loads(mgr.active_release_path.read_text(encoding="utf-8"))["release_key"]
                out_new = mgr.rollback_activation_receipt(base_rec)
                self.assertEqual(out_new["action"], "skipped_newer_generation")
                self.assertFalse(out_new["restored"])
                self.assertTrue(out_new["cleanup_authorized"])
                self.assertEqual(json.loads(mgr.active_release_path.read_text(encoding="utf-8"))["release_key"], v3_key)

                # 5) Absent "schema" key (legacy receipt) still works and authorizes cleanup on verified restore!
                mgr.active_release_path.write_bytes(act_v2_bytes)
                leg_absent = dict(base_rec)
                leg_absent.pop("schema", None)
                leg_absent.pop("publication_id", None)
                out_leg = mgr.rollback_activation_receipt(leg_absent)
                self.assertTrue(out_leg["restored"])
                self.assertTrue(out_leg["cleanup_authorized"])

            # 6) Linux installer rollback when active_release.json vanished -> MUST preserve backup, receipt & helper!
            pref = root / "prefix_a04"
            inst_data = root / "inst_data_a04"
            bin_dir = root / "bin_a04"
            desk_dir = root / "desk_a04"
            p1 = _build_linux_payload_dir(root / "p1")
            shutil.copy2(b1, p1 / "release-bundle.zip")
            with mock.patch.dict(repo_identity.PINNED_RELEASE_PUBLIC_KEYS, {"maya-v2-release-2026": pub.hex()}, clear=False):
                linux_install.install_maya_linux(
                    payload_dir=p1, prefix=pref, data_dir=inst_data, bin_dir=bin_dir, desktop_dir=desk_dir,
                    probe_binary=False, public_keys=[pub.hex()],
                )
            p2 = _build_linux_payload_dir(root / "p2")
            shutil.copy2(b2, p2 / "release-bundle.zip")

            def _vanish_active_and_fail(*args: Any, **kwargs: Any) -> str:
                act = inst_data / "active_release.json"
                if act.exists():
                    act.unlink()
                raise RuntimeError("late failure after pointer vanished")

            with (
                mock.patch.dict(repo_identity.PINNED_RELEASE_PUBLIC_KEYS, {"maya-v2-release-2026": pub.hex()}, clear=False),
                mock.patch.object(linux_install, "_desktop_exec_escape", side_effect=_vanish_active_and_fail),
            ):
                with self.assertRaises(RuntimeError):
                    linux_install.install_maya_linux(
                        payload_dir=p2, prefix=pref, data_dir=inst_data, bin_dir=bin_dir, desktop_dir=desk_dir,
                        probe_binary=False, public_keys=[pub.hex()],
                    )
            backups = list(pref.glob(".backup-install-*"))
            self.assertTrue(backups, "A04: backup dir with saved predecessor receipt & helper MUST be preserved on skipped_absent")
            self.assertTrue((backups[0] / "activation_receipt.json").is_file())
            self.assertTrue((backups[0] / ".rollback_helper_app").is_dir())

    # ------------------------------------------------------------------
    # 5. P0 A13: Safetensors duplicate keys, FITQ per-kind fields & null source_files
    # ------------------------------------------------------------------

    def test_05_p0_a13_safetensors_duplicate_keys_fitq_kind_fields_and_null_source_files(self) -> None:
        with tempfile.TemporaryDirectory(prefix="maya-r10-a13-") as td:
            root = Path(td)

            # 1) Safetensors duplicate JSON header keys -> REJECTED!
            dup_st = root / "dup.safetensors"
            raw_hdr = (
                b'{"__metadata__":{"architecture":"qwen3moe"},'
                b'"w":{"dtype":"F16","shape":[2,2],"data_offsets":[0,8]},'
                b'"w":{"dtype":"F16","shape":[2,2],"data_offsets":[0,8]}}'
            )
            dup_st.write_bytes(struct.pack("<Q", len(raw_hdr)) + raw_hdr + (b"\x01" * 8))
            self.assertIsNone(
                registry.inspect_safetensors_files_identity([dup_st]),
                "A13: duplicate keys in safetensors header MUST be rejected",
            )

            # 2) FITQ kind="exact" missing required "dtype" (even with paired .fitq.json sidecar!) -> REJECTED!
            f_nodtype_dir = root / "fitq_nodtype"
            f_nodtype = _make_fitq_v1(
                f_nodtype_dir / "model.fitq",
                arch="qwen4moe",
                tensor_record={
                    "kind": "exact",
                    "layer": -1,
                    "parts": {"data": [0, 128]},
                    "role": "exact_misc",
                    "shape": [64],
                },
            )
            (f_nodtype_dir / "model.fitq.json").write_text(
                json.dumps({"format": "FITQ", "architecture": "qwen4moe", "file": "model.fitq"}), encoding="utf-8"
            )
            self.assertIsNone(
                registry.inspect_fitq_identity(f_nodtype),
                "A13: FITQ kind='exact' missing dtype MUST be rejected before consulting sidecar",
            )

            # 3) FITQ explicit JSON null meta.source_files (even with sidecar!) -> REJECTED!
            f_nullsf_dir = root / "fitq_nullsf"
            f_nullsf = _make_fitq_v1(
                f_nullsf_dir / "model.fitq",
                arch="qwen4moe",
                include_null_source_files=True,
            )
            (f_nullsf_dir / "model.fitq.json").write_text(
                json.dumps({"format": "FITQ", "architecture": "qwen4moe", "file": "model.fitq"}), encoding="utf-8"
            )
            self.assertIsNone(
                registry.inspect_fitq_identity(f_nullsf),
                "A13: explicit null meta.source_files MUST be rejected",
            )

            # 4) FITQ kind="packed" missing trellis/rot required fields -> REJECTED!
            f_badpacked = _make_fitq_v1(
                root / "fitq_badpacked" / "model.fitq",
                arch="qwen4moe",
                tensor_record={
                    "kind": "packed",
                    "layer": 0,
                    "parts": {"packed": [0, 128]},
                    "role": "mlp_up",
                    "shape": [16, 16],
                },
            )
            self.assertIsNone(registry.inspect_fitq_identity(f_badpacked))

            # 5) Positive control: valid FITQ exact with dtype + valid source_files mapping -> ACCEPTED!
            f_ok = _make_fitq_v1(
                root / "fitq_ok" / "model.fitq",
                arch="qwen4moe",
                source_files={"model-00001-of-00001.safetensors": {"bytes": 128, "sha256": "a" * 64}},
            )
            ident = registry.inspect_fitq_identity(f_ok)
            self.assertIsNotNone(ident)

    # ------------------------------------------------------------------
    # 6. P0 A18: Split once at `--` and reject switch / terminator operands
    # ------------------------------------------------------------------

    def test_06_p0_a18_split_once_at_terminator_and_reject_switch_operands(self) -> None:
        launcher_pyw = _load_launcher_pyw_module()
        with tempfile.TemporaryDirectory(prefix="maya-r10-a18-") as td:
            root = Path(td)
            data_a = root / "data_a"
            data_b = root / "data_b"
            dash_dir = root / "-dash-data-dir"
            data_a.mkdir()
            data_b.mkdir()
            dash_dir.mkdir()

            # 1) Missing value before switch (--data-dir --dry-run) rejected by ALL parsers!
            for bad_argv in (
                ["launch", "--data-dir", "--dry-run"],
                ["--data-dir", "--dry-run", "launch"],
                ["--data-dir", "--", str(data_b)],
                ["paths", "--data-dir", "--", "--data-dir", str(data_b)],
            ):
                with self.assertRaises(ValueError, msg=f"launch.py must reject {bad_argv}"):
                    maya_launch.parse_cli_data_dir(bad_argv)
                with self.assertRaises(ValueError, msg=f"cli.py must reject {bad_argv}"):
                    maya_cli._strip_global_options(bad_argv)
                with self.assertRaises(ValueError, msg=f"launcher.pyw must reject {bad_argv}"):
                    launcher_pyw._parse_early_flags(bad_argv)

            # 2) --core-bin -- --data-dir B and --bench-export -- --data-dir B MUST exit 2 without selecting B!
            for opt in ("--core-bin", "--bench-export"):
                with self.assertRaises(ValueError, msg=f"cli.py must reject {opt} -- --data-dir B"):
                    maya_cli._strip_global_options(["paths", opt, "--", "--data-dir", str(data_b)])
                proc = subprocess.run(
                    [sys.executable, "-B", "-m", "maya_app", "paths", opt, "--", "--data-dir", str(data_b)],
                    capture_output=True,
                    text=True,
                    cwd=str(REPO_ROOT),
                    timeout=30,
                    check=False,
                )
                self.assertEqual(proc.returncode, 2, f"A18: {opt} -- must exit 2: {proc.stdout}\n{proc.stderr}")
                self.assertNotIn(str(data_b.resolve()), proc.stdout)

            # 3) python -m maya_app launch --data-dir --dry-run exits 2 WITHOUT launching!
            proc_launch = subprocess.run(
                [sys.executable, "-B", "-m", "maya_app", "launch", "--data-dir", "--dry-run"],
                capture_output=True,
                text=True,
                cwd=str(REPO_ROOT),
                timeout=30,
                check=False,
            )
            self.assertEqual(proc_launch.returncode, 2, f"A18: --data-dir --dry-run must exit 2: {proc_launch.stderr}")

            # 4) launcher.pyw main() with ["--data-dir", "--dry-run"] returns 2 WITHOUT creating dirs/logs!
            nonexistent_dd = root / "must_not_create"
            env_pyw = {"MAYA_DATA_DIR": str(nonexistent_dd)}
            with (
                mock.patch.dict(os.environ, env_pyw, clear=False),
                mock.patch.object(sys, "argv", ["launcher.pyw", "--data-dir", "--dry-run"]),
            ):
                rc_pyw = launcher_pyw.main()
            self.assertEqual(rc_pyw, 2)
            self.assertFalse(nonexistent_dd.exists())

            # 5) Equals form retains support for unusual dash-prefixed directory names!
            p_eq, clean_eq = maya_launch.parse_cli_data_dir(["paths", f"--data-dir={dash_dir}"])
            self.assertIsNotNone(p_eq)
            assert p_eq is not None
            self.assertEqual(Path(p_eq).resolve(), dash_dir.resolve())
            self.assertEqual(clean_eq, ["paths"])

            # 6) Live installed Linux shim: --data-dir --dry-run exits 2; --data-dir A paths -- --data-dir B -> A!
            if os.name != "nt":
                linux_install = _load_linux_install_module()
                payload_dir = _build_linux_payload_dir(root / "payload")
                prefix = root / "prefix"
                bin_dir = root / "bin"
                desk_dir = root / "apps"
                linux_install.install_maya_linux(
                    payload_dir=payload_dir, prefix=prefix, data_dir=data_a, bin_dir=bin_dir, desktop_dir=desk_dir,
                    probe_binary=False,
                )
                shim = bin_dir / "maya"
                env_s = dict(os.environ)
                env_s["MAYA_DATA_DIR"] = str(data_b)
                p_bad = subprocess.run(
                    [str(shim), "launch", "--data-dir", "--dry-run"],
                    capture_output=True, text=True, env=env_s, timeout=30, check=False,
                )
                self.assertEqual(p_bad.returncode, 2, p_bad.stderr)
                p_ok = subprocess.run(
                    [str(shim), "--data-dir", str(data_a), "paths", "--", "--data-dir", str(data_b)],
                    capture_output=True, text=True, env=env_s, timeout=30, check=False,
                )
                self.assertEqual(p_ok.returncode, 0, p_ok.stderr)
                self.assertIn(str(data_a.resolve()), p_ok.stdout)
                self.assertNotIn(str(data_b.resolve()), p_ok.stdout)

    # ------------------------------------------------------------------
    # 7. P0 A30: Planned digests in owned_external, reversible obsolete retirement,
    #            and no-replace restore to absent name
    # ------------------------------------------------------------------

    def test_07_p0_a30_planned_digests_reversible_obsolete_and_noreplace_restore(self) -> None:
        if os.name == "nt":
            self.skipTest("POSIX Linux installer A30 test")
        linux_install = _load_linux_install_module()
        with tempfile.TemporaryDirectory(prefix="maya-r10-a30-") as td:
            root = Path(td)

            # 1) Edit launcher 1 (bin/maya) DURING creation of launcher 2 (bin/maya-gui):
            #    Final manifest MUST record planned digest (NOT edited digest), and uninstall MUST preserve edited launcher 1!
            payload_1 = _build_linux_payload_dir(root / "payload_1")
            pref_1 = root / "pref_1"
            data_1 = root / "data_1"
            bin_1 = root / "bin_1"
            desk_1 = root / "desk_1"
            edited_maya_bytes = b"#!/bin/sh\n# user custom wrapper edited mid-install\necho custom\n"
            real_create_excl = linux_install._create_new_file_exclusive_from_src

            def _edit_launcher1_during_launcher2(src: Path, dst: Path, *args: Any, **kwargs: Any) -> Any:
                if dst.name == "maya-gui" and (bin_1 / "maya").is_file():
                    (bin_1 / "maya").write_bytes(edited_maya_bytes)
                return real_create_excl(src, dst, *args, **kwargs)

            with mock.patch.object(linux_install, "_create_new_file_exclusive_from_src", side_effect=_edit_launcher1_during_launcher2):
                linux_install.install_maya_linux(
                    payload_dir=payload_1, prefix=pref_1, data_dir=data_1, bin_dir=bin_1, desktop_dir=desk_1,
                    probe_binary=False,
                )
            man1 = json.loads((pref_1 / "install_manifest.json").read_text(encoding="utf-8"))
            edited_sha = hashlib.sha256(edited_maya_bytes).hexdigest()
            self.assertNotEqual(
                man1["owned_external"]["maya_bin"]["sha256"],
                edited_sha,
                "A30: owned_external MUST record planned digest, NEVER live re-hashed edited bytes",
            )
            # Uninstall MUST preserve edited bin/maya!
            linux_install.uninstall_maya_linux(prefix=pref_1, purge_user_data=False)
            self.assertTrue((bin_1 / "maya").is_file(), "A30: uninstall MUST preserve user-edited launcher 1")
            self.assertEqual((bin_1 / "maya").read_bytes(), edited_maya_bytes)

            # 2) Reversible obsolete-file retirement: edit obsolete file right before retirement -> preserved!
            payload_old = _build_linux_payload_dir(root / "payload_old")
            (payload_old / "app" / "maya_app" / "_obsolete_demo.py").write_text("# v1\n", encoding="utf-8")
            pref_2 = root / "pref_2"
            data_2 = root / "data_2"
            bin_2 = root / "bin_2"
            desk_2 = root / "desk_2"
            linux_install.install_maya_linux(
                payload_dir=payload_old, prefix=pref_2, data_dir=data_2, bin_dir=bin_2, desktop_dir=desk_2,
                probe_binary=False,
            )
            obs_live = pref_2 / "app" / "maya_app" / "_obsolete_demo.py"
            self.assertTrue(obs_live.is_file())
            user_obs_bytes = b"# user edited right before obsolete retirement!\n"
            payload_new = _build_linux_payload_dir(root / "payload_new")  # _obsolete_demo.py removed!

            real_os_replace = os.replace
            mutated_obs = {"done": False}

            def _edit_obsolete_right_before_move(src_p: Any, dst_p: Any) -> None:
                if Path(src_p) == obs_live and not mutated_obs["done"]:
                    mutated_obs["done"] = True
                    # Simulate concurrent user edit right before reversible move-to-quarantine!
                    obs_live.write_bytes(user_obs_bytes)
                real_os_replace(src_p, dst_p)

            with mock.patch("os.replace", side_effect=_edit_obsolete_right_before_move):
                linux_install.install_maya_linux(
                    payload_dir=payload_new, prefix=pref_2, data_dir=data_2, bin_dir=bin_2, desktop_dir=desk_2,
                    probe_binary=False,
                )
            self.assertTrue(mutated_obs["done"])
            self.assertTrue(obs_live.is_file(), "A30: modified obsolete file MUST be restored reversibly, never lost")
            self.assertEqual(obs_live.read_bytes(), user_obs_bytes)

            # 3) _restore_file_from_backup(..., expect_absent=True): no-replace publication preserves new occupant & backup!
            bak_f = root / "obs.bak"
            bak_bytes = b"original-obsolete-backup-bytes"
            bak_f.write_bytes(bak_bytes)
            dst_f = root / "restored_target.py"
            competing_bytes = b"newly-created-competing-occupant"
            real_fsync = linux_install._fsync_dir
            injected = {"done": False}

            def _create_competing_before_publish(p: Path, *args: Any, **kwargs: Any) -> Any:
                return real_fsync(p, *args, **kwargs)

            real_sha_r = linux_install._sha256_file

            def _inject_occupant_after_copy_hash(p: Path) -> str:
                out = real_sha_r(p)
                if ".restore." in p.name and not injected["done"]:
                    injected["done"] = True
                    dst_f.write_bytes(competing_bytes)
                return out

            with mock.patch.object(linux_install, "_sha256_file", side_effect=_inject_occupant_after_copy_hash):
                with self.assertRaises(FileExistsError):
                    linux_install._restore_file_from_backup(
                        bak_f, dst_f, hashlib.sha256(bak_bytes).hexdigest(), expect_absent=True
                    )
            self.assertEqual(dst_f.read_bytes(), competing_bytes, "A30: no-replace restore MUST NOT overwrite competing occupant")
            self.assertTrue(bak_f.is_file(), "A30: backup MUST be preserved on conflict")
            self.assertEqual(bak_f.read_bytes(), bak_bytes)

    # ------------------------------------------------------------------
    # 8. P1 N08: Always run dir flush barrier on retries, EROFS not unsupported,
    #            and fallback status propagation
    # ------------------------------------------------------------------

    def test_08_p1_n08_retry_dir_flush_barrier_erofs_and_fallback_propagation(self) -> None:
        if os.name == "nt":
            self.skipTest("POSIX dir fsync / EROFS test")
        linux_install = _load_linux_install_module()
        with tempfile.TemporaryDirectory(prefix="maya-r10-n08-") as td:
            root = Path(td)
            data_dir = root / "data"
            data_dir.mkdir()
            mgr = inst_mgr.InstallManager(data_dir)
            (data_dir / "active_release.json").write_text('{"version":"2.0.0"}\n', encoding="utf-8")
            with mgr._locked():
                mgr._write_pending_commit_journal_locked(
                    targets=[],
                    active_prev_bytes=b'{"version":"2.0.0"}\n',
                    active_expected_sha=inst_mgr.sha256_bytes(b'{"version":"2.0.0"}\n'),
                )

            # 1) Fail first _fsync_dir after journal unlink -> retry sees empty targets, MUST STILL run _fsync_dir!
            fsync_calls = {"n": 0}
            real_fsync = inst_mgr._fsync_dir

            def _fail_first_two_fsync(p: Path, *args: Any, **kwargs: Any) -> Any:
                fsync_calls["n"] += 1
                if fsync_calls["n"] <= 2:
                    raise OSError(errno.EIO, f"simulated EIO #{fsync_calls['n']}")
                return real_fsync(p, *args, **kwargs)

            with mock.patch.object(inst_mgr, "_fsync_dir", side_effect=_fail_first_two_fsync):
                with mgr._locked():
                    # Call 1 unlinks journal, fails _fsync_dir (#1)
                    with self.assertRaises(inst_mgr.InstallError):
                        inst_mgr.retire_pending_commit_for_purge_locked(mgr.data_dir)
                    self.assertFalse(mgr.pending_commit_path.exists())
                    # Call 2 sees targets=[], MUST STILL run _fsync_dir (#2) and fail!
                    with self.assertRaises(inst_mgr.InstallError):
                        inst_mgr.retire_pending_commit_for_purge_locked(mgr.data_dir)
                    # Call 3 succeeds on _fsync_dir (#3)!
                    fb_ok: List[str] = []
                    res3 = inst_mgr.retire_pending_commit_for_purge_locked(mgr.data_dir, unsupported_fallbacks=fb_ok)
            self.assertEqual(fsync_calls["n"], 3, "N08: retry with empty targets MUST still execute dir flush barrier")
            self.assertEqual(res3, [])
            self.assertEqual(fb_ok, [])

            # 2) EROFS MUST NOT be classified as unsupported filesystem in EITHER manager.py OR linux/install.py!
            with mock.patch("os.fsync", side_effect=OSError(errno.EROFS, "Read-only file system")):
                with self.assertRaises(OSError) as c_mgr:
                    inst_mgr._fsync_dir(data_dir)
                self.assertEqual(c_mgr.exception.errno, errno.EROFS)
                with self.assertRaises(OSError) as c_lin:
                    linux_install._fsync_dir(data_dir)
                self.assertEqual(c_lin.exception.errno, errno.EROFS)

            # 3) Genuine unsupported EINVAL propagates fallback status to caller!
            with mock.patch("os.fsync", side_effect=OSError(errno.EINVAL, "Invalid argument")):
                fb_list: List[str] = []
                res_fb = inst_mgr._fsync_dir(data_dir, report_unsupported=fb_list)
                self.assertFalse(res_fb)
                self.assertTrue(fb_list)
                fb_ret: List[str] = []
                with mgr._locked():
                    inst_mgr.retire_pending_commit_for_purge_locked(mgr.data_dir, unsupported_fallbacks=fb_ret)
                self.assertTrue(fb_ret)

    # ------------------------------------------------------------------
    # 9. P1 A17: Local-only concurrent active switch + online concurrent rebase
    # ------------------------------------------------------------------

    def test_09_p1_a17_local_concurrent_active_switch_and_online_rebase_different_packs(self) -> None:
        if os.name == "nt":
            self.skipTest("POSIX ELF staging test")
        with tempfile.TemporaryDirectory(prefix="maya-r10-a17-") as td:
            root = Path(td)
            # Build TWO production stages: s_cuda (has cuda13 pack) and s_hip (has hip pack, NO cuda13!)
            s_cuda, seed, pub, _, _ = _stage_minimal_production_release(root, version=VERSION, packs=("cuda13",), tag="a17cuda")
            s_hip, _, _, _, _ = _stage_minimal_production_release(root, version=VERSION, packs=("hip",), seed=seed, pub=pub, tag="a17hip")
            b_cuda = _create_signed_offline_bundle(s_cuda, root / "b_cuda.zip", pub=pub, version=VERSION, pack_ids=["cuda13"], module_ids=list(maya_core_release_pack.IN_SCOPE_MODELS))
            b_hip = _create_signed_offline_bundle(s_hip, root / "b_hip.zip", pub=pub, version=VERSION, pack_ids=["hip"], module_ids=list(maya_core_release_pack.IN_SCOPE_MODELS))

            # 1) Local-only bootstrap: active release starts as cuda13; right before commit_staged_bootstrap_state,
            #    another actor switches active_release to hip (NO cuda13)! Local bootstrap MUST catch concurrent switch,
            #    rebuild against the new active snapshot (rejecting unavailable cuda backend!), and NEVER commit cuda13!
            from maya_app import paths as maya_paths

            dd1 = root / "data_local"
            model_dir1 = root / "model_q4_a17"
            _make_gguf(model_dir1 / "qwen4.gguf", arch="qwen3moe", name="Qwen4")
            with mock.patch.dict(repo_identity.PINNED_RELEASE_PUBLIC_KEYS, {"maya-v2-release-2026": pub.hex()}, clear=False):
                mgr1 = inst_mgr.InstallManager(dd1, public_key=pub, production=True)
                mgr1.install_from_bundle(b_cuda, probe_binary=False)

                real_commit = inst_mgr.InstallManager.commit_staged_bootstrap_state
                switched = {"done": False}
                saw_expected_snap: List[Any] = []

                def _switch_active_before_first_commit(self_m: inst_mgr.InstallManager, *args: Any, **kwargs: Any) -> Any:
                    saw_expected_snap.append(kwargs.get("expected_active_snapshot"))
                    if not switched["done"]:
                        switched["done"] = True
                        # Concurrent activation of b_hip (NO cuda13)!
                        self_m.install_from_bundle(b_hip, probe_binary=False, preferred_pack="hip")
                    return real_commit(self_m, *args, **kwargs)

                paths1 = maya_paths.resolve_paths(data_dir=dd1)
                runner1 = inst_boot.BootstrapRunner(paths=paths1)
                opts_cuda = inst_boot.BootstrapOptions(
                    data_dir=dd1,
                    paths=paths1,
                    model_dir=model_dir1,
                    model_id="qwen4moe",
                    packs=None,
                    backend="cuda",
                    public_key=pub,
                    probe_binary=False,
                )
                with mock.patch.object(inst_mgr.InstallManager, "commit_staged_bootstrap_state", _switch_active_before_first_commit):
                    res_loc = runner1.run(opts_cuda)
                self.assertTrue(switched["done"])
                self.assertTrue(saw_expected_snap and saw_expected_snap[0] is not None, "A17: local commit MUST pass expected_active_snapshot")
                # After switch to hip-only release, cuda is unavailable so bootstrap MUST NOT commit a broken cuda config!
                self.assertFalse(res_loc.ok, f"A17: local import must stop/reject when cuda13 disappeared concurrently: {res_loc}")
                self.assertFalse((dd1 / "config" / "models" / "maya-qwen4moe.json").exists())

                # Now run with backend="cpu" switching from b_hip -> b_cuda mid-commit: MUST rebuild & commit cleanly from one snapshot!
                switched2 = {"done": False}

                def _switch_hip_to_cuda_once(self_m: inst_mgr.InstallManager, *args: Any, **kwargs: Any) -> Any:
                    if not switched2["done"]:
                        switched2["done"] = True
                        self_m.install_from_bundle(b_cuda, probe_binary=False, preferred_pack="cuda13")
                    return real_commit(self_m, *args, **kwargs)

                opts_cpu = inst_boot.BootstrapOptions(
                    data_dir=dd1,
                    paths=paths1,
                    model_dir=model_dir1,
                    model_id="qwen4moe",
                    packs=None,
                    backend="cpu",
                    allow_cpu=True,
                    public_key=pub,
                    probe_binary=False,
                )
                with mock.patch.object(inst_mgr.InstallManager, "commit_staged_bootstrap_state", _switch_hip_to_cuda_once):
                    res_rebuilt = runner1.run(opts_cpu)
                self.assertTrue(switched2["done"], f"A17: expected commit retry hook, got {res_rebuilt}")
                self.assertTrue(res_rebuilt.ok, res_rebuilt.error)
                active_now = mgr1.verify_active_release(probe_binary=False)
                self.assertEqual(str(res_rebuilt.core_binary), str(active_now["core_binary"]))
                self.assertEqual(res_rebuilt.active_version, str(active_now["version"]))

            # 2) Online install_release_set real concurrent rebase when active pack set changes mid-install!
            dd2 = root / "data_online"
            with mock.patch.dict(repo_identity.PINNED_RELEASE_PUBLIC_KEYS, {"maya-v2-release-2026": pub.hex()}, clear=False):
                mgr2 = inst_mgr.InstallManager(dd2, public_key=pub, production=True)
                mgr2.install_from_bundle(b_cuda, probe_binary=False)
                s_both, _, _, _, _ = _stage_minimal_production_release(
                    root, version=VERSION, packs=("cuda13", "hip"), seed=seed, pub=pub, tag="a17both"
                )
                gen_both = maya_core_release_pack.resolve_stage_generation_dir(s_both)
                idx_both = json.loads((gen_both / "index.json").read_text(encoding="utf-8"))

                seen_pack_sets: List[Tuple[str, ...]] = []
                rebased = {"done": False}

                def _builder(r_packs: Sequence[str]) -> Optional[Dict[str, Any]]:
                    pset = tuple(sorted(r_packs))
                    seen_pack_sets.append(pset)
                    if not rebased["done"]:
                        rebased["done"] = True
                        # Concurrent switch to b_hip right before lock acquisition forces real rebase!
                        mgr2.install_from_bundle(b_hip, probe_binary=False, preferred_pack="hip")
                    return {
                        "config_path": dd2 / "config" / "models" / "maya-qwen4moe.json",
                        "config_bytes": json.dumps({"packs": list(pset)}).encode("utf-8"),
                        "library_bytes": None,
                        "model_id": "qwen4moe",
                    }

                def _fake_dl(entry: Mapping[str, Any], *, dest_path: Path, label: str = "") -> Any:
                    exp_sha = str(entry["sha256"]).lower()
                    for cand in gen_both.iterdir():
                        if cand.is_file() and hashlib.sha256(cand.read_bytes()).hexdigest() == exp_sha:
                            dest_path.parent.mkdir(parents=True, exist_ok=True)
                            shutil.copy2(cand, dest_path)
                            url_str = str((entry.get("urls") or [""])[0])
                            return inst_mgr.DownloadResult(
                                dest_path=dest_path,
                                url=url_str,
                                sha256=exp_sha,
                                size_bytes=dest_path.stat().st_size,
                                resumed_from=0,
                                attempts=1,
                                mirrors_tried=(url_str,),
                            )
                    raise AssertionError(f"missing artifact {exp_sha} for {label}")

                with mock.patch.object(mgr2, "_download_signed_artifact", side_effect=_fake_dl):
                    mgr2.install_release_set(
                        idx_both,
                        version=VERSION,
                        packs=None,
                        modules=["qwen4moe"],
                        probe_binary=False,
                        staged_model_commit_builder=_builder,
                    )
                self.assertGreaterEqual(len(seen_pack_sets), 2, f"A17: expected rebase rebuild, saw {seen_pack_sets}")
                self.assertEqual(seen_pack_sets[0], ("cuda13",))
                self.assertEqual(seen_pack_sets[-1], ("hip",))

    # ------------------------------------------------------------------
    # 10. P1 A24: --n-predict / -n bounds & --backend rocm -> hip canonicalisation
    # ------------------------------------------------------------------

    def test_10_p1_a24_n_predict_bounds_and_rocm_hip_canonicalization(self) -> None:
        with tempfile.TemporaryDirectory(prefix="maya-r10-a24-") as td:
            root = Path(td)
            q4_file = _make_gguf(root / "qwen4.gguf", arch="qwen3moe", name="Qwen4")

            # 1) Reject trailing -n / --n-predict and negative values!
            for bad_args in (
                ["-n"],
                ["--n-predict"],
                ["-n", "-1"],
                ["--n-predict", "-1"],
                ["-n=-5"],
                ["--n-predict=-5"],
                ["-n", "notanint"],
                ["--n-predict", ""],
                ["--backend", "rocm"],  # Raw uncanonicalized rocm rejected by validate_assembled_engine_args!
            ):
                with self.assertRaises(ValueError, msg=f"A24: validate_assembled_engine_args must reject {bad_args}"):
                    maya_cli.validate_assembled_engine_args(
                        ["maya-core", "--serve", "--model", str(q4_file), *bad_args],
                        model_id="qwen4moe",
                    )

            # 2) Valid -n 0 and --n-predict 256 accepted; --backend rocm canonicalized to --backend hip on emission!
            cmd1 = maya_cli.build_engine_command(
                Path("/usr/bin/maya-core"),
                {"model_id": "qwen4moe", "model_path": str(q4_file), "backend": "rocm"},
                extra_engine_args=["-n", "0"],
            )
            self.assertIn("--backend", cmd1)
            self.assertEqual(cmd1[cmd1.index("--backend") + 1], "hip")
            self.assertNotIn("rocm", cmd1)
            self.assertIn("-n", cmd1)
            self.assertEqual(cmd1[cmd1.index("-n") + 1], "0")

            cmd2 = maya_cli.build_engine_command(
                Path("/usr/bin/maya-core"),
                {"model_id": "qwen4moe", "model_path": str(q4_file), "backend": "cpu"},
                extra_engine_args=["--backend=rocm", "--n-predict", "256"],
            )
            self.assertNotIn("--backend=hip", cmd2)
            self.assertNotIn("--backend=rocm", cmd2)
            backend_indices = [idx for idx, tok in enumerate(cmd2) if tok == "--backend"]
            self.assertGreaterEqual(len(backend_indices), 2)
            self.assertEqual(cmd2[backend_indices[-1] + 1], "hip")
            self.assertIn("--n-predict", cmd2)
            self.assertEqual(cmd2[cmd2.index("--n-predict") + 1], "256")

    # ------------------------------------------------------------------
    # 11. P1 L1 P1-05: Independent distribution file map & bundled runtime executable
    # ------------------------------------------------------------------

    def test_11_p1_l1_p105_independent_distribution_map_and_runtime_executable(self) -> None:
        if os.name == "nt":
            self.skipTest("POSIX Linux installer P1-05 test")
        linux_install = _load_linux_install_module()
        with tempfile.TemporaryDirectory(prefix="maya-r10-p105-") as td:
            root = Path(td)
            whl = _build_valid_wheel(root / f"maya_engine-{VERSION}-py3-none-any.whl", version=VERSION)
            bp_f, bp_hashes = check_legacy_retirement._inspect_built_package_with_hashes(REPO_ROOT, whl, VERSION)
            self.assertEqual(bp_f, [])

            def _build_installed(pref: Path, *, uninst_bytes: Optional[bytes] = None, shim_override: Optional[bytes] = None, runtime_bundled: bool = False, extra_rt_row: bool = False) -> None:
                owned: Dict[str, str] = {}
                with zipfile.ZipFile(whl, "r") as zf:
                    for n in zf.namelist():
                        if n.startswith("maya_app/"):
                            op = pref / "app" / n
                            op.parent.mkdir(parents=True, exist_ok=True)
                            raw = zf.read(n)
                            op.write_bytes(raw)
                            owned[f"app/{n}"] = hashlib.sha256(raw).hexdigest()
                ub = uninst_bytes if uninst_bytes is not None else (REPO_ROOT / "packaging" / "linux" / "install.py").read_bytes()
                (pref / "uninstall.py").write_bytes(ub)
                owned["uninstall.py"] = hashlib.sha256(ub).hexdigest()
                bdir = pref / "bin"
                bdir.mkdir(parents=True, exist_ok=True)
                py_exe = str(Path(sys.executable).resolve())
                mb = shim_override if shim_override is not None else linux_install._render_shim(
                    app_dir=pref / "app", data_dir=pref, python_exe=py_exe, entry="main"
                ).encode("utf-8")
                gb = linux_install._render_shim(
                    app_dir=pref / "app", data_dir=pref, python_exe=py_exe, entry="gui_main"
                ).encode("utf-8")
                (bdir / "maya").write_bytes(mb)
                (bdir / "maya-gui").write_bytes(gb)
                owned["bin/maya"] = hashlib.sha256(mb).hexdigest()
                owned["bin/maya-gui"] = hashlib.sha256(gb).hexdigest()
                if extra_rt_row:
                    rf = pref / "runtime" / "rogue.bin"
                    rf.parent.mkdir(parents=True, exist_ok=True)
                    rf.write_bytes(b"rogue")
                    owned["runtime/rogue.bin"] = hashlib.sha256(b"rogue").hexdigest()
                manifest = {
                    "schema": 4,
                    "version": VERSION,
                    "platform": "linux",
                    "prefix": str(pref),
                    "data_dir": str(pref),
                    "bin_dir": str(bdir),
                    "python_exe": py_exe,
                    "runtime_bundled": runtime_bundled,
                    "release_version": None,
                    "active_release": None,
                    "owned_file_hashes": owned,
                }
                (pref / "install_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

            # 1) Authentic tree passes distribution mode!
            p_ok = root / "p_ok"
            _build_installed(p_ok)
            f_ok, _ = check_legacy_retirement.inspect_installed_tree(
                p_ok, REPO_ROOT, canonical_version=VERSION, expected_package_hashes=bp_hashes
            )
            self.assertEqual(f_ok, [], f_ok)

            # 2) Tampered one-line uninstall.py WITH matching tampered receipt hash -> FAILS distribution mode!
            p_bad_u = root / "p_bad_u"
            _build_installed(p_bad_u, uninst_bytes=b"#!/usr/bin/env python3\n")
            f_bad_u, _ = check_legacy_retirement.inspect_installed_tree(
                p_bad_u, REPO_ROOT, canonical_version=VERSION, expected_package_hashes=bp_hashes
            )
            self.assertTrue(any("uninstall.py" in f["file"] for f in f_bad_u), f_bad_u)

            # 3) Tampered shim WITH matching tampered receipt hash -> FAILS distribution mode!
            p_bad_s = root / "p_bad_s"
            _build_installed(p_bad_s, shim_override=b"#!/bin/sh\necho tampered\n")
            f_bad_s, _ = check_legacy_retirement.inspect_installed_tree(
                p_bad_s, REPO_ROOT, canonical_version=VERSION, expected_package_hashes=bp_hashes
            )
            self.assertTrue(any("bin/maya" in f["file"] for f in f_bad_s), f_bad_s)

            # 4) runtime_bundled=True with missing runtime/python/bin/python3 -> FAILS!
            p_no_rt = root / "p_no_rt"
            _build_installed(p_no_rt, runtime_bundled=True)
            f_no_rt, _ = check_legacy_retirement.inspect_installed_tree(
                p_no_rt, REPO_ROOT, canonical_version=VERSION, expected_package_hashes=bp_hashes
            )
            self.assertTrue(any("runtime/python/bin/python3" in f["file"] for f in f_no_rt), f_no_rt)

            # 5) runtime/rogue.bin row when runtime_bundled=False CANNOT self-enable runtime/!
            p_self_rt = root / "p_self_rt"
            _build_installed(p_self_rt, runtime_bundled=False, extra_rt_row=True)
            f_self_rt, _ = check_legacy_retirement.inspect_installed_tree(
                p_self_rt, REPO_ROOT, canonical_version=VERSION, expected_package_hashes=bp_hashes
            )
            self.assertTrue(any("runtime/rogue.bin" in f["file"] for f in f_self_rt), f_self_rt)

            # 6) Installed-only consistency verdict kept distinct from distribution approval!
            from contextlib import redirect_stdout

            buf_io = io.StringIO()
            with redirect_stdout(buf_io):
                rc_io = check_legacy_retirement.main([
                    "--root", str(REPO_ROOT),
                    "--installed-tree", str(p_ok),
                    "--no-hygiene",
                    "--json",
                ])
            self.assertEqual(rc_io, 0, buf_io.getvalue())
            rep_inst_only = json.loads(buf_io.getvalue())
            self.assertTrue(rep_inst_only["installed_only_consistency"])
            self.assertFalse(rep_inst_only["distribution_approved"])
            self.assertFalse(rep_inst_only["release_evidence_mode"])

    # ------------------------------------------------------------------
    # 12. P1 L1 P1-08: Bind installed retained index to stage, reject ordinary summary,
    #                  and close API-only full-1a url_scope gap
    # ------------------------------------------------------------------

    def test_12_p1_l1_p108_installed_index_stage_binding_and_api_full1a_scope(self) -> None:
        if os.name == "nt":
            self.skipTest("POSIX ELF staging test")
        linux_install = _load_linux_install_module()
        with tempfile.TemporaryDirectory(prefix="maya-r10-p108-") as td:
            root = Path(td)
            # Stage A and Stage B: SAME version, IDENTICAL app files, DIFFERENT core binary -> different index sha!
            stage_a, seed, pub, plat, eng_bin_a = _stage_minimal_production_release(root, version=VERSION, tag="p108A")
            stage_b, _, _, _, eng_bin_b = _stage_minimal_production_release(root, version=VERSION, seed=seed, pub=pub, tag="p108B")
            b_a = _create_signed_offline_bundle(
                stage_a, root / "b_a.zip", pub=pub, version=VERSION,
                pack_ids=["cuda13"], module_ids=list(maya_core_release_pack.IN_SCOPE_MODELS),
            )
            whl = _build_valid_wheel(root / f"maya_engine-{VERSION}-py3-none-any.whl", version=VERSION)

            # Install genuinely from Stage A!
            payload_a = _build_linux_payload_dir(root / "payload_a")
            shutil.copy2(b_a, payload_a / "release-bundle.zip")
            pref_a = root / "pref_a"
            data_a = root / "data_a"
            bin_a = root / "bin_a"
            desk_a = root / "desk_a"
            with mock.patch.dict(repo_identity.PINNED_RELEASE_PUBLIC_KEYS, {"maya-v2-release-2026": pub.hex()}, clear=False):
                linux_install.install_maya_linux(
                    payload_dir=payload_a, prefix=pref_a, data_dir=data_a, bin_dir=bin_a, desktop_dir=desk_a,
                    probe_binary=False, public_keys=[pub.hex()],
                )

                from contextlib import redirect_stdout

                def _run_clr(argv: List[str]) -> Tuple[int, Dict[str, Any]]:
                    b = io.StringIO()
                    with redirect_stdout(b):
                        rc_v = check_legacy_retirement.main(argv)
                    return rc_v, json.loads(b.getvalue())

                # 1) Pairing Installed A with Stage B -> MUST FAIL installed_vs_staged_index_mismatch!
                rc_mm, rep_mismatch = _run_clr([
                    "--root", str(REPO_ROOT),
                    "--installed-tree", str(pref_a),
                    "--data-dir", str(data_a),
                    "--built-package", str(whl),
                    "--staged-release-dir", str(stage_b),
                    "--public-key", pub.hex(),
                    "--release-mode",
                    "--json",
                ])
                self.assertNotEqual(rc_mm, 0)
                self.assertFalse(rep_mismatch["passed"])
                all_mm_f = (rep_mismatch.get("installed_tree_findings") or []) + (rep_mismatch.get("hygiene_findings") or [])
                self.assertTrue(
                    any(f["kind"] == "installed_vs_staged_index_mismatch" for f in all_mm_f),
                    all_mm_f,
                )

                # 2) Pairing Installed A with Stage A -> PASSES with release_evidence_mode=True!
                good_ver_a = subprocess.CompletedProcess([str(eng_bin_a), "--version"], 0, f"maya-core {VERSION}\n", "")
                with mock.patch("tools.check_version_consistency.subprocess.run", return_value=good_ver_a):
                    rc_ok, rep_match = _run_clr([
                        "--root", str(REPO_ROOT),
                        "--installed-tree", str(pref_a),
                        "--data-dir", str(data_a),
                        "--built-package", str(whl),
                        "--staged-release-dir", str(stage_a),
                        "--core-bin", str(eng_bin_a),
                        "--public-key", pub.hex(),
                        "--release-mode",
                        "--json",
                    ])
                self.assertEqual(rc_ok, 0, rep_match)
                self.assertTrue(rep_match["passed"], rep_match)
                self.assertTrue(rep_match["release_evidence_mode"])
                self.assertTrue(rep_match["distribution_approved"])

                # 3) Ordinary non-release summary does NOT emit stage_id/staged_index_sha256 for release acceptance!
                _rc_ord, rep_ord = _run_clr([
                    "--root", str(REPO_ROOT),
                    "--installed-tree", str(pref_a),
                    "--data-dir", str(data_a),
                    "--staged-release-dir", str(stage_b),
                    "--public-key", pub.hex(),
                    "--json",
                ])
                self.assertFalse(rep_ord["release_evidence_mode"])
                self.assertIsNone(rep_ord["retirement_gate_results"].get("stage_id"))
                self.assertIsNone(rep_ord["retirement_gate_results"].get("staged_index_sha256"))

                # 4) Cutover validator rejects ordinary summary AND rejects API-only full-1a with url_scope="core" and no plan!
                truth_a = maya_core_cutover.derive_stage_release_inventory(stage_a, public_key=pub, production=True)
                now_iso = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
                inv = truth_a["release_inventory"]
                wmap = {m: f"{i:064x}" for i, m in enumerate(maya_core_cutover.CUTOVER_ORDER, 1)}
                ev = {
                    mid: {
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
                        "stage_id": truth_a["stage_id"],
                        "inventory_sha256": truth_a["inventory_sha256"],
                        "binary_sha256": truth_a["binary_sha256"],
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
                    for mid in maya_core_cutover.CUTOVER_ORDER
                }
                rel_a = {
                    "commit": "1234567890abcdef1234567890abcdef12345678",
                    "version": VERSION,
                    "stage_id": truth_a["stage_id"],
                    "inventory_sha256": truth_a["inventory_sha256"],
                    "binary_sha256": truth_a["binary_sha256"],
                    "platform": plat,
                    "weight_sha256_by_model": wmap,
                    "allowed_variants_by_model": {m: [f"{m}-q4"] for m in maya_core_cutover.CUTOVER_ORDER},
                    "workload": "p512_tg128",
                    "release_inventory": inv,
                    "trusted_comparison_baselines": {"v1.2.43": {"binary_sha256": "c" * 64}},
                }
                rgr_ord_forged = dict(rep_match["retirement_gate_results"])
                rgr_ord_forged["release_evidence_mode"] = False
                errs_ord = maya_core_cutover.validate_cutover_json(
                    maya_core_cutover.build_status_report(ev, retirement_gate_results=rgr_ord_forged),
                    require_all_ready=True,
                    proposed_release=rel_a,
                    staged_release_dir=stage_a,
                )
                self.assertTrue(any("release_evidence_mode" in e for e in errs_ord), errs_ord)

                # API-only full-1a with url_scope="core" and NO retirement_plan -> catches BOTH missing plan AND url_scope!
                rgr_f1a_core = dict(rep_match["retirement_gate_results"])
                rgr_f1a_core["retirement_mode"] = "full-1a"
                rgr_f1a_core["url_scope"] = "core"
                rep_f1a = maya_core_cutover.build_status_report(ev, retirement_gate_results=rgr_f1a_core, retirement_mode="full-1a")
                rep_f1a.pop("retirement_plan", None)
                errs_f1a = maya_core_cutover.validate_cutover_json(
                    rep_f1a,
                    require_all_ready=True,
                    proposed_release=rel_a,
                    staged_release_dir=stage_a,
                )
                self.assertTrue(any("retirement_plan" in e for e in errs_f1a), errs_f1a)
                self.assertTrue(any("url_scope" in e for e in errs_f1a), errs_f1a)

    # ------------------------------------------------------------------
    # 13. P1 N10: User model subdirs (models/ds4/) & app-only separate data_dir
    # ------------------------------------------------------------------

    def test_13_p1_n10_user_model_subdirs_and_app_only_separate_data_dir(self) -> None:
        if os.name == "nt":
            self.skipTest("POSIX Linux installer N10 test")
        linux_install = _load_linux_install_module()
        with tempfile.TemporaryDirectory(prefix="maya-r10-n10-") as td:
            root = Path(td)
            whl = _build_valid_wheel(root / f"maya_engine-{VERSION}-py3-none-any.whl", version=VERSION)
            bp_f, bp_hashes = check_legacy_retirement._inspect_built_package_with_hashes(REPO_ROOT, whl, VERSION)
            self.assertEqual(bp_f, [])

            # 1) Co-located install with actual user model subdirectory models/ds4/model.gguf -> PASSES!
            p_coloc = root / "coloc_prefix"
            payload_1 = _build_linux_payload_dir(root / "payload_1")
            linux_install.install_maya_linux(
                payload_dir=payload_1, prefix=p_coloc, data_dir=p_coloc, bin_dir=p_coloc / "bin", desktop_dir=root / "desk1",
                probe_binary=False,
            )
            (p_coloc / "models" / "ds4").mkdir(parents=True, exist_ok=True)
            (p_coloc / "models" / "ds4" / "model.gguf").write_bytes(b"GGUF")
            (p_coloc / "logs").mkdir(exist_ok=True)
            (p_coloc / "logs" / "maya.log").write_text("ok\n", encoding="utf-8")
            (p_coloc / "config" / "models").mkdir(parents=True, exist_ok=True)
            (p_coloc / "config" / "models" / "ds4.json").write_text("{}\n", encoding="utf-8")
            (p_coloc / "library.json").write_text('{"schema":1,"models":{}}\n', encoding="utf-8")
            f_coloc, _ = check_legacy_retirement.inspect_installed_tree(
                p_coloc, REPO_ROOT, canonical_version=VERSION, expected_package_hashes=bp_hashes
            )
            self.assertEqual(f_coloc, [], f"N10: co-located prefix with models/ds4/ MUST pass: {f_coloc}")

            # 2) Fresh app-only Linux install with brand-new separate --data-dir -> creates it AND passes inspection!
            p_sep = root / "sep_prefix"
            d_sep = root / "brand_new_sep_data"
            self.assertFalse(d_sep.exists())
            linux_install.install_maya_linux(
                payload_dir=payload_1, prefix=p_sep, data_dir=d_sep, bin_dir=p_sep / "bin", desktop_dir=root / "desk2",
                probe_binary=False,
            )
            self.assertTrue(d_sep.is_dir(), "N10: app-only install MUST create brand-new separate data_dir")
            f_sep, _ = check_legacy_retirement.inspect_installed_tree(
                p_sep, REPO_ROOT, canonical_version=VERSION, expected_package_hashes=bp_hashes, data_dir=d_sep
            )
            self.assertEqual(f_sep, [], f"N10: app-only separate data_dir MUST pass inspection: {f_sep}")

            # 3) Missing declared release STILL fails strictly!
            man_p = p_sep / "install_manifest.json"
            mdoc = json.loads(man_p.read_text(encoding="utf-8"))
            mdoc["release_version"] = VERSION
            man_p.write_text(json.dumps(mdoc), encoding="utf-8")
            f_decl, _ = check_legacy_retirement.inspect_installed_tree(
                p_sep, REPO_ROOT, canonical_version=VERSION, expected_package_hashes=bp_hashes, data_dir=d_sep
            )
            self.assertTrue(any(f["kind"] == "missing_active_release" for f in f_decl), f_decl)

    # ------------------------------------------------------------------
    # 14. P1 I01: One-off post-switch flush error, real referenced files reader,
    #             and repeated identical builds
    # ------------------------------------------------------------------

    def test_14_p1_i01_oneoff_flush_real_referenced_reader_and_repeated_identical_builds(self) -> None:
        if os.name == "nt":
            self.skipTest("POSIX ELF staging test")
        with tempfile.TemporaryDirectory(prefix="maya-r10-i01-") as td:
            root = Path(td)
            out_dir = root / "stage_i01"
            _, seed, pub, plat, eng_bin = _stage_minimal_production_release(
                root, version=VERSION, packs=("cuda13",), tag="i01_init", out_dir=out_dir
            )
            # 1) Fresh build creates .generations/gen-<id> matching .current-generation!
            ref1 = json.loads((out_dir / ".current-generation").read_text(encoding="utf-8"))
            gen1_dir = out_dir / ref1["dir"]
            self.assertTrue(gen1_dir.is_dir())
            self.assertTrue(gen1_dir.name.startswith("gen-"))

            # 2) Repeated IDENTICAL build allocates unique suffixed dir matching .current-generation AND preserves both!
            _stage_minimal_production_release(
                root, version=VERSION, packs=("cuda13",), seed=seed, pub=pub, tag="i01_init", out_dir=out_dir, allow_replace=True
            )
            ref2 = json.loads((out_dir / ".current-generation").read_text(encoding="utf-8"))
            gen2_dir = out_dir / ref2["dir"]
            self.assertTrue(gen2_dir.is_dir(), "I01: repeated identical build MUST preserve referenced suffixed dir")
            self.assertNotEqual(gen2_dir, gen1_dir)
            self.assertTrue(gen1_dir.is_dir(), "I01: immediate prior generation MUST stay available to concurrent readers")

            # 3) Concurrent reader resolving ONCE via resolve_stage_generation_dir verifies index + sig + EVERY archive!
            stop_ev = threading.Event()
            read_errs: List[str] = []
            verified_iters = {"n": 0}

            def _reader() -> None:
                while not stop_ev.is_set():
                    try:
                        gdir = maya_core_release_pack.resolve_stage_generation_dir(out_dir)
                        idx_raw = (gdir / "index.json").read_bytes()
                        sig_hex = (gdir / "index.json.sig").read_text(encoding="ascii").strip()
                        idoc = json.loads(idx_raw.decode("utf-8"))
                        if idoc.get("signature", "").lower() != sig_hex.lower():
                            read_errs.append("sig mismatch")
                            continue
                        if not maya_core_release_pack.ed25519_verify(
                            pub, maya_core_release_pack.canonical_unsigned_bytes(idoc), bytes.fromhex(sig_hex), backend="pure"
                        ):
                            read_errs.append("Ed25519 verify failed")
                            continue
                        for fn, exp_sha in maya_core_release_pack._collect_indexed_archive_hashes(idoc).items():
                            got_sha, _ = maya_core_release_pack.sha256_file(gdir / fn)
                            if got_sha != exp_sha:
                                read_errs.append(f"mixed archive {fn}: {got_sha} != {exp_sha}")
                        verified_iters["n"] += 1
                    except Exception as exc:
                        read_errs.append(str(exc))

            th = threading.Thread(target=_reader, daemon=True)
            th.start()
            try:
                _stage_minimal_production_release(
                    root, version=VERSION, packs=("cuda13",), seed=seed, pub=pub, tag="i01_samever_newbytes",
                    out_dir=out_dir, allow_replace=True,
                )
            finally:
                stop_ev.set()
                th.join(timeout=5.0)
            self.assertEqual(read_errs, [], f"I01: concurrent reader saw mixed generation: {read_errs}")
            self.assertGreater(verified_iters["n"], 0)

            # 4) ONE-OFF single post-switch _fsync_dir failure (ONLY hit #1 fails; all later flushes succeed!):
            #    MUST raise UNCERTAIN_PUBLISH_STATE WITHOUT entering pre-switch rollback or deleting live gen!
            real_fsync = inst_mgr._fsync_dir
            out_hits = {"n": 0}

            def _oneoff_post_switch_fsync(d: Path, *args: Any, **kwargs: Any) -> Any:
                if d.resolve() == out_dir.resolve():
                    out_hits["n"] += 1
                    if out_hits["n"] == 1:
                        raise OSError(errno.EIO, "one-off post-switch parent fsync EIO")
                return real_fsync(d, *args, **kwargs)

            with mock.patch.object(inst_mgr, "_fsync_dir", side_effect=_oneoff_post_switch_fsync):
                with self.assertRaises(maya_core_release_pack.ReleasePackError) as ctx_u:
                    _stage_minimal_production_release(
                        root, version=VERSION, packs=("cuda13",), seed=seed, pub=pub, tag="i01_oneoff",
                        out_dir=out_dir, allow_replace=True,
                    )
            self.assertIn("UNCERTAIN_PUBLISH_STATE", str(ctx_u.exception))
            self.assertEqual(out_hits["n"], 1, "I01: one-off failure MUST NOT re-enter rollback/cleanup flushes")
            # Active generation pointed to by .current-generation MUST STILL be 100% intact and verifiable!
            live_gen = maya_core_release_pack.resolve_stage_generation_dir(out_dir)
            self.assertTrue((live_gen / "index.json").is_file())
            oneoff_bin = root / "stage_src_i01_oneoff" / "maya-core"
            good_ver_14 = subprocess.CompletedProcess([str(oneoff_bin), "--version"], 0, f"maya-core {VERSION}\n", "")
            with (
                mock.patch.dict(repo_identity.PINNED_RELEASE_PUBLIC_KEYS, {"maya-v2-release-2026": pub.hex()}, clear=False),
                mock.patch("tools.check_version_consistency.subprocess.run", return_value=good_ver_14),
            ):
                vr = maya_core_release_pack.verify_staging_dir(
                    live_gen, pub.hex(), production=True, ed25519_backend="pure",
                    enforce_version_consistency=True, core_bin=oneoff_bin,
                )
            self.assertTrue(vr.ok, vr.errors)

    # ------------------------------------------------------------------
    # 15. P1 N15: Structured JSON errors on release-mode VERSION & key-file reads
    # ------------------------------------------------------------------

    def test_15_p1_n15_release_mode_version_read_and_key_file_json_errors(self) -> None:
        if os.name == "nt":
            self.skipTest("POSIX ELF staging test")
        with tempfile.TemporaryDirectory(prefix="maya-r10-n15-") as td:
            root = Path(td)
            stage_dir, _seed, pub, _, _ = _stage_minimal_production_release(root, version=VERSION, tag="n15")
            whl = _build_valid_wheel(root / f"maya_engine-{VERSION}-py3-none-any.whl", version=VERSION)
            bad_pk = root / "bad_pk.bin"
            bad_pk.write_bytes(b"\xff\xfe\xfd\x80")

            # 1) --release-mode --json with invalid UTF-8 VERSION -> structured JSON, nonzero, ZERO traceback!
            bad_repo = root / "bad_repo"
            bad_repo.mkdir()
            (bad_repo / "VERSION").write_bytes(b"\xff\xfe\x80")
            p1 = subprocess.run(
                [
                    sys.executable, "-B", str(REPO_ROOT / "tools" / "check_legacy_retirement.py"),
                    "--root", str(bad_repo),
                    "--release-mode",
                    "--installed-tree", str(root),
                    "--staged-release-dir", str(stage_dir),
                    "--built-package", str(whl),
                    "--json",
                ],
                capture_output=True, text=True, timeout=30, check=False,
            )
            self.assertNotEqual(p1.returncode, 0)
            self.assertNotIn("Traceback", p1.stderr)
            d1 = json.loads(p1.stdout)
            self.assertFalse(d1["passed"])

            # 2) --release-mode --json with otherwise valid options + unreadable/invalid --public-key file -> JSON, 0 traceback!
            p2 = subprocess.run(
                [
                    sys.executable, "-B", str(REPO_ROOT / "tools" / "check_legacy_retirement.py"),
                    "--root", str(REPO_ROOT),
                    "--release-mode",
                    "--installed-tree", str(root),
                    "--staged-release-dir", str(stage_dir),
                    "--built-package", str(whl),
                    "--public-key", str(bad_pk),
                    "--json",
                ],
                capture_output=True, text=True, timeout=30, check=False,
            )
            self.assertNotEqual(p2.returncode, 0)
            self.assertNotIn("Traceback", p2.stderr)
            d2 = json.loads(p2.stdout)
            self.assertFalse(d2["passed"])

            # 3) check_version_consistency --json with invalid UTF-8 VERSION -> structured JSON, 0 traceback!
            p3 = subprocess.run(
                [
                    sys.executable, "-B", str(REPO_ROOT / "tools" / "check_version_consistency.py"),
                    "--root", str(bad_repo),
                    "--json",
                ],
                capture_output=True, text=True, timeout=30, check=False,
            )
            self.assertNotEqual(p3.returncode, 0)
            self.assertNotIn("Traceback", p3.stderr)
            d3 = json.loads(p3.stdout)
            self.assertFalse(d3["passed"])

    # ------------------------------------------------------------------
    # 16. P1 N16: Non-scalar settings.parallel=["bad"] & reread errors isolated per entry
    # ------------------------------------------------------------------

    def test_16_p1_n16_non_scalar_settings_and_reread_error_isolated_per_entry(self) -> None:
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

        with tempfile.TemporaryDirectory(prefix="maya-r10-n16-") as td:
            root = Path(td)
            data_dir = root / "data"
            cfg_dir = root / "configs"
            models_dir = root / "models"
            data_dir.mkdir(parents=True)
            cfg_dir.mkdir(parents=True)
            models_dir.mkdir(parents=True)
            q4_file = _make_gguf(models_dir / "qwen4.gguf", arch="qwen3moe", name="Qwen4")

            # Valid sibling
            config_store.save_config(
                cfg_dir / "valid_q4.json",
                {"model_id": "qwen4moe", "model_path": str(q4_file), "backend": "cpu"},
                strict_scope=True,
            )
            # Legacy raw JSON config with non-scalar settings.parallel = ["bad"]!
            bad_cfg_p = cfg_dir / "bad_parallel.json"
            bad_cfg_p.write_text(
                json.dumps({
                    "schema": 1,
                    "model_id": "qwen4moe",
                    "model_path": str(q4_file),
                    "backend": "cpu",
                    "settings": {"parallel": ["bad"]},
                }),
                encoding="utf-8",
            )
            # Strict save_config rejects settings.parallel = ["bad"]!
            with self.assertRaises((ValueError, config_store.ConfigStoreError)):
                config_store.save_config(
                    cfg_dir / "must_reject.json",
                    {"model_id": "qwen4moe", "model_path": str(q4_file), "backend": "cpu", "settings": {"parallel": ["bad"]}},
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
                conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10.0)
                try:
                    conn.request("GET", "/api/models", headers={"Host": f"127.0.0.1:{port}"})
                    resp = conn.getresponse()
                    body = json.loads(resp.read().decode("utf-8"))
                finally:
                    conn.close()
                self.assertEqual(resp.status, 200, body)
                by_file = {m["file"]: m for m in body["models"]}
                self.assertTrue(by_file["valid_q4.json"]["ok"], by_file)
                self.assertFalse(by_file["bad_parallel.json"]["ok"], by_file)

                # Unreadable sibling config (OSError during read) is ALSO isolated per-entry!
                unreadable_p = cfg_dir / "io_error.json"
                unreadable_p.write_text("{}", encoding="utf-8")
                real_read_bytes = Path.read_bytes

                def _fail_one_cfg(self_p: Path) -> bytes:
                    if self_p == unreadable_p:
                        raise OSError(errno.EACCES, "simulated permission denied")
                    return real_read_bytes(self_p)

                with mock.patch.object(Path, "read_bytes", _fail_one_cfg):
                    conn2 = http.client.HTTPConnection("127.0.0.1", port, timeout=10.0)
                    try:
                        conn2.request("GET", "/api/models", headers={"Host": f"127.0.0.1:{port}"})
                        resp2 = conn2.getresponse()
                        body2 = json.loads(resp2.read().decode("utf-8"))
                    finally:
                        conn2.close()
                self.assertEqual(resp2.status, 200, body2)
                by_file2 = {m["file"]: m for m in body2["models"]}
                self.assertTrue(by_file2["valid_q4.json"]["ok"])
                self.assertFalse(by_file2["io_error.json"]["ok"])
            finally:
                srv.shutdown()
                srv.server_close()
                th.join(timeout=5.0)

    # ------------------------------------------------------------------
    # 17. P1 N17: App ZIP counted ONCE against 4,096 archive member budget
    # ------------------------------------------------------------------

    def test_17_p1_n17_app_zip_counted_once_against_4096_member_budget(self) -> None:
        if os.name == "nt":
            self.skipTest("POSIX ELF staging test")
        with tempfile.TemporaryDirectory(prefix="maya-r10-n17-") as td:
            root = Path(td)

            def _make_padded_app_dir(name: str, extra_count: int) -> Path:
                ad = root / name
                shutil.copytree(
                    REPO_ROOT / "maya_app", ad / "maya_app",
                    ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "*.pyo"),
                )
                pad_dir = ad / "maya_app" / "_pad"
                pad_dir.mkdir(parents=True, exist_ok=True)
                for idx in range(extra_count):
                    (pad_dir / f"p{idx:04d}.py").write_bytes(b"X=1\n")
                return ad

            # Case 1: 2,200 extra app files (~2,300 total members < 4,096, whereas double-counting would be ~4,500 > 4,096!)
            app_below = _make_padded_app_dir("app_below", 2200)
            s_below, seed, pub, _, _ = _stage_minimal_production_release(
                root, version=VERSION, packs=("cuda13",), tag="n17below", app_dir=app_below
            )
            b_below = _create_signed_offline_bundle(
                s_below, root / "b_below.zip", pub=pub, version=VERSION, pack_ids=["cuda13"], module_ids=list(maya_core_release_pack.IN_SCOPE_MODELS)
            )
            with mock.patch.dict(repo_identity.PINNED_RELEASE_PUBLIC_KEYS, {"maya-v2-release-2026": pub.hex()}, clear=False):
                res_ok = inst_mgr.InstallManager(root / "data_below", public_key=pub, production=True).install_from_bundle(
                    b_below, probe_binary=False
                )
            self.assertEqual(res_ok.release_version, VERSION)

            # Case 2: 4,060 extra app files (> 4,096 aggregate members!) -> MUST FAIL cleanly!
            app_above = _make_padded_app_dir("app_above", 4060)
            s_above, _, _, _, _ = _stage_minimal_production_release(
                root, version=VERSION, packs=("cuda13",), seed=seed, pub=pub, tag="n17above", app_dir=app_above
            )
            b_above = _create_signed_offline_bundle(
                s_above, root / "b_above.zip", pub=pub, version=VERSION, pack_ids=["cuda13"], module_ids=list(maya_core_release_pack.IN_SCOPE_MODELS)
            )
            with mock.patch.dict(repo_identity.PINNED_RELEASE_PUBLIC_KEYS, {"maya-v2-release-2026": pub.hex()}, clear=False):
                with self.assertRaises(inst_mgr.InstallError) as ctx_over:
                    inst_mgr.InstallManager(root / "data_above", public_key=pub, production=True).install_from_bundle(
                        b_above, probe_binary=False
                    )
            self.assertIn("member", str(ctx_over.exception).lower())

    # ------------------------------------------------------------------
    # 18. P1 N18: Parent directory name never disqualifies valid model or .gguf_file
    # ------------------------------------------------------------------

    def test_18_p1_n18_parent_dir_name_never_disqualifies_valid_model(self) -> None:
        with tempfile.TemporaryDirectory(prefix="maya-r10-n18-") as td:
            root = Path(td)
            # 1) Valid ds4 model directory inside a misleadingly named parent /.../qwen4-archive/ds4/
            dir_qwen_parent = root / "qwen4-archive" / "ds4"
            _make_gguf(dir_qwen_parent / "weights.gguf", arch="deepseek2", name="DeepSeek-V4.1")
            dir_neutral = root / "neutral-store" / "ds4"
            shutil.copytree(dir_qwen_parent, dir_neutral)

            # Both MUST pass identically!
            maya_cli.validate_assembled_engine_args(
                ["maya-core", "--serve", "--model", str(dir_qwen_parent)], model_id="ds4"
            )
            maya_cli.validate_assembled_engine_args(
                ["maya-core", "--serve", "--model", str(dir_neutral)], model_id="ds4"
            )

            # 2) Valid ds4 regular file with .gguf_file extension under /.../qwen4-archive/
            gguf_ext_bad_parent = _make_gguf(root / "qwen4-archive" / "ds4_weights.gguf_file", arch="deepseek2", name="DeepSeek-V4.1")
            gguf_ext_neutral = _make_gguf(root / "neutral-store" / "ds4_weights.gguf_file", arch="deepseek2", name="DeepSeek-V4.1")
            maya_cli.validate_assembled_engine_args(
                ["maya-core", "--serve", "--model", str(gguf_ext_bad_parent)], model_id="ds4"
            )
            maya_cli.validate_assembled_engine_args(
                ["maya-core", "--serve", "--model", str(gguf_ext_neutral)], model_id="ds4"
            )

            # 3) A24 conflicting switches STILL rejected!
            q4_file = _make_gguf(root / "neutral-store" / "qwen4.gguf", arch="qwen3moe", name="Qwen4")
            with self.assertRaises(ValueError):
                maya_cli.validate_assembled_engine_args(
                    ["maya-core", "--serve", "--model", str(gguf_ext_bad_parent), "--gguf", str(q4_file)],
                    model_id="ds4",
                )

    # ------------------------------------------------------------------
    # 19. P2 A16 + L1 P2-01: Shared manifest validation, inert install.py,
    #                        altered wrapper, and wheel-only TAR rejected
    # ------------------------------------------------------------------

    def test_19_p2_a16_l1_p201_shared_manifest_inert_install_py_and_wheel_only_tar(self) -> None:
        if os.name == "nt":
            self.skipTest("POSIX ELF / shell installer test")
        with tempfile.TemporaryDirectory(prefix="maya-r10-a16-") as td:
            root = Path(td)
            stage_dir, seed, pub, _, eng_bin = _stage_minimal_production_release(root, version=VERSION, tag="a16r10")
            real_bundle = _create_signed_offline_bundle(
                stage_dir, root / "release-bundle.zip", pub=pub, version=VERSION, pack_ids=["cuda13"], module_ids=list(maya_core_release_pack.IN_SCOPE_MODELS)
            )

            # 1) Conflicting bundle_manifest.json row sha256 (actual ZIP matches signed index, manifest row differs!)
            #    AND extra top-level key rejected by ALL THREE: inspect_bundle_release_plan, install_from_bundle, verify_bundle!
            bad_row_bundle = root / "bad_row_digest.zip"
            bad_top_bundle = root / "bad_top_key.zip"
            with zipfile.ZipFile(real_bundle, "r") as zin, zipfile.ZipFile(bad_row_bundle, "w", compression=zipfile.ZIP_DEFLATED) as zout:
                for info in zin.infolist():
                    raw = zin.read(info.filename)
                    if info.filename == "bundle_manifest.json":
                        mdoc = json.loads(raw.decode("utf-8"))
                        orig_sha = str(mdoc["artifacts"][0]["sha256"])
                        mdoc["artifacts"][0]["sha256"] = ("0" if orig_sha[0] != "0" else "1") + orig_sha[1:]
                        raw = json.dumps(mdoc, indent=2, sort_keys=True).encode("utf-8")
                    zout.writestr(info.filename, raw)
            with zipfile.ZipFile(real_bundle, "r") as zin, zipfile.ZipFile(bad_top_bundle, "w", compression=zipfile.ZIP_DEFLATED) as zout:
                for info in zin.infolist():
                    raw = zin.read(info.filename)
                    if info.filename == "bundle_manifest.json":
                        mdoc = json.loads(raw.decode("utf-8"))
                        mdoc["rogue_top"] = True
                        raw = json.dumps(mdoc, indent=2, sort_keys=True).encode("utf-8")
                    zout.writestr(info.filename, raw)

            mgr = inst_mgr.InstallManager(root / "data_a16", public_key=pub, production=True)
            with mock.patch.dict(repo_identity.PINNED_RELEASE_PUBLIC_KEYS, {"maya-v2-release-2026": pub.hex()}, clear=False):
                for bad_b in (bad_row_bundle, bad_top_bundle):
                    with self.assertRaises(inst_mgr.InstallError):
                        mgr.inspect_bundle_release_plan(bad_b, public_key=pub, verify_member_digests=True)
                    with self.assertRaises(inst_mgr.InstallError):
                        mgr.install_from_bundle(bad_b, probe_binary=False)
                    with self.assertRaises(inst_mgr.InstallError):
                        mgr.verify_bundle(bad_b, public_key=pub)

            # 2) Genuine build-installer.sh passes; mutated wrapper, inert install.py, and wheel-only TAR all FAIL!
            real_sh = _build_real_signed_linux_installer(
                root, bundle_zip=real_bundle, seed=seed, pub=pub, out_sh=root / f"MayaEngine-{VERSION}-linux-x86_64.sh"
            )
            good_ver = subprocess.CompletedProcess([str(eng_bin), "--version"], 0, f"maya-core {VERSION}\n", "")
            with (
                mock.patch.dict(repo_identity.PINNED_RELEASE_PUBLIC_KEYS, {"maya-v2-release-2026": pub.hex()}, clear=False),
                mock.patch("tools.check_version_consistency.subprocess.run", return_value=good_ver),
            ):
                res_ok = check_version_consistency.check_version_consistency(
                    REPO_ROOT, staged_release_dir=stage_dir, core_bin=eng_bin,
                    linux_installer_path=real_sh, release_gate=True, require_distribution_approval=True,
                )
            self.assertTrue(res_ok["passed"] and res_ok["distribution_approved"], res_ok["findings"])

            marker = b"\n__MAYA_PAYLOAD_BELOW__\n"
            raw_sh = real_sh.read_bytes()
            m_idx = raw_sh.find(marker)
            orig_hdr = raw_sh[:m_idx].decode("utf-8")
            orig_tar = raw_sh[m_idx + len(marker):-check_version_consistency._LINUX_TRAILER_SIZE]

            def _repack_installer(name: str, *, hdr_text: str, tar_bytes: bytes) -> Path:
                tsha = hashlib.sha256(tar_bytes).hexdigest()
                new_hdr = re.sub(
                    r'^EXPECTED_PAYLOAD_SHA256="[0-9a-fA-F]{64}"',
                    f'EXPECTED_PAYLOAD_SHA256="{tsha}"',
                    hdr_text,
                    flags=re.MULTILINE,
                ).encode("utf-8")
                out_p = root / name
                full_b = new_hdr + marker + tar_bytes
                out_p.write_bytes(full_b)
                (root / f"{name}.sig").write_text(
                    crypto.sign_ed25519(seed, full_b, force_pure_python=True).hex() + "\n", encoding="ascii"
                )
                return out_p

            # (a) Inert install.py inside authentic wrapper -> REJECTED!
            buf_inert = io.BytesIO()
            with tarfile.open(fileobj=io.BytesIO(orig_tar), mode="r:gz") as tin, tarfile.open(fileobj=buf_inert, mode="w:gz") as tout:
                for mem in tin.getmembers():
                    f = tin.extractfile(mem)
                    data = f.read() if f is not None else b""
                    if mem.name.lstrip("./") == "install.py":
                        data = b"#!/usr/bin/env python3\nprint('inert')\n"
                        mem.size = len(data)
                    tout.addfile(mem, io.BytesIO(data) if mem.isfile() else None)
            inert_sh = _repack_installer(f"MayaEngine-{VERSION}-inert.sh", hdr_text=orig_hdr, tar_bytes=buf_inert.getvalue())

            # (b) Wheel-only app/ TAR (no app/maya_app/ directory!) -> REJECTED!
            whl = _build_valid_wheel(root / f"maya_engine-{VERSION}-py3-none-any.whl", version=VERSION)
            buf_whl = io.BytesIO()
            with tarfile.open(fileobj=io.BytesIO(orig_tar), mode="r:gz") as tin, tarfile.open(fileobj=buf_whl, mode="w:gz") as tout:
                for mem in tin.getmembers():
                    n = mem.name.lstrip("./")
                    if n == "app" or n.startswith("app/"):
                        continue
                    f = tin.extractfile(mem)
                    data = f.read() if f is not None else b""
                    tout.addfile(mem, io.BytesIO(data) if mem.isfile() else None)
                wb = whl.read_bytes()
                tw = tarfile.TarInfo(f"app/{whl.name}")
                tw.size = len(wb)
                tout.addfile(tw, io.BytesIO(wb))
            whl_sh = _repack_installer(f"MayaEngine-{VERSION}-whlonly.sh", hdr_text=orig_hdr, tar_bytes=buf_whl.getvalue())

            # (c) Altered wrapper body (extra shell command appended before marker) -> REJECTED!
            bad_wrap_sh = _repack_installer(
                f"MayaEngine-{VERSION}-badwrap.sh",
                hdr_text=orig_hdr + "\necho tampered-wrapper\n",
                tar_bytes=orig_tar,
            )

            with (
                mock.patch.dict(repo_identity.PINNED_RELEASE_PUBLIC_KEYS, {"maya-v2-release-2026": pub.hex()}, clear=False),
                mock.patch("tools.check_version_consistency.subprocess.run", return_value=good_ver),
            ):
                for label, bad_sh in (("inert_install_py", inert_sh), ("wheel_only_app", whl_sh), ("altered_wrapper", bad_wrap_sh)):
                    res_b = check_version_consistency.check_version_consistency(
                        REPO_ROOT, staged_release_dir=stage_dir, core_bin=eng_bin,
                        linux_installer_path=bad_sh, release_gate=True, require_distribution_approval=True,
                    )
                    self.assertFalse(
                        res_b["installer_approved"],
                        f"A16/P2-01: {label} MUST NOT be approved: {res_b['findings']}",
                    )

    # ------------------------------------------------------------------
    # 20. P2 A28: Shared WHEEL header + entry-point parser (ZIP vs unpacked parity)
    # ------------------------------------------------------------------

    def test_20_p2_a28_shared_wheel_header_and_entry_points_zip_vs_unpacked(self) -> None:
        with tempfile.TemporaryDirectory(prefix="maya-r10-a28-") as td:
            root = Path(td)
            # 1) No spaces around `=` in entry_points.txt -> ACCEPTED in BOTH ZIP and unpacked directory!
            w_nospace = _build_valid_wheel(
                root / f"maya_engine-{VERSION}-py3-none-any.whl",
                version=VERSION,
                entry_points_bytes=b"[console_scripts]\nmaya=maya_app.launch:main\nmaya-gui=maya_app.launch:gui_main\n",
            )
            with zipfile.ZipFile(w_nospace, "r") as zf:
                rz_ok = validate_wheel_zip(zf, label=w_nospace.name, expected_version=VERSION)
            self.assertTrue(rz_ok["ok"], rz_ok["errors"])
            unp_ok = root / "unp_nospace"
            with zipfile.ZipFile(w_nospace, "r") as zf:
                zf.extractall(unp_ok)
            rd_ok = validate_app_directory(unp_ok, expected_version=VERSION)
            self.assertTrue(rd_ok["ok"], f"A28: unpacked wheel with no spaces around '=' must pass: {rd_ok['errors']}")

            # 2) Invalid non-empty WHEEL header -> REJECTED in BOTH ZIP and unpacked directory!
            w_badhdr = _build_valid_wheel(
                root / "badhdr.whl",
                version=VERSION,
                wheel_bytes=b"Not-A-Valid-Wheel-Header: nope\n",
            )
            with zipfile.ZipFile(w_badhdr, "r") as zf:
                rz_bad = validate_wheel_zip(zf, label=w_badhdr.name, expected_version=VERSION)
            self.assertFalse(rz_bad["ok"], "A28: invalid non-empty WHEEL header must fail ZIP check")
            unp_bad = root / "unp_badhdr"
            with zipfile.ZipFile(w_badhdr, "r") as zf:
                zf.extractall(unp_bad)
            rd_bad = validate_app_directory(unp_bad, expected_version=VERSION)
            self.assertFalse(rd_bad["ok"], "A28: invalid non-empty WHEEL header must fail unpacked dir check too")

            # 3) Nested wheel inside InstallManager._validate_installed_app_dir runs post-unpack validate_app_directory!
            mgr = inst_mgr.InstallManager(root / "data_a28")
            stage_nested = root / "stage_nested"
            stage_nested.mkdir()
            shutil.copy2(w_nospace, stage_nested / w_nospace.name)
            with mock.patch("maya_app.resources.validate_app_directory", wraps=validate_app_directory) as spy_val:
                mgr._validate_installed_app_dir(stage_nested, app_ver=VERSION)
            self.assertGreaterEqual(
                spy_val.call_count, 1, "A28: nested wheel unpack MUST invoke post-unpack validate_app_directory"
            )

    # ------------------------------------------------------------------
    # 21. Polish: probe_results distinguishes --version vs --packs,
    #             core_binary fallback, and legacy module-only branch
    # ------------------------------------------------------------------

    def test_21_probe_results_version_vs_packs_fallback_and_legacy_module_only(self) -> None:
        if os.name == "nt":
            self.skipTest("POSIX ELF staging test")
        with tempfile.TemporaryDirectory(prefix="maya-r10-probe-") as td:
            root = Path(td)
            stage_dir, seed, pub, plat, _ = _stage_minimal_production_release(root, version=VERSION, tag="probe10")
            b_packs = _create_signed_offline_bundle(
                stage_dir, root / "b_packs.zip", pub=pub, version=VERSION, pack_ids=["cuda13"], module_ids=list(maya_core_release_pack.IN_SCOPE_MODELS)
            )

            def _fake_probe(binary: Path, args: Sequence[str], **kwargs: Any) -> str:
                al = list(args)
                if "--module-check" in al:
                    mp = Path(al[al.index("--module-check") + 1])
                    if "--expected-module" in al:
                        mods_payload = [{"id": mp.name, "ok": True}]
                    else:
                        mods_payload = [{"id": m, "ok": True} for m in sorted(maya_core_release_pack.IN_SCOPE_MODELS)]
                    return json.dumps({
                        "ok": True, "mode": "installed_dir",
                        "verified_dir": str(mp), "expected_dir": str(mp),
                        "modules": mods_payload,
                    })
                if "--packs" in al:
                    return "cuda13\n"
                if "--version" in al:
                    return f"maya-core {VERSION}\n"
                return "ok\n"

            with (
                mock.patch.dict(repo_identity.PINNED_RELEASE_PUBLIC_KEYS, {"maya-v2-release-2026": pub.hex()}, clear=False),
                mock.patch.object(inst_mgr, "_run_binary_probe", side_effect=_fake_probe),
                mock.patch.object(inst_mgr, "probe_native_binary", return_value="cuda13\n"),
            ):
                # 1) Default packer bundle uses --packs -> core_packs_probed=True, core_version_probed=False!
                mgr1 = inst_mgr.InstallManager(root / "d1", public_key=pub, production=True)
                r_packs = mgr1.install_from_bundle(b_packs, probe_binary=True)
                pr1 = r_packs.probe_results
                assert pr1 is not None
                self.assertTrue(pr1["probes_executed"])
                self.assertFalse(pr1["core_version_probed"], f"probe_results: --packs MUST NOT set core_version_probed=True: {pr1}")
                self.assertTrue(pr1["core_packs_probed"])
                cmd_types1 = [c["command_type"] for c in pr1["executed_commands"]]
                self.assertIn("--packs", cmd_types1)
                self.assertNotIn("--version", cmd_types1)
                self.assertEqual(pr1["verified_modules"], sorted(maya_core_release_pack.IN_SCOPE_MODELS))

            # 2) Core manifest requesting --version -> core_version_probed=True AND "--version" in executed_commands!
            stage_ver = root / "stage_ver"
            shutil.copytree(stage_dir, stage_ver)
            gen_ver = maya_core_release_pack.resolve_stage_generation_dir(stage_ver)
            idx_v = json.loads((gen_ver / "index.json").read_text(encoding="utf-8"))
            core_zip_p = gen_ver / str(idx_v["core"][VERSION]["filename"])
            buf_cz = io.BytesIO()
            with zipfile.ZipFile(core_zip_p, "r") as zin, zipfile.ZipFile(buf_cz, "w", compression=zipfile.ZIP_DEFLATED) as zout:
                for info in zin.infolist():
                    raw = zin.read(info.filename)
                    if info.filename == "core_manifest.json":
                        cm = json.loads(raw.decode("utf-8"))
                        cm["probe_args"] = ["--version"]
                        raw = json.dumps(cm, indent=2, sort_keys=True).encode("utf-8")
                    zout.writestr(info.filename, raw)
            new_cb = buf_cz.getvalue()
            core_zip_p.write_bytes(new_cb)
            idx_v["core"][VERSION]["sha256"] = hashlib.sha256(new_cb).hexdigest()
            idx_v["core"][VERSION]["size"] = len(new_cb)
            idx_v.pop("signature", None)
            s_idx_v = crypto.sign_index(idx_v, seed, force_pure_python=True)
            (gen_ver / "index.json").write_bytes(maya_core_release_pack.render_index_json(s_idx_v))
            (gen_ver / "index.json.sig").write_text(str(s_idx_v["signature"]) + "\n", encoding="ascii")
            b_ver = _create_signed_offline_bundle(
                stage_ver, root / "b_ver.zip", pub=pub, version=VERSION, pack_ids=["cuda13"], module_ids=list(maya_core_release_pack.IN_SCOPE_MODELS)
            )
            with (
                mock.patch.dict(repo_identity.PINNED_RELEASE_PUBLIC_KEYS, {"maya-v2-release-2026": pub.hex()}, clear=False),
                mock.patch.object(inst_mgr, "_run_binary_probe", side_effect=_fake_probe),
                mock.patch.object(inst_mgr, "probe_native_binary", return_value="cuda13\n"),
            ):
                mgr2 = inst_mgr.InstallManager(root / "d2", public_key=pub, production=True)
                r_ver = mgr2.install_from_bundle(b_ver, probe_binary=True)
                pr2 = r_ver.probe_results
                assert pr2 is not None
                self.assertTrue(pr2["core_version_probed"], f"probe_results: --version probe must set core_version_probed=True: {pr2}")
                self.assertIn("--version", [c["command_type"] for c in pr2["executed_commands"]])

            # 3) verify_module_dir with self.core_binary fallback reports executed _probe_outcome!
            fake_bin = root / "fake-maya-core"
            fake_bin.write_bytes(b"\x7fELF\x02\x01\x01\x00" + b"\x00" * 56)
            fake_bin.chmod(0o755)
            mod_dir = root / "qwen4moe"
            mod_dir.mkdir()
            shutil.copy2(REPO_ROOT / "maya_app" / "resources" / "models" / "qwen4moe" / "manifest.json", mod_dir / "manifest.json")
            (mod_dir / "maya-model-qwen4moe.so").write_bytes(b"\x7fELF\x02\x01\x01\x00" + b"\x00" * 56)
            mgr3 = inst_mgr.InstallManager(root / "d3", core_binary=fake_bin)
            with mock.patch.object(inst_mgr, "_run_binary_probe", side_effect=_fake_probe):
                v_out = mgr3.verify_module_dir(mod_dir, module_id="qwen4moe", version="2.0.0", core_binary=None)
            self.assertTrue(v_out["_probe_outcome"]["executed"])
            self.assertEqual(v_out["_probe_outcome"]["command_type"], "--module-check")
            self.assertEqual(v_out["_probe_outcome"]["verified_ids"], ["qwen4moe"])

            # 4) Legacy module-only bundle branch returns structured probe_results (not None)!
            leg_mod_zip = root / "qwen4moe-1.0.0.zip"
            with zipfile.ZipFile(leg_mod_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
                zf.write(mod_dir / "manifest.json", "manifest.json")
                zf.write(mod_dir / "maya-model-qwen4moe.so", "maya-model-qwen4moe.so")
            lm_bytes = leg_mod_zip.read_bytes()
            lm_sha = hashlib.sha256(lm_bytes).hexdigest()
            leg_idx_unsigned = {
                "schema": 1,
                "channel": "dev",
                "platform": plat,
                "engine_abi": {"major": 1, "minor": 0},
                "modules": {
                    "qwen4moe": {
                        "1.0.0": {
                            "version": "1.0.0",
                            "filename": leg_mod_zip.name,
                            "sha256": lm_sha,
                            "size": len(lm_bytes),
                            "urls": [f"https://github.com/mw00/MayaEngine/releases/download/v1.0.0/{leg_mod_zip.name}"],
                        }
                    }
                },
            }
            leg_idx = crypto.sign_index(leg_idx_unsigned, seed, force_pure_python=True)
            leg_bundle = root / "legacy_mod_only.zip"
            mgr_leg = inst_mgr.InstallManager(root / "d_leg", public_key=pub, production=False, core_binary=fake_bin)
            mgr_leg.create_bundle(
                leg_bundle, leg_idx, root, public_key=pub, module_versions={"qwen4moe": ["1.0.0"]}
            )
            with mock.patch.object(inst_mgr, "_run_binary_probe", side_effect=_fake_probe):
                r_leg = mgr_leg.install_from_bundle(leg_bundle, probe_binary=True)
            self.assertIsNotNone(r_leg.probe_results, "probe_results: legacy module-only branch MUST return structured dict")
            assert r_leg.probe_results is not None
            self.assertTrue(r_leg.probe_results["probes_executed"])
            self.assertFalse(r_leg.probe_results["core_version_probed"])
            self.assertTrue(r_leg.probe_results["module_checks_executed"])
            self.assertEqual(r_leg.probe_results["verified_modules"], ["qwen4moe"])


if __name__ == "__main__":
    unittest.main()
