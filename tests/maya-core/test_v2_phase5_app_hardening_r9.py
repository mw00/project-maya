#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Round 9 discriminating hardening tests closing all 21 remaining R8 findings + probe evidence.

Covers:
  P0 (9): N13, A02, A03, A04, A13, A18, A30, L1 P0-02, L1 P0-05
  P1 (10): N08, A17, A24, L1 P1-05, L1 P1-08, N10, I01, N14, N15, N16
  P2 (2): A16+L1 P2-01, A28
  Evidence polish (1): actual completed probe_results & verified_modules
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
import shutil
import stat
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
from maya_app import paths as maya_paths  # noqa: E402
from maya_app import registry  # noqa: E402
from maya_app.install import bootstrap  # noqa: E402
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
from maya_app.serve import http_server, models_control  # noqa: E402
from tools import (  # noqa: E402
    check_legacy_retirement,
    check_version_consistency,
    maya_core_cutover,
    maya_core_release_pack,
)


def _load_linux_install_module():
    spec = importlib.util.spec_from_file_location(
        "_maya_linux_install_r9", REPO_ROOT / "packaging" / "linux" / "install.py"
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _load_launcher_pyw_module():
    import importlib.machinery

    p = REPO_ROOT / "packaging" / "windows" / "launcher.pyw"
    loader = importlib.machinery.SourceFileLoader("_maya_win_launcher_r9", str(p))
    spec = importlib.util.spec_from_loader(loader.name, loader)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


VERSION = (REPO_ROOT / "VERSION").read_text(encoding="utf-8").strip()


def _make_gguf(
    path: Path,
    *,
    arch: str = "qwen3moe",
    name: str = "TestModel",
    extra_kv: Optional[Mapping[str, Any]] = None,
) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    kvs: List[Tuple[str, Any]] = [("general.architecture", arch), ("general.name", name)]
    if extra_kv:
        kvs.extend(extra_kv.items())
    buf = bytearray(b"GGUF")
    buf += struct.pack("<IQQ", 3, 0, len(kvs))
    for k, v in kvs:
        kb = k.encode("utf-8")
        buf += struct.pack("<Q", len(kb)) + kb
        if isinstance(v, str):
            vb = v.encode("utf-8")
            buf += struct.pack("<I", 8) + struct.pack("<Q", len(vb)) + vb
        else:
            buf += struct.pack("<II", 4, int(v))
    buf += b"\x00" * 64
    path.write_bytes(bytes(buf))
    return path


def _make_fitq_v1(
    path: Path,
    *,
    arch: Optional[str] = "qwen4moe",
    name: Optional[str] = "TestFitq",
    extra_model_meta: Optional[Mapping[str, Any]] = None,
    payload_bytes: bytes = b"\x11" * 128,
    container_version: int = 1,
    header_version: int = 1,
    corrupt_sig: bool = False,
    corrupt_weights_sha: bool = False,
    unalign_header: bool = False,
    overpad_header: bool = False,
    empty_tensors: bool = False,
    bad_part_offset: bool = False,
) -> Path:
    """Build a native-reader-compatible FITQ 1.0 container (with optional targeted corruption)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tsha = {"w": hashlib.sha256(payload_bytes).hexdigest()} if not empty_tensors else {}
    part_start = 16 if bad_part_offset else 0
    tensors: Dict[str, Any] = {} if empty_tensors else {
        "w": {
            "dtype": "F16",
            "kind": "exact",
            "layer": -1,
            "parts": {"data": [part_start, len(payload_bytes)]},
            "role": "exact_misc",
            "shape": [len(payload_bytes) // 2],
        }
    }
    w_in = json.dumps({"tensor_sha256": tsha, "tensors": tensors}, separators=(",", ":"), sort_keys=True)
    weights_sha = ("f" * 64) if corrupt_weights_sha else hashlib.sha256(w_in.encode("utf-8")).hexdigest()
    model_meta: Dict[str, Any] = {}
    if arch:
        model_meta["architecture"] = arch
    if name:
        model_meta["name"] = name
    if extra_model_meta:
        model_meta.update(extra_model_meta)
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
    }
    if model_meta:
        meta["model"] = model_meta
    doc = {
        "format": "FITQ",
        "meta": meta,
        "tensors": tensors,
        "version": header_version,
    }
    raw_zero = json.dumps(doc, separators=(",", ":"), sort_keys=True)
    sig = ("0" * 64) if corrupt_sig else hashlib.sha256(raw_zero.encode("utf-8")).hexdigest()
    raw_signed = raw_zero.replace('"signature":"' + ("0" * 64) + '"', f'"signature":"{sig}"', 1).encode("utf-8")
    pad = (64 - ((16 + len(raw_signed)) % 64)) % 64
    if unalign_header:
        pad = (pad + 1) % 64
    elif overpad_header:
        pad += 64
    hdr_bytes = raw_signed + (b" " * pad)
    path.write_bytes(b"FITQ" + struct.pack("<IQ", container_version, len(hdr_bytes)) + hdr_bytes + payload_bytes)
    return path


def _make_safetensors_raw(
    path: Path,
    header_obj: Mapping[str, Any],
    payload: bytes,
) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    hdr_b = json.dumps(header_obj, separators=(",", ":"), sort_keys=True).encode("utf-8")
    path.write_bytes(struct.pack("<Q", len(hdr_b)) + hdr_b + payload)
    return path


def _build_valid_wheel(
    dest: Path,
    *,
    version: str = VERSION,
    include_record_self_row: bool = True,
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
    entries[f"{dist_info}/WHEEL"] = b"Wheel-Version: 1.0\nGenerator: test\nRoot-Is-Purelib: true\nTag: py3-none-any\n"
    entries[f"{dist_info}/entry_points.txt"] = (
        b"[console_scripts]\nmaya = maya_app.launch:main\nmaya-gui = maya_app.launch:gui_main\n"
    )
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
            enforce_version_consistency=(version == VERSION and app_dir is None),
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


def _snapshot_tree_inventory(root: Path) -> List[Tuple[str, int, str]]:
    """Capture exact sorted (relpath, size, sha256) inventory for N14 read-only assertions."""
    rows: List[Tuple[str, int, str]] = []
    if not root.exists():
        return rows
    for p in sorted(root.rglob("*")):
        rel = p.relative_to(root).as_posix()
        if p.is_symlink():
            rows.append((rel, -1, f"symlink:{os.readlink(p)}"))
        elif p.is_dir():
            rows.append((rel, -2, "dir"))
        elif p.is_file():
            raw = p.read_bytes()
            rows.append((rel, len(raw), hashlib.sha256(raw).hexdigest()))
    return rows


def _build_real_signed_linux_installer(
    root: Path,
    *,
    bundle_zip: Path,
    seed: bytes,
    pub: bytes,
    out_sh: Path,
) -> Path:
    """Run the real build-installer.sh in production mode (BUILD_ALLOW_DEV=0) against test pubkey."""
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


class TestPhase5AppHardeningR9(unittest.TestCase):
    # ------------------------------------------------------------------
    # 1. P0 N13: Refuse populated dest by default, reject input overlap, preserve unrelated files
    # ------------------------------------------------------------------

    def test_01_p0_n13_refuse_populated_dest_overlap_and_preserve_unrelated_files(self) -> None:
        if os.name == "nt":
            self.skipTest("POSIX ELF staging test")
        with tempfile.TemporaryDirectory(prefix="maya-r9-n13-") as td:
            root = Path(td)
            seed, pub = crypto.generate_ed25519_keypair(force_pure_python=True)
            plat = ri.current_platform_id()
            elf = b"\x7fELF\x02\x01\x01\x00" + b"\x00" * 56
            src = root / "inputs"
            src.mkdir()
            eng_bin = src / "maya-core"
            eng_bin.write_bytes(elf + b"core")
            eng_bin.chmod(0o755)
            cuda_lib = src / "maya-backend-cuda13.so"
            cuda_lib.write_bytes(elf + b"cuda13")
            hip_lib = src / "maya-backend-hip.so"
            hip_lib.write_bytes(elf + b"hip")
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
                mdoc["build_id"] = f"{VERSION}-n13-{mid}"
                (mdir / "manifest.json").write_text(json.dumps(mdoc), encoding="utf-8")
                mp = mdir / f"maya-model-{mid}.so"
                mp.write_bytes(elf + mid.encode("utf-8"))
                mods[mid] = mdir

            good_ver = subprocess.CompletedProcess([str(eng_bin), "--version"], 0, f"maya-core {VERSION}\n", "")

            # 1) Unmanaged populated destination REFUSED both by default AND with allow_replace=True!
            unmanaged = root / "unmanaged_dest"
            unmanaged.mkdir()
            sentinel = unmanaged / "KEEP-SENTINEL.txt"
            sentinel.write_text("do-not-delete", encoding="utf-8")
            existing_inst = unmanaged / f"MayaEngine-{VERSION}-linux-x86_64.sh"
            existing_inst.write_text("#!/bin/sh\n# existing installer\n", encoding="utf-8")
            for ar in (False, True):
                with (
                    mock.patch.dict(repo_identity.PINNED_RELEASE_PUBLIC_KEYS, {"maya-v2-release-2026": pub.hex()}, clear=False),
                    mock.patch("tools.check_version_consistency.subprocess.run", return_value=good_ver),
                ):
                    with self.assertRaises((ValueError, maya_core_release_pack.ReleasePackError)):
                        maya_core_release_pack.stage_production_release(
                            out_dir=unmanaged,
                            engine_bin=eng_bin,
                            version=VERSION,
                            platform_id=plat,
                            base_url=f"https://github.com/mw00/MayaEngine/releases/download/v{VERSION}",
                            signing_seed=seed,
                            packs={"cuda13": cuda_lib},
                            modules=mods,
                            repo_root=REPO_ROOT,
                            ed25519_backend="pure",
                            enforce_version_consistency=True,
                            allow_replace=ar,
                        )
            self.assertEqual(sentinel.read_text(encoding="utf-8"), "do-not-delete")
            self.assertTrue(existing_inst.is_file())

            # 2) Output directory overlapping input directory REFUSED!
            with (
                mock.patch.dict(repo_identity.PINNED_RELEASE_PUBLIC_KEYS, {"maya-v2-release-2026": pub.hex()}, clear=False),
                mock.patch("tools.check_version_consistency.subprocess.run", return_value=good_ver),
            ):
                with self.assertRaises((ValueError, maya_core_release_pack.ReleasePackError)) as ctx_ov:
                    maya_core_release_pack.stage_production_release(
                        out_dir=src,
                        engine_bin=eng_bin,
                        version=VERSION,
                        platform_id=plat,
                        base_url=f"https://github.com/mw00/MayaEngine/releases/download/v{VERSION}",
                        signing_seed=seed,
                        packs={"cuda13": cuda_lib},
                        modules=mods,
                        repo_root=REPO_ROOT,
                        ed25519_backend="pure",
                        enforce_version_consistency=True,
                        allow_replace=True,
                    )
            self.assertIn("overlap", str(ctx_ov.exception).lower())
            self.assertTrue(eng_bin.is_file())

            # 3) Fresh managed destination succeeds; second call WITHOUT allow_replace is REFUSED!
            managed = root / "managed_dest"
            with (
                mock.patch.dict(repo_identity.PINNED_RELEASE_PUBLIC_KEYS, {"maya-v2-release-2026": pub.hex()}, clear=False),
                mock.patch("tools.check_version_consistency.subprocess.run", return_value=good_ver),
            ):
                maya_core_release_pack.stage_production_release(
                    out_dir=managed,
                    engine_bin=eng_bin,
                    version=VERSION,
                    platform_id=plat,
                    base_url=f"https://github.com/mw00/MayaEngine/releases/download/v{VERSION}",
                    signing_seed=seed,
                    packs={"cuda13": cuda_lib, "hip": hip_lib},
                    modules=mods,
                    repo_root=REPO_ROOT,
                    ed25519_backend="pure",
                    enforce_version_consistency=True,
                )
            hip_zip = next(managed.glob("maya-pack-hip-*.zip"))
            note_in_managed = managed / "RELEASE-NOTES.txt"
            note_in_managed.write_text("operator-note", encoding="utf-8")
            inst_in_managed = managed / f"MayaEngine-{VERSION}-linux-x86_64.sh"
            inst_in_managed.write_text("#!/bin/sh\n# existing installer\n", encoding="utf-8")

            with (
                mock.patch.dict(repo_identity.PINNED_RELEASE_PUBLIC_KEYS, {"maya-v2-release-2026": pub.hex()}, clear=False),
                mock.patch("tools.check_version_consistency.subprocess.run", return_value=good_ver),
            ):
                with self.assertRaises((ValueError, maya_core_release_pack.ReleasePackError)):
                    maya_core_release_pack.stage_production_release(
                        out_dir=managed,
                        engine_bin=eng_bin,
                        version=VERSION,
                        platform_id=plat,
                        base_url=f"https://github.com/mw00/MayaEngine/releases/download/v{VERSION}",
                        signing_seed=seed,
                        packs={"cuda13": cuda_lib},
                        modules=mods,
                        repo_root=REPO_ROOT,
                        ed25519_backend="pure",
                        enforce_version_consistency=True,
                        allow_replace=False,
                    )
            self.assertTrue(hip_zip.is_file())

            # 4) Managed destination WITH allow_replace=True deletes ONLY stale packer-owned hip archive,
            #    preserving BOTH unrelated sentinel AND existing installer!
            with (
                mock.patch.dict(repo_identity.PINNED_RELEASE_PUBLIC_KEYS, {"maya-v2-release-2026": pub.hex()}, clear=False),
                mock.patch("tools.check_version_consistency.subprocess.run", return_value=good_ver),
            ):
                maya_core_release_pack.stage_production_release(
                    out_dir=managed,
                    engine_bin=eng_bin,
                    version=VERSION,
                    platform_id=plat,
                    base_url=f"https://github.com/mw00/MayaEngine/releases/download/v{VERSION}",
                    signing_seed=seed,
                    packs={"cuda13": cuda_lib},
                    modules=mods,
                    repo_root=REPO_ROOT,
                    ed25519_backend="pure",
                    enforce_version_consistency=True,
                    allow_replace=True,
                )
            self.assertFalse(hip_zip.exists(), "N13: stale packer-owned hip archive must be removed")
            self.assertEqual(note_in_managed.read_text(encoding="utf-8"), "operator-note")
            self.assertTrue(inst_in_managed.is_file(), "N13: existing installer in managed dir must be preserved")

    # ------------------------------------------------------------------
    # 2. P0 A02: Keep destination handle open across final read + fsync, post-check lstat vs fstat
    # ------------------------------------------------------------------

    def test_02_p0_a02_destination_handle_pinned_across_read_and_fsync_both_routes(self) -> None:
        if os.name == "nt":
            self.skipTest("POSIX dir_fd / hard-link / copy restore test")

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

        def _run_case(
            case_dir: Path,
            *,
            force_exdev_copy: bool,
            trigger: str,  # "replace_during_read" | "remove_during_fsync" | "symlink_during_fsync"
        ) -> Tuple[int, Path, Path]:
            models_dir = case_dir / "models"
            data_dir = case_dir / "data"
            cfg_dir = case_dir / "configs"
            models_dir.mkdir(parents=True)
            data_dir.mkdir(parents=True)
            cfg_dir.mkdir(parents=True)
            mfile1 = _make_gguf(models_dir / "A02R9-00001-of-00002.gguf", arch="qwen3moe", name="A02Model")
            mfile2 = _make_gguf(models_dir / "A02R9-00002-of-00002.gguf", arch="qwen3moe", name="A02Model")
            orig_bytes = mfile1.read_bytes()
            cfg_path = cfg_dir / "maya-qwen4moe.json"
            config_store.save_config(
                cfg_path,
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
                real_rename = os.rename
                real_link = os.link
                real_fsync = os.fsync
                real_fstat = os.fstat
                real_fdopen = os.fdopen
                restore_phase = {"active": False}
                injected = {"done": False}
                orig_ino = os.lstat(mfile1).st_ino
                exdev = OSError(errno.EXDEV, "simulated cross-device link")
                exdev.errno = errno.EXDEV

                def _fail_shard2_rename(src: Any, dst: Any, **kw: Any) -> Any:
                    if mfile2.name in str(src):
                        restore_phase["active"] = True
                        raise OSError("simulated shard-2 quarantine failure")
                    return real_rename(src, dst, **kw)

                def _patched_link(src: Any, dst: Any, *args: Any, **kwargs: Any) -> None:
                    if restore_phase["active"] and force_exdev_copy:
                        if ".maya-restore-" in str(src):
                            return real_link(src, dst, *args, **kwargs)
                        raise exdev
                    return real_link(src, dst, *args, **kwargs)

                def _patched_fstat(fd: int) -> os.stat_result:
                    st = real_fstat(fd)
                    if (
                        restore_phase["active"]
                        and trigger == "replace_during_read"
                        and not force_exdev_copy
                        and not injected["done"]
                        and st.st_ino == orig_ino
                        and mfile1.exists()
                        and os.lstat(mfile1).st_ino == orig_ino
                    ):
                        injected["done"] = True
                        repl = models_dir / "replacement.gguf"
                        repl.write_bytes(orig_bytes)
                        os.replace(repl, mfile1)
                    return st

                def _patched_fdopen(fd: int, mode: str = "r", *args: Any, **kwargs: Any) -> Any:
                    fh = real_fdopen(fd, mode, *args, **kwargs)
                    if (
                        restore_phase["active"]
                        and trigger == "replace_during_read"
                        and force_exdev_copy
                        and not injected["done"]
                        and "r" in mode
                        and kwargs.get("closefd") is False
                    ):
                        orig_read = fh.read

                        def _wrapped_read(n: int = -1) -> bytes:
                            chunk = orig_read(n)
                            if not injected["done"] and mfile1.exists():
                                injected["done"] = True
                                repl = models_dir / "replacement.gguf"
                                repl.write_bytes(orig_bytes)
                                os.replace(repl, mfile1)
                            return chunk

                        fh.read = _wrapped_read  # type: ignore[method-assign]
                    return fh

                def _patched_fsync(fd: int) -> None:
                    real_fsync(fd)
                    if restore_phase["active"] and trigger in ("remove_during_fsync", "symlink_during_fsync") and not injected["done"]:
                        try:
                            if real_fstat(fd).st_ino == os.lstat(models_dir).st_ino and mfile1.exists():
                                injected["done"] = True
                                mfile1.unlink()
                                if trigger == "symlink_during_fsync":
                                    decoy = models_dir / "decoy.gguf"
                                    decoy.write_bytes(orig_bytes)
                                    os.symlink(decoy, mfile1)
                        except OSError:
                            pass

                with (
                    mock.patch("os.rename", side_effect=_fail_shard2_rename),
                    mock.patch("os.link", side_effect=_patched_link),
                    mock.patch("os.fstat", side_effect=_patched_fstat),
                    mock.patch("os.fdopen", side_effect=_patched_fdopen),
                    mock.patch("os.fsync", side_effect=_patched_fsync),
                ):
                    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=15.0)
                    try:
                        payload = json.dumps({"file": "maya-qwen4moe.json", "files": True}).encode("utf-8")
                        conn.request(
                            "POST",
                            "/api/models/delete",
                            body=payload,
                            headers={"Host": f"127.0.0.1:{port}", "Content-Type": "application/json"},
                        )
                        resp = conn.getresponse()
                        resp.read()
                        status = resp.status
                    finally:
                        conn.close()
                self.assertTrue(injected["done"], f"A02: trigger {trigger} (copy={force_exdev_copy}) did not fire!")
                return status, mfile1, case_dir
            finally:
                srv.shutdown()
                srv.server_close()
                th.join(timeout=5.0)

        with tempfile.TemporaryDirectory(prefix="maya-r9-a02-") as td:
            root = Path(td)
            for force_copy in (False, True):
                for trig in ("replace_during_read", "remove_during_fsync", "symlink_during_fsync"):
                    label = f"{'copy' if force_copy else 'hardlink'}_{trig}"
                    st_code, mf, ddir = _run_case(root / label, force_exdev_copy=force_copy, trigger=trig)
                    self.assertEqual(st_code, 500, f"A02 {label}: expected 500 rollback failure")
                    q_dirs = list(ddir.rglob(".maya-del-q-*"))
                    self.assertTrue(q_dirs, f"A02 {label}: quarantine MUST be retained when final post-check fails")
                    rec = json.loads((q_dirs[0] / "RECOVERY.json").read_text(encoding="utf-8"))
                    roles = [u["destination_role"] for u in rec["unresolved"]]
                    self.assertIn("uncertain", roles, f"A02 {label}: expected destination_role=uncertain, got {rec}")
                    if trig == "symlink_during_fsync":
                        self.assertTrue(mf.is_symlink(), f"A02 {label}: symlink occupant must stay untouched")

    # ------------------------------------------------------------------
    # 3. P0 A03: Windows shortcut try/finally lifetime, immediate Promoted & competing-link safety
    # ------------------------------------------------------------------

    def test_03_p0_a03_windows_shortcut_try_finally_immediate_promoted_and_competing_link(self) -> None:
        ps1 = (REPO_ROOT / "packaging" / "windows" / "install-per-user.ps1").read_text(encoding="utf-8")
        # 1. Temp-link creation is immediately guarded by try/finally cleanup.
        idx_tmp = ps1.find("$tmpScPath = Join-Path $scDir")
        idx_try = ps1.find("try {", idx_tmp)
        idx_save_sc = ps1.find("$scObj.Save()", idx_try)
        idx_move = ps1.find("[System.IO.File]::Move($tmpScPath, $liveScPath)", idx_save_sc)
        idx_promoted_after_move = ps1.find("$undoEntry.Promoted = $true", idx_move)
        idx_sync_after_move = ps1.find("Invoke-SyncDirectory $scDir", idx_move)
        self.assertGreater(idx_tmp, 0)
        self.assertGreater(idx_try, idx_tmp)
        self.assertGreater(idx_save_sc, idx_try, "A03: temp Save() must execute inside try/finally")
        self.assertGreater(idx_move, idx_save_sc)
        self.assertGreater(idx_promoted_after_move, idx_move)
        self.assertGreater(
            idx_sync_after_move,
            idx_promoted_after_move,
            "A03: Promoted = $true MUST be recorded IMMEDIATELY upon move BEFORE sync/live-hash!",
        )
        # 2. Definite collision HResults distinguished from uncertain move; unconfirmed move never deletes competing link!
        self.assertIn("-2147024713", ps1)
        self.assertIn("-2147024816", ps1)
        self.assertIn("collision_not_moved", ps1)
        self.assertIn("move_uncertain", ps1)
        self.assertIn("refusing deletion and retaining undo ledger", ps1)

    # ------------------------------------------------------------------
    # 4. P0 A04: Malformed schema rejected, isolated subprocess rollback helper & final callback outside boundary
    # ------------------------------------------------------------------

    def test_04_p0_a04_malformed_schema_isolated_subprocess_helper_and_final_callback(self) -> None:
        if os.name == "nt":
            self.skipTest("POSIX Linux installer test")
        linux_install = _load_linux_install_module()
        with tempfile.TemporaryDirectory(prefix="maya-r9-a04-") as td:
            root = Path(td)
            stage_v1, seed, pub, _plat, _ = _stage_minimal_production_release(root, version=VERSION, tag="a04v1")
            stage_v2, _, _, _, _ = _stage_minimal_production_release(root, version=VERSION, seed=seed, pub=pub, tag="a04v2")
            b1 = _create_signed_offline_bundle(stage_v1, root / "b1.zip", pub=pub, version=VERSION, pack_ids=["cuda13"], module_ids=list(maya_core_release_pack.IN_SCOPE_MODELS))
            b2 = _create_signed_offline_bundle(stage_v2, root / "b2.zip", pub=pub, version=VERSION, pack_ids=["cuda13"], module_ids=list(maya_core_release_pack.IN_SCOPE_MODELS))

            # 1) Manager rejects malformed schema values ("2", "1", True, 0, 1.0) without falling into legacy mode!
            data_dir = root / "data_schema"
            with mock.patch.dict(repo_identity.PINNED_RELEASE_PUBLIC_KEYS, {"maya-v2-release-2026": pub.hex()}, clear=False):
                mgr = inst_mgr.InstallManager(data_dir, public_key=pub, production=True)
                mgr.install_from_bundle(b1, probe_binary=False)
                rec_p = root / "rec_v2.json"
                mgr.install_from_bundle(b2, probe_binary=False, activation_receipt_path=rec_p)
                base_rec = json.loads(rec_p.read_text(encoding="utf-8"))
                for bad_schema in ("2", "1", True, False, 0, -1, 1.0, [1]):
                    bad = dict(base_rec)
                    bad["schema"] = bad_schema
                    bad.pop("publication_id", None)
                    with self.assertRaises(inst_mgr.RollbackError, msg=f"A04: malformed schema {bad_schema!r} must fail"):
                        mgr.rollback_activation_receipt(bad)
                # Absent schema and exact integer 1 still accepted for legacy digest-only!
                leg_none = dict(base_rec)
                leg_none.pop("schema", None)
                leg_none.pop("publication_id", None)
                out_leg = mgr.rollback_activation_receipt(leg_none)
                self.assertTrue(out_leg["restored"])
                self.assertTrue(out_leg["legacy_digest_only"])

            # 2) Linux installer: isolated subprocess rollback helper succeeds even when original payload stage
            #    is deleted AND current process has a poisoned maya_app in sys.modules!
            payload_dir = _build_linux_payload_dir(root / "payload")
            prefix = root / "prefix"
            inst_data = root / "inst_data"
            bin_dir = root / "bin"
            desk_dir = root / "apps"
            # Install v1 first with b1
            shutil.copy2(b1, payload_dir / "release-bundle.zip")
            with mock.patch.dict(repo_identity.PINNED_RELEASE_PUBLIC_KEYS, {"maya-v2-release-2026": pub.hex()}, clear=False):
                linux_install.install_maya_linux(
                    payload_dir=payload_dir,
                    prefix=prefix,
                    data_dir=inst_data,
                    bin_dir=bin_dir,
                    desktop_dir=desk_dir,
                    probe_binary=False,
                    public_keys=[pub.hex()],
                )
            v1_key = json.loads((inst_data / "active_release.json").read_text(encoding="utf-8"))["release_key"]

            # Now run v2 install with b2, delete payload_dir/app + inject failure AFTER bundle activation!
            payload_v2 = _build_linux_payload_dir(root / "payload_v2")
            shutil.copy2(b2, payload_v2 / "release-bundle.zip")

            def _explode_after_bundle(*args: Any, **kwargs: Any) -> str:
                # Wipe the original staged payload app directory BEFORE rollback runs!
                if (payload_v2 / "app").exists():
                    shutil.rmtree(payload_v2 / "app")
                raise RuntimeError("simulated late desktop failure after bundle activation")

            with (
                mock.patch.dict(repo_identity.PINNED_RELEASE_PUBLIC_KEYS, {"maya-v2-release-2026": pub.hex()}, clear=False),
                mock.patch.object(linux_install, "_desktop_exec_escape", side_effect=_explode_after_bundle),
            ):
                with self.assertRaises(RuntimeError):
                    linux_install.install_maya_linux(
                        payload_dir=payload_v2,
                        prefix=prefix,
                        data_dir=inst_data,
                        bin_dir=bin_dir,
                        desktop_dir=desk_dir,
                        probe_binary=False,
                        public_keys=[pub.hex()],
                    )
            self.assertEqual(
                json.loads((inst_data / "active_release.json").read_text(encoding="utf-8"))["release_key"],
                v1_key,
                "A04: isolated subprocess .rollback_helper_app must restore v1 even after original payload_v2/app was removed",
            )
            self.assertEqual(list(prefix.glob(".backup-install-*")), [], "A04: verified recovery cleans up backup dir")

            # 3) Final progress callback throwing after commit MUST NOT trigger rollback or break committed state!
            payload_v3 = _build_linux_payload_dir(root / "payload_v3")
            shutil.copy2(b2, payload_v3 / "release-bundle.zip")

            def _throwing_final_progress(frac: float, msg: str) -> None:
                if frac >= 1.0:
                    raise RuntimeError("UI callback closed after commit")

            with mock.patch.dict(repo_identity.PINNED_RELEASE_PUBLIC_KEYS, {"maya-v2-release-2026": pub.hex()}, clear=False):
                with self.assertRaises(RuntimeError):
                    linux_install.install_maya_linux(
                        payload_dir=payload_v3,
                        prefix=prefix,
                        data_dir=inst_data,
                        bin_dir=bin_dir,
                        desktop_dir=desk_dir,
                        probe_binary=False,
                        public_keys=[pub.hex()],
                        on_progress=_throwing_final_progress,
                    )
            self.assertNotEqual(
                json.loads((inst_data / "active_release.json").read_text(encoding="utf-8"))["release_key"],
                v1_key,
                "A04: throwing final progress callback MUST NOT roll back committed v2 install",
            )
            self.assertTrue((prefix / "install_manifest.json").is_file())

            # 4) Windows PS1 backup cleanup gate ordering static check
            ps1 = (REPO_ROOT / "packaging" / "windows" / "install-per-user.ps1").read_text(encoding="utf-8")
            idx_catch = ps1.find("} catch {\n    $OrigErr = $_")
            idx_disable = ps1.find("$BackupCleanupAllowed = $false", idx_catch)
            idx_sc_read = ps1.find("$allScEntries = @($ShortcutUndoEntries)", idx_catch)
            self.assertGreater(idx_catch, 0)
            self.assertGreater(idx_disable, idx_catch)
            self.assertGreater(idx_sc_read, idx_disable, "A04: PS1 must disable backup cleanup BEFORE any undo reads")

    # ------------------------------------------------------------------
    # 5. P0 A13: Safetensors interval coverage, native FITQ 1.0 contract & multi-format merge
    # ------------------------------------------------------------------

    def test_05_p0_a13_safetensors_intervals_fitq_native_contract_and_multiformat_merge(self) -> None:
        with tempfile.TemporaryDirectory(prefix="maya-r9-a13-") as td:
            root = Path(td)
            mgr = inst_mgr.InstallManager(root / "data")

            # 1) Safetensors overlapping spans -> REJECTED!
            st_overlap = _make_safetensors_raw(
                root / "st_overlap" / "model.safetensors",
                {
                    "__metadata__": {"architecture": "qwen3moe"},
                    "t1": {"dtype": "F16", "shape": [2, 4], "data_offsets": [0, 16]},
                    "t2": {"dtype": "F16", "shape": [2, 4], "data_offsets": [8, 24]},
                },
                b"\x01" * 24,
            )
            self.assertIsNone(registry.inspect_safetensors_files_identity([st_overlap]))

            # 2) Safetensors gap between spans -> REJECTED!
            st_gap = _make_safetensors_raw(
                root / "st_gap" / "model.safetensors",
                {
                    "__metadata__": {"architecture": "qwen3moe"},
                    "t1": {"dtype": "F16", "shape": [2, 2], "data_offsets": [0, 8]},
                    "t2": {"dtype": "F16", "shape": [2, 2], "data_offsets": [16, 24]},
                },
                b"\x02" * 24,
            )
            self.assertIsNone(registry.inspect_safetensors_files_identity([st_gap]))

            # 3) Safetensors trailing unmapped slack -> REJECTED!
            st_slack = _make_safetensors_raw(
                root / "st_slack" / "model.safetensors",
                {
                    "__metadata__": {"architecture": "qwen3moe"},
                    "t1": {"dtype": "F16", "shape": [2, 2], "data_offsets": [0, 8]},
                },
                b"\x03" * 16,
            )
            self.assertIsNone(registry.inspect_safetensors_files_identity([st_slack]))

            # 4) Safetensors out-of-order contiguous exact spans -> ACCEPTED!
            st_ok = _make_safetensors_raw(
                root / "st_ok" / "model.safetensors",
                {
                    "__metadata__": {"architecture": "qwen3moe"},
                    "t2": {"dtype": "F16", "shape": [2, 2], "data_offsets": [8, 16]},
                    "t1": {"dtype": "F16", "shape": [2, 2], "data_offsets": [0, 8]},
                },
                b"\x04" * 16,
            )
            self.assertIsNotNone(registry.inspect_safetensors_files_identity([st_ok]))

            # 5) FITQ 1.0 native-reader rejections EVEN WITH a valid paired .fitq.json sidecar!
            for label, kw in (
                ("bad_cver", {"container_version": 2}),
                ("bad_hver", {"header_version": 2}),
                ("corrupt_sig", {"corrupt_sig": True}),
                ("corrupt_wsha", {"corrupt_weights_sha": True}),
                ("unaligned", {"unalign_header": True}),
                ("overpadded", {"overpad_header": True}),
                ("empty_tensors", {"empty_tensors": True}),
                ("bad_part_off", {"bad_part_offset": True}),
            ):
                fdir = root / f"fitq_{label}"
                fp = _make_fitq_v1(fdir / "model.fitq", arch="qwen4moe", **kw)
                (fdir / "model.fitq.json").write_text(
                    json.dumps({"format": "FITQ", "architecture": "qwen4moe", "file": "model.fitq"}),
                    encoding="utf-8",
                )
                self.assertIsNone(
                    registry.inspect_fitq_identity(fp),
                    f"A13: invalid FITQ 1.0 ({label}) MUST be rejected BEFORE consulting paired sidecar",
                )

            # 6) Valid minimal native-compatible FITQ 1.0 accepted!
            good_fitq = _make_fitq_v1(root / "fitq_good" / "model.fitq", arch="qwen4moe")
            self.assertIsNotNone(registry.inspect_fitq_identity(good_fitq))

            # 7) Multi-format merge catches conflict between format 2 & format 3 when format 1 lacks that field!
            cdir = root / "multiformat_conflict"
            _make_gguf(cdir / "a.gguf", arch="qwen3moe", name="Qwen4")  # NO block_count!
            _make_fitq_v1(cdir / "b.fitq", arch="qwen3moe", name="Qwen4", extra_model_meta={"block_count": 24})
            _make_safetensors_raw(
                cdir / "c.safetensors",
                {
                    "__metadata__": {"architecture": "qwen3moe"},
                    "w": {"dtype": "F16", "shape": [2, 2], "data_offsets": [0, 8]},
                },
                b"\x05" * 8,
            )
            (cdir / "config.json").write_text(
                json.dumps({"model_type": "qwen3moe", "num_hidden_layers": 48}),
                encoding="utf-8",
            )
            with self.assertRaises(inst_mgr.ModelImportError):
                mgr.import_model_dir(cdir)

            # Matching block_count across format 2 & format 3 -> ACCEPTED!
            (cdir / "config.json").write_text(
                json.dumps({"model_type": "qwen3moe", "num_hidden_layers": 24}),
                encoding="utf-8",
            )
            ent = mgr.import_model_dir(cdir)
            self.assertEqual(ent["format"], "mixed")

    # ------------------------------------------------------------------
    # 6. P0 A18: Single unified option grammar & final dispatch across opposing releases
    # ------------------------------------------------------------------

    def test_06_p0_a18_unified_option_grammar_and_final_dispatch_two_opposing_releases(self) -> None:
        if os.name == "nt":
            self.skipTest("POSIX shim dispatch test")
        linux_install = _load_linux_install_module()
        launcher_pyw = _load_launcher_pyw_module()

        with tempfile.TemporaryDirectory(prefix="maya-r9-a18-") as td:
            root = Path(td)
            # 1) Unified parser unit checks across launcher.pyw, launch.py, cli.py
            data_a = root / "data_a"
            data_b = root / "data_b"
            data_a.mkdir()
            data_b.mkdir()

            # --data-dir A -- --data-dir B -> MUST resolve A (NEVER B)!
            p_launch, clean_launch = maya_launch.parse_cli_data_dir(["paths", "--data-dir", str(data_a), "--", "--data-dir", str(data_b)])
            self.assertIsNotNone(p_launch)
            assert p_launch is not None
            self.assertEqual(Path(p_launch).resolve(), data_a.resolve())
            self.assertEqual(clean_launch, ["paths", "--", "--data-dir", str(data_b)])

            cli_opts, cli_rest = maya_cli._strip_global_options(["--data-dir", str(data_a), "paths", "--", "--data-dir", str(data_b)])
            self.assertEqual(cli_opts["data_dir"], str(data_a))
            self.assertEqual(cli_rest, ["paths", "--", "--data-dir", str(data_b)])

            pyw_dd, _, pyw_rest = launcher_pyw._parse_early_flags(["--data-dir", str(data_a), "paths", "--", "--data-dir", str(data_b)])
            self.assertEqual(pyw_dd, str(data_a))
            self.assertEqual(pyw_rest, ["paths", "--", "--data-dir", str(data_b)])

            # Abbreviated --data-d B -> REJECTED across all three!
            for bad_argv in (
                ["--data-d", str(data_b), "paths"],
                ["--data-d=" + str(data_b), "paths"],
                ["--data-dir", "", "paths"],
                ["--data-dir=", "paths"],
                ["--data-dir"],
            ):
                with self.assertRaises(ValueError, msg=f"launch.py must reject {bad_argv}"):
                    maya_launch.parse_cli_data_dir(bad_argv)
                with self.assertRaises(ValueError, msg=f"cli.py must reject {bad_argv}"):
                    maya_cli._strip_global_options(bad_argv)
                with self.assertRaises(ValueError, msg=f"launcher.pyw must reject {bad_argv}"):
                    launcher_pyw._parse_early_flags(bad_argv)

            # 2) Live installed Linux shim final dispatch across two opposing releases!
            seed_ab, pub_ab = crypto.generate_ed25519_keypair(force_pure_python=True)
            payload_dir = _build_linux_payload_dir(root / "payload")
            old_pin_hex = next(iter(repo_identity.PINNED_RELEASE_PUBLIC_KEYS.values()))
            ri_pay = payload_dir / "app" / "maya_app" / "install" / "repo_identity.py"
            ri_pay.write_text(ri_pay.read_text(encoding="utf-8").replace(old_pin_hex, pub_ab.hex()), encoding="utf-8")
            prefix = root / "prefix"
            bin_dir = root / "bin"
            desk_dir = root / "apps"
            linux_install.install_maya_linux(
                payload_dir=payload_dir,
                prefix=prefix,
                data_dir=data_a,
                bin_dir=bin_dir,
                desktop_dir=desk_dir,
                probe_binary=False,
            )
            # Build a temporary repo tree with pub_ab pinned so staged apps inside data_a & data_b verify cleanly!
            repo_ab = root / "repo_ab"
            shutil.copytree(REPO_ROOT / "maya_app", repo_ab / "maya_app", ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "*.pyo"))
            shutil.copytree(REPO_ROOT / "packaging", repo_ab / "packaging")
            shutil.copytree(REPO_ROOT / "docs", repo_ab / "docs")
            shutil.copytree(REPO_ROOT / "models", repo_ab / "models")
            shutil.copytree(REPO_ROOT / "maya-core", repo_ab / "maya-core")
            shutil.copy2(REPO_ROOT / "VERSION", repo_ab / "VERSION")
            shutil.copy2(REPO_ROOT / "pyproject.toml", repo_ab / "pyproject.toml")
            for lf in sorted(REPO_ROOT.glob("LICENSE*")):
                if lf.is_file():
                    shutil.copy2(lf, repo_ab / lf.name)
            for nf in ("NOTICE", "TRADEMARKS.md"):
                np = REPO_ROOT / nf
                if np.is_file():
                    shutil.copy2(np, repo_ab / nf)
            if (REPO_ROOT / "third_party").is_dir():
                for tp_lic in sorted((REPO_ROOT / "third_party").rglob("LICENSE*")):
                    if tp_lic.is_file():
                        dst_l = repo_ab / tp_lic.relative_to(REPO_ROOT)
                        dst_l.parent.mkdir(parents=True, exist_ok=True)
                        shutil.copy2(tp_lic, dst_l)
            if (REPO_ROOT / "notices").is_dir():
                shutil.copytree(REPO_ROOT / "notices", repo_ab / "notices")
            ri_ab = repo_ab / "maya_app" / "install" / "repo_identity.py"
            ri_ab.write_text(ri_ab.read_text(encoding="utf-8").replace(old_pin_hex, pub_ab.hex()), encoding="utf-8")

            def _stage_with_ab(tag: str) -> Path:
                plat = ri.current_platform_id()
                elf = b"\x7fELF\x02\x01\x01\x00" + b"\x00" * 56
                s_src = root / f"s_{tag}"
                s_src.mkdir()
                eb = s_src / "maya-core"
                eb.write_bytes(elf + tag.encode("utf-8"))
                eb.chmod(0o755)
                pl = s_src / "maya-backend-cuda13.so"
                pl.write_bytes(elf + b"cuda13" + tag.encode("utf-8"))
                mm = {}
                for mid in maya_core_release_pack.IN_SCOPE_MODELS:
                    mdir = s_src / "mods" / mid
                    mdir.mkdir(parents=True, exist_ok=True)
                    cat_entry = next(m for m in ri.PRODUCTION_CATALOGUE_DOC["models"] if m["id"] == mid)
                    mdoc = json.loads((REPO_ROOT / "models" / mid / "manifest.json").read_text(encoding="utf-8"))
                    mdoc["module_version"] = cat_entry["module_version"]
                    mdoc["formats"] = list(cat_entry["formats"])
                    mdoc["gguf_architecture"] = list(cat_entry["gguf_architecture"])
                    mdoc["hf_model_types"] = list(cat_entry["hf_model_types"])
                    mdoc["build_id"] = f"{VERSION}-{tag}-{mid}"
                    (mdir / "manifest.json").write_text(json.dumps(mdoc), encoding="utf-8")
                    mp = mdir / f"maya-model-{mid}.so"
                    mp.write_bytes(elf + mid.encode("utf-8") + tag.encode("utf-8"))
                    mm[mid] = mdir
                dest = root / f"out_{tag}"
                gv = subprocess.CompletedProcess([str(eb), "--version"], 0, f"maya-core {VERSION}\n", "")
                with (
                    mock.patch.dict(repo_identity.PINNED_RELEASE_PUBLIC_KEYS, {"maya-v2-release-2026": pub_ab.hex()}, clear=False),
                    mock.patch("tools.check_version_consistency.subprocess.run", return_value=gv),
                ):
                    maya_core_release_pack.stage_production_release(
                        out_dir=dest,
                        engine_bin=eb,
                        version=VERSION,
                        platform_id=plat,
                        base_url=f"https://github.com/mw00/MayaEngine/releases/download/v{VERSION}",
                        signing_seed=seed_ab,
                        packs={"cuda13": pl},
                        modules=mm,
                        repo_root=repo_ab,
                        ed25519_backend="pure",
                        enforce_version_consistency=True,
                    )
                return dest

            stage_a = _stage_with_ab("a18a")
            stage_b = _stage_with_ab("a18b")
            ba = _create_signed_offline_bundle(stage_a, root / "ba.zip", pub=pub_ab, version=VERSION, pack_ids=["cuda13"], module_ids=list(maya_core_release_pack.IN_SCOPE_MODELS))
            bb = _create_signed_offline_bundle(stage_b, root / "bb.zip", pub=pub_ab, version=VERSION, pack_ids=["cuda13"], module_ids=list(maya_core_release_pack.IN_SCOPE_MODELS))
            with mock.patch.dict(repo_identity.PINNED_RELEASE_PUBLIC_KEYS, {"maya-v2-release-2026": pub_ab.hex()}, clear=False):
                inst_mgr.InstallManager(data_a, public_key=pub_ab, production=True).install_from_bundle(ba, probe_binary=False)
                inst_mgr.InstallManager(data_b, public_key=pub_ab, production=True).install_from_bundle(bb, probe_binary=False)

            shim = bin_dir / "maya"
            env = dict(os.environ)
            env["MAYA_DATA_DIR"] = str(data_b)  # Opposing env points to B!

            # --data-dir A MUST dispatch with A (beating opposing env MAYA_DATA_DIR=B) AND load A's release!
            proc_a = subprocess.run(
                [str(shim), "--data-dir", str(data_a), "launch", "--dry-run", "--allow-empty", "--json"],
                capture_output=True,
                text=True,
                env=env,
                timeout=30,
                check=False,
            )
            self.assertEqual(proc_a.returncode, 0, f"shim failed: {proc_a.stderr}\n{proc_a.stdout}")
            doc_a = json.loads(proc_a.stdout)
            self.assertTrue(doc_a.get("ok"), doc_a)
            self.assertIn(str(data_a.resolve()), str(doc_a.get("core_binary") or ""))
            self.assertIn(str(data_a.resolve()), str(doc_a.get("log_file") or ""))

            # Opposing call with --data-dir=B resolves B!
            proc_b = subprocess.run(
                [str(shim), f"--data-dir={data_b}", "launch", "--dry-run", "--allow-empty", "--json"],
                capture_output=True,
                text=True,
                env=env,
                timeout=30,
                check=False,
            )
            self.assertEqual(proc_b.returncode, 0, f"shim failed for B: {proc_b.stderr}\n{proc_b.stdout}")
            doc_b = json.loads(proc_b.stdout)
            self.assertTrue(doc_b.get("ok"), doc_b)
            self.assertIn(str(data_b.resolve()), str(doc_b.get("core_binary") or ""))
            self.assertIn(str(data_b.resolve()), str(doc_b.get("log_file") or ""))

            # Abbreviated --data-d MUST fail with exit code 2!
            proc_abbr = subprocess.run(
                [str(shim), "--data-d", str(data_b), "paths"],
                capture_output=True,
                text=True,
                env=env,
                timeout=30,
                check=False,
            )
            self.assertEqual(proc_abbr.returncode, 2, f"A18: --data-d must exit 2, got {proc_abbr.returncode}: {proc_abbr.stderr}")

            # Empty --data-dir= MUST fail with exit code 2!
            proc_empty = subprocess.run(
                [str(shim), "--data-dir=", "paths"],
                capture_output=True,
                text=True,
                env=env,
                timeout=30,
                check=False,
            )
            self.assertEqual(proc_empty.returncode, 2)

            # End-of-options terminator `--`: --data-dir A paths -- --data-dir B resolves A (NEVER B)!
            proc_term = subprocess.run(
                [str(shim), "--data-dir", str(data_a), "paths", "--", "--data-dir", str(data_b)],
                capture_output=True,
                text=True,
                env=env,
                timeout=30,
                check=False,
            )
            self.assertEqual(proc_term.returncode, 0, proc_term.stderr)
            self.assertIn(str(data_a.resolve()), proc_term.stdout)
            self.assertNotIn(str(data_b.resolve()), proc_term.stdout)

    # ------------------------------------------------------------------
    # 7. P0 A30: Pre-mutation undo, planned hash check, intervening edit preservation & link fallback scope
    # ------------------------------------------------------------------

    def test_07_p0_a30_pre_mutation_undo_planned_hash_and_link_fallback_scope(self) -> None:
        if os.name == "nt":
            self.skipTest("POSIX Linux installer A30 test")
        linux_install = _load_linux_install_module()

        with tempfile.TemporaryDirectory(prefix="maya-r9-a30-") as td:
            root = Path(td)
            # 1) Post-link _fsync_dir failure MUST NOT trigger link fallback!
            src_f = root / "src.txt"
            src_f.write_bytes(b"planned-content")
            dst_f = root / "dst.txt"
            published_flag = {"called": False}

            def _fail_fsync(d: Path, *args: Any, **kwargs: Any) -> Any:
                raise OSError(errno.EIO, "simulated post-link fsync EIO")

            with mock.patch.object(linux_install, "_fsync_dir", side_effect=_fail_fsync):
                with self.assertRaises(OSError):
                    linux_install._create_new_file_exclusive_from_src(
                        src_f,
                        dst_f,
                        on_published=lambda: published_flag.__setitem__("called", True),
                    )
            self.assertTrue(published_flag["called"], "A30: on_published MUST fire immediately after link, BEFORE fsync")
            self.assertEqual(dst_f.read_bytes(), b"planned-content")

            # 2) Intervening edit after new-file publish (before first read) MUST NOT be adopted as installer-owned!
            payload_dir = _build_linux_payload_dir(root / "payload")
            prefix = root / "prefix_new"
            data_dir = root / "data_new"
            bin_dir = root / "bin_new"
            desk_dir = root / "apps_new"
            target_new = prefix / "app" / "maya_app" / "__init__.py"
            real_create_new = linux_install._create_new_file_exclusive_from_src
            intervened = {"done": False}

            def _intervene_after_publish(src: Path, dst: Path, *args: Any, **kwargs: Any) -> None:
                real_create_new(src, dst, *args, **kwargs)
                if not intervened["done"] and dst == target_new:
                    intervened["done"] = True
                    # Simulate external concurrent edit right after publish, BEFORE installer reads dst!
                    dst.write_bytes(b"# intervening-user-edit\n")

            with mock.patch.object(linux_install, "_create_new_file_exclusive_from_src", side_effect=_intervene_after_publish):
                with self.assertRaises(RuntimeError) as ctx:
                    linux_install.install_maya_linux(
                        payload_dir=payload_dir,
                        prefix=prefix,
                        data_dir=data_dir,
                        bin_dir=bin_dir,
                        desktop_dir=desk_dir,
                        probe_binary=False,
                    )
            self.assertIn("planned digest", str(ctx.exception))
            self.assertEqual(
                target_new.read_bytes(),
                b"# intervening-user-edit\n",
                "A30: rollback MUST NOT delete intervening edit that differs from planned hash",
            )
            rec_dirs = list(prefix.glob(".backup-install-*"))
            self.assertTrue(rec_dirs and (rec_dirs[0] / "RECOVERY.json").is_file(), "A30: ambiguous rollback must retain backup + RECOVERY.json")

            # 3) Clean upgrade with failure during flush after replacing existing file -> restores original cleanly!
            prefix2 = root / "prefix_upg"
            data2 = root / "data_upg"
            bin2 = root / "bin_upg"
            desk2 = root / "apps_upg"
            linux_install.install_maya_linux(
                payload_dir=payload_dir,
                prefix=prefix2,
                data_dir=data2,
                bin_dir=bin2,
                desktop_dir=desk2,
                probe_binary=False,
            )
            orig_init = (prefix2 / "app" / "maya_app" / "__init__.py").read_bytes()
            payload_v2 = _build_linux_payload_dir(root / "payload_v2")
            (payload_v2 / "app" / "maya_app" / "__init__.py").write_bytes(orig_init + b"\n# v2\n")
            real_fsync2 = linux_install._fsync_dir
            tripped = {"done": False}

            def _fail_first_replace_fsync(d: Path, *args: Any, **kwargs: Any) -> Any:
                if not tripped["done"] and d.resolve() == (prefix2 / "app" / "maya_app").resolve():
                    tripped["done"] = True
                    raise OSError(errno.EIO, "simulated flush failure after replace")
                return real_fsync2(d, *args, **kwargs)

            with mock.patch.object(linux_install, "_fsync_dir", side_effect=_fail_first_replace_fsync):
                with self.assertRaises(OSError):
                    linux_install.install_maya_linux(
                        payload_dir=payload_v2,
                        prefix=prefix2,
                        data_dir=data2,
                        bin_dir=bin2,
                        desktop_dir=desk2,
                        probe_binary=False,
                    )
            self.assertTrue(tripped["done"])
            self.assertEqual((prefix2 / "app" / "maya_app" / "__init__.py").read_bytes(), orig_init)

    # ------------------------------------------------------------------
    # 8. P0 L1 P0-02: Mandatory on-disk stage, separate archive vs binary hash & pack complement
    # ------------------------------------------------------------------

    def test_08_p0_l1_p002_mandatory_stage_separate_binary_hash_and_pack_complement(self) -> None:
        if os.name == "nt":
            self.skipTest("POSIX ELF staging test")
        with tempfile.TemporaryDirectory(prefix="maya-r9-p002-") as td:
            root = Path(td)
            stage_dir, _seed, pub, plat, eng_bin = _stage_minimal_production_release(
                root, version=VERSION, packs=("cuda13", "hip"), tag="p002r9"
            )
            truth = maya_core_cutover.derive_stage_release_inventory(stage_dir, public_key=pub, production=True)
            self.assertNotEqual(truth["core_archive_sha256"], truth["binary_sha256"])
            self.assertEqual(truth["binary_sha256"], hashlib.sha256(eng_bin.read_bytes()).hexdigest())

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
                # 1) Missing staged_release_dir in API -> REJECTED!
                errs_nostage = maya_core_cutover.validate_cutover_json(
                    rep, require_all_ready=True, proposed_release=rel, staged_release_dir=None
                )
                self.assertTrue(errs_nostage, "L1 P0-02: require_all_ready=True MUST require staged_release_dir")

                # 2) CLI --release-check without --staged-release-dir -> nonzero + JSON error!
                ev_p = root / "ev.json"
                rel_p = root / "rel.json"
                ev_p.write_text(json.dumps(rep), encoding="utf-8")
                rel_p.write_text(json.dumps(rel), encoding="utf-8")
                proc_cli = subprocess.run(
                    [
                        sys.executable,
                        "-B",
                        str(REPO_ROOT / "tools" / "maya_core_cutover.py"),
                        "--evidence-json",
                        str(ev_p),
                        "--release-record",
                        str(rel_p),
                        "--release-check",
                        "--json",
                    ],
                    capture_output=True,
                    text=True,
                    timeout=30,
                    check=False,
                )
                self.assertNotEqual(proc_cli.returncode, 0)
                cli_doc = json.loads(proc_cli.stdout)
                self.assertFalse(cli_doc["passed"])

                # 3) Using core_archive_sha256 as binary_sha256 -> REJECTED!
                rel_arc = json.loads(json.dumps(rel))
                rel_arc["binary_sha256"] = truth["core_archive_sha256"]
                rep_arc = json.loads(json.dumps(rep))
                for m in rep_arc["evidence"].values():
                    m["binary_sha256"] = truth["core_archive_sha256"]
                errs_arc = maya_core_cutover.validate_cutover_json(
                    rep_arc, require_all_ready=True, proposed_release=rel_arc, staged_release_dir=stage_dir
                )
                self.assertTrue(any("binary_sha256" in e for e in errs_arc), errs_arc)

                # 4) Contradictory unmeasured_shipped_packs (omitting hip or listing cuda13) -> REJECTED!
                rel_missing_unm = json.loads(json.dumps(rel))
                rel_missing_unm["unmeasured_shipped_packs"] = []
                self.assertTrue(
                    maya_core_cutover.validate_cutover_json(
                        rep, require_all_ready=True, proposed_release=rel_missing_unm, staged_release_dir=stage_dir
                    )
                )
                rel_overlap = json.loads(json.dumps(rel))
                rel_overlap["unmeasured_shipped_packs"] = ["cuda13", "hip"]
                self.assertTrue(
                    maya_core_cutover.validate_cutover_json(
                        rep, require_all_ready=True, proposed_release=rel_overlap, staged_release_dir=stage_dir
                    )
                )

                # 5) Same-version replacement with different core binary hash -> REJECTED against original evidence!
                stage_v2b, _, _, _, _ = _stage_minimal_production_release(
                    root, version=VERSION, packs=("cuda13", "hip"), seed=_seed, pub=pub, tag="p002r9_rebuilt"
                )
                errs_rep = maya_core_cutover.validate_cutover_json(
                    rep, require_all_ready=True, proposed_release=rel, staged_release_dir=stage_v2b
                )
                self.assertTrue(errs_rep, "L1 P0-02: same-version replacement must fail against prior stage evidence")

    # ------------------------------------------------------------------
    # 9. P0 L1 P0-05: Pre-flatten manifest root validation & production catalogue lock
    # ------------------------------------------------------------------

    def test_09_p0_l1_p005_pre_flatten_manifest_and_production_catalogue_lock(self) -> None:
        if os.name == "nt":
            self.skipTest("POSIX ELF staging test")
        with tempfile.TemporaryDirectory(prefix="maya-r9-p005-") as td:
            root = Path(td)
            stage_dir, seed, pub, _plat, _ = _stage_minimal_production_release(root, version=VERSION, tag="p005r9")
            full_idx = json.loads((stage_dir / "index.json").read_text(encoding="utf-8"))
            elf = b"\x7fELF\x02\x01\x01\x00" + b"\x00" * 56
            ds4_m = (REPO_ROOT / "maya_app" / "resources" / "models" / "ds4" / "manifest.json").read_bytes()

            # 1) Production mode forbids require_all_in_scope_models=False in BOTH release_index & InstallManager!
            with self.assertRaises(ri.ReleaseIndexError):
                ri.verify_release_index(full_idx, public_key=pub, production=True, require_all_in_scope_models=False)
            mgr = inst_mgr.InstallManager(root / "data", public_key=pub, production=True)
            with self.assertRaises(inst_mgr.InstallIndexError):
                mgr.verify_index(full_idx, production=True, require_all_in_scope_models=False)

            # 2) Pre-flatten check in BOTH manager._normalize_module_stage_dir AND verify_staging_dir:
            #    (a) modules/ds4/manifest.json + root maya-model-ds4.so -> REJECTED!
            cross_dir = root / "cross_mod"
            (cross_dir / "modules" / "ds4").mkdir(parents=True)
            (cross_dir / "modules" / "ds4" / "manifest.json").write_bytes(ds4_m)
            (cross_dir / "maya-model-ds4.so").write_bytes(elf)
            with self.assertRaises(inst_mgr.ModuleCheckError):
                inst_mgr._normalize_module_stage_dir(cross_dir, "ds4")

            #    (b) Root manifest.json + second modules/ds4/manifest.json -> REJECTED (root does NOT hide second!)
            dual_dir = root / "dual_mod"
            (dual_dir / "modules" / "ds4").mkdir(parents=True)
            (dual_dir / "manifest.json").write_bytes(ds4_m)
            (dual_dir / "maya-model-ds4.so").write_bytes(elf)
            (dual_dir / "modules" / "ds4" / "manifest.json").write_bytes(ds4_m)
            with self.assertRaises(inst_mgr.ModuleCheckError):
                inst_mgr._normalize_module_stage_dir(dual_dir, "ds4")

            #    (c) Same dual-manifest ZIP rejected by verify_staging_dir too!
            bad_stage = root / "bad_dual_stage"
            shutil.copytree(stage_dir, bad_stage)
            bad_gen = maya_core_release_pack.resolve_stage_generation_dir(bad_stage)
            idx2 = json.loads((bad_gen / "index.json").read_text(encoding="utf-8"))
            ds4_arc = bad_gen / str(idx2["modules"]["ds4"][VERSION]["filename"])
            with zipfile.ZipFile(ds4_arc, "w", compression=zipfile.ZIP_DEFLATED) as zf:
                zf.writestr("manifest.json", ds4_m)
                zf.writestr("maya-model-ds4.so", elf)
                zf.writestr("modules/ds4/manifest.json", ds4_m)
            b_bytes = ds4_arc.read_bytes()
            idx2["modules"]["ds4"][VERSION]["sha256"] = hashlib.sha256(b_bytes).hexdigest()
            idx2["modules"]["ds4"][VERSION]["size"] = len(b_bytes)
            idx2["modules"]["ds4"][VERSION]["entries"] = ["manifest.json", "maya-model-ds4.so", "modules/ds4/manifest.json"]
            idx2.pop("signature", None)
            s_idx2 = crypto.sign_index(idx2, seed, force_pure_python=True)
            (bad_gen / "index.json").write_bytes(maya_core_release_pack.render_index_json(s_idx2))
            (bad_gen / "index.json.sig").write_text(str(s_idx2["signature"]) + "\n", encoding="ascii")
            with mock.patch.dict(repo_identity.PINNED_RELEASE_PUBLIC_KEYS, {"maya-v2-release-2026": pub.hex()}, clear=False):
                vr = maya_core_release_pack.verify_staging_dir(
                    bad_stage, pub.hex(), production=True, ed25519_backend="pure", enforce_version_consistency=False
                )
            self.assertFalse(vr.ok)
            self.assertTrue(any("multiple manifest" in e.lower() for e in vr.errors), vr.errors)

    # ------------------------------------------------------------------
    # 10. P1 N08: Denied dir flush halts purge, genuine schema-1 writer & explicit unsupported-FS reporting
    # ------------------------------------------------------------------

    def test_10_p1_n08_denied_dir_flush_genuine_schema1_and_explicit_unsupported_fs(self) -> None:
        if os.name == "nt":
            self.skipTest("POSIX purge test")
        linux_install = _load_linux_install_module()
        with tempfile.TemporaryDirectory(prefix="maya-r9-n08-") as td:
            root = Path(td)
            data_dir = root / "data"
            data_dir.mkdir()
            mgr = inst_mgr.InstallManager(data_dir)
            (data_dir / "active_release.json").write_text('{"version":"2.0.0"}\n', encoding="utf-8")
            with mgr._locked():
                mgr._write_pending_commit_journal_locked(
                    targets=[],
                    active_prev_bytes=b'{"version":"2.0.0"}\n',
                    active_expected_sha=inst_mgr.sha256_bytes(b'{"version":"2.0.1"}\n'),
                )
            self.assertEqual(json.loads(mgr.pending_commit_path.read_text(encoding="utf-8"))["schema"], 1)

            # 1) Denied dir flush (EACCES) fails retire_pending_commit_for_purge_locked!
            with mock.patch("os.fsync", side_effect=PermissionError(errno.EACCES, "denied dir flush")):
                with mgr._locked():
                    with self.assertRaises(inst_mgr.InstallError) as ctx_perm:
                        inst_mgr.retire_pending_commit_for_purge_locked(data_dir)
            self.assertIsInstance(ctx_perm.exception.__cause__, PermissionError)

            # 2) Genuine unsupported-FS fallback (EINVAL) returns False AND records explicit warning!
            unsupported_log: List[str] = []
            with mock.patch("os.fsync", side_effect=OSError(errno.EINVAL, "unsupported dir fsync")):
                res_unsup = inst_mgr._fsync_dir(data_dir, report_unsupported=unsupported_log)
            self.assertFalse(res_unsup)
            self.assertTrue(unsupported_log and "dir_fsync_unsupported" in unsupported_log[0], unsupported_log)

            # Same for Linux installer _fsync_dir: EACCES raises, EINVAL reports explicitly!
            li_log: List[str] = []
            with mock.patch("os.fsync", side_effect=PermissionError(errno.EACCES, "denied")):
                with self.assertRaises(PermissionError):
                    linux_install._fsync_dir(data_dir, report_unsupported=li_log)
            with mock.patch("os.fsync", side_effect=OSError(errno.EINVAL, "unsupported")):
                self.assertFalse(linux_install._fsync_dir(data_dir, report_unsupported=li_log))
            self.assertTrue(li_log)

            # 3) Static verification: Windows error 5 (ERROR_ACCESS_DENIED) NEVER treated as unsupported FS!
            mgr_src = (REPO_ROOT / "maya_app" / "install" / "manager.py").read_text(encoding="utf-8")
            self.assertIn("_UNSUPPORTED_WIN_FS_ERRORS = {1, 50, 87}", mgr_src)
            for ps_rel in ("packaging/windows/install-per-user.ps1", "packaging/windows/uninstall.ps1"):
                ps_txt = (REPO_ROOT / ps_rel).read_text(encoding="utf-8")
                self.assertIn("err == 1 || err == 50 || err == 87", ps_txt, ps_rel)
                self.assertNotIn("err == 5 ||", ps_txt, ps_rel)
                self.assertNotIn("|| err == 5;", ps_txt, ps_rel)
                self.assertNotIn("|| err == 5 ", ps_txt, ps_rel)

    # ------------------------------------------------------------------
    # 11. P1 A17: Rebased final target pack set & local-only verified active inventory
    # ------------------------------------------------------------------

    def test_11_p1_a17_rebased_final_target_packs_and_local_inventory_validation(self) -> None:
        if os.name == "nt":
            self.skipTest("POSIX ELF staging test")
        with tempfile.TemporaryDirectory(prefix="maya-r9-a17-") as td:
            root = Path(td)
            stage_dir, _seed, pub, _plat, _ = _stage_minimal_production_release(
                root, version=VERSION, packs=("cuda13", "hip"), tag="a17r9"
            )
            hip_bundle = _create_signed_offline_bundle(
                stage_dir, root / "hip.zip", pub=pub, version=VERSION, pack_ids=["hip"], module_ids=list(maya_core_release_pack.IN_SCOPE_MODELS)
            )
            data_dir = root / "data"
            model_dir = root / "model_q4"
            _make_gguf(model_dir / "qwen4.gguf", arch="qwen3moe", name="Qwen4")

            # 1) Install HIP-only active release first.
            with mock.patch.dict(repo_identity.PINNED_RELEASE_PUBLIC_KEYS, {"maya-v2-release-2026": pub.hex()}, clear=False):
                mgr = inst_mgr.InstallManager(data_dir, public_key=pub, production=True)
                mgr.install_from_bundle(hip_bundle, probe_binary=False)

                # 2) Local-only import with explicit CUDA backend (even with packs=("cuda13",) or packs=None) ->
                #    MUST validate against verified active installed inventory (hip ONLY), NOT opts.packs!
                paths = maya_paths.resolve_paths(data_dir=data_dir)
                runner = bootstrap.BootstrapRunner(paths=paths)
                opts_bad1 = bootstrap.BootstrapOptions(
                    data_dir=data_dir,
                    paths=paths,
                    model_dir=model_dir,
                    packs=("cuda13",),
                    backend="cuda",
                    public_key=pub,
                    probe_binary=False,
                )
                res_bad1 = runner.run(opts_bad1)
                self.assertFalse(res_bad1.ok, f"A17: local-only import requesting unavailable cuda13 pack must fail: {res_bad1}")
                self.assertIn("cuda", str(res_bad1.error).lower())

                opts_bad2 = bootstrap.BootstrapOptions(
                    data_dir=data_dir,
                    paths=paths,
                    model_dir=model_dir,
                    packs=None,
                    backend="cuda",
                    public_key=pub,
                    probe_binary=False,
                )
                res_bad2 = runner.run(opts_bad2)
                self.assertFalse(res_bad2.ok, f"A17: local-only import requesting unavailable cuda backend must fail: {res_bad2}")
                self.assertIn("cuda", str(res_bad2.error).lower())

                # 3) Local-only import with HIP backend succeeds against verified HIP active release!
                opts_ok = bootstrap.BootstrapOptions(
                    data_dir=data_dir,
                    paths=paths,
                    model_dir=model_dir,
                    model_id="qwen4moe",
                    packs=None,
                    backend="hip",
                    public_key=pub,
                    probe_binary=False,
                )
                res_ok = runner.run(opts_ok)
                self.assertTrue(res_ok.ok, res_ok.error)
                self.assertTrue(res_ok.managed_config_path and res_ok.managed_config_path.is_file())

                # 4) install_release_set invokes staged_model_commit_builder AFTER active-state merging (active hip)!
                seen_resolved_packs: List[Tuple[str, ...]] = []

                def _builder(r_packs: Sequence[str]) -> Optional[Dict[str, Any]]:
                    seen_resolved_packs.append(tuple(sorted(r_packs)))
                    return None

                idx_doc = json.loads((stage_dir / "index.json").read_text(encoding="utf-8"))

                def _local_dl(entry: Mapping[str, Any], *, dest_path: Path, label: str = "") -> Any:
                    exp_sha = str(entry["sha256"]).lower()
                    for cand in stage_dir.iterdir():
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

                with mock.patch.object(mgr, "_download_signed_artifact", side_effect=_local_dl):
                    mgr.install_release_set(
                        idx_doc,
                        version=VERSION,
                        packs=None,  # Merges active hip from installed state -> final resolved packs = ('hip',)
                        modules=["qwen4moe"],
                        probe_binary=False,
                        staged_model_commit_builder=_builder,
                    )
                self.assertTrue(seen_resolved_packs)
                self.assertEqual(seen_resolved_packs[-1], ("hip",))

    # ------------------------------------------------------------------
    # 12. P1 A24: Native aliases, numeric bounds, non-empty values & model override checks
    # ------------------------------------------------------------------

    def test_12_p1_a24_native_aliases_bounds_nonempty_and_model_override(self) -> None:
        with tempfile.TemporaryDirectory(prefix="maya-r9-a24-") as td:
            root = Path(td)
            data_dir = root / "data"
            cfg_dir = data_dir / "config" / "models"
            cfg_dir.mkdir(parents=True)
            q4_file = root / "qwen4.gguf"
            _make_gguf(q4_file, arch="qwen3moe", name="Qwen4")
            glm_file = root / "glm53.gguf"
            _make_gguf(glm_file, arch="glm4_moe", name="GLM-5.3")
            cfg_path = cfg_dir / "maya-qwen4moe.json"
            config_store.save_config(
                cfg_path,
                {"model_id": "qwen4moe", "model_path": str(q4_file), "backend": "cpu"},
                strict_scope=True,
            )

            class _StubEng:
                is_running = False
                max_context = 4096
                parallel = 1
                info: Dict[str, Any] = {}
                cmd: Tuple[str, ...] = ()
                env: Dict[str, str] = {}

            ctrl = models_control.ModelsController(
                active_model_id="qwen4moe",
                configs_dir=cfg_dir,
                data_dir=data_dir,
            )

            # 1) Direct assembly, command preview, and saved args reject out-of-bounds --prefill, --threads,
            #    --spec-min-p, empty values, and conflicting model switches!
            bad_cases = [
                ["--prefill", "0"],
                ["--prefill", "-16"],
                ["--threads", "0"],
                ["--threads", "4097"],
                ["--cpu-threads", "5000"],
                ["--spec-min-p", "-0.01"],
                ["--spec-min-p", "1.01"],
                ["--ctx", ""],
                ["--threads", ""],
                ["--model", ""],
                ["--gguf", str(glm_file)],
                ["-m", str(glm_file)],
                ["--model", str(glm_file)],
            ]
            for bad_args in bad_cases:
                with self.assertRaises(ValueError, msg=f"A24: direct validate_assembled_engine_args must reject {bad_args}"):
                    maya_cli.validate_assembled_engine_args(
                        ["maya-core", "--serve", "--model", str(q4_file), *bad_args],
                        model_id="qwen4moe",
                    )
                with self.assertRaises(models_control.ModelsControlError, msg=f"A24: preview must reject {bad_args}"):
                    ctrl._build_command_preview({
                        "model_id": "qwen4moe",
                        "model_path": str(q4_file),
                        "backend": "cpu",
                        "args": bad_args,
                    })

            # 2) Valid native aliases accepted in command preview and direct assembly (asserting final emitted tokens)!
            prev = ctrl._build_command_preview({
                "model_id": "qwen4moe",
                "model_path": str(q4_file),
                "backend": "rocm",
                "args": ["--ctx", "8192", "--threads", "16", "--prefill", "512", "--spec-min-p", "0.05", "-n", "128"],
            })
            emitted = list(prev["args"])
            self.assertIn("--threads", emitted)
            self.assertIn("-n", emitted)
            self.assertEqual(emitted[emitted.index("-n") + 1], "128")
            self.assertIn("--backend", emitted)
            self.assertEqual(emitted[emitted.index("--backend") + 1], "hip")
            self.assertNotIn("rocm", emitted)

            # 3) Direct build_launch_spec rejects --draft dflash2 for qwen4moe!
            with self.assertRaises(ValueError):
                maya_cli.build_launch_spec(
                    Path("/usr/bin/maya-core"),
                    {"model_id": "qwen4moe", "model_path": str(q4_file), "backend": "cpu"},
                    extra_engine_args=["--draft", "dflash2", "--draft-model", str(glm_file)],
                )

    # ------------------------------------------------------------------
    # 13. P1 L1 P1-05: Derived static outputs, matching omission & installed-only hash checks
    # ------------------------------------------------------------------

    def test_13_p1_l1_p105_derived_static_outputs_matching_omission_and_installed_only_hashes(self) -> None:
        with tempfile.TemporaryDirectory(prefix="maya-r9-p105-") as td:
            root = Path(td)
            whl = _build_valid_wheel(root / f"maya_engine-{VERSION}-py3-none-any.whl", version=VERSION)
            bp_f, bp_hashes = check_legacy_retirement._inspect_built_package_with_hashes(REPO_ROOT, whl, VERSION)
            self.assertEqual(bp_f, [])

            linux_install = _load_linux_install_module()

            def _make_prefix(pref: Path, *, bin_sub: str = "bin", omit_shim: bool = False) -> Dict[str, str]:
                owned: Dict[str, str] = {}
                with zipfile.ZipFile(whl, "r") as zf:
                    for n in zf.namelist():
                        if n.startswith("maya_app/"):
                            op = pref / "app" / n
                            op.parent.mkdir(parents=True, exist_ok=True)
                            raw = zf.read(n)
                            op.write_bytes(raw)
                            owned[f"app/{n}"] = hashlib.sha256(raw).hexdigest()
                u_bytes = (REPO_ROOT / "packaging" / "linux" / "install.py").read_bytes()
                (pref / "uninstall.py").write_bytes(u_bytes)
                owned["uninstall.py"] = hashlib.sha256(u_bytes).hexdigest()
                bdir = pref / bin_sub
                bdir.mkdir(parents=True, exist_ok=True)
                py_exe = str(Path(sys.executable).resolve())
                ext: Dict[str, Any] = {}
                if not omit_shim:
                    mb = linux_install._render_shim(
                        app_dir=pref / "app", data_dir=pref, python_exe=py_exe, entry="main"
                    ).encode("utf-8")
                    (bdir / "maya").write_bytes(mb)
                    owned[f"{bin_sub}/maya"] = hashlib.sha256(mb).hexdigest()
                    ext["maya_bin"] = {"path": str(bdir / "maya"), "sha256": owned[f"{bin_sub}/maya"]}
                gb = linux_install._render_shim(
                    app_dir=pref / "app", data_dir=pref, python_exe=py_exe, entry="gui_main"
                ).encode("utf-8")
                (bdir / "maya-gui").write_bytes(gb)
                owned[f"{bin_sub}/maya-gui"] = hashlib.sha256(gb).hexdigest()
                ext["maya_gui_bin"] = {"path": str(bdir / "maya-gui"), "sha256": owned[f"{bin_sub}/maya-gui"]}
                manifest = {
                    "schema": 4,
                    "version": VERSION,
                    "platform": "linux",
                    "prefix": str(pref),
                    "data_dir": str(pref),
                    "bin_dir": str(bdir),
                    "python_exe": py_exe,
                    "release_version": None,
                    "active_release": None,
                    "owned_file_hashes": owned,
                    "owned_external": ext,
                }
                (pref / "install_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
                return owned

            # 1) Custom in-prefix launcher dir passes when all required shims present!
            p_custom = root / "pref_custom"
            _make_prefix(p_custom, bin_sub="custom_bin", omit_shim=False)
            f_ok, _ = check_legacy_retirement.inspect_installed_tree(
                p_custom, REPO_ROOT, canonical_version=VERSION, expected_package_hashes=bp_hashes
            )
            self.assertEqual(f_ok, [], f_ok)

            # 2) Matching omission of bin/maya from BOTH disk AND receipt MUST be caught!
            p_omit = root / "pref_omit"
            _make_prefix(p_omit, bin_sub="bin", omit_shim=True)
            f_omit, _ = check_legacy_retirement.inspect_installed_tree(
                p_omit, REPO_ROOT, canonical_version=VERSION, expected_package_hashes=bp_hashes
            )
            self.assertTrue(
                any(f["kind"] in ("install_receipt_missing_output", "incomplete_installed_tree") and "bin/maya" in f["file"] for f in f_omit),
                f_omit,
            )

            # 3) Installed-only mode (expected_package_hashes=None) STILL checks recorded hashes on disk!
            (p_custom / "custom_bin" / "maya").write_bytes(b"#!/bin/sh\necho tampered\n")
            f_tamp, _ = check_legacy_retirement.inspect_installed_tree(
                p_custom, REPO_ROOT, canonical_version=VERSION, expected_package_hashes=None
            )
            self.assertTrue(
                any(f["kind"] == "installed_tree_digest_mismatch" for f in f_tamp),
                f_tamp,
            )

    # ------------------------------------------------------------------
    # 14. P1 L1 P1-08: stage_id + full staged_index_sha256 + independent URL scope
    # ------------------------------------------------------------------

    def test_14_p1_l1_p108_stage_id_plus_index_sha256_and_independent_url_scope(self) -> None:
        if os.name == "nt":
            self.skipTest("POSIX ELF staging test")
        with tempfile.TemporaryDirectory(prefix="maya-r9-p108-") as td:
            root = Path(td)
            stage_dir, _seed, pub, plat, _ = _stage_minimal_production_release(root, version=VERSION, tag="p108r9")
            truth = maya_core_cutover.derive_stage_release_inventory(stage_dir, public_key=pub, production=True)
            now_iso = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
            inv = truth["release_inventory"]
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
                for mid in maya_core_cutover.CUTOVER_ORDER
            }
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
                "trusted_comparison_baselines": {"v1.2.43": {"binary_sha256": "c" * 64}},
            }
            base_rgr = {
                **{k: True for k in maya_core_cutover.RETIREMENT_GATE_CHECKS},
                "files_scanned": {"hygiene": 40, "retired": 20, "urls": 25, "installed_tree": 80},
                "retirement_mode": "retain-out-of-scope",
                "retired_models_checked": list(maya_core_cutover.CUTOVER_ORDER),
                "url_scope": "core",
                "release_version": VERSION,
                "stage_id": truth["stage_id"],
                "staged_index_sha256": truth["staged_index_sha256"],
            }

            with mock.patch.dict(repo_identity.PINNED_RELEASE_PUBLIC_KEYS, {"maya-v2-release-2026": pub.hex()}, clear=False):
                # 1) Version-only match (missing staged_index_sha256) -> REJECTED!
                r_no_idx = dict(base_rgr)
                r_no_idx.pop("staged_index_sha256")
                errs_no_idx = maya_core_cutover.validate_cutover_json(
                    maya_core_cutover.build_status_report(ev, retirement_gate_results=r_no_idx),
                    require_all_ready=True,
                    proposed_release=rel,
                    staged_release_dir=stage_dir,
                )
                self.assertTrue(any("staged_index_sha256" in e for e in errs_no_idx), errs_no_idx)

                # 2) Wrong staged_index_sha256 -> REJECTED!
                r_bad_idx = dict(base_rgr)
                r_bad_idx["staged_index_sha256"] = "0" * 64
                errs_bad_idx = maya_core_cutover.validate_cutover_json(
                    maya_core_cutover.build_status_report(ev, retirement_gate_results=r_bad_idx),
                    require_all_ready=True,
                    proposed_release=rel,
                    staged_release_dir=stage_dir,
                )
                self.assertTrue(any("staged_index_sha256" in e for e in errs_bad_idx), errs_bad_idx)

                # 3) full-1a plan requires url_scope="all" EVEN IF proposed_release attempts url_scope="core"!
                rel_f1a = dict(rel, retirement_mode="full-1a", url_scope="core")
                r_f1a_core = dict(base_rgr, retirement_mode="full-1a", url_scope="core")
                errs_f1a = maya_core_cutover.validate_cutover_json(
                    maya_core_cutover.build_status_report(ev, retirement_gate_results=r_f1a_core, retirement_mode="full-1a"),
                    require_all_ready=True,
                    proposed_release=rel_f1a,
                    staged_release_dir=stage_dir,
                    expected_retirement_mode="full-1a",
                )
                self.assertTrue(any("url_scope" in e for e in errs_f1a), errs_f1a)

    # ------------------------------------------------------------------
    # 15. P1 N10: Missing data root, missing retained release files & used co-located prefix
    # ------------------------------------------------------------------

    def test_15_p1_n10_missing_data_root_retained_bidirectional_and_used_colocated_prefix(self) -> None:
        if os.name == "nt":
            self.skipTest("POSIX ELF staging test")
        with tempfile.TemporaryDirectory(prefix="maya-r9-n10-") as td:
            root = Path(td)
            stage_v1, seed, pub, _, _ = _stage_minimal_production_release(root, version=VERSION, tag="n10v1")
            stage_v2, _, _, _, _ = _stage_minimal_production_release(root, version=VERSION, seed=seed, pub=pub, tag="n10v2")
            b1 = _create_signed_offline_bundle(stage_v1, root / "b1.zip", pub=pub, version=VERSION, pack_ids=["cuda13"], module_ids=list(maya_core_release_pack.IN_SCOPE_MODELS))
            b2 = _create_signed_offline_bundle(stage_v2, root / "b2.zip", pub=pub, version=VERSION, pack_ids=["cuda13"], module_ids=list(maya_core_release_pack.IN_SCOPE_MODELS))
            whl = _build_valid_wheel(root / f"maya_engine-{VERSION}-py3-none-any.whl", version=VERSION)
            bp_f, bp_hashes = check_legacy_retirement._inspect_built_package_with_hashes(REPO_ROOT, whl, VERSION)
            self.assertEqual(bp_f, [])

            def _make_tree(pref: Path, ddir: Path, *, declare_release: bool = True, install_two: bool = False) -> None:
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
                if declare_release and ddir.exists():
                    with mock.patch.dict(repo_identity.PINNED_RELEASE_PUBLIC_KEYS, {"maya-v2-release-2026": pub.hex()}, clear=False):
                        mgr = inst_mgr.InstallManager(ddir, public_key=pub, production=True)
                        mgr.install_from_bundle(b1, probe_binary=False)
                        if install_two:
                            mgr.install_from_bundle(b2, probe_binary=False)
                manifest = {
                    "schema": 4,
                    "version": VERSION,
                    "platform": "linux",
                    "prefix": str(pref),
                    "data_dir": str(ddir),
                    "bin_dir": str(root / "ext_bin"),
                    "release_version": VERSION if declare_release else None,
                    "active_release": str(ddir / "active_release.json") if declare_release else None,
                    "owned_file_hashes": owned,
                }
                (pref / "install_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

            # 1) Missing separate data_dir MUST fail (NEVER skip!)
            p_miss_root = root / "p_miss_root"
            missing_dd = root / "does_not_exist_data"
            _make_tree(p_miss_root, missing_dd, declare_release=True)
            with mock.patch.dict(repo_identity.PINNED_RELEASE_PUBLIC_KEYS, {"maya-v2-release-2026": pub.hex()}, clear=False):
                f_mr, _ = check_legacy_retirement.inspect_installed_tree(
                    p_miss_root, REPO_ROOT, canonical_version=VERSION, expected_package_hashes=bp_hashes, data_dir=missing_dd, public_key=pub
                )
            self.assertTrue(any(f["kind"] == "missing_data_root" for f in f_mr), f_mr)

            # 2) Missing active_release.json when receipt declares release_version -> FAILS!
            p_miss_act = root / "p_miss_act"
            d_miss_act = root / "d_miss_act"
            d_miss_act.mkdir()
            _make_tree(p_miss_act, d_miss_act, declare_release=True)
            (d_miss_act / "active_release.json").unlink()
            with mock.patch.dict(repo_identity.PINNED_RELEASE_PUBLIC_KEYS, {"maya-v2-release-2026": pub.hex()}, clear=False):
                f_ma, _ = check_legacy_retirement.inspect_installed_tree(
                    p_miss_act, REPO_ROOT, canonical_version=VERSION, expected_package_hashes=bp_hashes, data_dir=d_miss_act, public_key=pub
                )
            self.assertTrue(any(f["kind"] == "missing_active_release" for f in f_ma), f_ma)

            # 3) Used co-located prefix with legitimate user-mutable files passes cleanly!
            p_used = root / "p_used"
            p_used.mkdir()
            _make_tree(p_used, p_used, declare_release=True, install_two=True)
            (p_used / "library.json").write_text('{"schema":1,"models":{}}\n', encoding="utf-8")
            (p_used / "logs").mkdir(exist_ok=True)
            (p_used / "logs" / "maya.log").write_text("started\n", encoding="utf-8")
            (p_used / "config" / "models").mkdir(parents=True, exist_ok=True)
            (p_used / "config" / "models" / "q4.json").write_text('{"name":"Q4"}\n', encoding="utf-8")
            (p_used / "models").mkdir(exist_ok=True)
            (p_used / "models" / "user.gguf").write_bytes(b"GGUF")
            with mock.patch.dict(repo_identity.PINNED_RELEASE_PUBLIC_KEYS, {"maya-v2-release-2026": pub.hex()}, clear=False):
                f_used, _ = check_legacy_retirement.inspect_installed_tree(
                    p_used, REPO_ROOT, canonical_version=VERSION, expected_package_hashes=bp_hashes, public_key=pub
                )
            self.assertEqual(f_used, [], f"N10: used co-located prefix must pass cleanly: {f_used}")

            # 4) Delete a payload file from the RETAINED (non-active) release -> caught bidirectionally!
            active_doc = json.loads((p_used / "active_release.json").read_text(encoding="utf-8"))
            active_payload_key = str(active_doc.get("payload_key") or active_doc["release_key"])
            retained_dirs = [d for d in (p_used / "releases").iterdir() if d.is_dir() and d.name != active_payload_key]
            self.assertTrue(retained_dirs)
            victim = next(retained_dirs[0].rglob("maya-model-ds4.so"))
            victim.unlink()
            with mock.patch.dict(repo_identity.PINNED_RELEASE_PUBLIC_KEYS, {"maya-v2-release-2026": pub.hex()}, clear=False):
                f_ret, _ = check_legacy_retirement.inspect_installed_tree(
                    p_used, REPO_ROOT, canonical_version=VERSION, expected_package_hashes=bp_hashes, public_key=pub
                )
            self.assertTrue(any(f["kind"] == "missing_retained_release_file" for f in f_ret), f_ret)

    # ------------------------------------------------------------------
    # 16. P1 I01: Immutable generations, concurrent reader continuity & explicit UNCERTAIN_PUBLISH_STATE
    # ------------------------------------------------------------------

    def test_16_p1_i01_immutable_generations_atomic_switch_and_uncertain_publish_state(self) -> None:
        if os.name == "nt":
            self.skipTest("POSIX ELF staging test")
        with tempfile.TemporaryDirectory(prefix="maya-r9-i01-") as td:
            root = Path(td)
            out_dir = root / "pub_stage"
            _, seed, pub, plat, eng_bin = _stage_minimal_production_release(
                root, version=VERSION, packs=("cuda13",), tag="i01g1", out_dir=out_dir
            )
            self.assertTrue((out_dir / ".current-generation").is_file())

            # Concurrent reader thread polling index.json during allow_replace MUST NEVER see missing/invalid JSON!
            stop_ev = threading.Event()
            read_errors: List[str] = []

            def _reader() -> None:
                while not stop_ev.is_set():
                    try:
                        raw = (out_dir / "index.json").read_bytes()
                        doc = json.loads(raw.decode("utf-8"))
                        if "releases" not in doc:
                            read_errors.append("missing releases key")
                    except Exception as exc:
                        read_errors.append(str(exc))

            th = threading.Thread(target=_reader, daemon=True)
            th.start()
            try:
                _stage_minimal_production_release(
                    root, version=VERSION, packs=("cuda13",), seed=seed, pub=pub, tag="i01g2", out_dir=out_dir, allow_replace=True
                )
            finally:
                stop_ev.set()
                th.join(timeout=5.0)
            self.assertEqual(read_errors, [], f"I01: concurrent reader saw inconsistent index.json: {read_errors}")
            self.assertTrue((out_dir / ".generations").is_dir())

            # Post-switch _fsync_dir failure MUST raise explicit UNCERTAIN_PUBLISH_STATE (never swallowed)!
            real_fsync_dir = inst_mgr._fsync_dir
            fsync_hits = {"n": 0}

            def _fail_post_switch_fsync(d: Path, *args: Any, **kwargs: Any) -> Any:
                if d.resolve() == out_dir.resolve():
                    fsync_hits["n"] += 1
                    # Fail the fsync after index.json switch!
                    if fsync_hits["n"] >= 3:
                        raise OSError(errno.EIO, "simulated post-switch parent fsync EIO")
                return real_fsync_dir(d, *args, **kwargs)

            with mock.patch.object(inst_mgr, "_fsync_dir", side_effect=_fail_post_switch_fsync):
                with self.assertRaises(maya_core_release_pack.ReleasePackError) as ctx_unc:
                    _stage_minimal_production_release(
                        root, version=VERSION, packs=("cuda13",), seed=seed, pub=pub, tag="i01g3", out_dir=out_dir, allow_replace=True
                    )
            self.assertIn("UNCERTAIN_PUBLISH_STATE", str(ctx_unc.exception))

    # ------------------------------------------------------------------
    # 17. P1 N14: Strictly read-only verifier on pending rollback & concurrent activation
    # ------------------------------------------------------------------

    def test_17_p1_n14_strictly_readonly_verification_pending_rollback_and_concurrent_activation(self) -> None:
        if os.name == "nt":
            self.skipTest("POSIX ELF staging test")
        with tempfile.TemporaryDirectory(prefix="maya-r9-n14-") as td:
            root = Path(td)
            stage_v1, seed, pub, _, _ = _stage_minimal_production_release(root, version=VERSION, tag="n14v1")
            stage_v2, _, _, _, _ = _stage_minimal_production_release(root, version=VERSION, seed=seed, pub=pub, tag="n14v2")
            b1 = _create_signed_offline_bundle(stage_v1, root / "b1.zip", pub=pub, version=VERSION, pack_ids=["cuda13"], module_ids=list(maya_core_release_pack.IN_SCOPE_MODELS))
            b2 = _create_signed_offline_bundle(stage_v2, root / "b2.zip", pub=pub, version=VERSION, pack_ids=["cuda13"], module_ids=list(maya_core_release_pack.IN_SCOPE_MODELS))
            whl = _build_valid_wheel(root / f"maya_engine-{VERSION}-py3-none-any.whl", version=VERSION)
            bp_f, bp_hashes = check_legacy_retirement._inspect_built_package_with_hashes(REPO_ROOT, whl, VERSION)
            self.assertEqual(bp_f, [])

            pref = root / "prefix"
            ddir = root / "data"
            with zipfile.ZipFile(whl, "r") as zf:
                owned: Dict[str, str] = {}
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
            with mock.patch.dict(repo_identity.PINNED_RELEASE_PUBLIC_KEYS, {"maya-v2-release-2026": pub.hex()}, clear=False):
                mgr = inst_mgr.InstallManager(ddir, public_key=pub, production=True)
                mgr.install_from_bundle(b1, probe_binary=False)
                active_v1_bytes = mgr.active_release_path.read_bytes()
                mgr.install_from_bundle(b2, probe_binary=False)
                active_v2_bytes = mgr.active_release_path.read_bytes()
                # Seed a pending rollback journal via real InstallManager writer!
                with mgr._locked():
                    mgr._write_pending_commit_journal_locked(
                        targets=[],
                        active_prev_bytes=active_v1_bytes,
                        active_expected_sha=inst_mgr.sha256_bytes(active_v2_bytes),
                    )
            manifest = {
                "schema": 4,
                "version": VERSION,
                "platform": "linux",
                "prefix": str(pref),
                "data_dir": str(ddir),
                "bin_dir": str(root / "ext_bin"),
                "release_version": VERSION,
                "active_release": str(ddir / "active_release.json"),
                "owned_file_hashes": owned,
            }
            (pref / "install_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

            # Capture exact byte-for-byte before inventory!
            inv_before = _snapshot_tree_inventory(ddir)
            with mock.patch.dict(repo_identity.PINNED_RELEASE_PUBLIC_KEYS, {"maya-v2-release-2026": pub.hex()}, clear=False):
                with self.assertRaises(inst_mgr.PendingTransactionError):
                    mgr.verify_active_release_readonly(probe_binary=False)
                findings, _ = check_legacy_retirement.inspect_installed_tree(
                    pref, REPO_ROOT, canonical_version=VERSION, expected_package_hashes=bp_hashes, data_dir=ddir, public_key=pub
                )
            inv_after = _snapshot_tree_inventory(ddir)
            self.assertEqual(inv_before, inv_after, "N14: read-only verification MUST NOT mutate a single byte!")
            self.assertTrue(
                any(f["kind"] == "pending_transaction_incomplete" for f in findings),
                findings,
            )

            # Concurrent activation mid-verification detected & rejected!
            mgr.pending_commit_path.unlink()
            real_verify_inv = inst_mgr._verify_dir_inventory
            swapped = {"done": False}

            def _swap_active_mid_verify(*args: Any, **kwargs: Any) -> Any:
                out = real_verify_inv(*args, **kwargs)
                if not swapped["done"]:
                    swapped["done"] = True
                    mgr.active_release_path.write_bytes(active_v1_bytes)
                return out

            with (
                mock.patch.dict(repo_identity.PINNED_RELEASE_PUBLIC_KEYS, {"maya-v2-release-2026": pub.hex()}, clear=False),
                mock.patch.object(inst_mgr, "_verify_dir_inventory", side_effect=_swap_active_mid_verify),
            ):
                with self.assertRaises(inst_mgr.InstallError) as ctx_conc:
                    mgr.verify_active_release_readonly(probe_binary=False)
            self.assertIn("changed concurrently", str(ctx_conc.exception))

    # ------------------------------------------------------------------
    # 18. P1 N15: Structured JSON errors for stage options, pubkey & VERSION (zero tracebacks)
    # ------------------------------------------------------------------

    def test_18_p1_n15_structured_json_errors_for_stage_options_pubkey_and_version(self) -> None:
        with tempfile.TemporaryDirectory(prefix="maya-r9-n15-") as td:
            root = Path(td)
            bad_pk = root / "bad_pk.bin"
            bad_pk.write_bytes(b"\xff\xfe\xfd\x80")

            # 1) maya_core_cutover.py: --public-key without --staged-release-dir -> JSON error, nonzero, zero traceback!
            p1 = subprocess.run(
                [sys.executable, "-B", str(REPO_ROOT / "tools" / "maya_core_cutover.py"), "--public-key", str(bad_pk), "--json"],
                capture_output=True,
                text=True,
                timeout=30,
                check=False,
            )
            self.assertNotEqual(p1.returncode, 0)
            self.assertNotIn("Traceback", p1.stderr)
            d1 = json.loads(p1.stdout)
            self.assertFalse(d1["passed"])

            # 2) maya_core_cutover.py: invalid UTF-8 --public-key with --staged-release-dir -> JSON error, zero traceback!
            p2 = subprocess.run(
                [
                    sys.executable,
                    "-B",
                    str(REPO_ROOT / "tools" / "maya_core_cutover.py"),
                    "--staged-release-dir",
                    str(root / "stage"),
                    "--public-key",
                    str(bad_pk),
                    "--json",
                ],
                capture_output=True,
                text=True,
                timeout=30,
                check=False,
            )
            self.assertNotEqual(p2.returncode, 0)
            self.assertNotIn("Traceback", p2.stderr)
            d2 = json.loads(p2.stdout)
            self.assertFalse(d2["passed"])

            # 3) check_legacy_retirement.py: invalid UTF-8 VERSION -> JSON error, nonzero, zero traceback!
            bad_root = root / "bad_repo"
            bad_root.mkdir()
            (bad_root / "VERSION").write_bytes(b"\xff\xfe\x80")
            p3 = subprocess.run(
                [
                    sys.executable,
                    "-B",
                    str(REPO_ROOT / "tools" / "check_legacy_retirement.py"),
                    "--root",
                    str(bad_root),
                    "--installed-tree",
                    str(root),
                    "--json",
                ],
                capture_output=True,
                text=True,
                timeout=30,
                check=False,
            )
            self.assertNotEqual(p3.returncode, 0)
            self.assertNotIn("Traceback", p3.stderr)
            d3 = json.loads(p3.stdout)
            self.assertFalse(d3["passed"])

            # 4) check_legacy_retirement.py: broken --staged-release-dir -> JSON error, nonzero, zero traceback!
            p4 = subprocess.run(
                [
                    sys.executable,
                    "-B",
                    str(REPO_ROOT / "tools" / "check_legacy_retirement.py"),
                    "--root",
                    str(REPO_ROOT),
                    "--staged-release-dir",
                    str(root / "nonexistent_stage"),
                    "--json",
                ],
                capture_output=True,
                text=True,
                timeout=30,
                check=False,
            )
            self.assertNotEqual(p4.returncode, 0)
            self.assertNotIn("Traceback", p4.stderr)
            d4 = json.loads(p4.stdout)
            self.assertFalse(d4["passed"])

            # 5) check_legacy_retirement.py: --public-key without verification target -> JSON error!
            p5 = subprocess.run(
                [
                    sys.executable,
                    "-B",
                    str(REPO_ROOT / "tools" / "check_legacy_retirement.py"),
                    "--root",
                    str(REPO_ROOT),
                    "--public-key",
                    str(bad_pk),
                    "--json",
                ],
                capture_output=True,
                text=True,
                timeout=30,
                check=False,
            )
            self.assertNotEqual(p5.returncode, 0)
            self.assertNotIn("Traceback", p5.stderr)
            d5 = json.loads(p5.stdout)
            self.assertFalse(d5["passed"])

    # ------------------------------------------------------------------
    # 19. P1 N16: Invalid old config isolated per-entry in /api/models while sibling lists cleanly
    # ------------------------------------------------------------------

    def test_19_p1_n16_invalid_legacy_config_isolated_per_entry_in_api_models(self) -> None:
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

        with tempfile.TemporaryDirectory(prefix="maya-r9-n16-") as td:
            root = Path(td)
            data_dir = root / "data"
            cfg_dir = root / "configs"
            models_dir = root / "models"
            data_dir.mkdir(parents=True)
            cfg_dir.mkdir(parents=True)
            models_dir.mkdir(parents=True)
            q4_file = _make_gguf(models_dir / "qwen4.gguf", arch="qwen3moe", name="Qwen4")

            # Valid sibling config
            config_store.save_config(
                cfg_dir / "valid_q4.json",
                {"model_id": "qwen4moe", "model_path": str(q4_file), "backend": "cpu"},
                strict_scope=True,
            )
            # Legacy invalid config with disallowed --ablate-layer 0!
            config_store.save_config(
                cfg_dir / "old_invalid.json",
                {
                    "model_id": "qwen4moe",
                    "model_path": str(q4_file),
                    "backend": "cpu",
                    "args": ["--ablate-layer", "0"],
                },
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
                self.assertIn("valid_q4.json", by_file)
                self.assertIn("old_invalid.json", by_file)
                self.assertTrue(by_file["valid_q4.json"]["ok"])
                self.assertIn("command", by_file["valid_q4.json"])
                self.assertFalse(by_file["old_invalid.json"]["ok"])
                self.assertIn("ablate", by_file["old_invalid.json"]["error"].lower())

                # Strict validation on settings save via POST /api/models/settings still rejects ablate_layer=0!
                conn2 = http.client.HTTPConnection("127.0.0.1", port, timeout=10.0)
                try:
                    payload = json.dumps({
                        "file": "valid_q4.json",
                        "expected_revision": by_file["valid_q4.json"]["revision"],
                        "settings": {"ablate_layer": 0},
                    }).encode("utf-8")
                    conn2.request(
                        "POST",
                        "/api/models/settings",
                        body=payload,
                        headers={"Host": f"127.0.0.1:{port}", "Content-Type": "application/json"},
                    )
                    resp2 = conn2.getresponse()
                    resp2.read()
                finally:
                    conn2.close()
                self.assertEqual(resp2.status, 400)
            finally:
                srv.shutdown()
                srv.server_close()
                th.join(timeout=5.0)

    # ------------------------------------------------------------------
    # 20. P2 A16 + L1 P2-01: Unified extra-key rejection, real build-installer.sh, duplicate TAR & size cap
    # ------------------------------------------------------------------

    def test_20_p2_a16_l1_p201_unified_extra_key_rejection_authentic_wrapper_and_bounded_verify(self) -> None:
        if os.name == "nt":
            self.skipTest("POSIX ELF / shell installer test")
        with tempfile.TemporaryDirectory(prefix="maya-r9-a16-") as td:
            root = Path(td)
            stage_dir, seed, pub, _, eng_bin = _stage_minimal_production_release(root, version=VERSION, tag="a16r9")
            real_bundle = _create_signed_offline_bundle(
                stage_dir, root / "release-bundle.zip", pub=pub, version=VERSION, pack_ids=["cuda13"], module_ids=list(maya_core_release_pack.IN_SCOPE_MODELS)
            )

            # 1) Extra artifact row in bundle_manifest.json (with NO extra ZIP member!) AND extra top-level key
            #    BOTH rejected identically by inspect_bundle_release_plan AND install_from_bundle!
            bad_bundle_top = root / "extra_top_key_bundle.zip"
            bad_bundle_row = root / "extra_art_row_bundle.zip"
            with zipfile.ZipFile(real_bundle, "r") as zin, zipfile.ZipFile(bad_bundle_top, "w", compression=zipfile.ZIP_DEFLATED) as zout:
                for info in zin.infolist():
                    raw = zin.read(info.filename)
                    if info.filename == "bundle_manifest.json":
                        mdoc = json.loads(raw.decode("utf-8"))
                        mdoc["unexpected_top_key"] = "rogue"
                        raw = json.dumps(mdoc, indent=2, sort_keys=True).encode("utf-8")
                    zout.writestr(info.filename, raw)
            with zipfile.ZipFile(real_bundle, "r") as zin, zipfile.ZipFile(bad_bundle_row, "w", compression=zipfile.ZIP_DEFLATED) as zout:
                for info in zin.infolist():
                    raw = zin.read(info.filename)
                    if info.filename == "bundle_manifest.json":
                        mdoc = json.loads(raw.decode("utf-8"))
                        # Duplicate an existing archive under an unselected artifact key (ZERO extra ZIP members!)
                        first_art = dict(mdoc["artifacts"][0])
                        first_art["kind"] = "extra_kind"
                        first_art["id"] = "rogue_row"
                        mdoc["artifacts"].append(first_art)
                        raw = json.dumps(mdoc, indent=2, sort_keys=True).encode("utf-8")
                    zout.writestr(info.filename, raw)
            mgr = inst_mgr.InstallManager(root / "data_a16", public_key=pub, production=True)
            with mock.patch.dict(repo_identity.PINNED_RELEASE_PUBLIC_KEYS, {"maya-v2-release-2026": pub.hex()}, clear=False):
                for bad_b in (bad_bundle_top, bad_bundle_row):
                    with self.assertRaises(inst_mgr.InstallError):
                        mgr.inspect_bundle_release_plan(bad_b, public_key=pub, verify_member_digests=True)
                    with self.assertRaises(inst_mgr.InstallError):
                        mgr.install_from_bundle(bad_b, probe_binary=False)

            # 2) Build REAL signed Linux installer via packaging/linux/build-installer.sh -> FULL approval!
            real_sh = _build_real_signed_linux_installer(
                root, bundle_zip=real_bundle, seed=seed, pub=pub, out_sh=root / f"MayaEngine-{VERSION}-linux-x86_64.sh"
            )
            good_ver = subprocess.CompletedProcess([str(eng_bin), "--version"], 0, f"maya-core {VERSION}\n", "")
            with (
                mock.patch.dict(repo_identity.PINNED_RELEASE_PUBLIC_KEYS, {"maya-v2-release-2026": pub.hex()}, clear=False),
                mock.patch("tools.check_version_consistency.subprocess.run", return_value=good_ver),
            ):
                res_ok = check_version_consistency.check_version_consistency(
                    REPO_ROOT,
                    staged_release_dir=stage_dir,
                    core_bin=eng_bin,
                    linux_installer_path=real_sh,
                    release_gate=True,
                    require_distribution_approval=True,
                )
            self.assertTrue(res_ok["passed"], res_ok["findings"])
            self.assertTrue(res_ok["installer_approved"])
            self.assertTrue(res_ok["distribution_approved"])
            self.assertTrue(res_ok["release_approved"])

            # 3) Oversized outer installer rejected cleanly BEFORE loading whole file into RAM!
            _, f_cap = check_version_consistency._inspect_linux_installer_bounded(
                real_sh,
                VERSION,
                root=REPO_ROOT,
                staged_index_canon_sha=check_version_consistency._canonical_index_sha256(
                    (stage_dir / "index.json").read_bytes(), REPO_ROOT
                ),
                require_production=True,
                public_key=pub,
                max_outer_bytes=1024,
            )
            self.assertTrue(
                any(e.get("surface") == "linux_installer:size" and "bounded" in str(e.get("error", "")) for e in f_cap),
                f_cap,
            )

            # 4) Duplicate TAR member inside authentic wrapper -> REJECTED!
            marker = b"\n__MAYA_PAYLOAD_BELOW__\n"
            raw_sh = real_sh.read_bytes()
            m_idx = raw_sh.find(marker)
            hdr_part = raw_sh[:m_idx].decode("utf-8")
            # Build tar.gz with duplicate install.py!
            dup_tar_buf = io.BytesIO()
            with tarfile.open(fileobj=dup_tar_buf, mode="w:gz") as tf:
                for _i in range(2):
                    ib = (REPO_ROOT / "packaging" / "linux" / "install.py").read_bytes()
                    ti = tarfile.TarInfo("install.py")
                    ti.size = len(ib)
                    tf.addfile(ti, io.BytesIO(ib))
                bb = real_bundle.read_bytes()
                tb = tarfile.TarInfo("release-bundle.zip")
                tb.size = len(bb)
                tf.addfile(tb, io.BytesIO(bb))
            dup_payload = dup_tar_buf.getvalue()
            dup_sha = hashlib.sha256(dup_payload).hexdigest()
            import re as _re

            dup_hdr = _re.sub(
                r'^EXPECTED_PAYLOAD_SHA256="[0-9a-fA-F]{64}"',
                f'EXPECTED_PAYLOAD_SHA256="{dup_sha}"',
                hdr_part,
                flags=_re.MULTILINE,
            ).encode("utf-8")
            dup_sh = root / f"MayaEngine-{VERSION}-dup.sh"
            dup_bytes = dup_hdr + marker + dup_payload
            dup_sh.write_bytes(dup_bytes)
            (root / f"{dup_sh.name}.sig").write_text(
                crypto.sign_ed25519(seed, dup_bytes, force_pure_python=True).hex() + "\n", encoding="ascii"
            )
            with (
                mock.patch.dict(repo_identity.PINNED_RELEASE_PUBLIC_KEYS, {"maya-v2-release-2026": pub.hex()}, clear=False),
                mock.patch("tools.check_version_consistency.subprocess.run", return_value=good_ver),
            ):
                res_dup = check_version_consistency.check_version_consistency(
                    REPO_ROOT,
                    staged_release_dir=stage_dir,
                    core_bin=eng_bin,
                    linux_installer_path=dup_sh,
                    release_gate=True,
                    require_distribution_approval=True,
                )
            self.assertFalse(res_dup["installer_approved"])
            self.assertTrue(any("duplicate" in str(f).lower() for f in res_dup["findings"]), res_dup["findings"])

    # ------------------------------------------------------------------
    # 21. P2 A28: Direct wheel identification BEFORE extraction & 4-consumer parity
    # ------------------------------------------------------------------

    def test_21_p2_a28_direct_wheel_identification_and_four_consumer_parity(self) -> None:
        if os.name == "nt":
            self.skipTest("POSIX ELF staging test")
        with tempfile.TemporaryDirectory(prefix="maya-r9-a28-") as td:
            root = Path(td)
            # Three identical samples tested across ALL 4 public consumer paths:
            #   (a) valid direct wheel (with RECORD self-row)
            #   (b) direct wheel missing RECORD self-row -> MUST FAIL everywhere!
            #   (c) direct wheel with extra non-Python sibling extra.txt -> MUST FAIL everywhere!
            w_good = _build_valid_wheel(root / "good" / f"maya_engine-{VERSION}-py3-none-any.whl", version=VERSION)
            w_noself = _build_valid_wheel(
                root / "noself" / f"maya_engine-{VERSION}-py3-none-any.whl", version=VERSION, include_record_self_row=False
            )
            w_extra = _build_valid_wheel(
                root / "extra" / f"maya_engine-{VERSION}-py3-none-any.whl",
                version=VERSION,
                extra_entries={"extra_non_python.txt": b"rogue"},
            )

            # Consumer 1: validate_app_zip / validate_wheel_zip
            for wp, want_ok in ((w_good, True), (w_noself, False), (w_extra, False)):
                with zipfile.ZipFile(wp, "r") as zf:
                    r_app = validate_app_zip(zf, label=wp.name, expected_version=VERSION, is_wheel_file=True)
                    r_auto = validate_app_zip(zf, label="renamed.zip", expected_version=VERSION)  # auto-detected via *.dist-info/!
                self.assertEqual(r_app["ok"], want_ok, f"A28 validate_app_zip({wp.name}): {r_app}")
                self.assertEqual(r_auto["ok"], want_ok, f"A28 auto-detected wheel({wp.name}): {r_auto}")

            # Consumer 2: check_legacy_retirement._inspect_built_package
            self.assertEqual(check_legacy_retirement._inspect_built_package(REPO_ROOT, w_good, VERSION), [])
            self.assertTrue(check_legacy_retirement._inspect_built_package(REPO_ROOT, w_noself, VERSION))
            self.assertTrue(check_legacy_retirement._inspect_built_package(REPO_ROOT, w_extra, VERSION))

            # Consumer 3 & 4: maya_core_release_pack.verify_staging_dir AND InstallManager direct-wheel extraction!
            # Stage genuine production release, then swap app archive to raw .whl directly!
            stage_whl, seed, pub, plat, eng_bin = _stage_minimal_production_release(
                root, version=VERSION, packs=("cuda13",), tag="a28_good"
            )
            gen_whl_init = maya_core_release_pack.resolve_stage_generation_dir(stage_whl)
            idx_good = json.loads((gen_whl_init / "index.json").read_text(encoding="utf-8"))
            old_app_fname = str(idx_good["app"][VERSION]["filename"])
            (gen_whl_init / old_app_fname).unlink()
            if (stage_whl / old_app_fname).exists():
                (stage_whl / old_app_fname).unlink()
            direct_whl_name = f"maya_engine-{VERSION}-py3-none-any.whl"

            def _repoint_stage_app(sdir: Path, whl_src: Path) -> Tuple[Any, Path]:
                gdir = maya_core_release_pack.resolve_stage_generation_dir(sdir)
                dst_w = gdir / direct_whl_name
                shutil.copy2(whl_src, dst_w)
                wbytes = dst_w.read_bytes()
                with zipfile.ZipFile(dst_w, "r") as wzf:
                    w_entries = sorted(n for n in wzf.namelist() if not n.endswith("/"))
                idx_d = json.loads((gdir / "index.json").read_text(encoding="utf-8"))
                idx_d["app"][VERSION]["filename"] = direct_whl_name
                idx_d["app"][VERSION]["sha256"] = hashlib.sha256(wbytes).hexdigest()
                idx_d["app"][VERSION]["size"] = len(wbytes)
                idx_d["app"][VERSION]["entries"] = w_entries
                idx_d["app"][VERSION]["urls"] = [f"https://github.com/mw00/MayaEngine/releases/download/v{VERSION}/{direct_whl_name}"]
                idx_d.pop("signature", None)
                s_idx = crypto.sign_index(idx_d, seed, force_pure_python=True)
                rendered_idx = maya_core_release_pack.render_index_json(s_idx)
                (gdir / "index.json").write_bytes(rendered_idx)
                (gdir / "index.json.sig").write_text(str(s_idx["signature"]) + "\n", encoding="ascii")
                if gdir != sdir:
                    shutil.copy2(whl_src, sdir / direct_whl_name)
                    (sdir / "index.json").write_bytes(rendered_idx)
                    (sdir / "index.json.sig").write_text(str(s_idx["signature"]) + "\n", encoding="ascii")
                good_ver_a28 = subprocess.CompletedProcess([str(eng_bin), "--version"], 0, f"maya-core {VERSION}\n", "")
                with (
                    mock.patch.dict(repo_identity.PINNED_RELEASE_PUBLIC_KEYS, {"maya-v2-release-2026": pub.hex()}, clear=False),
                    mock.patch("tools.check_version_consistency.subprocess.run", return_value=good_ver_a28),
                ):
                    vr = maya_core_release_pack.verify_staging_dir(
                        sdir,
                        pub.hex(),
                        production=True,
                        ed25519_backend="pure",
                        enforce_version_consistency=True,
                        core_bin=eng_bin,
                    )
                return vr, dst_w

            # (a) Valid direct wheel passes BOTH verify_staging_dir AND InstallManager.install_from_bundle!
            vr_good, _ = _repoint_stage_app(stage_whl, w_good)
            self.assertTrue(vr_good.ok, vr_good.errors)
            b_good = _create_signed_offline_bundle(
                stage_whl, root / "b_a28_good.zip", pub=pub, version=VERSION, pack_ids=["cuda13"], module_ids=list(maya_core_release_pack.IN_SCOPE_MODELS)
            )
            with mock.patch.dict(repo_identity.PINNED_RELEASE_PUBLIC_KEYS, {"maya-v2-release-2026": pub.hex()}, clear=False):
                res_good = inst_mgr.InstallManager(root / "data_a28_good", public_key=pub, production=True).install_from_bundle(
                    b_good, probe_binary=False
                )
            self.assertEqual(res_good.release_version, VERSION)

            # (b) Direct wheel missing RECORD self-row AND (c) direct wheel with extra non-Python sibling
            #     MUST FAIL in BOTH verify_staging_dir AND InstallManager direct-wheel extraction!
            for label, bad_whl in (("noself", w_noself), ("extra", w_extra)):
                s_bad = root / f"stage_a28_{label}"
                shutil.copytree(stage_whl, s_bad)
                vr_bad, _ = _repoint_stage_app(s_bad, bad_whl)
                self.assertFalse(vr_bad.ok, f"A28 verify_staging_dir MUST reject {label}")
                b_bad = _create_signed_offline_bundle(
                    s_bad, root / f"b_a28_{label}.zip", pub=pub, version=VERSION, pack_ids=["cuda13"], module_ids=list(maya_core_release_pack.IN_SCOPE_MODELS)
                )
                with mock.patch.dict(repo_identity.PINNED_RELEASE_PUBLIC_KEYS, {"maya-v2-release-2026": pub.hex()}, clear=False):
                    with self.assertRaises(inst_mgr.InstallError, msg=f"A28 InstallManager MUST reject direct wheel {label}"):
                        inst_mgr.InstallManager(root / f"data_a28_{label}", public_key=pub, production=True).install_from_bundle(
                            b_bad, probe_binary=False
                        )

            # Unpacked directory check parity: extra non-Python file outside maya_app/ rejected!
            unpacked = root / "unpacked_extra"
            with zipfile.ZipFile(w_good, "r") as zf:
                zf.extractall(unpacked)
            self.assertTrue(validate_app_directory(unpacked, expected_version=VERSION)["ok"])
            (unpacked / "extra_non_python.txt").write_bytes(b"rogue")
            self.assertFalse(validate_app_directory(unpacked, expected_version=VERSION)["ok"])

    # ------------------------------------------------------------------
    # 22. Evidence polish: actual completed probe_results & verified_modules
    # ------------------------------------------------------------------

    def test_22_probe_evidence_records_actual_executed_checks_and_verified_modules(self) -> None:
        if os.name == "nt":
            self.skipTest("POSIX ELF staging test")
        with tempfile.TemporaryDirectory(prefix="maya-r9-probe-") as td:
            root = Path(td)
            stage_dir, _seed, pub, _, _ = _stage_minimal_production_release(root, version=VERSION, tag="probe_r9")
            bundle = _create_signed_offline_bundle(
                stage_dir,
                root / "bundle.zip",
                pub=pub,
                version=VERSION,
                pack_ids=["cuda13"],
                module_ids=list(maya_core_release_pack.IN_SCOPE_MODELS),
            )

            with mock.patch.dict(repo_identity.PINNED_RELEASE_PUBLIC_KEYS, {"maya-v2-release-2026": pub.hex()}, clear=False):
                # 1) probe_binary=False -> probe_results explicitly records probes_executed=False & empty verified_modules!
                mgr1 = inst_mgr.InstallManager(root / "data_noprobe", public_key=pub, production=True)
                r_no = mgr1.install_from_bundle(bundle, probe_binary=False)
                self.assertIsNotNone(r_no.probe_results)
                assert r_no.probe_results is not None
                self.assertFalse(r_no.probe_results["probes_executed"])
                self.assertFalse(r_no.probe_results["core_version_probed"])
                self.assertEqual(r_no.probe_results["verified_modules"], [])

                # 2) probe_binary=True -> probe_results records actual completed core probe, packs, & sorted verified modules!
                mgr2 = inst_mgr.InstallManager(root / "data_probed", public_key=pub, production=True)
                probed_mods: List[str] = []

                def _fake_mod_hook(kind: str, item_id: str, ver: str, target_dir: Path) -> bool:
                    if kind == "module":
                        probed_mods.append(item_id)
                    return True

                def _fake_bin_probe(binary: Path, args: Sequence[str], **kwargs: Any) -> str:
                    arg_list = list(args)
                    if "--module-check" in arg_list:
                        idx_mc = arg_list.index("--module-check")
                        mpath = Path(arg_list[idx_mc + 1])
                        if "--expected-module" in arg_list:
                            mid_guess = mpath.name
                            mods_payload = [{"id": mid_guess, "ok": True}]
                        else:
                            mods_payload = [{"id": m, "ok": True} for m in sorted(maya_core_release_pack.IN_SCOPE_MODELS)]
                        return json.dumps({
                            "ok": True,
                            "mode": "installed_dir",
                            "verified_dir": str(mpath),
                            "expected_dir": str(mpath),
                            "modules": mods_payload,
                        })
                    if "--packs" in arg_list:
                        return "cuda13\n"
                    return f"maya-core {VERSION}\n"

                with (
                    mock.patch.object(inst_mgr, "_run_binary_probe", side_effect=_fake_bin_probe),
                    mock.patch.object(inst_mgr, "probe_native_binary", return_value="cuda13\n"),
                ):
                    r_yes = mgr2.install_from_bundle(bundle, probe_binary=True, module_check_hook=_fake_mod_hook)
                self.assertIsNotNone(r_yes.probe_results)
                assert r_yes.probe_results is not None
                self.assertTrue(r_yes.probe_results["probes_executed"])
                # Default packer requests --packs (not --version), so core_version_probed MUST stay False!
                self.assertFalse(r_yes.probe_results["core_version_probed"])
                self.assertTrue(r_yes.probe_results["core_packs_probed"])
                self.assertEqual(r_yes.probe_results["probed_packs"], ["cuda13"])
                self.assertTrue(r_yes.probe_results["module_checks_executed"])
                self.assertEqual(r_yes.probe_results["verified_modules"], sorted(maya_core_release_pack.IN_SCOPE_MODELS))
                self.assertEqual(sorted(probed_mods), sorted(maya_core_release_pack.IN_SCOPE_MODELS))


if __name__ == "__main__":
    unittest.main()
