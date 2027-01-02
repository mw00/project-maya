#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Spec: docs/maya-core/spec/test-runner.md
"""Phase 5A Application Hardening Round 7 Regression Suite.

Covers all 27 remaining findings from Round 6 (12 P0, 12 P1, 3 P2):
  P0: N07, A02, A03 (Win verified on Windows 11 host + PS structural), A04, A06, A13, A18,
      A23, A30, L1 P0-02, L1 P0-04, L1 P0-05
  P1: N08, A07, A17, A22, A24, A25, A29, L1 P1-01, L1 P1-02, L1 P1-05, L1 P1-08, N04
  P2: A16 + L1 P2-01, A28, N05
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
import time
import unittest
import warnings
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from maya_app import cli, config_store, launch, paths as maya_paths, registry  # noqa: E402
from maya_app.install import bootstrap, crypto, manager as inst_mgr, release_index as ri, repo_identity  # noqa: E402
from maya_app.resources import (  # noqa: E402
    REQUIRED_APP_PYTHON_MODULES,
    REQUIRED_LOCALE_FILES,
    REQUIRED_MODEL_MANIFESTS,
    REQUIRED_WEB_RESOURCES,
    validate_app_zip,
    validate_wheel_zip,
)
from maya_app.serve import engine_process, http_server, models_control, supervisor  # noqa: E402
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
_load_windows_launcher_module = _r9._load_launcher_pyw_module

linux_install = _load_linux_install_module()


VERSION = (REPO_ROOT / "VERSION").read_text(encoding="utf-8").strip()


def _make_gguf(path: Path, *, arch: str = "qwen3moe", extra_kv: Optional[Mapping[str, Any]] = None) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    kvs: List[Tuple[str, Any]] = [("general.architecture", arch)]
    if extra_kv:
        kvs.extend(extra_kv.items())

    def _s(v: str) -> bytes:
        b = v.encode("utf-8")
        return struct.pack("<Q", len(b)) + b

    buf = bytearray(b"GGUF" + struct.pack("<IQQ", 3, 0, len(kvs)))
    for k, v in kvs:
        buf += _s(k)
        if isinstance(v, str):
            buf += struct.pack("<I", 8) + _s(v)
        else:
            buf += struct.pack("<II", 4, int(v))
    path.write_bytes(bytes(buf))
    return path


def _make_safetensors(path: Path, header: Mapping[str, Any], payload_len: int = 8) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    hdr_b = json.dumps(header, sort_keys=True).encode("utf-8")
    path.write_bytes(struct.pack("<Q", len(hdr_b)) + hdr_b + (b"\x00" * payload_len))
    return path


def _make_complete_wheel(
    out_path: Path,
    *,
    version: str = VERSION,
    dist_name: str = "maya-engine",
    include_wheel: bool = True,
    include_record: bool = True,
    corrupt_record: bool = False,
    extra_py_member: Optional[str] = None,
) -> Path:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    di = f"maya_engine-{version}.dist-info"
    rec_rows: List[str] = []
    with zipfile.ZipFile(out_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        def _add(arc: str, data: bytes) -> None:
            zf.writestr(arc, data)
            hb = base64.urlsafe_b64encode(hashlib.sha256(data).digest()).rstrip(b"=").decode("ascii")
            rec_rows.append(f"{arc},sha256={hb},{len(data)}")

        for rp in REQUIRED_APP_PYTHON_MODULES:
            rel = f"maya_app/{rp}"
            raw = (REPO_ROOT / rel).read_bytes()
            if rp == "__init__.py" and version != VERSION:
                raw = raw.decode("utf-8").replace(f'__version__ = "{VERSION}"', f'__version__ = "{version}"').encode("utf-8")
            _add(rel, raw)
        for mid in REQUIRED_MODEL_MANIFESTS:
            rel = f"maya_app/resources/models/{mid}/manifest.json"
            _add(rel, (REPO_ROOT / rel).read_bytes())
        for wrel in REQUIRED_WEB_RESOURCES:
            rel = f"maya_app/web/{wrel}"
            _add(rel, (REPO_ROOT / rel).read_bytes())
        for lf in REQUIRED_LOCALE_FILES:
            rel = f"maya_app/locales/{lf}"
            _add(rel, (REPO_ROOT / rel).read_bytes())
        if extra_py_member:
            _add(extra_py_member, b"EXTRA = True\n")
        _add(f"{di}/METADATA", f"Metadata-Version: 2.1\nName: {dist_name}\nVersion: {version}\n".encode("utf-8"))
        if include_wheel:
            _add(f"{di}/WHEEL", b"Wheel-Version: 1.0\nGenerator: bdist_wheel\nRoot-Is-Purelib: true\nTag: py3-none-any\n")
        _add(
            f"{di}/entry_points.txt",
            b"[console_scripts]\nmaya = maya_app.launch:main\n\n[gui_scripts]\nmaya-gui = maya_app.launch:gui_main\n",
        )
        if include_record:
            if corrupt_record and rec_rows:
                rec_rows[0] = rec_rows[0].replace("sha256=", "sha256=BAD")
            rec_rows.append(f"{di}/RECORD,,")
            zf.writestr(f"{di}/RECORD", ("\n".join(rec_rows) + "\n").encode("utf-8"))
    return out_path


def _make_5b_faithful_probe_stub(path: Path, *, version: str = "2.0.0", reply_override: Optional[str] = None) -> Path:
    """Native probe stub faithfully matching 5B inspect.cpp:2762-3065 basename + direct-child lib + JSON contract."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if reply_override is not None:
        script = (
            f"#!{sys.executable}\n"
            "import sys\n"
            "args = sys.argv[1:]\n"
            f"if args == ['--version']: print('maya-core {version}'); sys.exit(0)\n"
            "if args == ['--packs']: print('cpu cuda13'); sys.exit(0)\n"
            f"print({reply_override!r})\n"
            "sys.exit(0)\n"
        )
    else:
        script = (
            f"#!{sys.executable}\n"
            "import json, pathlib, sys\n"
            "args = sys.argv[1:]\n"
            f"if args == ['--version']: print('maya-core {version}'); sys.exit(0)\n"
            "if args == ['--packs']: print('cpu cuda13'); sys.exit(0)\n"
            "if len(args) == 3 and args[0] == '--module-check' and args[2] == '--json':\n"
            "    raw_dir = args[1]\n"
            "    p = pathlib.Path(raw_dir)\n"
            "    abs_p = p.resolve()\n"
            "    if not (abs_p / 'production-catalogue.json').is_file():\n"
            "        print(json.dumps({'ok': False, 'mode': 'installed_dir', 'expected_dir': raw_dir, 'verified_dir': str(abs_p), 'modules': [], 'error': 'missing production-catalogue.json'}))\n"
            "        sys.exit(1)\n"
            "    mods_out = []\n"
            "    for mid in ('ds4', 'glm53', 'hy4', 'ik2', 'nemochonk', 'qwen4moe'):\n"
            "        ok_m = (abs_p / mid / 'manifest.json').is_file() and (abs_p / mid / f'maya-model-{mid}.so').is_file()\n"
            "        mods_out.append({'ok': ok_m, 'id': mid})\n"
            "    all_ok = all(m['ok'] for m in mods_out)\n"
            "    print(json.dumps({'ok': all_ok, 'mode': 'installed_dir', 'expected_dir': raw_dir, 'verified_dir': str(abs_p), 'modules': mods_out, 'error': '' if all_ok else 'missing module'}))\n"
            "    sys.exit(0 if all_ok else 1)\n"
            "if len(args) == 5 and args[0] == '--module-check' and args[2] == '--expected-module' and args[4] == '--json':\n"
            "    raw_dir, exp = args[1], args[3]\n"
            "    p = pathlib.Path(raw_dir)\n"
            "    abs_p = p.resolve()\n"
            "    dir_id = abs_p.name\n"
            "    lib_path = abs_p / f'maya-model-{dir_id}.so'\n"
            "    if dir_id != exp or not (abs_p / 'manifest.json').is_file() or not lib_path.is_file():\n"
            "        print(json.dumps({'ok': False, 'mode': 'installed_dir', 'expected_dir': raw_dir, 'verified_dir': str(abs_p), 'modules': [], 'error': f'basename/lib mismatch dir_id={dir_id!r} exp={exp!r}'}))\n"
            "        sys.exit(1)\n"
            "    print(json.dumps({'ok': True, 'mode': 'installed_dir', 'expected_dir': raw_dir, 'verified_dir': str(abs_p), 'modules': [{'ok': True, 'id': dir_id}], 'error': ''}))\n"
            "    sys.exit(0)\n"
            "sys.stderr.write('bad args\\n')\n"
            "sys.exit(2)\n"
        )
    path.write_text(script, encoding="utf-8")
    if os.name != "nt":
        os.chmod(path, 0o755)
    return path


def _make_signed_v2_bundle_r7(
    root: Path,
    *,
    version: str = "2.0.0",
    modules: Sequence[str] = ri.IN_SCOPE_MODELS,
    packs: Sequence[str] = ("cuda13",),
    priv_key: Optional[bytes] = None,
    pub_key: Optional[bytes] = None,
    key_id: str = "maya-v2-release-2026",
    include_app: bool = True,
    app_marker_tag: str = "",
    pin_test_key_in_app: bool = False,
    core_script: Optional[Path] = None,
) -> Dict[str, Any]:
    if priv_key is None or pub_key is None:
        priv_key, pub_key = crypto.generate_ed25519_keypair(force_pure_python=True)
    plat = ri.current_platform_id()
    art_dir = root / f"arts_{version}_{abs(hash((tuple(modules), tuple(packs), include_app, app_marker_tag))) % 100000}"
    art_dir.mkdir(parents=True, exist_ok=True)
    exe_name = "maya-core.exe" if plat.startswith("windows-") else "maya-core"
    lib_ext = ".dll" if plat.startswith("windows-") else (".dylib" if plat.startswith("macos-") else ".so")
    magic = b"MZ\x90\x00" if plat.startswith("windows-") else (b"\xcf\xfa\xed\xfe" if plat.startswith("macos-") else b"\x7fELF")

    core_zip = art_dir / f"maya-core-{version}-{plat}.zip"
    cman = json.dumps(
        {
            "schema": 1,
            "version": version,
            "platform": plat,
            "channel": "production",
            "abi": {"major": 1, "minor": 0},
            "entrypoint": exe_name,
            "probe_args": ["--packs"],
        },
        sort_keys=True,
    ).encode("utf-8")
    with zipfile.ZipFile(core_zip, "w") as zf:
        zi = zipfile.ZipInfo(exe_name)
        zi.external_attr = 0o100755 << 16
        if core_script is not None:
            zf.writestr(zi, core_script.read_bytes())
        else:
            zf.writestr(zi, magic + b"\x02\x01\x01\x00" + b"\x00" * 64)
        zf.writestr("core_manifest.json", cman)
        zf.writestr("LICENSE", (REPO_ROOT / "LICENSE").read_bytes())
        zf.writestr("LICENSES.md", (REPO_ROOT / "LICENSES.md").read_bytes())
    core_sha = crypto.sha256_file(core_zip)
    url_base = f"https://github.com/mw00/MayaEngine/releases/download/v{version}"
    core_entries = {
        version: {
            "version": version,
            "platform": plat,
            "filename": core_zip.name,
            "entrypoint": exe_name,
            "probe_args": ["--packs"],
            "abi": {"major": 1, "minor": 0},
            "url": f"{url_base}/{core_zip.name}",
            "urls": [f"{url_base}/{core_zip.name}"],
            "sha256": core_sha,
            "size": core_zip.stat().st_size,
        }
    }

    pack_entries: Dict[str, Dict[str, Any]] = {}
    pack_zips: Dict[str, Path] = {}
    for pid in packs:
        pzip = art_dir / f"maya-pack-{pid}-{version}-{plat}.zip"
        lib_name = f"maya-backend-{pid}{lib_ext}"
        pm = json.dumps(
            {
                "schema": 1,
                "id": pid,
                "version": version,
                "platform": plat,
                "vendor": ri.backend_vendor_for(pid),
                "backend_abi_major": 1,
                "library": lib_name,
            },
            sort_keys=True,
        ).encode("utf-8")
        with zipfile.ZipFile(pzip, "w") as zf:
            zf.writestr(f"packs/{pid}/{lib_name}", magic + b"\x02\x01\x01\x00" + b"\x00" * 64)
            zf.writestr(f"packs/{pid}/pack_manifest.json", pm)
        pack_zips[pid] = pzip
        pack_entries[pid] = {
            version: {
                "id": pid,
                "version": version,
                "platform": plat,
                "vendor": ri.backend_vendor_for(pid),
                "backend_abi_major": 1,
                "library": f"packs/{pid}/{lib_name}",
                "filename": pzip.name,
                "url": f"{url_base}/{pzip.name}",
                "urls": [f"{url_base}/{pzip.name}"],
                "sha256": crypto.sha256_file(pzip),
                "size": pzip.stat().st_size,
            }
        }

    all_cat_mods = list(dict.fromkeys(list(modules) + list(ri.IN_SCOPE_MODELS)))
    mod_entries: Dict[str, Dict[str, Any]] = {}
    mod_zips: Dict[str, Path] = {}
    for mid in all_cat_mods:
        mzip = art_dir / f"maya-module-{mid}-{version}-{plat}.zip"
        mlib = f"maya-model-{mid}{lib_ext}"
        mdoc = json.loads((REPO_ROOT / "maya_app" / "resources" / "models" / mid / "manifest.json").read_text(encoding="utf-8"))
        cspec = next(e for e in ri.PRODUCTION_CATALOGUE_DOC["models"] if e["id"] == mid)
        mdoc.update({
            "module_version": cspec["module_version"],
            "formats": list(cspec["formats"]),
            "gguf_architecture": list(cspec["gguf_architecture"]),
            "hf_model_types": list(cspec["hf_model_types"]),
            "build_id": f"{version}-r7-{mid}",
        })
        mraw = json.dumps(mdoc, sort_keys=True).encode("utf-8")
        with zipfile.ZipFile(mzip, "w") as zf:
            zf.writestr("manifest.json", mraw)
            zf.writestr(mlib, magic + b"\x02\x01\x01\x00" + b"\x00" * 64)
        mod_zips[mid] = mzip
        mod_entries[mid] = {
            version: {
                "id": mid,
                "version": version,
                "platform": plat,
                "library": mlib,
                "module_abi": {"major": 1, "minor": 0},
                "manifest_sha256": hashlib.sha256(mraw).hexdigest(),
                "filename": mzip.name,
                "url": f"{url_base}/{mzip.name}",
                "urls": [f"{url_base}/{mzip.name}"],
                "sha256": crypto.sha256_file(mzip),
                "size": mzip.stat().st_size,
            }
        }

    app_entries: Optional[Dict[str, Any]] = None
    app_zip: Optional[Path] = None
    if include_app:
        app_zip = art_dir / f"maya-app-{version}-{plat}.zip"
        with zipfile.ZipFile(app_zip, "w") as zf:
            for rp in REQUIRED_APP_PYTHON_MODULES:
                rel = f"maya_app/{rp}"
                raw = (REPO_ROOT / rel).read_bytes()
                if rp == "__init__.py":
                    txt = raw.decode("utf-8").replace(f'__version__ = "{VERSION}"', f'__version__ = "{version}"')
                    if app_marker_tag:
                        txt += f'\nMAYA_R7_ACTIVE_MARKER = "{app_marker_tag}"\n'
                    raw = txt.encode("utf-8")
                elif rp == "launch.py" and app_marker_tag:
                    txt = raw.decode("utf-8").replace(
                        f'print("MayaEngine {VERSION}")',
                        f'print("MayaEngine {version} [{app_marker_tag}]")',
                    )
                    raw = txt.encode("utf-8")
                elif rp == "install/repo_identity.py" and pin_test_key_in_app:
                    orig_hex = repo_identity.PINNED_RELEASE_PUBLIC_KEYS["maya-v2-release-2026"]
                    txt = raw.decode("utf-8").replace(orig_hex, pub_key.hex())
                    raw = txt.encode("utf-8")
                zf.writestr(f"app/{rel}", raw)
            for mid_r in REQUIRED_MODEL_MANIFESTS:
                rel = f"maya_app/resources/models/{mid_r}/manifest.json"
                zf.writestr(f"app/{rel}", (REPO_ROOT / rel).read_bytes())
            for wrel in REQUIRED_WEB_RESOURCES:
                rel = f"maya_app/web/{wrel}"
                wraw = (REPO_ROOT / rel).read_bytes()
                if wrel == "settings.js" and version != VERSION:
                    wraw = wraw.decode("utf-8").replace(f"v{VERSION}", f"v{version}").encode("utf-8")
                zf.writestr(f"app/{rel}", wraw)
            for lf in REQUIRED_LOCALE_FILES:
                rel = f"maya_app/locales/{lf}"
                zf.writestr(f"app/{rel}", (REPO_ROOT / rel).read_bytes())
        app_entries = {
            version: {
                "version": version,
                "platform": plat,
                "filename": app_zip.name,
                "url": f"{url_base}/{app_zip.name}",
                "urls": [f"{url_base}/{app_zip.name}"],
                "sha256": crypto.sha256_file(app_zip),
                "size": app_zip.stat().st_size,
            }
        }

    idx = ri.build_release_index(
        version=version,
        platform_id=plat,
        core_entries=core_entries,
        pack_entries=pack_entries,
        module_entries=mod_entries,
        app_entries=app_entries,
        public_key_hex=pub_key.hex(),
        key_id=key_id,
        channel=(ri.PRODUCTION_CHANNEL if include_app else ri.DRY_RUN_CHANNEL),
        ephemeral_key=(not include_app),
    )
    signed_idx = ri.sign_release_index(idx, priv_key, key_id=key_id, force_pure_python=True)

    bundle_zip = root / f"bundle_{version}_{abs(hash((tuple(modules), tuple(packs), include_app, app_marker_tag))) % 100000}.zip"
    if include_app:
        inst_mgr.create_bundle(
            bundle_zip,
            signed_idx,
            art_dir,
            public_key=pub_key,
            module_versions={m: [version] for m in modules},
            force_pure_python_crypto=True,
        )
    else:
        mgr_tmp = inst_mgr.InstallManager(
            root / "_bundle_tmp", public_key=pub_key, production=False, force_pure_python_crypto=True
        )
        mgr_tmp.create_bundle(
            bundle_zip,
            signed_idx,
            art_dir,
            public_key=pub_key,
            module_versions={m: [version] for m in modules},
            include_app=False,
        )

    return {
        "bundle_zip": bundle_zip,
        "index_doc": signed_idx,
        "priv": priv_key,
        "pub": pub_key,
        "platform": plat,
        "art_dir": art_dir,
        "core_zip": core_zip,
        "app_zip": app_zip,
        "pack_zips": pack_zips,
        "mod_zips": mod_zips,
    }


class TestPhase5AppHardeningR7(unittest.TestCase):
    def setUp(self) -> None:
        for patcher in (
            mock.patch.object(inst_mgr.InstallManager, "_detect_gpu_vendors", return_value={"cuda"}),
            mock.patch.object(inst_mgr.InstallManager, "_detect_cuda_pack", return_value="cuda13"),
            mock.patch.object(inst_mgr.InstallManager, "_linux_rocm_available", return_value=True),
        ):
            patcher.start()
            self.addCleanup(patcher.stop)
    # ------------------------------------------------------------------
    # N07: Two threads sharing one InstallManager serialized across mid-commit
    # ------------------------------------------------------------------

    def test_n07_two_thread_shared_manager_mid_commit_race_serialized(self) -> None:
        with tempfile.TemporaryDirectory(prefix="maya-r7-n07-") as td:
            root = Path(td)
            seed, pub = crypto.generate_ed25519_keypair(force_pure_python=True)
            fix1 = _make_signed_v2_bundle_r7(root / "b1", version="2.0.0", priv_key=seed, pub_key=pub)
            fix2 = _make_signed_v2_bundle_r7(root / "b2", version="2.0.1", priv_key=seed, pub_key=pub)
            dd = root / "data"
            mgr = inst_mgr.InstallManager(dd, public_key=pub, production=True, expected_platform=fix1["platform"])
            mgr.install_from_bundle(fix1["bundle_zip"], public_key=pub, probe_binary=False)

            p = maya_paths.resolve_paths(data_dir=dd)
            p.ensure_dirs()
            sel_path = p.config_dir / "selected_model.json"
            sel_path.write_text(json.dumps({"schema": 1, "model_id": "qwen4moe", "config_file": "old.json"}), encoding="utf-8")
            staged_commit = {
                "selection_path": sel_path,
                "selection_doc": {"schema": 1, "model_id": "qwen4moe", "config_file": "new_201.json"},
            }

            entered_between = threading.Event()
            release_t1 = threading.Event()
            t2_entered_after_t1 = threading.Event()
            t2_result: Dict[str, Any] = {}
            t1_err: List[BaseException] = []

            real_atomic_bytes = inst_mgr.atomic_write_bytes

            def _paused_atomic_write(path_arg: Path, data: bytes, *args: Any, **kwargs: Any):
                if Path(path_arg) == mgr.active_release_path:
                    # At this point, .pending_commit.json is live AND selected_model.json has already been updated,
                    # while active_release.json still holds 2.0.0!
                    self.assertTrue(mgr.pending_commit_path.is_file())
                    entered_between.set()
                    release_t1.wait(timeout=5.0)
                return real_atomic_bytes(path_arg, data, *args, **kwargs)

            def _run_t1() -> None:
                try:
                    with mock.patch("maya_app.install.manager.atomic_write_bytes", side_effect=_paused_atomic_write):
                        mgr.install_from_bundle(
                            fix2["bundle_zip"],
                            public_key=pub,
                            probe_binary=False,
                            staged_model_commit=staged_commit,
                        )
                except BaseException as exc:
                    t1_err.append(exc)

            def _run_t2() -> None:
                entered_between.wait(timeout=5.0)
                act = mgr.get_active_release()
                t2_result["active"] = act
                t2_result["sel"] = json.loads(sel_path.read_text(encoding="utf-8"))
                t2_entered_after_t1.set()

            t1 = threading.Thread(target=_run_t1)
            t2 = threading.Thread(target=_run_t2)
            t1.start()
            t2.start()

            self.assertTrue(entered_between.wait(timeout=5.0))
            # Give T2 time to hit the instance RLock: it MUST NOT proceed while T1 holds the lock!
            time.sleep(0.15)
            self.assertFalse(t2_entered_after_t1.is_set(), "N07: second thread must block on shared InstallManager RLock")
            self.assertTrue(mgr.pending_commit_path.is_file(), "N07: second thread must NOT remove live journal")
            self.assertEqual(json.loads(sel_path.read_text(encoding="utf-8"))["config_file"], "new_201.json")

            release_t1.set()
            t1.join(timeout=10.0)
            t2.join(timeout=10.0)

            self.assertEqual(t1_err, [])
            self.assertTrue(t2_entered_after_t1.is_set())
            self.assertEqual(t2_result["active"]["version"], "2.0.1")
            self.assertEqual(t2_result["sel"]["config_file"], "new_201.json")
            self.assertFalse(mgr.pending_commit_path.exists())

    # ------------------------------------------------------------------
    # N08: Linux purge retires .pending_commit.json before reopen
    # ------------------------------------------------------------------

    def test_n08_linux_purge_retires_pending_commit_before_reopen(self) -> None:
        with tempfile.TemporaryDirectory(prefix="maya-r7-n08-") as td:
            root = Path(td)
            payload = root / "payload"
            shutil.copytree(
                REPO_ROOT / "maya_app",
                payload / "app" / "maya_app",
                ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
            )
            shutil.copy2(REPO_ROOT / "packaging" / "linux" / "MayaEngine.desktop", payload / "MayaEngine.desktop")
            shutil.copy2(REPO_ROOT / "maya_app" / "web" / "icon-512.png", payload / "maya-engine.png")

            prefix = root / "prefix"
            data_dir = prefix
            linux_install.install_maya_linux(
                payload_dir=payload,
                prefix=prefix,
                data_dir=data_dir,
                bin_dir=root / "bin",
                desktop_dir=root / "apps",
                python_exe=sys.executable,
            )

            # Plant live .pending_commit.json + receipt + temp journal containing old active_release/selection state!
            sel_path = data_dir / "config" / "selected_model.json"
            sel_path.parent.mkdir(parents=True, exist_ok=True)
            old_sel = json.dumps({"schema": 1, "model_id": "qwen4moe", "config_file": "purged.json"}).encode("utf-8")
            sel_path.write_bytes(old_sel)
            old_active = json.dumps({"schema": 2, "version": "2.0.0", "release_key": "2.0.0-abc"}).encode("utf-8")
            (data_dir / "active_release.json").write_bytes(old_active)
            journal = {
                "schema": 1,
                "kind": "combined_bootstrap_commit",
                "active_release_path": str(data_dir / "active_release.json"),
                "expected_active_sha": "f" * 64,
                "previous_active_b64": base64.b64encode(old_active).decode("ascii"),
                "targets": [
                    {
                        "path": str(sel_path),
                        "existed": True,
                        "previous_b64": base64.b64encode(old_sel).decode("ascii"),
                        "expected_sha": "e" * 64,
                    }
                ],
            }
            (data_dir / ".pending_commit.json").write_text(json.dumps(journal), encoding="utf-8")
            (data_dir / ".pending_commit.json.tmp.stale").write_text("stale", encoding="utf-8")
            (data_dir / "activation_receipt.json").write_text("{}", encoding="utf-8")

            linux_install.uninstall_maya_linux(prefix=prefix, purge_user_data=True)
            self.assertFalse((data_dir / ".pending_commit.json").exists(), "N08: purge MUST retire .pending_commit.json")
            self.assertFalse((data_dir / ".pending_commit.json.tmp.stale").exists())
            self.assertFalse((data_dir / "activation_receipt.json").exists())
            self.assertFalse((data_dir / "active_release.json").exists())
            self.assertFalse(sel_path.exists())

            # Fresh manager open MUST leave purged state cleanly absent!
            mgr_after = inst_mgr.InstallManager(data_dir, production=True)
            self.assertIsNone(mgr_after.get_active_release())
            self.assertFalse((data_dir / "active_release.json").exists())
            self.assertFalse(sel_path.exists())

    # ------------------------------------------------------------------
    # A02: Real 5 MiB streaming bounded chunk check, replacement preservation & recovery roles
    # ------------------------------------------------------------------

    def test_a02_streaming_5mib_bounded_chunks_path_replacement_and_recovery_roles(self) -> None:
        if os.name == "nt":
            self.skipTest("POSIX dir_fd / os.link / EXDEV restore test")
        with tempfile.TemporaryDirectory(prefix="maya-r7-a02-") as td:
            root = Path(td)
            cfg_dir = root / "configs"
            mdir = root / "models"
            data_dir = root / "data"
            cfg_dir.mkdir()
            mdir.mkdir()
            data_dir.mkdir()
            (data_dir / "library.json").write_text(json.dumps({"schema": 1, "models": {}}), encoding="utf-8")

            # Real 5 MiB shard 1 (> 4 MiB chunk cap) + small shard 2 so shard 1 ACTUALLY enters quarantine
            # and shard 2 fails, forcing shard 1 through _restore_all streaming fallback!
            s1 = _make_gguf(mdir / "qwen4-00001-of-00002.gguf", arch="qwen3moe")
            with s1.open("ab") as fh1:
                fh1.write(b"A1B2C3D4" * ((5 * 1024 * 1024) // 8))
            s2 = _make_gguf(mdir / "qwen4-00002-of-00002.gguf", arch="qwen3moe")
            s1_sha = crypto.sha256_file(s1)
            cfg_p = cfg_dir / "maya-qwen4moe.json"
            cfg_p.write_text(
                json.dumps({
                    "schema": 2,
                    "model_id": "qwen4moe",
                    "model_path": str(s1),
                    "shards": [str(s1), str(s2)],
                    "backend": "cuda",
                    "gpus": [0],
                }),
                encoding="utf-8",
            )

            class _IdleEng:
                is_running = False
                max_context = 4096
                parallel = 1
                info: Dict[str, Any] = {}
                def health(self) -> Dict[str, Any]:
                    return {"running": False, "status": "stopped"}
                def close(self) -> None:
                    pass

            srv = http_server.create_server(
                _IdleEng(),  # type: ignore[arg-type]
                host="127.0.0.1",
                port=0,
                configs_dir=cfg_dir,
                models_dir=mdir,
                library_file=data_dir / "library.json",
                data_dir=data_dir,
                enable_web_ui=False,
            )
            srv_t = threading.Thread(target=srv.serve_forever, daemon=True)
            srv_t.start()
            port = srv.server_address[1]

            def _post(path: str, payload: Optional[Mapping[str, Any]] = None, hdrs: Optional[Mapping[str, str]] = None) -> Tuple[int, Dict[str, Any], Dict[str, str]]:
                conn = http.client.HTTPConnection("127.0.0.1", port, timeout=15.0)
                try:
                    h = {"Content-Type": "application/json", **dict(hdrs or {})}
                    conn.request("POST", path, body=(json.dumps(payload).encode("utf-8") if payload is not None else b""), headers=h)
                    resp = conn.getresponse()
                    raw = resp.read().decode("utf-8", errors="replace")
                    return resp.status, (json.loads(raw) if raw else {}), dict(resp.getheaders())
                finally:
                    conn.close()

            try:
                st_s, sdoc, shdrs = _post("/api/session")
                self.assertEqual(st_s, 200)
                auth_h = {"X-Maya-Session": sdoc["session_token"], "X-Maya-CSRF": sdoc["csrf_token"]}
                if "Set-Cookie" in shdrs:
                    auth_h["Cookie"] = shdrs["Set-Cookie"].split(";", 1)[0]

                # 1. Fail moving shard 2 (NOT shard 1!) -> 5 MiB shard 1 is quarantined & stream-restored on EXDEV!
                real_rename = os.rename
                real_fdopen = os.fdopen
                observed_read_sizes: List[int] = []

                class _BoundedReadSpy:
                    def __init__(self, inner: Any) -> None:
                        self._inner = inner

                    def read(self, size: int = -1) -> bytes:
                        observed_read_sizes.append(size)
                        return self._inner.read(size)

                    def __getattr__(self, name: str) -> Any:
                        return getattr(self._inner, name)

                    def __enter__(self) -> "_BoundedReadSpy":
                        return self

                    def __exit__(self, *exc: Any) -> Any:
                        return self._inner.__exit__(*exc)

                def _fail_shard2_rename(src: Any, dst: Any, *a: Any, **kw: Any) -> None:
                    if str(src).endswith(s2.name):
                        raise OSError(errno.EIO, "simulated failure moving shard 2")
                    return real_rename(src, dst, *a, **kw)

                def _spy_fdopen(fd: int, mode: str = "r", *a: Any, **kw: Any) -> Any:
                    fh = real_fdopen(fd, mode, *a, **kw)
                    if "r" in mode and "b" in mode:
                        return _BoundedReadSpy(fh)
                    return fh

                with (
                    mock.patch("maya_app.serve.http_server.os.rename", side_effect=_fail_shard2_rename),
                    mock.patch("maya_app.serve.http_server.os.link", side_effect=OSError(errno.EXDEV, "cross-device link")),
                    mock.patch("maya_app.serve.http_server.os.fdopen", side_effect=_spy_fdopen),
                ):
                    code1, body1, _ = _post(
                        "/api/models/delete",
                        {"file": "maya-qwen4moe.json", "files": True},
                        auth_h,
                    )
                self.assertGreaterEqual(code1, 500, body1)
                self.assertTrue(s1.is_file(), "A02: 5 MiB shard 1 must be restored cleanly")
                self.assertEqual(crypto.sha256_file(s1), s1_sha)
                self.assertGreaterEqual(len(observed_read_sizes), 2, f"A02: 5 MiB streaming restore must do >=2 bounded chunks, got {observed_read_sizes}")
                self.assertTrue(all(0 < sz <= 4 * 1024 * 1024 for sz in observed_read_sizes), observed_read_sizes)

                # 2. Path-based error handler MUST retain created (dev, ino) and NEVER unlink a newly arrived replacement!
                # Force path-based branch (use_dir_fd=False via O_DIRECTORY absence simulation) and swap destination before fsync fails!
                s1_small = _make_gguf(mdir / "rep-00001-of-00002.gguf", arch="qwen3moe")
                s2_small = _make_gguf(mdir / "rep-00002-of-00002.gguf", arch="qwen3moe")
                cfg_rep = cfg_dir / "maya-rep.json"
                cfg_rep.write_text(
                    json.dumps({
                        "schema": 2,
                        "model_id": "qwen4moe",
                        "model_path": str(s1_small),
                        "shards": [str(s1_small), str(s2_small)],
                        "backend": "cuda",
                        "gpus": [0],
                    }),
                    encoding="utf-8",
                )
                real_fsync = os.fsync
                swapped = {"done": False}
                s2_failed = {"yes": False}

                def _fail_rep_s2(src: Any, dst: Any, *a: Any, **kw: Any) -> None:
                    if str(src).endswith(s2_small.name):
                        s2_failed["yes"] = True
                        raise OSError(errno.EIO, "fail shard 2")
                    return real_rename(src, dst, *a, **kw)

                real_replace = os.replace

                def _fail_rep_s2_replace(src: Any, dst: Any, *a: Any, **kw: Any) -> None:
                    if str(src).endswith(s2_small.name):
                        s2_failed["yes"] = True
                        raise OSError(errno.EIO, "fail shard 2")
                    return real_replace(src, dst, *a, **kw)

                def _swap_before_fsync(fd: int) -> None:
                    if s2_failed["yes"] and not swapped["done"] and s1_small.is_file():
                        swapped["done"] = True
                        tmp_rep = mdir / "new_arrival.tmp"
                        tmp_rep.write_bytes(b"NEW_USER_REPLACEMENT_MUST_SURVIVE")
                        real_replace(tmp_rep, s1_small)
                        raise OSError(errno.EIO, "fsync failure after replacement")
                    return real_fsync(fd)

                with (
                    mock.patch("maya_app.serve.http_server.hasattr", side_effect=lambda obj, name: False if (obj is os and name == "O_DIRECTORY") else hasattr(obj, name), create=True),
                    mock.patch("maya_app.serve.http_server.os.rename", side_effect=_fail_rep_s2),
                    mock.patch("maya_app.serve.http_server.os.replace", side_effect=_fail_rep_s2_replace),
                    mock.patch("maya_app.serve.http_server.os.link", side_effect=OSError(errno.EXDEV, "no link")),
                    mock.patch("maya_app.serve.http_server.os.fsync", side_effect=_swap_before_fsync),
                ):
                    code2, body2, _ = _post(
                        "/api/models/delete",
                        {"file": "maya-rep.json", "files": True},
                        auth_h,
                    )
                self.assertGreaterEqual(code2, 500, body2)
                self.assertEqual(
                    s1_small.read_bytes(),
                    b"NEW_USER_REPLACEMENT_MUST_SURVIVE",
                    "A02: path-based error cleanup MUST NOT unlink replacement file with different inode!",
                )
                rec_files = list(root.rglob("RECOVERY.json"))
                self.assertTrue(rec_files, "quarantine RECOVERY.json must be written when restore cannot replace occupant")
                # Clean up Part 2's replaced-weight config before Part 3 so reference scan stays clean!
                if cfg_rep.exists():
                    cfg_rep.unlink()

                # 3. Dir-fd partial copy failure explicitly classifies as 'incomplete_restore_copy' (not 'preexisting_occupant')!
                s1_p = _make_gguf(mdir / "part-00001-of-00002.gguf", arch="qwen3moe")
                s2_p = _make_gguf(mdir / "part-00002-of-00002.gguf", arch="qwen3moe")
                cfg_part = cfg_dir / "maya-part.json"
                cfg_part.write_text(
                    json.dumps({
                        "schema": 2,
                        "model_id": "qwen4moe",
                        "model_path": str(s1_p),
                        "shards": [str(s1_p), str(s2_p)],
                        "backend": "cuda",
                        "gpus": [0],
                    }),
                    encoding="utf-8",
                )
                def _fail_part_s2(src: Any, dst: Any, *a: Any, **kw: Any) -> None:
                    if str(src).endswith(s2_p.name):
                        raise OSError(errno.EIO, "fail part shard 2")
                    return real_rename(src, dst, *a, **kw)

                real_unlink = os.unlink

                def _fail_unlink_part(p_arg: Any, *a: Any, **kw: Any) -> None:
                    if str(p_arg).endswith(s1_p.name):
                        raise OSError(errno.EACCES, "cannot unlink partial copy")
                    return real_unlink(p_arg, *a, **kw)

                with (
                    mock.patch("maya_app.serve.http_server.os.rename", side_effect=_fail_part_s2),
                    mock.patch("maya_app.serve.http_server.os.link", side_effect=OSError(errno.EXDEV, "no link")),
                    mock.patch("maya_app.serve.http_server.os.fsync", side_effect=OSError(errno.EIO, "fsync failed")),
                    mock.patch("maya_app.serve.http_server.os.unlink", side_effect=_fail_unlink_part),
                ):
                    code3, body3, _ = _post(
                        "/api/models/delete",
                        {"file": "maya-part.json", "files": True},
                        auth_h,
                    )
                self.assertGreaterEqual(code3, 500, body3)
                all_rec_texts = "\n".join(rf.read_text(encoding="utf-8") for rf in root.rglob("RECOVERY.json"))
                # R8 A02: Pre-publish fsync failure cleans up ONLY the private sibling temp file so destination
                # NEVER contains a half-written incomplete copy (remains cleanly 'absent', quarantine preserved)!
                self.assertFalse(s1_p.exists())
                self.assertEqual(list(mdir.glob(".maya-restore-*.tmp")), [])
                self.assertIn('"destination_role": "absent"', all_rec_texts)
                self.assertIn('"destination_role": "uncertain"', all_rec_texts)
            finally:
                srv.shutdown()
                srv.server_close()
                srv_t.join(timeout=2.0)

    # ------------------------------------------------------------------
    # A04: Unique publication_id on identical same-second reinstalls + receipt failure rollback
    # ------------------------------------------------------------------

    def test_a04_unique_publication_id_and_atomic_receipt_failure_rollback(self) -> None:
        with tempfile.TemporaryDirectory(prefix="maya-r7-a04-") as td:
            root = Path(td)
            seed, pub = crypto.generate_ed25519_keypair(force_pure_python=True)
            fix = _make_signed_v2_bundle_r7(root, version="2.0.0", priv_key=seed, pub_key=pub)
            dd = root / "data"
            mgr = inst_mgr.InstallManager(dd, public_key=pub, production=True, expected_platform=fix["platform"])

            # Freeze 1-second timestamp to prove identical same-source reinstalls within the SAME second
            # STILL get distinct publication_id values AND distinct active_release.json SHA-256 digests!
            with mock.patch("maya_app.install.manager._utc_now_iso", return_value="2026-12-29T12:00:00Z"):
                rec1_p = root / "receipt1.json"
                r1 = mgr.install_from_bundle(
                    fix["bundle_zip"], public_key=pub, probe_binary=False, activation_receipt_path=rec1_p
                )
                act1 = mgr.get_active_release()
                self.assertIsNotNone(act1)
                assert act1 is not None and r1.activation_receipt is not None
                self.assertTrue(rec1_p.is_file())
                rec1_disk = json.loads(rec1_p.read_text(encoding="utf-8"))
                self.assertEqual(rec1_disk["publication_id"], act1["publication_id"])

                rec2_p = root / "receipt2.json"
                r2 = mgr.install_from_bundle(
                    fix["bundle_zip"], public_key=pub, probe_binary=False, activation_receipt_path=rec2_p
                )
                act2 = mgr.get_active_release()
                self.assertIsNotNone(act2)
                assert act2 is not None and r2.activation_receipt is not None

            self.assertNotEqual(act1["publication_id"], act2["publication_id"], "A04: publication_id must be unique per publication")
            self.assertNotEqual(
                r1.activation_receipt["published_digest"],
                r2.activation_receipt["published_digest"],
                "A04: pointer bytes must differ across same-second identical reinstalls",
            )
            # Rolling back using receipt 1 MUST refuse to roll back publication 2!
            rb1 = mgr.rollback_activation_receipt(r1.activation_receipt)
            self.assertFalse(rb1["restored"])
            self.assertEqual(rb1["action"], "skipped_newer_generation")
            self.assertEqual(mgr.get_active_release()["publication_id"], act2["publication_id"])

            # Receipt write failure inside transaction MUST roll back active_release.json to publication 2!
            bad_receipt_dir = root / "receipt_is_a_dir"
            bad_receipt_dir.mkdir()
            with self.assertRaises(Exception):
                mgr.install_from_bundle(
                    fix["bundle_zip"], public_key=pub, probe_binary=False, activation_receipt_path=bad_receipt_dir
                )
            self.assertEqual(mgr.get_active_release()["publication_id"], act2["publication_id"])

    # ------------------------------------------------------------------
    # A06: Real interruption, failed undo journal preservation, reopen checks & raw-lock reconcile
    # ------------------------------------------------------------------

    def test_a06_real_interruption_failed_undo_journal_preservation_and_reconcile_guards(self) -> None:
        with tempfile.TemporaryDirectory(prefix="maya-r7-a06-") as td:
            root = Path(td)
            seed, pub = crypto.generate_ed25519_keypair(force_pure_python=True)
            fix1 = _make_signed_v2_bundle_r7(root / "b1", version="2.0.0", priv_key=seed, pub_key=pub)
            fix2 = _make_signed_v2_bundle_r7(root / "b2", version="2.0.1", priv_key=seed, pub_key=pub)
            dd = root / "data"
            mgr = inst_mgr.InstallManager(dd, public_key=pub, production=True, expected_platform=fix1["platform"])
            mgr.install_from_bundle(fix1["bundle_zip"], public_key=pub, probe_binary=False)

            p = maya_paths.resolve_paths(data_dir=dd)
            p.ensure_dirs()
            sel_path = p.config_dir / "selected_model.json"
            old_sel_bytes = json.dumps({"schema": 1, "model_id": "qwen4moe", "config_file": "v200.json"}).encode("utf-8")
            sel_path.write_bytes(old_sel_bytes)

            # 1. Real mid-commit failure + failed undo MUST PRESERVE .pending_commit.json!
            real_atomic_bytes = inst_mgr.atomic_write_bytes
            sel_writes = {"n": 0}

            def _fail_publish_and_undo(path_arg: Path, data: bytes, *a: Any, **kw: Any) -> Any:
                if Path(path_arg) == mgr.active_release_path:
                    raise OSError(errno.EIO, "publish crash on active_release.json")
                if Path(path_arg) == sel_path:
                    sel_writes["n"] += 1
                    if sel_writes["n"] >= 2:
                        # Second write is the undo attempt!
                        raise OSError(errno.EIO, "simulated undo failure")
                return real_atomic_bytes(path_arg, data, *a, **kw)

            with mock.patch("maya_app.install.manager.atomic_write_bytes", side_effect=_fail_publish_and_undo):
                with self.assertRaises(inst_mgr.InstallError):
                    mgr.install_from_bundle(
                        fix2["bundle_zip"],
                        public_key=pub,
                        probe_binary=False,
                        staged_model_commit={
                            "selection_path": sel_path,
                            "selection_doc": {"schema": 1, "model_id": "qwen4moe", "config_file": "v201.json"},
                        },
                    )
            self.assertTrue(
                mgr.pending_commit_path.is_file(),
                "A06: .pending_commit.json MUST remain on disk when undo failed!",
            )

            # 2. Fresh reopen reconciles the failed-undo journal back to v200 cleanly!
            mgr_reopen = inst_mgr.InstallManager(dd, public_key=pub, production=True, expected_platform=fix1["platform"])
            act_after = mgr_reopen.get_active_release()
            self.assertIsNotNone(act_after)
            assert act_after is not None
            self.assertEqual(act_after["version"], "2.0.0")
            self.assertEqual(sel_path.read_bytes(), old_sel_bytes)
            self.assertFalse(mgr_reopen.pending_commit_path.exists())

            # 3. Reopen refuses to overwrite an unrelated generation that matches NEITHER old NOR target!
            unrelated_bytes = json.dumps({"schema": 1, "model_id": "qwen4moe", "config_file": "user_edit.json"}).encode("utf-8")
            sel_path.write_bytes(unrelated_bytes)
            cur_act_raw = mgr.active_release_path.read_bytes()
            cur_act_sha = hashlib.sha256(cur_act_raw).hexdigest()
            unrel_journal = {
                "schema": 1,
                "tx_id": "test_unrel",
                "active_release_path": str(mgr.active_release_path),
                "active_existed": True,
                "active_prev_sha256": cur_act_sha,
                "active_prev_b64": base64.b64encode(cur_act_raw).decode("ascii"),
                "active_expected_sha256": "f" * 64,
                "targets": [
                    {
                        "path": str(sel_path),
                        "existed": True,
                        "prev_sha256": hashlib.sha256(old_sel_bytes).hexdigest(),
                        "prev_b64": base64.b64encode(old_sel_bytes).decode("ascii"),
                        "new_sha256": "e" * 64,
                    }
                ],
            }
            mgr.pending_commit_path.write_text(json.dumps(unrel_journal), encoding="utf-8")
            mgr_guard = inst_mgr.InstallManager(dd, public_key=pub, production=True)
            with self.assertRaises(inst_mgr.InstallError):
                mgr_guard.reconcile_pending_commit()
            self.assertEqual(sel_path.read_bytes(), unrelated_bytes, "A06: unrelated generation MUST NOT be overwritten")
            self.assertTrue(mgr.pending_commit_path.is_file(), "A06: journal preserved when conflict blocks reconciliation")
            mgr.pending_commit_path.unlink()

            # 4. Commit-complete branch checks target hashes too (matching pointer alone with un-updated target raises!)
            mismatch_commit_journal = {
                "schema": 1,
                "tx_id": "test_mismatch_commit",
                "active_release_path": str(mgr.active_release_path),
                "active_existed": True,
                "active_prev_sha256": cur_act_sha,
                "active_prev_b64": base64.b64encode(cur_act_raw).decode("ascii"),
                "active_expected_sha256": cur_act_sha,
                "targets": [
                    {
                        "path": str(sel_path),
                        "existed": True,
                        "prev_sha256": hashlib.sha256(old_sel_bytes).hexdigest(),
                        "prev_b64": base64.b64encode(old_sel_bytes).decode("ascii"),
                        "new_sha256": "d" * 64,  # does NOT match current sel_path!
                    }
                ],
            }
            mgr.pending_commit_path.write_text(json.dumps(mismatch_commit_journal), encoding="utf-8")
            with self.assertRaises(inst_mgr.InstallError):
                mgr_guard.reconcile_pending_commit()
            mgr.pending_commit_path.unlink()

            # 5. Raw lock consumer (models_control.update_model_settings) reconciles live journal INSIDE .install.lock!
            cdir = p.managed_configs_dir
            cdir.mkdir(parents=True, exist_ok=True)
            gpath = _make_gguf(root / "q4_a06.gguf", arch="qwen3moe")
            cfg_p = cdir / "maya-qwen4moe.json"
            orig_cfg_b = json.dumps({"schema": 2, "model_id": "qwen4moe", "model_path": str(gpath), "context": 4096, "backend": "cuda", "gpus": [0]}).encode("utf-8")
            stale_cfg_b = json.dumps({"schema": 2, "model_id": "qwen4moe", "model_path": str(gpath), "context": 16384, "backend": "cuda", "gpus": [0]}).encode("utf-8")
            ctrl = models_control.ModelsController(active_model_id="qwen4moe", configs_dir=cdir, data_dir=dd)
            cfg_p.write_bytes(orig_cfg_b)
            rev_orig = ctrl.list_models()["models"][0]["revision"]
            cfg_p.write_bytes(stale_cfg_b)
            ctrl_journal = {
                "schema": 1,
                "tx_id": "test_ctrl_reconcile",
                "active_release_path": str(mgr.active_release_path),
                "active_existed": True,
                "active_prev_sha256": cur_act_sha,
                "active_prev_b64": base64.b64encode(cur_act_raw).decode("ascii"),
                "active_expected_sha256": "a" * 64,
                "targets": [
                    {
                        "path": str(cfg_p),
                        "existed": True,
                        "prev_sha256": hashlib.sha256(orig_cfg_b).hexdigest(),
                        "prev_b64": base64.b64encode(orig_cfg_b).decode("ascii"),
                        "new_sha256": hashlib.sha256(stale_cfg_b).hexdigest(),
                    }
                ],
            }
            mgr.pending_commit_path.write_text(json.dumps(ctrl_journal), encoding="utf-8")
            ctrl.update_model_settings({"file": "maya-qwen4moe.json", "settings": {"ctx_max": 8192}, "expected_revision": rev_orig, "dry_run": True})
            self.assertFalse(mgr.pending_commit_path.exists(), "A06: models_control MUST reconcile live journal under .install.lock")
            self.assertEqual(cfg_p.read_bytes(), orig_cfg_b)

    # ------------------------------------------------------------------
    # A13: FITQ shared-stem ambiguity, metadata-only safetensors, bidirectional shards, variant dims & direct import
    # ------------------------------------------------------------------

    def test_a13_fitq_shared_stem_safetensors_tensors_shards_variant_dims_and_direct_import(self) -> None:
        with tempfile.TemporaryDirectory(prefix="maya-r7-a13-") as td:
            root = Path(td)

            # 1. Shared stem .fitq + .fitq.bin without explicit payload filename in sidecar -> ambiguous/refused!
            def _fitq_v1_empty_model(payload: bytes = b"\x11" * 64) -> bytes:
                tsha = {"w": hashlib.sha256(payload).hexdigest()}
                tensors = {
                    "w": {
                        "dtype": "F16",
                        "kind": "exact",
                        "layer": -1,
                        "parts": {"data": [0, len(payload)]},
                        "role": "exact_misc",
                        "shape": [len(payload) // 2],
                    }
                }
                w_in = json.dumps({"tensor_sha256": tsha, "tensors": tensors}, separators=(",", ":"), sort_keys=True)
                doc = {
                    "format": "FITQ",
                    "meta": {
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
                hdr = raw_signed + (b" " * pad)
                return b"FITQ" + struct.pack("<IQ", 1, len(hdr)) + hdr + payload

            fdir = root / "fitq_ambig"
            fdir.mkdir()
            f_a = fdir / "model.fitq"
            f_b = fdir / "model.fitq.bin"
            f_a.write_bytes(_fitq_v1_empty_model(b"\x11" * 64))
            f_b.write_bytes(_fitq_v1_empty_model(b"\x22" * 64))
            (fdir / "model.fitq.json").write_text(json.dumps({"format": "fitq", "architecture": "qwen4exp"}), encoding="utf-8")
            self.assertIsNone(registry.inspect_fitq_identity(f_a), "A13: shared-stem .fitq/.fitq.bin without payload file must fail")
            self.assertIsNone(registry.inspect_fitq_identity(f_b))
            # Adding explicit payload filename 'file': 'model.fitq' identifies model.fitq ONLY (rejects model.fitq.bin)!
            (fdir / "model.fitq.json").write_text(
                json.dumps({"format": "fitq", "architecture": "qwen4exp", "file": "model.fitq"}), encoding="utf-8"
            )
            self.assertIsNotNone(registry.inspect_fitq_identity(f_a))
            self.assertIsNone(registry.inspect_fitq_identity(f_b))

            # 2. Metadata-only safetensors (0 real tensors) MUST be refused!
            st_meta_only = _make_safetensors(
                root / "st_empty" / "model.safetensors",
                {"__metadata__": {"architecture": "qwen4exp", "format": "pt"}},
            )
            self.assertIsNone(registry.inspect_safetensors_identity(st_meta_only))
            st_real = _make_safetensors(
                root / "st_real" / "model.safetensors",
                {
                    "__metadata__": {"architecture": "qwen4exp"},
                    "model.embed_tokens.weight": {"dtype": "F16", "shape": [2, 2], "data_offsets": [0, 8]},
                },
            )
            self.assertIsNotNone(registry.inspect_safetensors_identity(st_real))

            # 3. Bidirectional safetensors index manifest check: shard has extra tensor absent from weight_map -> refused!
            sdir = root / "st_shards"
            sdir.mkdir()
            (sdir / "config.json").write_text(json.dumps({"model_type": "qwen4_moe"}), encoding="utf-8")
            sh1 = _make_safetensors(
                sdir / "model-00001-of-00002.safetensors",
                {
                    "t1": {"dtype": "F16", "shape": [2, 2], "data_offsets": [0, 8]},
                    "extra_t": {"dtype": "F16", "shape": [2, 2], "data_offsets": [8, 16]},
                },
                payload_len=16,
            )
            _make_safetensors(
                sdir / "model-00002-of-00002.safetensors",
                {"t2": {"dtype": "F16", "shape": [2, 2], "data_offsets": [0, 8]}},
            )
            (sdir / "model.safetensors.index.json").write_text(
                json.dumps({"weight_map": {"t1": sh1.name, "t2": "model-00002-of-00002.safetensors"}}),
                encoding="utf-8",
            )
            self.assertIsNone(registry.inspect_safetensors_identity(sh1), "A13: shard tensor absent from index weight_map must fail")

            # 4. Same architecture ('inkling2_loop') with conflicting variant dimensions in same dir -> refused!
            ddir = root / "dim_conflict"
            _make_gguf(ddir / "a.gguf", arch="inkling2_loop", extra_kv={"inkling2.block_count": 24, "inkling2.embedding_length": 2304, "inkling2.loop_count": 3})
            _make_gguf(ddir / "b.gguf", arch="inkling2_loop", extra_kv={"inkling2.block_count": 48, "inkling2.embedding_length": 4608, "inkling2.loop_count": 1})
            self.assertIsNone(registry.inspect_gguf_header_metadata(ddir), "A13: conflicting variant dims must fail directory agreement")

            # 5. Direct import_model_dir refuses empty/unverified identity!
            empty_id_dir = root / "raw_gguf"
            empty_id_dir.mkdir()
            (empty_id_dir / "mystery.gguf").write_bytes(b"GGUF\x03\x00\x00\x00" + b"\x00" * 32)
            with self.assertRaises(inst_mgr.ModelImportError):
                inst_mgr.InstallManager(root / "data_a13").import_model_dir(empty_id_dir)

    # ------------------------------------------------------------------
    # A18: Wheel beside extra .py, real installed Linux shim update/rollback & unified fail-closed entrypoints
    # ------------------------------------------------------------------

    def test_a18_wheel_beside_extra_py_installed_shim_update_rollback_and_fail_closed_entrypoints(self) -> None:
        if os.name == "nt":
            self.skipTest("POSIX Linux shim execution test")
        with tempfile.TemporaryDirectory(prefix="maya-r7-a18-") as td:
            root = Path(td)
            seed, pub = crypto.generate_ed25519_keypair(force_pure_python=True)

            # 1. Wheel beside ANY extra .py file rejected by BOTH producer AND InstallManager!
            mixed_dir = root / "mixed_whl"
            _make_complete_wheel(mixed_dir / f"maya_engine-{VERSION}-py3-none-any.whl", version=VERSION)
            (mixed_dir / "helper_rogue.py").write_text("ROGUE = 1\n", encoding="utf-8")
            with self.assertRaises(maya_core_release_pack.ReleasePackError):
                maya_core_release_pack._collect_app_entries(mixed_dir, expected_version=VERSION)
            with self.assertRaises(inst_mgr.InstallError):
                inst_mgr.InstallManager(root / "d_mix", production=True)._validate_installed_app_dir(mixed_dir, app_ver=VERSION)

            # 2. Real installed Linux shim executed via subprocess across install (2.0.0) -> update (2.0.1) -> rollback (2.0.0) with 0 .pyc!
            fix_v1 = _make_signed_v2_bundle_r7(
                root / "v1", version="2.0.0", app_marker_tag="R7_V1", pin_test_key_in_app=True, priv_key=seed, pub_key=pub
            )
            fix_v2 = _make_signed_v2_bundle_r7(
                root / "v2", version="2.0.1", app_marker_tag="R7_V2", pin_test_key_in_app=True, priv_key=seed, pub_key=pub
            )
            payload = root / "payload"
            shutil.copytree(
                REPO_ROOT / "maya_app",
                payload / "app" / "maya_app",
                ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
            )
            # Pin test public key ONLY in temp payload copy so the unmodified installed bin/maya (-B -I) verifies real signatures!
            orig_pin_hex = repo_identity.PINNED_RELEASE_PUBLIC_KEYS["maya-v2-release-2026"]
            rid_tmp = payload / "app" / "maya_app" / "install" / "repo_identity.py"
            rid_tmp.write_text(rid_tmp.read_text(encoding="utf-8").replace(orig_pin_hex, pub.hex()), encoding="utf-8")
            shutil.copy2(REPO_ROOT / "packaging" / "linux" / "MayaEngine.desktop", payload / "MayaEngine.desktop")
            shutil.copy2(REPO_ROOT / "maya_app" / "web" / "icon-512.png", payload / "maya-engine.png")
            shutil.copy2(fix_v1["bundle_zip"], payload / "release-bundle.zip")

            prefix = root / "prefix"
            data_dir = root / "data"
            bin_dir = root / "bin"
            linux_install.install_maya_linux(
                payload_dir=payload,
                prefix=prefix,
                data_dir=data_dir,
                bin_dir=bin_dir,
                desktop_dir=root / "apps",
                python_exe=sys.executable,
                public_keys=pub,
                probe_binary=False,
            )
            maya_shim = bin_dir / "maya"
            self.assertTrue(maya_shim.is_file())

            def _run_shim_version() -> subprocess.CompletedProcess[str]:
                env = dict(os.environ)
                env["MAYA_DATA_DIR"] = str(data_dir)
                return subprocess.run([str(maya_shim), "--version"], env=env, capture_output=True, text=True, check=False)

            # Phase A: initial installed shim launches 2.0.0 [R7_V1]!
            p1 = _run_shim_version()
            self.assertEqual(p1.returncode, 0, p1.stdout + p1.stderr)
            self.assertIn("MayaEngine 2.0.0 [R7_V1]", p1.stdout)

            # Phase B: manager update to 2.0.1 -> SAME installed bin/maya shim now launches 2.0.1 [R7_V2]!
            mgr = inst_mgr.InstallManager(data_dir, public_key=pub, production=True, expected_platform=fix_v1["platform"])
            mgr.install_from_bundle(fix_v2["bundle_zip"], public_key=pub, probe_binary=False)
            p2 = _run_shim_version()
            self.assertEqual(p2.returncode, 0, p2.stdout + p2.stderr)
            self.assertIn("MayaEngine 2.0.1 [R7_V2]", p2.stdout)

            # Phase C: manager rollback to 2.0.0 -> SAME installed bin/maya shim now launches 2.0.0 [R7_V1]!
            mgr.rollback_release(probe_binary=False)
            p3 = _run_shim_version()
            self.assertEqual(p3.returncode, 0, p3.stdout + p3.stderr)
            self.assertIn("MayaEngine 2.0.0 [R7_V1]", p3.stdout)
            self.assertEqual(list(prefix.rglob("*.pyc")), [], "N01: zero .pyc in prefix after install->update->rollback shim launches")
            self.assertEqual(list(data_dir.rglob("*.pyc")), [], "N01: zero .pyc in data_dir after install->update->rollback shim launches")

            # Corrupt active_release.json -> REAL shim subprocess MUST exit non-zero (fail closed, NOT static fallback!)
            (data_dir / "active_release.json").write_text('{"schema": 2, "version": "2.0.0"}', encoding="utf-8")
            proc_corrupt = _run_shim_version()
            self.assertNotEqual(proc_corrupt.returncode, 0, "A18: corrupt/missing-key pointer MUST fail closed in Linux shim")
            self.assertIn("verification failed", (proc_corrupt.stdout + proc_corrupt.stderr).lower())
            self.assertEqual(list(prefix.rglob("*.pyc")), [], "N01: zero .pyc files allowed in installed prefix")

            # Same corrupt pointer fails closed in unified resolver, launcher.pyw, AND http_server.create_server!
            st_bad = inst_mgr.resolve_active_release_app_state(data_dir, public_key=pub, production=True)
            self.assertEqual(st_bad["status"], "verification_failed")
            win_launcher = _load_windows_launcher_module()
            with self.assertRaises(RuntimeError):
                win_launcher._resolve_verified_active_app_dir(data_dir)

            class _DummyEng:
                is_running = True
                max_context = 4096
                parallel = 1
                info: Dict[str, Any] = {}
                def health(self) -> Dict[str, Any]:
                    return {"running": True, "status": "ok"}
                def close(self) -> None:
                    pass

            srv = http_server.create_server(
                _DummyEng(),  # type: ignore[arg-type]
                host="127.0.0.1",
                port=0,
                data_dir=data_dir,
                web_dir=REPO_ROOT / "maya_app" / "web",
                enable_web_ui=True,
            )
            try:
                self.assertFalse(srv.ui_ready, "A18: corrupt pointer MUST NOT fall back to local web dir in HTTP server")
            finally:
                srv.server_close()

            # 3. Explicitly app-free active release vs absent release cleanly distinguished!
            dd_free = root / "data_appfree"
            fix_free = _make_signed_v2_bundle_r7(root / "free", version="2.0.0", include_app=False, priv_key=seed, pub_key=pub)
            mgr_free = inst_mgr.InstallManager(dd_free, public_key=pub, production=False, expected_platform=fix_free["platform"])
            mgr_free.install_from_bundle(fix_free["bundle_zip"], public_key=pub, probe_binary=False)
            self.assertEqual(inst_mgr.resolve_active_release_app_state(dd_free, public_key=pub, production=False)["status"], "app_free_release")
            self.assertEqual(inst_mgr.resolve_active_release_app_state(root / "empty_dd", public_key=pub, production=True)["status"], "no_active_release")

    # ------------------------------------------------------------------
    # A23: Standalone module basename staging + strict 5B JSON reply validation
    # ------------------------------------------------------------------

    def test_a23_standalone_module_basename_staging_and_strict_5b_json_reply(self) -> None:
        if os.name == "nt":
            self.skipTest("POSIX executable probe stub test")
        with tempfile.TemporaryDirectory(prefix="maya-r7-a23-") as td:
            root = Path(td)
            probe_bin = _make_5b_faithful_probe_stub(root / "maya-core-5b")
            mgr = inst_mgr.InstallManager(root / "data", core_binary=probe_bin, production=True)

            # Standalone module dir with non-matching basename (e.g. .stage-2.0.0-rand or version dir '2.0.0')
            # MUST succeed because verify_module_dir stages a real <tmp>/modules/<id> directory for 5B inspect.cpp!
            for bad_dirname in (".stage-2.0.0-abc123", "pre-mod-qwen4moe-2.0.0", "2.0.0"):
                sdir = root / bad_dirname
                sdir.mkdir(parents=True)
                mdoc_q = json.loads((REPO_ROOT / "maya_app" / "resources" / "models" / "qwen4moe" / "manifest.json").read_text(encoding="utf-8"))
                cspec_q = next(e for e in ri.PRODUCTION_CATALOGUE_DOC["models"] if e["id"] == "qwen4moe")
                mdoc_q.update({
                    "module_version": cspec_q["module_version"],
                    "formats": list(cspec_q["formats"]),
                    "gguf_architecture": list(cspec_q["gguf_architecture"]),
                    "hf_model_types": list(cspec_q["hf_model_types"]),
                    "build_id": "2.0.0-a23",
                })
                (sdir / "manifest.json").write_text(json.dumps(mdoc_q), encoding="utf-8")
                (sdir / "maya-model-qwen4moe.so").write_bytes(b"\x7fELF\x02\x01\x01\x00" + b"\x00" * 56)
                manifest = mgr.verify_module_dir(sdir, module_id="qwen4moe", version="2.0.0")
                self.assertEqual(manifest["id"], "qwen4moe")

            # Strict JSON reply validation rejects malformed / incomplete / duplicate / padded replies!
            good_mod_dir = root / "modules" / "qwen4moe"
            good_mod_dir.mkdir(parents=True)
            mdoc_g = json.loads((REPO_ROOT / "maya_app" / "resources" / "models" / "qwen4moe" / "manifest.json").read_text(encoding="utf-8"))
            cspec_g = next(e for e in ri.PRODUCTION_CATALOGUE_DOC["models"] if e["id"] == "qwen4moe")
            mdoc_g.update({
                "module_version": cspec_g["module_version"],
                "formats": list(cspec_g["formats"]),
                "gguf_architecture": list(cspec_g["gguf_architecture"]),
                "hf_model_types": list(cspec_g["hf_model_types"]),
                "build_id": "2.0.0-a23",
            })
            (good_mod_dir / "manifest.json").write_text(json.dumps(mdoc_g), encoding="utf-8")
            (good_mod_dir / "maya-model-qwen4moe.so").write_bytes(b"\x7fELF\x02\x01\x01\x00" + b"\x00" * 56)
            abs_good = str(good_mod_dir.resolve())

            bad_replies = [
                json.dumps({"ok": True, "verified_dir": abs_good, "expected_dir": str(good_mod_dir), "modules": [{"ok": True, "id": "qwen4moe"}]}),  # missing mode
                json.dumps({"ok": True, "mode": "legacy", "verified_dir": abs_good, "expected_dir": str(good_mod_dir), "modules": [{"ok": True, "id": "qwen4moe"}]}),  # wrong mode
                json.dumps({"ok": True, "mode": "installed_dir", "verified_dir": "", "expected_dir": str(good_mod_dir), "modules": [{"ok": True, "id": "qwen4moe"}]}),  # blank verified_dir
                json.dumps({"ok": True, "mode": "installed_dir", "verified_dir": "/tmp/wrong", "expected_dir": str(good_mod_dir), "modules": [{"ok": True, "id": "qwen4moe"}]}),  # wrong verified_dir
                json.dumps({"ok": True, "mode": "installed_dir", "verified_dir": abs_good, "expected_dir": "/tmp/wrong", "modules": [{"ok": True, "id": "qwen4moe"}]}),  # wrong expected_dir
                json.dumps({"ok": True, "mode": "installed_dir", "verified_dir": abs_good, "expected_dir": str(good_mod_dir), "modules": [{"ok": True, "id": " qwen4moe "}]}),  # padded ID
                json.dumps({"ok": True, "mode": "installed_dir", "verified_dir": abs_good, "expected_dir": str(good_mod_dir), "modules": [{"ok": True, "id": "qwen4moe"}, {"ok": False, "id": "qwen4moe"}]}),  # duplicate contradictory rows
                json.dumps({"ok": True, "mode": "installed_dir", "verified_dir": abs_good, "expected_dir": str(good_mod_dir), "modules": [{"ok": True, "id": "qwen4moe"}, {"ok": True, "id": "qwen4moe"}]}),  # duplicate rows
            ]
            for idx_b, reply_s in enumerate(bad_replies):
                stub = _make_5b_faithful_probe_stub(root / f"bad_probe_{idx_b}", reply_override=reply_s)
                with self.assertRaises(inst_mgr.ModuleCheckError, msg=f"bad reply #{idx_b} MUST be rejected: {reply_s}"):
                    inst_mgr._run_native_module_check_probe(stub, good_mod_dir, expected_module_id="qwen4moe", timeout=10.0)

    # ------------------------------------------------------------------
    # A30: Linux preflight-to-promotion digest guard + real 'prefix' manifest check
    # ------------------------------------------------------------------

    def test_a30_linux_preflight_to_promotion_digest_guard_and_prefix_manifest(self) -> None:
        with tempfile.TemporaryDirectory(prefix="maya-r7-a30-") as td:
            root = Path(td)
            payload = root / "payload"
            shutil.copytree(
                REPO_ROOT / "maya_app",
                payload / "app" / "maya_app",
                ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
            )
            shutil.copy2(REPO_ROOT / "packaging" / "linux" / "MayaEngine.desktop", payload / "MayaEngine.desktop")
            shutil.copy2(REPO_ROOT / "maya_app" / "web" / "icon-512.png", payload / "maya-engine.png")

            prefix = root / "prefix"
            linux_install.install_maya_linux(
                payload_dir=payload,
                prefix=prefix,
                data_dir=root / "data",
                bin_dir=root / "bin",
                desktop_dir=root / "apps",
                python_exe=sys.executable,
            )

            # Mutate an owned file AFTER preflight completes (right when progress hits 0.70 promotion)!
            target_f = prefix / "app" / "maya_app" / "cli.py"
            user_late_edit = "# USER LATE EDIT AFTER PREFLIGHT\n"
            mutated = {"done": False}

            def _tamper_before_promotion(frac: float, msg: str) -> None:
                if frac >= 0.70 and not mutated["done"]:
                    mutated["done"] = True
                    target_f.write_text(user_late_edit, encoding="utf-8")

            with self.assertRaises(RuntimeError) as ctx:
                linux_install.install_maya_linux(
                    payload_dir=payload,
                    prefix=prefix,
                    data_dir=root / "data",
                    bin_dir=root / "bin",
                    desktop_dir=root / "apps",
                    python_exe=sys.executable,
                    on_progress=_tamper_before_promotion,
                )
            self.assertIn("changed since preflight", str(ctx.exception).lower())
            self.assertEqual(target_f.read_text(encoding="utf-8"), user_late_edit, "A30: late edit must be preserved untouched")

    # ------------------------------------------------------------------
    # A07 + A17: Single-read reused config & concrete GPU/HIP/online target release resolution
    # ------------------------------------------------------------------

    def test_a07_a17_single_read_reused_config_and_concrete_gpu_hip_target_release(self) -> None:
        with tempfile.TemporaryDirectory(prefix="maya-r7-a07-a17-") as td:
            root = Path(td)
            p = maya_paths.resolve_paths(data_dir=root / "data")
            p.ensure_dirs()
            gpath = _make_gguf(root / "qwen4.gguf", arch="qwen3moe")
            cfg_p = p.managed_configs_dir / "qwen4moe.json"
            orig_doc = {"schema": 2, "model_id": "qwen4moe", "model_path": str(gpath), "backend": "auto", "gpus": []}
            orig_bytes = (json.dumps(orig_doc, indent=2) + "\n").encode("utf-8")
            cfg_p.write_bytes(orig_bytes)

            # A07: _load_existing_config_once reads bytes ONCE and hashes those EXACT bytes!
            read_count = {"n": 0}
            real_read_bytes = Path.read_bytes

            def _counting_read_bytes(self_p: Path) -> bytes:
                if self_p == cfg_p:
                    read_count["n"] += 1
                    data = real_read_bytes(self_p)
                    if read_count["n"] == 1:
                        # Mutate file on disk immediately after the single read!
                        self_p.write_text('{"schema": 2, "model_id": "qwen4moe", "model_path": "/evil.gguf"}', encoding="utf-8")
                    return data
                return real_read_bytes(self_p)

            runner = bootstrap.BootstrapRunner(p)
            entry = bootstrap.resolve_catalog_model("qwen4moe")
            with mock.patch.object(Path, "read_bytes", _counting_read_bytes):
                loaded = runner._load_existing_config_once(cfg_p, entry)
            self.assertIsNotNone(loaded)
            assert loaded is not None
            self.assertEqual(read_count["n"], 1, "A07: reused config must be read ONCE")
            self.assertEqual(loaded[1], hashlib.sha256(orig_bytes).hexdigest(), "A07: hash must match exact parsed bytes")

            # Restore original auto/empty-GPU config and verify A17 enforcement on reuse!
            cfg_p.write_bytes(orig_bytes)
            # A17: HIP variants hip-win and hip-rocm7 map cleanly to concrete 'hip' backend!
            self.assertEqual(bootstrap.BootstrapRunner._resolve_concrete_backend_from_packs(["hip-win"]), "hip")
            self.assertEqual(bootstrap.BootstrapRunner._resolve_concrete_backend_from_packs(["hip-rocm7"]), "hip")

            # A17: Reused auto/empty-GPU config WITHOUT GPU packs and WITHOUT --cpu MUST fail closed!
            with self.assertRaises(inst_mgr.InstallError):
                runner._stage_managed_config_payload(
                    p, entry, None, backend=None, allow_cpu=False, available_packs=[]
                )
            # A17: Reused auto/empty-GPU config WITH hip-rocm7 pack upgrades config to concrete backend='hip', gpus=[0]!
            staged_hip = runner._stage_managed_config_payload(
                p, entry, None, backend=None, allow_cpu=False, available_packs=["hip-rocm7"]
            )
            self.assertIsNotNone(staged_hip)
            assert staged_hip is not None
            self.assertIn("config_doc", staged_hip)
            self.assertEqual(staged_hip["config_doc"]["backend"], "hip")
            self.assertEqual(staged_hip["config_doc"]["gpus"], [0])

            # A17: Online setup resolves backend packs strictly from the SELECTED target online release (not stale active)!
            seed, pub = crypto.generate_ed25519_keypair(force_pure_python=True)
            fix_old = _make_signed_v2_bundle_r7(root / "old", version="2.0.0", packs=("cuda13",), priv_key=seed, pub_key=pub)
            fix_new = _make_signed_v2_bundle_r7(root / "new", version="2.0.1", packs=("hip-rocm7",), priv_key=seed, pub_key=pub)
            mgr = inst_mgr.InstallManager(p.data_dir, public_key=pub, production=True, expected_platform=fix_old["platform"])
            mgr.install_from_bundle(fix_old["bundle_zip"], public_key=pub, probe_binary=False)
            # Mock online fetch to serve fix_new (which has hip-rocm7, NOT cuda13) and capture staged_model_commit!
            captured_commits: List[Any] = []
            real_install_rset = inst_mgr.InstallManager.install_release_set

            def _capture_rset(self_m: Any, idx_doc: Any, **kw: Any):
                sc = kw.get("staged_model_commit")
                if sc is None and callable(kw.get("staged_model_commit_builder")):
                    sc = kw["staged_model_commit_builder"](["hip-rocm7"])
                captured_commits.append(sc)
                return inst_mgr.ReleaseSetResult(
                    version="2.0.1",
                    release_dir=p.data_dir / "releases" / "2.0.1",
                    core_binary=p.data_dir / "maya-core",
                    packs=("hip-rocm7",),
                    modules=("qwen4moe",),
                    active_release_json=p.data_dir / "active_release.json",
                    previous_version="2.0.0",
                    source="test",
                )

            with (
                mock.patch.object(inst_mgr.InstallManager, "verify_official_repo_discovery", return_value=None),
                mock.patch.object(inst_mgr.InstallManager, "fetch_and_verify_index", return_value=(fix_new["index_doc"], "test")),
                mock.patch.object(inst_mgr.InstallManager, "install_release_set", _capture_rset),
            ):
                bres = runner.run(
                    bootstrap.BootstrapOptions(
                        data_dir=p.data_dir,
                        model_id="qwen4moe",
                        index_url="https://github.com/mw00/MayaEngine/releases/download/v2.0.1/index.json",
                        public_key=pub,
                        production=True,
                        probe_binary=False,
                    )
                )
            self.assertTrue(bres.ok, bres.error)
            self.assertTrue(captured_commits and captured_commits[0]["config_doc"]["backend"] == "hip", captured_commits)

    # ------------------------------------------------------------------
    # A22: Launch reuse positive health, exact quant suffix, stored vs filename conflict & /proc/exe guard
    # ------------------------------------------------------------------

    def test_a22_launch_reuse_positive_health_exact_quant_and_proc_exe_identity(self) -> None:
        # 1. Exact trailing token quant matching: Maya-S MUST NOT match Maya-S-12GB.gguf!
        self.assertFalse(bootstrap.BootstrapRunner._filename_matches_exact_quant("Hy4.1-Flash-Maya-S-12GB.gguf", "Maya-S"))
        self.assertTrue(bootstrap.BootstrapRunner._filename_matches_exact_quant("Hy4.1-Flash-Maya-S.gguf", "Maya-S"))
        self.assertTrue(bootstrap.BootstrapRunner._filename_matches_exact_quant("Hy4.1-Flash-Maya-S-00001-of-00002.gguf", "Maya-S"))

        # 2. _is_pid_owned_by_current_user_maya MUST reject spoofed argv[0] when /proc/<pid>/exe points to a different executable!
        if os.name != "nt":
            with (
                mock.patch("maya_app.launch.os.readlink", return_value="/usr/bin/sleep"),
                mock.patch.object(Path, "read_bytes", return_value=b"maya-core\x00--serve\x00"),
            ):
                self.assertFalse(
                    launch._is_pid_owned_by_current_user_maya(os.getpid()),
                    "A22: spoofed argv[0] must fail when /proc/exe differs",
                )

        with tempfile.TemporaryDirectory(prefix="maya-r7-a22-") as td:
            root = Path(td)
            p = maya_paths.resolve_paths(data_dir=root / "data")
            p.ensure_dirs()
            g_q8 = _make_gguf(root / "Qwen4-35B-A3B-Q8_0.gguf", arch="qwen3moe")

            # 3. Conflicting stored quant vs filename quant MUST be rejected on reuse!
            cfg_conflict = p.managed_configs_dir / "qwen4moe.json"
            cfg_conflict.write_text(
                json.dumps({"schema": 2, "model_id": "qwen4moe", "model_path": str(g_q8), "quant": "Q4_K_M", "backend": "cuda", "gpus": [0]}),
                encoding="utf-8",
            )
            self.assertFalse(
                bootstrap.BootstrapRunner(p)._is_existing_config_usable(
                    cfg_conflict, bootstrap.resolve_catalog_model("qwen4moe"), quant_id="Q4_K_M"
                )
            )
            sel_conflict = launch._load_saved_model_selection(
                p, requested_model_id="qwen4moe", requested_quant_id="Q4_K_M"
            )
            self.assertNotEqual(sel_conflict[2], "ok", f"A22: conflicting stored vs filename quant must fail: {sel_conflict}")

            # 4. Unloaded instance with no saved selection & no explicit target MUST require express allow_empty_start!
            def _run_reuse_probe(health_doc: Dict[str, Any], *, allow_empty_start: bool = False) -> launch.LaunchOutcome:
                ex_inst = {"host": "127.0.0.1", "port": 18080, "url": "http://127.0.0.1:18080", "health": health_doc}
                with mock.patch.object(launch.InstanceLock, "check_running_verified_instance", return_value=ex_inst):
                    return launch.run_launch(
                        data_dir=p.data_dir,
                        host="127.0.0.1",
                        port=18080,
                        open_browser=False,
                        dry_run=True,
                        production=False,
                        allow_empty_start=allow_empty_start,
                    )

            # Remove conflicting config first so there is NO saved selection!
            cfg_conflict.unlink()
            res_unloaded_no = _run_reuse_probe({"status": "ok", "model_loaded": False}, allow_empty_start=False)
            self.assertNotEqual(res_unloaded_no.action, "reused", "A22: unloaded instance without selection must require express allow_empty_start")
            res_unloaded_yes = _run_reuse_probe({"status": "ok", "model_loaded": False}, allow_empty_start=True)
            self.assertEqual(res_unloaded_yes.action, "reused", res_unloaded_yes)

            # 5. Saved selection requires positive health model_id AND model_path agreement!
            cfg_ok = p.managed_configs_dir / "qwen4moe.json"
            cfg_ok.write_text(
                json.dumps({"schema": 2, "model_id": "qwen4moe", "model_path": str(g_q8), "quant": "Q8_0", "backend": "cuda", "gpus": [0]}),
                encoding="utf-8",
            )
            (p.config_dir / "selected_model.json").write_text(
                json.dumps({"schema": 1, "model_id": "qwen4moe", "config_file": "qwen4moe.json", "quant_id": "Q8_0"}),
                encoding="utf-8",
            )
            # Missing health model_id -> refused!
            self.assertNotEqual(
                _run_reuse_probe({"status": "ok", "model_loaded": True, "model_path": str(g_q8)}).action,
                "reused",
            )
            # Missing health model_path -> refused!
            self.assertNotEqual(
                _run_reuse_probe({"status": "ok", "model_loaded": True, "model_id": "qwen4moe"}).action,
                "reused",
            )
            # Positive matching health model_id + model_path -> accepted!
            res_ok_reuse = _run_reuse_probe(
                {"status": "ok", "model_loaded": True, "model_id": "qwen4moe", "model_path": str(g_q8), "quant": "Q8_0"}
            )
            self.assertEqual(res_ok_reuse.action, "reused", res_ok_reuse)

    # ------------------------------------------------------------------
    # A24 + A25: Int32 bounds, dflash2 glm53-only, repeated --ctx stripping & HTTP effective context
    # ------------------------------------------------------------------

    def test_a24_a25_int32_bounds_dflash2_glm53_only_and_repeated_ctx_precedence(self) -> None:
        with tempfile.TemporaryDirectory(prefix="maya-r7-a24-a25-") as td:
            root = Path(td)
            cdir = root / "configs"
            cdir.mkdir()
            g_q4 = _make_gguf(root / "qwen4.gguf", arch="qwen3moe")
            g_glm = _make_gguf(root / "glm53.gguf", arch="glm53", extra_kv={"glm53.block_count": 45, "glm53.expert_count": 288})
            draft_f = root / "draft.gguf"
            draft_f.write_bytes(b"GGUF" + b"\x00" * 32)
            core_exe = root / "maya-core"
            core_exe.write_bytes(b"\x7fELF")

            cfg_q4 = cdir / "maya-qwen4moe.json"
            cfg_q4.write_text(
                json.dumps({
                    "schema": 2,
                    "model_id": "qwen4moe",
                    "model_path": str(g_q4),
                    "context": 2048,
                    "backend": "cuda",
                    "gpus": [0],
                    "args": ["--ctx", "1024", "--max-context=2048", "--extra-flag", "7"],
                }),
                encoding="utf-8",
            )
            cfg_glm = cdir / "maya-glm53.json"
            cfg_glm.write_text(
                json.dumps({"schema": 2, "model_id": "glm53", "model_path": str(g_glm), "context": 4096, "backend": "cuda", "gpus": [0]}),
                encoding="utf-8",
            )
            ctrl = models_control.ModelsController(active_model_id="qwen4moe", configs_dir=cdir)
            rev_q4 = next(m["revision"] for m in ctrl.list_models()["models"] if m["file"] == "maya-qwen4moe.json")
            rev_glm = next(m["revision"] for m in ctrl.list_models()["models"] if m["file"] == "maya-glm53.json")

            # A24: Signed 32-bit max + 1 (2147483648) rejected in models_control AND cli.build_engine_command!
            for field in ("prefill_chunk", "ablate_layer", "expert_cache"):
                with self.assertRaises((models_control.ModelsControlError, supervisor.SwitchError)):
                    ctrl.update_model_settings({"file": "maya-qwen4moe.json", "settings": {field: 2147483648}, "expected_revision": rev_q4, "dry_run": True})
            with self.assertRaises(ValueError):
                cli.build_engine_command(
                    core_exe,
                    {"model_id": "qwen4moe", "model_path": str(g_q4), "prefill_chunk": 2147483648, "backend": "cuda", "gpus": [0]},
                )

            # A24: dflash2 allowed ONLY on glm53 (rejected on qwen4moe in both models_control and cli)!
            with self.assertRaises(models_control.ModelsControlError):
                ctrl.update_model_settings({"file": "maya-qwen4moe.json", "settings": {"draft": "dflash2", "draft_model": str(draft_f)}, "expected_revision": rev_q4, "dry_run": True})
            with self.assertRaises(ValueError):
                cli.build_engine_command(
                    core_exe,
                    {"model_id": "qwen4moe", "model_path": str(g_q4), "draft": "dflash2", "draft_model": str(draft_f), "backend": "cuda", "gpus": [0]},
                )
            ok_glm_prev = ctrl.update_model_settings(
                {"file": "maya-glm53.json", "settings": {"draft": "dflash2", "draft_model": str(draft_f)}, "expected_revision": rev_glm, "dry_run": True}
            )
            self.assertIn("--draft-model", ok_glm_prev["command"]["args"])

            # A25: Repeated --ctx / --max-context in saved extra args MUST be stripped so explicit CLI 8192 wins ONCE
            # across initial start, model switch, AND rollback!
            cfg_obj = json.loads(cfg_q4.read_text(encoding="utf-8"))
            init_cmd = cli.build_engine_command(
                core_exe,
                {**cfg_obj, "ctx_max": 8192},
                extra_engine_args=cfg_obj["args"],
            )
            self.assertEqual(init_cmd.count("--max-context"), 1, init_cmd)
            self.assertEqual(init_cmd[init_cmd.index("--max-context") + 1], "8192")
            self.assertNotIn("--ctx", init_cmd)
            self.assertIn("--extra-flag", init_cmd)

            switched_cmd = cli._apply_context_to_command(
                ["maya-core", "--model", str(g_glm), "--max-context", "4096", "--ctx", "1024", "--serve"], 8192
            )
            self.assertEqual(switched_cmd.count("--max-context"), 1)
            self.assertEqual(switched_cmd[switched_cmd.index("--max-context") + 1], "8192")
            self.assertNotIn("--ctx", switched_cmd)

            rollback_cmd = cli._apply_context_to_command(init_cmd + ["--ctx", "512"], 8192)
            self.assertEqual(rollback_cmd.count("--max-context"), 1)
            self.assertEqual(rollback_cmd[rollback_cmd.index("--max-context") + 1], "8192")
            self.assertNotIn("--ctx", rollback_cmd)

            # A25: HTTP /api/context + real server_settings.json + live switch & rollback precedence!
            class _CtxEng:
                def __init__(self, max_ctx: int = 0, model_id: str = "qwen4moe") -> None:
                    self.is_running = True
                    self.max_context = max_ctx
                    self.parallel = 1
                    self.model_id = model_id
                    self.info: Dict[str, Any] = {"model_id": model_id, "id": model_id}
                    self.cmd: Tuple[str, ...] = ()
                    self.env: Dict[str, str] = {}
                def health(self) -> Dict[str, Any]:
                    return {
                        "running": True,
                        "status": "ok",
                        "model": self.model_id,
                        "model_id": self.model_id,
                        "max_context": self.max_context,
                        "parallel": 1,
                    }
                def start(self) -> None:
                    self.is_running = True
                def stop(self) -> None:
                    self.is_running = False
                def close(self) -> None:
                    self.is_running = False

            data_ctx = root / "data_ctx"
            data_ctx.mkdir(parents=True, exist_ok=True)
            settings_path = data_ctx / "settings.json"
            srv_settings_path = data_ctx / "server_settings.json"
            # Write a DIFFERENT saved override (4096) in the REAL server_settings.json!
            srv_settings_path.write_text(json.dumps({"context": 4096}), encoding="utf-8")

            recorded_specs: List[Any] = []
            fail_on_model = {"id": ""}

            def _make_eng_for_spec(spec: Any) -> Any:
                recorded_specs.append((spec.model_id, spec.max_context, (spec.config or {}).get("settings", {}).get("ctx_max")))
                if spec.model_id == fail_on_model["id"]:
                    raise RuntimeError("simulated switch start failure")
                return _CtxEng(max_ctx=int(spec.max_context or 0), model_id=str(spec.model_id))

            srv = http_server.create_server(
                _CtxEng(max_ctx=8192),  # type: ignore[arg-type]
                host="127.0.0.1",
                port=0,
                explicit_cli_context=8192,
                data_dir=data_ctx,
                configs_dir=cdir,
                settings_file=settings_path,
                require_control_session=False,
                enable_web_ui=False,
            )
            srv.supervisor.set_engine_factory(_make_eng_for_spec)
            srv_thread = threading.Thread(target=srv.serve_forever, daemon=True)
            srv_thread.start()
            try:
                self.assertEqual(srv._context_override, 4096, "real server_settings.json must be loaded")
                port = srv.server_address[1]
                conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5.0)
                try:
                    conn.request("GET", "/api/context")
                    resp = conn.getresponse()
                    body = json.loads(resp.read().decode("utf-8"))
                finally:
                    conn.close()
                self.assertEqual(body["context"], 8192, f"A25: /api/context must report explicit CLI 8192, got {body}")

                # Real switch via ModelsController + EngineSupervisor: explicit CLI 8192 beats server_settings.json 4096!
                sw_ok = srv.models_controller.switch_model({"file": "maya-glm53.json"})
                self.assertTrue(sw_ok["ok"])
                self.assertEqual(recorded_specs[-1], ("glm53", 8192, 8192))

                # Real failed switch + rollback back to glm53: explicit CLI 8192 survives rollback!
                fail_on_model["id"] = "qwen4moe"
                with self.assertRaises((models_control.ModelsControlError, supervisor.SwitchError)):
                    srv.models_controller.switch_model({"file": "maya-qwen4moe.json"})
                self.assertEqual(recorded_specs[-2], ("qwen4moe", 8192, 8192))
                self.assertEqual(recorded_specs[-1][0], "glm53")
                self.assertEqual(recorded_specs[-1][1], 8192)
            finally:
                srv.shutdown()
                srv.server_close()
                srv_thread.join(timeout=2.0)

            # Without explicit CLI context, real server_settings.json (4096) governs GET /api/context, switch & rollback!
            recorded_specs.clear()
            fail_on_model["id"] = ""
            srv2 = http_server.create_server(
                _CtxEng(max_ctx=0),  # type: ignore[arg-type]
                host="127.0.0.1",
                port=0,
                explicit_cli_context=None,
                data_dir=data_ctx,
                configs_dir=cdir,
                settings_file=settings_path,
                require_control_session=False,
                enable_web_ui=False,
            )
            srv2.supervisor.set_engine_factory(_make_eng_for_spec)
            srv2_thread = threading.Thread(target=srv2.serve_forever, daemon=True)
            srv2_thread.start()
            try:
                port2 = srv2.server_address[1]
                conn = http.client.HTTPConnection("127.0.0.1", port2, timeout=5.0)
                try:
                    conn.request("GET", "/api/context")
                    body2 = json.loads(conn.getresponse().read().decode("utf-8"))
                finally:
                    conn.close()
                self.assertEqual(body2["context"], 4096, f"real server_settings.json 4096 expected, got {body2}")
                sw2 = srv2.models_controller.switch_model({"file": "maya-glm53.json"})
                self.assertTrue(sw2["ok"])
                self.assertEqual(recorded_specs[-1], ("glm53", 4096, 4096))
                # Update real server_settings.json via POST /api/context and verify persistence + next switch/rollback
                conn = http.client.HTTPConnection("127.0.0.1", port2, timeout=5.0)
                try:
                    raw_post = json.dumps({"context": 6144}).encode("utf-8")
                    conn.request("POST", "/api/context", body=raw_post, headers={"Content-Type": "application/json"})
                    self.assertEqual(conn.getresponse().status, 200)
                finally:
                    conn.close()
                self.assertEqual(json.loads(srv_settings_path.read_text(encoding="utf-8"))["context"], 6144)
                fail_on_model["id"] = "qwen4moe"
                with self.assertRaises((models_control.ModelsControlError, supervisor.SwitchError)):
                    srv2.models_controller.switch_model({"file": "maya-qwen4moe.json"})
                self.assertEqual(recorded_specs[-2], ("qwen4moe", 6144, 6144))
                self.assertEqual(recorded_specs[-1][0], "glm53")
                self.assertEqual(recorded_specs[-1][1], 4096)
            finally:
                srv2.shutdown()
                srv2.server_close()
                srv2_thread.join(timeout=2.0)

    # ------------------------------------------------------------------
    # A29: Deletion refuses stale foreign shard, duplicate indices, incomplete & empty shard lists
    # ------------------------------------------------------------------

    def test_a29_deletion_refuses_stale_foreign_shard_duplicate_and_incomplete_groups(self) -> None:
        with tempfile.TemporaryDirectory(prefix="maya-r7-a29-") as td:
            root = Path(td)
            mdir = root / "models"
            mdir.mkdir()
            a1 = _make_gguf(mdir / "ModelA-00001-of-00002.gguf", arch="qwen3moe")
            a2 = _make_gguf(mdir / "ModelA-00002-of-00002.gguf", arch="qwen3moe")
            b1 = _make_gguf(mdir / "ModelB-00001-of-00002.gguf", arch="qwen3moe")
            b2 = _make_gguf(mdir / "ModelB-00002-of-00002.gguf", arch="qwen3moe")

            cdir = root / "configs"
            cdir.mkdir()
            ctrl = models_control.ModelsController(active_model_id="qwen4moe", configs_dir=cdir)

            # 1. Stale foreign shard from ModelB in ModelA's config MUST be refused (NEVER unioned into deletion)!
            with self.assertRaises(models_control.ModelsControlError):
                ctrl._expand_config_weight_paths(
                    {"model_path": str(a1), "shards": [str(a1), str(a2), str(b1)]}, strict=True
                )

            # 2. Empty declared shards list MUST be treated as uncertain and refused!
            with self.assertRaises(models_control.ModelsControlError):
                ctrl._expand_config_weight_paths({"model_path": str(a1), "shards": []}, strict=True)

            # 3. Incomplete shard list (missing part 2) MUST be refused!
            with self.assertRaises(models_control.ModelsControlError):
                ctrl._expand_config_weight_paths({"model_path": str(a1), "shards": [str(a1)]}, strict=True)

            # 4. Complete consistent shard list succeeds and includes ONLY ModelA's 2 files!
            ok_paths = ctrl._expand_config_weight_paths(
                {"model_path": str(a1), "shards": [str(a1), str(a2)]}, strict=True
            )
            self.assertEqual(ok_paths, {a1.resolve(), a2.resolve()})
            self.assertNotIn(b1.resolve(), ok_paths)
            self.assertNotIn(b2.resolve(), ok_paths)

            # 5. Incomplete group on disk (missing shard 2) refused under strict=True!
            inc_dir = root / "incomplete"
            inc1 = _make_gguf(inc_dir / "Solo-00001-of-00002.gguf", arch="qwen3moe")
            with self.assertRaises(models_control.ModelsControlError):
                models_control.ModelsController._expand_related_model_paths(inc1, strict=True)

    # ------------------------------------------------------------------
    # N04: Connected stderr callback + concurrent supervisor.status() polling on verbose child
    # ------------------------------------------------------------------

    def test_n04_connected_stderr_callback_concurrent_status_polling_no_deadlock(self) -> None:
        if os.name == "nt":
            self.skipTest("POSIX verbose child subprocess test")
        with tempfile.TemporaryDirectory(prefix="maya-r7-n04-") as td:
            child_py = Path(td) / "verbose_engine.py"
            child_py.write_text(
                "import sys, time\n"
                "for i in range(1800):\n"
                "    sys.stderr.write(f'[load] loading tensor {i:04d}/1800 ' + ('X' * 160) + '\\n')\n"
                "    if i % 60 == 0:\n"
                "        sys.stderr.flush()\n"
                "sys.stderr.flush()\n"
                "sys.stdout.write('INFO model=qwen4moe arch=qwen3moe\\n')\n"
                "sys.stdout.write('READY 4096 1\\n')\n"
                "sys.stdout.flush()\n"
                "for line in sys.stdin:\n"
                "    if 'QUIT' in line:\n"
                "        break\n",
                encoding="utf-8",
            )
            # Connect the REAL supervisor.update_progress_from_log callback to EngineProcess!
            sup_box: List[supervisor.EngineSupervisor] = []

            def _make_eng(_spec: Any = None) -> engine_process.EngineProcess:
                return engine_process.EngineProcess(
                    [sys.executable, "-u", str(child_py)],
                    ready_timeout=15.0,
                    on_stderr_line=(lambda ln: sup_box[0].update_progress_from_log(ln) if sup_box else None),
                )

            eng0 = _make_eng()
            sup = supervisor.EngineSupervisor(
                eng0,
                initial_spec=supervisor.ModelRuntimeSpec(model_id="qwen4moe"),
                lazy_load=True,
                engine_factory=_make_eng,
            )
            sup_box.append(sup)

            stop_poll = threading.Event()
            poll_count = {"n": 0}
            poll_errors: List[BaseException] = []

            def _poll_status() -> None:
                while not stop_poll.is_set():
                    try:
                        st = sup.status()
                        if isinstance(st, supervisor.SupervisorStatus):
                            poll_count["n"] += 1
                    except BaseException as exc:
                        poll_errors.append(exc)
                        return

            pollers = [threading.Thread(target=_poll_status, daemon=True) for _ in range(2)]
            for t in pollers:
                t.start()
            try:
                t0 = time.monotonic()
                sup.ensure_started()
                elapsed = time.monotonic() - t0
                self.assertLess(elapsed, 12.0, f"N04: verbose startup with concurrent status polling stalled ({elapsed:.2f}s)")
                self.assertGreater(poll_count["n"], 5, "concurrent status polling must actually run during startup")
                self.assertEqual(poll_errors, [])
            finally:
                stop_poll.set()
                for t in pollers:
                    t.join(timeout=2.0)
                sup.unload()

    # ------------------------------------------------------------------
    # N05: Requested max_jobs=1 honoured, Timer ctor rollback & mandatory owner_job on reserve_bytes
    # ------------------------------------------------------------------

    def test_n05_stream_registry_cap_one_timer_ctor_rollback_and_required_owner(self) -> None:
        # 1. Requested total_cap=1 MUST be honoured (never silently raised to 4)!
        reg1 = http_server._ResumableStreamRegistry(max_jobs=1, max_live_jobs=1, max_total_bytes=65536)
        j1 = reg1.create(owner_id="only1")
        with self.assertRaises(http_server.StreamRegistryError):
            reg1.create(owner_id="second_must_fail")
        j1.finish()

        # 2. Failure inside threading.Timer.__init__ MUST roll back reservation AND job cleanly!
        reg2 = http_server._ResumableStreamRegistry(max_jobs=2, max_live_jobs=2, max_total_bytes=65536, max_live_ttl_s=10.0)
        with mock.patch("maya_app.serve.http_server.threading.Timer", side_effect=RuntimeError("timer ctor failed")):
            with self.assertRaises(RuntimeError):
                reg2.create(owner_id="ctor_boom")
        self.assertEqual(len(reg2._jobs), 0, "N05: Timer ctor failure must leave 0 registered jobs")
        self.assertEqual(reg2.total_reserved_bytes, 0, "N05: Timer ctor failure must roll back byte charge")

        # 3. Direct reserve_bytes without owner_job MUST raise ValueError (no unowned charge leaks)!
        with self.assertRaises(ValueError):
            reg2.reserve_bytes(128)
        self.assertEqual(reg2.total_reserved_bytes, 0)

    # ------------------------------------------------------------------
    # L1 P0-02, L1 P1-01, L1 P1-02, L1 P1-08: Cutover mandatory bindings & structured JSON
    # ------------------------------------------------------------------

    def test_l1_p0_02_p1_01_p1_02_p1_08_cutover_mandatory_bindings_and_structured_json(self) -> None:
        now_iso = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        wmap = {mid: f"{i:064x}" for i, mid in enumerate(maya_core_cutover.CUTOVER_ORDER, 1)}
        mmap = {mid: f"{(i + 50):064x}" for i, mid in enumerate(maya_core_cutover.CUTOVER_ORDER, 1)}

        def _make_green(policy: str = "matched_v1245") -> Tuple[Dict[str, Any], Dict[str, Any]]:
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
                    "matched_v1245_tok_s": 110.0,
                    "cross_platform_checks": {k: True for k in maya_core_cutover.CROSS_PLATFORM_CHECKS},
                    "real_weight_verified": True,
                    "measured_at": now_iso,
                    "commit": "1234567890abcdef1234567890abcdef12345678",
                    "stage_id": "2.0.0:linux-x86_64",
                    "inventory_sha256": maya_core_cutover.canonical_inventory_sha256({"app": "d" * 64, "packs": {"cuda13": "e" * 64}, "modules": mmap}),
                    "binary_sha256": "a" * 64,
                    "weight_sha256": wmap[mid],
                    "module_sha256": mmap[mid],
                    "app_sha256": "d" * 64,
                    "pack_id": "cuda13",
                    "pack_sha256": "e" * 64,
                    "variant": f"{mid}-q4",
                    "platform": "linux-x86_64",
                    "workload": "p512_tg128",
                    "comparison_build": "v1.2.45" if policy == "matched_v1245" else "v1.2.43",
                    "comparison_binary_sha256": "f" * 64 if policy == "matched_v1245" else "c" * 64,
                    "comparison_weight_sha256": wmap[mid],
                    "comparison_variant": f"{mid}-q4",
                    "comparison_platform": "linux-x86_64",
                    "comparison_workload": "p512_tg128",
                }
            pol = maya_core_cutover.CutoverPolicy(enforce_stage_order=True, comparison_policy=policy)
            rep = maya_core_cutover.build_status_report(
                ev,
                policy=pol,
                retirement_gate_results={
                    **{k: True for k in maya_core_cutover.RETIREMENT_GATE_CHECKS},
                    "files_scanned": {"hygiene": 45, "retired": 30, "urls": 20, "installed_tree": 90},
                    "retirement_mode": "retain-out-of-scope",
                    "retired_models_checked": list(maya_core_cutover.CUTOVER_ORDER),
                    "url_scope": "core",
                    "release_evidence_mode": True,
                    "distribution_approved": True,
                    "release_version": "2.0.0",
                    "stage_id": "2.0.0:linux-x86_64",
                    "staged_index_sha256": "7" * 64,
                },
            )
            rel_inv = {"app": "d" * 64, "packs": {"cuda13": "e" * 64}, "modules": mmap}
            rel = {
                "commit": "1234567890abcdef1234567890abcdef12345678",
                "version": "2.0.0",
                "stage_id": "2.0.0:linux-x86_64",
                "inventory_sha256": maya_core_cutover.canonical_inventory_sha256(rel_inv),
                "binary_sha256": "a" * 64,
                "platform": "linux-x86_64",
                "comparison_policy": policy,
                "weight_sha256_by_model": wmap,
                "allowed_variants_by_model": {mid: [f"{mid}-q4"] for mid in maya_core_cutover.CUTOVER_ORDER},
                "workload": "p512_tg128",
                "release_inventory": rel_inv,
                "trusted_comparison_baselines": {
                    "v1.2.43": {"binary_sha256": "c" * 64},
                    "v1.2.45": {"binary_sha256": "f" * 64},
                },
            }
            return rep, rel

        rep_45, rel_45 = _make_green("matched_v1245")
        stage_truth_r7 = {
            "stage_id": "2.0.0:linux-x86_64",
            "version": "2.0.0",
            "platform": "linux-x86_64",
            "staged_index_sha256": "7" * 64,
            "core_archive_sha256": "8" * 64,
            "binary_sha256": "a" * 64,
            "release_inventory": rel_45["release_inventory"],
            "inventory_sha256": rel_45["inventory_sha256"],
            "shipped_packs": ["cuda13"],
        }
        with mock.patch.object(maya_core_cutover, "derive_stage_release_inventory", return_value=stage_truth_r7):
            self.assertEqual(
                maya_core_cutover.validate_cutover_json(
                    rep_45, require_all_ready=True, proposed_release=rel_45, staged_release_dir=Path("/tmp/maya-r7-stage")
                ),
                [],
            )

        # L1 P0-02: Omitting OR mutating ONLY app_sha256, pack_id, or pack_sha256 MUST fail!
        for field in ("app_sha256", "pack_id", "pack_sha256"):
            r_omit = json.loads(json.dumps(rep_45))
            r_omit["evidence"]["qwen4moe"].pop(field)
            errs = maya_core_cutover.validate_cutover_json(r_omit, require_all_ready=True, proposed_release=rel_45)
            self.assertTrue(errs, f"L1 P0-02: omitting {field} must fail")
        # Changing ONLY staged app digest or pack digest in proposed_release MUST fail!
        rel_diff_app = json.loads(json.dumps(rel_45))
        rel_diff_app["release_inventory"]["app"] = "9" * 64
        self.assertTrue(maya_core_cutover.validate_cutover_json(rep_45, require_all_ready=True, proposed_release=rel_diff_app))
        rel_diff_pack = json.loads(json.dumps(rel_45))
        rel_diff_pack["release_inventory"]["packs"]["cuda13"] = "8" * 64
        self.assertTrue(maya_core_cutover.validate_cutover_json(rep_45, require_all_ready=True, proposed_release=rel_diff_pack))
        # Contradictory release_inventory vs components aliases MUST fail!
        rel_contra = json.loads(json.dumps(rel_45))
        rel_contra["components"] = {"app": "0" * 64, "packs": {"cuda13": "e" * 64}, "modules": mmap}
        self.assertTrue(maya_core_cutover.validate_cutover_json(rep_45, require_all_ready=True, proposed_release=rel_contra))

        # L1 P1-01: v1.2.450 prefix spoof rejected; conflicting matched rate aliases rejected; missing historical archive entry rejected!
        rep_450 = json.loads(json.dumps(rep_45))
        rep_450["evidence"]["qwen4moe"]["comparison_build"] = "v1.2.450"
        rel_450 = json.loads(json.dumps(rel_45))
        rel_450["trusted_comparison_baselines"]["v1.2.450"] = {"binary_sha256": "f" * 64}
        self.assertTrue(maya_core_cutover.validate_cutover_json(rep_450, require_all_ready=True, proposed_release=rel_450))

        rep_alias = json.loads(json.dumps(rep_45))
        rep_alias["evidence"]["qwen4moe"]["v1245_tok_s"] = 999.0
        self.assertTrue(maya_core_cutover.validate_cutover_json(rep_alias, require_all_ready=True, proposed_release=rel_45))

        rep_hist, rel_hist = _make_green("historical_v1243_or_ceiling")
        rel_hist["trusted_comparison_baselines"] = {"v1.2.45": {"binary_sha256": "f" * 64}}  # missing v1.2.43!
        self.assertTrue(maya_core_cutover.validate_cutover_json(rep_hist, require_all_ready=True, proposed_release=rel_hist))

        # L1 P1-02: JSON object inside target_src_dirs returns error list (no TypeError!) AND --validate-docs --json prints JSON!
        rep_obj = json.loads(json.dumps(rep_45))
        rep_obj["retirement_plan"]["target_src_dirs"] = [{"bad": "dict"}]
        errs_obj = maya_core_cutover.validate_cutover_json(rep_obj, require_all_ready=False)
        self.assertTrue(any("list of strings" in e for e in errs_obj), errs_obj)

        doc_buf = io.StringIO()
        with mock.patch("sys.stdout", doc_buf):
            rc_docs = maya_core_cutover.main(["--validate-docs", "--json", "--root", str(REPO_ROOT)])
        self.assertEqual(rc_docs, 0)
        doc_json = json.loads(doc_buf.getvalue())
        self.assertTrue(doc_json["passed"])

        # L1 P1-08: Bare booleans without files_scanned rejected; zero count or missing scope rejected!
        rep_bare = json.loads(json.dumps(rep_45))
        rep_bare["retirement_gate_results"] = {k: True for k in maya_core_cutover.RETIREMENT_GATE_CHECKS}
        self.assertTrue(maya_core_cutover.validate_cutover_json(rep_bare, require_all_ready=True, proposed_release=rel_45))

        rep_zero = json.loads(json.dumps(rep_45))
        rep_zero["retirement_gate_results"]["files_scanned"]["urls"] = 0
        self.assertTrue(maya_core_cutover.validate_cutover_json(rep_zero, require_all_ready=True, proposed_release=rel_45))

    # ------------------------------------------------------------------
    # L1 P0-04, L1 P0-05, L1 P1-05, A16 + L1 P2-01, A28
    # ------------------------------------------------------------------

    def test_l1_p0_04_p0_05_a16_a28_l1_p1_05_release_pack_deferred_pub_compat_map_and_full_inventory(self) -> None:
        if os.name == "nt":
            self.skipTest("POSIX ELF / installer staging test")
        with tempfile.TemporaryDirectory(prefix="maya-r7-l1-all-") as td:
            root = Path(td)
            seed, pub = crypto.generate_ed25519_keypair(force_pure_python=True)
            plat = ri.current_platform_id()
            elf = b"\x7fELF\x02\x01\x01\x00" + b"\x00" * 56

            eng_bin = root / "maya-core"
            eng_bin.write_bytes(elf)
            eng_bin.chmod(0o755)
            pack_lib = root / "maya-backend-cuda13.so"
            pack_lib.write_bytes(elf)
            all_mods: Dict[str, Path] = {}
            for mid in maya_core_release_pack.IN_SCOPE_MODELS:
                mdir = root / "mods" / mid
                mdir.mkdir(parents=True, exist_ok=True)
                mdoc = json.loads((REPO_ROOT / "models" / mid / "manifest.json").read_text(encoding="utf-8"))
                cspec = next(e for e in ri.PRODUCTION_CATALOGUE_DOC["models"] if e["id"] == mid)
                mdoc.update({
                    "module_version": cspec["module_version"],
                    "formats": list(cspec["formats"]),
                    "gguf_architecture": list(cspec["gguf_architecture"]),
                    "hf_model_types": list(cspec["hf_model_types"]),
                    "build_id": f"{VERSION}-r7-{mid}",
                })
                (mdir / "manifest.json").write_text(json.dumps(mdoc), encoding="utf-8")
                mlib = mdir / f"maya-model-{mid}.so"
                mlib.write_bytes(elf)
                all_mods[mid] = mdir

            # L1 P0-04: Failed post-staging version check MUST NOT publish final index.json or index.json.sig!
            fail_out = root / "deferred_fail"
            bad_ver_proc = subprocess.CompletedProcess([str(eng_bin), "--version"], 0, "maya-core 1.9.9\n", "")
            with (
                mock.patch.dict(repo_identity.PINNED_RELEASE_PUBLIC_KEYS, {"maya-v2-release-2026": pub.hex()}, clear=False),
                mock.patch("tools.check_version_consistency.subprocess.run", return_value=bad_ver_proc),
            ):
                with self.assertRaises(maya_core_release_pack.ReleasePackError):
                    maya_core_release_pack.stage_production_release(
                        out_dir=fail_out,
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
            self.assertFalse((fail_out / "index.json").exists(), "L1 P0-04: failed stage must NOT publish index.json")
            self.assertFalse((fail_out / "index.json.sig").exists(), "L1 P0-04: failed stage must NOT publish index.json.sig")

            # L1 P0-05: Renamed or nested module library MUST be rejected (must match direct maya-model-<id>.so)!
            bad_mod_dir = root / "bad_mod_nested"
            (bad_mod_dir / "sub").mkdir(parents=True)
            (bad_mod_dir / "sub" / "maya-model-qwen4moe.so").write_bytes(elf)
            mods_nested = dict(all_mods)
            mods_nested["qwen4moe"] = bad_mod_dir
            with mock.patch.dict(repo_identity.PINNED_RELEASE_PUBLIC_KEYS, {"maya-v2-release-2026": pub.hex()}, clear=False):
                with self.assertRaises(maya_core_release_pack.ReleasePackError):
                    maya_core_release_pack.stage_production_release(
                        out_dir=root / "fail_nested",
                        engine_bin=eng_bin,
                        version=VERSION,
                        platform_id=plat,
                        base_url=f"https://github.com/mw00/MayaEngine/releases/download/v{VERSION}",
                        signing_seed=seed,
                        packs={"cuda13": pack_lib},
                        modules=mods_nested,
                        repo_root=REPO_ROOT,
                        ed25519_backend="pure",
                    )

            # Stage a FULL green 6-model production release!
            prod_out = root / "prod_ok"
            good_ver_proc = subprocess.CompletedProcess([str(eng_bin), "--version"], 0, f"maya-core {VERSION}\n", "")
            with (
                mock.patch.dict(repo_identity.PINNED_RELEASE_PUBLIC_KEYS, {"maya-v2-release-2026": pub.hex()}, clear=False),
                mock.patch("tools.check_version_consistency.subprocess.run", return_value=good_ver_proc),
            ):
                staged = maya_core_release_pack.stage_production_release(
                    out_dir=prod_out,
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
                # Verify ALL required notices & 16 SDK headers are inside core zip!
                with zipfile.ZipFile(prod_out / f"maya-core-{VERSION}-{plat}.zip", "r") as czf:
                    cnames = set(czf.namelist())
                    for notice_arc, _ in maya_core_release_pack.REQUIRED_CORE_NOTICE_MAP:
                        self.assertIn(notice_arc, cnames)
                    for sdk_hdr in maya_core_release_pack.REQUIRED_SDK_HEADERS:
                        self.assertIn(f"include/maya/{sdk_hdr}", cnames)

                # L1 P0-04: Observed production index refuses allow_partial_modules / disabled native / loopback!
                for kw in (
                    {"allow_partial_modules": True},
                    {"require_native_binaries": False},
                    {"allow_loopback_urls": True},
                ):
                    vr_bad = maya_core_release_pack.verify_staging_dir(
                        prod_out, pub.hex(), ed25519_backend="pure", production=False, core_bin=eng_bin, **kw
                    )
                    self.assertFalse(vr_bad.ok, f"L1 P0-04: observed production must refuse {kw}")

            # L1 P0-05: The selected release must include all six modules in the catalogue.
                mut_doc = json.loads((prod_out / "index.json").read_text(encoding="utf-8"))
                mut_doc.pop("signature", None)
                mut_doc["releases"][VERSION]["modules"].pop("ds4")
                mut_signed = crypto.sign_index(mut_doc, seed, key_id="maya-v2-release-2026", force_pure_python=True)
                with self.assertRaises(ri.ReleaseIndexError):
                    ri.verify_release_index(
                        mut_signed,
                        public_key={mut_signed["key_id"]: pub.hex()},
                        production=True,
                        expected_platform=plat,
                        require_all_in_scope_models=True,
                        force_pure_python=True,
                    )

            # A28: Wheel missing WHEEL or missing RECORD or corrupted RECORD rejected uniformly across ALL consumers!
            for label, whl_kw in (
                ("no_wheel", {"include_wheel": False}),
                ("no_record", {"include_record": False}),
                ("bad_record", {"corrupt_record": True}),
            ):
                bad_w = _make_complete_wheel(root / f"{label}.whl", **whl_kw)
                with zipfile.ZipFile(bad_w, "r") as zf:
                    self.assertFalse(validate_wheel_zip(zf, label=label, expected_version=VERSION)["ok"])
                self.assertTrue(check_legacy_retirement._inspect_built_package(REPO_ROOT, bad_w, VERSION))
                self.assertTrue(maya_core_release_pack._validate_wheel_bytes(bad_w.read_bytes(), label, expected_version=VERSION))
                bad_stage = root / f"stage_{label}"
                bad_stage.mkdir()
                shutil.copy2(bad_w, bad_stage / bad_w.name)
                with self.assertRaises(inst_mgr.InstallError):
                    inst_mgr.InstallManager(root / f"d_{label}", production=True)._validate_installed_app_dir(bad_stage, app_ver=VERSION)

            # L1 P1-05: Dual package root, extra .py inside maya_app/, stray .py outside maya_app/ ALL rejected!
            good_w = _make_complete_wheel(root / f"maya_engine-{VERSION}-py3-none-any.whl", version=VERSION)
            bp_f, bp_hashes = check_legacy_retirement._inspect_built_package_with_hashes(REPO_ROOT, good_w, VERSION)
            self.assertEqual(bp_f, [])
            inst_tree = root / "inst_p105"
            with zipfile.ZipFile(good_w, "r") as zf:
                for info in zf.infolist():
                    if info.filename.startswith("maya_app/"):
                        dst = inst_tree / "app" / info.filename
                        dst.parent.mkdir(parents=True, exist_ok=True)
                        dst.write_bytes(zf.read(info.filename))
            f_ok, n_ok = check_legacy_retirement.inspect_installed_tree(
                inst_tree, REPO_ROOT, canonical_version=VERSION, expected_package_hashes=bp_hashes
            )
            self.assertEqual(f_ok, [])
            self.assertGreater(n_ok, 40)

            # Extra .py inside app/maya_app/ -> rejected!
            rogue_in = inst_tree / "app" / "maya_app" / "rogue_extra.py"
            rogue_in.write_text("EVIL = 1\n", encoding="utf-8")
            f_ex, _ = check_legacy_retirement.inspect_installed_tree(
                inst_tree, REPO_ROOT, canonical_version=VERSION, expected_package_hashes=bp_hashes
            )
            self.assertTrue(any(f["kind"] == "unexpected_installed_file" for f in f_ex))
            rogue_in.unlink()

            # Dual package root (maya_app/__init__.py beside app/maya_app/__init__.py) -> rejected!
            dual_init = inst_tree / "maya_app" / "__init__.py"
            dual_init.parent.mkdir(parents=True, exist_ok=True)
            dual_init.write_text(f'__version__ = "{VERSION}"\n', encoding="utf-8")
            f_dual, _ = check_legacy_retirement.inspect_installed_tree(
                inst_tree, REPO_ROOT, canonical_version=VERSION, expected_package_hashes=bp_hashes
            )
            self.assertTrue(any(f["kind"] == "dual_package_root" for f in f_dual))
            shutil.rmtree(inst_tree / "maya_app")

            # A16 + L1 P2-01 (R9 upgraded): Give the index-only bundle a VALID detached signature so the
            # test specifically isolates the missing bundle manifest (and invalid wrapper/layout) rather than missing .sig!
            bundle_buf = io.BytesIO()
            with zipfile.ZipFile(bundle_buf, "w") as bzf:
                bzf.writestr("index.json", (prod_out / "index.json").read_bytes())
            tar_buf = io.BytesIO()
            with tarfile.open(fileobj=tar_buf, mode="w:gz") as tf:
                ti = tarfile.TarInfo("release-bundle.zip")
                bdata = bundle_buf.getvalue()
                ti.size = len(bdata)
                tf.addfile(ti, io.BytesIO(bdata))
                ti_pad = tarfile.TarInfo("pad.bin")
                pad_b = b"Z" * (128 * 1024)
                ti_pad.size = len(pad_b)
                tf.addfile(ti_pad, io.BytesIO(pad_b))
            inst_payload = tar_buf.getvalue()
            inst_sh = root / f"MayaEngine-{VERSION}-linux-x86_64.sh"
            inst_hdr = (
                "#!/bin/sh\n"
                f'INSTALLER_VERSION="{VERSION}"\n'
                f'EXPECTED_PAYLOAD_SHA256="{hashlib.sha256(inst_payload).hexdigest()}"\n'
                'BUILD_ALLOW_DEV="0"\n'
                "exit 0\n"
                "__MAYA_PAYLOAD_BELOW__\n"
            ).encode("utf-8")
            inst_bytes = inst_hdr + inst_payload
            inst_sh.write_bytes(inst_bytes)
            inst_sig = crypto.sign_ed25519(seed, inst_bytes, force_pure_python=True)
            (root / f"{inst_sh.name}.sig").write_text(inst_sig.hex() + "\n", encoding="ascii")
            li_chk, li_f = check_version_consistency._inspect_linux_installer_bounded(
                inst_sh,
                VERSION,
                root=REPO_ROOT,
                staged_index_canon_sha=check_version_consistency._canonical_index_sha256(
                    (prod_out / "index.json").read_bytes(), REPO_ROOT
                ),
                require_production=True,
                public_key=pub,
            )
            self.assertEqual(li_chk.get("linux_installer:signature_verified"), "exact", li_chk)
            self.assertTrue(li_f, "A16: index-only bundle MUST be rejected even with a valid outer signature")
            self.assertTrue(
                any(
                    "bundle_manifest" in str(e).lower()
                    or "bundle_verify" in str(e).lower()
                    or "bundle_manifest.json" in str(e).lower()
                    for e in li_f
                ),
                li_f,
            )


if __name__ == "__main__":
    unittest.main()
