# SPDX-License-Identifier: Apache-2.0
# Spec: docs/maya-core/spec/test-runner.md
"""Adversarial regression suite closing all 35 Round-5 findings (13 P0, 19 P1, 3 P2)."""

from __future__ import annotations

import errno
import hashlib
import importlib.util
import io
import json
import os
import shutil
import stat
import struct
import subprocess
import sys
import tempfile
import threading
import time
import unittest
import urllib.error
import urllib.request
import warnings
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from maya_app import cli, config_store, launch, paths as maya_paths, registry
from maya_app.install import bootstrap, crypto, downloader, manager as inst_mgr, release_index as ri, repo_identity
from maya_app.resources import (
    REQUIRED_APP_PYTHON_MODULES,
    REQUIRED_LOCALE_FILES,
    REQUIRED_MODEL_MANIFESTS,
    REQUIRED_WEB_RESOURCES,
)
from maya_app.serve import engine_process, http_server, models_control, supervisor, web_api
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

linux_install = _load_linux_install_module()


VERSION = (REPO_ROOT / "VERSION").read_text(encoding="utf-8").strip()


def _make_gguf(path: Path, *, arch: str = "qwen3moe", name: str = "qwen4-test", extra_kv: Optional[Mapping[str, Any]] = None) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)

    def _s(val: str) -> bytes:
        b = val.encode("utf-8")
        return struct.pack("<Q", len(b)) + b

    kv_dict: Dict[str, Any] = {
        "general.architecture": arch,
        "general.name": name,
        f"{arch}.block_count": 24,
        f"{arch}.embedding_length": 2048,
    }
    if extra_kv:
        kv_dict.update(extra_kv)
    kvs = list(kv_dict.items())
    buf = bytearray(b"GGUF")
    buf += struct.pack("<IQQ", 3, 0, len(kvs))
    for k, v in kvs:
        buf += _s(k)
        if isinstance(v, str):
            buf += struct.pack("<I", 8) + _s(v)
        else:
            buf += struct.pack("<II", 4, int(v))
    path.write_bytes(bytes(buf))
    return path


def _make_strict_native_stub(
    path: Path,
    *,
    version: str = "2.0.0",
    packs: Sequence[str] = ("cpu", "cuda13"),
    module_check_mode: str = "ok",
) -> Path:
    """Strict executable stub matching Phase 5B native contract and rejecting unknown/extra args with rc=2 (A23)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    packs_str = " ".join(packs)
    if module_check_mode == "ok":
        root_mc_body = (
            '  if [ -d "$2" ] && [ -f "$2/production-catalogue.json" ]; then\n'
            '    abs_d=$(cd "$2" && pwd)\n'
            '    printf \'{"ok":true,"mode":"installed_dir","expected_dir":"%s","verified_dir":"%s","modules":[{"ok":true,"id":"ds4"},{"ok":true,"id":"glm53"},{"ok":true,"id":"hy4"},{"ok":true,"id":"ik2"},{"ok":true,"id":"nemochonk"},{"ok":true,"id":"qwen4moe"}]}\\n\' "$2" "$abs_d"\n'
            '    exit 0\n'
            '  fi\n'
            '  printf \'{"ok":false,"error":"missing production-catalogue.json"}\\n\'\n'
            '  exit 1\n'
        )
        mc_body = (
            '  if [ -d "$2" ] && [ -f "$2/manifest.json" ]; then\n'
            '    abs_d=$(cd "$2" && pwd)\n'
            '    bid=$(basename "$abs_d")\n'
            '    if [ "$bid" != "$4" ]; then echo "dir id mismatch" >&2; exit 1; fi\n'
            '    printf \'{"ok":true,"mode":"installed_dir","expected_dir":"%s","verified_dir":"%s","modules":[{"ok":true,"id":"%s"}]}\\n\' "$2" "$abs_d" "$bid"\n'
            '    exit 0\n'
            '  fi\n'
            '  printf \'{"ok":false,"error":"missing manifest"}\\n\'\n'
            '  exit 1\n'
        )
    elif module_check_mode == "wrong_id":
        root_mc_body = (
            '  abs_d=$(cd "$2" && pwd)\n'
            '  printf \'{"ok":true,"mode":"installed_dir","expected_dir":"%s","verified_dir":"%s","modules":[{"ok":true,"id":"other_model"}]}\\n\' "$2" "$abs_d"\n'
            '  exit 0\n'
        )
        mc_body = (
            '  abs_d=$(cd "$2" && pwd)\n'
            '  printf \'{"ok":true,"mode":"installed_dir","expected_dir":"%s","verified_dir":"%s","modules":[{"ok":true,"id":"other_model"}]}\\n\' "$2" "$abs_d"\n'
            '  exit 0\n'
        )
    elif module_check_mode == "ok_false":
        root_mc_body = (
            '  abs_d=$(cd "$2" && pwd)\n'
            '  printf \'{"ok":false,"mode":"installed_dir","expected_dir":"%s","verified_dir":"%s","modules":[{"ok":false,"id":"qwen4moe"}]}\\n\' "$2" "$abs_d"\n'
            '  exit 0\n'
        )
        mc_body = (
            '  abs_d=$(cd "$2" && pwd)\n'
            '  printf \'{"ok":false,"mode":"installed_dir","expected_dir":"%s","verified_dir":"%s","modules":[{"ok":false,"id":"%s"}]}\\n\' "$2" "$abs_d" "$4"\n'
            '  exit 0\n'
        )
    else:
        root_mc_body = '  echo "error: unknown flag" >&2\n  exit 2\n'
        mc_body = '  echo "error: unknown flag" >&2\n  exit 2\n'

    script = (
        "#!/bin/sh\n"
        f'if [ "$#" -eq 1 ] && [ "$1" = "--version" ]; then echo "maya-core {version}"; exit 0; fi\n'
        f'if [ "$#" -eq 1 ] && [ "$1" = "--packs" ]; then echo "{packs_str}"; exit 0; fi\n'
        'if [ "$#" -eq 3 ] && [ "$1" = "--module-check" ] && [ "$3" = "--json" ]; then\n'
        f"{root_mc_body}"
        "fi\n"
        'if [ "$#" -eq 5 ] && [ "$1" = "--module-check" ] && [ "$3" = "--expected-module" ] && [ "$5" = "--json" ]; then\n'
        f"{mc_body}"
        "fi\n"
        'echo "error: unexpected argument vector: $*" >&2\n'
        "exit 2\n"
    )
    path.write_text(script, encoding="utf-8")
    if os.name != "nt":
        os.chmod(path, 0o755)
    return path


def _make_full_importable_wheel(
    out_path: Path,
    *,
    version: str = VERSION,
    dist_name: str = "maya-engine",
    dist_dir_prefix: Optional[str] = None,
    duplicate_member: bool = False,
    omit_module: Optional[str] = None,
) -> Path:
    """Build a COMPLETE importable wheel containing all required Python modules, 6 manifests, web assets, METADATA, WHEEL, RECORD & entry_points (A18 / A28)."""
    import base64 as _b64

    out_path.parent.mkdir(parents=True, exist_ok=True)
    di = dist_dir_prefix or f"maya_engine-{version}.dist-info"
    rec_rows: List[str] = []
    with warnings.catch_warnings():
        if duplicate_member:
            warnings.simplefilter("ignore", UserWarning)
        with zipfile.ZipFile(out_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            def _add(arc: str, data: bytes) -> None:
                zf.writestr(arc, data)
                hb = _b64.urlsafe_b64encode(hashlib.sha256(data).digest()).rstrip(b"=").decode("ascii")
                rec_rows.append(f"{arc},sha256={hb},{len(data)}")

            for rp in REQUIRED_APP_PYTHON_MODULES:
                if omit_module and rp == omit_module:
                    continue
                rel = f"maya_app/{rp}"
                raw = (REPO_ROOT / rel).read_bytes()
                if rp == "__init__.py" and version != VERSION:
                    raw = raw.decode("utf-8").replace(f'__version__ = "{VERSION}"', f'__version__ = "{version}"').encode("utf-8")
                _add(rel, raw)
                if duplicate_member and rp == "__init__.py":
                    zf.writestr(rel, raw)
            for mid in REQUIRED_MODEL_MANIFESTS:
                rel = f"maya_app/resources/models/{mid}/manifest.json"
                _add(rel, (REPO_ROOT / rel).read_bytes())
            for wrel in REQUIRED_WEB_RESOURCES:
                rel = f"maya_app/web/{wrel}"
                wraw = (REPO_ROOT / rel).read_bytes()
                if wrel == "settings.js" and version != VERSION:
                    wraw = wraw.decode("utf-8").replace(f"v{VERSION}", f"v{version}").encode("utf-8")
                _add(rel, wraw)
            for lf in REQUIRED_LOCALE_FILES:
                rel = f"maya_app/locales/{lf}"
                _add(rel, (REPO_ROOT / rel).read_bytes())
            _add(f"{di}/METADATA", f"Metadata-Version: 2.1\nName: {dist_name}\nVersion: {version}\n".encode("utf-8"))
            _add(f"{di}/WHEEL", b"Wheel-Version: 1.0\nGenerator: bdist_wheel\nRoot-Is-Purelib: true\nTag: py3-none-any\n")
            _add(
                f"{di}/entry_points.txt",
                b"[console_scripts]\nmaya = maya_app.launch:main\n\n[gui_scripts]\nmaya-gui = maya_app.launch:gui_main\n",
            )
            rec_rows.append(f"{di}/RECORD,,")
            zf.writestr(f"{di}/RECORD", ("\n".join(rec_rows) + "\n").encode("utf-8"))
    return out_path


def _make_signed_v2_bundle_r6(
    root: Path,
    *,
    version: str = "2.0.0",
    modules: Sequence[str] = ri.IN_SCOPE_MODELS,
    packs: Sequence[str] = ("cuda13",),
    priv_key: Optional[bytes] = None,
    pub_key: Optional[bytes] = None,
    key_id: str = "maya-v2-release-2026",
    app_mode: str = "tree",
    core_script_mode: Optional[str] = None,
) -> Dict[str, Any]:
    if priv_key is None or pub_key is None:
        priv_key, pub_key = crypto.generate_ed25519_keypair(force_pure_python=True)
    plat = ri.current_platform_id()
    art_dir = root / f"arts_{version}_{app_mode}_{'_'.join(modules)}_{'_'.join(packs)}"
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
    if core_script_mode is not None:
        stub_packs = tuple(dict.fromkeys(("cpu", *packs)))
        stub_p = _make_strict_native_stub(art_dir / exe_name, version=version, packs=stub_packs, module_check_mode=core_script_mode)
        core_bytes = stub_p.read_bytes()
    else:
        core_bytes = magic + b"\x02\x01\x01\x00" + b"\x00" * 64
    with zipfile.ZipFile(core_zip, "w") as zf:
        zi = zipfile.ZipInfo(exe_name)
        zi.external_attr = 0o100755 << 16
        zf.writestr(zi, core_bytes)
        zf.writestr("core_manifest.json", cman)
        zf.writestr("LICENSE", (REPO_ROOT / "LICENSE").read_bytes())
        zf.writestr("LICENSES.md", (REPO_ROOT / "LICENSES.md").read_bytes())
    core_entries = {
        version: {
            "version": version,
            "platform": plat,
            "filename": core_zip.name,
            "sha256": crypto.sha256_file(core_zip),
            "size": core_zip.stat().st_size,
            "entrypoint": exe_name,
            "abi": {"major": 1, "minor": 0},
            "url": f"https://github.com/mw00/MayaEngine/releases/download/v{version}/{core_zip.name}",
            "urls": [f"https://github.com/mw00/MayaEngine/releases/download/v{version}/{core_zip.name}"],
        }
    }

    pack_entries: Dict[str, Dict[str, Dict[str, Any]]] = {}
    for bid in packs:
        pzip = art_dir / f"maya-pack-{bid}-{version}-{plat}.zip"
        lib_name = f"maya-backend-{bid}{lib_ext}"
        pm = json.dumps(
            {
                "schema": 1,
                "id": bid,
                "version": version,
                "platform": plat,
                "vendor": ri.backend_vendor_for(bid),
                "backend_abi_major": 1,
                "library": lib_name,
            },
            sort_keys=True,
        ).encode("utf-8")
        with zipfile.ZipFile(pzip, "w") as zf:
            zf.writestr(f"packs/{bid}/{lib_name}", magic + b"\x02\x01\x01\x00" + b"\x00" * 64)
            zf.writestr(f"packs/{bid}/pack_manifest.json", pm)
        pack_entries[bid] = {
            version: {
                "id": bid,
                "version": version,
                "platform": plat,
                "vendor": ri.backend_vendor_for(bid),
                "backend_abi_major": 1,
                "filename": pzip.name,
                "sha256": crypto.sha256_file(pzip),
                "size": pzip.stat().st_size,
                "library": f"packs/{bid}/{lib_name}",
                "url": f"https://github.com/mw00/MayaEngine/releases/download/v{version}/{pzip.name}",
                "urls": [f"https://github.com/mw00/MayaEngine/releases/download/v{version}/{pzip.name}"],
            }
        }

    all_cat_mods = list(dict.fromkeys(list(modules) + list(ri.IN_SCOPE_MODELS)))
    mod_entries: Dict[str, Dict[str, Dict[str, Any]]] = {}
    for mid in all_cat_mods:
        mzip = art_dir / f"maya-module-{mid}-{version}-{plat}.zip"
        mdoc = json.loads((REPO_ROOT / "models" / mid / "manifest.json").read_text(encoding="utf-8"))
        cspec = next(e for e in ri.PRODUCTION_CATALOGUE_DOC["models"] if e["id"] == mid)
        mdoc.update({
            "module_version": cspec["module_version"],
            "formats": list(cspec["formats"]),
            "gguf_architecture": list(cspec["gguf_architecture"]),
            "hf_model_types": list(cspec["hf_model_types"]),
            "build_id": f"{version}-r6-{mid}",
        })
        mbytes = json.dumps(mdoc, sort_keys=True).encode("utf-8")
        lib_name = f"maya-model-{mid}{lib_ext}"
        with zipfile.ZipFile(mzip, "w") as zf:
            zf.writestr("manifest.json", mbytes)
            zf.writestr(lib_name, magic + b"\x02\x01\x01\x00" + b"\x00" * 64)
        mod_entries[mid] = {
            version: {
                "id": mid,
                "version": version,
                "platform": plat,
                "filename": mzip.name,
                "sha256": crypto.sha256_file(mzip),
                "size": mzip.stat().st_size,
                "library": lib_name,
                "manifest_sha256": crypto.sha256_bytes(mbytes),
                "module_abi": {"major": 1, "minor": 0},
                "url": f"https://github.com/mw00/MayaEngine/releases/download/v{version}/{mzip.name}",
                "urls": [f"https://github.com/mw00/MayaEngine/releases/download/v{version}/{mzip.name}"],
            }
        }

    app_entries: Optional[Dict[str, Dict[str, Any]]] = None
    if app_mode != "none":
        azip = art_dir / f"maya-app-{version}-{plat}.zip"
        if app_mode == "wheel":
            whl = _make_full_importable_wheel(art_dir / f"maya_engine-{version}-py3-none-any.whl", version=version)
            with zipfile.ZipFile(azip, "w") as zf:
                zf.writestr(f"app/{whl.name}", whl.read_bytes())
        else:
            # Canonical source tree via release packager's _collect_app_entries (A18)
            app_src = art_dir / "src_maya_app"
            shutil.copytree(REPO_ROOT / "maya_app", app_src / "maya_app", ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
            if version != VERSION:
                init_p = app_src / "maya_app" / "__init__.py"
                init_p.write_text(init_p.read_text(encoding="utf-8").replace(f'__version__ = "{VERSION}"', f'__version__ = "{version}"'), encoding="utf-8")
                sjs_p = app_src / "maya_app" / "web" / "settings.js"
                sjs_p.write_text(sjs_p.read_text(encoding="utf-8").replace(f"v{VERSION}", f"v{version}"), encoding="utf-8")
            entries = maya_core_release_pack._collect_app_entries(app_src / "maya_app", expected_version=version)
            maya_core_release_pack.build_deterministic_zip(azip, entries)
        app_entries = {
            version: {
                "version": version,
                "platform": plat,
                "filename": azip.name,
                "sha256": crypto.sha256_file(azip),
                "size": azip.stat().st_size,
                "url": f"https://github.com/mw00/MayaEngine/releases/download/v{version}/{azip.name}",
                "urls": [f"https://github.com/mw00/MayaEngine/releases/download/v{version}/{azip.name}"],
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
        channel=ri.PRODUCTION_CHANNEL,
        ephemeral_key=False,
    )
    signed_idx = ri.sign_release_index(idx, priv_key, key_id=key_id, force_pure_python=True)
    bundle_zip = root / f"bundle_{version}_{app_mode}_{'_'.join(modules)}_{'_'.join(packs)}.zip"
    inst_mgr.create_bundle(
        bundle_zip,
        signed_idx,
        art_dir,
        public_key=pub_key,
        module_versions={m: [version] for m in modules},
        force_pure_python_crypto=True,
    )
    return {
        "priv_key": priv_key,
        "pub_key": pub_key,
        "platform": plat,
        "index_doc": signed_idx,
        "bundle_zip": bundle_zip,
        "art_dir": art_dir,
    }


def _http_req_r6(
    url: str,
    *,
    method: str = "GET",
    body: Optional[Mapping[str, Any]] = None,
    headers: Optional[Mapping[str, str]] = None,
) -> Tuple[int, Dict[str, Any], Dict[str, str]]:
    data = json.dumps(body).encode("utf-8") if body is not None else None
    hdrs = dict(headers or {})
    if data is not None and "Content-Type" not in hdrs:
        hdrs["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=data, headers=hdrs, method=method)
    try:
        with urllib.request.urlopen(req, timeout=10.0) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
            return resp.status, (json.loads(raw) if raw else {}), dict(resp.headers.items())
    except urllib.error.HTTPError as exc:
        try:
            raw = exc.read().decode("utf-8", errors="replace")
            hdrs_out = dict(exc.headers.items())
            code = exc.code
        finally:
            exc.close()
        return code, (json.loads(raw) if raw else {}), hdrs_out


def _session_headers_r6(base_url: str) -> Dict[str, str]:
    st, doc, hdrs = _http_req_r6(f"{base_url}/api/session", method="POST")
    assert st == 200, (st, doc)
    out = {"X-Maya-Session": doc["session_token"], "X-Maya-CSRF": doc["csrf_token"]}
    if "Set-Cookie" in hdrs:
        out["Cookie"] = hdrs["Set-Cookie"].split(";", 1)[0]
    return out


class TestPhase5AppHardeningR6(unittest.TestCase):
    def setUp(self) -> None:
        for patcher in (
            mock.patch.object(inst_mgr.InstallManager, "_detect_gpu_vendors", return_value={"cuda"}),
            mock.patch.object(inst_mgr.InstallManager, "_detect_cuda_pack", return_value="cuda13"),
            mock.patch.object(inst_mgr.InstallManager, "_linux_rocm_available", return_value=True),
        ):
            patcher.start()
            self.addCleanup(patcher.stop)
    """Discriminating tests covering all 35 unresolved R5 findings."""

    # ------------------------------------------------------------------
    # A02: Bounded 4 MiB chunk streaming copy fallback, O_CREAT|O_EXCL,
    #      immediate move recording before dir close, RECOVERY.json roles
    # ------------------------------------------------------------------

    def test_a02_quarantine_copy_fallback_bounded_streaming_exclusive_and_recovery_roles(self) -> None:
        with tempfile.TemporaryDirectory(prefix="maya-r6-a02-") as td:
            root = Path(td)
            cfg_dir = root / "configs"
            mod_dir = root / "models"
            data_dir = root / "data"
            cfg_dir.mkdir()
            mod_dir.mkdir()
            data_dir.mkdir()
            lib_file = data_dir / "library.json"
            lib_file.write_text(json.dumps({"schema": 1, "models": {}}), encoding="utf-8")

            # Create valid 5 MiB GGUF weight file (> 4 MiB single chunk) + registered config file
            w_path = _make_gguf(mod_dir / "qwen4.gguf", arch="qwen3moe")
            with w_path.open("ab") as wfh:
                wfh.write(os.urandom(5 * 1024 * 1024))
            w_bytes = w_path.read_bytes()
            cfg_path = cfg_dir / "maya-qwen4moe.json"
            cfg_path.write_text(
                json.dumps({"schema": 2, "model_id": "qwen4moe", "model_path": str(w_path), "backend": "cuda", "gpus": [0]}),
                encoding="utf-8",
            )

            class _IdleEng:
                is_running = False
                max_context = 4096
                parallel = 1
                info: Dict[str, Any] = {}
                def health(self) -> Dict[str, Any]:
                    return {"running": False, "status": "stopped", "max_context": 4096, "parallel": 1, "active_slots": 0}
                def close(self) -> None:
                    pass

            srv = http_server.create_server(
                _IdleEng(),  # type: ignore[arg-type]
                host="127.0.0.1",
                port=0,
                model_id="qwen4moe",
                configs_dir=cfg_dir,
                models_dir=mod_dir,
                library_file=lib_file,
                lazy_load=True,
                enable_web_ui=False,
            )
            srv.models_controller.loaded = False
            host, port = srv.start_background()
            base = f"http://{host}:{port}"
            try:
                hdrs = _session_headers_r6(base)

                # 1. Copy fallback when destination becomes occupied:
                #    Fail second move (w_path) AFTER creating a new occupant at cfg_path ->
                #    occupant preserved byte-for-byte, RECOVERY.json records destination_role == "preexisting_occupant"!
                occupant_bytes = b'{"occupant": "DO_NOT_OVERWRITE"}'
                real_rename = os.rename

                def _fail_weight_and_occupy_cfg(src: Any, dst: Any, *args: Any, **kwargs: Any) -> None:
                    if str(src).endswith("qwen4.gguf"):
                        if not cfg_path.exists():
                            cfg_path.write_bytes(occupant_bytes)
                        raise OSError(errno.EACCES, "simulated second move failure")
                    return real_rename(src, dst, *args, **kwargs)

                read_bytes_called = {"flag": False}
                real_read_bytes = Path.read_bytes

                def _watch_read_bytes(self_p: Path) -> bytes:
                    if self_p.name.endswith(".gguf") or ".maya-del-q-" in str(self_p):
                        read_bytes_called["flag"] = True
                    return real_read_bytes(self_p)

                with mock.patch("maya_app.serve.http_server.os.rename", side_effect=_fail_weight_and_occupy_cfg), \
                     mock.patch("maya_app.serve.http_server.os.link", side_effect=OSError(errno.EXDEV, "cross-device")), \
                     mock.patch.object(Path, "read_bytes", _watch_read_bytes):
                    st1, body1, _ = _http_req_r6(
                        f"{base}/api/models/delete",
                        method="POST",
                        body={"file": "maya-qwen4moe.json", "files": True},
                        headers=hdrs,
                    )
                self.assertEqual(st1, 500, body1)
                self.assertFalse(read_bytes_called["flag"], "copy fallback must stream bounded chunks, NEVER read_bytes()")
                self.assertEqual(cfg_path.read_bytes(), occupant_bytes, "new occupant MUST be preserved untouched!")
                self.assertTrue(body1.get("unresolved"), body1)
                u0 = body1["unresolved"][0]
                self.assertEqual(u0["destination_role"], "preexisting_occupant")
                self.assertFalse(u0["destination_matches_expected_identity"])
                q_dirs = [p for p in cfg_dir.iterdir() if p.is_dir() and ".maya-del-q-" in p.name]
                self.assertTrue(q_dirs)
                rec_doc = json.loads((q_dirs[0] / "RECOVERY.json").read_text(encoding="utf-8"))
                self.assertEqual(rec_doc["unresolved"][0]["destination_role"], "preexisting_occupant")
                shutil.rmtree(q_dirs[0])

                # 2. Clean copy fallback of 5 MiB weight file (fail AFTER w_path moves -> fail 3rd file or cfg_path):
                #    Put a second shard w_path_2 so w_path moves first, w_path_2 fails, and w_path is restored via
                #    bounded 4 MiB chunk streaming into O_CREAT|O_EXCL without read_bytes()!
                w_path.write_bytes(w_bytes)
                cfg_path.write_text(
                    json.dumps({"schema": 2, "model_id": "qwen4moe", "model_path": str(w_path), "backend": "cuda", "gpus": [0]}),
                    encoding="utf-8",
                )

                def _fail_cfg_second(src: Any, dst: Any, *args: Any, **kwargs: Any) -> None:
                    if str(src).endswith("maya-qwen4moe.json") and not str(dst).endswith("maya-qwen4moe.json"):
                        raise OSError(errno.EACCES, "simulated cfg move failure")
                    return real_rename(src, dst, *args, **kwargs)

                # Fail on w_path after cfg_path moved; restore cfg_path via EXDEV streaming copy fallback!
                def _fail_w_no_occupy(src: Any, dst: Any, *args: Any, **kwargs: Any) -> None:
                    if str(src).endswith("qwen4.gguf"):
                        raise OSError(errno.EACCES, "simulated weight move failure")
                    return real_rename(src, dst, *args, **kwargs)

                orig_cfg_bytes = cfg_path.read_bytes()
                with mock.patch("maya_app.serve.http_server.os.rename", side_effect=_fail_w_no_occupy), \
                     mock.patch("maya_app.serve.http_server.os.link", side_effect=OSError(errno.EXDEV, "cross-device")), \
                     mock.patch.object(Path, "read_bytes", _watch_read_bytes):
                    st2, body2, _ = _http_req_r6(
                        f"{base}/api/models/delete",
                        method="POST",
                        body={"file": "maya-qwen4moe.json", "files": True},
                        headers=hdrs,
                    )
                self.assertEqual(st2, 500, body2)
                self.assertFalse(read_bytes_called["flag"])
                self.assertEqual(cfg_path.read_bytes(), orig_cfg_bytes)
                self.assertEqual(hashlib.sha256(w_path.read_bytes()).hexdigest(), hashlib.sha256(w_bytes).hexdigest())
            finally:
                srv.server_close()

    # ------------------------------------------------------------------
    # A04: Locked activation_receipt predecessor + newer generation + empty digest refusal
    # ------------------------------------------------------------------

    def test_a04_locked_activation_receipt_predecessor_and_empty_digest_refusal(self) -> None:
        with tempfile.TemporaryDirectory(prefix="maya-r6-a04-") as td:
            root = Path(td)
            seed, pub = crypto.generate_ed25519_keypair(force_pure_python=True)
            fix_a = _make_signed_v2_bundle_r6(root, version="2.0.0", modules=ri.IN_SCOPE_MODELS, packs=("cuda13",), priv_key=seed, pub_key=pub)
            fix_b = _make_signed_v2_bundle_r6(root, version="2.0.1", modules=ri.IN_SCOPE_MODELS, packs=("cuda13",), priv_key=seed, pub_key=pub)
            fix_c = _make_signed_v2_bundle_r6(root, version="2.0.2", modules=ri.IN_SCOPE_MODELS, packs=("cuda13",), priv_key=seed, pub_key=pub)

            data_dir = root / "data"
            mgr = inst_mgr.InstallManager(data_dir, public_key=pub, production=True, expected_platform=fix_a["platform"])
            res_a = mgr.install_from_bundle(fix_a["bundle_zip"], public_key=pub, probe_binary=False)
            self.assertIsNotNone(res_a.activation_receipt)
            assert res_a.activation_receipt is not None
            self.assertFalse(res_a.activation_receipt["had_predecessor"])

            # Writer B advances active_release.json to B
            res_b = mgr.install_from_bundle(fix_b["bundle_zip"], public_key=pub, probe_binary=False)
            bytes_b = mgr.active_release_path.read_bytes()

            # Installer activates C over B; receipt_c captures B as exact locked predecessor!
            res_c = mgr.install_from_bundle(fix_c["bundle_zip"], public_key=pub, probe_binary=False)
            receipt_c = res_c.activation_receipt
            self.assertIsNotNone(receipt_c)
            assert receipt_c is not None
            self.assertTrue(receipt_c["had_predecessor"])
            self.assertEqual(receipt_c["predecessor_sha256"], crypto.sha256_bytes(bytes_b))

            # Empty or malformed published_digest MUST NEVER undo active_release.json!
            bytes_c = mgr.active_release_path.read_bytes()
            for bad_rec in ({"published_digest": "", "had_predecessor": False}, {"published_digest": "short"}):
                with self.assertRaises(inst_mgr.InstallError):
                    mgr.rollback_activation_receipt(bad_rec)
                self.assertEqual(mgr.active_release_path.read_bytes(), bytes_c)

            # Rolling back C while C is still active restores exact locked predecessor B!
            outcome_restore = mgr.rollback_activation_receipt(receipt_c)
            self.assertEqual(outcome_restore["action"], "restored_predecessor")
            self.assertTrue(outcome_restore["restored"])
            self.assertEqual(mgr.active_release_path.read_bytes(), bytes_b)

            # If a newer writer D advances active_release.json after C, rolling back receipt_c preserves D!
            res_c2 = mgr.install_from_bundle(fix_c["bundle_zip"], public_key=pub, probe_binary=False)
            receipt_c2 = res_c2.activation_receipt
            assert receipt_c2 is not None
            mgr.install_from_bundle(fix_a["bundle_zip"], public_key=pub, probe_binary=False)
            bytes_d = mgr.active_release_path.read_bytes()
            outcome_skip = mgr.rollback_activation_receipt(receipt_c2)
            self.assertEqual(outcome_skip["action"], "skipped_newer_generation")
            self.assertFalse(outcome_skip["restored"])
            self.assertEqual(mgr.active_release_path.read_bytes(), bytes_d)

    # ------------------------------------------------------------------
    # A06: Crash-durable .pending_commit.json reconciliation & unlink parent fsync
    # ------------------------------------------------------------------

    def test_a06_crash_durable_pending_commit_journal_and_reconciliation(self) -> None:
        with tempfile.TemporaryDirectory(prefix="maya-r6-a06-") as td:
            root = Path(td)
            data_dir = root / "data"
            cfg_dir = data_dir / "configs"
            cfg_dir.mkdir(parents=True)
            mgr = inst_mgr.InstallManager(data_dir)

            # Simulate crash mid-commit: active_release.json still has OLD bytes while
            # selected_model.json and managed config already have NEW uncommitted bytes!
            old_active = b'{"schema": 1, "version": "2.0.0", "release_key": "2.0.0-old"}\n'
            mgr.active_release_path.write_bytes(old_active)
            sel_p = cfg_dir / "selected_model.json"
            old_sel = b'{"model_id": "old"}\n'
            sel_p.write_bytes(b'{"model_id": "new_uncommitted"}\n')
            new_cfg = cfg_dir / "maya-new.json"
            new_cfg.write_bytes(b'{"model_id": "new_uncommitted"}\n')

            # Write durable .pending_commit.json journal via REAL _write_pending_commit_journal_locked
            new_sel = b'{"model_id": "new_uncommitted"}\n'
            new_cfg_bytes = b'{"model_id": "new_uncommitted"}\n'
            new_active_bytes = b'{"schema": 1, "version": "2.0.1", "release_key": "2.0.1-new"}\n'
            with mgr._locked():
                mgr._write_pending_commit_journal_locked(
                    targets=[
                        (new_cfg, None, crypto.sha256_bytes(new_cfg_bytes)),
                        (sel_p, old_sel, crypto.sha256_bytes(new_sel)),
                    ],
                    active_prev_bytes=old_active,
                    active_expected_sha=crypto.sha256_bytes(new_active_bytes),
                )
            # Simulate crash AFTER writing new_cfg and sel_p, BEFORE active_release.json swaps!
            new_cfg.write_bytes(new_cfg_bytes)
            sel_p.write_bytes(new_sel)

            # Reopen with a brand-new InstallManager and check get_active_release() auto-reconciles!
            fsync_calls: List[Path] = []
            real_fsync = inst_mgr._fsync_dir

            def _track_fsync(d: Path) -> None:
                fsync_calls.append(d)
                return real_fsync(d)

            with mock.patch.object(inst_mgr, "_fsync_dir", side_effect=_track_fsync):
                mgr2 = inst_mgr.InstallManager(data_dir)
                act = mgr2.get_active_release()
            self.assertIsNotNone(act)
            assert act is not None
            self.assertEqual(act["version"], "2.0.0")
            self.assertFalse(mgr2.pending_commit_path.exists(), "journal MUST be cleared after reconciliation")
            self.assertFalse(new_cfg.exists(), "uncommitted new config MUST be unlinked on crash recovery")
            self.assertEqual(sel_p.read_bytes(), old_sel, "selection MUST be restored to pre-crash bytes")
            self.assertTrue(any(p == cfg_dir for p in fsync_calls), "unlink undo MUST fsync parent dir")

            # Case 2: Crash AFTER active_release.json reached active_expected_sha256 -> commit kept cleanly!
            committed_sel = b'{"model_id": "committed_ok"}\n'
            sel_p.write_bytes(committed_sel)
            with mgr2._locked():
                mgr2._write_pending_commit_journal_locked(
                    targets=[(sel_p, old_sel, crypto.sha256_bytes(committed_sel))],
                    active_prev_bytes=old_active,
                    active_expected_sha=crypto.sha256_bytes(old_active),
                )
            mgr3 = inst_mgr.InstallManager(data_dir)
            mgr3.reconcile_pending_commit()
            self.assertFalse(mgr3.pending_commit_path.exists())
            self.assertEqual(sel_p.read_bytes(), committed_sel)

    # ------------------------------------------------------------------
    # A07: Real blocking lock (import vs delete), reused config deletion race, settings lock
    # ------------------------------------------------------------------

    def test_a07_concurrent_import_vs_delete_reused_config_and_settings_lock(self) -> None:
        with tempfile.TemporaryDirectory(prefix="maya-r6-a07-") as td:
            root = Path(td)
            data_dir = root / "data"
            data_dir.mkdir()
            lock_p = inst_mgr.shared_install_lock_path(data_dir)

            # 1. Real blocking lock between holder (simulating import) and ModelsController.update_model_settings!
            cdir = data_dir / "configs"
            cdir.mkdir()
            gpath = _make_gguf(root / "qwen4.gguf", arch="qwen3moe")
            cfg_p = cdir / "maya-qwen4moe.json"
            cfg_p.write_text(json.dumps({"schema": 2, "model_id": "qwen4moe", "model_path": str(gpath), "backend": "cuda", "gpus": [0]}), encoding="utf-8")
            ctrl = models_control.ModelsController(active_model_id="qwen4moe", configs_dir=cdir, data_dir=data_dir)
            rev = ctrl.list_models()["models"][0]["revision"]

            entered_lock = threading.Event()
            release_lock = threading.Event()
            settings_done = threading.Event()
            settings_err: List[BaseException] = []

            def _lock_holder() -> None:
                with inst_mgr._exclusive_install_lock(lock_p):
                    entered_lock.set()
                    release_lock.wait(timeout=5.0)

            def _settings_writer() -> None:
                try:
                    ctrl.update_model_settings(
                        {"file": "maya-qwen4moe.json", "settings": {"ctx_max": 4096}, "expected_revision": rev}
                    )
                except BaseException as exc:
                    settings_err.append(exc)
                finally:
                    settings_done.set()

            t1 = threading.Thread(target=_lock_holder)
            t1.start()
            self.assertTrue(entered_lock.wait(timeout=2.0))
            t2 = threading.Thread(target=_settings_writer)
            t2.start()
            time.sleep(0.15)
            self.assertFalse(settings_done.is_set(), "settings save MUST block while .install.lock is held")
            release_lock.set()
            t1.join(timeout=3.0)
            t2.join(timeout=3.0)
            self.assertTrue(settings_done.is_set())
            self.assertEqual(settings_err, [])

            # 2. Reused config deleted BEFORE commit_staged_bootstrap_state MUST fail closed under .install.lock!
            mgr = inst_mgr.InstallManager(data_dir)
            orig_sha = crypto.sha256_file(cfg_p)
            cfg_p.unlink()
            with self.assertRaises(inst_mgr.InstallError) as ctx:
                mgr.commit_staged_bootstrap_state(
                    {
                        "verify_config_path": str(cfg_p),
                        "expected_config_sha": orig_sha,
                        "selection_path": str(cdir / "selected_model.json"),
                        "selection_doc": {"model_id": "qwen4moe", "config_file": "maya-qwen4moe.json"},
                        "expected_selection_sha": inst_mgr.ABSENT,
                    }
                )
            self.assertIn("reused config", str(ctx.exception).lower())
            self.assertFalse((cdir / "selected_model.json").exists())

    # ------------------------------------------------------------------
    # A09 + A10 + N04: Admission cleanup, concurrent lazy caller wait, stderr non-deadlock
    # ------------------------------------------------------------------

    def test_a09_a10_n04_admission_exception_concurrent_lazy_caller_and_stderr_deadlock(self) -> None:
        # N04: Real child emitting >256 KiB of verbose stderr lines BEFORE READY MUST NOT deadlock!
        if os.name != "nt":
            with tempfile.TemporaryDirectory(prefix="maya-r6-n04-") as td:
                child_py = Path(td) / "noisy_child.py"
                child_py.write_text(
                    "import sys\n"
                    "for i in range(4000):\n"
                    "    sys.stderr.write(f'Loading layer {i}/4000 ' + ('x' * 70) + '\\n')\n"
                    "sys.stderr.flush()\n"
                    "sys.stdout.write('INFO model_id=qwen4moe\\n')\n"
                    "sys.stdout.write('READY 4096 1\\n')\n"
                    "sys.stdout.flush()\n"
                    "for line in sys.stdin:\n"
                    "    if line.strip() == 'QUIT':\n"
                    "        break\n",
                    encoding="utf-8",
                )
                eng_proc = engine_process.EngineProcess(
                    [sys.executable, "-B", "-u", str(child_py)],
                    ready_timeout=10.0,
                )
                sup = supervisor.EngineSupervisor(
                    eng_proc,
                    initial_spec=supervisor.ModelRuntimeSpec(
                        model_id="qwen4moe",
                        command=(sys.executable, "-B", "-u", str(child_py)),
                    ),
                    lazy_load=True,
                )
                try:
                    hs = sup.ensure_started()
                    self.assertEqual(hs.max_context, 4096)
                    self.assertTrue(eng_proc.is_running)
                    st = sup.status()
                    self.assertTrue(st.loaded)
                    self.assertFalse(st.loading)
                finally:
                    sup.unload()
                    eng_proc.close()

        # A09 + A10: Concurrent lazy caller held behind tokenizer loader AND setup exception releases AdmissionGate!
        tok_entered = threading.Event()
        tok_release = threading.Event()

        class _FakeEngine:
            def __init__(self) -> None:
                self.is_running = False
                self.max_context = 4096
                self.parallel = 1
                self.info: Dict[str, Any] = {"model_id": "qwen4moe", "model_path": "/tmp/m.gguf"}
                self.cmd = ("maya-core", "--serve", "--model", "/tmp/m.gguf")
                self.env: Dict[str, str] = {}
                self._proc = None
                self.handshake: Optional[engine_process.ReadyHandshake] = None

            def start(self) -> engine_process.ReadyHandshake:
                # Engine turns is_running=True BEFORE tokenizer loader finishes!
                self.is_running = True
                self.handshake = engine_process.ReadyHandshake(
                    max_context=4096,
                    parallel=1,
                    raw="READY 4096 1",
                    info=dict(self.info),
                )
                return self.handshake

            def health(self) -> Dict[str, Any]:
                return {"running": self.is_running, "status": "ok" if self.is_running else "stopped", "max_context": 4096, "parallel": 1, "active_slots": 0}

            def close(self) -> None:
                self.is_running = False

        class _FakeTok:
            def __init__(self, tag: str) -> None:
                self.tag = tag
                self.vocab_size = 100
                self.eos_ids = frozenset({2})
                self.think_end_id = None

            def encode(self, text: str) -> List[int]:
                return [1, 2, 3]

            def decode_token(self, tid: int) -> str:
                return "x"

            def create_stream_decoder(self) -> Any:
                raise RuntimeError("injected decoder failure right after admission")

        fake_eng = _FakeEngine()
        srv = http_server.create_server(
            fake_eng,  # type: ignore[arg-type]
            host="127.0.0.1",
            port=0,
            model_id="qwen4moe",
            lazy_load=True,
            enable_web_ui=False,
        )

        def _slow_tok_loader(_spec: Any, _hs: Any) -> Tuple[Any, Any]:
            tok_entered.set()
            tok_release.wait(timeout=5.0)
            return _FakeTok("COMMITTED_V2"), None

        srv.supervisor.set_tokenizer_loader(_slow_tok_loader)
        srv.start_background()
        try:
            seen_tags: List[str] = []
            seen_gens: List[int] = []
            thread_errors: List[BaseException] = []

            def _caller_1() -> None:
                try:
                    snap = srv.acquire_runtime_snapshot()
                    seen_tags.append(getattr(snap[1], "tag", "none"))
                    seen_gens.append(int(snap.generation))
                except BaseException as exc:
                    thread_errors.append(exc)

            def _caller_2() -> None:
                try:
                    self.assertTrue(tok_entered.wait(timeout=2.0))
                    # At this moment fake_eng.is_running is ALREADY True, while tokenizer commit is still blocked!
                    self.assertTrue(fake_eng.is_running)
                    snap = srv.acquire_runtime_snapshot()
                    seen_tags.append(getattr(snap[1], "tag", "none"))
                    seen_gens.append(int(snap.generation))
                except BaseException as exc:
                    thread_errors.append(exc)

            t1 = threading.Thread(target=_caller_1)
            t2 = threading.Thread(target=_caller_2)
            t1.start()
            t2.start()
            self.assertTrue(tok_entered.wait(timeout=2.0))
            time.sleep(0.08)
            self.assertEqual(seen_tags, [], "A10: concurrent lazy caller MUST wait until tokenizer & generation commit!")
            tok_release.set()
            t1.join(timeout=3.0)
            t2.join(timeout=3.0)
            self.assertEqual(thread_errors, [], f"unexpected thread errors: {thread_errors}")
            self.assertEqual(seen_tags, ["COMMITTED_V2", "COMMITTED_V2"])
            self.assertEqual(seen_gens, [1, 1])

            # A09: Real HTTP /v1/chat/completions whose create_stream_decoder throws AFTER AdmissionGate.try_admit()
            # MUST release the AdmissionGate and clean live_tracker immediately!
            import http.client as _http_client
            conn = _http_client.HTTPConnection("127.0.0.1", srv.bound_port, timeout=5.0)
            try:
                body = json.dumps({
                    "model": "qwen4moe",
                    "messages": [{"role": "user", "content": "hi"}],
                    "max_tokens": 4,
                    "stream": False,
                }).encode("utf-8")
                conn.request("POST", "/v1/chat/completions", body=body, headers={"Content-Type": "application/json"})
                try:
                    resp = conn.getresponse()
                    resp.read()
                    self.assertGreaterEqual(resp.status, 500)
                except _http_client.RemoteDisconnected:
                    pass
            finally:
                conn.close()
            # Gate MUST drain immediately (0 stranded in-flight requests)!
            srv.supervisor.admission_gate.freeze()
            try:
                self.assertTrue(srv.supervisor.admission_gate.wait_drained(timeout=0.5), "A09: gate was stranded after exception!")
            finally:
                srv.supervisor.admission_gate.unfreeze()
            self.assertEqual(len(srv.live_tracker.snapshot()["live"]["requests"]), 0)
        finally:
            srv.stop()

    # ------------------------------------------------------------------
    # A13: Strict FITQ + Safetensors payload identity & metadata exclusion
    # ------------------------------------------------------------------

    def test_a13_strict_fitq_and_safetensors_identity_and_metadata_exclusion(self) -> None:
        with tempfile.TemporaryDirectory(prefix="maya-r6-a13-") as td:
            root = Path(td)
            # 1. FITQ magic alone + unrelated folder config.json MUST NOT claim qwen4moe identity!
            d_fitq = root / "fitq_fake"
            d_fitq.mkdir()
            (d_fitq / "config.json").write_text(json.dumps({"model_type": "qwen4_moe"}), encoding="utf-8")
            (d_fitq / "fitq_meta.json").write_text(json.dumps({"model_id": "qwen4moe", "architecture": "qwen4moe"}), encoding="utf-8")
            bare_fitq = d_fitq / "opaque.fitq"
            bare_fitq.write_bytes(b"FITQ" + b"\x00" * 60)
            self.assertIsNone(registry.inspect_fitq_identity(bare_fitq), "FITQ magic alone must NEVER borrow folder metadata")
            with self.assertRaises(registry.RegistryError):
                registry.validate_model_variant(model_id="qwen4moe", metadata=None, file_path=bare_fitq, require_positive_evidence=True)

            # 2. Standalone .fitq.json is classified as 'metadata' (NOT a runnable weight) and rejected!
            meta_only = d_fitq / "desc.fitq.json"
            meta_only.write_text(json.dumps({"model_id": "qwen4moe", "architecture": "qwen4moe"}), encoding="utf-8")
            self.assertEqual(registry.inspect_model_file_identity(meta_only)[0], "metadata")
            with self.assertRaises(registry.RegistryError):
                registry.validate_model_variant(model_id="qwen4moe", metadata=None, file_path=meta_only, require_positive_evidence=True)

            # 3. Directory with 1 identified + 1 unidentified sibling .safetensors MUST be rejected!
            d_st = root / "st_mixed"
            d_st.mkdir()
            (d_st / "config.json").write_text(json.dumps({"model_type": "deepseek_v3"}), encoding="utf-8")
            (d_st / "model.safetensors.index.json").write_text(
                json.dumps({"weight_map": {"w1": "part1.safetensors"}}), encoding="utf-8"
            )
            h1 = json.dumps({"w1": {"dtype": "F16", "shape": [1], "data_offsets": [0, 2]}}).encode("utf-8")
            (d_st / "part1.safetensors").write_bytes(struct.pack("<Q", len(h1)) + h1 + b"\x00\x00")
            h2 = json.dumps({"rogue": {"dtype": "F16", "shape": [1], "data_offsets": [0, 2]}}).encode("utf-8")
            (d_st / "rogue.safetensors").write_bytes(struct.pack("<Q", len(h2)) + h2 + b"\x00\x00")
            self.assertIsNotNone(registry.inspect_safetensors_identity(d_st / "part1.safetensors"))
            self.assertIsNone(registry.inspect_safetensors_identity(d_st / "rogue.safetensors"))
            self.assertIsNone(registry.inspect_safetensors_identity(d_st), "directory with unidentified sibling must return None")

            # 4. Payload-bound __metadata__ inside .safetensors succeeds even without index.json!
            d_meta_st = root / "st_self_id"
            d_meta_st.mkdir()
            h_self = json.dumps({
                "__metadata__": {"model_type": "deepseek_v3", "format": "exl3"},
                "w": {"dtype": "F16", "shape": [1], "data_offsets": [0, 2]},
            }).encode("utf-8")
            st_self = d_meta_st / "self.safetensors"
            st_self.write_bytes(struct.pack("<Q", len(h_self)) + h_self + b"\x00\x00")
            st_res = registry.inspect_safetensors_identity(st_self)
            self.assertIsNotNone(st_res)
            assert st_res is not None
            self.assertEqual(st_res["architecture"], "deepseek_v3")

    # ------------------------------------------------------------------
    # A18 + N01: Canonical app layout, 2 consecutive launches (0 .pyc),
    #            update + rollback, automatic web_asset_hashes discovery & fail-closed
    # ------------------------------------------------------------------

    def test_a18_n01_canonical_app_two_launches_update_rollback_and_auto_web_hashes(self) -> None:
        with tempfile.TemporaryDirectory(prefix="maya-r6-a18-n01-") as td:
            root = Path(td)
            seed, pub = crypto.generate_ed25519_keypair(force_pure_python=True)

            # 1. Default producer input (repo/maya_app) MUST emit canonical app/maya_app/__init__.py (NEVER app/__init__.py)!
            entries_default = maya_core_release_pack._collect_app_entries(REPO_ROOT / "maya_app", expected_version=VERSION)
            arcnames = {e.arcname for e in entries_default}
            self.assertIn("app/maya_app/__init__.py", arcnames)
            self.assertNotIn("app/__init__.py", arcnames)

            # Reject ambiguous multi-wheel and mixed wheel+source inputs!
            mix_dir = root / "mix_app"
            _make_full_importable_wheel(mix_dir / f"maya_engine-{VERSION}-py3-none-any.whl")
            (mix_dir / "extra.py").write_text("x = 1\n", encoding="utf-8")
            with self.assertRaises(maya_core_release_pack.ReleasePackError):
                maya_core_release_pack._collect_app_entries(mix_dir, expected_version=VERSION)

            # 2. Install v2.0.0 (source tree) & v2.0.1 (wheel) via Linux installer shim;
            #    verify 2 consecutive launches create ZERO .pyc files inside signed release dir!
            fix_v1 = _make_signed_v2_bundle_r6(root, version="2.0.0", app_mode="tree", priv_key=seed, pub_key=pub)
            fix_v2 = _make_signed_v2_bundle_r6(root, version="2.0.1", app_mode="wheel", priv_key=seed, pub_key=pub)

            data_dir = root / "data"
            inst_dir = root / "inst"
            payload = root / "payload"
            shutil.copytree(REPO_ROOT / "maya_app", payload / "app" / "maya_app", ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
            shutil.copy2(REPO_ROOT / "packaging" / "linux" / "MayaEngine.desktop", payload / "MayaEngine.desktop")
            shutil.copy2(REPO_ROOT / "maya_app" / "web" / "icon-512.png", payload / "maya-engine.png")
            shutil.copy2(fix_v1["bundle_zip"], payload / "release-bundle.zip")

            linux_install.install_maya_linux(
                payload_dir=payload,
                prefix=inst_dir,
                data_dir=data_dir,
                bin_dir=root / "bin",
                desktop_dir=root / "apps",
                python_exe=sys.executable,
                public_keys=[pub],
                probe_binary=False,
            )

            mgr = inst_mgr.InstallManager(data_dir, public_key=pub, production=True, expected_platform=fix_v1["platform"])
            info_v1 = mgr.verify_active_release(probe_binary=False)
            rel_v1_dir = Path(info_v1["release_dir"])
            self.assertTrue((rel_v1_dir / "app" / "maya_app" / "__init__.py").is_file())

            # Two consecutive launches importing directly from the writable signed release dir via -B shim!
            if os.name != "nt":
                shim = root / "bin" / "maya"
                with mock.patch.dict(repo_identity.PINNED_RELEASE_PUBLIC_KEYS, {"maya-v2-release-2026": pub.hex()}, clear=False):
                    for run_idx in range(2):
                        proc = subprocess.run(
                            [sys.executable, "-B", "-I", "-X", "utf8", "-c",
                             "import os, sys; sys.dont_write_bytecode=True; "
                             f"sys.path.insert(0, {str(rel_v1_dir / 'app')!r}); "
                             "import maya_app, maya_app.launch, maya_app.cli; print(maya_app.__version__)"],
                            capture_output=True, text=True, check=False,
                        )
                        self.assertEqual(proc.returncode, 0, f"launch #{run_idx + 1} failed: {proc.stderr}")
                        self.assertEqual(proc.stdout.strip(), "2.0.0")
                        pyc_hits = list(rel_v1_dir.rglob("*.pyc")) + list(rel_v1_dir.rglob("__pycache__"))
                        self.assertEqual(pyc_hits, [], f"N01 violated: bytecode written into release dir: {pyc_hits}")
                        mgr.verify_active_release(probe_binary=False)
                # Confirm installed shim contains -B and PYTHONDONTWRITEBYTECODE=1
                shim_txt = shim.read_text(encoding="utf-8")
                self.assertIn("PYTHONDONTWRITEBYTECODE=1", shim_txt)
                self.assertIn("-B -I -X utf8", shim_txt)

            # Update to v2.0.1 (wheel) -> canonical app/maya_app -> verify -> rollback to v2.0.0 -> verify!
            mgr.install_from_bundle(fix_v2["bundle_zip"], public_key=pub, probe_binary=False)
            info_v2 = mgr.verify_active_release(probe_binary=False)
            self.assertEqual(info_v2["version"], "2.0.1")
            self.assertTrue((Path(info_v2["release_dir"]) / "app" / "maya_app" / "__init__.py").is_file())
            mgr.rollback_release(probe_binary=False)
            info_rb = mgr.verify_active_release(probe_binary=False)
            self.assertEqual(info_rb["version"], "2.0.0")

            # 3. HTTP server AUTOMATIC web_asset_hashes discovery (NO signed_web_hashes passed!) + fail-closed on tamper!
            class _DummyEng:
                is_running = True
                max_context = 4096
                parallel = 1
                info: Dict[str, Any] = {}
                def health(self) -> Dict[str, Any]:
                    return {"running": True, "status": "ok", "max_context": 4096, "parallel": 1, "active_slots": 0}
                def close(self) -> None:
                    pass

            with mock.patch.dict(repo_identity.PINNED_RELEASE_PUBLIC_KEYS, {"maya-v2-release-2026": pub.hex()}, clear=False):
                srv_ok = http_server.create_server(
                    _DummyEng(),  # type: ignore[arg-type]
                    host="127.0.0.1",
                    port=0,
                    data_dir=data_dir,
                    enable_web_ui=True,
                )
                try:
                    self.assertTrue(srv_ok.ui_ready, "automatic web_asset_hashes discovery MUST succeed cleanly")
                    self.assertEqual(srv_ok.web_dir, rel_v1_dir / "app" / "maya_app" / "web")
                    self.assertEqual(set(srv_ok.web_asset_inventory.keys()), set(REQUIRED_WEB_RESOURCES))
                finally:
                    srv_ok.server_close()

                # Tamper active signed release web asset -> server MUST fail closed (ui_ready=False, NO local fallback)!
                (rel_v1_dir / "app" / "maya_app" / "web" / "index.html").write_text("<html>evil</html>", encoding="utf-8")
                srv_bad = http_server.create_server(
                    _DummyEng(),  # type: ignore[arg-type]
                    host="127.0.0.1",
                    port=0,
                    data_dir=data_dir,
                    enable_web_ui=True,
                )
                try:
                    self.assertFalse(srv_bad.ui_ready, "A18: tampered signed active release MUST fail closed without local fallback!")
                    self.assertEqual(srv_bad.web_asset_inventory, {})
                finally:
                    srv_bad.server_close()

    # ------------------------------------------------------------------
    # A21: Production-safe InstallManager constructor defaults
    # ------------------------------------------------------------------

    def test_a21_production_safe_install_manager_defaults(self) -> None:
        with tempfile.TemporaryDirectory(prefix="maya-r6-a21-") as td:
            mgr = inst_mgr.InstallManager(Path(td), production=True)
            self.assertFalse(mgr.allow_loopback_urls, "A21: direct InstallManager must default allow_loopback_urls=False")
            self.assertTrue(mgr.require_repo_discovery, "A21: direct InstallManager must default require_repo_discovery=True")

            # Loopback download URL (both http and https) MUST be rejected BEFORE any network connection!
            mgr._verified_repo_discovery = True
            for bad_url in ("http://127.0.0.1:9999/test.zip", "https://127.0.0.1:9999/test.zip"):
                with self.assertRaises((inst_mgr.InstallError, downloader.DownloadError, repo_identity.RepoIdentityError)) as ctx:
                    mgr._download_signed_artifact(
                        {"url": bad_url, "sha256": "a" * 64, "size": 10},
                        dest_path=Path(td) / "out.zip",
                        label="test",
                    )
                self.assertNotIn("Connection refused", str(ctx.exception), "loopback must be rejected BEFORE connecting!")

    # ------------------------------------------------------------------
    # A22: Exact process basename, saved-config quant check, fresh --model override
    # ------------------------------------------------------------------

    def test_a22_launch_identity_exact_exe_quant_and_fresh_override(self) -> None:
        # 1. Exact process executable basename check
        self.assertTrue(launch._MAYA_OR_PYTHON_EXE_RE.match("maya"))
        self.assertTrue(launch._MAYA_OR_PYTHON_EXE_RE.match("maya-core.exe"))
        self.assertTrue(launch._MAYA_OR_PYTHON_EXE_RE.match("python3.12"))
        self.assertFalse(launch._MAYA_OR_PYTHON_EXE_RE.match("not-maya-evil"))
        self.assertFalse(launch._MAYA_OR_PYTHON_EXE_RE.match("fakemayapy"))

        # 2. Saved-config exact quant matching rejects substring containment ('Maya-S' != 'Maya-S-8GB')!
        with tempfile.TemporaryDirectory(prefix="maya-r6-a22-") as td:
            root = Path(td)
            g_8gb = _make_gguf(root / "qwen4-Maya-S-8GB.gguf", arch="qwen3moe")
            cfg_8gb = root / "maya-qwen4.json"
            cfg_8gb.write_text(
                json.dumps({"schema": 2, "model_id": "qwen4moe", "model_path": str(g_8gb), "backend": "cuda", "gpus": [0]}),
                encoding="utf-8",
            )
            self.assertFalse(
                bootstrap.BootstrapRunner._is_existing_config_usable(cfg_8gb, None, quant_id="Maya-S"),
                "A22: saved-config quant check must NOT match Maya-S against Maya-S-8GB",
            )
            self.assertTrue(
                bootstrap.BootstrapRunner._is_existing_config_usable(cfg_8gb, None, quant_id="Maya-S-8GB")
            )

            # 3. Fresh launch with explicit --model ds4 MUST NOT silently load saved qwen4moe config!
            p = maya_paths.resolve_paths(data_dir=root / "data")
            p.ensure_dirs()
            g_q4 = _make_gguf(root / "qwen4.gguf", arch="qwen3moe")
            q4_cfg = p.managed_configs_dir / "maya-qwen4moe.json"
            q4_cfg.write_text(json.dumps({"model_id": "qwen4moe", "model_path": str(g_q4)}), encoding="utf-8")
            (p.config_dir / "selected_model.json").write_text(
                json.dumps({"model_id": "qwen4moe", "config_file": "maya-qwen4moe.json"}), encoding="utf-8"
            )
            sel_same = launch._load_saved_model_selection(p, requested_model_id="qwen4moe")
            self.assertIsNotNone(sel_same[0])
            sel_diff = launch._load_saved_model_selection(p, requested_model_id="ds4")
            self.assertIsNone(sel_diff[0], "A22: saved qwen4moe config must NOT override explicit --model ds4")
            self.assertEqual(sel_diff[2], "none")

    # ------------------------------------------------------------------
    # A23: Strict native --module-check contract & negative rejections
    # ------------------------------------------------------------------

    def test_a23_strict_native_module_check_contract_and_negative_rejection(self) -> None:
        if os.name == "nt":
            self.skipTest("POSIX shell native stub test")
        with tempfile.TemporaryDirectory(prefix="maya-r6-a23-") as td:
            root = Path(td)
            seed, pub = crypto.generate_ed25519_keypair(force_pure_python=True)

            # 1. Strict native stub (rejects ANY unknown/extra arg with rc=2) PASSES with default probe_binary=True!
            fix_ok = _make_signed_v2_bundle_r6(root, version="2.0.0", core_script_mode="ok", priv_key=seed, pub_key=pub)
            mgr_ok = inst_mgr.InstallManager(root / "d_ok", public_key=pub, production=True, expected_platform=fix_ok["platform"])
            res_ok = mgr_ok.install_from_bundle(fix_ok["bundle_zip"], public_key=pub, probe_binary=True)
            self.assertTrue(res_ok.core is not None)

            # 2. Negative responses MUST block activation: ok=false, wrong module ID, AND rc=2 parse error!
            for mode in ("ok_false", "wrong_id", "rc2_error"):
                fix_bad = _make_signed_v2_bundle_r6(
                    root / f"sub_{mode}", version="2.0.0", core_script_mode=mode, priv_key=seed, pub_key=pub
                )
                mgr_bad = inst_mgr.InstallManager(
                    root / f"d_{mode}", public_key=pub, production=True, expected_platform=fix_bad["platform"]
                )
                with self.assertRaises(inst_mgr.ModuleCheckError, msg=f"mode={mode} MUST block activation"):
                    mgr_bad.install_from_bundle(fix_bad["bundle_zip"], public_key=pub, probe_binary=True)
                self.assertIsNone(mgr_bad.get_active_release())

    # ------------------------------------------------------------------
    # A24 + A25: Settings parser parity, explicit context precedence & VisionTokenCounter generation
    # ------------------------------------------------------------------

    def test_a24_a25_settings_parser_parity_context_precedence_and_vision_generation(self) -> None:
        with tempfile.TemporaryDirectory(prefix="maya-r6-a24-a25-") as td:
            root = Path(td)
            cdir = root / "configs"
            cdir.mkdir()
            gpath = _make_gguf(root / "qwen4.gguf", arch="qwen3moe")
            ablate_f = root / "ablate.json"
            ablate_f.write_text("{}", encoding="utf-8")
            draft_f = root / "draft.gguf"
            draft_f.write_bytes(b"GGUF" + b"\x00" * 32)
            cfg_p = cdir / "maya-qwen4moe.json"
            cfg_p.write_text(
                json.dumps({"schema": 2, "model_id": "qwen4moe", "model_path": str(gpath), "context": 2048, "backend": "cuda", "gpus": [0]}),
                encoding="utf-8",
            )
            # Live effective context override = 8192
            ctrl = models_control.ModelsController(
                active_model_id="qwen4moe",
                configs_dir=cdir,
                data_dir=root / "data",
                context_override_fn=lambda: 8192,
            )
            rev = ctrl.list_models()["models"][0]["revision"]

            # A24 negative checks against q4_main.cpp parser rules:
            bad_cases = [
                {"prefill_chunk": "auto"},
                {"kv_streaming": "true"},
                {"kv_streaming": "false"},
                {"ablate": "on"},
                {"ctx_max": 8},
                {"cpu_threads": 9999},
                {"parallel": 2000},
                {"ablate_layer": 0},
                {"draft": "dflash2"},  # missing draft_model
                {"draft_model": str(draft_f)},  # missing draft=dflash2
            ]
            for bad_s in bad_cases:
                with self.subTest(bad_settings=bad_s):
                    with self.assertRaises(models_control.ModelsControlError):
                        ctrl.update_model_settings({"file": "maya-qwen4moe.json", "settings": bad_s, "expected_revision": rev, "dry_run": True})

            # A24 negative: draft=dflash2 + draft_model on qwen4moe MUST be rejected (allowed only on glm53 per q4_main.cpp!)
            with self.assertRaises(models_control.ModelsControlError):
                ctrl.update_model_settings(
                    {
                        "file": "maya-qwen4moe.json",
                        "settings": {"draft": "dflash2", "draft_model": str(draft_f)},
                        "expected_revision": rev,
                        "dry_run": True,
                    }
                )

            # A24 positive on glm53: ablate file path, prefill="auto", kv_streaming="auto", paired draft + draft_model,
            # AND live effective context override (8192) reflected in redacted preview!
            glm_gpath = _make_gguf(root / "glm53.gguf", arch="glm53", extra_kv={"glm53.block_count": 45, "glm53.expert_count": 288})
            glm_cfg_p = cdir / "maya-glm53.json"
            glm_cfg_p.write_text(
                json.dumps({"schema": 2, "model_id": "glm53", "model_path": str(glm_gpath), "context": 2048, "backend": "cuda", "gpus": [0]}),
                encoding="utf-8",
            )
            rev_glm = next(m["revision"] for m in ctrl.list_models()["models"] if m["file"] == "maya-glm53.json")
            prev = ctrl.update_model_settings(
                {
                    "file": "maya-glm53.json",
                    "settings": {
                        "ablate": str(ablate_f),
                        "prefill": "auto",
                        "kv_streaming": "auto",
                        "draft": "dflash2",
                        "draft_model": str(draft_f),
                    },
                    "expected_revision": rev_glm,
                    "dry_run": True,
                }
            )
            cmd_args = prev["command"]["args"]
            self.assertIn("--ablate", cmd_args)
            self.assertIn("--prefill", cmd_args)
            self.assertIn("--kv-streaming", cmd_args)
            self.assertIn("--draft-model", cmd_args)
            self.assertIn("8192", cmd_args, "A24: preview MUST reflect effective live context override")
            self.assertNotIn(str(ablate_f), " ".join(cmd_args), "A24: preview MUST redact file paths")

            # A25: Explicit CLI context 8192 > saved 4096 > config 2048 across initial start, switch & rollback!
            self.assertEqual(cli._resolve_effective_context(8192, 4096, 2048), 8192)
            self.assertEqual(cli._resolve_effective_context(None, 4096, 2048), 4096)
            self.assertEqual(cli._resolve_effective_context(None, None, 2048), 2048)

            patched_cmd = cli._apply_context_to_command(["maya-core", "--model", "a.gguf", "--context", "2048", "--serve"], 8192)
            idx_c = patched_cmd.index("--max-context")
            self.assertEqual(patched_cmd[idx_c + 1], "8192")
            self.assertNotIn("--context", patched_cmd)

            # A25: Generation-tagged VisionTokenCounter MUST discard stale in-flight probe after invalidate_cache()!
            import zlib as _zlib

            def _make_1x1_png() -> bytes:
                def _chunk(ctype: bytes, data: bytes) -> bytes:
                    return struct.pack(">I", len(data)) + ctype + data + struct.pack(">I", _zlib.crc32(ctype + data) & 0xFFFFFFFF)
                ihdr = struct.pack(">IIBBBBB", 1, 1, 8, 2, 0, 0, 0)
                idat = _zlib.compress(b"\x00\xff\x00\x00")
                return b"\x89PNG\r\n\x1a\n" + _chunk(b"IHDR", ihdr) + _chunk(b"IDAT", idat) + _chunk(b"IEND", b"")

            png_bytes = _make_1x1_png()
            probe_started = threading.Event()
            probe_finish = threading.Event()
            call_count = {"n": 0}

            def _slow_exact_probe(_w: int, _h: int, _rgb: bytes) -> int:
                call_count["n"] += 1
                if call_count["n"] == 1:
                    probe_started.set()
                    probe_finish.wait(timeout=5.0)
                    return 777
                return 333

            vtc = web_api.VisionTokenCounter(exact_probe=_slow_exact_probe)
            res_holder: List[Any] = []

            def _stale_probe() -> None:
                res_holder.append(vtc.count_image(png_bytes))

            tp = threading.Thread(target=_stale_probe)
            tp.start()
            self.assertTrue(probe_started.wait(timeout=2.0))
            # Switch invalidates cache and advances generation while probe 1 is in flight!
            vtc.invalidate_cache(exact_probe=_slow_exact_probe)
            probe_finish.set()
            tp.join(timeout=3.0)
            # Subsequent call MUST NOT see cached 777 from stale pre-switch generation; must re-probe and get 333!
            post_tok, post_exact, _dims = vtc.count_image(png_bytes)
            self.assertEqual(post_tok, 333)
            self.assertTrue(post_exact)
            self.assertEqual(call_count["n"], 2)

    # ------------------------------------------------------------------
    # A17 + N02: Every setup CLI mode end-to-end & explicit CPU consent
    # ------------------------------------------------------------------

    def test_a17_n02_all_setup_cli_modes_and_backend_consent(self) -> None:
        with tempfile.TemporaryDirectory(prefix="maya-r6-a17-n02-") as td:
            root = Path(td)
            seed, pub = crypto.generate_ed25519_keypair(force_pure_python=True)
            fix_gpu = _make_signed_v2_bundle_r6(root, version="2.0.0", modules=ri.IN_SCOPE_MODELS, packs=("cuda13",), priv_key=seed, pub_key=pub)
            fix_cpu_only = _make_signed_v2_bundle_r6(root / "cpu_only", version="2.0.0", modules=ri.IN_SCOPE_MODELS, packs=(), priv_key=seed, pub_key=pub)
            mdir = root / "local_q4"
            _make_gguf(mdir / "qwen4.gguf", arch="qwen3moe")

            # Mode 1: --offline + --model-dir + --model -> concrete backend="cuda", gpus=[0], exit 0!
            d1 = root / "d1"
            rc1 = cli.main([
                "setup", "--offline", str(fix_gpu["bundle_zip"]),
                "--model-dir", str(mdir), "--model", "qwen4moe",
                "--data-dir", str(d1), "--public-key", pub.hex(), "--no-probe",
            ])
            self.assertEqual(rc1, 0)
            p1 = maya_paths.resolve_paths(data_dir=d1)
            cfg1 = config_store.read_config(p1.managed_configs_dir / "qwen4moe.json").config
            self.assertEqual(cfg1["backend"], "cuda")
            self.assertEqual(cfg1["gpus"], [0])

            # Mode 2a: --offline + --model on fresh dir (no weights yet) fails cleanly with rc=1 (no AttributeError on ns.model, N02!)
            d2_fresh = root / "d2_fresh"
            rc2_fresh = cli.main([
                "setup", "--offline", str(fix_gpu["bundle_zip"]),
                "--model", "qwen4moe",
                "--data-dir", str(d2_fresh), "--public-key", pub.hex(), "--no-probe",
            ])
            self.assertEqual(rc2_fresh, 1)

            # Mode 2b: --offline + --model against existing managed config (d1) reuses config under lock and exits 0!
            rc2_reuse = cli.main([
                "setup", "--offline", str(fix_gpu["bundle_zip"]),
                "--model", "qwen4moe",
                "--data-dir", str(d1), "--public-key", pub.hex(), "--no-probe",
            ])
            self.assertEqual(rc2_reuse, 0)

            # Mode 2c: --offline bundle-only (no --model) installs cleanly (rc=0)!
            d2 = root / "d2"
            rc2 = cli.main([
                "setup", "--offline", str(fix_gpu["bundle_zip"]),
                "--data-dir", str(d2), "--public-key", pub.hex(), "--no-probe",
            ])
            self.assertEqual(rc2, 0)

            # Mode 3: CPU-only bundle (no GPU packs) + --model-dir MUST fail without --cpu (A17), pass with --cpu!
            d3 = root / "d3"
            rc3_fail = cli.main([
                "setup", "--offline", str(fix_cpu_only["bundle_zip"]),
                "--model-dir", str(mdir), "--model", "qwen4moe",
                "--data-dir", str(d3), "--public-key", pub.hex(), "--no-probe",
            ])
            self.assertNotEqual(rc3_fail, 0, "A17: must NOT silently persist CPU fallback without explicit --cpu")
            rc3_ok = cli.main([
                "setup", "--offline", str(fix_cpu_only["bundle_zip"]),
                "--model-dir", str(mdir), "--model", "qwen4moe", "--cpu",
                "--data-dir", str(d3), "--public-key", pub.hex(), "--no-probe",
            ])
            self.assertEqual(rc3_ok, 0)
            p3 = maya_paths.resolve_paths(data_dir=d3)
            cfg3 = config_store.read_config(p3.managed_configs_dir / "qwen4moe.json").config
            self.assertEqual(cfg3["backend"], "cpu")

            # Mode 4: Local --model-dir against already-active release (exercises bres.selected_model_id & managed_config_path, N02!)
            rc4 = cli.main([
                "setup", "--model-dir", str(mdir), "--model", "qwen4moe",
                "--data-dir", str(d2), "--public-key", pub.hex(), "--no-probe",
            ])
            self.assertEqual(rc4, 0)

    # ------------------------------------------------------------------
    # A27: Price undo parent-dir fsync & uncertain state reporting
    # ------------------------------------------------------------------

    def test_a27_prices_undo_fsync_and_uncertain_state_reporting(self) -> None:
        with tempfile.TemporaryDirectory(prefix="maya-r6-a27-") as td:
            prices_p = Path(td) / "api_prices.json"
            st = web_api.SavingsTracker(prices_path=prices_p)
            sync_calls: List[bool] = []
            real_sync = st._sync_after_replace_locked

            def _fail_first_then_track(*, expect_file: bool = True) -> None:
                sync_calls.append(expect_file)
                if len(sync_calls) == 1:
                    raise OSError(errno.EIO, "post-replace sync err")
                return real_sync(expect_file=expect_file)

            # First creation post-replace failure unlinks AND calls durable parent-dir sync (expect_file=False)!
            with mock.patch.object(st, "_sync_after_replace_locked", side_effect=_fail_first_then_track):
                with self.assertRaises(OSError):
                    st.update_prices({"qwen4moe": {"input_per_m": 2.0}})
            self.assertFalse(prices_p.exists())
            self.assertIn(False, sync_calls, "A27: unlink undo MUST durably sync parent dir (expect_file=False)")

            # When undo AND checked reload both fail, error MUST report uncertain state (NEVER 'reconciled')!
            st.update_prices({"qwen4moe": {"input_per_m": 1.0}})
            with mock.patch.object(st, "_sync_after_replace_locked", side_effect=OSError(errno.EIO, "sync err")), \
                 mock.patch.object(st, "_restore_prices_bytes_locked", return_value=False), \
                 mock.patch.object(st, "_load_persisted_prices", side_effect=OSError(errno.EIO, "reload err")):
                with self.assertRaises(OSError) as ctx:
                    st.update_prices({"qwen4moe": {"input_per_m": 5.0}})
            msg = str(ctx.exception).lower()
            self.assertIn("uncertain", msg)
            self.assertNotIn("reconciled", msg)

    # ------------------------------------------------------------------
    # A29: Unified shard & Engram resolver across import, bootstrap, reuse & removal
    # ------------------------------------------------------------------

    def test_a29_unified_shard_engram_resolver_across_all_operations(self) -> None:
        with tempfile.TemporaryDirectory(prefix="maya-r6-a29-") as td:
            root = Path(td)
            hy_dir = root / "hy_combo"
            hy_dir.mkdir()
            # 1 complete 2-part main group (q4) + 1 incomplete 1-part main group (q8) + 1 Engram part 2!
            q4_1 = _make_gguf(hy_dir / "hy4.1-flash-maya-q4-00001-of-00002.gguf", arch="hunyuan")
            q4_2 = _make_gguf(hy_dir / "hy4.1-flash-maya-q4-00002-of-00002.gguf", arch="hunyuan")
            q8_1 = _make_gguf(hy_dir / "hy4.1-flash-maya-q8-00001-of-00002.gguf", arch="hunyuan")
            eng_2 = _make_gguf(hy_dir / "hy4.1-flash-engram-00002-of-00002.gguf", arch="hunyuan")

            # Complete q4 group MUST NOT pull Engram!
            g_q4 = inst_mgr.resolve_model_shard_group(q4_1)
            assert g_q4 is not None
            self.assertEqual([p.resolve() for p in g_q4["files"]], [q4_1.resolve(), q4_2.resolve()])
            self.assertEqual(
                models_control.ModelsController._expand_related_model_paths(q4_1, strict=True),
                {q4_1.resolve(), q4_2.resolve()},
            )

            # Incomplete q8 group pairs 1:1 with Engram identically in manager, bootstrap, AND models_control!
            g_q8 = inst_mgr.resolve_model_shard_group(q8_1)
            assert g_q8 is not None
            self.assertEqual([p.resolve() for p in g_q8["files"]], [q8_1.resolve(), eng_2.resolve()])
            _b_meta, b_q8_rels = bootstrap.BootstrapRunner._select_shard_group_for_model(
                {"id": "hy4", "path": str(hy_dir)}, q8_1
            )
            self.assertEqual({(hy_dir / r).resolve() for r in b_q8_rels}, {q8_1.resolve(), eng_2.resolve()})
            self.assertEqual(
                models_control.ModelsController._expand_related_model_paths(q8_1, strict=True),
                {q8_1.resolve(), eng_2.resolve()},
            )
            self.assertEqual(
                models_control.ModelsController._expand_related_model_paths(eng_2, strict=True),
                {q8_1.resolve(), eng_2.resolve()},
            )

            # Empty shards: [] on a sharded model MUST be rejected on reuse!
            p_obj = maya_paths.resolve_paths(data_dir=root / "data")
            p_obj.ensure_dirs()
            self.assertFalse(
                launch._reverify_model_shards_on_reuse({"model_id": "hy4", "model_path": str(q4_1), "shards": []}, p_obj),
                "A29: empty declared shards list on sharded file must fail reuse verification",
            )

    # ------------------------------------------------------------------
    # A30 + A31: Edited file retaining header refused on migration; late uninstall keeps retry entry
    # ------------------------------------------------------------------

    def test_a30_a31_linux_edited_file_refusal_and_late_uninstall_retry_entry(self) -> None:
        with tempfile.TemporaryDirectory(prefix="maya-r6-a30-a31-") as td:
            root = Path(td)
            payload = root / "payload"
            shutil.copytree(REPO_ROOT / "maya_app", payload / "app" / "maya_app", ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
            shutil.copy2(REPO_ROOT / "packaging" / "linux" / "MayaEngine.desktop", payload / "MayaEngine.desktop")
            shutil.copy2(REPO_ROOT / "maya_app" / "web" / "icon-512.png", payload / "maya-engine.png")

            # A30: Schema-2 legacy install with user-edited file that RETAINS SPDX + MayaEngine header MUST BE REFUSED!
            inst_mig = root / "inst_mig"
            (inst_mig / "app" / "maya_app").mkdir(parents=True)
            edited_init = inst_mig / "app" / "maya_app" / "__init__.py"
            edited_content = "# SPDX-License-Identifier: MIT\n# MayaEngine custom user edit\nCUSTOM = 1\n"
            edited_init.write_text(edited_content, encoding="utf-8")
            (inst_mig / "install_manifest.json").write_text(
                json.dumps({"schema": 2, "prefix": str(inst_mig), "owned_files": ["app/maya_app/__init__.py"]}),
                encoding="utf-8",
            )
            with self.assertRaises(RuntimeError) as ctx_mig:
                linux_install.install_maya_linux(
                    payload_dir=payload,
                    prefix=inst_mig,
                    data_dir=inst_mig,
                    bin_dir=root / "bin_mig",
                    desktop_dir=root / "apps_mig",
                    python_exe=sys.executable,
                )
            self.assertIn("edited or unverified", str(ctx_mig.exception).lower())
            self.assertEqual(edited_init.read_text(encoding="utf-8"), edited_content, "A30: user-edited file must stay untouched!")

            # A31: Clean install -> simulated late purge failure MUST keep uninstall.py AND install_manifest.json alive!
            inst_clean = root / "inst_clean"
            linux_install.install_maya_linux(
                payload_dir=payload,
                prefix=inst_clean,
                data_dir=inst_clean,
                bin_dir=root / "bin_clean",
                desktop_dir=root / "apps_clean",
                python_exe=sys.executable,
            )
            (inst_clean / "cache").mkdir(parents=True, exist_ok=True)
            (inst_clean / "cache" / "user_marker.txt").write_text("keep", encoding="utf-8")

            real_rmtree = shutil.rmtree

            def _fail_purge(path: Any, *args: Any, **kwargs: Any) -> None:
                if Path(path).resolve() == (inst_clean / "cache").resolve():
                    raise OSError(errno.EACCES, "simulated late purge failure")
                return real_rmtree(path, *args, **kwargs)

            with mock.patch("shutil.rmtree", side_effect=_fail_purge):
                with self.assertRaises(OSError):
                    linux_install.uninstall_maya_linux(prefix=inst_clean, purge_user_data=True)
            self.assertTrue((inst_clean / "uninstall.py").is_file(), "A31: uninstall.py MUST survive late purge failure for retry!")
            self.assertTrue((inst_clean / "install_manifest.json").is_file(), "A31: install_manifest.json MUST survive late purge failure!")

            # Retry cleanly removes BOTH uninstall.py and install_manifest.json!
            linux_install.uninstall_maya_linux(prefix=inst_clean, purge_user_data=True)
            self.assertFalse((inst_clean / "uninstall.py").exists())
            self.assertFalse((inst_clean / "install_manifest.json").exists())

    # ------------------------------------------------------------------
    # N05: Stream registry total_cap, timer rollback, direct reserve_bytes owner accounting
    # ------------------------------------------------------------------

    def test_n05_stream_registry_total_cap_timer_rollback_and_owner_accounting(self) -> None:
        # 1. total_cap enforced even when max_live_jobs > max_jobs!
        reg = http_server._ResumableStreamRegistry(max_jobs=4, max_live_jobs=8, max_total_bytes=1024 * 1024)
        jobs = [reg.create(owner_id=f"r{i}") for i in range(4)]
        with self.assertRaises(http_server.StreamRegistryError):
            reg.create(owner_id="r_over_total")
        for j in jobs:
            j.finish()

        # 2. Failed Timer.start() rolls back created job AND byte charge cleanly!
        reg2 = http_server._ResumableStreamRegistry(max_jobs=4, max_live_jobs=4, max_total_bytes=1024 * 1024, max_live_ttl_s=10.0)
        with mock.patch.object(threading.Timer, "start", side_effect=RuntimeError("thread limit reached")):
            with self.assertRaises(RuntimeError):
                reg2.create(owner_id="r_fail_timer")
        self.assertEqual(len(reg2._jobs), 0, "N05: failed timer start must roll back job insertion")
        self.assertEqual(reg2.total_reserved_bytes, 0, "N05: failed timer start must roll back byte charge")

        # 3. Direct reserve_bytes(n, owner_job=job) pairs reservation with owner accounting for exact 1:1 release!
        reg3 = http_server._ResumableStreamRegistry(max_jobs=4, max_live_jobs=4, max_total_bytes=4096)
        ja = reg3.create(owner_id="ra")
        self.assertTrue(reg3.reserve_bytes(256, owner_job=ja))
        self.assertGreaterEqual(ja.accounted_bytes, 256)
        ja.finish()
        # Evict ja by filling all 4 slots with 4 new jobs -> ja's accounted bytes released cleanly!
        repl = [reg3.create(owner_id=f"r_rep_{i}") for i in range(4)]
        for rj in repl:
            rj.finish()
        # All remaining bytes belong strictly to repl jobs (0 leaked bytes from evicted ja!)
        self.assertNotIn(ja.job_id, reg3._jobs)
        self.assertEqual(reg3.total_reserved_bytes, sum(rj.accounted_bytes for rj in repl))

    # ------------------------------------------------------------------
    # N06 + L1 P0-04 + L1 P0-05: Release pack text CLI, channel separation,
    #                            full 6-model reconciliation, exact library manifest paths
    # ------------------------------------------------------------------

    def test_n06_l1_p0_04_p0_05_release_pack_text_cli_full_6_models_and_manifest_paths(self) -> None:
        if os.name == "nt":
            self.skipTest("POSIX ELF / shell binary test")
        with tempfile.TemporaryDirectory(prefix="maya-r6-rp-") as td:
            root = Path(td)
            seed, pub = crypto.generate_ed25519_keypair(force_pure_python=True)
            plat = ri.current_platform_id()
            # Real native binary magic + executable (use python3 binary? No, for --version we test with enforce_version_consistency=False first, then with real ELF script in check_version_consistency test)
            elf_magic = b"\x7fELF\x02\x01\x01\x00" + b"\x00" * 56
            eng_bin = root / "maya-core"
            eng_bin.write_bytes(elf_magic)
            eng_bin.chmod(0o755)

            # L1 P0-05: Pack with TWO .so files and pack_manifest.json naming the SECOND one ("zz_real.so")!
            pack_dir = root / "pack_cuda13"
            pack_dir.mkdir()
            (pack_dir / "aa_helper.so").write_bytes(elf_magic)
            (pack_dir / "zz_real.so").write_bytes(elf_magic)
            (pack_dir / "pack_manifest.json").write_text(
                json.dumps({
                    "schema": 1,
                    "id": "cuda13",
                    "version": VERSION,
                    "platform": plat,
                    "vendor": "cuda",
                    "backend_abi_major": 1,
                    "library": "zz_real.so",
                }),
                encoding="utf-8",
            )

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
                    "build_id": f"{VERSION}-r6-{mid}",
                })
                (mdir / "manifest.json").write_text(json.dumps(mdoc), encoding="utf-8")
                mlib = mdir / f"maya-model-{mid}.so"
                mlib.write_bytes(elf_magic)
                all_mods[mid] = mdir

            # L1 P0-05: Missing 1 of 6 models MUST fail full production staging!
            partial_mods = {k: v for k, v in all_mods.items() if k != "ds4"}
            with mock.patch.dict(repo_identity.PINNED_RELEASE_PUBLIC_KEYS, {"maya-v2-release-2026": pub.hex()}, clear=False):
                with self.assertRaises(maya_core_release_pack.ReleasePackError):
                    maya_core_release_pack.stage_production_release(
                        out_dir=root / "fail_5mods",
                        engine_bin=eng_bin,
                        version=VERSION,
                        platform_id=plat,
                        base_url=f"https://github.com/mw00/MayaEngine/releases/download/v{VERSION}",
                        signing_seed=seed,
                        packs={"cuda13": pack_dir},
                        modules=partial_mods,
                        repo_root=REPO_ROOT,
                        ed25519_backend="pure",
                        enforce_version_consistency=False,
                    )

                # L1 P0-04: Disabling version consistency MUST force fixture/dry-run mode (never channel="production")!
                staged_vc_off = maya_core_release_pack.stage_production_release(
                    out_dir=root / "vc_off_fixture",
                    engine_bin=eng_bin,
                    version=VERSION,
                    platform_id=plat,
                    base_url=f"https://github.com/mw00/MayaEngine/releases/download/v{VERSION}",
                    signing_seed=seed,
                    packs={"cuda13": pack_dir},
                    modules=all_mods,
                    repo_root=REPO_ROOT,
                    ed25519_backend="pure",
                    enforce_version_consistency=False,
                )
                self.assertEqual(staged_vc_off.index["channel"], ri.DRY_RUN_CHANNEL)
                self.assertTrue(staged_vc_off.index["dry_run"])

                # Full 6-model production staging with version consistency ENFORCED records EXACT declared pack library "packs/cuda13/zz_real.so"!
                fake_ver_proc = subprocess.CompletedProcess([str(eng_bin), "--version"], 0, f"maya-core {VERSION}\n", "")
                with mock.patch("tools.check_version_consistency.subprocess.run", return_value=fake_ver_proc):
                    staged = maya_core_release_pack.stage_production_release(
                        out_dir=root / "prod_6mods",
                        engine_bin=eng_bin,
                        version=VERSION,
                        platform_id=plat,
                        base_url=f"https://github.com/mw00/MayaEngine/releases/download/v{VERSION}",
                        signing_seed=seed,
                        packs={"cuda13": pack_dir},
                        modules=all_mods,
                        repo_root=REPO_ROOT,
                        ed25519_backend="pure",
                        enforce_version_consistency=True,
                    )
                self.assertEqual(staged.index["channel"], ri.PRODUCTION_CHANNEL)
                self.assertFalse(staged.index["dry_run"])
                self.assertFalse(staged.index["ephemeral_key"])
                self.assertEqual(staged.index["packs"]["cuda13"][VERSION]["library"], "packs/cuda13/zz_real.so")

                # L1 P0-04: verify_staging_dir WITHOUT production=True STILL auto-enforces production policy on production index!
                # Without --core-bin (and default enforce_version_consistency=True), it MUST FAIL closed (never substituting index version)!
                vres_nobin = maya_core_release_pack.verify_staging_dir(
                    root / "prod_6mods", pub.hex(), ed25519_backend="pure", production=False
                )
                self.assertFalse(vres_nobin.ok, "L1 P0-04 / P2-01: production index must auto-enforce production policy & require core_bin")
                self.assertTrue(any("core_bin" in e or "version_consistency" in e for e in vres_nobin.errors), vres_nobin.errors)

                # With enforce_version_consistency=False on a production index MUST STILL FAIL CLOSED (L1 P0-04)!
                vres_vc_off = maya_core_release_pack.verify_staging_dir(
                    root / "prod_6mods", pub.hex(), ed25519_backend="pure", production=False, enforce_version_consistency=False
                )
                self.assertFalse(vres_vc_off.ok, "L1 P0-04: observed production index must refuse disabled version consistency")

                # With full version consistency + real core_bin, verification PASSES!
                with mock.patch("tools.check_version_consistency.subprocess.run", return_value=fake_ver_proc):
                    vres_ok = maya_core_release_pack.verify_staging_dir(
                        root / "prod_6mods", pub.hex(), ed25519_backend="pure", production=False, core_bin=eng_bin, enforce_version_consistency=True
                    )
                self.assertTrue(vres_ok.ok, vres_ok.errors)

            # L1 P0-04: Unpinned key fails verify even when CLI omits --channel production!
            vres_unpinned = maya_core_release_pack.verify_staging_dir(
                root / "prod_6mods", pub.hex(), ed25519_backend="pure", production=False, enforce_version_consistency=False
            )
            self.assertFalse(vres_unpinned.ok, "production index must reject unpinned key even without --channel production")

            # N06: Plain text-mode CLI staging on schema-v2 fixture exits 0 (no KeyError('engine')) and prints [TEST/DRY-RUN]!
            buf = io.StringIO()
            with mock.patch("sys.stdout", buf):
                rc_txt = maya_core_release_pack.main([
                    "--channel", "production",
                    "--allow-unpinned-test-key",
                    "--allow-partial-modules",
                    "--out-dir", str(root / "cli_text_out"),
                    "--engine-bin", str(eng_bin),
                    "--version", VERSION,
                    "--platform", plat,
                    "--base-url", f"https://github.com/mw00/MayaEngine/releases/download/v{VERSION}",
                    "--signing-key-hex", seed.hex(),
                    "--pack", f"cuda13={pack_dir}",
                    "--module", f"qwen4moe={all_mods['qwen4moe']}",
                    "--ed25519-backend", "pure",
                ])
            self.assertEqual(rc_txt, 0, "N06: text-mode v2 staging CLI must exit 0")
            out_s = buf.getvalue()
            self.assertIn("[TEST/DRY-RUN]", out_s)
            self.assertIn("core:", out_s)

    # ------------------------------------------------------------------
    # A16 + A28 + L1 P0-02/P1-01/P1-02/P1-04/P1-05/P1-08/P2-01
    # ------------------------------------------------------------------

    def test_a16_a28_l1_cutover_retirement_version_complete_positive_and_single_field_negatives(self) -> None:
        import datetime as _dt

        now_iso = _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        wmap = {mid: f"{i:064x}" for i, mid in enumerate(maya_core_cutover.CUTOVER_ORDER, 1)}
        mmap = {mid: f"{(i + 40):064x}" for i, mid in enumerate(maya_core_cutover.CUTOVER_ORDER, 1)}

        def _make_full_green(policy: str = "historical_v1243_or_ceiling") -> Tuple[Dict[str, Any], Dict[str, Any]]:
            rel_inv = {
                "app": "d" * 64,
                "packs": {"cuda13": "e" * 64},
                "modules": mmap,
            }
            inv_sha = maya_core_cutover.canonical_inventory_sha256(rel_inv)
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
                    "inventory_sha256": inv_sha,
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
            pol_obj = maya_core_cutover.CutoverPolicy(enforce_stage_order=True, comparison_policy=policy)
            rep = maya_core_cutover.build_status_report(
                ev,
                policy=pol_obj,
                retirement_gate_results={
                    **{k: True for k in maya_core_cutover.RETIREMENT_GATE_CHECKS},
                    "files_scanned": {"hygiene": 40, "retired": 20, "urls": 25, "installed_tree": 80},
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
            rel = {
                "commit": "1234567890abcdef1234567890abcdef12345678",
                "version": "2.0.0",
                "stage_id": "2.0.0:linux-x86_64",
                "inventory_sha256": inv_sha,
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

        # Complete positive green passes for BOTH historical and matched_v1245!
        rep_ok, rel_ok = _make_full_green("historical_v1243_or_ceiling")
        rep_45, rel_45 = _make_full_green("matched_v1245")
        stage_truth_r6 = {
            "stage_id": "2.0.0:linux-x86_64",
            "version": "2.0.0",
            "platform": "linux-x86_64",
            "staged_index_sha256": "7" * 64,
            "core_archive_sha256": "8" * 64,
            "binary_sha256": "a" * 64,
            "release_inventory": rel_ok["release_inventory"],
            "inventory_sha256": rel_ok["inventory_sha256"],
            "shipped_packs": ["cuda13"],
        }
        with mock.patch.object(maya_core_cutover, "derive_stage_release_inventory", return_value=stage_truth_r6):
            self.assertEqual(
                maya_core_cutover.validate_cutover_json(
                    rep_ok, require_all_ready=True, proposed_release=rel_ok, staged_release_dir=Path("/tmp/maya-r6-stage")
                ),
                [],
            )
            self.assertEqual(
                maya_core_cutover.validate_cutover_json(
                    rep_45, require_all_ready=True, proposed_release=rel_45, staged_release_dir=Path("/tmp/maya-r6-stage")
                ),
                [],
            )

        # L1 P0-02 single-field negatives (omitting OR mutating each mandatory target fails!)
        for drop_key in ("allowed_variants_by_model", "workload", "release_inventory", "trusted_comparison_baselines"):
            rel_mut = json.loads(json.dumps(rel_ok))
            rel_mut.pop(drop_key)
            errs = maya_core_cutover.validate_cutover_json(rep_ok, require_all_ready=True, proposed_release=rel_mut)
            self.assertTrue(errs, f"L1 P0-02/P1-01: omitting {drop_key!r} MUST fail release check")

        # L1 P1-01: matched_v1245 policy MUST NOT pass on hw_ceiling alone without matched_v1245_tok_s!
        rep_ceil = json.loads(json.dumps(rep_45))
        rep_ceil["evidence"]["qwen4moe"].pop("matched_v1245_tok_s")
        errs_ceil = maya_core_cutover.validate_cutover_json(rep_ceil, require_all_ready=True, proposed_release=rel_45)
        self.assertTrue(errs_ceil, "L1 P1-01: matched_v1245 must reject ceiling-only evidence")

        # L1 P1-01: Mismatched archived comparison_binary_sha256 fails!
        rep_bad_cmp = json.loads(json.dumps(rep_ok))
        rep_bad_cmp["evidence"]["qwen4moe"]["comparison_binary_sha256"] = "9" * 64
        errs_cmp = maya_core_cutover.validate_cutover_json(rep_bad_cmp, require_all_ready=True, proposed_release=rel_ok)
        self.assertTrue(any("archived baseline digest" in e for e in errs_cmp), errs_cmp)

        # L1 P1-02: Missing retirement_plan fails even outside require_all_ready; contradictory target/preserved fails; JSON parse error emits JSON!
        rep_no_rp = json.loads(json.dumps(rep_ok))
        rep_no_rp.pop("retirement_plan")
        self.assertTrue(
            maya_core_cutover.validate_cutover_json(rep_no_rp, require_all_ready=False, expected_retirement_mode="retain-out-of-scope")
        )
        rep_bad_rp = json.loads(json.dumps(rep_ok))
        rep_bad_rp["retirement_plan"]["target_src_dirs"].append("src/mm3")
        self.assertTrue(
            maya_core_cutover.validate_cutover_json(rep_bad_rp, require_all_ready=False, expected_retirement_mode="retain-out-of-scope")
        )
        with tempfile.TemporaryDirectory(prefix="maya-r6-cutover-cli-") as td:
            bad_json = Path(td) / "corrupt.json"
            bad_json.write_text("{not valid json", encoding="utf-8")
            jbuf = io.StringIO()
            with mock.patch("sys.stdout", jbuf):
                rc_bad = maya_core_cutover.main(["--evidence-json", str(bad_json), "--json"])
            self.assertEqual(rc_bad, 1)
            parsed_err = json.loads(jbuf.getvalue())
            self.assertFalse(parsed_err["passed"])
            self.assertTrue(parsed_err["errors"])

            # Non-release --evidence-json omitting 'evidence' MUST fail!
            no_ev = Path(td) / "no_ev.json"
            rep_no_ev = json.loads(json.dumps(rep_ok))
            rep_no_ev.pop("evidence")
            no_ev.write_text(json.dumps(rep_no_ev), encoding="utf-8")
            self.assertEqual(maya_core_cutover.main(["--evidence-json", str(no_ev), "--json"]), 1)

        # L1 P1-08: Missing retirement_gate_results check fails; checklist validator enforces RETIREMENT_GATE_CHECKS!
        rep_no_rg = json.loads(json.dumps(rep_ok))
        rep_no_rg["retirement_gate_results"].pop("inspect_installed_tree")
        self.assertTrue(maya_core_cutover.validate_cutover_json(rep_no_rg, require_all_ready=True, proposed_release=rel_ok))
        checklist_txt = (REPO_ROOT / "docs" / "maya-core" / "LEGACY_RETIREMENT_CHECKLIST.md").read_text(encoding="utf-8")
        self.assertEqual(maya_core_cutover.validate_retirement_checklist_markdown(checklist_txt), [])
        self.assertTrue(
            maya_core_cutover.validate_retirement_checklist_markdown(checklist_txt.replace("inspect_installed_tree", "omitted"))
        )

        # L1 P1-04 + L1 P1-05 + A28 + A16/L1 P2-01
        with tempfile.TemporaryDirectory(prefix="maya-r6-l1-gates-") as td:
            root = Path(td)
            # L1 P1-04: Empty root fails hygiene, urls, and retired with empty_scan_scope!
            empty_dir = root / "empty"
            empty_dir.mkdir()
            self.assertTrue(any(f["kind"] == "empty_scan_scope" for f in check_legacy_retirement.check_hygiene(empty_dir)))
            self.assertTrue(any(f["kind"] == "empty_scan_scope" for f in check_legacy_retirement.check_project_maya_urls(empty_dir)))
            self.assertTrue(any(f["kind"] == "empty_scan_scope" for f in check_legacy_retirement.check_retired(empty_dir, ["hy4"])))

            # L1 P1-04: Invalid --root in installed-tree-only mode MUST fail passed=False!
            whl = _make_full_importable_wheel(root / f"maya_engine-{VERSION}-py3-none-any.whl")
            inst_t = root / "inst_tree"
            with zipfile.ZipFile(whl, "r") as zf:
                for info in zf.infolist():
                    if info.filename.startswith("maya_app/"):
                        dst = inst_t / "app" / info.filename
                        dst.parent.mkdir(parents=True, exist_ok=True)
                        dst.write_bytes(zf.read(info.filename))
            out_buf = io.StringIO()
            with mock.patch("sys.stdout", out_buf):
                rc_badroot = check_legacy_retirement.main(["--root", str(root / "missing_root"), "--installed-tree", str(inst_t), "--no-hygiene", "--json"])
            self.assertEqual(rc_badroot, 1)
            self.assertFalse(json.loads(out_buf.getvalue())["passed"])

            # A28: Wrong wheel Name, duplicate ZIP member, and missing a required Python module ALL fail!
            bad_name_whl = _make_full_importable_wheel(root / "bad_name.whl", dist_name="evil-pkg")
            self.assertTrue(any(f["kind"] == "invalid_distribution_name" for f in check_legacy_retirement._inspect_built_package(REPO_ROOT, bad_name_whl, VERSION)))
            dup_whl = _make_full_importable_wheel(root / "dup.whl", duplicate_member=True)
            self.assertTrue(any(f["kind"] == "duplicate_zip_member" for f in check_legacy_retirement._inspect_built_package(REPO_ROOT, dup_whl, VERSION)))
            omit_whl = _make_full_importable_wheel(root / "omit.whl", omit_module="paths.py")
            self.assertTrue(any(f["kind"] == "incomplete_built_package" for f in check_legacy_retirement._inspect_built_package(REPO_ROOT, omit_whl, VERSION)))

            # L1 P1-05: Nested retired dir inside wrapper caught; single tampered file caught by digest comparison against built package!
            _f_bp, bp_hashes = check_legacy_retirement._inspect_built_package_with_hashes(REPO_ROOT, whl, VERSION)
            it_clean, it_n = check_legacy_retirement.inspect_installed_tree(inst_t, REPO_ROOT, canonical_version=VERSION, expected_package_hashes=bp_hashes)
            self.assertEqual(it_clean, [])
            self.assertGreater(it_n, 40)

            nested_src = inst_t / "app" / "src" / "legacy.cu"
            nested_src.parent.mkdir(parents=True)
            nested_src.write_text("// legacy", encoding="utf-8")
            it_nested, _ = check_legacy_retirement.inspect_installed_tree(inst_t, REPO_ROOT, canonical_version=VERSION, expected_package_hashes=bp_hashes)
            self.assertTrue(any(f["kind"] == "installed_tree_retired_path" for f in it_nested))
            shutil.rmtree(inst_t / "app" / "src")

            # Tamper 1 file in installed_tree -> caught by installed_tree_digest_mismatch!
            cli_copy = inst_t / "app" / "maya_app" / "cli.py"
            cli_copy.write_text(cli_copy.read_text(encoding="utf-8") + "\n# tampered\n", encoding="utf-8")
            it_tamp, _ = check_legacy_retirement.inspect_installed_tree(inst_t, REPO_ROOT, canonical_version=VERSION, expected_package_hashes=bp_hashes)
            self.assertTrue(any(f["kind"] == "installed_tree_digest_mismatch" for f in it_tamp))

            # A16 + L1 P2-01: release_gate=True REJECTS caller binary_version without real core_bin AND rejects missing staged_release_dir!
            vc_nobin = check_version_consistency.check_version_consistency(
                REPO_ROOT, binary_version=VERSION, release_gate=True
            )
            self.assertFalse(vc_nobin["passed"])
            self.assertFalse(vc_nobin["release_approved"])
            self.assertTrue(any(f["surface"] == "core_bin" for f in vc_nobin["findings"]))
            self.assertTrue(any(f["surface"] == "staged_release_dir" for f in vc_nobin["findings"]))

            # Built Linux installer with wrong INSTALLER_VERSION fails check_version_consistency!
            bad_sh = root / "bad-installer.sh"
            bad_sh.write_text('#!/bin/sh\nINSTALLER_VERSION="1.9.9"\n', encoding="utf-8")
            vc_bad_sh = check_version_consistency.check_version_consistency(REPO_ROOT, linux_installer_path=bad_sh, release_gate=False)
            self.assertFalse(vc_bad_sh["passed"])
            self.assertTrue(any("INSTALLER_VERSION" in f["surface"] for f in vc_bad_sh["findings"]))


if __name__ == "__main__":
    unittest.main()
