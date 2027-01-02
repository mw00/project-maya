# SPDX-License-Identifier: Apache-2.0
# Spec: docs/maya-core/spec/test-runner.md
"""Adversarial regression suite closing all Round-4 findings (A01..A33) and L1 tools reconciliation."""

from __future__ import annotations

import errno
import hashlib
import inspect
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
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from maya_app import cli, config_store, launch, paths as maya_paths, registry, serve
from maya_app.install import bootstrap, crypto, downloader, manager as inst_mgr, release_index as ri, repo_identity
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

VERSION = (REPO_ROOT / "VERSION").read_text(encoding="utf-8").strip()


def _make_minimal_gguf(path: Path, *, arch: str = "qwen3moe", name: str = "qwen4-test") -> Path:
    """Write a minimal valid GGUF v3 header with general.architecture & general.name."""
    path.parent.mkdir(parents=True, exist_ok=True)

    def _s(val: str) -> bytes:
        b = val.encode("utf-8")
        return struct.pack("<Q", len(b)) + b

    kvs = [
        ("general.architecture", arch),
        ("general.name", name),
        (f"{arch}.block_count", 24),
        (f"{arch}.embedding_length", 2048),
    ]
    buf = bytearray()
    buf += b"GGUF"
    buf += struct.pack("<IQQ", 3, 0, len(kvs))
    for k, v in kvs:
        buf += _s(k)
        if isinstance(v, str):
            buf += struct.pack("<I", 8) + _s(v)
        else:
            buf += struct.pack("<II", 4, int(v))
    path.write_bytes(bytes(buf))
    return path


def _make_elf_stub(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"\x7fELF\x02\x01\x01\x00" + b"\x00" * 56)
    if os.name != "nt":
        os.chmod(path, 0o755)
    return path


def _make_script_binary(path: Path, *, version: str = "2.0.0", packs: Sequence[str] = ("cpu",)) -> Path:
    """Strict stub implementing exact Phase 5B native contract and rejecting ANY unknown/extra args with rc=2 (A23)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    packs_str = " ".join(packs)
    script = (
        "#!/bin/sh\n"
        f'if [ "$#" -eq 1 ] && [ "$1" = "--version" ]; then echo "maya-core {version}"; exit 0; fi\n'
        f'if [ "$#" -eq 1 ] && [ "$1" = "--packs" ]; then echo "{packs_str}"; exit 0; fi\n'
        'if [ "$#" -eq 5 ] && [ "$1" = "--module-check" ] && [ "$3" = "--expected-module" ] && [ "$5" = "--json" ]; then\n'
        '  if [ -d "$2" ] && [ -f "$2/manifest.json" ]; then\n'
        '    abs_d=$(cd "$2" && pwd)\n'
        '    bid=$(basename "$abs_d")\n'
        '    if [ "$bid" != "$4" ]; then echo "dir id mismatch" >&2; exit 1; fi\n'
        '    printf \'{"ok":true,"mode":"installed_dir","expected_dir":"%s","verified_dir":"%s","modules":[{"ok":true,"id":"%s"}]}\\n\' "$2" "$abs_d" "$bid"\n'
        '    exit 0\n'
        '  fi\n'
        '  printf \'{"ok":false,"error":"missing manifest"}\\n\'\n'
        '  exit 1\n'
        'fi\n'
        'echo "error: unknown or malformed arguments: $*" >&2\n'
        'exit 2\n'
    )
    path.write_text(script, encoding="utf-8")
    if os.name != "nt":
        os.chmod(path, 0o755)
    return path


def _make_valid_wheel(out_path: Path, *, version: str = "2.0.0", extra_dist_info: Optional[str] = None) -> Path:
    """Build a COMPLETE real importable wheel containing all required Python modules, 6 manifests, web assets & dist-info (A28)."""
    from maya_app.resources import (
        REQUIRED_APP_PYTHON_MODULES, REQUIRED_LOCALE_FILES,
        REQUIRED_MODEL_MANIFESTS, REQUIRED_WEB_RESOURCES,
    )

    import base64 as _b64

    out_path.parent.mkdir(parents=True, exist_ok=True)
    di = f"maya_engine-{version}.dist-info"
    rec_rows: List[str] = []
    with zipfile.ZipFile(out_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        def _add(arc: str, data: bytes) -> None:
            zf.writestr(arc, data)
            hb = _b64.urlsafe_b64encode(hashlib.sha256(data).digest()).rstrip(b"=").decode("ascii")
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
            wraw = (REPO_ROOT / rel).read_bytes()
            if wrel == "settings.js" and version != VERSION:
                wraw = wraw.decode("utf-8").replace(f"v{VERSION}", f"v{version}").encode("utf-8")
            _add(rel, wraw)
        for lf in REQUIRED_LOCALE_FILES:
            rel = f"maya_app/locales/{lf}"
            _add(rel, (REPO_ROOT / rel).read_bytes())
        _add(f"{di}/METADATA", f"Metadata-Version: 2.1\nName: maya-engine\nVersion: {version}\n".encode("utf-8"))
        _add(f"{di}/WHEEL", b"Wheel-Version: 1.0\nGenerator: bdist_wheel\nRoot-Is-Purelib: true\nTag: py3-none-any\n")
        _add(
            f"{di}/entry_points.txt",
            b"[console_scripts]\nmaya = maya_app.launch:main\n\n[gui_scripts]\nmaya-gui = maya_app.launch:gui_main\n",
        )
        if extra_dist_info:
            _add(f"{extra_dist_info}/METADATA", b"Metadata-Version: 2.1\nName: other\nVersion: 9.9.9\n")
        rec_rows.append(f"{di}/RECORD,,")
        zf.writestr(f"{di}/RECORD", ("\n".join(rec_rows) + "\n").encode("utf-8"))
    return out_path


def _make_signed_v2_bundle(
    root: Path,
    *,
    version: str = "2.0.0",
    modules: Sequence[str] = ri.IN_SCOPE_MODELS,
    packs: Sequence[str] = ("cuda13",),
    priv_key: Optional[bytes] = None,
    pub_key: Optional[bytes] = None,
    key_id: str = "maya-v2-test-key",
    include_app: bool = True,
) -> Dict[str, Any]:
    if priv_key is None or pub_key is None:
        priv_key, pub_key = crypto.generate_ed25519_keypair(force_pure_python=True)
    plat = ri.current_platform_id()
    art_dir = root / f"arts_{version}_{'_'.join(modules)}_{'_'.join(packs)}"
    art_dir.mkdir(parents=True, exist_ok=True)
    exe_name = "maya-core.exe" if plat.startswith("win-") else "maya-core"
    lib_ext = ".dll" if plat.startswith("win-") else (".dylib" if plat.startswith("macos-") else ".so")
    magic = b"MZ\x90\x00" if plat.startswith("win-") else (b"\xcf\xfa\xed\xfe" if plat.startswith("macos-") else b"\x7fELF")

    # Core archive
    core_zip = art_dir / f"maya-core-{version}-{plat}.zip"
    cman = json.dumps(
        {"schema": 1, "version": version, "platform": plat, "channel": "production", "abi": {"major": 1, "minor": 0}, "entrypoint": exe_name, "probe_args": ["--packs"]},
        sort_keys=True,
    ).encode("utf-8")
    with zipfile.ZipFile(core_zip, "w") as zf:
        zf.writestr(exe_name, magic + b"\x02\x01\x01\x00" + b"\x00" * 64)
        zf.writestr("core_manifest.json", cman)
        zf.writestr("LICENSE", (REPO_ROOT / "LICENSE").read_bytes())
        zf.writestr("LICENSES.md", (REPO_ROOT / "LICENSES.md").read_bytes())
    core_sha = crypto.sha256_file(core_zip)
    core_entries = {
        version: {
            "version": version,
            "platform": plat,
            "filename": core_zip.name,
            "sha256": core_sha,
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
            {"schema": 1, "id": bid, "version": version, "platform": plat, "vendor": ri.backend_vendor_for(bid), "backend_abi_major": 1, "library": lib_name},
            sort_keys=True,
        ).encode("utf-8")
        with zipfile.ZipFile(pzip, "w") as zf:
            zf.writestr(f"packs/{bid}/{lib_name}", magic + b"\x02\x01\x01\x00" + b"\x00" * 64)
            zf.writestr(f"packs/{bid}/pack_manifest.json", pm)
        psha = crypto.sha256_file(pzip)
        pack_entries[bid] = {
            version: {
                "id": bid,
                "version": version,
                "platform": plat,
                "vendor": ri.backend_vendor_for(bid),
                "backend_abi_major": 1,
                "filename": pzip.name,
                "sha256": psha,
                "size": pzip.stat().st_size,
                "library": lib_name,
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
            "build_id": f"{version}-r5-{mid}",
        })
        mbytes = json.dumps(mdoc, sort_keys=True).encode("utf-8")
        lib_name = f"maya-model-{mid}{lib_ext}"
        with zipfile.ZipFile(mzip, "w") as zf:
            zf.writestr("manifest.json", mbytes)
            zf.writestr(lib_name, magic + b"\x02\x01\x01\x00" + b"\x00" * 64)
        msha = crypto.sha256_file(mzip)
        mod_entries[mid] = {
            version: {
                "id": mid,
                "version": version,
                "platform": plat,
                "filename": mzip.name,
                "sha256": msha,
                "size": mzip.stat().st_size,
                "library": lib_name,
                "manifest_sha256": crypto.sha256_bytes(mbytes),
                "module_abi": {"major": 1, "minor": 0},
                "url": f"https://github.com/mw00/MayaEngine/releases/download/v{version}/{mzip.name}",
                "urls": [f"https://github.com/mw00/MayaEngine/releases/download/v{version}/{mzip.name}"],
            }
        }

    app_entries: Optional[Dict[str, Dict[str, Any]]] = None
    if include_app:
        azip = art_dir / f"maya-app-{version}-{plat}.zip"
        whl = _make_valid_wheel(art_dir / f"maya_engine-{version}-py3-none-any.whl", version=version)
        with zipfile.ZipFile(azip, "w") as zf:
            zf.writestr(f"app/{whl.name}", whl.read_bytes())
        asha = crypto.sha256_file(azip)
        app_entries = {
            version: {
                "version": version,
                "platform": plat,
                "filename": azip.name,
                "sha256": asha,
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
        repo=repo_identity.CANONICAL_REPO_SLUG,
        repo_id=repo_identity.PUBLIC_REPO_ID,
        channel=ri.PRODUCTION_CHANNEL,
    )
    signed_idx = crypto.sign_index(idx, priv_key, force_pure_python=True)
    idx_path = art_dir / "index.json"
    idx_path.write_text(json.dumps(signed_idx, indent=2, sort_keys=True), encoding="utf-8")

    bundle_zip = root / f"bundle_{version}_{'_'.join(modules)}_{'_'.join(packs)}.zip"
    mgr = inst_mgr.InstallManager(root / "_bundle_builder", public_key=pub_key, production=True, expected_platform=plat)
    mgr.create_bundle(bundle_zip, signed_idx, art_dir, module_versions={m: [version] for m in modules})
    return {
        "bundle_zip": bundle_zip,
        "index_doc": signed_idx,
        "index_path": idx_path,
        "artifacts_dir": art_dir,
        "priv_key": priv_key,
        "pub_key": pub_key,
        "platform": plat,
    }


def _http_req(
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
        try:
            parsed = json.loads(raw) if raw else {}
        except ValueError:
            parsed = {"raw": raw}
        return code, parsed, hdrs_out


def _create_control_headers(base_url: str) -> Dict[str, str]:
    st, doc, hdrs = _http_req(f"{base_url}/api/session", method="POST")
    assert st == 200, (st, doc)
    out = {
        "X-Maya-Session": doc["session_token"],
        "X-Maya-CSRF": doc["csrf_token"],
    }
    if "Set-Cookie" in hdrs:
        out["Cookie"] = hdrs["Set-Cookie"].split(";", 1)[0]
    return out


class TestPhase5AppHardeningR5(unittest.TestCase):
    def setUp(self) -> None:
        for patcher in (
            mock.patch.object(inst_mgr.InstallManager, "_detect_gpu_vendors", return_value={"cuda"}),
            mock.patch.object(inst_mgr.InstallManager, "_detect_cuda_pack", return_value="cuda13"),
            mock.patch.object(inst_mgr.InstallManager, "_linux_rocm_available", return_value=True),
        ):
            patcher.start()
            self.addCleanup(patcher.stop)
    """Comprehensive adversarial tests for Round-4 findings A01..A33 + L1 shared tools."""

    # ------------------------------------------------------------------
    # A01: Shared .install.lock + staged import identity recheck inside lock
    # ------------------------------------------------------------------

    def test_a01_shared_install_lock_and_staged_identity_recheck(self) -> None:
        with tempfile.TemporaryDirectory(prefix="maya-a01-") as td:
            root = Path(td)
            data_dir = root / "data"
            data_dir.mkdir()
            # Lock path MUST be unified to <data_dir>/.install.lock
            mgr = inst_mgr.InstallManager(data_dir, production=False)
            self.assertEqual(mgr.lock_path, inst_mgr.shared_install_lock_path(data_dir))
            self.assertEqual(mgr.lock_path.name, ".install.lock")
            src_http = (REPO_ROOT / "maya_app" / "serve" / "http_server.py").read_text(encoding="utf-8")
            self.assertIn("shared_install_lock_path", src_http)
            self.assertNotIn('/ "install.lock"', src_http)

            # Staged identity recheck inside lock MUST detect file swap before commit!
            mdir = root / "model_qwen4"
            gpath = _make_minimal_gguf(mdir / "qwen4.gguf", arch="qwen3moe", name="qwen4-orig")
            staged = mgr.import_model_dir(mdir, model_id="qwen4moe", commit=False)
            self.assertIn("_staged_identities", staged)

            # Tamper/swap the staged GGUF file before commit acquires .install.lock
            gpath.unlink()
            _make_minimal_gguf(gpath, arch="qwen3moe", name="qwen4-swapped-longer-name-for-size-diff")
            with self.assertRaises(inst_mgr.ModelImportError):
                mgr.commit_library_entry(staged)

    # ------------------------------------------------------------------
    # A02 + A33: Delete restore preserves quarantine until verified & separates pending_cleanup_bytes
    # ------------------------------------------------------------------

    def test_a02_a33_delete_restore_integrity_and_pending_cleanup_accounting(self) -> None:
        with tempfile.TemporaryDirectory(prefix="maya-a02-a33-") as td:
            root = Path(td)
            models_dir = root / "models"
            configs_dir = root / "configs"
            data_dir = root / "data"
            models_dir.mkdir()
            configs_dir.mkdir()
            data_dir.mkdir()
            lib_file = data_dir / "library.json"
            lib_file.write_text(json.dumps({"schema": 1, "models": {}}), encoding="utf-8")

            w1 = _make_minimal_gguf(models_dir / "w1.gguf", arch="qwen3moe")
            w1_bytes = w1.read_bytes()
            cfg_p = configs_dir / "maya-qwen4moe.json"
            cfg_p.write_text(
                json.dumps({"schema": 2, "model_id": "qwen4moe", "model_path": str(w1), "backend": "auto"}),
                encoding="utf-8",
            )
            cfg_sz = cfg_p.stat().st_size
            w1_sz = w1.stat().st_size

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
                configs_dir=configs_dir,
                models_dir=models_dir,
                library_file=lib_file,
                lazy_load=True,
                enable_web_ui=False,
            )
            srv.models_controller.loaded = False
            host, port = srv.start_background()
            base = f"http://{host}:{port}"
            try:
                hdrs = _create_control_headers(base)
                # A33: Fail ONLY quarantine unlink of w1 (keep cfg unlink succeeding) -> freed_bytes == cfg_sz, pending_cleanup_bytes == w1_sz!
                real_unlink = os.unlink

                def _fail_w1_unlink(path_arg: Any, *args: Any, **kwargs: Any) -> Any:
                    if str(path_arg).endswith("w1.gguf"):
                        raise PermissionError("simulated locked weight file")
                    return real_unlink(path_arg, *args, **kwargs)

                with mock.patch("maya_app.serve.http_server.os.unlink", side_effect=_fail_w1_unlink):
                    st, body, _ = _http_req(
                        f"{base}/api/models/delete",
                        method="POST",
                        body={"file": "maya-qwen4moe.json", "files": True},
                        headers=hdrs,
                    )
                self.assertEqual(st, 200, body)
                self.assertEqual(body["freed_bytes"], cfg_sz)
                self.assertEqual(body["pending_cleanup_bytes"], w1_sz)
                self.assertEqual(body["logical_removed_bytes"], cfg_sz + w1_sz)
                self.assertEqual(body["cleanup_pending"], 1)
                self.assertEqual(len(body["cleanup_pending_files"]), 1)
                self.assertTrue(Path(body["cleanup_pending_files"][0]).is_file())
                self.assertEqual(body["cleanup_pending_write_errors"], [])

                # A02: Recreate config + weight, fail second file quarantine verification AND occupy original config slot
                # so restore is incomplete -> quarantine copy MUST remain intact and unresolved MUST report actual surviving_paths!
                w2 = _make_minimal_gguf(models_dir / "w2.gguf", arch="qwen3moe")
                cfg2 = configs_dir / "maya-qwen4moe-2.json"
                cfg2.write_text(
                    json.dumps({"schema": 2, "model_id": "qwen4moe", "model_path": str(w2), "backend": "auto"}),
                    encoding="utf-8",
                )
                real_rename = os.rename

                def _tamper_on_w2(src_p: Any, dst_p: Any, *args: Any, **kwargs: Any) -> Any:
                    if str(src_p).endswith("w2.gguf"):
                        # Create a conflicting occupant at cfg2 so restoring cfg2 fails with EEXIST!
                        if not cfg2.exists():
                            cfg2.write_text("occupant", encoding="utf-8")
                        raise OSError(errno.EIO, "injected failure during w2 quarantine")
                    return real_rename(src_p, dst_p, *args, **kwargs)

                with mock.patch("maya_app.serve.http_server.os.rename", side_effect=_tamper_on_w2):
                    st2, body2, _ = _http_req(
                        f"{base}/api/models/delete",
                        method="POST",
                        body={"file": "maya-qwen4moe-2.json", "files": True},
                        headers=hdrs,
                    )
                self.assertEqual(st2, 500, body2)
                self.assertIn("unresolved", body2)
                self.assertTrue(body2["unresolved"])
                item = body2["unresolved"][0]
                self.assertTrue(item["quarantine_exists"])
                self.assertTrue(Path(item["quarantine"]).is_file())
                self.assertIn(item["quarantine"], item["surviving_paths"])
                self.assertTrue(body2["recovery_files"])
                self.assertTrue(Path(body2["recovery_files"][0]).is_file())
            finally:
                srv.stop()

    # ------------------------------------------------------------------
    # A04 + A30 + A31 + A32: Linux installer rollback, base schema-2 migration, EXDEV restore, ledger retention
    # ------------------------------------------------------------------

    @unittest.skipIf(os.name == "nt", "Linux installer tests run on POSIX")
    def test_a04_a30_a31_a32_linux_installer_hardening(self) -> None:
        linst = _r9._load_linux_install_module()

        with tempfile.TemporaryDirectory(prefix="maya-linux-r5-") as td:
            root = Path(td)
            # A32: Cross-device EXDEV on os.replace(bak, dst) MUST succeed via temp sibling on dst.parent!
            bak_dir = root / "fs_a"
            dst_dir = root / "fs_b"
            bak_dir.mkdir()
            dst_dir.mkdir()
            bak_file = bak_dir / "maya_bin"
            dst_file = dst_dir / "maya"
            bak_file.write_text("#!/bin/sh\necho restored\n", encoding="utf-8")
            orig_sha = linst._sha256_file(bak_file)
            real_replace = os.replace

            def _exdev_cross_dir(src: Any, dst: Any) -> None:
                if Path(src).parent != Path(dst).parent:
                    raise OSError(errno.EXDEV, "Invalid cross-device link")
                real_replace(src, dst)

            with mock.patch.object(linst.os, "replace", side_effect=_exdev_cross_dir):
                linst._restore_file_from_backup(bak_file, dst_file, orig_sha)
            self.assertEqual(linst._sha256_file(dst_file), orig_sha)
            self.assertTrue(bak_file.is_file(), "backup MUST remain intact until verification completes")

            # A30: Base schema-2 install migration requires exact prior distribution digest (NEVER claiming edited files by header comment)!
            pref = root / "pref_s2"
            bin_dir = root / "bin_s2"
            desk_dir = root / "desk_s2"
            (pref / "app" / "maya_app").mkdir(parents=True)
            shipped_init_text = '# SPDX-License-Identifier: MIT\n__version__ = "2.0.0"\n'
            (pref / "app" / "maya_app" / "__init__.py").write_text(shipped_init_text, encoding="utf-8")
            shutil.copy2(REPO_ROOT / "packaging" / "linux" / "install.py", pref / "uninstall.py")
            bin_dir.mkdir()
            desk_dir.mkdir()
            (pref / "install_manifest.json").write_text(
                json.dumps(
                    {
                        "schema": 2,
                        "version": "2.0.0",
                        "prefix": str(pref),
                        "data_dir": str(pref),
                        "maya_bin": str(bin_dir / "maya"),
                        "owned_files": ["app/maya_app/__init__.py", "uninstall.py"],
                    }
                ),
                encoding="utf-8",
            )
            payload = root / "payload_s2"
            (payload / "app" / "maya_app").mkdir(parents=True)
            (payload / "app" / "maya_app" / "__init__.py").write_text(shipped_init_text, encoding="utf-8")
            # First add an unknown user-authored file colliding with payload -> MUST refuse with side-by-side guidance!
            (payload / "app" / "maya_app" / "custom.py").write_text("# SPDX-License-Identifier: MIT\n", encoding="utf-8")
            (pref / "app" / "maya_app" / "custom.py").write_text("user secret notes without maya marker\n", encoding="utf-8")
            with self.assertRaises(RuntimeError) as ctx:
                linst.install_maya_linux(payload_dir=payload, prefix=pref, bin_dir=bin_dir, desktop_dir=desk_dir, probe_binary=False)
            self.assertIn("side-by-side", str(ctx.exception))

            # Remove unknown custom file -> verified matching schema-2 install migrates cleanly to schema 4!
            (pref / "app" / "maya_app" / "custom.py").unlink()
            res_mig = linst.install_maya_linux(payload_dir=payload, prefix=pref, bin_dir=bin_dir, desktop_dir=desk_dir, probe_binary=False)
            self.assertEqual(res_mig["schema"], 4)
            self.assertIn("owned_file_hashes", res_mig)

            # A31: Uninstall with unverified purge data_dir MUST fail UP FRONT BEFORE deleting files or install_manifest.json!
            mpath = pref / "install_manifest.json"
            mdoc = json.loads(mpath.read_text(encoding="utf-8"))
            mdoc["data_dir"] = str(root / "unrelated_outside_dir")
            mpath.write_text(json.dumps(mdoc), encoding="utf-8")
            with self.assertRaises(RuntimeError):
                linst.uninstall_maya_linux(prefix=pref, purge_user_data=True)
            self.assertTrue(mpath.is_file(), "install_manifest.json MUST survive failed purge pre-validation for retry")
            self.assertTrue((pref / "app" / "maya_app" / "__init__.py").is_file(), "installed files MUST survive failed pre-validation")

    # ------------------------------------------------------------------
    # A05: RFC 8032 vectors on host + pure fallback, single 0700 temp copy, unconditional prod auth, exit-0 E2E
    # ------------------------------------------------------------------

    @unittest.skipIf(os.name == "nt", "Linux installer script runs on POSIX")
    def test_a05_linux_installer_rfc8032_both_backends_single_copy_and_e2e_exit0(self) -> None:
        build_sh = REPO_ROOT / "packaging" / "linux" / "build-installer.sh"
        src = build_sh.read_text(encoding="utf-8")
        self.assertIn('SELF_COPY="$WORK_TMP/installer.self"', src)
        self.assertIn('chmod 400 "$SELF_COPY"', src)
        self.assertIn('if [ "$BUILD_ALLOW_DEV" = "0" ] && [ "$ED25519_SIG_VERIFIED" -ne 1 ]; then', src)
        self.assertIn('tail -n +"$ARCHIVE_LINE" "$SELF_COPY"', src)

        # Extract embedded _verify_pure function from build-installer.sh and verify ALL 3 RFC 8032 Sec 7.1 test vectors!
        start_tok = "def _verify_pure("
        end_tok = "def _verify_one("
        i0 = src.index(start_tok)
        i1 = src.index(end_tok)
        verify_pure_src = src[i0:i1]

        rfc8032_vectors = [
            (
                bytes.fromhex("d75a980182b10ab7d54bfed3c964073a0ee172f3daa62325af021a68f707511a"),
                b"",
                bytes.fromhex(
                    "e5564300c360ac729086e2cc806e828a84877f1eb8e5d974d873e06522490155"
                    "5fb8821590a33bacc61e39701cf9b46bd25bf5f0595bbe24655141438e7a100b"
                ),
            ),
            (
                bytes.fromhex("3d4017c3e843895a92b70aa74d1b7ebc9c982ccf2ec4968cc0cd55f12af4660c"),
                bytes.fromhex("72"),
                bytes.fromhex(
                    "92a009a9f0d4cab8720e820b5f642540a2b27b5416503f8fb3762223ebdb69da"
                    "085ac1e43e15996e458f3613d0f11d8c387b2eaeb4302aeeb00d291612bb0c00"
                ),
            ),
            (
                bytes.fromhex("fc51cd8e6218a1a38da47ed00230f0580816ed13ba3303ac5deb911548908025"),
                bytes.fromhex("af82"),
                bytes.fromhex(
                    "6291d657deec24024827e69c3abe01a30ce548a284743a445e3680d7db5ac3ac"
                    "18ff9b538d16f290ae67f760984dc6594a7c15e9716ed28dc027beceea1ec40a"
                ),
            ),
        ]
        vec_json = json.dumps([(p.hex(), m.hex(), s.hex()) for p, m, s in rfc8032_vectors])
        check_script = (
            "import hashlib, json, sys\n"
            + verify_pure_src
            + "\nfor ph, mh, sh in json.loads(sys.argv[1]):\n"
            "    p, m, s = bytes.fromhex(ph), bytes.fromhex(mh), bytes.fromhex(sh)\n"
            "    assert _verify_pure(p, m, s)\n"
            "    assert not _verify_pure(p, m, bytes([s[0] ^ 1]) + s[1:])\n"
        )
        vp_res = subprocess.run(
            [sys.executable, "-c", check_script, vec_json],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(vp_res.returncode, 0, vp_res.stderr + vp_res.stdout)
        for pub, msg, sig in rfc8032_vectors:
            bad_sig = bytes([sig[0] ^ 1]) + sig[1:]
            # Verify host cryptography agrees on the exact same vectors (returns None on ok, raises SignatureError on bad sig)
            if crypto.HAS_CRYPTOGRAPHY:
                crypto.verify_ed25519(pub, msg, sig, force_pure_python=False)
                with self.assertRaises(crypto.SignatureError):
                    crypto.verify_ed25519(pub, msg, bad_sig, force_pure_python=False)

        # Full end-to-end exit-0 install using BOTH host cryptography AND pure-Python fallback (MAYA_ED25519_FORCE_PURE=1)!
        with tempfile.TemporaryDirectory(prefix="maya-a05-") as td:
            root = Path(td)
            seed, pub = crypto.generate_ed25519_keypair(force_pure_python=True)
            fix = _make_signed_v2_bundle(root, version="2.0.0", modules=ri.IN_SCOPE_MODELS, packs=(), priv_key=seed, pub_key=pub)
            installer = root / "maya-test-installer.sh"
            res = subprocess.run(
                [
                    "bash",
                    str(build_sh),
                    "--signed-bundle", str(fix["bundle_zip"]),
                    "--out", str(installer),
                    "--allow-dev-unsigned",
                    "--test-pubkey-hex", pub.hex(),
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(res.returncode, 0, res.stderr + res.stdout)
            sig_bytes = crypto.sign_ed25519(seed, installer.read_bytes(), force_pure_python=True)
            Path(str(installer) + ".sig").write_bytes(sig_bytes)

            for tag, force_pure in (("host", "0"), ("pure", "1")):
                pref = root / f"inst_{tag}"
                env = dict(os.environ)
                env["MAYA_ED25519_FORCE_PURE"] = force_pure
                r = subprocess.run(
                    [
                        "bash",
                        str(installer),
                        "--require-auth",
                        "--headless",
                        "--prefix", str(pref),
                        "--bin-dir", str(pref / "bin"),
                        "--desktop-dir", str(pref / "desk"),
                        "--data-dir", str(pref / "data"),
                        "--no-probe",
                    ],
                    env=env,
                    capture_output=True,
                    text=True,
                    check=False,
                )
                self.assertEqual(r.returncode, 0, f"{tag} failed: {r.stderr}\n{r.stdout}")
                self.assertIn("Verified detached Ed25519 signature", r.stdout + r.stderr)
                self.assertTrue((pref / "install_manifest.json").is_file())
                self.assertTrue((pref / "data" / "active_release.json").is_file())

    # ------------------------------------------------------------------
    # A06: Post-replace parent-dir fsync failure rolls back active_release.json & never swallows EACCES/EBADF
    # ------------------------------------------------------------------

    def test_a06_post_replace_fsync_failure_rolls_back_active_release(self) -> None:
        with tempfile.TemporaryDirectory(prefix="maya-a06-") as td:
            root = Path(td)
            # 1. _fsync_dir MUST NOT silently swallow EACCES or EBADF!
            with mock.patch("maya_app.install.manager.os.fsync", side_effect=OSError(errno.EACCES, "denied")):
                with self.assertRaises(OSError):
                    inst_mgr._fsync_dir(root)
            with mock.patch("maya_app.install.manager.os.fsync", side_effect=OSError(errno.EBADF, "bad fd")):
                with self.assertRaises(OSError):
                    inst_mgr._fsync_dir(root)

            # 2. Install v1 cleanly, then fail parent-dir fsync AFTER os.replace of active_release.json on v2 ->
            #    active_release.json MUST roll back to v1 cleanly!
            seed, pub = crypto.generate_ed25519_keypair(force_pure_python=True)
            fix1 = _make_signed_v2_bundle(root, version="2.0.0", modules=ri.IN_SCOPE_MODELS, packs=("cuda13",), priv_key=seed, pub_key=pub)
            fix2 = _make_signed_v2_bundle(root, version="2.0.1", modules=ri.IN_SCOPE_MODELS, packs=("cuda13",), priv_key=seed, pub_key=pub)
            data_dir = root / "data"
            mgr = inst_mgr.InstallManager(data_dir, public_key=pub, production=True, expected_platform=fix1["platform"])
            mgr.install_from_bundle(fix1["bundle_zip"], public_key=pub, probe_binary=False)
            v1_bytes = mgr.active_release_path.read_bytes()

            real_fsync_dir = inst_mgr._fsync_dir
            calls = {"n": 0}

            def _fail_on_active_release_dir(p: Path) -> None:
                if Path(p).resolve() == data_dir.resolve() and mgr.active_release_path.is_file():
                    if mgr.active_release_path.read_bytes() != v1_bytes and calls["n"] == 0:
                        calls["n"] += 1
                        raise OSError(errno.EIO, "injected post-replace dir fsync failure")
                return real_fsync_dir(p)

            with mock.patch.object(inst_mgr, "_fsync_dir", side_effect=_fail_on_active_release_dir):
                with self.assertRaises(OSError):
                    mgr.install_from_bundle(fix2["bundle_zip"], public_key=pub, probe_binary=False)
            self.assertEqual(calls["n"], 1)
            self.assertEqual(mgr.active_release_path.read_bytes(), v1_bytes, "active_release.json MUST roll back to v1 after post-replace fsync failure")

    # ------------------------------------------------------------------
    # A07: ABSENT sentinel protects first creation + cancellation honoured inside lock before first write
    # ------------------------------------------------------------------

    def test_a07_absent_sentinel_and_locked_cancellation(self) -> None:
        with tempfile.TemporaryDirectory(prefix="maya-a07-") as td:
            root = Path(td)
            data_dir = root / "data"
            data_dir.mkdir()
            mdir = root / "m_qwen"
            gpath = _make_minimal_gguf(mdir / "qwen4.gguf", arch="qwen3moe")
            mgr = inst_mgr.InstallManager(data_dir, production=False)
            staged = mgr.import_model_dir(mdir, model_id="qwen4moe", commit=False)

            cfg_path = root / "configs" / "maya-qwen4moe.json"
            sel_path = root / "config" / "selected_model.json"
            cfg_doc = {"schema": 2, "model_id": "qwen4moe", "model_path": str(gpath), "backend": "auto"}
            sel_doc = {"model_id": "qwen4moe", "config_file": cfg_path.name}

            staged_commit = {
                "library_entry": staged,
                "config_path": cfg_path,
                "config_doc": cfg_doc,
                "selection_path": sel_path,
                "selection_doc": sel_doc,
                "expected_config_sha": inst_mgr.ABSENT,
                "expected_library_entry_sha": inst_mgr.ABSENT,
                "expected_selection_sha": inst_mgr.ABSENT,
            }
            # Case 1: Concurrent writer creates cfg_path before commit -> ABSENT sentinel MUST reject!
            cfg_path.parent.mkdir(parents=True, exist_ok=True)
            cfg_path.write_text('{"concurrent": true}\n', encoding="utf-8")
            with self.assertRaises(inst_mgr.InstallError):
                mgr.commit_staged_bootstrap_state(staged_commit)
            self.assertEqual(cfg_path.read_text(encoding="utf-8"), '{"concurrent": true}\n')
            self.assertFalse(sel_path.exists())

            # Case 2: Cancel before locked commit -> ZERO writes!
            cfg_path.unlink()
            cc = downloader.DownloadCancelController()
            cc.cancel()
            mgr_c = inst_mgr.InstallManager(data_dir, production=False, cancel_controller=cc)
            with self.assertRaises(downloader.DownloadCancelledError):
                mgr_c.commit_staged_bootstrap_state(staged_commit)
            self.assertFalse(cfg_path.exists())
            self.assertFalse(sel_path.exists())

    # ------------------------------------------------------------------
    # A08: Concurrent sibling module update rebases without dropping sibling
    # ------------------------------------------------------------------

    def test_a08_concurrent_sibling_update_rebases_cleanly(self) -> None:
        with tempfile.TemporaryDirectory(prefix="maya-a08-") as td:
            root = Path(td)
            seed, pub = crypto.generate_ed25519_keypair(force_pure_python=True)
            fix = _make_signed_v2_bundle(
                root,
                version="2.0.0",
                modules=ri.IN_SCOPE_MODELS,
                packs=("cuda13",),
                priv_key=seed,
                pub_key=pub,
            )
            data_dir = root / "data"
            # Seed initial release with qwen4moe via install_release_set (non-production modular subset),
            # then simulate concurrent sibling update adding ik2!
            mgr = inst_mgr.InstallManager(data_dir, public_key=pub, production=False, expected_platform=fix["platform"])
            art_dir = fix["artifacts_dir"]
            injected_sibling = {"done": False}

            def _plain_dl(entry: Mapping[str, Any], *, dest_path: Path, **_kw: Any) -> downloader.DownloadResult:
                src = art_dir / str(entry["filename"])
                dest_path.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src, dest_path)
                return downloader.DownloadResult(
                    dest_path=dest_path,
                    url=str(entry.get("url", "")),
                    sha256=crypto.sha256_file(dest_path),
                    size_bytes=dest_path.stat().st_size,
                    resumed_from=0,
                    attempts=1,
                    mirrors_tried=(str(entry.get("url", "")),),
                )

            with (
                mock.patch.object(mgr, "verify_official_repo_discovery", return_value={"repo_id": repo_identity.PUBLIC_REPO_ID}),
                mock.patch.object(mgr, "_download_signed_artifact", side_effect=_plain_dl),
            ):
                mgr.install_release_set(
                    fix["index_doc"],
                    public_key=pub,
                    version="2.0.0",
                    packs=("cuda13",),
                    modules=("qwen4moe",),
                    probe_binary=False,
                )

            def _local_dl(entry: Mapping[str, Any], *, dest_path: Path, **_kw: Any) -> downloader.DownloadResult:
                res_dl = _plain_dl(entry, dest_path=dest_path)
                # While installing hy4, simulate a concurrent sibling install adding ik2!
                if "hy4" in str(entry["filename"]) and not injected_sibling["done"]:
                    injected_sibling["done"] = True
                    mgr2 = inst_mgr.InstallManager(data_dir, public_key=pub, production=False, expected_platform=fix["platform"])
                    with (
                        mock.patch.object(mgr2, "verify_official_repo_discovery", return_value={"repo_id": repo_identity.PUBLIC_REPO_ID}),
                        mock.patch.object(mgr2, "_download_signed_artifact", side_effect=_plain_dl),
                    ):
                        mgr2.install_release_set(
                            fix["index_doc"],
                            public_key=pub,
                            version="2.0.0",
                            packs=None,
                            modules=("ik2",),
                            probe_binary=False,
                        )
                return res_dl

            with (
                mock.patch.object(mgr, "verify_official_repo_discovery", return_value={"repo_id": repo_identity.PUBLIC_REPO_ID}),
                mock.patch.object(mgr, "_download_signed_artifact", side_effect=_local_dl),
            ):
                rres = mgr.install_release_set(
                    fix["index_doc"],
                    modules=("hy4",),
                    probe_binary=False,
                    run_native_module_check=False,
                )
            self.assertTrue(injected_sibling["done"])
            self.assertEqual(set(rres.modules), {"qwen4moe", "ik2", "hy4"})
            self.assertEqual(set(rres.packs), {"cuda13"})

    # ------------------------------------------------------------------
    # A09 + A10: Unified AdmissionGate + real CLI lazy first-start + switch target INFO
    # ------------------------------------------------------------------

    def test_a09_a10_admission_gate_lazy_first_start_and_switch_target_info(self) -> None:
        # A09: AdmissionGate freeze & try_admit are atomic under one guard
        gate = supervisor.AdmissionGate()
        self.assertTrue(gate.try_admit())
        gate.freeze()
        self.assertFalse(gate.try_admit())
        self.assertFalse(gate.wait_drained(0.03))
        gate.release()
        self.assertTrue(gate.wait_drained(0.5))
        gate.unfreeze()
        self.assertTrue(gate.try_admit())
        gate.release()

        # A10: Real CLI lazy first-start with fresh tokenizer + switch passing NEW engine's INFO (not previous!)
        with tempfile.TemporaryDirectory(prefix="maya-a10-") as td:
            root = Path(td)
            p = maya_paths.resolve_paths(data_dir=root / "data")
            p.ensure_dirs()
            m1 = _make_minimal_gguf(root / "m1.gguf", arch="qwen3moe")
            m2 = root / "m2.gguf"
            from maya_app.tok import write_gguf_metadata
            m2.write_bytes(
                write_gguf_metadata(
                    {
                        "general.architecture": "inkling2",
                        "inkling2.block_count": 24,
                        "inkling2.embedding_length": 2304,
                        "inkling2.loop_count": 3,
                    }
                )
            )
            core_bin = _make_script_binary(root / "maya-core")
            c2 = p.managed_configs_dir / "maya-ik2.json"
            config_store.save_config(c2, {"model_id": "ik2", "model_path": str(m2), "backend": "auto"})

            seen_infos: List[Dict[str, Any]] = []

            class _FakeEng:
                def __init__(self, model_id: str, eos: int) -> None:
                    self._model_id = model_id
                    self._eos = eos
                    self.is_running = False
                    self.info: Dict[str, Any] = {}
                    self.handshake: Optional[engine_process.ReadyHandshake] = None
                    self.max_context = 4096
                    self.parallel = 1
                    self._proc = None
                def start(self) -> engine_process.ReadyHandshake:
                    self.is_running = True
                    self.info = {"model": self._model_id, "eos": str(self._eos)}
                    self.handshake = engine_process.ReadyHandshake(max_context=4096, info=dict(self.info))
                    return self.handshake
                def close(self) -> None:
                    self.is_running = False
                def health(self) -> Dict[str, Any]:
                    return {"running": self.is_running, "status": "ok" if self.is_running else "stopped", "max_context": 4096, "parallel": 1, "active_slots": 0}
                def generate(self, req: engine_process.GenerationRequest, **_kw: Any) -> Any:
                    ev_done = engine_process.EngineEvent(kind="done", done=engine_process.DoneStats(generated=1, prompt_tokens=len(req.prompt_ids), finish="stop"))
                    ev_tok = engine_process.EngineEvent(kind="tok", token_id=5)
                    class _H:
                        rid = 1
                        slot_id = 0
                        finished = threading.Event()
                        def iter_events(self, **_k: Any):
                            yield ev_tok
                            yield ev_done
                            self.finished.set()
                        def stop(self) -> None:
                            self.finished.set()
                    return _H()

            def _fake_create_eng(spec: cli.LaunchSpec, **_kw: Any) -> Any:
                return _FakeEng(spec.model_id, 111 if spec.model_id == "qwen4moe" else 222)

            def _fake_load_tok(_mp: Any, *, eos_ids: Sequence[int] = (), **_kw: Any) -> serve.SimpleTokenizer:
                seen_infos.append({"eos": list(eos_ids)})
                return serve.SimpleTokenizer(vocab={5: "hello"}, eos_ids=tuple(eos_ids) or (2,))

            with (
                mock.patch.object(cli, "create_engine_from_launch_spec", side_effect=_fake_create_eng),
                mock.patch.object(cli, "_load_tokenizer_for_model", side_effect=_fake_load_tok),
            ):
                srv, eng, _hs, _spec = cli.create_unified_runtime_server(
                    core_path=core_bin,
                    opts={"model": "qwen4moe", "model_path": str(m1)},
                    paths=p,
                    host="127.0.0.1",
                    port=0,
                    lazy_load=True,
                    enable_web_ui=False,
                    production=False,
                )
                host, port = srv.start_background()
                base = f"http://{host}:{port}"
                try:
                    hdrs = _create_control_headers(base)
                    # Real lazy first request MUST succeed (200) even though tokenizer_loader builds a fresh SimpleTokenizer!
                    st, body, _ = _http_req(
                        f"{base}/v1/chat/completions",
                        method="POST",
                        body={"model": "qwen4moe", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 4},
                        headers=hdrs,
                    )
                    self.assertEqual(st, 200, body)
                    self.assertEqual(seen_infos[-1]["eos"], [111])

                    # Switch to ik2 -> tokenizer_loader MUST receive ik2's eos=[222], NEVER qwen4moe's [111]!
                    st_sw, body_sw, _ = _http_req(
                        f"{base}/api/models/switch",
                        method="POST",
                        body={"file": "maya-ik2.json"},
                        headers=hdrs,
                    )
                    self.assertEqual(st_sw, 200, body_sw)
                    self.assertEqual(seen_infos[-1]["eos"], [222])
                    self.assertIn(222, srv.tokenizer.eos_ids)
                    self.assertNotIn(111, srv.tokenizer.eos_ids)
                finally:
                    srv.stop()

    # ------------------------------------------------------------------
    # A11: Job-aware reserve_bytes, no self-pruning, deferred handle.stop(), zero leaks
    # ------------------------------------------------------------------

    def test_a11_resumable_stream_job_aware_reserve_and_zero_leaks(self) -> None:
        reg = http_server._ResumableStreamRegistry(
            max_jobs=4,
            max_live_jobs=4,
            max_total_bytes=4096,
            max_job_bytes=2048,
            ttl_s=60.0,
            max_live_ttl_s=60.0,
        )
        stop_lock_free = {"ok": False, "called": False}

        class _CheckHandle:
            def stop(self) -> None:
                stop_lock_free["called"] = True
                # Verify registry lock is NOT held by a concurrent acquire check from another thread!
                acquired_other = {"ok": False}
                def _probe() -> None:
                    if reg._lock.acquire(blocking=False):
                        acquired_other["ok"] = True
                        reg._lock.release()
                t = threading.Thread(target=_probe)
                t.start()
                t.join(timeout=1.0)
                stop_lock_free["ok"] = acquired_other["ok"]

        job = reg.create(owner_id="u1")
        job.attach_handle(_CheckHandle())  # type: ignore[arg-type]
        # Deterministically simulate live TTL elapsing BEFORE the background timer fires (exact A11 race!)
        job.created_at -= 120.0
        ok_app = job.append({"choices": [{"delta": {"content": "late"}}]})
        self.assertFalse(ok_app)
        self.assertTrue(stop_lock_free["called"])
        self.assertTrue(stop_lock_free["ok"], "handle.stop() MUST run strictly AFTER outermost unlock")
        self.assertEqual(reg.total_reserved_bytes, 0, "expired detached job MUST leave 0 leaked bytes")
        # Direct reserve_bytes for detached job MUST reject before charging!
        self.assertFalse(reg.reserve_bytes(100, owner_job=job))
        self.assertEqual(reg.total_reserved_bytes, 0)

        # Retrieval (get) MUST NOT evict unrelated non-expired finished jobs!
        reg2 = http_server._ResumableStreamRegistry(max_jobs=4, max_total_bytes=4096, ttl_s=60.0, max_live_ttl_s=60.0)
        j1 = reg2.create(owner_id="u1")
        j1.append("hello")
        j1.finish()
        j2 = reg2.create(owner_id="u1")
        j2.append("world")
        j2.finish()
        self.assertIs(reg2.get(j1.job_id, owner_id="u1"), j1)
        self.assertIs(reg2.get(j2.job_id, owner_id="u1"), j2)
        reg2.cancel_all()

    # ------------------------------------------------------------------
    # A12 + A22: Strict port conflict on reuse + requested model reuse + exact quant selection
    # ------------------------------------------------------------------

    def test_a12_a22_strict_port_reuse_model_mismatch_and_exact_quant(self) -> None:
        with tempfile.TemporaryDirectory(prefix="maya-a12-a22-") as td:
            root = Path(td)
            p = maya_paths.resolve_paths(data_dir=root / "data")
            p.ensure_dirs()
            inst_tok = "tok-a12-secret"

            class _RunningEng:
                is_running = True
                max_context = 4096
                parallel = 1
                info = {"model": "qwen4moe"}
                def health(self) -> Dict[str, Any]:
                    return {"running": True, "status": "ok", "max_context": 4096, "parallel": 1, "active_slots": 0}
                def close(self) -> None:
                    pass

            srv = http_server.create_server(
                _RunningEng(),  # type: ignore[arg-type]
                host="127.0.0.1",
                port=0,
                model_id="qwen4moe",
                instance_token=inst_tok,
                release_key="rel-v2-test",
                enable_web_ui=True,
                lazy_load=False,
            )
            host, bound_port = srv.start_background()
            try:
                lock = launch.InstanceLock(p)
                lock.token = inst_tok
                lock.write_state(host=host, port=bound_port, version="2.0.0", release_key="rel-v2-test", pid=os.getpid())
                other_port = bound_port + 1 if bound_port < 65000 else bound_port - 1

                # A12: Strict port mismatch MUST return conflict error in BOTH dry_run AND live reuse!
                out_dry = launch.run_launch(paths=p, port=other_port, strict_port=True, dry_run=True, open_browser=False, production=False)
                self.assertFalse(out_dry.ok)
                self.assertIn("strict port conflict", out_dry.error)

                out_live = launch.run_launch(paths=p, port=other_port, strict_port=True, dry_run=False, open_browser=False, production=False)
                self.assertFalse(out_live.ok)
                self.assertIn("strict port conflict", out_live.error)

                # A22: Requesting a DIFFERENT model against running instance MUST fail instead of reusing silently!
                out_diff_m = launch.run_launch(paths=p, port=bound_port, model_id="ik2", dry_run=True, open_browser=False, production=False)
                self.assertFalse(out_diff_m.ok)
                self.assertIn("does not match requested model", out_diff_m.error)

                # Exact matching model + port reuses cleanly
                out_match = launch.run_launch(paths=p, port=bound_port, strict_port=True, model_id="qwen4moe", dry_run=True, open_browser=False, production=False)
                self.assertTrue(out_match.ok, out_match.error)
                self.assertTrue(out_match.reused_existing)
            finally:
                srv.stop()

            # A22: Exact quant boundary matching (Maya-S MUST NOT match Maya-S-8GB!)
            files = [
                {"path": "nemochonk-Maya-S-8GB.gguf"},
                {"path": "nemochonk-Maya-S.gguf"},
            ]
            chosen = bootstrap.BootstrapRunner._select_weight_path_for_quant(
                {"path": "/models", "gguf_files": files}, quant_id="Maya-S"
            )
            self.assertTrue(chosen.endswith("nemochonk-Maya-S.gguf"), chosen)
            with self.assertRaises(inst_mgr.InstallError):
                bootstrap.BootstrapRunner._select_weight_path_for_quant(
                    {"path": "/models", "gguf_files": [{"path": "nemochonk-Maya-S-8GB.gguf"}]}, quant_id="Maya-S"
                )

    # ------------------------------------------------------------------
    # A13 + A14: Bounded FITQ header read (no read_bytes on big file) + no sibling guessing
    # ------------------------------------------------------------------

    def test_a13_a14_fitq_bounded_header_and_no_sibling_guessing(self) -> None:
        with tempfile.TemporaryDirectory(prefix="maya-a13-a14-") as td:
            root = Path(td)
            # A14: 16 MiB binary native-compatible FITQ 1.0 file MUST only read a tiny header slice, NEVER full file!
            big = root / "big_model.fitq"
            payload_len = 16 * 1024 * 1024
            tsha = {"w": "a" * 64}
            tensors = {
                "w": {
                    "dtype": "F16",
                    "kind": "exact",
                    "layer": -1,
                    "parts": {"data": [0, payload_len]},
                    "role": "exact_misc",
                    "shape": [payload_len // 2],
                }
            }
            w_in = json.dumps({"tensor_sha256": tsha, "tensors": tensors}, separators=(",", ":"), sort_keys=True)
            doc = {
                "format": "FITQ",
                "meta": {
                    "model": {"architecture": "qwen4moe"},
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
            hdr_json = raw_signed + (b" " * pad)
            with big.open("wb") as fh:
                fh.write(b"FITQ" + struct.pack("<IQ", 1, len(hdr_json)) + hdr_json)
                fh.seek(16 + len(hdr_json) + payload_len - 1)
                fh.write(b"\x00")

            bytes_read = {"n": 0}
            real_open = Path.open

            def _counting_open(self_p: Path, mode: str = "r", *args: Any, **kwargs: Any) -> Any:
                fh = real_open(self_p, mode, *args, **kwargs)
                if self_p == big and "b" in mode:
                    orig_read = fh.read
                    def _wrapped_read(n: int = -1) -> bytes:
                        data = orig_read(n)
                        bytes_read["n"] += len(data)
                        return data
                    fh.read = _wrapped_read  # type: ignore[method-assign]
                return fh

            with mock.patch.object(Path, "open", _counting_open):
                meta = registry.inspect_fitq_identity(big)
            self.assertIsNotNone(meta)
            self.assertLess(bytes_read["n"], 65536, f"expected bounded header read, got {bytes_read['n']} bytes")

            # A13: Unrelated sibling *.fitq.json MUST NOT be borrowed for target.fitq!
            sib_dir = root / "sib"
            sib_dir.mkdir()
            (sib_dir / "other.fitq.json").write_text(json.dumps({"model_id": "qwen4moe", "architecture": "qwen4moe"}), encoding="utf-8")
            target = sib_dir / "mystery.fitq"
            target.write_bytes(b"NOTFITQ_RANDOM_BYTES_1234567890")
            self.assertIsNone(registry.inspect_fitq_identity(target))
            with self.assertRaises(registry.RegistryError):
                registry.validate_model_variant(model_id="qwen4moe", metadata=None, file_path=target, require_positive_evidence=True)

            # A13: Safetensors without payload __metadata__ or index.json MUST NOT inherit unrelated folder config.json!
            st_dir = root / "st_mod"
            st_dir.mkdir()
            (st_dir / "config.json").write_text(json.dumps({"model_type": "deepseek_v3"}), encoding="utf-8")
            st_hdr = json.dumps({"w": {"dtype": "F16", "shape": [1], "data_offsets": [0, 2]}}).encode("utf-8")
            st_file = st_dir / "model.safetensors"
            st_file.write_bytes(struct.pack("<Q", len(st_hdr)) + st_hdr + b"\x00\x00")
            fmt_kind0, st_meta0 = registry.inspect_model_file_identity(st_file)
            self.assertEqual(fmt_kind0, "safetensors")
            self.assertIsNone(st_meta0, "safetensors without __metadata__ or index.json must NOT borrow folder config.json")
            # Adding explicit model.safetensors.index.json binding weight 'w' -> model.safetensors supplies positive identity!
            (st_dir / "model.safetensors.index.json").write_text(
                json.dumps({"weight_map": {"w": "model.safetensors"}}), encoding="utf-8"
            )
            fmt_kind, st_meta = registry.inspect_model_file_identity(st_file)
            self.assertEqual(fmt_kind, "safetensors")
            self.assertIsNotNone(st_meta)
            assert st_meta is not None
            self.assertEqual(st_meta["format"], "exl3")
            self.assertEqual(st_meta["architecture"], "deepseek_v3")
            # Unknown extensions fail closed!
            unk = root / "mystery.bin"
            unk.write_bytes(b"random")
            self.assertEqual(registry.inspect_model_file_identity(unk), ("unsupported", None))

    # ------------------------------------------------------------------
    # A17: Combined maya setup --offline + --model-dir applies both & requires explicit --cpu
    # ------------------------------------------------------------------

    def test_a17_combined_setup_and_explicit_cpu_opt_in(self) -> None:
        with tempfile.TemporaryDirectory(prefix="maya-a17-") as td:
            root = Path(td)
            seed, pub = crypto.generate_ed25519_keypair(force_pure_python=True)
            fix = _make_signed_v2_bundle(root, version="2.0.0", modules=ri.IN_SCOPE_MODELS, packs=("cuda13",), priv_key=seed, pub_key=pub)
            mdir = root / "local_model"
            _make_minimal_gguf(mdir / "qwen4.gguf", arch="qwen3moe")
            data_dir = root / "data"

            # --backend cpu without --cpu MUST fail closed!
            rc_nocpu = cli.main(
                ["setup", "--offline", str(fix["bundle_zip"]), "--model-dir", str(mdir), "--model", "qwen4moe", "--backend", "cpu", "--data-dir", str(data_dir), "--public-key", pub.hex(), "--no-probe"]
            )
            self.assertEqual(rc_nocpu, 2)

            # Combined --offline + --model-dir MUST install bundle AND publish managed config + selected_model.json with backend="auto"!
            rc_ok = cli.main(
                ["setup", "--offline", str(fix["bundle_zip"]), "--model-dir", str(mdir), "--model", "qwen4moe", "--data-dir", str(data_dir), "--public-key", pub.hex(), "--no-probe"]
            )
            self.assertEqual(rc_ok, 0)
            p = maya_paths.resolve_paths(data_dir=data_dir)
            self.assertTrue((data_dir / "active_release.json").is_file())
            self.assertTrue((p.config_dir / "selected_model.json").is_file())
            sel_doc = json.loads((p.config_dir / "selected_model.json").read_text(encoding="utf-8"))
            self.assertEqual(sel_doc["model_id"], "qwen4moe")
            cfg_file = Path(sel_doc["config_file"])
            if not cfg_file.is_absolute():
                cfg_file = p.managed_configs_dir / cfg_file
            cfg_res = config_store.read_config(cfg_file)
            self.assertEqual(cfg_res.config["backend"], "cuda")
            self.assertEqual(cfg_res.config["gpus"], [0])

    # ------------------------------------------------------------------
    # A18: Multi-wheel check, signed web asset verification in HTTP server, launcher active-release resolution
    # ------------------------------------------------------------------

    def test_a18_multi_wheel_signed_web_assets_and_launcher_alignment(self) -> None:
        with tempfile.TemporaryDirectory(prefix="maya-a18-") as td:
            root = Path(td)
            # 1. Multi-wheel validation MUST reject a dir with 1 valid wheel + 1 broken wheel!
            app_dir = root / "app_stage"
            _make_valid_wheel(app_dir / "01_good.whl", version="2.0.0")
            bad_whl = app_dir / "02_bad.whl"
            with zipfile.ZipFile(bad_whl, "w") as zf:
                zf.writestr("maya_app/__init__.py", b"bad")
            with self.assertRaises(inst_mgr.InstallError):
                inst_mgr.InstallManager(root / "d_a18", production=True)._validate_installed_app_dir(app_dir, app_ver="2.0.0")

            # 2. HTTP server MUST verify served web assets against signed release hashes and fail ui_ready on tamper!
            web_copy = root / "web_copy"
            shutil.copytree(REPO_ROOT / "maya_app" / "web", web_copy)
            from maya_app.resources import REQUIRED_WEB_RESOURCES
            good_hashes = {rel: crypto.sha256_file(web_copy / rel) for rel in REQUIRED_WEB_RESOURCES}

            class _DummyEng:
                is_running = True
                max_context = 4096
                parallel = 1
                info: Dict[str, Any] = {}
                def health(self) -> Dict[str, Any]:
                    return {"running": True, "status": "ok", "max_context": 4096, "parallel": 1, "active_slots": 0}
                def close(self) -> None:
                    pass

            # Tamper index.html AFTER hashes were signed
            (web_copy / "index.html").write_text("<html>tampered</html>", encoding="utf-8")
            srv = http_server.create_server(
                _DummyEng(),  # type: ignore[arg-type]
                host="127.0.0.1",
                port=0,
                web_dir=web_copy,
                signed_web_hashes=good_hashes,
                enable_web_ui=True,
            )
            try:
                self.assertFalse(srv.ui_ready, "tampered web asset MUST set ui_ready=False")
                self.assertNotIn("index.html", srv.web_asset_inventory)
            finally:
                srv.server_close()

            # 3. launcher.pyw resolves verified active release app dir dynamically!
            seed, pub = crypto.generate_ed25519_keypair(force_pure_python=True)
            fix = _make_signed_v2_bundle(root, version="2.0.0", modules=ri.IN_SCOPE_MODELS, packs=("cuda13",), priv_key=seed, pub_key=pub)
            dd = root / "data_launch"
            mgr = inst_mgr.InstallManager(dd, public_key=pub, production=True, expected_platform=fix["platform"])
            mgr.install_from_bundle(fix["bundle_zip"], public_key=pub, probe_binary=False)
            app_info = inst_mgr.resolve_active_release_app_info(dd, public_key=pub)
            self.assertIsNotNone(app_info)
            assert app_info is not None
            self.assertIsNotNone(app_info["app_parent"])
            self.assertTrue(Path(app_info["app_parent"]).exists())
            self.assertEqual(set(app_info["web_asset_hashes"].keys()), set(REQUIRED_WEB_RESOURCES))

    # ------------------------------------------------------------------
    # A19 + A20 + A21 + A23: Rollback selectors, install_pack full metadata check, allow_cdn=False, probe_binary=True
    # ------------------------------------------------------------------

    def test_a19_a20_a21_a23_manager_hardening(self) -> None:
        # A21: Default allow_cdn=False across repo_identity helpers
        with self.assertRaises(repo_identity.RepoIdentityError):
            repo_identity.validate_official_url("https://objects.githubusercontent.com/github-production-release-asset/foo.zip")
        redir_val = repo_identity.make_official_redirect_validator()
        with self.assertRaises(repo_identity.RepoIdentityError):
            redir_val(
                "https://github.com/mw00/MayaEngine/releases/download/v2.0.0/core.zip",
                "https://objects.githubusercontent.com/github-production-release-asset/foo.zip",
                302,
            )

        # A23: Default probe_binary=True on install_from_bundle (method & module wrapper) and verify_active_release
        self.assertIs(inspect.signature(inst_mgr.InstallManager.install_from_bundle).parameters["probe_binary"].default, True)
        self.assertIs(inspect.signature(inst_mgr.install_from_bundle).parameters["probe_binary"].default, True)
        self.assertIs(inspect.signature(inst_mgr.InstallManager.verify_active_release).parameters["probe_binary"].default, True)

        with tempfile.TemporaryDirectory(prefix="maya-a19-a20-") as td:
            root = Path(td)
            seed, pub = crypto.generate_ed25519_keypair(force_pure_python=True)
            fix1 = _make_signed_v2_bundle(root, version="2.0.0", modules=ri.IN_SCOPE_MODELS, packs=("cuda13",), priv_key=seed, pub_key=pub)
            fix2 = _make_signed_v2_bundle(root, version="2.0.1", modules=ri.IN_SCOPE_MODELS, packs=("cuda13", "hip"), priv_key=seed, pub_key=pub)
            dd = root / "data"
            mgr = inst_mgr.InstallManager(dd, public_key=pub, production=True, expected_platform=fix1["platform"])
            r1 = mgr.install_from_bundle(fix1["bundle_zip"], public_key=pub, probe_binary=False)
            act1 = mgr.get_active_release()
            self.assertIsNotNone(act1)
            assert act1 is not None
            r1_key = str(act1["release_key"])
            r2 = mgr.install_from_bundle(fix2["bundle_zip"], public_key=pub, probe_binary=False)
            self.assertIsNotNone(r2.core)
            assert r2.core is not None
            self.assertEqual(r2.core.version, "2.0.1")

            # A19: Conflicting target_release_key + target_version MUST raise RollbackError!
            with self.assertRaises(inst_mgr.RollbackError):
                mgr.rollback_release(target_release_key=r1_key, target_version="2.0.99", probe_binary=False)

            # A20: install_pack with republished index that changes retained module digest MUST reject cleanly!
            bad_idx = json.loads(json.dumps(fix2["index_doc"]))
            bad_idx.pop("signature", None)
            bad_idx["modules"]["qwen4moe"]["2.0.1"]["sha256"] = "0" * 64
            bad_signed = crypto.sign_index(bad_idx, seed, force_pure_python=True)
            before_active = mgr.active_release_path.read_bytes()
            with self.assertRaises(inst_mgr.InstallError):
                mgr.install_pack(bad_signed, "hip", version="2.0.1", probe_binary=False)
            self.assertEqual(mgr.active_release_path.read_bytes(), before_active)

    # ------------------------------------------------------------------
    # A24 + A25 + A27 + A29: Engine options, context precedence, price sync rollback, nested shards
    # ------------------------------------------------------------------

    def test_a24_a25_a27_a29_controls_context_prices_and_shards(self) -> None:
        with tempfile.TemporaryDirectory(prefix="maya-a24-a29-") as td:
            root = Path(td)
            # A24: Reject unsupported tp, dspark_conf, cache_gb, toggle ablate, ablate_default=auto
            cdir = root / "configs"
            cdir.mkdir()
            gpath = _make_minimal_gguf(root / "qwen4.gguf", arch="qwen3moe")
            cfg_p = cdir / "maya-qwen4moe.json"
            cfg_p.write_text(
                json.dumps({"schema": 2, "model_id": "qwen4moe", "model_path": str(gpath), "backend": "auto", "args": ["--api-key", "super-secret-xyz", "--extra-flag", "1"]}),
                encoding="utf-8",
            )
            ctrl = models_control.ModelsController(active_model_id="qwen4moe", configs_dir=cdir)
            rev = ctrl.list_models()["models"][0]["revision"]
            for bad_k, bad_v in (("tp", 2), ("dspark_conf", 0.5), ("cache_gb", 8.0), ("ablate", "on"), ("ablate_default", "auto")):
                with self.assertRaises(models_control.ModelsControlError):
                    ctrl.update_model_settings({"file": "maya-qwen4moe.json", "settings": {bad_k: bad_v}, "expected_revision": rev, "dry_run": True})
            ok_prev = ctrl.update_model_settings(
                {"file": "maya-qwen4moe.json", "settings": {"ablate_default": "on", "ablate_layer": 4, "ablate_scale": 0.5}, "expected_revision": rev, "dry_run": True}
            )
            cmd_args = ok_prev["command"]["args"]
            self.assertIn("--ablate-default", cmd_args)
            self.assertIn("--extra-flag", cmd_args)
            self.assertNotIn("super-secret-xyz", " ".join(cmd_args))
            self.assertNotIn("--backend", cmd_args, "auto backend MUST NOT be emitted to q4_main.cpp")

            # A27: Post-replace sync error in SavingsTracker rolls back disk so disk & memory stay aligned!
            prices_p = root / "api_prices.json"
            st = web_api.SavingsTracker(prices_path=prices_p)
            st.update_prices({"qwen4moe": {"input_per_m": 1.25}})
            before_disk = prices_p.read_bytes()
            with mock.patch.object(st, "_sync_after_replace_locked", side_effect=OSError(errno.EIO, "post-replace sync failed")):
                with self.assertRaises(OSError):
                    st.update_prices({"qwen4moe": {"input_per_m": 9.99}})
            self.assertEqual(prices_p.read_bytes(), before_disk, "disk MUST be rolled back to match memory")
            reloaded = web_api.SavingsTracker(prices_path=prices_p)
            self.assertEqual(reloaded.savings_snapshot()["prices"]["qwen4moe"]["input_per_m"], 1.25)

            # A29: Nested shard directory persists import_root + shard_group + verified_revisions without double-counting!
            imp_root = root / "imp_nested"
            sub = imp_root / "sub"
            s1 = _make_minimal_gguf(sub / "qwen4-00001-of-00002.gguf", arch="qwen3moe")
            s2 = _make_minimal_gguf(sub / "qwen4-00002-of-00002.gguf", arch="qwen3moe")
            p_obj = maya_paths.resolve_paths(data_dir=root / "data_a29")
            p_obj.ensure_dirs()
            revs = {
                "sub/qwen4-00001-of-00002.gguf": crypto.sha256_file(s1),
                "sub/qwen4-00002-of-00002.gguf": crypto.sha256_file(s2),
            }
            cfg_nested = {
                "model_id": "qwen4moe",
                "model_path": str(s1),
                "import_root": str(imp_root),
                "shards": [str(s1), str(s2)],
                "shard_group": {"prefix": "qwen4", "total": 2},
                "verified_revisions": revs,
            }
            self.assertTrue(launch._reverify_model_shards_on_reuse(cfg_nested, p_obj))
            # Tamper shard 2 -> reverification MUST fail!
            s2.write_bytes(s2.read_bytes() + b"x")
            self.assertFalse(launch._reverify_model_shards_on_reuse(cfg_nested, p_obj))

            # A29: Forward AND reverse Hy4.1 Engram enforce identical 1:1 pairing rules!
            hy_one = root / "hy_one"
            hy_one.mkdir()
            h_only = _make_minimal_gguf(hy_one / "hy4.1-flash-maya-q4-00001-of-00002.gguf", arch="hunyuan")
            e_only = _make_minimal_gguf(hy_one / "hy4.1-flash-engram-00002-of-00002.gguf", arch="hunyuan")
            self.assertEqual(
                models_control.ModelsController._expand_related_model_paths(h_only, strict=True),
                {h_only.resolve(), e_only.resolve()},
            )
            self.assertEqual(
                models_control.ModelsController._expand_related_model_paths(e_only, strict=True),
                {h_only.resolve(), e_only.resolve()},
            )
            # With 2 main shards + 1 engram (not 1:1), strict=True MUST refuse ambiguous/incomplete deletion,
            # while non-strict lookup returns ONLY the requested path without pulling ambiguous siblings (A29)!
            hy_dir = root / "hy_ambig"
            hy_dir.mkdir()
            h1 = _make_minimal_gguf(hy_dir / "hy4.1-flash-maya-q4-00001-of-00002.gguf", arch="hunyuan")
            h1b = _make_minimal_gguf(hy_dir / "hy4.1-flash-maya-q8-00001-of-00002.gguf", arch="hunyuan")
            e1 = _make_minimal_gguf(hy_dir / "hy4.1-flash-engram-00002-of-00002.gguf", arch="hunyuan")
            with self.assertRaises(models_control.ModelsControlError):
                models_control.ModelsController._expand_related_model_paths(h1, strict=True)
            with self.assertRaises(models_control.ModelsControlError):
                models_control.ModelsController._expand_related_model_paths(e1, strict=True)
            self.assertEqual(models_control.ModelsController._expand_related_model_paths(h1, strict=False), {h1.resolve()})
            self.assertEqual(models_control.ModelsController._expand_related_model_paths(e1, strict=False), {e1.resolve()})
            # Malformed shards list member MUST raise under strict=True!
            with self.assertRaises(models_control.ModelsControlError):
                ctrl._expand_config_weight_paths({"model_path": str(h1), "shards": [12345]}, strict=True)

    # ------------------------------------------------------------------
    # A16 + A28 + L1 Shared Tools Reconciliation
    # ------------------------------------------------------------------

    def test_a16_a28_l1_shared_tools_reconciliation(self) -> None:
        with tempfile.TemporaryDirectory(prefix="maya-l1-tools-") as td:
            root = Path(td)
            # A16: Contradictory --binary-version vs --core-bin --version MUST FAIL!
            if os.name != "nt":
                cb_mismatch = _make_script_binary(root / "maya-core-old", version="1.9.9")
                vc_contra = check_version_consistency.check_version_consistency(
                    REPO_ROOT,
                    core_bin=cb_mismatch,
                    binary_version=VERSION,
                    release_gate=False,
                )
                self.assertFalse(vc_contra["passed"])
                self.assertEqual(vc_contra["mode"], "source_only")
                self.assertFalse(vc_contra["release_approved"])
                self.assertTrue(any("contradictory" in f["error"] for f in vc_contra["findings"]))

            # A28 + L1 P1-04: Unsupported package suffix MUST fail closed; split .dist-info MUST fail closed!
            bad_pkg = root / "artifact.tar.gz"
            bad_pkg.write_bytes(b"not a wheel or zip")
            f_bad = check_legacy_retirement._inspect_built_package(REPO_ROOT, bad_pkg, VERSION)
            self.assertTrue(any(f["kind"] == "unsupported_package_format" for f in f_bad))

            split_whl = _make_valid_wheel(root / "split.whl", version=VERSION, extra_dist_info="other-1.0.dist-info")
            f_split = check_legacy_retirement._inspect_built_package(REPO_ROOT, split_whl, VERSION)
            self.assertTrue(any("exactly one .dist-info" in f["text"] for f in f_split))

            # A16: release_mode=True without signed_index/binary MUST fail (always enforces full version gate!)
            good_whl = _make_valid_wheel(root / "good.whl", version=VERSION)
            f_no_idx = check_legacy_retirement.check_hygiene(REPO_ROOT, release_mode=True, built_package=good_whl)
            self.assertTrue(any(f["kind"] == "version_mismatch" for f in f_no_idx))

            # L1 P1-05: inspect_installed_tree allows legitimate maya_app/serve/http_server.py & rejects legacy binary / src/
            inst_tree = root / "installed"
            with zipfile.ZipFile(good_whl, "r") as zf:
                for info in zf.infolist():
                    if info.filename.startswith("maya_app/"):
                        dst = inst_tree / "app" / info.filename
                        dst.parent.mkdir(parents=True, exist_ok=True)
                        dst.write_bytes(zf.read(info.filename))
            it_ok, it_cnt = check_legacy_retirement.inspect_installed_tree(inst_tree, REPO_ROOT, canonical_version=VERSION)
            self.assertEqual(it_ok, [])
            self.assertGreater(it_cnt, 10)
            (inst_tree / "maya-hy4.exe").write_bytes(b"legacy")
            it_bad, _ = check_legacy_retirement.inspect_installed_tree(inst_tree, REPO_ROOT, canonical_version=VERSION)
            self.assertTrue(any(f["kind"] == "installed_tree_legacy_binary" for f in it_bad))

            # L1 P1-03: Leading SPDX HTML comment BEFORE # heading enforced on BOTH markdown validators!
            bad_spdx_pos = "# Heading First\n<!-- SPDX-License-Identifier: Apache-2.0 -->\n"
            errs_p = maya_core_cutover.validate_parity_records_markdown(bad_spdx_pos)
            self.assertTrue(any("first non-empty line" in e for e in errs_p))
            bad_compound = "<!-- SPDX-License-Identifier: Apache-2.0 -->\n<!-- SPDX-License-Identifier: MIT -->\n# H\n"
            errs_c = maya_core_cutover.validate_retirement_checklist_markdown(bad_compound)
            self.assertTrue(any("conflicting" in e for e in errs_c))

            # L1 P0-05: Single-file non-lib input rejected by release_pack!
            txt_pack = root / "not_a_lib.txt"
            txt_pack.write_bytes(b"hello")
            with self.assertRaises(maya_core_release_pack.ReleasePackError):
                maya_core_release_pack._collect_pack_entries("cuda13", txt_pack)

    # ------------------------------------------------------------------
    # A03 + A15 + A26: Chats.js cancellable retry & single resume + Windows script contracts
    # ------------------------------------------------------------------

    def test_a03_a15_a26_chats_js_and_windows_contracts(self) -> None:
        chats_src = (REPO_ROOT / "maya_app" / "web" / "chats.js").read_text(encoding="utf-8")
        self.assertIn("waitCancellable(", chats_src)
        self.assertIn("pendingResumeChats", chats_src)
        self.assertIn("resumeAfterExit", chats_src)
        self.assertIn("queueMicrotask(", chats_src)

        ps_inst = (REPO_ROOT / "packaging" / "windows" / "install-per-user.ps1").read_text(encoding="utf-8")
        ps_uninst = (REPO_ROOT / "packaging" / "windows" / "uninstall.ps1").read_text(encoding="utf-8")
        self.assertIn("PriorShortcutHashes", ps_inst)
        self.assertIn("Test-LegacyOwnedMayaFile", ps_inst)
        self.assertIn("[System.IO.File]::Replace(", ps_inst)
        self.assertIn("PriorOwnsBinPath", ps_inst)
        self.assertIn("Invoke-ActiveReleaseLockedOp", ps_inst)
        # A31: uninstall.ps1 validates PATH & PurgeUserData UP FRONT and deletes install_manifest.json LAST
        idx_path_check = ps_uninst.index("Refusing to modify User PATH")
        idx_purge_check = ps_uninst.index("Refusing to purge unverified data_dir")
        idx_manifest_del = ps_uninst.index("Remove the uninstaller entry point and ownership ledger VERY LAST")
        self.assertLess(idx_path_check, idx_manifest_del)
        self.assertLess(idx_purge_check, idx_manifest_del)


if __name__ == "__main__":
    unittest.main()
