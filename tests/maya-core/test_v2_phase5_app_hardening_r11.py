#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Spec: docs/maya-core/spec/test-runner.md
"""Phase 5A Application Hardening Round 11 regression suite.

Discriminating positive and negative tests closing all 19 Round 10 findings
(6 P0, 10 P1, 3 P2) plus probe_results reporting polish:
  01. P0 N13: No-replace publish for absent top-level files, side-move check for owned files,
              individual verified child retirement + rmdir (never recursive rmtree)
  02. P0 A02: Quarantine dir flush inside rescue handling, zero-copy private link across
              reconciliation, non-suppressed rescue errors & honest surviving_paths
  03. P0 A04: publication_id checked before supersession; reformatted same-ID JSON never
              classified as successor or granted backup cleanup
  04. P0 A13: FITQ exact per-kind required part sets, shape/dtype byte lengths, JSON real
              token agreement (rejecting integer unit 1), and cross-record sign_in validation
  05. P0 A18: All 3 path-taking operands (--data-dir, --core-bin, --bench-export) validated
              in original token order before stripping --data-dir across all entry points
  06. P0 A30: Reversible side-move + exact moved-bytes verify for displaced owned files
              (launchers & retained app files) on both Linux upgrade and rollback
  07. P1 A24: Emit separate native argv tokens (never --backend=hip / -n=4 / --n-predict=4)
              and strict ASCII decimal validation rejecting underscore literals (1_0)
  08. P1 L1 P1-05: Independent distribution runtime inventory (never copying receipt digests),
              separately classifying missing, added, and changed runtime files
  09. P1 L1 P1-08: Strict True for release_evidence_mode & distribution_approved in wrapped
              and bare retirement_gate_results; --data-dir exact agreement in release mode
  10. P1 N10: User-mutable data rules applied before retired binary stem match so
              config/models/maya-ds4.json and models/ds4/maya-ds4.gguf pass while binaries fail
  11. P1 I01: Reader generation lease across B->C, single resolved generation + digest
              agreement in retirement checks, interrupted flat-stage retry & Round-9 migration
  12. P1 N15: Guarded structured JSON errors for standalone versions key-file reads,
              staged index reads, and retirement reference-file reads
  13. P1 N16: Bound 400-digit ints before float() (zero OverflowError) and full per-entry
              isolation in list_models() preserving running status and revision
  14. P1 N19: Whole-bundle verification of every archived member + exact ZIP membership in
              legacy multi-version bundles while preserving stricter production selection
  15. P1 N20: Shared SUPPORTED_KV_VALUES (including k8v4, f32) across saved settings,
              preview, unrelated edits, and launch
  16. P1 N21: Windows distribution branch derives bin/maya.cmd & bin/maya-gui.cmd hashes
              with CRLF + UTF-8 no BOM; genuine prefix passes and tampered .cmd fails
  17. P2 A16 + L1 P2-01: Embedded PINNED_ED25519_PUBKEYS in Linux installer wrapper must
              match selected distribution keys and verified detached signature key
  18. P2 A28: Shared exact .dist-info case handling & METADATA version agreement across
              both ZIP and unpacked-directory wheel validators
  19. P2 N22: _inspect_linux_installer_bounded works cleanly with default root=None
  20. Polish probe_results: Whole-token version matching (rejecting 12.0.0 for 2.0.0) and
              eliminating duplicate legacy module probe in bundle promotion
"""

from __future__ import annotations

import base64
import datetime as dt
import errno
import hashlib
import importlib.util
import json
import os
import shutil
import stat
import struct
import subprocess
import sys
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
from maya_app import config_store, launch, registry
from maya_app.install import crypto, manager as inst_mgr, release_index as ri, repo_identity
from maya_app.resources import (
    REQUIRED_APP_PYTHON_MODULES,
    REQUIRED_LOCALE_FILES,
    REQUIRED_MODEL_MANIFESTS,
    REQUIRED_WEB_RESOURCES,
    validate_app_directory,
    validate_wheel_zip,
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
maya_core_cutover = _r9.maya_core_cutover
maya_core_release_pack = _r9.maya_core_release_pack
_load_linux_install_module = _r9._load_linux_install_module
_load_win_launcher_module = _r9._load_launcher_pyw_module


VERSION = (REPO_ROOT / "VERSION").read_text(encoding="utf-8").strip()


def _make_gguf(path: Path, *, arch: str = "qwen3moe", name: str = "TestModel") -> Path:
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
    buf += b"\x00" * 64
    path.write_bytes(bytes(buf))
    return path


def _make_fitq_v1_raw(
    path: Path,
    *,
    tensors: Mapping[str, Any],
    payload_bytes: bytes,
    arch: str = "qwen4moe",
    name: str = "Qwen4-MoE",
    raw_replacements: Optional[Mapping[str, str]] = None,
) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    tsha: Dict[str, str] = {}
    for tname, rec in sorted(tensors.items()):
        h = hashlib.sha256()
        parts = rec.get("parts") or {}
        for pname in sorted(parts.keys()):
            poff, pnb = parts[pname]
            h.update(payload_bytes[poff : poff + pnb])
        tsha[tname] = h.hexdigest()

    tensors_json = json.dumps(tensors, separators=(",", ":"), sort_keys=True)
    if raw_replacements:
        for old_s, new_s in raw_replacements.items():
            tensors_json = tensors_json.replace(old_s, new_s)
    tsha_json = json.dumps(tsha, separators=(",", ":"), sort_keys=True)
    w_in = f'{{"tensor_sha256":{tsha_json},"tensors":{tensors_json}}}'
    weights_sha = hashlib.sha256(w_in.encode("utf-8")).hexdigest()

    meta: Dict[str, Any] = {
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
        "weights_sha256": weights_sha,
    }
    meta_json = json.dumps(meta, separators=(",", ":"), sort_keys=True)
    raw_zero = f'{{"format":"FITQ","meta":{meta_json},"tensors":{tensors_json},"version":1}}'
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
    dist_info_override: Optional[str] = None,
    metadata_version_override: Optional[str] = None,
    init_version_override: Optional[str] = None,
) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    meta_ver = metadata_version_override or version
    dist_info = dist_info_override or f"maya_engine-{meta_ver}.dist-info"
    init_ver = init_version_override or version
    entries: Dict[str, bytes] = {}
    for rel_py in REQUIRED_APP_PYTHON_MODULES:
        src = REPO_ROOT / "maya_app" / rel_py
        raw = src.read_bytes()
        if rel_py == "__init__.py" and init_ver != VERSION:
            raw = raw.decode("utf-8").replace(f'__version__ = "{VERSION}"', f'__version__ = "{init_ver}"').encode("utf-8")
        entries[f"maya_app/{rel_py}"] = raw
    for mid in REQUIRED_MODEL_MANIFESTS:
        src = REPO_ROOT / "maya_app" / "resources" / "models" / mid / "manifest.json"
        entries[f"maya_app/resources/models/{mid}/manifest.json"] = src.read_bytes()
    for rel_web in REQUIRED_WEB_RESOURCES:
        src = REPO_ROOT / "maya_app" / "web" / rel_web
        raw = src.read_bytes()
        if rel_web == "settings.js" and init_ver != VERSION:
            raw = raw.decode("utf-8").replace(f"v{VERSION}", f"v{init_ver}").encode("utf-8")
        entries[f"maya_app/web/{rel_web}"] = raw
    for lf in REQUIRED_LOCALE_FILES:
        src = REPO_ROOT / "maya_app" / "locales" / lf
        entries[f"maya_app/locales/{lf}"] = src.read_bytes()
    entries[f"{dist_info}/METADATA"] = f"Metadata-Version: 2.1\nName: maya-engine\nVersion: {meta_ver}\n".encode("utf-8")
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
            return exc.code, json.loads(exc.read().decode("utf-8"))
        finally:
            exc.close()


class TestPhase5AppHardeningR11(unittest.TestCase):
    def setUp(self) -> None:
        for patcher in (
            mock.patch.object(inst_mgr.InstallManager, "_detect_gpu_vendors", return_value={"cuda"}),
            mock.patch.object(inst_mgr.InstallManager, "_detect_cuda_pack", return_value="cuda13"),
            mock.patch.object(inst_mgr.InstallManager, "_linux_rocm_available", return_value=True),
        ):
            patcher.start()
            self.addCleanup(patcher.stop)
    # ------------------------------------------------------------------
    # 01. P0 N13: No-replace publish for absent names, side-move check for owned
    #             files, individual verified child retirement + rmdir (never rmtree)
    # ------------------------------------------------------------------

    def test_01_p0_n13_no_replace_absent_side_move_owned_and_individual_child_retire(self) -> None:
        if os.name == "nt":
            self.skipTest("POSIX ELF staging N13 test")
        with tempfile.TemporaryDirectory(prefix="maya-r11-n13-") as td:
            root = Path(td)
            out_dir = root / "stage"
            _, seed, pub, plat, _ = _stage_minimal_production_release(
                root, version=VERSION, packs=("cuda13",), tag="n13a", out_dir=out_dir
            )

            # 1) Previously absent top-level archive appears AFTER initial scan -> MUST NOT be overwritten!
            hip_name = f"maya-pack-hip-{VERSION}-{plat}.zip"
            hip_path = out_dir / hip_name
            self.assertFalse(hip_path.exists())
            sentinel_new = b"operator-created-while-building-gen2"
            real_stage_excl = maya_core_release_pack._stage_link_or_copy_exclusive
            injected = {"done": False}

            def _inject_absent_occupant(src: Path, dst_dir: Path, dst_name: str, **kw: Any) -> Path:
                if dst_name == hip_name and not injected["done"]:
                    injected["done"] = True
                    hip_path.write_bytes(sentinel_new)
                return real_stage_excl(src, dst_dir, dst_name, **kw)

            with mock.patch.object(maya_core_release_pack, "_stage_link_or_copy_exclusive", side_effect=_inject_absent_occupant):
                with self.assertRaises(maya_core_release_pack.ReleasePackError):
                    _stage_minimal_production_release(
                        root,
                        version=VERSION,
                        packs=("cuda13", "hip"),
                        seed=seed,
                        pub=pub,
                        tag="n13b",
                        out_dir=out_dir,
                        allow_replace=True,
                    )
            self.assertTrue(injected["done"])
            self.assertEqual(
                hip_path.read_bytes(),
                sentinel_new,
                "N13: operator file created at previously absent top-level name MUST survive intact",
            )
            hip_path.unlink()

            # 2) Existing owned top-level file edited AFTER initial scan -> side-move restores edit and aborts!
            out_dir2 = root / "stage2"
            _, seed2, pub2, plat2, _ = _stage_minimal_production_release(
                root, version=VERSION, packs=("cuda13",), tag="n13c1", out_dir=out_dir2
            )
            core_name = f"maya-core-{VERSION}-{plat2}.zip"
            core_path = out_dir2 / core_name
            edit_bytes = b"operator-concurrent-edit-after-scan"
            injected2 = {"done": False}

            def _inject_concurrent_edit(src: Path, dst_dir: Path, dst_name: str, **kw: Any) -> Path:
                if dst_name == core_name and not injected2["done"]:
                    injected2["done"] = True
                    core_path.write_bytes(edit_bytes)
                return real_stage_excl(src, dst_dir, dst_name, **kw)

            with mock.patch.object(maya_core_release_pack, "_stage_link_or_copy_exclusive", side_effect=_inject_concurrent_edit):
                with self.assertRaises(maya_core_release_pack.ReleasePackError):
                    _stage_minimal_production_release(
                        root,
                        version=VERSION,
                        packs=("cuda13",),
                        seed=seed2,
                        pub=pub2,
                        tag="n13c2",
                        out_dir=out_dir2,
                        allow_replace=True,
                    )
            self.assertTrue(injected2["done"])
            self.assertEqual(
                core_path.read_bytes(),
                edit_bytes,
                "N13: concurrent edit saved to owned file after initial scan MUST be restored untouched",
            )

            # 3) Old generation retirement NEVER uses recursive rmtree; note added DURING hashing MUST survive!
            out_dir3 = root / "stage3"
            _, seed3, pub3, _, _ = _stage_minimal_production_release(
                root, version=VERSION, packs=("cuda13",), tag="n13d1", out_dir=out_dir3
            )
            gen1_dir = maya_core_release_pack.resolve_stage_generation_dir(out_dir3)
            _stage_minimal_production_release(
                root, version=VERSION, packs=("cuda13",), seed=seed3, pub=pub3, tag="n13d2", out_dir=out_dir3, allow_replace=True
            )
            late_note = gen1_dir / "operator-late-note.txt"
            real_move_aside = maya_core_release_pack._move_aside_exclusive
            note_injected = {"done": False}

            def _inject_late_note_during_retire(src_p: Path, tag: str) -> Path:
                res_p = real_move_aside(src_p, tag)
                if tag == "gret" and src_p.parent == gen1_dir and not note_injected["done"]:
                    note_injected["done"] = True
                    late_note.write_text("do-not-delete-during-retire\n", encoding="utf-8")
                return res_p

            with mock.patch.object(maya_core_release_pack, "_move_aside_exclusive", side_effect=_inject_late_note_during_retire):
                _stage_minimal_production_release(
                    root, version=VERSION, packs=("cuda13",), seed=seed3, pub=pub3, tag="n13d3", out_dir=out_dir3, allow_replace=True
                )
            self.assertTrue(note_injected["done"])
            self.assertTrue(late_note.is_file(), "N13: note added inside old generation during retirement MUST survive")
            self.assertEqual(late_note.read_text(encoding="utf-8"), "do-not-delete-during-retire\n")

            # 4) Positive control: clean old generation without notes IS retired individually + rmdir!
            late_note.unlink()
            _stage_minimal_production_release(
                root, version=VERSION, packs=("cuda13",), seed=seed3, pub=pub3, tag="n13d4", out_dir=out_dir3, allow_replace=True
            )
            self.assertFalse(gen1_dir.exists(), "N13: clean unleased old generation should retire cleanly via rmdir")

    # ------------------------------------------------------------------
    # 02. P0 A02: Quarantine-dir flush inside failure/rescue handling,
    #             zero-copy private link, and honest failed rescue reporting
    # ------------------------------------------------------------------

    def test_02_p0_a02_flush_error_runs_rescue_zero_copy_and_reports_failed_rescue(self) -> None:
        if os.name == "nt":
            self.skipTest("POSIX dir_fd A02 restore test")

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

        with tempfile.TemporaryDirectory(prefix="maya-r11-a02-") as td:
            root = Path(td)

            # Case A: Concurrent removal of mfile1 during q_name unlink PLUS I/O error on quarantine-dir fsync!
            # Previously fsync error jumped straight to fd close bypassing rescue; now zero-copy private link
            # survives inside quarantine even with ZERO extra disk space!
            case_a = root / "case_flush_eio"
            models_a = case_a / "models"
            data_a = case_a / "data"
            cfg_a = case_a / "configs"
            for d in (models_a, data_a, cfg_a):
                d.mkdir(parents=True)
            mf1 = _make_gguf(models_a / "A02R11-00001-of-00002.gguf", arch="qwen3moe", name="A02R11")
            mf2 = _make_gguf(models_a / "A02R11-00002-of-00002.gguf", arch="qwen3moe", name="A02R11")
            orig_bytes = mf1.read_bytes()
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
                real_fsync = os.fsync
                state = {"restore": False, "unlinked_q": False, "fsync_failed": False}

                def _fail_mf2(src: Any, dst: Any, **kw: Any) -> Any:
                    if mf2.name in str(src):
                        state["restore"] = True
                        raise OSError("simulated shard-2 quarantine failure")
                    return real_rename(src, dst, **kw)

                def _unlink_hook(path_arg: Any, *args: Any, **kw: Any) -> None:
                    real_unlink(path_arg, *args, **kw)
                    if state["restore"] and not state["unlinked_q"] and mf1.name in str(path_arg) and "dir_fd" in kw:
                        state["unlinked_q"] = True
                        if mf1.exists():
                            real_unlink(mf1)

                def _fsync_hook(fd: int) -> None:
                    if state["unlinked_q"] and not state["fsync_failed"]:
                        state["fsync_failed"] = True
                        raise OSError(errno.EIO, "simulated quarantine dir flush EIO")
                    return real_fsync(fd)

                with (
                    mock.patch("os.rename", side_effect=_fail_mf2),
                    mock.patch("os.unlink", side_effect=_unlink_hook),
                    mock.patch("os.fsync", side_effect=_fsync_hook),
                ):
                    st_a, body_a = _http_req(
                        port_a, "POST", "/api/models/delete", {"file": "maya-qwen4moe.json", "files": True}
                    )
            finally:
                srv_a.shutdown()
                srv_a.server_close()
                th_a.join(timeout=5.0)

            self.assertTrue(state["unlinked_q"] and state["fsync_failed"], state)
            self.assertEqual(st_a, 500, body_a)
            unres_a = (body_a.get("error") or {}).get("unresolved") or body_a.get("unresolved") or []
            mf1_entries = [u for u in unres_a if str(mf1) == u.get("original")]
            self.assertTrue(mf1_entries, body_a)
            ent_a = mf1_entries[0]
            self.assertTrue(ent_a["rescue_attempted"])
            self.assertTrue(ent_a["rescue_succeeded"], ent_a)
            self.assertTrue(ent_a["quarantine_exists"], ent_a)
            self.assertTrue(ent_a["surviving_paths"], ent_a)
            rescued_p = Path(ent_a["surviving_paths"][0])
            self.assertTrue(rescued_p.is_file())
            self.assertEqual(rescued_p.read_bytes(), orig_bytes, "A02: rescued bytes MUST survive flush EIO intact")

            # Case B: Failed rescue (ENOSPC during Phase 2 rescue copy when live file removed) MUST NOT be suppressed
            # and must report rescue_error + accurate empty surviving_paths (no partial corrupt file left)!
            case_b = root / "case_enospc_rescue"
            models_b = case_b / "models"
            data_b = case_b / "data"
            cfg_b = case_b / "configs"
            for d in (models_b, data_b, cfg_b):
                d.mkdir(parents=True)
            bf1 = _make_gguf(models_b / "A02B-00001-of-00002.gguf", arch="qwen3moe", name="A02B")
            bf2 = _make_gguf(models_b / "A02B-00002-of-00002.gguf", arch="qwen3moe", name="A02B")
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
                real_open_b = os.open
                real_link_b = os.link
                state_b = {"restore": False, "keep_unlinked": False, "enospc_hit": False}

                def _fail_bf2(src: Any, dst: Any, **kw: Any) -> Any:
                    if bf2.name in str(src):
                        state_b["restore"] = True
                        raise OSError("simulated shard-2 quarantine failure")
                    return real_rename_b(src, dst, **kw)

                def _unlink_keep_hook(path_arg: Any, *args: Any, **kw: Any) -> None:
                    real_unlink_b(path_arg, *args, **kw)
                    # Trigger during Phase 1 q_name unlink AND externally remove .maya-keep-* to force the open_fd rescue fallback!
                    if state_b["restore"] and not state_b["keep_unlinked"] and bf1.name in str(path_arg) and "dir_fd" in kw:
                        state_b["keep_unlinked"] = True
                        for kp in list(case_b.rglob(".maya-keep-*")):
                            try:
                                real_unlink_b(kp)
                            except OSError:
                                pass
                        if bf1.exists():
                            real_unlink_b(bf1)

                def _link_fail_rescue(src: Any, dst: Any, *args: Any, **kw: Any) -> Any:
                    if state_b["keep_unlinked"] and ".rescued-" in str(dst):
                        raise OSError(errno.EXDEV, "force rescue copy path")
                    return real_link_b(src, dst, *args, **kw)

                def _open_enospc_hook(path_arg: Any, flags: int, *args: Any, **kw: Any) -> int:
                    if state_b["keep_unlinked"] and ".rescued-" in str(path_arg):
                        state_b["enospc_hit"] = True
                        raise OSError(errno.ENOSPC, "simulated volume full during rescue")
                    return real_open_b(path_arg, flags, *args, **kw)

                with (
                    mock.patch("os.rename", side_effect=_fail_bf2),
                    mock.patch("os.unlink", side_effect=_unlink_keep_hook),
                    mock.patch("os.link", side_effect=_link_fail_rescue),
                    mock.patch("os.open", side_effect=_open_enospc_hook),
                ):
                    st_b, body_b = _http_req(
                        port_b, "POST", "/api/models/delete", {"file": "maya-qwen4moe.json", "files": True}
                    )
            finally:
                srv_b.shutdown()
                srv_b.server_close()
                th_b.join(timeout=5.0)

            self.assertTrue(state_b["keep_unlinked"] and state_b["enospc_hit"], state_b)
            self.assertEqual(st_b, 500, body_b)
            unres_b = (body_b.get("error") or {}).get("unresolved") or body_b.get("unresolved") or []
            bf1_entries = [u for u in unres_b if str(bf1) == u.get("original")]
            self.assertTrue(bf1_entries, body_b)
            ent_b = bf1_entries[0]
            self.assertTrue(ent_b["rescue_attempted"])
            self.assertFalse(ent_b["rescue_succeeded"], ent_b)
            self.assertIn("volume full", str(ent_b.get("rescue_error") or ""), ent_b)
            self.assertEqual(ent_b["surviving_paths"], [], ent_b)
            self.assertFalse(ent_b["quarantine_exists"], ent_b)

    # ------------------------------------------------------------------
    # 03. P0 A04: Reformatted same publication_id NEVER classified as successor
    # ------------------------------------------------------------------

    def test_03_p0_a04_reformatted_same_publication_id_never_authorizes_cleanup(self) -> None:
        if os.name == "nt":
            self.skipTest("POSIX ELF staging A04 test")
        with tempfile.TemporaryDirectory(prefix="maya-r11-a04-") as td:
            root = Path(td)
            s1, seed, pub, _, _ = _stage_minimal_production_release(root, version=VERSION, packs=("cuda13",), tag="a04v1")
            s2, _, _, _, _ = _stage_minimal_production_release(root, version=VERSION, packs=("cuda13",), seed=seed, pub=pub, tag="a04v2")
            s3, _, _, _, _ = _stage_minimal_production_release(root, version=VERSION, packs=("cuda13",), seed=seed, pub=pub, tag="a04v3")
            b1 = _create_signed_offline_bundle(s1, root / "b1.zip", pub=pub, version=VERSION, pack_ids=("cuda13",), module_ids=maya_core_release_pack.IN_SCOPE_MODELS)
            b2 = _create_signed_offline_bundle(s2, root / "b2.zip", pub=pub, version=VERSION, pack_ids=("cuda13",), module_ids=maya_core_release_pack.IN_SCOPE_MODELS)
            b3 = _create_signed_offline_bundle(s3, root / "b3.zip", pub=pub, version=VERSION, pack_ids=("cuda13",), module_ids=maya_core_release_pack.IN_SCOPE_MODELS)

            data_dir = root / "data"
            mgr = inst_mgr.InstallManager(data_dir, public_key=pub, production=True)
            with mock.patch.dict(repo_identity.PINNED_RELEASE_PUBLIC_KEYS, {"maya-v2-release-2026": pub.hex()}, clear=False):
                mgr.install_from_bundle(b1, probe_binary=False)
                r2_path = root / "receipt_v2.json"
                res2 = mgr.install_from_bundle(b2, probe_binary=False, activation_receipt_path=r2_path)
                receipt2 = res2.activation_receipt
                self.assertIsNotNone(receipt2)
                assert receipt2 is not None
                self.assertEqual(receipt2["schema"], 2)

                # 1) Reformat active_release.json whitespace keeping EVERY field & SAME publication_id!
                cur_doc = json.loads(mgr.active_release_path.read_text(encoding="utf-8"))
                compact_bytes = (json.dumps(cur_doc, separators=(",", ":"), sort_keys=True) + "\n").encode("utf-8")
                self.assertNotEqual(crypto.sha256_bytes(compact_bytes), receipt2["published_digest"])
                mgr.active_release_path.write_bytes(compact_bytes)

                out_same_id = mgr.rollback_activation_receipt(receipt2)
                self.assertEqual(out_same_id["action"], "inconsistent_publication_digest", out_same_id)
                self.assertFalse(out_same_id["classified"])
                self.assertFalse(out_same_id["cleanup_authorized"])
                self.assertFalse(out_same_id["verified_supersession"])

                # 2) Strip publication_id entirely from live active_release.json -> unverified_replacement, no cleanup!
                no_id_doc = dict(cur_doc)
                no_id_doc.pop("publication_id", None)
                mgr.active_release_path.write_bytes((json.dumps(no_id_doc, indent=2, sort_keys=True) + "\n").encode("utf-8"))
                out_no_id = mgr.rollback_activation_receipt(receipt2)
                self.assertEqual(out_no_id["action"], "unverified_replacement", out_no_id)
                self.assertFalse(out_no_id["cleanup_authorized"])

                # 3) Positive control: activate distinct valid successor v3 (new publication_id) -> skipped_newer_generation!
                v2_rkey = mgr.get_active_release()["release_key"]  # type: ignore[index]
                mgr.install_from_bundle(b3, probe_binary=False)
                v3_rkey = mgr.get_active_release()["release_key"]  # type: ignore[index]
                self.assertNotEqual(v3_rkey, v2_rkey)
                out_newer = mgr.rollback_activation_receipt(receipt2)
                self.assertEqual(out_newer["action"], "skipped_newer_generation", out_newer)
                self.assertTrue(out_newer["classified"])
                self.assertTrue(out_newer["cleanup_authorized"])
                self.assertTrue(out_newer["verified_supersession"])
                self.assertEqual(mgr.get_active_release()["release_key"], v3_rkey)  # type: ignore[index]

    # ------------------------------------------------------------------
    # 04. P0 A13: FITQ exact required parts, byte lengths, and real token types
    # ------------------------------------------------------------------

    def test_04_p0_a13_fitq_exact_parts_byte_lengths_and_json_real_tokens(self) -> None:
        with tempfile.TemporaryDirectory(prefix="maya-r11-a13-") as td:
            root = Path(td)

            # 1) int8row missing required "scale" part (only u8: [0, 1]) -> REJECTED!
            f_missing_scale = _make_fitq_v1_raw(
                root / "int8row_no_scale.fitq",
                tensors={
                    "w": {
                        "kind": "int8row",
                        "layer": 0,
                        "role": "emb",
                        "shape": [1, 1],
                        "parts": {"u8": [0, 1]},
                    }
                },
                payload_bytes=b"\x01",
            )
            self.assertIsNone(
                registry.inspect_fitq_identity(f_missing_scale),
                "A13: int8row missing scale MUST be rejected",
            )

            # 2) exact F16 with shape [64] (requires 128 bytes) but 1-byte payload -> REJECTED!
            f_bad_len = _make_fitq_v1_raw(
                root / "exact_bad_len.fitq",
                tensors={
                    "w": {
                        "kind": "exact",
                        "dtype": "F16",
                        "layer": -1,
                        "role": "exact_misc",
                        "shape": [64],
                        "parts": {"data": [0, 1]},
                    }
                },
                payload_bytes=b"\x00",
            )
            self.assertIsNone(
                registry.inspect_fitq_identity(f_bad_len),
                "A13: exact F16 [64] with 1-byte payload MUST be rejected",
            )

            # 3) packed with integer JSON token unit: 1 (instead of real 1.0) -> REJECTED!
            # Shape [16, 16], t2 (V=4, L=32, kS=8, W=16): s_row = 32 bytes at [0, 32], streams = 64 bytes at [64, 64]
            packed_payload = b"\x00\x3c" * 16 + b"\x00" * 32 + b"\xaa" * 64
            valid_packed_rec = {
                "kind": "packed",
                "layer": 0,
                "role": "mlp_up",
                "shape": [16, 16],
                "code": "t2",
                "effort": "default",
                "unit": 1.0,
                "centre": 32347.0 / 256.0,
                "L": 32,
                "kS": 8,
                "V": 4,
                "rot_in": 1,
                "rot_out": 1,
                "sign_in": None,
                "parts": {"s_row": [0, 32], "streams": [64, 64]},
            }
            f_int_unit = _make_fitq_v1_raw(
                root / "packed_int_unit.fitq",
                tensors={"w": valid_packed_rec},
                payload_bytes=packed_payload,
                raw_replacements={'"unit":1.0': '"unit":1'},
            )
            self.assertIsNone(
                registry.inspect_fitq_identity(f_int_unit),
                "A13: JSON integer unit=1 MUST be rejected (q4_fitq requires real token)",
            )

            # 4) Positive control: valid packed with real unit: 1.0, V=4, exact s_row & streams lengths -> ACCEPTED!
            f_ok_packed = _make_fitq_v1_raw(
                root / "packed_ok.fitq",
                tensors={"w": valid_packed_rec},
                payload_bytes=packed_payload,
            )
            self.assertIsNotNone(registry.inspect_fitq_identity(f_ok_packed))

            # 5) Positive control: valid int8row with BOTH scale [0, 4] (2*2) and u8 [64, 8] (2*4) -> ACCEPTED!
            int8_payload = b"\x00\x3c\x00\x3c" + b"\x00" * 60 + b"\x7f" * 8
            f_ok_int8 = _make_fitq_v1_raw(
                root / "int8row_ok.fitq",
                tensors={
                    "w": {
                        "kind": "int8row",
                        "layer": 0,
                        "role": "emb",
                        "shape": [2, 4],
                        "parts": {"scale": [0, 4], "u8": [64, 8]},
                    }
                },
                payload_bytes=int8_payload,
            )
            self.assertIsNotNone(registry.inspect_fitq_identity(f_ok_int8))

    # ------------------------------------------------------------------
    # 05. P0 A18: All 3 path operands validated in original order before stripping --data-dir
    # ------------------------------------------------------------------

    def test_05_p0_a18_validate_all_three_path_operands_before_stripping_data_dir(self) -> None:
        linux_install = _load_linux_install_module()
        win_launcher = _load_win_launcher_module()
        with tempfile.TemporaryDirectory(prefix="maya-r11-a18-") as td:
            root = Path(td)
            data_a = root / "DataA"
            data_a.mkdir()
            result_json = root / "result.json"
            result_json.write_text('{"keep":"original-user-result"}\n', encoding="utf-8")
            fake_bin = root / "fake-core"
            fake_bin.write_text("#!/bin/sh\n", encoding="utf-8")

            bad_cases = [
                ["serve", "--bench-export", "--data-dir", str(data_a), str(result_json)],
                ["serve", "--core-bin", "--data-dir", str(data_a), str(fake_bin)],
                ["serve", "--bench-export", f"--data-dir={data_a}", str(result_json)],
                ["serve", "--core-bin=", "--data-dir", str(data_a)],
                ["serve", "--bench-export", "--", "--data-dir", str(data_a)],
            ]
            for argv in bad_cases:
                with self.assertRaises(ValueError, msg=f"cli._strip_global_options must reject {argv}"):
                    maya_cli._strip_global_options(argv)
                with self.assertRaises(ValueError, msg=f"launch.parse_cli_data_dir must reject {argv}"):
                    launch.parse_cli_data_dir(argv)
                with self.assertRaises(ValueError, msg=f"launcher.pyw._parse_early_flags must reject {argv}"):
                    win_launcher._parse_early_flags(list(argv))
                rc_l = launch.main(argv)
                self.assertEqual(rc_l, 2, f"launch.main must return rc=2 for {argv}")
                self.assertEqual(result_json.read_text(encoding="utf-8"), '{"keep":"original-user-result"}\n')

            # Live Linux shim check on POSIX: must fail rc=2 and leave result.json completely untouched!
            if os.name != "nt":
                shim = root / "maya"
                shim.write_text(
                    linux_install._render_shim(
                        app_dir=REPO_ROOT, data_dir=data_a, python_exe=sys.executable, entry="main"
                    ),
                    encoding="utf-8",
                )
                shim.chmod(0o755)
                for argv in bad_cases[:3]:
                    proc = subprocess.run([str(shim), *argv], capture_output=True, text=True, check=False)
                    self.assertEqual(proc.returncode, 2, f"Linux shim must return 2 for {argv}: {proc.stderr}")
                    self.assertEqual(result_json.read_text(encoding="utf-8"), '{"keep":"original-user-result"}\n')

            # Positive control: valid order passes all entry points with --data-dir resolved to DataA!
            ok_argv = ["serve", "--bench-export", str(result_json), "--core-bin", str(fake_bin), "--data-dir", str(data_a)]
            dd, clean = launch.parse_cli_data_dir(ok_argv)
            self.assertEqual(Path(dd or "").resolve(), data_a.resolve())
            self.assertEqual(clean, ["serve", "--bench-export", str(result_json), "--core-bin", str(fake_bin)])

    # ------------------------------------------------------------------
    # 06. P0 A30: Reversible side-move + moved-bytes check on upgrade & rollback
    # ------------------------------------------------------------------

    def test_06_p0_a30_reversible_side_move_preserves_edit_after_ledger_on_upgrade_and_rollback(self) -> None:
        if os.name == "nt":
            self.skipTest("POSIX Linux installer A30 test")
        linux_install = _load_linux_install_module()
        with tempfile.TemporaryDirectory(prefix="maya-r11-a30-") as td:
            root = Path(td)
            pref = root / "prefix"
            data_dir = root / "data"
            bin_dir = root / "bin"
            desk_dir = root / "desktop"

            p1 = _build_linux_payload_dir(root / "payload1")
            linux_install.install_maya_linux(
                payload_dir=p1, prefix=pref, data_dir=data_dir, bin_dir=bin_dir, desktop_dir=desk_dir, probe_binary=False
            )
            maya_shim = bin_dir / "maya"
            orig_shim_bytes = maya_shim.read_bytes()

            # 1) Upgrade: edit saved to launcher AFTER undo ledger write (old backup O != edit E != planned new N)!
            p2 = _build_linux_payload_dir(root / "payload2")
            edit_shim_bytes = b"#!/bin/sh\n# user-edit-saved-after-ledger-write\n"
            # Change data_dir slightly so planned new shim N != O!
            data_dir2 = root / "data2"
            real_replace_rev = linux_install._replace_file_reversible_checked
            edit_injected = {"done": False}

            def _edit_launcher_after_ledger(dst: Path, **kw: Any) -> None:
                if dst == maya_shim and not edit_injected["done"]:
                    edit_injected["done"] = True
                    # Ledger is already written right before _replace_file_reversible_checked runs!
                    dst.write_bytes(edit_shim_bytes)
                return real_replace_rev(dst, **kw)

            with mock.patch.object(linux_install, "_replace_file_reversible_checked", side_effect=_edit_launcher_after_ledger):
                with self.assertRaises(RuntimeError):
                    linux_install.install_maya_linux(
                        payload_dir=p2, prefix=pref, data_dir=data_dir2, bin_dir=bin_dir, desktop_dir=desk_dir, probe_binary=False
                    )
            self.assertTrue(edit_injected["done"])
            self.assertEqual(
                maya_shim.read_bytes(),
                edit_shim_bytes,
                "A30: edit saved to launcher after ledger write MUST be restored untouched (not O, not N)",
            )
            self.assertNotEqual(edit_shim_bytes, orig_shim_bytes)

            # 2) Rollback: edit saved to replaced retained app file DURING restore copy from backup!
            pref2 = root / "prefix_rb"
            data_rb = root / "data_rb"
            bin_rb = root / "bin_rb"
            desk_rb = root / "desk_rb"
            p_rb1 = _build_linux_payload_dir(root / "payload_rb1")
            linux_install.install_maya_linux(
                payload_dir=p_rb1, prefix=pref2, data_dir=data_rb, bin_dir=bin_rb, desktop_dir=desk_rb, probe_binary=False
            )
            target_app_file = pref2 / "app" / "maya_app" / "paths.py"
            orig_app_bytes = target_app_file.read_bytes()
            p_rb2 = _build_linux_payload_dir(root / "payload_rb2")
            planned_app_bytes = orig_app_bytes + b"\n# planned-v2-line\n"
            (p_rb2 / "app" / "maya_app" / "paths.py").write_bytes(planned_app_bytes)
            late_rb_edit = b"# user-edit-during-rollback-restore-copy\n"

            real_copymode = shutil.copymode
            real_rep_rb = linux_install._replace_file_reversible_checked
            rb_injected = {"done": False}
            desk_rb_file = desk_rb / "maya-engine.desktop"

            def _fail_at_desktop_replace(dst: Path, **kw: Any) -> None:
                if dst == desk_rb_file:
                    raise RuntimeError("simulated late desktop failure to trigger rollback")
                return real_rep_rb(dst, **kw)

            def _edit_during_restore_copy(src_p: Any, dst_p: Any, *args: Any, **kwargs: Any) -> None:
                real_copymode(src_p, dst_p, *args, **kwargs)
                if not rb_injected["done"] and ".paths.py.restore." in str(dst_p):
                    rb_injected["done"] = True
                    target_app_file.write_bytes(late_rb_edit)

            with (
                mock.patch.object(linux_install, "_replace_file_reversible_checked", side_effect=_fail_at_desktop_replace),
                mock.patch.object(linux_install.shutil, "copymode", side_effect=_edit_during_restore_copy),
            ):
                with self.assertRaises(RuntimeError):
                    linux_install.install_maya_linux(
                        payload_dir=p_rb2, prefix=pref2, data_dir=data_rb, bin_dir=bin_rb, desktop_dir=desk_rb, probe_binary=False
                    )
            self.assertTrue(rb_injected["done"])
            self.assertEqual(
                target_app_file.read_bytes(),
                late_rb_edit,
                "A30: concurrent edit saved during rollback restore copy MUST be preserved untouched",
            )
            backups = list(pref2.glob(".backup-install-*"))
            self.assertTrue(backups, "A30: recovery backup MUST be retained when rollback preserves concurrent edit")

    # ------------------------------------------------------------------
    # 07. P1 A24: Separate native argv tokens and strict ASCII decimal grammar
    # ------------------------------------------------------------------

    def test_07_p1_a24_separate_native_tokens_and_strict_ascii_decimal(self) -> None:
        with tempfile.TemporaryDirectory(prefix="maya-r11-a24-") as td:
            q4 = _make_gguf(Path(td) / "qwen4.gguf", arch="qwen3moe", name="Qwen4")

            # 1) build_engine_command expands --backend=rocm, -n=4, --n-predict=8 into TWO-TOKEN native argv!
            cmd = maya_cli.build_engine_command(
                Path("/usr/bin/maya-core"),
                {"model_id": "qwen4moe", "model_path": str(q4), "backend": "cpu"},
                extra_engine_args=["--backend=rocm", "-n=4", "--n-predict=8"],
            )
            self.assertFalse(any("=" in tok and tok.startswith("-") for tok in cmd), f"A24: combined '=' token leaked: {cmd}")
            be_idxs = [i for i, t in enumerate(cmd) if t == "--backend"]
            self.assertEqual(cmd[be_idxs[-1] + 1], "hip")
            np_idxs = [i for i, t in enumerate(cmd) if t == "--n-predict"]
            self.assertEqual([cmd[i + 1] for i in np_idxs], ["4", "8"])

            # 2) validate_assembled_engine_args rejects combined '=' tokens AND Python underscore literals!
            for bad_args in (
                ["--backend=hip"],
                ["-n=4"],
                ["--n-predict=4"],
                ["--max-context=4096"],
                ["--n-predict", "1_0"],
                ["-n", "1_000"],
                ["--max-context", "4_096"],
                ["--parallel", "1_2"],
                ["--vram-reserve-mib", "1_024"],
                ["--n-predict", "\u0661\u0660"],  # Arabic-Indic digits rejected by strtoll
            ):
                with self.assertRaises(ValueError, msg=f"A24: must reject {bad_args}"):
                    maya_cli.validate_assembled_engine_args(
                        ["maya-core", "--serve", "--model", str(q4), *bad_args],
                        model_id="qwen4moe",
                    )

            # 3) Options dict also rejects underscore literal strings!
            with self.assertRaises(ValueError):
                maya_cli.build_engine_command(
                    Path("/usr/bin/maya-core"),
                    {"model_id": "qwen4moe", "model_path": str(q4), "ctx_max": "4_096"},
                )

    # ------------------------------------------------------------------
    # 08. P1 L1 P1-05: Independent distribution runtime inventory & missing/added/changed
    # ------------------------------------------------------------------

    def test_08_p1_l1_p105_independent_distribution_runtime_inventory_and_classifications(self) -> None:
        if os.name == "nt":
            self.skipTest("POSIX Linux installer P1-05 test")
        linux_install = _load_linux_install_module()
        with tempfile.TemporaryDirectory(prefix="maya-r11-p105-") as td:
            root = Path(td)
            whl = _build_valid_wheel(root / f"maya_engine-{VERSION}-py3-none-any.whl", version=VERSION)
            bp_f, bp_hashes = check_legacy_retirement._inspect_built_package_with_hashes(REPO_ROOT, whl, VERSION)
            self.assertEqual(bp_f, [])

            # Build distribution runtime directory (independent truth!)
            dist_rt = root / "dist_runtime"
            (dist_rt / "python" / "bin").mkdir(parents=True)
            (dist_rt / "python" / "lib").mkdir(parents=True)
            (dist_rt / "python" / "bin" / "python3").write_bytes(b"\x7fELF-dist-py3")
            (dist_rt / "python" / "lib" / "stdlib.zip").write_bytes(b"dist-stdlib-bytes")
            rt_hashes, rt_f = check_legacy_retirement._extract_runtime_hashes_from_dir(dist_rt)
            self.assertEqual(rt_f, [])

            def _make_prefix(pref: Path) -> None:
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

            pref_ok = root / "pref_ok"
            _make_prefix(pref_ok)

            # 1) WITHOUT independent expected_runtime_hashes: distribution check MUST NOT pass!
            f_no_rt, _ = check_legacy_retirement.inspect_installed_tree(
                pref_ok, REPO_ROOT, canonical_version=VERSION, expected_package_hashes=bp_hashes
            )
            self.assertTrue(any(f["kind"] == "unverified_bundled_runtime" for f in f_no_rt), f_no_rt)

            # 2) WITH independent expected_runtime_hashes -> PASSES cleanly!
            f_ok, _ = check_legacy_retirement.inspect_installed_tree(
                pref_ok,
                REPO_ROOT,
                canonical_version=VERSION,
                expected_package_hashes=bp_hashes,
                expected_runtime_hashes=rt_hashes,
            )
            self.assertEqual(f_ok, [], f_ok)

            # 3) Changed runtime file WITH equally updated receipt hash -> STILL CAUGHT as changed_runtime_file!
            pref_chg = root / "pref_chg"
            _make_prefix(pref_chg)
            (pref_chg / "runtime" / "python" / "bin" / "python3").write_bytes(b"\x7fELF-trojan-py3")
            m_chg = json.loads((pref_chg / "install_manifest.json").read_text(encoding="utf-8"))
            m_chg["owned_file_hashes"]["runtime/python/bin/python3"] = hashlib.sha256(b"\x7fELF-trojan-py3").hexdigest()
            (pref_chg / "install_manifest.json").write_text(json.dumps(m_chg), encoding="utf-8")
            f_chg, _ = check_legacy_retirement.inspect_installed_tree(
                pref_chg,
                REPO_ROOT,
                canonical_version=VERSION,
                expected_package_hashes=bp_hashes,
                expected_runtime_hashes=rt_hashes,
            )
            self.assertTrue(any(f["kind"] == "changed_runtime_file" for f in f_chg), f_chg)

            # 4) Added runtime file listed in receipt -> STILL CAUGHT as added_runtime_file!
            pref_add = root / "pref_add"
            _make_prefix(pref_add)
            extra_f = pref_add / "runtime" / "python" / "bin" / "extra_tool"
            extra_f.write_bytes(b"extra-binary")
            m_add = json.loads((pref_add / "install_manifest.json").read_text(encoding="utf-8"))
            m_add["owned_file_hashes"]["runtime/python/bin/extra_tool"] = hashlib.sha256(b"extra-binary").hexdigest()
            (pref_add / "install_manifest.json").write_text(json.dumps(m_add), encoding="utf-8")
            f_add, _ = check_legacy_retirement.inspect_installed_tree(
                pref_add,
                REPO_ROOT,
                canonical_version=VERSION,
                expected_package_hashes=bp_hashes,
                expected_runtime_hashes=rt_hashes,
            )
            self.assertTrue(any(f["kind"] == "added_runtime_file" for f in f_add), f_add)

            # 5) Missing runtime file removed from disk & receipt -> CAUGHT as missing_runtime_file!
            pref_miss = root / "pref_miss"
            _make_prefix(pref_miss)
            (pref_miss / "runtime" / "python" / "lib" / "stdlib.zip").unlink()
            m_miss = json.loads((pref_miss / "install_manifest.json").read_text(encoding="utf-8"))
            m_miss["owned_file_hashes"].pop("runtime/python/lib/stdlib.zip", None)
            (pref_miss / "install_manifest.json").write_text(json.dumps(m_miss), encoding="utf-8")
            f_miss, _ = check_legacy_retirement.inspect_installed_tree(
                pref_miss,
                REPO_ROOT,
                canonical_version=VERSION,
                expected_package_hashes=bp_hashes,
                expected_runtime_hashes=rt_hashes,
            )
            self.assertTrue(any(f["kind"] == "missing_runtime_file" for f in f_miss), f_miss)

    # ------------------------------------------------------------------
    # 09. P1 L1 P1-08: Strict True for release_evidence_mode & distribution_approved
    #                  and exact --data-dir agreement in release-evidence mode
    # ------------------------------------------------------------------

    def test_09_p1_l1_p108_strict_true_release_flags_and_data_dir_agreement(self) -> None:
        if os.name == "nt":
            self.skipTest("POSIX ELF staging P1-08 test")
        linux_install = _load_linux_install_module()
        with tempfile.TemporaryDirectory(prefix="maya-r11-p108-") as td:
            root = Path(td)
            stage_dir, seed, pub, plat, _ = _stage_minimal_production_release(root, version=VERSION, packs=("cuda13",), tag="p108")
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
            good_bare_rgr = {
                "check_hygiene": True,
                "check_retired": True,
                "check_project_maya_urls": True,
                "inspect_installed_tree": True,
                "files_scanned": {"hygiene": 40, "retired": 20, "urls": 25, "installed_tree": 80},
                "retirement_mode": "retain-out-of-scope",
                "retired_models_checked": list(maya_core_cutover.CUTOVER_ORDER),
                "url_scope": "core",
                "release_version": VERSION,
                "stage_id": truth["stage_id"],
                "staged_index_sha256": truth["staged_index_sha256"],
                "release_evidence_mode": True,
                "distribution_approved": True,
            }

            with mock.patch.dict(repo_identity.PINNED_RELEASE_PUBLIC_KEYS, {"maya-v2-release-2026": pub.hex()}, clear=False):
                # 1) Bare mapping missing release_evidence_mode -> REJECTED!
                bare_no_rem = dict(good_bare_rgr)
                bare_no_rem.pop("release_evidence_mode")
                errs_no_rem = maya_core_cutover.validate_cutover_json(
                    maya_core_cutover.build_status_report(ev, retirement_gate_results=bare_no_rem),
                    require_all_ready=True,
                    proposed_release=rel,
                    staged_release_dir=stage_dir,
                )
                self.assertTrue(any("release_evidence_mode" in e for e in errs_no_rem), errs_no_rem)

                # 2) Bare mapping missing distribution_approved -> REJECTED!
                bare_no_da = dict(good_bare_rgr)
                bare_no_da.pop("distribution_approved")
                errs_no_da = maya_core_cutover.validate_cutover_json(
                    maya_core_cutover.build_status_report(ev, retirement_gate_results=bare_no_da),
                    require_all_ready=True,
                    proposed_release=rel,
                    staged_release_dir=stage_dir,
                )
                self.assertTrue(any("distribution_approved" in e for e in errs_no_da), errs_no_da)

                # 3) Wrapped report missing distribution_approved -> REJECTED!
                wrapped_no_da = {
                    "passed": True,
                    "release_evidence_mode": True,
                    "files_scanned": dict(good_bare_rgr["files_scanned"]),
                    "retirement_gate_results": dict(bare_no_da),
                }
                errs_wrap_no_da = maya_core_cutover.validate_cutover_json(
                    maya_core_cutover.build_status_report(ev, retirement_gate_results=wrapped_no_da),
                    require_all_ready=True,
                    proposed_release=rel,
                    staged_release_dir=stage_dir,
                )
                self.assertTrue(any("distribution_approved" in e for e in errs_wrap_no_da), errs_wrap_no_da)

                # 4) Positive control: strict True for BOTH fields passes!
                errs_ok = maya_core_cutover.validate_cutover_json(
                    maya_core_cutover.build_status_report(ev, retirement_gate_results=good_bare_rgr),
                    require_all_ready=True,
                    proposed_release=rel,
                    staged_release_dir=stage_dir,
                )
                self.assertEqual(errs_ok, [], errs_ok)

            # 5) Explicit --data-dir disagreeing with receipt data_dir in release-evidence mode -> REJECTED!
            pref_a = root / "pref_a"
            data_a = root / "data_a"
            data_b = root / "data_b"
            b1 = _create_signed_offline_bundle(stage_dir, root / "b1.zip", pub=pub, version=VERSION, pack_ids=("cuda13",), module_ids=maya_core_release_pack.IN_SCOPE_MODELS)
            p_a = _build_linux_payload_dir(root / "payload_a")
            shutil.copy2(b1, p_a / "release-bundle.zip")
            with mock.patch.dict(repo_identity.PINNED_RELEASE_PUBLIC_KEYS, {"maya-v2-release-2026": pub.hex()}, clear=False):
                linux_install.install_maya_linux(
                    payload_dir=p_a, prefix=pref_a, data_dir=data_a, bin_dir=pref_a / "bin", desktop_dir=root / "desk_a",
                    probe_binary=False, public_keys=[pub.hex()],
                )
                # Separate managed data root B also has an active release
                mgr_b = inst_mgr.InstallManager(data_b, public_key=pub, production=True)
                mgr_b.install_from_bundle(b1, probe_binary=False)

                f_mismatch, _ = check_legacy_retirement.inspect_installed_tree(
                    pref_a,
                    REPO_ROOT,
                    canonical_version=VERSION,
                    data_dir=data_b,
                    public_key=pub,
                    expected_staged_index_sha256=truth["staged_index_sha256"],
                    require_stage_release_binding=True,
                )
                self.assertTrue(any(f["kind"] == "data_dir_mismatch" for f in f_mismatch), f_mismatch)

                f_match, _ = check_legacy_retirement.inspect_installed_tree(
                    pref_a,
                    REPO_ROOT,
                    canonical_version=VERSION,
                    data_dir=data_a,
                    public_key=pub,
                    expected_staged_index_sha256=truth["staged_index_sha256"],
                    require_stage_release_binding=True,
                )
                self.assertEqual(f_match, [], f_match)

    # ------------------------------------------------------------------
    # 10. P1 N10: Normal saved model files pass while actual retired executables fail
    # ------------------------------------------------------------------

    def test_10_p1_n10_user_data_files_with_retired_stems_pass_while_executables_fail(self) -> None:
        if os.name == "nt":
            self.skipTest("POSIX Linux installer N10 test")
        linux_install = _load_linux_install_module()
        with tempfile.TemporaryDirectory(prefix="maya-r11-n10-") as td:
            root = Path(td)
            pref = root / "coloc_prefix"
            payload = _build_linux_payload_dir(root / "payload")
            linux_install.install_maya_linux(
                payload_dir=payload, prefix=pref, data_dir=pref, bin_dir=pref / "bin", desktop_dir=root / "desk", probe_binary=False
            )
            # Normal saved user config & model weights matching retired stems:
            cfg_file = pref / "config" / "models" / "maya-ds4.json"
            cfg_file.parent.mkdir(parents=True, exist_ok=True)
            cfg_file.write_text('{"model_id":"ds4"}\n', encoding="utf-8")
            gguf_file = pref / "models" / "ds4" / "maya-ds4.gguf"
            gguf_file.parent.mkdir(parents=True, exist_ok=True)
            gguf_file.write_bytes(b"GGUF\x03\x00\x00\x00")
            log_file = pref / "logs" / "maya-qwen4moe.log"
            log_file.parent.mkdir(parents=True, exist_ok=True)
            log_file.write_text("ok\n", encoding="utf-8")

            f_ok, _ = check_legacy_retirement.inspect_installed_tree(pref, REPO_ROOT, canonical_version=VERSION)
            self.assertEqual(f_ok, [], f_ok)

            # Actual retired executable (extensionless) inside models/ -> MUST FAIL!
            bad_bin = pref / "models" / "ds4" / "maya-ds4"
            bad_bin.write_bytes(b"\x7fELF")
            f_bad1, _ = check_legacy_retirement.inspect_installed_tree(pref, REPO_ROOT, canonical_version=VERSION)
            self.assertTrue(any(f["kind"] == "installed_tree_legacy_binary" for f in f_bad1), f_bad1)
            bad_bin.unlink()

            # Actual retired executable (.exe) inside config/ -> MUST FAIL!
            bad_exe = pref / "config" / "maya-ds4.exe"
            bad_exe.write_bytes(b"MZ")
            f_bad2, _ = check_legacy_retirement.inspect_installed_tree(pref, REPO_ROOT, canonical_version=VERSION)
            self.assertTrue(any(f["kind"] == "installed_tree_legacy_binary" for f in f_bad2), f_bad2)

    # ------------------------------------------------------------------
    # 11. P1 I01: Reader lease across B->C, single resolved generation,
    #             interrupted flat-stage retry, and verified Round-9 migration
    # ------------------------------------------------------------------

    def test_11_p1_i01_reader_lease_single_gen_agreement_and_migration_retry(self) -> None:
        if os.name == "nt":
            self.skipTest("POSIX ELF staging I01 test")
        with tempfile.TemporaryDirectory(prefix="maya-r11-i01-") as td:
            root = Path(td)
            stage = root / "stage"
            _, seed, pub, plat, _ = _stage_minimal_production_release(root, version=VERSION, packs=("cuda13",), tag="i01a", out_dir=stage)

            # (a) Active reader holding lease on A survives BOTH B and C publications!
            with maya_core_release_pack.acquire_stage_generation_lease(stage) as gen_a:
                core_zip_a = gen_a / f"maya-core-{VERSION}-{plat}.zip"
                expected_a_bytes = core_zip_a.read_bytes()
                _stage_minimal_production_release(root, version=VERSION, packs=("cuda13",), seed=seed, pub=pub, tag="i01b", out_dir=stage, allow_replace=True)
                _stage_minimal_production_release(root, version=VERSION, packs=("cuda13",), seed=seed, pub=pub, tag="i01c", out_dir=stage, allow_replace=True)
                self.assertTrue(gen_a.is_dir(), "I01: generation A MUST survive B->C while reader holds shared lease")
                self.assertEqual(core_zip_a.read_bytes(), expected_a_bytes)

            # Once reader releases lease, next publish D cleanly retires A!
            _stage_minimal_production_release(root, version=VERSION, packs=("cuda13",), seed=seed, pub=pub, tag="i01d", out_dir=stage, allow_replace=True)
            self.assertFalse(gen_a.exists(), "I01: generation A should retire cleanly after reader lease is released")

            # (b) Retirement verification asserts digest agreement across version & app checks!
            fake_v_res = {
                "passed": True,
                "release_approved": True,
                "canonical_version": VERSION,
                "checked": {"staged_index_canon_sha256": "b" * 64},
                "findings": [],
            }
            whl = _build_valid_wheel(root / f"maya_engine-{VERSION}-py3-none-any.whl", version=VERSION)
            with mock.patch("tools.check_version_consistency.check_version_consistency", return_value=fake_v_res):
                hy_f, _, _, _ = check_legacy_retirement._check_hygiene_detailed(
                    REPO_ROOT,
                    release_mode=True,
                    built_package=whl,
                    staged_release_dir=stage,
                    public_key=pub,
                    expected_staged_index_sha256="a" * 64,
                )
            self.assertTrue(any(f["kind"] == "stage_generation_mismatch" for f in hy_f), hy_f)

            # (c) Interrupted flat-stage conversion retry: flat files + verified snap dir + interrupted snap tmp WITHOUT .current-generation!
            flat_retry = root / "flat_retry"
            _, seed_f, pub_f, _, _ = _stage_minimal_production_release(root, version=VERSION, packs=("cuda13",), tag="i01f1", out_dir=flat_retry)
            (flat_retry / ".current-generation").unlink()
            prior_idx_sha = hashlib.sha256((flat_retry / "index.json").read_bytes()).hexdigest()
            interrupted_tmp = flat_retry / ".generations" / f".gen-{prior_idx_sha[:16]}.snap-deadbe"
            interrupted_tmp.mkdir(parents=True)
            shutil.copy2(flat_retry / "index.json", interrupted_tmp / "index.json")
            # Retry --allow-replace MUST recover cleanly and remove interrupted_tmp!
            _stage_minimal_production_release(
                root, version=VERSION, packs=("cuda13",), seed=seed_f, pub=pub_f, tag="i01f2", out_dir=flat_retry, allow_replace=True
            )
            self.assertTrue((flat_retry / ".current-generation").is_file())
            self.assertFalse(interrupted_tmp.exists())

            # (d) Round-9 broken pointer -> missing gen dir: rejected by readers, cleanly migrated by migrate_stage_layout!
            r9_stage = root / "r9_broken"
            _, seed_r9, pub_r9, _, _ = _stage_minimal_production_release(root, version=VERSION, packs=("cuda13",), tag="i01r9", out_dir=r9_stage)
            shutil.rmtree(r9_stage / ".generations")
            with self.assertRaises(maya_core_release_pack.ReleasePackError):
                maya_core_release_pack.resolve_stage_generation_dir(r9_stage)
            migrated_dir = maya_core_release_pack.migrate_stage_layout(r9_stage)
            self.assertEqual(maya_core_release_pack.resolve_stage_generation_dir(r9_stage), migrated_dir)

            # Negative control: unexplained missing generation whose index_sha256 disagrees -> REFUSED by migrate_stage_layout!
            shutil.rmtree(r9_stage / ".generations")
            bad_ref = json.loads((r9_stage / ".current-generation").read_text(encoding="utf-8"))
            bad_ref["index_sha256"] = "0" * 64
            (r9_stage / ".current-generation").write_text(json.dumps(bad_ref), encoding="utf-8")
            with self.assertRaises(maya_core_release_pack.ReleasePackError):
                maya_core_release_pack.migrate_stage_layout(r9_stage)

    # ------------------------------------------------------------------
    # 12. P1 N15: Guarded JSON errors for standalone versions key/index & retirement ref reads
    # ------------------------------------------------------------------

    def test_12_p1_n15_structured_json_errors_without_tracebacks(self) -> None:
        with tempfile.TemporaryDirectory(prefix="maya-r11-n15-") as td:
            root = Path(td)
            bad_key = root / "bad_key.txt"
            bad_key.write_bytes(b"\xff\xfe\xfd\x80invalid-utf8")

            # 1) Standalone check_version_consistency.py --public-key <bad-utf8> --json -> structured JSON, rc!=0, ZERO traceback!
            proc = subprocess.run(
                [
                    sys.executable,
                    "-B",
                    str(REPO_ROOT / "tools" / "check_version_consistency.py"),
                    "--root",
                    str(REPO_ROOT),
                    "--release-gate",
                    "--public-key",
                    str(bad_key),
                    "--json",
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertNotEqual(proc.returncode, 0)
            self.assertNotIn("Traceback", proc.stderr)
            parsed = json.loads(proc.stdout)
            self.assertFalse(parsed["passed"])
            self.assertTrue(any(f.get("surface") == "public_key" for f in parsed["findings"]), parsed)

            # 2) Staged index read error inside check_version_consistency -> structured finding, no unhandled OSError!
            fake_stage = root / "fake_stage"
            fake_stage.mkdir()
            idx_p = fake_stage / "index.json"
            idx_p.write_text("{}", encoding="utf-8")
            real_read_bytes = Path.read_bytes

            def _fail_idx_read(self_p: Path) -> bytes:
                if self_p == idx_p:
                    raise PermissionError("simulated unreadable staged index")
                return real_read_bytes(self_p)

            with mock.patch.object(Path, "read_bytes", _fail_idx_read):
                vc = check_version_consistency.check_version_consistency(
                    REPO_ROOT, staged_release_dir=fake_stage, release_gate=True
                )
            self.assertFalse(vc["passed"])
            self.assertTrue(any("staged_release_dir" in str(f.get("surface")) for f in vc["findings"]), vc)

            # 3) Retirement reference-file read error -> structured read_error finding, zero unhandled exception!
            fake_pref = root / "fake_pref"
            fake_pref.mkdir()
            fake_receipt = {"platform": "linux", "owned_file_hashes": {}}
            ref_inst = REPO_ROOT / "packaging" / "linux" / "install.py"

            def _fail_ref_read(self_p: Path) -> bytes:
                if self_p == ref_inst:
                    raise PermissionError("simulated unreadable install.py")
                return real_read_bytes(self_p)

            with mock.patch.object(Path, "read_bytes", _fail_ref_read):
                _exp, ref_findings = check_legacy_retirement._derive_expected_distribution_static_hashes(
                    REPO_ROOT, fake_pref, fake_receipt
                )
            self.assertTrue(any(f["kind"] == "read_error" for f in ref_findings), ref_findings)

    # ------------------------------------------------------------------
    # 13. P1 N16: Bound 400-digit ints before float() & isolate per-entry errors
    # ------------------------------------------------------------------

    def test_13_p1_n16_400_digit_int_no_overflow_and_per_entry_list_isolation(self) -> None:
        with tempfile.TemporaryDirectory(prefix="maya-r11-n16-") as td:
            root = Path(td)
            cfg_dir = root / "configs"
            cfg_dir.mkdir()
            m_q4 = _make_gguf(root / "qwen4.gguf", arch="qwen3moe", name="Qwen4")
            m_ds4 = _make_gguf(root / "ds4.gguf", arch="deepseek2", name="DS4")

            config_store.save_config(
                cfg_dir / "maya-qwen4moe.json",
                {"model_id": "qwen4moe", "model_path": str(m_q4), "backend": "cpu"},
                strict_scope=True,
            )
            huge_int = 10**400
            bad_cfg_path = cfg_dir / "maya-ds4.json"
            bad_raw = (
                json.dumps(
                    {
                        "schema_version": 1,
                        "engine": "maya-core",
                        "model_id": "ds4",
                        "model_path": str(m_ds4),
                        "backend": "cpu",
                        "settings": {"expert_cache": huge_int, "ablate_scale": huge_int},
                    }
                )
                + "\n"
            ).encode("utf-8")
            bad_cfg_path.write_bytes(bad_raw)
            expected_rev = hashlib.sha256(bad_raw).hexdigest()[:16]

            ctrl = models_control.ModelsController(
                active_model_id="ds4",
                active_file="maya-ds4.json",
                configs_dir=cfg_dir,
                data_dir=root,
            )
            ctrl.loaded = True
            res = ctrl.list_models()
            by_file = {m["file"]: m for m in res["models"]}
            self.assertIn("maya-qwen4moe.json", by_file)
            self.assertTrue(by_file["maya-qwen4moe.json"]["ok"], by_file["maya-qwen4moe.json"])
            self.assertIn("maya-ds4.json", by_file)
            bad_ent = by_file["maya-ds4.json"]
            self.assertFalse(bad_ent["ok"])
            self.assertTrue(bad_ent["running"], "N16: failed entry MUST preserve running=True")
            self.assertTrue(bad_ent["loaded"], "N16: failed entry MUST preserve loaded=True")
            self.assertEqual(bad_ent["revision"], expected_rev, "N16: failed entry MUST preserve revision")

    # ------------------------------------------------------------------
    # 14. P1 N19: Whole-bundle verification of legacy multi-version bundles
    # ------------------------------------------------------------------

    def test_14_p1_n19_legacy_multi_version_bundle_verifies_every_member_and_zip_set(self) -> None:
        with tempfile.TemporaryDirectory(prefix="maya-r11-n19-") as td:
            root = Path(td)
            seed, pub = crypto.generate_ed25519_keypair(force_pure_python=True)
            plat = ri.current_platform_id()

            def _make_mod_zip(zp: Path, ver: str, body: bytes) -> Tuple[Path, str, int]:
                man = {
                    "schema": 1,
                    "id": "qwen4moe",
                    "display_name": "Qwen4",
                    "abi": {"major": 2, "minor": 0},
                    "formats": ["gguf"],
                }
                with zipfile.ZipFile(zp, "w") as zf:
                    zf.writestr("modules/qwen4moe/manifest.json", json.dumps(man))
                    zf.writestr("modules/qwen4moe/lib.bin", body)
                raw = zp.read_bytes()
                return zp, hashlib.sha256(raw).hexdigest(), len(raw)

            z1, sha1, sz1 = _make_mod_zip(root / "m1.zip", "1.0.0", b"v1-module-payload")
            z2, sha2, sz2 = _make_mod_zip(root / "m2.zip", "2.0.0", b"v2-module-payload")

            # Legacy schema-1 index with TWO versions of qwen4moe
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

            mgr = inst_mgr.InstallManager(root / "data", public_key=pub, production=False)
            bundle_ok = mgr.create_bundle(
                root / "legacy_multi.zip",
                idx_signed,
                {
                    ("module", "qwen4moe", "1.0.0"): z1,
                    ("module", "qwen4moe", "2.0.0"): z2,
                },
                public_key=pub,
                module_versions={"qwen4moe": ["1.0.0", "2.0.0"]},
            )
            # 1) Positive control: intact legacy multi-version bundle passes and lists BOTH versions!
            vres = mgr.verify_bundle(bundle_ok, public_key=pub)
            self.assertTrue(vres["ok"])
            self.assertEqual(len(vres["artifacts"]), 2, vres)

            # 2) Corrupt ONLY older version 1.0.0 while keeping newer 2.0.0 intact -> MUST FAIL!
            bundle_dmg = root / "legacy_dmg_old.zip"
            with zipfile.ZipFile(bundle_ok, "r") as zin, zipfile.ZipFile(bundle_dmg, "w") as zout:
                for info in zin.infolist():
                    data = zin.read(info.filename)
                    if "/1.0.0/" in info.filename:
                        data = b"corrupted-old-member-bytes"
                    zout.writestr(info, data)
            with self.assertRaises(inst_mgr.BundleError, msg="N19: damaged older archived version MUST fail verify_bundle"):
                mgr.verify_bundle(bundle_dmg, public_key=pub)

            # 3) Extra unlisted file inside legacy bundle ZIP -> MUST FAIL!
            bundle_extra = root / "legacy_extra.zip"
            shutil.copy2(bundle_ok, bundle_extra)
            with zipfile.ZipFile(bundle_extra, "a") as zout:
                zout.writestr("unlisted_sneaky.bin", b"sneaky")
            with self.assertRaises(inst_mgr.BundleError, msg="N19: extra unlisted ZIP member MUST fail verify_bundle"):
                mgr.verify_bundle(bundle_extra, public_key=pub)

            # 4) Unknown kind in bundle_manifest.json -> MUST FAIL!
            bundle_kind = root / "legacy_badkind.zip"
            with zipfile.ZipFile(bundle_ok, "r") as zin, zipfile.ZipFile(bundle_kind, "w") as zout:
                for info in zin.infolist():
                    data = zin.read(info.filename)
                    if info.filename == "bundle_manifest.json":
                        bm = json.loads(data.decode("utf-8"))
                        bm["artifacts"].append({"kind": "rogue", "id": "x", "version": "1.0.0", "arcname": "x.bin"})
                        data = json.dumps(bm).encode("utf-8")
                    zout.writestr(info, data)
                zout.writestr("x.bin", b"x")
            with self.assertRaises(inst_mgr.BundleError, msg="N19: unknown kind MUST fail verify_bundle"):
                mgr.verify_bundle(bundle_kind, public_key=pub)

    # ------------------------------------------------------------------
    # 15. P1 N20: Shared supported KV values (k8v4, f32) across list, preview, edit, launch
    # ------------------------------------------------------------------

    def test_15_p1_n20_supported_kv_k8v4_and_f32_across_list_edit_and_launch(self) -> None:
        with tempfile.TemporaryDirectory(prefix="maya-r11-n20-") as td:
            root = Path(td)
            cfg_dir = root / "configs"
            cfg_dir.mkdir()
            m_q4 = _make_gguf(root / "qwen4.gguf", arch="qwen3moe", name="Qwen4")

            for kv_val in ("k8v4", "f32", "kvarn4"):
                cfg_p = cfg_dir / f"maya-qwen4moe-{kv_val}.json"
                config_store.save_config(
                    cfg_p,
                    {"model_id": "qwen4moe", "model_path": str(m_q4), "backend": "cpu", "settings": {"kv": kv_val}},
                    strict_scope=True,
                )
            ctrl = models_control.ModelsController(
                active_model_id="qwen4moe",
                active_file="maya-qwen4moe-k8v4.json",
                configs_dir=cfg_dir,
                data_dir=root,
            )
            listed = {m["file"]: m for m in ctrl.list_models()["models"]}
            for kv_val in ("k8v4", "f32", "kvarn4"):
                fn = f"maya-qwen4moe-{kv_val}.json"
                ent = listed[fn]
                self.assertTrue(ent["ok"], f"N20: saved kv={kv_val!r} must list ok=True: {ent}")
                self.assertEqual(ent["settings"]["kv"], kv_val)
                args = ent["command"]["args"]
                self.assertIn("--kv", args)
                self.assertEqual(args[args.index("--kv") + 1], kv_val)

                # Unrelated settings edit (parallel=2) MUST succeed while preserving kv!
                upd = ctrl.update_model_settings(
                    {"file": fn, "settings": {"parallel": 2}, "expected_revision": ent["revision"], "dry_run": False}
                )
                self.assertTrue(upd["ok"], upd)
                self.assertEqual(upd["settings"]["kv"], kv_val)
                self.assertEqual(upd["settings"]["parallel"], 2)

                # Direct launch command builder agrees!
                cmd = maya_cli.build_engine_command(
                    Path("/usr/bin/maya-core"),
                    {"model_id": "qwen4moe", "model_path": str(m_q4), "kv": kv_val},
                )
                self.assertEqual(cmd[cmd.index("--kv") + 1], kv_val)

            # Negative control: unsupported KV rejected consistently!
            with self.assertRaises(ValueError):
                maya_cli.build_engine_command(
                    Path("/usr/bin/maya-core"),
                    {"model_id": "qwen4moe", "model_path": str(m_q4), "kv": "not_a_kv"},
                )

    # ------------------------------------------------------------------
    # 16. P1 N21: Windows distribution branch derives bin/maya.cmd & bin/maya-gui.cmd
    # ------------------------------------------------------------------

    def test_16_p1_n21_windows_distribution_derives_both_cmd_files_and_catches_tamper(self) -> None:
        with tempfile.TemporaryDirectory(prefix="maya-r11-n21-") as td:
            root = Path(td)
            whl = _build_valid_wheel(root / f"maya_engine-{VERSION}-py3-none-any.whl", version=VERSION)
            bp_f, bp_hashes = check_legacy_retirement._inspect_built_package_with_hashes(REPO_ROOT, whl, VERSION)
            self.assertEqual(bp_f, [])

            win_pref = root / "win_prefix"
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

            # Render exact authentic Windows bin\maya.cmd and bin\maya-gui.cmd (CRLF + UTF-8 no BOM)!
            maya_tpl, gui_tpl = check_legacy_retirement._extract_win_cmd_templates(
                REPO_ROOT / "packaging" / "windows" / "install-per-user.ps1"
            )
            norm_dd = r"D:\MayaTest\AppData\Local\MayaEngine"
            py_exe = r"C:\Python312\python.exe"
            pyw_exe = r"C:\Python312\pythonw.exe"
            maya_cmd_bytes = (
                maya_tpl.replace("$NormDataDir", norm_dd).replace("$ResolvedPy", py_exe).replace("\r\n", "\n").replace("\n", "\r\n")
                + "\r\n"
            ).encode("utf-8")
            gui_cmd_bytes = (
                gui_tpl.replace("$NormDataDir", norm_dd).replace("$ResolvedPyW", pyw_exe).replace("\r\n", "\n").replace("\n", "\r\n")
                + "\r\n"
            ).encode("utf-8")
            (win_pref / "bin").mkdir(parents=True)
            (win_pref / "bin" / "maya.cmd").write_bytes(maya_cmd_bytes)
            (win_pref / "bin" / "maya-gui.cmd").write_bytes(gui_cmd_bytes)
            owned["bin\\maya.cmd"] = hashlib.sha256(maya_cmd_bytes).hexdigest()
            owned["bin\\maya-gui.cmd"] = hashlib.sha256(gui_cmd_bytes).hexdigest()

            manifest = {
                "schema": 4,
                "version": VERSION,
                "platform": "windows",
                "install_dir": str(win_pref),
                "data_dir": norm_dd,
                "bin_dir": str(win_pref / "bin"),
                "runtime_bundled": False,
                "python_exe": py_exe,
                "pythonw_exe": pyw_exe,
                "owned_file_hashes": owned,
            }
            (win_pref / "install_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

            # 1) Positive control: genuine Windows prefix paired with distribution PASSES!
            f_ok, _ = check_legacy_retirement.inspect_installed_tree(
                win_pref, REPO_ROOT, canonical_version=VERSION, expected_package_hashes=bp_hashes
            )
            self.assertEqual(f_ok, [], f_ok)

            # 2) Negative control: tamper bin/maya.cmd AND update receipt hash -> FAILS!
            tampered_cmd = maya_cmd_bytes + b"rem tampered\r\n"
            (win_pref / "bin" / "maya.cmd").write_bytes(tampered_cmd)
            manifest["owned_file_hashes"]["bin\\maya.cmd"] = hashlib.sha256(tampered_cmd).hexdigest()
            (win_pref / "install_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
            f_tamper, _ = check_legacy_retirement.inspect_installed_tree(
                win_pref, REPO_ROOT, canonical_version=VERSION, expected_package_hashes=bp_hashes
            )
            self.assertTrue(
                any(f["kind"] in ("installed_tree_digest_mismatch", "install_receipt_digest_mismatch") and "maya.cmd" in f["file"] for f in f_tamper),
                f_tamper,
            )

    # ------------------------------------------------------------------
    # 17 & 19. P2 A16 + L1 P2-01 (embedded pubkeys match dist) AND P2 N22 (root=None)
    # ------------------------------------------------------------------

    def test_17_and_19_p2_a16_embedded_pubkeys_and_n22_default_root_none(self) -> None:
        if os.name == "nt":
            self.skipTest("POSIX Linux installer build test")
        with tempfile.TemporaryDirectory(prefix="maya-r11-a16-n22-") as td:
            root = Path(td)
            stage_dir, seed1, pub1, _, _ = _stage_minimal_production_release(root, version=VERSION, packs=("cuda13",), tag="a16k1")
            _seed2, pub2 = crypto.generate_ed25519_keypair(force_pure_python=True)
            b1 = _create_signed_offline_bundle(
                stage_dir, root / "b1.zip", pub=pub1, version=VERSION, pack_ids=("cuda13",), module_ids=maya_core_release_pack.IN_SCOPE_MODELS
            )
            # Build a real Linux installer using packaging/linux/build-installer.sh with pinned key pub1!
            # Copy repo subset or run build-installer.sh with a temporary pinned key patch in repo?
            # Instead, construct an authentic installer container from build-installer.sh template + real TAR payload!
            builder_txt = (REPO_ROOT / "packaging" / "linux" / "build-installer.sh").read_text(encoding="utf-8")
            bm = "cat >> \"$OUT_FILE\" <<'HEADER_BODY_EOF'\n"
            be = "\n__MAYA_PAYLOAD_BELOW__\nHEADER_BODY_EOF"
            body = builder_txt[builder_txt.index(bm) + len(bm) : builder_txt.index(be)]

            import tarfile as _tf

            payload_dir = _build_linux_payload_dir(root / "inst_payload")
            shutil.copy2(b1, payload_dir / "release-bundle.zip")
            tar_p = root / "payload.tar.gz"
            with _tf.open(tar_p, "w:gz") as tf:
                for p in sorted(payload_dir.rglob("*")):
                    tf.add(p, arcname="./" + p.relative_to(payload_dir).as_posix(), recursive=False)
            tar_bytes = tar_p.read_bytes()
            tar_sha = hashlib.sha256(tar_bytes).hexdigest()

            def _make_installer(out_p: Path, embedded_pub_csv: str, sign_seed: bytes) -> Path:
                hdr = (
                    "#!/bin/sh\n"
                    f"# MayaEngine v{VERSION} single-file per-user Linux installer (zero root/git/compiler required).\n"
                    "set -eu\n"
                    "export PYTHONUTF8=1\n"
                    "export PYTHONIOENCODING=utf-8\n"
                    "export PYTHONDONTWRITEBYTECODE=1\n"
                    f'INSTALLER_VERSION="{VERSION}"\n'
                    f'EXPECTED_PAYLOAD_SHA256="{tar_sha}"\n'
                    f'PINNED_ED25519_PUBKEYS="{embedded_pub_csv}"\n'
                    'DEFAULT_REQUIRE_AUTH="1"\n'
                    'BUILD_ALLOW_DEV="0"\n'
                    + body
                    + "\n__MAYA_PAYLOAD_BELOW__\n"
                ).encode("utf-8")
                full = hdr + tar_bytes
                out_p.write_bytes(full)
                sig_b = crypto.sign_ed25519(sign_seed, full, force_pure_python=True)
                (out_p.parent / f"{out_p.name}.sig").write_text(sig_b.hex() + "\n", encoding="utf-8")
                return out_p

            good_inst = _make_installer(root / "maya-good.sh", pub1.hex(), seed1)
            gen_dir = maya_core_release_pack.resolve_stage_generation_dir(stage_dir)
            idx_canon_sha = hashlib.sha256(
                crypto.canonical_json_bytes(json.loads((gen_dir / "index.json").read_text(encoding="utf-8")))
            ).hexdigest()

            # 1) N22 + positive A16 control: calling with default root=None succeeds cleanly!
            chk_ok, f_ok = check_version_consistency._inspect_linux_installer_bounded(
                good_inst,
                VERSION,
                # root intentionally omitted (default root=None -> N22)!
                staged_index_canon_sha=idx_canon_sha,
                public_key=pub1,
                require_production=True,
            )
            self.assertEqual(f_ok, [], f_ok)
            self.assertEqual(chk_ok.get("linux_installer:wrapper_verified"), "exact")
            self.assertEqual(chk_ok.get("linux_installer:pinned_pubkeys_verified"), "exact")
            self.assertEqual(chk_ok.get("linux_installer:signature_verified"), "exact")

            # 2) A16 + L1 P2-01 negative control: obsolete embedded key pub2 while signed by pub1 -> REJECTED!
            obsolete_inst = _make_installer(root / "maya-obsolete.sh", pub2.hex(), seed1)
            chk_bad, f_bad = check_version_consistency._inspect_linux_installer_bounded(
                obsolete_inst,
                VERSION,
                staged_index_canon_sha=idx_canon_sha,
                public_key=pub1,
                require_production=True,
            )
            self.assertTrue(any(f.get("surface") == "linux_installer:pinned_pubkeys" for f in f_bad), f_bad)
            self.assertEqual(chk_bad.get("linux_installer:wrapper_verified"), "invalid")

    # ------------------------------------------------------------------
    # 18. P2 A28: Shared .dist-info case handling & METADATA version agreement
    # ------------------------------------------------------------------

    def test_18_p2_a28_zip_and_dir_validators_agree_on_dist_info_case_and_metadata_version(self) -> None:
        with tempfile.TemporaryDirectory(prefix="maya-r11-a28-") as td:
            root = Path(td)

            # 1) Mixed-case Maya_Engine-2.0.0.dist-info -> ZIP and unpacked dir MUST AGREE (both reject)!
            mixed_whl = _build_valid_wheel(
                root / "mixed.whl", version="2.0.0", dist_info_override="Maya_Engine-2.0.0.dist-info"
            )
            mixed_dir = root / "mixed_unpacked"
            with zipfile.ZipFile(mixed_whl, "r") as zf:
                res_zip_mixed = validate_wheel_zip(zf, label="mixed.whl", expected_version="2.0.0")
                zf.extractall(mixed_dir)
            res_dir_mixed = validate_app_directory(mixed_dir, label="mixed_dir", expected_version="2.0.0")
            self.assertEqual(res_zip_mixed["ok"], res_dir_mixed["ok"])
            self.assertFalse(res_zip_mixed["ok"], "A28: mixed-case dist-info should fail identically in ZIP and dir")

            # 2) METADATA Version 2.0.1 vs maya_app/__init__.py 2.0.0 with expected_version=None -> BOTH reject!
            mismatch_whl = _build_valid_wheel(
                root / "ver_mismatch.whl",
                version="2.0.0",
                metadata_version_override="2.0.1",
                init_version_override="2.0.0",
            )
            mismatch_dir = root / "ver_mismatch_unpacked"
            with zipfile.ZipFile(mismatch_whl, "r") as zf:
                res_zip_mm = validate_wheel_zip(zf, label="ver_mismatch.whl", expected_version=None)
                zf.extractall(mismatch_dir)
            res_dir_mm = validate_app_directory(mismatch_dir, label="ver_mismatch_dir", expected_version=None)
            self.assertFalse(res_zip_mm["ok"], res_zip_mm)
            self.assertFalse(res_dir_mm["ok"], res_dir_mm)

            # 3) Positive control: valid lowercase wheel with expected_version=None -> BOTH accept!
            ok_whl = _build_valid_wheel(root / "ok.whl", version="2.0.0")
            ok_dir = root / "ok_unpacked"
            with zipfile.ZipFile(ok_whl, "r") as zf:
                res_zip_ok = validate_wheel_zip(zf, label="ok.whl", expected_version=None)
                zf.extractall(ok_dir)
            res_dir_ok = validate_app_directory(ok_dir, label="ok_dir", expected_version=None)
            self.assertTrue(res_zip_ok["ok"], res_zip_ok)
            self.assertTrue(res_dir_ok["ok"], res_dir_ok)

    # ------------------------------------------------------------------
    # 20. Polish probe_results: Whole-token version match & no duplicate legacy probe
    # ------------------------------------------------------------------

    def test_20_polish_probe_results_whole_token_version_and_no_duplicate_legacy_probe(self) -> None:
        with tempfile.TemporaryDirectory(prefix="maya-r11-probe-") as td:
            root = Path(td)
            mgr = inst_mgr.InstallManager(root / "data", production=False)

            # 1) Whole-token version matching in verify_core_dir: reject 12.0.0 and 2.0.0-rc1 for requested 2.0.0!
            core_dir = root / "core_stage"
            core_dir.mkdir()
            exe = core_dir / "maya-core"
            exe.write_bytes(b"#!/bin/sh\n")
            exe.chmod(0o755)
            (core_dir / "core_manifest.json").write_text(
                json.dumps({"version": "2.0.0", "entrypoint": "maya-core", "probe_args": ["--version"]}),
                encoding="utf-8",
            )
            for wrong_out in ("maya-core 12.0.0\n", "maya-core 2.0.0-rc1\n", "maya-core 2.0.0.1\n"):
                with mock.patch.object(inst_mgr, "_run_binary_probe", return_value=wrong_out):
                    with self.assertRaises(inst_mgr.ModuleCheckError, msg=f"must reject {wrong_out!r} for 2.0.0"):
                        mgr.verify_core_dir(core_dir, version="2.0.0", entrypoint="maya-core", probe_binary=True)
            for good_out in ("maya-core 2.0.0\n", "maya-core v2.0.0 (linux)\n"):
                with mock.patch.object(inst_mgr, "_run_binary_probe", return_value=good_out):
                    res = mgr.verify_core_dir(core_dir, version="2.0.0", entrypoint="maya-core", probe_binary=True)
                    self.assertTrue(res["_probe_outcome"]["ok"])
                    self.assertEqual(res["_probe_outcome"]["verified_ids"], ["2.0.0"])

            # 2) Legacy module-only bundle with configured fallback core_binary probes each module ONCE (no duplicate)!
            seed, pub = crypto.generate_ed25519_keypair(force_pure_python=True)
            plat = ri.current_platform_id()
            mod_zip = root / "mod_q4.zip"
            man_bytes = (REPO_ROOT / "maya_app" / "resources" / "models" / "qwen4moe" / "manifest.json").read_bytes()
            with zipfile.ZipFile(mod_zip, "w") as zf:
                zf.writestr("modules/qwen4moe/manifest.json", man_bytes)
                zf.writestr("modules/qwen4moe/maya-model-qwen4moe.so", b"\x7fELF\x02\x01\x01\x00" + b"\x00" * 56)
            m_raw = mod_zip.read_bytes()
            idx_u = {
                "schema": 1,
                "platform": plat,
                "repo": repo_identity.CANONICAL_REPO_SLUG,
                "public_key": pub.hex(),
                "modules": {
                    "qwen4moe": {
                        "latest": "2.0.0",
                        "2.0.0": {"filename": "maya-module-qwen4moe-2.0.0.zip", "sha256": hashlib.sha256(m_raw).hexdigest(), "size": len(m_raw)},
                    }
                },
            }
            idx_s = crypto.sign_index(idx_u, seed, force_pure_python=True)

            fallback_bin = root / "fallback-maya-core"
            fallback_bin.write_bytes(b"#!/bin/sh\n")
            fallback_bin.chmod(0o755)
            mgr_mod = inst_mgr.InstallManager(root / "data_mod", public_key=pub, production=False, core_binary=fallback_bin)
            bundle_mod = mgr_mod.create_bundle(
                root / "legacy_mod_only.zip",
                idx_s,
                {("module", "qwen4moe", "2.0.0"): mod_zip},
                public_key=pub,
                module_versions={"qwen4moe": ["2.0.0"]},
            )
            probe_calls: List[Tuple[Path, str]] = []

            def _fake_mod_probe(core_b: Path, m_dir: Path, **kw: Any) -> None:
                probe_calls.append((core_b, str(kw.get("expected_module_id") or "")))

            with mock.patch.object(inst_mgr, "_run_native_module_check_probe", side_effect=_fake_mod_probe):
                bres = mgr_mod.install_from_bundle(bundle_mod, public_key=pub, probe_binary=True)
            self.assertEqual(len(probe_calls), 1, f"probe_results: expected exactly 1 module probe, got {probe_calls}")
            self.assertIsNotNone(bres.probe_results)
            assert bres.probe_results is not None
            self.assertEqual(len(bres.probe_results["executed_commands"]), len(probe_calls))
            self.assertEqual(bres.probe_results["verified_modules"], ["qwen4moe"])


if __name__ == "__main__":
    unittest.main()
