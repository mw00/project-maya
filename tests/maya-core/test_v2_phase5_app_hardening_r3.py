# SPDX-License-Identifier: Apache-2.0
# Spec: docs/maya-core/spec/modules.md
"""Adversarial R3 regression suite closing EVERY residual P0, P1, and P2 finding
from the Round 2 independent re-audit.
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
import re
import shutil
import socket
import struct
import subprocess
import sys
import tarfile
import tempfile
import threading
import time
import unittest
import zipfile
import zlib
from pathlib import Path
from typing import Any, Mapping, Sequence
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from maya_app import cli, config_store, launch, paths, pricing, registry, resources
from maya_app.chat.dialects import NemoChonkDialect
from maya_app.install import bootstrap, crypto, downloader, manager, release_index, repo_identity
from maya_app.serve import engine_process, http_server, models_control, supervisor, web_api
from maya_app.tok import gguf_loader
from maya_app.tok.bpe import ByteLevelBPETokenizer, PreTokRule, apply_pretok_rules


def _make_minimal_gguf(arch: str = "qwen4moe") -> bytes:
    key = b"general.architecture"
    val = arch.encode("utf-8")
    buf = bytearray()
    buf += b"GGUF"
    buf += struct.pack("<IQQ", 3, 0, 1)
    buf += struct.pack("<Q", len(key)) + key
    buf += struct.pack("<I", 8)
    buf += struct.pack("<Q", len(val)) + val
    return bytes(buf)


def _make_png_1x1(rgb: tuple[int, int, int] = (12, 34, 56)) -> bytes:
    def _chunk(ctype: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(ctype + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + ctype + data + struct.pack(">I", crc)

    ihdr = struct.pack(">IIBBBBB", 1, 1, 8, 2, 0, 0, 0)
    idat = zlib.compress(b"\x00" + bytes(rgb))
    return b"\x89PNG\r\n\x1a\n" + _chunk(b"IHDR", ihdr) + _chunk(b"IDAT", idat) + _chunk(b"IEND", b"")


def _http_req(
    port: int,
    method: str,
    path: str,
    *,
    body: Any = None,
    raw_body: bytes | None = None,
    headers: dict[str, str] | None = None,
    host_header: str | None = None,
    host: str = "127.0.0.1",
) -> tuple[int, dict[str, str], bytes]:
    hdrs = dict(headers or {})
    if host_header is not None:
        hdrs["Host"] = host_header
    payload: bytes | None = raw_body
    if body is not None:
        payload = json.dumps(body).encode("utf-8")
        hdrs.setdefault("Content-Type", "application/json")
    conn = http.client.HTTPConnection(host, port, timeout=10.0)
    try:
        if host_header is not None:
            conn.putrequest(method, path, skip_host=True)
            for k, v in hdrs.items():
                conn.putheader(k, v)
            if payload is not None:
                conn.putheader("Content-Length", str(len(payload)))
            conn.endheaders(payload)
        else:
            conn.request(method, path, body=payload, headers=hdrs)
        resp = conn.getresponse()
        raw = resp.read()
        out_hdrs = {k.lower(): v for k, v in resp.getheaders()}
        return resp.status, out_hdrs, raw
    finally:
        conn.close()


def _mint_session(
    port: int,
    *,
    cookie: str | None = None,
    api_key: str | None = None,
    control_api_key: str | None = None,
) -> tuple[str, str, str]:
    hdrs = {"Content-Type": "application/json", "X-Maya-Requested-With": "MayaUI"}
    if cookie:
        hdrs["Cookie"] = cookie
    body: dict[str, Any] = {}
    if api_key:
        body["api_key"] = api_key
    if control_api_key:
        body["control_api_key"] = control_api_key
    st, rh, raw = _http_req(port, "POST", "/api/session", body=body, headers=hdrs)
    assert st == 200, f"session mint failed: {st} {raw!r}"
    doc = json.loads(raw.decode("utf-8"))
    set_cookie = rh.get("set-cookie", "").split(";", 1)[0]
    return doc["session_token"], doc["csrf_token"], set_cookie


def _make_full_web_dir(base: Path) -> Path:
    src_web = REPO_ROOT / "maya_app" / "web"
    dst_web = base / "web"
    shutil.copytree(src_web, dst_web)
    return dst_web


def _make_signed_v2_fixture(
    work: Path,
    *,
    version: str = "2.0.0",
    platform: str | None = None,
    priv_key: Any = None,
    pub_key: Any = None,
    core_payload: bytes = b"#!/bin/sh\necho 'packs: cpu'\nexit 0\n",
    pack_id: str = "cuda12",
    pack_abi_major: int = 1,
    include_pack_manifest: bool = True,
    module_ids: Sequence[str] = ("qwen4moe",),
    extra_url_base: str = "https://github.com/mw00/MayaEngine/releases/download/v2.0.0",
    include_compat_maps: bool = True,
) -> dict[str, Any]:
    plat = platform or release_index.current_platform_id()
    if priv_key is None or pub_key is None:
        priv_key, pub_key = crypto.generate_ed25519_keypair(force_pure_python=True)

    art_dir = work / f"arts_{version}_{abs(hash(extra_url_base)) % 10000}"
    art_dir.mkdir(parents=True, exist_ok=True)

    # Core archive
    core_tar = art_dir / f"maya-core-{version}-{plat}.tar.gz"
    exe_name = "maya-core.exe" if plat.startswith("windows") else "maya-core"
    core_manifest = {
        "schema": 1,
        "version": version,
        "engine_abi_major": 1,
        "entrypoint": exe_name,
    }
    with tarfile.open(core_tar, "w:gz") as tf:
        ti = tarfile.TarInfo(exe_name)
        ti.size = len(core_payload)
        ti.mode = 0o755
        tf.addfile(ti, io.BytesIO(core_payload))
        cm_b = json.dumps(core_manifest).encode("utf-8")
        ti2 = tarfile.TarInfo("core_manifest.json")
        ti2.size = len(cm_b)
        ti2.mode = 0o644
        tf.addfile(ti2, io.BytesIO(cm_b))
    core_sha = hashlib.sha256(core_tar.read_bytes()).hexdigest()

    # Pack archive
    pack_tar = art_dir / f"maya-pack-{pack_id}-{version}-{plat}.tar.gz"
    lib_name = f"maya_backend_{pack_id.split('-')[0]}.dll" if plat.startswith("windows") else f"libmaya_backend_{pack_id.split('-')[0]}.so"
    lib_bytes = f"PACK-{pack_id}-{version}".encode("utf-8")
    with tarfile.open(pack_tar, "w:gz") as tf:
        ti = tarfile.TarInfo(lib_name)
        ti.size = len(lib_bytes)
        ti.mode = 0o755
        tf.addfile(ti, io.BytesIO(lib_bytes))
        if include_pack_manifest:
            pm = {
                "schema": 1,
                "id": pack_id,
                "version": version,
                "backend_abi_major": pack_abi_major,
                "library": lib_name,
            }
            pm_b = json.dumps(pm).encode("utf-8")
            ti2 = tarfile.TarInfo("pack_manifest.json")
            ti2.size = len(pm_b)
            ti2.mode = 0o644
            tf.addfile(ti2, io.BytesIO(pm_b))
    pack_sha = hashlib.sha256(pack_tar.read_bytes()).hexdigest()

    # Module archives (full 6-model production catalogue, L1 P0-05)
    all_cat_mods = list(dict.fromkeys(list(module_ids) + list(release_index.IN_SCOPE_MODELS)))
    mod_entries: dict[str, Any] = {}
    mod_paths: dict[str, Path] = {}
    for mid in all_cat_mods:
        mtar = art_dir / f"maya-mod-{mid}-{version}-{plat}.tar.gz"
        mlib_name = f"maya-model-{mid}.dll" if plat.startswith("windows") else f"maya-model-{mid}.so"
        mlib_bytes = b"\x7fELFstub-mod"
        cspec = next(e for e in release_index.PRODUCTION_CATALOGUE_DOC["models"] if e["id"] == mid)
        mmanifest = {
            "schema": 1,
            "id": mid,
            "display_name": mid,
            "version": version,
            "module_version": cspec["module_version"],
            "build_id": f"{version}-r3-{mid}",
            "module_abi": {"major": 1, "minor": 0},
            "formats": list(cspec["formats"]),
            "gguf_architecture": list(cspec["gguf_architecture"]),
            "hf_model_types": list(cspec["hf_model_types"]),
            "library": mlib_name,
        }
        mb = json.dumps(mmanifest).encode("utf-8")
        with tarfile.open(mtar, "w:gz") as tf:
            ti = tarfile.TarInfo("manifest.json")
            ti.size = len(mb)
            ti.mode = 0o644
            tf.addfile(ti, io.BytesIO(mb))
            ti2 = tarfile.TarInfo(mlib_name)
            ti2.size = len(mlib_bytes)
            ti2.mode = 0o755
            tf.addfile(ti2, io.BytesIO(mlib_bytes))
        msha = hashlib.sha256(mtar.read_bytes()).hexdigest()
        mod_entries[mid] = {
            "latest": version,
            version: {
                "version": version,
                "url": f"{extra_url_base}/{mtar.name}",
                "sha256": msha,
                "size": mtar.stat().st_size,
            },
        }
        mod_paths[mid] = mtar

    # Signed Maya App archive (mandatory in production schema 2 indexes, P0-04)
    from maya_app.resources import REQUIRED_APP_PYTHON_MODULES, REQUIRED_LOCALE_FILES, REQUIRED_MODEL_MANIFESTS, REQUIRED_WEB_RESOURCES

    app_tar = art_dir / f"maya-app-{version}.tar.gz"
    with tarfile.open(app_tar, "w:gz") as tf:
        def _add_bytes(arcname: str, data: bytes) -> None:
            ti_a = tarfile.TarInfo(arcname)
            ti_a.size = len(data)
            ti_a.mode = 0o644
            tf.addfile(ti_a, io.BytesIO(data))

        _custom_py = {
            "__init__.py": f'__version__ = "{version}"\n'.encode("utf-8"),
            "launch.py": b"def main(argv=None): return 0\n",
            "cli.py": b"def main(argv=None): return 0\n",
            "install/manager.py": b"class InstallManager: pass\n",
            "resources/__init__.py": b"REQUIRED_WEB_RESOURCES = ()\n",
            "serve/http_server.py": b"def create_server(*a, **kw): pass\n",
        }
        for mod_rel in REQUIRED_APP_PYTHON_MODULES:
            _add_bytes(f"maya_app/{mod_rel}", _custom_py.get(mod_rel, b"# stub module\n"))
        for mid_req in REQUIRED_MODEL_MANIFESTS:
            _add_bytes(f"maya_app/resources/models/{mid_req}/manifest.json", json.dumps({"id": mid_req}).encode("utf-8"))
        for wrel in REQUIRED_WEB_RESOURCES:
            wbytes = f'const _v = x || "v{version}";\n'.encode("utf-8") if wrel == "settings.js" else b"/* asset */\n"
            _add_bytes(f"maya_app/web/{wrel}", wbytes)
        for lf in REQUIRED_LOCALE_FILES:
            _add_bytes(f"maya_app/locales/{lf}", b'{"nav.models":"Models"}\n')
    app_sha = hashlib.sha256(app_tar.read_bytes()).hexdigest()

    rel_entry: dict[str, Any] = {
        "core": version,
        "app": version,
        "packs": [pack_id] if include_compat_maps else [],
        "modules": {mid: version for mid in all_cat_mods} if include_compat_maps else {},
        "platform": plat,
    }
    raw_idx = {
        "schema": release_index.RELEASE_INDEX_SCHEMA_VERSION,
        "dry_run": False,
        "channel": "production",
        "module_abi": {"major": 1, "minor": 0},
        "backend_abi_major": 1,
        "abi_semver": "1.0.0",
        "repo": repo_identity.CANONICAL_REPO_SLUG,
        "repo_id": repo_identity.OFFICIAL_REPO_ID if hasattr(repo_identity, "OFFICIAL_REPO_ID") else 1407997858,
        "platform": plat,
        "version": version,
        "latest": version,
        "releases": {version: rel_entry},
        "app": {
            "latest": version,
            version: {
                "version": version,
                "url": f"{extra_url_base}/{app_tar.name}",
                "sha256": app_sha,
                "size": app_tar.stat().st_size,
            },
        },
        "core": {
            "latest": version,
            version: {
                "version": version,
                "url": f"{extra_url_base}/{core_tar.name}",
                "sha256": core_sha,
                "size": core_tar.stat().st_size,
                "entrypoint": exe_name,
                "engine_abi_major": 1,
            },
        },
        "packs": {
            pack_id: {
                "latest": version,
                version: {
                    "version": version,
                    "url": f"{extra_url_base}/{pack_tar.name}",
                    "sha256": pack_sha,
                    "size": pack_tar.stat().st_size,
                    "backend_abi_major": pack_abi_major,
                },
            }
        },
        "modules": mod_entries,
    }
    signed_idx = crypto.sign_index(raw_idx, priv_key, key_id="maya-release-v2", force_pure_python=True)
    artifact_paths: dict[Any, Path] = {
        ("core", "core", version): core_tar,
        ("app", "app", version): app_tar,
        ("pack", pack_id, version): pack_tar,
    }
    for mid, mp in mod_paths.items():
        artifact_paths[("module", mid, version)] = mp

    return {
        "priv": priv_key,
        "pub": pub_key,
        "index": signed_idx,
        "artifact_paths": artifact_paths,
        "core_tar": core_tar,
        "app_tar": app_tar,
        "pack_tar": pack_tar,
        "mod_paths": mod_paths,
        "platform": plat,
        "version": version,
    }


class _MockEngine:
    def __init__(self, model_id: str = "qwen4moe", *, reply_toks: Sequence[int] = (10, 2), fail_start: bool = False) -> None:
        self.model_id = model_id
        self.reply_toks = list(reply_toks)
        self.fail_start = fail_start
        self.is_running = not fail_start
        self.max_context = 32768
        self.parallel = 2
        self.info = {"model": model_id, "api_key": "CANARY_ENGINE_SECRET_777"}
        self.seen_requests: list[engine_process.GenerationRequest] = []
        self.closed = False
        self.vision_calls = 0

    def start(self) -> engine_process.ReadyHandshake:
        if self.fail_start:
            raise engine_process.EngineError("CANARY_ENGINE_ERR_PATH=/root/secret/key.pem")
        self.is_running = True
        return engine_process.ReadyHandshake(max_context=self.max_context, parallel=self.parallel, can_stop=True, can_pause=True)

    def close(self) -> None:
        self.closed = True
        self.is_running = False

    def health(self) -> dict[str, Any]:
        return {
            "status": "ok" if self.is_running else "stopped",
            "running": self.is_running,
            "max_context": self.max_context,
            "parallel": self.parallel,
            "active_slots": 0,
            "secret_field": "CANARY_HEALTH_SECRET_888",
        }

    def count_image_tokens(self, w: int, h: int, rgb: bytes) -> int:
        self.vision_calls += 1
        return 17

    def generate(self, req: engine_process.GenerationRequest, *, slot_timeout: float = 10.0) -> Any:
        self.seen_requests.append(req)
        toks = list(self.reply_toks)

        class _H:
            rid = 1
            slot_id = 0

            def __init__(self) -> None:
                self.finished = threading.Event()
                self.stopped = False

            def stop(self) -> None:
                self.stopped = True
                self.finished.set()

            def iter_events(self, timeout: float = 10.0):
                for t in toks:
                    if self.stopped:
                        break
                    yield engine_process.EngineEvent(kind="tok", token_id=t)
                self.finished.set()
                yield engine_process.EngineEvent(
                    kind="done",
                    done=engine_process.DoneStats(
                        generated=len(toks),
                        prompt_tokens=len(req.prompt_ids),
                        prompt_ms=5.0,
                        decode_ms=10.0,
                        finish="stop",
                    ),
                )

        return _H()


class _WordTok:
    """Deterministic word-level tokenizer matching TokenizerAdapter interface."""

    def __init__(self) -> None:
        self.eos_ids = (2,)
        self.think_end_id = 4

    def encode(self, text: str) -> list[int]:
        return [100 + (i % 900) for i, _w in enumerate(text.split())] or [100]

    def decode(self, ids: Sequence[int]) -> str:
        return "hi" if 10 in ids else ""

    def decode_piece(self, tid: int) -> str:
        return "hi" if tid == 10 else ""

    def decode_token(self, tid: int) -> str:
        return "hi" if tid == 10 else ""


class TestP006ImmutableMetadataAndVerification(unittest.TestCase):
    def setUp(self) -> None:
        for patcher in (
            mock.patch.object(manager.InstallManager, "_detect_gpu_vendors", return_value={"cuda"}),
            mock.patch.object(manager.InstallManager, "_detect_cuda_pack", return_value="cuda13"),
            mock.patch.object(manager.InstallManager, "_linux_rocm_available", return_value=True),
        ):
            patcher.start()
            self.addCleanup(patcher.stop)
    def test_same_payload_reinstall_from_new_source_and_historic_key_reuse_preserve_metadata(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            fx1 = _make_signed_v2_fixture(
                root / "src1",
                version="2.0.0",
                extra_url_base="https://github.com/mw00/MayaEngine/releases/download/v2.0.0-a",
            )
            fx2 = _make_signed_v2_fixture(
                root / "src2",
                version="2.0.0",
                priv_key=fx1["priv"],
                pub_key=fx1["pub"],
                extra_url_base="https://github.com/mw00/MayaEngine/releases/download/v2.0.0-b",
            )
            mgr = manager.InstallManager(root / "data", public_key=fx1["pub"], production=True, force_pure_python_crypto=True)
            b1 = mgr.create_bundle(root / "b1.zip", fx1["index"], fx1["artifact_paths"], core_versions=["2.0.0"], pack_versions={"cuda12": ["2.0.0"]}, module_versions={m: ["2.0.0"] for m in release_index.IN_SCOPE_MODELS})
            b2 = mgr.create_bundle(root / "b2.zip", fx2["index"], fx2["artifact_paths"], core_versions=["2.0.0"], pack_versions={"cuda12": ["2.0.0"]}, module_versions={m: ["2.0.0"] for m in release_index.IN_SCOPE_MODELS})

            mgr.install_from_bundle(b1, public_key=fx1["pub"], probe_binary=False)
            active1 = json.loads((root / "data" / "active_release.json").read_text(encoding="utf-8"))
            key1 = active1["release_key"]
            meta1_path = mgr.release_meta_path(key1)
            meta1_bytes_before = meta1_path.read_bytes()

            mgr.install_from_bundle(b2, public_key=fx1["pub"], probe_binary=False)
            active2 = json.loads((root / "data" / "active_release.json").read_text(encoding="utf-8"))
            key2 = active2["release_key"]
            self.assertNotEqual(key1, key2, "reinstalling identical payload from new source must allocate a distinct content-addressed key")
            self.assertEqual(meta1_path.read_bytes(), meta1_bytes_before, "previous metadata snapshot must remain immutable")
            self.assertEqual(active2.get("previous_release_key"), key1)

            # Rollback restores exact first snapshot cleanly
            rb = mgr.rollback_release(probe_binary=False)
            self.assertEqual(rb.release_key, key1)
            self.assertIsNotNone(mgr.active_core_binary())
            self.assertIsNotNone(mgr.active_discovery_dir)

            # Tamper metadata -> ALL readers fail closed!
            tampered = json.loads(meta1_path.read_text(encoding="utf-8"))
            tampered["source"] = "tampered-source"
            meta1_path.write_text(json.dumps(tampered), encoding="utf-8")
            self.assertIsNone(mgr.active_core_binary())
            with self.assertRaises(manager.InstallError):
                _ = mgr.active_discovery_dir

    def test_direct_install_pack_requires_complete_signed_record(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            fx = _make_signed_v2_fixture(root / "src")
            mgr = manager.InstallManager(root / "data", public_key=fx["pub"], production=True, force_pure_python_crypto=True)
            with self.assertRaises((manager.InstallError, ValueError, TypeError)):
                mgr.install_pack({"packs": {"cpu": {"2.0.0": {"url": "https://github.com/mw00/MayaEngine/releases/download/v2.0.0/p.tar.gz", "sha256": "0" * 64}}}}, "cpu", "2.0.0")

    def test_repair_move_restores_backup_if_second_move_fails(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            fx = _make_signed_v2_fixture(root / "src")
            mgr = manager.InstallManager(root / "data", public_key=fx["pub"], production=True, force_pure_python_crypto=True)
            b1 = mgr.create_bundle(root / "b1.zip", fx["index"], fx["artifact_paths"], core_versions=["2.0.0"], pack_versions={"cuda12": ["2.0.0"]}, module_versions={m: ["2.0.0"] for m in release_index.IN_SCOPE_MODELS})
            mgr.install_from_bundle(b1, public_key=fx["pub"], probe_binary=False)
            active = json.loads((root / "data" / "active_release.json").read_text(encoding="utf-8"))
            rel_dir = Path(active["release_dir"])
            sentinel = rel_dir / "sentinel.txt"
            sentinel.write_text("keep-me", encoding="utf-8")
            stage_dir = root / "data" / "releases" / ".stage-fake"
            stage_dir.mkdir(parents=True)
            (stage_dir / "new.txt").write_text("new", encoding="utf-8")

            orig_replace = os.replace
            calls = {"n": 0}

            def _fail_second_replace(src: Any, dst: Any) -> None:
                calls["n"] += 1
                if calls["n"] == 2:
                    raise OSError("simulated second move failure")
                orig_replace(src, dst)

            with mock.patch("os.replace", side_effect=_fail_second_replace):
                with self.assertRaises(OSError):
                    mgr._promote_staged_release_dir_locked(stage_dir, rel_dir, {"files": {"other.bin": {"sha256": "0" * 64, "size": 1}}})
            self.assertTrue(sentinel.is_file(), "original directory must be restored when second move fails")


class TestP008BootstrapIPv6AndDryRun(unittest.TestCase):
    def test_bootstrap_requires_model_acquisition_and_rejects_wrong_quant(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            fx = _make_signed_v2_fixture(root / "src")
            data_dir = root / "data"
            mgr = manager.InstallManager(data_dir, public_key=fx["pub"], production=True, force_pure_python_crypto=True)
            b1 = mgr.create_bundle(root / "b1.zip", fx["index"], fx["artifact_paths"], core_versions=["2.0.0"], pack_versions={"cuda12": ["2.0.0"]}, module_versions={m: ["2.0.0"] for m in release_index.IN_SCOPE_MODELS})

            p = paths.resolve_paths(data_dir=data_dir)
            opts = bootstrap.BootstrapOptions(
                paths=p,
                from_bundle=b1,
                public_key=fx["pub"],
                model_id="qwen4moe",
                quant_id="IQ2_M",
                probe_binary=False,
            )
            res = bootstrap.BootstrapRunner().run(opts)
            self.assertFalse(res.ok, "bootstrap must fail when model is selected without model_dir or usable config")

            mdir = root / "models"
            mdir.mkdir()
            (mdir / "Qwen4-35B-A3B-Q8_0.gguf").write_bytes(_make_minimal_gguf("qwen4moe"))
            opts_bad_q = bootstrap.BootstrapOptions(
                paths=p,
                from_bundle=b1,
                public_key=fx["pub"],
                model_id="qwen4moe",
                quant_id="IQ2_M",
                model_dir=mdir,
                probe_binary=False,
            )
            res_q = bootstrap.BootstrapRunner().run(opts_bad_q)
            self.assertFalse(res_q.ok, "bootstrap must reject model_dir that does not match requested quant_id")

    def test_live_ipv6_loopback_listener_and_hmac_health_proof(self) -> None:
        try:
            s = socket.socket(socket.AF_INET6, socket.SOCK_STREAM)
            s.bind(("::1", 0))
            s.close()
        except OSError:
            self.skipTest("IPv6 ::1 loopback unavailable in kernel")

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            web_dir = _make_full_web_dir(root)
            eng = _MockEngine("qwen4moe")
            tok = _WordTok()
            srv = http_server.create_server(
                eng,  # type: ignore[arg-type]
                host="::1",
                port=0,
                model_id="qwen4moe",
                tokenizer=tok,  # type: ignore[arg-type]
                web_dir=web_dir,
                models_dir=root / "models",
                library_file=root / "library.json",
                release_key="rel-ipv6-test",
                instance_token="hmac-secret-test-key",
            )
            self.assertEqual(srv.address_family, socket.AF_INET6)
            with srv:
                port = srv.bound_port
                challenge = "nonce-123456"
                conn = http.client.HTTPConnection("::1", port, timeout=5.0)
                conn.request(
                    "GET",
                    "/health",
                    headers={
                        "Host": f"[::1]:{port}",
                        "X-Maya-Instance-Challenge": challenge,
                    },
                )
                resp = conn.getresponse()
                doc = json.loads(resp.read().decode("utf-8"))
                conn.close()
                self.assertEqual(resp.status, 200)
                self.assertNotIn("instance_token", doc)
                self.assertIs(doc.get("ui_ready"), True)
                self.assertIs(doc.get("model_loaded"), True)
                self.assertEqual(doc.get("release_key"), "rel-ipv6-test")
                expected_proof = launch.compute_instance_challenge_proof(
                    "hmac-secret-test-key",
                    challenge=challenge,
                    pid=os.getpid(),
                    release_key="rel-ipv6-test",
                )
                self.assertEqual(doc.get("instance_proof"), expected_proof)

    def test_populated_dry_run_is_strictly_inspection_only(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            with mock.patch("subprocess.run", side_effect=AssertionError("native probe must NEVER run during --dry-run")):
                rc = launch.main(["--data-dir", str(root / "data"), "--dry-run"])
            self.assertIn(rc, (0, 1, 2))
            # Verify wizard subcommand parses --dry-run cleanly without running native probes
            with mock.patch("subprocess.run", side_effect=AssertionError("native probe must NEVER run during wizard --dry-run")):
                rc_wiz = launch.main(["wizard", "--data-dir", str(root / "data"), "--dry-run", "--headless"])
            self.assertIn(rc_wiz, (0, 1, 2))


class TestP001PathsAndProdBinaryVerification(unittest.TestCase):
    def test_single_path_resolution_does_not_shift_config_dir(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            custom_data = Path(td) / "custom-data"
            p1 = paths.resolve_paths(data_dir=custom_data)
            p2 = paths.resolve_paths(data_dir=p1.data_dir)
            self.assertEqual(p1.data_dir, p2.data_dir)
            self.assertEqual(p1.config_dir, p2.config_dir)

    def test_production_core_bin_override_rejected_without_dev_opt_in(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            fake_bin = root / "rogue-maya-core"
            fake_bin.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
            fake_bin.chmod(0o755)
            model_file = root / "qwen4.gguf"
            model_file.write_bytes(_make_minimal_gguf("qwen4moe"))
            rc = cli.main([
                "--data-dir", str(root / "data"),
                "--core-bin", str(fake_bin),
                "serve",
                "--model-path", str(model_file),
            ])
            self.assertNotEqual(rc, 0, "unverified --core-bin must be rejected in production mode")


class TestP004P005P007InstallSecurity(unittest.TestCase):
    def setUp(self) -> None:
        for patcher in (
            mock.patch.object(manager.InstallManager, "_detect_gpu_vendors", return_value={"cuda"}),
            mock.patch.object(manager.InstallManager, "_detect_cuda_pack", return_value="cuda13"),
            mock.patch.object(manager.InstallManager, "_linux_rocm_available", return_value=True),
        ):
            patcher.start()
            self.addCleanup(patcher.stop)
    def test_missing_pack_manifest_and_empty_compat_maps_and_extra_zip_members_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            fx_no_pm = _make_signed_v2_fixture(root / "no_pm", include_pack_manifest=False)
            mgr1 = manager.InstallManager(root / "d1", public_key=fx_no_pm["pub"], production=True, force_pure_python_crypto=True)
            b_no_pm = mgr1.create_bundle(root / "no_pm.zip", fx_no_pm["index"], fx_no_pm["artifact_paths"], core_versions=["2.0.0"], pack_versions={"cuda12": ["2.0.0"]}, module_versions={m: ["2.0.0"] for m in release_index.IN_SCOPE_MODELS})
            with self.assertRaises(manager.InstallError):
                mgr1.install_from_bundle(b_no_pm, public_key=fx_no_pm["pub"], probe_binary=False)

            fx_empty = _make_signed_v2_fixture(root / "empty_compat", include_compat_maps=False)
            mgr2 = manager.InstallManager(root / "d2", public_key=fx_empty["pub"], production=True, force_pure_python_crypto=True)
            with self.assertRaises(Exception):
                mgr2.verify_index(fx_empty["index"], public_key=fx_empty["pub"])

            fx_ok = _make_signed_v2_fixture(root / "ok")
            mgr3 = manager.InstallManager(root / "d3", public_key=fx_ok["pub"], production=True, force_pure_python_crypto=True)
            b_ok = mgr3.create_bundle(root / "ok.zip", fx_ok["index"], fx_ok["artifact_paths"], core_versions=["2.0.0"], pack_versions={"cuda12": ["2.0.0"]}, module_versions={m: ["2.0.0"] for m in release_index.IN_SCOPE_MODELS})
            b_extra = root / "extra.zip"
            shutil.copy2(b_ok, b_extra)
            with zipfile.ZipFile(b_extra, "a") as zf:
                zf.writestr("sneaky_extra.bin", b"unrequested")
            with self.assertRaises(manager.BundleError):
                mgr3.verify_bundle(b_extra, public_key=fx_ok["pub"])
            with self.assertRaises(manager.BundleError):
                mgr3.install_from_bundle(b_extra, public_key=fx_ok["pub"], probe_binary=False)

    def test_post_assembly_module_check_hook_wired_on_production_bundle(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            fx = _make_signed_v2_fixture(root / "src")
            mgr = manager.InstallManager(root / "data", public_key=fx["pub"], production=True, force_pure_python_crypto=True)
            b1 = mgr.create_bundle(root / "b1.zip", fx["index"], fx["artifact_paths"], core_versions=["2.0.0"], pack_versions={"cuda12": ["2.0.0"]}, module_versions={m: ["2.0.0"] for m in release_index.IN_SCOPE_MODELS})
            called_with: list[tuple[Any, Any]] = []

            def _hook(kind: str, item_id: str, ver: str, stage_dir: Path) -> bool:
                called_with.append((kind, item_id))
                return True

            mgr.install_from_bundle(
                b1,
                public_key=fx["pub"],
                probe_binary=False,
                run_native_module_check=False,
                module_check_hook=_hook,
            )
            self.assertTrue(any(k == "module" and mid == "qwen4moe" for k, mid in called_with))

    def test_p007_signed_asset_url_binding_and_dev_root_guard(self) -> None:
        allowed_url = "https://github.com/mw00/MayaEngine/releases/download/v2.0.0/maya-core.tar.gz"
        validator = repo_identity.make_signed_asset_url_validator([allowed_url])
        validator(allowed_url)
        with self.assertRaises(repo_identity.RepoIdentityError):
            validator("https://evil.example.com/maya-core.tar.gz")
        with self.assertRaises(repo_identity.RepoIdentityError):
            validator("https://github.com/mw00/MayaEngine/releases/download/v2.0.0/other.tar.gz")

        live_default = paths.resolve_paths().data_dir
        err = repo_identity.guard_isolated_dev_root(data_dir=live_default, has_dev_overrides=True)
        self.assertIsNotNone(err, "custom dev overrides on live default user data root must be refused")


class TestP0S1P0S2P106ServerHardening(unittest.TestCase):
    def _start_server(
        self,
        root: Path,
        *,
        eng: _MockEngine | None = None,
        api_key: str | None = None,
        control_api_key: str | None = None,
    ) -> tuple[http_server.MayaHTTPServer, int, Path, Path]:
        web_dir = _make_full_web_dir(root)
        cfg_dir = root / "configs"
        models_dir = root / "models"
        cfg_dir.mkdir(exist_ok=True)
        models_dir.mkdir(exist_ok=True)
        w1 = models_dir / "Qwen4-35B-A3B-Q4_K_M.gguf"
        w2 = models_dir / "Qwen4-35B-A3B-IQ2_M.gguf"
        w1.write_bytes(_make_minimal_gguf("qwen4moe"))
        w2.write_bytes(_make_minimal_gguf("qwen4moe"))
        cfg1 = {
            "schema_version": 1,
            "model_id": "qwen4moe",
            "model_name": "Qwen4 Q4",
            "model_path": str(w1),
            "engine": "maya-core",
            "settings": {"ctx_max": 32768},
            "env": {"CANARY_SECRET_ENV_KEY_999": "CANARY_SECRET_ENV_VAL_888"},
        }
        cfg2 = {
            "schema_version": 1,
            "model_id": "qwen4moe",
            "model_name": "Qwen4 IQ2",
            "model_path": str(w2),
            "engine": "maya-core",
            "settings": {"ctx_max": 32768},
        }
        config_store.save_config(cfg_dir / "qwen4_a.json", cfg1)
        config_store.save_config(cfg_dir / "qwen4_b.json", cfg2)

        engine = eng or _MockEngine("qwen4moe")
        tok = _WordTok()
        init_spec = supervisor.ModelRuntimeSpec(
            model_id="qwen4moe",
            config_file="qwen4_a.json",
            model_path=str(w1),
            command=("maya-core", "--serve", "--model", str(w1)),
            config=cfg1,
        )
        srv = http_server.create_server(
            engine,  # type: ignore[arg-type]
            host="127.0.0.1",
            port=0,
            model_id="qwen4moe",
            tokenizer=tok,  # type: ignore[arg-type]
            web_dir=web_dir,
            configs_dir=cfg_dir,
            models_dir=models_dir,
            library_file=root / "library.json",
            settings_file=root / "settings.json",
            api_key=api_key,
            control_api_key=control_api_key,
            initial_spec=init_spec,
            active_config_file="qwen4_a.json",
        )
        srv.start_background()
        return srv, srv.bound_port, cfg_dir, models_dir

    def test_p0s1_strict_authority_csrf_and_zero_byte_bodyless_post(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            srv, port, _, _ = self._start_server(Path(td), api_key="api-key-123", control_api_key="ctrl-key-456")
            try:
                st, _, _ = _http_req(port, "OPTIONS", "/api/models", host_header=f"localhost:{port}")
                self.assertEqual(st, 403)
                st, _, _ = _http_req(port, "OPTIONS", "/api/models", headers={"Origin": f"http://localhost:{port}"})
                self.assertEqual(st, 403)

                st, _, _ = _http_req(port, "POST", "/models/unload", raw_body=b"", headers={"X-Maya-Requested-With": "MayaUI"})
                self.assertIn(st, (401, 403))

                # Inference API key + caller-declared X-Maya-Scope: control MUST be rejected (P0-S1)!
                st, _, _ = _http_req(
                    port,
                    "POST",
                    "/models/unload",
                    raw_body=b"",
                    headers={
                        "Authorization": "Bearer api-key-123",
                        "X-Maya-Scope": "control",
                        "Origin": f"http://127.0.0.1:{port}",
                    },
                )
                self.assertEqual(st, 403)

                # Session minted with inference api_key has inference scope ONLY and MUST be rejected on control endpoints!
                inf_tok, inf_csrf, inf_cookie = _mint_session(port, api_key="api-key-123")
                st, _, _ = _http_req(
                    port,
                    "POST",
                    "/models/unload",
                    raw_body=b"",
                    headers={
                        "X-Maya-Session": inf_tok,
                        "X-Maya-CSRF": inf_csrf,
                        "Cookie": inf_cookie,
                        "Origin": f"http://127.0.0.1:{port}",
                    },
                )
                self.assertEqual(st, 403)

                # Session minted with dedicated control_api_key grants control scope!
                st_tok, csrf, cookie = _mint_session(port, control_api_key="ctrl-key-456")
                auth_hdrs = {
                    "X-Maya-Session": st_tok,
                    "X-Maya-CSRF": csrf,
                    "Cookie": cookie,
                    "Origin": f"http://127.0.0.1:{port}",
                }
                st, _, _ = _http_req(port, "POST", "/models/unload", raw_body=b"{}", headers=auth_hdrs)
                self.assertEqual(st, 400)
                st, _, _ = _http_req(port, "POST", "/models/unload", raw_body=b"", headers=auth_hdrs)
                self.assertEqual(st, 200)
            finally:
                srv.stop()

    def test_p106_zero_secret_canary_leaks_and_p102_expected_revision(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            srv, port, cfg_dir, _ = self._start_server(root)
            try:
                bad_cfg = cfg_dir / "CANARY_BAD_FILE_555.json"
                bad_cfg.write_text('{"broken": "CANARY_BROKEN_VAL_666"', encoding="utf-8")

                st_tok, csrf, cookie = _mint_session(port, api_key="api-key-123")
                hdrs = {
                    "X-Maya-Session": st_tok,
                    "X-Maya-CSRF": csrf,
                    "Cookie": cookie,
                    "Origin": f"http://127.0.0.1:{port}",
                }

                st, _, raw = _http_req(port, "GET", "/api/models", headers=hdrs)
                self.assertEqual(st, 200)
                body_txt = raw.decode("utf-8")
                self.assertNotIn("CANARY_SECRET_ENV_KEY_999", body_txt)
                self.assertNotIn("CANARY_SECRET_ENV_VAL_888", body_txt)
                self.assertNotIn("CANARY_BROKEN_VAL_666", body_txt)

                models_doc = json.loads(body_txt)
                rev_a = next(m["revision"] for m in models_doc["models"] if m["file"] == "qwen4_a.json")

                st, _, raw = _http_req(
                    port,
                    "POST",
                    "/api/models/settings",
                    body={
                        "file": "qwen4_a.json",
                        "expected_revision": rev_a,
                        "dry_run": True,
                        "settings": {"layer_split": "--canary-raw-flag=CANARY_ARG_111"},
                    },
                    headers=hdrs,
                )
                self.assertEqual(st, 400)
                self.assertNotIn("CANARY_ARG_111", raw.decode("utf-8"))

                st, _, raw = _http_req(
                    port,
                    "POST",
                    "/api/models/settings",
                    body={"file": "qwen4_a.json", "dry_run": False, "settings": {"context": 16384}},
                    headers=hdrs,
                )
                self.assertEqual(st, 409)

                st, _, raw = _http_req(
                    port,
                    "POST",
                    "/api/models/settings",
                    body={
                        "file": "qwen4_a.json",
                        "expected_revision": rev_a,
                        "dry_run": False,
                        "settings": {"context": 16384, "env": {"CANARY_NEW_ENV_KEY_444": "CANARY_NEW_ENV_VAL_333"}},
                    },
                    headers=hdrs,
                )
                self.assertEqual(st, 200)
                txt = raw.decode("utf-8")
                self.assertNotIn("CANARY_NEW_ENV_KEY_444", txt)
                self.assertNotIn("CANARY_NEW_ENV_VAL_333", txt)
                self.assertNotIn("CANARY_SECRET_ENV_KEY_999", txt)

                st, _, raw = _http_req(
                    port,
                    "POST",
                    "/api/models/settings",
                    body={"file": "CANARY_BAD_FILE_555.json", "dry_run": True, "settings": {"context": 8192}},
                    headers=hdrs,
                )
                self.assertGreaterEqual(st, 400)
                self.assertNotIn("CANARY_BAD_FILE_555", raw.decode("utf-8"))
                self.assertNotIn("CANARY_BROKEN_VAL_666", raw.decode("utf-8"))
            finally:
                srv.stop()

    def test_p101_very_first_failed_model_switch_recovers_to_initial_spec(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            w1 = root / "m1.gguf"
            w2 = root / "m2.gguf"
            w1.write_bytes(_make_minimal_gguf("qwen4moe"))
            w2.write_bytes(_make_minimal_gguf("ik2"))

            started_specs: list[str] = []

            def _factory(spec: supervisor.ModelRuntimeSpec) -> _MockEngine:
                started_specs.append(spec.config_file)
                if spec.config_file == "m2.json":
                    return _MockEngine("ik2", fail_start=True)
                return _MockEngine(spec.model_id, fail_start=False)

            init_spec = supervisor.ModelRuntimeSpec(
                model_id="qwen4moe",
                config_file="m1.json",
                model_path=str(w1),
                command=("maya-core", "--serve", "--model", str(w1)),
                config={"model_path": str(w1)},
            )
            init_eng = _MockEngine("qwen4moe")
            sup = supervisor.EngineSupervisor(init_eng, engine_factory=_factory, initial_spec=init_spec)  # type: ignore[arg-type]
            bad_spec = supervisor.ModelRuntimeSpec(
                model_id="ik2",
                config_file="m2.json",
                model_path=str(w2),
                command=("maya-core", "--serve", "--model", str(w2)),
                config={"model_path": str(w2)},
            )
            with self.assertRaises(supervisor.SwitchError):
                sup.switch(bad_spec)
            self.assertEqual(sup.status().config_file, "m1.json")
            self.assertEqual(sup.status().model_path, str(w1))
            self.assertEqual(sup.status().phase, "ready")
            self.assertIn("m1.json", started_specs)

    def test_p0s2_leftover_token_identity_binding(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            models_dir = Path(td) / "models"
            models_dir.mkdir()
            lf = models_dir / "orphan.gguf"
            lf.write_bytes(b"GGUF-OLD-CONTENT")
            items = web_api.scan_leftover_files(models_dir, referenced_paths=set())
            self.assertEqual(len(items), 1)
            tok_id = items[0]["id"]
            ident = items[0]["identity"]
            lf.unlink()
            lf.write_bytes(b"GGUF-REPLACED-MUCH-LONGER-CONTENT-12345")
            with self.assertRaises(ValueError):
                web_api.delete_leftover_file(models_dir, "orphan.gguf", expected_identity=ident)
            self.assertTrue(lf.is_file(), "replaced file at same name must NOT be deleted using stale token")

    def test_p103_exact_per_image_start_pos_and_live_vision_probe(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            eng = _MockEngine("qwen4moe")
            srv, port, _, _ = self._start_server(root, eng=eng)
            try:
                b64 = base64.b64encode(_make_png_1x1()).decode("ascii")
                st_tok, csrf, cookie = _mint_session(port, api_key="api-key-123")
                hdrs = {
                    "X-Maya-Session": st_tok,
                    "X-Maya-CSRF": csrf,
                    "Cookie": cookie,
                    "Origin": f"http://127.0.0.1:{port}",
                }
                msgs = [
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": "alpha beta gamma delta"},
                            {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}},
                            {"type": "text", "text": "omega psi chi phi tau sigma"},
                        ],
                    }
                ]
                st, _, raw_cnt = _http_req(
                    port,
                    "POST",
                    "/api/count",
                    body={"messages": msgs, "enable_thinking": True},
                    headers=hdrs,
                )
                self.assertEqual(st, 200)
                cnt_doc = json.loads(raw_cnt.decode("utf-8"))
                self.assertEqual(len(cnt_doc["images"]), 1)
                img_rec = cnt_doc["images"][0]
                self.assertEqual(img_rec["tokens"], 17, "live exact engine vision probe must determine token count")
                self.assertTrue(img_rec["exact"])
                self.assertGreater(img_rec["start_pos"], 0)
                total_toks = cnt_doc.get("tokens") or cnt_doc.get("total_tokens") or cnt_doc.get("count") or 0
                self.assertLess(img_rec["start_pos"] + 17, total_toks, "image span must sit IN-PLACE before suffix text")

                st, _, _ = _http_req(
                    port,
                    "POST",
                    "/v1/chat/completions",
                    body={"model": "qwen4moe", "messages": msgs, "max_tokens": 4, "stream": False},
                    headers=hdrs,
                )
                self.assertEqual(st, 200)
                self.assertEqual(len(eng.seen_requests), 1)
                req = eng.seen_requests[0]
                self.assertIsNotNone(req.pictures_path)
                self.assertGreaterEqual(eng.vision_calls, 1, "live exact engine vision probe must be invoked")
            finally:
                srv.stop()


class TestP003P104P105P1S5P1C1P108(unittest.TestCase):
    def test_p003_glm53_flash_requires_n_exp_288_and_ik2_geometry(self) -> None:
        reg = registry.load_registry()
        with self.assertRaises(registry.OutOfScopeModelError):
            reg.select(
                "gguf",
                "glm53",
                {"glm53.block_count": 45, "glm53.expert_count": 256},
            )
        m = reg.select(
            "gguf",
            "glm53",
            {"glm53.block_count": 45, "glm53.expert_count": 288},
        )
        self.assertEqual(m.id, "glm53")
        with self.assertRaises(registry.RegistryError):
            registry.validate_model_variant(
                model_id="ik2",
                architecture="inkling2",
                metadata={"inkling2.block_count": 24},
                require_positive_evidence=True,
            )

    def test_p104_bpe_empty_nosplit_and_per_chunk_boundaries_and_added_token_attrs(self) -> None:
        tok_nosplit = ByteLevelBPETokenizer(
            vocab={chr(i): i for i in range(32, 127)},
            merges=[],
            pretokenize_rules=[],
        )
        self.assertEqual(tok_nosplit._pre_rules, ())
        chunks = apply_pretok_rules(
            "foo|bar",
            (
                PreTokRule(kind="split", pattern=re.compile(r"\|"), behavior="Removed"),
                PreTokRule(kind="split", pattern=re.compile(r"bar"), behavior="MergedWithPrevious"),
            ),
        )
        self.assertEqual(chunks, ["foo", "bar"])

        bad_hf = {
            "model": {"type": "BPE", "vocab": {"a": 0, "b": 1}, "merges": []},
            "pre_tokenizer": {"type": "ByteLevel", "use_regex": False},
            "added_tokens": [{"id": 2, "content": "<sp>", "special": True, "lstrip": True}],
        }
        with self.assertRaises(ValueError):
            gguf_loader.from_hf_json(bad_hf)

    def test_p105_quoted_tool_call_marker_never_splits_falsely(self) -> None:
        d = NemoChonkDialect()
        raw = '[TOOL_CALLS]write[ARGS]{"text": "literal [TOOL_CALLS]inner[ARGS]{} still inside string'
        for chunk_sz in (1, 7, 23, len(raw)):
            res = d.parse(raw, chunk_size=chunk_sz)
            self.assertEqual(res.tool_calls, [], f"quoted marker split falsely at chunk_size={chunk_sz}")
            self.assertIn("[TOOL_CALLS]", res.content)

    def test_p1s5_stream_hub_64mib_terminal_accounting_and_live_expiry(self) -> None:
        hub = http_server._ResumableStreamRegistry(max_total_bytes=4096, max_job_bytes=4096, ttl_s=0.15, max_live_ttl_s=0.15)
        job = hub.create(owner_id="u1")
        for _ in range(100):
            job.append({"d": "x" * 120})
            if job.truncated:
                break
        with hub._lock:
            self.assertLessEqual(hub._reserved_bytes, hub._max_total_bytes)
            self.assertGreaterEqual(hub._reserved_bytes, 0)
        # Wait past max_live_ttl_s WITHOUT calling prune -> live expiry timer must expire & reclaim bytes!
        time.sleep(0.35)
        with hub._lock:
            self.assertEqual(hub._reserved_bytes, 0)
            self.assertNotIn(job.job_id, hub._jobs)

    def test_p1c1_field_level_price_override_and_persistence_error(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            pfile = Path(td) / "prices.json"
            st = web_api.SavingsTracker(prices_path=pfile)
            st.update_prices({"qwen4moe": {"input_per_m": 1.25}})
            saved = json.loads(pfile.read_text(encoding="utf-8"))
            ov = saved.get("overrides", saved)
            self.assertIn("input_per_m", ov["qwen4moe"])
            self.assertNotIn("output_per_m", ov["qwen4moe"])

            pfile.write_text(
                json.dumps({"overrides": {"qwen4": {"input_per_m": 1.0}, "qwen4moe": {"input_per_m": 2.0}}}),
                encoding="utf-8",
            )
            with self.assertRaises(ValueError):
                web_api.SavingsTracker(prices_path=pfile)

    def test_p108_hy41_split_prefix_restricted_and_unrelated_partial_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            mgr = manager.InstallManager(root / "data")
            bad_dir = root / "bad_split"
            bad_dir.mkdir()
            (bad_dir / "Alpha-Model-00001-of-00002.gguf").write_bytes(b"GGUF" + b"\x00" * 32)
            (bad_dir / "Beta-Other-00002-of-00002.gguf").write_bytes(b"GGUF" + b"\x00" * 32)
            with self.assertRaises(manager.ModelImportError):
                mgr.import_model_dir(bad_dir, model_id="hy4")

            import struct as _struct

            k = b"general.architecture"
            v = b"hy4"
            hy4_gguf = b"GGUF" + _struct.pack("<IQQ", 3, 0, 1) + _struct.pack("<Q", len(k)) + k + _struct.pack("<IQ", 8, len(v)) + v
            good_dir = root / "good_hy41"
            good_dir.mkdir()
            f1 = good_dir / "Hy4.1-Flash-Maya-IQ2_M-00001-of-00002.gguf"
            f2 = good_dir / "Hy4.1-Flash-engram-00002-of-00002.gguf"
            f1.write_bytes(hy4_gguf)
            f2.write_bytes(hy4_gguf)
            res = mgr.import_model_dir(good_dir, model_id="hy4", commit=False)
            self.assertEqual(len(res["gguf_files"]), 2)

            h1 = hashlib.sha256(f1.read_bytes()).hexdigest()
            with self.assertRaises(manager.ModelImportError):
                mgr.import_model_dir(good_dir, model_id="hy4", approved_revisions={f1.name: [h1]}, commit=False)


class TestP1S3P1D3WebUiAndReadiness(unittest.TestCase):
    def test_p0d2_linux_installer_late_failure_rollback_and_ledger_only_uninstall(self) -> None:
        inst_script = REPO_ROOT / "packaging" / "linux" / "install.py"
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            payload = root / "payload"
            shutil.copytree(REPO_ROOT / "maya_app", payload / "app" / "maya_app")
            shutil.copy2(REPO_ROOT / "packaging" / "linux" / "MayaEngine.desktop", payload / "MayaEngine.desktop")
            shutil.copy2(REPO_ROOT / "maya_app" / "web" / "icon-512.png", payload / "maya-engine.png")

            prefix = root / "prefix"
            bin_dir = root / "bin"
            desk_dir = root / "desktop"
            r1 = subprocess.run(
                [sys.executable, str(inst_script), "--headless", "--json", "--payload-dir", str(payload), "--prefix", str(prefix), "--bin-dir", str(bin_dir), "--desktop-dir", str(desk_dir)],
                capture_output=True, text=True, check=False,
            )
            self.assertEqual(r1.returncode, 0, r1.stderr + r1.stdout)
            m1 = json.loads(r1.stdout)
            self.assertIn("owned_file_hashes", m1)
            old_maya_shim = (bin_dir / "maya").read_text(encoding="utf-8")

            user_file = prefix / "app" / "user_note.txt"
            user_file.write_text("do-not-delete-me", encoding="utf-8")
            bad_desk = root / "not_a_dir"
            bad_desk.write_text("blocker", encoding="utf-8")
            r_fail = subprocess.run(
                [sys.executable, str(inst_script), "--headless", "--payload-dir", str(payload), "--prefix", str(prefix), "--bin-dir", str(bin_dir), "--desktop-dir", str(bad_desk)],
                capture_output=True, text=True, check=False,
            )
            self.assertNotEqual(r_fail.returncode, 0)
            self.assertEqual((bin_dir / "maya").read_text(encoding="utf-8"), old_maya_shim)
            self.assertEqual(user_file.read_text(encoding="utf-8"), "do-not-delete-me")

            (prefix / "models").mkdir(exist_ok=True)
            (prefix / "models" / "my.gguf").write_bytes(b"GGUF")
            r_un = subprocess.run(
                [sys.executable, str(inst_script), "--uninstall", "--json", "--prefix", str(prefix)],
                capture_output=True, text=True, check=False,
            )
            self.assertEqual(r_un.returncode, 0, r_un.stderr + r_un.stdout)
            self.assertTrue(user_file.is_file())
            self.assertTrue((prefix / "models" / "my.gguf").is_file())

            r_un2 = subprocess.run(
                [sys.executable, str(inst_script), "--uninstall", "--prefix", str(prefix)],
                capture_output=True, text=True, check=False,
            )
            self.assertNotEqual(r_un2.returncode, 0, "uninstall without valid ledger must fail closed")

    def test_p1s3_p1d3_web_ui_upload_class_disconnect_and_incomplete_assets(self) -> None:
        chat_js = (REPO_ROOT / "maya_app" / "web" / "chat-view.js").read_text(encoding="utf-8")
        self.assertIn("me-file-input-hidden", chat_js)
        self.assertNotIn("display:none", chat_js.replace(" ", ""))
        settings_js = (REPO_ROOT / "maya_app" / "web" / "settings.js").read_text(encoding="utf-8")
        self.assertIn("clearSessionToken", settings_js)
        with tempfile.TemporaryDirectory() as td:
            incomplete_web = Path(td) / "web"
            incomplete_web.mkdir()
            (incomplete_web / "index.html").write_text("<html></html>", encoding="utf-8")
            srv = http_server.create_server(
                _MockEngine("qwen4moe"),  # type: ignore[arg-type]
                host="127.0.0.1",
                port=0,
                model_id="qwen4moe",
                web_dir=incomplete_web,
            )
            try:
                self.assertFalse(srv.ui_ready)
            finally:
                srv.server_close()


if __name__ == "__main__":
    unittest.main()
