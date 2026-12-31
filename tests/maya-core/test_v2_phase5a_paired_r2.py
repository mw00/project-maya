#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Phase 5A App Paired Product & Packaging Pass Round 2 regression suite.

Targeted regression coverage for all 18 findings (1 P0, 10 P1, 7 P2):
  P0: M1 (direct-child 6-module staging, production-catalogue.json, 3-arg root --module-check
          with live compiled C ELF stub E2E on Linux, reuse, upgrade, rollback, 0-subprocess readonly,
          standalone 5-arg A23, and monolithic built-in preservation)
  P1: A24, L1 P1-05, M2, C1, C2, C3, C4, C5, L1, L2
  P2: M3, C6, C7, T1, L3, L4, L5
"""

from __future__ import annotations

import base64
import copy
import dataclasses
import hashlib
import http.client
import importlib.machinery
import importlib.util
import io
import json
import os
import re
import shutil
import socket
import ssl
import struct
import subprocess
import sys
import tempfile
import textwrap
import threading
import time
import types
import unittest
import zipfile
from collections import Counter
from contextlib import redirect_stderr, redirect_stdout
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
_PY_REG_DIR = REPO_ROOT / "maya-core" / "python"
if str(_PY_REG_DIR) not in sys.path:
    sys.path.insert(0, str(_PY_REG_DIR))

from maya_app import cli, config_store, i18n, launch, paths as maya_paths, pricing, registry
from maya_app.install import bootstrap, catalog, crypto, downloader, gui, manager as inst_mgr, release_index as ri, repo_identity
from maya_app.paths import resolve_paths
from maya_app.resources import (
    REQUIRED_APP_PYTHON_MODULES,
    REQUIRED_LOCALE_FILES,
    REQUIRED_MODEL_MANIFESTS,
    REQUIRED_WEB_RESOURCES,
)
from maya_app.chat.dialects import (
    DS4Dialect,
    GLM53Dialect,
    Hy4Dialect,
    IK2Dialect,
    NemoChonkDialect,
    Qwen4MoEDialect,
)
from maya_app.chat.renderer import TemplateRenderError
from maya_app.serve import http_server, mcp
from maya_app.serve.engine_process import DoneStats, EngineEvent
from tools import check_legacy_retirement, export_release_catalogue, maya_core_release_pack


def _load_linux_install_module() -> Any:
    path = REPO_ROOT / "packaging" / "linux" / "install.py"
    loader = importlib.machinery.SourceFileLoader("_maya_linux_install_r2", str(path))
    spec = importlib.util.spec_from_loader("_maya_linux_install_r2", loader)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _make_gguf(path: Path, *, arch: str = "qwen4exp", name: str = "Qwen4") -> Path:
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


def _make_generated_module_dir(
    root: Path,
    module_id: str,
    *,
    build_id: str = "2.0.0-r2-test",
    lib_bytes: Optional[bytes] = None,
    include_catalog: bool = False,
    extra_file: Optional[Tuple[str, bytes]] = None,
    manifest_overrides: Optional[Mapping[str, Any]] = None,
) -> Path:
    mdir = root / f"built_mod_{module_id}"
    mdir.mkdir(parents=True, exist_ok=True)
    cat_entry = next(m for m in ri.PRODUCTION_CATALOGUE_DOC["models"] if m["id"] == module_id)
    src_m = json.loads((REPO_ROOT / "models" / module_id / "manifest.json").read_text(encoding="utf-8"))
    src_m["module_version"] = cat_entry["module_version"]
    src_m["formats"] = list(cat_entry["formats"])
    src_m["gguf_architecture"] = list(cat_entry["gguf_architecture"])
    src_m["hf_model_types"] = list(cat_entry["hf_model_types"])
    if build_id:
        src_m["build_id"] = build_id
    else:
        src_m.pop("build_id", None)
    if manifest_overrides:
        for ok, ov in manifest_overrides.items():
            if ov is None:
                src_m.pop(ok, None)
            else:
                src_m[ok] = ov
    (mdir / "manifest.json").write_text(json.dumps(src_m, indent=2) + "\n", encoding="utf-8")
    ext = ".dll" if os.name == "nt" else ".so"
    native_hdr = (
        (b"MZ" + b"\x00" * 58 + b"\x40\x00\x00\x00PE\x00\x00\x64\x86" + b"\x00" * 32)
        if os.name == "nt"
        else (b"\x7fELF\x02\x01\x01\x00" + b"\x00" * 56)
    )
    payload = lib_bytes if lib_bytes is not None else (native_hdr + f"mod:{module_id}:{build_id}".encode("utf-8"))
    (mdir / f"maya-model-{module_id}{ext}").write_bytes(payload)
    if include_catalog:
        (mdir / "catalog.json").write_text(json.dumps({"quants": {}}) + "\n", encoding="utf-8")
    if extra_file is not None:
        (mdir / extra_file[0]).write_bytes(extra_file[1])
    return mdir


def _compile_native_elf_stub(
    dest: Path,
    *,
    version: str = "2.0.0",
    core_build_mode: str = "modular",
    builtin_models: Optional[Sequence[str]] = None,
) -> Path:
    """Compile a real C ELF binary matching native 2-arg builtin, 3-arg root, and 5-arg standalone --module-check contracts (M1)."""
    gcc = shutil.which("gcc") or shutil.which("cc")
    if not gcc:
        raise unittest.SkipTest("C compiler unavailable for live ELF stub E2E")
    is_builtin = core_build_mode == "builtin"
    bi_list = sorted(builtin_models) if builtin_models is not None else (list(ri.IN_SCOPE_MODELS) if is_builtin else [])
    bi_c_items = ", ".join(f'"{m}"' for m in bi_list)
    bi_c_decl = (
        f"static const char *BUILTIN_IDS[{len(bi_list)}] = {{{bi_c_items}}};\n"
        f"static const int BUILTIN_COUNT = {len(bi_list)};"
        if bi_list
        else "static const char *BUILTIN_IDS[1] = {NULL};\nstatic const int BUILTIN_COUNT = 0;"
    )
    c_src = dest.with_suffix(".c")
    c_src.write_text(
        textwrap.dedent(
            f"""\
            #include <limits.h>
            #include <stdio.h>
            #include <stdlib.h>
            #include <string.h>
            #include <sys/stat.h>

            static const char *PROD_IDS[6] = {{
                "qwen4moe", "ik2", "nemochonk", "glm53", "ds4", "hy4"
            }};
            static const int IS_BUILTIN_CORE = {1 if is_builtin else 0};
            {bi_c_decl}

            static int is_reg_file(const char *p) {{
                struct stat st;
                return (lstat(p, &st) == 0 && S_ISREG(st.st_mode));
            }}

            static int file_contains(const char *p, const char *needle) {{
                FILE *f = fopen(p, "rb");
                if (!f) return 0;
                char buf[8192];
                size_t n = fread(buf, 1, sizeof(buf) - 1, f);
                fclose(f);
                buf[n] = '\\0';
                return strstr(buf, needle) != NULL;
            }}

            static void log_trace(int argc, char **argv) {{
                const char *tp = getenv("MAYA_STUB_TRACE");
                if (!tp || !*tp) return;
                FILE *f = fopen(tp, "a");
                if (!f) return;
                for (int i = 1; i < argc; ++i) {{
                    if (i > 1) fputc(' ', f);
                    fputs(argv[i], f);
                }}
                fputc('\\n', f);
                fclose(f);
            }}

            static int check_child(const char *mdir, const char *id) {{
                char mp[PATH_MAX], lp[PATH_MAX], invp[PATH_MAX];
                snprintf(mp, sizeof(mp), "%s/manifest.json", mdir);
                snprintf(lp, sizeof(lp), "%s/maya-model-%s.so", mdir, id);
                snprintf(invp, sizeof(invp), "%s/.maya_inventory.json", mdir);
                if (!is_reg_file(mp) || !is_reg_file(lp)) return 0;
                if (is_reg_file(invp)) return 0;
                if (!file_contains(mp, "\\"build_id\\"")) return 0;
                if (!file_contains(mp, "\\"module_version\\"")) return 0;
                return 1;
            }}

            int main(int argc, char **argv) {{
                log_trace(argc, argv);
                if (argc == 2 && strcmp(argv[1], "--version") == 0) {{
                    printf("maya-core {version}\\n");
                    return 0;
                }}
                if (argc == 2 && strcmp(argv[1], "--packs") == 0) {{
                    printf("cpu\\ncuda13\\n  cuda:0 Fixture sm_86\\n");
                    return 0;
                }}
                if (argc == 3 && strcmp(argv[1], "--module-check") == 0 && strcmp(argv[2], "--json") == 0) {{
                    if (!IS_BUILTIN_CORE || BUILTIN_COUNT <= 0) {{
                        printf("{{\\"ok\\":false,\\"mode\\":\\"builtin_inventory\\",\\"expected_dir\\":\\"builtin\\",\\"verified_dir\\":\\"builtin\\",\\"modules\\":[],\\"error\\":\\"modular build has no compiled built-in inventory\\"}}\\n");
                        return 1;
                    }}
                    printf("{{\\"ok\\":true,\\"mode\\":\\"builtin_inventory\\",\\"expected_dir\\":\\"builtin\\",\\"verified_dir\\":\\"builtin\\",\\"modules\\":[");
                    for (int i = 0; i < BUILTIN_COUNT; ++i) {{
                        if (i > 0) printf(",");
                        printf("{{\\"id\\":\\"%s\\",\\"ok\\":true,\\"in_scope\\":true,\\"positive_probe_ok\\":true,\\"negative_probe_ok\\":true,\\"expected_path\\":\\"builtin:%s\\",\\"loaded_path\\":\\"builtin:%s\\",\\"manifest_path\\":\\"builtin:%s/manifest.json\\",\\"error\\":\\"\\"}}",
                               BUILTIN_IDS[i], BUILTIN_IDS[i], BUILTIN_IDS[i], BUILTIN_IDS[i]);
                    }}
                    printf("],\\"error\\":\\"\\"}}\\n");
                    return 0;
                }}
                if (argc == 4 && strcmp(argv[1], "--module-check") == 0 && strcmp(argv[3], "--json") == 0) {{
                    char real[PATH_MAX];
                    const char *dir = realpath(argv[2], real) ? real : argv[2];
                    char catp[PATH_MAX];
                    snprintf(catp, sizeof(catp), "%s/production-catalogue.json", dir);
                    if (!is_reg_file(catp)) {{
                        printf("{{\\"ok\\":false,\\"mode\\":\\"installed_dir\\",\\"verified_dir\\":\\"%s\\",\\"expected_dir\\":\\"%s\\",\\"error\\":\\"missing production-catalogue.json\\",\\"modules\\":[]}}\\n", dir, dir);
                        return 1;
                    }}
                    int all_ok = 1;
                    printf("{{\\"ok\\":true,\\"mode\\":\\"installed_dir\\",\\"verified_dir\\":\\"%s\\",\\"expected_dir\\":\\"%s\\",\\"modules\\":[", dir, dir);
                    for (int i = 0; i < 6; ++i) {{
                        char cdir[PATH_MAX];
                        snprintf(cdir, sizeof(cdir), "%s/%s", dir, PROD_IDS[i]);
                        int ok = check_child(cdir, PROD_IDS[i]);
                        if (!ok) all_ok = 0;
                        if (i > 0) printf(",");
                        printf("{{\\"id\\":\\"%s\\",\\"ok\\":%s}}", PROD_IDS[i], ok ? "true" : "false");
                    }}
                    printf("]}}\\n");
                    return all_ok ? 0 : 1;
                }}
                if (argc == 6 && strcmp(argv[1], "--module-check") == 0 &&
                    strcmp(argv[3], "--expected-module") == 0 && strcmp(argv[5], "--json") == 0) {{
                    char real[PATH_MAX];
                    const char *dir = realpath(argv[2], real) ? real : argv[2];
                    const char *id = argv[4];
                    int ok = check_child(dir, id);
                    printf("{{\\"ok\\":%s,\\"mode\\":\\"installed_dir\\",\\"verified_dir\\":\\"%s\\",\\"expected_dir\\":\\"%s\\",\\"modules\\":[{{\\"id\\":\\"%s\\",\\"ok\\":%s}}]}}\\n",
                           ok ? "true" : "false", dir, dir, id, ok ? "true" : "false");
                    return ok ? 0 : 1;
                }}
                fprintf(stderr, "unknown argument\\n");
                return 2;
            }}
            """
        ),
        encoding="utf-8",
    )
    proc = subprocess.run([gcc, "-O2", str(c_src), "-o", str(dest)], capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"gcc failed compiling stub: {proc.stderr}")
    dest.chmod(0o755)
    return dest


class _CharTokenizer:
    think_start_id: Optional[int] = None
    think_end_id: Optional[int] = None
    eos_token_id: int = 2
    eos_token_ids: Tuple[int, ...] = (2,)
    eos_ids: frozenset = frozenset({2})
    eos_id: int = 2
    bos_id: int = 1
    pad_id: int = 0

    def __init__(self) -> None:
        self._s2i: Dict[str, int] = {}
        self._i2s: Dict[int, str] = {}
        self._nxt = 10

    def encode(self, text: str) -> List[int]:
        out: List[int] = []
        for ch in text:
            if ch not in self._s2i:
                self._s2i[ch] = self._nxt
                self._i2s[self._nxt] = ch
                self._nxt += 1
            out.append(self._s2i[ch])
        return out

    def decode_token(self, tid: int) -> str:
        return self._i2s.get(int(tid), "")

    def decode(self, ids: Sequence[int]) -> str:
        return "".join(self._i2s.get(i, "") for i in ids)


class _HSlot:
    def __init__(self, evs: List[EngineEvent], rid: int = 1, slot_id: int = 0) -> None:
        self.rid = rid
        self.slot_id = slot_id
        self.finished = threading.Event()
        self._evs = list(evs)
        self.stopped = False

    def iter_events(self, timeout: Optional[float] = None) -> Any:
        for ev in self._evs:
            yield ev
        self.finished.set()

    def stop(self) -> None:
        self.stopped = True
        self.finished.set()

    def cancel(self) -> None:
        self.stop()

    def close(self) -> None:
        self.finished.set()


class _ScriptedEngine:
    def __init__(self, tok: _CharTokenizer, responses: Sequence[str]) -> None:
        self._tok = tok
        self._responses = list(responses)
        self._idx = 0
        self.is_running = True
        self.max_context = 8192
        self.parallel = 1
        self.info: Dict[str, Any] = {"model_path": "", "model_id": "qwen4moe"}

    def generate(self, req: Any, *, slot_timeout: Optional[float] = 30.0, **kwargs: Any) -> Any:
        text = self._responses[min(self._idx, len(self._responses) - 1)] if self._responses else ""
        self._idx += 1
        tids = self._tok.encode(text)
        evs = [EngineEvent(kind="tok", token_id=t) for t in tids]
        prompt_ids = getattr(req, "prompt_ids", ()) if not isinstance(req, (list, tuple)) else req
        evs.append(
            EngineEvent(
                kind="done",
                done=DoneStats(
                    generated=len(tids),
                    prompt_tokens=len(prompt_ids or ()),
                    prompt_ms=5.0,
                    decode_ms=5.0,
                    finish="stop",
                    reused=0,
                ),
            )
        )
        return _HSlot(evs, rid=self._idx, slot_id=0)


def _http_req(
    port: int,
    method: str,
    path: str,
    *,
    body: Any = None,
    headers: Optional[Mapping[str, str]] = None,
) -> Tuple[int, Dict[str, str], bytes]:
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=15)
    try:
        hdrs = dict(headers or {})
        raw = None
        if body is not None:
            raw = json.dumps(body).encode("utf-8") if isinstance(body, (dict, list)) else body
            hdrs.setdefault("Content-Type", "application/json")
        conn.request(method, path, body=raw, headers=hdrs)
        resp = conn.getresponse()
        return resp.status, {k.lower(): v for k, v in resp.getheaders()}, resp.read()
    finally:
        conn.close()


# ===========================================================================
# 1. M1 (P0), M2 (P1), M3 (P2): Modular Staging, Packaging & Discovery
# ===========================================================================


def _build_minimal_wheel(dest: Path, *, version: str) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    dist_info = f"maya_engine-{version}.dist-info"
    files: Dict[str, bytes] = {}
    app_src = REPO_ROOT / "maya_app"
    for p in sorted(app_src.rglob("*")):
        if not p.is_file() or "__pycache__" in p.parts or p.suffix in (".pyc", ".pyo"):
            continue
        rel = p.relative_to(REPO_ROOT).as_posix()
        raw = p.read_bytes()
        if rel == "maya_app/__init__.py":
            raw = raw.replace(b'"2.0.0"', f'"{version}"'.encode("utf-8"))
        elif rel == "maya_app/web/settings.js":
            raw = raw.replace(b"v2.0.0", f"v{version}".encode("utf-8")).replace(b"2.0.0", version.encode("utf-8"))
        files[rel] = raw
    files[f"{dist_info}/METADATA"] = f"Metadata-Version: 2.1\nName: maya-engine\nVersion: {version}\n".encode("utf-8")
    files[f"{dist_info}/WHEEL"] = (
        b"Wheel-Version: 1.0\nGenerator: maya-r2-test\nRoot-Is-Purelib: true\nTag: py3-none-any\n"
    )
    files[f"{dist_info}/entry_points.txt"] = (
        b"[console_scripts]\nmaya = maya_app.launch:main\nmaya-gui = maya_app.launch:gui_main\n"
        b"[gui_scripts]\nmaya-gui = maya_app.launch:gui_main\n"
    )
    rec_lines: List[str] = []
    for name, payload in sorted(files.items()):
        digest = base64.urlsafe_b64encode(hashlib.sha256(payload).digest()).decode("ascii").rstrip("=")
        rec_lines.append(f"{name},sha256={digest},{len(payload)}")
    rec_lines.append(f"{dist_info}/RECORD,,")
    files[f"{dist_info}/RECORD"] = ("\n".join(rec_lines) + "\n").encode("utf-8")
    with zipfile.ZipFile(dest, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for name, payload in sorted(files.items()):
            zf.writestr(name, payload)
    return dest


class TestM1M2M3ModularStagingAndPackaging(unittest.TestCase):
    def test_m1_live_c_elf_stub_online_1model_upgrade_rollback_readonly_and_monolith(self) -> None:
        if os.name == "nt":
            self.skipTest("Linux C ELF stub E2E")
        with tempfile.TemporaryDirectory(prefix="maya-r2-m1-") as td:
            root = Path(td)
            seed, pub = crypto.generate_ed25519_keypair(force_pure_python=True)
            plat = ri.current_platform_id()
            trace_file = root / "stub_trace.log"

            def _stage_ver(ver: str) -> Tuple[Path, Path]:
                src = root / f"src_{ver}"
                src.mkdir(parents=True, exist_ok=True)
                elf_bin = _compile_native_elf_stub(src / "maya-core", version=ver)
                pack_so = src / "maya-backend-cuda13.so"
                pack_so.write_bytes(b"\x7fELF\x02\x01\x01\x00" + b"\x00" * 56 + f"cuda13:{ver}".encode("utf-8"))
                mod_map = {
                    mid: _make_generated_module_dir(src, mid, build_id=f"{ver}-b1", include_catalog=(mid == "qwen4moe"))
                    for mid in ri.IN_SCOPE_MODELS
                }
                app_dir_arg: Optional[Path] = None
                vc_cm: Any = mock.patch("tools.check_version_consistency.subprocess.run", return_value=subprocess.CompletedProcess([str(elf_bin), "--version"], 0, f"maya-core {ver}\n", ""))
                if ver != "2.0.0":
                    app_dir_arg = root / f"app_whl_{ver}"
                    _build_minimal_wheel(app_dir_arg / f"maya_engine-{ver}-py3-none-any.whl", version=ver)
                    vc_cm = mock.patch(
                        "tools.check_version_consistency.check_version_consistency",
                        return_value={"passed": True, "release_approved": True, "version": ver, "findings": []},
                    )
                st_out = root / f"stage_{ver}"
                with (
                    mock.patch.dict(repo_identity.PINNED_RELEASE_PUBLIC_KEYS, {"maya-v2-release-2026": pub.hex()}, clear=False),
                    vc_cm,
                ):
                    maya_core_release_pack.stage_production_release(
                        out_dir=st_out,
                        engine_bin=elf_bin,
                        version=ver,
                        platform_id=plat,
                        base_url=f"https://github.com/mw00/MayaEngine/releases/download/v{ver}",
                        signing_seed=seed,
                        packs={"cuda13": pack_so},
                        modules=mod_map,
                        app_dir=app_dir_arg,
                        models_dir=REPO_ROOT / "models",
                        repo_root=REPO_ROOT,
                        ed25519_backend="pure",
                        enforce_version_consistency=True,
                    )
                return st_out, elf_bin

            # Serve staged files over loopback HTTP for real online modular install!
            served_dirs: Dict[str, Tuple[Path, str]] = {}

            class _StageHandler(BaseHTTPRequestHandler):
                def log_message(self, fmt: str, *args: Any) -> None:
                    pass

                def do_GET(self) -> None:  # noqa: N802
                    parts = self.path.lstrip("/").split("/", 1)
                    if len(parts) != 2 or parts[0] not in served_dirs:
                        self.send_response(404)
                        self.end_headers()
                        return
                    tag, rel = parts
                    st_dir, ver = served_dirs[tag]
                    gen_dir = maya_core_release_pack.resolve_stage_generation_dir(st_dir)
                    fpath = gen_dir / rel
                    if not fpath.is_file():
                        self.send_response(404)
                        self.end_headers()
                        return
                    if rel == "index.json":
                        raw_txt = fpath.read_text(encoding="utf-8")
                        orig_prefix = f"https://github.com/mw00/MayaEngine/releases/download/v{ver}"
                        loop_prefix = f"http://127.0.0.1:{h_port}/{tag}"
                        doc = json.loads(raw_txt.replace(orig_prefix, loop_prefix))
                        doc.pop("signature", None)
                        signed_doc = crypto.sign_index(
                            doc, seed, key_id="maya-v2-release-2026", force_pure_python=True
                        )
                        data = json.dumps(signed_doc, indent=2, sort_keys=True).encode("utf-8")
                    else:
                        data = fpath.read_bytes()
                    self.send_response(200)
                    self.send_header("Content-Length", str(len(data)))
                    self.end_headers()
                    self.wfile.write(data)

            httpd = ThreadingHTTPServer(("127.0.0.1", 0), _StageHandler)
            h_port = httpd.server_address[1]
            ht = threading.Thread(target=httpd.serve_forever, daemon=True)
            ht.start()
            try:
                st200, elf200 = _stage_ver("2.0.0")
                st201, _ = _stage_ver("2.0.1")
                served_dirs["v200"] = (st200, "2.0.0")
                served_dirs["v201"] = (st201, "2.0.1")

                # Local model weights ONLY for qwen4moe (1 selected model!)
                qwen_dir = root / "qwen_weights"
                _make_gguf(qwen_dir / "Qwen4-35B-A3B-UD-IQ4_XS.gguf", arch="qwen4exp", name="Qwen4")

                data_dir = root / "data"
                with mock.patch.dict(os.environ, {"MAYA_STUB_TRACE": str(trace_file)}):
                    # 1) Fresh online 1-model production install via BootstrapRunner!
                    res = bootstrap.run_headless_bootstrap(
                        bootstrap.BootstrapOptions(
                            data_dir=data_dir,
                            index_url=f"http://127.0.0.1:{h_port}/v200/index.json",
                            model_id="qwen4moe",
                            quant_id="UD-IQ4_XS",
                            model_dir=qwen_dir,
                            public_key=pub,
                            production=True,
                            allow_loopback_urls=True,
                            probe_binary=True,
                        )
                    )
                    self.assertTrue(res.ok, res.error)
                    # ALL 6 production modules staged, NOT just qwen4moe!
                    self.assertEqual(sorted(res.modules), sorted(ri.IN_SCOPE_MODELS))
                    self.assertEqual(res.selected_model_id, "qwen4moe")
                    assert res.core_binary is not None
                    mods_root = res.core_binary.parent / "modules"
                    self.assertTrue((mods_root / ri.PRODUCTION_CATALOGUE_FILENAME).is_file())
                    for mid in ri.IN_SCOPE_MODELS:
                        self.assertTrue((mods_root / mid / "manifest.json").is_file())
                        self.assertTrue((mods_root / mid / f"maya-model-{mid}.so").is_file())

                    # Verify 3-arg root --module-check <modules_dir> --json ran before promotion!
                    trace_lines = trace_file.read_text(encoding="utf-8").splitlines()
                    root_checks = [
                        ln for ln in trace_lines
                        if ln.startswith("--module-check ") and ln.endswith(" --json") and "--expected-module" not in ln
                    ]
                    self.assertGreaterEqual(len(root_checks), 1, f"expected 3-arg root --module-check in {trace_lines}")

                    # 2) Active verification with probes=True invokes 3-arg root check!
                    mgr = inst_mgr.InstallManager(
                        data_dir,
                        public_key=pub,
                        production=True,
                        allow_loopback_urls=True,
                        require_repo_discovery=False,
                    )
                    prev_count = len(trace_lines)
                    act_info = mgr.verify_active_release(probe_binary=True)
                    self.assertEqual(sorted(act_info["modules"].keys()), sorted(ri.IN_SCOPE_MODELS))
                    new_lines = trace_file.read_text(encoding="utf-8").splitlines()[prev_count:]
                    self.assertTrue(
                        any(
                            ln.startswith("--module-check ") and ln.endswith(" --json") and "--expected-module" not in ln
                            for ln in new_lines
                        ),
                        f"reuse verification must invoke 3-arg root --module-check: {new_lines}",
                    )

                    # 3) Read-only inspection (probes=False): ZERO subprocesses launched, full 6-module + catalogue check!
                    before_ro = len(trace_file.read_text(encoding="utf-8").splitlines())
                    ro_info = mgr.verify_active_release_readonly(probe_binary=False)
                    self.assertIsNotNone(ro_info)
                    after_ro = len(trace_file.read_text(encoding="utf-8").splitlines())
                    self.assertEqual(before_ro, after_ro, "read-only probes=False must launch ZERO subprocesses")

                    # Tamper: remove production-catalogue.json -> BOTH verify_active_release & readonly MUST fail closed!
                    cat_live = mods_root / ri.PRODUCTION_CATALOGUE_FILENAME
                    saved_cat_bytes = cat_live.read_bytes()
                    cat_live.unlink()
                    try:
                        with self.assertRaises(inst_mgr.InstallError):
                            mgr.verify_active_release_readonly(probe_binary=False)
                        with self.assertRaises(inst_mgr.InstallError):
                            mgr.verify_active_release(probe_binary=False)
                    finally:
                        cat_live.write_bytes(saved_cat_bytes)

                    # 4) Upgrade 2.0.0 -> 2.0.1 and rollback 2.0.1 -> 2.0.0 with 3-arg root --module-check!
                    up_res = mgr.install_release_set(
                        f"http://127.0.0.1:{h_port}/v201/index.json",
                        version="2.0.1",
                        probe_binary=True,
                    )
                    self.assertEqual(up_res.version, "2.0.1")
                    self.assertEqual(sorted(up_res.modules), sorted(ri.IN_SCOPE_MODELS))

                    before_rb = len(trace_file.read_text(encoding="utf-8").splitlines())
                    rb_res = mgr.rollback_release(probe_binary=True)
                    self.assertEqual(rb_res.version, "2.0.0")
                    rb_lines = trace_file.read_text(encoding="utf-8").splitlines()[before_rb:]
                    self.assertTrue(
                        any(
                            ln.startswith("--module-check ") and ln.endswith(" --json") and "--expected-module" not in ln
                            for ln in rb_lines
                        ),
                        f"rollback with probes=True must run 3-arg root --module-check: {rb_lines}",
                    )

                    # 5) Standalone child verification (A23) preserves 5-arg --expected-module!
                    before_a23 = len(trace_file.read_text(encoding="utf-8").splitlines())
                    mgr.verify_module_dir(
                        mods_root / "qwen4moe",
                        module_id="qwen4moe",
                        version="2.0.0",
                        core_binary=res.core_binary,
                        run_native_probe=True,
                    )
                    a23_lines = trace_file.read_text(encoding="utf-8").splitlines()[before_a23:]
                    self.assertTrue(
                        any("--expected-module qwen4moe --json" in ln for ln in a23_lines),
                        f"A23 standalone check must preserve 5-arg --expected-module: {a23_lines}",
                    )

                    # 6) Explicit subset OR empty module list on modular production install fails closed!
                    for bad_mods in (["qwen4moe"], []):
                        with self.assertRaises(inst_mgr.InstallIndexError):
                            inst_mgr.InstallManager(
                                root / "data_sub",
                                public_key=pub,
                                production=True,
                                allow_loopback_urls=True,
                                require_repo_discovery=False,
                            ).install_release_set(
                                f"http://127.0.0.1:{h_port}/v200/index.json",
                                version="2.0.0",
                                modules=bad_mods,
                                probe_binary=False,
                            )

                    # 7) Modular production index MUST reject modules=[] across resolve AND offline bundle creation!
                    gen200 = maya_core_release_pack.resolve_stage_generation_dir(st200)
                    idx_mod = json.loads((gen200 / "index.json").read_text(encoding="utf-8"))
                    self.assertEqual(idx_mod["core"]["2.0.0"]["core_build_mode"], "modular")
                    self.assertEqual(idx_mod["releases"]["2.0.0"]["core_build_mode"], "modular")
                    with self.assertRaises(ri.ReleaseIndexError):
                        ri.resolve_release_set(idx_mod, version="2.0.0", modules=[], production=True)
                    with self.assertRaises(inst_mgr.BundleError):
                        mgr.create_bundle(
                            root / "bad_modular_empty.zip",
                            idx_mod,
                            gen200,
                            core_versions=["2.0.0"],
                            pack_versions={"cuda13": ["2.0.0"]},
                            module_versions={},
                        )

                    # Crafted offline bundle missing modules against a modular signed index MUST fail
                    # BOTH inspect_bundle_release_plan AND install_from_bundle (M1)!
                    bad_mod_bundle = root / "crafted_modular_no_mods.zip"
                    core_fn = str(idx_mod["core"]["2.0.0"]["filename"])
                    core_sha = str(idx_mod["core"]["2.0.0"]["sha256"])
                    core_sz = int(idx_mod["core"]["2.0.0"]["size"])
                    pack_fn = str(idx_mod["packs"]["cuda13"]["2.0.0"]["filename"])
                    pack_sha = str(idx_mod["packs"]["cuda13"]["2.0.0"]["sha256"])
                    pack_sz = int(idx_mod["packs"]["cuda13"]["2.0.0"]["size"])
                    core_arc = f"artifacts/core/core/2.0.0/{core_fn}"
                    pack_arc = f"artifacts/pack/cuda13/2.0.0/{pack_fn}"
                    with zipfile.ZipFile(bad_mod_bundle, "w", compression=zipfile.ZIP_DEFLATED) as zf:
                        zf.write(gen200 / "index.json", "index.json")
                        zf.write(gen200 / core_fn, core_arc)
                        zf.write(gen200 / pack_fn, pack_arc)
                        zf.writestr(
                            "bundle_manifest.json",
                            json.dumps(
                                {
                                    "schema": 1,
                                    "created_at": "2026-12-29T00:00:00Z",
                                    "artifacts": [
                                        {"kind": "core", "id": "core", "version": "2.0.0", "sha256": core_sha, "size": core_sz, "arcname": core_arc},
                                        {"kind": "pack", "id": "cuda13", "version": "2.0.0", "sha256": pack_sha, "size": pack_sz, "arcname": pack_arc},
                                    ],
                                }
                            ),
                        )
                    with mock.patch.dict(repo_identity.PINNED_RELEASE_PUBLIC_KEYS, {"maya-v2-release-2026": pub.hex()}, clear=False):
                        with self.assertRaises(inst_mgr.BundleError):
                            mgr.inspect_bundle_release_plan(bad_mod_bundle, public_key=pub)
                        with self.assertRaises(inst_mgr.BundleError):
                            mgr.install_from_bundle(bad_mod_bundle, public_key=pub, probe_binary=False)

                    # 8) Pack-only update on modular production release enforces 6-module invariant + 3-arg root check!
                    before_pack = len(trace_file.read_text(encoding="utf-8").splitlines())
                    pack_res = mgr.install_pack(
                        f"http://127.0.0.1:{h_port}/v200/index.json",
                        pack_id="cuda13",
                        version="2.0.0",
                        probe_binary=True,
                    )
                    self.assertEqual(pack_res.item_id, "cuda13")
                    pack_lines = trace_file.read_text(encoding="utf-8").splitlines()[before_pack:]
                    self.assertTrue(
                        any(
                            ln.startswith("--module-check ") and ln.endswith(" --json") and "--expected-module" not in ln
                            for ln in pack_lines
                        ),
                        f"pack-only update on modular release must invoke 3-arg root --module-check: {pack_lines}",
                    )

                    # 9) Standalone verify_module_dir with .maya_inventory.json excludes it from native probe copy
                    #    while keeping .maya_inventory.json intact on disk for rollback (M2)!
                    for dir_label in ("qwen4moe", "1.0"):
                        standalone_mod = root / f"standalone_{dir_label}" / dir_label
                        shutil.copytree(mods_root / "qwen4moe", standalone_mod)
                        inv_sidecar = standalone_mod / inst_mgr.INVENTORY_FILENAME
                        inv_sidecar.write_text(json.dumps({"files": {}}), encoding="utf-8")
                        mgr.verify_module_dir(
                            standalone_mod,
                            module_id="qwen4moe",
                            version="2.0.0",
                            core_binary=res.core_binary,
                            run_native_probe=True,
                        )
                        self.assertTrue(inv_sidecar.is_file(), "rollback inventory sidecar must remain intact on disk")
            finally:
                httpd.shutdown()
                httpd.server_close()
                ht.join(timeout=3.0)

    def test_m1_builtin_core_mode_allows_empty_modules_e2e_and_pack_update(self) -> None:
        with tempfile.TemporaryDirectory(prefix="maya-r3-m1-builtin-") as td:
            root = Path(td)
            seed, pub = crypto.generate_ed25519_keypair(force_pure_python=True)
            plat = ri.current_platform_id()
            ext = ".dll" if os.name == "nt" else ".so"
            bin_hdr = (
                (b"MZ" + b"\x00" * 58 + b"\x40\x00\x00\x00PE\x00\x00\x64\x86" + b"\x00" * 32)
                if os.name == "nt"
                else (b"\x7fELF\x02\x01\x01\x00" + b"\x00" * 56)
            )
            use_live_elf = os.name != "nt" and bool(shutil.which("gcc") or shutil.which("cc"))

            def _stage_builtin(ver: str) -> Path:
                src = root / f"src_bi_{ver}"
                src.mkdir(parents=True, exist_ok=True)
                if use_live_elf:
                    eng = _compile_native_elf_stub(
                        src / "maya-core",
                        version=ver,
                        core_build_mode=ri.CORE_BUILD_MODE_BUILTIN,
                        builtin_models=ri.IN_SCOPE_MODELS,
                    )
                else:
                    eng = src / ("maya-core.exe" if os.name == "nt" else "maya-core")
                    eng.write_bytes(bin_hdr + f"bi:{ver}".encode("utf-8"))
                    eng.chmod(0o755)
                pack_so = src / f"maya-backend-cuda13{ext}"
                pack_so.write_bytes(bin_hdr + f"cuda13:{ver}".encode("utf-8"))
                app_dir_arg: Optional[Path] = None
                vc_cm: Any = mock.patch(
                    "tools.check_version_consistency.subprocess.run",
                    return_value=subprocess.CompletedProcess([str(eng), "--version"], 0, f"maya-core {ver}\n", ""),
                )
                if ver != "2.0.0":
                    app_dir_arg = root / f"app_bi_{ver}"
                    _build_minimal_wheel(app_dir_arg / f"maya_engine-{ver}-py3-none-any.whl", version=ver)
                    vc_cm = mock.patch(
                        "tools.check_version_consistency.check_version_consistency",
                        return_value={"passed": True, "release_approved": True, "version": ver, "findings": []},
                    )
                st_out = root / f"stage_bi_{ver}"
                with (
                    mock.patch.dict(repo_identity.PINNED_RELEASE_PUBLIC_KEYS, {"maya-v2-release-2026": pub.hex()}, clear=False),
                    vc_cm,
                ):
                    maya_core_release_pack.stage_production_release(
                        out_dir=st_out,
                        engine_bin=eng,
                        version=ver,
                        platform_id=plat,
                        base_url=f"https://github.com/mw00/MayaEngine/releases/download/v{ver}",
                        signing_seed=seed,
                        packs={"cuda13": pack_so},
                        modules={},
                        core_build_mode=ri.CORE_BUILD_MODE_BUILTIN,
                        app_dir=app_dir_arg,
                        models_dir=REPO_ROOT / "models",
                        repo_root=REPO_ROOT,
                        ed25519_backend="pure",
                        enforce_version_consistency=True,
                    )
                    vres = maya_core_release_pack.verify_staging_dir(
                        st_out,
                        pub.hex(),
                        production=True,
                        ed25519_backend="pure",
                        core_bin=eng,
                        enforce_version_consistency=True,
                    )
                    self.assertTrue(vres.ok, vres.errors)
                return st_out

            st200 = _stage_builtin("2.0.0")
            st201 = _stage_builtin("2.0.1")
            gen200 = maya_core_release_pack.resolve_stage_generation_dir(st200)
            idx200 = json.loads((gen200 / "index.json").read_text(encoding="utf-8"))
            self.assertEqual(idx200["core"]["2.0.0"]["core_build_mode"], "builtin")
            self.assertEqual(idx200["releases"]["2.0.0"]["core_build_mode"], "builtin")
            self.assertEqual(sorted(idx200["core"]["2.0.0"]["builtin_models"]), sorted(ri.IN_SCOPE_MODELS))
            self.assertEqual(sorted(idx200["releases"]["2.0.0"]["builtin_models"]), sorted(ri.IN_SCOPE_MODELS))
            with zipfile.ZipFile(gen200 / str(idx200["core"]["2.0.0"]["filename"]), "r") as czf:
                c_names = set(czf.namelist())
                self.assertNotIn(f"modules/{ri.PRODUCTION_CATALOGUE_FILENAME}", c_names)
                cm_doc = json.loads(czf.read("core_manifest.json").decode("utf-8"))
                self.assertEqual(cm_doc["core_build_mode"], "builtin")
                self.assertEqual(sorted(cm_doc["builtin_models"]), sorted(ri.IN_SCOPE_MODELS))

            resolved = ri.resolve_release_set(idx200, version="2.0.0", modules=[], production=True)
            self.assertEqual(resolved["core_build_mode"], "builtin")
            self.assertEqual(resolved["modules"], {})
            self.assertEqual(sorted(resolved["builtin_models"]), sorted(ri.IN_SCOPE_MODELS))
            self.assertEqual(sorted(resolved["available_models"]), sorted(ri.IN_SCOPE_MODELS))

            # Offline bundle creation + install with empty module_versions={} succeeds for built-in core!
            mgr_off = inst_mgr.InstallManager(
                root / "data_bi_off",
                public_key=pub,
                production=True,
                allow_loopback_urls=True,
                require_repo_discovery=False,
            )
            bundle_p = mgr_off.create_bundle(
                root / "builtin_200.zip",
                idx200,
                gen200,
                core_versions=["2.0.0"],
                pack_versions={"cuda13": ["2.0.0"]},
                module_versions={},
            )
            with mock.patch.dict(repo_identity.PINNED_RELEASE_PUBLIC_KEYS, {"maya-v2-release-2026": pub.hex()}, clear=False):
                off_res = mgr_off.install_from_bundle(bundle_p, probe_binary=use_live_elf)
            self.assertEqual(off_res.release_version, "2.0.0")
            self.assertEqual(off_res.modules, ())
            self.assertEqual(sorted(off_res.builtin_models), sorted(ri.IN_SCOPE_MODELS))
            if use_live_elf:
                assert off_res.probe_results is not None
                self.assertTrue(off_res.probe_results["builtin_inventory_checked"])
                self.assertEqual(sorted(off_res.probe_results["verified_builtin_models"]), sorted(ri.IN_SCOPE_MODELS))
            act = mgr_off.verify_active_release(probe_binary=use_live_elf)
            self.assertEqual(act["modules"], {})
            self.assertEqual(act["meta"]["core_build_mode"], "builtin")
            self.assertEqual(sorted(act["builtin_models"]), sorted(ri.IN_SCOPE_MODELS))
            self.assertEqual(sorted(act["available_models"]), sorted(ri.IN_SCOPE_MODELS))
            ro = mgr_off.verify_active_release_readonly(probe_binary=False)
            self.assertIsNotNone(ro)
            assert ro is not None
            self.assertEqual(ro["modules"], {})
            self.assertEqual(sorted(ro["builtin_models"]), sorted(ri.IN_SCOPE_MODELS))
            self.assertEqual(sorted(ro["available_models"]), sorted(ri.IN_SCOPE_MODELS))

            # Online built-in install, upgrade, rollback, and pack-only update all succeed!
            served: Dict[str, Tuple[Path, str]] = {"v200": (st200, "2.0.0"), "v201": (st201, "2.0.1")}

            class _BiHandler(BaseHTTPRequestHandler):
                def log_message(self, fmt: str, *args: Any) -> None:
                    pass

                def do_GET(self) -> None:  # noqa: N802
                    parts = self.path.lstrip("/").split("/", 1)
                    if len(parts) != 2 or parts[0] not in served:
                        self.send_response(404)
                        self.end_headers()
                        return
                    tag, rel = parts
                    sd, ver = served[tag]
                    gd = maya_core_release_pack.resolve_stage_generation_dir(sd)
                    fp = gd / rel
                    if not fp.is_file():
                        self.send_response(404)
                        self.end_headers()
                        return
                    if rel == "index.json":
                        raw_txt = fp.read_text(encoding="utf-8")
                        orig = f"https://github.com/mw00/MayaEngine/releases/download/v{ver}"
                        loop = f"http://127.0.0.1:{bi_port}/{tag}"
                        doc = json.loads(raw_txt.replace(orig, loop))
                        doc.pop("signature", None)
                        signed_doc = crypto.sign_index(doc, seed, key_id="maya-v2-release-2026", force_pure_python=True)
                        data = json.dumps(signed_doc, indent=2, sort_keys=True).encode("utf-8")
                    else:
                        data = fp.read_bytes()
                    self.send_response(200)
                    self.send_header("Content-Length", str(len(data)))
                    self.end_headers()
                    self.wfile.write(data)

            httpd = ThreadingHTTPServer(("127.0.0.1", 0), _BiHandler)
            bi_port = httpd.server_address[1]
            ht = threading.Thread(target=httpd.serve_forever, daemon=True)
            ht.start()
            try:
                mgr_on = inst_mgr.InstallManager(
                    root / "data_bi_on",
                    public_key=pub,
                    production=True,
                    allow_loopback_urls=True,
                    require_repo_discovery=False,
                )
                r1 = mgr_on.install_release_set(
                    f"http://127.0.0.1:{bi_port}/v200/index.json",
                    version="2.0.0",
                    modules=[],
                    probe_binary=use_live_elf,
                )
                self.assertEqual(r1.modules, ())
                r2 = mgr_on.install_release_set(
                    f"http://127.0.0.1:{bi_port}/v201/index.json",
                    version="2.0.1",
                    modules=[],
                    probe_binary=use_live_elf,
                )
                self.assertEqual(r2.version, "2.0.1")
                rb = mgr_on.rollback_release(probe_binary=use_live_elf)
                self.assertEqual(rb.version, "2.0.0")
                pk = mgr_on.install_pack(
                    f"http://127.0.0.1:{bi_port}/v200/index.json",
                    pack_id="cuda13",
                    version="2.0.0",
                    probe_binary=use_live_elf,
                )
                self.assertEqual(pk.item_id, "cuda13")
            finally:
                httpd.shutdown()
                httpd.server_close()
                ht.join(timeout=3.0)

    def test_m1_builtin_selected_weights_setup_launch_switch_and_unavailable_family_rejection(self) -> None:
        """M1 end-to-end: built-in setup with local weights, first launch, model switch, unavailable family rejection, and genuine stub parity."""
        with tempfile.TemporaryDirectory(prefix="maya-r4-m1-e2e-") as td:
            root = Path(td)
            seed, pub = crypto.generate_ed25519_keypair(force_pure_python=True)
            plat = ri.current_platform_id()
            ext = ".dll" if os.name == "nt" else ".so"
            bin_hdr = (
                (b"MZ" + b"\x00" * 58 + b"\x40\x00\x00\x00PE\x00\x00\x64\x86" + b"\x00" * 32)
                if os.name == "nt"
                else (b"\x7fELF\x02\x01\x01\x00" + b"\x00" * 56)
            )
            use_live_elf = os.name != "nt" and bool(shutil.which("gcc") or shutil.which("cc"))
            supported_builtins = ("nemochonk", "qwen4moe")
            trace_file = root / "bi_trace.log"

            src = root / "src_bi"
            src.mkdir()
            if use_live_elf:
                eng_bi = _compile_native_elf_stub(
                    src / "maya-core",
                    version="2.0.0",
                    core_build_mode=ri.CORE_BUILD_MODE_BUILTIN,
                    builtin_models=supported_builtins,
                )
                eng_mod_fake = _compile_native_elf_stub(
                    src / "maya-core-modular",
                    version="2.0.0",
                    core_build_mode=ri.CORE_BUILD_MODE_MODULAR,
                )
            else:
                eng_bi = src / ("maya-core.exe" if os.name == "nt" else "maya-core")
                eng_bi.write_bytes(bin_hdr + b"builtin-200")
                eng_bi.chmod(0o755)
                eng_mod_fake = None
            pack_so = src / f"maya-backend-cuda13{ext}"
            pack_so.write_bytes(bin_hdr + b"cuda13-200")

            st_bi = root / "stage_bi"
            good_ver = subprocess.CompletedProcess([str(eng_bi), "--version"], 0, "maya-core 2.0.0\n", "")
            with (
                mock.patch.dict(repo_identity.PINNED_RELEASE_PUBLIC_KEYS, {"maya-v2-release-2026": pub.hex()}, clear=False),
                mock.patch("tools.check_version_consistency.subprocess.run", return_value=good_ver),
            ):
                maya_core_release_pack.stage_production_release(
                    out_dir=st_bi,
                    engine_bin=eng_bi,
                    version="2.0.0",
                    platform_id=plat,
                    base_url="https://github.com/mw00/MayaEngine/releases/download/v2.0.0",
                    signing_seed=seed,
                    packs={"cuda13": pack_so},
                    modules={},
                    core_build_mode=ri.CORE_BUILD_MODE_BUILTIN,
                    builtin_models=supported_builtins,
                    models_dir=REPO_ROOT / "models",
                    repo_root=REPO_ROOT,
                    ed25519_backend="pure",
                    enforce_version_consistency=True,
                )
                vres = maya_core_release_pack.verify_staging_dir(
                    st_bi,
                    pub.hex(),
                    production=True,
                    ed25519_backend="pure",
                    core_bin=eng_bi,
                    enforce_version_consistency=True,
                )
                self.assertTrue(vres.ok, vres.errors)

            # Genuine modular stub fails --module-check --json built-in inventory probe (M1).
            if use_live_elf and eng_mod_fake is not None:
                with self.assertRaises(inst_mgr.ModuleCheckError):
                    inst_mgr.run_native_builtin_inventory_check(
                        eng_mod_fake,
                        expected_builtin_models=supported_builtins,
                    )
                # Built-in stub compiled only with (nemochonk, qwen4moe) rejects missing ik2 in native probe!
                with self.assertRaises(inst_mgr.ModuleCheckError):
                    inst_mgr.run_native_builtin_inventory_check(
                        eng_bi,
                        expected_builtin_models=("qwen4moe", "ik2"),
                    )

            gen_bi = maya_core_release_pack.resolve_stage_generation_dir(st_bi)
            idx_bi = json.loads((gen_bi / "index.json").read_text(encoding="utf-8"))
            self.assertEqual(idx_bi["core"]["2.0.0"]["builtin_models"], list(supported_builtins))

            qwen_dir = root / "qwen_w"
            qwen_gguf = _make_gguf(qwen_dir / "Qwen4-35B-A3B-UD-IQ4_XS.gguf", arch="qwen4exp", name="Qwen4")
            nc_dir = root / "nc_w"
            nc_gguf = _make_gguf(nc_dir / "Mistral-5-Nano-Maya-XS-IQ2_XXS.gguf", arch="nemochonk", name="NemoChonk")
            unavail_dir = root / "ds4_w"
            unavail_gguf = _make_gguf(unavail_dir / "DeepSeek-V4.1-Flash-Maya-XS.gguf", arch="deepseek4", name="DeepSeek-V4.1-Flash")

            # 1) Create offline built-in bundle and test inspect_bundle_release_plan + offline BootstrapRunner setup!
            mgr_tmp = inst_mgr.InstallManager(
                root / "data_b_prep",
                public_key=pub,
                production=True,
                allow_loopback_urls=True,
                require_repo_discovery=False,
            )
            bundle_bi = mgr_tmp.create_bundle(
                root / "builtin_subset.zip",
                idx_bi,
                gen_bi,
                core_versions=["2.0.0"],
                pack_versions={"cuda13": ["2.0.0"]},
                module_versions={},
            )
            with mock.patch.dict(repo_identity.PINNED_RELEASE_PUBLIC_KEYS, {"maya-v2-release-2026": pub.hex()}, clear=False):
                plan_ok = mgr_tmp.inspect_bundle_release_plan(bundle_bi, public_key=pub, required_modules=["qwen4moe"])
                self.assertEqual(plan_ok["modules"], [])
                self.assertEqual(plan_ok["builtin_models"], list(supported_builtins))
                self.assertEqual(plan_ok["available_models"], list(supported_builtins))
                with self.assertRaises(inst_mgr.BundleError):
                    mgr_tmp.inspect_bundle_release_plan(bundle_bi, public_key=pub, required_modules=["ds4"])

                # Offline built-in setup with selected local qwen4moe weights (both omitted modules and empty modules=())!
                off_core_bin: Optional[Path] = None
                for tag, mod_arg in (("omitted", None), ("empty", ())):
                    dd_off = root / f"data_bi_off_{tag}"
                    with mock.patch.dict(os.environ, {"MAYA_STUB_TRACE": str(trace_file)}):
                        res_off = bootstrap.run_headless_bootstrap(
                            bootstrap.BootstrapOptions(
                                data_dir=dd_off,
                                from_bundle=bundle_bi,
                                model_id="qwen4moe",
                                quant_id="UD-IQ4_XS",
                                model_dir=qwen_dir,
                                modules=mod_arg,
                                public_key=pub,
                                production=True,
                                allow_loopback_urls=True,
                                probe_binary=use_live_elf,
                            )
                        )
                    self.assertTrue(res_off.ok, f"offline built-in setup ({tag}) failed: {res_off.error}")
                    self.assertEqual(res_off.modules, ())
                    self.assertEqual(res_off.builtin_models, supported_builtins)
                    self.assertEqual(res_off.core_build_mode, ri.CORE_BUILD_MODE_BUILTIN)
                    self.assertEqual(res_off.selected_model_id, "qwen4moe")
                    if tag == "omitted":
                        off_core_bin = res_off.core_binary

                # Offline built-in setup with unavailable family (ds4) MUST fail closed!
                res_bad_off = bootstrap.run_headless_bootstrap(
                    bootstrap.BootstrapOptions(
                        data_dir=root / "data_bi_off_ds4",
                        from_bundle=bundle_bi,
                        model_id="ds4",
                        model_dir=unavail_dir,
                        public_key=pub,
                        production=True,
                        allow_loopback_urls=True,
                        probe_binary=use_live_elf,
                    )
                )
                self.assertFalse(res_bad_off.ok)
                self.assertIn("ds4", res_bad_off.error)

            # 2) Online built-in setup with selected local weights + read-only check + first server launch + model switch + unavailable rejection!
            class _BiOnlineHandler(BaseHTTPRequestHandler):
                def log_message(self, fmt: str, *args: Any) -> None:
                    pass

                def do_GET(self) -> None:  # noqa: N802
                    rel = self.path.lstrip("/")
                    fp = gen_bi / rel
                    if not fp.is_file():
                        self.send_response(404)
                        self.end_headers()
                        return
                    if rel == "index.json":
                        raw_txt = fp.read_text(encoding="utf-8")
                        doc = json.loads(
                            raw_txt.replace(
                                "https://github.com/mw00/MayaEngine/releases/download/v2.0.0",
                                f"http://127.0.0.1:{bi_on_port}",
                            )
                        )
                        doc.pop("signature", None)
                        signed_doc = crypto.sign_index(doc, seed, key_id="maya-v2-release-2026", force_pure_python=True)
                        data = json.dumps(signed_doc, indent=2, sort_keys=True).encode("utf-8")
                    else:
                        data = fp.read_bytes()
                    self.send_response(200)
                    self.send_header("Content-Length", str(len(data)))
                    self.end_headers()
                    self.wfile.write(data)

            httpd = ThreadingHTTPServer(("127.0.0.1", 0), _BiOnlineHandler)
            bi_on_port = httpd.server_address[1]
            ht = threading.Thread(target=httpd.serve_forever, daemon=True)
            ht.start()
            try:
                dd_live = root / "data_bi_live"
                with (
                    mock.patch.dict(repo_identity.PINNED_RELEASE_PUBLIC_KEYS, {"maya-v2-release-2026": pub.hex()}, clear=False),
                    mock.patch.dict(os.environ, {"MAYA_STUB_TRACE": str(trace_file)}),
                ):
                    res_on = bootstrap.run_headless_bootstrap(
                        bootstrap.BootstrapOptions(
                            data_dir=dd_live,
                            index_url=f"http://127.0.0.1:{bi_on_port}/index.json",
                            model_id="qwen4moe",
                            quant_id="UD-IQ4_XS",
                            model_dir=qwen_dir,
                            public_key=pub,
                            production=True,
                            allow_loopback_urls=True,
                            probe_binary=use_live_elf,
                        )
                    )
                    self.assertTrue(res_on.ok, f"online built-in setup failed: {res_on.error}")
                    self.assertEqual(res_on.modules, ())
                    self.assertEqual(res_on.builtin_models, supported_builtins)
                    assert res_on.core_binary is not None

                    if use_live_elf:
                        tlines = trace_file.read_text(encoding="utf-8").splitlines()
                        self.assertIn("--module-check --json", tlines)

                    # Read-only inspection performs ZERO subprocesses and retains verified builtin_models!
                    mgr_live = inst_mgr.InstallManager(
                        dd_live,
                        public_key=pub,
                        production=True,
                        allow_loopback_urls=True,
                        require_repo_discovery=False,
                    )
                    before_ro = len(trace_file.read_text(encoding="utf-8").splitlines()) if trace_file.exists() else 0
                    ro_live = mgr_live.verify_active_release_readonly(probe_binary=False)
                    after_ro = len(trace_file.read_text(encoding="utf-8").splitlines()) if trace_file.exists() else 0
                    self.assertEqual(before_ro, after_ro)
                    assert ro_live is not None
                    self.assertEqual(ro_live["modules"], {})
                    self.assertEqual(ro_live["builtin_models"], supported_builtins)
                    self.assertEqual(ro_live["available_models"], supported_builtins)

                    # Unavailable family rejected during online setup too!
                    res_on_bad = bootstrap.run_headless_bootstrap(
                        bootstrap.BootstrapOptions(
                            data_dir=root / "data_bi_on_ds4",
                            index_url=f"http://127.0.0.1:{bi_on_port}/index.json",
                            model_id="ds4",
                            model_dir=unavail_dir,
                            public_key=pub,
                            production=True,
                            allow_loopback_urls=True,
                            probe_binary=use_live_elf,
                        )
                    )
                    self.assertFalse(res_on_bad.ok)
                    self.assertIn("ds4", res_on_bad.error)

                    # Prepare managed configs on the HTTPS-signed offline built-in install (strict production allow_loopback=False)!
                    assert off_core_bin is not None
                    dd_prod_srv = root / "data_bi_off_omitted"
                    paths_live = maya_paths.resolve_paths(data_dir=dd_prod_srv)
                    paths_live.managed_configs_dir.mkdir(parents=True, exist_ok=True)
                    config_store.save_config(
                        paths_live.managed_configs_dir / "maya-nemochonk.json",
                        {
                            "model_id": "nemochonk",
                            "model_path": str(nc_gguf),
                            "backend": "cuda",
                            "gpus": [0],
                            "settings": {"ctx_max": 4096},
                        },
                    )
                    config_store.save_config(
                        paths_live.managed_configs_dir / "maya-ds4.json",
                        {
                            "model_id": "ds4",
                            "model_path": str(unavail_gguf),
                            "backend": "cuda",
                            "gpus": [0],
                            "settings": {"ctx_max": 4096},
                        },
                    )

                    # First server launch (production=True) + model switch (qwen4moe -> nemochonk) + reject ds4!
                    from maya_app.serve import engine_process as _ep

                    class _BiFakeEng:
                        def __init__(self, mid: str) -> None:
                            self._mid = mid
                            self.is_running = False
                            self.max_context = 4096
                            self.parallel = 1
                            self.info: Dict[str, Any] = {"model": mid, "eos": "2"}
                            self.handshake: Any = None

                        def start(self) -> Any:
                            self.is_running = True
                            self.handshake = _ep.ReadyHandshake(max_context=4096, info=dict(self.info))
                            return self.handshake

                        def close(self) -> None:
                            self.is_running = False

                        def cancel(self, _rid: int) -> None:
                            return None

                        def health(self) -> Dict[str, Any]:
                            return {"running": self.is_running, "status": "ok" if self.is_running else "stopped", "max_context": 4096, "parallel": 1, "active_slots": 0}

                        def generate(self, req: Any, **_kw: Any) -> Any:
                            evs = [
                                _ep.EngineEvent(kind="tok", token_id=5),
                                _ep.EngineEvent(kind="done", done=_ep.DoneStats(generated=1, prompt_tokens=len(req.prompt_ids), finish="stop")),
                            ]
                            return _HSlot(evs, rid=1, slot_id=0)

                    def _mk_fake_eng(spec: cli.LaunchSpec, **_kw: Any) -> Any:
                        return _BiFakeEng(spec.model_id)

                    def _mk_fake_tok(_mp: Any, *, eos_ids: Sequence[int] = (), **_kw: Any) -> Any:
                        return http_server.SimpleTokenizer(vocab={5: "ok"}, eos_ids=tuple(eos_ids) or (2,))

                    with (
                        mock.patch.object(cli, "create_engine_from_launch_spec", side_effect=_mk_fake_eng),
                        mock.patch.object(cli, "_load_tokenizer_for_model", side_effect=_mk_fake_tok),
                    ):
                        # Direct launch of unavailable ds4 fails closed BEFORE creating server!
                        with self.assertRaises(inst_mgr.InstallError):
                            cli.create_unified_runtime_server(
                                core_path=off_core_bin,
                                opts={"model": "ds4", "model_path": str(unavail_gguf), "backend": "cuda"},
                                paths=paths_live,
                                host="127.0.0.1",
                                port=0,
                                lazy_load=True,
                                enable_web_ui=False,
                                production=True,
                            )

                        # First launch with verified built-in qwen4moe succeeds!
                        srv_bi, _eng_bi, _hs_bi, _spec_bi = cli.create_unified_runtime_server(
                            core_path=off_core_bin,
                            opts={"model": "qwen4moe", "model_path": str(qwen_gguf), "backend": "cuda"},
                            paths=paths_live,
                            host="127.0.0.1",
                            port=0,
                            lazy_load=True,
                            enable_web_ui=False,
                            production=True,
                        )
                        _bh, bp = srv_bi.start_background()
                        try:
                            st_sess, hdrs_sess, raw_sess = _http_req(bp, "POST", "/api/session", body={})
                            self.assertEqual(st_sess, 200, raw_sess.decode("utf-8", "replace"))
                            sdoc = json.loads(raw_sess.decode("utf-8"))
                            ctrl_hdrs: Dict[str, str] = {
                                "X-Maya-Session": str(sdoc.get("session_token") or ""),
                                "X-Maya-CSRF": str(sdoc.get("csrf_token") or ""),
                            }
                            if hdrs_sess.get("set-cookie"):
                                ctrl_hdrs["Cookie"] = hdrs_sess["set-cookie"].split(";", 1)[0]

                            st_chat, _, raw_chat = _http_req(
                                bp,
                                "POST",
                                "/v1/chat/completions",
                                body={"model": "qwen4moe", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 4},
                                headers=ctrl_hdrs,
                            )
                            self.assertEqual(st_chat, 200, raw_chat.decode("utf-8", "replace"))

                            # Model switch to built-in nemochonk succeeds!
                            st_sw_ok, _, raw_sw_ok = _http_req(
                                bp,
                                "POST",
                                "/api/models/switch",
                                body={"file": "maya-nemochonk.json"},
                                headers=ctrl_hdrs,
                            )
                            self.assertEqual(st_sw_ok, 200, raw_sw_ok.decode("utf-8", "replace"))
                            self.assertEqual(srv_bi.config.model_id, "nemochonk")

                            # Model switch to unavailable ds4 is explicitly rejected and keeps nemochonk active!
                            st_sw_bad, _, raw_sw_bad = _http_req(
                                bp,
                                "POST",
                                "/api/models/switch",
                                body={"file": "maya-ds4.json"},
                                headers=ctrl_hdrs,
                            )
                            self.assertGreaterEqual(st_sw_bad, 400, raw_sw_bad.decode("utf-8", "replace"))
                            self.assertEqual(srv_bi.config.model_id, "nemochonk")
                        finally:
                            srv_bi.stop()
            finally:
                httpd.shutdown()
                httpd.server_close()
                ht.join(timeout=3.0)

    def test_m1_omitted_model_id_enforces_imported_family_across_bundle_online_and_local_reuse(self) -> None:
        """M1 (R5): Omitted --model with --model-dir derives required family from verified model_identity.canonical_family
        across bundle, online, and local reuse (plan, retry on active release change, and commit), preserving all state on failure."""
        with tempfile.TemporaryDirectory(prefix="maya-r5-m1-") as td:
            root = Path(td)
            seed, pub = crypto.generate_ed25519_keypair(force_pure_python=True)
            plat = ri.current_platform_id()
            ext = ".dll" if os.name == "nt" else ".so"
            bin_hdr = (
                (b"MZ" + b"\x00" * 58 + b"\x40\x00\x00\x00PE\x00\x00\x64\x86" + b"\x00" * 32)
                if os.name == "nt"
                else (b"\x7fELF\x02\x01\x01\x00" + b"\x00" * 56)
            )
            supported_builtins = ("nemochonk", "qwen4moe")

            src = root / "src"
            src.mkdir()
            eng_bi = src / ("maya-core.exe" if os.name == "nt" else "maya-core")
            eng_bi.write_bytes(bin_hdr + b"builtin-200")
            eng_bi.chmod(0o755)
            eng_mod = src / ("maya-core-mod.exe" if os.name == "nt" else "maya-core-mod")
            eng_mod.write_bytes(bin_hdr + b"modular-201")
            eng_mod.chmod(0o755)
            pack_so = src / f"maya-backend-cuda13{ext}"
            pack_so.write_bytes(bin_hdr + b"cuda13-200")
            mods_6 = {
                mid: _make_generated_module_dir(root / "mods6", mid, build_id="2.0.1-r5", lib_bytes=bin_hdr + mid.encode())
                for mid in ri.IN_SCOPE_MODELS
            }

            st_bi = root / "stage_bi"
            st_mod = root / "stage_mod"
            good_ver_200 = subprocess.CompletedProcess([str(eng_bi), "--version"], 0, "maya-core 2.0.0\n", "")
            app_201_dir = root / "app_whl_201"
            _build_minimal_wheel(app_201_dir / "maya_engine-2.0.1-py3-none-any.whl", version="2.0.1")
            with (
                mock.patch.dict(repo_identity.PINNED_RELEASE_PUBLIC_KEYS, {"maya-v2-release-2026": pub.hex()}, clear=False),
                mock.patch("tools.check_version_consistency.subprocess.run", return_value=good_ver_200),
            ):
                maya_core_release_pack.stage_production_release(
                    out_dir=st_bi,
                    engine_bin=eng_bi,
                    version="2.0.0",
                    platform_id=plat,
                    base_url="https://github.com/mw00/MayaEngine/releases/download/v2.0.0",
                    signing_seed=seed,
                    packs={"cuda13": pack_so},
                    modules={},
                    core_build_mode=ri.CORE_BUILD_MODE_BUILTIN,
                    builtin_models=supported_builtins,
                    models_dir=REPO_ROOT / "models",
                    repo_root=REPO_ROOT,
                    ed25519_backend="pure",
                    enforce_version_consistency=True,
                )
            with (
                mock.patch.dict(repo_identity.PINNED_RELEASE_PUBLIC_KEYS, {"maya-v2-release-2026": pub.hex()}, clear=False),
                mock.patch(
                    "tools.check_version_consistency.check_version_consistency",
                    return_value={"passed": True, "release_approved": True, "version": "2.0.1", "findings": []},
                ),
            ):
                maya_core_release_pack.stage_production_release(
                    out_dir=st_mod,
                    engine_bin=eng_mod,
                    version="2.0.1",
                    platform_id=plat,
                    base_url="https://github.com/mw00/MayaEngine/releases/download/v2.0.1",
                    signing_seed=seed,
                    packs={"cuda13": pack_so},
                    modules=mods_6,
                    app_dir=app_201_dir,
                    core_build_mode=ri.CORE_BUILD_MODE_MODULAR,
                    models_dir=REPO_ROOT / "models",
                    repo_root=REPO_ROOT,
                    ed25519_backend="pure",
                    enforce_version_consistency=True,
                )

            gen_bi = maya_core_release_pack.resolve_stage_generation_dir(st_bi)
            idx_bi = json.loads((gen_bi / "index.json").read_text(encoding="utf-8"))
            gen_mod = maya_core_release_pack.resolve_stage_generation_dir(st_mod)
            idx_mod = json.loads((gen_mod / "index.json").read_text(encoding="utf-8"))

            mgr_prep = inst_mgr.InstallManager(
                root / "prep",
                public_key=pub,
                production=True,
                allow_loopback_urls=True,
                require_repo_discovery=False,
            )
            bundle_bi = mgr_prep.create_bundle(
                root / "bundle_bi.zip",
                idx_bi,
                gen_bi,
                core_versions=["2.0.0"],
                pack_versions={"cuda13": ["2.0.0"]},
                module_versions={},
            )
            bundle_mod = mgr_prep.create_bundle(
                root / "bundle_mod.zip",
                idx_mod,
                gen_mod,
                core_versions=["2.0.1"],
                pack_versions={"cuda13": ["2.0.1"]},
                module_versions={mid: ["2.0.1"] for mid in ri.IN_SCOPE_MODELS},
            )

            # R5-2: Use neutral enclosing folder names (NOT canonical family IDs!) across all 3 flows!
            qwen_dir = root / "weights"
            qwen_gguf = _make_gguf(qwen_dir / "Qwen4-35B-A3B-UD-IQ4_XS.gguf", arch="qwen4exp", name="Qwen4")
            ds4_dir = root / "weights_ds4"
            _make_gguf(ds4_dir / "DeepSeek-V4.1-Flash-Maya-XS.gguf", arch="deepseek4", name="DeepSeek-V4.1-Flash")

            def _snapshot_state(dd: Path) -> Dict[str, Optional[bytes]]:
                ps = maya_paths.resolve_paths(data_dir=dd)
                out: Dict[str, Optional[bytes]] = {}
                for lbl, p in (
                    ("active", ps.active_release_file),
                    ("library", ps.library_file),
                    ("selection", ps.config_dir / "selected_model.json"),
                ):
                    out[lbl] = p.read_bytes() if p.is_file() else None
                if ps.managed_configs_dir.is_dir():
                    for cf in sorted(ps.managed_configs_dir.glob("*.json")):
                        out[f"cfg:{cf.name}"] = cf.read_bytes()
                return out

            with mock.patch.dict(repo_identity.PINNED_RELEASE_PUBLIC_KEYS, {"maya-v2-release-2026": pub.hex()}, clear=False):
                # --- Flow 1: Offline bundle with omitted --model and neutral folder "weights" (M1 / R5-2 / R5-4) ---
                dd_b = root / "data_bundle"
                res_b_ok = bootstrap.run_headless_bootstrap(
                    bootstrap.BootstrapOptions(
                        data_dir=dd_b,
                        from_bundle=bundle_bi,
                        model_id=None,
                        quant_id=None,
                        model_dir=qwen_dir,
                        public_key=pub,
                        production=True,
                        allow_loopback_urls=True,
                        probe_binary=False,
                    )
                )
                self.assertTrue(res_b_ok.ok, f"bundle supported omitted --model failed: {res_b_ok.error}")
                self.assertEqual(res_b_ok.selected_model_id, "qwen4moe")
                self.assertIsNotNone(res_b_ok.managed_config_path)
                self.assertEqual(res_b_ok.managed_config_path.name, "qwen4moe.json")
                self.assertEqual(res_b_ok.core_build_mode, ri.CORE_BUILD_MODE_BUILTIN)
                self.assertEqual(res_b_ok.builtin_models, supported_builtins)
                lib_b = json.loads(maya_paths.resolve_paths(data_dir=dd_b).library_file.read_text(encoding="utf-8"))
                self.assertIn("weights", lib_b["models"])
                self.assertEqual(lib_b["models"]["weights"]["name"], "weights")
                self.assertEqual(lib_b["models"]["weights"]["model_identity"]["canonical_family"], "qwen4moe")
                # Saved selection is launchable by production cli check!
                cli._verify_production_selection(
                    opts={"model": "qwen4moe", "backend": "cuda"},
                    data_dir=dd_b,
                    model_path=qwen_gguf,
                    production=True,
                )

                # Explicit selection conflict (--model nemochonk vs weights holding qwen4moe) rejected cleanly!
                snap_before_conflict = _snapshot_state(dd_b)
                self.assertIsNotNone(snap_before_conflict["active"], "R5-4: pre-existing active_release.json must exist")
                res_conflict = bootstrap.run_headless_bootstrap(
                    bootstrap.BootstrapOptions(
                        data_dir=dd_b,
                        from_bundle=bundle_bi,
                        model_id="nemochonk",
                        model_dir=qwen_dir,
                        public_key=pub,
                        production=True,
                        allow_loopback_urls=True,
                        probe_binary=False,
                    )
                )
                self.assertFalse(res_conflict.ok)
                self.assertEqual(_snapshot_state(dd_b), snap_before_conflict)

                # Unsupported local folder (weights_ds4) with omitted --model MUST fail and preserve ALL 4 state surfaces!
                snap_b_before = _snapshot_state(dd_b)
                self.assertIsNotNone(snap_b_before["active"])
                res_b_bad = bootstrap.run_headless_bootstrap(
                    bootstrap.BootstrapOptions(
                        data_dir=dd_b,
                        from_bundle=bundle_bi,
                        model_id=None,
                        quant_id=None,
                        model_dir=ds4_dir,
                        public_key=pub,
                        production=True,
                        allow_loopback_urls=True,
                        probe_binary=False,
                    )
                )
                self.assertFalse(res_b_bad.ok, "bundle unsupported omitted --model must fail")
                self.assertIn("ds4", res_b_bad.error)
                self.assertEqual(_snapshot_state(dd_b), snap_b_before)

                # --- Flow 2: Online install with omitted --model, neutral folder "weights", and concurrent rebase retry ---
                class _R5OnlineHandler(BaseHTTPRequestHandler):
                    def log_message(self, fmt: str, *args: Any) -> None:
                        pass

                    def do_GET(self) -> None:  # noqa: N802
                        rel = self.path.lstrip("/")
                        fp = gen_bi / rel
                        if not fp.is_file():
                            self.send_response(404)
                            self.end_headers()
                            return
                        if rel == "index.json":
                            raw_txt = fp.read_text(encoding="utf-8")
                            doc = json.loads(
                                raw_txt.replace(
                                    "https://github.com/mw00/MayaEngine/releases/download/v2.0.0",
                                    f"http://127.0.0.1:{on_port}",
                                )
                            )
                            doc.pop("signature", None)
                            signed = crypto.sign_index(doc, seed, key_id="maya-v2-release-2026", force_pure_python=True)
                            data = json.dumps(signed, indent=2, sort_keys=True).encode("utf-8")
                        else:
                            data = fp.read_bytes()
                        self.send_response(200)
                        self.send_header("Content-Length", str(len(data)))
                        self.end_headers()
                        self.wfile.write(data)

                httpd = ThreadingHTTPServer(("127.0.0.1", 0), _R5OnlineHandler)
                on_port = httpd.server_address[1]
                ht = threading.Thread(target=httpd.serve_forever, daemon=True)
                ht.start()
                try:
                    dd_on = root / "data_online"
                    res_on_ok = bootstrap.run_headless_bootstrap(
                        bootstrap.BootstrapOptions(
                            data_dir=dd_on,
                            index_url=f"http://127.0.0.1:{on_port}/index.json",
                            model_id=None,
                            quant_id=None,
                            model_dir=qwen_dir,
                            public_key=pub,
                            production=True,
                            allow_loopback_urls=True,
                            probe_binary=False,
                        )
                    )
                    self.assertTrue(res_on_ok.ok, f"online supported omitted --model failed: {res_on_ok.error}")
                    self.assertEqual(res_on_ok.selected_model_id, "qwen4moe")
                    self.assertEqual(res_on_ok.managed_config_path.name, "qwen4moe.json")
                    self.assertEqual(res_on_ok.builtin_models, supported_builtins)

                    snap_on_before = _snapshot_state(dd_on)
                    self.assertIsNotNone(snap_on_before["active"])
                    res_on_bad = bootstrap.run_headless_bootstrap(
                        bootstrap.BootstrapOptions(
                            data_dir=dd_on,
                            index_url=f"http://127.0.0.1:{on_port}/index.json",
                            model_id=None,
                            quant_id=None,
                            model_dir=ds4_dir,
                            public_key=pub,
                            production=True,
                            allow_loopback_urls=True,
                            probe_binary=False,
                        )
                    )
                    self.assertFalse(res_on_bad.ok, "online unsupported omitted --model must fail")
                    self.assertIn("ds4", res_on_bad.error)
                    self.assertEqual(_snapshot_state(dd_on), snap_on_before)

                    # R5-4 (R7): Online retry when active release switches mid-download before staging lock!
                    # Count ONLY online stage attempts (strictly excluding nested bundle install), verify
                    # expected generation snapshots differ in exact order, and compare final inventory!
                    dd_on_retry = root / "data_online_retry"
                    mgr_on_r = inst_mgr.InstallManager(
                        dd_on_retry,
                        public_key=pub,
                        production=True,
                        allow_loopback_urls=True,
                        require_repo_discovery=False,
                    )
                    mgr_on_r.install_from_bundle(bundle_bi, probe_binary=False)
                    snap_initial = mgr_on_r._snapshot_active_generation()
                    self.assertTrue(all(snap_initial), "R5-4: initial active generation snapshot must be non-empty")
                    real_stage_act = inst_mgr.InstallManager._stage_and_activate_release_set
                    online_attempts = {"count": 0, "concurrent_errors": 0}
                    online_expected_snaps: List[Any] = []
                    snap_after_switch_holder: Dict[str, Any] = {"snap": None}

                    def _switch_during_online_stage(self_m: inst_mgr.InstallManager, *a: Any, **kw: Any) -> Any:
                        src_s = str(kw.get("source") or "")
                        if src_s.startswith("bundle:"):
                            return real_stage_act(self_m, *a, **kw)
                        online_attempts["count"] += 1
                        online_expected_snaps.append(kw.get("expected_active_snapshot"))
                        if online_attempts["count"] == 1:
                            self_m.install_from_bundle(bundle_mod, probe_binary=False)
                            snap_after_switch_holder["snap"] = self_m._snapshot_active_generation()
                        try:
                            return real_stage_act(self_m, *a, **kw)
                        except inst_mgr._ConcurrentActiveReleaseError:
                            online_attempts["concurrent_errors"] += 1
                            raise

                    with mock.patch.object(
                        inst_mgr.InstallManager, "_stage_and_activate_release_set", _switch_during_online_stage
                    ):
                        res_on_rebase = bootstrap.run_headless_bootstrap(
                            bootstrap.BootstrapOptions(
                                data_dir=dd_on_retry,
                                index_url=f"http://127.0.0.1:{on_port}/index.json",
                                model_id=None,
                                quant_id=None,
                                model_dir=qwen_dir,
                                public_key=pub,
                                production=True,
                                allow_loopback_urls=True,
                                probe_binary=False,
                            )
                        )
                    self.assertEqual(
                        online_attempts["count"],
                        2,
                        "R5-4: online stage must run exactly twice (initial rejected + rebased retry), excluding nested bundle",
                    )
                    self.assertEqual(
                        online_attempts["concurrent_errors"],
                        1,
                        "R5-4: first online stage attempt must raise _ConcurrentActiveReleaseError",
                    )
                    self.assertEqual(len(online_expected_snaps), 2)
                    self.assertEqual(online_expected_snaps[0], snap_initial)
                    self.assertIsNotNone(snap_after_switch_holder["snap"])
                    self.assertEqual(online_expected_snaps[1], snap_after_switch_holder["snap"])
                    self.assertNotEqual(online_expected_snaps[0], online_expected_snaps[1])
                    self.assertTrue(res_on_rebase.ok, f"online rebase retry failed: {res_on_rebase.error}")
                    self.assertEqual(res_on_rebase.selected_model_id, "qwen4moe")
                    self.assertEqual(res_on_rebase.active_version, "2.0.0")
                    self.assertIsNotNone(_snapshot_state(dd_on_retry)["active"])
                    final_rebased_inv = mgr_on_r.verify_active_release(probe_binary=False)
                    self.assertEqual(final_rebased_inv["version"], "2.0.0")
                    self.assertEqual(final_rebased_inv["core_build_mode"], ri.CORE_BUILD_MODE_BUILTIN)
                    self.assertEqual(tuple(final_rebased_inv["builtin_models"]), supported_builtins)
                    self.assertEqual(dict(final_rebased_inv["modules"]), {})
                    self.assertIn("cuda13", tuple(final_rebased_inv["packs"]))
                finally:
                    httpd.shutdown()
                    httpd.server_close()
                    ht.join(timeout=3.0)

                # --- Flow 3: Local reuse (plan, exact external pins, lost/empty pointer, concurrent switch retry, commit) ---
                # 3a) Supported (neutral folder "weights") and unsupported ("weights_ds4") local reuse against built-in subset
                dd_loc = root / "data_local"
                mgr_loc = inst_mgr.InstallManager(
                    dd_loc,
                    public_key=pub,
                    production=True,
                    allow_loopback_urls=True,
                    require_repo_discovery=False,
                )
                mgr_loc.install_from_bundle(bundle_bi, probe_binary=False)

                res_loc_ok = bootstrap.run_headless_bootstrap(
                    bootstrap.BootstrapOptions(
                        data_dir=dd_loc,
                        model_id=None,
                        quant_id=None,
                        model_dir=qwen_dir,
                        public_key=pub,
                        production=True,
                        allow_loopback_urls=True,
                        probe_binary=False,
                    )
                )
                self.assertTrue(res_loc_ok.ok, f"local reuse supported omitted --model failed: {res_loc_ok.error}")
                self.assertEqual(res_loc_ok.selected_model_id, "qwen4moe")
                self.assertEqual(res_loc_ok.managed_config_path.name, "qwen4moe.json")
                self.assertEqual(res_loc_ok.builtin_models, supported_builtins)

                snap_loc_before = _snapshot_state(dd_loc)
                self.assertIsNotNone(snap_loc_before["active"])
                res_loc_bad = bootstrap.run_headless_bootstrap(
                    bootstrap.BootstrapOptions(
                        data_dir=dd_loc,
                        model_id=None,
                        quant_id=None,
                        model_dir=ds4_dir,
                        public_key=pub,
                        production=True,
                        allow_loopback_urls=True,
                        probe_binary=False,
                    )
                )
                self.assertFalse(res_loc_bad.ok, "local reuse unsupported omitted --model must fail")
                self.assertIn("ds4", res_loc_bad.error)
                self.assertEqual(_snapshot_state(dd_loc), snap_loc_before)

                # 3b) Concurrent active release change removing ds4: capture competing writer's pointer right after switch!
                dd_race = root / "data_race"
                ps_race = maya_paths.resolve_paths(data_dir=dd_race)
                mgr_race = inst_mgr.InstallManager(
                    dd_race,
                    public_key=pub,
                    production=True,
                    allow_loopback_urls=True,
                    require_repo_discovery=False,
                )
                mgr_race.install_from_bundle(bundle_mod, probe_binary=False)
                res_seed = bootstrap.run_headless_bootstrap(
                    bootstrap.BootstrapOptions(
                        data_dir=dd_race,
                        model_id="qwen4moe",
                        model_dir=qwen_dir,
                        public_key=pub,
                        production=True,
                        allow_loopback_urls=True,
                        probe_binary=False,
                    )
                )
                self.assertTrue(res_seed.ok, res_seed.error)
                snap_race_pre = _snapshot_state(dd_race)
                self.assertIsNotNone(snap_race_pre["active"])

                real_commit = inst_mgr.InstallManager.commit_staged_bootstrap_state
                switched_to_bi: Dict[str, Any] = {"done": False, "active_bytes": None}

                def _switch_to_bi_once(self_m: inst_mgr.InstallManager, *args: Any, **kwargs: Any) -> Any:
                    if not switched_to_bi["done"]:
                        switched_to_bi["done"] = True
                        self_m.install_from_bundle(bundle_bi, probe_binary=False)
                        switched_to_bi["active_bytes"] = ps_race.active_release_file.read_bytes()
                    return real_commit(self_m, *args, **kwargs)

                with mock.patch.object(inst_mgr.InstallManager, "commit_staged_bootstrap_state", _switch_to_bi_once):
                    res_race_bad = bootstrap.run_headless_bootstrap(
                        bootstrap.BootstrapOptions(
                            data_dir=dd_race,
                            model_id=None,
                            quant_id=None,
                            model_dir=ds4_dir,
                            public_key=pub,
                            production=True,
                            allow_loopback_urls=True,
                            probe_binary=False,
                        )
                    )
                self.assertTrue(switched_to_bi["done"])
                self.assertIsNotNone(switched_to_bi["active_bytes"])
                self.assertNotEqual(switched_to_bi["active_bytes"], snap_race_pre["active"])
                self.assertFalse(res_race_bad.ok, "concurrent switch removing ds4 must reject on retry")
                self.assertIn("ds4", res_race_bad.error)
                snap_race_post = _snapshot_state(dd_race)
                # Compare ALL 4 state surfaces against the latest legitimate writer!
                self.assertEqual(snap_race_post["active"], switched_to_bi["active_bytes"])
                self.assertEqual(snap_race_post["selection"], snap_race_pre["selection"])
                self.assertEqual(snap_race_post["library"], snap_race_pre["library"])
                self.assertEqual(snap_race_post.get("cfg:qwen4moe.json"), snap_race_pre.get("cfg:qwen4moe.json"))
                self.assertNotIn("cfg:ds4.json", snap_race_post)
                ro_race = mgr_race.verify_active_release_readonly(probe_binary=False)
                assert ro_race is not None
                self.assertEqual(ro_race["version"], "2.0.0")
                self.assertEqual(ro_race["core_build_mode"], ri.CORE_BUILD_MODE_BUILTIN)

                # 3c) Concurrent switch where retry target DOES support the imported family (qwen4moe, no external pin)!
                mgr_race.install_from_bundle(bundle_mod, probe_binary=False)
                switched_ok: Dict[str, Any] = {"done": False, "active_bytes": None}

                def _switch_to_bi_supported_once(self_m: inst_mgr.InstallManager, *args: Any, **kwargs: Any) -> Any:
                    if not switched_ok["done"]:
                        switched_ok["done"] = True
                        self_m.install_from_bundle(bundle_bi, probe_binary=False)
                        switched_ok["active_bytes"] = ps_race.active_release_file.read_bytes()
                    return real_commit(self_m, *args, **kwargs)

                with mock.patch.object(inst_mgr.InstallManager, "commit_staged_bootstrap_state", _switch_to_bi_supported_once):
                    res_race_ok = bootstrap.run_headless_bootstrap(
                        bootstrap.BootstrapOptions(
                            data_dir=dd_race,
                            model_id=None,
                            quant_id=None,
                            model_dir=qwen_dir,
                            public_key=pub,
                            production=True,
                            allow_loopback_urls=True,
                            probe_binary=False,
                        )
                    )
                self.assertTrue(switched_ok["done"])
                self.assertTrue(res_race_ok.ok, f"supported retry after switch failed: {res_race_ok.error}")
                self.assertEqual(res_race_ok.selected_model_id, "qwen4moe")
                self.assertEqual(res_race_ok.active_version, "2.0.0")
                self.assertEqual(res_race_ok.core_build_mode, ri.CORE_BUILD_MODE_BUILTIN)
                self.assertEqual(res_race_ok.builtin_models, supported_builtins)
                self.assertEqual(_snapshot_state(dd_race)["active"], switched_ok["active_bytes"])

                # 3d) M1 (R6): Exact external module version pins (mismatched pin qwen4moe@2.0.0 vs installed 2.0.1,
                #     AND removal of pinned external module on concurrent switch to built-in-only 2.0.0 retaining Qwen)!
                mgr_race.install_from_bundle(bundle_mod, probe_binary=False)
                snap_pin_pre = _snapshot_state(dd_race)
                self.assertIsNotNone(snap_pin_pre["active"])
                mismatched_pins = tuple(
                    ("qwen4moe@2.0.0" if mid == "qwen4moe" else f"{mid}@2.0.1")
                    for mid in ri.IN_SCOPE_MODELS
                )
                res_pin_bad = bootstrap.run_headless_bootstrap(
                    bootstrap.BootstrapOptions(
                        data_dir=dd_race,
                        model_id=None,
                        quant_id=None,
                        model_dir=qwen_dir,
                        modules=mismatched_pins,
                        public_key=pub,
                        production=True,
                        allow_loopback_urls=True,
                        probe_binary=False,
                    )
                )
                self.assertFalse(res_pin_bad.ok, "M1: mismatched pin qwen4moe@2.0.0 vs installed 2.0.1 MUST fail")
                self.assertIn("qwen4moe@2.0.0", res_pin_bad.error)
                self.assertEqual(_snapshot_state(dd_race), snap_pin_pre)

                matching_pins = tuple(f"{mid}@2.0.1" for mid in ri.IN_SCOPE_MODELS)
                switched_pin_loss: Dict[str, Any] = {"done": False, "active_bytes": None}

                def _switch_to_bi_drop_pin(self_m: inst_mgr.InstallManager, *args: Any, **kwargs: Any) -> Any:
                    if not switched_pin_loss["done"]:
                        switched_pin_loss["done"] = True
                        self_m.install_from_bundle(bundle_bi, probe_binary=False)
                        switched_pin_loss["active_bytes"] = ps_race.active_release_file.read_bytes()
                    return real_commit(self_m, *args, **kwargs)

                with mock.patch.object(inst_mgr.InstallManager, "commit_staged_bootstrap_state", _switch_to_bi_drop_pin):
                    res_pin_lost = bootstrap.run_headless_bootstrap(
                        bootstrap.BootstrapOptions(
                            data_dir=dd_race,
                            model_id=None,
                            quant_id=None,
                            model_dir=qwen_dir,
                            modules=matching_pins,
                            public_key=pub,
                            production=True,
                            allow_loopback_urls=True,
                            probe_binary=False,
                        )
                    )
                self.assertTrue(switched_pin_loss["done"])
                self.assertFalse(
                    res_pin_lost.ok,
                    "M1: switch to built-in-only removing pinned external qwen4moe@2.0.1 MUST fail despite built-in Qwen",
                )
                snap_pin_lost_post = _snapshot_state(dd_race)
                self.assertEqual(snap_pin_lost_post["active"], switched_pin_loss["active_bytes"])
                self.assertEqual(snap_pin_lost_post["selection"], snap_pin_pre["selection"])
                self.assertEqual(snap_pin_lost_post["library"], snap_pin_pre["library"])
                self.assertEqual(snap_pin_lost_post.get("cfg:qwen4moe.json"), snap_pin_pre.get("cfg:qwen4moe.json"))

                # 3e) M1 (R6): Loss or emptying of active_release.json with CPU enabled MUST fail and write nothing,
                #     while preserving the intentional library-only cli setup path when no active release exists!
                dd_lost = root / "data_lost_ptr"
                ps_lost = maya_paths.resolve_paths(data_dir=dd_lost)
                mgr_lost = inst_mgr.InstallManager(
                    dd_lost,
                    public_key=pub,
                    production=True,
                    allow_loopback_urls=True,
                    require_repo_discovery=False,
                )
                mgr_lost.install_from_bundle(bundle_bi, probe_binary=False)
                snap_lost_pre = _snapshot_state(dd_lost)
                self.assertIsNotNone(snap_lost_pre["active"])
                unlinked_once = {"done": False}

                def _unlink_active_before_commit(self_m: inst_mgr.InstallManager, *args: Any, **kwargs: Any) -> Any:
                    if not unlinked_once["done"]:
                        unlinked_once["done"] = True
                        ps_lost.active_release_file.unlink()
                    return real_commit(self_m, *args, **kwargs)

                with mock.patch.object(inst_mgr.InstallManager, "commit_staged_bootstrap_state", _unlink_active_before_commit):
                    res_lost_cpu = bootstrap.run_headless_bootstrap(
                        bootstrap.BootstrapOptions(
                            data_dir=dd_lost,
                            model_id=None,
                            quant_id=None,
                            model_dir=qwen_dir,
                            backend="cpu",
                            allow_cpu=True,
                            packs=None,
                            public_key=pub,
                            production=True,
                            allow_loopback_urls=True,
                            probe_binary=False,
                        )
                    )
                self.assertTrue(unlinked_once["done"])
                self.assertFalse(res_lost_cpu.ok, "M1: vanished active_release.json with CPU enabled MUST fail")
                snap_lost_post = _snapshot_state(dd_lost)
                self.assertIsNone(snap_lost_post["active"])
                self.assertIsNone(snap_lost_post["selection"])
                self.assertIsNone(snap_lost_post["library"])
                self.assertNotIn("cfg:qwen4moe.json", snap_lost_post)

                # Emptied release_key JSON object (`{"release_key": ""}`) with CPU enabled (both direct bootstrap and cli setup)!
                empty_ptr_bytes = b'{"release_key": ""}\n'
                ps_lost.active_release_file.write_bytes(empty_ptr_bytes)
                snap_empty_pre = _snapshot_state(dd_lost)
                self.assertEqual(snap_empty_pre["active"], empty_ptr_bytes)
                res_empty_cpu = bootstrap.run_headless_bootstrap(
                    bootstrap.BootstrapOptions(
                        data_dir=dd_lost,
                        model_id=None,
                        quant_id=None,
                        model_dir=qwen_dir,
                        backend="cpu",
                        allow_cpu=True,
                        packs=None,
                        public_key=pub,
                        production=True,
                        allow_loopback_urls=True,
                        probe_binary=False,
                    )
                )
                self.assertFalse(res_empty_cpu.ok, "M1: empty release_key pointer with CPU enabled MUST fail")
                self.assertEqual(_snapshot_state(dd_lost), snap_empty_pre)

                out_ec, err_ec = io.StringIO(), io.StringIO()
                with redirect_stdout(out_ec), redirect_stderr(err_ec):
                    rc_empty_cli = cli.main([
                        "setup",
                        "--model-dir", str(qwen_dir),
                        "--cpu",
                        "--data-dir", str(dd_lost),
                        "--public-key", pub.hex(),
                        "--allow-loopback",
                        "--no-probe",
                    ])
                self.assertNotEqual(rc_empty_cli, 0, "M1: cli setup with empty release_key pointer MUST fail")
                self.assertEqual(_snapshot_state(dd_lost), snap_empty_pre)

                # Intentional library-only cli setup path (no active_release.json present at all) stays preserved!
                dd_libonly = root / "data_libonly"
                ps_libonly = maya_paths.resolve_paths(data_dir=dd_libonly)
                out_lo, err_lo = io.StringIO(), io.StringIO()
                with redirect_stdout(out_lo), redirect_stderr(err_lo):
                    rc_libonly = cli.main([
                        "setup",
                        "--model-dir", str(qwen_dir),
                        "--data-dir", str(dd_libonly),
                    ])
                self.assertEqual(rc_libonly, 0, err_lo.getvalue())
                self.assertFalse(ps_libonly.active_release_file.exists())
                self.assertTrue(ps_libonly.library_file.is_file())
                self.assertFalse((ps_libonly.config_dir / "selected_model.json").exists())

    def test_r4_2_bootstrap_rollback_forwards_builtin_models_and_core_build_mode(self) -> None:
        """R4-2: BootstrapRunner.rollback forwards builtin_models and core_build_mode matching read-only inspection for both built-in and modular rollbacks."""
        with tempfile.TemporaryDirectory(prefix="maya-r5-r4-2-") as td:
            root = Path(td)
            seed, pub = crypto.generate_ed25519_keypair(force_pure_python=True)
            plat = ri.current_platform_id()
            ext = ".dll" if os.name == "nt" else ".so"
            bin_hdr = (
                (b"MZ" + b"\x00" * 58 + b"\x40\x00\x00\x00PE\x00\x00\x64\x86" + b"\x00" * 32)
                if os.name == "nt"
                else (b"\x7fELF\x02\x01\x01\x00" + b"\x00" * 56)
            )
            supported_builtins = ("nemochonk", "qwen4moe")
            src = root / "src"
            src.mkdir()
            eng_200 = src / ("maya-core.exe" if os.name == "nt" else "maya-core")
            eng_200.write_bytes(bin_hdr + b"core-200")
            eng_200.chmod(0o755)
            eng_201 = src / ("maya-core-201.exe" if os.name == "nt" else "maya-core-201")
            eng_201.write_bytes(bin_hdr + b"core-201")
            eng_201.chmod(0o755)
            pack_so = src / f"maya-backend-cuda13{ext}"
            pack_so.write_bytes(bin_hdr + b"cuda13")
            mods_200 = {
                mid: _make_generated_module_dir(root / "m200", mid, build_id="2.0.0-rb", lib_bytes=bin_hdr + mid.encode())
                for mid in ri.IN_SCOPE_MODELS
            }
            mods_201 = {
                mid: _make_generated_module_dir(root / "m201", mid, build_id="2.0.1-rb", lib_bytes=bin_hdr + mid.encode() + b"1")
                for mid in ri.IN_SCOPE_MODELS
            }

            def _stage_and_bundle(tag: str, ver: str, eng: Path, mode: str, mods: Dict[str, Path]) -> Path:
                st_dir = root / f"st_{tag}"
                app_arg: Optional[Path] = None
                vc_cm: Any = mock.patch(
                    "tools.check_version_consistency.subprocess.run",
                    return_value=subprocess.CompletedProcess([str(eng), "--version"], 0, f"maya-core {ver}\n", ""),
                )
                if ver != "2.0.0":
                    app_arg = root / f"app_whl_{tag}"
                    _build_minimal_wheel(app_arg / f"maya_engine-{ver}-py3-none-any.whl", version=ver)
                    vc_cm = mock.patch(
                        "tools.check_version_consistency.check_version_consistency",
                        return_value={"passed": True, "release_approved": True, "version": ver, "findings": []},
                    )
                with (
                    mock.patch.dict(repo_identity.PINNED_RELEASE_PUBLIC_KEYS, {"maya-v2-release-2026": pub.hex()}, clear=False),
                    vc_cm,
                ):
                    maya_core_release_pack.stage_production_release(
                        out_dir=st_dir,
                        engine_bin=eng,
                        version=ver,
                        platform_id=plat,
                        base_url=f"https://github.com/mw00/MayaEngine/releases/download/v{ver}",
                        signing_seed=seed,
                        packs={"cuda13": pack_so},
                        modules=mods,
                        app_dir=app_arg,
                        core_build_mode=mode,
                        builtin_models=(supported_builtins if mode == ri.CORE_BUILD_MODE_BUILTIN else None),
                        models_dir=REPO_ROOT / "models",
                        repo_root=REPO_ROOT,
                        ed25519_backend="pure",
                        enforce_version_consistency=True,
                    )
                gen = maya_core_release_pack.resolve_stage_generation_dir(st_dir)
                idx = json.loads((gen / "index.json").read_text(encoding="utf-8"))
                mp = inst_mgr.InstallManager(root / f"prep_{tag}", public_key=pub, production=True, require_repo_discovery=False)
                return mp.create_bundle(
                    root / f"b_{tag}.zip",
                    idx,
                    gen,
                    core_versions=[ver],
                    pack_versions={"cuda13": [ver]},
                    module_versions={mid: [ver] for mid in mods},
                )

            b_bi_200 = _stage_and_bundle("bi200", "2.0.0", eng_200, ri.CORE_BUILD_MODE_BUILTIN, {})
            b_mod_201 = _stage_and_bundle("mod201", "2.0.1", eng_201, ri.CORE_BUILD_MODE_MODULAR, mods_201)
            b_mod_200 = _stage_and_bundle("mod200", "2.0.0", eng_200, ri.CORE_BUILD_MODE_MODULAR, mods_200)
            b_bi_201 = _stage_and_bundle("bi201", "2.0.1", eng_201, ri.CORE_BUILD_MODE_BUILTIN, {})

            with mock.patch.dict(repo_identity.PINNED_RELEASE_PUBLIC_KEYS, {"maya-v2-release-2026": pub.hex()}, clear=False):
                # 1) Built-in target rollback: 2.0.0 built-in -> 2.0.1 modular -> rollback to 2.0.0 built-in
                dd_bi = root / "data_rb_bi"
                mgr_bi = inst_mgr.InstallManager(dd_bi, public_key=pub, production=True, require_repo_discovery=False)
                mgr_bi.install_from_bundle(b_bi_200, probe_binary=False)
                mgr_bi.install_from_bundle(b_mod_201, probe_binary=False)
                runner_bi = bootstrap.BootstrapRunner(resolve_paths(data_dir=dd_bi))
                rb_bi = runner_bi.rollback(probe_binary=False)
                self.assertTrue(rb_bi.ok, rb_bi.error)
                ro_bi = mgr_bi.verify_active_release_readonly(probe_binary=False)
                assert ro_bi is not None
                self.assertEqual(rb_bi.active_version, ro_bi["version"])
                self.assertEqual(rb_bi.core_build_mode, ri.CORE_BUILD_MODE_BUILTIN)
                self.assertEqual(rb_bi.core_build_mode, ro_bi["core_build_mode"])
                self.assertEqual(rb_bi.builtin_models, supported_builtins)
                self.assertEqual(rb_bi.builtin_models, ro_bi["builtin_models"])
                self.assertEqual(rb_bi.modules, tuple(sorted((ro_bi.get("modules") or {}).keys())))
                self.assertEqual(rb_bi.packs, tuple(ro_bi["packs"]))

                # 2) Modular target rollback: 2.0.0 modular -> 2.0.1 built-in -> rollback to 2.0.0 modular
                dd_mod = root / "data_rb_mod"
                mgr_mod = inst_mgr.InstallManager(dd_mod, public_key=pub, production=True, require_repo_discovery=False)
                mgr_mod.install_from_bundle(b_mod_200, probe_binary=False)
                mgr_mod.install_from_bundle(b_bi_201, probe_binary=False)
                runner_mod = bootstrap.BootstrapRunner(resolve_paths(data_dir=dd_mod))
                rb_mod = runner_mod.rollback(probe_binary=False)
                self.assertTrue(rb_mod.ok, rb_mod.error)
                ro_mod = mgr_mod.verify_active_release_readonly(probe_binary=False)
                assert ro_mod is not None
                self.assertEqual(rb_mod.active_version, ro_mod["version"])
                self.assertEqual(rb_mod.core_build_mode, ri.CORE_BUILD_MODE_MODULAR)
                self.assertEqual(rb_mod.core_build_mode, ro_mod["core_build_mode"])
                self.assertEqual(rb_mod.builtin_models, ())
                self.assertEqual(rb_mod.builtin_models, ro_mod["builtin_models"])
                self.assertEqual(sorted(rb_mod.modules), sorted(ri.IN_SCOPE_MODELS))
                self.assertEqual(rb_mod.modules, tuple(sorted((ro_mod.get("modules") or {}).keys())))
                self.assertEqual(rb_mod.packs, tuple(ro_mod["packs"]))

    def test_r4_3_pack_manifest_bounded_read_exact_and_plus_one_in_stage_and_verify(self) -> None:
        """R4-3: Supplied backend pack_manifest.json enforces CATALOGUE_MAX_BYTES at exact boundary and +1 in both pack creation and verification."""
        with tempfile.TemporaryDirectory(prefix="maya-r5-r4-3-") as td:
            root = Path(td)
            seed, pub = crypto.generate_ed25519_keypair(force_pure_python=True)
            plat = ri.current_platform_id()
            ext = ".dll" if os.name == "nt" else ".so"
            bin_hdr = (
                (b"MZ" + b"\x00" * 58 + b"\x40\x00\x00\x00PE\x00\x00\x64\x86" + b"\x00" * 32)
                if os.name == "nt"
                else (b"\x7fELF\x02\x01\x01\x00" + b"\x00" * 56)
            )
            eng = root / ("maya-core.exe" if os.name == "nt" else "maya-core")
            eng.write_bytes(bin_hdr + b"core-r43")
            eng.chmod(0o755)

            lib_name = f"maya-backend-cuda13{ext}"
            base_pm = json.dumps(
                {
                    "schema": 1,
                    "id": "cuda13",
                    "version": "2.0.0",
                    "platform": plat,
                    "vendor": "cuda",
                    "backend_abi_major": maya_core_release_pack.BACKEND_ABI_MAJOR,
                    "library": lib_name,
                },
                sort_keys=True,
            ).encode("utf-8")
            self.assertLess(len(base_pm), ri.CATALOGUE_MAX_BYTES)
            exact_pm = base_pm + (b" " * (ri.CATALOGUE_MAX_BYTES - len(base_pm)))
            over_pm = exact_pm + b" "
            self.assertEqual(len(exact_pm), ri.CATALOGUE_MAX_BYTES)
            self.assertEqual(len(over_pm), ri.CATALOGUE_MAX_BYTES + 1)

            # 1) Exact CATALOGUE_MAX_BYTES -> accepted in BOTH staging and verification!
            pack_exact_dir = root / "pack_exact"
            pack_exact_dir.mkdir()
            (pack_exact_dir / lib_name).write_bytes(bin_hdr + b"cuda13-exact")
            (pack_exact_dir / "pack_manifest.json").write_bytes(exact_pm)
            st_exact = root / "st_exact"
            good_ver_r43 = subprocess.CompletedProcess([str(eng), "--version"], 0, "maya-core 2.0.0\n", "")
            with (
                mock.patch.dict(repo_identity.PINNED_RELEASE_PUBLIC_KEYS, {"maya-v2-release-2026": pub.hex()}, clear=False),
                mock.patch("tools.check_version_consistency.subprocess.run", return_value=good_ver_r43),
            ):
                maya_core_release_pack.stage_production_release(
                    out_dir=st_exact,
                    engine_bin=eng,
                    version="2.0.0",
                    platform_id=plat,
                    base_url="https://github.com/mw00/MayaEngine/releases/download/v2.0.0",
                    signing_seed=seed,
                    packs={"cuda13": pack_exact_dir},
                    modules={},
                    core_build_mode=ri.CORE_BUILD_MODE_BUILTIN,
                    builtin_models=ri.IN_SCOPE_MODELS,
                    models_dir=REPO_ROOT / "models",
                    repo_root=REPO_ROOT,
                    ed25519_backend="pure",
                    enforce_version_consistency=True,
                )
                v_exact = maya_core_release_pack.verify_staging_dir(
                    st_exact,
                    pub.hex(),
                    production=True,
                    ed25519_backend="pure",
                    core_bin=eng,
                    enforce_version_consistency=True,
                )
                self.assertTrue(v_exact.ok, v_exact.errors)

            # 2) CATALOGUE_MAX_BYTES + 1 -> rejected in staging BEFORE reading the whole file!
            pack_over_dir = root / "pack_over"
            pack_over_dir.mkdir()
            (pack_over_dir / lib_name).write_bytes(bin_hdr + b"cuda13-over")
            over_pm_path = pack_over_dir / "pack_manifest.json"
            over_pm_path.write_bytes(over_pm)
            with (
                mock.patch.dict(repo_identity.PINNED_RELEASE_PUBLIC_KEYS, {"maya-v2-release-2026": pub.hex()}, clear=False),
                mock.patch("tools.check_version_consistency.subprocess.run", return_value=good_ver_r43),
                self.assertRaises(maya_core_release_pack.ReleasePackError) as ctx_stage,
            ):
                maya_core_release_pack.stage_production_release(
                    out_dir=root / "st_over",
                    engine_bin=eng,
                    version="2.0.0",
                    platform_id=plat,
                    base_url="https://github.com/mw00/MayaEngine/releases/download/v2.0.0",
                    signing_seed=seed,
                    packs={"cuda13": pack_over_dir},
                    modules={},
                    core_build_mode=ri.CORE_BUILD_MODE_BUILTIN,
                    builtin_models=ri.IN_SCOPE_MODELS,
                    models_dir=REPO_ROOT / "models",
                    repo_root=REPO_ROOT,
                    ed25519_backend="pure",
                    enforce_version_consistency=True,
                )
            self.assertIn("limit", str(ctx_stage.exception).lower())

            # 3) CATALOGUE_MAX_BYTES + 1 inside a manually crafted signed pack ZIP -> rejected by verifier!
            gen_exact = maya_core_release_pack.resolve_stage_generation_dir(st_exact)
            pack_zip_name = f"maya-pack-cuda13-2.0.0-{plat}.zip"
            pack_zip_path = gen_exact / pack_zip_name
            orig_lib_bytes = (pack_exact_dir / lib_name).read_bytes()
            new_art = maya_core_release_pack.build_deterministic_zip(
                pack_zip_path,
                [
                    maya_core_release_pack.ZipEntry(arcname=f"packs/cuda13/{lib_name}", data=orig_lib_bytes, executable=False),
                    maya_core_release_pack.ZipEntry(arcname="packs/cuda13/pack_manifest.json", data=over_pm, executable=False),
                ],
            )
            idx_path = gen_exact / "index.json"
            idx_doc = json.loads(idx_path.read_text(encoding="utf-8"))
            idx_doc["packs"]["cuda13"]["2.0.0"]["size"] = new_art.size
            idx_doc["packs"]["cuda13"]["2.0.0"]["sha256"] = new_art.sha256
            idx_doc.pop("signature", None)
            signed_over = crypto.sign_index(idx_doc, seed, key_id="maya-v2-release-2026", force_pure_python=True)
            idx_path.write_text(json.dumps(signed_over, indent=2, sort_keys=True) + "\n", encoding="utf-8")
            sig_str = (
                str(signed_over["signature"]["sig"])
                if isinstance(signed_over.get("signature"), Mapping)
                else str(signed_over["signature"])
            )
            (gen_exact / "index.json.sig").write_text(sig_str + "\n", encoding="utf-8")

            with (
                mock.patch.dict(repo_identity.PINNED_RELEASE_PUBLIC_KEYS, {"maya-v2-release-2026": pub.hex()}, clear=False),
                mock.patch("tools.check_version_consistency.subprocess.run", return_value=good_ver_r43),
            ):
                v_over = maya_core_release_pack.verify_staging_dir(
                    st_exact,
                    pub.hex(),
                    production=True,
                    ed25519_backend="pure",
                    core_bin=eng,
                    enforce_version_consistency=True,
                )
                self.assertFalse(v_over.ok)
                self.assertTrue(any("limit" in e.lower() for e in v_over.errors), v_over.errors)

    def test_l1_p005_signed_builtin_catalogue_zero_one_six_mixed_and_manager_consumer(self) -> None:
        """L1 P0-05: Signed built-in production index enforces empty-or-complete (0 or 6, never 1), mixed versions, and manager consumer."""
        with tempfile.TemporaryDirectory(prefix="maya-r4-l1p005-") as td:
            root = Path(td)
            seed, pub = crypto.generate_ed25519_keypair(force_pure_python=True)
            plat = ri.current_platform_id()
            base_url = "https://github.com/mw00/MayaEngine/releases/download/v2.0.0"

            def _art(name: str, seed_b: bytes, extra: Optional[Mapping[str, Any]] = None) -> Dict[str, Any]:
                d: Dict[str, Any] = {
                    "filename": name,
                    "size": len(seed_b) + 128,
                    "sha256": hashlib.sha256(seed_b).hexdigest(),
                    "url": f"{base_url}/{name}",
                    "urls": [f"{base_url}/{name}"],
                }
                if extra:
                    d.update(extra)
                return d

            def _make_signed_index(
                *,
                core_entries: Mapping[str, Mapping[str, Any]],
                module_entries: Mapping[str, Mapping[str, Mapping[str, Any]]],
                releases_override: Optional[Mapping[str, Mapping[str, Any]]] = None,
            ) -> Dict[str, Any]:
                pack_entries = {
                    "cuda13": {
                        ver: _art(f"maya-pack-cuda13-{ver}-{plat}.zip", f"pack-{ver}".encode(), {"backend_abi_major": 1})
                        for ver in core_entries
                    }
                }
                app_entries = {
                    ver: _art(f"maya-app-{ver}.zip", f"app-{ver}".encode())
                    for ver in core_entries
                }
                doc = ri.build_release_index(
                    version=sorted(core_entries)[-1],
                    platform_id=plat,
                    core_entries=core_entries,
                    pack_entries=pack_entries,
                    module_entries=module_entries,
                    app_entries=app_entries,
                    public_key_hex=pub.hex(),
                    key_id="maya-v2-release-2026",
                    channel=ri.PRODUCTION_CHANNEL,
                )
                if releases_override is not None:
                    doc["releases"] = json.loads(json.dumps(releases_override))
                return ri.sign_release_index(doc, seed, key_id="maya-v2-release-2026", force_pure_python=True)

            core_bi_200 = _art(
                f"maya-core-2.0.0-{plat}.zip",
                b"core-bi-200",
                {
                    "entrypoint": "maya-core",
                    "core_build_mode": ri.CORE_BUILD_MODE_BUILTIN,
                    "builtin_models": list(ri.IN_SCOPE_MODELS),
                },
            )
            core_mod_200 = _art(
                f"maya-core-2.0.0-{plat}.zip",
                b"core-mod-200",
                {"entrypoint": "maya-core", "core_build_mode": ri.CORE_BUILD_MODE_MODULAR},
            )
            core_bi_201 = _art(
                f"maya-core-2.0.1-{plat}.zip",
                b"core-bi-201",
                {
                    "entrypoint": "maya-core",
                    "core_build_mode": ri.CORE_BUILD_MODE_BUILTIN,
                    "builtin_models": list(ri.IN_SCOPE_MODELS),
                },
            )
            all_6_mods_200 = {
                mid: {"2.0.0": _art(f"maya-module-{mid}-2.0.0-{plat}.zip", f"m-{mid}-200".encode())}
                for mid in ri.IN_SCOPE_MODELS
            }
            one_mod_200 = {
                "ds4": {"2.0.0": _art(f"maya-module-ds4-2.0.0-{plat}.zip", b"m-ds4-200")}
            }

            mgr = inst_mgr.InstallManager(
                root / "data",
                public_key=pub,
                production=True,
                allow_loopback_urls=False,
                require_repo_discovery=False,
            )

            # 1) Signed built-in with 0 external modules -> ACCEPTED!
            idx_bi_0 = _make_signed_index(core_entries={"2.0.0": core_bi_200}, module_entries={})
            v0 = ri.verify_release_index(idx_bi_0, public_key=pub, production=True, require_all_in_scope_models=True)
            self.assertEqual(v0["modules"], {})
            self.assertEqual(mgr.verify_index(idx_bi_0)["modules"], {})

            # 2) Signed built-in with 1-of-6 external module -> REJECTED everywhere (including direct manager consumer)!
            idx_bi_1 = _make_signed_index(core_entries={"2.0.0": core_bi_200}, module_entries=one_mod_200)
            with self.assertRaises(ri.ReleaseIndexError):
                ri.verify_release_index(idx_bi_1, public_key=pub, production=True, require_all_in_scope_models=True)
            with self.assertRaises(inst_mgr.InstallIndexError):
                mgr.verify_index(idx_bi_1)
            with self.assertRaises(inst_mgr.InstallIndexError):
                mgr.install_module(idx_bi_1, "ds4", "2.0.0")

            # 2b) Signed built-in with empty releases[2.0.0].modules but 1-of-6 top-level orphan -> REJECTED!
            idx_bi_orphan = _make_signed_index(
                core_entries={"2.0.0": core_bi_200},
                module_entries=one_mod_200,
                releases_override={
                    "2.0.0": {
                        "version": "2.0.0",
                        "platform": plat,
                        "abi": {"major": 1, "minor": 0, "semver": "1.0.0"},
                        "core": "2.0.0",
                        "core_build_mode": "builtin",
                        "builtin_models": list(ri.IN_SCOPE_MODELS),
                        "packs": ["cuda13"],
                        "modules": {},
                        "app": "2.0.0",
                    }
                },
            )
            with self.assertRaises(ri.ReleaseIndexError):
                ri.verify_release_index(idx_bi_orphan, public_key=pub, production=True, require_all_in_scope_models=True)
            with self.assertRaises(inst_mgr.InstallIndexError):
                mgr.verify_index(idx_bi_orphan)

            # 3) Signed built-in with all 6 external modules -> ACCEPTED!
            idx_bi_6 = _make_signed_index(core_entries={"2.0.0": core_bi_200}, module_entries=all_6_mods_200)
            v6 = ri.verify_release_index(idx_bi_6, public_key=pub, production=True, require_all_in_scope_models=True)
            self.assertEqual(sorted(v6["modules"].keys()), sorted(ri.IN_SCOPE_MODELS))
            self.assertEqual(sorted(mgr.verify_index(idx_bi_6)["modules"].keys()), sorted(ri.IN_SCOPE_MODELS))

            # 4) Mixed-version index: 2.0.0 modular (6 modules) + 2.0.1 built-in (0 modules) -> ACCEPTED!
            idx_mixed_ok = _make_signed_index(
                core_entries={"2.0.0": core_mod_200, "2.0.1": core_bi_201},
                module_entries=all_6_mods_200,
            )
            self.assertEqual(idx_mixed_ok["releases"]["2.0.1"]["modules"], {})
            vm = ri.verify_release_index(idx_mixed_ok, public_key=pub, production=True, require_all_in_scope_models=True)
            self.assertEqual(sorted(vm["releases"]["2.0.0"]["modules"].keys()), sorted(ri.IN_SCOPE_MODELS))
            self.assertEqual(vm["releases"]["2.0.1"]["modules"], {})
            self.assertEqual(mgr.verify_index(idx_mixed_ok)["releases"]["2.0.1"]["modules"], {})

            # 5) Mixed-version index: 2.0.0 modular (6) + 2.0.1 built-in with partial 1-of-6 pin -> REJECTED!
            bad_mixed_rels = json.loads(json.dumps(idx_mixed_ok["releases"]))
            bad_mixed_rels["2.0.1"]["modules"] = {"ds4": "2.0.0"}
            idx_mixed_bad_pin = _make_signed_index(
                core_entries={"2.0.0": core_mod_200, "2.0.1": core_bi_201},
                module_entries=all_6_mods_200,
                releases_override=bad_mixed_rels,
            )
            with self.assertRaises(ri.ReleaseIndexError):
                ri.verify_release_index(idx_mixed_bad_pin, public_key=pub, production=True, require_all_in_scope_models=True)
            with self.assertRaises(inst_mgr.InstallIndexError):
                mgr.verify_index(idx_mixed_bad_pin)

            # 6) Mixed-version index: 2.0.0 modular (6) + 2.0.1 built-in (empty) + top-level ds4@2.0.1 -> REJECTED!
            mods_extra_201 = json.loads(json.dumps(all_6_mods_200))
            mods_extra_201["ds4"]["2.0.1"] = _art(f"maya-module-ds4-2.0.1-{plat}.zip", b"m-ds4-201")
            idx_mixed_bad_top = _make_signed_index(
                core_entries={"2.0.0": core_mod_200, "2.0.1": core_bi_201},
                module_entries=mods_extra_201,
                releases_override=idx_mixed_ok["releases"],
            )
            with self.assertRaises(ri.ReleaseIndexError):
                ri.verify_release_index(idx_mixed_bad_top, public_key=pub, production=True, require_all_in_scope_models=True)
            with self.assertRaises(inst_mgr.InstallIndexError):
                mgr.verify_index(idx_mixed_bad_top)

            # 7) L1 P0-05 schema hardening (R5): non-dict top-level 'modules' (e.g. ["ds4"]) on built-in release -> REJECTED!
            raw_list_mods = json.loads(json.dumps(idx_bi_0))
            raw_list_mods.pop("signature", None)
            raw_list_mods["modules"] = ["ds4"]
            signed_list_mods = ri.sign_release_index(raw_list_mods, seed, key_id="maya-v2-release-2026", force_pure_python=True)
            with self.assertRaises(ri.ReleaseIndexError):
                ri.verify_release_index(signed_list_mods, public_key=pub, production=True, require_all_in_scope_models=True)
            with self.assertRaises(inst_mgr.InstallIndexError):
                mgr.verify_index(signed_list_mods)
            with self.assertRaises(ri.ReleaseIndexError):
                ri.resolve_release_set(signed_list_mods, production=True)

            # 8) L1 P0-05 schema hardening (R5): string "latest" alias pin in releases[ver].modules -> REJECTED!
            latest_pin_rels = json.loads(json.dumps(idx_bi_6["releases"]))
            latest_pin_rels["2.0.0"]["modules"] = {mid: "latest" for mid in ri.IN_SCOPE_MODELS}
            idx_latest_pin = _make_signed_index(
                core_entries={"2.0.0": core_bi_200},
                module_entries=all_6_mods_200,
                releases_override=latest_pin_rels,
            )
            with self.assertRaises(ri.ReleaseIndexError):
                ri.verify_release_index(idx_latest_pin, public_key=pub, production=True, require_all_in_scope_models=True)
            with self.assertRaises(inst_mgr.InstallIndexError):
                mgr.verify_index(idx_latest_pin)

            # Also reject a single "latest" alias pin alongside 5 concrete version pins!
            one_latest_rels = json.loads(json.dumps(idx_bi_6["releases"]))
            one_latest_rels["2.0.0"]["modules"]["ds4"] = "latest"
            idx_one_latest = _make_signed_index(
                core_entries={"2.0.0": core_bi_200},
                module_entries=all_6_mods_200,
                releases_override=one_latest_rels,
            )
            with self.assertRaises(ri.ReleaseIndexError):
                ri.verify_release_index(idx_one_latest, public_key=pub, production=True, require_all_in_scope_models=True)
            with self.assertRaises(inst_mgr.InstallIndexError):
                mgr.verify_index(idx_one_latest)

    def test_m2_production_manifest_build_id_extra_files_and_catalogue_strict_types(self) -> None:
        with tempfile.TemporaryDirectory(prefix="maya-r2-m2-") as td:
            root = Path(td)
            seed, pub = crypto.generate_ed25519_keypair(force_pure_python=True)
            plat = ri.current_platform_id()
            ext = ".dll" if os.name == "nt" else ".so"
            elf = (
                (b"MZ" + b"\x00" * 58 + b"\x40\x00\x00\x00PE\x00\x00\x64\x86" + b"\x00" * 32)
                if os.name == "nt"
                else (b"\x7fELF\x02\x01\x01\x00" + b"\x00" * 56)
            )
            eng = root / ("maya-core.exe" if os.name == "nt" else "maya-core")
            eng.write_bytes(elf + b"core")
            eng.chmod(0o755)
            pack_lib = root / f"maya-backend-cuda13{ext}"
            pack_lib.write_bytes(elf + b"cuda13")

            good_mods = {
                mid: _make_generated_module_dir(root / "good", mid, build_id="2.0.0-m2", include_catalog=(mid == "qwen4moe"))
                for mid in ri.IN_SCOPE_MODELS
            }
            good_ver = subprocess.CompletedProcess([str(eng), "--version"], 0, "maya-core 2.0.0\n", "")

            # 1) Bare .so without generated manifest -> REJECTED in production packaging!
            base_url = "https://github.com/mw00/MayaEngine/releases/download/v2.0.0"
            bad_bare = dict(good_mods)
            bare_so = root / f"maya-model-qwen4moe{ext}"
            bare_so.write_bytes(elf + b"bare")
            bad_bare["qwen4moe"] = bare_so
            with (
                mock.patch.dict(repo_identity.PINNED_RELEASE_PUBLIC_KEYS, {"maya-v2-release-2026": pub.hex()}, clear=False),
                mock.patch("tools.check_version_consistency.subprocess.run", return_value=good_ver),
            ):
                with self.assertRaises(maya_core_release_pack.ReleasePackError):
                    maya_core_release_pack.stage_production_release(
                        out_dir=root / "out_bare",
                        engine_bin=eng,
                        version="2.0.0",
                        platform_id=plat,
                        base_url=base_url,
                        signing_seed=seed,
                        packs={"cuda13": pack_lib},
                        modules=bad_bare,
                        models_dir=REPO_ROOT / "models",
                        repo_root=REPO_ROOT,
                        ed25519_backend="pure",
                    )

            # 2) Manifest lacking build_id -> REJECTED in Manifest.from_dict, validate_module_manifest & packer!
            bad_nobid = dict(good_mods)
            bad_nobid["qwen4moe"] = _make_generated_module_dir(root / "nobid", "qwen4moe", build_id="")
            raw_nobid = json.loads((bad_nobid["qwen4moe"] / "manifest.json").read_text(encoding="utf-8"))
            with self.assertRaises(registry.ManifestError):
                registry.Manifest.from_dict(raw_nobid, require_build_id=True)
            with self.assertRaises(inst_mgr.ModuleCheckError):
                inst_mgr.validate_module_manifest(bad_nobid["qwen4moe"], expected_module_id="qwen4moe", require_build_id=True)
            with (
                mock.patch.dict(repo_identity.PINNED_RELEASE_PUBLIC_KEYS, {"maya-v2-release-2026": pub.hex()}, clear=False),
                mock.patch("tools.check_version_consistency.subprocess.run", return_value=good_ver),
            ):
                with self.assertRaises(maya_core_release_pack.ReleasePackError):
                    maya_core_release_pack.stage_production_release(
                        out_dir=root / "out_nobid",
                        engine_bin=eng,
                        version="2.0.0",
                        platform_id=plat,
                        base_url=base_url,
                        signing_seed=seed,
                        packs={"cuda13": pack_lib},
                        modules=bad_nobid,
                        models_dir=REPO_ROOT / "models",
                        repo_root=REPO_ROOT,
                        ed25519_backend="pure",
                    )

            # 3) Loose extra regular file in module directory -> REJECTED!
            bad_extra = dict(good_mods)
            bad_extra["ik2"] = _make_generated_module_dir(
                root / "extra", "ik2", build_id="2.0.0-m2", extra_file=("stray.txt", b"extra")
            )
            with (
                mock.patch.dict(repo_identity.PINNED_RELEASE_PUBLIC_KEYS, {"maya-v2-release-2026": pub.hex()}, clear=False),
                mock.patch("tools.check_version_consistency.subprocess.run", return_value=good_ver),
            ):
                with self.assertRaises(maya_core_release_pack.ReleasePackError):
                    maya_core_release_pack.stage_production_release(
                        out_dir=root / "out_extra",
                        engine_bin=eng,
                        version="2.0.0",
                        platform_id=plat,
                        base_url=base_url,
                        signing_seed=seed,
                        packs={"cuda13": pack_lib},
                        modules=bad_extra,
                        models_dir=REPO_ROOT / "models",
                        repo_root=REPO_ROOT,
                        ed25519_backend="pure",
                    )

            # 4) Valid generated manifests + optional catalog.json -> PASSES stage & verify!
            with (
                mock.patch.dict(repo_identity.PINNED_RELEASE_PUBLIC_KEYS, {"maya-v2-release-2026": pub.hex()}, clear=False),
                mock.patch("tools.check_version_consistency.subprocess.run", return_value=good_ver),
            ):
                maya_core_release_pack.stage_production_release(
                    out_dir=root / "out_good",
                    engine_bin=eng,
                    version="2.0.0",
                    platform_id=plat,
                    base_url=base_url,
                    signing_seed=seed,
                    packs={"cuda13": pack_lib},
                    modules=good_mods,
                    models_dir=REPO_ROOT / "models",
                    repo_root=REPO_ROOT,
                    ed25519_backend="pure",
                )
                vres = maya_core_release_pack.verify_staging_dir(
                    root / "out_good",
                    pub.hex(),
                    production=True,
                    ed25519_backend="pure",
                    core_bin=eng,
                    enforce_version_consistency=True,
                )
            self.assertTrue(vres.ok, vres.errors)

            # 5) Catalogue strict integer types (reject float & bool) and strict catalogue_version parity!
            base_cat = json.loads(json.dumps(ri.PRODUCTION_CATALOGUE_DOC))
            ri.validate_production_catalogue_doc(base_cat)
            for mutate in (
                lambda d: d.__setitem__("schema", 1.0),
                lambda d: d.__setitem__("schema", True),
                lambda d: d["module_abi"].__setitem__("major", 1.0),
                lambda d: d["module_abi"].__setitem__("minor", 0.0),
                lambda d: d["module_abi"].__setitem__("major", True),
                lambda d: d.__setitem__("catalogue_version", "9.9.9"),
            ):
                bad_cat = json.loads(json.dumps(base_cat))
                mutate(bad_cat)
                with self.assertRaises(ri.ReleaseIndexError, msg=f"must reject {bad_cat}"):
                    ri.validate_production_catalogue_doc(bad_cat)

            # 6) M2: Unsafe build_id tokens (spaces, control chars, non-ASCII, path separators) rejected everywhere!
            q4_valid = json.loads((good_mods["qwen4moe"] / "manifest.json").read_text(encoding="utf-8"))
            for bad_bid in ("build 7", "build\t1", "build\n1", "build-\u00e9", "a/b", "a\\b", " ", ""):
                bad_doc = dict(q4_valid, build_id=bad_bid)
                with self.assertRaises(registry.ManifestError, msg=f"Manifest.from_dict must reject {bad_bid!r}"):
                    registry.Manifest.from_dict(bad_doc, require_build_id=True)
                with self.assertRaises(ri.ReleaseIndexError, msg=f"validate_production_manifest_data must reject {bad_bid!r}"):
                    ri.validate_production_manifest_data(bad_doc, expected_module_id="qwen4moe")
                bdir = _make_generated_module_dir(root / f"bad_bid_{abs(hash(bad_bid))}", "qwen4moe", manifest_overrides={"build_id": bad_bid})
                with self.assertRaises(inst_mgr.ModuleCheckError, msg=f"validate_module_manifest must reject {bad_bid!r}"):
                    inst_mgr.validate_module_manifest(bdir, expected_module_id="qwen4moe", require_build_id=True, production=True)

            # 7) M2: Exact production catalogue parity (module_version, formats, gguf_architecture, hf_model_types)!
            for field_case, overrides in (
                ("missing_module_version", {"module_version": None}),
                ("wrong_module_version", {"module_version": "2.0"}),
                ("wrong_formats", {"formats": ["gguf"]}),
                ("wrong_gguf_architecture", {"gguf_architecture": ["qwen4exp", "bogus_arch"]}),
                ("wrong_hf_model_types", {"hf_model_types": ["qwen4exp"]}),
            ):
                bad_mdir = _make_generated_module_dir(
                    root / f"m2_{field_case}", "qwen4moe", build_id="2.0.0-m2", manifest_overrides=overrides
                )
                with self.assertRaises(inst_mgr.ModuleCheckError, msg=f"validate_module_manifest must reject {field_case}"):
                    inst_mgr.validate_module_manifest(bad_mdir, expected_module_id="qwen4moe", require_build_id=True, production=True)
                bad_mods_map = dict(good_mods)
                bad_mods_map["qwen4moe"] = bad_mdir
                with (
                    mock.patch.dict(repo_identity.PINNED_RELEASE_PUBLIC_KEYS, {"maya-v2-release-2026": pub.hex()}, clear=False),
                    mock.patch("tools.check_version_consistency.subprocess.run", return_value=good_ver),
                ):
                    with self.assertRaises(maya_core_release_pack.ReleasePackError, msg=f"packer must reject {field_case}"):
                        maya_core_release_pack.stage_production_release(
                            out_dir=root / f"out_{field_case}",
                            engine_bin=eng,
                            version="2.0.0",
                            platform_id=plat,
                            base_url=base_url,
                            signing_seed=seed,
                            packs={"cuda13": pack_lib},
                            modules=bad_mods_map,
                            models_dir=REPO_ROOT / "models",
                            repo_root=REPO_ROOT,
                            ed25519_backend="pure",
                        )

            # 8) M2: 1 MiB (1048576 B) size cap enforced on BOTH child manifest.json AND production-catalogue.json!
            big_pad = " " * (ri.CATALOGUE_MAX_BYTES + 64)
            big_man_dir = root / "big_man"
            big_man_dir.mkdir()
            big_man_bytes = (json.dumps(q4_valid) + big_pad).encode("utf-8")
            (big_man_dir / "manifest.json").write_bytes(big_man_bytes)
            with self.assertRaises(registry.ManifestError):
                registry.Manifest.load(big_man_dir / "manifest.json", require_build_id=True, production=True)
            with self.assertRaises(ri.ReleaseIndexError):
                ri.validate_production_manifest_bytes(big_man_bytes, expected_module_id="qwen4moe")
            with self.assertRaises(inst_mgr.ModuleCheckError):
                inst_mgr.validate_module_manifest(big_man_dir, expected_module_id="qwen4moe", require_build_id=True, production=True)

            big_cat_dir = root / "big_cat_mods"
            big_cat_dir.mkdir()
            big_cat_path = big_cat_dir / ri.PRODUCTION_CATALOGUE_FILENAME
            big_cat_path.write_bytes((json.dumps(base_cat) + big_pad).encode("utf-8"))
            with self.assertRaises(ri.ReleaseIndexError):
                ri.load_production_catalogue_bytes(big_cat_dir)
            with self.assertRaises(ri.ReleaseIndexError):
                ri.load_production_catalogue_bytes(big_cat_path)
            for mid in ri.IN_SCOPE_MODELS:
                shutil.copytree(good_mods[mid], big_cat_dir / mid)
            with self.assertRaises(inst_mgr.InstallError):
                inst_mgr.validate_staged_modules_root(big_cat_dir, expected_modules=ri.IN_SCOPE_MODELS, require_catalogue=True)

            # 9) M2 (R4): Empty discriminator value rejected with probes disabled (parity with native manifest.cpp:25-29,78-84)!
            empty_disc_doc = dict(q4_valid, discriminators={"family": ""})
            with self.assertRaises(registry.ManifestError):
                registry.Manifest.from_dict(empty_disc_doc, require_build_id=True)
            with self.assertRaises(ri.ReleaseIndexError):
                ri.validate_production_manifest_data(empty_disc_doc, expected_module_id="qwen4moe")
            empty_disc_dir = _make_generated_module_dir(
                root / "m2_empty_disc",
                "qwen4moe",
                build_id="2.0.0-m2",
                manifest_overrides={"discriminators": {"family": ""}},
            )
            mgr_m2 = inst_mgr.InstallManager(root / "m2_data", public_key=pub, production=True)
            with self.assertRaises(inst_mgr.ModuleCheckError):
                mgr_m2.verify_module_dir(
                    empty_disc_dir,
                    module_id="qwen4moe",
                    version="2.0.0",
                    run_native_probe=False,
                )
            good_disc_dir = _make_generated_module_dir(
                root / "m2_good_disc",
                "qwen4moe",
                build_id="2.0.0-m2",
                manifest_overrides={"discriminators": {"family": "qwen4"}},
            )
            mgr_m2.verify_module_dir(
                good_disc_dir,
                module_id="qwen4moe",
                version="2.0.0",
                run_native_probe=False,
            )

            # 10) M2 (R4): Standalone verify_module_dir mirrors native child allowlist (+ .maya_inventory.json sidecar exception)!
            sa_ok_dir = root / "m2_sa_ok" / "qwen4moe"
            shutil.copytree(good_mods["qwen4moe"], sa_ok_dir)
            (sa_ok_dir / inst_mgr.INVENTORY_FILENAME).write_text(json.dumps({"files": {}}), encoding="utf-8")
            mgr_m2.verify_module_dir(sa_ok_dir, module_id="qwen4moe", version="2.0.0", run_native_probe=False)

            sa_extra_dir = root / "m2_sa_extra" / "qwen4moe"
            shutil.copytree(good_mods["qwen4moe"], sa_extra_dir)
            (sa_extra_dir / "stray.txt").write_text("not allowed\n", encoding="utf-8")
            with self.assertRaises(inst_mgr.ModuleCheckError):
                mgr_m2.verify_module_dir(sa_extra_dir, module_id="qwen4moe", version="2.0.0", run_native_probe=False)

            sa_sub_dir = root / "m2_sa_sub" / "qwen4moe"
            shutil.copytree(good_mods["qwen4moe"], sa_sub_dir)
            (sa_sub_dir / "nested").mkdir()
            with self.assertRaises(inst_mgr.ModuleCheckError):
                mgr_m2.verify_module_dir(sa_sub_dir, module_id="qwen4moe", version="2.0.0", run_native_probe=False)

            # 11) M2 (R4): Bounded reads in release_pack.py check member size / read at most MAX_BYTES + 1 before loading!
            big_mod_dir = _make_generated_module_dir(root / "m2_big_disk", "qwen4moe", build_id="2.0.0-m2")
            (big_mod_dir / "manifest.json").write_bytes(big_man_bytes)
            with self.assertRaises(maya_core_release_pack.ReleasePackError) as ctx_disk:
                maya_core_release_pack._collect_module_entries(
                    "qwen4moe",
                    big_mod_dir,
                    REPO_ROOT / "models",
                    require_generated_manifest=True,
                    platform_id=plat,
                )
            self.assertIn("exceeds", str(ctx_disk.exception))

            oversized_zip = root / "m2_oversized_member.zip"
            with zipfile.ZipFile(oversized_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf_big:
                zf_big.writestr("manifest.json", b"{" + (b" " * (ri.CATALOGUE_MAX_BYTES + 4096)) + b"}")
            with zipfile.ZipFile(oversized_zip, "r") as zf_big:
                with self.assertRaises(maya_core_release_pack.ReleasePackError) as ctx_zb:
                    maya_core_release_pack._read_zip_member_bounded(
                        zf_big,
                        "manifest.json",
                        max_bytes=ri.CATALOGUE_MAX_BYTES,
                        label="test-zip",
                    )
                self.assertIn("exceeds", str(ctx_zb.exception))
                # Even when zip header file_size is spoofed small, bounded stream read still caps at max_bytes + 1!
                read_sizes: List[Optional[int]] = []

                class _SpyOversizedStream(io.BytesIO):
                    def read(self, size: Optional[int] = -1) -> bytes:
                        read_sizes.append(size)
                        return super().read(size)

                fake_info = zf_big.getinfo("manifest.json")
                orig_sz = fake_info.file_size
                fake_info.file_size = 16
                try:
                    with mock.patch.object(
                        zf_big,
                        "open",
                        return_value=_SpyOversizedStream(b"{" + (b" " * (ri.CATALOGUE_MAX_BYTES + 4096)) + b"}"),
                    ):
                        with self.assertRaises(maya_core_release_pack.ReleasePackError) as ctx_spoof:
                            maya_core_release_pack._read_zip_member_bounded(
                                zf_big,
                                "manifest.json",
                                max_bytes=ri.CATALOGUE_MAX_BYTES,
                                label="test-zip-spoof",
                            )
                    self.assertIn("exceeds", str(ctx_spoof.exception))
                    self.assertEqual(read_sizes, [ri.CATALOGUE_MAX_BYTES + 1])
                finally:
                    fake_info.file_size = orig_sz

    def test_m3_active_discovery_dir_handles_bin_layout(self) -> None:
        with tempfile.TemporaryDirectory(prefix="maya-r2-m3-") as td:
            root = Path(td)
            mgr = inst_mgr.InstallManager(root / "data", production=False)
            bin_mods = root / "data" / "releases" / "rel1" / "bin" / "modules"
            fake_info = {
                "release_dir": root / "data" / "releases" / "rel1",
                "core_binary": root / "data" / "releases" / "rel1" / "bin" / "maya-core",
                "active_modules_dir": bin_mods,
            }
            with (
                mock.patch.object(mgr, "get_active_release", return_value={"release_key": "rel1"}),
                mock.patch.object(mgr, "verify_active_release", return_value=fake_info),
            ):
                self.assertEqual(mgr.active_discovery_dir, bin_mods)


# ===========================================================================
# 2. A24 (P1) & L1 P1-05 (P1): Residual Round 13 Partials
# ===========================================================================


class TestA24AndL1P105Partials(unittest.TestCase):
    def test_a24_bench_lane_omitted_layer_parsing(self) -> None:
        cli.validate_assembled_engine_args(["maya-core", "--bench-lane"])
        cli.validate_assembled_engine_args(["maya-core", "--bench-lane", "0"])
        cli.validate_assembled_engine_args(["maya-core", "--bench-lane", "12", "--model", "m.gguf"])
        cli.validate_assembled_engine_args(["maya-core", "--bench-lane", "--model", "m.gguf"])
        for bad in (
            ["maya-core", "--bench-lane", "-1.5"],
            ["maya-core", "--bench-lane", "-1"],
            ["maya-core", "--bench-lane", "--not-a-real-flag"],
            ["maya-core", "--serve", "--bench-lane"],
            ["maya-core", "--serve", "--bench-lane", "0"],
        ):
            with self.subTest(cmd=bad):
                with self.assertRaises(ValueError):
                    cli.validate_assembled_engine_args(bad)

    def test_l1_p1_05_combined_hygiene_installed_tree_and_bundled_runtime_dir(self) -> None:
        with tempfile.TemporaryDirectory(prefix="maya-r2-p105-") as td:
            root = Path(td)
            fake_repo = root / "repo"
            (fake_repo / "maya_app").mkdir(parents=True)
            (fake_repo / "VERSION").write_text("2.0.0\n", encoding="utf-8")
            (fake_repo / "maya_app" / "ok.py").write_text("X = 1\n", encoding="utf-8")

            rt_dir = root / "bundled_rt"
            (rt_dir / "python" / "bin").mkdir(parents=True)
            (rt_dir / "python" / "bin" / "python3").write_bytes(b"pybin")

            inst_tree = root / "installed"
            (inst_tree / "runtime" / "python" / "bin").mkdir(parents=True)
            (inst_tree / "runtime" / "python" / "bin" / "python3").write_bytes(b"pybin")

            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = check_legacy_retirement.main(
                    [
                        "--root",
                        str(fake_repo),
                        "--check-hygiene",
                        "--installed-tree",
                        str(inst_tree),
                        "--bundled-runtime-dir",
                        str(rt_dir),
                        "--json",
                    ]
                )
            rep = json.loads(buf.getvalue())
            all_kinds = [f.get("kind") for f in (rep.get("hygiene_findings", []) + rep.get("installed_tree_findings", []))]
            self.assertNotIn("unsupported_input_combination", all_kinds, rep)

            # Without --installed-tree, --bundled-runtime-dir MUST still emit unsupported_input_combination!
            buf2 = io.StringIO()
            with redirect_stdout(buf2):
                rc2 = check_legacy_retirement.main(
                    [
                        "--root",
                        str(fake_repo),
                        "--check-hygiene",
                        "--bundled-runtime-dir",
                        str(rt_dir),
                        "--json",
                    ]
                )
            self.assertNotEqual(rc2, 0)
            rep2 = json.loads(buf2.getvalue())
            kinds2 = [f.get("kind") for f in rep2.get("hygiene_findings", [])]
            self.assertIn("unsupported_input_combination", kinds2, rep2)


# ===========================================================================
# 3. C1-C7: Server MCP Config, Deadlines, Chunked SSE & Tool-Loop Safety
# ===========================================================================


class TestC1ToC7MCPHardening(unittest.TestCase):
    def test_c1_launch_extracts_saved_mcp_and_merges_overlay_keeping_running_notice(self) -> None:
        with tempfile.TemporaryDirectory(prefix="maya-r2-c1-") as td:
            root = Path(td)
            paths = resolve_paths(data_dir=root / "data")
            paths.ensure_dirs()
            gguf = _make_gguf(root / "qwen4.gguf")
            cfg_p = paths.managed_configs_dir / "qwen4moe.json"
            cfg_p.write_text(
                json.dumps(
                    {
                        "schema_version": 2,
                        "model_id": "qwen4moe",
                        "model_path": str(gguf),
                        "backend": "cpu",
                        "mcpServers": {
                            "saved_drop": {"url": "http://127.0.0.1:9101/mcp", "allow_loopback": True},
                            "saved_keep": {"url": "http://127.0.0.1:9102/mcp", "allow_loopback": True},
                        },
                    }
                ),
                encoding="utf-8",
            )
            os.chmod(cfg_p, 0o600)
            (paths.config_dir / "selected_model.json").write_text(
                json.dumps({"model_id": "qwen4moe", "config_file": "qwen4moe.json"}),
                encoding="utf-8",
            )
            overlay_p = root / "overlay.json"
            overlay_p.write_text(
                json.dumps(
                    {
                        "mcp_servers": {
                            "saved_drop": {"disabled": True},
                            "overlay_add": {"url": "http://127.0.0.1:9103/mcp", "allow_loopback": True},
                        }
                    }
                ),
                encoding="utf-8",
            )
            os.chmod(overlay_p, 0o600)

            fake_verified = launch.VerifiedInstallation(
                version="2.0.0",
                release_dir=root / "rel",
                core_binary=root / "rel" / "maya-core",
                active_modules_dir=root / "rel" / "modules",
                packs=(),
                modules=ri.IN_SCOPE_MODELS,
                release_key="rk1",
            )
            captured: Dict[str, Any] = {}

            def _starter(ver: Any, p: Any, host: str, port: int, tok: str, *, mcp_config: Any = None) -> Tuple[int, str]:
                captured["mcp_config"] = mcp_config
                return os.getpid(), f"http://{host}:{port}"

            with mock.patch.object(launch, "verify_active_installation", return_value=fake_verified):
                out = launch.run_launch(
                    paths=paths,
                    open_browser=False,
                    production=False,
                    probe_binary=False,
                    mcp_config_path=overlay_p,
                    server_starter=_starter,
                )
            self.assertTrue(out.ok, out.error)
            merged_cfg = captured.get("mcp_config")
            self.assertIsNotNone(merged_cfg)
            names = {s.name for s in merged_cfg.active_servers}
            self.assertEqual(names, {"saved_keep", "overlay_add"})
            self.assertIn("saved_drop", merged_cfg.disabled_names)

            # Existing running-instance notice stays intact when --mcp-config is passed against a running instance!
            fake_running = {
                "host": "127.0.0.1",
                "port": 18080,
                "url": "http://127.0.0.1:18080",
                "version": "2.0.0",
                "pid": os.getpid(),
                "release_key": "rk1",
                "ui_ready": True,
                "model_loaded": True,
                "health": {
                    "model_id": "qwen4moe",
                    "model_path": str(gguf),
                    "model_loaded": True,
                },
            }
            with (
                mock.patch.object(launch, "verify_active_installation", return_value=fake_verified),
                mock.patch.object(launch.InstanceLock, "check_running_verified_instance", return_value=fake_running),
            ):
                out_running = launch.run_launch(
                    paths=paths,
                    open_browser=False,
                    production=False,
                    probe_binary=False,
                    mcp_config_path=overlay_p,
                )
            self.assertFalse(out_running.ok)
            self.assertTrue(out_running.reused_existing, out_running.error)
            self.assertIn("not applied", out_running.error)

    def test_c2_reject_mcp_config_in_every_engine_arg_source(self) -> None:
        base_doc = {"model_id": "qwen4moe", "model_path": "/tmp/q.gguf", "backend": "cpu"}
        for bad_doc in (
            {**base_doc, "args": ["--mcp-config", "/tmp/m.json"]},
            {**base_doc, "args": ["--mcp-config=/tmp/m.json"]},
            {**base_doc, "extra_args": ["--mcp-config", "/tmp/m.json"]},
            {**base_doc, "settings": {"args": ["--mcp-config=/tmp/m.json"]}},
            {**base_doc, "user_overrides": {"args": ["--mcp-config", "/tmp/m.json"]}},
        ):
            with self.assertRaises(config_store.ConfigStoreError):
                config_store.migrate_legacy_config(bad_doc, strict_scope=True)

        with self.assertRaises(ValueError):
            cli.build_engine_command(Path("maya-core"), {"model_path": "q.gguf"}, extra_engine_args=["--mcp-config", "x.json"])
        with self.assertRaises(ValueError):
            cli.validate_assembled_engine_args(["maya-core", "--serve", "--mcp-config", "x.json"])
        with self.assertRaises(ValueError):
            cli._merge_saved_config_into_opts({}, {"model_id": "qwen4moe", "args": ["--mcp-config", "x.json"]})

        # C2 (R3): Setting-injected values (settings.vision) and --flag=value splits (--profile=--mcp-config=...)
        # MUST be rejected by final assembled engine-arg validation and LaunchSpec construction!
        opts_vis: Dict[str, Any] = {}
        extra_vis = cli._merge_saved_config_into_opts(
            opts_vis,
            {
                "model_id": "qwen4moe",
                "model_path": "q.gguf",
                "settings": {"vision": "--mcp-config=local.json"},
            },
        )
        with self.assertRaises(ValueError):
            cli.build_engine_command(Path("maya-core"), opts_vis, extra_engine_args=extra_vis)
        with self.assertRaises(ValueError):
            cli.build_launch_spec(Path("maya-core"), opts_vis, extra_engine_args=extra_vis)
        with self.assertRaises(ValueError):
            cli.build_engine_command(
                Path("maya-core"),
                {"model_path": "q.gguf"},
                extra_engine_args=["--profile=--mcp-config=local.json"],
            )
        with self.assertRaises(ValueError):
            cli.validate_assembled_engine_args(["maya-core", "--serve", "--profile=--mcp-config=local.json"])
        with self.assertRaises(ValueError):
            cli.LaunchSpec(
                core_path=Path("maya-core"),
                model_id="qwen4moe",
                model_path="q.gguf",
                command=("maya-core", "--serve", "--vision", "--mcp-config=local.json"),
                env=(),
            )
        good_spec = cli.build_launch_spec(Path("maya-core"), {"model": "qwen4moe", "model_path": "q.gguf"})
        with self.assertRaises(ValueError):
            cli.build_launch_spec_for_runtime_spec(
                good_spec,
                types.SimpleNamespace(
                    model_id="qwen4moe",
                    model_path="q.gguf",
                    command=("maya-core", "--serve", "--profile", "--mcp-config=local.json"),
                ),
            )

    def test_c3_stdio_full_queue_blocked_pipe_and_http_monotonic_deadline(self) -> None:
        with tempfile.TemporaryDirectory(prefix="maya-r2-c3-") as td:
            root = Path(td)
            # 1) Full stdout queue (>256 lines) + close MUST NOT hang or leak threads!
            spam_py = root / "spam_mcp.py"
            spam_py.write_text(
                textwrap.dedent(
                    """\
                    import json, sys, time
                    line = sys.stdin.readline()
                    req = json.loads(line)
                    sys.stdout.write(json.dumps({
                        "jsonrpc": "2.0", "id": req["id"],
                        "result": {"protocolVersion": "2025-06-18", "capabilities": {"tools": {}}}
                    }) + "\\n")
                    sys.stdout.flush()
                    _ = sys.stdin.readline()
                    l2 = json.loads(sys.stdin.readline())
                    sys.stdout.write(json.dumps({"jsonrpc": "2.0", "id": l2["id"], "result": {"tools": []}}) + "\\n")
                    sys.stdout.flush()
                    for i in range(400):
                        sys.stdout.write(json.dumps({"jsonrpc": "2.0", "method": "notifications/progress", "params": {"i": i}}) + "\\n")
                        sys.stdout.flush()
                    time.sleep(10)
                    """
                ),
                encoding="utf-8",
            )
            c_spam = mcp._StdioMCPClient("spam", [sys.executable, str(spam_py)], timeout=2.0, start_timeout=5.0)
            c_spam.start()
            time.sleep(0.25)
            reader_ref = c_spam._reader_thread
            t0 = time.monotonic()
            c_spam.close()
            self.assertLess(time.monotonic() - t0, 3.0)
            if reader_ref is not None:
                self.assertFalse(reader_ref.is_alive(), "reader thread must exit cleanly on close with full queue")

            # 2) Blocked stdin pipe write times out within monotonic deadline and cleans up write thread!
            stall_py = root / "stall_stdin.py"
            stall_py.write_text(
                textwrap.dedent(
                    """\
                    import json, sys, time
                    req = json.loads(sys.stdin.readline())
                    sys.stdout.write(json.dumps({
                        "jsonrpc": "2.0", "id": req["id"],
                        "result": {"protocolVersion": "2025-06-18", "capabilities": {"tools": {}}}
                    }) + "\\n")
                    sys.stdout.flush()
                    _ = sys.stdin.readline()
                    l2 = json.loads(sys.stdin.readline())
                    sys.stdout.write(json.dumps({"jsonrpc": "2.0", "id": l2["id"], "result": {"tools": [{"name": "big", "inputSchema": {"type": "object"}}]}})+ "\\n")
                    sys.stdout.flush()
                    time.sleep(30)
                    """
                ),
                encoding="utf-8",
            )
            c_stall = mcp._StdioMCPClient("stall", [sys.executable, str(stall_py)], timeout=0.4, start_timeout=5.0)
            c_stall.start()
            try:
                t_w = time.monotonic()
                # Payload > pipe buffer (1 MiB) blocks stdin.write when child stops reading!
                with self.assertRaises(mcp.MCPTransportError) as ctx_w:
                    c_stall.call_tool("big", {"blob": "A" * (2 * 1024 * 1024)})
                self.assertEqual(ctx_w.exception.code, "timeout")
                self.assertLess(time.monotonic() - t_w, 1.5)
            finally:
                c_stall.close()

            # 2b) C3 (R3): Concurrent close() interrupts a blocked stdio write immediately without waiting for timeout!
            c_conc = mcp._StdioMCPClient("stall_close", [sys.executable, str(stall_py)], timeout=5.0, start_timeout=5.0)
            c_conc.start()
            conc_err: List[BaseException] = []

            def _blocked_caller() -> None:
                try:
                    c_conc.call_tool("big", {"blob": "B" * (2 * 1024 * 1024)})
                except BaseException as exc:
                    conc_err.append(exc)

            t_conc0 = time.monotonic()
            th_call = threading.Thread(target=_blocked_caller, daemon=True)
            th_call.start()
            time.sleep(0.15)
            c_conc.close()
            th_call.join(timeout=2.0)
            elapsed_conc = time.monotonic() - t_conc0
            self.assertFalse(th_call.is_alive(), "blocked stdio write must unblock promptly on concurrent close()")
            self.assertLess(elapsed_conc, 1.5, f"concurrent close() took too long: {elapsed_conc:.2f}s")
            self.assertTrue(conc_err and isinstance(conc_err[0], mcp.MCPTransportError))

            # 3) HTTP DNS resolution respects monotonic deadline!
            def _slow_dns(*args: Any, **kwargs: Any) -> Any:
                time.sleep(5.0)
                return []

            c_dns = mcp._StreamableHTTPMCPClient("dns_slow", "https://slow.invalid/mcp", timeout=0.3, start_timeout=0.3)
            with mock.patch("socket.getaddrinfo", side_effect=_slow_dns):
                t_d = time.monotonic()
                with self.assertRaises(mcp.MCPTransportError) as ctx_d:
                    c_dns.start()
                self.assertEqual(ctx_d.exception.code, "timeout")
                self.assertLess(time.monotonic() - t_d, 1.5)

            # 4) C3 (R3): Real trickle-header HTTP server (1 header byte every 40ms) MUST obey overall deadline!
            stop_trickle = threading.Event()
            trickle_sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            trickle_sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            trickle_sock.bind(("127.0.0.1", 0))
            trickle_sock.listen(4)
            trickle_port = trickle_sock.getsockname()[1]

            def _serve_trickle() -> None:
                trickle_sock.settimeout(0.2)
                while not stop_trickle.is_set():
                    try:
                        conn, _ = trickle_sock.accept()
                    except socket.timeout:
                        continue
                    except OSError:
                        break
                    try:
                        conn.settimeout(0.5)
                        try:
                            conn.recv(4096)
                        except OSError:
                            pass
                        payload = b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nX-Slow: " + (b"z" * 120) + b"\r\n\r\n{}"
                        for idx in range(len(payload)):
                            if stop_trickle.is_set():
                                break
                            conn.sendall(payload[idx : idx + 1])
                            time.sleep(0.04)
                    except OSError:
                        pass
                    finally:
                        try:
                            conn.close()
                        except OSError:
                            pass

            th_tr = threading.Thread(target=_serve_trickle, daemon=True)
            th_tr.start()
            try:
                c_tr = mcp._StreamableHTTPMCPClient(
                    "trickle",
                    f"http://127.0.0.1:{trickle_port}/mcp",
                    allow_loopback=True,
                    timeout=0.35,
                    start_timeout=0.35,
                )
                t_tr0 = time.monotonic()
                with self.assertRaises(mcp.MCPTransportError) as ctx_tr:
                    c_tr.start()
                elapsed_tr = time.monotonic() - t_tr0
                self.assertEqual(ctx_tr.exception.code, "timeout")
                self.assertLess(elapsed_tr, 1.2, f"trickle-header HTTP exceeded overall deadline: {elapsed_tr:.2f}s")
                c_tr.close()
            finally:
                stop_trickle.set()
                trickle_sock.close()
                th_tr.join(timeout=2.0)

            # 5) C3 (R3): Failed HTTP start with live session where BOTH tools/list and DELETE stall
            #    MUST finish strictly within caller start_timeout (no extra cleanup stall)!
            stop_hang_del = threading.Event()

            class _HangDeleteHandler(BaseHTTPRequestHandler):
                protocol_version = "HTTP/1.1"

                def log_message(self, fmt: str, *args: Any) -> None:
                    pass

                def do_DELETE(self) -> None:  # noqa: N802
                    stop_hang_del.wait(timeout=5.0)
                    try:
                        self.send_response(204)
                        self.send_header("Content-Length", "0")
                        self.end_headers()
                    except OSError:
                        pass

                def do_POST(self) -> None:  # noqa: N802
                    cl = int(self.headers.get("Content-Length") or "0")
                    body = json.loads(self.rfile.read(cl).decode("utf-8"))
                    method = body.get("method")
                    rid = body.get("id")
                    if method == "initialize":
                        out = json.dumps(
                            {
                                "jsonrpc": "2.0",
                                "id": rid,
                                "result": {"protocolVersion": mcp.MCP_PROTOCOL_VERSION, "capabilities": {"tools": {}}},
                            }
                        ).encode("utf-8")
                        self.send_response(200)
                        self.send_header("Content-Type", "application/json")
                        self.send_header("Mcp-Session-Id", "sess-hang-del")
                        self.send_header("Content-Length", str(len(out)))
                        self.end_headers()
                        self.wfile.write(out)
                        return
                    if method == "notifications/initialized":
                        self.send_response(202)
                        self.send_header("Content-Length", "0")
                        self.end_headers()
                        return
                    # tools/list hangs past start_timeout
                    stop_hang_del.wait(timeout=5.0)

            hd_srv = ThreadingHTTPServer(("127.0.0.1", 0), _HangDeleteHandler)
            hd_port = hd_srv.server_address[1]
            hd_th = threading.Thread(target=hd_srv.serve_forever, daemon=True)
            hd_th.start()
            try:
                mgr_mcp = mcp.ServerMCPManager()
                cfg = config_store.MCPConfig(
                    servers=(
                        config_store.MCPServerConfig(
                            name="hangdel",
                            transport="streamable_http",
                            url=f"http://127.0.0.1:{hd_port}/mcp",
                            allow_loopback=True,
                        ),
                    ),
                    disabled_names=(),
                    settings=config_store.MCPSettings(start_timeout_s=0.5, timeout_s=0.5),
                )
                t_hd0 = time.monotonic()
                loaded_n = mgr_mcp.load_mcp_config(cfg)
                elapsed_hd = time.monotonic() - t_hd0
                self.assertEqual(loaded_n, 0)
                self.assertLess(elapsed_hd, 1.3, f"failed start + hanging DELETE exceeded budget: {elapsed_hd:.2f}s")
                mgr_mcp.close()
            finally:
                stop_hang_del.set()
                hd_srv.shutdown()
                hd_srv.server_close()
                hd_th.join(timeout=3.0)

            # 6) C3 (R4): Slow TCP connect followed by stalled TLS handshake MUST obey remaining monotonic deadline
            #    and abort cleanly on concurrent close() (do_handshake_on_connect=False + registered TLS socket)!
            stop_tls = threading.Event()
            tls_sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            tls_sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            tls_sock.bind(("127.0.0.1", 0))
            tls_sock.listen(4)
            tls_port = tls_sock.getsockname()[1]
            accepted_tls_conns: List[socket.socket] = []

            def _serve_stalled_tls() -> None:
                tls_sock.settimeout(0.2)
                while not stop_tls.is_set():
                    try:
                        c_s, _ = tls_sock.accept()
                    except socket.timeout:
                        continue
                    except OSError:
                        break
                    accepted_tls_conns.append(c_s)
                    # Intentionally never reply to TLS ClientHello until shutdown.
                    stop_tls.wait(timeout=10.0)

            th_tls = threading.Thread(target=_serve_stalled_tls, daemon=True)
            th_tls.start()
            try:
                orig_connect = mcp._connect_abortable_socket
                wrap_calls: List[Dict[str, Any]] = []

                def _slow_tcp_connect(*args: Any, **kwargs: Any) -> socket.socket:
                    time.sleep(0.22)
                    return orig_connect(*args, **kwargs)

                ctx_tls = ssl.create_default_context()
                orig_wrap = ctx_tls.wrap_socket

                def _spy_wrap(sock_arg: Any, *args: Any, **kwargs: Any) -> Any:
                    wrap_calls.append(dict(kwargs))
                    return orig_wrap(sock_arg, *args, **kwargs)

                c_tls = mcp._StreamableHTTPMCPClient(
                    "tls_stall",
                    f"https://127.0.0.1:{tls_port}/mcp",
                    allow_loopback=True,
                    timeout=0.55,
                    start_timeout=0.55,
                    ssl_context=ctx_tls,
                )
                with (
                    mock.patch.object(mcp, "_connect_abortable_socket", side_effect=_slow_tcp_connect),
                    mock.patch.object(ctx_tls, "wrap_socket", side_effect=_spy_wrap),
                ):
                    t_tls0 = time.monotonic()
                    with self.assertRaises(mcp.MCPTransportError) as ctx_tls_err:
                        c_tls.start()
                    elapsed_tls = time.monotonic() - t_tls0
                self.assertEqual(ctx_tls_err.exception.code, "timeout")
                self.assertTrue(wrap_calls and wrap_calls[0].get("do_handshake_on_connect") is False)
                self.assertLess(elapsed_tls, 1.25, f"slow TCP + stalled TLS handshake exceeded budget: {elapsed_tls:.2f}s")
                c_tls.close()

                # Concurrent close() aborts a stalled TLS handshake immediately without waiting for timeout!
                c_tls_close = mcp._StreamableHTTPMCPClient(
                    "tls_close",
                    f"https://127.0.0.1:{tls_port}/mcp",
                    allow_loopback=True,
                    timeout=5.0,
                    start_timeout=5.0,
                )
                tls_close_errs: List[BaseException] = []

                def _run_tls_start() -> None:
                    try:
                        c_tls_close.start()
                    except BaseException as exc:
                        tls_close_errs.append(exc)

                t_tc0 = time.monotonic()
                th_tc = threading.Thread(target=_run_tls_start, daemon=True)
                th_tc.start()
                time.sleep(0.15)
                c_tls_close.close()
                th_tc.join(timeout=2.0)
                elapsed_tc = time.monotonic() - t_tc0
                self.assertFalse(th_tc.is_alive(), "stalled TLS handshake must abort promptly on concurrent close()")
                self.assertLess(elapsed_tc, 1.5, f"concurrent close() during TLS handshake took {elapsed_tc:.2f}s")
                self.assertTrue(tls_close_errs and isinstance(tls_close_errs[0], mcp.MCPTransportError))
            finally:
                stop_tls.set()
                tls_sock.close()
                for c_s in accepted_tls_conns:
                    try:
                        c_s.close()
                    except OSError:
                        pass
                th_tls.join(timeout=2.0)

            # 7) C3 (R4): Early stdio protocol error with a descendant still holding stdout/stderr open
            #    MUST NOT block synchronously closing buffered pipes while reader threads are still alive!
            pid_file = root / "descendant.pid"
            bad_proto_py = root / "early_proto_descendant.py"
            bad_proto_py.write_text(
                textwrap.dedent(
                    f"""\
                    import subprocess, sys
                    p = subprocess.Popen(
                        [sys.executable, "-c", "import time; time.sleep(10.0)"],
                        stdin=subprocess.DEVNULL,
                        stdout=None,
                        stderr=None,
                    )
                    with open({str(pid_file)!r}, "w", encoding="utf-8") as fh:
                        fh.write(str(p.pid))
                    sys.stdout.write("NOT-VALID-JSON\\n")
                    sys.stdout.flush()
                    """
                ),
                encoding="utf-8",
            )
            c_desc = mcp._StdioMCPClient(
                "early_desc",
                [sys.executable, str(bad_proto_py)],
                timeout=2.5,
                start_timeout=2.5,
            )
            try:
                t_desc0 = time.monotonic()
                with self.assertRaises(mcp.MCPTransportError) as ctx_desc:
                    c_desc.start()
                elapsed_desc = time.monotonic() - t_desc0
                self.assertEqual(ctx_desc.exception.code, "protocol_error")
                self.assertLess(
                    elapsed_desc,
                    1.5,
                    f"early stdio protocol error with open descendant pipe blocked cleanup: {elapsed_desc:.2f}s",
                )
            finally:
                c_desc.close(deadline=time.monotonic() + 0.2)
                if pid_file.is_file():
                    try:
                        dpid = int(pid_file.read_text(encoding="utf-8").strip())
                        if os.name == "nt":
                            subprocess.run(
                                ["taskkill", "/PID", str(dpid), "/F"],
                                capture_output=True,
                                check=False,
                            )
                        else:
                            os.kill(dpid, 9)
                    except Exception:
                        pass

    def test_c4_chunked_sse_split_json_split_utf8_and_inbound_http_ping(self) -> None:
        received_replies: List[Dict[str, Any]] = []
        reply_event = threading.Event()

        class _ChunkedSSEHandler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, fmt: str, *args: Any) -> None:
                pass

            def _write_chunk(self, data: bytes) -> None:
                if not data:
                    return
                self.wfile.write(f"{len(data):x}\r\n".encode("ascii") + data + b"\r\n")
                self.wfile.flush()

            def do_DELETE(self) -> None:  # noqa: N802
                self.send_response(204)
                self.send_header("Content-Length", "0")
                self.end_headers()

            def do_POST(self) -> None:  # noqa: N802
                cl = int(self.headers.get("Content-Length") or "0")
                body = json.loads(self.rfile.read(cl).decode("utf-8"))
                # Inbound client reply to our server-initiated HTTP ping!
                if "method" not in body and body.get("id") == "http-ping-7":
                    received_replies.append(
                        {
                            "body": body,
                            "session": self.headers.get("Mcp-Session-Id"),
                            "proto": self.headers.get("MCP-Protocol-Version"),
                        }
                    )
                    reply_event.set()
                    self.send_response(202)
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return

                method = body.get("method")
                rid = body.get("id")
                if method == "initialize":
                    out = json.dumps(
                        {
                            "jsonrpc": "2.0",
                            "id": rid,
                            "result": {"protocolVersion": mcp.MCP_PROTOCOL_VERSION, "capabilities": {"tools": {}}},
                        }
                    ).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Mcp-Session-Id", "sess-c4")
                    self.send_header("Content-Length", str(len(out)))
                    self.end_headers()
                    self.wfile.write(out)
                    return
                if method == "notifications/initialized":
                    self.send_response(202)
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return
                if method == "tools/list":
                    out = json.dumps(
                        {
                            "jsonrpc": "2.0",
                            "id": rid,
                            "result": {"tools": [{"name": "chunk_echo", "inputSchema": {"type": "object"}}]},
                        }
                    ).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(out)))
                    self.end_headers()
                    self.wfile.write(out)
                    return
                if method == "tools/call":
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.send_header("Transfer-Encoding", "chunked")
                    self.end_headers()
                    # 1) Notification (no id -> must NOT trigger reply)
                    notif = b'data: {"jsonrpc":"2.0","method":"notifications/progress","params":{"step":1}}\r\n\r\n'
                    self._write_chunk(notif)
                    # 2) Inbound JSON-RPC ping request (has method + non-null id -> MUST get reply!)
                    ping_ev = b'data: {"jsonrpc":"2.0","id":"http-ping-7","method":"ping"}\r\n\r\n'
                    self._write_chunk(ping_ev)
                    # Wait briefly for client to POST back the ping response before finishing!
                    reply_event.wait(timeout=3.0)
                    # 3) Final result with 3-byte (€) + 4-byte (🚀) UTF-8 chars split RIGHT across chunk boundaries!
                    final_obj = {
                        "jsonrpc": "2.0",
                        "id": rid,
                        "result": {"content": [{"type": "text", "text": "price=€99 日本語 🚀"}], "isError": False},
                    }
                    final_line = b"data: " + json.dumps(final_obj, ensure_ascii=False).encode("utf-8") + b"\r\n\r\n"
                    # Cut right through the middle of multibyte UTF-8 bytes and JSON tokens!
                    euro_pos = final_line.index("€".encode("utf-8"))
                    rocket_pos = final_line.index("🚀".encode("utf-8"))
                    parts = [
                        final_line[: euro_pos + 1],
                        final_line[euro_pos + 1 : rocket_pos + 2],
                        final_line[rocket_pos + 2 :],
                    ]
                    for p in parts:
                        self._write_chunk(p)
                    self.wfile.write(b"0\r\n\r\n")
                    self.wfile.flush()
                    return
                self.send_response(400)
                self.send_header("Content-Length", "0")
                self.end_headers()

        srv = ThreadingHTTPServer(("127.0.0.1", 0), _ChunkedSSEHandler)
        port = srv.server_address[1]
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        try:
            client = mcp._StreamableHTTPMCPClient(
                "c4", f"http://127.0.0.1:{port}/mcp", allow_loopback=True, timeout=5.0, start_timeout=5.0
            )
            specs = client.start()
            self.assertEqual([s.name for s in specs], ["chunk_echo"])
            ok, text, err = client.call_tool("chunk_echo", {})
            self.assertTrue(ok, err)
            self.assertEqual(text, "price=€99 日本語 🚀")
            self.assertEqual(len(received_replies), 1)
            self.assertEqual(received_replies[0]["body"], {"jsonrpc": "2.0", "id": "http-ping-7", "result": {}})
            self.assertEqual(received_replies[0]["session"], "sess-c4")
            self.assertEqual(received_replies[0]["proto"], mcp.MCP_PROTOCOL_VERSION)
            client.close()
        finally:
            srv.shutdown()
            srv.server_close()
            t.join(timeout=3.0)

    def test_c4_open_stream_cr_only_sse_and_split_crlf(self) -> None:
        ping_replies: List[Dict[str, Any]] = []
        ping_replied = threading.Event()
        release_stream = threading.Event()

        class _OpenStreamCRHandler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, fmt: str, *args: Any) -> None:
                pass

            def _write_chunk(self, data: bytes) -> None:
                if not data:
                    return
                self.wfile.write(f"{len(data):x}\r\n".encode("ascii") + data + b"\r\n")
                self.wfile.flush()

            def do_DELETE(self) -> None:  # noqa: N802
                self.send_response(204)
                self.send_header("Content-Length", "0")
                self.end_headers()

            def do_POST(self) -> None:  # noqa: N802
                cl = int(self.headers.get("Content-Length") or "0")
                body = json.loads(self.rfile.read(cl).decode("utf-8"))
                if "method" not in body and body.get("id") == "cr-ping-1":
                    ping_replies.append(body)
                    ping_replied.set()
                    self.send_response(202)
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return
                method = body.get("method")
                rid = body.get("id")
                if method == "initialize":
                    out = json.dumps(
                        {
                            "jsonrpc": "2.0",
                            "id": rid,
                            "result": {"protocolVersion": mcp.MCP_PROTOCOL_VERSION, "capabilities": {"tools": {}}},
                        }
                    ).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Mcp-Session-Id", "sess-c4-cr")
                    self.send_header("Content-Length", str(len(out)))
                    self.end_headers()
                    self.wfile.write(out)
                    return
                if method == "notifications/initialized":
                    self.send_response(202)
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return
                if method == "tools/list":
                    out = json.dumps(
                        {
                            "jsonrpc": "2.0",
                            "id": rid,
                            "result": {
                                "tools": [
                                    {"name": "cr_open", "inputSchema": {"type": "object"}},
                                    {"name": "split_crlf", "inputSchema": {"type": "object"}},
                                ]
                            },
                        }
                    ).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(out)))
                    self.end_headers()
                    self.wfile.write(out)
                    return
                if method == "tools/call":
                    tname = (body.get("params") or {}).get("name")
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.send_header("Transfer-Encoding", "chunked")
                    self.end_headers()
                    if tname == "cr_open":
                        # 1) Inbound ping ended ONLY by \r\r with stream held open waiting for pong!
                        self._write_chunk(b'data: {"jsonrpc":"2.0","id":"cr-ping-1","method":"ping"}\r\r')
                        got_pong = ping_replied.wait(timeout=2.5)
                        # 2) Final result ended ONLY by \r\r, and stream stays OPEN without closing!
                        res_text = "cr-open-ok" if got_pong else "cr-ping-missed"
                        res_obj = {
                            "jsonrpc": "2.0",
                            "id": rid,
                            "result": {"content": [{"type": "text", "text": res_text}], "isError": False},
                        }
                        self._write_chunk(b"data: " + json.dumps(res_obj).encode("utf-8") + b"\r\r")
                        # Hold stream open until test releases it (proves no trailing byte / EOF needed!)
                        release_stream.wait(timeout=8.0)
                        try:
                            self.wfile.write(b"0\r\n\r\n")
                            self.wfile.flush()
                        except OSError:
                            pass
                        return
                    if tname == "split_crlf":
                        # Split \r and \n across chunk boundaries between JSON members (valid multiline SSE data)!
                        res_obj = {
                            "jsonrpc": "2.0",
                            "id": rid,
                            "result": {"content": [{"type": "text", "text": "split-crlf-ok"}], "isError": False},
                        }
                        part1 = b'{"jsonrpc": "2.0",'
                        part2 = json.dumps(res_obj)[len('{"jsonrpc": "2.0",') :].encode("utf-8")
                        self._write_chunk(b"data: " + part1 + b"\r")
                        self._write_chunk(b"\ndata: " + part2 + b"\r")
                        self._write_chunk(b"\n\r\n")
                        self.wfile.write(b"0\r\n\r\n")
                        self.wfile.flush()
                        return
                self.send_response(400)
                self.send_header("Content-Length", "0")
                self.end_headers()

        srv = ThreadingHTTPServer(("127.0.0.1", 0), _OpenStreamCRHandler)
        port = srv.server_address[1]
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        try:
            client = mcp._StreamableHTTPMCPClient(
                "c4_cr", f"http://127.0.0.1:{port}/mcp", allow_loopback=True, timeout=4.0, start_timeout=4.0
            )
            client.start()
            t0 = time.monotonic()
            ok, text, err = client.call_tool("cr_open", {})
            elapsed = time.monotonic() - t0
            self.assertTrue(ok, err)
            self.assertEqual(text, "cr-open-ok")
            self.assertLess(elapsed, 2.0, f"CR-only open stream stalled waiting for extra byte/EOF: {elapsed:.2f}s")
            self.assertEqual(len(ping_replies), 1)
            self.assertEqual(ping_replies[0], {"jsonrpc": "2.0", "id": "cr-ping-1", "result": {}})

            ok2, text2, err2 = client.call_tool("split_crlf", {})
            self.assertTrue(ok2, err2)
            self.assertEqual(text2, "split-crlf-ok")
            client.close()
        finally:
            release_stream.set()
            srv.shutdown()
            srv.server_close()
            t.join(timeout=3.0)

    def test_c5_never_return_executed_server_calls_across_all_paths(self) -> None:
        tok = _CharTokenizer()
        srv_tc_xml = '<tool_call>\n<function=srv_lookup>\n<parameter=q>\nhi\n</parameter>\n</function>\n</tool_call>'
        exec_count = {"n": 0}

        def _make_srv(responses: Sequence[str], *, max_rounds: int = 1) -> Tuple[Any, threading.Thread, int]:
            eng = _ScriptedEngine(tok, responses)
            srv = http_server.create_server(
                eng, host="127.0.0.1", port=0, model_id="qwen4moe", tokenizer=tok, dialect=Qwen4MoEDialect()
            )
            srv.mcp_manager._max_rounds = max_rounds
            srv.mcp_manager.register_local_tool(
                server="local",
                name="srv_lookup",
                description="Server tool",
                handler=lambda args: (exec_count.__setitem__("n", exec_count["n"] + 1) or "srv-result"),
            )
            th = threading.Thread(target=srv.serve_forever, daemon=True)
            th.start()
            return srv, th, int(srv.bound_port)

        # Case 1: max_rounds=1, stubborn model keeps emitting server tool call even on synthesis pass!
        for mode in ("non_stream", "oai_stream", "oai_resume_stream"):
            exec_count["n"] = 0
            srv, th, port = _make_srv([srv_tc_xml, srv_tc_xml], max_rounds=1)
            try:
                body: Dict[str, Any] = {
                    "model": "qwen4moe",
                    "messages": [{"role": "user", "content": "run tool"}],
                    "maya_mcp": True,
                }
                if mode == "oai_stream":
                    body["stream"] = True
                elif mode == "oai_resume_stream":
                    body["stream"] = True
                    body["maya_resume"] = True
                code, _, raw = _http_req(port, "POST", "/v1/chat/completions", body=body)
                self.assertEqual(code, 200, mode)
                self.assertEqual(exec_count["n"], 1, f"{mode}: server tool must execute exactly once")
                if mode == "non_stream":
                    doc = json.loads(raw.decode("utf-8"))
                    choice = doc["choices"][0]
                    self.assertNotIn("tool_calls", choice["message"], f"{mode}: must never return executed server call")
                    self.assertEqual(choice["finish_reason"], "stop")
                    self.assertTrue(choice["message"]["content"])
                    self.assertEqual(len(doc["mcp_tool_results"]), 1)
                else:
                    txt = raw.decode("utf-8")
                    self.assertIn('"maya_mcp"', txt)
                    finishes: List[str] = []
                    tc_deltas: List[Any] = []
                    for ln in txt.splitlines():
                        if not ln.startswith("data: ") or ln == "data: [DONE]":
                            continue
                        ch_doc = json.loads(ln[6:])
                        for ch in ch_doc.get("choices") or ():
                            if (ch.get("delta") or {}).get("tool_calls"):
                                tc_deltas.extend(ch["delta"]["tool_calls"])
                            if ch.get("finish_reason"):
                                finishes.append(ch["finish_reason"])
                    self.assertEqual(tc_deltas, [], f"{mode}: zero client tool_call deltas expected")
                    self.assertEqual(finishes, ["stop"], f"{mode}: must not emit tool_calls finish without client deltas")
            finally:
                srv.shutdown()
                srv.server_close()
                th.join(timeout=3.0)

        # Case 2: budget exhausted (MAX_TURN_TOOL_CALLS == 0) -> never return server call, clean stop!
        exec_count["n"] = 0
        srv, th, port = _make_srv([srv_tc_xml], max_rounds=2)
        try:
            with mock.patch.object(http_server, "MAX_TURN_TOOL_CALLS", 0):
                code, _, raw = _http_req(
                    port,
                    "POST",
                    "/v1/chat/completions",
                    body={"model": "qwen4moe", "messages": [{"role": "user", "content": "hi"}], "maya_mcp": True},
                )
            self.assertEqual(code, 200)
            self.assertEqual(exec_count["n"], 0)
            doc = json.loads(raw.decode("utf-8"))
            self.assertNotIn("tool_calls", doc["choices"][0]["message"])
            self.assertEqual(doc["choices"][0]["finish_reason"], "stop")
        finally:
            srv.shutdown()
            srv.server_close()
            th.join(timeout=3.0)

        # Case 2b: Mixed server + client call -> executes server call and returns ONLY the pending client call!
        cli_tc_xml = '<tool_call>\n<function=cli_tool>\n<parameter=x>\n1\n</parameter>\n</function>\n</tool_call>'
        mixed_xml = srv_tc_xml + "\n" + cli_tc_xml
        client_tool_def = [{"type": "function", "function": {"name": "cli_tool", "parameters": {"type": "object"}}}]
        for mode in ("non_stream", "oai_stream", "oai_resume_stream"):
            exec_count["n"] = 0
            srv_m, th_m, port_m = _make_srv([mixed_xml], max_rounds=1)
            try:
                body_m: Dict[str, Any] = {
                    "model": "qwen4moe",
                    "messages": [{"role": "user", "content": "mix"}],
                    "tools": client_tool_def,
                    "maya_mcp": True,
                }
                if mode == "oai_stream":
                    body_m["stream"] = True
                elif mode == "oai_resume_stream":
                    body_m["stream"] = True
                    body_m["maya_resume"] = True
                code_m, _, raw_m = _http_req(port_m, "POST", "/v1/chat/completions", body=body_m)
                self.assertEqual(code_m, 200, mode)
                self.assertEqual(exec_count["n"], 1, f"{mode}: server tool must execute once")
                if mode == "non_stream":
                    doc_m = json.loads(raw_m.decode("utf-8"))
                    tcs = doc_m["choices"][0]["message"].get("tool_calls") or []
                    self.assertEqual([t["function"]["name"] for t in tcs], ["cli_tool"])
                    self.assertEqual(doc_m["choices"][0]["finish_reason"], "tool_calls")
                else:
                    txt_m = raw_m.decode("utf-8")
                    tc_names: List[str] = []
                    finishes_m: List[str] = []
                    for ln in txt_m.splitlines():
                        if not ln.startswith("data: ") or ln == "data: [DONE]":
                            continue
                        ch_doc = json.loads(ln[6:])
                        for ch in ch_doc.get("choices") or ():
                            for tc in (ch.get("delta") or {}).get("tool_calls") or ():
                                fn = (tc.get("function") or {}).get("name")
                                if fn:
                                    tc_names.append(fn)
                            if ch.get("finish_reason"):
                                finishes_m.append(ch["finish_reason"])
                    self.assertEqual(tc_names, ["cli_tool"], f"{mode}: only pending client call should emit")
                    self.assertEqual(finishes_m, ["tool_calls"], mode)
            finally:
                srv_m.shutdown()
                srv_m.server_close()
                th_m.join(timeout=3.0)

        # Case 3: Anthropic /v1/messages (independent client-tool path without server MCP loop)
        # does not emit tool_use stop_reason without a matching tool_use block.
        srv_a, th_a, port_a = _make_srv(["Plain Anthropic reply"], max_rounds=1)
        try:
            code_a, _, raw_a = _http_req(
                port_a,
                "POST",
                "/v1/messages",
                body={"model": "qwen4moe", "max_tokens": 64, "stream": True, "messages": [{"role": "user", "content": "hi"}]},
            )
            self.assertEqual(code_a, 200)
            anth_txt = raw_a.decode("utf-8")
            self.assertNotIn('"stop_reason":"tool_use"', anth_txt)
            self.assertIn('"stop_reason":"end_turn"', anth_txt)
        finally:
            srv_a.shutdown()
            srv_a.server_close()
            th_a.join(timeout=3.0)

        # Case 4 (C5 R3): Forced client tool_choice JSON-as-text fallback MUST emit client tool_calls
        # delta chunks ONCE BEFORE finish_reason="tool_calls" in BOTH OpenAI and resumable streaming!
        forced_tool_def = [
            {
                "type": "function",
                "function": {
                    "name": "cli_fn",
                    "parameters": {"type": "object", "properties": {"city": {"type": "string"}}},
                },
            }
        ]
        for mode in ("oai_stream", "oai_resume_stream"):
            srv_f, th_f, port_f = _make_srv(['{"city": "London"}'], max_rounds=1)
            try:
                body_f: Dict[str, Any] = {
                    "model": "qwen4moe",
                    "messages": [{"role": "user", "content": "weather"}],
                    "tools": forced_tool_def,
                    "tool_choice": {"type": "function", "function": {"name": "cli_fn"}},
                    "maya_mcp": True,
                    "stream": True,
                }
                if mode == "oai_resume_stream":
                    body_f["maya_resume"] = True
                code_f, _, raw_f = _http_req(port_f, "POST", "/v1/chat/completions", body=body_f)
                self.assertEqual(code_f, 200, mode)
                events: List[Dict[str, Any]] = []
                for ln in raw_f.decode("utf-8").splitlines():
                    if not ln.startswith("data: ") or ln == "data: [DONE]":
                        continue
                    events.append(json.loads(ln[6:]))
                tc_indices: List[int] = []
                tc_names: List[str] = []
                tc_args: List[str] = []
                fin_indices: List[Tuple[int, str]] = []
                for idx_e, ev in enumerate(events):
                    for ch in ev.get("choices") or ():
                        for tc in (ch.get("delta") or {}).get("tool_calls") or ():
                            tc_indices.append(idx_e)
                            fn = tc.get("function") or {}
                            if fn.get("name"):
                                tc_names.append(fn["name"])
                            if fn.get("arguments"):
                                tc_args.append(fn["arguments"])
                        if ch.get("finish_reason"):
                            fin_indices.append((idx_e, ch["finish_reason"]))
                self.assertEqual(tc_names, ["cli_fn"], f"{mode}: forced client tool delta must emit exactly once")
                self.assertEqual(len(tc_args), 1, f"{mode}: expected one arguments delta, got {tc_args!r}")
                self.assertEqual(json.loads(tc_args[0]), {"city": "London"})
                self.assertEqual([fr for _, fr in fin_indices], ["tool_calls"], mode)
                self.assertLess(max(tc_indices), min(i for i, _ in fin_indices), f"{mode}: deltas must precede finish_reason")
            finally:
                srv_f.shutdown()
                srv_f.server_close()
                th_f.join(timeout=3.0)

        # Case 5 (C5 R3): Concurrent mcp_manager.close() mid-request MUST NOT reclassify a suppressed
        # server MCP tool call as a client tool call (request-scoped ownership snapshot)!
        for mode in ("non_stream", "oai_stream", "oai_resume_stream"):
            close_target: Dict[str, Any] = {}

            class _ClosingEngine(_ScriptedEngine):
                def generate(self, req: Any, *, slot_timeout: Optional[float] = 30.0, **kwargs: Any) -> Any:
                    if close_target.get("mgr") is not None:
                        close_target["mgr"].close()
                    return super().generate(req, slot_timeout=slot_timeout, **kwargs)

            eng_c = _ClosingEngine(tok, [srv_tc_xml])
            srv_c = http_server.create_server(
                eng_c, host="127.0.0.1", port=0, model_id="qwen4moe", tokenizer=tok, dialect=Qwen4MoEDialect()
            )
            srv_c.mcp_manager._max_rounds = 1
            srv_c.mcp_manager.register_local_tool(
                server="local",
                name="srv_lookup",
                description="Server tool",
                handler=lambda args: "srv-result",
            )
            close_target["mgr"] = srv_c.mcp_manager
            th_c = threading.Thread(target=srv_c.serve_forever, daemon=True)
            th_c.start()
            try:
                body_c: Dict[str, Any] = {
                    "model": "qwen4moe",
                    "messages": [{"role": "user", "content": "close race"}],
                    "maya_mcp": True,
                }
                if mode == "oai_stream":
                    body_c["stream"] = True
                elif mode == "oai_resume_stream":
                    body_c["stream"] = True
                    body_c["maya_resume"] = True
                code_c, _, raw_c = _http_req(int(srv_c.bound_port), "POST", "/v1/chat/completions", body=body_c)
                self.assertEqual(code_c, 200, mode)
                if mode == "non_stream":
                    doc_c = json.loads(raw_c.decode("utf-8"))
                    self.assertNotIn("tool_calls", doc_c["choices"][0]["message"], f"{mode}: closed server tool leaked")
                    self.assertEqual(doc_c["choices"][0]["finish_reason"], "stop", mode)
                else:
                    tc_leaked: List[Any] = []
                    fin_c: List[str] = []
                    for ln in raw_c.decode("utf-8").splitlines():
                        if not ln.startswith("data: ") or ln == "data: [DONE]":
                            continue
                        ch_doc = json.loads(ln[6:])
                        for ch in ch_doc.get("choices") or ():
                            if (ch.get("delta") or {}).get("tool_calls"):
                                tc_leaked.extend(ch["delta"]["tool_calls"])
                            if ch.get("finish_reason"):
                                fin_c.append(ch["finish_reason"])
                    self.assertEqual(tc_leaked, [], f"{mode}: closed server tool must never leak as client delta")
                    self.assertEqual(fin_c, ["stop"], mode)
            finally:
                srv_c.shutdown()
                srv_c.server_close()
                th_c.join(timeout=3.0)

        # Case 6 (C5 R4): Named server tool_choice S followed by client tool call C on the final pass
        # MUST return the exact same tool call ID, name, arguments, and finish_reason="tool_calls"
        # across non-streaming, OpenAI stream, and resumable stream!
        cli_c_xml = '<tool_call>\n<function=cli_tool>\n<parameter=x>\n42\n</parameter>\n</function>\n</tool_call>'
        for rounds_cfg in (1, 2):
            observed_by_mode: Dict[str, Tuple[str, str, Dict[str, Any], str]] = {}
            for mode in ("non_stream", "oai_stream", "oai_resume_stream"):
                exec_count["n"] = 0
                srv_sc, th_sc, port_sc = _make_srv([srv_tc_xml, cli_c_xml], max_rounds=rounds_cfg)
                try:
                    body_sc: Dict[str, Any] = {
                        "model": "qwen4moe",
                        "messages": [{"role": "user", "content": "run S then C"}],
                        "tools": client_tool_def,
                        "tool_choice": {"type": "function", "function": {"name": "srv_lookup"}},
                        "maya_mcp": True,
                    }
                    if mode == "oai_stream":
                        body_sc["stream"] = True
                    elif mode == "oai_resume_stream":
                        body_sc["stream"] = True
                        body_sc["maya_resume"] = True
                    code_sc, _, raw_sc = _http_req(port_sc, "POST", "/v1/chat/completions", body=body_sc)
                    self.assertEqual(code_sc, 200, f"{mode} rounds={rounds_cfg}")
                    self.assertEqual(exec_count["n"], 1, f"{mode} rounds={rounds_cfg}: S must run once")
                    if mode == "non_stream":
                        doc_sc = json.loads(raw_sc.decode("utf-8"))
                        tcs = doc_sc["choices"][0]["message"].get("tool_calls") or []
                        self.assertEqual(len(tcs), 1, doc_sc)
                        observed_by_mode[mode] = (
                            str(tcs[0]["id"]),
                            str(tcs[0]["function"]["name"]),
                            json.loads(tcs[0]["function"]["arguments"]),
                            str(doc_sc["choices"][0]["finish_reason"]),
                        )
                    else:
                        evs_sc = [
                            json.loads(ln[6:])
                            for ln in raw_sc.decode("utf-8").splitlines()
                            if ln.startswith("data: ") and ln != "data: [DONE]"
                        ]
                        tc_rows: List[Tuple[int, Dict[str, Any]]] = []
                        fin_rows: List[Tuple[int, str]] = []
                        for idx_e, ev in enumerate(evs_sc):
                            for ch in ev.get("choices") or ():
                                for tc in (ch.get("delta") or {}).get("tool_calls") or ():
                                    tc_rows.append((idx_e, tc))
                                if ch.get("finish_reason"):
                                    fin_rows.append((idx_e, str(ch["finish_reason"])))
                        self.assertEqual(len(tc_rows), 1, f"{mode} rounds={rounds_cfg}: expected 1 client tool delta, got {tc_rows!r}")
                        self.assertEqual([fr for _, fr in fin_rows], ["tool_calls"], f"{mode} rounds={rounds_cfg}")
                        self.assertLess(tc_rows[0][0], fin_rows[0][0], f"{mode}: tool delta must precede finish_reason")
                        tc_obj = tc_rows[0][1]
                        observed_by_mode[mode] = (
                            str(tc_obj["id"]),
                            str(tc_obj["function"]["name"]),
                            json.loads(tc_obj["function"]["arguments"]),
                            fin_rows[0][1],
                        )
                finally:
                    srv_sc.shutdown()
                    srv_sc.server_close()
                    th_sc.join(timeout=3.0)

            self.assertEqual(observed_by_mode["non_stream"][1], "cli_tool")
            self.assertEqual(observed_by_mode["non_stream"][2], {"x": 42})
            self.assertEqual(observed_by_mode["non_stream"][3], "tool_calls")
            self.assertEqual(
                observed_by_mode["oai_stream"],
                observed_by_mode["non_stream"],
                f"rounds={rounds_cfg}: OpenAI stream must match non-streaming S-then-C output",
            )
            self.assertEqual(
                observed_by_mode["oai_resume_stream"],
                observed_by_mode["non_stream"],
                f"rounds={rounds_cfg}: resumable stream must match non-streaming S-then-C output",
            )

        # Case 7 (R4-1): Exact 3-generation S -> S + C(x=42) -> C(x=7) after named server tool_choice S
        # with max_rounds=2: ALL three modes (non_stream, oai_stream, oai_resume_stream) MUST execute S twice,
        # invoke exactly 2 generations (never running Gen 3), retain C(x=42) (never C(x=7)), and match identically!
        cli_c7_xml = '<tool_call>\n<function=cli_tool>\n<parameter=x>\n7\n</parameter>\n</function>\n</tool_call>'
        mixed_s_c42_xml = srv_tc_xml + "\n" + cli_c_xml
        r41_observed: Dict[str, Tuple[int, int, List[Tuple[str, str, Dict[str, Any]]], str]] = {}
        for mode in ("non_stream", "oai_stream", "oai_resume_stream"):
            exec_count["n"] = 0
            srv_r41, th_r41, port_r41 = _make_srv([srv_tc_xml, mixed_s_c42_xml, cli_c7_xml], max_rounds=2)
            try:
                body_r41: Dict[str, Any] = {
                    "model": "qwen4moe",
                    "messages": [{"role": "user", "content": "run S then mixed S+C(42)"}],
                    "tools": client_tool_def,
                    "tool_choice": {"type": "function", "function": {"name": "srv_lookup"}},
                    "maya_mcp": True,
                }
                if mode == "oai_stream":
                    body_r41["stream"] = True
                elif mode == "oai_resume_stream":
                    body_r41["stream"] = True
                    body_r41["maya_resume"] = True
                code_r41, _, raw_r41 = _http_req(port_r41, "POST", "/v1/chat/completions", body=body_r41)
                self.assertEqual(code_r41, 200, mode)
                gen_count = int(srv_r41.engine._idx)
                srv_execs = int(exec_count["n"])
                if mode == "non_stream":
                    doc_r41 = json.loads(raw_r41.decode("utf-8"))
                    tcs_r41 = doc_r41["choices"][0]["message"].get("tool_calls") or []
                    cli_list = [
                        (str(tc["id"]), str(tc["function"]["name"]), json.loads(tc["function"]["arguments"]))
                        for tc in tcs_r41
                    ]
                    fin_r41 = str(doc_r41["choices"][0]["finish_reason"])
                else:
                    evs_r41 = [
                        json.loads(ln[6:])
                        for ln in raw_r41.decode("utf-8").splitlines()
                        if ln.startswith("data: ") and ln != "data: [DONE]"
                    ]
                    cli_list = []
                    fins_r41: List[str] = []
                    for ev in evs_r41:
                        for ch in ev.get("choices") or ():
                            for tc in (ch.get("delta") or {}).get("tool_calls") or ():
                                cli_list.append(
                                    (str(tc["id"]), str(tc["function"]["name"]), json.loads(tc["function"]["arguments"]))
                                )
                            if ch.get("finish_reason"):
                                fins_r41.append(str(ch["finish_reason"]))
                    self.assertEqual(len(fins_r41), 1, f"{mode}: {fins_r41!r}")
                    fin_r41 = fins_r41[0]
                r41_observed[mode] = (gen_count, srv_execs, cli_list, fin_r41)
            finally:
                srv_r41.shutdown()
                srv_r41.server_close()
                th_r41.join(timeout=3.0)

        self.assertEqual(r41_observed["non_stream"][0], 2, "must stop after 2 generations (Gen 3 never runs)")
        self.assertEqual(r41_observed["non_stream"][1], 2, "both S calls must execute")
        self.assertEqual(len(r41_observed["non_stream"][2]), 1)
        self.assertEqual(r41_observed["non_stream"][2][0][1], "cli_tool")
        self.assertEqual(r41_observed["non_stream"][2][0][2], {"x": 42})
        self.assertEqual(r41_observed["non_stream"][3], "tool_calls")
        self.assertEqual(r41_observed["oai_stream"], r41_observed["non_stream"])
        self.assertEqual(r41_observed["oai_resume_stream"], r41_observed["non_stream"])

    def test_c6_early_mcp_config_parse_errors_exit_cleanly(self) -> None:
        for argv in (
            ["serve", "--mcp-config", "https://evil.example/mcp.json"],
            ["serve", "--mcp-config", "a.json", "--mcp-config", "b.json"],
            ["serve", "--mcp-config"],
        ):
            err = io.StringIO()
            with redirect_stderr(err):
                rc = cli.main(argv)
            self.assertEqual(rc, 2, f"cli.main({argv}) rc={rc}")
            self.assertIn("error", err.getvalue().lower())

        for argv in (
            ["launch", "--mcp-config", "https://evil.example/mcp.json"],
            ["launch", "--mcp-config", "-"],
            ["launch", "--mcp-config"],
        ):
            err = io.StringIO()
            with redirect_stderr(err):
                rc = launch.main(argv)
            self.assertEqual(rc, 2, f"launch.main({argv}) rc={rc}")
            self.assertIn("error", err.getvalue().lower())

        err_g = io.StringIO()
        with redirect_stderr(err_g):
            rc_g = launch.gui_main(["--headless", "--mcp-config", "https://evil.example/mcp.json"])
        self.assertEqual(rc_g, 2)

    def test_c7_posix_mcp_config_refuses_group_and_world_writable_modes(self) -> None:
        if os.name == "nt":
            self.skipTest("POSIX mode check")
        with tempfile.TemporaryDirectory(prefix="maya-r2-c7-") as td:
            p = Path(td) / "mcp.json"
            p.write_text(json.dumps({"mcp_servers": {}}), encoding="utf-8")
            for bad_mode in (0o660, 0o602, 0o664, 0o666):
                os.chmod(p, bad_mode)
                with self.assertRaises(config_store.MCPConfigError, msg=f"mode {oct(bad_mode)} must be refused"):
                    config_store.load_mcp_config_file(p, dedicated=True)
            os.chmod(p, 0o600)
            cfg = config_store.load_mcp_config_file(p, dedicated=True)
            self.assertEqual(cfg.servers, ())


# ===========================================================================
# 4. T1 & L1-L5: Credits, Launch i18n, Linux GUI i18n, Progress, Vision & Export
# ===========================================================================


class TestT1AndL1ToL5(unittest.TestCase):
    def test_t1_readable_turboderp_in_de_and_es_readmes(self) -> None:
        for name in ("README.md", "README.pt-BR.md", "README.zh-CN.md", "README.ja.md", "README.es.md", "README.de.md"):
            with self.subTest(name=name):
                txt = (REPO_ROOT / name).read_text(encoding="utf-8")
                self.assertNotIn("%74urboderp", txt.lower())
                heading = "## Credits and license" if name == "README.md" else '<a name="credits-and-license"></a>'
                self.assertIn("](LICENSES.md)", txt.partition(heading)[2])

        notices = (REPO_ROOT / "LICENSES.md").read_text(encoding="utf-8")
        self.assertNotIn("%74urboderp", notices.lower())
        self.assertIn("Turboderp", notices)
        self.assertIn("https://github.com/turboderp-org/exllamav3", notices)
        self.assertIn("https://huggingface.co/turboderp/DeepSeek-V4.1-Flash-1017-exl3/tree/2.25bpw", notices)

    def test_l1_launch_forwards_language_into_automatic_first_run_wizard(self) -> None:
        with tempfile.TemporaryDirectory(prefix="maya-r2-l1-") as td:
            dd = Path(td) / "data"
            seen_tags: List[str] = []

            def _fake_wizard(opts: Any, *, headless: bool = False, stream: Any = None, translator: Any = None) -> bootstrap.BootstrapResult:
                seen_tags.append(translator.tag if translator is not None else "")
                return bootstrap.BootstrapResult(ok=False, mode="cancelled", data_dir=dd, error="stop-for-test")

            with (
                mock.patch.object(launch, "verify_active_installation", return_value=None),
                mock.patch.object(launch, "run_wizard", side_effect=_fake_wizard),
            ):
                err = io.StringIO()
                with redirect_stderr(err):
                    launch.main(["launch", "--data-dir", str(dd), "--lang", "es", "--headless", "--no-browser"])
                with redirect_stderr(io.StringIO()):
                    launch.gui_main(["--data-dir", str(dd), "--lang", "de", "--headless", "--no-browser"])
            self.assertEqual(seen_tags, ["es", "de"])

    def test_l2_linux_gui_installer_localized_across_all_six_locales(self) -> None:
        linux_inst = _load_linux_install_module()
        for tag in i18n.SUPPORTED_LOCALES:
            cat = linux_inst._load_linux_locale_catalog(tag)
            for key in (
                "linux.guiTitle",
                "linux.guiReady",
                "linux.guiLaunch",
                "linux.guiRetry",
                "linux.guiClose",
                "linux.guiClosing",
                "linux.guiInstalled",
                "linux.guiFailed",
                "linux.progStageApp",
                "linux.progDone",
            ):
                self.assertIn(key, cat, f"{tag} missing {key}")
                self.assertTrue(cat[key].strip())

        # Exercise run_gui_installer with a lightweight fake Tk module to confirm German strings are wired!
        recorded: Dict[str, Any] = {"titles": [], "labels": [], "buttons": [], "vars": []}

        class _FakeVar:
            def __init__(self, value: Any = "") -> None:
                self._v = value
                recorded["vars"].append(value)

            def set(self, v: Any) -> None:
                self._v = v
                recorded["vars"].append(v)

            def get(self) -> Any:
                return self._v

        class _FakeWidget:
            def __init__(self, *args: Any, **kwargs: Any) -> None:
                if "text" in kwargs:
                    recorded["buttons"].append(kwargs["text"])

            def pack(self, *args: Any, **kwargs: Any) -> None:
                pass

            def configure(self, *args: Any, **kwargs: Any) -> None:
                pass

        class _FakeTk:
            def __init__(self) -> None:
                self._cbs: List[Any] = []
                self._destroyed = False

            def title(self, s: str) -> None:
                recorded["titles"].append(s)

            def geometry(self, s: str) -> None:
                pass

            def configure(self, **kw: Any) -> None:
                pass

            def protocol(self, *args: Any) -> None:
                pass

            def after(self, ms: int, fn: Any) -> None:
                if not self._destroyed:
                    self._cbs.append(fn)

            def destroy(self) -> None:
                self._destroyed = True

            def mainloop(self) -> None:
                steps = 0
                while self._cbs and not self._destroyed and steps < 20:
                    cb = self._cbs.pop(0)
                    cb()
                    steps += 1
                    time.sleep(0.02)

        fake_tk = types.ModuleType("tkinter")
        fake_tk.Tk = _FakeTk  # type: ignore[attr-defined]
        fake_tk.StringVar = _FakeVar  # type: ignore[attr-defined]
        fake_tk.DoubleVar = _FakeVar  # type: ignore[attr-defined]
        fake_tk.Frame = _FakeWidget  # type: ignore[attr-defined]
        fake_tk.Label = _FakeWidget  # type: ignore[attr-defined]
        fake_tk.Button = _FakeWidget  # type: ignore[attr-defined]
        fake_ttk = types.ModuleType("tkinter.ttk")
        fake_ttk.Progressbar = _FakeWidget  # type: ignore[attr-defined]
        fake_tk.ttk = fake_ttk  # type: ignore[attr-defined]

        de_cat = linux_inst._load_linux_locale_catalog("de")
        with (
            mock.patch.dict(sys.modules, {"tkinter": fake_tk, "tkinter.ttk": fake_ttk}),
            mock.patch.object(linux_inst, "install_maya_linux", side_effect=RuntimeError("disk full")),
        ):
            rc = linux_inst.run_gui_installer(payload_dir=Path("/tmp"), locale_tag="de", catalog=de_cat)
        self.assertEqual(rc, 1)
        self.assertEqual(recorded["titles"], [de_cat["linux.guiTitle"]])
        self.assertIn(de_cat["linux.guiLaunch"], recorded["buttons"])
        self.assertIn(de_cat["linux.guiRetry"], recorded["buttons"])
        self.assertIn(de_cat["linux.guiClose"], recorded["buttons"])
        self.assertIn(de_cat["linux.guiReady"], recorded["vars"])
        self.assertIn(linux_inst._linux_t(de_cat, "linux.guiFailed", error="disk full"), recorded["vars"])

    def test_l3_structured_translated_progress_and_stage_discover_six_locale_parity(self) -> None:
        hole_re = re.compile(r"\{([A-Za-z_][A-Za-z_0-9]*)\}")
        locales_dir = REPO_ROOT / "maya_app" / "locales"
        en_doc = json.loads((locales_dir / "en.json").read_text(encoding="utf-8"))
        for key in (
            "stage.discover",
            "bootstrap.checkMemory",
            "bootstrap.verifyModelDir",
            "bootstrap.discoverRelease",
            "bootstrap.discoverBeforeIndex",
            "bootstrap.installRelease",
        ):
            self.assertIn(key, en_doc)

        for tag in i18n.SUPPORTED_LOCALES:
            raw = (locales_dir / f"{tag}.json").read_text(encoding="utf-8")
            self.assertNotIn("\u2013", raw)
            self.assertNotIn("\u2014", raw)
            doc = json.loads(raw)
            self.assertEqual(set(doc.keys()), set(en_doc.keys()))
            for k in en_doc:
                self.assertEqual(Counter(hole_re.findall(doc[k])), Counter(hole_re.findall(en_doc[k])))

        tr_de = i18n.Translator("de")
        pm = bootstrap.ProgressMessage(
            "Verifying local model folder /models/qwen...",
            key="bootstrap.verifyModelDir",
            params={"path": "/models/qwen"},
        )
        self.assertIsInstance(pm, str)
        self.assertIn("/models/qwen", bootstrap.format_progress_message(tr_de, pm))
        self.assertIn("Lokaler Modellordner", bootstrap.format_progress_message(tr_de, pm))
        # Plain raw native diagnostics remain literal!
        self.assertEqual(bootstrap.format_progress_message(tr_de, "ELF magic mismatch 0xdead"), "ELF magic mismatch 0xdead")
        self.assertEqual(tr_de.t("stage.discover"), "Versionsermittlung")

        # Headless bootstrap translates stage & progress in German!
        with tempfile.TemporaryDirectory(prefix="maya-r2-l3-") as td:
            buf = io.StringIO()
            bootstrap.run_headless_bootstrap(
                bootstrap.BootstrapOptions(data_dir=Path(td) / "data", production=False),
                stream=buf,
                translator=tr_de,
            )
            out_txt = buf.getvalue()
            self.assertIn(tr_de.t("stage.preflight"), out_txt)
            self.assertIn(tr_de.t("bootstrap.checkMemory"), out_txt)

    def test_l4_nemochonk_vision_3_3gb_and_maya_xs_8gb_32gb_fit(self) -> None:
        nc = catalog.CATALOG_BY_ID["nemochonk"]
        for q in nc.quants:
            self.assertAlmostEqual(q.vision_gb, 3.3, places=2)
        xs = next(q for q in nc.quants if q.quant_id == "Maya-XS")
        self.assertEqual(
            xs.approved_shard_digests["Mistral-5-Nano-Maya-XS-IQ2_XXS.gguf"],
            ("d6460f16c4a43f21182299713c6679b0d07b6a0619875cb048ae2820b4f6641d",),
        )
        est32 = catalog.estimate_memory_gb(xs, context_tokens=32768, include_drafter=True, include_vision=True)
        self.assertAlmostEqual(est32["vision_gb"], 3.3, places=2)
        self.assertAlmostEqual(est32["total_gb"], 36.24, places=2)
        fit32 = catalog.classify_hardware_fit(nc, xs, vram_gb=8.0, ram_gb=32.0, context_tokens=32768)
        self.assertEqual(fit32["fit"], "hybrid_gpu_ram")
        self.assertTrue(fit32["fits"])
        fit64 = catalog.classify_hardware_fit(nc, xs, vram_gb=8.0, ram_gb=32.0, context_tokens=65536)
        self.assertEqual(fit64["fit"], "hybrid_gpu_ram")
        self.assertTrue(fit64["fits"])
        self.assertTrue(fit64["vision_included"])
        self.assertIn("3.3 GB", fit64["vision_note"])
        self.assertIn("optional", fit64["vision_note"].lower())

        # L4 (R3): Single unified hardware-fit answer across catalog, bootstrap, and wizard GUI!
        boot_req = bootstrap.estimate_model_requirements(
            nc, quant_id="Maya-XS", context_tokens=65536, vram_gb=8.0, ram_gb=32.0
        )
        wiz_fit = gui.compute_wizard_entry_fit(
            nc, quant_id="Maya-XS", vram_gb=8.0, ram_gb=32.0, context_tokens=65536
        )
        for key in ("fit", "fits", "total_gb", "vision_gb", "vision_included", "vision_note"):
            self.assertEqual(boot_req[key], fit64[key], f"bootstrap vs catalog mismatch on {key}")
            self.assertEqual(wiz_fit[key], fit64[key], f"gui vs catalog mismatch on {key}")
        self.assertIn("3.3 GB", wiz_fit["display_fit_label"])

        # BootstrapRunner.run with 8 GB GPU + 32 GB RAM passes memory preflight for Maya-XS,
        # while 0 GB GPU + 32 GB RAM fails memory preflight consistently and notes the optional 3.3 GB vision allocation!
        with tempfile.TemporaryDirectory(prefix="maya-r3-l4-") as td:
            dd = Path(td) / "data"
            with (
                mock.patch.object(bootstrap, "_detect_ram_gb", return_value=32.0),
                mock.patch.object(bootstrap, "_detect_vram_gb", return_value=8.0),
            ):
                ok_res = bootstrap.run_headless_bootstrap(
                    bootstrap.BootstrapOptions(
                        data_dir=dd,
                        model_id="nemochonk",
                        quant_id="Maya-XS",
                        vram_gb=8.0,
                        context_tokens=65536,
                        require_model_selection=False,
                        production=False,
                    )
                )
            self.assertNotEqual(ok_res.mode, "preflight", ok_res.error)
            self.assertNotIn("insufficient", (ok_res.error or "").lower(), ok_res.error)

            with (
                mock.patch.object(bootstrap, "_detect_ram_gb", return_value=32.0),
                mock.patch.object(bootstrap, "_detect_vram_gb", return_value=0.0),
            ):
                fail_res = bootstrap.run_headless_bootstrap(
                    bootstrap.BootstrapOptions(
                        data_dir=Path(td) / "data_cpu",
                        model_id="nemochonk",
                        quant_id="Maya-XS",
                        vram_gb=0.0,
                        context_tokens=65536,
                        require_model_selection=False,
                        production=False,
                    )
                )
            self.assertFalse(fail_res.ok)
            self.assertEqual(fail_res.mode, "preflight", fail_res.error)
            self.assertIn("3.3 GB", fail_res.error or "")
            self.assertIn("optional", (fail_res.error or "").lower())

            # L4 (R4): Saved NemoChonk Maya-XS config on 8 GB GPU + 32 GB RAM with omitted --quant
            # MUST resolve as Maya-XS (38.04 GB fits hybrid), NOT be rejected as Maya-S (44.10 GB)!
            dd_saved = Path(td) / "data_saved_xs"
            p_saved = maya_paths.resolve_paths(data_dir=dd_saved)
            p_saved.ensure_dirs()
            xs_gguf = _make_gguf(
                Path(td) / "xs_weights" / "Mistral-5-Nano-Maya-XS-IQ2_XXS.gguf",
                arch="nemochonk",
                name="NemoChonk",
            )
            (p_saved.managed_configs_dir / "nemochonk.json").write_text(
                json.dumps(
                    {
                        "schema": 1,
                        "model_id": "nemochonk",
                        "display_name": "NemoChonk",
                        "model_path": str(xs_gguf),
                        "backend": "cuda",
                        "gpus": [0],
                        "quant": "Maya-XS",
                        "settings": {"ctx_max": 65536},
                    }
                ),
                encoding="utf-8",
            )
            self.assertEqual(catalog.resolve_quant_option(nc, None, saved_quant_id="Maya-XS").quant_id, "Maya-XS")
            fake_disk = types.SimpleNamespace(
                total=200 * (1024 ** 3),
                used=10 * (1024 ** 3),
                free=190 * (1024 ** 3),
            )
            with (
                mock.patch.object(bootstrap, "_detect_ram_gb", return_value=32.0),
                mock.patch.object(bootstrap, "_detect_vram_gb", return_value=8.0),
                mock.patch("shutil.disk_usage", return_value=fake_disk),
            ):
                saved_xs_res = bootstrap.run_headless_bootstrap(
                    bootstrap.BootstrapOptions(
                        data_dir=dd_saved,
                        model_id="nemochonk",
                        quant_id=None,
                        model_dir=None,
                        production=False,
                    )
                )
            self.assertNotEqual(saved_xs_res.mode, "preflight", saved_xs_res.error)
            self.assertNotIn("insufficient", (saved_xs_res.error or "").lower(), saved_xs_res.error)

            # L4 (R4): Unavailable VRAM info (0.0 fallback without CPU-only opt-in) MUST be distinguished
            # from a confirmed CPU-only choice (allow_cpu=True / backend='cpu')!
            fit_unavail = catalog.classify_hardware_fit(
                nc,
                None,
                saved_quant_id="Maya-XS",
                vram_gb=None,
                vram_known=False,
                ram_gb=32.0,
                context_tokens=65536,
            )
            self.assertEqual(fit_unavail["quant_id"], "Maya-XS")
            self.assertEqual(fit_unavail["vram_status"], "unavailable")
            self.assertFalse(fit_unavail["vram_known"])
            self.assertEqual(fit_unavail["fit"], "vram_unknown")
            self.assertTrue(fit_unavail["fits"])

            fit_cpu_confirmed = catalog.classify_hardware_fit(
                nc,
                None,
                saved_quant_id="Maya-XS",
                vram_gb=0.0,
                vram_known=True,
                cpu_only=True,
                ram_gb=32.0,
                context_tokens=65536,
            )
            self.assertEqual(fit_cpu_confirmed["vram_status"], "cpu_only")
            self.assertTrue(fit_cpu_confirmed["cpu_only"])
            self.assertEqual(fit_cpu_confirmed["fit"], "insufficient")
            self.assertFalse(fit_cpu_confirmed["fits"])

            with (
                mock.patch.object(bootstrap, "_detect_ram_gb", return_value=32.0),
                mock.patch.object(bootstrap, "_detect_vram_gb", return_value=0.0),
                mock.patch("shutil.disk_usage", return_value=fake_disk),
            ):
                # Unavailable VRAM (no explicit --cpu / vram_gb) does NOT falsely reject saved Maya-XS as CPU-only!
                unavail_res = bootstrap.run_headless_bootstrap(
                    bootstrap.BootstrapOptions(
                        data_dir=dd_saved,
                        model_id="nemochonk",
                        quant_id=None,
                        model_dir=None,
                        production=False,
                    )
                )
                self.assertNotEqual(unavail_res.mode, "preflight", unavail_res.error)

                # Confirmed CPU-only choice (allow_cpu=True) DOES reject Maya-XS on 32 GB RAM!
                cpu_only_res = bootstrap.run_headless_bootstrap(
                    bootstrap.BootstrapOptions(
                        data_dir=dd_saved,
                        model_id="nemochonk",
                        quant_id=None,
                        model_dir=None,
                        backend="cpu",
                        allow_cpu=True,
                        production=False,
                    )
                )
                self.assertFalse(cpu_only_res.ok)
                self.assertEqual(cpu_only_res.mode, "preflight", cpu_only_res.error)
                self.assertIn("CPU-only", cpu_only_res.error)
                self.assertIn("Maya-XS", cpu_only_res.error)
                self.assertIn("3.3 GB", cpu_only_res.error)

    def test_l4_wizard_saved_state_overrides_refresh_and_translated_vram_unknown(self) -> None:
        """L4 (R5): Wizard populates validated saved state, preserves Maya-XS when untouched, honors explicit XS->S change,
        forwards backend/allow_cpu, refreshes on saved-state changes, and translates setup.vram_unknown across all 6 locales."""
        nc = catalog.CATALOG_BY_ID["nemochonk"]
        with tempfile.TemporaryDirectory(prefix="maya-r5-l4-wiz-") as td:
            root = Path(td)
            dd = root / "data"
            ps = maya_paths.resolve_paths(data_dir=dd)
            ps.ensure_dirs()
            xs_gguf = _make_gguf(
                root / "xs_weights" / "Mistral-5-Nano-Maya-XS-IQ2_XXS.gguf",
                arch="nemochonk",
                name="NemoChonk",
            )
            cfg_path = ps.managed_configs_dir / "nemochonk.json"
            cfg_doc = {
                "schema": 1,
                "model_id": "nemochonk",
                "display_name": "NemoChonk",
                "model_path": str(xs_gguf),
                "backend": "cuda",
                "gpus": [0],
                "quant": "Maya-XS",
                "settings": {"ctx_max": 65536},
            }
            cfg_path.write_text(json.dumps(cfg_doc), encoding="utf-8")
            if os.name != "nt":
                os.chmod(cfg_path, 0o600)

            # Build an offline built-in bundle so untouched wizard submission can complete E2E!
            seed, pub = crypto.generate_ed25519_keypair(force_pure_python=True)
            plat = ri.current_platform_id()
            ext = ".dll" if os.name == "nt" else ".so"
            bin_hdr = (
                (b"MZ" + b"\x00" * 58 + b"\x40\x00\x00\x00PE\x00\x00\x64\x86" + b"\x00" * 32)
                if os.name == "nt"
                else (b"\x7fELF\x02\x01\x01\x00" + b"\x00" * 56)
            )
            eng = root / ("maya-core.exe" if os.name == "nt" else "maya-core")
            eng.write_bytes(bin_hdr + b"core-l4")
            eng.chmod(0o755)
            pack_so = root / f"maya-backend-cuda13{ext}"
            pack_so.write_bytes(bin_hdr + b"cuda13-l4")
            st_dir = root / "st_l4"
            good_ver_l4 = subprocess.CompletedProcess([str(eng), "--version"], 0, "maya-core 2.0.0\n", "")
            with (
                mock.patch.dict(repo_identity.PINNED_RELEASE_PUBLIC_KEYS, {"maya-v2-release-2026": pub.hex()}, clear=False),
                mock.patch("tools.check_version_consistency.subprocess.run", return_value=good_ver_l4),
            ):
                maya_core_release_pack.stage_production_release(
                    out_dir=st_dir,
                    engine_bin=eng,
                    version="2.0.0",
                    platform_id=plat,
                    base_url="https://github.com/mw00/MayaEngine/releases/download/v2.0.0",
                    signing_seed=seed,
                    packs={"cuda13": pack_so},
                    modules={},
                    core_build_mode=ri.CORE_BUILD_MODE_BUILTIN,
                    builtin_models=ri.IN_SCOPE_MODELS,
                    models_dir=REPO_ROOT / "models",
                    repo_root=REPO_ROOT,
                    ed25519_backend="pure",
                    enforce_version_consistency=True,
                )
            gen = maya_core_release_pack.resolve_stage_generation_dir(st_dir)
            idx = json.loads((gen / "index.json").read_text(encoding="utf-8"))
            mp_prep = inst_mgr.InstallManager(root / "prep", public_key=pub, production=True, require_repo_discovery=False)
            bundle_zip = mp_prep.create_bundle(
                root / "bundle_l4.zip",
                idx,
                gen,
                core_versions=["2.0.0"],
                pack_versions={"cuda13": ["2.0.0"]},
                module_versions={},
            )

            fake_disk = types.SimpleNamespace(
                total=200 * (1024 ** 3),
                used=10 * (1024 ** 3),
                free=190 * (1024 ** 3),
            )
            pf_8_32 = bootstrap.SystemPreflight(
                platform_id=plat,
                os_name="Linux",
                arch="x86_64",
                cpu_count=8,
                ram_gb=32.0,
                free_disk_gb=190.0,
                data_dir=dd,
                writable=True,
                vram_gb=8.0,
                vram_detected=True,
            )

            # 1) Untouched wizard submission preserves saved Maya-XS (38.04 GB fits on 8 GB GPU + 32 GB RAM) and carries backend/allow_cpu!
            opts_untouched = bootstrap.BootstrapOptions(
                data_dir=dd,
                paths=ps,
                from_bundle=bundle_zip,
                model_id="nemochonk",
                quant_id=None,
                model_dir=None,
                backend="cuda",
                allow_cpu=False,
                public_key=pub,
                production=True,
                allow_loopback_urls=True,
                probe_binary=False,
            )
            wiz = gui.MayaSetupWizard(opts_untouched, paths=ps)
            state = wiz.init_wizard_state(pf_8_32)
            self.assertEqual(state["selected_model_id"], "nemochonk")
            self.assertEqual(state["selected_quant_id"], "Maya-XS")
            self.assertFalse(state["quant_overridden"])
            nc_fit = state["row_fits"]["nemochonk"]
            self.assertEqual(nc_fit["quant_id"], "Maya-XS")
            self.assertAlmostEqual(nc_fit["total_gb"], 38.04, places=2)
            self.assertTrue(nc_fit["fits"])

            sub_opts = wiz.build_submit_options(state)
            self.assertIsNone(sub_opts.quant_id)
            self.assertEqual(sub_opts.backend, "cuda")
            self.assertFalse(sub_opts.allow_cpu)

            with (
                mock.patch.dict(repo_identity.PINNED_RELEASE_PUBLIC_KEYS, {"maya-v2-release-2026": pub.hex()}, clear=False),
                mock.patch.object(bootstrap, "_detect_ram_gb", return_value=32.0),
                mock.patch.object(bootstrap, "_detect_vram_gb", return_value=8.0),
                mock.patch("shutil.disk_usage", return_value=fake_disk),
            ):
                res_untouched = wiz.submit_wizard(state, pf_8_32)
            self.assertTrue(res_untouched.ok, f"untouched wizard submission failed: {res_untouched.error}")
            sel_saved = json.loads((ps.config_dir / "selected_model.json").read_text(encoding="utf-8"))
            self.assertEqual(sel_saved["model_id"], "nemochonk")
            self.assertEqual(sel_saved["quant_id"], "Maya-XS")

            # R5-1: Official Mistral-5-Nano-Maya-XS-IQ2_XXS.gguf passes selection reload, ordinary launch,
            # explicit quant launch, AND running-instance reuse cleanly, while preserving all A22 rejections!
            reloaded_name, reloaded_doc, reloaded_status = launch._load_saved_model_selection(ps)
            self.assertEqual(reloaded_status, "ok", f"R5-1: saved Maya-XS reload failed: {reloaded_status}")
            self.assertEqual(reloaded_name, "nemochonk.json")
            self.assertEqual(reloaded_doc.get("quant"), "Maya-XS")

            exp_name, exp_doc, exp_status = launch._load_saved_model_selection(
                ps, requested_model_id="nemochonk", requested_quant_id="Maya-XS"
            )
            self.assertEqual(exp_status, "ok")
            self.assertEqual(exp_name, "nemochonk.json")
            self.assertEqual(exp_doc.get("model_id"), "nemochonk")

            launched_calls: List[Tuple[str, int]] = []

            def _fake_starter(verified: Any, lpaths: Any, host: str, port: int, token: str, **kw: Any) -> Tuple[int, str]:
                launched_calls.append((host, port))
                return os.getpid(), f"http://{host}:{port}"

            with mock.patch.dict(repo_identity.PINNED_RELEASE_PUBLIC_KEYS, {"maya-v2-release-2026": pub.hex()}, clear=False):
                out_launch = launch.run_launch(
                    data_dir=dd,
                    host="127.0.0.1",
                    port=18123,
                    open_browser=False,
                    production=True,
                    probe_binary=False,
                    server_starter=_fake_starter,
                )
            self.assertTrue(out_launch.ok, f"R5-1: ordinary launch of saved Maya-XS failed: {out_launch.error}")
            self.assertEqual(out_launch.action, "launched")
            self.assertEqual(len(launched_calls), 1)
            # Release instance lock state created by server_starter handoff so subsequent reuse probes stay clean.
            launch.InstanceLock(ps).release()

            # Running-instance reuse (both saved-selection reuse and explicit --model/--quant reuse)!
            xs_health = {
                "status": "ok",
                "model_loaded": True,
                "model_id": "nemochonk",
                "model": "nemochonk",
                "model_path": str(xs_gguf),
                "quant": "Maya-XS",
            }
            fake_running = {
                "host": "127.0.0.1",
                "port": 18123,
                "url": "http://127.0.0.1:18123",
                "version": "2.0.0",
                "pid": os.getpid(),
                "ui_ready": True,
                "model_loaded": True,
                "health": xs_health,
            }
            with (
                mock.patch.dict(repo_identity.PINNED_RELEASE_PUBLIC_KEYS, {"maya-v2-release-2026": pub.hex()}, clear=False),
                mock.patch.object(launch.InstanceLock, "check_running_verified_instance", return_value=fake_running),
            ):
                reuse_saved = launch.run_launch(
                    data_dir=dd, host="127.0.0.1", port=18123, open_browser=False, dry_run=True, production=True, probe_binary=False
                )
                reuse_explicit = launch.run_launch(
                    data_dir=dd,
                    host="127.0.0.1",
                    port=18123,
                    open_browser=False,
                    dry_run=True,
                    production=True,
                    probe_binary=False,
                    model_id="nemochonk",
                    quant_id="Maya-XS",
                )
                reuse_wrong_q = launch.run_launch(
                    data_dir=dd,
                    host="127.0.0.1",
                    port=18123,
                    open_browser=False,
                    dry_run=True,
                    production=True,
                    probe_binary=False,
                    model_id="nemochonk",
                    quant_id="Maya-S",
                )
            self.assertTrue(reuse_saved.ok and reuse_saved.action == "reused", reuse_saved)
            self.assertTrue(reuse_explicit.ok and reuse_explicit.action == "reused", reuse_explicit)
            self.assertFalse(reuse_wrong_q.ok, "A22: wrong quant Maya-S must reject Maya-XS running instance")

            # A22 rejection checks: mismatched family, wrong quant, unapproved suffix, and modified shard!
            dd_a22 = root / "data_a22_nc"
            ps_a22 = maya_paths.resolve_paths(data_dir=dd_a22)
            ps_a22.ensure_dirs()
            # (a) Mismatched family (Qwen4 header inside Mistral-5-Nano-Maya-XS-IQ2_XXS.gguf filename)
            bad_fam_gguf = _make_gguf(root / "a22_badfam" / "Mistral-5-Nano-Maya-XS-IQ2_XXS.gguf", arch="qwen4exp", name="Qwen4")
            (ps_a22.managed_configs_dir / "nemochonk.json").write_text(
                json.dumps({"schema": 1, "model_id": "nemochonk", "model_path": str(bad_fam_gguf), "quant": "Maya-XS", "backend": "cuda", "gpus": [0]}),
                encoding="utf-8",
            )
            (ps_a22.config_dir / "selected_model.json").write_text(
                json.dumps({"schema": 1, "model_id": "nemochonk", "config_file": "nemochonk.json", "quant_id": "Maya-XS"}),
                encoding="utf-8",
            )
            self.assertEqual(launch._load_saved_model_selection(ps_a22)[2], "broken")
            # (b) Wrong quant (Maya-S declared against official Maya-XS file)
            (ps_a22.managed_configs_dir / "nemochonk.json").write_text(
                json.dumps({"schema": 1, "model_id": "nemochonk", "model_path": str(xs_gguf), "quant": "Maya-S", "backend": "cuda", "gpus": [0]}),
                encoding="utf-8",
            )
            (ps_a22.config_dir / "selected_model.json").write_text(
                json.dumps({"schema": 1, "model_id": "nemochonk", "config_file": "nemochonk.json", "quant_id": "Maya-S"}),
                encoding="utf-8",
            )
            self.assertEqual(launch._load_saved_model_selection(ps_a22)[2], "broken")
            # (c) Unapproved suffix (Mistral-5-Nano-Maya-XS-IQ2_XXS-extra.gguf)
            bad_suf_gguf = _make_gguf(root / "a22_badsuf" / "Mistral-5-Nano-Maya-XS-IQ2_XXS-extra.gguf", arch="nemochonk", name="NemoChonk")
            (ps_a22.managed_configs_dir / "nemochonk.json").write_text(
                json.dumps({"schema": 1, "model_id": "nemochonk", "model_path": str(bad_suf_gguf), "quant": "Maya-XS", "backend": "cuda", "gpus": [0]}),
                encoding="utf-8",
            )
            (ps_a22.config_dir / "selected_model.json").write_text(
                json.dumps({"schema": 1, "model_id": "nemochonk", "config_file": "nemochonk.json", "quant_id": "Maya-XS"}),
                encoding="utf-8",
            )
            self.assertEqual(launch._load_saved_model_selection(ps_a22)[2], "broken")
            # (d) Modified shard (tampered bytes after verified_revisions recorded)
            mod_gguf = _make_gguf(root / "a22_mod" / "Mistral-5-Nano-Maya-XS-IQ2_XXS.gguf", arch="nemochonk", name="NemoChonk")
            orig_sha = hashlib.sha256(mod_gguf.read_bytes()).hexdigest()
            (ps_a22.managed_configs_dir / "nemochonk.json").write_text(
                json.dumps({
                    "schema": 1,
                    "model_id": "nemochonk",
                    "model_path": str(mod_gguf),
                    "import_root": str(mod_gguf.parent),
                    "quant": "Maya-XS",
                    "backend": "cuda",
                    "gpus": [0],
                    "verified_revisions": {mod_gguf.name: orig_sha},
                }),
                encoding="utf-8",
            )
            self.assertEqual(launch._load_saved_model_selection(ps_a22)[2], "ok")
            mod_gguf.write_bytes(mod_gguf.read_bytes() + b"\xff")
            self.assertEqual(launch._load_saved_model_selection(ps_a22)[2], "broken")

            # 2) Explicit wizard change from Maya-XS to Maya-S sets quant_overridden, updates estimate to 44.10 GB (insufficient),
            #    and submits quant_id="Maya-S" so bootstrap enforces the explicit change!
            wiz.select_quant(state, "Maya-S", pf_8_32)
            self.assertTrue(state["quant_overridden"])
            self.assertEqual(state["selected_quant_id"], "Maya-S")
            nc_fit_s = state["row_fits"]["nemochonk"]
            self.assertEqual(nc_fit_s["quant_id"], "Maya-S")
            self.assertAlmostEqual(nc_fit_s["total_gb"], 44.10, places=2)
            self.assertFalse(nc_fit_s["fits"])
            sub_opts_s = wiz.build_submit_options(state)
            self.assertEqual(sub_opts_s.quant_id, "Maya-S")
            with (
                mock.patch.dict(repo_identity.PINNED_RELEASE_PUBLIC_KEYS, {"maya-v2-release-2026": pub.hex()}, clear=False),
                mock.patch.object(bootstrap, "_detect_ram_gb", return_value=32.0),
                mock.patch.object(bootstrap, "_detect_vram_gb", return_value=8.0),
                mock.patch("shutil.disk_usage", return_value=fake_disk),
            ):
                res_explicit_s = wiz.submit_wizard(state, pf_8_32)
            self.assertFalse(res_explicit_s.ok)
            self.assertIn(res_explicit_s.mode, ("model_required", "preflight"))

            # 3) Carrying backend="cpu" + allow_cpu=True into submission and refreshing estimate when saved state changes!
            opts_cpu = bootstrap.BootstrapOptions(
                data_dir=dd,
                paths=ps,
                from_bundle=bundle_zip,
                model_id="nemochonk",
                backend="cpu",
                allow_cpu=True,
                public_key=pub,
                production=True,
                probe_binary=False,
            )
            wiz_cpu = gui.MayaSetupWizard(opts_cpu, paths=ps)
            st_cpu = wiz_cpu.init_wizard_state(pf_8_32)
            sub_cpu = wiz_cpu.build_submit_options(st_cpu)
            self.assertEqual(sub_cpu.backend, "cpu")
            self.assertTrue(sub_cpu.allow_cpu)
            self.assertTrue(st_cpu["row_fits"]["nemochonk"]["cpu_only"])
            self.assertFalse(st_cpu["row_fits"]["nemochonk"]["fits"])

            # Mutate saved nemochonk.json context from 65536 -> 32768 and verify wizard refresh updates estimate immediately!
            wiz_ref = gui.MayaSetupWizard(opts_untouched, paths=ps)
            st_ref = wiz_ref.init_wizard_state(pf_8_32)
            self.assertAlmostEqual(st_ref["row_fits"]["nemochonk"]["total_gb"], 38.04, places=2)
            cfg_doc_32k = dict(cfg_doc)
            cfg_doc_32k["settings"] = {"ctx_max": 32768}
            cfg_path.write_text(json.dumps(cfg_doc_32k), encoding="utf-8")
            changed = wiz_ref.sync_wizard_state(st_ref, pf_8_32)
            self.assertTrue(changed)
            self.assertAlmostEqual(st_ref["row_fits"]["nemochonk"]["total_gb"], 36.24, places=2)

            # 4) Translated unknown-VRAM fit label across all 6 locales!
            en_fit_unk = catalog.classify_hardware_fit(
                nc,
                None,
                saved_quant_id="Maya-XS",
                vram_gb=None,
                vram_known=False,
                ram_gb=32.0,
                context_tokens=65536,
                translator=i18n.Translator("en"),
            )
            self.assertEqual(en_fit_unk["fit"], "vram_unknown")
            self.assertTrue(en_fit_unk["fits"])
            self.assertIn("8.0", en_fit_unk["label"])
            for tag in i18n.SUPPORTED_LOCALES:
                tr = i18n.Translator(tag)
                f_loc = gui.compute_wizard_entry_fit(
                    nc,
                    saved_quant_id="Maya-XS",
                    vram_gb=None,
                    vram_known=False,
                    ram_gb=32.0,
                    context_tokens=65536,
                    translator=tr,
                )
                self.assertEqual(f_loc["fit"], "vram_unknown", tag)
                expected_lbl = tr.t("setup.vram_unknown", gb=tr.format_number(8.0, decimals=1))
                self.assertEqual(f_loc["label"], expected_lbl, tag)
                self.assertNotEqual(f_loc["label"], "setup.vram_unknown", tag)
                if tag != "en":
                    self.assertNotEqual(f_loc["label"], en_fit_unk["label"], f"{tag} must not fall back to literal English")

            # 5) R5-3: Fresh --model-dir folders (single-variant Maya-L only AND multi-variant Maya-S + Maya-L)!
            pf_24_64 = bootstrap.SystemPreflight(
                platform_id=plat,
                os_name="Linux",
                arch="x86_64",
                cpu_count=8,
                ram_gb=64.0,
                free_disk_gb=190.0,
                data_dir=dd,
                writable=True,
                vram_gb=24.0,
                vram_detected=True,
            )
            single_l_dir = root / "fresh_maya_l_only"
            l_only_gguf = _make_gguf(single_l_dir / "Mistral-5-Nano-Maya-L.gguf", arch="nemochonk", name="NemoChonk")
            dd_r53_single = root / "data_r53_single"
            ps_r53_single = maya_paths.resolve_paths(data_dir=dd_r53_single)
            opts_r53_single = bootstrap.BootstrapOptions(
                data_dir=dd_r53_single,
                paths=ps_r53_single,
                from_bundle=bundle_zip,
                model_id="nemochonk",
                model_dir=single_l_dir,
                quant_id=None,
                backend="cuda",
                allow_cpu=False,
                public_key=pub,
                production=True,
                allow_loopback_urls=True,
                probe_binary=False,
            )
            wiz_l = gui.MayaSetupWizard(opts_r53_single, paths=ps_r53_single)
            st_l = wiz_l.init_wizard_state(pf_24_64)
            # Single-variant Maya-L folder updates selector AND memory estimate to Maya-L (NOT Maya-S!) and submits Maya-L!
            self.assertEqual(st_l["selected_quant_id"], "Maya-L")
            self.assertEqual(st_l["row_fits"]["nemochonk"]["quant_id"], "Maya-L")
            est_l_expected = catalog.classify_hardware_fit(nc, "Maya-L", vram_gb=24.0, vram_known=True, ram_gb=64.0)["total_gb"]
            self.assertAlmostEqual(st_l["row_fits"]["nemochonk"]["total_gb"], est_l_expected, places=2)
            sub_l = wiz_l.build_submit_options(st_l)
            self.assertEqual(sub_l.quant_id, "Maya-L")
            with (
                mock.patch.dict(repo_identity.PINNED_RELEASE_PUBLIC_KEYS, {"maya-v2-release-2026": pub.hex()}, clear=False),
                mock.patch.object(bootstrap, "_detect_ram_gb", return_value=64.0),
                mock.patch.object(bootstrap, "_detect_vram_gb", return_value=24.0),
                mock.patch("shutil.disk_usage", return_value=fake_disk),
            ):
                res_l_ok = wiz_l.submit_wizard(st_l, pf_24_64)
            self.assertTrue(res_l_ok.ok, f"R5-3 single-variant Maya-L submit failed: {res_l_ok.error}")
            cfg_l_saved = json.loads((ps_r53_single.managed_configs_dir / "nemochonk.json").read_text(encoding="utf-8"))
            sel_l_saved = json.loads((ps_r53_single.config_dir / "selected_model.json").read_text(encoding="utf-8"))
            self.assertEqual(cfg_l_saved["quant"], "Maya-L")
            self.assertEqual(sel_l_saved["quant_id"], "Maya-L")
            self.assertEqual(Path(cfg_l_saved["model_path"]).name, l_only_gguf.name)

            # Explicit override to Maya-S on Maya-L-only folder MUST fail closed (never saving Maya-L under Maya-S)!
            wiz_l.select_quant(st_l, "Maya-S", pf_24_64)
            self.assertEqual(wiz_l.build_submit_options(st_l).quant_id, "Maya-S")
            with (
                mock.patch.dict(repo_identity.PINNED_RELEASE_PUBLIC_KEYS, {"maya-v2-release-2026": pub.hex()}, clear=False),
                mock.patch.object(bootstrap, "_detect_ram_gb", return_value=64.0),
                mock.patch.object(bootstrap, "_detect_vram_gb", return_value=24.0),
                mock.patch("shutil.disk_usage", return_value=fake_disk),
            ):
                res_l_mismatch = wiz_l.submit_wizard(st_l, pf_24_64)
            self.assertFalse(res_l_mismatch.ok, "R5-3: requesting Maya-S on Maya-L-only folder must fail closed")

            # Multi-variant folder (Maya-S + Maya-L): displays & submits recommended Maya-S, and honors switch to Maya-L!
            multi_dir = root / "fresh_multi_s_l"
            s_multi_gguf = _make_gguf(multi_dir / "Mistral-5-Nano-Maya-S.gguf", arch="nemochonk", name="NemoChonk")
            l_multi_gguf = _make_gguf(multi_dir / "Mistral-5-Nano-Maya-L.gguf", arch="nemochonk", name="NemoChonk")
            dd_r53_multi = root / "data_r53_multi"
            ps_r53_multi = maya_paths.resolve_paths(data_dir=dd_r53_multi)
            opts_r53_multi = bootstrap.BootstrapOptions(
                data_dir=dd_r53_multi,
                paths=ps_r53_multi,
                from_bundle=bundle_zip,
                model_id="nemochonk",
                model_dir=multi_dir,
                quant_id=None,
                backend="cuda",
                allow_cpu=False,
                public_key=pub,
                production=True,
                allow_loopback_urls=True,
                probe_binary=False,
            )
            wiz_m = gui.MayaSetupWizard(opts_r53_multi, paths=ps_r53_multi)
            st_m = wiz_m.init_wizard_state(pf_24_64)
            self.assertEqual(st_m["selected_quant_id"], "Maya-S")
            self.assertEqual(st_m["row_fits"]["nemochonk"]["quant_id"], "Maya-S")
            self.assertEqual(wiz_m.build_submit_options(st_m).quant_id, "Maya-S")
            with (
                mock.patch.dict(repo_identity.PINNED_RELEASE_PUBLIC_KEYS, {"maya-v2-release-2026": pub.hex()}, clear=False),
                mock.patch.object(bootstrap, "_detect_ram_gb", return_value=64.0),
                mock.patch.object(bootstrap, "_detect_vram_gb", return_value=24.0),
                mock.patch("shutil.disk_usage", return_value=fake_disk),
            ):
                res_m_s = wiz_m.submit_wizard(st_m, pf_24_64)
            self.assertTrue(res_m_s.ok, res_m_s.error)
            cfg_m_s = json.loads((ps_r53_multi.managed_configs_dir / "nemochonk.json").read_text(encoding="utf-8"))
            self.assertEqual(cfg_m_s["quant"], "Maya-S")
            self.assertEqual(Path(cfg_m_s["model_path"]).name, s_multi_gguf.name)

            wiz_m.select_quant(st_m, "Maya-L", pf_24_64)
            self.assertEqual(st_m["row_fits"]["nemochonk"]["quant_id"], "Maya-L")
            self.assertEqual(wiz_m.build_submit_options(st_m).quant_id, "Maya-L")
            with (
                mock.patch.dict(repo_identity.PINNED_RELEASE_PUBLIC_KEYS, {"maya-v2-release-2026": pub.hex()}, clear=False),
                mock.patch.object(bootstrap, "_detect_ram_gb", return_value=64.0),
                mock.patch.object(bootstrap, "_detect_vram_gb", return_value=24.0),
                mock.patch("shutil.disk_usage", return_value=fake_disk),
            ):
                res_m_l = wiz_m.submit_wizard(st_m, pf_24_64)
            self.assertTrue(res_m_l.ok, res_m_l.error)
            cfg_m_l = json.loads((ps_r53_multi.managed_configs_dir / "nemochonk.json").read_text(encoding="utf-8"))
            self.assertEqual(cfg_m_l["quant"], "Maya-L")
            self.assertEqual(Path(cfg_m_l["model_path"]).name, l_multi_gguf.name)

            # 6) L4 (R6): Saved CPU config explicit consent control, identical display/submission inputs,
            #    and real cli.main(["setup", ...]) entry point forwarding for saved CPU, explicit CPU, and explicit GPU override!
            dd_cpu_saved = root / "data_l4_cpu_saved"
            ps_cpu_saved = maya_paths.resolve_paths(data_dir=dd_cpu_saved)
            ps_cpu_saved.ensure_dirs()
            cpu_cfg_p = ps_cpu_saved.managed_configs_dir / "nemochonk.json"
            cpu_cfg_p.write_text(
                json.dumps({
                    "schema": 1,
                    "model_id": "nemochonk",
                    "display_name": "NemoChonk",
                    "model_path": str(xs_gguf),
                    "backend": "cpu",
                    "quant": "Maya-XS",
                    "settings": {"ctx_max": 32768},
                }),
                encoding="utf-8",
            )
            if os.name != "nt":
                os.chmod(cpu_cfg_p, 0o600)
            pf_cpu_64 = bootstrap.SystemPreflight(
                platform_id=plat,
                os_name="Linux",
                arch="x86_64",
                cpu_count=8,
                ram_gb=64.0,
                free_disk_gb=190.0,
                data_dir=dd_cpu_saved,
                writable=True,
                vram_gb=0.0,
                vram_detected=False,
            )
            opts_saved_cpu = bootstrap.BootstrapOptions(
                data_dir=dd_cpu_saved,
                paths=ps_cpu_saved,
                from_bundle=bundle_zip,
                model_id="nemochonk",
                backend=None,
                allow_cpu=False,
                public_key=pub,
                production=True,
                allow_loopback_urls=True,
                probe_binary=False,
            )
            wiz_scpu = gui.MayaSetupWizard(opts_saved_cpu, paths=ps_cpu_saved)
            st_scpu = wiz_scpu.init_wizard_state(pf_cpu_64)
            self.assertTrue(st_scpu["saved_cpu_selected"])
            self.assertTrue(st_scpu["cpu_consent_required"])
            self.assertFalse(st_scpu["cpu_consent_granted"])
            self.assertTrue(st_scpu["row_fits"]["nemochonk"]["cpu_only"])
            self.assertIsNone(st_scpu["resolved_backend"])
            self.assertFalse(st_scpu["resolved_allow_cpu"])
            # Without explicit CPU consent, submission preserves A17 opt-in rule and rejects cleanly!
            sub_no_consent = wiz_scpu.build_submit_options(st_scpu)
            self.assertIsNone(sub_no_consent.backend)
            self.assertFalse(sub_no_consent.allow_cpu)
            with (
                mock.patch.dict(repo_identity.PINNED_RELEASE_PUBLIC_KEYS, {"maya-v2-release-2026": pub.hex()}, clear=False),
                mock.patch.object(bootstrap, "_detect_ram_gb", return_value=64.0),
                mock.patch.object(bootstrap, "_detect_vram_gb", return_value=0.0),
                mock.patch("shutil.disk_usage", return_value=fake_disk),
            ):
                res_no_consent = wiz_scpu.submit_wizard(st_scpu, pf_cpu_64)
            self.assertFalse(res_no_consent.ok, "A17: saved CPU config without explicit consent must fail")
            self.assertIn("cpu", res_no_consent.error.lower())

            # Granting explicit CPU consent aligns display AND submission on (backend="cpu", allow_cpu=True) and succeeds!
            wiz_scpu.set_cpu_consent(st_scpu, True, pf_cpu_64)
            self.assertFalse(st_scpu["cpu_consent_required"])
            self.assertTrue(st_scpu["cpu_consent_granted"])
            self.assertEqual(st_scpu["resolved_backend"], "cpu")
            self.assertTrue(st_scpu["resolved_allow_cpu"])
            sub_consented = wiz_scpu.build_submit_options(st_scpu)
            self.assertEqual(sub_consented.backend, "cpu")
            self.assertTrue(sub_consented.allow_cpu)
            with (
                mock.patch.dict(repo_identity.PINNED_RELEASE_PUBLIC_KEYS, {"maya-v2-release-2026": pub.hex()}, clear=False),
                mock.patch.object(bootstrap, "_detect_ram_gb", return_value=64.0),
                mock.patch.object(bootstrap, "_detect_vram_gb", return_value=0.0),
                mock.patch("shutil.disk_usage", return_value=fake_disk),
            ):
                res_consented = wiz_scpu.submit_wizard(st_scpu, pf_cpu_64)
            self.assertTrue(res_consented.ok, f"L4: consented saved CPU setup failed: {res_consented.error}")

            # Real setup entry point: cli.main(["setup", ...]) -> launch.main(["wizard", ...]) -> run_wizard(b_opts)!
            captured_bopts: List[bootstrap.BootstrapOptions] = []

            def _capture_run_wizard(b_opts: bootstrap.BootstrapOptions, **kw: Any) -> bootstrap.BootstrapResult:
                captured_bopts.append(b_opts)
                return bootstrap.BootstrapResult(ok=True, mode="dry_run", data_dir=b_opts.data_dir)

            with mock.patch.object(launch, "run_wizard", side_effect=_capture_run_wizard):
                # (a) Saved CPU setup without --cpu/--backend forwards backend=None, allow_cpu=False, quant_id=None
                rc_s_saved = cli.main(["setup", "--model", "nemochonk", "--headless", "--data-dir", str(dd_cpu_saved)])
                # (b) Explicit --cpu + --quant Maya-XS forwards backend="cpu", allow_cpu=True, quant_id="Maya-XS"
                rc_s_cpu = cli.main([
                    "setup", "--model", "nemochonk", "--quant", "Maya-XS", "--cpu", "--headless", "--data-dir", str(dd_cpu_saved)
                ])
                # (c) Explicit GPU override --backend cuda + --quant Maya-XS forwards backend="cuda", allow_cpu=False, quant_id="Maya-XS"
                rc_s_gpu = cli.main([
                    "setup", "--model", "nemochonk", "--quant", "Maya-XS", "--backend", "cuda", "--headless", "--data-dir", str(dd_cpu_saved)
                ])
            self.assertEqual((rc_s_saved, rc_s_cpu, rc_s_gpu), (0, 0, 0))
            self.assertEqual(len(captured_bopts), 3)
            self.assertIsNone(captured_bopts[0].backend)
            self.assertFalse(captured_bopts[0].allow_cpu)
            self.assertIsNone(captured_bopts[0].quant_id)
            self.assertEqual(captured_bopts[1].backend, "cpu")
            self.assertTrue(captured_bopts[1].allow_cpu)
            self.assertEqual(captured_bopts[1].quant_id, "Maya-XS")
            self.assertEqual(captured_bopts[2].backend, "cuda")
            self.assertFalse(captured_bopts[2].allow_cpu)
            self.assertEqual(captured_bopts[2].quant_id, "Maya-XS")

            # A17 opt-in enforcement on BOTH real entry points when --backend cpu is passed without --cpu!
            err_a17_s, err_a17_w = io.StringIO(), io.StringIO()
            with redirect_stderr(err_a17_s):
                rc_a17_s = cli.main(["setup", "--model", "nemochonk", "--backend", "cpu", "--headless", "--data-dir", str(dd_cpu_saved)])
            with redirect_stderr(err_a17_w):
                rc_a17_w = launch.main(["wizard", "--model", "nemochonk", "--backend", "cpu", "--headless", "--data-dir", str(dd_cpu_saved)])
            self.assertEqual(rc_a17_s, 2)
            self.assertEqual(rc_a17_w, 2)

            # Verify explicit GPU override overrides saved CPU in wizard display AND submission simultaneously!
            wiz_gpu_ov = gui.MayaSetupWizard(
                bootstrap.BootstrapOptions(
                    data_dir=dd_cpu_saved,
                    paths=ps_cpu_saved,
                    model_id="nemochonk",
                    quant_id="Maya-XS",
                    backend="cuda",
                    allow_cpu=False,
                ),
                paths=ps_cpu_saved,
            )
            st_gpu_ov = wiz_gpu_ov.init_wizard_state(pf_8_32)
            self.assertFalse(st_gpu_ov["saved_cpu_selected"])
            self.assertFalse(st_gpu_ov["cpu_consent_required"])
            self.assertFalse(st_gpu_ov["row_fits"]["nemochonk"]["cpu_only"])
            self.assertEqual(wiz_gpu_ov.build_submit_options(st_gpu_ov).backend, "cuda")
            self.assertFalse(wiz_gpu_ov.build_submit_options(st_gpu_ov).allow_cpu)

    def test_nemochonk_hide_off_ui_levels_other_families_untouched_and_effort_forwarding(self) -> None:
        """Owner-approved NemoChonk-only UI update: low/high/max (default high, no off), other 5 families keep off/no_think,
        6-locale parity with mode.high + setup.vram_unknown, and HTTP server forwards reasoning_effort to NemoChonkDialect."""
        state_js_path = REPO_ROOT / "maya_app" / "web" / "state.js"
        state_src = state_js_path.read_text(encoding="utf-8")

        # 1) Verify MODEL_FAMILIES via Node ESM when available, plus static source assertions on every platform.
        if shutil.which("node"):
            check_js = textwrap.dedent(
                r"""
                import assert from "node:assert/strict";
                import { MODEL_FAMILIES } from "./state.js";
                const nc = MODEL_FAMILIES.nemochonk;
                assert.equal(nc.defaultLevel, "high");
                assert.deepEqual(nc.levels, [
                  { id: "low", labelKey: "mode.low", enableThinking: true, effort: "low" },
                  { id: "high", labelKey: "mode.high", enableThinking: true, effort: "high" },
                  { id: "max", labelKey: "mode.max", enableThinking: true, effort: "max" },
                ]);
                assert.ok(!nc.levels.some((l) => l.id === "off" || l.enableThinking === false));
                for (const fam of ["qwen4", "ik2", "glm", "deepseek"]) {
                  assert.ok(
                    MODEL_FAMILIES[fam].levels.some((l) => l.id === "off" && l.enableThinking === false),
                    `${fam} must keep off mode`
                  );
                }
                assert.ok(
                  MODEL_FAMILIES.hy4.levels.some((l) => l.id === "no_think" && l.enableThinking === false),
                  "hy4 must keep no_think mode"
                );
                console.log("NODE_STATE_OK");
                """
            )
            with tempfile.TemporaryDirectory(prefix="maya-r5-node-nc-") as ntd:
                nroot = Path(ntd)
                (nroot / "package.json").write_text('{"type":"module"}', encoding="utf-8")
                for fname in ("state.js", "lib.js", "i18n.js", "preact.js"):
                    shutil.copyfile(REPO_ROOT / "maya_app" / "web" / fname, nroot / fname)
                script_p = nroot / "check_nc.mjs"
                script_p.write_text(check_js, encoding="utf-8")
                proc = subprocess.run(["node", str(script_p)], capture_output=True, text=True, timeout=15)
                self.assertEqual(proc.returncode, 0, proc.stderr + proc.stdout)
                self.assertIn("NODE_STATE_OK", proc.stdout)

        # Static verification on all platforms (even without node):
        nc_block_m = re.search(r"nemochonk:\s*\{(.*?)\n  \},", state_src, re.DOTALL)
        self.assertIsNotNone(nc_block_m)
        nc_block = nc_block_m.group(1)
        self.assertIn('id: "low", labelKey: "mode.low", enableThinking: true, effort: "low"', nc_block)
        self.assertIn('id: "high", labelKey: "mode.high", enableThinking: true, effort: "high"', nc_block)
        self.assertIn('id: "max", labelKey: "mode.max", enableThinking: true, effort: "max"', nc_block)
        self.assertIn('defaultLevel: "high"', nc_block)
        self.assertNotIn('id: "off"', nc_block)
        self.assertNotIn("enableThinking: false", nc_block)
        for fam, off_id in (("qwen4", "off"), ("ik2", "off"), ("glm", "off"), ("deepseek", "off"), ("hy4", "no_think")):
            fm = re.search(rf"{fam}:\s*\{{(.*?)\n  \}},", state_src, re.DOTALL)
            self.assertIsNotNone(fm, fam)
            self.assertIn(f'id: "{off_id}"', fm.group(1), f"{fam} must retain {off_id}")

        # 2) Verify all 6 locales have exact key parity, 0 duplicate keys, exact placeholders, mode.high, setup.vram_unknown, and 0 en/em dashes!
        locales_dir = REPO_ROOT / "maya_app" / "locales"
        placeholder_re = re.compile(r"\{[^{}]+\}")

        def _load_no_dupes(p: Path) -> Dict[str, str]:
            seen: set[str] = set()
            dupes: List[str] = []

            def _hook(pairs: List[Tuple[str, Any]]) -> Dict[str, Any]:
                d: Dict[str, Any] = {}
                for k, v in pairs:
                    if k in seen:
                        dupes.append(k)
                    seen.add(k)
                    d[k] = v
                return d

            raw_txt = p.read_text(encoding="utf-8")
            self.assertNotIn("\u2013", raw_txt, f"en dash in {p.name}")
            self.assertNotIn("\u2014", raw_txt, f"em dash in {p.name}")
            doc = json.loads(raw_txt, object_pairs_hook=_hook)
            self.assertEqual(dupes, [], f"duplicate keys in {p.name}: {dupes}")
            return doc

        en_loc = _load_no_dupes(locales_dir / "en.json")
        self.assertIn("mode.high", en_loc)
        self.assertIn("setup.vram_unknown", en_loc)
        self.assertIn("setup.cpuConsent", en_loc)
        en_keys = set(en_loc.keys())
        for tag in i18n.SUPPORTED_LOCALES:
            loc = _load_no_dupes(locales_dir / f"{tag}.json")
            self.assertEqual(set(loc.keys()), en_keys, f"{tag} key mismatch")
            self.assertTrue(loc["mode.high"].strip(), f"{tag} empty mode.high")
            self.assertTrue(loc["setup.vram_unknown"].strip(), f"{tag} empty setup.vram_unknown")
            self.assertTrue(loc["setup.cpuConsent"].strip(), f"{tag} empty setup.cpuConsent")
            if tag != "en":
                self.assertNotEqual(loc["setup.cpuConsent"], en_loc["setup.cpuConsent"], f"{tag} untranslated setup.cpuConsent")
            for k in en_keys:
                self.assertEqual(
                    Counter(placeholder_re.findall(str(loc[k]))),
                    Counter(placeholder_re.findall(str(en_loc[k]))),
                    f"{tag}:{k} placeholder mismatch",
                )

        # 3) Verify HTTP server /health never advertises "off" and NemoChonk forwards low/high/max effort into prompt rendering!
        tok = _CharTokenizer()
        captured_prompts: List[str] = []

        class _CapturingEngine(_ScriptedEngine):
            def health(self) -> Dict[str, Any]:
                return {
                    "running": self.is_running,
                    "status": "ok" if self.is_running else "stopped",
                    "max_context": self.max_context,
                    "parallel": self.parallel,
                    "active_slots": 0,
                }

            def generate(self, req: Any, *, slot_timeout: Optional[float] = 30.0, **kwargs: Any) -> Any:
                pids = getattr(req, "prompt_ids", ()) if not isinstance(req, (list, tuple)) else req
                captured_prompts.append(self._tok.decode(pids))
                return super().generate(req, slot_timeout=slot_timeout, **kwargs)

        eng_nc = _CapturingEngine(tok, ["ok"])
        srv_nc = http_server.create_server(
            eng_nc,
            host="127.0.0.1",
            port=0,
            model_id="nemochonk",
            tokenizer=tok,
            dialect=NemoChonkDialect(),
        )
        th_nc = threading.Thread(target=srv_nc.serve_forever, daemon=True)
        th_nc.start()
        try:
            st_h, _, raw_h = _http_req(int(srv_nc.bound_port), "GET", "/health")
            self.assertEqual(st_h, 200)
            h_doc = json.loads(raw_h.decode("utf-8"))
            self.assertNotIn("thinking_levels", h_doc)
            self.assertNotIn("off", json.dumps(h_doc).lower())

            for eff in ("low", "high", "max"):
                captured_prompts.clear()
                st_c, _, raw_c = _http_req(
                    int(srv_nc.bound_port),
                    "POST",
                    "/v1/chat/completions",
                    body={
                        "model": "nemochonk",
                        "messages": [{"role": "user", "content": f"effort {eff}"}],
                        "enable_thinking": True,
                        "reasoning_effort": eff,
                        "max_tokens": 8,
                    },
                )
                self.assertEqual(st_c, 200, raw_c.decode("utf-8", "replace"))
                self.assertEqual(len(captured_prompts), 1)
                self.assertIn(f'"reasoning_effort": "{eff}"', captured_prompts[0])

            # R5-6: Shared reasoning_effort validation across /v1/chat/completions, /tokenize, and /apply-template!
            for bad_eff in (123, True, ["high"], "turbo"):
                for ep, req_body in (
                    (
                        "/v1/chat/completions",
                        {"model": "nemochonk", "messages": [{"role": "user", "content": "hi"}], "reasoning_effort": bad_eff, "max_tokens": 8},
                    ),
                    (
                        "/tokenize",
                        {"messages": [{"role": "user", "content": "hi"}], "reasoning_effort": bad_eff},
                    ),
                    (
                        "/apply-template",
                        {"messages": [{"role": "user", "content": "hi"}], "reasoning_effort": bad_eff},
                    ),
                ):
                    st_bad, _, raw_bad = _http_req(int(srv_nc.bound_port), "POST", ep, body=req_body)
                    self.assertEqual(st_bad, 400, f"R5-6: {ep} with {bad_eff!r} returned {st_bad}: {raw_bad!r}")
                    err_doc = json.loads(raw_bad.decode("utf-8"))
                    err_msg = str(err_doc.get("error", {}).get("message", ""))
                    self.assertIn("reasoning_effort", err_msg, f"R5-6: {ep} error not field-specific: {err_doc}")
                    self.assertNotIn("invalid prompt image", err_msg.lower(), f"R5-6: {ep} misreported image error: {err_doc}")
        finally:
            srv_nc.shutdown()
            srv_nc.server_close()
            th_nc.join(timeout=3.0)

        # R5-5: Verify rendered prompts across ALL 5 other families (qwen4, ik2, glm default+medium+max+off, deepseek, hy4)
        # alongside NemoChonk (low, high, max) via BOTH HTTP server and cli._build_template_renderer!
        test_msgs = [{"role": "user", "content": "hello world"}]
        cli_nc_render = cli._build_template_renderer(NemoChonkDialect())
        for eff in ("low", "high", "max"):
            self.assertIn(f'"reasoning_effort": "{eff}"', cli_nc_render(test_msgs, enable_thinking=True, reasoning_effort=eff))

        other_families: List[Tuple[str, Any, List[Tuple[bool, Optional[str]]]]] = [
            ("qwen4moe", Qwen4MoEDialect(), [(True, None), (True, "high"), (False, "none")]),
            ("ik2", IK2Dialect(), [(True, None), (True, "high"), (False, "none")]),
            ("glm53", GLM53Dialect(), [(True, None), (True, "medium"), (True, "high"), (False, "none")]),
            ("ds4", DS4Dialect(), [(True, None), (True, "high"), (False, "none")]),
            ("hy4", Hy4Dialect(), [(True, None), (True, "high"), (False, "no_think")]),
        ]
        for mid, dialect_obj, cases in other_families:
            cli_r = cli._build_template_renderer(dialect_obj)
            eng_f = _CapturingEngine(tok, ["ok"])
            srv_f = http_server.create_server(
                eng_f,
                host="127.0.0.1",
                port=0,
                model_id=mid,
                tokenizer=tok,
                dialect=dialect_obj,
            )
            th_f = threading.Thread(target=srv_f.serve_forever, daemon=True)
            th_f.start()
            try:
                for en_think, eff_val in cases:
                    baseline = dialect_obj.render(list(test_msgs), add_generation_prompt=True, enable_thinking=en_think)
                    cli_out = cli_r(test_msgs, add_generation_prompt=True, enable_thinking=en_think, reasoning_effort=eff_val)
                    self.assertEqual(cli_out, baseline, f"R5-5 CLI wrapper changed prompt for {mid} think={en_think} eff={eff_val}")

                    tpl_body: Dict[str, Any] = {"messages": test_msgs, "enable_thinking": en_think}
                    if eff_val is not None:
                        tpl_body["reasoning_effort"] = eff_val
                    st_tpl, _, raw_tpl = _http_req(int(srv_f.bound_port), "POST", "/apply-template", body=tpl_body)
                    self.assertEqual(st_tpl, 200, raw_tpl.decode("utf-8", "replace"))
                    self.assertEqual(json.loads(raw_tpl.decode("utf-8"))["prompt"], baseline)

                    captured_prompts.clear()
                    chat_body: Dict[str, Any] = {
                        "model": mid,
                        "messages": test_msgs,
                        "enable_thinking": en_think,
                        "max_tokens": 8,
                    }
                    if eff_val is not None:
                        chat_body["reasoning_effort"] = eff_val
                    st_cc, _, raw_cc = _http_req(int(srv_f.bound_port), "POST", "/v1/chat/completions", body=chat_body)
                    self.assertEqual(st_cc, 200, raw_cc.decode("utf-8", "replace"))
                    self.assertEqual(captured_prompts[0], baseline)
                    if mid == "glm53" and en_think:
                        self.assertIn("Reasoning Effort: Max", baseline)
                        self.assertIn("Reasoning Effort: Max", captured_prompts[0])
            finally:
                srv_f.shutdown()
                srv_f.server_close()
                th_f.join(timeout=3.0)

        # R5-6: Keep custom renderers WITHOUT a reasoning_effort keyword working AND catch TemplateRenderError cleanly!
        def _legacy_no_effort_renderer(
            messages: Sequence[Mapping[str, Any]],
            *,
            add_generation_prompt: bool = True,
            tools: Sequence[Mapping[str, Any]] | None = None,
            enable_thinking: bool | None = None,
        ) -> str:
            _ = (add_generation_prompt, tools, enable_thinking)
            return "LEGACY:" + "|".join(str(m.get("content", "")) for m in messages)

        eng_leg = _CapturingEngine(tok, ["ok"])
        srv_leg = http_server.create_server(
            eng_leg,
            host="127.0.0.1",
            port=0,
            model_id="nemochonk",
            tokenizer=tok,
            template_renderer=_legacy_no_effort_renderer,
        )
        th_leg = threading.Thread(target=srv_leg.serve_forever, daemon=True)
        th_leg.start()
        try:
            for ep, payload in (
                ("/apply-template", {"messages": test_msgs, "reasoning_effort": "high"}),
                ("/tokenize", {"messages": test_msgs, "reasoning_effort": "high"}),
                ("/v1/chat/completions", {"model": "nemochonk", "messages": test_msgs, "reasoning_effort": "high", "max_tokens": 8}),
            ):
                st_ok, _, raw_ok = _http_req(int(srv_leg.bound_port), "POST", ep, body=payload)
                self.assertEqual(st_ok, 200, f"R5-6 custom renderer without reasoning_effort failed on {ep}: {raw_ok!r}")
        finally:
            srv_leg.shutdown()
            srv_leg.server_close()
            th_leg.join(timeout=3.0)

        def _raising_renderer(
            messages: Sequence[Mapping[str, Any]],
            *,
            add_generation_prompt: bool = True,
            tools: Sequence[Mapping[str, Any]] | None = None,
            enable_thinking: bool | None = None,
            reasoning_effort: str | None = None,
            chat_template: str | None = None,
        ) -> str:
            _ = (messages, add_generation_prompt, tools, enable_thinking, reasoning_effort, chat_template)
            raise TemplateRenderError("synthetic template effort rejection")

        eng_err = _CapturingEngine(tok, ["ok"])
        srv_err = http_server.create_server(
            eng_err,
            host="127.0.0.1",
            port=0,
            model_id="nemochonk",
            tokenizer=tok,
            template_renderer=_raising_renderer,
        )
        th_err = threading.Thread(target=srv_err.serve_forever, daemon=True)
        th_err.start()
        try:
            for ep, payload in (
                ("/apply-template", {"messages": test_msgs}),
                ("/v1/chat/completions", {"model": "nemochonk", "messages": test_msgs, "max_tokens": 8}),
            ):
                st_te, _, raw_te = _http_req(int(srv_err.bound_port), "POST", ep, body=payload)
                self.assertEqual(st_te, 400, f"R5-6 TemplateRenderError on {ep} returned {st_te}: {raw_te!r}")
                msg_te = str(json.loads(raw_te.decode("utf-8")).get("error", {}).get("message", ""))
                self.assertIn("synthetic template effort rejection", msg_te)
                self.assertNotIn("invalid prompt image", msg_te.lower())
        finally:
            srv_err.shutdown()
            srv_err.server_close()
            th_err.join(timeout=3.0)

    def test_l5_export_release_catalogue_command_specific_cli_flags_and_pure_json(self) -> None:
        doc1 = export_release_catalogue.build_release_catalogue_export(REPO_ROOT)
        doc2 = export_release_catalogue.build_release_catalogue_export(REPO_ROOT)
        self.assertEqual(
            export_release_catalogue.render_release_catalogue_json(doc1),
            export_release_catalogue.render_release_catalogue_json(doc2),
        )
        serve_flags = doc1["cli_flags"]["serve"]
        launch_flags = doc1["cli_flags"]["launch"]
        self.assertEqual(serve_flags, sorted(set(serve_flags)))
        self.assertEqual(launch_flags, sorted(set(launch_flags)))
        # L5 (R3): Single shared serve-compatible native option source of truth; generation-only switches excluded!
        self.assertTrue(cli.NATIVE_SERVE_COMPATIBLE_OPTIONS.isdisjoint(cli.NATIVE_GENERATION_ONLY_OPTIONS))
        self.assertTrue(cli.NATIVE_SERVE_COMPATIBLE_OPTIONS.isdisjoint(cli.NATIVE_NON_SERVE_ONLY_OPTIONS))
        long_native_serve = {f for f in cli.NATIVE_SERVE_COMPATIBLE_OPTIONS if f.startswith("--")}
        self.assertTrue(long_native_serve.issubset(set(serve_flags)))
        for excluded in (
            "--temperature",
            "--top-k",
            "--top-p",
            "--min-p",
            "--seed",
            "--greedy",
            "--no-stop",
            "--print-text",
            "--n-predict",
            "-n",
            "--bench-lane",
            "--from",
            "--model-bytes",
            "--inspect",
            "--plan",
            "--rollback",
        ):
            self.assertNotIn(excluded, serve_flags, f"{excluded} must NOT appear in cli_flags.serve")
            self.assertNotIn(excluded, cli.NATIVE_SERVE_COMPATIBLE_OPTIONS)
        for expected in ("--mcp-config", "--port", "--host", "--model", "--model-path", "--max-context", "--lazy-load"):
            self.assertIn(expected, serve_flags)
        for expected_l in ("--lang", "--mcp-config", "--from", "--headless", "--dry-run", "--data-dir"):
            self.assertIn(expected_l, launch_flags)
        self.assertNotIn("--bench-lane", launch_flags)

        # CLI stdout is pure JSON, errors go to stderr!
        out_s, err_s = io.StringIO(), io.StringIO()
        with redirect_stdout(out_s), redirect_stderr(err_s):
            rc = export_release_catalogue.main(["--root", str(REPO_ROOT)])
        self.assertEqual(rc, 0)
        self.assertEqual(err_s.getvalue(), "")
        parsed = json.loads(out_s.getvalue())
        nc_exp = next(m for m in parsed["models"] if m["id"] == "nemochonk")
        for q in nc_exp["quants"]:
            self.assertAlmostEqual(q["vision_gb"], 3.3, places=2)

    def _build_r7_test_bundles(
        self,
        root: Path,
        *,
        version: str = "2.0.0",
        signing_keypair: Optional[Tuple[bytes, bytes]] = None,
        enforce_version_consistency: bool = True,
        pack_id: str = "cuda13",
    ) -> Dict[str, Any]:
        """Helper building signed modular and built-in test bundles for Round 7/8/9 regression suites."""
        root.mkdir(parents=True, exist_ok=True)
        if signing_keypair is not None:
            seed, pub = signing_keypair
        else:
            seed, pub = crypto.generate_ed25519_keypair(force_pure_python=True)
        plat = ri.current_platform_id()
        ext = ".dll" if os.name == "nt" else ".so"
        bin_hdr = (
            (b"MZ" + b"\x00" * 58 + b"\x40\x00\x00\x00PE\x00\x00\x64\x86" + b"\x00" * 32)
            if os.name == "nt"
            else (b"\x7fELF\x02\x01\x01\x00" + b"\x00" * 56)
        )
        tag_sfx = f"{version}_{pack_id}"
        eng = root / ("maya-core.exe" if os.name == "nt" else "maya-core")
        eng.write_bytes(bin_hdr + f"core-r7-{tag_sfx}".encode("ascii"))
        eng.chmod(0o755)
        pack_cuda = root / f"maya-backend-{pack_id}{ext}"
        pack_cuda.write_bytes(bin_hdr + f"{pack_id}-r7-{version}".encode("ascii"))
        mods_map: Dict[str, Path] = {
            mid: _make_generated_module_dir(
                root / f"mods6_{tag_sfx}",
                mid,
                build_id=f"{version}-r7",
                lib_bytes=bin_hdr + f"mod-{mid}-{version}".encode("ascii"),
            )
            for mid in ri.IN_SCOPE_MODELS
        }

        st_mod = root / f"stage_mod_{tag_sfx}"
        st_bi = root / f"stage_bi_{tag_sfx}"
        good_ver = subprocess.CompletedProcess([str(eng), "--version"], 0, f"maya-core {version}\n", "")
        custom_app_dir: Optional[Path] = None
        if version != "2.0.0":
            custom_app_dir = root / f"app_whl_{tag_sfx}"
            _build_minimal_wheel(custom_app_dir / f"maya_engine-{version}-py3-none-any.whl", version=version)
        vc_ctx = (
            mock.patch(
                "tools.check_version_consistency.check_version_consistency",
                return_value={"passed": True, "release_approved": True, "version": version, "findings": []},
            )
            if version != "2.0.0"
            else mock.patch("tools.check_version_consistency.subprocess.run", return_value=good_ver)
        )
        with (
            mock.patch.dict(repo_identity.PINNED_RELEASE_PUBLIC_KEYS, {"maya-v2-release-2026": pub.hex()}, clear=False),
            vc_ctx,
        ):
            maya_core_release_pack.stage_production_release(
                out_dir=st_mod,
                engine_bin=eng,
                version=version,
                platform_id=plat,
                base_url=f"https://github.com/mw00/MayaEngine/releases/download/v{version}",
                signing_seed=seed,
                packs={pack_id: pack_cuda},
                modules=mods_map,
                app_dir=custom_app_dir,
                core_build_mode=ri.CORE_BUILD_MODE_MODULAR,
                models_dir=REPO_ROOT / "models",
                repo_root=REPO_ROOT,
                ed25519_backend="pure",
                enforce_version_consistency=True,
            )
            maya_core_release_pack.stage_production_release(
                out_dir=st_bi,
                engine_bin=eng,
                version=version,
                platform_id=plat,
                base_url=f"https://github.com/mw00/MayaEngine/releases/download/v{version}",
                signing_seed=seed,
                packs={pack_id: pack_cuda},
                modules={},
                app_dir=custom_app_dir,
                core_build_mode=ri.CORE_BUILD_MODE_BUILTIN,
                builtin_models=ri.IN_SCOPE_MODELS,
                models_dir=REPO_ROOT / "models",
                repo_root=REPO_ROOT,
                ed25519_backend="pure",
                enforce_version_consistency=True,
            )
        gen_mod = maya_core_release_pack.resolve_stage_generation_dir(st_mod)
        idx_mod = json.loads((gen_mod / "index.json").read_text(encoding="utf-8"))
        gen_bi = maya_core_release_pack.resolve_stage_generation_dir(st_bi)
        idx_bi = json.loads((gen_bi / "index.json").read_text(encoding="utf-8"))
        prep = inst_mgr.InstallManager(
            root / f"prep_{tag_sfx}",
            public_key=pub,
            production=True,
            allow_loopback_urls=True,
            require_repo_discovery=False,
        )
        bundle_mod = prep.create_bundle(
            root / f"bundle_mod_{tag_sfx}.zip",
            idx_mod,
            gen_mod,
            core_versions=[version],
            pack_versions={pack_id: [version]},
            module_versions={m: [version] for m in ri.IN_SCOPE_MODELS},
        )
        bundle_bi = prep.create_bundle(
            root / f"bundle_bi_{tag_sfx}.zip",
            idx_bi,
            gen_bi,
            core_versions=[version],
            pack_versions={pack_id: [version]},
            module_versions={},
        )
        return {
            "seed": seed,
            "pub": pub,
            "plat": plat,
            "gen_mod": gen_mod,
            "idx_mod": idx_mod,
            "bundle_mod": bundle_mod,
            "gen_bi": gen_bi,
            "idx_bi": idx_bi,
            "bundle_bi": bundle_bi,
        }

    def test_r7_m1_plain_setup_wizard_pins_and_l4_paths_headless_canonicalisation(self) -> None:
        """M1 [P0] + L4 [P2]: Plain `maya setup` forwards all 6 explicit --module pins, --pack, and
        --core-version into the wizard; preserves platform-default MayaPaths; applies ONE source policy
        for Tk and headless setup; and canonicalises aliases/case while rejecting unknown explicit choices."""
        with tempfile.TemporaryDirectory(prefix="maya-r7-m1-l4-") as td:
            root = Path(td)
            b = self._build_r7_test_bundles(root, version="2.0.0")
            seed, pub, plat = b["seed"], b["pub"], b["plat"]
            qwen_dir = root / "weights_qwen"
            _make_gguf(qwen_dir / "Qwen4-35B-A3B-UD-IQ4_XS.gguf", arch="qwen4exp", name="Qwen4")
            nc_dir = root / "weights_nc"
            nc_xs = _make_gguf(nc_dir / "Mistral-5-Nano-Maya-XS-IQ2_XXS.gguf", arch="nemochonk", name="NemoChonk")
            nc_l = _make_gguf(nc_dir / "Mistral-5-Nano-Maya-L.gguf", arch="nemochonk", name="NemoChonk")

            def _snap_paths(ps: maya_paths.MayaPaths) -> Dict[str, Optional[bytes]]:
                out: Dict[str, Optional[bytes]] = {}
                for lbl, fp in (
                    ("active", ps.active_release_file),
                    ("library", ps.library_file),
                    ("selection", ps.config_dir / "selected_model.json"),
                ):
                    out[lbl] = fp.read_bytes() if fp.is_file() else None
                if ps.managed_configs_dir.is_dir():
                    for cf in sorted(ps.managed_configs_dir.glob("*.json")):
                        out[f"cfg:{cf.name}"] = cf.read_bytes()
                return out

            # --- 1) M1 [P0]: Plain `maya setup` with 6 explicit --module pins (1 mismatched version),
            #        --pack, and --core-version reaches the graphical wizard and fails closed without
            #        modifying active pointer, library, selection, or managed configs! ---
            dd_m1 = root / "data_m1_plain"
            ps_m1 = maya_paths.resolve_paths(data_dir=dd_m1)
            mgr_m1 = inst_mgr.InstallManager(
                dd_m1,
                public_key=pub,
                production=True,
                allow_loopback_urls=True,
                require_repo_discovery=False,
            )
            with mock.patch.dict(repo_identity.PINNED_RELEASE_PUBLIC_KEYS, {"maya-v2-release-2026": pub.hex()}, clear=False):
                mgr_m1.install_from_bundle(b["bundle_mod"], probe_binary=False)
            snap_m1_before = _snap_paths(ps_m1)
            self.assertIsNotNone(snap_m1_before["active"])

            pf_ok = bootstrap.SystemPreflight(
                platform_id=plat,
                os_name="Linux",
                arch="x86_64",
                cpu_count=8,
                ram_gb=64.0,
                free_disk_gb=200.0,
                data_dir=dd_m1,
                writable=True,
                vram_gb=24.0,
                vram_detected=True,
            )
            fake_disk = types.SimpleNamespace(total=200 * (1024 ** 3), used=10 * (1024 ** 3), free=190 * (1024 ** 3))
            m1_results: List[bootstrap.BootstrapResult] = []

            def _sim_wizard_pick_bundle(target_bundle: Path):
                def _run_wiz(b_opts: bootstrap.BootstrapOptions, **kw: Any) -> bootstrap.BootstrapResult:
                    wiz = gui.MayaSetupWizard(b_opts, paths=b_opts.paths)
                    st = wiz.init_wizard_state(pf_ok)
                    st["mode"] = "offline"
                    st["bundle_path"] = str(target_bundle)
                    wiz.set_model_dir(st, qwen_dir, pf_ok)
                    res = wiz.submit_wizard(st, pf_ok)
                    m1_results.append(res)
                    return res

                return _run_wiz

            bad_pin_argv = [
                "setup",
                "--data-dir", str(dd_m1),
                "--core-version", "2.0.0",
                "--pack", "cuda13",
                "--module", "qwen4moe@2.0.0",
                "--module", "ik2@2.0.0",
                "--module", "nemochonk@2.0.0",
                "--module", "glm53@2.0.0",
                "--module", "ds4@2.0.0",
                "--module", "hy4@9.9.9",
                "--allow-loopback",
                "--no-probe",
            ]
            with (
                mock.patch.dict(repo_identity.PINNED_RELEASE_PUBLIC_KEYS, {"maya-v2-release-2026": pub.hex()}, clear=False),
                mock.patch.object(bootstrap, "_detect_ram_gb", return_value=64.0),
                mock.patch.object(bootstrap, "_detect_vram_gb", return_value=24.0),
                mock.patch("shutil.disk_usage", return_value=fake_disk),
                mock.patch.object(launch, "run_wizard", side_effect=_sim_wizard_pick_bundle(b["bundle_mod"])),
            ):
                rc_bad_pin = cli.main(bad_pin_argv)
            self.assertEqual(rc_bad_pin, 1, "M1: mismatched 6-module pin via plain setup must fail closed")
            self.assertEqual(len(m1_results), 1)
            self.assertFalse(m1_results[0].ok)
            self.assertIn("9.9.9", m1_results[0].error)
            self.assertEqual(_snap_paths(ps_m1), snap_m1_before, "M1: refused wizard run must preserve all 4 state surfaces")

            # Built-in-only target selected in wizard MUST ALSO be refused when explicit external modules were requested!
            good_pin_argv = [
                "setup",
                "--data-dir", str(dd_m1),
                "--core-version", "2.0.0",
                "--pack", "cuda13",
                "--module", "qwen4moe@2.0.0",
                "--module", "ik2@2.0.0",
                "--module", "nemochonk@2.0.0",
                "--module", "glm53@2.0.0",
                "--module", "ds4@2.0.0",
                "--module", "hy4@2.0.0",
                "--allow-loopback",
                "--no-probe",
            ]
            with (
                mock.patch.dict(repo_identity.PINNED_RELEASE_PUBLIC_KEYS, {"maya-v2-release-2026": pub.hex()}, clear=False),
                mock.patch.object(bootstrap, "_detect_ram_gb", return_value=64.0),
                mock.patch.object(bootstrap, "_detect_vram_gb", return_value=24.0),
                mock.patch("shutil.disk_usage", return_value=fake_disk),
                mock.patch.object(launch, "run_wizard", side_effect=_sim_wizard_pick_bundle(b["bundle_bi"])),
            ):
                rc_bi_refused = cli.main(good_pin_argv)
            self.assertEqual(rc_bi_refused, 1, "M1: built-in-only bundle cannot satisfy explicit external module pins")
            self.assertEqual(_snap_paths(ps_m1), snap_m1_before)

            # Matching modular bundle selected in wizard SUCCEEDS cleanly!
            with (
                mock.patch.dict(repo_identity.PINNED_RELEASE_PUBLIC_KEYS, {"maya-v2-release-2026": pub.hex()}, clear=False),
                mock.patch.object(bootstrap, "_detect_ram_gb", return_value=64.0),
                mock.patch.object(bootstrap, "_detect_vram_gb", return_value=24.0),
                mock.patch("shutil.disk_usage", return_value=fake_disk),
                mock.patch.object(launch, "run_wizard", side_effect=_sim_wizard_pick_bundle(b["bundle_mod"])),
            ):
                rc_mod_ok = cli.main(good_pin_argv)
            self.assertEqual(rc_mod_ok, 0, f"M1: matching 6-module pin via plain setup failed: {m1_results[-1].error}")

            # --- 2) L4 [P2]: Ordinary platform paths (separate data_dir vs config_dir) AND real headless
            #        plain setup through real run_wizard(..., headless=True) with unified source policy! ---
            class _L4OnlineHandler(BaseHTTPRequestHandler):
                def log_message(self, fmt: str, *args: Any) -> None:
                    pass

                def do_GET(self) -> None:  # noqa: N802
                    rel = self.path.lstrip("/")
                    fp = b["gen_bi"] / rel
                    if not fp.is_file():
                        self.send_response(404)
                        self.end_headers()
                        return
                    if rel == "index.json":
                        raw_txt = fp.read_text(encoding="utf-8")
                        doc = json.loads(
                            raw_txt.replace(
                                "https://github.com/mw00/MayaEngine/releases/download/v2.0.0",
                                f"http://127.0.0.1:{l4_port}",
                            )
                        )
                        doc.pop("signature", None)
                        signed = crypto.sign_index(doc, seed, key_id="maya-v2-release-2026", force_pure_python=True)
                        data = json.dumps(signed, indent=2, sort_keys=True).encode("utf-8")
                    else:
                        data = fp.read_bytes()
                    self.send_response(200)
                    self.send_header("Content-Length", str(len(data)))
                    self.end_headers()
                    self.wfile.write(data)

            httpd = ThreadingHTTPServer(("127.0.0.1", 0), _L4OnlineHandler)
            l4_port = httpd.server_address[1]
            ht = threading.Thread(target=httpd.serve_forever, daemon=True)
            ht.start()
            try:
                # (a) Ordinary platform paths (NO --data-dir): config_dir stays distinct from data_dir!
                plat_env = dict(os.environ)
                for k in ("MAYA_DATA_DIR", "MAYA_CONFIG_DIR", "MAYA_CACHE_DIR", "MAYA_LOG_DIR", "MAYA_MODELS_DIR"):
                    plat_env.pop(k, None)
                if os.name == "nt":
                    plat_env["LOCALAPPDATA"] = str(root / "win_local")
                    plat_env["APPDATA"] = str(root / "win_roaming")
                else:
                    plat_env["XDG_DATA_HOME"] = str(root / "xdg_data")
                    plat_env["XDG_CONFIG_HOME"] = str(root / "xdg_config")
                    plat_env["XDG_CACHE_HOME"] = str(root / "xdg_cache")
                    plat_env["XDG_STATE_HOME"] = str(root / "xdg_state")
                ord_paths = maya_paths.resolve_paths(env=plat_env)
                self.assertNotEqual(ord_paths.config_dir, ord_paths.data_dir / "config")
                ord_paths.ensure_dirs()
                ord_cfg = ord_paths.managed_configs_dir / "nemochonk.json"
                ord_cfg.write_text(
                    json.dumps({
                        "schema": 1,
                        "model_id": "nemochonk",
                        "display_name": "NemoChonk",
                        "model_path": str(nc_xs),
                        "backend": "cpu",
                        "quant": "Maya-XS",
                        "settings": {"ctx_max": 32768},
                    }),
                    encoding="utf-8",
                )
                if os.name != "nt":
                    os.chmod(ord_cfg, 0o600)

                seen_ord_paths: List[maya_paths.MayaPaths] = []
                real_run_wiz = gui.run_wizard

                def _spy_run_wizard(b_opts: bootstrap.BootstrapOptions, **kw: Any) -> bootstrap.BootstrapResult:
                    if b_opts.paths is not None:
                        seen_ord_paths.append(b_opts.paths)
                    return real_run_wiz(b_opts, **kw)

                # Pass through REAL cli.main(["setup", ...]) -> launch.main(["wizard", ...]) -> REAL gui.run_wizard!
                with (
                    mock.patch.dict(os.environ, plat_env, clear=True),
                    mock.patch.dict(repo_identity.PINNED_RELEASE_PUBLIC_KEYS, {"maya-v2-release-2026": pub.hex()}, clear=False),
                    mock.patch.object(bootstrap, "_detect_ram_gb", return_value=64.0),
                    mock.patch.object(bootstrap, "_detect_vram_gb", return_value=0.0),
                    mock.patch("shutil.disk_usage", return_value=fake_disk),
                    mock.patch.object(
                        bootstrap.BootstrapRunner,
                        "discover_official_index_url",
                        return_value=f"http://127.0.0.1:{l4_port}/index.json",
                    ),
                    mock.patch.object(launch, "run_wizard", side_effect=_spy_run_wizard),
                    mock.patch.object(repo_identity, "guard_isolated_dev_root", return_value=None),
                    mock.patch.object(launch, "guard_isolated_dev_root", return_value=None),
                ):
                    # Saved CPU WITHOUT consent -> fails with A17 CPU opt-in error (NOT "No installation source"!)
                    err_noc = io.StringIO()
                    with redirect_stderr(err_noc):
                        rc_ord_noc = cli.main([
                            "setup", "--model", "nemochonk", "--headless",
                            "--allow-loopback", "--no-probe",
                        ], env=plat_env)
                    self.assertEqual(rc_ord_noc, 1)
                    self.assertIn("cpu", err_noc.getvalue().lower())
                    self.assertNotIn("no installation source", err_noc.getvalue().lower())
                    self.assertEqual(seen_ord_paths[-1].config_dir, ord_paths.config_dir)

                    # Saved CPU WITH --cpu consent -> SUCCEEDS using ordinary platform config_dir!
                    rc_ord_cpu = cli.main([
                        "setup", "--model", "nemochonk", "--cpu", "--headless",
                        "--allow-loopback", "--no-probe",
                    ], env=plat_env)
                    self.assertEqual(rc_ord_cpu, 0, "L4: plain headless setup with --cpu must succeed on platform paths")
                    self.assertEqual(seen_ord_paths[-1].config_dir, ord_paths.config_dir)
                    self.assertTrue((ord_paths.config_dir / "selected_model.json").is_file())
                    self.assertFalse((ord_paths.data_dir / "config" / "selected_model.json").exists())

                    # Explicit GPU override (--backend cuda) on isolated root -> SUCCEEDS through real headless wizard!
                    dd_iso = root / "data_l4_iso"
                    ps_iso = maya_paths.resolve_paths(data_dir=dd_iso)
                    ps_iso.ensure_dirs()
                    iso_cfg = ps_iso.managed_configs_dir / "nemochonk.json"
                    iso_cfg.write_text(
                        json.dumps({
                            "schema": 1,
                            "model_id": "nemochonk",
                            "display_name": "NemoChonk",
                            "model_path": str(nc_xs),
                            "backend": "cpu",
                            "quant": "Maya-XS",
                            "settings": {"ctx_max": 32768},
                        }),
                        encoding="utf-8",
                    )
                    if os.name != "nt":
                        os.chmod(iso_cfg, 0o600)
                    rc_iso_gpu = cli.main([
                        "setup", "--model", "nemochonk", "--backend", "cuda", "--headless",
                        "--data-dir", str(dd_iso), "--allow-loopback", "--no-probe",
                    ])
                    self.assertEqual(rc_iso_gpu, 0, "L4: plain headless setup with --backend cuda must succeed")
                    iso_after = json.loads(iso_cfg.read_text(encoding="utf-8"))
                    self.assertEqual(iso_after["backend"], "cuda")
                    self.assertEqual(iso_after["gpus"], [0])
            finally:
                httpd.shutdown()
                httpd.server_close()
                ht.join(timeout=3.0)

            # --- 3) L4 gap 3: Canonicalise model aliases & quant case once; reject unknown explicit values! ---
            dd_canon = root / "data_l4_canon"
            ps_canon = maya_paths.resolve_paths(data_dir=dd_canon)
            ps_canon.ensure_dirs()
            (ps_canon.managed_configs_dir / "nemochonk.json").write_text(
                json.dumps({
                    "schema": 1,
                    "model_id": "nemochonk",
                    "display_name": "NemoChonk",
                    "model_path": str(nc_l),
                    "backend": "cuda",
                    "gpus": [0],
                    "quant": "Maya-L",
                    "settings": {"ctx_max": 65536},
                }),
                encoding="utf-8",
            )
            wiz_alias = gui.MayaSetupWizard(
                bootstrap.BootstrapOptions(
                    data_dir=dd_canon,
                    paths=ps_canon,
                    from_bundle=b["bundle_bi"],
                    model_id="mistral-5-nano",
                    quant_id="maya-l",
                    backend="cuda",
                ),
                paths=ps_canon,
            )
            st_alias = wiz_alias.init_wizard_state(pf_ok)
            self.assertEqual(st_alias["selected_model_id"], "nemochonk")
            self.assertEqual(st_alias["selected_quant_id"], "Maya-L")
            self.assertTrue(st_alias["quant_overridden"])
            self.assertEqual(st_alias["explicit_quant_id"], "Maya-L")
            sub_alias = wiz_alias.build_submit_options(st_alias)
            self.assertEqual(sub_alias.model_id, "nemochonk")
            self.assertEqual(sub_alias.quant_id, "Maya-L")

            # Lowercase quant override over saved Maya-S stays explicit (does NOT drop quant_overridden)!
            wiz_case = gui.MayaSetupWizard(
                bootstrap.BootstrapOptions(
                    data_dir=dd_canon,
                    paths=ps_canon,
                    from_bundle=b["bundle_bi"],
                    model_id="nc",
                    quant_id="maya-s",
                    backend="cuda",
                ),
                paths=ps_canon,
            )
            st_case = wiz_case.init_wizard_state(pf_ok)
            self.assertEqual(st_case["selected_model_id"], "nemochonk")
            self.assertEqual(st_case["selected_quant_id"], "Maya-S")
            self.assertTrue(st_case["quant_overridden"])
            self.assertEqual(wiz_case.build_submit_options(st_case).quant_id, "Maya-S")

            # Unknown explicit model or quant raises clear error instead of silent fallback!
            res_unk_m = gui.run_wizard(
                bootstrap.BootstrapOptions(data_dir=dd_canon, paths=ps_canon, model_id="nonexistent-model-xyz"),
                headless=True,
            )
            self.assertFalse(res_unk_m.ok)
            self.assertEqual(res_unk_m.mode, "catalog")
            self.assertIn("nonexistent-model-xyz", res_unk_m.error)

            res_unk_q = gui.run_wizard(
                bootstrap.BootstrapOptions(data_dir=dd_canon, paths=ps_canon, model_id="nemochonk", quant_id="Maya-Bogus"),
                headless=True,
            )
            self.assertFalse(res_unk_q.ok)
            self.assertEqual(res_unk_q.mode, "catalog")
            self.assertIn("Maya-Bogus", res_unk_q.error)
            with self.assertRaises(ValueError):
                gui.MayaSetupWizard(
                    bootstrap.BootstrapOptions(data_dir=dd_canon, paths=ps_canon, model_id="nemochonk", quant_id="Maya-Bogus"),
                    paths=ps_canon,
                ).init_wizard_state(pf_ok)

    def test_r7_r52_hy4_split_pair_and_r62_r63_catalog_revisions_and_replacement(self) -> None:
        """R5-2 [P1] + R6-2 [P1] + R6-3 [P1]:
        - Two-part Hy4.1 + Engram layout works with AND without --model across offline, online, and local reuse
          (while still rejecting duplicates, 2:1 ambiguity, and non-Hy4 prefix mismatches).
        - R6-3: Catalogue approved revisions for NemoChonk Maya-XS apply identically whether family is explicit or inferred,
          while preserving explicit manifest overrides.
        - R6-2: Neutral-folder replacement after an explicit XS import retains exact library_id and does NOT inherit
          the previous folder's revision list on reload/launch."""
        with tempfile.TemporaryDirectory(prefix="maya-r7-r52-r62-r63-") as td:
            root = Path(td)
            b = self._build_r7_test_bundles(root, version="2.0.0")
            seed, pub = b["seed"], b["pub"]

            # --- 1) R5-2: Supported 2-part Hy4.1 + Engram layout with AND without --model across all 3 flows ---
            hy_dir = root / "neutral_hy4_weights"
            hy_part1 = _make_gguf(hy_dir / "Hy4.1-Flash-Maya-S-00001-of-00002.gguf", arch="hunyuan", name="Hy4.1-Flash")
            hy_eng2 = _make_gguf(hy_dir / "Hy4.1-Flash-engram-00002-of-00002.gguf", arch="hunyuan", name="Hy4.1-Flash")

            class _R7OnlineHandler(BaseHTTPRequestHandler):
                def log_message(self, fmt: str, *args: Any) -> None:
                    pass

                def do_GET(self) -> None:  # noqa: N802
                    rel = self.path.lstrip("/")
                    fp = b["gen_bi"] / rel
                    if not fp.is_file():
                        self.send_response(404)
                        self.end_headers()
                        return
                    if rel == "index.json":
                        raw_txt = fp.read_text(encoding="utf-8")
                        doc = json.loads(
                            raw_txt.replace(
                                "https://github.com/mw00/MayaEngine/releases/download/v2.0.0",
                                f"http://127.0.0.1:{hy_port}",
                            )
                        )
                        doc.pop("signature", None)
                        signed = crypto.sign_index(doc, seed, key_id="maya-v2-release-2026", force_pure_python=True)
                        data = json.dumps(signed, indent=2, sort_keys=True).encode("utf-8")
                    else:
                        data = fp.read_bytes()
                    self.send_response(200)
                    self.send_header("Content-Length", str(len(data)))
                    self.end_headers()
                    self.wfile.write(data)

            httpd = ThreadingHTTPServer(("127.0.0.1", 0), _R7OnlineHandler)
            hy_port = httpd.server_address[1]
            ht = threading.Thread(target=httpd.serve_forever, daemon=True)
            ht.start()
            try:
                with mock.patch.dict(repo_identity.PINNED_RELEASE_PUBLIC_KEYS, {"maya-v2-release-2026": pub.hex()}, clear=False):
                    for mode_tag in ("offline", "online", "local"):
                        for mid_arg in (None, "hy4"):
                            dd_hy = root / f"dd_hy_{mode_tag}_{mid_arg or 'omit'}"
                            ps_hy = maya_paths.resolve_paths(data_dir=dd_hy)
                            if mode_tag == "local":
                                mgr_pre = inst_mgr.InstallManager(
                                    dd_hy, public_key=pub, production=True, allow_loopback_urls=True, require_repo_discovery=False
                                )
                                mgr_pre.install_from_bundle(b["bundle_bi"], probe_binary=False)
                            res_hy = bootstrap.run_headless_bootstrap(
                                bootstrap.BootstrapOptions(
                                    data_dir=dd_hy,
                                    paths=ps_hy,
                                    from_bundle=(b["bundle_bi"] if mode_tag == "offline" else None),
                                    index_url=(f"http://127.0.0.1:{hy_port}/index.json" if mode_tag == "online" else None),
                                    model_id=mid_arg,
                                    model_dir=hy_dir,
                                    public_key=pub,
                                    production=True,
                                    allow_loopback_urls=True,
                                    probe_binary=False,
                                )
                            )
                            self.assertTrue(res_hy.ok, f"R5-2 Hy4.1 pair failed ({mode_tag}, model={mid_arg}): {res_hy.error}")
                            self.assertEqual(res_hy.selected_model_id, "hy4")
                            self.assertEqual(res_hy.managed_config_path.name, "hy4.json")
                            cfg_hy = json.loads(res_hy.managed_config_path.read_text(encoding="utf-8"))
                            self.assertEqual(
                                {Path(p).resolve() for p in cfg_hy["shards"]},
                                {hy_part1.resolve(), hy_eng2.resolve()},
                            )
                            _, rel_doc, rel_st = launch._load_saved_model_selection(ps_hy)
                            self.assertEqual(rel_st, "ok", f"R5-2 Hy4.1 reload failed ({mode_tag}, model={mid_arg})")
                            self.assertEqual(rel_doc["model_id"], "hy4")

                    # Negative checks still enforced when --model is omitted:
                    # (a) Non-Hy4 family with Hy4-named pair MUST fail (pairing NOT enabled for non-Hy4!)
                    bad_nonhy = root / "bad_nonhy_pair"
                    _make_gguf(bad_nonhy / "Hy4.1-Flash-Maya-S-00001-of-00002.gguf", arch="qwen4exp", name="Qwen4")
                    _make_gguf(bad_nonhy / "Hy4.1-Flash-engram-00002-of-00002.gguf", arch="qwen4exp", name="Qwen4")
                    res_bad_nonhy = bootstrap.run_headless_bootstrap(
                        bootstrap.BootstrapOptions(
                            data_dir=root / "dd_bad_nonhy",
                            from_bundle=b["bundle_bi"],
                            model_id=None,
                            model_dir=bad_nonhy,
                            public_key=pub,
                            production=True,
                            allow_loopback_urls=True,
                            probe_binary=False,
                        )
                    )
                    self.assertFalse(res_bad_nonhy.ok, "R5-2: non-Hy4 weights must not enable Hy4.1 Engram pairing")

                    # (b) Ambiguous 2:1 Hy4 mains + 1 Engram MUST still fail with omitted --model!
                    bad_2to1 = root / "bad_hy4_2to1"
                    _make_gguf(bad_2to1 / "Hy4.1-Flash-Maya-S-00001-of-00002.gguf", arch="hunyuan", name="Hy4.1-Flash")
                    _make_gguf(bad_2to1 / "Hy4.1-Flash-Maya-M-00001-of-00002.gguf", arch="hunyuan", name="Hy4.1-Flash")
                    _make_gguf(bad_2to1 / "Hy4.1-Flash-engram-00002-of-00002.gguf", arch="hunyuan", name="Hy4.1-Flash")
                    res_bad_2to1 = bootstrap.run_headless_bootstrap(
                        bootstrap.BootstrapOptions(
                            data_dir=root / "dd_bad_2to1",
                            from_bundle=b["bundle_bi"],
                            model_id=None,
                            model_dir=bad_2to1,
                            public_key=pub,
                            production=True,
                            allow_loopback_urls=True,
                            probe_binary=False,
                        )
                    )
                    self.assertFalse(res_bad_2to1.ok, "R5-2: 2:1 ambiguous Hy4.1 mains must still fail")
            finally:
                httpd.shutdown()
                httpd.server_close()
                ht.join(timeout=3.0)

            # --- 2) R6-3: Catalogue revision checks apply identically for explicit AND inferred NemoChonk Maya-XS! ---
            xs_dir = root / "neutral_xs_folder"
            xs_file = _make_gguf(xs_dir / "Mistral-5-Nano-Maya-XS-IQ2_XXS.gguf", arch="nemochonk", name="NemoChonk")
            xs_actual_sha = crypto.sha256_file(xs_file)

            with mock.patch.dict(repo_identity.PINNED_RELEASE_PUBLIC_KEYS, {"maya-v2-release-2026": pub.hex()}, clear=False):
                # (a) Against real catalogue digest (mismatching synthetic bytes), BOTH explicit and inferred MUST reject!
                for mid_arg, q_arg in (("nemochonk", "Maya-XS"), (None, "Maya-XS"), (None, None)):
                    res_rej = bootstrap.run_headless_bootstrap(
                        bootstrap.BootstrapOptions(
                            data_dir=root / f"dd_r63_rej_{mid_arg or 'omit'}_{q_arg or 'omit'}",
                            from_bundle=b["bundle_bi"],
                            model_id=mid_arg,
                            quant_id=q_arg,
                            model_dir=xs_dir,
                            public_key=pub,
                            production=True,
                            allow_loopback_urls=True,
                            probe_binary=False,
                        )
                    )
                    self.assertFalse(res_rej.ok, f"R6-3: unverified XS digest must fail (model={mid_arg}, quant={q_arg})")
                    self.assertIn("approved shard verification failed", res_rej.error.lower())

                # (b) With matching catalogue digest, explicit AND inferred MUST succeed with identical saved revisions!
                nc_entry = catalog.CATALOG_BY_ID["nemochonk"]
                patched_quants = tuple(
                    catalog.QuantOption(
                        **{
                            **q.__dict__,
                            "approved_shard_digests": (
                                {"Mistral-5-Nano-Maya-XS-IQ2_XXS.gguf": (xs_actual_sha,)}
                                if q.quant_id == "Maya-XS"
                                else dict(q.approved_shard_digests)
                            ),
                        }
                    )
                    for q in nc_entry.quants
                )
                patched_nc = catalog.ModelCatalogEntry(**{**nc_entry.__dict__, "quants": patched_quants})
                with mock.patch.dict(catalog.CATALOG_BY_ID, {"nemochonk": patched_nc}, clear=False):
                    dd_exp = root / "dd_r63_exp"
                    dd_inf = root / "dd_r63_inf"
                    res_exp = bootstrap.run_headless_bootstrap(
                        bootstrap.BootstrapOptions(
                            data_dir=dd_exp,
                            from_bundle=b["bundle_bi"],
                            model_id="nemochonk",
                            quant_id="Maya-XS",
                            model_dir=xs_dir,
                            public_key=pub,
                            production=True,
                            allow_loopback_urls=True,
                            probe_binary=False,
                        )
                    )
                    res_inf = bootstrap.run_headless_bootstrap(
                        bootstrap.BootstrapOptions(
                            data_dir=dd_inf,
                            from_bundle=b["bundle_bi"],
                            model_id=None,
                            quant_id="Maya-XS",
                            model_dir=xs_dir,
                            public_key=pub,
                            production=True,
                            allow_loopback_urls=True,
                            probe_binary=False,
                        )
                    )
                    self.assertTrue(res_exp.ok, res_exp.error)
                    self.assertTrue(res_inf.ok, res_inf.error)
                    cfg_exp = json.loads(res_exp.managed_config_path.read_text(encoding="utf-8"))
                    cfg_inf = json.loads(res_inf.managed_config_path.read_text(encoding="utf-8"))
                    expected_rev_map = {"Mistral-5-Nano-Maya-XS-IQ2_XXS.gguf": xs_actual_sha}
                    self.assertEqual(cfg_exp.get("verified_revisions"), expected_rev_map)
                    self.assertEqual(cfg_inf.get("verified_revisions"), expected_rev_map)
                    lib_exp = json.loads(maya_paths.resolve_paths(data_dir=dd_exp).library_file.read_text(encoding="utf-8"))
                    lib_inf = json.loads(maya_paths.resolve_paths(data_dir=dd_inf).library_file.read_text(encoding="utf-8"))
                    self.assertEqual(lib_exp["models"]["nemochonk"].get("verified_revisions"), expected_rev_map)
                    self.assertEqual(lib_inf["models"]["neutral_xs_folder"].get("verified_revisions"), expected_rev_map)

                    # (c) Intentional explicit approved_revisions override is preserved intact!
                    dd_ovr = root / "dd_r63_ovr"
                    res_ovr = bootstrap.run_headless_bootstrap(
                        bootstrap.BootstrapOptions(
                            data_dir=dd_ovr,
                            from_bundle=b["bundle_bi"],
                            model_id=None,
                            quant_id="Maya-XS",
                            model_dir=xs_dir,
                            approved_revisions={"Mistral-5-Nano-Maya-XS-IQ2_XXS.gguf": ("0" * 64,)},
                            public_key=pub,
                            production=True,
                            allow_loopback_urls=True,
                            probe_binary=False,
                        )
                    )
                    self.assertFalse(res_ovr.ok, "R6-3: explicit approved_revisions override must remain authoritative")

                    # --- 3) R6-2: Consecutive replacement in neutral folder 'weights' (Maya-L) after explicit
                    #        XS import MUST NOT inherit folder A's XS revision list on reload! ---
                    dd_r62 = root / "dd_r62_replace"
                    ps_r62 = maya_paths.resolve_paths(data_dir=dd_r62)
                    res_imp1 = bootstrap.run_headless_bootstrap(
                        bootstrap.BootstrapOptions(
                            data_dir=dd_r62,
                            paths=ps_r62,
                            from_bundle=b["bundle_bi"],
                            model_id="nemochonk",
                            quant_id="Maya-XS",
                            model_dir=xs_dir,
                            public_key=pub,
                            production=True,
                            allow_loopback_urls=True,
                            probe_binary=False,
                        )
                    )
                    self.assertTrue(res_imp1.ok, res_imp1.error)
                    self.assertEqual(launch._load_saved_model_selection(ps_r62)[2], "ok")

                    # Now import Maya-L from separate neutral folder 'weights' with omitted --model!
                    weights_b = root / "weights"
                    l_file_b = _make_gguf(weights_b / "Mistral-5-Nano-Maya-L.gguf", arch="nemochonk", name="NemoChonk")
                    res_imp2 = bootstrap.run_headless_bootstrap(
                        bootstrap.BootstrapOptions(
                            data_dir=dd_r62,
                            paths=ps_r62,
                            from_bundle=b["bundle_bi"],
                            model_id=None,
                            quant_id=None,
                            model_dir=weights_b,
                            public_key=pub,
                            production=True,
                            allow_loopback_urls=True,
                            probe_binary=False,
                        )
                    )
                    self.assertTrue(res_imp2.ok, f"R6-2 second import failed: {res_imp2.error}")
                    lib_r62 = json.loads(ps_r62.library_file.read_text(encoding="utf-8"))
                    self.assertIn("nemochonk", lib_r62["models"])
                    self.assertIn("weights", lib_r62["models"])
                    cfg_r62 = json.loads((ps_r62.managed_configs_dir / "nemochonk.json").read_text(encoding="utf-8"))
                    self.assertEqual(cfg_r62.get("library_id"), "weights")
                    self.assertEqual(Path(cfg_r62["model_path"]).resolve(), l_file_b.resolve())
                    self.assertNotIn("verified_revisions", cfg_r62)

                    # Reload MUST succeed (NOT borrow library['nemochonk']'s XS revision list!)
                    r_name, r_doc, r_st = launch._load_saved_model_selection(ps_r62)
                    self.assertEqual(r_st, "ok", "R6-2: neutral-folder replacement must pass reload cleanly")
                    self.assertEqual(r_name, "nemochonk.json")
                    self.assertEqual(Path(r_doc["model_path"]).resolve(), l_file_b.resolve())

                    # Positive security check: tampering with verified XS file when XS import IS selected STILL fails closed!
                    xs_tamper_dir = root / "xs_tamper_root"
                    xs_tamper_f = _make_gguf(xs_tamper_dir / "Mistral-5-Nano-Maya-XS-IQ2_XXS.gguf", arch="nemochonk", name="NemoChonk")
                    # Re-patch digest for xs_tamper_f
                    t_sha = crypto.sha256_file(xs_tamper_f)
                    patched_quants_t = tuple(
                        catalog.QuantOption(
                            **{
                                **q.__dict__,
                                "approved_shard_digests": (
                                    {"Mistral-5-Nano-Maya-XS-IQ2_XXS.gguf": (t_sha,)}
                                    if q.quant_id == "Maya-XS"
                                    else dict(q.approved_shard_digests)
                                ),
                            }
                        )
                        for q in nc_entry.quants
                    )
                    patched_nc_t = catalog.ModelCatalogEntry(**{**nc_entry.__dict__, "quants": patched_quants_t})
                    with mock.patch.dict(catalog.CATALOG_BY_ID, {"nemochonk": patched_nc_t}, clear=False):
                        dd_t = root / "dd_r62_tamper"
                        ps_t = maya_paths.resolve_paths(data_dir=dd_t)
                        res_t = bootstrap.run_headless_bootstrap(
                            bootstrap.BootstrapOptions(
                                data_dir=dd_t,
                                paths=ps_t,
                                from_bundle=b["bundle_bi"],
                                model_id=None,
                                quant_id="Maya-XS",
                                model_dir=xs_tamper_dir,
                                public_key=pub,
                                production=True,
                                allow_loopback_urls=True,
                                probe_binary=False,
                            )
                        )
                        self.assertTrue(res_t.ok, res_t.error)
                        self.assertEqual(launch._load_saved_model_selection(ps_t)[2], "ok")
                        xs_tamper_f.write_bytes(xs_tamper_f.read_bytes() + b"\x00")
                        self.assertEqual(launch._load_saved_model_selection(ps_t)[2], "broken")

    def test_r7_r61_launch_backend_overrides_and_r64_mcp_preservation(self) -> None:
        """R6-1 [P1] + R6-4 [P1]:
        - R6-1: Launch enforces explicit --cpu and --backend overrides on installed and already-running
          configurations in both directions (saved CUDA + --cpu, saved CPU + --backend cuda, unsupported pack,
          --backend cpu without --cpu, contradictory --backend cuda --cpu, and no-override baseline).
        - R6-4: Backend-only updates preserve all 3 top-level MCP spellings (mcp, mcp_servers, mcpServers)
          verbatim across CPU->GPU and GPU->CPU changes, never leak MCP keys into settings/args/env/selection,
          and abort cleanly on concurrent edits."""
        with tempfile.TemporaryDirectory(prefix="maya-r7-r61-r64-") as td:
            root = Path(td)
            b = self._build_r7_test_bundles(root, version="2.0.0")
            pub = b["pub"]
            nc_dir = root / "nc_r61"
            nc_l = _make_gguf(nc_dir / "Mistral-5-Nano-Maya-L.gguf", arch="nemochonk", name="NemoChonk")

            dd = root / "dd_r61"
            ps = maya_paths.resolve_paths(data_dir=dd)
            with mock.patch.dict(repo_identity.PINNED_RELEASE_PUBLIC_KEYS, {"maya-v2-release-2026": pub.hex()}, clear=False):
                res_init = bootstrap.run_headless_bootstrap(
                    bootstrap.BootstrapOptions(
                        data_dir=dd,
                        paths=ps,
                        from_bundle=b["bundle_bi"],
                        model_id="nemochonk",
                        quant_id="Maya-L",
                        model_dir=nc_dir,
                        backend="cuda",
                        public_key=pub,
                        production=True,
                        allow_loopback_urls=True,
                        probe_binary=False,
                    )
                )
            self.assertTrue(res_init.ok, res_init.error)
            cfg_p = ps.managed_configs_dir / "nemochonk.json"
            self.assertEqual(json.loads(cfg_p.read_text(encoding="utf-8"))["backend"], "cuda")

            # Fake cross-platform EngineProcess that captures exact maya-core argv built by create_unified_runtime_server!
            captured_cmds: List[Tuple[str, ...]] = []

            class _FakeEngine:
                def __init__(self, spec: cli.LaunchSpec) -> None:
                    self.spec = spec
                    self.info: Dict[str, Any] = {}
                    self.is_running = False
                    self.pid: Optional[int] = None
                    self.handshake: Any = None
                    captured_cmds.append(tuple(spec.command))

                def start(self) -> Any:
                    self.is_running = True
                    self.pid = os.getpid()
                    self.handshake = types.SimpleNamespace(ready=True, max_context=65536, info={})
                    return self.handshake

                def health(self) -> Dict[str, Any]:
                    return {
                        "running": self.is_running,
                        "status": "ok" if self.is_running else "stopped",
                        "max_context": 65536,
                        "parallel": 1,
                        "active_slots": 0,
                    }

                def cancel(self, _rid: int) -> None:
                    return None

                def close(self) -> None:
                    self.is_running = False
                    self.pid = None

            def _make_fake_engine(spec: cli.LaunchSpec) -> _FakeEngine:
                return _FakeEngine(spec)

            def _mk_fake_tok_r61(_mp: Any, *, eos_ids: Sequence[int] = (), **_kw: Any) -> Any:
                return http_server.SimpleTokenizer(vocab={5: "ok"}, eos_ids=tuple(eos_ids) or (2,))

            # (a) Saved CUDA config + explicit --cpu -> starts with --backend cpu, NO --gpus, /health reports backend='cpu',
            #     and live reuse checks BOTH directions cleanly!
            reuse_checks: Dict[str, Any] = {}

            def _on_cpu_live(srv: Any, url: str, lock: launch.InstanceLock) -> None:
                h_doc = launch.probe_maya_http_health(
                    "127.0.0.1",
                    srv.bound_port,
                    expected_token=lock.token,
                    expected_pid=os.getpid(),
                    require_ui_ready=True,
                    require_model_loaded=True,
                )
                reuse_checks["cpu_health"] = h_doc
                # Live running CPU instance: --backend cuda MUST reject reuse; --cpu and no-override MUST reuse!
                reuse_checks["cpu_vs_cuda"] = launch.run_launch(
                    paths=ps, host="127.0.0.1", port=srv.bound_port,
                    backend="cuda", allow_cpu=False, open_browser=False, production=True, probe_binary=False,
                )
                reuse_checks["cpu_vs_cpu"] = launch.run_launch(
                    paths=ps, host="127.0.0.1", port=srv.bound_port,
                    backend="cpu", allow_cpu=True, open_browser=False, production=True, probe_binary=False,
                )
                reuse_checks["cpu_vs_none"] = launch.run_launch(
                    paths=ps, host="127.0.0.1", port=srv.bound_port,
                    open_browser=False, production=True, probe_binary=False,
                )

            free_p_r61 = launch.find_available_port("127.0.0.1", 19310)
            with (
                mock.patch.dict(repo_identity.PINNED_RELEASE_PUBLIC_KEYS, {"maya-v2-release-2026": pub.hex()}, clear=False),
                mock.patch.object(cli, "create_engine_from_launch_spec", side_effect=_make_fake_engine),
                mock.patch.object(cli, "_load_tokenizer_for_model", side_effect=_mk_fake_tok_r61),
            ):
                out_cpu = launch.run_launch(
                    paths=ps,
                    host="127.0.0.1",
                    port=free_p_r61,
                    backend="cpu",
                    allow_cpu=True,
                    open_browser=False,
                    production=True,
                    probe_binary=False,
                    on_server_ready=_on_cpu_live,
                )
            self.assertTrue(out_cpu.ok, f"R6-1 saved CUDA + --cpu failed: {out_cpu.error}")
            cpu_cmd = captured_cmds[-1]
            self.assertIn("--backend", cpu_cmd)
            self.assertEqual(cpu_cmd[cpu_cmd.index("--backend") + 1], "cpu")
            self.assertNotIn("--gpus", cpu_cmd, "R6-1: explicit --cpu must not forward saved --gpus")
            self.assertEqual((reuse_checks["cpu_health"] or {}).get("backend"), "cpu")
            self.assertFalse(reuse_checks["cpu_vs_cuda"].ok, "R6-1: running CPU instance must reject --backend cuda reuse")
            self.assertTrue(reuse_checks["cpu_vs_cpu"].ok and reuse_checks["cpu_vs_cpu"].reused_existing)
            self.assertTrue(reuse_checks["cpu_vs_none"].ok and reuse_checks["cpu_vs_none"].reused_existing)
            # Saved config on disk remains untouched ("cuda")!
            self.assertEqual(json.loads(cfg_p.read_text(encoding="utf-8"))["backend"], "cuda")

            # (b) Saved CUDA + no override -> baseline launches CUDA, and running CUDA rejects --cpu reuse!
            def _on_cuda_live(srv: Any, url: str, lock: launch.InstanceLock) -> None:
                h_doc = launch.probe_maya_http_health(
                    "127.0.0.1",
                    srv.bound_port,
                    expected_token=lock.token,
                    expected_pid=os.getpid(),
                    require_ui_ready=True,
                    require_model_loaded=True,
                )
                reuse_checks["cuda_health"] = h_doc
                reuse_checks["cuda_vs_cpu"] = launch.run_launch(
                    paths=ps, host="127.0.0.1", port=srv.bound_port,
                    backend="cpu", allow_cpu=True, open_browser=False, production=True, probe_binary=False,
                )
                reuse_checks["cuda_vs_cuda"] = launch.run_launch(
                    paths=ps, host="127.0.0.1", port=srv.bound_port,
                    backend="cuda", allow_cpu=False, open_browser=False, production=True, probe_binary=False,
                )

            with (
                mock.patch.dict(repo_identity.PINNED_RELEASE_PUBLIC_KEYS, {"maya-v2-release-2026": pub.hex()}, clear=False),
                mock.patch.object(cli, "create_engine_from_launch_spec", side_effect=_make_fake_engine),
                mock.patch.object(cli, "_load_tokenizer_for_model", side_effect=_mk_fake_tok_r61),
            ):
                out_base = launch.run_launch(
                    paths=ps,
                    host="127.0.0.1",
                    port=free_p_r61,
                    open_browser=False,
                    production=True,
                    probe_binary=False,
                    on_server_ready=_on_cuda_live,
                )
            self.assertTrue(out_base.ok, out_base.error)
            base_cmd = captured_cmds[-1]
            self.assertEqual(base_cmd[base_cmd.index("--backend") + 1], "cuda")
            self.assertEqual((reuse_checks["cuda_health"] or {}).get("backend"), "cuda")
            self.assertFalse(reuse_checks["cuda_vs_cpu"].ok, "R6-1: running CUDA instance must reject --cpu reuse")
            self.assertTrue(reuse_checks["cuda_vs_cuda"].ok and reuse_checks["cuda_vs_cuda"].reused_existing)

            # (c) Reverse direction: saved CPU config + explicit --backend cuda -> starts with --backend cuda --gpus 0!
            saved_cpu_doc = json.loads(cfg_p.read_text(encoding="utf-8"))
            saved_cpu_doc["backend"] = "cpu"
            saved_cpu_doc.pop("gpus", None)
            cfg_p.write_text(json.dumps(saved_cpu_doc, indent=2), encoding="utf-8")
            if os.name != "nt":
                os.chmod(cfg_p, 0o600)
            with (
                mock.patch.dict(repo_identity.PINNED_RELEASE_PUBLIC_KEYS, {"maya-v2-release-2026": pub.hex()}, clear=False),
                mock.patch.object(cli, "create_engine_from_launch_spec", side_effect=_make_fake_engine),
                mock.patch.object(cli, "_load_tokenizer_for_model", side_effect=_mk_fake_tok_r61),
            ):
                out_rev = launch.run_launch(
                    paths=ps,
                    host="127.0.0.1",
                    port=free_p_r61,
                    backend="cuda",
                    allow_cpu=False,
                    open_browser=False,
                    production=True,
                    probe_binary=False,
                    on_server_ready=lambda s, u, lk: None,
                )
            self.assertTrue(out_rev.ok, f"R6-1 saved CPU + --backend cuda failed: {out_rev.error}")
            rev_cmd = captured_cmds[-1]
            self.assertEqual(rev_cmd[rev_cmd.index("--backend") + 1], "cuda")
            self.assertIn("--gpus", rev_cmd)

            # (d) Validation errors: unsupported pack (--backend hip), missing --cpu, contradictory --backend cuda --cpu,
            #     and running instance omitting /health backend field when explicit override is requested!
            with mock.patch.dict(repo_identity.PINNED_RELEASE_PUBLIC_KEYS, {"maya-v2-release-2026": pub.hex()}, clear=False):
                out_hip = launch.run_launch(
                    paths=ps, backend="hip", allow_cpu=False, open_browser=False, production=True, probe_binary=False, dry_run=True
                )
                self.assertFalse(out_hip.ok)
                self.assertIn("hip", out_hip.error.lower())
                out_nocpu = launch.run_launch(
                    paths=ps, backend="cpu", allow_cpu=False, open_browser=False, production=True, probe_binary=False
                )
                self.assertFalse(out_nocpu.ok)
                out_contra = launch.run_launch(
                    paths=ps, backend="cuda", allow_cpu=True, open_browser=False, production=True, probe_binary=False
                )
                self.assertFalse(out_contra.ok)

                fake_no_be_running = {
                    "host": "127.0.0.1",
                    "port": 18080,
                    "url": "http://127.0.0.1:18080",
                    "version": "2.0.0",
                    "pid": os.getpid(),
                    "ui_ready": True,
                    "model_loaded": True,
                    "health": {
                        "model_id": "nemochonk",
                        "model_path": str(nc_l),
                        "quant": "Maya-L",
                        "model_loaded": True,
                    },
                }
                with mock.patch.object(launch.InstanceLock, "check_running_verified_instance", return_value=fake_no_be_running):
                    out_missing_be = launch.run_launch(
                        paths=ps, backend="cpu", allow_cpu=True, open_browser=False, production=True, probe_binary=False
                    )
                    self.assertFalse(out_missing_be.ok, "R6-1: missing health backend must fail explicit backend reuse")
                    out_no_ov_ok = launch.run_launch(
                        paths=ps, open_browser=False, production=True, probe_binary=False
                    )
                    self.assertTrue(out_no_ov_ok.ok and out_no_ov_ok.reused_existing)

            # --- R6-4 [P1]: Preserve all 3 top-level MCP spellings across CPU->CUDA and CUDA->CPU updates + concurrent abort! ---
            fake_disk = types.SimpleNamespace(total=200 * (1024 ** 3), used=10 * (1024 ** 3), free=190 * (1024 ** 3))
            mcp_spellings: List[Tuple[str, Any]] = [
                ("mcp", {"timeout_s": 15.0, "max_rounds": 4}),
                ("mcp_servers", {"s_snake": {"url": "http://127.0.0.1:9202/mcp", "allow_loopback": True}}),
                ("mcpServers", {"s_camel": {"url": "http://127.0.0.1:9203/mcp", "allow_loopback": True}}),
            ]
            for sp_key, sp_val in mcp_spellings:
                dd_mcp = root / f"dd_r64_{sp_key}"
                ps_mcp = maya_paths.resolve_paths(data_dir=dd_mcp)
                ps_mcp.ensure_dirs()
                cfg_mcp = ps_mcp.managed_configs_dir / "nemochonk.json"
                cfg_mcp.write_text(
                    json.dumps({
                        "schema": 1,
                        "model_id": "nemochonk",
                        "display_name": "NemoChonk",
                        "model_path": str(nc_l),
                        "backend": "cpu",
                        "quant": "Maya-L",
                        "settings": {"ctx_max": 32768},
                        sp_key: sp_val,
                    }, indent=2),
                    encoding="utf-8",
                )
                if os.name != "nt":
                    os.chmod(cfg_mcp, 0o600)

                with (
                    mock.patch.dict(repo_identity.PINNED_RELEASE_PUBLIC_KEYS, {"maya-v2-release-2026": pub.hex()}, clear=False),
                    mock.patch.object(bootstrap, "_detect_ram_gb", return_value=128.0),
                    mock.patch.object(bootstrap, "_detect_vram_gb", return_value=24.0),
                    mock.patch("shutil.disk_usage", return_value=fake_disk),
                ):
                    # CPU -> CUDA update
                    res_to_gpu = bootstrap.run_headless_bootstrap(
                        bootstrap.BootstrapOptions(
                            data_dir=dd_mcp,
                            paths=ps_mcp,
                            from_bundle=b["bundle_bi"],
                            model_id="nemochonk",
                            backend="cuda",
                            allow_cpu=False,
                            public_key=pub,
                            production=True,
                            allow_loopback_urls=True,
                            probe_binary=False,
                        )
                    )
                    self.assertTrue(res_to_gpu.ok, f"R6-4 CPU->CUDA ({sp_key}) failed: {res_to_gpu.error}")
                    doc_gpu = json.loads(cfg_mcp.read_text(encoding="utf-8"))
                    self.assertEqual(doc_gpu["backend"], "cuda")
                    self.assertEqual(doc_gpu["gpus"], [0])
                    self.assertEqual(doc_gpu.get(sp_key), sp_val, f"R6-4: {sp_key} lost on CPU->CUDA update")
                    for leak_section in ("settings", "env", "user_overrides"):
                        self.assertNotIn(sp_key, doc_gpu.get(leak_section) or {})
                    sel_gpu = json.loads((ps_mcp.config_dir / "selected_model.json").read_text(encoding="utf-8"))
                    self.assertNotIn(sp_key, sel_gpu)
                    loaded_mcp_gpu = config_store.extract_mcp_config_from_raw_config_file(cfg_mcp)
                    self.assertIsNotNone(loaded_mcp_gpu)
                    if sp_key == "mcp":
                        self.assertEqual(loaded_mcp_gpu.settings.timeout_s, 15.0)
                        self.assertEqual(loaded_mcp_gpu.settings.max_rounds, 4)
                    else:
                        self.assertEqual(len(loaded_mcp_gpu.active_servers), 1)

                    # CUDA -> CPU update
                    res_to_cpu = bootstrap.run_headless_bootstrap(
                        bootstrap.BootstrapOptions(
                            data_dir=dd_mcp,
                            paths=ps_mcp,
                            from_bundle=b["bundle_bi"],
                            model_id="nemochonk",
                            backend="cpu",
                            allow_cpu=True,
                            public_key=pub,
                            production=True,
                            allow_loopback_urls=True,
                            probe_binary=False,
                        )
                    )
                    self.assertTrue(res_to_cpu.ok, f"R6-4 CUDA->CPU ({sp_key}) failed: {res_to_cpu.error}")
                    doc_cpu = json.loads(cfg_mcp.read_text(encoding="utf-8"))
                    self.assertEqual(doc_cpu["backend"], "cpu")
                    self.assertNotIn("gpus", doc_cpu)
                    self.assertEqual(doc_cpu.get(sp_key), sp_val, f"R6-4: {sp_key} lost on CUDA->CPU update")
                    loaded_mcp_cpu = config_store.extract_mcp_config_from_raw_config_file(cfg_mcp)
                    self.assertIsNotNone(loaded_mcp_cpu)
                    if sp_key == "mcp":
                        self.assertEqual(loaded_mcp_cpu.settings.timeout_s, 15.0)
                        self.assertEqual(loaded_mcp_cpu.settings.max_rounds, 4)
                    else:
                        self.assertEqual(len(loaded_mcp_cpu.active_servers), 1)

            # R6-4 concurrent edit during backend update MUST stop publication and preserve concurrent edit!
            dd_conc = root / "dd_r64_conc"
            ps_conc = maya_paths.resolve_paths(data_dir=dd_conc)
            ps_conc.ensure_dirs()
            cfg_conc = ps_conc.managed_configs_dir / "nemochonk.json"
            cfg_conc.write_text(
                json.dumps({
                    "schema": 1,
                    "model_id": "nemochonk",
                    "display_name": "NemoChonk",
                    "model_path": str(nc_l),
                    "backend": "cpu",
                    "quant": "Maya-L",
                    "settings": {"ctx_max": 32768},
                    "mcp_servers": {"orig": {"url": "http://127.0.0.1:9210/mcp", "allow_loopback": True}},
                }, indent=2),
                encoding="utf-8",
            )
            if os.name != "nt":
                os.chmod(cfg_conc, 0o600)
            real_prep = inst_mgr.InstallManager._prepare_staged_bootstrap_plan_locked
            injected_conc = {"done": False}
            conc_bytes_holder: Dict[str, bytes] = {}

            def _edit_before_commit(self_m: inst_mgr.InstallManager, staged: Mapping[str, Any]) -> Any:
                if not injected_conc["done"]:
                    injected_conc["done"] = True
                    cur_d = json.loads(cfg_conc.read_text(encoding="utf-8"))
                    cur_d["mcp_servers"]["concurrent_srv"] = {"url": "http://127.0.0.1:9211/mcp", "allow_loopback": True}
                    new_b = (json.dumps(cur_d, indent=2) + "\n").encode("utf-8")
                    cfg_conc.write_bytes(new_b)
                    conc_bytes_holder["bytes"] = new_b
                return real_prep(self_m, staged)

            with (
                mock.patch.dict(repo_identity.PINNED_RELEASE_PUBLIC_KEYS, {"maya-v2-release-2026": pub.hex()}, clear=False),
                mock.patch.object(bootstrap, "_detect_ram_gb", return_value=128.0),
                mock.patch.object(bootstrap, "_detect_vram_gb", return_value=24.0),
                mock.patch("shutil.disk_usage", return_value=fake_disk),
                mock.patch.object(inst_mgr.InstallManager, "_prepare_staged_bootstrap_plan_locked", _edit_before_commit),
            ):
                res_conc = bootstrap.run_headless_bootstrap(
                    bootstrap.BootstrapOptions(
                        data_dir=dd_conc,
                        paths=ps_conc,
                        from_bundle=b["bundle_bi"],
                        model_id="nemochonk",
                        backend="cuda",
                        allow_cpu=False,
                        public_key=pub,
                        production=True,
                        allow_loopback_urls=True,
                        probe_binary=False,
                    )
                )
            self.assertFalse(res_conc.ok, "R6-4: concurrent edit to config must abort publication")
            self.assertIn("changed concurrently", res_conc.error.lower())
            self.assertEqual(cfg_conc.read_bytes(), conc_bytes_holder["bytes"])

    def test_r7_r53_r65_r66_r67_wizard_pointer_async_scan_recovery_and_cpu_scope(self) -> None:
        """R5-3 [P1] + R6-5 [P1] + R6-6 [P2] + R6-7 [P2]:
        - R5-3: Changing .gguf_file from Maya-S to Maya-L between display and submit requires confirmation
          instead of silently installing Maya-L on the first click; second click installs Maya-L.
        - R6-5: sync_wizard_state walks a folder ONCE across all 6 rows (NOT 6 times); transient roots/home
          are skipped with zero walk; async scan runs off-thread and drops stale generation results.
        - R6-6: Invalid UTF-8 in .gguf_file produces a controlled error without crashing or stranding controls,
          and recovers cleanly in the same wizard session after fixing the file.
        - R6-7: Saved-CPU checkbox consent is scoped strictly to the saved CPU config and clears on transition
          to a fresh folder (same family) or config edit, while preserving explicit CLI --cpu."""
        with tempfile.TemporaryDirectory(prefix="maya-r7-gui-") as td:
            root = Path(td)
            b = self._build_r7_test_bundles(root, version="2.0.0")
            pub, plat = b["pub"], b["plat"]
            fake_disk = types.SimpleNamespace(total=200 * (1024 ** 3), used=10 * (1024 ** 3), free=190 * (1024 ** 3))
            pf_24_64 = bootstrap.SystemPreflight(
                platform_id=plat,
                os_name="Linux",
                arch="x86_64",
                cpu_count=8,
                ram_gb=64.0,
                free_disk_gb=190.0,
                data_dir=root / "dd_pf",
                writable=True,
                vram_gb=24.0,
                vram_detected=True,
            )

            # --- 1) R5-3: .gguf_file pointer changes Maya-S -> Maya-L between display and submission ---
            ptr_dir = root / "ptr_change_dir"
            _make_gguf(ptr_dir / "Mistral-5-Nano-Maya-S.gguf", arch="nemochonk", name="NemoChonk")
            l_ptr_gguf = _make_gguf(ptr_dir / "Mistral-5-Nano-Maya-L.gguf", arch="nemochonk", name="NemoChonk")
            (ptr_dir / ".gguf_file").write_text("Mistral-5-Nano-Maya-S.gguf\n", encoding="utf-8")

            dd_r53 = root / "dd_r53_ptr"
            ps_r53 = maya_paths.resolve_paths(data_dir=dd_r53)
            wiz_r53 = gui.MayaSetupWizard(
                bootstrap.BootstrapOptions(
                    data_dir=dd_r53,
                    paths=ps_r53,
                    from_bundle=b["bundle_bi"],
                    model_id="nemochonk",
                    model_dir=ptr_dir,
                    backend="cuda",
                    public_key=pub,
                    production=True,
                    allow_loopback_urls=True,
                    probe_binary=False,
                ),
                paths=ps_r53,
            )
            st_r53 = wiz_r53.init_wizard_state(pf_24_64)
            self.assertEqual(st_r53["selected_quant_id"], "Maya-S")
            self.assertEqual(st_r53["row_fits"]["nemochonk"]["quant_id"], "Maya-S")

            # Mutate .gguf_file behind the user's back to Maya-L without changing folder text!
            (ptr_dir / ".gguf_file").write_text("Mistral-5-Nano-Maya-L.gguf\n", encoding="utf-8")
            run_calls: List[Any] = []
            real_run = wiz_r53.runner.run

            def _spy_run(opts_arg: Any, **kw: Any) -> Any:
                run_calls.append(opts_arg)
                return real_run(opts_arg, **kw)

            with (
                mock.patch.dict(repo_identity.PINNED_RELEASE_PUBLIC_KEYS, {"maya-v2-release-2026": pub.hex()}, clear=False),
                mock.patch.object(bootstrap, "_detect_ram_gb", return_value=64.0),
                mock.patch.object(bootstrap, "_detect_vram_gb", return_value=24.0),
                mock.patch("shutil.disk_usage", return_value=fake_disk),
                mock.patch.object(wiz_r53.runner, "run", side_effect=_spy_run),
            ):
                res_first = wiz_r53.submit_wizard(st_r53, pf_24_64)
                self.assertFalse(res_first.ok, "R5-3: changed pointer must require confirmation instead of installing Maya-L")
                self.assertEqual(res_first.mode, "confirm_changed")
                self.assertEqual(len(run_calls), 0, "R5-3: runner must NOT start when selection changed")
                # Controls/state now display Maya-L and Maya-L's estimate for user confirmation!
                self.assertEqual(st_r53["selected_quant_id"], "Maya-L")
                self.assertEqual(st_r53["row_fits"]["nemochonk"]["quant_id"], "Maya-L")

                # Second click confirms Maya-L and succeeds!
                res_second = wiz_r53.submit_wizard(st_r53, pf_24_64)
                self.assertTrue(res_second.ok, f"R5-3 second confirmation click failed: {res_second.error}")
                self.assertEqual(len(run_calls), 1)
                self.assertEqual(run_calls[0].quant_id, "Maya-L")
                cfg_r53 = json.loads((ps_r53.managed_configs_dir / "nemochonk.json").read_text(encoding="utf-8"))
                self.assertEqual(cfg_r53["quant"], "Maya-L")
                self.assertEqual(Path(cfg_r53["model_path"]).resolve(), l_ptr_gguf.resolve())

            # --- 2) R6-5: Single-pass bounded scan (1 scan, not 6), root/home skip, off-thread scan & stale drop ---
            walk_calls = {"count": 0}
            real_scandir = os.scandir

            def _counting_scandir(*a: Any, **kw: Any) -> Any:
                walk_calls["count"] += 1
                return real_scandir(*a, **kw)

            with mock.patch("os.scandir", side_effect=_counting_scandir):
                st_w = wiz_r53.init_wizard_state(pf_24_64)
                self.assertEqual(walk_calls["count"], 1, "R6-5: sync_wizard_state must scan folder ONCE across all 6 rows")

                # Typing transient root or user home triggers ZERO scans!
                walk_calls["count"] = 0
                root_path = Path(Path.home().anchor or "/")
                scan_root = gui.MayaSetupWizard.scan_model_dir_once(root_path)
                scan_home = gui.MayaSetupWizard.scan_model_dir_once(Path.home())
                self.assertTrue(scan_root["skipped_broad_path"])
                self.assertTrue(scan_home["skipped_broad_path"])
                self.assertEqual(walk_calls["count"], 0, "R6-5: root and home paths must not be scanned")

                # Live keystroke set_model_dir(skip_folder_scan=True) triggers ZERO scans!
                wiz_r53.set_model_dir(st_w, str(ptr_dir), pf_24_64, skip_folder_scan=True)
                self.assertEqual(walk_calls["count"], 0)

            # Async scan runs off caller thread and rejects stale generation results!
            caller_tid = threading.get_ident()
            scan_done_ev = threading.Event()
            async_deliveries: List[Tuple[int, str, Dict[str, Any], int]] = []

            def _on_async_done(gen: int, rdir: str, sres: Dict[str, Any]) -> None:
                async_deliveries.append((gen, rdir, sres, threading.get_ident()))
                scan_done_ev.set()

            st_async = wiz_r53.init_wizard_state(pf_24_64, skip_folder_scan=True)
            gen1 = wiz_r53.request_folder_scan(str(ptr_dir), on_complete=_on_async_done)
            self.assertTrue(scan_done_ev.wait(timeout=5.0), "R6-5: off-thread folder scan timed out")
            self.assertEqual(len(async_deliveries), 1)
            self.assertNotEqual(async_deliveries[0][3], caller_tid, "R6-5: folder scan must run off caller thread")
            # Issuing a newer generation invalidates gen1 -> accept_folder_scan_result drops stale gen1!
            gen2 = wiz_r53.cancel_folder_scan()
            self.assertGreater(gen2, gen1)
            self.assertFalse(
                wiz_r53.accept_folder_scan_result(
                    st_async, pf_24_64, generation=gen1, raw_dir=str(ptr_dir), scan_result=async_deliveries[0][2]
                )
            )
            # Accepting current generation succeeds and populates folder quant!
            self.assertTrue(
                wiz_r53.accept_folder_scan_result(
                    st_async, pf_24_64, generation=gen2, raw_dir=str(ptr_dir), scan_result=async_deliveries[0][2]
                )
            )
            self.assertEqual(st_async["selected_quant_id"], "Maya-L")

            # --- 3) R6-6: Invalid UTF-8 .gguf_file -> controlled error, no crash, same-session recovery ---
            bad_ptr_dir = root / "bad_utf8_ptr"
            l_recov_gguf = _make_gguf(bad_ptr_dir / "Mistral-5-Nano-Maya-L.gguf", arch="nemochonk", name="NemoChonk")
            (bad_ptr_dir / ".gguf_file").write_bytes(b"\xff\xfe\x80\x81\n")

            # Manager raises controlled ModelImportError (not raw UnicodeDecodeError)
            with self.assertRaises(inst_mgr.ModelImportError):
                inst_mgr.InstallManager(root / "dd_r66_mgr", production=False).import_model_dir(bad_ptr_dir, commit=False)

            dd_r66 = root / "dd_r66"
            ps_r66 = maya_paths.resolve_paths(data_dir=dd_r66)
            wiz_r66 = gui.MayaSetupWizard(
                bootstrap.BootstrapOptions(
                    data_dir=dd_r66,
                    paths=ps_r66,
                    from_bundle=b["bundle_bi"],
                    model_id="nemochonk",
                    model_dir=bad_ptr_dir,
                    backend="cuda",
                    public_key=pub,
                    production=True,
                    allow_loopback_urls=True,
                    probe_binary=False,
                ),
                paths=ps_r66,
            )
            st_r66 = wiz_r66.init_wizard_state(pf_24_64)
            self.assertIsNotNone(st_r66.get("folder_error"))
            self.assertIn("utf-8", str(st_r66["folder_error"]).lower())
            opts_bad, err_bad = wiz_r66.prepare_submission(st_r66, pf_24_64)
            self.assertIsNone(opts_bad)
            self.assertIsNotNone(err_bad)
            self.assertFalse(err_bad.ok)
            self.assertEqual(err_bad.mode, "config")
            res_r66_fail = wiz_r66.submit_wizard(st_r66, pf_24_64)
            self.assertFalse(res_r66_fail.ok)
            self.assertEqual(res_r66_fail.mode, "config")

            # Fix .gguf_file in the SAME wizard session -> recovers cleanly and installs!
            (bad_ptr_dir / ".gguf_file").write_text("Mistral-5-Nano-Maya-L.gguf\n", encoding="utf-8")
            with (
                mock.patch.dict(repo_identity.PINNED_RELEASE_PUBLIC_KEYS, {"maya-v2-release-2026": pub.hex()}, clear=False),
                mock.patch.object(bootstrap, "_detect_ram_gb", return_value=64.0),
                mock.patch.object(bootstrap, "_detect_vram_gb", return_value=24.0),
                mock.patch("shutil.disk_usage", return_value=fake_disk),
            ):
                res_r66_ok = wiz_r66.submit_wizard(st_r66, pf_24_64)
                if not res_r66_ok.ok and res_r66_ok.mode == "confirm_changed":
                    res_r66_ok = wiz_r66.submit_wizard(st_r66, pf_24_64)
            self.assertTrue(res_r66_ok.ok, f"R6-6 same-session recovery failed: {res_r66_ok.error}")
            self.assertIsNone(st_r66.get("folder_error"))
            cfg_r66 = json.loads((ps_r66.managed_configs_dir / "nemochonk.json").read_text(encoding="utf-8"))
            self.assertEqual(Path(cfg_r66["model_path"]).resolve(), l_recov_gguf.resolve())

            # --- 4) R6-7: Saved-CPU checkbox consent clears when switching to a fresh folder (same family)
            #        or when saved config changes, while preserving explicit CLI --cpu! ---
            dd_r67 = root / "dd_r67"
            ps_r67 = maya_paths.resolve_paths(data_dir=dd_r67)
            ps_r67.ensure_dirs()
            saved_cpu_f = _make_gguf(root / "saved_cpu_src" / "Mistral-5-Nano-Maya-L.gguf", arch="nemochonk", name="NemoChonk")
            cfg_r67 = ps_r67.managed_configs_dir / "nemochonk.json"
            cfg_r67.write_text(
                json.dumps({
                    "schema": 1,
                    "model_id": "nemochonk",
                    "display_name": "NemoChonk",
                    "model_path": str(saved_cpu_f),
                    "backend": "cpu",
                    "quant": "Maya-L",
                    "settings": {"ctx_max": 32768},
                }),
                encoding="utf-8",
            )
            if os.name != "nt":
                os.chmod(cfg_r67, 0o600)

            fresh_nc_dir = root / "fresh_r67_nc"
            _make_gguf(fresh_nc_dir / "Mistral-5-Nano-Maya-L.gguf", arch="nemochonk", name="NemoChonk")

            wiz_r67 = gui.MayaSetupWizard(
                bootstrap.BootstrapOptions(
                    data_dir=dd_r67,
                    paths=ps_r67,
                    from_bundle=b["bundle_bi"],
                    model_id="nemochonk",
                    backend=None,
                    allow_cpu=False,
                    public_key=pub,
                    production=True,
                    allow_loopback_urls=True,
                    probe_binary=False,
                ),
                paths=ps_r67,
            )
            st_r67 = wiz_r67.init_wizard_state(pf_24_64)
            self.assertTrue(st_r67["saved_cpu_selected"])
            self.assertTrue(st_r67["cpu_consent_required"])
            wiz_r67.set_cpu_consent(st_r67, True, pf_24_64)
            self.assertTrue(st_r67["cpu_consent_granted"])
            self.assertEqual(st_r67["resolved_backend"], "cpu")
            self.assertTrue(st_r67["resolved_allow_cpu"])

            # Modifying saved config on disk invalidates the checkbox scope!
            cfg_r67_mod = json.loads(cfg_r67.read_text(encoding="utf-8"))
            cfg_r67_mod["settings"]["ctx_max"] = 65536
            cfg_r67.write_text(json.dumps(cfg_r67_mod), encoding="utf-8")
            wiz_r67.sync_wizard_state(st_r67, pf_24_64)
            self.assertFalse(st_r67["cpu_consent_granted"], "R6-7: edited saved config must clear prior checkbox consent")
            self.assertTrue(st_r67["cpu_consent_required"])

            # Re-grant consent for the updated saved config, then switch to a fresh folder (WITHOUT changing family)!
            wiz_r67.set_cpu_consent(st_r67, True, pf_24_64)
            self.assertTrue(st_r67["cpu_consent_granted"])
            wiz_r67.set_model_dir(st_r67, fresh_nc_dir, pf_24_64)
            self.assertEqual(st_r67["selected_model_id"], "nemochonk")
            self.assertFalse(st_r67["saved_cpu_selected"])
            self.assertFalse(st_r67["cpu_consent_granted"], "R6-7: fresh folder must clear saved-CPU checkbox consent")
            self.assertIsNone(st_r67["resolved_backend"])
            self.assertFalse(st_r67["resolved_allow_cpu"])
            sub_fresh = wiz_r67.build_submit_options(st_r67)
            self.assertIsNone(sub_fresh.backend)
            self.assertFalse(sub_fresh.allow_cpu)

            # Submitting fresh folder against CUDA bundle selects CUDA (NOT CPU)!
            with (
                mock.patch.dict(repo_identity.PINNED_RELEASE_PUBLIC_KEYS, {"maya-v2-release-2026": pub.hex()}, clear=False),
                mock.patch.object(bootstrap, "_detect_ram_gb", return_value=64.0),
                mock.patch.object(bootstrap, "_detect_vram_gb", return_value=24.0),
                mock.patch("shutil.disk_usage", return_value=fake_disk),
            ):
                res_r67_gpu = wiz_r67.submit_wizard(st_r67, pf_24_64)
            self.assertTrue(res_r67_gpu.ok, f"R6-7 fresh folder import failed: {res_r67_gpu.error}")
            cfg_r67_after = json.loads(cfg_r67.read_text(encoding="utf-8"))
            self.assertEqual(cfg_r67_after["backend"], "cuda", "R6-7: fresh folder must use GPU pack, not stale CPU consent")

            # Separate explicit CLI --cpu IS preserved when switching to a fresh folder!
            wiz_cli_cpu = gui.MayaSetupWizard(
                bootstrap.BootstrapOptions(
                    data_dir=dd_r67,
                    paths=ps_r67,
                    from_bundle=b["bundle_bi"],
                    model_id="nemochonk",
                    backend="cpu",
                    allow_cpu=True,
                    public_key=pub,
                    production=True,
                    allow_loopback_urls=True,
                    probe_binary=False,
                ),
                paths=ps_r67,
            )
            st_cli_cpu = wiz_cli_cpu.init_wizard_state(pf_24_64)
            wiz_cli_cpu.set_model_dir(st_cli_cpu, fresh_nc_dir, pf_24_64)
            self.assertEqual(st_cli_cpu["resolved_backend"], "cpu")
            self.assertTrue(st_cli_cpu["resolved_allow_cpu"])
            self.assertEqual(wiz_cli_cpu.build_submit_options(st_cli_cpu).backend, "cpu")
            self.assertTrue(wiz_cli_cpu.build_submit_options(st_cli_cpu).allow_cpu)

    # ------------------------------------------------------------------
    # Round 8 closures: M1, R7-4, R5-3, R6-1, R6-5, R7-1, R7-3, L4, R6-7, R7-2
    # ------------------------------------------------------------------

    def test_r8_m1_local_core_version_mismatch_concurrent_retry_and_library_only_family(self) -> None:
        """M1 [P0]:
        1) Local reuse enforces --core-version against the active verified release version on every attempt
           AND under .install.lock (expected_core_version) without publishing any state on mismatch.
        2) Concurrent retry into a mismatching core version fails closed without publishing state.
        3) Library-only first import (no active release) checks an explicit catalogue --model ID against
           the verified file family (e.g. Qwen file rejected under --model nemochonk) while preserving
           deliberate library-only import when the family matches or --model is omitted."""
        with tempfile.TemporaryDirectory(prefix="maya-r8-m1-") as td:
            root = Path(td)
            (root / "v200").mkdir(parents=True, exist_ok=True)
            (root / "v201").mkdir(parents=True, exist_ok=True)
            b200 = self._build_r7_test_bundles(root / "v200", version="2.0.0")
            pub = b200["pub"]
            seed = b200["seed"]
            b201 = self._build_r7_test_bundles(
                root / "v201",
                version="2.0.1",
                signing_keypair=(seed, pub),
            )
            bundle_201 = b201["bundle_bi"]

            qwen_dir = root / "qwen_m1"
            _make_gguf(qwen_dir / "Qwen4-35B-A3B-UD-IQ4_XS.gguf", arch="qwen4exp", name="Qwen4")

            # (1) Install verified 2.0.0 release with cuda13 pack.
            dd = root / "dd_m1"
            ps = maya_paths.resolve_paths(data_dir=dd)
            with mock.patch.dict(repo_identity.PINNED_RELEASE_PUBLIC_KEYS, {"maya-v2-release-2026": pub.hex()}, clear=False):
                res_base = bootstrap.run_headless_bootstrap(
                    bootstrap.BootstrapOptions(
                        data_dir=dd,
                        paths=ps,
                        from_bundle=b200["bundle_bi"],
                        public_key=pub,
                        production=True,
                        allow_loopback_urls=True,
                        probe_binary=False,
                    )
                )
            self.assertTrue(res_base.ok, res_base.error)
            active_before = (dd / "active_release.json").read_bytes()
            self.assertFalse(ps.library_file.exists())
            self.assertFalse((ps.config_dir / "selected_model.json").exists())
            self.assertFalse((ps.managed_configs_dir / "qwen4moe.json").exists())

            # Local reuse with mismatching --core-version 2.0.1 MUST fail closed and publish NOTHING!
            with mock.patch.dict(repo_identity.PINNED_RELEASE_PUBLIC_KEYS, {"maya-v2-release-2026": pub.hex()}, clear=False):
                rc_mismatch = cli.main(
                    [
                        "setup",
                        "--model-dir",
                        str(qwen_dir),
                        "--pack",
                        "cuda13",
                        "--core-version",
                        "2.0.1",
                        "--data-dir",
                        str(dd),
                        "--no-probe",
                    ]
                )
            self.assertNotEqual(rc_mismatch, 0, "M1: local reuse with mismatching --core-version must fail closed")
            self.assertEqual((dd / "active_release.json").read_bytes(), active_before)
            self.assertFalse(ps.library_file.exists())
            self.assertFalse((ps.config_dir / "selected_model.json").exists())
            self.assertFalse((ps.managed_configs_dir / "qwen4moe.json").exists())

            # (2) Concurrent retry into a mismatching core version (2.0.0 -> switched to 2.0.1 before commit lock)!
            switched_once = {"done": False}
            orig_commit = inst_mgr.InstallManager.commit_staged_bootstrap_state

            def _switch_then_commit(self_mgr: inst_mgr.InstallManager, *args: Any, **kwargs: Any) -> None:
                if not switched_once["done"]:
                    switched_once["done"] = True
                    # Concurrently switch active release from 2.0.0 -> 2.0.1 before acquiring commit lock!
                    other_mgr = inst_mgr.create_official_install_manager(
                        dd, public_key=pub, production=True, allow_loopback_urls=True
                    )
                    other_mgr.install_from_bundle(bundle_201, probe_binary=False, run_native_module_check=False)
                return orig_commit(self_mgr, *args, **kwargs)

            with (
                mock.patch.dict(repo_identity.PINNED_RELEASE_PUBLIC_KEYS, {"maya-v2-release-2026": pub.hex()}, clear=False),
                mock.patch.object(inst_mgr.InstallManager, "commit_staged_bootstrap_state", autospec=True, side_effect=_switch_then_commit),
            ):
                res_conc = bootstrap.BootstrapRunner(ps).run(
                    bootstrap.BootstrapOptions(
                        data_dir=dd,
                        paths=ps,
                        model_dir=qwen_dir,
                        packs=("cuda13",),
                        version="2.0.0",
                        public_key=pub,
                        production=True,
                        allow_loopback_urls=True,
                        probe_binary=False,
                    )
                )
            self.assertFalse(res_conc.ok, "M1: concurrent retry into 2.0.1 when 2.0.0 requested must fail closed")
            self.assertIn("2.0.0", res_conc.error)
            self.assertIn("2.0.1", res_conc.error)
            self.assertFalse(ps.library_file.exists())
            self.assertFalse((ps.config_dir / "selected_model.json").exists())
            self.assertFalse((ps.managed_configs_dir / "qwen4moe.json").exists())

            # Direct locked check: expected_core_version inside commit_staged_bootstrap_state rejects 2.0.0 against active 2.0.1!
            mgr_chk = inst_mgr.create_official_install_manager(dd, public_key=pub, production=True, allow_loopback_urls=True)
            with mock.patch.dict(repo_identity.PINNED_RELEASE_PUBLIC_KEYS, {"maya-v2-release-2026": pub.hex()}, clear=False):
                with self.assertRaises(inst_mgr.InstallError):
                    mgr_chk.commit_staged_bootstrap_state(
                        {"selection_path": ps.config_dir / "selected_model.json", "selection_doc": {"model_id": "qwen4moe"}},
                        expected_core_version="2.0.0",
                        require_active_release=True,
                    )
            self.assertFalse((ps.config_dir / "selected_model.json").exists())

            # Matching --core-version 2.0.1 succeeds on local reuse!
            with mock.patch.dict(repo_identity.PINNED_RELEASE_PUBLIC_KEYS, {"maya-v2-release-2026": pub.hex()}, clear=False):
                res_match = bootstrap.BootstrapRunner(ps).run(
                    bootstrap.BootstrapOptions(
                        data_dir=dd,
                        paths=ps,
                        model_dir=qwen_dir,
                        packs=("cuda13",),
                        version="2.0.1",
                        public_key=pub,
                        production=True,
                        allow_loopback_urls=True,
                        probe_binary=False,
                    )
                )
            self.assertTrue(res_match.ok, res_match.error)
            self.assertEqual(res_match.active_version, "2.0.1")

            # (3) Library-only first import (NO active release): explicit catalogue --model family mismatch rejected!
            dd_lib = root / "dd_lib_only"
            rc_bad_fam = cli.main(
                ["setup", "--model-dir", str(qwen_dir), "--model", "nemochonk", "--data-dir", str(dd_lib)]
            )
            self.assertNotEqual(rc_bad_fam, 0, "M1: Qwen file must not be stored under --model nemochonk")
            self.assertFalse((dd_lib / "library.json").exists())
            with self.assertRaises(inst_mgr.ModelImportError):
                inst_mgr.import_model_dir(dd_lib, qwen_dir, model_id="mistral-5-nano")
            self.assertFalse((dd_lib / "library.json").exists())

            # Matching catalogue --model qwen4moe succeeds on library-only first import (no active release)!
            rc_ok_fam = cli.main(
                ["setup", "--model-dir", str(qwen_dir), "--model", "qwen4moe", "--data-dir", str(dd_lib)]
            )
            self.assertEqual(rc_ok_fam, 0)
            lib_doc = json.loads((dd_lib / "library.json").read_text(encoding="utf-8"))
            self.assertIn("qwen4moe", lib_doc["models"])
            self.assertEqual(lib_doc["models"]["qwen4moe"]["model_identity"]["canonical_family"], "qwen4moe")

    def test_r8_r74_wizard_dry_run_zero_writes_on_pending_journals(self) -> None:
        """R7-4 [P0]: `maya wizard --dry-run --model-dir DIR` must NEVER call mutating get_active_release()
        or reconcile pending journals, covering BOTH:
        (a) a completed journal awaiting cleanup, and
        (b) a partially rolled-back transaction,
        proving byte-for-byte preservation of every file, directory, and journal."""
        def _snapshot_tree(base: Path) -> Tuple[List[str], Dict[str, bytes]]:
            dirs: List[str] = []
            files: Dict[str, bytes] = {}
            for p in sorted(base.rglob("*")):
                rel = p.relative_to(base).as_posix()
                if p.is_dir():
                    dirs.append(rel)
                elif p.is_file():
                    files[rel] = p.read_bytes()
            return dirs, files

        with tempfile.TemporaryDirectory(prefix="maya-r8-r74-") as td:
            root = Path(td)
            b = self._build_r7_test_bundles(root, version="2.0.0")
            pub = b["pub"]
            qwen_dir = root / "qwen_r74"
            _make_gguf(qwen_dir / "Qwen4-35B-A3B-UD-IQ4_XS.gguf", arch="qwen4exp", name="Qwen4")

            # (a) Completed journal awaiting cleanup (active_release.json and target match new_sha256, journal still present).
            dd_a = root / "dd_r74_completed"
            ps_a = maya_paths.resolve_paths(data_dir=dd_a)
            with mock.patch.dict(repo_identity.PINNED_RELEASE_PUBLIC_KEYS, {"maya-v2-release-2026": pub.hex()}, clear=False):
                res_a0 = bootstrap.run_headless_bootstrap(
                    bootstrap.BootstrapOptions(
                        data_dir=dd_a,
                        paths=ps_a,
                        from_bundle=b["bundle_bi"],
                        public_key=pub,
                        production=True,
                        allow_loopback_urls=True,
                        probe_binary=False,
                    )
                )
            self.assertTrue(res_a0.ok, res_a0.error)
            active_bytes_a = (dd_a / "active_release.json").read_bytes()
            target_a = ps_a.config_dir / "selected_model.json"
            target_a.parent.mkdir(parents=True, exist_ok=True)
            new_sel_bytes = b'{"model_id": "qwen4", "schema": 1}\n'
            target_a.write_bytes(new_sel_bytes)
            completed_journal = {
                "schema": 1,
                "tx_id": "tx-r74-completed",
                "phase": "commit",
                "started_at": "2026-12-29T22:00:00Z",
                "active_release_path": str(dd_a / "active_release.json"),
                "active_existed": True,
                "active_prev_b64": base64.b64encode(active_bytes_a).decode("ascii"),
                "active_prev_sha256": crypto.sha256_bytes(active_bytes_a),
                "active_expected_sha256": crypto.sha256_bytes(active_bytes_a),
                "replaced_paths": [str(target_a)],
                "targets": [
                    {
                        "path": str(target_a),
                        "existed": False,
                        "prev_b64": None,
                        "prev_sha256": None,
                        "new_sha256": crypto.sha256_bytes(new_sel_bytes),
                    }
                ],
            }
            (dd_a / inst_mgr.PENDING_COMMIT_FILENAME).write_text(json.dumps(completed_journal, indent=2), encoding="utf-8")
            snap_a_before = _snapshot_tree(dd_a)

            rc_a = launch.main(["wizard", "--dry-run", "--model-dir", str(qwen_dir), "--data-dir", str(dd_a), "--no-probe"])
            self.assertNotEqual(rc_a, 0, "R7-4: dry-run must report completed pending journal as incomplete")
            self.assertEqual(_snapshot_tree(dd_a), snap_a_before, "R7-4: dry-run mutated tree on completed journal!")

            # (b) Partially rolled-back transaction (phase='rollback', target still at new bytes awaiting restore).
            dd_b = root / "dd_r74_rollback"
            ps_b = maya_paths.resolve_paths(data_dir=dd_b)
            ps_b.ensure_dirs()
            target_b = ps_b.managed_configs_dir / "qwen4.json"
            prev_cfg_b = b'{"backend": "cuda", "model_id": "qwen4", "schema": 1}\n'
            new_cfg_b = b'{"backend": "cpu", "model_id": "qwen4", "schema": 1}\n'
            target_b.write_bytes(new_cfg_b)
            rb_journal = {
                "schema": 1,
                "tx_id": "tx-r74-rollback",
                "phase": "rollback",
                "started_at": "2026-12-29T22:01:00Z",
                "active_release_path": str(dd_b / "active_release.json"),
                "active_existed": False,
                "active_prev_b64": None,
                "active_prev_sha256": None,
                "active_expected_sha256": None,
                "replaced_paths": [str(target_b)],
                "targets": [
                    {
                        "path": str(target_b),
                        "existed": True,
                        "prev_b64": base64.b64encode(prev_cfg_b).decode("ascii"),
                        "prev_sha256": crypto.sha256_bytes(prev_cfg_b),
                        "new_sha256": crypto.sha256_bytes(new_cfg_b),
                        "mode": 0o600,
                        "target_kind": "managed_config",
                    }
                ],
            }
            (dd_b / inst_mgr.PENDING_COMMIT_FILENAME).write_text(json.dumps(rb_journal, indent=2), encoding="utf-8")
            snap_b_before = _snapshot_tree(dd_b)

            res_b = gui.run_wizard(
                bootstrap.BootstrapOptions(
                    data_dir=dd_b,
                    paths=ps_b,
                    model_dir=qwen_dir,
                    dry_run=True,
                    production=True,
                    probe_binary=False,
                ),
                headless=True,
            )
            self.assertFalse(res_b.ok, "R7-4: dry-run must report partially rolled-back journal as incomplete")
            self.assertEqual(res_b.mode, "dry_run")
            self.assertIn("pending", res_b.error.lower())
            self.assertEqual(_snapshot_tree(dd_b), snap_b_before, "R7-4: dry-run mutated tree on rollback journal!")

            # (c) Clean active release (no pending journal): dry-run succeeds with ZERO writes!
            (dd_a / inst_mgr.PENDING_COMMIT_FILENAME).unlink()
            snap_clean_before = _snapshot_tree(dd_a)
            with mock.patch.dict(repo_identity.PINNED_RELEASE_PUBLIC_KEYS, {"maya-v2-release-2026": pub.hex()}, clear=False):
                rc_clean = launch.main(["wizard", "--dry-run", "--model-dir", str(qwen_dir), "--data-dir", str(dd_a), "--no-probe"])
            self.assertEqual(rc_clean, 0)
            self.assertEqual(_snapshot_tree(dd_a), snap_clean_before)

    def test_r8_r53_saved_quant_change_after_confirm_before_worker_read(self) -> None:
        """R5-3 [P1]: Replace a confirmed saved Maya-S config with a valid Maya-L config for the same family
        AFTER confirmation click and BEFORE the worker reads it (even when saved quantisation was automatic).
        Worker must abort cleanly with mode='confirm_changed' and return to refreshed Maya-L estimate."""
        with tempfile.TemporaryDirectory(prefix="maya-r8-r53-") as td:
            root = Path(td)
            b = self._build_r7_test_bundles(root, version="2.0.0")
            pub = b["pub"]
            fake_disk = types.SimpleNamespace(total=200 * (1024 ** 3), used=10 * (1024 ** 3), free=190 * (1024 ** 3))
            pf_48_128 = bootstrap.SystemPreflight(
                platform_id=ri.current_platform_id(),
                os_name="Linux",
                arch="x86_64",
                cpu_count=8,
                ram_gb=128.0,
                free_disk_gb=190.0,
                data_dir=root / "dd_pf",
                writable=True,
                vram_gb=48.0,
                vram_detected=True,
            )

            w_dir = root / "nc_r53_saved"
            s_gguf = _make_gguf(w_dir / "Mistral-5-Nano-Maya-S.gguf", arch="nemochonk", name="NemoChonk")
            l_gguf = _make_gguf(w_dir / "Mistral-5-Nano-Maya-L.gguf", arch="nemochonk", name="NemoChonk")

            dd = root / "dd_r53"
            ps = maya_paths.resolve_paths(data_dir=dd)
            ps.ensure_dirs()
            cfg_p = ps.managed_configs_dir / "nemochonk.json"
            cfg_s_doc = {
                "schema": 1,
                "model_id": "nemochonk",
                "display_name": "NemoChonk",
                "model_path": str(s_gguf),
                "backend": "cuda",
                "gpus": [0],
                "quant": "Maya-S",
                "settings": {"ctx_max": 32768},
            }
            cfg_l_doc = {
                "schema": 1,
                "model_id": "nemochonk",
                "display_name": "NemoChonk",
                "model_path": str(l_gguf),
                "backend": "cuda",
                "gpus": [0],
                "quant": "Maya-L",
                "settings": {"ctx_max": 32768},
            }
            cfg_p.write_text(json.dumps(cfg_s_doc, indent=2), encoding="utf-8")
            if os.name != "nt":
                os.chmod(cfg_p, 0o600)

            wiz = gui.MayaSetupWizard(
                bootstrap.BootstrapOptions(
                    data_dir=dd,
                    paths=ps,
                    from_bundle=b["bundle_bi"],
                    model_id="nemochonk",
                    public_key=pub,
                    production=True,
                    allow_loopback_urls=True,
                    probe_binary=False,
                ),
                paths=ps,
            )
            st = wiz.init_wizard_state(pf_48_128)
            self.assertEqual(st["selected_quant_id"], "Maya-S")
            self.assertFalse(st["quant_overridden"], "saved quantisation is automatic")

            # Confirmation click builds submit options binding (model_id, saved_config_sha, effective_quant_id).
            run_opts, pre_err = wiz.prepare_submission(st, pf_48_128)
            self.assertIsNone(pre_err)
            self.assertIsNotNone(run_opts)
            self.assertIsNone(run_opts.quant_id, "automatic saved quant keeps quant_id=None")
            self.assertIsNotNone(run_opts.confirmed_saved_config)
            self.assertEqual(run_opts.confirmed_saved_config[0], "nemochonk")
            self.assertEqual(run_opts.confirmed_saved_config[2], "Maya-S")

            # AFTER confirmation click and BEFORE worker reads saved config, swap Maya-S -> valid Maya-L!
            cfg_p.write_text(json.dumps(cfg_l_doc, indent=2), encoding="utf-8")
            if os.name != "nt":
                os.chmod(cfg_p, 0o600)

            with (
                mock.patch.dict(repo_identity.PINNED_RELEASE_PUBLIC_KEYS, {"maya-v2-release-2026": pub.hex()}, clear=False),
                mock.patch.object(bootstrap, "_detect_ram_gb", return_value=128.0),
                mock.patch.object(bootstrap, "_detect_vram_gb", return_value=48.0),
                mock.patch("shutil.disk_usage", return_value=fake_disk),
            ):
                res_abort = wiz.runner.run(run_opts)
            self.assertFalse(res_abort.ok, "R5-3: worker must abort when saved Maya-S was replaced by Maya-L after click")
            self.assertEqual(res_abort.mode, "confirm_changed")
            self.assertFalse((dd / "active_release.json").exists(), "R5-3: nothing may be published on abort")
            self.assertFalse((ps.config_dir / "selected_model.json").exists())

            # Refreshing wizard state displays Maya-L for re-confirmation, and confirming Maya-L succeeds!
            wiz.sync_wizard_state(st, pf_48_128)
            self.assertEqual(st["selected_quant_id"], "Maya-L")
            self.assertEqual(st["row_fits"]["nemochonk"]["quant_id"], "Maya-L")
            with (
                mock.patch.dict(repo_identity.PINNED_RELEASE_PUBLIC_KEYS, {"maya-v2-release-2026": pub.hex()}, clear=False),
                mock.patch.object(bootstrap, "_detect_ram_gb", return_value=128.0),
                mock.patch.object(bootstrap, "_detect_vram_gb", return_value=48.0),
                mock.patch("shutil.disk_usage", return_value=fake_disk),
            ):
                res_ok = wiz.submit_wizard(st, pf_48_128)
            self.assertTrue(res_ok.ok, f"R5-3 re-confirmed Maya-L install failed: {res_ok.error}")
            sel_doc = json.loads((ps.config_dir / "selected_model.json").read_text(encoding="utf-8"))
            self.assertEqual(sel_doc["quant_id"], "Maya-L")

    def test_r8_r61_switched_model_backend_truth_and_unavailable_pack_inventory(self) -> None:
        """R6-1 [P1]:
        1) After live model switch to a target whose saved backend='cpu' has manual args=['--backend', 'cuda'],
           supervisor active_spec retains the final command and /health reports real backend='cuda' (so
           `maya launch --model <switched> --cpu` rejects reuse). Rollback also preserves real backend.
        2) Exact versioned pack reuse (cuda12, cuda13, hip-rocm7) is refused whenever installed pack
           inventory is unavailable."""
        with tempfile.TemporaryDirectory(prefix="maya-r8-r61-") as td:
            root = Path(td)
            b = self._build_r7_test_bundles(root, version="2.0.0")
            pub = b["pub"]
            qwen_dir = root / "qwen_sw"
            qwen_f = _make_gguf(qwen_dir / "Qwen4-35B-A3B-UD-IQ4_XS.gguf", arch="qwen4exp", name="Qwen4")
            nc_dir = root / "nc_sw"
            nc_f = _make_gguf(nc_dir / "Mistral-5-Nano-Maya-L.gguf", arch="nemochonk", name="NemoChonk")

            dd = root / "dd_r61_sw"
            ps = maya_paths.resolve_paths(data_dir=dd)
            with mock.patch.dict(repo_identity.PINNED_RELEASE_PUBLIC_KEYS, {"maya-v2-release-2026": pub.hex()}, clear=False):
                res_init = bootstrap.run_headless_bootstrap(
                    bootstrap.BootstrapOptions(
                        data_dir=dd,
                        paths=ps,
                        from_bundle=b["bundle_bi"],
                        model_id="qwen4",
                        model_dir=qwen_dir,
                        backend="cuda",
                        public_key=pub,
                        production=True,
                        allow_loopback_urls=True,
                        probe_binary=False,
                    )
                )
            self.assertTrue(res_init.ok, res_init.error)

            # Create second model config with saved backend="cpu" AND manual args=["--backend", "cuda"].
            nc_cfg_p = ps.managed_configs_dir / "nemochonk.json"
            nc_cfg_p.write_text(
                json.dumps(
                    {
                        "schema": 1,
                        "model_id": "nemochonk",
                        "display_name": "NemoChonk",
                        "model_path": str(nc_f),
                        "import_root": str(nc_dir.resolve()),
                        "backend": "cpu",
                        "args": ["--backend", "cuda"],
                        "quant": "Maya-L",
                        "settings": {"ctx_max": 32768},
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )
            if os.name != "nt":
                os.chmod(nc_cfg_p, 0o600)

            class _SwitchFakeEngine:
                def __init__(self, spec: cli.LaunchSpec, *, fail_start: bool = False) -> None:
                    self.spec = spec
                    self._base_command = list(spec.command)
                    self.info: Dict[str, Any] = {"model": spec.model_id}
                    self.is_running = False
                    self.pid: Optional[int] = None
                    self.handshake: Any = None
                    self._fail_start = fail_start

                def build_command(self) -> List[str]:
                    return list(self._base_command)

                def start(self) -> Any:
                    if self._fail_start:
                        raise RuntimeError("simulated switch failure for rollback check")
                    self.is_running = True
                    self.pid = os.getpid()
                    self.handshake = types.SimpleNamespace(ready=True, max_context=32768, info={"model": self.spec.model_id})
                    return self.handshake

                def health(self) -> Dict[str, Any]:
                    return {
                        "running": self.is_running,
                        "status": "ok" if self.is_running else "stopped",
                        "max_context": 32768,
                        "parallel": 1,
                        "active_slots": 0,
                    }

                def cancel(self, _rid: int) -> None:
                    return None

                def close(self) -> None:
                    self.is_running = False
                    self.pid = None

            fail_next: Dict[str, Optional[str]] = {"model": None}

            def _mk_sw_engine(spec: cli.LaunchSpec, **_kw: Any) -> _SwitchFakeEngine:
                should_fail = bool(fail_next["model"] and spec.model_id == fail_next["model"])
                if should_fail:
                    fail_next["model"] = None
                return _SwitchFakeEngine(spec, fail_start=should_fail)

            def _mk_tok(_mp: Any, *, eos_ids: Sequence[int] = (), **_kw: Any) -> Any:
                return http_server.SimpleTokenizer(vocab={5: "ok"}, eos_ids=tuple(eos_ids) or (2,))

            checks: Dict[str, Any] = {}

            def _on_live(srv: Any, _url: str, lock: launch.InstanceLock) -> None:
                # 1. Switch to nemochonk (backend='cpu', args=['--backend', 'cuda'])
                sw_out = srv.models_controller.switch_model({"file": "nemochonk.json"})
                checks["sw_out"] = sw_out
                checks["spec_cmd"] = srv.supervisor.active_spec.command
                checks["spec_be"] = srv.supervisor.active_spec.effective_backend
                h_after_sw = launch.probe_maya_http_health(
                    "127.0.0.1",
                    srv.bound_port,
                    expected_token=lock.token,
                    expected_pid=os.getpid(),
                    require_ui_ready=True,
                    require_model_loaded=True,
                )
                checks["h_after_sw"] = h_after_sw
                # Launch requesting --cpu MUST reject reuse because real running backend is cuda!
                checks["reuse_cpu"] = launch.run_launch(
                    paths=ps,
                    host="127.0.0.1",
                    port=srv.bound_port,
                    model_id="nemochonk",
                    backend="cpu",
                    allow_cpu=True,
                    open_browser=False,
                    production=True,
                    probe_binary=False,
                )
                # Launch requesting --backend cuda MUST accept reuse!
                checks["reuse_cuda"] = launch.run_launch(
                    paths=ps,
                    host="127.0.0.1",
                    port=srv.bound_port,
                    model_id="nemochonk",
                    backend="cuda",
                    allow_cpu=False,
                    open_browser=False,
                    production=True,
                    probe_binary=False,
                )
                # 2. Failed switch back to qwen4moe rolls back to nemochonk and STILL reports backend='cuda'!
                fail_next["model"] = "qwen4moe"
                try:
                    srv.models_controller.switch_model({"file": "qwen4moe.json"})
                except Exception:
                    pass
                fail_next["model"] = None
                checks["h_after_rb"] = launch.probe_maya_http_health(
                    "127.0.0.1",
                    srv.bound_port,
                    expected_token=lock.token,
                    expected_pid=os.getpid(),
                    require_ui_ready=True,
                    require_model_loaded=True,
                )
                # 3. Exact versioned pack reuse when installed inventory is unavailable MUST be refused!
                with mock.patch.object(launch, "verify_active_installation", return_value=None):
                    checks["reuse_cuda13_no_inv"] = launch.run_launch(
                        paths=ps,
                        host="127.0.0.1",
                        port=srv.bound_port,
                        model_id="nemochonk",
                        backend="cuda13",
                        allow_cpu=False,
                        open_browser=False,
                        production=True,
                        probe_binary=False,
                    )
                    checks["reuse_cuda12_no_inv"] = launch.run_launch(
                        paths=ps,
                        host="127.0.0.1",
                        port=srv.bound_port,
                        model_id="nemochonk",
                        backend="cuda12",
                        allow_cpu=False,
                        open_browser=False,
                        production=True,
                        probe_binary=False,
                    )

            free_p = launch.find_available_port("127.0.0.1", 19380)
            with (
                mock.patch.dict(repo_identity.PINNED_RELEASE_PUBLIC_KEYS, {"maya-v2-release-2026": pub.hex()}, clear=False),
                mock.patch.object(cli, "create_engine_from_launch_spec", side_effect=_mk_sw_engine),
                mock.patch.object(cli, "_load_tokenizer_for_model", side_effect=_mk_tok),
            ):
                out_live = launch.run_launch(
                    paths=ps,
                    host="127.0.0.1",
                    port=free_p,
                    open_browser=False,
                    production=True,
                    probe_binary=False,
                    on_server_ready=_on_live,
                )
            self.assertTrue(out_live.ok, out_live.error)
            self.assertTrue(checks["spec_cmd"], "R6-1: switched active_spec must retain final engine command")
            self.assertEqual(checks["spec_be"], "cuda")
            self.assertEqual((checks["h_after_sw"] or {}).get("backend"), "cuda")
            self.assertEqual((checks["h_after_sw"] or {}).get("backend_config"), "cpu")
            self.assertFalse(checks["reuse_cpu"].ok, "R6-1: --cpu must NOT reuse a switched CUDA engine")
            self.assertTrue(checks["reuse_cuda"].ok and checks["reuse_cuda"].reused_existing)
            self.assertEqual((checks["h_after_rb"] or {}).get("backend"), "cuda", "R6-1: rollback must preserve real backend")
            self.assertFalse(checks["reuse_cuda13_no_inv"].ok, "R6-1: cuda13 reuse must fail when inventory unavailable")
            self.assertFalse(checks["reuse_cuda12_no_inv"].ok, "R6-1: cuda12 reuse must fail when inventory unavailable")
            # Direct helper check for versioned HIP pack with unavailable inventory!
            ok_hip, reason_hip = launch._running_backend_satisfies_override(
                "hip-rocm7", {"backend": "hip", "backend_config": "hip"}, active_packs=None
            )
            self.assertFalse(ok_hip)
            self.assertIn("unavailable", reason_hip.lower())

    def test_r8_r65_off_thread_install_validation_broad_path_and_dir_budget(self) -> None:
        """R6-5 [P1]:
        1) Install runs ZERO synchronous folder walks on the Tk/caller thread; final validation runs in a
           cancellable background worker and returns confirm_changed to Tk without publishing if changed.
        2) Broad-path guard (filesystem root / home) stays intact at Install time (zero walks).
        3) Entry budget counts directories as well as filenames so broad directory trees cannot stall."""
        with tempfile.TemporaryDirectory(prefix="maya-r8-r65-") as td:
            root = Path(td)
            b = self._build_r7_test_bundles(root, version="2.0.0")
            pub = b["pub"]
            pf_24_64 = bootstrap.SystemPreflight(
                platform_id=ri.current_platform_id(),
                os_name="Linux",
                arch="x86_64",
                cpu_count=8,
                ram_gb=64.0,
                free_disk_gb=190.0,
                data_dir=root / "dd_pf",
                writable=True,
                vram_gb=24.0,
                vram_detected=True,
            )

            mdir = root / "r65_ptr"
            _make_gguf(mdir / "Mistral-5-Nano-Maya-S.gguf", arch="nemochonk", name="NemoChonk")
            _make_gguf(mdir / "Mistral-5-Nano-Maya-L.gguf", arch="nemochonk", name="NemoChonk")
            (mdir / ".gguf_file").write_text("Mistral-5-Nano-Maya-S.gguf\n", encoding="utf-8")

            dd = root / "dd_r65"
            ps = maya_paths.resolve_paths(data_dir=dd)
            wiz = gui.MayaSetupWizard(
                bootstrap.BootstrapOptions(
                    data_dir=dd,
                    paths=ps,
                    from_bundle=b["bundle_bi"],
                    model_id="nemochonk",
                    model_dir=mdir,
                    backend="cuda",
                    public_key=pub,
                    production=True,
                    allow_loopback_urls=True,
                    probe_binary=False,
                ),
                paths=ps,
            )
            st = wiz.init_wizard_state(pf_24_64)
            self.assertEqual(st["selected_quant_id"], "Maya-S")
            # Change pointer to Maya-L before clicking Install!
            (mdir / ".gguf_file").write_text("Mistral-5-Nano-Maya-L.gguf\n", encoding="utf-8")

            caller_tid = threading.get_ident()
            walk_tids: List[int] = []
            real_scandir = os.scandir

            def _spy_scandir(*a: Any, **kw: Any) -> Any:
                walk_tids.append(threading.get_ident())
                return real_scandir(*a, **kw)

            val_failed_ev = threading.Event()
            val_failed_box: List[Tuple[Dict[str, Any], bootstrap.BootstrapResult]] = []
            done_box: List[bootstrap.BootstrapResult] = []
            runner_called = {"count": 0}

            def _on_val_fail(updated_st: Dict[str, Any], err_res: bootstrap.BootstrapResult) -> None:
                val_failed_box.append((updated_st, err_res))
                val_failed_ev.set()

            with (
                mock.patch("os.scandir", side_effect=_spy_scandir),
                mock.patch.object(wiz.runner, "run", side_effect=lambda *a, **k: runner_called.__setitem__("count", runner_called["count"] + 1)),
            ):
                th = wiz.start_install_async(
                    st,
                    pf_24_64,
                    confirmed_snapshot=wiz.snapshot_displayed_confirmation(st),
                    on_validation_failed=_on_val_fail,
                    on_done=done_box.append,
                )
                # ZERO synchronous scans on caller thread!
                self.assertTrue(val_failed_ev.wait(timeout=5.0), "R6-5: off-thread Install validation timed out")
                th.join(timeout=5.0)
            self.assertNotIn(caller_tid, walk_tids, "R6-5: Install must run ZERO synchronous os.scandir calls on Tk thread")
            self.assertTrue(len(walk_tids) >= 1, "R6-5: worker thread must perform the validation scan")
            self.assertEqual(runner_called["count"], 0, "R6-5: runner must NOT publish when display changed")
            self.assertEqual(len(val_failed_box), 1)
            self.assertEqual(val_failed_box[0][1].mode, "confirm_changed")
            self.assertEqual(val_failed_box[0][0]["selected_quant_id"], "Maya-L")

            # (2) Broad-path guard stays intact on Install (root and home rejected with ZERO scans!).
            for broad in (Path(Path.home().anchor or "/"), Path.home()):
                st_broad = wiz.init_wizard_state(pf_24_64, skip_folder_scan=True)
                st_broad["model_dir"] = str(broad)
                broad_walks: List[Any] = []
                with mock.patch("os.scandir", side_effect=lambda *a, **k: broad_walks.append(a)):
                    opts_b, err_b = wiz.prepare_submission(st_broad, pf_24_64)
                self.assertIsNone(opts_b)
                self.assertIsNotNone(err_b)
                self.assertEqual(err_b.mode, "config")
                self.assertIn("too broad", err_b.error.lower())
                self.assertEqual(len(broad_walks), 0, f"R6-5: broad path {broad} must never be scanned at Install")

            # (3) Directory entries count against max_entries budget!
            many_dirs = root / "many_empty_dirs"
            many_dirs.mkdir()
            for i in range(60):
                (many_dirs / f"sub_{i:03d}").mkdir()
            scan_capped = gui.MayaSetupWizard.scan_model_dir_once(many_dirs, max_entries=25)
            self.assertTrue(scan_capped["truncated"], "R6-5: directory count exceeding max_entries must truncate")
            self.assertTrue(scan_capped["incomplete"])
            self.assertTrue(scan_capped["entry_capped"])

    def test_r8_r71_neutral_folder_collisions_distinct_library_keys_both_orders(self) -> None:
        """R7-1 [P1]: Import neutral folders A/weights (Qwen) and B/weights (NemoChonk) WITHOUT --model
        in BOTH orders; verify distinct stable library keys, idempotent re-import, and that BOTH
        explicit launches pass _reverify_model_shards_on_reuse."""
        with tempfile.TemporaryDirectory(prefix="maya-r8-r71-") as td:
            root = Path(td)
            b = self._build_r7_test_bundles(root, version="2.0.0")
            pub = b["pub"]

            dir_a = root / "A" / "weights"
            _make_gguf(dir_a / "Qwen4-35B-A3B-UD-IQ4_XS.gguf", arch="qwen4exp", name="Qwen4")
            dir_b = root / "B" / "weights"
            _make_gguf(dir_b / "Mistral-5-Nano-Maya-L.gguf", arch="nemochonk", name="NemoChonk")

            for order_name, first_dir, second_dir in (
                ("qwen_then_nc", dir_a, dir_b),
                ("nc_then_qwen", dir_b, dir_a),
            ):
                dd = root / f"dd_r71_{order_name}"
                ps = maya_paths.resolve_paths(data_dir=dd)
                with mock.patch.dict(repo_identity.PINNED_RELEASE_PUBLIC_KEYS, {"maya-v2-release-2026": pub.hex()}, clear=False):
                    r1 = bootstrap.run_headless_bootstrap(
                        bootstrap.BootstrapOptions(
                            data_dir=dd,
                            paths=ps,
                            from_bundle=b["bundle_bi"],
                            model_dir=first_dir,
                            backend="cuda",
                            public_key=pub,
                            production=True,
                            allow_loopback_urls=True,
                            probe_binary=False,
                        )
                    )
                    self.assertTrue(r1.ok, f"{order_name} import 1 failed: {r1.error}")
                    r2 = bootstrap.run_headless_bootstrap(
                        bootstrap.BootstrapOptions(
                            data_dir=dd,
                            paths=ps,
                            model_dir=second_dir,
                            backend="cuda",
                            public_key=pub,
                            production=True,
                            allow_loopback_urls=True,
                            probe_binary=False,
                        )
                    )
                    self.assertTrue(r2.ok, f"{order_name} import 2 failed: {r2.error}")

                lib_doc = json.loads(ps.library_file.read_text(encoding="utf-8"))
                models_map = lib_doc["models"]
                self.assertEqual(len(models_map), 2, f"{order_name}: both neutral folders must have distinct library keys")

                q_cfg = json.loads((ps.managed_configs_dir / "qwen4moe.json").read_text(encoding="utf-8"))
                nc_cfg = json.loads((ps.managed_configs_dir / "nemochonk.json").read_text(encoding="utf-8"))
                self.assertNotEqual(q_cfg["library_id"], nc_cfg["library_id"])
                self.assertIn(q_cfg["library_id"], models_map)
                self.assertIn(nc_cfg["library_id"], models_map)
                self.assertEqual(Path(models_map[q_cfg["library_id"]]["path"]).resolve(), dir_a.resolve())
                self.assertEqual(Path(models_map[nc_cfg["library_id"]]["path"]).resolve(), dir_b.resolve())

                # Both explicit launches pass saved selection & shard reverification!
                _q_mid, _q_p, q_state = launch._load_saved_model_selection(ps, requested_model_id="qwen4moe")
                _n_mid, _n_p, n_state = launch._load_saved_model_selection(ps, requested_model_id="nemochonk")
                self.assertEqual(q_state, "ok", f"{order_name}: explicit qwen4moe launch must succeed")
                self.assertEqual(n_state, "ok", f"{order_name}: explicit nemochonk launch must succeed")

                # Re-importing second_dir reuses its exact stable key without creating a 3rd key!
                with mock.patch.dict(repo_identity.PINNED_RELEASE_PUBLIC_KEYS, {"maya-v2-release-2026": pub.hex()}, clear=False):
                    r2_again = bootstrap.run_headless_bootstrap(
                        bootstrap.BootstrapOptions(
                            data_dir=dd,
                            paths=ps,
                            model_dir=second_dir,
                            backend="cuda",
                            public_key=pub,
                            production=True,
                            allow_loopback_urls=True,
                            probe_binary=False,
                        )
                    )
                self.assertTrue(r2_again.ok, r2_again.error)
                lib_after = json.loads(ps.library_file.read_text(encoding="utf-8"))
                self.assertEqual(set(lib_after["models"].keys()), set(models_map.keys()))

    @unittest.skipIf(os.name == "nt", "POSIX file mode 0o600 check")
    def test_r8_r73_posix_0600_on_journal_live_undo_and_crash_recovery(self) -> None:
        """R7-3 [P1]: Under umask 0o002 on POSIX, verify:
        1) .pending_commit.json transaction journal is written with 0o600 permissions.
        2) Live undo restores the managed config with 0o600 permissions AND next launch + MCP trust check succeed.
        3) Crash recovery restores the managed config with 0o600 permissions AND next launch + MCP trust check succeed."""
        import stat as _stat

        with tempfile.TemporaryDirectory(prefix="maya-r8-r73-") as td:
            root = Path(td)
            b = self._build_r7_test_bundles(root, version="2.0.0")
            pub = b["pub"]
            nc_dir = root / "nc_r73"
            _make_gguf(nc_dir / "Mistral-5-Nano-Maya-L.gguf", arch="nemochonk", name="NemoChonk")

            dd = root / "dd_r73"
            ps = maya_paths.resolve_paths(data_dir=dd)
            with mock.patch.dict(repo_identity.PINNED_RELEASE_PUBLIC_KEYS, {"maya-v2-release-2026": pub.hex()}, clear=False):
                res_init = bootstrap.run_headless_bootstrap(
                    bootstrap.BootstrapOptions(
                        data_dir=dd,
                        paths=ps,
                        from_bundle=b["bundle_bi"],
                        model_id="nemochonk",
                        quant_id="Maya-L",
                        model_dir=nc_dir,
                        backend="cuda",
                        public_key=pub,
                        production=True,
                        allow_loopback_urls=True,
                        probe_binary=False,
                    )
                )
            self.assertTrue(res_init.ok, res_init.error)
            cfg_p = ps.managed_configs_dir / "nemochonk.json"
            sel_p = ps.config_dir / "selected_model.json"

            # Add an MCP section to the owner-only config so C7 trust enforcement is exercised too!
            orig_doc = json.loads(cfg_p.read_text(encoding="utf-8"))
            orig_doc["mcp_servers"] = {"local_tool": {"url": "http://127.0.0.1:9205/mcp", "allow_loopback": True}}
            orig_bytes = (json.dumps(orig_doc, indent=2, sort_keys=True) + "\n").encode("utf-8")
            cfg_p.write_bytes(orig_bytes)
            os.chmod(cfg_p, 0o600)

            old_umask = os.umask(0o002)
            try:
                # (1) & (2) Live undo under umask 0o002: fail selection write AFTER config write succeeds;
                # capture journal mode while live and verify live undo restores 0o600 + bytes + next launch!
                observed_journal_modes: List[int] = []
                real_atomic_write = inst_mgr.atomic_write_bytes
                fail_sel = {"armed": True}

                def _spy_atomic_write(path: Any, data: bytes, **kw: Any) -> None:
                    p = Path(path)
                    if p == sel_p and fail_sel["armed"]:
                        fail_sel["armed"] = False
                        jp = dd / inst_mgr.PENDING_COMMIT_FILENAME
                        if jp.is_file():
                            observed_journal_modes.append(_stat.S_IMODE(jp.lstat().st_mode))
                        raise OSError("simulated selection write failure to trigger live undo")
                    return real_atomic_write(path, data, **kw)

                mgr = inst_mgr.create_official_install_manager(dd, public_key=pub, production=True, allow_loopback_urls=True)
                new_doc = dict(orig_doc)
                new_doc["backend"] = "cpu"
                new_doc.pop("gpus", None)
                staged_live = {
                    "config_path": cfg_p,
                    "config_doc": new_doc,
                    "expected_config_sha": crypto.sha256_bytes(orig_bytes),
                    "selection_path": sel_p,
                    "selection_doc": {"schema": 1, "model_id": "nemochonk", "config_file": "nemochonk.json", "quant_id": "Maya-L"},
                    "expected_selection_sha": crypto.sha256_bytes(sel_p.read_bytes()),
                }
                with (
                    mock.patch.dict(repo_identity.PINNED_RELEASE_PUBLIC_KEYS, {"maya-v2-release-2026": pub.hex()}, clear=False),
                    mock.patch.object(inst_mgr, "atomic_write_bytes", side_effect=_spy_atomic_write),
                ):
                    with self.assertRaises(OSError):
                        mgr.commit_staged_bootstrap_state(staged_live, require_active_release=True)

                self.assertEqual(observed_journal_modes, [0o600], "R7-3: transaction journal must have 0o600 mode")
                self.assertEqual(cfg_p.read_bytes(), orig_bytes)
                self.assertEqual(_stat.S_IMODE(cfg_p.lstat().st_mode), 0o600, "R7-3: live undo must restore 0o600 mode")
                # Next launch + MCP config trust check pass!
                mcp_after_live = config_store.extract_mcp_config_from_raw_config_file(cfg_p)
                self.assertIsNotNone(mcp_after_live)
                with mock.patch.dict(repo_identity.PINNED_RELEASE_PUBLIC_KEYS, {"maya-v2-release-2026": pub.hex()}, clear=False):
                    dry_live = launch.run_launch(paths=ps, open_browser=False, dry_run=True, production=True, probe_binary=False)
                self.assertTrue(dry_live.ok, f"R7-3: launch failed after live undo: {dry_live.error}")

                # (3) Crash recovery under umask 0o002: write journal + mutated config simulating crash before selection write!
                new_bytes = (json.dumps(new_doc, indent=2, sort_keys=True) + "\n").encode("utf-8")
                cfg_p.write_bytes(new_bytes)
                os.chmod(cfg_p, 0o600)
                with mgr._locked():
                    mgr._write_pending_commit_journal_locked(
                        targets=[(cfg_p, orig_bytes, crypto.sha256_bytes(new_bytes), 0o600)],
                        phase="rollback",
                    )
                jp = dd / inst_mgr.PENDING_COMMIT_FILENAME
                self.assertEqual(_stat.S_IMODE(jp.lstat().st_mode), 0o600, "R7-3: crash journal must be 0o600")
                recovered = mgr.reconcile_pending_commit()
                self.assertTrue(recovered)
                self.assertFalse(jp.exists())
                self.assertEqual(cfg_p.read_bytes(), orig_bytes)
                self.assertEqual(_stat.S_IMODE(cfg_p.lstat().st_mode), 0o600, "R7-3: crash recovery must restore 0o600 mode")
                mcp_after_crash = config_store.extract_mcp_config_from_raw_config_file(cfg_p)
                self.assertIsNotNone(mcp_after_crash)
                with mock.patch.dict(repo_identity.PINNED_RELEASE_PUBLIC_KEYS, {"maya-v2-release-2026": pub.hex()}, clear=False):
                    dry_crash = launch.run_launch(paths=ps, open_browser=False, dry_run=True, production=True, probe_binary=False)
                self.assertTrue(dry_crash.ok, f"R7-3: launch failed after crash recovery: {dry_crash.error}")
            finally:
                os.umask(old_umask)

    def test_r8_l4_standalone_quant_rejection_and_versioned_backend_matching(self) -> None:
        """L4 [P2]:
        1) Standalone `setup --quant maya-l` (no --model / --model-dir) is rejected cleanly in BOTH Tk
           (without falling through to automatic headless fallback) and headless modes.
        2) Versioned --backend cuda13 is accepted when cuda13 is installed (storing vendor 'cuda' in
           the model config), while --backend cuda12 is rejected when only cuda13 is installed."""
        with tempfile.TemporaryDirectory(prefix="maya-r8-l4-") as td:
            root = Path(td)
            b = self._build_r7_test_bundles(root, version="2.0.0")
            pub = b["pub"]
            dd = root / "dd_l4"
            ps = maya_paths.resolve_paths(data_dir=dd)

            # (1a) Headless standalone --quant maya-l rejected cleanly (nothing installed)!
            headless_called = {"count": 0}
            real_headless = gui.run_headless_bootstrap

            def _spy_headless(*a: Any, **kw: Any) -> Any:
                headless_called["count"] += 1
                return real_headless(*a, **kw)

            with mock.patch.object(gui, "run_headless_bootstrap", side_effect=_spy_headless):
                res_hl = gui.run_wizard(
                    bootstrap.BootstrapOptions(
                        data_dir=dd,
                        paths=ps,
                        from_bundle=b["bundle_bi"],
                        quant_id="maya-l",
                        public_key=pub,
                        production=True,
                        allow_loopback_urls=True,
                        probe_binary=False,
                    ),
                    headless=True,
                )
            self.assertFalse(res_hl.ok, "L4: standalone --quant maya-l must fail in headless mode")
            self.assertEqual(res_hl.mode, "catalog")
            self.assertEqual(headless_called["count"], 0)
            self.assertFalse((dd / "active_release.json").exists())

            # (1b) Tk mode standalone --quant maya-l rejected cleanly AND validation errors inside run_tk
            #      must NEVER fall through to automatic headless fallback!
            with (
                mock.patch.object(gui, "has_gui_display", return_value=True),
                mock.patch.object(gui, "run_headless_bootstrap", side_effect=_spy_headless),
            ):
                res_tk = gui.run_wizard(
                    bootstrap.BootstrapOptions(
                        data_dir=dd,
                        paths=ps,
                        from_bundle=b["bundle_bi"],
                        quant_id="maya-l",
                        public_key=pub,
                        production=True,
                        allow_loopback_urls=True,
                        probe_binary=False,
                    ),
                    headless=False,
                )
            self.assertFalse(res_tk.ok, "L4: standalone --quant maya-l must fail in Tk mode")
            self.assertEqual(res_tk.mode, "catalog")
            self.assertEqual(headless_called["count"], 0, "L4: Tk validation error must not fall back to headless")

            # Also verify ValueError raised inside run_tk() does NOT fall through to headless!
            with (
                mock.patch.object(gui, "has_gui_display", return_value=True),
                mock.patch.object(gui.MayaSetupWizard, "run_tk", side_effect=ValueError("bad quant")),
                mock.patch.object(gui, "run_headless_bootstrap", side_effect=_spy_headless),
            ):
                res_tk_val = gui.run_wizard(
                    bootstrap.BootstrapOptions(
                        data_dir=dd,
                        paths=ps,
                        from_bundle=b["bundle_bi"],
                        model_id="qwen4",
                        public_key=pub,
                        production=True,
                        allow_loopback_urls=True,
                        probe_binary=False,
                    ),
                    headless=False,
                )
            self.assertFalse(res_tk_val.ok)
            self.assertEqual(res_tk_val.mode, "catalog")
            self.assertEqual(headless_called["count"], 0)

            # Direct BootstrapRunner.run with standalone quant_id="maya-l" also fails closed!
            res_direct = bootstrap.BootstrapRunner(ps).run(
                bootstrap.BootstrapOptions(
                    data_dir=dd,
                    paths=ps,
                    from_bundle=b["bundle_bi"],
                    quant_id="maya-l",
                    public_key=pub,
                    production=True,
                    allow_loopback_urls=True,
                    probe_binary=False,
                )
            )
            self.assertFalse(res_direct.ok)
            self.assertEqual(res_direct.mode, "catalog")

            # (2) Versioned --backend cuda13 accepted when cuda13 is installed, and writes vendor 'cuda' to config!
            nc_dir = root / "nc_l4"
            _make_gguf(nc_dir / "Mistral-5-Nano-Maya-L.gguf", arch="nemochonk", name="NemoChonk")
            with mock.patch.dict(repo_identity.PINNED_RELEASE_PUBLIC_KEYS, {"maya-v2-release-2026": pub.hex()}, clear=False):
                res_c12 = bootstrap.run_headless_bootstrap(
                    bootstrap.BootstrapOptions(
                        data_dir=dd,
                        paths=ps,
                        from_bundle=b["bundle_bi"],
                        model_id="nemochonk",
                        quant_id="maya-l",
                        model_dir=nc_dir,
                        backend="cuda12",
                        public_key=pub,
                        production=True,
                        allow_loopback_urls=True,
                        probe_binary=False,
                    )
                )
                self.assertFalse(res_c12.ok, "L4: --backend cuda12 must fail when only cuda13 is installed")
                self.assertIn("cuda12", res_c12.error.lower())

                res_c13 = bootstrap.run_headless_bootstrap(
                    bootstrap.BootstrapOptions(
                        data_dir=dd,
                        paths=ps,
                        from_bundle=b["bundle_bi"],
                        model_id="nemochonk",
                        quant_id="maya-l",
                        model_dir=nc_dir,
                        backend="cuda13",
                        public_key=pub,
                        production=True,
                        allow_loopback_urls=True,
                        probe_binary=False,
                    )
                )
            self.assertTrue(res_c13.ok, f"L4: --backend cuda13 failed when cuda13 installed: {res_c13.error}")
            cfg_l4 = json.loads((ps.managed_configs_dir / "nemochonk.json").read_text(encoding="utf-8"))
            self.assertEqual(cfg_l4["backend"], "cuda", "L4: versioned pack cuda13 must map to vendor 'cuda' in model config")

    def test_r8_r67_saved_cpu_checkbox_digest_scope_through_discovery_and_cli_cpu_independence(self) -> None:
        """R6-7 [P2]: Replacing a confirmed saved CPU config with a GPU config of the same family and
        quantisation DURING discovery must reject checkbox CPU consent (even without confirmed_saved_config),
        leaving the GPU config untouched, while explicit CLI --cpu remains independent."""
        with tempfile.TemporaryDirectory(prefix="maya-r8-r67-") as td:
            root = Path(td)
            b = self._build_r7_test_bundles(root, version="2.0.0")
            pub = b["pub"]
            fake_disk = types.SimpleNamespace(total=200 * (1024 ** 3), used=10 * (1024 ** 3), free=190 * (1024 ** 3))
            pf_24_64 = bootstrap.SystemPreflight(
                platform_id=ri.current_platform_id(),
                os_name="Linux",
                arch="x86_64",
                cpu_count=8,
                ram_gb=64.0,
                free_disk_gb=190.0,
                data_dir=root / "dd_pf",
                writable=True,
                vram_gb=24.0,
                vram_detected=True,
            )

            nc_f = _make_gguf(root / "nc_r67" / "Mistral-5-Nano-Maya-L.gguf", arch="nemochonk", name="NemoChonk")
            dd = root / "dd_r67"
            ps = maya_paths.resolve_paths(data_dir=dd)
            ps.ensure_dirs()
            cfg_p = ps.managed_configs_dir / "nemochonk.json"
            cpu_doc = {
                "schema": 1,
                "model_id": "nemochonk",
                "display_name": "NemoChonk",
                "model_path": str(nc_f),
                "backend": "cpu",
                "quant": "Maya-L",
                "settings": {"ctx_max": 32768},
            }
            gpu_doc = {
                "schema": 1,
                "model_id": "nemochonk",
                "display_name": "NemoChonk",
                "model_path": str(nc_f),
                "backend": "cuda",
                "gpus": [0],
                "quant": "Maya-L",
                "settings": {"ctx_max": 32768},
            }
            cfg_p.write_text(json.dumps(cpu_doc, indent=2), encoding="utf-8")
            if os.name != "nt":
                os.chmod(cfg_p, 0o600)

            wiz = gui.MayaSetupWizard(
                bootstrap.BootstrapOptions(
                    data_dir=dd,
                    paths=ps,
                    from_bundle=b["bundle_bi"],
                    model_id="nemochonk",
                    public_key=pub,
                    production=True,
                    allow_loopback_urls=True,
                    probe_binary=False,
                ),
                paths=ps,
            )
            st = wiz.init_wizard_state(pf_24_64)
            wiz.set_cpu_consent(st, True, pf_24_64)
            sub_opts = wiz.build_submit_options(st)
            self.assertIsNotNone(sub_opts.saved_cpu_consent_scope)
            self.assertEqual(sub_opts.saved_cpu_consent_scope[0], "nemochonk")

            # Strip confirmed_saved_config to prove saved_cpu_consent_scope enforces CPU-checkbox scope independently!
            opts_scope_only = dataclasses.replace(sub_opts, confirmed_saved_config=None)

            # Mutate saved CPU config -> GPU config (same family + same quant) DURING bundle inspection/discovery!
            real_inspect = inst_mgr.InstallManager.inspect_bundle_release_plan

            def _swap_during_discovery(self_mgr: Any, *a: Any, **kw: Any) -> Any:
                cfg_p.write_text(json.dumps(gpu_doc, indent=2), encoding="utf-8")
                if os.name != "nt":
                    os.chmod(cfg_p, 0o600)
                return real_inspect(self_mgr, *a, **kw)

            with (
                mock.patch.dict(repo_identity.PINNED_RELEASE_PUBLIC_KEYS, {"maya-v2-release-2026": pub.hex()}, clear=False),
                mock.patch.object(bootstrap, "_detect_ram_gb", return_value=64.0),
                mock.patch.object(bootstrap, "_detect_vram_gb", return_value=24.0),
                mock.patch("shutil.disk_usage", return_value=fake_disk),
                mock.patch.object(inst_mgr.InstallManager, "inspect_bundle_release_plan", autospec=True, side_effect=_swap_during_discovery),
            ):
                res_chk = wiz.runner.run(opts_scope_only)
            self.assertFalse(res_chk.ok, "R6-7: checkbox CPU consent must be rejected when saved CPU config became GPU during discovery")
            self.assertEqual(res_chk.mode, "confirm_changed")
            self.assertEqual(json.loads(cfg_p.read_text(encoding="utf-8"))["backend"], "cuda", "R6-7: GPU config must remain untouched")

            # Explicit CLI --cpu (saved_cpu_consent_scope=None, allow_cpu=True) remains completely independent!
            cfg_p.write_text(json.dumps(cpu_doc, indent=2), encoding="utf-8")
            if os.name != "nt":
                os.chmod(cfg_p, 0o600)
            cli_cpu_opts = bootstrap.BootstrapOptions(
                data_dir=dd,
                paths=ps,
                from_bundle=b["bundle_bi"],
                model_id="nemochonk",
                backend="cpu",
                allow_cpu=True,
                saved_cpu_consent_scope=None,
                public_key=pub,
                production=True,
                allow_loopback_urls=True,
                probe_binary=False,
            )
            with (
                mock.patch.dict(repo_identity.PINNED_RELEASE_PUBLIC_KEYS, {"maya-v2-release-2026": pub.hex()}, clear=False),
                mock.patch.object(bootstrap, "_detect_ram_gb", return_value=64.0),
                mock.patch.object(bootstrap, "_detect_vram_gb", return_value=24.0),
                mock.patch("shutil.disk_usage", return_value=fake_disk),
                mock.patch.object(inst_mgr.InstallManager, "inspect_bundle_release_plan", autospec=True, side_effect=_swap_during_discovery),
            ):
                res_cli = wiz.runner.run(cli_cpu_opts)
            self.assertTrue(res_cli.ok, f"R6-7: explicit CLI --cpu must stay independent: {res_cli.error}")
            self.assertEqual(json.loads(cfg_p.read_text(encoding="utf-8"))["backend"], "cpu")

    def test_r8_r72_direct_nested_pointer_resolution_and_incomplete_scan_guard(self) -> None:
        """R7-2 [P2]:
        1) A valid .gguf_file pointing to a/b/c/d/NemoChonk-Maya-L.gguf (depth > 3) resolves Maya-L directly
           and is NOT overwritten by fallback recommended Maya-S, installing Maya-L cleanly.
        2) Depth-pruned and entry-capped scans are flagged truncated/incomplete and NEVER bind fallback Maya-S."""
        with tempfile.TemporaryDirectory(prefix="maya-r8-r72-") as td:
            root = Path(td)
            b = self._build_r7_test_bundles(root, version="2.0.0")
            pub = b["pub"]
            fake_disk = types.SimpleNamespace(total=200 * (1024 ** 3), used=10 * (1024 ** 3), free=190 * (1024 ** 3))
            pf_48_128 = bootstrap.SystemPreflight(
                platform_id=ri.current_platform_id(),
                os_name="Linux",
                arch="x86_64",
                cpu_count=8,
                ram_gb=128.0,
                free_disk_gb=190.0,
                data_dir=root / "dd_pf",
                writable=True,
                vram_gb=48.0,
                vram_detected=True,
            )

            # (1) Nested depth-4 weight WITH root .gguf_file pointer!
            deep_dir = root / "deep_ptr_nc"
            nested_l = _make_gguf(
                deep_dir / "a" / "b" / "c" / "d" / "NemoChonk-Maya-L.gguf",
                arch="nemochonk",
                name="NemoChonk",
            )
            (deep_dir / ".gguf_file").write_text("a/b/c/d/NemoChonk-Maya-L.gguf\n", encoding="utf-8")

            scan_ptr = gui.MayaSetupWizard.scan_model_dir_once(deep_dir, max_depth=3)
            self.assertTrue(scan_ptr["pointer_resolved"])
            self.assertTrue(scan_ptr["depth_pruned"])
            self.assertTrue(scan_ptr["truncated"])
            self.assertEqual(scan_ptr["by_model"]["nemochonk"], ("Maya-L", ("Maya-L",)))

            dd = root / "dd_r72"
            ps = maya_paths.resolve_paths(data_dir=dd)
            wiz = gui.MayaSetupWizard(
                bootstrap.BootstrapOptions(
                    data_dir=dd,
                    paths=ps,
                    from_bundle=b["bundle_bi"],
                    model_id="nemochonk",
                    model_dir=deep_dir,
                    backend="cuda",
                    public_key=pub,
                    production=True,
                    allow_loopback_urls=True,
                    probe_binary=False,
                ),
                paths=ps,
            )
            st = wiz.init_wizard_state(pf_48_128)
            self.assertEqual(st["selected_quant_id"], "Maya-L", "R7-2: nested pointer must resolve Maya-L, not fallback Maya-S")
            self.assertEqual(wiz.build_submit_options(st).quant_id, "Maya-L")
            with (
                mock.patch.dict(repo_identity.PINNED_RELEASE_PUBLIC_KEYS, {"maya-v2-release-2026": pub.hex()}, clear=False),
                mock.patch.object(bootstrap, "_detect_ram_gb", return_value=128.0),
                mock.patch.object(bootstrap, "_detect_vram_gb", return_value=48.0),
                mock.patch("shutil.disk_usage", return_value=fake_disk),
            ):
                res_ptr = wiz.submit_wizard(st, pf_48_128)
            self.assertTrue(res_ptr.ok, f"R7-2: nested pointer install failed: {res_ptr.error}")
            cfg_ptr = json.loads((ps.managed_configs_dir / "nemochonk.json").read_text(encoding="utf-8"))
            self.assertEqual(cfg_ptr["quant"], "Maya-L")
            self.assertEqual(Path(cfg_ptr["model_path"]).resolve(), nested_l.resolve())

            # (2) Depth-pruned scan WITHOUT .gguf_file: flagged incomplete, build_submit_options never binds Maya-S,
            #     and prepare_submission completes discovery to find Maya-L for user confirmation!
            (deep_dir / ".gguf_file").unlink()
            st_noptr = wiz.init_wizard_state(pf_48_128)
            self.assertTrue(st_noptr["folder_scan"]["truncated"])
            self.assertTrue(st_noptr["folder_scan"]["depth_pruned"])
            self.assertIsNone(
                wiz.build_submit_options(st_noptr).quant_id,
                "R7-2: incomplete scan without match must never bind fallback recommended quantisation",
            )
            opts_np, err_np = wiz.prepare_submission(st_noptr, pf_48_128)
            self.assertIsNone(opts_np)
            self.assertIsNotNone(err_np)
            self.assertEqual(err_np.mode, "confirm_changed")
            self.assertEqual(st_noptr["selected_quant_id"], "Maya-L")

            # (3) Entry-capped incomplete scan without any matching file prompts for a narrower folder!
            capped_dir = root / "capped_nc"
            capped_dir.mkdir()
            for i in range(40):
                (capped_dir / f"d_{i:03d}").mkdir()
            st_cap = wiz.init_wizard_state(pf_48_128, skip_folder_scan=True)
            st_cap["model_dir"] = str(capped_dir)
            real_scan = gui.MayaSetupWizard.scan_model_dir_once
            with mock.patch.object(
                gui.MayaSetupWizard,
                "scan_model_dir_once",
                side_effect=lambda *a, **kw: real_scan(*a, **{**kw, "max_entries": 10}),
            ):
                opts_cap, err_cap = wiz.prepare_submission(st_cap, pf_48_128)
            self.assertIsNone(opts_cap)
            self.assertIsNotNone(err_cap)
            self.assertEqual(err_cap.mode, "config")
            self.assertIn("narrower", err_cap.error.lower())

    # ------------------------------------------------------------------
    # Round 9 closures (R7-1, R7-3, R5-3, R8-1, R6-1, R6-5, L4, R7-2, SPDX)
    # ------------------------------------------------------------------

    def test_r9_r71_over_1mib_library_interleaved_and_unreadable_error(self) -> None:
        """R7-1 [P1]:
        1) With a valid library.json over 1 MiB containing 'weights' for Qwen, importing NemoChonk from
           another 'weights' folder without --model allocates a distinct key, keeps Qwen intact, and
           BOTH explicit model launches verify cleanly.
        2) Interleaved imports on a small library (both managed staging -> locked commit AND direct
           commit_library_entry) reallocate under lock and carry the key into library, config, and selection.
        3) Corrupt library.json propagates ModelImportError rather than silently returning base_id."""
        with tempfile.TemporaryDirectory(prefix="maya-r9-r71-") as td:
            root = Path(td)
            b = self._build_r7_test_bundles(root, version="2.0.0")
            pub = b["pub"]
            dir_a = root / "A" / "weights"
            _make_gguf(dir_a / "Qwen4-35B-A3B-UD-IQ4_XS.gguf", arch="qwen4exp", name="Qwen4")
            dir_b = root / "B" / "weights"
            _make_gguf(dir_b / "Mistral-5-Nano-Maya-L.gguf", arch="nemochonk", name="NemoChonk")

            # (1) Over 1 MiB library.json (non-concurrent)
            dd_big = root / "dd_big"
            ps_big = maya_paths.resolve_paths(data_dir=dd_big)
            with mock.patch.dict(repo_identity.PINNED_RELEASE_PUBLIC_KEYS, {"maya-v2-release-2026": pub.hex()}, clear=False):
                r_a = bootstrap.run_headless_bootstrap(
                    bootstrap.BootstrapOptions(
                        data_dir=dd_big,
                        paths=ps_big,
                        from_bundle=b["bundle_bi"],
                        model_dir=dir_a,
                        backend="cuda",
                        public_key=pub,
                        production=True,
                        allow_loopback_urls=True,
                        probe_binary=False,
                    )
                )
            self.assertTrue(r_a.ok, r_a.error)
            lib_doc = json.loads(ps_big.library_file.read_text(encoding="utf-8"))
            self.assertIn("weights", lib_doc["models"])
            # Pad library.json well past 1 MiB with valid sibling metadata!
            lib_doc["models"]["filler_entry"] = {"id": "filler_entry", "path": str(root / "filler"), "notes": "x" * (1200 * 1024)}
            ps_big.library_file.write_text(json.dumps(lib_doc), encoding="utf-8")
            self.assertGreater(ps_big.library_file.stat().st_size, 1024 * 1024)

            with mock.patch.dict(repo_identity.PINNED_RELEASE_PUBLIC_KEYS, {"maya-v2-release-2026": pub.hex()}, clear=False):
                r_b = bootstrap.run_headless_bootstrap(
                    bootstrap.BootstrapOptions(
                        data_dir=dd_big,
                        paths=ps_big,
                        model_dir=dir_b,
                        backend="cuda",
                        public_key=pub,
                        production=True,
                        allow_loopback_urls=True,
                        probe_binary=False,
                    )
                )
            self.assertTrue(r_b.ok, f"R7-1 >1 MiB import failed: {r_b.error}")
            lib_after = json.loads(ps_big.library_file.read_text(encoding="utf-8"))
            q_cfg = json.loads((ps_big.managed_configs_dir / "qwen4moe.json").read_text(encoding="utf-8"))
            nc_cfg = json.loads((ps_big.managed_configs_dir / "nemochonk.json").read_text(encoding="utf-8"))
            sel_big = json.loads((ps_big.config_dir / "selected_model.json").read_text(encoding="utf-8"))
            self.assertEqual(q_cfg["library_id"], "weights")
            self.assertNotEqual(nc_cfg["library_id"], "weights")
            self.assertEqual(sel_big["library_id"], nc_cfg["library_id"])
            self.assertEqual(Path(lib_after["models"]["weights"]["path"]).resolve(), dir_a.resolve())
            self.assertEqual(Path(lib_after["models"][nc_cfg["library_id"]]["path"]).resolve(), dir_b.resolve())
            self.assertEqual(launch._load_saved_model_selection(ps_big, requested_model_id="qwen4moe")[2], "ok")
            self.assertEqual(launch._load_saved_model_selection(ps_big, requested_model_id="nemochonk")[2], "ok")

            # (2a) Interleaved small library: B reserves 'weights' while empty, then A commits 'weights'
            # BEFORE B runs _stage_managed_config_payload!
            dd_int = root / "dd_interleave"
            ps_int = maya_paths.resolve_paths(data_dir=dd_int)
            with mock.patch.dict(repo_identity.PINNED_RELEASE_PUBLIC_KEYS, {"maya-v2-release-2026": pub.hex()}, clear=False):
                # Install base release without importing models yet.
                mgr_int = inst_mgr.create_official_install_manager(dd_int, public_key=pub, production=True, allow_loopback_urls=True)
                mgr_int.install_from_bundle(b["bundle_bi"], public_key=pub, probe_binary=False)

            runner_b = bootstrap.BootstrapRunner(ps_int)
            real_stage = bootstrap.BootstrapRunner._stage_managed_config_payload
            injected_a = {"done": False}

            def _interleave_a_before_b_stage(self_r: Any, *a: Any, **kw: Any) -> Any:
                if not injected_a["done"]:
                    injected_a["done"] = True
                    # A completes full managed setup for A/weights (taking key 'weights')!
                    with mock.patch.dict(repo_identity.PINNED_RELEASE_PUBLIC_KEYS, {"maya-v2-release-2026": pub.hex()}, clear=False):
                        res_a_int = bootstrap.run_headless_bootstrap(
                            bootstrap.BootstrapOptions(
                                data_dir=dd_int,
                                paths=ps_int,
                                model_dir=dir_a,
                                backend="cuda",
                                public_key=pub,
                                production=True,
                                allow_loopback_urls=True,
                                probe_binary=False,
                            )
                        )
                        self.assertTrue(res_a_int.ok, res_a_int.error)
                return real_stage(self_r, *a, **kw)

            with (
                mock.patch.dict(repo_identity.PINNED_RELEASE_PUBLIC_KEYS, {"maya-v2-release-2026": pub.hex()}, clear=False),
                mock.patch.object(bootstrap.BootstrapRunner, "_stage_managed_config_payload", autospec=True, side_effect=_interleave_a_before_b_stage),
            ):
                res_b_int = runner_b.run(
                    bootstrap.BootstrapOptions(
                        data_dir=dd_int,
                        paths=ps_int,
                        model_dir=dir_b,
                        backend="cuda",
                        public_key=pub,
                        production=True,
                        allow_loopback_urls=True,
                        probe_binary=False,
                    )
                )
            self.assertTrue(res_b_int.ok, f"R7-1 interleaved B failed: {res_b_int.error}")
            lib_int = json.loads(ps_int.library_file.read_text(encoding="utf-8"))
            q_cfg_i = json.loads((ps_int.managed_configs_dir / "qwen4moe.json").read_text(encoding="utf-8"))
            nc_cfg_i = json.loads((ps_int.managed_configs_dir / "nemochonk.json").read_text(encoding="utf-8"))
            sel_i = json.loads((ps_int.config_dir / "selected_model.json").read_text(encoding="utf-8"))
            self.assertEqual(q_cfg_i["library_id"], "weights")
            self.assertNotEqual(nc_cfg_i["library_id"], "weights")
            self.assertEqual(sel_i["library_id"], nc_cfg_i["library_id"])
            self.assertEqual(Path(lib_int["models"]["weights"]["path"]).resolve(), dir_a.resolve())
            self.assertEqual(Path(lib_int["models"][nc_cfg_i["library_id"]]["path"]).resolve(), dir_b.resolve())
            self.assertEqual(launch._load_saved_model_selection(ps_int, requested_model_id="qwen4moe")[2], "ok")
            self.assertEqual(launch._load_saved_model_selection(ps_int, requested_model_id="nemochonk")[2], "ok")

            # (2b) Locked writer reallocation when A commits directly AFTER B staged 'weights'!
            dd_lock = root / "dd_lock_realloc"
            ps_lock = maya_paths.resolve_paths(data_dir=dd_lock)
            with mock.patch.dict(repo_identity.PINNED_RELEASE_PUBLIC_KEYS, {"maya-v2-release-2026": pub.hex()}, clear=False):
                mgr_l = inst_mgr.create_official_install_manager(dd_lock, public_key=pub, production=True, allow_loopback_urls=True)
                mgr_l.install_from_bundle(b["bundle_bi"], public_key=pub, probe_binary=False)
                # B stages while library.json is absent -> staged payload has library_id='weights'.
                staged_b_imp = mgr_l.import_model_dir(dir_b, commit=False)
                self.assertEqual(staged_b_imp["id"], "weights")
                runner_l = bootstrap.BootstrapRunner(ps_lock)
                staged_commit_b = runner_l._stage_managed_config_payload(
                    ps_lock,
                    None,
                    staged_b_imp,
                    backend="cuda",
                    available_packs=("cuda13",),
                    enforce_pack_membership=True,
                )
                self.assertEqual(staged_commit_b["config_doc"]["library_id"], "weights")
                self.assertEqual(staged_commit_b["selection_doc"]["library_id"], "weights")
                # Now A directly imports A/weights and takes 'weights' BEFORE B commits under lock!
                direct_a = mgr_l.import_model_dir(dir_a, commit=True)
                self.assertEqual(direct_a["id"], "weights")
                # B commits under lock -> reallocates key and carries it into library, config, and selection!
                mgr_l.commit_staged_bootstrap_state(staged_commit_b, require_active_release=True)
            lib_l = json.loads(ps_lock.library_file.read_text(encoding="utf-8"))
            nc_cfg_l = json.loads((ps_lock.managed_configs_dir / "nemochonk.json").read_text(encoding="utf-8"))
            sel_l = json.loads((ps_lock.config_dir / "selected_model.json").read_text(encoding="utf-8"))
            self.assertEqual(Path(lib_l["models"]["weights"]["path"]).resolve(), dir_a.resolve())
            self.assertNotEqual(nc_cfg_l["library_id"], "weights")
            self.assertEqual(sel_l["library_id"], nc_cfg_l["library_id"])
            self.assertEqual(Path(lib_l["models"][nc_cfg_l["library_id"]]["path"]).resolve(), dir_b.resolve())
            self.assertEqual(launch._load_saved_model_selection(ps_lock, requested_model_id="nemochonk")[2], "ok")

            # (2c) Direct library import interleaving (two commit=False -> commit_library_entry)
            dd_dir = root / "dd_direct_int"
            mgr_d = inst_mgr.InstallManager(dd_dir, production=False)
            e1 = mgr_d.import_model_dir(dir_a, commit=False)
            e2 = mgr_d.import_model_dir(dir_b, commit=False)
            self.assertEqual(e1["id"], "weights")
            self.assertEqual(e2["id"], "weights")
            c1 = mgr_d.commit_library_entry(e1)
            c2 = mgr_d.commit_library_entry(e2)
            self.assertEqual(c1["id"], "weights")
            self.assertNotEqual(c2["id"], "weights")
            lib_d = json.loads((dd_dir / "library.json").read_text(encoding="utf-8"))
            self.assertEqual(len(lib_d["models"]), 2)
            self.assertEqual(Path(lib_d["models"][c1["id"]]["path"]).resolve(), dir_a.resolve())
            self.assertEqual(Path(lib_d["models"][c2["id"]]["path"]).resolve(), dir_b.resolve())

            # (3) Corrupt library.json propagates ModelImportError (never treated as free key!)
            (dd_dir / "library.json").write_text("{corrupt json", encoding="utf-8")
            with self.assertRaises(inst_mgr.ModelImportError):
                mgr_d.import_model_dir(dir_b, commit=False)

    @unittest.skipIf(os.name == "nt", "POSIX file mode 0o600 check")
    def test_r9_r73_legacy_modeless_journal_models_dir_and_interrupted_retry(self) -> None:
        """R7-3 [P1]: A mode-less, target_kind-less parent schema-1 journal targeting
        <config_dir>/models/<model>.json must restore 0o600 under umask 0o002 on BOTH:
        1) normal rollback replacement, AND
        2) interrupted retry where previous bytes already exist with permissive 0o664,
        so MCP trust checks and next launch succeed."""
        import base64 as _b64
        import stat as _stat

        with tempfile.TemporaryDirectory(prefix="maya-r9-r73-") as td:
            root = Path(td)
            b = self._build_r7_test_bundles(root, version="2.0.0")
            pub = b["pub"]
            nc_dir = root / "nc_r9_r73"
            _make_gguf(nc_dir / "Mistral-5-Nano-Maya-L.gguf", arch="nemochonk", name="NemoChonk")

            dd = root / "dd_r9_r73"
            ps = maya_paths.resolve_paths(data_dir=dd)
            with mock.patch.dict(repo_identity.PINNED_RELEASE_PUBLIC_KEYS, {"maya-v2-release-2026": pub.hex()}, clear=False):
                res_init = bootstrap.run_headless_bootstrap(
                    bootstrap.BootstrapOptions(
                        data_dir=dd,
                        paths=ps,
                        from_bundle=b["bundle_bi"],
                        model_id="nemochonk",
                        quant_id="Maya-L",
                        model_dir=nc_dir,
                        backend="cuda",
                        public_key=pub,
                        production=True,
                        allow_loopback_urls=True,
                        probe_binary=False,
                    )
                )
            self.assertTrue(res_init.ok, res_init.error)
            cfg_p = ps.managed_configs_dir / "nemochonk.json"
            self.assertEqual(cfg_p.parent.name, "models")

            orig_doc = json.loads(cfg_p.read_text(encoding="utf-8"))
            orig_doc["mcp_servers"] = {"tool1": {"url": "http://127.0.0.1:9211/mcp", "allow_loopback": True}}
            orig_bytes = (json.dumps(orig_doc, indent=2, sort_keys=True) + "\n").encode("utf-8")
            new_doc = dict(orig_doc)
            new_doc["backend"] = "cpu"
            new_doc.pop("gpus", None)
            new_bytes = (json.dumps(new_doc, indent=2, sort_keys=True) + "\n").encode("utf-8")

            legacy_journal = {
                "schema": 1,
                "tx_id": "legacy-parent-tx-001",
                "phase": "rollback",
                "started_at": "2026-12-28T00:00:00Z",
                "active_release_path": str(dd / "active_release.json"),
                "active_existed": False,
                "active_prev_b64": None,
                "active_prev_sha256": None,
                "active_expected_sha256": None,
                "replaced_paths": [str(cfg_p)],
                "targets": [
                    {
                        "path": str(cfg_p),
                        "existed": True,
                        "prev_b64": _b64.b64encode(orig_bytes).decode("ascii"),
                        "prev_sha256": crypto.sha256_bytes(orig_bytes),
                        "new_sha256": crypto.sha256_bytes(new_bytes),
                    }
                ],
            }
            mgr = inst_mgr.create_official_install_manager(dd, public_key=pub, production=True, allow_loopback_urls=True)
            jp = dd / inst_mgr.PENDING_COMMIT_FILENAME

            old_umask = os.umask(0o002)
            try:
                # (1) Replacement restore from mode-less parent journal under umask 0o002 -> must be 0o600!
                cfg_p.write_bytes(new_bytes)
                os.chmod(cfg_p, 0o664)
                jp.write_text(json.dumps(legacy_journal), encoding="utf-8")
                self.assertTrue(mgr.reconcile_pending_commit())
                self.assertFalse(jp.exists())
                self.assertEqual(cfg_p.read_bytes(), orig_bytes)
                self.assertEqual(_stat.S_IMODE(cfg_p.lstat().st_mode), 0o600)
                self.assertIsNotNone(config_store.extract_mcp_config_from_raw_config_file(cfg_p))
                with mock.patch.dict(repo_identity.PINNED_RELEASE_PUBLIC_KEYS, {"maya-v2-release-2026": pub.hex()}, clear=False):
                    dry1 = launch.run_launch(paths=ps, open_browser=False, dry_run=True, production=True, probe_binary=False)
                self.assertTrue(dry1.ok, f"R7-3 launch after mode-less rollback failed: {dry1.error}")

                # (2) Interrupted retry: bytes already match orig_bytes, but mode is permissive 0o664!
                cfg_p.write_bytes(orig_bytes)
                os.chmod(cfg_p, 0o664)
                jp.write_text(json.dumps(legacy_journal), encoding="utf-8")
                self.assertTrue(mgr.reconcile_pending_commit())
                self.assertFalse(jp.exists())
                self.assertEqual(cfg_p.read_bytes(), orig_bytes)
                self.assertEqual(_stat.S_IMODE(cfg_p.lstat().st_mode), 0o600, "R7-3: interrupted retry must repair 0o664 -> 0o600")
                self.assertIsNotNone(config_store.extract_mcp_config_from_raw_config_file(cfg_p))
                with mock.patch.dict(repo_identity.PINNED_RELEASE_PUBLIC_KEYS, {"maya-v2-release-2026": pub.hex()}, clear=False):
                    dry2 = launch.run_launch(paths=ps, open_browser=False, dry_run=True, production=True, probe_binary=False)
                self.assertTrue(dry2.ok, f"R7-3 launch after interrupted retry failed: {dry2.error}")
            finally:
                os.umask(old_umask)

    def test_r9_r53_same_quant_gpu_saved_file_swapped_between_click_and_worker_refresh(self) -> None:
        """R5-3 [P1]: Replace a valid GPU saved config pointing to A's Maya-S with another valid GPU
        saved config pointing to B's Maya-S (identical family, quant, backend, context, and estimate)
        BETWEEN the click snapshot and the worker's first refresh. Worker must abort with confirm_changed
        and refresh to B for re-confirmation rather than silently installing B."""
        with tempfile.TemporaryDirectory(prefix="maya-r9-r53-") as td:
            root = Path(td)
            b = self._build_r7_test_bundles(root, version="2.0.0")
            pub = b["pub"]
            fake_disk = types.SimpleNamespace(total=200 * (1024 ** 3), used=10 * (1024 ** 3), free=190 * (1024 ** 3))
            pf_48_128 = bootstrap.SystemPreflight(
                platform_id=ri.current_platform_id(),
                os_name="Linux",
                arch="x86_64",
                cpu_count=8,
                ram_gb=128.0,
                free_disk_gb=190.0,
                data_dir=root / "dd_pf",
                writable=True,
                vram_gb=48.0,
                vram_detected=True,
            )

            a_gguf = _make_gguf(root / "src_a" / "Mistral-5-Nano-Maya-S.gguf", arch="nemochonk", name="NemoChonk")
            b_gguf = _make_gguf(root / "src_b" / "Mistral-5-Nano-Maya-S.gguf", arch="nemochonk", name="NemoChonk")

            dd = root / "dd_r9_r53"
            ps = maya_paths.resolve_paths(data_dir=dd)
            ps.ensure_dirs()
            cfg_p = ps.managed_configs_dir / "nemochonk.json"
            cfg_a = {
                "schema": 1,
                "model_id": "nemochonk",
                "display_name": "NemoChonk",
                "model_path": str(a_gguf),
                "backend": "cuda",
                "gpus": [0],
                "quant": "Maya-S",
                "settings": {"ctx_max": 32768},
            }
            cfg_b = dict(cfg_a, model_path=str(b_gguf))
            cfg_p.write_text(json.dumps(cfg_a, indent=2), encoding="utf-8")
            if os.name != "nt":
                os.chmod(cfg_p, 0o600)

            wiz = gui.MayaSetupWizard(
                bootstrap.BootstrapOptions(
                    data_dir=dd,
                    paths=ps,
                    from_bundle=b["bundle_bi"],
                    model_id="nemochonk",
                    public_key=pub,
                    production=True,
                    allow_loopback_urls=True,
                    probe_binary=False,
                ),
                paths=ps,
            )
            st = wiz.init_wizard_state(pf_48_128)
            click_snap = wiz.snapshot_displayed_confirmation(st)
            self.assertEqual(click_snap["saved_model_path"], str(a_gguf))
            self.assertTrue(click_snap["saved_config_sha"])

            # Swap A's Maya-S GPU config -> B's Maya-S GPU config AFTER click snapshot and BEFORE worker refresh!
            cfg_p.write_text(json.dumps(cfg_b, indent=2), encoding="utf-8")
            if os.name != "nt":
                os.chmod(cfg_p, 0o600)

            val_ev = threading.Event()
            val_box: List[Tuple[Dict[str, Any], bootstrap.BootstrapResult]] = []
            runner_hits = {"n": 0}

            def _on_vf(upd: Dict[str, Any], err: bootstrap.BootstrapResult) -> None:
                val_box.append((upd, err))
                val_ev.set()

            with mock.patch.object(wiz.runner, "run", side_effect=lambda *a, **k: runner_hits.__setitem__("n", runner_hits["n"] + 1)):
                th = wiz.start_install_async(
                    st,
                    pf_48_128,
                    confirmed_snapshot=click_snap,
                    on_validation_failed=_on_vf,
                )
                self.assertTrue(val_ev.wait(timeout=5.0))
                th.join(timeout=5.0)
            self.assertEqual(runner_hits["n"], 0, "R5-3: runner must NOT start after same-quant saved file swap")
            self.assertEqual(len(val_box), 1)
            upd_st, pre_err = val_box[0]
            self.assertEqual(pre_err.mode, "confirm_changed")
            self.assertEqual(upd_st["saved_states"]["nemochonk"]["saved_config"]["model_path"], str(b_gguf))
            self.assertNotEqual(upd_st["saved_states"]["nemochonk"]["saved_config_sha"], click_snap["saved_config_sha"])

            # Re-confirming B succeeds cleanly!
            with (
                mock.patch.dict(repo_identity.PINNED_RELEASE_PUBLIC_KEYS, {"maya-v2-release-2026": pub.hex()}, clear=False),
                mock.patch.object(bootstrap, "_detect_ram_gb", return_value=128.0),
                mock.patch.object(bootstrap, "_detect_vram_gb", return_value=48.0),
                mock.patch("shutil.disk_usage", return_value=fake_disk),
            ):
                res_b = wiz.submit_wizard(upd_st, pf_48_128)
            self.assertTrue(res_b.ok, f"R5-3 re-confirmed B install failed: {res_b.error}")
            self.assertEqual(json.loads(cfg_p.read_text(encoding="utf-8"))["model_path"], str(b_gguf))

    def test_r9_r81_late_validation_generation_both_orders_and_retry(self) -> None:
        """R8-1 [P1]: A late validation result for folder A (Maya-L) must NEVER overwrite a newer
        folder B (Maya-S) selection under either completion order, and a retry whose snapshot differs
        in folder/target MUST require re-confirmation instead of silently submitting B."""
        with tempfile.TemporaryDirectory(prefix="maya-r9-r81-") as td:
            root = Path(td)
            b = self._build_r7_test_bundles(root, version="2.0.0")
            pub = b["pub"]
            fake_disk = types.SimpleNamespace(total=200 * (1024 ** 3), used=10 * (1024 ** 3), free=190 * (1024 ** 3))
            pf_48_128 = bootstrap.SystemPreflight(
                platform_id=ri.current_platform_id(),
                os_name="Linux",
                arch="x86_64",
                cpu_count=8,
                ram_gb=128.0,
                free_disk_gb=190.0,
                data_dir=root / "dd_pf",
                writable=True,
                vram_gb=48.0,
                vram_detected=True,
            )

            dir_a = root / "folder_a_l"
            _make_gguf(dir_a / "Mistral-5-Nano-Maya-L.gguf", arch="nemochonk", name="NemoChonk")
            dir_b = root / "folder_b_s"
            b_gguf = _make_gguf(dir_b / "Mistral-5-Nano-Maya-S.gguf", arch="nemochonk", name="NemoChonk")

            dd = root / "dd_r9_r81"
            ps = maya_paths.resolve_paths(data_dir=dd)
            wiz = gui.MayaSetupWizard(
                bootstrap.BootstrapOptions(
                    data_dir=dd,
                    paths=ps,
                    from_bundle=b["bundle_bi"],
                    model_id="nemochonk",
                    model_dir=dir_a,
                    backend="cuda",
                    public_key=pub,
                    production=True,
                    allow_loopback_urls=True,
                    probe_binary=False,
                ),
                paths=ps,
            )
            st = wiz.init_wizard_state(pf_48_128, skip_folder_scan=True)
            self.assertEqual(st["selected_quant_id"], "Maya-S")
            snap_a_init = wiz.snapshot_displayed_confirmation(st)

            # Order 1: Start slow validation on folder A; switch to folder B whose preview finishes FIRST;
            # then let A's late validation complete -> MUST be dropped!
            a_entered = threading.Event()
            a_release = threading.Event()
            real_scan = gui.MayaSetupWizard.scan_model_dir_once

            def _slow_a_scan(cls_self: Any, mdir: Any, **kw: Any) -> Any:
                if mdir is not None and Path(mdir).resolve() == dir_a.resolve():
                    a_entered.set()
                    a_release.wait(timeout=5.0)
                return real_scan(mdir, **kw)

            val_a_done = threading.Event()
            val_a_box: List[Tuple[Dict[str, Any], bootstrap.BootstrapResult]] = []

            def _on_a_fail(upd: Dict[str, Any], err: bootstrap.BootstrapResult) -> None:
                val_a_box.append((upd, err))
                val_a_done.set()

            with mock.patch.object(gui.MayaSetupWizard, "scan_model_dir_once", classmethod(_slow_a_scan)):
                th_a = wiz.start_install_async(
                    st,
                    pf_48_128,
                    confirmed_snapshot=snap_a_init,
                    on_validation_failed=_on_a_fail,
                )
                gen_a = wiz._last_install_generation
                self.assertTrue(a_entered.wait(timeout=5.0))

                # Switch to folder B and let B's preview complete FIRST!
                wiz.set_model_dir(st, str(dir_b), pf_48_128, skip_folder_scan=True)
                b_scan_done = threading.Event()
                b_scan_box: List[Tuple[int, str, Dict[str, Any]]] = []

                def _on_b_scan(g: int, rd: str, sr: Dict[str, Any]) -> None:
                    b_scan_box.append((g, rd, sr))
                    b_scan_done.set()

                wiz.request_folder_scan(str(dir_b), on_complete=_on_b_scan)
                self.assertTrue(b_scan_done.wait(timeout=5.0))
                self.assertTrue(
                    wiz.accept_folder_scan_result(
                        st, pf_48_128, generation=b_scan_box[0][0], raw_dir=b_scan_box[0][1], scan_result=b_scan_box[0][2]
                    )
                )
                self.assertEqual(st["model_dir"], str(dir_b))
                self.assertEqual(st["selected_quant_id"], "Maya-S")

                # Release A's late validation result!
                a_release.set()
                self.assertTrue(val_a_done.wait(timeout=5.0))
                th_a.join(timeout=5.0)

            upd_a, err_a = val_a_box[0]
            self.assertFalse(
                wiz.accept_install_validation_failure(
                    st, pf_48_128, generation=gen_a, updated_state=upd_a, error_result=err_a
                ),
                "R8-1: late validation failure for folder A must be rejected after switching to folder B",
            )
            self.assertEqual(st["model_dir"], str(dir_b))
            self.assertEqual(st["selected_quant_id"], "Maya-S")

            # Order 2: Even if A finished producing a confirm_changed Maya-L state while B is selected (before B's preview finishes),
            # accept_install_validation_failure rejects A and B's preview cleanly sets B/Maya-S!
            st2 = wiz.init_wizard_state(pf_48_128, skip_folder_scan=True)
            st2["model_dir"] = str(dir_a)
            snap_a2 = wiz.snapshot_displayed_confirmation(st2)
            work_a2 = copy.deepcopy(st2)
            _, err_a2 = wiz.prepare_submission(work_a2, pf_48_128, confirmed_snapshot=snap_a2)
            self.assertIsNotNone(err_a2)
            self.assertEqual(err_a2.mode, "confirm_changed")
            self.assertEqual(work_a2["selected_quant_id"], "Maya-L")
            gen_stale = wiz._install_generation
            wiz.set_model_dir(st2, str(dir_b), pf_48_128, skip_folder_scan=True)
            self.assertFalse(
                wiz.accept_install_validation_failure(
                    st2, pf_48_128, generation=gen_stale, updated_state=work_a2, error_result=err_a2
                )
            )
            self.assertEqual(st2["model_dir"], str(dir_b))

            # Retry guard: a snapshot from folder A (Maya-L) submitted against folder B MUST require re-confirmation!
            snap_a_l = wiz.snapshot_displayed_confirmation(work_a2)
            self.assertEqual(snap_a_l["model_dir"], str(dir_a))
            self.assertEqual(snap_a_l["quant_id"], "Maya-L")
            opts_mismatch, err_mismatch = wiz.prepare_submission(st2, pf_48_128, confirmed_snapshot=snap_a_l)
            self.assertIsNone(opts_mismatch)
            self.assertIsNotNone(err_mismatch)
            self.assertEqual(err_mismatch.mode, "confirm_changed", "R8-1: mismatched target/folder snapshot must never suppress confirmation")
            self.assertEqual(st2["model_dir"], str(dir_b))
            self.assertEqual(st2["selected_quant_id"], "Maya-S")

            # Confirming B's refreshed state succeeds and installs B's Maya-S!
            with (
                mock.patch.dict(repo_identity.PINNED_RELEASE_PUBLIC_KEYS, {"maya-v2-release-2026": pub.hex()}, clear=False),
                mock.patch.object(bootstrap, "_detect_ram_gb", return_value=128.0),
                mock.patch.object(bootstrap, "_detect_vram_gb", return_value=48.0),
                mock.patch("shutil.disk_usage", return_value=fake_disk),
            ):
                res_b_ok = wiz.submit_wizard(st2, pf_48_128)
            self.assertTrue(res_b_ok.ok, f"R8-1 retry on B failed: {res_b_ok.error}")
            cfg_b_out = json.loads((ps.managed_configs_dir / "nemochonk.json").read_text(encoding="utf-8"))
            self.assertEqual(cfg_b_out["quant"], "Maya-S")
            self.assertEqual(Path(cfg_b_out["model_path"]).resolve(), b_gguf.resolve())

    def test_r9_r61_release_swap_refusal_and_conflicting_saved_backend_exact_pack_acceptance(self) -> None:
        """R6-1 [P1]:
        1) When running process proves Release A (only cuda12, generic --backend cuda) and active
           release swaps to Release B (only cuda13) between /health and inventory lookup, requesting
           --backend cuda13 MUST refuse reuse (release_key mismatch).
        2) When running process proves Release B (only cuda13) with final command --backend cuda and
           conflicting saved backend_config='cpu', requesting --backend cuda13 MUST accept reuse while
           --backend cuda12 is refused."""
        with tempfile.TemporaryDirectory(prefix="maya-r9-r61-") as td:
            root = Path(td)
            seed, pub = crypto.generate_ed25519_keypair(force_pure_python=True)
            ba = self._build_r7_test_bundles(root / "rel_a", version="2.0.0", signing_keypair=(seed, pub), pack_id="cuda12")
            bb = self._build_r7_test_bundles(root / "rel_b", version="2.0.1", signing_keypair=(seed, pub), pack_id="cuda13")
            bundle_a_c12 = ba["bundle_bi"]
            bundle_b_c13 = bb["bundle_bi"]
            nc_dir = root / "nc_r9_r61"
            nc_f = _make_gguf(nc_dir / "Mistral-5-Nano-Maya-L.gguf", arch="nemochonk", name="NemoChonk")

            dd = root / "dd_r9_r61"
            ps = maya_paths.resolve_paths(data_dir=dd)
            with mock.patch.dict(repo_identity.PINNED_RELEASE_PUBLIC_KEYS, {"maya-v2-release-2026": pub.hex()}, clear=False):
                res_a = bootstrap.run_headless_bootstrap(
                    bootstrap.BootstrapOptions(
                        data_dir=dd,
                        paths=ps,
                        from_bundle=bundle_a_c12,
                        model_id="nemochonk",
                        model_dir=nc_dir,
                        backend="cuda12",
                        public_key=pub,
                        production=True,
                        allow_loopback_urls=True,
                        probe_binary=False,
                    )
                )
                self.assertTrue(res_a.ok, res_a.error)
                ver_a = launch.verify_active_installation(ps, probe_binary=False, production=True)
            self.assertIsNotNone(ver_a)
            self.assertEqual(ver_a.packs, ("cuda12",))

            # Install Release B (cuda13) in a second data dir so we can swap verified installation objects cleanly!
            dd_b = root / "dd_r9_r61_b"
            ps_b = maya_paths.resolve_paths(data_dir=dd_b)
            with mock.patch.dict(repo_identity.PINNED_RELEASE_PUBLIC_KEYS, {"maya-v2-release-2026": pub.hex()}, clear=False):
                res_b = bootstrap.run_headless_bootstrap(
                    bootstrap.BootstrapOptions(
                        data_dir=dd_b,
                        paths=ps_b,
                        from_bundle=bundle_b_c13,
                        model_id="nemochonk",
                        model_dir=nc_dir,
                        backend="cuda13",
                        public_key=pub,
                        production=True,
                        allow_loopback_urls=True,
                        probe_binary=False,
                    )
                )
                self.assertTrue(res_b.ok, res_b.error)
                ver_b = launch.verify_active_installation(ps_b, probe_binary=False, production=True)
            self.assertIsNotNone(ver_b)
            self.assertEqual(ver_b.packs, ("cuda13",))
            self.assertNotEqual(ver_a.release_key, ver_b.release_key)

            # Direct helper checks:
            # (1) Release swap A (cuda12) -> B (cuda13): mismatched release_key MUST refuse!
            ok_swap, reason_swap = launch._running_backend_satisfies_override(
                "cuda13",
                {"backend": "cuda", "backend_config": "cuda", "release_key": ver_a.release_key},
                active_packs=ver_b.packs,
                inventory_release_key=ver_b.release_key,
                running_release_key=ver_a.release_key,
            )
            self.assertFalse(ok_swap, "R6-1: exact pack reuse must fail when inventory release_key != running release_key")
            self.assertIn("release_key", reason_swap)

            # (2) Matching release B (cuda13) with saved backend_config='cpu' and effective command 'cuda' -> MUST accept cuda13 and refuse cuda12!
            ok_c13, _ = launch._running_backend_satisfies_override(
                "cuda13",
                {"backend": "cuda", "backend_config": "cpu", "release_key": ver_b.release_key},
                active_packs=ver_b.packs,
                inventory_release_key=ver_b.release_key,
                running_release_key=ver_b.release_key,
            )
            self.assertTrue(ok_c13, "R6-1: matching single-pack release with effective command cuda must accept cuda13 despite saved cpu")
            ok_c12, _ = launch._running_backend_satisfies_override(
                "cuda12",
                {"backend": "cuda", "backend_config": "cpu", "release_key": ver_b.release_key},
                active_packs=ver_b.packs,
                inventory_release_key=ver_b.release_key,
                running_release_key=ver_b.release_key,
            )
            self.assertFalse(ok_c12)

            # End-to-end live launch reuse test with real HTTP server on Release A (swapping active release to B mid-check)
            # AND live server on Release B with saved backend='cpu' + args=['--backend', 'cuda']!
            class _R9FakeEngine:
                def __init__(self, spec: cli.LaunchSpec) -> None:
                    self.spec = spec
                    self._base_command = list(spec.command)
                    self.info: Dict[str, Any] = {"model": spec.model_id}
                    self.is_running = False
                    self.pid: Optional[int] = None
                    self.handshake: Any = None

                def build_command(self) -> List[str]:
                    return list(self._base_command)

                def start(self) -> Any:
                    self.is_running = True
                    self.pid = os.getpid()
                    self.handshake = types.SimpleNamespace(ready=True, max_context=32768, info={"model": self.spec.model_id})
                    return self.handshake

                def health(self) -> Dict[str, Any]:
                    return {"running": self.is_running, "status": "ok", "max_context": 32768, "parallel": 1, "active_slots": 0}

                def cancel(self, _rid: int) -> None:
                    return None

                def close(self) -> None:
                    self.is_running = False
                    self.pid = None

            def _mk_tok(_mp: Any, *, eos_ids: Sequence[int] = (), **_kw: Any) -> Any:
                return http_server.SimpleTokenizer(vocab={5: "ok"}, eos_ids=tuple(eos_ids) or (2,))

            live_checks: Dict[str, Any] = {}

            def _on_ready_a(srv: Any, _url: str, _lock: launch.InstanceLock) -> None:
                # Active release swaps from A (cuda12) to B (cuda13) right AFTER /health check!
                real_ver = launch.verify_active_installation

                def _swapped_ver(p_arg: Any, **kw: Any) -> Any:
                    _ = real_ver
                    return ver_b

                with mock.patch.object(launch, "verify_active_installation", side_effect=_swapped_ver):
                    live_checks["swap_c13"] = launch.run_launch(
                        paths=ps,
                        host="127.0.0.1",
                        port=srv.bound_port,
                        model_id="nemochonk",
                        backend="cuda13",
                        open_browser=False,
                        production=True,
                        probe_binary=False,
                    )

            free_a = launch.find_available_port("127.0.0.1", 19410)
            with (
                mock.patch.dict(repo_identity.PINNED_RELEASE_PUBLIC_KEYS, {"maya-v2-release-2026": pub.hex()}, clear=False),
                mock.patch.object(cli, "create_engine_from_launch_spec", side_effect=lambda spec, **kw: _R9FakeEngine(spec)),
                mock.patch.object(cli, "_load_tokenizer_for_model", side_effect=_mk_tok),
            ):
                out_a = launch.run_launch(
                    paths=ps,
                    host="127.0.0.1",
                    port=free_a,
                    open_browser=False,
                    production=True,
                    probe_binary=False,
                    on_server_ready=_on_ready_a,
                )
            self.assertTrue(out_a.ok, out_a.error)
            self.assertFalse(live_checks["swap_c13"].ok, "R6-1: live reuse MUST refuse cuda13 after A->B release swap")
            self.assertIn("release_key", live_checks["swap_c13"].error)

            # Live server on Release B (cuda13) with saved backend='cpu' + args=['--backend', 'cuda']:
            nc_cfg_b = ps_b.managed_configs_dir / "nemochonk.json"
            doc_b = json.loads(nc_cfg_b.read_text(encoding="utf-8"))
            doc_b["backend"] = "cpu"
            doc_b.pop("gpus", None)
            doc_b["args"] = ["--backend", "cuda"]
            nc_cfg_b.write_text(json.dumps(doc_b, indent=2), encoding="utf-8")
            if os.name != "nt":
                os.chmod(nc_cfg_b, 0o600)

            def _on_ready_b(srv: Any, _url: str, _lock: launch.InstanceLock) -> None:
                live_checks["b_c13_ok"] = launch.run_launch(
                    paths=ps_b,
                    host="127.0.0.1",
                    port=srv.bound_port,
                    model_id="nemochonk",
                    backend="cuda13",
                    open_browser=False,
                    production=True,
                    probe_binary=False,
                )
                live_checks["b_c12_no"] = launch.run_launch(
                    paths=ps_b,
                    host="127.0.0.1",
                    port=srv.bound_port,
                    model_id="nemochonk",
                    backend="cuda12",
                    open_browser=False,
                    production=True,
                    probe_binary=False,
                )

            free_b = launch.find_available_port("127.0.0.1", 19430)
            with (
                mock.patch.dict(repo_identity.PINNED_RELEASE_PUBLIC_KEYS, {"maya-v2-release-2026": pub.hex()}, clear=False),
                mock.patch.object(cli, "create_engine_from_launch_spec", side_effect=lambda spec, **kw: _R9FakeEngine(spec)),
                mock.patch.object(cli, "_load_tokenizer_for_model", side_effect=_mk_tok),
            ):
                out_b = launch.run_launch(
                    paths=ps_b,
                    host="127.0.0.1",
                    port=free_b,
                    open_browser=False,
                    production=True,
                    probe_binary=False,
                    on_server_ready=_on_ready_b,
                )
            self.assertTrue(out_b.ok, out_b.error)
            self.assertTrue(live_checks["b_c13_ok"].ok and live_checks["b_c13_ok"].reused_existing, f"R6-1 false refusal: {live_checks['b_c13_ok'].error}")
            self.assertFalse(live_checks["b_c12_no"].ok)

    def test_r9_r65_incremental_wide_dir_depth_boundary_import_cancel_and_pre_runner_cancel(self) -> None:
        """R6-5 [P1]:
        1) Wide directory is iterated incrementally via os.scandir and stops immediately at max_entries.
        2) Depth-boundary children (including excluded/hidden names) are charged to max_entries.
        3) Early match followed by a large subtree cancels immediately inside import_model_dir.
        4) Cancellation arriving immediately after prepare_submission and BEFORE runner.run starts
           is NEVER reset by runner entry and cancels with zero writes."""
        with tempfile.TemporaryDirectory(prefix="maya-r9-r65-") as td:
            root = Path(td)

            # (1) Incremental wide directory cutoff
            wide_dir = root / "wide_dir"
            wide_dir.mkdir()
            yielded = {"n": 0}

            class _FakeDirent:
                def __init__(self, idx: int) -> None:
                    self.name = f"file_{idx:05d}.txt"
                    self.path = str(wide_dir / self.name)

                def is_symlink(self) -> bool:
                    return False

                def is_dir(self, follow_symlinks: bool = False) -> bool:
                    return False

                def is_file(self, follow_symlinks: bool = False) -> bool:
                    return True

            class _FakeScandirCtx:
                def __enter__(self) -> "_FakeScandirCtx":
                    return self

                def __exit__(self, *_a: Any) -> None:
                    return None

                def __iter__(self) -> Any:
                    for i in range(5000):
                        yielded["n"] += 1
                        yield _FakeDirent(i)

            with mock.patch("os.scandir", return_value=_FakeScandirCtx()):
                res_wide = gui.MayaSetupWizard.scan_model_dir_once(wide_dir, max_entries=25)
            self.assertTrue(res_wide["entry_capped"])
            self.assertTrue(res_wide["incomplete"])
            self.assertLessEqual(yielded["n"], 27, "R6-5: incremental scandir must stop immediately after max_entries")

            # (2) Depth-boundary children (including hidden dot-dirs) charged to max_entries
            db_dir = root / "depth_boundary"
            sub_l1 = db_dir / "level1"
            sub_l1.mkdir(parents=True)
            for i in range(40):
                (sub_l1 / f".hidden_{i:02d}").mkdir()
            res_db = gui.MayaSetupWizard.scan_model_dir_once(db_dir, max_depth=1, max_entries=15)
            self.assertTrue(res_db["entry_capped"], "R6-5: depth-boundary children must be charged to max_entries")
            self.assertTrue(res_db["depth_pruned"])
            self.assertTrue(res_db["incomplete"])

            # (3) Early match followed by large subtree cancels inside import_model_dir
            huge_dir = root / "early_match_huge"
            _make_gguf(huge_dir / "Mistral-5-Nano-Maya-L.gguf", arch="nemochonk", name="NemoChonk")
            for i in range(25):
                sd = huge_dir / "subtree" / f"s_{i:02d}"
                sd.mkdir(parents=True)
                for j in range(10):
                    (sd / f"pad_{j}.txt").write_text("x", encoding="utf-8")
            cc_imp = downloader.DownloadCancelController()
            mgr_imp = inst_mgr.InstallManager(root / "dd_imp", production=False, cancel_controller=cc_imp)
            real_scandir = os.scandir
            seen_dirs = {"n": 0}

            def _cancel_after_few_scandirs(p_arg: Any) -> Any:
                seen_dirs["n"] += 1
                if seen_dirs["n"] >= 4:
                    cc_imp.cancel()
                return real_scandir(p_arg)

            with mock.patch("os.scandir", side_effect=_cancel_after_few_scandirs):
                with self.assertRaises(downloader.DownloadCancelledError):
                    mgr_imp.import_model_dir(huge_dir, commit=False)
            self.assertLess(seen_dirs["n"], 12, "R6-5: import_model_dir must abort promptly on cancel")

            # (4) Cancel landing in the exact interval between prepare_submission returning and runner.run starting!
            b = self._build_r7_test_bundles(root, version="2.0.0")
            pub = b["pub"]
            dd_c = root / "dd_pre_run_cancel"
            ps_c = maya_paths.resolve_paths(data_dir=dd_c)
            small_dir = root / "small_nc"
            _make_gguf(small_dir / "Mistral-5-Nano-Maya-L.gguf", arch="nemochonk", name="NemoChonk")
            pf_48_128 = bootstrap.SystemPreflight(
                platform_id=ri.current_platform_id(),
                os_name="Linux",
                arch="x86_64",
                cpu_count=8,
                ram_gb=128.0,
                free_disk_gb=190.0,
                data_dir=dd_c,
                writable=True,
                vram_gb=48.0,
                vram_detected=True,
            )
            wiz = gui.MayaSetupWizard(
                bootstrap.BootstrapOptions(
                    data_dir=dd_c,
                    paths=ps_c,
                    from_bundle=b["bundle_bi"],
                    model_id="nemochonk",
                    model_dir=small_dir,
                    backend="cuda",
                    public_key=pub,
                    production=True,
                    allow_loopback_urls=True,
                    probe_binary=False,
                ),
                paths=ps_c,
            )
            st_c = wiz.init_wizard_state(pf_48_128)
            real_run = wiz.runner.run
            done_ev = threading.Event()
            done_res_box: List[bootstrap.BootstrapResult] = []
            vf_box: List[Tuple[Dict[str, Any], bootstrap.BootstrapResult]] = []

            def _cancel_right_at_runner_entry(run_opts_arg: Any, **kw: Any) -> Any:
                # Simulate Cancel arriving AFTER the worker's last pre-runner check and right at runner.run entry!
                wiz.cancel_active_install()
                return real_run(run_opts_arg, **kw)

            with (
                mock.patch.dict(repo_identity.PINNED_RELEASE_PUBLIC_KEYS, {"maya-v2-release-2026": pub.hex()}, clear=False),
                mock.patch.object(wiz.runner, "run", side_effect=_cancel_right_at_runner_entry),
            ):
                th = wiz.start_install_async(
                    st_c,
                    pf_48_128,
                    confirmed_snapshot=wiz.snapshot_displayed_confirmation(st_c),
                    on_validation_failed=lambda u, e: (vf_box.append((u, e)), done_ev.set()),
                    on_done=lambda r: (done_res_box.append(r), done_ev.set()),
                )
                self.assertTrue(done_ev.wait(timeout=5.0))
                th.join(timeout=5.0)
            self.assertEqual(len(vf_box), 0)
            self.assertEqual(len(done_res_box), 1)
            self.assertFalse(done_res_box[0].ok)
            self.assertTrue(done_res_box[0].cancelled, "R6-5: cancel immediately before runner entry must cancel, never reset")
            self.assertEqual(done_res_box[0].mode, "cancelled")
            self.assertFalse((dd_c / "active_release.json").exists())

    def test_r9_l4_implicit_family_quant_in_both_frontends_and_bundle_pack_swap(self) -> None:
        """L4 [P2]:
        1) Valid bundle + NemoChonk folder + --quant Maya-L with --model UNSET works identically in
           BOTH Tk (starting with skip_folder_scan=True) and headless routes, while a Qwen folder +
           --quant Maya-L fails cleanly with mode='catalog'.
        2) Swapping a signed cuda13 bundle for a signed cuda12 bundle between inspection and install
           with --backend cuda13 (and no separate --pack pin) fails closed without publishing."""
        with tempfile.TemporaryDirectory(prefix="maya-r9-l4-") as td:
            root = Path(td)
            plat = ri.current_platform_id()
            seed, pub = crypto.generate_ed25519_keypair(force_pure_python=True)
            b13 = self._build_r7_test_bundles(root / "b_c13", version="2.0.0", signing_keypair=(seed, pub), pack_id="cuda13")
            b12 = self._build_r7_test_bundles(root / "b_c12", version="2.0.0", signing_keypair=(seed, pub), pack_id="cuda12")
            bundle_c13 = b13["bundle_bi"]
            bundle_c12 = b12["bundle_bi"]
            nc_dir = root / "nc_implicit"
            nc_l = _make_gguf(nc_dir / "Mistral-5-Nano-Maya-L.gguf", arch="nemochonk", name="NemoChonk")
            _make_gguf(nc_dir / "Mistral-5-Nano-Maya-S.gguf", arch="nemochonk", name="NemoChonk")
            qwen_dir = root / "qwen_implicit"
            _make_gguf(qwen_dir / "Qwen4-35B-A3B-UD-IQ4_XS.gguf", arch="qwen4exp", name="Qwen4")

            fake_disk = types.SimpleNamespace(total=200 * (1024 ** 3), used=10 * (1024 ** 3), free=190 * (1024 ** 3))
            pf_48_128 = bootstrap.SystemPreflight(
                platform_id=plat,
                os_name="Linux",
                arch="x86_64",
                cpu_count=8,
                ram_gb=128.0,
                free_disk_gb=190.0,
                data_dir=root / "dd_pf",
                writable=True,
                vram_gb=48.0,
                vram_detected=True,
            )

            # (1a) Tk controller path with --model unset, --model-dir nc_dir, --quant Maya-L, skip_folder_scan=True!
            dd_tk = root / "dd_l4_tk"
            ps_tk = maya_paths.resolve_paths(data_dir=dd_tk)
            wiz = gui.MayaSetupWizard(
                bootstrap.BootstrapOptions(
                    data_dir=dd_tk,
                    paths=ps_tk,
                    from_bundle=bundle_c13,
                    model_id=None,
                    model_dir=nc_dir,
                    quant_id="Maya-L",
                    backend="cuda13",
                    public_key=pub,
                    production=True,
                    allow_loopback_urls=True,
                    probe_binary=False,
                ),
                paths=ps_tk,
            )
            # Must NOT crash against CATALOG[0] (Qwen) when Tk starts with skip_folder_scan=True!
            st_tk = wiz.init_wizard_state(pf_48_128, skip_folder_scan=True)
            self.assertFalse(st_tk["model_explicit"])
            self.assertEqual(st_tk["explicit_quant_id"], "Maya-L")
            # Preview scan establishes NemoChonk and validates Maya-L!
            scan_nc = gui.MayaSetupWizard.scan_model_dir_once(nc_dir)
            gen_p = wiz.cancel_folder_scan()
            self.assertTrue(
                wiz.accept_folder_scan_result(st_tk, pf_48_128, generation=gen_p, raw_dir=str(nc_dir), scan_result=scan_nc)
            )
            self.assertEqual(st_tk["selected_model_id"], "nemochonk")
            self.assertEqual(st_tk["selected_quant_id"], "Maya-L")
            with (
                mock.patch.dict(repo_identity.PINNED_RELEASE_PUBLIC_KEYS, {"maya-v2-release-2026": pub.hex()}, clear=False),
                mock.patch.object(bootstrap, "_detect_ram_gb", return_value=128.0),
                mock.patch.object(bootstrap, "_detect_vram_gb", return_value=48.0),
                mock.patch("shutil.disk_usage", return_value=fake_disk),
            ):
                res_tk = wiz.submit_wizard(st_tk, pf_48_128)
            self.assertTrue(res_tk.ok, f"L4 Tk implicit-family Maya-L failed: {res_tk.error}")
            cfg_tk = json.loads((ps_tk.managed_configs_dir / "nemochonk.json").read_text(encoding="utf-8"))
            self.assertEqual(cfg_tk["quant"], "Maya-L")
            self.assertEqual(Path(cfg_tk["model_path"]).resolve(), nc_l.resolve())

            # (1b) Headless route produces the exact same result!
            dd_hl = root / "dd_l4_hl"
            ps_hl = maya_paths.resolve_paths(data_dir=dd_hl)
            with mock.patch.dict(repo_identity.PINNED_RELEASE_PUBLIC_KEYS, {"maya-v2-release-2026": pub.hex()}, clear=False):
                res_hl = gui.run_wizard(
                    bootstrap.BootstrapOptions(
                        data_dir=dd_hl,
                        paths=ps_hl,
                        from_bundle=bundle_c13,
                        model_id=None,
                        model_dir=nc_dir,
                        quant_id="Maya-L",
                        backend="cuda13",
                        public_key=pub,
                        production=True,
                        allow_loopback_urls=True,
                        probe_binary=False,
                    ),
                    headless=True,
                )
            self.assertTrue(res_hl.ok, f"L4 headless implicit-family Maya-L failed: {res_hl.error}")
            self.assertEqual(json.loads((ps_hl.managed_configs_dir / "nemochonk.json").read_text(encoding="utf-8"))["quant"], "Maya-L")

            # (1c) Real mismatch (Qwen folder + --quant Maya-L, --model unset) fails cleanly with mode='catalog'!
            wiz_bad = gui.MayaSetupWizard(
                bootstrap.BootstrapOptions(
                    data_dir=root / "dd_l4_bad",
                    from_bundle=bundle_c13,
                    model_id=None,
                    model_dir=qwen_dir,
                    quant_id="Maya-L",
                    backend="cuda13",
                    public_key=pub,
                    production=True,
                    allow_loopback_urls=True,
                    probe_binary=False,
                )
            )
            st_bad = wiz_bad.init_wizard_state(pf_48_128, skip_folder_scan=True)
            opts_bad, err_bad = wiz_bad.prepare_submission(st_bad, pf_48_128)
            self.assertIsNone(opts_bad)
            self.assertIsNotNone(err_bad)
            self.assertEqual(err_bad.mode, "catalog")

            # (2) Exact pack at publication: swap cuda13 bundle -> valid signed cuda12 bundle AFTER inspection!
            dd_swap = root / "dd_l4_swap"
            ps_swap = maya_paths.resolve_paths(data_dir=dd_swap)
            target_bundle = root / "swappable_bundle.zip"
            shutil.copy2(bundle_c13, target_bundle)
            real_inspect = inst_mgr.InstallManager.inspect_bundle_release_plan

            def _swap_to_c12_after_inspect(self_m: Any, bpath: Any, *a: Any, **kw: Any) -> Any:
                plan_out = real_inspect(self_m, bpath, *a, **kw)
                shutil.copy2(bundle_c12, target_bundle)
                return plan_out

            with (
                mock.patch.dict(repo_identity.PINNED_RELEASE_PUBLIC_KEYS, {"maya-v2-release-2026": pub.hex()}, clear=False),
                mock.patch.object(inst_mgr.InstallManager, "inspect_bundle_release_plan", autospec=True, side_effect=_swap_to_c12_after_inspect),
            ):
                res_swap = bootstrap.run_headless_bootstrap(
                    bootstrap.BootstrapOptions(
                        data_dir=dd_swap,
                        paths=ps_swap,
                        from_bundle=target_bundle,
                        model_id="nemochonk",
                        model_dir=nc_dir,
                        quant_id="Maya-L",
                        backend="cuda13",
                        public_key=pub,
                        production=True,
                        allow_loopback_urls=True,
                        probe_binary=False,
                    )
                )
            self.assertFalse(res_swap.ok, "L4: bundle swap cuda13 -> cuda12 after inspection must fail closed")
            self.assertFalse((dd_swap / "active_release.json").exists())
            self.assertFalse((ps_swap.managed_configs_dir / "nemochonk.json").exists())

            # Defense in depth: even direct install_from_bundle without expected_index_sha256 rejects
            # required_backend_pack='cuda13' against a cuda12 bundle at final staged verification!
            dd_def = root / "dd_l4_def"
            ps_def = maya_paths.resolve_paths(data_dir=dd_def)
            mgr_def = inst_mgr.create_official_install_manager(dd_def, public_key=pub, production=True, allow_loopback_urls=True)
            imp_def = mgr_def.import_model_dir(nc_dir, model_id="nemochonk", commit=False)
            runner_def = bootstrap.BootstrapRunner(ps_def)
            staged_c13 = runner_def._stage_managed_config_payload(
                ps_def,
                catalog.resolve_catalog_model("nemochonk"),
                imp_def,
                quant_id="Maya-L",
                backend="cuda13",
                available_packs=("cuda13",),
                enforce_pack_membership=True,
            )
            self.assertEqual(staged_c13["required_backend_pack"], "cuda13")
            with mock.patch.dict(repo_identity.PINNED_RELEASE_PUBLIC_KEYS, {"maya-v2-release-2026": pub.hex()}, clear=False):
                with self.assertRaises(inst_mgr.InstallError):
                    mgr_def.install_from_bundle(
                        bundle_c12,
                        public_key=pub,
                        probe_binary=False,
                        staged_model_commit=staged_c13,
                    )
            self.assertFalse((dd_def / "active_release.json").exists())

    def test_r9_r72_hidden_subdir_discovery_unreadable_incomplete_and_no_unconfirmed_binding(self) -> None:
        """R7-2 [P2]:
        1) Only valid Maya-L weight inside hidden DIR/.weights/NemoChonk-Maya-L.gguf (no pointer) is
           discovered by preview and installed cleanly with automatic quantisation.
        2) Unreadable subdirectory OSError marks scan truncated=True, incomplete=True, unreadable_subtree=True
           and refuses to bind fallback recommended Maya-S.
        3) Existing folder with valid untagged weight filename (custom_weights.gguf) never binds
           unconfirmed recommended Maya-S and installs cleanly."""
        with tempfile.TemporaryDirectory(prefix="maya-r9-r72-") as td:
            root = Path(td)
            b = self._build_r7_test_bundles(root, version="2.0.0")
            pub = b["pub"]
            fake_disk = types.SimpleNamespace(total=200 * (1024 ** 3), used=10 * (1024 ** 3), free=190 * (1024 ** 3))
            pf_48_128 = bootstrap.SystemPreflight(
                platform_id=ri.current_platform_id(),
                os_name="Linux",
                arch="x86_64",
                cpu_count=8,
                ram_gb=128.0,
                free_disk_gb=190.0,
                data_dir=root / "dd_pf",
                writable=True,
                vram_gb=48.0,
                vram_detected=True,
            )

            # (1) Hidden .weights subdirectory without pointer
            hid_dir = root / "hid_nc"
            hid_l = _make_gguf(hid_dir / ".weights" / "NemoChonk-Maya-L.gguf", arch="nemochonk", name="NemoChonk")
            scan_hid = gui.MayaSetupWizard.scan_model_dir_once(hid_dir)
            self.assertFalse(scan_hid["incomplete"])
            self.assertEqual(scan_hid["by_model"]["nemochonk"], ("Maya-L", ("Maya-L",)))

            dd_h = root / "dd_r9_r72_hid"
            ps_h = maya_paths.resolve_paths(data_dir=dd_h)
            wiz_h = gui.MayaSetupWizard(
                bootstrap.BootstrapOptions(
                    data_dir=dd_h,
                    paths=ps_h,
                    from_bundle=b["bundle_bi"],
                    model_id="nemochonk",
                    model_dir=hid_dir,
                    backend="cuda",
                    public_key=pub,
                    production=True,
                    allow_loopback_urls=True,
                    probe_binary=False,
                ),
                paths=ps_h,
            )
            st_h = wiz_h.init_wizard_state(pf_48_128)
            self.assertEqual(st_h["selected_quant_id"], "Maya-L")
            with (
                mock.patch.dict(repo_identity.PINNED_RELEASE_PUBLIC_KEYS, {"maya-v2-release-2026": pub.hex()}, clear=False),
                mock.patch.object(bootstrap, "_detect_ram_gb", return_value=128.0),
                mock.patch.object(bootstrap, "_detect_vram_gb", return_value=48.0),
                mock.patch("shutil.disk_usage", return_value=fake_disk),
            ):
                res_h = wiz_h.submit_wizard(st_h, pf_48_128)
            self.assertTrue(res_h.ok, f"R7-2 hidden .weights install failed: {res_h.error}")
            cfg_h = json.loads((ps_h.managed_configs_dir / "nemochonk.json").read_text(encoding="utf-8"))
            self.assertEqual(cfg_h["quant"], "Maya-L")
            self.assertEqual(Path(cfg_h["model_path"]).resolve(), hid_l.resolve())

            # (2) Unreadable subtree OSError marks incomplete=True and never binds fallback Maya-S
            unr_dir = root / "unreadable_tree"
            locked_sub = unr_dir / "locked_sub"
            locked_sub.mkdir(parents=True)
            real_scandir = os.scandir

            def _deny_locked_sub(p_arg: Any) -> Any:
                if Path(p_arg).resolve() == locked_sub.resolve():
                    raise PermissionError("simulated unreadable subtree")
                return real_scandir(p_arg)

            with mock.patch("os.scandir", side_effect=_deny_locked_sub):
                scan_unr = gui.MayaSetupWizard.scan_model_dir_once(unr_dir)
                self.assertTrue(scan_unr["truncated"])
                self.assertTrue(scan_unr["incomplete"])
                self.assertTrue(scan_unr["unreadable_subtree"])
                st_u = wiz_h.init_wizard_state(pf_48_128, skip_folder_scan=True)
                st_u["model_dir"] = str(unr_dir)
                opts_u, err_u = wiz_h.prepare_submission(st_u, pf_48_128)
            self.assertIsNone(opts_u)
            self.assertIsNotNone(err_u)
            self.assertEqual(err_u.mode, "config")
            self.assertIsNone(wiz_h.build_submit_options(st_u).quant_id)

            # (3) Existing folder with valid untagged weight filename never binds unconfirmed Maya-S!
            untagged_dir = root / "untagged_nc"
            custom_f = _make_gguf(untagged_dir / "custom_weights.gguf", arch="nemochonk", name="NemoChonk")
            dd_ut = root / "dd_r9_r72_untagged"
            ps_ut = maya_paths.resolve_paths(data_dir=dd_ut)
            wiz_ut = gui.MayaSetupWizard(
                bootstrap.BootstrapOptions(
                    data_dir=dd_ut,
                    paths=ps_ut,
                    from_bundle=b["bundle_bi"],
                    model_id="nemochonk",
                    model_dir=untagged_dir,
                    backend="cuda",
                    public_key=pub,
                    production=True,
                    allow_loopback_urls=True,
                    probe_binary=False,
                ),
                paths=ps_ut,
            )
            st_ut = wiz_ut.init_wizard_state(pf_48_128)
            self.assertIsNone(
                wiz_ut.build_submit_options(st_ut).quant_id,
                "R7-2: existing folder without positive quant tag match must not bind fallback Maya-S",
            )
            with (
                mock.patch.dict(repo_identity.PINNED_RELEASE_PUBLIC_KEYS, {"maya-v2-release-2026": pub.hex()}, clear=False),
                mock.patch.object(bootstrap, "_detect_ram_gb", return_value=128.0),
                mock.patch.object(bootstrap, "_detect_vram_gb", return_value=48.0),
                mock.patch("shutil.disk_usage", return_value=fake_disk),
            ):
                res_ut = wiz_ut.submit_wizard(st_ut, pf_48_128)
            self.assertTrue(res_ut.ok, f"R7-2 untagged folder install failed: {res_ut.error}")
            self.assertEqual(Path(json.loads((ps_ut.managed_configs_dir / "nemochonk.json").read_text(encoding="utf-8"))["model_path"]).resolve(), custom_f.resolve())

    def test_r9_maya_app_spdx_headers_are_mit(self) -> None:
        """All Python files under maya_app/, 7 packaging scripts, pyproject.toml, and 16 MIT SDK headers must carry MIT SPDX headers (zero Attribution-1.0)."""
        maya_app_root = REPO_ROOT / "maya_app"
        py_files = sorted(maya_app_root.rglob("*.py"))
        self.assertGreaterEqual(len(py_files), 36)
        for p in py_files:
            head = "\n".join(p.read_text(encoding="utf-8").splitlines()[:5])
            self.assertIn("SPDX-License-Identifier: MIT", head, f"missing MIT SPDX header in {p}")
            self.assertNotIn("LicenseRef-Maya-Attribution-1.0", head, f"mislabelled Attribution SPDX header in {p}")
        for rel in (
            "packaging/linux/build-installer.sh",
            "packaging/linux/install.py",
            "packaging/windows/MayaEngine.iss",
            "packaging/windows/build-installer.ps1",
            "packaging/windows/install-per-user.ps1",
            "packaging/windows/launcher.pyw",
            "packaging/windows/uninstall.ps1",
            "pyproject.toml",
            "tools/export_release_catalogue.py",
        ):
            head = "\n".join((REPO_ROOT / rel).read_text(encoding="utf-8").splitlines()[:5])
            self.assertIn("SPDX-License-Identifier: MIT", head, f"missing MIT SPDX header in {rel}")
            self.assertNotIn("LicenseRef-Maya-Attribution-1.0", head, f"mislabelled Attribution SPDX header in {rel}")
        sdk_dir = REPO_ROOT / "maya-core" / "include" / "maya"
        for hdr in sorted(sdk_dir.iterdir()):
            head = "\n".join(hdr.read_text(encoding="utf-8").splitlines()[:5])
            if hdr.name == "maya_gpu.h":
                self.assertIn("SPDX-License-Identifier: Apache-2.0", head, "maya_gpu.h must be Apache-2.0")
            else:
                self.assertIn("SPDX-License-Identifier: MIT", head, f"SDK header {hdr.name} must be MIT")


if __name__ == "__main__":
    unittest.main()
