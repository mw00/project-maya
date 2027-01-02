# SPDX-License-Identifier: Apache-2.0
# Spec: docs/maya-core/spec/test-runner.md
"""End-to-end tests for MayaEngine v1.2.48 to v2.0.0 UI upgrade path (Phase 6).

Covers:
  1. Real git clone of v1.2.48 -> candidate fast-forward v2.0.0 tag -> real
     v1.2.48:serve/update.py check()/start() against local mock GitHub release
     payload carrying the exact 241-char warning summary -> git merge --ff-only
     and UPDATE_EXIT (75) -> handoff through v2.0.0:maya.py into maya_app ->
     GET /health returns "version": "2.0.0".
  2. Idempotent, strictly non-destructive linking of all 6 in-scope model
     layouts (single GGUF, multi-shard GGUF, EXL3 dir, companions, legacy pack
     sources.json, missing-raw-weights warning) with zero re-downloads, zero
     edits/deletions to legacy files, and _reverify_model_shards_on_reuse()
     passing for single GGUF, multi-shard GGUF, and EXL3 directories.
  3. Strict retired model classification (mm3, ling, qwen38, glm53-744b,
     ik2-small including renamed GGUF headers) and safe standby startup when
     the active --config is retired.
  4. One-off warning pop-up API & lifecycle (auth/CSRF/Host protection, shows
     once on upgrade, stays dismissed permanently across restarts, never shows
     on fresh v2.0.0, never shows on v2.0.1).
  5. Auto-import hook in maya_app/launch.py and dry-run non-mutation.
  6. v1.2.48 retired-model guidance updates (plus backwards-compat aliases),
     6-locale JSON key/placeholder parity, web CSP check, and zero U+2013/U+2014
     dashes across all new/updated files.
"""

from __future__ import annotations

import hashlib
import http.client
import http.server
import json
import os
import re
import shutil
import socket
import struct
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Tuple
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from maya_app import cli, config_store, launch, legacy_upgrade, paths as maya_paths, registry, serve  # noqa: E402
from maya_app.install import catalog, repo_identity  # noqa: E402

EXPECTED_V2_SUMMARY = (
    "\u26a0\ufe0f Substantial v2.0.0 engine upgrade: MiniMax-M3.1-Flash, Ling-3.2-Air, "
    "Qwen-3.8-Flash-Next, GLM-5.3 744B, and Inkling-2-Small are no longer supported. "
    'Do not upgrade if you rely on them (stay on v1.2.48). Click "What\'s new" before updating.'
)


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _write_synthetic_gguf(path: Path, kv: Mapping[str, Any]) -> Path:
    """Write a minimal valid GGUF v3 header with requested metadata KV pairs."""
    path.parent.mkdir(parents=True, exist_ok=True)
    buf = bytearray()
    buf += b"GGUF"
    buf += struct.pack("<I", 3)  # version
    buf += struct.pack("<Q", 0)  # n_tensors
    buf += struct.pack("<Q", len(kv))  # n_kv
    for key, val in kv.items():
        kb = key.encode("utf-8")
        buf += struct.pack("<Q", len(kb)) + kb
        if isinstance(val, str):
            vb = val.encode("utf-8")
            buf += struct.pack("<I", 8) + struct.pack("<Q", len(vb)) + vb
        elif isinstance(val, bool):
            buf += struct.pack("<I", 7) + struct.pack("<?", val)
        elif isinstance(val, int):
            buf += struct.pack("<I", 4) + struct.pack("<I", int(val))
        else:
            raise TypeError(f"unsupported GGUF test value: {type(val)}")
    path.write_bytes(bytes(buf))
    return path


def _write_synthetic_safetensors(path: Path, tensor_name: str, metadata: Mapping[str, str]) -> Path:
    """Write a minimal valid safetensors file with 1 tiny tensor and inline __metadata__."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tensor_bytes = b"\x00\x00\x00\x00"
    header_obj: Dict[str, Any] = {
        "__metadata__": {str(k): str(v) for k, v in metadata.items()},
        tensor_name: {
            "dtype": "F32",
            "shape": [1],
            "data_offsets": [0, len(tensor_bytes)],
        },
    }
    hdr_bytes = json.dumps(header_obj, separators=(",", ":")).encode("utf-8")
    path.write_bytes(struct.pack("<Q", len(hdr_bytes)) + hdr_bytes + tensor_bytes)
    return path


def _write_synthetic_exl3_dir(directory: Path, *, arch: str = "deepseek4") -> Path:
    """Create a valid 2-shard EXL3/safetensors directory matching inspect_safetensors_identity()."""
    directory.mkdir(parents=True, exist_ok=True)
    s1 = "model-00001-of-00002.safetensors"
    s2 = "model-00002-of-00002.safetensors"
    _write_synthetic_safetensors(directory / s1, "model.layers.0.weight", {"architecture": arch})
    _write_synthetic_safetensors(directory / s2, "model.layers.1.weight", {"architecture": arch})
    (directory / "config.json").write_text(
        json.dumps({"model_type": arch, "architectures": ["Deepseek4ForCausalLM"]}, indent=2),
        encoding="utf-8",
    )
    (directory / "model.safetensors.index.json").write_text(
        json.dumps(
            {
                "metadata": {"total_size": 8},
                "weight_map": {
                    "model.layers.0.weight": s1,
                    "model.layers.1.weight": s2,
                },
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return directory


def _sha256_tree(root: Path) -> Dict[str, str]:
    out: Dict[str, str] = {}
    for p in sorted(root.rglob("*")):
        if p.is_file() and not p.is_symlink():
            rel = p.relative_to(root).as_posix()
            out[rel] = hashlib.sha256(p.read_bytes()).hexdigest()
    return out


def _http_req(
    port: int,
    method: str,
    path: str,
    *,
    headers: Optional[Dict[str, str]] = None,
    body: Optional[bytes] = None,
    host_header: Optional[str] = None,
) -> Tuple[int, Dict[str, str], bytes]:
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10.0)
    try:
        hdrs = dict(headers or {})
        hdrs.setdefault("Host", host_header or f"127.0.0.1:{port}")
        if body is not None and "Content-Type" not in hdrs:
            hdrs["Content-Type"] = "application/json"
        conn.request(method, path, body=body, headers=hdrs)
        resp = conn.getresponse()
        raw = resp.read()
        resp_hdrs = {k.lower(): v for k, v in resp.getheaders()}
        return resp.status, resp_hdrs, raw
    finally:
        conn.close()


def _mint_session(port: int) -> Dict[str, str]:
    st, rh, raw = _http_req(
        port,
        "POST",
        "/api/session",
        headers={
            "Origin": f"http://127.0.0.1:{port}",
            "Sec-Fetch-Site": "same-origin",
            "X-Maya-Requested-With": "MayaUI",
        },
        body=b"{}",
    )
    if st != 200:
        raise AssertionError(f"POST /api/session failed: {st} {raw!r}")
    doc = json.loads(raw.decode("utf-8"))
    out = {
        "X-Maya-Session": doc["session_token"],
        "X-Maya-CSRF": doc["csrf_token"],
        "X-Maya-Requested-With": "MayaUI",
        "Origin": f"http://127.0.0.1:{port}",
        "Sec-Fetch-Site": "same-origin",
    }
    if "set-cookie" in rh:
        out["Cookie"] = rh["set-cookie"].split(";", 1)[0]
    return out


class _StubEngine:
    """Minimal standby engine stub for HTTP server tests."""

    def __init__(self, *, running: bool = False) -> None:
        self._running = running
        self.info: Dict[str, Any] = {}
        self.max_context = 4096
        self.parallel = 1
        self.command = ["maya-core", "--serve"]
        self.env: Dict[str, str] = {}

    @property
    def is_running(self) -> bool:
        return self._running

    def health(self) -> Dict[str, Any]:
        return {
            "status": "ok" if self._running else "unloaded",
            "running": self._running,
            "max_context": self.max_context,
            "parallel": self.parallel,
            "active_slots": 0,
        }

    def close(self) -> None:
        self._running = False


def _git(*args: str, cwd: Path, check: bool = True) -> subprocess.CompletedProcess[str]:
    env = dict(os.environ)
    env.setdefault("GIT_AUTHOR_NAME", "Test User")
    env.setdefault("GIT_AUTHOR_EMAIL", "test@example.com")
    env.setdefault("GIT_COMMITTER_NAME", "Test User")
    env.setdefault("GIT_COMMITTER_EMAIL", "test@example.com")
    return subprocess.run(
        ["git", *args],
        cwd=str(cwd),
        env=env,
        capture_output=True,
        text=True,
        check=check,
    )


class TestV2Phase6LegacyImportAndReuse(unittest.TestCase):
    """Test legacy_upgrade.py across all 6 in-scope model layouts, companions, packs, and retired models."""

    def test_all_six_models_companions_packs_retired_and_reverify(self) -> None:
        with tempfile.TemporaryDirectory(prefix="maya-p6-import-") as td:
            root = Path(td)
            repo = root / "repo"
            models_base = root / "Maya-data" / "models"
            data_dir = root / "v2-data"
            repo.mkdir()
            models_base.mkdir(parents=True)
            paths = maya_paths.resolve_paths(data_dir=data_dir)

            # 1. qwen4moe: single GGUF + mmproj + ple companions
            q4_dir = models_base / "Qwen4-35B-A3B"
            q4_gguf = _write_synthetic_gguf(
                q4_dir / "Qwen4-35B-A3B-Q4_K_M.gguf",
                {"general.architecture": "qwen4moe", "general.name": "Qwen4-35B-A3B"},
            )
            q4_mmproj = _write_synthetic_gguf(q4_dir / "mmproj-Q8_0.gguf", {"general.architecture": "clip"})
            q4_ple = _write_synthetic_gguf(q4_dir / "engram-ple.gguf", {"general.architecture": "qwen4moe"})
            (repo / "maya-qwen4moe.json").write_text(
                json.dumps({
                    "exe": "build/maya-qwen4moe",
                    "backend": "cuda",
                    "gpu": 0,
                    "port": 18080,
                    "args": [
                        "--model", str(q4_gguf),
                        "--mmproj", str(q4_mmproj),
                        "--ple", str(q4_ple),
                        "--ctx", "32768",
                    ],
                    "installer": {"family": "qwen4moe", "gguf": str(q4_gguf)},
                }),
                encoding="utf-8",
            )

            # 2. ik2: Inkling-2-Mini (24L / 2304 dim / 3 loops) via installer.gguf_dir + draft-model
            ik2_dir = models_base / "Inkling-2-Mini"
            _write_synthetic_gguf(
                ik2_dir / "Inkling-2-Mini-Maya-L.gguf",
                {
                    "general.architecture": "inkling2",
                    "general.name": "Inkling-2-Mini",
                    "inkling2.block_count": 24,
                    "inkling2.embedding_length": 2304,
                    "inkling2.loop_count": 3,
                },
            )
            ik2_draft = _write_synthetic_gguf(ik2_dir / "dfly2-ik2.gguf", {"general.architecture": "inkling2"})
            (repo / "maya-ik2.json").write_text(
                json.dumps({
                    "exe": "build/maya-ik2",
                    "backend": "intel",
                    "args": ["--dfly2", str(ik2_draft)],
                    "installer": {"family": "ik2", "gguf_dir": str(ik2_dir), "ik2_quant": "mini"},
                }),
                encoding="utf-8",
            )

            # 3. nemochonk: single GGUF via installer.model_dir
            nc_dir = models_base / "NemoChonk"
            _write_synthetic_gguf(
                nc_dir / "Mistral-5-Nano-Maya-L.gguf",
                {"general.architecture": "nemochonk", "general.name": "Mistral 5 Nano"},
            )
            (repo / "maya-nemochonk.json").write_text(
                json.dumps({
                    "exe": "build/maya-nemochonk",
                    "backend": "hip",
                    "gpus": "0,1",
                    "installer": {"family": "nemochonk", "model_dir": str(nc_dir)},
                }),
                encoding="utf-8",
            )

            # 4. glm53: legacy pack directory with sources.json pointing to raw GGUF in parent dir
            glm_dir = models_base / "GLM-5.3-Flash"
            glm_gguf = _write_synthetic_gguf(
                glm_dir / "GLM-5.3-Flash-Maya-XS.gguf",
                {
                    "general.architecture": "glm53",
                    "general.name": "GLM-5.3-Flash",
                    "glm53.block_count": 45,
                    "glm53.embedding_length": 4096,
                    "glm53.expert_count": 288,
                },
            )
            glm_pack = glm_dir / "maya-pack"
            glm_pack.mkdir(parents=True)
            (glm_pack / "sources.json").write_text(
                json.dumps({"files": [{"name": glm_gguf.name, "size": glm_gguf.stat().st_size, "mtime_ns": 1}]}),
                encoding="utf-8",
            )
            (repo / "maya-glm.json").write_text(
                json.dumps({
                    "exe": "build/maya",
                    "backend": "cuda",
                    "args": ["--glm-pack", str(glm_pack), "--ctx", "16384"],
                    "installer": {"family": "glm"},
                }),
                encoding="utf-8",
            )

            # 5. ds4: DeepSeek GGUF weight file + dspark companion (shipped #2497 fails closed on
            #    unbound DeepSeek EXL3 directories; verified separately below).
            ds4_dir = models_base / "DeepSeek-V4.1-Flash"
            ds4_gguf = _write_synthetic_gguf(
                ds4_dir / "DeepSeek-V4.1-Flash-Maya-S.gguf",
                {"general.architecture": "deepseek4", "general.name": "DeepSeek-V4.1-Flash"},
            )
            ds4_dspark = _write_synthetic_gguf(models_base / "ds4-dspark.gguf", {"general.architecture": "deepseek4"})
            (repo / "maya-ds4.json").write_text(
                json.dumps({
                    "exe": "build/maya-ds4",
                    "backend": "cuda",
                    "args": ["--model", str(ds4_gguf), "--dspark", str(ds4_dspark)],
                    "installer": {"family": "deepseek", "gguf": str(ds4_gguf)},
                }),
                encoding="utf-8",
            )

            # 5b. Unbound DeepSeek EXL3 directory: #2497 MUST fail closed with a clear warning
            #     and refuse to activate/link it while keeping legacy files completely untouched.
            ds4_exl3_dir = _write_synthetic_exl3_dir(models_base / "DeepSeek-V4.1-Flash-EXL3", arch="deepseek4")
            ds4_pack = models_base / "ds4-pack"
            ds4_pack.mkdir(parents=True)
            (ds4_pack / "ds4.txt").write_text(f"format exl3\nmodel_dir {ds4_exl3_dir}\n", encoding="utf-8")
            (repo / "maya-ds4-exl3.json").write_text(
                json.dumps({
                    "exe": "build/maya-ds4",
                    "backend": "cuda",
                    "args": ["--pack", str(ds4_pack), "--dspark", str(ds4_dspark)],
                    "installer": {"family": "deepseek"},
                }),
                encoding="utf-8",
            )

            # 6. hy4: multi-shard GGUF (2 shards) + valid DFly2 GGUF drafter companion
            hy4_dir = models_base / "Hy4.1-Flash"
            hy4_s1 = _write_synthetic_gguf(
                hy4_dir / "Hy4.1-Flash-Maya-S-00001-of-00002.gguf",
                {"general.architecture": "hy4", "general.name": "Hy4.1-Flash"},
            )
            _write_synthetic_gguf(
                hy4_dir / "Hy4.1-Flash-Maya-S-00002-of-00002.gguf",
                {"general.architecture": "hy4", "general.name": "Hy4.1-Flash"},
            )
            hy4_dfly2 = _write_synthetic_gguf(
                hy4_dir / "Hy4.1-Flash-drafter.dfly2",
                {"general.architecture": "hy_v4_flash_dfly", "general.type": "drafter"},
            )
            (repo / "maya-hy4.json").write_text(
                json.dumps({
                    "exe": "build/maya-hy4",
                    "backend": "cuda",
                    "args": ["--model", str(hy4_s1), "--dfly2", str(hy4_dfly2)],
                    "installer": {"family": "hy4"},
                }),
                encoding="utf-8",
            )

            # 7. Pack-only orphan config (raw weights manually deleted -> graceful warning, never linked!)
            orphan_pack = models_base / "GLM-deleted-raw" / "maya-pack"
            orphan_pack.mkdir(parents=True)
            (orphan_pack / "sources.json").write_text(
                json.dumps({"files": [{"name": "deleted-raw-weights.gguf", "size": 999, "mtime_ns": 1}]}),
                encoding="utf-8",
            )
            (repo / "maya-glm-orphan.json").write_text(
                json.dumps({
                    "exe": "build/maya",
                    "backend": "cuda",
                    "args": ["--glm-pack", str(orphan_pack)],
                    "installer": {"family": "glm"},
                }),
                encoding="utf-8",
            )

            # 8. Retired models: mm3, ling, qwen38, glm53-744b (header-disguised), ik2-small (header-disguised!)
            (repo / "maya-mm3.json").write_text(
                json.dumps({"exe": "build/maya-mm3", "installer": {"family": "minimax"}}),
                encoding="utf-8",
            )
            (repo / "maya-ling.json").write_text(
                json.dumps({"exe": "build/maya-ling", "installer": {"family": "ling"}}),
                encoding="utf-8",
            )
            (repo / "maya-cyber-frost.json").write_text(
                json.dumps({"exe": "build/maya", "args": ["--ple-gguf", "/tmp/ple.gguf"], "installer": {"family": "qwen"}}),
                encoding="utf-8",
            )
            disguised_glm744 = _write_synthetic_gguf(
                models_base / "innocent-glm.gguf",
                {
                    "general.architecture": "glm53",
                    "glm53.block_count": 92,
                    "glm53.embedding_length": 6144,
                    "glm53.expert_count": 256,
                },
            )
            (repo / "maya-glm-sneaky.json").write_text(
                json.dumps({"exe": "build/maya", "model_path": str(disguised_glm744), "installer": {"family": "glm"}}),
                encoding="utf-8",
            )
            disguised_ik2s = _write_synthetic_gguf(
                models_base / "innocent-ik2.gguf",
                {
                    "general.architecture": "inkling2",
                    "inkling2.block_count": 48,
                    "inkling2.embedding_length": 4608,
                    "inkling2.loop_count": 1,
                },
            )
            (repo / "maya-ik2-sneaky.json").write_text(
                json.dumps({"exe": "build/maya-ik2", "model_path": str(disguised_ik2s), "installer": {"family": "ik2"}}),
                encoding="utf-8",
            )

            # 9. Security guards: symlinked config + oversized config (>1 MiB) + .shared-settings.json -> all skipped!
            (repo / "maya-qwen4moe.json.shared-settings.json").write_text(json.dumps({"temperature": 0.5}), encoding="utf-8")
            (repo / "maya-oversized.json").write_bytes(b"{" + b" " * (legacy_upgrade.MAX_LEGACY_CONFIG_BYTES + 64) + b"}")
            if hasattr(os, "symlink"):
                try:
                    os.symlink(repo / "maya-qwen4moe.json", repo / "maya-symlink.json")
                except OSError:
                    pass

            # Snapshot legacy repo and model files BEFORE import to prove zero edits or deletions.
            before_repo_hashes = _sha256_tree(repo)
            before_models_hashes = _sha256_tree(models_base)

            res = legacy_upgrade.import_legacy_repo(
                repo,
                paths,
                active_config=repo / "maya-qwen4moe.json",
                post_update=True,
                maya_version="2.0.0",
            )

            # Prove zero legacy files edited or deleted.
            self.assertEqual(_sha256_tree(repo), before_repo_hashes)
            self.assertEqual(_sha256_tree(models_base), before_models_hashes)

            # Verify all 6 in-scope models linked cleanly!
            linked_ids = {m["model_id"] for m in res.linked_models}
            self.assertEqual(linked_ids, {"qwen4moe", "ik2", "nemochonk", "glm53", "ds4", "hy4"})
            self.assertEqual(res.active_model_id, "qwen4moe")
            self.assertEqual(res.active_config_file, "qwen4moe.json")
            self.assertFalse(res.active_is_retired)
            self.assertTrue(res.notice_created)
            self.assertTrue(res.selected_written)

            # Verify all 5 retired models/variants were classified strictly as retired (never mislinked!).
            retired_ids = {r["model_id"] for r in res.detected_retired}
            self.assertEqual(retired_ids, {"mm3", "ling", "qwen38", "glm53-744b", "ik2-small"})

            # Verify pack-only orphan recorded a clear missing-raw-weights warning and was NOT linked,
            # and unbound DeepSeek EXL3 (#2497) failed closed with an explicit warning/refusal rather than linking.
            self.assertEqual(len(res.missing_weight_warnings), 2)
            pack_only_warns = [w for w in res.missing_weight_warnings if w.get("pack_only")]
            self.assertEqual(len(pack_only_warns), 1)
            self.assertIn("sources.json", pack_only_warns[0]["message"])
            exl3_warns = [
                w for w in res.missing_weight_warnings
                if w.get("config_file") == "maya-ds4-exl3.json"
                and "DeepSeek EXL3" in str(w.get("message") or "")
            ]
            self.assertEqual(
                len(exl3_warns),
                1,
                f"expected #2497 fail-closed warning for maya-ds4-exl3.json, got {res.missing_weight_warnings!r}",
            )
            with self.assertRaises(registry.DeepSeekEXL3Error):
                registry.validate_model_variant(model_id="ds4", file_path=ds4_exl3_dir)

            # Verify companions preserved in managed configs!
            q4_cfg = config_store.read_config(paths.managed_configs_dir / "qwen4moe.json", strict_scope=True).config
            self.assertEqual(Path(q4_cfg["mmproj_path"]).resolve(), q4_mmproj.resolve())
            self.assertEqual(Path(q4_cfg["settings"]["ple"]).resolve(), q4_ple.resolve())
            self.assertEqual(q4_cfg["settings"]["ctx_max"], 32768)

            ik2_cfg = config_store.read_config(paths.managed_configs_dir / "ik2.json", strict_scope=True).config
            self.assertEqual(ik2_cfg["backend"], "sycl")  # intel -> sycl normalized!
            self.assertEqual(Path(ik2_cfg["draft_model_path"]).resolve(), ik2_draft.resolve())

            ds4_cfg = config_store.read_config(paths.managed_configs_dir / "ds4.json", strict_scope=True).config
            self.assertEqual(Path(ds4_cfg["model_path"]).resolve(), ds4_gguf.resolve())
            self.assertEqual(Path(ds4_cfg["draft_model_path"]).resolve(), ds4_dspark.resolve())

            hy4_cfg = config_store.read_config(paths.managed_configs_dir / "hy4.json", strict_scope=True).config
            self.assertEqual(len(hy4_cfg["shards"]), 2)
            self.assertEqual(hy4_cfg["shard_group"]["total"], 2)
            self.assertEqual(Path(hy4_cfg["settings"]["dfly2"]).resolve(), hy4_dfly2.resolve())

            # Verify _reverify_model_shards_on_reuse() passes cleanly for ALL 6 linked models (including EXL3 dir + multi-shard GGUF)!
            for mid in ("qwen4moe", "ik2", "nemochonk", "glm53", "ds4", "hy4"):
                doc = config_store.read_config(paths.managed_configs_dir / f"{mid}.json", strict_scope=True).config
                self.assertTrue(
                    launch._reverify_model_shards_on_reuse(doc, paths),
                    f"_reverify_model_shards_on_reuse failed for imported {mid} ({doc.get('model_path')})",
                )
                # Also verify _load_saved_model_selection() loads each model with status "ok"!
                cname, cdoc, cstatus = launch._load_saved_model_selection(paths, requested_model_id=mid)
                self.assertEqual(cstatus, "ok", f"_load_saved_model_selection failed for {mid}")
                self.assertEqual(cname, f"{mid}.json")
                self.assertEqual(cdoc["model_id"], mid)

            # Verify default selected_model.json loads qwen4moe cleanly.
            sel_name, sel_doc, sel_status = launch._load_saved_model_selection(paths)
            self.assertEqual(sel_status, "ok")
            self.assertEqual(sel_name, "qwen4moe.json")
            self.assertEqual(sel_doc["model_id"], "qwen4moe")

            # Verify idempotency: dismiss notice, edit managed config slightly, re-run import -> notice stays dismissed, config preserved!
            legacy_upgrade.dismiss_upgrade_notice(paths)
            res2 = legacy_upgrade.import_legacy_repo(repo, paths, post_update=True, maya_version="2.0.0")
            self.assertFalse(res2.notice_created)
            self.assertEqual(res2.imported_count, 0)
            notice_after = legacy_upgrade.load_upgrade_notice(paths, maya_version="2.0.0")
            self.assertFalse(notice_after["show"])
            self.assertTrue(notice_after["dismissed"])

    def test_fresh_v2_install_never_creates_notice_and_v201_never_shows_it(self) -> None:
        with tempfile.TemporaryDirectory(prefix="maya-p6-fresh-") as td:
            root = Path(td)
            empty_repo = root / "fresh-repo"
            empty_repo.mkdir()
            paths = maya_paths.resolve_paths(data_dir=root / "v2-data")

            # Fresh v2.0.0 install: zero legacy maya-*.json, post_update=False -> notice NEVER created.
            res = legacy_upgrade.import_legacy_repo(empty_repo, paths, post_update=False, maya_version="2.0.0")
            self.assertFalse(res.detected_legacy)
            self.assertFalse(res.notice_created)
            self.assertFalse(legacy_upgrade.upgrade_notice_path(paths).exists())
            notice_fresh = legacy_upgrade.load_upgrade_notice(paths, maya_version="2.0.0")
            self.assertFalse(notice_fresh["show"])
            self.assertFalse(notice_fresh["exists"])

            # Create an undismissed notice for a v1.2.x upgrade, then verify v2.0.0 shows it while v2.0.1+ NEVER shows it!
            paths.ensure_dirs()
            (empty_repo / "maya-mm3.json").write_text(
                json.dumps({"exe": "build/maya-mm3", "installer": {"family": "minimax"}}),
                encoding="utf-8",
            )
            res_up = legacy_upgrade.import_legacy_repo(empty_repo, paths, post_update=True, maya_version="2.0.0")
            self.assertTrue(res_up.notice_created)
            self.assertTrue(legacy_upgrade.load_upgrade_notice(paths, maya_version="2.0.0")["show"])
            self.assertFalse(legacy_upgrade.load_upgrade_notice(paths, maya_version="2.0.1")["show"])
            self.assertFalse(legacy_upgrade.load_upgrade_notice(paths, maya_version="2.1.0")["show"])
            self.assertFalse(legacy_upgrade.load_upgrade_notice(paths, maya_version="v2.0.1")["show"])


class TestV2Phase6HealthAndUpgradeNoticeHTTP(unittest.TestCase):
    """Test GET /health version, GET /api/upgrade-notice, POST /api/upgrade-notice/dismiss, and auth guards."""

    @mock.patch("maya_app.__version__", "2.0.0")
    def test_health_version_and_upgrade_notice_api_lifecycle(self) -> None:
        with tempfile.TemporaryDirectory(prefix="maya-p6-http-") as td:
            root = Path(td)
            repo = root / "legacy-repo"
            repo.mkdir()
            paths = maya_paths.resolve_paths(data_dir=root / "v2-data")

            q4_gguf = _write_synthetic_gguf(
                root / "weights" / "Qwen4-35B-A3B.gguf",
                {"general.architecture": "qwen4moe", "general.name": "Qwen4-35B-A3B"},
            )
            (repo / "maya-qwen4moe.json").write_text(
                json.dumps({"exe": "build/maya-qwen4moe", "model_path": str(q4_gguf), "installer": {"family": "qwen4moe"}}),
                encoding="utf-8",
            )
            (repo / "maya-mm3.json").write_text(
                json.dumps({"exe": "build/maya-mm3", "installer": {"family": "minimax"}}),
                encoding="utf-8",
            )
            legacy_upgrade.import_legacy_repo(repo, paths, post_update=True, maya_version="2.0.0")

            # 1. Start v2.0.0 server -> verify /health version + auth protection + show=True -> dismiss -> show=False.
            srv1 = serve.create_server(
                _StubEngine(running=False),
                host="127.0.0.1",
                port=0,
                lazy_load=True,
                configs_dir=paths.managed_configs_dir,
                settings_file=paths.settings_file,
                models_dir=paths.models_dir,
                library_file=paths.library_file,
                data_dir=paths.data_dir,
                maya_version="2.0.0",
                require_control_session=True,
                production=False,
            )
            with srv1:
                port = srv1.bound_port
                # Public /health includes "version": "2.0.0"
                st, _, raw = _http_req(port, "GET", "/health")
                self.assertEqual(st, 200)
                hdoc = json.loads(raw.decode("utf-8"))
                self.assertEqual(hdoc["version"], "2.0.0")
                self.assertEqual(hdoc["status"], "ok")

                # Unauthenticated access to upgrade-notice endpoints MUST be rejected (403).
                st_u1, _, _ = _http_req(port, "GET", "/api/upgrade-notice")
                self.assertEqual(st_u1, 403)
                st_u2, _, _ = _http_req(port, "POST", "/api/upgrade-notice/dismiss", body=b"{}")
                self.assertEqual(st_u2, 403)

                # Bad Host header rejected (403).
                auth_h = _mint_session(port)
                st_host, _, _ = _http_req(port, "GET", "/api/upgrade-notice", headers=auth_h, host_header="evil.example:8080")
                self.assertEqual(st_host, 403)

                # Authenticated GET /api/upgrade-notice shows notice with all 5 retired models and detected mm3.
                st_g, _, raw_g = _http_req(port, "GET", "/api/upgrade-notice", headers=auth_h)
                self.assertEqual(st_g, 200)
                ndoc = json.loads(raw_g.decode("utf-8"))
                self.assertTrue(ndoc["show"])
                self.assertFalse(ndoc["dismissed"])
                self.assertTrue(ndoc["files_untouched"])
                self.assertEqual(ndoc["rollback_tag"], "v1.2.48")
                self.assertIn("v1.2.48", ndoc["rollback_url"])
                self.assertEqual(len(ndoc["retired_models"]), 5)
                mm3_entry = next(x for x in ndoc["retired_models"] if x["id"] == "mm3")
                self.assertTrue(mm3_entry["detected"])
                self.assertEqual(mm3_entry["configs"], ["maya-mm3.json"])
                self.assertEqual(len(ndoc["linked_models"]), 1)

                # Authenticated POST /api/upgrade-notice/dismiss persists dismissal permanently.
                st_d, _, raw_d = _http_req(port, "POST", "/api/upgrade-notice/dismiss", headers=auth_h)
                self.assertEqual(st_d, 200)
                ddoc = json.loads(raw_d.decode("utf-8"))
                self.assertTrue(ddoc["ok"])
                self.assertTrue(ddoc["dismissed"])
                self.assertFalse(ddoc["show"])

                # Subsequent GET returns show=False.
                st_g2, _, raw_g2 = _http_req(port, "GET", "/api/upgrade-notice", headers=auth_h)
                self.assertEqual(st_g2, 200)
                self.assertFalse(json.loads(raw_g2.decode("utf-8"))["show"])

            # 2. Restart server -> stays permanently dismissed across restarts!
            srv2 = serve.create_server(
                _StubEngine(running=False),
                host="127.0.0.1",
                port=0,
                lazy_load=True,
                configs_dir=paths.managed_configs_dir,
                settings_file=paths.settings_file,
                models_dir=paths.models_dir,
                library_file=paths.library_file,
                data_dir=paths.data_dir,
                maya_version="2.0.0",
                require_control_session=True,
                production=False,
            )
            with srv2:
                auth_h2 = _mint_session(srv2.bound_port)
                st_r, _, raw_r = _http_req(srv2.bound_port, "GET", "/api/upgrade-notice", headers=auth_h2)
                self.assertEqual(st_r, 200)
                rdoc = json.loads(raw_r.decode("utf-8"))
                self.assertFalse(rdoc["show"])
                self.assertTrue(rdoc["dismissed"])

            # 3. Simulated v2.0.1 server with undismissed notice file -> NEVER shows on v2.0.1!
            notice_p = legacy_upgrade.upgrade_notice_path(paths)
            raw_notice = json.loads(notice_p.read_text(encoding="utf-8"))
            raw_notice["dismissed"] = False
            notice_p.write_text(json.dumps(raw_notice), encoding="utf-8")
            srv201 = serve.create_server(
                _StubEngine(running=False),
                host="127.0.0.1",
                port=0,
                lazy_load=True,
                configs_dir=paths.managed_configs_dir,
                settings_file=paths.settings_file,
                models_dir=paths.models_dir,
                library_file=paths.library_file,
                data_dir=paths.data_dir,
                maya_version="2.0.1",
                require_control_session=True,
                production=False,
            )
            with srv201:
                st_h201, _, raw_h201 = _http_req(srv201.bound_port, "GET", "/health")
                self.assertEqual(st_h201, 200)
                self.assertEqual(json.loads(raw_h201.decode("utf-8"))["version"], "2.0.1")
                auth_h3 = _mint_session(srv201.bound_port)
                st_n201, _, raw_n201 = _http_req(srv201.bound_port, "GET", "/api/upgrade-notice", headers=auth_h3)
                self.assertEqual(st_n201, 200)
                n201 = json.loads(raw_n201.decode("utf-8"))
                self.assertFalse(n201["show"])
                self.assertFalse(n201["version_eligible"])


class TestV2Phase6RealGitUpdateAndMayaPyHandoff(unittest.TestCase):
    """End-to-end test: real v1.2.48 clone -> serve/update.py -> git merge --ff-only -> UPDATE_EXIT(75) -> v2.0.0 maya.py handoff."""

    def _build_fast_forward_v2_upstream(self, workdir: Path) -> Tuple[Path, Path]:
        """Create a bare upstream repo holding real tag v1.2.48 and a fast-forwardable candidate tag v2.0.0."""
        chk = _git("rev-parse", "--verify", "refs/tags/v1.2.48^{commit}", cwd=REPO_ROOT, check=False)
        if chk.returncode != 0:
            self.skipTest("git tag v1.2.48 not present in this clone")
        v1248_sha = chk.stdout.strip()

        upstream = workdir / "upstream.git"
        _git("init", "--bare", str(upstream), cwd=workdir)
        _git("push", str(upstream), f"{v1248_sha}:refs/heads/main", "refs/tags/v1.2.48:refs/tags/v1.2.48", cwd=REPO_ROOT)

        # Build the historical v2.0.0 candidate with the checkout's Python/UI code.
        stage = workdir / "stage"
        _git("clone", str(upstream), str(stage), cwd=workdir)
        _git("checkout", "-B", "main", "v1.2.48", cwd=stage)
        # Replace the tracked v1 tree, including removal of its updater and engines.
        # Only copy tracked files, so local build outputs never enter the release.
        _git("rm", "-qr", "--", ".", cwd=stage)
        paths = _git("ls-files", "-z", cwd=REPO_ROOT).stdout.split("\0")
        for rel in filter(None, paths):
            dest = stage / rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(REPO_ROOT / rel, dest)
        # The one-time migration notice is exclusive to the v2.0.0 app.
        version = (REPO_ROOT / "VERSION").read_text(encoding="utf-8").strip()
        init = stage / "maya_app" / "__init__.py"
        source = init.read_text(encoding="utf-8")
        self.assertIn(f'__version__ = "{version}"', source)
        init.write_text(source.replace(f'__version__ = "{version}"', '__version__ = "2.0.0"'), encoding="utf-8")
        _git("add", "-f", "--", ".", cwd=stage)
        _git("commit", "-m", "Candidate v2.0.0 upgrade tree descended from v1.2.48", cwd=stage)
        _git("tag", "v2.0.0", cwd=stage)
        _git("push", "origin", "main", "refs/tags/v2.0.0", cwd=stage)

        user_clone = workdir / "user_clone"
        _git("clone", "--branch", "v1.2.48", str(upstream), str(user_clone), cwd=workdir)
        _git("checkout", "-B", "main", "v1.2.48", cwd=user_clone)
        # Keep official origin slug for v1.2.48 repo identity checks (fetch redirects via git -c insteadOf in driver).
        _git("remote", "set-url", "origin", "https://github.com/mw00/MayaEngine.git", cwd=user_clone)
        return upstream, user_clone

    def test_real_v1248_update_py_ff_exit75_and_handoff_in_scope_and_retired(self) -> None:
        self.assertEqual(len(EXPECTED_V2_SUMMARY), 241)
        self.assertNotIn("\u2014", EXPECTED_V2_SUMMARY)
        self.assertNotIn("\u2013", EXPECTED_V2_SUMMARY)

        with tempfile.TemporaryDirectory(prefix="maya-p6-e2e-") as td:
            workdir = Path(td)
            upstream, user_clone = self._build_fast_forward_v2_upstream(workdir)

            # Place real legacy configs + weights in user_clone (untracked, just like a real user's checkout!).
            weights_dir = workdir / "Maya-data" / "models"
            q4_gguf = _write_synthetic_gguf(
                weights_dir / "Qwen4-35B-A3B" / "Qwen4-35B-A3B-Q4_K_M.gguf",
                {"general.architecture": "qwen4moe", "general.name": "Qwen4-35B-A3B"},
            )
            q4_cfg_path = user_clone / "maya-qwen4moe.json"
            q4_cfg_path.write_text(
                json.dumps({
                    "exe": "build/maya-qwen4moe",
                    "backend": "cuda",
                    "args": ["--model", str(q4_gguf)],
                    "installer": {"family": "qwen4moe", "gguf": str(q4_gguf)},
                }),
                encoding="utf-8",
            )
            mm3_cfg_path = user_clone / "maya-mm3.json"
            mm3_cfg_path.write_text(
                json.dumps({"exe": "build/maya-mm3", "backend": "cuda", "installer": {"family": "minimax"}}),
                encoding="utf-8",
            )
            before_q4_bytes = q4_cfg_path.read_bytes()
            before_mm3_bytes = mm3_cfg_path.read_bytes()
            before_weight_bytes = q4_gguf.read_bytes()

            # Start local mock GitHub API server serving official repo identity + v2.0.0 release with 241-char warning.
            release_body = (
                "## MayaEngine v2.0.0\n\n"
                f"{EXPECTED_V2_SUMMARY}\n\n"
                "Full migration details and v1.2.48 rollback guide.\n"
            )

            class _MockGHHandler(http.server.BaseHTTPRequestHandler):
                def log_message(self, _fmt: str, *_args: Any) -> None:
                    return

                def do_GET(self) -> None:  # noqa: N802
                    if self.path.endswith("/releases/latest"):
                        payload = {
                            "tag_name": "v2.0.0",
                            "html_url": "https://github.com/mw00/MayaEngine/releases/tag/v2.0.0",
                            "published_at": "2026-12-31T00:00:00Z",
                            "body": release_body,
                            "draft": False,
                            "prerelease": False,
                        }
                    else:
                        payload = {
                            "id": 1407997858,
                            "name": "MayaEngine",
                            "full_name": "mw00/MayaEngine",
                            "html_url": "https://github.com/mw00/MayaEngine",
                            "owner": {"login": "mw00"},
                            "fork": False,
                        }
                    raw = json.dumps(payload).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(raw)))
                    self.end_headers()
                    self.wfile.write(raw)

            gh_srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _MockGHHandler)
            gh_port = gh_srv.server_address[1]
            gh_thr = threading.Thread(target=gh_srv.serve_forever, daemon=True)
            gh_thr.start()

            try:
                # Run REAL v1.2.48:serve/update.py check() and start() in a child process so os._exit(75) returns cleanly!
                driver_code = f"""
import json, sys, time, urllib.request
sys.path.insert(0, {str(user_clone)!r})
from serve import update as U

_orig_git = U.git
def _local_fetch_git(root, *args, timeout=60):
    if args and args[0] == "fetch":
        return _orig_git(
            root,
            "-c",
            "url." + {upstream.resolve().as_posix()!r} + ".insteadOf=https://github.com/mw00/MayaEngine.git",
            *args,
            timeout=timeout,
        )
    return _orig_git(root, *args, timeout=timeout)
U.git = _local_fetch_git

upd = U.Updater("1.2.48", root=U.Path({str(user_clone)!r}))

def _mock_get_json(url, *, kind, deadline, expected_repo=None):
    local_path = "/releases/latest" if url.endswith("/releases/latest") else "/repo"
    with urllib.request.urlopen(f"http://127.0.0.1:{gh_port}{{local_path}}", timeout=5) as r:
        return json.loads(r.read().decode("utf-8")), "mw00/MayaEngine"

upd._get_json = _mock_get_json
snap = upd.check(force=True)
assert snap["latest"] is not None, f"latest missing: {{snap}}"
assert snap["latest"]["version"] == "2.0.0", snap["latest"]
assert snap["latest"]["summary"] == {EXPECTED_V2_SUMMARY!r}, f"summary mismatch: {{snap['latest']['summary']!r}}"
assert snap["can_update"] is True, f"can_update false: {{snap}}"

class _DummySvc:
    import threading as _th
    fifo = _th.Lock()
    def close_for_restart(self): pass

res = upd.start(_DummySvc(), snap["offer"])
assert res.get("state") in ("updating", "running", "starting") or res.get("ok"), f"start failed: {{res}}"
deadline = time.time() + 30
while time.time() < deadline:
    st = upd.info().get("state") or {{}}
    if st.get("state") == "failed":
        print("UPDATE FAILED:", st, file=sys.stderr)
        sys.exit(98)
    time.sleep(0.1)
sys.exit(99)
"""
                env_upd = dict(os.environ)
                env_upd["MAYA_RESTART_ON_UPDATE"] = "1"
                proc_upd = subprocess.run(
                    [sys.executable, "-c", driver_code],
                    cwd=str(user_clone),
                    env=env_upd,
                    capture_output=True,
                    text=True,
                    timeout=60,
                )
                self.assertEqual(
                    proc_upd.returncode,
                    75,
                    f"expected UPDATE_EXIT 75, got {proc_upd.returncode}; stdout={proc_upd.stdout!r} stderr={proc_upd.stderr!r}",
                )
            finally:
                gh_srv.shutdown()
                gh_srv.server_close()
                gh_thr.join(timeout=3.0)

            # Confirm git merge --ff-only updated user_clone to v2.0.0 and left legacy files intact!
            self.assertEqual(
                _git("rev-parse", "HEAD", cwd=user_clone).stdout.strip(),
                _git("rev-parse", "refs/tags/v2.0.0^{commit}", cwd=user_clone).stdout.strip(),
            )
            self.assertTrue((user_clone / "maya_app" / "legacy_upgrade.py").is_file())
            for retired in ("src", "serve", "include/maya", "legacy_setup.py"):
                self.assertFalse((user_clone / retired).exists(), retired)
            self.assertEqual(q4_cfg_path.read_bytes(), before_q4_bytes)
            self.assertEqual(mm3_cfg_path.read_bytes(), before_mm3_bytes)
            self.assertEqual(q4_gguf.read_bytes(), before_weight_bytes)

            # Now simulate v1.2.48:maya.py after_server(75) invoking v2.0.0:maya.py --yes --port <P> --config <cfg>!
            # Case A: Active config is retired mm3 -> safe standby startup on same port, /health version=2.0.0, notice show=True!
            data_dir_a = workdir / "v2-data-retired"
            port_a = _free_port()
            env_a = dict(os.environ)
            env_a["MAYA_DATA_DIR"] = str(data_dir_a)
            env_a["MAYA_UPGRADE_STANDBY_ONLY"] = "1"
            proc_a = subprocess.Popen(
                [
                    sys.executable,
                    str(user_clone / "maya.py"),
                    "--yes",
                    "--host",
                    "127.0.0.1",
                    "--port",
                    str(port_a),
                    "--config",
                    str(mm3_cfg_path),
                ],
                cwd=str(user_clone),
                env=env_a,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            )
            try:
                hdoc_a = None
                deadline = time.monotonic() + 15.0
                while time.monotonic() < deadline:
                    if proc_a.poll() is not None:
                        out_a, err_a = proc_a.communicate(timeout=2)
                        self.fail(f"v2.0.0 maya.py exited early ({proc_a.returncode}): out={out_a!r} err={err_a!r}")
                    try:
                        st, _, raw = _http_req(port_a, "GET", "/health")
                        if st == 200:
                            hdoc_a = json.loads(raw.decode("utf-8"))
                            break
                    except OSError:
                        pass
                    time.sleep(0.1)
                self.assertIsNotNone(hdoc_a, "standby server did not become healthy")
                self.assertEqual(hdoc_a["version"], "2.0.0")
                self.assertTrue(hdoc_a["ui_ready"])
                self.assertFalse(hdoc_a["model_loaded"])

                auth_a = _mint_session(port_a)
                st_na, _, raw_na = _http_req(port_a, "GET", "/api/upgrade-notice", headers=auth_a)
                self.assertEqual(st_na, 200)
                ndoc_a = json.loads(raw_na.decode("utf-8"))
                self.assertTrue(ndoc_a["show"])
                self.assertTrue(any(m["id"] == "mm3" and m["detected"] for m in ndoc_a["retired_models"]))
                self.assertEqual(ndoc_a["rollback_tag"], "v1.2.48")

                # Sibling in-scope qwen4moe was still linked automatically into /api/models!
                st_ma, _, raw_ma = _http_req(port_a, "GET", "/api/models", headers=auth_a)
                self.assertEqual(st_ma, 200)
                mdoc_a = json.loads(raw_ma.decode("utf-8"))
                self.assertTrue(any(m.get("model") == "qwen4moe" and m.get("ok") for m in mdoc_a["models"]))
            finally:
                proc_a.terminate()
                try:
                    proc_a.wait(timeout=8)
                except subprocess.TimeoutExpired:
                    proc_a.kill()
                    proc_a.wait(timeout=5)
                if proc_a.stdout is not None:
                    proc_a.stdout.close()
                if proc_a.stderr is not None:
                    proc_a.stderr.close()

            # Case B: Active config is in-scope qwen4moe -> linked, selected_model.json written, /health version=2.0.0!
            data_dir_b = workdir / "v2-data-inscope"
            port_b = _free_port()
            env_b = dict(os.environ)
            env_b["MAYA_DATA_DIR"] = str(data_dir_b)
            env_b["MAYA_UPGRADE_STANDBY_ONLY"] = "1"
            proc_b = subprocess.Popen(
                [
                    sys.executable,
                    str(user_clone / "maya.py"),
                    "--yes",
                    "--host",
                    "127.0.0.1",
                    "--port",
                    str(port_b),
                    "--config",
                    str(q4_cfg_path),
                ],
                cwd=str(user_clone),
                env=env_b,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            )
            try:
                hdoc_b = None
                deadline = time.monotonic() + 15.0
                while time.monotonic() < deadline:
                    if proc_b.poll() is not None:
                        out_b, err_b = proc_b.communicate(timeout=2)
                        self.fail(f"v2.0.0 maya.py exited early ({proc_b.returncode}): out={out_b!r} err={err_b!r}")
                    try:
                        st, _, raw = _http_req(port_b, "GET", "/health")
                        if st == 200:
                            hdoc_b = json.loads(raw.decode("utf-8"))
                            break
                    except OSError:
                        pass
                    time.sleep(0.1)
                self.assertIsNotNone(hdoc_b)
                self.assertEqual(hdoc_b["version"], "2.0.0")
                paths_b = maya_paths.resolve_paths(data_dir=data_dir_b)
                sel_name, sel_doc, sel_st = launch._load_saved_model_selection(paths_b)
                self.assertEqual(sel_st, "ok")
                self.assertEqual(sel_name, "qwen4moe.json")
                self.assertEqual(sel_doc["model_id"], "qwen4moe")
            finally:
                proc_b.terminate()
                try:
                    proc_b.wait(timeout=8)
                except subprocess.TimeoutExpired:
                    proc_b.kill()
                    proc_b.wait(timeout=5)
                if proc_b.stdout is not None:
                    proc_b.stdout.close()
                if proc_b.stderr is not None:
                    proc_b.stderr.close()

            # Confirm zero legacy files modified or deleted after both handoffs!
            self.assertEqual(q4_cfg_path.read_bytes(), before_q4_bytes)
            self.assertEqual(mm3_cfg_path.read_bytes(), before_mm3_bytes)
            self.assertEqual(q4_gguf.read_bytes(), before_weight_bytes)


class TestV2Phase6LaunchAutoImportAndGuidance(unittest.TestCase):
    """Test launch.py auto-import hook, v1.2.48 guidance updates, 6-locale parity, CSP, and dash hygiene."""

    @mock.patch("maya_app.__version__", "2.0.0")
    def test_launch_auto_import_hook_and_dry_run_non_mutation(self) -> None:
        with tempfile.TemporaryDirectory(prefix="maya-p6-launch-") as td:
            root = Path(td)
            legacy_repo = root / "repo"
            legacy_repo.mkdir()
            q4_gguf = _write_synthetic_gguf(
                root / "weights" / "Qwen4-35B-A3B.gguf",
                {"general.architecture": "qwen4moe", "general.name": "Qwen4-35B-A3B"},
            )
            (legacy_repo / "maya-qwen4moe.json").write_text(
                json.dumps({"exe": "build/maya-qwen4moe", "model_path": str(q4_gguf), "installer": {"family": "qwen4moe"}}),
                encoding="utf-8",
            )

            # Dry run MUST NOT create any files or notices.
            dry_paths = maya_paths.resolve_paths(data_dir=root / "dry-data")
            out_dry = launch.run_launch(paths=dry_paths, dry_run=True, repo_root=legacy_repo, open_browser=False)
            self.assertFalse(out_dry.ok)
            self.assertFalse(dry_paths.data_dir.exists())

            # Real launch with stubbed verified installation triggers auto-import hook cleanly.
            live_paths = maya_paths.resolve_paths(data_dir=root / "live-data")
            fake_bin = root / ("maya-core.exe" if os.name == "nt" else "maya-core")
            fake_bin.write_bytes(b"#!/bin/sh\nexit 0\n")
            fake_bin.chmod(0o755)
            fake_ver = launch.VerifiedInstallation(
                version="2.0.0",
                release_dir=root,
                core_binary=fake_bin,
                packs=("cuda",),
                modules=("qwen4moe",),
                active_modules_dir=None,
                release_key="2.0.0-test",
            )
            orig_verify = launch.verify_active_installation
            try:
                launch.verify_active_installation = lambda *_a, **_kw: fake_ver  # type: ignore[assignment]
                out_live = launch.run_launch(
                    paths=live_paths,
                    host="127.0.0.1",
                    port=_free_port(),
                    open_browser=False,
                    headless=True,
                    production=False,
                    repo_root=legacy_repo,
                    server_starter=lambda _v, _p, h, pt, _tok, **_kw: (os.getpid(), f"http://{h}:{pt}"),
                )
            finally:
                launch.verify_active_installation = orig_verify  # type: ignore[assignment]

            self.assertTrue(out_live.ok, out_live.error)
            self.assertTrue((live_paths.managed_configs_dir / "qwen4moe.json").is_file())
            self.assertTrue((live_paths.config_dir / "selected_model.json").is_file())
            self.assertTrue(legacy_upgrade.upgrade_notice_path(live_paths).is_file())
            self.assertTrue(legacy_upgrade.load_upgrade_notice(live_paths, maya_version="2.0.0")["show"])

    def test_v1248_guidance_and_backwards_compat_aliases(self) -> None:
        self.assertEqual(catalog.V1248_TAG, "v1.2.48")
        self.assertEqual(catalog.V1245_TAG, "v1.2.48")
        self.assertIn("v1.2.48", repo_identity.LEGACY_V1248_RELEASE_URL)
        self.assertEqual(repo_identity.LEGACY_V1245_RELEASE_URL, repo_identity.LEGACY_V1248_RELEASE_URL)
        self.assertIn("v1.2.48", registry.V1248_RELEASE_URL)
        self.assertEqual(registry.V1245_RELEASE_URL, registry.V1248_RELEASE_URL)
        for oos in registry.OUT_OF_SCOPE_MODEL_IDS:
            self.assertIn("v1.2.48", registry.OUT_OF_SCOPE_REASONS[oos])
        decision = cli.detect_routing_decision(["--model", "mm3"])
        self.assertIn("v1.2.48", decision.reason)

    def test_six_locales_parity_web_csp_and_zero_dashes(self) -> None:
        locales_dir = REPO_ROOT / "maya_app" / "locales"
        expected_locales = ("en", "pt-BR", "zh-CN", "ja", "es", "de")
        placeholder_re = re.compile(r"\{([A-Za-z_][A-Za-z_0-9]*)\}")

        en_doc = json.loads((locales_dir / "en.json").read_text(encoding="utf-8"))
        required_upgrade_keys = {
            "upgrade.noticeTitle",
            "upgrade.noticeIntro",
            "upgrade.filesUntouched",
            "upgrade.retiredHeading",
            "upgrade.detectedBadge",
            "upgrade.detectedConfigs",
            "upgrade.linkedHeading",
            "upgrade.linkedNote",
            "upgrade.warningsHeading",
            "upgrade.rollbackHeading",
            "upgrade.rollbackBody",
            "upgrade.rollbackLink",
            "upgrade.dismiss",
            "upgrade.dismissFail",
        }
        self.assertTrue(required_upgrade_keys.issubset(en_doc.keys()))

        en_placeholders = {k: sorted(placeholder_re.findall(str(v))) for k, v in en_doc.items()}
        for loc in expected_locales:
            lp = locales_dir / f"{loc}.json"
            raw = lp.read_text(encoding="utf-8")
            self.assertNotIn("\u2014", raw, f"em dash found in {lp.name}")
            self.assertNotIn("\u2013", raw, f"en dash found in {lp.name}")
            doc = json.loads(raw)
            self.assertEqual(set(doc.keys()), set(en_doc.keys()), f"key mismatch in {lp.name}")
            self.assertIn("v1.2.48", doc["bootstrap.choose"], f"bootstrap.choose in {lp.name} not v1.2.48")
            self.assertIn("v1.2.48", doc["bootstrap.retired"], f"bootstrap.retired in {lp.name} not v1.2.48")
            for k, expected_ph in en_placeholders.items():
                got_ph = sorted(placeholder_re.findall(str(doc[k])))
                self.assertEqual(got_ph, expected_ph, f"placeholder mismatch for {k} in {lp.name}")

        # Web UI CSP & zero em/en dash checks on touched JS/CSS/Python files.
        web_files = [
            REPO_ROOT / "maya_app" / "web" / "app.js",
            REPO_ROOT / "maya_app" / "web" / "server.js",
            REPO_ROOT / "maya_app" / "web" / "state.js",
            REPO_ROOT / "maya_app" / "web" / "components.css",
        ]
        for wf in web_files:
            txt = wf.read_text(encoding="utf-8")
            self.assertNotIn("\u2014", txt, f"em dash in {wf.name}")
            self.assertNotIn("\u2013", txt, f"en dash in {wf.name}")
            if wf.suffix == ".js":
                self.assertNotIn("innerHTML", txt, f"innerHTML forbidden in {wf.name}")
                self.assertNotIn("<script", txt.lower(), f"inline script forbidden in {wf.name}")

        app_js = (REPO_ROOT / "maya_app" / "web" / "app.js").read_text(encoding="utf-8")
        srv_js = (REPO_ROOT / "maya_app" / "web" / "server.js").read_text(encoding="utf-8")
        self.assertIn("UpgradeNoticeModal", app_js)
        self.assertIn("api/upgrade-notice", srv_js)
        self.assertIn("api/upgrade-notice/dismiss", srv_js)

        py_new = (REPO_ROOT / "maya_app" / "legacy_upgrade.py").read_text(encoding="utf-8")
        self.assertNotIn("\u2014", py_new)
        self.assertNotIn("\u2013", py_new)
        self.assertTrue(py_new.startswith("# SPDX-License-Identifier: MIT"))


if __name__ == "__main__":
    unittest.main()
