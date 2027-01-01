# SPDX-License-Identifier: Apache-2.0
"""Adversarial R2 verification suite closing ALL Round 2 independent re-audit findings
(12 P0, 10 P1, 3 P2, plus app-side halves of P0-03, P0-04, and P1-08).
"""
from __future__ import annotations

import base64
import datetime as dt
import http.client
import io
import json
import os
import stat
import struct
import subprocess
import sys
import tempfile
import threading
import time
import unittest
import urllib.request
import zipfile
import zlib
from pathlib import Path
from typing import Any, Mapping, Sequence
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from maya_app import cli, config_store, launch, paths, pricing, registry, resources, runtime_parity
from maya_app.chat.dialects import NemoChonkDialect, get_dialect
from maya_app.install import bootstrap, crypto, downloader, manager, release_index, repo_identity
from maya_app.serve import engine_process, http_server, models_control, supervisor, web_api
from maya_app.tok import gguf_loader
from maya_app.tok.bpe import ByteLevelBPETokenizer, SentencePieceBPETokenizer
from maya_app.tok.unigram import UnigramTokenizer
from tools import agent_bench, check_legacy_retirement, maya_core_cutover, maya_core_release_pack


def _make_minimal_gguf(arch: str = "qwen4moe") -> bytes:
    """Minimal valid GGUF v3 file with general.architecture KV metadata."""
    key = b"general.architecture"
    val = arch.encode("utf-8")
    buf = bytearray()
    buf += b"GGUF"
    buf += struct.pack("<IQQ", 3, 0, 1)  # version=3, n_tensors=0, n_kv=1
    buf += struct.pack("<Q", len(key)) + key
    buf += struct.pack("<I", 8)  # GGUF_TYPE_STRING
    buf += struct.pack("<Q", len(val)) + val
    return bytes(buf)


def _make_png_1x1(rgb: tuple[int, int, int] = (12, 34, 56)) -> bytes:
    def _chunk(ctype: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(ctype + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + ctype + data + struct.pack(">I", crc)

    ihdr = struct.pack(">IIBBBBB", 1, 1, 8, 2, 0, 0, 0)
    raw_scanline = b"\x00" + bytes(rgb)
    idat = zlib.compress(raw_scanline)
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
) -> tuple[int, dict[str, str], bytes]:
    hdrs = dict(headers or {})
    if host_header is not None:
        hdrs["Host"] = host_header
    payload: bytes | None = raw_body
    if body is not None:
        payload = json.dumps(body).encode("utf-8")
        hdrs.setdefault("Content-Type", "application/json")
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10.0)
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


def _mint_session(port: int, *, cookie: str | None = None) -> tuple[str, str, str]:
    hdrs = {"Content-Type": "application/json", "X-Maya-Requested-With": "MayaUI"}
    if cookie:
        hdrs["Cookie"] = cookie
    st, rh, raw = _http_req(port, "POST", "/api/session", body={}, headers=hdrs)
    assert st == 200, f"session mint failed: {st} {raw!r}"
    doc = json.loads(raw.decode("utf-8"))
    set_cookie = rh.get("set-cookie", "").split(";", 1)[0]
    return doc["session_token"], doc["csrf_token"], set_cookie


class _MockEngine:
    def __init__(self, model_id: str = "qwen4moe", *, reply_toks: Sequence[int] = (10, 2), fail_start: bool = False) -> None:
        self.model_id = model_id
        self.reply_toks = list(reply_toks)
        self.fail_start = fail_start
        self.is_running = not fail_start
        self.max_context = 32768
        self.parallel = 2
        self.info = {
            "model": model_id,
            "api_key": "ENGINE_SECRET_DO_NOT_LEAK_999",
            "prompt": "PRIVATE_ENGINE_PROMPT",
        }
        self.seen_requests: list[engine_process.GenerationRequest] = []
        self.closed = False

    def start(self) -> engine_process.ReadyHandshake:
        if self.fail_start:
            raise engine_process.EngineError("simulated engine start failure with /secret/path/token=XYZ")
        self.is_running = True
        return engine_process.ReadyHandshake(max_context=self.max_context, parallel=self.parallel, can_stop=True, can_pause=True)

    def close(self) -> None:
        self.is_running = False
        self.closed = True

    def health(self) -> dict[str, Any]:
        return {
            "status": "ok" if self.is_running else "stopped",
            "running": self.is_running,
            "max_context": self.max_context,
            "parallel": self.parallel,
            "active_slots": 0,
            "secret_field": "HEALTH_SECRET_NEVER_EXPOSE",
        }

    def generate(self, req: engine_process.GenerationRequest, *, slot_timeout: float = 10.0) -> Any:
        self.seen_requests.append(req)
        toks = list(self.reply_toks)

        class _H:
            rid = 1
            slot_id = 0
            finished = threading.Event()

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


class TestP0InstallTrustLaunchCLI(unittest.TestCase):
    def test_p0_06_clean_a_b_a_rollback_then_tampered_rejection_and_external_inventory(self) -> None:
        with tempfile.TemporaryDirectory(prefix="maya-r2-p006-") as td:
            tdp = Path(td)
            data_dir = tdp / "data"
            art_dir = tdp / "arts"
            art_dir.mkdir()
            _, pub = crypto.generate_ed25519_keypair(force_pure_python=True)

            def _make_core(ver: str, tag: str) -> tuple[Path, str]:
                zp = art_dir / f"core-{ver}-{tag}.zip"
                with zipfile.ZipFile(zp, "w") as zf:
                    zi = zipfile.ZipInfo("maya-core")
                    zi.external_attr = 0o100755 << 16
                    zf.writestr(zi, f"#!/bin/sh\necho 'packs: cpu {tag}'\nexit 0\n".encode("utf-8"))
                    zf.writestr("core_manifest.json", json.dumps({"schema": 1, "version": ver, "entrypoint": "maya-core"}))
                return zp, crypto.sha256_file(zp)

            z_a, sha_a = _make_core("2.0.0", "buildA")
            z_b, sha_b = _make_core("2.0.1", "buildB")
            mgr = manager.InstallManager(data_dir, public_key=pub)

            r_a = mgr._stage_and_activate_release_set(
                rel_ver="2.0.0",
                core_archive=z_a,
                core_sha=sha_a,
                core_entrypoint="maya-core",
                pack_archives={},
                mod_archives={},
                source="test",
                probe_binary=True,
            )
            # Non-circular external inventory: ZERO release_manifest.json written inside payload dir!
            self.assertFalse((r_a.release_dir / "release_manifest.json").exists())
            meta_a = mgr.release_meta_path(r_a.release_key)
            self.assertTrue(meta_a.is_file())
            self.assertEqual(mgr.active_core_binary(), r_a.core_binary)
            self.assertEqual(mgr.active_discovery_dir, r_a.release_dir / "modules")

            r_b = mgr._stage_and_activate_release_set(
                rel_ver="2.0.1",
                core_archive=z_b,
                core_sha=sha_b,
                core_entrypoint="maya-core",
                pack_archives={},
                mod_archives={},
                source="test",
                probe_binary=True,
            )
            self.assertEqual(mgr.active_core_binary(), r_b.core_binary)

            # 1. Clean A -> B -> A rollback MUST SUCCEED before testing tamper rejection!
            rb_ok = mgr.rollback_release(target_release_key=r_a.release_key, probe_binary=True)
            self.assertEqual(rb_ok.release_dir, r_a.release_dir)
            self.assertEqual(mgr.active_core_binary(), r_a.core_binary)

            # Roll forward back to B cleanly
            rb_b = mgr.rollback_release(target_release_key=r_b.release_key, probe_binary=True)
            self.assertEqual(rb_b.release_dir, r_b.release_dir)

            # 2a. Tamper with a 1-byte same-length flip inside A -> rollback MUST FAIL specifically for digest mismatch!
            orig_bytes = (r_a.release_dir / "maya-core").read_bytes()
            flipped = bytearray(orig_bytes)
            flipped[-2] ^= 0x01
            (r_a.release_dir / "maya-core").write_bytes(bytes(flipped))
            with self.assertRaises(manager.InstallError) as ctx:
                mgr.rollback_release(target_release_key=r_a.release_key, probe_binary=True)
            self.assertIn("sha-256 mismatch", str(ctx.exception).lower())
            # 2b. Size tamper also caught explicitly!
            (r_a.release_dir / "maya-core").write_bytes(b"#!/bin/sh\necho tampered\n")
            with self.assertRaises(manager.InstallError) as ctx2:
                mgr.rollback_release(target_release_key=r_a.release_key, probe_binary=True)
            self.assertIn("tampered file size", str(ctx2.exception).lower())
            # Live pointer remains intact on B.
            self.assertEqual(mgr.active_core_binary(), r_b.core_binary)

    def test_p0_04_strict_finite_json_default_pin_and_post_assembly_module_check(self) -> None:
        # Strict UTF-8 finite-float JSON decoder rejects 1e999 overflow to inf and duplicate keys.
        with self.assertRaises(ValueError):
            crypto.strict_json_loads(b'{"x": 1e999}')
        with self.assertRaises(ValueError):
            crypto.strict_json_loads(b'{"a": 1, "a": 2}')

        # stage_production_release enforces pinned key BY DEFAULT.
        seed, pub = crypto.generate_ed25519_keypair(force_pure_python=True)
        plat = release_index.current_platform_id()
        with tempfile.TemporaryDirectory(prefix="maya-r2-p004-") as td:
            root = Path(td)
            exe = root / "maya-core"
            exe.write_bytes(b"\x7fELF" + b"\x00" * 64)
            exe.chmod(0o755)
            with self.assertRaises(maya_core_release_pack.ReleasePackError) as ctx:
                maya_core_release_pack.stage_production_release(
                    out_dir=root / "prod",
                    engine_bin=exe,
                    version="2.0.0",
                    platform_id=plat,
                    base_url="https://github.com/mw00/MayaEngine/releases/download/v2.0.0",
                    signing_seed=seed,
                    repo_root=REPO_ROOT,
                    ed25519_backend="pure",
                )
            self.assertIn("pinned production key", str(ctx.exception))

            # Post-assembly module_check_hook AND native --module-check probe receive installed-path stage.
            art_dir = root / "arts"
            art_dir.mkdir()
            probe_log = root / "module_check_calls.log"
            cz = art_dir / "core.zip"
            with zipfile.ZipFile(cz, "w") as zf:
                zi = zipfile.ZipInfo("maya-core")
                zi.external_attr = 0o100755 << 16
                zf.writestr(
                    zi,
                    (
                        "#!/bin/sh\n"
                        f"echo \"$*\" >> \"{probe_log}\"\n"
                        "if [ \"$#\" -eq 3 ] && [ \"$1\" = \"--module-check\" ] && [ -d \"$2\" ] && [ \"$3\" = \"--json\" ]; then\n"
                        "  abs_d=$(cd \"$2\" && pwd)\n"
                        "  printf '{\"ok\":true,\"mode\":\"installed_dir\",\"expected_dir\":\"%s\",\"verified_dir\":\"%s\",\"modules\":[{\"ok\":true,\"id\":\"ds4\"},{\"ok\":true,\"id\":\"glm53\"},{\"ok\":true,\"id\":\"hy4\"},{\"ok\":true,\"id\":\"ik2\"},{\"ok\":true,\"id\":\"nemochonk\"},{\"ok\":true,\"id\":\"qwen4moe\"}]}\\n' \"$2\" \"$abs_d\"\n"
                        "  exit 0\n"
                        "fi\n"
                        "if [ \"$1\" = \"--module-check\" ] && [ -d \"$2\" ] && [ \"$3\" = \"--expected-module\" ] && [ \"$5\" = \"--json\" ]; then\n"
                        "  abs_d=$(cd \"$2\" && pwd)\n"
                        "  bid=$(basename \"$abs_d\")\n"
                        "  if [ \"$bid\" != \"$4\" ]; then echo 'dir id mismatch' >&2; exit 1; fi\n"
                        "  printf '{\"ok\":true,\"mode\":\"installed_dir\",\"expected_dir\":\"%s\",\"verified_dir\":\"%s\",\"modules\":[{\"ok\":true,\"id\":\"%s\"}]}\\n' \"$2\" \"$abs_d\" \"$bid\"\n"
                        "  exit 0\n"
                        "fi\n"
                        "if [ \"$1\" = \"--packs\" ]; then echo 'packs: cpu'; exit 0; fi\n"
                        "echo 'unknown args' >&2; exit 2\n"
                    ).encode("utf-8"),
                )
                zf.writestr("core_manifest.json", json.dumps({"schema": 1, "version": "2.0.0", "abi": {"major": 1, "minor": 0}, "entrypoint": "maya-core"}))
            mod_archives = {}
            for mid in release_index.IN_SCOPE_MODELS:
                mz = art_dir / f"mod-{mid}.zip"
                cspec = next(e for e in release_index.PRODUCTION_CATALOGUE_DOC["models"] if e["id"] == mid)
                with zipfile.ZipFile(mz, "w") as zf:
                    zf.writestr("manifest.json", json.dumps({
                        "schema": 1, "id": mid, "display_name": mid, "version": "2.0.0",
                        "module_version": cspec["module_version"],
                        "build_id": f"2.0.0-r2-{mid}",
                        "module_abi": {"major": 1, "minor": 0},
                        "formats": list(cspec["formats"]),
                        "gguf_architecture": list(cspec["gguf_architecture"]),
                        "hf_model_types": list(cspec["hf_model_types"]),
                        "library": f"maya-model-{mid}.so",
                    }))
                    zf.writestr(f"maya-model-{mid}.so", b"\x7fELFstub")
                mod_archives[mid] = ("2.0.0", mz, crypto.sha256_file(mz))
            hook_calls: list[tuple[str, str, str, Path]] = []

            def _hook(kind: str, item_id: str, ver: str, target_dir: Path) -> bool:
                hook_calls.append((kind, item_id, ver, target_dir))
                return True

            mgr = manager.InstallManager(root / "data", public_key=pub, production=True)
            mgr._stage_and_activate_release_set(
                rel_ver="2.0.0",
                core_archive=cz,
                core_sha=crypto.sha256_file(cz),
                core_entrypoint="maya-core",
                pack_archives={},
                mod_archives=mod_archives,
                source="test",
                probe_binary=True,
                module_check_hook=_hook,
                run_native_module_check=True,
            )
            self.assertTrue(any(c[0] == "module" and c[1] == "qwen4moe" for c in hook_calls))
            self.assertIn("--module-check", probe_log.read_text(encoding="utf-8"))

    def test_p0_05_p0_07_transport_redirect_precheck_and_repo_id_verification(self) -> None:
        # P0-07: Opener with HTTPRedirectHandler MUST be rejected BEFORE open() is invoked.
        called = False

        class _BadOpener(urllib.request.OpenerDirector):
            def __init__(self) -> None:
                super().__init__()
                self.add_handler(urllib.request.HTTPRedirectHandler())

            def open(self, fullurl: Any, data: Any = None, timeout: Any = None) -> Any:
                nonlocal called
                called = True
                raise AssertionError("open() must never be called on redirect-enabled opener")

        cfg = downloader.DownloadConfig(
            forbid_auto_redirect_opener=True,
            redirect_validator=repo_identity.make_official_redirect_validator(),
        )
        with tempfile.TemporaryDirectory() as td:
            with self.assertRaises(downloader.DownloadError):
                downloader.download_file(
                    "https://github.com/mw00/MayaEngine/releases/download/v2.0.0/index.json",
                    Path(td) / "idx.json",
                    expected_sha256="0" * 64,
                    config=cfg,
                    opener=_BadOpener(),
                )
        self.assertFalse(called)

        # P0-07: Official two-step release payload verification rejects wrong repo ID and private repos.
        good_repo = {"id": 1407997858, "full_name": "mw00/MayaEngine", "owner": {"login": "mw00"}, "private": False}
        good_rel = {
            "draft": False,
            "tag_name": "v2.0.0",
            "assets": [{
                "name": "index.json",
                "browser_download_url": "https://github.com/mw00/MayaEngine/releases/download/v2.0.0/index.json",
            }],
        }
        ver = repo_identity.verify_official_release_payload(good_rel, repo_payload=good_repo)
        self.assertEqual(ver["repo_id"], 1407997858)
        self.assertTrue(ver["index_asset_url"].endswith("/index.json"))

        with self.assertRaises(repo_identity.RepoIdentityError):
            repo_identity.verify_official_release_payload(good_rel, repo_payload={**good_repo, "id": 999999})
        with self.assertRaises(repo_identity.RepoIdentityError):
            repo_identity.verify_official_release_payload(good_rel, repo_payload={**good_repo, "private": True})

        # P0-05: bootstrap rejects model_id vs modules conflict before any change.
        with tempfile.TemporaryDirectory() as td:
            opts = bootstrap.BootstrapOptions(
                data_dir=Path(td) / "data",
                model_id="qwen4moe",
                modules=("ds4",),
            )
            res = bootstrap.BootstrapRunner().run(opts)
            self.assertFalse(res.ok)
            self.assertIn("conflict", res.error.lower())

    def test_p0_02_cutover_strict_schema_skew_and_release_record(self) -> None:
        now = dt.datetime.now(dt.timezone.utc)
        fresh_iso = now.strftime("%Y-%m-%dT%H:%M:%SZ")
        future_iso = (now + dt.timedelta(hours=2)).strftime("%Y-%m-%dT%H:%M:%SZ")

        def _base_ev(ts: str, **ov: Any) -> dict[str, Any]:
            rec = {
                "exact_invariants": {k: True for k in maya_core_cutover.EXACT_SUITE_INVARIANTS},
                "contract_gates": {k: True for k in maya_core_cutover.CONTRACT_GATES},
                "sanitizer_errors": 0,
                "kld_delta": 0.001,
                "hw_ceiling_pct": 85.0,
                "core_tok_s": 100.0,
                "v1243_tok_s": 95.0,
                "cross_platform_checks": {k: True for k in maya_core_cutover.CROSS_PLATFORM_CHECKS},
                "real_weight_verified": True,
                "measured_at": ts,
                "commit": "deadbeef1234567890abcdef1234567890abcdef",
                "binary_sha256": "1" * 64,
                "weight_sha256": "2" * 64,
                "app_sha256": "4" * 64,
                "pack_id": "cuda13",
                "pack_sha256": "5" * 64,
                "variant": "v-default",
                "platform": "linux-x86_64-cuda",
                "workload": "p512_tg128",
                "comparison_build": "v1.2.43",
                "comparison_binary_sha256": "3" * 64,
                "comparison_weight_sha256": "2" * 64,
                "comparison_variant": "v-default",
                "comparison_platform": "linux-x86_64-cuda",
                "comparison_workload": "p512_tg128",
            }
            rec.update(ov)
            return rec

        mod_hashes = {m: f"{(i + 30):064x}" for i, m in enumerate(maya_core_cutover.CUTOVER_ORDER, 1)}
        rel_inv = {
            "app": "4" * 64,
            "packs": {"cuda13": "5" * 64},
            "modules": mod_hashes,
        }
        inv_sha = maya_core_cutover.canonical_inventory_sha256(rel_inv)
        ev_ok = {
            m: _base_ev(
                fresh_iso,
                module_sha256=mod_hashes[m],
                stage_id="2.0.0:linux-x86_64-cuda",
                inventory_sha256=inv_sha,
            )
            for m in maya_core_cutover.CUTOVER_ORDER
        }
        rep_ok = maya_core_cutover.build_status_report(
            ev_ok,
            retirement_gate_results={
                **{k: True for k in maya_core_cutover.RETIREMENT_GATE_CHECKS},
                "files_scanned": {"hygiene": 40, "retired": 20, "urls": 25, "installed_tree": 80},
                "retirement_mode": "retain-out-of-scope",
                "retired_models_checked": list(maya_core_cutover.CUTOVER_ORDER),
                "url_scope": "core",
                "release_evidence_mode": True,
                "distribution_approved": True,
                "release_version": "2.0.0",
                "stage_id": "2.0.0:linux-x86_64-cuda",
                "staged_index_sha256": "e" * 64,
            },
        )
        stage_truth_r2 = {
            "stage_id": "2.0.0:linux-x86_64-cuda",
            "version": "2.0.0",
            "platform": "linux-x86_64-cuda",
            "staged_index_sha256": "e" * 64,
            "core_archive_sha256": "9" * 64,
            "binary_sha256": "1" * 64,
            "release_inventory": rel_inv,
            "inventory_sha256": inv_sha,
            "shipped_packs": ["cuda13"],
        }
        with mock.patch.object(maya_core_cutover, "derive_stage_release_inventory", return_value=stage_truth_r2):
            self.assertEqual(
                maya_core_cutover.validate_cutover_json(
                    rep_ok,
                    require_all_ready=True,
                    proposed_release={
                        "commit": "deadbeef1234567890abcdef1234567890abcdef",
                        "version": "2.0.0",
                        "stage_id": "2.0.0:linux-x86_64-cuda",
                        "inventory_sha256": inv_sha,
                        "binary_sha256": "1" * 64,
                        "platform": "linux-x86_64-cuda",
                        "weight_sha256_by_model": {m: "2" * 64 for m in maya_core_cutover.CUTOVER_ORDER},
                        "allowed_variants_by_model": {m: ["v-default"] for m in maya_core_cutover.CUTOVER_ORDER},
                        "workload": "p512_tg128",
                        "release_inventory": rel_inv,
                        "trusted_comparison_baselines": {
                            "v1.2.43": {"binary_sha256": "3" * 64},
                        },
                    },
                    staged_release_dir=Path("/tmp/maya-r2-stage"),
                ),
                [],
            )
        # Reject future clock skew
        ev_fut = {m: _base_ev(future_iso if m == "qwen4moe" else fresh_iso) for m in maya_core_cutover.CUTOVER_ORDER}
        errs_fut = maya_core_cutover.validate_cutover_json(maya_core_cutover.build_status_report(ev_fut), require_all_ready=True)
        self.assertTrue(any("future" in e for e in errs_fut), errs_fut)

        # Reject mismatched proposed release commit
        errs_rel = maya_core_cutover.validate_cutover_json(
            rep_ok,
            require_all_ready=True,
            proposed_release={"commit": "othercommit999", "binary_sha256": "1" * 64, "platform": "linux-x86_64-cuda"},
        )
        self.assertTrue(any("proposed release commit" in e for e in errs_rel), errs_rel)

        # Zero advisory wording in select_engine
        sel = maya_core_cutover.select_default_engine("hy4", "core", True, None, pack_available=True)
        self.assertNotIn("advisory", sel.reason.lower())

    def test_p0_08_ipv6_loopback_formatting_and_dry_run_no_dirs(self) -> None:
        self.assertEqual(launch._format_loopback_url("::1", 8080), "http://[::1]:8080")
        self.assertEqual(launch._format_loopback_url("127.0.0.1", 8080), "http://127.0.0.1:8080")
        with tempfile.TemporaryDirectory() as td:
            target = Path(td) / "fresh_root"
            rc = launch.gui_main(["--data-dir", str(target), "--dry-run", "--headless"])
            self.assertNotEqual(rc, 0)
            self.assertFalse(target.exists(), "gui_main --dry-run must NOT create data_dir")


class TestP0SecurityAndP1RuntimeServer(unittest.TestCase):
    def test_p0_s1_p1_06_p0_s2_unified_security_allowlist_and_quarantine(self) -> None:
        secret_env = "TOP_SECRET_ENV_VALUE_884422"
        secret_key = "SUPER_SECRET_API_KEY_113355"
        with tempfile.TemporaryDirectory(prefix="maya-r2-sec-") as td:
            root = Path(td)
            cfg_dir = root / "configs"
            models_dir = root / "models"
            cfg_dir.mkdir()
            models_dir.mkdir()
            w_a = models_dir / "model-a.gguf"
            w_b = models_dir / "model-b.gguf"
            w_left = models_dir / "orphan-leftover.gguf"
            w_a.write_bytes(_make_minimal_gguf("qwen4moe"))
            w_b.write_bytes(_make_minimal_gguf("ds4"))
            w_left.write_bytes(b"GGUF\x03\x00\x00\x00left")

            config_store.save_config(
                cfg_dir / "maya-qwen4moe.json",
                {
                    "model_id": "qwen4moe",
                    "model_path": str(w_a),
                    "settings": {"ctx_max": 32768},
                    "env": {"PRIVATE_TOKEN_XYZ": secret_env, "SYCL_CACHE_PERSISTENT": "1"},
                },
            )
            config_store.save_config(
                cfg_dir / "maya-ds4.json",
                {
                    "model_id": "ds4",
                    "model_path": str(w_b),
                    "settings": {"ctx_max": 65536},
                },
            )

            eng = _MockEngine("qwen4moe")
            srv = http_server.create_server(
                eng,  # type: ignore[arg-type]
                host="127.0.0.1",
                port=0,
                model_id="qwen4moe",
                configs_dir=cfg_dir,
                models_dir=models_dir,
                settings_file=root / "settings.json",
                instance_token="inst-tok-r2",
                release_key="2.0.0-abcdef012345",
            )
            with srv:
                port = srv.bound_port

                # P1-06 [P0] + 1A: Public /health exposes ONLY minimal readiness keys + semver version + boolean mcp_tools (zero server names/secrets)
                st, _, raw = _http_req(port, "GET", "/health")
                self.assertEqual(st, 200)
                hdoc = json.loads(raw.decode("utf-8"))
                self.assertEqual(
                    set(hdoc.keys()),
                    {"service", "version", "status", "running", "ui_ready", "loaded", "model_loaded", "mcp_tools"},
                )
                self.assertEqual(hdoc["version"], "2.0.1")
                self.assertIsInstance(hdoc["mcp_tools"], bool)
                self.assertNotIn("HEALTH_SECRET", raw.decode("utf-8"))

                # Challenged /health proves secret possession via HMAC without sending or echoing instance_token (P0-08)
                chal = "r2-challenge-nonce"
                st, rh, raw = _http_req(port, "GET", "/health", headers={"X-Maya-Instance-Challenge": chal})
                self.assertEqual(st, 200)
                hdoc2 = json.loads(raw.decode("utf-8"))
                self.assertNotIn("instance_token", hdoc2)
                self.assertNotIn("x-maya-instance-token", rh)
                self.assertEqual(hdoc2["release_key"], "2.0.0-abcdef012345")
                self.assertEqual(rh.get("x-maya-release-key"), "2.0.0-abcdef012345")
                expected_proof = launch.compute_instance_challenge_proof(
                    "inst-tok-r2",
                    challenge=chal,
                    pid=os.getpid(),
                    release_key="2.0.0-abcdef012345",
                )
                self.assertEqual(hdoc2.get("instance_proof"), expected_proof)

                # P0-S1: Bare Host without port rejected (403)
                st, _, _ = _http_req(port, "GET", "/health", host_header="127.0.0.1")
                self.assertEqual(st, 403)

                # P0-S1: Unauthenticated control read rejected (403) because create_server defaults require_control_session=True
                st, _, _ = _http_req(port, "GET", "/api/models")
                self.assertEqual(st, 403)

                tok, csrf, cookie = _mint_session(port)
                auth_h = {
                    "X-Maya-Session": tok,
                    "X-Maya-CSRF": csrf,
                    "X-Maya-Requested-With": "MayaUI",
                    "Origin": f"http://127.0.0.1:{port}",
                    "Sec-Fetch-Site": "same-origin",
                }
                # Mismatched CSRF rejected (403)
                st, _, _ = _http_req(port, "GET", "/api/models", headers={**auth_h, "X-Maya-CSRF": "wrong-csrf"})
                self.assertEqual(st, 403)
                # Mismatched Origin rejected (403)
                st, _, _ = _http_req(port, "GET", "/api/models", headers={**auth_h, "Origin": f"http://localhost:{port}"})
                self.assertEqual(st, 403)

                # Bodyless actions reject unexpected bodies (400) & non-JSON media type (415) BEFORE changing state!
                st, _, _ = _http_req(port, "POST", "/models/unload", body={"unexpected": 1}, headers=auth_h)
                self.assertEqual(st, 400)
                self.assertTrue(eng.is_running)
                st, _, _ = _http_req(
                    port, "POST", "/models/unload",
                    raw_body=b"plain",
                    headers={**auth_h, "Content-Type": "text/plain"},
                )
                self.assertEqual(st, 415)
                self.assertTrue(eng.is_running)

                # P1-06 [P0]: Dummy private secrets in settings preview/save/diff NEVER leak in public JSON!
                st, _, raw = _http_req(
                    port,
                    "POST",
                    "/api/models/settings",
                    body={
                        "file": "maya-qwen4moe.json",
                        "settings": {"context": 65536, "env": {"MY_SECRET_KEY": secret_key}},
                        "dry_run": True,
                    },
                    headers=auth_h,
                )
                self.assertEqual(st, 200)
                dumped = raw.decode("utf-8")
                self.assertNotIn(secret_env, dumped)
                self.assertNotIn(secret_key, dumped)
                self.assertNotIn(str(w_a), dumped)

                # P0-S2: Initial active model cannot be deleted (409) because active_file is unified at init!
                st, _, _ = _http_req(
                    port, "POST", "/api/models/delete",
                    body={"file": "maya-qwen4moe.json", "files": True},
                    headers=auth_h,
                )
                self.assertEqual(st, 409)
                self.assertTrue((cfg_dir / "maya-qwen4moe.json").exists())

                # P0-S2: Leftovers omit absolute path and reject raw client path; accept ONLY server-issued id!
                st, _, raw = _http_req(port, "GET", "/api/models/leftovers", headers=auth_h)
                self.assertEqual(st, 200)
                ldoc = json.loads(raw.decode("utf-8"))
                self.assertEqual(len(ldoc["leftovers"]), 1)
                self.assertNotIn("path", ldoc["leftovers"][0])
                lid = ldoc["leftovers"][0]["id"]

                st, _, _ = _http_req(
                    port, "POST", "/api/models/leftovers",
                    body={"path": str(w_left)},
                    headers=auth_h,
                )
                self.assertEqual(st, 400)
                self.assertTrue(w_left.exists())

                st, _, _ = _http_req(
                    port, "POST", "/api/models/leftovers",
                    body={"id": lid},
                    headers=auth_h,
                )
                self.assertEqual(st, 200)
                self.assertFalse(w_left.exists())

                # The retired route stays absent. Both download routes enforce the quant allowlist.
                st, _, _ = _http_req(port, "GET", "/api/turbo", headers=auth_h)
                self.assertEqual(st, 404)
                st, _, _ = _http_req(port, "POST", "/api/turbo", body={"enabled": True}, headers=auth_h)
                self.assertEqual(st, 404)
                for route in ("/api/pull", "/api/models/download"):
                    st, _, raw = _http_req(port, "POST", route,
                                           body={"model": "qwen4moe", "variant": "unsupported"}, headers=auth_h)
                    self.assertEqual(st, 400)
                    self.assertIn("unsupported quantisation", json.loads(raw)["error"]["message"])

                # P1-03: Durable context/port/thinking-budget persist to server_settings.json.
                st, _, _ = _http_req(port, "POST", "/api/context", body={"context": 131072}, headers=auth_h)
                self.assertEqual(st, 200)
                self.assertTrue((root / "server_settings.json").is_file())
                persisted = json.loads((root / "server_settings.json").read_text(encoding="utf-8"))
                self.assertEqual(persisted["context"], 131072)

    def test_p1_01_distinct_template_switch_failure_recovery_and_model_mismatch(self) -> None:
        with tempfile.TemporaryDirectory(prefix="maya-r2-p101-") as td:
            root = Path(td)
            cfg_dir = root / "configs"
            cfg_dir.mkdir()
            config_store.save_config(cfg_dir / "maya-qwen4moe.json", {"model_id": "qwen4moe", "model_path": str(root / "q.gguf")})
            config_store.save_config(cfg_dir / "maya-nemochonk.json", {"model_id": "nemochonk", "model_path": str(root / "n.gguf")})
            config_store.save_config(cfg_dir / "maya-ds4.json", {"model_id": "ds4", "model_path": str(root / "d.gguf")})

            tok = http_server.SimpleTokenizer(vocab={10: "ok"}, eos_ids=(2,), think_end_id=4)
            eng_q = _MockEngine("qwen4moe", reply_toks=(10, 2))
            srv = http_server.create_server(
                eng_q,  # type: ignore[arg-type]
                host="127.0.0.1",
                port=0,
                model_id="qwen4moe",
                tokenizer=tok,
                dialect=get_dialect("qwen4moe"),
                configs_dir=cfg_dir,
            )

            def _factory(spec: supervisor.ModelRuntimeSpec) -> _MockEngine:
                if spec.model_id == "ds4":
                    return _MockEngine("ds4", fail_start=True)
                return _MockEngine(spec.model_id, reply_toks=(10, 2))

            srv.supervisor.set_engine_factory(_factory)  # type: ignore[arg-type]
            srv.supervisor.set_tokenizer_loader(lambda spec, hs: (tok, get_dialect(spec.model_id)))

            with srv:
                port = srv.bound_port
                tok_s, csrf_s, _ = _mint_session(port)
                hdrs = {"X-Maya-Session": tok_s, "X-Maya-CSRF": csrf_s, "X-Maya-Requested-With": "MayaUI"}

                # 1. Initial Qwen4 template uses <|im_start|>
                st, _, raw = _http_req(port, "POST", "/apply-template", body={"messages": [{"role": "user", "content": "hi"}]}, headers=hdrs)
                self.assertEqual(st, 200)
                self.assertIn("<|im_start|>", json.loads(raw.decode("utf-8"))["prompt"])

                # Mismatched request model rejected (400)
                st, _, _ = _http_req(
                    port, "POST", "/v1/chat/completions",
                    body={"model": "nemochonk", "messages": [{"role": "user", "content": "hi"}]},
                    headers=hdrs,
                )
                self.assertEqual(st, 400)

                # 2. Switch to NemoChonk -> template renderer MUST rebuild to NemoChonk [INST]!
                st, _, _ = _http_req(port, "POST", "/api/models/switch", body={"file": "maya-nemochonk.json"}, headers=hdrs)
                self.assertEqual(st, 200)
                st, _, raw = _http_req(port, "POST", "/apply-template", body={"messages": [{"role": "user", "content": "hi"}]}, headers=hdrs)
                self.assertEqual(st, 200)
                self.assertIn("[INST]", json.loads(raw.decode("utf-8"))["prompt"])

                # 3. Failed switch to ds4 -> rolls back cleanly to NemoChonk with sanitized error (no /secret/path)!
                st, _, raw = _http_req(port, "POST", "/api/models/switch", body={"file": "maya-ds4.json"}, headers=hdrs)
                self.assertEqual(st, 503)
                self.assertNotIn("/secret/path", raw.decode("utf-8"))
                self.assertEqual(srv.config.model_id, "nemochonk")

                # 4. Unload + reload cycle (strict zero-byte bodyless POST, P0-S1)
                st, _, _ = _http_req(port, "POST", "/models/unload", raw_body=b"", headers=hdrs)
                self.assertEqual(st, 200)
                self.assertFalse(srv.supervisor.status().loaded)
                st, _, _ = _http_req(port, "POST", "/models/load", raw_body=b"", headers=hdrs)
                self.assertEqual(st, 200)
                self.assertTrue(srv.supervisor.status().loaded)

    def test_p1_03_p1_s4_p1_s5_multimodal_stream_and_owner_renewal_resume(self) -> None:
        png = _make_png_1x1()
        b64 = base64.b64encode(png).decode("ascii")
        tok = http_server.SimpleTokenizer(vocab={10: "hello ", 11: "world"}, eos_ids=(2,), think_end_id=4)
        eng = _MockEngine("qwen4moe", reply_toks=(10, 11, 2))
        srv = http_server.create_server(eng, host="127.0.0.1", port=0, model_id="qwen4moe", tokenizer=tok)  # type: ignore[arg-type]

        # P1-S4: Corrupt PNG with trailing garbage after zlib stream rejected!
        bad_png = _make_png_1x1()
        with self.assertRaises(ValueError):
            web_api.decode_image_bytes(bad_png[:30] + b"\xff\xff\xff")

        # P1-S5: Aggregate byte budget enforced on append and released on eviction!
        reg = http_server._ResumableStreamRegistry(max_total_bytes=4096, max_job_bytes=4096)
        j1 = reg.create(owner_id="o1")
        j1.append({"d": "x" * 2000})
        j2 = reg.create(owner_id="o1")
        j2.append({"d": "y" * 3000})
        self.assertTrue(j2.truncated)
        self.assertLessEqual(reg.total_reserved_bytes, 4096)

        with srv:
            port = srv.bound_port
            tok1, csrf1, cookie1 = _mint_session(port)
            hdrs1 = {"X-Maya-Session": tok1, "X-Maya-CSRF": csrf1, "X-Maya-Requested-With": "MayaUI", "Cookie": cookie1}

            # Streamed /v1/messages with image MUST stage pictures_path (no longer dropped!)
            st, _, raw = _http_req(
                port,
                "POST",
                "/v1/messages",
                body={
                    "model": "qwen4moe",
                    "max_tokens": 16,
                    "stream": True,
                    "messages": [{
                        "role": "user",
                        "content": [
                            {"type": "text", "text": "describe"},
                            {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": b64}},
                        ],
                    }],
                },
                headers=hdrs1,
            )
            self.assertEqual(st, 200)
            self.assertIsNotNone(eng.seen_requests[-1].pictures_path)

            # /v1/responses with input_image MUST stage pictures_path too!
            st, _, _ = _http_req(
                port,
                "POST",
                "/v1/responses",
                body={
                    "model": "qwen4moe",
                    "input": [{"type": "input_image", "image_url": f"data:image/png;base64,{b64}"}],
                },
                headers=hdrs1,
            )
            self.assertEqual(st, 200)
            self.assertIsNotNone(eng.seen_requests[-1].pictures_path)

            # P1-S5: Start resumable stream under session 1, renew session 2 preserving HttpOnly maya_owner cookie, resume stream!
            st, rh, raw = _http_req(
                port,
                "POST",
                "/v1/chat/completions",
                body={"model": "qwen4moe", "stream": True, "maya_resume": True, "messages": [{"role": "user", "content": "hi"}]},
                headers=hdrs1,
            )
            self.assertEqual(st, 200)
            job_id = rh.get("x-maya-job-id")
            self.assertTrue(job_id)

            # Renew session using the same maya_owner cookie (simulating browser refresh or token expiry renewal)
            tok2, csrf2, _ = _mint_session(port, cookie=cookie1)
            self.assertNotEqual(tok1, tok2)
            hdrs2 = {"X-Maya-Session": tok2, "X-Maya-CSRF": csrf2, "X-Maya-Requested-With": "MayaUI", "Cookie": cookie1}
            st, _, raw2 = _http_req(port, "GET", f"/v1/maya/stream?id={job_id}&from=0", headers=hdrs2)
            self.assertEqual(st, 200)
            self.assertIn(b"hello ", raw2)

            # Different owner (no cookie) MUST get 403!
            tok3, csrf3, _ = _mint_session(port)
            hdrs3 = {"X-Maya-Session": tok3, "X-Maya-CSRF": csrf3, "X-Maya-Requested-With": "MayaUI"}
            st, _, _ = _http_req(port, "GET", f"/v1/maya/stream?id={job_id}&from=0", headers=hdrs3)
            self.assertEqual(st, 403)


class TestP1TokenizersDialectsPricingResourcesAndP2(unittest.TestCase):
    def test_p1_04_atomic_added_tokens_all_three_tokenizers_and_ordered_splits(self) -> None:
        # 1. Byte-level BPE with ordinary added token (type 4 / special=False)
        bpe = ByteLevelBPETokenizer(
            {"a": 0, "b": 1, "c": 2},
            special_tokens={"<|ctrl|>": 3},
            added_tokens={"<USER_TOK>": 4},
        )
        self.assertEqual(bpe.encode("a<USER_TOK>b<|ctrl|>c", parse_special=True), [0, 4, 1, 3, 2])
        # parse_special=False still matches ordinary added tokens atomically while decoding keeps them on skip_special_tokens=True!
        ids_no_spec = bpe.encode("a<USER_TOK>b", parse_special=False)
        self.assertEqual(ids_no_spec, [0, 4, 1])
        self.assertEqual(bpe.decode([0, 4, 3, 1], skip_special_tokens=True), "a<USER_TOK>b")

        # 2. SentencePiece BPE with ordinary added token
        sp = SentencePieceBPETokenizer(
            {"\u2581": 0, "a": 1, "b": 2},
            special_tokens={"</s>": 3},
            added_tokens={"<SP_TOK>": 4},
            add_dummy_prefix=False,
        )
        self.assertEqual(sp.encode("a<SP_TOK>b", parse_special=False), [1, 4, 2])
        self.assertEqual(sp.decode([1, 4, 3, 2], skip_special_tokens=True), "a<SP_TOK>b")

        # 3. Unigram with ordinary added token
        uni = UnigramTokenizer(
            [("<unk>", 0.0), ("a", -1.0), ("b", -1.0)],
            special_tokens={"</s>": 3},
            added_tokens={"<UNI_TOK>": 4},
            add_dummy_prefix=False,
        )
        self.assertEqual(uni.encode("a<UNI_TOK>b", parse_special=False), [1, 4, 2])

        # 4. Unsupported HF pre_tokenizer & normalizer explicitly rejected
        with self.assertRaises(ValueError):
            gguf_loader.from_hf_json({
                "model": {"type": "BPE", "vocab": {"a": 0}, "merges": []},
                "pre_tokenizer": {"type": "UnsupportedPreTokenizerXYZ"},
            })
        with self.assertRaises(ValueError):
            gguf_loader.from_hf_json({
                "model": {"type": "BPE", "vocab": {"a": 0}, "merges": []},
                "normalizer": {"type": "UnsupportedNormalizerXYZ"},
            })

    def test_p1_05_full_call_buffering_rejects_unclosed_and_bad_separators(self) -> None:
        d = NemoChonkDialect()
        # Missing closing brace after valid argument MUST NOT dispatch!
        trunc = '[TOOL_CALLS]run[ARGS]{"cmd": "ls"'
        for chunk in (1, 2, 5, len(trunc)):
            res = d.parse(trunc, chunk_size=chunk)
            self.assertEqual(res.tool_calls, [])
            self.assertIn("run", res.content)

        # Missing comma separator MUST NOT dispatch!
        bad_sep = '[TOOL_CALLS]run[ARGS]{"a": 1 "b": 2}'
        for chunk in (1, 3, len(bad_sep)):
            res = d.parse(bad_sep, chunk_size=chunk)
            self.assertEqual(res.tool_calls, [])

        # Complete sibling after truncated call IS recovered; incomplete sibling is NOT!
        pair_bad_good = '[TOOL_CALLS]bad[ARGS]{"a": 1[TOOL_CALLS]good[ARGS]{"ok": true}'
        for chunk in (1, 4, len(pair_bad_good)):
            res = d.parse(pair_bad_good, chunk_size=chunk)
            self.assertEqual([(c.name, c.arguments) for c in res.tool_calls], [("good", {"ok": True})])

    def test_p1_c1_overrides_only_duplicate_rejection_and_unified_catalog(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p_path = Path(td) / "api_prices.json"
            tr = web_api.SavingsTracker(prices_path=p_path)
            # Conflicting duplicate aliases rejected!
            with self.assertRaises(ValueError):
                tr.update_prices({"ds4": {"input_per_m": 1.0}, "deepseek": {"input_per_m": 2.0}})
            # Save single override -> disk file stores overrides only, snapshot separates default vs effective
            tr.update_prices({"qwen4moe": {"input_per_m": 0.99}})
            disk = json.loads(p_path.read_text(encoding="utf-8"))
            self.assertEqual(list(disk["overrides"].keys()), ["qwen4moe"])
            snap = tr.savings_snapshot()
            self.assertNotEqual(
                snap["default_prices"]["qwen4moe"]["input_per_m"],
                snap["effective_prices"]["qwen4moe"]["input_per_m"],
            )
            self.assertEqual(snap["effective_prices"]["qwen4moe"]["input_per_m"], 0.99)

        # Unified catalog resolves ik2 quants and preserves both default_context and max_context
        cat = web_api.build_in_scope_catalog()
        by_id = {m["id"]: m for m in cat["models"]}
        self.assertEqual(by_id["ik2"]["variants"], ["Maya-L", "UD-Q4_K_XL"])
        self.assertEqual(by_id["qwen4moe"]["default_context"], 32768)
        self.assertEqual(by_id["qwen4moe"]["max_context"], 1048576)

    def test_p1_d3_and_p2_resources_versions_hygiene_and_agent_bench(self) -> None:
        # P1-D3: legacy setup.py moved away from repo root; installed resources verify cleanly!
        self.assertFalse((REPO_ROOT / "setup.py").exists())
        self.assertFalse((REPO_ROOT / "legacy_setup.py").exists())
        ok, missing = resources.verify_installed_resources()
        self.assertTrue(ok, f"missing packaged resources: {missing}")

        # P2-02: Single canonical version across VERSION, pyproject.toml, maya_app, and MayaEngine.iss
        canon_ver = (REPO_ROOT / "VERSION").read_text(encoding="utf-8").strip()
        self.assertEqual(canon_ver, "2.0.1")
        self.assertIn(f'version = "{canon_ver}"', (REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
        self.assertIn(f'#define MyAppVersion "{canon_ver}"', (REPO_ROOT / "packaging" / "windows" / "MayaEngine.iss").read_text(encoding="utf-8"))

        # P2-01: Release-mode hygiene fails on missing mandatory inputs AND missing built package
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            findings = check_legacy_retirement.check_hygiene(tdp, release_mode=True)
            self.assertTrue(any(f["kind"] == "missing_mandatory_input" for f in findings))
            # Release mode without --built-package MUST fail!
            no_pkg = check_legacy_retirement.check_hygiene(REPO_ROOT, release_mode=True)
            self.assertTrue(any(f["kind"] == "missing_built_package" for f in no_pkg))
            # Build a genuine wheel archive (with METADATA + WHEEL + RECORD + entry_points.txt) + native core_bin + matching staged release + installed tree!
            import base64 as _b64
            import hashlib as _hl

            plat = release_index.current_platform_id()
            whl_path = tdp / f"maya_engine-{canon_ver}-py3-none-any.whl"
            di = f"maya_engine-{canon_ver}.dist-info"
            rec_rows: list[str] = []
            with zipfile.ZipFile(whl_path, "w") as zf:
                for pyf in sorted((REPO_ROOT / "maya_app").rglob("*")):
                    if pyf.is_file() and "__pycache__" not in pyf.parts:
                        arc = pyf.relative_to(REPO_ROOT).as_posix()
                        raw = pyf.read_bytes()
                        zf.writestr(arc, raw)
                        hb = _b64.urlsafe_b64encode(_hl.sha256(raw).digest()).rstrip(b"=").decode("ascii")
                        rec_rows.append(f"{arc},sha256={hb},{len(raw)}")
                meta_b = f"Metadata-Version: 2.1\nName: maya-engine\nVersion: {canon_ver}\n".encode("utf-8")
                whl_b = b"Wheel-Version: 1.0\nGenerator: bdist_wheel\nRoot-Is-Purelib: true\nTag: py3-none-any\n"
                ep_b = b"[console_scripts]\nmaya = maya_app.launch:main\nmaya-cli = maya_app.cli:main\n\n[gui_scripts]\nmaya-gui = maya_app.launch:gui_main\n"
                for m_arc, m_b in ((f"{di}/METADATA", meta_b), (f"{di}/WHEEL", whl_b), (f"{di}/entry_points.txt", ep_b)):
                    zf.writestr(m_arc, m_b)
                    hb = _b64.urlsafe_b64encode(_hl.sha256(m_b).digest()).rstrip(b"=").decode("ascii")
                    rec_rows.append(f"{m_arc},sha256={hb},{len(m_b)}")
                rec_rows.append(f"{di}/RECORD,,")
                zf.writestr(f"{di}/RECORD", ("\n".join(rec_rows) + "\n").encode("utf-8"))
            seed, pub = crypto.generate_ed25519_keypair(force_pure_python=True)
            url_base = f"https://github.com/mw00/MayaEngine/releases/download/v{canon_ver}"
            staged_dir = tdp / "staged"
            staged_dir.mkdir()
            core_stub = tdp / "maya-core"
            core_stub.write_bytes(b"\x7fELF\x02\x01\x01\x00" + b"\x00" * 56)
            core_stub.chmod(0o755)
            core_zip = staged_dir / f"maya-core-{canon_ver}-{plat}.zip"
            with zipfile.ZipFile(core_zip, "w") as zf:
                zf.writestr("maya-core", core_stub.read_bytes())
                zf.writestr("core_manifest.json", json.dumps({"schema": 1, "version": canon_ver, "entrypoint": "maya-core"}))
            app_zip = staged_dir / f"maya-app-{canon_ver}-{plat}.zip"
            with zipfile.ZipFile(app_zip, "w") as zf:
                zf.writestr(f"app/{whl_path.name}", whl_path.read_bytes())
            raw_idx = {
                "schema": 2,
                "channel": "production",
                "dry_run": False,
                "version": canon_ver,
                "platform": plat,
                "module_abi": {"major": 1, "minor": 0},
                "backend_abi_major": 1,
                "abi_semver": "1.0.0",
                "repo": "mw00/MayaEngine",
                "repo_id": 1407997858,
                "core": {"latest": canon_ver, canon_ver: {"version": canon_ver, "filename": core_zip.name, "entrypoint": "maya-core", "url": f"{url_base}/{core_zip.name}", "sha256": crypto.sha256_file(core_zip), "size": core_zip.stat().st_size}},
                "app": {"latest": canon_ver, canon_ver: {"version": canon_ver, "filename": app_zip.name, "url": f"{url_base}/{app_zip.name}", "sha256": crypto.sha256_file(app_zip), "size": app_zip.stat().st_size}},
                "packs": {"cuda12": {"latest": canon_ver, canon_ver: {"version": canon_ver, "backend_abi_major": 1, "url": f"{url_base}/p.zip", "sha256": "c" * 64, "size": 10}}},
                "modules": {
                    mid: {"latest": canon_ver, canon_ver: {"version": canon_ver, "url": f"{url_base}/m-{mid}.zip", "sha256": "d" * 64, "size": 10}}
                    for mid in ("qwen4moe", "ik2", "hy4", "nemochonk", "glm53", "ds4")
                },
                "releases": {
                    canon_ver: {
                        "core": canon_ver,
                        "app": canon_ver,
                        "packs": ["cuda12"],
                        "modules": {mid: canon_ver for mid in ("qwen4moe", "ik2", "hy4", "nemochonk", "glm53", "ds4")},
                        "platform": plat,
                    }
                },
            }
            idx_path = staged_dir / "index.json"
            idx_path.write_text(json.dumps(crypto.sign_index(raw_idx, seed, key_id="maya-v2-test", force_pure_python=True)), encoding="utf-8")
            inst_tree = tdp / "installed_tree"
            with zipfile.ZipFile(whl_path, "r") as zf:
                for info in zf.infolist():
                    if info.filename.startswith("maya_app/"):
                        dst = inst_tree / "app" / info.filename
                        dst.parent.mkdir(parents=True, exist_ok=True)
                        dst.write_bytes(zf.read(info.filename))
            fake_ver_proc = subprocess.CompletedProcess([str(core_stub), "--version"], 0, f"maya-core {canon_ver}\n", "")
            with mock.patch("tools.check_version_consistency.subprocess.run", return_value=fake_ver_proc):
                real_findings = check_legacy_retirement.check_hygiene(
                    REPO_ROOT,
                    release_mode=True,
                    built_package=whl_path,
                    installed_tree=inst_tree,
                    staged_release_dir=staged_dir,
                    public_key=pub,
                    core_bin=core_stub,
                    require_stage_release_binding=False,
                )
            self.assertEqual(real_findings, [], f"unexpected hygiene findings: {real_findings}")

        # P2-03: agent_bench explicit outcomes, full_run + measured_window reconciliation, drain_duration
        reqs = [
            {"kind": "turn", "t_send": 0.5, "t_first": 0.6, "t_done": 1.0, "outcome": "completed", "prompt_tokens": 10, "output_tokens": 20},
            {"kind": "turn", "t_send": 1.2, "t_first": None, "t_done": 1.5, "outcome": "failed", "error": "http 500"},
            {"kind": "turn", "t_send": 2.0, "t_first": None, "t_done": None, "outcome": "incomplete", "error": "drain timeout"},
        ]
        s = agent_bench.summarize(reqs, warmup=0.0, duration=5.0, drain_duration=1.25)
        self.assertEqual(s["drain_duration"], 1.25)
        self.assertTrue(s["full_run"]["reconciled"])
        self.assertTrue(s["measured_window"]["reconciled"])
        self.assertEqual(s["full_run"]["admitted"], 3)
        self.assertEqual(s["measured_window"]["admitted"], 3)

    def test_app_side_p0_03_and_p1_08_geometry_and_approved_revisions(self) -> None:
        # P0-03: Mini 24L/2304/3-loop and Flash 45L pass; wrong geometry rejected
        registry.validate_model_variant(
            model_id="ik2",
            architecture="inkling2_loop",
            metadata={"inkling2.block_count": 24, "inkling2.embedding_length": 2304, "inkling2.loop_count": 3},
            require_positive_evidence=True,
        )
        with self.assertRaises(registry.OutOfScopeModelError):
            registry.validate_model_variant(
                model_id="ik2",
                architecture="inkling2_loop",
                metadata={"inkling2.block_count": 24, "inkling2.embedding_length": 2304, "inkling2.loop_count": 1},
            )
        registry.validate_model_variant(
            model_id="glm53",
            architecture="glm53",
            metadata={"glm53.block_count": 45, "glm53.embedding_length": 4096, "glm53.expert_count": 288},
            require_positive_evidence=True,
        )
        with self.assertRaises(registry.OutOfScopeModelError):
            registry.validate_model_variant(
                model_id="glm53",
                architecture="glm53",
                metadata={"glm53.block_count": 78, "glm53.embedding_length": 6144},
            )

        # P1-08: import_model_dir verifies complete shard sets and approved_revisions digests
        import struct as _struct

        def _gguf_q4() -> bytes:
            k = b"general.architecture"
            v = b"qwen4exp"
            return b"GGUF" + _struct.pack("<IQQ", 3, 0, 1) + _struct.pack("<Q", len(k)) + k + _struct.pack("<IQ", 8, len(v)) + v

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            mdir = root / "m"
            mdir.mkdir()
            s1 = mdir / "m-00001-of-00002.gguf"
            s2 = mdir / "m-00002-of-00002.gguf"
            s1.write_bytes(_gguf_q4() + b"part1")
            with self.assertRaises(manager.ModelImportError):
                manager.import_model_dir(root / "data", mdir, model_id="qwen4moe")
            s2.write_bytes(_gguf_q4() + b"part2")
            good_revs = {
                s1.name: [crypto.sha256_file(s1)],
                s2.name: [crypto.sha256_file(s2)],
            }
            entry = manager.import_model_dir(root / "data", mdir, model_id="qwen4moe", approved_revisions=good_revs)
            self.assertEqual(len(entry["verified_revisions"]), 2)
            with self.assertRaises(manager.ModelImportError):
                manager.import_model_dir(root / "data2", mdir, model_id="qwen4moe", approved_revisions={s1.name: ["0" * 64]})


if __name__ == "__main__":
    unittest.main()
