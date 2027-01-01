# SPDX-License-Identifier: Apache-2.0
"""Comprehensive Phase 5A Paired Product & Packaging Pass tests.

Covers all 5 deliverables:
  1. Residual R13 polish items (N30, N23, N25, A24, L1 P1-05, L1 P1-08, N15, N32, literal space, the source launcher).
  2. App half of R4-P0-01 pinned direct-child modules/ stage layout + 6-model production-catalogue.json.
  3. Product Decision 1A: Server MCP strictly in maya_app (config, CLI, stdio, Streamable HTTP, HTTP server).
  4. Product Decision 2A: Complete Turbo removal regression checks.
  5. Product Decision 3A: 6 Tier-1 languages, NemoChonk Maya-XS catalog, and deterministic pure-JSON export.
"""

from __future__ import annotations

import hashlib
import http.client
import io
import json
import os
import re
import subprocess
import sys
import tarfile
import tempfile
import textwrap
import threading
import unittest
from collections import Counter
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from unittest.mock import patch

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from maya_app import cli, config_store, i18n, pricing  # noqa: E402
from maya_app.chat.dialects import Qwen4MoEDialect, ToolCall  # noqa: E402
from maya_app.install import catalog, crypto, manager as inst_mgr, release_index as ri  # noqa: E402
from maya_app.resources import (  # noqa: E402
    REQUIRED_LOCALE_FILES,
    REQUIRED_WEB_RESOURCES,
    verify_installed_resources,
)
from maya_app.serve import (  # noqa: E402
    DoneStats,
    EngineError,
    EngineEvent,
    ReadyHandshake,
    SimpleTokenizer,
    http_server,
    mcp,
)
from tools import (  # noqa: E402
    check_legacy_retirement,
    check_version_consistency,
    export_release_catalogue,
    maya_core_release_pack,
)

VERSION = (REPO_ROOT / "VERSION").read_text(encoding="utf-8").strip()


def _http_req(
    port: int,
    method: str,
    path: str,
    *,
    body: Any = None,
    headers: dict[str, str] | None = None,
) -> tuple[int, dict[str, str], bytes]:
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    try:
        hdrs = dict(headers or {})
        raw_body: bytes | None = None
        if body is not None:
            if isinstance(body, (bytes, bytearray)):
                raw_body = bytes(body)
            elif isinstance(body, str):
                raw_body = body.encode("utf-8")
            else:
                raw_body = json.dumps(body).encode("utf-8")
                hdrs.setdefault("Content-Type", "application/json")
        conn.request(method, path, body=raw_body, headers=hdrs)
        resp = conn.getresponse()
        data = resp.read()
        resp_hdrs = {k.lower(): v for k, v in resp.getheaders()}
        return resp.status, resp_hdrs, data
    finally:
        conn.close()


class _CharTokenizer:
    """Lossless 1-codepoint-per-token adapter for deterministic HTTP + dialect tests."""

    eos_token_id = 2
    eos_token_ids = (2,)
    eos_ids = frozenset({2})
    think_end_id = None

    def encode(self, text: str) -> list[int]:
        return [ord(c) + 100 for c in (text or "")]

    def decode(self, ids: list[int]) -> str:
        return "".join(chr(i - 100) for i in ids if i >= 100)

    def decode_token(self, tid: int) -> str:
        return chr(tid - 100) if tid >= 100 else ""


class _MockSlotHandle:
    def __init__(self, events: list[EngineEvent], rid: int = 1, slot_id: int = 0) -> None:
        self.rid = rid
        self.slot_id = slot_id
        self.finished = threading.Event()
        self._events = list(events)
        self.stopped = False

    def iter_events(self, timeout: float | None = None):
        for ev in self._events:
            yield ev
        self.finished.set()

    def stop(self) -> None:
        self.stopped = True
        self.finished.set()


class _ScriptedEngine:
    """Minimal scripted fake engine driving multi-turn server MCP + client tool calls."""

    def __init__(
        self,
        tokenizer: Any = None,
        texts: list[str] | None = None,
        *,
        model_id: str = "qwen4moe",
        responses: list[Any] | None = None,
    ) -> None:
        self.model_id = model_id
        self.arch = model_id
        self.is_running = True
        self.max_context = 32768
        self.parallel = 1
        self.cmd = ("maya-core", "--model", "fake.gguf")
        self.env: dict[str, str] = {}
        self.handshake = ReadyHandshake(max_context=32768, parallel=1, can_stop=True, can_pause=True)
        self.info = {"model": model_id, "arch": model_id}
        self._proc = type("_P", (), {"pid": 424242})()
        self._on_stderr_line = None
        self.last_crash = None
        self._tokenizer = tokenizer if tokenizer is not None else _CharTokenizer()
        self._texts = list(texts) if texts is not None else []
        self.calls: list[Any] = []

    def start(self) -> ReadyHandshake:
        self.is_running = True
        return self.handshake

    def close(self) -> None:
        self.is_running = False

    def health(self) -> dict[str, Any]:
        return {
            "running": self.is_running,
            "loaded": True,
            "model": self.model_id,
            "max_context": self.max_context,
            "parallel": self.parallel,
        }

    def generate(self, req: Any, *, slot_timeout: float | None = 30.0) -> _MockSlotHandle:
        if not self.is_running:
            raise EngineError("engine is not running")
        self.calls.append(req)
        idx = min(len(self.calls) - 1, len(self._texts) - 1)
        out_text = self._texts[idx]
        tids = self._tokenizer.encode(out_text)
        evs = [EngineEvent(kind="tok", token_id=t) for t in tids]
        evs.append(
            EngineEvent(
                kind="done",
                done=DoneStats(
                    generated=len(tids),
                    prompt_tokens=len(getattr(req, "prompt_ids", ()) or ()),
                    prompt_ms=5.0,
                    decode_ms=5.0,
                    finish="stop",
                    reused=0,
                ),
            )
        )
        return _MockSlotHandle(evs, rid=len(self.calls))


# ===========================================================================
# 1. Residual R13 Polish Closures (7 P1 / 2 P2 + 2 follow-ups)
# ===========================================================================


class TestR13PolishClosures(unittest.TestCase):
    def test_n30_retire_generation_restores_reverse_on_read_error(self) -> None:
        from maya_app.install import repo_identity

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            plat = ri.current_platform_id()
            if plat.startswith("windows-"):
                bin_hdr = b"MZ" + b"\x00" * 58 + b"\x40\x00\x00\x00PE\x00\x00" + b"\x64\x86" + b"\x00" * 32
                exe_name = "maya-core.exe"
                lib_ext = ".dll"
            else:
                bin_hdr = b"\x7fELF\x02\x01\x01\x00" + b"\x00" * 56
                exe_name = "maya-core"
                lib_ext = ".so"
            seed, pub = crypto.generate_ed25519_keypair(force_pure_python=True)
            out_dir = root / "stage_out"

            def _make_inputs(tag: str) -> tuple[Path, dict[str, Path], dict[str, Path]]:
                sdir = root / f"src_{tag}"
                sdir.mkdir(parents=True, exist_ok=True)
                eng = sdir / exe_name
                eng.write_bytes(bin_hdr + tag.encode("utf-8"))
                eng.chmod(0o755)
                plib = sdir / f"maya-backend-cuda13{lib_ext}"
                plib.write_bytes(bin_hdr + b"cuda13" + tag.encode("utf-8"))
                mods: dict[str, Path] = {}
                for mid in maya_core_release_pack.IN_SCOPE_MODELS:
                    mdir = sdir / "mods" / mid
                    mdir.mkdir(parents=True, exist_ok=True)
                    cat_entry = next(m for m in ri.PRODUCTION_CATALOGUE_DOC["models"] if m["id"] == mid)
                    mdoc = json.loads((REPO_ROOT / "models" / mid / "manifest.json").read_text(encoding="utf-8"))
                    mdoc["module_version"] = cat_entry["module_version"]
                    mdoc["formats"] = list(cat_entry["formats"])
                    mdoc["gguf_architecture"] = list(cat_entry["gguf_architecture"])
                    mdoc["hf_model_types"] = list(cat_entry["hf_model_types"])
                    mdoc["build_id"] = f"{VERSION}-{tag}-{mid}"
                    (mdir / "manifest.json").write_text(json.dumps(mdoc), encoding="utf-8")
                    mlib = mdir / f"maya-model-{mid}{lib_ext}"
                    mlib.write_bytes(bin_hdr + mid.encode("utf-8") + tag.encode("utf-8"))
                    mods[mid] = mdir
                return eng, {"cuda13": plib}, mods

            good_ver = subprocess.CompletedProcess(["maya-core", "--version"], 0, f"maya-core {VERSION}\n", "")
            with (
                patch.dict(repo_identity.PINNED_RELEASE_PUBLIC_KEYS, {"maya-v2-release-2026": pub.hex()}, clear=False),
                patch("tools.check_version_consistency.subprocess.run", return_value=good_ver),
            ):
                eng1, packs1, mods1 = _make_inputs("g1")
                maya_core_release_pack.stage_production_release(
                    out_dir=out_dir,
                    engine_bin=eng1,
                    version=VERSION,
                    platform_id=plat,
                    base_url=f"https://github.com/mw00/MayaEngine/releases/download/v{VERSION}",
                    signing_seed=seed,
                    packs=packs1,
                    modules=mods1,
                    repo_root=REPO_ROOT,
                    ed25519_backend="pure",
                    enforce_version_consistency=True,
                    allow_replace=False,
                )
                gen1_dir = maya_core_release_pack.resolve_stage_generation_dir(out_dir)
                gen1_before = sorted(p.relative_to(gen1_dir).as_posix() for p in gen1_dir.rglob("*") if p.is_file())
                self.assertTrue(gen1_before)

                # Stage generation 2 (gen 1 becomes prior_gen, kept)
                eng2, packs2, mods2 = _make_inputs("g2")
                maya_core_release_pack.stage_production_release(
                    out_dir=out_dir,
                    engine_bin=eng2,
                    version=VERSION,
                    platform_id=plat,
                    base_url=f"https://github.com/mw00/MayaEngine/releases/download/v{VERSION}",
                    signing_seed=seed,
                    packs=packs2,
                    modules=mods2,
                    repo_root=REPO_ROOT,
                    ed25519_backend="pure",
                    enforce_version_consistency=True,
                    allow_replace=True,
                )

                # Stage generation 3 -> tries to retire gen 1; simulate read error mid-retirement
                # after at least one file in gen 1 has been side-moved (.gret.)!
                orig_sha = maya_core_release_pack.sha256_file
                seen_gret = {"n": 0, "tripped": False}

                def _fail_retire_sha(p: Path) -> tuple[str, int]:
                    if ".gret-" in str(p):
                        seen_gret["n"] += 1
                        if seen_gret["n"] == 2 and not seen_gret["tripped"]:
                            seen_gret["tripped"] = True
                            raise OSError("simulated N30 read error mid-retire")
                    return orig_sha(p)

                eng3, packs3, mods3 = _make_inputs("g3")
                with (
                    patch.object(maya_core_release_pack, "sha256_file", side_effect=_fail_retire_sha),
                    self.assertRaises(maya_core_release_pack.ReleasePackError) as cm_n30,
                ):
                    maya_core_release_pack.stage_production_release(
                        out_dir=out_dir,
                        engine_bin=eng3,
                        version=VERSION,
                        platform_id=plat,
                        base_url=f"https://github.com/mw00/MayaEngine/releases/download/v{VERSION}",
                        signing_seed=seed,
                        packs=packs3,
                        modules=mods3,
                        repo_root=REPO_ROOT,
                        ed25519_backend="pure",
                        enforce_version_consistency=True,
                        allow_replace=True,
                    )
                self.assertTrue(seen_gret["tripped"], "expected N30 retirement sha hook to fire on second side-moved file")
                # Every moved file in gen 1 MUST be restored intact in reverse order (zero lost/half-moved files)!
                gen1_after = sorted(p.relative_to(gen1_dir).as_posix() for p in gen1_dir.rglob("*") if p.is_file())
                self.assertEqual(gen1_before, gen1_after)
                self.assertIn("simulated N30 read error", str(cm_n30.exception))

    def test_n23_skip_dependent_stage_reads_on_failed_lease(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            stage = root / "stage"
            stage.mkdir()
            (stage / "index.json").write_text('{"schema":2}', encoding="utf-8")
            (stage / "dummy.zip").write_bytes(b"not-opened")

            opened_stage_files: list[str] = []
            orig_open = Path.open
            orig_read_bytes = Path.read_bytes

            def _spy_open(self_p: Path, *a: Any, **kw: Any):
                if str(stage) in str(self_p):
                    opened_stage_files.append(str(self_p))
                return orig_open(self_p, *a, **kw)

            def _spy_read_bytes(self_p: Path):
                if str(stage) in str(self_p):
                    opened_stage_files.append(str(self_p))
                return orig_read_bytes(self_p)

            def _fail_lease(*_a: Any, **_kw: Any):
                raise OSError("lease lock denied")

            with (
                patch.object(Path, "open", _spy_open),
                patch.object(Path, "read_bytes", _spy_read_bytes),
                patch("tools.maya_core_release_pack.acquire_stage_generation_lease", side_effect=_fail_lease),
            ):
                res_vc = check_version_consistency.check_version_consistency(
                    REPO_ROOT,
                    staged_release_dir=stage,
                )
                self.assertFalse(res_vc["passed"])
                self.assertEqual(
                    opened_stage_files,
                    [],
                    f"version_consistency opened stage files after failed lease: {opened_stage_files}",
                )

                findings, _scanned, _meta, _rt_out = check_legacy_retirement._check_hygiene_detailed(
                    REPO_ROOT,
                    staged_release_dir=stage,
                    release_mode=True,
                )
                self.assertTrue(
                    any(
                        f.get("kind") == "read_error"
                        and f.get("match") == "staged_release_dir"
                        and "lease lock denied" in str(f.get("text", ""))
                        for f in findings
                    ),
                    findings,
                )
                self.assertEqual(
                    opened_stage_files,
                    [],
                    f"legacy_retirement opened stage files after failed lease: {opened_stage_files}",
                )

    def test_n25_tar_skipped_and_duplicate_members_charged_against_stream_budget(self) -> None:
        if os.name == "nt":
            self.skipTest("POSIX Linux installer N25 test")
        import importlib.util
        from maya_app.install import repo_identity

        r13_path = Path(__file__).resolve().parent / "test_v2_phase5_app_hardening_r13.py"
        spec = importlib.util.spec_from_file_location("_r13_helpers_n25", r13_path)
        assert spec and spec.loader
        r13_mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(r13_mod)

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            stage, seed, pub, _, _ = r13_mod._stage_minimal_production_release(
                root, version=VERSION, packs=("cuda13",), tag="n25dup", app_dir=REPO_ROOT / "maya_app"
            )
            rt_files = {"runtime/python/bin/python3": b"\x7fELF-n25dup-py3"}
            base_inst = r13_mod._build_signed_linux_installer_with_runtime(
                root, stage, seed=seed, pub=pub, runtime_files=rt_files, name="base.sh"
            )
            base_raw = base_inst.read_bytes()
            base_off = base_raw.index(b"\n__MAYA_PAYLOAD_BELOW__\n") + len(b"\n__MAYA_PAYLOAD_BELOW__\n")
            with tarfile.open(fileobj=io.BytesIO(base_raw[base_off:]), mode="r:gz") as tf_base:
                base_sum = sum(m.size for m in tf_base if m.isfile())

            chunk = 32 * 1024
            dup_inst = r13_mod._build_signed_linux_installer_with_runtime(
                root,
                stage,
                seed=seed,
                pub=pub,
                runtime_files=rt_files,
                extra_tar_members=[
                    ("extra/dup.bin", b"X" * chunk),
                    ("extra/dup.bin", b"X" * chunk),
                    ("extra/skip.bin", b"Y" * chunk),
                ],
                name="dup_inst.sh",
            )
            # Budget strictly larger than base + 1 chunk, strictly smaller than base + 2 chunks (duplicate charged!)
            with patch.dict(repo_identity.PINNED_RELEASE_PUBLIC_KEYS, {"maya-v2-release-2026": pub.hex()}, clear=False):
                _ver, findings, rt_out = check_version_consistency._inspect_linux_installer_bounded_with_runtime(
                    dup_inst,
                    VERSION,
                    root=REPO_ROOT,
                    public_key=pub,
                    require_production=True,
                    max_streamed_bytes=base_sum + chunk + 1024,
                )
            self.assertIsNone(rt_out)
            self.assertTrue(
                any(
                    "duplicate" in str(f.get("error", "")).lower()
                    or "stream" in str(f.get("error", "")).lower()
                    or "budget" in str(f.get("error", "")).lower()
                    or "cap" in str(f.get("error", "")).lower()
                    for f in findings
                ),
                f"expected duplicate/stream-budget rejection, got {findings}",
            )

    def test_a24_float32_finiteness_and_bench_lane_validation(self) -> None:
        # 1e39 overflows float32 -> rejected for single-precision CLI float flags
        with self.assertRaises(ValueError):
            cli._parse_strict_c_float("1e39", key="--temperature", single_precision=True)
        # Double precision kept for --ablate-scale
        self.assertEqual(
            cli._parse_strict_c_float("1e39", key="--ablate-scale", single_precision=False),
            1e39,
        )
        # Out-of-range and stray standalone --bench-lane operands rejected
        with self.assertRaises(ValueError):
            cli.validate_assembled_engine_args(["maya-core", "--bench-lane", "2147483648"])
        with self.assertRaises(ValueError):
            cli.validate_assembled_engine_args(["maya-core", "--bench-lane", "-1"])
        with self.assertRaises(ValueError):
            cli.validate_assembled_engine_args(["maya-core", "--bench-lane", "bogus"])
        # Valid non-negative int32 lane passes
        cli.validate_assembled_engine_args(["maya-core", "--bench-lane", "0"])
        cli.validate_assembled_engine_args(["maya-core", "--bench-lane", "3"])

    def test_l1_p1_05_public_check_hygiene_runs_installed_tree_when_release_mode_false(self) -> None:
        findings_bad = check_legacy_retirement.check_hygiene(
            REPO_ROOT,
            expected_runtime_hashes={"runtime/python/bin/python3": "0" * 64},
            release_mode=False,
        )
        self.assertTrue(
            any(f.get("kind") == "unsupported_input_combination" for f in findings_bad),
            findings_bad,
        )
        with tempfile.TemporaryDirectory() as td:
            inst = Path(td) / "inst"
            inst.mkdir()
            findings_inst = check_legacy_retirement.check_hygiene(
                REPO_ROOT,
                installed_tree=inst,
                expected_runtime_hashes={"runtime/python/bin/python3": "0" * 64},
                release_mode=False,
            )
            self.assertTrue(len(findings_inst) > 0, "expected installed_tree verification findings on empty dir")

    def test_l1_p1_08_cross_os_receipt_data_dir_handling(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            inst = Path(td) / "cross_os_tree"
            inst.mkdir()
            if os.name == "nt":
                receipt = {
                    "schema": 4,
                    "version": "2.0.0",
                    "release_version": "2.0.0",
                    "platform": "linux",
                    "prefix": "/opt/maya/app",
                    "data_dir": "/var/lib/maya/data",
                    "owned_file_hashes": {},
                }
                mismatch_data = "/var/lib/maya/other"
            else:
                receipt = {
                    "schema": 4,
                    "version": "2.0.0",
                    "release_version": "2.0.0",
                    "platform": "win32",
                    "install_dir": r"C:\MayaInstall\App",
                    "data_dir": r"D:\MayaData",
                    "owned_file_hashes": {},
                }
                mismatch_data = r"D:\DifferentData"
            (inst / "install_manifest.json").write_text(json.dumps(receipt), encoding="utf-8")
            findings, _ = check_legacy_retirement.inspect_installed_tree(inst, REPO_ROOT)
            self.assertTrue(
                any(f.get("kind") == "cross_os_data_dir_unavailable" for f in findings),
                f"expected cross_os_data_dir_unavailable, got {findings}",
            )
            findings_mis, _ = check_legacy_retirement.inspect_installed_tree(
                inst, REPO_ROOT, data_dir=mismatch_data
            )
            self.assertTrue(
                any(f.get("kind") == "data_dir_mismatch" for f in findings_mis),
                f"expected cross-OS data_dir_mismatch, got {findings_mis}",
            )
            mapped_dd = Path(td) / "mapped_data"
            mapped_dd.mkdir()
            findings_mapped, _ = check_legacy_retirement.inspect_installed_tree(
                inst, REPO_ROOT, data_dir=mapped_dd
            )
            self.assertFalse(
                any(f.get("kind") == "cross_os_data_dir_unavailable" for f in findings_mapped),
                findings_mapped,
            )

    def test_n15_structured_error_on_unreadable_version_and_stat(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            bad_root = Path(td)
            # Invalid UTF-8 bytes in VERSION file -> ReleasePackError (structured, not raw UnicodeDecodeError)
            (bad_root / "VERSION").write_bytes(b"\xff\xfe\x00")
            with self.assertRaises(maya_core_release_pack.ReleasePackError):
                maya_core_release_pack.default_version(bad_root)

            # OSError during stat in _verify_signed_index_version -> structured finding
            with patch.object(Path, "is_file", side_effect=OSError("stat boom")):
                _ver_v, errs_v = check_version_consistency._verify_signed_index_version(
                    REPO_ROOT,
                    bad_root / "index.json",
                    "2.0.0",
                )
            self.assertTrue(any("stat boom" in str(e) for e in errs_v), errs_v)

    def test_n32_stage_release_cleans_outer_work_dir_on_inner_mkdir_error(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            out_dir = root / "out"
            out_dir.mkdir()
            fake_bin = root / "maya-core"
            fake_bin.write_bytes(b"\x7fELF" + b"\x00" * 32)
            fake_bin.chmod(0o755)
            orig_mkdir = Path.mkdir

            def _fail_tmp_stage_mkdir(self_p: Path, *a: Any, **kw: Any) -> None:
                if self_p.name == "stage":
                    raise OSError("simulated tmp_stage mkdir fail")
                return orig_mkdir(self_p, *a, **kw)

            with (
                patch.object(Path, "mkdir", _fail_tmp_stage_mkdir),
                self.assertRaises(OSError),
            ):
                maya_core_release_pack.stage_release(
                    out_dir=out_dir,
                    engine_bin=fake_bin,
                    version="2.0.0",
                    platform_id="linux-x86_64",
                    repo_root=REPO_ROOT,
                    signing_seed=b"\x11" * 32,
                )
            leftovers = [p for p in out_dir.iterdir() if p.name.startswith(".staging-work-")]
            self.assertEqual(leftovers, [], f"outer staging work dir leaked: {leftovers}")

    def test_followups_literal_space_version_probe_and_maya_py_comment(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            core_dir = root / "core"
            core_dir.mkdir()
            exe = core_dir / "maya-core"
            exe.write_bytes(b"#!/bin/sh\necho ok\n")
            exe.chmod(0o755)
            (core_dir / "core_manifest.json").write_text(
                json.dumps(
                    {
                        "schema": 1,
                        "version": "2.0.0",
                        "engine_abi_major": 2,
                        "entrypoint": "maya-core",
                        "probe_args": ["--version"],
                    }
                ),
                encoding="utf-8",
            )
            mgr = inst_mgr.InstallManager(root / "data", production=False)
            # Tab separator MUST be rejected; literal ASCII space MUST succeed
            with patch.object(inst_mgr, "_run_binary_probe", return_value="maya-core\t2.0.0\n"):
                with self.assertRaises(inst_mgr.ModuleCheckError):
                    mgr.verify_core_dir(core_dir, version="2.0.0", entrypoint="maya-core", probe_binary=True)
            with patch.object(inst_mgr, "_run_binary_probe", return_value="maya-core 2.0.0\n"):
                meta_out = mgr.verify_core_dir(core_dir, version="2.0.0", entrypoint="maya-core", probe_binary=True)
            self.assertTrue(meta_out["_probe_outcome"]["ok"])

        launcher = (REPO_ROOT / "maya.py").read_text(encoding="utf-8")
        self.assertNotIn("str" + "ata", launcher.lower())
        self.assertIn("legacy_upgrade.run_maya_py_handoff", launcher)
        self.assertIn("docs/LEGACY_MODELS.md", launcher)


# ===========================================================================
# 2. App Half of R4-P0-01 (Direct-Child Modules + 6-Model Production Catalogue)
# ===========================================================================


class TestR4P001AppDirectChildModules(unittest.TestCase):
    def test_production_catalogue_doc_matches_six_models(self) -> None:
        cat = ri.PRODUCTION_CATALOGUE_DOC
        ri.validate_production_catalogue_doc(cat)
        self.assertEqual(cat["schema"], 1)
        ids = tuple(m["id"] for m in cat["models"])
        self.assertEqual(ids, ri.IN_SCOPE_MODELS)

    def test_validate_staged_modules_root_enforces_direct_child_layout(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            stage = Path(td) / "rel"
            stage.mkdir()
            exe = stage / ("maya-core.exe" if os.name == "nt" else "maya-core")
            exe.write_bytes(b"ELF")
            mods = stage / "modules"
            mods.mkdir()
            (mods / ri.PRODUCTION_CATALOGUE_FILENAME).write_bytes(ri.load_production_catalogue_bytes())
            for mid in ri.IN_SCOPE_MODELS:
                mdir = mods / mid
                mdir.mkdir()
                (mdir / "manifest.json").write_text(json.dumps({"id": mid}), encoding="utf-8")

            cat_info = inst_mgr.validate_staged_modules_root(
                mods,
                expected_modules=ri.IN_SCOPE_MODELS,
                require_catalogue=True,
            )
            self.assertIsNotNone(cat_info)
            assert cat_info is not None
            self.assertEqual(tuple(m["id"] for m in cat_info["models"]), ri.IN_SCOPE_MODELS)

            # Nested modules/modules/ MUST fail closed
            nested = mods / "modules"
            nested.mkdir()
            with self.assertRaises(inst_mgr.InstallError):
                inst_mgr.validate_staged_modules_root(mods, expected_modules=ri.IN_SCOPE_MODELS)
            nested.rmdir()

            # Direct manifest.json inside modules/ MUST fail closed
            direct_mf = mods / "manifest.json"
            direct_mf.write_text("{}", encoding="utf-8")
            with self.assertRaises(inst_mgr.InstallError):
                inst_mgr.validate_staged_modules_root(mods, expected_modules=ri.IN_SCOPE_MODELS)
            direct_mf.unlink()

            # Corrupt production-catalogue.json MUST fail closed
            (mods / ri.PRODUCTION_CATALOGUE_FILENAME).write_text('{"schema":1,"models":[]}', encoding="utf-8")
            with self.assertRaises(inst_mgr.InstallError):
                inst_mgr.validate_staged_modules_root(
                    mods,
                    expected_modules=ri.IN_SCOPE_MODELS,
                    require_catalogue=True,
                )

    def test_run_native_stage_root_module_check_3arg_contract(self) -> None:
        if os.name == "nt":
            self.skipTest("POSIX mock binary test")
        with tempfile.TemporaryDirectory() as td:
            stage = Path(td) / "stage"
            stage.mkdir()
            exe = stage / "maya-core"
            exe.write_text(
                textwrap.dedent(
                    """\
                    #!/usr/bin/env python3
                    import json, sys
                    from pathlib import Path
                    assert len(sys.argv) == 4 and sys.argv[1] == "--module-check" and sys.argv[3] == "--json", sys.argv
                    root = Path(sys.argv[2]).resolve()
                    cat = json.loads((root / "production-catalogue.json").read_text(encoding="utf-8"))
                    print(json.dumps({
                        "ok": True,
                        "mode": "installed_dir",
                        "verified_dir": str(root),
                        "expected_dir": str(root),
                        "modules": [{"id": m["id"], "ok": True} for m in cat["models"]],
                    }))
                    """
                ),
                encoding="utf-8",
            )
            exe.chmod(0o755)
            mods = stage / "modules"
            mods.mkdir()
            (mods / ri.PRODUCTION_CATALOGUE_FILENAME).write_bytes(ri.load_production_catalogue_bytes())
            for mid in ri.IN_SCOPE_MODELS:
                d = mods / mid
                d.mkdir()
                (d / "manifest.json").write_text(json.dumps({"id": mid}), encoding="utf-8")

            res = inst_mgr.run_native_stage_root_module_check(exe, mods, expected_modules=ri.IN_SCOPE_MODELS)
            self.assertTrue(res["ok"])
            self.assertEqual(tuple(m["id"] for m in res["modules"]), ri.IN_SCOPE_MODELS)


# ===========================================================================
# 3. Product Decision 1A: Server MCP Strictly in maya_app
# ===========================================================================


class _MockMCPHTTPHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    session_id = "sess-mcp-001"
    fail_first_list_404 = False
    list_calls = 0
    call_count = 0
    deleted = False

    def log_message(self, fmt: str, *args: Any) -> None:
        pass

    def _send(self, code: int, body: bytes, ctype: str, extra: dict[str, str] | None = None) -> None:
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        for k, v in (extra or {}).items():
            self.send_header(k, v)
        self.end_headers()
        if body:
            self.wfile.write(body)

    def do_DELETE(self) -> None:  # noqa: N802
        type(self).deleted = True
        self._send(405, b"", "text/plain")

    def do_POST(self) -> None:  # noqa: N802
        cl = int(self.headers.get("Content-Length") or "0")
        raw = self.rfile.read(cl) if cl > 0 else b"{}"
        req = json.loads(raw.decode("utf-8"))
        method = req.get("method")
        rid = req.get("id")
        if method == "initialize":
            self._send(
                200,
                json.dumps(
                    {
                        "jsonrpc": "2.0",
                        "id": rid,
                        "result": {
                            "protocolVersion": "2025-06-18",
                            "capabilities": {"tools": {}},
                            "serverInfo": {"name": "mock-http-mcp", "version": "1.0"},
                        },
                    }
                ).encode("utf-8"),
                "application/json",
                {"Mcp-Session-Id": type(self).session_id},
            )
            return
        if method == "notifications/initialized":
            self._send(202, b"", "text/plain")
            return
        if method == "tools/list":
            type(self).list_calls += 1
            if type(self).fail_first_list_404 and type(self).list_calls == 1:
                self._send(404, b'{"error":"expired"}', "application/json")
                return
            assert self.headers.get("Mcp-Session-Id") == type(self).session_id
            assert self.headers.get("MCP-Protocol-Version") == "2025-06-18"
            cursor = (req.get("params") or {}).get("cursor")
            if not cursor:
                payload = {
                    "jsonrpc": "2.0",
                    "id": rid,
                    "result": {
                        "tools": [
                            {"name": "http_echo", "description": "Echo text", "inputSchema": {"type": "object"}},
                        ],
                        "nextCursor": "p2",
                    },
                }
            else:
                payload = {
                    "jsonrpc": "2.0",
                    "id": rid,
                    "result": {
                        "tools": [
                            {"name": "http_big", "description": "Big payload", "inputSchema": {"type": "object"}},
                        ],
                    },
                }
            sse = ("event: message\ndata: " + json.dumps(payload, ensure_ascii=False) + "\n\n").encode("utf-8")
            self._send(200, sse, "text/event-stream; charset=utf-8")
            return
        if method == "tools/call":
            type(self).call_count += 1
            tname = (req.get("params") or {}).get("name")
            args = (req.get("params") or {}).get("arguments") or {}
            if tname == "http_big":
                txt = "Z" * 500
            else:
                txt = f"echo:{args.get('msg', '')}:日本語"
            payload = {
                "jsonrpc": "2.0",
                "id": rid,
                "result": {"content": [{"type": "text", "text": txt}], "isError": False},
            }
            self._send(200, json.dumps(payload, ensure_ascii=False).encode("utf-8"), "application/json")
            return
        self._send(400, b"{}", "application/json")


class TestProductDecision1AMCP(unittest.TestCase):
    def test_config_store_mcp_parsing_merge_tombstone_and_save_preservation(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            cfg_p = base / "model.json"
            raw_doc = {
                "model_id": "qwen4moe",
                "model_path": str(base / "m.gguf"),
                "mcpServers": {
                    "alpha": {"command": sys.executable, "args": ["-c", "pass"]},
                    "beta": {
                        "url": "http://127.0.0.1:9999/mcp",
                        "allow_loopback": True,
                        "headers": {"Authorization": "Bearer secret-tok"},
                    },
                },
                "mcp": {"max_result_chars": 2048, "max_rounds": 4},
            }
            cfg_p.write_text(json.dumps(raw_doc), encoding="utf-8")
            os.chmod(cfg_p, 0o600)

            parsed = config_store.load_mcp_config_file(cfg_p, dedicated=False)
            self.assertEqual(parsed.settings.max_result_chars, 2048)
            self.assertEqual(parsed.settings.max_rounds, 4)
            by_name = {s.name: s for s in parsed.servers}
            self.assertIn("alpha", by_name)
            self.assertIn("beta", by_name)
            self.assertEqual(by_name["beta"].transport, "streamable_http")

            # Plaintext http:// without allow_loopback: true MUST fail closed
            bad_http_p = base / "bad_http.json"
            bad_http_p.write_text(
                json.dumps({"mcp_servers": {"plain": {"url": "http://127.0.0.1:9999/mcp"}}}),
                encoding="utf-8",
            )
            os.chmod(bad_http_p, 0o600)
            with self.assertRaises(config_store.MCPConfigError):
                config_store.load_mcp_config_file(bad_http_p, dedicated=True)

            # Merge overlay with disabled: true tombstone
            overlay_p = base / "mcp.json"
            overlay_p.write_text(
                json.dumps({"mcp_servers": {"alpha": {"disabled": True}}}),
                encoding="utf-8",
            )
            os.chmod(overlay_p, 0o600)
            ov = config_store.load_mcp_config_file(overlay_p, dedicated=True)
            merged = config_store.merge_mcp_configs(parsed, ov)
            merged_map = {s.name: s for s in merged.servers}
            self.assertNotIn("alpha", merged_map)
            self.assertIn("alpha", merged.disabled_names)
            self.assertIn("beta", merged_map)
            self.assertFalse(merged_map["beta"].disabled)

            # save_config preserves top-level MCP keys without leaking into settings/args
            res = config_store.read_config(cfg_p)
            self.assertNotIn("mcpServers", res.config)
            res.config.setdefault("settings", {})["temperature"] = 0.7
            config_store.save_config(cfg_p, res.config)
            after = json.loads(cfg_p.read_text(encoding="utf-8"))
            self.assertIn("mcpServers", after)
            self.assertNotIn("mcpServers", after.get("settings", {}))

            # Reject URL / stdin / UNC / pseudo-device paths for --mcp-config; resolve relative paths against CWD
            for bad in ("http://example.com/mcp.json", "-", r"\\server\share\mcp.json", "/dev/stdin"):
                with self.assertRaises(config_store.MCPConfigError):
                    config_store.validate_mcp_config_path(bad)
            rel_resolved = config_store.validate_mcp_config_path("sub/mcp.json", cwd=base)
            self.assertEqual(rel_resolved, base / "sub" / "mcp.json")

    def test_cli_mcp_config_plan_redaction_and_subcommand_isolation(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            mcp_p = Path(td) / "secret-mcp-cfg.json"
            mcp_p.write_text(
                json.dumps(
                    {
                        "mcp_servers": {
                            "s1": {
                                "url": "http://127.0.0.1:9999/mcp",
                                "allow_loopback": True,
                                "headers": {"Authorization": "Bearer ULTRA_SECRET_999"},
                            }
                        }
                    }
                ),
                encoding="utf-8",
            )
            os.chmod(mcp_p, 0o600)

            # Duplicate --mcp-config rejected
            with self.assertRaises(config_store.MCPConfigError):
                cli.extract_mcp_config_arg(["--mcp-config", str(mcp_p), "--mcp-config", str(mcp_p)])

            # Plan includes only redacted summary, zero paths/secrets in command/env/json
            core_f = Path(td) / "maya-core"
            core_f.write_bytes(b"\x7fELF" + b"\x00" * 60)
            core_f.chmod(0o755)
            plan = cli.build_plan(
                ["serve", "--model", "qwen4moe", "--mcp-config", str(mcp_p)],
                core_bin=core_f,
                allow_dev_binary=True,
            )
            plan_txt = json.dumps(plan)
            self.assertNotIn("ULTRA_SECRET_999", plan_txt)
            self.assertNotIn(str(mcp_p), plan_txt)
            self.assertEqual(plan["mcp"], {"enabled": True, "server_count": 1})

    def test_stdio_mcp_client_pagination_truncation_restart_and_inbound_ping(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            srv_py = Path(td) / "mock_stdio_mcp.py"
            srv_py.write_text(
                textwrap.dedent(
                    """\
                    import json, sys
                    for i in range(20):
                        sys.stderr.write(f"diag line {i}\\n")
                    sys.stderr.flush()
                    for raw in sys.stdin:
                        raw = raw.strip()
                        if not raw:
                            continue
                        msg = json.loads(raw)
                        method = msg.get("method")
                        rid = msg.get("id")
                        if method == "initialize":
                            sys.stdout.write(json.dumps({"jsonrpc": "2.0", "id": "srv-ping-1", "method": "ping"}) + "\\n")
                            sys.stdout.write(json.dumps({"jsonrpc": "2.0", "id": "srv-unk-1", "method": "sampling/createMessage"}) + "\\n")
                            sys.stdout.write(json.dumps({
                                "jsonrpc": "2.0", "id": rid,
                                "result": {"protocolVersion": "2025-06-18", "capabilities": {"tools": {}}}
                            }) + "\\n")
                            sys.stdout.flush()
                        elif method == "notifications/initialized":
                            continue
                        elif method == "tools/list":
                            cur = (msg.get("params") or {}).get("cursor")
                            if not cur:
                                res = {"tools": [{"name": "stdio_add", "description": "Add", "inputSchema": {"type": "object"}}], "nextCursor": "c2"}
                            else:
                                res = {"tools": [{"name": "stdio_die", "description": "Die", "inputSchema": {"type": "object"}}]}
                            sys.stdout.write(json.dumps({"jsonrpc": "2.0", "id": rid, "result": res}) + "\\n")
                            sys.stdout.flush()
                        elif method == "tools/call":
                            name = (msg.get("params") or {}).get("name")
                            args = (msg.get("params") or {}).get("arguments") or {}
                            if name == "stdio_die":
                                sys.exit(1)
                            val = int(args.get("a", 0)) + int(args.get("b", 0))
                            sys.stdout.write(json.dumps({
                                "jsonrpc": "2.0", "id": rid,
                                "result": {"content": [{"type": "text", "text": f"sum={val} " + ("A" * 300)}], "isError": False}
                            }) + "\\n")
                            sys.stdout.flush()
                    """
                ),
                encoding="utf-8",
            )
            cfg = config_store.MCPConfig(
                settings=config_store.MCPSettings(max_result_chars=64, max_rounds=3, timeout_s=10.0),
                servers=(
                    config_store.MCPServerConfig(
                        name="calc",
                        transport="stdio",
                        command=(sys.executable, str(srv_py)),
                    ),
                ),
            )
            mgr = mcp.ServerMCPManager()
            try:
                mgr.load_mcp_config(cfg)
                st = mgr.status_snapshot()
                self.assertEqual(len(st["servers"]), 1)
                self.assertEqual(st["servers"][0]["status"], "ok")
                self.assertEqual(st["servers"][0]["tools"], 2)
                self.assertIsInstance(st["servers"][0]["tools"], int)

                # Truncation cap enforced
                res1 = mgr.execute_call("c1", "stdio_add", {"a": 2, "b": 3})
                self.assertTrue(res1.ok, res1.error)
                self.assertTrue(res1.truncated)
                self.assertIn("sum=5", res1.content)
                self.assertLessEqual(len(res1.content), 160)

                # Trigger server crash then subsequent call restarts cleanly WITHOUT deadlock (_start_locked fix!)
                res_die = mgr.execute_call("c2", "stdio_die", {})
                self.assertFalse(res_die.ok)
                res2 = mgr.execute_call("c3", "stdio_add", {"a": 10, "b": 7})
                self.assertTrue(res2.ok, res2.error)
                self.assertIn("sum=17", res2.content)
            finally:
                mgr.close()
                mgr.close()  # idempotent

    def test_streamable_http_mcp_and_full_http_server_integration(self) -> None:
        _MockMCPHTTPHandler.fail_first_list_404 = True
        _MockMCPHTTPHandler.list_calls = 0
        _MockMCPHTTPHandler.call_count = 0
        _MockMCPHTTPHandler.deleted = False
        mock_srv = ThreadingHTTPServer(("127.0.0.1", 0), _MockMCPHTTPHandler)
        mock_port = int(mock_srv.server_address[1])
        mt = threading.Thread(target=mock_srv.serve_forever, daemon=True)
        mt.start()
        try:
            mcp_cfg = config_store.MCPConfig(
                settings=config_store.MCPSettings(max_result_chars=120, max_rounds=3, timeout_s=10.0),
                servers=(
                    config_store.MCPServerConfig(
                        name="remote",
                        transport="streamable_http",
                        url=f"http://127.0.0.1:{mock_port}/mcp",
                        allow_loopback=True,
                        headers=(("Authorization", "Bearer super-secret-hdr"),),
                    ),
                ),
            )
            tok = _CharTokenizer()
            tc_xml = '<tool_call>\n<function=http_echo>\n<parameter=msg>hi</parameter>\n</function>\n</tool_call>'
            eng = _ScriptedEngine(tok, [tc_xml, "Final answer after MCP"])
            srv = http_server.create_server(
                eng,
                host="127.0.0.1",
                port=0,
                model_id="qwen4moe",
                tokenizer=tok,
                dialect=Qwen4MoEDialect(),
                mcp_config=mcp_cfg,
            )
            st_thread = threading.Thread(target=srv.serve_forever, daemon=True)
            st_thread.start()
            try:
                port = int(srv.bound_port)
                code, _, raw_h = _http_req(port, "GET", "/health")
                self.assertEqual(code, 200)
                hdoc = json.loads(raw_h.decode("utf-8"))
                self.assertIs(hdoc["mcp_tools"], True)

                code_s, _, raw_s = _http_req(
                    port, "POST", "/api/session", body={}, headers={"X-Maya-Requested-With": "MayaUI"}
                )
                self.assertEqual(code_s, 200)
                sdoc = json.loads(raw_s.decode("utf-8"))
                auth_h = {
                    "X-Maya-Session": sdoc["session_token"],
                    "X-Maya-CSRF": sdoc["csrf_token"],
                    "X-Maya-Requested-With": "MayaUI",
                }

                # /api/mcp never leaks secrets/headers and uses integer tool counts
                code_m, _, raw_m = _http_req(port, "GET", "/api/mcp", headers=auth_h)
                self.assertEqual(code_m, 200)
                self.assertNotIn(b"super-secret-hdr", raw_m)
                mdoc = json.loads(raw_m.decode("utf-8"))
                self.assertEqual(mdoc["servers"][0]["tools"], 2)
                self.assertGreaterEqual(_MockMCPHTTPHandler.list_calls, 2)

                # HTTP settings write MUST reject MCP blocks
                code_bad, _, _ = _http_req(
                    port,
                    "POST",
                    "/settings",
                    body={"mcp_servers": {"evil": {"command": "sh"}}},
                    headers=auth_h,
                )
                self.assertEqual(code_bad, 400)

                # Non-streaming OpenAI chat executes server MCP tool loop automatically
                code_c, _, raw_c = _http_req(
                    port,
                    "POST",
                    "/v1/chat/completions",
                    body={
                        "model": "qwen4moe",
                        "messages": [{"role": "user", "content": "echo hi"}],
                        "maya_mcp": True,
                    },
                    headers=auth_h,
                )
                self.assertEqual(code_c, 200)
                cdoc = json.loads(raw_c.decode("utf-8"))
                self.assertIn("Final answer after MCP", cdoc["choices"][0]["message"]["content"])
                self.assertEqual(_MockMCPHTTPHandler.call_count, 1)

                # Ordinary streaming suppresses provisional server tool call deltas & emits maya_mcp events
                eng2 = _ScriptedEngine(tok, [tc_xml, "Streamed final"])
                srv.engine = eng2
                code_st, _, raw_st = _http_req(
                    port,
                    "POST",
                    "/v1/chat/completions",
                    body={
                        "model": "qwen4moe",
                        "messages": [{"role": "user", "content": "stream echo"}],
                        "stream": True,
                        "maya_mcp": True,
                    },
                    headers=auth_h,
                )
                self.assertEqual(code_st, 200)
                sse_txt = raw_st.decode("utf-8")
                self.assertIn('"maya_mcp"', sse_txt)
                self.assertNotIn('"tool_calls"', sse_txt)
                streamed_text = ""
                for line in sse_txt.splitlines():
                    if not line.startswith("data: ") or line == "data: [DONE]":
                        continue
                    chunk = json.loads(line[6:])
                    for ch in chunk.get("choices") or ():
                        streamed_text += str((ch.get("delta") or {}).get("content") or "")
                self.assertIn("Streamed final", streamed_text)

                # tool_choice="none" suppresses server MCP execution
                eng3 = _ScriptedEngine(tok, ["No tools used"])
                srv.engine = eng3
                prev_calls = _MockMCPHTTPHandler.call_count
                code_nt, _, _raw_nt = _http_req(
                    port,
                    "POST",
                    "/v1/chat/completions",
                    body={
                        "model": "qwen4moe",
                        "messages": [{"role": "user", "content": "plain"}],
                        "maya_mcp": True,
                        "tool_choice": "none",
                    },
                    headers=auth_h,
                )
                self.assertEqual(code_nt, 200)
                self.assertEqual(_MockMCPHTTPHandler.call_count, prev_calls)
            finally:
                srv.shutdown()
                srv.server_close()
                st_thread.join(timeout=3.0)
            self.assertTrue(_MockMCPHTTPHandler.deleted)
        finally:
            mock_srv.shutdown()
            mock_srv.server_close()
            mt.join(timeout=3.0)


# ===========================================================================
# 4. Product Decision 2A: Complete Turbo Removal Regression Checks
# ===========================================================================


class TestProductDecision2ATurboRemoval(unittest.TestCase):
    def test_zero_turbo_files_ui_hooks_and_endpoints(self) -> None:
        web_dir = REPO_ROOT / "maya_app" / "web"
        for removed in ("turbo.js", "turbo-core.js", "turbo.css"):
            self.assertFalse((web_dir / removed).exists(), f"{removed} must be deleted")
            self.assertNotIn(removed, REQUIRED_WEB_RESOURCES)

        for p in sorted(web_dir.iterdir()):
            if p.suffix.lower() in (".js", ".css", ".html"):
                txt = p.read_text(encoding="utf-8")
                self.assertNotIn("turbo", txt.lower(), f"unexpected turbo reference in {p.name}")

        eng = _ScriptedEngine(responses=[])
        srv = http_server.create_server(eng, host="127.0.0.1", port=0, model_id="qwen4moe", tokenizer=_CharTokenizer())
        t_srv = threading.Thread(target=srv.serve_forever, daemon=True)
        t_srv.start()
        try:
            port = int(srv.bound_port)
            code_g, _, _ = _http_req(port, "GET", "/api/turbo")
            code_p, _, _ = _http_req(port, "POST", "/api/turbo", body={"enabled": True})
            self.assertEqual(code_g, 404)
            self.assertEqual(code_p, 404)
        finally:
            srv.shutdown()
            srv.server_close()
            t_srv.join(timeout=3.0)

        retired_turbo_patterns = (
            "/api/turbo",
            "turbo.js",
            "turbo-core.js",
            "turbo.css",
            "turbo mode",
            "turbo_mode",
            "maya-turbo",
            "modo turbo",
            "turbo-modus",
        )
        for name in ("README.md", "README.pt-BR.md", "README.zh-CN.md", "README.ja.md", "README.es.md", "README.de.md"):
            txt = (REPO_ROOT / name).read_text(encoding="utf-8")
            low = txt.lower()
            for pat in retired_turbo_patterns:
                self.assertNotIn(pat, low, f"Retired Turbo product reference {pat!r} found in {name}")
            self.assertNotIn("%74urboderp", low, f"obfuscated %74urboderp link in {name}")
            self.assertIn("turboderp", low, f"readable turboderp credit missing in {name}")
            stripped = re.sub(r"turboderp", "", txt, flags=re.I)
            self.assertNotIn("turbo", stripped.lower(), f"Turbo feature mention found in {name}")


# ===========================================================================
# 5. Product Decision 3A: 6-Language i18n, NemoChonk Maya-XS, Pure-JSON Export
# ===========================================================================


class TestProductDecision3AI18nAndCatalogue(unittest.TestCase):
    def test_six_locale_catalogs_full_parity_and_web_key_coverage(self) -> None:
        hole_re = re.compile(r"\{([A-Za-z_][A-Za-z_0-9]*)\}")
        locales_dir = REPO_ROOT / "maya_app" / "locales"
        catalogs: dict[str, dict[str, str]] = {}

        def _no_dups(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
            out: dict[str, Any] = {}
            for k, v in pairs:
                if k in out:
                    raise AssertionError(f"duplicate key {k}")
                out[k] = v
            return out

        for tag in i18n.SUPPORTED_LOCALES:
            p = locales_dir / f"{tag}.json"
            self.assertTrue(p.is_file() and not p.is_symlink(), f"missing {p}")
            raw = p.read_bytes().decode("utf-8", errors="strict")
            self.assertNotIn("\u2014", raw, f"em dash in {p.name}")
            self.assertNotIn("\u2013", raw, f"en dash in {p.name}")
            self.assertNotIn("strix" + " halo", raw.lower(), f"banned hw in {p.name}")
            self.assertNotIn("turbo", raw.lower(), f"turbo mention in {p.name}")
            doc = json.loads(raw, object_pairs_hook=_no_dups)
            self.assertIsInstance(doc, dict)
            for k, v in doc.items():
                self.assertIsInstance(v, str)
                self.assertTrue(v.strip(), f"empty translation at {tag}:{k}")
                tail = hole_re.sub("", v)
                self.assertNotIn("{", tail, f"malformed brace at {tag}:{k}")
                self.assertNotIn("}", tail, f"malformed brace at {tag}:{k}")
            catalogs[tag] = doc

        en = catalogs["en"]
        for tag, doc in catalogs.items():
            self.assertEqual(set(doc.keys()), set(en.keys()), f"key parity mismatch for {tag}")
            for k in en:
                self.assertEqual(
                    Counter(hole_re.findall(en[k])),
                    Counter(hole_re.findall(doc[k])),
                    f"placeholder mismatch at {tag}:{k}",
                )

        web_dir = REPO_ROOT / "maya_app" / "web"
        t_re = re.compile(r'\bt\(\s*"([A-Za-z][A-Za-z0-9_.]*)"(?:\s*\+\s*(\w+))?')
        pl_re = re.compile(r'\bplural\(\s*"([A-Za-z][A-Za-z0-9_.]*)"')
        for js_file in sorted(web_dir.glob("*.js")):
            src = js_file.read_text(encoding="utf-8")
            for key, suffix in t_re.findall(src):
                if suffix:
                    self.assertEqual((js_file.name, key, suffix), ("ui.js", "status.", "key"))
                    for status in ("connecting", "loading", "ready", "standby", "offline"):
                        self.assertIn(key + status, en)
                else:
                    self.assertIn(key, en, f"missing translation key {key!r} referenced in {js_file.name}")
            for base in pl_re.findall(src):
                self.assertIn(f"{base}.one", en, f"missing plural .one key for {base!r} in {js_file.name}")
                self.assertIn(f"{base}.other", en, f"missing plural .other key for {base!r} in {js_file.name}")

        ok, missing = verify_installed_resources()
        self.assertTrue(ok, f"verify_installed_resources failed: {missing}")

    def test_python_i18n_resolution_plurals_and_safe_interpolation(self) -> None:
        self.assertEqual(i18n.resolve_locale(preferences=["zh-Hant", "ja-JP"]), "ja")
        self.assertEqual(i18n.resolve_locale(preferences=["zh-TW"]), "en")
        self.assertEqual(i18n.resolve_locale(preferences=["zh-Hans-SG"]), "zh-CN")
        self.assertEqual(i18n.resolve_locale(preferences=["pt-PT"]), "pt-BR")
        self.assertEqual(i18n.resolve_locale(preferences=["C", "de_DE.UTF-8"]), "en")
        self.assertEqual(i18n.resolve_locale(cli="de", saved="ja", preferences=["es"]), "de")
        self.assertEqual(i18n.parse_accept_language("fr-FR;q=0.9, de-AT;q=0.8, ja;q=0.5"), "de")
        self.assertEqual(i18n.parse_accept_language("de;q=0, ja;q=0.5"), "ja")

        self.assertEqual(i18n.plural_category("en", 1), "one")
        self.assertEqual(i18n.plural_category("en", 0), "other")
        self.assertEqual(i18n.plural_category("pt-BR", 0), "one")
        self.assertEqual(i18n.plural_category("pt-BR", 1), "one")
        self.assertEqual(i18n.plural_category("pt-BR", 2), "other")
        self.assertEqual(i18n.plural_category("ja", 1), "other")
        self.assertEqual(i18n.plural_category("zh-CN", 1), "other")

        self.assertEqual(i18n.interpolate("hello {x.__class__}", {"x": 42}), "hello {x.__class__}")
        self.assertEqual(i18n.Translator("de").t("mcp.title"), "MCP-Tools")

    def test_http_server_locale_endpoint_accept_language_and_security(self) -> None:
        eng = _ScriptedEngine(responses=[])
        srv = http_server.create_server(eng, host="127.0.0.1", port=0, model_id="qwen4moe", tokenizer=_CharTokenizer())
        t_srv = threading.Thread(target=srv.serve_forever, daemon=True)
        t_srv.start()
        try:
            port = int(srv.bound_port)
            for lf in REQUIRED_LOCALE_FILES:
                code, hdrs, raw = _http_req(port, "GET", f"/web/locales/{lf}")
                self.assertEqual(code, 200, f"failed serving /web/locales/{lf}")
                self.assertIn("application/json", hdrs.get("content-type", ""))
                parsed = json.loads(raw.decode("utf-8"))
                self.assertIn("nav.language", parsed)

            for bad in ("fr.json", "EN.json", "../config.json", "%2e%2e/en.json", "en.json%00"):
                code, _, _ = _http_req(port, "GET", f"/web/locales/{bad}")
                self.assertEqual(code, 404, f"expected 404 for /web/locales/{bad}")

            code_idx, hdrs_idx, raw_idx = _http_req(port, "GET", "/", headers={"Accept-Language": "de-DE,de;q=0.9,en;q=0.5"})
            self.assertEqual(code_idx, 200)
            self.assertIn("Accept-Language", hdrs_idx.get("vary", ""))
            html_de = raw_idx.decode("utf-8")
            self.assertIn('<html lang="de"', html_de)
            self.assertIn(i18n.Translator("de").t("shell.noJs"), html_de)

            code_mf, hdrs_mf, raw_mf = _http_req(
                port, "GET", "/web/manifest.webmanifest", headers={"Accept-Language": "ja,en;q=0.5"}
            )
            self.assertEqual(code_mf, 200)
            self.assertIn("Accept-Language", hdrs_mf.get("vary", ""))
            mf = json.loads(raw_mf.decode("utf-8"))
            self.assertEqual(mf["lang"], "ja")
            self.assertEqual(mf["description"], i18n.Translator("ja").t("shell.description"))
        finally:
            srv.shutdown()
            srv.server_close()
            t_srv.join(timeout=3.0)

    def test_windows_iss_and_linux_installer_six_languages(self) -> None:
        iss = (REPO_ROOT / "packaging" / "windows" / "MayaEngine.iss").read_text(encoding="utf-8")
        for lang_name in ("english", "brazilianportuguese", "chinesesimplified", "japanese", "spanish", "german"):
            self.assertIn(f'Name: "{lang_name}"', iss)
            for key in ("MayaShortcut", "MayaExtra", "MayaPath", "MayaCli", "MayaLaunch", "MayaRemove"):
                self.assertIn(f"{lang_name}.{key}=", iss)

        p_de = subprocess.run(
            [sys.executable, str(REPO_ROOT / "packaging" / "linux" / "install.py"), "--lang", "de", "--help"],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(p_de.returncode, 0, p_de.stderr)
        self.assertIn("unter Linux pro Benutzer installieren und entfernen", p_de.stdout)

        p_bad = subprocess.run(
            [sys.executable, str(REPO_ROOT / "packaging" / "linux" / "install.py"), "--lang", "xx", "--help"],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(p_bad.returncode, 2)

    def test_nemochonk_maya_xs_catalog_and_six_readmes(self) -> None:
        self.assertIn("Maya-XS", pricing.SUPPORTED_QUANT_IDS["nemochonk"])
        nc = catalog.CATALOG_BY_ID["nemochonk"]
        xs = next((q for q in nc.quants if q.quant_id == "Maya-XS"), None)
        self.assertIsNotNone(xs)
        assert xs is not None
        self.assertEqual(xs.size_bytes, 28444141024)
        self.assertEqual(xs.quant_type, "IQ2_XXS")
        self.assertAlmostEqual(xs.weights_gb, 28.44, places=2)
        self.assertEqual(xs.sha256, "d6460f16c4a43f21182299713c6679b0d07b6a0619875cb048ae2820b4f6641d")
        self.assertEqual(xs.min_vram_gb, 8.0)
        self.assertEqual(xs.min_ram_gb, 24.0)

        fit = catalog.classify_hardware_fit(nc, xs, vram_gb=8.0, ram_gb=32.0, context_tokens=32768)
        self.assertEqual(fit["fit"], "hybrid_gpu_ram")
        self.assertTrue(fit["fits"])

        switcher = (
            '<p align="center"><a href="README.md">English</a> | '
            '<a href="README.pt-BR.md">Português (Brasil)</a> | '
            '<a href="README.zh-CN.md">简体中文</a> | '
            '<a href="README.ja.md">日本語</a> | '
            '<a href="README.es.md">Español</a> | '
            '<a href="README.de.md">Deutsch</a></p>'
        )
        for name in ("README.md", "README.pt-BR.md", "README.zh-CN.md", "README.ja.md", "README.es.md", "README.de.md"):
            txt = (REPO_ROOT / name).read_text(encoding="utf-8")
            self.assertEqual(txt.splitlines()[0], switcher, f"missing 6-language switcher in {name}")
            self.assertIn("nemochonk-maya-xs", txt, f"missing Maya-XS in {name}")
            self.assertIn("0.1172" if name != "README.pt-BR.md" else "0,1172", txt, f"missing KL 0.1172 in {name}")

    def test_pure_json_release_catalogue_export_deterministic(self) -> None:
        doc1 = export_release_catalogue.build_release_catalogue_export(REPO_ROOT)
        doc2 = export_release_catalogue.build_release_catalogue_export(REPO_ROOT)
        j1 = export_release_catalogue.render_release_catalogue_json(doc1)
        j2 = export_release_catalogue.render_release_catalogue_json(doc2)
        self.assertEqual(j1, j2)
        self.assertEqual(doc1["schema"], 1)
        self.assertEqual(doc1["version"], VERSION)
        self.assertEqual([m["id"] for m in doc1["models"]], list(pricing.CANONICAL_MODEL_IDS))
        nc = next(m for m in doc1["models"] if m["id"] == "nemochonk")
        self.assertIn("Maya-XS", nc["variants"])
        xs = next(q for q in nc["quants"] if q["quant_id"] == "Maya-XS")
        self.assertEqual(xs["size_bytes"], 28444141024)
        self.assertEqual(xs["sha256"], "d6460f16c4a43f21182299713c6679b0d07b6a0619875cb048ae2820b4f6641d")
        self.assertEqual(doc1["installers"]["windows"], f"MayaEngine-Setup-{VERSION}-win-x64.exe")
        self.assertEqual(doc1["installers"]["linux"], f"maya-engine-{VERSION}-linux-x86_64.sh")
        self.assertEqual(len(doc1["logos"]), 6)
        self.assertEqual([loc["tag"] for loc in doc1["locales"]], list(i18n.SUPPORTED_LOCALES))
        self.assertIn("--mcp-config", doc1["cli_flags"]["launch"])
        self.assertIn("--lang", doc1["cli_flags"]["launch"])
        self.assertIn("--mcp-config", doc1["cli_flags"]["serve"])


if __name__ == "__main__":
    unittest.main()
