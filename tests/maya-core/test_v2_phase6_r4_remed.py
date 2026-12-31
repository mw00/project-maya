# SPDX-License-Identifier: Apache-2.0
# Spec: docs/maya-core/spec/test-runner.md
"""Regression suite for MayaEngine v2.0.0 Phase 6 Round 4 application remediation.

Covers all 9 non-deferred application closures with realistic non-mocked state where applicable:
  1. P0-3: Qwen4 omitted-final-shard refusal across manager, bootstrap, importer, and launch reuse;
           dedicated localized qwen4_missing_final_shard recovery copy across all 6 locales + app.js;
           strict Hy4 automatic drafter metadata (general.type=drafter + general.architecture=hy_v4_flash_dfly).
  2. P0-2: Full Sec-Fetch-* header prefix check on wildcard network service and local origin checks;
           early exception boundaries for malformed active_release.json ([]), symlinked install lock,
           corrupt library.json, direct launch.main, and maya.py handoff.
  3. P1-1: Persistent blocked_selection.json across ordinary launches (retired, missing weights,
           backend mismatch); first-discovery import exception stops instead of falling through;
           single effective saved CLI argument list with strict companion file existence.
  4. P1-2: Prior plan obligations (config_file, managed_config, library_id, file_identity) preserved
           when source A temporarily fails/vanishes; empty replacement never marked complete;
           failed plan reader preserves recorded active_config; missing recorded active_config never
           falls back to B; docs/LEGACY_MODELS.md aligned.
  5. R4-1: Occupied library_id collision guard across pre-import library.json and current-pass
           reservations (single-weight and two-weight in both orders).
  6. R2-1: Effective-command companion inventory includes argument-only --mtp / --ple / --mmproj
           in shared library.json companion_files and total_bytes in both orders.
  7. R3-1: Explicit missing CLI --mtp B validated independently before fallback mtp_path=A.
  8. P1-12: All explicit --ple and --engram-table occurrences preserved and compared (including
            repeated same-flag conflicts); lone raw Qwen4 --engram-table B canonicalized to --ple B
            after consistency checks while non-Qwen4 stays rejected.
  9. R3-2: Scoped v2_operational_retry.json clearing on verified loaded readiness and verified
           non-dry-run reuse only; empty lazy UI, unrelated presets, dry-run reuse, starter-only
           returns, and newer warnings recorded during live sessions stay preserved; migration
           notice remains independent.
"""

from __future__ import annotations

import http.client
import json
import os
import re
import socket
import struct
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import maya as root_maya  # noqa: E402
from maya_app import cli, config_store, launch, legacy_upgrade, paths as maya_paths, registry, serve  # noqa: E402
from maya_app.install import bootstrap as install_bootstrap, manager as install_mgr  # noqa: E402


def _free_tcp_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _write_gguf(path: Path, kv: Dict[str, Any], *, pad_bytes: int = 32) -> Path:
    """Write a minimal valid GGUF v3 binary with string and uint32 KV metadata."""
    path.parent.mkdir(parents=True, exist_ok=True)
    buf = bytearray()
    buf += b"GGUF"
    buf += struct.pack("<I", 3)
    buf += struct.pack("<Q", 0)
    buf += struct.pack("<Q", len(kv))
    for k, v in kv.items():
        kb = k.encode("utf-8")
        buf += struct.pack("<Q", len(kb)) + kb
        if isinstance(v, int) and not isinstance(v, bool):
            buf += struct.pack("<I", 4)  # GGUF_TYPE_UINT32
            buf += struct.pack("<I", int(v))
        else:
            vb = str(v).encode("utf-8")
            buf += struct.pack("<I", 8)  # GGUF_TYPE_STRING
            buf += struct.pack("<Q", len(vb)) + vb
    buf += b"\x00" * max(0, int(pad_bytes))
    path.write_bytes(bytes(buf))
    return path


def _http_req(
    port: int,
    method: str,
    path: str,
    *,
    headers: Optional[Dict[str, str]] = None,
    body: Optional[Any] = None,
    host: str = "127.0.0.1",
) -> Tuple[int, Dict[str, str], bytes]:
    conn = http.client.HTTPConnection(host, port, timeout=5.0)
    try:
        hdrs = dict(headers or {})
        raw_body: Optional[bytes] = None
        if body is not None:
            raw_body = json.dumps(body).encode("utf-8") if not isinstance(body, (bytes, bytearray)) else bytes(body)
            hdrs.setdefault("Content-Type", "application/json")
        conn.request(method, path, body=raw_body, headers=hdrs)
        resp = conn.getresponse()
        data = resp.read()
        resp_hdrs = {k.lower(): v for k, v in resp.getheaders()}
        return int(resp.status), resp_hdrs, data
    finally:
        conn.close()


class _StubEngine:
    def __init__(self, *, running: bool = True, model_id: str = "qwen4moe") -> None:
        self._running = running
        self.model_id = model_id
        self.closed = False
        self.command: Tuple[str, ...] = ()
        self.info: Dict[str, Any] = {"model": model_id, "running": running}

    @property
    def is_running(self) -> bool:
        return self._running

    def health(self) -> Dict[str, Any]:
        return {"running": self._running, "status": "ok" if self._running else "stopped"}

    def start(self) -> Dict[str, Any]:
        self._running = True
        return {"running": True}

    def stop(self) -> None:
        self._running = False

    def close(self) -> None:
        self._running = False
        self.closed = True


class TestP03Qwen4OptionIAndStrictHy4Metadata(unittest.TestCase):
    """P0-3: Qwen4 omitted-final-shard refusal across all layers + 6-locale parity + strict Hy4 metadata."""

    def test_p03_qwen4_omitted_final_shard_refused_across_manager_bootstrap_importer_launch(self) -> None:
        with tempfile.TemporaryDirectory(prefix="maya-r4-p03-q4-") as td:
            root = Path(td)
            repo = root / "repo"
            repo.mkdir()
            q4_dir = root / "models" / "qwen4-gsq"
            part1 = _write_gguf(
                q4_dir / "Qwen4-35B-A3B-GSQ-RCO-IQ2_S-00001-of-00002.gguf",
                {"general.architecture": "qwen4exp", "general.name": "Qwen4-35B-A3B"},
            )
            ple_file = _write_gguf(
                q4_dir / "engram" / "Qwen4-35B-A3B-engram-IQ4_NL.gguf_file",
                {"general.architecture": "qwen4exp"},
            )
            expected_copy = (
                "MayaEngine 2.0.0 requires every numbered Qwen4 part. "
                "A separate PLE table cannot replace the last part in this release. "
                "Select a complete supported set, or keep using v1.2.48 with these files."
            )

            # 1) install.manager.resolve_model_shard_group refuses omitted shard N even with --ple.
            grp = install_mgr.resolve_model_shard_group(
                part1, allow_hy41_engram=False, allow_qwen4_ple=True, ple_file=ple_file, strict=True
            )
            self.assertIsNotNone(grp)
            self.assertFalse(grp["complete"])
            self.assertFalse(grp["ple_replacement"])

            # 2) install.manager.InstallManager.import_model_dir refuses directory with missing shard 2 of 2
            #    and does NOT confuse the unnumbered PLE table for the primary backbone!
            mgr_data = root / "mgr-data"
            mgr = install_mgr.InstallManager(mgr_data, production=False)
            with self.assertRaises(install_mgr.ModelImportError) as cm_imp:
                mgr.import_model_dir(q4_dir, model_id="qwen4moe", require_complete_shards=True)
            self.assertIn(expected_copy, str(cm_imp.exception))

            # 3) BootstrapRunner._select_shard_group_for_model refuses omitted shard N.
            fake_imported = {
                "id": "qwen4moe",
                "path": str(q4_dir),
                "model_identity": {"canonical_family": "qwen4moe"},
                "gguf_files": [{"path": part1.name, "shard_index": 1, "shard_total": 2}],
            }
            with self.assertRaises(install_mgr.InstallError) as cm_bs:
                install_bootstrap.BootstrapRunner._select_shard_group_for_model(fake_imported, part1)
            self.assertIn(expected_copy, str(cm_bs.exception))

            # 4) Legacy importer refuses BOTH direct file reference AND model_dir reference with dedicated
            #    qwen4_missing_final_shard sub_reason (NEVER generic weights_not_found!) and preserves files untouched!
            cfg_file = repo / "maya-qwen4moe.json"
            raw_cfg_bytes = json.dumps({
                "exe": "build/maya-qwen4moe",
                "backend": "cuda",
                "gpu": [0],
                "args": ["--model", str(part1), "--ple", str(ple_file)],
                "installer": {"family": "qwen4moe"},
            }).encode("utf-8")
            cfg_file.write_bytes(raw_cfg_bytes)
            paths1 = maya_paths.resolve_paths(data_dir=root / "v2-file")
            imp1 = legacy_upgrade.import_legacy_repo(repo, paths1, active_config=cfg_file)
            self.assertEqual(imp1.linked_models, [])
            self.assertTrue(imp1.active_config_failed)
            self.assertEqual(len(imp1.skipped_configs), 1)
            self.assertEqual(imp1.skipped_configs[0]["sub_reason"], "qwen4_missing_final_shard")
            self.assertEqual(imp1.missing_weight_warnings[0]["reason_code"], "unsupported_config")
            self.assertEqual(imp1.missing_weight_warnings[0]["sub_reason"], "qwen4_missing_final_shard")
            self.assertIn(expected_copy, imp1.missing_weight_warnings[0]["message"])
            self.assertEqual(cfg_file.read_bytes(), raw_cfg_bytes)
            self.assertTrue(part1.is_file() and ple_file.is_file())

            # Dir-form reference MUST ALSO yield qwen4_missing_final_shard (NOT pick unnumbered PLE table!)
            repo_dir_case = root / "repo-dir-case"
            repo_dir_case.mkdir()
            cfg_dir_case = repo_dir_case / "maya-qwen4moe.json"
            cfg_dir_case.write_text(
                json.dumps({
                    "exe": "build/maya-qwen4moe",
                    "model_dir": str(q4_dir),
                    "args": ["--ple", str(ple_file)],
                    "installer": {"family": "qwen4moe"},
                }),
                encoding="utf-8",
            )
            paths2 = maya_paths.resolve_paths(data_dir=root / "v2-dir")
            imp2 = legacy_upgrade.import_legacy_repo(repo_dir_case, paths2, active_config=cfg_dir_case)
            self.assertEqual(imp2.linked_models, [])
            self.assertTrue(imp2.active_config_failed)
            self.assertEqual(imp2.missing_weight_warnings[0]["sub_reason"], "qwen4_missing_final_shard")
            self.assertIn(expected_copy, imp2.missing_weight_warnings[0]["message"])

            # 5) launch._reverify_model_shards_on_reuse refuses saved config missing shard 2 even with settings.ple.
            stale_saved = {
                "schema": 1,
                "model_id": "qwen4moe",
                "model_path": str(part1),
                "shards": [str(part1)],
                "shard_group": {"prefix": "Qwen4-35B-A3B-GSQ-RCO-IQ2_S", "total": 2},
                "settings": {"ple": str(ple_file)},
            }
            self.assertFalse(launch._reverify_model_shards_on_reuse(stale_saved, paths1))

            # 6) Complete Qwen4 split (1..2 of 2) WITH --ple works across manager, bootstrap, importer, and launch!
            _write_gguf(
                q4_dir / "Qwen4-35B-A3B-GSQ-RCO-IQ2_S-00002-of-00002.gguf",
                {"general.architecture": "qwen4exp", "general.name": "Qwen4-35B-A3B"},
            )
            mgr_entry = mgr.import_model_dir(q4_dir, model_id="qwen4moe", require_complete_shards=True)
            self.assertEqual(len(mgr_entry["gguf_files"]), 2)
            self.assertTrue(any(c.get("kind") == "ple" for c in mgr_entry["companion_files"]))
            paths_ok = maya_paths.resolve_paths(data_dir=root / "v2-complete")
            imp_ok = legacy_upgrade.import_legacy_repo(repo, paths_ok, active_config=cfg_file)
            self.assertEqual(imp_ok.skipped_configs, [])
            self.assertEqual(len(imp_ok.linked_models), 1)
            doc_ok = config_store.read_config(paths_ok.managed_configs_dir / imp_ok.active_config_file, strict_scope=True).config
            self.assertTrue(launch._reverify_model_shards_on_reuse(doc_ok, paths_ok))

            # 7) Valid numbered Hy4.1 sibling pairing (00001-of-00002 + hy4.1-flash-engram-00002-of-00002) still works!
            hy_dir = root / "models" / "hy41"
            hy_p1 = _write_gguf(
                hy_dir / "Hy4.1-Flash-Maya-S-00001-of-00002.gguf",
                {"general.architecture": "hy_v4_flash"},
            )
            _write_gguf(
                hy_dir / "hy4.1-flash-engram-00002-of-00002.gguf",
                {"general.architecture": "hy_v4_flash"},
            )
            hy_grp = install_mgr.resolve_model_shard_group(hy_p1, allow_hy41_engram=True, strict=True)
            self.assertIsNotNone(hy_grp)
            self.assertTrue(hy_grp["complete"])
            self.assertTrue(hy_grp["paired_engram"])

    def test_p03_qwen4_missing_final_shard_localized_across_all_6_locales_and_app_js(self) -> None:
        locales_dir = REPO_ROOT / "maya_app" / "locales"
        en_doc = json.loads((locales_dir / "en.json").read_text(encoding="utf-8"))
        en_keys = set(en_doc.keys())
        placeholder_re = re.compile(r"\{[a-zA-Z0-9_]+\}")

        sub_key = "upgrade.warn.sub.qwen4_missing_final_shard"
        self.assertIn(sub_key, en_keys)
        exact_copy = (
            "MayaEngine 2.0.0 requires every numbered Qwen4 part. "
            "A separate PLE table cannot replace the last part in this release. "
            "Select a complete supported set, or keep using v1.2.48 with these files."
        )
        self.assertIn(exact_copy, en_doc[sub_key])
        self.assertNotIn("rename", en_doc[sub_key].lower())

        for loc_name in ("en.json", "de.json", "es.json", "ja.json", "pt-BR.json", "zh-CN.json"):
            raw = (locales_dir / loc_name).read_text(encoding="utf-8")
            self.assertNotIn("\u2013", raw, loc_name)
            self.assertNotIn("\u2014", raw, loc_name)
            doc = json.loads(raw)
            self.assertEqual(set(doc.keys()), en_keys, f"key set mismatch in {loc_name}")
            for k in en_keys:
                self.assertEqual(
                    sorted(placeholder_re.findall(doc[k])),
                    sorted(placeholder_re.findall(en_doc[k])),
                    f"placeholder mismatch for {k} in {loc_name}",
                )

        app_js = (REPO_ROOT / "maya_app" / "web" / "app.js").read_text(encoding="utf-8")
        self.assertIn('qwen4_missing_final_shard: "upgrade.warn.sub.qwen4_missing_final_shard"', app_js)

    def test_p03_hy4_strict_metadata_rejects_filename_only_and_wrong_architecture(self) -> None:
        with tempfile.TemporaryDirectory(prefix="maya-r4-p03-hy4-") as td:
            root = Path(td)

            def _run_hy4_case(case_name: str, sibling_files: List[Tuple[str, Dict[str, str]]]) -> legacy_upgrade.LegacyImportResult:
                repo = root / f"repo-{case_name}"
                repo.mkdir()
                mdir = root / "models" / case_name
                main_g = _write_gguf(mdir / "Hy4.1-Flash.gguf", {"general.architecture": "hy_v4_flash", "general.type": "model"})
                for fname, meta in sibling_files:
                    _write_gguf(mdir / fname, meta)
                cfg = repo / "maya-hy4.json"
                cfg.write_text(
                    json.dumps({"exe": "build/maya-hy4", "args": ["--model", str(main_g), "--dfly2"], "installer": {"family": "hy4"}}),
                    encoding="utf-8",
                )
                return legacy_upgrade.import_legacy_repo(
                    repo,
                    maya_paths.resolve_paths(data_dir=root / f"v2-{case_name}"),
                    active_config=cfg,
                )

            # 1) Filename-only untyped .dfly2 MUST be rejected explicitly (no silent filename fallback!).
            r_untyped = _run_hy4_case("untyped", [("lone-drafter.dfly2", {"general.architecture": "hy_v4_flash_dfly"})])
            self.assertEqual(r_untyped.linked_models, [])
            self.assertTrue(r_untyped.active_config_failed)
            self.assertEqual(r_untyped.skipped_configs[0]["sub_reason"], "unsupported_drafter_format")
            self.assertIn("incompatible", r_untyped.skipped_configs[0]["reason"].lower())

            # 2) Typed drafter with wrong architecture (hy_v4_flash instead of hy_v4_flash_dfly) -> REJECTED!
            r_wrong_arch = _run_hy4_case(
                "wrong-arch",
                [("wrong-arch.dfly2", {"general.type": "drafter", "general.architecture": "hy_v4_flash"})],
            )
            self.assertEqual(r_wrong_arch.linked_models, [])
            self.assertTrue(r_wrong_arch.active_config_failed)
            self.assertEqual(r_wrong_arch.skipped_configs[0]["sub_reason"], "unsupported_drafter_format")

            # 3) Typed drafter with missing architecture -> REJECTED!
            r_no_arch = _run_hy4_case("no-arch", [("no-arch.gguf", {"general.type": "drafter"})])
            self.assertEqual(r_no_arch.linked_models, [])
            self.assertTrue(r_no_arch.active_config_failed)
            self.assertEqual(r_no_arch.skipped_configs[0]["sub_reason"], "unsupported_drafter_format")

            # 4) Multiple valid exact matches -> REJECTED as ambiguous (drafter_conflict)!
            r_ambig = _run_hy4_case(
                "ambig",
                [
                    ("d1.dfly2", {"general.type": "drafter", "general.architecture": "hy_v4_flash_dfly"}),
                    ("d2.gguf", {"general.type": "drafter", "general.architecture": "hy_v4_flash_dfly"}),
                ],
            )
            self.assertEqual(r_ambig.linked_models, [])
            self.assertTrue(r_ambig.active_config_failed)
            self.assertEqual(r_ambig.skipped_configs[0]["sub_reason"], "drafter_conflict")

            # 5) Single exact match -> ACCEPTED cleanly!
            r_ok = _run_hy4_case(
                "exact",
                [("custom-name.gguf", {"general.type": "drafter", "general.architecture": "hy_v4_flash_dfly"})],
            )
            self.assertEqual(r_ok.skipped_configs, [])
            self.assertEqual(len(r_ok.linked_models), 1)
            self.assertEqual(Path(r_ok.linked_models[0]["companions"]["drafter"]).name, "custom-name.gguf")


class TestP02SecFetchPrefixAndEarlyExceptionBoundaries(unittest.TestCase):
    """P0-2: Sec-Fetch-* prefix check + early exception boundaries across launch, handoff, and maya.py."""

    def test_p02_sec_fetch_prefix_rejected_from_wildcard_network_service_and_local_origin(self) -> None:
        with tempfile.TemporaryDirectory(prefix="maya-r4-p02-sf-") as td:
            paths = maya_paths.resolve_paths(data_dir=Path(td) / "v2-data")
            paths.ensure_dirs()
            eng = _StubEngine(running=True, model_id="qwen4moe")
            api_key = "secret-net-key-r4"
            srv = serve.create_server(
                eng,
                host="0.0.0.0",
                port=0,
                model_id="qwen4moe",
                enable_web_ui=True,
                api_key=api_key,
                configs_dir=paths.managed_configs_dir,
                settings_file=paths.settings_file,
                models_dir=paths.models_dir,
                library_file=paths.library_file,
                data_dir=paths.data_dir,
                lazy_load=False,
                require_control_session=False,
                production=False,
            )
            srv.start_background()
            try:
                bp = int(srv.bound_port)
                # 1) Plain non-browser service client on wildcard bind -> 200 OK
                st_ok, _, _ = _http_req(
                    bp,
                    "GET",
                    "/v1/models",
                    headers={"Host": f"service.example:{bp}", "Authorization": f"Bearer {api_key}"},
                )
                self.assertEqual(st_ok, 200)

                # 2) Arbitrary Sec-Fetch-* headers (Sec-Fetch-User, Sec-Fetch-Foo) MUST be rejected from
                #    wildcard network service branch!
                for hdr_name, hdr_val in (("Sec-Fetch-User", "?1"), ("Sec-Fetch-Foo", "bar")):
                    st_bad, _, _ = _http_req(
                        bp,
                        "GET",
                        "/v1/models",
                        headers={
                            "Host": f"service.example:{bp}",
                            "Authorization": f"Bearer {api_key}",
                            hdr_name: hdr_val,
                        },
                    )
                    self.assertEqual(st_bad, 403, f"expected 403 for wildcard request with {hdr_name}")

                # 3) Local control check also classifies Sec-Fetch-User / Sec-Fetch-Foo as browser signals
                #    (requiring browser session + CSRF instead of falling into non-browser loopback fallback)!
                srv_local = serve.create_server(
                    eng,
                    host="127.0.0.1",
                    port=0,
                    model_id="qwen4moe",
                    enable_web_ui=True,
                    configs_dir=paths.managed_configs_dir,
                    settings_file=paths.settings_file,
                    models_dir=paths.models_dir,
                    library_file=paths.library_file,
                    data_dir=paths.data_dir,
                    lazy_load=False,
                    require_control_session=False,
                    production=False,
                )
                srv_local.start_background()
                try:
                    lp = int(srv_local.bound_port)
                    # Without browser headers, local loopback control endpoint succeeds when require_control_session=False.
                    st_l_ok, _, _ = _http_req(lp, "GET", "/api/upgrade-notice", headers={"Host": f"127.0.0.1:{lp}"})
                    self.assertEqual(st_l_ok, 200)
                    # With Sec-Fetch-User or Sec-Fetch-Foo and no control session/CSRF, classified as browser -> 403!
                    for hdr_name, hdr_val in (("Sec-Fetch-User", "?1"), ("Sec-Fetch-Foo", "bar")):
                        st_l_rej, _, _ = _http_req(
                            lp,
                            "GET",
                            "/api/upgrade-notice",
                            headers={"Host": f"127.0.0.1:{lp}", hdr_name: hdr_val},
                        )
                        self.assertEqual(st_l_rej, 403, f"local control check ignored {hdr_name}")
                finally:
                    srv_local.stop()
            finally:
                srv.stop()

    def test_p02_early_exception_boundaries_active_record_lock_library_and_maya_py(self) -> None:
        with tempfile.TemporaryDirectory(prefix="maya-r4-p02-bound-") as td:
            root = Path(td)
            repo = root / "repo"
            repo.mkdir()
            q4 = _write_gguf(root / "models" / "Qwen4-35B-A3B.gguf", {"general.architecture": "qwen4exp"})
            cfg_q4 = repo / "maya-qwen4moe.json"
            cfg_q4.write_text(
                json.dumps({"exe": "build/maya-qwen4moe", "args": ["--model", str(q4)], "installer": {"family": "qwen4moe"}}),
                encoding="utf-8",
            )

            # 1) Malformed active_release.json containing JSON array `[]`:
            paths_arr = maya_paths.resolve_paths(data_dir=root / "v2-arr")
            paths_arr.ensure_dirs()
            bad_active = paths_arr.data_dir / "active_release.json"
            bad_active.write_text("[]", encoding="utf-8")

            self.assertIsNone(launch.verify_active_installation(paths_arr, probe_binary=False, production=False))

            out_dry = launch.run_launch(
                paths=paths_arr,
                host="127.0.0.1",
                port=_free_tcp_port(),
                dry_run=True,
                open_browser=False,
                headless=True,
                production=False,
                probe_binary=False,
            )
            self.assertFalse(out_dry.ok)
            self.assertEqual(bad_active.read_text(encoding="utf-8"), "[]")

            out_live = launch.run_launch(
                paths=paths_arr,
                host="127.0.0.1",
                port=_free_tcp_port(),
                dry_run=False,
                open_browser=False,
                headless=True,
                production=False,
                probe_binary=False,
                repo_root=repo,
            )
            self.assertFalse(out_live.ok)
            self.assertIn("corrupt", out_live.error.lower())
            self.assertEqual(bad_active.read_text(encoding="utf-8"), "[]")

            rc_cli = launch.main(["launch", "--data-dir", str(paths_arr.data_dir), "--dry-run", "--allow-dry-run-index", "--no-probe"])
            self.assertEqual(rc_cli, 1)
            self.assertEqual(bad_active.read_text(encoding="utf-8"), "[]")

            warns_arr: List[str] = []
            rc_handoff_arr = legacy_upgrade.run_maya_py_handoff(
                ["--yes", "--no-probe", "--allow-dry-run-index", "--config", str(cfg_q4)],
                repo_root=repo,
                paths=paths_arr,
                block=False,
                say_fn=lambda _m: None,
                warn_fn=warns_arr.append,
            )
            self.assertEqual(rc_handoff_arr, 1)
            self.assertTrue(any("corrupt" in w.lower() or "unreadable" in w.lower() for w in warns_arr), warns_arr)
            self.assertEqual(bad_active.read_text(encoding="utf-8"), "[]")

            # 2) Corrupt library.json (strict ConfigStoreError during import_legacy_repo):
            paths_lib = maya_paths.resolve_paths(data_dir=root / "v2-corrupt-lib")
            paths_lib.ensure_dirs()
            paths_lib.library_file.write_text("{corrupt-json", encoding="utf-8")
            warns_lib: List[str] = []
            rc_lib = legacy_upgrade.run_maya_py_handoff(
                ["--yes", "--no-probe", "--allow-dry-run-index", "--config", str(cfg_q4)],
                repo_root=repo,
                paths=paths_lib,
                block=False,
                say_fn=lambda _m: None,
                warn_fn=warns_lib.append,
            )
            self.assertEqual(rc_lib, 1)
            self.assertTrue(warns_lib)
            self.assertEqual(paths_lib.library_file.read_text(encoding="utf-8"), "{corrupt-json")

            # 3) Failed install lock (symlinked .install.lock): must fail cleanly, preserve symlink,
            #    and NOT crash trying to write a retry warning file through the failed lock!
            paths_lock = maya_paths.resolve_paths(data_dir=root / "v2-bad-lock")
            paths_lock.ensure_dirs()
            lock_p = install_mgr.shared_install_lock_path(paths_lock.data_dir)
            decoy_target = root / "decoy.lock"
            decoy_target.write_text("do-not-touch", encoding="utf-8")
            lock_p.symlink_to(decoy_target)
            warns_lock: List[str] = []
            rc_lock = legacy_upgrade.run_maya_py_handoff(
                ["--yes", "--no-probe", "--allow-dry-run-index", "--config", str(cfg_q4)],
                repo_root=repo,
                paths=paths_lock,
                block=False,
                say_fn=lambda _m: None,
                warn_fn=warns_lock.append,
            )
            self.assertEqual(rc_lock, 1)
            self.assertTrue(lock_p.is_symlink())
            self.assertEqual(decoy_target.read_text(encoding="utf-8"), "do-not-touch")
            self.assertFalse(legacy_upgrade.upgrade_operational_retry_path(paths_lock).exists())

            # 4) Direct maya.py handoff boundary catches unexpected errors cleanly without traceback.
            maya_warns: List[str] = []
            with (
                mock.patch.object(sys, "argv", ["maya.py", "--yes"]),
                mock.patch.object(root_maya, "warn", side_effect=maya_warns.append),
                mock.patch.object(legacy_upgrade, "should_handoff_from_maya_py", return_value=True),
                mock.patch.object(legacy_upgrade, "run_maya_py_handoff", side_effect=install_mgr.InstallError("injected boundary error")),
            ):
                rc_maya = root_maya.main()
            self.assertEqual(rc_maya, 1)
            self.assertTrue(any("injected boundary error" in w for w in maya_warns), maya_warns)


class TestP11PersistentBlockedSelectionAndEffectiveArgs(unittest.TestCase):
    """P1-1: Persistent blocked selection across two launches + first-discovery error stop + effective args check."""

    def test_p11_two_launch_persistent_blocked_selection_retired_missing_and_backend(self) -> None:
        with tempfile.TemporaryDirectory(prefix="maya-r4-p11-blk-") as td:
            root = Path(td)
            fake_bin = root / "maya-core"
            fake_bin.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
            fake_bin.chmod(0o755)
            q4 = _write_gguf(root / "models" / "Qwen4-35B-A3B.gguf", {"general.architecture": "qwen4exp"})

            def _make_verified(packs: Tuple[str, ...] = ("cuda",)) -> launch.VerifiedInstallation:
                return launch.VerifiedInstallation(
                    version="2.0.0",
                    release_dir=root,
                    core_binary=fake_bin,
                    packs=packs,
                    modules=("qwen4moe", "hy4"),
                    active_modules_dir=None,
                    release_key="rel-200",
                )

            # Scenario A: Retired newest (maya-ling.json) + older valid (maya-qwen4moe.json).
            repo_a = root / "repo-ret"
            repo_a.mkdir()
            cfg_old = repo_a / "maya-qwen4moe.json"
            cfg_old.write_text(
                json.dumps({"exe": "build/maya-qwen4moe", "backend": "cuda", "args": ["--model", str(q4)], "installer": {"family": "qwen4moe"}}),
                encoding="utf-8",
            )
            cfg_ret = repo_a / "maya-ling.json"
            cfg_ret.write_text(
                json.dumps({"exe": "build/maya-ling", "backend": "cuda", "args": ["--model", str(root / "models" / "ling.gguf")], "installer": {"family": "ling"}}),
                encoding="utf-8",
            )
            os.utime(cfg_old, (1700000000, 1700000000))
            os.utime(cfg_ret, (1700001000, 1700001000))
            paths_a = maya_paths.resolve_paths(data_dir=root / "v2-ret")

            with mock.patch.object(launch, "verify_active_installation", return_value=_make_verified()):
                out1 = launch.run_launch(
                    paths=paths_a, host="127.0.0.1", port=_free_tcp_port(),
                    open_browser=False, headless=True, production=False, probe_binary=False,
                    repo_root=repo_a, block=False,
                )
                self.assertFalse(out1.ok)
                self.assertIn("retired", out1.error.lower())
                self.assertTrue((paths_a.managed_configs_dir / "qwen4moe.json").is_file())
                self.assertTrue(legacy_upgrade.blocked_selection_path(paths_a).is_file())

                # Launch 2 with unchanged files MUST STILL REFUSE (NOT fall through to older qwen4moe.json)!
                out2 = launch.run_launch(
                    paths=paths_a, host="127.0.0.1", port=_free_tcp_port(),
                    open_browser=False, headless=True, production=False, probe_binary=False,
                    repo_root=repo_a, block=False,
                )
                self.assertFalse(out2.ok)
                self.assertIn("retired", out2.error.lower())

                # Dry-run also honors blocked selection!
                out_dry = launch.run_launch(
                    paths=paths_a, host="127.0.0.1", port=_free_tcp_port(),
                    dry_run=True, open_browser=False, headless=True, production=False, probe_binary=False,
                )
                self.assertFalse(out_dry.ok)

                # Explicit --model qwen4moe override is honored cleanly!
                out_exp = launch.run_launch(
                    paths=paths_a, host="127.0.0.1", port=_free_tcp_port(),
                    model_id="qwen4moe", dry_run=True, open_browser=False, headless=True,
                    production=False, probe_binary=False,
                )
                self.assertTrue(out_exp.ok, out_exp.error)

            # Scenario B: Missing-weight newest (maya-hy4.json) + older valid (maya-qwen4moe.json).
            repo_b = root / "repo-miss"
            repo_b.mkdir()
            cfg_old_b = repo_b / "maya-qwen4moe.json"
            cfg_old_b.write_text(
                json.dumps({"exe": "build/maya-qwen4moe", "backend": "cuda", "args": ["--model", str(q4)], "installer": {"family": "qwen4moe"}}),
                encoding="utf-8",
            )
            cfg_miss_b = repo_b / "maya-hy4.json"
            hy4_missing = root / "models" / "missing-hy4.gguf"
            cfg_miss_b.write_text(
                json.dumps({"exe": "build/maya-hy4", "backend": "cuda", "args": ["--model", str(hy4_missing)], "installer": {"family": "hy4"}}),
                encoding="utf-8",
            )
            os.utime(cfg_old_b, (1700000000, 1700000000))
            os.utime(cfg_miss_b, (1700001000, 1700001000))
            paths_b = maya_paths.resolve_paths(data_dir=root / "v2-miss")

            with mock.patch.object(launch, "verify_active_installation", return_value=_make_verified()):
                out_b1 = launch.run_launch(
                    paths=paths_b, host="127.0.0.1", port=_free_tcp_port(),
                    open_browser=False, headless=True, production=False, probe_binary=False,
                    repo_root=repo_b, block=False,
                )
                self.assertFalse(out_b1.ok)
                out_b2 = launch.run_launch(
                    paths=paths_b, host="127.0.0.1", port=_free_tcp_port(),
                    open_browser=False, headless=True, production=False, probe_binary=False,
                    repo_root=repo_b, block=False,
                )
                self.assertFalse(out_b2.ok)

            # Scenario C: Backend mismatch (request hip on CUDA-only repo) persists across second launch!
            repo_c = root / "repo-be"
            repo_c.mkdir()
            (repo_c / "maya-qwen4moe.json").write_text(
                json.dumps({"exe": "build/maya-qwen4moe", "backend": "cuda", "args": ["--model", str(q4)], "installer": {"family": "qwen4moe"}}),
                encoding="utf-8",
            )
            paths_c = maya_paths.resolve_paths(data_dir=root / "v2-be")
            with mock.patch.object(launch, "verify_active_installation", return_value=_make_verified(("cuda", "hip"))):
                out_c1 = launch.run_launch(
                    paths=paths_c, host="127.0.0.1", port=_free_tcp_port(),
                    backend="hip", open_browser=False, headless=True, production=False, probe_binary=False,
                    repo_root=repo_c, block=False,
                )
                self.assertFalse(out_c1.ok)
                self.assertIn("backend", out_c1.error.lower())
                out_c2 = launch.run_launch(
                    paths=paths_c, host="127.0.0.1", port=_free_tcp_port(),
                    backend="hip", open_browser=False, headless=True, production=False, probe_binary=False,
                    repo_root=repo_c, block=False,
                )
                self.assertFalse(out_c2.ok)
                self.assertIn("backend", out_c2.error.lower())

    def test_p11_first_discovery_import_exception_stops_instead_of_falling_back(self) -> None:
        with tempfile.TemporaryDirectory(prefix="maya-r4-p11-exc-") as td:
            root = Path(td)
            repo = root / "repo"
            repo.mkdir()
            q4 = _write_gguf(root / "models" / "Qwen4-35B-A3B.gguf", {"general.architecture": "qwen4exp"})
            (repo / "maya-qwen4moe.json").write_text(
                json.dumps({"exe": "build/maya-qwen4moe", "backend": "cuda", "args": ["--model", str(q4)], "installer": {"family": "qwen4moe"}}),
                encoding="utf-8",
            )
            paths = maya_paths.resolve_paths(data_dir=root / "v2-exc")
            fake_bin = root / "maya-core"
            fake_bin.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
            fake_bin.chmod(0o755)
            verified = launch.VerifiedInstallation(
                version="2.0.0", release_dir=root, core_binary=fake_bin,
                packs=("cuda",), modules=("qwen4moe",), active_modules_dir=None, release_key="rel-200",
            )

            orig_write = legacy_upgrade._write_private_json

            def _fail_on_library(path: Path, payload: Any) -> None:
                if path.resolve() == paths.library_file.resolve():
                    raise OSError("simulated disk full writing library.json")
                return orig_write(path, payload)

            with (
                mock.patch.object(legacy_upgrade, "_write_private_json", side_effect=_fail_on_library),
                mock.patch.object(launch, "verify_active_installation", return_value=verified),
                mock.patch.object(cli, "create_unified_runtime_server", side_effect=AssertionError("must not start server after import failure!")),
            ):
                out = launch.run_launch(
                    paths=paths, host="127.0.0.1", port=_free_tcp_port(),
                    open_browser=False, headless=True, production=False, probe_binary=False,
                    repo_root=repo, block=False,
                )
            self.assertFalse(out.ok)
            self.assertIn("simulated disk full", out.error)
            # Managed config WAS written before library.json failed, yet launch refused to fall back!
            self.assertTrue((paths.managed_configs_dir / "qwen4moe.json").is_file())

    def test_p11_single_effective_cli_arg_list_strict_companion_check(self) -> None:
        with tempfile.TemporaryDirectory(prefix="maya-r4-p11-args-") as td:
            root = Path(td)
            paths = maya_paths.resolve_paths(data_dir=root / "v2-args")
            paths.ensure_dirs()
            ik2 = _write_gguf(
                root / "models" / "Inkling-2-Mini.gguf",
                {
                    "general.architecture": "inkling2",
                    "inkling2.block_count": 24,
                    "inkling2.embedding_length": 2304,
                    "inkling2.num_loops": 3,
                },
            )
            real_dspark = _write_gguf(root / "models" / "dspark-real.gguf", {"general.architecture": "inkling2"})
            missing_dspark = root / "models" / "dspark-removed.gguf"

            # 1) Nested settings.args referencing removed drafter MUST be caught (cannot evade scan)!
            nested_bad = {
                "schema": 1,
                "model_id": "ik2",
                "model_path": str(ik2),
                "backend": "cuda",
                "gpus": [0],
                "settings": {"args": ["--dspark", str(missing_dspark)]},
            }
            self.assertFalse(launch._reverify_model_shards_on_reuse(nested_bad, paths))
            opts_bad: Dict[str, Any] = {}
            extra_bad = cli._merge_saved_config_into_opts(opts_bad, nested_bad)
            with self.assertRaises(ValueError):
                cli.build_engine_command(Path("maya-core"), opts_bad, extra_engine_args=extra_bad, require_existing_companions=True)

            # 2) Valid top-level args + unused stale top-level extra_args MUST NOT falsely reject valid args!
            valid_with_stale_extra = {
                "schema": 1,
                "model_id": "ik2",
                "model_path": str(ik2),
                "backend": "cuda",
                "gpus": [0],
                "args": ["--dspark", str(real_dspark)],
                "extra_args": ["--dspark", str(missing_dspark)],
                "settings": {},
            }
            self.assertTrue(launch._reverify_model_shards_on_reuse(valid_with_stale_extra, paths))
            opts_ok: Dict[str, Any] = {}
            extra_ok = cli._merge_saved_config_into_opts(opts_ok, valid_with_stale_extra)
            cmd_ok = cli.build_engine_command(Path("maya-core"), opts_ok, extra_engine_args=extra_ok, require_existing_companions=True)
            self.assertIn(str(real_dspark), cmd_ok)
            self.assertNotIn(str(missing_dspark), cmd_ok)


class TestP12PriorObligationsMissingActiveAndDocs(unittest.TestCase):
    """P1-2: Preserve prior plan obligations, handle missing active source, read failed plans, align docs."""

    def test_p12_prior_obligations_preserved_when_a_vanishes_and_empty_never_complete(self) -> None:
        with tempfile.TemporaryDirectory(prefix="maya-r4-p12-obl-") as td:
            root = Path(td)
            repo = root / "repo"
            repo.mkdir()
            w_a = _write_gguf(root / "models" / "Qwen4-35B-A3B.gguf", {"general.architecture": "qwen4exp"})
            w_b = _write_gguf(root / "models" / "Hy4.1-Flash.gguf", {"general.architecture": "hy_v4_flash"})
            cfg_a = repo / "maya-qwen4moe.json"
            cfg_b = repo / "maya-hy4.json"
            cfg_a.write_text(
                json.dumps({"exe": "build/maya-qwen4moe", "args": ["--model", str(w_a)], "installer": {"family": "qwen4moe"}}),
                encoding="utf-8",
            )
            cfg_b.write_text(
                json.dumps({"exe": "build/maya-hy4", "args": ["--model", str(w_b)], "installer": {"family": "hy4"}}),
                encoding="utf-8",
            )

            # Seed interrupted in_progress plan with BOTH A and B obligations.
            paths = maya_paths.resolve_paths(data_dir=root / "v2-data")
            paths.ensure_dirs()
            obl_a = {
                "config_file": "maya-qwen4moe.json",
                "model_id": "qwen4moe",
                "managed_config": "qwen4moe.json",
                "library_id": "qwen4moe",
                "file_identity": [str(w_a.resolve())],
            }
            obl_b = {
                "config_file": "maya-hy4.json",
                "model_id": "hy4",
                "managed_config": "hy4.json",
                "library_id": "hy4",
                "file_identity": [str(w_b.resolve())],
            }
            marker_p = legacy_upgrade.upgrade_import_marker_path(paths)
            legacy_upgrade._write_private_json(
                marker_p,
                {
                    "schema": 2,
                    "status": "in_progress",
                    "source_root": str(repo.resolve()),
                    "repo_root": str(repo.resolve()),
                    "active_config": str(cfg_a.resolve()),
                    "plan": [obl_a, obl_b],
                },
            )

            # Temporarily move A's weights away so A fails Phase A while B succeeds!
            hidden_a = root / "models" / "Qwen4-hidden.tmp"
            w_a.rename(hidden_a)
            imp1 = legacy_upgrade.import_legacy_repo(repo, paths)
            self.assertTrue(imp1.active_config_failed)
            marker1 = json.loads(marker_p.read_text(encoding="utf-8"))
            self.assertEqual(marker1["status"], "failed", "missing prior obligation A must NEVER mark complete!")
            plan_by_cfg = {r["config_file"]: r for r in marker1["plan"]}
            self.assertIn("maya-qwen4moe.json", plan_by_cfg)
            self.assertEqual(plan_by_cfg["maya-qwen4moe.json"]["managed_config"], "qwen4moe.json")
            self.assertEqual(plan_by_cfg["maya-qwen4moe.json"]["library_id"], "qwen4moe")
            self.assertEqual(plan_by_cfg["maya-qwen4moe.json"]["file_identity"], [str(w_a.resolve())])
            self.assertIn("maya-hy4.json", plan_by_cfg)
            self.assertTrue(any(f["config_file"] == "maya-qwen4moe.json" for f in marker1["failed_targets"]))

            # Plan reader MUST accept status=='failed' for repair!
            pending_failed = legacy_upgrade.read_in_progress_migration_plan(paths)
            self.assertIsNotNone(pending_failed)
            self.assertEqual(pending_failed["status"], "failed")
            self.assertEqual(pending_failed["active_config"], str(cfg_a.resolve()))

            # Restore A's weights and repair -> reconciles BOTH A and B with original IDs -> status=='complete'!
            hidden_a.rename(w_a)
            imp2 = legacy_upgrade.import_legacy_repo(repo, paths)
            self.assertFalse(imp2.active_config_failed)
            self.assertEqual(imp2.active_config_file, "qwen4moe.json")
            marker2 = json.loads(marker_p.read_text(encoding="utf-8"))
            self.assertEqual(marker2["status"], "complete")

            # Single-target plan with ONLY A when A becomes malformed JSON -> empty replacement MUST NOT be complete!
            repo_single = root / "repo-single"
            repo_single.mkdir()
            cfg_solo = repo_single / "maya-qwen4moe.json"
            cfg_solo.write_text("{not-valid-json", encoding="utf-8")
            paths_solo = maya_paths.resolve_paths(data_dir=root / "v2-solo")
            paths_solo.ensure_dirs()
            marker_solo = legacy_upgrade.upgrade_import_marker_path(paths_solo)
            legacy_upgrade._write_private_json(
                marker_solo,
                {
                    "schema": 2,
                    "status": "in_progress",
                    "source_root": str(repo_single.resolve()),
                    "repo_root": str(repo_single.resolve()),
                    "active_config": str(cfg_solo.resolve()),
                    "plan": [obl_a],
                },
            )
            imp_solo = legacy_upgrade.import_legacy_repo(repo_single, paths_solo)
            self.assertTrue(imp_solo.active_config_failed)
            ms_doc = json.loads(marker_solo.read_text(encoding="utf-8"))
            self.assertEqual(ms_doc["status"], "failed")
            self.assertEqual(len(ms_doc["plan"]), 1)
            self.assertEqual(ms_doc["plan"][0]["config_file"], "maya-qwen4moe.json")

    def test_p12_missing_recorded_active_source_never_falls_back_to_b_and_docs_aligned(self) -> None:
        with tempfile.TemporaryDirectory(prefix="maya-r4-p12-act-") as td:
            root = Path(td)
            repo = root / "repo"
            repo.mkdir()
            w_b = _write_gguf(root / "models" / "Hy4.1-Flash.gguf", {"general.architecture": "hy_v4_flash"})
            cfg_a_missing = repo / "maya-qwen4moe.json"
            cfg_b = repo / "maya-hy4.json"
            cfg_b.write_text(
                json.dumps({
                    "exe": "build/maya-hy4",
                    "port": 19123,
                    "args": ["--model", str(w_b)],
                    "installer": {"family": "hy4"},
                }),
                encoding="utf-8",
            )
            paths = maya_paths.resolve_paths(data_dir=root / "v2-missing-act")
            paths.ensure_dirs()
            marker_p = legacy_upgrade.upgrade_import_marker_path(paths)
            legacy_upgrade._write_private_json(
                marker_p,
                {
                    "schema": 2,
                    "status": "failed",
                    "source_root": str(repo.resolve()),
                    "repo_root": str(repo.resolve()),
                    "active_config": str(cfg_a_missing.resolve()),
                    "plan": [],
                },
            )

            # 1) Direct import_legacy_repo must NOT fall back to B when recorded active A is missing!
            imp = legacy_upgrade.import_legacy_repo(repo, paths)
            self.assertTrue(imp.active_config_failed)
            self.assertEqual(imp.active_selection_status, "explicit_missing")
            self.assertIsNone(imp.active_config_file)
            self.assertFalse((paths.config_dir / "selected_model.json").exists())

            # 2) run_maya_py_handoff must pass missing recorded active A through resolver as explicit_missing
            #    and MUST NOT inherit B's port (19123) or launch B!
            captured_standby: Dict[str, Any] = {}

            def _fake_standby(_p: Any, **kwargs: Any) -> int:
                captured_standby.update(kwargs)
                return 0

            with mock.patch.object(legacy_upgrade, "serve_standby_ui_until_stopped", side_effect=_fake_standby):
                rc = legacy_upgrade.run_maya_py_handoff(
                    ["--yes", "--no-probe", "--allow-dry-run-index"],
                    repo_root=repo,
                    paths=paths,
                    block=False,
                    say_fn=lambda _m: None,
                    warn_fn=lambda _m: None,
                )
            self.assertEqual(rc, 0)
            self.assertNotEqual(captured_standby.get("port"), 19123, "handoff inherited B's port when recorded active A was missing!")

            # 3) docs/LEGACY_MODELS.md aligns with implemented guarantees and flag distinction.
            doc_txt = (REPO_ROOT / "docs" / "LEGACY_MODELS.md").read_text(encoding="utf-8")
            self.assertIn("`in_progress` and `failed`", doc_txt)
            self.assertIn("`--config <path>`", doc_txt)
            self.assertIn("`--model <family>`", doc_txt)
            self.assertIn("`--model-dir <DIR>`", doc_txt)
            self.assertIn("`--quant <id>`", doc_txt)
            self.assertNotIn("\u2013", doc_txt)
            self.assertNotIn("\u2014", doc_txt)


class TestR41OccupiedLibraryIdCollisionGuard(unittest.TestCase):
    """R4-1: Occupied library_id collision guard across single-weight and two-weight imports in both orders."""

    def test_r41_single_weight_stale_library_id_preserves_y_and_allocates_distinct_id_for_x(self) -> None:
        with tempfile.TemporaryDirectory(prefix="maya-r4-r41-one-") as td:
            root = Path(td)
            repo = root / "repo"
            repo.mkdir()
            w_x = _write_gguf(root / "models" / "Qwen4-Q8_0.gguf", {"general.architecture": "qwen4exp"}, pad_bytes=64)
            w_y = _write_gguf(root / "models" / "Qwen4-Q4_K_M.gguf", {"general.architecture": "qwen4exp"}, pad_bytes=128)
            cfg_x = repo / "maya-qwen4-x.json"
            cfg_x.write_text(
                json.dumps({"exe": "build/maya-qwen4moe", "args": ["--model", str(w_x)], "installer": {"family": "qwen4moe"}}),
                encoding="utf-8",
            )

            paths = maya_paths.resolve_paths(data_dir=root / "v2-data")
            paths.ensure_dirs()
            # Pre-import library.json maps K="qwen4moe" to weight Y!
            y_entry = legacy_upgrade._build_library_entry(
                lib_id="qwen4moe",
                model_id="qwen4moe",
                model_path=w_y,
                fmt="gguf",
                import_root=w_y.parent,
                model_identity={"canonical_family": "qwen4moe", "format": "gguf", "architecture": "qwen4exp"},
                shards=(),
                shard_group=None,
                library_companions=(),
                display_name="Qwen4-35B-A3B",
                file_identity=(str(w_y.resolve()),),
            )
            legacy_upgrade._write_private_json(paths.library_file, {"schema": 1, "models": {"qwen4moe": y_entry}})

            # On-disk preset for weight X carries stale colliding library_id="qwen4moe" (K)!
            stale_preset_p = paths.managed_configs_dir / "qwen4moe.json"
            stale_preset_bytes = json.dumps({
                "schema": 1,
                "model_id": "qwen4moe",
                "library_id": "qwen4moe",
                "model_path": str(w_x.resolve()),
                "file_identity": [str(w_x.resolve())],
                "backend": "cuda",
                "gpus": [0],
                "settings": {},
                "installer": {"imported_from_legacy": True, "legacy_config_file": "maya-qwen4-x.json"},
            }).encode("utf-8")
            stale_preset_p.write_bytes(stale_preset_bytes)

            imp = legacy_upgrade.import_legacy_repo(repo, paths, active_config=cfg_x)
            self.assertEqual(len(imp.linked_models), 1)
            self.assertNotEqual(imp.linked_models[0]["library_id"], "qwen4moe")
            self.assertNotEqual(imp.linked_models[0]["managed_config"], "qwen4moe.json")

            # Original conflicting preset AND Y's library record MUST remain completely untouched!
            self.assertEqual(stale_preset_p.read_bytes(), stale_preset_bytes)
            lib_after = json.loads(paths.library_file.read_text(encoding="utf-8"))["models"]
            self.assertEqual(lib_after["qwen4moe"]["primary_model_path"], str(w_y.resolve()))
            x_lid = imp.linked_models[0]["library_id"]
            self.assertEqual(lib_after[x_lid]["primary_model_path"], str(w_x.resolve()))

    def test_r41_two_weights_claiming_same_library_id_safe_in_both_orders(self) -> None:
        for pre_seed_lib in (True, False):
            for order_label, first_is_x in (("X_then_Y", True), ("Y_then_X", False)):
                with self.subTest(pre_seed_lib=pre_seed_lib, order=order_label), tempfile.TemporaryDirectory(
                    prefix=f"maya-r4-r41-{order_label}-"
                ) as td:
                    root = Path(td)
                    repo = root / "repo"
                    repo.mkdir()
                    w_x = _write_gguf(root / "models" / "x" / "Qwen4-X.gguf", {"general.architecture": "qwen4exp"}, pad_bytes=64)
                    w_y = _write_gguf(root / "models" / "y" / "Qwen4-Y.gguf", {"general.architecture": "qwen4exp"}, pad_bytes=128)
                    comp_x = _write_gguf(root / "models" / "x" / "mtp-x.gguf", {"general.architecture": "qwen4exp"}, pad_bytes=32)
                    comp_y = _write_gguf(root / "models" / "y" / "ple-y.gguf", {"general.architecture": "qwen4exp"}, pad_bytes=48)
                    cfg_x = repo / "maya-qwen4-x.json"
                    cfg_y = repo / "maya-qwen4-y.json"
                    cfg_x.write_text(
                        json.dumps({"exe": "build/maya-qwen4moe", "args": ["--model", str(w_x), "--mtp", str(comp_x)], "installer": {"family": "qwen4moe"}}),
                        encoding="utf-8",
                    )
                    cfg_y.write_text(
                        json.dumps({"exe": "build/maya-qwen4moe", "args": ["--model", str(w_y), "--ple", str(comp_y)], "installer": {"family": "qwen4moe"}}),
                        encoding="utf-8",
                    )
                    paths = maya_paths.resolve_paths(data_dir=root / "v2-data")
                    paths.ensure_dirs()
                    if pre_seed_lib:
                        y_entry = legacy_upgrade._build_library_entry(
                            lib_id="qwen4moe",
                            model_id="qwen4moe",
                            model_path=w_y,
                            fmt="gguf",
                            import_root=w_y.parent,
                            model_identity={"canonical_family": "qwen4moe", "format": "gguf", "architecture": "qwen4exp"},
                            shards=(),
                            shard_group=None,
                            library_companions=(),
                            display_name="Qwen4-35B-A3B",
                            file_identity=(str(w_y.resolve()),),
                        )
                        legacy_upgrade._write_private_json(paths.library_file, {"schema": 1, "models": {"qwen4moe": y_entry}})
                    (paths.managed_configs_dir / "qwen4moe-x-old.json").write_text(
                        json.dumps({
                            "schema": 1, "model_id": "qwen4moe", "library_id": "qwen4moe",
                            "model_path": str(w_x.resolve()), "file_identity": [str(w_x.resolve())],
                            "backend": "cuda", "gpus": [0], "settings": {"mtp": str(comp_x.resolve())},
                            "installer": {"imported_from_legacy": True, "legacy_config_file": "maya-qwen4-x.json"},
                        }),
                        encoding="utf-8",
                    )
                    (paths.managed_configs_dir / "qwen4moe-y-old.json").write_text(
                        json.dumps({
                            "schema": 1, "model_id": "qwen4moe", "library_id": "qwen4moe",
                            "model_path": str(w_y.resolve()), "file_identity": [str(w_y.resolve())],
                            "backend": "cuda", "gpus": [0], "settings": {"ple": str(comp_y.resolve())},
                            "installer": {"imported_from_legacy": True, "legacy_config_file": "maya-qwen4-y.json"},
                        }),
                        encoding="utf-8",
                    )

                    imp = legacy_upgrade.import_legacy_repo(repo, paths, active_config=(cfg_x if first_is_x else cfg_y))
                    self.assertEqual(len(imp.linked_models), 2)
                    by_cfg = {m["config_file"]: m for m in imp.linked_models}
                    x_lid = by_cfg["maya-qwen4-x.json"]["library_id"]
                    y_lid = by_cfg["maya-qwen4-y.json"]["library_id"]
                    self.assertNotEqual(x_lid, y_lid)
                    if pre_seed_lib:
                        self.assertEqual(y_lid, "qwen4moe")

                    lib_models = json.loads(paths.library_file.read_text(encoding="utf-8"))["models"]
                    y_rec = lib_models[y_lid]
                    x_rec = lib_models[x_lid]
                    self.assertEqual(y_rec["primary_model_path"], str(w_y.resolve()))
                    self.assertEqual(x_rec["primary_model_path"], str(w_x.resolve()))
                    # Neither weight's companions leak into the other!
                    self.assertEqual({c["kind"] for c in y_rec["companion_files"]}, {"ple"})
                    self.assertEqual({c["kind"] for c in x_rec["companion_files"]}, {"mtp"})


class TestR21EffectiveCommandCompanionInventory(unittest.TestCase):
    """R2-1: Argument-only companions (--mtp, --ple, --mmproj) included in shared library inventory."""

    def test_r21_argument_only_companions_included_in_shared_inventory_both_orders(self) -> None:
        with tempfile.TemporaryDirectory(prefix="maya-r4-r21-") as td:
            root = Path(td)
            repo = root / "repo"
            repo.mkdir()
            q4_dir = root / "models" / "q4"
            q4 = _write_gguf(q4_dir / "Qwen4-35B-A3B.gguf", {"general.architecture": "qwen4exp"}, pad_bytes=64)
            mtp_m = _write_gguf(q4_dir / "mtp-q8.gguf", {"general.architecture": "qwen4exp"}, pad_bytes=128)
            ple_p = _write_gguf(q4_dir / "ple-iq4.gguf", {"general.architecture": "qwen4exp"}, pad_bytes=256)
            mmproj_v = _write_gguf(q4_dir / "mmproj-q4.gguf", {"general.architecture": "clip"}, pad_bytes=96)

            cfg_a = repo / "maya-qwen4-a.json"
            cfg_b = repo / "maya-qwen4-b.json"
            cfg_a.write_text(
                json.dumps({"exe": "build/maya-qwen4moe", "args": ["--model", str(q4)], "installer": {"family": "qwen4moe"}}),
                encoding="utf-8",
            )
            cfg_b.write_text(
                json.dumps({"exe": "build/maya-qwen4moe", "args": ["--model", str(q4)], "installer": {"family": "qwen4moe"}}),
                encoding="utf-8",
            )

            libs: List[Dict[str, Any]] = []
            for label, active_cfg in (("AB", cfg_a), ("BA", cfg_b)):
                paths = maya_paths.resolve_paths(data_dir=root / f"v2-{label}")
                paths.ensure_dirs()
                # Pre-seed live managed preset A with argument-only companions (NO settings.mtp / settings.ple / settings.mmproj!)
                (paths.managed_configs_dir / "qwen4moe.json").write_text(
                    json.dumps({
                        "schema": 1,
                        "model_id": "qwen4moe",
                        "library_id": "qwen4moe",
                        "model_path": str(q4.resolve()),
                        "file_identity": [str(q4.resolve())],
                        "backend": "cuda",
                        "gpus": [0],
                        "args": ["--mtp", str(mtp_m.resolve()), "--ple", str(ple_p.resolve()), "--mmproj", str(mmproj_v.resolve())],
                        "settings": {},
                        "installer": {"imported_from_legacy": True, "legacy_config_file": "maya-qwen4-a.json"},
                    }),
                    encoding="utf-8",
                )
                # Preset B has NO companions at all, sharing the same library_id!
                (paths.managed_configs_dir / "qwen4moe-b.json").write_text(
                    json.dumps({
                        "schema": 1,
                        "model_id": "qwen4moe",
                        "library_id": "qwen4moe",
                        "model_path": str(q4.resolve()),
                        "file_identity": [str(q4.resolve())],
                        "backend": "cuda",
                        "gpus": [0],
                        "args": [],
                        "settings": {},
                        "installer": {"imported_from_legacy": True, "legacy_config_file": "maya-qwen4-b.json"},
                    }),
                    encoding="utf-8",
                )
                legacy_upgrade.import_legacy_repo(repo, paths, active_config=active_cfg)
                libs.append(json.loads(paths.library_file.read_text(encoding="utf-8"))["models"]["qwen4moe"])

            self.assertEqual(libs[0]["companion_files"], libs[1]["companion_files"])
            self.assertEqual(libs[0]["total_bytes"], libs[1]["total_bytes"])
            kinds = {c["kind"] for c in libs[0]["companion_files"]}
            self.assertEqual(kinds, {"mtp", "ple", "mmproj"})
            expected_bytes = q4.stat().st_size + mtp_m.stat().st_size + ple_p.stat().st_size + mmproj_v.stat().st_size
            self.assertEqual(libs[0]["total_bytes"], expected_bytes)


class TestR31ExplicitMissingCliMtpBeforeFallback(unittest.TestCase):
    """R3-1: Explicit missing CLI --mtp B is not hidden by an existing fallback mtp_path=A."""

    def test_r31_existing_mtp_path_a_cannot_hide_missing_cli_mtp_b(self) -> None:
        with tempfile.TemporaryDirectory(prefix="maya-r4-r31-") as td:
            root = Path(td)
            repo = root / "repo"
            repo.mkdir()
            q4 = _write_gguf(root / "models" / "Qwen4-35B-A3B.gguf", {"general.architecture": "qwen4exp"})
            mtp_a = _write_gguf(root / "models" / "mtp-fallback-A.gguf", {"general.architecture": "qwen4exp"})
            mtp_b_missing = root / "models" / "mtp-explicit-missing-B.gguf"

            cfg = repo / "maya-qwen4moe.json"
            cfg.write_text(
                json.dumps({
                    "exe": "build/maya-qwen4moe",
                    "mtp_path": str(mtp_a),
                    "args": ["--model", str(q4), "--mtp", str(mtp_b_missing)],
                    "installer": {"family": "qwen4moe"},
                }),
                encoding="utf-8",
            )
            paths = maya_paths.resolve_paths(data_dir=root / "v2-r31")
            imp = legacy_upgrade.import_legacy_repo(repo, paths, active_config=cfg)
            self.assertEqual(imp.linked_models, [])
            self.assertTrue(imp.active_config_failed)
            self.assertEqual(len(imp.skipped_configs), 1)
            self.assertEqual(imp.skipped_configs[0]["sub_reason"], "missing_companion")
            self.assertIn("mtp-explicit-missing-B.gguf", imp.skipped_configs[0]["reason"])
            self.assertEqual(imp.missing_weight_warnings[0]["params"]["file"], "mtp-explicit-missing-B.gguf")


class TestP112RepeatedTableConflictsAndQwen4RawEngramCanonicalization(unittest.TestCase):
    """P1-12: Preserve/compare all --ple/--engram-table values + canonicalize lone raw Qwen4 --engram-table."""

    def test_p112_repeated_same_flag_conflicts_and_lone_raw_qwen4_engram_table(self) -> None:
        with tempfile.TemporaryDirectory(prefix="maya-r4-p112-") as td:
            root = Path(td)
            q4 = _write_gguf(root / "models" / "Qwen4-35B-A3B.gguf", {"general.architecture": "qwen4exp"})
            hy4 = _write_gguf(root / "models" / "Hy4.1-Flash.gguf", {"general.architecture": "hy_v4_flash"})
            ple_a = _write_gguf(root / "models" / "table-A.gguf", {"general.architecture": "qwen4exp"})
            ple_b = _write_gguf(root / "models" / "table-B.gguf", {"general.architecture": "qwen4exp"})

            # 1) Importer catches repeated --ple A --ple B as ple_engram_conflict!
            repo1 = root / "repo-ple-dup"
            repo1.mkdir()
            cfg1 = repo1 / "maya-qwen4moe.json"
            cfg1.write_text(
                json.dumps({
                    "exe": "build/maya-qwen4moe",
                    "args": ["--model", str(q4), "--ple", str(ple_a), "--ple", str(ple_b)],
                    "installer": {"family": "qwen4moe"},
                }),
                encoding="utf-8",
            )
            imp1 = legacy_upgrade.import_legacy_repo(repo1, maya_paths.resolve_paths(data_dir=root / "v2-1"), active_config=cfg1)
            self.assertEqual(imp1.linked_models, [])
            self.assertTrue(imp1.active_config_failed)
            self.assertEqual(imp1.skipped_configs[0]["sub_reason"], "ple_engram_conflict")

            # 2) Importer catches repeated --engram-table A --engram-table B as ple_engram_conflict!
            repo2 = root / "repo-eng-dup"
            repo2.mkdir()
            cfg2 = repo2 / "maya-qwen4moe.json"
            cfg2.write_text(
                json.dumps({
                    "exe": "build/maya-qwen4moe",
                    "args": ["--model", str(q4), "--engram-table", str(ple_a), "--engram-table", str(ple_b)],
                    "installer": {"family": "qwen4moe"},
                }),
                encoding="utf-8",
            )
            imp2 = legacy_upgrade.import_legacy_repo(repo2, maya_paths.resolve_paths(data_dir=root / "v2-2"), active_config=cfg2)
            self.assertEqual(imp2.linked_models, [])
            self.assertTrue(imp2.active_config_failed)
            self.assertEqual(imp2.skipped_configs[0]["sub_reason"], "ple_engram_conflict")

            # 3) Classifier maps single-flag CLI conflict wording cleanly to ple_engram_conflict!
            self.assertEqual(
                legacy_upgrade._classify_validation_sub_reason("conflicting --ple paths ('a.gguf' vs 'b.gguf') cannot both be applied"),
                "ple_engram_conflict",
            )
            self.assertEqual(
                legacy_upgrade._classify_validation_sub_reason("conflicting --engram-table paths ('a.gguf' vs 'b.gguf') cannot both be applied"),
                "ple_engram_conflict",
            )

            # 4) CLI canonicalizes accepted lone raw Qwen4 --engram-table B -> --ple B!
            cmd_q4 = cli.build_engine_command(
                Path("maya-core"),
                {"model": "qwen4moe", "model_path": str(q4)},
                extra_engine_args=["--engram-table", str(ple_b)],
                require_existing_companions=True,
            )
            self.assertIn("--ple", cmd_q4)
            self.assertEqual(cmd_q4[cmd_q4.index("--ple") + 1], str(ple_b))
            self.assertNotIn("--engram-table", cmd_q4)

            # 5) CLI still rejects non-Qwen4 raw --engram-table B AND rejects conflicting Qwen4 repeats!
            with self.assertRaises(ValueError):
                cli.build_engine_command(
                    Path("maya-core"),
                    {"model": "hy4", "model_path": str(hy4)},
                    extra_engine_args=["--engram-table", str(ple_b)],
                    require_existing_companions=True,
                )
            with self.assertRaises(ValueError):
                cli.build_engine_command(
                    Path("maya-core"),
                    {"model": "qwen4moe", "model_path": str(q4)},
                    extra_engine_args=["--engram-table", str(ple_a), "--engram-table", str(ple_b)],
                    require_existing_companions=True,
                )


class TestR32ScopedOperationalRetryClearing(unittest.TestCase):
    """R3-2: Scoped retry clearing on verified loaded recovery and verified non-dry-run reuse only."""

    def test_r32_empty_lazy_retains_reuse_clears_matching_newer_and_unrelated_preserved(self) -> None:
        with tempfile.TemporaryDirectory(prefix="maya-r4-r32-") as td:
            root = Path(td)
            paths = maya_paths.resolve_paths(data_dir=root / "v2-data")
            paths.ensure_dirs()
            fake_bin = root / "maya-core"
            fake_bin.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
            fake_bin.chmod(0o755)
            verified = launch.VerifiedInstallation(
                version="2.0.0", release_dir=root, core_binary=fake_bin,
                packs=("cuda",), modules=("qwen4moe", "hy4"), active_modules_dir=None, release_key="rel-200",
            )
            q4 = _write_gguf(root / "models" / "Qwen4-35B-A3B.gguf", {"general.architecture": "qwen4exp"})
            hy4 = _write_gguf(root / "models" / "Hy4.1-Flash.gguf", {"general.architecture": "hy_v4_flash"})
            legacy_upgrade._write_private_json(
                paths.managed_configs_dir / "qwen4moe.json",
                {"schema": 1, "model_id": "qwen4moe", "library_id": "qwen4moe", "model_path": str(q4), "backend": "cuda", "gpus": [0]},
            )
            legacy_upgrade._write_private_json(
                paths.managed_configs_dir / "hy4.json",
                {"schema": 1, "model_id": "hy4", "library_id": "hy4", "model_path": str(hy4), "backend": "cuda", "gpus": [0]},
            )
            legacy_upgrade._write_private_json(
                paths.config_dir / "selected_model.json",
                {"schema": 1, "model_id": "qwen4moe", "config_file": "qwen4moe.json", "quant_id": ""},
            )

            # Seed dismissed migration notice (must stay completely independent!) + Qwen4 & Hy4 warnings.
            notice_p = legacy_upgrade.upgrade_notice_path(paths)
            legacy_upgrade._write_private_json(
                notice_p,
                {
                    "schema": 1, "from_version": "1.2.x", "to_version": "2.0.0",
                    "dismissed": True, "dismissed_at": "2026-12-31T00:00:00Z",
                    "retired_models": [], "linked_models": [], "missing_weight_warnings": [],
                },
            )
            legacy_upgrade._record_operational_retry_warning(
                paths,
                legacy_upgrade._build_warning_entry(
                    reason_code="bootstrap_failed", model_id="qwen4moe", display_name="Qwen4-35B-A3B",
                    config_file="qwen4moe.json", pack_only=False, message="qwen4 failed",
                    params={"command": "maya setup"},
                ),
            )
            legacy_upgrade._record_operational_retry_warning(
                paths,
                legacy_upgrade._build_warning_entry(
                    reason_code="bootstrap_failed", model_id="hy4", display_name="Hy4.1-Flash",
                    config_file="hy4.json", pack_only=False, message="hy4 failed",
                    params={"command": "maya setup"},
                ),
            )
            retry_p = legacy_upgrade.upgrade_operational_retry_path(paths)

            # 1) Unloaded empty lazy UI (BOTH forced standby AND ordinary empty lazy UI!) retains ALL warnings!
            def _empty_factory(**kwargs: Any) -> Tuple[Any, Any, Any, Any]:
                eng = _StubEngine(running=False)
                srv = serve.create_server(
                    eng, host=kwargs["host"], port=kwargs["port"], model_id="maya-core",
                    enable_web_ui=True, configs_dir=paths.managed_configs_dir,
                    settings_file=paths.settings_file, models_dir=paths.models_dir,
                    library_file=paths.library_file, data_dir=paths.data_dir, lazy_load=True,
                    instance_token=kwargs.get("instance_token"), release_key=kwargs.get("release_key"),
                    maya_version=kwargs.get("maya_version"), production=False,
                )
                return srv, eng, None, None

            with (
                mock.patch.object(launch, "verify_active_installation", return_value=verified),
                mock.patch.object(cli, "create_unified_runtime_server", side_effect=_empty_factory),
            ):
                out_e = launch.run_launch(
                    paths=paths, host="127.0.0.1", port=_free_tcp_port(),
                    open_browser=False, headless=True, production=False, probe_binary=False,
                    allow_empty_start=True, force_lazy_standby=True,
                    on_server_ready=lambda _s, _u, _l: None,
                )
            self.assertTrue(out_e.ok)
            self.assertEqual(len(json.loads(retry_p.read_text(encoding="utf-8"))["warnings"]), 2)

            # Ordinary unloaded lazy UI (force_lazy_standby=False, no model loaded) MUST ALSO retain warnings!
            empty_paths = maya_paths.resolve_paths(data_dir=root / "v2-empty-lazy")
            empty_paths.ensure_dirs()
            legacy_upgrade._record_operational_retry_warning(
                empty_paths,
                legacy_upgrade._build_warning_entry(
                    reason_code="bootstrap_failed", model_id="qwen4moe", display_name="Qwen4-35B-A3B",
                    config_file="qwen4moe.json", pack_only=False, message="qwen4 failed",
                    params={"command": "maya setup"},
                ),
            )
            with (
                mock.patch.object(launch, "verify_active_installation", return_value=verified),
                mock.patch.object(cli, "create_unified_runtime_server", side_effect=_empty_factory),
            ):
                out_e2 = launch.run_launch(
                    paths=empty_paths, host="127.0.0.1", port=_free_tcp_port(),
                    open_browser=False, headless=True, production=False, probe_binary=False,
                    allow_empty_start=True, force_lazy_standby=False,
                    on_server_ready=lambda _s, _u, _l: None,
                )
            self.assertTrue(out_e2.ok)
            self.assertTrue(legacy_upgrade.upgrade_operational_retry_path(empty_paths).is_file())

            # 2) Starter-only return (no verified model load) MUST NOT clear warnings!
            with mock.patch.object(launch, "verify_active_installation", return_value=verified):
                out_ss = launch.run_launch(
                    paths=paths, host="127.0.0.1", port=_free_tcp_port(),
                    open_browser=False, headless=True, production=False, probe_binary=False,
                    server_starter=lambda _v, _p, _h, pt, _t: (os.getpid(), f"http://127.0.0.1:{pt}"),
                )
            self.assertTrue(out_ss.ok)
            self.assertEqual(len(json.loads(retry_p.read_text(encoding="utf-8"))["warnings"]), 2)
            try:
                paths.instance_state_file.unlink()
            except OSError:
                pass

            # 3) Verified non-dry-run reuse of a healthy loaded Qwen4 server clears ONLY qwen4moe.json
            #    (keeping unrelated hy4.json warning intact!), while dry_run reuse clears NOTHING!
            inst_lock = launch.InstanceLock(paths)
            self.assertTrue(inst_lock.acquire())
            eng_q4 = _StubEngine(running=True, model_id="qwen4moe")
            srv_q4 = serve.create_server(
                eng_q4, host="127.0.0.1", port=0, model_id="qwen4moe", enable_web_ui=True,
                configs_dir=paths.managed_configs_dir, settings_file=paths.settings_file,
                models_dir=paths.models_dir, library_file=paths.library_file, data_dir=paths.data_dir,
                lazy_load=False, instance_token=inst_lock.token, release_key="rel-200",
                maya_version="2.0.0", active_config_file="qwen4moe.json", production=False,
                initial_spec=serve.ModelRuntimeSpec(
                    model_id="qwen4moe", model_path=str(q4), config_file="qwen4moe.json",
                    command=("maya-core", "--serve", "--model", str(q4)),
                ),
            )
            srv_q4.start_background()
            try:
                bp = int(srv_q4.bound_port)
                inst_lock.write_state(
                    host="127.0.0.1", port=bp, version="2.0.0", release_key="rel-200",
                    pid=os.getpid(), bind_host="127.0.0.1", active_config_file="qwen4moe.json",
                )
                with mock.patch.object(launch, "InstallManager") as mock_im:
                    mock_im.return_value.get_active_release.return_value = {"release_key": "rel-200"}
                    # Dry-run reuse MUST NOT clear!
                    out_dry_r = launch.run_launch(
                        paths=paths, host="127.0.0.1", port=bp, dry_run=True,
                        open_browser=False, headless=True, production=False, probe_binary=False,
                    )
                    self.assertTrue(out_dry_r.ok and out_dry_r.reused_existing)
                    self.assertEqual(len(json.loads(retry_p.read_text(encoding="utf-8"))["warnings"]), 2)

                    # Live non-dry-run reuse clears ONLY qwen4moe.json, preserving hy4.json!
                    out_live_r = launch.run_launch(
                        paths=paths, host="127.0.0.1", port=bp, dry_run=False,
                        open_browser=False, headless=True, production=False, probe_binary=False,
                    )
                    self.assertTrue(out_live_r.ok and out_live_r.reused_existing)
                    rem_ws = json.loads(retry_p.read_text(encoding="utf-8"))["warnings"]
                    self.assertEqual(len(rem_ws), 1)
                    self.assertEqual(rem_ws[0]["config_file"], "hy4.json")
            finally:
                srv_q4.stop()
                inst_lock.release()

            # 4) Newer warning written during a blocking live handoff session is NEVER wiped on return!
            repo = root / "repo-late"
            repo.mkdir()
            cfg_hy4_leg = repo / "maya-hy4.json"
            cfg_hy4_leg.write_text(
                json.dumps({"exe": "build/maya-hy4", "port": _free_tcp_port(), "args": ["--model", str(hy4)], "installer": {"family": "hy4"}}),
                encoding="utf-8",
            )

            def _hy4_factory(**kwargs: Any) -> Tuple[Any, Any, Any, Any]:
                eng = _StubEngine(running=True, model_id="hy4")
                srv = serve.create_server(
                    eng, host=kwargs["host"], port=kwargs["port"], model_id="hy4", enable_web_ui=True,
                    configs_dir=paths.managed_configs_dir, settings_file=paths.settings_file,
                    models_dir=paths.models_dir, library_file=paths.library_file, data_dir=paths.data_dir,
                    lazy_load=False, instance_token=kwargs.get("instance_token"),
                    release_key=kwargs.get("release_key"), maya_version=kwargs.get("maya_version"),
                    active_config_file=kwargs.get("active_config_file"), production=False,
                )
                return srv, eng, None, None

            orig_run_launch = launch.run_launch
            observed_late: Dict[str, Any] = {}

            def _handoff_run_launch(**kwargs: Any) -> Any:
                def _during_live_session(_srv: Any, _url: str, _lock: Any) -> None:
                    # Old hy4.json warning was already cleared on readiness into a durable inactive
                    # empty record preserving monotonic seq (NEVER unlinked)!
                    doc_ready = json.loads(retry_p.read_text(encoding="utf-8")) if retry_p.is_file() else {}
                    observed_late["file_persisted"] = retry_p.is_file()
                    observed_late["cleared_on_ready"] = (
                        doc_ready.get("active") is False and doc_ready.get("warnings") == []
                    )
                    observed_late["seq_on_ready"] = int(doc_ready.get("seq") or 0)
                    # Now a NEWER warning arrives during the live session -> must advance seq monotonically
                    # and survive handoff return!
                    legacy_upgrade._record_operational_retry_warning(
                        paths,
                        legacy_upgrade._build_warning_entry(
                            reason_code="bootstrap_failed", model_id="hy4", display_name="Hy4.1-Flash",
                            config_file="hy4.json", pack_only=False, message="newer mid-session warning",
                            params={"command": "maya setup"},
                        ),
                    )

                kwargs["on_server_ready"] = _during_live_session
                kwargs["production"] = False
                kwargs["probe_binary"] = False
                return orig_run_launch(**kwargs)

            with (
                mock.patch.object(launch, "verify_active_installation", return_value=verified),
                mock.patch.object(cli, "create_unified_runtime_server", side_effect=_hy4_factory),
                mock.patch.object(launch, "run_launch", side_effect=_handoff_run_launch),
            ):
                rc_h = legacy_upgrade.run_maya_py_handoff(
                    ["--yes", "--config", str(cfg_hy4_leg)],
                    repo_root=repo,
                    paths=paths,
                    block=True,
                    say_fn=lambda _m: None,
                    warn_fn=lambda _m: None,
                )
            self.assertEqual(rc_h, 0)
            self.assertTrue(observed_late.get("file_persisted"))
            self.assertTrue(observed_late.get("cleared_on_ready"))
            self.assertEqual(observed_late.get("seq_on_ready"), 2)
            self.assertTrue(retry_p.is_file(), "late blanket clear wiped newer mid-session warning!")
            after_doc = json.loads(retry_p.read_text(encoding="utf-8"))
            self.assertEqual(after_doc["seq"], 3)
            after_ws = after_doc["warnings"]
            self.assertEqual(len(after_ws), 1)
            self.assertEqual(after_ws[0]["message"], "newer mid-session warning")
            self.assertEqual(after_ws[0]["seq"], 3)
            # Migration notice remains dismissed and completely untouched!
            n_doc = json.loads(notice_p.read_text(encoding="utf-8"))
            self.assertTrue(n_doc["dismissed"])


if __name__ == "__main__":
    unittest.main()
