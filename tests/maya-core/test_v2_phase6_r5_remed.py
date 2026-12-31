# SPDX-License-Identifier: Apache-2.0
# Spec: docs/maya-core/spec/test-runner.md
"""Regression tests closing all six remaining v2.0.0 application findings.

Covers real non-mocked filesystem, GGUF header, InstallManager, CLI command/serve,
launch, and legacy upgrade paths:
  1. P0-3: Mixed-folder explicit incomplete Qwen4 split terminal refusal + neutral
     companion exclusion + Hy4 literal metadata case/padding/wrong-type rejection.
  2. P1-1: Unqualified second launch honors persisted backend refusal and first-time
     explicit missing --config A refusal until explicit override or verified repair;
     `serve --config` enforces strict companion file existence.
  3. P1-2: Unavailable/unmounted pending root A stays pending when launching from root B;
     POSIX case-distinct maya-A.json / maya-a.json obligations preserved independently;
     single retired config first import never writes status="complete" with plan=[].
  4. R3-1: Explicit CLI --mtp limits extension screening to selected MTP source so stale
     mtp_path=old.safetensors never masks missing B or blocks valid B.
  5. R5-1: Manager-built library.json metadata (verified_revisions,
     approved_revisions_checked, custom name, gguf_file_pointer) preserved intact across
     rightful-owner refreshes, with explicit reconciliation flagged if weights change.
  6. R3-2: Durable inactive empty retry record preserves monotonic seq across overlapping
     verified reuses; serialized dismissal preserves dismissed state on surviving rows
     across partial recovery while keeping v2_upgrade_notice.json independent.
"""

from __future__ import annotations

import hashlib
import io
import json
import os
import shutil
import socket
import struct
import sys
import tempfile
import threading
import time
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from maya_app import cli, config_store, launch, legacy_upgrade, paths as maya_paths, serve
from maya_app.install import manager as install_mgr


def _free_tcp_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _write_gguf(path: Path, kv: Mapping[str, Any], *, pad_bytes: int = 32) -> Path:
    """Write a minimal valid GGUF v3 file with exact string/uint32 KV entries."""
    path.parent.mkdir(parents=True, exist_ok=True)
    buf = bytearray()
    buf += b"GGUF"
    buf += struct.pack("<I", 3)
    buf += struct.pack("<Q", 0)
    buf += struct.pack("<Q", len(kv))
    for k, v in kv.items():
        kb = str(k).encode("utf-8")
        buf += struct.pack("<Q", len(kb)) + kb
        if isinstance(v, int) and not isinstance(v, bool):
            buf += struct.pack("<I", 4)
            buf += struct.pack("<I", int(v))
        else:
            vb = str(v).encode("utf-8")
            buf += struct.pack("<I", 8)
            buf += struct.pack("<Q", len(vb)) + vb
    buf += b"\x00" * max(0, int(pad_bytes))
    path.write_bytes(bytes(buf))
    return path


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    h.update(path.read_bytes())
    return h.hexdigest()


class _StubEngine:
    def __init__(self, *, running: bool = True, model_id: str = "qwen4moe") -> None:
        self._running = running
        self.model_id = model_id
        self.info: Dict[str, Any] = {}

    @property
    def is_running(self) -> bool:
        return self._running

    def health(self) -> Dict[str, Any]:
        return {"running": self._running, "model": self.model_id}

    def close(self) -> None:
        self._running = False


class TestP03MixedFolderTerminalAndHy4LiteralMetadata(unittest.TestCase):
    """P0-3: Terminal explicit incomplete Qwen4 split, companion exclusion, and Hy4 literal metadata."""

    def test_p03_mixed_folder_explicit_incomplete_qwen4_terminal_and_neutral_companion_excluded(self) -> None:
        with tempfile.TemporaryDirectory(prefix="maya-r5-p03-mixed-") as td:
            root = Path(td)
            repo = root / "repo"
            repo.mkdir()
            d_mixed = root / "models" / "mixed-q4"
            # Incomplete GSQ-RCO-IQ2_S split (1 of 2) + neutral table-A.gguf (no general.type!)
            # + complete valid UD-Q4_K_M split (1 of 2 and 2 of 2) in the SAME folder D.
            part_a1 = _write_gguf(
                d_mixed / "Qwen4-35B-A3B-GSQ-RCO-IQ2_S-00001-of-00002.gguf",
                {"general.architecture": "qwen4exp", "general.name": "Qwen4-35B-A3B"},
            )
            neutral_ple = _write_gguf(
                d_mixed / "table-A.gguf",
                {"general.architecture": "qwen4exp"},
            )
            _write_gguf(
                d_mixed / "Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf",
                {"general.architecture": "qwen4exp", "general.name": "Qwen4-35B-A3B"},
            )
            _write_gguf(
                d_mixed / "Qwen4-35B-A3B-UD-Q4_K_M-00002-of-00002.gguf",
                {"general.architecture": "qwen4exp", "general.name": "Qwen4-35B-A3B"},
            )
            pack_dir = root / "packs" / "qwen4-pack"
            pack_dir.mkdir(parents=True)
            (pack_dir / "sources.json").write_text(json.dumps({"model_dir": str(d_mixed)}), encoding="utf-8")

            # Case 1: Explicit --model A --ple P alongside installer.model_dir=D and pack pointing to D.
            cfg = repo / "maya-qwen4moe.json"
            raw_bytes = json.dumps({
                "exe": "build/maya-qwen4moe",
                "backend": "cuda",
                "gpu": [0],
                "pack": str(pack_dir),
                "args": ["--model", str(part_a1), "--ple", str(neutral_ple)],
                "installer": {"family": "qwen4moe", "model_dir": str(d_mixed), "quant": "GSQ-RCO-IQ2_S"},
            }).encode("utf-8")
            cfg.write_bytes(raw_bytes)
            paths1 = maya_paths.resolve_paths(data_dir=root / "v2-mixed-1")
            imp1 = legacy_upgrade.import_legacy_repo(repo, paths1, active_config=cfg)
            self.assertEqual(imp1.linked_models, [], "must NOT substitute B or P for explicit incomplete A!")
            self.assertTrue(imp1.active_config_failed)
            self.assertEqual(len(imp1.skipped_configs), 1)
            self.assertEqual(imp1.skipped_configs[0]["sub_reason"], "qwen4_missing_final_shard")
            self.assertEqual(imp1.missing_weight_warnings[0]["reason_code"], "unsupported_config")
            self.assertEqual(imp1.missing_weight_warnings[0]["sub_reason"], "qwen4_missing_final_shard")
            self.assertIn(legacy_upgrade.QWEN4_MISSING_FINAL_SHARD_COPY, imp1.missing_weight_warnings[0]["message"])
            self.assertFalse((paths1.config_dir / "selected_model.json").exists())
            self.assertEqual(list(paths1.managed_configs_dir.glob("*.json")), [])
            self.assertEqual(cfg.read_bytes(), raw_bytes)

            # Case 2: Top-level model_dir=D + explicit --model A --ple P must ALSO keep A terminal!
            repo_top = root / "repo-top-dir"
            repo_top.mkdir()
            cfg_top = repo_top / "maya-qwen4moe.json"
            cfg_top.write_text(
                json.dumps({
                    "exe": "build/maya-qwen4moe",
                    "model_dir": str(d_mixed),
                    "args": ["--model", str(part_a1), "--ple", str(neutral_ple)],
                    "installer": {"family": "qwen4moe"},
                }),
                encoding="utf-8",
            )
            paths2 = maya_paths.resolve_paths(data_dir=root / "v2-mixed-2")
            imp2 = legacy_upgrade.import_legacy_repo(repo_top, paths2, active_config=cfg_top)
            self.assertEqual(imp2.linked_models, [])
            self.assertTrue(imp2.active_config_failed)
            self.assertEqual(imp2.skipped_configs[0]["sub_reason"], "qwen4_missing_final_shard")

            # Case 3: Directory-only model_dir=D_only_ap containing ONLY incomplete A and neutral table-A.gguf
            # (with general.architecture=qwen4exp and NO general.type) passed via --ple (absolute and relative).
            d_only_ap = root / "models" / "only-ap"
            _write_gguf(
                d_only_ap / "Qwen4-35B-A3B-GSQ-RCO-IQ2_S-00001-of-00002.gguf",
                {"general.architecture": "qwen4exp", "general.name": "Qwen4-35B-A3B"},
            )
            ple_neutral_2 = _write_gguf(
                d_only_ap / "table-A.gguf",
                {"general.architecture": "qwen4exp"},
            )
            for label, ple_arg in (("abs", str(ple_neutral_2)), ("rel", "table-A.gguf")):
                with self.subTest(ple_form=label):
                    repo_ap = root / f"repo-ap-{label}"
                    repo_ap.mkdir()
                    cfg_ap = repo_ap / "maya-qwen4moe.json"
                    cfg_ap.write_text(
                        json.dumps({
                            "exe": "build/maya-qwen4moe",
                            "model_dir": str(d_only_ap),
                            "args": ["--ple", ple_arg],
                            "installer": {"family": "qwen4moe"},
                        }),
                        encoding="utf-8",
                    )
                    imp_ap = legacy_upgrade.import_legacy_repo(
                        repo_ap,
                        maya_paths.resolve_paths(data_dir=root / f"v2-ap-{label}"),
                        active_config=cfg_ap,
                    )
                    self.assertEqual(
                        imp_ap.linked_models,
                        [],
                        f"neutral companion table-A.gguf ({label}) was wrongly picked as primary!",
                    )
                    self.assertTrue(imp_ap.active_config_failed)
                    self.assertEqual(imp_ap.skipped_configs[0]["sub_reason"], "qwen4_missing_final_shard")

    def test_p03_hy4_literal_metadata_case_padding_and_wrong_type_dfly2(self) -> None:
        with tempfile.TemporaryDirectory(prefix="maya-r5-p03-hy4-") as td:
            root = Path(td)

            def _run_hy4_case(
                case_name: str,
                sibling_files: Sequence[Tuple[str, Dict[str, Any]]],
                *,
                with_pack_ref: Optional[str] = None,
            ) -> legacy_upgrade.LegacyImportResult:
                repo = root / f"repo-{case_name}"
                repo.mkdir()
                mdir = root / "models" / case_name
                main_g = _write_gguf(
                    mdir / "Hy4.1-Flash.gguf",
                    {"general.architecture": "hy_v4_flash", "general.type": "model"},
                )
                for fname, meta in sibling_files:
                    _write_gguf(mdir / fname, meta)
                cfg_obj: Dict[str, Any] = {
                    "exe": "build/maya-hy4",
                    "args": ["--model", str(main_g), "--dfly2"],
                    "installer": {"family": "hy4"},
                }
                if with_pack_ref is not None:
                    pdir = root / "packs" / case_name
                    pdir.mkdir(parents=True)
                    (pdir / "hy4.txt").write_text(f"model_dir {mdir}\ndfly_layers 4\n", encoding="utf-8")
                    (pdir / "tensors.txt").write_text(f"file 0 {with_pack_ref}\n", encoding="utf-8")
                    cfg_obj["pack"] = str(pdir)
                cfg = repo / "maya-hy4.json"
                cfg.write_text(json.dumps(cfg_obj), encoding="utf-8")
                return legacy_upgrade.import_legacy_repo(
                    repo,
                    maya_paths.resolve_paths(data_dir=root / f"v2-{case_name}"),
                    active_config=cfg,
                )

            # 1) Wrong-case architecture "HY_V4_FLASH_DFLY" -> REJECTED!
            r_upper_arch = _run_hy4_case(
                "upper-arch",
                [("hy4-draft.dfly2", {"general.type": "drafter", "general.architecture": "HY_V4_FLASH_DFLY"})],
            )
            self.assertEqual(r_upper_arch.linked_models, [])
            self.assertTrue(r_upper_arch.active_config_failed)
            self.assertEqual(r_upper_arch.skipped_configs[0]["sub_reason"], "unsupported_drafter_format")

            # 2) Whitespace-padded architecture " hy_v4_flash_dfly " -> REJECTED!
            r_pad_arch = _run_hy4_case(
                "pad-arch",
                [("custom.gguf", {"general.type": "drafter", "general.architecture": " hy_v4_flash_dfly "})],
            )
            self.assertEqual(r_pad_arch.linked_models, [])
            self.assertTrue(r_pad_arch.active_config_failed)
            self.assertEqual(r_pad_arch.skipped_configs[0]["sub_reason"], "unsupported_drafter_format")

            # 3) Wrong-case / padded general.type ("DRAFTER" / " drafter ") -> REJECTED!
            for lbl, bad_type in (("upper-type", "DRAFTER"), ("pad-type", " drafter ")):
                r_bad_t = _run_hy4_case(
                    lbl,
                    [("custom.gguf", {"general.type": bad_type, "general.architecture": "hy_v4_flash_dfly"})],
                )
                self.assertEqual(r_bad_t.linked_models, [], lbl)
                self.assertTrue(r_bad_t.active_config_failed, lbl)
                self.assertEqual(r_bad_t.skipped_configs[0]["sub_reason"], "unsupported_drafter_format", lbl)

            # 4) Lone .dfly2 sibling declaring general.type="model" -> explicitly REJECTED (NOT silently skipped)!
            r_model_dfly = _run_hy4_case(
                "model-dfly2",
                [("lone.dfly2", {"general.type": "model", "general.architecture": "hy_v4_flash"})],
            )
            self.assertEqual(r_model_dfly.linked_models, [])
            self.assertTrue(r_model_dfly.active_config_failed)
            self.assertEqual(r_model_dfly.skipped_configs[0]["sub_reason"], "unsupported_drafter_format")
            self.assertEqual(r_model_dfly.missing_weight_warnings[0]["params"].get("file"), "lone.dfly2")

            # 5) Pack metadata pointing to wrong-case architecture -> REJECTED!
            r_pack_upper = _run_hy4_case(
                "pack-upper",
                [("pack-draft.dfly2", {"general.type": "drafter", "general.architecture": "HY_V4_FLASH_DFLY"})],
                with_pack_ref="pack-draft.dfly2",
            )
            self.assertEqual(r_pack_upper.linked_models, [])
            self.assertTrue(r_pack_upper.active_config_failed)
            self.assertEqual(r_pack_upper.skipped_configs[0]["sub_reason"], "unsupported_drafter_format")

            # 6) Exact literal general.type="drafter" and general.architecture="hy_v4_flash_dfly" -> ACCEPTED!
            r_exact = _run_hy4_case(
                "literal-ok",
                [("exact.dfly2", {"general.type": "drafter", "general.architecture": "hy_v4_flash_dfly"})],
            )
            self.assertEqual(r_exact.skipped_configs, [])
            self.assertEqual(len(r_exact.linked_models), 1)
            self.assertEqual(Path(r_exact.linked_models[0]["companions"]["drafter"]).name, "exact.dfly2")


class TestP11UnqualifiedSecondLaunchAndServeConfigStrictness(unittest.TestCase):
    """P1-1: Plain unqualified second launch honors refusals; serve --config enforces strict companions."""

    def test_p11_unqualified_second_launch_honors_hip_refusal_until_explicit_or_repaired(self) -> None:
        with tempfile.TemporaryDirectory(prefix="maya-r5-p11-hip-") as td:
            root = Path(td)
            repo = root / "repo"
            repo.mkdir()
            fake_bin = root / "maya-core"
            fake_bin.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
            fake_bin.chmod(0o755)
            q4 = _write_gguf(root / "models" / "Qwen4-35B-A3B.gguf", {"general.architecture": "qwen4exp"})
            (repo / "maya-qwen4moe.json").write_text(
                json.dumps({
                    "exe": "build/maya-qwen4moe",
                    "backend": "cuda",
                    "args": ["--model", str(q4)],
                    "installer": {"family": "qwen4moe"},
                }),
                encoding="utf-8",
            )
            paths = maya_paths.resolve_paths(data_dir=root / "v2-data")
            verified = launch.VerifiedInstallation(
                version="2.0.0",
                release_dir=root,
                core_binary=fake_bin,
                packs=("cuda", "hip"),
                modules=("qwen4moe",),
                active_modules_dir=None,
                release_key="rel-200",
            )

            with mock.patch.object(launch, "verify_active_installation", return_value=verified):
                # Launch 1: Request HIP on CUDA-only repo -> refused and persisted.
                out1 = launch.run_launch(
                    paths=paths,
                    host="127.0.0.1",
                    port=_free_tcp_port(),
                    backend="hip",
                    open_browser=False,
                    headless=True,
                    production=False,
                    probe_binary=False,
                    repo_root=repo,
                    block=False,
                )
                self.assertFalse(out1.ok)
                self.assertIn("hip", out1.error.lower())
                blk1 = legacy_upgrade.read_blocked_selection(paths)
                self.assertIsNotNone(blk1)
                self.assertEqual(blk1["backend"], "hip")
                self.assertFalse((paths.config_dir / "selected_model.json").exists())

                # Launch 2: Plain UNQUALIFIED maya launch (no backend, no config, no model) MUST stay refused!
                out2 = launch.run_launch(
                    paths=paths,
                    host="127.0.0.1",
                    port=_free_tcp_port(),
                    open_browser=False,
                    headless=True,
                    production=False,
                    probe_binary=False,
                    repo_root=repo,
                    block=False,
                )
                self.assertFalse(out2.ok, "plain unqualified second launch reversed HIP refusal!")
                self.assertIn("hip", out2.error.lower())
                self.assertFalse((paths.config_dir / "selected_model.json").exists())
                self.assertIsNotNone(legacy_upgrade.read_blocked_selection(paths))

                # Launch 2b: Plain unqualified launch with no repo_root arg also stays refused!
                out2b = launch.run_launch(
                    paths=paths,
                    host="127.0.0.1",
                    port=_free_tcp_port(),
                    open_browser=False,
                    headless=True,
                    production=False,
                    probe_binary=False,
                    block=False,
                )
                self.assertFalse(out2b.ok)
                self.assertFalse((paths.config_dir / "selected_model.json").exists())

                # Explicit --model qwen4moe selection is honored cleanly!
                out_exp = launch.run_launch(
                    paths=paths,
                    host="127.0.0.1",
                    port=_free_tcp_port(),
                    model_id="qwen4moe",
                    dry_run=True,
                    open_browser=False,
                    headless=True,
                    production=False,
                    probe_binary=False,
                )
                self.assertTrue(out_exp.ok, out_exp.error)

                # Verified repair: add valid HIP legacy config -> plain launch now links HIP and clears block!
                (repo / "maya-qwen4-hip.json").write_text(
                    json.dumps({
                        "exe": "build/maya-qwen4moe",
                        "backend": "hip",
                        "args": ["--model", str(q4)],
                        "installer": {"family": "qwen4moe"},
                    }),
                    encoding="utf-8",
                )

                def _ok_factory(**kwargs: Any) -> Tuple[Any, Any, Any, Any]:
                    eng = _StubEngine(running=True, model_id="qwen4moe")
                    srv = serve.create_server(
                        eng,
                        host=kwargs["host"],
                        port=kwargs["port"],
                        model_id="qwen4moe",
                        enable_web_ui=True,
                        configs_dir=paths.managed_configs_dir,
                        settings_file=paths.settings_file,
                        models_dir=paths.models_dir,
                        library_file=paths.library_file,
                        data_dir=paths.data_dir,
                        lazy_load=False,
                        instance_token=kwargs.get("instance_token"),
                        release_key=kwargs.get("release_key"),
                        maya_version=kwargs.get("maya_version"),
                        active_config_file=kwargs.get("active_config_file"),
                        production=False,
                    )
                    return srv, eng, None, None

                with mock.patch.object(cli, "create_unified_runtime_server", side_effect=_ok_factory):
                    out3 = launch.run_launch(
                        paths=paths,
                        host="127.0.0.1",
                        port=_free_tcp_port(),
                        open_browser=False,
                        headless=True,
                        production=False,
                        probe_binary=False,
                        repo_root=repo,
                        on_server_ready=lambda _s, _u, _l: None,
                    )
                self.assertTrue(out3.ok, out3.error)
                self.assertIsNone(legacy_upgrade.read_blocked_selection(paths))
                sel_doc = json.loads((paths.config_dir / "selected_model.json").read_text(encoding="utf-8"))
                sel_cfg = config_store.read_config(paths.managed_configs_dir / sel_doc["config_file"], strict_scope=True).config
                self.assertEqual(sel_cfg.get("backend"), "hip")

    def test_p11_first_explicit_missing_config_persists_and_blocks_unqualified_second_launch(self) -> None:
        with tempfile.TemporaryDirectory(prefix="maya-r5-p11-miss-") as td:
            root = Path(td)
            repo = root / "repo"
            repo.mkdir()
            fake_bin = root / "maya-core"
            fake_bin.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
            fake_bin.chmod(0o755)
            w_a = _write_gguf(root / "models" / "Qwen4-A.gguf", {"general.architecture": "qwen4exp"})
            w_b = _write_gguf(root / "models" / "Hy4-B.gguf", {"general.architecture": "hy_v4_flash"})
            cfg_a = repo / "maya-A.json"  # Missing on first invocation!
            cfg_b = repo / "maya-B.json"
            cfg_b.write_text(
                json.dumps({
                    "exe": "build/maya-hy4",
                    "backend": "cuda",
                    "args": ["--model", str(w_b)],
                    "installer": {"family": "hy4"},
                }),
                encoding="utf-8",
            )
            paths = maya_paths.resolve_paths(data_dir=root / "v2-data")
            verified = launch.VerifiedInstallation(
                version="2.0.0",
                release_dir=root,
                core_binary=fake_bin,
                packs=("cuda",),
                modules=("qwen4moe", "hy4"),
                active_modules_dir=None,
                release_key="rel-200",
            )

            # Invocation 1: First-time maya.py --config A (missing A, valid B, no prior plan).
            with mock.patch.object(legacy_upgrade, "serve_standby_ui_until_stopped", return_value=0):
                rc1 = legacy_upgrade.run_maya_py_handoff(
                    ["--yes", "--no-probe", "--allow-dry-run-index", "--config", str(cfg_a)],
                    repo_root=repo,
                    paths=paths,
                    block=False,
                    say_fn=lambda _m: None,
                    warn_fn=lambda _m: None,
                )
            self.assertEqual(rc1, 0)
            self.assertFalse((paths.config_dir / "selected_model.json").exists())
            blk = legacy_upgrade.read_blocked_selection(paths)
            self.assertIsNotNone(blk)
            self.assertEqual(Path(blk["active_config"]).name, "maya-A.json")
            marker = json.loads(legacy_upgrade.upgrade_import_marker_path(paths).read_text(encoding="utf-8"))
            self.assertEqual(marker["status"], "failed")
            self.assertEqual(Path(marker["active_config"]).name, "maya-A.json")

            # Invocation 2: Plain UNQUALIFIED maya launch MUST stay refused and NEVER select B!
            with mock.patch.object(launch, "verify_active_installation", return_value=verified):
                out2 = launch.run_launch(
                    paths=paths,
                    host="127.0.0.1",
                    port=_free_tcp_port(),
                    open_browser=False,
                    headless=True,
                    production=False,
                    probe_binary=False,
                    repo_root=repo,
                    block=False,
                )
            self.assertFalse(out2.ok, "plain unqualified second launch silently picked B after missing --config A!")
            self.assertFalse((paths.config_dir / "selected_model.json").exists())
            self.assertIsNotNone(legacy_upgrade.read_blocked_selection(paths))

            # Invocation 3: Repair maya-A.json on disk -> plain unqualified launch now selects A and clears block!
            cfg_a.write_text(
                json.dumps({
                    "exe": "build/maya-qwen4moe",
                    "backend": "cuda",
                    "args": ["--model", str(w_a)],
                    "installer": {"family": "qwen4moe"},
                }),
                encoding="utf-8",
            )

            def _ok_factory_a(**kwargs: Any) -> Tuple[Any, Any, Any, Any]:
                eng = _StubEngine(running=True, model_id="qwen4moe")
                srv = serve.create_server(
                    eng,
                    host=kwargs["host"],
                    port=kwargs["port"],
                    model_id="qwen4moe",
                    enable_web_ui=True,
                    configs_dir=paths.managed_configs_dir,
                    settings_file=paths.settings_file,
                    models_dir=paths.models_dir,
                    library_file=paths.library_file,
                    data_dir=paths.data_dir,
                    lazy_load=False,
                    instance_token=kwargs.get("instance_token"),
                    release_key=kwargs.get("release_key"),
                    maya_version=kwargs.get("maya_version"),
                    active_config_file=kwargs.get("active_config_file"),
                    production=False,
                )
                return srv, eng, None, None

            with (
                mock.patch.object(launch, "verify_active_installation", return_value=verified),
                mock.patch.object(cli, "create_unified_runtime_server", side_effect=_ok_factory_a),
            ):
                out3 = launch.run_launch(
                    paths=paths,
                    host="127.0.0.1",
                    port=_free_tcp_port(),
                    open_browser=False,
                    headless=True,
                    production=False,
                    probe_binary=False,
                    repo_root=repo,
                    on_server_ready=lambda _s, _u, _l: None,
                )
            self.assertTrue(out3.ok, out3.error)
            self.assertIsNone(legacy_upgrade.read_blocked_selection(paths))
            sel_doc = json.loads((paths.config_dir / "selected_model.json").read_text(encoding="utf-8"))
            self.assertEqual(sel_doc["model_id"], "qwen4moe")
            marker_done = json.loads(legacy_upgrade.upgrade_import_marker_path(paths).read_text(encoding="utf-8"))
            self.assertEqual(marker_done["status"], "complete")

    def test_p11_serve_config_rejects_missing_mtp_companion(self) -> None:
        with tempfile.TemporaryDirectory(prefix="maya-r5-p11-serve-") as td:
            root = Path(td)
            data_dir = root / "v2-data"
            paths = maya_paths.resolve_paths(data_dir=data_dir)
            paths.ensure_dirs()
            fake_bin = root / ("maya-core.exe" if os.name == "nt" else "maya-core")
            fake_bin.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
            fake_bin.chmod(0o755)
            q4 = _write_gguf(root / "models" / "Qwen4-35B-A3B.gguf", {"general.architecture": "qwen4exp"})
            missing_mtp = root / "models" / "missing-B.gguf"

            for variant, cfg_payload in (
                (
                    "args_mtp",
                    {
                        "schema": 1,
                        "model_id": "qwen4moe",
                        "model_path": str(q4),
                        "backend": "cuda",
                        "gpus": [0],
                        "args": ["--mtp", str(missing_mtp)],
                    },
                ),
                (
                    "settings_mtp",
                    {
                        "schema": 1,
                        "model_id": "qwen4moe",
                        "model_path": str(q4),
                        "backend": "cuda",
                        "gpus": [0],
                        "settings": {"mtp": str(missing_mtp)},
                    },
                ),
            ):
                with self.subTest(variant=variant):
                    cfg_path = root / f"saved-{variant}.json"
                    legacy_upgrade._write_private_json(cfg_path, cfg_payload)

                    # 1) build_plan for serve --config fails closed!
                    with self.assertRaises(ValueError) as cm_plan:
                        cli.build_plan(
                            ["serve", "--config", str(cfg_path)],
                            paths=paths,
                            core_bin=fake_bin,
                            allow_dev_binary=True,
                        )
                    self.assertIn("missing-B.gguf", str(cm_plan.exception))

                    # 2) Direct create_unified_runtime_server with saved config fails closed!
                    opts_s: Dict[str, Any] = {}
                    extra_s = cli._merge_saved_config_into_opts(opts_s, cfg_payload)
                    with self.assertRaises(ValueError) as cm_srv:
                        cli.create_unified_runtime_server(
                            core_path=fake_bin,
                            opts=opts_s,
                            paths=paths,
                            host="127.0.0.1",
                            port=_free_tcp_port(),
                            extra_engine_args=extra_s,
                            lazy_load=True,
                            active_config_file=cfg_path.name,
                            active_config_doc=cfg_payload,
                            production=False,
                        )
                    self.assertIn("missing-B.gguf", str(cm_srv.exception))

                    # 3) Real cli.main(['serve', '--config', ...]) fails closed before starting engine!
                    err_buf = io.StringIO()
                    out_buf = io.StringIO()
                    with redirect_stdout(out_buf), redirect_stderr(err_buf):
                        rc = cli.main([
                            "--data-dir",
                            str(data_dir),
                            "serve",
                            "--allow-dev-binary",
                            "--core-bin",
                            str(fake_bin),
                            "--lazy-load",
                            "--config",
                            str(cfg_path),
                        ])
                    self.assertEqual(rc, 2)
                    self.assertIn("missing-B.gguf", err_buf.getvalue())

            # Once B.gguf exists as a valid GGUF, serve --config plan succeeds cleanly!
            _write_gguf(missing_mtp, {"general.architecture": "qwen4exp"})
            plan_ok = cli.build_plan(
                ["serve", "--config", str(root / "saved-args_mtp.json")],
                paths=paths,
                core_bin=fake_bin,
                allow_dev_binary=True,
            )
            self.assertIn("--mtp", plan_ok["engine_command"])
            self.assertIn(str(missing_mtp), plan_ok["engine_command"])


class TestP12UnavailableRootCaseDistinctAndEmptyRetiredPlan(unittest.TestCase):
    """P1-2: Unavailable root retention, POSIX case-distinct sources, and non-empty completion."""

    def test_p12_unavailable_root_kept_pending_when_launching_from_root_b(self) -> None:
        with tempfile.TemporaryDirectory(prefix="maya-r5-p12-unavail-") as td:
            root = Path(td)
            root_a = root / "mount-A"
            root_a.mkdir()
            root_b = root / "repo-B"
            root_b.mkdir()
            w_a = _write_gguf(root / "models" / "Qwen4-A.gguf", {"general.architecture": "qwen4exp"})
            w_b = _write_gguf(root / "models" / "Hy4-B.gguf", {"general.architecture": "hy_v4_flash"})
            cfg_b = root_b / "maya-hy4.json"
            cfg_b.write_text(
                json.dumps({
                    "exe": "build/maya-hy4",
                    "backend": "cuda",
                    "args": ["--model", str(w_b)],
                    "installer": {"family": "hy4"},
                }),
                encoding="utf-8",
            )
            paths = maya_paths.resolve_paths(data_dir=root / "v2-data")
            paths.ensure_dirs()
            marker_p = legacy_upgrade.upgrade_import_marker_path(paths)
            seed_plan = {
                "schema": 2,
                "status": "in_progress",
                "source_root": str(root_a.resolve()),
                "repo_root": str(root_a.resolve()),
                "active_config": str((root_a / "maya-qwen4moe.json").resolve()),
                "plan": [
                    {
                        "config_file": "maya-qwen4moe.json",
                        "model_id": "qwen4moe",
                        "managed_config": "qwen4moe.json",
                        "library_id": "qwen4moe",
                        "file_identity": [str(w_a.resolve())],
                    }
                ],
            }
            legacy_upgrade._write_private_json(marker_p, seed_plan)
            seed_bytes = marker_p.read_bytes()

            # Unmount / remove root A!
            shutil.rmtree(root_a)
            self.assertFalse(root_a.exists())

            fake_bin = root / "maya-core"
            fake_bin.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
            fake_bin.chmod(0o755)
            verified = launch.VerifiedInstallation(
                version="2.0.0",
                release_dir=root,
                core_binary=fake_bin,
                packs=("cuda",),
                modules=("qwen4moe", "hy4"),
                active_modules_dir=None,
                release_key="rel-200",
            )

            # 1) Launching from root B must refuse and keep root A's pending marker untouched!
            with mock.patch.object(launch, "verify_active_installation", return_value=verified):
                out_b = launch.run_launch(
                    paths=paths,
                    host="127.0.0.1",
                    port=_free_tcp_port(),
                    open_browser=False,
                    headless=True,
                    production=False,
                    probe_binary=False,
                    repo_root=root_b,
                    block=False,
                )
            self.assertFalse(out_b.ok)
            self.assertIn("unavailable", out_b.error.lower())
            self.assertEqual(marker_p.read_bytes(), seed_bytes, "root A pending marker was overwritten by B!")
            self.assertFalse((paths.config_dir / "selected_model.json").exists())

            # 2) Direct import_legacy_repo(root_b, paths) must ALSO refuse to overwrite root A's marker!
            imp_b = legacy_upgrade.import_legacy_repo(root_b, paths, active_config=cfg_b)
            self.assertTrue(imp_b.active_config_failed)
            self.assertEqual(imp_b.active_selection_status, "pending_other_root")
            self.assertEqual(imp_b.linked_models, [])
            self.assertEqual(marker_p.read_bytes(), seed_bytes)
            self.assertFalse((paths.config_dir / "selected_model.json").exists())

    def test_p12_posix_case_distinct_sources_preserved_independently(self) -> None:
        if os.name == "nt":
            self.skipTest("case-distinct POSIX filename test applies to case-sensitive filesystems")
        with tempfile.TemporaryDirectory(prefix="maya-r5-p12-case-") as td:
            root = Path(td)
            repo = root / "repo"
            repo.mkdir()
            probe_upper = repo / "maya-A.json"
            probe_lower = repo / "maya-a.json"
            w_upper = _write_gguf(root / "models" / "Qwen4-Upper.gguf", {"general.architecture": "qwen4exp"}, pad_bytes=32)
            w_lower = _write_gguf(root / "models" / "Hy4-Lower.gguf", {"general.architecture": "hy_v4_flash"}, pad_bytes=64)
            probe_upper.write_text(
                json.dumps({"exe": "build/maya-qwen4moe", "args": ["--model", str(w_upper)], "installer": {"family": "qwen4moe"}}),
                encoding="utf-8",
            )
            probe_lower.write_text(
                json.dumps({"exe": "build/maya-hy4", "args": ["--model", str(w_lower)], "installer": {"family": "hy4"}}),
                encoding="utf-8",
            )
            if probe_upper.stat().st_ino == probe_lower.stat().st_ino:
                self.skipTest("temp filesystem is case-insensitive")

            paths = maya_paths.resolve_paths(data_dir=root / "v2-data")
            paths.ensure_dirs()
            marker_p = legacy_upgrade.upgrade_import_marker_path(paths)
            obl_upper = {
                "config_file": "maya-A.json",
                "model_id": "qwen4moe",
                "managed_config": "qwen4moe.json",
                "library_id": "qwen4moe",
                "file_identity": [str(w_upper.resolve())],
            }
            obl_lower = {
                "config_file": "maya-a.json",
                "model_id": "hy4",
                "managed_config": "hy4.json",
                "library_id": "hy4",
                "file_identity": [str(w_lower.resolve())],
            }
            legacy_upgrade._write_private_json(
                marker_p,
                {
                    "schema": 2,
                    "status": "in_progress",
                    "source_root": str(repo.resolve()),
                    "repo_root": str(repo.resolve()),
                    "active_config": str(probe_upper.resolve()),
                    "plan": [obl_upper, obl_lower],
                },
            )

            # Remove maya-a.json while keeping maya-A.json before replay!
            saved_lower_bytes = probe_lower.read_bytes()
            probe_lower.unlink()

            imp1 = legacy_upgrade.import_legacy_repo(repo, paths)
            marker1 = json.loads(marker_p.read_text(encoding="utf-8"))
            self.assertEqual(
                marker1["status"],
                "failed",
                "case-distinct maya-A.json collapsed missing maya-a.json obligation into complete!",
            )
            plan_cfgs = {r["config_file"] for r in marker1["plan"]}
            self.assertEqual(plan_cfgs, {"maya-A.json", "maya-a.json"})
            self.assertTrue(
                any(f["config_file"] == "maya-a.json" and f["sub_reason"] == "missing_source" for f in marker1["failed_targets"])
            )

            # Restore maya-a.json and replay -> both reconcile cleanly!
            probe_lower.write_bytes(saved_lower_bytes)
            imp2 = legacy_upgrade.import_legacy_repo(repo, paths)
            self.assertEqual(len(imp2.linked_models), 2)
            marker2 = json.loads(marker_p.read_text(encoding="utf-8"))
            self.assertEqual(marker2["status"], "complete")
            self.assertEqual({r["config_file"] for r in marker2["plan"]}, {"maya-A.json", "maya-a.json"})

    def test_p12_single_retired_config_first_import_never_marks_empty_complete_and_docs_match(self) -> None:
        with tempfile.TemporaryDirectory(prefix="maya-r5-p12-ret-") as td:
            root = Path(td)
            repo = root / "repo"
            repo.mkdir()
            cfg_ret = repo / "maya-ling.json"
            cfg_ret.write_text(
                json.dumps({
                    "exe": "build/maya-ling",
                    "backend": "cuda",
                    "args": ["--model", str(root / "models" / "ling.gguf")],
                    "installer": {"family": "ling"},
                }),
                encoding="utf-8",
            )
            paths = maya_paths.resolve_paths(data_dir=root / "v2-ret-only")
            imp = legacy_upgrade.import_legacy_repo(repo, paths, active_config=cfg_ret)
            self.assertTrue(imp.active_is_retired)
            self.assertEqual(imp.linked_models, [])
            self.assertIsNotNone(legacy_upgrade.read_blocked_selection(paths))
            marker_p = legacy_upgrade.upgrade_import_marker_path(paths)
            marker = json.loads(marker_p.read_text(encoding="utf-8"))
            self.assertNotEqual(marker["status"], "complete", "empty retired first plan must NEVER be marked complete!")
            self.assertEqual(marker["status"], "failed")
            self.assertEqual(marker["plan"], [])
            self.assertEqual(marker["linked_count"], 0)
            self.assertTrue(any(f.get("sub_reason") == "retired_model" for f in marker.get("failed_targets", [])))

        doc_txt = (REPO_ROOT / "docs" / "LEGACY_MODELS.md").read_text(encoding="utf-8")
        self.assertIn("unavailable or unmounted", doc_txt)
        self.assertIn("case-sensitive on POSIX", doc_txt)
        self.assertIn("verified_revisions", doc_txt)
        self.assertIn("non-empty reconciled plan", doc_txt)
        self.assertIn("blocked_selection.json", doc_txt)
        self.assertNotIn("\u2013", doc_txt)
        self.assertNotIn("\u2014", doc_txt)


class TestR31MtpExtensionScreeningScopedToSelectedSource(unittest.TestCase):
    """R3-1: Stale mtp_path=old.safetensors must not override explicit CLI --mtp B."""

    def test_r31_stale_safetensors_mtp_path_ignored_for_missing_and_valid_cli_mtp(self) -> None:
        with tempfile.TemporaryDirectory(prefix="maya-r5-r31-") as td:
            root = Path(td)
            q4 = _write_gguf(root / "models" / "Qwen4-35B-A3B.gguf", {"general.architecture": "qwen4exp"})
            stale_st = root / "models" / "old.safetensors"
            stale_st.write_bytes(b"stale-safetensors-bytes")
            missing_b = root / "models" / "missing-B.gguf"
            valid_b = _write_gguf(root / "models" / "valid-B.gguf", {"general.architecture": "qwen4exp"})

            # (a) Missing explicit --mtp B + stale mtp_path=old.safetensors -> missing_companion for B!
            repo_miss = root / "repo-miss"
            repo_miss.mkdir()
            cfg_miss = repo_miss / "maya-qwen4moe.json"
            cfg_miss.write_text(
                json.dumps({
                    "exe": "build/maya-qwen4moe",
                    "mtp_path": str(stale_st),
                    "args": ["--model", str(q4), "--mtp", str(missing_b)],
                    "installer": {"family": "qwen4moe"},
                }),
                encoding="utf-8",
            )
            imp_miss = legacy_upgrade.import_legacy_repo(
                repo_miss,
                maya_paths.resolve_paths(data_dir=root / "v2-miss"),
                active_config=cfg_miss,
            )
            self.assertEqual(imp_miss.linked_models, [])
            self.assertTrue(imp_miss.active_config_failed)
            self.assertEqual(imp_miss.skipped_configs[0]["sub_reason"], "missing_companion")
            self.assertEqual(imp_miss.missing_weight_warnings[0]["params"].get("file"), "missing-B.gguf")
            self.assertNotIn("old.safetensors", imp_miss.missing_weight_warnings[0]["message"])

            # (b) Valid explicit --mtp B + stale mtp_path=old.safetensors -> links cleanly using B!
            repo_ok = root / "repo-ok"
            repo_ok.mkdir()
            cfg_ok = repo_ok / "maya-qwen4moe.json"
            cfg_ok.write_text(
                json.dumps({
                    "exe": "build/maya-qwen4moe",
                    "mtp_path": str(stale_st),
                    "args": ["--model", str(q4), "--mtp", str(valid_b)],
                    "installer": {"family": "qwen4moe"},
                }),
                encoding="utf-8",
            )
            paths_ok = maya_paths.resolve_paths(data_dir=root / "v2-ok")
            imp_ok = legacy_upgrade.import_legacy_repo(repo_ok, paths_ok, active_config=cfg_ok)
            self.assertEqual(imp_ok.skipped_configs, [])
            self.assertEqual(len(imp_ok.linked_models), 1)
            self.assertEqual(Path(imp_ok.linked_models[0]["companions"]["mtp"]).resolve(), valid_b.resolve())
            saved_doc = config_store.read_config(
                paths_ok.managed_configs_dir / imp_ok.active_config_file,
                strict_scope=True,
            ).config
            self.assertEqual(Path(saved_doc["settings"]["mtp"]).resolve(), valid_b.resolve())

            # (c) No explicit CLI --mtp + mtp_path=old.safetensors -> STILL rejected as unsupported_drafter_format!
            repo_fb = root / "repo-fb"
            repo_fb.mkdir()
            cfg_fb = repo_fb / "maya-qwen4moe.json"
            cfg_fb.write_text(
                json.dumps({
                    "exe": "build/maya-qwen4moe",
                    "mtp_path": str(stale_st),
                    "args": ["--model", str(q4)],
                    "installer": {"family": "qwen4moe"},
                }),
                encoding="utf-8",
            )
            imp_fb = legacy_upgrade.import_legacy_repo(
                repo_fb,
                maya_paths.resolve_paths(data_dir=root / "v2-fb"),
                active_config=cfg_fb,
            )
            self.assertEqual(imp_fb.linked_models, [])
            self.assertEqual(imp_fb.skipped_configs[0]["sub_reason"], "unsupported_drafter_format")
            self.assertEqual(imp_fb.missing_weight_warnings[0]["params"].get("file"), "old.safetensors")


class TestR51PreserveManagerBuiltLibraryMetadata(unittest.TestCase):
    """R5-1: Preserve manager-built library.json metadata on rightful-owner refresh."""

    def test_r51_manager_built_record_preserved_unchanged_refreshed_and_reconciled_on_change(self) -> None:
        with tempfile.TemporaryDirectory(prefix="maya-r5-r51-") as td:
            root = Path(td)
            y_dir = root / "models" / "y-approved"
            w_y = _write_gguf(y_dir / "Qwen4-Y.gguf", {"general.architecture": "qwen4exp"}, pad_bytes=128)
            (y_dir / ".gguf_file").write_text("Qwen4-Y.gguf\n", encoding="utf-8")
            sha_y = _sha256_file(w_y)

            # Build a real manager-owned library.json entry with approved_revisions + custom name + pointer!
            paths = maya_paths.resolve_paths(data_dir=root / "v2-data")
            paths.ensure_dirs()
            mgr = install_mgr.InstallManager(paths.data_dir, production=False)
            mgr_entry = mgr.import_model_dir(
                y_dir,
                model_id="qwen4moe",
                name="My Custom Approved Qwen4",
                approved_revisions={"Qwen4-Y.gguf": [sha_y]},
                require_complete_shards=True,
                commit=True,
            )
            self.assertEqual(mgr_entry["id"], "qwen4moe")
            self.assertEqual(mgr_entry["name"], "My Custom Approved Qwen4")
            self.assertTrue(mgr_entry.get("approved_revisions_checked"))
            self.assertEqual(mgr_entry.get("verified_revisions"), {"Qwen4-Y.gguf": sha_y})
            self.assertEqual(mgr_entry.get("gguf_file_pointer"), "Qwen4-Y.gguf")
            self.assertNotIn("primary_model_path", mgr_entry)
            self.assertNotIn("file_identity", mgr_entry)
            raw_lib_before = paths.library_file.read_bytes()

            # 1) Import Y from legacy source with NO companion changes -> library.json NOT spuriously rewritten!
            repo1 = root / "repo-unchanged"
            repo1.mkdir()
            cfg_y1 = repo1 / "maya-qwen4-y.json"
            cfg_y1.write_text(
                json.dumps({
                    "exe": "build/maya-qwen4moe",
                    "args": ["--model", str(w_y)],
                    "installer": {"family": "qwen4moe"},
                }),
                encoding="utf-8",
            )
            imp1 = legacy_upgrade.import_legacy_repo(repo1, paths, active_config=cfg_y1)
            self.assertEqual(len(imp1.linked_models), 1)
            self.assertEqual(imp1.linked_models[0]["library_id"], "qwen4moe")
            self.assertEqual(
                paths.library_file.read_bytes(),
                raw_lib_before,
                "unchanged manager-built library.json record was spuriously rewritten!",
            )
            doc_y1 = config_store.read_config(
                paths.managed_configs_dir / imp1.linked_models[0]["managed_config"],
                strict_scope=True,
            ).config
            self.assertTrue(launch._reverify_model_shards_on_reuse(doc_y1, paths))

            # 2) Import Y WITH companion update (--ple) alongside stale X claiming qwen4moe ->
            #    Y refreshes companion_files cleanly while preserving ALL manager-built fields!
            ple_y = _write_gguf(root / "companions" / "ple-y.gguf", {"general.architecture": "qwen4exp"}, pad_bytes=64)
            w_x = _write_gguf(root / "models" / "x-other" / "Qwen4-X.gguf", {"general.architecture": "qwen4exp"}, pad_bytes=96)
            paths2 = maya_paths.resolve_paths(data_dir=root / "v2-data-refresh")
            paths2.ensure_dirs()
            mgr2 = install_mgr.InstallManager(paths2.data_dir, production=False)
            mgr2.import_model_dir(
                y_dir,
                model_id="qwen4moe",
                name="My Custom Approved Qwen4",
                approved_revisions={"Qwen4-Y.gguf": [sha_y]},
                require_complete_shards=True,
                commit=True,
            )
            # Add custom unrelated metadata key to confirm arbitrary fields survive merge too!
            lib2_seed = json.loads(paths2.library_file.read_text(encoding="utf-8"))
            lib2_seed["models"]["qwen4moe"]["custom_audit_tag"] = "keep-me-intact"
            legacy_upgrade._write_private_json(paths2.library_file, lib2_seed)

            repo2 = root / "repo-refresh"
            repo2.mkdir()
            cfg_x2 = repo2 / "maya-qwen4-x.json"
            cfg_y2 = repo2 / "maya-qwen4-y.json"
            cfg_x2.write_text(
                json.dumps({"exe": "build/maya-qwen4moe", "args": ["--model", str(w_x)], "installer": {"family": "qwen4moe"}}),
                encoding="utf-8",
            )
            cfg_y2.write_text(
                json.dumps({
                    "exe": "build/maya-qwen4moe",
                    "args": ["--model", str(w_y), "--ple", str(ple_y)],
                    "installer": {"family": "qwen4moe"},
                }),
                encoding="utf-8",
            )
            (paths2.managed_configs_dir / "qwen4moe-x-stale.json").write_text(
                json.dumps({
                    "schema": 1,
                    "model_id": "qwen4moe",
                    "library_id": "qwen4moe",
                    "model_path": str(w_x.resolve()),
                    "file_identity": [str(w_x.resolve())],
                    "backend": "cuda",
                    "gpus": [0],
                    "installer": {"imported_from_legacy": True, "legacy_config_file": "maya-qwen4-x.json"},
                }),
                encoding="utf-8",
            )
            imp2 = legacy_upgrade.import_legacy_repo(repo2, paths2, active_config=cfg_y2)
            self.assertEqual(len(imp2.linked_models), 2)
            by_cfg = {m["config_file"]: m for m in imp2.linked_models}
            self.assertEqual(by_cfg["maya-qwen4-y.json"]["library_id"], "qwen4moe")
            self.assertNotEqual(by_cfg["maya-qwen4-x.json"]["library_id"], "qwen4moe")
            lib2_after = json.loads(paths2.library_file.read_text(encoding="utf-8"))["models"]
            y_rec = lib2_after["qwen4moe"]
            self.assertEqual(y_rec["name"], "My Custom Approved Qwen4")
            self.assertEqual(y_rec["verified_revisions"], {"Qwen4-Y.gguf": sha_y})
            self.assertTrue(y_rec["approved_revisions_checked"])
            self.assertEqual(y_rec["gguf_file_pointer"], "Qwen4-Y.gguf")
            self.assertEqual(y_rec["custom_audit_tag"], "keep-me-intact")
            self.assertEqual({c["kind"] for c in y_rec["companion_files"]}, {"ple"})
            self.assertEqual(y_rec["total_bytes"], w_y.stat().st_size + ple_y.stat().st_size)

            # Launch verification still enforces verified_revisions from the preserved library record!
            doc_y2 = config_store.read_config(
                paths2.managed_configs_dir / by_cfg["maya-qwen4-y.json"]["managed_config"],
                strict_scope=True,
            ).config
            self.assertNotIn("verified_revisions", doc_y2)
            self.assertTrue(launch._reverify_model_shards_on_reuse(doc_y2, paths2))

            # 3) If weight Y changes on disk (different size), existing verified_revisions are preserved
            #    AND revision_reconciliation_required is flagged instead of silently marking complete!
            _write_gguf(w_y, {"general.architecture": "qwen4exp"}, pad_bytes=512)
            imp3 = legacy_upgrade.import_legacy_repo(repo2, paths2, active_config=cfg_y2)
            self.assertTrue(imp3.active_config_failed)
            lib3_after = json.loads(paths2.library_file.read_text(encoding="utf-8"))["models"]["qwen4moe"]
            self.assertEqual(lib3_after["verified_revisions"], {"Qwen4-Y.gguf": sha_y})
            self.assertTrue(lib3_after["approved_revisions_checked"])
            self.assertTrue(lib3_after.get("revision_reconciliation_required"))
            marker3 = json.loads(legacy_upgrade.upgrade_import_marker_path(paths2).read_text(encoding="utf-8"))
            self.assertEqual(marker3["status"], "failed")
            self.assertTrue(
                any(f.get("sub_reason") == "revision_reconciliation_required" for f in marker3.get("failed_targets", []))
            )
            self.assertFalse(launch._reverify_model_shards_on_reuse(doc_y2, paths2))


class TestR32MonotonicSeqAndPartialRecoveryDismissal(unittest.TestCase):
    """R3-2: Durable monotonic retry seq across empty clears + preserve dismissed surviving rows."""

    def test_r32_overlapping_reuses_across_last_warning_clear_never_reset_seq(self) -> None:
        with tempfile.TemporaryDirectory(prefix="maya-r5-r32-seq-") as td:
            root = Path(td)
            paths = maya_paths.resolve_paths(data_dir=root / "v2-data")
            paths.ensure_dirs()
            retry_p = legacy_upgrade.upgrade_operational_retry_path(paths)

            # Failure 1 for preset A -> seq=1.
            seq1 = legacy_upgrade._record_operational_retry_warning(
                paths,
                legacy_upgrade._build_warning_entry(
                    reason_code="bootstrap_failed",
                    model_id="qwen4moe",
                    display_name="Qwen4-35B-A3B",
                    config_file="qwen4moe.json",
                    pack_only=False,
                    message="failure 1",
                    params={"command": "maya setup"},
                ),
            )
            self.assertEqual(seq1, 1)

            # Two overlapping verified reuses BOTH snapshot max_seq=1 before probing preset A!
            snap_reuse_1 = legacy_upgrade.read_operational_retry_seq(paths)
            snap_reuse_2 = legacy_upgrade.read_operational_retry_seq(paths)
            self.assertEqual(snap_reuse_1, 1)
            self.assertEqual(snap_reuse_2, 1)

            # Reuse #1 clears the last warning -> persists durable inactive empty record with seq=1!
            cleared1 = legacy_upgrade.clear_operational_retry_warnings(
                paths,
                recovered_model_id="qwen4moe",
                recovered_config_file="qwen4moe.json",
                model_loaded=True,
                max_seq=snap_reuse_1,
            )
            self.assertTrue(cleared1)
            self.assertTrue(retry_p.is_file(), "last-warning clear unlinked retry file and lost seq!")
            empty_doc = json.loads(retry_p.read_text(encoding="utf-8"))
            self.assertFalse(empty_doc["active"])
            self.assertEqual(empty_doc["warnings"], [])
            self.assertEqual(empty_doc["seq"], 1)
            self.assertFalse(legacy_upgrade.load_upgrade_notice(paths)["operational_retry_active"])

            # New failure 2 for preset A MUST advance seq monotonically to 2 (NEVER reset to 1)!
            seq2 = legacy_upgrade._record_operational_retry_warning(
                paths,
                legacy_upgrade._build_warning_entry(
                    reason_code="bootstrap_failed",
                    model_id="qwen4moe",
                    display_name="Qwen4-35B-A3B",
                    config_file="qwen4moe.json",
                    pack_only=False,
                    message="failure 2",
                    params={"command": "maya setup"},
                ),
            )
            self.assertEqual(seq2, 2)

            # Delayed reuse #2 arrives with stale snapshot max_seq=1 -> MUST NOT delete new seq=2 warning!
            cleared2 = legacy_upgrade.clear_operational_retry_warnings(
                paths,
                recovered_model_id="qwen4moe",
                recovered_config_file="qwen4moe.json",
                model_loaded=True,
                max_seq=snap_reuse_2,
            )
            self.assertFalse(cleared2, "delayed stale max_seq=1 reuse deleted newer seq=2 warning!")
            after_doc = json.loads(retry_p.read_text(encoding="utf-8"))
            self.assertEqual(after_doc["seq"], 2)
            self.assertTrue(after_doc["active"])
            self.assertEqual(len(after_doc["warnings"]), 1)
            self.assertEqual(after_doc["warnings"][0]["message"], "failure 2")
            self.assertEqual(after_doc["warnings"][0]["seq"], 2)
            notice = legacy_upgrade.load_upgrade_notice(paths)
            self.assertTrue(notice["operational_retry_active"])
            self.assertEqual(len(notice["operational_warnings"]), 1)

    def test_r32_partial_recovery_preserves_dismissed_b_serialized_lock_and_independent_notice(self) -> None:
        with tempfile.TemporaryDirectory(prefix="maya-r5-r32-dis-") as td:
            root = Path(td)
            paths = maya_paths.resolve_paths(data_dir=root / "v2-data")
            paths.ensure_dirs()
            retry_p = legacy_upgrade.upgrade_operational_retry_path(paths)
            notice_p = legacy_upgrade.upgrade_notice_path(paths)

            # Seed independent one-off migration notice (undismissed, then dismissed separately).
            legacy_upgrade._write_private_json(
                notice_p,
                {
                    "schema": 1,
                    "from_version": "1.2.x",
                    "to_version": "2.0.0",
                    "dismissed": True,
                    "dismissed_at": "2026-12-31T00:00:00Z",
                    "retired_models": [],
                    "linked_models": [],
                    "missing_weight_warnings": [],
                },
            )
            notice_bytes_before = notice_p.read_bytes()

            # Record warnings for A and B.
            s_a = legacy_upgrade._record_operational_retry_warning(
                paths,
                legacy_upgrade._build_warning_entry(
                    reason_code="bootstrap_failed",
                    model_id="qwen4moe",
                    display_name="Qwen4-35B-A3B",
                    config_file="qwen4moe.json",
                    pack_only=False,
                    message="A failed",
                    params={"command": "maya setup"},
                ),
            )
            s_b = legacy_upgrade._record_operational_retry_warning(
                paths,
                legacy_upgrade._build_warning_entry(
                    reason_code="bootstrap_failed",
                    model_id="hy4",
                    display_name="Hy4.1-Flash",
                    config_file="hy4.json",
                    pack_only=False,
                    message="B failed",
                    params={"command": "maya setup"},
                ),
            )
            self.assertEqual((s_a, s_b), (1, 2))

            # Verify dismiss_upgrade_notice serializes under the same shared install lock!
            lock_p = install_mgr.shared_install_lock_path(paths.data_dir)
            dismiss_done = threading.Event()
            dismiss_errors: List[BaseException] = []

            def _run_dismiss() -> None:
                try:
                    legacy_upgrade.dismiss_upgrade_notice(paths.config_dir, data_dir=paths.data_dir)
                except BaseException as exc:
                    dismiss_errors.append(exc)
                finally:
                    dismiss_done.set()

            with install_mgr._exclusive_install_lock(lock_p):
                th = threading.Thread(target=_run_dismiss, daemon=True)
                th.start()
                self.assertFalse(dismiss_done.wait(timeout=0.15), "dismiss did not serialize on shared install lock!")
            th.join(timeout=5.0)
            self.assertTrue(dismiss_done.is_set())
            self.assertEqual(dismiss_errors, [])

            # Both A and B remain stored and dismissed; UI sees operational_retry_active=False.
            doc_dis = json.loads(retry_p.read_text(encoding="utf-8"))
            self.assertTrue(doc_dis["dismissed"])
            self.assertFalse(doc_dis["active"])
            self.assertEqual(len(doc_dis["warnings"]), 2)
            self.assertFalse(legacy_upgrade.load_upgrade_notice(paths)["operational_retry_active"])

            # Recover A only -> B survives and MUST remain dismissed/hidden (NEVER reactivated)!
            cleared_a = legacy_upgrade.clear_operational_retry_warnings(
                paths,
                recovered_model_id="qwen4moe",
                recovered_config_file="qwen4moe.json",
                model_loaded=True,
                max_seq=s_b,
            )
            self.assertTrue(cleared_a)
            doc_after_a = json.loads(retry_p.read_text(encoding="utf-8"))
            self.assertEqual(doc_after_a["seq"], 2)
            self.assertFalse(doc_after_a["active"], "partial recovery of A reactivated dismissed B!")
            self.assertTrue(doc_after_a["dismissed"])
            self.assertEqual(len(doc_after_a["warnings"]), 1)
            self.assertEqual(doc_after_a["warnings"][0]["config_file"], "hy4.json")
            self.assertTrue(doc_after_a["warnings"][0].get("dismissed"))

            loaded_after_a = legacy_upgrade.load_upgrade_notice(paths)
            self.assertFalse(loaded_after_a["operational_retry_active"])
            self.assertEqual(loaded_after_a["operational_warnings"], [])
            self.assertTrue(loaded_after_a["dismissed"])
            self.assertEqual(notice_p.read_bytes(), notice_bytes_before, "v2_upgrade_notice.json was disturbed!")


if __name__ == "__main__":
    unittest.main()
