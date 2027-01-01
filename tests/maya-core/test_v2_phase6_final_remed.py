# SPDX-License-Identifier: Apache-2.0
# Spec: docs/maya-core/spec/test-runner.md
"""Comprehensive regression tests for Phase 6 final release audit remediations.

Covers:
  - P0-2: Normal v1.2.48 -> v2.0.0 upgrade invokes authenticated maya_app bootstrap/launch
          when maya-core is not yet installed, respects strict_port, forwards GPU overrides,
          and surfaces actionable error/retry state on bootstrap failure.
  - P0-3 + Linux unpaired-drafter fix + P1-12: Real v1.2.48 producer grammar across all 6 families (DS4, IK2,
          GLM-5.3, Hy4, Qwen4, NemoChonk), native --dspark / --dfly2 / --draft dflash2 +
          --draft-model / --ple wiring, nested vision dicts, count-form --gpus resolution,
          and build_engine_command() + validate_assembled_engine_args() enforcement.
  - Loopback notice auth: Loopback --api-key-only migrated servers permit authenticated loopback inference
          sessions ONLY on GET /api/upgrade-notice and POST /api/upgrade-notice/dismiss
          while preserving strict P0-S1 control scope on every other control endpoint and
          non-loopback clients.
  - P1-1: Stable file-identity library keying, multi-quant same-directory safety, reversed
          reimport non-overwrite, inventory refresh on file change, and no silent cross-family
          fallback when explicit active_config fails.
  - P1-2: Real POSIX 0o600 permissions on all private state files, no library wiping on
          corrupt library.json, and resumable interrupted migration via completion marker.
  - P1-3 + P2-1 + P2-2: No upgrade notice on bare --yes fresh install, authoritative
          maya_app.__version__ gating creation and display, ling vs inkling boundary matching,
          structured localized warning reason codes across all 6 locales, and Web UI modal UX.
  - P1-4: LICENSES.md included and enforced non-empty across all 5 standalone installer lists.
  - P1-11: Exact JSON equality between canonical models/*/manifest.json and packaged
          maya_app/resources/models/*/manifest.json across all 6 families.
"""

from __future__ import annotations

import http.client
import json
import os
import re
import shutil
import stat
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Tuple
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import maya_app  # noqa: E402
from maya_app import cli, config_store, launch, legacy_upgrade, paths as maya_paths, registry, serve  # noqa: E402


def _write_gguf(path: Path, kv: Mapping[str, Any], pad_bytes: int = 0) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    buf = bytearray()
    buf += b"GGUF"
    buf += struct.pack("<I", 3)
    buf += struct.pack("<Q", 0)
    buf += struct.pack("<Q", len(kv))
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
            raise TypeError(f"unsupported type: {type(val)}")
    if pad_bytes > 0:
        buf += b"\x00" * pad_bytes
    path.write_bytes(bytes(buf))
    return path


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


class _StubEngine:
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


class TestP02AutoBootstrapAndGpuForwarding(unittest.TestCase):
    """P0-2 + GPU override forwarding across installed, bootstrap, and developer paths."""

    def test_normal_upgrade_invokes_bootstrap_with_preserved_port_apikey_and_gpus(self) -> None:
        with tempfile.TemporaryDirectory(prefix="maya-p02-") as td:
            root = Path(td)
            repo = root / "repo"
            repo.mkdir()
            paths = maya_paths.resolve_paths(data_dir=root / "v2-data")
            q4 = _write_gguf(
                root / "weights" / "Qwen4-35B-A3B.gguf",
                {"general.architecture": "qwen4moe", "general.name": "Qwen4-35B-A3B"},
            )
            cfg_p = repo / "maya-qwen4moe.json"
            cfg_p.write_text(
                json.dumps({
                    "exe": "build/maya-qwen4moe",
                    "backend": "hip",
                    "port": 18085,
                    "api_key": "legacy-secret-123",
                    "args": ["--model", str(q4)],
                    "installer": {"family": "qwen4moe"},
                }),
                encoding="utf-8",
            )

            captured: Dict[str, Any] = {}

            def _fake_run_launch(**kwargs: Any) -> launch.LaunchOutcome:
                captured.update(kwargs)
                return launch.LaunchOutcome(ok=True, action="launched", host=kwargs["host"], port=kwargs["port"])

            clean_env = {k: v for k, v in os.environ.items() if k != "MAYA_UPGRADE_STANDBY_ONLY"}
            with (
                mock.patch.dict(os.environ, clean_env, clear=True),
                mock.patch.object(launch, "verify_active_installation", return_value=None),
                mock.patch.object(cli, "find_maya_core_binary", return_value=None),
                mock.patch.object(launch, "run_launch", side_effect=_fake_run_launch),
            ):
                rc = legacy_upgrade.run_maya_py_handoff(
                    ["--yes", "--gpu", "1", "--config", str(cfg_p)],
                    repo_root=repo,
                    paths=paths,
                    block=False,
                    say_fn=lambda _m: None,
                    warn_fn=lambda _m: None,
                )

            self.assertEqual(rc, 0)
            self.assertEqual(captured["host"], "127.0.0.1")
            self.assertEqual(captured["port"], 18085)
            self.assertTrue(captured["strict_port"])
            self.assertEqual(captured["api_key"], "legacy-secret-123")
            self.assertEqual(captured["gpus"], [1])
            self.assertFalse(captured["allow_empty_start"])

    @mock.patch.object(maya_app, "__version__", "2.0.0")
    def test_bootstrap_failure_surfaces_actionable_warning_and_enters_standby(self) -> None:
        with tempfile.TemporaryDirectory(prefix="maya-p02-fail-") as td:
            root = Path(td)
            repo = root / "repo"
            repo.mkdir()
            paths = maya_paths.resolve_paths(data_dir=root / "v2-data")
            q4 = _write_gguf(
                root / "weights" / "Qwen4-35B-A3B.gguf",
                {"general.architecture": "qwen4moe", "general.name": "Qwen4-35B-A3B"},
            )
            cfg_p = repo / "maya-qwen4moe.json"
            cfg_p.write_text(
                json.dumps({"exe": "build/maya-qwen4moe", "args": ["--model", str(q4)], "installer": {"family": "qwen4moe"}}),
                encoding="utf-8",
            )
            warns: List[str] = []
            standby_called: Dict[str, Any] = {}

            def _fake_standby(*args: Any, **kwargs: Any) -> int:
                standby_called.update(kwargs)
                return 0

            clean_env = {k: v for k, v in os.environ.items() if k != "MAYA_UPGRADE_STANDBY_ONLY"}
            with (
                mock.patch.dict(os.environ, clean_env, clear=True),
                mock.patch.object(launch, "verify_active_installation", return_value=None),
                mock.patch.object(cli, "find_maya_core_binary", return_value=None),
                mock.patch.object(
                    launch,
                    "run_launch",
                    return_value=launch.LaunchOutcome(ok=False, action="error", error="network offline"),
                ),
                mock.patch.object(legacy_upgrade, "serve_standby_ui_until_stopped", side_effect=_fake_standby),
            ):
                rc = legacy_upgrade.run_maya_py_handoff(
                    ["--yes", "--port", "18099", "--config", str(cfg_p)],
                    repo_root=repo,
                    paths=paths,
                    block=False,
                    say_fn=lambda _m: None,
                    warn_fn=warns.append,
                )

            self.assertEqual(rc, 0)
            self.assertEqual(standby_called["port"], 18099)
            self.assertTrue(any("maya setup" in w for w in warns), warns)
            notice = legacy_upgrade.load_upgrade_notice(paths)
            self.assertTrue(notice["operational_retry_active"])
            self.assertEqual(notice["operational_warnings"][0]["reason_code"], "bootstrap_failed")
            self.assertTrue(
                any(w.get("reason_code") == "bootstrap_failed" for w in notice["missing_weight_warnings"]),
                notice["missing_weight_warnings"],
            )

    def test_strict_port_occupied_returns_clear_error(self) -> None:
        with tempfile.TemporaryDirectory(prefix="maya-p02-port-") as td:
            root = Path(td)
            repo = root / "repo"
            repo.mkdir()
            paths = maya_paths.resolve_paths(data_dir=root / "v2-data")
            q4 = _write_gguf(
                root / "weights" / "Qwen4-35B-A3B.gguf",
                {"general.architecture": "qwen4moe", "general.name": "Qwen4-35B-A3B"},
            )
            cfg_p = repo / "maya-qwen4moe.json"
            cfg_p.write_text(
                json.dumps({"exe": "build/maya-qwen4moe", "args": ["--model", str(q4)], "installer": {"family": "qwen4moe"}}),
                encoding="utf-8",
            )
            warns: List[str] = []
            clean_env = {k: v for k, v in os.environ.items() if k != "MAYA_UPGRADE_STANDBY_ONLY"}
            with (
                mock.patch.dict(os.environ, clean_env, clear=True),
                mock.patch.object(launch, "verify_active_installation", return_value=None),
                mock.patch.object(cli, "find_maya_core_binary", return_value=None),
                mock.patch.object(
                    launch,
                    "run_launch",
                    return_value=launch.LaunchOutcome(ok=False, action="error", error="Port 18080 is already in use"),
                ),
            ):
                rc = legacy_upgrade.run_maya_py_handoff(
                    ["--yes", "--port", "18080", "--config", str(cfg_p)],
                    repo_root=repo,
                    paths=paths,
                    block=False,
                    say_fn=lambda _m: None,
                    warn_fn=warns.append,
                )
            self.assertEqual(rc, 1)
            self.assertTrue(any("18080" in w for w in warns), warns)


class TestP03DrafterAndP112ProducerGrammar(unittest.TestCase):
    """P0-3 + P1-12: Real v1.2.48 producer grammar across all 6 families + --dspark/--dfly2/--ple."""

    def test_cli_dspark_dfly2_and_ple_no_duplicates(self) -> None:
        cmd_ik2 = cli.build_engine_command(
            Path("/usr/bin/maya-core"),
            {"model": "ik2", "model_path": "/models/ik2.gguf", "dspark": "/models/dspark-ik2.gguf"},
        )
        self.assertIn("--dspark", cmd_ik2)
        self.assertEqual(cmd_ik2[cmd_ik2.index("--dspark") + 1], "/models/dspark-ik2.gguf")
        self.assertNotIn("--draft-model", cmd_ik2)

        cmd_hy4 = cli.build_engine_command(
            Path("/usr/bin/maya-core"),
            {"model": "hy4", "model_path": "/models/hy4.gguf", "dfly2": "/models/hy4.dfly2"},
        )
        self.assertIn("--dfly2", cmd_hy4)
        self.assertEqual(cmd_hy4[cmd_hy4.index("--dfly2") + 1], "/models/hy4.dfly2")
        self.assertNotIn("--draft-model", cmd_hy4)

        # P1-12: Qwen4 PLE and Qwen4 engram_table (alone) emit --ple; non-Qwen4 engram_table and Qwen4 conflicts are rejected!
        cmd_q4_eng = cli.build_engine_command(
            Path("/usr/bin/maya-core"),
            {"model": "qwen4moe", "model_path": "/models/q4.gguf", "engram_table": "/models/engram.gguf"},
        )
        self.assertEqual(cmd_q4_eng.count("--ple"), 1)
        self.assertEqual(cmd_q4_eng[cmd_q4_eng.index("--ple") + 1], "/models/engram.gguf")
        self.assertNotIn("--engram-table", cmd_q4_eng)

        with self.assertRaises(ValueError):
            cli.build_engine_command(
                Path("/usr/bin/maya-core"),
                {"model": "hy4", "model_path": "/models/hy4.gguf", "engram_table": "/models/engram.gguf"},
            )

        with self.assertRaises(ValueError):
            cli.build_engine_command(
                Path("/usr/bin/maya-core"),
                {
                    "model": "qwen4moe",
                    "model_path": "/models/q4.gguf",
                    "ple": "/models/explicit-ple.gguf",
                    "engram_table": "/models/engram.gguf",
                },
            )

    def test_real_v1248_producer_configs_all_six_families_validate_cleanly(self) -> None:
        with tempfile.TemporaryDirectory(prefix="maya-p03-all6-") as td:
            root = Path(td)
            repo = root / "repo"
            models = root / "models"
            repo.mkdir()
            models.mkdir()
            paths = maya_paths.resolve_paths(data_dir=root / "v2-data")

            # 1. DS4: --tp 2, --threads on, --dspark <path>, --reserve-mib, --dspark-conf, --suffix-draft
            ds4_dir = models / "ds4"
            ds4_gguf = _write_gguf(ds4_dir / "DeepSeek-V4.1-Flash.gguf", {"general.architecture": "deepseek4"})
            ds4_dspark = _write_gguf(ds4_dir / "dspark-ds4.gguf", {"general.architecture": "deepseek4"})
            ds4_pack = ds4_dir / "maya-pack"
            ds4_pack.mkdir(parents=True)
            (ds4_pack / "ds4.txt").write_text(f"model_dir {ds4_dir}\n", encoding="utf-8")
            (repo / "maya-ds4.json").write_text(
                json.dumps({
                    "exe": "build/maya-ds4",
                    "backend": "cuda",
                    "gpu": [0, 1],
                    "args": [
                        "--pack", str(ds4_pack),
                        "--max-context", "32768",
                        "--tp", "2",
                        "--threads", "on",
                        "--dspark", str(ds4_dspark),
                        "--dspark-conf", "0.5",
                        "--suffix-draft", "0",
                        "--reserve-mib", "1024",
                    ],
                    "installer": {"family": "deepseek"},
                }),
                encoding="utf-8",
            )

            # 2. Inkling-2-Mini (ik2): --draft <path>, count-form --gpus 2 against gpu=[0,1], nested vision dict, --cache-gb
            ik2_dir = models / "ik2"
            ik2_gguf = _write_gguf(
                ik2_dir / "Inkling-2-Mini-NVFP4.gguf",
                {
                    "general.architecture": "inkling2",
                    "general.name": "Inkling-2-Mini",
                    "inkling2.block_count": 24,
                    "inkling2.embedding_length": 2304,
                    "inkling2.loop_count": 3,
                },
            )
            ik2_dspark = _write_gguf(ik2_dir / "dspark-Inkling-2-Mini-Q8_0.gguf", {"general.architecture": "inkling2"})
            ik2_mmproj = _write_gguf(ik2_dir / "mmproj-ik2.gguf", {"general.architecture": "clip"})
            (repo / "maya-inkling-2-mini.json").write_text(
                json.dumps({
                    "exe": "build/maya-ik2",
                    "backend": "hip",
                    "gpu": [0, 1],
                    "vision": {"exe": "build/maya-vision", "mmproj": str(ik2_mmproj), "gpu": True},
                    "args": [
                        "--model", str(ik2_gguf),
                        "--max-context", "16384",
                        "--gpus", "2",
                        "--draft", str(ik2_dspark),
                        "--drafting", "auto",
                        "--cache-gb", "12",
                    ],
                    "installer": {"family": "ik2", "ik2_quant": "mini"},
                }),
                encoding="utf-8",
            )

            # 3. GLM-5.3 (glm53): --dflash <path>, --kv int8, nested vision dict
            glm_dir = models / "glm53"
            glm_gguf = _write_gguf(
                glm_dir / "GLM-5.3-Flash-Maya-XS.gguf",
                {
                    "general.architecture": "glm53",
                    "general.name": "GLM-5.3-Flash",
                    "glm53.block_count": 45,
                    "glm53.embedding_length": 4096,
                    "glm53.expert_count": 288,
                },
            )
            glm_dflash = _write_gguf(glm_dir / "dflash-glm53.gguf", {"general.architecture": "glm53"})
            glm_mmproj = _write_gguf(glm_dir / "mmproj-glm.gguf", {"general.architecture": "clip"})
            glm_pack = glm_dir / "maya-pack"
            glm_pack.mkdir(parents=True)
            (glm_pack / "sources.json").write_text(json.dumps({"files": [{"name": glm_gguf.name}]}), encoding="utf-8")
            (repo / "maya-glm.json").write_text(
                json.dumps({
                    "exe": "build/maya",
                    "backend": "cuda",
                    "gpu": [0],
                    "vision": {"exe": "build/maya-vision", "mmproj": str(glm_mmproj), "gpu": True},
                    "args": [
                        "--glm-pack", str(glm_pack),
                        "--max-context", "32768",
                        "--kv", "int8",
                        "--dflash", str(glm_dflash),
                    ],
                    "installer": {"family": "glm"},
                }),
                encoding="utf-8",
            )

            # 4. Hy4: bare boolean --dfly2 immediately followed by --profile <path>, plus valid sibling .dfly2 GGUF!
            hy4_dir = models / "hy4"
            hy4_gguf = _write_gguf(hy4_dir / "Hy4.1-Flash-Maya-S.gguf", {"general.architecture": "hy4"})
            hy4_dfly2 = _write_gguf(
                hy4_dir / "hy4-drafter.dfly2",
                {"general.architecture": "hy_v4_flash_dfly", "general.type": "drafter"},
            )
            hy4_profile = hy4_dir / "hy4-profile.bin"
            hy4_profile.write_bytes(b"PROFILE")
            (repo / "maya-hy4.json").write_text(
                json.dumps({
                    "exe": "build/maya-hy4",
                    "backend": "cuda",
                    "gpu": [0],
                    "args": [
                        "--model", str(hy4_gguf),
                        "--max-context", "32768",
                        "--dfly2",
                        "--profile", str(hy4_profile),
                        "--tp", "1",
                    ],
                    "installer": {"family": "hy4"},
                }),
                encoding="utf-8",
            )

            # 5. Qwen4 + 6. NemoChonk
            q4_gguf = _write_gguf(models / "q4" / "Qwen4-35B-A3B.gguf", {"general.architecture": "qwen4moe"})
            (repo / "maya-qwen4moe.json").write_text(
                json.dumps({"exe": "build/maya-qwen4moe", "args": ["--model", str(q4_gguf)], "installer": {"family": "qwen4moe"}}),
                encoding="utf-8",
            )
            nc_gguf = _write_gguf(models / "nc" / "Mistral-5-Nano.gguf", {"general.architecture": "nemochonk"})
            (repo / "maya-nemochonk.json").write_text(
                json.dumps({"exe": "build/maya-nemochonk", "args": ["--model", str(nc_gguf)], "installer": {"family": "nemochonk"}}),
                encoding="utf-8",
            )

            res = legacy_upgrade.import_legacy_repo(repo, paths, post_update=True)
            self.assertEqual(res.skipped_configs, [], f"unexpected skips: {res.skipped_configs}")
            self.assertEqual({m["model_id"] for m in res.linked_models}, {"ds4", "ik2", "glm53", "hy4", "qwen4moe", "nemochonk"})

            # Verify DS4 assembled command: --dspark present, --tp and --threads on stripped!
            ds4_doc = config_store.read_config(paths.managed_configs_dir / "ds4.json", strict_scope=True).config
            ds4_opts: Dict[str, Any] = {}
            ds4_extra = cli._merge_saved_config_into_opts(ds4_opts, ds4_doc)
            ds4_cmd = cli.build_engine_command(Path("maya-core"), ds4_opts, extra_engine_args=ds4_extra)
            self.assertIn("--dspark", ds4_cmd)
            self.assertEqual(Path(ds4_cmd[ds4_cmd.index("--dspark") + 1]).resolve(), ds4_dspark.resolve())
            self.assertNotIn("--tp", ds4_cmd)
            self.assertNotIn("--threads", ds4_cmd)
            self.assertIn("--vram-reserve-mib", ds4_cmd)

            # Verify IK2 assembled command: --dspark present, --gpus 0,1 resolved, --mmproj extracted from nested vision dict!
            ik2_doc = config_store.read_config(paths.managed_configs_dir / "ik2.json", strict_scope=True).config
            ik2_opts: Dict[str, Any] = {}
            ik2_extra = cli._merge_saved_config_into_opts(ik2_opts, ik2_doc)
            ik2_cmd = cli.build_engine_command(Path("maya-core"), ik2_opts, extra_engine_args=ik2_extra)
            self.assertIn("--dspark", ik2_cmd)
            self.assertEqual(Path(ik2_cmd[ik2_cmd.index("--dspark") + 1]).resolve(), ik2_dspark.resolve())
            self.assertIn("--gpus", ik2_cmd)
            self.assertEqual(ik2_cmd[ik2_cmd.index("--gpus") + 1], "0,1")
            self.assertIn("--mmproj", ik2_cmd)
            self.assertEqual(Path(ik2_cmd[ik2_cmd.index("--mmproj") + 1]).resolve(), ik2_mmproj.resolve())
            self.assertNotIn("--cache-gb", ik2_cmd)

            # Verify GLM-5.3 assembled command: --draft dflash2 --draft-model <path>, --kv q8, --mmproj!
            glm_doc = config_store.read_config(paths.managed_configs_dir / "glm53.json", strict_scope=True).config
            glm_opts: Dict[str, Any] = {}
            glm_extra = cli._merge_saved_config_into_opts(glm_opts, glm_doc)
            glm_cmd = cli.build_engine_command(Path("maya-core"), glm_opts, extra_engine_args=glm_extra)
            self.assertIn("--draft", glm_cmd)
            self.assertEqual(glm_cmd[glm_cmd.index("--draft") + 1], "dflash2")
            self.assertIn("--draft-model", glm_cmd)
            self.assertEqual(Path(glm_cmd[glm_cmd.index("--draft-model") + 1]).resolve(), glm_dflash.resolve())
            self.assertIn("--kv", glm_cmd)
            self.assertEqual(glm_cmd[glm_cmd.index("--kv") + 1], "q8")
            self.assertIn("--mmproj", glm_cmd)
            self.assertEqual(Path(glm_cmd[glm_cmd.index("--mmproj") + 1]).resolve(), glm_mmproj.resolve())

            # Verify Hy4 assembled command: --dfly2 sibling resolved, --profile preserved, never emitting Qwen4-only --ple!
            hy4_doc = config_store.read_config(paths.managed_configs_dir / "hy4.json", strict_scope=True).config
            hy4_opts: Dict[str, Any] = {}
            hy4_extra = cli._merge_saved_config_into_opts(hy4_opts, hy4_doc)
            hy4_cmd = cli.build_engine_command(Path("maya-core"), hy4_opts, extra_engine_args=hy4_extra)
            self.assertIn("--dfly2", hy4_cmd)
            self.assertEqual(Path(hy4_cmd[hy4_cmd.index("--dfly2") + 1]).resolve(), hy4_dfly2.resolve())
            self.assertIn("--profile", hy4_cmd)
            self.assertEqual(Path(hy4_cmd[hy4_cmd.index("--profile") + 1]).resolve(), hy4_profile.resolve())
            self.assertNotIn("--ple", hy4_cmd)
            self.assertNotIn("--engram-table", hy4_cmd)


class TestLoopbackApiKeyOnlyUpgradeNoticeAuth(unittest.TestCase):
    """Loopback --api-key-only migrated server allows inference session ONLY on /api/upgrade-notice*."""

    @mock.patch.object(maya_app, "__version__", "2.0.0")
    def test_loopback_api_key_only_upgrade_notice_allowed_while_p0s1_preserved(self) -> None:
        with tempfile.TemporaryDirectory(prefix="maya-notice-auth-") as td:
            root = Path(td)
            repo = root / "repo"
            repo.mkdir()
            paths = maya_paths.resolve_paths(data_dir=root / "v2-data")
            (repo / "maya-mm3.json").write_text(
                json.dumps({"exe": "build/maya-mm3", "installer": {"family": "minimax"}}),
                encoding="utf-8",
            )
            legacy_upgrade.import_legacy_repo(repo, paths, post_update=True)

            # 1) --api-key ONLY (no control_api_key)
            srv = serve.create_server(
                _StubEngine(running=False),
                host="127.0.0.1",
                port=0,
                lazy_load=True,
                api_key="migrated-v1-key",
                configs_dir=paths.managed_configs_dir,
                settings_file=paths.settings_file,
                models_dir=paths.models_dir,
                library_file=paths.library_file,
                data_dir=paths.data_dir,
                maya_version="2.0.0",
                require_control_session=True,
                production=False,
            )
            with srv:
                port = srv.bound_port
                # Establish inference-scoped session via migrated --api-key
                st_s, rh_s, raw_s = _http_req(
                    port,
                    "POST",
                    "/api/session",
                    headers={
                        "Authorization": "Bearer migrated-v1-key",
                        "Origin": f"http://127.0.0.1:{port}",
                        "Sec-Fetch-Site": "same-origin",
                        "X-Maya-Requested-With": "MayaUI",
                    },
                    body=b"{}",
                )
                self.assertEqual(st_s, 200, raw_s)
                sdoc = json.loads(raw_s.decode("utf-8"))
                self.assertEqual(sdoc["scope"], "inference")
                sess_hdrs = {
                    "X-Maya-Session": sdoc["session_token"],
                    "X-Maya-CSRF": sdoc["csrf_token"],
                    "X-Maya-Requested-With": "MayaUI",
                    "Origin": f"http://127.0.0.1:{port}",
                    "Sec-Fetch-Site": "same-origin",
                }
                if "set-cookie" in rh_s:
                    sess_hdrs["Cookie"] = rh_s["set-cookie"].split(";", 1)[0]

                # GET /api/upgrade-notice MUST succeed (200) for loopback inference session!
                st_g, _, raw_g = _http_req(port, "GET", "/api/upgrade-notice", headers=sess_hdrs)
                self.assertEqual(st_g, 200, raw_g)
                ndoc = json.loads(raw_g.decode("utf-8"))
                self.assertTrue(ndoc["show"])

                # Bad Origin rejected (403)!
                bad_orig = dict(sess_hdrs, Origin="http://evil.example:8080")
                st_bo, _, _ = _http_req(port, "GET", "/api/upgrade-notice", headers=bad_orig)
                self.assertEqual(st_bo, 403)

                # POST dismiss WITHOUT CSRF header rejected (403)!
                no_csrf = {k: v for k, v in sess_hdrs.items() if k != "X-Maya-CSRF"}
                st_nc, _, _ = _http_req(port, "POST", "/api/upgrade-notice/dismiss", headers=no_csrf)
                self.assertEqual(st_nc, 403)

                # Every OTHER control endpoint MUST still enforce strict P0-S1 control scope (403)!
                for ep in ("/settings", "/api/models", "/api/mcp", "/api/port"):
                    st_other, _, _ = _http_req(port, "GET", ep, headers=sess_hdrs)
                    self.assertEqual(st_other, 403, f"expected 403 on {ep} for inference session")

                # POST /api/upgrade-notice/dismiss WITH valid session + CSRF succeeds (200)!
                st_d, _, raw_d = _http_req(port, "POST", "/api/upgrade-notice/dismiss", headers=sess_hdrs)
                self.assertEqual(st_d, 200, raw_d)
                self.assertTrue(json.loads(raw_d.decode("utf-8"))["dismissed"])

            # 2) When separate control_api_key IS configured, inference session MUST still get 403 even on /api/upgrade-notice!
            srv_dual = serve.create_server(
                _StubEngine(running=False),
                host="127.0.0.1",
                port=0,
                lazy_load=True,
                api_key="inf-key",
                control_api_key="ctrl-key",
                configs_dir=paths.managed_configs_dir,
                settings_file=paths.settings_file,
                models_dir=paths.models_dir,
                library_file=paths.library_file,
                data_dir=paths.data_dir,
                maya_version="2.0.0",
                require_control_session=True,
                production=False,
            )
            with srv_dual:
                p2 = srv_dual.bound_port
                st_s2, _, raw_s2 = _http_req(
                    p2,
                    "POST",
                    "/api/session",
                    headers={"Authorization": "Bearer inf-key"},
                    body=b"{}",
                )
                self.assertEqual(st_s2, 200)
                s2 = json.loads(raw_s2.decode("utf-8"))
                self.assertEqual(s2["scope"], "inference")
                st_g2, _, _ = _http_req(
                    p2,
                    "GET",
                    "/api/upgrade-notice",
                    headers={"X-Maya-Session": s2["session_token"], "X-Maya-CSRF": s2["csrf_token"]},
                )
                self.assertEqual(st_g2, 403)


class TestP11P12StableIdentityMultiQuantAndRecoverableMigration(unittest.TestCase):
    """P1-1 + P1-2: Multi-quant same-dir safety, POSIX 0o600, no library wipe, resumable interruption."""

    def test_multi_quant_same_dir_reversed_order_refresh_and_no_cross_family_fallback(self) -> None:
        with tempfile.TemporaryDirectory(prefix="maya-p11-") as td:
            root = Path(td)
            repo = root / "repo"
            shared_dir = root / "models" / "Qwen4"
            repo.mkdir()
            paths = maya_paths.resolve_paths(data_dir=root / "v2-data")

            q4_small = _write_gguf(
                shared_dir / "Qwen4-35B-A3B-Q4_K_M.gguf",
                {"general.architecture": "qwen4moe", "general.name": "Qwen4-35B-A3B"},
                pad_bytes=16,
            )
            q4_large = _write_gguf(
                shared_dir / "Qwen4-35B-A3B-Q8_0.gguf",
                {"general.architecture": "qwen4moe", "general.name": "Qwen4-35B-A3B"},
                pad_bytes=64,
            )
            cfg_a = repo / "maya-qwen4-q4.json"
            cfg_b = repo / "maya-qwen4-q8.json"
            cfg_a.write_text(json.dumps({"exe": "build/maya-qwen4moe", "args": ["--model", str(q4_small)]}), encoding="utf-8")
            cfg_b.write_text(json.dumps({"exe": "build/maya-qwen4moe", "args": ["--model", str(q4_large)]}), encoding="utf-8")

            # Pass 1: active = cfg_a -> gets primary qwen4moe.json, cfg_b gets distinct slug & distinct library ID!
            r1 = legacy_upgrade.import_legacy_repo(repo, paths, active_config=cfg_a, post_update=True)
            self.assertEqual(len(r1.linked_models), 2)
            by_cfg1 = {m["config_file"]: m for m in r1.linked_models}
            self.assertEqual(by_cfg1["maya-qwen4-q4.json"]["managed_config"], "qwen4moe.json")
            self.assertNotEqual(by_cfg1["maya-qwen4-q8.json"]["managed_config"], "qwen4moe.json")

            # Both quants in the SAME directory pass _reverify_model_shards_on_reuse()!
            for info in r1.linked_models:
                doc = config_store.read_config(paths.managed_configs_dir / info["managed_config"], strict_scope=True).config
                self.assertTrue(launch._reverify_model_shards_on_reuse(doc, paths), info)

            # Edit primary qwen4moe.json slightly, reverse import order (active=cfg_b), and resize q4_large!
            primary_p = paths.managed_configs_dir / "qwen4moe.json"
            prim_doc = json.loads(primary_p.read_text(encoding="utf-8"))
            prim_doc["settings"]["ctx_max"] = 8192
            primary_p.write_text(json.dumps(prim_doc, indent=2), encoding="utf-8")
            _write_gguf(
                q4_large,
                {"general.architecture": "qwen4moe", "general.name": "Qwen4-35B-A3B"},
                pad_bytes=256,
            )

            r2 = legacy_upgrade.import_legacy_repo(repo, paths, active_config=cfg_b, post_update=True)
            by_cfg2 = {m["config_file"]: m for m in r2.linked_models}
            # Primary qwen4moe.json STILL points to q4_small and keeps user's ctx_max=8192!
            self.assertEqual(by_cfg2["maya-qwen4-q4.json"]["managed_config"], "qwen4moe.json")
            self.assertEqual(by_cfg2["maya-qwen4-q8.json"]["managed_config"], by_cfg1["maya-qwen4-q8.json"]["managed_config"])
            self.assertEqual(json.loads(primary_p.read_text(encoding="utf-8"))["settings"]["ctx_max"], 8192)

            # Library entry for q4_large refreshed to the new file size!
            lib_doc = json.loads(paths.library_file.read_text(encoding="utf-8"))
            q8_doc = config_store.read_config(
                paths.managed_configs_dir / by_cfg2["maya-qwen4-q8.json"]["managed_config"], strict_scope=True
            ).config
            q8_lib = lib_doc["models"][q8_doc["library_id"]]
            self.assertEqual(q8_lib["gguf_files"][0]["size"], q4_large.stat().st_size)

            # Explicit failing active_config MUST NEVER silently fall back to qwen4moe!
            broken_ds4 = repo / "maya-ds4-missing.json"
            broken_ds4.write_text(
                json.dumps({"exe": "build/maya-ds4", "args": ["--model", str(root / "does-not-exist.gguf")]}),
                encoding="utf-8",
            )
            r3 = legacy_upgrade.import_legacy_repo(repo, paths, active_config=broken_ds4, post_update=True)
            self.assertTrue(r3.active_config_failed)
            self.assertIsNone(r3.active_model_id)
            self.assertIsNone(r3.active_config_file)

    @mock.patch.object(maya_app, "__version__", "2.0.0")
    def test_posix_0600_corrupt_library_preserved_and_interrupted_import_resumes(self) -> None:
        with tempfile.TemporaryDirectory(prefix="maya-p12-") as td:
            root = Path(td)
            repo = root / "repo"
            repo.mkdir()
            paths = maya_paths.resolve_paths(data_dir=root / "v2-data")

            q4 = _write_gguf(root / "m" / "Qwen4.gguf", {"general.architecture": "qwen4moe"})
            nc = _write_gguf(root / "m" / "NemoChonk.gguf", {"general.architecture": "nemochonk"})
            (repo / "maya-qwen4moe.json").write_text(json.dumps({"model_path": str(q4)}), encoding="utf-8")
            (repo / "maya-nemochonk.json").write_text(json.dumps({"model_path": str(nc)}), encoding="utf-8")

            res = legacy_upgrade.import_legacy_repo(repo, paths, post_update=True)
            self.assertEqual(res.imported_count, 2)

            # Real POSIX 0o600 permissions on ALL private state files!
            if os.name != "nt":
                for p in (
                    paths.managed_configs_dir / "qwen4moe.json",
                    paths.managed_configs_dir / "nemochonk.json",
                    paths.library_file,
                    paths.config_dir / "selected_model.json",
                    legacy_upgrade.upgrade_notice_path(paths),
                    legacy_upgrade.upgrade_import_marker_path(paths),
                ):
                    mode = stat.S_IMODE(p.lstat().st_mode)
                    self.assertEqual(mode, 0o600, f"expected 0o600 on {p}, got {oct(mode)}")

            # Corrupt library.json MUST fail visibly and NEVER wipe the file!
            corrupt_bytes = b"{not-valid-json"
            paths.library_file.write_bytes(corrupt_bytes)
            with self.assertRaises(config_store.ConfigStoreError):
                legacy_upgrade.import_legacy_repo(repo, paths, post_update=True)
            self.assertEqual(paths.library_file.read_bytes(), corrupt_bytes)

            # Interrupted migration (status="in_progress", missing second config & notice) -> has_prior_v2_state() is False and resumes cleanly!
            paths2 = maya_paths.resolve_paths(data_dir=root / "v2-interrupted")
            paths2.ensure_dirs()
            legacy_upgrade._write_private_json(
                legacy_upgrade.upgrade_import_marker_path(paths2),
                {"schema": 1, "status": "in_progress", "version": "2.0.0"},
            )
            self.assertFalse(legacy_upgrade.has_prior_v2_state(paths2))
            res_resume = legacy_upgrade.import_legacy_repo(repo, paths2)
            self.assertEqual(res_resume.imported_count, 2)
            self.assertTrue(res_resume.notice_created)
            self.assertTrue(legacy_upgrade.has_prior_v2_state(paths2))
            marker_doc = json.loads(legacy_upgrade.upgrade_import_marker_path(paths2).read_text(encoding="utf-8"))
            self.assertEqual(marker_doc["status"], "complete")


class TestP13P21P22P14P111NoticeMatcherLocalesInstallersManifests(unittest.TestCase):
    """P1-3 + P2-1 + P2-2 + P1-4 + P1-11."""

    def test_bare_yes_no_legacy_files_creates_no_notice_and_version_bump_gates_creation(self) -> None:
        with tempfile.TemporaryDirectory(prefix="maya-p13-") as td:
            root = Path(td)
            empty_repo = root / "empty"
            empty_repo.mkdir()
            paths = maya_paths.resolve_paths(data_dir=root / "v2-data")

            # Bare --yes (post_update=True without legacy files or update_marker) MUST NOT create notice!
            res_empty = legacy_upgrade.import_legacy_repo(empty_repo, paths, post_update=True)
            self.assertFalse(res_empty.detected_legacy)
            self.assertFalse(res_empty.notice_created)
            self.assertFalse(legacy_upgrade.upgrade_notice_path(paths).exists())

            # Version bump to 2.0.1 via maya_app.__version__ suppresses BOTH creation and display!
            (empty_repo / "maya-mm3.json").write_text(
                json.dumps({"exe": "build/maya-mm3", "installer": {"family": "minimax"}}),
                encoding="utf-8",
            )
            with mock.patch.object(maya_app, "__version__", "2.0.1"):
                res_201 = legacy_upgrade.import_legacy_repo(empty_repo, paths)
                self.assertFalse(res_201.notice_created)
                self.assertFalse(legacy_upgrade.upgrade_notice_path(paths).exists())
                self.assertFalse(legacy_upgrade.load_upgrade_notice(paths)["version_eligible"])

    def test_p21_sparse_inkling_config_never_falsely_retires_as_ling(self) -> None:
        with tempfile.TemporaryDirectory(prefix="maya-p21-") as td:
            root = Path(td)
            repo = root / "repo"
            repo.mkdir()
            paths = maya_paths.resolve_paths(data_dir=root / "v2-data")

            ik2_gguf = _write_gguf(
                root / "weights" / "Inkling-2-Mini.gguf",
                {
                    "general.architecture": "inkling2",
                    "general.name": "Inkling-2-Mini",
                    "inkling2.block_count": 24,
                    "inkling2.embedding_length": 2304,
                    "inkling2.loop_count": 3,
                },
            )
            # Sparse config with NO exe and NO installer.family!
            (repo / "maya-inkling-2-mini.json").write_text(
                json.dumps({"args": ["--model", str(ik2_gguf)]}),
                encoding="utf-8",
            )
            res = legacy_upgrade.import_legacy_repo(repo, paths)
            self.assertEqual(res.detected_retired, [])
            self.assertEqual([m["model_id"] for m in res.linked_models], ["ik2"])

    def test_p22_locales_parity_warnings_and_web_ui_escape_retry_guards(self) -> None:
        locales_dir = REPO_ROOT / "maya_app" / "locales"
        en_doc = json.loads((locales_dir / "en.json").read_text(encoding="utf-8"))
        en_keys = set(en_doc.keys())
        placeholder_re = re.compile(r"\{[a-zA-Z0-9_]+\}")

        expected_warn_keys = {
            "upgrade.warn.pack_sources_missing",
            "upgrade.warn.pack_without_raw_weights",
            "upgrade.warn.weights_not_found",
            "upgrade.warn.unverifiable_weight_file",
            "upgrade.warn.incomplete_shards",
            "upgrade.warn.unsupported_config",
            "upgrade.warn.bootstrap_failed",
        }
        self.assertTrue(expected_warn_keys.issubset(en_keys))
        self.assertIn("v1.2.48", en_doc["upgrade.filesUntouched"])

        for loc_name in ("en.json", "pt-BR.json", "zh-CN.json", "ja.json", "es.json", "de.json"):
            raw_txt = (locales_dir / loc_name).read_text(encoding="utf-8")
            self.assertNotIn("\u2013", raw_txt, f"en dash found in {loc_name}")
            self.assertNotIn("\u2014", raw_txt, f"em dash found in {loc_name}")
            doc = json.loads(raw_txt)
            self.assertEqual(set(doc.keys()), en_keys, f"key mismatch in {loc_name}")
            for k in expected_warn_keys | {"upgrade.filesUntouched", "upgrade.rollbackBody"}:
                self.assertEqual(
                    sorted(placeholder_re.findall(doc[k])),
                    sorted(placeholder_re.findall(en_doc[k])),
                    f"placeholder mismatch for {k} in {loc_name}",
                )

        ui_js = (REPO_ROOT / "maya_app" / "web" / "ui.js").read_text(encoding="utf-8")
        self.assertIn("ev.preventDefault()", ui_js)
        self.assertIn("prevFocusRef", ui_js)
        app_js = (REPO_ROOT / "maya_app" / "web" / "app.js").read_text(encoding="utf-8")
        self.assertIn("formatUpgradeWarning", app_js)
        self.assertIn('role="alert"', app_js)
        server_js = (REPO_ROOT / "maya_app" / "web" / "server.js").read_text(encoding="utf-8")
        self.assertIn("retryOnError", server_js)
        settings_js = (REPO_ROOT / "maya_app" / "web" / "settings.js").read_text(encoding="utf-8")
        self.assertIn("refreshUpgradeNotice", settings_js)

    def test_p14_all_five_installers_include_licenses_md_and_fail_on_missing_or_empty(self) -> None:
        files = [
            REPO_ROOT / "packaging" / "linux" / "build-installer.sh",
            REPO_ROOT / "packaging" / "linux" / "install.py",
            REPO_ROOT / "packaging" / "windows" / "build-installer.ps1",
            REPO_ROOT / "packaging" / "windows" / "MayaEngine.iss",
            REPO_ROOT / "packaging" / "windows" / "install-per-user.ps1",
        ]
        for p in files:
            txt = p.read_text(encoding="utf-8")
            self.assertIn("LICENSES.md", txt, f"{p} missing LICENSES.md")

        if os.name != "nt":
            with tempfile.TemporaryDirectory(prefix="maya-p14-neg-") as td:
                root = Path(td)
                fake_repo = root / "repo"
                fake_repo.mkdir()
                shutil.copy2(REPO_ROOT / "VERSION", fake_repo / "VERSION")
                shutil.copy2(REPO_ROOT / "LICENSE", fake_repo / "LICENSE")
                shutil.copy2(REPO_ROOT / "NOTICE", fake_repo / "NOTICE")
                shutil.copy2(REPO_ROOT / "TRADEMARKS.md", fake_repo / "TRADEMARKS.md")
                (fake_repo / "maya-core").mkdir()
                shutil.copy2(REPO_ROOT / "maya-core" / "LICENSE", fake_repo / "maya-core" / "LICENSE")
                shutil.copytree(
                    REPO_ROOT / "maya_app",
                    fake_repo / "maya_app",
                    ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "*.pyo"),
                )
                shutil.copytree(REPO_ROOT / "packaging" / "linux", fake_repo / "packaging" / "linux")

                # Missing LICENSES.md MUST fail staging!
                out_sh = root / "out.sh"
                proc_miss = subprocess.run(
                    ["sh", str(fake_repo / "packaging" / "linux" / "build-installer.sh"), "--out", str(out_sh), "--allow-dev-unsigned"],
                    capture_output=True,
                    text=True,
                    timeout=60,
                    check=False,
                )
                self.assertNotEqual(proc_miss.returncode, 0, "build-installer.sh must fail when LICENSES.md is missing")

                # Empty LICENSES.md MUST ALSO fail staging!
                (fake_repo / "LICENSES.md").write_bytes(b"")
                proc_empty = subprocess.run(
                    ["sh", str(fake_repo / "packaging" / "linux" / "build-installer.sh"), "--out", str(out_sh), "--allow-dev-unsigned"],
                    capture_output=True,
                    text=True,
                    timeout=60,
                    check=False,
                )
                self.assertNotEqual(proc_empty.returncode, 0, "build-installer.sh must fail when LICENSES.md is empty")

    def test_p111_packaged_manifests_exact_json_equality_with_canonical_models(self) -> None:
        canonical_root = REPO_ROOT / "models"
        packaged_root = REPO_ROOT / "maya_app" / "resources" / "models"
        families = ("ds4", "glm53", "hy4", "ik2", "nemochonk", "qwen4moe")
        for mid in families:
            can_p = canonical_root / mid / "manifest.json"
            pkg_p = packaged_root / mid / "manifest.json"
            self.assertTrue(can_p.is_file(), f"missing canonical {can_p}")
            self.assertTrue(pkg_p.is_file(), f"missing packaged {pkg_p}")
            self.assertEqual(
                json.loads(pkg_p.read_text(encoding="utf-8")),
                json.loads(can_p.read_text(encoding="utf-8")),
                f"packaged manifest differs from canonical manifest for {mid}",
            )
        reg_can = registry.load_registry(canonical_root)
        reg_pkg = registry.load_registry(packaged_root)
        self.assertEqual(set(reg_can.manifests.keys()), set(reg_pkg.manifests.keys()))


if __name__ == "__main__":
    unittest.main()
