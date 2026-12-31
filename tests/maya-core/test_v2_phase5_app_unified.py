#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Spec: docs/maya-core/spec/web-ui.md
"""Unified v2.0.0 Phase 5 app integration and official 6-model api_price parity tests."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from maya_app import cli, config_store, runtime_parity  # noqa: E402
from maya_app.install import catalog as install_catalog  # noqa: E402
from maya_app.serve import web_api  # noqa: E402


EXPECTED_OFFICIAL_PRICES_2026_12 = {
    "qwen4moe": {
        "provider": "Alibaba Cloud",
        "input_per_m": 0.06,
        "cached_per_m": 0.003,
        "output_per_m": 0.36,
        "peak_factor": 1.0,
    },
    "ik2": {
        "provider": "Thinking Machines",
        "input_per_m": 0.15,
        "cached_per_m": 0.015,
        "output_per_m": 0.50,
        "peak_factor": 1.0,
    },
    "nemochonk": {
        "provider": "Mistral AI",
        "input_per_m": 0.105,
        "cached_per_m": 0.0125,
        "output_per_m": 0.30,
        "peak_factor": 1.0,
    },
    "glm53": {
        "provider": "Z.ai",
        "input_per_m": 0.15,
        "cached_per_m": 0.03,
        "output_per_m": 0.50,
        "peak_factor": 1.0,
    },
    "ds4": {
        "provider": "DeepSeek",
        "input_per_m": 0.15,
        "cached_per_m": 0.003,
        "output_per_m": 0.60,
        "peak_factor": 2.0,
    },
    "hy4": {
        "provider": "Tencent",
        "input_per_m": 0.07,
        "cached_per_m": 0.003,
        "output_per_m": 0.281,
        "peak_factor": 1.0,
    },
}


class TestUnifiedV2Phase5App(unittest.TestCase):
    def test_exact_api_price_parity_across_catalog_web_api_and_config_store(self) -> None:
        self.assertEqual(web_api.PRICES_AS_OF, "2026-12")
        self.assertEqual(install_catalog.PRICES_AS_OF, web_api.PRICES_AS_OF)
        self.assertEqual(install_catalog.DEFAULT_API_PRICES, web_api.DEFAULT_API_PRICES)

        web_cat = web_api.build_in_scope_catalog()
        self.assertEqual(web_cat["prices_as_of"], "2026-12")
        web_by_id = {m["id"]: m for m in web_cat["models"]}
        inst_by_id = install_catalog.CATALOG_BY_ID

        expected_ids = set(EXPECTED_OFFICIAL_PRICES_2026_12.keys())
        self.assertEqual(set(web_by_id.keys()), expected_ids)
        self.assertEqual(set(inst_by_id.keys()), expected_ids)

        for mid, expected_price in EXPECTED_OFFICIAL_PRICES_2026_12.items():
            # 1. Exact parity against verified Dec 2026 official provider prices
            self.assertEqual(web_api.DEFAULT_API_PRICES[mid], expected_price)
            self.assertEqual(web_by_id[mid]["api_price"], expected_price)
            self.assertEqual(dict(inst_by_id[mid].api_price), expected_price)

            # 2. Exact cross-module parity across catalog.py, web_api.py, and config_store.py
            migrated = config_store.migrate_legacy_config(
                {"model_id": mid, "model_path": f"/models/{mid}.gguf"}
            )
            self.assertEqual(migrated.config["api_price"], expected_price)
            self.assertEqual(dict(inst_by_id[mid].api_price), web_by_id[mid]["api_price"])
            self.assertEqual(dict(inst_by_id[mid].api_price), migrated.config["api_price"])

    def test_cold_imports_have_no_circular_dependency(self) -> None:
        for mod in (
            "maya_app.install.catalog",
            "maya_app.serve.web_api",
            "maya_app.config_store",
            "maya_app.cli",
            "maya_app.launch",
        ):
            proc = subprocess.run(
                [sys.executable, "-c", f"import {mod}"],
                cwd=str(REPO_ROOT),
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, msg=f"import {mod} failed: {proc.stderr}")

    def test_cli_launch_subcommand_and_install_module_kwargs(self) -> None:
        self.assertIn("launch", cli.SUBCOMMANDS)

        with tempfile.TemporaryDirectory(prefix="maya-p5-cli-") as td:
            with mock.patch("maya_app.launch.main", return_value=0) as m_launch:
                rc = cli.main(["--data-dir", td, "launch", "--dry-run"])
            self.assertEqual(rc, 0)
            m_launch.assert_called_once()
            passed = m_launch.call_args[0][0]
            self.assertEqual(passed[0], "launch")
            self.assertIn("--data-dir", passed)
            self.assertIn("--dry-run", passed)

            # Verify cli._cmd_install passes index_or_urls and module_id via signed index + atomic release_set.
            from maya_app.install import crypto as _cr
            priv, pub = _cr.generate_ed25519_keypair(force_pure_python=True)
            signed_idx = _cr.sign_index(
                {
                    "schema": 1,
                    "repo": "mw00/MayaEngine",
                    "repo_id": 1407997858,
                    "core": {"latest": "2.0.0", "2.0.0": {"url": "https://github.com/mw00/MayaEngine/releases/download/v2.0.0/c.zip", "sha256": "a" * 64}},
                    "modules": {"qwen4moe": {"latest": "2.0.0", "2.0.0": {"url": "https://github.com/mw00/MayaEngine/releases/download/v2.0.0/m.zip", "sha256": "b" * 64}}},
                },
                priv,
                key_id="test-key",
                force_pure_python=True,
            )
            idx_file = Path(td) / "index.json"
            idx_file.write_text(json.dumps(signed_idx), encoding="utf-8")
            fake_res = mock.Mock(kind="module", item_id="qwen4moe", version="2.0.0", install_dir=Path(td))
            with mock.patch("maya_app.install.InstallManager.install_module", return_value=fake_res) as m_inst:
                rc2 = cli._cmd_install(
                    [
                        "--data-dir", td,
                        "--index", str(idx_file),
                        "--public-key", pub.hex(),
                        "--allow-dry-run-index",
                        "--module", "qwen4moe",
                        "--version", "2.0.0",
                    ],
                    data_dir=Path(td),
                )
            self.assertEqual(rc2, 0)
            m_inst.assert_called_once()
            _, kwargs = m_inst.call_args
            self.assertEqual(kwargs["module_id"], "qwen4moe")
            self.assertEqual(kwargs["version"], "2.0.0")
            self.assertIsInstance(kwargs["index_or_urls"], dict)

    def test_unified_runtime_parity_preserves_phase2_and_phase3a_contracts(self) -> None:
        secret = "opaque_unified_secret_4242"
        payload = {
            "plan": {
                "schema": 1,
                "target": "maya_app",
                "subcommand": "serve",
                "model_id": "qwen4moe",
                "options": {"model": "qwen4moe", "api_key": secret, "port": 8080},
                "engine_command": ["/opt/maya-core", "--api-key", secret],
                "engine_env": {"MY_SECRET_TOKEN": secret, "SYCL_CACHE_PERSISTENT": "1"},
                "env": {"ONEAPI_DEVICE_SELECTOR": "level_zero:0", "PRIVATE_KEY": secret},
            }
        }
        san = runtime_parity.sanitize_bench_payload(payload)
        dumped = json.dumps(san)
        self.assertNotIn(secret, dumped)
        self.assertNotIn("engine_command", san["plan"])
        self.assertNotIn("engine_env", san["plan"])
        self.assertEqual(san["plan"]["env"], {"ONEAPI_DEVICE_SELECTOR": "level_zero:0"})
        self.assertEqual(san["plan"]["model_id"], "qwen4moe")

        disp = runtime_parity.sanitize_plan_for_display(payload["plan"])
        self.assertNotIn(secret, json.dumps(disp))
        self.assertEqual(runtime_parity.redact_argv_secrets(["--api-key", secret])[1], "<redacted>")
        self.assertEqual(runtime_parity.redact_cli_args(["--token=" + secret])[0], "--token=<redacted>")


if __name__ == "__main__":
    unittest.main()
