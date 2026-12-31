# SPDX-License-Identifier: Apache-2.0
# Spec: docs/maya-core/spec/modules.md
"""Unit tests for Task H14: clean-room maya_app registry, CLI aliases, and config store."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
import warnings
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import maya_app  # noqa: E402
from maya_app import cli_aliases, config_store, registry  # noqa: E402

MODELS_DIR = REPO_ROOT / "models"


def _sample_manifest(mid: str = "ds4", **overrides):
    data = {
        "schema": 1,
        "id": mid,
        "display_name": f"Sample {mid}",
        "module_abi": {"major": 1, "minor": 0},
        "formats": ["gguf"],
        "gguf_architecture": [mid],
        "hf_model_types": [mid],
        "capabilities": {"vision": False, "mtp": False, "parallel": True},
        "hardware": {"backends": ["cpu", "cuda"], "min_cuda_cc": 60},
        "config_schema": {"n_layer": "u32", "n_embd": "u32", "flag": "bool"},
        "metadata_keys": ["general.architecture"],
        "defaults": {"ctx_max": 131072, "temperature": 0.7},
        "chat": {"template": "from_model"},
        "info_keys": [{"key": "kv_format", "label": "KV format", "unit": "enum"}],
        "tests": {"prompts": 2},
    }
    data.update(overrides)
    return data


def _write_manifest(path: Path, data: dict) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(data, handle)
    return path


class RegistryDiscoveryAndScopeTests(unittest.TestCase):
    def test_real_repo_manifests_strict_six_model_scope(self):
        reg = registry.load_registry(MODELS_DIR)
        expected_in_scope = sorted(registry.IN_SCOPE_MODEL_IDS)
        self.assertEqual(reg.ids(), expected_in_scope)
        self.assertEqual(len(reg), 6)

        # Top-level out-of-scope manifests must be filtered loudly; Phase 5B P0-01 removed
        # out-of-scope variant entries (glm53-744b, ik2-small) from production in-scope manifests.
        self.assertEqual(sorted(reg.out_of_scope.keys()), ["ling", "mm3", "qwen38"])
        self.assertEqual(sorted(reg.out_of_scope_variants.keys()), [])
        self.assertEqual(reg.out_of_scope_ids(), ["ling", "mm3", "qwen38"])

        # Loud notices and warnings emitted for every discovered out-of-scope model.
        notice_ids = sorted(n.model_id for n in reg.scope_notices)
        self.assertEqual(notice_ids, ["ling", "mm3", "qwen38"])
        for oos_id in ("ling", "mm3", "qwen38"):
            self.assertTrue(
                any("OUT OF SCOPE" in w and oos_id in w for w in reg.warnings),
                f"expected loud OUT OF SCOPE warning for {oos_id}",
            )

        report = reg.scope_report()
        self.assertTrue(report["strict_scope"])
        self.assertEqual(report["in_scope_missing"], [])
        self.assertEqual(report["in_scope_discovered"], expected_in_scope)
        self.assertEqual(report["out_of_scope_discovered"], ["ling", "mm3", "qwen38"])

    def test_in_scope_manifests_schema_compatibility(self):
        reg = registry.load_registry(MODELS_DIR)
        for mid in registry.IN_SCOPE_MODEL_IDS:
            manifest = reg.get(mid)
            self.assertEqual(manifest.id, mid)
            self.assertEqual(manifest.schema, 1)
            self.assertTrue(manifest.in_scope)
            self.assertTrue(manifest.abi_compatible(1, 0))
            self.assertTrue(manifest.formats)
            self.assertTrue(manifest.gguf_architectures)
            self.assertEqual(manifest.to_dict(), manifest.raw)
            ok, reason = reg.abi_check(mid)
            self.assertTrue(ok)
            self.assertEqual(reason, "")

        # Verify production manifests keep only in-scope variants (Phase 5B P0-01)
        # while registry variant filtering still isolates legacy out-of-scope variants when present.
        glm = reg.get("glm53")
        self.assertEqual([v["id"] for v in glm.in_scope_variants], ["glm53-flash"])
        self.assertEqual([oos for oos, _ in glm.out_of_scope_variants], [])

        ik2 = reg.get("ik2")
        self.assertEqual([v["id"] for v in ik2.in_scope_variants], ["inkling2-mini"])
        self.assertEqual([oos for oos, _ in ik2.out_of_scope_variants], [])

        glm_raw = dict(glm.to_dict())
        glm_raw["variants"] = list(glm.variants) + [{"id": "glm53-744b", "display_name": "GLM-5.3 744B"}]
        glm_synth = registry.Manifest.from_dict(glm_raw)
        self.assertEqual([oos for oos, _ in glm_synth.out_of_scope_variants], ["glm53-744b"])

        ik2_raw = dict(ik2.to_dict())
        ik2_raw["variants"] = list(ik2.variants) + [{"id": "ik2-small", "display_name": "Inkling 2 Small"}]
        ik2_synth = registry.Manifest.from_dict(ik2_raw)
        self.assertEqual([oos for oos, _ in ik2_synth.out_of_scope_variants], ["ik2-small"])

    def test_out_of_scope_models_rejected_loudly(self):
        reg = registry.load_registry(MODELS_DIR)
        out_of_scope_queries = [
            "mm3",
            "minimax",
            "minimax-m3.1-flash",
            "ling",
            "ling3_2",
            "qwen38",
            "qwen3.8",
            "glm53-744b",
            "glm-5.3-744b",
            "ik2-small",
            "inkling2-small",
            "inkling-2-small",
        ]
        for name in out_of_scope_queries:
            with self.subTest(name=name):
                self.assertFalse(reg.is_in_scope(name))
                self.assertTrue(reg.is_out_of_scope(name))
                with self.assertRaises(registry.OutOfScopeModelError) as ctx:
                    reg.get(name)
                self.assertIn("OUT OF SCOPE", str(ctx.exception))
                self.assertIn("qwen4moe", str(ctx.exception))
                with self.assertRaises(registry.OutOfScopeModelError):
                    reg.check_scope(name)

        # Opt-in inspection of out-of-scope top-level manifests works when requested explicitly.
        mm3 = reg.get("mm3", allow_out_of_scope=True)
        self.assertEqual(mm3.id, "mm3")
        self.assertFalse(mm3.in_scope)

    def test_select_in_scope_and_out_of_scope_architectures(self):
        reg = registry.load_registry(MODELS_DIR)
        expected_routes = {
            ("gguf", "qwen4exp"): "qwen4moe",
            ("gguf", "inkling2"): "ik2",
            ("gguf", "inkling2_loop"): "ik2",
            ("gguf", "nemochonk"): "nemochonk",
            ("gguf", "glm5-next"): "glm53",
            ("gguf", "deepseek41"): "ds4",
            ("gguf", "hy4_flash"): "hy4",
            ("gguf", "hy_v4_flash"): "hy4",
        }
        for (fmt, arch), expected_id in expected_routes.items():
            with self.subTest(fmt=fmt, arch=arch):
                self.assertEqual(reg.select(fmt, arch).id, expected_id)

        for arch, expected_oos in (("minimax_m3", "mm3"), ("ling3_2", "ling"), ("qwen38", "qwen38")):
            with self.subTest(out_of_scope_arch=arch):
                with self.assertRaises(registry.OutOfScopeModelError) as ctx:
                    reg.select("gguf", arch)
                self.assertEqual(ctx.exception.model_id, expected_oos)

        with self.assertRaises(registry.UnknownArchitectureError) as ctx:
            reg.select("gguf", "nonexistent_arch")
        self.assertIn("nonexistent_arch", str(ctx.exception))

    def test_manifest_validation_discriminators_and_duplicates(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            models = root / "models"
            _write_manifest(models / "ds4" / "manifest.json", _sample_manifest("ds4", gguf_architecture=["shared"]))
            _write_manifest(
                models / "hy4" / "manifest.json",
                _sample_manifest("hy4", gguf_architecture=["shared"], discriminators={"tier": "fast"}),
            )
            _write_manifest(models / "broken" / "manifest.json", {"schema": 99})
            reg = registry.load_registry(models)
            self.assertEqual(reg.select("gguf", "shared").id, "ds4")
            self.assertEqual(reg.select("gguf", "shared", {"tier": "fast"}).id, "hy4")
            self.assertTrue(any("unsupported manifest schema" in w for w in reg.warnings))

            # Duplicate JSON key rejected cleanly.
            dup_file = root / "dup.json"
            dup_file.write_text('{"schema": 1, "schema": 1}', encoding="utf-8")
            with self.assertRaises(registry.ManifestError) as ctx:
                registry.Manifest.load(dup_file)
            self.assertIn("duplicate JSON key", str(ctx.exception))

            # Duplicate module id across models/ and staged/ rejected.
            staged = root / "staged"
            _write_manifest(staged / "ds4" / "manifest.json", _sample_manifest("ds4"))
            reg_dup = registry.load_registry(models, staged_dir=staged)
            self.assertIn("ds4", reg_dup.rejected)
            with self.assertRaises(registry.UnknownModelError):
                reg_dup.get("ds4")


class CliAliasesTests(unittest.TestCase):
    def setUp(self):
        self.reg = registry.load_registry(MODELS_DIR)

    def test_six_in_scope_quant_aliases(self):
        cases = [
            ("--qwen4moe-quant", "UD-Q4_K_XL", "qwen4moe"),
            ("--ds4-quant", "maya-s", "ds4"),
            ("--hy4-quant", "maya-xs", "hy4"),
            ("--ik2-quant", "maya-l", "ik2"),
            ("--nemochonk-quant", "maya-m", "nemochonk"),
            ("--glm53-quant", "maya-xs", "glm53"),
        ]
        for flag, quant, expected_model in cases:
            with self.subTest(flag=flag):
                res = cli_aliases.translate_cli_args([flag, quant], registry=self.reg)
                self.assertEqual(res.options["model"], expected_model)
                self.assertEqual(res.options["quant"], quant)
                self.assertEqual(res.canonical_argv, ["--model", expected_model, "--quant", quant])
                self.assertEqual(len(res.hits), 1)
                self.assertEqual(res.hits[0].legacy_flag, flag)
                self.assertEqual(res.hits[0].implied_model, expected_model)
                self.assertEqual(res.hits[0].status, "deprecated")
                self.assertEqual(res.out_of_scope_models, [])

                # Also verify `--flag=value` syntax.
                res_eq = cli_aliases.translate_cli_args([f"{flag}={quant}"], registry=self.reg)
                self.assertEqual(res_eq.options, res.options)
                self.assertEqual(res_eq.canonical_argv, res.canonical_argv)

    def test_engine_core_and_general_setup_serve_aliases(self):
        res = cli_aliases.translate_cli_args(
            [
                "--engine", "core",
                "--qwen4moe-quant", "Q4_K_M",
                "--qwen4moe-kv", "int8",
                "--context", "65536",
                "--gpu", "0",
                "--threads", "16",
                "--prefill", "auto",
                "--no-vision",
                "--backend", "intel",
                "--pack", "/models/qwen4",
                "--ablation", "off",
                "--repeatable",
            ],
            registry=self.reg,
        )
        self.assertEqual(res.options["engine"], "maya-core")
        self.assertEqual(res.options["model"], "qwen4moe")
        self.assertEqual(res.options["quant"], "Q4_K_M")
        self.assertEqual(res.options["kv"], "q8")
        self.assertEqual(res.options["ctx_max"], "65536")
        self.assertEqual(res.options["gpus"], "0")
        self.assertEqual(res.options["cpu_threads"], "16")
        self.assertEqual(res.options["prefill_chunk"], "auto")
        self.assertEqual(res.options["vision"], "off")
        self.assertEqual(res.options["backend"], "sycl")
        self.assertEqual(res.options["model_path"], "/models/qwen4")
        self.assertEqual(res.options["ablate_default"], "off")
        self.assertIn("--repeatable", res.passthrough)
        self.assertNotIn("--engine", res.canonical_argv)
        self.assertIn("--max-context", res.canonical_argv)
        self.assertIn("sycl", res.canonical_argv)

        # `--engine legacy` warns by default and raises when strict.
        res_legacy = cli_aliases.translate_cli_args(["--engine", "legacy"])
        self.assertEqual(res_legacy.options["engine"], "legacy")
        self.assertTrue(any("unsupported" in w for w in res_legacy.warnings))
        with self.assertRaises(cli_aliases.CliAliasError):
            cli_aliases.translate_cli_args(["--engine", "legacy"], reject_legacy_engine=True)

    def test_manifest_model_aliases_and_out_of_scope_handling(self):
        res = cli_aliases.translate_cli_args(
            ["--model", "deepseek-v4.1-flash", "--backend", "cuda"],
            registry=self.reg,
        )
        self.assertEqual(res.options["model"], "ds4")
        self.assertEqual(res.options["backend"], "cuda")
        self.assertEqual(res.out_of_scope_models, [])
        # Canonical `--backend cuda` should not emit a backend deprecation hit.
        self.assertFalse(any(h.legacy_flag == "--backend" for h in res.hits))

        # Out-of-scope legacy quant flags and --model values
        for argv, expected_oos in (
            (["--mm3-quant", "maya-xs"], "mm3"),
            (["--qwen-quant", "q5_k_m"], "qwen38"),
            (["--ling-quant", "q4"], "ling"),
            (["--model", "glm53-744b"], "glm53-744b"),
            (["--model", "inkling-2-small"], "ik2-small"),
        ):
            with self.subTest(argv=argv):
                soft = cli_aliases.translate_cli_args(argv, registry=self.reg, reject_out_of_scope=False)
                self.assertIn(expected_oos, soft.out_of_scope_models)
                self.assertTrue(any("OUT OF SCOPE" in w for w in soft.warnings))
                with self.assertRaises(registry.OutOfScopeModelError) as ctx:
                    cli_aliases.translate_cli_args(argv, registry=self.reg, reject_out_of_scope=True)
                self.assertEqual(ctx.exception.model_id, expected_oos)

    def test_conflicts_precedence_and_metadata(self):
        # Conflicting implied models raise CliAliasError.
        with self.assertRaises(cli_aliases.CliAliasError):
            cli_aliases.translate_cli_args(["--ds4-quant", "maya-s", "--hy4-quant", "maya-xs"])

        # Missing required value raises CliAliasError.
        with self.assertRaises(cli_aliases.CliAliasError):
            cli_aliases.translate_cli_args(["--ds4-quant"])

        # Explicit canonical option wins over legacy alias.
        res = cli_aliases.translate_cli_args(["--context", "32768", "--max-context", "131072"])
        self.assertEqual(res.options["ctx_max"], "131072")
        self.assertTrue(any("overrides" in w for w in res.warnings))

        spec = cli_aliases.canonical_flag_for("--ds4-quant")
        self.assertIsNotNone(spec)
        self.assertEqual(spec.canonical_flag, "--quant")
        self.assertEqual(spec.implied_model, "ds4")
        table = cli_aliases.describe_aliases()
        self.assertGreaterEqual(len(table), 20)
        self.assertTrue(all("legacy_flag" in row and "canonical_key" in row for row in table))


class ConfigStoreTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.store = config_store.ConfigStore(self.root)
        self.reg = registry.load_registry(MODELS_DIR)

    def test_config_path_and_scope_enforcement(self):
        self.assertEqual(self.store.path_for("ds4"), self.root / "maya-ds4.json")
        self.assertEqual(self.store.path_for("deepseek"), self.root / "maya-ds4.json")
        for oos_id in registry.OUT_OF_SCOPE_MODEL_IDS:
            with self.subTest(oos_id=oos_id):
                with self.assertRaises(registry.OutOfScopeModelError):
                    self.store.path_for(oos_id)

    def test_diff_config_structured_summary(self):
        old = {
            "gpus": [0],
            "settings": {"ctx_max": 65536, "kv": "f16", "flag": 1},
            "env": {"A": "1", "B": "2"},
            "installer": {"written": "2026-12-01"},
        }
        new = {
            "gpus": [0, 1],
            "settings": {"ctx_max": 131072, "kv": "f16", "flag": True, "parallel": 2},
            "env": {"A": "1"},
            "installer": {"written": "2026-12-26"},
        }
        diff = config_store.diff_config(old, new)
        self.assertTrue(diff.has_changes)
        paths = {c.path: c.kind for c in diff.changes}
        self.assertEqual(paths["gpus"], "changed")
        self.assertEqual(paths["settings.ctx_max"], "changed")
        self.assertEqual(paths["settings.flag"], "changed")  # int 1 != bool True
        self.assertEqual(paths["settings.parallel"], "added")
        self.assertEqual(paths["env.B"], "removed")
        self.assertNotIn("installer.written", paths)
        summary = diff.summary()
        self.assertIn("gpus", summary)
        self.assertIn("settings.ctx_max", summary)
        as_dict = diff.to_dict()
        self.assertTrue(as_dict["has_changes"])
        self.assertEqual(len(as_dict["changes"]), 5)

        empty = config_store.diff_config(old, {**old, "installer": {"written": "2026-12-26"}})
        self.assertFalse(empty.has_changes)
        self.assertEqual(empty.summary(), "no changes")

    def test_idempotent_save_atomic_write_and_bak_preservation(self):
        ds4_manifest = self.reg.get("ds4")
        base_cfg = {
            "model_id": "ds4",
            "model_path": "/models/ds4/deepseek41.gguf",
            "backend": "cuda",
            "quant": "maya-s",
            "gpus": [0],
            "settings": {"ctx_max": 131072, "temperature": 1.0},
            "args": ["--repeatable"],
            "env": {"MY_FLAG": "1"},
            "installer": {"written": "2026-12-26T10:00:00Z"},
        }

        # 1) Initial creation: changed=True, no .bak file yet, no leftover .tmp files.
        r1 = self.store.save("ds4", base_cfg, manifest=ds4_manifest)
        self.assertTrue(r1.changed)
        self.assertIsNone(r1.backup_path)
        self.assertTrue(r1.path.is_file())
        bak_path = self.store.backup_for("ds4")
        self.assertFalse(bak_path.exists())
        self.assertEqual(list(self.root.glob("*.tmp")), [])

        first_bytes = r1.path.read_bytes()

        # 2) Identical re-save (only installer.written differs): idempotent no-op, no .bak created.
        same_cfg = {**base_cfg, "installer": {"written": "2026-12-26T11:00:00Z"}}
        r2 = self.store.save("ds4", same_cfg, manifest=ds4_manifest)
        self.assertFalse(r2.changed)
        self.assertFalse(r2.diff.has_changes)
        self.assertIsNone(r2.backup_path)
        self.assertFalse(bak_path.exists())
        self.assertEqual(r1.path.read_bytes(), first_bytes)

        # 3) Real modification: writes prior bytes atomically to .bak and updates config.
        updated_cfg = {
            **base_cfg,
            "gpus": [0, 1],
            "settings": {"ctx_max": 262144, "temperature": 1.0},
            "installer": {"written": "2026-12-26T12:00:00Z"},
        }
        r3 = self.store.save("ds4", updated_cfg, manifest=ds4_manifest)
        self.assertTrue(r3.changed)
        self.assertEqual(r3.backup_path, bak_path)
        self.assertTrue(bak_path.is_file())
        self.assertEqual(bak_path.read_bytes(), first_bytes)
        self.assertIn("gpus", r3.diff.summary())
        self.assertIn("settings.ctx_max", r3.diff.summary())
        self.assertEqual(list(self.root.glob("*.tmp")), [])

        updated_bytes = r3.path.read_bytes()
        bak_bytes_after_r3 = bak_path.read_bytes()

        # 4) Second identical save after modification: no diff, file unchanged, .bak preserved!
        r4 = self.store.save(
            "ds4",
            {**updated_cfg, "installer": {"written": "2026-12-26T13:00:00Z"}},
            manifest=ds4_manifest,
        )
        self.assertFalse(r4.changed)
        self.assertFalse(r4.diff.has_changes)
        self.assertIsNone(r4.backup_path)
        self.assertEqual(r4.path.read_bytes(), updated_bytes)
        self.assertEqual(bak_path.read_bytes(), bak_bytes_after_r3)

        # Verify list_configs ignores .bak files.
        self.assertEqual(self.store.list_configs(), [self.root / "maya-ds4.json"])

    def test_user_overrides_custom_env_and_manual_args_preserved(self):
        initial = {
            "model_id": "glm53",
            "model_path": "/models/glm53/model.gguf",
            "backend": "cuda",
            "gpus": [0],
            "settings": {"ctx_max": 65536, "parallel": 4},
            "args": ["--ablate", "/models/ablate.gguf", "--repeatable"],
            "env": {
                "USER_CUSTOM_VAR": "keep-me",
                "PINNED_VAR": "from-user",
                "MANAGED_VAR": "old",
            },
            "user_overrides": {
                "settings": {"parallel": 4, "ctx_max": 65536},
                "env": {"PINNED_VAR": "from-user"},
                "args": ["--spec-min-p", "0.73"],
                "gpus": [0],
            },
            "server": {"thinking_budget": 4096, "port": 8090},
        }
        r1 = self.store.save("glm53", initial)
        self.assertTrue(r1.changed)
        self.assertIn("--spec-min-p", r1.config["args"])

        # Re-save from a fresh setup pass that tries to overwrite settings, gpus, env, and args.
        resave_incoming = {
            "model_id": "glm53",
            "model_path": "/models/glm53/model.gguf",
            "backend": "cuda",
            "gpus": [0, 1, 2],
            "settings": {"ctx_max": 131072, "parallel": 1, "temperature": 0.7},
            "args": ["--spec-min-p", "0.50", "--kv-streaming", "on"],
            "env": {"PINNED_VAR": "setup-default", "MANAGED_VAR": "new"},
            "server": {},
        }
        r2 = self.store.save("glm53", resave_incoming)
        self.assertTrue(r2.changed)
        cfg = self.store.load("glm53").config

        # Pinned user_overrides win over incoming setup defaults.
        self.assertEqual(cfg["gpus"], [0])
        self.assertEqual(cfg["settings"]["parallel"], 4)
        self.assertEqual(cfg["settings"]["ctx_max"], 65536)
        self.assertEqual(cfg["settings"]["temperature"], 0.7)  # Non-overridden new setting applied.

        # Custom env preserved, pinned env wins, non-pinned managed env updated.
        self.assertEqual(cfg["env"]["USER_CUSTOM_VAR"], "keep-me")
        self.assertEqual(cfg["env"]["PINNED_VAR"], "from-user")
        self.assertEqual(cfg["env"]["MANAGED_VAR"], "new")

        # Manual args preserved without duplicates, pinned override arg replaces conflicting incoming flag.
        self.assertIn("--ablate", cfg["args"])
        self.assertIn("/models/ablate.gguf", cfg["args"])
        self.assertIn("--repeatable", cfg["args"])
        self.assertIn("--kv-streaming", cfg["args"])
        self.assertEqual(cfg["args"].count("--spec-min-p"), 1)
        self.assertEqual(cfg["args"][cfg["args"].index("--spec-min-p") + 1], "0.73")

        # Server custom settings preserved when omitted in incoming.
        self.assertEqual(cfg["server"]["thinking_budget"], 4096)
        self.assertEqual(cfg["server"]["port"], 8090)

    def test_legacy_config_keys_migration_and_disk_upgrade(self):
        # Custom manifest declaring extra legacy_config_keys (both explicit arrow mapping and bare key).
        custom_manifest = registry.Manifest.from_dict(
            _sample_manifest(
                "ds4",
                legacy_config_keys=["legacy_engram_mode->settings.engram_mode", "legacy_custom_flag"],
            )
        )
        legacy_payload = {
            "exe": "build/maya-ds4",
            "engine": "legacy",
            "family": "deepseek",
            "backend": "intel",
            "gpu": [0, 1],
            "ctx": 65536,
            "kv_type": "q8",
            "threads": 12,
            "pack": "/models/ds4/pack",
            "port": 8088,
            "thinking_budget": 2048,
            "legacy_engram_mode": "direct_io",
            "legacy_custom_flag": "enabled",
            "args": ["--pack", "/models/ds4/pack", "--ctx", "32768", "--repeatable"],
            "env": {"MY_ENV": "abc"},
            "installer": {"family": "deepseek", "written": "2026-10-01 12:00"},
        }

        cfg_path = self.store.path_for("ds4")
        legacy_bytes = (json.dumps(legacy_payload, indent=2) + "\n").encode("utf-8")
        cfg_path.write_bytes(legacy_bytes)

        # Reading with migrate=True yields canonical schema and lists migrated keys.
        loaded = self.store.load("ds4", manifest=custom_manifest)
        self.assertTrue(loaded.was_migrated)
        c = loaded.config
        self.assertEqual(c["schema_version"], config_store.CONFIG_SCHEMA_VERSION)
        self.assertEqual(c["model_id"], "ds4")
        self.assertEqual(c["engine"], "maya-core")
        self.assertEqual(c["exe"], "build/maya-core")
        self.assertEqual(c["backend"], "sycl")
        self.assertEqual(c["gpus"], [0, 1])
        self.assertEqual(c["model_path"], "/models/ds4/pack")
        self.assertEqual(c["settings"]["ctx_max"], 65536)
        self.assertEqual(c["settings"]["kv"], "q8")
        self.assertEqual(c["settings"]["cpu_threads"], 12)
        self.assertEqual(c["settings"]["engram_mode"], "direct_io")
        self.assertEqual(c["settings"]["legacy_custom_flag"], "enabled")
        self.assertEqual(c["server"]["port"], 8088)
        self.assertEqual(c["server"]["thinking_budget"], 2048)
        self.assertEqual(c["args"], ["--repeatable"])
        self.assertEqual(c["env"], {"MY_ENV": "abc"})
        self.assertEqual(c["installer"]["family"], "ds4")
        self.assertEqual(c["installer"]["legacy_family"], "deepseek")
        for expected_key in ("exe", "engine", "gpu", "ctx", "kv_type", "backend", "legacy_engram_mode", "legacy_custom_flag"):
            self.assertIn(expected_key, loaded.migrated_keys)

        # Saving migrated canonical config over legacy file creates .bak with exact legacy bytes.
        r_save = self.store.save("ds4", c, manifest=custom_manifest)
        self.assertTrue(r_save.changed)
        bak_path = self.store.backup_for("ds4")
        self.assertEqual(r_save.backup_path, bak_path)
        self.assertEqual(bak_path.read_bytes(), legacy_bytes)

        # Second save of the migrated config is a true idempotent no-op preserving .bak.
        r_again = self.store.save("ds4", c, manifest=custom_manifest)
        self.assertFalse(r_again.changed)
        self.assertFalse(r_again.diff.has_changes)
        self.assertEqual(bak_path.read_bytes(), legacy_bytes)

    def test_migration_schema_validation_rejects_bad_types(self):
        ds4_manifest = self.reg.get("ds4")
        with self.assertRaises(registry.ConfigValidationError):
            config_store.migrate_legacy_config(
                {"model_id": "ds4", "settings": {"n_layer": "forty"}},
                manifest=ds4_manifest,
            )

    def test_public_package_exports(self):
        self.assertEqual(maya_app.IN_SCOPE_MODEL_IDS, registry.IN_SCOPE_MODEL_IDS)
        self.assertEqual(maya_app.OUT_OF_SCOPE_MODEL_IDS, registry.OUT_OF_SCOPE_MODEL_IDS)
        self.assertIs(maya_app.translate_cli_args, cli_aliases.translate_cli_args)
        self.assertIs(maya_app.diff_config, config_store.diff_config)
        self.assertIs(maya_app.ConfigStore, config_store.ConfigStore)


class ResourceWarningCleanlinessTest(unittest.TestCase):
    def test_zero_resource_warnings_across_full_workflow(self):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", ResourceWarning)
            reg = registry.load_registry(MODELS_DIR)
            cli_aliases.translate_cli_args(["--ds4-quant", "maya-s", "--engine", "core"], registry=reg)
            with tempfile.TemporaryDirectory() as tmp:
                store = config_store.ConfigStore(tmp)
                store.save("ds4", {"model_id": "ds4", "gpus": [0]})
                store.save("ds4", {"model_id": "ds4", "gpus": [0, 1]})
                store.save("ds4", {"model_id": "ds4", "gpus": [0, 1]})
                store.load("ds4")
        resource_warnings = [w for w in caught if issubclass(w.category, ResourceWarning)]
        self.assertEqual(resource_warnings, [])


class TokenizerAndInklingScopeRegressionTests(unittest.TestCase):
    def test_hf_unicode_property_split_and_gguf_pre_profiles(self):
        from maya_app.tok import gguf_loader

        # Qwen4-35B-A3B-FITQ tokenizer.json uses Unicode property escapes \p{L}, \p{M}, \p{N}
        qwen_pat = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
        compiled = gguf_loader._compile_hf_regex(qwen_pat)
        pieces = compiled.findall("Hello, world! 123 café")
        self.assertEqual("".join(pieces), "Hello, world! 123 café")
        self.assertIn("Hello", pieces)
        self.assertIn("1", pieces)
        self.assertIn(" café", pieces)

        # GGUF pre-tokenizer profiles for Hy4.1-Flash ('hy_v4') and DeepSeek-V4.1 ('deepseek3')
        for prof in ("hy_v4", "deepseek3"):
            with self.subTest(profile=prof):
                self.assertIn(prof, gguf_loader._GGUF_PRE_PROFILES)
                rules = gguf_loader._GGUF_PRE_PROFILES[prof]
                self.assertTrue(len(rules) > 0)
                regex_rules = [r for r in rules if r.pattern is not None]
                self.assertTrue(len(regex_rules) > 0)
                toks = regex_rules[0].pattern.findall("Testing hy_v4 and deepseek3: 42!")
                self.assertTrue(len(toks) > 0)

    def test_inkling2_mini_num_loops_accepted_and_small_still_rejected(self):
        reg = registry.load_registry(MODELS_DIR)
        # Real Inkling-2-Mini-Maya-L-NVFP4 metadata: 48 virtual layers (16x3 loops), 2304 dim, inkling2.num_loops=3
        mini_meta = {
            "general.architecture": "inkling2",
            "general.name": "Inkling-2-Mini-Maya-L-NVFP4",
            "inkling2.block_count": 48,
            "inkling2.embedding_length": 2304,
            "inkling2.num_loops": 3,
        }
        m = reg.select("gguf", "inkling2", mini_meta)
        self.assertEqual(m.id, "ik2")

        # Retired Inkling 2 Small (48L / 2304 dim / 1 loop) MUST still be rejected
        small_meta_1loop = {
            "general.architecture": "inkling2",
            "general.name": "Inkling-2-Small-Q4",
            "inkling2.block_count": 48,
            "inkling2.embedding_length": 2304,
            "inkling2.num_loops": 1,
        }
        with self.assertRaises(registry.OutOfScopeModelError):
            reg.select("gguf", "inkling2", small_meta_1loop)

        # Retired Inkling 2 Small without explicit num_loops (48L / 4608 dim) MUST still be rejected
        small_meta_wide = {
            "general.architecture": "inkling2",
            "general.name": "Inkling-2-Unknown",
            "inkling2.block_count": 48,
            "inkling2.embedding_length": 4608,
        }
        with self.assertRaises(registry.OutOfScopeModelError):
            reg.select("gguf", "inkling2", small_meta_wide)

        # Verify inspect_gguf_header_metadata preserves inkling2.num_loops from real GGUF headers
        from maya_app.tok import gguf_loader
        with tempfile.TemporaryDirectory() as td:
            gp = Path(td) / "Inkling-2-Mini-Maya-L-NVFP4.gguf"
            gp.write_bytes(gguf_loader.write_gguf_metadata(mini_meta))
            parsed = registry.inspect_gguf_header_metadata(gp)
            self.assertIsNotNone(parsed)
            self.assertEqual(parsed.get("inkling2.num_loops"), 3)
            self.assertEqual(reg.select("gguf", "inkling2", parsed).id, "ik2")


if __name__ == "__main__":
    unittest.main()
