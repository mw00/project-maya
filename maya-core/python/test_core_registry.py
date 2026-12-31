# SPDX-License-Identifier: Apache-2.0
# Spec: docs/maya-core/spec/modules.md
"""Unit tests for maya-core/python/core_registry.py (standard library only)."""

from __future__ import annotations

import contextlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import core_registry as cr  # noqa: E402

MODELS_DIR = HERE.parents[1] / "models"
EXPECTED_IDS = ["ds4", "glm53", "hy4", "ik2", "ling", "mm3", "nemochonk", "qwen38", "qwen4moe"]


def sample_manifest(mid: str = "sample", **extra):
    data = {
        "schema": 1,
        "id": mid,
        "display_name": "Sample Model",
        "module_abi": {"major": 1, "minor": 0},
        "formats": ["gguf"],
        "gguf_architecture": [mid],
        "hf_model_types": [mid],
        "capabilities": {"vision": False, "mtp": False, "parallel": True},
        "hardware": {"backends": ["cpu", "cuda"], "min_cuda_cc": 60},
        "config_schema": {"n_layer": "u32", "temperature": "f32", "flag": "bool", "name": "str"},
        "metadata_keys": ["general.architecture", f"{mid}.block_count"],
        "defaults": {"temperature": 0.7, "ctx_max": 4096},
        "info_keys": [{"key": "kv", "label": "KV", "unit": "enum"}],
        "tests": {"prompts": 2},
        "chat": {"template": "from_model"},
    }
    data.update(extra)
    return data


def write_manifest(path: Path, data) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


class ManifestTests(unittest.TestCase):
    def test_repository_manifests_load(self):
        registry = cr.load_registry(MODELS_DIR)
        self.assertEqual(registry.ids(), EXPECTED_IDS)
        self.assertEqual(registry.warnings, [])
        for mid in EXPECTED_IDS:
            manifest = registry.get(mid)
            self.assertEqual(manifest.id, mid)
            self.assertEqual(manifest.schema, 1)
            self.assertEqual((manifest.abi.major, manifest.abi.minor), (1, 0))
            self.assertTrue(manifest.formats)
            self.assertTrue(manifest.gguf_architectures)
            if mid != "qwen4moe":
                self.assertTrue(manifest.metadata_keys)
                self.assertTrue(manifest.info_keys)
                self.assertTrue(manifest.config_schema)
            self.assertEqual(manifest.raw["id"], mid)
            self.assertEqual(manifest.to_dict(), manifest.raw)

    def test_qwen38_manifest_fields(self):
        manifest = cr.Manifest.load(MODELS_DIR / "qwen38" / "manifest.json")
        self.assertEqual(manifest.display_name, "Qwen-3.8-Flash-Next")
        self.assertEqual(manifest.formats, ["gguf", "fitq"])
        self.assertEqual(manifest.gguf_architectures, ["qwen38"])
        self.assertEqual(manifest.capabilities, {"vision": True, "mtp": True, "parallel": True})
        self.assertEqual(manifest.config_schema["n_embd"], "u32")
        self.assertIn("qwen38.embedding_length", manifest.metadata_keys)
        self.assertEqual(manifest.defaults["temperature"], 0.7)
        self.assertEqual(manifest.defaults["top_p"], 0.8)
        self.assertEqual(manifest.defaults["ctx_max"], 131072)
        self.assertEqual(manifest.chat, {"template": "from_model"})
        self.assertEqual(manifest.hardware["backends"], ["cpu", "cuda", "hip", "sycl"])

    def test_qwen4moe_legacy_alias(self):
        manifest = cr.Manifest.load(MODELS_DIR / "qwen4moe" / "manifest.json")
        self.assertEqual(manifest.gguf_architectures, ["qwen4exp"])
        self.assertEqual(manifest.cli_aliases, ["maya-qwen4moe"])
        self.assertIn("legacy_engine", manifest.raw)
        self.assertTrue(manifest.raw["legacy_engine"])

    def test_validation_rejections(self):
        cases = [
            ("not an object", ["x"]),
            ("missing schema", {k: v for k, v in sample_manifest().items() if k != "schema"}),
            ("unsupported schema", sample_manifest(schema=2)),
            ("boolean schema", sample_manifest(schema=True)),
            ("invalid id", sample_manifest(id="BadId")),
            ("leading dash id", sample_manifest(id="-bad")),
            ("missing display_name", {k: v for k, v in sample_manifest().items() if k != "display_name"}),
            ("empty display_name", sample_manifest(display_name="")),
            ("missing abi", {k: v for k, v in sample_manifest().items() if k != "module_abi"}),
            ("bad abi field", sample_manifest(module_abi={"major": -1, "minor": 0})),
            ("empty formats", sample_manifest(formats=[])),
            ("unknown format", sample_manifest(formats=["gguf", "unknown"])),
            ("no architectures", sample_manifest(gguf_architecture=[], hf_model_types=[])),
            ("bad discriminator", sample_manifest(discriminators={"k": 5})),
            ("bad capability", sample_manifest(capabilities={"vision": "yes"})),
            ("bad drafter", sample_manifest(capabilities={"drafter": ""})),
            ("bad backend", sample_manifest(hardware={"backends": ["vulkan"]})),
            ("bad cuda cc", sample_manifest(hardware={"min_cuda_cc": -1})),
            ("bad schema type", sample_manifest(config_schema={"n_layer": "i128"})),
            ("bad metadata keys", sample_manifest(metadata_keys=["ok", ""])),
            ("bad info keys", sample_manifest(info_keys=[{"key": "x"}])),
            ("bad chat", sample_manifest(chat=[])),
            ("bad tests", sample_manifest(tests=[])),
            ("bad side files", sample_manifest(side_files={})),
            ("bad license", sample_manifest(license=1)),
        ]
        for label, data in cases:
            with self.subTest(label=label):
                with self.assertRaises(cr.ManifestError):
                    cr.Manifest.from_dict(data)

    def test_load_file_errors(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            dup = root / "dup.json"
            dup.write_text('{"schema": 1, "schema": 1}', encoding="utf-8")
            with self.assertRaises(cr.ManifestError) as ctx:
                cr.Manifest.load(dup)
            self.assertIn("duplicate JSON key", str(ctx.exception))
            bad = root / "bad.json"
            bad.write_bytes(b"\xff\xfe")
            with self.assertRaises(cr.ManifestError):
                cr.Manifest.load(bad)
            missing = root / "missing.json"
            with self.assertRaises(cr.ManifestError):
                cr.Manifest.load(missing)


class RegistryTests(unittest.TestCase):
    def test_select_every_architecture(self):
        registry = cr.load_registry(MODELS_DIR)
        for mid in EXPECTED_IDS:
            manifest = registry.get(mid)
            for fmt in manifest.formats:
                names = manifest.names_for_format(fmt)
                if not names:
                    continue
                chosen = registry.select(fmt, names[0])
                self.assertEqual(chosen.id, mid)

    def test_select_unknown_architecture(self):
        registry = cr.load_registry(MODELS_DIR)
        with self.assertRaises(cr.UnknownArchitectureError) as ctx:
            registry.select("gguf", "no_such_arch")
        message = str(ctx.exception)
        self.assertIn("no_such_arch", message)
        self.assertIn("supported families", message)
        self.assertIn("qwen38", ctx.exception.supported)
        self.assertIn("deepseek4", ctx.exception.supported)

    def test_select_format_mismatch(self):
        registry = cr.load_registry(MODELS_DIR)
        with self.assertRaises(cr.UnknownArchitectureError) as ctx:
            registry.select("exl3", "qwen38")
        self.assertEqual(set(ctx.exception.supported), {"minimax_m3", "deepseek4", "deepseek41", "glm5_3"})

    def test_discriminators_and_ambiguity(self):
        base = cr.Manifest.from_dict(sample_manifest("base"))
        special_data = sample_manifest("special", gguf_architecture=["base"], hf_model_types=["base"])
        special_data["discriminators"] = {"base.variant": "big"}
        special = cr.Manifest.from_dict(special_data)
        registry = cr.Registry()
        registry._add(base)
        registry._add(special)
        self.assertEqual(registry.select("gguf", "base").id, "base")
        self.assertEqual(registry.select("gguf", "base", {"base.variant": "big"}).id, "special")
        self.assertEqual(registry.select("gguf", "base", {"base.variant": "small"}).id, "base")
        twin_data = sample_manifest("twin", gguf_architecture=["base"], hf_model_types=["base"])
        twin_data["discriminators"] = {"base.variant": "big"}
        registry._add(cr.Manifest.from_dict(twin_data))
        with self.assertRaises(cr.AmbiguousModuleError) as ctx:
            registry.select("gguf", "base", {"base.variant": "big"})
        self.assertEqual(set(ctx.exception.candidates), {"special", "twin"})

    def test_scan_duplicate_and_data_dirs(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            models = root / "models"
            data = root / "data"
            staged = root / "staged"
            write_manifest(models / "alpha" / "manifest.json", sample_manifest("alpha"))
            write_manifest(models / "broken" / "manifest.json", {"schema": 1})
            write_manifest(models / "wrongdir" / "manifest.json", sample_manifest("other"))
            write_manifest(data / "modules" / "beta" / "1.0.0" / "manifest.json", sample_manifest("beta"))
            write_manifest(staged / "gamma" / "manifest.json", sample_manifest("gamma"))
            (models / "notamodule").mkdir()
            registry = cr.load_registry(models, data, staged)
            self.assertEqual(sorted(registry.manifests), ["alpha", "beta", "gamma"])
            self.assertTrue(registry.warnings)
            self.assertFalse(registry.get("alpha").installed)
            self.assertEqual(registry.get("alpha").source, "in-tree")
            self.assertTrue(registry.get("beta").installed)
            self.assertEqual(registry.get("beta").source, "installed")
            self.assertEqual(registry.get("gamma").source, "staged")
            write_manifest(data / "modules" / "alpha" / "2.0.0" / "manifest.json", sample_manifest("alpha"))
            registry2 = cr.load_registry(models, data, staged)
            self.assertNotIn("alpha", registry2.manifests)
            self.assertIn("alpha", registry2.rejected)
            self.assertIn("duplicate module id: alpha", registry2.warnings)
            with self.assertRaises(cr.ModuleNotInstalledError):
                registry2.get("alpha")
            with self.assertRaises(cr.ModuleNotInstalledError):
                registry2.get("nope")

    def test_abi_check(self):
        registry = cr.load_registry(MODELS_DIR)
        ok, reason = registry.abi_check("qwen38")
        self.assertTrue(ok)
        self.assertEqual(reason, "")
        ok, reason = registry.abi_check("qwen38", engine_major=2, engine_minor=0)
        self.assertFalse(ok)
        self.assertIn("ABI 1.0", reason)
        data = sample_manifest("newer", module_abi={"major": 1, "minor": 2})
        with tempfile.TemporaryDirectory() as tmp:
            path = write_manifest(Path(tmp) / "newer" / "manifest.json", data)
            manifest = cr.Manifest.load(path)
            self.assertFalse(manifest.abi_compatible(1, 0))
            self.assertFalse(manifest.abi_compatible(1, 1))
            self.assertTrue(manifest.abi_compatible(1, 2))
            self.assertFalse(manifest.abi_compatible(0, 5))
            self.assertIn("ABI 1.2", manifest.abi.reason(1, 0))

    def test_catalog_scan(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            models = root / "models"
            write_manifest(models / "alpha" / "manifest.json", sample_manifest("alpha"))
            catalog = {"quants": {"Q4_K_M": {"repo": "org/repo", "defaults": {"ctx_max": 32768}}}}
            (models / "alpha" / "catalog.json").write_text(json.dumps(catalog), encoding="utf-8")
            registry = cr.load_registry(models)
            self.assertEqual(registry.catalog_for("alpha")["quants"]["Q4_K_M"]["defaults"]["ctx_max"], 32768)
            bad = root / "bad.json"
            bad.write_text('{"quants": []}', encoding="utf-8")
            with self.assertRaises(cr.ManifestError):
                cr.load_catalog(bad)


class ConfigTests(unittest.TestCase):
    def setUp(self):
        self.manifest = cr.Manifest.load(MODELS_DIR / "qwen38" / "manifest.json")
        self.catalog = {"quants": {"Q4_K_M": {"defaults": {"ctx_max": 32768, "temperature": 0.6}}}}

    def test_merge_order(self):
        merged = cr.merge_config(self.manifest, quant="Q4_K_M", catalog=self.catalog,
                                 overrides={"ctx_max": 8192, "parallel": True})
        self.assertEqual(merged["ctx_max"], 8192)
        self.assertEqual(merged["temperature"], 0.6)
        self.assertEqual(merged["top_p"], 0.8)
        self.assertIs(merged["parallel"], True)

    def test_defaults_only(self):
        merged = cr.merge_config(self.manifest)
        self.assertEqual(merged["ctx_max"], 131072)
        self.assertEqual(merged["temperature"], 0.7)

    def test_validation_errors(self):
        with self.assertRaises(cr.ConfigError):
            cr.merge_config(self.manifest, overrides={"n_layer": "forty"})
        with self.assertRaises(cr.ConfigError):
            cr.merge_config(self.manifest, overrides={"n_layer": -1})
        with self.assertRaises(cr.ConfigError):
            cr.merge_config(self.manifest, overrides={"n_layer": 2**33})
        with self.assertRaises(cr.ConfigError):
            cr.merge_config(self.manifest, overrides={"n_embd": True})
        with self.assertRaises(cr.ConfigError):
            cr.merge_config(self.manifest, quant="Q8_0", catalog=self.catalog)
        with self.assertRaises(cr.ConfigError):
            cr.merge_config(self.manifest, quant="Q4_K_M", catalog=None)
        self.assertEqual(cr.validate_config_value("x", "u32", 5), 5)
        self.assertEqual(cr.validate_config_value("x", "i32", -5), -5)
        self.assertEqual(cr.validate_config_value("x", "f32", 2), 2.0)
        self.assertIs(cr.validate_config_value("x", "bool", False), False)
        with self.assertRaises(cr.ConfigError):
            cr.validate_config_value("x", "unknown", 1)
        with self.assertRaises(cr.ConfigError):
            cr.validate_config_value("x", "u32", True)


class ShardAndInspectTests(unittest.TestCase):
    def test_group_shards(self):
        names = [
            "model-00002-of-00003.gguf",
            "model-00001-of-00003.gguf",
            "model-00003-of-00003.gguf",
            "mmproj-model-f16.gguf",
            "mtp-model.gguf",
            "ple-model.gguf",
            "drafter-foo.gguf",
            "engram-table.gguf",
            "notes.txt",
        ]
        grouped = cr.group_shards(names)
        self.assertEqual(grouped["model"], [
            "model-00001-of-00003.gguf", "model-00002-of-00003.gguf", "model-00003-of-00003.gguf"])
        self.assertEqual(grouped["mmproj"], ["mmproj-model-f16.gguf"])
        self.assertEqual(grouped["mtp"], ["mtp-model.gguf"])
        self.assertEqual(grouped["ple"], ["ple-model.gguf"])
        self.assertEqual(grouped["drafter"], ["drafter-foo.gguf"])
        self.assertEqual(grouped["engram"], ["engram-table.gguf"])
        self.assertEqual(grouped["other"], ["notes.txt"])

    def test_classify_file_role(self):
        self.assertEqual(cr.classify_file_role("/a/mmproj-qwen.gguf"), "mmproj")
        self.assertEqual(cr.classify_file_role("/a/mmproj-BF16.gguf"), "mmproj")
        self.assertEqual(cr.classify_file_role("mtp-qwen.gguf"), "mtp")
        self.assertEqual(cr.classify_file_role("ple-qwen.gguf"), "ple")
        self.assertEqual(cr.classify_file_role("no-ple-qwen.gguf"), "ple")
        self.assertEqual(cr.classify_file_role("dspark-Inkling-2-Mini-Q8_0.gguf"), "drafter")
        self.assertEqual(cr.classify_file_role("dflash-mini.gguf"), "drafter")
        self.assertEqual(cr.classify_file_role("dfly2-hy4.gguf"), "drafter")
        self.assertEqual(cr.classify_file_role("model.fitq"), "model")
        self.assertEqual(cr.classify_file_role("qwen.gguf"), "model")

    def test_inkling2_loop_architecture_routes_to_ik2(self):
        registry = cr.load_registry(MODELS_DIR)
        self.assertEqual(registry.select("gguf", "inkling2").id, "ik2")
        self.assertEqual(registry.select("gguf", "inkling2_loop").id, "ik2")
        self.assertEqual(cr.classify_file_role("readme.md"), "other")

    def test_quant_labels(self):
        self.assertEqual(cr.quant_label_from_types({}), "unknown")
        self.assertEqual(cr.quant_label_from_types({"f32": 10}), "F32")
        self.assertEqual(cr.quant_label_from_types({"Q4_K": 100, "Q6_K": 12}), "Q4_K_M")
        self.assertEqual(cr.quant_label_from_types({"Q4_K": 10, "Q5_K": 2}), "Q5_K_M")
        self.assertEqual(cr.quant_label_from_types({"q8_0": 5}), "Q8_0")
        self.assertEqual(cr.quant_label_from_types({"Q4_K": 10, "IQ4_XS": 3}), "Q4_K+IQ4_XS")
        with self.assertRaises(cr.InspectError):
            cr.quant_label_from_types({"Q4_K": -1})

    def test_parse_inspect_report(self):
        payload = {
            "format": "gguf",
            "architecture": "qwen38",
            "name": "Tiny Qwen3.8",
            "size_label": "35B-A3B",
            "tensor_types": {"Q4_K": 100, "Q6_K": 12},
            "n_layer": 4,
            "n_expert": 32,
            "n_expert_used": 4,
            "n_embd": 256,
            "context_length": 4096,
            "template_present": True,
            "files": [
                {"path": "tiny-00001-of-00002.gguf", "role": "model", "size": 100, "first_shard": True},
                {"path": "tiny-00002-of-00002.gguf", "role": "model", "size": 90},
                {"path": "mmproj-tiny.gguf", "role": "mmproj"},
                "mtp-tiny.gguf",
            ],
            "metadata": {"general.architecture": "qwen38"},
        }
        report = cr.parse_inspect_json(json.dumps(payload))
        self.assertEqual(report.format, "gguf")
        self.assertEqual(report.architecture, "qwen38")
        self.assertEqual(report.quant_label, "Q4_K_M")
        self.assertEqual(report.n_layer, 4)
        self.assertEqual(report.n_expert, 32)
        self.assertEqual(report.n_expert_used, 4)
        self.assertEqual(report.n_embd, 256)
        self.assertEqual(report.context_length, 4096)
        self.assertTrue(report.template_present)
        self.assertEqual(len(report.model_files), 2)
        self.assertEqual(report.files[3].role, "mtp")
        self.assertEqual(report.metadata, {"general.architecture": "qwen38"})
        self.assertEqual(cr.parse_inspect_json(json.dumps({"format": "gguf", "architecture": "x",
                                                           "quant": "Q8_0"})).quant_label, "Q8_0")

    def test_inspect_report_errors(self):
        bad_payloads = [
            b"\xff\xfe",
            "not json",
            '{"format": "gguf", "format": "gguf", "architecture": "x"}',
            {"architecture": "x"},
            {"format": "unknown", "architecture": "x"},
            {"format": "gguf"},
            {"format": "gguf", "architecture": "x", "name": 5},
            {"format": "gguf", "architecture": "x", "tensor_types": []},
            {"format": "gguf", "architecture": "x", "tensor_types": {"Q4_K": -1}},
            {"format": "gguf", "architecture": "x", "template_present": "yes"},
            {"format": "gguf", "architecture": "x", "files": "a.gguf"},
            {"format": "gguf", "architecture": "x", "files": [{"path": "a.gguf", "role": "weird"}]},
            {"format": "gguf", "architecture": "x", "files": [{"path": "a.gguf", "size": -2}]},
            {"format": "gguf", "architecture": "x", "metadata": []},
            {"format": "gguf", "architecture": "x", "n_layer": -1},
        ]
        for payload in bad_payloads:
            with self.subTest(payload=payload):
                with self.assertRaises(cr.InspectError):
                    cr.parse_inspect_json(payload)


class CommandTests(unittest.TestCase):
    def setUp(self):
        self.manifest = cr.Manifest.load(MODELS_DIR / "qwen38" / "manifest.json")

    def test_inspect_command(self):
        self.assertEqual(cr.build_inspect_command("maya-core", "/models/x.gguf"),
                         ["maya-core", "--inspect", "/models/x.gguf", "--json"])
        with self.assertRaises(cr.CommandError):
            cr.build_inspect_command("maya-core", "")
        with self.assertRaises(cr.CommandError):
            cr.build_inspect_command("maya-core", "/tmp/bad\x00path")

    def test_serve_command_and_mapping(self):
        config = {
            "ablate": "/tmp/ablate.txt",
            "backend": "cuda",
            "cpu_threads": 8,
            "ctx_max": 8192,
            "drafting": "auto",
            "gpus": "0,1",
            "kv": "q8",
            "parallel": 2,
            "prefill_chunk": "auto",
            "repeatable": True,
            "greedy": False,
            "temperature": 0.7,
            "top_p": 0.8,
        }
        cmd = cr.build_core_command("maya-core", "/m/model.gguf", config=config, manifest=self.manifest)
        self.assertEqual(cmd, [
            "maya-core", "--serve", "--model", "/m/model.gguf",
            "--ablate", "/tmp/ablate.txt",
            "--backend", "cuda",
            "--cpu-threads", "8",
            "--max-context", "8192",
            "--drafting", "auto",
            "--gpus", "0,1",
            "--kv", "q8",
            "--parallel", "2",
            "--prefill-chunk", "auto",
            "--repeatable",
        ])

    def test_modes_and_engine_kind(self):
        self.assertEqual(cr.build_core_command("e", "m.gguf", mode="info"),
                         ["e", "--info", "--model", "m.gguf"])
        self.assertEqual(cr.build_core_command("e", "m.gguf", mode="plan"),
                         ["e", "--plan", "--model", "m.gguf"])
        self.assertEqual(cr.build_core_command("e", "m.gguf", engine_kind="core"),
                         ["e", "--serve", "--model", "m.gguf"])
        with self.assertRaises(cr.CommandError):
            cr.build_core_command("e", "m.gguf", engine_kind="legacy")
        with self.assertRaises(cr.CommandError):
            cr.build_core_command("e", "m.gguf", mode="generate")
        with self.assertRaises(cr.CommandError):
            cr.build_core_command("", "m.gguf")
        with self.assertRaises(cr.CommandError):
            cr.build_core_command("e", "")

    def test_invalid_values(self):
        bad = [
            {"ctx_max": 0},
            {"ctx_max": True},
            {"kv": "f32"},
            {"drafting": "sometimes"},
            {"backend": "metal"},
            {"gpus": "0,0"},
            {"gpus": "a"},
            {"reserve_gb": -1.0},
            {"layer_split": "a,b"},
            {"temperature": "hot"},
            {"temperature": True},
            {"temperature": float("nan")},
            {"temperature": float("inf")},
            {"top_p": 1.5},
            {"top_p": float("nan")},
            {"reserve_gb": float("nan")},
            {"reserve_gb": float("inf")},
            {"spec_min_p": float("nan")},
            {"seed": -1},
            {"greedy": 1},
            {"unknown_key": 1},
            {"ablate_default": "maybe"},
            {"cvec_mode": "x"},
            {"seed": "x"},
            {"eos": "a,b"},
            {"mmproj": "/tmp/a\x00b"},
        ]
        for config in bad:
            with self.subTest(config=config):
                with self.assertRaises(cr.CommandError):
                    cr.build_core_command("e", "m.gguf", config=config)

    def test_manifest_schema_checked_before_mapping(self):
        with self.assertRaises(cr.ConfigError):
            cr.build_core_command("e", "m.gguf", config={"ctx_max": 4096, "n_rot": "bad"},
                                  manifest=self.manifest)
        cmd = cr.build_core_command("e", "m.gguf", config={"ctx_max": 4096, "temperature": 0.5},
                                    manifest=self.manifest)
        self.assertEqual(cmd, ["e", "--serve", "--model", "m.gguf", "--max-context", "4096"])

    def test_extra_flags_and_paths(self):
        cmd = cr.build_core_command("e", "/tmp/a b.gguf", extra_flags=["--repeatable"])
        self.assertEqual(cmd, ["e", "--serve", "--model", "/tmp/a b.gguf", "--repeatable"])
        for flags in (["foo"], ["--bad flag"], ["--ok", "value"], ["--bad\x00"], [""]):
            with self.subTest(flags=flags):
                with self.assertRaises(cr.CommandError):
                    cr.build_core_command("e", "m.gguf", extra_flags=flags)

    def test_flag_values(self):
        cmd = cr.build_core_command("e", "m.gguf", config={
            "layer_split": "20,20", "reserve_gb": 2, "temperature": 0.0, "seed": 7,
            "min_p": 0.05, "top_k": 0, "eos": "1,2", "dflash": "on",
        })
        self.assertIn("--layer-split", cmd)
        self.assertEqual(cmd[cmd.index("--reserve-gb") + 1], "2.0")
        self.assertNotIn("--temperature", cmd)
        self.assertNotIn("--seed", cmd)
        self.assertEqual(cmd[cmd.index("--eos") + 1], "1,2")
        self.assertEqual(cmd[cmd.index("--dflash") + 1], "on")


class CoreRoutingTests(unittest.TestCase):
    def test_all_eight_families_route(self):
        registry = cr.load_registry(MODELS_DIR)
        for mid in cr.CORE_MODULE_IDS:
            with self.subTest(family=mid):
                self.assertEqual(cr.module_id_for_family(mid), mid)
                manifest = cr.route_module(registry, family=mid)
                self.assertEqual(manifest.id, mid)
                self.assertTrue(manifest.abi_compatible(1, 0))

    def test_legacy_family_aliases(self):
        registry = cr.load_registry(MODELS_DIR)
        aliases = {
            "qwen": "qwen38", "qwen3.8": "qwen38", "minimax": "mm3", "deepseek": "ds4",
            "glm": "glm53", "inkling2": "ik2", "qwen4exp": "qwen4moe", "mistral5": "nemochonk",
        }
        for family, mid in aliases.items():
            with self.subTest(family=family):
                self.assertEqual(cr.module_id_for_family(family), mid)
                self.assertEqual(cr.route_module(registry, family=family).id, mid)

    def test_routing_by_header_and_errors(self):
        registry = cr.load_registry(MODELS_DIR)
        for mid in cr.CORE_MODULE_IDS:
            manifest = registry.get(mid)
            for fmt in manifest.formats:
                names = manifest.names_for_format(fmt)
                if not names:
                    continue
                with self.subTest(module=mid, fmt=fmt):
                    chosen = cr.route_module(registry, fmt=fmt, architecture=names[0])
                    self.assertEqual(chosen.id, mid)
        with self.assertRaises(cr.CoreRouteError) as ctx:
            cr.module_id_for_family("no_such_family")
        self.assertIn("supported families", str(ctx.exception))
        for mid in cr.CORE_MODULE_IDS:
            self.assertIn(mid, str(ctx.exception))
        with self.assertRaises(cr.ModuleNotInstalledError):
            cr.route_module(registry, module_id="no_such_module")
        with self.assertRaises(cr.CoreRouteError):
            cr.route_module(registry)
        with self.assertRaises(cr.UnknownArchitectureError):
            cr.route_module(registry, fmt="gguf", architecture="unknown_arch")
        # a manifest requiring a newer ABI minor is refused
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "models"
            future = cr.Manifest.load(MODELS_DIR / "qwen38" / "manifest.json").to_dict()
            future["module_abi"] = {"major": 1, "minor": 5}
            write_manifest(root / "qwen38" / "manifest.json", future)
            reg = cr.load_registry(root)
            with self.assertRaises(cr.CoreRouteError) as exc:
                cr.route_module(reg, family="qwen38")
            self.assertIn("ABI 1.5", str(exc.exception))


class PackAndInspectProbeTests(unittest.TestCase):
    def test_parse_packs_output(self):
        text = ("cpu\n"
                "cuda12\n"
                "  cuda:0 NVIDIA V100 sm_70\n"
                "sycl\n"
                "  sycl:0 Intel Arc bmg\n")
        probe = cr.parse_packs_output(text, stderr="maya-core: warning line\n")
        self.assertEqual(probe.available, ("cpu", "cuda", "sycl"))
        self.assertEqual(probe.pack_ids, ("cuda12", "sycl"))
        self.assertEqual(probe.devices["cuda"], ("cuda:0 NVIDIA V100 sm_70",))
        self.assertEqual(probe.devices["sycl"], ("sycl:0 Intel Arc bmg",))
        self.assertTrue(probe.supports("cuda"))
        self.assertTrue(probe.supports("cuda+sycl"))
        self.assertFalse(probe.supports("hip"))
        self.assertEqual(probe.warnings, ("maya-core: warning line",))
        backends = cr.parse_packs_output("cpu cuda\n")
        self.assertEqual(backends.available, ("cpu", "cuda"))
        self.assertEqual(backends.pack_ids, ())
        failed = cr.parse_packs_output("cpu\n", returncode=1)
        self.assertTrue(failed.warnings)

    def test_run_pack_probe_with_runner(self):
        calls = []

        def runner(argv, timeout=None):
            calls.append(argv)
            return 0, "cpu\ncuda13\n  cuda:0 NVIDIA RTX sm_89\n", ""

        probe = cr.run_pack_probe("/b/maya-core", runner=runner)
        self.assertEqual(calls, [["/b/maya-core", "--packs"]])
        self.assertIn("cuda", probe.available)
        with self.assertRaises(cr.PackError):
            cr.run_pack_probe("/b/maya-core", runner=lambda argv, timeout=None: 2, )
        with self.assertRaises(cr.PackError):
            def boom(argv, timeout=None):
                raise OSError("missing binary")
            cr.run_pack_probe("/b/maya-core", runner=boom)

    def test_run_inspect_and_select(self):
        registry = cr.load_registry(MODELS_DIR)
        payload = {
            "format": "gguf", "architecture": "qwen38", "name": "Tiny Qwen",
            "tensor_types": {"Q4_K": 10}, "template_present": True,
            "files": [{"path": "model-00001-of-00002.gguf", "role": "model", "first_shard": True}],
            "metadata": {"general.architecture": "qwen38"},
        }
        seen = []

        def runner(argv, timeout=None):
            seen.append(argv)
            return 0, json.dumps(payload), ""

        report = cr.run_inspect("maya-core", "/m/model.gguf", runner=runner)
        self.assertEqual(seen, [["maya-core", "--inspect", "/m/model.gguf", "--json"]])
        self.assertEqual(report.architecture, "qwen38")
        report2, manifest = cr.inspect_and_select(registry, "maya-core", "/m/model.gguf", runner=runner)
        self.assertEqual(report2.quant_label, "Q4_K")
        self.assertEqual(manifest.id, "qwen38")
        with self.assertRaises(cr.InspectError) as ctx:
            cr.run_inspect("maya-core", "/m/model.gguf", runner=lambda a, timeout=None: (2, "", "bad flag\n"))
        self.assertIn("bad flag", str(ctx.exception))
        with self.assertRaises(cr.InspectError):
            cr.run_inspect("maya-core", "/m/model.gguf", runner=lambda a, timeout=None: (0, "", ""))
        with self.assertRaises(cr.InspectError):
            cr.run_inspect("maya-core", "/m/model.gguf", runner=lambda a, timeout=None: (0, "not json", ""))
        with self.assertRaises(cr.InspectError):
            def boom(argv, timeout=None):
                raise OSError("no engine")
            cr.run_inspect("maya-core", "/m/model.gguf", runner=boom)

    def test_inspect_selects_every_registered_family(self):
        registry = cr.load_registry(MODELS_DIR)
        for mid in cr.CORE_MODULE_IDS:
            manifest = registry.get(mid)
            arch = manifest.gguf_architectures[0]
            payload = json.dumps({"format": "gguf", "architecture": arch,
                                  "files": ["m.gguf"], "template_present": False})
            report, chosen = cr.inspect_and_select(
                registry, "maya-core", "/models/m.gguf",
                runner=lambda argv, timeout=None, p=payload: (0, p, ""))
            self.assertEqual(report.architecture, arch)
            self.assertEqual(chosen.id, mid)

    def test_inspect_six_in_scope_models_unified_contract(self):
        registry = cr.load_registry(MODELS_DIR)
        in_scope_arches = {
            "qwen4moe": ["qwen4exp"],
            "ik2": ["inkling2", "inkling2_loop"],
            "nemochonk": ["nemochonk"],
            "glm53": ["glm53", "glm-dsa", "glm5-next", "glm5next"],
            "ds4": ["deepseek41", "deepseek4"],
            "hy4": ["hy_v4_flash", "hy4_flash", "hy4"],
        }
        for mid, arches in in_scope_arches.items():
            manifest = registry.get(mid)
            self.assertEqual(set(arches), set(manifest.gguf_architectures))
            for arch in arches:
                payload = {
                    "format": "gguf",
                    "architecture": arch,
                    "name": f"{mid}-{arch}",
                    "n_layer": 4,
                    "n_embd": 64,
                    "n_vocab": 256,
                    "template_present": True,
                    "tensor_types": {"MXFP4": 12, "BF16": 4},
                    "files": [{"path": f"{mid}.gguf", "role": "model", "size": 1024, "first_shard": True}],
                    "metadata": {"general.architecture": arch},
                    "module": {"id": mid, "display_name": mid, "abi": {"major": 1, "minor": 0},
                               "in_scope": True, "backends": ["cpu", "cuda"]},
                    "tensor_map": {"ok": True, "total_tensors": 16, "bound_slots": 16,
                                   "bound_unique_tensors": 16, "unmapped_tensors": 0},
                    "backends": {"declared": ["cpu", "cuda"], "available": ["cpu", "cuda"]},
                }
                report, chosen = cr.inspect_and_select(
                    registry, "maya-core", f"/models/{mid}.gguf",
                    runner=lambda argv, timeout=None, p=json.dumps(payload): (0, p, ""))
                self.assertEqual(chosen.id, mid)
                self.assertEqual(report.n_vocab, 256)
                self.assertIsNotNone(report.module)
                self.assertEqual(report.module["id"], mid)
                self.assertTrue(report.tensor_map["ok"])
                self.assertEqual(report.backends["available"], ["cpu", "cuda"])

    def test_inspect_unknown_arch_fails_closed(self):
        registry = cr.load_registry(MODELS_DIR)
        payload = {
            "format": "gguf",
            "architecture": "unknown_future_arch",
            "template_present": False,
            "files": [{"path": "unknown.gguf", "role": "model", "first_shard": True}],
            "metadata": {"general.architecture": "unknown_future_arch"},
            "module": None,
            "module_error": "no module for unknown_future_arch",
            "tensor_map": {"ok": False, "total_tensors": 4, "bound_slots": 0,
                           "bound_unique_tensors": 0, "unmapped_tensors": 4},
        }
        report = cr.parse_inspect_json(json.dumps(payload))
        self.assertIsNone(report.module)
        self.assertIn("unknown_future_arch", report.module_error)
        with self.assertRaises(cr.UnknownArchitectureError):
            cr.inspect_and_select(
                registry, "maya-core", "/models/unknown.gguf",
                runner=lambda argv, timeout=None: (0, json.dumps(payload), ""))


class PreflightDiagnosticTests(unittest.TestCase):
    def setUp(self):
        self.registry = cr.load_registry(MODELS_DIR)

    def test_pack_missing_and_no_devices(self):
        hy4 = self.registry.get("hy4")
        missing = cr.preflight(hy4, backend="cuda", packs=cr.PackProbe(available=("cpu",)))
        self.assertFalse(missing.ok)
        self.assertEqual([d.code for d in missing.errors], ["pack-missing"])
        msg = missing.errors[0].message
        self.assertIn("hy4", msg)
        self.assertIn("cuda backend pack", msg)
        self.assertIn("cpu", msg)
        self.assertIn("maya-backend-cuda", msg)
        with self.assertRaises(cr.CoreRouteError) as ctx:
            missing.raise_for_errors()
        self.assertIn("needs the cuda backend pack", str(ctx.exception))
        empty = cr.preflight(hy4, backend="cuda",
                             packs=cr.PackProbe(available=("cpu", "cuda"), devices={}))
        self.assertEqual([d.code for d in empty.errors], ["pack-no-devices"])
        ok = cr.preflight(hy4, backend="cuda", packs=cr.PackProbe(
            available=("cpu", "cuda"), pack_ids=("cuda12",),
            devices={"cuda": ("cuda:0 NVIDIA V100 sm_70",)}))
        self.assertTrue(ok.ok)

    def test_hardware_and_backend_checks(self):
        hy4 = self.registry.get("hy4")
        old = cr.preflight(hy4, backend="cuda", packs=cr.PackProbe(
            available=("cpu", "cuda"), pack_ids=("cuda12",),
            devices={"cuda": ("cuda:0 NVIDIA GTX sm_52",)}))
        self.assertEqual([d.code for d in old.errors], ["hardware-too-old"])
        self.assertIn("60", old.errors[0].message)
        metal = cr.preflight(hy4, backend="metal")
        self.assertEqual([d.code for d in metal.errors], ["backend-unsupported"])
        self.assertIn("hy4", metal.errors[0].message)
        self.assertIn("supported backends", metal.errors[0].message)
        cpu = cr.preflight(hy4, backend="cpu")
        self.assertTrue(cpu.ok)
        self.assertEqual(cpu.to_dict()["module"], "hy4")
        self.assertEqual(cr.normalize_backend("cuda+intel"), "cuda+sycl")

    def test_capability_checks(self):
        hy4 = self.registry.get("hy4")
        vis = cr.diagnose_capabilities(hy4, {"vision": True})
        self.assertEqual([d.code for d in vis], ["capability-vision"])
        self.assertIn("hy4", vis[0].message)
        self.assertEqual(cr.diagnose_capabilities(hy4, {"parallel": 2}), [])
        ling = self.registry.get("ling")
        mtp = cr.diagnose_capabilities(ling, {"mtp": True})
        self.assertEqual([d.code for d in mtp], ["capability-mtp"])
        self.assertEqual(cr.diagnose_capabilities(hy4, {"drafter": "dfly2"}), [])
        wrong = cr.diagnose_capabilities(hy4, {"drafter": "dspark"})
        self.assertEqual([d.code for d in wrong], ["capability-drafter"])
        self.assertIn("dfly2", wrong[0].message)


class CliTests(unittest.TestCase):
    def test_cli_list_select_inspect_command(self):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            self.assertEqual(cr.main(["--models", str(MODELS_DIR), "list"]), 0)
        lines = [line for line in out.getvalue().splitlines() if line]
        self.assertEqual(len(lines), len(EXPECTED_IDS))
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            self.assertEqual(cr.main(["--models", str(MODELS_DIR), "select", "gguf", "qwen38"]), 0)
        chosen = json.loads(out.getvalue())
        self.assertEqual(chosen["id"], "qwen38")
        self.assertEqual(chosen["module_abi"], {"major": 1, "minor": 0})
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "inspect.json"
            path.write_text(json.dumps({"format": "gguf", "architecture": "qwen38",
                                        "template_present": False, "files": ["a.gguf"]}), encoding="utf-8")
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                self.assertEqual(cr.main(["--models", str(MODELS_DIR), "inspect", str(path)]), 0)
            report = json.loads(out.getvalue())
            self.assertEqual(report["module"]["id"], "qwen38")
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            self.assertEqual(cr.main([
                "--models", str(MODELS_DIR), "command", "maya-core", "/m.gguf",
                "--module", "qwen38", "--config", "ctx_max=4096",
            ]), 0)
        argv = json.loads(out.getvalue())
        self.assertEqual(argv, ["maya-core", "--serve", "--model", "/m.gguf", "--max-context", "4096"])

    def test_cli_errors_return_two(self):
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            self.assertEqual(cr.main(["--models", str(MODELS_DIR), "select", "gguf", "missing_arch"]), 2)
            self.assertEqual(cr.main(["--models", str(MODELS_DIR), "command", "e", "m.gguf",
                                      "--module", "qwen38", "--config", "ctx_max=abc"]), 2)
            self.assertEqual(cr.main(["--models", str(MODELS_DIR), "inspect", "/no/such/file.json"]), 2)

    def test_cli_inspect_unknown_arch_returns_null_module_and_nonzero(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "unknown_inspect.json"
            path.write_text(json.dumps({
                "format": "gguf",
                "architecture": "no_such_arch_v9",
                "template_present": False,
                "files": ["bad.gguf"],
                "module": None,
            }), encoding="utf-8")
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                rc = cr.main(["--models", str(MODELS_DIR), "inspect", str(path)])
            self.assertEqual(rc, 2)
            report = json.loads(out.getvalue())
            self.assertIsNone(report["module"])
            self.assertIn("no_such_arch_v9", report["reason"])

    def test_ram_gb_strict_parsing_and_rounding(self):
        gib = 1 << 30
        valid_cases = [
            (0, "0", 0),
            ("0", "0", 0),
            ("0.0", "0", 0),
            (20, "20", 20 * gib),
            ("20", "20", 20 * gib),
            (" 16 ", "16", 16 * gib),
            (20.5, "20.5", 20 * gib + (gib // 2)),
            ("20.5", "20.5", 20 * gib + (gib // 2)),
            ("1.5", "1.5", 1610612736),
            ("0.1", "0.1", 107374182),
            ("0.0000000005", "0.0000000005", 1),
            ("1.0000000004656612873077392578125", "1.0000000004656612873077392578125", gib),
            ("1.0000000013969838619232177734375", "1.0000000013969838619232177734375", gib + 2),
            ("1048576", "1048576", 1048576 * gib),
        ]
        for raw, expect_norm, expect_bytes in valid_cases:
            with self.subTest(raw=raw):
                norm, nbytes = cr.parse_ram_gb_bytes(raw)
                self.assertEqual(norm, expect_norm)
                self.assertEqual(nbytes, expect_bytes)
                argv = cr.build_core_command("maya-core", "/m.gguf", config={"ram_gb": raw})
                self.assertIn("--ram-gb", argv)
                self.assertEqual(argv[argv.index("--ram-gb") + 1], expect_norm)

        invalid_cases = [
            "0x10",
            "1e-999",
            "1e2",
            "+20",
            "-1",
            "-0.5",
            "1_0",
            "20x",
            ".5",
            "5.",
            "1048577",
            "1048576.1",
            "0.0000000004656612873077392578125",
            "20\n",
            "inf",
            "nan",
            True,
            float("nan"),
            float("inf"),
            -1.0,
        ]
        for bad in invalid_cases:
            with self.subTest(bad=bad):
                with self.assertRaises(cr.CommandError):
                    cr.parse_ram_gb_bytes(bad)
                with self.assertRaises(cr.CommandError):
                    cr.build_core_command("maya-core", "/m.gguf", config={"ram_gb": bad})

    def test_nemochonk_kv_policy_f16_f32_only(self):
        reg = cr.load_registry(MODELS_DIR)
        nc = reg.get("nemochonk")
        self.assertIsNotNone(nc)
        self.assertEqual(nc.policy["kv_default"], "f16")
        self.assertEqual(nc.policy["kv_allowed"], ["f16", "f32"])

        argv_f16 = cr.build_core_command("maya-core", "/nc.gguf", manifest=nc, config={"kv": "f16"})
        self.assertEqual(argv_f16[argv_f16.index("--kv") + 1], "f16")
        argv_f32 = cr.build_core_command("maya-core", "/nc.gguf", manifest=nc, config={"kv": "f32"})
        self.assertEqual(argv_f32[argv_f32.index("--kv") + 1], "f32")
        argv_pair = cr.build_core_command(
            "maya-core", "/nc.gguf", manifest=nc, config={"kv_k": "f16", "kv_v": "f16"}
        )
        self.assertEqual(argv_pair[argv_pair.index("--k") + 1], "f16")
        self.assertEqual(argv_pair[argv_pair.index("--v") + 1], "f16")

        for bad_cfg in (
            {"kv": "q8"},
            {"kv_k": "q8"},
            {"kv_v": "q8"},
            {"kv_k": "q8", "kv_v": "q8"},
            {"kv_k": "f16", "kv_v": "f32"},
        ):
            with self.subTest(bad_cfg=bad_cfg):
                with self.assertRaises(cr.CommandError):
                    cr.build_core_command("maya-core", "/nc.gguf", manifest=nc, config=bad_cfg)


if __name__ == "__main__":
    unittest.main()
