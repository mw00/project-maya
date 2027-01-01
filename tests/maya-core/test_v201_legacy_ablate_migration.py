# SPDX-License-Identifier: Apache-2.0
# Spec: docs/maya-core/spec/test-runner.md
"""Regression tests for v1.2.x refusal direction migration (#2494)."""

import copy
import json
import struct
import sys
import tempfile
import unittest
from pathlib import Path, PureWindowsPath

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from maya_app import cli, config_store, legacy_upgrade, paths  # noqa: E402


def _hy4_config(models):
    pack = models / "Hy4.1-Flash-Maya-M" / "maya-hy4"
    direction = models / "refusal-directions" / "Hy4.1-Flash-refusal-direction.gguf"
    return {
        "args": [
            "--pack", str(pack),
            "--max-context", "524288",
            "--ablate", str(direction),
            "--ablate-default", "off",
        ],
        "model_name": "hy4.1-flash",
        "installer": {
            "family": "hy4",
            "hy4_quant": "41-maya-m",
            "ablate": "loaded",
            "as_set_up": {"ablate": False},
        },
        "ablate": {
            "file": str(direction),
            "model": "Hy4.1-Flash",
            "fitted_on": "Maya-XS-8GB",
            "default": True,
        },
    }


def _write_gguf(path, architecture):
    """Minimal GGUF v3 header with one string key and no tensor data."""
    key = b"general.architecture"
    value = architecture.encode("utf-8")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(
        struct.pack("<4sIQQQ", b"GGUF", 3, 0, 1, len(key)) + key
        + struct.pack("<IQ", 8, len(value)) + value
    )


class LegacyAblateMigrationTests(unittest.TestCase):
    def assert_command(self, cfg, **expected):
        opts = {}
        extra = cli._merge_saved_config_into_opts(opts, cfg)
        cmd = cli.build_engine_command(Path("maya-core"), opts, extra_engine_args=extra)
        for key in ("ablate", "ablate_default", "ablate_scale", "ablate_layer"):
            flag = "--" + key.replace("_", "-")
            self.assertNotIn(flag, extra)
            self.assertEqual(cmd.count(flag), int(key in expected), cmd)
            if key in expected:
                self.assertEqual(cmd[cmd.index(flag) + 1], str(expected[key]))
        return cmd

    def test_issue_2494_hy41_runtime_off_overrides_direction_default(self):
        raw = _hy4_config(PureWindowsPath("<models_dir>"))
        original = copy.deepcopy(raw)
        result = config_store.migrate_legacy_config(raw)
        cfg = result.config
        self.assertEqual(raw, original)
        self.assertEqual(cfg["model_id"], "hy4")
        self.assertEqual(cfg["model_path"], raw["args"][1])
        self.assertEqual(cfg["args"], ["--max-context", "524288"])
        self.assertEqual(cfg["installer"]["as_set_up"], {"ablate": False})
        self.assertIn("ablate", result.migrated_keys)
        expected = {"ablate": raw["ablate"]["file"], "ablate_default": "off"}
        self.assertEqual(cfg["settings"], expected)
        cmd = self.assert_command(cfg, **expected)
        self.assertEqual(cmd[cmd.index("--max-context") + 1], "524288")
        again = config_store.migrate_legacy_config(cfg)
        self.assertFalse(again.was_migrated)
        self.assertEqual(again.config, cfg)

    def test_metadata_only_supplies_the_file_for_glm_and_ds4(self):
        for family, model in (("glm53", "GLM-5.3-Flash"), ("ds4", "DeepSeek-V4.1-Flash")):
            with self.subTest(model=model):
                path = f"directions/{model}.gguf"
                meta = {"file": path, "model": model, "fitted_on": "Maya-XS-8GB"}
                cfg = config_store.migrate_legacy_config({"model_id": family, "ablate": meta}).config
                self.assertEqual(cfg["settings"], {"ablate": path})
                self.assert_command(cfg, ablate=path)

    def test_object_defaults_and_optional_fields_without_args(self):
        for default, toggle in ((True, "on"), (False, "off"), ("off", "off"), ("on", "on")):
            for layer in (7, "7"):
                with self.subTest(default=default, layer=layer):
                    meta = {"file": "d.gguf", "default": default, "scale": 0.5, "layer": layer}
                    cfg = config_store.migrate_legacy_config({"model_id": "hy4", "ablate": meta}).config
                    self.assertEqual(cfg["settings"]["ablate"], "d.gguf")
                    self.assertEqual(cfg["settings"]["ablate_default"], toggle)
                    self.assertEqual(cfg["settings"]["ablate_scale"], 0.5)
                    self.assertEqual(cfg["settings"]["ablate_layer"], layer)
                    self.assert_command(cfg, ablate="d.gguf", ablate_default=toggle,
                                        ablate_scale=0.5, ablate_layer=7)

    def test_per_field_precedence_and_repeated_flags(self):
        raw = {
            "model_id": "hy4",
            "ablate": {"file": "old.gguf", "default": True, "scale": 0.2, "layer": 3},
            "args": [
                "--ablate=arg.gguf", "--ablate-default", "on", "--ablate-default=off",
                "--ablate-scale", "0.75", "--ablate-layer=5", "--repeatable",
            ],
        }
        cfg = config_store.migrate_legacy_config(raw).config
        self.assertEqual(cfg["args"], ["--repeatable"])
        self.assertEqual(cfg["settings"]["ablate_scale"], 0.75)
        self.assert_command(cfg, ablate="arg.gguf", ablate_default="off", ablate_scale=0.75, ablate_layer=5)

        raw["settings"] = {"ablate": "pinned.gguf", "ablate_default": True, "ablate_scale": 0.9}
        raw["args"].remove("--ablate-layer=5")
        cfg = config_store.migrate_legacy_config(raw).config
        self.assertEqual(cfg["settings"], {**raw["settings"], "ablate_layer": 3})
        self.assert_command(cfg, ablate="pinned.gguf", ablate_default="on", ablate_scale=0.9, ablate_layer=3)

    def test_canonical_path_and_false_toggle_win_without_args(self):
        raw = {
            "model_id": "hy4",
            "settings": {"ablate": "chosen.gguf", "ablate_default": False},
            "ablate": {"file": "old.gguf", "default": True, "scale": 0.5},
        }
        cfg = config_store.migrate_legacy_config(raw).config
        self.assertEqual(cfg["settings"], {**raw["settings"], "ablate_scale": 0.5})
        self.assert_command(cfg, ablate="chosen.gguf", ablate_default="off", ablate_scale=0.5)

    def test_consuming_runtime_flags_never_activates_shadowed_args(self):
        active = ["--ablate", "run.gguf", "--ablate-default", "off"]
        stale = ["--ablate", "ignored.gguf", "--ablate-default", "on", "--repeatable"]
        for location in ("args", "extra_args", "settings.args", "settings.extra_args"):
            with self.subTest(location=location):
                raw = {"model_id": "hy4", "ablate": {"file": "meta.gguf", "default": True},
                       "settings": {"args": stale, "extra_args": stale}, "extra_args": stale}
                if location.startswith("settings."):
                    del raw["extra_args"]
                    raw["settings"] = {location.split(".")[1]: active}
                else:
                    raw[location] = active
                cfg = config_store.migrate_legacy_config(raw).config
                self.assertEqual(cli.select_effective_saved_args(cfg), [])
                self.assert_command(cfg, ablate="run.gguf", ablate_default="off")

    def test_manual_args_survive_promotion_and_hidden_app_options_still_fail(self):
        raw = {"model_id": "hy4", "ablate": {}, "extra_args": ["--ablate-default", "off", "--repeatable"]}
        cfg = config_store.migrate_legacy_config(raw).config
        self.assertEqual(cli.select_effective_saved_args(cfg), ["--repeatable"])
        self.assert_command(cfg, ablate_default="off")
        raw["settings"] = {"args": ["--mcp-config", "hidden.json"]}
        with self.assertRaisesRegex(config_store.ConfigStoreError, "app-only"):
            config_store.migrate_legacy_config(raw)

    def test_empty_or_missing_file(self):
        for meta in ({}, {"file": ""}, {"model": "Hy4.1-Flash"}, {"file": "  "}, {"default": False}):
            with self.subTest(meta=meta):
                raw = {"model_id": "hy4", "ablate": meta}
                cfg = config_store.migrate_legacy_config(raw).config
                self.assertNotIn("ablate", cfg["settings"])
                self.assert_command(cfg)
                raw["args"] = ["--ablate", "from-args.gguf"]
                cfg = config_store.migrate_legacy_config(raw).config
                self.assertEqual(cfg["settings"]["ablate"], "from-args.gguf")
                toggle = {"ablate_default": "off"} if "default" in meta else {}
                self.assert_command(cfg, ablate="from-args.gguf", **toggle)

    def test_invalid_paths_never_become_valid_settings(self):
        error = "setting 'ablate' must be a string"
        for bad in (123, [], True, {"file": 123}, {"file": []}, {"file": None}, {"file": False}):
            for args in ([], ["--ablate", "valid.gguf"]):
                with self.subTest(top=bad, args=args), self.assertRaisesRegex(config_store.ConfigStoreError, error):
                    config_store.migrate_legacy_config({"model_id": "hy4", "ablate": bad, "args": args})

    def test_invalid_canonical_path_is_not_repaired_by_legacy_fallbacks(self):
        for bad in ({"file": "x"}, {}, 123, [], True):
            for fallback in ({}, {"ablate": "old.gguf"},
                             {"ablate": {"file": "old.gguf"}, "args": ["--ablate", "valid.gguf"]}):
                with self.subTest(canonical=bad, fallback=fallback), self.assertRaisesRegex(
                    config_store.ConfigStoreError, "setting 'ablate' must be a string"
                ):
                    config_store.migrate_legacy_config({"model_id": "hy4", "settings": {"ablate": bad}, **fallback})

    def test_invalid_metadata_is_rejected(self):
        for key, bad in (("default", 1), ("default", []), ("default", None), ("default", "auto"),
                         ("default", "false"), ("scale", True), ("scale", 10**400), ("layer", [])):
            with self.subTest(key=key, bad=bad), self.assertRaisesRegex(
                config_store.ConfigStoreError, f"ablate_{key}"
            ):
                config_store.migrate_legacy_config({
                    "model_id": "hy4", "ablate": {"file": "d.gguf", key: bad},
                    "args": ["--ablate-default", "off"],
                })

    def test_invalid_flags_cannot_be_hidden_by_metadata_or_coercion(self):
        for args in (["--ablate"], ["--ablate-default=auto"], ["--ablate-scale", "1_0"],
                     ["--ablate-scale", "nan"], ["--ablate-layer", "0"], ["--ablate-scale", " 0.5"]):
            with self.subTest(args=args), self.assertRaisesRegex(config_store.ConfigStoreError, "ablate"):
                config_store.migrate_legacy_config({
                    "model_id": "hy4", "ablate": {"file": "d.gguf", "default": True}, "args": args,
                })

    def test_scalar_and_manual_args_still_work(self):
        raw = {"model_id": "glm53", "ablate": "legacy.gguf"}
        self.assert_command(config_store.migrate_legacy_config(raw).config, ablate="legacy.gguf")
        args = ["--ablate", "manual.gguf", "--repeatable"]
        cfg = config_store.migrate_legacy_config({"model_id": "glm53", "args": args}).config
        self.assertEqual(cfg["args"], args)

    def test_import_hy41_pack_from_disk(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            repo = root / "legacy"
            repo.mkdir()
            raw = _hy4_config(root / "models")
            pack = Path(raw["args"][1])
            pack.mkdir(parents=True)
            weight = pack.parent / "Hy4.1-Flash.gguf"
            _write_gguf(weight, "hy4")
            _write_gguf(Path(raw["ablate"]["file"]), "controlvector")
            (pack / "hy4.txt").write_text(f"model_dir {pack.parent}\n", encoding="utf-8")
            (pack / "tensors.txt").write_text(f"file 0 {weight.name}\n", encoding="utf-8")
            source = repo / "maya-hy4.json"
            source.write_text(json.dumps(raw), encoding="utf-8")
            before = source.read_bytes()
            target = paths.resolve_paths(data_dir=root / "v2", env={})
            result = legacy_upgrade.import_legacy_repo(repo, target, active_config=source)
            self.assertEqual(result.skipped_configs, [])
            self.assertTrue(result.active_config_file)
            self.assertEqual(source.read_bytes(), before)
            saved = target.managed_configs_dir / result.active_config_file
            cfg = config_store.read_config(saved).config
            self.assertTrue(cfg["installer"]["imported_from_legacy"])
            self.assertEqual(Path(cfg["model_path"]).resolve(), weight.resolve())
            self.assertEqual(cfg["settings"]["ablate_default"], "off")
            self.assert_command(cfg, ablate=raw["ablate"]["file"], ablate_default="off")


if __name__ == "__main__":
    unittest.main()
