# SPDX-License-Identifier: Apache-2.0
# Spec: docs/maya-core/spec/modules.md
"""Unit tests for maya-core/python/validate_model_plugin.py."""

from __future__ import annotations

import contextlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import validate_model_plugin as vmp  # noqa: E402

REPO_ROOT = HERE.parents[1]
MODELS_DIR = REPO_ROOT / "models"


def _make_valid_plugin(root: Path, mid: str = "demo", **manifest_extra) -> Path:
    mdir = root / mid
    sdir = mdir / "src"
    sdir.mkdir(parents=True, exist_ok=True)
    manifest = {
        "schema": 1,
        "id": mid,
        "display_name": f"Demo {mid}",
        "module_abi": {"major": 1, "minor": 0},
        "formats": ["gguf"],
        "gguf_architecture": [mid],
        "hf_model_types": [mid],
        "capabilities": {"vision": False, "mtp": False, "parallel": True, "drafter": "dspark"},
        "hardware": {"backends": ["cpu", "cuda"], "min_cuda_cc": 60},
        "policy": {"kv_default": "fp8", "kv_allowed": ["fp8", "f16"]},
        "config_schema": {"n_layer": "u32"},
        "metadata_keys": ["general.architecture"],
        "defaults": {"ctx_max": 4096},
        "info_keys": [{"key": "kv", "label": "KV", "unit": "enum"}],
        "tests": {"prompts": 2},
        "chat": {"template": "from_model"},
    }
    manifest.update(manifest_extra)
    (mdir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    (sdir / "module.cpp").write_text(
        '// SPDX-License-Identifier: Apache-2.0\n'
        '#include "tensor_map.h"\n'
        f'MAYA_MODULE(Network, "{mid}")\n',
        encoding="utf-8",
    )
    (sdir / "tensor_map.h").write_text(
        '// SPDX-License-Identifier: Apache-2.0\n'
        'enum roles { w_tok_embd = 1, w_output_norm, w_output, w_attn_q };\n',
        encoding="utf-8",
    )
    return mdir


class ValidateModelPluginTests(unittest.TestCase):
    def test_all_six_in_scope_models_pass(self):
        ok, results = vmp.validate_models(MODELS_DIR, repo_root=REPO_ROOT, in_scope_only=True)
        self.assertTrue(ok, [r.to_dict() for r in results if not r.ok])
        self.assertEqual([r.model_id for r in results], list(vmp.IN_SCOPE_MODELS))

    def test_cli_json_output_for_in_scope_models(self):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            rc = vmp.main(["--models", str(MODELS_DIR), "--repo", str(REPO_ROOT), "--json"])
        self.assertEqual(rc, 0)
        payload = json.loads(out.getvalue())
        self.assertTrue(payload["ok"])
        self.assertEqual(len(payload["models"]), 6)

    def test_valid_synthetic_plugin_passes_without_registration(self):
        with tempfile.TemporaryDirectory() as tmp:
            mdir = _make_valid_plugin(Path(tmp), "goodmod")
            res = vmp.validate_plugin(mdir, require_registered=False)
            self.assertTrue(res.ok, res.errors)

    def test_rejects_malformed_json(self):
        with tempfile.TemporaryDirectory() as tmp:
            mdir = Path(tmp) / "broken"
            mdir.mkdir()
            (mdir / "manifest.json").write_text("{not valid json", encoding="utf-8")
            res = vmp.validate_plugin(mdir, require_registered=False)
            self.assertFalse(res.ok)
            self.assertTrue(any("invalid JSON" in e for e in res.errors))

    def test_rejects_bad_kv_format_and_mismatch(self):
        with tempfile.TemporaryDirectory() as tmp:
            mdir = _make_valid_plugin(Path(tmp), "badkv", policy={"kv_default": "q2_bogus", "kv_allowed": ["f16"]})
            res = vmp.validate_plugin(mdir, require_registered=False)
            self.assertFalse(res.ok)
            self.assertTrue(any("kv_default" in e for e in res.errors))

            mdir2 = _make_valid_plugin(Path(tmp), "kvmiss", policy={"kv_default": "fp8", "kv_allowed": ["f16"]})
            res2 = vmp.validate_plugin(mdir2, require_registered=False)
            self.assertFalse(res2.ok)
            self.assertTrue(any("not listed in policy.kv_allowed" in e for e in res2.errors))

    def test_rejects_bad_drafter_capability(self):
        with tempfile.TemporaryDirectory() as tmp:
            mdir = _make_valid_plugin(
                Path(tmp), "baddraft", capabilities={"vision": False, "mtp": False, "parallel": True, "drafter": "magic"}
            )
            res = vmp.validate_plugin(mdir, require_registered=False)
            self.assertFalse(res.ok)
            self.assertTrue(any("capabilities.drafter" in e for e in res.errors))

    def test_rejects_missing_tensor_map_and_legacy_include(self):
        with tempfile.TemporaryDirectory() as tmp:
            mdir = _make_valid_plugin(Path(tmp), "notmap")
            (mdir / "src" / "tensor_map.h").unlink()
            res = vmp.validate_plugin(mdir, require_registered=False)
            self.assertFalse(res.ok)
            self.assertTrue(any("missing tensor map" in e for e in res.errors))

            mdir2 = _make_valid_plugin(Path(tmp), "leaky")
            (mdir2 / "src" / "tensor_map.h").write_text('#include "../../src/nemochonk/nc.h"\n', encoding="utf-8")
            res2 = vmp.validate_plugin(mdir2, require_registered=False)
            self.assertFalse(res2.ok)
            self.assertTrue(any("clean-room" in e for e in res2.errors))

    def test_rejects_unregistered_and_ambiguous_arch(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _make_valid_plugin(root, "mod_a", gguf_architecture=["shared_arch"])
            _make_valid_plugin(root, "mod_b", gguf_architecture=["shared_arch"])
            ok, results = vmp.validate_models(root, model_ids=["mod_a", "mod_b"], require_registered=False)
            self.assertFalse(ok)
            self.assertTrue(any("ambiguous" in e for r in results for e in r.errors))

            res = vmp.validate_plugin(root / "mod_a", repo_root=REPO_ROOT, require_registered=True)
            self.assertFalse(res.ok)
            self.assertTrue(any("CORE_MODULE_IDS" in e for e in res.errors))


if __name__ == "__main__":
    unittest.main()
