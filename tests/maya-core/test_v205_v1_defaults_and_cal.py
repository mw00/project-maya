# SPDX-License-Identifier: Apache-2.0
# Spec: docs/maya-core/spec/modules.md
"""Unit tests for v1.2.48-parity per-model/per-quant defaults and host calibration."""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from maya_app import registry
from maya_app.install import calibration


class TestV1ParityManifestsAndRegistry(unittest.TestCase):
    def test_five_updated_manifests_match_mirrors_and_preserve_1m_ctx(self) -> None:
        for mid in ("ds4", "glm53", "qwen4moe", "hy4", "ik2"):
            src = REPO_ROOT / "models" / mid / "manifest.json"
            dst = REPO_ROOT / "maya_app" / "resources" / "models" / mid / "manifest.json"
            self.assertEqual(src.read_bytes(), dst.read_bytes(), f"{mid} manifest mirror mismatch")
            doc = json.loads(src.read_text(encoding="utf-8"))
            self.assertEqual(doc["defaults"]["ctx_max"], 1048576)
            self.assertEqual(doc["defaults"]["ablate_default"], "off")
            # Validate through Manifest.from_dict
            parsed = registry.Manifest.from_dict(doc)
            self.assertEqual(parsed.id, mid)

    def test_all_six_model_sampling_and_thinking_defaults(self) -> None:
        # DeepSeek-V4.1-Flash base vs Maya-XS (1214 Balanced preset)
        s_ds4, e_ds4 = registry.resolve_sampling_defaults("ds4")
        self.assertEqual(s_ds4, {"temperature": 1.0, "top_p": 1.0})
        self.assertEqual(e_ds4, "high")
        self.assertEqual(registry.resolve_thinking_budget("ds4"), 32768)

        s_ds4_xs, _ = registry.resolve_sampling_defaults("ds4", quant_id="Maya-XS")
        self.assertEqual(s_ds4_xs, {"temperature": 0.6, "top_p": 0.95, "top_k": 20, "min_p": 0.0})

        # GLM-5.3-Flash base vs Maya-XS (8192 thinking cap + validated sampling)
        s_glm, e_glm = registry.resolve_sampling_defaults("glm53")
        self.assertEqual(s_glm, {"temperature": 1.0, "top_p": 0.95})
        self.assertEqual(e_glm, "max")
        self.assertEqual(registry.resolve_thinking_budget("glm53"), 32768)

        s_glm_xs, e_glm_xs = registry.resolve_sampling_defaults("glm53", quant_id="Maya-XS")
        self.assertEqual(s_glm_xs, {"temperature": 0.7, "top_p": 0.95, "min_p": 0.05})
        self.assertEqual(e_glm_xs, "max")
        self.assertEqual(registry.resolve_thinking_budget("glm53", quant_id="Maya-XS"), 8192)

        # NemoChonk Nano (wired via registry without editing models/nemochonk/*)
        s_nc, e_nc = registry.resolve_sampling_defaults("nemochonk")
        self.assertEqual(s_nc, {"temperature": 1.0, "top_p": 1.0, "min_p": 0.005})
        self.assertEqual(e_nc, "high")
        self.assertEqual(registry.resolve_thinking_budget("nemochonk"), 32768)

        # Qwen4-35B-A3B
        s_q4, e_q4 = registry.resolve_sampling_defaults("qwen4moe")
        self.assertEqual(s_q4, {"temperature": 1.0, "top_p": 0.95, "top_k": 20, "min_p": 0.0})
        self.assertEqual(e_q4, "high")
        self.assertEqual(registry.resolve_thinking_budget("qwen4moe"), 32768)

        # Hy4.1-Flash
        s_hy4, e_hy4 = registry.resolve_sampling_defaults("hy4")
        self.assertEqual(s_hy4, {"temperature": 0.9, "top_p": 1.0})
        self.assertEqual(e_hy4, "high")
        self.assertEqual(registry.resolve_thinking_budget("hy4"), 32768)

        # Inkling-2-Mini (unlimited thinking budget = 0 by default)
        s_ik2, e_ik2 = registry.resolve_sampling_defaults("ik2")
        self.assertEqual(s_ik2, {"temperature": 1.0, "top_p": 1.0})
        self.assertEqual(e_ik2, "high")
        self.assertEqual(registry.resolve_thinking_budget("ik2"), 0)

    def test_kv_and_context_and_drafter_defaults(self) -> None:
        # NemoChonk auto KV switches at 524288
        nc_32k = registry.resolve_model_defaults("nemochonk", backend="cuda", context_tokens=32768)
        self.assertEqual(nc_32k["kv_effective"], "f16")
        nc_512k = registry.resolve_model_defaults("nemochonk", backend="cuda", context_tokens=524288)
        self.assertEqual(nc_512k["kv_effective"], "q8")

        # Hy4 auto KV switches at 131072
        hy4_64k = registry.resolve_model_defaults("hy4", backend="cuda", context_tokens=65536)
        self.assertEqual(hy4_64k["kv_effective"], "f16")
        hy4_128k = registry.resolve_model_defaults("hy4", backend="cuda", context_tokens=131072)
        self.assertEqual(hy4_128k["kv_effective"], "q8")

        # IK2 defaults to fp8 on GPU and scales default context up to 262144 on 24 GB GPU
        ik2_24g = registry.resolve_model_defaults("ik2", backend="cuda", vram_gb=24.0)
        self.assertEqual(ik2_24g["kv_effective"], "fp8")
        self.assertEqual(ik2_24g["ctx_default"], 262144)
        self.assertEqual(ik2_24g["ctx_max"], 1048576)
        ik2_8g = registry.resolve_model_defaults("ik2", backend="cuda", vram_gb=8.0)
        self.assertEqual(ik2_8g["ctx_default"], 32768)

        # Qwen4 defaults to q8 KV, FITQ VRAM rule picks q8 file only when full model fits
        q4_fitq_24g = registry.resolve_drafter_defaults("qwen4moe", quant_id="FITQ", backend="cuda", vram_gb=24.0)
        self.assertEqual(q4_fitq_24g["mtp_source"], "q8")
        q4_fitq_12g = registry.resolve_drafter_defaults("qwen4moe", quant_id="FITQ", backend="cuda", vram_gb=12.0)
        self.assertEqual(q4_fitq_12g["mtp_source"], "builtin")
        q4_sycl = registry.resolve_drafter_defaults("qwen4moe", quant_id="UD-IQ4_XS", backend="sycl")
        self.assertEqual(q4_sycl["drafting"], "off")

        # GLM-5.3-Flash enables indexer_quant on GPU, built-in MTP default, Maya-XS 128K + 8192 budget
        glm_xs = registry.resolve_model_defaults("glm53", quant_id="Maya-XS", backend="cuda", vram_gb=24.0)
        self.assertTrue(glm_xs["indexer_quant"])
        self.assertEqual(glm_xs["drafter"], "mtp")
        self.assertEqual(glm_xs["ctx_default"], 131072)
        self.assertEqual(glm_xs["thinking_budget"], 8192)


class TestHostCalibrationStore(unittest.TestCase):
    def _sample_probe(
        self,
        *,
        n_gpus: int = 2,
        vram_mib: int = 32768,
        arch: str = "sm_70",
        integrated: bool = False,
        backend: str = "cuda",
    ) -> dict:
        vendor = "amd" if backend == "hip" else ("intel" if backend == "sycl" else "nvidia")
        return {
            "os": "linux",
            "cpu": {"arch": "x86_64", "physical_cores": 20, "logical_cores": 40},
            "ram": {"total_mib": 131072, "available_mib": 110000},
            "gpus": [
                {
                    "index": i,
                    "vendor": vendor,
                    "backend": backend,
                    "name": "AMD Strix Halo" if integrated else "Tesla V100-PCIE-32GB",
                    "arch": arch,
                    "vram_mib": vram_mib,
                    "integrated": integrated,
                }
                for i in range(n_gpus)
            ],
        }

    def test_quick_calibration_derivation_and_invalidation(self) -> None:
        p2 = self._sample_probe(n_gpus=2)
        c2 = calibration.derive_quick_host_calibration(
            p2, model_id="glm53", quant_id="Maya-S", backend="cuda", engine_version="2.0.3"
        )
        self.assertEqual(c2["settings"]["tp"], 2)
        self.assertEqual(c2["settings"]["cpu_threads"], 19)
        self.assertEqual(c2["settings"]["prefill_chunk"], 2048)
        self.assertEqual(c2["settings"]["pcie_split_mode"], "auto_measured")
        self.assertEqual(c2["defaults"]["reasoning_effort"], "max")
        self.assertEqual(c2["defaults"]["ablate_default"], "off")

        # DS4 GGUF keeps tp=1; DS4 EXL3 gets tp=2 on 2x equal GPUs
        ds4_gguf = calibration.derive_quick_host_calibration(
            p2, model_id="ds4", quant_id="Maya-XS", backend="cuda", engine_version="2.0.3"
        )
        self.assertEqual(ds4_gguf["settings"]["tp"], 1)
        self.assertEqual(ds4_gguf["defaults"]["sampling"]["temperature"], 0.6)
        ds4_exl3 = calibration.derive_quick_host_calibration(
            p2, model_id="ds4", quant_id="EXL3-2.9bpw", backend="cuda", engine_version="2.0.3"
        )
        self.assertEqual(ds4_exl3["settings"]["tp"], 2)

        # IK2 keeps tp=1 even on 2x equal GPUs (no live intra-layer TP executor)
        ik2_c = calibration.derive_quick_host_calibration(
            p2, model_id="ik2", quant_id="Maya-L", backend="cuda", engine_version="2.0.3"
        )
        self.assertEqual(ik2_c["settings"]["tp"], 1)
        self.assertEqual(ik2_c["defaults"]["thinking_budget"], 0)

        # Integrated UMA APU uses cpu_only split
        p_apu = self._sample_probe(
            n_gpus=1, vram_mib=65536, arch="gfx1151", integrated=True, backend="hip"
        )
        apu_c = calibration.derive_quick_host_calibration(
            p_apu, model_id="glm53", quant_id="Maya-S", backend="hip", engine_version="2.0.3"
        )
        self.assertEqual(apu_c["settings"]["pcie_split_mode"], "cpu_only")

        # Persistence round-trip and hardware/version key invalidation
        with tempfile.TemporaryDirectory() as td:
            saved_path = calibration.save_calibration_entry(td, c2)
            self.assertTrue(saved_path.is_file())
            hit = calibration.lookup_calibration_entry(
                td, p2, model_id="glm53", quant_id="Maya-S", backend="cuda", engine_version="2.0.3"
            )
            self.assertIsNotNone(hit)
            self.assertEqual(hit["key"], c2["key"])
            # Different engine version -> cache miss
            miss = calibration.lookup_calibration_entry(
                td, p2, model_id="glm53", quant_id="Maya-S", backend="cuda", engine_version="2.0.4"
            )
            self.assertIsNone(miss)
            # Different GPU count -> cache miss
            p1 = self._sample_probe(n_gpus=1)
            miss_gpu = calibration.lookup_calibration_entry(
                td, p1, model_id="glm53", quant_id="Maya-S", backend="cuda", engine_version="2.0.3"
            )
            self.assertIsNone(miss_gpu)

    def test_apply_calibration_respects_user_overrides(self) -> None:
        probe = self._sample_probe(n_gpus=2)
        cal = calibration.derive_quick_host_calibration(
            probe, model_id="glm53", quant_id="Maya-XS", backend="cuda", engine_version="2.0.3"
        )
        cfg = {
            "model_id": "glm53",
            "settings": {"temperature": 0.25},
            "user_overrides": ["settings.temperature", "server.thinking_budget"],
        }
        applied = calibration.apply_calibration_to_config(cfg, cal)
        # Overridden keys stay untouched
        self.assertEqual(applied["settings"]["temperature"], 0.25)
        self.assertNotIn("thinking_budget", applied.get("server") or {})
        # Non-overridden keys receive V1 calibrated defaults
        self.assertEqual(applied["settings"]["top_p"], 0.95)
        self.assertEqual(applied["settings"]["min_p"], 0.05)
        self.assertEqual(applied["settings"]["ablate_default"], "off")
        self.assertEqual(applied["settings"]["reasoning_effort"], "max")
        self.assertEqual(applied["settings"]["cpu_threads"], 19)
        self.assertEqual(applied["env"]["MAYA_MULTI_GPU_MODE"], "tp")


if __name__ == "__main__":
    unittest.main()
