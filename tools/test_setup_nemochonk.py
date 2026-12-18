"""tools/test_setup_nemochonk.py - NemoChonk-Nano-95B-A7B-Preview fallback wiring tests.

Checks download manifest sha256 pins, Mistral card defaults, serve/frontend.py Mistral v15
reasoning_effort rendering, serve/models.py built-in MTP detection, serve/model_pull.py catalog,
platform-specific setup args (1/2/3x V100 CUDA, AMD Halo/Mixed/XTX HIP, Intel Arc SYCL),
and nc_main.cpp attribution notice. No GPU, no network.
"""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]

import maya  # noqa: E402
import maya_quants as Q  # noqa: E402
from serve import frontend, model_pull, models  # noqa: E402


MISTRAL_V15_TEMPLATE = """\
{{- bos_token }}
{%- if reasoning_effort is not defined or reasoning_effort is none %}
    {%- set reasoning_effort = 'high' %}
{%- endif %}
{%- if reasoning_effort not in ['low', 'high', 'max'] %}
    {{- raise_exception('reasoning_effort must be one of "low", "high", or "max"') }}
{%- endif %}
{%- set available_tools = '' %}
{%- if tools is defined and tools is not none and tools|length > 0 %}
    {%- set ns_t = namespace(tools=[]) %}
    {%- for tool in tools %}
        {%- set tf = tool['function'] %}
        {%- set ns_t.tools = ns_t.tools + [{'type': tool['type'] if 'type' in tool else 'function', 'function': {'name': tf['name'], 'description': tf.get('description', ''), 'parameters': tf.get('parameters', {})}}] %}
    {%- endfor %}
    {%- set available_tools = '[AVAILABLE_TOOLS]' ~ (ns_t.tools|tojson) ~ '[/AVAILABLE_TOOLS]' %}
{%- endif %}
{{- available_tools }}[MODEL_SETTINGS]{"reasoning_effort": "{{ reasoning_effort }}"}[/MODEL_SETTINGS]
{%- for m in messages %}
    {%- if m['role'] == 'user' %}[INST]{{ m['content'] }}[/INST]{% endif %}
{%- endfor %}
"""


class NemoChonkManifestAndDefaults(unittest.TestCase):
    def test_download_manifest_pins(self):
        self.assertTrue(maya.nemochonk_published("maya-l"))
        m = maya.nemochonk_entry("maya-l")
        self.assertEqual(m["repo"], "peasantsmith/NemoChonk-Nano-95B-A7B-Preview-Maya-GGUF")
        self.assertEqual(m["folder"], "Maya-L")
        self.assertEqual(len(m["files"]), 2)
        s1 = "NemoChonk-Nano-95B-A7B-Preview-Maya-L-MXFP4-00001-of-00002.gguf"
        s2 = "NemoChonk-Nano-95B-A7B-Preview-Maya-L-MXFP4-00002-of-00002.gguf"
        self.assertEqual(m["files"][s1], 44087605248)
        self.assertEqual(m["sha256"][s1], "5fe92c8eb2f4e664bfa79fd3c8befbe892fda778731b909708d7621f3c04080d")
        self.assertEqual(m["files"][s2], 15873604288)
        self.assertEqual(m["sha256"][s2], "6680ddce9491ef6bae06fd090137b524b89076b00cef831866d6c0553e2439d1")
        vm = maya.nemochonk_vision_model()
        self.assertIsNotNone(vm)
        self.assertEqual(vm["folder"], "vision")
        vf = "mmproj-NemoChonk-Nano-95B-A7B-Preview-BF16.gguf"
        self.assertEqual(vm["files"][vf], 3339266208)
        self.assertEqual(vm["sha256"][vf], "6086fe4e1ac8693e1dcd1f702e3d61e35cddf2646f240ca47c24044270642f98")

    def test_mistral_card_defaults_and_aliases(self):
        self.assertEqual(Q.MODEL_DEFAULTS["nemochonk"],
                         ({"temperature": 1.0, "top_p": 1.0, "min_p": 0.005}, "high"))
        for alias in ("nemochonk-maya-l", "nemochonk", "nemochonk-nano-95b", "mistral-5-nano",
                      "NemoChonk-Nano-95B-A7B-Preview-Maya-L"):
            self.assertEqual(Q.resolve(alias), ("nemochonk", "maya-l"), alias)
        self.assertEqual(Q.resolve("nemochonk-maya-m"), ("nemochonk", "maya-m"))
        self.assertEqual(Q.resolve("NemoChonk-Nano-95B-A7B-Preview-Maya-M"), ("nemochonk", "maya-m"))
        self.assertEqual(Q.resolve("nemochonk-maya-s"), ("nemochonk", "maya-s"))
        self.assertEqual(Q.resolve("NemoChonk-Nano-95B-A7B-Preview-Maya-S"), ("nemochonk", "maya-s"))
        self.assertEqual(Q.config_stem("nemochonk", "maya-l"), "maya-nemochonk-maya-l")
        self.assertEqual(Q.config_stem("nemochonk", "maya-m"), "maya-nemochonk-maya-m")
        self.assertEqual(Q.config_stem("nemochonk", "maya-s"), "maya-nemochonk-maya-s")
        self.assertEqual(Q.shown("nemochonk", "maya-l"), "NemoChonk Nano 95B-A7B · Maya-L")
        self.assertEqual(Q.shown("nemochonk", "maya-m"), "NemoChonk Nano 95B-A7B · Maya-M")
        self.assertEqual(Q.shown("nemochonk", "maya-s"), "NemoChonk Nano 95B-A7B · Maya-S")

    def test_nc_main_attribution_notice(self):
        src = (ROOT / "src" / "nemochonk" / "nc_main.cpp").read_text(encoding="utf-8")
        self.assertIn("NemoChonk engine by Peasant Smith / Project Maya", src)
        self.assertNotIn("Qwen4 engine by Peasant Smith", src)


class NemoChonkFrontendTemplate(unittest.TestCase):
    def setUp(self):
        self._td = tempfile.TemporaryDirectory()
        self.tpl_path = Path(self._td.name) / "chat_template.jinja"
        self.tpl_path.write_text(MISTRAL_V15_TEMPLATE, encoding="utf-8")
        self.tpl = frontend.ChatTemplate(self.tpl_path)

    def tearDown(self):
        self._td.cleanup()

    def test_detection_levels_and_rendering(self):
        self.assertTrue(self.tpl.nemochonk)
        self.assertEqual(self.tpl.thinking_levels(), ["low", "high", "max"])
        self.assertEqual(self.tpl.effort_shown("low"), "low")
        self.assertEqual(self.tpl.effort_shown("high"), "high")
        self.assertEqual(self.tpl.effort_shown("max"), "max")
        self.assertEqual(self.tpl.effort_shown("auto"), "high")
        self.assertEqual(self.tpl.effort_shown("none"), "low")

        msgs = [{"role": "user", "content": "Hello"}]
        for level in ("low", "high", "max"):
            out = self.tpl.render(msgs, reasoning_effort=level)
            self.assertIn(f'"reasoning_effort": "{level}"', out)
            self.assertIn("[INST]Hello[/INST]", out)

        out_off = self.tpl.render(msgs, enable_thinking=False)
        self.assertIn('"reasoning_effort": "low"', out_off)

        tools = [{"name": "get_weather", "description": "Fetch weather", "parameters": {"type": "object"}}]
        out_tools = self.tpl.render(msgs, tools=tools, reasoning_effort="high")
        self.assertIn("[AVAILABLE_TOOLS]", out_tools)
        self.assertIn("get_weather", out_tools)


class NemoChonkModelsAndCatalog(unittest.TestCase):
    def test_builtin_mtp_detected(self):
        cfg = {"exe": str(maya.NEMOCHONK_EXE), "backend": "cuda",
               "args": ["--serve", "--backend", "cuda", "--model", "/tmp/fake-00001-of-00002.gguf"],
               "installer": {"family": "nemochonk", "quant": "NemoChonk-Nano-95B-A7B-Preview-Maya-L",
                             "nemochonk_quant": "maya-l", "mtp": "builtin"}}
        self.assertTrue(models.nemochonk_has_mtp(cfg))
        caps = models.choices(cfg)
        self.assertEqual(caps["draft"], ["auto", "mtp", "none"])

    def test_catalog_exposes_nemochonk_on_cuda_hip_intel(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            for backend, ccs, expect in (("cuda", (70,), True), ("cuda", (61,), False),
                                         ("hip", (), True), ("intel", (), True), ("metal", (), False)):
                rows = {m["id"]: m for m in model_pull.catalog(root, glm_sizes={}, cfg={"backend": backend},
                                                               ccs=ccs, other_sizes={})}
                if expect:
                    self.assertIn("nemochonk-maya-l", rows, backend)
                    self.assertAlmostEqual(rows["nemochonk-maya-l"]["size_gb"], 60.0, delta=0.2)
                else:
                    self.assertNotIn("nemochonk-maya-l", rows, (backend, ccs))


class NemoChonkPlatformSetup(unittest.TestCase):
    def test_v100_cuda_1_2_3_gpus(self):
        gguf = Path("/models/NemoChonk-00001-of-00002.gguf")
        pc1 = {"backend": "cuda", "gpus": [{"index": 0, "vram_gb": 32.0, "arch": 70}]}
        pc2 = {"backend": "cuda", "gpus": [{"index": 0, "vram_gb": 32.0, "arch": 70},
                                           {"index": 1, "vram_gb": 32.0, "arch": 70}]}
        pc3 = {"backend": "cuda", "gpus": [{"index": 0, "vram_gb": 32.0, "arch": 70},
                                           {"index": 1, "vram_gb": 32.0, "arch": 70},
                                           {"index": 2, "vram_gb": 32.0, "arch": 70}]}
        self.assertEqual(maya.nemochonk_default_drafting(pc1), "off")
        self.assertEqual(maya.nemochonk_default_drafting(pc2), "auto")
        self.assertEqual(maya.nemochonk_default_drafting(pc3), "auto")

        a1 = maya.nemochonk_platform_args(pc1, gguf, 32768, "f16", "off", engine_flags={"--model"})
        self.assertIn("--backend", a1)
        self.assertEqual(a1[a1.index("--backend") + 1], "cuda")
        self.assertNotIn("--gpus", a1)
        self.assertEqual(a1[a1.index("--drafting") + 1], "off")

        a3 = maya.nemochonk_platform_args(pc3, gguf, 32768, "f16", "auto", engine_flags={"--model"})
        self.assertEqual(a3[a3.index("--gpus") + 1], "0,1,2")
        self.assertEqual(a3[a3.index("--drafting") + 1], "auto")

    def test_amd_hip_halo_mixed_xtx(self):
        gguf = Path("/models/NemoChonk-00001-of-00002.gguf")
        # Halo APU alone: auto UMA direct-read, no --reserve-gb
        pc_halo = {"backend": "hip", "gpus": [{"index": 0, "arch": "gfx1151", "integrated": True, "vram_gb": 192.0}]}
        self.assertEqual(maya.nemochonk_default_drafting(pc_halo), "auto")
        ah = maya.nemochonk_platform_args(pc_halo, gguf, 32768, "f16", "auto", engine_flags={"--model"})
        self.assertEqual(ah[ah.index("--backend") + 1], "hip")
        self.assertNotIn("--reserve-gb", ah)
        self.assertNotIn("--layer-split", ah)

        # Mixed Halo + 7900 XTX: pass both GPUs, no --layer-split so MAYA_NC_HELPER=auto engages
        pc_mix = {"backend": "hip", "gpus": [{"index": 1, "arch": "gfx1100", "integrated": False, "vram_gb": 24.0},
                                             {"index": 0, "arch": "gfx1151", "integrated": True, "vram_gb": 192.0}]}
        am = maya.nemochonk_platform_args(pc_mix, gguf, 32768, "f16", "auto", engine_flags={"--model"})
        self.assertEqual(am[am.index("--gpus") + 1], "0,1")
        self.assertNotIn("--layer-split", am)

        # Discrete 7900 XTX alone: sets --reserve-gb >= 2.0, omits --ram-gb
        pc_xtx = {"backend": "hip", "gpus": [{"index": 1, "arch": "gfx1100", "integrated": False, "vram_gb": 24.0}]}
        ax = maya.nemochonk_platform_args(pc_xtx, gguf, 32768, "f16", "auto", engine_flags={"--model"})
        self.assertIn("--reserve-gb", ax)
        self.assertGreaterEqual(float(ax[ax.index("--reserve-gb") + 1]), 2.0)
        self.assertNotIn("--ram-gb", ax)

    def test_intel_arc_sycl(self):
        gguf = Path("/models/NemoChonk-00001-of-00002.gguf")
        pc_arc = {"backend": "intel", "gpus": [{"index": 0, "name": "Intel Arc B580", "vram_gb": 12.0}]}
        self.assertEqual(maya.nemochonk_default_drafting(pc_arc), "auto")
        ai = maya.nemochonk_platform_args(pc_arc, gguf, 32768, "f16", "auto", engine_flags={"--model"})
        self.assertEqual(ai[ai.index("--backend") + 1], "sycl")
        self.assertEqual(ai[ai.index("--gpus") + 1], "0")
        self.assertEqual(ai[ai.index("--drafting") + 1], "auto")

    def test_model_option(self):
        a = SimpleNamespace(model="nemochonk-maya-l", ds4_quant=None, mm3_quant=None, qwen4moe_quant=None,
                            qwen_quant=None, hy4_quant=None, ling_quant=None)
        self.assertIsNone(maya.model_option(a))
        self.assertEqual(a.model, maya.NEMOCHONK)
        self.assertEqual(a.nemochonk_quant, "maya-l")
        # Local --model-dir works for Maya-M / Maya-S even before files are published in download.json
        am = SimpleNamespace(model="nemochonk-maya-m", model_dir="/tmp/maya-m", ds4_quant=None, mm3_quant=None,
                             qwen4moe_quant=None, qwen_quant=None, hy4_quant=None, ling_quant=None)
        self.assertIsNone(maya.model_option(am))
        self.assertEqual(am.model, maya.NEMOCHONK)
        self.assertEqual(am.nemochonk_quant, "maya-m")
        as_ = SimpleNamespace(model="nemochonk-maya-s", model_dir="/tmp/maya-s", ds4_quant=None, mm3_quant=None,
                              qwen4moe_quant=None, qwen_quant=None, hy4_quant=None, ling_quant=None)
        self.assertIsNone(maya.model_option(as_))
        self.assertEqual(as_.model, maya.NEMOCHONK)
        self.assertEqual(as_.nemochonk_quant, "maya-s")

    def test_wsl_setup_defaults_to_linux_ext4_and_warns_ram(self):
        a = SimpleNamespace(models_dir=None, model_dir=None, no_vision=False, yes=True)
        warns, oks = [], []
        fake_home = Path("/home/testuser")
        win_root = Path("/mnt/c/Maya-data/models")
        win_dir = win_root / maya.NEMOCHONK
        with (mock.patch.object(maya.S, "is_wsl", return_value=True),
              mock.patch.object(maya.S, "wsl_windows_drive", side_effect=lambda p: str(p).startswith("/mnt/")),
              mock.patch.object(maya.S, "wsl_host_ram_gb", return_value=64.0),
              mock.patch.object(maya, "mem_gb", return_value=(31.0, 28.0)),
              mock.patch.object(maya, "_nemochonk_wsl_free_gb", return_value=120.0),
              mock.patch.object(Path, "home", return_value=fake_home),
              mock.patch.object(maya, "ok", side_effect=oks.append),
              mock.patch.object(maya, "warn", side_effect=warns.append)):
            mr, d = maya.nemochonk_wsl_setup(a, win_root, win_dir, "maya-l", {})
        self.assertEqual(mr, fake_home / "maya-models")
        self.assertEqual(d, fake_home / "maya-models" / maya.NEMOCHONK)
        self.assertTrue(any("Linux disk" in m for m in oks))
        self.assertTrue(any(".wslconfig" in m and "memory=56GB" in m for m in warns))

    def test_wsl_setup_keeps_path_and_warns_when_disk_tight(self):
        a = SimpleNamespace(models_dir=None, model_dir=None, no_vision=False, yes=True)
        warns = []
        win_root = Path("/mnt/c/Maya-data/models")
        win_dir = win_root / maya.NEMOCHONK
        with (mock.patch.object(maya.S, "is_wsl", return_value=True),
              mock.patch.object(maya.S, "wsl_windows_drive", side_effect=lambda p: str(p).startswith("/mnt/")),
              mock.patch.object(maya.S, "wsl_host_ram_gb", return_value=64.0),
              mock.patch.object(maya, "mem_gb", return_value=(56.0, 52.0)),
              mock.patch.object(maya, "_nemochonk_wsl_free_gb", return_value=20.0),
              mock.patch.object(Path, "home", return_value=Path("/home/testuser")),
              mock.patch.object(maya, "warn", side_effect=warns.append)):
            mr, d = maya.nemochonk_wsl_setup(a, win_root, win_dir, "maya-l", {})
        self.assertEqual(mr, win_root)
        self.assertEqual(d, win_dir)
        self.assertTrue(any("9p" in m and "20 GB free" in m for m in warns))
        self.assertFalse(any(".wslconfig" in m for m in warns))

    def test_wsl_setup_noop_outside_wsl(self):
        a = SimpleNamespace(models_dir=None, model_dir=None, no_vision=False, yes=True)
        win_root = Path("/mnt/c/Maya-data/models")
        win_dir = win_root / maya.NEMOCHONK
        with mock.patch.object(maya.S, "is_wsl", return_value=False):
            mr, d = maya.nemochonk_wsl_setup(a, win_root, win_dir, "maya-l", {})
        self.assertEqual((mr, d), (win_root, win_dir))


if __name__ == "__main__":
    unittest.main()
