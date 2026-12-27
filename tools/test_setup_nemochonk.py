# SPDX-License-Identifier: LicenseRef-Maya-Attribution-1.0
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
        self.assertTrue(maya.nemochonk_published("maya-m"))
        mm = maya.nemochonk_entry("maya-m")
        self.assertEqual(mm["repo"], "peasantsmith/NemoChonk-Nano-95B-A7B-Preview-Maya-GGUF")
        self.assertEqual(mm["folder"], "Maya-M")
        self.assertEqual(len(mm["files"]), 2)
        ms1 = "NemoChonk-Nano-95B-A7B-Preview-Maya-M-IQ3_S-00001-of-00002.gguf"
        ms2 = "NemoChonk-Nano-95B-A7B-Preview-Maya-M-IQ3_S-00002-of-00002.gguf"
        self.assertEqual(mm["files"][ms1], 44439694368)
        self.assertEqual(mm["sha256"][ms1], "c2afe4bb13be7054a80157b44d08cba43b4bdc80a8510599bda156ade72867cf")
        self.assertEqual(mm["files"][ms2], 1486456320)
        self.assertEqual(mm["sha256"][ms2], "ed452dcadc52b7f4b52e8201aea7e4862c13f3bc04f2c29de4bfe8814045ae9f")
        self.assertTrue(maya.nemochonk_published("maya-s"))
        ms = maya.nemochonk_entry("maya-s")
        self.assertEqual(ms["repo"], "peasantsmith/NemoChonk-Nano-95B-A7B-Preview-Maya-GGUF")
        self.assertEqual(ms["folder"], "Maya-S")
        self.assertEqual(len(ms["files"]), 1)
        sf = "NemoChonk-Nano-95B-A7B-Preview-Maya-S-IQ2_M.gguf"
        self.assertEqual(ms["files"][sf], 38628042176)
        self.assertEqual(ms["sha256"][sf], "72fc45471a23d6ff9d7304a3f76f75dcf0daf467035b008d39fb2adc474fdd86")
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
        notice = "Mistral 5 Nano engine by Peasant Smith / Project Maya - https://github.com/mw00/project-maya"
        self.assertIn(notice, src)
        qwen = (ROOT / "src/qwen4moe/LICENSE").read_bytes()
        expected = qwen.replace(b"Qwen4 engine by", b"Mistral 5 Nano engine by")
        self.assertIn(notice.encode(), expected)
        for folder in ("src", "tests", "tools"):
            self.assertEqual((ROOT / folder / "nemochonk/LICENSE").read_bytes(), expected)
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
        self.assertEqual(caps["draft"], ["auto", "mtp", "lookup", "mtp+lookup", "none"])

    def test_catalog_exposes_nemochonk_on_cuda_hip_intel(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            for backend, ccs, expect in (("cuda", (70,), True), ("cuda", (61,), True), ("cuda", (52,), False),
                                         ("hip", (), True), ("intel", (), True), ("metal", (), False)):
                rows = {m["id"]: m for m in model_pull.catalog(root, glm_sizes={}, cfg={"backend": backend},
                                                               ccs=ccs, other_sizes={})}
                if expect:
                    self.assertIn("nemochonk-maya-l", rows, backend)
                    self.assertAlmostEqual(rows["nemochonk-maya-l"]["size_gb"], 60.0, delta=0.2)
                    self.assertIn("nemochonk-maya-m", rows, backend)
                    self.assertAlmostEqual(rows["nemochonk-maya-m"]["size_gb"], 45.9, delta=0.2)
                    self.assertIn("nemochonk-maya-s", rows, backend)
                    self.assertAlmostEqual(rows["nemochonk-maya-s"]["size_gb"], 38.6, delta=0.2)
                else:
                    self.assertNotIn("nemochonk-maya-l", rows, (backend, ccs))
                    self.assertNotIn("nemochonk-maya-m", rows, (backend, ccs))
                    self.assertNotIn("nemochonk-maya-s", rows, (backend, ccs))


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
        # two Arc cards: the engine's own SYCL ordinals, split by the engine's layer plan
        pc_two = {"backend": "intel", "gpus": [{"index": 0, "name": "Intel Arc Pro B70", "vram_gb": 32.0},
                                               {"index": 1, "name": "Intel Arc Pro B70", "vram_gb": 32.0}]}
        a2 = maya.nemochonk_platform_args(pc_two, gguf, 262144, "q8", "auto", engine_flags={"--model"})
        self.assertEqual(a2[a2.index("--gpus") + 1], "0,1")

        # write_config_nemochonk: 1 card at ordinal 0 keeps MAYA_SYCL_MULTI_DEVICE unset;
        # 2 cards OR a single card at non-zero ordinal (--gpu 1 / iGPU+Arc) sets MAYA_SYCL_MULTI_DEVICE=1
        from unittest import mock
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            fg = tdp / "m.gguf"; fg.write_bytes(b"GGUF")
            tok = tdp / "tok"; tok.mkdir()
            a_cfg = SimpleNamespace(env=[], host=None, api_key=None, port=8080, no_vision=True,
                                    vram_reserve_mib=None, context=16384, kv="f16", drafting="auto",
                                    parallel=None, web_ui=None)
            with mock.patch.object(maya, "ROOT", tdp), \
                 mock.patch.object(maya, "NEMOCHONK_EXE", tdp / "maya-nemochonk"), \
                 mock.patch.object(maya, "nemochonk_engine_flags", return_value={"--model"}), \
                 mock.patch.object(maya, "write_run_script", return_value=tdp / "run.sh"), \
                 mock.patch.object(maya, "say"):
                for pc_case, want_multi in [
                    ({"backend": "intel", "gpus": [{"index": 0, "name": "Arc B580", "vram_gb": 12.0}]}, None),
                    ({"backend": "intel", "gpus": [{"index": 1, "name": "Arc B580", "vram_gb": 12.0}]}, "1"),
                    (pc_two, "1"),
                ]:
                    cp = maya.write_config_nemochonk(a_cfg, pc_case, None, fg, tok, 16384, "f16", "auto",
                                                     tdp, tdp, None, {}, "maya-l")
                    cfg = json.loads(cp.read_text(encoding="utf-8"))
                    self.assertEqual((cfg.get("env") or {}).get("MAYA_SYCL_MULTI_DEVICE"), want_multi)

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
              mock.patch.object(maya.S, "wsl_windows_drive", side_effect=lambda p: p.as_posix().startswith("/mnt/")),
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
              mock.patch.object(maya.S, "wsl_windows_drive", side_effect=lambda p: p.as_posix().startswith("/mnt/")),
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

    def test_cpu_backend_catalog_and_auto_fallback(self):
        from unittest import mock
        # Catalog reports CPU note on CPU backend
        with tempfile.TemporaryDirectory() as td:
            rows = {m["id"]: m for m in model_pull.catalog(Path(td), glm_sizes={}, cfg={"backend": "cpu"},
                                                           ccs=(), other_sizes={})}
            self.assertIn("nemochonk-maya-l", rows)
            self.assertTrue(rows["nemochonk-maya-l"]["note"].startswith("CPU;"), rows["nemochonk-maya-l"]["note"])

        # Explicit --backend cpu succeeds in check_pc for nemochonk
        a_cpu = SimpleNamespace(backend="cpu", model=maya.NEMOCHONK, gpu=None, yes=True, plain=True,
                                model_dir=None, no_vision=False, nvcc=None, gpus_before=None)
        with mock.patch.object(maya, "say"), mock.patch.object(maya, "select_build_backend"):
            pc = maya.check_pc(a_cpu, "nemochonk")
        self.assertEqual(pc["backend"], "cpu")
        self.assertEqual(pc["gpus"], [])

        # Auto-fallback to CPU when no NVIDIA GPU is present for nemochonk
        a_auto = SimpleNamespace(**{**vars(a_cpu), "backend": "auto"})
        with mock.patch.object(maya, "say"), \
             mock.patch.object(maya, "select_build_backend"), \
             mock.patch.object(maya.S, "is_wsl", return_value=False), \
             mock.patch.object(maya.S, "gpus", return_value=[]):
            pc_auto = maya.check_pc(a_auto, "nemochonk")
        self.assertEqual(pc_auto["backend"], "cpu")

    def test_nvidia_small_vram_allowed_and_hip_vision_enabled(self):
        from unittest import mock
        # 12 GB NVIDIA card (RTX 4070) must NOT trigger GLM-5.3-Flash's <23 GB glm_fit_verdict check
        a_nv = SimpleNamespace(backend="cuda", model=maya.NEMOCHONK, gpu=None, yes=True, plain=True,
                               model_dir=None, no_vision=False, nvcc=None, gpus_before=None, host_compiler=None)
        gpu12 = [{"index": 0, "name": "RTX 4070", "vram_gb": 12.0, "arch": 89, "driver": "560.35"}]
        with mock.patch.object(maya, "say"), \
             mock.patch.object(maya, "select_build_backend"), \
             mock.patch.object(maya.S, "is_wsl", return_value=False), \
             mock.patch.object(maya.S, "gpus", return_value=gpu12), \
             mock.patch.object(maya, "choose_gpus", return_value=gpu12), \
             mock.patch.object(maya, "find_nvcc", return_value=("/usr/local/cuda/bin/nvcc", (12, 8))), \
             mock.patch.object(maya, "mem_gb", return_value=(64.0, 50.0)), \
             mock.patch.object(maya, "WIN", False), \
             mock.patch.object(maya.sys, "platform", "linux"), \
             mock.patch.object(maya.shutil, "which", return_value="/usr/bin/g++"), \
             mock.patch.object(maya.S, "out", return_value="g++ 13.3"), \
             mock.patch.object(maya, "pick_cmake", return_value="/usr/bin/cmake"), \
             mock.patch.object(maya, "tool_version", return_value=(3, 28)), \
             mock.patch.object(maya, "glm_fit_verdict") as m_glm:
            pc = maya.check_pc(a_nv, "nemochonk")
        self.assertEqual(pc["backend"], "cuda")
        m_glm.assert_not_called()

        # AMD HIP must pass text_only=False for nemochonk (vision is supported on HIP)
        a_hip = SimpleNamespace(**{**vars(a_nv), "backend": "hip"})
        with mock.patch.object(maya, "check_hip_pc", return_value={"backend": "hip", "gpus": []}) as m_hip:
            maya.check_pc(a_hip, "nemochonk")
        self.assertEqual(m_hip.call_args.kwargs.get("text_only"), False)

        # Metal error names NemoChonk, not Cyber-Frost
        a_mac = SimpleNamespace(**{**vars(a_nv), "backend": "metal"})
        with mock.patch.object(maya, "say"), \
             mock.patch.object(maya, "fail", side_effect=SystemExit(1)) as m_fail:
            with self.assertRaises(SystemExit):
                maya.check_pc(a_mac, "nemochonk")
        msg = " ".join(str(x) for x in m_fail.call_args.args)
        self.assertIn("NemoChonk", msg)
        self.assertNotIn("Cyber-Frost", msg)

    def test_compile_cpu_nemochonk_cmake_flags(self):
        from unittest import mock
        with tempfile.TemporaryDirectory() as td:
            bdir = Path(td) / "build-cpu"
            bdir.mkdir()
            calls = []
            nc_bin = bdir / ("maya-nemochonk.exe" if maya.WIN else "maya-nemochonk")

            def fake_cmake_steps(conf, build, env, bat, vcvars=None):
                calls.append((list(conf), list(build)))
                nc_bin.write_bytes(b"bin")
                return None

            with mock.patch.object(maya, "BUILD", bdir), \
                 mock.patch.object(maya, "NEMOCHONK_EXE", nc_bin), \
                 mock.patch.object(maya, "STAMP", bdir / ".maya-build.json"), \
                 mock.patch.object(maya, "pick_cmake", return_value="cmake"), \
                 mock.patch.object(maya, "cached_generator", return_value="Ninja"), \
                 mock.patch.object(maya, "venv_tool", return_value="ninja"), \
                 mock.patch.object(maya, "cmake_steps", side_effect=fake_cmake_steps), \
                 mock.patch.object(maya, "say"):
                meta = maya.compile_engine_qwen4moe_cpu(Path(td) / "llama", "srcfp1", target="maya-nemochonk")
            self.assertEqual(meta["backend"], "cpu")
            self.assertIn("maya-nemochonk", meta["targets"])
            conf_cmd, build_cmd = calls[0]
            self.assertIn("-DMAYA_NEMOCHONK_ONLY=ON", conf_cmd)
            self.assertIn("-DMAYA_QWEN4MOE_ONLY=OFF", conf_cmd)
            self.assertIn("maya-nemochonk", build_cmd)

    def test_tokenizer_step_requires_all_five_files(self):
        from unittest import mock
        with tempfile.TemporaryDirectory() as td:
            mdir = Path(td)
            tok_dir = mdir / maya.NEMOCHONK_DIR / "tokenizer"
            tok_dir.mkdir(parents=True)
            # Only 2 of 5 files present -> must NOT skip extraction
            (tok_dir / "vocab.json").write_text("{}", encoding="utf-8")
            (tok_dir / "merges.txt").write_text("a b\n", encoding="utf-8")
            gguf = mdir / "shard-00001-of-00002.gguf"
            gguf.write_bytes(b"GGUF")
            a = SimpleNamespace(rebuild=False)
            with mock.patch.object(maya, "say"), \
                 mock.patch("subprocess.run", return_value=SimpleNamespace(returncode=0, stdout="", stderr="")) as m_run:
                maya.nemochonk_tokenizer_step(a, mdir, gguf)
            m_run.assert_called_once()

            # All 5 files present -> skips extraction
            for name in ("token_type.json", "tokenizer.json", "chat_template.jinja"):
                (tok_dir / name).write_text("x", encoding="utf-8")
            with mock.patch.object(maya, "say"), \
                 mock.patch("subprocess.run") as m_run2:
                maya.nemochonk_tokenizer_step(a, mdir, gguf)
            m_run2.assert_not_called()

    def test_partial_mmproj_triggers_resume_and_sha_check(self):
        from unittest import mock
        vm = maya.nemochonk_vision_model()
        vf_name = next(iter(vm["files"]))
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            vdir = d / vm["folder"]
            vdir.mkdir(parents=True)
            partial = vdir / vf_name
            partial.write_bytes(b"GGUF" + b"\x00" * 100)  # truncated download
            _, found_mm = maya.nemochonk_find_gguf_and_mmproj(d)
            self.assertEqual(found_mm, partial)
            self.assertIsNotNone(maya.file_incomplete(vm, partial))
            self.assertIn(found_mm.name, vm["files"])

            # Verify Step 7 calls offer_download and sha256_checked on the partial manifest file
            a = SimpleNamespace(model=maya.NEMOCHONK, nemochonk_quant="maya-l", backend="cpu", yes=True,
                                plain=True, no_start=True, no_vision=False, check=False, rebuild=False,
                                model_dir=None, models_dir=str(d), context=16384, kv="f16", drafting=None,
                                port=8000, host="127.0.0.1", api_key=None, gpu=None, force_download=False)
            nc_home = d / maya.NEMOCHONK
            (nc_home / vm["folder"]).mkdir(parents=True, exist_ok=True)
            partial2 = nc_home / vm["folder"] / vf_name
            partial2.write_bytes(b"GGUF" + b"\x00" * 100)
            shard_dir = nc_home / "Maya-L"
            shard_dir.mkdir(parents=True, exist_ok=True)
            for fname in maya.nemochonk_entry("maya-l")["files"]:
                (shard_dir / fname).write_bytes(b"GGUF")
            fake_exe = d / "maya-nemochonk"
            fake_exe.write_bytes(b"bin")
            dl_calls = []

            def fake_offer(args_ns, what, folder, files, m):
                dl_calls.append((what, [p.name for p in files]))
                return True

            real_inc = maya.file_incomplete

            def inc_side(m, path):
                return real_inc(m, path) if path.name == vf_name else None

            with mock.patch.object(maya, "say"), \
                 mock.patch.object(maya, "NEMOCHONK_EXE", fake_exe), \
                 mock.patch.object(maya, "check_pc", return_value={"backend": "cpu", "gpus": []}), \
                 mock.patch.object(maya, "preflight_download", return_value=True), \
                 mock.patch.object(maya, "tools_step", return_value=d / "llama"), \
                 mock.patch.object(maya, "build_step", return_value={"backend": "cpu"}), \
                 mock.patch.object(maya, "nemochonk_tokenizer_step", return_value=nc_home / "tok"), \
                 mock.patch.object(maya, "offer_download", side_effect=fake_offer), \
                 mock.patch.object(maya, "sha256_checked", return_value=True) as m_sha, \
                 mock.patch.object(maya, "write_config_nemochonk", return_value=d / "cfg.json"), \
                 mock.patch.object(maya, "ablate_step") as m_ablate, \
                 mock.patch.object(maya, "file_incomplete", side_effect=inc_side):
                res = maya.set_up_nemochonk(a, {})
            self.assertEqual(res, d / "cfg.json")
            self.assertIn(("the vision file", [vf_name]), dl_calls)
            sha_files = [c.args[0].name for c in m_sha.call_args_list]
            self.assertIn(vf_name, sha_files)
            m_ablate.assert_called_once_with(d / "cfg.json", "nemochonk", d.resolve(), a)

    def test_ablate_wiring_constants(self):
        self.assertEqual(
            maya.ABLATE_DIRECTIONS["nemochonk"],
            ("NemoChonk-Nano-95B-A7B-Preview", "peasantsmith/NemoChonk-Nano-95B-A7B-Preview-Maya-GGUF"),
        )
        self.assertEqual(
            maya.ABLATE_HUB_NAMES["nemochonk"],
            "NemoChonk-Nano-95B-A7B-Preview-refusal-direction.bin",
        )
        self.assertEqual(maya.ABLATE_MANIFESTS["nemochonk"], maya.NEMOCHONK_MANIFEST)

    def test_intel_linux_sycl_immediate_commandlists_wiring(self):
        import os
        from unittest import mock
        import serve.server as SV
        keys = ("UR_L0_USE_IMMEDIATE_COMMANDLISTS", "SYCL_PI_LEVEL_ZERO_USE_IMMEDIATE_COMMANDLISTS")
        cfg_intel = {"backend": "intel", "args": ["--serve", "--backend", "sycl", "--gpus", "0"]}
        cfg_sycl_arg = {"args": ["--serve", "--backend", "sycl", "--gpus", "0"]}
        cfg_cuda = {"backend": "cuda", "args": ["--serve", "--backend", "cuda"]}
        clean_env = {k: v for k, v in os.environ.items() if k not in keys}

        # Linux/WSL2 SYCL sets both vars when unset
        with mock.patch.object(maya.sys, "platform", "linux"), \
             mock.patch.object(SV.sys, "platform", "linux"), \
             mock.patch.dict(os.environ, clean_env, clear=True):
            env_m = maya.apply_intel_linux_sycl_env({}, cfg_intel)
            env_s = SV.child_env(cfg_intel)
            env_arg = SV.child_env(cfg_sycl_arg)
            env_cu = SV.child_env(cfg_cuda)
            for k in keys:
                self.assertEqual(env_m.get(k), "1")
                self.assertEqual(env_s.get(k), "1")
                self.assertEqual(env_arg.get(k), "1")
                self.assertNotIn(k, env_cu)

            # User shell override is preserved
            os.environ["UR_L0_USE_IMMEDIATE_COMMANDLISTS"] = "0"
            env_ovr = SV.child_env(cfg_intel)
            self.assertEqual(env_ovr.get("UR_L0_USE_IMMEDIATE_COMMANDLISTS"), "0")
            self.assertEqual(env_ovr.get("SYCL_PI_LEVEL_ZERO_USE_IMMEDIATE_COMMANDLISTS"), "1")
            env_m_ovr = maya.apply_intel_linux_sycl_env({"UR_L0_USE_IMMEDIATE_COMMANDLISTS": "0"}, cfg_intel)
            self.assertEqual(env_m_ovr.get("UR_L0_USE_IMMEDIATE_COMMANDLISTS"), "0")
            self.assertEqual(env_m_ovr.get("SYCL_PI_LEVEL_ZERO_USE_IMMEDIATE_COMMANDLISTS"), "1")

            # Config env override is preserved
            del os.environ["UR_L0_USE_IMMEDIATE_COMMANDLISTS"]
            cfg_ovr = {**cfg_intel, "env": {"SYCL_PI_LEVEL_ZERO_USE_IMMEDIATE_COMMANDLISTS": "0"}}
            env_cfg = SV.child_env(cfg_ovr)
            self.assertEqual(env_cfg.get("UR_L0_USE_IMMEDIATE_COMMANDLISTS"), "1")
            self.assertEqual(env_cfg.get("SYCL_PI_LEVEL_ZERO_USE_IMMEDIATE_COMMANDLISTS"), "0")
            env_m_cfg = maya.apply_intel_linux_sycl_env({}, cfg_ovr)
            self.assertEqual(env_m_cfg.get("UR_L0_USE_IMMEDIATE_COMMANDLISTS"), "1")
            self.assertNotIn("SYCL_PI_LEVEL_ZERO_USE_IMMEDIATE_COMMANDLISTS", env_m_cfg)

        # Windows is left completely untouched
        with mock.patch.object(maya.sys, "platform", "win32"), \
             mock.patch.object(SV.sys, "platform", "win32"), \
             mock.patch.dict(os.environ, clean_env, clear=True):
            env_mw = maya.apply_intel_linux_sycl_env({}, cfg_intel)
            env_sw = SV.child_env(cfg_intel)
            for k in keys:
                self.assertNotIn(k, env_mw)
                self.assertNotIn(k, env_sw)

    def _run_setup_kv(self, ctx: int, kv_arg: str | None = None, prev: dict | None = None, backend="cpu"):
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            nc_home = d / maya.NEMOCHONK
            shard_dir = nc_home / "Maya-L"
            shard_dir.mkdir(parents=True, exist_ok=True)
            for fname in maya.nemochonk_entry("maya-l")["files"]:
                (shard_dir / fname).write_bytes(b"GGUF")
            fake_exe = d / "maya-nemochonk"
            fake_exe.write_bytes(b"bin")
            a = SimpleNamespace(
                model=maya.NEMOCHONK, nemochonk_quant="maya-l", backend=backend, yes=True,
                plain=True, no_start=True, no_vision=True, check=False, rebuild=False,
                model_dir=None, models_dir=str(d), context=ctx, kv=kv_arg, drafting=None,
                port=8000, host="127.0.0.1", api_key=None, gpu=None, force_download=False,
            )
            oks, written_kv = [], []

            def fake_write_cfg(*args, **kwargs):
                # write_config_nemochonk(a, pc, meta, gguf, tok, ctx, kv, drafting, ...)
                written_kv.append((args[5], args[6]))
                return d / "cfg.json"

            with mock.patch.object(maya, "say"), \
                 mock.patch.object(maya, "ok", side_effect=oks.append), \
                 mock.patch.object(maya, "ROOT", d), \
                 mock.patch.object(maya, "NEMOCHONK_EXE", fake_exe), \
                 mock.patch.object(maya, "check_pc", return_value={"backend": backend, "gpus": []}), \
                 mock.patch.object(maya, "preflight_download", return_value=True), \
                 mock.patch.object(maya, "tools_step", return_value=d / "llama"), \
                 mock.patch.object(maya, "build_step", return_value={"backend": backend}), \
                 mock.patch.object(maya, "nemochonk_tokenizer_step", return_value=nc_home / "tok"), \
                 mock.patch.object(maya, "file_incomplete", return_value=None), \
                 mock.patch.object(maya, "sha256_checked", return_value=True), \
                 mock.patch.object(maya, "write_config_nemochonk", side_effect=fake_write_cfg), \
                 mock.patch.object(maya, "ablate_step"):
                res = maya.set_up_nemochonk(a, prev or {})
            self.assertEqual(res, d / "cfg.json")
            self.assertEqual(len(written_kv), 1)
            return written_kv[0], oks

    def test_custom_kv_profiles(self):
        ctx = 524288
        prefix = ["--backend", "cuda", "--max-context", str(ctx), "--kv-streaming", "auto"]
        for k in range(2, 9):
            for v in range(2, 9):
                for fits in (8, 16):
                    flags = ["--k", f"kvarn{k}", "--v", f"kvarn{v}", "--kv-tail", "1024",
                             "--kv-kvarn-iters", str(fits)]
                    cfg = {"exe": "maya-nemochonk", "args": prefix + flags, "gpu": [0]}
                    self.assertEqual(models.shown_settings(cfg)["kv"], "custom")
                    saved = models.apply(cfg, {"cpu_threads": 4})["args"]
                    self.assertEqual(saved[:len(prefix + flags)], prefix + flags)
                    profile = maya.NCKV.profile(saved, ctx, "cuda")
                    self.assertEqual((profile.k, profile.v, profile.fit_iters, profile.tail), (k, v, fits, 1024))
                    emitted = maya.nemochonk_platform_args({"backend": "cuda"}, Path("test.gguf"), ctx, profile, "off")
                    self.assertEqual(emitted[emitted.index("--k"):-2], flags)
                    self.assertNotIn("--kv", emitted)
                    self.assertEqual(maya.nemochonk_kv_bytes(ctx, profile),
                                     (980 + 128 * (k + v)) * 2**20 + 8 * 1280 * 1024)
                    reset = models.apply(cfg, {"kv": "q8"})["args"]
                    self.assertEqual(reset, prefix + ["--kv", "q8"])

    def test_a_form_that_falls_back_to_auto_keeps_a_custom_kv_profile(self):
        """A form that does not know about the custom KV mode sends "auto" (its default): the custom profile stays,
        whichever way it is expressed (--k/--v, --kv-tail, an unknown --kv value, f32); an explicit other mode
        still replaces it."""
        prefix = ["--backend", "cuda", "--max-context", "524288"]
        for flags in (["--k", "kvarn4", "--v", "kvarn4"], ["--kv", "q8", "--kv-tail", "128"],
                      ["--kv", "paged"], ["--kv", "f32"], ["--kv", "q8", "--kv", "q8"]):
            with self.subTest(flags=flags):
                cfg = {"exe": "maya-nemochonk", "args": prefix + flags, "gpu": [0]}
                self.assertEqual(models.shown_settings(cfg)["kv"], "custom")
                saved = models.apply(cfg, {"kv": "auto"})["args"]
                self.assertEqual(saved[:len(prefix + flags)], prefix + flags)
                self.assertEqual(models.shown_settings({**cfg, "args": saved})["kv"], "custom")
                reset = models.apply(cfg, {"kv": "q8"})["args"]
                self.assertEqual(reset, prefix + ["--kv", "q8"])

    def test_setup_ring_budget_independent_of_prefill_chunk(self):
        flags = ["--k", "kvarn7", "--v", "kvarn7", "--kv-tail", "1024"]
        budget = maya.nemochonk_kv_bytes(32768, "q8") - (8 << 20)
        for chunk in ("512", "4096"):
            prev = {"exe": "maya-nemochonk", "args": ["--backend", "cuda", "--prefill-chunk", chunk] + flags}
            (_, profile), oks = self._run_setup_kv(32768, prev=prev, backend="cuda")
            self.assertEqual(maya.nemochonk_kv_bytes(32768, profile), budget)
            self.assertEqual(maya.nemochonk_kv_bytes(32768, profile, 8), budget - 32768 * 680)
            self.assertTrue(any(f"cache up to ~{budget / (1 << 30):.2f} GiB" in line for line in oks))

    def test_custom_setup_rerun(self):
        for flags in (["--kv", "q8", "--kv-tail", "128"], ["--k", "kvarn3", "--v", "kvarn7"]):
            prev = {"exe": "maya-nemochonk", "args": ["--backend", "cuda"] + flags, "gpu": [0]}
            (_, profile), oks = self._run_setup_kv(32768, prev=prev, backend="cuda")
            self.assertEqual(list(profile.args), flags)
            self.assertFalse(any("switched" in line for line in oks))
            (_, reset), _ = self._run_setup_kv(32768, "q8", prev, backend="cuda")
            self.assertEqual(reset, "q8")
            self.assertEqual(models.apply(prev, {"kv": "q8"})["args"].count("--kv-tail"), 0)
            if profile.k:
                self.assertEqual(maya.nemochonk_kv_bytes(129, profile),
                                 8 * (4 * (1536 + 2048 * 10) + 129 * (136 + 1024)) + 129 * 680)
            else:
                self.assertEqual(maya.nemochonk_kv_bytes(32768, profile), 9 * 32768 * 680 + 8 * 256 * 1024)

    def test_custom_kv_config_writer(self):
        with tempfile.TemporaryDirectory() as td, mock.patch.object(maya, "ROOT", Path(td)), \
             mock.patch.object(maya, "keep_config_backups"), mock.patch.object(maya, "write_run_script"), \
             mock.patch.object(maya, "nemochonk_engine_flags", return_value=set()), mock.patch.object(maya, "ok"):
            root = Path(td)
            target = root / f"{Q.config_stem('nemochonk', 'maya-l')}.json"
            flags = ["--v", "kvarn2", "--k", "kvarn8", "--kv-kvarn-iters", "8", "--kv-tail", "256"]
            target.write_text(json.dumps({"args": flags + ["--kv-streaming", "off"]}), encoding="utf-8")
            pc = {"backend": "cuda", "gpus": [{"index": 0}]}
            for given in (None, "q8"):
                a = SimpleNamespace(kv=given, parallel=None, web_ui=None)
                path = maya.write_config_nemochonk(a, pc, None, root / "m.gguf", root, 8192, given or "auto",
                                                    "auto", root, root, None, {})
                args = json.loads(path.read_text(encoding="utf-8"))["args"]
                self.assertEqual(args[args.index("--max-context") + 2:args.index("--drafting")],
                                 ["--kv", "q8"] if given else flags)
                self.assertEqual(maya.flag_value(args, "--kv-streaming"), "off")

    def test_invalid_custom_kv(self):
        pair = ["--k", "kvarn6", "--v", "kvarn4"]
        for flags in (pair[:2], pair + ["--kv", "q8"], pair + ["--kv-kvarn-iters", "9"],
                      ["--kv", "q8", "--kv-kvarn-iters", "16"], ["--kv", "f16", "--kv-tail", "128"],
                      pair + ["--kv-tail", "1"], pair + ["--kv-tail", "1152"], pair + ["--kv-tail"],
                      ["--k", "kvarn9", "--v", "kvarn2"], ["--k", "kvarn2", "--v", "q8"]):
            cfg = {"exe": "maya-nemochonk", "args": ["--backend", "cuda"] + flags, "gpu": [0]}
            with self.assertRaises(ValueError, msg=flags):
                models.apply(cfg, {"context": 1024})
            reset = models.apply(cfg, {"kv": "q8"})["args"]
            self.assertEqual(reset, ["--backend", "cuda", "--max-context", "32768", "--kv", "q8"])
        with self.assertRaisesRegex(ValueError, "CUDA"):
            maya.NCKV.profile(pair, 4096, "hip")
        with self.assertRaises(SystemExit):
            self._run_setup_kv(32768, prev={"exe": "maya-nemochonk", "args": pair[:2]}, backend="cuda")

    def test_kv_defaults_to_auto_at_every_context(self):
        gguf = Path("/models/NemoChonk-00001-of-00002.gguf")
        pc = {"backend": "hip", "gpus": [{"index": 0, "arch": "gfx1100", "integrated": False, "vram_gb": 24.0}]}
        for ctx in (32768, 131072, 262144, 524288, 1048576):
            (got_ctx, got_kv), oks = self._run_setup_kv(ctx, kv_arg=None, prev={})
            self.assertEqual(got_ctx, ctx)
            self.assertEqual(got_kv, "auto", f"expected auto at ctx={ctx}")
            self.assertFalse(any("switched from Q8" in m for m in oks))
            args = maya.nemochonk_platform_args(pc, gguf, got_ctx, got_kv, "auto", engine_flags={"--model"})
            self.assertEqual(args[args.index("--kv") + 1], "auto")

    def test_kv_explicit_f16_and_q8(self):
        gguf = Path("/models/NemoChonk-00001-of-00002.gguf")
        pc = {"backend": "cuda", "gpus": [{"index": 0, "vram_gb": 32.0, "arch": 70}]}
        for ctx in (32768, 131072, 262144):
            for flag_val, want in (("q8", "q8"), ("q8_0", "q8"), ("int8", "q8"), ("f16", "f16"), ("fp16", "f16")):
                (got_ctx, got_kv), oks = self._run_setup_kv(ctx, kv_arg=flag_val, prev={})
                self.assertEqual(got_ctx, ctx)
                self.assertEqual(got_kv, want)
                self.assertFalse(any("switched from Q8" in m for m in oks))
                args = maya.nemochonk_platform_args(pc, gguf, got_ctx, got_kv, "off", engine_flags={"--model"})
                self.assertEqual(args[args.index("--kv") + 1], want)

    def test_prev_q8_config_resets_to_auto_with_notice(self):
        prev_q8 = {
            "installer": {"family": "nemochonk", "nemochonk_quant": "maya-l"},
            "args": ["--serve", "--backend", "hip", "--max-context", "131072", "--kv", "q8"],
        }
        # Re-running setup without --kv q8 writes auto and prints one plain line saying so
        for ctx in (32768, 131072, 262144, 1048576):
            (got_ctx, got_kv), oks = self._run_setup_kv(ctx, kv_arg=None, prev=prev_q8)
            self.assertEqual(got_ctx, ctx)
            self.assertEqual(got_kv, "auto")
            notices = [m for m in oks if "Q8" in m and "AUTO" in m]
            self.assertEqual(len(notices), 1, f"expected one plain reset line, got {oks!r}")
        # Re-running with explicit --kv q8 keeps q8 with no reset notice
        (got_ctx, got_kv), oks = self._run_setup_kv(131072, kv_arg="q8", prev=prev_q8)
        self.assertEqual(got_kv, "q8")
        self.assertFalse(any("switched from Q8" in m for m in oks))

    def test_kv_memory_planner_math_and_models_choices(self):
        # 9 sparse layers (8 trunk + 1 MTP): f16=1280 B/tok, q8=680 B/tok
        self.assertEqual(maya.nemochonk_kv_bytes(32768, "auto"), maya.nemochonk_kv_bytes(32768, "f16"))
        self.assertEqual(maya.nemochonk_kv_bytes(262144, "auto"), maya.nemochonk_kv_bytes(262144, "f16"))
        self.assertEqual(maya.nemochonk_kv_bytes(524288, "auto"), maya.nemochonk_kv_bytes(524288, "f16"))
        # At 1M: max(512K*1024, 1M*544) + 1M*256 = (544 + 256) MiB/layer * 9 = 7200 MiB = 7.03125 GiB
        b_1m_auto = maya.nemochonk_kv_bytes(1048576, "auto")
        b_1m_f16 = maya.nemochonk_kv_bytes(1048576, "f16")
        self.assertEqual(b_1m_auto, 9 * (1048576 * 544 + 1048576 * 256))
        self.assertAlmostEqual(b_1m_auto / (1 << 30), 7.03125, places=5)
        self.assertAlmostEqual(b_1m_f16 / (1 << 30), 11.25, places=5)
        self.assertLess(b_1m_auto, b_1m_f16)
        # serve/models.py exposes auto, f16, q8, seal4 and keeps kv streaming flags in NEMOCHONK_KEPT_FLAGS
        self.assertIn("--kv-streaming", maya.NEMOCHONK_KEPT_FLAGS)
        self.assertIn("--kv-resident", maya.NEMOCHONK_KEPT_FLAGS)
        cfg = {"exe": str(maya.NEMOCHONK_EXE), "backend": "cuda",
               "args": ["--serve", "--backend", "cuda", "--model", "/tmp/fake-00001-of-00002.gguf", "--kv", "auto"],
               "installer": {"family": "nemochonk", "quant": "NemoChonk-Nano-95B-A7B-Preview-Maya-L",
                             "nemochonk_quant": "maya-l", "mtp": "builtin"}}
        self.assertEqual(models.choices(cfg)["kv"], ["auto", "f16", "q8", "seal4"])
        self.assertEqual(models.settings_of(cfg)["kv"], "auto")
        updated = models.apply(cfg, {"kv": "f16"})
        self.assertEqual(models.settings_of(updated)["kv"], "f16")
        updated_seal4 = models.apply(updated, {"kv": "seal4"})
        self.assertEqual(updated_seal4["args"][updated_seal4["args"].index("--kv") + 1], "seal4")
        updated2 = models.apply(updated, {"kv": "auto"})
        self.assertEqual(models.settings_of(updated2)["kv"], "auto")

    def test_choose_nemochonk_quant_offers_maya_l_m_s_and_recommends_by_memory(self):
        captured = {}

        def fake_choose(title, intro, rows, default, auto):
            captured["title"] = title
            captured["rows"] = rows
            captured["default"] = default
            return default if auto else len(rows) - 1

        # 1) Interactive setup on a large machine (24 GB GPU + 96 GB RAM): Maya-L recommended, all 3 offered
        a = SimpleNamespace(nemochonk_quant=None, model_dir=None, backend="cuda", yes=False, check=False)
        gpu24 = [{"index": 0, "name": "RTX 3090", "vram_gb": 24.0, "arch": 86}]
        with mock.patch.object(maya, "mem_gb", return_value=(96.0, 80.0)), \
             mock.patch.object(maya, "setup_gpus", return_value=gpu24), \
             mock.patch.object(maya, "choose", side_effect=fake_choose):
            picked = maya.choose_nemochonk_quant(a, {})
        labels = [r[0] for r in captured["rows"]]
        self.assertTrue(any("Maya-L" in s for s in labels), labels)
        self.assertTrue(any("Maya-M" in s for s in labels), labels)
        self.assertTrue(any("Maya-S" in s for s in labels), labels)
        self.assertIn("Maya-L", labels[0])
        self.assertEqual(captured["rows"][0][1], "recommended")
        self.assertEqual(picked, "maya-s")

        # 2) --yes on a tighter machine (12 GB GPU + 48 GB RAM -> pool 54 GB): recommends Maya-M
        a_yes = SimpleNamespace(nemochonk_quant=None, model_dir=None, backend="cuda", yes=True, check=False)
        gpu12 = [{"index": 0, "name": "RTX 4070", "vram_gb": 12.0, "arch": 89}]
        with mock.patch.object(maya, "mem_gb", return_value=(48.0, 40.0)), \
             mock.patch.object(maya, "setup_gpus", return_value=gpu12), \
             mock.patch.object(maya, "choose", side_effect=fake_choose):
            self.assertEqual(maya.choose_nemochonk_quant(a_yes, {}), "maya-m")

        # 3) --yes on a 32 GB RAM + 12 GB GPU machine (pool 38 GB): recommends Maya-S
        with mock.patch.object(maya, "mem_gb", return_value=(32.0, 26.0)), \
             mock.patch.object(maya, "setup_gpus", return_value=gpu12), \
             mock.patch.object(maya, "choose", side_effect=fake_choose):
            self.assertEqual(maya.choose_nemochonk_quant(a_yes, {}), "maya-s")

        # 4) Previously installed quant is kept as default on re-setup
        prev_m = {"installer": {"family": "nemochonk", "nemochonk_quant": "maya-m"}}
        with mock.patch.object(maya, "mem_gb", return_value=(96.0, 80.0)), \
             mock.patch.object(maya, "setup_gpus", return_value=gpu24), \
             mock.patch.object(maya, "choose", side_effect=fake_choose):
            self.assertEqual(maya.choose_nemochonk_quant(a_yes, prev_m), "maya-m")

        # 5) Explicit --nemochonk-quant skips the prompt
        a_exp = SimpleNamespace(nemochonk_quant="maya-s", model_dir=None, backend="cuda", yes=False, check=False)
        with mock.patch.object(maya, "choose") as m_choose:
            self.assertEqual(maya.choose_nemochonk_quant(a_exp, {}), "maya-s")
        m_choose.assert_not_called()

        # 6) Local --model-dir infers Maya-M / Maya-S from GGUF filename without prompting
        with tempfile.TemporaryDirectory() as td:
            (Path(td) / "NemoChonk-Nano-95B-A7B-Preview-Maya-M-IQ3_S-00001-of-00002.gguf").write_bytes(b"GGUF")
            a_dir = SimpleNamespace(nemochonk_quant=None, model_dir=td, backend="cuda", yes=False, check=False)
            with mock.patch.object(maya, "choose") as m_choose:
                self.assertEqual(maya.choose_nemochonk_quant(a_dir, {}), "maya-m")
            m_choose.assert_not_called()

    def test_nemochonk_quant_flag_and_import_catalog(self):
        # --nemochonk-quant alone selects nemochonk family
        a_fam = SimpleNamespace(model=None, nemochonk_quant="maya-m", ds4_quant=None, mm3_quant=None,
                                hy4_quant=None, qwen_quant=None, qwen4moe_quant=None, model_dir=None, gguf_dir=None)
        self.assertEqual(maya.choose_family(a_fam, {}), "nemochonk")

        # Bare --model nemochonk leaves nemochonk_quant unset (so setup asks), and pairs with --nemochonk-quant
        a_bare = SimpleNamespace(model="nemochonk", nemochonk_quant=None, ds4_quant=None, mm3_quant=None,
                                 qwen4moe_quant=None, qwen_quant=None, hy4_quant=None, ling_quant=None)
        self.assertIsNone(maya.model_option(a_bare))
        self.assertEqual(a_bare.model, maya.NEMOCHONK)
        self.assertIsNone(a_bare.nemochonk_quant)

        a_pair = SimpleNamespace(model="nemochonk", nemochonk_quant="maya-s", ds4_quant=None, mm3_quant=None,
                                 qwen4moe_quant=None, qwen_quant=None, hy4_quant=None, ling_quant=None)
        self.assertIsNone(maya.model_option(a_pair))
        self.assertEqual(a_pair.nemochonk_quant, "maya-s")

        a_conflict = SimpleNamespace(model="nemochonk-maya-l", nemochonk_quant="maya-m", ds4_quant=None,
                                     mm3_quant=None, qwen4moe_quant=None, qwen_quant=None, hy4_quant=None,
                                     ling_quant=None)
        err = maya.model_option(a_conflict)
        self.assertIsNotNone(err)
        self.assertIn("--nemochonk-quant", err)

        # import_catalog includes Maya-S, Maya-M, Maya-L and vision
        with tempfile.TemporaryDirectory() as td:
            rels = {row["rel"] for row in maya.import_catalog(Path(td))}
        self.assertIn(f"{maya.NEMOCHONK}/Maya-S/NemoChonk-Nano-95B-A7B-Preview-Maya-S-IQ2_M.gguf", rels)
        self.assertIn(f"{maya.NEMOCHONK}/Maya-M/NemoChonk-Nano-95B-A7B-Preview-Maya-M-IQ3_S-00001-of-00002.gguf", rels)
        self.assertIn(f"{maya.NEMOCHONK}/Maya-L/NemoChonk-Nano-95B-A7B-Preview-Maya-L-MXFP4-00001-of-00002.gguf", rels)
        self.assertIn(f"{maya.NEMOCHONK}/vision/mmproj-NemoChonk-Nano-95B-A7B-Preview-BF16.gguf", rels)

    def test_nemochonk_mixed_gpus_two_direction_off_and_setup_preserve(self):
        """Launcher recognizes NemoChonk for --mixed-gpus on/off on BOTH CUDA and HIP leads,
        preserves helper keys across setup, skips partner refresh when off, and starts only the selected engine."""
        from serve import mixed_gpus as MG
        self.assertIn("maya-nemochonk", maya.mixed_targets())

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "build-cuda").mkdir()
            (root / "build-hip").mkdir()
            cuda_exe = root / "build-cuda" / "maya-nemochonk"
            hip_exe = root / "build-hip" / "maya-nemochonk"
            cuda_exe.write_bytes(b"#!/bin/sh\n")
            hip_exe.write_bytes(b"#!/bin/sh\n")
            tok = root / "tok"
            tok.mkdir()
            (tok / "chat_template.jinja").write_text("", encoding="utf-8")
            gguf = root / "NemoChonk-Maya-L.gguf"
            gguf.write_bytes(b"GGUF")

            for lead_be, exe_path, partner_dir in (("cuda", cuda_exe, "build-hip"), ("hip", hip_exe, "build-cuda")):
                cfg = {
                    "exe": str(exe_path),
                    "backend": lead_be,
                    "gpu": [0],
                    "args": ["--serve", "--model", str(gguf)],
                    "installer": {"family": "nemochonk", "nemochonk_quant": "maya-l"},
                }
                self.assertEqual(maya.mixed_family(cfg), "nemochonk")
                warns = []
                with mock.patch.object(maya, "ok", lambda *a: None), \
                     mock.patch.object(maya, "warn", lambda m: warns.append(m)), \
                     mock.patch.object(maya, "say", lambda *a: None):
                    # Explicit on works for BOTH CUDA and HIP leads (never rejected by HIP-only setter)
                    maya.set_mixed_gpus(cfg, "on")
                    self.assertIs(cfg.get("mixed_gpus"), True)
                    self.assertEqual(warns, [], f"unexpected warn for {lead_be} lead with partner built: {warns}")
                    # Explicit off writes mixed_gpus=False and disables MG.config_of even when both builds exist
                    maya.set_mixed_gpus(cfg, "off")
                    self.assertIs(cfg.get("mixed_gpus"), False)

                # With mixed_gpus=False, server MG.config_of must return None (single selected engine only)
                with mock.patch.object(MG, "windows", return_value=False), \
                     mock.patch.object(MG, "nvidia_listed", return_value=True), \
                     mock.patch.object(MG, "amd_listed", return_value=True):
                    self.assertIsNone(MG.config_of(cfg))
                    # Re-setup preserves mixed_gpus=False AND helper tuning keys
                    old_cfg = dict(cfg, mixed_gpu=1, mixed_helper_experts="cold", mixed_helper_cpus="0,1")
                    cfg_path = root / f"{maya.Q.config_stem('nemochonk', 'maya-l')}.json"
                    cfg_path.write_text(json.dumps(old_cfg), encoding="utf-8")
                    pc = {"backend": lead_be, "gpus": [{"index": 0, "vram_gb": 24.0, "arch": 86 if lead_be == "cuda" else "gfx1151"}]}
                    a_re = SimpleNamespace(port=8080, host=None, api_key=None, env=None, no_vision=True,
                                           vram_reserve_mib=None, mixed_gpus=None)
                    with mock.patch.object(maya, "ROOT", root), \
                         mock.patch.object(maya, "NEMOCHONK_EXE", exe_path), \
                         mock.patch.object(maya, "nemochonk_engine_flags", return_value={"--model", "--kv", "--max-context"}), \
                         mock.patch.object(maya, "write_run_script", return_value=root / "run.sh"), \
                         mock.patch.object(maya, "ok", lambda *a: None), \
                         mock.patch.object(maya, "step", lambda *a: None):
                        maya.write_config_nemochonk(a_re, pc, {}, gguf, tok, 32768, "auto", "auto", root, root, None, old_cfg, key="maya-l")
                    written = json.loads(cfg_path.read_text(encoding="utf-8"))
                    self.assertIs(written.get("mixed_gpus"), False)
                    self.assertEqual(written.get("mixed_gpu"), 1)
                    self.assertEqual(written.get("mixed_helper_experts"), "cold")
                    self.assertEqual(written.get("mixed_helper_cpus"), "0,1")
                    # Explicit off stays off in MG.config_of even after setup!
                    self.assertIsNone(MG.config_of(written))

                    # refresh_mixed_builds skips when mixed_gpus is False, calls mixed_builds when enabled
                    (root / partner_dir / "MAYA-BUILD.json").write_text(json.dumps({"src": "old"}), encoding="utf-8")
                    stamp = root / f"build-{lead_be}" / "MAYA-BUILD.json"
                    stamp.write_text(json.dumps({"archs": ["gfx1151"], "rocm": "/opt/rocm"}), encoding="utf-8")
                    called = []
                    with mock.patch.object(maya, "WIN", False), \
                         mock.patch.object(maya, "ROOT", root), \
                         mock.patch.object(maya, "STAMP", stamp), \
                         mock.patch.object(maya, "mixed_builds", lambda a, pc_, ll, tgt, quiet=False: called.append((pc_["backend"], tgt))):
                        maya.refresh_mixed_builds(written)
                        self.assertEqual(called, [], "refresh_mixed_builds must skip when mixed_gpus is False")
                        enabled = dict(written, mixed_gpus=True)
                        maya.refresh_mixed_builds(enabled)
                        self.assertEqual(called, [(lead_be, "maya-nemochonk")])
                    # After refresh_mixed_builds on off config, MG.config_of still selects only the single lead engine
                    self.assertIsNone(MG.config_of(written))

    def test_nemochonk_stale_partner_refresh_failure_and_off_strings(self):
        """Failed partner refresh with stale binary present propagates failure for current launch
        (both lead vendors), skips stale managed binary while preserving saved preference & custom mixed_exe,
        and recognises string/numeric off values without triggering partner discovery/compilation."""
        from serve import mixed_gpus as MG
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "build-cuda").mkdir()
            (root / "build-hip").mkdir()
            cuda_exe = root / "build-cuda" / "maya-nemochonk"
            hip_exe = root / "build-hip" / "maya-nemochonk"
            cuda_exe.write_bytes(b"#!/bin/sh\n")
            hip_exe.write_bytes(b"#!/bin/sh\n")

            for lead_be, lead_exe, partner_dir in (
                ("cuda", cuda_exe, "build-hip"),
                ("hip", hip_exe, "build-cuda"),
            ):
                # Stale managed partner binary exists on disk with old src hash
                (root / partner_dir / "MAYA-BUILD.json").write_text(
                    json.dumps({"src": "stale-src", "archs": ["gfx1151"] if partner_dir == "build-hip" else [86],
                                "targets": ["maya-nemochonk"]}),
                    encoding="utf-8",
                )
                stamp = root / f"build-{lead_be}" / "MAYA-BUILD.json"
                stamp.write_text(
                    json.dumps({"src": "new-src", "archs": ["gfx1151"] if lead_be == "hip" else [86],
                                "rocm": "/opt/rocm", "targets": ["maya-nemochonk"]}),
                    encoding="utf-8",
                )
                cfg = {
                    "exe": str(lead_exe),
                    "backend": lead_be,
                    "gpu": [0],
                    "mixed_gpus": True,
                    "args": ["--serve", "--model", str(root / "m.gguf")],
                    "installer": {"family": "nemochonk", "nemochonk_quant": "maya-l"},
                }

                # 1. String and numeric off values must NOT trigger partner discovery or compilation
                probed = []
                for off_val in (False, 0, "0", "off", "false", "OFF", "False", ""):
                    self.assertTrue(maya.mixed_gpus_is_off(off_val), repr(off_val))
                    off_cfg = dict(cfg, mixed_gpus=off_val)
                    with mock.patch.object(maya, "WIN", False), \
                         mock.patch.object(maya, "ROOT", root), \
                         mock.patch.object(maya, "STAMP", stamp), \
                         mock.patch.object(maya.S, "amd_gpus", side_effect=lambda: probed.append("amd") or []), \
                         mock.patch.object(maya.S, "gpus", side_effect=lambda: probed.append("nv") or []):
                        self.assertTrue(maya.refresh_mixed_builds(off_cfg))
                self.assertEqual(probed, [], "off values must not probe partner GPUs during refresh")

                # 2. Failed partner refresh with stale managed binary present returns False (both vendors)
                warns = []
                with mock.patch.object(maya, "WIN", False), \
                     mock.patch.object(maya, "ROOT", root), \
                     mock.patch.object(maya, "STAMP", stamp), \
                     mock.patch.object(maya.S, "source_hash", return_value="new-src"), \
                     mock.patch.object(maya.S, "amd_gpus", return_value=[{"index": 0, "arch": "gfx1151", "name": "Halo", "vram_gb": 192.0}]), \
                     mock.patch.object(maya.S, "gpus", return_value=[{"index": 0, "arch": 86, "name": "RTX", "vram_gb": 24.0}]), \
                     mock.patch.object(maya, "hip_clang", return_value=None), \
                     mock.patch.object(maya, "toolchain_for", return_value=(None, None)), \
                     mock.patch.object(maya, "warn", lambda m: warns.append(m)), \
                     mock.patch.object(maya, "say", lambda *a: None):
                    ok_refresh = maya.refresh_mixed_builds(cfg)
                    self.assertFalse(ok_refresh, f"stale partner refresh failure must return False for {lead_be} lead")
                    self.assertTrue(warns, f"expected warning on failed refresh for {lead_be} lead")

                # 3. Custom mixed_exe is preserved and not blocked by managed refresh failure
                custom_cfg = dict(cfg, mixed_exe="/custom/path/maya-nemochonk")
                with mock.patch.object(maya, "WIN", False), \
                     mock.patch.object(maya, "ROOT", root), \
                     mock.patch.object(maya, "STAMP", stamp):
                    self.assertTrue(maya.refresh_mixed_builds(custom_cfg))

                # 4. Saved long-term preference stays True on cfg dict (not overwritten) while server skips stale binary
                self.assertIs(cfg["mixed_gpus"], True)
                with mock.patch.dict("os.environ", {"MAYA_MIXED_SKIP_MANAGED": "1"}), \
                     mock.patch.object(MG, "windows", return_value=False), \
                     mock.patch.object(MG, "nvidia_listed", return_value=True), \
                     mock.patch.object(MG, "amd_listed", return_value=True):
                    self.assertIsNone(MG.config_of(cfg))
                    self.assertIsNone(MG.config_of({k: v for k, v in cfg.items() if k != "mixed_gpus"}))

            # 5. HIP-led NemoChonk build message must not promise first-start speed comparison
            said = []
            with mock.patch.object(maya, "WIN", False), \
                 mock.patch.object(maya, "ROOT", root), \
                 mock.patch.object(maya, "STAMP", root / "build-hip" / "MAYA-BUILD.json"), \
                 mock.patch.object(maya.S, "source_hash", return_value="new-src"), \
                 mock.patch.object(maya.S, "gpus", return_value=[{"index": 0, "arch": 86, "name": "RTX", "vram_gb": 24.0}]), \
                 mock.patch.object(maya, "toolchain_for", return_value=(None, None)), \
                 mock.patch.object(maya, "say", lambda m="": said.append(str(m))), \
                 mock.patch.object(maya, "warn", lambda *a: None):
                res = maya.mixed_builds(None, {"backend": "hip", "gpus": [{"index": 0}]}, root, "maya-nemochonk")
            self.assertFalse(res)
            joined = "\n".join(said)
            self.assertIn("NemoChonk", joined)
            self.assertNotIn("first start measures", joined)

            # 6. server_command() propagates MAYA_MIXED_SKIP_MANAGED=1 into launched server env on failed refresh
            #    while preserving mixed_gpus=True in the saved config on disk (both vendors)
            tok_dir = root / "tok"
            tok_dir.mkdir(exist_ok=True)
            (tok_dir / "vocab.json").write_text("{}", encoding="utf-8")
            (tok_dir / "chat_template.jinja").write_text("", encoding="utf-8")
            (root / "m.gguf").write_bytes(b"GGUF")
            for lead_be, lead_exe in (("cuda", cuda_exe), ("hip", hip_exe)):
                cfg_p = root / f"maya-nemochonk-{lead_be}.json"
                saved_cfg = {
                    "exe": str(lead_exe),
                    "backend": lead_be,
                    "gpu": [0],
                    "mixed_gpus": True,
                    "tokenizer": str(tok_dir),
                    "chat_template": str(tok_dir / "chat_template.jinja"),
                    "args": ["--serve", "--model", str(root / "m.gguf")],
                    "installer": {"family": "nemochonk", "nemochonk_quant": "maya-l"},
                }
                cfg_p.write_text(json.dumps(saved_cfg), encoding="utf-8")
                a_start = SimpleNamespace(port=8080, host="127.0.0.1", api_key=None, gpus=None, gpu=None,
                                          no_start=False, yes=True)
                with mock.patch.object(maya, "ROOT", root), \
                     mock.patch.object(maya, "refresh_engine", lambda c: None), \
                     mock.patch.object(maya, "refresh_mixed_builds", return_value=False), \
                     mock.patch.object(maya, "unattended_start", return_value="yes"), \
                     mock.patch.object(maya, "skip_start_calibrations", lambda *a: None), \
                     mock.patch.object(maya, "add_profile", return_value=False), \
                     mock.patch.object(maya, "stale_tuning", return_value=None), \
                     mock.patch.object(maya.S, "UI", object()), \
                     mock.patch.object(maya.S, "amd_gpus", return_value=[]), \
                     mock.patch.object(maya.S, "gpus", return_value=[]):
                    _cmd, launch_env, _info = maya.server_command(cfg_p, a_start)
                self.assertEqual(launch_env.get("MAYA_MIXED_SKIP_MANAGED"), "1")
                self.assertIs(json.loads(cfg_p.read_text(encoding="utf-8"))["mixed_gpus"], True)

    def test_nemochonk_stale_partner_survives_failed_discovery_end_to_end(self):
        """Empty, raising, and unrecognised partner GPU discovery on both leads must still check
        an existing managed partner binary's source/target stamp, propagate the real server_command env
        with MAYA_MIXED_SKIP_MANAGED=1 into serve/mixed_gpus selection, and skip the stale binary for both
        explicit-on and auto selection even when the server's independent probe succeeds."""
        from serve import mixed_gpus as MG
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "build-cuda").mkdir()
            (root / "build-hip").mkdir()
            cuda_exe = root / "build-cuda" / "maya-nemochonk"
            hip_exe = root / "build-hip" / "maya-nemochonk"
            cuda_exe.write_bytes(b"#!/bin/sh\n")
            hip_exe.write_bytes(b"#!/bin/sh\n")
            tok_dir = root / "tok"
            tok_dir.mkdir()
            (tok_dir / "vocab.json").write_text("{}", encoding="utf-8")
            (tok_dir / "chat_template.jinja").write_text("", encoding="utf-8")
            (root / "m.gguf").write_bytes(b"GGUF")

            for lead_be, lead_exe, partner_dir in (
                ("cuda", cuda_exe, "build-hip"),
                ("hip", hip_exe, "build-cuda"),
            ):
                stamp = root / f"build-{lead_be}" / "MAYA-BUILD.json"
                stamp.write_text(
                    json.dumps({"src": "new-src", "archs": ["gfx1151"] if lead_be == "hip" else [86],
                                "rocm": "/opt/rocm", "targets": ["maya-nemochonk"]}),
                    encoding="utf-8",
                )
                partner_stamp = root / partner_dir / "MAYA-BUILD.json"
                partner_stamp.write_text(
                    json.dumps({"src": "stale-src", "archs": ["gfx1151"] if partner_dir == "build-hip" else [86],
                                "targets": ["maya-nemochonk"]}),
                    encoding="utf-8",
                )
                discovery_modes = (
                    ("empty", lambda: []),
                    ("raising", mock.Mock(side_effect=RuntimeError("probe failed"))),
                    ("unrecognised", lambda _be=lead_be: (
                        [{"index": 0, "arch": "gfx9999", "name": "UnknownAMD", "vram_gb": 16.0}]
                        if _be == "cuda"
                        else [{"index": 0, "arch": 35, "name": "OldKepler", "vram_gb": 8.0}]
                    )),
                )
                for mode_name, disc_fn in discovery_modes:
                    for cfg_mode, mixed_val in (("explicit_on", True), ("auto", None)):
                        cfg_p = root / f"maya-nc-{lead_be}-{mode_name}-{cfg_mode}.json"
                        saved_cfg = {
                            "exe": str(lead_exe),
                            "backend": lead_be,
                            "gpu": [0],
                            "tokenizer": str(tok_dir),
                            "chat_template": str(tok_dir / "chat_template.jinja"),
                            "args": ["--serve", "--model", str(root / "m.gguf")],
                            "installer": {"family": "nemochonk", "nemochonk_quant": "maya-l"},
                        }
                        if mixed_val is not None:
                            saved_cfg["mixed_gpus"] = mixed_val
                        cfg_p.write_text(json.dumps(saved_cfg), encoding="utf-8")
                        a_start = SimpleNamespace(port=8080, host="127.0.0.1", api_key=None, gpus=None, gpu=None,
                                                  no_start=False, yes=True)
                        # Run REAL refresh_mixed_builds -> REAL mixed_builds via server_command (no mocking refresh!)
                        with mock.patch.object(maya, "WIN", False), \
                             mock.patch.object(maya, "ROOT", root), \
                             mock.patch.object(maya, "STAMP", stamp), \
                             mock.patch.object(maya, "refresh_engine", lambda c: None), \
                             mock.patch.object(maya, "unattended_start", return_value="yes"), \
                             mock.patch.object(maya, "skip_start_calibrations", lambda *a: None), \
                             mock.patch.object(maya, "add_profile", return_value=False), \
                             mock.patch.object(maya, "stale_tuning", return_value=None), \
                             mock.patch.object(maya, "warn", lambda *a: None), \
                             mock.patch.object(maya, "say", lambda *a: None), \
                             mock.patch.object(maya.S, "UI", None), \
                             mock.patch.object(maya.S, "source_hash", return_value="new-src"), \
                             mock.patch.object(maya.S, "amd_gpus", side_effect=disc_fn if lead_be == "cuda" else (lambda: [])), \
                             mock.patch.object(maya.S, "gpus", side_effect=disc_fn if lead_be == "hip" else (lambda: [])):
                            _cmd, launch_env, _info = maya.server_command(cfg_p, a_start)

                        self.assertEqual(
                            launch_env.get("MAYA_MIXED_SKIP_MANAGED"), "1",
                            f"{lead_be}/{mode_name}/{cfg_mode}: stale binary must set MAYA_MIXED_SKIP_MANAGED=1",
                        )
                        # Feed REAL launch_env into serve/mixed_gpus selection with old binary present &
                        # server's simpler independent probe succeeding!
                        with mock.patch.dict("os.environ", launch_env, clear=True), \
                             mock.patch.object(MG, "windows", return_value=False), \
                             mock.patch.object(MG, "AUTO", True), \
                             mock.patch.object(MG, "nvidia_listed", return_value=True), \
                             mock.patch.object(MG, "amd_listed", return_value=True):
                            self.assertFalse(MG.auto_found(saved_cfg))
                            self.assertIsNone(
                                MG.config_of(saved_cfg),
                                f"{lead_be}/{mode_name}/{cfg_mode}: server must skip stale managed partner",
                            )
                            # Custom mixed_exe must still be honoured
                            custom = dict(saved_cfg, mixed_gpus=True, mixed_exe="/custom/bin/maya-nemochonk")
                            got_custom = MG.config_of(custom)
                            self.assertIsNotNone(got_custom)
                            self.assertEqual(got_custom["exe"], "/custom/bin/maya-nemochonk")

                        # Saved long-term preference on disk must remain untouched
                        disk_cfg = json.loads(cfg_p.read_text(encoding="utf-8"))
                        self.assertEqual(disk_cfg.get("mixed_gpus"), mixed_val)

                # Fresh managed partner stamp with failed discovery does NOT set skip flag
                partner_stamp.write_text(
                    json.dumps({"src": "new-src", "archs": ["gfx1151"] if partner_dir == "build-hip" else [86],
                                "targets": ["maya-nemochonk"]}),
                    encoding="utf-8",
                )
                fresh_cfg = {
                    "exe": str(lead_exe),
                    "backend": lead_be,
                    "gpu": [0],
                    "mixed_gpus": True,
                    "args": ["--serve", "--model", str(root / "m.gguf")],
                    "installer": {"family": "nemochonk", "nemochonk_quant": "maya-l"},
                }
                with mock.patch.object(maya, "WIN", False), \
                     mock.patch.object(maya, "ROOT", root), \
                     mock.patch.object(maya, "STAMP", stamp), \
                     mock.patch.object(maya.S, "source_hash", return_value="new-src"), \
                     mock.patch.object(maya.S, "amd_gpus", side_effect=RuntimeError("probe failed")), \
                     mock.patch.object(maya.S, "gpus", side_effect=RuntimeError("probe failed")):
                    self.assertTrue(maya.refresh_mixed_builds(fresh_cfg))


if __name__ == "__main__":
    unittest.main()
