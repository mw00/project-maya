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
        self.assertTrue(maya.nemochonk_published("maya-xs"))
        mxs = maya.nemochonk_entry("maya-xs")
        self.assertEqual(mxs["repo"], "peasantsmith/NemoChonk-Nano-95B-A7B-Preview-Maya-GGUF")
        self.assertEqual(mxs["folder"], "Maya-XS")
        self.assertEqual(len(mxs["files"]), 1)
        xsf = "NemoChonk-Nano-95B-A7B-Preview-Maya-XS-IQ2_XXS.gguf"
        self.assertEqual(mxs["files"][xsf], 28444141024)
        self.assertEqual(mxs["sha256"][xsf], "d6460f16c4a43f21182299713c6679b0d07b6a0619875cb048ae2820b4f6641d")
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
        self.assertEqual(Q.resolve("nemochonk-maya-xs"), ("nemochonk", "maya-xs"))
        self.assertEqual(Q.resolve("NemoChonk-Nano-95B-A7B-Preview-Maya-XS"), ("nemochonk", "maya-xs"))
        self.assertEqual(Q.resolve("nemochonk-maya-s"), ("nemochonk", "maya-s"))
        self.assertEqual(Q.resolve("NemoChonk-Nano-95B-A7B-Preview-Maya-S"), ("nemochonk", "maya-s"))
        self.assertEqual(Q.config_stem("nemochonk", "maya-l"), "maya-nemochonk-maya-l")
        self.assertEqual(Q.config_stem("nemochonk", "maya-m"), "maya-nemochonk-maya-m")
        self.assertEqual(Q.config_stem("nemochonk", "maya-s"), "maya-nemochonk-maya-s")
        self.assertEqual(Q.config_stem("nemochonk", "maya-xs"), "maya-nemochonk-maya-xs")
        self.assertEqual(Q.shown("nemochonk", "maya-l"), "NemoChonk Nano 95B-A7B · Maya-L")
        self.assertEqual(Q.shown("nemochonk", "maya-m"), "NemoChonk Nano 95B-A7B · Maya-M")
        self.assertEqual(Q.shown("nemochonk", "maya-s"), "NemoChonk Nano 95B-A7B · Maya-S")
        self.assertEqual(Q.shown("nemochonk", "maya-xs"), "NemoChonk Nano 95B-A7B · Maya-XS")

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
                    self.assertIn("nemochonk-maya-xs", rows, backend)
                    self.assertAlmostEqual(rows["nemochonk-maya-xs"]["size_gb"], 28.4, delta=0.2)
                else:
                    self.assertNotIn("nemochonk-maya-l", rows, (backend, ccs))
                    self.assertNotIn("nemochonk-maya-m", rows, (backend, ccs))
                    self.assertNotIn("nemochonk-maya-s", rows, (backend, ccs))
                    self.assertNotIn("nemochonk-maya-xs", rows, (backend, ccs))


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
        axs = SimpleNamespace(model="nemochonk-maya-xs", model_dir="/tmp/maya-xs", ds4_quant=None, mm3_quant=None,
                              qwen4moe_quant=None, qwen_quant=None, hy4_quant=None, ling_quant=None)
        self.assertIsNone(maya.model_option(axs))
        self.assertEqual(axs.model, maya.NEMOCHONK)
        self.assertEqual(axs.nemochonk_quant, "maya-xs")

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

    def test_choose_nemochonk_quant_offers_maya_xs_s_m_l_and_recommends_by_memory(self):
        captured = {}

        def fake_choose(title, intro, rows, default, auto):
            captured["title"] = title
            captured["rows"] = rows
            captured["default"] = default
            return default if auto else 0

        # 1) Interactive setup on a large machine (24 GB GPU + 96 GB RAM): smallest-first order, Maya-L recommended
        a = SimpleNamespace(nemochonk_quant=None, model_dir=None, backend="cuda", yes=False, check=False)
        gpu24 = [{"index": 0, "name": "RTX 3090", "vram_gb": 24.0, "arch": 86}]
        with mock.patch.object(maya, "mem_gb", return_value=(96.0, 80.0)), \
             mock.patch.object(maya, "setup_gpus", return_value=gpu24), \
             mock.patch.object(maya, "choose", side_effect=fake_choose):
            picked = maya.choose_nemochonk_quant(a, {})
        labels = [r[0].split(" (")[0] for r in captured["rows"]]
        self.assertEqual(labels, [
            "NemoChonk Nano 95B-A7B · Maya-XS",
            "NemoChonk Nano 95B-A7B · Maya-S",
            "NemoChonk Nano 95B-A7B · Maya-M",
            "NemoChonk Nano 95B-A7B · Maya-L",
        ])
        self.assertEqual(captured["default"], 3)
        self.assertEqual(captured["rows"][3][1], "recommended")
        self.assertEqual(picked, "maya-xs")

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

        # 3b) --yes on tight 8 GB GPU + 24 GB vs 32 GB RAM (distinguish empty-fit fallback from verified fit)
        gpu8 = [{"index": 0, "name": "RTX 4060", "vram_gb": 8.0, "arch": 89}]
        xs_gib = maya.nemochonk_entry("maya-xs")["memory_gb"]
        pool_8_24, _ = maya.fit_memory(gpu8, 24.0)
        pool_8_32, _ = maya.fit_memory(gpu8, 32.0)
        self.assertLess(pool_8_24, xs_gib)       # 8+24 (26.0 GiB pool) is smaller than 26.49 GiB: smallest-tier fallback
        self.assertGreaterEqual(pool_8_32, xs_gib)  # 8+32 (34.0 GiB pool) is a verified in-memory fit
        for ram_gb in (24.0, 32.0):
            with mock.patch.object(maya, "mem_gb", return_value=(ram_gb, ram_gb - 4.0)), \
                 mock.patch.object(maya, "setup_gpus", return_value=gpu8), \
                 mock.patch.object(maya, "choose", side_effect=fake_choose):
                self.assertEqual(maya.choose_nemochonk_quant(a_yes, {}), "maya-xs", ram_gb)
                self.assertEqual(captured["default"], 0)
                self.assertEqual(captured["rows"][0][1], "recommended")

        # 3c) Unified-memory APU boundary: 32 GB APU (26 GiB after 6 GiB headroom) falls back; 48 GB fits in memory
        apu = [{"index": 0, "name": "Radeon 8065S", "vram_gb": 16.0, "vendor": "amd", "unified_memory": True}]
        with mock.patch.object(maya, "apu_kind", return_value="linux"):
            pool_apu_32, _ = maya.fit_memory(apu, 32.0)
            pool_apu_48, _ = maya.fit_memory(apu, 48.0)
        self.assertLess(pool_apu_32, xs_gib)
        self.assertGreaterEqual(pool_apu_48, xs_gib)

        # 4) Previously installed quant is kept as default on re-setup
        prev_m = {"installer": {"family": "nemochonk", "nemochonk_quant": "maya-m"}}
        with mock.patch.object(maya, "mem_gb", return_value=(96.0, 80.0)), \
             mock.patch.object(maya, "setup_gpus", return_value=gpu24), \
             mock.patch.object(maya, "choose", side_effect=fake_choose):
            self.assertEqual(maya.choose_nemochonk_quant(a_yes, prev_m), "maya-m")

        # 5) Explicit --nemochonk-quant skips the prompt
        for exp_q in ("maya-xs", "maya-s"):
            a_exp = SimpleNamespace(nemochonk_quant=exp_q, model_dir=None, backend="cuda", yes=False, check=False)
            with mock.patch.object(maya, "choose") as m_choose:
                self.assertEqual(maya.choose_nemochonk_quant(a_exp, {}), exp_q)
            m_choose.assert_not_called()

        # 6) Local --model-dir infers Maya-XS / Maya-M from GGUF filename without prompting
        for fnames, expect_q in (
            (("NemoChonk-Nano-95B-A7B-Preview-Maya-M-IQ3_S-00001-of-00002.gguf",
              "NemoChonk-Nano-95B-A7B-Preview-Maya-M-IQ3_S-00002-of-00002.gguf"), "maya-m"),
            (("NemoChonk-Nano-95B-A7B-Preview-Maya-XS-IQ2_XXS.gguf",), "maya-xs"),
        ):
            with tempfile.TemporaryDirectory() as td:
                for fname in fnames:
                    (Path(td) / fname).write_bytes(b"GGUF")
                a_dir = SimpleNamespace(nemochonk_quant=None, model_dir=td, backend="cuda", yes=False, check=False)
                with mock.patch.object(maya, "choose") as m_choose:
                    self.assertEqual(maya.choose_nemochonk_quant(a_dir, {}), expect_q)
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

        # import_catalog includes Maya-XS, Maya-S, Maya-M, Maya-L and vision
        with tempfile.TemporaryDirectory() as td:
            rels = {row["rel"] for row in maya.import_catalog(Path(td))}
        self.assertIn(f"{maya.NEMOCHONK}/Maya-XS/NemoChonk-Nano-95B-A7B-Preview-Maya-XS-IQ2_XXS.gguf", rels)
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

    def test_nemochonk_local_discovery_and_wsl_copy_tier_isolation(self):
        """Explicit tier discovery excludes other tiers, preserves unambiguous custom files, returns None when
        only another tier is present, and WSL copy copies only the selected tier's shards plus projector."""
        # 1) Mixed-root directory containing Maya-L (2 shards), Maya-S, Maya-XS, and mmproj
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            l1 = root / "NemoChonk-Nano-95B-A7B-Preview-Maya-L-MXFP4-00001-of-00002.gguf"
            l2 = root / "NemoChonk-Nano-95B-A7B-Preview-Maya-L-MXFP4-00002-of-00002.gguf"
            s1 = root / "NemoChonk-Nano-95B-A7B-Preview-Maya-S-IQ2_M.gguf"
            xs = root / "NemoChonk-Nano-95B-A7B-Preview-Maya-XS-IQ2_XXS.gguf"
            mm = root / "mmproj-NemoChonk-Nano-95B-A7B-Preview-BF16.gguf"
            for p in (l1, l2, s1, xs, mm):
                p.write_bytes(b"GGUF")
            self.assertEqual(maya.nemochonk_find_gguf_and_mmproj(root, "maya-xs"), (xs, mm))
            self.assertEqual(maya.nemochonk_find_gguf_and_mmproj(root, "maya-s"), (s1, mm))
            self.assertEqual(maya.nemochonk_find_gguf_and_mmproj(root, "maya-l"), (l1, mm))
            # Missing tier (maya-m) returns None instead of cross-tier misbinding
            self.assertEqual(maya.nemochonk_find_gguf_and_mmproj(root, "maya-m"), (None, mm))

        # 2) Sibling directories (Maya-L + Maya-XS) with a root Maya-S file
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "Maya-L").mkdir()
            (root / "Maya-XS").mkdir()
            (root / "vision").mkdir()
            l1 = root / "Maya-L" / "NemoChonk-Nano-95B-A7B-Preview-Maya-L-MXFP4-00001-of-00002.gguf"
            l2 = root / "Maya-L" / "NemoChonk-Nano-95B-A7B-Preview-Maya-L-MXFP4-00002-of-00002.gguf"
            xs = root / "Maya-XS" / "NemoChonk-Nano-95B-A7B-Preview-Maya-XS-IQ2_XXS.gguf"
            s_root = root / "NemoChonk-Nano-95B-A7B-Preview-Maya-S-IQ2_M.gguf"
            mm = root / "vision" / "mmproj-NemoChonk-Nano-95B-A7B-Preview-BF16.gguf"
            for p in (l1, l2, xs, s_root, mm):
                p.write_bytes(b"GGUF")
            # Root Maya-S must not win over nested Maya-XS when maya-xs is requested
            self.assertEqual(maya.nemochonk_find_gguf_and_mmproj(root, "maya-xs"), (xs, mm))
            self.assertEqual(maya.nemochonk_find_gguf_and_mmproj(root, "maya-l"), (l1, mm))
            self.assertEqual(maya.nemochonk_find_gguf_and_mmproj(root, "maya-s"), (s_root, mm))
            self.assertEqual(maya.nemochonk_find_gguf_and_mmproj(root, "maya-m"), (None, mm))

        # 3) Missing-tier with only Maya-XS present: requesting maya-s returns None
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "Maya-XS").mkdir()
            (root / "Maya-XS" / "NemoChonk-Nano-95B-A7B-Preview-Maya-XS-IQ2_XXS.gguf").write_bytes(b"GGUF")
            self.assertEqual(maya.nemochonk_find_gguf_and_mmproj(root, "maya-s"), (None, None))

        # 4) Unambiguous custom filename preserved; custom file inside other tier dir excluded
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            custom = root / "my-local-nemochonk.gguf"
            custom.write_bytes(b"GGUF")
            self.assertEqual(maya.nemochonk_find_gguf_and_mmproj(root, "maya-xs"), (custom, None))
            other_dir = root / "Maya-L"
            other_dir.mkdir()
            (other_dir / "weights.gguf").write_bytes(b"GGUF")
            self.assertEqual(maya.nemochonk_find_gguf_and_mmproj(other_dir, "maya-xs"), (None, None))
            # Two ambiguous custom files in root without tier tags return None
            (root / "second-custom.gguf").write_bytes(b"GGUF")
            self.assertEqual(maya.nemochonk_find_gguf_and_mmproj(root, "maya-xs"), (None, None))

        # 5) Setup missing-tier flow falls through to preflight_download for requested tier instead of misbinding
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "Maya-L").mkdir()
            (root / "Maya-L" / "NemoChonk-Nano-95B-A7B-Preview-Maya-L-MXFP4-00001-of-00002.gguf").write_bytes(b"GGUF")
            a = SimpleNamespace(
                nemochonk_quant="maya-xs", model=maya.NEMOCHONK, model_dir=str(root), models_dir=None,
                backend="cuda", yes=True, check=False, kv=None, drafting=None, parallel=None,
                no_vision=True, rebuild=False, context=32768,
            )
            preflight_calls = []

            def fake_preflight(_a, label, shard_dir, files, m, exe=None):
                preflight_calls.append((label, shard_dir, [f.name for f in files]))
                return False

            pc = {"backend": "cuda", "gpus": [{"index": 0, "name": "RTX 4060", "vram_gb": 8.0}]}
            with mock.patch.object(maya, "check_pc", return_value=pc), \
                 mock.patch.object(maya, "nemochonk_wsl_setup", side_effect=lambda _a, mr, d, _k, _i: (mr, d)), \
                 mock.patch.object(maya, "preflight_download", side_effect=fake_preflight), \
                 mock.patch.object(maya, "step", lambda *args: None), \
                 mock.patch.object(maya, "ok", lambda *args: None):
                res = maya.set_up_nemochonk(a, {})
            self.assertIsNone(res)
            self.assertEqual(len(preflight_calls), 1)
            self.assertIn("Maya-XS", preflight_calls[0][0])
            self.assertEqual(preflight_calls[0][2], ["NemoChonk-Nano-95B-A7B-Preview-Maya-XS-IQ2_XXS.gguf"])

        # 6) WSL copy carries preferred key and copies ONLY the selected tier's shard set + projector
        for layout in ("sibling", "mixed_root"):
            with tempfile.TemporaryDirectory() as td:
                base = Path(td)
                win_dir = base / "win_src"
                linux_root = base / "linux_models"
                win_dir.mkdir()
                linux_root.mkdir()
                if layout == "sibling":
                    (win_dir / "Maya-L").mkdir()
                    (win_dir / "Maya-XS").mkdir()
                    (win_dir / "vision").mkdir()
                    l1 = win_dir / "Maya-L" / "NemoChonk-Nano-95B-A7B-Preview-Maya-L-MXFP4-00001-of-00002.gguf"
                    l2 = win_dir / "Maya-L" / "NemoChonk-Nano-95B-A7B-Preview-Maya-L-MXFP4-00002-of-00002.gguf"
                    xs = win_dir / "Maya-XS" / "NemoChonk-Nano-95B-A7B-Preview-Maya-XS-IQ2_XXS.gguf"
                    mm = win_dir / "vision" / "mmproj-NemoChonk-Nano-95B-A7B-Preview-BF16.gguf"
                else:
                    l1 = win_dir / "NemoChonk-Nano-95B-A7B-Preview-Maya-L-MXFP4-00001-of-00002.gguf"
                    l2 = win_dir / "NemoChonk-Nano-95B-A7B-Preview-Maya-L-MXFP4-00002-of-00002.gguf"
                    xs = win_dir / "NemoChonk-Nano-95B-A7B-Preview-Maya-XS-IQ2_XXS.gguf"
                    mm = win_dir / "mmproj-NemoChonk-Nano-95B-A7B-Preview-BF16.gguf"
                for p in (l1, l2, xs, mm):
                    p.write_bytes(b"GGUF")

                for key, expected_names in (
                    ("maya-xs", [xs.name, mm.name]),
                    ("maya-l", [l1.name, l2.name, mm.name]),
                ):
                    dst_root = linux_root / f"dst_{key}"
                    dst_root.mkdir()
                    copied = []

                    def fake_copy(files, dst):
                        dst.mkdir(parents=True, exist_ok=True)
                        label = dst.parent.name if dst.name.startswith(".staging-") else dst.name
                        for f in files:
                            copied.append((label, f.name))
                            (dst / f.name).write_bytes(f.read_bytes())

                    a_wsl = SimpleNamespace(models_dir=str(dst_root), model_dir=str(win_dir), no_vision=False, yes=True)
                    with mock.patch.object(maya.S, "is_wsl", return_value=True), \
                         mock.patch.object(maya.S, "wsl_windows_drive", side_effect=lambda p: str(p).startswith(str(win_dir))), \
                         mock.patch.object(maya.S, "wsl_host_ram_gb", return_value=0), \
                         mock.patch.object(maya, "_nemochonk_wsl_free_gb", return_value=200.0), \
                         mock.patch.object(maya, "choose", return_value=0), \
                         mock.patch.object(maya, "wsl_copy_files", side_effect=fake_copy), \
                         mock.patch.object(maya, "file_incomplete", return_value=None), \
                         mock.patch.object(maya, "sha256_checked", return_value=True), \
                         mock.patch.object(maya, "ok", lambda *args: None), \
                         mock.patch.object(maya, "warn", lambda *args: None):
                        _mr, out_d = maya.nemochonk_wsl_setup(a_wsl, dst_root, win_dir, key, {})
                    tier_dir = maya._NEMOCHONK_TIER_DIRS[key]
                    expected_pairs = [(tier_dir, n) for n in expected_names[:-1]] + [("vision", mm.name)]
                    self.assertEqual(copied, expected_pairs, (layout, key))
                    saved_gguf, saved_mm = maya.nemochonk_find_gguf_and_mmproj(out_d, key)
                    self.assertIsNotNone(saved_gguf)
                    self.assertEqual(saved_gguf.name, expected_names[0], (layout, key))
                    self.assertEqual(saved_gguf.parent.name, tier_dir, (layout, key))
                    self.assertEqual(saved_mm, out_d / "vision" / mm.name)
                    self.assertEqual(maya._nemochonk_tier_in_name(saved_gguf.name), key)

        # 7) Sequential WSL setups with identical basenames share one --models-dir without overwriting each other
        #    (includes distinct equal-length payloads)
        for s_payload in (b"S-DATA!", b"S-LONGER-DATA"):
            with tempfile.TemporaryDirectory() as td:
                base = Path(td)
                win_dir = base / "win_src"
                linux_root = base / "shared_linux"
                (win_dir / "Maya-XS").mkdir(parents=True)
                (win_dir / "Maya-S").mkdir(parents=True)
                (win_dir / "vision").mkdir(parents=True)
                (win_dir / "Maya-XS" / "weights.gguf").write_bytes(b"XS-DATA")
                (win_dir / "Maya-S" / "weights.gguf").write_bytes(s_payload)
                (win_dir / "vision" / "mmproj-NemoChonk-Nano-95B-A7B-Preview-BF16.gguf").write_bytes(b"MMPROJ")
                linux_root.mkdir()
                saved_paths = {}
                for key, no_vision in (("maya-xs", False), ("maya-s", True)):
                    a_seq = SimpleNamespace(models_dir=str(linux_root), model_dir=str(win_dir), no_vision=no_vision, yes=True)
                    def copy_seq(files, dst):
                        dst.mkdir(parents=True, exist_ok=True)
                        for f in files:
                            (dst / f.name).write_bytes(f.read_bytes())
                    with mock.patch.object(maya.S, "is_wsl", return_value=True), \
                         mock.patch.object(maya.S, "wsl_windows_drive", side_effect=lambda p: str(p).startswith(str(win_dir))), \
                         mock.patch.object(maya.S, "wsl_host_ram_gb", return_value=0), \
                         mock.patch.object(maya, "_nemochonk_wsl_free_gb", return_value=200.0), \
                         mock.patch.object(maya, "choose", return_value=0), \
                         mock.patch.object(maya, "wsl_copy_files", side_effect=copy_seq), \
                         mock.patch.object(maya, "file_incomplete", return_value=None), \
                         mock.patch.object(maya, "sha256_checked", return_value=True), \
                         mock.patch.object(maya, "ok", lambda *args: None), \
                         mock.patch.object(maya, "warn", lambda *args: None):
                        _mr, out_d = maya.nemochonk_wsl_setup(a_seq, linux_root, win_dir, key, {})
                    saved_paths[key] = Path(a_seq._nc_wsl_gguf)
                self.assertNotEqual(saved_paths["maya-xs"], saved_paths["maya-s"])
                self.assertEqual(saved_paths["maya-xs"].read_bytes(), b"XS-DATA")
                self.assertEqual(saved_paths["maya-s"].read_bytes(), s_payload)
                self.assertTrue((linux_root / maya.NEMOCHONK / "vision" / "mmproj-NemoChonk-Nano-95B-A7B-Preview-BF16.gguf").is_file())

        # 7b) Populated Linux Maya-XS dir with official filename: custom Windows weights.gguf MUST be saved in config
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            win_dir = base / "win_custom"
            linux_root = base / "linux_populated"
            linux_xs_dir = linux_root / maya.NEMOCHONK / "Maya-XS"
            linux_xs_dir.mkdir(parents=True)
            official_xs = linux_xs_dir / "NemoChonk-Nano-95B-A7B-Preview-Maya-XS-IQ2_XXS.gguf"
            official_xs.write_bytes(b"OFFICIAL-OLD")
            (win_dir / "Maya-XS").mkdir(parents=True)
            win_custom = win_dir / "Maya-XS" / "weights.gguf"
            win_custom.write_bytes(b"CUSTOM-NEW")
            a_pop = SimpleNamespace(
                nemochonk_quant="maya-xs", model=maya.NEMOCHONK, model_dir=str(win_dir), models_dir=str(linux_root),
                backend="cuda", yes=True, check=False, kv=None, drafting=None, parallel=None,
                no_vision=True, rebuild=False, context=32768, mixed_gpus=None,
            )
            fake_exe = base / "maya-nemochonk"
            fake_exe.write_bytes(b"EXE")
            cfg_written = {}
            def copy_pop(files, dst):
                dst.mkdir(parents=True, exist_ok=True)
                for f in files:
                    (dst / f.name).write_bytes(f.read_bytes())
            def fake_write_cfg(_a, _pc, _meta, gguf, *_rest):
                cfg_written["gguf"] = Path(gguf)
                p = base / "maya-nemochonk-maya-xs.json"
                p.write_text(json.dumps({"model": str(gguf)}), encoding="utf-8")
                return p
            pc = {"backend": "cuda", "gpus": [{"index": 0, "name": "RTX 4060", "vram_gb": 8.0}]}
            with mock.patch.object(maya, "check_pc", return_value=pc), \
                 mock.patch.object(maya.S, "is_wsl", return_value=True), \
                 mock.patch.object(maya.S, "wsl_windows_drive", side_effect=lambda p: str(p).startswith(str(win_dir))), \
                 mock.patch.object(maya.S, "wsl_host_ram_gb", return_value=0), \
                 mock.patch.object(maya, "_nemochonk_wsl_free_gb", return_value=200.0), \
                 mock.patch.object(maya, "choose", return_value=0), \
                 mock.patch.object(maya, "wsl_copy_files", side_effect=copy_pop), \
                 mock.patch.object(maya, "check_build_disk_space", lambda *args: None), \
                 mock.patch.object(maya, "tools_step", return_value=base), \
                 mock.patch.object(maya, "build_step", return_value={}), \
                 mock.patch.object(maya, "NEMOCHONK_EXE", fake_exe), \
                 mock.patch.object(maya, "nemochonk_tokenizer_step", return_value=base), \
                 mock.patch.object(maya, "write_config_nemochonk", side_effect=fake_write_cfg), \
                 mock.patch.object(maya, "ablate_step", lambda *args: None), \
                 mock.patch.object(maya, "step", lambda *args: None), \
                 mock.patch.object(maya, "ok", lambda *args: None), \
                 mock.patch.object(maya, "warn", lambda *args: None):
                cfg_path = maya.set_up_nemochonk(a_pop, {})
            self.assertEqual(cfg_written["gguf"], linux_xs_dir / "weights.gguf")
            self.assertEqual(json.loads(cfg_path.read_text(encoding="utf-8"))["model"], str(linux_xs_dir / "weights.gguf"))
            self.assertEqual(cfg_written["gguf"].read_bytes(), b"CUSTOM-NEW")
            self.assertEqual(official_xs.read_bytes(), b"OFFICIAL-OLD")

        # 7c) Partial old custom split set on Linux (part 1 same length, different bytes): atomic copy replaces BOTH parts
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            win_dir = base / "win_m"
            linux_root = base / "linux_m"
            dst_m = linux_root / maya.NEMOCHONK / "Maya-M"
            dst_m.mkdir(parents=True)
            (win_dir / "Maya-M").mkdir(parents=True)
            p1_name = "custom-M-00001-of-00002.gguf"
            p2_name = "custom-M-00002-of-00002.gguf"
            (dst_m / p1_name).write_bytes(b"OLD1")
            (win_dir / "Maya-M" / p1_name).write_bytes(b"NEW1")
            (win_dir / "Maya-M" / p2_name).write_bytes(b"NEW2")
            copied_m = []
            def copy_m(files, dst):
                dst.mkdir(parents=True, exist_ok=True)
                for f in files:
                    copied_m.append(f.name)
                    (dst / f.name).write_bytes(f.read_bytes())
            a_m = SimpleNamespace(models_dir=str(linux_root), model_dir=str(win_dir), no_vision=True, yes=True)
            with mock.patch.object(maya.S, "is_wsl", return_value=True), \
                 mock.patch.object(maya.S, "wsl_windows_drive", side_effect=lambda p: str(p).startswith(str(win_dir))), \
                 mock.patch.object(maya.S, "wsl_host_ram_gb", return_value=0), \
                 mock.patch.object(maya, "_nemochonk_wsl_free_gb", return_value=200.0), \
                 mock.patch.object(maya, "choose", return_value=0), \
                 mock.patch.object(maya, "wsl_copy_files", side_effect=copy_m), \
                 mock.patch.object(maya, "ok", lambda *args: None), \
                 mock.patch.object(maya, "warn", lambda *args: None):
                maya.nemochonk_wsl_setup(a_m, linux_root, win_dir, "maya-m", {})
            self.assertEqual(sorted(copied_m), [p1_name, p2_name])
            self.assertEqual((dst_m / p1_name).read_bytes(), b"OLD1")
            new_p1 = Path(a_m._nc_wsl_gguf)
            self.assertTrue(new_p1.parent.name.startswith("wsl-"))
            self.assertEqual(new_p1.read_bytes(), b"NEW1")
            self.assertEqual((new_p1.parent / p2_name).read_bytes(), b"NEW2")
            self.assertEqual(list(dst_m.glob(".staging-*")), [])

        # 8) Positive ambiguity, incomplete shards, truncated official part 2, --no-vision WSL, and valid vision preserved
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "Maya-XS").mkdir()
            (root / "Maya-XS" / "a.gguf").write_bytes(b"A")
            (root / "Maya-XS" / "b.gguf").write_bytes(b"B")
            self.assertEqual(maya.nemochonk_find_gguf_and_mmproj(root, "maya-xs"), (None, None))
            # Adding official filename disambiguates positive match
            official_xs = root / "Maya-XS" / "NemoChonk-Nano-95B-A7B-Preview-Maya-XS-IQ2_XXS.gguf"
            official_xs.write_bytes(b"XS")
            self.assertEqual(maya.nemochonk_find_gguf_and_mmproj(root, "maya-xs"), (official_xs, None))
            # Foreign tier custom projector is ignored when key is explicit
            (root / "Maya-L").mkdir()
            (root / "Maya-L" / "custom-mmproj.gguf").write_bytes(b"MM")
            self.assertEqual(maya.nemochonk_find_gguf_and_mmproj(root, "maya-xs"), (official_xs, None))
            # Incomplete split shard set (00001-of-00002 alone) returns None
            l_part1 = root / "Maya-L" / "NemoChonk-Nano-95B-A7B-Preview-Maya-L-MXFP4-00001-of-00002.gguf"
            l_part1.write_bytes(b"P1")
            self.assertEqual(maya.nemochonk_find_gguf_and_mmproj(root, "maya-l")[0], None)
            self.assertFalse(maya._nemochonk_shards_complete(l_part1))
            l_part2 = root / "Maya-L" / "NemoChonk-Nano-95B-A7B-Preview-Maya-L-MXFP4-00002-of-00002.gguf"
            l_part2.write_bytes(b"P2")
            self.assertTrue(maya._nemochonk_shards_complete(l_part1))
            # Truncated official part 2 fails _nemochonk_official_shards_ready
            self.assertFalse(maya._nemochonk_official_shards_ready(l_part1, "maya-l"))
            self.assertEqual(maya.nemochonk_find_gguf_and_mmproj(root, "maya-l")[0], l_part1)

        # 8b) Lone official Maya-M shard 1 hints 'maya-m' (not 'maya-l') in both setup and --check
        with tempfile.TemporaryDirectory() as td:
            m_dir = Path(td)
            (m_dir / "NemoChonk-Nano-95B-A7B-Preview-Maya-M-IQ3_S-00001-of-00002.gguf").write_bytes(b"M1")
            a_m_only = SimpleNamespace(nemochonk_quant=None, model_dir=str(m_dir), backend="intel", yes=True, check=False)
            self.assertEqual(maya.choose_nemochonk_quant(a_m_only, {}), "maya-m")
            said_m = []
            with mock.patch.object(sys, "argv", ["maya.py", "--check", "--backend", "intel", "--model", "nemochonk", "--model-dir", str(m_dir)]), \
                 mock.patch.dict("os.environ", {"MAYA_SH": "1"}), \
                 mock.patch.object(maya, "configs", return_value=[]), \
                 mock.patch.object(maya, "check_pc", return_value={"backend": "intel", "gpus": [{"index": 0, "vram_gb": 12.0}]}), \
                 mock.patch.object(maya, "say", side_effect=lambda *args: said_m.append(" ".join(str(x) for x in args))):
                self.assertEqual(maya.main(), 0)
            self.assertIn("--model nemochonk-maya-m", "\n".join(said_m))

        # 9) Verified official Linux projector is preserved when Windows source holds a shorter truncated copy
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            win_dir = base / "win_src"
            linux_root = base / "linux_vis"
            mm_name = "mmproj-NemoChonk-Nano-95B-A7B-Preview-BF16.gguf"
            (win_dir / "Maya-XS").mkdir(parents=True)
            (win_dir / "vision").mkdir(parents=True)
            (win_dir / "Maya-XS" / "weights.gguf").write_bytes(b"XS")
            (win_dir / "vision" / mm_name).write_bytes(b"SHORT")
            dst_vis = linux_root / maya.NEMOCHONK / "vision" / mm_name
            dst_vis.parent.mkdir(parents=True)
            dst_vis.write_bytes(b"VERIFIED-FULL")
            copied_vis = []
            def copy_vis(files, dst):
                dst.mkdir(parents=True, exist_ok=True)
                label = dst.parent.name if dst.name.startswith(".staging-") else dst.name
                for f in files:
                    copied_vis.append((label, f.name))
                    (dst / f.name).write_bytes(f.read_bytes())
            def fake_incomplete(_m, p):
                return None if Path(p) == dst_vis else "5 of 3339266208 bytes"
            a_vis = SimpleNamespace(models_dir=str(linux_root), model_dir=str(win_dir), no_vision=False, yes=True)
            with mock.patch.object(maya.S, "is_wsl", return_value=True), \
                 mock.patch.object(maya.S, "wsl_windows_drive", side_effect=lambda p: str(p).startswith(str(win_dir))), \
                 mock.patch.object(maya.S, "wsl_host_ram_gb", return_value=0), \
                 mock.patch.object(maya, "_nemochonk_wsl_free_gb", return_value=200.0), \
                 mock.patch.object(maya, "choose", return_value=0), \
                 mock.patch.object(maya, "wsl_copy_files", side_effect=copy_vis), \
                 mock.patch.object(maya, "file_incomplete", side_effect=fake_incomplete), \
                 mock.patch.object(maya, "sha256_checked", return_value=True), \
                 mock.patch.object(maya, "ok", lambda *args: None), \
                 mock.patch.object(maya, "warn", lambda *args: None):
                maya.nemochonk_wsl_setup(a_vis, linux_root, win_dir, "maya-xs", {})
            self.assertEqual(copied_vis, [("Maya-XS", "weights.gguf")])
            self.assertEqual(dst_vis.read_bytes(), b"VERIFIED-FULL")

        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            win_dir = base / "win_src"
            linux_root = base / "linux_novis"
            (win_dir / "Maya-XS").mkdir(parents=True)
            (win_dir / "vision").mkdir(parents=True)
            (win_dir / "Maya-XS" / "NemoChonk-Nano-95B-A7B-Preview-Maya-XS-IQ2_XXS.gguf").write_bytes(b"XS")
            (win_dir / "vision" / "mmproj-NemoChonk-Nano-95B-A7B-Preview-BF16.gguf").write_bytes(b"MM")
            linux_root.mkdir()
            copied_novis = []
            def copy_novis(files, dst):
                dst.mkdir(parents=True, exist_ok=True)
                label = dst.parent.name if dst.name.startswith(".staging-") else dst.name
                for f in files:
                    copied_novis.append((label, f.name))
                    (dst / f.name).write_bytes(f.read_bytes())
            a_nv = SimpleNamespace(models_dir=str(linux_root), model_dir=str(win_dir), no_vision=True, yes=True)
            with mock.patch.object(maya.S, "is_wsl", return_value=True), \
                 mock.patch.object(maya.S, "wsl_windows_drive", side_effect=lambda p: str(p).startswith(str(win_dir))), \
                 mock.patch.object(maya.S, "wsl_host_ram_gb", return_value=0), \
                 mock.patch.object(maya, "_nemochonk_wsl_free_gb", return_value=200.0), \
                 mock.patch.object(maya, "choose", return_value=0), \
                 mock.patch.object(maya, "wsl_copy_files", side_effect=copy_novis), \
                 mock.patch.object(maya, "file_incomplete", return_value=None), \
                 mock.patch.object(maya, "sha256_checked", return_value=True), \
                 mock.patch.object(maya, "ok", lambda *args: None), \
                 mock.patch.object(maya, "warn", lambda *args: None):
                maya.nemochonk_wsl_setup(a_nv, linux_root, win_dir, "maya-xs", {})
            self.assertEqual(copied_novis, [("Maya-XS", "NemoChonk-Nano-95B-A7B-Preview-Maya-XS-IQ2_XXS.gguf")])

    def test_nemochonk_launcher_entrypoint_quant_flag_intel_and_check(self):
        """Standalone --nemochonk-quant resolves early into NemoChonk before existing-install auto-start,
        Intel model picker, and --check, while preserving conflict checks and accurate Intel --check output."""
        # 1) model_option resolves standalone --nemochonk-quant and rejects cross-family conflicts
        a_only = SimpleNamespace(model=None, nemochonk_quant="maya-xs", ds4_quant=None, mm3_quant=None,
                                 qwen4moe_quant=None, qwen_quant=None, hy4_quant=None, ling_quant=None, ik2_quant=None)
        self.assertIsNone(maya.model_option(a_only))
        self.assertEqual(a_only.model, maya.NEMOCHONK)
        self.assertEqual(a_only.nemochonk_quant, "maya-xs")

        a_cross = SimpleNamespace(model="glm-maya-s", nemochonk_quant="maya-xs", ds4_quant=None, mm3_quant=None,
                                  qwen4moe_quant=None, qwen_quant=None, hy4_quant=None, ling_quant=None, ik2_quant=None)
        err = maya.model_option(a_cross)
        self.assertIsNotNone(err)
        self.assertIn("--nemochonk-quant", err)

        a_flag_conflict = SimpleNamespace(model=None, nemochonk_quant="maya-xs", ds4_quant=None, mm3_quant=None,
                                          qwen4moe_quant=None, qwen_quant=None, hy4_quant="maya-s", ling_quant=None, ik2_quant=None)
        err2 = maya.model_option(a_flag_conflict)
        self.assertIsNotNone(err2)
        self.assertIn("--hy4-quant", err2)

        a_named_conflict = SimpleNamespace(model="nemochonk-maya-xs", nemochonk_quant=None, ds4_quant=None, mm3_quant=None,
                                           qwen4moe_quant=None, qwen_quant=None, hy4_quant="41-maya-xs", ling_quant=None, ik2_quant=None)
        err3 = maya.model_option(a_named_conflict)
        self.assertIsNotNone(err3)
        self.assertIn("--hy4-quant", err3)

        # 2) Prior installation + --nemochonk-quant maya-xs enters setup instead of auto-starting prior config
        #    (tested WITHOUT --no-start to exercise the real auto-start predicate)
        with tempfile.TemporaryDirectory() as td:
            prior_cfg = Path(td) / "maya-glm-maya-s.json"
            prior_cfg.write_text(json.dumps({"backend": "cuda", "installer": {"family": "glm"}}), encoding="utf-8")
            setup_seen = []

            def fake_setup(a, _prev):
                setup_seen.append((a.model, a.nemochonk_quant))
                return None

            with mock.patch.object(sys, "argv", ["maya.py", "--nemochonk-quant", "maya-xs"]), \
                 mock.patch.dict("os.environ", {"MAYA_SH": "1"}), \
                 mock.patch.object(maya, "configs", return_value=[prior_cfg]), \
                 mock.patch.object(maya, "say", lambda *args: None), \
                 mock.patch.object(maya, "setup_screen", return_value=False), \
                 mock.patch.object(maya, "start", side_effect=AssertionError("must not auto-start prior install")), \
                 mock.patch.object(maya, "set_up", side_effect=fake_setup):
                rc = maya.main()
            self.assertEqual(rc, 0)
            self.assertEqual(setup_seen, [(maya.NEMOCHONK, "maya-xs")])

        # 3) Fresh Intel setup with --nemochonk-quant maya-xs skips choose_intel_model and runs set_up_nemochonk
        a_intel = SimpleNamespace(
            model=None, nemochonk_quant="maya-xs", ds4_quant=None, mm3_quant=None, qwen4moe_quant=None,
            qwen_quant=None, hy4_quant=None, ling_quant=None, ik2_quant=None, backend="intel", model_dir=None, gguf_dir=None,
            draft=None, parallel=None, drafting=None, yes=True,
        )
        self.assertIsNone(maya.model_option(a_intel))
        nc_calls = []
        with mock.patch.object(maya, "choose_intel_model", side_effect=AssertionError("must not enter Intel picker")), \
             mock.patch.object(maya, "configs", return_value=[]), \
             mock.patch.object(maya, "set_up_nemochonk", side_effect=lambda a, _p: nc_calls.append(a.nemochonk_quant) or Path("/tmp/ok.json")):
            maya._set_up(a_intel, {})
        self.assertEqual(nc_calls, ["maya-xs"])

        # 3b) setup_gpus queries Arc cards on --backend intel so implicit tier matches --check
        arc = {"index": 0, "name": "Arc B580", "vram_gb": 12.0, "discrete": True}
        a_arc = SimpleNamespace(backend="intel", gpu=None, gpus=None)
        with mock.patch.object(maya.S, "intel_gpus", return_value=[arc]), \
             mock.patch.object(maya.S, "intel_verdict", return_value=([arc], "")), \
             mock.patch.object(maya.S, "gpus", side_effect=AssertionError("must not query NVIDIA on intel")):
            gpus = maya.setup_gpus(a_arc)
        self.assertEqual(gpus, [arc])
        sizes = {k: maya.nemochonk_entry(k)["memory_gb"] for k in maya.NEMOCHONK_QUANTS if maya.nemochonk_published(k)}
        self.assertEqual(maya.fit_recommendation(sizes, gpus, 32.0), "maya-s")

        # 4) --check with --model nemochonk-maya-xs --model-dir classifies as nemochonk (not deepseek),
        #    suggests nemochonk-maya-xs, preserves --model-dir, and prints --parallel copy
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            (d / "NemoChonk-Nano-95B-A7B-Preview-Maya-XS-IQ2_XXS.gguf").write_bytes(b"GGUF")
            for argv in (
                ["maya.py", "--check", "--backend", "intel", "--model", "nemochonk-maya-xs", "--model-dir", str(d)],
                ["maya.py", "--check", "--backend", "intel", "--nemochonk-quant", "maya-xs", "--model-dir", str(d)],
            ):
                check_families = []
                said = []
                with mock.patch.object(sys, "argv", argv), \
                     mock.patch.dict("os.environ", {"MAYA_SH": "1"}), \
                     mock.patch.object(maya, "configs", return_value=[]), \
                     mock.patch.object(maya, "check_pc", side_effect=lambda _a, fam, **kw: (check_families.append(fam), {"backend": "intel", "gpus": [{"index": 0, "vram_gb": 12.0}]})[1]), \
                     mock.patch.object(maya, "say", side_effect=lambda *args: said.append(" ".join(str(x) for x in args))):
                    rc = maya.main()
                self.assertEqual(rc, 0, argv)
                self.assertEqual(check_families, ["nemochonk"], argv)
                joined = "\n".join(said)
                self.assertIn("--model nemochonk-maya-xs", joined, argv)
                self.assertIn("--model-dir", joined, argv)
                self.assertNotIn("--model nemochonk-maya-l", joined, argv)

        # 4b) check_pc on Intel NemoChonk uses --parallel copy instead of "one conversation at a time"
        intel_what = []
        a_chk = SimpleNamespace(backend="intel")
        with mock.patch.object(maya, "check_intel_pc", side_effect=lambda _a, glm=False, what="", family="": intel_what.append((glm, what, family)) or {"backend": "intel"}):
            maya.check_pc(a_chk, "nemochonk")
        self.assertEqual(len(intel_what), 1)
        self.assertIn("--parallel", intel_what[0][1])
        self.assertNotIn("one conversation at a time", intel_what[0][1].lower())

    def test_nemochonk_parallel_copy_dashboard_and_intel_picker(self):
        """Dashboard model catalogue and Intel picker align NemoChonk copy with --parallel support."""
        from serve import model_pull as MP
        with tempfile.TemporaryDirectory() as td:
            rows = MP.catalog(Path(td), glm_sizes={}, cfg={"backend": "cuda"}, ccs=[89], other_sizes={}, fitq_runs=(False, ""))
        nc_rows = [r for r in rows if r["family"] == "nemochonk"]
        self.assertTrue(nc_rows)
        for r in nc_rows:
            self.assertNotIn("one answer at a time", r["note"].lower())
            self.assertIn("--parallel", r["note"])

        captured_rows = []

        def fake_choose(_q, _intro, opts, default, _yes):
            captured_rows.extend(opts)
            return default

        a = SimpleNamespace(yes=True)
        with mock.patch.object(maya, "choose", side_effect=fake_choose), \
             mock.patch.object(maya.Q4S, "load_manifest", return_value={}):
            maya.choose_intel_model(a, {})
        nc_opts = [r for r in captured_rows if r[0] == maya.NEMOCHONK_SHOWN]
        self.assertEqual(len(nc_opts), 1)
        self.assertNotIn("one conversation at a time", nc_opts[0][2].lower())
        self.assertIn("--parallel", nc_opts[0][2])

    def test_v1246_round5_wsl_staging_full_compare_and_local_preservation(self):
        """R4 #1 & #11: atomic WSL generation staging, full >16 MiB byte comparison, and non-destructive digest checks."""
        from contextlib import ExitStack
        import os

        # 1a) Interrupted second part leaves existing A1/A2 and saved config args completely untouched
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            root = base / "root"
            root.mkdir()
            win_dir = base / "win_m"
            linux_root = base / "linux_m"
            tier_dir = linux_root / maya.NEMOCHONK / "Maya-M"
            tier_dir.mkdir(parents=True)
            (win_dir / "Maya-M").mkdir(parents=True)
            p1_name = "custom-M-00001-of-00002.gguf"
            p2_name = "custom-M-00002-of-00002.gguf"
            (tier_dir / p1_name).write_bytes(b"A1-OLD")
            (tier_dir / p2_name).write_bytes(b"A2-OLD")
            (win_dir / "Maya-M" / p1_name).write_bytes(b"B1-NEW")
            (win_dir / "Maya-M" / p2_name).write_bytes(b"B2-NEW")
            fake_exe = base / "maya-nemochonk"
            fake_exe.write_bytes(b"EXE")
            pc = {"backend": "cuda", "gpus": [{"index": 0, "name": "RTX 4090", "vram_gb": 24.0}]}
            with mock.patch.object(maya, "ROOT", root), \
                 mock.patch.object(maya, "NEMOCHONK_EXE", fake_exe), \
                 mock.patch.object(maya, "nemochonk_engine_flags", return_value={"--mmproj"}), \
                 mock.patch.object(maya, "write_run_script", return_value=root / "run.sh"), \
                 mock.patch.object(maya, "step", lambda *args: None), \
                 mock.patch.object(maya, "ok", lambda *args: None):
                cfg_path = maya.write_config_nemochonk(
                    SimpleNamespace(no_vision=True, yes=True, kv=None, parallel=None, vram_reserve_mib=None,
                                    port=8080, env=None, host=None, api_key=None, mixed_gpus=None),
                    pc, {}, tier_dir / p1_name, base, 32768, "auto", "off", linux_root, linux_root / maya.NEMOCHONK,
                    None, {}, "maya-m",
                )
            saved_before = json.loads(cfg_path.read_text(encoding="utf-8"))
            self.assertEqual(saved_before["args"][saved_before["args"].index("--model") + 1], str(tier_dir / p1_name))

            def fail_on_part2(files, dst):
                dst.mkdir(parents=True, exist_ok=True)
                (dst / files[0].name).write_bytes(files[0].read_bytes())
                maya.fail("simulated read error on part 2")

            a_fail = SimpleNamespace(
                nemochonk_quant="maya-m", model=maya.NEMOCHONK, model_dir=str(win_dir), models_dir=str(linux_root),
                backend="cuda", yes=True, check=False, kv=None, drafting=None, parallel=None,
                no_vision=True, rebuild=False, context=32768, mixed_gpus=None,
            )
            with mock.patch.object(maya, "ROOT", root), \
                 mock.patch.object(maya, "check_pc", return_value=pc), \
                 mock.patch.object(maya.S, "is_wsl", return_value=True), \
                 mock.patch.object(maya.S, "wsl_windows_drive", side_effect=lambda p: str(p).startswith(str(win_dir))), \
                 mock.patch.object(maya.S, "wsl_host_ram_gb", return_value=0), \
                 mock.patch.object(maya, "_nemochonk_wsl_free_gb", return_value=200.0), \
                 mock.patch.object(maya, "choose", return_value=0), \
                 mock.patch.object(maya, "wsl_copy_files", side_effect=fail_on_part2), \
                 mock.patch.object(maya, "step", lambda *args: None), \
                 mock.patch.object(maya, "ok", lambda *args: None), \
                 mock.patch.object(maya, "warn", lambda *args: None):
                with self.assertRaises(SystemExit):
                    maya.set_up_nemochonk(a_fail, saved_before)
            self.assertEqual((tier_dir / p1_name).read_bytes(), b"A1-OLD")
            self.assertEqual((tier_dir / p2_name).read_bytes(), b"A2-OLD")
            self.assertEqual(list(tier_dir.glob(".staging-*")), [])
            self.assertEqual(list(tier_dir.glob("wsl-*")), [])
            saved_after_fail = json.loads(cfg_path.read_text(encoding="utf-8"))
            self.assertEqual(saved_after_fail["args"][saved_after_fail["args"].index("--model") + 1], str(tier_dir / p1_name))

            # 1b) Successful replacement writes B1/B2 to a wsl-* generation dir, updates real config args, preserves A1/A2, and reuses cleanly
            def copy_ok(files, dst):
                dst.mkdir(parents=True, exist_ok=True)
                for f in files:
                    (dst / f.name).write_bytes(f.read_bytes())

            a_ok = SimpleNamespace(
                nemochonk_quant="maya-m", model=maya.NEMOCHONK, model_dir=str(win_dir), models_dir=str(linux_root),
                backend="cuda", yes=True, check=False, kv=None, drafting=None, parallel=None,
                no_vision=True, rebuild=False, context=32768, mixed_gpus=None, port=8080, env=None, host=None, api_key=None,
                vram_reserve_mib=None,
            )
            with ExitStack() as st:
                for p in (
                    mock.patch.object(maya, "ROOT", root),
                    mock.patch.object(maya, "check_pc", return_value=pc),
                    mock.patch.object(maya.S, "is_wsl", return_value=True),
                    mock.patch.object(maya.S, "wsl_windows_drive", side_effect=lambda p: str(p).startswith(str(win_dir))),
                    mock.patch.object(maya.S, "wsl_host_ram_gb", return_value=0),
                    mock.patch.object(maya, "_nemochonk_wsl_free_gb", return_value=200.0),
                    mock.patch.object(maya, "choose", return_value=0),
                    mock.patch.object(maya, "wsl_copy_files", side_effect=copy_ok),
                    mock.patch.object(maya, "check_build_disk_space", lambda *args: None),
                    mock.patch.object(maya, "tools_step", return_value=base),
                    mock.patch.object(maya, "build_step", return_value={}),
                    mock.patch.object(maya, "NEMOCHONK_EXE", fake_exe),
                    mock.patch.object(maya, "nemochonk_engine_flags", return_value={"--mmproj"}),
                    mock.patch.object(maya, "nemochonk_tokenizer_step", return_value=base),
                    mock.patch.object(maya, "write_run_script", return_value=root / "run.sh"),
                    mock.patch.object(maya, "ablate_step", lambda *args: None),
                    mock.patch.object(maya, "step", lambda *args: None),
                    mock.patch.object(maya, "ok", lambda *args: None),
                    mock.patch.object(maya, "warn", lambda *args: None),
                ):
                    st.enter_context(p)
                cfg_path2 = maya.set_up_nemochonk(a_ok, saved_before)
            self.assertEqual((tier_dir / p1_name).read_bytes(), b"A1-OLD")
            self.assertEqual((tier_dir / p2_name).read_bytes(), b"A2-OLD")
            gens = list(tier_dir.glob("wsl-*"))
            self.assertEqual(len(gens), 1)
            gen_dir = gens[0]
            self.assertEqual((gen_dir / p1_name).read_bytes(), b"B1-NEW")
            self.assertEqual((gen_dir / p2_name).read_bytes(), b"B2-NEW")
            saved_after_ok = json.loads(cfg_path2.read_text(encoding="utf-8"))
            self.assertEqual(saved_after_ok["args"][saved_after_ok["args"].index("--model") + 1], str(gen_dir / p1_name))

            a_reuse = SimpleNamespace(models_dir=str(linux_root), model_dir=str(win_dir), no_vision=True, yes=True)
            with mock.patch.object(maya.S, "is_wsl", return_value=True), \
                 mock.patch.object(maya.S, "wsl_windows_drive", side_effect=lambda p: str(p).startswith(str(win_dir))), \
                 mock.patch.object(maya.S, "wsl_host_ram_gb", return_value=0), \
                 mock.patch.object(maya, "_nemochonk_wsl_free_gb", return_value=200.0), \
                 mock.patch.object(maya, "choose", return_value=0), \
                 mock.patch.object(maya, "wsl_copy_files", side_effect=AssertionError("must reuse generation dir")), \
                 mock.patch.object(maya, "ok", lambda *args: None), \
                 mock.patch.object(maya, "warn", lambda *args: None):
                maya.nemochonk_wsl_setup(a_reuse, linux_root, win_dir, "maya-m", {})
            self.assertEqual(Path(a_reuse._nc_wsl_gguf), gen_dir / p1_name)

        # 1c) >16 MiB custom file altered outside old 3x64 KiB sample windows is NOT reused
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            win_dir = base / "win_big"
            linux_root = base / "linux_big"
            (win_dir / "Maya-XS").mkdir(parents=True)
            tier_big = linux_root / maya.NEMOCHONK / "Maya-XS"
            tier_big.mkdir(parents=True)
            src_big = win_dir / "Maya-XS" / "custom-big.gguf"
            dst_big = tier_big / "custom-big.gguf"
            payload = bytearray(17 * 1024 * 1024)
            src_big.write_bytes(payload)
            payload[4 * 1024 * 1024] = 0x5A
            dst_big.write_bytes(payload)
            st = src_big.stat()
            os.utime(dst_big, ns=(st.st_atime_ns, st.st_mtime_ns))
            self.assertFalse(maya._nemochonk_file_identical(src_big, dst_big, None))
            copied_big = []
            def copy_big(files, dst):
                dst.mkdir(parents=True, exist_ok=True)
                for f in files:
                    copied_big.append(f.name)
                    (dst / f.name).write_bytes(f.read_bytes())
            a_big = SimpleNamespace(models_dir=str(linux_root), model_dir=str(win_dir), no_vision=True, yes=True)
            with mock.patch.object(maya.S, "is_wsl", return_value=True), \
                 mock.patch.object(maya.S, "wsl_windows_drive", side_effect=lambda p: str(p).startswith(str(win_dir))), \
                 mock.patch.object(maya.S, "wsl_host_ram_gb", return_value=0), \
                 mock.patch.object(maya, "_nemochonk_wsl_free_gb", return_value=200.0), \
                 mock.patch.object(maya, "choose", return_value=0), \
                 mock.patch.object(maya, "wsl_copy_files", side_effect=copy_big), \
                 mock.patch.object(maya, "ok", lambda *args: None), \
                 mock.patch.object(maya, "warn", lambda *args: None):
                maya.nemochonk_wsl_setup(a_big, linux_root, win_dir, "maya-xs", {})
            self.assertEqual(copied_big, ["custom-big.gguf"])
            self.assertEqual(Path(a_big._nc_wsl_gguf).read_bytes()[4 * 1024 * 1024], 0)
            self.assertEqual(dst_big.read_bytes()[4 * 1024 * 1024], 0x5A)

        # 11a) Local official file with matching size and mismatched digest is preserved untouched
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            root = base / "root"
            root.mkdir()
            local_dir = base / "user_local"
            local_dir.mkdir()
            xs_name = "NemoChonk-Nano-95B-A7B-Preview-Maya-XS-IQ2_XXS.gguf"
            xs_path = local_dir / xs_name
            xs_path.write_bytes(b"USER-MODIFIED-WEIGHTS")
            fake_exe = base / "maya-nemochonk"
            fake_exe.write_bytes(b"EXE")
            a_loc = SimpleNamespace(
                nemochonk_quant="maya-xs", model=maya.NEMOCHONK, model_dir=str(local_dir), models_dir=None,
                backend="cuda", yes=True, check=False, kv=None, drafting=None, parallel=None,
                no_vision=True, rebuild=False, context=32768, mixed_gpus=None,
            )
            pc = {"backend": "cuda", "gpus": [{"index": 0, "name": "RTX 4060", "vram_gb": 8.0}]}
            fails = []
            def capture_fail(msg, *_rest):
                fails.append(msg)
                raise SystemExit(1)
            with mock.patch.object(maya, "ROOT", root), \
                 mock.patch.object(maya, "check_pc", return_value=pc), \
                 mock.patch.object(maya.S, "is_wsl", return_value=False), \
                 mock.patch.object(maya, "file_incomplete", return_value=None), \
                 mock.patch.object(maya, "sha256_checked", return_value=False), \
                 mock.patch.object(maya, "check_build_disk_space", lambda *args: None), \
                 mock.patch.object(maya, "tools_step", return_value=base), \
                 mock.patch.object(maya, "build_step", return_value={}), \
                 mock.patch.object(maya, "NEMOCHONK_EXE", fake_exe), \
                 mock.patch.object(maya, "fail", side_effect=capture_fail), \
                 mock.patch.object(maya, "step", lambda *args: None), \
                 mock.patch.object(maya, "ok", lambda *args: None), \
                 mock.patch.object(maya, "warn", lambda *args: None):
                with self.assertRaises(SystemExit):
                    maya.set_up_nemochonk(a_loc, {})
            self.assertTrue(xs_path.is_file())
            self.assertEqual(xs_path.read_bytes(), b"USER-MODIFIED-WEIGHTS")
            self.assertIn(str(xs_path), "\n".join(fails))

        # 11b) Post-offer digest mismatch in Step 5 leaves both pre-existing part 1 and post-offer part 2 untouched
        m_entry = maya.nemochonk_entry("maya-m")
        m_names = list(m_entry["files"].keys())
        for fail_name, expect_part1, expect_part2 in ((m_names[0], True, True), (m_names[1], True, True)):
            with tempfile.TemporaryDirectory() as td:
                base = Path(td)
                root = base / "root"
                root.mkdir()
                flat_dir = base / "flat_m"
                flat_dir.mkdir()
                p1 = flat_dir / m_names[0]
                p2 = flat_dir / m_names[1]
                p1.write_bytes(b"PREEXISTING-P1")
                fake_exe = base / "maya-nemochonk"
                fake_exe.write_bytes(b"EXE")
                def fake_offer(_a, _label, _d, missing, _m):
                    for mp in missing:
                        mp.write_bytes(b"DOWNLOADED-P2")
                    return True
                a_rec = SimpleNamespace(
                    nemochonk_quant="maya-m", model=maya.NEMOCHONK, model_dir=str(flat_dir), models_dir=None,
                    backend="cuda", yes=True, check=False, kv=None, drafting=None, parallel=None,
                    no_vision=True, rebuild=False, context=32768, mixed_gpus=None,
                )
                pc = {"backend": "cuda", "gpus": [{"index": 0, "name": "RTX 4090", "vram_gb": 24.0}]}
                def fake_inc(_m, path):
                    return None if Path(path).name == m_names[0] or Path(path).is_file() else "missing"
                def fake_sha(path, _want, **_kw):
                    return Path(path).name != fail_name
                with mock.patch.object(maya, "ROOT", root), \
                     mock.patch.object(maya, "check_pc", return_value=pc), \
                     mock.patch.object(maya.S, "is_wsl", return_value=False), \
                     mock.patch.object(maya, "preflight_download", return_value=True), \
                     mock.patch.object(maya, "offer_download", side_effect=fake_offer), \
                     mock.patch.object(maya, "file_incomplete", side_effect=fake_inc), \
                     mock.patch.object(maya, "sha256_checked", side_effect=fake_sha), \
                     mock.patch.object(maya, "tools_step", return_value=base), \
                     mock.patch.object(maya, "build_step", return_value={}), \
                     mock.patch.object(maya, "NEMOCHONK_EXE", fake_exe), \
                     mock.patch.object(maya, "fail", side_effect=lambda *_args: (_ for _ in ()).throw(SystemExit(1))), \
                     mock.patch.object(maya, "step", lambda *args: None), \
                     mock.patch.object(maya, "ok", lambda *args: None), \
                     mock.patch.object(maya, "warn", lambda *args: None):
                    with self.assertRaises(SystemExit):
                        maya.set_up_nemochonk(a_rec, {})
                self.assertEqual(p1.is_file(), expect_part1, fail_name)
                self.assertEqual(p2.is_file(), expect_part2, fail_name)
                if expect_part1:
                    self.assertEqual(p1.read_bytes(), b"PREEXISTING-P1")

    def test_v1246_round5_history_recovery_dir_and_official_vision(self):
        """R4 #2, #8 & #9: consistent family history in Intel --check, preserved shard dir, and official WSL vision."""
        from contextlib import ExitStack
        # 2) Mixed Intel saved configs (newer Inkling, older NemoChonk XS) match between --check and setup
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            models_dir = base / "My Models"
            models_dir.mkdir()
            (models_dir / "weights.gguf").write_bytes(b"UNLABELLED")
            cfg_ik2 = base / "maya-ik2.json"
            cfg_nc = base / "maya-nemochonk-maya-xs.json"
            cfg_ik2.write_text(json.dumps({"backend": "intel", "installer": {"family": "ik2"}}), encoding="utf-8")
            cfg_nc.write_text(json.dumps({"backend": "intel", "installer": {"family": "nemochonk", "nemochonk_quant": "maya-xs"}}), encoding="utf-8")
            said = []
            with mock.patch.object(sys, "argv", ["maya.py", "--check", "--backend", "intel", "--model", "nemochonk", "--model-dir", str(models_dir)]), \
                 mock.patch.dict("os.environ", {"MAYA_SH": "1"}), \
                 mock.patch.object(maya, "configs", return_value=[cfg_ik2, cfg_nc]), \
                 mock.patch.object(maya, "check_pc", return_value={"backend": "intel", "gpus": [{"index": 0, "vram_gb": 12.0}]}), \
                 mock.patch.object(maya, "mem_gb", return_value=(32.0, 32.0)), \
                 mock.patch.object(maya, "say", side_effect=lambda *args: said.append(" ".join(str(x) for x in args))):
                rc = maya.main()
            self.assertEqual(rc, 0)
            out = "\n".join(said)
            self.assertIn("--model nemochonk-maya-xs", out)
            self.assertIn("My Models", out)
            self.assertNotIn("--model nemochonk-maya-s", out)
            with mock.patch.object(maya, "configs", return_value=[cfg_ik2, cfg_nc]):
                setup_prev = maya._latest_family_config("nemochonk", "intel", json.loads(cfg_ik2.read_text(encoding="utf-8")))
            a_setup = SimpleNamespace(nemochonk_quant=None, model_dir=str(models_dir), backend="intel", yes=True, check=False)
            self.assertEqual(maya.choose_nemochonk_quant(a_setup, setup_prev), "maya-xs")

        # 8) Official shard recovery preserves flat, nested, and direct-tier parent dirs (no Maya-M/Maya-M) and fetches only part 2
        m_entry = maya.nemochonk_entry("maya-m")
        p1_name, p2_name = list(m_entry["files"].keys())
        for layout in ("flat", "nested", "direct_tier"):
            with tempfile.TemporaryDirectory() as td:
                base = Path(td)
                root = base / "root"
                root.mkdir()
                if layout == "flat":
                    model_dir = base / "D"
                    shard_dir = model_dir
                elif layout == "nested":
                    model_dir = base / "D"
                    shard_dir = model_dir / "Maya-M"
                else:
                    model_dir = base / "D" / "Maya-M"
                    shard_dir = model_dir
                shard_dir.mkdir(parents=True)
                p1 = shard_dir / p1_name
                p2 = shard_dir / p2_name
                p1.write_bytes(b"VALID-P1")
                if layout == "nested":
                    p2.write_bytes(b"SHORT")
                self.assertFalse(maya._nemochonk_official_shards_ready(p1, "maya-m"))
                preflight_calls = []
                offer_calls = []
                def fake_inc(_m, path):
                    p = Path(path)
                    if p == p1:
                        return None
                    return "short" if (layout == "nested" and p == p2) else "missing"
                def fake_preflight(_a, _label, d_arg, files_arg, _m, **_kw):
                    preflight_calls.append((Path(d_arg), [Path(x) for x in files_arg]))
                    return True
                def fake_offer(_a, _label, d_arg, missing_arg, _m):
                    offer_calls.append((Path(d_arg), [Path(x) for x in missing_arg]))
                    for mp in missing_arg:
                        mp.write_bytes(b"FETCHED-P2")
                    return True
                fake_exe = base / "maya-nemochonk"
                fake_exe.write_bytes(b"EXE")
                pc = {"backend": "cuda", "gpus": [{"index": 0, "name": "RTX 4090", "vram_gb": 24.0}]}
                a_lay = SimpleNamespace(
                    nemochonk_quant="maya-m", model=maya.NEMOCHONK, model_dir=str(model_dir), models_dir=None,
                    backend="cuda", yes=True, check=False, kv=None, drafting=None, parallel=None,
                    no_vision=True, rebuild=False, context=32768, mixed_gpus=None, port=8080, env=None, host=None,
                    api_key=None, vram_reserve_mib=None,
                )
                with ExitStack() as st:
                    for p in (
                        mock.patch.object(maya, "ROOT", root),
                        mock.patch.object(maya, "check_pc", return_value=pc),
                        mock.patch.object(maya.S, "is_wsl", return_value=False),
                        mock.patch.object(maya, "file_incomplete", side_effect=fake_inc),
                        mock.patch.object(maya, "preflight_download", side_effect=fake_preflight),
                        mock.patch.object(maya, "offer_download", side_effect=fake_offer),
                        mock.patch.object(maya, "sha256_checked", return_value=True),
                        mock.patch.object(maya, "tools_step", return_value=base),
                        mock.patch.object(maya, "build_step", return_value={}),
                        mock.patch.object(maya, "NEMOCHONK_EXE", fake_exe),
                        mock.patch.object(maya, "nemochonk_engine_flags", return_value={"--mmproj"}),
                        mock.patch.object(maya, "nemochonk_tokenizer_step", return_value=base),
                        mock.patch.object(maya, "write_run_script", return_value=root / "run.sh"),
                        mock.patch.object(maya, "ablate_step", lambda *args: None),
                        mock.patch.object(maya, "step", lambda *args: None),
                        mock.patch.object(maya, "ok", lambda *args: None),
                        mock.patch.object(maya, "warn", lambda *args: None),
                    ):
                        st.enter_context(p)
                    cfg_path = maya.set_up_nemochonk(a_lay, {})
                self.assertEqual(preflight_calls, [(shard_dir, [p1, p2])], layout)
                self.assertEqual(offer_calls, [(shard_dir, [p2])], layout)
                self.assertEqual(p1.read_bytes(), b"VALID-P1", layout)
                self.assertFalse((shard_dir / "Maya-M").exists(), layout)
                saved = json.loads(cfg_path.read_text(encoding="utf-8"))
                self.assertEqual(saved["args"][saved["args"].index("--model") + 1], str(p1))

        # 9b) Competing Maya-XS/custom-mmproj.gguf never overrides the verified official WSL vision projector
        mm_name = "mmproj-NemoChonk-Nano-95B-A7B-Preview-BF16.gguf"
        for win_state in ("truncated", "complete"):
            with tempfile.TemporaryDirectory() as td:
                base = Path(td)
                root = base / "root"
                root.mkdir()
                win_dir = base / "win_src"
                linux_root = base / "linux_vis"
                (win_dir / "Maya-XS").mkdir(parents=True)
                (win_dir / "vision").mkdir(parents=True)
                (win_dir / "Maya-XS" / "weights.gguf").write_bytes(b"XS")
                win_mm = win_dir / "vision" / mm_name
                win_mm.write_bytes(b"SHORT" if win_state == "truncated" else b"FULL-WIN-MM")
                dst_xs = linux_root / maya.NEMOCHONK / "Maya-XS"
                dst_xs.mkdir(parents=True)
                (dst_xs / "custom-mmproj.gguf").write_bytes(b"STALE-CUSTOM-MM")
                dst_vis = linux_root / maya.NEMOCHONK / "vision" / mm_name
                dst_vis.parent.mkdir(parents=True)
                dst_vis.write_bytes(b"VERIFIED-FULL-LINUX")
                copied = []
                def copy_weights(files, dst):
                    dst.mkdir(parents=True, exist_ok=True)
                    for f in files:
                        copied.append(f.name)
                        (dst / f.name).write_bytes(f.read_bytes())
                def fake_inc(_m, p):
                    pp = Path(p)
                    if pp == dst_vis:
                        return None
                    if pp == win_mm:
                        return "5 of 3339266208 bytes" if win_state == "truncated" else None
                    return None
                fake_exe = base / "maya-nemochonk"
                fake_exe.write_bytes(b"EXE")
                pc = {"backend": "cuda", "gpus": [{"index": 0, "name": "RTX 4060", "vram_gb": 8.0}]}
                a_vis = SimpleNamespace(
                    nemochonk_quant="maya-xs", model=maya.NEMOCHONK, model_dir=str(win_dir), models_dir=str(linux_root),
                    backend="cuda", yes=True, check=False, kv=None, drafting=None, parallel=None,
                    no_vision=False, rebuild=False, context=32768, mixed_gpus=None, port=8080, env=None, host=None,
                    api_key=None, vram_reserve_mib=None,
                )
                with ExitStack() as st:
                    for p in (
                        mock.patch.object(maya, "ROOT", root),
                        mock.patch.object(maya, "check_pc", return_value=pc),
                        mock.patch.object(maya.S, "is_wsl", return_value=True),
                        mock.patch.object(maya.S, "wsl_windows_drive", side_effect=lambda p: str(p).startswith(str(win_dir))),
                        mock.patch.object(maya.S, "wsl_host_ram_gb", return_value=0),
                        mock.patch.object(maya, "_nemochonk_wsl_free_gb", return_value=200.0),
                        mock.patch.object(maya, "choose", return_value=0),
                        mock.patch.object(maya, "wsl_copy_files", side_effect=copy_weights),
                        mock.patch.object(maya, "file_incomplete", side_effect=fake_inc),
                        mock.patch.object(maya, "sha256_checked", return_value=True),
                        mock.patch.object(maya, "offer_download", side_effect=AssertionError("must not re-download verified vision")),
                        mock.patch.object(maya, "check_build_disk_space", lambda *args: None),
                        mock.patch.object(maya, "tools_step", return_value=base),
                        mock.patch.object(maya, "build_step", return_value={}),
                        mock.patch.object(maya, "NEMOCHONK_EXE", fake_exe),
                        mock.patch.object(maya, "nemochonk_engine_flags", return_value={"--mmproj"}),
                        mock.patch.object(maya, "nemochonk_tokenizer_step", return_value=base),
                        mock.patch.object(maya, "write_run_script", return_value=root / "run.sh"),
                        mock.patch.object(maya, "ablate_step", lambda *args: None),
                        mock.patch.object(maya, "step", lambda *args: None),
                        mock.patch.object(maya, "ok", lambda *args: None),
                        mock.patch.object(maya, "warn", lambda *args: None),
                    ):
                        st.enter_context(p)
                    cfg_path = maya.set_up_nemochonk(a_vis, {})
                self.assertEqual(copied, ["weights.gguf"], win_state)
                self.assertEqual(dst_vis.read_bytes(), b"VERIFIED-FULL-LINUX", win_state)
                saved = json.loads(cfg_path.read_text(encoding="utf-8"))
                self.assertEqual(saved["args"][saved["args"].index("--mmproj") + 1], str(dst_vis), win_state)

    def test_v1246_round6_real_cache_concurrency_staged_download_and_disk_estimate(self):
        """R5 #1, #11 & #8: real sha256_checked first copy, rollback, concurrent publishers, dangling symlink,
        saved generation recovery, non-destructive offer_download/WSL vision, and subset disk accounting."""
        from contextlib import ExitStack
        import hashlib
        import os
        import threading

        # 1a) Real first-time official WSL copy (NO sha256_checked mock): .maya-verified.json in stage_dir must NOT raise ENOTEMPTY
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            root = base / "root"
            root.mkdir()
            win_dir = base / "win_xs"
            linux_root = base / "linux_xs"
            (win_dir / "Maya-XS").mkdir(parents=True)
            data = b"REAL-OFFICIAL-XS-BYTES-123456"
            digest = hashlib.sha256(data).hexdigest()
            fname = "NemoChonk-Nano-95B-A7B-Preview-Maya-XS-IQ2_XXS.gguf"
            src_f = win_dir / "Maya-XS" / fname
            src_f.write_bytes(data)
            fake_entry = {
                "about": "tiny test manifest",
                "quant_about": "test",
                "format": "nemochonk-gguf",
                "repo": "example/test",
                "revision": "main",
                "folder": "Maya-XS",
                "files": {fname: len(data)},
                "sha256": {fname: digest},
                "gguf": fname,
                "download_gb": len(data) / 1e9,
                "memory_gb": 1.0,
            }
            fake_exe = base / "maya-nemochonk"
            fake_exe.write_bytes(b"EXE")
            pc = {"backend": "cuda", "gpus": [{"index": 0, "name": "RTX 4060", "vram_gb": 8.0}]}
            a_first = SimpleNamespace(
                nemochonk_quant="maya-xs", model=maya.NEMOCHONK, model_dir=str(win_dir), models_dir=str(linux_root),
                backend="cuda", yes=True, check=False, kv=None, drafting=None, parallel=None,
                no_vision=True, rebuild=False, context=32768, mixed_gpus=None, port=8080, env=None, host=None,
                api_key=None, vram_reserve_mib=None,
            )
            with ExitStack() as st:
                for p in (
                    mock.patch.object(maya, "ROOT", root),
                    mock.patch.object(maya, "check_pc", return_value=pc),
                    mock.patch.object(maya, "nemochonk_entry", return_value=fake_entry),
                    mock.patch.object(maya.S, "is_wsl", return_value=True),
                    mock.patch.object(maya.S, "wsl_windows_drive", side_effect=lambda p: str(p).startswith(str(win_dir))),
                    mock.patch.object(maya.S, "wsl_host_ram_gb", return_value=0),
                    mock.patch.object(maya, "_nemochonk_wsl_free_gb", return_value=200.0),
                    mock.patch.object(maya, "choose", return_value=0),
                    mock.patch.object(maya, "check_build_disk_space", lambda *args: None),
                    mock.patch.object(maya, "tools_step", return_value=base),
                    mock.patch.object(maya, "build_step", return_value={}),
                    mock.patch.object(maya, "NEMOCHONK_EXE", fake_exe),
                    mock.patch.object(maya, "nemochonk_engine_flags", return_value={"--mmproj"}),
                    mock.patch.object(maya, "nemochonk_tokenizer_step", return_value=base),
                    mock.patch.object(maya, "write_run_script", return_value=root / "run.sh"),
                    mock.patch.object(maya, "ablate_step", lambda *args: None),
                    mock.patch.object(maya, "step", lambda *args: None),
                    mock.patch.object(maya, "ok", lambda *args: None),
                    mock.patch.object(maya, "warn", lambda *args: None),
                    mock.patch.object(maya, "say", lambda *args: None),
                ):
                    st.enter_context(p)
                cfg_path = maya.set_up_nemochonk(a_first, {})
            dst_f = linux_root / maya.NEMOCHONK / "Maya-XS" / fname
            self.assertEqual(dst_f.read_bytes(), data)
            self.assertEqual(list(dst_f.parent.glob(".staging-*")), [])
            saved = json.loads(cfg_path.read_text(encoding="utf-8"))
            self.assertEqual(saved["args"][saved["args"].index("--model") + 1], str(dst_f))

        # 1b) Forced second-move failure rolls back first linked shard cleanly
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            win_dir = base / "win_rb"
            linux_root = base / "linux_rb"
            (win_dir / "Maya-M").mkdir(parents=True)
            p1 = "custom-M-00001-of-00002.gguf"
            p2 = "custom-M-00002-of-00002.gguf"
            (win_dir / "Maya-M" / p1).write_bytes(b"RB1")
            (win_dir / "Maya-M" / p2).write_bytes(b"RB2")
            real_link = os.link
            calls = [0]
            def fail_second_link(src, dst):
                calls[0] += 1
                if calls[0] == 2:
                    raise OSError("simulated second move failure")
                return real_link(src, dst)
            a_rb = SimpleNamespace(models_dir=str(linux_root), model_dir=str(win_dir), no_vision=True, yes=True)
            with mock.patch.object(maya.S, "is_wsl", return_value=True), \
                 mock.patch.object(maya.S, "wsl_windows_drive", side_effect=lambda p: str(p).startswith(str(win_dir))), \
                 mock.patch.object(maya.S, "wsl_host_ram_gb", return_value=0), \
                 mock.patch.object(maya, "_nemochonk_wsl_free_gb", return_value=200.0), \
                 mock.patch.object(maya, "choose", return_value=0), \
                 mock.patch.object(os, "link", side_effect=fail_second_link), \
                 mock.patch.object(maya, "ok", lambda *args: None), \
                 mock.patch.object(maya, "warn", lambda *args: None):
                with self.assertRaises(OSError):
                    maya.nemochonk_wsl_setup(a_rb, linux_root, win_dir, "maya-m", {})
            tier_rb = linux_root / maya.NEMOCHONK / "Maya-M"
            self.assertFalse((tier_rb / p1).exists())
            self.assertFalse((tier_rb / p2).exists())
            self.assertEqual(list(tier_rb.glob(".staging-*")), [])

        # 1c) Two concurrent publishers racing on an empty tier never mix shards
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            win_a = base / "win_a"
            win_b = base / "win_b"
            linux_root = base / "linux_race"
            p1 = "custom-M-00001-of-00002.gguf"
            p2 = "custom-M-00002-of-00002.gguf"
            for wd, tag in ((win_a, b"AAA"), (win_b, b"BBB")):
                (wd / "Maya-M").mkdir(parents=True)
                (wd / "Maya-M" / p1).write_bytes(tag + b"-1")
                (wd / "Maya-M" / p2).write_bytes(tag + b"-2")
            barrier = threading.Barrier(2)
            results = {}
            errs = []
            def race_copy(files, dst):
                dst.mkdir(parents=True, exist_ok=True)
                for f in files:
                    (dst / f.name).write_bytes(f.read_bytes())
                barrier.wait(timeout=5)
            def run_one(label, wd):
                try:
                    ns = SimpleNamespace(models_dir=str(linux_root), model_dir=str(wd), no_vision=True, yes=True)
                    maya.nemochonk_wsl_setup(ns, linux_root, wd, "maya-m", {})
                    results[label] = Path(ns._nc_wsl_gguf)
                except BaseException as exc:
                    errs.append(exc)
            with ExitStack() as st:
                for p in (
                    mock.patch.object(maya.S, "is_wsl", return_value=True),
                    mock.patch.object(maya.S, "wsl_windows_drive", side_effect=lambda p: str(p).startswith(str(base / "win_"))),
                    mock.patch.object(maya.S, "wsl_host_ram_gb", return_value=0),
                    mock.patch.object(maya, "_nemochonk_wsl_free_gb", return_value=200.0),
                    mock.patch.object(maya, "choose", return_value=0),
                    mock.patch.object(maya, "wsl_copy_files", side_effect=race_copy),
                    mock.patch.object(maya, "ok", lambda *args: None),
                    mock.patch.object(maya, "warn", lambda *args: None),
                ):
                    st.enter_context(p)
                t1 = threading.Thread(target=run_one, args=("A", win_a))
                t2 = threading.Thread(target=run_one, args=("B", win_b))
                t1.start()
                t2.start()
                t1.join(timeout=10)
                t2.join(timeout=10)
            self.assertEqual(errs, [])
            self.assertNotEqual(results["A"].parent, results["B"].parent)
            for label, tag in (("A", b"AAA"), ("B", b"BBB")):
                self.assertEqual(results[label].read_bytes(), tag + b"-1")
                self.assertEqual((results[label].parent / p2).read_bytes(), tag + b"-2")

        # 1d) Dangling symlink at destination triggers generation-dir publication and stays intact
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            win_dir = base / "win_sym"
            linux_root = base / "linux_sym"
            tier_sym = linux_root / maya.NEMOCHONK / "Maya-XS"
            tier_sym.mkdir(parents=True)
            (win_dir / "Maya-XS").mkdir(parents=True)
            (win_dir / "Maya-XS" / "weights.gguf").write_bytes(b"SYM-NEW")
            dangling = tier_sym / "weights.gguf"
            dangling.symlink_to(base / "does-not-exist.gguf")
            a_sym = SimpleNamespace(models_dir=str(linux_root), model_dir=str(win_dir), no_vision=True, yes=True)
            with mock.patch.object(maya.S, "is_wsl", return_value=True), \
                 mock.patch.object(maya.S, "wsl_windows_drive", side_effect=lambda p: str(p).startswith(str(win_dir))), \
                 mock.patch.object(maya.S, "wsl_host_ram_gb", return_value=0), \
                 mock.patch.object(maya, "_nemochonk_wsl_free_gb", return_value=200.0), \
                 mock.patch.object(maya, "choose", return_value=0), \
                 mock.patch.object(maya, "ok", lambda *args: None), \
                 mock.patch.object(maya, "warn", lambda *args: None):
                maya.nemochonk_wsl_setup(a_sym, linux_root, win_dir, "maya-xs", {})
            self.assertTrue(dangling.is_symlink())
            self.assertTrue(Path(a_sym._nc_wsl_gguf).parent.name.startswith("wsl-"))
            self.assertEqual(Path(a_sym._nc_wsl_gguf).read_bytes(), b"SYM-NEW")

        # 1e) Later setup without --model-dir recovers saved wsl-* generation from prev config args
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            root = base / "root"
            root.mkdir()
            linux_root = base / "linux_gen"
            gen_dir = linux_root / maya.NEMOCHONK / "Maya-M" / "wsl-12345-67"
            gen_dir.mkdir(parents=True)
            p1 = gen_dir / "custom-M-00001-of-00002.gguf"
            p2 = gen_dir / "custom-M-00002-of-00002.gguf"
            p1.write_bytes(b"GEN1")
            p2.write_bytes(b"GEN2")
            prev_cfg = {
                "backend": "cuda",
                "args": ["--serve", "--model", str(p1)],
                "installer": {"family": "nemochonk", "nemochonk_quant": "maya-m",
                              "models_dir": str(linux_root), "model_dir": str(linux_root / maya.NEMOCHONK)},
            }
            fake_exe = base / "maya-nemochonk"
            fake_exe.write_bytes(b"EXE")
            pc = {"backend": "cuda", "gpus": [{"index": 0, "name": "RTX 4090", "vram_gb": 24.0}]}
            a_rec = SimpleNamespace(
                nemochonk_quant="maya-m", model=maya.NEMOCHONK, model_dir=None, models_dir=str(linux_root),
                backend="cuda", yes=True, check=False, kv=None, drafting=None, parallel=None,
                no_vision=True, rebuild=False, context=32768, mixed_gpus=None, port=8080, env=None, host=None,
                api_key=None, vram_reserve_mib=None,
            )
            with ExitStack() as st:
                for p in (
                    mock.patch.object(maya, "ROOT", root),
                    mock.patch.object(maya, "check_pc", return_value=pc),
                    mock.patch.object(maya.S, "is_wsl", return_value=False),
                    mock.patch.object(maya, "offer_download", side_effect=AssertionError("must recover saved generation")),
                    mock.patch.object(maya, "check_build_disk_space", lambda *args: None),
                    mock.patch.object(maya, "tools_step", return_value=base),
                    mock.patch.object(maya, "build_step", return_value={}),
                    mock.patch.object(maya, "NEMOCHONK_EXE", fake_exe),
                    mock.patch.object(maya, "nemochonk_engine_flags", return_value={"--mmproj"}),
                    mock.patch.object(maya, "nemochonk_tokenizer_step", return_value=base),
                    mock.patch.object(maya, "write_run_script", return_value=root / "run.sh"),
                    mock.patch.object(maya, "ablate_step", lambda *args: None),
                    mock.patch.object(maya, "step", lambda *args: None),
                    mock.patch.object(maya, "ok", lambda *args: None),
                    mock.patch.object(maya, "warn", lambda *args: None),
                ):
                    st.enter_context(p)
                cfg_path = maya.set_up_nemochonk(a_rec, prev_cfg)
            saved = json.loads(cfg_path.read_text(encoding="utf-8"))
            self.assertEqual(saved["args"][saved["args"].index("--model") + 1], str(p1))

        # 11a) Real offer_download preserves pre-existing short/oversized files on bad transfer and replaces only after real SHA-256 pass
        good = b"VALID-REPLACEMENT-BYTES-" * 5
        good_sha = hashlib.sha256(good).hexdigest()
        dl_m = {
            "about": "test", "repo": "example/test", "revision": "main", "folder": "",
            "files": {"part.gguf": len(good)}, "sha256": {"part.gguf": good_sha},
            "download_gb": len(good) / 1e9,
        }
        for initial, payload, expect_ok, expect_partial_kept in (
            (b"USER-SHORT-PREFIX", b"B" * len(good), False, False),
            (b"O" * (len(good) + 50), b"WRONG-SHORT", False, True),
            (b"USER-SHORT-PREFIX", good, True, False),
        ):
            with tempfile.TemporaryDirectory() as td:
                d = Path(td)
                target = d / "part.gguf"
                target.write_bytes(initial)
                a_dl = SimpleNamespace(yes=True, download_model=True)
                def fake_fetch(_m, _shards, missing, _urls):
                    for mp in missing:
                        # Must NEVER target user's existing path directly
                        self.assertNotEqual(Path(mp).resolve(), target.resolve())
                        self.assertEqual(Path(mp).parent.name, ".maya-partial")
                        Path(mp).write_bytes(payload)
                with mock.patch.object(maya.shutil, "which", return_value="/usr/bin/curl"), \
                     mock.patch.object(maya.shutil, "disk_usage", return_value=SimpleNamespace(free=10 ** 12)), \
                     mock.patch.object(maya, "rotational", return_value=False), \
                     mock.patch.object(maya, "fetch_files", side_effect=fake_fetch), \
                     mock.patch.object(maya, "revision_fallback", side_effect=lambda _m, _ms, urls, _t: urls), \
                     mock.patch.object(maya, "say", lambda *args: None), \
                     mock.patch.object(maya, "ok", lambda *args: None), \
                     mock.patch.object(maya, "warn", lambda *args: None):
                    if expect_ok:
                        self.assertTrue(maya.offer_download(a_dl, "test", d, [target], dl_m))
                        self.assertEqual(target.read_bytes(), good)
                    else:
                        with self.assertRaises(SystemExit):
                            maya.offer_download(a_dl, "test", d, [target], dl_m)
                        self.assertEqual(target.read_bytes(), initial)
                self.assertEqual((d / ".maya-partial" / "part.gguf").is_file(), expect_partial_kept)
                if not expect_partial_kept:
                    self.assertFalse((d / ".maya-partial").exists())

        # 11b) Failed full-size WSL official vision copy leaves pre-existing Linux projector untouched byte-for-byte
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            win_dir = base / "win_vis_bad"
            linux_root = base / "linux_vis_bad"
            mm_name = "mmproj-NemoChonk-Nano-95B-A7B-Preview-BF16.gguf"
            (win_dir / "Maya-XS").mkdir(parents=True)
            (win_dir / "vision").mkdir(parents=True)
            (win_dir / "Maya-XS" / "weights.gguf").write_bytes(b"XS")
            bad_mm = b"BAD-FULL-SIZE-WIN-MM"
            (win_dir / "vision" / mm_name).write_bytes(bad_mm)
            dst_vis = linux_root / maya.NEMOCHONK / "vision" / mm_name
            dst_vis.parent.mkdir(parents=True)
            dst_vis.write_bytes(b"USER-LINUX-VISION")
            fake_vm = {
                "about": "vis", "format": "mmproj", "repo": "example/test", "revision": "main",
                "folder": "vision", "files": {mm_name: len(bad_mm)},
                "sha256": {mm_name: hashlib.sha256(b"EXPECTED-OTHER-BYTES").hexdigest()},
                "download_gb": len(bad_mm) / 1e9,
            }
            a_badv = SimpleNamespace(models_dir=str(linux_root), model_dir=str(win_dir), no_vision=False, yes=True)
            with mock.patch.object(maya.S, "is_wsl", return_value=True), \
                 mock.patch.object(maya.S, "wsl_windows_drive", side_effect=lambda p: str(p).startswith(str(win_dir))), \
                 mock.patch.object(maya.S, "wsl_host_ram_gb", return_value=0), \
                 mock.patch.object(maya, "_nemochonk_wsl_free_gb", return_value=200.0), \
                 mock.patch.object(maya, "nemochonk_vision_model", return_value=fake_vm), \
                 mock.patch.object(maya, "choose", return_value=0), \
                 mock.patch.object(maya, "say", lambda *args: None), \
                 mock.patch.object(maya, "ok", lambda *args: None), \
                 mock.patch.object(maya, "warn", lambda *args: None):
                with self.assertRaises(SystemExit):
                    maya.nemochonk_wsl_setup(a_badv, linux_root, win_dir, "maya-xs", {})
            self.assertEqual(dst_vis.read_bytes(), b"USER-LINUX-VISION")
            self.assertEqual(list(dst_vis.parent.glob(".staging-*")), [])

        # 8) Unconfirmed partial Maya-M disk check uses only missing part 2 (~4.49 GB with 3 GB spare, not ~48.93 GB)
        m_entry = maya.nemochonk_entry("maya-m")
        p1_name, p2_name = list(m_entry["files"].keys())
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            p1 = d / p1_name
            p2 = d / p2_name
            p1.write_bytes(b"P1")
            a_disk = SimpleNamespace(yes=True, download_model=False)
            def inc_m(_m, path):
                return None if Path(path) == p1 else "missing"
            with mock.patch.object(maya, "file_incomplete", side_effect=inc_m), \
                 mock.patch.object(maya.shutil, "disk_usage", return_value=SimpleNamespace(free=10 * 10 ** 9)), \
                 mock.patch.object(maya, "rotational", return_value=False), \
                 mock.patch.object(maya, "ask", return_value="n"), \
                 mock.patch.object(maya, "say", lambda *args: None):
                ok_go, missing_out, *_ = maya._download_check_and_confirm(a_disk, "Maya-M", d, [p2], m_entry, before_build=False)
                self.assertFalse(ok_go)
                self.assertEqual(missing_out, [p2])
            with mock.patch.object(maya, "file_incomplete", side_effect=inc_m), \
                 mock.patch.object(maya.shutil, "disk_usage", return_value=SimpleNamespace(free=3500 * 10 ** 6)), \
                 mock.patch.object(maya, "rotational", return_value=False), \
                 mock.patch.object(maya, "say", lambda *args: None):
                with self.assertRaises(SystemExit):
                    maya._download_check_and_confirm(a_disk, "Maya-M", d, [p2], m_entry, before_build=False)
            with mock.patch.object(maya, "file_incomplete", side_effect=inc_m), \
                 mock.patch.object(maya.shutil, "disk_usage", return_value=SimpleNamespace(free=2 * 10 ** 9)), \
                 mock.patch.object(maya, "rotational", return_value=False), \
                 mock.patch.object(maya, "say", lambda *args: None):
                with self.assertRaises(SystemExit):
                    maya._download_check_and_confirm(a_disk, "Maya-M", d, [p2], m_entry, before_build=False)

    def test_v1246_round7_linked_targets_bytes_estimate_fallback_gen_projector_and_resume(self):
        """R6 #12, #13, #1, #9 & #14: linked target staging, m['bytes'] disk checks, atomic fallback gen,
        saved projector precedence on recovery, and multi-attempt resumable .maya-partial/ staging."""
        from contextlib import ExitStack
        import errno
        import hashlib
        import os

        # #12) Linked shard (missing target and short pre-existing target on Drive 2) stages on Drive 2 and keeps symlink
        data_a = b"A" * 100
        data_b = b"B" * 200
        m_link = {
            "about": "linked", "repo": "example/test", "revision": "main", "folder": "",
            "download_gb": 30.0,
            "files": {"a.gguf": len(data_a), "b.gguf": len(data_b)},
            "sha256": {"a.gguf": hashlib.sha256(data_a).hexdigest(), "b.gguf": hashlib.sha256(data_b).hexdigest()},
        }
        for use_curl, existing_b in ((True, None), (True, b"SHORT-OLD-B"), (False, b"SHORT-OLD-B")):
            with tempfile.TemporaryDirectory() as td:
                base = Path(td)
                d1, d2 = base / "d1", base / "d2"
                d1.mkdir()
                d2.mkdir()
                fa = d1 / "a.gguf"
                lb = d1 / "b.gguf"
                tb = d2 / "b.gguf"
                lb.symlink_to(tb)
                if existing_b is not None:
                    tb.write_bytes(existing_b)
                seen_targets = []
                def fake_fetch(_m, _shards, missing, _urls):
                    for mp in missing:
                        seen_targets.append(Path(mp))
                        Path(mp).write_bytes(data_a if Path(mp).name == "a.gguf" else data_b)
                def fake_py_dl(_url, dst, headers=None):
                    seen_targets.append(Path(dst))
                    Path(dst).write_bytes(data_a if Path(dst).name == "a.gguf" else data_b)
                with mock.patch.object(maya.shutil, "which", return_value="/usr/bin/curl" if use_curl else None), \
                     mock.patch.object(maya.shutil, "disk_usage", return_value=SimpleNamespace(free=10 ** 12)), \
                     mock.patch.object(maya, "rotational", return_value=False), \
                     mock.patch.object(maya, "fetch_files", side_effect=fake_fetch), \
                     mock.patch.object(maya.S, "download", side_effect=fake_py_dl), \
                     mock.patch.object(maya, "revision_fallback", side_effect=lambda _m, _ms, urls, _t: urls), \
                     mock.patch.object(maya, "say", lambda *args: None), \
                     mock.patch.object(maya, "ok", lambda *args: None), \
                     mock.patch.object(maya, "warn", lambda *args: None):
                    self.assertTrue(maya.offer_download(SimpleNamespace(yes=True, download_model=True), "linked", d1, [fa, lb], m_link))
                self.assertTrue(lb.is_symlink())
                self.assertEqual(os.path.realpath(lb), os.path.realpath(tb))
                self.assertEqual(fa.read_bytes(), data_a)
                self.assertEqual(tb.read_bytes(), data_b)
                b_target = next(p for p in seen_targets if p.name == "b.gguf")
                self.assertTrue(str(b_target).startswith(str(d2)), (use_curl, existing_b, b_target))
                if existing_b is not None:
                    self.assertEqual(b_target.parent, d2 / ".maya-partial")
                self.assertFalse((d1 / ".maya-partial").exists())
                self.assertFalse((d2 / ".maya-partial").exists())

        # #12b) Short pre-existing linked target failing digest stays untouched on Drive 2; Drive 1 untouched
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            d1, d2 = base / "d1", base / "d2"
            d1.mkdir()
            d2.mkdir()
            lb = d1 / "b.gguf"
            tb = d2 / "b.gguf"
            lb.symlink_to(tb)
            tb.write_bytes(b"KEEP-TARGET-B")
            def bad_fetch(_m, _shards, missing, _urls):
                for mp in missing:
                    Path(mp).write_bytes(b"X" * len(data_b))
            with mock.patch.object(maya.shutil, "which", return_value="/usr/bin/curl"), \
                 mock.patch.object(maya.shutil, "disk_usage", return_value=SimpleNamespace(free=10 ** 12)), \
                 mock.patch.object(maya, "rotational", return_value=False), \
                 mock.patch.object(maya, "fetch_files", side_effect=bad_fetch), \
                 mock.patch.object(maya, "revision_fallback", side_effect=lambda _m, _ms, urls, _t: urls), \
                 mock.patch.object(maya, "say", lambda *args: None), \
                 mock.patch.object(maya, "ok", lambda *args: None), \
                 mock.patch.object(maya, "warn", lambda *args: None):
                with self.assertRaises(SystemExit):
                    maya.offer_download(SimpleNamespace(yes=True, download_model=True), "linked", d1, [lb], m_link)
            self.assertTrue(lb.is_symlink())
            self.assertEqual(tb.read_bytes(), b"KEEP-TARGET-B")
            self.assertFalse((d1 / ".maya-partial").exists())
            self.assertFalse((d2 / ".maya-partial").exists())

        # #13) GLM-5.3-Maya-XS uses m['bytes'] for partial 4th shard (needs ~30.28 GB, rejects 12 GB & 29 GB, accepts 31 GB)
        g_m = dict(maya.G53_MODELS["GLM-5.3-Maya-XS"])
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            g_shards = [d / f"GLM-5.3-Maya-XS-{i:05d}-of-00004.gguf" for i in range(1, 5)]
            for s in g_shards:
                s.write_bytes(b"STUB")
            def g_inc(_m, path):
                return "short" if Path(path) == g_shards[3] else None
            def g_usage(_p):
                return SimpleNamespace(free=free_gb[0] * 10 ** 9)
            free_gb = [12]
            for bad_free in (12, 29):
                free_gb[0] = bad_free
                with mock.patch.object(maya, "file_incomplete", side_effect=g_inc), \
                     mock.patch.object(maya.shutil, "disk_usage", side_effect=g_usage), \
                     mock.patch.object(maya, "rotational", return_value=False), \
                     mock.patch.object(maya, "check_build_disk_space", lambda *args: None), \
                     mock.patch.object(maya, "say", lambda *args: None):
                    with self.assertRaises(SystemExit):
                        maya.preflight_download(SimpleNamespace(yes=True, download_model=True, rebuild=False), "GLM-5.3-Maya-XS", d, g_shards, g_m)
                    with self.assertRaises(SystemExit):
                        maya.offer_download(SimpleNamespace(yes=True, download_model=True), "GLM-5.3-Maya-XS", d, g_shards, g_m)
            free_gb[0] = 31
            with mock.patch.object(maya, "file_incomplete", side_effect=g_inc), \
                 mock.patch.object(maya.shutil, "disk_usage", side_effect=g_usage), \
                 mock.patch.object(maya, "rotational", return_value=False), \
                 mock.patch.object(maya, "ask", return_value="n"), \
                 mock.patch.object(maya, "check_build_disk_space", lambda *args: None), \
                 mock.patch.object(maya, "say", lambda *args: None):
                self.assertFalse(maya.preflight_download(SimpleNamespace(yes=False, download_model=False, rebuild=False), "GLM-5.3-Maya-XS", d, g_shards, g_m))
                self.assertFalse(maya.offer_download(SimpleNamespace(yes=False, download_model=False), "GLM-5.3-Maya-XS", d, g_shards, g_m))

        # #1) Unsupported hard-link on part 1 (or part 2 collision after link 1) publishes a COMPLETE wsl-* generation
        for mode in ("eopnotsupp_first", "collision_second"):
            with tempfile.TemporaryDirectory() as td:
                base = Path(td)
                win_dir = base / "win_fb"
                linux_root = base / "linux_fb"
                (win_dir / "Maya-M").mkdir(parents=True)
                p1, p2 = "custom-M-00001-of-00002.gguf", "custom-M-00002-of-00002.gguf"
                (win_dir / "Maya-M" / p1).write_bytes(b"FB1")
                (win_dir / "Maya-M" / p2).write_bytes(b"FB2")
                real_link = os.link
                calls = [0]
                def fake_link(src, dst):
                    calls[0] += 1
                    if mode == "eopnotsupp_first" and calls[0] == 1:
                        raise OSError(errno.EOPNOTSUPP, "hard links unsupported")
                    if mode == "collision_second" and calls[0] == 2:
                        raise FileExistsError("late collision")
                    return real_link(src, dst)
                ns = SimpleNamespace(models_dir=str(linux_root), model_dir=str(win_dir), no_vision=True, yes=True)
                with mock.patch.object(maya.S, "is_wsl", return_value=True), \
                     mock.patch.object(maya.S, "wsl_windows_drive", side_effect=lambda p: str(p).startswith(str(win_dir))), \
                     mock.patch.object(maya.S, "wsl_host_ram_gb", return_value=0), \
                     mock.patch.object(maya, "_nemochonk_wsl_free_gb", return_value=200.0), \
                     mock.patch.object(maya, "choose", return_value=0), \
                     mock.patch.object(os, "link", side_effect=fake_link), \
                     mock.patch.object(maya, "ok", lambda *args: None), \
                     mock.patch.object(maya, "warn", lambda *args: None):
                    maya.nemochonk_wsl_setup(ns, linux_root, win_dir, "maya-m", {})
                tier_fb = linux_root / maya.NEMOCHONK / "Maya-M"
                out_p1 = Path(ns._nc_wsl_gguf)
                self.assertTrue(out_p1.parent.name.startswith("wsl-"), mode)
                self.assertEqual(out_p1.read_bytes(), b"FB1", mode)
                self.assertEqual((out_p1.parent / p2).read_bytes(), b"FB2", mode)
                self.assertFalse((tier_fb / p1).exists(), mode)
                self.assertEqual(list(tier_fb.glob(".staging-*")), [], mode)

        # #9) Second setup without --model-dir preserves BOTH saved weights and saved projector (custom wsl-* and official vision/)
        mm_name = "mmproj-NemoChonk-Nano-95B-A7B-Preview-BF16.gguf"
        for kind in ("custom_gen", "official_vision"):
            with tempfile.TemporaryDirectory() as td:
                base = Path(td)
                root = base / "root"
                root.mkdir()
                linux_root = base / "linux_rec"
                if kind == "custom_gen":
                    key = "maya-m"
                    tier_dir = linux_root / maya.NEMOCHONK / "Maya-M"
                    gen_dir = tier_dir / "wsl-999-1"
                    tier_dir.mkdir(parents=True)
                    gen_dir.mkdir(parents=True)
                    (tier_dir / "custom-mmproj.gguf").write_bytes(b"STALE-OLD-MM")
                    saved_gguf = gen_dir / "custom-M-00001-of-00002.gguf"
                    saved_gguf.write_bytes(b"G1")
                    (gen_dir / "custom-M-00002-of-00002.gguf").write_bytes(b"G2")
                    saved_mm = gen_dir / "custom-mmproj.gguf"
                    saved_mm.write_bytes(b"GEN-MM")
                else:
                    key = "maya-xs"
                    tier_dir = linux_root / maya.NEMOCHONK / "Maya-XS"
                    vis_dir = linux_root / maya.NEMOCHONK / "vision"
                    tier_dir.mkdir(parents=True)
                    vis_dir.mkdir(parents=True)
                    (tier_dir / "custom-mmproj.gguf").write_bytes(b"STALE-OLD-CUSTOM-MM")
                    saved_gguf = tier_dir / "weights.gguf"
                    saved_gguf.write_bytes(b"XS-W")
                    saved_mm = vis_dir / mm_name
                    saved_mm.write_bytes(b"OFFICIAL-VERIFIED")
                prev_cfg = {
                    "backend": "cuda",
                    "args": ["--serve", "--model", str(saved_gguf), "--mmproj", str(saved_mm)],
                    "installer": {"family": "nemochonk", "nemochonk_quant": key,
                                  "models_dir": str(linux_root), "model_dir": str(linux_root / maya.NEMOCHONK)},
                }
                fake_exe = base / "maya-nemochonk"
                fake_exe.write_bytes(b"EXE")
                pc = {"backend": "cuda", "gpus": [{"index": 0, "name": "RTX 4090", "vram_gb": 24.0}]}
                a_rec = SimpleNamespace(
                    nemochonk_quant=key, model=maya.NEMOCHONK, model_dir=None, models_dir=str(linux_root),
                    backend="cuda", yes=True, check=False, kv=None, drafting=None, parallel=None,
                    no_vision=False, rebuild=False, context=32768, mixed_gpus=None, port=8080, env=None, host=None,
                    api_key=None, vram_reserve_mib=None,
                )
                with ExitStack() as st:
                    for p in (
                        mock.patch.object(maya, "ROOT", root),
                        mock.patch.object(maya, "check_pc", return_value=pc),
                        mock.patch.object(maya.S, "is_wsl", return_value=False),
                        mock.patch.object(maya, "file_incomplete", return_value=None),
                        mock.patch.object(maya, "sha256_checked", return_value=True),
                        mock.patch.object(maya, "offer_download", side_effect=AssertionError("no download expected")),
                        mock.patch.object(maya, "check_build_disk_space", lambda *args: None),
                        mock.patch.object(maya, "tools_step", return_value=base),
                        mock.patch.object(maya, "build_step", return_value={}),
                        mock.patch.object(maya, "NEMOCHONK_EXE", fake_exe),
                        mock.patch.object(maya, "nemochonk_engine_flags", return_value={"--mmproj"}),
                        mock.patch.object(maya, "nemochonk_tokenizer_step", return_value=base),
                        mock.patch.object(maya, "write_run_script", return_value=root / "run.sh"),
                        mock.patch.object(maya, "ablate_step", lambda *args: None),
                        mock.patch.object(maya, "step", lambda *args: None),
                        mock.patch.object(maya, "ok", lambda *args: None),
                        mock.patch.object(maya, "warn", lambda *args: None),
                    ):
                        st.enter_context(p)
                    cfg_path = maya.set_up_nemochonk(a_rec, prev_cfg)
                saved = json.loads(cfg_path.read_text(encoding="utf-8"))
                self.assertEqual(saved["args"][saved["args"].index("--model") + 1], str(saved_gguf), kind)
                self.assertEqual(saved["args"][saved["args"].index("--mmproj") + 1], str(saved_mm), kind)

        # #14) Multi-attempt resumable staged download keeps original intact, resumes .maya-partial/, and notifies user
        full = b"0123456789ABCDEF" * 10
        full_sha = hashlib.sha256(full).hexdigest()
        m_res = {
            "about": "resume", "repo": "example/test", "revision": "main", "folder": "",
            "files": {"r.gguf": len(full)}, "sha256": {"r.gguf": full_sha},
            "download_gb": len(full) / 1e9,
        }
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            rf = d / "r.gguf"
            rf.write_bytes(b"ORIGINAL-SHORT")
            said = []
            def attempt1(_m, _shards, missing, _urls):
                p = Path(missing[0])
                p.write_bytes(full[:80])
            def attempt2(_m, _shards, missing, _urls):
                p = Path(missing[0])
                self.assertEqual(p.read_bytes(), full[:80])
                p.write_bytes(p.read_bytes() + full[80:])
            with mock.patch.object(maya.shutil, "which", return_value="/usr/bin/curl"), \
                 mock.patch.object(maya.shutil, "disk_usage", return_value=SimpleNamespace(free=10 ** 12)), \
                 mock.patch.object(maya, "rotational", return_value=False), \
                 mock.patch.object(maya, "fetch_files", side_effect=attempt1), \
                 mock.patch.object(maya, "revision_fallback", side_effect=lambda _m, _ms, urls, _t: urls), \
                 mock.patch.object(maya, "ask", return_value="y"), \
                 mock.patch.object(maya, "say", side_effect=lambda *args: said.append(" ".join(str(x) for x in args))), \
                 mock.patch.object(maya, "ok", lambda *args: None), \
                 mock.patch.object(maya, "warn", lambda *args: None):
                with self.assertRaises(SystemExit):
                    maya.offer_download(SimpleNamespace(yes=False, download_model=False), "res", d, [rf], m_res)
            self.assertIn(".maya-partial/", "\n".join(said))
            self.assertEqual(rf.read_bytes(), b"ORIGINAL-SHORT")
            self.assertEqual((d / ".maya-partial" / "r.gguf").read_bytes(), full[:80])
            self.assertEqual(maya._download_file_need_bytes(m_res, rf), len(full) - 80)
            with mock.patch.object(maya.shutil, "which", return_value="/usr/bin/curl"), \
                 mock.patch.object(maya.shutil, "disk_usage", return_value=SimpleNamespace(free=10 ** 12)), \
                 mock.patch.object(maya, "rotational", return_value=False), \
                 mock.patch.object(maya, "fetch_files", side_effect=attempt2), \
                 mock.patch.object(maya, "revision_fallback", side_effect=lambda _m, _ms, urls, _t: urls), \
                 mock.patch.object(maya, "say", lambda *args: None), \
                 mock.patch.object(maya, "ok", lambda *args: None), \
                 mock.patch.object(maya, "warn", lambda *args: None):
                self.assertTrue(maya.offer_download(SimpleNamespace(yes=True, download_model=True), "res", d, [rf], m_res))
            self.assertEqual(rf.read_bytes(), full)
            self.assertFalse((d / ".maya-partial").exists())

    def test_v1246_round8_volume_grouping_method_switch_combined_vision_and_edges(self):
        """R7 #12, #13, #15, #14, #16, #17 & #18: volume-grouped link budgets, transfer-method-aware space checks,
        combined weights+vision preflight & recheck, .direct resume ownership, renamed link targets, total-only
        all-linked routing, and full-length damaged GGUF cleanup."""
        from contextlib import ExitStack
        import hashlib
        import os

        # #12) Two different target folders on the SAME volume share one free-space budget (bytes and files)
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            home, f1, f2 = base / "home", base / "vol2_a", base / "vol2_b"
            for p in (home, f1, f2):
                p.mkdir()
            g_m = dict(maya.G53_MODELS["GLM-5.3-Maya-XS"])
            g_names = list(g_m["bytes"].keys())
            p3, p4 = home / g_names[2], home / g_names[3]
            p3.symlink_to(f1 / g_names[2])
            p4.symlink_to(f2 / g_names[3])
            disks = {str(home): 1, str(f1): 2, str(f2): 2}
            frees = {1: 100e9, 2: 55e9}
            def usage(p):
                return SimpleNamespace(free=frees[disks[str(maya.existing(Path(p)))]])
            with mock.patch.object(maya, "disk_of", lambda p: disks[str(Path(p))]), \
                 mock.patch.object(maya.shutil, "disk_usage", usage), \
                 mock.patch.object(maya.shutil, "which", return_value="/usr/bin/curl"), \
                 mock.patch.object(maya, "rotational", return_value=False), \
                 mock.patch.object(maya, "file_incomplete", return_value="missing"), \
                 mock.patch.object(maya, "say", lambda *args: None):
                with self.assertRaises(SystemExit):
                    maya._compute_and_check_download_space(home, [p3, p4], [p3, p4], g_m, use_curl=True, report=False)
                # Separate volumes (55 GB each): 47.62+3 <= 55 and 27.28+3 <= 55 -> PASS
                disks[str(f2)] = 3
                frees[3] = 55e9
                rem, _free, linked = maya._compute_and_check_download_space(home, [p3, p4], [p3, p4], g_m, use_curl=True, report=False)
                self.assertAlmostEqual(rem, (47620593024 + 27281804864) / 1e9, places=6)
                self.assertEqual(len(linked), 2)

            # Same check for manifest m['files'] (Maya-L: 44.09 + 15.87 = 59.96 GB, fails at 50 GB shared)
            l_m = maya.nemochonk_entry("maya-l")
            l_names = list(l_m["files"].keys())
            lp1, lp2 = home / l_names[0], home / l_names[1]
            lp1.symlink_to(f1 / l_names[0])
            lp2.symlink_to(f2 / l_names[1])
            disks[str(f2)] = 2
            frees[2] = 50e9
            with mock.patch.object(maya, "disk_of", lambda p: disks[str(Path(p))]), \
                 mock.patch.object(maya.shutil, "disk_usage", usage), \
                 mock.patch.object(maya, "file_incomplete", return_value="missing"), \
                 mock.patch.object(maya, "say", lambda *args: None):
                with self.assertRaises(SystemExit):
                    maya._compute_and_check_download_space(home, [lp1, lp2], [lp1, lp2], l_m, use_curl=True, report=False)

        # #13) Transfer-method-aware byte credit (curl->Python, Python->Python, Python->curl) + .done cleanup
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            p4 = d / "GLM-5.3-Maya-XS-00004-of-00004.gguf"
            p4.write_bytes(b"OLD-SHORT")
            st_dir = d / ".maya-partial"
            st_dir.mkdir()
            g_m = dict(maya.G53_MODELS["GLM-5.3-Maya-XS"])
            want4 = g_m["bytes"][p4.name]
            curl_stage = st_dir / p4.name
            py_part = st_dir / (p4.name + ".part")
            curl_stage.write_bytes(b"C")
            maya._stage_meta_path(curl_stage).write_text(json.dumps(maya._stage_identity(g_m, p4), sort_keys=True), encoding="utf-8")
            def fake_stat_20g(self_path, *args, **kw):
                real = os.stat(self_path, *args, **kw)
                if self_path in (curl_stage, py_part):
                    return SimpleNamespace(st_size=20_000_000_000, st_mode=real.st_mode, st_mtime_ns=real.st_mtime_ns,
                                           st_ino=real.st_ino, st_dev=real.st_dev)
                return real
            with mock.patch.object(maya, "file_incomplete", return_value="short"), \
                 mock.patch.object(maya.shutil, "disk_usage", return_value=SimpleNamespace(free=12 * 10 ** 9)), \
                 mock.patch.object(Path, "stat", fake_stat_20g), \
                 mock.patch.object(maya, "say", lambda *args: None):
                # Curl file present, switching to Python: must NOT credit curl file -> needs 30.28 GB > 12 GB -> FAIL
                with self.assertRaises(SystemExit):
                    maya._compute_and_check_download_space(d, [p4], [p4], g_m, use_curl=False, report=False)
                # Python .part present (20 GB), staying on Python: credits 20 GB -> needs 10.28 GB <= 12 GB -> PASS
                curl_stage.unlink()
                py_part.write_bytes(b"P")
                rem_py, _, _ = maya._compute_and_check_download_space(d, [p4], [p4], g_m, use_curl=False, report=False)
                self.assertAlmostEqual(rem_py, (want4 - 20_000_000_000) / 1e9, places=6)
                # Python .part present, switching to curl: must NOT credit .part -> needs 30.28 GB > 12 GB -> FAIL
                with self.assertRaises(SystemExit):
                    maya._compute_and_check_download_space(d, [p4], [p4], g_m, use_curl=True, report=False)

        # #13b) Python .done sidecar is cleaned up along with .maya-partial/ on success
        good = b"PY-VERIFIED-BYTES-" * 8
        m_py = {
            "about": "py", "repo": "example/test", "revision": "main", "folder": "",
            "files": {"f.gguf": len(good)}, "sha256": {"f.gguf": hashlib.sha256(good).hexdigest()},
            "download_gb": len(good) / 1e9,
        }
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            f = d / "f.gguf"
            f.write_bytes(b"SHORT")
            def py_dl(_url, dst, headers=None):
                dst = Path(dst)
                dst.write_bytes(good)
                dst.with_name(dst.name + ".done").write_text("ok", encoding="utf-8")
            with mock.patch.object(maya.shutil, "which", return_value=None), \
                 mock.patch.object(maya.shutil, "disk_usage", return_value=SimpleNamespace(free=10 ** 12)), \
                 mock.patch.object(maya, "rotational", return_value=False), \
                 mock.patch.object(maya.S, "download", side_effect=py_dl), \
                 mock.patch.object(maya, "revision_fallback", side_effect=lambda _m, _ms, urls, _t: urls), \
                 mock.patch.object(maya, "say", lambda *args: None), \
                 mock.patch.object(maya, "ok", lambda *args: None), \
                 mock.patch.object(maya, "warn", lambda *args: None):
                self.assertTrue(maya.offer_download(SimpleNamespace(yes=True, download_model=True), "py", d, [f], m_py))
            self.assertEqual(f.read_bytes(), good)
            self.assertFalse((d / ".maya-partial").exists())

        # #15) Combined Maya-XS + vision preflight rejects 31.5 GB shared drive, and confirmed second transfer rechecks free space
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            root = base / "root"
            root.mkdir()
            models_root = base / "models"
            pc = {"backend": "cuda", "gpus": [{"index": 0, "name": "RTX 4060", "vram_gb": 8.0}]}
            a_xs = SimpleNamespace(
                nemochonk_quant="maya-xs", model=maya.NEMOCHONK, model_dir=None, models_dir=str(models_root),
                backend="cuda", yes=True, download_model=True, check=False, kv=None, drafting=None, parallel=None,
                no_vision=False, rebuild=False, context=32768, mixed_gpus=None,
            )
            fake_exe = base / "maya-nemochonk"
            fake_exe.write_bytes(b"EXE")
            with ExitStack() as st:
                for p in (
                    mock.patch.object(maya, "ROOT", root),
                    mock.patch.object(maya, "check_pc", return_value=pc),
                    mock.patch.object(maya.S, "is_wsl", return_value=False),
                    mock.patch.object(maya.shutil, "disk_usage", return_value=SimpleNamespace(free=31_500_000_000)),
                    mock.patch.object(maya, "rotational", return_value=False),
                    mock.patch.object(maya, "check_build_disk_space", lambda *args: None),
                    mock.patch.object(maya, "NEMOCHONK_EXE", fake_exe),
                    mock.patch.object(maya, "tools_step", side_effect=AssertionError("must stop in preflight")),
                    mock.patch.object(maya, "step", lambda *args: None),
                    mock.patch.object(maya, "ok", lambda *args: None),
                    mock.patch.object(maya, "say", lambda *args: None),
                ):
                    st.enter_context(p)
                with self.assertRaises(SystemExit):
                    maya.set_up_nemochonk(a_xs, {})

            # Confirmed vision offer_download still rechecks free space before downloading (3.0 GB < 6.34 GB -> FAIL)
            vm = maya.nemochonk_vision_model()
            vdir = models_root / maya.NEMOCHONK / vm["folder"]
            vfiles = [vdir / n for n in vm["files"]]
            a_conf = SimpleNamespace(yes=True, download_model=True, _download_confirmed={(str(vdir), tuple(n.name for n in vfiles))})
            with mock.patch.object(maya.shutil, "disk_usage", return_value=SimpleNamespace(free=3_000_000_000)), \
                 mock.patch.object(maya, "fetch_files", side_effect=AssertionError("must fail space recheck")), \
                 mock.patch.object(maya, "say", lambda *args: None):
                with self.assertRaises(SystemExit):
                    maya.offer_download(a_conf, "the vision file", vdir, vfiles, vm)

        # #14) Fresh absent download (regular and dangling symlink) stages inside .maya-partial/ and resumes at 96 bytes
        full = b"DIRECT-RESUME-0123456789" * 8
        m_dir = {
            "about": "direct", "repo": "example/test", "revision": "main", "folder": "",
            "files": {"d.gguf": len(full)}, "sha256": {"d.gguf": hashlib.sha256(full).hexdigest()},
            "download_gb": len(full) / 1e9,
        }
        for use_link in (False, True):
            with tempfile.TemporaryDirectory() as td:
                base = Path(td)
                d1, d2 = base / "d1", base / "d2"
                d1.mkdir()
                d2.mkdir()
                entry = d1 / "d.gguf"
                real_dst = (d2 / "d.gguf") if use_link else entry
                stage_dst = real_dst.parent / ".maya-partial" / real_dst.name
                if use_link:
                    entry.symlink_to(real_dst)
                def run1(_m, _shards, missing, _urls):
                    p = Path(missing[0])
                    self.assertEqual(p.resolve(), stage_dst.resolve())
                    p.write_bytes(full[:96])
                def run2(_m, _shards, missing, _urls):
                    p = Path(missing[0])
                    self.assertEqual(p.resolve(), stage_dst.resolve())
                    self.assertEqual(p.read_bytes(), full[:96])
                    p.write_bytes(p.read_bytes() + full[96:])
                with mock.patch.object(maya.shutil, "which", return_value="/usr/bin/curl"), \
                     mock.patch.object(maya.shutil, "disk_usage", return_value=SimpleNamespace(free=10 ** 12)), \
                     mock.patch.object(maya, "rotational", return_value=False), \
                     mock.patch.object(maya, "fetch_files", side_effect=run1), \
                     mock.patch.object(maya, "revision_fallback", side_effect=lambda _m, _ms, urls, _t: urls), \
                     mock.patch.object(maya, "say", lambda *args: None), \
                     mock.patch.object(maya, "ok", lambda *args: None), \
                     mock.patch.object(maya, "warn", lambda *args: None):
                    with self.assertRaises(SystemExit):
                        maya.offer_download(SimpleNamespace(yes=True, download_model=True), "direct", d1, [entry], m_dir)
                self.assertFalse(real_dst.exists())
                self.assertTrue(maya._stage_meta_path(stage_dst).is_file())
                self.assertEqual(maya._download_file_need_bytes(m_dir, entry, use_curl=True), len(full) - 96)
                with mock.patch.object(maya.shutil, "which", return_value="/usr/bin/curl"), \
                     mock.patch.object(maya.shutil, "disk_usage", return_value=SimpleNamespace(free=10 ** 12)), \
                     mock.patch.object(maya, "rotational", return_value=False), \
                     mock.patch.object(maya, "fetch_files", side_effect=run2), \
                     mock.patch.object(maya, "revision_fallback", side_effect=lambda _m, _ms, urls, _t: urls), \
                     mock.patch.object(maya, "say", lambda *args: None), \
                     mock.patch.object(maya, "ok", lambda *args: None), \
                     mock.patch.object(maya, "warn", lambda *args: None):
                    self.assertTrue(maya.offer_download(SimpleNamespace(yes=True, download_model=True), "direct", d1, [entry], m_dir))
                self.assertEqual(real_dst.read_bytes(), full)
                if use_link:
                    self.assertTrue(entry.is_symlink())
                self.assertFalse((real_dst.parent / ".maya-partial").exists())

        # #16) Renamed symlink target (d1/b.gguf -> d2/weights.gguf) preserves logical manifest key and per-path size
        payload_b = b"RENAMED-LINK-PAYLOAD-" * 6
        m_ren = {
            "about": "ren", "repo": "example/test", "revision": "main", "folder": "",
            "files": {"b.gguf": len(payload_b)}, "sha256": {"b.gguf": hashlib.sha256(payload_b).hexdigest()},
            "download_gb": len(payload_b) / 1e9,
        }
        for use_curl, old_bytes in ((True, None), (True, b"OLD-W"), (False, b"OLD-W")):
            with tempfile.TemporaryDirectory() as td:
                base = Path(td)
                d1, d2 = base / "d1", base / "d2"
                d1.mkdir()
                d2.mkdir()
                link = d1 / "b.gguf"
                tgt = d2 / "weights.gguf"
                link.symlink_to(tgt)
                if old_bytes is not None:
                    tgt.write_bytes(old_bytes)
                def wr_fetch(mm, _shards, missing, _urls):
                    self.assertEqual(mm["_path_sizes"].get(Path(missing[0])), len(payload_b))
                    self.assertNotIn("weights.gguf", mm["files"])
                    Path(missing[0]).write_bytes(payload_b)
                def wr_py(_u, dst, headers=None):
                    Path(dst).write_bytes(payload_b)
                with mock.patch.object(maya.shutil, "which", return_value="/usr/bin/curl" if use_curl else None), \
                     mock.patch.object(maya.shutil, "disk_usage", return_value=SimpleNamespace(free=10 ** 12)), \
                     mock.patch.object(maya, "rotational", return_value=False), \
                     mock.patch.object(maya, "fetch_files", side_effect=wr_fetch), \
                     mock.patch.object(maya.S, "download", side_effect=wr_py), \
                     mock.patch.object(maya, "revision_fallback", side_effect=lambda _m, _ms, urls, _t: urls), \
                     mock.patch.object(maya, "say", lambda *args: None), \
                     mock.patch.object(maya, "ok", lambda *args: None), \
                     mock.patch.object(maya, "warn", lambda *args: None):
                    self.assertTrue(maya.offer_download(SimpleNamespace(yes=True, download_model=True), "ren", d1, [link], m_ren))
                self.assertTrue(link.is_symlink())
                self.assertEqual(tgt.read_bytes(), payload_b)
                self.assertFalse((d2 / ".maya-partial").exists())

        # #17) Total-only model with all missing files on one linked volume passes with 10 GB free at home and 100 GB on link volume
        tot_m = {"about": "tot", "repo": "example/test", "revision": "main", "folder": "", "download_gb": 73.4, "sha256": {}}
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            home, v2 = base / "home", base / "v2"
            home.mkdir()
            v2.mkdir()
            s1, s2 = home / "s1.gguf", home / "s2.gguf"
            s1.symlink_to(v2 / "s1.gguf")
            s2.symlink_to(v2 / "s2.gguf")
            disks = {str(home): 1, str(v2): 2}
            frees = {1: 10e9, 2: 100e9}
            def u_tot(p):
                return SimpleNamespace(free=frees[disks[str(maya.existing(Path(p)))]])
            with mock.patch.object(maya, "disk_of", lambda p: disks[str(Path(p))]), \
                 mock.patch.object(maya.shutil, "disk_usage", u_tot), \
                 mock.patch.object(maya, "file_incomplete", return_value="missing"), \
                 mock.patch.object(maya, "say", lambda *args: None):
                rem_t, _free_t, linked_t = maya._compute_and_check_download_space(home, [s1, s2], [s1, s2], tot_m, use_curl=True, report=False)
                self.assertAlmostEqual(rem_t, 73.4, places=3)
                self.assertIn(str(v2), linked_t)

        # #18) Exact-length staged GGUF with unreadable header is discarded while original short file stays intact
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            g_m = dict(maya.G53_MODELS["GLM-5.3-Maya-XS"])
            f4 = d / "GLM-5.3-Maya-XS-00004-of-00004.gguf"
            f4.write_bytes(b"USER-SHORT-GGUF")
            want4 = g_m["bytes"][f4.name]
            def bad_hdr_fetch(_m, _shards, missing, _urls):
                p = Path(missing[0])
                p.write_bytes(b"BAD-HDR")
                p.with_name(p.name + ".part").write_bytes(b"P")
                p.with_name(p.name + ".done").write_text("ok", encoding="utf-8")
            real_stat = os.stat
            def fake_stat_full(self_path, *args, **kw):
                st = real_stat(self_path, *args, **kw)
                if Path(self_path).name == f4.name and Path(self_path).parent.name == ".maya-partial":
                    return SimpleNamespace(st_size=want4, st_mode=st.st_mode, st_mtime_ns=st.st_mtime_ns,
                                           st_ino=st.st_ino, st_dev=st.st_dev)
                return st
            def inc_hdr(_m, p, **_kw):
                return "bad gguf header"
            with mock.patch.object(maya.shutil, "which", return_value="/usr/bin/curl"), \
                 mock.patch.object(maya.shutil, "disk_usage", return_value=SimpleNamespace(free=10 ** 12)), \
                 mock.patch.object(maya, "rotational", return_value=False), \
                 mock.patch.object(maya, "fetch_files", side_effect=bad_hdr_fetch), \
                 mock.patch.object(maya, "file_incomplete", side_effect=inc_hdr), \
                 mock.patch.object(maya, "revision_fallback", side_effect=lambda _m, _ms, urls, _t: urls), \
                 mock.patch.object(Path, "stat", fake_stat_full), \
                 mock.patch.object(maya, "say", lambda *args: None), \
                 mock.patch.object(maya, "ok", lambda *args: None), \
                 mock.patch.object(maya, "warn", lambda *args: None):
                with self.assertRaises(SystemExit):
                    maya.offer_download(SimpleNamespace(yes=True, download_model=True), "GLM-5.3-Maya-XS", d, [f4], g_m)
            self.assertEqual(f4.read_bytes(), b"USER-SHORT-GGUF")
            self.assertFalse((d / ".maya-partial").exists())

    def test_v1246_round9_private_stage_resume_intervening_file_and_manifest_switch(self):
        """R8 #14: private .maya-partial/ staging preserves any intervening file placed after an interrupted run,
        drops resume credit and stale bytes on manifest identity switch, and prunes stale stage files of complete parts."""
        import hashlib

        full = b"PRIV-STAGE-R9-0123456789" * 8
        full2 = b"PART2-COMPLETE-012345678" * 4
        m1 = {
            "about": "r9", "repo": "example/one", "revision": "rev1", "folder": "",
            "files": {"a.gguf": len(full), "b.gguf": len(full2)},
            "sha256": {"a.gguf": hashlib.sha256(full).hexdigest(), "b.gguf": hashlib.sha256(full2).hexdigest()},
            "download_gb": (len(full) + len(full2)) / 1e9,
        }
        m_other = {
            "about": "r9b", "repo": "example/two", "revision": "rev2", "folder": "",
            "files": {"a.gguf": len(full) + 64},
            "sha256": {"a.gguf": hashlib.sha256(full + b"X" * 64).hexdigest()},
            "download_gb": (len(full) + 64) / 1e9,
        }
        for use_link in (False, True):
            for intervening in (b"USER-OVERSIZED-" * 30, b"USER-SHORT"):
                with tempfile.TemporaryDirectory() as td:
                    base = Path(td)
                    d1, d2 = base / "d1", base / "d2"
                    d1.mkdir()
                    d2.mkdir()
                    entry = d1 / "a.gguf"
                    real_dst = (d2 / "a.gguf") if use_link else entry
                    stage_dst = real_dst.parent / ".maya-partial" / real_dst.name
                    if use_link:
                        entry.symlink_to(real_dst)
                    # Stop before writing byte 1 (metadata already exists), then user places an unrelated file at real_dst.
                    def stop_early(_m, _shards, missing, _urls):
                        self.assertEqual(Path(missing[0]).resolve(), stage_dst.resolve())
                    def fail_digest(_m, _shards, missing, _urls):
                        Path(missing[0]).write_bytes(b"Z" * len(full))
                    with mock.patch.object(maya.shutil, "which", return_value="/usr/bin/curl"), \
                         mock.patch.object(maya.shutil, "disk_usage", return_value=SimpleNamespace(free=10 ** 12)), \
                         mock.patch.object(maya, "rotational", return_value=False), \
                         mock.patch.object(maya, "fetch_files", side_effect=stop_early), \
                         mock.patch.object(maya, "revision_fallback", side_effect=lambda _m, _ms, urls, _t: urls), \
                         mock.patch.object(maya, "say", lambda *args: None), \
                         mock.patch.object(maya, "ok", lambda *args: None), \
                         mock.patch.object(maya, "warn", lambda *args: None):
                        with self.assertRaises(SystemExit):
                            maya.offer_download(SimpleNamespace(yes=True, download_model=True), "r9", d1, [entry], {"about": "r9", "repo": "example/one", "revision": "rev1", "folder": "", "files": {"a.gguf": len(full)}, "sha256": {"a.gguf": m1["sha256"]["a.gguf"]}, "download_gb": len(full) / 1e9})
                    real_dst.write_bytes(intervening)
                    with mock.patch.object(maya.shutil, "which", return_value="/usr/bin/curl"), \
                         mock.patch.object(maya.shutil, "disk_usage", return_value=SimpleNamespace(free=10 ** 12)), \
                         mock.patch.object(maya, "rotational", return_value=False), \
                         mock.patch.object(maya, "fetch_files", side_effect=fail_digest), \
                         mock.patch.object(maya, "revision_fallback", side_effect=lambda _m, _ms, urls, _t: urls), \
                         mock.patch.object(maya, "say", lambda *args: None), \
                         mock.patch.object(maya, "ok", lambda *args: None), \
                         mock.patch.object(maya, "warn", lambda *args: None):
                        with self.assertRaises(SystemExit):
                            maya.offer_download(SimpleNamespace(yes=True, download_model=True), "r9", d1, [entry], {"about": "r9", "repo": "example/one", "revision": "rev1", "folder": "", "files": {"a.gguf": len(full)}, "sha256": {"a.gguf": m1["sha256"]["a.gguf"]}, "download_gb": len(full) / 1e9})
                    self.assertEqual(real_dst.read_bytes(), intervening)
                    self.assertFalse((real_dst.parent / ".maya-partial").exists())

        # Changed manifest key gets 0 resume credit and drops stale staged bytes; complete part prunes its own stale stage
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            fa, fb = d / "a.gguf", d / "b.gguf"
            st_a = d / ".maya-partial" / "a.gguf"
            st_b = d / ".maya-partial" / "b.gguf"
            st_a.parent.mkdir()
            st_a.write_bytes(full[:100])
            maya._stage_meta_path(st_a).write_text(json.dumps(maya._stage_identity(m1, fa), sort_keys=True), encoding="utf-8")
            self.assertEqual(maya._download_file_need_bytes(m1, fa, use_curl=True), len(full) - 100)
            self.assertEqual(maya._download_file_need_bytes(m_other, fa, use_curl=True), len(full) + 64)
            fb.write_bytes(full2)
            st_b.write_bytes(full2[:20])
            maya._stage_meta_path(st_b).write_text(json.dumps(maya._stage_identity(m1, fb), sort_keys=True), encoding="utf-8")
            def finish_a(_m, _shards, missing, _urls):
                self.assertEqual(missing, [st_a])
                st_a.write_bytes(full)
            with mock.patch.object(maya.shutil, "which", return_value="/usr/bin/curl"), \
                 mock.patch.object(maya.shutil, "disk_usage", return_value=SimpleNamespace(free=10 ** 12)), \
                 mock.patch.object(maya, "rotational", return_value=False), \
                 mock.patch.object(maya, "file_incomplete", side_effect=lambda _m, p, **_kw: None if Path(p).is_file() and Path(p).read_bytes() in (full, full2) else "short"), \
                 mock.patch.object(maya, "fetch_files", side_effect=finish_a), \
                 mock.patch.object(maya, "revision_fallback", side_effect=lambda _m, _ms, urls, _t: urls), \
                 mock.patch.object(maya, "say", lambda *args: None), \
                 mock.patch.object(maya, "ok", lambda *args: None), \
                 mock.patch.object(maya, "warn", lambda *args: None):
                self.assertTrue(maya.offer_download(SimpleNamespace(yes=True, download_model=True), "r9", d, [fa, fb], m1))
            self.assertEqual(fa.read_bytes(), full)
            self.assertEqual(fb.read_bytes(), full2)
            self.assertFalse((d / ".maya-partial").exists())

    def test_v1246_round9_neighbour_part_done_preserved_and_part_named_target(self):
        """R8 #19: curl success and digest failure never delete neighbouring .part/.done files (including linked part 2),
        and a .part-named target stages under .maya-stage without sidecar collision."""
        import hashlib

        p1_bytes = b"PART1-WEIGHTS-0123456789" * 6
        p2_bytes = b"PART2-AT-DOT-PART-TARGET" * 4
        m_two = {
            "about": "mm", "repo": "example/mm", "revision": "main", "folder": "",
            "files": {"part1.gguf": len(p1_bytes), "part2.gguf": len(p2_bytes)},
            "sha256": {"part1.gguf": hashlib.sha256(p1_bytes).hexdigest(), "part2.gguf": hashlib.sha256(p2_bytes).hexdigest()},
            "download_gb": (len(p1_bytes) + len(p2_bytes)) / 1e9,
        }
        for bad_sha in (False, True):
            with tempfile.TemporaryDirectory() as td:
                base = Path(td)
                d_mod, vol = base / "mod", base / "vol"
                d_mod.mkdir()
                vol.mkdir()
                l1, l2 = d_mod / "part1.gguf", d_mod / "part2.gguf"
                tgt1, tgt2 = vol / "weights.gguf", vol / "weights.gguf.part"
                done_neighbour = vol / "weights.gguf.done"
                l1.symlink_to(tgt1)
                l2.symlink_to(tgt2)
                tgt2.write_bytes(p2_bytes)
                done_neighbour.write_text("user-done", encoding="utf-8")
                def fake_curl(_m, _shards, missing, _urls):
                    Path(missing[0]).write_bytes((b"B" * len(p1_bytes)) if bad_sha else p1_bytes)
                with mock.patch.object(maya.shutil, "which", return_value="/usr/bin/curl"), \
                     mock.patch.object(maya.shutil, "disk_usage", return_value=SimpleNamespace(free=10 ** 12)), \
                     mock.patch.object(maya, "rotational", return_value=False), \
                     mock.patch.object(maya, "file_incomplete", side_effect=lambda _m, p, **_kw: None if Path(p).is_file() and Path(p).stat().st_size in (len(p1_bytes), len(p2_bytes)) else "missing"), \
                     mock.patch.object(maya, "fetch_files", side_effect=fake_curl), \
                     mock.patch.object(maya, "revision_fallback", side_effect=lambda _m, _ms, urls, _t: urls), \
                     mock.patch.object(maya, "say", lambda *args: None), \
                     mock.patch.object(maya, "ok", lambda *args: None), \
                     mock.patch.object(maya, "warn", lambda *args: None):
                    if bad_sha:
                        with self.assertRaises(SystemExit):
                            maya.offer_download(SimpleNamespace(yes=True, download_model=True), "mm", d_mod, [l1, l2], m_two)
                    else:
                        self.assertTrue(maya.offer_download(SimpleNamespace(yes=True, download_model=True), "mm", d_mod, [l1, l2], m_two))
                        self.assertEqual(tgt1.read_bytes(), p1_bytes)
                self.assertEqual(tgt2.read_bytes(), p2_bytes)
                self.assertEqual(done_neighbour.read_text(encoding="utf-8"), "user-done")
                self.assertFalse((vol / ".maya-partial").exists())

        # Downloading a target literally named weights.gguf.part stages as weights.gguf.part.maya-stage
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            tgt = d / "weights.gguf.part"
            _, stage_p, _ = maya._download_target_info(tgt)
            self.assertEqual(stage_p, d / ".maya-partial" / "weights.gguf.part.maya-stage")

    def test_v1246_round9_cross_device_stage_dir_refused_before_transfer(self):
        """R8 #12: cross-drive, dangling, or regular-file .maya-partial is refused before transfer; same-drive link passes."""
        import hashlib

        xs_m = maya.nemochonk_entry("maya-xs")
        xs_name = next(iter(xs_m["files"]))
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            home, vol_b, stage_a, stage_b = base / "home", base / "vol_b", base / "stage_a", base / "stage_b"
            for p in (home, vol_b, stage_a, stage_b):
                p.mkdir()
            link = home / xs_name
            link.symlink_to(vol_b / "weights.gguf")
            (vol_b / ".maya-partial").symlink_to(stage_a)
            disks = {str(home): 1, str(stage_a): 1, str(vol_b): 2, str(stage_b): 2}
            frees = {1: 12e9, 2: 40e9}
            def usage(p):
                return SimpleNamespace(free=frees[disks[str(Path(p).resolve())]])
            with mock.patch.object(maya, "disk_of", lambda p: disks[str(Path(p).resolve())]), \
                 mock.patch.object(maya.shutil, "disk_usage", usage), \
                 mock.patch.object(maya, "fetch_files", side_effect=AssertionError("must not fetch")), \
                 mock.patch.object(maya.S, "download", side_effect=AssertionError("must not download")), \
                 mock.patch.object(maya, "file_incomplete", return_value="missing"), \
                 mock.patch.object(maya, "say", lambda *args: None):
                with self.assertRaises(SystemExit):
                    maya._compute_and_check_download_space(home, [link], [link], xs_m, use_curl=True, report=False)
                # Same-drive redirected stage succeeds
                (vol_b / ".maya-partial").unlink()
                (vol_b / ".maya-partial").symlink_to(stage_b)
                rem, _free, linked = maya._compute_and_check_download_space(home, [link], [link], xs_m, use_curl=True, report=False)
                self.assertAlmostEqual(rem, xs_m["files"][xs_name] / 1e9, places=6)
                self.assertIn(str(stage_b.resolve()), linked)
                # Dangling .maya-partial refused
                (vol_b / ".maya-partial").unlink()
                (vol_b / ".maya-partial").symlink_to(base / "nonexistent")
                with self.assertRaises(SystemExit):
                    maya._compute_and_check_download_space(home, [link], [link], xs_m, use_curl=True, report=False)
                # Regular file .maya-partial refused
                (vol_b / ".maya-partial").unlink()
                (vol_b / ".maya-partial").write_text("not-a-dir", encoding="utf-8")
                with self.assertRaises(SystemExit):
                    maya._compute_and_check_download_space(home, [link], [link], xs_m, use_curl=True, report=False)

    def test_v1246_round9_interactive_consent_rechecks_space_after_answer(self):
        """R8 #15: dropping free space while the fresh interactive prompt is open refuses transfer before either client runs."""
        vm = maya.nemochonk_vision_model()
        with tempfile.TemporaryDirectory() as td:
            vdir = Path(td)
            vfiles = [vdir / n for n in vm["files"]]
            free_now = [7_000_000_000]
            asks = []
            def fake_ask(prompt, *_args):
                asks.append(prompt)
                free_now[0] = 3_000_000_000
                return "y"
            for use_curl in (True, False):
                free_now[0] = 7_000_000_000
                asks.clear()
                with mock.patch.object(maya.shutil, "which", return_value="/usr/bin/curl" if use_curl else None), \
                     mock.patch.object(maya.shutil, "disk_usage", side_effect=lambda _p: SimpleNamespace(free=free_now[0])), \
                     mock.patch.object(maya, "rotational", return_value=False), \
                     mock.patch.object(maya, "ask", side_effect=fake_ask), \
                     mock.patch.object(maya, "fetch_files", side_effect=AssertionError("must not call curl")), \
                     mock.patch.object(maya.S, "download", side_effect=AssertionError("must not call Python")), \
                     mock.patch.object(maya, "revision_fallback", side_effect=AssertionError("must fail space recheck first")), \
                     mock.patch.object(maya, "say", lambda *args: None), \
                     mock.patch.object(maya, "warn", lambda *args: None):
                    with self.assertRaises(SystemExit):
                        maya.offer_download(SimpleNamespace(yes=False, download_model=False), "the vision file", vdir, vfiles, vm)
                self.assertEqual(len(asks), 1)
                self.assertNotIn("with these commands", asks[0])

    def test_v1246_round9_curl_loop_distinct_sizes_same_basename(self):
        """R8 #16: real _fetch_files loop handles distinct target sizes sharing basename weights.gguf (and matching
        another shard's logical name) with zero delete/requeue loops."""
        import hashlib

        b1 = b"FIRST-LARGE-TARGET-" * 256
        b2 = b"SECOND-SMALL-TGT-" * 64
        m_same = {
            "about": "same", "repo": "example/same", "revision": "main", "folder": "",
            "files": {"part1.gguf": len(b1), "part2.gguf": len(b2)},
            "sha256": {"part1.gguf": hashlib.sha256(b1).hexdigest(), "part2.gguf": hashlib.sha256(b2).hexdigest()},
            "download_gb": (len(b1) + len(b2)) / 1e9,
        }
        for target_names in (("weights.gguf", "weights.gguf"), ("part2.gguf", "part2.gguf")):
            with tempfile.TemporaryDirectory() as td:
                base = Path(td)
                d_mod, one, two = base / "mod", base / "one", base / "two"
                for p in (d_mod, one, two):
                    p.mkdir()
                l1, l2 = d_mod / "part1.gguf", d_mod / "part2.gguf"
                t1, t2 = one / target_names[0], two / target_names[1]
                l1.symlink_to(t1)
                l2.symlink_to(t2)
                calls = []
                def fake_popen(cmd, **_kw):
                    out_p = Path(cmd[cmd.index("-o") + 1])
                    calls.append(out_p)
                    out_p.write_bytes(b1 if one in out_p.parents else b2)
                    proc = mock.Mock()
                    proc.poll.return_value = 0
                    proc.communicate.return_value = (b"", b"")
                    return proc
                with mock.patch.object(maya.shutil, "which", return_value="/usr/bin/curl"), \
                     mock.patch.object(maya.shutil, "disk_usage", return_value=SimpleNamespace(free=10 ** 12)), \
                     mock.patch.object(maya, "rotational", return_value=False), \
                     mock.patch.object(maya.subprocess, "Popen", side_effect=fake_popen), \
                     mock.patch.object(maya.time, "sleep", lambda _s: None), \
                     mock.patch.object(maya.S, "progress", lambda *args: None), \
                     mock.patch.object(maya, "revision_fallback", side_effect=lambda _m, _ms, urls, _t: urls), \
                     mock.patch.object(maya, "say", lambda *args: None), \
                     mock.patch.object(maya, "ok", lambda *args: None), \
                     mock.patch.object(maya, "warn", lambda *args: None):
                    self.assertTrue(maya.offer_download(SimpleNamespace(yes=True, download_model=True), "same", d_mod, [l1, l2], m_same))
                self.assertEqual(len(calls), 2)
                self.assertEqual(t1.read_bytes(), b1)
                self.assertEqual(t2.read_bytes(), b2)

    def test_v1246_round9_custom_vision_preflight_and_all_dangling_flat_layout(self):
        """R8 #21 & #22: usable local/saved custom projector skips unused official vision budget on 32 GB free,
        and a flat directory holding only a dangling official link preserves the flat link path."""
        xs_m = maya.nemochonk_entry("maya-xs")
        xs_name = xs_m["gguf"]
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            root, models_root = base / "root", base / "models"
            tier_dir = models_root / maya.NEMOCHONK / "Maya-XS"
            root.mkdir()
            tier_dir.mkdir(parents=True)
            custom_mm = tier_dir / "custom-mmproj.gguf"
            custom_mm.write_bytes(b"CUSTOM-MMPROJ")
            fake_exe = base / "maya-nemochonk"
            fake_exe.write_bytes(b"EXE")
            pc = {"backend": "cuda", "gpus": [{"index": 0, "name": "RTX 4060", "vram_gb": 8.0}]}
            def make_args(no_vision=False):
                return SimpleNamespace(
                    nemochonk_quant="maya-xs", model=maya.NEMOCHONK, model_dir=None, models_dir=str(models_root),
                    backend="cuda", yes=True, download_model=True, check=False, kv=None, drafting=None, parallel=None,
                    no_vision=no_vision, rebuild=False, context=32768, mixed_gpus=None,
                )
            # Custom projector present in tier dir -> 32 GB free fits 28.44 + 3 = 31.44 GB (no unused 3.34 GB official reserve)
            seen_preflights = []
            with mock.patch.object(maya, "ROOT", root), \
                 mock.patch.object(maya, "check_pc", return_value=pc), \
                 mock.patch.object(maya.S, "is_wsl", return_value=False), \
                 mock.patch.object(maya.shutil, "disk_usage", return_value=SimpleNamespace(free=32_000_000_000)), \
                 mock.patch.object(maya, "rotational", return_value=False), \
                 mock.patch.object(maya, "check_build_disk_space", lambda *args: None), \
                 mock.patch.object(maya, "NEMOCHONK_EXE", fake_exe), \
                 mock.patch.object(maya, "preflight_download", side_effect=lambda _a, q, _d, _s, _m, exe=None: seen_preflights.append(q) or True), \
                 mock.patch.object(maya, "tools_step", side_effect=RuntimeError("reached-tools")), \
                 mock.patch.object(maya, "step", lambda *args: None), \
                 mock.patch.object(maya, "ok", lambda *args: None), \
                 mock.patch.object(maya, "say", lambda *args: None):
                with self.assertRaisesRegex(RuntimeError, "reached-tools"):
                    maya.set_up_nemochonk(make_args(no_vision=False), {})
            self.assertEqual(len(seen_preflights), 1)
            self.assertNotIn("the vision file", seen_preflights)

            # Saved custom projector also avoids official vision reserve; saved official missing projector still fails at 32 GB
            custom_other = models_root / maya.NEMOCHONK / "custom-dir" / "saved-custom-mmproj.gguf"
            custom_other.parent.mkdir(parents=True, exist_ok=True)
            custom_other.write_bytes(b"SAVED-CUSTOM")
            custom_mm.unlink()
            seen_preflights.clear()
            prev_custom = {"installer": {"family": "nemochonk", "nemochonk_quant": "maya-xs"}, "args": ["--mmproj", str(custom_other)]}
            with mock.patch.object(maya, "ROOT", root), \
                 mock.patch.object(maya, "check_pc", return_value=pc), \
                 mock.patch.object(maya.S, "is_wsl", return_value=False), \
                 mock.patch.object(maya.shutil, "disk_usage", return_value=SimpleNamespace(free=32_000_000_000)), \
                 mock.patch.object(maya, "rotational", return_value=False), \
                 mock.patch.object(maya, "check_build_disk_space", lambda *args: None), \
                 mock.patch.object(maya, "NEMOCHONK_EXE", fake_exe), \
                 mock.patch.object(maya, "preflight_download", side_effect=lambda _a, q, _d, _s, _m, exe=None: seen_preflights.append(q) or True), \
                 mock.patch.object(maya, "tools_step", side_effect=RuntimeError("reached-tools")), \
                 mock.patch.object(maya, "step", lambda *args: None), \
                 mock.patch.object(maya, "ok", lambda *args: None), \
                 mock.patch.object(maya, "say", lambda *args: None):
                with self.assertRaisesRegex(RuntimeError, "reached-tools"):
                    maya.set_up_nemochonk(make_args(no_vision=False), prev_custom)
            self.assertEqual(len(seen_preflights), 1)
            self.assertNotIn("the vision file", seen_preflights)

            vm = maya.nemochonk_vision_model()
            saved_off = models_root / maya.NEMOCHONK / vm["folder"] / next(iter(vm["files"]))
            saved_off.parent.mkdir(parents=True, exist_ok=True)
            saved_off.write_bytes(b"SHORT-OFFICIAL")
            prev_off = {"installer": {"family": "nemochonk", "nemochonk_quant": "maya-xs"}, "args": ["--mmproj", str(saved_off)]}
            with mock.patch.object(maya, "ROOT", root), \
                 mock.patch.object(maya, "check_pc", return_value=pc), \
                 mock.patch.object(maya.S, "is_wsl", return_value=False), \
                 mock.patch.object(maya.shutil, "disk_usage", return_value=SimpleNamespace(free=32_000_000_000)), \
                 mock.patch.object(maya, "rotational", return_value=False), \
                 mock.patch.object(maya, "check_build_disk_space", lambda *args: None), \
                 mock.patch.object(maya, "NEMOCHONK_EXE", fake_exe), \
                 mock.patch.object(maya, "tools_step", side_effect=AssertionError("must fail preflight")), \
                 mock.patch.object(maya, "step", lambda *args: None), \
                 mock.patch.object(maya, "ok", lambda *args: None), \
                 mock.patch.object(maya, "say", lambda *args: None):
                with self.assertRaises(SystemExit):
                    maya.set_up_nemochonk(make_args(no_vision=False), prev_off)

        # #22) Flat directory with only a dangling symlink keeps the flat symlink path through full setup_nemochonk
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            root, models_root, target_vol = base / "root", base / "models", base / "target_vol"
            flat_dir = models_root / maya.NEMOCHONK
            for p in (root, flat_dir, target_vol):
                p.mkdir(parents=True)
            flat_link = flat_dir / xs_name
            target_file = target_vol / xs_name
            flat_link.symlink_to(target_file)
            self.assertEqual(maya._nemochonk_official_shard_dir(flat_dir, xs_m), flat_dir)
            fake_exe = base / "maya-nemochonk"
            fake_exe.write_bytes(b"EXE")
            pc = {"backend": "cuda", "gpus": [{"index": 0, "name": "RTX 4060", "vram_gb": 8.0}]}
            a_flat = SimpleNamespace(
                nemochonk_quant="maya-xs", model=maya.NEMOCHONK, model_dir=None, models_dir=str(models_root),
                backend="cuda", yes=True, download_model=True, check=False, kv=None, drafting=None, parallel=None,
                no_vision=True, rebuild=False, context=32768, mixed_gpus=None,
            )
            saved_gguf = []
            def fake_offer(_a, _q, d_arg, missing_arg, _m):
                self.assertEqual(d_arg, flat_dir)
                self.assertEqual(missing_arg, [flat_link])
                target_file.write_bytes(b"GOOD")
                return True
            with mock.patch.object(maya, "ROOT", root), \
                 mock.patch.object(maya, "check_pc", return_value=pc), \
                 mock.patch.object(maya.S, "is_wsl", return_value=False), \
                 mock.patch.object(maya.shutil, "disk_usage", return_value=SimpleNamespace(free=10 ** 12)), \
                 mock.patch.object(maya, "rotational", return_value=False), \
                 mock.patch.object(maya, "check_build_disk_space", lambda *args: None), \
                 mock.patch.object(maya, "NEMOCHONK_EXE", fake_exe), \
                 mock.patch.object(maya, "tools_step", return_value=None), \
                 mock.patch.object(maya, "build_step", return_value={"build": "ok"}), \
                 mock.patch.object(maya, "mixed_builds", lambda *args: None), \
                 mock.patch.object(maya, "offer_download", side_effect=fake_offer), \
                 mock.patch.object(maya, "sha256_checked", return_value=True), \
                 mock.patch.object(maya, "nemochonk_tokenizer_step", return_value=base / "tok"), \
                 mock.patch.object(maya, "write_config_nemochonk", side_effect=lambda _a, _pc, _meta, gguf, *rest: saved_gguf.append(gguf) or (base / "cfg.json")), \
                 mock.patch.object(maya, "ablate_step", lambda *args: None), \
                 mock.patch.object(maya, "step", lambda *args: None), \
                 mock.patch.object(maya, "ok", lambda *args: None), \
                 mock.patch.object(maya, "say", lambda *args: None):
                maya.set_up_nemochonk(a_flat, {})
            self.assertEqual(saved_gguf, [flat_link])
            self.assertTrue(flat_link.is_symlink())
            self.assertEqual(target_file.read_bytes(), b"GOOD")

    def test_v1246_round9_python_oversized_part_recovery(self):
        """R8 #23: real S.download recovers from an oversized .maya-partial/<name>.part while preserving neighbouring
        final_dest.part, and exact-length damaged .part is removed after post-download verification fails."""
        import hashlib
        import io

        good = b"PY-RECOVERED-OK-" * 8
        m_py = {
            "about": "py", "repo": "example/py", "revision": "main", "folder": "",
            "files": {"f.gguf": len(good)}, "sha256": {"f.gguf": hashlib.sha256(good).hexdigest()},
            "download_gb": len(good) / 1e9,
        }
        class _FakeResp(io.BytesIO):
            def __init__(self, body, status=200, headers=None):
                super().__init__(body)
                self.status = status
                self.headers = headers or {}
            def __enter__(self):
                return self
            def __exit__(self, *args):
                self.close()
        def fake_urlopen(req, timeout=60):
            if req.get_method() == "HEAD":
                return _FakeResp(b"", headers={"Content-Length": str(len(good))})
            return _FakeResp(good, status=200, headers={"Content-Length": str(len(good))})
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            f = d / "f.gguf"
            f.write_bytes(b"USER-ORIG")
            neighbour = d / "f.gguf.part"
            neighbour.write_bytes(b"USER-NEIGHBOUR-PART")
            st_part = d / ".maya-partial" / "f.gguf.part"
            st_part.parent.mkdir()
            st_part.write_bytes(b"O" * (len(good) + 50))
            maya._stage_meta_path(d / ".maya-partial" / "f.gguf").write_text(
                json.dumps(maya._stage_identity(m_py, f), sort_keys=True), encoding="utf-8"
            )
            with mock.patch.object(maya.shutil, "which", return_value=None), \
                 mock.patch.object(maya.shutil, "disk_usage", return_value=SimpleNamespace(free=10 ** 12)), \
                 mock.patch.object(maya, "rotational", return_value=False), \
                 mock.patch.object(maya.S.urllib.request, "urlopen", side_effect=fake_urlopen), \
                 mock.patch.object(maya.S, "progress", lambda *args: None), \
                 mock.patch.object(maya.S, "ok", lambda *args: None), \
                 mock.patch.object(maya, "revision_fallback", side_effect=lambda _m, _ms, urls, _t: urls), \
                 mock.patch.object(maya, "say", lambda *args: None), \
                 mock.patch.object(maya, "ok", lambda *args: None), \
                 mock.patch.object(maya, "warn", lambda *args: None):
                self.assertTrue(maya.offer_download(SimpleNamespace(yes=True, download_model=True), "py", d, [f], m_py))
            self.assertEqual(f.read_bytes(), good)
            self.assertEqual(neighbour.read_bytes(), b"USER-NEIGHBOUR-PART")
            self.assertFalse((d / ".maya-partial").exists())

            # Exact-length damaged .part promotes inside .maya-partial, fails verification, cleans stage, preserves f
            f.write_bytes(b"USER-ORIG-2")
            st_part.parent.mkdir()
            st_part.write_bytes(b"X" * len(good))
            maya._stage_meta_path(d / ".maya-partial" / "f.gguf").write_text(
                json.dumps(maya._stage_identity(m_py, f), sort_keys=True), encoding="utf-8"
            )
            with mock.patch.object(maya.shutil, "which", return_value=None), \
                 mock.patch.object(maya.shutil, "disk_usage", return_value=SimpleNamespace(free=10 ** 12)), \
                 mock.patch.object(maya, "rotational", return_value=False), \
                 mock.patch.object(maya.S.urllib.request, "urlopen", side_effect=fake_urlopen), \
                 mock.patch.object(maya.S, "progress", lambda *args: None), \
                 mock.patch.object(maya.S, "ok", lambda *args: None), \
                 mock.patch.object(maya, "file_incomplete", return_value="bad gguf header"), \
                 mock.patch.object(maya, "revision_fallback", side_effect=lambda _m, _ms, urls, _t: urls), \
                 mock.patch.object(maya, "say", lambda *args: None), \
                 mock.patch.object(maya, "ok", lambda *args: None), \
                 mock.patch.object(maya, "warn", lambda *args: None):
                with self.assertRaises(SystemExit):
                    maya.offer_download(SimpleNamespace(yes=True, download_model=True), "py", d, [f], m_py)
            self.assertEqual(f.read_bytes(), b"USER-ORIG-2")
            self.assertEqual(neighbour.read_bytes(), b"USER-NEIGHBOUR-PART")
            self.assertFalse((d / ".maya-partial").exists())

    def test_v1246_round10_file_supplied_during_prompt_preserved_on_bad_digest(self):
        """R9 #24: equal-length wrong-digest file supplied while Step 5 or Step 7 prompt is open triggers zero
        downloads and is never unlinked."""
        import contextlib
        import hashlib

        good_w = b"WEIGHTS-GOOD-R10-" * 8
        bad_w = b"WEIGHTS-BAD!-R10-" * 8
        good_v = b"VISION-GOOD-R10--" * 8
        bad_v = b"VISION-BAD!-R10--" * 8
        self.assertEqual(len(good_w), len(bad_w))
        self.assertEqual(len(good_v), len(bad_v))
        m_w = {
            "about": "w", "repo": "example/w", "revision": "revw", "folder": "Maya-XS",
            "gguf": "w.gguf", "files": {"w.gguf": len(good_w)},
            "sha256": {"w.gguf": hashlib.sha256(good_w).hexdigest()},
            "download_gb": len(good_w) / 1e9,
        }
        m_v = {
            "about": "v", "repo": "example/v", "revision": "revv", "folder": "vision",
            "files": {"mmproj-v.gguf": len(good_v)},
            "sha256": {"mmproj-v.gguf": hashlib.sha256(good_v).hexdigest()},
            "download_gb": len(good_v) / 1e9,
        }
        for case in ("weights", "vision"):
            with tempfile.TemporaryDirectory() as td:
                base = Path(td)
                root, models_root = base / "root", base / "models"
                root.mkdir()
                tier_dir = models_root / maya.NEMOCHONK / "Maya-XS"
                tier_dir.mkdir(parents=True)
                fake_exe = base / "maya-nemochonk"
                fake_exe.write_bytes(b"EXE")
                pc = {"backend": "cuda", "gpus": [{"index": 0, "name": "RTX 4060", "vram_gb": 8.0}]}
                a = SimpleNamespace(
                    nemochonk_quant="maya-xs", model=maya.NEMOCHONK,
                    model_dir=str(tier_dir) if case == "vision" else None,
                    models_dir=str(models_root), backend="cuda", yes=False, download_model=False,
                    check=False, kv=None, drafting=None, parallel=None, no_vision=False,
                    rebuild=False, context=32768, mixed_gpus=None,
                )
                if case == "vision":
                    (tier_dir / "w.gguf").write_bytes(good_w)
                    target = tier_dir / "vision" / "mmproj-v.gguf"
                    payload = bad_v
                else:
                    target = tier_dir / "w.gguf"
                    payload = bad_w
                asked = []
                def fake_ask(prompt, *_args, **_kw):
                    asked.append(prompt)
                    if (case == "vision" and "Download about" in prompt) or (case == "weights" and "after building" in prompt):
                        target.parent.mkdir(parents=True, exist_ok=True)
                        target.write_bytes(payload)
                    return "y"
                with contextlib.ExitStack() as st:
                    for p in (
                        mock.patch.object(maya, "ROOT", root),
                        mock.patch.object(maya, "check_pc", return_value=pc),
                        mock.patch.object(maya.S, "is_wsl", return_value=False),
                        mock.patch.object(maya, "nemochonk_published", return_value=True),
                        mock.patch.object(maya, "nemochonk_entry", return_value=m_w),
                        mock.patch.object(maya, "nemochonk_vision_model", return_value=m_v),
                        mock.patch.object(maya, "check_build_disk_space", lambda *args: None),
                        mock.patch.object(maya, "tools_step", return_value=base),
                        mock.patch.object(maya, "build_step", return_value={}),
                        mock.patch.object(maya, "NEMOCHONK_EXE", fake_exe),
                        mock.patch.object(maya, "nemochonk_engine_flags", return_value={"--mmproj"}),
                        mock.patch.object(maya, "nemochonk_tokenizer_step", return_value=base),
                        mock.patch.object(maya, "file_incomplete", side_effect=lambda mm, p, **_kw: None if Path(p).is_file() and Path(p).stat().st_size == list(mm["files"].values())[0] else "missing"),
                        mock.patch.object(maya.shutil, "which", return_value="/usr/bin/curl"),
                        mock.patch.object(maya.shutil, "disk_usage", return_value=SimpleNamespace(free=10 ** 12)),
                        mock.patch.object(maya, "rotational", return_value=False),
                        mock.patch.object(maya, "ask", side_effect=fake_ask),
                        mock.patch.object(maya, "fetch_files", side_effect=AssertionError("must not fetch")),
                        mock.patch.object(maya.S, "download", side_effect=AssertionError("must not download")),
                        mock.patch.object(maya, "revision_fallback", side_effect=lambda _m, _ms, urls, _t: urls),
                        mock.patch.object(maya, "step", lambda *args: None),
                        mock.patch.object(maya, "ok", lambda *args: None),
                        mock.patch.object(maya, "warn", lambda *args: None),
                        mock.patch.object(maya, "say", lambda *args: None),
                    ):
                        st.enter_context(p)
                    with self.assertRaises(SystemExit):
                        maya.set_up_nemochonk(a, {})
                self.assertTrue(asked)
                self.assertEqual(target.read_bytes(), payload, case)

    def test_v1246_round10_stage_dir_parent_alias_and_shared_collision_refused(self):
        """R9 #25: .maya-partial symlinked to final parent or shared between two colliding targets is refused;
        a distinct same-drive symlinked .maya-partial succeeds while preserving neighbours."""
        import hashlib

        good = b"ALIAS-GUARD-R10-" * 8
        m_one = {
            "about": "a", "repo": "example/a", "revision": "r1", "folder": "",
            "files": {"weights.gguf": len(good)},
            "sha256": {"weights.gguf": hashlib.sha256(good).hexdigest()},
            "download_gb": len(good) / 1e9,
        }
        m_pair = {
            "about": "p", "repo": "example/p", "revision": "r1", "folder": "",
            "files": {"weights.gguf": len(good)},
            "sha256": {"weights.gguf": hashlib.sha256(good).hexdigest()},
            "download_gb": (len(good) * 2) / 1e9,
        }
        # 1) .maya-partial -> . refused on both success and bad-digest paths; target and neighbours preserved
        for bad_digest in (False, True):
            with tempfile.TemporaryDirectory() as td:
                d = Path(td)
                tgt = d / "weights.gguf"
                tgt.write_bytes(b"ORIG")
                np_part = d / "weights.gguf.part"
                np_done = d / "weights.gguf.done"
                np_part.write_bytes(b"KEEP-PART")
                np_done.write_bytes(b"KEEP-DONE")
                (d / ".maya-partial").symlink_to(".")
                def fake_fetch(_m, _sh, missing, _u):
                    Path(missing[0]).write_bytes((b"X" * len(good)) if bad_digest else good)
                with mock.patch.object(maya.shutil, "which", return_value="/usr/bin/curl"), \
                     mock.patch.object(maya.shutil, "disk_usage", return_value=SimpleNamespace(free=10 ** 12)), \
                     mock.patch.object(maya, "rotational", return_value=False), \
                     mock.patch.object(maya, "fetch_files", side_effect=fake_fetch), \
                     mock.patch.object(maya, "say", lambda *args: None), \
                     mock.patch.object(maya, "ok", lambda *args: None), \
                     mock.patch.object(maya, "warn", lambda *args: None):
                    with self.assertRaises(SystemExit):
                        maya.offer_download(SimpleNamespace(yes=True, download_model=True), "a", d, [tgt], m_one)
                self.assertEqual(tgt.read_bytes(), b"ORIG")
                self.assertEqual(np_part.read_bytes(), b"KEEP-PART")
                self.assertEqual(np_done.read_bytes(), b"KEEP-DONE")

        # 2) Two target folders redirecting .maya-partial to one shared folder with same basename collide and fail
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            d1, d2, shared = base / "d1", base / "d2", base / "shared"
            for p in (d1, d2, shared):
                p.mkdir()
            (d1 / ".maya-partial").symlink_to(shared)
            (d2 / ".maya-partial").symlink_to(shared)
            s1, s2 = d1 / "weights.gguf", d2 / "weights.gguf"
            with mock.patch.object(maya.shutil, "which", return_value="/usr/bin/curl"), \
                 mock.patch.object(maya.shutil, "disk_usage", return_value=SimpleNamespace(free=10 ** 12)), \
                 mock.patch.object(maya, "rotational", return_value=False), \
                 mock.patch.object(maya, "fetch_files", side_effect=AssertionError("must not fetch")), \
                 mock.patch.object(maya, "say", lambda *args: None):
                with self.assertRaises(SystemExit):
                    maya.offer_download(SimpleNamespace(yes=True, download_model=True), "p", d1, [s1, s2], m_pair)

        # 3) Control: distinct same-drive .maya-partial symlink succeeds and target dir itself is not rmtree'd
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            d, distinct = base / "d", base / "distinct_stage"
            d.mkdir()
            distinct.mkdir()
            (d / ".maya-partial").symlink_to(distinct)
            tgt = d / "weights.gguf"
            np_part = d / "weights.gguf.part"
            np_part.write_bytes(b"KEEP-PART")
            def ok_fetch(_m, _sh, missing, _u):
                Path(missing[0]).write_bytes(good)
            with mock.patch.object(maya.shutil, "which", return_value="/usr/bin/curl"), \
                 mock.patch.object(maya.shutil, "disk_usage", return_value=SimpleNamespace(free=10 ** 12)), \
                 mock.patch.object(maya, "rotational", return_value=False), \
                 mock.patch.object(maya, "fetch_files", side_effect=ok_fetch), \
                 mock.patch.object(maya, "revision_fallback", side_effect=lambda _m, _ms, urls, _t: urls), \
                 mock.patch.object(maya, "say", lambda *args: None), \
                 mock.patch.object(maya, "ok", lambda *args: None), \
                 mock.patch.object(maya, "warn", lambda *args: None):
                self.assertTrue(maya.offer_download(SimpleNamespace(yes=True, download_model=True), "a", d, [tgt], m_one))
            self.assertEqual(tgt.read_bytes(), good)
            self.assertEqual(np_part.read_bytes(), b"KEEP-PART")
            self.assertTrue(distinct.is_dir())
            self.assertTrue((d / ".maya-partial").is_symlink())
            self.assertEqual(list(distinct.iterdir()), [])

    def test_v1246_round10_symlinked_stage_files_refused(self):
        """R9 #26: symlinked payload, .part, dangling symlink, or .maya-meta inside .maya-partial/ are refused
        before resume credit and before transfer, while user final model symlinks remain supported."""
        import hashlib

        good = b"SYMLINK-GUARD-R10" * 8
        m_s = {
            "about": "s", "repo": "example/s", "revision": "r1", "folder": "",
            "files": {"weights.gguf": len(good)},
            "sha256": {"weights.gguf": hashlib.sha256(good).hexdigest()},
            "download_gb": len(good) / 1e9,
        }
        for kind in ("payload", "part", "done", "dangling", "meta"):
            with tempfile.TemporaryDirectory() as td:
                base = Path(td)
                d, outside = base / "d", base / "outside"
                d.mkdir()
                outside.mkdir()
                ext = outside / "target.bin"
                ext.write_bytes(b"EXT-ORIG")
                st_dir = d / ".maya-partial"
                st_dir.mkdir()
                tgt = d / "weights.gguf"
                if kind == "payload":
                    (st_dir / "weights.gguf").symlink_to(ext)
                elif kind == "part":
                    (st_dir / "weights.gguf.part").symlink_to(ext)
                elif kind == "done":
                    (st_dir / "weights.gguf.done").symlink_to(ext)
                elif kind == "dangling":
                    (st_dir / "weights.gguf.part").symlink_to(outside / "missing.bin")
                else:
                    (st_dir / "weights.gguf.maya-meta").symlink_to(ext)
                with mock.patch.object(maya.shutil, "which", return_value="/usr/bin/curl" if kind != "part" else None), \
                     mock.patch.object(maya.shutil, "disk_usage", return_value=SimpleNamespace(free=10 ** 12)), \
                     mock.patch.object(maya, "rotational", return_value=False), \
                     mock.patch.object(maya, "fetch_files", side_effect=AssertionError("must not fetch")), \
                     mock.patch.object(maya.S, "download", side_effect=AssertionError("must not download")), \
                     mock.patch.object(maya, "say", lambda *args: None):
                    with self.assertRaises(SystemExit, msg=kind):
                        maya._compute_and_check_download_space(d, [tgt], [tgt], m_s, use_curl=(kind != "part"), report=False)
                    with self.assertRaises(SystemExit, msg=kind):
                        maya.offer_download(SimpleNamespace(yes=True, download_model=True), "s", d, [tgt], m_s)
                self.assertEqual(ext.read_bytes(), b"EXT-ORIG", kind)

        # Control: final model symlink with normal .maya-partial/ continues to work
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            d1, d2 = base / "d1", base / "d2"
            d1.mkdir()
            d2.mkdir()
            real_tgt = d2 / "weights.gguf"
            link = d1 / "weights.gguf"
            link.symlink_to(real_tgt)
            def ok_fetch(_m, _sh, missing, _u):
                Path(missing[0]).write_bytes(good)
            with mock.patch.object(maya.shutil, "which", return_value="/usr/bin/curl"), \
                 mock.patch.object(maya.shutil, "disk_usage", return_value=SimpleNamespace(free=10 ** 12)), \
                 mock.patch.object(maya, "rotational", return_value=False), \
                 mock.patch.object(maya, "fetch_files", side_effect=ok_fetch), \
                 mock.patch.object(maya, "revision_fallback", side_effect=lambda _m, _ms, urls, _t: urls), \
                 mock.patch.object(maya, "say", lambda *args: None), \
                 mock.patch.object(maya, "ok", lambda *args: None), \
                 mock.patch.object(maya, "warn", lambda *args: None):
                self.assertTrue(maya.offer_download(SimpleNamespace(yes=True, download_model=True), "s", d1, [link], m_s))
            self.assertEqual(real_tgt.read_bytes(), good)
            self.assertTrue(link.is_symlink())
            self.assertFalse((d2 / ".maya-partial").exists())

    def test_v1246_round10_nemochonk_prunes_verified_stages_and_preserves_on_mismatch(self):
        """R9 #27: Step 5 and Step 7 prune matching owned stages for all verified parts (including partial and
        zero-download paths), preserve unrelated stages, and keep stages on final digest mismatch."""
        import contextlib
        import hashlib

        p1_b = b"PART1-VERIFIED-R10" * 8
        p2_b = b"PART2-VERIFIED-R10" * 8
        vis_b = b"VISION-VERIFIED-R10" * 8
        m_two = {
            "about": "two", "repo": "example/two", "revision": "r2", "folder": "Maya-M",
            "gguf": "p1.gguf",
            "files": {"p1.gguf": len(p1_b), "p2.gguf": len(p2_b)},
            "sha256": {
                "p1.gguf": hashlib.sha256(p1_b).hexdigest(),
                "p2.gguf": hashlib.sha256(p2_b).hexdigest(),
            },
            "download_gb": (len(p1_b) + len(p2_b)) / 1e9,
        }
        m_vis = {
            "about": "vis", "repo": "example/vis", "revision": "rv", "folder": "vision",
            "files": {"mmproj-v.gguf": len(vis_b)},
            "sha256": {"mmproj-v.gguf": hashlib.sha256(vis_b).hexdigest()},
            "download_gb": len(vis_b) / 1e9,
        }
        def write_owned_stage(final_path: Path, mm: dict, body: bytes):
            _, st, _ = maya._download_target_info(final_path)
            st.parent.mkdir(parents=True, exist_ok=True)
            st.write_bytes(body)
            maya._stage_meta_path(st).write_text(json.dumps(maya._stage_identity(mm, final_path), sort_keys=True), encoding="utf-8")
            return st

        for mode in ("partial", "complete", "mismatch"):
            with tempfile.TemporaryDirectory() as td:
                base = Path(td)
                root, models_root = base / "root", base / "models"
                root.mkdir()
                m_dir = models_root / maya.NEMOCHONK / "Maya-M"
                v_dir = models_root / maya.NEMOCHONK / "vision"
                m_dir.mkdir(parents=True)
                v_dir.mkdir(parents=True)
                fake_exe = base / "maya-nemochonk"
                fake_exe.write_bytes(b"EXE")
                pc = {"backend": "cuda", "gpus": [{"index": 0, "name": "RTX 4060", "vram_gb": 8.0}]}
                a = SimpleNamespace(
                    nemochonk_quant="maya-m", model=maya.NEMOCHONK, model_dir=None, models_dir=str(models_root),
                    backend="cuda", yes=True, download_model=True, check=False, kv=None, drafting=None,
                    parallel=None, no_vision=False, rebuild=False, context=32768, mixed_gpus=None,
                )
                f1, f2, fv = m_dir / "p1.gguf", m_dir / "p2.gguf", v_dir / "mmproj-v.gguf"
                f1.write_bytes((b"Z" * len(p1_b)) if mode == "mismatch" else p1_b)
                if mode != "partial":
                    f2.write_bytes(p2_b)
                fv.write_bytes(vis_b)
                st1 = write_owned_stage(f1, m_two, p1_b[:20])
                st2 = write_owned_stage(f2, m_two, p2_b[:20])
                stv = write_owned_stage(fv, m_vis, vis_b[:20])
                unrel = m_dir / ".maya-partial" / "other.bin"
                unrel.write_bytes(b"KEEP-OTHER")
                def fake_fetch(_m, _sh, missing, _u):
                    Path(missing[0]).write_bytes(p2_b)
                with contextlib.ExitStack() as st:
                    for p in (
                        mock.patch.object(maya, "ROOT", root),
                        mock.patch.object(maya, "check_pc", return_value=pc),
                        mock.patch.object(maya.S, "is_wsl", return_value=False),
                        mock.patch.object(maya, "nemochonk_published", return_value=True),
                        mock.patch.object(maya, "nemochonk_entry", return_value=m_two),
                        mock.patch.object(maya, "nemochonk_vision_model", return_value=m_vis),
                        mock.patch.object(maya, "check_build_disk_space", lambda *args: None),
                        mock.patch.object(maya, "tools_step", return_value=base),
                        mock.patch.object(maya, "build_step", return_value={}),
                        mock.patch.object(maya, "NEMOCHONK_EXE", fake_exe),
                        mock.patch.object(maya, "nemochonk_engine_flags", return_value={"--mmproj"}),
                        mock.patch.object(maya, "nemochonk_tokenizer_step", return_value=base),
                        mock.patch.object(maya, "write_run_script", return_value=root / "run.sh"),
                        mock.patch.object(maya, "ablate_step", lambda *args: None),
                        mock.patch.object(maya, "file_incomplete", side_effect=lambda mm, p, **_kw: None if Path(p).is_file() and Path(p).stat().st_size == mm["files"][Path(p).name] else "missing"),
                        mock.patch.object(maya.shutil, "which", return_value="/usr/bin/curl"),
                        mock.patch.object(maya.shutil, "disk_usage", return_value=SimpleNamespace(free=10 ** 12)),
                        mock.patch.object(maya, "rotational", return_value=False),
                        mock.patch.object(maya, "fetch_files", side_effect=fake_fetch),
                        mock.patch.object(maya, "revision_fallback", side_effect=lambda _m, _ms, urls, _t: urls),
                        mock.patch.object(maya, "step", lambda *args: None),
                        mock.patch.object(maya, "ok", lambda *args: None),
                        mock.patch.object(maya, "warn", lambda *args: None),
                        mock.patch.object(maya, "say", lambda *args: None),
                    ):
                        st.enter_context(p)
                    if mode == "mismatch":
                        with self.assertRaises(SystemExit):
                            maya.set_up_nemochonk(a, {})
                        self.assertTrue(st1.exists())
                        self.assertTrue(st2.exists())
                        self.assertTrue(stv.exists())
                    else:
                        maya.set_up_nemochonk(a, {})
                        self.assertFalse(st1.exists(), mode)
                        self.assertFalse(st2.exists(), mode)
                        self.assertFalse(stv.exists(), mode)
                        self.assertFalse((v_dir / ".maya-partial").exists(), mode)
                self.assertEqual(unrel.read_bytes(), b"KEEP-OTHER", mode)

    def test_v1246_round10_unlabelled_stage_zero_credit_and_manifest_switch_transfers(self):
        """R9 #28: unlabelled staged files get 0 resume credit and are quarantined into .maya-partial/.unlabelled/
        before fresh transfer; manifest-switch stages get 0 credit and are cleared for both curl and Python."""
        import hashlib

        full = b"UNLABELLED-R10-PAYLOAD" * 8
        m_new = {
            "about": "new", "repo": "example/new", "revision": "r2", "folder": "",
            "files": {"a.gguf": len(full)},
            "sha256": {"a.gguf": hashlib.sha256(full).hexdigest()},
            "download_gb": len(full) / 1e9,
        }
        m_old = {
            "about": "old", "repo": "example/old", "revision": "r1", "folder": "",
            "files": {"a.gguf": len(full)},
            "sha256": {"a.gguf": hashlib.sha256(b"OLD-" + full[4:]).hexdigest()},
            "download_gb": len(full) / 1e9,
        }
        for use_curl in (True, False):
            # 1) Unlabelled stage: 0 credit + quarantined intact before fresh download
            with tempfile.TemporaryDirectory() as td:
                d = Path(td)
                f = d / "a.gguf"
                st = d / ".maya-partial" / "a.gguf"
                st.parent.mkdir()
                unk_path = st if use_curl else st.with_name(st.name + ".part")
                unk_path.write_bytes(b"UNKNOWN-PREFIX-" * 4)
                self.assertEqual(maya._download_file_need_bytes(m_new, f, use_curl=use_curl), len(full))
                rem, _, _ = maya._compute_and_check_download_space(d, [f], [f], m_new, use_curl=use_curl, report=False)
                self.assertAlmostEqual(rem, len(full) / 1e9, places=9)
                def fresh_curl(_m, _sh, missing, _u):
                    self.assertFalse(Path(missing[0]).exists())
                    Path(missing[0]).write_bytes(full)
                def fresh_py(_url, dst, headers=None):
                    dst = Path(dst)
                    self.assertFalse(dst.with_name(dst.name + ".part").exists())
                    dst.write_bytes(full)
                with mock.patch.object(maya.shutil, "which", return_value="/usr/bin/curl" if use_curl else None), \
                     mock.patch.object(maya.shutil, "disk_usage", return_value=SimpleNamespace(free=10 ** 12)), \
                     mock.patch.object(maya, "rotational", return_value=False), \
                     mock.patch.object(maya, "fetch_files", side_effect=fresh_curl), \
                     mock.patch.object(maya.S, "download", side_effect=fresh_py), \
                     mock.patch.object(maya, "revision_fallback", side_effect=lambda _m, _ms, urls, _t: urls), \
                     mock.patch.object(maya, "say", lambda *args: None), \
                     mock.patch.object(maya, "ok", lambda *args: None), \
                     mock.patch.object(maya, "warn", lambda *args: None):
                    self.assertTrue(maya.offer_download(SimpleNamespace(yes=True, download_model=True), "new", d, [f], m_new))
                self.assertEqual(f.read_bytes(), full)
                qfile = st.parent / ".unlabelled" / unk_path.name
                self.assertEqual(qfile.read_bytes(), b"UNKNOWN-PREFIX-" * 4)

            # 2) Manifest switch (mismatched .maya-meta): 0 credit + old stage cleared + fresh transfer succeeds
            with tempfile.TemporaryDirectory() as td:
                d = Path(td)
                f = d / "a.gguf"
                st = d / ".maya-partial" / "a.gguf"
                st.parent.mkdir()
                old_path = st if use_curl else st.with_name(st.name + ".part")
                old_path.write_bytes(b"OLD-BYTES-" * 5)
                maya._stage_meta_path(st).write_text(json.dumps(maya._stage_identity(m_old, f), sort_keys=True), encoding="utf-8")
                self.assertEqual(maya._download_file_need_bytes(m_new, f, use_curl=use_curl), len(full))
                def switch_curl(_m, _sh, missing, _u):
                    self.assertFalse(Path(missing[0]).exists())
                    Path(missing[0]).write_bytes(full)
                def switch_py(_url, dst, headers=None):
                    dst = Path(dst)
                    self.assertFalse(dst.with_name(dst.name + ".part").exists())
                    dst.write_bytes(full)
                with mock.patch.object(maya.shutil, "which", return_value="/usr/bin/curl" if use_curl else None), \
                     mock.patch.object(maya.shutil, "disk_usage", return_value=SimpleNamespace(free=10 ** 12)), \
                     mock.patch.object(maya, "rotational", return_value=False), \
                     mock.patch.object(maya, "fetch_files", side_effect=switch_curl), \
                     mock.patch.object(maya.S, "download", side_effect=switch_py), \
                     mock.patch.object(maya, "revision_fallback", side_effect=lambda _m, _ms, urls, _t: urls), \
                     mock.patch.object(maya, "say", lambda *args: None), \
                     mock.patch.object(maya, "ok", lambda *args: None), \
                     mock.patch.object(maya, "warn", lambda *args: None):
                    self.assertTrue(maya.offer_download(SimpleNamespace(yes=True, download_model=True), "new", d, [f], m_new))
                self.assertEqual(f.read_bytes(), full)
                self.assertFalse((d / ".maya-partial").exists())

    def test_v1246_round10_qwen4_stage_aware_space_checks(self):
        """R9 #29: preflight_qwen4_before_build and qwen4_files_step credit matching .maya-partial/ curl stages
        for both total need and multi-group also_gb, and reject when curl is absent or free space is too low."""
        import os

        part_size = 24_719_106_144
        engram_size = 2_000_000_000
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            p1 = d / "UD-Q4_K_XL" / "p1.gguf"
            eng = d / "engram" / "table.gguf"
            st1 = p1.parent / ".maya-partial" / p1.name
            st_eng = eng.parent / ".maya-partial" / eng.name
            st1.parent.mkdir(parents=True)
            st_eng.parent.mkdir(parents=True)
            st1.write_bytes(b"C")
            st_eng.write_bytes(b"E")
            w1 = SimpleNamespace(role="part", local=p1, hub="UD-Q4_K_XL/p1.gguf",
                                 pin=SimpleNamespace(repo="example/q4", revision="r1", size=part_size, sha256="a" * 64))
            w2 = SimpleNamespace(role="table", local=eng, hub="engram/table.gguf",
                                 pin=SimpleNamespace(repo="example/q4", revision="r1", size=engram_size, sha256="b" * 64))
            plan = {
                "name": "UD-Q4_K_XL", "format": "gguf", "table_type": "Q8_0",
                "wants": [w1, w2], "notes": [], "first": p1,
            }
            m1_id = {"repo": "example/q4", "revision": "r1", "name": p1.name, "size": part_size, "sha256": "a" * 64}
            m2_id = {"repo": "example/q4", "revision": "r1", "name": eng.name, "size": engram_size, "sha256": "b" * 64}
            maya._stage_meta_path(st1).write_text(json.dumps(m1_id, sort_keys=True), encoding="utf-8")
            maya._stage_meta_path(st_eng).write_text(json.dumps(m2_id, sort_keys=True), encoding="utf-8")
            real_stat = os.stat
            def fake_stat_stage(self_path, *args, **kw):
                st = real_stat(self_path, *args, **kw)
                if self_path == st1:
                    return SimpleNamespace(st_size=20_000_000_000, st_mode=st.st_mode, st_mtime_ns=st.st_mtime_ns,
                                           st_ino=st.st_ino, st_dev=st.st_dev)
                if self_path == st_eng:
                    return SimpleNamespace(st_size=1_500_000_000, st_mode=st.st_mode, st_mtime_ns=st.st_mtime_ns,
                                           st_ino=st.st_ino, st_dev=st.st_dev)
                return st
            opts = {"table": "Q8_0", "mtp": "none", "vision": "off", "drafting": "off"}
            a = SimpleNamespace(yes=True, download_model=True, rebuild=False)
            seen_also = []
            def capture_preflight(_a, _what, _folder, _files, m):
                if "also_gb" in m:
                    seen_also.append(m["also_gb"])
                return True
            with mock.patch.object(maya.Q4S, "plan", return_value=plan), \
                 mock.patch.object(maya.Q4S, "stale_part", return_value=None), \
                 mock.patch.object(maya, "check_build_disk_space", lambda *args: None), \
                 mock.patch.object(maya, "file_incomplete", return_value="missing"), \
                 mock.patch.object(Path, "stat", fake_stat_stage), \
                 mock.patch.object(maya, "preflight_download", side_effect=capture_preflight), \
                 mock.patch.object(maya, "offer_download", return_value=False), \
                 mock.patch.object(maya, "step", lambda *args: None), \
                 mock.patch.object(maya, "say", lambda *args: None):
                # Total remaining = 4.719106144 + 0.5 = 5.219106144 GB (+ 3 GB spare = 8.219106144 GB)
                with mock.patch.object(maya.shutil, "which", return_value="/usr/bin/curl"), \
                     mock.patch.object(maya.shutil, "disk_usage", return_value=SimpleNamespace(free=10_000_000_000)):
                    self.assertTrue(maya.preflight_qwen4_before_build(a, {}, "ud-q4_k_xl", d, opts, "cuda"))
                    self.assertIsNone(maya.qwen4_files_step(a, {}, "ud-q4_k_xl", d, opts, frozenset(), "cuda"))
                self.assertEqual(len(seen_also), 1)
                self.assertAlmostEqual(seen_also[0], 0.5, places=6)
                # Below threshold (7.5 GB < 8.219 GB): both fail
                with mock.patch.object(maya.shutil, "which", return_value="/usr/bin/curl"), \
                     mock.patch.object(maya.shutil, "disk_usage", return_value=SimpleNamespace(free=7_500_000_000)):
                    with self.assertRaises(SystemExit):
                        maya.preflight_qwen4_before_build(a, {}, "ud-q4_k_xl", d, opts, "cuda")
                    with self.assertRaises(SystemExit):
                        maya.qwen4_files_step(a, {}, "ud-q4_k_xl", d, opts, frozenset(), "cuda")
                # Curl absent: curl stage gets 0 credit, so 10 GB free fails
                with mock.patch.object(maya.shutil, "which", return_value=None), \
                     mock.patch.object(maya.shutil, "disk_usage", return_value=SimpleNamespace(free=10_000_000_000)):
                    with self.assertRaises(SystemExit):
                        maya.preflight_qwen4_before_build(a, {}, "ud-q4_k_xl", d, opts, "cuda")
                    with self.assertRaises(SystemExit):
                        maya.qwen4_files_step(a, {}, "ud-q4_k_xl", d, opts, frozenset(), "cuda")

    def test_v1246_round10_dangling_and_disappeared_custom_mmproj(self):
        """R9 #30: dangling custom-mmproj.gguf symlink is ignored during discovery; a valid custom projector that
        disappears before Step 7 falls back cleanly to the official vision offer without FileNotFoundError."""
        import contextlib
        import hashlib

        w_b = b"WEIGHTS-R10-MM-" * 8
        v_b = b"OFFICIAL-VIS-R10" * 8
        m_w = {
            "about": "w", "repo": "example/w", "revision": "rw", "folder": "Maya-XS",
            "gguf": "w.gguf", "files": {"w.gguf": len(w_b)},
            "sha256": {"w.gguf": hashlib.sha256(w_b).hexdigest()},
            "download_gb": len(w_b) / 1e9,
        }
        m_v = {
            "about": "v", "repo": "example/v", "revision": "rv", "folder": "vision",
            "files": {"mmproj-v.gguf": len(v_b)},
            "sha256": {"mmproj-v.gguf": hashlib.sha256(v_b).hexdigest()},
            "download_gb": len(v_b) / 1e9,
        }
        # 1) Dangling custom-mmproj.gguf symlink skipped by discovery and resolver
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            d = base / maya.NEMOCHONK
            tier = d / "Maya-XS"
            tier.mkdir(parents=True)
            (tier / "custom-mmproj.gguf").symlink_to(base / "missing-mmproj.gguf")
            _, found_mm = maya.nemochonk_find_gguf_and_mmproj(d, "maya-xs")
            self.assertIsNone(found_mm)
            self.assertIsNone(maya._resolve_nemochonk_local_mmproj(SimpleNamespace(no_vision=False, model_dir=None), d, "maya-xs", [], m_v))

        # 2) Valid custom projector present at preflight, removed during build -> Step 7 warns and offers official
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            root, models_root = base / "root", base / "models"
            root.mkdir()
            tier = models_root / maya.NEMOCHONK / "Maya-XS"
            tier.mkdir(parents=True)
            (tier / "w.gguf").write_bytes(w_b)
            custom_mm = tier / "custom-mmproj.gguf"
            custom_mm.write_bytes(b"CUSTOM-OK")
            fake_exe = base / "maya-nemochonk"
            fake_exe.write_bytes(b"EXE")
            pc = {"backend": "cuda", "gpus": [{"index": 0, "name": "RTX 4060", "vram_gb": 8.0}]}
            a = SimpleNamespace(
                nemochonk_quant="maya-xs", model=maya.NEMOCHONK, model_dir=None, models_dir=str(models_root),
                backend="cuda", yes=True, download_model=True, check=False, kv=None, drafting=None,
                parallel=None, no_vision=False, rebuild=False, context=32768, mixed_gpus=None,
            )
            offered = []
            warns = []
            def remove_during_build(*_args):
                custom_mm.unlink()
                return {}
            def fake_offer(_a, what, vdir, fetch, _mm):
                offered.append((what, [p.name for p in fetch]))
                for p in fetch:
                    p.parent.mkdir(parents=True, exist_ok=True)
                    p.write_bytes(v_b)
                return True
            with contextlib.ExitStack() as st:
                for p in (
                    mock.patch.object(maya, "ROOT", root),
                    mock.patch.object(maya, "check_pc", return_value=pc),
                    mock.patch.object(maya.S, "is_wsl", return_value=False),
                    mock.patch.object(maya, "nemochonk_published", return_value=True),
                    mock.patch.object(maya, "nemochonk_entry", return_value=m_w),
                    mock.patch.object(maya, "nemochonk_vision_model", return_value=m_v),
                    mock.patch.object(maya, "check_build_disk_space", lambda *args: None),
                    mock.patch.object(maya, "tools_step", return_value=base),
                    mock.patch.object(maya, "build_step", side_effect=remove_during_build),
                    mock.patch.object(maya, "NEMOCHONK_EXE", fake_exe),
                    mock.patch.object(maya, "nemochonk_engine_flags", return_value={"--mmproj"}),
                    mock.patch.object(maya, "nemochonk_tokenizer_step", return_value=base),
                    mock.patch.object(maya, "offer_download", side_effect=fake_offer),
                    mock.patch.object(maya, "write_run_script", return_value=root / "run.sh"),
                    mock.patch.object(maya, "ablate_step", lambda *args: None),
                    mock.patch.object(maya, "step", lambda *args: None),
                    mock.patch.object(maya, "ok", lambda *args: None),
                    mock.patch.object(maya, "warn", side_effect=warns.append),
                    mock.patch.object(maya, "say", lambda *args: None),
                ):
                    st.enter_context(p)
                cfg_path = maya.set_up_nemochonk(a, {})
            self.assertEqual(offered, [("the vision file", ["mmproj-v.gguf"])])
            self.assertTrue(any("no longer available" in w for w in warns))
            saved = json.loads(cfg_path.read_text(encoding="utf-8"))
            self.assertTrue(saved["args"][saved["args"].index("--mmproj") + 1].endswith("mmproj-v.gguf"))

    def test_v1246_round11_aliased_shard_final_destination_refused(self):
        """R10 #31: distinct shard names resolving to the same final file are refused before any transfer
        for both curl and Python, including when Step 5 passes only the missing subset via _all_shards."""
        import hashlib

        p1_b = b"GOOD-PART-ONE-R11" * 10
        p2_b = b"NEW-PART-TWO-R11" * 6
        m_two = {
            "about": "two", "repo": "example/two", "revision": "r1", "folder": "",
            "files": {"p1.gguf": len(p1_b), "p2.gguf": len(p2_b)},
            "sha256": {
                "p1.gguf": hashlib.sha256(p1_b).hexdigest(),
                "p2.gguf": hashlib.sha256(p2_b).hexdigest(),
            },
            "download_gb": (len(p1_b) + len(p2_b)) / 1e9,
        }
        for use_curl in (True, False):
            with tempfile.TemporaryDirectory() as td:
                d = Path(td)
                p1 = d / "p1.gguf"
                p2 = d / "p2.gguf"
                p1.write_bytes(p1_b)
                p2.symlink_to(p1)
                m_sub = {**m_two, "_all_shards": [p1, p2]}
                with mock.patch.object(maya.shutil, "which", return_value="/usr/bin/curl" if use_curl else None), \
                     mock.patch.object(maya.shutil, "disk_usage", return_value=SimpleNamespace(free=10 ** 12)), \
                     mock.patch.object(maya, "rotational", return_value=False), \
                     mock.patch.object(maya, "fetch_files", side_effect=AssertionError("must not fetch")), \
                     mock.patch.object(maya.S, "download", side_effect=AssertionError("must not download")), \
                     mock.patch.object(maya, "say", lambda *args: None):
                    with self.assertRaises(SystemExit):
                        maya._compute_and_check_download_space(d, [p2], [p2], m_sub, use_curl=use_curl, report=False)
                    with self.assertRaises(SystemExit):
                        maya.offer_download(SimpleNamespace(yes=True, download_model=True), "two", d, [p2], m_sub)
                self.assertEqual(p1.read_bytes(), p1_b)
                self.assertTrue(p2.is_symlink())

    def test_v1246_round11_verified_cache_symlink_and_dir_preserved(self):
        """R10 #32: symlinked .maya-verified.json is never truncated/written, a directory named .maya-verified.json
        with a sentinel file is never recursively deleted, and ordinary staged transfers leave no .maya-partial/."""
        import hashlib

        good = b"VERIFIED-CACHE-R11" * 8
        want = hashlib.sha256(good).hexdigest()
        m_one = {
            "about": "c", "repo": "example/c", "revision": "r1", "folder": "",
            "files": {"weights.gguf": len(good)}, "sha256": {"weights.gguf": want},
            "download_gb": len(good) / 1e9,
        }
        # 1) Symlinked VERIFIED file outside and inside staging is never modified
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            d, outside = base / "d", base / "outside"
            d.mkdir()
            outside.mkdir()
            ext = outside / "keep.txt"
            ext.write_text("NOT-JSON-KEEP", encoding="utf-8")
            (d / maya.VERIFIED).symlink_to(ext)
            f = d / "weights.gguf"
            f.write_bytes(good)
            with mock.patch.object(maya, "say", lambda *args: None):
                self.assertTrue(maya.sha256_checked(f, want))
            self.assertEqual(ext.read_text(encoding="utf-8"), "NOT-JSON-KEEP")
            st_dir = d / ".maya-partial"
            st_dir.mkdir()
            (st_dir / maya.VERIFIED).symlink_to(ext)
            f.unlink()
            def ok_fetch(_m, _sh, missing, _u):
                Path(missing[0]).write_bytes(good)
            with mock.patch.object(maya.shutil, "which", return_value="/usr/bin/curl"), \
                 mock.patch.object(maya.shutil, "disk_usage", return_value=SimpleNamespace(free=10 ** 12)), \
                 mock.patch.object(maya, "rotational", return_value=False), \
                 mock.patch.object(maya, "fetch_files", side_effect=ok_fetch), \
                 mock.patch.object(maya, "revision_fallback", side_effect=lambda _m, _ms, urls, _t: urls), \
                 mock.patch.object(maya, "say", lambda *args: None), \
                 mock.patch.object(maya, "ok", lambda *args: None), \
                 mock.patch.object(maya, "warn", lambda *args: None):
                self.assertTrue(maya.offer_download(SimpleNamespace(yes=True, download_model=True), "c", d, [f], m_one))
            self.assertEqual(ext.read_text(encoding="utf-8"), "NOT-JSON-KEEP")
            self.assertEqual(f.read_bytes(), good)

        # 2) Directory named .maya-verified.json containing a sentinel file survives cleanup
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            st_dir = d / ".maya-partial"
            vdir = st_dir / maya.VERIFIED
            vdir.mkdir(parents=True)
            sentinel = vdir / "sentinel.txt"
            sentinel.write_text("KEEP-SENTINEL", encoding="utf-8")
            f = d / "weights.gguf"
            def ok_fetch2(_m, _sh, missing, _u):
                Path(missing[0]).write_bytes(good)
            with mock.patch.object(maya.shutil, "which", return_value="/usr/bin/curl"), \
                 mock.patch.object(maya.shutil, "disk_usage", return_value=SimpleNamespace(free=10 ** 12)), \
                 mock.patch.object(maya, "rotational", return_value=False), \
                 mock.patch.object(maya, "fetch_files", side_effect=ok_fetch2), \
                 mock.patch.object(maya, "revision_fallback", side_effect=lambda _m, _ms, urls, _t: urls), \
                 mock.patch.object(maya, "say", lambda *args: None), \
                 mock.patch.object(maya, "ok", lambda *args: None), \
                 mock.patch.object(maya, "warn", lambda *args: None):
                self.assertTrue(maya.offer_download(SimpleNamespace(yes=True, download_model=True), "c", d, [f], m_one))
            self.assertEqual(sentinel.read_text(encoding="utf-8"), "KEEP-SENTINEL")
            self.assertEqual(f.read_bytes(), good)

        # 3) Ordinary successful transfer writes no VERIFIED inside staging and removes .maya-partial/
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            f = d / "weights.gguf"
            def ok_fetch3(_m, _sh, missing, _u):
                Path(missing[0]).write_bytes(good)
            with mock.patch.object(maya.shutil, "which", return_value="/usr/bin/curl"), \
                 mock.patch.object(maya.shutil, "disk_usage", return_value=SimpleNamespace(free=10 ** 12)), \
                 mock.patch.object(maya, "rotational", return_value=False), \
                 mock.patch.object(maya, "fetch_files", side_effect=ok_fetch3), \
                 mock.patch.object(maya, "revision_fallback", side_effect=lambda _m, _ms, urls, _t: urls), \
                 mock.patch.object(maya, "say", lambda *args: None), \
                 mock.patch.object(maya, "ok", lambda *args: None), \
                 mock.patch.object(maya, "warn", lambda *args: None):
                self.assertTrue(maya.offer_download(SimpleNamespace(yes=True, download_model=True), "c", d, [f], m_one))
            self.assertEqual(f.read_bytes(), good)
            self.assertFalse((d / ".maya-partial").exists())

    def test_v1246_round11_hardlinked_stage_files_refused(self):
        """R10 #33: hard-linked curl payload or Python .part inside .maya-partial/ is refused before credit
        and before transfer, preserving the external hard-linked backup copy."""
        import hashlib
        import os

        good = b"HARDLINK-GUARD-R11" * 8
        m_h = {
            "about": "h", "repo": "example/h", "revision": "r1", "folder": "",
            "files": {"weights.gguf": len(good)},
            "sha256": {"weights.gguf": hashlib.sha256(good).hexdigest()},
            "download_gb": len(good) / 1e9,
        }
        for use_curl in (True, False):
            with tempfile.TemporaryDirectory() as td:
                base = Path(td)
                d, backup = base / "d", base / "backup"
                d.mkdir()
                backup.mkdir()
                st = d / ".maya-partial" / "weights.gguf"
                st.parent.mkdir()
                src = st if use_curl else st.with_name(st.name + ".part")
                src.write_bytes(b"ORIG-PREFIX")
                ext = backup / "copy.bin"
                os.link(src, ext)
                tgt = d / "weights.gguf"
                maya._stage_meta_path(st).write_text(json.dumps(maya._stage_identity(m_h, tgt), sort_keys=True), encoding="utf-8")
                with mock.patch.object(maya.shutil, "which", return_value="/usr/bin/curl" if use_curl else None), \
                     mock.patch.object(maya.shutil, "disk_usage", return_value=SimpleNamespace(free=10 ** 12)), \
                     mock.patch.object(maya, "rotational", return_value=False), \
                     mock.patch.object(maya, "fetch_files", side_effect=AssertionError("must not fetch")), \
                     mock.patch.object(maya.S, "download", side_effect=AssertionError("must not download")), \
                     mock.patch.object(maya, "say", lambda *args: None):
                    with self.assertRaises(SystemExit):
                        maya._compute_and_check_download_space(d, [tgt], [tgt], m_h, use_curl=use_curl, report=False)
                    with self.assertRaises(SystemExit):
                        maya.offer_download(SimpleNamespace(yes=True, download_model=True), "h", d, [tgt], m_h)
                self.assertEqual(ext.read_bytes(), b"ORIG-PREFIX")

    def test_v1246_round11_qwen4_cleanup_verified_only_and_per_device_space(self):
        """R10 #34 & #35: Qwen4 keeps declined optional stage files, prunes already-complete verified stages,
        and checks free space per device instead of charging linked shards to the model root drive."""
        import hashlib
        import os

        p1_b = b"Q4-PART1-OK-R11" * 8
        mm_b = b"Q4-MMPROJ-OPT-R11" * 8
        p1_sha = hashlib.sha256(p1_b).hexdigest()
        mm_sha = hashlib.sha256(mm_b).hexdigest()
        # 1) #34: declined optional vision keeps its stage; already-complete verified part 1 prunes its stage
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            p1 = d / "UD-Q4_K_XL" / "p1.gguf"
            mm = d / "mmproj-F16.gguf"
            p1.parent.mkdir(parents=True)
            p1.write_bytes(p1_b)
            w1 = SimpleNamespace(role="part", local=p1, hub="UD-Q4_K_XL/p1.gguf",
                                 pin=SimpleNamespace(repo="example/q4", revision="r1", size=len(p1_b), sha256=p1_sha))
            w_mm = SimpleNamespace(role="mmproj", local=mm, hub="mmproj-F16.gguf",
                                   pin=SimpleNamespace(repo="example/q4", revision="r1", size=len(mm_b), sha256=mm_sha))
            plan = {
                "name": "UD-Q4_K_XL", "format": "gguf", "table_type": "Q8_0",
                "wants": [w1, w_mm], "mmproj": w_mm, "notes": [], "first": p1,
            }
            st_p1 = p1.parent / ".maya-partial" / p1.name
            st_mm = mm.parent / ".maya-partial" / mm.name
            st_p1.parent.mkdir(parents=True)
            st_mm.parent.mkdir(parents=True)
            st_p1.write_bytes(p1_b[:16])
            st_mm.write_bytes(mm_b[:24])
            id1 = {"repo": "example/q4", "revision": "r1", "name": p1.name, "size": len(p1_b), "sha256": p1_sha}
            id_mm = {"repo": "example/q4", "revision": "r1", "name": mm.name, "size": len(mm_b), "sha256": mm_sha}
            maya._stage_meta_path(st_p1).write_text(json.dumps(id1, sort_keys=True), encoding="utf-8")
            maya._stage_meta_path(st_mm).write_text(json.dumps(id_mm, sort_keys=True), encoding="utf-8")
            opts = {"table": "Q8_0", "mtp": "none", "vision": "F16", "drafting": "off"}
            a = SimpleNamespace(yes=True, download_model=True, rebuild=False)
            with mock.patch.object(maya.Q4S, "plan", return_value=plan), \
                 mock.patch.object(maya.Q4S, "stale_part", return_value=None), \
                 mock.patch.object(maya, "offer_download", return_value=False), \
                 mock.patch.object(maya.QD, "detect", return_value=SimpleNamespace(kind=maya.QD.QWEN4MOE)), \
                 mock.patch.object(maya, "rotational", return_value=False), \
                 mock.patch.object(maya.shutil, "which", return_value="/usr/bin/curl"), \
                 mock.patch.object(maya.shutil, "disk_usage", return_value=SimpleNamespace(free=10 ** 12)), \
                 mock.patch.object(maya, "step", lambda *args: None), \
                 mock.patch.object(maya, "say", lambda *args: None), \
                 mock.patch.object(maya, "ok", lambda *args: None), \
                 mock.patch.object(maya, "warn", lambda *args: None):
                out_p = maya.qwen4_files_step(a, {}, "ud-q4_k_xl", d, opts, frozenset(), "cuda")
            self.assertIsNotNone(out_p)
            self.assertFalse(st_p1.exists())
            self.assertEqual(st_mm.read_bytes(), mm_b[:24])

        # 2) #35: linked part 1 on drive B (20 GB curl stage, 10 GB free) passes when drive A has 4 GB free
        part_size = 24_719_106_144
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            home, vol_b = base / "home", base / "vol_b"
            qdir = home / "UD-Q4_K_XL"
            qdir.mkdir(parents=True)
            vol_b.mkdir()
            real_p1 = vol_b / "p1.gguf"
            link_p1 = qdir / "p1.gguf"
            link_p1.symlink_to(real_p1)
            st1 = vol_b / ".maya-partial" / "p1.gguf"
            st1.parent.mkdir()
            st1.write_bytes(b"C")
            maya._stage_meta_path(st1).write_text(
                json.dumps({"repo": "example/q4", "revision": "r1", "name": "p1.gguf", "size": part_size, "sha256": "a" * 64}, sort_keys=True),
                encoding="utf-8",
            )
            w1 = SimpleNamespace(role="part", local=link_p1, hub="UD-Q4_K_XL/p1.gguf",
                                 pin=SimpleNamespace(repo="example/q4", revision="r1", size=part_size, sha256="a" * 64))
            plan = {"name": "UD-Q4_K_XL", "format": "gguf", "table_type": "Q8_0", "wants": [w1], "notes": [], "first": link_p1}
            opts = {"table": "Q8_0", "mtp": "none", "vision": "off", "drafting": "off"}
            a = SimpleNamespace(yes=True, download_model=True, rebuild=False)
            real_stat = os.stat
            def fake_stat(self_path, *args, **kw):
                st = real_stat(self_path, *args, **kw)
                if self_path == st1:
                    return SimpleNamespace(st_size=20_000_000_000, st_mode=st.st_mode, st_mtime_ns=st.st_mtime_ns,
                                           st_ino=st.st_ino, st_dev=st.st_dev)
                return st
            def fake_disk(p):
                rp = str(Path(p).resolve())
                return 2 if rp.startswith(str(vol_b.resolve())) else 1
            for free_a, free_b, should_pass in ((4e9, 10e9, True), (4e9, 7e9, False)):
                frees = {1: free_a, 2: free_b}
                with mock.patch.object(maya.Q4S, "plan", return_value=plan), \
                     mock.patch.object(maya.Q4S, "stale_part", return_value=None), \
                     mock.patch.object(maya, "check_build_disk_space", lambda *args: None), \
                     mock.patch.object(maya, "file_incomplete", return_value="missing"), \
                     mock.patch.object(maya, "disk_of", side_effect=fake_disk), \
                     mock.patch.object(maya.shutil, "disk_usage", side_effect=lambda p: SimpleNamespace(free=frees[fake_disk(p)])), \
                     mock.patch.object(maya.shutil, "which", return_value="/usr/bin/curl"), \
                     mock.patch.object(Path, "stat", fake_stat), \
                     mock.patch.object(maya, "preflight_download", return_value=True), \
                     mock.patch.object(maya, "step", lambda *args: None), \
                     mock.patch.object(maya, "say", lambda *args: None):
                    if should_pass:
                        self.assertTrue(maya.preflight_qwen4_before_build(a, {}, "ud-q4_k_xl", home, opts, "cuda"))
                    else:
                        with self.assertRaises(SystemExit):
                            maya.preflight_qwen4_before_build(a, {}, "ud-q4_k_xl", home, opts, "cuda")

    def test_v1246_round11_unlabelled_symlink_quarantine_and_optional_prune_perm_error(self):
        """R10 #36 & #37: .maya-partial/.unlabelled -> .. is refused leaving prefix intact and final absent;
        PermissionError during optional post-verification pruning warns without aborting setup."""
        import contextlib
        import hashlib

        full = b"QUARANTINE-R11-" * 8
        m_q = {
            "about": "q", "repo": "example/q", "revision": "r1", "folder": "Maya-XS",
            "gguf": "w.gguf", "files": {"w.gguf": len(full)},
            "sha256": {"w.gguf": hashlib.sha256(full).hexdigest()},
            "download_gb": len(full) / 1e9,
        }
        # 1) #36: .maya-partial/.unlabelled -> .. refused (with revision check and network stubbed per #48)
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            f = d / "w.gguf"
            st = d / ".maya-partial" / "w.gguf"
            st.parent.mkdir()
            st.write_bytes(b"UNKNOWN-BYTES")
            (st.parent / ".unlabelled").symlink_to("..")
            fail_msgs = []
            def capture_fail(msg, hint=""):
                fail_msgs.append(f"{msg} | {hint}")
                raise SystemExit(1)
            with mock.patch.object(maya.shutil, "which", return_value="/usr/bin/curl"), \
                 mock.patch.object(maya.shutil, "disk_usage", return_value=SimpleNamespace(free=10 ** 12)), \
                 mock.patch.object(maya, "rotational", return_value=False), \
                 mock.patch.object(maya, "revision_fallback", side_effect=lambda _m, _ms, urls, _t: urls), \
                 mock.patch.object(maya.S.urllib.request, "urlopen", side_effect=AssertionError("no live HTTP")), \
                 mock.patch.object(maya, "fetch_files", side_effect=AssertionError("must not fetch")), \
                 mock.patch.object(maya, "fail", side_effect=capture_fail), \
                 mock.patch.object(maya, "say", lambda *args: None):
                with self.assertRaises(SystemExit):
                    maya.offer_download(SimpleNamespace(yes=True, download_model=True), "q", d, [f], m_q)
            self.assertTrue(any("holding folder" in msg or ".unlabelled" in msg for msg in fail_msgs), fail_msgs)
            self.assertFalse(f.exists())
            self.assertEqual(st.read_bytes(), b"UNKNOWN-BYTES")

        # 2) #37: PermissionError during optional _prune_verified_stages warns and finishes setup cleanly
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            root, models_root = base / "root", base / "models"
            root.mkdir()
            tier = models_root / maya.NEMOCHONK / "Maya-XS"
            tier.mkdir(parents=True)
            f = tier / "w.gguf"
            f.write_bytes(full)
            st = tier / ".maya-partial" / "w.gguf"
            st.parent.mkdir()
            st.write_bytes(full[:16])
            maya._stage_meta_path(st).write_text(json.dumps(maya._stage_identity(m_q, f), sort_keys=True), encoding="utf-8")
            fake_exe = base / "maya-nemochonk"
            fake_exe.write_bytes(b"EXE")
            pc = {"backend": "cuda", "gpus": [{"index": 0, "name": "RTX 4060", "vram_gb": 8.0}]}
            a = SimpleNamespace(
                nemochonk_quant="maya-xs", model=maya.NEMOCHONK, model_dir=None, models_dir=str(models_root),
                backend="cuda", yes=True, download_model=True, check=False, kv=None, drafting=None,
                parallel=None, no_vision=True, rebuild=False, context=32768, mixed_gpus=None,
            )
            warns = []
            with contextlib.ExitStack() as stack:
                for p in (
                    mock.patch.object(maya, "ROOT", root),
                    mock.patch.object(maya, "check_pc", return_value=pc),
                    mock.patch.object(maya.S, "is_wsl", return_value=False),
                    mock.patch.object(maya, "nemochonk_published", return_value=True),
                    mock.patch.object(maya, "nemochonk_entry", return_value=m_q),
                    mock.patch.object(maya, "check_build_disk_space", lambda *args: None),
                    mock.patch.object(maya, "tools_step", return_value=base),
                    mock.patch.object(maya, "build_step", return_value={}),
                    mock.patch.object(maya, "NEMOCHONK_EXE", fake_exe),
                    mock.patch.object(maya, "nemochonk_engine_flags", return_value=set()),
                    mock.patch.object(maya, "nemochonk_tokenizer_step", return_value=base),
                    mock.patch.object(maya, "file_incomplete", return_value=None),
                    mock.patch.object(maya, "_unlink_stage_artifacts", side_effect=PermissionError("read-only")),
                    mock.patch.object(maya, "write_run_script", return_value=root / "run.sh"),
                    mock.patch.object(maya, "ablate_step", lambda *args: None),
                    mock.patch.object(maya, "step", lambda *args: None),
                    mock.patch.object(maya, "ok", lambda *args: None),
                    mock.patch.object(maya, "warn", side_effect=warns.append),
                    mock.patch.object(maya, "say", lambda *args: None),
                ):
                    stack.enter_context(p)
                cfg_path = maya.set_up_nemochonk(a, {})
            self.assertTrue(cfg_path.is_file())
            self.assertTrue(st.is_file())
            self.assertTrue(any("could not remove verified staging files" in w for w in warns))

    def test_v1246_round11_short_python_done_recovers_on_retry(self):
        """R10 #38: a short Python payload promoted with .done (e.g. missing Content-Length) is demoted back to
        .part with .done removed so the next retry resumes and completes cleanly."""
        import hashlib
        import io

        good = b"PY-RESUME-DONE-R11-" * 10
        m_py = {
            "about": "py", "repo": "example/py", "revision": "r1", "folder": "",
            "files": {"f.gguf": len(good)}, "sha256": {"f.gguf": hashlib.sha256(good).hexdigest()},
            "download_gb": len(good) / 1e9,
        }
        class _FakeResp(io.BytesIO):
            def __init__(self, body, status=200, headers=None):
                super().__init__(body)
                self.status = status
                self.headers = headers or {}
            def __enter__(self):
                return self
            def __exit__(self, *args):
                self.close()
        attempt = {"n": 0}
        def fake_urlopen(req, timeout=60):
            if req.get_method() == "HEAD":
                return _FakeResp(b"", headers={})
            attempt["n"] += 1
            if attempt["n"] == 1:
                return _FakeResp(good[:64], status=200, headers={})
            rng = req.get_header("Range") or ""
            if rng == "bytes=64-":
                return _FakeResp(good[64:], status=206, headers={"Content-Range": f"bytes 64-{len(good) - 1}/{len(good)}"})
            return _FakeResp(good, status=200, headers={"Content-Length": str(len(good))})
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            f = d / "f.gguf"
            st = d / ".maya-partial" / "f.gguf"
            with mock.patch.object(maya.shutil, "which", return_value=None), \
                 mock.patch.object(maya.shutil, "disk_usage", return_value=SimpleNamespace(free=10 ** 12)), \
                 mock.patch.object(maya, "rotational", return_value=False), \
                 mock.patch.object(maya.S.urllib.request, "urlopen", side_effect=fake_urlopen), \
                 mock.patch.object(maya.S, "progress", lambda *args: None), \
                 mock.patch.object(maya.S, "ok", lambda *args: None), \
                 mock.patch.object(maya, "revision_fallback", side_effect=lambda _m, _ms, urls, _t: urls), \
                 mock.patch.object(maya, "say", lambda *args: None), \
                 mock.patch.object(maya, "ok", lambda *args: None), \
                 mock.patch.object(maya, "warn", lambda *args: None):
                with self.assertRaises(SystemExit):
                    maya.offer_download(SimpleNamespace(yes=True, download_model=True), "py", d, [f], m_py)
                self.assertFalse(st.exists())
                self.assertFalse(st.with_name(st.name + ".done").exists())
                self.assertEqual(st.with_name(st.name + ".part").read_bytes(), good[:64])
                self.assertTrue(maya.offer_download(SimpleNamespace(yes=True, download_model=True), "py", d, [f], m_py))
            self.assertEqual(f.read_bytes(), good)
            self.assertFalse((d / ".maya-partial").exists())

    def test_v1246_round11_dangling_custom_weights_and_split_member_skipped(self):
        """R10 #39: dangling tier GGUF link does not outrank a working root custom GGUF, and a custom split set
        with a dangling shard member is rejected as incomplete."""
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            d = base / maya.NEMOCHONK
            tier = d / "Maya-XS"
            tier.mkdir(parents=True)
            working = d / "custom-working.gguf"
            working.write_bytes(b"VALID-CUSTOM")
            (tier / "old.gguf").symlink_to(base / "missing-old.gguf")
            found, _ = maya.nemochonk_find_gguf_and_mmproj(d, "maya-xs")
            self.assertEqual(found, working)
            self.assertEqual(maya._nemochonk_hint_tier_in_dir(d), "maya-xs")
            # Split set with dangling part 2 is incomplete
            split_dir = base / "split"
            split_dir.mkdir()
            s1 = split_dir / "custom-00001-of-00002.gguf"
            s2 = split_dir / "custom-00002-of-00002.gguf"
            s1.write_bytes(b"PART1")
            s2.symlink_to(base / "missing-p2.gguf")
            self.assertFalse(maya._nemochonk_shards_complete(s1))
            found_split, _ = maya.nemochonk_find_gguf_and_mmproj(split_dir, "maya-xs")
            self.assertIsNone(found_split)

    def test_v1246_round12_cross_group_alias_refused_nemochonk_and_qwen4(self):
        """R11 #40: official NemoChonk vision symlinked to complete weights and Qwen4 projector symlinked to
        complete part 1 are both refused before any transfer client runs, leaving weights and links intact."""
        import contextlib
        import hashlib

        w_bytes = b"WEIGHTS-INTACT-" * 16
        v_bytes = b"VISION-BYTES-" * 8
        m_w = {
            "about": "xs", "repo": "peasantsmith/nc", "revision": "r_w", "folder": "Maya-XS",
            "gguf": "w.gguf", "files": {"w.gguf": len(w_bytes)},
            "sha256": {"w.gguf": hashlib.sha256(w_bytes).hexdigest()},
            "download_gb": len(w_bytes) / 1e9, "memory_gb": len(w_bytes) / (1024 ** 3),
        }
        m_v = {
            "about": "vision", "format": "mmproj", "repo": "peasantsmith/nc", "revision": "r_v",
            "folder": "vision", "files": {"mmproj-bf16.gguf": len(v_bytes)},
            "sha256": {"mmproj-bf16.gguf": hashlib.sha256(v_bytes).hexdigest()},
            "download_gb": len(v_bytes) / 1e9,
        }
        # 1) NemoChonk: complete weights + official vision name symlinked to weights
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            root, models_root = base / "root", base / "models"
            root.mkdir()
            d = models_root / maya.NEMOCHONK
            w_path = d / "Maya-XS" / "w.gguf"
            v_path = d / "vision" / "mmproj-bf16.gguf"
            w_path.parent.mkdir(parents=True)
            v_path.parent.mkdir(parents=True)
            w_path.write_bytes(w_bytes)
            v_path.symlink_to(w_path)
            fake_exe = base / "maya-nemochonk"
            fake_exe.write_bytes(b"EXE")
            pc = {"backend": "cuda", "gpus": [{"index": 0, "name": "RTX 4060", "vram_gb": 8.0}]}
            a = SimpleNamespace(
                nemochonk_quant="maya-xs", model=maya.NEMOCHONK, model_dir=None, models_dir=str(models_root),
                backend="cuda", yes=True, download_model=True, check=False, kv=None, drafting=None,
                parallel=None, no_vision=False, rebuild=False, context=32768, mixed_gpus=None,
            )
            fail_msgs = []
            def capture_fail(msg, hint=""):
                fail_msgs.append(f"{msg} | {hint}")
                raise SystemExit(1)
            with contextlib.ExitStack() as stack:
                for p in (
                    mock.patch.object(maya, "ROOT", root),
                    mock.patch.object(maya, "check_pc", return_value=pc),
                    mock.patch.object(maya.S, "is_wsl", return_value=False),
                    mock.patch.object(maya, "nemochonk_published", return_value=True),
                    mock.patch.object(maya, "nemochonk_entry", return_value=m_w),
                    mock.patch.object(maya, "nemochonk_vision_model", return_value=m_v),
                    mock.patch.object(maya, "check_build_disk_space", lambda *args: None),
                    mock.patch.object(maya, "tools_step", return_value=base),
                    mock.patch.object(maya, "build_step", return_value={}),
                    mock.patch.object(maya, "NEMOCHONK_EXE", fake_exe),
                    mock.patch.object(maya, "nemochonk_engine_flags", return_value=set()),
                    mock.patch.object(maya, "nemochonk_tokenizer_step", return_value=base),
                    mock.patch.object(maya, "file_incomplete", side_effect=lambda m, p, **kw: None if p == w_path else "size mismatch"),
                    mock.patch.object(maya, "fetch_files", side_effect=AssertionError("must not call curl")),
                    mock.patch.object(maya.S, "download", side_effect=AssertionError("must not call Python download")),
                    mock.patch.object(maya, "fail", side_effect=capture_fail),
                    mock.patch.object(maya, "say", lambda *args: None),
                    mock.patch.object(maya, "ok", lambda *args: None),
                    mock.patch.object(maya, "warn", lambda *args: None),
                    mock.patch.object(maya, "step", lambda *args: None),
                ):
                    stack.enter_context(p)
                with self.assertRaises(SystemExit):
                    maya.set_up_nemochonk(a, {})
            self.assertTrue(any("same destination" in msg for msg in fail_msgs), fail_msgs)
            self.assertTrue(v_path.is_symlink())
            self.assertEqual(w_path.read_bytes(), w_bytes)

        # 2) Qwen4: complete part 1 + vision projector symlinked to part 1
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            p1 = d / "UD-Q4_K_XL" / "qwen4-00001-of-00001.gguf"
            mm = d / "mmproj-F16.gguf"
            p1.parent.mkdir(parents=True)
            p1.write_bytes(w_bytes)
            mm.symlink_to(p1)
            pin_p1 = SimpleNamespace(repo="r/q", revision="rev1", size=len(w_bytes), sha256=(hashlib.sha256(w_bytes).hexdigest(),))
            pin_mm = SimpleNamespace(repo="r/q", revision="rev1", size=len(v_bytes), sha256=(hashlib.sha256(v_bytes).hexdigest(),))
            plan = {
                "name": "UD-Q4_K_XL", "format": "gguf", "table_type": None, "first": p1, "mmproj": mm,
                "notes": [],
                "wants": [
                    SimpleNamespace(role="part", local=p1, hub="UD-Q4_K_XL/qwen4-00001-of-00001.gguf", pin=pin_p1),
                    SimpleNamespace(role="mmproj", local=mm, hub="mmproj-F16.gguf", pin=pin_mm),
                ],
            }
            fail_msgs = []
            def capture_fail(msg, hint=""):
                fail_msgs.append(f"{msg} | {hint}")
                raise SystemExit(1)
            with contextlib.ExitStack() as stack:
                for p in (
                    mock.patch.object(maya.Q4S, "plan", return_value=plan),
                    mock.patch.object(maya.Q4S, "stale_part", return_value=None),
                    mock.patch.object(maya, "fetch_files", side_effect=AssertionError("must not call curl")),
                    mock.patch.object(maya.S, "download", side_effect=AssertionError("must not call Python download")),
                    mock.patch.object(maya, "fail", side_effect=capture_fail),
                    mock.patch.object(maya, "say", lambda *args: None),
                    mock.patch.object(maya, "step", lambda *args: None),
                ):
                    stack.enter_context(p)
                with self.assertRaises(SystemExit):
                    maya.qwen4_files_step(
                        SimpleNamespace(yes=True, download_model=True), {}, "ud-q4_k_xl", d,
                        {"table": None, "mtp": None, "vision": True, "drafting": "mtp"}, frozenset(), "cuda",
                    )
            self.assertTrue(any("same destination" in msg for msg in fail_msgs), fail_msgs)
            self.assertTrue(mm.is_symlink())
            self.assertEqual(p1.read_bytes(), w_bytes)

    def test_v1246_round12_total_only_short_python_retry_and_corrupt_drop(self):
        """R11 #43: total-only manifest (no files size map) demotes a short GGUF marked .done back to .part so
        attempt 2 resumes and completes, and drops a corrupt non-GGUF payload for a fresh retry."""
        import hashlib
        import io
        import struct

        def make_gguf(payload: bytes) -> bytes:
            # Minimal valid GGUF v3 header with 1 F32 tensor of len(payload) bytes (data_start aligned to 32)
            name = b"t0"
            n_floats = len(payload) // 4
            hdr = struct.pack("<4sIQQ", b"GGUF", 3, 1, 0)
            hdr += struct.pack("<Q", len(name)) + name + struct.pack("<IQ", 1, n_floats) + struct.pack("<IQ", 0, 0)
            pad = (-len(hdr)) % 32
            return hdr + (b"\x00" * pad) + payload

        good = make_gguf(b"\x00\x00\x80?" * 64)
        short_len = len(good) - 64
        m_tot = {
            "about": "tot", "repo": "example/tot", "revision": "r1", "folder": "Maya-XS",
            "gguf": "tot.gguf", "sha256": {"tot.gguf": hashlib.sha256(good).hexdigest()},
            "download_gb": len(good) / 1e9,
        }

        class _FakeResp(io.BytesIO):
            def __init__(self, data: bytes, status: int = 200, headers: dict | None = None):
                super().__init__(data)
                self.status = status
                self.headers = headers or {}
            def __enter__(self):
                return self
            def __exit__(self, *exc):
                self.close()
                return False

        # 1) Short valid GGUF header -> demote .done to .part, resume on retry
        attempt = {"n": 0}
        def fake_urlopen(req, timeout=60):
            if req.get_method() == "HEAD":
                return _FakeResp(b"", headers={})
            attempt["n"] += 1
            if attempt["n"] == 1:
                return _FakeResp(good[:short_len], status=200, headers={})
            rng = req.get_header("Range") or ""
            self.assertEqual(rng, f"bytes={short_len}-")
            return _FakeResp(good[short_len:], status=206,
                             headers={"Content-Range": f"bytes {short_len}-{len(good) - 1}/{len(good)}"})

        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            f = d / "tot.gguf"
            st = d / ".maya-partial" / "tot.gguf"
            fail_msgs_1 = []
            def capture_fail_1(msg, hint=""):
                fail_msgs_1.append(f"{msg} | {hint}")
                raise SystemExit(1)
            with mock.patch.object(maya.shutil, "which", return_value=None), \
                 mock.patch.object(maya.shutil, "disk_usage", return_value=SimpleNamespace(free=10 ** 12)), \
                 mock.patch.object(maya, "rotational", return_value=False), \
                 mock.patch.object(maya.S.urllib.request, "urlopen", side_effect=fake_urlopen), \
                 mock.patch.object(maya.S, "progress", lambda *args: None), \
                 mock.patch.object(maya.S, "ok", lambda *args: None), \
                 mock.patch.object(maya, "revision_fallback", side_effect=lambda _m, _ms, urls, _t: urls), \
                 mock.patch.object(maya, "fail", side_effect=capture_fail_1), \
                 mock.patch.object(maya, "say", lambda *args: None), \
                 mock.patch.object(maya, "ok", lambda *args: None), \
                 mock.patch.object(maya, "warn", lambda *args: None):
                with self.assertRaises(SystemExit):
                    maya.offer_download(SimpleNamespace(yes=True, download_model=True), "tot", d, [f], m_tot)
                self.assertTrue(any(".part" in msg and "resume" in msg for msg in fail_msgs_1), fail_msgs_1)
                self.assertFalse(st.exists())
                self.assertFalse(st.with_name(st.name + ".done").exists())
                self.assertEqual(st.with_name(st.name + ".part").read_bytes(), good[:short_len])
                self.assertTrue(maya.offer_download(SimpleNamespace(yes=True, download_model=True), "tot", d, [f], m_tot))
            self.assertEqual(f.read_bytes(), good)

        # 2) Corrupt non-GGUF payload marked .done -> dropped so attempt 2 downloads fresh
        attempt2 = {"n": 0}
        def fake_urlopen2(req, timeout=60):
            if req.get_method() == "HEAD":
                return _FakeResp(b"", headers={})
            attempt2["n"] += 1
            if attempt2["n"] == 1:
                return _FakeResp(b"NOT-A-GGUF-AT-ALL", status=200, headers={})
            self.assertEqual(req.get_header("Range"), "bytes=0-")
            return _FakeResp(good, status=200, headers={"Content-Length": str(len(good))})

        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            f = d / "tot.gguf"
            st = d / ".maya-partial" / "tot.gguf"
            fail_msgs_2 = []
            def capture_fail_2(msg, hint=""):
                fail_msgs_2.append(f"{msg} | {hint}")
                raise SystemExit(1)
            with mock.patch.object(maya.shutil, "which", return_value=None), \
                 mock.patch.object(maya.shutil, "disk_usage", return_value=SimpleNamespace(free=10 ** 12)), \
                 mock.patch.object(maya, "rotational", return_value=False), \
                 mock.patch.object(maya.S.urllib.request, "urlopen", side_effect=fake_urlopen2), \
                 mock.patch.object(maya.S, "progress", lambda *args: None), \
                 mock.patch.object(maya.S, "ok", lambda *args: None), \
                 mock.patch.object(maya, "revision_fallback", side_effect=lambda _m, _ms, urls, _t: urls), \
                 mock.patch.object(maya, "fail", side_effect=capture_fail_2), \
                 mock.patch.object(maya, "say", lambda *args: None), \
                 mock.patch.object(maya, "ok", lambda *args: None), \
                 mock.patch.object(maya, "warn", lambda *args: None):
                with self.assertRaises(SystemExit):
                    maya.offer_download(SimpleNamespace(yes=True, download_model=True), "tot", d, [f], m_tot)
                self.assertTrue(any("fresh download" in msg and "resume" not in msg for msg in fail_msgs_2), fail_msgs_2)
                self.assertFalse(st.exists())
                self.assertFalse(st.with_name(st.name + ".done").exists())
                self.assertFalse(st.with_name(st.name + ".part").exists())
                self.assertTrue(maya.offer_download(SimpleNamespace(yes=True, download_model=True), "tot", d, [f], m_tot))
            self.assertEqual(f.read_bytes(), good)

    def test_v1246_round12_tight_drive_marked_python_prefix_credit(self):
        """R11 #44: a 20 GB short marked Python payload gets resume credit on a 12 GB free drive (needs 11.44 GB),
        while an unmarked curl payload gets zero Python credit on the same drive."""
        import hashlib
        import os

        want_b = 28_444_141_024
        part_b = 20_000_000_000
        m_xs = {
            "about": "xs", "repo": "peasantsmith/nc", "revision": "r1", "folder": "Maya-XS",
            "gguf": "xs.gguf", "files": {"xs.gguf": want_b},
            "sha256": {"xs.gguf": hashlib.sha256(b"x").hexdigest()},
            "download_gb": want_b / 1e9,
        }
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            f = d / "xs.gguf"
            st = d / ".maya-partial" / "xs.gguf"
            st.parent.mkdir()
            st.write_bytes(b"P")
            st.with_name(st.name + ".done").write_text("ok", encoding="utf-8")
            maya._stage_meta_path(st).write_text(json.dumps(maya._stage_identity(m_xs, f), sort_keys=True), encoding="utf-8")
            real_stat = os.stat
            def fake_stat(path, *args, **kwargs):
                res = real_stat(path, *args, **kwargs)
                if Path(path) == st:
                    return os.stat_result((res.st_mode, res.st_ino, res.st_dev, res.st_nlink, res.st_uid, res.st_gid,
                                           part_b, res.st_atime, res.st_mtime, res.st_ctime))
                return res
            with mock.patch.object(os, "stat", side_effect=fake_stat), \
                 mock.patch.object(Path, "stat", lambda self, *a, **kw: fake_stat(self, *a, **kw)), \
                 mock.patch.object(maya.shutil, "disk_usage", return_value=SimpleNamespace(free=12_000_000_000)), \
                 mock.patch.object(maya, "say", lambda *args: None):
                rem, _free, _linked = maya._compute_and_check_download_space(d, [f], [f], m_xs, use_curl=False)
                self.assertAlmostEqual(rem, (want_b - part_b) / 1e9, places=6)
                # Removing .done turns it into an unmarked curl payload -> 0 Python credit -> fails on 12 GB free
                st.with_name(st.name + ".done").unlink()
                with self.assertRaises(SystemExit):
                    maya._compute_and_check_download_space(d, [f], [f], m_xs, use_curl=False)

    def test_v1246_round12_tuple_sha_unreadable_meta_and_bad_verified_book(self):
        """R11 #45, #46, #47: tuple sha256 lists remain distinct in .maya-meta; unreadable/empty .maya-meta
        quarantines prefix + bad meta without deletion; matching .maya-meta is not rewritten; non-dict
        .maya-verified.json and non-dict entry verify cleanly without modifying the book."""
        import hashlib
        import os

        # 1) #45: real tuple sha256 digests remain distinct in _stage_identity
        d1 = "a" * 64
        d2 = "b" * 64
        d3 = "c" * 64
        m1 = {"repo": "r/q", "revision": "rev1", "folder": "g", "files": {"p.gguf": 100}, "sha256": {"p.gguf": (d1, d2)}}
        m2 = {"repo": "r/q", "revision": "rev1", "folder": "g", "files": {"p.gguf": 100}, "sha256": {"p.gguf": (d1, d3)}}
        id1 = maya._stage_identity(m1, Path("/tmp/p.gguf"))
        id2 = maya._stage_identity(m2, Path("/tmp/p.gguf"))
        self.assertEqual(id1["sha256"], [d1, d2])
        self.assertNotEqual(id1, id2)
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            f = d / "p.gguf"
            st = d / ".maya-partial" / "p.gguf"
            st.parent.mkdir()
            st.write_bytes(b"PREFIX")
            maya._stage_meta_path(st).write_text(json.dumps(id1, sort_keys=True), encoding="utf-8")
            self.assertTrue(maya._stage_matches_manifest(m1, f, st))
            self.assertFalse(maya._stage_matches_manifest(m2, f, st))

        # 2) #46: empty and truncated .maya-meta quarantine instead of unlinking; matching .maya-meta not rewritten
        good = b"META-R12-" * 8
        m_one = {
            "about": "m", "repo": "example/m", "revision": "r1", "folder": "Maya-XS",
            "gguf": "m.gguf", "files": {"m.gguf": len(good)},
            "sha256": {"m.gguf": hashlib.sha256(good).hexdigest()},
            "download_gb": len(good) / 1e9,
        }
        for bad_meta in ("", "{trunc"):
            with tempfile.TemporaryDirectory() as td:
                d = Path(td)
                f = d / "m.gguf"
                st = d / ".maya-partial" / "m.gguf"
                st.parent.mkdir()
                st.write_bytes(b"KEEP-ME-BYTES")
                meta = maya._stage_meta_path(st)
                meta.write_text(bad_meta, encoding="utf-8")
                self.assertEqual(maya._stage_meta_status(m_one, f, st), "unreadable")
                def ok_fetch(_m, _sh, missing, _u):
                    Path(missing[0]).write_bytes(good)
                with mock.patch.object(maya.shutil, "which", return_value="/usr/bin/curl"), \
                     mock.patch.object(maya.shutil, "disk_usage", return_value=SimpleNamespace(free=10 ** 12)), \
                     mock.patch.object(maya, "rotational", return_value=False), \
                     mock.patch.object(maya, "revision_fallback", side_effect=lambda _m, _ms, urls, _t: urls), \
                     mock.patch.object(maya, "fetch_files", side_effect=ok_fetch), \
                     mock.patch.object(maya, "say", lambda *args: None), \
                     mock.patch.object(maya, "ok", lambda *args: None), \
                     mock.patch.object(maya, "warn", lambda *args: None):
                    self.assertTrue(maya.offer_download(SimpleNamespace(yes=True, download_model=True), "m", d, [f], m_one))
                self.assertEqual(f.read_bytes(), good)
                qdir = d / ".maya-partial" / ".unlabelled"
                self.assertEqual((qdir / "m.gguf").read_bytes(), b"KEEP-ME-BYTES")
                self.assertEqual((qdir / "m.gguf.maya-meta").read_text(encoding="utf-8"), bad_meta)

        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            f = d / "m.gguf"
            st = d / ".maya-partial" / "m.gguf"
            st.parent.mkdir()
            st.write_bytes(good[:12])
            meta = maya._stage_meta_path(st)
            meta.write_text(json.dumps(maya._stage_identity(m_one, f), sort_keys=True), encoding="utf-8")
            with mock.patch.object(maya, "_write_stage_meta_atomic", side_effect=AssertionError("must not rewrite matching meta")), \
                 mock.patch.object(maya.shutil, "which", return_value="/usr/bin/curl"), \
                 mock.patch.object(maya.shutil, "disk_usage", return_value=SimpleNamespace(free=10 ** 12)), \
                 mock.patch.object(maya, "rotational", return_value=False), \
                 mock.patch.object(maya, "revision_fallback", side_effect=lambda _m, _ms, urls, _t: urls), \
                 mock.patch.object(maya, "fetch_files", side_effect=lambda _m, _sh, ms, _u: Path(ms[0]).write_bytes(good)), \
                 mock.patch.object(maya, "say", lambda *args: None), \
                 mock.patch.object(maya, "ok", lambda *args: None), \
                 mock.patch.object(maya, "warn", lambda *args: None):
                self.assertTrue(maya.offer_download(SimpleNamespace(yes=True, download_model=True), "m", d, [f], m_one))
            self.assertEqual(f.read_bytes(), good)

        # 3) #47: regular .maya-verified.json containing [] or non-dict entry leaves file byte-identical
        for bad_book in ("[]", json.dumps({"w.gguf": "bad"})):
            with tempfile.TemporaryDirectory() as td:
                d = Path(td)
                f = d / "w.gguf"
                f.write_bytes(good)
                vpath = d / maya.VERIFIED
                vpath.write_text(bad_book, encoding="utf-8")
                with mock.patch.object(maya, "say", lambda *args: None):
                    self.assertTrue(maya.sha256_checked(f, hashlib.sha256(good).hexdigest()))
                self.assertEqual(vpath.read_text(encoding="utf-8"), bad_book)

    def test_v1246_round13_custom_split_alias_and_qwen4_mtp_migrate_alias(self):
        """R12 #49: vision symlinked to part 2 of renamed custom split weights and Qwen4 MTP drafter symlinked to
        configured part 1 are both refused before transfer starts, leaving original weights and links intact."""
        import contextlib
        import hashlib

        p1_b = b"PART1-CUSTOM-" * 16
        p2_b = b"PART2-CUSTOM-" * 16
        v_b = b"VISION-R13-" * 12
        m_v = {
            "about": "vision", "format": "mmproj", "repo": "peasantsmith/nc", "revision": "r_v",
            "folder": "vision", "files": {"mmproj-bf16.gguf": len(v_b)},
            "sha256": {"mmproj-bf16.gguf": hashlib.sha256(v_b).hexdigest()},
            "download_gb": len(v_b) / 1e9,
        }
        # 1) Custom renamed 2-part NemoChonk split with official vision linked to part 2
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            root, models_root = base / "root", base / "models"
            root.mkdir()
            d = models_root / maya.NEMOCHONK
            md = d / "Maya-M"
            md.mkdir(parents=True)
            p1 = md / "local-00001-of-00002.gguf"
            p2 = md / "local-00002-of-00002.gguf"
            p1.write_bytes(p1_b)
            p2.write_bytes(p2_b)
            v_path = d / "vision" / "mmproj-bf16.gguf"
            v_path.parent.mkdir(parents=True)
            v_path.symlink_to(p2)
            fake_exe = base / "maya-nemochonk"
            fake_exe.write_bytes(b"EXE")
            pc = {"backend": "cuda", "gpus": [{"index": 0, "name": "RTX 4060", "vram_gb": 16.0}]}
            a = SimpleNamespace(
                nemochonk_quant="maya-m", model=maya.NEMOCHONK, model_dir=str(d), models_dir=str(models_root),
                backend="cuda", yes=True, download_model=True, check=False, kv=None, drafting=None,
                parallel=None, no_vision=False, rebuild=False, context=32768, mixed_gpus=None,
            )
            fail_msgs = []
            def capture_fail(msg, hint=""):
                fail_msgs.append(f"{msg} | {hint}")
                raise SystemExit(1)
            with contextlib.ExitStack() as stack:
                for p in (
                    mock.patch.object(maya, "ROOT", root),
                    mock.patch.object(maya, "check_pc", return_value=pc),
                    mock.patch.object(maya.S, "is_wsl", return_value=False),
                    mock.patch.object(maya, "nemochonk_published", return_value=True),
                    mock.patch.object(maya, "nemochonk_vision_model", return_value=m_v),
                    mock.patch.object(maya, "check_build_disk_space", lambda *args: None),
                    mock.patch.object(maya, "tools_step", return_value=base),
                    mock.patch.object(maya, "build_step", return_value={}),
                    mock.patch.object(maya, "NEMOCHONK_EXE", fake_exe),
                    mock.patch.object(maya, "nemochonk_engine_flags", return_value=set()),
                    mock.patch.object(maya, "nemochonk_tokenizer_step", return_value=base),
                    mock.patch.object(maya, "fetch_files", side_effect=AssertionError("must not call curl")),
                    mock.patch.object(maya.S, "download", side_effect=AssertionError("must not call Python download")),
                    mock.patch.object(maya, "fail", side_effect=capture_fail),
                    mock.patch.object(maya, "say", lambda *args: None),
                    mock.patch.object(maya, "ok", lambda *args: None),
                    mock.patch.object(maya, "warn", lambda *args: None),
                    mock.patch.object(maya, "step", lambda *args: None),
                ):
                    stack.enter_context(p)
                with self.assertRaises(SystemExit):
                    maya.set_up_nemochonk(a, {})
            self.assertTrue(any("same destination" in msg for msg in fail_msgs), fail_msgs)
            self.assertTrue(v_path.is_symlink())
            self.assertEqual(p2.read_bytes(), p2_b)

        # 2) Qwen4 launch MTP migration with drafter linked to configured model part 1
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            p1 = d / "qwen4-00001-of-00001.gguf"
            p1.write_bytes(p1_b)
            mtp = d / "mtp-q8_0.gguf"
            mtp.symlink_to(p1)
            cfg_path = d / "maya-qwen4moe.json"
            cfg = {
                "backend": "cuda",
                "args": ["--model", str(p1), "--drafting", "mtp"],
                "installer": {"family": "qwen4moe", "model_dir": str(d)},
            }
            want_mtp = SimpleNamespace(
                local=mtp, hub="mtp/mtp-q8_0.gguf",
                pin=SimpleNamespace(repo="r/q", revision="rev1", size=9999, sha256=hashlib.sha256(b"mtp").hexdigest()),
            )
            fail_msgs = []
            def capture_fail(msg, hint=""):
                fail_msgs.append(f"{msg} | {hint}")
                raise SystemExit(1)
            with contextlib.ExitStack() as stack:
                for p in (
                    mock.patch.object(maya.Q4S, "is_config", return_value=True),
                    mock.patch.object(maya, "qwen4_engine_flags", return_value=frozenset({maya.Q4S.MTP_FLAG})),
                    mock.patch.object(maya.Q4S, "load_manifest", return_value={}),
                    mock.patch.object(maya.Q4S, "mtp_want", return_value=want_mtp),
                    mock.patch.object(maya.shutil, "disk_usage", return_value=SimpleNamespace(free=10 ** 12)),
                    mock.patch.object(maya, "fetch_files", side_effect=AssertionError("must not call curl")),
                    mock.patch.object(maya.S, "download", side_effect=AssertionError("must not call Python download")),
                    mock.patch.object(maya, "fail", side_effect=capture_fail),
                ):
                    stack.enter_context(p)
                with self.assertRaises(SystemExit):
                    maya.qwen4_mtp_migrate(cfg_path, cfg, a=SimpleNamespace(yes=True, download_model=True), unattended=False)
            self.assertTrue(any("same destination" in msg for msg in fail_msgs), fail_msgs)
            self.assertTrue(mtp.is_symlink())
            self.assertEqual(p1.read_bytes(), p1_b)

    def test_v1246_round13_hash_race_config_book_typed_meta_and_offline_hardlink(self):
        """R12 #50, #51, #52, #53: replacement during hashing never caches against replacement; sibling config.json
        linked to .maya-verified.json is untouched; typed/extra-key .maya-meta quarantines; leftover hard-linked
        stage part does not abort a complete offline setup."""
        import contextlib
        import hashlib
        import os

        # 1) #50: replacement during sha256_checked never caches A's digest under B's stat
        a_bytes = b"FILE-A-EXPECTED-" * 8
        b_bytes = b"FILE-B-REPLACED-" * 8
        self.assertEqual(len(a_bytes), len(b_bytes))
        want_a = hashlib.sha256(a_bytes).hexdigest()
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            f = d / "model.gguf"
            f.write_bytes(a_bytes)
            real_fn = maya._sha256_hex_and_stat
            swapped = {"done": False}
            def swap_once(path):
                dig, _st = real_fn(path)
                if not swapped["done"]:
                    swapped["done"] = True
                    tmp = d / "new.gguf"
                    tmp.write_bytes(b_bytes)
                    os.replace(tmp, path)
                    return dig, None
                return dig, _st
            with mock.patch.object(maya, "_sha256_hex_and_stat", side_effect=swap_once), \
                 mock.patch.object(maya, "say", lambda *args: None):
                self.assertFalse(maya.sha256_checked(f, want_a))
                self.assertFalse((d / maya.VERIFIED).exists())
                self.assertFalse(maya.sha256_checked(f, want_a))

        # 2) #51: config.json symlinked to regular .maya-verified.json survives hashing model.fitq
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            model_f = d / "model.fitq"
            model_f.write_bytes(a_bytes)
            vpath = d / maya.VERIFIED
            cfg_body = '{"model_type": "qwen4"}'
            vpath.write_text(cfg_body, encoding="utf-8")
            cfg_link = d / "config.json"
            cfg_link.symlink_to(vpath)
            with mock.patch.object(maya, "say", lambda *args: None):
                self.assertTrue(maya.sha256_checked(model_f, want_a, protected_paths=[model_f, cfg_link]))
            self.assertEqual(vpath.read_text(encoding="utf-8"), cfg_body)
            self.assertEqual(cfg_link.read_text(encoding="utf-8"), cfg_body)

        # 3) #52: all-5-keys .maya-meta with bad field types or extra key quarantines instead of unlinking
        m_one = {
            "about": "m", "repo": "example/m", "revision": "r1", "folder": "Maya-XS",
            "gguf": "m.gguf", "files": {"m.gguf": len(a_bytes)},
            "sha256": {"m.gguf": want_a}, "download_gb": len(a_bytes) / 1e9,
        }
        bad_metas = [
            json.dumps({"repo": "example/m", "revision": "r1", "name": "m.gguf", "size": len(a_bytes), "sha256": {}}),
            json.dumps({"repo": "example/m", "revision": "r1", "name": "m.gguf", "size": "bad", "sha256": want_a}),
            json.dumps({"repo": "example/m", "revision": "r1", "name": "m.gguf", "size": len(a_bytes), "sha256": want_a, "extra": 1}),
        ]
        for raw_meta in bad_metas:
            with tempfile.TemporaryDirectory() as td:
                d = Path(td)
                f = d / "m.gguf"
                st = d / ".maya-partial" / "m.gguf"
                st.parent.mkdir()
                st.write_bytes(b"KEEP-PREFIX")
                maya._stage_meta_path(st).write_text(raw_meta, encoding="utf-8")
                self.assertEqual(maya._stage_meta_status(m_one, f, st), "unreadable")
                with mock.patch.object(maya.shutil, "which", return_value="/usr/bin/curl"), \
                     mock.patch.object(maya.shutil, "disk_usage", return_value=SimpleNamespace(free=10 ** 12)), \
                     mock.patch.object(maya, "rotational", return_value=False), \
                     mock.patch.object(maya, "revision_fallback", side_effect=lambda _m, _ms, urls, _t: urls), \
                     mock.patch.object(maya, "fetch_files", side_effect=lambda _m, _sh, ms, _u: Path(ms[0]).write_bytes(a_bytes)), \
                     mock.patch.object(maya, "say", lambda *args: None), \
                     mock.patch.object(maya, "ok", lambda *args: None), \
                     mock.patch.object(maya, "warn", lambda *args: None):
                    self.assertTrue(maya.offer_download(SimpleNamespace(yes=True, download_model=True), "m", d, [f], m_one))
                qdir = d / ".maya-partial" / ".unlabelled"
                self.assertEqual((qdir / "m.gguf").read_bytes(), b"KEEP-PREFIX")
                self.assertEqual((qdir / "m.gguf.maya-meta").read_text(encoding="utf-8"), raw_meta)

        # 4) #53: complete verified local XS with leftover hard-linked .part succeeds offline and keeps backup
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            root, models_root = base / "root", base / "models"
            root.mkdir()
            tier = models_root / maya.NEMOCHONK / "Maya-XS"
            tier.mkdir(parents=True)
            f = tier / "w.gguf"
            f.write_bytes(a_bytes)
            st_part = tier / ".maya-partial" / "w.gguf.part"
            st_part.parent.mkdir()
            bak = base / "backup.part"
            bak.write_bytes(b"KEEP-BACKUP-PART")
            os.link(bak, st_part)
            m_xs = {
                "about": "xs", "repo": "peasantsmith/nc", "revision": "r1", "folder": "Maya-XS",
                "gguf": "w.gguf", "files": {"w.gguf": len(a_bytes)},
                "sha256": {"w.gguf": want_a}, "download_gb": len(a_bytes) / 1e9,
                "memory_gb": len(a_bytes) / (1024 ** 3),
            }
            fake_exe = base / "maya-nemochonk"
            fake_exe.write_bytes(b"EXE")
            pc = {"backend": "cuda", "gpus": [{"index": 0, "name": "RTX 4060", "vram_gb": 8.0}]}
            a = SimpleNamespace(
                nemochonk_quant="maya-xs", model=maya.NEMOCHONK, model_dir=None, models_dir=str(models_root),
                backend="cuda", yes=True, download_model=True, check=False, kv=None, drafting=None,
                parallel=None, no_vision=True, rebuild=False, context=32768, mixed_gpus=None,
            )
            with contextlib.ExitStack() as stack:
                for p in (
                    mock.patch.object(maya, "ROOT", root),
                    mock.patch.object(maya, "check_pc", return_value=pc),
                    mock.patch.object(maya.S, "is_wsl", return_value=False),
                    mock.patch.object(maya, "nemochonk_published", return_value=True),
                    mock.patch.object(maya, "nemochonk_entry", return_value=m_xs),
                    mock.patch.object(maya, "check_build_disk_space", lambda *args: None),
                    mock.patch.object(maya, "tools_step", return_value=base),
                    mock.patch.object(maya, "build_step", return_value={}),
                    mock.patch.object(maya, "NEMOCHONK_EXE", fake_exe),
                    mock.patch.object(maya, "nemochonk_engine_flags", return_value=set()),
                    mock.patch.object(maya, "nemochonk_tokenizer_step", return_value=base),
                    mock.patch.object(maya, "file_incomplete", return_value=None),
                    mock.patch.object(maya, "write_run_script", return_value=root / "run.sh"),
                    mock.patch.object(maya, "ablate_step", lambda *args: None),
                    mock.patch.object(maya, "step", lambda *args: None),
                    mock.patch.object(maya, "ok", lambda *args: None),
                    mock.patch.object(maya, "warn", lambda *args: None),
                    mock.patch.object(maya, "say", lambda *args: None),
                ):
                    stack.enter_context(p)
                cfg_path = maya.set_up_nemochonk(a, {})
            self.assertTrue(cfg_path.is_file())
            self.assertEqual(bak.read_bytes(), b"KEEP-BACKUP-PART")


if __name__ == "__main__":
    unittest.main()
