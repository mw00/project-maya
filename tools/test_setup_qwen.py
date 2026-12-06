"""tools/test_setup_qwen.py - CYBER-FROST-3.8-PS in the setup and the dashboard: its name everywhere
("Qwen-3.8-Flash-Next (CYBER-FROST) · Q5_K_M"; its ids stay), the setup ids, its configs recognised (not taken for DeepSeek's --pack), the pinned download manifest, the
context recommended by the VRAM, the drafting choice written into the config, the Models page's settings, and its
template's thinking (always on; thinking off closes the block as its Qwen base writes it).  No GPU, no network.

    python -m unittest tools.test_setup_qwen -v
"""
from pathlib import Path
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]
import maya  # noqa: E402
import maya_quants as Q  # noqa: E402

TEMPLATE = ("{%- set enable_thinking = true %}{%- for m in messages %}"
            "{{- '<|im_start|>' + m.role + '\\n' + m.content + '<|im_end|>\\n' }}{%- endfor %}"
            "{%- if add_generation_prompt %}{{- '<|im_start|>assistant\\n' }}"
            "{%- if enable_thinking is defined and enable_thinking is false %}{{- '<think>\\n\\n</think>\\n\\n' }}"
            "{%- else %}{{- '<think>\\n' }}{%- endif %}{%- endif %}")


def qwen_cfg(d: Path, mtp: bool = True) -> dict:
    pack = d / "CYBER-FROST-3.8-PS" / "pack"
    (pack / "tokenizer").mkdir(parents=True, exist_ok=True)
    if mtp:
        (pack / "mtp").mkdir()
        (pack / "mtp" / "dense.txt").write_text("x")
    g = str(pack.parent / "CYBER-FROST-3.8-PS-GUFF-Q5_K_M.gguf")
    return {"exe": "/b/maya", "args": ["--pack", str(pack), "--native", g, "--ple-gguf", g, "--spec", "4", "--prefill",
                                       "auto", "--expert-cache", "auto", "--max-context", "65536"],
            "model_name": "cyber-frost-3.8-ps", "gpu": [0], "tokenizer": str(pack / "tokenizer"),
            "installer": {"family": "qwen", "quant": "CYBER-FROST-3.8-PS", "qwen_quant": "q5_k_m"}}


class Names(unittest.TestCase):
    def test_shown(self):
        self.assertEqual(Q.shown("qwen", "q5_k_m", 112.53), "Qwen-3.8-Flash-Next (CYBER-FROST) · Q5_K_M (113 GB)")
        self.assertEqual(Q.config_stem("qwen", "q5_k_m"), "maya-cyber-frost")

    def test_ids(self):
        for name in ("cyber-frost", "CYBER-FROST-3.8-PS", "cyber-frost-3.8-ps-q5_k_m", "cyber-frost-3.8",
                     "cyber-frost-q5_k_m"):   # (every id before the rename is still taken)
            self.assertEqual(Q.resolve(name), ("qwen", "q5_k_m"), name)

    def test_the_ids_stay_the_name_on_screen_changes(self):
        """The rename is the display name only: the folder, the installer record, the model_name the API reports, the
        HF repo, the config's file name and --model keep their ids."""
        self.assertEqual(Q.SHOWN["qwen"], "Qwen-3.8-Flash-Next (CYBER-FROST)")
        self.assertEqual((maya.QWEN, maya.QWEN_MODEL_NAME, Q.MODEL["qwen"]),
                         ("CYBER-FROST-3.8-PS", "cyber-frost-3.8-ps", "CYBER-FROST-3.8-PS"))
        self.assertEqual(maya.QWEN_SHOWN, Q.SHOWN["qwen"])
        self.assertEqual(maya.qwen_entry()["repo"], "peasantsmith/CYBER-FROST-3.8-PS-GUFF")
        self.assertEqual(Q.config_stem("qwen", "q5_k_m"), "maya-cyber-frost")

    def test_the_setups_pickers(self):
        """The model picker's row, and the step lines of its setup, name it as the screen does; DeepSeek's row no
        longer offers UD-Q4_K_XL."""
        rows = []

        def pick(title, intro, opts, default, yes, *x):
            rows.extend(opts)
            return default
        a = type("A", (), {"model": None, "gguf_dir": None, "draft": None, "model_dir": None, "yes": True})()
        with patch.object(maya, "choose", pick), patch.object(maya.S, "gpus", return_value=[]):
            maya.choose_family(a, {})
        self.assertEqual(rows[1][0], "GLM-5.3 (744B)")    # (its own row, after GLM-5.3-Flash)
        self.assertIn("text only", rows[1][2])
        (label, note, about) = rows[4]
        self.assertEqual(label, "Qwen-3.8-Flash-Next")
        self.assertIsNone(note)
        self.assertIsNone(rows[3][1])                     # (MiniMax: no "new" either)
        self.assertTrue(about.startswith("Qwen-3.8-Flash-Next: 180B"), about)
        self.assertNotIn("CYBER-FROST", about)
        self.assertNotIn("CYBER-FROST-3.8-PS", about)
        self.assertIn("UD-Q8_K_XL", rows[2][2])
        self.assertNotIn("UD-Q4_K_XL", rows[2][2])

    def test_family(self):
        with tempfile.TemporaryDirectory() as t:
            cfg = qwen_cfg(Path(t))
            self.assertEqual(Q.family_of(cfg), "qwen")
            cfg.pop("installer")                       # (by its arguments too: --pack with --ple-gguf is not DeepSeek's)
            self.assertEqual(Q.family_of(cfg), "qwen")
            self.assertEqual(Q.config_label(qwen_cfg(Path(t) / "b")), "Qwen-3.8-Flash-Next (CYBER-FROST) · Q5_K_M")

    def test_model_option(self):
        a = type("A", (), {"model": "cyber-frost", "mm3_quant": None})()
        self.assertIsNone(maya.model_option(a))
        self.assertEqual(a.model, maya.QWEN)


class Setup(unittest.TestCase):
    def test_manifest_pinned(self):
        m = maya.qwen_entry()
        self.assertEqual(m["repo"], "peasantsmith/CYBER-FROST-3.8-PS-GUFF")
        self.assertEqual(len(m["revision"]), 40)
        for name, sha in m["sha256"].items():
            self.assertRegex(sha, r"^[0-9a-f]{64}$", name)
            self.assertGreater(m["files"][name], 100e9)
        self.assertTrue((ROOT / "LICENSE.qwen-community-1.0").is_file())

    def test_context_by_vram(self):
        self.assertEqual(maya.qwen_recommended_context(32), 262144)   # (INT8 K / V: 3.5 GB at 256K)
        self.assertEqual(maya.qwen_recommended_context(16), 131072)
        self.assertEqual(maya.qwen_recommended_context(8), 65536)
        self.assertEqual(maya.qwen_recommended_context(4), 32768)
        # (the experts do not all fit in VRAM and RAM: the VRAM goes to expert slots, the context shrinks)
        self.assertEqual(maya.qwen_recommended_context(32, True), 131072)
        self.assertEqual(maya.qwen_recommended_context(96, True), 262144)
        self.assertEqual(maya.qwen_recommended_context(8, True), 32768)
        self.assertIn(maya.QWEN_DEFAULT_CONTEXT, maya.QWEN_CONTEXTS)

    def test_drafting_chosen(self):
        with tempfile.TemporaryDirectory() as t:
            p = Path(t) / "maya-cyber-frost.json"
            p.write_text(json.dumps(qwen_cfg(Path(t))))
            with patch.object(maya, "ok"), patch.object(maya, "say"):
                maya.keep_drafting(p, True)
                args = json.loads(p.read_text())["args"]
                self.assertEqual(Path(args[args.index("--mtp") + 1]).name, "mtp")
                self.assertNotIn("--mtp-max-t", args)
                maya.keep_drafting(p, False)
            cfg = json.loads(p.read_text())
            self.assertIn("--mtp", cfg["args"])            # (the server always loads the drafter)
            self.assertEqual(cfg["args"][cfg["args"].index("--mtp-max-t") + 1], "1")
            self.assertEqual(cfg["installer"]["mtp_calibration"]["kept"], "none")
            self.assertFalse(maya.needs_speed_calibration(cfg))


class Yarn(unittest.TestCase):
    """Past the trained 256K, maya-qwen runs YaRN: --rope-scaling yarn --rope-scale ctx/256K at every start and context
    change; a config on the old engine keeps 256K."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.d = Path(tmp.name)

    def cfg(self, exe: str, ctx: int) -> dict:
        from serve import models as M
        cfg = qwen_cfg(self.d / exe)
        return {**cfg, "exe": f"/b/{exe}", "args": M.set_flag(cfg["args"], "--max-context", ctx)}

    def test_the_setups_contexts(self):
        from serve import models as M
        self.assertEqual((maya.QWEN_CONTEXTS, maya.QWEN_TRAINED_CONTEXT), (M.QWEN_CONTEXTS, M.QWEN_TRAINED_CONTEXT))
        self.assertEqual(maya.QWEN_CONTEXTS[-2:], [524288, 1048576])
        self.assertEqual(maya.qwen_recommended_context(1000), 262144)   # (YaRN: chosen, never recommended)

    def test_rope_by_context(self):
        from serve import models as M
        a = ["--pack", "p", "--max-context"]
        yarn = ["--rope-scaling", "yarn", "--rope-scale"]
        self.assertEqual(M.qwen_rope(a + ["262144"]), a + ["262144"])
        self.assertEqual(M.qwen_rope(a + ["524288"]), a + ["524288"] + yarn + ["2"])
        self.assertEqual(M.qwen_rope(a + ["1048576"] + yarn + ["2"]), a + ["1048576"] + yarn + ["4"])
        self.assertEqual(M.qwen_rope(a + ["65536"] + yarn + ["4"]), a + ["65536"])

    def test_at_a_start_and_a_context_change(self):
        from serve.server import StrataEngine, engine_args
        args = engine_args(self.cfg("maya-qwen", 1048576))
        self.assertEqual(args[-4:], ["--rope-scaling", "yarn", "--rope-scale", "4"])
        self.assertNotIn("--rope-scaling", engine_args(self.cfg("maya", 524288)))
        eng = StrataEngine.__new__(StrataEngine)
        eng.spawn = ("/b/maya-qwen", args, None, None, None)
        eng.set_context(524288)
        self.assertEqual(eng.spawn[1][-6:], ["--max-context", "524288", "--rope-scaling", "yarn", "--rope-scale", "2"])
        eng.set_context(131072)
        self.assertEqual(eng.spawn[1][-2:], ["--max-context", "131072"])
        self.assertNotIn("--rope-scaling", eng.spawn[1])

    def test_models_page_range(self):
        from serve import models as M
        for exe, top in (("maya-qwen", 1048576), ("maya", 262144)):
            p = self.d / f"{exe}.json"
            p.write_text(json.dumps(self.cfg(exe, 65536)))
            rng = M.describe(p, None)["context_range"]
            self.assertEqual((rng["max"], rng["tested"]), (top, 262144), exe)

    def test_the_running_models_range(self):
        """Settings > Model and a running model's Context size (POST /api/context): up to 1M on maya-qwen."""
        import threading
        from types import SimpleNamespace
        from serve.server import Service
        for exe, top in (("maya-qwen", 1048576), ("maya", 262144)):
            svc = Service.__new__(Service)
            svc.trained_context, svc.reload, svc.status_lock = None, None, threading.Lock()
            svc.engine = SimpleNamespace(info={}, max_context=65536, vram=None, load_s=None,
                                         spawn=(f"/b/{exe}", [], None, None, None))
            svc._reload = lambda *a: None
            self.assertEqual(svc.context_limits()["max"], top, exe)
            if exe == "maya-qwen":
                self.assertEqual(svc.set_context(524288)["to"], 524288)
            else:
                with self.assertRaises(ValueError):
                    svc.set_context(524288)


class Dashboard(unittest.TestCase):
    @unittest.skipUnless(shutil.which("node"), "node is not installed")
    def test_the_web_apps_names(self):
        """serve/web/lib.js's modelName: the full name "Qwen-3.8-Flash-Next (CYBER-FROST)" wherever there is room, the
        short "Qwen-3.8-Flash-Next" in the chat header's button; the other models' names as before."""
        js = ("import {modelName} from './serve/web/lib.js';"
              "const ids = ['cyber-frost-3.8-ps', 'glm-5.3-flash', 'deepseek-v4.1-flash', 'minimax-m3.1-flash'];"
              "console.log(JSON.stringify(ids.map((i) => [modelName(i), modelName(i, true)])));")
        out = subprocess.run(["node", "--input-type=module", "-e", js], cwd=str(ROOT), capture_output=True,
                             text=True, timeout=60)
        self.assertEqual(out.returncode, 0, out.stderr)
        self.assertEqual(json.loads(out.stdout), [
            ["Qwen-3.8-Flash-Next (CYBER-FROST)", "Qwen-3.8-Flash-Next"], ["GLM 5.3 Flash", "GLM 5.3 Flash"],
            ["DeepSeek V4.1 Flash", "DeepSeek V4.1 Flash"], ["MiniMax M3.1 Flash", "MiniMax M3.1 Flash"]])
        head = (ROOT / "serve/web/chat-view.js").read_text(encoding="utf-8")
        self.assertIn("const name = modelName(S.health.model, true);", head)   # (the header's button: the short form)
        # (the model menu's card: the short form above the line that has the full label "... (CYBER-FROST) · Q5_K_M")
        self.assertIn("<b>${modelName(h.model, !!h.model_label)}</b>", head)

    def test_models_page(self):
        from serve import models as M
        with tempfile.TemporaryDirectory() as t:
            cfg = qwen_cfg(Path(t))
            self.assertEqual(M.choices(cfg), {"draft": ["mtp", "none"], "images": False,   # (Qwen: no ablation)
                                              "adapters": [], "loops": [1],
                                              "ablate": {"available": False, "why": "not available for this model"}})
            s = M.settings_of(cfg)
            self.assertEqual((s["draft"], s["kv"], s["expert_cache"]), ("none", "fp16", None))
            out = M.apply(cfg, {"draft": "mtp", "kv": "int8", "ram_gb": 40, "context": 131072})
            self.assertEqual(out["args"][out["args"].index("--kv") + 1], "int8")
            self.assertTrue(out["args"][out["args"].index("--mtp") + 1].endswith("mtp"))
            self.assertNotIn("--mtp-max-t", out["args"])
            off = M.apply(out, {"draft": "none"})
            self.assertIn("--mtp", off["args"])
            self.assertEqual(off["args"][off["args"].index("--mtp-max-t") + 1], "1")
            self.assertEqual(M.settings_of(off)["draft"], "none")
            self.assertEqual((M.flag(out["args"], "--ram-experts-gb"), M.settings_of(out)["ram_gb"]), ("40", 40))
            self.assertNotIn("env", out)
            old = {**cfg, "env": {"MAYA_EXPERT_RAM_GB": "30", "TZ": "UTC"}}   # (a config its start has not moved)
            self.assertEqual(M.settings_of(old)["ram_gb"], 30)
            saved = M.apply(old, {"kv": "int8"})
            self.assertEqual((M.flag(saved["args"], "--ram-experts-gb"), saved["env"]), ("30", {"TZ": "UTC"}))
            self.assertNotIn("--ram-experts-gb", M.apply(out, {"ram_gb": None})["args"])
            with self.assertRaises(ValueError):             # (a config set up without the encoder)
                M.apply(cfg, {"images": True})
            with self.assertRaises(ValueError):
                M.apply(qwen_cfg(Path(t) / "b", mtp=False), {"draft": "mtp"})

    def test_models_page_images(self):
        """Images on a config with the setup's encoder: on, off (kept as vision_off, the engine's --vision dropped) and
        on again."""
        from serve import models as M
        with tempfile.TemporaryDirectory() as t:
            cfg = qwen_cfg(Path(t))
            cfg["args"].append("--vision")
            cfg["vision"] = {"exe": "/b/maya-vision", "mmproj": "/m/vision/mmproj-F16.gguf", "model": "/m/x.gguf",
                             "gpu": True}
            self.assertEqual(M.choices(cfg)["images"], True)
            self.assertTrue(M.settings_of(cfg)["images"])
            off = M.apply(cfg, {"images": False})
            self.assertNotIn("--vision", off["args"])
            self.assertEqual((off.get("vision"), off["vision_off"]), (None, cfg["vision"]))
            self.assertFalse(M.settings_of(off)["images"])
            self.assertTrue(M.choices(off)["images"])          # (it can be switched on again)
            on = M.apply(off, {"images": True})
            self.assertEqual((on["vision"], on.get("vision_off")), (cfg["vision"], None))
            self.assertEqual(on["args"].count("--vision"), 1)

    def test_thinking_always_on_and_off_form(self):
        from serve.frontend import ChatTemplate
        with tempfile.TemporaryDirectory() as t:
            p = Path(t) / "chat_template.jinja"
            p.write_text(TEMPLATE, encoding="utf-8")
            tpl = ChatTemplate(p)
            self.assertTrue(tpl.forced_thinking)
            msgs = [{"role": "user", "content": "hi"}]
            self.assertTrue(tpl.render(msgs, reasoning_effort="max").endswith("<|im_start|>assistant\n<think>\n"))
            self.assertTrue(tpl.render(msgs, enable_thinking=False).endswith("<think>\n\n</think>\n\n"))


class Vision(unittest.TestCase):
    """Pictures: the base model's vision tower (the fine-tune kept it byte for byte) as a pinned mmproj, on by default."""

    def setUp(self):
        self.d = Path(tempfile.mkdtemp())
        self.patches = [patch.object(maya, n, lambda *a, **k: None) for n in ("say", "ok", "warn", "step")]
        for p in self.patches:
            p.start()

    def tearDown(self):
        for p in self.patches:
            p.stop()
        shutil.rmtree(self.d, ignore_errors=True)

    def a(self, **kw):
        return type("A", (), dict(dict(no_vision=False, rebuild=False, download_model=False, yes=False), **kw))()

    def test_manifest_pinned(self):
        m = maya.qwen_vision_model()
        self.assertEqual((m["repo"], len(m["revision"]), list(m["files"])),
                         ("unsloth/Qwen3.8-Flash-Next-GGUF", 40, ["mmproj-F16.gguf"]))
        self.assertRegex(m["sha256"]["mmproj-F16.gguf"], r"^[0-9a-f]{64}$")
        self.assertEqual(maya.file_url(m, "mmproj-F16.gguf"), "https://huggingface.co/unsloth/Qwen3.8-Flash-Next-GGUF/"
                         "resolve/766911a6b7369840a91dbcd95f9f997acaab6cd6/mmproj-F16.gguf")

    def test_no_vision(self):
        self.assertIsNone(maya.qwen_vision_step(self.a(no_vision=True), {}, {}, self.d, self.d, self.d / "m.gguf"))

    def test_download_declined(self):
        with patch.object(maya, "offer_download", lambda *a, **k: False):
            self.assertIsNone(maya.qwen_vision_step(self.a(), {}, {}, self.d, self.d, self.d / "m.gguf"))

    def test_on_by_default(self):
        mm = self.d / "vision" / "mmproj-F16.gguf"
        with patch.object(maya, "file_incomplete", lambda *a: None), patch.object(maya, "sha256_checked", lambda *a: True), \
                patch.object(maya, "vision_encoder_ready", lambda *a: True):
            v = maya.qwen_vision_step(self.a(), {}, {}, self.d, self.d, self.d / "m.gguf")
        self.assertEqual(v, {"exe": str(maya.VEXE), "mmproj": str(mm), "model": str(self.d / "m.gguf"), "gpu": True})
        with patch.object(maya, "file_incomplete", lambda *a: None), patch.object(maya, "sha256_checked", lambda *a: True), \
                patch.object(maya, "vision_encoder_ready", lambda *a: False):   # (the encoder did not compile: said)
            self.assertIsNone(maya.qwen_vision_step(self.a(), {}, {}, self.d, self.d, self.d / "m.gguf"))

    def test_config(self):
        """The config: "vision" and the engine's --vision with the encoder, neither without; a setup again writes them
        from this setup's step 7 (an earlier text-only config turns pictures on)."""
        pack = self.d / "pack"
        (pack / "tokenizer").mkdir(parents=True)
        v = {"exe": "/b/maya-vision", "mmproj": "/m/vision/mmproj-F16.gguf", "model": "/m/x.gguf", "gpu": True}
        a = type("A", (), dict(port=None, env=[], host=None, api_key=None))()
        with patch.object(maya, "ROOT", self.d), patch.object(maya, "write_run_script", lambda *x: self.d / "run"):
            old = self.d / (maya.Q.config_stem("qwen", "q5_k_m") + ".json")
            old.write_text(json.dumps({"args": ["--pack", str(pack)], "vision_off": v}))
            for vision in (v, None):
                p = maya.write_config_qwen(a, {"gpus": [{"index": 0}]}, {}, pack, self.d / "x.gguf", 65536,
                                           self.d, self.d, vision)
                c = json.loads(p.read_text())
                self.assertEqual((c.get("vision"), "--vision" in c["args"]), (vision, vision is not None))

    def test_config_again_keeps_the_servers_own_settings(self):
        # #1089: "model_management": false (and the port, the idle unload, ...) came back as the defaults after a setup
        pack = self.d / "pack"
        (pack / "tokenizer").mkdir(parents=True)
        own = {"host": "0.0.0.0", "port": 9001, "api_key": "k", "cors_origins": ["*"], "mcp_servers": {"a": 1},
               "model_management": False, "web_ui": False, "idle_unload_s": 900, "loop_guard": False,
               "fit_max_tokens": True}
        a = type("A", (), dict(port=None, env=[], host=None, api_key=None))()
        ports = []
        with patch.object(maya, "ROOT", self.d), \
                patch.object(maya, "write_run_script", lambda p, port: ports.append(port) or self.d / "run"):
            old = self.d / (maya.Q.config_stem("qwen", "q5_k_m") + ".json")
            old.write_text(json.dumps({"args": ["--pack", str(pack)], **own}))
            p = maya.write_config_qwen(a, {"gpus": [{"index": 0}]}, {}, pack, self.d / "x.gguf", 65536, self.d, self.d,
                                       None)
        c = json.loads(p.read_text())
        self.assertEqual(({k: c.get(k) for k in own}, ports), (own, [9001]))


UD = "ud-iq2_xs"
UD_SHARDS = [f"Qwen3.8-Flash-Next-UD-IQ2_XS-0000{i}-of-00003.gguf" for i in (1, 2, 3)]
UD_MTP = "mtp-Qwen3.8-Flash-Next-Q8_0.gguf"
UD_REV = "d96201194f103c906994f283f504209dc8d2a10c"


class UnslothUD(unittest.TestCase):
    """unsloth's Qwen3.8-Flash-Next UD-IQ2_XS: its names and ids, the pinned manifest (shards 1-2 and the MTP head
    from unsloth, the n-gram shard from Maya's repo), its config's defaults, and one copy of a shared file."""

    def setUp(self):
        self.d = Path(tempfile.mkdtemp())
        self.patches = [patch.object(maya, n, lambda *a, **k: None) for n in ("say", "ok", "warn", "step")]
        for p in self.patches:
            p.start()

    def tearDown(self):
        for p in self.patches:
            p.stop()
        shutil.rmtree(self.d, ignore_errors=True)

    def test_names_and_ids(self):
        self.assertEqual(Q.shown("qwen", UD, 79.97), "Qwen-3.8-Flash-Next · unsloth UD-IQ2_XS (80 GB)")
        self.assertEqual(Q.shown("qwen", "q5_k_m"), "Qwen-3.8-Flash-Next (CYBER-FROST) · Q5_K_M")   # (as before)
        self.assertEqual(Q.config_stem("qwen", UD), "maya-qwen-ud-iq2_xs")
        self.assertEqual(Q.config_stem("qwen", "q5_k_m"), "maya-cyber-frost")
        for name in ("qwen-ud-iq2_xs", "Qwen3.8-Flash-Next-UD-IQ2_XS", "qwen3.8-ud-iq2_xs"):
            self.assertEqual(Q.resolve(name), ("qwen", UD), name)
        self.assertEqual(Q.resolve("cyber-frost"), ("qwen", "q5_k_m"))
        self.assertEqual(maya.QWEN_QUANTS, ("q5_k_m", UD))

    def test_model_option(self):
        a = type("A", (), {"model": "qwen-ud-iq2_xs", "mm3_quant": None, "qwen_quant": None})()
        self.assertIsNone(maya.model_option(a))
        self.assertEqual((a.model, a.qwen_quant), (maya.QWEN, UD))
        a = type("A", (), {"model": "cyber-frost", "mm3_quant": None, "qwen_quant": None})()
        self.assertIsNone(maya.model_option(a))
        self.assertEqual(a.qwen_quant, "q5_k_m")
        a = type("A", (), {"model": "qwen-ud-iq2_xs", "mm3_quant": None, "qwen_quant": "q5_k_m"})()
        self.assertIn("--qwen-quant", maya.model_option(a))

    def test_manifest_pinned(self):
        m = maya.qwen_entry(UD)
        self.assertEqual((m["repo"], m["revision"], m["folder"]), ("unsloth/Qwen3.8-Flash-Next-GGUF", UD_REV, "UD-IQ2_XS"))
        self.assertEqual(list(m["files"]), UD_SHARDS + [UD_MTP])
        for name, sha in m["sha256"].items():
            self.assertRegex(sha, r"^[0-9a-f]{64}$", name)
        self.assertEqual((m["ngram"], m["mtp"]), (UD_SHARDS[2], UD_MTP))
        self.assertEqual(m["sha256"][UD_SHARDS[2]], "05716382c280d999b81afff92b2d527fadbfd926ac225ffdc273f2d1d13331c6")
        self.assertEqual(m["files"][UD_SHARDS[2]], 28800138432)
        self.assertAlmostEqual(m["download_gb"], 79.97, delta=0.01)
        u = "https://huggingface.co/unsloth/Qwen3.8-Flash-Next-GGUF/resolve/" + UD_REV
        self.assertEqual(maya.file_url(m, UD_SHARDS[0]), f"{u}/UD-IQ2_XS/{UD_SHARDS[0]}")
        self.assertEqual(maya.file_url(m, UD_SHARDS[1]), f"{u}/UD-IQ2_XS/{UD_SHARDS[1]}")
        self.assertEqual(maya.file_url(m, UD_MTP), f"{u}/{UD_MTP}")   # (the MTP head: the repo's top)
        # the n-gram table: Maya's own repo (its downloads counted there), byte for byte unsloth's shard
        self.assertEqual(maya.file_url(m, UD_SHARDS[2]),
                         "https://huggingface.co/peasantsmith/CYBER-FROST-3.8-PS-GUFF/resolve/"
                         f"b8069f8e31925001c5484cbb256daa3fdc0a3ca4/Qwen3.8-Flash-Next-ngram/{UD_SHARDS[2]}")
        self.assertEqual(maya.qwen_entry()["repo"], "peasantsmith/CYBER-FROST-3.8-PS-GUFF")   # (CYBER-FROST's: as before)
        self.assertNotIn("sources", maya.qwen_entry())

    def test_model_step_downloads_into_its_folder(self):
        seen = {}

        def offer(a, quant, d, shards, m):
            seen.update(quant=quant, d=d, shards=[s.name for s in shards], m=m)
            return False
        a = type("A", (), {"model_dir": None})()
        d = maya.qwen_dir(a, self.d, {"args": ["--native", str(self.d / "CYBER-FROST-3.8-PS" / "x.gguf")],
                                      "installer": {"qwen_quant": "q5_k_m"}}, UD)
        self.assertEqual(d, self.d / "Qwen3.8-Flash-Next-UD-IQ2_XS")   # (CYBER-FROST's folder is not this one's)
        with patch.object(maya, "offer_download", offer), patch.object(maya, "configs", lambda: []):
            self.assertIsNone(maya.qwen_model_step(a, d, UD, self.d))
        self.assertEqual((seen["d"], seen["shards"]), (d, UD_SHARDS + [UD_MTP]))
        self.assertEqual(seen["quant"], "Qwen-3.8-Flash-Next · unsloth UD-IQ2_XS (80 GB)")

    def test_config_defaults(self):
        """The model's own defaults in its config: the card's thinking-mode sampling (min_p 0 too), xhigh, its chat
        template from the pack's tokenizer, MTP loaded, INT8 KV, the n-gram shard memory-mapped; the experts' place by
        --expert-cache auto (this PC's VRAM / RAM)."""
        d = self.d / "Qwen3.8-Flash-Next-UD-IQ2_XS"
        pack = d / "pack"
        (pack / "tokenizer").mkdir(parents=True)
        (pack / "mtp").mkdir()
        (pack / "mtp" / "dense.txt").write_text("x")
        a = type("A", (), dict(port=None, env=[], host=None, api_key=None))()
        with patch.object(maya, "ROOT", self.d), patch.object(maya, "write_run_script", lambda *x: self.d / "run"):
            p = maya.write_config_qwen(a, {"gpus": [{"index": 0}, {"index": 1}]}, {}, pack, d / UD_SHARDS[0], 65536,
                                       self.d, d, None, UD, d / UD_SHARDS[2])
        self.assertEqual(p.name, "maya-qwen-ud-iq2_xs.json")
        c = json.loads(p.read_text())
        self.assertEqual(c["exe"], str(maya.QEXE))
        args = c["args"]
        val = lambda k: args[args.index(k) + 1]   # noqa: E731
        self.assertEqual((val("--native"), val("--ple-gguf")), (str(d / UD_SHARDS[0]), str(d / UD_SHARDS[2])))
        self.assertEqual((val("--ple-io"), val("--kv"), val("--expert-cache"), val("--mtp")), ("mmap", "int8", "auto",
                                                                                              str(pack / "mtp")))
        self.assertEqual(c["sampling"], {"temperature": 1.0, "top_p": 0.95, "top_k": 20, "min_p": 0.0})
        self.assertEqual((c["reasoning_effort"], c["model_name"], c["tokenizer"]),
                         ("xhigh", "qwen3.8-flash-next", str(pack / "tokenizer")))
        self.assertEqual((c["installer"]["qwen_quant"], c["installer"]["quant"]), (UD, "Qwen3.8-Flash-Next-UD-IQ2_XS"))
        self.assertEqual(Q.family_of(c), "qwen")
        self.assertEqual(Q.config_label(c), "Qwen-3.8-Flash-Next · unsloth UD-IQ2_XS")
        self.assertEqual(Q.model_defaults(c), ({"temperature": 1.0, "top_p": 0.95, "top_k": 20, "min_p": 0.0}, "xhigh"))
        # CYBER-FROST's config: its defaults as before (no min_p, the GGUF itself for the table, no --ple-io)
        with patch.object(maya, "ROOT", self.d), patch.object(maya, "write_run_script", lambda *x: self.d / "run"):
            p = maya.write_config_qwen(a, {"gpus": [{"index": 0}]}, {}, pack, self.d / "cf.gguf", 65536, self.d,
                                       self.d)
        c = json.loads(p.read_text())
        self.assertEqual(p.name, "maya-cyber-frost.json")
        self.assertEqual((c["sampling"], c["reasoning_effort"], c["model_name"]),
                         ({"temperature": 1.0, "top_p": 0.95, "top_k": 20}, "xhigh", "cyber-frost-3.8-ps"))
        self.assertNotIn("--ple-io", c["args"])
        self.assertEqual(c["args"][c["args"].index("--ple-gguf") + 1], str(self.d / "cf.gguf"))

    def test_config_again_keeps_what_maya_qwen_reads(self):
        """A setup again keeps the old config's engine options that maya-qwen reads, and runs maya-qwen."""
        d = self.d / "Qwen3.8-Flash-Next-UD-IQ2_XS"
        pack = d / "pack"
        (pack / "tokenizer").mkdir(parents=True)
        (self.d / "maya-qwen-ud-iq2_xs.json").write_text(json.dumps({"exe": "/b/maya", "args": [
            "--pack", str(pack), "--experts-from-gguf", "/m/x.gguf", "--pool-workers", "6", "--mtp-max-t", "1"],
            "env": {"MAYA_EXPERT_RAM_GB": "40"}}))
        a = type("A", (), dict(port=None, env=[], host=None, api_key=None))()
        for _ in range(2):   # (the second keeps what the first wrote)
            with patch.object(maya, "ROOT", self.d), patch.object(maya, "write_run_script", lambda *x: self.d / "run"):
                p = maya.write_config_qwen(a, {"gpus": [{"index": 0}]}, {}, pack, d / UD_SHARDS[0], 65536, self.d, d,
                                           None, UD, d / UD_SHARDS[2])
            c = json.loads(p.read_text())
            args = c["args"]
            self.assertEqual((c["exe"], args[args.index("--pool-workers") + 1], args[args.index("--mtp-max-t") + 1],
                              args[args.index("--ram-experts-gb") + 1]), (str(maya.QEXE), "6", "1", "40"))
            self.assertNotIn("--experts-from-gguf", args)
            self.assertNotIn("env", c)

    def test_choose_quant(self):
        a = type("A", (), {"qwen_quant": None, "yes": True})()
        with patch.object(maya, "choose", lambda t, i, rows, default, yes: default):
            self.assertEqual(maya.choose_qwen_quant(a, {}), "q5_k_m")
            self.assertEqual(maya.choose_qwen_quant(a, {"installer": {"qwen_quant": UD}}), UD)
        a.qwen_quant = UD
        self.assertEqual(maya.choose_qwen_quant(a, {}), UD)

    def test_shared_file_one_copy(self):
        """A file another Qwen setup has (the mmproj: CYBER-FROST's and the base model's are the same bytes) is
        hard-linked by its size and sha256 - never by its name alone - with its sha256 record."""
        import hashlib
        body = b"mmproj" * 1000
        sha = hashlib.sha256(body).hexdigest()
        src = self.d / "CYBER-FROST-3.8-PS" / "vision" / "mmproj-F16.gguf"
        src.parent.mkdir(parents=True)
        src.write_bytes(body)
        dst = self.d / "Qwen3.8-Flash-Next-UD-IQ2_XS" / "vision" / "mmproj-F16.gguf"
        with patch.object(maya, "configs", lambda: []):
            places = maya.qwen_places(self.d, "vision/mmproj-F16.gguf")
            self.assertIsNone(maya.link_published(dst, len(body), "0" * 64, places))   # (another file: not linked)
            self.assertFalse(dst.exists())
            self.assertEqual(maya.link_published(dst, len(body), sha, places), src)
        self.assertTrue(dst.exists())
        self.assertTrue(os.path.samefile(src, dst))
        self.assertIn("mmproj-F16.gguf", json.loads((dst.parent / maya.VERIFIED).read_text()))


class Engine(unittest.TestCase):
    """maya-qwen's build in build-qwen/ and maya-qwen4's in build-qwen4/: their configure lines, their stamps, and
    their rebuild at a start; cmake replaced."""

    def setUp(self):
        self.d = Path(tempfile.mkdtemp())
        self.qbuild, self.q4build = self.d / "build-qwen", self.d / "build-qwen4"
        self.qbuild.mkdir()
        self.q4build.mkdir()
        self.nvcc = self.d / "nvcc"
        self.nvcc.touch()
        self.source = ["v1"]
        self.confs, self.bats = [], []

        def steps(conf, build, env, bat, **kw):
            self.confs.append((conf, build[build.index("--target") + 1], kw.get("log")))
            self.bats.append(bat)
            q4 = "-DMAYA_QWEN_GEOMETRY=q4_lite" in conf
            (Path(conf[conf.index("-B") + 1]) / ("maya-qwen4" if q4 else "maya-qwen")).touch()
            return None

        def stop(msg, hint=None, **kw):
            raise SystemExit(msg)

        rocm = (Path("/opt/rocm"), Path("/opt/rocm/llvm/bin/clang++"), Path("/opt/rocm/bin"), {})
        self.patches = [patch.object(maya, "QBUILD", self.qbuild),
                        patch.object(maya, "QEXE", self.qbuild / "maya-qwen"),
                        patch.object(maya, "QSTAMP", self.qbuild / "MAYA-BUILD.json"),
                        patch.object(maya, "Q4BUILD", self.q4build),
                        patch.object(maya, "Q4EXE", self.q4build / "maya-qwen4"),
                        patch.object(maya, "Q4STAMP", self.q4build / "MAYA-BUILD.json"),
                        patch.object(maya, "STAMP", self.d / "build" / "MAYA-BUILD.json"),
                        patch.object(maya, "say"), patch.object(maya, "ok"), patch.object(maya, "fail", side_effect=stop),
                        patch.object(maya, "configs", return_value=[]),
                        patch.object(maya.S, "source_hash", side_effect=lambda *_: self.source[0]),
                        patch.object(maya, "pick_cmake", return_value="cmake"),
                        patch.object(maya, "venv_tool", return_value=None),
                        patch.object(maya.shutil, "which", return_value=None),
                        patch.object(maya, "toolchain_for", side_effect=lambda archs, nv, hc: (str(self.nvcc), None)),
                        patch.object(maya, "toolkit_root_defs", return_value=[]),
                        patch.object(maya, "cuda_lib_dirs", return_value=[]),
                        patch.object(maya, "hip_toolchain", return_value=rocm),
                        patch.object(maya, "hip_clang", return_value=rocm[1]),
                        patch.object(maya, "cmake_steps", side_effect=steps)]
        for p in self.patches:
            p.start()

    def tearDown(self):
        for p in reversed(self.patches):
            p.stop()
        shutil.rmtree(self.d, ignore_errors=True)

    def args(self, rebuild=False):
        return type("A", (), dict(rebuild=rebuild, nvcc=None, host_compiler=None))()

    def test_cuda_configure(self):
        """flash_next from src/qwen into build-qwen/, target strata; Volta takes Strata's sm_60 community build."""
        meta = maya.qwen_build_step(self.args(), {"gpus": [{"index": 1}], "archs": [70], "nvcc": "x"})
        conf, target, log = self.confs[-1]
        self.assertEqual((conf[conf.index("-S") + 1], conf[conf.index("-B") + 1], target, log),
                         (str(maya.ROOT / "src" / "qwen"), str(self.qbuild), "strata", "build-qwen.log"))
        for flag in ("-DMAYA_QWEN_GEOMETRY=flash_next", "-DMAYA_QWEN_BUILD_TESTS=OFF", "-DMAYA_QWEN_ENABLE_CUDA=ON",
                     "-DMAYA_QWEN_EXPERIMENTAL_SM60=ON", "-DCMAKE_CUDA_ARCHITECTURES=70",
                     f"-DCMAKE_CUDA_COMPILER={self.nvcc}"):
            self.assertIn(flag, conf)
        self.assertEqual((meta["backend"], meta["archs"], meta["gpu_ids"], meta["nvcc"]),
                         ("cuda", [70], [1], str(self.nvcc)))
        self.assertEqual(json.loads((self.qbuild / "MAYA-BUILD.json").read_text()), meta)
        maya.qwen_build_step(self.args(rebuild=True), {"gpus": [{"index": 0}], "archs": [86], "nvcc": "x"})
        self.assertIn("-DMAYA_QWEN_EXPERIMENTAL_SM60=OFF", self.confs[-1][0])

    def test_built_once_per_source(self):
        """The same source and cards: the build kept; a changed source, or a card it lacks, compiles again."""
        pc = {"gpus": [{"index": 0}], "archs": [86], "nvcc": "x"}
        maya.qwen_build_step(self.args(), pc)
        maya.qwen_build_step(self.args(), pc)
        self.assertEqual(len(self.confs), 1)
        maya.qwen_build_step(self.args(), {"gpus": [{"index": 0}], "archs": [89], "nvcc": "x"})
        self.source[0] = "v2"
        maya.qwen_build_step(self.args(), {"gpus": [{"index": 0}], "archs": [89], "nvcc": "x"})
        self.assertEqual(len(self.confs), 3)

    def test_amd_wave32_only(self):
        """AMD: the wave32 GPUs compiled for; a PC with only wave64 GPUs stops with the reason."""
        pc = {"backend": "hip", "rocm": "/opt/rocm", "gpus": [{"index": 0}, {"index": 1}],
              "archs": ["gfx1100", "gfx942"]}
        meta = maya.qwen_build_step(self.args(), pc)
        conf = self.confs[-1][0]
        self.assertIn("-DCMAKE_HIP_ARCHITECTURES=gfx1100", conf)
        self.assertIn("-DMAYA_QWEN_ENABLE_HIP=ON", conf)
        self.assertEqual((meta["backend"], meta["archs"], meta["rocm"]), ("hip", ["gfx1100"], "/opt/rocm"))
        with self.assertRaises(SystemExit):
            maya.qwen_build_step(self.args(), dict(pc, archs=["gfx942"]))
        self.assertEqual(len(self.confs), 1)

    def test_a_build_folder_per_backend(self):
        """AMD's maya-qwen is built in build-qwen-hip/, NVIDIA's in build-qwen/, as Maya's other engines; maya-qwen4
        likewise in build-qwen4-hip/ and build-qwen4/."""
        with patch.object(maya, "ROOT", self.d):
            maya.select_build_backend("hip")
            hip = (maya.QBUILD, maya.QEXE.parent, maya.QSTAMP, maya.Q4BUILD, maya.Q4EXE, maya.Q4STAMP)
            maya.select_build_backend("cuda")
            cuda = (maya.QBUILD, maya.QEXE.parent, maya.QSTAMP, maya.Q4BUILD, maya.Q4EXE, maya.Q4STAMP)
        maya.select_build_backend("cuda")
        h, h4, c, c4 = (self.d / n for n in ("build-qwen-hip", "build-qwen4-hip", "build-qwen", "build-qwen4"))
        self.assertEqual(hip, (h, h, h / "MAYA-BUILD.json", h4, h4 / "maya-qwen4", h4 / "MAYA-BUILD.json"))
        self.assertEqual(cuda, (c, c, c / "MAYA-BUILD.json", c4, c4 / "maya-qwen4", c4 / "MAYA-BUILD.json"))

    def test_qwen4_configure(self):
        """q4_lite from src/qwen into build-qwen4/, as maya-qwen4, with its own stamp; maya-qwen's build untouched."""
        meta = maya.qwen_build_step(self.args(), {"gpus": [{"index": 1}], "archs": [86], "nvcc": "x"}, "q4_lite")
        conf, target, log = self.confs[-1]
        self.assertEqual((conf[conf.index("-B") + 1], target, log, self.bats[-1]),
                         (str(self.q4build), "strata", "build-qwen4.log", "build-maya-qwen4.bat"))
        self.assertIn("-DMAYA_QWEN_GEOMETRY=q4_lite", conf)
        self.assertNotIn("-DMAYA_QWEN_GEOMETRY=flash_next", conf)
        self.assertEqual((meta["geometry"], meta["archs"]), ("q4_lite", [86]))
        self.assertEqual(json.loads((self.q4build / "MAYA-BUILD.json").read_text()), meta)
        self.assertFalse((self.qbuild / "MAYA-BUILD.json").exists())

    def test_each_program_built_once(self):
        """maya-qwen and maya-qwen4 from the same source: each compiled once, each kept after."""
        pc = {"gpus": [{"index": 0}], "archs": [86], "nvcc": "x"}
        for geometry in ("flash_next", "q4_lite", "flash_next", "q4_lite"):
            maya.qwen_build_step(self.args(), pc, geometry)
        self.assertEqual([c[0][c[0].index("-B") + 1] for c in self.confs], [str(self.qbuild), str(self.q4build)])

    def test_cards_of_each_programs_configs(self):
        """A maya-qwen config's card goes into maya-qwen's build, not into maya-qwen4's."""
        cfg = self.d / "maya-qwen.json"
        cfg.write_text(json.dumps({"exe": str(self.qbuild / "maya-qwen"), "gpu": [1]}))
        pc = {"gpus": [{"index": 0}], "archs": [86], "nvcc": "x"}
        with patch.object(maya, "configs", return_value=[cfg]), patch.object(maya.S, "gpus", return_value=[]), \
                patch.object(maya, "config_gpu_archs", return_value={75}), \
                patch.object(maya, "nvcc_builds", return_value=True):
            self.assertEqual(maya.qwen_build_step(self.args(), pc, "q4_lite")["archs"], [86])
            self.assertEqual(maya.qwen_build_step(self.args(), pc)["archs"], [75, 86])

    def test_start_after_an_update(self):
        """A start of a maya-qwen config compiles it again when src/qwen changed, as its stamp says, and only then."""
        maya.qwen_build_step(self.args(), {"gpus": [{"index": 2}], "archs": [86], "nvcc": "x"})
        cfg = {"exe": str(self.qbuild / "maya-qwen"), "gpu": [2]}
        maya.refresh_engine(cfg)
        self.assertEqual(len(self.confs), 1)
        self.source[0] = "v2"
        maya.refresh_engine(cfg)
        self.assertEqual(len(self.confs), 2)
        self.assertIn("-DCMAKE_CUDA_ARCHITECTURES=86", self.confs[-1][0])
        self.assertEqual(json.loads((self.qbuild / "MAYA-BUILD.json").read_text())["src"], "v2")
        self.nvcc.unlink()
        self.source[0] = "v3"
        with self.assertRaises(SystemExit):
            maya.refresh_engine(cfg)

    def test_qwen4_start_after_an_update(self):
        """A start of a maya-qwen4 config compiles maya-qwen4 again when src/qwen changed, and only it."""
        maya.qwen_build_step(self.args(), {"gpus": [{"index": 0}], "archs": [86], "nvcc": "x"})
        maya.qwen_build_step(self.args(), {"gpus": [{"index": 0}], "archs": [86], "nvcc": "x"}, "q4_lite")
        self.source[0] = "v2"
        maya.refresh_engine({"exe": str(self.q4build / "maya-qwen4"), "gpu": [0]})
        self.assertEqual(len(self.confs), 3)
        self.assertIn("-DMAYA_QWEN_GEOMETRY=q4_lite", self.confs[-1][0])
        self.assertEqual(json.loads((self.q4build / "MAYA-BUILD.json").read_text())["src"], "v2")
        self.assertEqual(json.loads((self.qbuild / "MAYA-BUILD.json").read_text())["src"], "v1")


class OldEngineConfig(unittest.TestCase):
    """A Qwen-3.8 config of the `maya` engine moves to maya-qwen at a start: its program and args written back,
    maya-qwen compiled first with the old engine's toolchain when it is not there, and on a wave64 AMD GPU a stop with
    the config as it was; cmake replaced."""

    def setUp(self):
        self.d = Path(tempfile.mkdtemp())
        self.qbuild, build = self.d / "build-qwen", self.d / "build"
        self.qbuild.mkdir()
        build.mkdir()
        self.nvcc = self.d / "nvcc"
        self.nvcc.touch()
        self.confs, self.said, self.amd = [], [], []

        def steps(conf, build, env, bat, **kw):
            self.confs.append(conf)
            (Path(conf[conf.index("-B") + 1]) / "maya-qwen").touch()
            return None

        def stop(msg, hint=None, **kw):
            raise SystemExit(f"{msg} ({hint})")

        rocm = (Path("/opt/rocm"), Path("/opt/rocm/llvm/bin/clang++"), Path("/opt/rocm/bin"), {})
        self.patches = [patch.object(maya, "QBUILD", self.qbuild),
                        patch.object(maya, "QEXE", self.qbuild / "maya-qwen"),
                        patch.object(maya, "QSTAMP", self.qbuild / "MAYA-BUILD.json"),
                        patch.object(maya, "EXE", build / "maya"),
                        patch.object(maya, "STAMP", build / "MAYA-BUILD.json"),
                        patch.object(maya, "WIN", False),
                        patch.object(maya, "say"), patch.object(maya, "ok", side_effect=self.said.append),
                        patch.object(maya, "fail", side_effect=stop),
                        patch.object(maya.S, "source_hash", return_value="v1"),
                        patch.object(maya.S, "amd_gpus", side_effect=lambda *_: self.amd),
                        patch.object(maya, "pick_cmake", return_value="cmake"),
                        patch.object(maya, "venv_tool", return_value=None),
                        patch.object(maya.shutil, "which", return_value=None),
                        patch.object(maya, "toolkit_root_defs", return_value=[]),
                        patch.object(maya, "cuda_lib_dirs", return_value=[]),
                        patch.object(maya, "hip_toolchain", return_value=rocm),
                        patch.object(maya, "hip_clang", return_value=rocm[1]),
                        patch.object(maya, "cmake_steps", side_effect=steps)]
        for p in self.patches:
            p.start()

    def tearDown(self):
        for p in reversed(self.patches):
            p.stop()
        shutil.rmtree(self.d, ignore_errors=True)

    def config(self, **kw) -> tuple:
        """An old setup's config (its exe build/maya), with the old engine's --experts-from-gguf."""
        c = qwen_cfg(self.d)
        c["args"] += ["--experts-from-gguf", "auto", "--kv", "int8"]
        c.update(kw)
        p = self.d / "maya-cyber-frost.json"
        p.write_text(json.dumps(c, indent=1))
        return p, c

    def old_stamp(self, meta: dict) -> None:
        (self.d / "build" / "MAYA-BUILD.json").write_text(json.dumps(meta))

    def test_moves_to_maya_qwen(self):
        """exe maya-qwen, --experts-from-gguf and its value gone, the other args in their order; one line says so."""
        (self.qbuild / "maya-qwen").touch()
        p, c = self.config()
        want = c["args"][:c["args"].index("--experts-from-gguf")] + ["--kv", "int8"]
        maya.move_to_maya_qwen(p, c)
        out = json.loads(p.read_text())
        self.assertEqual((out["exe"], out["args"]), (str(self.qbuild / "maya-qwen"), want))
        self.assertEqual((c["exe"], c["args"]), (out["exe"], out["args"]))
        self.assertEqual(self.confs, [])
        self.assertEqual(len(self.said), 1)
        self.assertIn(p.name, self.said[0])

    def test_ram_cap_moves_to_the_flag(self):
        """The old engine's MAYA_EXPERT_RAM_GB: maya-qwen's --ram-experts-gb, out of the env; other variables stay."""
        (self.qbuild / "maya-qwen").touch()
        for i, (gb, more) in enumerate((("40", {"TZ": "UTC"}), ("0", None))):
            c = {**qwen_cfg(self.d / str(i)), "env": {"MAYA_EXPERT_RAM_GB": gb, **(more or {})}}
            p = self.d / f"c{i}.json"
            p.write_text(json.dumps(c))
            maya.move_to_maya_qwen(p, c)
            out = json.loads(p.read_text())
            self.assertEqual((out["args"][-2:], out.get("env")), (["--ram-experts-gb", gb], more))

    def test_other_configs_stay(self):
        """GLM on build/maya, Qwen-3.8 already on maya-qwen and Qwen4 on maya-qwen4: nothing written."""
        (self.qbuild / "maya-qwen").touch()
        glm = {"exe": str(self.d / "build" / "maya"), "args": ["--glm-pack", "/p", "--experts-from-gguf", "auto"]}
        moved = {**qwen_cfg(self.d), "exe": str(self.qbuild / "maya-qwen")}
        q4 = {"exe": "/b/maya-qwen4", "args": ["--pack", "/p", "--ple-gguf", "/g"], "installer": {"family": "qwen4"}}
        for c in (glm, moved, q4):
            with self.subTest(exe=c["exe"]):
                p = self.d / "c.json"
                p.write_text(json.dumps(c))
                before = p.read_bytes()
                maya.move_to_maya_qwen(p, json.loads(before))
                self.assertEqual(p.read_bytes(), before)
        self.assertEqual(self.said, [])

    def test_compiled_with_the_old_engines_nvcc(self):
        """maya-qwen not there: compiled for the old engine's cards with its nvcc, then the config moves."""
        self.old_stamp({"src": "v0", "archs": [86], "nvcc": str(self.nvcc), "host_compiler": None})
        p, c = self.config()
        maya.move_to_maya_qwen(p, c)
        conf = self.confs[0]
        for flag in ("-DMAYA_QWEN_GEOMETRY=flash_next", "-DMAYA_QWEN_ENABLE_CUDA=ON", "-DCMAKE_CUDA_ARCHITECTURES=86",
                     f"-DCMAKE_CUDA_COMPILER={self.nvcc}"):
            self.assertIn(flag, conf)
        self.assertEqual(json.loads(p.read_text())["exe"], str(self.qbuild / "maya-qwen"))

    def test_compiled_for_the_old_engines_wave32_gpus(self):
        """AMD: the old engine's ROCm and its wave32 archs."""
        self.old_stamp({"backend": "hip", "src": "v0", "archs": ["gfx1100", "gfx942"], "rocm": "/opt/rocm"})
        self.amd[:] = [{"index": 0, "arch": "gfx1100"}]
        p, c = self.config(backend="hip")
        maya.move_to_maya_qwen(p, c)
        conf = self.confs[0]
        self.assertIn("-DMAYA_QWEN_ENABLE_HIP=ON", conf)
        self.assertIn("-DCMAKE_HIP_ARCHITECTURES=gfx1100", conf)
        self.assertEqual(json.loads(p.read_text())["exe"], str(self.qbuild / "maya-qwen"))

    def test_wave64_gpu_stops_with_the_config_as_it_was(self):
        (self.qbuild / "maya-qwen").touch()
        self.amd[:] = [{"index": 0, "arch": "gfx942"}]
        p, c = self.config(backend="hip")
        before = p.read_bytes()
        with self.assertRaises(SystemExit) as e:
            maya.move_to_maya_qwen(p, c)
        self.assertIn("gfx942", str(e.exception))
        self.assertEqual((p.read_bytes(), self.confs), (before, []))

    def test_no_compiler_stops_with_the_config_as_it_was(self):
        """No old stamp, or its nvcc gone: a stop that names the setup."""
        p, _ = self.config()
        before = p.read_bytes()
        for stamp in (None, {"src": "v0", "archs": [86], "nvcc": str(self.d / "gone" / "nvcc")}):
            with self.subTest(stamp=stamp):
                if stamp:
                    self.old_stamp(stamp)
                with self.assertRaises(SystemExit) as e:
                    maya.move_to_maya_qwen(p, json.loads(before))
                self.assertIn("--setup", str(e.exception))
                self.assertEqual((p.read_bytes(), self.confs), (before, []))


if __name__ == "__main__":
    unittest.main()
