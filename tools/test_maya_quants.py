"""tools/test_maya_quants.py - the quants' names (maya_quants.py): the model first, the tier by its experts' bits -
the setup ids and every name used before as aliases (--model, --ds4-quant, --mm3-quant), the names on screen, configs
written by earlier releases still loaded and shown, MiniMax's GGUFs under the scheme (files, repo folders, config) and
DeepSeek's context recommended by the PC's memory.  No GPU, no network.

    python -m unittest tools.test_maya_quants -v
"""
from pathlib import Path
import json
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parent)]
import maya  # noqa: E402
import maya_quants as Q  # noqa: E402

# old name -> (family, the setup's key): every --model / --ds4-quant / --mm3-quant value of v1.1.29 and before
ALIASES = {
    "Maya-S-v2-IQ2_XXS": ("glm", "Maya-S-v2-IQ2_XXS"), "Maya-S24": ("glm", "Maya-S24"), "Maya-M": ("glm", "Maya-M"),
    "Maya-XS-IQ1_S": ("glm", "Maya-XS-IQ1_S"),
    "Maya-M-Derisked": ("glm", "Maya-M-Derisked"), "Maya-L": ("glm", "Maya-L"),
    "EXL3-3.05bpw": ("glm", "EXL3-3.05bpw"), "EXL3-4.05bpw": ("glm", "EXL3-4.05bpw"),
    "EXL3-sc_4.10bpw": ("glm", "EXL3-sc_4.10bpw"),
    "DeepSeek-V4.1-Flash-1017": ("deepseek", None), "MiniMax-M3.1-Flash": ("minimax", None),
}
# the setup ids (new) -> (family, key, what the picker and the dashboard show)
IDS = {
    "glm-maya-s": ("glm", "Maya-S-v2-IQ2_XXS", "GLM-5.3-Flash · Maya-S"),
    "glm-maya-s24": ("glm", "Maya-S24", "GLM-5.3-Flash · Maya-S24"),
    "glm-maya-xs": ("glm", "Maya-XS-IQ1_S", "GLM-5.3-Flash · Maya-XS"),
    "glm-maya-m": ("glm", "Maya-M", "GLM-5.3-Flash · Maya-M"),
    "glm-maya-m-derisked": ("glm", "Maya-M-Derisked", "GLM-5.3-Flash · Maya-M-Derisked"),
    "glm-maya-l": ("glm", "Maya-L", "GLM-5.3-Flash · Maya-L"),
    "deepseek-1214-maya-xs": ("deepseek", "1214-maya-xs", "DeepSeek V4.1 1214 · Maya-XS"),
    "deepseek-1214-maya-s": ("deepseek", "1214-maya-s", "DeepSeek V4.1 1214 · Maya-S"),
    "deepseek-1214-maya-m": ("deepseek", "1214-maya-m", "DeepSeek V4.1 1214 · Maya-M"),
    "deepseek-maya-xs": ("deepseek", "maya-xs", "DeepSeek V4.1 · Maya-XS"),
    "deepseek-maya-s": ("deepseek", "maya-s", "DeepSeek V4.1 · Maya-S"),
    "deepseek-maya-m": ("deepseek", "maya-m", "DeepSeek V4.1 · Maya-M"),
    "minimax-maya-xs": ("minimax", "gguf-xs", "MiniMax M3.1 · Maya-XS"),
    "minimax-maya-s": ("minimax", "gguf-s", "MiniMax M3.1 · Maya-S"),
    "hy4.1-flash-maya-xs": ("hy4", "41-maya-xs", "Hy4.1-Flash · Maya-XS"),
    "hy4.1-flash-maya-s": ("hy4", "41-maya-s", "Hy4.1-Flash · Maya-S"),
    "hy4.1-flash-maya-m": ("hy4", "41-maya-m", "Hy4.1-Flash · Maya-M"),
    "hy4.1-flash-maya-l": ("hy4", "41-maya-l", "Hy4.1-Flash · Maya-L"),
    "hy4-flash-maya-xs": ("hy4", "maya-xs", "Hy4-Flash · Maya-XS"),
    "hy4-flash-maya-s": ("hy4", "maya-s", "Hy4-Flash · Maya-S"),
    "hy4-flash-maya-m": ("hy4", "maya-m", "Hy4-Flash · Maya-M"),
    "hy4-flash-maya-l": ("hy4", "maya-l", "Hy4-Flash · Maya-L"),
    # (Ling-3.2-air: Maya-M and Maya-L are named here and offered once their files exist - tools/test_setup_ling.py)
    "ling-3.2-air-maya-s": ("ling", "maya-s", "Ling-3.2-air · Maya-S"),
    "ling-3.2-air-maya-m": ("ling", "maya-m", "Ling-3.2-air · Maya-M"),
    "ling-3.2-air-maya-l": ("ling", "maya-l", "Ling-3.2-air · Maya-L"),
    "nemochonk-maya-xs": ("nemochonk", "maya-xs", "NemoChonk Nano 95B-A7B · Maya-XS"),
    "nemochonk-maya-s": ("nemochonk", "maya-s", "NemoChonk Nano 95B-A7B · Maya-S"),
    "nemochonk-maya-m": ("nemochonk", "maya-m", "NemoChonk Nano 95B-A7B · Maya-M"),
    "nemochonk-maya-l": ("nemochonk", "maya-l", "NemoChonk Nano 95B-A7B · Maya-L"),
}


def args(**kw):
    base = dict(model=None, ds4_quant=None, mm3_quant=None, model_dir=None, gguf_dir=None, draft=None, backend="cuda",
                yes=True, check=False, port=None, host=None, api_key=None, env=[], no_vision=False)
    base.update(kw)
    return SimpleNamespace(**base)


class ModelDefaults(unittest.TestCase):
    """Each model's own sampling and thinking level, from its developer (MODEL_DEFAULTS): what the setup writes for
    every quant of it, the dashboard's switch writes, and a config without them runs with."""

    def test_the_published_values(self):
        self.assertEqual(Q.MODEL_DEFAULTS["glm"], ({"temperature": 1.0, "top_p": 0.95}, "max"))
        self.assertEqual(Q.MODEL_DEFAULTS["deepseek"], ({"temperature": 1.0, "top_p": 1.0}, "high"))
        self.assertEqual(Q.MODEL_DEFAULTS["minimax"], ({"temperature": 1.0, "top_p": 0.95}, "auto"))
        self.assertEqual(Q.MODEL_DEFAULTS["qwen"], ({"temperature": 1.0, "top_p": 0.95, "top_k": 20}, "xhigh"))
        self.assertEqual(Q.MODEL_DEFAULTS["nemochonk"], ({"temperature": 1.0, "top_p": 1.0, "min_p": 0.005}, "high"))
        self.assertEqual((maya.NEMOCHONK_SAMPLING, maya.NEMOCHONK_EFFORT), Q.MODEL_DEFAULTS["nemochonk"])
        self.assertEqual((maya.QWEN_SAMPLING, maya.QWEN_EFFORT), Q.MODEL_DEFAULTS["qwen"])
        self.assertEqual(Q.model_defaults({"exe": "/b/maya", "args": ["--pack", "/p", "--ple-gguf", "/g"]}),
                         ({"temperature": 1.0, "top_p": 0.95, "top_k": 20}, "xhigh"))

    def test_the_setup_writes_them(self):
        self.assertEqual((maya.SAMPLING, maya.EFFORT), Q.MODEL_DEFAULTS["glm"])
        self.assertEqual((maya.DS4_SAMPLING, maya.DS4_EFFORT), Q.MODEL_DEFAULTS["deepseek"])
        self.assertEqual((maya.MM3_SAMPLING, maya.MM3_EFFORT), Q.MODEL_DEFAULTS["minimax"])

    def test_by_the_configs_model(self):
        for cfg, fam in (({"exe": "/b/maya", "args": ["--glm-pack", "/p"]}, "glm"),
                         ({"exe": "/b/maya-ds4", "args": ["--pack", "/p"]}, "deepseek"),
                         ({"exe": "/b/maya-ds4", "args": ["--pack", "/p"], "installer": {"ds4_quant": "abliterated-128g"}},
                          "deepseek"),
                         ({"exe": "/b/maya-mm3", "args": ["--pack", "/p"]}, "minimax")):
            s, e = Q.model_defaults(cfg)
            self.assertEqual((s, e), Q.MODEL_DEFAULTS[fam], fam)
            s["temperature"] = 0                                           # (a copy: the table stays)
            self.assertNotEqual(Q.MODEL_DEFAULTS[fam][0]["temperature"], 0)


class Aliases(unittest.TestCase):
    def test_setup_ids(self):
        for i, (family, key, shown) in IDS.items():
            self.assertEqual(Q.resolve(i), (family, key), i)
            self.assertEqual(Q.resolve(i.upper()), (family, key), i)          # (any case)
            self.assertEqual(Q.setup_id(family, key), i)
            self.assertEqual(Q.shown(family, key), shown)
        self.assertEqual(sorted(IDS), sorted(i for _, _, _, i in Q.QUANTS))

    def test_full_names_model_first(self):
        self.assertEqual(Q.full_name("minimax", "gguf-xs"), "MiniMax-M3.1-Flash-Maya-XS")
        self.assertEqual(Q.full_name("deepseek", "maya-xs"), "DeepSeek-V4.1-Flash-1017-Maya-XS")
        self.assertEqual(Q.full_name("glm", "Maya-S-v2-IQ2_XXS"), "GLM-5.3-Flash-Maya-S")
        for family, key, _ in IDS.values():
            self.assertEqual(Q.resolve(Q.full_name(family, key)), (family, key))
        self.assertEqual(maya.MM3_QUANTS["gguf-xs"], Q.full_name("minimax", "gguf-xs"))   # (its folder on this PC)

    def test_old_names_still_work(self):
        for old, hit in ALIASES.items():
            self.assertEqual(Q.resolve(old, list(maya.MODELS)), hit, old)
        self.assertEqual(set(maya.MODELS) - {k for k in ALIASES}, set())     # (every GLM download kept)
        self.assertIsNone(Q.resolve("Maya-XS", list(maya.MODELS)))           # (a bare tier names no model)
        self.assertIsNone(Q.resolve("glm-maya-zz", list(maya.MODELS)))

    def test_shown_never_a_bare_tier(self):
        for family, key, _ in IDS.values():
            base = Q.SHOWN_KEY.get((family, key), Q.SHOWN[family])
            self.assertTrue(Q.shown(family, key).startswith(base + " · "))
        self.assertEqual(Q.shown("minimax", "gguf-xs", 92.98), "MiniMax M3.1 · Maya-XS (93 GB)")
        self.assertEqual(Q.shown("deepseek", "gguf-q8"), "DeepSeek V4.1 · UD-Q8_K_XL")
        self.assertEqual(Q.shown("minimax", "exl3"), "MiniMax M3.1 · EXL3 3.5 bpw")
        self.assertEqual(Q.shown("glm", "EXL3-3.05bpw"), "GLM-5.3-Flash · EXL3-3.05bpw")
        self.assertEqual(Q.shown("glm", "UD-Q2_K_XL"), "GLM-5.3-Flash · UD-Q2_K_XL")   # (a GGUF of the user's: its name)
        self.assertEqual(Q.shown("deepseek"), "DeepSeek V4.1")


class ModelOption(unittest.TestCase):
    """--model as typed -> what the setup reads: the old values as before, the new ids to the same."""

    def run_opt(self, **kw):
        a = args(**kw)
        return maya.model_option(a), a

    def test_new_ids(self):
        why, a = self.run_opt(model="minimax-maya-xs")
        self.assertEqual((why, a.model, a.mm3_quant), (None, maya.MM3, "gguf-xs"))
        why, a = self.run_opt(model="deepseek-maya-xs")
        self.assertEqual((why, a.model, a.ds4_quant), (None, maya.DS4, "maya-xs"))
        why, a = self.run_opt(model="GLM-Maya-S")
        self.assertEqual((why, a.model), (None, "Maya-S-v2-IQ2_XXS"))
        self.assertEqual(maya.choose_family(a, {}), "glm")
        self.assertEqual(maya.choose_model(a, Path("/m"), {}), ("download", "Maya-S-v2-IQ2_XXS"))

    def test_old_values_unchanged(self):
        for old in ("Maya-S24", "Maya-L", "EXL3-sc_4.10bpw"):
            why, a = self.run_opt(model=old)
            self.assertEqual((why, a.model), (None, old))
        why, a = self.run_opt(model=maya.DS4, ds4_quant="maya-xs")
        self.assertEqual((why, a.model, a.ds4_quant), (None, maya.DS4, "maya-xs"))
        why, a = self.run_opt(model=maya.MM3, mm3_quant="gguf-xs")
        self.assertEqual((why, a.model, a.mm3_quant), (None, maya.MM3, "gguf-xs"))
        why, a = self.run_opt(model=maya.MM3, mm3_quant="maya-s")              # (the tier, as --ds4-quant takes it)
        self.assertEqual((why, a.mm3_quant), (None, "gguf-s"))
        why, a = self.run_opt()
        self.assertEqual((why, a.model), (None, None))

    def test_errors(self):
        why, _ = self.run_opt(model="Maya-XS")
        self.assertIn("not a model Maya knows", why)
        self.assertIn("minimax-maya-xs", why)
        why, _ = self.run_opt(model="minimax-maya-xs", mm3_quant="gguf-s")
        self.assertIn("give one of them", why)
        why, a = self.run_opt(model="minimax-maya-xs", mm3_quant="gguf-xs")    # (the same quant twice: fine)
        self.assertIsNone(why)

    def test_command_line(self):
        """The parser takes any name (no fixed choices) and refuses an unknown one with the list."""
        r = subprocess.run([sys.executable, str(Path(maya.__file__)), "--model", "glm-maya-zz", "--check"],
                           capture_output=True, text=True, timeout=120, env=dict(maya.os.environ, MAYA_SH="1"))
        self.assertEqual(r.returncode, 2, r.stderr)
        self.assertIn("not a model Maya knows", r.stderr)


def v1129_configs(root: Path) -> dict:
    """Configs as v1.1.29 wrote them (DeepSeek's without its family in the installer record, as before v1.1.24)."""
    cfgs = {
        "maya-maya-s24.json": {"exe": str(root / "build/maya"), "args": ["--glm-pack", "/m/Maya-S24/pack",
                                                                           "--max-context", "65536"],
                               "model_name": "glm-5.3-flash", "env": {"MAYA_GLM_CPU_LANE": "8"},
                               "installer": {"models_dir": "/m", "quant": "Maya-S24", "draft": "mtp"}},
        "maya-ds4.json": {"exe": str(root / "build/maya-ds4"), "args": ["--pack", "/m/D/maya-ds4", "--max-context",
                                                                        "65536", "--tp", "2"],
                          "model_name": "deepseek-v4.1-flash",
                          "installer": {"models_dir": "/m", "quant": maya.DS4, "ds4_quant": "maya-xs"}},
        "maya-mm3.json": {"exe": str(root / "build/maya-mm3"), "args": ["--pack", "/m/E/maya-mm3", "--max-context",
                                                                        "131072", "--kv-cache", "int8"],
                          "model_name": "minimax-m3.1-flash", "host": "0.0.0.0",
                          "installer": {"family": "minimax", "models_dir": "/m", "quant": maya.MM3,
                                        "mm3_quant": "exl3"}},
    }
    for name, c in cfgs.items():
        (root / name).write_text(json.dumps(c))
    return cfgs


class OldConfigs(unittest.TestCase):
    """Configs, installs and command lines from before the naming scheme keep working: each config loads with its
    model, its files and its settings, is shown model first, and is the next setup's default."""

    def setUp(self):
        self.root = Path(tempfile.mkdtemp())
        self.cfgs = v1129_configs(self.root)
        self.patch = patch.object(maya, "ROOT", self.root)
        self.patch.start()

    def tearDown(self):
        self.patch.stop()

    def test_loaded_and_shown(self):
        names = sorted(p.name for p in maya.configs())
        self.assertEqual(names, sorted(self.cfgs))
        want = {"maya-maya-s24.json": ("glm", "GLM-5.3-Flash · Maya-S24"),
                "maya-ds4.json": ("deepseek", "DeepSeek V4.1 · Maya-XS"),
                "maya-mm3.json": ("minimax", "MiniMax M3.1 · EXL3 3.5 bpw")}
        for name, (family, label) in want.items():
            cfg = maya.read_json(self.root / name)
            self.assertEqual(maya.config_family(cfg), family, name)
            self.assertEqual(Q.config_label(cfg), label, name)
        self.assertEqual(list(maya.read_json(self.root / "maya-maya-s24.json")["env"].values()), ["8"])   # (kept)
        # (a DeepSeek config from before its quants were recorded: the EXL3 quant's; a hand-written one: no label)
        self.assertEqual(Q.config_label({"exe": "/b/maya-ds4", "args": ["--pack", "/p"], "installer": {}}),
                         "DeepSeek V4.1 · EXL3 2.9 bpw")
        # (an EXL3 quant of other bits set up by hand under the "exl3" key: its folder's bits - turboderp's 2.25 bpw)
        self.assertEqual(Q.config_label({"exe": "/b/maya-ds4", "args": [
            "--pack", "/m/DeepSeek-V4.1-Flash-1017-EXL3-2.25bpw/maya-ds4"], "installer": {"ds4_quant": "exl3"}}),
            "DeepSeek V4.1 · EXL3 2.25 bpw")
        self.assertIsNone(Q.config_label({"exe": "/b/maya", "args": [], "model_name": "qwen3.8-flash-next"}))

    def test_ds4_gguf_without_ds4_quant_never_labels_exl3(self):
        """#1813: a hand-made DeepSeek GGUF pack without installer.ds4_quant takes its label from the real model
        (ds4.txt format/model_name/model_dir), never falling back to EXL3 or reading bpw from the folder name."""
        with tempfile.TemporaryDirectory() as d:
            # Hand-made GGUF pack whose folder happens to contain "2.9bpw" and has no installer.ds4_quant
            p1 = Path(d) / "custom-2.9bpw" / "maya-ds4"
            p1.mkdir(parents=True)
            (p1 / "ds4.txt").write_text("format gguf\nmodel_dir /m/custom-2.9bpw\n", encoding="utf-8")
            c1 = {"exe": "/b/maya-ds4", "args": ["--pack", str(p1)], "installer": {"family": "deepseek"}}
            self.assertEqual(Q.config_key(c1), "gguf")
            self.assertIsNone(Q.exl3_bits(c1))
            self.assertEqual(Q.config_label(c1), "DeepSeek V4.1 · GGUF")

            # Hand-made 1214 Maya-XS GGUF pack without installer.ds4_quant: ds4.txt model_name resolves the real quant
            p2 = Path(d) / "ds4-hand" / "maya-ds4"
            p2.mkdir(parents=True)
            (p2 / "ds4.txt").write_text(
                "format gguf\nmodel_name DeepSeek-V4.1-Flash-1214-Maya-XS\nmodel_dir /m/ds4-hand\n",
                encoding="utf-8",
            )
            c2 = {"exe": "/b/maya-ds4", "args": ["--pack", str(p2)], "installer": {"family": "deepseek"}}
            self.assertEqual(Q.config_key(c2), "1214-maya-xs")
            self.assertEqual(Q.config_label(c2), "DeepSeek V4.1 1214 · Maya-XS")

            # Hand-made 1214 custom GGUF pack without a catalog match -> DeepSeek V4.1 1214 · GGUF
            p3 = Path(d) / "DeepSeek-V4.1-Flash-1214-Custom" / "maya-ds4"
            p3.mkdir(parents=True)
            (p3 / "ds4.txt").write_text("format gguf\nmodel_name DeepSeek-V4.1-Flash-1214-Custom\n", encoding="utf-8")
            c3 = {"exe": "/b/maya-ds4", "args": ["--pack", str(p3)], "installer": {}}
            self.assertEqual(Q.config_key(c3), "1214-gguf")
            self.assertEqual(Q.config_label(c3), "DeepSeek V4.1 1214 · GGUF")

            # Hand-made 1017 UD-Q8_K_XL GGUF pack without installer.ds4_quant
            p4 = Path(d) / "UD-Q8_K_XL" / "maya-ds4"
            p4.mkdir(parents=True)
            (p4 / "ds4.txt").write_text("format gguf\nmodel_dir /m/DeepSeek-V4.1-Flash-1017-GGUF/UD-Q8_K_XL\n", encoding="utf-8")
            c4 = {"exe": "/b/maya-ds4", "args": ["--pack", str(p4)], "installer": {"family": "deepseek"}}
            self.assertEqual(Q.config_key(c4), "gguf-q8")
            self.assertEqual(Q.config_label(c4), "DeepSeek V4.1 · UD-Q8_K_XL")

            # Even without ds4.txt on disk, a GGUF folder name without ds4_quant does not mislabel as EXL3
            c5 = {"exe": "/b/maya-ds4", "args": ["--pack", "/m/DeepSeek-V4.1-Flash-1214-GGUF-2.9bpw/maya-ds4"],
                  "installer": {"family": "deepseek"}}
            self.assertEqual(Q.config_key(c5), "1214-gguf")
            self.assertIsNone(Q.exl3_bits(c5))
            self.assertEqual(Q.config_label(c5), "DeepSeek V4.1 1214 · GGUF")

    def test_the_next_setups_default(self):
        """A setup again offers what the config before has, under its new name."""
        glm = maya.read_json(self.root / "maya-maya-s24.json")
        rows = []

        def pick(title, intro, opts, default, yes, *x):
            rows.extend(o[0] for o in opts)
            return default
        with patch.object(maya, "choose", pick), patch.object(maya.S, "gpus", return_value=[]):
            self.assertEqual(maya.choose_model(args(), self.root, glm["installer"]), ("download", "Maya-S24"))
        self.assertTrue(any(r.startswith("GLM-5.3-Flash · Maya-S24: download") for r in rows), rows)
        self.assertFalse(any(r.startswith("Maya-") for r in rows), rows)       # (never a bare tier)
        ds4 = maya.read_json(self.root / "maya-ds4.json")
        rows.clear()
        with patch.object(maya, "choose", pick), patch.object(maya.S, "gpus", return_value=[]):
            self.assertEqual(maya.choose_ds4_quant(args(), ds4), "maya-xs")
        self.assertTrue(any(r.startswith("DeepSeek V4.1 · Maya-XS (") for r in rows), rows)

    def test_the_screens_card(self):
        """The setup's screen shows what runs model first (server_command's "label"); without one as before."""
        try:
            from setup_look import serving_card
        except ImportError:   # (Textual / rich: from Maya's own wheels, in .venv)
            self.skipTest("the setup screen's libraries are not installed here")
        s = {"model": "glm-5.3-flash", "quant": "Maya-S24", "context": "65536", "dashboard": "http://127.0.0.1:9/",
             "api": "http://127.0.0.1:9/v1", "state": "ready", "since": 0, "speed": None}
        label = Q.config_label(maya.read_json(self.root / "maya-maya-s24.json"))
        self.assertIn("GLM-5.3-Flash · Maya-S24 · 64K context", serving_card(dict(s, label=label), "").plain)
        self.assertIn("glm-5.3-flash · Maya-S24 · 64K context", serving_card(s, "").plain)
        self.assertIn('"label": Q.config_label(cfg)', Path(maya.__file__).read_text(encoding="utf-8"))

    def test_minimax_gguf_config_named_by_the_scheme(self):
        """A GGUF quant's config is maya-minimax-maya-xs.json; it takes the EXL3 config's settings the first time and
        leaves that config as it is; a GGUF config of this quant under the name before is moved to the new name."""
        pack = self.root / "M" / "maya-mm3"
        pack.mkdir(parents=True)
        (pack / "mm3.txt").write_text("format gguf\n")
        pc = {"gpus": [{"index": 0}]}
        quiet = [patch.object(maya, k, lambda *a, **kw: None) for k in ("ok", "say", "step")]
        for p in quiet:
            p.start()
        try:
            before = (self.root / "maya-mm3.json").read_text()
            p = maya.write_config_mm3(args(), pc, {"lib_dirs": []}, pack, 65536, Path("/m"), pack.parent, "gguf-xs")
            self.assertEqual(p.name, "maya-minimax-maya-xs.json")
            c = json.loads(p.read_text())
            self.assertEqual((c["host"], c["installer"]["mm3_quant"]), ("0.0.0.0", "gguf-xs"))   # (settings kept)
            self.assertEqual((self.root / "maya-mm3.json").read_text(), before)                    # (EXL3's as it was)
            self.assertEqual(Q.config_label(c), "MiniMax M3.1 · Maya-XS")
            # a pre-release GGUF config under the old name: moved, its dashboard settings with it
            p.unlink()
            old = dict(json.loads(before), installer={"family": "minimax", "mm3_quant": "gguf-s"})
            (self.root / "maya-mm3-hip.json").write_text(json.dumps(old))
            (self.root / "maya-mm3-hip.shared-settings.json").write_text("{}")
            hip = {"gpus": [{"index": 0}], "backend": "hip"}
            with patch.object(maya, "hip_reserve_mib", return_value=1024):
                p = maya.write_config_mm3(args(), hip, {"lib_dirs": []}, pack, 65536, Path("/m"), pack.parent, "gguf-s")
            self.assertEqual(p.name, "maya-minimax-maya-s-hip.json")
            self.assertFalse((self.root / "maya-mm3-hip.json").exists())
            self.assertTrue((self.root / "maya-minimax-maya-s-hip.shared-settings.json").exists())
            self.assertEqual(json.loads(p.read_text())["host"], "0.0.0.0")
            # the EXL3 quant keeps its name
            p = maya.write_config_mm3(args(), pc, {"lib_dirs": []}, pack, 65536, Path("/m"), pack.parent, "exl3")
            self.assertEqual(p.name, "maya-mm3.json")
        finally:
            for p in quiet:
                p.stop()


class MiniMaxFiles(unittest.TestCase):
    """MiniMax's GGUFs under the scheme: <Model>-Maya-<Tier>-<maintype>-0000N-of-0000M.gguf in the model's one repo, a
    folder per tier; the files of the names before are used as they are."""

    def test_manifest(self):
        for q, tier, main, n in (("gguf-xs", "Maya-XS", "IQ1_S", 2), ("gguf-s", "Maya-S", "IQ2_XXS", 3)):
            m = maya.mm3_gguf_entry(q)
            self.assertEqual((m["repo"], m["folder"]), ("peasantsmith/MiniMax-M3.1-Flash-Maya-GGUF", tier))
            base = f"MiniMax-M3.1-Flash-{tier}-{main}"
            self.assertEqual(list(m["files"]), [f"{base}-{i:05d}-of-{n:05d}.gguf" for i in range(1, n + 1)] +
                             [f"MiniMax-M3.1-Flash-{tier}-maya-indexers.bin"])   # (not a {main} file)
            self.assertEqual(len(m["earlier_names"]), len(m["files"]))
            self.assertTrue(all(o.startswith(f"MiniMax-M3.1-Flash-{tier}-") for o in m["earlier_names"]))
            self.assertEqual(maya.hf_url(m["repo"], "main", m["folder"], f"{base}-00001-of-{n:05d}.gguf"),
                             f"https://huggingface.co/peasantsmith/MiniMax-M3.1-Flash-Maya-GGUF/resolve/main/{tier}/"
                             f"{base}-00001-of-{n:05d}.gguf")
            self.assertTrue(maya.mm3_gguf_published(q))                      # (uploaded: the commit and every sha256)
            self.assertRegex(m["revision"], r"^[0-9a-f]{40}$")
            self.assertTrue(all(len(h) == 64 for h in m["sha256"].values()))

    def test_files_under_their_earlier_names(self):
        m = maya.mm3_gguf_entry("gguf-xs")
        m["files"] = {n: 1000 + i for i, n in enumerate(m["files"])}
        quiet = [patch.object(maya, k, lambda *a, **kw: None) for k in ("ok", "warn", "step")]
        with tempfile.TemporaryDirectory() as d, patch.object(maya, "mm3_gguf_entry", return_value=m), \
                patch.object(maya, "rotational", return_value=False), \
                patch.object(maya, "sha256_checked", return_value=True):   # (empty stand-ins: the names only, #672)
            for p in quiet:
                p.start()
            try:
                d = Path(d)
                for old, size in zip(m["earlier_names"], m["files"].values()):
                    with (d / old).open("wb") as f:
                        f.truncate(size)
                got = maya.mm3_gguf_model_step(args(), d, "gguf-xs")
            finally:
                for p in quiet:
                    p.stop()
        self.assertEqual([f.name for f in got], m["earlier_names"])

    def test_picker(self):
        rows = []

        def pick(title, intro, opts, default, yes, *x):
            rows.extend(o[0] for o in opts)
            return default
        with patch.object(maya, "choose", pick), patch.object(maya, "mm3_gguf_published", return_value=True), \
                patch.object(maya, "mem_gb", return_value=(128, 120)), patch.object(maya.S, "gpus", return_value=[]):
            self.assertEqual(maya.choose_mm3_quant(args(), {}), "gguf-xs")   # (the one a 128 GB PC holds)
        self.assertIn("MiniMax M3.1 · Maya-XS (93 GB)", rows)
        self.assertIn("MiniMax M3.1 · Maya-S (122 GB)", rows)


class DeepSeekContext(unittest.TestCase):
    """DeepSeek's recommended context: 256K wherever VRAM + RAM hold the files and the caches, else 64K (as before)."""

    def test_by_memory(self):
        xs = maya.ds4_memory_gb("maya-xs")
        self.assertEqual(xs, 121)
        self.assertEqual(maya.ds4_memory_gb("exl3"), maya.DS4_MEMORY_GB)
        self.assertGreater(maya.ds4_memory_gb("gguf-q8"), 500)             # (unsloth's: its files)
        self.assertEqual(maya.ds4_recommended_context(96, 128, xs), 262144)     # (a 128 GB Halo + its GPU share)
        self.assertEqual(maya.ds4_recommended_context(24, 256, xs, 1), 262144)
        self.assertEqual(maya.ds4_recommended_context(24, 64, xs), 65536)      # (experts from the SSD: 64K)
        self.assertEqual(maya.ds4_recommended_context(48, 256, maya.ds4_memory_gb("gguf-q8")), 65536)
        self.assertEqual(maya.ds4_recommended_context(48, 0, xs), 65536)       # (RAM not readable)
        spare = maya.ds4_kv_gb(131072, 2)                                      # (room for 128K's caches, not 256K's)
        self.assertEqual(maya.ds4_recommended_context(0, xs + spare, xs, 2), 131072)
        self.assertEqual(maya.DS4_RECOMMENDED_CONTEXT, 262144)

    def test_the_setup_recommends_it(self):
        """set_up_ds4 offers the recommendation as the context menu's default; a setup again keeps the context the
        config before has (choose_context: the earlier answer is the default)."""
        seen = []

        class Asked(Exception):
            pass

        def ctx(a, prev, contexts, recommended):
            seen.append(recommended)
            raise Asked
        with patch.object(maya, "check_pc", return_value={"gpus": [{"index": 0, "vram_gb": 24}]}), \
                patch.object(maya, "mem_gb", return_value=(256, 250)), patch.object(maya, "choose_context", ctx), \
                patch.object(maya, "step", lambda *a: None), patch.object(maya, "ok", lambda *a: None):
            with self.assertRaises(Asked):
                maya.set_up_ds4(args(ds4_quant="maya-xs"), {})
            with patch.object(maya, "mem_gb", return_value=(64, 60)), self.assertRaises(Asked):
                maya.set_up_ds4(args(ds4_quant="maya-xs"), {})
        self.assertEqual(seen, [262144, 65536])
        with patch.object(maya, "choose", lambda t, i, opts, default, yes, *x: default):
            self.assertEqual(maya.choose_context(args(context=None), 65536, maya.DS4_CONTEXTS, 262144), 65536)
            self.assertEqual(maya.choose_context(args(context=None), None, maya.DS4_CONTEXTS, 262144), 262144)


class QwenNames(unittest.TestCase):
    """unsloth's UD-IQ2_XS is the base Qwen3.8-Flash-Next, not CYBER-FROST: its name on screen has no "(CYBER-FROST)"
    (picker, Models page, chat header / Monitor label); CYBER-FROST's own names stay as they were."""
    UD = {"exe": "/m/build/maya", "args": ["--pack", "/m/pack", "--ple-gguf", "/m/x-00003-of-00003.gguf"],
          "model_name": "qwen3.8-flash-next",
          "installer": {"family": "qwen", "quant": "Qwen3.8-Flash-Next-UD-IQ2_XS", "qwen_quant": "ud-iq2_xs"}}
    CF = {"exe": "/m/build/maya", "args": ["--pack", "/m/pack", "--ple-gguf", "/m/cf.gguf"],
          "model_name": "cyber-frost-3.8-ps", "installer": {"family": "qwen", "quant": "CYBER-FROST-3.8-PS"}}

    def test_the_base_model_without_cyber_frost(self):
        self.assertEqual(Q.shown("qwen", "ud-iq2_xs"), "Qwen-3.8-Flash-Next · unsloth UD-IQ2_XS")
        self.assertEqual(Q.config_label(self.UD), "Qwen-3.8-Flash-Next · unsloth UD-IQ2_XS")
        self.assertNotIn("CYBER-FROST", Q.shown("qwen", "ud-iq2_xs", 80.9))
        ud = json.loads(json.dumps(self.UD)); ud["installer"]["qwen_quant"] = "UD-IQ2_XS"   # (any case: the same name)
        self.assertEqual(Q.config_label(ud), "Qwen-3.8-Flash-Next · unsloth UD-IQ2_XS")

    def test_cyber_frost_unchanged(self):
        self.assertEqual(Q.SHOWN["qwen"], "Qwen-3.8-Flash-Next (CYBER-FROST)")
        self.assertEqual(Q.shown("qwen", "q5_k_m"), "Qwen-3.8-Flash-Next (CYBER-FROST) · Q5_K_M")
        self.assertEqual(Q.config_label(self.CF), "Qwen-3.8-Flash-Next (CYBER-FROST) · Q5_K_M")
        self.assertEqual(Q.shown("qwen"), "Qwen-3.8-Flash-Next (CYBER-FROST)")
        self.assertEqual(Q.config_stem("qwen", "q5_k_m"), "maya-cyber-frost")
        self.assertEqual(Q.config_stem("qwen", "ud-iq2_xs"), "maya-qwen-ud-iq2_xs")


class Qwen4ThinkingBudget(unittest.TestCase):
    """Qwen4-35B-A3B (maya-qwen4moe): the thinking budget the server takes from the config - its default (32768: a
    context past 32K has not been run on the engine yet, serve/models.py CONTEXT_TESTED), the range, and a value the
    user set (the dashboard's field), which a setup or a switch keeps."""

    def cfg(self, **kw):
        c = {"exe": "/opt/maya/maya-qwen4moe", "model_name": "qwen4-35b-a3b",
             "installer": {"family": "qwen4moe", "quant": "UD-Q4_K_XL", "qwen4moe_quant": "ud-q4_k_xl"}}
        c.update(kw)
        return c

    def test_the_default(self):
        c = self.cfg()
        self.assertEqual(Q.family_of(c), Q.QWEN4)
        self.assertEqual(Q.default_thinking_budget(c), 32768)
        self.assertTrue(Q.thinking_budget_is_default(c))
        self.assertIsNone(Q.thinking_budget_for(c))     # (the old default: a setup writes nothing)

    def test_the_range(self):
        self.assertEqual(Q.check_thinking_budget(0), 0)
        self.assertEqual(Q.check_thinking_budget(Q.THINK_BUDGET_MIN), Q.THINK_BUDGET_MIN)
        self.assertEqual(Q.check_thinking_budget(Q.THINK_BUDGET_MAX), Q.THINK_BUDGET_MAX)   # (the card's 262144)
        for bad in (1, Q.THINK_BUDGET_MIN - 1, Q.THINK_BUDGET_MAX + 1, 1.5, True, "8192"):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    Q.check_thinking_budget(bad)

    def test_a_value_the_user_set_stays(self):
        c = self.cfg(thinking_budget=4096, installer={**self.cfg()["installer"], "thinking_budget_set": True})
        self.assertFalse(Q.thinking_budget_is_default(c))
        self.assertIsNone(Q.thinking_budget_for(c))     # (nothing overwrites it)
        self.assertEqual(Q.default_thinking_budget(c), 32768)

    def test_an_ik2_config_has_no_default(self):
        self.assertEqual(Q.default_thinking_budget({"installer": {"family": "ik2"}}), 0)


if __name__ == "__main__":
    unittest.main()
