"""tools/test_setup_ik2_small.py - Inkling-2-Small in the setup, on Inkling 2's own steps (maya-ik2, the "ik2" family):
its ids and names, its defaults (temperature 1.0, top-p 1.0, High), its pinned table (four shards, the MTP drafter, the
vision tower, pictures on by default), its fit (tools/ik2_fit.py "small": one or two GPUs + RAM, a
192 GB Ryzen AI Max; the refusals before a download), the picker's row, the tokenizer step's shards, the config it
writes - and Inkling-2-Mini's figures, names and choices pinned as they were in v1.1.84.  No GPU, no network.

    python -m unittest tools.test_setup_ik2_small -v
"""
from pathlib import Path
import hashlib
import io
import json
import sys
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]
import maya  # noqa: E402
import maya_quants as Q  # noqa: E402
import ik2_fit as F  # noqa: E402
from test_setup_ik2 import args, card, refusal  # noqa: E402

SHARDS = {"Inkling-2-Small-IQ2_XXS-mix-00001-of-00004.gguf": 47542073792,
          "Inkling-2-Small-IQ2_XXS-mix-00002-of-00004.gguf": 47737423904,
          "Inkling-2-Small-IQ2_XXS-mix-00003-of-00004.gguf": 47672469440,
          "Inkling-2-Small-IQ2_XXS-mix-00004-of-00004.gguf": 7060083040}


def small(**kw):
    return args(ik2_quant=Q.IK2_SMALL_QUANT, **kw)


class Names(unittest.TestCase):
    def test_ids(self):
        for name in ("inkling-2-small", "Inkling-2-Small", "ik2-small", "INKLING2-SMALL", "inkling-2-small-iq2_xxs-mix"):
            self.assertEqual(Q.resolve(name), ("ik2", Q.IK2_SMALL_QUANT), name)
        a = args(model="inkling-2-small")
        self.assertIsNone(maya.model_option(a))
        self.assertEqual((a.model, a.ik2_quant), (maya.IK2, Q.IK2_SMALL_QUANT))   # (the family's, Small's files)
        self.assertEqual(maya.choose_family(a, {}), "ik2")
        self.assertEqual(Q.shown("ik2", Q.IK2_SMALL_QUANT, 150.0), "Inkling 2 Small · IQ2_XXS-mix (150 GB)")
        self.assertEqual(Q.config_stem("ik2", Q.IK2_SMALL_QUANT), "maya-inkling-2-small")
        self.assertIn("inkling-2-small = Inkling 2 Small", maya.model_option(args(model="nope")))

    def test_defaults_and_label(self):
        cfg = {"exe": "/b/maya-ik2", "installer": {"family": "ik2", "ik2_quant": Q.IK2_SMALL_QUANT}}
        self.assertFalse(Q.is_ik2_mini(cfg))
        self.assertEqual(Q.model_key(cfg), "ik2")
        # (thinkingmachines/Inkling-2-Small's generation_config.json names no sampling; its template's 0.9 = High)
        self.assertEqual(Q.model_defaults(cfg), ({"temperature": 1.0, "top_p": 1.0}, "high"))
        self.assertEqual(Q.default_thinking_budget(cfg), 0)
        self.assertEqual(Q.config_label(cfg), "Inkling 2 Small · IQ2_XXS-mix")

    def test_parallel_refusal_names_the_model(self):
        """--parallel on Inkling 2: Inkling 2 Mini takes it; on Small the refusal names Small - the model the config
        (or the setup's options) runs."""
        small_cfg = {"exe": "/b/maya-ik2", "installer": {"family": "ik2", "ik2_quant": Q.IK2_SMALL_QUANT}}
        mini_cfg = {"exe": "/b/maya-ik2", "installer": {"family": "ik2", "ik2_quant": Q.IK2_QUANT}}
        for a, cfg in ((args(parallel=2), small_cfg), (small(parallel=2), None)):
            said = refusal(lambda: maya.check_parallel(a, "ik2", cfg))
            self.assertIn("Inkling 2 Small serves one request at a time", said)
        for a, cfg in ((args(parallel=2), mini_cfg), (args(parallel=2), None)):   # (Mini: taken)
            maya.check_parallel(a, "ik2", cfg)
        maya.check_parallel(args(), "ik2", small_cfg)                     # (not asked: nothing)


class Manifest(unittest.TestCase):
    def test_pinned(self):
        man = json.loads(maya.IK2_MANIFEST.read_text(encoding="utf-8"))["small"]
        self.assertEqual((man["repo"], man["quant"]), ("peasantsmith/Inkling-2-Small-GGUF", Q.IK2_SMALL_QUANT))
        for part in (man, man["drafter"], man["vision"]):
            self.assertRegex(part["revision"], r"^[0-9a-f]{40}$")
            for name, (size, sha) in part["files"].items():
                self.assertRegex(sha, r"^[0-9a-f]{64}$", name)
                self.assertGreater(size, 0)
        self.assertEqual({k: v[0] for k, v in man["files"].items()}, SHARDS)
        self.assertEqual(man["gguf"], next(iter(SHARDS)))
        self.assertEqual(man["drafter"]["files"]["Inkling-2-Small-MTP-BF16.gguf"][0], 3423427936)
        self.assertEqual(man["vision"]["files"]["mmproj-Inkling-2-Small-F16.gguf"][0], 658222560)
        self.assertNotIn("Maya", json.dumps({k: v for k, v in man.items() if k != "_"}))   # (plain quant names)

    def test_entry(self):
        m = maya.ik2_entry(Q.IK2_SMALL_QUANT)
        self.assertEqual((m["repo"], m["gguf"], m["quant"]), ("peasantsmith/Inkling-2-Small-GGUF", next(iter(SHARDS)),
                                                              Q.IK2_SMALL_QUANT))
        self.assertEqual(m["files"], SHARDS)
        self.assertAlmostEqual(m["download_gb"], 150.0, delta=0.1)
        self.assertIn("Inkling 2 Small", m["about"])

    def test_drafter_and_vision(self):
        d = maya.ik2_drafter_model(small=True)
        self.assertEqual(list(d["files"]), ["Inkling-2-Small-MTP-BF16.gguf"])
        self.assertEqual(maya.ik2_drafter_model(True, small=True)["files"], d["files"])   # (AMD: the same file)
        self.assertIn("BF16", d["about"])
        v = maya.ik2_vision_model(True)                               # (pictures on by default, as Mini's)
        self.assertEqual((v["repo"], v["revision"], v["files"]), ("peasantsmith/Inkling-2-Small-GGUF",
                         "929dc580eef5d7bbf32c53bcbce1c2280813f3c7", {"mmproj-Inkling-2-Small-F16.gguf": 658222560}))
        self.assertEqual(v["sha256"]["mmproj-Inkling-2-Small-F16.gguf"],
                         "22061516ac3a28b71438b2ecf3f0be3b2451a3bd0fc53f7c481e802c66ec4c8c")
        self.assertIn("F16", v["about"])
        self.assertIsNotNone(maya.ik2_vision_model())                 # (Inkling-2-Mini's: as before)


class Fit(unittest.TestCase):
    def test_its_sizes(self):
        z = F.size("small")
        self.assertEqual((z["experts"], z["base"], z["name"]), (133.8, 142.0, "Inkling 2 Small"))
        self.assertEqual(F.need_gib(32768, model="small"), 142.5)

    def test_two_v100s_and_ram(self):
        p = F.plan_two(32, 32, 32768, model="small")
        self.assertEqual((p["gpus"], p["layout"], p["tier_gib"], p["gpu1_gib"], p["ram_gib"]),
                         (2, "split+ram", 21.6, 30.0, 85.7))   # (the second card's experts out of the RAM)
        word, line = F.verdict_two(32, 32, 183, 32768, model="small")
        self.assertEqual(word, "runs")
        self.assertIn("133.8 GB", line)
        self.assertEqual(F.verdict_two(32, 32, 96, 32768, model="small")[0], "runs")
        self.assertEqual(F.verdict_two(32, 32, 64, 32768, model="small")[0], "does not fit")
        self.assertIsNone(F.drafting_off_reason("70", 32, 32768, gpus2=True, model="small"))   # (the split drafts)
        self.assertEqual(F.recommended_context(32, model="small"), 32768)   # (the smallest: the most experts kept)

    def test_one_card(self):
        p = F.plan(32, 32768, model="small")
        self.assertEqual((p["layout"], p["tier_gib"], p["ram_gib"]), ("offload", 21.6, 115.7))
        self.assertTrue(F.plan(12, 32768, model="small")["tier_gib"] > 0)
        self.assertEqual(F.verdict(32, 183, 32768, model="small")[0], "runs")

    def test_apu(self):
        self.assertEqual(F.plan(176, 262144, apu=True, model="small")["layout"], "resident")
        self.assertEqual(F.recommended_context(176, model="small"), 262144)
        self.assertIsNone(F.unsupported("hip", False, 1, [{"arch": "gfx1151", "unified_memory": True,
                                                           "memory_gb": 170}], 187, model="small"))
        why = F.unsupported("hip", False, 1, [{"arch": "gfx1151", "unified_memory": True, "memory_gb": 110}], 128,
                            model="small")
        self.assertIn("Inkling 2 Small", why)
        self.assertIn("150 GB", why)

    def test_refusals_before_a_download(self):
        self.assertEqual(F.unsupported("cuda", False, 1, [{"arch": 86, "vram_gb": 8}], 64, model="small"),
                         "Inkling 2 Small needs one NVIDIA GPU with 12 GB of VRAM or more and about 150 GB of RAM and "
                         "VRAM together (this PC has 64 GB of RAM)")          # (RAM short too: both named)
        self.assertEqual(F.unsupported("cuda", False, 1, [{"arch": 86, "vram_gb": 8}], 192, model="small"),
                         "Inkling 2 Small needs one NVIDIA GPU with 12 GB of VRAM or more")
        self.assertEqual(F.unsupported("cuda", False, 1, [{"arch": 86, "vram_gb": 4}], 64),      # (Mini: as before)
                         "Inkling 2 Mini needs one NVIDIA GPU with 8 GB of VRAM or more")
        word, line = F.verdict(8.0, 63.7, 32768, model="small")          # (the Models page's line: the RAM, not the cache)
        self.assertEqual(word, "does not fit")
        self.assertTrue(line.startswith("Inkling 2 Small needs about 150 GB of RAM and VRAM together"), line)
        why = F.unsupported("cuda", False, 1, [{"arch": 86, "vram_gb": 24}], 64, model="small")
        self.assertTrue(why.startswith("Inkling 2 Small needs about 150 GB of RAM and VRAM together"), why)
        self.assertIsNone(F.unsupported("cuda", False, 2, [{"arch": 70, "vram_gb": 32}] * 2, 183, model="small"))
        self.assertIn("Inkling 2 Small", F.unsupported("metal", False, 0, [], model="small"))
        self.assertIn("Inkling 2 Small", F.unsupported("cuda", True, 2, [], model="small"))

    def test_three_cards(self):
        p = F.plan_gpus([32, 32, 32], 32768, model="small")
        self.assertEqual((p["gpus"], p["layout"], p["tier_gib"], p["gpu_gib"], p["ram_gib"]),
                         (3, "split+ram", 21.6, [30.0, 30.0], 55.7))
        word, line = F.verdict_gpus([32, 32, 32], 183, 32768, model="small")
        self.assertEqual(word, "runs")
        self.assertIn("about 81.6 of the experts' 133.8 GB on the 3 cards (61%)", line)

    def test_mini_as_before(self):
        for v in ([24], [16, 8], [32, 32]):                           # (one or two cards: plan() / plan_two() as before)
            for m in ("mini", "small"):
                q = F.plan_gpus(v, 65536, model=m)
                want = F.plan(v[0], 65536, model=m) if len(v) == 1 else F.plan_two(v[0], v[1], 65536, model=m)
                self.assertEqual({k: q[k] for k in want}, want)
                self.assertEqual(F.verdict_gpus(v, 64, 65536, model=m),
                                 F.verdict(v[0], 64, 65536, model=m) if len(v) == 1 else
                                 F.verdict_two(v[0], v[1], 64, 65536, model=m))
        self.assertEqual(F.max_gpus("cuda", False, "small"), F.max_gpus("cuda", False, "mini"))   # (the engine's limit)

    def test_drafter_room(self):
        self.assertAlmostEqual(F.draft_gib(32768, "small"), 5.2 + 32768 * 4096 / 2**30)
        self.assertTrue(F.draft_fits(32, 32768, model="small"))
        self.assertFalse(F.draft_fits(12, 32768, model="small"))      # (a 12 GB card's tier has no room for it)


GB16, GB24 = {"arch": 89, "vram_gb": 16.0}, {"arch": 86, "vram_gb": 24.0}


class SplitRam(unittest.TestCase):
    """Two consumer cards (v1.1.85's reports): the setup counts every card the engine runs on - the second card's
    experts stay out of the RAM (maya-ik2's split_unpin_plan) - and refuses, before anything loads, only a PC whose RAM
    and cards together cannot hold the model; Windows runs it on one card and says what Linux would take."""

    def test_two_16gb_cards_125gb_ram(self):
        # (the report: "about 132GB of RAM with this 16GB card (this PC has 125GB of RAM)" - the second card ignored)
        self.assertIsNone(F.unsupported("cuda", False, 0, [GB16, GB16], 125, model="small"))
        self.assertIsNone(F.unsupported("cuda", False, 2, [GB16, GB16], 125, model="small"))
        p = F.plan_two(16, 16, 32768, model="small")
        self.assertEqual((p["gpus"], p["layout"], p["tier_gib"], p["gpu1_gib"], p["ram_gib"]),
                         (2, "split+ram", 5.6, 14.0, 117.7))
        self.assertEqual(F.verdict_two(16, 16, 125, 32768, model="small")[0], "runs")
        # (one of them only: the one card's figure, as before)
        why = F.unsupported("cuda", False, 1, [GB16], 125, model="small")
        self.assertIn("about 132 GB of RAM with this 16 GB card (this PC has 125 GB of RAM)", why)

    def test_two_16gb_cards_windows(self):
        why = F.unsupported("cuda", True, 0, [GB16, GB16], 125, model="small")
        self.assertIn("about 132 GB of RAM with this 16 GB card", why)
        self.assertIn("on Windows it runs on one GPU for now - under Linux it splits over the 2 cards, with about "
                      "118 GB of RAM beside them", why)
        self.assertIn("(two are Linux only)", F.unsupported("cuda", True, 2, [GB16, GB16], 125, model="small"))

    def test_two_24gb_cards(self):
        p = F.plan_two(24, 24, 32768, model="small")
        self.assertEqual((p["tier_gib"], p["gpu1_gib"], p["ram_gib"]), (13.6, 22.0, 101.7))
        for ram, fits in ((64, False), (96, False), (128, True)):
            why = F.unsupported("cuda", False, 0, [GB24, GB24], ram, model="small")
            self.assertEqual(why is None, fits, (ram, why))
            if not fits:
                self.assertIn(f"about 102 GB of RAM with these two cards (24 + 24 GB) (this PC has {ram} GB of RAM)",
                              why)
            self.assertEqual(F.verdict_two(24, 24, ram, 32768, model="small")[0], "runs" if fits else "does not fit")
        # (Windows: one card - 124 GB of RAM beside it, so 128 GB is tight but not refused; 96 is refused)
        self.assertIsNone(F.unsupported("cuda", True, 0, [GB24, GB24], 128, model="small"))
        self.assertIn("under Linux it splits over the 2 cards, with about 102 GB",
                      F.unsupported("cuda", True, 0, [GB24, GB24], 96, model="small"))
        self.assertEqual(F.verdict(24, 128, 32768, model="small")[0], "runs")

    def test_cards_used(self):
        self.assertEqual(F.cards_used([GB16, GB24, {"arch": 61, "vram_gb": 24}], 0, False, "small"), [24.0, 16.0])
        self.assertEqual(F.cards_used([GB16, GB24], 0, True, "small"), [24.0])
        self.assertEqual(F.cards_used([GB16] * 4, 0, False, "mini"), [16.0, 16.0])   # (Mini: two at most)
        self.assertEqual(F.cards_used([GB16, GB16], 1, False, "small"), [16.0])

    def test_mini_split_as_before(self):
        # (Mini's prompts read the second card's experts from RAM: its figure stays one card's, and its line too)
        self.assertEqual(F.plan_two(12, 12, 32768)["ram_gib"], F.plan(12, 32768)["ram_gib"])
        self.assertEqual(F.unsupported("cuda", False, 0, [card(8.0), card(8.0)], 8),
                         F.unsupported("cuda", False, 1, [card(8.0)], 8))

    def pc(self, gibs, ram, win=False):
        """check_pc on fake hardware (nvidia-smi's cards, the RAM, the OS): its refusal, else the GPUs it picks for
        Small (its checks up to the GPU question and the question itself; the compiler's checks after it stopped)."""
        cards = [card(g, index=i) for i, g in enumerate(gibs)]
        picked = []

        def choose(*a, **k):
            picked[:] = real(*a, **k)
            raise SystemExit(0)
        real = maya.choose_gpus
        with patch.object(maya, "WIN", win), patch.object(maya.sys, "platform", "win32" if win else "linux"), \
                patch.object(maya.S, "is_wsl", return_value=False), \
                patch.object(maya, "mem_gb", return_value=(float(ram), ram - 4.0)), \
                patch.object(maya.S, "gpus", return_value=cards), patch.object(maya.S, "UI", None), \
                patch.object(maya, "choose_gpus", choose):
            try:
                maya.check_pc(small(), "ik2")
            except SystemExit:
                pass
        if not picked:
            raise SystemExit(1)   # (refused: refusal() reads the line)
        return [g["index"] for g in picked]

    def test_setup_uses_both_cards(self):
        with patch("sys.stdout", new=io.StringIO()):
            self.assertEqual(self.pc([16, 16], 125), [0, 1])          # (report A: set up, on both cards)
            self.assertEqual(self.pc([24, 24], 128), [0, 1])
            self.assertEqual(self.pc([24, 24], 128, win=True), [0])   # (Windows: one card)
        for ram in (64, 96):                                            # (2 x 24 GB: refused before a download)
            self.assertIn("with these two cards (24 + 24 GB)", refusal(lambda: self.pc([24, 24], ram)))
        self.assertIn("under Linux it splits over the 2 cards", refusal(lambda: self.pc([16, 16], 125, win=True)))

    def test_config_names_both_cards(self):
        """write_config_ik2: --gpus 2 and the cards' numbers in the config (the larger first, check_pc's order)."""
        with tempfile.TemporaryDirectory() as t:
            root = Path(t)
            pc = {"backend": "cuda", "gpus": [card(16, index=1), card(16, index=0)]}
            with patch.object(maya, "ROOT", root), patch.object(maya, "write_run_script", lambda *a: root / "run"), \
                    patch("sys.stdout", new=io.StringIO()):
                p = maya.write_config_ik2(small(), pc, {}, root / "m.gguf", root / "tok", 32768, root, root)
            cfg = json.loads(p.read_text(encoding="utf-8"))
        self.assertEqual(cfg["gpu"], [1, 0])
        self.assertEqual(cfg["args"][cfg["args"].index("--gpus") + 1], "2")



# Inkling-2-Mini's answers of tools/ik2_fit.py over a grid of cards, RAM, contexts and caches - the sha256 of v1.1.84's
# (05cb3826; compared one by one with that file's own answers: 12,740 equal).  Small's figures are another size's: any
# change here is a change of Mini's.
MINI_GRID_SHA = "d0c8995c906f0c097551c496074f3dee91331c21e6fbf0918185d84393852ad2"


def mini_grid(F) -> str:
    out = []
    for v in (0, 8, 12, 16, 24, 32, 48, 96, 176):
        for c in F.CONTEXTS:
            for kv in ("fp8", "f16"):
                for apu in (False, True):
                    out.append(F.plan(v, c, kv, apu))
                    for ram in (0, 16, 64, 183):
                        out.append(F.verdict(v, ram, c, kv, apu))
                    for hip in (False, True):
                        for g2 in (False, True):
                            out.append(F.drafting_off_reason(70, v, c, kv, hip, apu, g2))
                out.append([F.draft_fits(v, c, kv), F.draft_gib(c)])
                for v1 in (0, 16, 32):
                    out.append(F.plan_two(v, v1, c, kv))
                    out.append(F.verdict_two(v, v1, 64, c, kv))
        out.append([F.recommended_context(v, kv) for kv in ("fp8", "f16")])
        for ram in (0, 16, 64):
            for g in (0, 1, 2, 3):
                for w in (False, True):
                    if g == 3 and not w:    # (3 NVIDIA GPUs on Linux: refused in v1.1.84, the N-GPU split now)
                        continue
                    out.append(F.unsupported("cuda", w, g, [{"arch": 70, "vram_gb": v}], ram))
                    out.append(F.unsupported("hip", w, g, [{"arch": "gfx1151", "vram_gb": v, "unified_memory": True,
                                                            "memory_gb": v}], ram))
    return hashlib.sha256(json.dumps(out, sort_keys=True).encode()).hexdigest()


class MiniAsBefore(unittest.TestCase):
    """Inkling-2-Mini exactly as in v1.1.84: its fit, its table's top, its names, its defaults, its config's name."""

    def test_fit_grid(self):
        self.assertEqual(mini_grid(F), MINI_GRID_SHA)
        self.assertIsNone(F.unsupported("cuda", False, 3, [{"arch": 70, "vram_gb": 32}] * 3, 183))  # (3 V100s)
        self.assertIn("on 3 GPUs needs 8 GB", F.unsupported("cuda", False, 3, [{"arch": 70, "vram_gb": v} for v in (32, 32, 6)], 183))
        for m in (None, "mini", "MINI"):
            self.assertIs(F.size(m), F.SIZES["mini"])
        self.assertEqual((F.BASE_GIB, F.EXPERTS_GIB, F.MIN_VRAM_GB, F.MIN_TOTAL_GB), (18.3, 14.7, 7.0, 24.0))

    def test_table_and_names(self):
        man = json.loads(maya.IK2_MANIFEST.read_text(encoding="utf-8"))
        self.assertEqual((man["quant"], man["revision"], man["gguf"]),
                         ("maya-l", "f5bef914e8098c2f9920f59050c80ea3f17a54a4", "Inkling-2-Mini-Maya-L-NVFP4.gguf"))
        self.assertEqual(maya.ik2_entry()["files"], {"Inkling-2-Mini-Maya-L-NVFP4.gguf": 17629759680})
        self.assertEqual(list(maya.ik2_drafter_model()["files"]), ["dspark-Inkling-2-Mini-Q8_0.gguf"])
        self.assertEqual((Q.MODEL["ik2"], Q.SHOWN["ik2"], maya.IK2_MODEL_NAME),
                         ("Inkling-2-Mini", "Inkling 2 Mini", "inkling-2-mini"))
        self.assertEqual(Q.MODEL_DEFAULTS["ik2-mini"], ({"temperature": 1.0, "top_p": 1.0}, "high"))
        for key in (Q.IK2_QUANT, Q.IK2_UNSLOTH, None):
            self.assertEqual(Q.config_stem("ik2", key), "maya-inkling-2-mini")
        mini = {"exe": "/b/maya-ik2", "installer": {"family": "ik2", "ik2_quant": Q.IK2_QUANT}}
        self.assertTrue(Q.is_ik2_mini(mini))
        self.assertEqual(Q.config_label(mini), "Inkling 2 Mini · Maya-L")
        self.assertFalse(maya.ik2_small(args()))
        self.assertEqual(maya.ik2_size(args()), "mini")


class Picker(unittest.TestCase):
    def rows(self, prev):
        got = {}

        def pick(title, intro, opts, default, yes, *x):
            got.update(rows=[o[0] for o in opts], about={o[0]: o[2] for o in opts}, default=default)
            return got.get("want", default)
        with patch.object(maya, "choose", pick), patch.object(maya.S, "gpus", return_value=[]):
            a = args(model=None, model_dir=None, gguf_dir=None, draft=None)
            fam = maya.choose_family(a, prev)
        return got, fam, a

    def test_its_row_before_minis(self):
        got, fam, a = self.rows({})
        self.assertEqual(got["rows"][-2:], ["Inkling 2 Small", "Inkling 2 Mini"])   # (Mini's still the last)
        about = got["about"]["Inkling 2 Small"]
        for part in ("thinkingmachines' Inkling-2-Small", "594B", "IQ2_XXS-mix", "150 GB", "12 GB or more",
                     "192 GB", "1M context", "MTP drafter", "pictures"):
            self.assertIn(part, about)

    def test_picked_and_kept(self):
        prev = {"exe": "/b/maya-ik2", "installer": {"family": "ik2", "ik2_quant": Q.IK2_SMALL_QUANT}}
        got, fam, a = self.rows(prev)
        self.assertEqual(got["rows"][got["default"]], "Inkling 2 Small")    # (set up before: its row the default)
        self.assertEqual((fam, a.ik2_quant), ("ik2", Q.IK2_SMALL_QUANT))
        mini = {"exe": "/b/maya-ik2", "installer": {"family": "ik2", "ik2_quant": Q.IK2_QUANT}}
        got, fam, a = self.rows(mini)
        self.assertEqual(got["rows"][got["default"]], "Inkling 2 Mini")     # (Mini's as before)
        self.assertEqual((fam, getattr(a, "ik2_quant", None)), ("ik2", None))


class Steps(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        for name in ("ok", "say", "step", "warn"):
            p = patch.object(maya, name, lambda *a, **kw: None)
            p.start()
            self.addCleanup(p.stop)

    def files(self):
        d = self.root / "models" / maya.IK2_SMALL
        d.mkdir(parents=True, exist_ok=True)
        for n in SHARDS:
            (d / n).write_bytes(b"GGUF" + b"\0" * 60)
        return d, d / next(iter(SHARDS))

    def test_its_folder(self):
        models = self.root / "models"
        self.assertEqual(maya.ik2_dir(small(), models, {}), models / "Inkling-2-Small")
        mini_dir = self.root / "mini"
        mini_dir.mkdir()
        prev = {"exe": "/b/maya-ik2", "installer": {"family": "ik2", "ik2_quant": Q.IK2_QUANT, "model_dir": str(mini_dir)}}
        self.assertEqual(maya.ik2_dir(small(), models, prev), models / "Inkling-2-Small")   # (never Mini's folder)
        self.assertEqual(maya.ik2_dir(args(), models, prev), mini_dir)                       # (Mini's: as before)

    def test_tokenizer_lists_every_shard(self):
        d, gguf = self.files()

        def run(cmd, check=True, **kw):
            out = Path(cmd[cmd.index("--out") + 1]) / "tokenizer"
            out.mkdir(parents=True, exist_ok=True)
            (out / "vocab.json").write_text("{}", encoding="utf-8")
            (out / "chat_template.jinja").write_text("x", encoding="utf-8")
            self.assertEqual(cmd[cmd.index("--chat-template") + 1], str(maya.IK2_TEMPLATE))   # (the same template)
            return SimpleNamespace(returncode=0)
        with patch.object(maya, "run", run):
            maya.ik2_tokenizer_step(small(), d, gguf)
        rec = json.loads((d / "maya-ik2" / "sources.json").read_text(encoding="utf-8"))
        self.assertEqual([f["name"] for f in rec["files"]], list(SHARDS))

    def test_the_config_three_cards(self):
        d, gguf = self.files()
        tok = d / "maya-ik2" / "tokenizer"
        tok.mkdir(parents=True)
        mtp = d / "Inkling-2-Small-MTP-BF16.gguf"
        pc = {"gpus": [card(32, i, "70", "Tesla V100") for i in range(3)], "backend": "cuda"}
        with patch.object(maya, "ROOT", self.root),                 patch.object(maya, "write_run_script", lambda p, port: p.with_name("run-" + p.stem + ".sh")):
            path = maya.write_config_ik2(small(), pc, {}, gguf, tok, 32768, self.root / "models", d, None, mtp)
        cfg = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(cfg["args"][cfg["args"].index("--gpus") + 1], "3")   # (maya-ik2's split over the 3 cards)
        self.assertEqual(cfg["gpu"], [0, 1, 2])
        self.assertIn("IK2_WARM", cfg["env"])                            # (the offload tier: Small's own profile)
        path.unlink()
        apu = {"gpus": [dict(card(0.5, 0, "gfx1151", "AMD Radeon (gfx1151)"), unified_memory=True, memory_gb=176)],
               "backend": "hip"}
        with patch.object(maya, "ROOT", self.root), \
                patch.object(maya, "write_run_script", lambda p, port: p.with_name("run-" + p.stem + ".sh")):
            path = maya.write_config_ik2(small(), apu, {}, gguf, tok, 32768, self.root / "models", d, None, mtp)
        cfg = json.loads(path.read_text(encoding="utf-8"))
        self.assertNotIn("IK2_WARM", cfg["env"])   # (an APU: every expert stays in its memory - no warm copy at start)
        path.unlink()
        sun = {"gpus": [card(0.5, 0, "gfx1151", "AMD Radeon (gfx1151)")], "backend": "hip"}   # (as the setup reads Sun)
        with patch.object(maya, "ROOT", self.root),                 patch.object(maya, "write_run_script", lambda p, port: p.with_name("run-" + p.stem + ".sh")):
            path = maya.write_config_ik2(small(), sun, {}, gguf, tok, 32768, self.root / "models", d, None, mtp)
        self.assertNotIn("IK2_WARM", json.loads(path.read_text(encoding="utf-8"))["env"])

    def test_the_config(self):
        d, gguf = self.files()
        tok = d / "maya-ik2" / "tokenizer"
        tok.mkdir(parents=True)
        mtp = d / "Inkling-2-Small-MTP-BF16.gguf"
        pc = {"gpus": [card(32, 0, "70", "Tesla V100"), card(32, 1, "70", "Tesla V100")], "backend": "cuda"}
        with patch.object(maya, "ROOT", self.root), \
                patch.object(maya, "write_run_script", lambda p, port: p.with_name("run-" + p.stem + ".sh")):
            path = maya.write_config_ik2(small(), pc, {}, gguf, tok, 32768, self.root / "models", d, None, mtp)
        cfg = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(path.name, "maya-inkling-2-small.json")
        self.assertEqual(cfg["args"], ["--model", str(gguf), "--max-context", "32768", "--gpus", "2",
                                       "--draft", str(mtp), "--drafting", "auto"])
        self.assertEqual(cfg["env"], {"IK2_KV": "fp8",                  # (FP8 cache + Small's own expert profile,
                                      "IK2_SPLIT_TP": "auto",           #  TP where this PC measures it faster, the
                                      "IK2_SPLIT_PIN": "0",             #  other GPUs' experts kept out of RAM)
                                      "IK2_WARM": str(maya.ROOT / "data" / "expert-profile-ik2small.bin")})
        self.assertEqual((cfg["sampling"], cfg["reasoning_effort"]), ({"temperature": 1.0, "top_p": 1.0}, "high"))
        self.assertEqual((cfg["model_name"], cfg["gpu"]), ("inkling-2-small", [0, 1]))
        self.assertEqual((cfg["installer"]["ik2_quant"], Q.model_key(cfg), Q.family_of(cfg)),
                         (Q.IK2_SMALL_QUANT, "ik2", "ik2"))
        self.assertFalse((self.root / "maya-inkling-2-mini.json").exists())   # (Mini's config not touched)
        prof = self.root / "small.bin"
        prof.write_bytes(b"x")
        path.unlink()                                                   # (a fresh config: no earlier env kept)
        with patch.object(maya, "ROOT", self.root), patch.object(maya, "IK2_SMALL_PROFILE", prof), \
                patch.object(maya, "write_run_script", lambda p, port: p.with_name("run-" + p.stem + ".sh")):
            maya.write_config_ik2(small(), pc, {}, gguf, tok, 32768, self.root / "models", d, None, mtp)
        cfg = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(cfg["env"].get("IK2_WARM"), str(prof))       # (its own profile where it exists: the offload tier)

    def test_pictures_on(self):
        d, _ = self.files()
        seen = []

        def offer(a, what, folder, files, m):
            seen.append([f.name for f in files])
            for f in files:
                f.write_bytes(b"x")
            return True
        with patch.object(maya, "offer_download", offer), patch.object(maya, "sha256_checked", lambda *x: True), \
                patch.object(maya, "file_incomplete", lambda m, f: None if f.exists() else "missing"), \
                patch.object(maya, "vision_encoder_ready", lambda *x: True):
            v = maya.ik2_vision_step(small(), {}, {}, Path("."), d)
        self.assertEqual(seen, [["mmproj-Inkling-2-Small-F16.gguf"]])
        self.assertEqual(v, {"exe": str(maya.VEXE), "mmproj": str(d / "mmproj-Inkling-2-Small-F16.gguf"), "gpu": True})
        with patch.object(maya, "offer_download", side_effect=AssertionError("no download")):
            self.assertIsNone(maya.ik2_vision_step(small(no_vision=True), {}, {}, Path("."), d))

    def test_drafter_step(self):
        d, _ = self.files()
        seen = []

        def offer(a, what, folder, files, m):
            seen.append([f.name for f in files])
            return False
        with patch.object(maya, "offer_download", offer):
            self.assertIsNone(maya.ik2_drafter_step(small(), d, 32, 32768, "fp8"))
        self.assertEqual(seen, [["Inkling-2-Small-MTP-BF16.gguf"]])

    def test_check_pc_refuses_too_little(self):
        with patch.object(maya, "WIN", False), patch.object(maya.sys, "platform", "linux"), \
                patch.object(maya.S, "is_wsl", return_value=False), patch.object(maya, "mem_gb", return_value=(64.0, 60.0)), \
                patch.object(maya.S, "gpus", return_value=[card(24, arch="86")]):
            # (no SSD tier: 64 GB of RAM beside a 24 GB card cannot hold it - said before anything is downloaded)
            self.assertIn("Inkling 2 Small needs about 150 GB of RAM and VRAM together",
                          refusal(lambda: maya.check_pc(small(), "ik2")))
        with patch.object(maya, "WIN", False), patch.object(maya.sys, "platform", "linux"), \
                patch.object(maya.S, "is_wsl", return_value=False), patch.object(maya, "mem_gb", return_value=(12.0, 10.0)), \
                patch.object(maya.S, "gpus", return_value=[card(8, arch="86", name="NVIDIA GeForce RTX 3050")]):
            self.assertIn("Inkling 2 Small needs one NVIDIA GPU with 12 GB of VRAM or more",
                          refusal(lambda: maya.check_pc(small(), "ik2")))


class Gpus(unittest.TestCase):
    """The GPU question: Inkling-2-Small offers every card where its engine takes more than two (ik2_fit.max_gpus);
    Inkling-2-Mini's question as before (one or two)."""

    def ask(self, a, n_engine):
        seen = {}

        def pick(title, intro, opts, default, yes, *x):
            seen.update(rows=[o[0] for o in opts], default=default, intro=intro)
            return default
        found = [card(32, i, "70", "Tesla V100-PCIE-32GB") for i in range(3)]
        with patch.object(maya, "choose", pick), patch.object(maya, "WIN", False), \
                patch.object(maya.IK2F, "max_gpus", lambda *x, **k: n_engine), patch.object(maya, "ok", lambda *x: None):
            got = maya.choose_gpus(a, found, 70, "ik2")
        return [g["index"] for g in got], seen

    def test_small_on_three(self):
        got, seen = self.ask(small(gpus=None, gpu=None), 3)
        self.assertEqual((got, len(seen["rows"])), ([0, 1, 2], 3))   # (recommended: more of its experts in VRAM)
        self.assertIn("each next one", seen["intro"][1])
        got, seen = self.ask(small(gpus=None, gpu=None), 2)             # (the engine on this branch: two)
        self.assertEqual((got, len(seen["rows"])), ([0, 1], 2))

    def test_mini_as_before(self):
        got, seen = self.ask(args(gpus=None, gpu=None), 3)
        self.assertEqual((got, len(seen["rows"])), ([0], 2))           # (every expert on one 32 GB card)
        self.assertIn("three or more: not yet", " ".join(seen["intro"]))


class ModelsPage(unittest.TestCase):
    def test_catalog_and_command(self):
        from serve import model_pull as P
        rows = {r["id"]: r for r in P.catalog(ROOT, glm_sizes={}, cfg={"backend": "cuda"}, ccs=[70], other_sizes={})}
        row = rows["inkling-2-small"]
        self.assertEqual((row["name"], row["family"], row["by"]), ("Inkling 2 Small · IQ2_XXS-mix", "ik2", "peasantsmith"))
        self.assertIn("inkling-2-mini-maya-l", rows)                  # (Mini's as before)
        hip = {r["id"] for r in P.catalog(ROOT, glm_sizes={}, cfg={"backend": "hip"}, ccs=[], other_sizes={})}
        self.assertEqual(("inkling-2-small" in hip, "inkling-2-mini-maya-l" in hip),
                         (sys.platform.startswith("linux"), sys.platform.startswith("linux")))
        cmd = P.setup_command("inkling-2-small", None)
        self.assertEqual(cmd[cmd.index("--model") + 1], "inkling-2-small")

    def test_its_card(self):
        from serve import models as M
        cfg = {"exe": "/b/maya-ik2", "args": ["--model", "/m/Inkling-2-Small-IQ2_XXS-mix-00001-of-00004.gguf",
                                              "--max-context", "32768", "--gpus", "2"],
               "gpu": [0, 1], "env": {"IK2_KV": "fp8"}, "model_name": "inkling-2-small",
               "installer": {"family": "ik2", "ik2_quant": Q.IK2_SMALL_QUANT, "ik2_vram_gb": 32}}
        self.assertEqual(M.ik2_size(cfg), "small")
        mini = dict(cfg, installer={"family": "ik2", "ik2_quant": Q.IK2_QUANT})
        self.assertEqual(M.ik2_size(mini), "mini")
        with patch.object(M, "machine_gpus", return_value=[]):
            ch = M.choices(cfg)
        self.assertIn("auto", ch["draft"])


class ModelsPageVerdict(unittest.TestCase):
    """The Models page's line for Inkling-2-Small: the setup's verdict on its cards and this PC's RAM."""

    def test_ram_short_and_three_cards(self):
        from serve import models as M
        cfg = {"family": "ik2", "gpu": [0, 1, 2], "backend": "cuda"}
        cards = [{"index": i, "vram_gb": 32.0} for i in range(3)]
        with patch.object(M, "machine_gpus", lambda *a: cards), patch.object(M, "hy4_ram_gb", lambda: 48.0):
            v = M.ik2_small_verdicts(cfg, 32.0, [32768])
        self.assertEqual(v["fp8"]["32768"][0], "does not fit")
        self.assertTrue(v["fp8"]["32768"][1].startswith("Inkling 2 Small needs about 150 GB of RAM"))
        with patch.object(M, "machine_gpus", lambda *a: cards), patch.object(M, "hy4_ram_gb", lambda: 183.0):
            v = M.ik2_small_verdicts(cfg, 32.0, [32768])
        self.assertEqual(v["fp8"]["32768"][0], "runs")
        self.assertIn("on the 3 cards", v["fp8"]["32768"][1])
        self.assertIsNone(M.ik2_small_verdicts(cfg, 0.0, [32768]))


IQ1S = {"Inkling-2-Small-IQ1_S-mix-00001-of-00003.gguf": 44265834752,
        "Inkling-2-Small-IQ1_S-mix-00002-of-00003.gguf": 44967140320,
        "Inkling-2-Small-IQ1_S-mix-00003-of-00003.gguf": 40509324448}


class SmallerFile(unittest.TestCase):
    """Inkling-2-Small's IQ1_S-mix (129.7 GB): its ids, its pinned files, its fit figures, the setup's pick (the
    IQ2_XXS-mix where it fits, else this one; a named file set as named; the config before's kept), its Models row."""

    def test_ids(self):
        for name in ("inkling-2-small-iq1_s-mix", "inkling-2-small-iq1s", "Inkling-2-Small-IQ1_S-mix"):
            self.assertEqual(Q.resolve(name), ("ik2", Q.IK2_SMALL_IQ1S), name)
        self.assertEqual(Q.resolve("inkling-2-small"), ("ik2", Q.IK2_SMALL_QUANT))
        for name, auto in (("inkling-2-small", True), ("inkling-2-small-iq1_s-mix", False),
                           ("inkling-2-small-iq2_xxs-mix", False)):
            a = args(model=name)
            self.assertIsNone(maya.model_option(a))
            self.assertEqual(a.ik2_small_auto, auto, name)
        self.assertTrue(Q.ik2_small_key(Q.IK2_SMALL_IQ1S))
        self.assertFalse(Q.is_ik2_mini({"installer": {"family": "ik2", "ik2_quant": Q.IK2_SMALL_IQ1S}}))
        self.assertEqual(Q.shown("ik2", Q.IK2_SMALL_IQ1S), "Inkling 2 Small · IQ1_S-mix")
        self.assertEqual(Q.config_stem("ik2", Q.IK2_SMALL_IQ1S), "maya-inkling-2-small")
        self.assertEqual([Q.ik2_fit_size(k) for k in (Q.IK2_QUANT, Q.IK2_SMALL_QUANT, Q.IK2_SMALL_IQ1S)],
                         ["mini", "small", "small-iq1s"])
        self.assertEqual(maya.ik2_size(args(ik2_quant=Q.IK2_SMALL_IQ1S)), "small-iq1s")

    def test_pinned(self):
        top = json.loads(maya.IK2_MANIFEST.read_text(encoding="utf-8"))["small"]
        man = top["sizes"][Q.IK2_SMALL_IQ1S]
        self.assertEqual(man["repo"], "peasantsmith/Inkling-2-Small-GGUF")
        self.assertRegex(man["revision"], r"^[0-9a-f]{40}$")
        self.assertEqual({k: v[0] for k, v in man["files"].items()}, IQ1S)
        self.assertAlmostEqual(sum(IQ1S.values()) / 1e9, 129.742, places=3)
        for name, (_, sha) in man["files"].items():
            self.assertRegex(sha, r"^[0-9a-f]{64}$", name)
            self.assertNotIn("maya", name.lower())
        m = maya.ik2_entry(Q.IK2_SMALL_IQ1S)
        self.assertEqual((m["gguf"], m["quant"], m["repo"]), (next(iter(IQ1S)), Q.IK2_SMALL_IQ1S, man["repo"]))
        self.assertEqual(maya.ik2_entry(Q.IK2_SMALL_QUANT)["gguf"], next(iter(SHARDS)))   # (the larger: as before)

    def test_fit(self):
        z, big = F.size("small-iq1s"), F.size("small")
        self.assertLess(z["experts"], big["experts"])
        self.assertEqual(z["min_total"], 130.0)
        self.assertEqual(F.verdict(32, 183, 32768, model="small-iq1s")[0], "runs")
        # (two cards: the other card's experts stay out of RAM - split_ram)
        self.assertEqual(F.verdict_two(16, 16, 96, 32768, model="small-iq1s")[0], "does not fit")
        # (the 129.7 GB file runs where the 150 GB one does not fit)
        self.assertEqual(F.verdict(32, 110, 32768, model="small-iq1s")[0], "runs")
        self.assertEqual(F.verdict(32, 110, 32768, model="small")[0], "does not fit")
        self.assertEqual(F.verdict_two(24, 24, 96, 32768, model="small-iq1s")[0], "runs")
        self.assertEqual(F.verdict_two(24, 24, 96, 32768, model="small")[0], "does not fit")
        self.assertIsNone(F.drafting_off_reason("70", 32, 32768, gpus2=True, model="small-iq1s"))

    def test_pick(self):
        with tempfile.TemporaryDirectory() as t:
            d = Path(t)
            self.assertEqual(maya.ik2_small_pick(d, {}, True), Q.IK2_SMALL_QUANT)    # (fits: the larger)
            self.assertEqual(maya.ik2_small_pick(d, {}, False), Q.IK2_SMALL_IQ1S)    # (else the smaller)
            prev = {"exe": "/b/maya-ik2", "installer": {"family": "ik2", "ik2_quant": Q.IK2_SMALL_IQ1S}}
            self.assertEqual(maya.ik2_small_pick(d, prev, True), Q.IK2_SMALL_IQ1S)   # (the config before's)
            a = small(ik2_small_auto=False)
            self.assertEqual(maya.ik2_quant_pick(a, d, {}, False), Q.IK2_SMALL_QUANT)   # (named: as named)
            a = small(ik2_small_auto=True)
            self.assertEqual(maya.ik2_quant_pick(a, d, {}, False), Q.IK2_SMALL_IQ1S)
        self.assertTrue(maya.ik2_small_fits([32.0], 183.0, False))      # (VRAM + RAM >= 150)
        self.assertFalse(maya.ik2_small_fits([24.0], 110.0, False))     # (134: the smaller one)
        self.assertTrue(maya.ik2_small_fits([24.0, 24.0], 110.0, False))
        self.assertFalse(maya.ik2_small_fits([120.0], 0.0, True))       # (a 128 GB APU)
        self.assertTrue(maya.ik2_small_fits([176.0], 0.0, True))

    def test_ik2_whole_requires_all_shards(self):
        with tempfile.TemporaryDirectory() as t:
            d = Path(t)
            m = {"gguf": "m-00001-of-00003.gguf",
                 "files": {"m-00001-of-00003.gguf": 10, "m-00002-of-00003.gguf": 20, "m-00003-of-00003.gguf": 30}}
            (d / "m-00001-of-00003.gguf").write_bytes(b"x" * 10)
            self.assertFalse(maya.ik2_whole(m, d))                       # (only part 1 of 3)
            (d / "m-00002-of-00003.gguf").write_bytes(b"x" * 20)
            self.assertFalse(maya.ik2_whole(m, d))                       # (part 3 still missing)
            (d / "m-00003-of-00003.gguf").write_bytes(b"x" * 30)
            self.assertTrue(maya.ik2_whole(m, d))                        # (all 3 parts whole)

    def test_models_page_row(self):
        from serve import model_pull as P
        self.assertEqual(P.IK2_SMALL_IQ1S[:3], ("inkling-2-small-iq1_s-mix", "ik2", Q.IK2_SMALL_IQ1S))
        cmd = P.setup_command("inkling-2-small-iq1_s-mix", None)
        self.assertEqual(cmd[cmd.index("--model") + 1], "inkling-2-small-iq1_s-mix")
        rows = {r["id"]: r for r in P.catalog(ROOT, glm_sizes={}, cfg={"backend": "cuda"}, ccs=[70], other_sizes={})}
        self.assertEqual(rows["inkling-2-small-iq1_s-mix"]["name"], "Inkling 2 Small · IQ1_S-mix")
        from serve import models as M
        cfg = {"exe": "/b/maya-ik2", "installer": {"family": "ik2", "ik2_quant": Q.IK2_SMALL_IQ1S}}
        self.assertEqual(M.ik2_size(cfg), "small-iq1s")


class AmdTwoGpuSplit(unittest.TestCase):
    """Inkling 2 Small on two AMD GPUs (e.g. RX 7900 XTX + Gorgon Halo on Sun, or two discrete RDNA 3/4 cards)."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)

    def test_ik2_fit_allows_two_amd_gpus_for_small_only(self):
        self.assertEqual(F.max_gpus("hip", False, "small"), 2)
        self.assertEqual(F.max_gpus("hip", False, "small-iq1s"), 2)
        self.assertEqual(F.max_gpus("hip", False, "mini"), 1)
        xtx = {"arch": "gfx1100", "vram_gb": 24.0}
        halo = {"arch": "gfx1151", "vram_gb": 0.5, "unified_memory": True, "memory_gb": 168.3}
        self.assertIsNone(F.unsupported("hip", False, 2, [xtx, halo], 187.0, model="small"))
        self.assertIsNone(F.unsupported("hip", False, 2, [xtx, {"arch": "gfx1201", "vram_gb": 32.0}], 128.0, model="small"))
        self.assertIsNone(F.unsupported("hip", False, 2, [xtx, {"arch": "gfx1200", "vram_gb": 16.0}], 128.0, model="small"))
        self.assertIsNone(F.unsupported("hip", False, 2, [xtx, {"arch": "gfx1030", "vram_gb": 16.0}], 187.0, model="small"))
        self.assertIsNone(F.unsupported("hip", False, 2, [xtx, {"arch": "gfx1031", "vram_gb": 12.0}], 187.0, model="small"))
        self.assertIn("12 GB of VRAM or more", F.unsupported("hip", False, 1, [{"arch": "gfx1200", "vram_gb": 8.0}], 187.0, model="small"))
        self.assertIn("12 GB of VRAM or more", F.unsupported("hip", False, 2, [xtx, {"arch": "gfx1200", "vram_gb": 8.0}], 187.0, model="small"))
        self.assertIn("one or two GPUs", F.unsupported("hip", False, 3, [], 187.0, model="small"))
        self.assertIn("RDNA 2", F.unsupported("hip", False, 2, [xtx, {"arch": "gfx1036", "vram_gb": 16.0}], 187.0, model="small"))
        self.assertIn("RDNA 2", F.unsupported("hip", False, 2, [xtx, {"arch": "gfx942", "vram_gb": 192.0}], 187.0, model="small"))
        self.assertIsNone(F.drafting_off_reason(None, 24.0, 65536, "fp8", hip=True, apu=False, gpus2=True, model="small"))

    def test_write_config_and_setup_write_two_gpu_amd_split(self):
        d = self.root / "models/Inkling-2-Small"
        d.mkdir(parents=True)
        gguf = d / "Inkling-2-Small-IQ2_XXS-mix-00001-of-00004.gguf"
        gguf.write_bytes(b"g")
        tok = d / "maya-ik2/tokenizer"
        tok.mkdir(parents=True)
        mtp = d / "Inkling-2-Small-MTP-BF16.gguf"
        xtx = {"index": 1, "arch": "gfx1100", "name": "AMD Radeon RX 7900 XTX", "vram_gb": 24.0}
        halo = {"index": 0, "arch": "gfx1151", "name": "AMD Radeon 8065S", "vram_gb": 0.5,
                "unified_memory": True, "memory_gb": 168.3}
        pc = {"gpus": [xtx, halo], "backend": "hip"}
        prof = self.root / "small.bin"
        prof.write_bytes(b"p")
        with patch.object(maya, "ROOT", self.root), patch.object(maya, "IK2_SMALL_PROFILE", prof), \
                patch.object(maya, "write_run_script", lambda p, port: p.with_name("run-" + p.stem + ".sh")):
            path = maya.write_config_ik2(small(), pc, {}, gguf, tok, 65536, self.root / "models", d, None, mtp)
        cfg = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(cfg["backend"], "hip")
        self.assertEqual(cfg["gpu"], [1, 0])
        self.assertEqual(cfg["args"][cfg["args"].index("--gpus") + 1], "2")
        self.assertEqual(cfg["env"]["IK2_WARM"], str(prof))

        # Full set_up_ik2 verdict and quant pick on Sun's discrete + APU pair
        raw_pc = {"gpus": [dict(xtx), {"index": 0, "arch": "gfx1151", "name": "AMD Radeon 8065S", "vram_gb": 0.5}],
                  "backend": "hip"}
        said, seen = [], {}
        with patch.object(maya, "ROOT", self.root), patch.object(maya, "WIN", False), \
                patch.object(maya, "check_pc", return_value=raw_pc), \
                patch.object(maya, "mem_gb", return_value=(187.0, 170.0)), \
                patch.object(maya, "choose_context", lambda a, prev, opts, rec: 65536), \
                patch.object(maya, "ik2_dir", return_value=d), \
                patch.object(maya, "tools_step", return_value=d), \
                patch.object(maya, "build_step", return_value={}), \
                patch.object(maya, "ik2_model_step", return_value=gguf), \
                patch.object(maya, "ik2_drafter_step", return_value=mtp), \
                patch.object(maya, "ik2_tokenizer_step", return_value=tok), \
                patch.object(maya, "ik2_vision_step", return_value=None), \
                patch.object(maya, "write_config_ik2",
                             lambda a, pc_, *r: seen.update(gpus=pc_["gpus"], quant=a.ik2_quant) or path), \
                patch.object(maya.IK2_EXE.__class__, "exists", lambda self: True), \
                patch.object(maya, "ok", said.append), patch.object(maya, "warn"), patch.object(maya, "step"):
            maya.set_up_ik2(small(backend="hip", yes=True), {})
        self.assertEqual([g["index"] for g in seen["gpus"]], [1, 0])
        self.assertEqual(seen["quant"], Q.IK2_SMALL_QUANT)
        self.assertTrue(any("two GPUs:" in s and "every expert in VRAM across the two cards" in s for s in said), said)

    def test_models_page_verdict_uses_both_amd_gpus(self):
        from serve import models as M
        cfg = {"backend": "hip", "gpu": [1, 0], "installer": {"family": "ik2", "ik2_quant": Q.IK2_SMALL_QUANT}}
        gpus = [
            {"index": 0, "arch": "gfx1151", "vram_gb": 0.5},
            {"index": 1, "arch": "gfx1100", "vram_gb": 24.0},
        ]
        with patch.object(M, "machine_gpus", return_value=gpus), patch.object(M, "hy4_ram_gb", return_value=187.0):
            v = M.ik2_small_verdicts(cfg, 24.0, [65536])
        self.assertEqual(v["fp8"]["65536"][0], "fast")
        self.assertIn("across the two cards", v["fp8"]["65536"][1])


if __name__ == "__main__":
    unittest.main()
