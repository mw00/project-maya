# Project Maya - qwen4moe
"""tools/test_qwen4moe_quants.py - Qwen4-35B-A3B's names (tools/maya_quants.py) and its CI check's chat
(tools/ci/t1.py): each of unsloth's 23 GGUFs by unsloth's name (the 22 the setup offers, and BF16 which it does not:
known, named, loadable), never a Maya tier, its routed experts' bits (recomputed
here from ggml's block sizes and checked against the files' headers), its setup id, full name, name on screen and config name, every name it is known by, a config's family,
quant, tier, sampling and thinking budget - and Qwen3.8 (CYBER-FROST, family "qwen") exactly as before.  No GPU, no
network, no model file.

    python -m unittest tools.test_qwen4moe_quants -v
"""
import json
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tools"), str(ROOT / "tools" / "ci")]
import maya_quants as Q  # noqa: E402
import t1  # noqa: E402

try:
    import qwen4moe_setup as S  # noqa: E402  (the setup's own module: its names must be these)
except ImportError:  # pragma: no cover - the setup not in this tree
    S = None
try:
    import qwen4moe_detect as QD  # noqa: E402  (the detector: its family names)
except ImportError:  # pragma: no cover
    QD = None

# ggml's bits a weight for each block type (ggml-common.h: a block's bytes * 8 / its weights), written out here so a
# slip in maya_quants.GGML_BLOCKS shows
BPW = {"IQ1_S": 1.5625, "IQ1_M": 1.75, "IQ2_XXS": 2.0625, "IQ2_XS": 2.3125, "IQ2_S": 2.5625, "IQ3_XXS": 3.0625,
       "IQ3_S": 3.4375, "IQ4_XS": 4.25, "IQ4_NL": 4.5, "Q2_K": 2.625, "Q3_K": 3.4375, "Q4_K": 4.5, "Q5_K": 5.5,
       "Q6_K": 6.5625, "Q8_0": 8.5, "MXFP4": 4.25, "BF16": 16.0, "F16": 16.0}
# unsloth's 22 offered quants, ISTA-DASLab's 4 GSQ-RCO quants, and BF16 (NOT_OFFERED)
UNSLOTH_NAMES = ("UD-IQ1_S", "UD-IQ1_M", "UD-IQ2_XXS", "UD-IQ2_XS", "UD-IQ2_S", "UD-IQ2_M", "UD-Q2_K_XL", "UD-IQ3_XXS",
                 "UD-IQ3_S", "UD-Q3_K_XL", "UD-IQ4_XS", "UD-IQ4_NL", "UD-Q4_K_S", "UD-Q4_K_M", "UD-Q4_K_XL", "UD-Q5_K_S",
                 "UD-Q5_K_M", "UD-Q5_K_XL", "UD-Q6_K", "UD-Q6_K_XL", "Q8_0", "UD-Q8_K_XL", "BF16")
ISTA_NAMES = ("GSQ-RCO-IQ2_S", "GSQ-RCO-Q2_K_XL", "GSQ-RCO-IQ3_XXS", "GSQ-RCO-IQ3_S")
NAMES = (*UNSLOTH_NAMES[:-1], *ISTA_NAMES, "BF16")
# the ones Maya offers: FITQ first (FITQ_LIVE), then the GGUFs less the owner's decision of 4 Dec 2026 (BF16 is not
# offered; the biggest GGUF is UD-Q8_K_XL), written out here so NOT_OFFERED / HELD showing something else shows
FITQ_NAMES = ("FITQ-4.0bpw",)
GGUF_OFFERED = tuple(n for n in NAMES if n != "BF16")
OFFERED = (*FITQ_NAMES, *GGUF_OFFERED)
CARD = ({"temperature": 1.0, "top_p": 0.95, "top_k": 20}, "high")


def config(quant="UD-Q4_K_XL", key="ud-q4_k_xl", exe="/m/build/maya-qwen4moe"):
    """A Qwen4 config as the setup writes it (maya.py write_config_qwen4moe)."""
    inst = {"family": "qwen4moe", "quant": quant, **({"qwen4moe_quant": key} if key else {}), "drafting": "auto"}
    return {"exe": exe, "args": ["--serve", "--model", f"/m/Qwen4-35B-A3B/{quant}/Qwen4-35B-A3B-{quant}-00001-of-00002"
                                 ".gguf", "--max-context", "32768", "--kv", "f16", "--drafting", "auto"],
            "installer": inst}


class Bits(unittest.TestCase):
    def test_bits_from_the_types(self):
        """Each quant's 120 routed-expert tensors (gate, up, down x 40 trunk layers), the bits recomputed from ggml."""
        self.assertEqual(list(NAMES), list(Q.QWEN4_EXPERT_TYPES))
        for name, mix in Q.QWEN4_EXPERT_TYPES.items():
            self.assertEqual(sum(mix.values()), 120, name)
            bits = sum(n * BPW[t] for t, n in mix.items()) / 120
            self.assertAlmostEqual(Q.qwen4_bits(name), bits, places=9, msg=name)
            self.assertAlmostEqual(Q.qwen4_bits(name.lower()), bits, places=9, msg=name)   # (by its key too)
        for t, (weights, size) in Q.GGML_BLOCKS.items():
            self.assertAlmostEqual(size * 8 / weights, BPW[t], places=9, msg=t)
        self.assertAlmostEqual(Q.qwen4_bits("UD-Q4_K_XL"), 5.3125)
        self.assertAlmostEqual(Q.qwen4_bits("BF16"), 16.0)

    def test_bits_from_the_headers(self):
        """The types against the files' headers, as the download manifest records them (tools/qwen4/download.json,
        read from every file at QWEN4_REVISION): the routed experts' bytes over their weights (the BF16 file's bytes
        / 2) are qwen4_bits exactly, and its expert_bits (3 decimals) agree."""
        try:
            quants = json.loads(Q.QWEN4_MANIFEST.read_text(encoding="utf-8"))["quants"]
            weights = quants["BF16"]["bytes"]["routed_experts"] / 2
        except (OSError, ValueError, KeyError, TypeError) as e:
            self.skipTest(f"no header data in {Q.QWEN4_MANIFEST}: {e!r}")
        self.assertEqual(list(quants), list(NAMES))
        for name in NAMES:
            self.assertAlmostEqual(quants[name]["bytes"]["routed_experts"] * 8 / weights, Q.qwen4_bits(name), places=9,
                                   msg=name)
            self.assertAlmostEqual(quants[name]["expert_bits"], Q.qwen4_bits(name), delta=0.0006, msg=name)

    def test_the_order(self):
        """Smallest first within each maker: a later quant never has fewer bits."""
        for group in (UNSLOTH_NAMES, ISTA_NAMES):
            bits = [Q.qwen4_bits(n) for n in group]
            self.assertEqual(bits, sorted(bits), group)

    def test_none_is_a_maya_quant(self):
        """unsloth's files keep unsloth's names: no Maya tier, not in QUANTS (Maya's own), named as OTHERS are."""
        self.assertEqual(Q.QWEN4_QUANTS, tuple((Q.QWEN4, n.lower(), n, f"qwen4-{n.lower()}") for n in OFFERED))
        self.assertFalse([row for row in Q.QUANTS if row[0] == Q.QWEN4])
        for name in NAMES:
            key = name.lower()
            self.assertIsNone(Q.tier(Q.QWEN4, key), name)
            self.assertEqual(Q.OTHERS[(Q.QWEN4, key)], name)
            self.assertNotIn("Maya", Q.shown(Q.QWEN4, key) + Q.full_name(Q.QWEN4, key), name)
        self.assertEqual(Q.tier_of(config()), "UD-Q4_K_XL")

    @unittest.skipIf(S is None, "tools/qwen4moe_setup.py is not in this tree")
    def test_the_setup_has_the_same_quants(self):
        self.assertEqual(tuple(Q.QWEN4_NAMES.values()), S.QUANT_NAMES)
        self.assertEqual(S.OFFERED, OFFERED)                       # (FITQ first, then the 26 GGUFs: BF16 is not one)
        self.assertEqual(S.OFFERED, tuple([n for n in S.FITQ_QUANTS if n not in S.NOT_OFFERED and n not in S.HELD] +
                                          [n for n in S.QUANT_NAMES if n not in S.FITQ_QUANTS and n not in S.NOT_OFFERED
                                           and n not in S.HELD]))
        self.assertEqual(list(S.HELD), [] if S.FITQ_LIVE else list(S.FITQ_QUANTS))
        self.assertEqual(list(S.NOT_OFFERED), ["BF16"])            # (the one place; its reason is there)
        self.assertTrue(S.NOT_OFFERED["BF16"].strip())
        self.assertEqual(Q.QWEN4_REPO, S.REPO)
        self.assertEqual(S.FAMILY, Q.QWEN4)
        self.assertEqual(S.MODEL, Q.MODEL[Q.QWEN4])

    @unittest.skipIf(QD is None, "tools/qwen4moe_detect.py is not in this tree")
    def test_the_detectors_families(self):
        self.assertEqual(QD.FAMILY[QD.QWEN4MOE], Q.QWEN4)
        self.assertEqual(QD.FAMILY[QD.QWEN38], "qwen")          # (Qwen3.8 GGUFs: the `maya` engine's, as before)


class Names(unittest.TestCase):
    def test_ids_names_and_configs(self):
        self.assertEqual(Q.setup_id(Q.QWEN4, "ud-q4_k_xl"), "qwen4-ud-q4_k_xl")
        self.assertEqual(Q.full_name(Q.QWEN4, "ud-q4_k_xl"), "Qwen4-35B-A3B-UD-Q4_K_XL")
        self.assertIsNone(Q.full_name(Q.QWEN4, "own"))
        self.assertEqual(Q.shown(Q.QWEN4, "ud-q4_k_xl"), "Qwen4-35B-A3B · UD-Q4_K_XL")
        self.assertEqual(Q.shown(Q.QWEN4, "ud-iq1_s", 21.27), "Qwen4-35B-A3B · UD-IQ1_S (21 GB)")
        self.assertEqual(Q.shown(Q.QWEN4), "Qwen4-35B-A3B")
        self.assertEqual(Q.shown(Q.QWEN4, "bf16"), "Qwen4-35B-A3B · BF16")
        self.assertEqual(Q.config_stem(Q.QWEN4, "ud-q4_k_xl"), "maya-qwen4-ud-q4_k_xl")
        self.assertEqual(Q.config_stem(Q.QWEN4, "UD-Q4_K_XL"), "maya-qwen4-ud-q4_k_xl")
        for key in (None, "", "own", "maya-l"):                 # (a GGUF of the user's own: one config, never None)
            self.assertEqual(Q.config_stem(Q.QWEN4, key), "maya-qwen4", key)
        for name in NAMES:
            stem = Q.config_stem(Q.QWEN4, name.lower())
            self.assertTrue(stem and stem.startswith("maya-qwen4-") and stem != "maya-None", name)

    def test_every_name_it_is_known_by(self):
        for text in ("qwen4-ud-q4_k_xl", "QWEN4-UD-Q4_K_XL", "Qwen4-35B-A3B-UD-Q4_K_XL", "qwen4moe-ud-q4_k_xl",
                     "unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_XL", "hf.co/unsloth/Qwen4-35B-A3B-GGUF:ud-q4_k_xl",
                     " qwen4-ud-q4_k_xl "):
            self.assertEqual(Q.resolve(text), (Q.QWEN4, "ud-q4_k_xl"), text)
        for text in ("qwen4-gsq-rco-iq2_s", "QWEN4-GSQ-RCO-IQ2_S", "Qwen4-35B-A3B-GSQ-RCO-IQ2_S",
                     "ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF:GSQ-RCO-IQ2_S",
                     "ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF:IQ2_S",
                     "hf.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF:iq2_s"):
            self.assertEqual(Q.resolve(text), (Q.QWEN4, "gsq-rco-iq2_s"), text)
        self.assertEqual(Q.qwen4_by("gsq-rco-iq2_s"), "ISTA-DASLab")
        self.assertEqual(Q.qwen4_by("ud-q4_k_xl"), "unsloth")
        self.assertEqual(Q.resolve("qwen4-bf16"), (Q.QWEN4, "bf16"))
        self.assertEqual(Q.resolve("Qwen4-35B-A3B-Q8_0"), (Q.QWEN4, "q8_0"))
        for text in ("qwen4", "Qwen4", "qwen4moe", "Qwen4-35B-A3B", "qwen4-35b", "qwen4-a3b", "Qwen/Qwen4-35B-A3B",
                     "unsloth/Qwen4-35B-A3B-GGUF", "ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF"):
            self.assertEqual(Q.resolve(text), (Q.QWEN4, None), text)
        # (not names of it: a tier alone, the architecture, a bare quant name another model has too, a typo)
        for text in ("qwen4-maya-l", "qwen4exp", "UD-Q4_K_XL", "qwen4-ud-q4_k_xxl", "qwen4-35b-a3b-maya-l", "qwen",
                     "Qwen4-35B-A3B-Maya-L-UD-Q4_K_XL"):   # (no Maya tier in any of its names)
            self.assertIsNone(Q.resolve(text), text)

    def test_bf16_is_not_offered_but_still_named_and_loadable(self):
        """The owner's decision of 4 Dec 2026: BF16 is not offered - not in the offer (QWEN4_QUANTS: the catalog's and
        the setup's rows) and no setup id - but Maya still knows it by every name it has, names it on screen and in a
        config, and reads its bits: a BF16 GGUF of a user's own still loads, it is just not offered."""
        self.assertEqual([k for _f, k, _t, _i in Q.QWEN4_QUANTS], [n.lower() for n in OFFERED])
        self.assertIn("BF16", Q.QWEN4_NAMES.values())
        self.assertIn("BF16", Q.QWEN4_EXPERT_TYPES)
        self.assertIsNone(Q.setup_id(Q.QWEN4, "bf16"))                   # (not a row to download)
        self.assertEqual(Q.OTHERS[(Q.QWEN4, "bf16")], "BF16")
        self.assertEqual(Q.resolve("qwen4-bf16"), (Q.QWEN4, "bf16"))
        self.assertEqual(Q.resolve("unsloth/Qwen4-35B-A3B-GGUF:BF16"), (Q.QWEN4, "bf16"))
        self.assertEqual(Q.full_name(Q.QWEN4, "bf16"), "Qwen4-35B-A3B-BF16")
        self.assertEqual(Q.shown(Q.QWEN4, "bf16"), "Qwen4-35B-A3B · BF16")
        self.assertEqual(Q.config_stem(Q.QWEN4, "bf16"), "maya-qwen4-bf16")
        self.assertAlmostEqual(Q.qwen4_bits("BF16"), 16.0)
        self.assertEqual(Q.tier_of(config(quant="BF16", key="bf16")), "BF16")   # (its config still read)

    @unittest.skipIf(S is None, "tools/qwen4moe_setup.py is not in this tree")
    def test_the_manifest_in_the_tree_pins_all_27_quants_and_the_setup_offers_26(self):
        man = S.load_manifest()                        # (Q.QWEN4_MANIFEST: what the setup and the catalog read)
        self.assertTrue(S.published(man))
        self.assertEqual(man["revision"], "85a51187d937d87d799be9a10fa30732ee31432c")
        self.assertEqual(S.listed(man), list(S.OFFERED))                     # (BF16: pinned, not offered)
        self.assertNotIn("BF16", S.listed(man))
        self.assertEqual(len(S.listed(man)), 27)
        self.assertEqual([n for n in S.QUANT_NAMES if S.quant_parts(S.pinned(man), n)],
                         [*GGUF_OFFERED, "BF16", *S.FITQ_QUANTS])     # (the manifest pins BF16 and FITQ too)
        pins = S.pinned(man)
        parts = [p for n in S.QUANT_NAMES if n not in S.FITQ_QUANTS for p in S.quant_parts(pins, n)]
        tables = [S.table_path(pins, t) for t in S.TABLES]
        vision = [S.mmproj_path(pins, v) for v in S.VISION_CHOICES if v != "off"]
        self.assertEqual(len(parts), 47 + 4)           # (22*2 + 3 unsloth + 4 ISTA weight shards)
        self.assertTrue(all(tables) and all(vision) and S.mtp_path(pins))   # (4 tables, 3 mmproj, the MTP file)
        self.assertEqual(len(set(parts + tables + vision + [S.mtp_path(pins)])), 59)   # (other pins may follow)
        for name in S.QUANT_NAMES:
            parts = S.quant_parts(pins, name)
            if name in S.FITQ_QUANTS:                  # (one model.fitq: tools/test_qwen4moe_fitq.py)
                self.assertEqual([x.rpartition("/")[2] for x in parts], ["model.fitq"], name)
                continue
            if name in S.SEPARATE_TABLE:
                self.assertEqual(len(parts), 1, name)
                self.assertEqual(pins[parts[0]].repo, Q.QWEN4_ISTA_REPO, name)
                self.assertEqual(pins[parts[0]].revision, Q.QWEN4_ISTA_REVISION, name)
                continue
            self.assertEqual(len(parts), 3 if name == "BF16" else 2, name)
            table = S.table_path(pins, S.bundled_table(man, name))   # (its last part: that table, the same size)
            self.assertEqual(pins[parts[-1]].size, pins[table].size, name)
        for group in (UNSLOTH_NAMES, ISTA_NAMES):
            self.assertEqual([S.main_gb(man, n) < S.main_gb(man, m) for n, m in zip(group, group[1:])],
                             [True] * (len(group) - 1), group)               # (the smallest main file first per maker)
        self.assertTrue(S.mtp_path(pins) and S.mmproj_path(pins, S.DEFAULT_VISION))

    @unittest.skipIf(S is None, "tools/qwen4moe_setup.py is not in this tree")
    def test_the_setup_takes_the_same_names(self):
        self.assertEqual(S.MANIFEST, Q.QWEN4_MANIFEST)          # (the manifest's one name)
        self.assertEqual(Q.QWEN4_MANIFEST, ROOT / "tools" / "qwen4" / "download.json")
        for name in S.OFFERED:
            key = name.lower()
            self.assertEqual(S.setup_id(key), Q.setup_id(Q.QWEN4, key))
            self.assertEqual(S.config_stem(key), Q.config_stem(Q.QWEN4, key))
            self.assertEqual(S.shown(key), Q.shown(Q.QWEN4, key))
            self.assertEqual(S.resolve(S.setup_id(key)), Q.resolve(Q.setup_id(Q.QWEN4, key)))
            self.assertEqual(S.key_of(name), key)
        for name in S.NOT_OFFERED:                     # (known and named, but no setup id: never offered)
            key = name.lower()
            self.assertIsNone(Q.setup_id(Q.QWEN4, key))
            self.assertEqual(S.setup_id(key), f"qwen4-{key}")
            self.assertEqual(S.config_stem(key), Q.config_stem(Q.QWEN4, key))
            self.assertEqual(S.shown(key), Q.shown(Q.QWEN4, key))
            self.assertEqual(S.resolve(f"qwen4-{key}"), Q.resolve(f"qwen4-{key}"))
            self.assertEqual(S.key_of(name), key)
        self.assertEqual(S.config_stem(None), Q.config_stem(Q.QWEN4, None))
        for text in S.MODEL_IDS:
            self.assertEqual(Q.resolve(text), (Q.QWEN4, None), text)
        self.assertEqual(S.ids(), [i for _, _, _, i in Q.QWEN4_QUANTS])

    def test_qwen38_unchanged(self):
        """CYBER-FROST and unsloth's Qwen3.8 file keep family "qwen" and its names."""
        self.assertEqual(Q.resolve("cyber-frost"), ("qwen", "q5_k_m"))
        self.assertEqual(Q.resolve("qwen-ud-iq2_xs"), ("qwen", "ud-iq2_xs"))
        self.assertEqual(Q.resolve("Qwen3.8-Flash-Next-UD-IQ2_XS"), ("qwen", "ud-iq2_xs"))
        self.assertEqual(Q.resolve("CYBER-FROST-3.8-PS"), ("qwen", "q5_k_m"))
        cfg = {"exe": "/m/build/maya", "args": ["--pack", "/p", "--ple-gguf", "/g"], "installer": {"family": "qwen"}}
        self.assertEqual(Q.family_of(cfg), "qwen")
        self.assertEqual(Q.model_defaults(cfg), ({"temperature": 1.0, "top_p": 0.95, "top_k": 20}, "xhigh"))
        self.assertEqual(Q.family_of({"exe": "/m/build/maya", "args": ["--pack", "/p", "--ple-gguf", "/g"]}), "qwen")


class Configs(unittest.TestCase):
    def test_family_quant_and_tier(self):
        cfg = config()
        self.assertEqual(Q.family_of(cfg), Q.QWEN4)
        self.assertEqual(Q.family_of({"exe": "C:/Maya/build/maya-qwen4moe.exe", "args": []}), Q.QWEN4)
        self.assertEqual(Q.family_of({"exe": "/b/maya", "installer": {"family": "qwen4moe"}}), Q.QWEN4)
        self.assertEqual((Q.config_key(cfg), Q.tier_of(cfg)), ("ud-q4_k_xl", "UD-Q4_K_XL"))   # (no tier: its name)
        self.assertEqual(Q.config_key(config(key="UD-IQ1_S")), "ud-iq1_s")
        self.assertEqual(Q.config_key(config(key="qwen4-ud-iq2_m")), "ud-iq2_m")
        self.assertEqual(Q.config_key(config(key="Qwen4-35B-A3B-UD-Q4_K_XL")), "ud-q4_k_xl")   # (a full name)
        self.assertEqual(Q.tier_of(config(key="Qwen4-35B-A3B-UD-Q4_K_XL")), "UD-Q4_K_XL")
        self.assertEqual(Q.tier_of(config("UD-IQ2_M", None)), "UD-IQ2_M")    # (no qwen4moe_quant: its "quant")
        self.assertEqual(Q.tier_of(config("UD-IQ1_S", "ud-iq1_s")), "UD-IQ1_S")
        own = config("own", None)
        self.assertEqual((Q.config_key(own), Q.tier_of(own)), (None, "own"))

    def test_sampling_effort_and_thinking_budget(self):
        self.assertEqual(Q.MODEL_DEFAULTS[Q.QWEN4], CARD)
        s, e = Q.model_defaults(config())
        self.assertEqual((s, e), CARD)
        s["temperature"] = 0                                              # (a copy: the table stays)
        self.assertEqual(Q.MODEL_DEFAULTS[Q.QWEN4][0]["temperature"], 1.0)
        for name in NAMES:
            self.assertEqual(Q.default_thinking_budget(config(name, name.lower())), Q.OLD_THINK_BUDGET, name)
        self.assertEqual(Q.OLD_THINK_BUDGET, 32768)
        self.assertEqual(Q.check_thinking_budget(262144), 262144)         # (the card's agentic budget, set by hand)


class CiCheck(unittest.TestCase):
    """tools/ci/t1.py with a Qwen4 config: its family, its chat template, its tokenizer."""

    def test_family(self):
        self.assertEqual(t1.family_of({"exe": "/b/maya-qwen4moe"}), "qwen4moe")
        self.assertEqual(t1.family_of({"exe": "/b/maya", "installer": {"family": "qwen4moe"}}), "qwen4moe")
        self.assertEqual(t1.family_of({"exe": "/b/maya-ling"}), "ling")
        self.assertEqual(t1.family_of({"exe": "C:\\Maya\\build\\maya-qwen4moe.exe"}), "qwen4moe")   # (Windows)
        self.assertEqual(t1.family_of({"exe": "maya-hy4.exe"}), "hy4")
        self.assertEqual(t1.family_of({"exe": "/b/maya"}), "glm")

    def test_template_file(self):
        with tempfile.TemporaryDirectory() as td:
            tree, tok = Path(td) / "tree", Path(td) / "tok"
            tok.mkdir()
            for rel in t1.QWEN4_TEMPLATES:
                (tree / rel).parent.mkdir(parents=True, exist_ok=True)
                (tree / rel).write_text("x", encoding="utf-8")
            self.assertEqual(t1.template_file("qwen4moe", tree, tok), tree / "tools" / "qwen4" / "chat_template.jinja")
            (tree / t1.QWEN4_TEMPLATES[0]).unlink()                       # (Maya's copy not there: the vendored one)
            self.assertEqual(t1.template_file("qwen4moe", tree, tok), tree / t1.QWEN4_TEMPLATES[1])
            (tok / "chat_template.jinja").write_text("y", encoding="utf-8")   # (the tokenizer folder's own first)
            self.assertEqual(t1.template_file("qwen4moe", tree, tok), tok / "chat_template.jinja")
            self.assertEqual(t1.template_file("ling", tree, Path(td) / "none"),
                             tree / "tools" / "ling" / "chat_template.jinja")

    @unittest.skipUnless(any((ROOT / p).is_file() for p in t1.QWEN4_TEMPLATES), "no Qwen4 chat template in this tree")
    def test_thinking_off_render(self):
        """The request T1 sends: the template rendered with thinking off - the effort-off system turn, then an empty
        think block (as tools/qwen4moe_setup.py's thinking_off writes it for --bench)."""
        try:
            fmt = t1.chat_format("qwen4moe", ROOT, ROOT / "no-tokenizer-here")
        except ImportError as e:  # pragma: no cover - jinja2 missing
            self.skipTest(str(e))
        self.assertEqual(fmt("Hi"), "<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n<|im_start|>user\n"
                                    "Hi<|im_end|>\n<|im_start|>assistant\n<think></think>")
        if S is not None:
            self.assertEqual(fmt("Hi"), S.thinking_off("Hi"))


if __name__ == "__main__":
    unittest.main()
