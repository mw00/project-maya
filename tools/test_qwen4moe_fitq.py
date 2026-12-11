# Project Maya - qwen4moe
"""tools/test_qwen4moe_fitq.py - Qwen4-35B-A3B's FITQ quant around the engine: the header reader and the fit
planner's row (tools/qwen4/fitq_table.py, tools/qwen4/fitq_table.json), the download manifest's "fitq" section, the
detector, the names (tools/maya_quants.py), the setup (tools/qwen4moe_setup.py, maya.py set_up_qwen4moe on a fake
install) and the switch that holds the quant back from every list until the owner lets it in.  No GPU, no network,
no model file: the .fitq files here are headers with a few bytes of payload.

    python -m unittest tools.test_qwen4moe_fitq -v
"""
from __future__ import annotations

import contextlib
import hashlib
import io
import json
import os
import re
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tools"), str(ROOT / "tools" / "qwen4")]

import fitq_table as FT  # noqa: E402
import maya_quants as Q  # noqa: E402
import qwen4moe_detect as QD  # noqa: E402
import qwen4moe_fit as F  # noqa: E402
import qwen4moe_setup as S  # noqa: E402

NAME = "FITQ-4.0bpw"
KEY = "fitq-4.0bpw"
FOLDER = "Qwen4-35B-A3B-FITQ-4.0bpw"
REPO = "peasantsmith/Qwen4-35B-A3B-FITQ"
REV = "8f084fb1dfc024bfffc2cb22fef8618a7b4f9eef"
SHA256 = re.compile(r"^[0-9a-f]{64}$")
# the published model.fitq (the Hub's listing at REV)
FITQ_SIZE, FITQ_SHA = 30174578560, "ef91c387f3003f36cdcaab18b8b9fbcbb5e8ffcf02da825b2d0b9f2c6a135955"
GIB = 1 << 30


def tensor(role, layer=-1, kind="packed", nbytes=64, **kw):
    return {"kind": kind, "role": role, "layer": layer, "parts": {"data": [0, nbytes]}, **kw}


def header(n_layer=2, experts=4, mtp=True, table=True, partial=None, model_type="qwen4_moe", vision=True) -> dict:
    """A FITQ header with Qwen4's roles on a tiny geometry: per layer two experts' records (packed, signs), the
    DeltaNet and router records; the head, the embedding (int8 rows), the MTP layer, the n-gram table, vision."""
    t = {}
    for il in range(n_layer):
        for e in range(2):
            t[f"model.language_model.layers.{il}.mlp.experts.{e}.down"] = tensor("experts", il, nbytes=1000)
        t[f"L{il}.in.mlp.experts.{0}.down"] = tensor("signs", il, kind="signs", nbytes=8)
        t[f"model.language_model.layers.{il}.linear_attn.in_proj_qkv.weight"] = tensor("linear_attn", il, nbytes=300)
        t[f"model.language_model.layers.{il}.mlp.gate.weight"] = tensor("router", il, kind="exact", nbytes=20)
    t["lm_head.weight"] = tensor("head", kind="plain8", nbytes=500)
    t["HEAD.in.lm_head"] = tensor("signs", kind="signs", nbytes=4)
    t["model.language_model.hyper_connection_mixer.hc_norm.weight"] = tensor("mixer_final", kind="exact", nbytes=6)
    t["model.language_model.embed_tokens.weight"] = tensor("embedding", kind="int8row", nbytes=70, shape=[4, 16])
    if mtp:
        t["mtp.layers.0.mlp.experts.0.down"] = tensor("mtp", nbytes=200)
        t["mtp.fc_embedding.weight"] = tensor("mtp", nbytes=50)
        t["MTP.in.fc_embedding"] = tensor("signs", kind="signs", nbytes=2)
    if table:
        t["model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight"] = \
            tensor("table", min(1, n_layer - 1), kind="packedrow", nbytes=5000)
        t["model.language_model.layers.1.ple.ple_embedding.layer_multipliers"] = \
            tensor("table_const", min(1, n_layer - 1), kind="exact", nbytes=24)
    if vision:
        t["model.visual.blocks.0.attn.proj.weight"] = tensor("vision", kind="int8row", nbytes=900, shape=[30, 30])
    cfg = {"architectures": ["Qwen4MoeForConditionalGeneration"], "model_type": "qwen4_moe",
           "text_config": {"model_type": model_type, "num_hidden_layers": n_layer, "num_experts": experts,
                           "mtp_num_hidden_layers": 1 if mtp else 0, "max_position_embeddings": 1048576,
                           "hidden_size": 2048, "vocab_size": 248320}}
    return {"format": "FITQ", "version": 1, "tensors": t,
            "meta": {"partial": partial, "model": {"config": cfg}, "names": {"layers": "model.language_model.layers."}}}


def write_fitq(path: Path, hdr: dict | None = None, payload: int = 64, magic=b"FITQ", version=1) -> Path:
    """A .fitq file: the 16-byte frame, the JSON header padded with spaces to 64 bytes, `payload` bytes after it."""
    raw = json.dumps(hdr if hdr is not None else header()).encode("utf-8")
    raw += b" " * ((-(16 + len(raw))) % 64)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(magic + struct.pack("<IQ", version, len(raw)) + raw + b"\0" * payload)
    return path


def fitq_folder(root: Path, hdr: dict | None = None, tokenizer=True) -> Path:
    d = root / FOLDER
    write_fitq(d / "model.fitq", hdr)
    for n in ("config.json", "tokenizer_config.json", "chat_template.jinja", "generation_config.json", "LICENSE"):
        (d / n).write_text("{}" if n.endswith(".json") else "x", encoding="utf-8")
    if tokenizer:
        (d / "tokenizer.json").write_text("{}", encoding="utf-8")
    return d


def said(fn, *a, **k):
    out = io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
        try:
            got = fn(*a, **k)
        except SystemExit as e:
            got = e
    return got, out.getvalue()


class TempDir(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)

    def tearDown(self):
        self._tmp.cleanup()


# ------------------------------------------------------------------------------------------------ the header reader
class Reader(TempDir):
    def test_the_rows_roles(self):
        """Experts and their signs to the layer's first column, the rest to its second; the table and its constants
        to engram_bytes; the in-file vision tower apart (Maya reads pictures with mmproj); the embedding as Q8_0."""
        f = write_fitq(self.root / "m" / "model.fitq")
        hdr = FT.read_header(f)
        self.assertEqual(hdr["_file_bytes"], f.stat().st_size)
        self.assertEqual(hdr["_header_bytes"] % 64, 0)
        row = FT.facts(hdr, "m/model.fitq")
        self.assertEqual(row["layers"], [[2008, 320], [2008, 320]])
        self.assertEqual(row["engram_bytes"], 5024)
        self.assertEqual(row["vision_bytes"], 900)
        self.assertEqual(row["token_embd"], [4 * 16 // 32 * 34, "Q8_0"])
        self.assertEqual(row["output"], 510)
        self.assertEqual(row["mtp"], [200, 52])
        self.assertEqual(row["main_bytes"], 2 * 2328 + 252 + 510 + 68)
        self.assertEqual(row["main"], [["m/model.fitq", f.stat().st_size]])
        self.assertFalse(row["tied"])
        d = FT.describe(hdr)
        self.assertEqual((d["n_layer"], d["n_expert"], d["n_mtp"], d["n_ctx_train"]), (2, 4, 1, 1048576))
        self.assertTrue(d["has_mtp"] and d["has_table"])

    def test_bad_files_are_refused_with_the_reason(self):
        cases = {"magic": write_fitq(self.root / "a.fitq", magic=b"GGUF"),
                 "version": write_fitq(self.root / "b.fitq", version=2),
                 "short": self.root / "c.fitq"}
        cases["short"].write_bytes(b"FITQ\x01\0\0\0")
        for why, f in cases.items():
            with self.subTest(why=why), self.assertRaises(FT.FitqError):
                FT.read_header(f)
        cut = write_fitq(self.root / "d.fitq")
        data = cut.read_bytes()
        cut.write_bytes(data[:40])                     # (the header cut short)
        with self.assertRaises(FT.FitqError):
            FT.read_header(cut)
        self.assertTrue(FT.is_fitq(write_fitq(self.root / "e.bin")))
        self.assertFalse(FT.is_fitq(cases["magic"]))

    def test_the_command_line_writes_the_table(self):
        f = write_fitq(self.root / "model.fitq")
        out = self.root / "t.json"
        r = subprocess.run([sys.executable, str(ROOT / "tools" / "qwen4" / "fitq_table.py"), "--fitq", str(f),
                            "--path", f"{FOLDER}/model.fitq", "--revision", REV, "--out", str(out)],
                           capture_output=True, text=True, timeout=60)
        self.assertEqual(r.returncode, 0, r.stderr)
        row = json.loads(out.read_text(encoding="utf-8"))["quants"][NAME]
        self.assertEqual((row["repo"], row["revision"]), (REPO, REV))
        self.assertRegex(row["header_sha256"], SHA256)


# ------------------------------------------------------------------------------------------------ the shipped data
class Shipped(unittest.TestCase):
    """tools/qwen4/fitq_table.json (from the real model.fitq's header) and the manifest's "fitq" section agree."""

    @classmethod
    def setUpClass(cls):
        cls.row = FT.load_table()["quants"][NAME]
        cls.man = S.load_manifest()
        cls.sec = cls.man["fitq"]
        cls.q = cls.sec["quants"][NAME]

    def test_the_manifest_pins_every_file(self):
        self.assertEqual((self.sec["repo"], self.sec["revision"]), (REPO, REV))
        self.assertEqual(self.q["key"], KEY)
        self.assertEqual(self.q["folder"], FOLDER)
        self.assertEqual(self.q["files"]["model.fitq"], [FITQ_SIZE, FITQ_SHA])
        for name, (size, sha) in self.q["files"].items():
            with self.subTest(file=name):
                self.assertIsInstance(size, int)
                self.assertGreater(size, 0)
                self.assertRegex(sha, SHA256)
        # what the engine reads beside model.fitq, and nothing it would run: no Python files from a model folder
        self.assertTrue({"tokenizer.json", "tokenizer_config.json", "chat_template.jinja", "config.json"}
                        <= set(self.q["files"]))
        self.assertFalse([n for n in self.q["files"] if n.endswith(".py")])
        self.assertEqual(sum(self.q["bytes"].values()), FITQ_SIZE)        # (the file's bytes by role, all of them)
        # the FITQ files are not in the unsloth revision's map: its tests and counts stay as they were
        self.assertFalse([p for p in self.man["files"] if "FITQ" in p])

    def test_the_table_row_and_the_manifest_agree(self):
        b, row = self.q["bytes"], self.row
        self.assertEqual((row["repo"], row["revision"]), (REPO, REV))
        self.assertEqual(row["main"], [[f"{FOLDER}/model.fitq", FITQ_SIZE]])
        self.assertEqual(row["engram_bytes"], b["table"])
        self.assertEqual(row["vision_bytes"], b["vision"])
        self.assertEqual(sum(e for e, _ in row["layers"]), b["routed_experts"])
        self.assertEqual(sum(o for _, o in row["layers"]), b["trunk_rest"])
        self.assertEqual(row["mtp"], [b["mtp_experts"], b["mtp_rest"]])
        self.assertEqual(row["output"], b["output"])
        self.assertEqual(row["token_embd"], [248320 * 2048 // 32 * 34, "Q8_0"])   # (int8 rows -> Q8_0 at load)
        self.assertEqual(len(row["layers"]), 40)
        # memory_gb / vram_gb / dense_gb as the GGUF quants' (GB = 1e9, rounded up to 0.1)
        up = lambda x: -(-x // 10 ** 8) / 10   # noqa: E731
        vram = row["main_bytes"] - row["token_embd"][0]
        self.assertEqual(self.q["memory_gb"], up(row["main_bytes"]))
        self.assertEqual(self.q["vram_gb"], up(vram))
        self.assertEqual(self.q["dense_gb"], up(vram - b["routed_experts"] - b["mtp_experts"]))
        self.assertAlmostEqual(self.q["expert_bits"], Q.qwen4_bits(NAME), delta=0.0006)
        self.assertAlmostEqual(Q.qwen4_bits(NAME), b["routed_experts"] * 8 / (40 * 256 * 3 * 2048 * 512), places=12)


# ------------------------------------------------------------------------------------------------ the fit planner
class Planner(unittest.TestCase):
    """The FITQ row in the fit planner on the cards the setup meets: 8/12/16 GB cards hold the trunk and part of the
    experts (the rest in RAM), 24 and 32 GB cards all of it, a 192 GB unified-memory PC one pool."""

    def test_cards(self):
        want = {8: "gpu+ram", 12: "gpu+ram", 16: "gpu+ram", 24: "gpu", 32: "gpu"}
        for vram, mode in want.items():
            with self.subTest(vram=vram):
                p = F.fit(F.make_hw([vram], 64), NAME, 32768)
                self.assertEqual(p["mode"], mode)
                self.assertTrue(p["runs"] and p["fits"])
                self.assertEqual(p["ram"]["engram"], FT.load_table()["quants"][NAME]["engram_bytes"])   # (host)
                self.assertEqual(p["ram"]["experts"] > 0, mode == "gpu+ram")
        p = F.fit(F.make_hw([192], 192, unified=True), NAME, 131072)
        self.assertEqual(p["mode"], "unified")
        # the largest context with every weight on one 32 GB card is above 256K (the cache in Q8_0 rows)
        self.assertGreaterEqual(F.fit(F.make_hw([32], 64), NAME)["max_context_gpu"], 262144)

    def test_the_vram_a_v100_holds(self):
        """One 32 GB card at 32K: the weights the GPU holds are the row's less the token embedding (on the host)."""
        row = FT.load_table()["quants"][NAME]
        g = F.fit(F.make_hw([32], 64), NAME, 32768)["gpus"][0]
        self.assertEqual(g["layers"], [0, 39])
        self.assertEqual(g["experts"], sum(e for e, _ in row["layers"]))
        self.assertAlmostEqual((row["main_bytes"] - row["token_embd"][0]) / 1e9, 18.64, delta=0.01)

    def test_never_suggested_and_a_file_of_ones_own(self):
        for vram in (8, 12, 16, 24, 32):
            self.assertNotEqual(F.suggest(F.make_hw([vram], 64))["quant"], NAME)
        with tempfile.TemporaryDirectory() as t:
            d = fitq_folder(Path(t), header(n_layer=40))
            m = F.load_model(str(d))                    # (a folder of the user's own: its header read)
            self.assertEqual(m["mtp_file"], F.load_table()["mtp_file"])   # (the drafter file it can take)
            self.assertEqual(len(m["facts"]["layers"]), 40)
            self.assertTrue(F.fit(F.make_hw([32], 64), str(d / "model.fitq"), 32768)["runs"])

    def test_the_cli_takes_the_name(self):
        r = subprocess.run([sys.executable, str(ROOT / "tools" / "qwen4moe_fit.py"), "--gpu", "24", "--ram", "64",
                            "--quant", NAME, "--context", "32768", "--json"], capture_output=True, text=True,
                           timeout=60)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertEqual(json.loads(r.stdout)["mode"], "gpu")


# ------------------------------------------------------------------------------------------------ the detector
class Detector(TempDir):
    def test_a_fitq_folder_is_a_qwen4_moe_model(self):
        d = fitq_folder(self.root)
        for where in (d, d / "model.fitq"):
            with self.subTest(where=where.name):
                det = QD.detect(where)
                self.assertEqual(det.kind, QD.QWEN4MOE, det.reason)
                self.assertEqual(det.family, "qwen4moe")
                self.assertTrue(det.has_mtp)
                self.assertTrue(det.complete)
                self.assertIn("FITQ", det.line())
        self.assertEqual([x.kind for x in QD.qwen4_models(self.root)], [QD.QWEN4MOE])   # (one level down)
        self.assertEqual(QD.scan(d)[0].path, str(d / "model.fitq"))

    def test_what_is_refused(self):
        dense = QD.detect(fitq_folder(self.root / "a", header(experts=0)) / "model.fitq")
        self.assertEqual(dense.kind, QD.DENSE)
        self.assertEqual(QD.detect(fitq_folder(self.root / "b", header(partial={"done": 3})) / "model.fitq").kind,
                         QD.INVALID)
        other = QD.detect(fitq_folder(self.root / "c", header(model_type="llama")) / "model.fitq")
        self.assertEqual(other.kind, QD.OTHER)
        two = fitq_folder(self.root / "d")
        write_fitq(two / "second.fitq")
        self.assertEqual(QD.detect(two / "model.fitq").kind, QD.INVALID)   # (the engine refuses two as ambiguous)
        no_tok = QD.detect(fitq_folder(self.root / "e", tokenizer=False) / "model.fitq")
        self.assertEqual(no_tok.kind, QD.QWEN4MOE)
        self.assertFalse(no_tok.complete)
        self.assertIn("tokenizer.json", no_tok.line())
        bad = self.root / "f" / "model.fitq"
        bad.parent.mkdir()
        bad.write_bytes(b"FITQ")
        self.assertEqual(QD.detect(bad).kind, QD.INVALID)


# ------------------------------------------------------------------------------------------------ names
class Names(unittest.TestCase):
    def test_every_name(self):
        for text in (NAME, KEY, f"qwen4-{KEY}", f"Qwen4-35B-A3B-{NAME}", f"{REPO}:{NAME}", f"{REPO}:4.0bpw",
                     f"hf.co/{REPO}:{NAME}"):
            with self.subTest(text=text):
                self.assertEqual(S.key_of(text), KEY)
        self.assertEqual(Q.resolve(f"qwen4-{KEY}"), ("qwen4moe", KEY))
        self.assertEqual(S.setup_id(KEY), f"qwen4-{KEY}")
        self.assertEqual(Q.config_stem("qwen4moe", KEY), f"maya-qwen4-{KEY}")
        self.assertEqual(Q.full_name("qwen4moe", KEY), f"Qwen4-35B-A3B-{NAME}")
        self.assertEqual(Q.shown("qwen4moe", KEY), f"Qwen4-35B-A3B · {NAME}")
        self.assertNotIn("Maya", Q.shown("qwen4moe", KEY))        # (no Maya tier name)
        self.assertEqual((Q.qwen4_by(KEY), S.maker_of(KEY)), ("peasantsmith", "peasantsmith"))
        self.assertEqual(tuple(Q.QWEN4_NAMES.values()), S.QUANT_NAMES)
        self.assertEqual(S.QUANT_NAMES[-1], NAME)
        self.assertTrue(S.is_fitq(KEY) and S.is_fitq(f"qwen4-{KEY}") and not S.is_fitq("ud-q4_k_xl"))
        self.assertEqual(Q.MODEL_DEFAULTS["qwen4moe"], ({"temperature": 1.0, "top_p": 0.95, "top_k": 20}, "high"))
        self.assertNotIn(NAME, Q.QWEN4_EXPERT_TYPES)               # (the GGUF bit tables stay GGUF only)


# ------------------------------------------------------------------------------------------------ live switch
class HeldBack(unittest.TestCase):
    """FITQ is live by default (FITQ_LIVE = True): every list offers it first and recommends it where it fits without
    setting MAYA_QWEN4_FITQ; MAYA_QWEN4_FITQ=1 keeps working when FITQ_LIVE is False, and setting up by name always
    works."""

    def offered(self, env: dict) -> list:
        code = ("import sys; sys.path[:0] = ['tools']; import maya_quants as Q, qwen4moe_setup as S, json; "
                "m = S.load_manifest(); "
                "print(json.dumps([list(S.OFFERED), [k for _f, k, _n, _i in Q.QWEN4_QUANTS], "
                "S.listed(m), S.suggested(m, [32], 64), S.suggested(m, [12], 32), S.suggested(m, [4], 16)]))")
        e = {k: v for k, v in os.environ.items() if k != "MAYA_QWEN4_FITQ"}
        r = subprocess.run([sys.executable, "-c", code], cwd=ROOT, env={**e, **env}, capture_output=True, text=True,
                           timeout=60)
        self.assertEqual(r.returncode, 0, r.stderr)
        return json.loads(r.stdout)

    def test_live_by_default_without_env_var(self):
        self.assertTrue(S.FITQ_LIVE)
        self.assertEqual(S.HELD, {})
        offered, catalog, listed, best32, best12, best_tiny = self.offered({})
        self.assertEqual(offered[0], NAME)                 # (owner, 8 Dec 2026: the first entry ...)
        self.assertEqual(listed[0], NAME)
        self.assertEqual(catalog[0], KEY)
        self.assertEqual(best32, NAME)                     # (... and the recommendation where it fits: 32 GB card)
        self.assertEqual(best12, NAME)                     # (... small 12 GB card with RAM offload included)
        self.assertNotEqual(best_tiny, NAME)               # (... falls back to GGUF where it cannot hold in memory)

    def test_env_var_still_works(self):
        offered, catalog, listed, best32, _best12, _best_tiny = self.offered({"MAYA_QWEN4_FITQ": "1"})
        self.assertEqual(offered[0], NAME)
        self.assertEqual(listed[0], NAME)
        self.assertEqual(catalog[0], KEY)
        self.assertEqual(best32, NAME)
        # If FITQ_LIVE were False on a branch, MAYA_QWEN4_FITQ=1 still un-holds it.
        src = (ROOT / "tools" / "qwen4moe_setup.py").read_text(encoding="utf-8")
        self.assertIn("FITQ_LIVE = True", src)
        held_src = src.replace("FITQ_LIVE = True", "FITQ_LIVE = False", 1)
        code = ("import sys; sys.path[:0] = ['tools']; ns = {'__file__': sys.argv[1], '__name__': 'q4s_tmp'}; "
                "exec(sys.stdin.read(), ns); import json; print(json.dumps([list(ns['OFFERED']), list(ns['HELD'])]))")
        base_env = {k: v for k, v in os.environ.items() if k != "MAYA_QWEN4_FITQ"}
        r_off = subprocess.run([sys.executable, "-c", code, str(ROOT / "tools" / "qwen4moe_setup.py")],
                               input=held_src, cwd=ROOT, env=base_env, capture_output=True, text=True, timeout=60)
        self.assertEqual(r_off.returncode, 0, r_off.stderr)
        off_list, off_held = json.loads(r_off.stdout)
        self.assertNotIn(NAME, off_list)
        self.assertIn(NAME, off_held)
        r_on = subprocess.run([sys.executable, "-c", code, str(ROOT / "tools" / "qwen4moe_setup.py")],
                              input=held_src, cwd=ROOT, env={**base_env, "MAYA_QWEN4_FITQ": "1"},
                              capture_output=True, text=True, timeout=60)
        self.assertEqual(r_on.returncode, 0, r_on.stderr)
        on_list, on_held = json.loads(r_on.stdout)
        self.assertEqual(on_list[0], NAME)
        self.assertEqual(on_held, [])

    def test_by_its_name_while_held(self):
        p = S.plan(S.load_manifest(), KEY, Path("/m/qwen4moe"), engine_flags=frozenset({S.MMPROJ_FLAG}))
        self.assertEqual(p["first"], Path(f"/m/qwen4moe/{FOLDER}/model.fitq"))


class Recommend(TempDir):
    """The one rule (tools/qwen4moe_setup.py recommend): FITQ, once offered, is pre-selected wherever the fit planner
    places it in this PC's memory and the disk holds its download; elsewhere it stays listed first and the GGUF that
    fits is pre-selected.  Every figure is the host's."""

    def setUp(self):
        super().setUp()
        self.man = S.load_manifest()
        self.live = mock.patch.object(S, "OFFERED", (NAME,) + tuple(n for n in S.OFFERED if n != NAME))
        self.live.start()
        self.addCleanup(self.live.stop)

    def rec(self, vrams, ram, **kw):
        return S.recommend(self.man, vrams, ram, **kw)

    def test_where_it_runs_it_is_recommended(self):
        for vrams, ram, kw in (([32.0], 64, {}), ([24.0], 64, {}), ([8.0], 64, {}), ([12.0], 32, {}),
                               ([16.0] * 3, 64, {}), ([], 64, {}),                       # (three cards; the CPU)
                               ([192.0], 192, {"unified": True, "ram_total_gb": 192})):
            with self.subTest(vrams=vrams, ram=ram):
                r = self.rec(vrams, ram, **kw)
                self.assertTrue(r["fitq_runs"], r["why"])
                self.assertEqual(r["quant"], NAME)
                self.assertEqual(S.suggested(self.man, vrams, ram, **kw), NAME)
        self.assertEqual(S.listed(self.man)[0], NAME)

    def test_where_it_cannot_load_the_gguf_that_fits_is_preselected(self):
        r = self.rec([4.0], 16)                         # (VRAM and RAM short: it would read from the drive)
        self.assertFalse(r["fitq_runs"])
        self.assertNotEqual(r["quant"], NAME)
        self.assertEqual(r["quant"], S.suggested_gguf(self.man, [4.0], 16))
        self.assertIn("do not hold it", r["why"])
        r = self.rec([], 16)                            # (no GPU, little RAM)
        self.assertFalse(r["fitq_runs"])
        r = self.rec([32.0], 64, disk_free_gb=20)       # (memory enough, the disk not)
        self.assertFalse(r["fitq_runs"])
        self.assertIn("free on the disk", r["why"])
        self.assertTrue(self.rec([32.0], 64, disk_free_gb=40)["fitq_runs"])

    def test_files_already_there_need_no_disk(self):
        man = {"fitq": {"repo": REPO, "revision": REV, "quants": {NAME: {"folder": FOLDER, "files": {}}}}}
        d = fitq_folder(self.root)
        for f in sorted(d.iterdir()):
            man["fitq"]["quants"][NAME]["files"][f.name] = [f.stat().st_size, "0" * 64]
        self.assertEqual(S.fitq_need_gb(man, NAME, self.root), 0.0)
        self.assertGreater(S.fitq_need_gb(man, NAME, self.root / "empty"), 0.0)

    def test_the_models_page_has_it_first(self):
        from serve import model_pull as MP
        q4 = {KEY: {"name": NAME, "download_gb": 30.2}, "ud-q4_k_xl": {"name": "UD-Q4_K_XL", "download_gb": 36.2}}
        quants = ((Q.QWEN4, "ud-q4_k_xl", "UD-Q4_K_XL", "qwen4-ud-q4_k_xl"), (Q.QWEN4, KEY, NAME, f"qwen4-{KEY}"))
        with mock.patch.object(MP, "_qwen4_downloads", return_value=q4), \
                mock.patch.object(MP.Q, "QWEN4_QUANTS", quants), \
                mock.patch.object(MP, "_offered", return_value=True):
            rows = MP.catalog(self.root, glm_sizes={}, cfg={"backend": "cuda"}, ccs=[70], other_sizes={},
                              fitq_runs=(True, ""))
            self.assertEqual((rows[0]["id"], rows[0]["top"], rows[0]["recommended"]), (f"qwen4-{KEY}", True, True))
            rows = MP.catalog(self.root, glm_sizes={}, cfg={"backend": "cuda"}, ccs=[70], other_sizes={},
                              fitq_runs=(False, f"{NAME}: this PC's VRAM and RAM do not hold it"))
            self.assertEqual(rows[0]["id"], f"qwen4-{KEY}")
            self.assertFalse(rows[0]["recommended"])
            self.assertIn("do not hold it", rows[0]["note"])
        js = (ROOT / "serve" / "web" / "models.js").read_text(encoding="utf-8")
        self.assertIn("C.models.filter((c) => c.top).map(row)", js)
        self.assertIn('pill--accent">Recommended', js)


class ModelPicker(unittest.TestCase):
    """The setup's first question (maya.choose_family): with the FITQ quant offered, Qwen4-35B-A3B is the FIRST row,
    marked recommended and pre-selected on a first setup where this PC runs it; where it does not, it stays first and
    the default is what it was; a model set up before stays the default."""

    def family(self, runs: bool, prev=None, live=True):
        import maya
        got = {}

        def pick(question, intro, opts, default, yes, *x):
            got["rows"], got["default"] = opts, default
            return default
        offered = (NAME,) + tuple(n for n in S.OFFERED if n != NAME) if live else tuple(n for n in S.OFFERED if n != NAME)
        with mock.patch.object(maya, "choose", pick), mock.patch.object(S, "OFFERED", offered), \
                mock.patch.object(maya, "qwen4_fitq_runs_here", return_value=runs):
            fam = maya.choose_family(SimpleNamespace(**{**dict(
                model=None, qwen4moe_quant=None, model_dir=None, gguf_dir=None, draft=None, backend="cuda",
                yes=True, hy4_quant=None, mm3_quant=None, ds4_quant=None, ling_quant=None, ik2_quant=None,
                qwen_quant=None)}), prev or {})
        return fam, got["rows"]

    def test_first_and_recommended(self):
        # Default S.OFFERED (no mock on OFFERED): Qwen4 is first and recommended when it runs here.
        import maya
        got = {}
        with mock.patch.object(maya, "choose", lambda q, i, opts, default, yes, *x: got.update(rows=opts) or default), \
                mock.patch.object(maya, "qwen4_fitq_runs_here", return_value=True):
            fam0 = maya.choose_family(SimpleNamespace(**dict(
                model=None, qwen4moe_quant=None, model_dir=None, gguf_dir=None, draft=None, backend="cuda",
                yes=True, hy4_quant=None, mm3_quant=None, ds4_quant=None, ling_quant=None, ik2_quant=None,
                qwen_quant=None)), {})
        self.assertEqual(fam0, "qwen4moe")
        self.assertEqual((got["rows"][0][0], got["rows"][0][1]), ("Qwen4-35B-A3B", "recommended"))
        fam, rows = self.family(True)
        self.assertEqual(fam, "qwen4moe")
        self.assertEqual((rows[0][0], rows[0][1]), ("Qwen4-35B-A3B", "recommended"))
        self.assertIn(f"recommended: Qwen4-35B-A3B · {NAME}", rows[0][2])
        fam, rows = self.family(False)                 # (this PC cannot hold it: first, not pre-selected)
        self.assertEqual(rows[0][0], "Qwen4-35B-A3B")
        self.assertIsNone(rows[0][1])
        self.assertNotEqual(fam, "qwen4moe")
        prev = {"exe": "/b/maya", "args": [], "installer": {"family": "glm"}}
        self.assertEqual(self.family(True, prev)[0], "glm")   # (set up before: its default stays)
        fam, rows = self.family(True, live=False)       # (held back: the list as before)
        self.assertNotEqual(rows[0][0], "Qwen4-35B-A3B")


# ------------------------------------------------------------------------------------------------ the setup
class Plan(TempDir):
    FLAGS = frozenset({S.PLE_FLAG, S.MTP_FLAG, S.MMPROJ_FLAG})

    def test_the_files(self):
        """model.fitq and the small files beside it in their own folder, from Maya's FITQ repo; the vision file from
        the same place as for every GGUF quant; no engram table (it is in model.fitq); the MTP file only where asked
        (q8: the GGUF quants' Q8_0 drafter, test_the_drafter_file)."""
        man = S.load_manifest()
        p = S.plan(man, KEY, self.root, table="Q8_0", mtp="builtin", engine_flags=self.FLAGS)
        roles = [(w.role, w.hub) for w in p["wants"]]
        self.assertEqual(roles[0], ("part", f"{FOLDER}/model.fitq"))
        self.assertEqual({h.rpartition("/")[2] for r, h in roles if r == "side"},
                         set(man["fitq"]["quants"][NAME]["files"]) - {"model.fitq"})
        self.assertEqual(roles[-1], ("mmproj", "mmproj-F16.gguf"))
        self.assertTrue(all(w.pin.repo == REPO and w.pin.revision == REV for w in p["wants"] if w.role != "mmproj"))
        self.assertEqual(p["wants"][-1].pin.repo, man["side"]["repo"])
        self.assertIsNone(p["table"])
        self.assertIsNone(p["mtp"])
        self.assertEqual(len(p["notes"]), 1)               # (the table asked for: said, not refused)
        self.assertEqual(S.main_gb(man, NAME), (FITQ_SIZE - man["fitq"]["quants"][NAME]["bytes"]["table"]) / 1e9)
        self.assertAlmostEqual(S.download_gb(man, NAME), sum(v[0] for v in man["fitq"]["quants"][NAME]["files"]
                                                             .values()) / 1e9)
        groups = S.groups(p, "x")
        self.assertEqual([g[2]["folder"] for g in groups], [FOLDER, ""])
        self.assertEqual(groups[0][2]["repo"], REPO)
        # Intel: text only, as for the GGUF quants
        p = S.plan(man, KEY, self.root, backend="intel", engine_flags=self.FLAGS)
        self.assertIsNone(p["mmproj"])

    def test_the_drafter_file(self):
        """FITQ_MTP_FILE (on: the engine takes --mtp beside a .fitq file): mtp q8 (asked for) downloads and pins the
        GGUF quants' Q8_0 drafter from Maya's repo; drafting off or Intel: none; mtp builtin (the default): none."""
        self.assertTrue(S.FITQ_MTP_FILE)
        man = S.load_manifest()
        p = S.plan(man, KEY, self.root, mtp="q8", engine_flags=self.FLAGS)
        self.assertEqual(p["mtp"].hub, S.mtp_path(S.pinned(man), man))
        self.assertEqual((p["mtp"].pin.repo, p["mtp"].pin.revision), (man["mtp_drafter"]["repo"],
                                                                       man["mtp_drafter"]["revision"]))
        self.assertIn(p["mtp"], p["wants"])
        for kw in ({"drafting": "off"}, {"backend": "intel"}):
            self.assertIsNone(S.plan(man, KEY, self.root, mtp="q8", engine_flags=self.FLAGS, **kw)["mtp"])
        with mock.patch.object(S, "FITQ_MTP_FILE", False):
            self.assertIsNone(S.plan(man, KEY, self.root, mtp="q8", engine_flags=self.FLAGS)["mtp"])
        self.assertIsNone(S.plan(man, KEY, self.root, mtp=S.fitq_default_mtp(), engine_flags=self.FLAGS)["mtp"])

    def test_the_drafter_by_default_and_when_asked(self):
        """fitq_mtp (owner, 9 Dec 2026): the Q8_0 drafter file where the whole model fits in VRAM (or unified memory)
        with it; the layer inside model.fitq otherwise (any expert outside VRAM, on any card count, or no GPU info);
        explicit q8 or builtin honoured (small cards included, unless q8 would push part of the model to the drive)."""
        self.assertEqual(S.fitq_default_mtp(), "builtin")
        # 1) Whole model fits in VRAM (or unified memory) with the file -> Q8_0 drafter file
        for vrams, ram, ctx, kw in (([80.0], 64, 131072, {}), ([32.0], 64, 131072, {}), ([24.0], 64, 131072, {}),
                                    ([16.0, 16.0], 64, 131072, {}),
                                    ([160.0], 192, 131072, {"unified": True, "ram_total_gb": 192})):
            with self.subTest(fits_with_file=vrams):
                got, why = S.fitq_mtp(NAME, vrams, ram, ctx, **kw)
                self.assertEqual(got, "q8", why)
                self.assertIn("the whole model fits", why)
                got_b, why_b = S.fitq_mtp(NAME, vrams, ram, ctx, asked="builtin", **kw)
                self.assertEqual(got_b, "builtin", why_b)
                self.assertIn("as asked", why_b)
        # 2) Whole model fits ONLY without the file -> built-in block with outside-VRAM count
        for vrams, ctx in (([22.0], 131072), ([21.0], 32768), ([12.0, 12.0], 131072)):
            with self.subTest(only_without_file=vrams, ctx=ctx):
                hw = F.make_hw(vrams, 64)
                inside = F.fit(hw, NAME, ctx, mtp="main")
                filed = F.fit(hw, NAME, ctx, mtp="file")
                self.assertEqual(inside["mode"], "gpu")
                self.assertEqual(filed["mode"], "gpu+ram")
                got, why = S.fitq_mtp(NAME, vrams, 64, ctx)
                self.assertEqual(got, "builtin", why)
                self.assertIn("would stay outside VRAM", why)
                got_q, why_q = S.fitq_mtp(NAME, vrams, 64, ctx, asked="q8")
                self.assertEqual(got_q, "q8", why_q)
                self.assertIn("instead of", why_q)
        # 3) Small cards (1 or 2 cards) -> built-in block with outside-VRAM count; explicit q8 -> file
        for vrams in ([16.0], [12.0], [8.0], [8.0, 8.0]):
            with self.subTest(small=vrams):
                got, why = S.fitq_mtp(NAME, vrams, 64, 131072)
                self.assertEqual(got, "builtin", why)
                self.assertIn("would stay outside VRAM", why)
                self.assertEqual(S.fitq_mtp(NAME, vrams, 64, 131072, asked="q8")[0], "q8")
        # 4) No GPU info -> built-in block
        for vrams in ([], [0.0], None):
            with self.subTest(no_gpu=vrams):
                got, why = S.fitq_mtp(NAME, vrams, 64, 131072)
                self.assertEqual(got, "builtin", why)
                self.assertIn("no GPU memory information", why)
        # Planner counts the file (+0.9 GB on the GPU); FITQ_MTP_FILE off -> always built-in
        hw = F.make_hw([20.0], 64)
        self.assertGreater(F.fit(hw, NAME, 32768, mtp="file")["gpus"][0]["mtp"],
                           F.fit(hw, NAME, 32768, mtp="main")["gpus"][0]["mtp"] + 5 * 10 ** 8)
        with mock.patch.object(S, "FITQ_MTP_FILE", False):
            self.assertEqual(S.fitq_mtp(NAME, [32.0], 64)[0], "builtin")
            self.assertEqual(S.fitq_mtp(NAME, [32.0], 64, asked="q8")[0], "builtin")

    def test_the_drafter_asked_for_on_a_small_card(self):
        """Asked for on an 8 GB card: the drafter file (its experts go through the same tiers as the trunk's), unless
        it would leave part of the model on the drive where the layer inside the file does not."""
        got, why = S.fitq_mtp(NAME, [8.0], 64, 32768, asked="q8")
        self.assertEqual(got, "q8", why)
        self.assertIn("as asked", why)
        plans = {"main": {"fits": True, "mode": "gpu+ram", "mode_name": "hybrid"},
                 "file": {"fits": False, "mode": "drive", "mode_name": "drive"}}
        with mock.patch.object(F, "fit", lambda hw, name, ctx, kv=None, mtp="main": plans[mtp]):
            got, why = S.fitq_mtp(NAME, [8.0], 16, 32768, asked="q8")
        self.assertEqual(got, "builtin")
        self.assertIn("drive", why)

    def test_the_engine_arguments(self):
        man = S.load_manifest()
        p = S.plan(man, KEY, self.root, engine_flags=self.FLAGS)
        args = S.engine_args(p["first"], 131072, "q8", [0], "auto", self.root / "cal.json",
                             mmproj=p["mmproj"].local, backend="cuda")
        self.assertEqual(args[args.index("--model") + 1], str(self.root / FOLDER / "model.fitq"))
        self.assertNotIn(S.PLE_FLAG, args)
        self.assertNotIn(S.MTP_FLAG, args)
        self.assertIn(S.MMPROJ_FLAG, args)
        cfg = {"args": args}
        self.assertEqual(S.model_files(cfg)[0], self.root / FOLDER / "model.fitq")
        self.assertIn("the FITQ file", " ".join(S.load_line(cfg)))

    def test_a_folder_is_found_by_its_size(self):
        """An install of the pinned file is found as FITQ-4.0bpw; another FITQ model in a folder is a model of the
        user's own (its own size), never taken for the pinned one."""
        man = {"fitq": {"repo": REPO, "revision": REV, "quants": {NAME: {
            "folder": FOLDER, "files": {"model.fitq": [0, "0" * 64]}}}}}
        f = fitq_folder(self.root) / "model.fitq"
        man["fitq"]["quants"][NAME]["files"]["model.fitq"] = [f.stat().st_size, "0" * 64]
        self.assertEqual(S.find_quant(man, self.root), NAME)
        man["fitq"]["quants"][NAME]["files"]["model.fitq"] = [f.stat().st_size + 1, "0" * 64]
        self.assertIsNone(S.find_quant(man, self.root))
        self.assertEqual(S.own_model(self.root / FOLDER), f)

    def test_the_tokenizer_comes_from_tokenizer_json(self):
        """The tokenizer pack is written from the tokenizer.json beside model.fitq (the engine's own source)."""
        f = fitq_folder(self.root) / "model.fitq"
        got = {}

        class Tok:
            chat_template, pre, n_vocab = "{{ x }}", "qwen4", 3

            @classmethod
            def from_hf_dir(cls, path):
                got["dir"] = Path(path)
                return cls()

            @classmethod
            def from_gguf(cls, path):              # pragma: no cover - must not be used
                raise AssertionError("a FITQ model has no GGUF tokenizer")
        fake = SimpleNamespace(Qwen4Tokenizer=Tok, write_pack_dir=lambda tok, d: (
            d.mkdir(parents=True, exist_ok=True), (d / "vocab.json").write_text("{}"),
            (d / "tokenizer.json").write_text("{}")))
        with mock.patch.dict(sys.modules, {"serve.qwen4_tokenizer": fake}):
            tdir, line = S.tokenizer(f, self.root / "out", f.parent / "chat_template.jinja")
        self.assertEqual(got["dir"], f.parent)
        self.assertTrue((tdir / "chat_template.jinja").is_file())
        sig = json.loads((self.root / "out" / S.SOURCES).read_text(encoding="utf-8"))
        self.assertIn("tokenizer_json", sig)


# ------------------------------------------------------------------------------------------------ maya.py, whole
class FakeInstall(TempDir):
    """set_up_qwen4moe for FITQ-4.0bpw, by its name, from the PC check to the config, on a tiny model.fitq (the
    manifest pins the stand-in files' own sizes and sha256): nothing downloaded, nothing built."""

    def setUp(self):
        super().setUp()
        import maya
        self.maya = maya
        self.models = self.root / "models"
        d = self.models / "Qwen4-35B-A3B"
        folder = fitq_folder(d, header(n_layer=40))
        (d / "mmproj-F16.gguf").write_bytes(b"GGUF" + b"\0" * 60)
        pins = lambda f: [f.stat().st_size, hashlib.sha256(f.read_bytes()).hexdigest()]   # noqa: E731
        real = S.load_manifest()
        files = {f.name: pins(f) for f in sorted(folder.iterdir())}
        drafter = d / "MTP" / "mtp-Qwen4-35B-A3B-20261207-Q8_0.gguf"
        drafter.parent.mkdir(parents=True, exist_ok=True)
        drafter.write_bytes(b"GGUF" + b"\1" * 60)
        self.man = {"repo": real["repo"], "revision": real["revision"], "license": "Apache-2.0",
                    "files": {"mmproj-F16.gguf": pins(d / "mmproj-F16.gguf")},
                    "mtp_drafter": {"repo": "peasantsmith/Qwen4-35B-A3B-Maya-GGUF", "revision": "2" * 40,
                                    "folder": "MTP", "files": {drafter.name: pins(drafter)}},
                    "fitq": {"repo": REPO, "revision": REV, "quants": {NAME: {
                        "folder": FOLDER, "files": files, "bytes": {"table": 0}}}}}
        self.d, self.first = d, folder / "model.fitq"

    def run_setup(self, a, flags=frozenset({S.MMPROJ_FLAG, S.PLE_FLAG, S.MTP_FLAG}), pc=None, prev=None):
        maya = self.maya
        repo = self.root / "repo"
        repo.mkdir(exist_ok=True)
        exe = repo / "build" / "maya-qwen4moe"

        def build_step(a_, pc_, llama, target="maya"):
            exe.parent.mkdir(parents=True, exist_ok=True)
            exe.write_text('#!/bin/sh\nif [ "$1" = "--backends" ]; then echo "cpu cuda"; exit 0; fi\nexit 2\n')
            exe.chmod(0o755)
            return {"lib_dirs": []}

        def tokenizer(a_, d, first):
            self.tok_first = first
            t = d / "maya-qwen4moe" / "tokenizer"
            t.mkdir(parents=True, exist_ok=True)
            (t / "vocab.json").write_text("{}", encoding="utf-8")
            return t
        pc = pc or {"backend": "cuda", "gpus": [{"index": 0, "vram_gb": 32.0}], "archs": [70]}
        with mock.patch.object(maya, "ROOT", repo), mock.patch.object(maya, "QWEN4_EXE", exe), \
                mock.patch.object(maya, "check_pc", return_value=pc), \
                mock.patch.object(maya, "mem_gb", return_value=(64.0, 60.0)), \
                mock.patch.object(maya, "tools_step", return_value=Path("/llama")), \
                mock.patch.object(maya, "build_step", build_step), \
                mock.patch.object(maya, "qwen4_engine_flags", return_value=flags), \
                mock.patch.object(S, "load_manifest", return_value=self.man), \
                mock.patch.object(maya, "qwen4_tokenizer_step", tokenizer), \
                mock.patch.object(maya, "write_run_script", lambda p, port: p.with_name("run-" + p.stem + ".sh")), \
                mock.patch.object(maya, "offer_download", mock.Mock(side_effect=AssertionError("download"))), \
                mock.patch.object(maya, "rotational", return_value=False), \
                mock.patch.object(maya, "fetch_ablate_direction", lambda key, models: None):
            return said(maya.set_up_qwen4moe, a, prev or {})

    def args(self, **kw):
        base = dict(model=None, qwen4moe_quant=KEY, qwen4moe_engram=None, qwen4moe_mtp=None, qwen4moe_vision=None,
                    model_dir=None, models_dir=str(self.models), gguf_dir=None, backend="cuda", yes=True,
                    check=False, port=None, host=None, api_key=None, env=[], no_vision=False, context=None,
                    gpus=None, gpu=None, repack=False, rebuild=False, parallel=None, drafting=None, force_fit=False,
                    download_model=False, vram_reserve_mib=None)
        base.update(kw)
        return SimpleNamespace(**base)

    def test_the_whole_setup_by_name(self):
        got, out = self.run_setup(self.args())         # (default 32 GB card: whole model fits in VRAM with the file)
        self.assertIsInstance(got, Path, out)
        self.assertEqual(got.name, f"maya-qwen4-{KEY}.json")
        cfg = json.loads(got.read_text(encoding="utf-8"))
        ar = cfg["args"]
        drafter = str(self.d / "MTP" / "mtp-Qwen4-35B-A3B-20261207-Q8_0.gguf")
        self.assertEqual(ar[ar.index("--model") + 1], str(self.first))
        self.assertNotIn("--ple", ar)
        self.assertEqual(ar[ar.index("--mtp") + 1], drafter)
        self.assertEqual(ar[ar.index("--mmproj") + 1], str(self.d / "mmproj-F16.gguf"))
        self.assertEqual(ar[ar.index("--drafting") + 1], "auto")
        self.assertEqual(self.tok_first, self.first)
        inst = cfg["installer"]
        self.assertEqual((inst["quant"], inst["qwen4moe_quant"], inst["mtp"], inst["engram"]),
                         (NAME, KEY, "q8", None))
        self.assertNotIn("mtp_explicit", inst)
        self.assertEqual((cfg["sampling"], cfg["reasoning_effort"]), ({"temperature": 1.0, "top_p": 0.95,
                                                                       "top_k": 20}, "high"))
        self.assertIn("FITQ quant", out)
        self.assertIn("drafter: the Q8_0 MTP file: the whole model fits in VRAM with it", out)
        self.assertIn("pictures: ON - mmproj-F16.gguf", out)

    def test_table_and_mtp_options_do_not_apply(self):
        got, out = self.run_setup(self.args(qwen4moe_engram="Q8_0", qwen4moe_mtp="q8"))
        self.assertIsInstance(got, Path, out)
        self.assertIn("does not apply", out)
        ar = json.loads(got.read_text(encoding="utf-8"))["args"]
        self.assertNotIn("--ple", ar)
        self.assertIn("--mtp", ar)                     # (q8 asked: the drafter file)

    def test_the_drafter_rule_and_explicit_choices(self):
        """FITQ drafter rule end-to-end: Q8_0 file where the whole model fits in VRAM with it (1 or 2 cards),
        built-in block where it fits only without the file, on small cards, or with no GPU info; explicit choices
        kept on re-setup; a config from an earlier default (no mtp_explicit) follows the rule on re-setup."""
        self.assertTrue(S.FITQ_MTP_FILE)
        drafter = str(self.d / "MTP" / "mtp-Qwen4-35B-A3B-20261207-Q8_0.gguf")
        # Big card (32 GB): file by default, explicit builtin honoured and kept on re-setup
        got, out = self.run_setup(self.args())
        cfg_big = json.loads(got.read_text(encoding="utf-8"))
        self.assertEqual(cfg_big["args"][cfg_big["args"].index("--mtp") + 1], drafter)
        self.assertIn("the whole model fits in VRAM with it", out)
        self.assertNotIn("mtp_explicit", cfg_big["installer"])
        got, out = self.run_setup(self.args(qwen4moe_mtp="builtin"), prev=cfg_big)
        cfg_bi = json.loads(got.read_text(encoding="utf-8"))
        self.assertNotIn("--mtp", cfg_bi["args"])
        self.assertEqual((cfg_bi["installer"]["mtp"], cfg_bi["installer"].get("mtp_explicit")), ("builtin", True))
        self.assertIn("drafter: the MTP layer inside model.fitq, as asked", out)
        got, out = self.run_setup(self.args(), prev=cfg_bi)       # (explicit builtin kept on big card)
        self.assertNotIn("--mtp", json.loads(got.read_text(encoding="utf-8"))["args"])
        # Morning's default config (builtin, no mtp_explicit) re-run with no choice -> follows the rule
        morning = dict(cfg_bi, installer={k: v for k, v in cfg_bi["installer"].items() if k != "mtp_explicit"})
        got, out = self.run_setup(self.args(), prev=morning)
        re_big = json.loads(got.read_text(encoding="utf-8"))
        self.assertEqual(re_big["args"][re_big["args"].index("--mtp") + 1], drafter)
        self.assertNotIn("mtp_explicit", re_big["installer"])
        small = {"backend": "cuda", "gpus": [{"index": 0, "vram_gb": 8.0}], "archs": [70]}
        got, out = self.run_setup(self.args(), pc=small, prev=morning)
        self.assertNotIn("--mtp", json.loads(got.read_text(encoding="utf-8"))["args"])
        # Card where model fits only without the file (22 GB at default 128K): built-in
        border = {"backend": "cuda", "gpus": [{"index": 0, "vram_gb": 22.0}], "archs": [70]}
        got, out = self.run_setup(self.args(), pc=border)
        self.assertNotIn("--mtp", json.loads(got.read_text(encoding="utf-8"))["args"])
        self.assertIn("would stay outside VRAM", out)
        # Two cards: 2x16 GB fits with file -> file; 2x12 GB fits only without -> built-in; 2x8 GB -> built-in
        two_big = {"backend": "cuda", "gpus": [{"index": 0, "vram_gb": 16.0}, {"index": 1, "vram_gb": 16.0}],
                   "archs": [70, 70]}
        two_mid = {"backend": "cuda", "gpus": [{"index": 0, "vram_gb": 12.0}, {"index": 1, "vram_gb": 12.0}],
                   "archs": [70, 70]}
        two_small = {"backend": "cuda", "gpus": [{"index": 0, "vram_gb": 8.0}, {"index": 1, "vram_gb": 8.0}],
                     "archs": [70, 70]}
        got, out = self.run_setup(self.args(), pc=two_big)
        self.assertEqual(json.loads(got.read_text(encoding="utf-8"))["args"][
            json.loads(got.read_text(encoding="utf-8"))["args"].index("--mtp") + 1], drafter)
        for pc_ in (two_mid, two_small):
            got, out = self.run_setup(self.args(), pc=pc_)
            self.assertNotIn("--mtp", json.loads(got.read_text(encoding="utf-8"))["args"])
            self.assertIn("would stay outside VRAM", out)
        # No GPU info: built-in
        no_gpu = {"backend": "cpu", "gpus": [], "archs": []}
        got, out = self.run_setup(self.args(), pc=no_gpu)
        self.assertNotIn("--mtp", json.loads(got.read_text(encoding="utf-8"))["args"])
        self.assertIn("no GPU memory information", out)
        # FITQ_MTP_FILE off: always built-in even on big card or when asked
        with mock.patch.object(S, "FITQ_MTP_FILE", False):
            got, out = self.run_setup(self.args())
            self.assertNotIn("--mtp", json.loads(got.read_text(encoding="utf-8"))["args"])
            got, out = self.run_setup(self.args(qwen4moe_mtp="q8"))
            self.assertNotIn("--mtp", json.loads(got.read_text(encoding="utf-8"))["args"])

    def test_the_q8_drafter_file_asked_for_on_a_small_card(self):
        """--qwen4moe-mtp q8 on an 8 GB card: the drafter file, downloaded, pinned and kept on re-setup."""
        small = {"backend": "cuda", "gpus": [{"index": 0, "vram_gb": 8.0}], "archs": [70]}
        drafter = str(self.d / "MTP" / "mtp-Qwen4-35B-A3B-20261207-Q8_0.gguf")
        got, out = self.run_setup(self.args(qwen4moe_mtp="q8"), pc=small)
        self.assertIsInstance(got, Path, out)
        cfg = json.loads(got.read_text(encoding="utf-8"))
        ar = cfg["args"]
        self.assertEqual(ar[ar.index("--mtp") + 1], drafter)
        self.assertEqual((cfg["installer"]["mtp"], cfg["installer"].get("mtp_explicit")), ("q8", True))
        self.assertIn("drafter: the Q8_0 MTP file, as asked", out)
        got, out = self.run_setup(self.args(), pc=small, prev=cfg)        # (explicit q8 kept on small card)
        again = json.loads(got.read_text(encoding="utf-8"))
        self.assertEqual(again["args"][again["args"].index("--mtp") + 1], drafter)
        got, out = self.run_setup(self.args(), pc=small)                  # (default on small card: built-in)
        self.assertNotIn("--mtp", json.loads(got.read_text(encoding="utf-8"))["args"])
        self.assertIn("would stay outside VRAM", out)

    def test_a_start_does_not_add_the_drafter_file_to_a_fitq_config(self):
        """qwen4_mtp_migrate (the pre-v1.2.6 GGUF configs' upgrade at a start) leaves a FITQ config that the rule
        gave the built-in block as it is: no offer, no download, no --mtp."""
        small = {"backend": "cuda", "gpus": [{"index": 0, "vram_gb": 8.0}], "archs": [70]}
        got, out = self.run_setup(self.args(), pc=small)
        cfg = json.loads(got.read_text(encoding="utf-8"))
        self.assertNotIn("--mtp", cfg["args"])
        self.assertNotIn("mtp_explicit", cfg["installer"])
        with mock.patch.object(S, "load_manifest", return_value=self.man), \
                mock.patch.object(self.maya, "qwen4_engine_flags", return_value=frozenset({S.MTP_FLAG})), \
                mock.patch.object(self.maya, "offer_download", mock.Mock(side_effect=AssertionError("download"))):
            for unattended in (False, True):
                kept, said_ = said(self.maya.qwen4_mtp_migrate, got, cfg, self.args(), unattended)
                self.assertNotIn("--mtp", kept["args"], said_)
                self.assertEqual(kept["installer"]["mtp"], "builtin")
        got, out = self.run_setup(self.args(drafting="off"))
        self.assertNotIn("--mtp", json.loads(got.read_text(encoding="utf-8"))["args"])

    def test_a_fitq_folder_of_ones_own(self):
        """--model-dir with a FITQ model that is not the pinned one: a model of the user's own, read in place."""
        own = fitq_folder(self.root / "own", header(n_layer=40, experts=8))
        with open(own / "model.fitq", "ab") as f:     # (another size than the pinned file's)
            f.write(b"\0" * 64)
        got, out = self.run_setup(self.args(qwen4moe_quant=None, model_dir=str(own)))
        self.assertIsInstance(got, Path, out)
        self.assertEqual(got.name, "maya-qwen4.json")
        ar = json.loads(got.read_text(encoding="utf-8"))["args"]
        self.assertEqual(ar[ar.index("--model") + 1], str((own / "model.fitq").resolve()))
        self.assertNotIn("--mtp", ar)
        self.assertEqual(self.maya.qwen4_hidden(own / "model.fitq"), 2048)


class Docs(unittest.TestCase):
    """The README's Qwen4 row names the FITQ quant first, with no speeds; docs/qwen4moe/FITQ.md says how it is
    recommended and names no PC of ours."""

    def test_readme_and_docs(self):
        readme = (ROOT / "README.md").read_text(encoding="utf-8")
        if not S.FITQ_LIVE:                            # (the README's row goes in with the switch, the release commit)
            self.assertNotIn("qwen4-fitq-4.0bpw", readme)
        else:
            row = next(line for line in readme.splitlines() if "qwen4-fitq-4.0bpw" in line)
            self.assertLess(readme.index("qwen4-fitq-4.0bpw"), readme.index("qwen4-ud-q4_k_xl"))
            self.assertIn(REPO, row)
            self.assertNotIn("tok/s", row)
        doc = (ROOT / "docs" / "qwen4moe" / "FITQ.md").read_text(encoding="utf-8")
        for want in ("recommended", "qwen4-fitq-4.0bpw", "--repeatable", "MAYA_Q4_GPU_FITQ_FAST"):
            self.assertIn(want, doc)
        for never in ("V100 32", "8065S", "B580", "tok/s", "RTX 30", "MAYA_Q4_GPU_SCALE"):
            self.assertNotIn(never, doc)


# ------------------------------------------------------------------------------------------------ the server
class TrainedContext(TempDir):
    """serve/server.py start_trained_context: a Qwen4 config's trained context, read from the file it serves - before
    this the server never read it for Qwen4 (GGUF or FITQ) and the slider's top was the fallback.  For a GGUF config
    nothing else changes: the slider's range differs only in its top (and the trained figure it shows)."""

    def svc_for(self, model: Path):
        from serve import server as SV
        cfg = {"exe": "/b/maya-qwen4moe", "installer": {"family": "qwen4moe"},
               "args": ["--serve", "--model", str(model), "--max-context", "131072"]}
        svc = SimpleNamespace(trained_context=None)
        t = SV.start_trained_context(svc, cfg)
        t.join(timeout=30)
        return SV, svc

    def test_gguf_and_fitq(self):
        from test_setup_qwen4moe import write_gguf
        gguf = write_gguf(self.root / "g" / "Qwen4-35B-A3B-UD-IQ1_S-00001-of-00002.gguf",
                          [("general.architecture", "qwen4exp"), ("qwen4exp.context_length", 1048576),
                           ("split.no", 0), ("split.count", 2)], ["blk.0.hc_attn_norm.weight"])
        SV, svc = self.svc_for(gguf)
        self.assertEqual(svc.trained_context, 1048576)
        before = SV.models.context_range(None, 131072, "qwen4moe")
        after = SV.models.context_range(svc.trained_context, 131072, "qwen4moe")
        self.assertEqual({k for k in before if before[k] != after[k]}, {"max", "trained"})
        self.assertEqual(after["max"], 1048576)
        _, svc = self.svc_for(fitq_folder(self.root / "f") / "model.fitq")
        self.assertEqual(svc.trained_context, 1048576)
        from serve import server as SV2
        self.assertIsNone(SV2.start_trained_context(SimpleNamespace(), {"args": ["--serve"]}))


# ------------------------------------------------------------------------------------------------ the Models page
class Page(TempDir):
    def test_trained_context_and_drafting(self):
        sys.path.insert(0, str(ROOT))
        from serve import models as M
        f = fitq_folder(self.root) / "model.fitq"
        cfg = {"exe": "/x/maya-qwen4moe", "installer": {"family": "qwen4moe", "qwen4moe_quant": KEY},
               "args": ["--serve", "--model", str(f), "--drafting", "auto"]}
        self.assertEqual(M.trained_context_of(cfg), 1048576)
        self.assertTrue(M.qwen4moe_has_mtp(cfg))
        self.assertEqual(M.qwen4moe_files(cfg)[0], f)

    def test_the_catalog_row_once_live(self):
        from serve import model_pull as MP
        note = MP._note("qwen4moe", KEY, "cuda")
        self.assertIn("FITQ", note)
        self.assertIn("3.89 bits", note)


if __name__ == "__main__":
    unittest.main()
