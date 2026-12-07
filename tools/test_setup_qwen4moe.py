# Project Maya - qwen4moe
"""tools/test_setup_qwen4moe.py - Qwen4-35B-A3B in the setup (maya.py's "qwen4moe" family, tools/qwen4moe_setup.py),
on a fake install: no network, no GPU, no engine build.

  - every one of the 22 quants the setup offers (of unsloth's 23) resolves to its files (its folder of the repo, part 1
    first, its engram table in its last part) through every name Maya takes for it, and to its config name - and BF16,
    which is not offered (NOT_OFFERED), is still known by name and still loads when it is the user's own file;
  - the quant a PC is suggested (plan D7), the disk space a download needs, what is downloaded where;
  - the options: another engram table (--ple), the Q8_0 MTP file (--mtp), the vision file (--mmproj), each written only
    where the built engine takes its flag; Intel: text only, no drafting;
  - the config (its name, arguments, start command, reserve flag, a setup again keeping the user's choices), the
    calibration reset, the bench's chat format, the two-GPU mode said "not yet";
  - --drafting auto's trial requests: serve/server.py's qwen4_draft_ids in the model's own tokenizer and template,
    written once in the data folder and given to the engine at the start (MAYA_Q4_DRAFT_IDS) for auto alone;
  - the routing: a folder holding a Qwen4 MoE GGUF goes to qwen4moe, a Qwen3.8 one routes as before, a dense Qwen4 is
    refused with the detector's line (tools/qwen4moe_detect.py, used as it is);
  - needmorevramog's EXL3 quant (the manifest's "exl3"): offered beside the GGUFs and never suggested, its names, its
    folder found and checked, its files and where they go, the config's arguments (--model <folder>, no --ple or
    --mtp), its fit from the manifest's figures, its tokenizer, a whole setup on a stand-in folder.

    python -m unittest discover -s tools -p "test_setup_qwen4moe.py" -v
"""
from __future__ import annotations

import contextlib
import hashlib
import io
import json
import os
import shlex
import struct
import subprocess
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
import qwen4moe_detect as QD  # noqa: E402
import qwen4moe_setup as Q4S  # noqa: E402
from serve import mixed_gpus as MG  # noqa: E402

REPO = "unsloth/Qwen4-35B-A3B-GGUF"
REV = "85a51187d937d87d799be9a10fa30732ee31432c"
# the repo at REV: each quant's parts (bytes), its last part its engram table; the engram/, MTP/ and vision files
PARTS = {
    "UD-IQ1_S": (9752076384, 11520258240), "UD-IQ1_M": (10825818208, 11520258240),
    "UD-IQ2_XXS": (11876524128, 11520258240), "UD-IQ2_XS": (12954108000, 11520258240),
    "UD-IQ2_S": (14020075616, 11520258240), "UD-IQ2_M": (15092736096, 11520258240),
    "UD-Q2_K_XL": (16161538144, 11520258240), "UD-IQ3_XXS": (17214963808, 11520258240),
    "UD-IQ3_S": (18288935008, 11520258240), "UD-Q3_K_XL": (19360743520, 11520258240),
    "UD-IQ4_XS": (20516282464, 11520258240), "UD-IQ4_NL": (21581766752, 11520258240),
    "UD-Q4_K_S": (22655508576, 11520258240), "UD-Q4_K_M": (23664328800, 11520258240),
    "UD-Q4_K_XL": (24719106144, 11520258240), "UD-Q5_K_S": (25898205792, 15360344256),
    "UD-Q5_K_M": (27017822816, 15360344256), "UD-Q5_K_XL": (27838636640, 15360344256),
    "UD-Q6_K": (29186981984, 21760487616), "UD-Q6_K_XL": (30450999392, 21760487616),
    "Q8_0": (38232743776, 21760487616), "UD-Q8_K_XL": (40530169952, 21760487616),
    "BF16": (36113704416, 35736365888, 40960917696),
}
ENGRAM = {"BF16": 40960917696, "IQ4_NL": 11520258240, "Q5_1": 15360344256, "Q8_0": 21760487616}
EXTRA = {"MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf": 2006805984, "mmproj-BF16.gguf": 902822144,
         "mmproj-F16.gguf": 899283200, "mmproj-F32.gguf": 1786304768}
ALL_FLAGS = frozenset({Q4S.PLE_FLAG, Q4S.MTP_FLAG, Q4S.MMPROJ_FLAG})
# the engine once it reads pictures in --serve (Q4S.SERVE_VISION): the vision file is then downloaded and --mmproj
# written into the config.  Today it takes --mmproj with --encode-image only, so these tests turn the capability on.
PICTURES = mock.patch.object(Q4S, "SERVE_VISION", True)


def fake_sha(path: str) -> str:
    return hashlib.sha256(("fake " + path).encode()).hexdigest()


def fake_engine(path: Path, backends: str = "cpu cuda") -> Path:
    """A stand-in for the built maya-qwen4moe: `--backends` prints what the build carries (the engine's own line,
    src/qwen4moe/q4_main.cpp), anything else exits 2 as a run without a model does."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('#!/bin/sh\nif [ "$1" = "--backends" ]; then echo "' + backends + '"; exit 0; fi\nexit 2\n',
                    encoding="utf-8")
    path.chmod(0o755)
    return path


def part_names(name: str) -> list:
    n = len(PARTS[name])
    return [f"{name}/Qwen4-35B-A3B-{name}-{i:05d}-of-{n:05d}.gguf" for i in range(1, n + 1)]


def real_manifest() -> dict:
    """The download manifest of the repo at REV, as tools/qwen4/download.json pins it (the sizes real, the sha256
    made up): "files" by their path in the repo."""
    files = {}
    for name, sizes in PARTS.items():
        for path, size in zip(part_names(name), sizes):
            files[path] = [size, fake_sha(path)]
    for t, size in ENGRAM.items():
        path = f"engram/Qwen4-35B-A3B-engram-{t}.gguf_file"
        files[path] = [size, fake_sha(path)]
    for path, size in EXTRA.items():
        files[path] = [size, fake_sha(path)]
    return {"repo": REPO, "revision": REV, "license": "Apache-2.0", "files": files}


# ---------------------------------------------------------------------------------------------------- tiny GGUFs
def _s(text: str) -> bytes:
    raw = text.encode("utf-8")
    return struct.pack("<Q", len(raw)) + raw


def write_gguf(path: Path, kvs: list, tensors: list) -> Path:
    """A GGUF v3 header (u32, string and bool values; one-dimensional F32 tensor infos) and no tensor data: what the
    detector reads."""
    out = bytearray(b"GGUF") + struct.pack("<Iqq", 3, len(tensors), len(kvs))
    for key, value in kvs:
        out += _s(key)
        if isinstance(value, bool):
            out += struct.pack("<I?", 7, value)
        elif isinstance(value, str):
            out += struct.pack("<I", 8) + _s(value)
        else:
            out += struct.pack("<II", 4, int(value))
    for name in tensors:
        out += _s(name) + struct.pack("<IqIQ", 1, 4, 0, 0)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(bytes(out))
    return path


def model_gguf(path: Path, pre: str = "qwen4", blocks: int = 41, nextn: int = 1, experts: int = 256,
               split: tuple | None = None) -> Path:
    """A qwen4exp model's first file: Qwen4-35B-A3B's layout by default (40 trunk layers + the MTP one, 256 experts,
    pre "qwen4"); split = (part count, tensor count) for part 1 of a split model."""
    kvs = [("general.architecture", "qwen4exp"), ("general.name", "Qwen4-35B-A3B"),
           ("qwen4exp.block_count", blocks), ("qwen4exp.nextn_predict_layers", nextn)]
    if experts is not None:
        kvs.append(("qwen4exp.expert_count", experts))
    kvs.append(("tokenizer.ggml.pre", pre))
    if split:
        kvs += [("split.no", 0), ("split.count", split[0]), ("split.tensors.count", split[1])]
    tensors = ["blk.0.hc_attn_norm.weight"] + (["blk.0.ffn_gate_inp.weight"] if experts else [])
    return write_gguf(path, kvs, tensors)


def table_gguf(path: Path, no: int, count: int) -> Path:
    """The last part of a split quant: its engram table alone."""
    return write_gguf(path, [("split.no", no), ("split.count", count), ("split.tensors.count", 3)],
                      ["per_layer_token_embd.weight"])


def args(**kw) -> SimpleNamespace:
    base = dict(model=None, qwen4moe_quant=None, qwen4moe_engram=None, qwen4moe_mtp=None, qwen4moe_vision=None,
                qwen_quant=None, hy4_quant=None, mm3_quant=None, ds4_quant=None, ling_quant=None, ik2_quant=None,
                model_dir=None, models_dir=None, gguf_dir=None, draft=None, backend="cuda", yes=True, check=False,
                port=None, host=None, api_key=None, env=[], no_vision=False, context=None, gpus=None, gpu=None,
                nvcc=None, host_compiler=None, repack=False, rebuild=False, parallel=None, drafting=None,
                force_fit=False, download_model=False, vram_reserve_mib=None)
    base.update(kw)
    return SimpleNamespace(**base)


def said(fn, *a, **k):
    """(fn's result or the SystemExit, what it printed)."""
    out = io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
        try:
            got = fn(*a, **k)
        except SystemExit as e:
            got = e
    return got, out.getvalue()


class TempDir(unittest.TestCase):
    def setUp(self):
        self._td = tempfile.TemporaryDirectory()
        self.root = Path(self._td.name)
        self.addCleanup(self._td.cleanup)


# ---------------------------------------------------------------------------------------------------- names
class Names(TempDir):
    @PICTURES
    def test_every_quant_resolves_to_its_files(self):
        man = real_manifest()
        self.assertTrue(Q4S.published(man))
        self.assertEqual(Q4S.listed(man), list(Q4S.OFFERED))
        self.assertEqual(len(Q4S.OFFERED), 22)
        for name in Q4S.OFFERED:
            key = name.lower()
            with self.subTest(quant=name):
                a = args(model=f"qwen4-{key}")
                self.assertIsNone(maya.model_option(a))
                self.assertEqual((a.model, a.qwen4moe_quant), (maya.QWEN4, key))
                self.assertEqual(maya.choose_family(a, {}), "qwen4moe")
                self.assertEqual(Q4S.setup_id(key), f"qwen4-{key}")
                self.assertEqual(Q4S.config_stem(key), f"maya-qwen4-{key}")
                p = Q4S.plan(man, key, self.root, engine_flags=ALL_FLAGS)
                parts = [w for w in p["wants"] if w.role == "part"]
                self.assertEqual([w.hub for w in parts], part_names(name))
                self.assertEqual(p["first"], self.root / part_names(name)[0])
                self.assertEqual(p["bundled"], Q4S.BUNDLED_TABLE[name])
                self.assertEqual(parts[-1].pin.size, ENGRAM[Q4S.BUNDLED_TABLE[name]])   # (its last part: the table)
                self.assertEqual(p["mmproj"].hub, "mmproj-F16.gguf")             # (plan D9: F16 by default)
                self.assertIsNone(p["mtp"])                                      # (plan D8: the built-in block)
                self.assertAlmostEqual(Q4S.main_gb(man, name), sum(PARTS[name][:-1]) / 1e9)
                self.assertEqual(Q4S.need_bytes(p), sum(PARTS[name]) + EXTRA["mmproj-F16.gguf"])
                self.assertEqual({w.pin.repo for w in p["wants"]}, {REPO})
                self.assertEqual({w.pin.revision for w in p["wants"]}, {REV})

    def test_the_names_maya_takes(self):
        for text in ("qwen4-ud-q4_k_xl", "Qwen4-35B-A3B-UD-Q4_K_XL", "unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_XL",
                     "hf.co/unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_XL", "qwen4moe-ud-q4_k_xl"):
            a = args(model=text)
            self.assertIsNone(maya.model_option(a), text)
            self.assertEqual((a.model, a.qwen4moe_quant), (maya.QWEN4, "ud-q4_k_xl"), text)
        a = args(model="qwen4")                                 # (the model alone: its files then asked)
        self.assertIsNone(maya.model_option(a))
        self.assertEqual((a.model, a.qwen4moe_quant), (maya.QWEN4, None))
        a = args(qwen4moe_quant="UD-Q4_K_XL")                   # (unsloth's own spelling)
        self.assertIsNone(maya.model_option(a))
        self.assertEqual(a.qwen4moe_quant, "ud-q4_k_xl")
        self.assertEqual(maya.choose_family(a, {}), "qwen4moe")
        self.assertIn("not one of Qwen4-35B-A3B's quants", maya.model_option(args(qwen4moe_quant="UD-Q9")))
        self.assertIn("--qwen4moe-quant says",
                      maya.model_option(args(model="qwen4-bf16", qwen4moe_quant="UD-Q4_K_XL")))
        self.assertIn("qwen4 = Qwen4-35B-A3B", maya.model_option(args(model="no-such-model")))
        self.assertEqual(Q4S.config_stem(None), "maya-qwen4")   # (a GGUF of the user's own)
        self.assertEqual(Q4S.shown("ud-q4_k_xl", 36.2), "Qwen4-35B-A3B · UD-Q4_K_XL (36 GB)")

    def test_bf16_is_not_offered_but_is_still_known_and_loads(self):
        """The owner's decision of 4 Dec 2026: BF16 is not offered - pin one place (Q4S.NOT_OFFERED, with the reason),
        out of listed() (the picker's rows, the download's offers), ids() and the setup's help - but a BF16 GGUF of a
        user's own is still the repo's BF16 quant: its folder is found, its plan is the same, its config the same."""
        man = real_manifest()
        self.assertEqual(list(Q4S.NOT_OFFERED), ["BF16"])
        self.assertIn("4 Dec 2026", Q4S.NOT_OFFERED["BF16"])              # (the reason, beside the name)
        self.assertIn("BF16", Q4S.QUANT_NAMES)                            # (known: a name still parses)
        self.assertNotIn("BF16", Q4S.OFFERED)
        self.assertNotIn("BF16", Q4S.listed(man))
        self.assertNotIn("qwen4-bf16", Q4S.ids())
        self.assertEqual(Q4S.key_of("BF16"), "bf16")                      # (--qwen4moe-quant BF16: still taken)
        self.assertEqual(Q4S.name_of("bf16"), "BF16")
        p = Q4S.plan(man, "bf16", self.root, engine_flags=ALL_FLAGS)      # (its files, when a user asks by name)
        self.assertEqual([w.hub for w in p["wants"] if w.role == "part"], part_names("BF16"))
        own = self.root / "mine"                                          # (a BF16 folder of the user's own)
        own.mkdir()
        (own / Path(part_names("BF16")[0]).name).write_bytes(b"x")
        self.assertEqual(Q4S.find_quant(man, own), "BF16")                # (found: not "an unknown GGUF")
        self.assertEqual(maya.model_option(args(model="qwen4-bf16")),
                         None)                                        # (its --model id still resolves)
        self.assertEqual(Q4S.config_stem("bf16"), "maya-qwen4-bf16")

    def test_the_family_everywhere(self):
        self.assertNotIn("qwen4moe", maya.FAMILIES)             # (as Ling-3.2-air: its picker row once published)
        self.assertEqual(maya.setup_title({"installer": {"family": "qwen4moe"}}), "Qwen4-35B-A3B")
        self.assertIn("maya-qwen4moe", maya.ENGINE_TARGETS)
        self.assertIn("maya-qwen4moe", maya.ENGINE_PROCESSES)
        self.assertEqual(maya.exe_for_target("maya-qwen4moe").name,
                         "maya-qwen4moe.exe" if maya.WIN else "maya-qwen4moe")
        self.assertEqual(maya.ABLATE_DIRECTIONS["qwen4moe"],     # (its refusal direction: Maya's own repo)
                         ("Qwen4-35B-A3B", "peasantsmith/Qwen4-35B-A3B-Maya-GGUF"))
        cfg = {"exe": str(maya.exe_for_target("maya-qwen4moe")), "installer": {"family": "qwen4moe"}}
        self.assertEqual(maya.config_family(cfg), "qwen4moe")
        self.assertEqual(maya.bench_exe(cfg), maya.exe_for_target("maya-qwen4moe"))
        self.assertIn("qwen4moe", maya.PARALLEL_FAMILIES)      # (--parallel: a sequence each, PROTOCOL 3.4)
        self.assertTrue(maya.parallel_ok(args(parallel=2), "qwen4moe"))

    def test_the_setups_picker(self):
        """Qwen4-35B-A3B's row, just after Qwen-3.8-Flash-Next's, once its download list is published or where it was
        set up before (as Ling-3.2-air's); the picker's rows and keys line up."""
        rows = []

        def pick(question, intro, opts, default, yes, *x):
            rows[:] = opts
            names = [r[0] for r in opts]
            return names.index("Qwen4-35B-A3B") if "Qwen4-35B-A3B" in names else default

        def family(man, prev):
            with mock.patch.object(maya, "choose", pick), mock.patch.object(maya.S, "gpus", return_value=[]), \
                    mock.patch.object(Q4S, "load_manifest", return_value=man):
                return maya.choose_family(args(yes=True), prev)
        family({}, {})                                                # (no download list yet: not offered)
        self.assertNotIn("Qwen4-35B-A3B", [r[0] for r in rows])
        before = [r[0] for r in rows]
        prev = {"exe": "/b/maya-qwen4moe", "args": ["--model", "/m/q.gguf"], "installer": {"family": "qwen4moe"}}
        for man, p in ((real_manifest(), {}), ({}, prev)):
            self.assertEqual(family(man, p), "qwen4moe")
            names = [r[0] for r in rows]
            at = names.index("Qwen-3.8-Flash-Next") + 1
            self.assertEqual(names[at], "Qwen4-35B-A3B")
            self.assertEqual(names[:at] + names[at + 1:], before)     # (every other row where it was)
            about = rows[at][2]
            self.assertIn("NVIDIA from V100 on, AMD", about)          # (the GPU backends are in the build now)
            self.assertIn("computes on the CPU, slower", about)       # (a PC with no such GPU still runs it)
            self.assertIn("UD-IQ1_S 21 GB to UD-Q8_K_XL 62 GB" if man else "--model-dir", about)
        with mock.patch.object(maya, "choose", lambda q, i, o, d, y, *x: d), \
                mock.patch.object(maya.S, "gpus", return_value=[]), mock.patch.object(Q4S, "load_manifest", return_value={}):
            self.assertEqual(maya.choose_family(args(yes=True), prev), "qwen4moe")   # (set up before: the default)


# ---------------------------------------------------------------------------------------------------- plan D7
class Suggestion(unittest.TestCase):
    man = real_manifest()

    def test_the_owners_starting_points(self):
        # (the fit planner settles it, at the Q8_0 cache the owner made the default on 4 Dec 2026; with F16 - the
        #  option - the same figures as plan D7 give: one V100 -> UD-Q4_K_XL, two or three -> UD-Q8_K_XL)
        s = lambda vrams, ram, kv="q8", **kw: Q4S.suggested(self.man, vrams, ram, kv=kv, **kw)   # noqa: E731
        self.assertEqual(s([32.0], 64), "UD-Q5_K_XL")               # one V100 32 GB: a size up on the smaller cache
        self.assertEqual(s([32.0], 64, kv="f16"), "UD-Q4_K_XL")     # D7's starting point with the F16 cache
        # (two and three V100s: the GPU backend of the engine build runs one device, so the fit counts one card -
        #  engine_cards - and the same quant as one card is suggested; a second card does not make a bigger one
        #  resident, it takes the experts that do not fit the card in RAM, which the picker says)
        self.assertEqual(s([32.0, 32.0], 128), "UD-Q5_K_XL")
        self.assertEqual(s([32.0] * 3, 192), "UD-Q5_K_XL")          # (BF16: by name only)
        self.assertEqual(s([32.0, 32.0], 128, kv="f16"), "UD-Q4_K_XL")
        self.assertEqual(s([180.0], 12, unified=True, ram_total_gb=192), "UD-Q8_K_XL")   # 192 GB of unified memory
        self.assertEqual(s([12.0], 64), "UD-Q4_K_XL")               # Arc B580 12 GB + 64 GB RAM: experts in RAM
        self.assertEqual(s([24.0], 64), "UD-Q4_K_XL")               # (a 24 GB card: part of the experts in RAM)
        self.assertEqual(s([8.0], 16), "UD-IQ1_S")                  # (a small PC: nothing fits, the drive)
        self.assertEqual(s([4.0], 4), "UD-IQ1_S")                   # (nothing holds one: the smallest)
        self.assertIsNone(Q4S.suggested({}, [32.0], 64))            # (no manifest: nothing to suggest)

    def test_the_apu_budget_is_one_copy(self):
        # (owner, 4 Dec 2026: an integrated-memory PC's budget is min(the GPU's share, the RAM less max(8 GiB, 8%)))
        self.assertEqual(Q4S.apu_margin_gb(192), 0.08 * 192)
        self.assertEqual(Q4S.apu_margin_gb(64), 8.0)
        self.assertAlmostEqual(Q4S.apu_budget_gb(180, 192), 192 - 0.08 * 192, places=6)   # (the RAM side: 176.64)
        self.assertAlmostEqual(Q4S.apu_budget_gb(180, 192), min(180.0, 192 - 0.08 * 192), places=6)
        self.assertAlmostEqual(Q4S.apu_budget_gb(96, 96), 96 - 8.0, places=6)             # (max(8, 7.68) = 8)

    def test_the_setups_question(self):
        rows = []

        def pick(question, intro, opts, default, yes, *x):
            rows.extend(opts)
            return default
        with mock.patch.object(maya, "choose", pick):
            key = maya.qwen4_choose_quant(args(), {}, self.man, [32.0], 64, 32768)
        self.assertEqual(key, "ud-q5_k_xl")                       # (the Q8_0 cache: one size up)
        self.assertEqual(len(rows), 22)
        self.assertEqual([r[0] for r in rows if r[1] == "suggested"], ["Qwen4-35B-A3B · UD-Q5_K_XL"])
        prev = {"installer": {"family": "qwen4moe", "qwen4moe_quant": "ud-q2_k_xl"}, "exe": "maya-qwen4moe"}
        with mock.patch.object(maya, "choose", lambda q, i, o, d, y, *x: d):   # (the one set up before: the default)
            self.assertEqual(maya.qwen4_choose_quant(args(), prev, self.man, [32.0], 64, 32768), "ud-q2_k_xl")
        got, out = said(maya.qwen4_choose_quant, args(), {}, {}, [32.0], 64, 32768)
        self.assertIsInstance(got, SystemExit)                     # (no manifest yet: no download offered)
        self.assertIn("download list", out)
        self.assertIn("--model-dir", out)

    def test_the_picker_says_where_each_quant_runs(self):
        # (review: the picker shows, for each quant, whether it runs on the GPU, GPU + RAM or the CPU)
        def rows_for(vrams, ram, apu=False, total=None):
            rows = []
            with mock.patch.object(maya, "choose", lambda q, i, o, d, y, *x: rows.extend(o) or d):
                maya.qwen4_choose_quant(args(), {}, self.man, vrams, ram, 32768, apu, total)
            return {r[0].rpartition(" · ")[2]: r[2] for r in rows}

        one = rows_for([32.0], 64)                                 # one V100 32 GB, 64 GB of RAM
        self.assertIn("runs on the GPU at 32K", one["UD-IQ1_S"])
        self.assertIn("runs on the GPU at 32K", one["UD-Q4_K_XL"])  # (its main file fits the card)
        self.assertIn("runs on the GPU at 32K", one["UD-Q6_K_XL"])
        self.assertIn("runs on the GPU + RAM at 32K", one["UD-Q8_K_XL"])   # (the experts VRAM leaves over, in RAM)
        two = rows_for([32.0, 32.0], 128)                          # two V100s: the fit counts one card (engine_cards)
        self.assertIn("runs on the GPU at 32K", two["UD-Q6_K_XL"])
        self.assertIn("runs on the GPU + RAM at 32K", two["UD-Q8_K_XL"])   # (40.5 GB: the experts over the card in RAM)
        apu = rows_for([118.0], 128, apu=True, total=128.0)        # an APU with 128 GB: one pool
        self.assertIn("runs in unified memory at 32K", apu["UD-Q8_K_XL"])
        cpu = rows_for([], 64)                                     # no GPU at all: the CPU computes it
        self.assertIn("runs on the CPU at 32K", cpu["UD-IQ1_S"])
        self.assertIn("runs from the drive, slower at 32K", cpu["UD-Q8_K_XL"])   # (neither memory holds it)
        self.assertEqual(Q4S.where_text("drive"), "from the drive, slower")
        self.assertEqual(Q4S.where_text("gpu+ram", False), "on the CPU")          # (no GPU: the fit's mode says nothing)

    def test_the_fit_counts_vram_and_ram(self):
        # (a quant fits when VRAM + usable RAM hold it; beyond VRAM the experts go to RAM, beyond both to the drive)
        v = lambda q, vrams, ram, **kw: Q4S.fit_verdict(q, vrams, ram, 131072, **kw)   # noqa: E731
        one = v("UD-Q4_K_XL", [32.0], 64, ram_total_gb=64)
        self.assertEqual(one["mode"], "gpu")                       # (24.7 GB of main file on a 32 GB card)
        self.assertGreater(one["cache_gb"], 0)
        hybrid = v("UD-Q8_K_XL", [32.0], 64, ram_total_gb=64)
        self.assertEqual(hybrid["mode"], "gpu+ram")                # (40.5 GB: 32 on the card, the rest in RAM)
        self.assertTrue(hybrid["runs"])
        self.assertTrue(hybrid["fits"])                            # (VRAM and RAM together hold it: no drive)
        big = v("BF16", [32.0], 64, ram_total_gb=64)
        self.assertEqual(big["mode"], "drive")                     # (113 GB: the rest is read from the drive)
        self.assertGreater(big["ssd_gb"], 0)
        self.assertTrue(big["runs"])                               # (never refused as too big)
        # (#1559: two cards are one card for the fit: the GPU backend plans one device, so a 40.5 GB quant is not
        #  resident on two 32 GB cards either - its experts over one card's room go to RAM)
        both = v("UD-Q8_K_XL", [32.0, 32.0], 128, ram_total_gb=128)
        self.assertEqual(both["mode"], "gpu+ram")
        self.assertEqual(Q4S.engine_cards([16.0, 16.0]), [16.0])
        apu = v("UD-Q8_K_XL", [118.0], 128, unified=True, ram_total_gb=128)
        self.assertEqual(apu["mode"], "unified")                   # (an APU: one pool of 128 GB, one copy)
        cpu = v("UD-Q4_K_XL", [], 64, ram_total_gb=64)
        self.assertEqual(cpu["mode"], "cpu")                       # (no GPU: the CPU, from RAM)
        self.assertIn("no usable GPU", cpu["speed"])
        arc = v("UD-Q4_K_XL", [12.0], 64, ram_total_gb=64)         # (an Arc B580 12 GB: 12 + the RAM)
        self.assertEqual(arc["mode"], "gpu+ram")
        self.assertEqual(Q4S.where_text(arc["mode"]), "on the GPU + RAM")


# ---------------------------------------------------------------------------------------------------- the backends
class TwoCardsSixteen(TempDir):
    """#1559: a PC of two 16 GB cards (Linux, an RTX 4070 Ti SUPER 16 GB + a Tesla V100 16 GB, 64 GB of RAM), UD-Q5_K_S
    at a 64K context on the Q8 cache.  The GPU backend of the engine build plans and computes on one device
    (src/qwen4moe/q4_dev_backend.cpp), so the fit counts 16 GB of card, not 32: Q5_K_S is not resident there - 121 of
    its 256 experts a layer stay on the card and the rest go to RAM - and the setup's line says what the engine maps
    (the main file and its engram table, 41.3 GB) beside the one card.  Before the fix the planner's two-card layer
    split read as "resident"; the engine then put everything on one card and died out of memory at its start."""

    man = real_manifest()

    def test_the_fit_counts_one_card_not_the_sum(self):
        v = Q4S.fit_verdict("UD-Q5_K_S", [16.0, 16.0], 64.0, 65536, "q8", ram_total_gb=64.0)
        self.assertEqual(v["mode"], "gpu+ram")
        self.assertEqual(Q4S.engine_cards([16.0, 16.0]), [16.0])
        plan = v["plan"]
        self.assertEqual([g["index"] for g in plan["gpus"]], [0])          # (the one card the engine computes on)
        self.assertLessEqual(plan["gpus"][0]["used"], 16 * 2 ** 30)         # (never above the card's 16 GiB)
        self.assertGreater(plan["gpus"][0]["experts"], 0)                   # (what the card holds, on it)
        self.assertLess(plan["gpus"][0]["experts_per_layer"], 256)
        self.assertGreater(plan["ram"]["experts"], 0)                       # (the rest of the experts, in RAM)
        # (the engine's log maps the main file and its engram table: 38.41 GiB, not the main file's 25.9 GB)
        self.assertAlmostEqual(Q4S.main_gb(self.man, "UD-Q5_K_S"), 25.9, places=1)
        self.assertAlmostEqual(Q4S.download_gb(self.man, "UD-Q5_K_S"), 41.3, places=1)

    def test_a_quant_that_fits_the_card_stays_resident(self):
        # (the fix takes nothing away where the engine really is resident: UD-IQ1_S is 9.1 GB of main file)
        v = Q4S.fit_verdict("UD-IQ1_S", [16.0, 16.0], 64.0, 65536, "q8", ram_total_gb=64.0)
        self.assertEqual(v["mode"], "gpu")
        self.assertEqual(len(v["plan"]["gpus"]), 1)

    def test_the_config_names_the_pcs_own_gpus(self):
        two = {"backend": "cuda", "gpus": [{"index": 1, "vram_gb": 16.0}, {"index": 2, "vram_gb": 16.0}]}
        self.assertEqual(Q4S.engine_args(Path("/m/a.gguf"), 65536, "q8", [1, 2], "auto", Path("/c.txt"),
                                         backend="cuda"),                   # (the ids, not 0,1 of a count)
                         ["--serve", "--model", "/m/a.gguf", "--max-context", "65536", "--kv", "q8",
                          "--backend", "cuda", "--gpus", "1,2", "--drafting", "auto", "--cal-file", "/c.txt"])
        self.assertEqual(Q4S.engine_args(Path("/m/a.gguf"), 65536, "q8", 2, "auto", Path("/c.txt"), backend="cuda")[9:11],
                         ["--gpus", "0,1"])                                     # (a count still means 0..N-1)


# ---------------------------------------------------------------------------------------------------- the backends
class Backends(TempDir):
    """Which backend a build carries (src/qwen4moe/q4_main.cpp --backends) and the engine's --backend it gives the
    setup for each PC's backend - and the CPU where the build has none for it (a quant computes on the CPU too)."""

    @unittest.skipIf(maya.WIN, "a stand-in engine is a shell script (POSIX only)")
    def test_the_built_engines_own_answer(self):
        exe = fake_engine(self.root / "b" / "maya-qwen4moe", "cpu cuda")
        self.assertEqual(Q4S.built_backends(exe), ("cpu", "cuda"))
        self.assertEqual(Q4S.engine_backends(exe), ("cpu", "cuda"))
        self.assertEqual(Q4S.built_backends(fake_engine(self.root / "h" / "e", "cpu hip")), ("cpu", "hip"))
        self.assertEqual(Q4S.built_backends(fake_engine(self.root / "c" / "e", "cpu")), ("cpu",))
        self.assertIsNone(Q4S.built_backends(self.root / "nothing-here"))         # (not built yet)
        plain = self.root / "p" / "e"
        plain.parent.mkdir(parents=True)
        plain.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")                 # (no answer: a build from before)
        plain.chmod(0o755)
        self.assertIsNone(Q4S.built_backends(plain))
        self.assertEqual(Q4S.engine_backends(plain), Q4S.ENGINE_BACKENDS)
        self.assertEqual(Q4S.built_backends(fake_engine(self.root / "j" / "e", "cpu nonsense")), ("cpu",))

    @unittest.skipIf(maya.WIN, "a stand-in engine is a shell script (POSIX only)")
    def test_the_backend_of_each_pc(self):
        exe = fake_engine(self.root / "b" / "maya-qwen4moe", "cpu cuda")
        self.assertEqual([Q4S.engine_backend(b, exe) for b in ("cuda", "hip", "intel", None)],
                         ["cuda", "cpu", "cpu", "cpu"])
        hip = fake_engine(self.root / "h" / "maya-qwen4moe", "cpu hip")
        self.assertEqual([Q4S.engine_backend(b, hip) for b in ("cuda", "hip", "intel")], ["cpu", "hip", "cpu"])
        sycl = fake_engine(self.root / "s" / "maya-qwen4moe", "cpu sycl")
        self.assertEqual(Q4S.engine_backend("intel", sycl), "sycl")       # (once --backend sycl is in the program)
        self.assertEqual(Q4S.engine_backend("cuda", sycl), "cpu")
        nothing = self.root / "none"
        self.assertEqual(Q4S.engine_backend("cuda", nothing), "cuda")     # (not built yet: ENGINE_BACKENDS)
        self.assertEqual(Q4S.engine_backend("intel", nothing), "sycl")    # (its SYCL backend is one of them now)

    def test_why_the_cpu(self):
        self.assertIn("SYCL", Q4S.cpu_note("intel"))
        self.assertIn("no CUDA backend", Q4S.cpu_note("cuda"))
        self.assertIn("no HIP backend", Q4S.cpu_note("hip"))
        self.assertIn("no GPU", Q4S.cpu_note("cpu"))
        self.assertIn("no GPU", Q4S.cpu_note(None))

    def test_a_pc_with_no_usable_gpu_is_a_cpu_pc(self):
        # (check_pc for Qwen4: a PC with no NVIDIA card, or none V100-or-newer, is not refused - the CPU computes it)
        said_out = []
        a = args()
        with mock.patch.object(maya.S, "gpus", return_value=[]), \
                mock.patch.object(maya, "warn", said_out.append):
            pc = maya.check_pc(a, "qwen4moe")
        self.assertEqual((pc["backend"], pc["gpus"]), ("cpu", []))
        self.assertTrue(any("computes on this PC's CPU" in w for w in said_out), said_out)
        with mock.patch.object(maya.S, "gpus", return_value=[{"index": 0, "arch": "61", "vram_gb": 12.0,
                                                              "name": "GeForce GTX 1080 Ti"}]), \
                mock.patch.object(maya, "warn", said_out.append):
            pc = maya.check_pc(a, "qwen4moe")
        self.assertEqual(pc["backend"], "cpu")
        self.assertTrue(any("older than compute capability 7.0" in w for w in said_out), said_out)
        # (every other family is refused there, as before)
        with mock.patch.object(maya.S, "gpus", return_value=[]):
            got, out = said(maya.check_pc, args(), "qwen")
        self.assertIsInstance(got, SystemExit)
        self.assertIn("no NVIDIA GPU found", out)


# ---------------------------------------------------------------------------------------------------- options
class OwnerDecisions4Dec(TempDir):
    """The owner's decisions of 4 Dec 2026 for the setup: a quant is never refused as too big (drive mode, slower),
    int8/Q8_0 the default cache with F16 the option, the context menu to 1M with the memory each needs, and an
    integrated-memory PC's budget."""

    man = real_manifest()

    def test_a_quant_is_never_refused_as_too_big(self):
        # (1) what the memory does not hold runs from the drive - named "drive", worded as slower, never blocked
        for vrams, ram in (([4.0], 8), ([8.0], 16), ([32.0], 16)):
            v = Q4S.fit_verdict("UD-Q8_K_XL", vrams, ram, 131072)
            self.assertEqual(v["mode"], "drive", (vrams, ram))
            self.assertEqual(v["mode_name"], "drive")
            self.assertIn("slower", v["speed"])
            self.assertIn("read from the drive", v["speed"])
            self.assertGreater(v["ssd_gb"], 0)
            self.assertTrue(v["runs"])
            self.assertFalse(v["fits"])                     # (not in VRAM + RAM: the drive)
            self.assertNotIn("too big", v["line"].lower())
            self.assertNotIn("does not fit", v["line"].lower())
        # and what fits is named resident, hybrid or unified memory, with a speed note
        for vrams, ram, mode, name, word in (([32.0], 64, "gpu", "resident", "fastest"),
                                             ([12.0], 64, "gpu+ram", "hybrid", "RAM"),
                                             ([180.0], 192, "unified", "unified memory", "one pool")):
            v = Q4S.fit_verdict("UD-Q4_K_XL", vrams, ram, 131072,
                                unified=mode == "unified", ram_total_gb=192 if mode == "unified" else None)
            self.assertEqual((v["mode"], v["mode_name"]), (mode, name), vrams)
            self.assertIn(word, v["speed"])

    def test_int8_is_the_default_cache_and_f16_the_option(self):
        # (2) int8 / Q8_0 rows by default (owner, 4 Dec 2026); F16 stays
        self.assertEqual(Q4S.DEFAULT_KV, "q8")
        self.assertEqual((Q4S.kv_of(None), Q4S.kv_of("int8"), Q4S.kv_of("q8_0"), Q4S.kv_of("f16"),
                          Q4S.kv_of(None, "f16")), ("q8", "q8", "q8", "f16", "f16"))
        with self.assertRaises(Q4S.Refused):
            Q4S.kv_of("q4_0")
        a = Q4S.engine_args(Path("/m/a.gguf"), 131072, "int8", 1, "auto", Path("/c.txt"))
        self.assertEqual(a[a.index("--kv") + 1], "q8")
        a = Q4S.engine_args(Path("/m/a.gguf"), 131072, "f16", 1, "auto", Path("/c.txt"))
        self.assertEqual(a[a.index("--kv") + 1], "f16")
        # the cache a token: 10 attention layers x 2 KV heads x 256 x 2 B x the format, plus the indexer's keys and
        # the MTP layer's cache (GPU_DESIGN 2.5) - the menu's figures
        self.assertEqual(Q4S.cache_bytes(8192, "f16") // 8192 >= 21120, True)
        self.assertLess(Q4S.cache_bytes(262144, "q8"), Q4S.cache_bytes(262144, "f16") / 1.7)

    def test_the_context_menu_runs_to_1m_with_the_memory_each_needs(self):
        # (2) 8K, 32K, 64K, 128K (default), 256K, 512K and 1M, each with its cache's memory
        self.assertEqual(Q4S.CONTEXTS, (8192, 32768, 65536, 131072, 262144, 524288, 1048576))
        self.assertEqual(Q4S.DEFAULT_CONTEXT, 131072)
        notes = Q4S.context_notes([32.0], 64, "UD-Q4_K_XL")
        self.assertEqual(sorted(notes), list(Q4S.CONTEXTS))
        for n in Q4S.CONTEXTS:
            self.assertRegex(notes[n], r"^\d+\.\d\d GB cache, (resident|hybrid|unified memory|drive)$")
        self.assertLess(float(notes[8192].split()[0]), float(notes[1048576].split()[0]))
        # (the setup's menu shows them beside each size)
        seen = []

        def pick(q, intro, opts, default, yes, *x):
            seen.extend(opts)
            return default
        with mock.patch.object(maya, "choose", pick):
            ctx = maya.choose_context(args(), None, Q4S.CONTEXTS, Q4S.DEFAULT_CONTEXT, notes=notes)
        self.assertEqual(ctx, Q4S.DEFAULT_CONTEXT)
        self.assertEqual([o[0].split(" tokens")[0] for o in seen], ["8K", "32K", "64K", "128K", "256K", "512K", "1M"])
        self.assertIn("GB cache", seen[3][0])
        self.assertEqual([o[1] for o in seen if o[1]], ["recommended"])   # (128K is the default)
        self.assertIn("128K tokens", seen[3][0])

    def test_an_integrated_memory_pc_is_one_pool_one_copy(self):
        # (3) min(the GPU's free memory, the RAM free less max(8 GiB, 8% of the RAM)), one copy of the experts
        self.assertEqual(Q4S.apu_margin_gb(192), 0.08 * 192)
        budget = Q4S.apu_budget_gb(180, 192)
        self.assertAlmostEqual(budget, 192 - 0.08 * 192)              # (the RAM side, not 180 + 192)
        v = Q4S.fit_verdict("UD-Q8_K_XL", [192.0], 192.0, 262144, unified=True, ram_total_gb=192.0)
        self.assertEqual(v["mode"], "unified")
        self.assertIn("unified memory", v["mode_name"])
        self.assertEqual(Q4S.suggested(self.man, [180.0], 192, unified=True, ram_total_gb=192), "UD-Q8_K_XL")

    def test_a_line_for_every_context_even_without_a_table_row(self):
        # (review, 4 Dec 2026: a GGUF of the user's own has no quant to plan with, and its note used to end ", None")
        self.assertEqual(Q4S.context_note([32.0], 64, None, 131072, "q8"), "1.82 GB cache")
        self.assertEqual(Q4S.context_note([32.0], 64, "UD-Q4_K_XL", 131072, "q8"), "1.82 GB cache, resident")
        self.assertNotIn("None", Q4S.context_note([4.0], 8, None, 8192, "q8"))

    def test_the_page_asks_the_pcs_own_backend(self):
        # (review, 4 Dec 2026: the engine is CPU-only today, and asking for "cuda" hid an AMD card - the page then
        #  planned a GPU-less PC; and a unified card's sysfs carve-out is no figure for the model)
        cfg = {"args": ["--model", "/m/a.gguf"], "backend": "hip",
               "installer": {"family": "qwen4moe", "qwen4moe_quant": "ud-q4_k_xl"}}
        asked = []

        def cards(backend):
            asked.append(backend)
            return ([{"index": 0, "name": "AMD Radeon 8065S", "vram_gb": 0.512, "arch": "gfx1151",
                      "vendor": "amd"}] if backend == "hip" else [])
        d = Q4S.page_data(cfg, "qwen4moe", {"context": 131072}, [0], cards, lambda: 192.0)
        self.assertEqual(asked[0], "hip")
        fit = d["qwen4moe_fit"]["q8"]["131072"]
        self.assertEqual((fit["mode"], fit["mode_name"]), ("unified", "unified memory"))
        self.assertTrue(fit["fits"])
        # (maya.hy4_apu_gib, where serve/models.py hands it in: the driver's limit under the RAM's figure)
        d = Q4S.page_data(cfg, "qwen4moe", {"context": 131072}, [0], cards, lambda: 192.0, lambda g: 96.0)
        self.assertEqual(d["qwen4moe_fit"]["q8"]["131072"]["mode_name"], "unified memory")

    def test_a_cuda_unified_card_is_seen_on_the_page(self):
        # (review, 4 Dec 2026: setup.py marks a DGX Spark unified_memory - the page must count one pool, not VRAM + RAM)
        cfg = {"args": ["--model", "/m/a.gguf"], "backend": "cuda",
               "installer": {"family": "qwen4moe", "qwen4moe_quant": "ud-q4_k_xl"}}
        fit = Q4S.page_data(cfg, "qwen4moe", {"context": 131072}, [0],
                            lambda backend: [{"index": 0, "name": "NVIDIA GB10", "vram_gb": 121,
                                              "unified_memory": True}], lambda: 121.0)["qwen4moe_fit"]["q8"]["131072"]
        self.assertEqual((fit["mode"], fit["mode_name"]), ("unified", "unified memory"))


class Options(TempDir):
    man = real_manifest()

    @PICTURES
    def test_another_engram_table(self):
        p = Q4S.plan(self.man, "ud-q4_k_xl", self.root, table="Q8_0", engine_flags=ALL_FLAGS)
        self.assertEqual(p["table"].hub, "engram/Qwen4-35B-A3B-engram-Q8_0.gguf_file")
        self.assertEqual(p["skipped"].hub, part_names("UD-Q4_K_XL")[1])   # (its own table: not downloaded)
        self.assertEqual([w.role for w in p["wants"]], ["part", "table", "mmproj"])
        self.assertEqual(Q4S.need_bytes(p), PARTS["UD-Q4_K_XL"][0] + ENGRAM["Q8_0"] + EXTRA["mmproj-F16.gguf"])
        mf = Q4S.model_files({"args": Q4S.engine_args(p["first"], 32768, "f16", 1, "auto", self.root / "c.txt",
                                                       table=p["table"].local)})
        self.assertEqual(mf, [p["first"], p["table"].local])        # (part 2 is not opened: the table stands in)
        same = Q4S.plan(self.man, "ud-q4_k_xl", self.root, table="IQ4_NL", engine_flags=ALL_FLAGS)
        self.assertIsNone(same["table"])                            # (its own table by name: nothing changes)
        old = Q4S.plan(self.man, "ud-q4_k_xl", self.root, table="Q8_0", engine_flags=frozenset())
        self.assertIsNone(old["table"])                             # (an engine without --ple: its own table)
        self.assertTrue(any("--ple" in n for n in old["notes"]))
        with self.assertRaises(Q4S.Refused):
            Q4S.plan(self.man, "ud-q4_k_xl", self.root, table="Q4_K", engine_flags=ALL_FLAGS)

    @PICTURES
    def test_the_mtp_file_and_the_pictures(self):
        p = Q4S.plan(self.man, "ud-q4_k_xl", self.root, mtp="q8", vision="F32", engine_flags=ALL_FLAGS)
        self.assertEqual(p["mtp"].hub, "MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf")
        self.assertEqual(p["mmproj"].hub, "mmproj-F32.gguf")
        for kw, word in ((dict(drafting="off"), "drafting is off"), (dict(backend="intel"), "Intel"),
                         (dict(engine_flags=frozenset()), "--mtp")):
            q = Q4S.plan(self.man, "ud-q4_k_xl", self.root, mtp="q8", **{"engine_flags": ALL_FLAGS, **kw})
            self.assertIsNone(q["mtp"], kw)
            self.assertTrue(any(word in n for n in q["notes"]), (kw, q["notes"]))
        self.assertIsNone(Q4S.plan(self.man, "ud-q4_k_xl", self.root, vision="off", engine_flags=ALL_FLAGS)["mmproj"])
        intel = Q4S.plan(self.man, "ud-q4_k_xl", self.root, backend="intel", engine_flags=ALL_FLAGS)
        self.assertIsNone(intel["mmproj"])                          # (plan D3: pictures on Intel later)
        self.assertTrue(any("Intel" in n for n in intel["notes"]))
        self.assertIsNone(Q4S.plan(self.man, "ud-q4_k_xl", self.root)["mmproj"])   # (no --mmproj in the engine yet)
        self.assertEqual(Q4S.drafting_of(None, []), "auto")
        self.assertEqual(Q4S.drafting_of("measure", []), "auto")
        self.assertEqual(Q4S.drafting_of("on", []), "mtp")
        self.assertEqual(Q4S.drafting_of(None, ["--drafting", "off"]), "off")   # (the config before's)

    @PICTURES
    def test_what_is_downloaded_where(self):
        p = Q4S.plan(self.man, "ud-q4_k_xl", self.root, table="Q8_0", mtp="q8", engine_flags=ALL_FLAGS)
        first = p["first"]
        first.parent.mkdir(parents=True)
        first.write_bytes(b"x" * 10)                                # (part 1 partly downloaded)
        gs = Q4S.groups(p, "about")
        self.assertEqual([g[0] for g in gs], [self.root / "UD-Q4_K_XL", self.root / "engram", self.root / "MTP",
                                              self.root])
        folder, files, m = gs[0]
        self.assertEqual((m["repo"], m["revision"], m["folder"]), (REPO, REV, "UD-Q4_K_XL"))
        self.assertEqual(files, [first])
        self.assertEqual(m["files"], {first.name: PARTS["UD-Q4_K_XL"][0]})
        self.assertEqual(m["sha256"], {first.name: fake_sha(part_names("UD-Q4_K_XL")[0])})
        rest = ENGRAM["Q8_0"] + EXTRA["MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf"] + EXTRA["mmproj-F16.gguf"]
        self.assertAlmostEqual(m["also_gb"], rest / 1e9)            # (its disk check covers the whole download)
        self.assertEqual(Q4S.need_bytes(p), PARTS["UD-Q4_K_XL"][0] - 10 + rest)
        self.assertEqual(Q4S.disk_shortfall(p, 10 ** 13), 0.0)
        self.assertAlmostEqual(Q4S.disk_shortfall(p, 0), (Q4S.need_bytes(p) + 3e9) / 1e9)
        # a quant's parts copied straight into the folder are used where they are
        flat = self.root / "flat"
        flat.mkdir()
        (flat / Path(part_names("UD-Q4_K_XL")[0]).name).write_bytes(b"x")
        self.assertEqual(Q4S.plan(self.man, "ud-q4_k_xl", flat)["first"], flat / Path(part_names("UD-Q4_K_XL")[0]).name)
        self.assertEqual(Q4S.find_quant(self.man, flat), "UD-Q4_K_XL")


# ---------------------------------------------------------------------------------------------------- the side files
# Maya's own copy of the side files (tools/qwen4/download.json's "side"): the same paths, sizes and sha256 as the
# weights' repo, from another repo and revision, so that the setup downloads the engram table, the MTP file and the
# vision files from there. The fake listing below has small sizes: a test writes the files.
SIDE_REPO = "peasantsmith/Qwen4-35B-A3B-Maya-GGUF"
SIDE_REV = "19701451adf39f4bdb364b020d4141dd9adc4d33"
SIDE_FILES = ("engram/Qwen4-35B-A3B-engram-IQ4_NL.gguf_file", "engram/Qwen4-35B-A3B-engram-Q5_1.gguf_file",
              "engram/Qwen4-35B-A3B-engram-Q8_0.gguf_file", "MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf",
              "mmproj-BF16.gguf", "mmproj-F16.gguf")
PARTS14 = [f"UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-{i:05d}-of-00002.gguf" for i in (1, 2)]
PARTSBF = [f"BF16/Qwen4-35B-A3B-BF16-{i:05d}-of-00003.gguf" for i in (1, 2, 3)]
SIZES = {PARTS14[0]: 100, PARTS14[1]: 200, PARTSBF[0]: 101, PARTSBF[1]: 102, PARTSBF[2]: 103,
         "engram/Qwen4-35B-A3B-engram-IQ4_NL.gguf_file": 300,
         "engram/Qwen4-35B-A3B-engram-Q5_1.gguf_file": 400, "engram/Qwen4-35B-A3B-engram-Q8_0.gguf_file": 500,
         "engram/Qwen4-35B-A3B-engram-BF16.gguf_file": 600, "MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf": 700,
         "mmproj-F16.gguf": 800, "mmproj-BF16.gguf": 900, "mmproj-F32.gguf": 1000}


def side_manifest(side_rev: str = SIDE_REV, side: bool = True) -> dict:
    """The repo's layout with files a test can write (its own sizes and sha256), and Maya's copy ("side") of the six
    side files it holds; side=False: the manifest alone, as a tree without "side" reads."""
    files = {p: [n, fake_sha(p)] for p, n in SIZES.items()}
    eng = {p.rpartition("/")[2]: v for p, v in files.items() if p.startswith("engram/")}
    man = {"repo": REPO, "revision": REV, "files": files,
           "quants": {"UD-Q4_K_XL": {"folder": "UD-Q4_K_XL",
                                     "files": {p.rpartition("/")[2]: files[p] for p in PARTS14}},
                      "BF16": {"folder": "BF16", "files": {p.rpartition("/")[2]: files[p] for p in PARTSBF}}},
           "engram": {"folder": "engram", "files": eng},
           "mtp": {"folder": "MTP", "files": {"mtp-Qwen4-35B-A3B-Q8_0.gguf": files["MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf"]}},
           "vision": {"folder": "", "files": {"mmproj-F16.gguf": files["mmproj-F16.gguf"],
                                              "mmproj-BF16.gguf": files["mmproj-BF16.gguf"],
                                              "mmproj-F32.gguf": files["mmproj-F32.gguf"]}}}
    if side:
        man["side"] = {"repo": SIDE_REPO, "revision": side_rev, "files": {p: files[p] for p in SIDE_FILES}}
    return man


class SideSources(TempDir):
    """The setup's sources (tests/qwen4moe/download.json's "files" and "side"): the weights from unsloth, the engram
    table, the MTP file and the vision files from Maya's own repo - offline, from a fake listing."""

    def setUp(self):
        super().setUp()
        self.man = side_manifest()

    def write(self, model_dir: Path, hub: str, size: int | None = None) -> Path:
        """A file of the repo's layout in the model folder, whole by default (its pinned size)."""
        p = model_dir / hub
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b"x" * (SIZES[hub] if size is None else size))
        return p

    @PICTURES
    def test_the_table_comes_from_mayas_repo_and_the_weights_from_unsloth(self):
        p = Q4S.plan(self.man, "ud-q4_k_xl", self.root, engine_flags=ALL_FLAGS)
        self.assertEqual(p["table_type"], "IQ4_NL")                       # (the quant's own type)
        self.assertEqual(p["table"].hub, "engram/Qwen4-35B-A3B-engram-IQ4_NL.gguf_file")
        self.assertEqual((p["table"].pin.repo, p["table"].pin.revision), (SIDE_REPO, SIDE_REV))
        self.assertEqual(p["table"].local, self.root / p["table"].hub)
        self.assertEqual(p["skipped"].hub, PARTS14[1])                    # (its own table part: not downloaded)
        self.assertEqual([w.role for w in p["wants"]], ["part", "table", "mmproj"])
        self.assertEqual([w.hub for w in p["wants"] if w.role == "part"], [PARTS14[0]])
        self.assertEqual(p["wants"][0].pin.repo, REPO)                    # (the weights: unsloth)
        self.assertEqual(p["wants"][0].pin.revision, REV)
        self.assertEqual(p["mmproj"].pin.repo, SIDE_REPO)                 # (the vision file: Maya's copy)
        self.assertEqual(Q4S.need_bytes(p), SIZES[PARTS14[0]] + SIZES[p["table"].hub] + SIZES["mmproj-F16.gguf"])
        # one download an offer: the weights' folder of the repo, then the engram/ folder of Maya's
        gs = Q4S.groups(p, "about")
        self.assertEqual([(g[0], g[2]["repo"], g[2]["revision"], g[2]["folder"]) for g in gs],
                         [(self.root / "UD-Q4_K_XL", REPO, REV, "UD-Q4_K_XL"),
                          (self.root / "engram", SIDE_REPO, SIDE_REV, "engram"),
                          (self.root, SIDE_REPO, SIDE_REV, "")])
        # the config's command line: the table as --ple, and the engine opens part 1 and the table only
        cfg = {"args": Q4S.engine_args(p["first"], 32768, "f16", 1, "auto", self.root / "c.txt",
                                       table=p["table"].local)}
        self.assertEqual(cfg["args"].count("--ple"), 1)
        self.assertEqual(cfg["args"][cfg["args"].index("--ple") + 1], str(p["table"].local))
        self.assertEqual(Q4S.model_files(cfg), [p["first"], p["table"].local])

    @PICTURES
    def test_an_install_with_the_unsloth_part_downloads_nothing(self):
        """(d) a quant installed before: its own table part is whole in the folder, so it is used, and the engram
        file is not downloaded"""
        self.write(self.root, PARTS14[0])
        self.write(self.root, PARTS14[1])                                 # (the install of before)
        p = Q4S.plan(self.man, "ud-q4_k_xl", self.root, engine_flags=ALL_FLAGS)
        self.assertIsNone(p["table"])
        self.assertIsNone(p["table_type"])
        self.assertIsNone(p["skipped"])
        self.assertEqual([w.role for w in p["wants"]], ["part", "part", "mmproj"])
        self.assertEqual([w.hub for w in Q4S.missing(p)], ["mmproj-F16.gguf"])   # (no new table, no part again)
        self.assertEqual(Q4S.need_bytes(p), SIZES["mmproj-F16.gguf"])
        # a part still downloading (shorter than its size) is not an install: the table comes from Maya's repo, and the
        # rest of the part is not asked for (it is the table, which the engram file stands in for)
        self.write(self.root, PARTS14[1], SIZES[PARTS14[1]] - 1)
        q = Q4S.plan(self.man, "ud-q4_k_xl", self.root, engine_flags=ALL_FLAGS)
        self.assertEqual(q["table_type"], "IQ4_NL")
        self.assertEqual(Q4S.need_bytes(q), SIZES[SIDE_FILES[0]] + SIZES["mmproj-F16.gguf"])
        # that part is a file the engine would open beside part 1 and fail on (it is truncated): the setup removes
        # it, while a whole install's part is kept
        stale = Q4S.stale_part(q)
        self.assertEqual(getattr(stale, "local", None), self.root / PARTS14[1])
        self.assertIsNone(Q4S.stale_part(p))

    def test_own_and_another_type(self):
        own = Q4S.plan(self.man, "ud-q4_k_xl", self.root, table="own", engine_flags=ALL_FLAGS)
        self.assertIsNone(own["table"])                                   # (--qwen4moe-engram own: its last file)
        self.assertEqual([w.hub for w in own["wants"] if w.role == "part"], PARTS14)
        q8 = Q4S.plan(self.man, "ud-q4_k_xl", self.root, table="Q8_0", engine_flags=ALL_FLAGS)
        self.assertEqual((q8["table_type"], q8["table"].hub, q8["table"].pin.repo),
                         ("Q8_0", "engram/Qwen4-35B-A3B-engram-Q8_0.gguf_file", SIDE_REPO))
        self.assertEqual(q8["skipped"].hub, PARTS14[1])
        # an engine without --ple: the quant's own part, and the note says why
        old = Q4S.plan(self.man, "ud-q4_k_xl", self.root, engine_flags=frozenset({Q4S.MMPROJ_FLAG}))
        self.assertIsNone(old["table"])
        self.assertEqual([w.hub for w in old["wants"] if w.role == "part"], PARTS14)
        self.assertTrue(any("--ple" in n for n in old["notes"]), old["notes"])

    @PICTURES
    def test_a_table_mayas_copy_does_not_have_stays_in_the_part(self):
        # BF16's table: unsloth's only (40.96 GB, no copy of it in Maya's repo)
        b = Q4S.plan(self.man, "bf16", self.root, engine_flags=ALL_FLAGS)
        self.assertIsNone(b["table"])
        # and a manifest without "side" reads as it did before: the quant's own last part
        plain = Q4S.plan(side_manifest(side=False), "ud-q4_k_xl", self.root, engine_flags=ALL_FLAGS)
        self.assertIsNone(plain["table"])
        self.assertEqual([w.hub for w in plain["wants"] if w.role == "part"], PARTS14)
        # a "side" revision that is not a commit is not followed (no download from an unpinned repo)
        bad = Q4S.plan(side_manifest(side_rev="main"), "ud-q4_k_xl", self.root, engine_flags=ALL_FLAGS)
        self.assertIsNone(bad["table"])
        # the F32 tower is unsloth's only: F16 and BF16 are Maya's
        self.assertEqual(Q4S.plan(self.man, "ud-q4_k_xl", self.root, vision="BF16", engine_flags=ALL_FLAGS)
                         ["mmproj"].pin.repo, SIDE_REPO)
        self.assertEqual(Q4S.plan(self.man, "ud-q4_k_xl", self.root, vision="F32", engine_flags=ALL_FLAGS)
                         ["mmproj"].pin.repo, REPO)
        # the MTP file, when it is asked for, is Maya's copy
        self.assertEqual(Q4S.plan(self.man, "ud-q4_k_xl", self.root, mtp="q8", engine_flags=ALL_FLAGS)
                         ["mtp"].pin.repo, SIDE_REPO)


# ---------------------------------------------------------------------------------------------------- the config
class Config(TempDir):
    def write(self, a, key="ud-q4_k_xl", pc=None, files=None, drafting="auto", ctx=32768, options=None,
              build="cpu cuda"):
        """write_config_qwen4moe on a fake install.  build: what the stand-in engine answers to --backends ("" = no
        engine built yet: the setup reads ENGINE_BACKENDS)."""
        repo = self.root / "repo"
        repo.mkdir(exist_ok=True)
        d = self.root / "models" / "Qwen4-35B-A3B"
        first = d / "UD-Q4_K_XL" / "Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf"
        tok = d / "maya-qwen4moe" / "tokenizer"
        exe = repo / "build" / "maya-qwen4moe"
        if build:
            fake_engine(exe, build)
        pc = pc or {"backend": "cuda", "gpus": [{"index": 2, "vram_gb": 32.0}]}
        options = options or {"table": None, "mtp": "builtin", "vision": "F16"}
        with mock.patch.object(maya, "ROOT", repo), mock.patch.object(maya, "QWEN4_EXE", exe), \
                mock.patch.object(maya, "write_run_script", lambda p, port: p.with_name("run-" + p.stem + ".sh")), \
                mock.patch.object(maya, "hip_reserve_mib", return_value=1536):
            path, _ = said(maya.write_config_qwen4moe, a, pc, {"lib_dirs": ["/cuda/lib64"]}, first, tok, ctx, "f16",
                           drafting, self.root / "models", d, {}, key, options,
                           files or {"table": None, "mtp": None, "mmproj": None})
        return path, json.loads(path.read_text(encoding="utf-8"))

    def test_the_config(self):
        path, cfg = self.write(args(port=8091))
        d = self.root / "models" / "Qwen4-35B-A3B"
        first = d / "UD-Q4_K_XL" / "Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf"
        cal = d / "maya-qwen4moe" / "qwen4moe-calibration-ud-q4_k_xl.txt"
        self.assertEqual(path.name, "maya-qwen4-ud-q4_k_xl.json")
        self.assertEqual(cfg["args"], ["--serve", "--model", str(first), "--max-context", "32768", "--kv", "f16",
                                       "--backend", "cuda", "--drafting", "auto", "--cal-file", str(cal)])
        self.assertEqual((cfg["gpu"], cfg["backend"], cfg["port"]), ([2], "cuda", 8091))
        self.assertEqual(Path(cfg["exe"]).name, "maya-qwen4moe")
        self.assertEqual(cfg["model_name"], "qwen4-35b-a3b")
        self.assertEqual(cfg["lib_dirs"], ["/cuda/lib64"])
        inst = cfg["installer"]
        self.assertEqual((inst["family"], inst["qwen4moe_quant"], inst["quant"], inst["mtp"], inst["vision"]),
                         ("qwen4moe", "ud-q4_k_xl", "UD-Q4_K_XL", "builtin", "F16"))
        self.assertEqual(inst["cal_file"], str(cal))
        self.assertEqual((Q.family_of(cfg), Q.config_key(cfg)), ("qwen4moe", "ud-q4_k_xl"))
        self.assertEqual(Q.config_label(cfg), "Qwen4-35B-A3B · UD-Q4_K_XL")
        self.assertEqual((cfg["sampling"], cfg["reasoning_effort"]), Q.model_defaults(cfg))
        self.assertEqual(cfg["sampling"], {"temperature": 1.0, "top_p": 0.95, "top_k": 20})
        self.assertEqual(cfg["reasoning_effort"], "high")
        self.assertEqual(Q4S.model_files(cfg), [first, first.with_name("Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf")])
        self.assertEqual(maya.bench_model_name(cfg), "qwen4-35b-a3b UD-Q4_K_XL")

    @unittest.skipIf(maya.WIN, "a stand-in engine is a shell script (POSIX only)")
    def test_gpus_backends_and_the_reserve(self):
        two = {"backend": "cuda", "gpus": [{"index": 0, "vram_gb": 32.0}, {"index": 1, "vram_gb": 32.0}]}
        _, cfg = self.write(args(), pc=two)
        self.assertEqual(cfg["args"][cfg["args"].index("--gpus") + 1], "0,1")
        self.assertEqual(cfg["args"][cfg["args"].index("--backend") + 1], "cuda")
        _, cfg = self.write(args(), pc={"backend": "hip", "gpus": [{"index": 0, "vram_gb": 24.0, "arch": "gfx1100"}]},
                            build="cpu hip")
        self.assertEqual(cfg["args"][cfg["args"].index("--reserve-gb") + 1], "1.5")   # (what AMD leaves the desktop)
        self.assertEqual(cfg["args"][cfg["args"].index("--backend") + 1], "hip")
        _, cfg = self.write(args(vram_reserve_mib=3072))
        self.assertEqual(cfg["args"][cfg["args"].index("--reserve-gb") + 1], "3")     # (--vram-reserve-mib, in GiB)
        args_ = ["--serve"]
        self.assertEqual(maya.set_vram_reserve(args_, "qwen4moe", 2560), "--reserve-gb 2.5")
        self.assertEqual(args_, ["--serve", "--reserve-gb", "2.5"])
        with mock.patch.object(Q4S, "ENGINE_BACKENDS", ("cpu", "cuda")):   # (an engine not built yet: the list)
            _, cfg = self.write(args(), build="")
        self.assertEqual(cfg["args"][cfg["args"].index("--backend") + 1], "cuda")
        # a CUDA PC whose build carries no GPU backend (made on another PC, or a CPU-only build): the CPU, no --backend
        _, cfg = self.write(args(), build="cpu")
        self.assertNotIn("--backend", cfg["args"])
        self.assertEqual(cfg["gpu"], [2])                                        # (the GPUs stay: the page's fit)
        intel = {"backend": "intel", "gpus": [{"index": 0, "vram_gb": 12.0}]}
        _, cfg = self.write(args(), pc=intel, drafting="off", build="cpu")       # (no --backend sycl in the program)
        for k, v in maya.INTEL_RUNTIME_ENV.items():
            self.assertEqual(cfg["env"][k], v)
        self.assertNotIn("--backend", cfg["args"])
        self.assertEqual(cfg["args"][cfg["args"].index("--drafting") + 1], "off")
        with mock.patch.object(Q4S, "ENGINE_BACKENDS", ("cpu", "sycl")):         # (once the SYCL path is in the program)
            _, cfg = self.write(args(), pc=intel, drafting="off", build="cpu sycl")
        self.assertEqual(cfg["args"][cfg["args"].index("--backend") + 1], "sycl")
        # an integrated-memory PC (a 128 GB APU): --backend hip, the reserve maya.apu_margin_gb keeps for the OS and
        # the other programs (max(8 GiB, 10% of the RAM), the config's --reserve-gb), one card - no --gpus
        apu = {"backend": "hip", "gpus": [{"index": 0, "vram_gb": 118.0, "arch": "gfx1151"}]}
        with mock.patch.object(maya, "mem_gb", return_value=(128.0, 120.0)):
            _, cfg = self.write(args(), key="ud-q8_k_xl", pc=apu, build="cpu hip")   # (its own config: no kept flag)
        self.assertEqual(cfg["args"][cfg["args"].index("--backend") + 1], "hip")
        self.assertEqual(cfg["args"][cfg["args"].index("--reserve-gb") + 1], "12.8")
        self.assertNotIn("--gpus", cfg["args"])
        self.assertEqual((cfg["backend"], cfg["gpu"]), ("hip", [0]))

    def test_the_options_files(self):
        d = self.root / "models" / "Qwen4-35B-A3B"
        files = {"table": d / "engram" / "Qwen4-35B-A3B-engram-Q8_0.gguf_file",
                 "mtp": d / "MTP" / "mtp-Qwen4-35B-A3B-Q8_0.gguf", "mmproj": d / "mmproj-F16.gguf"}
        _, cfg = self.write(args(), files=files, options={"table": "Q8_0", "mtp": "q8", "vision": "F16"})
        ar = cfg["args"]
        for flag, role in (("--ple", "table"), ("--mtp", "mtp"), ("--mmproj", "mmproj")):
            self.assertEqual(ar[ar.index(flag) + 1], str(files[role]))
        self.assertEqual(cfg["installer"]["engram"], "Q8_0")
        self.assertEqual(Q4S.model_files(cfg)[1:], [files["table"], files["mtp"], files["mmproj"]])

    def test_a_setup_again_keeps_the_users_choices(self):
        path, c1 = self.write(args(port=8099))
        c1["args"] += ["--cpu-threads", "12"]
        c1.update(api_key="k", env={"MAYA_Q4_SNAPSHOTS": "4"}, sampling={"temperature": 0.2})
        path.write_text(json.dumps(c1), encoding="utf-8")
        _, c2 = self.write(args(), ctx=65536)
        self.assertEqual((c2["port"], c2["api_key"], c2["env"]), (8099, "k", {"MAYA_Q4_SNAPSHOTS": "4"}))
        self.assertEqual(c2["args"][c2["args"].index("--cpu-threads") + 1], "12")
        self.assertEqual(c2["args"][c2["args"].index("--max-context") + 1], "65536")
        self.assertEqual(c2["sampling"], {"temperature": 1.0, "top_p": 0.95, "top_k": 20})   # (the model's own again)
        self.assertEqual(len(list(path.parent.glob(path.name + ".bak-*"))), 1)

    def test_a_context_outside_the_menu_gets_its_own_note(self):
        # (review, 4 Dec 2026: --context 100000 is not one of the menu's sizes, and the setup raised KeyError)
        path, cfg = self.write(args(), ctx=100000)
        self.assertEqual(cfg["args"][cfg["args"].index("--max-context") + 1], "100000")

    def test_the_pictures_of_a_served_model(self):
        """Pictures in a chat: the engine reads them in --serve (Q4S.SERVE_VISION), so the setup plans the projector
        (mmproj-F16.gguf, plan D9) and writes --mmproj into the config; --no-vision leaves it out again."""
        self.assertTrue(Q4S.SERVE_VISION, "pictures in a chat are off: no --mmproj would reach the config")
        p = Q4S.plan(real_manifest(), "ud-q4_k_xl", self.root, engine_flags=ALL_FLAGS)
        self.assertEqual(p["mmproj"].hub, "mmproj-F16.gguf")
        self.assertEqual(p["mmproj"].pin.size, EXTRA["mmproj-F16.gguf"])
        self.assertIn(p["mmproj"], p["wants"])
        d = self.root / "models" / "Qwen4-35B-A3B"
        files = {"table": None, "mtp": None, "mmproj": d / "mmproj-F16.gguf"}
        _, cfg = self.write(args(), files=files, options={"table": None, "mtp": "builtin", "vision": "F16"})
        ar = cfg["args"]
        self.assertEqual(ar[ar.index("--mmproj") + 1], str(files["mmproj"]))
        self.assertEqual(cfg["installer"]["vision"], "F16")
        self.assertIn(files["mmproj"], Q4S.model_files(cfg))
        self.assertIsNone(Q4S.plan(real_manifest(), "ud-q4_k_xl", self.root, vision="off",
                                   engine_flags=ALL_FLAGS)["mmproj"])

    def test_a_config_for_the_users_own_gguf(self):
        path, cfg = self.write(args(), key=None)
        self.assertEqual(path.name, "maya-qwen4.json")
        self.assertNotIn("qwen4moe_quant", cfg["installer"])
        self.assertEqual((cfg["installer"]["quant"], Q.config_key(cfg)), ("own", None))
        self.assertTrue(cfg["installer"]["cal_file"].endswith("qwen4moe-calibration.txt"))


# ---------------------------------------------------------------------------------------------------- the start
class Start(TempDir):
    def config(self, files=True, backend=None, kv="f16"):
        d = self.root / "m"
        first = d / "Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf"
        if files:
            model_gguf(first, split=(2, 3))
            table_gguf(first.with_name("Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf"), 1, 2)
        tok = d / "maya-qwen4moe" / "tokenizer"
        tok.mkdir(parents=True)
        (tok / "vocab.json").write_text("{}", encoding="utf-8")
        exe = self.root / "maya-qwen4moe"
        exe.touch()
        cfg = {"exe": str(exe), "backend": "cuda", "gpu": [0], "tokenizer": str(tok), "model_name": "qwen4-35b-a3b",
               "installer": {"family": "qwen4moe", "qwen4moe_quant": "ud-q4_k_xl", "quant": "UD-Q4_K_XL",
                             "cal_file": str(d / "maya-qwen4moe" / "c.txt")},
               "args": Q4S.engine_args(first, 32768, kv, 1, "auto", d / "maya-qwen4moe" / "c.txt",
                                       backend=backend or "cpu")}
        path = self.root / "maya-qwen4-ud-q4_k_xl.json"
        path.write_text(json.dumps(cfg), encoding="utf-8")
        return path, first

    def start(self, path):
        a = SimpleNamespace(parallel=None, port=None, host=None, api_key=None, gpus=None, gpu=None, yes=True)
        quiet = [mock.patch.object(maya, n, return_value=None) for n in ("select_build_backend", "refresh_engine",
                                                                           "rename_programs", "refresh_mixed_builds")]
        with contextlib.ExitStack() as st:
            for p in quiet:
                st.enter_context(p)
            for n in ("speed_calibration", "prefill_calibration", "link_calibration"):
                st.enter_context(mock.patch.object(maya, n, side_effect=AssertionError("no calibration")))
            st.enter_context(mock.patch.dict(os.environ, {"INVOCATION_ID": "x"}))
            return said(maya.server_command, path, a)

    def test_the_start_command(self):
        path, _ = self.config()
        got, out = self.start(path)
        cmd, env, info = got
        self.assertEqual(cmd[1:3], [str(maya.ROOT / "serve" / "server.py"), "--engine"])
        self.assertEqual(cmd[cmd.index("--config") + 1], str(path))
        self.assertEqual((info["model"], info["label"]), ("qwen4-35b-a3b", "Qwen4-35B-A3B · UD-Q4_K_XL"))
        self.assertIn("reads the GGUF files in place", out)          # (its loading lines, not GLM's)
        self.assertIn("computes on the CPU", out)                    # (a config without --backend)
        self.assertNotIn("pins up to all but", out)

    def test_the_start_carries_the_gpu_options(self):
        # (maya.py's start path passes the config's own arguments: --backend and --kv q8 reach the engine as written)
        path, _ = self.config(backend="cuda", kv="q8")
        cfg = maya.read_json(path)
        self.assertEqual(cfg["args"][cfg["args"].index("--backend") + 1], "cuda")
        self.assertEqual(cfg["args"][cfg["args"].index("--kv") + 1], "q8")
        got, out = self.start(path)
        cmd, env, info = got
        self.assertEqual(cmd[cmd.index("--config") + 1], str(path))   # (the server reads them from the config)
        self.assertIn("computes on the GPU (CUDA)", out)
        self.assertNotIn("computes on the CPU", out)

    def test_a_missing_file_is_said(self):
        path, first = self.config()
        first.with_name("Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf").unlink()   # (the engram table part)
        got, out = self.start(path)
        self.assertIsInstance(got, SystemExit)
        self.assertIn("Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf is missing", out)
        first.unlink()
        got, out = self.start(path)
        self.assertIn("the model's GGUF file is missing", out)       # (not "the pack is missing")

    def test_calibration_reset(self):
        path, _ = self.config()
        cfg = maya.read_json(path)
        cal = Path(cfg["installer"]["cal_file"])
        cal.write_text("measured", encoding="utf-8")
        self.assertFalse(maya.needs_speed_calibration(cfg))
        got, out = said(maya.calibrate_config, path)
        self.assertTrue(got)
        self.assertFalse(cal.exists())
        got, out = said(maya.speed_calibration, path)
        self.assertFalse(got)                                        # (nothing measured since: said, nothing done)
        cfg["args"][cfg["args"].index("--drafting") + 1] = "off"
        path.write_text(json.dumps(cfg), encoding="utf-8")
        got, out = said(maya.speed_calibration, path)
        self.assertFalse(got)
        self.assertIn("drafting is set by hand", out)

    def test_the_bench(self):
        chat = maya.bench_chat("qwen4moe", self.root)                 # (no template there: the repo's)
        self.assertEqual(chat("Hi?"), Q4S.thinking_off("Hi?"))
        with mock.patch("serve.frontend.ChatTemplate", side_effect=ValueError("no")):
            self.assertIs(maya.bench_chat("qwen4moe", self.root), Q4S.thinking_off)
        for line in ("maya-qwen4moe: model 20.1 GiB in RAM", "qwen4moe serve: prompt 2048 tokens (512 a step)"):
            self.assertTrue(maya.REPORT_LINES.search(line), line)


# ---------------------------------------------------------------------------------------------------- drafting
class Drafting(TempDir):
    """--drafting auto: the requests maya-qwen4moe's first start on a PC measures drafting on, given the way maya-hy4's
    and maya-ik2's are - serve/server.py's qwen4_draft_ids writes them in the model's own tokenizer and chat template,
    once, into the data folder, and child_env hands them to the engine (MAYA_Q4_DRAFT_IDS) for auto alone."""

    @staticmethod
    def fake(seen):
        """The model's tokenizer and template as serve/qwen4_tokenizer.py and serve/frontend.py give them."""
        class Tok:
            @staticmethod
            def encode(text, parse_special=False):
                seen.append((text, parse_special))
                return [11, 22, 33]

        class Chat:
            def __init__(self, path):
                pass

            def render(self, msgs, enable_thinking=True):
                return f"<u>{msgs[0]['content']}<a>{enable_thinking}"
        return Tok, Chat

    def test_the_setups_auto_start_measures_on_the_models_own_ids(self):
        import serve.server as SV
        path, _ = Start.config(self)                                   # (the config the setup writes: --drafting auto)
        c = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(c["args"][c["args"].index("--drafting") + 1], "auto")
        tok = Path(c["tokenizer"])
        (tok / "merges.txt").write_text("a b\n", encoding="utf-8")
        (tok / "chat_template.jinja").write_text("{{ messages[0]['content'] }} {{ enable_thinking }}",
                                                 encoding="utf-8")
        seen = []
        Tok, Chat = self.fake(seen)
        with mock.patch.object(SV, "ROOT", self.root), \
                mock.patch("serve.qwen4_tokenizer.load_tokenizer", return_value=Tok), \
                mock.patch("serve.frontend.ChatTemplate", Chat):
            env = SV.child_env(c)
            ids = Path(env["MAYA_Q4_DRAFT_IDS"])
            self.assertEqual(ids.parent, self.root / "data")
            self.assertTrue(ids.name.startswith("qwen4-draft-ids-"))
            body = ids.read_text(encoding="utf-8").splitlines()
            self.assertEqual((body[0][:7], body[1:]), ("# maya:", ["11,22,33"] * len(SV.QWEN4_DRAFT_QS)))
            self.assertEqual(len(seen), len(SV.QWEN4_DRAFT_QS))
            self.assertTrue(all(p and t.endswith("<a>False") for t, p in seen))    # (thinking off)
            self.assertEqual(SV.child_env(c)["MAYA_Q4_DRAFT_IDS"], str(ids))       # (written once: not tokenized
            self.assertEqual(len(seen), len(SV.QWEN4_DRAFT_QS))                    #  again at the next start)

    def test_the_real_tokenizer_and_template_write_three_lines_of_ids(self):
        """Nothing faked: the goldens' Qwen4 vocabulary written as a pack (as an install's tokenizer/ folder is) and
        tools/qwen4's own chat template - so a change to Qwen4Tokenizer.encode's or ChatTemplate.render's shape fails
        here, instead of hiding behind the function's "none of it" (a start that measures nothing)."""
        import serve.server as SV
        from serve import qwen4_tokenizer as Q4T
        from serve.frontend import ChatTemplate
        g = json.loads((ROOT / "tests" / "qwen4moe" / "tokenizer" / "goldens.json").read_text(encoding="utf-8"))
        v = g["vocabularies"]["qwen4"]
        tok = Q4T.Qwen4Tokenizer(v["tokens"], v["token_type"], v["merges"], v["pre"], v["meta"])
        pack = Q4T.write_pack_dir(tok, self.root / "tok")
        (pack / "chat_template.jinja").write_bytes((ROOT / "tools" / "qwen4" / "chat_template.jinja").read_bytes())
        chat = ChatTemplate(pack / "chat_template.jinja")
        with mock.patch.object(SV, "ROOT", self.root):
            ids = SV.qwen4_draft_ids({"tokenizer": str(pack)})
            self.assertIsNotNone(ids)                                   # (the real path still gives the engine a file)
            lines = ids.read_text(encoding="utf-8").splitlines()[1:]
            self.assertEqual(len(lines), len(SV.QWEN4_DRAFT_QS))
            for line, q in zip(lines, SV.QWEN4_DRAFT_QS):
                got = [int(i) for i in line.split(",")]
                rendered = chat.render([{"role": "user", "content": q}], enable_thinking=False)
                self.assertTrue(got and max(got) < tok.n_vocab)
                self.assertEqual(got, tok.encode(rendered, parse_special=True))
                self.assertEqual(tok.decode(got), rendered)             # (the ids are that prompt, thinking closed)
                self.assertTrue(rendered.endswith("<think></think>"), rendered[-40:])

    def test_only_auto_and_every_tokenizer_its_own_file(self):
        import serve.server as SV
        path, _ = Start.config(self)
        c = json.loads(path.read_text(encoding="utf-8"))
        tok = Path(c["tokenizer"])
        (tok / "merges.txt").write_text("a b\n", encoding="utf-8")
        (tok / "chat_template.jinja").write_text("{{ messages[0]['content'] }}", encoding="utf-8")
        seen = []
        Tok, Chat = self.fake(seen)
        with mock.patch.object(SV, "ROOT", self.root), \
                mock.patch("serve.qwen4_tokenizer.load_tokenizer", return_value=Tok), \
                mock.patch("serve.frontend.ChatTemplate", Chat):
            for how in ("off", "on", "mtp", "lookup", "mtp+lookup"):
                c["args"][c["args"].index("--drafting") + 1] = how
                self.assertNotIn("MAYA_Q4_DRAFT_IDS", SV.child_env(c))   # (the config says what to draft with)
            # a config that names no mode at all (hand-edited, or written by anything but today's setup) starts in
            # the engine's own default, auto: it measures too
            at = c["args"].index("--drafting")
            named = c["args"][at:at + 2]
            del c["args"][at:at + 2]
            self.assertIn("MAYA_Q4_DRAFT_IDS", SV.child_env(c))
            c["args"][at:at] = named
            c["args"][c["args"].index("--drafting") + 1] = "auto"
            first = Path(SV.child_env(c)["MAYA_Q4_DRAFT_IDS"])
            (tok / "vocab.json").write_text('{"a": 1}', encoding="utf-8")   # (another model: another vocabulary)
            second = Path(SV.child_env(c)["MAYA_Q4_DRAFT_IDS"])
            self.assertNotEqual(second, first)
            self.assertEqual(sorted(p.name for p in (self.root / "data").iterdir()), sorted([first.name, second.name]))
            with mock.patch.dict(os.environ, {"MAYA_Q4_DRAFT_IDS": str(self.root / "mine.txt")}):
                self.assertEqual(SV.child_env(c)["MAYA_Q4_DRAFT_IDS"], str(self.root / "mine.txt"))
        (tok / "vocab.json").write_text('{"a": 2}', encoding="utf-8")   # (a vocabulary with no file yet)
        with mock.patch.object(SV, "ROOT", self.root), \
                mock.patch("serve.qwen4_tokenizer.load_tokenizer", return_value=None):
            self.assertNotIn("MAYA_Q4_DRAFT_IDS", SV.child_env(c))       # (no Qwen4 tokenizer: nothing to write)
        (tok / "chat_template.jinja").unlink()
        with mock.patch.object(SV, "ROOT", self.root), \
                mock.patch("serve.qwen4_tokenizer.load_tokenizer", return_value=Tok), \
                mock.patch("serve.frontend.ChatTemplate", Chat):
            self.assertNotIn("MAYA_Q4_DRAFT_IDS", SV.child_env(c))       # (no template: the engine's own fallback)


# ---------------------------------------------------------------------------------------------------- routing
class Routing(TempDir):
    def family(self, **kw):
        return said(maya.choose_family, args(**kw), {})

    def test_a_qwen4_folder_goes_to_qwen4moe(self):
        d = self.root / "q4"
        model_gguf(d / "Qwen4-35B-A3B-UD-IQ1_S-00001-of-00002.gguf", split=(2, 3))
        table_gguf(d / "Qwen4-35B-A3B-UD-IQ1_S-00002-of-00002.gguf", 1, 2)
        got, out = self.family(model_dir=str(d))
        self.assertEqual(got, "qwen4moe")
        self.assertIn("Qwen4 MoE", out)
        got, _ = self.family(gguf_dir=str(d))
        self.assertEqual(got, "qwen4moe")
        repo = self.root / "repo-layout"                             # (unsloth's layout: a quant's own folder,
        model_gguf(repo / "UD-Q4_K_XL" / "Qwen4-35B-A3B-UD-Q4_K_XL.gguf")   # the vision files beside the folders)
        write_gguf(repo / "mmproj-F16.gguf", [("general.architecture", "clip")], ["v.patch_embd.weight"])
        self.assertEqual(self.family(model_dir=str(repo))[0], "qwen4moe")

    def test_a_qwen38_folder_routes_as_before(self):
        d = self.root / "q38"
        model_gguf(d / "CYBER-FROST-3.8-PS-Q5_K_M.gguf", pre="qwen35", blocks=49, nextn=1, experts=512)
        self.assertEqual(QD.detect(d / "CYBER-FROST-3.8-PS-Q5_K_M.gguf").kind, QD.QWEN38)
        kws = (dict(model_dir=str(d)), dict(gguf_dir=str(d)), dict(model=maya.QWEN, model_dir=str(d)))
        before = {}
        for i, kw in enumerate(kws):
            got, out = self.family(**kw)
            with mock.patch.object(maya, "qwen4_family", return_value=None):
                before[i], _ = self.family(**kw)                     # (what it was without the detector)
            self.assertEqual(got, before[i], kw)
            self.assertNotIn("Qwen4", out)
        self.assertEqual(before[2], "qwen")
        model_gguf(d / "later" / "Qwen4-35B-A3B-UD-Q4_K_XL.gguf")      # (a Qwen4 below it: the folder is Qwen3.8's)
        for i, kw in enumerate(kws):
            self.assertEqual(self.family(**kw)[0], before[i], kw)
        a = args(model="cyber-frost")
        self.assertIsNone(maya.model_option(a))
        self.assertEqual(maya.choose_family(a, {}), "qwen")

    def test_a_dense_qwen4_is_refused(self):
        d = self.root / "dense"
        f = model_gguf(d / "Qwen4-8B-Q4_K_M.gguf", blocks=36, nextn=0, experts=0)
        line = QD.detect(f).line()
        self.assertIn("refused", line)
        got, out = self.family(model_dir=str(d))
        self.assertIsInstance(got, SystemExit)
        self.assertIn(line, out)
        got, out = said(maya.qwen4_own, d)                            # (its setup, with --model qwen4 --model-dir)
        self.assertIsInstance(got, SystemExit)
        self.assertIn(line, out)


# ---------------------------------------------------------------------------------------------------- Intel, two GPUs
class IntelAndMixed(TempDir):
    def test_the_intel_gates(self):
        self.assertTrue(maya.intel_runs(args(backend="intel"), "qwen4moe"))
        self.assertIn("Qwen4-35B-A3B", maya.INTEL_MODELS_ONLY)
        seen = []
        with mock.patch.object(maya, "check_intel_pc", lambda a, glm=False: seen.append(glm) or {"backend": "intel"}):
            maya.check_pc(args(backend="intel"), "qwen4moe")
        self.assertEqual(seen, [True])                                # (the RAM said, not judged: the fit line does)
        got, out = said(maya.check_pc, args(backend="intel"), "minimax")
        self.assertIsInstance(got, SystemExit)                        # (other models stay refused there)
        # the setup's gate: Qwen4 passes it on Intel (its setup is what runs next)
        with mock.patch.object(maya, "choose_family", return_value="qwen4moe"), \
                mock.patch.object(maya, "set_up_qwen4moe", return_value="set up") as q4, \
                mock.patch.object(maya, "configs", return_value=[]), mock.patch.object(maya.S, "model_named"):
            got, _ = said(maya._set_up, args(backend="intel", model=maya.QWEN4), {})
        self.assertEqual(got, "set up")
        q4.assert_called_once()

    def test_the_intel_picker(self):
        rows = []

        def pick(question, intro, opts, default, yes, *x):
            rows[:] = opts
            return len(opts) - 1
        with mock.patch.object(maya, "choose", pick), mock.patch.object(maya, "intel_glm_cfg", return_value=False):
            self.assertEqual(maya.choose_intel_model(args(backend="intel"), {}), maya.QWEN4)
            self.assertEqual(len(rows), 3)                            # (Qwen4-35B-A3B computes on Intel now)
            self.assertEqual(rows[-1][0], "Qwen4-35B-A3B")
            with mock.patch.object(Q4S, "ENGINE_BACKENDS", ("cpu", "hip")):
                self.assertEqual(maya.choose_intel_model(args(backend="intel"), {}), maya.INTEL_GLM_QUANT)
                self.assertEqual(len(rows), 2)                        # (a build without the SYCL kernels: not offered)

    def test_two_gpus_not_yet(self):
        exe = self.root / "build-hip" / "maya-qwen4moe"
        twin = self.root / "build-cuda" / "maya-qwen4moe"
        twin.parent.mkdir(parents=True)
        twin.touch()
        cfg = {"exe": str(exe), "backend": "hip", "installer": {"family": "qwen4moe"}, "args": []}
        with mock.patch.object(MG, "nvidia_listed", return_value=True), mock.patch.object(MG, "windows",
                                                                                       return_value=False):
            self.assertEqual(MG.engine_of(cfg), "maya-qwen4moe")
            self.assertFalse(MG.auto_found(cfg))
            self.assertIn("not for Qwen4-35B-A3B yet", MG.why_not(cfg))
            got, out = said(MG.config_of, dict(cfg, mixed_gpus=True))
            self.assertIsNone(got)
            self.assertIn("not for Qwen4-35B-A3B yet", out)
            with mock.patch.dict(MG.READY, {"maya-qwen4moe": True}):   # (once its engine has the two-GPU run)
                self.assertTrue(MG.auto_found(cfg))
                self.assertIsNone(MG.why_not(cfg))
                self.assertIn("maya-qwen4moe", maya.mixed_targets())
        self.assertEqual(maya.mixed_family(cfg), "qwen4moe")
        self.assertNotIn("maya-qwen4moe", maya.mixed_targets())
        got, out = said(maya.set_mixed_gpus, cfg, "on")
        self.assertNotIn("mixed_gpus", cfg)                           # (nothing written for it yet)
        self.assertIn("not for Qwen4-35B-A3B yet", out)


# ---------------------------------------------------------------------------------------------------- the setup
class FakeInstall(TempDir):
    """set_up_qwen4moe from the PC check to the config, on tiny files that stand in for the quant's parts (their sizes
    and sha256 in the manifest are theirs): nothing downloaded, nothing built."""

    def setUp(self):
        super().setUp()
        self.models = self.root / "models"
        d = self.models / "Qwen4-35B-A3B"
        self.first = model_gguf(d / "UD-Q4_K_XL" / "Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf", split=(2, 3))
        table_gguf(d / "UD-Q4_K_XL" / "Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf", 1, 2)
        write_gguf(d / "mmproj-F16.gguf", [("general.architecture", "clip")], ["v.patch_embd.weight"])
        files = {}
        for f in sorted(d.rglob("*.gguf")):
            data = f.read_bytes()
            files[f.relative_to(d).as_posix()] = [len(data), hashlib.sha256(data).hexdigest()]
        files["UD-IQ1_S/Qwen4-35B-A3B-UD-IQ1_S-00001-of-00002.gguf"] = [10, "a" * 64]   # (listed, not there)
        files["UD-IQ1_S/Qwen4-35B-A3B-UD-IQ1_S-00002-of-00002.gguf"] = [20, "b" * 64]
        self.man = {"repo": REPO, "revision": REV, "license": "Apache-2.0", "files": files}
        self.d = d

    def run_setup(self, a, flags=frozenset({Q4S.MMPROJ_FLAG}), offer=None, pc=None, build="cpu cuda", direction=None):
        repo = self.root / "repo"
        fetched = self.fetched = []

        def fetch(key, models):                             # (the refusal direction: no download in a test)
            fetched.append((key, models))
            return direction
        repo.mkdir(exist_ok=True)
        exe = repo / "build" / "maya-qwen4moe"
        built = []

        def build_step(a_, pc_, llama, target="maya"):
            built.append((target, pc_.get("backend")))
            fake_engine(exe, build)
            return {"lib_dirs": []}

        def tokenizer(a_, d, first):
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
                mock.patch.object(Q4S, "load_manifest", return_value=self.man), \
                mock.patch.object(maya, "qwen4_tokenizer_step", tokenizer), \
                mock.patch.object(maya, "write_run_script", lambda p, port: p.with_name("run-" + p.stem + ".sh")), \
                mock.patch.object(maya, "offer_download", offer or mock.Mock(side_effect=AssertionError("download"))), \
                mock.patch.object(maya, "rotational", return_value=False), \
                mock.patch.object(maya, "fetch_ablate_direction", fetch):
            got, out = said(maya.set_up_qwen4moe, a, {})
        return got, out, built

    def test_the_refusal_direction(self):
        """Step 8 ends with the model's refusal direction (maya.ablate_step): loaded, off by default; without one in
        the repo the config has none."""
        got, out, _ = self.run_setup(args(models_dir=str(self.models)))
        self.assertEqual(self.fetched, [("qwen4moe", self.models.resolve())])
        cfg = json.loads(got.read_text(encoding="utf-8"))
        self.assertNotIn("ablate", cfg)
        self.assertNotIn("--ablate", cfg["args"])
        self.assertEqual(cfg["installer"]["ablate"], "none")       # (a setup again tries again)
        sys.path.insert(0, str(Path(maya.__file__).resolve().parent / "tools"))
        import ablate_fit as AF
        (self.models / "refusal-directions").mkdir(parents=True, exist_ok=True)
        f = AF.write_direction(self.models / "refusal-directions" / "Qwen4-35B-A3B-refusal-direction.gguf",
                               [1.0] * 16, "Qwen4-35B-A3B", "UD-Q4_K_XL", 20, 1.5)
        got, out, _ = self.run_setup(args(models_dir=str(self.models)), direction=f)
        cfg = json.loads(got.read_text(encoding="utf-8"))
        self.assertEqual(cfg["ablate"], {"file": str(f), "model": "Qwen4-35B-A3B", "fitted_on": "UD-Q4_K_XL"})
        ar = cfg["args"]
        self.assertEqual((ar[ar.index("--ablate") + 1], ar[ar.index("--ablate-default") + 1]), (str(f), "off"))
        self.assertEqual(cfg["installer"]["ablate"], "loaded")
        got, out, _ = self.run_setup(args(models_dir=str(self.models), ablation="off"), direction=f)
        self.assertNotIn("--ablate", json.loads(got.read_text(encoding="utf-8"))["args"])   # (--ablation off)

    def test_a_gguf_of_ones_own_gets_the_direction_only_at_the_models_size(self):
        self.assertEqual(maya.qwen4_hidden(self.first), None)         # (the stand-in has no embedding_length)
        own = write_gguf(self.root / "own" / "own.gguf", [("general.architecture", "qwen4exp"),
                                                          ("qwen4exp.embedding_length", 2048)], ["blk.0.hc_attn_norm.weight"])
        self.assertEqual(maya.qwen4_hidden(own), 2048)
        self.assertIsNone(maya.qwen4_hidden(self.root / "missing.gguf"))
        self.assertEqual(maya.QWEN4_HIDDEN, 2048)

    def test_the_whole_setup(self):
        got, out, built = self.run_setup(args(models_dir=str(self.models)))
        self.assertEqual(built, [("maya-qwen4moe", "cuda")])
        self.assertIsInstance(got, Path, out)
        self.assertEqual(got.name, "maya-qwen4-ud-q4_k_xl.json")      # (the suggested quant on a V100 32 GB)
        cfg = json.loads(got.read_text(encoding="utf-8"))
        ar = cfg["args"]
        self.assertEqual(ar[ar.index("--model") + 1], str(self.first))
        # pictures in a chat: the engine reads them in --serve (Q4S.SERVE_VISION), so the setup writes the projector
        # into the config and the start's line says the model reads pictures
        self.assertEqual(ar[ar.index("--mmproj") + 1], str(self.d / "mmproj-F16.gguf"))
        self.assertIn("pictures: ON - mmproj-F16.gguf", out)
        # the built engine's own answer (--backends): the CUDA backend, the Q8_0 cache, the card it runs on
        self.assertEqual(ar[ar.index("--backend") + 1], "cuda")
        self.assertEqual(ar[ar.index("--kv") + 1], "q8")
        self.assertEqual((cfg["backend"], cfg["gpu"]), ("cuda", [0]))
        self.assertIn("fit: resident", out)
        self.assertTrue((self.d / "UD-Q4_K_XL" / maya.VERIFIED).is_file())   # (every file's sha256 checked)

    def test_a_pc_with_no_gpu_sets_it_up_on_the_cpu(self):
        # (check_pc's cpu backend: its engine built with no GPU backend, MAYA_QWEN4MOE_ONLY)
        pc = {"backend": "cpu", "gpus": []}
        got, out, built = self.run_setup(args(models_dir=str(self.models)), pc=pc, build="cpu")
        self.assertEqual(built, [("maya-qwen4moe", "cpu")])
        self.assertIsInstance(got, Path, out)
        cfg = json.loads(got.read_text(encoding="utf-8"))
        ar = cfg["args"]
        self.assertNotIn("--backend", ar)                             # (the engine's default: the CPU)
        self.assertNotIn("--gpus", ar)
        self.assertEqual((cfg["backend"], cfg["gpu"]), ("cpu", []))
        self.assertEqual(ar[ar.index("--kv") + 1], "q8")
        self.assertIn("computed on the CPU", out)                     # (the fit line: the CPU computes it, from RAM)

    @unittest.skipIf(maya.WIN, "a stand-in engine is a shell script (POSIX only)")
    def test_a_build_without_the_gpu_backend_falls_back_to_the_cpu(self):
        # a CUDA PC, an engine built without one (another PC's, or a CPU-only build): the CPU, said
        got, out, _ = self.run_setup(args(models_dir=str(self.models)), build="cpu")
        self.assertIsInstance(got, Path, out)
        self.assertIn("computes on the CPU here: this build has no CUDA backend", out)
        ar = json.loads(got.read_text(encoding="utf-8"))["args"]
        self.assertNotIn("--backend", ar)
        self.assertEqual(ar[ar.index("--kv") + 1], "q8")

    def test_a_missing_file_is_offered_and_a_no_stops(self):
        offers = []

        def offer(a, what, folder, files, m):
            offers.append((what, folder, [f.name for f in files], m["download_gb"]))
            return False
        got, out, _ = self.run_setup(args(models_dir=str(self.models), qwen4moe_quant="ud-iq1_s"), offer=offer)
        self.assertIsNone(got)                                       # (nothing downloaded: no config)
        self.assertEqual(offers[0][1], self.d / "UD-IQ1_S")
        self.assertEqual(offers[0][2], ["Qwen4-35B-A3B-UD-IQ1_S-00001-of-00002.gguf",
                                        "Qwen4-35B-A3B-UD-IQ1_S-00002-of-00002.gguf"])

    def side_table(self) -> Path:
        """The manifest gains the quant's engram table as a file of its own from Maya's repo (its "side"), its bytes a
        one-tensor GGUF: the setup downloads that in place of the quant's table part.  The file's path in the model
        folder."""
        hub = "engram/Qwen4-35B-A3B-engram-IQ4_NL.gguf_file"
        name = hub.rpartition("/")[2]
        content = write_gguf(self.root / "src" / "table.gguf", [("general.architecture", "qwen4exp")],
                             ["per_layer_token_embd.weight"]).read_bytes()
        pin = [len(content), hashlib.sha256(content).hexdigest()]
        self.man["files"][hub] = list(pin)
        self.man["engram"] = {"folder": "engram", "files": {name: list(pin)}}
        self.man["side"] = {"repo": SIDE_REPO, "revision": SIDE_REV, "files": {hub: list(pin)}}
        self.table_bytes, self.table_name = content, name
        return self.d / hub

    def download_table(self, offers: list | None = None):
        """The download the setup offers for the table: its file written (the bytes of side_table())."""
        def offer(a, what, folder, files, m):
            if offers is not None:
                offers.append((what, folder, m["repo"], m["revision"], m["folder"], [f.name for f in files]))
            for f in files:
                f.parent.mkdir(parents=True, exist_ok=True)
                f.write_bytes(self.table_bytes)
            return True
        return offer

    def test_the_engram_table_comes_from_mayas_copy(self):
        """(a) + (b) a new install: the setup asks for the quant's parts without its table part, and for that table
        from Maya's own repo (the manifest's "side"); the config passes it to the engine as --ple, so the table part is
        never downloaded and the engine never looks for it"""
        part2 = self.d / "UD-Q4_K_XL" / "Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf"
        part2.unlink()                                              # (a new install has no table part)
        table = self.side_table()
        offers = []

        def offer(a, what, folder, files, m):
            self.assertEqual([f.name for f in files], [self.table_name])   # (the table alone: no part of the quant)
            return self.download_table(offers)(a, what, folder, files, m)
        got, out, _ = self.run_setup(args(models_dir=str(self.models), qwen4moe_quant="ud-q4_k_xl"), offer=offer,
                                     flags=frozenset({Q4S.PLE_FLAG, Q4S.MMPROJ_FLAG}))
        self.assertIsInstance(got, Path, out)
        cfg = json.loads(got.read_text(encoding="utf-8"))
        ar = cfg["args"]
        self.assertEqual(ar[ar.index("--ple") + 1], str(table))
        opened = Q4S.model_files(cfg)                                # (the part it stands in for is not opened)
        self.assertIn(self.first, opened)
        self.assertIn(table, opened)
        self.assertNotIn(part2, opened)
        self.assertFalse(part2.exists())                            # (not downloaded, not asked for)
        self.assertEqual(offers, [("the engram table", self.d / "engram", SIDE_REPO, SIDE_REV, "engram",
                                   [self.table_name])])
        self.assertIn("engram table: its own type from the repo's engram/ folder", out)

    def test_a_half_downloaded_table_part_is_removed(self):
        """(review) a table part an earlier setup left half downloaded is not resumed (the engram file stands in for
        it), and the engine opens it beside part 1 and fails on its truncated bytes: the setup removes it, so the
        config's --ple table and part 1 are all the engine opens"""
        part2 = self.d / "UD-Q4_K_XL" / "Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf"
        part2.write_bytes(part2.read_bytes()[:10])                  # (interrupted: its pin is the whole file)
        table = self.side_table()
        got, out, _ = self.run_setup(args(models_dir=str(self.models), qwen4moe_quant="ud-q4_k_xl"),
                                     offer=self.download_table(),
                                     flags=frozenset({Q4S.PLE_FLAG, Q4S.MMPROJ_FLAG}))
        self.assertIsInstance(got, Path, out)
        self.assertFalse(part2.exists())                            # (removed: its bytes are the engram file's)
        self.assertIn("interrupted download of the quant's own table file", out)
        cfg = json.loads(got.read_text(encoding="utf-8"))
        ar = cfg["args"]
        self.assertEqual(ar[ar.index("--ple") + 1], str(table))
        opened = Q4S.model_files(cfg)
        self.assertIn(table, opened)
        self.assertNotIn(part2, opened)

    def test_not_enough_disk_is_said_before_any_download(self):
        with mock.patch.object(maya.shutil, "disk_usage", return_value=SimpleNamespace(free=10)):
            got, out, _ = self.run_setup(args(models_dir=str(self.models), qwen4moe_quant="ud-iq1_s"))
        self.assertIsInstance(got, SystemExit)
        self.assertIn("not enough free space", out)

    def test_a_folder_of_the_users_own(self):
        own = self.root / "mine"
        model_gguf(own / "my-qwen4.gguf")
        got, out, _ = self.run_setup(args(model_dir=str(own)), flags=frozenset())
        self.assertEqual(got.name, "maya-qwen4.json")
        cfg = json.loads(got.read_text(encoding="utf-8"))
        self.assertEqual(cfg["args"][cfg["args"].index("--model") + 1], str(own / "my-qwen4.gguf"))
        self.assertIn("your own file", out)
        self.assertIn("this engine reads no pictures yet", out)
        # a folder unsloth's download filled is that quant, sha256-checked as a download is
        got, out, _ = self.run_setup(args(model_dir=str(self.d)))
        self.assertEqual(got.name, "maya-qwen4-ud-q4_k_xl.json")

    def test_intel_text_only_without_drafting(self):
        pc = {"backend": "intel", "gpus": [{"index": 0, "vram_gb": 12.0}]}
        got, out, _ = self.run_setup(args(models_dir=str(self.models), backend="intel"), pc=pc)
        cfg = json.loads(got.read_text(encoding="utf-8"))
        self.assertEqual(cfg["args"][cfg["args"].index("--drafting") + 1], "off")
        self.assertNotIn("--mmproj", cfg["args"])
        self.assertEqual(cfg["env"]["ONEAPI_DEVICE_SELECTOR"], "level_zero:gpu")

    def test_the_check_preview(self):
        with mock.patch.object(maya, "mem_gb", return_value=(64.0, 60.0)), \
                mock.patch.object(Q4S, "load_manifest", return_value=real_manifest()):
            _, out = said(maya.qwen4_check_preview, args(), {"backend": "cuda", "gpus": [{"vram_gb": 32.0}]})
        self.assertIn("suggested Qwen4-35B-A3B · UD-Q5_K_XL", out)   # (D7 at the Q8_0 cache: one size up)
        self.assertIn("resident, the fastest", out)                 # (the verdict names the mode)


# ---------------------------------------------------------------------------------------------------- the tokenizer
class Tokenizer(TempDir):
    """Step 6 (Q4S.tokenizer, maya.qwen4_tokenizer_step): serve/qwen4_tokenizer.py's reading of the GGUF stood in for;
    the chat template's precedence and when the folder is written again."""

    def setUp(self):
        super().setUp()
        self.d = self.root / "Qwen4-35B-A3B"
        self.first = model_gguf(self.d / "UD-Q4_K_XL" / "Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf", split=(2, 3))
        self.read = []

    def fake(self, embedded):
        test = self

        class FakeTok:
            chat_template, pre, n_vocab = embedded, "qwen4", 7

            @classmethod
            def from_gguf(cls, path):
                test.read.append(Path(path))
                return cls()

        def write(tok, out):
            out = Path(out)
            out.mkdir(parents=True, exist_ok=True)
            for name in ("vocab.json", "tokenizer.json"):
                (out / name).write_text("{}", encoding="utf-8")
            if tok.chat_template:
                (out / "chat_template.jinja").write_text(tok.chat_template, encoding="utf-8")
            return out
        import serve.qwen4_tokenizer as QT
        return mock.patch.multiple(QT, Qwen4Tokenizer=FakeTok, write_pack_dir=write)

    def step(self, embedded="{{ the GGUF's }}", **kw):
        with self.fake(embedded):
            got, out = said(maya.qwen4_tokenizer_step, args(**kw), self.d, self.first)
        return got, out

    def test_the_templates_precedence(self):
        tdir, out = self.step()
        self.assertEqual(tdir, self.d / "maya-qwen4moe" / "tokenizer")
        self.assertEqual((tdir / "chat_template.jinja").read_text(encoding="utf-8"), "{{ the GGUF's }}")
        self.assertIn("the GGUF's own chat template", out)
        (self.first.parent / "chat_template.jinja").write_text("{{ mine }}", encoding="utf-8")
        tdir, out = self.step()                                        # (one beside the model: it wins, written)
        self.assertEqual((tdir / "chat_template.jinja").read_text(encoding="utf-8"), "{{ mine }}")
        self.assertIn("beside the model", out)
        (self.first.parent / "chat_template.jinja").unlink()
        tdir, out = self.step(embedded=None)                           # (none in the GGUF: the repo's)
        self.assertEqual((tdir / "chat_template.jinja").read_text(encoding="utf-8"),
                         Q4S.TEMPLATE.read_text(encoding="utf-8"))
        self.assertIn("the GGUF has none", out)

    def test_written_again_only_when_something_changed(self):
        self.step()
        self.assertEqual(len(self.read), 1)
        _, out = self.step()
        self.assertEqual(len(self.read), 1)                            # (the same GGUF, template and code: kept)
        self.assertIn("already written", out)
        self.step(repack=True)                                         # (--repack: always)
        self.assertEqual(len(self.read), 2)
        (self.d / "chat_template.jinja").write_text("{{ new }}", encoding="utf-8")
        self.step()                                                    # (a template put beside it since)
        self.assertEqual(len(self.read), 3)
        with mock.patch.object(Q4S, "tokenizer_hash", return_value="changed"):
            with self.fake("{{ the GGUF's }}"):
                said(maya.qwen4_tokenizer_step, args(), self.d, self.first)
        self.assertEqual(len(self.read), 4)                            # (the tokenizer's code changed)

    def test_a_gguf_without_a_tokenizer(self):
        import serve.qwen4_tokenizer as QT
        with mock.patch.object(QT.Qwen4Tokenizer, "from_gguf", side_effect=ValueError("no tokenizer in this GGUF")):
            got, out = said(maya.qwen4_tokenizer_step, args(), self.d, self.first)
        self.assertIsInstance(got, SystemExit)
        self.assertIn("the tokenizer could not be read", out)


# ---------------------------------------------------------------------------------------------------- --check
class Check(TempDir):
    def check(self, *argv, man=None):
        seen = []

        def pc(a, family, **k):
            seen.append(family)
            return {"backend": "cuda", "gpus": [{"index": 0, "vram_gb": 32.0}]}
        with mock.patch.object(maya, "configs", return_value=[]), mock.patch.dict(os.environ, MAYA_SH="1"), \
                mock.patch.object(sys, "argv", ["maya.py", "--check", *argv]), \
                mock.patch.object(maya.S, "gpus", return_value=[{"index": 0, "arch": "70", "vram_gb": 32.0}]), \
                mock.patch.object(maya.S, "amd_gpus", return_value=[]), \
                mock.patch.object(maya, "apple_silicon", return_value=False), \
                mock.patch.object(maya, "check_pc", pc), mock.patch.object(maya, "mem_gb", return_value=(64.0, 60.0)), \
                mock.patch.object(Q4S, "load_manifest", return_value=real_manifest() if man is None else man):
            got, out = said(maya.main)
        return got, out, seen

    def test_a_folder_that_holds_it(self):
        d = self.root / "q4"
        model_gguf(d / "Qwen4-35B-A3B-UD-IQ1_S-00001-of-00002.gguf", split=(2, 3))
        table_gguf(d / "Qwen4-35B-A3B-UD-IQ1_S-00002-of-00002.gguf", 1, 2)
        got, out, seen = self.check("--model-dir", str(d))
        self.assertEqual((got, seen), (0, ["qwen4moe"]))
        self.assertIn("suggested Qwen4-35B-A3B · UD-Q5_K_XL", out)   # (plan D7 on one 32 GB GPU, the Q8_0 cache)
        quoted = subprocess.list2cmdline([str(d)]) if maya.WIN else shlex.quote(str(d))   # (the platform's quoting)
        self.assertIn(f"--model qwen4 --model-dir {quoted} to set it up", out)

    @unittest.skipIf(maya.WIN, "a stand-in engine is a shell script (POSIX only)")
    def test_named(self):
        got, out, seen = self.check("--model", "qwen4-ud-q8_k_xl")
        self.assertEqual((got, seen), (0, ["qwen4moe"]))
        self.assertIn("--model qwen4-ud-q8_k_xl to set it up", out)
        self.assertIn("UD-Q8_K_XL (asked for): its main file 40.5 GB; hybrid, experts read from RAM every token", out)
        self.assertIn("at 128K", out)                      # (the default context)
        self.assertNotIn("computes on the CPU", out)        # (the build the setup makes on this PC carries CUDA)
        with mock.patch.object(maya, "QWEN4_EXE", fake_engine(self.root / "b" / "maya-qwen4moe", "cpu")):
            got, out, _ = self.check("--model", "qwen4-ud-q8_k_xl")
        self.assertIn("will compute on the CPU here: this build has no CUDA backend", out)


# ---------------------------------------------------------------------------------------------------- EXL3
# needmorevramog's EXL3 quant, as tools/qwen4/download.json pins it ("exl3": its repo, commit, files and byte figures),
# grafted onto the fake manifest of unsloth's repo; tools/test_qwen4moe_download.py checks the figures themselves
EXL3_NAME, EXL3_KEY, EXL3_ID = "EXL3-4.0bpw", "exl3-4.0bpw", "qwen4-exl3-4.0bpw"
EXL3_REPO = "needmorevramog/Qwen4-35B-A3B-exl3-4.0bpw"
EXL3_REV = "7ac74e663d5610e82ac2de2d77b87141f8d0ef12"
REAL_EXL3 = json.loads(Q4S.MANIFEST.read_text(encoding="utf-8"))["exl3"]
EXL3_MAIN = ("model-00001-of-00003.safetensors", "model-00002-of-00003.safetensors",
             "model-00003-of-00003.safetensors")


def exl3_manifest(entry: dict | None = None) -> dict:
    """unsloth's repo (real_manifest) and the EXL3 quant ("exl3"): the real record, or `entry`."""
    return {**real_manifest(), "exl3": {"quants": {EXL3_NAME: json.loads(json.dumps(
        entry if entry is not None else REAL_EXL3["quants"][EXL3_NAME]))}}}


def exl3_config_json(bits=4.0, model_type="qwen4_moe", layers=40, experts=256, method="exl3") -> dict:
    """An EXL3 folder's config.json as exllamav3 writes Qwen4-35B-A3B's (the keys the setup reads)."""
    return {"model_type": model_type, "text_config": {"num_hidden_layers": layers, "num_experts": experts,
                                                      "max_position_embeddings": 1048576},
            "quantization_config": {"quant_method": method, "bits": bits, "head_bits": 8}}


def write_exl3(folder: Path, bits=4.0, **kw) -> Path:
    """A stand-in EXL3 folder: its config.json and the files the engine reads, a few bytes each (a tiny model:
    TINY_EXL3's sizes)."""
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "config.json").write_text(json.dumps(exl3_config_json(bits, **kw)), encoding="utf-8")
    for name, size in TINY_EXL3.items():
        if name != "config.json":
            (folder / name).write_bytes(name.encode()[:1] * size)
    (folder / "model.safetensors.index.json").write_text(json.dumps(
        {"weight_map": {f"t{i}": n for i, n in enumerate(EXL3_MAIN)}}), encoding="utf-8")
    return folder


# a tiny EXL3 quant whose byte figures add up: 40 layers of 256 + 10 bytes, the MTP block 256 + 10, the token
# embedding 100, the head 50, the vision tower 30, the headers 14 - 11,100 bytes in three model files
TINY_EXL3 = {"tokenizer.json": 5, "tokenizer_config.json": 6, "chat_template.jinja": 7,
             EXL3_MAIN[0]: 4000, EXL3_MAIN[1]: 4000, EXL3_MAIN[2]: 3100, "ngram_embedding.safetensors": 900,
             "README.md": 3}


def tiny_exl3_entry(folder: Path) -> dict:
    """The manifest's record of the stand-in folder's files (their sizes and sha256), with figures that add up."""
    files = {}
    for f in sorted(folder.iterdir()):
        if f.is_file() and f.name != maya.VERIFIED:
            data = f.read_bytes()
            files[f.name] = [len(data), hashlib.sha256(data).hexdigest()]
    return {"key": EXL3_KEY, "repo": EXL3_REPO, "revision": EXL3_REV, "folder": EXL3_NAME, "bits": 4.0,
            "main": list(EXL3_MAIN), "ngram": "ngram_embedding.safetensors",
            "not_downloaded": {"README.md": "the model card"}, "files": files,
            "bytes": {"routed_experts": 40 * 256, "trunk_other": 400, "mtp_experts": 256, "mtp_rest": 10,
                      "token_embd": 100, "output": 50, "vision": 30, "headers": 14},
            "layers": [[256, 10]] * 40}


class Exl3(TempDir):
    """needmorevramog's EXL3 quant of Qwen4-35B-A3B: an option beside unsloth's GGUFs, read in place from its folder."""

    man = exl3_manifest()

    def test_offered_beside_the_ggufs_never_suggested(self):
        self.assertEqual(Q4S.exl3_listed(self.man), [EXL3_NAME])
        self.assertEqual(Q4S.listed(self.man), list(Q4S.OFFERED))              # (unsloth's, as before)
        self.assertEqual(Q4S.choices(self.man), [*Q4S.OFFERED, EXL3_NAME])     # (the picker's and the page's rows)
        self.assertIn(EXL3_ID, Q4S.ids())
        for vrams, ram in (([32.0], 64), ([24.0], 64), ([16.0], 64), ([12.0], 32), ([8.0], 16), ([], 64),
                           ([32.0, 32.0], 128), ([4.0], 4)):
            self.assertIn(Q4S.suggested(self.man, vrams, ram), Q4S.OFFERED, (vrams, ram))
        self.assertEqual(Q4S.suggested(self.man, [32.0], 64), "UD-Q5_K_XL")    # (as without it)
        self.assertEqual(Q4S.DEFAULT_QUANT, "UD-Q4_K_XL")
        self.assertEqual(Q4S.choices(real_manifest()), list(Q4S.OFFERED))     # (no "exl3": no row)
        e = REAL_EXL3["quants"][EXL3_NAME]
        for bad in (dict(e, revision="main"), dict(e, repo=""),               # (not pinned to a commit: not offered)
                    dict(e, files={k: v for k, v in e["files"].items() if k != EXL3_MAIN[1]}),   # (a file not pinned)
                    dict(e, files={k: v for k, v in e["files"].items() if k != "tokenizer.json"}),
                    dict(e, not_downloaded={"ngram_embedding.safetensors": "x"})):   # (the table left out)
            self.assertEqual(Q4S.choices(exl3_manifest(bad)), list(Q4S.OFFERED))

    def test_its_names(self):
        a = args(model=EXL3_ID)
        self.assertIsNone(maya.model_option(a))
        self.assertEqual((a.model, a.qwen4moe_quant), (maya.QWEN4, EXL3_KEY))
        self.assertEqual(maya.choose_family(a, {}), "qwen4moe")
        for given in ("EXL3-4.0bpw", "exl3-4.0bpw", "qwen4-exl3-4.0bpw"):     # (--qwen4moe-quant: any of its names)
            a = args(qwen4moe_quant=given)
            self.assertIsNone(maya.model_option(a), given)
            self.assertEqual(a.qwen4moe_quant, EXL3_KEY)
        self.assertIn("EXL3-4.0bpw", maya.model_option(args(qwen4moe_quant="EXL3-9.9bpw")))   # (the list said)
        self.assertEqual(maya.model_option(args(model="needmorevramog/Qwen4-35B-A3B-exl3-4.0bpw")), None)
        self.assertEqual((Q4S.setup_id(EXL3_KEY), Q4S.config_stem(EXL3_KEY), Q4S.name_of(EXL3_KEY)),
                         (EXL3_ID, "maya-qwen4-exl3-4.0bpw", EXL3_NAME))
        self.assertEqual(Q4S.shown(EXL3_KEY, 30.95), "Qwen4-35B-A3B · EXL3 4.0 bpw (31 GB)")
        self.assertEqual(Q4S.made_by(self.man, EXL3_KEY), "needmorevramog's EXL3 quant")
        self.assertEqual(Q4S.made_by(self.man, "ud-q4_k_xl"), "unsloth's GGUF quant")
        with mock.patch.object(maya, "choose", lambda q, i, o, d, y, *x: d):  # (the picker: suggested by default)
            self.assertEqual(maya.qwen4_choose_quant(args(), {}, self.man, [32.0], 64, 32768), "ud-q5_k_xl")
            self.assertEqual(maya.qwen4_choose_quant(args(qwen4moe_quant=EXL3_KEY), {}, self.man, [32.0], 64, 32768),
                             EXL3_KEY)
            prev = {"installer": {"family": "qwen4moe", "qwen4moe_quant": EXL3_KEY}, "exe": "maya-qwen4moe"}
            self.assertEqual(maya.qwen4_choose_quant(args(), prev, self.man, [32.0], 64, 32768), EXL3_KEY)
        rows = []
        with mock.patch.object(maya, "choose", lambda q, i, o, d, y, *x: rows.extend(o) or d):
            maya.qwen4_choose_quant(args(), {}, self.man, [32.0], 64, 32768)
        self.assertEqual(len(rows), 23)
        name, mark, note = rows[-1]
        self.assertEqual((name, mark), ("Qwen4-35B-A3B · EXL3 4.0 bpw", None))
        self.assertIn("main file 20.3 GB, its engram table 10.6 GB (in RAM); runs on the GPU at 32K; 31 GB to "
                      "download (needmorevramog's EXL3 quant)", note)
        self.assertIn("main file 24.7 GB, its engram table 11.5 GB (in RAM)", dict((r[0], r[2]) for r in rows)[
            "Qwen4-35B-A3B · UD-Q4_K_XL"])                                    # (the GGUFs' rows as before)
        with mock.patch.object(Q4S, "load_manifest", return_value=self.man):
            about = maya.qwen4_about()
        self.assertIn("UD-IQ1_S 21 GB to UD-Q8_K_XL 62 GB), the one that fits this PC suggested, and "
                      "needmorevramog's EXL3 4.0 bpw quant (31 GB)", about)

    @PICTURES
    def test_its_files_and_where_they_go(self):
        p = Q4S.plan(self.man, EXL3_KEY, self.root, engine_flags=ALL_FLAGS)
        home = self.root / EXL3_NAME
        self.assertTrue(p["exl3"])
        self.assertEqual((p["name"], p["key"], p["first"]), (EXL3_NAME, EXL3_KEY, home))
        self.assertEqual((p["table"], p["mtp"], p["skipped"], p["table_type"]), (None, None, None, None))
        parts = [w for w in p["wants"] if w.role == "part"]
        files = REAL_EXL3["quants"][EXL3_NAME]["files"]
        self.assertEqual(sorted(w.hub for w in parts), sorted(set(files) - {"README.md"}))   # (the card: not needed)
        self.assertEqual({w.local for w in parts}, {home / w.hub for w in parts})
        self.assertEqual({(w.pin.repo, w.pin.revision) for w in parts}, {(EXL3_REPO, EXL3_REV)})
        self.assertEqual(p["mmproj"].local, self.root / "mmproj-F16.gguf")    # (the GGUFs' projector, shared)
        self.assertEqual(p["wants"][-1], p["mmproj"])
        self.assertAlmostEqual(Q4S.main_gb(self.man, EXL3_NAME), 20.310985151)
        self.assertAlmostEqual(Q4S.table_gb(self.man, EXL3_NAME), 10.56026204)
        self.assertAlmostEqual(Q4S.download_gb(self.man, EXL3_NAME), sum(w.pin.size for w in parts) / 1e9)
        self.assertEqual(Q4S.need_bytes(p), sum(w.pin.size for w in parts) + EXTRA["mmproj-F16.gguf"])
        gs = Q4S.groups(p, "about")
        self.assertEqual([g[0] for g in gs], [home, self.root])                # (its repo's root, mirrored; the projector)
        folder, got, m = gs[0]
        self.assertEqual((m["repo"], m["revision"], m["folder"]), (EXL3_REPO, EXL3_REV, ""))
        self.assertEqual(sorted(f.name for f in got), sorted(set(files) - {"README.md"}))
        self.assertEqual(m["sha256"]["ngram_embedding.safetensors"], files["ngram_embedding.safetensors"][1])
        self.assertAlmostEqual(m["also_gb"], EXTRA["mmproj-F16.gguf"] / 1e9)
        # the GGUFs' options do not apply: said, left out
        q = Q4S.plan(self.man, EXL3_KEY, self.root, table="Q8_0", mtp="q8", engine_flags=ALL_FLAGS)
        self.assertEqual((q["table"], q["mtp"]), (None, None))
        self.assertTrue(any("ngram_embedding.safetensors" in n for n in q["notes"]), q["notes"])
        self.assertTrue(any("MTP block in its own files" in n for n in q["notes"]), q["notes"])
        with self.assertRaises(Q4S.Refused):
            Q4S.plan(self.man, EXL3_KEY, self.root, table="Q4_K", engine_flags=ALL_FLAGS)
        self.assertIsNone(Q4S.plan(self.man, EXL3_KEY, self.root, vision="off", engine_flags=ALL_FLAGS)["mmproj"])
        intel = Q4S.plan(self.man, EXL3_KEY, self.root, backend="intel", engine_flags=ALL_FLAGS)
        self.assertIsNone(intel["mmproj"])
        self.assertTrue(any("Intel" in n for n in intel["notes"]))
        with self.assertRaises(Q4S.Refused):                                   # (no "exl3" in the manifest)
            Q4S.plan(real_manifest(), EXL3_KEY, self.root, engine_flags=ALL_FLAGS)

    def test_the_config_reads_its_folder(self):
        home = write_exl3(self.root / "Qwen4-35B-A3B" / EXL3_NAME)
        mmproj = self.root / "Qwen4-35B-A3B" / "mmproj-F16.gguf"
        cal = Q4S.cal_path(self.root / "Qwen4-35B-A3B", EXL3_KEY)
        self.assertEqual(cal.name, "qwen4moe-calibration-exl3-4.0bpw.txt")
        ar = Q4S.engine_args(home, 131072, "q8", 1, "auto", cal, mmproj=mmproj, backend="cuda")
        self.assertEqual(ar, ["--serve", "--model", str(home), "--max-context", "131072", "--kv", "q8", "--backend",
                              "cuda", "--drafting", "auto", "--mmproj", str(mmproj), "--cal-file", str(cal)])
        cfg = {"args": ar, "installer": Q4S.installer(EXL3_KEY, EXL3_NAME, "auto", None, "builtin", "F16")}
        self.assertEqual(Q4S.model_files(cfg), [home, home / "config.json", home / "tokenizer.json",
                                                home / "tokenizer_config.json", *(home / n for n in EXL3_MAIN),
                                                home / "ngram_embedding.safetensors", mmproj])
        self.assertEqual(Q4S.config_key(cfg), EXL3_KEY)
        self.assertIn("reads the EXL3 files in place", Q4S.load_line(cfg)[0])
        self.assertIn("reads the GGUF files in place", Q4S.load_line({"args": ["--model", str(home / "x.gguf")]})[0])
        # what the engine measured is kept under the folder's name with no size (its calibration key, q4_cal.cpp)
        self.assertEqual(Q4S.cal_store.model_key(home), f"{EXL3_NAME}:0")

    def test_the_fit(self):
        v = lambda vrams, ram, key=EXL3_KEY, **kw: Q4S.fit_verdict(key, vrams, ram, 131072, man=self.man, **kw)  # noqa
        self.assertEqual(v([32.0], 64)["mode"], "gpu")
        one = v([24.0], 64)
        self.assertEqual(one["mode"], "gpu")                                  # (20.3 GB of weights on a 24 GB card)
        self.assertEqual(v([24.0], 64, key="ud-q4_k_xl")["mode"], "gpu+ram")   # (UD-Q4_K_XL's 24.7 GB: not whole)
        self.assertGreater(one["cache_gb"], 0)
        self.assertEqual(v([16.0], 64)["mode"], "gpu+ram")
        self.assertEqual(v([], 64)["mode"], "cpu")
        self.assertEqual(v([118.0], 128, unified=True, ram_total_gb=128)["mode"], "unified")
        self.assertEqual(v([8.0], 16)["mode"], "drive")                       # (never refused as too big)
        with mock.patch.object(Q4S, "load_manifest", return_value=self.man):   # (no manifest handed in: read)
            self.assertEqual(Q4S.fit_verdict(EXL3_KEY, [32.0], 64, 131072)["mode"], "gpu")
            self.assertIn("GB cache, resident", Q4S.context_notes([32.0], 64, EXL3_KEY)[131072])
        f = Q4S.exl3_facts(self.man, EXL3_NAME)
        b = REAL_EXL3["quants"][EXL3_NAME]["bytes"]
        self.assertEqual(f["main_bytes"], 20310985151)                        # (the three model files: conservative)
        self.assertEqual(f["output"], b["output"] + b["vision"] + b["headers"])   # (counted on the GPU)
        self.assertEqual((f["token_embd"], f["engram_bytes"]), ([b["token_embd"], "BF16"], 10560262040))
        self.assertEqual(sum(x + o for x, o in f["layers"]) + sum(f["mtp"]) + f["token_embd"][0] + f["output"],
                         f["main_bytes"])
        import qwen4moe_fit as QF
        self.assertNotIn(EXL3_NAME, QF.load_table()["quants"])                # (the planner's own table: GGUFs only)
        self.assertIn(EXL3_NAME, Q4S.fit_table(self.man)["quants"])
        e = REAL_EXL3["quants"][EXL3_NAME]
        for bad in (dict(e, bytes=dict(b, vision=b["vision"] + 1)), {k: v for k, v in e.items() if k != "layers"}):
            man = exl3_manifest(bad)                                           # (figures that do not add up: no row)
            self.assertIsNone(Q4S.exl3_facts(man, EXL3_NAME))
            got = Q4S.fit_verdict(EXL3_KEY, [32.0], 64, 131072, man=man)
            self.assertIsNone(got["mode"])
            self.assertGreater(got["cache_gb"], 0)

    def test_its_folder_is_found(self):
        mine = write_exl3(self.root / "mine")                                 # (--model-dir: the EXL3 folder itself)
        self.assertIsNone(Q4S.exl3_problem(mine))
        self.assertEqual(Q4S.exl3_bits(mine), 4.0)
        self.assertEqual(Q4S.exl3_trained_context(mine), 1048576)
        self.assertEqual(Q4S.find_quant(self.man, mine), EXL3_NAME)
        self.assertEqual(Q4S.exl3_home(mine, EXL3_NAME, self.man), mine)
        self.assertEqual(Q4S.plan(self.man, EXL3_KEY, mine)["first"], mine)
        model = self.root / "Qwen4-35B-A3B"                                    # (the setup's model folder)
        write_exl3(model / EXL3_NAME)
        self.assertEqual(Q4S.find_quant(self.man, model), EXL3_NAME)
        self.assertEqual(Q4S.exl3_home(model, EXL3_NAME, self.man), model / EXL3_NAME)
        other = self.root / "other"                                            # (under another name, a level down)
        write_exl3(other / "Qwen4-35B-A3B-exl3-4.0bpw")
        self.assertEqual(Q4S.find_quant(self.man, other), EXL3_NAME)
        self.assertEqual(Q4S.exl3_home(other, EXL3_NAME, self.man), other / "Qwen4-35B-A3B-exl3-4.0bpw")
        self.assertEqual(Q4S.exl3_home(self.root / "new", EXL3_NAME, self.man), self.root / "new" / EXL3_NAME)
        three = write_exl3(self.root / "three", bits=3.0)                      # (another EXL3 of it: not this quant)
        self.assertIsNone(Q4S.find_quant(self.man, three))
        self.assertEqual(Q4S.exl3_folder(three), three)
        self.assertIsNone(Q4S.find_quant(exl3_manifest({}), mine))             # (not in the manifest: not found)
        glm = write_exl3(self.root / "glm", model_type="glm5_next")
        self.assertIn("another model", Q4S.exl3_problem(glm))
        self.assertIsNone(Q4S.exl3_folder(glm))
        plain = write_exl3(self.root / "plain", method="gptq")
        self.assertIn("no EXL3 model", Q4S.exl3_problem(plain))
        self.assertIsNone(Q4S.exl3_folder(self.root / "nothere"))
        # the routing: --model-dir with the EXL3 folder goes to qwen4moe (as a folder with its GGUF does)
        got, out = said(maya.choose_family, args(model_dir=str(mine)), {})
        self.assertEqual(got, "qwen4moe", out)
        self.assertIn("in EXL3 (4.0 bpw)", out)
        self.assertEqual(said(maya.choose_family, args(model_dir=str(model)), {})[0], "qwen4moe")
        self.assertEqual(said(maya.choose_family, args(model_dir=str(three)), {})[0], "qwen4moe")
        self.assertNotEqual(said(maya.choose_family, args(model_dir=str(glm), yes=True), {})[0], "qwen4moe")

    def tok(self, embedded="{{ the folder's own }}"):
        """serve/qwen4_tokenizer.py stood in for: from_hf_dir reads an EXL3 folder (the files it was given kept)."""
        read = self.read = []

        class FakeTok:
            chat_template, pre, n_vocab = embedded, "qwen4", 7

            @classmethod
            def from_hf_dir(cls, path):
                read.append(Path(path))
                return cls()

            @classmethod
            def from_gguf(cls, path):
                raise AssertionError("an EXL3 folder is no GGUF")

        def write(tok, out):
            out = Path(out)
            out.mkdir(parents=True, exist_ok=True)
            for name in ("vocab.json", "tokenizer.json"):
                (out / name).write_text("{}", encoding="utf-8")
            if tok.chat_template:
                (out / "chat_template.jinja").write_text(tok.chat_template, encoding="utf-8")
            return out
        import serve.qwen4_tokenizer as QT
        return mock.patch.multiple(QT, Qwen4Tokenizer=FakeTok, write_pack_dir=write)

    def test_its_tokenizer(self):
        """Step 6 on an EXL3 folder: its tokenizer.json read (from_hf_dir), the GGUFs' chat template (the one the server
        is checked with) rather than the folder's own, one put beside the model first; written again when its
        tokenizer files change."""
        d = self.root / "Qwen4-35B-A3B"
        home = write_exl3(d / EXL3_NAME)
        with self.tok():
            tdir, out = said(maya.qwen4_tokenizer_step, args(), d, home)
        self.assertEqual(tdir, d / "maya-qwen4moe" / "tokenizer")
        self.assertEqual(self.read, [home])
        self.assertEqual((tdir / "chat_template.jinja").read_text(encoding="utf-8"),
                         Q4S.TEMPLATE.read_text(encoding="utf-8"))
        self.assertIn("the chat template unsloth's GGUFs carry", out)
        self.assertIn("the EXL3 folder's own differs", out)
        with self.tok():
            _, out = said(maya.qwen4_tokenizer_step, args(), d, home)
        self.assertEqual(self.read, [])                                       # (nothing changed: kept)
        self.assertIn("already written", out)
        (home / "tokenizer_config.json").write_text("{ changed }", encoding="utf-8")
        with self.tok():
            said(maya.qwen4_tokenizer_step, args(), d, home)
        self.assertEqual(self.read, [home])                                   # (its tokenizer files changed)
        (d / "chat_template.jinja").write_text("{{ mine }}", encoding="utf-8")
        with self.tok():
            tdir, out = said(maya.qwen4_tokenizer_step, args(), d, home)      # (one beside the model wins)
        self.assertEqual((tdir / "chat_template.jinja").read_text(encoding="utf-8"), "{{ mine }}")
        self.assertIn("beside the model", out)
        mine = write_exl3(self.root / "mine")                                 # (--model-dir: the EXL3 folder itself -
        with self.tok():                                                      #  its own template is not "beside" it)
            tdir, out = said(maya.qwen4_tokenizer_step, args(), mine, mine)
        self.assertEqual(tdir, mine / "maya-qwen4moe" / "tokenizer")
        self.assertEqual((tdir / "chat_template.jinja").read_text(encoding="utf-8"),
                         Q4S.TEMPLATE.read_text(encoding="utf-8"))

    def install(self):
        """A model folder the setup filled with the EXL3 quant (a stand-in: tiny files whose sizes and sha256 the
        manifest pins) and the projector; FakeInstall's run_setup with this manifest."""
        self.models = self.root / "models"
        self.d = self.models / "Qwen4-35B-A3B"
        self.home = write_exl3(self.d / EXL3_NAME)
        mmproj = write_gguf(self.d / "mmproj-F16.gguf", [("general.architecture", "clip")], ["v.patch_embd.weight"])
        self.man = real_manifest()
        data = mmproj.read_bytes()
        self.man["files"]["mmproj-F16.gguf"] = [len(data), hashlib.sha256(data).hexdigest()]
        self.man["exl3"] = {"quants": {EXL3_NAME: tiny_exl3_entry(self.home)}}

    def run_setup(self, a, **kw):
        return FakeInstall.run_setup(self, a, **kw)

    def test_the_whole_setup(self):
        self.install()
        got, out, built = self.run_setup(args(models_dir=str(self.models), qwen4moe_quant=EXL3_KEY))
        self.assertEqual(built, [("maya-qwen4moe", "cuda")])
        self.assertIsInstance(got, Path, out)
        self.assertEqual(got.name, "maya-qwen4-exl3-4.0bpw.json")
        cfg = json.loads(got.read_text(encoding="utf-8"))
        ar = cfg["args"]
        self.assertEqual(ar[ar.index("--model") + 1], str(self.home))         # (its folder, read in place)
        for flag in ("--ple", "--mtp"):                                        # (its own table and MTP block)
            self.assertNotIn(flag, ar)
        self.assertEqual(ar[ar.index("--mmproj") + 1], str(self.d / "mmproj-F16.gguf"))
        self.assertEqual(ar[ar.index("--cal-file") + 1], str(self.d / "maya-qwen4moe" /
                                                               "qwen4moe-calibration-exl3-4.0bpw.txt"))
        inst = cfg["installer"]
        self.assertEqual((inst["quant"], inst["qwen4moe_quant"], inst["model_dir"]), (EXL3_NAME, EXL3_KEY, str(self.d)))
        self.assertEqual((Q.config_key(cfg), Q.config_label(cfg)), (EXL3_KEY, "Qwen4-35B-A3B · EXL3 4.0 bpw"))
        self.assertIn("needmorevramog's EXL3 quant", out)
        self.assertIn("engram table: its own (ngram_embedding.safetensors); MTP: the MTP block of its model files", out)
        self.assertIn("fit: resident", out)
        self.assertTrue((self.home / maya.VERIFIED).is_file())               # (every file's sha256 checked)
        self.assertEqual((self.home / "README.md").read_bytes(), b"R" * 3)    # (the card: not touched)
        # the user's own copy of the folder (--model-dir: the EXL3 folder itself): found, used in place - the
        # projector beside its files there
        (self.home / "mmproj-F16.gguf").write_bytes((self.d / "mmproj-F16.gguf").read_bytes())
        got, out, _ = self.run_setup(args(model_dir=str(self.home)))
        self.assertIsInstance(got, Path, out)
        ar = json.loads(got.read_text(encoding="utf-8"))["args"]
        self.assertEqual(ar[ar.index("--model") + 1], str(self.home))
        self.assertEqual(ar[ar.index("--mmproj") + 1], str(self.home / "mmproj-F16.gguf"))
        # another EXL3 of the model: said, not set up as this one
        three = write_exl3(self.root / "three", bits=3.0)
        got, out, _ = self.run_setup(args(model_dir=str(three)))
        self.assertIsInstance(got, SystemExit)
        self.assertIn("an EXL3 quant of Qwen4-35B-A3B at 3.0 bpw", out)

    def test_a_missing_file_is_offered_from_its_repo(self):
        self.install()
        (self.home / EXL3_MAIN[2]).unlink()
        offers = []

        def offer(a, what, folder, files, m):
            offers.append((what, folder, m["repo"], m["revision"], m["folder"], sorted(f.name for f in files)))
            return False
        got, out, _ = self.run_setup(args(models_dir=str(self.models), qwen4moe_quant=EXL3_KEY), offer=offer)
        self.assertIsNone(got)                                                # (nothing downloaded: no config)
        self.assertEqual(len(offers), 1)
        what, folder, repo, rev, sub, names = offers[0]
        self.assertEqual((what, folder, repo, rev, sub), ("Qwen4-35B-A3B · EXL3 4.0 bpw (0 GB)", self.home,
                                                          EXL3_REPO, EXL3_REV, ""))
        self.assertEqual(names, sorted(set(TINY_EXL3) - {"README.md"} | {"config.json",
                                                                         "model.safetensors.index.json"}))
        self.assertNotIn("README.md", names)                                  # (never downloaded)

    def test_the_check_preview(self):
        with mock.patch.object(maya, "mem_gb", return_value=(64.0, 60.0)), \
                mock.patch.object(Q4S, "load_manifest", return_value=self.man):
            _, out = said(maya.qwen4_check_preview, args(qwen4moe_quant=EXL3_KEY),
                          {"backend": "cuda", "gpus": [{"vram_gb": 32.0}]})
        self.assertIn("suggested Qwen4-35B-A3B · UD-Q5_K_XL", out)           # (the GGUFs' rule, unchanged)
        self.assertIn("EXL3-4.0bpw (asked for): its main file 20.3 GB; resident", out)


FITQ_NAME, FITQ_KEY, FITQ_ID = "FITQ-4.0bpw", "fitq-4.0bpw", "qwen4-fitq-4.0bpw"
REAL_FITQ = json.loads(Q4S.MANIFEST.read_text(encoding="utf-8"))["fitq"]


def fitq_manifest(entry: dict | None = None) -> dict:
    """unsloth's repo (real_manifest) and the FITQ quant ("fitq"): the real record, or `entry`."""
    return {**real_manifest(), "fitq": {"quants": {FITQ_NAME: json.loads(json.dumps(
        entry if entry is not None else REAL_FITQ["quants"][FITQ_NAME]))}}}


def fitq_folder(d: Path, size: int | None = None, model_type: str = "qwen4_moe") -> Path:
    """A FITQ folder: config.json (Qwen4-35B-A3B's shape) and a sparse .fitq file of `size` bytes (the pinned one's)."""
    d.mkdir(parents=True, exist_ok=True)
    (d / "config.json").write_text(json.dumps({"model_type": model_type, "text_config": {
        "num_hidden_layers": 40, "num_experts": 256, "max_position_embeddings": 1048576}}), encoding="utf-8")
    for n in ("tokenizer.json", "tokenizer_config.json"):
        (d / n).write_text("{}", encoding="utf-8")
    with open(d / "model.fitq", "wb") as f:
        f.truncate(size if size is not None else REAL_FITQ["quants"][FITQ_NAME]["files"]["model.fitq"][0])
    return d


class Fitq(TempDir):
    """peasantsmith's FITQ quant of Qwen4-35B-A3B: an option beside unsloth's GGUFs and the EXL3 quant, read in
    place from its folder (one .fitq file)."""

    man = fitq_manifest()

    def test_offered_beside_the_ggufs_never_suggested(self):
        self.assertEqual(Q4S.fitq_listed(self.man), [FITQ_NAME])
        self.assertEqual(Q4S.choices(self.man), [*Q4S.OFFERED, FITQ_NAME])
        self.assertIn(FITQ_ID, Q4S.ids())
        for vrams, ram in (([32.0], 64), ([16.0], 64), ([16.0, 16.0], 64), ([], 64)):
            self.assertIn(Q4S.suggested(self.man, vrams, ram), Q4S.OFFERED, (vrams, ram))
        e = REAL_FITQ["quants"][FITQ_NAME]
        for bad in (dict(e, revision="main"), dict(e, main=["other.fitq"]),
                    dict(e, files={k: v for k, v in e["files"].items() if k != "model.fitq"}),
                    dict(e, not_downloaded={"tokenizer.json": "x"})):
            self.assertEqual(Q4S.choices(fitq_manifest(bad)), list(Q4S.OFFERED))

    def test_its_names(self):
        a = args(model=FITQ_ID)
        self.assertIsNone(maya.model_option(a))
        self.assertEqual((a.model, a.qwen4moe_quant), (maya.QWEN4, FITQ_KEY))
        for given in ("FITQ-4.0bpw", "fitq-4.0bpw", "qwen4-fitq-4.0bpw"):
            a = args(qwen4moe_quant=given)
            self.assertIsNone(maya.model_option(a), given)
            self.assertEqual(a.qwen4moe_quant, FITQ_KEY)
        self.assertIn("FITQ-4.0bpw", maya.model_option(args(qwen4moe_quant="FITQ-9.9bpw")))
        self.assertEqual((Q4S.setup_id(FITQ_KEY), Q4S.config_stem(FITQ_KEY), Q4S.name_of(FITQ_KEY)),
                         (FITQ_ID, "maya-qwen4-fitq-4.0bpw", FITQ_NAME))
        self.assertEqual(Q4S.made_by(self.man, FITQ_KEY), "peasantsmith's FITQ quant")
        rows = []
        with mock.patch.object(maya, "choose", lambda q, i, o, d, y, *x: rows.extend(o) or d):
            self.assertEqual(maya.qwen4_choose_quant(args(), {}, self.man, [32.0], 64, 32768), "ud-q5_k_xl")
        name, mark, note = rows[-1]
        self.assertEqual((name, mark), ("Qwen4-35B-A3B · FITQ 4.0 bpw", None))
        self.assertIn("main file 19.6 GB, its engram table 10.6 GB (in RAM); runs on the GPU at 32K", note)
        self.assertEqual(Q4S.fit_verdict(FITQ_KEY, [32.0], 128, 131072, man=self.man)["mode"], "gpu")
        self.assertEqual(Q4S.fit_verdict(FITQ_KEY, [16.0], 64, 131072, man=self.man)["mode_name"], "hybrid")
        self.assertIn("(peasantsmith's FITQ quant)", note)

    @PICTURES
    def test_its_files_and_where_they_go(self):
        p = Q4S.plan(self.man, FITQ_KEY, self.root, engine_flags=ALL_FLAGS)
        home = self.root / FITQ_NAME
        self.assertTrue(p["fitq"])
        self.assertEqual((p["name"], p["key"], p["first"]), (FITQ_NAME, FITQ_KEY, home))
        self.assertEqual((p["table"], p["mtp"], p["skipped"], p["table_type"]), (None, None, None, None))
        parts = [w for w in p["wants"] if w.role == "part"]
        entry = REAL_FITQ["quants"][FITQ_NAME]
        files = entry["files"]
        hub_folder = entry["hub_folder"]
        self.assertEqual(sorted(w.hub for w in parts), sorted(f"{hub_folder}/{n}" for n in files))
        self.assertEqual({w.local for w in parts}, {home / n for n in files})
        grps = Q4S.groups(p, "FITQ")
        fitq_grp = next(m for d, _, m in grps if d == home)
        self.assertEqual((fitq_grp["repo"], fitq_grp["revision"], fitq_grp["folder"]),
                         ("peasantsmith/Qwen4-35B-A3B-FITQ", entry["revision"], hub_folder))
        self.assertEqual(maya.file_url(fitq_grp, "model.fitq"),
                         f"https://huggingface.co/peasantsmith/Qwen4-35B-A3B-FITQ/resolve/{entry['revision']}/{hub_folder}/model.fitq")
        self.assertEqual(p["mmproj"].local, self.root / "mmproj-F16.gguf")    # (the GGUFs' projector, shared)
        p2 = Q4S.plan(self.man, FITQ_KEY, self.root, table="Q8_0", mtp="q8", engine_flags=ALL_FLAGS)
        self.assertEqual((p2["table"], p2["mtp"]), (None, None))              # (its own table and MTP block)
        self.assertEqual(len(p2["notes"]), 2)

    def test_its_folder_is_found(self):
        home = fitq_folder(self.root / FITQ_NAME)
        self.assertEqual(Q4S.find_quant(self.man, self.root), FITQ_NAME)       # (the model folder the setup filled)
        self.assertEqual(Q4S.find_quant(self.man, home), FITQ_NAME)            # (the quant's folder itself)
        self.assertEqual(Q4S.fitq_folder(self.root), home)
        self.assertEqual(Q4S.fitq_folder(home / "model.fitq"), home)
        self.assertIsNone(Q4S.fitq_problem(home))
        self.assertEqual(Q4S.folder_trained_context(home), 1048576)
        other = fitq_folder(self.root / "elsewhere" / "x", size=1234)          # (another FITQ file: not this quant)
        self.assertEqual(Q4S.find_quant(self.man, other), None)
        self.assertIn("another model", Q4S.fitq_problem(fitq_folder(self.root / "y", model_type="llama")))
        cfg = {"args": ["--serve", "--model", str(home), "--max-context", "8192"]}
        self.assertEqual(Q4S.model_files(cfg), [home, home / "config.json", home / "tokenizer.json",
                                                home / "tokenizer_config.json", home / "model.fitq"])


if __name__ == "__main__":
    unittest.main()
