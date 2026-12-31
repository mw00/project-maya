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
    refused with the detector's line (tools/qwen4moe_detect.py, used as it is).

    python -m unittest discover -s tools -p "test_setup_qwen4moe.py" -v
"""
from __future__ import annotations

import contextlib
import copy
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
import unittest.mock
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
ISTA_REPO = "ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF"
ISTA_REV = "59927ab1c064e8e822557d052bc92023ec7e26c3"
SIDE_REPO = "peasantsmith/Qwen4-35B-A3B-Maya-GGUF"
SIDE_REV = "19701451adf39f4bdb364b020d4141dd9adc4d33"
DRAFTER_REV = "2" * 40
NEW_MTP_FILE = "mtp-Qwen4-35B-A3B-20261207-Q8_0.gguf"
NEW_MTP = f"MTP/{NEW_MTP_FILE}"
NEW_MTP_SIZE = 2006805984
NEW_MTP_SHA = "09ee7bbed8eb6e8108c4d5eadbfb34f24e899a74ebae65a6675e7b0d660d7cf6"
ISTA_PARTS = {
    "GSQ-RCO-IQ2_S": (13386391840,),
    "GSQ-RCO-Q2_K_XL": (14462927136,),
    "GSQ-RCO-IQ3_XXS": (15537914144,),
    "GSQ-RCO-IQ3_S": (16613949728,),
}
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
    if name in ISTA_PARTS:
        return [f"Qwen4-35B-A3B-{name}-00001-of-00002.gguf"]
    n = len(PARTS[name])
    return [f"{name}/Qwen4-35B-A3B-{name}-{i:05d}-of-{n:05d}.gguf" for i in range(1, n + 1)]


def real_manifest(drafter_rev: str = DRAFTER_REV) -> dict:
    """The download manifest of the repo at REV, as tools/qwen4/download.json pins it (the sizes real, the sha256
    made up): "files" by their path in the repo, plus the updated MTP drafter in Maya's repo."""
    files, sources = {}, {}
    for name, sizes in PARTS.items():
        for path, size in zip(part_names(name), sizes):
            files[path] = [size, fake_sha(path)]
    for name, sizes in ISTA_PARTS.items():
        for path, size in zip(part_names(name), sizes):
            files[path] = [size, fake_sha(path)]
            sources[path] = {"repo": ISTA_REPO, "revision": ISTA_REV, "folder": ""}
    for t, size in ENGRAM.items():
        path = f"engram/Qwen4-35B-A3B-engram-{t}.gguf_file"
        files[path] = [size, fake_sha(path)]
    for path, size in EXTRA.items():
        files[path] = [size, fake_sha(path)]
    return {"repo": REPO, "revision": REV, "license": "Apache-2.0", "files": files, "sources": sources,
            "mtp_drafter": {"repo": SIDE_REPO, "revision": drafter_rev, "folder": "MTP",
                            "files": {NEW_MTP_FILE: [NEW_MTP_SIZE, NEW_MTP_SHA]}}}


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
        self.assertEqual(Q4S.DEFAULT_MTP, "q8")
        self.assertEqual(Q4S.OFFERED[0], "FITQ-4.0bpw")
        self.assertEqual(len(Q4S.OFFERED), 27)
        gguf = [n for n in Q4S.OFFERED if n not in Q4S.FITQ_QUANTS]
        self.assertEqual(Q4S.listed(man), gguf)
        self.assertEqual(len(gguf), 26)
        for name in gguf:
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
                self.assertEqual(p["mmproj"].hub, "mmproj-F16.gguf")             # (plan D9: F16 by default)
                self.assertEqual(p["mtp"].hub, NEW_MTP)
                self.assertEqual((p["mtp"].pin.repo, p["mtp"].pin.revision, p["mtp"].pin.size, p["mtp"].pin.sha256),
                                 (SIDE_REPO, DRAFTER_REV, NEW_MTP_SIZE, NEW_MTP_SHA))
                p_bi = Q4S.plan(man, key, self.root, mtp="builtin", engine_flags=ALL_FLAGS)
                self.assertIsNone(p_bi["mtp"])
                if name in ISTA_PARTS:
                    self.assertEqual(p["table_type"], "Q8_0")
                    self.assertEqual(p["table"].hub, "engram/Qwen4-35B-A3B-engram-Q8_0.gguf_file")
                    self.assertIsNone(p["skipped"])
                    self.assertAlmostEqual(Q4S.main_gb(man, name), ISTA_PARTS[name][0] / 1e9)
                    self.assertAlmostEqual(Q4S.download_gb(man, name), (ISTA_PARTS[name][0] + ENGRAM["Q8_0"]) / 1e9)
                    self.assertEqual(Q4S.need_bytes(p),
                                     ISTA_PARTS[name][0] + ENGRAM["Q8_0"] + NEW_MTP_SIZE + EXTRA["mmproj-F16.gguf"])
                    self.assertEqual(parts[0].pin.repo, ISTA_REPO)
                    self.assertEqual(parts[0].pin.revision, ISTA_REV)
                else:
                    self.assertEqual(parts[-1].pin.size, ENGRAM[Q4S.BUNDLED_TABLE[name]])   # (its last part: the table)
                    self.assertAlmostEqual(Q4S.main_gb(man, name), sum(PARTS[name][:-1]) / 1e9)
                    self.assertEqual(Q4S.need_bytes(p), sum(PARTS[name]) + NEW_MTP_SIZE + EXTRA["mmproj-F16.gguf"])
                    self.assertEqual({w.pin.repo for w in p["wants"]}, {REPO, SIDE_REPO})
                    self.assertEqual({w.pin.repo for w in p_bi["wants"]}, {REPO})
                    self.assertEqual({w.pin.revision for w in p_bi["wants"]}, {REV})

    @PICTURES
    def test_ista_gsq_rco_uses_mayas_side_engram_and_refuses_own(self):
        man = Q4S.load_manifest()
        p = Q4S.plan(man, "gsq-rco-iq2_s", self.root, engine_flags=ALL_FLAGS)
        self.assertEqual(p["name"], "GSQ-RCO-IQ2_S")
        self.assertEqual(p["table_type"], "Q8_0")
        self.assertEqual(p["table"].pin.repo, SIDE_REPO)
        self.assertEqual(p["table"].pin.revision, SIDE_REV)
        self.assertEqual(p["mmproj"].pin.repo, SIDE_REPO)
        part = [w for w in p["wants"] if w.role == "part"][0]
        self.assertEqual((part.pin.repo, part.pin.revision), (ISTA_REPO, ISTA_REV))
        gs = Q4S.groups(p, "test")
        if Q4S.mtp_drafter_pending(man):
            self.assertIsNone(p["mtp"])                                 # (placeholder revision: does not fetch old MTP)
            self.assertTrue(any("placeholder" in n.lower() for n in p["notes"]), p["notes"])
            self.assertEqual(len(gs), 3)                                # (ISTA root, Maya engram/, Maya mmproj)
        else:
            self.assertEqual(p["mtp"].hub, NEW_MTP)
            self.assertEqual(p["mtp"].pin.repo, SIDE_REPO)
            self.assertEqual(len(gs), 4)                                # (ISTA root, Maya engram/, Maya MTP/, Maya mmproj)
        # once mtp_drafter is pinned to a real HF commit SHA, ISTA quants get the updated Q8_0 drafter from Maya's repo
        pinned_man = copy.deepcopy(man)
        pinned_man["mtp_drafter"]["revision"] = DRAFTER_REV
        pp = Q4S.plan(pinned_man, "gsq-rco-iq2_s", self.root, engine_flags=ALL_FLAGS)
        self.assertEqual(pp["mtp"].hub, NEW_MTP)
        self.assertEqual((pp["mtp"].pin.repo, pp["mtp"].pin.revision), (SIDE_REPO, DRAFTER_REV))
        self.assertEqual(len(Q4S.groups(pp, "test")), 4)
        self.assertEqual(gs[0][2]["repo"], ISTA_REPO)
        self.assertEqual(gs[0][2]["folder"], "")
        self.assertEqual(gs[1][2]["repo"], SIDE_REPO)
        self.assertEqual(gs[1][2]["folder"], "engram")
        with self.assertRaises(Q4S.Refused):
            Q4S.plan(man, "gsq-rco-iq2_s", self.root, table="own", engine_flags=ALL_FLAGS)
        with self.assertRaises(Q4S.Refused):
            Q4S.plan(man, "gsq-rco-iq2_s", self.root, engine_flags=frozenset())
        p_iq4 = Q4S.plan(man, "gsq-rco-iq2_s", self.root, table="IQ4_NL", engine_flags=ALL_FLAGS)
        self.assertEqual(p_iq4["table"].hub, "engram/Qwen4-35B-A3B-engram-IQ4_NL.gguf_file")
        self.assertEqual(p_iq4["table"].pin.repo, SIDE_REPO)

    def test_the_names_maya_takes(self):
        for text in ("qwen4-ud-q4_k_xl", "Qwen4-35B-A3B-UD-Q4_K_XL", "unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_XL",
                     "hf.co/unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_XL", "qwen4moe-ud-q4_k_xl"):
            a = args(model=text)
            self.assertIsNone(maya.model_option(a), text)
            self.assertEqual((a.model, a.qwen4moe_quant), (maya.QWEN4, "ud-q4_k_xl"), text)
        for text in ("qwen4-gsq-rco-iq2_s", "Qwen4-35B-A3B-GSQ-RCO-IQ2_S",
                     "ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF:GSQ-RCO-IQ2_S",
                     "ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF:IQ2_S"):
            a = args(model=text)
            self.assertIsNone(maya.model_option(a), text)
            self.assertEqual((a.model, a.qwen4moe_quant), (maya.QWEN4, "gsq-rco-iq2_s"), text)
        a = args(model="qwen4")                                 # (the model alone: its files then asked)
        self.assertIsNone(maya.model_option(a))
        self.assertEqual((a.model, a.qwen4moe_quant), (maya.QWEN4, None))
        a = args(qwen4moe_quant="UD-Q4_K_XL")                   # (unsloth's own spelling)
        self.assertIsNone(maya.model_option(a))
        self.assertEqual(a.qwen4moe_quant, "ud-q4_k_xl")
        self.assertEqual(maya.choose_family(a, {}), "qwen4moe")
        self.assertIn("not a known", maya.model_option(args(qwen4moe_quant="UD-Q9")))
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
        # (two and three V100s: layer split across all selected cards, so larger quants fit resident)
        self.assertEqual(s([32.0, 32.0], 128), "UD-Q8_K_XL")
        self.assertEqual(s([32.0] * 3, 192), "UD-Q8_K_XL")          # (BF16: by name only)
        self.assertEqual(s([32.0, 32.0], 128, kv="f16"), "UD-Q8_K_XL")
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
        self.assertEqual(len(rows), 26)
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
        two = rows_for([32.0, 32.0], 128)                          # two V100s: layer split across both cards
        self.assertIn("runs on the GPU at 32K", two["UD-Q6_K_XL"])
        self.assertIn("runs on the GPU at 32K", two["UD-Q8_K_XL"])   # (40.5 GB: fits resident across two 32 GB cards)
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
        # (multi-GPU layer split: two 32 GB cards hold 40.5 GB UD-Q8_K_XL resident across both cards)
        both = v("UD-Q8_K_XL", [32.0, 32.0], 128, ram_total_gb=128)
        self.assertEqual(both["mode"], "gpu")
        self.assertEqual(Q4S.engine_cards([16.0, 16.0]), [16.0, 16.0])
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
    """Multi-GPU layer split (#1559, #1595): two 16 GB cards hold UD-Q5_K_S resident via layer split, and two 12 GB
    cards (RTX 3060, #1595) split UD-Q4_K_XL across both cards (resident at 32K, nearly all experts resident at 128K).
    Setup picks multi-GPU automatically when a named quant does not fit one card, and single-GPU when it does."""

    man = real_manifest()

    def test_the_fit_uses_all_cards(self):
        v = Q4S.fit_verdict("UD-Q5_K_S", [16.0, 16.0], 64.0, 65536, "q8", ram_total_gb=64.0)
        self.assertEqual(v["mode"], "gpu")
        self.assertEqual(Q4S.engine_cards([16.0, 16.0]), [16.0, 16.0])
        plan = v["plan"]
        self.assertEqual([g["index"] for g in plan["gpus"]], [0, 1])       # (both cards carry layers)
        for g in plan["gpus"]:
            self.assertLessEqual(g["used"], 16 * 2 ** 30)                  # (never above each card's 16 GiB)
            self.assertGreater(g["experts"], 0)
        self.assertAlmostEqual(Q4S.main_gb(self.man, "UD-Q5_K_S"), 25.9, places=1)
        self.assertAlmostEqual(Q4S.download_gb(self.man, "UD-Q5_K_S"), 41.3, places=1)

    def test_two_12gb_cards_issue_1595(self):
        # (#1595: 2x RTX 3060 12 GB + 32 GB RAM with UD-Q4_K_XL at 128K: 1 card overflows even RAM to drive,
        #  while 2 cards split the layers and keep almost every expert in VRAM with no drive reads)
        v1 = Q4S.fit_verdict("UD-Q4_K_XL", [12.0], 32.0, 131072, "q8", ram_total_gb=32.0)
        v2 = Q4S.fit_verdict("UD-Q4_K_XL", [12.0, 12.0], 32.0, 131072, "q8", ram_total_gb=32.0)
        self.assertIn(v1["mode"], ("gpu+ram", "drive"))
        self.assertIn(v2["mode"], ("gpu", "gpu+ram"))
        self.assertEqual(len(v2["plan"]["gpus"]), 2)
        vram_1 = sum(g["experts"] for g in v1["plan"]["gpus"])
        vram_2 = sum(g["experts"] for g in v2["plan"]["gpus"])
        self.assertGreater(vram_2, vram_1 * 2)

    def test_choose_gpus_auto_splits_when_quant_does_not_fit_one_card(self):
        # (#1595: 2x 12 GB + UD-Q4_K_XL -> automatically recommends both cards)
        two12 = [{"index": 0, "name": "RTX 3060", "vram_gb": 12.0, "arch": 86},
                 {"index": 1, "name": "RTX 3060", "vram_gb": 12.0, "arch": 86}]
        two32 = [{"index": 0, "name": "V100", "vram_gb": 32.0, "arch": 70},
                 {"index": 1, "name": "V100", "vram_gb": 32.0, "arch": 70}]
        with mock.patch.object(maya, "mem_gb", return_value=(32.0, 28.0)):
            picked = maya.choose_gpus(args(yes=True, qwen4moe_quant="ud-q4_k_xl", context=131072),
                                      two12, min_cc=70, family="qwen4moe")
            self.assertEqual([g["index"] for g in picked], [0, 1])
        # (small quant that fits 1 card resident on 2x 32 GB -> recommends 1 card)
        with mock.patch.object(maya, "mem_gb", return_value=(128.0, 120.0)):
            picked1 = maya.choose_gpus(args(yes=True, qwen4moe_quant="ud-iq1_s", context=32768),
                                       two32, min_cc=70, family="qwen4moe")
            self.assertEqual([g["index"] for g in picked1], [0])
            # (big quant that does not fit 1x 32 GB -> recommends both cards)
            picked2 = maya.choose_gpus(args(yes=True, qwen4moe_quant="ud-q8_k_xl", context=32768),
                                       two32, min_cc=70, family="qwen4moe")
            self.assertEqual([g["index"] for g in picked2], [0, 1])

    def test_the_config_names_visible_ordinals_for_cuda_and_hip(self):
        # (serve/server.py sets CUDA_VISIBLE_DEVICES / HIP_VISIBLE_DEVICES to the config's physical gpu list, so the
        #  engine opens visible ordinals 0..N-1; SYCL keeps physical ids because no *_VISIBLE_DEVICES is set)
        self.assertEqual(Q4S.engine_args(Path("/m/a.gguf"), 65536, "q8", [1, 2], "auto", Path("/c.txt"),
                                         backend="cuda"),
                         ["--serve", "--model", "/m/a.gguf", "--max-context", "65536", "--kv", "q8",
                          "--backend", "cuda", "--gpus", "0,1", "--drafting", "auto", "--cal-file", "/c.txt"])
        self.assertEqual(Q4S.engine_args(Path("/m/a.gguf"), 65536, "q8", [1, 2], "auto", Path("/c.txt"),
                                         backend="hip")[9:11],
                         ["--gpus", "0,1"])
        self.assertEqual(Q4S.engine_args(Path("/m/a.gguf"), 65536, "q8", [1, 2], "auto", Path("/c.txt"),
                                         backend="sycl")[9:11],
                         ["--gpus", "1,2"])
        self.assertEqual(Q4S.engine_args(Path("/m/a.gguf"), 65536, "q8", 2, "auto", Path("/c.txt"), backend="cuda")[9:11],
                         ["--gpus", "0,1"])

    def test_server_engine_args_remaps_legacy_gpus_and_adds_layer_split(self):
        import serve.server as srv
        cfg = {"exe": "build/maya-qwen4moe", "backend": "cuda", "gpu": [1, 2],
               "args": ["--serve", "--model", "/m/a.gguf", "--backend", "cuda", "--gpus", "1,2"]}
        out = srv.engine_args(cfg)
        self.assertEqual(out[out.index("--gpus") + 1], "0,1")
        self.assertIn("--layer-split", out)
        self.assertEqual(out[out.index("--layer-split") + 1], "auto")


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
        # (check_pc for Qwen4: a PC with no NVIDIA card, or none Pascal-or-newer, is not refused - the CPU computes it)
        said_out = []
        a = args()
        with mock.patch.object(maya.S, "gpus", return_value=[]), \
                mock.patch.object(maya, "warn", said_out.append):
            pc = maya.check_pc(a, "qwen4moe")
        self.assertEqual((pc["backend"], pc["gpus"]), ("cpu", []))
        self.assertTrue(any("computes on this PC's CPU" in w for w in said_out), said_out)
        with mock.patch.object(maya.S, "gpus", return_value=[{"index": 0, "arch": "52", "vram_gb": 12.0,
                                                              "name": "Tesla M40"}]), \
                mock.patch.object(maya, "warn", said_out.append):
            pc = maya.check_pc(a, "qwen4moe")
        self.assertEqual(pc["backend"], "cpu")
        self.assertTrue(any("older than compute capability 6.0" in w for w in said_out), said_out)
        # (every other family is refused there, as before)
        with mock.patch.object(maya.S, "gpus", return_value=[]):
            got, out = said(maya.check_pc, args(), "qwen")
        self.assertIsInstance(got, SystemExit)
        self.assertIn("no NVIDIA GPU found", out)

    def test_pascal_only_qwen4_uses_cuda_while_mixed_keeps_volta_floor(self):
        # (#1685: Pascal-only PCs get min_cc=60 and CUDA; mixed sm_70+ + Pascal rigs stay at min_cc=70)
        p5200 = [{"index": 0, "arch": "61", "vram_gb": 16.0, "name": "Quadro P5200"}]
        mixed = [{"index": 0, "arch": "70", "vram_gb": 32.0, "name": "Tesla V100"},
                 {"index": 1, "arch": "61", "vram_gb": 2.0, "name": "Quadro P400"}]
        self.assertEqual(maya.qwen4_min_cc(p5200), 60)
        self.assertEqual(maya.qwen4_min_cc(mixed), 70)
        self.assertEqual(maya.qwen4_min_cc([]), 60)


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
        self.assertEqual([w.role for w in p["wants"]], ["part", "table", "mtp", "mmproj"])
        self.assertEqual(Q4S.need_bytes(p),
                         PARTS["UD-Q4_K_XL"][0] + ENGRAM["Q8_0"] + NEW_MTP_SIZE + EXTRA["mmproj-F16.gguf"])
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
        self.assertEqual(p["mtp"].hub, NEW_MTP)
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
        rest = ENGRAM["Q8_0"] + NEW_MTP_SIZE + EXTRA["mmproj-F16.gguf"]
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
DRAFTER_REV = "2" * 40
NEW_MTP_FILE = "mtp-Qwen4-35B-A3B-20261207-Q8_0.gguf"
NEW_MTP = f"MTP/{NEW_MTP_FILE}"
NEW_MTP_SIZE = 2006805984
NEW_MTP_SHA = "09ee7bbed8eb6e8108c4d5eadbfb34f24e899a74ebae65a6675e7b0d660d7cf6"
SIDE_FILES = ("engram/Qwen4-35B-A3B-engram-IQ4_NL.gguf_file", "engram/Qwen4-35B-A3B-engram-Q5_1.gguf_file",
              "engram/Qwen4-35B-A3B-engram-Q8_0.gguf_file", "MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf",
              "mmproj-BF16.gguf", "mmproj-F16.gguf")
PARTS14 = [f"UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-{i:05d}-of-00002.gguf" for i in (1, 2)]
PARTSBF = [f"BF16/Qwen4-35B-A3B-BF16-{i:05d}-of-00003.gguf" for i in (1, 2, 3)]
SIZES = {PARTS14[0]: 100, PARTS14[1]: 200, PARTSBF[0]: 101, PARTSBF[1]: 102, PARTSBF[2]: 103,
         "engram/Qwen4-35B-A3B-engram-IQ4_NL.gguf_file": 300,
         "engram/Qwen4-35B-A3B-engram-Q5_1.gguf_file": 400, "engram/Qwen4-35B-A3B-engram-Q8_0.gguf_file": 500,
         "engram/Qwen4-35B-A3B-engram-BF16.gguf_file": 600, "MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf": 700,
         NEW_MTP: 750,
         "mmproj-F16.gguf": 800, "mmproj-BF16.gguf": 900, "mmproj-F32.gguf": 1000}


def side_manifest(side_rev: str = SIDE_REV, side: bool = True, drafter_rev: str | None = DRAFTER_REV) -> dict:
    """The repo's layout with files a test can write (its own sizes and sha256), and Maya's copy ("side") of the six
    side files it holds plus the updated MTP drafter; side=False: the manifest alone, as a tree without "side" reads."""
    files = {p: [n, fake_sha(p)] for p, n in SIZES.items() if p != NEW_MTP}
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
    if drafter_rev is not None:
        man["mtp_drafter"] = {"repo": SIDE_REPO, "revision": drafter_rev, "folder": "MTP",
                              "files": {NEW_MTP_FILE: [SIZES[NEW_MTP], fake_sha(NEW_MTP)]}}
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
        self.assertEqual([w.role for w in p["wants"]], ["part", "table", "mtp", "mmproj"])
        self.assertEqual([w.hub for w in p["wants"] if w.role == "part"], [PARTS14[0]])
        self.assertEqual(p["wants"][0].pin.repo, REPO)                    # (the weights: unsloth)
        self.assertEqual(p["wants"][0].pin.revision, REV)
        self.assertEqual((p["mtp"].hub, p["mtp"].pin.repo, p["mtp"].pin.revision), (NEW_MTP, SIDE_REPO, DRAFTER_REV))
        self.assertEqual(p["mmproj"].pin.repo, SIDE_REPO)                 # (the vision file: Maya's copy)
        self.assertEqual(Q4S.need_bytes(p),
                         SIZES[PARTS14[0]] + SIZES[p["table"].hub] + SIZES[NEW_MTP] + SIZES["mmproj-F16.gguf"])
        # one download an offer: the weights' folder of the repo, then Maya's engram/, MTP/ and mmproj
        gs = Q4S.groups(p, "about")
        self.assertEqual([(g[0], g[2]["repo"], g[2]["revision"], g[2]["folder"]) for g in gs],
                         [(self.root / "UD-Q4_K_XL", REPO, REV, "UD-Q4_K_XL"),
                          (self.root / "engram", SIDE_REPO, SIDE_REV, "engram"),
                          (self.root / "MTP", SIDE_REPO, DRAFTER_REV, "MTP"),
                          (self.root, SIDE_REPO, SIDE_REV, "")])
        # the config's command line: the table as --ple, the updated drafter as --mtp
        cfg = {"args": Q4S.engine_args(p["first"], 32768, "f16", 1, "auto", self.root / "c.txt",
                                       table=p["table"].local, mtp=p["mtp"].local)}
        self.assertEqual(cfg["args"].count("--ple"), 1)
        self.assertEqual(cfg["args"][cfg["args"].index("--ple") + 1], str(p["table"].local))
        self.assertEqual(cfg["args"][cfg["args"].index("--mtp") + 1], str(p["mtp"].local))
        self.assertEqual(Q4S.model_files(cfg), [p["first"], p["table"].local, p["mtp"].local])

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
        self.assertEqual([w.role for w in p["wants"]], ["part", "part", "mtp", "mmproj"])
        self.assertEqual([w.hub for w in Q4S.missing(p)], [NEW_MTP, "mmproj-F16.gguf"])   # (adds updated MTP, keeps main)
        self.assertEqual(Q4S.need_bytes(p), SIZES[NEW_MTP] + SIZES["mmproj-F16.gguf"])
        self.assertEqual([w.role for w in Q4S.plan(self.man, "ud-q4_k_xl", self.root, mtp="builtin",
                                                   engine_flags=ALL_FLAGS)["wants"]], ["part", "part", "mmproj"])
        # a part still downloading (shorter than its size) is not an install: the table comes from Maya's repo, and the
        # rest of the part is not asked for (it is the table, which the engram file stands in for)
        self.write(self.root, PARTS14[1], SIZES[PARTS14[1]] - 1)
        q = Q4S.plan(self.man, "ud-q4_k_xl", self.root, engine_flags=ALL_FLAGS)
        self.assertEqual(q["table_type"], "IQ4_NL")
        self.assertEqual(Q4S.need_bytes(q), SIZES[SIDE_FILES[0]] + SIZES[NEW_MTP] + SIZES["mmproj-F16.gguf"])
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
        # the MTP file, by default, is the updated one from Maya's copy; builtin opts out
        mtp_p = Q4S.plan(self.man, "ud-q4_k_xl", self.root, mtp="q8", engine_flags=ALL_FLAGS)
        self.assertEqual((mtp_p["mtp"].hub, mtp_p["mtp"].pin.repo, mtp_p["mtp"].pin.revision),
                         (NEW_MTP, SIDE_REPO, DRAFTER_REV))
        self.assertIsNone(Q4S.plan(self.man, "ud-q4_k_xl", self.root, mtp="builtin", engine_flags=ALL_FLAGS)["mtp"])
        # a PLACEHOLDER revision for mtp_drafter is not followed and never silently falls back to the old Q8_0 file
        pending = Q4S.plan(side_manifest(drafter_rev="PLACEHOLDER"), "ud-q4_k_xl", self.root,
                           engine_flags=ALL_FLAGS)
        self.assertIsNone(pending["mtp"])
        self.assertTrue(any("placeholder" in n.lower() for n in pending["notes"]), pending["notes"])

    @PICTURES
    def test_split_quant_skip_note_and_n_part_resume(self):
        # 2-part quant paired with Maya's standalone engram table: part 2 is skipped AND notes say why
        p2 = Q4S.plan(self.man, "ud-q4_k_xl", self.root, engine_flags=ALL_FLAGS)
        self.assertEqual(p2["skipped"].hub, PARTS14[1])
        self.assertTrue(any("part 2 of 2" in n and "--ple" in n and p2["table"].local.name in n
                            for n in p2["notes"]), p2["notes"])

        # 3-part quant (N=3) with standalone engram table: parts 1 & 2 are kept, part 3 is skipped with note
        p3 = Q4S.plan(self.man, "bf16", self.root, table="Q8_0", mtp="builtin", vision="off",
                      engine_flags=ALL_FLAGS)
        self.assertEqual([w.hub for w in p3["wants"] if w.role == "part"], PARTSBF[:2])
        self.assertEqual(p3["skipped"].hub, PARTSBF[2])
        self.assertTrue(any("part 3 of 3" in n and "--ple" in n and p3["table"].local.name in n
                            for n in p3["notes"]), p3["notes"])

        # 3-part quant with table="own": all N=3 parts are wanted, nothing skipped
        p3_own = Q4S.plan(self.man, "bf16", self.root, table="own", mtp="builtin", vision="off",
                          engine_flags=ALL_FLAGS)
        self.assertEqual([w.hub for w in p3_own["wants"] if w.role == "part"], PARTSBF)
        self.assertIsNone(p3_own["skipped"])

        # Resume after part 1 is already whole on disk:
        self.write(self.root, PARTSBF[0])
        # (a) with standalone table: only part 2 and the engram table are missing
        self.assertEqual([w.hub for w in Q4S.missing(p3)],
                         [PARTSBF[1], "engram/Qwen4-35B-A3B-engram-Q8_0.gguf_file"])
        gs3 = Q4S.groups(p3, "about")
        self.assertEqual([g[0] for g in gs3], [self.root / "BF16", self.root / "engram"])
        self.assertEqual(Q4S.need_bytes(p3), SIZES[PARTSBF[1]] + SIZES["engram/Qwen4-35B-A3B-engram-Q8_0.gguf_file"])
        # (b) with table="own": parts 2 and 3 are missing; part 1 is kept
        self.assertEqual([w.hub for w in Q4S.missing(p3_own)], PARTSBF[1:])
        self.assertEqual(Q4S.need_bytes(p3_own), SIZES[PARTSBF[1]] + SIZES[PARTSBF[2]])

    def test_preflight_before_build_includes_ple_flag(self):
        seen = []

        def fake_preflight(a, what, folder, files, m):
            seen.append((what, folder, [f.name for f in files], m["repo"]))
            return True

        opts = {"table": None, "mtp": "builtin", "vision": "off", "drafting": "auto"}
        a = args(yes=False, download_model=False)
        with unittest.mock.patch.object(maya, "check_build_disk_space"), \
             unittest.mock.patch.object(maya, "preflight_download", side_effect=fake_preflight):
            self.assertTrue(maya.preflight_qwen4_before_build(a, self.man, "ud-q4_k_xl", self.root, opts, "cuda"))
        self.assertEqual(len(seen), 2)
        self.assertEqual(seen[0][2], [Path(PARTS14[0]).name])            # (part 1 only; part 2 skipped)
        self.assertEqual(seen[1][0], "the engram table")
        self.assertEqual(seen[1][3], SIDE_REPO)
        # ISTA GSQ-RCO (separate table) must not raise Refused during preflight
        seen.clear()
        with unittest.mock.patch.object(maya, "check_build_disk_space"), \
             unittest.mock.patch.object(maya, "preflight_download", side_effect=fake_preflight):
            self.assertTrue(maya.preflight_qwen4_before_build(a, Q4S.load_manifest(), "gsq-rco-iq2_s",
                                                              self.root, opts, "cuda"))
        self.assertEqual([s[0] for s in seen][1:], ["the engram table"])


# ---------------------------------------------------------------------------------------------------- the config
class Config(TempDir):
    def write(self, a, key="ud-q4_k_xl", pc=None, files=None, drafting="auto", ctx=32768, options=None,
              build="cpu cuda", kv="f16"):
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
            path, _ = said(maya.write_config_qwen4moe, a, pc, {"lib_dirs": ["/cuda/lib64"]}, first, tok, ctx, kv,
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
        self.assertEqual(cfg["env"]["SYCL_CACHE_PERSISTENT"], "1")
        self.assertEqual(cfg["env"]["ZES_ENABLE_SYSMAN"], "1")
        self.assertNotIn("ONEAPI_DEVICE_SELECTOR", cfg["env"])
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

    def test_regenerate_custom_cache(self):
        path, cfg = self.write(args(), build="")
        profile = ["-k", "kvarn6", "--v", "kvarn4", "--kv-tail-tokens", "256", "--kv-kvarn-iters", "8",
                   "--kv-streaming", "on", "--kv-resident", "4096", "--kv-prefetch", "off",
                   "--kv-host-dma", "off", "--kv-host-register", "off"]
        i = cfg["args"].index("--kv")
        cfg["args"][i:i + 2] = profile
        path.write_text(json.dumps(cfg), encoding="utf-8")
        self.assertEqual(Q4S.kv_in_args(["--kv", "kvarn5"]), Q4S.DEFAULT_KV)
        self.assertEqual(Q4S.kv_in_args(["--kv", "q4"]), Q4S.DEFAULT_KV)
        self.assertEqual(Q4S.custom_kv_args(["--kv", "q4"]), ["--kv", "q4"])
        self.assertEqual(Q4S.custom_kv_args(["--kv", "q8", "--kv-streaming", "off", "--kv-resident", "4096"]), [])
        self.assertEqual(Q4S.custom_kv_args(["--kv-streaming", "off"]), [])
        self.assertEqual(Q4S.kv_in_args(["--kv", "f16", "--kv-streaming", "off"]), "f16")
        _, kept = self.write(args(), ctx=65536, build="")
        self.assertEqual(kept["args"][i:i + len(profile)], profile)
        self.assertNotIn("--kv", kept["args"])
        _, reset = self.write(args(qwen4moe_kv="f16"), build="")
        self.assertEqual(reset["args"][i:i + 2], ["--kv", "f16"])
        self.assertFalse(Q4S.custom_kv_args(reset["args"]))

        # --kv q4 alias is preserved as a custom profile without crashing kv_of().
        q4_cfg = dict(reset, args=list(reset["args"]))
        q4_cfg["args"][q4_cfg["args"].index("--kv") + 1] = "q4"
        path.write_text(json.dumps(q4_cfg), encoding="utf-8")
        _, q4_kept = self.write(args(), ctx=65536, build="")
        self.assertEqual(q4_kept["args"][q4_kept["args"].index("--kv") + 1], "q4")

        # Legacy --kv-streaming off (without --kv) must not drop the setup's --kv q8.
        legacy_cfg = dict(reset, args=[x for idx, x in enumerate(reset["args"])
                                       if idx not in (reset["args"].index("--kv"), reset["args"].index("--kv") + 1)]
                          + ["--kv-streaming", "off", "--kv-resident", "4096"])
        path.write_text(json.dumps(legacy_cfg), encoding="utf-8")
        _, legacy_kept = self.write(args(), ctx=65536, kv="q8", build="")
        self.assertEqual(legacy_kept["args"][legacy_kept["args"].index("--kv") + 1], "q8")
        self.assertNotIn("--kv-streaming", legacy_kept["args"])

        # Modifier-only custom KV flags (e.g. --kv-tail 128 without --kv) must keep --kv q8 intact.
        tail_cfg = dict(reset, args=[x for idx, x in enumerate(reset["args"])
                                     if idx not in (reset["args"].index("--kv"), reset["args"].index("--kv") + 1)]
                        + ["--kv-tail", "128"])
        path.write_text(json.dumps(tail_cfg), encoding="utf-8")
        _, tail_kept = self.write(args(), ctx=65536, kv="q8", build="")
        self.assertEqual(tail_kept["args"][tail_kept["args"].index("--kv") + 1], "q8")
        self.assertEqual(tail_kept["args"][tail_kept["args"].index("--kv-tail") + 1], "128")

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
        with mock.patch.object(maya, "check_intel_pc",
                               lambda a, glm=False, **kw: seen.append(glm) or {"backend": "intel"}):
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

    def test_intel_cards_for_the_multi_gpu_families(self):
        cards = [{"index": 0, "name": "Intel Arc (Battlemage, e223)", "vram_gb": 32.0, "device": 0xE223,
                  "family": "Battlemage", "discrete": True, "driver": "", "vendor": "intel"},
                 {"index": 1, "name": "Intel Arc (Battlemage, e223)", "vram_gb": 32.0, "device": 0xE223,
                  "family": "Battlemage", "discrete": True, "driver": "", "vendor": "intel"}]

        def check(a, family):
            with mock.patch.object(maya.S, "intel_gpus", return_value=cards), \
                    mock.patch.object(maya.S, "intel_verdict", return_value=(cards, None)), \
                    mock.patch.object(maya, "mem_gb", return_value=(448.0, 424.0)), \
                    mock.patch.object(maya.S, "find_oneapi", return_value={
                        "root": "/opt/intel/oneapi", "setvars": "s", "compiler": "icpx", "lib_dirs": []}), \
                    mock.patch.object(maya, "select_build_backend"):
                return maya.check_intel_pc(a, glm=True, family=family)

        # Qwen4-35B-A3B and NemoChonk: every usable card by default, and --gpu / --gpus pick cards
        self.assertEqual([g["index"] for g in check(args(backend="intel"), "qwen4moe")["gpus"]], [0, 1])
        self.assertEqual([g["index"] for g in check(args(backend="intel"), "nemochonk")["gpus"]], [0, 1])
        self.assertEqual([g["index"] for g in check(args(backend="intel", gpus="1"), "qwen4moe")["gpus"]], [1])
        self.assertEqual([g["index"] for g in check(args(backend="intel", gpu=1), "nemochonk")["gpus"]], [1])
        # DeepSeek-V4.1-Flash: every usable card by default (its layer split), --gpus picks cards
        self.assertEqual([g["index"] for g in check(args(backend="intel"), "deepseek")["gpus"]], [0, 1])
        self.assertEqual([g["index"] for g in check(args(backend="intel", gpus="0,1"), "deepseek")["gpus"]], [0, 1])
        # GLM-5.3-Flash Maya-XS: every usable card by default too (its layer split), --gpus picks cards
        self.assertEqual([g["index"] for g in check(args(backend="intel"), "glm")["gpus"]], [0, 1])
        self.assertEqual([g["index"] for g in check(args(backend="intel", gpus="0,1"), "glm")["gpus"]], [0, 1])
        # one GPU still for the engines that run one, and --gpus there is refused
        self.assertEqual([g["index"] for g in check(args(backend="intel"), "")["gpus"]], [0])
        got, out = said(check, args(backend="intel", gpus="0,1"), "")
        self.assertIsInstance(got, SystemExit)
        self.assertIn("one GPU", out)
        # a number that is not a card of this PC is refused in words
        got, out = said(check, args(backend="intel", gpus="0,5"), "qwen4moe")
        self.assertIsInstance(got, SystemExit)
        self.assertIn("not a set of the cards", out)

    def test_the_intel_picker(self):
        rows = []

        def pick(question, intro, opts, default, yes, *x):
            rows[:] = opts
            if any(o[0] == "Qwen4-35B-A3B" for o in opts):
                return 0
            return next(i for i, o in enumerate(opts) if o[0] == maya.INTEL_GLM_SHOWN)
        with mock.patch.object(maya, "choose", pick), mock.patch.object(maya, "intel_glm_cfg", return_value=False), \
                mock.patch.object(maya, "qwen4_fitq_runs_here", return_value=True), \
                mock.patch.object(maya.S, "is_wsl", return_value=False):
            self.assertEqual(maya.choose_intel_model(args(backend="intel"), {}), maya.QWEN4)
            self.assertEqual(len(rows), 7)                            # (Qwen4-35B-A3B first on Intel with FITQ live;
            self.assertEqual(rows[0][0], "Qwen4-35B-A3B")             #  NemoChonk and DeepSeek Maya-XS last, experimental)
            with mock.patch.object(Q4S, "ENGINE_BACKENDS", ("cpu", "hip")):
                self.assertEqual(maya.choose_intel_model(args(backend="intel"), {}), maya.INTEL_GLM_QUANT)
                self.assertEqual(len(rows), 6)                        # (a build without the SYCL kernels: not offered)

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

    def run_setup(self, a, flags=frozenset({Q4S.MMPROJ_FLAG}), offer=None, pc=None, build="cpu cuda", direction=None,
                  prev=None):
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
            got, out = said(maya.set_up_qwen4moe, a, prev or {})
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
        self.assertEqual(cfg["installer"]["mtp"], "q8")                  # (DEFAULT_MTP: updated Q8_0 drafter by default)

    def test_default_updated_mtp_and_builtin_opt_out(self):
        """Setup defaults to q8 (updated drafter) for every quant; passes --mtp once engine supports it; builtin opts out."""
        mtp_file = self.d / NEW_MTP
        mtp_file.parent.mkdir(parents=True, exist_ok=True)
        mtp_file.write_bytes(b"m" * 32)
        self.man["mtp_drafter"] = {
            "repo": SIDE_REPO, "revision": DRAFTER_REV, "folder": "MTP",
            "files": {NEW_MTP_FILE: [32, hashlib.sha256(b"m" * 32).hexdigest()]},
        }
        got, _, _ = self.run_setup(args(models_dir=str(self.models)),
                                   flags=frozenset({Q4S.MMPROJ_FLAG, Q4S.MTP_FLAG}))
        cfg = json.loads(got.read_text(encoding="utf-8"))
        self.assertEqual(cfg["installer"]["mtp"], "q8")
        self.assertEqual(cfg["args"][cfg["args"].index("--mtp") + 1], str(mtp_file))
        got_bi, out_bi, _ = self.run_setup(args(models_dir=str(self.models), qwen4moe_mtp="builtin"),
                                           flags=frozenset({Q4S.MMPROJ_FLAG, Q4S.MTP_FLAG}))
        cfg_bi = json.loads(got_bi.read_text(encoding="utf-8"))
        self.assertEqual(cfg_bi["installer"]["mtp"], "builtin")
        self.assertTrue(cfg_bi["installer"].get("mtp_explicit"))
        self.assertNotIn("--mtp", cfg_bi["args"])
        self.assertIn("fit: resident", out_bi)
        self.assertTrue((self.d / "UD-Q4_K_XL" / maya.VERIFIED).is_file())   # (every file's sha256 checked)

    def test_existing_install_upgrades_to_updated_mtp_and_respects_builtin_opt_out(self):
        """A pre-v1.2.6 config (installer.mtp='builtin' without mtp_explicit) upgrades to the updated Q8_0 drafter
        without re-downloading model shards on re-setup or start; explicit --qwen4moe-mtp builtin stays builtin."""
        mtp_file = self.d / NEW_MTP
        mtp_bytes = b"u" * 32
        self.man["mtp_drafter"] = {
            "repo": SIDE_REPO, "revision": DRAFTER_REV, "folder": "MTP",
            "files": {NEW_MTP_FILE: [len(mtp_bytes), hashlib.sha256(mtp_bytes).hexdigest()]},
        }
        # 1) Pre-v1.2.6 config on re-setup: offers ONLY the MTP file (no model shards) and writes --mtp
        pre_v126 = {
            "exe": str(self.root / "repo" / "build" / "maya-qwen4moe"), "backend": "cuda", "gpu": [0],
            "args": ["--serve", "--model", str(self.first), "--max-context", "131072", "--kv", "q8",
                     "--drafting", "auto"],
            "installer": {"family": "qwen4moe", "quant": "UD-Q4_K_XL", "qwen4moe_quant": "ud-q4_k_xl",
                          "drafting": "auto", "engram": None, "mtp": "builtin", "vision": "F16",
                          "model_dir": str(self.d), "models_dir": str(self.models)},
        }
        offers = []

        def dl_mtp(a, what, folder, files, m):
            offers.append([f.name for f in files])
            for f in files:
                f.parent.mkdir(parents=True, exist_ok=True)
                f.write_bytes(mtp_bytes)
            return True

        got, _, _ = self.run_setup(args(models_dir=str(self.models)), prev=pre_v126, offer=dl_mtp,
                                   flags=frozenset({Q4S.MMPROJ_FLAG, Q4S.MTP_FLAG}))
        cfg = json.loads(got.read_text(encoding="utf-8"))
        self.assertEqual(offers, [[NEW_MTP_FILE]])   # (only the MTP drafter, never the model shards)
        self.assertEqual(cfg["installer"]["mtp"], "q8")
        self.assertNotIn("mtp_explicit", cfg["installer"])
        self.assertEqual(cfg["args"][cfg["args"].index("--mtp") + 1], str(mtp_file))

        # 2) Explicit --qwen4moe-mtp builtin persists across subsequent re-setups without --qwen4moe-mtp
        got_bi, _, _ = self.run_setup(args(models_dir=str(self.models), qwen4moe_mtp="builtin"), prev=cfg,
                                      flags=frozenset({Q4S.MMPROJ_FLAG, Q4S.MTP_FLAG}))
        cfg_bi = json.loads(got_bi.read_text(encoding="utf-8"))
        self.assertEqual(cfg_bi["installer"]["mtp"], "builtin")
        self.assertTrue(cfg_bi["installer"].get("mtp_explicit"))
        self.assertNotIn("--mtp", cfg_bi["args"])
        got_bi2, _, _ = self.run_setup(args(models_dir=str(self.models)), prev=cfg_bi,
                                       flags=frozenset({Q4S.MMPROJ_FLAG, Q4S.MTP_FLAG}))
        cfg_bi2 = json.loads(got_bi2.read_text(encoding="utf-8"))
        self.assertEqual(cfg_bi2["installer"]["mtp"], "builtin")
        self.assertTrue(cfg_bi2["installer"].get("mtp_explicit"))
        self.assertNotIn("--mtp", cfg_bi2["args"])

        # 3) On start (update without re-setup): qwen4_mtp_migrate wires --mtp when file is on disk,
        #    and leaves explicit-builtin configs untouched.
        cfg_path = self.root / "repo" / "maya-qwen4-ud-q4_k_xl.json"
        cfg_path.parent.mkdir(parents=True, exist_ok=True)
        cfg_path.write_text(json.dumps(pre_v126), encoding="utf-8")
        with mock.patch.object(Q4S, "load_manifest", return_value=self.man), \
                mock.patch.object(maya, "qwen4_engine_flags", return_value=frozenset({Q4S.MTP_FLAG})):
            migrated, _ = said(maya.qwen4_mtp_migrate, cfg_path, pre_v126, args(), False)
            self.assertEqual(migrated["installer"]["mtp"], "q8")
            self.assertEqual(migrated["args"][migrated["args"].index("--mtp") + 1], str(mtp_file))
            kept_bi, _ = said(maya.qwen4_mtp_migrate, cfg_path, cfg_bi, args(), False)
            self.assertNotIn("--mtp", kept_bi["args"])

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
        self.assertEqual(cfg["env"]["SYCL_CACHE_PERSISTENT"], "1")
        self.assertEqual(cfg["env"]["ZES_ENABLE_SYSMAN"], "1")
        self.assertNotIn("ONEAPI_DEVICE_SELECTOR", cfg["env"])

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


if __name__ == "__main__":
    unittest.main()
