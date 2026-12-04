# Project Maya - qwen4moe
# Specification: llama.cpp PR #33626 (commit c1ba741d), MIT
"""tools/test_qwen4moe_detect.py - Qwen4 detection (docs/QWEN4MOE_PLAN.md, item 2.3): which engine runs a qwen4exp GGUF.

Every case of the plan, on GGUF headers this test writes itself: Qwen3.8 with its MTP layer (block_count 49) and
without it stays on Maya's Qwen3.8 engine; Qwen4 (40 + 1 with pre "qwen4", 40 without the pre, 48 trunk layers with
the Qwen4 template) goes to qwen4moe; a dense file (expert_count 0, or no expert_count key) is refused; a PLE table
and an MTP-only file (unsloth's layouts included) are no models. Also the header reader (every value type, GGUF v2 and
v3, split parts, damaged files - a seeded fuzz among them - and a damaged count over a zero tail refused at once, a
250k-token vocabulary read quickly), the template probe on the Qwen3.8 and Qwen4 templates and on pinned cases whose
generation prompts llama.cpp c1ba741d's own probe gave, a download with a folder per quant (unsloth's) and its MTP
head, and a cross-check on the tiny models in bench/qwen4moe when they are there (tools/qwen4/make_tiny_gguf.py
writes them; the test skips them otherwise). No llama.cpp, no GPU, no network.

Opt-in: MAYA_QWEN4_GGUF_DIR=<a download of unsloth/Qwen4-35B-A3B-GGUF> (the headers suffice) checks every quant in it.

    python -m unittest discover -s tools -p "test_qwen4moe_detect.py" -v
"""

from __future__ import annotations

import hashlib
import io
import json
import os
import random
import struct
import sys
import tempfile
import time
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "tools"), str(ROOT / "tools" / "qwen4")]
import qwen4moe_detect as D  # noqa: E402

QWEN4_TEMPLATE_FILE = ROOT / "ref/llama.cpp-qwen4/models/templates/Qwen4-35B-A3B.jinja"   # the specification's
QWEN38_TEMPLATE_FILE = ROOT / "serve/chat_template.jinja"     # what serve/test_qwen_template.py renders Qwen3.8 with
QWEN4_TEMPLATE = QWEN4_TEMPLATE_FILE.read_text(encoding="utf-8")
QWEN38_TEMPLATE = QWEN38_TEMPLATE_FILE.read_text(encoding="utf-8")
BENCH = ROOT / "bench" / "qwen4moe"
MANIFEST = json.loads((ROOT / "tests/qwen4moe/tiny_manifest.json").read_text(encoding="utf-8"))
REAL = os.environ.get("MAYA_QWEN4_GGUF_DIR", "")

HAVE_JINJA = D._jinja_env() is not None
THINK = [D.SIG_THINK] if HAVE_JINJA else []     # (CI installs jinja2: the template is rendered; without it, no signal)

# the generation prompts of the probe (a user turn "x", thinking off), as llama.cpp c1ba741d's
# common_chat_template_generation_prompt renders them: Qwen4's is the one the PR's test-chat.cpp asserts
QWEN4_THINKING_OFF = "<|im_start|>assistant\n<think></think>"
QWEN38_THINKING_OFF = "<|im_start|>assistant\n<think>\n\n</think>\n\n"

# a template that turns thinking on itself (as CYBER-FROST's does): the probe renders an open <think>
FORCED_THINKING = ("{%- set enable_thinking = true %}{%- for m in messages %}"
                   "{{- '<|im_start|>' + m.role + '\\n' + m.content + '<|im_end|>\\n' }}{%- endfor %}"
                   "{%- if add_generation_prompt %}{{- '<|im_start|>assistant\\n' }}"
                   "{%- if enable_thinking is false %}{{- '<think>\\n\\n</think>\\n\\n' }}"
                   "{%- else %}{{- '<think>\\n' }}{%- endif %}{%- endif %}")
# Qwen4's tool turn without its compact thinking: the second template signal alone
TOOL_TURN_ONLY = ("{%- for m in messages %}{%- if m.role == 'tool' %}{{- '<|im_start|>tool\\n' + m.content }}"
                  "{%- else %}{{- '<|im_start|>' + m.role + '\\n' + m.content }}{%- endif %}"
                  "{{- '<|im_end|>\\n' }}{%- endfor %}{%- if add_generation_prompt %}"
                  "{{- '<|im_start|>assistant\\n' }}{%- endif %}")

# pinned cases of the probe: (template, the generation prompt llama.cpp c1ba741d's probe gives, None: it cannot
# render it). A template's text does not tell what it renders: several spell <think></think>, or '<think>' then
# '</think>', and render no compact thinking-off prompt (Raon's, Nemotron's, Spark's, Laguna's layouts below)
_LOOP = "{%- for m in messages %}{{- '<|im_start|>' + m.role + '\\n' + m.content + '<|im_end|>\\n' }}{%- endfor %}"
PROBE_CASES = {
    "split literals": (_LOOP + "{%- if add_generation_prompt %}{{- '<|im_start|>assistant\\n<think>' }}"
                       "{%- if enable_thinking is false %}{{- '</think>' }}{%- endif %}{%- endif %}",
                       QWEN4_THINKING_OFF),
    "raw text": ("{% for m in messages %}<|im_start|>{{ m.role }}\n{{ m.content }}<|im_end|>\n{% endfor %}"
                 "{% if add_generation_prompt %}<|im_start|>assistant\n<think>{% if not enable_thinking %}</think>"
                 "{% endif %}{% endif %}", QWEN4_THINKING_OFF),
    "namespace and tilde": ("{%- set ns = namespace(t='') %}{%- for m in messages %}{%- set ns.t = ns.t + m.content %}"
                            "{{- '<|im_start|>' + m.role + '\\n' + m.content|trim + '<|im_end|>\\n' }}{%- endfor %}"
                            "{%- if add_generation_prompt %}{{- '<|im_start|>assistant\\n<think>' ~ ('</think>' if "
                            "enable_thinking == false else '') }}{%- endif %}", QWEN4_THINKING_OFF),
    "a comment after": (_LOOP + "{%- if add_generation_prompt %}{{- '<|im_start|>assistant\\n' }}"
                        "{%- if enable_thinking %}{{- '<think>\\n' }}{%- else %}{{- '<think>' }}{{- '</think>' }}"
                        "{%- endif %}{%- endif %}{#- add_generation_prompt handled above -#}", QWEN4_THINKING_OFF),
    "compact then newlines": (_LOOP + "{%- if add_generation_prompt %}{{- '<|im_start|>assistant\\n' }}"
                              "{%- if enable_thinking is defined and enable_thinking is false %}"
                              "{{- '<think></think>\\n\\n' }}{%- else %}{{- '<think>\\n' }}{%- endif %}{%- endif %}",
                              "<|im_start|>assistant\n<think></think>\n\n"),
    "Qwen3.8 layout, literals elsewhere": (_LOOP + "{%- if add_generation_prompt %}{{- '<|im_start|>assistant\\n' }}"
                                           "{%- if enable_thinking is defined and enable_thinking is false %}"
                                           "{{- '<think>\\n\\n</think>\\n\\n' }}"
                                           "{%- elif reasoning_content is defined %}"
                                           "{{- '<think>' + reasoning_content + '</think>' }}{%- endif %}{%- endif %}",
                                           QWEN38_THINKING_OFF),
    "closing tag alone": (_LOOP + "{%- if add_generation_prompt %}{{- '<|im_start|>assistant\\n' }}"
                          "{%- if enable_thinking %}{{- '<think>' }}{%- else %}{{- '</think>' }}{%- endif %}"
                          "{%- endif %}", "<|im_start|>assistant\n</think>"),
    "switch in the system turn": ("{%- set ns = namespace(enable_thinking=true) %}{%- for m in messages %}"
                                  "{%- if m.role == 'system' and '/no_think' in m.content %}"
                                  "{%- set ns.enable_thinking = false %}{%- endif %}"
                                  "{{- '<|im_start|>' + m.role + '\\n' + m.content + '<|im_end|>\\n' }}{%- endfor %}"
                                  "{%- if add_generation_prompt %}{{- '<|im_start|>assistant\\n' }}"
                                  "{%- if ns.enable_thinking is false %}{{- '<think></think>' }}{%- else %}"
                                  "{{- '<think>\\n' }}{%- endif %}{%- endif %}", "<|im_start|>assistant\n<think>\n"),
    "raises without thinking": ("{%- if not enable_thinking %}{{ raise_exception('thinking must be on') }}"
                                "{% endif %}<think>", None),
}

# ---------------------------------------------------------------------------------------------------------------------
# a minimal GGUF writer: key/values and tensor infos, F32 tensors of zeros
# ---------------------------------------------------------------------------------------------------------------------
U8, I8, U16, I16, U32, I32, F32, BOOL, STR, ARR, U64, I64, F64 = range(13)
FMT = {U8: "B", I8: "b", U16: "H", I16: "h", U32: "I", I32: "i", F32: "f", BOOL: "?", U64: "Q", I64: "q", F64: "d"}


def enc_str(s, e: str = "<") -> bytes:
    raw = s.encode("utf-8") if isinstance(s, str) else bytes(s)
    return struct.pack(e + "Q", len(raw)) + raw


def enc_value(vtype: int, value, sub: int | None = None, e: str = "<") -> bytes:
    if vtype == ARR:
        head = struct.pack(e + "IQ", sub, len(value))
        if not value:
            return head
        if sub == STR:
            return head + b"".join(enc_str(v, e) for v in value)
        return head + struct.pack(f"{e}{len(value)}{FMT[sub]}", *value)
    if vtype == STR:
        return enc_str(value, e)
    return struct.pack(e + FMT[vtype], value)


def gguf_bytes(kvs, tensors=(), version: int = 3, e: str = "<", alignment: int = 32, with_data: bool = True) -> bytes:
    """kvs: (key, type, value[, element type]); tensors: (name, ne) of F32 tensors (zeros)."""
    out = [b"GGUF", struct.pack(e + "Iqq", version, len(tensors), len(kvs))]
    for kv in kvs:
        key, vtype, value = kv[:3]
        sub = kv[3] if len(kv) > 3 else None
        out += [enc_str(key, e), struct.pack(e + "I", vtype), enc_value(vtype, value, sub, e)]
    offset = 0
    for name, ne in tensors:
        out += [enc_str(name, e), struct.pack(e + "I", len(ne)), struct.pack(f"{e}{len(ne)}q", *ne),
                struct.pack(e + "IQ", 0, offset)]
        n = 4
        for d in ne:
            n *= d
        offset += n + (-n % alignment)
    head = b"".join(out)
    if not with_data:
        return head
    return head + b"\0" * (-len(head) % alignment) + b"\0" * offset


def write(path: Path, kvs, tensors=(), **kw) -> Path:
    path.write_bytes(gguf_bytes(kvs, tensors, **kw))
    return path


TOKENS = ["<|endoftext|>", "<|im_start|>", "<|im_end|>", "<think>", "</think>", "a", "b", "ab", "Ġx", "é", "日本"]


def model_kvs(block_count=None, nextn=None, pre="qwen4", template=None, expert_count=8, arch=D.ARCH):
    """The key/values of a qwen4exp file in the converter's order (detection reads a few of them)."""
    a = arch + "."
    kvs = [("general.architecture", STR, arch), ("general.type", STR, "model"), ("general.name", STR, "test")]
    if block_count is not None:
        kvs.append((a + "block_count", U32, block_count))
    kvs += [(a + "context_length", U32, 262144), (a + "embedding_length", U32, 64)]
    if expert_count is not None:
        kvs += [(a + "expert_count", U32, expert_count), (a + "expert_used_count", U32, 2)]
    if nextn is not None:
        kvs.append((a + "nextn_predict_layers", U32, nextn))
    kvs += [(a + "hyper_connection.count", U32, 4), (a + "attention.compress_ratios", ARR, [0, 0, 0, 4] * 2, I32),
            ("tokenizer.ggml.model", STR, "gpt2")]
    if pre is not None:
        kvs.append(("tokenizer.ggml.pre", STR, pre))
    kvs += [("tokenizer.ggml.tokens", ARR, TOKENS, STR), ("tokenizer.ggml.token_type", ARR, [3] * len(TOKENS), I32),
            ("tokenizer.ggml.merges", ARR, ["a b", "Ġ x"], STR), ("tokenizer.ggml.eos_token_id", U32, 2)]
    if template is not None:
        kvs.append(("tokenizer.chat_template", STR, template))
    return kvs


def trunk_tensors(n_layer: int, moe: bool = True, ple: bool = False) -> list:
    t = [("token_embd.weight", (4, 2))]
    for il in range(n_layer):
        t += [(f"blk.{il}.hc_attn_norm.weight", (4,)), (f"blk.{il}.attn_norm.weight", (4,))]
        t += ([(f"blk.{il}.ffn_gate_inp.weight", (4, 2)), (f"blk.{il}.ffn_down_exps.weight", (2, 4, 2))] if moe else
              [(f"blk.{il}.ffn_gate.weight", (4, 2)), (f"blk.{il}.ffn_down.weight", (2, 4))])
    if ple:
        t.append(("per_layer_token_embd.weight", (4, 3)))
    return t + [("hc_head_norm.weight", (4,)), ("output.weight", (4, 2))]


def mtp_tensors(il: int, moe: bool = True) -> list:
    """The MTP (NextN) layer blk.<il>, il = the trunk's layer count."""
    return [(f"blk.{il}.hc_attn_norm.weight", (4,)), (f"blk.{il}.nextn.eh_proj.weight", (8, 4)),
            (f"blk.{il}.nextn.enorm.weight", (4,)), (f"blk.{il}.nextn.hnorm.weight", (4,))] + \
        ([(f"blk.{il}.ffn_gate_inp.weight", (4, 2))] if moe else [])


def split_kvs(no: int, count: int, n_tensors: int) -> list:
    return [("split.no", U16, no), ("split.count", U16, count), ("split.tensors.count", I32, n_tensors)]


def differences(h: D.GGUFHeader, r) -> list:
    """What differs between this module's header and tools/qwen4/q4gguf.py's reader (numpy) of the same file."""
    diff = []
    if h.keys() != r.keys():
        diff.append(("keys", h.keys(), r.keys()))
    for key in r.keys():
        if h.get(key) != r.get(key):
            diff.append((key, h.get(key), r.get(key)))
    ours = [(t.name, tuple(t.ne), t.type, t.offset) for t in h.tensors.values()]
    theirs = [(t.name, tuple(t.ne), t.type, t.offset) for t in r.tensors]
    if ours != theirs:
        diff.append(("tensors", ours, theirs))
    if (h.version, h.n_kv, h.n_tensors, h.alignment) != (r.version, r.n_kv, r.n_tensors, r.alignment):
        diff.append(("counts", (h.version, h.n_kv, h.n_tensors, h.alignment),
                     (r.version, r.n_kv, r.n_tensors, r.alignment)))
    if r.n_tensors and h.data_offset != r.data_start:
        diff.append(("data offset", h.data_offset, r.data_start))
    return diff


def q4gguf():
    """tools/qwen4/q4gguf.py, or None without numpy."""
    try:
        import q4gguf as G
    except ImportError:  # pragma: no cover - CI has numpy
        return None
    return G


def array_head(key: str, count: int) -> bytes:
    """A GGUF whose one key/value is an array of `count` strings, the strings left out: what follows is the tail."""
    return b"GGUF" + struct.pack("<Iqq", 3, 0, 1) + enc_str(key) + struct.pack("<IIQ", ARR, STR, count)


class TempDir(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self._tmp.name)

    def tearDown(self):
        self._tmp.cleanup()


# ---------------------------------------------------------------------------------------------------------------------
# the header reader
# ---------------------------------------------------------------------------------------------------------------------
EVERY_TYPE = [
    ("t.u8", U8, 255), ("t.i8", I8, -128), ("t.u16", U16, 65535), ("t.i16", I16, -32768),
    ("t.u32", U32, 4294967295), ("t.i32", I32, -2147483648), ("t.f32", F32, 0.5), ("t.bool", BOOL, True),
    ("t.str", STR, "Grüße, 世界 <think></think>"), ("t.u64", U64, 2 ** 64 - 1), ("t.i64", I64, -(2 ** 63)),
    ("t.f64", F64, -1.25e300), ("t.empty", STR, ""),
    ("a.u8", ARR, [0, 1, 255], U8), ("a.i8", ARR, [-1, 2], I8), ("a.u16", ARR, [1, 65535], U16),
    ("a.i16", ARR, [-5], I16), ("a.u32", ARR, [0, 7, 4294967295], U32), ("a.i32", ARR, [-3, 3], I32),
    ("a.f32", ARR, [1.5, -2.0], F32), ("a.bool", ARR, [True, False, True], BOOL),
    ("a.str", ARR, ["", "ä", "<|im_start|>"], STR), ("a.u64", ARR, [0x9E3779B97F4A7C15], U64),
    ("a.i64", ARR, [-1, 2 ** 40], I64), ("a.f64", ARR, [0.1], F64), ("a.none", ARR, [], U32),
    ("a.nostr", ARR, [], STR),
]


class HeaderReader(TempDir):
    def test_every_value_type_in_v2_and_v3(self):
        tensors = [("one", (5,)), ("two", (3, 2)), ("three", (2, 1, 3)), ("four", (1, 2, 1, 2))]
        for version in (2, 3):
            for alignment in (32, 64):
                with self.subTest(version=version, alignment=alignment):
                    kvs = list(EVERY_TYPE) + ([("general.alignment", U32, alignment)] if alignment != 32 else [])
                    p = write(self.dir / f"v{version}-{alignment}.gguf", kvs, tensors, version=version,
                              alignment=alignment)
                    h = D.GGUFHeader(p)
                    self.assertEqual((h.version, h.n_kv, h.n_tensors, h.alignment), (version, len(kvs), 4, alignment))
                    self.assertEqual(h.keys(), [kv[0] for kv in kvs])
                    for kv in kvs:
                        self.assertEqual(h.get(kv[0]), kv[2], kv[0])
                        self.assertIn(kv[0], h)
                    self.assertEqual(h.type_of("a.str"), "array[string]")
                    self.assertEqual(h.type_of("t.u32"), "u32")
                    self.assertEqual(h.array_len("a.u32"), 3)
                    self.assertIsNone(h.array_len("t.u32"))
                    self.assertIsNone(h.get("missing"))
                    self.assertEqual(h.int_value("t.i64"), -(2 ** 63))
                    self.assertIsNone(h.int_value("t.str"))
                    self.assertIsNone(h.str_value("t.u8"))
                    self.assertEqual((h.head("a.u32", 2), h.head("a.str", 1), h.head("a.i8", 5), h.head("t.u8", 1)),
                                     ([0, 7], [""], [-1, 2], 255))
                    self.assertEqual([t.ne for t in h.tensors.values()], [ne for _, ne in tensors])
                    self.assertEqual([t.offset for t in h.tensors.values()], [i * alignment for i in range(4)])
                    self.assertEqual(h.data_offset % alignment, 0)
                    self.assertGreaterEqual(h.data_offset, h.header_size)
                    self.assertEqual(h.size, p.stat().st_size)

    def test_agrees_with_the_q4gguf_writer_and_reader(self):
        """tools/qwen4/q4gguf.py (numpy) writes every value type and tensors of three types; both readers agree."""
        G = q4gguf()
        if G is None:  # pragma: no cover
            self.skipTest("numpy is not installed")
        import numpy as np
        w = G.GGUFWriter(alignment=64)
        for kv in EVERY_TYPE:
            w.add(kv[0], kv[2], kv[1], kv[3] if len(kv) > 3 else None)
        w.add_tensor("token_embd.weight", np.ones((3, 4), np.float32))
        w.add_tensor("blk.0.ffn_down_exps.weight", np.zeros((2, 3, 32), np.float16))
        w.add_tensor("q8", bytes(34 * 2), ggml_type="Q8_0", ne=(64,))
        p = self.dir / "q4gguf.gguf"
        w.write(p)
        r = G.GGUFReader(p)
        try:
            self.assertEqual(differences(D.GGUFHeader(p), r), [])
        finally:
            r.close()

    def test_the_tensor_data_is_never_read(self):
        """A file that ends with its header (no tensor data at all) reads the same: only the header is read."""
        kvs = model_kvs(block_count=41, nextn=1, template=QWEN4_TEMPLATE)
        tensors = trunk_tensors(40) + mtp_tensors(40)
        whole = write(self.dir / "whole.gguf", kvs, tensors)
        cut = write(self.dir / "cut.gguf", kvs, tensors, with_data=False)
        a, b = D.GGUFHeader(whole), D.GGUFHeader(cut)
        self.assertEqual(b.size, b.header_size)
        self.assertLess(b.size, a.size)
        self.assertEqual(list(a.items()), list(b.items()))
        self.assertEqual(a.tensors, b.tensors)
        self.assertEqual(D.detect(cut).kind, D.QWEN4MOE)

    def test_damaged_files_are_refused_with_a_reason(self):
        good = gguf_bytes([("general.architecture", STR, "qwen4exp"), ("x", ARR, [1, 2, 3], U32)], [("t", (4,))],
                          with_data=False)
        tokens = array_head("tokenizer.ggml.tokens", 2)
        cases = {
            "empty": (b"", "not a GGUF"),
            "magic": (b"GGML" + good[4:], "not a GGUF"),
            "v1": (b"GGUF" + struct.pack("<I", 1) + good[8:], "version 1"),
            "v4": (b"GGUF" + struct.pack("<I", 4) + good[8:], "version 4"),
            "big-endian": (gguf_bytes([("general.architecture", STR, "qwen4exp")], e=">"), "big-endian"),
            "counts": (b"GGUF" + struct.pack("<Iqq", 3, 1 << 40, 1), "damaged"),
            "negative": (b"GGUF" + struct.pack("<Iqq", 3, -1, 1), "damaged"),
            "nested": (gguf_bytes([("x", ARR, [], ARR)]), "array of arrays"),
            "duplicate key": (gguf_bytes([("x", U8, 1), ("x", U8, 2)]), "comes twice"),
            "empty key": (gguf_bytes([("", U8, 1)]) + bytes(8), "key 0 is empty"),
            "NUL in a key": (gguf_bytes([("a\0b", U8, 1)]), "NUL byte"),
            "duplicate tensor": (gguf_bytes([], [("t", (4,)), ("t", (4,))]), "comes twice"),
            "long tensor name": (gguf_bytes([], [("t" * 64, (4,))]), "64 bytes long (gguf takes at most 63)"),
            "NUL in a tensor name": (gguf_bytes([], [("t\0", (4,))]), "NUL byte"),
            "value type": (b"GGUF" + struct.pack("<Iqq", 3, 0, 1) + enc_str("x") + struct.pack("<I", 13)
                           + b"\0" * 8, "unknown value type"),
            "array type": (gguf_bytes([("x", ARR, [], 13)]), "unknown type"),
            "dims": (gguf_bytes([], [("t", (1, 1, 1, 1, 1))]), "5 dimensions"),
            "alignment type": (gguf_bytes([("general.alignment", U64, 32)]), "not u32"),
            "alignment value": (gguf_bytes([("general.alignment", U32, 48)]), "power of two"),
            "string length": (b"GGUF" + struct.pack("<Iqq", 3, 0, 1) + struct.pack("<Q", 1 << 60) + b"x" * 16,
                              "past the end"),
            # a string array whose first length is damaged to 2^64-1 or 2^63 (the second string still follows): the
            # walk steps past any offset - refused, never an OverflowError
            "string array length 2^64-1": (tokens + struct.pack("<Q", 2 ** 64 - 1) + b"a" + enc_str("b"),
                                           "runs past the end of the file (1 of its 2 strings read)"),
            "string array length 2^63": (tokens + struct.pack("<Q", 2 ** 63) + b"a" + enc_str("b"),
                                         "runs past the end of the file (1 of its 2 strings read)"),
            "string array, last length": (tokens + enc_str("a") + struct.pack("<Q", 2 ** 64 - 1) + b"b",
                                          "runs past the end of the file"),
            "array count over gguf's limit": (array_head("x", (1 << 30) + 1), "gguf takes at most 1,073,741,824"),
            "array count past the end": (array_head("x", 1 << 29) + enc_str("a"), "it needs at least 4,294,967,296"),
            "numeric array past the end": (b"GGUF" + struct.pack("<Iqq", 3, 0, 1) + enc_str("x")
                                           + struct.pack("<IIQ", ARR, U64, 1 << 20) + b"\0" * 64,
                                           "it needs at least 8,388,608"),
        }
        for name, (data, why) in cases.items():
            with self.subTest(name):
                p = self.dir / "bad.gguf"
                p.write_bytes(data)
                with self.assertRaises(D.GGUFError) as cm:
                    D.GGUFHeader(p)
                self.assertIn(why, str(cm.exception))
                self.assertEqual(str(cm.exception), f"{p}: {cm.exception.reason}")
                d = D.detect(p)
                self.assertEqual(d.kind, D.INVALID)
                self.assertIn(why, d.reason)
                self.assertEqual(d.line(), f"bad.gguf: not a model - {d.reason}")    # (the path is not repeated)
                self.assertNotIn(str(self.dir), d.line())
        # every cut of a header is refused cleanly, never with another exception
        whole = gguf_bytes(model_kvs(block_count=41, nextn=1), trunk_tensors(2), with_data=False)
        for n in range(0, len(whole) - 1, 3):
            p = self.dir / "cut.gguf"
            p.write_bytes(whole[:n])
            with self.assertRaises(D.GGUFError, msg=f"cut at {n}"):
                D.GGUFHeader(p)
        d = D.detect(self.dir / "no such file.gguf")
        self.assertEqual(d.kind, D.INVALID)
        self.assertEqual(d.line(), "no such file.gguf: not a model - cannot be read (No such file or directory)")

    def test_every_string_length_of_an_array_damaged(self):
        """Each 8 bytes of the vocabulary overwritten in turn with 2^64-1, 2^63 or 2^32: refused or read, never
        another exception (a length in the middle of the array used to raise OverflowError)."""
        kvs = model_kvs(block_count=41, nextn=1, template=TOOL_TURN_ONLY)
        base = gguf_bytes(kvs, trunk_tensors(2), with_data=False)
        start = base.index(enc_str("tokenizer.ggml.tokens"))
        end = base.index(enc_str("tokenizer.ggml.token_type"))
        p = self.dir / "damaged.gguf"
        refused = 0
        for at in range(start, end - 8):
            for value in (2 ** 64 - 1, 2 ** 63, 2 ** 32):
                data = bytearray(base)
                struct.pack_into("<Q", data, at, value)
                p.write_bytes(data)
                try:
                    D.GGUFHeader(p)
                except D.GGUFError:
                    refused += 1
                d = D.detect(p)
                self.assertNotIn("\n", d.line())
        self.assertGreater(refused, 2 * (end - start))

    def test_random_damage_raises_only_gguf_errors(self):
        """A seeded fuzz: bytes flipped, u64 fields overwritten (2^63, 2^64-1 ...), bytes cut and inserted, 600
        times over three headers. GGUFHeader reads the file or raises GGUFError; detect() never raises."""
        rng = random.Random(20261204)
        bases = [
            gguf_bytes(model_kvs(block_count=41, nextn=1, template=TOOL_TURN_ONLY), trunk_tensors(2) + mtp_tensors(2),
                       with_data=False),
            gguf_bytes(list(EVERY_TYPE), [("one", (5,)), ("two", (3, 2))], version=2, with_data=False),
            gguf_bytes(split_kvs(1, 3, 4) + [("general.alignment", U32, 64)], [("per_layer_token_embd.weight", (4, 3))],
                       alignment=64, with_data=False),
        ]
        p = self.dir / "fuzz.gguf"
        read = refused = 0
        for it in range(600):
            data = bytearray(rng.choice(bases))
            for _ in range(rng.randint(1, 4)):
                op, i = rng.random(), rng.randrange(len(data))
                if op < 0.45:
                    data[i] = rng.randrange(256)
                elif op < 0.7:
                    struct.pack_into("<Q", data, min(i, len(data) - 8), rng.choice(
                        [0, 1, 2 ** 31, 2 ** 32 - 1, 2 ** 63 - 1, 2 ** 63, 2 ** 64 - 1, rng.randrange(2 ** 64)]))
                elif op < 0.85:
                    del data[i:i + rng.randint(1, 16)]
                else:
                    data[i:i] = bytes(rng.randrange(256) for _ in range(rng.randint(1, 16)))
            p.write_bytes(data)
            try:
                D.GGUFHeader(p)
                read += 1
            except D.GGUFError:
                refused += 1
            except Exception as e:  # noqa: BLE001 - the failure this test is for
                self.fail(f"case {it} (seed 20261204): GGUFHeader raised {type(e).__name__}: {e}")
            try:
                d = D.detect(p)
            except Exception as e:  # noqa: BLE001
                self.fail(f"case {it} (seed 20261204): detect raised {type(e).__name__}: {e}")
            self.assertNotIn("\n", d.line())
        self.assertGreater(read, 20)
        self.assertGreater(refused, 300)

    def test_a_damaged_count_over_a_zero_tail_is_refused_at_once(self):
        """A string array's count damaged in a file whose tail is zeros (a sparse or zeroed model file): gguf.cpp's
        limits refuse it before anything is read; a count that fits is walked over the zeros at once, and never more
        than MAX_HEADER_BYTES is buffered."""
        def zero_tail(count: int, size: int) -> Path:
            p = self.dir / "tail.gguf"
            with open(p, "wb") as f:
                f.write(array_head("tokenizer.ggml.tokens", count))
                f.truncate(size)                   # (sparse where the file system can)
            return p

        for count, why in ((1 << 40, "gguf takes at most 1,073,741,824"),
                           ((1 << 30) - 1, "runs past the end of the file (it needs at least 8,589,934,584 bytes")):
            with self.subTest(count=count):
                p = zero_tail(count, 64 << 20)
                t0 = time.perf_counter()
                with self.assertRaises(D.GGUFError) as cm:
                    D.GGUFHeader(p)
                self.assertLess(time.perf_counter() - t0, 0.5)
                self.assertIn(why, str(cm.exception))
        # 4M empty strings over 32 MiB of zeros: a valid array, stepped over at once rather than 8 bytes at a time
        p = zero_tail(1 << 22, (32 << 20) + 4096)
        t0 = time.perf_counter()
        h = D.GGUFHeader(p)
        self.assertLess(time.perf_counter() - t0, 3.0)
        self.assertEqual((h.array_len("tokenizer.ggml.tokens"), h.header_size),
                         (1 << 22, len(array_head("tokenizer.ggml.tokens", 0)) + (32 << 20)))
        self.assertEqual(h.head("tokenizer.ggml.tokens", 3), ["", "", ""])
        self.assertEqual(D.detect(p).kind, D.OTHER)
        # the reader's own bound (1 MiB here): an array that cannot fit is refused before it is read, and a walk
        # that crosses the bound stops there
        with mock.patch.object(D, "MAX_HEADER_BYTES", 1 << 20):
            with self.assertRaises(D.GGUFError) as cm:
                D.GGUFHeader(zero_tail(200_000, 4 << 20))
            self.assertIn("longer than 1,048,576 bytes", str(cm.exception))
            p = self.dir / "long.gguf"
            p.write_bytes(array_head("x", 2) + enc_str(b"a" * 700_000) + enc_str(b"b" * 700_000))
            with self.assertRaises(D.GGUFError) as cm:
                D.GGUFHeader(p)
            self.assertIn("longer than 1,048,576 bytes", str(cm.exception))

    def test_a_reader_failure_is_named_not_raised(self):
        """Out of memory becomes a GGUFError; any other failure inside the reader (a bug) makes the file INVALID, or a
        listed problem of a split model's part, with its name - detect() never raises for a file."""
        p = write(self.dir / "Q4-00001-of-00002.gguf", model_kvs(41, 1) + split_kvs(0, 2, 1), trunk_tensors(1))
        write(self.dir / "Q4-00002-of-00002.gguf", split_kvs(1, 2, 1), [("x", (4,))])
        with mock.patch.object(D.GGUFHeader, "_parse", side_effect=MemoryError):
            with self.assertRaises(D.GGUFError) as cm:
                D.GGUFHeader(p)
            self.assertIn("out of memory", str(cm.exception))
        with mock.patch.object(D.GGUFHeader, "_parse", side_effect=ZeroDivisionError("a bug")):
            d = D.detect(p)
        self.assertEqual((d.kind, d.reason), (D.INVALID, "unreadable GGUF header (ZeroDivisionError: a bug)"))
        first = D.GGUFHeader(p)
        with mock.patch.object(D.GGUFHeader, "_parse", side_effect=ZeroDivisionError("a bug")):
            m = D.GGUFModel(p, first)
        self.assertEqual(m.problems, ["Q4-00002-of-00002.gguf: unreadable GGUF header (ZeroDivisionError: a bug)"])
        self.assertEqual(m.missing, [str(self.dir / "Q4-00002-of-00002.gguf")])

    def test_a_big_vocabulary_is_read_quickly(self):
        """250k tokens and 250k merges (a Qwen vocabulary has ~248k) and 1167 tensor infos: a real model's header."""
        n = 250_000
        tokens = [f"t{i:x}" + "é" * (i % 5) for i in range(n)]
        kvs = [kv for kv in model_kvs(block_count=41, nextn=1, template=QWEN4_TEMPLATE)
               if not kv[0].startswith("tokenizer.ggml.")] + [
            ("tokenizer.ggml.model", STR, "gpt2"), ("tokenizer.ggml.pre", STR, "qwen4"),
            ("tokenizer.ggml.tokens", ARR, tokens, STR), ("tokenizer.ggml.token_type", ARR, [1] * n, I32),
            ("tokenizer.ggml.merges", ARR, [f"m{i} n{i}" for i in range(n)], STR)]
        tensors = [(f"blk.{il}.w{j}.weight", (4,)) for il in range(40) for j in range(29)] + trunk_tensors(1)
        p = write(self.dir / "big.gguf", kvs, tensors, with_data=False)
        best = float("inf")
        for _ in range(3):
            t0 = time.perf_counter()
            h = D.GGUFHeader(p)
            best = min(best, time.perf_counter() - t0)
        # (about 0.1 s here: the bound is generous, it catches a reader that went quadratic)
        self.assertLess(best, 2.0, f"{p.stat().st_size:,} bytes of header read in {best:.2f} s")
        self.assertEqual(h.array_len("tokenizer.ggml.tokens"), n)
        got = h.get("tokenizer.ggml.tokens")
        self.assertEqual((got[0], got[123_457], got[-1]), (tokens[0], tokens[123_457], tokens[-1]))
        self.assertEqual(h.get("tokenizer.ggml.merges")[-1], f"m{n - 1} n{n - 1}")
        self.assertEqual(len(h.tensors), len(tensors))
        t0 = time.perf_counter()
        d = D.detect(p)
        self.assertEqual((d.kind, d.signal), (D.QWEN4MOE, D.SIG_PRE))
        self.assertLess(time.perf_counter() - t0, 3.0)

    def test_numbered_parts(self):
        """Key/values in the first part, tensors in any part; missing and mismatched parts are listed."""
        tensors = trunk_tensors(3) + mtp_tensors(3)
        kvs = model_kvs(block_count=4, nextn=1, template=QWEN4_TEMPLATE)
        parts = [self.dir / f"Q4-{i:05d}-of-00003.gguf" for i in (1, 2, 3)]
        write(parts[0], kvs + split_kvs(0, 3, len(tensors)), [])            # (as unsloth's: no tensor in the first)
        write(parts[1], split_kvs(1, 3, len(tensors)), tensors[:5])
        write(parts[2], split_kvs(2, 3, len(tensors)), tensors[5:])
        m = D.GGUFModel(parts[0])
        self.assertEqual((m.paths, m.missing, m.problems), ([str(p) for p in parts], [], []))
        self.assertEqual(list(m.tensors), [t for t, _ in tensors])
        self.assertEqual(m.get("qwen4exp.block_count"), 4)
        self.assertTrue(m.complete)
        self.assertEqual(D.split_names(str(parts[0]), 3), [str(p) for p in parts])
        self.assertIsNone(D.split_names(str(parts[1]), 3))
        self.assertIsNone(D.split_names(str(parts[0]), 4))
        self.assertEqual(D.first_part_name(str(parts[2])), str(parts[0]))
        self.assertIsNone(D.first_part_name(str(self.dir / "Q4.gguf")))
        # a part with the wrong number, a tensor in two parts
        write(parts[2], split_kvs(1, 3, len(tensors)), tensors[4:])
        m = D.GGUFModel(parts[0])
        self.assertTrue(any("split.no is 1, not 2" in x for x in m.problems), m.problems)
        self.assertTrue(any("in another part too" in x for x in m.problems), m.problems)
        # a damaged part, then a missing one
        parts[2].write_bytes(b"GGUF")
        m = D.GGUFModel(parts[0])
        self.assertEqual(m.missing, [str(parts[2])])
        self.assertEqual(m.problems, ["Q4-00003-of-00003.gguf: not a GGUF file (4 bytes)"])
        parts[2].unlink()
        m = D.GGUFModel(parts[0])
        self.assertEqual((m.missing, m.complete), ([str(parts[2])], False))
        # split.count on a name that is not llama.cpp's <name>-00001-of-0000N.gguf: the other parts cannot be found
        odd = write(self.dir / "Q4-001-of-003.gguf", kvs + split_kvs(0, 3, len(tensors)), tensors[:2])
        m = D.GGUFModel(odd)
        self.assertEqual(m.missing, ["part 2 of 3", "part 3 of 3"])
        self.assertIn("cannot be found", m.problems[0])


# ---------------------------------------------------------------------------------------------------------------------
# the template probe
# ---------------------------------------------------------------------------------------------------------------------
class TemplateProbe(unittest.TestCase):
    def need_jinja(self):
        if not HAVE_JINJA:  # pragma: no cover - CI installs jinja2
            self.skipTest("jinja2 is not installed")

    def test_qwen4_template(self):
        """The specification's template: thinking off renders <think></think> (the PR's test-chat.cpp asserts
        exactly this generation prompt), and it has the <|im_start|>tool turn."""
        self.need_jinja()
        self.assertEqual(D.thinking_off_generation_prompt(QWEN4_TEMPLATE), QWEN4_THINKING_OFF)
        self.assertEqual(D.template_compact_think(QWEN4_TEMPLATE), (True, D.PROBE_RENDERED))
        self.assertTrue(D.has_tool_turn(QWEN4_TEMPLATE))

    def test_the_tiny_models_carry_the_specification_template(self):
        self.assertEqual(hashlib.sha256(QWEN4_TEMPLATE.encode("utf-8")).hexdigest(),
                         MANIFEST["tokenizer"]["chat_template_sha256"])

    def test_qwen38_template(self):
        """Qwen3.8's (the template serve/test_qwen_template.py checks): thinking off is <think>\\n\\n</think>\\n\\n,
        tool results go in a user turn - no Qwen4 signal."""
        self.need_jinja()
        self.assertEqual(D.thinking_off_generation_prompt(QWEN38_TEMPLATE), QWEN38_THINKING_OFF)
        self.assertEqual(D.template_compact_think(QWEN38_TEMPLATE), (False, D.PROBE_RENDERED))
        self.assertFalse(D.has_tool_turn(QWEN38_TEMPLATE))

    def test_a_template_that_forces_thinking(self):
        self.need_jinja()
        self.assertEqual(D.thinking_off_generation_prompt(FORCED_THINKING), "<|im_start|>assistant\n<think>\n")
        self.assertEqual(D.template_compact_think(FORCED_THINKING), (False, D.PROBE_RENDERED))

    def test_pinned_cases_render_as_llama_cpp_renders_them(self):
        """Each case's generation prompt is the one llama.cpp c1ba741d's probe gave (checked once against
        common_chat_template_generation_prompt); the probe holds exactly when it ends in <think></think>."""
        self.need_jinja()
        for name, (source, want) in PROBE_CASES.items():
            with self.subTest(name):
                self.assertEqual(D.thinking_off_generation_prompt(source), want)
                holds = want is not None and want.endswith("<think></think>")
                self.assertEqual(D.template_compact_think(source),
                                 (holds, D.PROBE_RENDERED if want is not None else D.PROBE_UNRENDERABLE))

    def test_templates_the_probe_cannot_render_give_no_signal(self):
        self.need_jinja()
        broken = "<think>{% if %}"
        self.assertIsNone(D.thinking_off_generation_prompt(broken))
        self.assertEqual(D.template_compact_think(broken), (False, D.PROBE_UNRENDERABLE))
        self.assertEqual(D.template_compact_think("{{ messages[0].content }}"), (False, D.PROBE_NO_THINK))

    def test_a_template_that_reads_typed_content_only(self):
        self.need_jinja()
        typed = ("{%- for m in messages %}{{- '<|im_start|>' + m.role + '\\n' + m.content[0].text + '<|im_end|>\\n' }}"
                 "{%- endfor %}{%- if add_generation_prompt %}{{- '<|im_start|>assistant\\n<think>' }}"
                 "{%- if enable_thinking is false %}{{- '</think>' }}{%- endif %}{%- endif %}")
        self.assertEqual(D.thinking_off_generation_prompt(typed), QWEN4_THINKING_OFF)

    def test_the_tool_turn(self):
        self.assertTrue(D.has_tool_turn("{{- '<|im_start|>tool\\n' + content }}"))
        self.assertTrue(D.has_tool_turn("<|im_start|>tool\n{{ content }}"))
        self.assertFalse(D.has_tool_turn("{{- '<|im_start|>tool_response\\n' }}"))
        self.assertFalse(D.has_tool_turn("{{- '<|im_start|>user\\n<tool_response>\\n' }}"))   # (Qwen3.8's)
        self.assertFalse(D.has_tool_turn("{{- '<|im_start|>' + message.role + '\\n' }}"))
        self.assertFalse(D.has_tool_turn("{{- '<|im_start|>tools' }}"))

    def test_without_jinja2_nothing_is_guessed_from_the_text(self):
        """The probe is a render: without jinja2 it gives no signal, whatever the template spells."""
        with mock.patch.object(D, "_jinja_env", return_value=None):
            self.assertIsNone(D.thinking_off_generation_prompt(QWEN4_TEMPLATE))
            for source in (QWEN4_TEMPLATE, QWEN38_TEMPLATE, PROBE_CASES["compact then newlines"][0]):
                self.assertEqual(D.template_compact_think(source), (False, D.PROBE_NO_JINJA2))
            self.assertEqual(D.template_compact_think("no think here"), (False, D.PROBE_NO_THINK))


# ---------------------------------------------------------------------------------------------------------------------
# the decision (docs/QWEN4MOE_PLAN.md 2.3, every case it lists)
# ---------------------------------------------------------------------------------------------------------------------
class Decision(TempDir):
    def check(self, det: D.Detection, kind: str, signal: str | None = None, n_layer: int | None = None) -> None:
        self.assertEqual(det.kind, kind, det.line())
        self.assertEqual(det.signal, signal, det.line())
        if n_layer is not None:
            self.assertEqual(det.n_layer, n_layer)
        self.assertEqual(det.family, D.FAMILY.get(kind))
        self.assertEqual(det.is_model, kind in D.MODEL_KINDS)
        line = det.line()
        self.assertNotIn("\n", line)
        self.assertTrue(line.startswith(det.name + ": "), line)

    def model(self, name: str, block_count: int, nextn: int | None, pre: str | None, template: str | None,
              expert_count: int | None = 8, moe: bool = True, mtp: bool = True, ple: bool = False) -> Path:
        n_layer = block_count - (nextn or 0)
        tensors = trunk_tensors(n_layer, moe, ple) + (mtp_tensors(n_layer, moe) if nextn and mtp else [])
        return write(self.dir / name, model_kvs(block_count, nextn, pre, template, expert_count), tensors)

    def test_qwen38_with_its_mtp_layer_stays_on_its_engine(self):
        """CYBER-FROST's GGUF: block_count 49 with nextn_predict_layers 1 - 48 trunk layers, never 49."""
        p = self.model("CYBER-FROST-3.8-PS-GUFF-Q5_K_M.gguf", 49, 1, "qwen35", QWEN38_TEMPLATE)
        d = D.detect(p, all_signals=True)
        self.check(d, D.QWEN38, None, 48)
        self.assertEqual((d.block_count, d.nextn, d.signals, d.has_mtp), (49, 1, [], True))
        self.assertIn("Maya's Qwen3.8 engine", d.line())
        self.check(D.detect(p), D.QWEN38, None, 48)
        if HAVE_JINJA:
            self.assertEqual(d.probe, D.PROBE_RENDERED)
            self.assertIn("no Qwen4 signal (pre qwen35; the chat template renders no <think></think> with thinking "
                          "off and has no <|im_start|>tool turn; 48 trunk layers)", d.line())

    def test_qwen38_with_48_layers(self):
        d = D.detect(self.model("Qwen3.8.gguf", 48, None, "qwen35", QWEN38_TEMPLATE), all_signals=True)
        self.check(d, D.QWEN38, None, 48)
        self.assertEqual((d.nextn, d.has_mtp), (0, False))
        # with a template that forces thinking (as CYBER-FROST's), or none at all: still Qwen3.8
        self.check(D.detect(self.model("forced.gguf", 49, 1, "qwen35", FORCED_THINKING)), D.QWEN38, None, 48)
        d = D.detect(self.model("none.gguf", 49, 1, None, None))
        self.check(d, D.QWEN38, None, 48)
        self.assertEqual(d.probe, D.PROBE_NO_TEMPLATE)
        self.assertIn("no Qwen4 signal (pre absent; no chat template; 48 trunk layers)", d.line())

    def test_qwen4_40_plus_1_with_the_qwen4_pre(self):
        p = self.model("Qwen4-35B-A3B-Q4_K_M.gguf", 41, 1, "qwen4", QWEN4_TEMPLATE)
        d = D.detect(p)
        self.check(d, D.QWEN4MOE, D.SIG_PRE, 40)
        self.assertIsNone(d.probe)                # (the pre decided: the template was not rendered)
        self.assertIn('decided by tokenizer.ggml.pre "qwen4"', d.line())
        d = D.detect(p, all_signals=True)
        self.assertEqual(d.signals, [D.SIG_PRE, *THINK, D.SIG_TOOL, D.SIG_TRUNK])
        self.assertTrue(d.has_mtp)

    def test_qwen4_40_without_the_pre(self):
        # the converter writes another pre when tokenizer.json has no ignore_merges: the template decides, or the layers
        d = D.detect(self.model("a.gguf", 41, 1, "qwen35", QWEN4_TEMPLATE))
        self.check(d, D.QWEN4MOE, (THINK or [D.SIG_TOOL])[0], 40)
        if HAVE_JINJA:
            self.assertIn("<think></think>", d.line())
        d = D.detect(self.model("b.gguf", 40, None, "qwen35", None))
        self.check(d, D.QWEN4MOE, D.SIG_TRUNK, 40)
        self.assertIn("trunk layers (40, Qwen3.8 has 48)", d.line())
        self.check(D.detect(self.model("c.gguf", 40, None, None, QWEN38_TEMPLATE)), D.QWEN4MOE, D.SIG_TRUNK, 40)

    def test_qwen4_with_48_trunk_layers_by_its_template(self):
        p = self.model("q4-48.gguf", 49, 1, "qwen35", QWEN4_TEMPLATE)
        self.check(D.detect(p), D.QWEN4MOE, (THINK or [D.SIG_TOOL])[0], 48)
        self.assertEqual(D.detect(p, all_signals=True).signals, [*THINK, D.SIG_TOOL])
        # the tool turn alone (a template whose thinking is not compact)
        self.check(D.detect(self.model("tool.gguf", 48, None, "qwen35", TOOL_TURN_ONLY)), D.QWEN4MOE, D.SIG_TOOL, 48)
        # compact thinking alone (no tool turn): the render decides; without jinja2 nothing does, and the line says
        # the template was not rendered
        compact = self.model("compact.gguf", 49, 1, "qwen35", PROBE_CASES["split literals"][0])
        if HAVE_JINJA:
            self.check(D.detect(compact), D.QWEN4MOE, D.SIG_THINK, 48)
        with mock.patch.object(D, "_jinja_env", return_value=None):
            self.check(D.detect(p), D.QWEN4MOE, D.SIG_TOOL, 48)       # (Qwen4's template: its tool turn decides)
            d = D.detect(compact)
            self.check(d, D.QWEN38, None, 48)
            self.assertEqual(d.probe, D.PROBE_NO_JINJA2)
            self.assertIn("the chat template was not rendered (jinja2 is not installed)", d.line())

    def test_dense_files_are_refused(self):
        for name, count, why in (("dense-0.gguf", 0, "expert_count is 0"),
                                 ("dense-nokey.gguf", None, "no expert_count key"),
                                 ("dense-norouter.gguf", 8, "no blk.0.ffn_gate_inp.weight")):
            with self.subTest(name):
                d = D.detect(self.model(name, 40, None, "qwen4", QWEN4_TEMPLATE, expert_count=count, moe=False))
                self.check(d, D.DENSE, D.SIG_PRE, 40)
                self.assertTrue(d.refused)
                self.assertIn(why, d.line())
                self.assertRegex(d.line(), r"^dense-\w+\.gguf: refused - a dense Qwen4 model \(.*\); "
                                           r"Maya runs the Qwen4 MoE models only$")
        self.assertEqual([d.kind for d in D.qwen4_models(self.dir)], [D.DENSE] * 3)

    def test_a_ple_table_is_no_model(self):
        # the converter's --ple-only file: the model's key/values, one tensor
        p = write(self.dir / "ple-Qwen4-35B-A3B-F16.gguf", model_kvs(41, 1, "qwen4", QWEN4_TEMPLATE),
                  [("per_layer_token_embd.weight", (4, 3))])
        self.check(D.detect(p), D.PLE_TABLE)
        # unsloth's Qwen3.8 (tools/qwen/download_unsloth.json): the table alone in the third part, split key/values only
        p = write(self.dir / "Qwen3.8-Flash-Next-UD-IQ2_XS-00003-of-00003.gguf", split_kvs(2, 3, 9),
                  [("per_layer_token_embd.weight", (4, 3))])
        d = D.detect(p)
        self.check(d, D.PLE_TABLE)
        self.assertIn("PLE table", d.line())
        # unsloth's Qwen4 engram tables (engram/*.gguf_file): split key/values only, split.count 1
        self.check(D.detect(write(self.dir / "Qwen4-35B-A3B-engram-BF16.gguf_file", split_kvs(0, 1, 882),
                                  [("per_layer_token_embd.weight", (4, 3))])), D.PLE_TABLE)
        # the table beside other tensors is part of a model, not a table file
        self.assertNotEqual(D.detect(self.model("with-table.gguf", 41, 1, "qwen4", None, ple=True)).kind,
                            D.PLE_TABLE)
        # another architecture's file with that one tensor (Gemma 3n has a per_layer_token_embd too): not decided here
        d = D.detect(write(self.dir / "gemma3n-ple.gguf", [("general.architecture", STR, "gemma3n")],
                           [("per_layer_token_embd.weight", (4, 3))]))
        self.check(d, D.OTHER)
        self.assertIn("'gemma3n'", d.line())

    def test_an_mtp_only_file_is_no_model(self):
        # the converter's --mtp file of a Qwen4: the model's key/values, the MTP layer and the shared tensors
        p = write(self.dir / "mtp-Qwen4-35B-A3B-F16.gguf", model_kvs(41, 1, "qwen4", QWEN4_TEMPLATE),
                  [("token_embd.weight", (4, 2))] + mtp_tensors(40) + [("output.weight", (4, 2))])
        d = D.detect(p)
        self.check(d, D.MTP_ONLY)
        self.assertIn("MTP-only", d.line())
        # unsloth's Qwen3.8 MTP head (mtp-Qwen3.8-Flash-Next-Q8_0.gguf): block_count 49, blk.48 alone
        p = write(self.dir / "mtp-Qwen3.8-Flash-Next-Q8_0.gguf", model_kvs(49, 1, "qwen35", QWEN38_TEMPLATE),
                  mtp_tensors(48))
        self.check(D.detect(p), D.MTP_ONLY)
        # no trunk and no MTP layer either; no tensors at all
        self.check(D.detect(write(self.dir / "odd.gguf", model_kvs(40, None), [("token_embd.weight", (4, 2))])),
                   D.NOT_A_MODEL)
        self.check(D.detect(write(self.dir / "vocab.gguf", model_kvs(41, 1), [])), D.NO_TENSORS)

    def split_model(self, prefix: str, block_count: int, nextn: int, pre: str, template: str) -> list:
        """unsloth's layout: part 1 the key/values only, part 2 the weights, part 3 the PLE table alone."""
        weights = trunk_tensors(block_count - nextn)
        n = len(weights) + 1
        parts = [self.dir / f"{prefix}-{i:05d}-of-00003.gguf" for i in (1, 2, 3)]
        write(parts[0], model_kvs(block_count, nextn, pre, template) + split_kvs(0, 3, n), [])
        write(parts[1], split_kvs(1, 3, n), weights)
        write(parts[2], split_kvs(2, 3, n), [("per_layer_token_embd.weight", (4, 3))])
        return parts

    def test_split_models(self):
        parts = self.split_model("Qwen3.8-Flash-Next-UD-IQ2_XS", 49, 1, "qwen35", QWEN38_TEMPLATE)
        d = D.detect(parts[0])
        self.check(d, D.QWEN38, None, 48)
        self.assertEqual((d.files, d.missing, d.problems), ([str(p) for p in parts], [], []))
        self.assertFalse(d.has_mtp)               # (its MTP head is the separate mtp-*.gguf)
        q4 = self.split_model("Qwen4-35B-A3B-Q8_0", 41, 1, "qwen4", QWEN4_TEMPLATE)
        self.check(D.detect(q4[0]), D.QWEN4MOE, D.SIG_PRE, 40)
        # a later part alone: read through the first
        d = D.detect(q4[1])
        self.check(d, D.PART)
        self.assertEqual(d.first_part, str(q4[0]))
        self.assertIn("part 2 of 3", d.line())
        # a missing part: decided from the key/values, the tensors not checked, the part named
        q4[1].unlink()
        d = D.detect(q4[0])
        self.check(d, D.QWEN4MOE, D.SIG_PRE, 40)
        self.assertEqual(d.missing, [str(q4[1])])
        self.assertIn("missing: Qwen4-35B-A3B-Q8_0-00002-of-00003.gguf", d.line())
        self.assertIn("parts missing", d.line())
        # a first part that holds the PLE table alone still opens its model (the table is not a file of its own)
        weights = trunk_tensors(40)
        first = self.dir / "Q4-PLE-FIRST-00001-of-00002.gguf"
        write(first, model_kvs(41, 1, "qwen4", QWEN4_TEMPLATE) + split_kvs(0, 2, len(weights) + 1),
              [("per_layer_token_embd.weight", (4, 3))])
        write(self.dir / "Q4-PLE-FIRST-00002-of-00002.gguf", split_kvs(1, 2, len(weights) + 1), weights)
        d = D.detect(first)
        self.check(d, D.QWEN4MOE, D.SIG_PRE, 40)
        self.assertEqual((len(d.files), d.problems), (2, []))

    def test_other_architectures_and_bad_layer_counts(self):
        d = D.detect(write(self.dir / "glm.gguf", model_kvs(48, 1, arch="glm5-next"), trunk_tensors(1)))
        self.check(d, D.OTHER)
        self.assertIn("'glm5-next'", d.line())
        self.check(D.detect(write(self.dir / "noarch.gguf", [("x", U8, 1)], [("t", (4,))])), D.OTHER)
        d = D.detect(write(self.dir / "nolayers.gguf", model_kvs(None, None), trunk_tensors(1)))
        self.check(d, D.INVALID)
        self.assertIn("block_count", d.line())
        d = D.detect(write(self.dir / "toomany.gguf", model_kvs(2, 3), trunk_tensors(1)))
        self.check(d, D.INVALID)
        self.assertIn("nextn_predict_layers is 3", d.line())

    def test_a_folder(self):
        """What choose_family sees for a --model-dir: each model once, its companion files named as such."""
        self.model("Qwen4-35B-A3B-Q4_K_M.gguf", 41, 1, "qwen4", QWEN4_TEMPLATE, mtp=False)
        write(self.dir / "mtp-Qwen4-35B-A3B-F16.gguf", model_kvs(41, 1), mtp_tensors(40))
        write(self.dir / "ple-Qwen4-35B-A3B-F16.gguf", model_kvs(41, 1), [("per_layer_token_embd.weight", (4, 3))])
        self.split_model("Qwen3.8-Flash-Next-UD-IQ2_XS", 49, 1, "qwen35", QWEN38_TEMPLATE)
        (self.dir / "broken.gguf").write_bytes(b"not a gguf")
        write(self.dir / "glm.gguf", model_kvs(48, 1, arch="glm5-next"), trunk_tensors(1))
        (self.dir / "notes.txt").write_text("not read")
        got = {d.name: d.kind for d in D.scan(self.dir)}
        self.assertEqual(got, {"Qwen4-35B-A3B-Q4_K_M.gguf": D.QWEN4MOE, "mtp-Qwen4-35B-A3B-F16.gguf": D.MTP_ONLY,
                               "ple-Qwen4-35B-A3B-F16.gguf": D.PLE_TABLE,
                               "Qwen3.8-Flash-Next-UD-IQ2_XS-00001-of-00003.gguf": D.QWEN38,
                               "broken.gguf": D.INVALID, "glm.gguf": D.OTHER})
        self.assertEqual([d.name for d in D.qwen4_models(self.dir)], ["Qwen4-35B-A3B-Q4_K_M.gguf"])
        self.assertEqual([d.kind for d in D.scan(self.dir / "glm.gguf")], [D.OTHER])
        # its MTP head, beside it (the model's own files hold no MTP layer: written with mtp=False)
        model = D.qwen4_models(self.dir)[0]
        self.assertFalse(model.has_mtp)
        self.assertEqual([d.name for d in D.mtp_heads(model)], ["mtp-Qwen4-35B-A3B-F16.gguf"])
        # a later part whose first part is not there is listed
        (self.dir / "Qwen3.8-Flash-Next-UD-IQ2_XS-00001-of-00003.gguf").unlink()
        kinds = {d.name: d.kind for d in D.scan(self.dir)}
        self.assertEqual(kinds["Qwen3.8-Flash-Next-UD-IQ2_XS-00002-of-00003.gguf"], D.PART)
        self.assertEqual(kinds["Qwen3.8-Flash-Next-UD-IQ2_XS-00003-of-00003.gguf"], D.PLE_TABLE)
        self.assertEqual([d.kind for d in D.scan(self.dir / "no such folder")], [D.INVALID])

    def test_a_download_with_a_folder_per_quant(self):
        """unsloth/Qwen4-35B-A3B-GGUF's layout, header-only: <repo>/<quant>/<name>-0000N-of-00002.gguf (the second part
        the PLE table alone), <repo>/MTP/mtp-*.gguf, <repo>/engram/*.gguf_file (other PLE tables), the mmproj files
        at the top. A --model-dir of the download or of one quant's folder finds its models; the MTP head is found in
        the sibling MTP folder."""
        repo = self.dir / "unsloth-Qwen4-35B-A3B-GGUF"
        weights = trunk_tensors(40) + mtp_tensors(40)
        firsts = {}
        for quant in ("UD-Q4_K_XL", "Q8_0"):
            (repo / quant).mkdir(parents=True)
            parts = [repo / quant / f"Qwen4-35B-A3B-{quant}-{i:05d}-of-00002.gguf" for i in (1, 2)]
            write(parts[0], model_kvs(41, 1, "qwen4", QWEN4_TEMPLATE, 256) + split_kvs(0, 2, len(weights) + 1),
                  weights, with_data=False)
            write(parts[1], split_kvs(1, 2, len(weights) + 1), [("per_layer_token_embd.weight", (4, 3))],
                  with_data=False)
            firsts[quant] = parts[0]
        (repo / "MTP").mkdir()
        head = write(repo / "MTP" / "mtp-Qwen4-35B-A3B-Q8_0.gguf", model_kvs(41, 1, "qwen4", QWEN4_TEMPLATE, 256),
                     [("output.weight", (4, 2)), ("token_embd.weight", (4, 2))] + mtp_tensors(40), with_data=False)
        write(repo / "MTP" / "mtp-Qwen3.8-Flash-Next-Q8_0.gguf", model_kvs(49, 1, "qwen35"), mtp_tensors(48))
        (repo / "engram").mkdir()
        write(repo / "engram" / "Qwen4-35B-A3B-engram-BF16.gguf_file", split_kvs(0, 1, 882),
              [("per_layer_token_embd.weight", (4, 3))])
        write(repo / "mmproj-F16.gguf", [("general.architecture", STR, "clip")], [("v.patch_embd.weight", (4, 2))])
        (repo / ".cache" / "huggingface").mkdir(parents=True)          # (huggingface_hub's, never scanned)
        write(repo / ".cache" / "huggingface" / "stray.gguf", model_kvs(41, 1), trunk_tensors(1))

        self.assertEqual([(d.name, d.kind) for d in D.scan(repo)], [("mmproj-F16.gguf", D.OTHER)])
        got = {d.name: d.kind for d in D.scan(repo, subfolders=True)}
        q8, q4 = (os.path.join(q, f"Qwen4-35B-A3B-{q}-00001-of-00002.gguf") for q in ("Q8_0", "UD-Q4_K_XL"))
        self.assertEqual(got, {"mmproj-F16.gguf": D.OTHER, q8: D.QWEN4MOE, q4: D.QWEN4MOE,
                               os.path.join("MTP", "mtp-Qwen4-35B-A3B-Q8_0.gguf"): D.MTP_ONLY,
                               os.path.join("MTP", "mtp-Qwen3.8-Flash-Next-Q8_0.gguf"): D.MTP_ONLY})
        found = D.qwen4_models(repo)
        self.assertEqual([d.name for d in found], [q8, q4])
        for d, quant in zip(found, ("Q8_0", "UD-Q4_K_XL")):
            with self.subTest(quant):
                self.check(d, D.QWEN4MOE, D.SIG_PRE, 40)
                self.assertEqual((d.folder, d.n_expert, d.has_mtp, len(d.files), d.problems),
                                 (str(repo / quant), 256, True, 2, []))
                self.assertTrue(d.line().startswith(f"{d.name}: Qwen4 MoE (40 trunk layers + 1 MTP, 256 experts"))
                # its MTP head: the sibling MTP folder's (Qwen3.8's head there has 48 trunk layers: it does not fit)
                self.assertEqual([m.path for m in D.mtp_heads(d)], [str(head)])
        # one quant's folder: its one model, nothing above it is read
        self.assertEqual([d.path for d in D.qwen4_models(repo / "UD-Q4_K_XL")], [str(firsts["UD-Q4_K_XL"])])
        # a head beside the model comes first
        beside = write(repo / "Q8_0" / "mtp-Qwen4-35B-A3B-BF16.gguf", model_kvs(41, 1), mtp_tensors(40))
        self.assertEqual([m.path for m in D.mtp_heads(D.detect(firsts["Q8_0"]))], [str(beside), str(head)])
        # the engram tables (not .gguf files: never scanned) are PLE tables when named
        self.assertEqual(D.detect(repo / "engram" / "Qwen4-35B-A3B-engram-BF16.gguf_file").kind, D.PLE_TABLE)
        # a folder that holds a model itself is not searched below
        self.model("top.gguf", 41, 1, "qwen4", None)
        self.assertEqual([d.name for d in D.qwen4_models(self.dir)], ["top.gguf"])
        self.assertEqual(D.mtp_heads(D.detect(head)), [])          # (an MTP head has no head of its own)

    def test_the_command_line(self):
        p = self.model("Qwen4.gguf", 41, 1, "qwen4", QWEN4_TEMPLATE)
        out = io.StringIO()
        with redirect_stdout(out):
            self.assertEqual(D.main(["--json", "--all-signals", str(p)]), 0)
        got = json.loads(out.getvalue())
        self.assertEqual((got[0]["kind"], got[0]["family"], got[0]["n_layer"]), (D.QWEN4MOE, "qwen4moe", 40))
        self.assertEqual(got[0]["signals"], [D.SIG_PRE, *THINK, D.SIG_TOOL, D.SIG_TRUNK])
        self.assertEqual(got[0]["line"], D.detect(p).line())
        out = io.StringIO()
        with redirect_stdout(out):
            self.assertEqual(D.main(["--dump", str(self.dir)]), 0)
        self.assertIn("tokenizer.ggml.tokens", out.getvalue())
        self.assertIn("['<|endoftext|>', '<|im_start|>', '<|im_end|>', '<think>', '</think>', 'a', ...] (11)",
                      out.getvalue())
        self.assertIn("Qwen4.gguf: Qwen4 MoE (40 trunk layers + 1 MTP, 8 experts, pre qwen4) - the qwen4moe engine",
                      out.getvalue())
        with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            self.assertEqual(D.main([str(self.dir / "missing.gguf")]), 1)


# ---------------------------------------------------------------------------------------------------------------------
# the tiny models (bench/qwen4moe, written by tools/qwen4/make_tiny_gguf.py and llama-quantize; skipped when absent)
# ---------------------------------------------------------------------------------------------------------------------
class TinyModels(unittest.TestCase):
    def setUp(self):
        self.files = sorted(BENCH.glob("q4tiny-*.gguf")) if BENCH.is_dir() else []
        if not self.files:
            self.skipTest(f"no tiny models in {BENCH} (tools/qwen4/make_tiny_gguf.py writes them)")
        by_file = {v["file"]: v for v in MANIFEST["variants"].values()}
        self.expect = dict(by_file)
        for q in MANIFEST["quantized"]:            # (a quantized file: its source's geometry)
            self.expect[q["file"]] = by_file[q["source"]]

    def test_every_tiny_model_is_detected_as_its_manifest_says(self):
        for f in self.files:
            with self.subTest(f.name):
                self.assertIn(f.name, self.expect, "not in tests/qwen4moe/tiny_manifest.json")
                v = self.expect[f.name]
                d = D.detect(f, all_signals=True)
                if v["maya_expect"] == "load":
                    self.assertEqual((d.kind, d.family, d.n_expert), (D.QWEN4MOE, "qwen4moe", v["n_expert"]), d.line())
                else:
                    self.assertTrue(v["maya_expect"].startswith("refuse"), v["maya_expect"])
                    # a file written without the expert_count key reads as None, not 0
                    n_exp = v["n_expert"] if v.get("expert_count_keys", True) else None
                    self.assertEqual((d.kind, d.n_expert), (D.DENSE, n_exp), d.line())
                self.assertEqual(d.signals, [D.SIG_PRE, *THINK, D.SIG_TOOL, D.SIG_TRUNK])
                self.assertEqual((d.n_layer, d.block_count, d.nextn), (v["n_layer"], v["block_count"], v["n_mtp"]))
                self.assertEqual(d.has_mtp, v["n_mtp"] > 0)
                h = D.GGUFHeader(f)
                self.assertEqual(h.get("tokenizer.chat_template"), QWEN4_TEMPLATE)
                self.assertEqual(len(h.tensors), v["n_tensors"])

    def test_the_reader_agrees_with_q4gguf_on_every_tiny_model(self):
        G = q4gguf()
        if G is None:  # pragma: no cover
            self.skipTest("numpy is not installed")
        for f in self.files:
            with self.subTest(f.name):
                r = G.GGUFReader(f)
                try:
                    self.assertEqual(differences(D.GGUFHeader(f), r), [])
                finally:
                    r.close()


# ---------------------------------------------------------------------------------------------------------------------
# opt-in: a real download (MAYA_QWEN4_GGUF_DIR=<unsloth/Qwen4-35B-A3B-GGUF>, sparse or header-only copies suffice)
# ---------------------------------------------------------------------------------------------------------------------
@unittest.skipUnless(REAL, "set MAYA_QWEN4_GGUF_DIR to a download of unsloth/Qwen4-35B-A3B-GGUF (the headers suffice)")
class RealDownload(unittest.TestCase):
    def test_every_quant_is_a_qwen4_moe_model_with_its_parts_and_mtp_head(self):
        found = D.qwen4_models(REAL)
        self.assertTrue(found, f"no Qwen4 model in {REAL}")
        for d in found:
            with self.subTest(d.name):
                self.assertEqual((d.kind, d.signal, d.pre), (D.QWEN4MOE, D.SIG_PRE, "qwen4"), d.line())
                self.assertEqual((d.missing, d.problems), ([], []), d.line())
                self.assertGreater(d.n_expert or 0, 0)
                for m in D.mtp_heads(d):
                    self.assertEqual((m.kind, m.n_layer), (D.MTP_ONLY, d.n_layer))
        for d in D.scan(REAL, subfolders=True):
            self.assertNotEqual(d.kind, D.INVALID, d.line())


if __name__ == "__main__":
    unittest.main()
