#!/usr/bin/env python3
# Project Maya - qwen4moe
# Specification: llama.cpp PR #33626 (commit c1ba741d), MIT
#
# The real Qwen4 MoE release (Hugging Face unsloth/Qwen4-35B-A3B-GGUF at the revision its summary pins) against the
# engine and the specification, from the headers alone: tests/qwen4moe/real/unsloth-Qwen4-35B-A3B-GGUF.json, written by
# tools/qwen4/real_headers.py, holds every file's key/values and its tensors by role. No network and no weights are
# needed. docs/qwen4moe/REAL_FILES.md explains the facts and what the engine must do with them.
#
#   a. every tensor type of every file has a decoder in the engine: the switch of make_format in
#      src/qwen4moe/q4_quant.cpp is parsed here, so the test follows the code;
#   b. each quant holds exactly the tensors its geometry keys imply, with their shapes: the shape table below is
#      written from the specification (each role with its file:line), and the roles add up to the file sizes;
#   c. the tiny fixture q4tiny-full holds the roles the real files hold (bench/qwen4moe, or generated into a temporary
#      folder with tools/qwen4/make_tiny_gguf.py; skipped without numpy);
#   d. the split rules, the MTP-only file, the PLE tables of engram/ and the mmproj files;
#   e. detection: tokenizer.ggml.pre "qwen4" and 40 trunk layers (Qwen3.8 has 48); the decision of
#      tools/qwen4moe_detect.py on every header when that module is in the tree, on headers rebuilt from the summary
#      (and on a real stub tree too when QWEN4MOE_REAL_STUBS names one: tools/qwen4/real_headers.py --stubs DIR).
#
# File:line citations are to the llama.cpp tree at c1ba741d: qwen4exp.cpp is src/models/qwen4exp.cpp, model.cpp
# src/llama-model.cpp, loader.cpp src/llama-model-loader.cpp, arch.cpp src/llama-arch.cpp (the tensor names) and
# convert.py conversion/qwen4exp.py.
"""Checks the real Qwen4 MoE files (their committed header summary) against the engine and the specification."""

from __future__ import annotations

import functools
import hashlib
import importlib.util
import math
import os
import re
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools" / "qwen4"))
import real_headers as RH  # noqa: E402

SUMMARY = ROOT / "tests" / "qwen4moe" / "real" / "unsloth-Qwen4-35B-A3B-GGUF.json"
QUANT_CPP = ROOT / "src" / "qwen4moe" / "q4_quant.cpp"
GGUF_H = ROOT / "src" / "qwen4moe" / "q4_gguf.h"
DETECT = ROOT / "tools" / "qwen4moe_detect.py"
MAKE_TINY = ROOT / "tools" / "qwen4" / "make_tiny_gguf.py"
TINY_DIR = ROOT / "bench" / "qwen4moe"
TEMPLATE = ROOT / "tools" / "qwen4" / "chat_template.jinja"

ARCH = "qwen4exp"
A = ARCH + "."
QWEN38_TRUNK_LAYERS = 48
MODEL = "Qwen4-35B-A3B"
# the 23 quants of the pinned revision, each a folder of numbered parts
QUANTS = ("BF16", "Q8_0", "UD-IQ1_S", "UD-IQ1_M", "UD-IQ2_XXS", "UD-IQ2_XS", "UD-IQ2_S", "UD-IQ2_M", "UD-IQ3_XXS",
          "UD-IQ3_S", "UD-Q2_K_XL", "UD-Q3_K_XL", "UD-IQ4_XS", "UD-IQ4_NL", "UD-Q4_K_S", "UD-Q4_K_M", "UD-Q4_K_XL",
          "UD-Q5_K_S", "UD-Q5_K_M", "UD-Q5_K_XL", "UD-Q6_K", "UD-Q6_K_XL", "UD-Q8_K_XL")
QUANT_RE = re.compile(r"^(?P<q>[^/]+)/" + MODEL + r"-(?P=q)-(?P<no>\d{5})-of-(?P<count>\d{5})\.gguf$")
SPLIT_KEYS = {"split.no": "u16", "split.count": "u16", "split.tensors.count": "i32"}
PLE_TABLE = "per_layer_token_embd.weight"
MTP_FILE = f"MTP/mtp-{MODEL}-Q8_0.gguf"
ENGRAM_RE = re.compile(r"^engram/" + MODEL + r"-engram-(?P<type>[A-Z0-9_]+)\.gguf_file$")
ENGRAM_TYPES = {"BF16", "Q8_0", "Q5_1", "IQ4_NL"}
MMPROJ_RE = re.compile(r"^mmproj-(?P<type>[A-Z0-9]+)\.gguf$")
ROWS = -1           # in a shape: the PLE table's row count, at least what the PLE head ranges index


# ---------------------------------------------------------------------------------------------------------------------
# the summary
# ---------------------------------------------------------------------------------------------------------------------
@functools.lru_cache(maxsize=None)
def summary() -> dict:
    return RH.load_summary(str(SUMMARY))


def entries() -> dict:
    return {e["path"]: e for e in summary()["files"]}


def kv(entry: dict, key: str, default=None):
    return RH.kv_value(entry, key, default, summary()["texts"])


def kv_type(entry: dict, key: str) -> str | None:
    e = entry.get("kv", {}).get(key)
    return None if e is None else e[0]


def arr_len(entry: dict, key: str) -> int:
    t, v = entry["kv"][key]
    assert t.startswith("arr["), key
    return v["n"]


def quant_sets() -> dict:
    """quant -> its numbered parts in order."""
    out: dict = {}
    for path, e in entries().items():
        m = QUANT_RE.match(path)
        if m:
            out.setdefault(m["q"], []).append((int(m["no"]), e))
    return {q: [e for _, e in sorted(v, key=lambda t: t[0])] for q, v in out.items()}


def expand(entry: dict) -> list:
    """The file's tensors from its roles: (name, shape, type name)."""
    out = []
    for role, v in entry.get("roles", {}).items():
        if "types" not in v:                         # outside a block: one tensor
            out.append((role, list(v["shape"]), v["type"]))
            continue
        shape_of = {}
        for dims, layers in v.get("shapes", {}).items():
            for il in RH.parse_ranges(layers):
                shape_of[il] = [int(d) for d in dims.split("x")]
        for tname, layers in v["types"].items():
            for il in RH.parse_ranges(layers):
                out.append((role.replace("blk.N.", f"blk.{il}.", 1), list(shape_of.get(il, v.get("shape"))), tname))
    return out


def type_ids() -> dict:
    return {name: tid for tid, (name, _, _) in RH.GGML_TYPES.items()}


def nbytes(tname: str, shape: list) -> int:
    return RH.tensor_nbytes(type_ids()[tname], shape)


BLOCK_NAME = re.compile(r"^blk\.(\d+)\.(.+)$")


def by_block(tensors) -> tuple:
    """({block: {name in the block: shape}}, {other name: shape}) of (name, shape, ...) tuples."""
    blocks: dict = {}
    other: dict = {}
    for t in tensors:
        m = BLOCK_NAME.match(t[0])
        if m:
            blocks.setdefault(int(m.group(1)), {})[m.group(2)] = t[1]
        else:
            other[t[0]] = t[1]
    return blocks, other


# ---------------------------------------------------------------------------------------------------------------------
# the geometry, read as the specification reads it
# ---------------------------------------------------------------------------------------------------------------------
class Geometry:
    def __init__(self, e: dict):
        g = lambda key, default=None: kv(e, A + key, default)   # noqa: E731
        self.n_embd = g("embedding_length")                      # model.cpp:1610
        self.block_count = g("block_count")                      # model.cpp:1622 (n_layer_all)
        self.nextn = g("nextn_predict_layers", 0)                # model.cpp:1624
        self.n_layer = self.block_count - self.nextn             # llama-hparams.cpp:362-363
        self.n_head = g("attention.head_count")                  # model.cpp:1693
        self.n_head_kv = g("attention.head_count_kv")            # model.cpp:1701
        self.head_k = g("attention.key_length")                  # model.cpp:1748
        self.head_v = g("attention.value_length")                # model.cpp:1751
        self.n_expert = g("expert_count", 0)                     # model.cpp:1626
        self.n_expert_used = g("expert_used_count", 0)           # model.cpp:1628
        n_ff = g("feed_forward_length", 0)
        # qwen4exp.cpp:27-28; absent: n_ff / n_expert_used and n_ff (qwen4exp.cpp:229-230)
        self.n_ff_exp = g("expert_feed_forward_length") or n_ff // max(self.n_expert_used, 1)
        self.n_ff_shexp = g("expert_shared_feed_forward_length") or n_ff
        self.ssm_d_conv = g("ssm.conv_kernel")                   # qwen4exp.cpp:33
        self.ssm_d_inner = g("ssm.inner_size")                   # qwen4exp.cpp:34
        self.ssm_d_state = g("ssm.state_size")                   # qwen4exp.cpp:35
        self.ssm_dt_rank = g("ssm.time_step_rank")               # qwen4exp.cpp:36
        self.ssm_n_group = g("ssm.group_count")                  # qwen4exp.cpp:37
        self.hc = g("hyper_connection.count")                    # qwen4exp.cpp:45
        self.hc_lr = g("hyper_connection.low_rank")              # qwen4exp.cpp:46
        self.idx_heads = g("attention.indexer.head_count")       # qwen4exp.cpp:56
        self.idx_dim = g("attention.indexer.key_length")         # qwen4exp.cpp:57
        self.idx_top_k = g("attention.indexer.top_k")            # qwen4exp.cpp:58
        self.ratios = g("attention.compress_ratios")             # qwen4exp.cpp:62
        rec = g("attention.recurrent_layers")                    # qwen4exp.cpp:152-159
        if rec is None:
            interval = g("full_attention_interval", 4)
            rec = [i < self.n_layer and (i + 1) % interval != 0 for i in range(self.block_count)]
        self.recurrent = [bool(x) for x in rec]
        self.ple_layers = g("ple.layers") or []                  # qwen4exp.cpp:89-104
        self.ple_ngram = g("ple.ngram_size", 0)                  # qwen4exp.cpp:106
        self.ple_heads_per_ngram = g("ple.heads_per_ngram", 0)   # qwen4exp.cpp:107
        self.ple_conv_kernel = g("ple.conv_kernel", 0)           # qwen4exp.cpp:108
        self.ple_head_dim = g("embedding_length_per_layer_input", 0)   # qwen4exp.cpp:112, 117
        self.ple_n_heads = (self.ple_ngram - 1) * self.ple_heads_per_ngram if self.ple_layers else 0   # :116
        offsets, sizes = g("ple.head_offsets") or [], g("ple.head_vocab_sizes") or []
        # qwen4exp.cpp:202-205: the head ranges set the table's minimum row count
        self.ple_rows_min = max((o + s for o, s in zip(offsets, sizes)), default=0)
        self.n_vocab = arr_len(e, "tokenizer.ggml.tokens")       # llama-model.h:1174 (vocab.n_tokens())
        # derived as in qwen4exp.cpp:178-179 and 232-238, and llama-model.h:1165-1170
        self.hc_dim = self.hc * self.n_embd
        self.key_dim = self.ssm_d_state * self.ssm_n_group
        self.value_dim = self.ssm_d_state * self.ssm_dt_rank
        self.conv_dim = 2 * self.key_dim + self.value_dim
        self.n_q = self.head_k * self.n_head * 2                 # wq holds [q | gate] per head: qwen4exp.cpp:268-269
        self.n_k = self.head_k * self.n_head_kv                  # n_embd_k_gqa: llama-hparams.cpp:156-160
        self.n_v = self.head_v * self.n_head_kv                  # n_embd_v_gqa


# ---------------------------------------------------------------------------------------------------------------------
# the shape table: every weight as a list of storage forms in the order the loader tries them; a form is
# {name: (shape in ggml order, ALLOW_RESHAPE)}; an empty form lets the weight be absent. ALLOW_RESHAPE checks the
# element count only (loader.cpp:984-993); otherwise the shape must match and further dimensions be 1 (995-1000).
# A tensor the forms do not use fails llama.cpp's load (loader.cpp:1577-1579, "wrong number of tensors").
# ---------------------------------------------------------------------------------------------------------------------
def one(name: str, shape: list, reshape: bool = False) -> list:
    return [{name: (shape, reshape)}]


def merged(m: str, a: str, b: str, n_in: int, n_a: int, n_b: int) -> list:
    # create_merged (qwen4exp.cpp:240-255): the merged [a | b] weight the converter writes, else a and b
    # (convert.py:218-225 lists the merges: hc down|inject on every layer, qkv|gate and beta|alpha on linear layers)
    return [{m: ([n_in, n_a + n_b], False)}, {a: ([n_in, n_a], False), b: ([n_in, n_b], False)}]


def block_slots(g: Geometry, il: int) -> list:
    """The weights of block il: load_block (qwen4exp.cpp:226-316), and for the MTP block 322-334."""
    E, hc, lr, hcd = g.n_embd, g.hc, g.hc_lr, g.hc_dim
    s = [
        # two hyper-connection modules per layer (qwen4exp.cpp:257-265; names arch.cpp:754-763)
        one("hc_attn_norm.weight", [E, hc], True),                                             # :258
        one("hc_attn_up.weight", [lr, hcd]),                                                   # :259
        merged("hc_attn_down_inject.weight", "hc_attn_down.weight", "hc_attn_inject.weight", hcd, lr, hc),  # :260
        one("hc_ffn_norm.weight", [E, hc], True),                                              # :262
        one("hc_ffn_up.weight", [lr, hcd]),                                                    # :263
        merged("hc_ffn_down_inject.weight", "hc_ffn_down.weight", "hc_ffn_inject.weight", hcd, lr, hc),     # :264
    ]
    if not g.recurrent[il]:
        s += [
            # full attention (qwen4exp.cpp:267-279): create_tensor_qkv (model.cpp:4210-4246), merged qkv first
            [{"attn_qkv.weight": ([E, g.n_q + g.n_k + g.n_v], False)},
             {"attn_q.weight": ([E, g.n_q], False), "attn_k.weight": ([E, g.n_k], False),
              "attn_v.weight": ([E, g.n_v], False)}],                                          # :269
            one("attn_output.weight", [g.head_k * g.n_head, E]),                               # :270
            one("attn_q_norm.weight", [g.head_k]),                                             # :272
            one("attn_k_norm.weight", [g.head_k]),                                             # :273
            # the QSA indexer (arch.cpp:903-910); convert.py:199-204 splits the checkpoint's index_qk_proj
            one("indexer.q_proj.weight", [E, g.idx_heads * g.idx_dim]),                        # :276
            one("indexer.k_proj.weight", [E, g.idx_dim]),                                      # :277
            one("indexer.q_norm.weight", [g.idx_dim]),                                         # :278
            one("indexer.k_norm.weight", [g.idx_dim]),                                         # :279
        ]
    else:
        s += [
            # linear attention (GDN, qwen4exp.cpp:280-290)
            merged("attn_qkv_gate.weight", "attn_qkv.weight", "attn_gate.weight", E, g.conv_dim, g.value_dim),  # :281
            one("ssm_conv1d.weight", [g.ssm_d_conv, g.conv_dim]),                              # :283
            one("ssm_dt.bias", [g.ssm_dt_rank]),                                               # :284
            one("ssm_a", [g.ssm_dt_rank]),                                                     # :285 (arch.cpp:692)
            merged("ssm_beta_alpha.weight", "ssm_beta.weight", "ssm_alpha.weight", E, g.ssm_dt_rank,
                   g.ssm_dt_rank),                                                             # :286 (arch.cpp:765)
            one("ssm_norm.weight", [g.ssm_d_state]),                                           # :288
            one("ssm_out.weight", [g.value_dim, E]),                                           # :289
        ]
    if il in g.ple_layers:
        s += [
            # the PLE layer (qwen4exp.cpp:292-299; names arch.cpp:766-771); convert.py:206-214 adds 1 to the three
            # norms and squeezes the conv to [kernel, hc_dim]
            one("ple_key.weight", [E, hcd]),                                                   # :293
            one("ple_value.weight", [E, E]),                                                   # :294
            one("ple_norm_key.weight", [E, hc], True),                                         # :295
            one("ple_norm_query.weight", [E, hc], True),                                       # :296
            one("ple_norm_conv.weight", [E, hc], True),                                        # :297
            one("ple_conv1d.weight", [g.ple_conv_kernel, 1, hcd], True),                       # :298
        ]
    if g.n_expert == 0:
        # a dense FFN (qwen4exp.cpp:301-305): not a Qwen4 MoE file
        s += [one("ffn_gate.weight", [E, 0]), one("ffn_up.weight", [E, 0]), one("ffn_down.weight", [0, E])]
    else:
        s += [
            one("ffn_gate_inp.weight", [E, g.n_expert]),                                       # :308
            one("ffn_down_exps.weight", [g.n_ff_exp, E, g.n_expert]),                          # :309
            # create_tensor_gate_up_exps (model.cpp:4193-4208): merged gate|up first (convert_hf_to_gguf.py
            # --fuse-gate-up-exps), else separate
            [{"ffn_gate_up_exps.weight": ([E, 2 * g.n_ff_exp, g.n_expert], False)},
             {"ffn_gate_exps.weight": ([E, g.n_ff_exp, g.n_expert], False),
              "ffn_up_exps.weight": ([E, g.n_ff_exp, g.n_expert], False)}],                    # :310
            one("ffn_gate_inp_shexp.weight", [E]),                                             # :312
            one("ffn_gate_shexp.weight", [E, g.n_ff_shexp]),                                   # :313
            one("ffn_up_shexp.weight", [E, g.n_ff_shexp]),                                     # :314
            one("ffn_down_shexp.weight", [g.n_ff_shexp, E]),                                   # :315
        ]
    if il >= g.n_layer:
        s += [
            # the MTP block (qwen4exp.cpp:322-334; names arch.cpp:799-807): convert.py:190-197 concatenates
            # fc_embedding and fc_hidden into eh_proj
            one("nextn.eh_proj.weight", [2 * E, E]),                                           # :327
            one("nextn.enorm.weight", [E]),                                                    # :328
            one("nextn.hnorm.weight", [E, hc], True),                                          # :330
            one("nextn.hc_head_norm.weight", [E, hc], True),                                   # :331
            one("nextn.hc_head_down.weight", [hcd, lr]),                                       # :332
            one("nextn.hc_head_up.weight", [lr, hcd]),                                         # :333
        ]
    return s


def model_slots(g: Geometry, have: dict) -> list:
    """The weights outside the blocks (qwen4exp.cpp:186-224)."""
    E, V = g.n_embd, g.n_vocab
    s = [
        one("token_embd.weight", [E, V]),                                                      # :186
        # the final hyper-connection mixer; there is no output_norm (:188-192; names arch.cpp:745-747)
        one("output_hc_norm.weight", [E, g.hc], True),                                         # :190
        one("output_hc_down.weight", [g.hc_dim, g.hc_lr]),                                     # :191
        one("output_hc_up.weight", [g.hc_lr, g.hc_dim]),                                       # :192
        one("output.weight", [E, V]) + [{}],                                                   # :194-197 (else tied)
    ]
    if g.ple_n_heads:
        # the flat [ple_head_dim, rows] gather table (qwen4exp.cpp:199-218, read lazily): the converter pads it,
        # so its rows are what the file says when that is at least what the head ranges index (209-214)
        rows = max(g.ple_rows_min, (have.get(PLE_TABLE) or [0, 0])[-1])
        s += [one(PLE_TABLE, [g.ple_head_dim, rows]),
              one("per_layer_token_embd.scale", [1]) + [{}]]                                   # :220-223 (FP8 only)
    return s


def _strip(shape) -> list:
    d = list(shape)
    while len(d) > 1 and d[-1] == 1:
        d.pop()
    return d


def match(slots: list, have: dict) -> list:
    """The problems of the tensors `have` (name -> shape) against the weights `slots`."""
    problems, used = [], {}
    for forms in slots:
        form = next((f for f in forms if all(n in have for n in f)), None)
        if form is None:
            problems.append("missing " + " or ".join("+".join(sorted(f)) for f in forms))
            continue
        used.update(form)
    for name in sorted(set(have) - set(used)):
        problems.append(f"unexpected {name}")
    for name, (want, reshape) in used.items():
        got = have[name]
        ok = math.prod(got) == math.prod(want) if reshape else _strip(got) == _strip(want)
        if not ok:
            problems.append(f"{name}: shape {got}, expected {want}" + (" (as many elements)" if reshape else ""))
    return problems


def equivalent_forms(g: Geometry, il: int, name: str) -> list:
    """The other storage forms of the weight `name` of block il (for the tiny comparison)."""
    for forms in block_slots(g, il):
        if any(name in f for f in forms):
            return [f for f in forms if name not in f]
    return []


# ---------------------------------------------------------------------------------------------------------------------
# a. tensor types
# ---------------------------------------------------------------------------------------------------------------------
def engine_type_ids() -> dict:
    """T_<NAME> -> id from the engine's enum (src/qwen4moe/q4_gguf.h)."""
    text = GGUF_H.read_text(encoding="utf-8")
    return {m.group(1): int(m.group(2)) for m in re.finditer(r"\bT_([A-Z0-9_]+)\s*=\s*(\d+)", text)}


def engine_decoders() -> dict:
    """The types make_format (src/qwen4moe/q4_quant.cpp) gives a decoder: name -> (block values, decoder)."""
    text = QUANT_CPP.read_text(encoding="utf-8")
    start = text.index("format make_format(uint32_t type)")
    body = text[start:text.index("default:", start)]
    out = {}
    for m in re.finditer(r"case\s+T_([A-Z0-9_]+)\s*:\s*f\s*=\s*\{([^}]*)\}", body):
        fields = [x.strip() for x in m.group(2).split(",")]
        if len(fields) >= 3 and fields[2].startswith("dec_"):
            out[m.group(1)] = (fields[0], fields[2])
    return out


def types_used() -> dict:
    """type name -> how many tensors use it, over every GGUF file of the summary."""
    used: dict = {}
    for e in entries().values():
        for _, _, tname in expand(e):
            used[tname] = used.get(tname, 0) + 1
    return used


class TestA_Types(unittest.TestCase):
    def test_every_type_has_an_engine_decoder(self):
        decoders = engine_decoders()
        self.assertGreaterEqual(len(decoders), 20, "the decoder switch of make_format was not parsed")
        ids = engine_type_ids()
        used = types_used()
        missing = sorted(t for t in used if t not in decoders)
        self.assertEqual(missing, [], f"types the real files use without an engine decoder: {missing}")
        for t in used:
            # the summary's names (real_headers.GGML_TYPES, from ggml.h) and the engine's enum agree on the ids
            self.assertEqual(ids.get(t), type_ids()[t], f"type {t}: engine id {ids.get(t)}, ggml id {type_ids()[t]}")
        # the types of the pinned release (docs/qwen4moe/REAL_FILES.md)
        self.assertEqual(set(used), {"F32", "F16", "BF16", "Q8_0", "Q5_1", "Q4_K", "Q5_K", "Q6_K", "IQ1_S", "IQ1_M",
                                     "IQ2_XXS", "IQ2_XS", "IQ2_S", "IQ3_XXS", "IQ3_S", "IQ4_NL", "IQ4_XS"})

    def test_block_sizes_divide_the_rows(self):
        # every tensor's rows are whole blocks of its type (else ggml cannot hold it: gguf.cpp)
        for path, e in entries().items():
            for name, shape, tname in expand(e):
                _, blck, _ = RH.GGML_TYPES[type_ids()[tname]]
                self.assertEqual(shape[0] % blck, 0, f"{path}: {name} {tname} row {shape[0]}")


# ---------------------------------------------------------------------------------------------------------------------
# b. roles and shapes
# ---------------------------------------------------------------------------------------------------------------------
class TestB_Shapes(unittest.TestCase):
    def test_summary_is_the_pinned_release(self):
        s = summary()
        self.assertEqual(s["repo"], "unsloth/Qwen4-35B-A3B-GGUF")
        self.assertEqual(s["revision"], RH.DEFAULT_REVISION)
        self.assertEqual(sorted(quant_sets()), sorted(QUANTS))
        self.assertEqual(len(s["files"]), 61)
        self.assertLess(SUMMARY.stat().st_size, 400_000)
        for digest, text in s["texts"].items():
            self.assertEqual(hashlib.sha256(text.encode("utf-8")).hexdigest(), digest)

    def test_every_layout_is_whole(self):
        # the tool's check at fetch time (gguf.cpp: offsets in header order, padded sizes, the file ends there), and
        # the same sum from the roles: the summary's roles are every tensor of the file
        for path, e in entries().items():
            if e["kind"] != "gguf":
                continue
            with self.subTest(path=path):
                gg = e["gguf"]
                self.assertEqual(gg["layout"], "ok")
                tensors = expand(e)
                self.assertEqual(len(tensors), gg["n_tensors"])
                self.assertEqual(len({t[0] for t in tensors}), len(tensors))
                data = sum(RH.padded(nbytes(t, s), gg["alignment"]) for _, s, t in tensors)
                self.assertEqual(gg["data_offset"] + data, e["size"])
                self.assertEqual(gg["data_offset"], RH.padded(gg["header_bytes"], gg["alignment"]))

    def test_geometry_passes_the_spec_checks(self):
        for q, parts in quant_sets().items():
            with self.subTest(quant=q):
                e = parts[0]
                g = Geometry(e)
                self.assertEqual(kv(e, "general.architecture"), ARCH)
                self.assertEqual((g.block_count, g.nextn, g.n_layer), (41, 1, 40))   # 40: LLM_TYPE_35B_A3B (:169)
                # array lengths: per-layer arrays keep block_count entries, MTP block included (:62, :152)
                self.assertEqual(len(g.recurrent), g.block_count)
                self.assertEqual(len(g.ratios), g.block_count)
                # QSA layers share one compress ratio, above 1, dividing top_k (qwen4exp.cpp:62-79); every
                # full-attention layer (the MTP block included, convert.py:129-133) has it, linear layers 0
                ratios = {r for r in g.ratios if r}
                self.assertEqual(len(ratios), 1)
                r = ratios.pop()
                self.assertGreater(r, 1)
                self.assertEqual(g.idx_top_k % r, 0)
                self.assertEqual([bool(x) for x in g.ratios], [not x for x in g.recurrent])
                self.assertFalse(g.recurrent[g.n_layer], "the MTP block is a full-attention layer")
                self.assertGreater(g.hc, 1)                                           # qwen4exp.cpp:49-52
                # PLE: one layer, a linear one; array lengths; head ranges fit int32 (qwen4exp.cpp:89-166)
                self.assertEqual(len(g.ple_layers), 1)
                self.assertTrue(g.recurrent[g.ple_layers[0]])
                self.assertEqual(len(kv(e, A + "ple.layer_multipliers")), g.ple_ngram)
                self.assertEqual(len(kv(e, A + "ple.head_offsets")), g.ple_n_heads)
                self.assertEqual(len(kv(e, A + "ple.head_vocab_sizes")), g.ple_n_heads)
                self.assertLessEqual(g.ple_rows_min, 2**31 - 1)
                self.assertEqual(g.ssm_d_inner, g.value_dim)
                # the facts docs/qwen4moe/REAL_FILES.md gives
                self.assertEqual((g.n_embd, g.n_head, g.n_head_kv, g.head_k, g.n_expert, g.n_expert_used,
                                  g.n_ff_exp, g.n_ff_shexp, g.hc, g.hc_lr, g.n_vocab),
                                 (2048, 16, 2, 256, 256, 8, 512, 512, 4, 256, 248320))

    def test_roles_and_shapes_of_every_quant(self):
        role_sets = {}
        for q, parts in quant_sets().items():
            with self.subTest(quant=q):
                g = Geometry(parts[0])
                tensors = [t for e in parts for t in expand(e)]
                names = [t[0] for t in tensors]
                self.assertEqual(len(names), len(set(names)), "a tensor in two parts")
                blocks, other = by_block(tensors)
                self.assertEqual(sorted(blocks), list(range(g.block_count)))
                problems = [f"blk.{il}: {p}" for il in sorted(blocks) for p in match(block_slots(g, il), blocks[il])]
                problems += match(model_slots(g, other), other)
                self.assertEqual(problems, [])
                role_sets[q] = sorted({RH.role_of(n)[0] for n in names})
        # every quant has the same role set
        self.assertEqual(len({tuple(v) for v in role_sets.values()}), 1, role_sets)

    def test_chat_template_is_the_vendored_one(self):
        # LF line ends, as in the GGUF's string (a CRLF checkout, core.autocrlf, hashes the same)
        want = (hashlib.sha256(TEMPLATE.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
                if TEMPLATE.is_file() else None)
        for q, parts in quant_sets().items():
            e = parts[0]
            _, v = e["kv"]["tokenizer.chat_template"]
            if want:
                self.assertEqual(v["sha256"], want, q)
            # one vocabulary everywhere (the MTP file included)
            for key in ("tokenizer.ggml.tokens", "tokenizer.ggml.merges", "tokenizer.ggml.token_type"):
                self.assertEqual(e["kv"][key], entries()[MTP_FILE]["kv"][key], f"{q}: {key}")


# ---------------------------------------------------------------------------------------------------------------------
# c. the tiny fixtures hold the real roles
# ---------------------------------------------------------------------------------------------------------------------
def tiny_roles(path: Path) -> set:
    """The roles of a GGUF file, read from its header."""
    with open(path, "rb") as f:
        data = f.read(1 << 20)
        while True:
            try:
                h = RH.parse_header(data)
                break
            except RH.NeedMore as e:
                more = f.read(max(e.hint - len(data), 1 << 20))
                if not more:
                    raise
                data += more
    return {RH.role_of(t["name"])[0] for t in h["tensors"]}


class TestC_Tiny(unittest.TestCase):
    OTHER_VARIANTS = ("q4tiny-wide", "q4tiny-sparse", "q4tiny-split")

    @classmethod
    def setUpClass(cls):
        cls.tmp = None
        cls.roles = {}

    @classmethod
    def tearDownClass(cls):
        if cls.tmp is not None:
            cls.tmp.cleanup()

    def tiny(self, variant: str) -> set:
        """The roles of bench/qwen4moe/<variant>.gguf, or of the same generated into a temporary folder."""
        if variant not in self.roles:
            p = TINY_DIR / f"{variant}.gguf"
            if not p.is_file():
                if importlib.util.find_spec("numpy") is None:
                    self.skipTest("numpy is not installed: the tiny fixtures cannot be generated")
                if self.tmp is None:
                    type(self).tmp = tempfile.TemporaryDirectory(prefix="q4real-")
                r = subprocess.run([sys.executable, str(MAKE_TINY), "--out", self.tmp.name, "--variant", variant],
                                   capture_output=True, text=True, timeout=300)
                self.assertEqual(r.returncode, 0, r.stderr[-2000:])
                p = Path(self.tmp.name) / f"{variant}.gguf"
            self.roles[variant] = tiny_roles(p)
        return self.roles[variant]

    def test_q4tiny_full_holds_the_real_roles(self):
        quants = quant_sets()
        real: set = set()
        for parts in quants.values():
            for e in parts:
                real |= {RH.role_of(n)[0] for n, _, _ in expand(e)}
        full = self.tiny("q4tiny-full")
        g = Geometry(quants["Q8_0"][0])
        blocks, _ = by_block([t for e in quants["Q8_0"] for t in expand(e)])
        failures, notes = [], []
        for role in sorted(real - full):
            # a weight q4tiny-full stores in another form the loader takes for the same weight (create_merged,
            # qwen4exp.cpp:240-255; create_tensor_gate_up_exps, model.cpp:4193-4208) is covered when another tiny
            # model has the real form too; any other role q4tiny-full lacks is a failure
            suffix = role[len("blk.N."):] if role.startswith("blk.N.") else None
            il = next((i for i in sorted(blocks) if suffix in blocks[i]), None) if suffix else None
            alts = equivalent_forms(g, il, suffix) if il is not None else []
            alt_in_full = [f for f in alts if f and all("blk.N." + n in full for n in f)]
            literal_in = next((v for v in self.OTHER_VARIANTS if role in self.tiny(v)), None) if alt_in_full else None
            if literal_in:
                notes.append(f"{role}: q4tiny-full stores {'+'.join(sorted(alt_in_full[0]))}, {literal_in} has "
                             "the real form")
            else:
                failures.append(role)
        if notes:
            print("\nq4tiny-full holds some real weights in another form: " + "; ".join(notes), file=sys.stderr)
        self.assertEqual(failures, [], f"real roles the tiny models lack: {failures}")


# ---------------------------------------------------------------------------------------------------------------------
# d. split rules, the MTP-only file, the PLE tables, the mmproj files
# ---------------------------------------------------------------------------------------------------------------------
class TestD_Files(unittest.TestCase):
    def test_split_rules(self):
        for q, parts in quant_sets().items():
            with self.subTest(quant=q):
                n = len(parts)
                self.assertEqual(n, 3 if q == "BF16" else 2)
                total = sum(e["gguf"]["n_tensors"] for e in parts)
                for i, e in enumerate(parts):
                    # llama.cpp:545 names the parts "%s-%05d-of-%05d.gguf"
                    self.assertTrue(e["path"].endswith(f"-{i + 1:05d}-of-{n:05d}.gguf"), e["path"])
                    # every part carries the three keys with the types gguf-split writes (gguf-split.cpp:243-245);
                    # loader.cpp:691-696 wants split.no u16 and equal to the part's index
                    for key, t in SPLIT_KEYS.items():
                        self.assertEqual(kv_type(e, key), t, f"{e['path']}: {key}")
                    self.assertEqual(e["split"], {"no": i, "count": n, "tensors_count": total})
                    if i:
                        # the metadata lives in the first part only
                        self.assertEqual(set(e["kv"]), set(SPLIT_KEYS), e["path"])
                # the last part holds only the PLE table (loader.cpp:647-649 is_ple_only); no other part has it
                last = parts[-1]
                self.assertEqual([t[0] for t in expand(last)], [PLE_TABLE])
                for e in parts[:-1]:
                    self.assertNotIn(PLE_TABLE, e["roles"])
                self.assertEqual(total, 912)

    def test_mtp_file_is_mtp_only(self):
        mtp = entries()[MTP_FILE]
        g = Geometry(mtp)
        blocks, other = by_block(expand(mtp))
        self.assertEqual(sorted(blocks), [g.block_count - 1])
        self.assertEqual(sorted(other), ["output.weight", "token_embd.weight"])
        il = g.block_count - 1
        self.assertEqual(match(block_slots(g, il), blocks[il]), [])
        self.assertEqual(match([one("token_embd.weight", [g.n_embd, g.n_vocab]),
                                one("output.weight", [g.n_embd, g.n_vocab])], other), [])
        # no first trunk layer: nextn_flags makes the trunk optional (model.cpp:4252-4256)
        self.assertNotIn("blk.0.hc_attn_norm.weight", {t[0] for t in expand(mtp)})
        # the trunk's geometry keys; an MTP-only file carries no PLE keys (convert.py:137-140) and no split keys
        trunk = quant_sets()["Q8_0"][0]
        for key, value in mtp["kv"].items():
            if key.startswith(A) or key.startswith("tokenizer."):
                self.assertEqual(value, trunk["kv"][key], key)
        only_trunk = sorted(k for k in trunk["kv"] if k.startswith(A) and k not in mtp["kv"])
        self.assertTrue(all(k.startswith(A + "ple.") or k == A + "embedding_length_per_layer_input"
                            for k in only_trunk), only_trunk)
        self.assertNotIn("split.count", mtp["kv"])

    def test_engram_tables(self):
        tables = {}
        for path, e in entries().items():
            m = ENGRAM_RE.match(path)
            if not m:
                continue
            with self.subTest(path=path):
                tensors = expand(e)
                self.assertEqual(len(tensors), 1)
                name, shape, tname = tensors[0]
                self.assertEqual(name, PLE_TABLE)
                self.assertEqual(tname, m["type"])
                self.assertEqual(set(e["kv"]), set(SPLIT_KEYS))
                self.assertEqual((e["split"]["no"], e["split"]["count"]), (0, 1))
                tables[tname] = (shape, e["size"])
        self.assertEqual(set(tables), ENGRAM_TYPES)
        self.assertEqual(len({tuple(s) for s, _ in tables.values()}), 1)
        # every quant's own table (its last part) is one of these, with the same shape and the same size
        for q, parts in quant_sets().items():
            _, shape, tname = expand(parts[-1])[0]
            self.assertIn(tname, tables, q)
            self.assertEqual((shape, parts[-1]["size"]), tables[tname], q)
            g = Geometry(parts[0])
            self.assertEqual(shape[0], g.ple_head_dim)
            self.assertGreaterEqual(shape[1], g.ple_rows_min)

    def test_mmproj_files(self):
        found = []
        n_embd = Geometry(quant_sets()["Q8_0"][0]).n_embd
        for path, e in entries().items():
            m = MMPROJ_RE.match(path)
            if not m:
                continue
            found.append(m["type"])
            with self.subTest(path=path):
                self.assertEqual(kv(e, "general.architecture"), "clip")
                self.assertEqual(kv(e, "clip.projector_type"), "qwen3vl_merger")        # mtmd-impl.h:651
                self.assertTrue(kv(e, "clip.has_vision_encoder"))
                # the width the text model needs (mtmd.cpp:1022-1027): mm.2.bias wide times 1 + deepstack layers
                # (mtmd-model.cpp:5234-5236, 2067); no deepstack layer
                self.assertEqual(kv(e, "clip.vision.projection_dim"), n_embd)
                self.assertEqual(e["roles"]["mm.2.bias"]["shape"], [n_embd])
                n_blocks = kv(e, "clip.vision.block_count")
                self.assertEqual(kv(e, "clip.vision.is_deepstack_layers"), [False] * n_blocks)
                self.assertFalse([r for r in e["roles"] if "deepstack" in r])
                blocks, _ = by_block((n[2:], s) for n, s, _ in expand(e) if n.startswith("v."))
                self.assertEqual(sorted(blocks), list(range(n_blocks)))
                self.assertIn("v.patch_embd.weight.1", e["roles"])                      # mtmd-impl.h:130
        self.assertEqual(sorted(found), ["BF16", "F16", "F32"])

    def test_imatrix_is_not_a_model(self):
        e = entries()["imatrix_unsloth.gguf_file"]
        self.assertEqual(kv(e, "general.type"), "imatrix")
        self.assertIsNone(kv(e, "general.architecture"))


# ---------------------------------------------------------------------------------------------------------------------
# e. detection
# ---------------------------------------------------------------------------------------------------------------------
def _gguf_str(b: bytes) -> bytes:
    return struct.pack("<Q", len(b)) + b


def rebuild_header(e: dict) -> bytes:
    """A GGUF file with the key/values and tensor infos of the summary entry `e` and no tensor data. Arrays the
    summary keeps by hash only are written with their type and length and empty (zero) elements."""
    vt = {name: (tid, fmt) for tid, (name, fmt) in RH.GGUF_VALUE_TYPES.items()}
    texts = summary()["texts"]
    tensors = expand(e)
    out = bytearray(b"GGUF" + struct.pack("<Iqq", e["gguf"]["version"], len(tensors), len(e["kv"])))
    for key, (tname, val) in e["kv"].items():
        out += _gguf_str(key.encode("utf-8"))
        if tname.startswith("arr["):
            et = tname[4:-1]
            tid, fmt = vt[et]
            out += struct.pack("<IIQ", vt["arr"][0], tid, val["n"])
            vals = val.get("values")
            if vals is None:
                out += bytes((8 if et == "str" else struct.calcsize("<" + fmt)) * val["n"])
            elif et == "str":
                raw = b"".join(_gguf_str(s.encode("utf-8")) for s in vals)
                assert hashlib.sha256(raw).hexdigest() == val["sha256"], key
                out += raw
            else:
                raw = struct.pack(f"<{len(vals)}{fmt}", *vals)
                assert hashlib.sha256(raw).hexdigest() == val["sha256"], key
                out += raw
        elif tname == "str":
            s = val if isinstance(val, str) else texts[val["sha256"]]
            out += struct.pack("<I", vt["str"][0]) + _gguf_str(s.encode("utf-8"))
        else:
            tid, fmt = vt[tname]
            out += struct.pack("<I", tid) + struct.pack("<" + fmt, val)
    alignment, offset = e["gguf"]["alignment"], 0
    for name, shape, tname in tensors:
        out += _gguf_str(name.encode("utf-8")) + struct.pack("<I", len(shape)) + struct.pack(f"<{len(shape)}q", *shape)
        out += struct.pack("<IQ", type_ids()[tname], offset)
        offset += RH.padded(nbytes(tname, shape), alignment)
    out += bytes(-len(out) % alignment)
    return bytes(out)


def load_detect():
    spec = importlib.util.spec_from_file_location("qwen4moe_detect_under_test", DETECT)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod                    # (dataclasses look the module up)
    spec.loader.exec_module(mod)
    return mod


def expected_kind(path: str, e: dict) -> str:
    """What each file is: a model's first part, or one of the files that are no model."""
    m = QUANT_RE.match(path)
    if m:
        if int(m["no"]) == 1:
            return "qwen4moe"
        return "ple-table" if [t[0] for t in expand(e)] == [PLE_TABLE] else "part"
    if path == MTP_FILE:
        return "mtp-only"
    if ENGRAM_RE.match(path):
        return "ple-table"
    return "other"                                  # mmproj (clip), imatrix (no architecture)


class TestE_Detection(unittest.TestCase):
    def test_qwen4_signals(self):
        for q, parts in quant_sets().items():
            e = parts[0]
            g = Geometry(e)
            self.assertEqual(kv(e, "tokenizer.ggml.pre"), "qwen4", q)
            self.assertNotEqual(g.n_layer, QWEN38_TRUNK_LAYERS, q)
            self.assertEqual(g.n_layer, 40, q)
            self.assertEqual(kv(e, A + "expert_count"), 256, q)

    def check_detect(self, D, root: Path, paths) -> None:
        for path in paths:
            e = entries()[path]
            want = expected_kind(path, e)
            with self.subTest(path=path):
                d = D.detect(str(root / path))
                self.assertEqual(d.kind, want, d.line())
                self.assertEqual(d.is_model, want == "qwen4moe", d.line())
                if want == "qwen4moe":
                    self.assertEqual(d.family, "qwen4moe")
                    self.assertEqual(d.n_layer, 40)
                    self.assertTrue(d.has_mtp)
                    self.assertEqual(d.missing, [])
                    self.assertEqual(d.problems, [])

    def test_detect_on_rebuilt_headers(self):
        if not DETECT.is_file():
            self.skipTest("tools/qwen4moe_detect.py is not in this tree")
        D = load_detect()
        gguf = [p for p, e in entries().items() if e["kind"] == "gguf"]
        groups: dict = {}
        for p in gguf:                              # one folder at a time: a split model with all its parts
            groups.setdefault(p.rpartition("/")[0], []).append(p)
        for folder, paths in sorted(groups.items()):
            with tempfile.TemporaryDirectory(prefix="q4real-") as tmp:
                root = Path(tmp)
                for p in paths:
                    (root / p).parent.mkdir(parents=True, exist_ok=True)
                    (root / p).write_bytes(rebuild_header(entries()[p]))
                self.check_detect(D, root, paths)
                # a folder scan lists *.gguf only, and a split model once (through its first part)
                found = D.scan(str(root / folder)) if folder else D.scan(str(root))
                models = [d for d in found if d.is_model]
                self.assertEqual(len(models), 1 if QUANT_RE.match(paths[0]) else 0, [d.line() for d in found])
                if folder == "engram":
                    self.assertEqual(found, [], "the .gguf_file tables are not listed by a scan")

    def test_detect_on_real_stubs(self):
        stubs = os.environ.get("QWEN4MOE_REAL_STUBS")
        if not stubs:
            self.skipTest("QWEN4MOE_REAL_STUBS is not set (a tree made by tools/qwen4/real_headers.py --stubs)")
        if not DETECT.is_file():
            self.skipTest("tools/qwen4moe_detect.py is not in this tree")
        D = load_detect()
        self.check_detect(D, Path(stubs), [p for p, e in entries().items() if e["kind"] == "gguf"])


if __name__ == "__main__":
    unittest.main()
