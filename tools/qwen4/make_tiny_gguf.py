#!/usr/bin/env python3
# Project Maya - qwen4moe
# Specification: llama.cpp PR #33626 (commit c1ba741d), MIT
#
# Writes tiny random-weight qwen4exp (Qwen4 MoE) GGUF files with the metadata, tensor names,
# shapes and key/value order of the converter (conversion/qwen4exp.py and its bases), in the
# shapes the loader of the specification accepts (src/models/qwen4exp.cpp):
#
#   q4tiny-full    MoE + PLE + MTP, HC 4, every merged tensor the converter can write
#                  (attn_qkv_gate, ssm_beta_alpha, hc_*_down_inject, ffn_gate_up_exps),
#                  64-bit PLE multipliers (the hash wraps), padded PLE table
#   q4tiny-split   MoE without PLE or MTP, HC 2, odd layer pattern from attention.recurrent_layers
#                  (full_attention_interval left at the converter default 4, which disagrees),
#                  ratio 8, every tensor separate, tied output, per-layer expert FF array,
#                  conv kernel 3, extra hyper_connection.sinkhorn_iterations/epsilon keys,
#                  HC gammas stored 2-D [n_embd, hc] and ffn_gate_inp_shexp 1-D (both accepted)
#   q4tiny-sparse  MoE + MTP, HC 4, layer pattern only from full_attention_interval (3),
#                  top_k 8 so QSA selects blocks on short prompts, 16 experts / 4 used
#   q4tiny-wide    MoE + PLE (layer 1) + MTP, every matrix row a multiple of 256 so llama-quantize
#                  can produce every type; 45-bit PLE multipliers, no ple.image_token_id
#   q4tiny-dense   expert_count 0: dense FFN; llama.cpp loads it, a Qwen4 MoE engine must refuse it
#
# Determinism: every tensor comes from a splitmix64 stream seeded with FNV-1a-64 of
# "<variant>/<tensor name>"; values are exact integer sums (Irwin-Hall of four 24-bit uniforms)
# scaled once in float64 and rounded to float32, so the files are byte-identical everywhere.
"""Generate the tiny Qwen4 MoE GGUF test files.

    make_tiny_gguf.py [--out DIR] [--variant NAME|all] [--quantize] [--manifest FILE] [--check FILE]

--quantize also runs llama-quantize on q4tiny-wide for every type in QUANT_TYPES
(binary from --llama-quantize, $LLAMA_QUANTIZE or PATH); failures are reported (exit 3).
--manifest writes the file names, sha256 and key hparams as JSON (tests/qwen4moe/tiny_manifest.json);
--check compares the files just written with such a manifest (exit 4 on any difference).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import q4gguf as G  # noqa: E402
import tiny_bpe  # noqa: E402

ARCH = "qwen4exp"
DEFAULT_OUT = "bench/qwen4moe/"
GENERATOR_VERSION = 1

QUANT_TYPES = ("Q8_0", "Q4_0", "Q4_1", "Q5_0", "Q5_1", "Q2_K", "Q3_K_M", "Q4_K_M", "Q5_K_M",
               "Q6_K", "IQ4_NL", "IQ4_XS", "MXFP4_MOE", "F16", "BF16")
QUANT_SOURCE = "q4tiny-wide"

# merged tensors the converter can write (the first three by default, gate_up_exps with
# --fuse-gate-up-exps)
M_QKV_GATE = "attn_qkv_gate"          # attn_qkv | attn_gate, linear-attention layers
M_BETA_ALPHA = "ssm_beta_alpha"        # ssm_beta | ssm_alpha, linear-attention layers
M_DOWN_INJECT = "hc_down_inject"       # hc_{attn,ffn}_down | hc_{attn,ffn}_inject, every layer
M_GATE_UP_EXPS = "ffn_gate_up_exps"    # ffn_gate_exps | ffn_up_exps
CONVERTER_DEFAULT_MERGES = (M_QKV_GATE, M_BETA_ALPHA, M_DOWN_INJECT)

VARIANTS: dict[str, dict] = {
    "q4tiny-full": dict(
        n_layer=8, n_mtp=1, full_layers=(3, 7), pattern="both", interval=4,
        n_ctx=8192, n_embd=64, n_head=4, n_head_kv=2, head_dim=32, rotary=0.5, sections=(3, 3, 2),
        rope_theta=10000000.0, rms_eps=1e-6,
        n_expert=8, n_expert_used=2, ff_exp=32, ff_exp_array=False, ff_shexp=48, n_ff=96,
        conv=4, state=16, groups=2, dt_rank=4,
        hc=4, hc_lr=8, hc_extra_keys=False, hc_norm_2d=False, shexp_gate_1d=False,
        idx_heads=2, idx_dim=32, top_k=131072, ratio=4,
        ple=dict(layer=0, ngram=3, heads_per_ngram=2, kernel=4,
                 multipliers=(0x9E3779B97F4A7C15, 0xBF58476D1CE4E5B9, 0x94D049BB133111EB),
                 vocab_sizes=(97, 101, 103, 107), rows=416, image_token=True),
        tied=False, merges=CONVERTER_DEFAULT_MERGES + (M_GATE_UP_EXPS,),
    ),
    "q4tiny-split": dict(
        n_layer=6, n_mtp=0, full_layers=(1, 4), pattern="both", interval=4,
        n_ctx=4096, n_embd=96, n_head=6, n_head_kv=2, head_dim=16, rotary=0.5, sections=(2, 1, 1),
        rope_theta=1000000.0, rms_eps=1e-6,
        n_expert=4, n_expert_used=2, ff_exp=48, ff_exp_array=True, ff_shexp=32, n_ff=80,
        conv=3, state=16, groups=2, dt_rank=6,
        hc=2, hc_lr=4, hc_extra_keys=True, hc_norm_2d=True, shexp_gate_1d=True,
        idx_heads=3, idx_dim=16, top_k=131072, ratio=8,
        ple=None, tied=True, merges=(),
    ),
    "q4tiny-sparse": dict(
        n_layer=6, n_mtp=1, full_layers=(2, 5), pattern="interval", interval=3,
        n_ctx=4096, n_embd=128, n_head=4, n_head_kv=2, head_dim=32, rotary=0.25, sections=(2, 1, 1),
        rope_theta=10000000.0, rms_eps=1e-6,
        n_expert=16, n_expert_used=4, ff_exp=16, ff_exp_array=False, ff_shexp=32, n_ff=64,
        conv=4, state=32, groups=2, dt_rank=4,
        hc=4, hc_lr=16, hc_extra_keys=False, hc_norm_2d=False, shexp_gate_1d=False,
        idx_heads=4, idx_dim=32, top_k=8, ratio=4,
        ple=None, tied=False, merges=CONVERTER_DEFAULT_MERGES,
    ),
    "q4tiny-wide": dict(
        n_layer=4, n_mtp=1, full_layers=(3,), pattern="both", interval=4,
        n_ctx=2048, n_embd=256, n_head=4, n_head_kv=2, head_dim=64, rotary=0.25, sections=(3, 3, 2),
        rope_theta=10000000.0, rms_eps=1e-6,
        n_expert=4, n_expert_used=2, ff_exp=256, ff_exp_array=False, ff_shexp=256, n_ff=512,
        conv=4, state=64, groups=2, dt_rank=4,
        hc=2, hc_lr=256, hc_extra_keys=False, hc_norm_2d=False, shexp_gate_1d=False,
        idx_heads=2, idx_dim=64, top_k=131072, ratio=4,
        ple=dict(layer=1, ngram=2, heads_per_ngram=1, kernel=4,
                 multipliers=(0x1F3A5C7E9B1D, 0x0D2B4F6A8C9F),
                 vocab_sizes=(1021,), rows=1021, image_token=False),
        tied=False, merges=CONVERTER_DEFAULT_MERGES,
    ),
    "q4tiny-dense": dict(
        n_layer=4, n_mtp=0, full_layers=(3,), pattern="both", interval=4,
        n_ctx=4096, n_embd=64, n_head=2, n_head_kv=1, head_dim=32, rotary=0.5, sections=(3, 3, 2),
        rope_theta=10000000.0, rms_eps=1e-6,
        n_expert=0, n_expert_used=0, ff_exp=0, ff_exp_array=False, ff_shexp=0, n_ff=128,
        conv=4, state=16, groups=1, dt_rank=2,
        hc=2, hc_lr=8, hc_extra_keys=False, hc_norm_2d=False, shexp_gate_1d=False,
        idx_heads=1, idx_dim=32, top_k=131072, ratio=4,
        ple=None, tied=False, merges=CONVERTER_DEFAULT_MERGES,
    ),
}

# ---------------------------------------------------------------------------------------------
# deterministic numbers
# ---------------------------------------------------------------------------------------------
MASK64 = (1 << 64) - 1
SM_GAMMA = 0x9E3779B97F4A7C15
U24 = 1 << 24


def fnv1a64(s: str) -> int:
    h = 0xCBF29CE484222325
    for b in s.encode("utf-8"):
        h = ((h ^ b) * 0x100000001B3) & MASK64
    return h


def splitmix64(seed: int, n: int) -> np.ndarray:
    """Outputs 1..n of the splitmix64 sequence started at seed (uint64, wrapping)."""
    z = np.uint64(seed) + np.arange(1, n + 1, dtype=np.uint64) * np.uint64(SM_GAMMA)
    z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    return z ^ (z >> np.uint64(31))


def uniform24(seed: int, n: int) -> np.ndarray:
    """n integers in [0, 2^24): the top 24 bits of each splitmix64 output."""
    return (splitmix64(seed, n) >> np.uint64(40)).astype(np.int64)


def centered_irwin_hall(seed: int, n: int) -> np.ndarray:
    """n exact integers: sum of four 24-bit uniforms minus its mean (variance 4 * (2^48 - 1) / 12)."""
    return uniform24(seed, 4 * n).reshape(n, 4).sum(axis=1) - 2 * (U24 - 1)


def bell(seed: int, shape: tuple[int, ...], std: float, mean: float = 0.0) -> np.ndarray:
    n = int(np.prod(shape, dtype=np.int64))
    k = std * math.sqrt(3.0) / U24  # std of the centered sum / 2^24 is 1/sqrt(3)
    return (mean + centered_irwin_hall(seed, n).astype(np.float64) * k).astype(np.float32).reshape(shape)


def uniform(seed: int, shape: tuple[int, ...], lo: float, hi: float) -> np.ndarray:
    n = int(np.prod(shape, dtype=np.int64))
    u = uniform24(seed, n).astype(np.float64) / U24
    return (lo + (hi - lo) * u).astype(np.float32).reshape(shape)


# ---------------------------------------------------------------------------------------------
# model description
# ---------------------------------------------------------------------------------------------
class Spec:
    """Derived sizes of one variant."""

    def __init__(self, name: str, cfg: dict, n_vocab: int):
        self.name = name
        self.cfg = cfg
        self.n_vocab = n_vocab
        c = cfg
        self.n_layer = c["n_layer"]
        self.n_all = c["n_layer"] + c["n_mtp"]
        self.n_embd = c["n_embd"]
        self.n_rot = int(c["head_dim"] * c["rotary"])
        if 2 * sum(c["sections"]) != self.n_rot:
            raise ValueError(f"{name}: rope sections {c['sections']} must sum to n_rot/2 = {self.n_rot // 2}")
        if c["idx_dim"] < self.n_rot:
            raise ValueError(f"{name}: indexer key length {c['idx_dim']} is below n_rot {self.n_rot}")
        self.recurrent = [i < self.n_layer and i not in c["full_layers"] for i in range(self.n_all)]
        if c["pattern"] == "interval":
            want = [i < self.n_layer and (i + 1) % c["interval"] != 0 for i in range(self.n_all)]
            if want != self.recurrent:
                raise ValueError(f"{name}: full_layers {c['full_layers']} do not follow interval {c['interval']}")
        self.hc_dim = c["hc"] * self.n_embd
        self.key_dim = c["state"] * c["groups"]
        self.value_dim = c["state"] * c["dt_rank"]
        self.conv_dim = 2 * self.key_dim + self.value_dim
        if c["dt_rank"] % c["groups"]:
            raise ValueError(f"{name}: value heads {c['dt_rank']} not a multiple of key heads {c['groups']}")
        ple = c["ple"]
        if ple is not None:
            self.ple_heads = (ple["ngram"] - 1) * ple["heads_per_ngram"]
            if self.n_embd % self.ple_heads:
                raise ValueError(f"{name}: n_embd {self.n_embd} not divisible by {self.ple_heads} PLE heads")
            self.ple_head_dim = self.n_embd // self.ple_heads
            if len(ple["vocab_sizes"]) != self.ple_heads or len(ple["multipliers"]) != ple["ngram"]:
                raise ValueError(f"{name}: PLE hash constants have the wrong length")
            offs, o = [], 0
            for v in ple["vocab_sizes"]:
                offs.append(o)
                o += v
            self.ple_offsets = offs
            if ple["rows"] < o:
                raise ValueError(f"{name}: PLE table of {ple['rows']} rows is smaller than {o}")
            if not self.recurrent[ple["layer"]]:
                raise ValueError(f"{name}: PLE layer {ple['layer']} must be a linear-attention layer")
        if c["top_k"] % c["ratio"] or c["ratio"] < 2:
            raise ValueError(f"{name}: compress ratio {c['ratio']} must be >1 and divide top_k {c['top_k']}")

    def merged(self, what: str) -> bool:
        return what in self.cfg["merges"]

    def tensors(self) -> list[tuple[str, tuple[int, ...], str, float]]:
        """(name, ne in ggml order, init kind, gain) in file order."""
        c = self.cfg
        E, D, H = c["n_expert"], self.n_embd, c["hc"]
        hd, nh, nkv = c["head_dim"], c["n_head"], c["n_head_kv"]
        out: list[tuple[str, tuple[int, ...], str, float]] = []

        def add(name: str, ne: tuple[int, ...], kind: str = "linear", gain: float = 1.0) -> None:
            out.append((name, tuple(int(x) for x in ne), kind, gain))

        # the loader takes the HC mixer gammas as [n_embd, hc] with TENSOR_ALLOW_RESHAPE (element count
        # only); the generator writes them flat like the 1-D norm weights, or 2-D in q4tiny-split
        hc_norm = (D, H) if c["hc_norm_2d"] else (self.hc_dim,)

        add("token_embd.weight", (D, self.n_vocab), "embed", 2.0 if c["tied"] else 1.0)
        ple = c["ple"]
        if ple is not None:
            add("per_layer_token_embd.weight", (self.ple_head_dim, ple["rows"]), "table")

        def hc_module(p: str, mod: str) -> None:
            add(p + f"hc_{mod}_norm.weight", hc_norm, "norm")
            if self.merged(M_DOWN_INJECT):
                add(p + f"hc_{mod}_down_inject.weight", (self.hc_dim, c["hc_lr"] + H))
            else:
                add(p + f"hc_{mod}_down.weight", (self.hc_dim, c["hc_lr"]))
                add(p + f"hc_{mod}_inject.weight", (self.hc_dim, H))
            add(p + f"hc_{mod}_up.weight", (c["hc_lr"], self.hc_dim))

        for il in range(self.n_all):
            p = f"blk.{il}."
            hc_module(p, "attn")
            if self.recurrent[il]:
                if self.merged(M_QKV_GATE):
                    add(p + "attn_qkv_gate.weight", (D, self.conv_dim + self.value_dim))
                else:
                    add(p + "attn_qkv.weight", (D, self.conv_dim))
                    add(p + "attn_gate.weight", (D, self.value_dim))
                add(p + "ssm_conv1d.weight", (c["conv"], self.conv_dim), "conv")
                add(p + "ssm_dt.bias", (c["dt_rank"],), "dt_bias")
                add(p + "ssm_a", (c["dt_rank"],), "ssm_a")
                if self.merged(M_BETA_ALPHA):
                    add(p + "ssm_beta_alpha.weight", (D, 2 * c["dt_rank"]))
                else:
                    add(p + "ssm_beta.weight", (D, c["dt_rank"]))
                    add(p + "ssm_alpha.weight", (D, c["dt_rank"]))
                add(p + "ssm_norm.weight", (c["state"],), "norm")
                add(p + "ssm_out.weight", (self.value_dim, D))
            else:
                add(p + "attn_q.weight", (D, 2 * hd * nh))
                add(p + "attn_k.weight", (D, hd * nkv))
                add(p + "attn_v.weight", (D, hd * nkv))
                add(p + "attn_output.weight", (hd * nh, D))
                add(p + "attn_q_norm.weight", (hd,), "norm")
                add(p + "attn_k_norm.weight", (hd,), "norm")
                add(p + "indexer.q_proj.weight", (D, c["idx_heads"] * c["idx_dim"]))
                add(p + "indexer.k_proj.weight", (D, c["idx_dim"]))
                add(p + "indexer.q_norm.weight", (c["idx_dim"],), "norm")
                add(p + "indexer.k_norm.weight", (c["idx_dim"],), "norm")
            if ple is not None and il == ple["layer"]:
                add(p + "ple_key.weight", (D, self.hc_dim))
                add(p + "ple_value.weight", (D, D))
                add(p + "ple_norm_key.weight", (self.hc_dim,), "norm")
                add(p + "ple_norm_query.weight", (self.hc_dim,), "norm")
                add(p + "ple_norm_conv.weight", (self.hc_dim,), "norm")
                add(p + "ple_conv1d.weight", (ple["kernel"], self.hc_dim), "conv")
            hc_module(p, "ffn")
            if E == 0:
                add(p + "ffn_gate.weight", (D, c["n_ff"]))
                add(p + "ffn_up.weight", (D, c["n_ff"]))
                add(p + "ffn_down.weight", (c["n_ff"], D))
            else:
                ff, ffs = c["ff_exp"], c["ff_shexp"]
                add(p + "ffn_gate_inp.weight", (D, E), "linear", 2.0)
                if self.merged(M_GATE_UP_EXPS):
                    add(p + "ffn_gate_up_exps.weight", (D, 2 * ff, E))
                else:
                    add(p + "ffn_gate_exps.weight", (D, ff, E))
                    add(p + "ffn_up_exps.weight", (D, ff, E))
                add(p + "ffn_down_exps.weight", (ff, D, E))
                add(p + "ffn_gate_inp_shexp.weight", (D,) if c["shexp_gate_1d"] else (D, 1))
                add(p + "ffn_gate_shexp.weight", (D, ffs))
                add(p + "ffn_up_shexp.weight", (D, ffs))
                add(p + "ffn_down_shexp.weight", (ffs, D))
            if il >= self.n_layer:
                add(p + "nextn.eh_proj.weight", (2 * D, D))
                add(p + "nextn.enorm.weight", (D,), "norm")
                add(p + "nextn.hnorm.weight", (self.hc_dim,), "norm")
                add(p + "nextn.hc_head_norm.weight", (self.hc_dim,), "norm")
                add(p + "nextn.hc_head_down.weight", (self.hc_dim, c["hc_lr"]))
                add(p + "nextn.hc_head_up.weight", (c["hc_lr"], self.hc_dim))

        add("output_hc_norm.weight", hc_norm, "norm")
        add("output_hc_down.weight", (self.hc_dim, c["hc_lr"]))
        add("output_hc_up.weight", (c["hc_lr"], self.hc_dim))
        if not c["tied"]:
            add("output.weight", (D, self.n_vocab), "linear", 2.0)
        return out

    def tensor_data(self, name: str, ne: tuple[int, ...], kind: str, gain: float) -> np.ndarray:
        seed = fnv1a64(f"{self.name}/{name}")
        shape = tuple(reversed(ne))
        if kind == "linear":
            return bell(seed, shape, gain / math.sqrt(ne[0]))
        if kind == "embed":
            return bell(seed, shape, gain / math.sqrt(ne[0]) if self.cfg["tied"] else gain)
        if kind == "table":
            return bell(seed, shape, 1.0)
        if kind == "norm":     # stored gammas: 1 + w, as the converter folds the zero-centred ones
            return bell(seed, shape, 0.05, 1.0)
        if kind == "conv":     # depthwise causal conv, fan-in = kernel width
            return bell(seed, shape, 1.0 / math.sqrt(ne[0]))
        if kind == "dt_bias":
            return bell(seed, shape, 0.5)
        if kind == "ssm_a":    # -exp(A_log) of the checkpoint: negative decay rates
            return uniform(seed, shape, -2.0, -0.25)
        raise ValueError(kind)

    def size_label(self, tensors: list[tuple[str, tuple[int, ...], str, float]]) -> str:
        """general.size_label as gguf-py computes it from the tensor shapes."""
        total = shared = expert = expert_sum = n_expert_tensors = 0
        for name, ne, _, _ in tensors:
            size = int(np.prod(ne, dtype=np.int64))
            if "_exps." in name and len(ne) >= 3:
                count = ne[1] if ".bias" in name else ne[2]  # shape[-2] / shape[-3] in numpy order
                expert += size // count
                expert_sum += count
                n_expert_tensors += 1
            else:
                shared += size
            total += size
        n_exp = expert_sum // n_expert_tensors if n_expert_tensors else 0

        def rounded(n: int) -> str:
            if n > 1e12:
                scaled, suffix = n * 1e-12, "T"
            elif n > 1e9:
                scaled, suffix = n * 1e-9, "B"
            elif n > 1e6:
                scaled, suffix = n * 1e-6, "M"
            else:
                scaled, suffix = n * 1e-3, "K"
            fix = max(2 - len(str(round(scaled)).lstrip("0")), 0)
            return f"{scaled:.{fix}f}{suffix}"

        return f"{n_exp}x{rounded(shared + expert)}" if n_exp > 0 else rounded(total)

    def kvs(self, vocab: "tiny_bpe.TinyVocab", tensors) -> list[tuple[str, object, int, int | None]]:
        """Key/values in the order the converter writes them."""
        c = self.cfg
        a = ARCH + "."
        kv: list[tuple[str, object, int, int | None]] = []

        def put(key: str, value: object, vtype: int, subtype: int | None = None) -> None:
            kv.append((key, value, vtype, subtype))

        put("general.architecture", ARCH, G.STRING)
        put("general.type", "model", G.STRING)
        put("general.name", self.name, G.STRING)
        put("general.size_label", self.size_label(tensors), G.STRING)
        # TextModel.set_gguf_parameters
        put(a + "block_count", self.n_all, G.UINT32)
        put(a + "context_length", c["n_ctx"], G.UINT32)
        put(a + "embedding_length", self.n_embd, G.UINT32)
        put(a + "feed_forward_length", c["n_ff"], G.UINT32)
        put(a + "attention.head_count", c["n_head"], G.UINT32)
        put(a + "attention.head_count_kv", c["n_head_kv"], G.UINT32)
        put(a + "rope.dimension_sections", list(c["sections"]) + [0] * (4 - len(c["sections"])), G.ARRAY, G.INT32)
        put(a + "rope.freq_base", c["rope_theta"], G.FLOAT32)
        put(a + "attention.layer_norm_rms_epsilon", c["rms_eps"], G.FLOAT32)
        put(a + "expert_count", c["n_expert"], G.UINT32)
        put(a + "expert_used_count", c["n_expert_used"], G.UINT32)
        put(a + "attention.key_length", c["head_dim"], G.UINT32)
        put(a + "attention.value_length", c["head_dim"], G.UINT32)
        put("general.file_type", 0, G.UINT32)  # ALL_F32
        # Qwen2MoeModel
        if c["n_expert"] > 0:
            if c["ff_exp_array"]:
                put(a + "expert_feed_forward_length", [c["ff_exp"]] * self.n_all, G.ARRAY, G.INT32)
            else:
                put(a + "expert_feed_forward_length", c["ff_exp"], G.UINT32)
            put(a + "expert_shared_feed_forward_length", c["ff_shexp"], G.UINT32)
        # _QwenMtpMixin
        if c["n_mtp"] > 0:
            put(a + "nextn_predict_layers", c["n_mtp"], G.UINT32)
        # Qwen3NextModel
        put(a + "ssm.conv_kernel", c["conv"], G.UINT32)
        put(a + "ssm.state_size", c["state"], G.UINT32)
        put(a + "ssm.group_count", c["groups"], G.UINT32)
        put(a + "ssm.time_step_rank", c["dt_rank"], G.UINT32)
        put(a + "ssm.inner_size", self.value_dim, G.UINT32)
        if c["pattern"] == "both":
            put(a + "attention.recurrent_layers", list(self.recurrent), G.ARRAY, G.BOOL)
        put(a + "full_attention_interval", c["interval"], G.UINT32)
        put(a + "rope.dimension_count", self.n_rot, G.UINT32)
        # Qwen4ExpTextModel
        put(a + "hyper_connection.count", c["hc"], G.UINT32)
        if c["hc_extra_keys"]:  # not written by the converter; ignored by the loader
            put(a + "hyper_connection.sinkhorn_iterations", 2, G.UINT32)
            put(a + "hyper_connection.epsilon", 1e-6, G.FLOAT32)
        put(a + "hyper_connection.low_rank", c["hc_lr"], G.UINT32)
        put(a + "attention.indexer.head_count", c["idx_heads"], G.UINT32)
        put(a + "attention.indexer.key_length", c["idx_dim"], G.UINT32)
        put(a + "attention.indexer.top_k", c["top_k"], G.UINT32)
        put(a + "attention.compress_ratios",
            [0 if self.recurrent[i] else c["ratio"] for i in range(self.n_all)], G.ARRAY, G.INT32)
        ple = c["ple"]
        if ple is not None:
            put(a + "ple.layers", [ple["layer"]], G.ARRAY, G.INT32)
            put(a + "ple.ngram_size", ple["ngram"], G.UINT32)
            put(a + "ple.heads_per_ngram", ple["heads_per_ngram"], G.UINT32)
            put(a + "ple.conv_kernel", ple["kernel"], G.UINT32)
            put(a + "ple.eos_token_id", vocab.eos_id, G.UINT32)
            if ple["image_token"]:
                put(a + "ple.image_token_id", vocab.image_id, G.UINT32)
            put(a + "embedding_length_per_layer_input", self.ple_head_dim, G.UINT32)
            put(a + "ple.layer_multipliers", list(ple["multipliers"]), G.ARRAY, G.UINT64)
            put(a + "ple.head_offsets", list(self.ple_offsets), G.ARRAY, G.UINT64)
            put(a + "ple.head_vocab_sizes", list(ple["vocab_sizes"]), G.ARRAY, G.UINT64)
        put("general.quantization_version", 2, G.UINT32)
        kv.extend(vocab.gguf_kvs())
        return kv

    def summary(self) -> dict:
        """Key hparams for the manifest."""
        c = self.cfg
        d = dict(
            n_vocab=self.n_vocab, n_layer=self.n_layer, n_mtp=c["n_mtp"], block_count=self.n_all,
            n_ctx_train=c["n_ctx"], n_embd=self.n_embd, n_head=c["n_head"], n_head_kv=c["n_head_kv"],
            head_dim=c["head_dim"], n_rot=self.n_rot, rope_sections=list(c["sections"]) + [0] * (4 - len(c["sections"])),
            rope_freq_base=c["rope_theta"], rms_eps=c["rms_eps"],
            n_expert=c["n_expert"], n_expert_used=c["n_expert_used"], n_ff=c["n_ff"],
            n_ff_exp=c["ff_exp"], n_ff_exp_as_array=c["ff_exp_array"], n_ff_shexp=c["ff_shexp"],
            ssm_conv_kernel=c["conv"], ssm_state=c["state"], ssm_groups=c["groups"], ssm_dt_rank=c["dt_rank"],
            ssm_inner=self.value_dim,
            hc=c["hc"], hc_low_rank=c["hc_lr"], hc_extra_keys=c["hc_extra_keys"],
            hc_norm_layout="2-D [n_embd, hc]" if c["hc_norm_2d"] else "1-D [hc * n_embd]",
            ffn_gate_inp_shexp_layout="1-D [n_embd]" if c["shexp_gate_1d"] else "2-D [n_embd, 1]",
            indexer_heads=c["idx_heads"], indexer_key_length=c["idx_dim"], indexer_top_k=c["top_k"],
            compress_ratio=c["ratio"],
            full_attention_layers=[i for i in range(self.n_all) if not self.recurrent[i]],
            layer_pattern_keys=("attention.recurrent_layers + full_attention_interval" if c["pattern"] == "both"
                                else "full_attention_interval only"),
            full_attention_interval=c["interval"],
            tied_output=c["tied"], merged_tensors=sorted(c["merges"]),
        )
        ple = c["ple"]
        if ple is None:
            d["ple"] = None
        else:
            d["ple"] = dict(layer=ple["layer"], ngram_size=ple["ngram"], heads_per_ngram=ple["heads_per_ngram"],
                            n_heads=self.ple_heads, head_dim=self.ple_head_dim, conv_kernel=ple["kernel"],
                            layer_multipliers=[str(m) for m in ple["multipliers"]],
                            head_offsets=self.ple_offsets, head_vocab_sizes=list(ple["vocab_sizes"]),
                            table_rows=ple["rows"], image_token_id_written=ple["image_token"])
        return d


# ---------------------------------------------------------------------------------------------
# driver
# ---------------------------------------------------------------------------------------------
def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_variant(name: str, out_dir: str, vocab: "tiny_bpe.TinyVocab") -> dict:
    spec = Spec(name, VARIANTS[name], vocab.n_vocab)
    tensors = spec.tensors()
    w = G.GGUFWriter()
    for key, value, vtype, subtype in spec.kvs(vocab, tensors):
        w.add(key, value, vtype, subtype)
    n_params = 0
    for tname, ne, kind, gain in tensors:
        data = spec.tensor_data(tname, ne, kind, gain)
        w.add_tensor(tname, data, G.GGML_F32, ne=ne)
        n_params += data.size
    path = os.path.join(out_dir, name + ".gguf")
    size = w.write(path)
    entry = dict(file=os.path.basename(path), type="F32", sha256=sha256_file(path), size=size,
                 n_tensors=len(tensors), n_kv=len(w.kv), n_params=n_params,
                 size_label=next(val for key, _, val, _ in w.kv if key == "general.size_label"))
    entry.update(spec.summary())
    entry["llama_cpp_loads"] = True
    entry["maya_expect"] = "refuse (dense FFN, expert_count 0)" if VARIANTS[name]["n_expert"] == 0 else "load"
    return entry


def to_json(obj, level: int = 0) -> str:
    """JSON with two-space indentation and lists of scalars on one line."""
    pad = "  " * level
    if isinstance(obj, dict):
        if not obj:
            return "{}"
        items = [f"{pad}  {json.dumps(k)}: {to_json(v, level + 1)}" for k, v in obj.items()]
        return "{\n" + ",\n".join(items) + "\n" + pad + "}"
    if isinstance(obj, (list, tuple)):
        if all(not isinstance(v, (dict, list, tuple)) for v in obj):
            return "[" + ", ".join(json.dumps(v, ensure_ascii=False) for v in obj) + "]"
        items = [f"{pad}  {to_json(v, level + 1)}" for v in obj]
        return "[\n" + ",\n".join(items) + "\n" + pad + "]"
    return json.dumps(obj, ensure_ascii=False)


def find_quantize(explicit: str | None) -> str | None:
    for cand in (explicit, os.environ.get("LLAMA_QUANTIZE"), shutil.which("llama-quantize")):
        if cand and os.path.isfile(cand) and os.access(cand, os.X_OK):
            return cand
    return None


def quantize_all(out_dir: str, binary: str, threads: int) -> list[dict]:
    src = os.path.join(out_dir, QUANT_SOURCE + ".gguf")
    results = []
    for qtype in QUANT_TYPES:
        dst = os.path.join(out_dir, f"{QUANT_SOURCE}-{qtype}.gguf")
        proc = subprocess.run([binary, src, dst, qtype, str(threads)], stdout=subprocess.PIPE,
                              stderr=subprocess.STDOUT, text=True, errors="replace")
        entry = dict(file=os.path.basename(dst), source=QUANT_SOURCE + ".gguf", quantize_type=qtype,
                     ok=proc.returncode == 0 and os.path.isfile(dst))
        if entry["ok"]:
            entry["sha256"] = sha256_file(dst)
            entry["size"] = os.path.getsize(dst)
            with G.GGUFReader(dst) as r:
                counts: dict[str, int] = {}
                for t in r.tensors:
                    counts[t.type_name] = counts.get(t.type_name, 0) + 1
                entry["tensor_types"] = dict(sorted(counts.items()))
                entry["file_type"] = r.get("general.file_type")
        else:
            tail = [ln for ln in proc.stdout.splitlines() if ln.strip()][-3:]
            entry["error"] = " | ".join(tail)
            if os.path.isfile(dst):
                os.remove(dst)
        results.append(entry)
        print(f"  quantize {qtype:10s} {'ok' if entry['ok'] else 'FAILED: ' + entry['error']}")
    return results


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description="write tiny random-weight Qwen4 MoE (qwen4exp) GGUF files")
    ap.add_argument("--out", default=DEFAULT_OUT, help=f"output directory (default {DEFAULT_OUT})")
    ap.add_argument("--variant", default="all", help="variant name or 'all': " + ", ".join(VARIANTS))
    ap.add_argument("--quantize", action="store_true", help=f"also quantize {QUANT_SOURCE} with llama-quantize")
    ap.add_argument("--llama-quantize", metavar="PATH", help="llama-quantize binary (default $LLAMA_QUANTIZE, PATH)")
    ap.add_argument("--threads", type=int, default=2, help="llama-quantize threads (default 2)")
    ap.add_argument("--manifest", metavar="FILE", help="write a JSON manifest of the generated files")
    ap.add_argument("--check", metavar="MANIFEST",
                    help="compare the sha256 of the files just written with MANIFEST (exit 4 on a mismatch)")
    args = ap.parse_args(argv[1:])

    names = list(VARIANTS) if args.variant == "all" else [args.variant]
    for n in names:
        if n not in VARIANTS:
            ap.error(f"unknown variant {n!r}")
    if args.quantize and QUANT_SOURCE not in names:
        names.append(QUANT_SOURCE)
    os.makedirs(args.out, exist_ok=True)

    vocab = tiny_bpe.build_vocab()
    entries = {}
    for n in names:
        e = write_variant(n, args.out, vocab)
        entries[n] = e
        print(f"{e['file']}: {e['size']} bytes, {e['n_tensors']} tensors, {e['n_params']} params, "
              f"{e['size_label']}, sha256 {e['sha256']}")

    quant = None
    if args.quantize:
        binary = find_quantize(args.llama_quantize)
        if binary is None:
            print("llama-quantize not found (use --llama-quantize or $LLAMA_QUANTIZE)", file=sys.stderr)
            return 1
        quant = quantize_all(args.out, binary, args.threads)

    if args.manifest:
        manifest = dict(
            generator="tools/qwen4/make_tiny_gguf.py", generator_version=GENERATOR_VERSION,
            specification="llama.cpp PR #33626 (commit c1ba741d)", architecture=ARCH,
            determinism="splitmix64 per tensor, seed = FNV-1a-64('<variant>/<tensor name>'); "
                        "Irwin-Hall(4 x 24-bit) values scaled in float64, rounded to float32",
            tokenizer=dict(model="gpt2", pre="qwen4", n_vocab=vocab.n_vocab, n_merges=len(vocab.merges),
                           n_bpe_tokens=vocab.n_bpe_tokens, first_special_id=vocab.n_bpe_tokens,
                           bos_id=vocab.bos_id, eos_id=vocab.eos_id, pad_id=vocab.pad_id,
                           image_pad_id=vocab.image_id,
                           chat_template_sha256=tiny_bpe.CHAT_TEMPLATE_SHA256),
            variants=entries,
        )
        if quant is not None:
            manifest["quantized"] = quant
        with open(args.manifest, "w", encoding="utf-8") as f:
            f.write(to_json(manifest) + "\n")

    if args.check:
        with open(args.check, encoding="utf-8") as f:
            ref = json.load(f)
        want = {e["file"]: e["sha256"] for e in ref.get("variants", {}).values()}
        want.update({q["file"]: q["sha256"] for q in ref.get("quantized", []) if q.get("ok")})
        got = {e["file"]: e["sha256"] for e in entries.values()}
        got.update({q["file"]: q["sha256"] for q in (quant or []) if q["ok"]})
        bad = 0
        for fname, digest in got.items():
            status = "missing from manifest" if fname not in want else ("same" if want[fname] == digest else "DIFFERENT")
            bad += status != "same"
            print(f"  check {fname:32s} {status}")
        if bad:
            print(f"{bad} file(s) differ from {args.check}", file=sys.stderr)
            return 4
    return 0 if quant is None or all(q["ok"] for q in quant) else 3


if __name__ == "__main__":
    sys.exit(main(sys.argv))
