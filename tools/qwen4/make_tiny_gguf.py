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
#   q4tiny-dense   dense FFN without the expert_count / expert_used_count keys (as the converter writes
#                  a dense model); llama.cpp loads it, a Qwen4 MoE engine must refuse it
#   q4tiny-conv    what a default converter run (--outtype auto) writes for a BF16 checkpoint, with the key
#                  set of the real Qwen4-35B-A3B files: BF16, F32 by the converter's rules, no
#                  feed_forward_length, bos or normalizer.nfc key, general.sampling.*; HC 4, PLE on layer 1,
#                  rows a multiple of 256, QSA top_k 8, ple.eos_token_id <|endoftext|> (the padding id, not
#                  the tokenizer EOS <|im_end|>, as in the real files); llama-quantize copies keep the BF16
#                  indexer projections
#   q4tiny-fp8     an FP8 n-gram table kept by the converter: per_layer_token_embd F8_E4M3 + its F32 scale,
#                  MOSTLY_F8_E4M3, no merged tensors (an FP8 checkpoint's quantization_config disables them)
#
# File layouts (written with --variant all, into <out>/layouts/; docs/QWEN4MOE_PLAN.md 1.2(b) and 2.1b),
# q4tiny-full in other files, as convert_hf_to_gguf.py and llama-gguf-split write them, with the same tensor bytes:
#   q4tiny-trunk.gguf + mtp-q4tiny-trunk.gguf    --no-mtp trunk (block_count 8, no nextn key) and --mtp file
#                                                (token_embd, output, blk.8.*; block_count 9; no PLE keys)
#   no-ple-q4tiny-full.gguf + ple-q4tiny-full.gguf   --no-ple (table metadata kept) and --ple-only (one tensor,
#                                                the hyperparameters but no tokenizer), loaded with --ple
#   q4tiny-full-0000N-of-00002.gguf              llama-gguf-split --split-max-tensors 104 (2 parts)
#   q4tiny-tbl-0000N-of-00002.gguf               a 2-way split whose part 2 holds only the PLE table: with the
#                                                table given separately, part 2 may be skipped or missing
#   ple-q4tiny-full-bare.gguf                    the table alone, without any key: a table file all the same
#   bad/no-ple-q4tiny-full.gguf                  a PLE model without its table (refused: none of the ple-*.gguf
#                                                beside it is its table)
#   bad/mtp-q4tiny-hc2.gguf                      an MTP file of an HC 2 twin: does not match q4tiny-trunk (HC 4)
#   bad/mtp-q4tiny-{tok,vocab,eps}.gguf          mtp-q4tiny-trunk.gguf with token 600 renamed, with one more token,
#                                                with rms epsilon 1e-5: none matches q4tiny-trunk
#   bad/ple-q4tiny-{offsets,short}.gguf          ple-q4tiny-full.gguf with other ple.head_offsets, with 8 rows
#                                                fewer than the head ranges index
#
# Determinism: every tensor comes from a splitmix64 stream seeded with FNV-1a-64 of
# "<variant>/<tensor name>"; values are exact integer sums (Irwin-Hall of four 24-bit uniforms)
# scaled once in float64 and rounded to float32, so the files are byte-identical everywhere.
"""Generate the tiny Qwen4 MoE GGUF test files.

    make_tiny_gguf.py [--out DIR] [--variant NAME|all] [--quantize] [--manifest FILE] [--check FILE]

--quantize also runs llama-quantize on q4tiny-wide for every type in QUANT_TYPES and on q4tiny-conv for
every type in CONV_QUANT_TYPES (binary from --llama-quantize, $LLAMA_QUANTIZE or PATH); failures are
reported (exit 3).
--manifest writes the file names, sha256 and key hparams as JSON (tests/qwen4moe/tiny_manifest.json;
the quantized entries of an existing manifest are kept when --quantize is not given);
--check compares the files just written with such a manifest (exit 4 on any difference).
--variant all also writes the file layouts into <out>/layouts/.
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
LAYOUT_DIR = "layouts"
LAYOUT_SOURCE = "q4tiny-full"
LAYOUT_SPLIT_MAX_TENSORS = 104  # llama-gguf-split --split-max-tensors: 207 tensors in two parts
# copies of the converter-typed BF16 file, as the real quantized downloads are made: llama-quantize keeps its F32
# tensors and never quantizes the indexer projections (BF16 in every copy); ple_conv1d rows are too short (F16)
CONV_QUANT_TYPES = ("Q8_0", "Q4_K_M", "Q6_K", "IQ4_XS", "Q4_K_M-mix")
CONV_QUANT_SOURCE = "q4tiny-conv"
# "<type>-mix": llama-quantize <type> with --tensor-type overrides (first match wins) that give every tensor class
# the type the real UD-Q4_K_M download has for most of its layers: the MTP block (blk.4 here) Q5_K, ple_key/value
# BF16, the PLE table IQ4_NL, attention, shared experts, HC and SSM projections Q8_0, ffn_down_exps Q5_K
CONV_QUANT_RECIPES = {
    "Q4_K_M-mix": ("Q4_K_M", (r"blk\.4\.=q5_k", r"ple_(key|value)=bf16", r"per_layer_token_embd=iq4_nl",
                              r"attn_(q|k|v|output)\.=q8_0", r"_shexp=q8_0", r"hc_=q8_0",
                              r"ssm_(beta_alpha|out)=q8_0", r"ffn_down_exps=q5_k", r"token_embd=q5_k",
                              r"^output\.weight=q8_0")),
}
QUANT_JOBS = ((QUANT_SOURCE, QUANT_TYPES), (CONV_QUANT_SOURCE, CONV_QUANT_TYPES))

# general.file_type (llama_ftype)
FILE_TYPE = {"f32": 0, "converter-bf16": 32}
FTYPE_MOSTLY_F8_E4M3 = 42
FP8_PLE_SCALE = 0.015  # per_layer_token_embd.scale of q4tiny-fp8 (an FP8 checkpoint's amax / 448)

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
        expert_keys=False,  # base.py writes expert_count / expert_used_count only when config.json has them
    ),
    # the options below default to the files above: types "f32", expert_keys True, sampling and card None,
    # tokenizer_keys "tiny" (with bos_token_id and normalizer.nfc); n_ff None leaves feed_forward_length out
    "q4tiny-conv": dict(
        n_layer=4, n_mtp=1, full_layers=(3,), pattern="both", interval=4,
        n_ctx=4096, n_embd=256, n_head=8, n_head_kv=1, head_dim=64, rotary=0.25, sections=(3, 3, 2),
        rope_theta=10000000.0, rms_eps=1e-6,
        n_expert=8, n_expert_used=2, ff_exp=256, ff_exp_array=False, ff_shexp=256, n_ff=None,
        conv=4, state=64, groups=2, dt_rank=4,
        hc=4, hc_lr=256, hc_extra_keys=False, hc_norm_2d=False, shexp_gate_1d=False,
        idx_heads=4, idx_dim=64, top_k=8, ratio=4,
        ple=dict(layer=1, ngram=3, heads_per_ngram=1, kernel=4,
                 multipliers=(23703573157769, 20109073645365, 8052911324071),  # the real file's
                 vocab_sizes=(2039, 2053), rows=4096, image_token=True,       # table rows padded to 512
                 eos="pad"),  # the real files' PLE EOS: <|endoftext|>, so <|im_end|> does not cut the window
        tied=False, merges=CONVERTER_DEFAULT_MERGES,
        types="converter-bf16", sampling=(20, 0.95, 1.0), card=("apache-2.0", ("text-generation",)),
        tokenizer_keys="real",
    ),
    "q4tiny-fp8": dict(
        n_layer=4, n_mtp=1, full_layers=(3,), pattern="both", interval=4,
        n_ctx=4096, n_embd=64, n_head=4, n_head_kv=1, head_dim=32, rotary=0.5, sections=(3, 3, 2),
        rope_theta=10000000.0, rms_eps=1e-6,
        n_expert=8, n_expert_used=2, ff_exp=32, ff_exp_array=False, ff_shexp=32, n_ff=None,
        conv=4, state=16, groups=2, dt_rank=4,
        hc=4, hc_lr=16, hc_extra_keys=False, hc_norm_2d=False, shexp_gate_1d=False,
        idx_heads=4, idx_dim=32, top_k=8, ratio=4,
        ple=dict(layer=1, ngram=3, heads_per_ngram=1, kernel=4,
                 multipliers=(23703573157769, 20109073645365, 8052911324071),
                 vocab_sizes=(509, 521), rows=1536, image_token=True, fp8=True),
        tied=False, merges=(),
        types="converter-bf16", sampling=(20, 0.95, 1.0), card=("apache-2.0", ("text-generation",)),
        tokenizer_keys="real",
    ),
}

# how each file relates to converter output (conversion/*.py at c1ba741d) and to the real Qwen4-35B-A3B GGUFs
# (unsloth/Qwen4-35B-A3B-GGUF headers); written to the manifest
_COMMON_TINY = ["every tensor F32 (real: BF16 with the converter's F32 rules, see q4tiny-conv)",
                "feed_forward_length written (real: no key; config.json has no intermediate_size)",
                "tokenizer.ggml.bos_token_id and tokenizer.ggml.normalizer.nfc written (real: neither)",
                "no general.sampling.* keys (real: top_k 20, top_p 0.95, temp 1.0)"]
_PLE_EOS = ("ple.eos_token_id 558 = tokenizer EOS <|im_end|> (real: <|endoftext|>, the padding id, not the "
            "tokenizer EOS); the oracle's fixed prompt has 558 at position 16 and requires it")
PROVENANCE: dict[str, dict] = {
    "q4tiny-full": dict(
        converter_output="yes: --outtype f32 --fuse-gate-up-exps, config.json with intermediate_size",
        departures_from_real=_COMMON_TINY + ["ffn_gate_up_exps fused (real: ffn_gate_exps + ffn_up_exps)", _PLE_EOS]),
    "q4tiny-split": dict(
        converter_output="no: deliberate loader-tolerance cases, not representative of a converted file",
        departures_from_real=_COMMON_TINY + [
            "expert_feed_forward_length ARRAY[INT32] per layer (converter and real: UINT32)",
            "hyper_connection.sinkhorn_iterations and hyper_connection.epsilon (never written; the loader ignores them)",
            "HC gammas 2-D [n_embd, hc] (real: 1-D [hc * n_embd])",
            "ffn_gate_inp_shexp 1-D [n_embd] (real: 2-D [n_embd, 1])",
            "no merged tensors and a tied output (real: qkv_gate, beta_alpha, down_inject merged; output.weight)",
            "full_attention_interval 4 disagrees with attention.recurrent_layers (real: they agree)"]),
    "q4tiny-sparse": dict(
        converter_output="no: attention.recurrent_layers left out (the converter always writes it for Qwen4), "
                         "to test the full_attention_interval fallback; q4tiny-conv is the converter-shaped file "
                         "whose QSA drops pools",
        departures_from_real=_COMMON_TINY + ["no attention.recurrent_layers (real: written)"]),
    "q4tiny-wide": dict(
        converter_output="yes: --outtype f32; the source of the llama-quantize copies q4tiny-wide-*",
        departures_from_real=_COMMON_TINY + [
            "its llama-quantize copies quantize from F32, so their indexer projections are F32 (real downloads: "
            "BF16, as in q4tiny-conv-*)", "no ple.image_token_id (real: written)", _PLE_EOS]),
    "q4tiny-dense": dict(
        converter_output="yes: a dense Qwen4ForCausalLM conversion has no expert keys",
        departures_from_real=["dense FFN: not a Qwen4 MoE model (no real file is dense)"] + _COMMON_TINY),
    "q4tiny-conv": dict(
        converter_output="yes: the default --outtype auto conversion of a BF16 checkpoint (MOSTLY_BF16), "
                         "with the real files' key set and types",
        departures_from_real=["no general.quantized_by / general.repo_url (keys of the uploader)",
                              "tiny sizes: 4 + 1 blocks, n_embd 256, 8 experts (2 used), 2 PLE heads"]),
    "q4tiny-fp8": dict(
        converter_output="yes: --outtype auto keeps an FP8 n-gram table as F8_E4M3 + per_layer_token_embd.scale "
                         "(MOSTLY_F8_E4M3); quantization_config turns off the shared-input merges",
        departures_from_real=["only the n-gram table is FP8 (an FP8 checkpoint's linear layers would be "
                              "F8_E4M3 with scales too); the real BF16 files have no FP8 tensor", _PLE_EOS]),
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


# the 127 non-negative finite FP8 E4M3 (e4m3fn: bias 7, no infinity, 0x7F NaN) values of codes 0x00..0x7E, increasing
_E4M3_CODES = np.arange(127)
E4M3_VALUES = np.where(_E4M3_CODES >> 3 == 0, (_E4M3_CODES & 7) * 2.0 ** -9,
                       (1 + (_E4M3_CODES & 7) / 8) * 2.0 ** ((_E4M3_CODES >> 3) - 7))


def f32_to_e4m3(x: np.ndarray) -> np.ndarray:
    """FP8 E4M3 codes of float32 values, rounded to nearest, ties to the even code; |x| above 448 is refused."""
    a = np.abs(np.asarray(x, dtype=np.float32).astype(np.float64))
    if not np.isfinite(a).all() or a.max(initial=0.0) > E4M3_VALUES[-1]:
        raise ValueError("value outside the finite E4M3 range")
    hi = np.minimum(np.searchsorted(E4M3_VALUES, a, side="left"), len(E4M3_VALUES) - 1)
    lo = np.maximum(hi - 1, 0)
    d_lo, d_hi = a - E4M3_VALUES[lo], E4M3_VALUES[hi] - a
    code = np.where((d_hi < d_lo) | ((d_hi == d_lo) & (hi % 2 == 0)), hi, lo)
    return (code | np.where(np.asarray(x) < 0, 0x80, 0)).astype(np.uint8)


def e4m3_to_f32(codes: np.ndarray) -> np.ndarray:
    """float32 values of finite FP8 E4M3 codes."""
    c = np.asarray(codes, dtype=np.uint8)
    v = E4M3_VALUES[np.minimum(c & 0x7F, 126)]
    return np.where(c & 0x80, -v, v).astype(np.float32)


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
            if ple.get("fp8"):  # qwen4exp.py _place_ple_shard: the scale follows the table
                add("per_layer_token_embd.scale", (1,), "scale")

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
        if kind == "scale":    # the per-tensor scale of an FP8 table
            return np.full(shape, FP8_PLE_SCALE, dtype=np.float32)
        raise ValueError(kind)

    def tensor_type(self, name: str, ne: tuple[int, ...]) -> str:
        """ggml type of a tensor in this file. types "f32": all F32. types "converter-bf16": what conversion/base.py
        writes for a BF16 checkpoint with --outtype auto (MOSTLY_BF16): F32 for 1-D tensors, names ending in
        _norm.weight or not in .weight, ffn_gate_inp, ffn_gate_inp_shexp and ssm_conv1d (_tensor_requires_f32),
        BF16 for the rest; an FP8 n-gram table keeps its F8_E4M3 bytes."""
        if self.cfg.get("types", "f32") == "f32":
            return "F32"
        ple = self.cfg["ple"]
        if name == "per_layer_token_embd.weight" and ple is not None and ple.get("fp8"):
            return "F8_E4M3"
        base = name.split(".", 2)[2] if name.startswith("blk.") else name
        if (len(ne) <= 1 or name.endswith("_norm.weight") or not name.endswith(".weight")
                or base in ("ffn_gate_inp.weight", "ffn_gate_inp_shexp.weight", "ssm_conv1d.weight")):
            return "F32"
        return "BF16"

    def tensor_payload(self, name: str, ne: tuple[int, ...], kind: str, gain: float) -> tuple[np.ndarray, str]:
        """(data, ggml type) of a tensor as written: float32 data for F32 and BF16 (the writer rounds to nearest
        even); for an FP8 table the E4M3 codes of its values divided by the scale"""
        data = self.tensor_data(name, ne, kind, gain)
        ttype = self.tensor_type(name, ne)
        if ttype == "F8_E4M3":
            return f32_to_e4m3(data / np.float32(FP8_PLE_SCALE)), ttype
        return data, ttype

    def file_type(self, tensors) -> int:
        """general.file_type as the converter sets it: MOSTLY_F8_E4M3 once an FP8 tensor is kept"""
        if any(self.tensor_type(n, ne) == "F8_E4M3" for n, ne, _, _ in tensors):
            return FTYPE_MOSTLY_F8_E4M3
        return FILE_TYPE[self.cfg.get("types", "f32")]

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
        if c.get("sampling") is not None:  # Metadata.set_gguf_meta_model, from generation_config.json
            top_k, top_p, temp = c["sampling"]
            put("general.sampling.top_k", top_k, G.INT32)
            put("general.sampling.top_p", top_p, G.FLOAT32)
            put("general.sampling.temp", temp, G.FLOAT32)
        put("general.name", self.name, G.STRING)
        put("general.size_label", self.size_label(tensors), G.STRING)
        if c.get("card") is not None:      # from the model card
            license_, tags = c["card"]
            put("general.license", license_, G.STRING)
            put("general.tags", list(tags), G.ARRAY, G.STRING)
        # TextModel.set_gguf_parameters
        put(a + "block_count", self.n_all, G.UINT32)
        put(a + "context_length", c["n_ctx"], G.UINT32)
        put(a + "embedding_length", self.n_embd, G.UINT32)
        if c["n_ff"] is not None:          # config.json intermediate_size (a Qwen4 MoE config has none)
            put(a + "feed_forward_length", c["n_ff"], G.UINT32)
        put(a + "attention.head_count", c["n_head"], G.UINT32)
        put(a + "attention.head_count_kv", c["n_head_kv"], G.UINT32)
        put(a + "rope.dimension_sections", list(c["sections"]) + [0] * (4 - len(c["sections"])), G.ARRAY, G.INT32)
        put(a + "rope.freq_base", c["rope_theta"], G.FLOAT32)
        put(a + "attention.layer_norm_rms_epsilon", c["rms_eps"], G.FLOAT32)
        if c.get("expert_keys", True):
            put(a + "expert_count", c["n_expert"], G.UINT32)
            put(a + "expert_used_count", c["n_expert_used"], G.UINT32)
        put(a + "attention.key_length", c["head_dim"], G.UINT32)
        put(a + "attention.value_length", c["head_dim"], G.UINT32)
        put("general.file_type", self.file_type(tensors), G.UINT32)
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
            put(a + "ple.eos_token_id", vocab.pad_id if ple.get("eos") == "pad" else vocab.eos_id, G.UINT32)
            if ple["image_token"]:
                put(a + "ple.image_token_id", vocab.image_id, G.UINT32)
            put(a + "embedding_length_per_layer_input", self.ple_head_dim, G.UINT32)
            put(a + "ple.layer_multipliers", list(ple["multipliers"]), G.ARRAY, G.UINT64)
            put(a + "ple.head_offsets", list(self.ple_offsets), G.ARRAY, G.UINT64)
            put(a + "ple.head_vocab_sizes", list(ple["vocab_sizes"]), G.ARRAY, G.UINT64)
        put("general.quantization_version", 2, G.UINT32)
        real_tok = c.get("tokenizer_keys", "tiny") == "real"
        kv.extend(vocab.gguf_kvs(bos=not real_tok, nfc=not real_tok))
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
            expert_count_keys=c.get("expert_keys", True),
            sampling=None if c.get("sampling") is None else dict(zip(("top_k", "top_p", "temp"), c["sampling"])),
            tokenizer_keys=("no bos_token_id, no normalizer.nfc (as the real files)"
                            if c.get("tokenizer_keys", "tiny") == "real" else "with bos_token_id and normalizer.nfc"),
        )
        ple = c["ple"]
        if ple is None:
            d["ple"] = None
        else:
            d["ple"] = dict(layer=ple["layer"], ngram_size=ple["ngram"], heads_per_ngram=ple["heads_per_ngram"],
                            n_heads=self.ple_heads, head_dim=self.ple_head_dim, conv_kernel=ple["kernel"],
                            layer_multipliers=[str(m) for m in ple["multipliers"]],
                            head_offsets=self.ple_offsets, head_vocab_sizes=list(ple["vocab_sizes"]),
                            table_rows=ple["rows"], image_token_id_written=ple["image_token"],
                            eos_token=("<|endoftext|> (padding id)" if ple.get("eos") == "pad"
                                       else "<|im_end|> (tokenizer EOS)"))
            if ple.get("fp8"):
                d["ple"]["table_scale"] = FP8_PLE_SCALE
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
    counts: dict[str, int] = {}
    for tname, ne, kind, gain in tensors:
        data, ttype = spec.tensor_payload(tname, ne, kind, gain)
        w.add_tensor(tname, data, ttype, ne=ne)
        n_params += data.size
        counts[ttype] = counts.get(ttype, 0) + 1
    path = os.path.join(out_dir, name + ".gguf")
    size = w.write(path)
    ftype = spec.file_type(tensors)
    entry = dict(file=os.path.basename(path),
                 type={0: "F32", 32: "BF16", FTYPE_MOSTLY_F8_E4M3: "F8_E4M3"}[ftype], sha256=sha256_file(path),
                 size=size, n_tensors=len(tensors), n_kv=len(w.kv), n_params=n_params,
                 size_label=next(val for key, _, val, _ in w.kv if key == "general.size_label"),
                 file_type=ftype, tensor_types=dict(sorted(counts.items())))
    entry.update(PROVENANCE[name])
    entry.update(spec.summary())
    entry["llama_cpp_loads"] = True
    entry["maya_expect"] = "refuse (dense FFN, no expert_count key)" if VARIANTS[name]["n_expert"] == 0 else "load"
    return entry


def write_file(path: str, kvs, tensors, data_of) -> tuple[int, int]:
    """Writes one GGUF file: kvs as (key, value, type, subtype), tensors as (name, ne, kind, gain) whose data
    data_of(name, ne, kind, gain) gives. Returns (size, number of key/values)."""
    w = G.GGUFWriter()
    for key, value, vtype, subtype in kvs:
        w.add(key, value, vtype, subtype)
    for tname, ne, kind, gain in tensors:
        w.add_tensor(tname, data_of(tname, ne, kind, gain), G.GGML_F32, ne=ne)
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    return w.write(path), len(w.kv)


def _with_size_label(spec: Spec, kvs, tensors):
    """The key/values with general.size_label computed from the tensors this file holds."""
    return [(k, spec.size_label(tensors) if k == "general.size_label" else v, t, st) for k, v, t, st in kvs]


def _set_kv(kvs, key: str, value, vtype: int | None = None, subtype: int | None = None):
    """Replaces a key's value (keeping its place), or drops the key when value is None."""
    out = []
    for k, v, t, st in kvs:
        if k != key:
            out.append((k, v, t, st))
        elif value is not None:
            out.append((k, value, t if vtype is None else vtype, st if subtype is None else subtype))
    return out


def write_layouts(out_dir: str, vocab: "tiny_bpe.TinyVocab") -> dict:
    """The file layouts of q4tiny-full (see the header): returns manifest entries by layout file."""
    spec = Spec(LAYOUT_SOURCE, VARIANTS[LAYOUT_SOURCE], vocab.n_vocab)
    full_tensors = spec.tensors()
    full_kvs = spec.kvs(vocab, full_tensors)
    a = ARCH + "."
    n, n_all = spec.n_layer, spec.n_all
    ldir = os.path.join(out_dir, LAYOUT_DIR)
    entries: dict[str, dict] = {}

    def is_mtp_block(name: str) -> bool:
        return any(name.startswith(f"blk.{il}.") for il in range(n, n_all))

    def emit(rel: str, kvs, tensors, role: str, llama_cpp: str, maya: str, sp: Spec = spec) -> None:
        path = os.path.join(ldir, rel)
        size, n_kv = write_file(path, kvs, tensors, sp.tensor_data)
        entries[rel] = dict(file=f"{LAYOUT_DIR}/{rel}", role=role, source=sp.name, sha256=sha256_file(path),
                            size=size, n_tensors=len(tensors), n_kv=n_kv, llama_cpp=llama_cpp, maya_expect=maya)

    # --no-mtp trunk: block_count n, no nextn_predict_layers, per-layer arrays of n entries
    trunk_t = [t for t in full_tensors if not is_mtp_block(t[0])]
    trunk_kv = _set_kv(full_kvs, a + "block_count", n)
    trunk_kv = _set_kv(trunk_kv, a + "nextn_predict_layers", None)
    trunk_kv = _set_kv(trunk_kv, a + "attention.recurrent_layers", list(spec.recurrent[:n]))
    trunk_kv = _set_kv(trunk_kv, a + "attention.compress_ratios",
                       [0 if spec.recurrent[i] else spec.cfg["ratio"] for i in range(n)])
    emit("q4tiny-trunk.gguf", _with_size_label(spec, trunk_kv, trunk_t), trunk_t,
         "--no-mtp trunk of q4tiny-full", "loads (draft-mtp with -md mtp-q4tiny-trunk.gguf)",
         "load; drafting from mtp-q4tiny-trunk.gguf beside it")

    # --mtp file: the embedding, the output and the MTP block; block_count n + 1; no PLE keys
    mtp_t = [t for t in full_tensors if t[0] in ("token_embd.weight", "output.weight") or is_mtp_block(t[0])]
    mtp_kv = [kv for kv in full_kvs if not (kv[0].startswith(a + "ple.") or
                                            kv[0] == a + "embedding_length_per_layer_input")]
    emit("mtp-q4tiny-trunk.gguf", _with_size_label(spec, mtp_kv, mtp_t), mtp_t,
         "--mtp file of q4tiny-full (MTP-only)", "loads as the draft model of q4tiny-trunk.gguf",
         "the MTP file of q4tiny-trunk.gguf")

    # --no-ple / --ple-only
    table = "per_layer_token_embd.weight"
    nople_t = [t for t in full_tensors if t[0] != table]
    nople_kv = _with_size_label(spec, full_kvs, nople_t)
    emit("no-ple-q4tiny-full.gguf", nople_kv, nople_t, "--no-ple q4tiny-full (table metadata kept)",
         "loads with --ple ple-q4tiny-full.gguf", "load with ple-q4tiny-full.gguf beside it")
    ple_t = [t for t in full_tensors if t[0] == table]
    ple_kv = [kv for kv in full_kvs if not kv[0].startswith("tokenizer.")]
    emit("ple-q4tiny-full.gguf", _with_size_label(spec, ple_kv, ple_t), ple_t,
         "--ple-only table file of q4tiny-full (one tensor)", "the --ple file of no-ple-q4tiny-full.gguf",
         "the PLE table file of no-ple-q4tiny-full.gguf")

    # llama-gguf-split: the split keys follow the model's in part 1; the later parts carry only them; a tensor's
    # trailing dimensions of 1 are dropped (gguf_add_tensor writes ggml_n_dims dimensions)
    def split(prefix: str, parts: list[list], role: str, llama_cpp: str, maya: str) -> None:
        def n_dims(ne: tuple[int, ...]) -> tuple[int, ...]:
            while len(ne) > 1 and ne[-1] == 1:
                ne = ne[:-1]
            return ne
        parts = [[(t[0], n_dims(t[1]), t[2], t[3]) for t in p] for p in parts]
        n_parts, total = len(parts), sum(len(p) for p in parts)
        for i, tensors in enumerate(parts):
            keys = [("split.no", i, G.UINT16, None), ("split.tensors.count", total, G.INT32, None),
                    ("split.count", n_parts, G.UINT16, None)]
            kvs = (full_kvs + keys) if i == 0 else keys
            emit(f"{prefix}-{i + 1:05d}-of-{n_parts:05d}.gguf", kvs, tensors, f"{role}, part {i + 1}",
                 llama_cpp, maya)

    m = LAYOUT_SPLIT_MAX_TENSORS
    split("q4tiny-full", [full_tensors[:m], full_tensors[m:]], "2-way split of q4tiny-full",
          "loads from part 1 (byte-identical to llama-gguf-split --split-max-tensors 104)", "load from part 1")
    split("q4tiny-tbl", [nople_t, ple_t], "2-way split of q4tiny-full, part 2 only the PLE table",
          "loads from part 1; with --ple, part 2 may be skipped or missing", "load from part 1")

    # bad layouts
    emit("bad/no-ple-q4tiny-full.gguf", nople_kv, nople_t,
         "a PLE model without its table (no ple-q4tiny-full.gguf beside it; the ple-*.gguf there are not its table)",
         "refuses: check_tensor_dims: tensor 'per_layer_token_embd.weight' not found",
         "refuse: the model has a PLE layer but none of its files holds the table; none of the 2 ple-*.gguf beside it "
         "is its table")
    cfg = dict(VARIANTS[LAYOUT_SOURCE], hc=2)
    twin = Spec(LAYOUT_SOURCE + "-hc2", cfg, vocab.n_vocab)
    twin_tensors = twin.tensors()
    twin_mtp_t = [t for t in twin_tensors if t[0] in ("token_embd.weight", "output.weight") or
                  any(t[0].startswith(f"blk.{il}.") for il in range(twin.n_layer, twin.n_all))]
    twin_kv = [kv for kv in twin.kvs(vocab, twin_tensors) if not (kv[0].startswith(a + "ple.") or
                                                                    kv[0] == a + "embedding_length_per_layer_input")]
    emit("bad/mtp-q4tiny-hc2.gguf", _with_size_label(twin, twin_kv, twin_mtp_t), twin_mtp_t,
         "--mtp file of an HC 2 twin of q4tiny-full",
         "refuses with q4tiny-trunk.gguf: GGML_ASSERT MTP input row width must match the target h_nextn width",
         "refuse: hyper_connection.count 2, the model's 4", sp=twin)

    # the --mtp file of q4tiny-full with one thing changed: a token's text, one more token, the norm epsilon.
    # maya-qwen4moe checks an MTP file's vocabulary and hyperparameters against the model's (plan 2.1b); llama.cpp
    # runs each as the draft-mtp model of q4tiny-trunk (common/speculative.cpp checks a vocabulary for draft-simple)
    runs = "draft-mtp runs it as the -md of q4tiny-trunk.gguf"
    tokens = list(vocab.tokens)
    tokens[600] = "[UNUSED600]"  # "[PAD600]", a padding token
    tok_kv = _set_kv(mtp_kv, "tokenizer.ggml.tokens", tokens)
    emit("bad/mtp-q4tiny-tok.gguf", _with_size_label(spec, tok_kv, mtp_t), mtp_t,
         "--mtp file of q4tiny-full, token 600 renamed", runs + " (no token list check for an MTP draft)",
         "refuse: its token list differs (first difference at id 600)")
    vocab_t = [(t[0], (t[1][0], t[1][1] + 1), t[2], t[3]) if t[0] in ("token_embd.weight", "output.weight") else t
               for t in mtp_t]
    vocab_kv = _set_kv(mtp_kv, "tokenizer.ggml.tokens", list(vocab.tokens) + [f"[PAD{vocab.n_vocab}]"])
    vocab_kv = _set_kv(vocab_kv, "tokenizer.ggml.token_type", list(vocab.token_types) + [tiny_bpe.TOKEN_UNUSED])
    emit("bad/mtp-q4tiny-vocab.gguf", _with_size_label(spec, vocab_kv, vocab_t), vocab_t,
         f"--mtp file of q4tiny-full with one more token ({vocab.n_vocab + 1}: token list, embedding and output)",
         runs + " (no vocabulary size check for an MTP draft)",
         f"refuse: its vocabulary has {vocab.n_vocab + 1} tokens, the model's {vocab.n_vocab}")
    eps_kv = _set_kv(mtp_kv, a + "attention.layer_norm_rms_epsilon", 1e-5)
    emit("bad/mtp-q4tiny-eps.gguf", _with_size_label(spec, eps_kv, mtp_t), mtp_t,
         "--mtp file of q4tiny-full, attention.layer_norm_rms_epsilon 1e-5 (the model's 1e-6)",
         runs + " (with its own epsilon)",
         "refuse: its attention.layer_norm_rms_epsilon is 1e-05, the model's is 1e-06")

    # the --ple-only file of q4tiny-full with other PLE metadata, with too few rows, and without any key. llama.cpp
    # takes the PLE metadata from the model file and only the table from this one; maya-qwen4moe also checks the
    # table file's PLE keys, when it has them, against the model's (plan 2.1b)
    offsets = list(spec.ple_offsets)
    offsets[-1] += 8  # the last head's rows move up by 8: still inside the table's rows
    off_kv = _set_kv(ple_kv, a + "ple.head_offsets", offsets)
    emit("bad/ple-q4tiny-offsets.gguf", _with_size_label(spec, off_kv, ple_t), ple_t,
         "--ple-only file of q4tiny-full whose ple.head_offsets differ (" + ", ".join(map(str, offsets)) + ")",
         "loads with --ple, with the activations of q4tiny-full.gguf (the table file's keys are not read)",
         "refuse: its ple.head_offsets differs from the model's")
    need = spec.ple_offsets[-1] + spec.cfg["ple"]["vocab_sizes"][-1]
    short_t = [(t[0], (t[1][0], need - 8), t[2], t[3]) for t in ple_t]
    emit("bad/ple-q4tiny-short.gguf", _with_size_label(spec, ple_kv, short_t), short_t,
         f"--ple-only file of q4tiny-full with {need - 8} rows (the PLE head ranges index {need})",
         f"refuses with --ple: per_layer_token_embd.weight has {need - 8} rows, too few for the PLE head ranges "
         f"({need})",
         f"refuse: per_layer_token_embd.weight has too few rows for the PLE head ranges ({need})")
    emit("ple-q4tiny-full-bare.gguf", [], ple_t, "the table of q4tiny-full alone: one tensor, no key",
         "loads with --ple, with the activations of q4tiny-full.gguf",
         "the PLE table file of no-ple-q4tiny-full.gguf (given, in a list, or found by content)")
    return entries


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
    results = []
    for source, qtypes in QUANT_JOBS:
        results.extend(quantize_source(out_dir, binary, threads, source, qtypes))
    return results


def quantize_source(out_dir: str, binary: str, threads: int, source: str, qtypes) -> list[dict]:
    src = os.path.join(out_dir, source + ".gguf")
    results = []
    for qtype in qtypes:
        dst = os.path.join(out_dir, f"{source}-{qtype}.gguf")
        base, patterns = CONV_QUANT_RECIPES.get(qtype, (qtype, ()))
        overrides = [arg for p in patterns for arg in ("--tensor-type", p)]
        proc = subprocess.run([binary] + overrides + [src, dst, base, str(threads)], stdout=subprocess.PIPE,
                              stderr=subprocess.STDOUT, text=True, errors="replace")
        entry = dict(file=os.path.basename(dst), source=source + ".gguf", quantize_type=qtype,
                     ok=proc.returncode == 0 and os.path.isfile(dst))
        if patterns:
            entry["tensor_type_overrides"] = list(patterns)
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
        print(f"  quantize {source} {qtype:10s} {'ok' if entry['ok'] else 'FAILED: ' + entry['error']}")
    return results


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description="write tiny random-weight Qwen4 MoE (qwen4exp) GGUF files")
    ap.add_argument("--out", default=DEFAULT_OUT, help=f"output directory (default {DEFAULT_OUT})")
    ap.add_argument("--variant", default="all", help="variant name or 'all': " + ", ".join(VARIANTS))
    ap.add_argument("--quantize", action="store_true",
                    help=f"also quantize {QUANT_SOURCE} and {CONV_QUANT_SOURCE} with llama-quantize")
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
    for source, _ in QUANT_JOBS if args.quantize else ():
        if source not in names:
            names.append(source)
    os.makedirs(args.out, exist_ok=True)

    vocab = tiny_bpe.build_vocab()
    entries = {}
    for n in names:
        e = write_variant(n, args.out, vocab)
        entries[n] = e
        print(f"{e['file']}: {e['size']} bytes, {e['n_tensors']} tensors, {e['n_params']} params, "
              f"{e['size_label']}, sha256 {e['sha256']}")

    layouts = None
    if args.variant == "all":
        layouts = write_layouts(args.out, vocab)
        for e in layouts.values():
            print(f"{e['file']}: {e['size']} bytes, {e['n_tensors']} tensors, sha256 {e['sha256']}")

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
        if layouts is not None:
            manifest["layouts"] = layouts
        if quant is not None:
            manifest["quantized"] = quant
        elif os.path.isfile(args.manifest):
            # keep the quantized entries of the manifest being replaced
            with open(args.manifest, encoding="utf-8") as f:
                old = json.load(f)
            if "quantized" in old:
                manifest["quantized"] = old["quantized"]
        with open(args.manifest, "w", encoding="utf-8") as f:
            f.write(to_json(manifest) + "\n")

    if args.check:
        with open(args.check, encoding="utf-8") as f:
            ref = json.load(f)
        want = {e["file"]: e["sha256"] for e in ref.get("variants", {}).values()}
        want.update({q["file"]: q["sha256"] for q in ref.get("quantized", []) if q.get("ok")})
        want.update({e["file"]: e["sha256"] for e in ref.get("layouts", {}).values()})
        got = {e["file"]: e["sha256"] for e in entries.values()}
        got.update({e["file"]: e["sha256"] for e in (layouts or {}).values()})
        got.update({q["file"]: q["sha256"] for q in (quant or []) if q["ok"]})
        bad = 0
        for fname, digest in got.items():
            status = "missing from manifest" if fname not in want else ("same" if want[fname] == digest else "DIFFERENT")
            bad += status != "same"
            print(f"  check {fname:40s} {status}")
        if bad:
            print(f"{bad} file(s) differ from {args.check}", file=sys.stderr)
            return 4
    return 0 if quant is None or all(q["ok"] for q in quant) else 3


if __name__ == "__main__":
    sys.exit(main(sys.argv))
