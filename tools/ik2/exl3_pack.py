#!/usr/bin/env python3
"""tools/ik2/exl3_pack.py - an EXL3 quant of Inkling-2-Mini (turboderp's exllamav3 quants, e.g.
turboderp/Inkling-2-Mini-exl3, revision sc_3.10bpw) for maya-ik2, with the experts read in place.

    python tools/ik2/exl3_pack.py --src <the EXL3 model folder> [--out <folder>] [--check]

Writes two files into --out (default: the model folder):

  maya-ik2-exl3.gguf          an inkling2 GGUF in llama.cpp master's looped layout (tools/ik2/checkpoint_gguf.py's
                              names and keys) holding everything but the routed experts: the floats as F32, every
                              EXL3 matrix that is not an expert (the attention's projections and gate, the head)
                              decoded and requantized Q8_0, the embedding decoded from exllamav3's n-gram ring codec
                              and requantized Q8_0, and the tokenizer from the folder's tokenizer.json (so
                              tools/strata_tokenizer.py extracts it as from unsloth's GGUF).  ~1.7 GB.
  maya-ik2-exl3-experts.txt   where each expert's three EXL3 matrices (gate, up, down: suh, svh, trellis) sit in the
                              folder's safetensors; the GGUF names it (maya.exl3.experts) and the folder
                              (maya.exl3.src, relative to the GGUF unless absolute).  maya-ik2 reads them from there
                              into pinned memory ([suh | svh | trellis] a part, the mul1 word dropped) and runs them
                              with the EXL3 kernels (src/kernels/cuda/exl3.cu: ik_gate_up / ik_down).

Skipped: the vision tower (an mmproj covers pictures) and the drafter (markov_head.*, layers.* without the
model.llm prefix, mask_embed, fuse_weight, the bare norm.weight).

numpy only (no torch): the EXL3 decode is tools/exl3_pack.py's exl3_rows (the --check reference of Maya's GLM EXL3
packer), the ring codec a transcription of exllamav3's exl3_lib/ngram_codec.py (MIT, turboderp).

--check: decode a few of the experts' rows here and compare against the same rows from the gate/up/down decode in
numpy (a layout check of the index), and round-trip the tokenizer.
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import re
import struct
import sys
import time

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from exl3_pack import SafeTensors, exl3_rows, tile_k2  # noqa: E402
from gguf_writer import GGUFWriter, GGUF_MAGIC  # noqa: E402

ARCH = "inkling2"
GGUF_NAME = "maya-ik2-exl3.gguf"
INDEX_NAME = "maya-ik2-exl3-experts.txt"
MUL1 = 0x83DCD12D
T_F32, T_Q8_0 = 0, 8
ALIGN = 32

# ---- the names (tools/ik2/checkpoint_gguf.py's plan_of, for the names an EXL3 quant keeps) ----------------------
# (the drafter's tensors - markov_head.*, layers.*, mask_embed, fuse_weight, norm.weight - have no model.llm. prefix)
SKIP = re.compile(r"model\.visual\.|mlp\.experts\.")
TOP = {
    "embed": ("token_embd.weight", "embed"),
    "embed_norm.weight": ("token_embd_norm.weight", "f32"),
    "unembed": ("output.weight", "q8"),
    "norm.weight": ("output_norm.weight", "f32"),
    "attn_res.output_query": ("output_res_query.weight", "f32"),
    "middle_cycle_cross_pass_queries": ("loop_res_query.weight", "f32"),
    "middle_cycle_cross_pass_kv_queries": ("loop_kv_res_query.weight", "f32"),
}
ATTN = {
    "wq_du": "attn_q.weight", "wk_dv": "attn_k.weight", "wv_dv": "attn_v.weight",
    "wr_du": "attn_rel.weight", "wo_ud": "attn_output.weight", "gate_attn": "attn_gate.weight",
    "attn_sink_proj.weight": "attn_sink_proj.weight",
    "q_l2_clip.scale": "attn_q_clip.weight", "rel_l2_clip.scale": "attn_rel_clip.weight",
    "rel_logits_proj.proj": "attn_rel_bias.weight",
}


def plan_of(n):
    """a checkpoint name (EXL3 matrices by their prefix) -> (GGUF name, kind): f32 | f32_t | conv | conv_static |
    q8 (an EXL3 matrix) | embed (the ring-coded embedding)"""
    if n in TOP:
        return TOP[n]
    m = re.fullmatch(r"attn_res\.(attn|mlp)_queries\.(\d+)", n)
    if m:
        L = int(m[2]) + (m[1] == "attn")
        return f"blk.{L}.{'attn' if m[1] == 'attn' else 'ffn'}_res_query.weight", "f32"
    m = re.fullmatch(r"layers\.(\d+)\.(.+)", n)
    if not m:
        raise ValueError(f"unexpected tensor {n}")
    L, rest = int(m[1]), m[2]
    root, _, leaf = rest.partition(".")
    if root == "attn_norm":
        return f"blk.{L}.attn_norm.weight", "f32"
    if root in ("q_input_norm", "k_input_norm", "v_input_norm"):
        return f"blk.{L}.attn_{root[0]}_inp_norm.weight", "f32"
    if root == "mlp_norm":
        return f"blk.{L}.ffn_norm.weight", "f32"
    if root == "attn":
        if leaf in ATTN:
            kind = "f32_t" if leaf == "rel_logits_proj.proj" else "f32" if "." in leaf else "q8"
            return f"blk.{L}.{ATTN[leaf]}", kind
        kv, _, part = leaf.partition("_sconv.")
        if part == "weight":
            return f"blk.{L}.attn_{kv}_conv.weight", "conv"
        if part == "static_w":
            return f"blk.{L}.attn_{kv}_conv.weight", "conv_static"
        if part == "weight_proj":
            return f"blk.{L}.attn_{kv}_conv_proj.weight", "f32"
        raise ValueError(f"unexpected short-conv tensor {n}")
    if root == "attn_sconv":
        return f"blk.{L}.attn_post_conv.weight", "conv"
    if root == "mlp_sconv":
        return f"blk.{L}.ffn_post_conv.weight", "conv"
    if root == "mlp":
        if leaf == "gate.weight":
            return f"blk.{L}.ffn_gate_inp.weight", "f32"
        if leaf == "gate.bias":
            return f"blk.{L}.exp_probs_b.bias", "f32"
    if root == "controllers":
        mod, _, leaf2 = leaf.partition(".")
        if not leaf2.endswith("_weight"):
            raise ValueError(f"unexpected controller tensor {n}")
        return f"blk.{L}.loop_{mod}_{leaf2[:-len('_weight')]}.weight", "f32"
    raise ValueError(f"unexpected tensor {n}")


# ---- Q8_0 (ggml's quantize_row_q8_0_ref) ---------------------------------------------------------------------------
def q8_0(w: np.ndarray) -> bytes:
    """[R, K] float -> Q8_0 blocks, R rows of K/32 x 34 bytes"""
    R, K = w.shape
    assert K % 32 == 0, K
    b = np.ascontiguousarray(w, dtype=np.float32).reshape(R, K // 32, 32)
    d = np.abs(b).max(axis=-1) / 127.0
    idv = np.where(d > 0, 1.0 / np.where(d > 0, d, 1.0), 0.0).astype(np.float32)
    x = b * idv[..., None]
    q = np.clip(np.trunc(x + np.copysign(np.float32(0.5), x)), -128, 127).astype(np.int8)
    out = np.empty((R, K // 32, 34), dtype=np.uint8)
    out[..., :2] = d.astype(np.float16).view(np.uint8).reshape(R, K // 32, 2)
    out[..., 2:] = q.view(np.uint8)
    return out.tobytes()


# ---- exllamav3's ring codec (exl3_lib/ngram_codec.py), numpy ------------------------------------------------------
def mul1_codebook() -> np.ndarray:
    s = np.arange(65536, dtype=np.uint64)
    p = (s * np.uint64(MUL1)) & np.uint64(0xFFFFFFFF)
    bs = (p & 255) + ((p >> 8) & 255) + ((p >> 16) & 255) + ((p >> 24) & 255)
    h = (1024 + bs).astype(np.float32)
    k_inv = np.array([0x1EEE], dtype=np.uint16).view(np.float16).astype(np.float32)[0]
    k_bias = np.array([0xC931], dtype=np.uint16).view(np.float16).astype(np.float32)[0]
    return (h * k_inv + k_bias).astype(np.float16).astype(np.float32)


def unpack_rings(packed: np.ndarray, K: int):
    """(N, words) int16 rings -> states (N, dim) int64, scales (N,) float32"""
    words = packed.shape[1] - 1
    dim = (words * 16) // K
    scales = np.ascontiguousarray(packed[:, 0]).view(np.float16).astype(np.float32)
    stream = np.ascontiguousarray(packed[:, 1:]).view(np.uint16).astype(np.int64)
    bit = np.arange(dim) * K
    window = stream[:, bit >> 4] | (stream[:, ((bit >> 4) + 1) % words] << 16)
    sym = (window >> (bit & 15)) & ((1 << K) - 1)
    st = np.zeros_like(sym)
    for j in range((15 + K) // K):
        st |= np.roll(sym, j, axis=1) << (j * K)
    return st & 0xFFFF, scales


def fwht(x: np.ndarray) -> np.ndarray:
    """orthonormal Walsh-Hadamard over the last dimension, natural (Sylvester) order"""
    shape = x.shape
    n = shape[-1]
    x = x.reshape(-1, n)
    h = 1
    while h < n:
        y = x.reshape(-1, n // (2 * h), 2, h)
        x = np.stack((y[:, :, 0] + y[:, :, 1], y[:, :, 0] - y[:, :, 1]), axis=2).reshape(-1, n)
        h *= 2
    return x.reshape(shape) * np.float32(n ** -0.5)


def embed_rows(st: SafeTensors, prefix: str, r0: int, r1: int, C: int, cb: np.ndarray) -> np.ndarray:
    tr = st.raw(prefix + ".trellis").view("<i2").reshape(st.t[prefix + ".trellis"][2])
    signs = st.f32(prefix + ".signs")
    G = signs.shape[0]
    K = (tr.shape[1] // G - 1) // 16
    assert tr.shape[1] == G * (1 + 16 * K) and G * 256 >= C, (tr.shape, G, K)
    rings = np.ascontiguousarray(tr[r0:r1]).reshape((r1 - r0) * G, -1)
    states, scales = unpack_rings(rings, K)
    v = cb[states] * scales[:, None]
    v = fwht(v.reshape(r1 - r0, G, 256)) * signs[None, :, :]
    return v.reshape(r1 - r0, G * 256)[:, :C]


# ---- an EXL3 matrix ------------------------------------------------------------------------------------------------
def exl3_info(st: SafeTensors, p: str):
    """(k, n, k2, cb) of the EXL3 matrix at prefix p; refuses what this tool does not read"""
    if not st.has(p + ".trellis") or not st.has(p + ".suh") or not st.has(p + ".svh"):
        raise SystemExit(f"{p}: not an EXL3 matrix with suh / svh / trellis")
    kt, nt, w = st.t[p + ".trellis"][2]
    if not st.has(p + ".mul1"):
        raise SystemExit(f"{p}: no mul1 (a codebook other than mul1): not supported")
    m = int(st.raw(p + ".mul1").view("<u4")[0])
    if m != MUL1:
        raise SystemExit(f"{p}: mul1 multiplier {m:#x}, not {MUL1:#x}")
    return kt * 16, nt * 16, tile_k2(w, 2, p), 2


def exl3_dense(st: SafeTensors, p: str, rows: int | None = None, chunk: int = 8192):
    """the full matrix's rows (n x k, [out][in]) in chunks of output rows: yields float32 [nc, k]"""
    k, n, k2, cb = exl3_info(st, p)
    tr = st.raw(p + ".trellis").view("<i2").reshape(st.t[p + ".trellis"][2])
    suh, svh = st.f32(p + ".suh"), st.f32(p + ".svh")
    n_out = n if rows is None else rows
    for c0 in range(0, n_out, chunk):
        nc = min(chunk, n_out - c0)
        ncp = (nc + 127) // 128 * 128   # (whole 128-column blocks: the rotation's)
        ncp = min(ncp, n - c0)
        yield exl3_rows(tr, suh, svh, k2, cb, c0, ncp)[:nc]


# ---- the GGUF, streamed ------------------------------------------------------------------------------------------
class Out:
    def __init__(self):
        self.kv = GGUFWriter()
        self.t = []   # (name, gguf dims, type, nbytes, producer)

    def add(self, name, dims, ty, nbytes, fn):
        self.t.append((name, list(dims), ty, nbytes, fn))

    def write(self, path: pathlib.Path):
        tmp = path.with_suffix(path.suffix + ".part")
        with tmp.open("wb") as f:
            f.write(struct.pack("<IIQQ", GGUF_MAGIC, 3, len(self.t), len(self.kv.metadata)))
            for k, (tn, v) in self.kv.metadata.items():
                f.write(self.kv._kv_bytes(k, tn, v))
            off = 0
            for name, dims, ty, nb, _ in self.t:
                f.write(struct.pack("<Q", len(name)) + name.encode())
                f.write(struct.pack("<I", len(dims)) + struct.pack(f"<{len(dims)}Q", *dims))
                f.write(struct.pack("<IQ", ty, off))
                off = (off + nb + ALIGN - 1) // ALIGN * ALIGN
            f.write(b"\0" * ((-f.tell()) % ALIGN))
            t0 = time.time()
            for i, (name, dims, ty, nb, fn) in enumerate(self.t):
                n0 = f.tell()
                for part in fn():
                    f.write(part)
                if f.tell() - n0 != nb:
                    raise SystemExit(f"{name}: wrote {f.tell() - n0} bytes, planned {nb}")
                f.write(b"\0" * ((-f.tell()) % ALIGN))
                if nb > 16 << 20 or i == len(self.t) - 1:
                    print(f"  [{i + 1}/{len(self.t)}] {name} {nb / 1e6:.1f} MB  ({time.time() - t0:.0f} s)",
                          flush=True)
        os.replace(tmp, path)


def f32_bytes(a):
    return np.ascontiguousarray(a, dtype="<f4").tobytes()


# ---- the tokenizer (llama.cpp's _set_vocab_gpt2 typing; tools/exl3_pack.py's tokenizer_meta) ----------------------
def tokenizer_meta(d: pathlib.Path, vocab_size: int) -> dict:
    tj = json.loads((d / "tokenizer.json").read_text(encoding="utf-8"))
    tc = json.loads((d / "tokenizer_config.json").read_text(encoding="utf-8"))
    if tj["model"]["type"] != "BPE":
        raise SystemExit("tokenizer.json is %s, not BPE" % tj["model"]["type"])
    vocab = dict(tj["model"]["vocab"])
    added = {a["content"]: a for a in tj.get("added_tokens", [])}
    for a in added.values():
        vocab[a["content"]] = a["id"]
    rev = {i: s for s, i in vocab.items()}
    tokens, types = [], []
    for i in range(vocab_size):
        if i not in rev:
            tokens.append("[PAD%d]" % i)
            types.append(5)
            continue
        s = rev[i]
        if s in added:
            types.append(3 if added[s].get("special") or (s.startswith("<|") and s.endswith("|>")) else 4)
        else:
            types.append(1)
        tokens.append(s)
    merges = [m if isinstance(m, str) else " ".join(m) for m in tj["model"]["merges"]]
    gen = {}
    if (d / "generation_config.json").exists():
        gen = json.loads((d / "generation_config.json").read_text(encoding="utf-8"))

    def tid(s):
        return vocab[s] if isinstance(s, str) and s in vocab else None
    eos = gen.get("eos_token_id")
    eos = eos[0] if isinstance(eos, list) else eos
    if eos is None:
        eos = tid(tc.get("eos_token"))
    pad = gen.get("pad_token_id", tid(tc.get("pad_token")))
    meta = {
        "tokenizer.ggml.model": ("string", "gpt2"),
        "tokenizer.ggml.pre": ("string", "inkling2"),
        "tokenizer.ggml.tokens": ("array:string", tokens),
        "tokenizer.ggml.token_type": ("array:i32", types),
        "tokenizer.ggml.merges": ("array:string", merges),
    }
    if eos is not None:
        meta["tokenizer.ggml.eos_token_id"] = ("u32", int(eos))
    if pad is not None:
        meta["tokenizer.ggml.padding_token_id"] = ("u32", int(pad))
    tpl = d / "chat_template.jinja"
    if tpl.exists():
        meta["tokenizer.chat_template"] = ("string", tpl.read_text(encoding="utf-8"))
    return meta


# ---- the metadata (tools/ik2/checkpoint_gguf.py's meta) -----------------------------------------------------------
def visit_layer(v, core0, core1, n_pass):
    n_core = core1 - core0
    if v < core1:
        return v
    if v < core1 + (n_pass - 1) * n_core:
        return core0 + (v - core1) % n_core
    return v - (n_pass - 1) * n_core


def meta(w: GGUFWriter, tc: dict, name: str):
    A = ARCH
    lc = tc["loop_config"]
    n_pass, core0, core1 = lc["num_passes"], lc["core_start"], lc["core_end"]
    n_visits = tc["num_hidden_layers"] + (n_pass - 1) * (core1 - core0)
    local = set(tc["local_layer_ids"])
    u, f = "u32", "f32"
    w.add("general.architecture", A, "string")
    w.add("general.name", name, "string")
    w.add("general.alignment", ALIGN, u)
    w.add(f"{A}.block_count", n_visits, u)
    w.add(f"{A}.context_length", int(tc.get("model_max_length", tc.get("max_position_embeddings"))), u)
    w.add(f"{A}.embedding_length", tc["hidden_size"], u)
    w.add(f"{A}.feed_forward_length", tc["intermediate_size"], u)
    w.add(f"{A}.attention.head_count", tc["num_attention_heads"], u)
    w.add(f"{A}.attention.head_count_kv", tc["num_key_value_heads"], u)
    w.add(f"{A}.attention.layer_norm_rms_epsilon", float(tc["rms_norm_eps"]), f)
    w.add(f"{A}.expert_count", tc["n_routed_experts"], u)
    w.add(f"{A}.expert_used_count", tc["num_experts_per_tok"], u)
    w.add(f"{A}.attention.key_length", tc["head_dim"], u)
    w.add(f"{A}.attention.value_length", tc["head_dim"], u)
    w.add(f"{A}.vocab_size", tc["vocab_size"], u)
    w.add(f"{A}.expert_feed_forward_length", tc["intermediate_size"], u)
    w.add(f"{A}.expert_weights_scale", float(tc["route_scale"]), f)
    w.add(f"{A}.final_logit_softcapping", float(tc["final_logit_softcapping"]), f)
    w.add(f"{A}.attention.sliding_window", tc["sliding_window_size"], u)
    w.add(f"{A}.attention.sliding_window_pattern",
          [visit_layer(v, core0, core1, n_pass) in local for v in range(n_visits)], "array:bool")
    w.add(f"{A}.d_rel", tc["d_rel"], u)
    w.add(f"{A}.rel_extent", tc["rel_extent"], u)
    w.add(f"{A}.rel_extent_swa", tc["sliding_window_size"], u)
    w.add(f"{A}.shortconv_kernel", tc["sconv_kernel_size"], u)
    w.add(f"{A}.log_scaling_n_floor", int(tc.get("log_scaling_n_floor") or 0), u)
    w.add(f"{A}.log_scaling_alpha", float(tc.get("log_scaling_alpha", 0.0)), f)
    w.add(f"{A}.unpadded_vocab_size", tc.get("unpadded_vocab_size") or tc["vocab_size"], u)
    w.add(f"{A}.qk_clip_threshold", float(tc["qk_l2_clip_threshold"]), f)
    w.add(f"{A}.rel_clip_threshold", float(tc["rel_l2_clip_threshold"]), f)
    w.add(f"{A}.attn_res.block_size", tc["n_layers_per_attn_res_block"], u)
    w.add(f"{A}.attn_res_normalize_values", bool(tc.get("attn_res_normalize_values", False)), "bool")
    w.add(f"{A}.mlp_gate_softcap", float(tc.get("mlp_gate_softcap", 0.0)), f)
    w.add(f"{A}.mlp_up_softcap", float(tc.get("mlp_up_softcap", 0.0)), f)
    w.add(f"{A}.value_norm", bool(tc.get("use_value_norm_no_gamma", False)), "bool")
    w.add(f"{A}.num_loops", n_pass, u)
    w.add(f"{A}.loop.core_start", core0, u)
    w.add(f"{A}.loop.core_end", core1, u)
    w.add(f"{A}.loop.gate_rank", lc["gate_rank"], u)
    w.add(f"{A}.attention.key_length_swa", tc["head_dim"], u)
    w.add(f"{A}.attention.value_length_swa", tc["head_dim"], u)
    w.add(f"{A}.rope.dimension_count", 0, u)


# ---- the experts' index --------------------------------------------------------------------------------------------
def expert_index(st: SafeTensors, tc: dict) -> list[str]:
    C, F, E, NL = tc["hidden_size"], tc["intermediate_size"], tc["n_routed_experts"], tc["num_hidden_layers"]
    files = {fn: i for i, fn in enumerate(st.files)}
    lines = ["# maya-ik2 EXL3 experts 1",
             f"shape {C} {F} {E} {NL}"]
    lines += [f"file {i} {fn}" for fn, i in files.items()]
    for L in range(NL):
        k2s = {}
        for e in range(E):
            for r, role in enumerate(("gate", "up", "down")):
                p = f"model.llm.layers.{L}.mlp.experts.{e}.{role}_proj"
                k, n, k2, cb = exl3_info(st, p)
                if (k, n) != ((C, F) if role != "down" else (F, C)):
                    raise SystemExit(f"{p}: {k} x {n}, expected {(C, F) if role != 'down' else (F, C)}")
                k2s.setdefault(role, set()).add(k2)
                fn, _, _, s_off, s_nb = st.t[p + ".suh"]
                fn2, _, _, v_off, v_nb = st.t[p + ".svh"]
                fn3, _, _, t_off, t_nb = st.t[p + ".trellis"]
                if not (fn == fn2 == fn3) or s_nb != 2 * k or v_nb != 2 * n or t_nb != (k // 16) * (n // 16) * 16 * k2:
                    raise SystemExit(f"{p}: parts in different files or of unexpected sizes")
                lines.append(f"x {L} {e} {r} {k2} {files[fn]} {s_off} {v_off} {t_off}")
        for role, s in k2s.items():
            if len(s) != 1:
                raise SystemExit(f"layer {L} {role}: experts of several bitrates {sorted(s)} - one a layer's role only")
        if k2s["gate"] != k2s["up"]:
            raise SystemExit(f"layer {L}: gate K {k2s['gate']} != up K {k2s['up']}")
    return lines


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--src", required=True, help="the EXL3 model folder (config.json, model*.safetensors)")
    ap.add_argument("--out", default="", help="the folder to write into (default: --src)")
    ap.add_argument("--name", default="", help="general.name (default: the folder's name)")
    ap.add_argument("--plan", action="store_true", help="list the GGUF's tensors, write nothing")
    a = ap.parse_args()
    src = pathlib.Path(a.src).resolve()
    out = pathlib.Path(a.out).resolve() if a.out else src
    cfg = json.loads((src / "config.json").read_text())
    tc = cfg.get("text_config", cfg)
    if tc.get("loop_config", {}).get("num_passes", 1) <= 1:
        raise SystemExit("not a looped Inkling 2 (Inkling-2-Mini): loop_config.num_passes <= 1")
    C = tc["hidden_size"]
    vocab = tc["vocab_size"]
    st = SafeTensors(src)
    t0 = time.time()

    print("experts' index ...", flush=True)
    idx = expert_index(st, tc)

    o = Out()
    meta(o.kv, tc, a.name or src.name)
    for k, (tn, v) in tokenizer_meta(src, vocab).items():
        o.kv.add(k, v, tn)
    rel = os.path.relpath(src, out)
    o.kv.add("maya.exl3.src", rel, "string")
    o.kv.add("maya.exl3.experts", INDEX_NAME, "string")

    # the plan: every kept tensor, its GGUF dims and its bytes
    names = {}
    for k in st.t:
        if not k.startswith("model.llm.") or SKIP.search(k):
            continue
        n = k[len("model.llm."):]
        base = n.rsplit(".", 1)[0] if re.search(r"\.(trellis|suh|svh|mul1|signs)$", n) else n
        names.setdefault(base, k)
    cb = None
    order = sorted(names)
    for n in order:
        gname, kind = plan_of(n)
        if kind == "embed":
            _, _, sh, _, _ = st.t["model.llm.embed.trellis"]
            rows = sh[0]
            if rows != vocab:
                raise SystemExit(f"embed: {rows} rows, vocab {vocab}")
            if cb is None:
                cb = mul1_codebook()

            def gen_embed(rows=rows):
                for r0 in range(0, rows, 4096):
                    yield q8_0(embed_rows(st, "model.llm.embed", r0, min(rows, r0 + 4096), C, cb))
            o.add(gname, [C, rows], T_Q8_0, rows * C // 32 * 34, gen_embed)
        elif kind == "q8":
            p = "model.llm." + n
            k, nn, k2, _ = exl3_info(st, p)
            rows = vocab if gname == "output.weight" else nn
            if rows > nn:
                raise SystemExit(f"{p}: {nn} rows, {rows} wanted")

            def gen_q8(p=p, rows=rows):
                for blk in exl3_dense(st, p, rows):
                    yield q8_0(blk)
            o.add(gname, [k, rows], T_Q8_0, rows * k // 32 * 34, gen_q8)
        else:
            k = "model.llm." + n
            _, dt, sh, _, _ = st.t[k]
            if kind == "conv":         # [C, 1, taps] -> [C, taps]
                sh2 = [sh[0], sh[2]]
                fn = (lambda k=k, sh2=sh2: [f32_bytes(st.f32(k).reshape(sh2))])
            elif kind == "conv_static":  # [taps, C] by lag -> [C, taps], tap taps-1 the current token
                sh2 = [sh[1], sh[0]]
                fn = (lambda k=k: [f32_bytes(np.flip(st.f32(k), 0).T)])
            elif kind == "f32_t":      # [d_rel, extent] -> [extent, d_rel]
                sh2 = [sh[1], sh[0]]
                fn = (lambda k=k: [f32_bytes(st.f32(k).T)])
            else:
                sh2 = list(sh) if sh else [1]
                fn = (lambda k=k: [f32_bytes(st.f32(k))])
            o.add(gname, list(reversed(sh2)), T_F32, int(np.prod(sh2)) * 4, fn)
    seen = {}
    for t in o.t:
        if t[0] in seen:
            raise SystemExit(f"two tensors map to {t[0]}")
        seen[t[0]] = 1
    if a.plan:
        for name, dims, ty, nb, _ in o.t:
            print(f"{name:40s} {'Q8_0' if ty == T_Q8_0 else 'F32':5s} {dims} {nb}")
        print(f"{len(o.t)} tensors, {sum(t[3] for t in o.t) / 1e9:.2f} GB; {len(idx) - 2} index lines")
        return 0
    out.mkdir(parents=True, exist_ok=True)
    (out / (INDEX_NAME + ".part")).write_text("\n".join(idx) + "\n")
    os.replace(out / (INDEX_NAME + ".part"), out / INDEX_NAME)
    print(f"{out / INDEX_NAME}: {sum(1 for l in idx if l.startswith('x '))} expert parts", flush=True)
    print(f"writing {out / GGUF_NAME}: {len(o.t)} tensors, {sum(t[3] for t in o.t) / 1e9:.2f} GB", flush=True)
    o.write(out / GGUF_NAME)
    print(f"done in {time.time() - t0:.0f} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
