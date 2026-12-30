#!/usr/bin/env python3
"""Write a tiny synthetic NemoChonk GGUF (same tensor names/layout as the AtomicChat GGUF).

Uses the synthetic checkpoint generator's deterministic weights, applies the converter's transforms, and writes
F32 trunk/shared tensors plus packed MXFP4 routed experts. For parity tests with ref_nemochonk.py, the matching
safetensors checkpoint is written as well (--checkpoint OUT_DIR).
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "qwen4"))
import synth as S  # noqa: E402
from q4gguf import GGUFWriter, UINT32, INT32, FLOAT32, BOOL, STRING, ARRAY, UINT64  # noqa: E402

E2M1 = S.E2M1_VALUES


def pattern_blocks(pattern: str):
    blocks = []
    for ch in pattern:
        if ch in "M*":
            blocks.append([ch, None])
        elif ch in "-E":
            blocks[-1][1] = ch
        else:
            raise ValueError(pattern)
    return blocks


def sublayer_to_block(pattern: str):
    out, b = [], -1
    for ch in pattern:
        if ch in "M*":
            b += 1
        out.append(b)
    return out


def reorder_updates(w, heads, hh):
    w = np.asarray(w)
    rows, cols = w.shape
    return w.reshape(heads, hh, rows // (heads * hh), cols).transpose(1, 0, 2, 3).reshape(rows, cols)


def bf16_to_f32(raw: bytes, shape) -> np.ndarray:
    u = np.frombuffer(raw, dtype="<u2").astype(np.uint32) << 16
    return u.view("<f4").reshape(shape)


def f32_of(tensors, name):
    dtype, shape, raw = tensors[name]
    if dtype == "BF16":
        return bf16_to_f32(raw, shape)
    if dtype == "F32":
        return np.frombuffer(raw, dtype="<f4").reshape(shape).copy()
    raise ValueError(dtype)


def u8_of(tensors, name):
    dtype, shape, raw = tensors[name]
    assert dtype == "U8", (name, dtype)
    return np.frombuffer(raw, dtype=np.uint8).reshape(shape).copy()


def mxfp4_gguf_bytes(tensors, raw_name, scale_name) -> tuple[np.ndarray, tuple]:
    raw = u8_of(tensors, raw_name)
    scale = u8_of(tensors, scale_name)
    rows, half_k = raw.shape
    k = half_k * 2
    nb = k // 32
    assert scale.shape == (rows, nb), (raw_name, raw.shape, scale.shape)
    # Safetensors packs consecutive pairs (even low, odd high). GGUF MXFP4 blocks store each of the 16 byte pairs
    # as (element j low, element j+16 high) within the 32-element block.
    codes = np.empty((rows, k), dtype=np.uint8)
    codes[:, 0::2] = raw & 0x0F
    codes[:, 1::2] = (raw >> 4) & 0x0F
    blocks = codes.reshape(rows, nb, 32)
    out = np.empty((rows, nb, 17), dtype=np.uint8)
    out[:, :, 0] = scale
    out[:, :, 1:] = (blocks[:, :, :16] & 0x0F) | ((blocks[:, :, 16:] & 0x0F) << 4)
    return out.reshape(-1), (rows, k)


def write_tiny_gguf(out_path: pathlib.Path, seed: int = 0, pattern: str = "M-M*E*E*EME",
                    write_checkpoint: pathlib.Path | None = None,
                    mtp: bool = False,
                    mtp_sidecar: pathlib.Path | None = None,
                    mtp_include_globals: bool = False,
                    mtp_perturb_embd: bool = False,
                    *, kvarn: bool = False,
                    mtp_native: bool = False,
                    mtp_pattern_key: str = "nemochonk.params.hybrid_layer_pattern",
                    mtp_omit_tensor: str | None = None,
                    mtp_global_embd_name: str | None = None) -> dict:
    sharing = ",".join("full" if c == "*" else "off" for c in pattern)
    params = S.make_params(
        pattern=pattern, sharing=sharing,
        dim=16, hidden_dim=32, head_dim=256 if kvarn else 128,
        n_heads=16 if kvarn else 2, n_kv_heads=1, vocab_size=32,
        gdp_heads=2, gdp_qk_dim=128, gdp_v_dim=64, gdp_householders=3, gdp_conv=4,
        index_topk=2048 if kvarn else 3, index_heads=4 if kvarn else 2, index_dim=128 if kvarn else 4,
        moe_experts=8, moe_topk=3, moe_intermediate=64, moe_latent=32, moe_shared=1,
        routed_scale=3.16, router_bias_space="score", num_residuals=3, max_forget=0.1,
        mtp=mtp,
    )
    if kvarn:
        # Allow selected reads past the longest tail and ring wrap without a 1M-row cache.
        params["max_position_embeddings"] = 8192
    if write_checkpoint is not None:
        S.write_checkpoint(write_checkpoint, params, seed=seed)
    tensors = S.make_weights(params, seed=seed)
    H = params["dim"]
    V = params["vocab_size"]
    streams = params["residual"]["wide_residual"]["num_residuals"]
    max_forget = params["residual"]["wide_residual"]["retention"]["max_forget"]
    gdp = params["gdp"]
    hk, hv, dk, dv, hh, ck = (int(gdp["n_qk_heads"]), int(gdp["n_v_heads"]), int(gdp["qk_head_dim"]),
                              int(gdp["v_head_dim"]), int(gdp["num_householder"]), int(gdp["conv_kernel_size"]))
    moe = params["moe"]
    E = int(moe["num_experts"])
    dsa = params["dsa"]
    blocks = pattern_blocks(pattern)
    sub_blocks = sublayer_to_block(pattern)

    def key(block: int, rest: str):
        for sub, b in enumerate(sub_blocks):
            if b == block and f"layers.{sub}.{rest}" in tensors:
                return f"layers.{sub}.{rest}"
        raise KeyError((block, rest))

    inline_mtp = bool(mtp and mtp_sidecar is None)
    n_trunk = len(blocks)

    def add_header(wr: GGUFWriter, include_mtp: bool):
        wr.add_string("general.architecture", "nemochonk")
        wr.add_string("general.name", "NemoChonk tiny synthetic")
        wr.add_uint32("general.file_type", 38)
        wr.add_uint32("general.quantization_version", 2)
        wr.add_uint32("nemochonk.block_count", n_trunk + (1 if include_mtp else 0))
        if include_mtp:
            wr.add_uint32("nemochonk.nextn_predict_layers", 1)
        wr.add_uint32("nemochonk.context_length", int(params["max_position_embeddings"]))
        wr.add_uint32("nemochonk.embedding_length", H)
        ff_lens = [int(params["hidden_dim"]) if b[1] == "-" else 0 for b in blocks]
        kv_heads = [0 if b[0] == "M" else int(params["n_kv_heads"]) for b in blocks]
        exp_lens = [int(moe["expert_hidden_dim"]) if b[1] == "E" else 0 for b in blocks]
        if include_mtp:
            ff_lens.append(0 if params["mtp"]["is_moe"] else int(params["hidden_dim"]))
            kv_heads.append(int(params["n_kv_heads"]))
            exp_lens.append(int(moe["expert_hidden_dim"]) if params["mtp"]["is_moe"] else 0)
        wr.add_array("nemochonk.feed_forward_length", ff_lens, INT32)
        wr.add_uint32("nemochonk.attention.head_count", int(params["n_heads"]))
        wr.add_array("nemochonk.attention.head_count_kv", kv_heads, INT32)
        wr.add_float32("nemochonk.rope.freq_base", float(params["rope_theta"]))
        wr.add_float32("nemochonk.attention.layer_norm_rms_epsilon", float(params["norm_eps"]))
        wr.add_uint32("nemochonk.attention.key_length", int(params["head_dim"]))
        wr.add_uint32("nemochonk.attention.value_length", int(params["head_dim"]))
        wr.add_uint32("nemochonk.expert_count", E)
        wr.add_uint32("nemochonk.expert_used_count", int(moe["num_experts_per_tok"]))
        wr.add_uint32("nemochonk.expert_shared_count", int(moe["num_shared_experts"]))
        wr.add_array("nemochonk.expert_feed_forward_length", exp_lens, INT32)
        wr.add_float32("nemochonk.expert_weights_scale", float(moe["routed_scale"]))
        wr.add_bool("nemochonk.expert_weights_norm", True)
        wr.add_uint32("nemochonk.expert_gating_func", 2)
        wr.add_uint32("nemochonk.moe_latent_size", int(moe["expert_latent_dim"]))
        wr.add_uint32("nemochonk.attention.indexer.head_count", int(dsa["n_heads"]))
        wr.add_uint32("nemochonk.attention.indexer.key_length", int(dsa["head_dim"]))
        wr.add_uint32("nemochonk.attention.indexer.top_k", int(dsa["topk"]))
        wr.add_float32("nemochonk.attention.layer_norm_epsilon", float(dsa["norm_eps"]))
        wr.add_uint32("nemochonk.ssm.conv_kernel", ck)
        wr.add_uint32("nemochonk.ssm.group_count", hk)
        wr.add_uint32("nemochonk.ssm.state_size", dk)
        wr.add_uint32("nemochonk.ssm.time_step_rank", hv)
        wr.add_uint32("nemochonk.ssm.inner_size", hv * dv)
        wr.add_string("nemochonk.router_bias_space", moe["router_bias_space"])
        wr.add_uint32("nemochonk.hyper_connection.count", streams)
        toks = ["<unk>", "<s>", "</s>"] + [f"<t{i}>" for i in range(3, V)]
        wr.add_string("tokenizer.ggml.model", "gpt2")
        wr.add_string("tokenizer.ggml.pre", "tekken-num3")
        wr.add_array("tokenizer.ggml.tokens", toks, STRING)
        wr.add_array("tokenizer.ggml.merges", [], STRING)
        wr.add_array("tokenizer.ggml.token_type", [3, 3, 3] + [1] * (V - 3), INT32)
        wr.add_uint32("tokenizer.ggml.bos_token_id", 1)
        wr.add_uint32("tokenizer.ggml.eos_token_id", 2)
        wr.add_uint32("tokenizer.ggml.unknown_token_id", 0)
        wr.add_uint32("tokenizer.ggml.padding_token_id", 11 if V > 11 else 0)
        wr.add_bool("tokenizer.ggml.add_bos_token", True)
        wr.add_bool("tokenizer.ggml.add_eos_token", False)
        wr.add_string("tokenizer.chat_template", "{{ messages }}")
        wr.add_uint32("nemochonk.vocab_size", V)

    def add_native_header(wr: GGUFWriter, pat_key: str):
        wr.add_string("general.architecture", "nemochonk")
        wr.add_string("general.name", "NemoChonk tiny synthetic native mtp")
        wr.add_uint32("general.file_type", 38)
        wr.add_uint32("general.quantization_version", 2)
        wr.add_uint32("nemochonk.vocab_size", V)
        wr.add_uint32("nemochonk.context_length", int(params["max_position_embeddings"]))
        wr.add_uint32("nemochonk.embedding_length", H)
        wr.add_float32("nemochonk.attention.layer_norm_rms_epsilon", float(params["norm_eps"]))
        wr.add_uint32("nemochonk.attention.head_count", int(params["n_heads"]))
        wr.add_uint32("nemochonk.attention.head_count_kv", int(params["n_kv_heads"]))
        wr.add_uint32("nemochonk.attention.key_length", int(params["head_dim"]))
        wr.add_uint32("nemochonk.attention.value_length", int(params["head_dim"]))
        wr.add_uint32("nemochonk.feed_forward_length", int(params["hidden_dim"]))
        wr.add_uint32("nemochonk.expert_count", E)
        wr.add_uint32("nemochonk.expert_used_count", int(moe["num_experts_per_tok"]))
        wr.add_uint32("nemochonk.expert_shared_count", int(moe["num_shared_experts"]))
        wr.add_uint32("nemochonk.expert_feed_forward_length", int(moe["expert_hidden_dim"]))
        wr.add_float32("nemochonk.expert_weights_scale", float(moe["routed_scale"]))
        wr.add_string(pat_key, pattern)
        wr.add_bool("nemochonk.params.mtp.is_moe", bool(params["mtp"]["is_moe"]))
        wr.add_float32("nemochonk.params.dsa.norm_eps", float(dsa["norm_eps"]))
        wr.add_uint32("nemochonk.params.dsa.n_heads", int(dsa["n_heads"]))
        wr.add_uint32("nemochonk.params.dsa.head_dim", int(dsa["head_dim"]))
        wr.add_uint32("nemochonk.params.dsa.topk", int(dsa["topk"]))
        wr.add_uint32("nemochonk.params.moe.expert_latent_dim", int(moe["expert_latent_dim"]))
        wr.add_string("nemochonk.params.moe.router_bias_space", moe["router_bias_space"])
        wr.add_string("nemochonk.params.moe.renorm_strategy", "NORMALIZED_SIGMOID")
        wr.add_uint32("nemochonk.params.gdp.conv_kernel_size", ck)
        wr.add_uint32("nemochonk.params.gdp.n_qk_heads", hk)
        wr.add_uint32("nemochonk.params.gdp.qk_head_dim", dk)
        wr.add_uint32("nemochonk.params.gdp.n_v_heads", hv)
        wr.add_uint32("nemochonk.params.gdp.v_head_dim", dv)
        wr.add_uint32("nemochonk.params.residual.wide_residual.num_residuals", streams)
        toks = ["<unk>", "<s>", "</s>"] + [f"<t{i}>" for i in range(3, V)]
        wr.add_string("tokenizer.ggml.model", "gpt2")
        wr.add_string("tokenizer.ggml.pre", "tekken-num3")
        wr.add_array("tokenizer.ggml.tokens", toks, STRING)
        wr.add_array("tokenizer.ggml.merges", [], STRING)
        wr.add_array("tokenizer.ggml.token_type", [3, 3, 3] + [1] * (V - 3), INT32)
        wr.add_uint32("tokenizer.ggml.bos_token_id", 1)
        wr.add_uint32("tokenizer.ggml.eos_token_id", 2)
        wr.add_uint32("tokenizer.ggml.unknown_token_id", 0)
        wr.add_uint32("tokenizer.ggml.padding_token_id", 11 if V > 11 else 0)
        wr.add_bool("tokenizer.ggml.add_bos_token", True)
        wr.add_bool("tokenizer.ggml.add_eos_token", False)
        wr.add_string("tokenizer.chat_template", "{{ messages }}")

    def add_native_mtp_tensors(wr: GGUFWriter, omit: str | None = None):
        mp = "mtp_layers.0."
        def af32(name, arr):
            if omit and name == omit:
                return
            wr.add_tensor(name, np.ascontiguousarray(arr, dtype=np.float32))
        af32("mtp_norm_e.weight", f32_of(tensors, "mtp_norm_e.weight"))
        af32("mtp_norm_h.weight", f32_of(tensors, "mtp_norm_h.weight"))
        af32("mtp_linear.weight", f32_of(tensors, "mtp_linear.weight"))
        af32("mtp_norm.weight", f32_of(tensors, "mtp_norm.weight"))
        af32(mp + "attention_norm.weight", f32_of(tensors, mp + "attention_norm.weight"))
        af32(mp + "attention.wq.weight", f32_of(tensors, mp + "attention.wq.weight"))
        af32(mp + "attention.wk.weight", f32_of(tensors, mp + "attention.wk.weight"))
        af32(mp + "attention.wv.weight", f32_of(tensors, mp + "attention.wv.weight"))
        af32(mp + "attention.wo.weight", f32_of(tensors, mp + "attention.wo.weight"))
        af32(mp + "attention.indexer.q_input_norm.weight", f32_of(tensors, mp + "attention.indexer.q_input_norm.weight"))
        af32(mp + "attention.indexer.q_input_norm.bias", f32_of(tensors, mp + "attention.indexer.q_input_norm.bias"))
        af32(mp + "attention.indexer.k_norm.weight", f32_of(tensors, mp + "attention.indexer.k_norm.weight"))
        af32(mp + "attention.indexer.k_norm.bias", f32_of(tensors, mp + "attention.indexer.k_norm.bias"))
        af32(mp + "attention.indexer.wq_b.weight", f32_of(tensors, mp + "attention.indexer.wq_b.weight"))
        af32(mp + "attention.indexer.wk.weight", f32_of(tensors, mp + "attention.indexer.wk.weight"))
        af32(mp + "attention.indexer.weights_proj.weight", f32_of(tensors, mp + "attention.indexer.weights_proj.weight"))
        af32(mp + "ffn_norm.weight", f32_of(tensors, mp + "ffn_norm.weight"))
        af32(mp + "shortcut_moe_pre_norm.weight", f32_of(tensors, mp + "shortcut_moe_pre_norm.weight"))
        af32(mp + "gate.weight", f32_of(tensors, mp + "gate.weight"))
        af32(mp + "router_biases", f32_of(tensors, mp + "router_biases"))
        af32(mp + "routed_expert_down_proj.weight", f32_of(tensors, mp + "routed_expert_down_proj.weight"))
        af32(mp + "routed_expert_up_proj.weight", f32_of(tensors, mp + "routed_expert_up_proj.weight"))
        af32(mp + "routed_expert_norm.weight", f32_of(tensors, mp + "routed_expert_norm.weight"))
        af32(mp + "shared_experts.w1.weight", f32_of(tensors, mp + "shared_experts.w1.weight"))
        af32(mp + "shared_experts.w2.weight", f32_of(tensors, mp + "shared_experts.w2.weight"))
        latent = int(moe["expert_latent_dim"])
        ffe = int(moe["expert_hidden_dim"])
        up, dn = [], []
        for e in range(E):
            upb, _ = mxfp4_gguf_bytes(tensors, mp + f"experts.{e}.w1.weight", mp + f"experts.{e}.w1.weight_scale")
            dnb, _ = mxfp4_gguf_bytes(tensors, mp + f"experts.{e}.w2.weight", mp + f"experts.{e}.w2.weight_scale")
            up.append(upb.reshape(-1))
            dn.append(dnb.reshape(-1))
        if omit != mp + "experts.w1.weight":
            wr.add_tensor(mp + "experts.w1.weight", np.concatenate(up, axis=0), ggml_type="MXFP4", ne=(latent, ffe, E))
        if omit != mp + "experts.w2.weight":
            wr.add_tensor(mp + "experts.w2.weight", np.concatenate(dn, axis=0), ggml_type="MXFP4", ne=(ffe, latent, E))

    def add_mtp_tensors(wr: GGUFWriter, blk_idx: int):
        p = f"blk.{blk_idx}."
        mp = "mtp_layers.0."
        def af32(name, arr):
            wr.add_tensor(name, np.ascontiguousarray(arr, dtype=np.float32))
        af32(p + "nextn.enorm.weight", f32_of(tensors, "mtp_norm_e.weight"))
        af32(p + "nextn.hnorm.weight", f32_of(tensors, "mtp_norm_h.weight"))
        af32(p + "nextn.eh_proj.weight", f32_of(tensors, "mtp_linear.weight"))
        af32(p + "nextn.shared_head_norm.weight", f32_of(tensors, "mtp_norm.weight"))
        af32(p + "attn_norm.weight", f32_of(tensors, mp + "attention_norm.weight"))
        af32(p + "attn_q.weight", f32_of(tensors, mp + "attention.wq.weight"))
        af32(p + "attn_k.weight", f32_of(tensors, mp + "attention.wk.weight"))
        af32(p + "attn_v.weight", f32_of(tensors, mp + "attention.wv.weight"))
        af32(p + "attn_output.weight", f32_of(tensors, mp + "attention.wo.weight"))
        af32(p + "indexer.q_norm.weight", f32_of(tensors, mp + "attention.indexer.q_input_norm.weight"))
        af32(p + "indexer.q_norm.bias", f32_of(tensors, mp + "attention.indexer.q_input_norm.bias"))
        af32(p + "indexer.k_norm.weight", f32_of(tensors, mp + "attention.indexer.k_norm.weight"))
        af32(p + "indexer.k_norm.bias", f32_of(tensors, mp + "attention.indexer.k_norm.bias"))
        af32(p + "indexer.attn_q_b.weight", f32_of(tensors, mp + "attention.indexer.wq_b.weight"))
        af32(p + "indexer.attn_k.weight", f32_of(tensors, mp + "attention.indexer.wk.weight"))
        af32(p + "indexer.proj.weight", f32_of(tensors, mp + "attention.indexer.weights_proj.weight"))
        af32(p + "ffn_norm.weight", f32_of(tensors, mp + "ffn_norm.weight"))
        af32(p + "ffn_pre_exp_norm.weight", f32_of(tensors, mp + "shortcut_moe_pre_norm.weight"))
        af32(p + "ffn_gate_inp.weight", f32_of(tensors, mp + "gate.weight"))
        af32(p + "exp_probs_b.bias", f32_of(tensors, mp + "router_biases"))
        af32(p + "ffn_latent_down.weight", f32_of(tensors, mp + "routed_expert_down_proj.weight"))
        af32(p + "ffn_latent_up.weight", f32_of(tensors, mp + "routed_expert_up_proj.weight"))
        af32(p + "ffn_routed_norm.weight", f32_of(tensors, mp + "routed_expert_norm.weight"))
        af32(p + "ffn_up_shexp.weight", f32_of(tensors, mp + "shared_experts.w1.weight"))
        af32(p + "ffn_down_shexp.weight", f32_of(tensors, mp + "shared_experts.w2.weight"))
        latent = int(moe["expert_latent_dim"])
        ffe = int(moe["expert_hidden_dim"])
        up, dn = [], []
        for e in range(E):
            upb, _ = mxfp4_gguf_bytes(tensors, mp + f"experts.{e}.w1.weight", mp + f"experts.{e}.w1.weight_scale")
            dnb, _ = mxfp4_gguf_bytes(tensors, mp + f"experts.{e}.w2.weight", mp + f"experts.{e}.w2.weight_scale")
            up.append(upb.reshape(-1))
            dn.append(dnb.reshape(-1))
        wr.add_tensor(p + "ffn_up_exps.weight", np.concatenate(up, axis=0), ggml_type="MXFP4", ne=(latent, ffe, E))
        wr.add_tensor(p + "ffn_down_exps.weight", np.concatenate(dn, axis=0), ggml_type="MXFP4", ne=(ffe, latent, E))

    w = GGUFWriter()
    add_header(w, inline_mtp)

    def add_f32(name, arr):
        w.add_tensor(name, np.ascontiguousarray(arr, dtype=np.float32))

    # top-level
    add_f32("token_embd.weight", f32_of(tensors, "tok_embeddings.weight"))
    add_f32("output.weight", f32_of(tensors, "output.weight"))
    add_f32("output_norm.weight", f32_of(tensors, "norm.weight"))
    read = f32_of(tensors, "wide_residual_readout.read_logit")
    add_f32("hc_head_read.weight", 1.0 / (1.0 + np.exp(-read)))

    for bi, (mix, ffn) in enumerate(blocks):
        p = f"blk.{bi}."
        add_f32(p + "attn_norm.weight", f32_of(tensors, key(bi, "attention_norm.weight")))
        add_f32(p + "hc_attn_read.weight", 1.0 / (1.0 + np.exp(-f32_of(tensors, key(bi, "attention_connection.reader.read_logit")))))
        add_f32(p + "hc_attn_write.weight", 2.0 / (1.0 + np.exp(-f32_of(tensors, key(bi, "attention_connection.writer.write_logit")))))
        ret = f32_of(tensors, key(bi, "attention_connection.writer.discount.retention_logit"))
        retf = 1.0 - max_forget / (1.0 + np.exp(ret))   # sigmoid(-ret)
        add_f32(p + "hc_attn_mix.weight", np.diag(retf).astype(np.float32))
        if mix == "M":
            add_f32(p + "attn_q.weight", f32_of(tensors, key(bi, "attention.wq.weight")))
            add_f32(p + "attn_k.weight", reorder_updates(f32_of(tensors, key(bi, "attention.wk.weight")), hk, hh).astype(np.float32))
            add_f32(p + "attn_v.weight", reorder_updates(f32_of(tensors, key(bi, "attention.wv.weight")), hv, hh).astype(np.float32))
            add_f32(p + "attn_gate.weight", f32_of(tensors, key(bi, "attention.wo_gate.weight")))
            add_f32(p + "attn_output.weight", f32_of(tensors, key(bi, "attention.wo.weight")))
            qc = f32_of(tensors, key(bi, "attention.q_conv1d.weight"))
            kc = reorder_updates(f32_of(tensors, key(bi, "attention.k_conv1d.weight")), hk, hh)
            vc = reorder_updates(f32_of(tensors, key(bi, "attention.v_conv1d.weight")), hv, hh)
            add_f32(p + "ssm_conv1d.weight", np.concatenate([qc, kc, vc], axis=0))
            add_f32(p + "ssm_alpha.weight", f32_of(tensors, key(bi, "attention.w_decay.weight")))
            add_f32(p + "ssm_beta.weight", reorder_updates(f32_of(tensors, key(bi, "attention.w_beta.weight")), hv, hh).astype(np.float32))
            a = f32_of(tensors, key(bi, "attention.decay.A_log"))
            add_f32(p + "ssm_a.weight", -np.exp(a.astype(np.float64)).astype(np.float32))
            add_f32(p + "ssm_dt.bias", f32_of(tensors, key(bi, "attention.decay.dt_bias")))
            add_f32(p + "ssm_norm.weight", f32_of(tensors, key(bi, "attention.o_norm.weight")))
        else:
            add_f32(p + "attn_q.weight", f32_of(tensors, key(bi, "attention.wq.weight")))
            add_f32(p + "attn_k.weight", f32_of(tensors, key(bi, "attention.wk.weight")))
            add_f32(p + "attn_v.weight", f32_of(tensors, key(bi, "attention.wv.weight")))
            add_f32(p + "attn_output.weight", f32_of(tensors, key(bi, "attention.wo.weight")))
            add_f32(p + "indexer.q_norm.weight", f32_of(tensors, key(bi, "attention.indexer.q_input_norm.weight")))
            add_f32(p + "indexer.q_norm.bias", f32_of(tensors, key(bi, "attention.indexer.q_input_norm.bias")))
            add_f32(p + "indexer.k_norm.weight", f32_of(tensors, key(bi, "attention.indexer.k_norm.weight")))
            add_f32(p + "indexer.k_norm.bias", f32_of(tensors, key(bi, "attention.indexer.k_norm.bias")))
            add_f32(p + "indexer.attn_q_b.weight", f32_of(tensors, key(bi, "attention.indexer.wq_b.weight")))
            add_f32(p + "indexer.attn_k.weight", f32_of(tensors, key(bi, "attention.indexer.wk.weight")))
            add_f32(p + "indexer.proj.weight", f32_of(tensors, key(bi, "attention.indexer.weights_proj.weight")))
        if ffn is not None:
            add_f32(p + "ffn_norm.weight", f32_of(tensors, key(bi, "ffn_norm.weight")))
            add_f32(p + "hc_ffn_read.weight", 1.0 / (1.0 + np.exp(-f32_of(tensors, key(bi, "ffn_connection.reader.read_logit")))))
            add_f32(p + "hc_ffn_write.weight", 2.0 / (1.0 + np.exp(-f32_of(tensors, key(bi, "ffn_connection.writer.write_logit")))))
            fret = f32_of(tensors, key(bi, "ffn_connection.writer.discount.retention_logit"))
            fretf = 1.0 - max_forget / (1.0 + np.exp(fret))
            add_f32(p + "hc_ffn_mix.weight", np.diag(fretf).astype(np.float32))
            if ffn == "-":
                add_f32(p + "ffn_up.weight", f32_of(tensors, key(bi, "ffn.ffn.w1.weight")))
                add_f32(p + "ffn_down.weight", f32_of(tensors, key(bi, "ffn.ffn.w2.weight")))
            else:
                # MoE keys live under the mixer sublayer (where the weights were generated)
                sub = next(s for s, b in enumerate(sub_blocks) if b == bi and f"layers.{s}.gate.weight" in tensors)
                lprefix = f"layers.{sub}."
                add_f32(p + "hc_moe_read.weight", 1.0 / (1.0 + np.exp(-f32_of(tensors, key(bi, "shortcut_moe_reader.read_logit")))))
                add_f32(p + "ffn_pre_exp_norm.weight", f32_of(tensors, key(bi, "shortcut_moe_pre_norm.weight")))
                add_f32(p + "ffn_gate_inp.weight", f32_of(tensors, lprefix + "gate.weight"))
                add_f32(p + "exp_probs_b.bias", f32_of(tensors, lprefix + "router_biases"))
                add_f32(p + "ffn_latent_down.weight", f32_of(tensors, lprefix + "routed_expert_down_proj.weight"))
                add_f32(p + "ffn_latent_up.weight", f32_of(tensors, lprefix + "routed_expert_up_proj.weight"))
                add_f32(p + "ffn_routed_norm.weight", f32_of(tensors, lprefix + "routed_expert_norm.weight"))
                add_f32(p + "ffn_up_shexp.weight", f32_of(tensors, lprefix + "shared_experts.w1.weight"))
                add_f32(p + "ffn_down_shexp.weight", f32_of(tensors, lprefix + "shared_experts.w2.weight"))
                latent = int(moe["expert_latent_dim"])
                ffe = int(moe["expert_hidden_dim"])
                up = []
                dn = []
                for e in range(E):
                    upb, shp = mxfp4_gguf_bytes(tensors, lprefix + f"experts.{e}.w1.weight",
                                                lprefix + f"experts.{e}.w1.weight_scale")
                    dnb, shp2 = mxfp4_gguf_bytes(tensors, lprefix + f"experts.{e}.w2.weight",
                                                 lprefix + f"experts.{e}.w2.weight_scale")
                    up.append(upb.reshape(-1))
                    dn.append(dnb.reshape(-1))
                up_array = np.stack([u.reshape(-1) for u in up])   # [E, F * L/32 * 17]
                # raw order: expert-major, row-major [n_out][n_in] blocks; ne = [L, F, E]
                up_arr = np.concatenate(up, axis=0)
                dn_arr = np.concatenate(dn, axis=0)
                # each expert's bytes are [F rows][L/32 blocks*17]; concat -> [E][F][...], same as flat C order
                w.add_tensor(p + "ffn_up_exps.weight", up_arr, ggml_type="MXFP4", ne=(latent, ffe, E))
                w.add_tensor(p + "ffn_down_exps.weight", dn_arr, ggml_type="MXFP4", ne=(ffe, latent, E))

    if inline_mtp:
        add_mtp_tensors(w, n_trunk)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    w.write(out_path)
    if mtp and mtp_sidecar is not None:
        mw = GGUFWriter()
        if mtp_native:
            add_native_header(mw, mtp_pattern_key)
        else:
            add_header(mw, True)
        if mtp_include_globals:
            te = np.ascontiguousarray(f32_of(tensors, "tok_embeddings.weight"), dtype=np.float32).copy()
            if mtp_perturb_embd:
                te[0, 0] += 0.25
            embd_name = mtp_global_embd_name or ("tok_embeddings.weight" if mtp_native else "token_embd.weight")
            mw.add_tensor(embd_name, te)
            mw.add_tensor("output.weight", np.ascontiguousarray(f32_of(tensors, "output.weight"), dtype=np.float32))
        if mtp_native:
            add_native_mtp_tensors(mw, omit=mtp_omit_tensor)
        else:
            add_mtp_tensors(mw, n_trunk)
        mtp_sidecar.parent.mkdir(parents=True, exist_ok=True)
        mw.write(mtp_sidecar)
    params_path = out_path.with_suffix(".params.json")
    params_path.write_text(json.dumps(params, indent=2))
    return params


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out", help="output GGUF path")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--pattern", default="M-M*E*E*EME")
    ap.add_argument("--kvarn", action="store_true", help="use 16x256 MQA and a 4x128 top-2048 indexer")
    ap.add_argument("--checkpoint", default=None, help="also write the matching safetensors checkpoint dir")
    ap.add_argument("--mtp", action="store_true", help="include inline MTP block")
    ap.add_argument("--mtp-sidecar", default=None, help="write MTP block to separate mtp-*.gguf")
    ap.add_argument("--mtp-native", action="store_true", help="write Mistral-native metadata and tensor names in sidecar")
    ap.add_argument("--mtp-pattern-key", default="nemochonk.params.hybrid_layer_pattern",
                    help="metadata key for hybrid layer pattern in native sidecar")
    ap.add_argument("--mtp-include-globals", action="store_true", help="include embedding/output tensors in sidecar")
    ap.add_argument("--mtp-perturb-embd", action="store_true", help="perturb sidecar embedding bytes")
    ap.add_argument("--mtp-omit-tensor", default=None, help="omit named tensor from native sidecar")
    ap.add_argument("--mtp-global-embd-name", default=None, help="override embedding tensor name in sidecar")
    a = ap.parse_args()
    p = write_tiny_gguf(pathlib.Path(a.out), a.seed, a.pattern,
                        pathlib.Path(a.checkpoint) if a.checkpoint else None,
                        mtp=a.mtp or bool(a.mtp_sidecar),
                        mtp_sidecar=pathlib.Path(a.mtp_sidecar) if a.mtp_sidecar else None,
                        mtp_include_globals=a.mtp_include_globals,
                        mtp_perturb_embd=a.mtp_perturb_embd,
                        kvarn=a.kvarn,
                        mtp_native=a.mtp_native,
                        mtp_pattern_key=a.mtp_pattern_key,
                        mtp_omit_tensor=a.mtp_omit_tensor,
                        mtp_global_embd_name=a.mtp_global_embd_name)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
