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
                    gdp_decay_lower_bound: float | None = None,
                    mtp_shortcut: bool = True,
                    *, kvarn: bool = False) -> dict:
    """gdp_decay_lower_bound: params.gdp.decay.lower_bound (written as nemochonk.ssm.decay_min; None: no bound, as
    Nano). mtp_shortcut: params.mtp.shortcut_moe (False: an MTP MoE without shortcut_moe_pre_norm, as Flash)."""
    sharing = ",".join("full" if c == "*" else "off" for c in pattern)
    params = S.make_params(
        pattern=pattern, sharing=sharing,
        dim=16, hidden_dim=32, head_dim=256 if kvarn else 128,
        n_heads=16 if kvarn else 2, n_kv_heads=1, vocab_size=32,
        gdp_heads=2, gdp_qk_dim=128, gdp_v_dim=64, gdp_householders=3, gdp_conv=4,
        index_topk=2048 if kvarn else 3, index_heads=4 if kvarn else 2, index_dim=128 if kvarn else 4,
        moe_experts=8, moe_topk=3, moe_intermediate=64, moe_latent=32, moe_shared=1,
        routed_scale=3.16, router_bias_space="score", num_residuals=3, max_forget=0.1,
        mtp=mtp, gdp_decay_lower_bound=gdp_decay_lower_bound, mtp_shortcut=mtp_shortcut,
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
        if gdp_decay_lower_bound is not None:
            wr.add_float32("nemochonk.ssm.decay_min", float(gdp_decay_lower_bound))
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
        if mtp_shortcut:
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
        add_header(mw, True)
        if mtp_include_globals:
            te = np.ascontiguousarray(f32_of(tensors, "tok_embeddings.weight"), dtype=np.float32).copy()
            if mtp_perturb_embd:
                te[0, 0] += 0.25
            mw.add_tensor("token_embd.weight", te)
            mw.add_tensor("output.weight", np.ascontiguousarray(f32_of(tensors, "output.weight"), dtype=np.float32))
        add_mtp_tensors(mw, n_trunk)
        mtp_sidecar.parent.mkdir(parents=True, exist_ok=True)
        mw.write(mtp_sidecar)
    params_path = out_path.with_suffix(".params.json")
    params_path.write_text(json.dumps(params, indent=2))
    return params


def _flatten_params(wr: GGUFWriter, prefix: str, obj: dict) -> None:
    """params.json members as the Maya GGUFs carry them: nemochonk.params.<path>, nulls as the string "null",
    lists of scalars joined by ","."""
    for k, v in obj.items():
        key = prefix + k
        if isinstance(v, dict):
            _flatten_params(wr, key + ".", v)
        elif v is None:
            wr.add_string(key, "null")
        elif isinstance(v, bool):
            wr.add_bool(key, v)
        elif isinstance(v, int):
            (wr.add_uint32 if v >= 0 else wr.add_int32)(key, v)
        elif isinstance(v, float):
            wr.add_float32(key, v)
        elif isinstance(v, str):
            wr.add_string(key, v)
        elif isinstance(v, list):
            wr.add_string(key, ",".join(str(x).lower() if isinstance(x, bool) else str(x) for x in v))


def write_tiny_mistral_gguf(out_path: pathlib.Path, seed: int = 0, pattern: str = "M-M*E*E*EME",
                            write_checkpoint: pathlib.Path | None = None, mtp: bool = False,
                            gdp_decay_lower_bound: float | None = None, mtp_shortcut: bool = True) -> dict:
    """The same tiny model in the "mistral layout" (the consolidated checkpoint names, as the Maya GGUFs): every
    checkpoint tensor under its own name (BF16 as F32), the routed experts of a layer stacked into
    <prefix>.experts.w1/w2.weight (MXFP4), params.json flattened into nemochonk.params.*. The GDP decay bound and the
    MTP shortcut are params.gdp.decay.lower_bound and params.mtp.shortcut_moe, as in the released checkpoints."""
    sharing = ",".join("full" if c == "*" else "off" for c in pattern)
    params = S.make_params(
        pattern=pattern, sharing=sharing,
        dim=16, hidden_dim=32, head_dim=128, n_heads=2, n_kv_heads=1, vocab_size=32,
        gdp_heads=2, gdp_qk_dim=128, gdp_v_dim=64, gdp_householders=3, gdp_conv=4,
        index_topk=3, index_heads=2, index_dim=4,
        moe_experts=8, moe_topk=3, moe_intermediate=64, moe_latent=32, moe_shared=1,
        routed_scale=3.16, router_bias_space="score", num_residuals=3, max_forget=0.1,
        mtp=mtp, gdp_decay_lower_bound=gdp_decay_lower_bound, mtp_shortcut=mtp_shortcut,
    )
    if write_checkpoint is not None:
        S.write_checkpoint(write_checkpoint, params, seed=seed)
    tensors = S.make_weights(params, seed=seed)
    moe = params["moe"]
    E = int(moe["num_experts"])
    w = GGUFWriter()
    w.add_string("general.architecture", "nemochonk")
    w.add_string("general.name", "NemoChonk tiny synthetic (mistral layout)")
    w.add_uint32("nemochonk.vocab_size", int(params["vocab_size"]))
    w.add_uint32("nemochonk.context_length", int(params["max_position_embeddings"]))
    w.add_uint32("nemochonk.embedding_length", int(params["dim"]))
    w.add_uint32("nemochonk.feed_forward_length", int(params["hidden_dim"]))
    w.add_uint32("nemochonk.attention.head_count", int(params["n_heads"]))
    w.add_uint32("nemochonk.attention.head_count_kv", int(params["n_kv_heads"]))
    w.add_uint32("nemochonk.attention.key_length", int(params["head_dim"]))
    w.add_uint32("nemochonk.attention.value_length", int(params["head_dim"]))
    w.add_float32("nemochonk.attention.layer_norm_rms_epsilon", float(params["norm_eps"]))
    w.add_uint32("nemochonk.expert_count", E)
    w.add_uint32("nemochonk.expert_used_count", int(moe["num_experts_per_tok"]))
    w.add_uint32("nemochonk.expert_feed_forward_length", int(moe["expert_hidden_dim"]))
    w.add_uint32("nemochonk.expert_shared_count", int(moe["num_shared_experts"]))
    w.add_float32("nemochonk.expert_weights_scale", float(moe["routed_scale"]))
    w.add_string("nemochonk.hybrid_layer_pattern", pattern)
    _flatten_params(w, "nemochonk.params.", params)
    experts: dict[str, dict[int, str]] = {}
    for name in sorted(tensors):
        dtype, shape, raw = tensors[name]
        if name.endswith(".qscale_weight") or name.endswith(".weight_scale"):
            continue
        if ".experts." in name:
            pre, rest = name.split(".experts.", 1)
            experts.setdefault(pre, {})[int(rest.split(".", 1)[0])] = pre
            continue
        w.add_tensor(name, np.ascontiguousarray(f32_of(tensors, name), dtype=np.float32))
    latent = int(moe["expert_latent_dim"])
    for pre in sorted(experts):
        ffe = int(moe["expert_hidden_dim"])
        up, dn = [], []
        for e in range(E):
            upb, _ = mxfp4_gguf_bytes(tensors, pre + f".experts.{e}.w1.weight", pre + f".experts.{e}.w1.weight_scale")
            dnb, _ = mxfp4_gguf_bytes(tensors, pre + f".experts.{e}.w2.weight", pre + f".experts.{e}.w2.weight_scale")
            up.append(upb.reshape(-1))
            dn.append(dnb.reshape(-1))
        w.add_tensor(pre + ".experts.w1.weight", np.concatenate(up), ggml_type="MXFP4", ne=(latent, ffe, E))
        w.add_tensor(pre + ".experts.w2.weight", np.concatenate(dn), ggml_type="MXFP4", ne=(ffe, latent, E))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    w.write(out_path)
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
    a = ap.parse_args()
    p = write_tiny_gguf(pathlib.Path(a.out), a.seed, a.pattern,
                        pathlib.Path(a.checkpoint) if a.checkpoint else None,
                        mtp=a.mtp or bool(a.mtp_sidecar),
                        mtp_sidecar=pathlib.Path(a.mtp_sidecar) if a.mtp_sidecar else None,
                        kvarn=a.kvarn)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
