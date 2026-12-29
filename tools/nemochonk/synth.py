"""tools/nemochonk_synth.py - a tiny synthetic NemoChonk consolidated checkpoint.

Writes a valid `params.json` and `model.safetensors` (or a sharded set with
`model.safetensors.index.json`) in the released NemoChonk / Mistral Large 5 consolidated
layout, small enough for ref/nemochonk.py's pure-NumPy tests:

  * 6 decoder blocks from the pattern "M-M*E*E*EME" by default:
      block 0  GDP + dense FFN (mode D for the unused index pattern)
      block 1  GDP attention-only (no FFN)
      block 2  sparse MQA + MoE, indexer mode F ("full")
      block 3  sparse MQA + MoE, indexer mode S ("shared", reuses block 2's top-k)
      block 4  sparse MQA + MoE, indexer mode D ("off", dense causal attention)
      block 5  GDP + MoE (shortcut from pre-attention streams)
  * tiny dimensions (hidden 16, 3 residual streams, 24 GDP heads? no: 2 qk/v heads x
    4/2 dims, 3 Householder steps; MQA 2 q-heads x 8, 1 KV head; indexer 2 heads x 4,
    topk 3; 8 experts top-3, latent 32, intermediate 64; vocab 32), plus an MTP head
    (megatron norms, 1 shared layer, depth 3, SparseMQA F + MoE shortcut).
  * BF16 master weights, F32 router biases, ignored F32 `qscale_weight` filler tensors
    (as the real checkpoint has), and packed MXFP4 routed experts (uint8 E2M1 nibbles,
    even element in the low nibble, uint8 E8M0 scale 127 per 32 elements).

Usage:
    python tools/nemochonk_synth.py OUT_DIR [--seed 0] [--shards 1] [--pattern STR]

The Python API (`make_params`, `make_weights`, `write_checkpoint`) is used by
tests/nemochonk_ref_test.py.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import struct
from typing import Any

import numpy as np

DEFAULT_PATTERN = "M-M*E*E*EME"
DEFAULT_SHARING = "off,off,off,full,off,shared,off,off,off,off,off"
E2M1_VALUES = np.array(
    [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
     -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
    dtype=np.float64,
)


def default_sharing(pattern: str) -> str:
    """Full indexer on every '*' (full-attention) sublayer, off elsewhere."""
    return ",".join("full" if ch == "*" else "off" for ch in pattern)


def make_params(
    pattern: str = DEFAULT_PATTERN,
    sharing: str | None = None,
    *,
    dim: int = 16,
    hidden_dim: int = 32,
    head_dim: int = 8,
    n_heads: int = 2,
    n_kv_heads: int = 1,
    vocab_size: int = 32,
    norm_eps: float = 1e-5,
    gdp_heads: int = 2,
    gdp_qk_dim: int = 4,
    gdp_v_dim: int = 2,
    gdp_householders: int = 3,
    gdp_conv: int = 4,
    gdp_decay_lower_bound: float | None = None,
    index_topk: int = 3,
    index_heads: int = 2,
    index_dim: int = 4,
    index_norm_eps: float = 1e-6,
    moe_experts: int = 8,
    moe_topk: int = 3,
    moe_intermediate: int = 64,
    moe_latent: int = 32,
    moe_shared: int = 1,
    routed_scale: float = 3.16,
    router_bias_space: str = "score",
    num_residuals: int = 3,
    max_forget: float = 0.1,
    mtp: bool = True,
    mtp_layers: int = 1,
    mtp_depth: int = 3,
    mtp_is_moe: bool = True,
    mtp_shortcut: bool = True,
    mtp_norm_strategy: str = "megatron",
) -> dict[str, Any]:
    """Build a tiny params.json dict in the release's schema."""
    if sharing is None:
        sharing = DEFAULT_SHARING if pattern == DEFAULT_PATTERN else default_sharing(pattern)
    if len(pattern) != len(sharing.split(",")):
        raise ValueError(
            f"pattern length {len(pattern)} != sharing list length {len(sharing.split(','))}"
        )
    p: dict[str, Any] = {
        "dim": dim,
        "n_layers": len(pattern),
        "head_dim": head_dim,
        "hidden_dim": hidden_dim,
        "n_heads": n_heads,
        "n_kv_heads": n_kv_heads,
        "rope_theta": 10000.0,
        "norm_eps": norm_eps,
        "vocab_size": vocab_size,
        "tied_embeddings": False,
        "max_position_embeddings": 1048576,
        "ragged_attention": None,
        "nope": "nope",
        "softmax_tanh_gating": None,
        "llama_4_scaling": None,
        "q_lora_rank": None,
        "qk_rope_head_dim": None,
        "qk_nope_head_dim": None,
        "kv_lora_rank": None,
        "v_head_dim": None,
        "ssmax_scaling": False,
        "lerope": False,
        "dsa": {
            "topk": index_topk,
            "n_heads": index_heads,
            "head_dim": index_dim,
            "rope_head_dim": 0,
            "match_nope": True,
            "ssmax_scaling": False,
            "norm_eps": index_norm_eps,
            "sharing": sharing,
            "fp8_indexer": True,
            "fp8_kv_cache": True,
        },
        "yarn": None,
        "kv_sharing": None,
        "moe": {
            "expert_parallel": 1,
            "expert_model_parallel": 1,
            "route_every_n": 1,
            "first_k_dense_replace": 0,
            "num_experts": moe_experts,
            "num_experts_per_tok": moe_topk,
            "num_expert_groups": 1,
            "num_expert_groups_per_tok": 1,
            "routed_scale": routed_scale,
            "expert_hidden_dim": moe_intermediate,
            "num_shared_experts": moe_shared,
            "expert_latent_dim": moe_latent,
            "expert_latent_rms_norm": True,
            "shortcut_moe_pos1": True,
            "experts_fake_quant": "mxfp4",
            "renorm_strategy": "NORMALIZED_SIGMOID",
            "use_load_balancing_bias": True,
            "router_bias_space": router_bias_space,
        },
        "hybrid_layer_pattern": pattern,
        "layer_naming_convention": "megatron",
        "ffn_type": "squared_relu",
        "squared_relu_tanh_clamp_scale": 16.0,
        "unemb_logits_in_fp32": True,
        "gdp": {
            "n_qk_heads": gdp_heads,
            "n_v_heads": gdp_heads,
            "qk_head_dim": gdp_qk_dim,
            "v_head_dim": gdp_v_dim,
            "conv_kernel_size": gdp_conv,
            "output_gate": "mamba2",
            "decay": {
                "activation": "softplus",
                "lower_bound": gdp_decay_lower_bound,
            },
            "num_householder": gdp_householders,
        },
        "residual": {
            "residual_discount": None,
            "wide_residual": {
                "num_residuals": num_residuals,
                "wide_embedding": False,
                "write_init_scale": 0.01,
                "retention": {"init": 0.999, "max_forget": max_forget},
            },
        },
        "quantization": {
            "qscheme_act": "BLOCK",
            "qformat_weight": "fp8_e4m3",
            "qdynamic_act": True,
            "qscheme_weight": "BLOCK",
            "use_ue8m0_for_qscales": True,
            "block_size_out": 1,
            "block_size_in": 32,
            "quantize_kv_a": False,
            "qformat_act": "fp8_e4m3",
            "quantize_attn_projections": True,
            "quantize_indexer_q_projection": True,
        },
        "converted": {"PackMxfp4RoutedExperts": True},
    }
    if mtp:
        p["mtp"] = {
            "n_layers": mtp_layers,
            "depth": mtp_depth,
            "ragged_attention": None,
            "target_activation_layers": "-1",
            "norm_strategy": mtp_norm_strategy,
            "dspark": None,
            "is_moe": mtp_is_moe,
            "nope": "nope",
            "shortcut_moe": mtp_shortcut,
            "index_share_for_mtp_iteration": False,
            "dsa": {
                "topk": index_topk,
                "n_heads": index_heads,
                "head_dim": index_dim,
                "rope_head_dim": 0,
                "match_nope": True,
                "ssmax_scaling": False,
                "norm_eps": index_norm_eps,
                "sharing": None,
                "fp8_indexer": True,
                "fp8_kv_cache": False,
            },
        }
    else:
        p["mtp"] = None
    return p


def _parse_pattern(pattern: str) -> list[dict[str, Any]]:
    """Blocks with mixer/ffn chars and sublayer indices."""
    blocks: list[dict[str, Any]] = []
    for idx, ch in enumerate(pattern):
        if ch in "M*":
            blocks.append({
                "mixer": ch, "mixer_sub": idx, "ffn": "none", "ffn_sub": None,
            })
        elif ch == "-":
            if not blocks or blocks[-1]["ffn"] != "none":
                raise ValueError(f"unexpected dense FFN at pattern index {idx}")
            blocks[-1]["ffn"] = "dense"
            blocks[-1]["ffn_sub"] = idx
        elif ch == "E":
            if not blocks or blocks[-1]["ffn"] != "none":
                raise ValueError(f"unexpected MoE FFN at pattern index {idx}")
            blocks[-1]["ffn"] = "moe"
            blocks[-1]["ffn_sub"] = idx
        else:
            raise ValueError(f"unexpected symbol {ch!r} in pattern")
    return blocks


def _block_modes(pattern: str, sharing: str) -> list[str]:
    expanded = sharing.split(",")
    if len(expanded) == 1:
        expanded = expanded * len(pattern)
    elif len(expanded) != len(pattern):
        if len(pattern) % len(expanded):
            raise ValueError(f"cannot expand sharing to {len(pattern)}")
        expanded = expanded * (len(pattern) // len(expanded))
    return [mode for mode, ch in zip(expanded, pattern) if ch in "M*"]


def to_bf16_bytes(arr: np.ndarray) -> bytes:
    """float32 round-to-nearest-even conversion to raw BF16 little-endian bytes."""
    f = np.asarray(arr, dtype=np.float32)
    bits = f.view(np.uint32).astype(np.uint32)
    lsb = (bits >> 16) & np.uint32(1)
    rounded = bits + np.uint32(0x7FFF) + lsb
    bf = (rounded >> 16).astype(np.uint16)
    return bf.astype("<u2").tobytes()


def pack_mxfp4(weights: np.ndarray, scale_byte: int = 127) -> tuple[np.ndarray, np.ndarray]:
    """Quantize a float matrix [R, K] to packed MXFP4 bytes + E8M0 scales.

    K must be divisible by 32.  The synthetic fixture uses a uniform E8M0 scale byte
    (127 -> 1.0); E2M1 codes are the nearest signed value, even element in the low nibble.
    """
    w = np.asarray(weights, dtype=np.float64)
    if w.ndim != 2 or w.shape[1] % 32 != 0:
        raise ValueError(f"pack_mxfp4 needs [R, K] with K%32==0, got {w.shape}")
    scale_value = float(
        (np.array([scale_byte], dtype=np.uint32) << 23).view(np.float32)[0]
    )
    scaled = w / scale_value if scale_value != 0.0 else np.zeros_like(w)
    codes = np.abs(scaled[..., None] - E2M1_VALUES).argmin(axis=-1).astype(np.uint8)
    packed = (codes[:, 0::2] & 0x0F) | ((codes[:, 1::2] & 0x0F) << 4)
    scales = np.full((w.shape[0], w.shape[1] // 32), scale_byte, dtype=np.uint8)
    return packed, scales


def make_weights(params: dict[str, Any], seed: int = 0) -> dict[str, tuple[str, tuple, bytes]]:
    """Return {name: (dtype, shape, raw_bytes)} for the synthetic checkpoint."""
    rng = np.random.default_rng(seed)
    H = int(params["dim"])
    head_dim = int(params["head_dim"])
    n_heads = int(params["n_heads"])
    n_kv_heads = int(params["n_kv_heads"])
    v_head_dim = int(params.get("v_head_dim") or head_dim)
    V = int(params["vocab_size"])
    intermediate = int(params["hidden_dim"])
    streams = int(params["residual"]["wide_residual"]["num_residuals"])
    gdp = params["gdp"]
    hk = int(gdp["n_qk_heads"])
    hv = int(gdp["n_v_heads"])
    dk = int(gdp["qk_head_dim"])
    dv = int(gdp["v_head_dim"])
    hh = int(gdp["num_householder"])
    conv_k = int(gdp["conv_kernel_size"])
    dsa = params.get("dsa") or {}
    idx_topk = int(dsa.get("topk", 0) or 0)
    idx_heads = int(dsa.get("n_heads", 1) or 1)
    idx_dim = int(dsa.get("head_dim", 1) or 1)
    moe = params["moe"]
    n_experts = int(moe["num_experts"])
    moe_inter = int(moe["expert_hidden_dim"])
    latent = int(moe["expert_latent_dim"])
    n_shared = int(moe.get("num_shared_experts", 1))
    shared_inter = moe_inter * n_shared
    pattern = params["hybrid_layer_pattern"]
    blocks = _parse_pattern(pattern)
    sharing = (dsa.get("sharing") if isinstance(dsa, dict) else None)
    if sharing is None:
        modes = ["full" if b["mixer"] == "*" else "off" for b in blocks]
    else:
        modes = _block_modes(pattern, sharing)

    tensors: dict[str, tuple[str, tuple, bytes]] = {}

    def add_bf16(name: str, arr: np.ndarray) -> None:
        a = np.asarray(arr, dtype=np.float32)
        tensors[name] = ("BF16", tuple(a.shape), to_bf16_bytes(a))

    def add_f32(name: str, arr: np.ndarray) -> None:
        a = np.asarray(arr, dtype=np.float32)
        tensors[name] = ("F32", tuple(a.shape), a.astype("<f4").tobytes())

    def add_u8(name: str, arr: np.ndarray) -> None:
        a = np.asarray(arr, dtype=np.uint8)
        tensors[name] = ("U8", tuple(a.shape), a.astype(np.uint8).tobytes())

    def mat(name: str, out_dim: int, in_dim: int, std: float | None = None,
            dtype: str = "BF16") -> None:
        if std is None:
            std = 1.0 / np.sqrt(max(in_dim, 1))
        w = rng.normal(0.0, std, (out_dim, in_dim)).astype(np.float32)
        if dtype == "F32":
            add_f32(name, w)
        else:
            add_bf16(name, w)

    def add_qscale(name: str, out_dim: int, in_dim: int) -> None:
        # Serving-only MXFP8 weight scales; ignored by ref/nemochonk.py.  Tiny filler.
        add_f32(name, np.ones((out_dim, max(1, in_dim // 32)), dtype=np.float32))

    def norm_w(name: str, n: int) -> None:
        add_bf16(name, (1.0 + 0.1 * rng.standard_normal(n)).astype(np.float32))

    def logits(name: str, n: int, center: float = 0.0, std: float = 0.5) -> None:
        add_bf16(name, (center + std * rng.standard_normal(n)).astype(np.float32))

    def add_mxfp4(name: str, rows: int, cols: int, std: float = 0.8) -> None:
        w = rng.normal(0.0, std, (rows, cols))
        packed, scales = pack_mxfp4(w, scale_byte=127)
        add_u8(name + ".weight", packed)
        add_u8(name + ".weight_scale", scales)

    def add_indexer(prefix: str) -> None:
        add_bf16(f"{prefix}.q_input_norm.weight", (1.0 + 0.1 * rng.standard_normal(H)).astype(np.float32))
        add_bf16(f"{prefix}.q_input_norm.bias", (0.05 * rng.standard_normal(H)).astype(np.float32))
        mat(f"{prefix}.wq_b.weight", idx_heads * idx_dim, H)
        add_qscale(f"{prefix}.wq_b.qscale_weight", idx_heads * idx_dim, H)
        mat(f"{prefix}.wk.weight", idx_dim, H)
        mat(f"{prefix}.weights_proj.weight", idx_heads, H)
        add_bf16(f"{prefix}.k_norm.weight", (1.0 + 0.1 * rng.standard_normal(idx_dim)).astype(np.float32))
        add_bf16(f"{prefix}.k_norm.bias", (0.05 * rng.standard_normal(idx_dim)).astype(np.float32))

    def add_sparse_attention(prefix: str, *, with_indexer: bool, with_connection: bool) -> None:
        add_bf16(f"{prefix}.attention_norm.weight", (1.0 + 0.1 * rng.standard_normal(H)).astype(np.float32))
        if with_connection:
            logits(f"{prefix}.attention_connection.reader.read_logit", streams, std=0.5)
            logits(f"{prefix}.attention_connection.writer.write_logit", streams, std=0.5)
            logits(f"{prefix}.attention_connection.writer.discount.retention_logit", streams, center=2.0, std=0.3)
        mat(f"{prefix}.attention.wq.weight", n_heads * head_dim, H)
        add_qscale(f"{prefix}.attention.wq.qscale_weight", n_heads * head_dim, H)
        mat(f"{prefix}.attention.wk.weight", n_kv_heads * head_dim, H)
        add_qscale(f"{prefix}.attention.wk.qscale_weight", n_kv_heads * head_dim, H)
        mat(f"{prefix}.attention.wv.weight", n_kv_heads * v_head_dim, H)
        add_qscale(f"{prefix}.attention.wv.qscale_weight", n_kv_heads * v_head_dim, H)
        mat(f"{prefix}.attention.wo.weight", H, n_heads * v_head_dim)
        add_qscale(f"{prefix}.attention.wo.qscale_weight", H, n_heads * v_head_dim)
        if with_indexer:
            add_indexer(f"{prefix}.attention.indexer")

    def add_gdp(prefix: str) -> None:
        q_dim = hk * dk
        k_dim = hk * hh * dk
        v_dim = hv * hh * dv
        out_dim = hv * dv
        add_bf16(f"{prefix}.attention_norm.weight", (1.0 + 0.1 * rng.standard_normal(H)).astype(np.float32))
        logits(f"{prefix}.attention_connection.reader.read_logit", streams, std=0.5)
        logits(f"{prefix}.attention_connection.writer.write_logit", streams, std=0.5)
        logits(f"{prefix}.attention_connection.writer.discount.retention_logit", streams, center=2.0, std=0.3)
        mat(f"{prefix}.attention.wq.weight", q_dim, H)
        mat(f"{prefix}.attention.wk.weight", k_dim, H)
        mat(f"{prefix}.attention.wv.weight", v_dim, H)
        mat(f"{prefix}.attention.wo_gate.weight", out_dim, H)
        mat(f"{prefix}.attention.wo.weight", H, out_dim)
        mat(f"{prefix}.attention.w_decay.weight", hv, H)
        mat(f"{prefix}.attention.w_beta.weight", hv * hh, H)
        add_bf16(f"{prefix}.attention.decay.A_log", (-2.0 + 0.2 * rng.standard_normal(hv)).astype(np.float32))
        add_bf16(f"{prefix}.attention.decay.dt_bias", (0.1 * rng.standard_normal(hv)).astype(np.float32))
        add_bf16(f"{prefix}.attention.q_conv1d.weight", rng.normal(0.0, 0.4, (q_dim, conv_k)).astype(np.float32))
        add_bf16(f"{prefix}.attention.k_conv1d.weight", rng.normal(0.0, 0.4, (k_dim, conv_k)).astype(np.float32))
        add_bf16(f"{prefix}.attention.v_conv1d.weight", rng.normal(0.0, 0.4, (v_dim, conv_k)).astype(np.float32))
        add_bf16(f"{prefix}.attention.o_norm.weight", (1.0 + 0.1 * rng.standard_normal(out_dim)).astype(np.float32))

    def add_dense_ffn(prefix: str) -> None:
        add_bf16(f"{prefix}.ffn_norm.weight", (1.0 + 0.1 * rng.standard_normal(H)).astype(np.float32))
        logits(f"{prefix}.ffn_connection.reader.read_logit", streams, std=0.5)
        logits(f"{prefix}.ffn_connection.writer.write_logit", streams, std=0.5)
        logits(f"{prefix}.ffn_connection.writer.discount.retention_logit", streams, center=2.0, std=0.3)
        mat(f"{prefix}.ffn.ffn.w1.weight", intermediate, H)
        add_qscale(f"{prefix}.ffn.ffn.w1.qscale_weight", intermediate, H)
        mat(f"{prefix}.ffn.ffn.w2.weight", H, intermediate)
        add_qscale(f"{prefix}.ffn.ffn.w2.qscale_weight", H, intermediate)

    def add_moe(prefix: str, *, with_connection: bool, with_shortcut_norm: bool) -> None:
        add_bf16(f"{prefix}.ffn_norm.weight", (1.0 + 0.1 * rng.standard_normal(H)).astype(np.float32))
        if with_connection:
            logits(f"{prefix}.ffn_connection.reader.read_logit", streams, std=0.5)
            logits(f"{prefix}.ffn_connection.writer.write_logit", streams, std=0.5)
            logits(f"{prefix}.ffn_connection.writer.discount.retention_logit", streams, center=2.0, std=0.3)
            logits(f"{prefix}.shortcut_moe_reader.read_logit", streams, std=0.5)
        if with_shortcut_norm:
            add_bf16(f"{prefix}.shortcut_moe_pre_norm.weight", (1.0 + 0.1 * rng.standard_normal(H)).astype(np.float32))
        mat(f"{prefix}.gate.weight", n_experts, H)
        add_f32(f"{prefix}.router_biases", (0.1 * rng.standard_normal(n_experts)).astype(np.float32))
        mat(f"{prefix}.routed_expert_down_proj.weight", latent, H)
        add_bf16(f"{prefix}.routed_expert_norm.weight", (1.0 + 0.1 * rng.standard_normal(latent)).astype(np.float32))
        mat(f"{prefix}.routed_expert_up_proj.weight", H, latent)
        mat(f"{prefix}.shared_experts.w1.weight", shared_inter, H)
        add_qscale(f"{prefix}.shared_experts.w1.qscale_weight", shared_inter, H)
        mat(f"{prefix}.shared_experts.w2.weight", H, shared_inter)
        add_qscale(f"{prefix}.shared_experts.w2.qscale_weight", H, shared_inter)
        for e in range(n_experts):
            add_mxfp4(f"{prefix}.experts.{e}.w1", moe_inter, latent)
            add_mxfp4(f"{prefix}.experts.{e}.w2", latent, moe_inter)

    # Top-level trunk tensors.
    add_bf16("tok_embeddings.weight", rng.normal(0.0, 0.5, (V, H)).astype(np.float32))
    add_bf16("output.weight", rng.normal(0.0, 1.0 / np.sqrt(H), (V, H)).astype(np.float32))
    add_bf16("norm.weight", (1.0 + 0.1 * rng.standard_normal(H)).astype(np.float32))
    logits("wide_residual_readout.read_logit", streams, std=0.5)

    for bi, b in enumerate(blocks):
        mix_sub = b["mixer_sub"]
        if b["mixer"] == "M":
            add_gdp(f"layers.{mix_sub}")
        else:
            add_sparse_attention(
                f"layers.{mix_sub}",
                with_indexer=(modes[bi] == "full" and idx_topk > 0),
                with_connection=True,
            )
        if b["ffn"] == "dense":
            add_dense_ffn(f"layers.{b['ffn_sub']}")
        elif b["ffn"] == "moe":
            # The released checkpoint stores MoE weights (and ffn_norm/connection) under the
            # mixer sublayer index, leaving the 'E' sublayer without tensors.
            add_moe(
                f"layers.{mix_sub}",
                with_connection=True,
                with_shortcut_norm=True,
            )

    mtp = params.get("mtp")
    if isinstance(mtp, dict) and mtp:
        mtp_inter = moe_inter if mtp.get("is_moe", False) else intermediate
        add_bf16("mtp_norm.weight", (1.0 + 0.1 * rng.standard_normal(H)).astype(np.float32))
        if mtp.get("norm_strategy", "eagle") == "megatron":
            add_bf16("mtp_norm_e.weight", (1.0 + 0.1 * rng.standard_normal(H)).astype(np.float32))
            add_bf16("mtp_norm_h.weight", (1.0 + 0.1 * rng.standard_normal(H)).astype(np.float32))
        mat("mtp_linear.weight", H, 2 * H)
        add_qscale("mtp_linear.qscale_weight", H, 2 * H)
        mtp_dsa = mtp.get("dsa") or {}
        mtp_has_dsa = bool(mtp_dsa.get("topk"))
        for li in range(int(mtp.get("n_layers", 1))):
            prefix = f"mtp_layers.{li}"
            add_sparse_attention(prefix, with_indexer=mtp_has_dsa, with_connection=False)
            if mtp.get("is_moe", False):
                add_moe(
                    prefix,
                    with_connection=False,
                    with_shortcut_norm=bool(mtp.get("shortcut_moe", False)),
                )
            else:
                add_bf16(f"{prefix}.ffn_norm.weight",
                         (1.0 + 0.1 * rng.standard_normal(H)).astype(np.float32))
                mat(f"{prefix}.feed_forward.w1.weight", mtp_inter, H)
                mat(f"{prefix}.feed_forward.w2.weight", H, mtp_inter)
    return tensors


def _write_safetensors(path: pathlib.Path,
                       tensors: dict[str, tuple[str, tuple, bytes]]) -> None:
    header: dict[str, Any] = {"__metadata__": {"format": "pt"}}
    data = bytearray()
    for name in sorted(tensors):
        dtype, shape, raw = tensors[name]
        header[name] = {
            "dtype": dtype,
            "shape": list(shape),
            "data_offsets": [len(data), len(data) + len(raw)],
        }
        data.extend(raw)
    header_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    with path.open("wb") as f:
        f.write(struct.pack("<Q", len(header_bytes)))
        f.write(header_bytes)
        f.write(bytes(data))


def write_checkpoint(out_dir: str | pathlib.Path, params: dict[str, Any] | None = None,
                     *, seed: int = 0, shards: int = 1,
                     index_single: bool = False) -> pathlib.Path:
    """Write params.json + model.safetensors (or a sharded indexed set) to out_dir."""
    if params is None:
        params = make_params()
    out = pathlib.Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "params.json").write_text(json.dumps(params, indent=2) + "\n")
    tensors = make_weights(params, seed=seed)
    names = sorted(tensors)
    if shards < 1:
        raise ValueError("shards must be >= 1")
    if shards == 1:
        fn = "model.safetensors"
        _write_safetensors(out / fn, {n: tensors[n] for n in names})
        weight_map = {n: fn for n in names}
        if index_single:
            (out / "model.safetensors.index.json").write_text(
                json.dumps({"metadata": {"total_size": sum(len(tensors[n][2]) for n in names)},
                            "weight_map": weight_map}, indent=2) + "\n"
            )
        return out
    slices = np.array_split(np.array(names, dtype=object), min(shards, len(names)))
    weight_map = {}
    for si, sl in enumerate(slices):
        fn = f"model-{si + 1:05d}-of-{len(slices):05d}.safetensors"
        sub = {str(n): tensors[str(n)] for n in sl.tolist()}
        _write_safetensors(out / fn, sub)
        for n in sub:
            weight_map[n] = fn
    (out / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {"total_size": sum(len(tensors[n][2]) for n in names)},
                    "weight_map": weight_map}, indent=2) + "\n"
    )
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description="write a tiny synthetic NemoChonk checkpoint")
    ap.add_argument("out_dir")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--shards", type=int, default=1)
    ap.add_argument("--pattern", default=DEFAULT_PATTERN)
    args = ap.parse_args()
    params = make_params(pattern=args.pattern)
    write_checkpoint(args.out_dir, params, seed=args.seed, shards=args.shards)
    n = len(make_weights(params, seed=args.seed))
    print(f"wrote {n} tensors to {args.out_dir} (shards={args.shards})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
