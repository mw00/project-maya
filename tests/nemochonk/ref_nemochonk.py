"""ref/nemochonk.py - NemoChonk (Mistral 5 Nano 95B-A7B) reference forward pass.

This is the specification Maya's NemoChonk kernels are parity-tested against.  It follows the
conventions of ref/glm.py and ref/ling.py: pure NumPy, float64 throughout, teacher-forced over
the whole token sequence, activations laid out (features, tokens) with features varying
fastest, and weights are (out, in) so a projection is simply `W @ x`.  Every intermediate a kernel
needs is recorded by cb() under a seam name (`--dump-dir` writes them as .npy, kept as float32
copies like the other references).

The model is the consolidated Mistral Large 5 (ML5) checkpoint described by
`params.json` and the `Mistral5-NemoChonk-Preview` reference implementation:

  * 40 decoder blocks parsed from the 72-sub-layer `hybrid_layer_pattern`:
      M  Gated DeltaProduct (GDP) linear attention   (32 blocks)
      *  NoPE sparse MQA / DSA full attention        (8 blocks)
      -  dense clamped-ReLU^2 FFN                    (4 blocks)
      E  latent shortcut MoE                         (28 blocks)
      a mixer followed directly by another mixer has no FFN ("none", 8 blocks)
  * 3-stream wide residual connections.  Each stream is flat width num_streams*hidden in the
    checkpoint; views are (num_streams, hidden, T).  A read mixes streams with
    sigmoid(read_logit_s); a write does
        write_s     = 2 * sigmoid(write_logit_s)
        retention_s = 1 - max_forget * sigmoid(-retention_logit_s)
        stream_s'   = stream_s * retention_s + update * write_s
    Initial streams are the token embedding repeated num_streams times.
  * GDP: merged wqwkv/wo_gate projection, depthwise causal conv1d (kernel 4, zero history,
    SiLU), a 3-step Householder gated delta rule with log decay
    g = -exp(A_log) * softplus(w_decay @ x + dt_bias), beta = sigmoid(w_beta @ x),
    l2-normalized q/k (eps 1e-6), state S (V=64, K=128) per head, q scaled by K**-0.5,
    RMSNormGated (group_size = V = 64, SiLU gate from wo_gate, norm_before_gate=False),
    then o_proj.
  * Sparse MQA full attention: 16 query heads x 256, one KV head x 256, NoPE, scale 256**-0.5.
    The DSA lightning indexer (4 heads x 128, LayerNorm q_input_norm / k_norm with bias) scores
    logits[m,n] = sum_h weights[m,h] * relu(q[m,h] . k[n]) causally, takes the top
    `index_topk` positions (2048 in the released model), and attention runs softmax over the
    selected keys.  `index_topk_pattern` gives F/S/D:
        F = compute indexer top-k into the shared buffer and run sparse attention
        S = skip the indexer and reuse the last F top-k buffer
        D = dense causal attention (the config's `use_sparse=False` semantics)
    The released checkpoint has F on all 8 full-attention blocks.  The upstream vLLM layer
    constructs MistralSparseMQAAttention even for D (ignoring `spec.use_sparse`); the reference
    implements the config's dense-causal meaning for D, as documented in docs/NEMOCHONK.md.
  * Dense FFN: w1 -> relu(16*tanh(x/16))^2 -> w2.
  * Latent shortcut MoE: gate reads the normed *pre-attention* shortcut streams
    (shortcut_moe_reader + shortcut_moe_pre_norm), logits = gate @ shortcut, scores =
    sigmoid(logits), selection keys = scores + router_biases (router_bias_space="score"),
    top-10 (ties to the lower expert id), weights = selected scores / sum * routed_scale (3.16);
    down_proj maps shortcut to latent 768, the selected MXFP4 experts w1 (4096 -> 768) ->
    clamped_relu2 -> w2 (768 -> 4096) are summed, RMS-normed by routed_expert_norm, projected by
    routed_expert_up_proj, and added to the shared expert's clamped_relu2 FFN on the post-
    attention normed input.  The sum is written by ffn_wide_residual.
  * MTP: one shared sequential drafter layer (mtp_depth=3 repeats it), target embeddings and
    lm_head, mtp_linear @ [norm_e(embed); norm_h(hidden)] (embedding half first), one SparseMQA
    F layer + dense/MoE FFN with shortcut_moe_pre_norm on the pre-attention residual, fused
    add+norm (mtp_norm), then target output logits.

Weights and quantization.  The consolidated checkpoint stores BF16 master weights, F32 router
biases, F32 `qscale_weight` MXFP8 serving scales, and packed MXFP4 routed experts (uint8 E2M1
nibbles with even element in the low nibble + uint8 E8M0 scales per 32 elements).  Serving
quantizes the BF16 linears to MXFP8 E4M3 with those qscale_weight scales, but this reference
implements the unquantized mathematical model: BF16/F32 master weights are used directly in
float64 and `qscale_weight` is ignored.  MXFP4 experts have no BF16 master copy in the
checkpoint, so they are dequantized exactly: E2M1 lookup * the E8M0 power-of-two scale
(scale_f32 = bits(u8) << 23 viewed as float32, 127 -> 1.0), grouped 32 along the input axis.
Serving FP8/UE8M0 rounding in the indexer q/k cache and KV cache is likewise skipped; the
reference indexer scores with unquantized q, k and weights * (head_dim**-0.5 * n_heads**-0.5).

Usage:
    python ref/nemochonk.py MODEL_DIR [--tokens 1,2,3 | --tokens @ids.txt]
                            [--dump-dir DIR] [--mtp] [--quiet]

MODEL_DIR holds params.json and consolidated safetensors (one file or a sharded set with
model.safetensors.index.json), e.g. the released checkpoint or the tiny synthetic fixture
written by tools/nemochonk_synth.py.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import re
import struct
import sys
from dataclasses import dataclass

import numpy as np

F64 = np.float64
F32 = np.float32

DTYPE_BYTES = {
    "F64": 8, "F32": 4, "F16": 2, "BF16": 2,
    "I64": 8, "I32": 4, "I16": 2, "I8": 1,
    "U64": 8, "U32": 4, "U16": 2, "U8": 1,
    "F8_E4M3": 1, "F8_E8M0": 1,
}

# E2M1 values by 4-bit code, sign in the high bit (vLLM mxfp4_utils._E2M1_VALUES).
E2M1_VALUES = np.array(
    [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
     -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
    dtype=F64,
)


# ================================ config ================================

_HYBRID_MIXER_SYMBOLS = {"M": "linear_attention", "*": "full_attention"}
_HYBRID_FFN_SYMBOLS = {"-": "dense", "E": "moe"}


def parse_hybrid_layer_pattern(pattern: str) -> tuple[list[str], list[str]]:
    """Split an ML5 hybrid_layer_pattern into blocks of one mixer and at most one FFN."""
    mixers: list[str] = []
    ffns: list[str] = []
    for index, symbol in enumerate(pattern):
        if symbol in _HYBRID_MIXER_SYMBOLS:
            mixers.append(_HYBRID_MIXER_SYMBOLS[symbol])
            ffns.append("none")
        elif symbol in _HYBRID_FFN_SYMBOLS and ffns and ffns[-1] == "none":
            ffns[-1] = _HYBRID_FFN_SYMBOLS[symbol]
        else:
            raise ValueError(
                f"Unexpected {symbol!r} at position {index} of hybrid_layer_pattern "
                f"{pattern!r}: blocks are a mixer (M or *) and at most one "
                "feed-forward (- or E)."
            )
    return mixers, ffns


def blocks_of_sublayers(pattern: str) -> list[int]:
    """Map each sublayer index in pattern to its decoder block index."""
    blocks: list[int] = []
    block = -1
    for symbol in pattern:
        if symbol in _HYBRID_MIXER_SYMBOLS:
            block += 1
        blocks.append(block)
    return blocks


def _expand_ml5_layer_pattern(values: list[str], target_len: int) -> list[str]:
    if len(values) == target_len:
        return list(values)
    if len(values) == 1:
        return values * target_len
    if target_len % len(values) == 0:
        return values * (target_len // len(values))
    raise ValueError(f"Cannot expand pattern of length {len(values)} to {target_len}")


@dataclass(frozen=True)
class LayerSpec:
    """Architecture choices of one ML5 decoder block."""
    layer_idx: int
    mixer_type: str          # "linear_attention" or "full_attention"
    ffn_type: str            # "none", "dense", or "moe"
    use_sparse: bool
    has_indexer: bool

    @property
    def is_linear_attention(self) -> bool:
        return self.mixer_type == "linear_attention"

    @property
    def is_moe(self) -> bool:
        return self.ffn_type == "moe"

    @property
    def has_ffn(self) -> bool:
        return self.ffn_type != "none"


def get_ml5_layer_specs(config) -> list[LayerSpec]:
    """Resolve per-block specs from config (mirrors MistralLarge5's get_ml5_layer_specs)."""
    num_layers = getattr(config, "num_hidden_layers", getattr(config, "n_layers", None))
    layer_types = getattr(config, "layer_types", None)
    ffn_layer_types = getattr(config, "ffn_layer_types", None)
    if layer_types is None or ffn_layer_types is None:
        pattern = getattr(config, "hybrid_layer_pattern", None)
        if pattern is None:
            raise ValueError(
                "MistralLarge5 config requires hybrid_layer_pattern or "
                "layer_types/ffn_layer_types"
            )
        layer_types, ffn_layer_types = parse_hybrid_layer_pattern(pattern)
    if len(layer_types) != num_layers or len(ffn_layer_types) != num_layers:
        raise ValueError(
            f"Expected {num_layers} layer specs, got {len(layer_types)} / "
            f"{len(ffn_layer_types)}"
        )
    use_dsa = getattr(config, "index_topk", None) is not None
    index_topk_pattern = getattr(config, "index_topk_pattern", None)
    index_sharing = getattr(config, "index_sharing", None)

    specs: list[LayerSpec] = []
    for i in range(num_layers):
        mixer = layer_types[i]
        if not use_dsa or mixer != "full_attention":
            is_sparse = False
            has_indexer = False
        elif index_topk_pattern is not None:
            mode = index_topk_pattern[i]
            is_sparse = mode in ("F", "S")
            has_indexer = mode == "F"
        elif index_sharing is not None:
            mode = index_sharing[i]
            is_sparse = mode in ("full", "shared")
            has_indexer = mode == "full"
        else:
            is_sparse = True
            has_indexer = True
        specs.append(LayerSpec(
            layer_idx=i,
            mixer_type=mixer,
            ffn_type=ffn_layer_types[i],
            use_sparse=is_sparse,
            has_indexer=has_indexer,
        ))
    return specs


@dataclass
class MTPConfig:
    """Draft config built from params.json's mtp block (get_mistral_large_5_mtp_config)."""
    num_hidden_layers: int
    depth: int
    is_moe: bool
    layer_types: list[str]
    ffn_layer_types: list[str]
    index_topk_pattern: list[str] | None
    norm_strategy: str
    latent_moe_shortcut: bool
    index_topk: int | None
    index_n_heads: int | None
    index_head_dim: int | None
    indexer_norm_eps: float
    dsa_fp8_indexer: bool | None = None
    dsa_fp8_kv_cache: bool | None = None
    index_kv_dtype: str | None = None
    num_residual_streams: int = 1
    n_predict: int = 1
    model_type: str = "mistral_large5_mtp"


class NemoChonkConfig:
    """Everything the forward needs, parsed from the release's params.json using the same
    remapping/validation rules as vLLM's _remap_mistral_large5_args."""

    def __init__(self, params: dict):
        p = dict(params)

        def one(*keys):
            for k in keys:
                if k in p and p[k] is not None:
                    return p[k]
            raise KeyError(keys[0])

        self.raw_params = params
        self.model_type = "mistral_large5"
        self.hidden_size = int(one("dim", "hidden_size"))
        self.head_dim = int(one("head_dim"))
        self.intermediate_size = int(one("hidden_dim", "intermediate_size"))
        self.n_heads = int(one("n_heads", "num_attention_heads"))
        self.n_kv_heads = int(one("n_kv_heads", "num_key_value_heads"))
        self.num_attention_heads = self.n_heads
        self.num_key_value_heads = self.n_kv_heads
        self.v_head_dim = p.get("v_head_dim")
        self.rope_theta = float(p.get("rope_theta", 10000.0))
        self.norm_eps = float(p.get("norm_eps", p.get("rms_norm_eps", 1e-5)))
        self.rms_norm_eps = self.norm_eps
        self.vocab_size = int(one("vocab_size"))
        self.tied_embeddings = bool(p.get("tied_embeddings", p.get("tie_word_embeddings", False)))
        self.max_position_embeddings = max(
            int(p.get("max_position_embeddings") or 0),
            int(p.get("max_seq_len") or 128_000),
        )
        self.residual_in_fp32 = bool(p.get("residual_in_fp32", False))
        self.head_dtype = "float32" if p.get("unemb_logits_in_fp32", False) else None
        self.quantization = p.get("quantization")
        self.converted = p.get("converted") or {}

        # Validated fixed architecture choices (same checks/messages as the remap).
        for name, value, required in (
            ("layer_naming_convention", p.get("layer_naming_convention"), "megatron"),
            ("ffn_type", p.get("ffn_type"), "squared_relu"),
            ("nope", p.get("nope"), "nope"),
        ):
            if value != required:
                raise ValueError(
                    f"MistralLarge5 expects {name}={required!r}, got {value!r}."
                )
        self.hidden_act = "clamped_relu2"
        self.activation_tanh_clamp_scale = float(p["squared_relu_tanh_clamp_scale"])
        self.softmax_tanh_gating = p.get("softmax_tanh_gating")

        pattern = p.get("hybrid_layer_pattern")
        if pattern is None:
            raise ValueError("MistralLarge5 params.json requires hybrid_layer_pattern")
        layer_types, ffn_layer_types = parse_hybrid_layer_pattern(pattern)
        raw_n_layers = int(p.get("n_layers", len(pattern)))
        if len(pattern) != raw_n_layers:
            raise ValueError(
                f"hybrid_layer_pattern={pattern!r} has {len(pattern)} sublayers, "
                f"but n_layers={raw_n_layers}."
            )
        self.hybrid_layer_pattern = pattern
        self.n_sublayers = len(pattern)
        self.blocks_of_sublayers = blocks_of_sublayers(pattern)
        self.layer_types = layer_types
        self.ffn_layer_types = ffn_layer_types
        self.n_layers = len(layer_types)
        self.num_hidden_layers = self.n_layers
        self.first_k_dense_replace = next(
            (idx for idx, ffn in enumerate(ffn_layer_types) if ffn == "moe"),
            len(ffn_layer_types),
        )

        # GDP linear attention.
        gdp = p.get("gdp")
        if not isinstance(gdp, dict):
            raise ValueError("MistralLarge5 params.json requires a gdp block")
        decay = gdp.get("decay") or {
            "activation": "softplus",
            "lower_bound": gdp.get("decay_lower_bound"),
        }
        if (
            gdp.get("n_v_heads") != gdp.get("n_qk_heads")
            or gdp.get("output_gate") != "mamba2"
            or decay.get("activation") != "softplus"
        ):
            raise ValueError(
                "MistralLarge5 GDP requires n_qk_heads == n_v_heads, "
                f"output_gate='mamba2', and softplus decay, got {gdp}."
            )
        self.linear_attention_type = "gdp"
        self.linear_num_key_heads = int(gdp["n_qk_heads"])
        self.linear_num_value_heads = int(gdp["n_v_heads"])
        self.linear_key_head_dim = int(gdp["qk_head_dim"])
        self.linear_value_head_dim = int(gdp["v_head_dim"])
        self.linear_conv_kernel_dim = int(gdp["conv_kernel_size"])
        self.linear_num_householder = int(gdp["num_householder"])
        self.linear_decay_lower_bound = (
            None if decay.get("lower_bound") is None else float(decay["lower_bound"])
        )
        if self.linear_num_householder < 1:
            raise ValueError("GDP num_householder must be >= 1")

        # Wide residual.
        residual = p.get("residual")
        if not isinstance(residual, dict) or "wide_residual" not in residual:
            raise ValueError("MistralLarge5 params.json requires residual.wide_residual")
        if residual.get("residual_discount") is not None:
            raise NotImplementedError("residual_discount is not supported")
        wr = residual["wide_residual"]
        if wr.get("wide_embedding", False):
            raise NotImplementedError("wide_embedding=True is not supported")
        self.num_residual_streams = int(wr["num_residuals"])
        self.wide_residual_max_forget = float(wr["retention"]["max_forget"])

        # Latent shortcut MoE.
        moe = p.get("moe")
        if not isinstance(moe, dict):
            raise ValueError("MistralLarge5 params.json requires a moe block")
        for name, value, required in (
            ("moe.shortcut_moe_pos1", moe.get("shortcut_moe_pos1"), True),
            ("moe.expert_latent_rms_norm", moe.get("expert_latent_rms_norm"), True),
        ):
            if value != required:
                raise ValueError(
                    f"MistralLarge5 expects {name}={required!r}, got {value!r}."
                )
        self.n_routed_experts = int(moe["num_experts"])
        self.num_experts_per_tok = int(moe["num_experts_per_tok"])
        self.moe_intermediate_size = int(moe["expert_hidden_dim"])
        self.moe_latent_size = int(moe["expert_latent_dim"])
        self.n_shared_experts = int(moe.get("num_shared_experts", 1))
        self.routed_scaling_factor = float(moe.get("routed_scale", 1.0))
        self.n_group = int(moe.get("num_expert_groups", 1))
        self.topk_group = int(moe.get("num_expert_groups_per_tok", 1))
        self.use_load_balancing_bias = bool(moe.get("use_load_balancing_bias", True))
        self.router_bias_space = moe.get("router_bias_space", "score")
        renorm_strategy = moe.get("renorm_strategy", "NORMALIZED_SIGMOID")
        self.scoring_func = (
            "sigmoid" if renorm_strategy == "NORMALIZED_SIGMOID" else "softmax"
        )
        self.norm_topk_prob = renorm_strategy in ("NORMALIZED_SIGMOID", "WEIGHTS")
        if self.router_bias_space not in ("score", "logit"):
            raise ValueError(f"router_bias_space must be 'score' or 'logit', got {self.router_bias_space!r}")
        if not (0 < self.num_experts_per_tok <= self.n_routed_experts):
            raise ValueError(
                f"num_experts_per_tok={self.num_experts_per_tok} for "
                f"{self.n_routed_experts} experts"
            )

        # DSA sparse MQA + indexer.
        self.index_sharing = None
        self.index_topk = None
        self.index_n_heads = None
        self.index_head_dim = None
        self.indexer_norm_eps = 1e-6
        self.dsa_fp8_indexer = None
        self.dsa_fp8_kv_cache = None
        self.dsa_fp8_kv_cache_scale_floor = 0.0
        self.dsa_fp8_indexer_k_amax_floor = 0.0
        self.dsa_fp8_indexer_q_amax_floor = 0.0
        self.indexer_ssmax_scaling = False
        self.index_kv_dtype = None
        self.index_topk_pattern = None
        dsa = p.get("dsa")
        if isinstance(dsa, dict) and dsa.get("topk"):
            self.index_topk = int(dsa["topk"])
            self.index_n_heads = int(dsa["n_heads"])
            self.index_head_dim = int(dsa["head_dim"])
            self.indexer_norm_eps = float(dsa.get("norm_eps", 1e-6))
            self.dsa_fp8_indexer = bool(dsa.get("fp8_indexer", True))
            self.dsa_fp8_kv_cache = bool(dsa.get("fp8_kv_cache", False))
            self.dsa_fp8_kv_cache_scale_floor = float(
                dsa.get("fp8_kv_cache_scale_floor") or 0.0
            )
            self.dsa_fp8_indexer_k_amax_floor = float(
                dsa.get("fp8_indexer_k_amax_floor") or 0.0
            )
            self.dsa_fp8_indexer_q_amax_floor = float(
                dsa.get("fp8_indexer_q_amax_floor") or 0.0
            )
            self.indexer_ssmax_scaling = bool(dsa.get("ssmax_scaling", False))
            self.index_kv_dtype = "fp8" if self.dsa_fp8_indexer else "bf16"
            sharing_str = dsa.get("sharing")
            if sharing_str is not None:
                sublayer_sharing = _expand_ml5_layer_pattern(
                    sharing_str.split(","), len(pattern)
                )
                block_sharing = [
                    mode
                    for mode, ch in zip(sublayer_sharing, pattern)
                    if ch in "M*"
                ]
                try:
                    self.index_topk_pattern = [
                        {"full": "F", "shared": "S", "off": "D"}[mode]
                        for mode in block_sharing
                    ]
                except KeyError as exc:
                    raise ValueError(
                        f"Unsupported dsa.sharing mode {exc.args[0]!r}"
                    ) from exc
            else:
                self.index_topk_pattern = [
                    "F" if lt == "full_attention" else "D" for lt in layer_types
                ]

        self.layer_specs = get_ml5_layer_specs(self)

        # MTP draft config (get_mistral_large_5_mtp_config).
        self.mtp_config = None
        self.mtp: MTPConfig | None = None
        mtp = p.get("mtp")
        if isinstance(mtp, dict) and mtp:
            if mtp.get("dspark") is not None:
                raise ValueError(
                    "Mistral Large 5 MTP requires a sequential `mtp` block in params.json"
                )
            if mtp.get("index_share_for_mtp_iteration", False):
                raise NotImplementedError(
                    "Mistral Large 5 MTP does not support index_share_for_mtp_iteration"
                )
            self.mtp_config = dict(mtp)
            norm_strategy = str(mtp.get("norm_strategy", "eagle"))
            if norm_strategy not in ("eagle", "megatron"):
                raise NotImplementedError(
                    f"Mistral Large 5 MTP does not support norm_strategy={norm_strategy!r}"
                )
            n_layers = int(mtp["n_layers"])
            depth = int(mtp["depth"])
            is_moe = bool(mtp.get("is_moe", False))
            index_topk = index_n_heads = index_head_dim = None
            indexer_norm_eps = 1e-6
            dsa_fp8_indexer = None
            dsa_fp8_kv_cache = None
            index_kv_dtype = None
            index_topk_pattern = None
            mtp_dsa = mtp.get("dsa")
            if isinstance(mtp_dsa, dict) and mtp_dsa.get("topk"):
                if mtp_dsa.get("sharing") is not None:
                    raise ValueError(
                        "Invalid mtp.dsa draft config: mtp.dsa.sharing is not supported"
                    )
                index_topk = int(mtp_dsa["topk"])
                index_n_heads = int(mtp_dsa["n_heads"])
                index_head_dim = int(mtp_dsa["head_dim"])
                indexer_norm_eps = float(mtp_dsa.get("norm_eps", 1e-6))
                dsa_fp8_indexer = bool(mtp_dsa.get("fp8_indexer", True))
                index_kv_dtype = "fp8" if dsa_fp8_indexer else "bf16"
                index_topk_pattern = ["F"] * n_layers
                if "fp8_kv_cache" in mtp_dsa:
                    dsa_fp8_kv_cache = bool(mtp_dsa.get("fp8_kv_cache"))
            self.mtp = MTPConfig(
                num_hidden_layers=n_layers,
                depth=depth,
                is_moe=is_moe,
                layer_types=["full_attention"] * n_layers,
                ffn_layer_types=["moe" if is_moe else "dense"] * n_layers,
                index_topk_pattern=index_topk_pattern,
                norm_strategy=norm_strategy,
                latent_moe_shortcut=bool(mtp.get("shortcut_moe", False)),
                index_topk=index_topk,
                index_n_heads=index_n_heads,
                index_head_dim=index_head_dim,
                indexer_norm_eps=indexer_norm_eps,
                dsa_fp8_indexer=dsa_fp8_indexer,
                dsa_fp8_kv_cache=dsa_fp8_kv_cache,
                index_kv_dtype=index_kv_dtype,
            )


# ================================ safetensors ================================

class SafeTensors:
    """Read every tensor of a consolidated checkpoint in place, lazily.

    Supports a single .safetensors file or a directory with model.safetensors.index.json
    (index files first, then any other .safetensors adding unseen names), following
    tools/mm3/st.py's reader.  BF16/F32/F16/F64 are decoded to float64 exactly; uint8
    payloads are read raw for MXFP4 experts.
    """

    def __init__(self, directory: pathlib.Path):
        self.dir = pathlib.Path(directory)
        index_path = self.dir / "model.safetensors.index.json"
        files: list[str]
        if index_path.exists():
            index = json.loads(index_path.read_text())
            weight_map = index.get("weight_map", index)
            primary = sorted(set(weight_map.values()))
            others = sorted(
                p.name for p in self.dir.glob("*.safetensors")
                if p.name not in primary
            )
            files = primary + others
        else:
            files = sorted(p.name for p in self.dir.glob("*.safetensors"))
        if not files:
            raise FileNotFoundError(f"no .safetensors files in {self.dir}")
        self.files: list[str] = []
        self.t: dict[str, tuple] = {}
        self.mm: dict[str, np.memmap] = {}
        for fn in files:
            path = self.dir / fn
            with path.open("rb") as f:
                header_len = struct.unpack("<Q", f.read(8))[0]
                header = json.loads(f.read(header_len))
            base = 8 + header_len
            self.files.append(fn)
            for name, info in header.items():
                if name == "__metadata__" or name in self.t:
                    continue
                start, end = info["data_offsets"]
                self.t[name] = (
                    fn,
                    info["dtype"],
                    tuple(info["shape"]),
                    base + start,
                    end - start,
                )
            self.mm[fn] = np.memmap(path, dtype=np.uint8, mode="r")

    def has(self, name: str) -> bool:
        return name in self.t

    def shape(self, name: str) -> tuple:
        return self.t[name][2]

    def dtype(self, name: str) -> str:
        return self.t[name][1]

    def raw(self, name: str) -> np.ndarray:
        fn, _, _, off, nbytes = self.t[name]
        return self.mm[fn][off:off + nbytes]

    @staticmethod
    def _bytes_to_f64(raw: np.ndarray, dtype: str, shape: tuple) -> np.ndarray:
        if dtype == "F64":
            a = raw.view("<f8").astype(F64)
        elif dtype == "F32":
            a = raw.view("<f4").astype(F64)
        elif dtype == "F16":
            a = raw.view("<f2").astype(F64)
        elif dtype == "BF16":
            a = (raw.view("<u2").astype(np.uint32) << 16).view(np.float32)
            a = a.astype(F64)
        else:
            raise ValueError(f"dtype {dtype} is not a float tensor")
        return a.reshape(shape)

    def f64(self, name: str) -> np.ndarray:
        """The tensor as a float64 copy, shaped as stored (exact for BF16/F32/F16/F64)."""
        _, dtype, shape, _, _ = self.t[name]
        return self._bytes_to_f64(self.raw(name), dtype, shape)

    def f32(self, name: str) -> np.ndarray:
        return self.f64(name).astype(F32)

    def _row_nbytes(self, name: str) -> int:
        _, dtype, shape, _, _ = self.t[name]
        if dtype not in DTYPE_BYTES:
            raise ValueError(f"unknown dtype {dtype} for {name}")
        inner = int(np.prod(shape[1:])) if len(shape) > 1 else 1
        return inner * DTYPE_BYTES[dtype]

    def f64_rows(self, name: str, rows: np.ndarray) -> np.ndarray:
        """Float64 rows `rows` of a rank>=1 tensor without decoding the whole tensor."""
        _, dtype, shape, off, _ = self.t[name]
        fn = self.t[name][0]
        rows = np.asarray(rows, dtype=np.int64)
        row_nbytes = self._row_nbytes(name)
        base = self.mm[fn]
        parts = []
        for r in rows:
            start = off + int(r) * row_nbytes
            parts.append(np.asarray(base[start:start + row_nbytes]))
        raw = np.concatenate(parts) if parts else np.zeros(0, dtype=np.uint8)
        return self._bytes_to_f64(raw, dtype, (len(rows),) + tuple(shape[1:]))

    def f64_range(self, name: str, start: int, end: int) -> np.ndarray:
        """Float64 rows [start, end) of a rank>=1 tensor in one contiguous read."""
        _, dtype, shape, off, _ = self.t[name]
        fn = self.t[name][0]
        row_nbytes = self._row_nbytes(name)
        base = self.mm[fn]
        raw = np.asarray(base[off + start * row_nbytes: off + end * row_nbytes])
        return self._bytes_to_f64(raw, dtype, (end - start,) + tuple(shape[1:]))


# ================================ float64 primitives ================================

def sigmoid(x: np.ndarray) -> np.ndarray:
    """Numerically stable sigmoid (no overflow, keeps small tails like PyTorch)."""
    x = np.asarray(x, dtype=F64)
    e = np.exp(-np.abs(x))
    return np.where(x >= 0.0, 1.0 / (1.0 + e), e / (1.0 + e))


def silu(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=F64)
    return x * sigmoid(x)


def softplus(x: np.ndarray) -> np.ndarray:
    """PyTorch F.softplus: log(1 + exp(x)) with the linear branch above 20."""
    x = np.asarray(x, dtype=F64)
    return np.where(x > 20.0, x, np.log1p(np.exp(np.minimum(x, 20.0))))


def rms_norm(x: np.ndarray, weight: np.ndarray | None, eps: float) -> np.ndarray:
    """RMSNorm over the feature axis (axis 0); weight broadcasts over trailing axes."""
    x = np.asarray(x, dtype=F64)
    var = np.mean(x * x, axis=0, keepdims=True)
    y = x / np.sqrt(var + eps)
    if weight is not None:
        w = np.asarray(weight, dtype=F64)
        y = y * w.reshape((-1,) + (1,) * (x.ndim - 1))
    return y


def layer_norm(x: np.ndarray, weight: np.ndarray | None, bias: np.ndarray | None,
               eps: float) -> np.ndarray:
    """LayerNorm over the feature axis (axis 0), mean-centered, with optional bias."""
    x = np.asarray(x, dtype=F64)
    mu = np.mean(x, axis=0, keepdims=True)
    var = np.mean((x - mu) ** 2, axis=0, keepdims=True)
    y = (x - mu) / np.sqrt(var + eps)
    if weight is not None:
        w = np.asarray(weight, dtype=F64)
        y = y * w.reshape((-1,) + (1,) * (x.ndim - 1))
    if bias is not None:
        b = np.asarray(bias, dtype=F64)
        y = y + b.reshape((-1,) + (1,) * (x.ndim - 1))
    return y


def clamped_relu2(x: np.ndarray, scale: float) -> np.ndarray:
    """relu(scale * tanh(x / scale))^2 (dense and MoE MLP activation)."""
    x = np.asarray(x, dtype=F64)
    clamped = scale * np.tanh(x / scale)
    relu = np.maximum(clamped, 0.0)
    return relu * relu


def l2_norm_rows(x: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    """FLA l2norm_fwd: x / sqrt(sum(x^2) + eps) over the last axis."""
    x = np.asarray(x, dtype=F64)
    return x / np.sqrt(np.sum(x * x, axis=-1, keepdims=True) + eps)


def causal_conv_silu(x: np.ndarray, weight: np.ndarray) -> np.ndarray:
    """Depthwise causal conv over feature rows (C, T), zero history, then SiLU.

    weight is (C, K), taps oldest first: out[c,t] = sum_j weight[c,j] * x[c,t-(K-1)+j],
    the last tap j=K-1 being the current token.  Matches vLLM causal_conv1d_fn.
    """
    x = np.asarray(x, dtype=F64)
    weight = np.asarray(weight, dtype=F64)
    C, T = x.shape
    K = weight.shape[1]
    if weight.shape[0] != C:
        raise ValueError(f"conv weight rows {weight.shape[0]} != channels {C}")
    xp = np.concatenate([np.zeros((C, K - 1), dtype=F64), x], axis=1)
    out = np.zeros((C, T), dtype=F64)
    for j in range(K):
        out += weight[:, j:j + 1] * xp[:, j:j + T]
    return silu(out)


def rms_norm_gated(x: np.ndarray, gate: np.ndarray | None, weight: np.ndarray,
                   group_size: int, eps: float,
                   norm_before_gate: bool = False) -> np.ndarray:
    """RMSNormGated (vLLM layernorm.py) over feature rows (F, T).

    norm_before_gate=False: x = x * silu(gate); reshape groups of group_size along the
    feature axis; per-group RMS; multiply weight.
    """
    x = np.asarray(x, dtype=F64)
    if gate is not None:
        gate = np.asarray(gate, dtype=F64)
        if not norm_before_gate:
            x = x * silu(gate)
    F, T = x.shape
    if F % group_size != 0:
        raise ValueError(f"feature dim {F} is not divisible by group_size {group_size}")
    xg = x.reshape(F // group_size, group_size, T)
    var = np.mean(xg * xg, axis=1, keepdims=True)
    y = (xg / np.sqrt(var + eps)).reshape(F, T)
    y = y * np.asarray(weight, dtype=F64)[:, None]
    if gate is not None and norm_before_gate:
        y = y * silu(gate)
    return y


def sigmoid_bias_topk(logits: np.ndarray, router_biases: np.ndarray | None,
                      topk: int, routed_scale: float,
                      bias_space: str) -> tuple[np.ndarray, np.ndarray]:
    """ML5 sigmoid routing with load-balancing bias.

    logits: (T, E) router logits.  scores = sigmoid(logits); selection keys are
    scores + bias (bias_space="score") or logits + bias ("logit"), with NaN keys treated as
    +inf; top-k breaks ties toward the lower expert id.  Weights are the unbiased selected
    sigmoid scores, divided by their sum and multiplied by routed_scale.
    Returns (topk_weights (T, K), topk_ids (T, K) int32).
    """
    logits = np.asarray(logits, dtype=F64)
    if logits.ndim != 2:
        raise ValueError(f"router logits must be (T, E), got {logits.shape}")
    T, E = logits.shape
    if not 0 < topk <= E:
        raise ValueError(f"topk={topk} for {E} experts")
    scores = sigmoid(logits)
    if router_biases is not None:
        bias = np.asarray(router_biases, dtype=F64)
        if bias.shape != (E,):
            raise ValueError(f"router_biases shape {bias.shape} != ({E},)")
        keys = logits + bias[None, :] if bias_space == "logit" else scores + bias[None, :]
    else:
        keys = scores
    keys = np.where(np.isnan(keys), np.inf, keys)
    ids = np.empty((T, topk), dtype=np.int32)
    weights = np.empty((T, topk), dtype=F64)
    for t in range(T):
        # Stable descending sort: equal keys keep ascending expert id (lower id first).
        order = np.argsort(-keys[t], kind="stable")[:topk]
        ids[t] = order.astype(np.int32)
        w = scores[t, order]
        weights[t] = w / w.sum() * routed_scale
    return weights, ids


def gdp_delta_rule(q: np.ndarray, k: np.ndarray, v: np.ndarray, g: np.ndarray,
                   beta: np.ndarray, scale: float | None = None,
                   l2norm_eps: float = 1e-6) -> np.ndarray:
    """GDP's Householder gated delta rule, teacher-forced.

    q: (H, T, K) queries; k: (H, P, T, K) P Householder keys per token;
    v: (H, P, T, V); g: (H, T) per-token log decay; beta: (H, P, T) update strengths.
    State S is (H, V, K), starting at zero.  Per token: decay S *= exp(g_t) once, then P
    Householder steps u = S @ k_p; S += beta_p * (v_p - u) outer k_p; only the last step
    reads S with q.  q and k are l2-normalized inside the kernel (eps 1e-6) and q scaled by
    K**-0.5.  Returns o: (H, T, V).
    """
    q = np.asarray(q, dtype=F64)
    k = np.asarray(k, dtype=F64)
    v = np.asarray(v, dtype=F64)
    g = np.asarray(g, dtype=F64)
    beta = np.asarray(beta, dtype=F64)
    H, P, T, K = k.shape
    V = v.shape[-1]
    if q.shape != (H, T, K) or v.shape != (H, P, T, V):
        raise ValueError("gdp_delta_rule shape mismatch")
    if g.shape != (H, T) or beta.shape != (H, P, T):
        raise ValueError("gdp_delta_rule g/beta shape mismatch")
    if scale is None:
        scale = K ** -0.5
    qn = l2_norm_rows(q, l2norm_eps) * scale
    kn = l2_norm_rows(k, l2norm_eps)
    state = np.zeros((H, V, K), dtype=F64)
    out = np.zeros((H, T, V), dtype=F64)
    for t in range(T):
        state = state * np.exp(g[:, t])[:, None, None]
        for p in range(P):
            kp = kn[:, p, t, :]
            vp = v[:, p, t, :]
            bp = beta[:, p, t]
            pred = np.einsum("hvk,hk->hv", state, kp)
            state = state + (bp[:, None, None]
                             * (vp - pred)[:, :, None]
                             * kp[:, None, :])
        out[:, t, :] = np.einsum("hvk,hk->hv", state, qn[:, t, :])
    return out


# ================================ MXFP4 ================================

def dequantize_mxfp4(raw: np.ndarray, scale: np.ndarray) -> np.ndarray:
    """Dequantize packed MXFP4 weights to float64.

    raw: uint8 [... , K//2], two E2M1 values per byte, the EVEN element in the low nibble.
    scale: uint8 [... , K//32], one E8M0 exponent per 32 elements; its float32 value is
    bits(u8) << 23 (127 -> 1.0, 128 -> 2.0), matching vLLM's serving dequantizer.
    Returns float64 [... , K].
    """
    raw = np.asarray(raw, dtype=np.uint8)
    scale = np.asarray(scale, dtype=np.uint8)
    if raw.ndim < 1 or raw.shape[-1] == 0:
        raise ValueError("raw MXFP4 tensor must have a non-empty last axis")
    K = raw.shape[-1] * 2
    if K % 32 != 0:
        raise ValueError(f"MXFP4 unpacked width {K} is not divisible by 32")
    expected_scale = raw.shape[:-1] + (K // 32,)
    if scale.shape != expected_scale:
        raise ValueError(
            f"MXFP4 scale shape {scale.shape} != expected {expected_scale} "
            f"for packed shape {raw.shape}"
        )
    codes = np.empty(raw.shape[:-1] + (K,), dtype=np.uint8)
    codes[..., 0::2] = raw & 0x0F
    codes[..., 1::2] = (raw >> 4) & 0x0F
    values = E2M1_VALUES[codes]
    scale_f32 = (scale.astype(np.uint32) << 23).view(np.float32).astype(F64)
    return (values.reshape(raw.shape[:-1] + (K // 32, 32)) * scale_f32[..., None]).reshape(
        raw.shape[:-1] + (K,)
    )


# ================================ weight-name mapping ================================

_SUBLAYER_WEIGHT = re.compile(r"^layers\.(\d+)\.(.+)$")
_MTP_LAYER_WEIGHT = re.compile(r"^mtp_layers\.(\d+)\.(.+)$")
_CONNECTION_LOGIT = re.compile(
    r"^(attention|ffn|shortcut_moe)"
    r"(?:_connection\.(?:reader\.|writer\.|writer\.discount\.)|_reader\.)"
    r"(read|write|retention)_logit$"
)
_VISION_ONLY_PREFIXES = (
    "mm_embeddings.vision_encoder.",
    "mm_embeddings.patch_merger.",
    "mm_embeddings.pre_mm_projector_norm.",
    "mm_embeddings.vision_language_projection.",
    "vision_encoder.",
    "patch_merger.",
    "pre_mm_projector_norm.",
    "vision_language_adapter.",
)


def _map_ml5_layer_subname(rest: str) -> str:
    """Map a consolidated per-sublayer parameter path to ML5-native names."""
    conn_match = _CONNECTION_LOGIT.match(rest)
    if conn_match is not None:
        branch, kind = conn_match.groups()
        if branch == "attention":
            return f"attention_wide_residual.{kind}_logit"
        if branch == "ffn":
            return f"ffn_wide_residual.{kind}_logit"
        return f"mlp.shortcut_wide_residual.{kind}_logit"
    if rest.startswith("attention_norm."):
        return "input_layernorm." + rest.removeprefix("attention_norm.")
    if rest.startswith("ffn_norm."):
        return "post_attention_layernorm." + rest.removeprefix("ffn_norm.")
    if rest.startswith("shortcut_moe_pre_norm."):
        return "mlp.shortcut_norm." + rest.removeprefix("shortcut_moe_pre_norm.")
    if rest == "attention.decay.A_log":
        return "self_attn.A_log"
    if rest == "attention.decay.dt_bias":
        return "self_attn.dt_bias"
    if rest.startswith("attention.wo."):
        return "self_attn.o_proj." + rest.removeprefix("attention.wo.")
    if rest.startswith("attention."):
        return "self_attn." + rest.removeprefix("attention.")
    if rest.startswith("ffn.ffn."):
        return "mlp." + rest.removeprefix("ffn.ffn.")
    if rest.startswith("feed_forward."):
        return "mlp." + rest.removeprefix("feed_forward.")
    if rest.startswith((
        "gate.",
        "router_biases",
        "routed_expert_",
        "shared_experts.",
        "experts.",
    )):
        return f"mlp.{rest}"
    return rest


def map_ml5_weight_name(name: str, sublayer_blocks: list[int]) -> str | None:
    """Map a consolidated ML5 trunk weight name to native names (None if skipped)."""
    if name.startswith("mtp_") or ".image_tokens_fake_quantizer" in name:
        return None
    if name.startswith(_VISION_ONLY_PREFIXES):
        return None
    if name in ("tok_embeddings.weight", "mm_embeddings.tok_embeddings.weight"):
        return "model.embed_tokens.weight"
    if name == "norm.weight":
        return "model.norm.weight"
    if name == "output.weight":
        return "lm_head.weight"
    if name == "wide_residual_readout.read_logit":
        return "model.wide_residual_readout.read_logit"
    match = _SUBLAYER_WEIGHT.match(name)
    if match is not None:
        sublayer_idx = int(match.group(1))
        if sublayer_idx >= len(sublayer_blocks):
            raise ValueError(
                f"Sublayer index {sublayer_idx} in {name!r} exceeds pattern "
                f"length {len(sublayer_blocks)}"
            )
        block_idx = sublayer_blocks[sublayer_idx]
        mapped_rest = _map_ml5_layer_subname(match.group(2))
        return f"model.layers.{block_idx}.{mapped_rest}"
    return name


def map_ml5_mtp_weight_name(raw_name: str, layer_offset: int,
                            *, latent_moe_shortcut: bool) -> str | None:
    """Map a consolidated mtp_* weight name (None if not an MTP weight)."""
    if not raw_name.startswith("mtp_"):
        return None
    if ".shortcut_moe_" in raw_name and not latent_moe_shortcut:
        raise ValueError(
            f"The MTP head has {raw_name}: it was trained with shortcut MoE, "
            "but params.json does not set mtp.shortcut_moe: true."
        )
    if raw_name.startswith("mtp_linear."):
        return "model.eagle_linear." + raw_name.removeprefix("mtp_linear.")
    if raw_name.startswith("mtp_norm."):
        return "model.norm." + raw_name.removeprefix("mtp_norm.")
    if raw_name.startswith("mtp_norm_e."):
        return "model.norm_e." + raw_name.removeprefix("mtp_norm_e.")
    if raw_name.startswith("mtp_norm_h."):
        return "model.norm_h." + raw_name.removeprefix("mtp_norm_h.")
    match = _MTP_LAYER_WEIGHT.match(raw_name)
    if match is None:
        return None
    layer_idx = layer_offset + int(match.group(1))
    subname = _map_ml5_layer_subname(match.group(2))
    return f"model.layers.{layer_idx}.{subname}"


# ================================ the reference model ================================

class NemoChonk:
    """NemoChonk reference forward pass over a consolidated checkpoint directory."""

    def __init__(self, model_dir: str | pathlib.Path):
        self.dir = pathlib.Path(model_dir).expanduser()
        self.params = json.loads((self.dir / "params.json").read_text())
        self.cfg = NemoChonkConfig(self.params)
        self.st = SafeTensors(self.dir)
        self.dumps: dict[str, np.ndarray] = {}
        self._small_cache: dict[str, np.ndarray] = {}
        self._last_topk: np.ndarray | None = None
        self.h_nextn: np.ndarray | None = None

        # Consolidated raw name -> canonical (block/layer, subname) maps.  Scanning the header
        # map handles both trunk FFs under their FFN sublayer index (dense) and MoE weights
        # stored under the mixer sublayer index, exactly like upstream map_ml5_weight_name.
        self._trunk: dict[tuple[int, str], str] = {}
        self._mtp: dict[tuple[int, str], str] = {}
        sub_blocks = self.cfg.blocks_of_sublayers
        for name in sorted(self.st.t):
            if name.startswith("mtp_layers."):
                m = _MTP_LAYER_WEIGHT.match(name)
                if m is None:
                    continue
                key = (int(m.group(1)), _map_ml5_layer_subname(m.group(2)))
                if key in self._mtp and self._mtp[key] != name:
                    raise ValueError(
                        f"Duplicate MTP weight for {key}: {self._mtp[key]!r} and {name!r}"
                    )
                self._mtp[key] = name
                continue
            m = _SUBLAYER_WEIGHT.match(name)
            if m is None:
                continue
            sublayer_idx = int(m.group(1))
            if sublayer_idx >= len(sub_blocks):
                raise ValueError(
                    f"Sublayer index {sublayer_idx} in {name!r} exceeds pattern "
                    f"length {len(sub_blocks)}"
                )
            block = sub_blocks[sublayer_idx]
            key = (block, _map_ml5_layer_subname(m.group(2)))
            if key in self._trunk and self._trunk[key] != name:
                raise ValueError(
                    f"Duplicate trunk weight for block {block} {key[1]!r}: "
                    f"{self._trunk[key]!r} and {name!r}"
                )
            self._trunk[key] = name

    # ---- cb ----
    def cb(self, name: str, x: np.ndarray, il: int = -1, prefix: str = "") -> None:
        key = f"{prefix}{name}-{il}" if il >= 0 else f"{prefix}{name}"
        self.dumps[key] = np.array(x, dtype=F32, copy=True)

    def cb_raw(self, name: str, x: np.ndarray, il: int = -1, prefix: str = "") -> None:
        key = f"{prefix}{name}-{il}" if il >= 0 else f"{prefix}{name}"
        self.dumps[key] = np.array(x, copy=True)

    # ---- weights ----
    def _tensor(self, name: str) -> np.ndarray:
        small = name in self._small_cache
        if small:
            return self._small_cache[name]
        a = self.st.f64(name)
        if a.size <= 65536 and a.dtype == F64:
            self._small_cache[name] = a
        return a

    def w_block(self, il: int, subname: str) -> np.ndarray:
        key = (il, subname)
        if key not in self._trunk:
            raise KeyError(f"missing weight layers<{il}>.{subname} in {self.dir}")
        return self._tensor(self._trunk[key])

    def w_mtp(self, il: int, subname: str) -> np.ndarray:
        key = (il, subname)
        if key not in self._mtp:
            raise KeyError(f"missing weight mtp_layers.{il}.{subname} in {self.dir}")
        return self._tensor(self._mtp[key])

    def _top_name(self, *candidates: str) -> str | None:
        for name in candidates:
            if self.st.has(name):
                return name
        return None

    def _embed_name(self) -> str:
        name = self._top_name("tok_embeddings.weight", "mm_embeddings.tok_embeddings.weight")
        if name is None:
            raise KeyError(f"missing tok_embeddings.weight in {self.dir}")
        return name

    def _output_name(self) -> str:
        name = self._top_name("output.weight")
        if name is None:
            if self.cfg.tied_embeddings:
                return self._embed_name()
            raise KeyError(f"missing output.weight in {self.dir}")
        return name

    def _embed(self, tokens: np.ndarray) -> np.ndarray:
        """Token embedding as (hidden, T), reading only the selected rows."""
        rows = self.st.f64_rows(self._embed_name(), tokens)   # (T, hidden)
        return np.ascontiguousarray(rows.T, dtype=F64)

    def _output_logits(self, hidden: np.ndarray) -> np.ndarray:
        """output.weight @ hidden, streamed in vocab chunks so the full head is never decoded."""
        name = self._output_name()
        V = self.cfg.vocab_size
        if self.st.shape(name)[0] < V:
            raise ValueError(f"{name} has {self.st.shape(name)[0]} rows, config vocab_size={V}")
        T = hidden.shape[1]
        out = np.empty((V, T), dtype=F64)
        chunk = 8192
        for start in range(0, V, chunk):
            end = min(V, start + chunk)
            w = self.st.f64_range(name, start, end)
            out[start:end] = w @ hidden
        return out

    def _expert_matrix(self, owners: dict[tuple[int, str], str], owner: int,
                       expert: int, proj: str) -> np.ndarray:
        wkey = (owner, f"mlp.experts.{expert}.{proj}.weight")
        if wkey not in owners:
            raise KeyError(
                f"missing routed expert weight mlp.experts.{expert}.{proj}.weight "
                f"(owner {owner})"
            )
        wname = owners[wkey]
        dtype = self.st.dtype(wname)
        if dtype == "U8":
            skey = (owner, f"mlp.experts.{expert}.{proj}.weight_scale")
            if skey not in owners:
                raise ValueError(
                    f"packed MXFP4 expert {wname!r} is missing its weight_scale tensor"
                )
            sname = owners[skey]
            raw = self.st.raw(wname).reshape(self.st.shape(wname))
            scale = self.st.raw(sname).reshape(self.st.shape(sname))
            return dequantize_mxfp4(raw, scale)
        return self._tensor(wname)

    # ---- wide residual ----
    @staticmethod
    def _wide_read(streams: np.ndarray, read_logit: np.ndarray) -> np.ndarray:
        factors = sigmoid(read_logit)
        return np.tensordot(factors, streams, axes=(0, 0))

    def _wide_write(self, streams: np.ndarray, write_logit: np.ndarray,
                    retention_logit: np.ndarray, update: np.ndarray) -> np.ndarray:
        write = 2.0 * sigmoid(write_logit)
        retention = 1.0 - self.cfg.wide_residual_max_forget * sigmoid(-retention_logit)
        return (streams * retention[:, None, None]
                + update[None, :, :] * write[:, None, None])

    # ---- GDP ----
    def gdp_forward(self, normed: np.ndarray, il: int) -> np.ndarray:
        """Gated DeltaProduct mixer from features-first normed mixer input (H, T)."""
        c = self.cfg
        H, T = normed.shape
        if H != c.hidden_size:
            raise ValueError(f"GDP input features {H} != hidden_size {c.hidden_size}")
        hk = c.linear_num_key_heads
        hv = c.linear_num_value_heads
        hh = c.linear_num_householder
        dk = c.linear_key_head_dim
        dv = c.linear_value_head_dim
        q_dim = hk * dk
        k_dim = hk * hh * dk
        v_dim = hv * hh * dv
        out_dim = hv * dv

        qkv_parts = []
        for name in ("self_attn.wq.weight", "self_attn.wk.weight", "self_attn.wv.weight"):
            w = self.w_block(il, name)
            qkv_parts.append(w @ normed)
        mixed = np.concatenate(qkv_parts, axis=0)                     # (q+k+v, T)
        self.cb("gdp_mixed", mixed, il)
        gate = self.w_block(il, "self_attn.wo_gate.weight") @ normed  # (out_dim, T)
        self.cb("gdp_gate", gate, il)

        conv_w = np.concatenate([
            self.w_block(il, "self_attn.q_conv1d.weight"),
            self.w_block(il, "self_attn.k_conv1d.weight"),
            self.w_block(il, "self_attn.v_conv1d.weight"),
        ], axis=0)
        conv = causal_conv_silu(mixed, conv_w)
        self.cb("gdp_conv", conv, il)
        q_flat = conv[:q_dim]
        k_flat = conv[q_dim:q_dim + k_dim]
        v_flat = conv[q_dim + k_dim:q_dim + k_dim + v_dim]

        q = q_flat.reshape(hk, dk, T).transpose(0, 2, 1)              # (hk, T, dk)
        k = k_flat.reshape(hk, hh, dk, T).transpose(0, 1, 3, 2)       # (hk, hh, T, dk)
        v = v_flat.reshape(hv, hh, dv, T).transpose(0, 1, 3, 2)       # (hv, hh, T, dv)
        if hk != hv:
            raise ValueError("GDP requires n_qk_heads == n_v_heads")

        decay_logits = self.w_block(il, "self_attn.w_decay.weight") @ normed  # (hv, T)
        beta_logits = self.w_block(il, "self_attn.w_beta.weight") @ normed    # (hv*hh, T)
        beta_logits = beta_logits.reshape(hv, hh, T)
        a_log = self.w_block(il, "self_attn.A_log")
        dt_bias = self.w_block(il, "self_attn.dt_bias")
        g = -np.exp(a_log)[:, None] * softplus(decay_logits + dt_bias[:, None])
        if c.linear_decay_lower_bound is not None:
            g = np.maximum(g, c.linear_decay_lower_bound)
        beta = sigmoid(beta_logits)
        self.cb("gdp_g", g, il)
        self.cb("gdp_beta", beta, il)

        o = gdp_delta_rule(q, k, v, g, beta, scale=dk ** -0.5, l2norm_eps=1e-6)
        # (hv, T, dv) -> features-first head-major (hv*dv, T)
        o_flat = np.ascontiguousarray(o.transpose(0, 2, 1)).reshape(out_dim, T)
        o_normed = rms_norm_gated(
            o_flat, gate, self.w_block(il, "self_attn.o_norm.weight"),
            group_size=dv, eps=c.norm_eps, norm_before_gate=False,
        )
        self.cb("gdp_o_normed", o_normed, il)
        out = self.w_block(il, "self_attn.o_proj.weight") @ o_normed
        return out

    # ---- DSA indexer ----
    def _indexer_topk(self, hidden: np.ndarray, wget, il: int,
                      topk: int, n_heads: int, head_dim: int, eps: float,
                      prefix: str = "") -> np.ndarray:
        """Lightning indexer: causal top-k indices into a (T, topk) int32 buffer (-1 padded)."""
        H, T = hidden.shape
        q_in = layer_norm(
            hidden,
            wget("self_attn.indexer.q_input_norm.weight"),
            wget("self_attn.indexer.q_input_norm.bias"),
            eps,
        )
        self.cb("indexer_q_norm", q_in, il, prefix)
        q_flat = wget("self_attn.indexer.wq_b.weight") @ q_in          # (nh*D, T)
        q = q_flat.reshape(n_heads, head_dim, T).transpose(0, 2, 1)    # (nh, T, D)
        # k and weights read the UNNORMED indexer input hidden.
        k = wget("self_attn.indexer.wk.weight") @ hidden               # (D, T)
        weights_raw = wget("self_attn.indexer.weights_proj.weight") @ hidden  # (nh, T)
        k = layer_norm(
            k,
            wget("self_attn.indexer.k_norm.weight"),
            wget("self_attn.indexer.k_norm.bias"),
            eps,
        )
        weights_scale = head_dim ** -0.5 * n_heads ** -0.5
        weights = weights_raw * weights_scale                          # (nh, T)
        dots = np.einsum("htd,dn->htn", q, k)                          # (nh, T, T)
        logits = np.einsum("ht,htn->tn", weights, np.maximum(dots, 0.0))  # (T, T)
        causal = np.tril(np.ones((T, T), dtype=bool))
        masked_logits = np.where(causal, logits, -np.inf)
        self.cb("indexer_q", q_flat, il, prefix)
        self.cb("indexer_k", k, il, prefix)
        self.cb("indexer_weights", weights, il, prefix)
        self.cb("indexer_logits", masked_logits, il, prefix)
        if topk <= 0:
            raise ValueError(f"index_topk must be positive, got {topk}")
        buf = np.full((T, topk), -1, dtype=np.int32)
        for t in range(T):
            row = logits[t, :t + 1]
            kk = min(topk, t + 1)
            order = np.argsort(-row, kind="stable")[:kk]
            buf[t, :kk] = order.astype(np.int32)
        self.cb_raw("indexer_topk", buf, il, prefix)
        return buf

    # ---- sparse MQA / DSA full attention ----
    def _sparse_mqa(self, normed: np.ndarray, wget, il: int, mode: str,
                    index_cfg: tuple[int, int, int, float] | None,
                    last_topk: np.ndarray | None,
                    prefix: str = "") -> tuple[np.ndarray, np.ndarray | None]:
        """Sparse MQA full attention. mode F computes top-k, S reuses last_topk, D is dense causal."""
        c = self.cfg
        H, T = normed.shape
        n_heads = c.n_heads
        head_dim = c.head_dim
        v_dim = int(c.v_head_dim or head_dim)
        n_kv = c.n_kv_heads
        if n_kv != 1:
            raise NotImplementedError("sparse MQA requires one KV head")
        q_flat = wget("self_attn.wq.weight") @ normed                 # (nh*D, T)
        k_flat = wget("self_attn.wk.weight") @ normed                 # (D, T)
        v_flat = wget("self_attn.wv.weight") @ normed                 # (v_dim, T)
        q = q_flat.reshape(n_heads, head_dim, T).transpose(0, 2, 1)   # (nh, T, D)
        k = k_flat.reshape(1, head_dim, T).transpose(0, 2, 1)         # (1, T, D)
        v = v_flat.reshape(1, v_dim, T).transpose(0, 2, 1)            # (1, T, V)
        self.cb("sparse_q", q_flat, il, prefix)
        self.cb("sparse_k", k_flat, il, prefix)
        self.cb("sparse_v", v_flat, il, prefix)

        topk_buf: np.ndarray | None = None
        if mode == "F":
            if index_cfg is None:
                raise ValueError("mode F requires DSA indexer configuration")
            topk_n, idx_heads, idx_dim, idx_eps = index_cfg
            topk_buf = self._indexer_topk(
                normed, wget, il, topk_n, idx_heads, idx_dim, idx_eps, prefix
            )
        elif mode == "S":
            if last_topk is None:
                raise ValueError(
                    f"layer {il}: index_topk_pattern S without a prior F layer in this forward"
                )
            if last_topk.shape[0] < T or last_topk.shape[1] < 1:
                raise ValueError(
                    f"layer {il}: shared top-k buffer shape {last_topk.shape} does not cover T={T}"
                )
            topk_buf = last_topk[:T]
        elif mode == "D":
            topk_buf = None
        else:
            raise ValueError(f"layer {il}: unknown index_topk_pattern mode {mode!r}")
        if topk_buf is not None:
            self.cb_raw("sparse_topk_used", topk_buf, il, prefix)

        scale = head_dim ** -0.5
        out = np.zeros((n_heads, T, v_dim), dtype=F64)
        k0 = k[0]
        v0 = v[0]
        for t in range(T):
            if mode == "D":
                idxs = np.arange(t + 1, dtype=np.int64)
            else:
                row = topk_buf[t]
                idxs = row[row >= 0].astype(np.int64)
                idxs = idxs[idxs < T]
            if idxs.size == 0:
                continue
            k_sel = k0[idxs]                       # (nsel, D)
            v_sel = v0[idxs]                       # (nsel, V)
            scores = (q[:, t, :] @ k_sel.T) * scale  # (nh, nsel)
            mx = scores.max(axis=1, keepdims=True)
            p = np.exp(scores - mx)
            p = p / p.sum(axis=1, keepdims=True)
            out[:, t, :] = p @ v_sel
        out_flat = np.ascontiguousarray(out.transpose(0, 2, 1)).reshape(
            n_heads * v_dim, T
        )
        self.cb("sparse_inner", out_flat, il, prefix)
        mixer_out = wget("self_attn.o_proj.weight") @ out_flat
        return mixer_out, (topk_buf if mode == "F" else None)

    # ---- FFNs ----
    def _dense_ffn(self, normed: np.ndarray, wget, il: int,
                   prefix: str = "") -> np.ndarray:
        h = wget("mlp.w1.weight") @ normed
        self.cb("ffn_pre_act", h, il, prefix)
        h = clamped_relu2(h, self.cfg.activation_tanh_clamp_scale)
        out = wget("mlp.w2.weight") @ h
        return out

    def _route(self, logits: np.ndarray, router_biases: np.ndarray | None,
               il: int, prefix: str = "") -> tuple[np.ndarray, np.ndarray]:
        """Returns (weights (K,T), ids (K,T)) for the configured scoring function."""
        c = self.cfg
        self.cb("router_logits", logits, il, prefix)         # (E, T), features first
        if c.scoring_func == "sigmoid":
            w_tk, ids_tk = sigmoid_bias_topk(
                logits.T, router_biases, c.num_experts_per_tok,
                c.routed_scaling_factor, c.router_bias_space,
            )
            self.cb("router_scores", sigmoid(logits), il, prefix)
        else:
            # Softmax fallback for non-NORMALIZED_SIGMOID renorm configs.  Real ML5 uses
            # sigmoid; keep this simple (no group masking) and documented.
            logits_t = logits.T
            probs = np.exp(logits_t - logits_t.max(axis=1, keepdims=True))
            probs = probs / probs.sum(axis=1, keepdims=True)
            keys = probs + router_biases[None, :] if router_biases is not None else probs
            T, topk = logits_t.shape[0], c.num_experts_per_tok
            ids_tk = np.empty((T, topk), dtype=np.int32)
            w_tk = np.empty((T, topk), dtype=F64)
            for t in range(T):
                order = np.argsort(-keys[t], kind="stable")[:topk]
                ids_tk[t] = order.astype(np.int32)
                w = probs[t, order]
                if c.norm_topk_prob:
                    w = w / w.sum()
                w_tk[t] = w * c.routed_scaling_factor
            self.cb("router_scores", probs.T, il, prefix)
        weights = np.ascontiguousarray(w_tk.T)                # (K, T)
        ids_arr = np.ascontiguousarray(ids_tk.T)              # (K, T)
        self.cb_raw("router_ids", ids_arr, il, prefix)
        self.cb("router_weights", weights, il, prefix)
        return weights, ids_arr

    def _moe(self, normed_ffn: np.ndarray, router_input: np.ndarray,
             down_proj_input: np.ndarray, wget, owners: dict[tuple[int, str], str],
             owner: int, il: int, prefix: str = "") -> tuple[np.ndarray, np.ndarray]:
        """Latent shortcut MoE; returns (routed_out (H,T), shared_out (H,T))."""
        c = self.cfg
        H, T = normed_ffn.shape
        gate_w = wget("mlp.gate.weight")                      # (E, H)
        logits = gate_w @ router_input                        # (E, T)
        biases = None
        if c.use_load_balancing_bias:
            biases = wget("mlp.router_biases")                # (E,)
        weights, ids = self._route(logits, biases, il, prefix)  # (K,T), (K,T)

        routed_latent = wget("mlp.routed_expert_down_proj.weight") @ down_proj_input
        latent = routed_latent.shape[0]
        routed_sum = np.zeros((latent, T), dtype=F64)
        for e in np.unique(ids):
            slot, tok = np.nonzero(ids == int(e))
            x = routed_latent[:, tok]
            w1 = self._expert_matrix(owners, owner, int(e), "w1")
            w2 = self._expert_matrix(owners, owner, int(e), "w2")
            h = w1 @ x
            h = clamped_relu2(h, c.activation_tanh_clamp_scale)
            y = w2 @ h
            w_e = weights[slot, tok]
            routed_sum[:, tok] += y * w_e[None, :]
        routed_norm = rms_norm(
            routed_sum, wget("mlp.routed_expert_norm.weight"), c.norm_eps
        )
        routed_out = wget("mlp.routed_expert_up_proj.weight") @ routed_norm

        if c.n_shared_experts > 0:
            shared_h = wget("mlp.shared_experts.w1.weight") @ normed_ffn
            shared_h = clamped_relu2(shared_h, c.activation_tanh_clamp_scale)
            shared_out = wget("mlp.shared_experts.w2.weight") @ shared_h
        else:
            shared_out = np.zeros((H, T), dtype=F64)
        self.cb("moe_routed", routed_out, il, prefix)
        self.cb("moe_shared", shared_out, il, prefix)
        return routed_out, shared_out

    # ---- trunk ----
    def block(self, streams: np.ndarray, il: int) -> np.ndarray:
        c = self.cfg
        spec = c.layer_specs[il]
        self.cb("streams_in", streams, il)

        attn_mix = self._wide_read(
            streams, self.w_block(il, "attention_wide_residual.read_logit")
        )
        normed = rms_norm(
            attn_mix, self.w_block(il, "input_layernorm.weight"), c.norm_eps
        )
        self.cb("attn_norm", normed, il)

        # MoE reads its shortcut from the PRE-attention streams.
        shortcut_norm = None
        if spec.is_moe:
            shortcut_mix = self._wide_read(
                streams, self.w_block(il, "mlp.shortcut_wide_residual.read_logit")
            )
            shortcut_norm = rms_norm(
                shortcut_mix, self.w_block(il, "mlp.shortcut_norm.weight"), c.norm_eps
            )
            self.cb("shortcut_norm", shortcut_norm, il)

        if spec.is_linear_attention:
            mixer_out = self.gdp_forward(normed, il)
        else:
            if spec.has_indexer:
                mode = "F"
            elif spec.use_sparse:
                mode = "S"
            else:
                mode = "D"
            index_cfg = None
            if c.index_topk is not None:
                index_cfg = (
                    c.index_topk, c.index_n_heads, c.index_head_dim, c.indexer_norm_eps
                )
            mixer_out, new_topk = self._sparse_mqa(
                normed, lambda sub: self.w_block(il, sub), il, mode,
                index_cfg, self._last_topk,
            )
            if mode == "F":
                self._last_topk = new_topk
        self.cb("mixer_out", mixer_out, il)

        streams_mid = self._wide_write(
            streams,
            self.w_block(il, "attention_wide_residual.write_logit"),
            self.w_block(il, "attention_wide_residual.retention_logit"),
            mixer_out,
        )
        self.cb("streams_mid", streams_mid, il)

        if spec.has_ffn:
            ffn_mix = self._wide_read(
                streams_mid, self.w_block(il, "ffn_wide_residual.read_logit")
            )
            normed_ffn = rms_norm(
                ffn_mix, self.w_block(il, "post_attention_layernorm.weight"), c.norm_eps
            )
            self.cb("ffn_norm", normed_ffn, il)
            if spec.is_moe:
                routed_out, shared_out = self._moe(
                    normed_ffn, shortcut_norm, shortcut_norm,
                    lambda sub: self.w_block(il, sub), self._trunk, il, il,
                )
                ffn_out = routed_out + shared_out
            else:
                ffn_out = self._dense_ffn(
                    normed_ffn, lambda sub: self.w_block(il, sub), il
                )
            self.cb("ffn_out", ffn_out, il)
            streams_out = self._wide_write(
                streams_mid,
                self.w_block(il, "ffn_wide_residual.write_logit"),
                self.w_block(il, "ffn_wide_residual.retention_logit"),
                ffn_out,
            )
        else:
            streams_out = streams_mid
        self.cb("streams_out", streams_out, il)
        return streams_out

    def forward(self, tokens) -> np.ndarray:
        """One teacher-forced pass over tokens; returns (vocab, T) float64 logits and keeps
        h_nextn = final normed hidden (hidden, T)."""
        c = self.cfg
        toks = np.asarray(tokens, dtype=np.int64)
        if toks.ndim != 1 or toks.size == 0:
            raise ValueError("tokens must be a non-empty 1-D sequence")
        if toks.min() < 0 or toks.max() >= c.vocab_size:
            raise ValueError(f"token ids must be in [0, {c.vocab_size})")
        self.dumps = {}
        self._last_topk = None
        emb = self._embed(toks)                                  # (H, T)
        self.cb("model.input_embed", emb)
        streams = np.repeat(emb[None, :, :], c.num_residual_streams, axis=0)
        for il in range(c.n_layers):
            streams = self.block(streams, il)
        self.cb("streams_final", streams)
        readout_name = self._top_name("wide_residual_readout.read_logit")
        if readout_name is None:
            raise KeyError(f"missing wide_residual_readout.read_logit in {self.dir}")
        readout = self._wide_read(streams, self._tensor(readout_name))
        norm_name = self._top_name("norm.weight")
        if norm_name is None:
            raise KeyError(f"missing norm.weight in {self.dir}")
        normed = rms_norm(readout, self._tensor(norm_name), c.norm_eps)
        self.h_nextn = normed
        self.cb("result_norm", normed)
        logits = self._output_logits(normed)
        self.cb("result_output", logits)
        return logits

    def __call__(self, tokens) -> np.ndarray:
        return self.forward(tokens)

    # ---- MTP ----
    def mtp_logits(self, hidden: np.ndarray, next_tokens) -> np.ndarray:
        """Run the MTP drafter head once over rows pairing trunk hidden (H, R) with the R
        next-token ids; returns (vocab, R) float64 logits (row r predicts after
        next_tokens[r])."""
        c = self.cfg
        mtp = c.mtp
        if mtp is None:
            raise ValueError("params.json has no mtp block")
        if mtp.index_topk is None:
            raise ValueError("MistralLarge5MTP requires mtp.dsa with index_topk configured")
        hidden = np.asarray(hidden, dtype=F64)
        if hidden.ndim != 2 or hidden.shape[0] != c.hidden_size:
            raise ValueError(
                f"hidden must be (hidden={c.hidden_size}, R), got {hidden.shape}"
            )
        R = hidden.shape[1]
        toks = np.asarray(next_tokens, dtype=np.int64)
        if toks.ndim != 1 or toks.shape[0] != R:
            raise ValueError(f"next_tokens must have length {R}, got {toks.shape}")
        emb = self._embed(toks)
        self.cb("mtp.embed", emb)
        if mtp.norm_strategy == "megatron":
            emb = rms_norm(emb, self._tensor("mtp_norm_e.weight"), c.norm_eps)
            hidden = rms_norm(hidden, self._tensor("mtp_norm_h.weight"), c.norm_eps)
            self.cb("mtp.embed_norm", emb)
            self.cb("mtp.hidden_norm", hidden)
        eagle_in = np.concatenate([emb, hidden], axis=0)         # embedding half first
        self.cb("mtp.eagle_in", eagle_in)
        x = self._tensor("mtp_linear.weight") @ eagle_in         # (H, R)
        self.cb("mtp.eagle_out", x)

        residual: np.ndarray | None = None
        index_cfg = (
            mtp.index_topk, mtp.index_n_heads, mtp.index_head_dim, mtp.indexer_norm_eps
        )
        for li in range(mtp.num_hidden_layers):
            wget = lambda sub, _li=li: self.w_mtp(_li, sub)
            if residual is None:
                residual = x
                normed_attn = rms_norm(x, wget("input_layernorm.weight"), c.norm_eps)
            else:
                residual = residual + x
                normed_attn = rms_norm(
                    residual, wget("input_layernorm.weight"), c.norm_eps
                )
            self.cb("mtp.attn_norm", normed_attn, li)
            shortcut_in = residual if mtp.latent_moe_shortcut else None
            attn_out, _ = self._sparse_mqa(
                normed_attn, wget, li, "F", index_cfg, None, prefix="mtp."
            )
            self.cb("mtp.mixer_out", attn_out, li)
            residual = residual + attn_out
            normed_ffn = rms_norm(
                residual, wget("post_attention_layernorm.weight"), c.norm_eps
            )
            self.cb("mtp.ffn_norm", normed_ffn, li)
            if mtp.ffn_layer_types[li] == "moe":
                if mtp.latent_moe_shortcut:
                    assert shortcut_in is not None
                    routed_in = rms_norm(
                        shortcut_in, wget("mlp.shortcut_norm.weight"), c.norm_eps
                    )
                    self.cb("mtp.shortcut_norm", routed_in, li)
                else:
                    routed_in = normed_ffn
                routed_out, shared_out = self._moe(
                    normed_ffn, routed_in, routed_in, wget, self._mtp, li, li,
                    prefix="mtp.",
                )
                ffn_out = routed_out + shared_out
            else:
                ffn_out = self._dense_ffn(normed_ffn, wget, li, prefix="mtp.")
            self.cb("mtp.ffn_out", ffn_out, li)
            x = ffn_out

        total = x + residual if residual is not None else x
        out_h = rms_norm(total, self._tensor("mtp_norm.weight"), c.norm_eps)
        self.cb("mtp.h", out_h)
        logits = self._output_logits(out_h)
        self.cb("mtp.logits", logits)
        return logits


# ================================ CLI ================================

def _tokens(arg: str) -> list[int]:
    text = pathlib.Path(arg[1:]).read_text() if arg.startswith("@") else arg
    toks = [int(x) for x in re.findall(r"-?\d+", text)]
    if not toks:
        raise ValueError("no token ids given")
    return toks


def main() -> int:
    ap = argparse.ArgumentParser(description="NemoChonk (Mistral 5 Nano 95B-A7B) reference forward pass")
    ap.add_argument("model_dir", help="directory with params.json and consolidated safetensors")
    ap.add_argument("--tokens", default="1,2,3,4,5,6,7,8",
                    help="comma-separated ids, or @FILE holding them")
    ap.add_argument("--dump-dir", default=None,
                    help="write every cb() seam, the logits and h_nextn here as .npy")
    ap.add_argument("--mtp", action="store_true",
                    help="also run the MTP head over (h_nextn[t], tokens[t+1])")
    ap.add_argument("--quiet", action="store_true", help="no summary output")
    args = ap.parse_args()

    m = NemoChonk(args.model_dir)
    c = m.cfg
    if not args.quiet:
        print(
            f"NemoChonk: hidden {c.hidden_size}, blocks {c.n_layers} "
            f"({sum(s.is_linear_attention for s in c.layer_specs)} GDP / "
            f"{sum(not s.is_linear_attention for s in c.layer_specs)} sparse-MQA), "
            f"ffn {sum(s.ffn_type == 'dense' for s in c.layer_specs)} dense / "
            f"{sum(s.is_moe for s in c.layer_specs)} moe / "
            f"{sum(s.ffn_type == 'none' for s in c.layer_specs)} none, "
            f"experts {c.n_routed_experts} top{c.num_experts_per_tok}, "
            f"streams {c.num_residual_streams}",
            flush=True,
        )
    tokens = _tokens(args.tokens)
    logits = m.forward(tokens)
    if not np.isfinite(logits).all():
        print("nemochonk.py: NON-FINITE LOGITS")
        return 1
    if not args.quiet:
        print(
            f"logits {logits.shape}; argmax per position: "
            f"{[int(i) for i in logits.argmax(axis=0)]}"
        )
    mtp = None
    if args.mtp:
        if len(tokens) < 2:
            raise ValueError("--mtp needs at least 2 tokens")
        mtp = m.mtp_logits(m.h_nextn[:, :-1], tokens[1:])
        if not np.isfinite(mtp).all():
            print("nemochonk.py: NON-FINITE MTP LOGITS")
            return 1
        if not args.quiet:
            print(
                f"mtp logits {mtp.shape}; argmax per row: "
                f"{[int(i) for i in mtp.argmax(axis=0)]}"
            )
    if args.dump_dir:
        d = pathlib.Path(args.dump_dir)
        d.mkdir(parents=True, exist_ok=True)
        for name, arr in m.dumps.items():
            np.save(d / f"{name}.npy", arr)
        np.save(d / "logits.npy", logits)
        if m.h_nextn is not None:
            np.save(d / "h_nextn.npy", m.h_nextn)
        if mtp is not None:
            np.save(d / "mtp_logits.npy", mtp)
        (d / "tokens.txt").write_text(",".join(str(t) for t in tokens))
        if not args.quiet:
            print(f"dumps: {len(m.dumps)} seams -> {d}")
    return 0


# Convenience aliases matching other ref modules' short names.
Config = NemoChonkConfig
NemoChonkModel = NemoChonk


if __name__ == "__main__":
    sys.exit(main())
