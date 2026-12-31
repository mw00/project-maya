// SPDX-License-Identifier: Apache-2.0
// Spec: docs/maya-core/spec/modules.md
#pragma once

#if __has_include("blocks.h")
#include "blocks.h"
#include "core_blocks.h"
#include "drafter.h"
#include "gguf_view.h"
#include "kv_cache.h"
#include "model_recipe.h"
#include "multi_gpu.h"
#include "quant_registry.h"
#include "vision_lend.h"
#else
#include "include/maya/blocks.h"
#include "include/maya/core_blocks.h"
#include "include/maya/drafter.h"
#include "include/maya/gguf_view.h"
#include "include/maya/kv_cache.h"
#include "include/maya/model_recipe.h"
#include "include/maya/multi_gpu.h"
#include "include/maya/quant_registry.h"
#include "include/maya/vision_lend.h"
#endif

#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace maya::mm3 {

// Real GGUF weight roles for MiniMax-M3.1-Flash (minimax-m3 / minimax_m3).
enum real_role : uint32_t {
    w_tok_embd = 0x25001,
    w_output_norm,
    w_output,

    w_attn_norm,
    w_ffn_norm,
    w_attn_q,
    w_attn_k,
    w_attn_v,
    w_attn_output,
    w_attn_q_norm,
    w_attn_k_norm,

    // MSA 4-head block-sparse indexer projections (canonical + alias names).
    w_indexer_q,
    w_indexer_k,

    // Dense lead layer FFN weights.
    w_ffn_gate,
    w_ffn_up,
    w_ffn_down,

    // MoE layers: router, selection bias, routed experts and shared expert.
    w_ffn_gate_inp,
    w_exp_probs_b,
    w_ffn_gate_up_exps,
    w_ffn_gate_exps,
    w_ffn_up_exps,
    w_ffn_down_exps,
    w_ffn_gate_shexp,
    w_ffn_up_shexp,
    w_ffn_down_shexp
};

struct real_config {
    uint32_t n_layer = 62;
    uint32_t leading_dense_layers = 1;
    uint32_t n_embd = 6144;
    uint32_t n_head = 64;
    uint32_t n_kv_head = 4;
    uint32_t head_dim = 128;
    uint32_t n_rot = 64;
    uint32_t indexer_heads = 4;
    uint32_t indexer_dim = 128;
    uint32_t msa_block_size = 128;
    uint32_t msa_top_k = 64;
    uint32_t n_expert = 256;
    uint32_t n_expert_used = 8;
    uint32_t n_ff_dense = 16384;
    uint32_t n_ff_exp = 2048;
    uint32_t n_ff_shared = 2048;
    uint32_t n_vocab = 200064;
    float rms_eps = 1e-6f;
    float rope_theta = 5000000.0f;
    float swiglu_alpha = 1.702f;
    float swiglu_beta = 1.0f;
    float swiglu_limit = 7.0f;
    float expert_weights_scale = 1.0f;
    uint8_t kv_format = MAYA_KV_FP4_HADAMARD;
    uint32_t hadamard_seed = 0x4d4d33u;

    bool is_moe(uint32_t il) const { return il >= leading_dense_layers; }
};

inline bool is_arch_name(const char * arch) {
    return arch && (std::strcmp(arch, "minimax_m3") == 0 || std::strcmp(arch, "minimax-m3") == 0);
}

inline bool is_real_gguf(const maya_gguf_view & g) {
    if (!g.meta_u64) return false;
    if (g.architecture && std::strcmp(g.architecture, "minimax-m3") == 0) return true;
    uint64_t val = 0;
    if (g.meta_u64(g.context, "minimax-m3.block_count", &val) == 1) return true;
    if (g.meta_u64(g.context, "minimax_m3.block_count", &val) == 1) return true;
    return false;
}

inline uint32_t read_u32_or(const maya_gguf_view & g, const std::string & key, uint32_t fallback, bool required) {
    uint64_t v = 0;
    const int rc = g.meta_u64 ? g.meta_u64(g.context, key.c_str(), &v) : 0;
    if (rc == 1) {
        if (v > UINT32_MAX) throw std::runtime_error("minimax-m3: key " + key + " out of range");
        return static_cast<uint32_t>(v);
    }
    if (rc < 0) throw std::runtime_error("minimax-m3: key " + key + " has invalid integer type");
    if (required) throw std::runtime_error("minimax-m3: missing key " + key);
    return fallback;
}

inline float read_f32_or(const maya_gguf_view & g, const std::string & key, float fallback) {
    float v = fallback;
    if (g.meta_f32 && g.meta_f32(g.context, key.c_str(), &v) == 1) return v;
    return fallback;
}

inline real_config parse_real_metadata(const maya_gguf_view & g) {
    real_config cfg{};
    uint64_t probe_v = 0;
    const std::string p = (g.meta_u64 && g.meta_u64(g.context, "minimax-m3.block_count", &probe_v) == 1)
                              ? "minimax-m3."
                              : "minimax_m3.";
    cfg.n_layer = read_u32_or(g, p + "block_count", 0, true);
    if (cfg.n_layer == 0 || cfg.n_layer > 256)
        throw std::runtime_error("minimax-m3: block_count out of range");
    cfg.leading_dense_layers = read_u32_or(g, p + "leading_dense_block_count", 1, false);
    if (cfg.leading_dense_layers > cfg.n_layer)
        throw std::runtime_error("minimax-m3: leading_dense_block_count exceeds block_count");
    cfg.n_embd = read_u32_or(g, p + "embedding_length", 0, true);
    cfg.n_head = read_u32_or(g, p + "attention.head_count", 0, true);
    cfg.n_kv_head = read_u32_or(g, p + "attention.head_count_kv", 4, false);
    cfg.head_dim = read_u32_or(g, p + "attention.key_length", cfg.n_head ? cfg.n_embd / cfg.n_head : 0, false);
    cfg.n_rot = read_u32_or(g, p + "rope.dimension_count", cfg.head_dim / 2, false);
    cfg.indexer_heads = read_u32_or(g, p + "attention.indexer.head_count", 4, false);
    cfg.indexer_dim = read_u32_or(g, p + "attention.indexer.key_length", cfg.head_dim, false);
    cfg.msa_block_size = read_u32_or(g, p + "attention.indexer.block_size", 128, false);
    cfg.msa_top_k = read_u32_or(g, p + "attention.indexer.top_k", 64, false);
    cfg.n_expert = read_u32_or(g, p + "expert_count", 256, true);
    cfg.n_expert_used = read_u32_or(g, p + "expert_used_count", 8, false);
    cfg.n_ff_dense = read_u32_or(g, p + "feed_forward_length", 0, true);
    cfg.n_ff_exp = read_u32_or(g, p + "expert_feed_forward_length", cfg.n_ff_dense, false);
    cfg.n_ff_shared = read_u32_or(g, p + "expert_shared_feed_forward_length", cfg.n_ff_exp, false);
    cfg.rms_eps = read_f32_or(g, p + "attention.layer_norm_rms_epsilon", 1e-6f);
    cfg.rope_theta = read_f32_or(g, p + "rope.freq_base", 5000000.0f);
    cfg.expert_weights_scale = read_f32_or(g, p + "expert_weights_scale", 1.0f);

    uint32_t vocab = read_u32_or(g, p + "vocab_size", 0, false);
    if (vocab == 0 && g.meta_array) {
        uint32_t cnt = 0;
        if (g.meta_array(g.context, "tokenizer.ggml.tokens", nullptr, 0, &cnt) == 1) vocab = cnt;
    }
    cfg.n_vocab = vocab ? vocab : 200064u;

    if (cfg.n_embd == 0 || cfg.n_head == 0 || cfg.n_kv_head == 0 || cfg.head_dim == 0)
        throw std::runtime_error("minimax-m3: invalid attention dimensions");
    if (cfg.n_head % cfg.n_kv_head != 0)
        throw std::runtime_error("minimax-m3: head_count_kv must divide head_count");
    if (cfg.n_rot == 0 || (cfg.n_rot & 1u) != 0 || cfg.n_rot > cfg.head_dim)
        throw std::runtime_error("minimax-m3: rope.dimension_count must be even and <= head_dim");
    if (cfg.indexer_heads == 0 || cfg.indexer_dim == 0 || cfg.msa_block_size == 0 || cfg.msa_top_k == 0)
        throw std::runtime_error("minimax-m3: invalid MSA indexer parameters");
    if (cfg.n_expert == 0 || cfg.n_expert_used == 0 || cfg.n_expert_used > cfg.n_expert)
        throw std::runtime_error("minimax-m3: invalid expert counts");

    const char * kv_s = nullptr;
    uint32_t kv_len = 0;
    if (g.meta_str && g.meta_str(g.context, (p + "kv_format").c_str(), &kv_s, &kv_len) == 1) {
        const int parsed = maya::recipe::parse_kv_format(kv_s, kv_len);
        if (parsed != MAYA_KV_F16 && parsed != MAYA_KV_Q8 && parsed != MAYA_KV_FP8 && parsed != MAYA_KV_FP4 &&
            parsed != MAYA_KV_FP4_HADAMARD)
            throw std::runtime_error("minimax-m3: unsupported kv_format");
        cfg.kv_format = static_cast<uint8_t>(parsed);
    }
    return cfg;
}

inline int bind_real_layer(const real_config & c, maya_binder & b) {
    if (!b.tensor || b.layer >= c.n_layer) return -1;
    const uint32_t il = b.layer;
    const int req = b.required != 0 ? 1 : 0;
    const int64_t E = c.n_embd;
    const int64_t H = c.n_head;
    const int64_t KVH = c.n_kv_head;
    const int64_t HD = c.head_dim;
    const int64_t Q = H * HD;
    const int64_t KV = KVH * HD;
    const int64_t IQ = static_cast<int64_t>(c.indexer_heads) * c.indexer_dim;
    const int64_t IK = c.indexer_dim;
    const int64_t NE = c.n_expert;
    const int64_t V = c.n_vocab;

    auto req1 = [&](uint32_t role, const std::string & name, int64_t d0, int needed, int flat = 1) -> int {
        const int64_t dims[1] = {d0};
        return b.tensor(b.context, role, name.c_str(), dims, 1, needed, flat);
    };
    auto req2 = [&](uint32_t role, const std::string & name, int64_t d0, int64_t d1, int needed,
                    int flat = 0) -> int {
        const int64_t dims[2] = {d0, d1};
        return b.tensor(b.context, role, name.c_str(), dims, 2, needed, flat);
    };
    auto req3 = [&](uint32_t role, const std::string & name, int64_t d0, int64_t d1, int64_t d2, int needed) -> int {
        const int64_t dims[3] = {d0, d1, d2};
        return b.tensor(b.context, role, name.c_str(), dims, 3, needed, 0);
    };

    if (il == 0) {
        if (req2(w_tok_embd, "token_embd.weight", E, V, req) < 0) return -1;
        if (req1(w_output_norm, "output_norm.weight", E, req) < 0) return -1;
        if (req2(w_output, "output.weight", E, V, 0) < 0) return -1;
    }

    const std::string p = "blk." + std::to_string(il) + ".";
    // Gemma RMSNorm weights + MSA Q/K/V/O + Q/K head norms.
    if (req1(w_attn_norm, p + "attn_norm.weight", E, req) < 0) return -1;
    if (req1(w_ffn_norm, p + "ffn_norm.weight", E, req) < 0) return -1;
    if (req2(w_attn_q, p + "attn_q.weight", E, Q, req) < 0) return -1;
    if (req2(w_attn_k, p + "attn_k.weight", E, KV, req) < 0) return -1;
    if (req2(w_attn_v, p + "attn_v.weight", E, KV, req) < 0) return -1;
    if (req2(w_attn_output, p + "attn_output.weight", Q, E, req) < 0) return -1;
    if (req1(w_attn_q_norm, p + "attn_q_norm.weight", HD, 0) < 0) return -1;
    if (req1(w_attn_k_norm, p + "attn_k_norm.weight", HD, 0) < 0) return -1;

    // 4-head block-sparse indexer: canonical GGUF names with fallback to side-file alias.
    // On dense lead layers indexers may reside in the -maya-indexers.bin side file, so
    // optional there when absent from the main shard.
    const int idx_req = c.is_moe(il) ? req : 0;
    {
        int rc = req2(w_indexer_q, p + "indexer.q_proj.weight", E, IQ, 0);
        if (rc < 0) return -1;
        if (rc == 0 && req2(w_indexer_q, p + "attn_indexer_q.weight", E, IQ, idx_req) < 0) return -1;
    }
    {
        int rc = req2(w_indexer_k, p + "indexer.k_proj.weight", E, IK, 0);
        if (rc < 0) return -1;
        if (rc == 0 && req2(w_indexer_k, p + "attn_indexer_k.weight", E, IK, idx_req) < 0) return -1;
    }

    if (!c.is_moe(il)) {
        // Dense lead FFN (SwiGLU-OAI).
        const int64_t FD = c.n_ff_dense;
        if (req2(w_ffn_gate, p + "ffn_gate.weight", E, FD, req) < 0) return -1;
        if (req2(w_ffn_up, p + "ffn_up.weight", E, FD, req) < 0) return -1;
        if (req2(w_ffn_down, p + "ffn_down.weight", FD, E, req) < 0) return -1;
    } else {
        // MoE routed experts + optional shared expert.
        const int64_t FE = c.n_ff_exp;
        const int64_t FS = c.n_ff_shared;
        if (req2(w_ffn_gate_inp, p + "ffn_gate_inp.weight", E, NE, req) < 0) return -1;
        if (req1(w_exp_probs_b, p + "exp_probs_b.bias", NE, req) < 0) return -1;
        const int gu_rc = req3(w_ffn_gate_up_exps, p + "ffn_gate_up_exps.weight", E, 2 * FE, NE, 0);
        if (gu_rc < 0) return -1;
        if (gu_rc == 0) {
            if (req3(w_ffn_gate_exps, p + "ffn_gate_exps.weight", E, FE, NE, req) < 0) return -1;
            if (req3(w_ffn_up_exps, p + "ffn_up_exps.weight", E, FE, NE, req) < 0) return -1;
        }
        if (req3(w_ffn_down_exps, p + "ffn_down_exps.weight", FE, E, NE, req) < 0) return -1;
        if (FS > 0) {
            if (req2(w_ffn_gate_shexp, p + "ffn_gate_shexp.weight", E, FS, 0) < 0) return -1;
            if (req2(w_ffn_up_shexp, p + "ffn_up_shexp.weight", E, FS, 0) < 0) return -1;
            if (req2(w_ffn_down_shexp, p + "ffn_down_shexp.weight", FS, E, 0) < 0) return -1;
        }
    }
    return 0;
}

inline int forward_real_graph(const real_config & c, maya_step * s, const maya_ops_v1 & ops) {
    if (!s || s->struct_size < sizeof(*s) || !ops.block || !ops.norm_rope || !ops.msa || !ops.kv_step ||
        !ops.epilogue || s->rows == 0 || s->first > s->end || s->end > c.n_layer)
        return -1;
    for (uint32_t il = s->first; il < s->end; ++il) {
        auto emit_block = [&](uint32_t kind, bool ffn) {
            const maya_block_desc b{il, kind, ffn ? 1u : 0u, MAYA_NO_COMBINE, MAYA_NO_NORM};
            return ops.block(s, &b);
        };
        if (emit_block(MAYA_LAYER_BEGIN, false)) return -1;

        maya_norm_rope_desc nd{};
        nd.struct_size = sizeof nd;
        nd.layer = il;
        nd.rows = s->rows;
        nd.cols = c.n_embd;
        nd.norm_kind = MAYA_NORM_GEMMA_RMS;
        nd.rope_kind = MAYA_ROPE_PARTIAL;
        nd.partial_rotary_dim = c.n_rot;
        nd.epilogue = MAYA_EPI_NONE;
        nd.eps = c.rms_eps;
        nd.rope_theta = c.rope_theta;
        nd.rope_freq_scale = 1.0f;
        nd.scale = 1.0f;
        const maya_block_desc nb{il, MAYA_NORM_ROPE, 0, MAYA_NO_COMBINE, MAYA_NO_NORM};
        if (ops.norm_rope(s, &nb, &nd)) return -1;

        maya_msa_desc md{};
        md.struct_size = sizeof md;
        md.layer = il;
        md.tokens = s->rows;
        md.n_head = c.n_head;
        md.head_dim = c.head_dim;
        md.block_size = c.msa_block_size;
        md.top_k = c.msa_top_k;
        md.causal = 1;
        md.indexer_dim = c.indexer_dim;
        const maya_block_desc mb{il, MAYA_MSA, 0, MAYA_NO_COMBINE, MAYA_NO_NORM};
        if (ops.msa(s, &mb, &md)) return -1;

        const uint64_t kv_values = static_cast<uint64_t>(c.n_kv_head) * static_cast<uint64_t>(c.head_dim);
        if (kv_values == 0 || kv_values > UINT32_MAX) return -1;
        maya_kv_step_desc kd{};
        kd.struct_size = sizeof kd;
        kd.layer = il;
        kd.op = 0;
        kd.format = c.kv_format;
        kd.values = static_cast<uint32_t>(kv_values);
        kd.seed = c.hadamard_seed ^ il;
        const maya_block_desc kb{il, MAYA_KV_STEP, 0, MAYA_NO_COMBINE, MAYA_NO_NORM};
        if (ops.kv_step(s, &kb, &kd)) return -1;

        maya_epilogue_desc ed{};
        ed.struct_size = sizeof ed;
        ed.layer = il;
        ed.rows = s->rows;
        ed.cols = c.is_moe(il) ? c.n_ff_exp : c.n_ff_dense;
        ed.variant = MAYA_EPI_SWIGLU_OAI;
        ed.alpha = c.swiglu_alpha;
        ed.beta = c.swiglu_beta;
        ed.clamp_lo = -c.swiglu_limit;
        ed.clamp_hi = c.swiglu_limit;
        ed.scale = 1.0f;
        const maya_block_desc eb{il, MAYA_EPILOGUE, 0, MAYA_NO_COMBINE, MAYA_NO_NORM};
        if (ops.epilogue(s, &eb, &ed)) return -1;

        if (emit_block(MAYA_RESIDUAL_STEER_TAP, true)) return -1;
        if (c.is_moe(il) && emit_block(MAYA_MOE, true)) return -1;
    }
    return 0;
}

// ---- EXL3 / MXFP8 quant hooks, DSpark hook, 3+ GPU decode pipeline hook ----
inline bool quant_hooks_available() {
    const auto & reg = maya::quantreg::builtin();
    return reg.find(maya::quantreg::exl3) != nullptr && reg.find(maya::quantreg::mxfp8) != nullptr &&
           reg.find(maya::quantreg::iq1_s) != nullptr && reg.find(maya::quantreg::iq2_xxs) != nullptr;
}

inline maya::kv::config make_kv_config(const real_config & c, uint64_t ring_cells, bool spill_enabled = false,
                                       uint64_t spill_limit = 0) {
    maya::kv::config kc{};
    kc.n_kv_head = c.n_kv_head;
    kc.head_dim = c.head_dim;
    kc.format = static_cast<maya_kv_format>(c.kv_format);
    kc.ring_cells = ring_cells;
    kc.seed = c.hadamard_seed;
    kc.spill_enabled = spill_enabled;
    kc.spill_limit_bytes = spill_limit;
    return kc;
}

inline maya::draft::config make_dspark_mxfp8_config(const real_config & c, const uint32_t * taps, uint32_t n_taps,
                                                    uint32_t max_drafts = 4) {
    maya::draft::config dc{};
    dc.family = maya::draft::dspark;
    dc.max_drafts = max_drafts;
    dc.vocab = c.n_vocab;
    dc.n_embd = c.n_embd;
    dc.n_layer = c.n_layer;
    dc.tap_layers = taps;
    dc.n_taps = n_taps;
    dc.temperature = 0.0f;
    dc.seed = 31;
    return dc;
}

// 3+ GPU decode token pipeline hook (PLAN §5.2 W5, C 6.5).
inline maya::multigpu::pipeline_plan make_decode_pipeline(const real_config & c, uint32_t stages,
                                                          const uint64_t * stage_ns, uint32_t microbatches,
                                                          uint64_t hop_ns) {
    if (stages < 3) throw std::invalid_argument("minimax-m3: decode token pipeline requires >= 3 GPUs");
    return maya::multigpu::plan_token_pipeline(stages, stage_ns, microbatches, hop_ns, c.n_layer);
}

// On-demand vision hook (upgrades legacy resident vision to VLEND/VRECLAIM).
inline maya::vision::model_shape make_vision_shape(const real_config & c) {
    maya::vision::model_shape sh{};
    sh.n_embd = c.n_embd;
    sh.patch = 14;
    sh.merge = 2;
    sh.min_pixels = 28 * 28;
    sh.max_pixels = 2048 * 2048;
    sh.bytes_per_row = static_cast<uint64_t>(c.n_embd) * sizeof(float) * 4u;
    return sh;
}

}  // namespace maya::mm3
