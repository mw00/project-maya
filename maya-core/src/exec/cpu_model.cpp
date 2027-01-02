// SPDX-License-Identifier: Apache-2.0
// Spec: docs/maya-core/spec/backend-table.md
#include "cpu_model.h"

#include "cpu/q4_cpu.h"
#include "cpu/q4_cpu_hybrid_sprint.h"
#include "include/maya/blocks.h"
#include "include/maya/core_blocks.h"
#include "include/maya/kv_cache.h"
#include "include/maya/model_recipe.h"
#include "include/maya/ops.h"
#include "q4_ablate_capture.h"
#include "q4_exact.h"
#include "q4_quant.h"
#include "q4_steer.h"
#include "q4_threads.h"
#include "parallel_batch.h"
#include "state_codec.h"
#include "state_tx_guards.h"

#include <algorithm>
#include <cmath>
#include <condition_variable>
#include <cstring>
#include <functional>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

namespace maya::e2e {
namespace {

using q4::gguf_tensor;

thread_local cpu_model::step_phase_observer_fn g_cpu_step_phase_fn  = nullptr;
thread_local void                             *g_cpu_step_phase_ctx = nullptr;

inline void notify_cpu_step_phase(const char *phase, uint32_t layer = 0u) {
    if (g_cpu_step_phase_fn != nullptr) {
        g_cpu_step_phase_fn(phase, layer, g_cpu_step_phase_ctx);
    }
}

float read_f32_le(const uint8_t * p) {
    const uint32_t bits = static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8) |
                          (static_cast<uint32_t>(p[2]) << 16) | (static_cast<uint32_t>(p[3]) << 24);
    float f;
    std::memcpy(&f, &bits, sizeof f);
    return f;
}

float half_to_float(uint16_t h) {
    const uint32_t sign = (h >> 15) & 1u;
    const uint32_t exp = (h >> 10) & 0x1fu;
    const uint32_t mant = h & 0x3ffu;
    double value = 0.0;
    if (exp == 0) {
        value = std::ldexp(static_cast<double>(mant), -24);
    } else if (exp == 31) {
        value = mant ? std::numeric_limits<double>::quiet_NaN() : std::numeric_limits<double>::infinity();
    } else {
        value = std::ldexp(static_cast<double>(mant | 0x400u), static_cast<int>(exp) - 25);
    }
    return static_cast<float>(sign ? -value : value);
}

float bf16_to_float(uint16_t b) {
    const uint32_t bits = static_cast<uint32_t>(b) << 16;
    float f;
    std::memcpy(&f, &bits, sizeof f);
    return f;
}

double sigmoid_d(double x) {
    if (x >= 0.0) return 1.0 / (1.0 + std::exp(-x));
    const double e = std::exp(x);
    return e / (1.0 + e);
}

double silu_d(double x) { return x * sigmoid_d(x); }

void softmax_d(std::vector<double> & scores) {
    if (scores.empty()) return;
    double mx = scores[0];
    for (double s : scores) mx = s > mx ? s : mx;
    double total = 0.0;
    for (double & s : scores) {
        s = std::exp(s - mx);
        total += s;
    }
    if (total > 0.0) {
        for (double & s : scores) s /= total;
    }
}

double dot_d(const float * a, const float * b, int64_t n) {
    double sum = 0.0;
    for (int64_t i = 0; i < n; ++i) sum += static_cast<double>(a[i]) * static_cast<double>(b[i]);
    return sum;
}

void clip_l2_vec(std::vector<float> & v, size_t offset, uint32_t n, double limit) {
    if (!(limit > 0.0)) return;
    double sq = 0.0;
    for (uint32_t i = 0; i < n; ++i) {
        const double x = v[offset + i];
        sq += x * x;
    }
    const double norm = std::sqrt(sq);
    if (norm > limit) {
        const double s = limit / norm;
        for (uint32_t i = 0; i < n; ++i) v[offset + i] = static_cast<float>(static_cast<double>(v[offset + i]) * s);
    }
}

// Real NemoChonk role IDs (must match models/nemochonk/src/tensor_map.h).
enum nc_cpu_role : uint32_t {
    nc_tok_embd = 0x28001,
    nc_output_norm,
    nc_output,
    nc_wide_res_readout,
    nc_attn_norm,
    nc_ffn_norm,
    nc_attn_conn_read,
    nc_attn_conn_retain,
    nc_attn_conn_write,
    nc_ffn_conn_read,
    nc_ffn_conn_retain,
    nc_ffn_conn_write,
    nc_gdp_wq,
    nc_gdp_wk,
    nc_gdp_wv,
    nc_gdp_q_conv1d,
    nc_gdp_k_conv1d,
    nc_gdp_v_conv1d,
    nc_gdp_w_decay,
    nc_gdp_w_beta,
    nc_gdp_decay_a_log,
    nc_gdp_decay_dt_bias,
    nc_gdp_wo_gate,
    nc_gdp_o_norm,
    nc_gdp_wo,
    nc_dsa_wq,
    nc_dsa_wq_scale,
    nc_dsa_wk,
    nc_dsa_wk_scale,
    nc_dsa_wv,
    nc_dsa_wv_scale,
    nc_dsa_wo,
    nc_dsa_wo_scale,
    nc_dsa_idx_q_norm,
    nc_dsa_idx_q_norm_bias,
    nc_dsa_idx_k_norm,
    nc_dsa_idx_k_norm_bias,
    nc_dsa_idx_wq_b,
    nc_dsa_idx_wq_b_scale,
    nc_dsa_idx_wk,
    nc_dsa_idx_weights_proj,
    nc_dense_w1,
    nc_dense_w1_scale,
    nc_dense_w2,
    nc_dense_w2_scale,
    nc_moe_gate,
    nc_moe_router_biases,
    nc_moe_down_proj,
    nc_moe_latent_norm,
    nc_moe_up_proj,
    nc_moe_exps_w1,
    nc_moe_exps_w2,
    nc_moe_shexp_w1,
    nc_moe_shexp_w1_scale,
    nc_moe_shexp_w2,
    nc_moe_shexp_w2_scale,
    nc_shortcut_moe_pre_norm,
    nc_shortcut_moe_reader
};

// Real DeepSeek-V4.1-Flash role IDs (must match models/ds4/src/tensor_map.h).
enum ds4_cpu_role : uint32_t {
    ds4_tok_embd = 0x26001,
    ds4_output_norm,
    ds4_output,
    ds4_attn_norm,
    ds4_ffn_norm,
    ds4_hc_attn_fn,
    ds4_hc_attn_base,
    ds4_hc_attn_scale,
    ds4_hc_ffn_fn,
    ds4_hc_ffn_base,
    ds4_hc_ffn_scale,
    ds4_attn_q_a,
    ds4_attn_q_a_norm,
    ds4_attn_q_b,
    ds4_attn_kv,
    ds4_attn_kv_a_norm,
    ds4_attn_sinks,
    ds4_attn_output_a,
    ds4_attn_output_b,
    ds4_attn_output,
    ds4_compressor_norm,
    ds4_compressor_gate,
    ds4_compressor_kv,
    ds4_indexer_k_norm,
    ds4_indexer_proj,
    ds4_indexer_attn_k,
    ds4_indexer_attn_q_b,
    ds4_ffn_gate_inp,
    ds4_exp_probs_b,
    ds4_exp_probs_b_vl,
    ds4_ffn_gate_up_exps,
    ds4_ffn_gate_exps,
    ds4_ffn_up_exps,
    ds4_ffn_down_exps,
    ds4_ffn_gate_shexp,
    ds4_ffn_up_shexp,
    ds4_ffn_down_shexp,
    ds4_engram_kv,
    ds4_engram_gate,
    ds4_engram_embd
};

struct ds4_cpu_cfg {
    uint32_t n_layer = 40;
    uint32_t n_embd = 5120;
    uint32_t n_head = 64;
    uint32_t n_kv_head = 1;
    uint32_t kv_lora_rank = 512;
    uint32_t q_lora_rank = 1280;
    uint32_t qk_head_dim = 512;
    uint32_t out_lora_rank = 1024;
    uint32_t out_group_count = 8;
    uint32_t n_rot = 64;
    uint32_t sliding_window = 128;
    uint32_t indexer_heads = 32;
    uint32_t indexer_dim = 128;
    uint32_t indexer_top_k = 512;
    uint32_t candidate_block_size = 8;
    int32_t candidate_source_layer = -1;
    uint32_t candidate_top_k_blocks = 2048;
    uint32_t n_expert = 384;
    uint32_t n_expert_used = 6;
    uint32_t n_ff = 2304;
    uint32_t hc_mult = 4;
    uint32_t hc_sinkhorn_iters = 20;
    uint32_t engram_max_ngram = 4;
    uint32_t engram_heads = 8;
    uint32_t engram_head_dim = 256;
    uint32_t engram_pad_token_id = 2;
    uint32_t n_vocab = 129280;
    float rms_eps = 1e-20f;
    float hc_eps = 1e-6f;
    float rope_theta = 10000.0f;
    float compress_rope_theta = 160000.0f;
    float rope_scale_factor = 16.0f;
    uint32_t rope_orig_ctx = 0;
    float yarn_beta_fast = 32.0f;
    float yarn_beta_slow = 1.0f;
    float expert_weights_scale = 1.5f;
    float swiglu_limit = 0.0f;

    std::vector<uint32_t> compress_ratios;
    std::vector<uint32_t> engram_layers;
    std::vector<uint32_t> kv_source_layers;
    std::vector<uint32_t> indexer_source_layers;
    std::vector<int32_t> engram_token_map;
    std::vector<int64_t> engram_multipliers;
    std::vector<int64_t> engram_primes;
    std::vector<int64_t> engram_offsets;
    std::vector<int64_t> engram_base_offsets;
    std::vector<int64_t> engram_part_rows;
    bool engram_shared_table = false;
    bool engram_offsets_global = true;

    std::vector<int32_t> layer_src;
    std::vector<uint32_t> layer_ratio;
    std::vector<bool> layer_is_kv_src;
    std::vector<bool> layer_is_ix_src;
    std::vector<int32_t> layer_eg_idx;
    uint32_t n_srcs = 0;
    std::vector<float> freqs_win;
    std::vector<float> freqs_comp;
};

std::vector<float> ds4_make_rope_freqs_cpu(uint32_t dim, uint32_t original, double base, double factor,
                                           double beta_fast, double beta_slow) {
    std::vector<float> f(dim / 2u);
    for (uint32_t i = 0; i < dim / 2u; ++i) {
        const float e = static_cast<float>(2u * i) / static_cast<float>(dim);
        f[i] = 1.0f / std::pow(static_cast<float>(base), e);
    }
    if (original > 0u) {
        auto corr = [&](double rot) {
            return static_cast<double>(dim) *
                   std::log(static_cast<double>(original) / (rot * 2.0 * 3.14159265358979323846)) /
                   (2.0 * std::log(base));
        };
        const double low = std::max(std::floor(corr(beta_fast)), 0.0);
        const double high = std::min(std::ceil(corr(beta_slow)), static_cast<double>(dim) - 1.0);
        const float den = static_cast<float>(std::max(high - low, 1e-3));
        for (uint32_t i = 0; i < dim / 2u; ++i) {
            float ramp = (static_cast<float>(i) - static_cast<float>(low)) / den;
            ramp = std::min(1.0f, std::max(0.0f, ramp));
            const float smooth = 1.0f - ramp;
            f[i] = f[i] / static_cast<float>(factor) * (1.0f - smooth) + f[i] * smooth;
        }
    }
    return f;
}

float ds4_pow2_ceil_cpu(float x) {
    uint32_t b = 0;
    std::memcpy(&b, &x, 4);
    const int32_t e = static_cast<int32_t>((b >> 23) & 0xffu) - 127 + ((b & 0x7fffffu) != 0u ? 1 : 0);
    const int32_t ec = std::max<int32_t>(-126, std::min<int32_t>(127, e));
    const uint32_t out_b = static_cast<uint32_t>(ec + 127) << 23;
    float out = 0.0f;
    std::memcpy(&out, &out_b, 4);
    return out;
}

float ds4_e4m3_round_cpu(float v) {
    uint32_t b = 0;
    std::memcpy(&b, &v, 4);
    const uint32_t sg = b & 0x80000000u;
    const uint32_t ab0 = b & 0x7fffffffu;
    float a = 0.0f;
    std::memcpy(&a, &ab0, 4);
    if (!std::isfinite(a)) return 0.0f;
    if (a > 448.0f) a = 448.0f;
    if (a < 0.0009765625f) {
        float z = 0.0f;
        std::memcpy(&z, &sg, 4);
        return z;
    }
    if (a < 0.015625f) {
        const float scaled = a * 512.0f;
        const uint32_t fl = static_cast<uint32_t>(scaled);
        const float frac = scaled - static_cast<float>(fl);
        const uint32_t q = (frac > 0.5f || (frac == 0.5f && (fl & 1u) != 0u)) ? (fl + 1u) : fl;
        const float res = static_cast<float>(q) * 0.001953125f;
        uint32_t rb = 0;
        std::memcpy(&rb, &res, 4);
        rb |= sg;
        float out = 0.0f;
        std::memcpy(&out, &rb, 4);
        return out;
    }
    uint32_t ab = 0;
    std::memcpy(&ab, &a, 4);
    const uint32_t lsb = (ab >> 20) & 1u;
    ab += 0x0007ffffu + lsb;
    ab &= 0xfff00000u;
    float res = 0.0f;
    std::memcpy(&res, &ab, 4);
    if (res > 448.0f) res = 448.0f;
    uint32_t rb = 0;
    std::memcpy(&rb, &res, 4);
    rb |= sg;
    float out = 0.0f;
    std::memcpy(&out, &rb, 4);
    return out;
}

float ds4_e2m1_round_cpu(float v) {
    const float a = std::fabs(v);
    float r = 0.0f;
    if (a <= 0.25f) r = 0.0f;
    else if (a < 0.75f) r = 0.5f;
    else if (a <= 1.25f) r = 1.0f;
    else if (a < 1.75f) r = 1.5f;
    else if (a <= 2.5f) r = 2.0f;
    else if (a < 3.5f) r = 3.0f;
    else if (a <= 5.0f) r = 4.0f;
    else r = 6.0f;
    return std::copysign(r, v);
}

float ds4_bf16_round_cpu(float v) {
    uint32_t u = 0;
    std::memcpy(&u, &v, 4);
    if ((u & 0x7f800000u) == 0x7f800000u) return v;
    const uint32_t lsb = (u >> 16) & 1u;
    const uint32_t r = (u + 0x7fffu + lsb) & 0xffff0000u;
    float out = 0.0f;
    std::memcpy(&out, &r, 4);
    return out;
}

void ds4_finish_vec_cpu(float * vec, uint32_t len, const float * norm_w, float eps, uint32_t rd,
                        const float * freqs, int32_t pos, bool inverse, int32_t quant_mode, bool to_bf16) {
    if (norm_w != nullptr) {
        double ss = 0.0;
        for (uint32_t i = 0; i < len; ++i) ss += static_cast<double>(vec[i]) * static_cast<double>(vec[i]);
        const float inv = static_cast<float>(1.0 / std::sqrt(ss / static_cast<double>(len) + static_cast<double>(eps)));
        for (uint32_t i = 0; i < len; ++i) vec[i] = vec[i] * inv * norm_w[i];
    }
    if (rd > 0u && freqs != nullptr) {
        const uint32_t r0 = len - rd;
        const uint32_t pairs = rd / 2u;
        for (uint32_t i = 0; i < pairs; ++i) {
            const float ang = static_cast<float>(pos) * freqs[i];
            const float c = std::cos(ang);
            const float sn = inverse ? -std::sin(ang) : std::sin(ang);
            const float a = vec[r0 + 2u * i];
            const float b = vec[r0 + 2u * i + 1u];
            vec[r0 + 2u * i] = a * c - b * sn;
            vec[r0 + 2u * i + 1u] = a * sn + b * c;
        }
    }
    if (quant_mode != 0) {
        const uint32_t g = (quant_mode == 2) ? 16u : 32u;
        const uint32_t nb = len / g;
        for (uint32_t bi = 0; bi < nb; ++bi) {
            float * blk = vec + static_cast<size_t>(bi) * g;
            float am = 0.0f;
            for (uint32_t j = 0; j < g; ++j) am = std::max(am, std::fabs(blk[j]));
            if (quant_mode == 1) {
                const float sc = ds4_pow2_ceil_cpu(std::max(am, 1e-4f) * (1.0f / 448.0f));
                for (uint32_t j = 0; j < g; ++j) {
                    const float qv = std::max(-448.0f, std::min(448.0f, blk[j] / sc));
                    blk[j] = ds4_e4m3_round_cpu(qv) * sc;
                }
            } else if (quant_mode == 2) {
                const float sc = ds4_e4m3_round_cpu(std::max(am, 6.0f * 0.001953125f) / 6.0f);
                for (uint32_t j = 0; j < g; ++j) {
                    const float qv = sc > 0.0f ? std::max(-6.0f, std::min(6.0f, blk[j] / sc)) : 0.0f;
                    blk[j] = ds4_e2m1_round_cpu(qv) * sc;
                }
            } else {
                const float sc = ds4_pow2_ceil_cpu(std::max(am, 6.0f * 1.1754943508222875e-38f) * (1.0f / 6.0f));
                for (uint32_t j = 0; j < g; ++j) {
                    const float qv = std::max(-6.0f, std::min(6.0f, blk[j] / sc));
                    blk[j] = ds4_e2m1_round_cpu(qv) * sc;
                }
            }
        }
    }
    if (to_bf16) {
        for (uint32_t i = 0; i < len; ++i) vec[i] = ds4_bf16_round_cpu(vec[i]);
    }
}

void ds4_decode_mxfp8_row_cpu(const uint8_t * src, float * dst, int64_t n) {
    const int64_t nb = n / 32;
    for (int64_t bi = 0; bi < nb; ++bi) {
        const uint8_t * blk = src + static_cast<size_t>(bi) * 33u;
        const uint8_t sb = blk[0];
        float sc = 0.0f;
        if (sb == 0xffu) sc = 0.0f;
        else if (sb == 0u) sc = 5.877471754111438e-39f;
        else {
            const uint32_t u = static_cast<uint32_t>(sb) << 23;
            std::memcpy(&sc, &u, 4);
        }
        for (int j = 0; j < 32; ++j) {
            const uint8_t b = blk[1 + j];
            const float sign = (b & 0x80u) ? -1.0f : 1.0f;
            const int exp = (b >> 3) & 0x0f;
            const int mant = b & 0x07;
            float v = 0.0f;
            if (exp == 0) v = static_cast<float>(mant) * 0.001953125f;
            else if (exp == 15 && mant == 7) v = 0.0f;
            else v = std::ldexp(1.0f + static_cast<float>(mant) * 0.125f, exp - 7);
            dst[bi * 32 + j] = sign * v * sc;
        }
    }
}

bool ds4_read_i32_kv_cpu(const q4::gguf_model_file & f, const std::string & key, std::vector<int32_t> & out) {
    const q4::gguf_kv * kv = f.kv(key);
    if (!kv || kv->type != q4::gv::arr || kv->n == 0) return false;
    out.resize(static_cast<size_t>(kv->n));
    if (kv->arr_type == q4::gv::i32 || kv->arr_type == q4::gv::u32) {
        if (kv->raw.size() < kv->n * 4u) return false;
        for (size_t i = 0; i < kv->n; ++i) {
            int32_t v = 0;
            std::memcpy(&v, kv->raw.data() + i * 4u, 4);
            out[i] = v;
        }
        return true;
    }
    return false;
}

bool ds4_read_i64_kv_cpu(const q4::gguf_model_file & f, const std::string & key, std::vector<int64_t> & out) {
    const q4::gguf_kv * kv = f.kv(key);
    if (!kv || kv->type != q4::gv::arr || kv->n == 0) return false;
    out.resize(static_cast<size_t>(kv->n));
    if (kv->arr_type == q4::gv::i64 || kv->arr_type == q4::gv::u64) {
        if (kv->raw.size() < kv->n * 8u) return false;
        for (size_t i = 0; i < kv->n; ++i) {
            int64_t v = 0;
            std::memcpy(&v, kv->raw.data() + i * 8u, 8);
            out[i] = v;
        }
        return true;
    }
    if (kv->arr_type == q4::gv::i32 || kv->arr_type == q4::gv::u32) {
        if (kv->raw.size() < kv->n * 4u) return false;
        for (size_t i = 0; i < kv->n; ++i) {
            if (kv->arr_type == q4::gv::i32) {
                int32_t v = 0;
                std::memcpy(&v, kv->raw.data() + i * 4u, 4);
                out[i] = v;
            } else {
                uint32_t v = 0;
                std::memcpy(&v, kv->raw.data() + i * 4u, 4);
                out[i] = static_cast<int64_t>(v);
            }
        }
        return true;
    }
    return false;
}

bool ds4_read_f32_kv_cpu(const q4::gguf_model_file & f, const std::string & key, std::vector<float> & out) {
    const q4::gguf_kv * kv = f.kv(key);
    if (!kv || kv->type != q4::gv::arr || kv->n == 0) return false;
    out.resize(static_cast<size_t>(kv->n));
    if (kv->arr_type == q4::gv::f32) {
        if (kv->raw.size() < kv->n * 4u) return false;
        for (size_t i = 0; i < kv->n; ++i) out[i] = read_f32_le(kv->raw.data() + i * 4u);
        return true;
    }
    return false;
}

struct nc_cpu_cfg {
    uint32_t n_layer = 72;
    uint32_t n_embd = 3072;
    uint32_t n_ff = 12288;
    uint32_t n_head = 16;
    uint32_t n_kv_head = 1;
    uint32_t head_dim = 256;
    uint32_t gdp_n_qk_heads = 24;
    uint32_t gdp_n_v_heads = 24;
    uint32_t gdp_qk_head_dim = 128;
    uint32_t gdp_v_head_dim = 64;
    uint32_t gdp_num_householder = 3;
    uint32_t gdp_conv_kernel = 4;
    uint32_t dsa_n_heads = 4;
    uint32_t dsa_head_dim = 128;
    uint32_t dsa_topk = 2048;
    float dsa_norm_eps = 1e-6f;
    uint32_t n_expert = 512;
    uint32_t n_expert_used = 10;
    uint32_t expert_ff = 4096;
    uint32_t expert_latent_dim = 768;
    uint32_t n_shared_experts = 1;
    float expert_weights_scale = 3.16f;
    bool shortcut_moe_pos1 = true;
    std::string router_bias_space = "score";
    uint32_t wide_residual_streams = 3;
    float max_forget = 0.1f;
    float rms_eps = 1e-5f;
    float sq_relu_clamp_scale = 16.0f;
    uint32_t n_vocab = 262144;
    std::string pattern;

    char kind(uint32_t il) const { return il < pattern.size() ? pattern[il] : 'M'; }
    bool has_paired_moe(uint32_t il) const {
        const char k = kind(il);
        return shortcut_moe_pos1 && (k == 'M' || k == '*') && (il + 1u < n_layer) && kind(il + 1u) == 'E';
    }
    bool is_paired_moe_slot(uint32_t il) const {
        if (!shortcut_moe_pos1 || kind(il) != 'E' || il == 0u) return false;
        const char prev = kind(il - 1u);
        return prev == 'M' || prev == '*';
    }
};

// Real GLM-5.3-Flash role IDs (must match models/glm53/src/tensor_map.h).
enum glm53_cpu_role : uint32_t {
    glm53_tok_embd = 0x27001,
    glm53_output_norm,
    glm53_output,
    glm53_attn_norm,
    glm53_ffn_norm,
    glm53_hc_attn_fn,
    glm53_hc_attn_base,
    glm53_hc_attn_scale,
    glm53_hc_ffn_fn,
    glm53_hc_ffn_base,
    glm53_hc_ffn_scale,
    glm53_kda_q,
    glm53_kda_k,
    glm53_kda_v,
    glm53_kda_out,
    glm53_kda_conv_q,
    glm53_kda_conv_k,
    glm53_kda_conv_v,
    glm53_kda_f_a,
    glm53_kda_f_b,
    glm53_kda_beta,
    glm53_kda_a,
    glm53_kda_dt_bias,
    glm53_kda_g_a,
    glm53_kda_g_b,
    glm53_kda_norm,
    glm53_mla_q_a,
    glm53_mla_q_a_norm,
    glm53_mla_q_b,
    glm53_mla_kv_a_mqa,
    glm53_mla_kv_a_norm,
    glm53_mla_k_b,
    glm53_mla_v_b,
    glm53_mla_out,
    glm53_idx_k_norm,
    glm53_idx_k_norm_bias,
    glm53_idx_proj,
    glm53_idx_attn_k,
    glm53_idx_attn_q_b,
    glm53_idx_comp_gate,
    glm53_idx_comp_ape,
    glm53_ffn_gate,
    glm53_ffn_up,
    glm53_ffn_down,
    glm53_ffn_gate_inp,
    glm53_exp_probs_b,
    glm53_ffn_gate_up_exps,
    glm53_ffn_gate_exps,
    glm53_ffn_up_exps,
    glm53_ffn_down_exps,
    glm53_ffn_gate_shexp,
    glm53_ffn_up_shexp,
    glm53_ffn_down_shexp,
    glm53_nextn_eh_proj,
    glm53_nextn_enorm,
    glm53_nextn_hnorm,
    glm53_nextn_shared_head_norm
};

struct glm53_cpu_cfg {
    uint32_t n_layer = 45;
    uint32_t trunk_layers = 45;
    uint32_t leading_dense_blocks = 3;
    uint32_t n_embd = 4096;
    uint32_t n_head = 64;
    uint32_t kda_head_dim = 128;
    uint32_t ssm_conv_kernel = 4;
    uint32_t mla_key_dim_mla = 256;
    uint32_t mla_val_dim_mla = 256;
    uint32_t q_lora_rank = 1536;
    uint32_t kv_lora_rank = 512;
    uint32_t indexer_heads = 32;
    uint32_t indexer_key_dim = 128;
    uint32_t indexer_kpool = 4;
    uint32_t indexer_top_k = 2048;
    uint32_t hc_mult = 4;
    uint32_t hc_sinkhorn_iters = 20;
    uint32_t n_expert = 288;
    uint32_t n_expert_used = 8;
    uint32_t n_ff_dense = 12288;
    uint32_t n_ff = 2048;
    uint32_t n_shared_ff = 2048;
    uint32_t n_vocab = 154880;
    bool expert_weights_norm = true;
    bool idx_select_tail = true;
    float rms_eps = 1e-5f;
    float norm_eps = 1e-5f;
    float hc_eps = 1e-6f;
    float kda_gate_lower_bound = -5.0f;
    float expert_weights_scale = 1.0f;
    float swiglu_clamp_exp = 10.0f;
    float swiglu_clamp_shexp = 10.0f;
    std::vector<uint32_t> head_count_kv;

    bool layer_is_kda(uint32_t il) const {
        if (il < head_count_kv.size()) return head_count_kv[il] == 0;
        return (il % 4u) != 3u;
    }
    bool layer_is_dense(uint32_t il) const { return il < leading_dense_blocks; }
    uint32_t kda_inner_dim() const { return n_head * kda_head_dim; }
};

std::string nc_json_section_cpu(const std::string & json, const std::string & sec) {
    const std::string needle = "\"" + sec + "\"";
    size_t pos = json.find(needle);
    while (pos != std::string::npos) {
        size_t p = pos + needle.size();
        while (p < json.size() && (json[p] == ' ' || json[p] == '\t' || json[p] == '\n' || json[p] == '\r')) ++p;
        if (p < json.size() && json[p] == ':') {
            ++p;
            while (p < json.size() && (json[p] == ' ' || json[p] == '\t' || json[p] == '\n' || json[p] == '\r')) ++p;
            if (p < json.size() && json[p] == '{') {
                int depth = 0;
                bool in_s = false;
                for (size_t q = p; q < json.size(); ++q) {
                    if (json[q] == '"' && (q == 0 || json[q - 1] != '\\')) in_s = !in_s;
                    if (in_s) continue;
                    if (json[q] == '{') ++depth;
                    else if (json[q] == '}') {
                        if (--depth == 0) return json.substr(p, q - p + 1);
                    }
                }
            }
        }
        pos = json.find(needle, pos + 1);
    }
    return {};
}

bool nc_json_u32_cpu(const std::string & obj, const std::string & key, uint32_t & out) {
    const std::string needle = "\"" + key + "\"";
    const size_t pos = obj.find(needle);
    if (pos == std::string::npos) return false;
    size_t p = pos + needle.size();
    while (p < obj.size() && (obj[p] == ' ' || obj[p] == ':' || obj[p] == '\t')) ++p;
    if (p >= obj.size() || obj[p] < '0' || obj[p] > '9') return false;
    char * end = nullptr;
    const unsigned long v = std::strtoul(obj.c_str() + p, &end, 10);
    if (end == obj.c_str() + p || v > UINT32_MAX) return false;
    out = static_cast<uint32_t>(v);
    return true;
}

bool nc_json_bool_cpu(const std::string & obj, const std::string & key, bool & out) {
    const std::string needle = "\"" + key + "\"";
    const size_t pos = obj.find(needle);
    if (pos == std::string::npos) return false;
    size_t p = pos + needle.size();
    while (p < obj.size() && (obj[p] == ' ' || obj[p] == ':' || obj[p] == '\t')) ++p;
    if (obj.compare(p, 4, "true") == 0) { out = true; return true; }
    if (obj.compare(p, 5, "false") == 0) { out = false; return true; }
    return false;
}

bool nc_json_f32_cpu(const std::string & obj, const std::string & key, float & out) {
    const std::string needle = "\"" + key + "\"";
    size_t pos = obj.find(needle);
    while (pos != std::string::npos) {
        size_t p = pos + needle.size();
        while (p < obj.size() && (obj[p] == ' ' || obj[p] == '\t' || obj[p] == '\n' || obj[p] == '\r')) ++p;
        if (p < obj.size() && obj[p] == ':') {
            ++p;
            while (p < obj.size() && (obj[p] == ' ' || obj[p] == '\t' || obj[p] == '\n' || obj[p] == '\r')) ++p;
            if (p < obj.size()) {
                const char ch = obj[p];
                if ((ch >= '0' && ch <= '9') || ch == '-' || ch == '+' || ch == '.') {
                    char * end = nullptr;
                    const float val = std::strtof(obj.c_str() + p, &end);
                    if (end != obj.c_str() + p && std::isfinite(val)) {
                        out = val;
                        return true;
                    }
                }
            }
        }
        pos = obj.find(needle, pos + 1);
    }
    return false;
}

bool nc_json_str_cpu(const std::string & obj, const std::string & key, std::string & out) {
    const std::string needle = "\"" + key + "\"";
    size_t pos = obj.find(needle);
    while (pos != std::string::npos) {
        size_t p = pos + needle.size();
        while (p < obj.size() && (obj[p] == ' ' || obj[p] == '\t' || obj[p] == '\n' || obj[p] == '\r')) ++p;
        if (p < obj.size() && obj[p] == ':') {
            ++p;
            while (p < obj.size() && (obj[p] == ' ' || obj[p] == '\t' || obj[p] == '\n' || obj[p] == '\r')) ++p;
            if (p < obj.size() && obj[p] == '"') {
                ++p;
                std::string val;
                for (size_t q = p; q < obj.size(); ++q) {
                    if (obj[q] == '\\' && q + 1 < obj.size()) {
                        val.push_back(obj[++q]);
                        continue;
                    }
                    if (obj[q] == '"') {
                        out = std::move(val);
                        return true;
                    }
                    val.push_back(obj[q]);
                }
            }
        }
        pos = obj.find(needle, pos + 1);
    }
    return false;
}

// Real Inkling 2 role IDs (must match models/ik2/src/tensor_map.h).
enum ik2_cpu_role : uint32_t {
    ik2_tok_embd = 0x24001,
    ik2_tok_embd_norm,
    ik2_output_norm,
    ik2_output,
    ik2_output_res_query,
    ik2_loop_res_query,
    ik2_loop_kv_res_query,
    ik2_attn_norm,
    ik2_ffn_norm,
    ik2_attn_q,
    ik2_attn_k,
    ik2_attn_v,
    ik2_attn_output,
    ik2_attn_gate,
    ik2_attn_k_conv,
    ik2_attn_v_conv,
    ik2_attn_post_conv,
    ik2_ffn_post_conv,
    ik2_attn_q_clip,
    ik2_attn_rel,
    ik2_attn_rel_bias,
    ik2_attn_rel_clip,
    ik2_attn_sink_proj,
    ik2_attn_res_query,
    ik2_ffn_res_query,
    ik2_attn_k_conv_proj,
    ik2_attn_v_conv_proj,
    ik2_attn_q_inp_norm,
    ik2_attn_k_inp_norm,
    ik2_attn_v_inp_norm,
    ik2_loop_attn_down,
    ik2_loop_attn_forget,
    ik2_loop_attn_gain,
    ik2_loop_k_down,
    ik2_loop_k_forget,
    ik2_loop_k_gain,
    ik2_loop_v_down,
    ik2_loop_v_forget,
    ik2_loop_v_gain,
    ik2_loop_mlp_down,
    ik2_loop_mlp_forget,
    ik2_loop_mlp_gain,
    ik2_ffn_gate_inp,
    ik2_exp_probs_b,
    ik2_ffn_gate_up_exps,
    ik2_ffn_gate_exps,
    ik2_ffn_up_exps,
    ik2_ffn_down_exps,
    ik2_ffn_gate_up_scale,
    ik2_ffn_gate_scale,
    ik2_ffn_up_scale,
    ik2_ffn_down_scale
};

struct ik2_cpu_cfg {
    uint32_t n_layer = 0, n_physical_layer = 0, n_embd = 0, n_head = 0, n_kv_head = 0, head_dim = 0;
    uint32_t n_expert = 0, n_expert_used = 0, n_ff = 0, n_vocab = 0, n_vocab_unpadded = 0;
    uint32_t sliding_window = 1024, rel_extent = 1024, rel_extent_swa = 1024, rel_length = 16;
    uint32_t conv_taps = 4, num_loops = 1, loop_core_start = 0, loop_core_end = 0, attn_res_block = 6;
    uint32_t log_scale_floor = 8192;
    float rms_eps = 1e-6f, qk_clip = 22.6274166f, rel_clip = 8.0f, log_scale_alpha = 0.1f;
    float situ_beta = 4.0f, situ_linear_beta = 25.0f, expert_weights_scale = 8.0f, final_logit_softcap = 30.0f;
    bool is_rw = false;
    std::vector<uint8_t> swa_pattern;

    bool is_swa_phys(uint32_t phys) const {
        if (!swa_pattern.empty()) {
            const uint32_t core_len =
                (num_loops > 1 && loop_core_end > loop_core_start) ? (loop_core_end - loop_core_start) : 0u;
            const uint32_t idx = (num_loops > 1 && core_len > 0 && phys >= loop_core_end)
                                     ? (phys + (num_loops - 1u) * core_len)
                                     : phys;
            if (idx < swa_pattern.size()) return swa_pattern[idx] != 0;
        }
        const uint32_t blk = attn_res_block > 0 ? attn_res_block : 6u;
        return ((phys + 1u) % blk) != 0;
    }
};

bool read_u32_or_arr0_cpu(const maya::loader::gguf_source & src, const std::string & key, uint32_t & out) {
    if (src.get_u32(key, out)) return true;
    std::vector<uint64_t> arr;
    if (src.get_array(key, arr) && !arr.empty() && arr[0] <= UINT32_MAX) {
        out = static_cast<uint32_t>(arr[0]);
        return true;
    }
    return false;
}

uint64_t checked_kv_row_values_cpu(uint32_t n_kv_head, uint32_t head_dim) {
    if (n_kv_head == 0u || head_dim == 0u) {
        throw std::runtime_error("cpu_model: KV ring geometry must be nonzero");
    }
    const uint64_t raw_vals = static_cast<uint64_t>(n_kv_head) * static_cast<uint64_t>(head_dim);
    if (raw_vals > std::numeric_limits<uint32_t>::max()) {
        throw std::runtime_error("cpu_model: KV ring row width product overflows 32 bits");
    }
    return raw_vals;
}

uint32_t align_kv_values_cpu(uint64_t raw_vals, maya_kv_format fmt) {
    if (raw_vals == 0u) {
        throw std::runtime_error("cpu_model: KV ring row width must be nonzero");
    }
    if (static_cast<uint32_t>(fmt) < static_cast<uint32_t>(MAYA_KV_F32) ||
        static_cast<uint32_t>(fmt) > static_cast<uint32_t>(MAYA_KV_FP4_HADAMARD)) {
        throw std::runtime_error("cpu_model: unknown KV ring format");
    }
    uint64_t aligned = raw_vals;
    if (fmt == MAYA_KV_FP4_HADAMARD) {
        if (raw_vals > 4096u) {
            throw std::runtime_error("cpu_model: KV ring Hadamard row width exceeds maximum 4096");
        }
        uint64_t p = 16u;
        while (p < raw_vals) p <<= 1u;
        aligned = p;
    } else if (fmt == MAYA_KV_Q8 || fmt == MAYA_KV_FP8 || fmt == MAYA_KV_MLA_FP8) {
        if (raw_vals > static_cast<uint64_t>(std::numeric_limits<uint32_t>::max()) - 31u) {
            throw std::runtime_error("cpu_model: KV ring row width overflows 32-value alignment");
        }
        aligned = ((raw_vals + 31u) / 32u) * 32u;
    } else if (fmt == MAYA_KV_FP4 || fmt == MAYA_KV_MLA_FP4) {
        if (raw_vals > static_cast<uint64_t>(std::numeric_limits<uint32_t>::max()) - 15u) {
            throw std::runtime_error("cpu_model: KV ring row width overflows 16-value alignment");
        }
        aligned = ((raw_vals + 15u) / 16u) * 16u;
    } else if (raw_vals > std::numeric_limits<uint32_t>::max()) {
        throw std::runtime_error("cpu_model: KV ring row width exceeds 32-bit limit");
    }
    if (aligned < raw_vals || aligned > std::numeric_limits<uint32_t>::max()) {
        throw std::runtime_error("cpu_model: KV ring aligned row width out of range");
    }
    if (maya_kv_row_bytes(fmt, static_cast<uint32_t>(aligned)) == 0u) {
        throw std::runtime_error("cpu_model: KV ring format rejected aligned row width");
    }
    return static_cast<uint32_t>(aligned);
}

void nc_q8_quant_dequant_rows_cpu(float * data, uint32_t rows, uint32_t cols) {
    if (!data || rows == 0u || cols == 0u) return;
    auto f32_to_f16 = [](float f) -> uint16_t {
        uint32_t u = 0;
        std::memcpy(&u, &f, sizeof(u));
        const uint32_t s = (u >> 16) & 0x8000u;
        const uint32_t a = u & 0x7fffffffu;
        if (a > 0x7f800000u) return static_cast<uint16_t>(s | 0x7e00u);
        if (a >= 0x477ff000u) return static_cast<uint16_t>(s | 0x7c00u);
        if (a < 0x38800000u) {
            float af = 0.0f;
            std::memcpy(&af, &a, sizeof(af));
            const float r  = af * 16777216.0f;
            const float fl = std::floor(r);
            const float df = r - fl;
            uint32_t    q  = static_cast<uint32_t>(fl);
            if (df > 0.5f || (df == 0.5f && (q & 1u) != 0u)) ++q;
            return static_cast<uint16_t>(s | q);
        }
        const uint32_t r = a + 0xfffu + ((a >> 13) & 1u) - (112u << 23);
        return static_cast<uint16_t>(s | (r >> 13));
    };
    auto f16_to_f32 = [](uint16_t h) -> float {
        const uint32_t s     = static_cast<uint32_t>(h & 0x8000u) << 16;
        const uint32_t e     = (h >> 10) & 0x1fu;
        uint32_t       m     = h & 0x3ffu;
        uint32_t       out_u = 0;
        if (e == 0x1fu) {
            out_u = s | 0x7f800000u | (m << 13) | (m ? 0x400000u : 0u);
        } else if (e == 0u) {
            if (m == 0u) {
                out_u = s;
            } else {
                int ex = -1;
                do {
                    m <<= 1;
                    ++ex;
                } while ((m & 0x400u) == 0u);
                out_u = s | (static_cast<uint32_t>(112 - ex) << 23) | ((m & 0x3ffu) << 13);
            }
        } else {
            out_u = s | ((e + 112u) << 23) | (m << 13);
        }
        float out = 0.0f;
        std::memcpy(&out, &out_u, sizeof(out));
        return out;
    };
    for (uint32_t r = 0u; r < rows; ++r) {
        float * row = data + static_cast<size_t>(r) * cols;
        for (uint32_t d0 = 0u; d0 < cols; d0 += 32u) {
            const uint32_t d1 = std::min<uint32_t>(d0 + 32u, cols);
            float amax = 0.0f;
            for (uint32_t d = d0; d < d1; ++d) {
                if (std::isfinite(row[d])) {
                    const float av = std::fabs(row[d]);
                    if (av > amax) amax = av;
                }
            }
            const uint16_t sf16 = f32_to_f16(amax * (1.0f / 127.0f));
            const float    sc   = f16_to_f32(sf16);
            const float    inv  = (sc > 0.0f && std::isfinite(sc)) ? (1.0f / sc) : 0.0f;
            for (uint32_t d = d0; d < d1; ++d) {
                const float v  = std::isfinite(row[d]) ? row[d] : 0.0f;
                float       qf = (inv > 0.0f) ? q4x_roundf(v * inv) : 0.0f;
                if (qf > 127.0f) qf = 127.0f;
                if (qf < -127.0f) qf = -127.0f;
                row[d] = static_cast<float>(static_cast<int8_t>(static_cast<int32_t>(qf))) * sc;
            }
        }
    }
}

}  // namespace

struct cpu_model::impl {
    loader::Module module;
    maya_arch * instance = nullptr;
    const loader::gguf_source & source;
    const loader::role_binder & binder;
    bool qwen4 = false;
    bool ik2_real_ = false;
    ik2_cpu_cfg ik2_cfg_{};
    bool nc_real_ = false;
    nc_cpu_cfg nc_cfg_{};
    bool glm53_real_ = false;
    glm53_cpu_cfg glm53_cfg_{};
    bool ds4_real_ = false;
    ds4_cpu_cfg ds4_cfg_{};
    struct ds4_src_state {
        std::vector<float> comp_kv_ring;
        std::vector<float> comp_score_ring;
        std::vector<float> ckv_cache;
        std::vector<float> ik_cache;
    };
    std::vector<ds4_src_state> ds4_srcs_;
    std::vector<int32_t> ds4_ctoks_;
    bool hy4_real_ = false;
    struct hy4_cpu_cfg {
        uint32_t n_layer = 0, n_trunk = 0, n_mtp = 0;
        uint32_t E = 0, V = 0, NFF = 0, n_dense_lead = 0;
        uint32_t NE = 0, NEU = 0, FFE = 0, NLAT = 0;
        uint32_t q_lora = 0, kv_lora = 0, k_mla = 0, v_mla = 0, rope_dim = 0, n_swa = 512;
        uint32_t ix_heads = 0, ix_dim = 0, ix_top_k = 0, ix_kpool = 4;
        uint32_t HC = 4;
        float rms_eps = 1e-5f, hc_eps = 1e-6f, hc_mag = 2.0f, eg_eps = 1.1920929e-07f;
        float rope_base = 10000000.0f, rope_base_swa = 10000.0f;
        float w_scale = 1.0f;
        bool w_norm = true;
        std::vector<uint32_t> heads;
        std::vector<uint8_t> is_swa, has_indexer, is_dense;
        std::vector<int32_t> layer_kv_src;
        std::vector<float> swiglu_limit;
        uint32_t eg_modules = 0, eg_ngram = 3, eg_heads = 8, eg_dim = 96;
        int32_t eg_pad = 0;
        int64_t eg_rows = 0;
        std::vector<int32_t> eg_layers, eg_token_map;
        std::vector<uint64_t> eg_mult, eg_primes, eg_offsets;
        const gguf_tensor *ple_table = nullptr;
        const gguf_tensor *out_hc_fn = nullptr, *out_hc_base = nullptr, *out_hc_scale = nullptr;
        int eg_cols() const { return static_cast<int>((eg_ngram > 1 ? eg_ngram - 1u : 0u) * eg_heads); }
        int eg_module_of(uint32_t il) const {
            for (size_t e = 0; e < eg_layers.size(); ++e) {
                if (eg_layers[e] == static_cast<int32_t>(il)) return static_cast<int>(e);
            }
            return -1;
        }
    } hy4_cfg_{};
    std::vector<uint32_t> hy4_token_hist_;
    std::unique_ptr<maya::side::Reader> hy4_eg_scale_reader_;
    bool hy4_eg_scale_probed_ = false;
    uint32_t max_layers_ = 0;
    const gguf_tensor * tok_embd_norm = nullptr;
    loader::geometry_values geom;
    uint32_t n_layer = 0, E = 0, H = 0, KVH = 0, HD = 0, ROT = 0, NE = 0, NEU = 0, NFF = 0, FF_EXP = 0, NS = 0, HC = 0,
             W = 0, V = 0, position = 0;
    uint64_t steps = 0;
    maya::side::Reader * side_reader = nullptr;
    bool kv_ring_on = false;
    bool kv_ring_dirty_ = false;
    uint64_t kv_ring_cells = 0;
    bool kv_spill_on = false;
    uint64_t kv_spill_limit = 0;
    maya_kv_format kv_ring_fmt = MAYA_KV_F32;
    maya_kv_format nc_kv_fmt_  = MAYA_KV_F32;
    static constexpr uint32_t kHy4UnavailableToken = std::numeric_limits<uint32_t>::max();
    std::vector<uint32_t> current_tokens_;
    struct shared_decoded_cache {
        std::mutex mu;
        std::unordered_map<const gguf_tensor *, std::vector<float>> map;
    };
    std::shared_ptr<shared_decoded_cache> decoded_cache_ = std::make_shared<shared_decoded_cache>();
    const gguf_tensor * tok_embd = nullptr;
    const gguf_tensor * out_w = nullptr;
    const gguf_tensor * out_norm = nullptr;
    maya_ops_v1 ops{};

    struct layer_state {
        std::vector<float> k_cache, v_cache, ki_cache, mla_latent, mla_krope;
        std::unique_ptr<maya::kv::Store> kv_store;
        uint32_t kv_store_pad = 0;
        uint32_t kv_store_window = 0;  // 0 = full history (GQA/MLA); >0 = SWA window size
        std::vector<uint8_t> kv_store_unavail;  // 1 = evicted/unavailable row preserved across Q4RM load
        std::vector<float> kda_state;
        bool kda_init = false;
        std::vector<float> gdn_hist, gdn_state;
        bool gdn_init = false;
        std::vector<float> side_pair, side_gate;
        bool side_ready = false;
        std::vector<uint8_t> kv_bytes;
        std::vector<float> kv_decoded;
        maya_epilogue_desc epi_desc{};
        bool has_epi_desc = false;
        bool dense_ffn_step = false;
        bool moe_3d_step = false;
        std::vector<float> k_hist, v_hist, ap_hist, fp_hist;
        bool ik2_hist_init = false;
        std::vector<float> nc_q_ring, nc_k_ring, nc_v_ring, nc_gdp_state;
        bool nc_gdp_init = false;
        std::vector<float> glm53_q_ring, glm53_k_ring, glm53_v_ring, glm53_kda_s;
        std::vector<float> glm53_lat_cache, glm53_ik_cache, glm53_ig_cache;
        bool glm53_kda_init = false;
        std::vector<float> ds4_win_ring;
        std::vector<float> hy4_kv_cache, hy4_ivg_cache, hy4_pooled_cache;
        std::vector<float> last_tap;
    };
    std::vector<layer_state> layers;
    struct slot_context {
        uint32_t position = 0;
        uint64_t steps = 0;
        std::vector<layer_state> layers;
        std::vector<ds4_src_state> ds4_srcs;
        std::vector<int32_t> ds4_ctoks;
        std::vector<uint32_t> hy4_token_hist;
        // Phase 3 cross-slot shared prefix + compact private suffix tracking:
        std::vector<uint32_t> slot_tokens;
        uint32_t shared_prefix_tokens = 0;
        std::vector<maya::kv::Hash128> chain_hashes;
        std::vector<maya::kv::Hash128> pinned_blocks;
        maya::kv::Hash128 pinned_checkpoint{};
        std::vector<uint8_t> parked_suffix_blob;
        uint32_t parked_suffix_begin = 0;
        uint32_t parked_suffix_rows = 0;
        bool is_parked_prefix_mode = false;
        std::string prefix_seal_key;
        bool prefix_mixed_private = false;
        // Per-slot verify window snapshots (#2238/#2240 + B6 + Finding 02):
        bool win_active = false;
        uint32_t win_pos0 = 0;
        uint32_t win_T = 0;
        uint64_t win_gen = 0;
        uint64_t win_owner_lifetime = 0;
        uint64_t win_prefix_ver = 0;
        std::vector<uint8_t> win_pre_snap;
        std::vector<std::vector<uint8_t>> win_snaps;
        // Slot ownership, prefix lineage, and quarantine state (Findings 02, 07):
        uint64_t owner_lifetime = 0;
        uint64_t prefix_version = 1;
        std::vector<uint64_t> history_hashes{maya::exec::kPrefixHistoryInit};
        bool poisoned = false;
        bool initialized = false;
    };
    std::vector<slot_context> slots_;
    uint32_t active_slot_ = 0;
    uint64_t next_slot_lifetime_ = 2u;
    uint64_t active_slot_lifetime_ = 1u;
    uint64_t active_prefix_version_ = 1u;
    uint64_t next_win_gen_ = 1u;
    bool win_active_ = false;
    uint32_t win_pos0_ = 0;
    uint32_t win_T_ = 0;
    uint64_t win_gen_ = 0;
    uint64_t win_owner_lifetime_ = 0;
    uint64_t win_prefix_ver_ = 0;
    std::vector<uint8_t> win_pre_snap_;
    std::vector<std::vector<uint8_t>> win_snaps_;
    std::vector<uint64_t> history_hashes_{maya::exec::kPrefixHistoryInit};
    bool active_slot_poisoned_ = false;

    // Phase 3 shared prefix pool state across all slots of this cpu_model.
    bool prefix_sharing_ = false;
    maya::kv::PrefixBlockPoolConfig prefix_pool_cfg_{};
    std::shared_ptr<maya::kv::PrefixBlockPool> prefix_pool_;
    std::vector<uint32_t> active_slot_tokens_;
    uint32_t active_shared_prefix_tokens_ = 0;
    std::vector<maya::kv::Hash128> active_chain_hashes_;
    std::vector<maya::kv::Hash128> active_pinned_blocks_;
    maya::kv::Hash128 active_pinned_checkpoint_{};
    std::vector<maya::kv::Hash128> active_kv_chain_hashes_;
    std::string active_prefix_seal_key_;
    bool active_prefix_mixed_private_ = false;
    uint64_t prefix_tokens_reused_total_ = 0;
    uint64_t forwarded_tokens_total_ = 0;

    // Live batched decode state, graph key tracker, #2199 ParLookupGate, #2241 NC JSON lookup.
    maya::exec::BatchGraphKeyCache batch_key_cache_{};
    uint64_t batch_graph_generation_ = 1u;
    uint32_t last_batch_active_mask_ = 0u;
    uint64_t last_batch_slots_hash_ = 0u;
    q4::par_lookup_gate par_lookup_gate_{};
    std::shared_ptr<q4::nc_json_lookup_table> nc_lookup_json_;

    bool is_worker_lane_ = false;
    std::vector<std::unique_ptr<impl>> batch_lanes_;
    std::vector<int32_t> lane_owner_;
    std::unique_ptr<maya::exec::BatchThreadPool> batch_pool_;
    std::vector<float> res_, streams_, normed_, mixer_in_, epi_act_, ffn_out_, mixer_out_;
    uint32_t T = 0;
    bool step_hc = false;
    bool generic_step_mutated_ = false;
    bool ablate_active_ = false;
    q4::steer_table steer_{};
    const std::atomic<bool> *cancel_flag_ = nullptr;
    std::function<void(uint32_t, bool)> slot_reload_hook_;
    uint64_t batch_lane_flush_count_ = 0u;
    // Finding 46: Process-unique monotonic lifetime token retired on teardown so
    // reconstructed owners at reused addresses never inherit stale unusable marks.
    uint64_t unusable_owner_token_ = maya::exec::allocate_owner_lifetime_token();
    // Finding 40: Pre-prepared cancellation base bound BEFORE mutation so layer checks
    // throw zero-allocation copies under OOM.
    const q4::request_cancelled *prepared_cancel_exc_ = nullptr;

    const q4::request_cancelled &prepare_cancel_exc() {
        if (prepared_cancel_exc_ == nullptr) {
            prepared_cancel_exc_ = &maya::exec::BatchCancelledException::ensure_zero_alloc_base();
        }
        return *prepared_cancel_exc_;
    }

    [[noreturn]] void throw_prepared_cancel() const {
        if (prepared_cancel_exc_ != nullptr) {
            throw q4::request_cancelled(*prepared_cancel_exc_);
        }
        throw q4::request_cancelled(maya::exec::BatchCancelledException::ensure_zero_alloc_base());
    }

    bool is_cancelled() const noexcept {
        return cancel_flag_ != nullptr && cancel_flag_->load(std::memory_order_relaxed);
    }
    void check_cancel() const {
        if (is_cancelled()) throw_prepared_cancel();
    }

    void apply_ablate_write(uint32_t il, float * delta, uint32_t n_rows, uint32_t dim) const {
        if (!ablate_active_ || !delta || n_rows == 0 || dim == 0) return;
        if (q4::ablate_capture_on()) {
            q4::ablate_capture_record(n_rows, delta + static_cast<size_t>(n_rows - 1u) * dim, dim);
            return;
        }
        q4::steer_rows(steer_, static_cast<int64_t>(il), delta, n_rows, dim);
    }
    const char * fail_fn = "";
    uint32_t fail_layer = 0;

    impl(const loader::Module & m, maya_arch * a, const loader::gguf_source & s, const loader::role_binder & b, uint32_t n,
         const loader::geometry_values & g,
         std::shared_ptr<shared_decoded_cache> shared_dec = nullptr,
         std::shared_ptr<maya::kv::PrefixBlockPool> shared_pool = nullptr,
         bool worker_lane = false)
        : module(m), instance(a), source(s), binder(b),
          qwen4(m && m->id && std::strcmp(m->id, "qwen4moe") == 0), geom(g), n_layer(n),
          is_worker_lane_(worker_lane) {
        if (shared_dec) decoded_cache_ = std::move(shared_dec);
        if (shared_pool) {
            prefix_pool_ = std::move(shared_pool);
            prefix_sharing_ = true;
        }
        initialize();
        if (!is_worker_lane_) {
            if (m && m->id && std::strcmp(m->id, "ds4") == 0) {
                par_lookup_gate_.set_config(q4::par_lookup_gate::from_env());
            }
            if (m && m->id && std::strcmp(m->id, "nemochonk") == 0) {
                try {
                    nc_lookup_json_ = q4::nc_json_lookup_table::from_env();
                } catch (...) {
                    nc_lookup_json_.reset();
                }
            }
        }
    }
    ~impl() {
        maya::exec::retire_local_unusable_owner_token(unusable_owner_token_);
    }
    void initialize();
    void init_ik2_real();
    std::vector<float> forward_ik2_real(const uint32_t * tokens, uint32_t count, const float * embd_override = nullptr);
    void init_nc_real();
    std::vector<float> forward_nc_real(const uint32_t * tokens, uint32_t count, const float * embd_override = nullptr);
    void init_glm53_real();
    std::vector<float> forward_glm53_real(const uint32_t * tokens, uint32_t count, const float * embd_override = nullptr);
    void init_ds4_real();
    std::vector<float> forward_ds4_real(const uint32_t * tokens, uint32_t count, const float * embd_override = nullptr);
    void init_hy4_real();
    std::vector<float> forward_hy4_real(const uint32_t * tokens, uint32_t count, const float * embd_override = nullptr);
    void decode_row_f32(const gguf_tensor * t, uint64_t row_idx, float * dst) const {
        if (!t || !t->data) throw std::runtime_error("CPU reference: null tensor");
        const int64_t row_w = t->ne[0];
        const uint8_t * p = static_cast<const uint8_t *>(t->data);
        if (t->type == q4::T_F32) {
            const uint8_t * rp = p + row_idx * static_cast<uint64_t>(row_w) * 4u;
            for (int64_t i = 0; i < row_w; ++i) dst[i] = read_f32_le(rp + static_cast<size_t>(i) * 4u);
        } else if (t->type == q4::T_BF16) {
            const uint8_t * rp = p + row_idx * static_cast<uint64_t>(row_w) * 2u;
            for (int64_t i = 0; i < row_w; ++i) {
                const uint8_t * q = rp + static_cast<size_t>(i) * 2u;
                dst[i] = bf16_to_float(static_cast<uint16_t>(q[0] | (q[1] << 8)));
            }
        } else if (t->type == q4::T_F16) {
            const uint8_t * rp = p + row_idx * static_cast<uint64_t>(row_w) * 2u;
            for (int64_t i = 0; i < row_w; ++i) {
                const uint8_t * q = rp + static_cast<size_t>(i) * 2u;
                dst[i] = half_to_float(static_cast<uint16_t>(q[0] | (q[1] << 8)));
            }
        } else if (q4::quant_can_dequantize(t->type)) {
            const uint64_t rb = q4::row_bytes(t->type, row_w);
            q4::dequantize_row(t->type, p + row_idx * rb, dst, row_w);
        } else {
            throw std::runtime_error("CPU reference: unsupported row type " + std::string(q4::type_name(t->type)));
        }
    }
    mutable std::once_flag                    cpu_fast_once_;
    mutable const q4::cpu::lane              *cpu_lane_ = nullptr;
    mutable std::unique_ptr<q4::thread_pool>  cpu_pool_;

    void ensure_cpu_fast() const {
        std::call_once(cpu_fast_once_, [&]() {
            cpu_lane_ = &q4::cpu::default_lane();
            int n_thr = 0;
            if (const char * env = std::getenv("MAYA_CPU_THREADS")) {
                const int parsed = std::atoi(env);
                if (parsed > 0) n_thr = parsed;
            }
            cpu_pool_ = std::make_unique<q4::thread_pool>(n_thr);
        });
    }

    static bool is_hybrid_sprint_type(uint32_t type, int64_t in) noexcept {
        switch (type) {
            case q4::T_Q4_0:
            case q4::T_Q8_0:
            case q4::T_MXFP4:
                return (in % 32) == 0;
            case q4::T_Q4_K:
            case q4::T_Q6_K:
            case q4::T_IQ3_XXS:
            case q4::T_IQ3_S:
            case q4::T_IQ2_XXS:
            case q4::T_IQ2_XS:
            case q4::T_IQ2_S:
            case q4::T_IQ1_S:
            case q4::T_IQ1_M:
                return (in % 256) == 0;
            default:
                return false;
        }
    }

    bool try_fast_mat_proj(const gguf_tensor * t, uint64_t row_base, int64_t out_rows, const float * x,
                           uint32_t rows, float * y) const {
        if (!t || !t->data || rows == 0u) return false;
        const int64_t in = t->ne[0];
        if (in < 256 || out_rows < 32) return false;
        const size_t rb = static_cast<size_t>(q4::row_bytes(t->type, in));
        if (rb == 0u) return false;
        const uint8_t * base = static_cast<const uint8_t *>(t->data) + row_base * static_cast<uint64_t>(rb);
        q4::cpu::wmat_view w{};
        w.data  = base;
        w.type  = t->type;
        w.n_in  = in;
        w.n_out = out_rows;
        w.rb    = rb;
        if (is_hybrid_sprint_type(t->type, in)) {
            ensure_cpu_fast();
            q4::cpu::hybrid_gemm(w, x, in, static_cast<int64_t>(rows), y, out_rows, cpu_pool_.get());
            return true;
        }
        if (q4::cpu::has_kernels(t->type)) {
            const int64_t ablk = q4::cpu::act_block(q4::cpu::act_format_of(t->type));
            if (ablk > 0 && (in % ablk) == 0) {
                ensure_cpu_fast();
                if (rows == 1u) {
                    q4::cpu::matvec(*cpu_lane_, cpu_pool_.get(), w, x, y);
                } else {
                    q4::cpu::matmul(*cpu_lane_, cpu_pool_.get(), w, x, in, static_cast<int64_t>(rows), y, out_rows);
                }
                return true;
            }
        }
        return false;
    }

    void mvec_slice_otf(const gguf_tensor * t, uint64_t slice_idx, const float * x, float * y) const {
        const int64_t in = t->ne[0];
        const int64_t out_rows = t->ne[1];
        const uint64_t row_base = slice_idx * static_cast<uint64_t>(out_rows);
        if (try_fast_mat_proj(t, row_base, out_rows, x, 1u, y)) return;
        std::vector<float> row_buf(static_cast<size_t>(in));
        for (int64_t o = 0; o < out_rows; ++o) {
            decode_row_f32(t, row_base + static_cast<uint64_t>(o), row_buf.data());
            y[o] = static_cast<float>(dot_d(row_buf.data(), x, in));
        }
    }
    std::vector<float> project_otf(const gguf_tensor * t, const float * x, uint32_t rows) const {
        const int64_t in = t->ne[0];
        const int64_t out_rows = t->ne[1];
        std::vector<float> y(static_cast<size_t>(rows) * static_cast<size_t>(out_rows));
        if (try_fast_mat_proj(t, 0u, out_rows, x, rows, y.data())) return y;
        std::vector<float> row_buf(static_cast<size_t>(in));
        for (int64_t o = 0; o < out_rows; ++o) {
            decode_row_f32(t, static_cast<uint64_t>(o), row_buf.data());
            for (uint32_t r = 0; r < rows; ++r) {
                y[static_cast<size_t>(r) * static_cast<size_t>(out_rows) + static_cast<size_t>(o)] =
                    static_cast<float>(dot_d(row_buf.data(), x + static_cast<size_t>(r) * static_cast<size_t>(in), in));
            }
        }
        return y;
    }
    void reset();
    std::vector<float> forward(const uint32_t * tokens, uint32_t count, bool allow_prefix_attach = true,
                               bool allow_prefix_seal = true);
    std::vector<float> forward_unwrapped(const uint32_t * tokens, uint32_t count);
    std::vector<float> forward_embd(const float * embd, uint32_t count);

    maya::exec::state_variant state_kind() const {
        if (ik2_real_) return maya::exec::state_variant::ik2;
        if (nc_real_) return maya::exec::state_variant::nc;
        if (glm53_real_) return maya::exec::state_variant::glm53;
        if (ds4_real_) return maya::exec::state_variant::ds4;
        if (hy4_real_) return maya::exec::state_variant::hy4;
        return maya::exec::state_variant::generic;
    }

    bool supports_kv_ring() const noexcept {
        return !qwen4 && !ik2_real_ && !nc_real_ && !glm53_real_ && !ds4_real_ && !hy4_real_;
    }

    enum class generic_attn_kind : uint8_t {
        none = 0,
        gqa  = 1,
        swa  = 2,
        mla  = 3,
        msa  = 4,
    };

    struct generic_layer_kv_spec {
        generic_attn_kind kind = generic_attn_kind::none;
        bool uses_ring = false;
        uint32_t raw_ring_w = 0u;
        uint32_t expected_pad = 0u;
        uint32_t expected_window = 0u;
        uint32_t vec_k_w = 0u;
        uint32_t vec_v_w = 0u;
        uint32_t vec_ki_w = 0u;
        uint32_t vec_mla_lat_w = 0u;
        uint32_t vec_mla_rope_w = 0u;
    };

    generic_layer_kv_spec describe_generic_layer_kv(uint32_t il) const {
        generic_layer_kv_spec spec{};
        if (!supports_kv_ring() || il >= n_layer) return spec;
        if (role(il, recipe::role_msa_index_k) != nullptr || role(il, recipe::role_msa_q) != nullptr) {
            spec.kind = generic_attn_kind::msa;
            spec.uses_ring = false;
            spec.vec_k_w = E;
            spec.vec_v_w = E;
            const gguf_tensor *ik = role(il, recipe::role_msa_index_k);
            spec.vec_ki_w = (ik && ik->ne[1] > 0) ? static_cast<uint32_t>(ik->ne[1]) : 32u;
            return spec;
        }
        if (role(il, recipe::role_swa_q) != nullptr) {
            spec.kind = generic_attn_kind::swa;
            spec.uses_ring = true;
            spec.raw_ring_w = KVH * HD;
            spec.expected_pad = align_kv_values(spec.raw_ring_w, kv_ring_fmt);
            spec.expected_window = W ? W : 128u;
            spec.vec_k_w = KVH * HD;
            spec.vec_v_w = KVH * HD;
            return spec;
        }
        if (role(il, recipe::role_mla_q_a) != nullptr) {
            spec.kind = generic_attn_kind::mla;
            spec.uses_ring = true;
            const gguf_tensor *ka = role(il, recipe::role_mla_kv_a);
            const gguf_tensor *kb = role(il, recipe::role_mla_kv_b);
            const uint32_t lat_w = (ka && ka->ne[1] > 0) ? static_cast<uint32_t>(ka->ne[1]) : HD;
            const uint32_t rope_w = (kb && kb->ne[1] > 0) ? static_cast<uint32_t>(kb->ne[1]) : (ROT ? ROT : 32u);
            spec.raw_ring_w = std::max(lat_w, rope_w);
            spec.expected_pad = align_kv_values(spec.raw_ring_w, kv_ring_fmt);
            spec.expected_window = 0u;
            spec.vec_mla_lat_w = lat_w;
            spec.vec_mla_rope_w = rope_w;
            return spec;
        }
        if (role(il, recipe::role_gqa_q) != nullptr) {
            spec.kind = generic_attn_kind::gqa;
            spec.uses_ring = true;
            spec.raw_ring_w = H * HD;
            spec.expected_pad = align_kv_values(spec.raw_ring_w, kv_ring_fmt);
            spec.expected_window = 0u;
            spec.vec_k_w = E;
            spec.vec_v_w = E;
            return spec;
        }
        return spec;
    }

    // Findings 09 & 47: Verify that recording `count` tokens at `slot_pos` on ring-backed layers
    // will NOT evict rows needed by any valid keep_pos in [slot_pos, slot_pos + count).
    // Uses the full executed generic layer range [0, n_layer) matching forward_unwrapped (step.end = n_layer).
    bool can_record_window_on_rings(uint32_t slot_pos, const std::vector<layer_state> &slot_layers,
                                    uint32_t count) const {
        if (!kv_ring_on || !supports_kv_ring() || count == 0u) return true;
        const uint64_t final_pos = static_cast<uint64_t>(slot_pos) + static_cast<uint64_t>(count);
        for (uint32_t il = 0; il < n_layer; ++il) {
            const auto spec = describe_generic_layer_kv(il);
            if (!spec.uses_ring) continue;
            const layer_state *st = (il < slot_layers.size()) ? &slot_layers[il] : nullptr;
            const uint64_t cap = (st && st->kv_store) ? st->kv_store->capacity()
                                                      : (kv_ring_cells > 0u ? kv_ring_cells : 16u);
            uint64_t retained = cap;
            if (kv_spill_on) {
                if (kv_spill_limit == 0u) {
                    retained = std::numeric_limits<uint64_t>::max();
                } else {
                    const uint64_t tbytes =
                        (st && st->kv_store)
                            ? st->kv_store->token_bytes()
                            : (2ull * static_cast<uint64_t>(maya_kv_row_bytes(kv_ring_fmt, spec.expected_pad)));
                    const uint64_t spill_rows = (tbytes > 0u) ? (kv_spill_limit / tbytes) : 0u;
                    retained = (spill_rows > std::numeric_limits<uint64_t>::max() - cap)
                                   ? std::numeric_limits<uint64_t>::max()
                                   : (cap + spill_rows);
                }
            }
            const uint64_t win = spec.expected_window;
            if (slot_pos > 0u && st && st->kv_store) {
                const uint64_t req_lo0 =
                    (win > 0u && static_cast<uint64_t>(slot_pos) + 1u > win)
                        ? (static_cast<uint64_t>(slot_pos) + 1u - win)
                        : 0u;
                for (uint64_t j = req_lo0; j < slot_pos; ++j) {
                    if (!kv_store_row_available(*st, j)) return false;
                }
            }
            for (uint32_t k = 0u; k < count; ++k) {
                const uint64_t kp = static_cast<uint64_t>(slot_pos) + k;
                if (kp == 0u) continue;
                const uint64_t req_lo = (win > 0u && kp + 1u > win) ? (kp + 1u - win) : 0u;
                if (retained < final_pos && (final_pos - retained) > req_lo) {
                    return false;
                }
            }
        }
        return true;
    }

    static bool kv_store_row_available(const layer_state &st, uint64_t pos) {
        if (!st.kv_store || pos >= st.kv_store->tokens()) return false;
        if (pos < st.kv_store_unavail.size() && st.kv_store_unavail[static_cast<size_t>(pos)] != 0u) {
            return false;
        }
        return st.kv_store->is_resident(pos) || st.kv_store->is_spilled(pos);
    }

    static void kv_store_fetch_checked(layer_state &st, uint64_t pos, float *fk, float *fv, bool reload) {
        if (!kv_store_row_available(st, pos)) {
            throw std::runtime_error("kv cache: required row was evicted and is unavailable");
        }
        st.kv_store->fetch(pos, fk, fv, reload);
    }

    const impl *authoritative_lane_for_slot(uint32_t slot) const noexcept {
        for (size_t k = 0; k < lane_owner_.size() && k < batch_lanes_.size(); ++k) {
            if (lane_owner_[k] == static_cast<int32_t>(slot) && batch_lanes_[k]) {
                return batch_lanes_[k].get();
            }
        }
        return nullptr;
    }

    maya::exec::StateHeader make_state_header(uint32_t magic) const {
        maya::exec::StateHeader h{};
        h.magic       = magic;
        h.version     = maya::exec::kPluginStateVer;
        h.module_id   = (module && module->id) ? std::string(module->id) : std::string();
        h.variant     = static_cast<uint32_t>(state_kind());
        h.n_layer     = n_layer;
        h.stage_begin = 0;
        h.stage_end   = n_layer;
        h.n_embd      = E;
        h.n_vocab     = V;
        // Finding 25: Record the actual active KV ring format so cross-format loads fail closed.
        h.kv_format   = static_cast<uint32_t>((kv_ring_on && supports_kv_ring()) ? kv_ring_fmt : MAYA_KV_F32);
        h.position    = position;
        h.steps       = steps;
        return h;
    }

    static uint32_t gcd_u32(uint32_t a, uint32_t b) noexcept {
        while (b != 0u) {
            const uint32_t t = a % b;
            a = b;
            b = t;
        }
        return a ? a : 1u;
    }

    static uint32_t lcm_u32(uint32_t a, uint32_t b) noexcept {
        if (a == 0u || b == 0u) return std::max(a, b);
        return (a / gcd_u32(a, b)) * b;
    }

    uint32_t prefix_align() const {
        uint32_t al = prefix_pool_ ? prefix_pool_->block_tokens() : prefix_pool_cfg_.block_tokens;
        if (al == 0u) al = maya::kv::kDefaultPrefixBlockTokens;
        if (glm53_real_ && glm53_cfg_.indexer_kpool > 1u) al = lcm_u32(al, glm53_cfg_.indexer_kpool);
        if (hy4_real_ && hy4_cfg_.ix_kpool > 1u) al = lcm_u32(al, hy4_cfg_.ix_kpool);
        if (ds4_real_) {
            for (uint32_t r : ds4_cfg_.layer_ratio) {
                if (r > 1u) al = lcm_u32(al, r);
            }
        }
        return al;
    }

    uint64_t current_steering_digest() const noexcept {
        return maya::exec::compute_steering_identity_digest(
            ablate_active_, steer_.add, steer_.n_embd, steer_.scale, steer_.dir);
    }

    void retire_verify_window() noexcept {
        win_active_ = false;
        win_pos0_ = 0u;
        win_T_ = 0u;
        win_gen_ = 0u;
        win_owner_lifetime_ = 0u;
        win_prefix_ver_ = 0u;
        win_pre_snap_.clear();
        win_snaps_.clear();
    }

    void require_not_poisoned(const char *op) const {
        if (active_slot_poisoned_) {
            throw std::runtime_error(std::string("cpu_model::") + op +
                                     ": slot is quarantined after irreversible error; call reset() or free_slot()");
        }
    }

    slot_context make_fresh_slot_context() {
        slot_context sc{};
        sc.layers.resize(n_layer);
        if (ds4_real_) sc.ds4_srcs.resize(ds4_cfg_.n_srcs);
        sc.owner_lifetime = next_slot_lifetime_++;
        sc.prefix_version = 1u;
        sc.history_hashes.assign(1u, maya::exec::kPrefixHistoryInit);
        sc.poisoned = false;
        sc.initialized = true;
        return sc;
    }

    std::string prefix_model_key() const {
        std::string k = (module && module->id) ? std::string(module->id) : std::string("mod");
        k += "|" + source.architecture();
        k += "|v" + std::to_string(static_cast<uint32_t>(state_kind()));
        k += "|L" + std::to_string(n_layer) + "/" + std::to_string(max_layers_);
        k += "|E" + std::to_string(E) + "|V" + std::to_string(V);
        k += "|ab" + std::to_string(ablate_active_ ? 1 : 0);
        if (ablate_active_) {
            const uint64_t sh = current_steering_digest();
            k += "|st" + std::to_string(sh);
        }
        return k;
    }

    uint32_t prefix_kv_fmt_code() const {
        return static_cast<uint32_t>(MAYA_KV_F32);
    }

    uint32_t ds4_src_ratio(size_t si) const {
        if (!ds4_real_) return 0u;
        for (size_t il = 0; il < ds4_cfg_.layer_src.size(); ++il) {
            if (ds4_cfg_.layer_src[il] == static_cast<int32_t>(si) && ds4_cfg_.layer_ratio[il] > 0u) {
                return ds4_cfg_.layer_ratio[il];
            }
        }
        return 0u;
    }

    void unpin_vectors(std::vector<maya::kv::Hash128> &blks, maya::kv::Hash128 &cp) noexcept {
        if (prefix_pool_) {
            for (const auto &h : blks) {
                try { prefix_pool_->release_block(h); } catch (...) {}
            }
            if (!cp.is_zero()) {
                try { prefix_pool_->release_checkpoint(cp); } catch (...) {}
            }
        }
        blks.clear();
        cp = {};
    }

    void set_prefix_sharing(bool enable, uint32_t block_tokens) {
        if (enable && kv_ring_on) {
            throw std::runtime_error("cpu_model: prefix_sharing is unsupported while KV ring is enabled");
        }
        if (steps > 0u) {
            throw std::runtime_error("cpu_model: cannot change prefix_sharing after first forward");
        }
        prefix_sharing_ = enable;
        if (block_tokens > 0u) prefix_pool_cfg_.block_tokens = block_tokens;
        if (enable) {
            prefix_pool_ = std::make_shared<maya::kv::PrefixBlockPool>(prefix_pool_cfg_);
        } else {
            prefix_pool_.reset();
        }
    }

    void set_prefix_pool_config(const maya::kv::PrefixBlockPoolConfig &cfg) {
        if (steps > 0u) {
            throw std::runtime_error("cpu_model: cannot change prefix_pool_config after first forward");
        }
        prefix_pool_cfg_ = cfg;
        if (prefix_sharing_) {
            prefix_pool_ = std::make_shared<maya::kv::PrefixBlockPool>(prefix_pool_cfg_);
        }
    }

    // Encode rows [tok_begin .. tok_begin + tok_count) of one layer's KV/MLA/indexer vectors.
    void encode_layer_kv_slice(uint32_t il, uint32_t tok_begin, uint32_t tok_count, uint32_t cur_pos,
                               std::vector<uint8_t> &out) const {
        out.clear();
        maya::exec::StateWriter w(out);
        const layer_state &st = layers[il];
        auto put_tok_vec = [&](const std::vector<float> &v) {
            if (cur_pos == 0u || v.empty() || (v.size() % cur_pos) != 0u) {
                w.u32(0u);
                w.bytes(nullptr, 0u);
                return;
            }
            const size_t stride = v.size() / cur_pos;
            w.u32(static_cast<uint32_t>(stride));
            const size_t off = static_cast<size_t>(tok_begin) * stride;
            const size_t cnt = static_cast<size_t>(tok_count) * stride;
            w.bytes((cnt > 0u && off + cnt <= v.size()) ? (v.data() + off) : nullptr,
                    (cnt > 0u && off + cnt <= v.size()) ? (cnt * sizeof(float)) : 0u);
        };
        put_tok_vec(st.k_cache);
        put_tok_vec(st.v_cache);
        put_tok_vec(st.ki_cache);
        put_tok_vec(st.mla_latent);
        put_tok_vec(st.mla_krope);
        put_tok_vec(st.glm53_lat_cache);
        put_tok_vec(st.glm53_ik_cache);
        put_tok_vec(st.glm53_ig_cache);
        put_tok_vec(st.hy4_kv_cache);
        put_tok_vec(st.hy4_ivg_cache);
        // hy4_pooled_cache has (pos / KP) rows of hy4_cfg_.ix_dim floats.
        if (hy4_real_ && hy4_cfg_.ix_kpool > 0u && !st.hy4_pooled_cache.empty()) {
            const uint32_t KP = hy4_cfg_.ix_kpool;
            const size_t stride = hy4_cfg_.ix_dim;
            const uint32_t p_begin = tok_begin / KP;
            const uint32_t p_end   = (tok_begin + tok_count) / KP;
            const uint32_t p_cnt   = p_end > p_begin ? (p_end - p_begin) : 0u;
            w.u32(static_cast<uint32_t>(stride));
            const size_t off = static_cast<size_t>(p_begin) * stride;
            const size_t cnt = static_cast<size_t>(p_cnt) * stride;
            w.bytes((cnt > 0u && off + cnt <= st.hy4_pooled_cache.size()) ? (st.hy4_pooled_cache.data() + off) : nullptr,
                    (cnt > 0u && off + cnt <= st.hy4_pooled_cache.size()) ? (cnt * sizeof(float)) : 0u);
        } else {
            w.u32(0u);
            w.bytes(nullptr, 0u);
        }
    }

    void decode_layer_kv_slice(uint32_t il, uint32_t tok_begin, uint32_t tok_count,
                               const uint8_t *data, size_t nbytes) {
        maya::exec::StateReader r(data, nbytes);
        layer_state &st = layers[il];
        auto get_tok_vec = [&](std::vector<float> &v) {
            const uint32_t stride = r.u32();
            size_t nb = 0;
            const uint8_t *p = r.slice(nb);
            if (stride == 0u || nb == 0u) return;
            const size_t need = static_cast<size_t>(tok_begin + tok_count) * stride;
            if (v.size() < need) v.resize(need, 0.0f);
            std::memcpy(v.data() + static_cast<size_t>(tok_begin) * stride, p, nb);
        };
        get_tok_vec(st.k_cache);
        get_tok_vec(st.v_cache);
        get_tok_vec(st.ki_cache);
        get_tok_vec(st.mla_latent);
        get_tok_vec(st.mla_krope);
        get_tok_vec(st.glm53_lat_cache);
        get_tok_vec(st.glm53_ik_cache);
        get_tok_vec(st.glm53_ig_cache);
        get_tok_vec(st.hy4_kv_cache);
        get_tok_vec(st.hy4_ivg_cache);
        {
            const uint32_t stride = r.u32();
            size_t nb = 0;
            const uint8_t *p = r.slice(nb);
            if (stride > 0u && nb > 0u && hy4_real_ && hy4_cfg_.ix_kpool > 0u) {
                const uint32_t KP = hy4_cfg_.ix_kpool;
                const uint32_t p_begin = tok_begin / KP;
                const uint32_t p_end   = (tok_begin + tok_count) / KP;
                const size_t need = static_cast<size_t>(p_end) * stride;
                if (st.hy4_pooled_cache.size() < need) st.hy4_pooled_cache.resize(need, 0.0f);
                std::memcpy(st.hy4_pooled_cache.data() + static_cast<size_t>(p_begin) * stride, p, nb);
            }
        }
        r.require_eof();
    }

    void encode_ds4_src_kv_slice(size_t si, uint32_t tok_begin, uint32_t tok_count, uint32_t cur_pos,
                                 std::vector<uint8_t> &out) const {
        out.clear();
        maya::exec::StateWriter w(out);
        const ds4_src_state &ss = ds4_srcs_[si];
        const uint32_t ratio = ds4_src_ratio(si);
        const uint32_t old_rows = (ratio > 0u) ? (cur_pos / ratio) : 0u;
        const uint32_t r_begin  = (ratio > 0u) ? (tok_begin / ratio) : 0u;
        const uint32_t r_end    = (ratio > 0u) ? ((tok_begin + tok_count) / ratio) : 0u;
        const uint32_t r_cnt    = r_end > r_begin ? (r_end - r_begin) : 0u;
        auto put_vec = [&](const std::vector<float> &v) {
            if (old_rows == 0u || v.empty() || (v.size() % old_rows) != 0u) {
                w.u32(0u);
                w.bytes(nullptr, 0u);
                return;
            }
            const size_t stride = v.size() / old_rows;
            w.u32(static_cast<uint32_t>(stride));
            const size_t off = static_cast<size_t>(r_begin) * stride;
            const size_t cnt = static_cast<size_t>(r_cnt) * stride;
            w.bytes((cnt > 0u && off + cnt <= v.size()) ? (v.data() + off) : nullptr,
                    (cnt > 0u && off + cnt <= v.size()) ? (cnt * sizeof(float)) : 0u);
        };
        put_vec(ss.ckv_cache);
        put_vec(ss.ik_cache);
    }

    void decode_ds4_src_kv_slice(size_t si, uint32_t tok_begin, uint32_t tok_count,
                                 const uint8_t *data, size_t nbytes) {
        maya::exec::StateReader r(data, nbytes);
        ds4_src_state &ss = ds4_srcs_[si];
        const uint32_t ratio = ds4_src_ratio(si);
        const uint32_t r_begin = (ratio > 0u) ? (tok_begin / ratio) : 0u;
        const uint32_t r_end   = (ratio > 0u) ? ((tok_begin + tok_count) / ratio) : 0u;
        auto get_vec = [&](std::vector<float> &v) {
            const uint32_t stride = r.u32();
            size_t nb = 0;
            const uint8_t *p = r.slice(nb);
            if (stride == 0u || nb == 0u) return;
            const size_t need = static_cast<size_t>(r_end) * stride;
            if (v.size() < need) v.resize(need, 0.0f);
            std::memcpy(v.data() + static_cast<size_t>(r_begin) * stride, p, nb);
        };
        get_vec(ss.ckv_cache);
        get_vec(ss.ik_cache);
        r.require_eof();
    }

    void trim_active_kv_to(uint32_t new_pos, uint32_t old_pos) {
        auto trim_v = [&](std::vector<float> &v) {
            if (v.empty()) return;
            if (new_pos == 0u) {
                v.clear();
                return;
            }
            if (old_pos > 0u && (v.size() % old_pos) == 0u) {
                v.resize(static_cast<size_t>(new_pos) * (v.size() / old_pos));
            }
        };
        for (layer_state &st : layers) {
            trim_v(st.k_cache);
            trim_v(st.v_cache);
            trim_v(st.ki_cache);
            trim_v(st.mla_latent);
            trim_v(st.mla_krope);
            trim_v(st.glm53_lat_cache);
            trim_v(st.glm53_ik_cache);
            trim_v(st.glm53_ig_cache);
            trim_v(st.hy4_kv_cache);
            trim_v(st.hy4_ivg_cache);
            if (hy4_real_ && hy4_cfg_.ix_kpool > 0u && !st.hy4_pooled_cache.empty()) {
                st.hy4_pooled_cache.resize(static_cast<size_t>(new_pos / hy4_cfg_.ix_kpool) * hy4_cfg_.ix_dim);
            }
            if (st.kv_store) {
                if (new_pos == 0u) {
                    st.kv_store.reset();
                    st.kv_store_pad = 0u;
                    st.kv_store_window = 0u;
                    st.kv_store_unavail.clear();
                } else if (st.kv_store->tokens() > new_pos) {
                    st.kv_store->rewind(new_pos);
                    if (st.kv_store_unavail.size() > new_pos) {
                        st.kv_store_unavail.resize(new_pos);
                    }
                }
            }
        }
        if (ds4_real_) {
            for (size_t si = 0; si < ds4_srcs_.size(); ++si) {
                const uint32_t ratio = ds4_src_ratio(si);
                if (ratio == 0u) continue;
                const uint32_t old_r = old_pos / ratio;
                const uint32_t new_r = new_pos / ratio;
                auto &ss = ds4_srcs_[si];
                if (new_r == 0u) {
                    ss.ckv_cache.clear();
                    ss.ik_cache.clear();
                } else if (old_r > 0u) {
                    if (!ss.ckv_cache.empty() && (ss.ckv_cache.size() % old_r) == 0u)
                        ss.ckv_cache.resize(static_cast<size_t>(new_r) * (ss.ckv_cache.size() / old_r));
                    if (!ss.ik_cache.empty() && (ss.ik_cache.size() % old_r) == 0u)
                        ss.ik_cache.resize(static_cast<size_t>(new_r) * (ss.ik_cache.size() / old_r));
                }
            }
        }
    }

    void seal_completed_prefix_blocks() {
        if (!prefix_sharing_ || !prefix_pool_ || active_prefix_mixed_private_ || active_slot_poisoned_) return;
        const uint32_t B = prefix_align();
        if (B == 0u || active_slot_tokens_.size() < position) return;
        const uint32_t avail_sealed = (position / B) * B;
        if (avail_sealed <= active_shared_prefix_tokens_) return;

        if (active_prefix_seal_key_.empty()) active_prefix_seal_key_ = prefix_model_key();
        const std::string mkey = active_prefix_seal_key_;
        const uint32_t fmt = prefix_kv_fmt_code();
        const uint32_t old_blocks = active_shared_prefix_tokens_ / B;
        const uint32_t new_blocks = avail_sealed / B;
        const size_t per_blk = layers.size() + ds4_srcs_.size();

        // Finding 07: Pre-reserve bookkeeping vectors BEFORE inserting pool pins so
        // commit of each completed block cannot throw and leak pins.
        active_pinned_blocks_.reserve(static_cast<size_t>(new_blocks) * per_blk);
        active_chain_hashes_.reserve(new_blocks);
        active_kv_chain_hashes_.reserve(new_blocks);

        maya::kv::Hash128 chain_h = active_chain_hashes_.empty() ? maya::kv::Hash128{} : active_chain_hashes_.back();
        std::vector<uint8_t> blk_buf;
        std::vector<maya::kv::Hash128> blk_pins;
        blk_pins.reserve(per_blk);
        for (uint32_t b = old_blocks; b < new_blocks; ++b) {
            const uint32_t t0 = b * B;
            const uint32_t *btoks = active_slot_tokens_.data() + t0;
            const maya::kv::Hash128 parent_h = chain_h;
            chain_h = maya::kv::hash_prefix_chain_step_u32(mkey, fmt, parent_h, btoks, B);

            blk_pins.clear();
            auto blk_guard = maya::exec::make_scope_exit([&]() {
                for (const auto &h : blk_pins) {
                    try { prefix_pool_->release_block(h); } catch (...) {}
                }
            });
            for (uint32_t il = 0; il < layers.size(); ++il) {
                const uint32_t sid = maya::kv::make_prefix_stream_id(il, 0u);
                const maya::kv::Hash128 bh = maya::kv::hash_prefix_block_u32(mkey, fmt, sid, parent_h, btoks, B);
                encode_layer_kv_slice(il, t0, B, position, blk_buf);
                prefix_pool_->insert_block(bh, blk_buf.data(), blk_buf.size(), sid, /*pin=*/true);
                blk_pins.push_back(bh);
            }
            for (size_t si = 0; si < ds4_srcs_.size(); ++si) {
                const uint32_t sid = maya::kv::make_prefix_stream_id(static_cast<uint32_t>(si), 1u);
                const maya::kv::Hash128 bh = maya::kv::hash_prefix_block_u32(mkey, fmt, sid, parent_h, btoks, B);
                encode_ds4_src_kv_slice(si, t0, B, position, blk_buf);
                prefix_pool_->insert_block(bh, blk_buf.data(), blk_buf.size(), sid, /*pin=*/true);
                blk_pins.push_back(bh);
            }
            // Non-throwing commit for block `b` (capacities pre-reserved above).
            blk_guard.dismiss();
            for (const auto &h : blk_pins) active_pinned_blocks_.push_back(h);
            active_chain_hashes_.push_back(chain_h);
            active_shared_prefix_tokens_ = (b + 1u) * B;
            active_kv_chain_hashes_ = active_chain_hashes_;
        }

        // If position sits right on the block boundary, also store the exact Q4RF recurrent checkpoint.
        // Publish new checkpoint pin BEFORE releasing old pin so a throw keeps old state valid.
        if (position == avail_sealed && !active_chain_hashes_.empty()) {
            const maya::kv::Hash128 cp_key =
                maya::kv::hash_checkpoint_key(mkey, fmt, active_chain_hashes_.back(), position);
            std::vector<uint8_t> q4rf;
            save_fixed_state(q4rf);
            prefix_pool_->put_checkpoint(cp_key, position, q4rf.data(), q4rf.size(), /*is_boundary=*/true, /*pin=*/true);
            const maya::kv::Hash128 old_cp = active_pinned_checkpoint_;
            active_pinned_checkpoint_ = cp_key;
            if (!old_cp.is_zero()) {
                try { prefix_pool_->release_checkpoint(old_cp); } catch (...) {}
            }
        }
    }

    uint32_t attach_shared_prefix(const uint32_t *tokens, uint32_t count) {
        if (kv_ring_on) {
            throw std::runtime_error("cpu_model: attach_shared_prefix is unsupported while KV ring is enabled");
        }
        if (!prefix_sharing_ || !prefix_pool_ || !tokens || position != 0u || active_slot_poisoned_) return 0u;
        const uint32_t B = prefix_align();
        if (B == 0u || count <= B) return 0u;

        const std::string mkey = prefix_model_key();
        const uint32_t fmt = prefix_kv_fmt_code();
        const uint32_t max_blocks = (count - 1u) / B;  // strictly < count so at least 1 suffix token runs for logits

        std::vector<maya::kv::Hash128> cand_chains;
        cand_chains.reserve(max_blocks);
        maya::kv::Hash128 chain_h{};
        uint32_t best_blocks = 0u;
        maya::kv::Hash128 best_cp_key{};

        for (uint32_t b = 0; b < max_blocks; ++b) {
            const uint32_t *btoks = tokens + b * B;
            const maya::kv::Hash128 parent_h = chain_h;
            chain_h = maya::kv::hash_prefix_chain_step_u32(mkey, fmt, parent_h, btoks, B);
            bool all_present = true;
            for (uint32_t il = 0; il < layers.size() && all_present; ++il) {
                const uint32_t sid = maya::kv::make_prefix_stream_id(il, 0u);
                if (!prefix_pool_->has_block(maya::kv::hash_prefix_block_u32(mkey, fmt, sid, parent_h, btoks, B))) {
                    all_present = false;
                }
            }
            for (size_t si = 0; si < ds4_srcs_.size() && all_present; ++si) {
                const uint32_t sid = maya::kv::make_prefix_stream_id(static_cast<uint32_t>(si), 1u);
                if (!prefix_pool_->has_block(maya::kv::hash_prefix_block_u32(mkey, fmt, sid, parent_h, btoks, B))) {
                    all_present = false;
                }
            }
            if (!all_present) break;
            cand_chains.push_back(chain_h);
            const uint32_t pos_at = (b + 1u) * B;
            const maya::kv::Hash128 cp_key = maya::kv::hash_checkpoint_key(mkey, fmt, chain_h, pos_at);
            if (prefix_pool_->has_checkpoint(cp_key)) {
                best_blocks = b + 1u;
                best_cp_key = cp_key;
            }
        }
        if (best_blocks == 0u) return 0u;

        // Finding 07: Acquire checkpoint into immediate RAII guard so any throw releases it.
        maya::kv::PrefixCheckpointView cp_view{};
        if (!prefix_pool_->acquire_checkpoint(best_cp_key, cp_view)) return 0u;
        auto cp_guard = maya::exec::make_scope_exit([&]() {
            try { prefix_pool_->release_checkpoint(best_cp_key); } catch (...) {}
        });

        // Acquire & pin all layer/src blocks via owning RAII ScopedPrefixPinBatch.
        const size_t n_layer_slices = static_cast<size_t>(best_blocks) * layers.size();
        const size_t n_ds4_slices   = static_cast<size_t>(best_blocks) * ds4_srcs_.size();
        maya::exec::ScopedPrefixPinBatch layer_pins(prefix_pool_.get(), n_layer_slices);
        maya::exec::ScopedPrefixPinBatch ds4_pins(prefix_pool_.get(), n_ds4_slices);
        for (uint32_t b = 0; b < best_blocks; ++b) {
            const uint32_t *btoks = tokens + b * B;
            const maya::kv::Hash128 parent_h = (b == 0u) ? maya::kv::Hash128{} : cand_chains[b - 1u];
            for (uint32_t il = 0; il < layers.size(); ++il) {
                const uint32_t sid = maya::kv::make_prefix_stream_id(il, 0u);
                const maya::kv::Hash128 bh = maya::kv::hash_prefix_block_u32(mkey, fmt, sid, parent_h, btoks, B);
                if (!layer_pins.acquire(b, il, bh)) return 0u;
            }
            for (size_t si = 0; si < ds4_srcs_.size(); ++si) {
                const uint32_t sid = maya::kv::make_prefix_stream_id(static_cast<uint32_t>(si), 1u);
                const maya::kv::Hash128 bh = maya::kv::hash_prefix_block_u32(mkey, fmt, sid, parent_h, btoks, B);
                if (!ds4_pins.acquire(b, static_cast<uint32_t>(si), bh)) return 0u;
            }
        }

        const uint32_t P = best_blocks * B;
        // Parse & validate Q4RF checkpoint (including fixed-body geometry, Q4F2/Q4FZ sizes,
        // and prefix digest) BEFORE mutating active state.
        maya::exec::StateReader r(cp_view.bytes(), cp_view.size());
        const auto hdr = maya::exec::read_state_header(r, maya::exec::kMagicQ4RF, make_state_header(maya::exec::kMagicQ4RF));
        if (hdr.position != P) {
            throw std::runtime_error("cpu_model: shared prefix checkpoint position mismatch");
        }
        parsed_fixed pf = parse_fixed_body(r);
        validate_parsed_fixed_body(pf, P);
        parsed_fixed_tail tail = parse_fixed_tail_records(r);
        r.require_eof();
        if (tail.has_saved_sizes) {
            if (tail.has_saved_storage_mode && tail.saved_storage_mode != 0u) {
                throw std::runtime_error("state codec: shared prefix checkpoint cannot use ring storage");
            }
            std::vector<layer_vec_sizes> exp_l;
            std::vector<ds4_vec_sizes> exp_s;
            if (!compute_expected_cpu_kv_sizes(P, /*ring_mode=*/false, exp_l, exp_s)) {
                throw std::runtime_error("state codec: cannot prove shared prefix checkpoint KV layout");
            }
            for (size_t il = 0; il < layers.size(); ++il) {
                for (int k = 0; k < 11; ++k) {
                    if (tail.saved_layer_sizes[il].sz[k] != exp_l[il].sz[k]) {
                        throw std::runtime_error(
                            tail.has_saved_storage_mode
                                ? "state codec: shared prefix checkpoint KV size mismatch"
                                : "state codec: legacy Q4FZ shared prefix checkpoint layout incompatible");
                    }
                }
            }
            for (size_t si = 0; si < ds4_srcs_.size(); ++si) {
                if (tail.saved_ds4_sizes[si].ckv != exp_s[si].ckv ||
                    tail.saved_ds4_sizes[si].ik != exp_s[si].ik) {
                    throw std::runtime_error("state codec: shared prefix checkpoint ds4 size mismatch");
                }
            }
        }
        const bool has_meta = tail.has_meta;
        const uint64_t saved_digest = tail.saved_digest;
        std::vector<std::vector<float>> saved_taps = std::move(tail.saved_taps);

        // Pre-build all replacement host metadata BEFORE mutating active KV workspace.
        const uint64_t steer_dig = current_steering_digest();
        std::vector<uint64_t> new_history;
        new_history.reserve(static_cast<size_t>(P) + 1u);
        new_history.push_back(maya::exec::kPrefixHistoryInit);
        for (uint32_t i = 0; i < P; ++i) {
            new_history.push_back(maya::exec::compute_prefix_history_step(new_history.back(), tokens[i], steer_dig));
        }
        if (has_meta && saved_digest != new_history.back()) {
            throw std::runtime_error("cpu_model: shared prefix checkpoint digest mismatch");
        }

        std::vector<uint32_t> new_slot_tokens(tokens, tokens + P);
        std::vector<maya::kv::Hash128> new_chain_hashes(cand_chains.begin(), cand_chains.begin() + best_blocks);
        std::vector<maya::kv::Hash128> new_kv_chain_hashes = new_chain_hashes;
        // Finding 07 #1: Store pinned hashes in block-major order (layers + ds4_srcs per block)
        // matching seal_completed_prefix_blocks() and restore_fixed_state() rewind pops.
        std::vector<maya::kv::Hash128> new_pinned_blocks;
        new_pinned_blocks.reserve(layer_pins.size() + ds4_pins.size());
        const size_t n_layers_pin = layers.size();
        const size_t n_ds4_pin    = ds4_srcs_.size();
        for (uint32_t b = 0; b < best_blocks; ++b) {
            const size_t lbase = static_cast<size_t>(b) * n_layers_pin;
            for (size_t il = 0; il < n_layers_pin; ++il) {
                new_pinned_blocks.push_back(layer_pins.slices()[lbase + il].hash);
            }
            const size_t sbase = static_cast<size_t>(b) * n_ds4_pin;
            for (size_t si = 0; si < n_ds4_pin; ++si) {
                new_pinned_blocks.push_back(ds4_pins.slices()[sbase + si].hash);
            }
        }
        // Finding 07 #3: Pre-allocate replacement seal key BEFORE dismissing RAII pin guards.
        std::string new_seal_key = mkey;

        // Materialize KV blocks into active workspace (zero-copy skip for blocks already resident).
        uint32_t resident_match = 0u;
        while (resident_match < best_blocks && resident_match < active_kv_chain_hashes_.size() &&
               active_kv_chain_hashes_[resident_match] == cand_chains[resident_match]) {
            ++resident_match;
        }
        try {
            if (resident_match == 0u) {
                trim_active_kv_to(0u, 0u);
            } else {
                trim_active_kv_to(resident_match * B, static_cast<uint32_t>(active_kv_chain_hashes_.size() * B));
            }
            for (const auto &s : layer_pins.slices()) {
                if (s.block_idx < resident_match) continue;
                decode_layer_kv_slice(s.stream_idx, s.block_idx * B, B, s.view.bytes(), s.view.size());
            }
            for (const auto &s : ds4_pins.slices()) {
                if (s.block_idx < resident_match) continue;
                decode_ds4_src_kv_slice(s.stream_idx, s.block_idx * B, B, s.view.bytes(), s.view.size());
            }
        } catch (...) {
            maya::exec::clear_resident_prefix_chain(active_kv_chain_hashes_);
            active_slot_poisoned_ = true;
            throw;
        }

        // Non-throwing final commit: transfer ownership from RAII guards.
        cp_guard.dismiss();
        layer_pins.dismiss();
        ds4_pins.dismiss();
        retire_verify_window();
        apply_fixed(std::move(pf));
        if (saved_taps.size() == layers.size()) {
            for (size_t il = 0; il < layers.size(); ++il) layers[il].last_tap = std::move(saved_taps[il]);
        } else {
            for (auto &st : layers) st.last_tap.clear();
        }
        position = P;
        steps = hdr.steps;
        history_hashes_ = std::move(new_history);
        active_slot_tokens_ = std::move(new_slot_tokens);
        active_shared_prefix_tokens_ = P;
        active_chain_hashes_ = std::move(new_chain_hashes);
        active_kv_chain_hashes_ = std::move(new_kv_chain_hashes);
        unpin_vectors(active_pinned_blocks_, active_pinned_checkpoint_);
        active_pinned_blocks_ = std::move(new_pinned_blocks);
        active_pinned_checkpoint_ = best_cp_key;
        active_prefix_seal_key_ = std::move(new_seal_key);
        active_prefix_mixed_private_ = false;
        ++active_prefix_version_;
        active_slot_poisoned_ = false;
        prefix_tokens_reused_total_ += P;
        return P;
    }

    void encode_suffix_blob(uint32_t tok_begin, uint32_t tok_count, uint32_t cur_pos,
                            std::vector<uint8_t> &out) const {
        out.clear();
        if (tok_count == 0u) return;
        maya::exec::StateWriter w(out);
        w.u32(static_cast<uint32_t>(layers.size()));
        std::vector<uint8_t> tmp;
        for (uint32_t il = 0; il < layers.size(); ++il) {
            encode_layer_kv_slice(il, tok_begin, tok_count, cur_pos, tmp);
            w.bytes(tmp.data(), tmp.size());
        }
        w.u32(static_cast<uint32_t>(ds4_srcs_.size()));
        for (size_t si = 0; si < ds4_srcs_.size(); ++si) {
            encode_ds4_src_kv_slice(si, tok_begin, tok_count, cur_pos, tmp);
            w.bytes(tmp.data(), tmp.size());
        }
    }

    void decode_suffix_blob(uint32_t tok_begin, uint32_t tok_count, const std::vector<uint8_t> &blob) {
        if (tok_count == 0u || blob.empty()) return;
        maya::exec::StateReader r(blob.data(), blob.size());
        const uint32_t nl = r.u32();
        if (nl != layers.size()) throw std::runtime_error("cpu_model: suffix blob layer mismatch");
        for (uint32_t il = 0; il < nl; ++il) {
            size_t nb = 0;
            const uint8_t *p = r.slice(nb);
            decode_layer_kv_slice(il, tok_begin, tok_count, p, nb);
        }
        const uint32_t ns = r.u32();
        if (ns != ds4_srcs_.size()) throw std::runtime_error("cpu_model: suffix blob ds4 src mismatch");
        for (uint32_t si = 0; si < ns; ++si) {
            size_t nb = 0;
            const uint8_t *p = r.slice(nb);
            decode_ds4_src_kv_slice(si, tok_begin, tok_count, p, nb);
        }
        r.require_eof();
    }

    // Finding 01 & 07: Unified saved-key RAII prefix acquisition + materialization used by
    // select_slot, park_lane_to_slot, and both decode_batch worker reload paths.
    uint32_t count_resident_prefix_match(const std::vector<maya::kv::Hash128> &target_chain) const noexcept {
        uint32_t keep = 0u;
        while (keep < target_chain.size() && keep < active_kv_chain_hashes_.size() &&
               active_kv_chain_hashes_[keep] == target_chain[keep]) {
            ++keep;
        }
        return keep;
    }

    void acquire_prefix_slices_for_slot(const slot_context &in_sc, uint32_t keep_blocks,
                                        maya::exec::ScopedPrefixPinBatch &layer_pins,
                                        maya::exec::ScopedPrefixPinBatch &ds4_pins) const {
        const uint32_t B = prefix_align();
        const uint32_t in_blocks = static_cast<uint32_t>(in_sc.chain_hashes.size());
        if (in_sc.position == 0u || keep_blocks >= in_blocks) return;
        if (B == 0u || in_sc.slot_tokens.size() < static_cast<size_t>(in_blocks) * B) {
            throw std::runtime_error("cpu_model: slot token history shorter than sealed prefix chain");
        }
        const std::string mkey = !in_sc.prefix_seal_key.empty() ? in_sc.prefix_seal_key : prefix_model_key();
        const uint32_t fmt = prefix_kv_fmt_code();
        for (uint32_t b = keep_blocks; b < in_blocks; ++b) {
            const uint32_t *btoks = in_sc.slot_tokens.data() + static_cast<size_t>(b) * B;
            const maya::kv::Hash128 parent_h = (b == 0u) ? maya::kv::Hash128{} : in_sc.chain_hashes[b - 1u];
            for (uint32_t il = 0; il < layers.size(); ++il) {
                const uint32_t sid = maya::kv::make_prefix_stream_id(il, 0u);
                const maya::kv::Hash128 bh = maya::kv::hash_prefix_block_u32(mkey, fmt, sid, parent_h, btoks, B);
                if (!layer_pins.acquire(b, il, bh)) {
                    throw std::runtime_error("cpu_model: pinned prefix block missing from PrefixBlockPool");
                }
            }
            for (size_t si = 0; si < ds4_srcs_.size(); ++si) {
                const uint32_t sid = maya::kv::make_prefix_stream_id(static_cast<uint32_t>(si), 1u);
                const maya::kv::Hash128 bh = maya::kv::hash_prefix_block_u32(mkey, fmt, sid, parent_h, btoks, B);
                if (!ds4_pins.acquire(b, static_cast<uint32_t>(si), bh)) {
                    throw std::runtime_error("cpu_model: pinned ds4 prefix block missing from PrefixBlockPool");
                }
            }
        }
    }

    void materialize_slot_kv_from_pins(slot_context &in_sc, uint32_t out_pos, uint32_t keep_blocks,
                                       const maya::exec::ScopedPrefixPinBatch &layer_pins,
                                       const maya::exec::ScopedPrefixPinBatch &ds4_pins) {
        const uint32_t B = prefix_align();
        if (position == 0u) {
            trim_active_kv_to(0u, out_pos);
            maya::exec::clear_resident_prefix_chain(active_kv_chain_hashes_);
        } else {
            try {
                trim_active_kv_to(keep_blocks * B, out_pos);
                for (const auto &s : layer_pins.slices()) {
                    decode_layer_kv_slice(s.stream_idx, s.block_idx * B, B, s.view.bytes(), s.view.size());
                }
                for (const auto &s : ds4_pins.slices()) {
                    decode_ds4_src_kv_slice(s.stream_idx, s.block_idx * B, B, s.view.bytes(), s.view.size());
                }
                if (in_sc.is_parked_prefix_mode && in_sc.parked_suffix_rows > 0u) {
                    decode_suffix_blob(in_sc.parked_suffix_begin, in_sc.parked_suffix_rows, in_sc.parked_suffix_blob);
                }
                // Publish physical chain ONLY after every block AND suffix slice succeed (Finding 01).
                active_kv_chain_hashes_ = active_chain_hashes_;
            } catch (...) {
                maya::exec::clear_resident_prefix_chain(active_kv_chain_hashes_);
                active_slot_poisoned_ = true;
                throw;
            }
        }
        in_sc.parked_suffix_blob.clear();
        in_sc.parked_suffix_begin = 0u;
        in_sc.parked_suffix_rows = 0u;
        in_sc.is_parked_prefix_mode = false;
    }

    // Swap ONLY fixed recurrent states + metadata (keeping KV vectors as ONE shared workspace!).
    void swap_fixed_only_with_slot(slot_context &sc) {
        std::swap(position, sc.position);
        std::swap(steps, sc.steps);
        std::swap(ds4_ctoks_, sc.ds4_ctoks);
        std::swap(hy4_token_hist_, sc.hy4_token_hist);
        std::swap(active_slot_tokens_, sc.slot_tokens);
        std::swap(active_shared_prefix_tokens_, sc.shared_prefix_tokens);
        std::swap(active_chain_hashes_, sc.chain_hashes);
        std::swap(active_pinned_blocks_, sc.pinned_blocks);
        std::swap(active_pinned_checkpoint_, sc.pinned_checkpoint);
        std::swap(active_prefix_seal_key_, sc.prefix_seal_key);
        std::swap(active_prefix_mixed_private_, sc.prefix_mixed_private);
        std::swap(win_active_, sc.win_active);
        std::swap(win_pos0_, sc.win_pos0);
        std::swap(win_T_, sc.win_T);
        std::swap(win_gen_, sc.win_gen);
        std::swap(win_owner_lifetime_, sc.win_owner_lifetime);
        std::swap(win_prefix_ver_, sc.win_prefix_ver);
        std::swap(win_pre_snap_, sc.win_pre_snap);
        std::swap(win_snaps_, sc.win_snaps);
        std::swap(active_slot_lifetime_, sc.owner_lifetime);
        std::swap(active_prefix_version_, sc.prefix_version);
        std::swap(history_hashes_, sc.history_hashes);
        std::swap(active_slot_poisoned_, sc.poisoned);
        if (sc.layers.size() != layers.size()) sc.layers.resize(layers.size());
        for (size_t il = 0; il < layers.size(); ++il) {
            auto &a = layers[il];
            auto &b = sc.layers[il];
            std::swap(a.kda_state, b.kda_state);
            std::swap(a.kda_init, b.kda_init);
            std::swap(a.gdn_hist, b.gdn_hist);
            std::swap(a.gdn_state, b.gdn_state);
            std::swap(a.gdn_init, b.gdn_init);
            std::swap(a.k_hist, b.k_hist);
            std::swap(a.v_hist, b.v_hist);
            std::swap(a.ap_hist, b.ap_hist);
            std::swap(a.fp_hist, b.fp_hist);
            std::swap(a.ik2_hist_init, b.ik2_hist_init);
            std::swap(a.nc_q_ring, b.nc_q_ring);
            std::swap(a.nc_k_ring, b.nc_k_ring);
            std::swap(a.nc_v_ring, b.nc_v_ring);
            std::swap(a.nc_gdp_state, b.nc_gdp_state);
            std::swap(a.nc_gdp_init, b.nc_gdp_init);
            std::swap(a.glm53_q_ring, b.glm53_q_ring);
            std::swap(a.glm53_k_ring, b.glm53_k_ring);
            std::swap(a.glm53_v_ring, b.glm53_v_ring);
            std::swap(a.glm53_kda_s, b.glm53_kda_s);
            std::swap(a.glm53_kda_init, b.glm53_kda_init);
            std::swap(a.ds4_win_ring, b.ds4_win_ring);
            std::swap(a.last_tap, b.last_tap);
        }
        if (sc.ds4_srcs.size() != ds4_srcs_.size()) sc.ds4_srcs.resize(ds4_srcs_.size());
        for (size_t si = 0; si < ds4_srcs_.size(); ++si) {
            std::swap(ds4_srcs_[si].comp_kv_ring, sc.ds4_srcs[si].comp_kv_ring);
            std::swap(ds4_srcs_[si].comp_score_ring, sc.ds4_srcs[si].comp_score_ring);
        }
    }

    void swap_with_slot(slot_context &sc) {
        std::swap(position, sc.position);
        std::swap(steps, sc.steps);
        std::swap(layers, sc.layers);
        std::swap(ds4_srcs_, sc.ds4_srcs);
        std::swap(ds4_ctoks_, sc.ds4_ctoks);
        std::swap(hy4_token_hist_, sc.hy4_token_hist);
        std::swap(win_active_, sc.win_active);
        std::swap(win_pos0_, sc.win_pos0);
        std::swap(win_T_, sc.win_T);
        std::swap(win_gen_, sc.win_gen);
        std::swap(win_owner_lifetime_, sc.win_owner_lifetime);
        std::swap(win_prefix_ver_, sc.win_prefix_ver);
        std::swap(win_pre_snap_, sc.win_pre_snap);
        std::swap(win_snaps_, sc.win_snaps);
        std::swap(active_slot_lifetime_, sc.owner_lifetime);
        std::swap(active_prefix_version_, sc.prefix_version);
        std::swap(history_hashes_, sc.history_hashes);
        std::swap(active_slot_poisoned_, sc.poisoned);
    }

    void swap_full_prefix_state_with_lane(impl &lane) {
        std::swap(position, lane.position);
        std::swap(steps, lane.steps);
        std::swap(layers, lane.layers);
        std::swap(ds4_srcs_, lane.ds4_srcs_);
        std::swap(ds4_ctoks_, lane.ds4_ctoks_);
        std::swap(hy4_token_hist_, lane.hy4_token_hist_);
        std::swap(active_slot_tokens_, lane.active_slot_tokens_);
        std::swap(active_shared_prefix_tokens_, lane.active_shared_prefix_tokens_);
        std::swap(active_chain_hashes_, lane.active_chain_hashes_);
        std::swap(active_pinned_blocks_, lane.active_pinned_blocks_);
        std::swap(active_pinned_checkpoint_, lane.active_pinned_checkpoint_);
        std::swap(active_kv_chain_hashes_, lane.active_kv_chain_hashes_);
        std::swap(active_prefix_seal_key_, lane.active_prefix_seal_key_);
        std::swap(active_prefix_mixed_private_, lane.active_prefix_mixed_private_);
        std::swap(win_active_, lane.win_active_);
        std::swap(win_pos0_, lane.win_pos0_);
        std::swap(win_T_, lane.win_T_);
        std::swap(win_gen_, lane.win_gen_);
        std::swap(win_owner_lifetime_, lane.win_owner_lifetime_);
        std::swap(win_prefix_ver_, lane.win_prefix_ver_);
        std::swap(win_pre_snap_, lane.win_pre_snap_);
        std::swap(win_snaps_, lane.win_snaps_);
        std::swap(active_slot_lifetime_, lane.active_slot_lifetime_);
        std::swap(active_prefix_version_, lane.active_prefix_version_);
        std::swap(history_hashes_, lane.history_hashes_);
        std::swap(active_slot_poisoned_, lane.active_slot_poisoned_);
    }

    void park_lane_to_slot(size_t k) {
        if (k >= lane_owner_.size() || lane_owner_[k] < 0) return;
        const uint32_t s = static_cast<uint32_t>(lane_owner_[k]);
        impl &lane = *batch_lanes_[k];
        if (s >= slots_.size()) slots_.resize(s + 1u);
        if (!prefix_sharing_ || !prefix_pool_) {
            if (s == active_slot_) {
                swap_full_prefix_state_with_lane(lane);
            } else {
                lane.swap_with_slot(slots_[s]);
            }
            lane_owner_[k] = -1;
            return;
        }
        if (lane.active_slot_poisoned_) {
            // Quarantine poisoned lane without parking corrupt state into shared pool.
            if (s == active_slot_) {
                swap_full_prefix_state_with_lane(lane);
            } else {
                lane.swap_fixed_only_with_slot(slots_[s]);
                slots_[s].initialized = true;
                slots_[s].poisoned = true;
            }
            lane.trim_active_kv_to(0u, lane.position);
            lane.active_kv_chain_hashes_.clear();
            lane_owner_[k] = -1;
            return;
        }

        lane.seal_completed_prefix_blocks();
        const uint32_t out_pos = lane.position;
        const uint32_t out_pre = lane.active_shared_prefix_tokens_;
        const uint32_t out_suf = (out_pos > out_pre) ? (out_pos - out_pre) : 0u;
        slot_context &sc = slots_[s];
        std::vector<uint8_t> suffix_blob;
        lane.encode_suffix_blob(out_pre, out_suf, out_pos, suffix_blob);

        if (s == active_slot_) {
            // Finding 01 & 07: Pre-acquire all prefix slices under the lane's saved seal key
            // using owning RAII ScopedPrefixPinBatch BEFORE mutating main's KV workspace.
            const uint32_t keep_blocks = count_resident_prefix_match(lane.active_chain_hashes_);
            const size_t streams_per_block = layers.size() + ds4_srcs_.size();
            const uint32_t in_blocks = static_cast<uint32_t>(lane.active_chain_hashes_.size());
            const size_t need_slices =
                (out_pos > 0u && keep_blocks < in_blocks)
                    ? static_cast<size_t>(in_blocks - keep_blocks) * streams_per_block
                    : 0u;
            maya::exec::ScopedPrefixPinBatch layer_pins(prefix_pool_.get(), need_slices);
            maya::exec::ScopedPrefixPinBatch ds4_pins(prefix_pool_.get(), need_slices);
            // Temporarily view lane metadata in slot_context-compatible form via a direct swap
            // ONLY AFTER pinning? No: acquire directly from lane's vectors before any swap!
            if (out_pos > 0u && keep_blocks < in_blocks) {
                const uint32_t B = prefix_align();
                if (B == 0u || lane.active_slot_tokens_.size() < static_cast<size_t>(in_blocks) * B) {
                    throw std::runtime_error("cpu_model: lane token history shorter than sealed prefix chain");
                }
                const std::string mkey =
                    !lane.active_prefix_seal_key_.empty() ? lane.active_prefix_seal_key_ : lane.prefix_model_key();
                const uint32_t fmt = prefix_kv_fmt_code();
                for (uint32_t b = keep_blocks; b < in_blocks; ++b) {
                    const uint32_t *btoks = lane.active_slot_tokens_.data() + static_cast<size_t>(b) * B;
                    const maya::kv::Hash128 parent_h = (b == 0u) ? maya::kv::Hash128{} : lane.active_chain_hashes_[b - 1u];
                    for (uint32_t il = 0; il < layers.size(); ++il) {
                        const uint32_t sid = maya::kv::make_prefix_stream_id(il, 0u);
                        const maya::kv::Hash128 bh = maya::kv::hash_prefix_block_u32(mkey, fmt, sid, parent_h, btoks, B);
                        if (!layer_pins.acquire(b, il, bh)) {
                            throw std::runtime_error("cpu_model: pinned prefix block missing from PrefixBlockPool");
                        }
                    }
                    for (size_t si = 0; si < ds4_srcs_.size(); ++si) {
                        const uint32_t sid = maya::kv::make_prefix_stream_id(static_cast<uint32_t>(si), 1u);
                        const maya::kv::Hash128 bh = maya::kv::hash_prefix_block_u32(mkey, fmt, sid, parent_h, btoks, B);
                        if (!ds4_pins.acquire(b, static_cast<uint32_t>(si), bh)) {
                            throw std::runtime_error("cpu_model: pinned ds4 prefix block missing from PrefixBlockPool");
                        }
                    }
                }
            }
            active_kv_chain_hashes_.reserve(in_blocks);
            sc.initialized = true;
            sc.parked_suffix_begin = out_pre;
            sc.parked_suffix_rows  = out_suf;
            sc.is_parked_prefix_mode = true;
            sc.parked_suffix_blob = std::move(suffix_blob);
            lane.swap_fixed_only_with_slot(sc);
            lane.trim_active_kv_to(0u, out_pos);
            lane.active_kv_chain_hashes_.clear();
            lane_owner_[k] = -1;
            const uint32_t prev_main_pos = position;
            swap_fixed_only_with_slot(sc);
            materialize_slot_kv_from_pins(sc, prev_main_pos, keep_blocks, layer_pins, ds4_pins);
            return;
        }

        sc.initialized = true;
        sc.parked_suffix_begin = out_pre;
        sc.parked_suffix_rows  = out_suf;
        sc.is_parked_prefix_mode = true;
        sc.parked_suffix_blob = std::move(suffix_blob);
        lane.swap_fixed_only_with_slot(sc);
        lane.trim_active_kv_to(0u, out_pos);
        lane.active_kv_chain_hashes_.clear();
        lane_owner_[k] = -1;
    }

    void flush_batch_lanes() {
        ++batch_lane_flush_count_;
        for (size_t k = 0; k < lane_owner_.size(); ++k) {
            if (lane_owner_[k] >= 0) park_lane_to_slot(k);
        }
    }

    void ensure_batch_lanes(size_t count) {
        if (count > maya::exec::kMaxBatchSlots) {
            throw std::runtime_error("cpu_model: batch size exceeds kMaxBatchSlots (8)");
        }
        // Finding 27: Pre-reserve both parallel vectors so pushing lane_owner_ cannot throw
        // and desynchronize batch_lanes_.size() vs lane_owner_.size().
        batch_lanes_.reserve(count);
        lane_owner_.reserve(count);
        while (batch_lanes_.size() < count) {
            auto lane = std::make_unique<impl>(module, instance, source, binder, n_layer, geom,
                                               decoded_cache_, prefix_pool_, /*worker_lane=*/true);
            lane->max_layers_ = max_layers_;
            lane->side_reader = side_reader;
            lane->prefix_pool_cfg_ = prefix_pool_cfg_;
            lane->prefix_sharing_ = prefix_sharing_;
            lane->steer_ = steer_;
            // Finding 25: Propagate optional CPU KV ring settings to worker lanes.
            lane->kv_ring_on = kv_ring_on;
            lane->kv_ring_cells = kv_ring_cells;
            lane->kv_spill_on = kv_spill_on;
            lane->kv_spill_limit = kv_spill_limit;
            lane->kv_ring_fmt = kv_ring_fmt;
            lane->nc_kv_fmt_  = nc_kv_fmt_;
            batch_lanes_.push_back(std::move(lane));
            lane_owner_.push_back(-1);
        }
        if (count > 1u && !batch_pool_) {
            batch_pool_ = std::make_unique<maya::exec::BatchThreadPool>(maya::exec::kMaxBatchSlots - 1u);
        }
    }

    // Finding 09: Quarantine an owner by ID without relying on ordinary select_slot().
    void quarantine_slot_by_id(uint32_t slot) noexcept {
        for (size_t k = 0; k < lane_owner_.size() && k < batch_lanes_.size(); ++k) {
            if (lane_owner_[k] == static_cast<int32_t>(slot) && batch_lanes_[k]) {
                batch_lanes_[k]->retire_verify_window();
                batch_lanes_[k]->active_slot_poisoned_ = true;
                return;
            }
        }
        if (slot == active_slot_) {
            retire_verify_window();
            active_slot_poisoned_ = true;
        } else if (slot < slots_.size()) {
            slots_[slot].win_active = false;
            slots_[slot].win_pre_snap.clear();
            slots_[slot].win_snaps.clear();
            slots_[slot].poisoned = true;
            slots_[slot].initialized = true;
        }
    }

    // Internal slot switch without flushing already-bound sibling worker lanes.
    void select_slot_no_flush(uint32_t slot, bool main_is_empty_shell, bool allow_park_poisoned = false) {
        if (slot >= maya::exec::kMaxPhysicalSlots) {
            throw std::out_of_range("cpu_model: slot id exceeds kMaxPhysicalSlots");
        }
        if (!main_is_empty_shell && slot == active_slot_) return;
        if (!main_is_empty_shell && !allow_park_poisoned) require_not_poisoned("select_slot");
        if (!main_is_empty_shell && slot_reload_hook_) {
            slot_reload_hook_(slot, allow_park_poisoned);
        }

        const size_t need_slots = static_cast<size_t>(std::max(slot, active_slot_)) + 1u;
        if (slots_.size() < need_slots) slots_.resize(need_slots);

        if (!prefix_sharing_ || !prefix_pool_) {
            if (!slots_[slot].initialized) {
                slots_[slot] = make_fresh_slot_context();
            }
            if (!main_is_empty_shell) {
                slots_[active_slot_].initialized = true;
                swap_with_slot(slots_[active_slot_]);
            }
            swap_with_slot(slots_[slot]);
            active_slot_ = slot;
            return;
        }

        // Phase 3 shared-prefix + compact private-suffix slot switch (Findings 01 & 07):
        // 1. Seal outgoing slot & prepare all allocations/blobs/pins BEFORE mutating any owner.
        const bool out_poisoned = !main_is_empty_shell && active_slot_poisoned_;
        uint32_t out_pos = position;
        uint32_t out_pre = active_shared_prefix_tokens_;
        uint32_t out_suf = (out_pos > out_pre) ? (out_pos - out_pre) : 0u;
        std::vector<uint8_t> out_suffix_blob;
        if (!main_is_empty_shell && !out_poisoned) {
            seal_completed_prefix_blocks();
            out_pos = position;
            out_pre = active_shared_prefix_tokens_;
            out_suf = (out_pos > out_pre) ? (out_pos - out_pre) : 0u;
            encode_suffix_blob(out_pre, out_suf, out_pos, out_suffix_blob);
        }

        // 2. Prepare incoming slot_context (pre-allocating fresh vectors before moving outgoing).
        slot_context &in_sc = slots_[slot];
        if (!in_sc.initialized) {
            in_sc = make_fresh_slot_context();
        }
        if (in_sc.layers.size() != layers.size()) in_sc.layers.resize(layers.size());
        if (in_sc.ds4_srcs.size() != ds4_srcs_.size()) in_sc.ds4_srcs.resize(ds4_srcs_.size());

        // 3. Pre-acquire ALL needed incoming prefix slices under incoming slot's saved seal key
        //    BEFORE moving outgoing fixed state or mutating active KV workspace.
        const uint32_t keep_blocks =
            (main_is_empty_shell || out_poisoned) ? 0u : count_resident_prefix_match(in_sc.chain_hashes);
        const uint32_t in_blocks = static_cast<uint32_t>(in_sc.chain_hashes.size());
        const size_t streams_per_block = layers.size() + ds4_srcs_.size();
        const size_t need_slices =
            (!in_sc.poisoned && in_sc.position > 0u && keep_blocks < in_blocks)
                ? static_cast<size_t>(in_blocks - keep_blocks) * streams_per_block
                : 0u;
        maya::exec::ScopedPrefixPinBatch layer_pins(prefix_pool_.get(), need_slices);
        maya::exec::ScopedPrefixPinBatch ds4_pins(prefix_pool_.get(), need_slices);
        if (!in_sc.poisoned) {
            acquire_prefix_slices_for_slot(in_sc, keep_blocks, layer_pins, ds4_pins);
        }
        active_kv_chain_hashes_.reserve(in_blocks);

        // 4. Park outgoing fixed state (non-throwing after pre-sizing) and swap incoming in.
        if (!main_is_empty_shell) {
            slot_context &out_sc = slots_[active_slot_];
            if (out_sc.layers.size() != layers.size()) out_sc.layers.resize(layers.size());
            if (out_sc.ds4_srcs.size() != ds4_srcs_.size()) out_sc.ds4_srcs.resize(ds4_srcs_.size());
            out_sc.initialized = true;
            if (out_poisoned) {
                unpin_vectors(active_pinned_blocks_, active_pinned_checkpoint_);
                out_sc.parked_suffix_begin = 0u;
                out_sc.parked_suffix_rows = 0u;
                out_sc.is_parked_prefix_mode = false;
                out_sc.parked_suffix_blob.clear();
            } else {
                out_sc.parked_suffix_begin = out_pre;
                out_sc.parked_suffix_rows  = out_suf;
                out_sc.is_parked_prefix_mode = true;
                out_sc.parked_suffix_blob = std::move(out_suffix_blob);
            }
            swap_fixed_only_with_slot(out_sc);
            if (out_poisoned) out_sc.poisoned = true;
        }
        swap_fixed_only_with_slot(in_sc);
        active_slot_ = slot;

        // 5. Materialize incoming KV workspace and publish physical chain ONLY after suffix succeeds.
        if (active_slot_poisoned_) {
            trim_active_kv_to(0u, main_is_empty_shell ? 0u : out_pos);
            maya::exec::clear_resident_prefix_chain(active_kv_chain_hashes_);
            return;
        }
        materialize_slot_kv_from_pins(in_sc, main_is_empty_shell ? 0u : out_pos, keep_blocks, layer_pins, ds4_pins);
    }

    void select_slot(uint32_t slot) {
        if (kv_ring_on && !supports_kv_ring() && slot != active_slot_) {
            throw std::runtime_error("cpu_model: multi-slot switching is unsupported while KV ring is enabled");
        }
        if (slot >= maya::exec::kMaxPhysicalSlots) {
            throw std::out_of_range("cpu_model: slot id exceeds kMaxPhysicalSlots");
        }
        flush_batch_lanes();
        if (slot == active_slot_) return;
        select_slot_no_flush(slot, /*main_is_empty_shell=*/false);
    }

    void free_slot(uint32_t slot) {
        if (kv_ring_on && !supports_kv_ring() && slot != active_slot_) {
            throw std::runtime_error("cpu_model: multi-slot free_slot is unsupported while KV ring is enabled");
        }
        if (slot >= maya::exec::kMaxPhysicalSlots) {
            throw std::out_of_range("cpu_model: slot id exceeds kMaxPhysicalSlots");
        }
        flush_batch_lanes();
        ++batch_graph_generation_;
        batch_key_cache_.invalidate();
        if (slot == active_slot_) {
            reset();
            return;
        }
        if (slot < slots_.size()) {
            unpin_vectors(slots_[slot].pinned_blocks, slots_[slot].pinned_checkpoint);
            slots_[slot] = slot_context{};
        }
        maya::exec::clear_local_unusable_owner_token(unusable_owner_token_, static_cast<int32_t>(slot));
    }

    uint32_t active_slot_count() const {
        // Finding 31: Always consult the authoritative worker lane when an owner
        // (including active_slot_) is currently hosted inside batch_lanes_.
        uint32_t cnt = 0u;
        const impl *act_lane = authoritative_lane_for_slot(active_slot_);
        const impl *act_auth = act_lane ? act_lane : this;
        if (act_auth->position > 0u || act_auth->steps > 0u) ++cnt;
        for (size_t s = 0; s < slots_.size(); ++s) {
            const uint32_t sid = static_cast<uint32_t>(s);
            if (sid == active_slot_) continue;
            const impl *lane = authoritative_lane_for_slot(sid);
            if (lane) {
                if (lane->position > 0u || lane->steps > 0u) ++cnt;
            } else if (slots_[s].initialized && (slots_[s].position > 0u || slots_[s].steps > 0u)) {
                ++cnt;
            }
        }
        for (size_t k = 0; k < lane_owner_.size() && k < batch_lanes_.size(); ++k) {
            if (lane_owner_[k] >= 0 && batch_lanes_[k]) {
                const uint32_t sid = static_cast<uint32_t>(lane_owner_[k]);
                if (sid != active_slot_ && sid >= slots_.size()) {
                    if (batch_lanes_[k]->position > 0u || batch_lanes_[k]->steps > 0u) ++cnt;
                }
            }
        }
        return cnt;
    }

    static uint32_t greedy_argmax_vec(const std::vector<float> &v) {
        uint32_t best = 0u;
        float best_val = -std::numeric_limits<float>::infinity();
        for (uint32_t i = 0; i < static_cast<uint32_t>(v.size()); ++i) {
            if (v[i] > best_val) {
                best_val = v[i];
                best = i;
            }
        }
        return best;
    }

    static constexpr uint32_t kMaxWinSnap = 8u;

    void forward_all(const uint32_t *tokens, uint32_t count, bool record_window,
                     std::vector<float> *logits_out, std::vector<int32_t> *argmax_out) {
        if (kv_ring_on && !supports_kv_ring() && record_window) {
            throw std::runtime_error("cpu_model: verify window capture is unsupported while KV ring is enabled");
        }
        flush_batch_lanes();
        require_not_poisoned("forward_all");
        (void) prepare_cancel_exc();
        check_cancel();
        if (!tokens || count == 0u) throw std::runtime_error("cpu_model: forward_all empty input");
        if (count > 65536u) throw std::runtime_error("CPU reference: input too long");
        // Finding 08: Enforce advertised kMaxWinSnap (8) and checked signed count bounds upfront.
        if (record_window && count > kMaxWinSnap) {
            throw std::runtime_error("cpu_model: forward_all verify_window count exceeds verify_window_max (8)");
        }
        if (count > static_cast<uint32_t>(std::numeric_limits<int32_t>::max()) ||
            position > static_cast<uint32_t>(std::numeric_limits<int32_t>::max()) - count) {
            throw std::runtime_error("cpu_model: forward_all position overflow");
        }
        if (kv_ring_on && kv_ring_dirty_) {
            throw std::runtime_error("cpu_model: KV ring state requires reset() after previous failure");
        }
        // Finding 54 (P1): Validate ALL input token IDs upfront BEFORE retiring any window,
        // clearing outputs, or entering the per-row loop.
        const uint32_t eff_vocab = ik2_real_ ? ik2_cfg_.n_vocab : (hy4_real_ ? hy4_cfg_.V : V);
        for (uint32_t i = 0u; i < count; ++i) {
            if (tokens[i] >= eff_vocab || (hy4_real_ && tokens[i] == kHy4UnavailableToken)) {
                throw std::runtime_error("cpu_model: forward_all token id out of range");
            }
        }
        // Finding 02 (Residual A): Refuse arming a verify window BEFORE mutating any state
        // when positive prefix history is unknown (e.g. after a legacy Q4SM-less load),
        // because restore_fixed_state must reject portable positive restores over unknown history.
        if (record_window && position > 0u &&
            (history_hashes_.size() <= static_cast<size_t>(position) ||
             history_hashes_[position] == maya::exec::kPrefixHistoryUnknown)) {
            throw std::runtime_error(
                "cpu_model: forward_all cannot arm verify window over unknown prefix history");
        }
        // Finding 09: Decline recording upfront before retiring any window or advancing
        // state when a ring-backed layer would evict rows required for rollback.
        if (record_window && !can_record_window_on_rings(position, layers, count)) {
            throw std::runtime_error(
                "cpu_model: forward_all cannot arm verify window across kv_store eviction horizon");
        }
        if (kv_ring_on) {
            validate_kv_ring_plan(count);
        }
        std::vector<float> local_logits;
        std::vector<int32_t> local_argmax;
        if (logits_out) local_logits.reserve(static_cast<size_t>(count) * V);
        if (argmax_out) local_argmax.reserve(count);
        retire_verify_window();
        const uint32_t pos0 = position;
        const uint64_t win_owner = active_slot_lifetime_;
        const uint64_t win_pver = active_prefix_version_;
        const uint64_t win_gen = next_win_gen_++;
        std::vector<uint8_t> pre_snap;
        std::vector<std::vector<uint8_t>> snaps;
        if (record_window) {
            // B6: Always snapshot pre-window fixed state for any recorded length (including count==1).
            save_fixed_state(pre_snap);
            snaps.reserve(count);
        }
        uint32_t rows_done = 0u;
        try {
            for (uint32_t i = 0; i < count; ++i) {
                std::vector<float> lg = forward(&tokens[i], 1u, /*allow_prefix_attach=*/false);
                ++rows_done;
                notify_cpu_step_phase("forward_all_row_done", i);
                if (argmax_out) local_argmax.push_back(static_cast<int32_t>(greedy_argmax_vec(lg)));
                if (logits_out) local_logits.insert(local_logits.end(), lg.begin(), lg.end());
                if (record_window) {
                    std::vector<uint8_t> snap;
                    save_fixed_state(snap);
                    snaps.push_back(std::move(snap));
                }
            }
        } catch (...) {
            if (record_window) {
                try {
                    if (pos0 == 0u) {
                        reset();
                    } else if (!pre_snap.empty()) {
                        restore_fixed_state_impl(pre_snap.data(), pre_snap.size(), /*allow_from_tx_poison=*/true);
                    } else {
                        active_slot_poisoned_ = true;
                    }
                } catch (...) {
                    active_slot_poisoned_ = true;
                }
            } else if (rows_done > 0u || position != pos0) {
                // Finding 54 (P1): Unrecorded multi-row forward_all unwound after >= 1 row
                // committed; quarantine the slot so saves and continuation are refused until reset.
                retire_verify_window();
                active_slot_poisoned_ = true;
            }
            if (kv_ring_on && (!record_window || active_slot_poisoned_ || !supports_kv_ring())) {
                kv_ring_dirty_ = true;
            }
            throw;
        }
        if (logits_out) *logits_out = std::move(local_logits);
        if (argmax_out) *argmax_out = std::move(local_argmax);
        if (record_window) {
            win_active_ = true;
            win_pos0_ = pos0;
            win_T_ = count;
            win_gen_ = win_gen;
            win_owner_lifetime_ = win_owner;
            win_prefix_ver_ = win_pver;
            win_pre_snap_ = std::move(pre_snap);
            win_snaps_ = std::move(snaps);
        }
    }

    void window_keep(uint32_t keep_pos) {
        if (kv_ring_on && !supports_kv_ring() && (win_active_ || keep_pos != position)) {
            throw std::runtime_error("cpu_model: window_keep is unsupported while KV ring is enabled");
        }
        flush_batch_lanes();
        require_not_poisoned("window_keep");
        if (!win_active_) {
            throw std::runtime_error("cpu_model: window_keep called without active verify window");
        }
        if (win_gen_ == 0u || win_T_ == 0u ||
            win_owner_lifetime_ != active_slot_lifetime_ ||
            win_prefix_ver_ != active_prefix_version_ ||
            position != win_pos0_ + win_T_ ||
            win_snaps_.size() != win_T_) {
            retire_verify_window();
            throw std::runtime_error("cpu_model: window_keep active window metadata mismatch");
        }
        if (keep_pos < win_pos0_ || keep_pos > win_pos0_ + win_T_) {
            throw std::runtime_error("cpu_model: window_keep position out of range");
        }
        const uint32_t keep_count = keep_pos - win_pos0_;
        if (keep_count < win_T_) {
            if (keep_count > 0u) {
                std::vector<uint8_t> snap_copy = win_snaps_[keep_count - 1u];
                restore_fixed_state(snap_copy.data(), snap_copy.size());
            } else if (keep_pos == 0u) {
                reset();
            } else if (!win_pre_snap_.empty()) {
                std::vector<uint8_t> snap_copy = win_pre_snap_;
                restore_fixed_state(snap_copy.data(), snap_copy.size());
            } else {
                retire_verify_window();
                throw std::runtime_error("cpu_model: missing pre-window snapshot for keep==0");
            }
        }
        retire_verify_window();
    }

    maya::exec::BatchDecodeResult decode_batch(const std::vector<maya::exec::BatchDecodeItem> &items) {
        if (kv_ring_on && !supports_kv_ring()) {
            throw std::runtime_error("cpu_model: decode_batch is unsupported while KV ring is enabled");
        }
        const auto val = maya::exec::validate_batch_decode_items(items, V, "cpu_model");
        maya::exec::BatchDecodeResult res{};
        res.logits.resize(items.size());
        res.argmax.assign(items.size(), UINT32_MAX);
        res.active_mask       = val.active_mask;
        res.active_count      = static_cast<uint32_t>(val.active_idx.size());
        res.uses_dense_mask   = val.uses_dense_mask;
        res.active_slots_hash = val.slots_hash;
        res.physical_slots    = val.physical_slots;
        const auto &active_idx = val.active_idx;
        const uint32_t mask    = val.active_mask;
        if (active_idx.empty()) {
            res.graph_generation = batch_graph_generation_;
            return res;
        }

        if (mask != last_batch_active_mask_ || val.slots_hash != last_batch_slots_hash_) {
            ++batch_graph_generation_;
            last_batch_active_mask_ = mask;
            last_batch_slots_hash_  = val.slots_hash;
        }

        if (active_idx.size() == 1u) {
            flush_batch_lanes();
            const size_t idx = active_idx[0];
            const auto &it = items[idx];
            const uint32_t prev = active_slot_;
            const bool prev_ab = ablate_active_;
            auto unwind_restore = maya::exec::make_scope_exit([&]() {
                (void)maya::exec::restore_selection_independently(
                    [&]() { select_slot_no_flush(prev, /*main_is_empty_shell=*/false, /*allow_park_poisoned=*/true); },
                    [&]() { ablate_active_ = prev_ab; });
            });
            select_slot(it.slot);
            require_not_poisoned("decode_batch");
            ablate_active_ = it.ablate;
            const uint32_t pos0 = position;
            std::vector<uint8_t> pre_snap;
            if (pos0 > 0u) save_fixed_state(pre_snap);

            const uint64_t kv_cap = ((static_cast<uint64_t>(position) + 64u) / 64u) * 64u;
            const maya::exec::BatchStepGraphKey gkey{mask, kv_cap, 0u, it.ablate ? 1u : 0u,
                                                     batch_graph_generation_ ^ val.slots_hash};
            const auto tr = batch_key_cache_.transition(gkey);
            res.graph_generation = batch_graph_generation_;
            res.graph_captured = tr.captured;
            res.graph_replayed = tr.replayed;
            res.graph_invalidated = tr.invalidated;

            auto rollback_single = [&]() noexcept {
                try {
                    if (active_slot_ != it.slot) {
                        select_slot_no_flush(it.slot, /*main_is_empty_shell=*/false, /*allow_park_poisoned=*/true);
                    }
                    if (pos0 == 0u) {
                        reset();
                    } else if (!pre_snap.empty()) {
                        restore_fixed_state_impl(pre_snap.data(), pre_snap.size(), /*allow_from_tx_poison=*/true);
                    } else {
                        active_slot_poisoned_ = true;
                    }
                } catch (...) {
                    quarantine_slot_by_id(it.slot);
                }
            };

            try {
                std::vector<float> lg = forward(&it.token, 1u);
                res.argmax[idx] = greedy_argmax_vec(lg);
                if (it.want_logits) res.logits[idx] = std::move(lg);
            } catch (...) {
                rollback_single();
                throw;
            }
            // Finding 09: Keep rollback armed THROUGH final selection restoration!
            // If restoring prev slot throws, roll back the consumed token on it.slot
            // before propagating the selection failure.
            unwind_restore.dismiss();
            std::exception_ptr restore_err;
            (void)maya::exec::restore_selection_independently(
                [&]() { select_slot(prev); },
                [&]() { ablate_active_ = prev_ab; },
                &restore_err);
            if (restore_err) {
                rollback_single();
                std::exception_ptr rec_err;
                (void)maya::exec::restore_selection_independently(
                    [&]() { select_slot_no_flush(prev, /*main_is_empty_shell=*/false, /*allow_park_poisoned=*/true); },
                    [&]() { ablate_active_ = prev_ab; },
                    &rec_err);
                if (rec_err) {
                    quarantine_slot_by_id(active_slot_);
                    quarantine_slot_by_id(prev);
                    quarantine_slot_by_id(it.slot);
                    std::string orig_msg = "unknown error";
                    std::string rec_msg  = "unknown recovery selection error";
                    try { std::rethrow_exception(restore_err); }
                    catch (const std::exception &e) { orig_msg = e.what(); }
                    catch (...) {}
                    try { std::rethrow_exception(rec_err); }
                    catch (const std::exception &e) { rec_msg = e.what(); }
                    catch (...) {}
                    throw std::runtime_error(
                        "cpu_model::decode_batch: " + orig_msg +
                        " (recovery selection failed; owners quarantined: " + rec_msg + ")");
                }
                std::rethrow_exception(restore_err);
            }
            return res;
        }

        // B >= 2 active slots: run all B active slots concurrently on persistent worker lanes
        // sharing the read-only decoded weight cache and thread-safe Phase 3 PrefixBlockPool!
        const size_t B = active_idx.size();
        const uint32_t saved_main_slot   = active_slot_;
        const bool     saved_main_ablate = ablate_active_;
        auto is_slot_in_lane = [&](uint32_t s) -> bool {
            for (size_t k = 0; k < lane_owner_.size(); ++k) {
                if (lane_owner_[k] == static_cast<int32_t>(s)) return true;
            }
            return false;
        };
        auto restore_main_binding = [&](bool allow_park_poisoned) {
            if (active_slot_ == saved_main_slot) return;
            const bool cur_in_lane   = is_slot_in_lane(active_slot_);
            const bool saved_in_lane = is_slot_in_lane(saved_main_slot);
            if (saved_in_lane) {
                if (!cur_in_lane) {
                    if (allow_park_poisoned) {
                        select_slot_no_flush(saved_main_slot, /*main_is_empty_shell=*/false, /*allow_park_poisoned=*/true);
                    } else {
                        select_slot(saved_main_slot);
                    }
                } else {
                    active_slot_ = saved_main_slot;
                }
            } else {
                select_slot_no_flush(saved_main_slot, cur_in_lane, allow_park_poisoned);
            }
        };
        // Finding 09: Guard main binding BEFORE lane assignment so any binding or pre-snap
        // failure restores saved_main_slot and saved_main_ablate independently.
        auto binding_unwind = maya::exec::make_scope_exit([&]() noexcept {
            (void)maya::exec::restore_selection_independently(
                [&]() { restore_main_binding(/*allow_park_poisoned=*/true); },
                [&]() { ablate_active_ = saved_main_ablate; });
        });
        ensure_batch_lanes(B);

        // Assign each active slot to a lane (reusing already-materialized prefix lanes when possible).
        std::vector<size_t> item_lane(B, 0u);
        std::vector<uint8_t> lane_used(batch_lanes_.size(), 0u);
        std::vector<uint8_t> item_bound(B, 0u);
        for (size_t bi = 0; bi < B; ++bi) {
            const uint32_t s = items[active_idx[bi]].slot;
            for (size_t k = 0; k < batch_lanes_.size(); ++k) {
                if (!lane_used[k] && lane_owner_[k] == static_cast<int32_t>(s)) {
                    item_lane[bi] = k;
                    lane_used[k] = 1u;
                    item_bound[bi] = 1u;
                    break;
                }
            }
        }
        for (size_t bi = 0; bi < B; ++bi) {
            if (item_bound[bi]) continue;
            size_t pick = 0u;
            while (pick < batch_lanes_.size() && lane_used[pick]) ++pick;
            if (lane_owner_[pick] >= 0) park_lane_to_slot(pick);
            const uint32_t s = items[active_idx[bi]].slot;
            const bool main_in_lane = is_slot_in_lane(active_slot_);
            // Finding 01 & 07: Route BOTH main_in_lane and !main_in_lane reloads through
            // select_slot_no_flush (saved seal key, owning RAII pins, all slices required,
            // physical chain published only after suffix decode succeeds).
            if (main_in_lane || s != active_slot_) {
                select_slot_no_flush(s, main_in_lane);
            }
            require_not_poisoned("decode_batch");
            swap_full_prefix_state_with_lane(*batch_lanes_[pick]);
            lane_owner_[pick] = static_cast<int32_t>(s);
            item_lane[bi] = pick;
            lane_used[pick] = 1u;
            item_bound[bi] = 1u;
        }

        // Preflight every lane & capture pre-images BEFORE running any worker (Finding 09).
        uint64_t max_pos = 0u;
        uint32_t flags = 0u;
        std::vector<uint32_t> lane_pos0(B, 0u);
        std::vector<std::vector<uint8_t>> lane_pre_snaps(B);
        for (size_t bi = 0; bi < B; ++bi) {
            impl &lane = *batch_lanes_[item_lane[bi]];
            lane.require_not_poisoned("decode_batch");
            lane_pos0[bi] = lane.position;
            if (lane.position > max_pos) max_pos = lane.position;
            if (items[active_idx[bi]].ablate) flags |= (1u << bi);
            lane.ablate_active_ = items[active_idx[bi]].ablate;
            lane.steer_ = steer_;
            lane.max_layers_ = max_layers_;
            lane.side_reader = side_reader;
            lane.prefix_sharing_ = prefix_sharing_;
            lane.prefix_pool_ = prefix_pool_;
            lane.kv_ring_on = kv_ring_on;
            lane.kv_ring_cells = kv_ring_cells;
            lane.kv_spill_on = kv_spill_on;
            lane.kv_spill_limit = kv_spill_limit;
            lane.kv_ring_fmt = kv_ring_fmt;
            if (lane.position > 0u) {
                lane.save_fixed_state(lane_pre_snaps[bi]);
            }
        }
        const uint64_t kv_cap = ((max_pos + 64u) / 64u) * 64u;
        const maya::exec::BatchStepGraphKey gkey{mask, kv_cap, 0u, flags,
                                                 batch_graph_generation_ ^ val.slots_hash};
        const auto tr = batch_key_cache_.transition(gkey);
        res.graph_generation = batch_graph_generation_;
        res.graph_captured = tr.captured;
        res.graph_replayed = tr.replayed;
        res.graph_invalidated = tr.invalidated;

        auto rollback_all_lanes = [&]() noexcept {
            for (size_t bi = 0; bi < B; ++bi) {
                impl &lane = *batch_lanes_[item_lane[bi]];
                try {
                    if (lane_pos0[bi] == 0u) {
                        lane.reset();
                    } else if (!lane_pre_snaps[bi].empty() && lane.position >= lane_pos0[bi]) {
                        lane.restore_fixed_state_impl(lane_pre_snaps[bi].data(), lane_pre_snaps[bi].size(),
                                                      /*allow_from_tx_poison=*/true);
                    } else {
                        lane.reset();
                        lane.active_slot_poisoned_ = true;
                    }
                } catch (...) {
                    try { lane.reset(); } catch (...) {}
                    lane.active_slot_poisoned_ = true;
                }
            }
        };

        std::vector<std::exception_ptr> errs(B, nullptr);
        try {
            batch_pool_->run(B, [&](size_t bi) {
                try {
                    const size_t idx = active_idx[bi];
                    const auto &it = items[idx];
                    impl &lane = *batch_lanes_[item_lane[bi]];
                    std::vector<float> lg = lane.forward(&it.token, 1u);
                    res.argmax[idx] = greedy_argmax_vec(lg);
                    if (it.want_logits) res.logits[idx] = std::move(lg);
                } catch (...) {
                    errs[bi] = std::current_exception();
                }
            });
        } catch (...) {
            rollback_all_lanes();
            throw;
        }

        std::exception_ptr first_err = nullptr;
        for (size_t bi = 0; bi < B; ++bi) {
            if (errs[bi] && !first_err) first_err = errs[bi];
        }
        if (first_err) {
            rollback_all_lanes();
            std::rethrow_exception(first_err);
        }

        // Finding 09: Restore main slot binding & steering on success too; if restoration
        // throws, roll back all B lanes before rethrowing so no split batch escapes.
        binding_unwind.dismiss();
        std::exception_ptr restore_err;
        (void)maya::exec::restore_selection_independently(
            [&]() { restore_main_binding(/*allow_park_poisoned=*/false); },
            [&]() { ablate_active_ = saved_main_ablate; },
            &restore_err);
        if (restore_err) {
            rollback_all_lanes();
            std::exception_ptr rec_err;
            (void)maya::exec::restore_selection_independently(
                [&]() { restore_main_binding(/*allow_park_poisoned=*/true); },
                [&]() { ablate_active_ = saved_main_ablate; },
                &rec_err);
            if (rec_err) {
                quarantine_slot_by_id(active_slot_);
                quarantine_slot_by_id(saved_main_slot);
                for (size_t bi = 0; bi < B; ++bi) quarantine_slot_by_id(items[active_idx[bi]].slot);
                std::string orig_msg = "unknown error";
                std::string rec_msg  = "unknown recovery selection error";
                try { std::rethrow_exception(restore_err); }
                catch (const std::exception &e) { orig_msg = e.what(); }
                catch (...) {}
                try { std::rethrow_exception(rec_err); }
                catch (const std::exception &e) { rec_msg = e.what(); }
                catch (...) {}
                throw std::runtime_error(
                    "cpu_model::decode_batch: " + orig_msg +
                    " (recovery selection failed; owners quarantined: " + rec_msg + ")");
            }
            std::rethrow_exception(restore_err);
        }
        return res;
    }

    maya::exec::BatchMtpVerifyResult verify_batch_mtp(const std::vector<maya::exec::BatchMtpVerifyItem> &items,
                                                      bool auto_rewind) {
        if (kv_ring_on && !supports_kv_ring()) {
            throw std::runtime_error("cpu_model: verify_batch_mtp is unsupported while KV ring is enabled");
        }
        // Finding 24 ordering: Validate batch size and slot IDs BEFORE flushing lanes.
        if (items.size() > maya::exec::kMaxBatchSlots) {
            throw std::runtime_error("cpu_model: verify_batch_mtp supports at most 8 slots");
        }
        for (const auto &it : items) {
            if (it.active && it.slot >= maya::exec::kMaxPhysicalSlots) {
                throw std::out_of_range("cpu_model: verify_batch_mtp slot id out of range");
            }
        }
        flush_batch_lanes();
        (void) prepare_cancel_exc();
        maya::exec::VerifyBatchCallbacks cb{};
        cb.get_active_slot = [this]() { return active_slot_; };
        cb.get_ablate      = [this]() { return ablate_active_; };
        cb.select_slot     = [this](uint32_t s) { select_slot(s); };
        cb.set_ablate      = [this](bool a) { ablate_active_ = a; };
        cb.get_cancel_flag = [this]() { return cancel_flag_; };
        cb.set_cancel_flag = [this](const std::atomic<bool> *c) { cancel_flag_ = c; };
        cb.get_position    = [this]() { return position; };
        cb.forward_all     = [this](const uint32_t *t, uint32_t c, bool w, std::vector<float> *l, std::vector<int32_t> *a) {
            forward_all(t, c, w, l, a);
        };
        cb.window_keep     = [this](uint32_t kp) { window_keep(kp); };
        cb.has_open_window = [this]() { return win_active_; };
        cb.preflight_slot  = [this, &items](uint32_t slot, uint32_t n_tokens) {
            if (slot >= maya::exec::kMaxPhysicalSlots) {
                throw std::out_of_range("cpu_model: verify_batch_mtp slot id out of range");
            }
            if (n_tokens == 0u || n_tokens > kMaxWinSnap) {
                throw std::runtime_error("cpu_model: verify_batch_mtp token count exceeds verify_window_max (8)");
            }
            bool wants_window = false;
            for (const auto &it : items) {
                if (it.active && it.slot == slot) {
                    wants_window = it.verify_window;
                    break;
                }
            }
            if (slot == active_slot_) {
                require_not_poisoned("verify_batch_mtp");
                const uint32_t kMaxPos = static_cast<uint32_t>(std::numeric_limits<int32_t>::max());
                if (n_tokens > kMaxPos || position > kMaxPos - n_tokens) {
                    throw std::runtime_error("cpu_model: verify_batch_mtp position overflow");
                }
                if (wants_window && position > 0u &&
                    (history_hashes_.size() <= static_cast<size_t>(position) ||
                     history_hashes_[position] == maya::exec::kPrefixHistoryUnknown)) {
                    throw std::runtime_error("cpu_model: verify_batch_mtp cannot arm verify window over unknown prefix history");
                }
                if (wants_window && !can_record_window_on_rings(position, layers, n_tokens)) {
                    throw std::runtime_error("cpu_model: verify_batch_mtp cannot arm verify window across kv_store eviction horizon");
                }
            } else if (slot < slots_.size() && slots_[slot].initialized) {
                if (slots_[slot].poisoned) {
                    throw std::runtime_error("cpu_model: verify_batch_mtp target slot is quarantined");
                }
                const uint32_t kMaxPos = static_cast<uint32_t>(std::numeric_limits<int32_t>::max());
                if (n_tokens > kMaxPos || slots_[slot].position > kMaxPos - n_tokens) {
                    throw std::runtime_error("cpu_model: verify_batch_mtp position overflow");
                }
                if (wants_window && slots_[slot].position > 0u &&
                    (slots_[slot].history_hashes.size() <= static_cast<size_t>(slots_[slot].position) ||
                     slots_[slot].history_hashes[slots_[slot].position] == maya::exec::kPrefixHistoryUnknown)) {
                    throw std::runtime_error("cpu_model: verify_batch_mtp cannot arm verify window over unknown prefix history");
                }
                if (wants_window && !can_record_window_on_rings(slots_[slot].position, slots_[slot].layers, n_tokens)) {
                    throw std::runtime_error("cpu_model: verify_batch_mtp cannot arm verify window across kv_store eviction horizon");
                }
            }
        };
        cb.save_pre_image = [this](uint32_t /*slot*/, std::vector<uint8_t> &snap_out) {
            snap_out.clear();
            if (position == 0u) return true;
            save_fixed_state(snap_out);
            return true;
        };
        cb.restore_pre_image = [this](uint32_t slot, const std::vector<uint8_t> &snap) {
            if (slot != active_slot_) {
                select_slot_no_flush(slot, /*main_is_empty_shell=*/false, /*allow_park_poisoned=*/true);
            }
            if (snap.empty()) {
                reset();
            } else {
                restore_fixed_state_impl(snap.data(), snap.size(), /*allow_from_tx_poison=*/true);
            }
        };
        cb.invalidate_slot = [this](uint32_t slot) {
            // Finding 09: Quarantine by owner ID directly without calling ordinary select_slot().
            quarantine_slot_by_id(slot);
        };
        cb.quarantine_slot = [this](uint32_t slot) {
            quarantine_slot_by_id(slot);
        };
        cb.select_slot_recovery = [this](uint32_t slot) {
            select_slot_no_flush(slot, /*main_is_empty_shell=*/false, /*allow_park_poisoned=*/true);
        };
        cb.owner_token = unusable_owner_token_;
        return maya::exec::run_verify_batch_mtp(items, V, auto_rewind, "cpu_model", cb);
    }

    uint64_t kv_resident_bytes() const {
        auto sum_layers = [](const std::vector<layer_state> &ls, const std::vector<ds4_src_state> &ds) {
            uint64_t b = 0u;
            for (const auto &st : ls) {
                b += (st.k_cache.size() + st.v_cache.size() + st.ki_cache.size() + st.mla_latent.size() +
                      st.mla_krope.size() + st.glm53_lat_cache.size() + st.glm53_ik_cache.size() +
                      st.glm53_ig_cache.size() + st.hy4_kv_cache.size() + st.hy4_ivg_cache.size() +
                      st.hy4_pooled_cache.size()) * sizeof(float);
                // Finding 31: Include resident kv_store ring payloads at their actual encoded byte width.
                if (st.kv_store) {
                    b += st.kv_store->resident_count() * st.kv_store->token_bytes();
                }
            }
            for (const auto &ss : ds) {
                b += (ss.ckv_cache.size() + ss.ik_cache.size()) * sizeof(float);
            }
            return b;
        };
        uint64_t total = sum_layers(layers, ds4_srcs_);
        for (size_t i = 0; i < slots_.size(); ++i) {
            if (i == active_slot_ || !slots_[i].initialized) continue;
            total += sum_layers(slots_[i].layers, slots_[i].ds4_srcs);
            total += slots_[i].parked_suffix_blob.size();
        }
        if (prefix_pool_) {
            const auto ps = prefix_pool_->stats();
            total += ps.unique_bytes_hot + ps.unique_bytes_warm;
        }
        return total;
    }

    void copy_slot(uint32_t src, uint32_t dst) {
        if (kv_ring_on && !supports_kv_ring() && (src != dst || src != active_slot_)) {
            throw std::runtime_error("cpu_model: copy_slot is unsupported while KV ring is enabled");
        }
        if (src >= maya::exec::kMaxPhysicalSlots || dst >= maya::exec::kMaxPhysicalSlots) {
            throw std::out_of_range("cpu_model: copy_slot id exceeds kMaxPhysicalSlots");
        }
        if (src == dst) return;
        flush_batch_lanes();
        const uint32_t prev = active_slot_;
        // Finding 09: Keep recovery armed THROUGH the final select_slot(prev) using
        // recovery permission on unwind; if recovery selection also fails, quarantine
        // affected owners and preserve both the original cause and recovery outcome.
        std::exception_ptr orig_err;
        try {
            std::vector<uint8_t> bytes;
            select_slot(src);
            require_not_poisoned("copy_slot");
            save_state(bytes);
            select_slot(dst);
            load_state(bytes.data(), bytes.size());
            select_slot(prev);
            return;
        } catch (...) {
            orig_err = std::current_exception();
        }
        if (active_slot_ != prev) {
            try {
                select_slot_no_flush(prev, /*main_is_empty_shell=*/false, /*allow_park_poisoned=*/true);
            } catch (const std::exception &re) {
                quarantine_slot_by_id(active_slot_);
                quarantine_slot_by_id(prev);
                std::string orig_msg = "unknown error";
                try { std::rethrow_exception(orig_err); }
                catch (const std::exception &e) { orig_msg = e.what(); }
                catch (...) {}
                throw std::runtime_error(
                    "cpu_model::copy_slot: " + orig_msg +
                    " (recovery slot selection failed; owners quarantined: " + re.what() + ")");
            } catch (...) {
                quarantine_slot_by_id(active_slot_);
                quarantine_slot_by_id(prev);
                std::string orig_msg = "unknown error";
                try { std::rethrow_exception(orig_err); }
                catch (const std::exception &e) { orig_msg = e.what(); }
                catch (...) {}
                throw std::runtime_error(
                    "cpu_model::copy_slot: " + orig_msg +
                    " (recovery slot selection failed; owners quarantined)");
            }
        }
        std::rethrow_exception(orig_err);
    }

    static void write_f32_vec(maya::exec::StateWriter &w, const std::vector<float> &v, size_t n_elems) {
        const size_t n = std::min(n_elems, v.size());
        w.bytes(n > 0 ? v.data() : nullptr, n * sizeof(float));
    }

    static void read_f32_vec(maya::exec::StateReader &r, std::vector<float> &out) {
        size_t nb = 0;
        const uint8_t *p = r.slice(nb);
        if ((nb % sizeof(float)) != 0) throw std::runtime_error("state codec: misaligned float buffer");
        out.resize(nb / sizeof(float));
        if (nb > 0) std::memcpy(out.data(), p, nb);
    }

    void write_fixed_body(maya::exec::StateWriter &w) const {
        w.u32(static_cast<uint32_t>(hy4_token_hist_.size()));
        for (uint32_t tok : hy4_token_hist_) w.u32(tok);
        w.u32(static_cast<uint32_t>(ds4_ctoks_.size()));
        for (int32_t tok : ds4_ctoks_) w.i32(tok);
        w.u32(static_cast<uint32_t>(layers.size()));
        for (const layer_state &st : layers) {
            w.u8(st.kda_init ? 1u : 0u);
            write_f32_vec(w, st.kda_state, st.kda_state.size());
            w.u8(st.gdn_init ? 1u : 0u);
            write_f32_vec(w, st.gdn_hist, st.gdn_hist.size());
            write_f32_vec(w, st.gdn_state, st.gdn_state.size());
            w.u8(st.ik2_hist_init ? 1u : 0u);
            write_f32_vec(w, st.k_hist, st.k_hist.size());
            write_f32_vec(w, st.v_hist, st.v_hist.size());
            write_f32_vec(w, st.ap_hist, st.ap_hist.size());
            write_f32_vec(w, st.fp_hist, st.fp_hist.size());
            w.u8(st.nc_gdp_init ? 1u : 0u);
            write_f32_vec(w, st.nc_q_ring, st.nc_q_ring.size());
            write_f32_vec(w, st.nc_k_ring, st.nc_k_ring.size());
            write_f32_vec(w, st.nc_v_ring, st.nc_v_ring.size());
            write_f32_vec(w, st.nc_gdp_state, st.nc_gdp_state.size());
            w.u8(st.glm53_kda_init ? 1u : 0u);
            write_f32_vec(w, st.glm53_q_ring, st.glm53_q_ring.size());
            write_f32_vec(w, st.glm53_k_ring, st.glm53_k_ring.size());
            write_f32_vec(w, st.glm53_v_ring, st.glm53_v_ring.size());
            write_f32_vec(w, st.glm53_kda_s, st.glm53_kda_s.size());
            write_f32_vec(w, st.ds4_win_ring, st.ds4_win_ring.size());
        }
        w.u32(static_cast<uint32_t>(ds4_srcs_.size()));
        for (const ds4_src_state &ss : ds4_srcs_) {
            write_f32_vec(w, ss.comp_kv_ring, ss.comp_kv_ring.size());
            write_f32_vec(w, ss.comp_score_ring, ss.comp_score_ring.size());
        }
    }

    struct parsed_fixed {
        std::vector<uint32_t> hy4_hist;
        std::vector<int32_t> ds4_ctoks;
        struct lrec {
            bool kda_init = false, gdn_init = false, ik2_hist_init = false, nc_gdp_init = false, glm53_kda_init = false;
            std::vector<float> kda_state, gdn_hist, gdn_state;
            std::vector<float> k_hist, v_hist, ap_hist, fp_hist;
            std::vector<float> nc_q_ring, nc_k_ring, nc_v_ring, nc_gdp_state;
            std::vector<float> glm53_q_ring, glm53_k_ring, glm53_v_ring, glm53_kda_s;
            std::vector<float> ds4_win_ring;
        };
        std::vector<lrec> layers;
        struct srec {
            std::vector<float> comp_kv_ring, comp_score_ring;
        };
        std::vector<srec> ds4_srcs;
    };

    parsed_fixed parse_fixed_body(maya::exec::StateReader &r) const {
        parsed_fixed pf;
        const uint32_t n_hh = r.u32();
        if (n_hh > 1000000u) throw std::runtime_error("state codec: hy4 history too large");
        pf.hy4_hist.resize(n_hh);
        for (uint32_t i = 0; i < n_hh; ++i) pf.hy4_hist[i] = r.u32();
        const uint32_t n_dc = r.u32();
        if (n_dc > 1000000u) throw std::runtime_error("state codec: ds4 token history too large");
        pf.ds4_ctoks.resize(n_dc);
        for (uint32_t i = 0; i < n_dc; ++i) pf.ds4_ctoks[i] = r.i32();
        const uint32_t nl = r.u32();
        if (nl != layers.size()) throw std::runtime_error("state codec: layer count mismatch");
        pf.layers.resize(nl);
        for (uint32_t il = 0; il < nl; ++il) {
            auto &lr = pf.layers[il];
            lr.kda_init = r.u8() != 0;
            read_f32_vec(r, lr.kda_state);
            lr.gdn_init = r.u8() != 0;
            read_f32_vec(r, lr.gdn_hist);
            read_f32_vec(r, lr.gdn_state);
            lr.ik2_hist_init = r.u8() != 0;
            read_f32_vec(r, lr.k_hist);
            read_f32_vec(r, lr.v_hist);
            read_f32_vec(r, lr.ap_hist);
            read_f32_vec(r, lr.fp_hist);
            lr.nc_gdp_init = r.u8() != 0;
            read_f32_vec(r, lr.nc_q_ring);
            read_f32_vec(r, lr.nc_k_ring);
            read_f32_vec(r, lr.nc_v_ring);
            read_f32_vec(r, lr.nc_gdp_state);
            lr.glm53_kda_init = r.u8() != 0;
            read_f32_vec(r, lr.glm53_q_ring);
            read_f32_vec(r, lr.glm53_k_ring);
            read_f32_vec(r, lr.glm53_v_ring);
            read_f32_vec(r, lr.glm53_kda_s);
            read_f32_vec(r, lr.ds4_win_ring);
        }
        const uint32_t ns = r.u32();
        if (ns != ds4_srcs_.size()) throw std::runtime_error("state codec: ds4 source count mismatch");
        pf.ds4_srcs.resize(ns);
        for (uint32_t i = 0; i < ns; ++i) {
            read_f32_vec(r, pf.ds4_srcs[i].comp_kv_ring);
            read_f32_vec(r, pf.ds4_srcs[i].comp_score_ring);
        }
        return pf;
    }

    void apply_fixed(parsed_fixed &&pf) {
        hy4_token_hist_ = std::move(pf.hy4_hist);
        ds4_ctoks_ = std::move(pf.ds4_ctoks);
        for (size_t il = 0; il < layers.size(); ++il) {
            auto &st = layers[il];
            auto &lr = pf.layers[il];
            st.kda_init = lr.kda_init;
            st.kda_state = std::move(lr.kda_state);
            st.gdn_init = lr.gdn_init;
            st.gdn_hist = std::move(lr.gdn_hist);
            st.gdn_state = std::move(lr.gdn_state);
            st.ik2_hist_init = lr.ik2_hist_init;
            st.k_hist = std::move(lr.k_hist);
            st.v_hist = std::move(lr.v_hist);
            st.ap_hist = std::move(lr.ap_hist);
            st.fp_hist = std::move(lr.fp_hist);
            st.nc_gdp_init = lr.nc_gdp_init;
            st.nc_q_ring = std::move(lr.nc_q_ring);
            st.nc_k_ring = std::move(lr.nc_k_ring);
            st.nc_v_ring = std::move(lr.nc_v_ring);
            st.nc_gdp_state = std::move(lr.nc_gdp_state);
            st.glm53_kda_init = lr.glm53_kda_init;
            st.glm53_q_ring = std::move(lr.glm53_q_ring);
            st.glm53_k_ring = std::move(lr.glm53_k_ring);
            st.glm53_v_ring = std::move(lr.glm53_v_ring);
            st.glm53_kda_s = std::move(lr.glm53_kda_s);
            st.ds4_win_ring = std::move(lr.ds4_win_ring);
        }
        for (size_t i = 0; i < ds4_srcs_.size(); ++i) {
            ds4_srcs_[i].comp_kv_ring = std::move(pf.ds4_srcs[i].comp_kv_ring);
            ds4_srcs_[i].comp_score_ring = std::move(pf.ds4_srcs[i].comp_score_ring);
        }
    }

    static uint64_t checked_mul_u64(uint64_t a, uint64_t b, uint64_t c = 1u, uint64_t d = 1u) {
        uint64_t p = a;
        if (!maya::exec::PerSlotDraftLayout::checked_mul(p, b, p) ||
            !maya::exec::PerSlotDraftLayout::checked_mul(p, c, p) ||
            !maya::exec::PerSlotDraftLayout::checked_mul(p, d, p)) {
            throw std::runtime_error("state codec: state size calculation overflow");
        }
        return p;
    }

    struct layer_vec_sizes {
        uint64_t sz[11] = {};
    };
    struct ds4_vec_sizes {
        uint64_t ckv = 0, ik = 0;
    };
    struct parsed_fixed_tail {
        bool has_meta = false;
        bool has_saved_sizes = false;
        bool has_saved_storage_mode = false;
        uint8_t saved_storage_mode = 0u;
        uint64_t saved_digest = 0ull;
        std::vector<std::vector<float>> saved_taps;
        std::vector<layer_vec_sizes> saved_layer_sizes;
        std::vector<ds4_vec_sizes> saved_ds4_sizes;
    };

    // Findings 32 & 36: Shared Q4FM + Q4F2 / legacy Q4FZ tail parser used by BOTH
    // restore_fixed_state and attach_shared_prefix.
    parsed_fixed_tail parse_fixed_tail_records(maya::exec::StateReader &r) const {
        parsed_fixed_tail out{};
        while (!r.eof()) {
            const uint32_t tag = r.u32();
            if (tag == maya::exec::kFixedMetaTag && !out.has_meta) {
                out.has_meta = true;
                out.saved_digest = r.u64();
                const uint32_t ntaps = r.u32();
                if (ntaps != 0u && ntaps != layers.size()) {
                    throw std::runtime_error("state codec: tap layer count mismatch");
                }
                out.saved_taps.resize(ntaps);
                for (uint32_t il = 0; il < ntaps; ++il) read_f32_vec(r, out.saved_taps[il]);
            } else if ((tag == maya::exec::kFixedSizesV2Tag || tag == maya::exec::kFixedSizesTag) &&
                       !out.has_saved_sizes) {
                out.has_saved_sizes = true;
                if (tag == maya::exec::kFixedSizesV2Tag) {
                    out.has_saved_storage_mode = true;
                    out.saved_storage_mode = r.u8();
                    if (out.saved_storage_mode > 1u) {
                        throw std::runtime_error("state codec: invalid fixed storage mode");
                    }
                } else {
                    // Legacy Q4FZ record from parent layout has NO leading storage_mode byte.
                    out.has_saved_storage_mode = false;
                    out.saved_storage_mode = 0u;
                }
                const uint32_t snl = r.u32();
                if (snl != layers.size()) {
                    throw std::runtime_error("state codec: saved layer size count mismatch");
                }
                out.saved_layer_sizes.resize(snl);
                for (uint32_t il = 0; il < snl; ++il) {
                    for (int k = 0; k < 11; ++k) out.saved_layer_sizes[il].sz[k] = r.u64();
                }
                const uint32_t sns = r.u32();
                if (sns != ds4_srcs_.size()) {
                    throw std::runtime_error("state codec: saved ds4 size count mismatch");
                }
                out.saved_ds4_sizes.resize(sns);
                for (uint32_t si = 0; si < sns; ++si) {
                    out.saved_ds4_sizes[si].ckv = r.u64();
                    out.saved_ds4_sizes[si].ik = r.u64();
                }
            } else {
                throw std::runtime_error("state codec: trailing bytes in state record");
            }
        }
        return out;
    }

    // Finding 02: Centralize CPU fixed-body recurrent & token-history validation across
    // load_state, restore_fixed_state, and shared-prefix checkpoint admission.
    void validate_parsed_fixed_body(const parsed_fixed &pf, uint32_t target_pos) const {
        if (hy4_real_) {
            if (pf.hy4_hist.size() != target_pos) {
                throw std::runtime_error("state codec: hy4 token history length mismatch");
            }
        } else if (!pf.hy4_hist.empty()) {
            throw std::runtime_error("state codec: unexpected hy4 token history on non-hy4 model");
        }
        if (ds4_real_) {
            if (pf.ds4_ctoks.size() != target_pos) {
                throw std::runtime_error("state codec: ds4 token history length mismatch");
            }
        } else if (!pf.ds4_ctoks.empty()) {
            throw std::runtime_error("state codec: unexpected ds4 token history on non-ds4 model");
        }
        if (pf.layers.size() != layers.size()) {
            throw std::runtime_error("state codec: fixed layer count mismatch");
        }
        if (pf.ds4_srcs.size() != ds4_srcs_.size()) {
            throw std::runtime_error("state codec: ds4 source count mismatch");
        }

        const uint32_t nc_run =
            (max_layers_ > 0u && max_layers_ < n_layer) ? max_layers_ : n_layer;
        const uint32_t glm_run =
            (max_layers_ > 0u && max_layers_ < glm53_cfg_.trunk_layers) ? max_layers_ : glm53_cfg_.trunk_layers;
        const uint32_t ds4_run =
            (max_layers_ > 0u && max_layers_ < n_layer) ? max_layers_ : n_layer;

        for (uint32_t il = 0; il < layers.size(); ++il) {
            const auto &lr = pf.layers[il];

            // 1. Generic KDA recurrent state
            const bool is_gen_kda = supports_kv_ring() && (role(il, recipe::role_kda_q) != nullptr);
            if (lr.kda_init) {
                const uint64_t exp_kda = checked_mul_u64(H, HD, HD) + checked_mul_u64(9u, E);
                if (!is_gen_kda || lr.kda_state.size() != exp_kda) {
                    throw std::runtime_error("state codec: invalid KDA role or state size");
                }
            } else {
                if (!lr.kda_state.empty()) {
                    throw std::runtime_error("state codec: unexpected data for uninitialized KDA state");
                }
                if (is_gen_kda && target_pos > 0u) {
                    throw std::runtime_error("state codec: missing required KDA state at positive position");
                }
            }

            // 2. Qwen4 GDN recurrent state
            const bool is_q4_gdn = qwen4 && (role(il, MAYA_W_ssm_conv1d) != nullptr);
            if (lr.gdn_init) {
                if (!is_q4_gdn || geom.value_dim <= 0 || geom.conv_dim <= 0) {
                    throw std::runtime_error("state codec: invalid GDN role or geometry");
                }
                const uint64_t d_conv = static_cast<uint64_t>(std::max<int64_t>(1, geom.ssm_d_conv));
                const uint64_t exp_hist = checked_mul_u64(d_conv - 1u, static_cast<uint64_t>(geom.conv_dim));
                const uint64_t exp_state = static_cast<uint64_t>(geom.value_dim);
                if (lr.gdn_hist.size() != exp_hist || lr.gdn_state.size() != exp_state) {
                    throw std::runtime_error("state codec: invalid GDN recurrent state size");
                }
            } else {
                if (!lr.gdn_hist.empty() || !lr.gdn_state.empty()) {
                    throw std::runtime_error("state codec: unexpected data for uninitialized GDN state");
                }
                if (is_q4_gdn && target_pos > 0u) {
                    throw std::runtime_error("state codec: missing required GDN state at positive position");
                }
            }

            // 3. IK2 shortconv histories (enforce exact geometry so short history cannot pass with init=true!)
            if (lr.ik2_hist_init) {
                if (!ik2_real_) {
                    throw std::runtime_error("state codec: ik2_hist_init on non-ik2 model");
                }
                const uint64_t depth = (ik2_cfg_.conv_taps > 1u) ? (ik2_cfg_.conv_taps - 1u) : 1u;
                const uint64_t exp_kh = checked_mul_u64(depth, KVH, HD);
                const uint64_t exp_eh = checked_mul_u64(depth, E);
                if (lr.k_hist.size() != exp_kh || lr.v_hist.size() != exp_kh ||
                    lr.ap_hist.size() != exp_eh || lr.fp_hist.size() != exp_eh) {
                    throw std::runtime_error("state codec: invalid IK2 shortconv history size");
                }
            } else {
                if (!lr.k_hist.empty() || !lr.v_hist.empty() || !lr.ap_hist.empty() || !lr.fp_hist.empty()) {
                    throw std::runtime_error("state codec: unexpected data for uninitialized IK2 history");
                }
                if (ik2_real_ && target_pos > 0u) {
                    throw std::runtime_error("state codec: missing required IK2 history at positive position");
                }
            }

            // 4. NC GDP recurrent rings & state
            const bool is_nc_gdp =
                nc_real_ && il < nc_run && !nc_cfg_.is_paired_moe_slot(il) && nc_cfg_.kind(il) == 'M';
            if (lr.nc_gdp_init) {
                if (!is_nc_gdp) {
                    throw std::runtime_error("state codec: nc_gdp_init on non-GDP layer");
                }
                const uint64_t NH = nc_cfg_.gdp_n_v_heads;
                const uint64_t QKD = nc_cfg_.gdp_qk_head_dim;
                const uint64_t VD = nc_cfg_.gdp_v_head_dim;
                const uint64_t HH = nc_cfg_.gdp_num_householder;
                const uint64_t hist_n = (nc_cfg_.gdp_conv_kernel > 0u) ? (nc_cfg_.gdp_conv_kernel - 1u) : 0u;
                const uint64_t exp_q = checked_mul_u64(hist_n, NH, QKD);
                const uint64_t exp_k = checked_mul_u64(hist_n, HH, NH, QKD);
                const uint64_t exp_v = checked_mul_u64(hist_n, HH, NH, VD);
                const uint64_t exp_s = checked_mul_u64(NH, VD, QKD);
                if (lr.nc_q_ring.size() != exp_q || lr.nc_k_ring.size() != exp_k ||
                    lr.nc_v_ring.size() != exp_v || lr.nc_gdp_state.size() != exp_s) {
                    throw std::runtime_error("state codec: invalid NC GDP recurrent state size");
                }
            } else {
                if (!lr.nc_q_ring.empty() || !lr.nc_k_ring.empty() ||
                    !lr.nc_v_ring.empty() || !lr.nc_gdp_state.empty()) {
                    throw std::runtime_error("state codec: unexpected data for uninitialized NC GDP state");
                }
                if (is_nc_gdp && target_pos > 0u) {
                    throw std::runtime_error("state codec: missing required NC GDP state at positive position");
                }
            }

            // 5. GLM53 KDA recurrent rings & state
            const bool is_glm_kda =
                glm53_real_ && il < glm_run && glm53_cfg_.layer_is_kda(il);
            if (lr.glm53_kda_init) {
                if (!is_glm_kda) {
                    throw std::runtime_error("state codec: glm53_kda_init on non-KDA layer");
                }
                const uint64_t DK = glm53_cfg_.kda_head_dim;
                const uint64_t DI = glm53_cfg_.kda_inner_dim();
                const uint64_t hist_n = (glm53_cfg_.ssm_conv_kernel > 0u) ? (glm53_cfg_.ssm_conv_kernel - 1u) : 0u;
                const uint64_t exp_r = checked_mul_u64(hist_n, DI);
                const uint64_t exp_s = checked_mul_u64(H, DK, DK);
                if (lr.glm53_q_ring.size() != exp_r || lr.glm53_k_ring.size() != exp_r ||
                    lr.glm53_v_ring.size() != exp_r || lr.glm53_kda_s.size() != exp_s) {
                    throw std::runtime_error("state codec: invalid GLM53 KDA recurrent state size");
                }
            } else {
                if (!lr.glm53_q_ring.empty() || !lr.glm53_k_ring.empty() ||
                    !lr.glm53_v_ring.empty() || !lr.glm53_kda_s.empty()) {
                    throw std::runtime_error("state codec: unexpected data for uninitialized GLM53 KDA state");
                }
                if (is_glm_kda && target_pos > 0u) {
                    throw std::runtime_error("state codec: missing required GLM53 KDA state at positive position");
                }
            }

            // 6. DS4 sliding window ring
            if (ds4_real_ && il < ds4_run) {
                const uint64_t exp_win = checked_mul_u64(ds4_cfg_.sliding_window, HD);
                if (target_pos > 0u) {
                    if (lr.ds4_win_ring.size() != exp_win) {
                        throw std::runtime_error("state codec: invalid DS4 window ring size");
                    }
                } else if (!lr.ds4_win_ring.empty() && lr.ds4_win_ring.size() != exp_win) {
                    throw std::runtime_error("state codec: invalid DS4 window ring size at position 0");
                }
            } else if (!lr.ds4_win_ring.empty()) {
                throw std::runtime_error("state codec: unexpected DS4 window ring on non-DS4 or unexecuted layer");
            }
        }

        // 7. DS4 per-source compressor rings
        if (ds4_real_) {
            std::vector<uint32_t> comp_ratio(ds4_srcs_.size(), 0u);
            for (uint32_t il = 0; il < ds4_run; ++il) {
                const uint32_t r = ds4_cfg_.layer_ratio[il];
                const int32_t si = ds4_cfg_.layer_src[il];
                if (r > 1u && si >= 0 && static_cast<size_t>(si) < comp_ratio.size() &&
                    ds4_cfg_.layer_is_kv_src[il] &&
                    role(il, ds4_compressor_kv) != nullptr && role(il, ds4_compressor_norm) != nullptr) {
                    comp_ratio[static_cast<size_t>(si)] = r;
                }
            }
            for (size_t si = 0; si < pf.ds4_srcs.size(); ++si) {
                const auto &sr = pf.ds4_srcs[si];
                if (comp_ratio[si] == 0u) {
                    if (!sr.comp_kv_ring.empty() || !sr.comp_score_ring.empty()) {
                        throw std::runtime_error("state codec: unexpected DS4 compressor ring data");
                    }
                } else {
                    const uint64_t exp_cr = checked_mul_u64(comp_ratio[si], HD);
                    if (target_pos > 0u) {
                        if (sr.comp_kv_ring.size() != exp_cr || sr.comp_score_ring.size() != exp_cr) {
                            throw std::runtime_error("state codec: invalid DS4 compressor ring size");
                        }
                    } else {
                        const bool both_empty = sr.comp_kv_ring.empty() && sr.comp_score_ring.empty();
                        const bool both_exact = (sr.comp_kv_ring.size() == exp_cr && sr.comp_score_ring.size() == exp_cr);
                        if (!both_empty && !both_exact) {
                            throw std::runtime_error("state codec: invalid DS4 compressor ring size at position 0");
                        }
                    }
                }
            }
        } else {
            for (const auto &sr : pf.ds4_srcs) {
                if (!sr.comp_kv_ring.empty() || !sr.comp_score_ring.empty()) {
                    throw std::runtime_error("state codec: unexpected DS4 compressor ring on non-DS4 model");
                }
            }
        }
    }

    // Finding 32: Derive EXACT required per-layer (all 11 vectors including index 10 pooled)
    // and per-DS4-source vector lengths for EVERY generic & native role using checked products.
    // Returns true only when the destination layout is proved completely (Finding 32).
    bool compute_expected_cpu_kv_sizes(uint32_t target_pos, bool ring_mode,
                                       std::vector<layer_vec_sizes> &out_layers,
                                       std::vector<ds4_vec_sizes> &out_ds4) const {
        out_layers.assign(layers.size(), layer_vec_sizes{});
        out_ds4.assign(ds4_srcs_.size(), ds4_vec_sizes{});
        if (target_pos == 0u) return true;
        const uint64_t np = static_cast<uint64_t>(target_pos);

        if (supports_kv_ring()) {
            for (uint32_t il = 0; il < layers.size(); ++il) {
                const auto spec = describe_generic_layer_kv(il);
                auto &sz = out_layers[il].sz;
                if (spec.kind == generic_attn_kind::gqa || spec.kind == generic_attn_kind::swa) {
                    if (spec.vec_k_w == 0u || spec.vec_v_w == 0u) return false;
                    if (!ring_mode) {
                        sz[0] = checked_mul_u64(np, spec.vec_k_w);
                        sz[1] = checked_mul_u64(np, spec.vec_v_w);
                    }
                } else if (spec.kind == generic_attn_kind::mla) {
                    if (spec.vec_mla_lat_w == 0u || spec.vec_mla_rope_w == 0u) return false;
                    if (!ring_mode) {
                        sz[3] = checked_mul_u64(np, spec.vec_mla_lat_w);
                        sz[4] = checked_mul_u64(np, spec.vec_mla_rope_w);
                    }
                } else if (spec.kind == generic_attn_kind::msa) {
                    if (spec.vec_k_w == 0u || spec.vec_v_w == 0u || spec.vec_ki_w == 0u) return false;
                    sz[0] = checked_mul_u64(np, spec.vec_k_w);
                    sz[1] = checked_mul_u64(np, spec.vec_v_w);
                    sz[2] = checked_mul_u64(np, spec.vec_ki_w);
                }
            }
            return true;
        }
        if (qwen4) {
            const uint64_t nkv = checked_mul_u64(KVH, HD);
            if (nkv == 0u) return false;
            for (uint32_t il = 0; il < layers.size(); ++il) {
                const bool is_attn = (role(il, MAYA_W_wqkv) != nullptr || role(il, MAYA_W_wq) != nullptr);
                if (is_attn) {
                    out_layers[il].sz[0] = checked_mul_u64(np, nkv);
                    out_layers[il].sz[1] = checked_mul_u64(np, nkv);
                }
            }
            return true;
        }
        if (ik2_real_) {
            const uint64_t kv_w = checked_mul_u64(KVH, HD);
            if (kv_w == 0u) return false;
            for (uint32_t il = 0; il < layers.size(); ++il) {
                out_layers[il].sz[0] = checked_mul_u64(np, kv_w);
                out_layers[il].sz[1] = checked_mul_u64(np, kv_w);
            }
            return true;
        }
        if (nc_real_) {
            const uint32_t run_l = (max_layers_ > 0u && max_layers_ < n_layer) ? max_layers_ : n_layer;
            const uint64_t kv_w = checked_mul_u64(KVH, HD);
            if (kv_w == 0u) return false;
            for (uint32_t il = 0; il < run_l && il < layers.size(); ++il) {
                if (nc_cfg_.is_paired_moe_slot(il) || nc_cfg_.kind(il) != '*') continue;
                out_layers[il].sz[0] = checked_mul_u64(np, kv_w);
                out_layers[il].sz[1] = checked_mul_u64(np, kv_w);
                const bool has_idx =
                    (role(il, nc_dsa_idx_wq_b) != nullptr && role(il, nc_dsa_idx_wk) != nullptr &&
                     role(il, nc_dsa_idx_weights_proj) != nullptr);
                if (has_idx) {
                    if (nc_cfg_.dsa_head_dim == 0u) return false;
                    out_layers[il].sz[2] = checked_mul_u64(np, nc_cfg_.dsa_head_dim);
                }
            }
            return true;
        }
        if (glm53_real_) {
            const uint32_t trunk = glm53_cfg_.trunk_layers;
            const uint32_t run_l = (max_layers_ > 0u && max_layers_ < trunk) ? max_layers_ : trunk;
            if (glm53_cfg_.kv_lora_rank == 0u || glm53_cfg_.indexer_key_dim == 0u) return false;
            for (uint32_t il = 0; il < run_l && il < layers.size(); ++il) {
                if (glm53_cfg_.layer_is_kda(il)) continue;
                out_layers[il].sz[5] = checked_mul_u64(np, glm53_cfg_.kv_lora_rank);
                out_layers[il].sz[6] = checked_mul_u64(np, glm53_cfg_.indexer_key_dim);
                out_layers[il].sz[7] = checked_mul_u64(np, glm53_cfg_.indexer_key_dim);
            }
            return true;
        }
        if (hy4_real_) {
            const uint32_t run_l =
                (max_layers_ > 0u && max_layers_ < hy4_cfg_.n_trunk) ? max_layers_ : hy4_cfg_.n_trunk;
            const uint64_t KR = static_cast<uint64_t>(hy4_cfg_.kv_lora) + static_cast<uint64_t>(hy4_cfg_.rope_dim);
            if (KR == 0u) return false;
            for (uint32_t il = 0; il < run_l && il < layers.size(); ++il) {
                const int32_t kv_src_il = (il < hy4_cfg_.layer_kv_src.size()) ? hy4_cfg_.layer_kv_src[il] : -1;
                const bool is_yoco_cons = (kv_src_il >= 0 && static_cast<uint32_t>(kv_src_il) != il);
                if (!is_yoco_cons) {
                    out_layers[il].sz[8] = checked_mul_u64(np, KR);
                }
                if (il < hy4_cfg_.has_indexer.size() && hy4_cfg_.has_indexer[il] != 0u) {
                    if (hy4_cfg_.ix_dim == 0u) return false;
                    out_layers[il].sz[9] = checked_mul_u64(np, 2u, hy4_cfg_.ix_dim);
                    const uint64_t completed_pools =
                        (hy4_cfg_.ix_kpool > 0u) ? (np / static_cast<uint64_t>(hy4_cfg_.ix_kpool)) : 0u;
                    out_layers[il].sz[10] = checked_mul_u64(completed_pools, hy4_cfg_.ix_dim);
                }
            }
            return true;
        }
        if (ds4_real_) {
            const uint32_t run_l = (max_layers_ > 0u && max_layers_ < n_layer) ? max_layers_ : n_layer;
            if (HD == 0u) return false;
            for (uint32_t il = 0; il < run_l && il < ds4_cfg_.layer_src.size(); ++il) {
                const int32_t si = ds4_cfg_.layer_src[il];
                const uint32_t ratio = ds4_cfg_.layer_ratio[il];
                if (si < 0 || ratio == 0u || static_cast<size_t>(si) >= ds4_srcs_.size()) continue;
                if (!ds4_cfg_.layer_is_kv_src[il]) continue;
                if (role(il, ds4_compressor_kv) == nullptr || role(il, ds4_compressor_norm) == nullptr) continue;
                const uint64_t completed_groups = np / static_cast<uint64_t>(ratio);
                out_ds4[static_cast<size_t>(si)].ckv = checked_mul_u64(completed_groups, HD);
                if (role(il, ds4_indexer_attn_k) != nullptr) {
                    if (ds4_cfg_.indexer_dim == 0u) return false;
                    out_ds4[static_cast<size_t>(si)].ik = checked_mul_u64(completed_groups, ds4_cfg_.indexer_dim);
                }
            }
            return true;
        }
        return false;
    }

    void validate_live_history_lengths_for_save(const char *op) const {
        if (history_hashes_.size() != static_cast<size_t>(position) + 1u) {
            throw std::runtime_error(std::string("cpu_model: prefix history length mismatch before ") + op);
        }
        if (hy4_real_) {
            if (hy4_token_hist_.size() != static_cast<size_t>(position)) {
                throw std::runtime_error(std::string("cpu_model: hy4 token history length mismatch before ") + op);
            }
        } else if (!hy4_token_hist_.empty()) {
            throw std::runtime_error(std::string("cpu_model: unexpected hy4 token history before ") + op);
        }
        if (ds4_real_) {
            if (ds4_ctoks_.size() != static_cast<size_t>(position)) {
                throw std::runtime_error(std::string("cpu_model: ds4 token history length mismatch before ") + op);
            }
        } else if (!ds4_ctoks_.empty()) {
            throw std::runtime_error(std::string("cpu_model: unexpected ds4 token history before ") + op);
        }
    }

    void save_fixed_state(std::vector<uint8_t> &out) const {
        if (kv_ring_on && !supports_kv_ring()) {
            throw std::runtime_error("cpu_model: save_fixed_state is unsupported while KV ring is enabled");
        }
        require_not_poisoned("save_fixed_state");
        validate_live_history_lengths_for_save("save_fixed_state");
        maya::exec::StateWriter w(out);
        maya::exec::write_state_header(w, make_state_header(maya::exec::kMagicQ4RF));
        write_fixed_body(w);
        // Findings 02 & 20: Bind Q4RF fixed-only restore point to exact retained prefix digest
        // and preserve per-layer last_tap across valid rollbacks.
        w.u32(maya::exec::kFixedMetaTag);
        w.u64(history_hashes_[position]);
        w.u32(static_cast<uint32_t>(layers.size()));
        for (const layer_state &st : layers) {
            write_f32_vec(w, st.last_tap, st.last_tap.size());
        }
        // Findings 09, 32 & 36: Write Q4F2 (new mode-bearing tag keeping legacy Q4FZ untouched)
        // with explicit storage_mode (1=ring, 0=vector) plus exact per-layer and per-source KV lengths.
        w.u32(maya::exec::kFixedSizesV2Tag);
        w.u8((kv_ring_on && supports_kv_ring()) ? 1u : 0u);
        w.u32(static_cast<uint32_t>(layers.size()));
        for (const layer_state &st : layers) {
            w.u64(static_cast<uint64_t>(st.k_cache.size()));
            w.u64(static_cast<uint64_t>(st.v_cache.size()));
            w.u64(static_cast<uint64_t>(st.ki_cache.size()));
            w.u64(static_cast<uint64_t>(st.mla_latent.size()));
            w.u64(static_cast<uint64_t>(st.mla_krope.size()));
            w.u64(static_cast<uint64_t>(st.glm53_lat_cache.size()));
            w.u64(static_cast<uint64_t>(st.glm53_ik_cache.size()));
            w.u64(static_cast<uint64_t>(st.glm53_ig_cache.size()));
            w.u64(static_cast<uint64_t>(st.hy4_kv_cache.size()));
            w.u64(static_cast<uint64_t>(st.hy4_ivg_cache.size()));
            w.u64(static_cast<uint64_t>(st.hy4_pooled_cache.size()));
        }
        w.u32(static_cast<uint32_t>(ds4_srcs_.size()));
        for (const ds4_src_state &ss : ds4_srcs_) {
            w.u64(static_cast<uint64_t>(ss.ckv_cache.size()));
            w.u64(static_cast<uint64_t>(ss.ik_cache.size()));
        }
    }

    void restore_fixed_state(const uint8_t *data, size_t n) {
        restore_fixed_state_impl(data, n, /*allow_from_tx_poison=*/false);
    }

    void restore_fixed_state_impl(const uint8_t *data, size_t n, bool allow_from_tx_poison) {
        if (kv_ring_on && !supports_kv_ring()) {
            throw std::runtime_error("cpu_model: restore_fixed_state is unsupported while KV ring is enabled");
        }
        flush_batch_lanes();
        if (!allow_from_tx_poison) {
            // Finding 07 #4: Fixed-only restore cannot rebuild damaged KV or clear quarantine.
            require_not_poisoned("restore_fixed_state");
        }
        maya::exec::StateReader r(data, n);
        const auto hdr = maya::exec::read_state_header(r, maya::exec::kMagicQ4RF, make_state_header(maya::exec::kMagicQ4RF));
        if (hdr.position > static_cast<uint32_t>(std::numeric_limits<int32_t>::max()) - 16u) {
            throw std::runtime_error("state codec: restore point position exceeds supported bounds");
        }
        if (hdr.position > position) {
            throw std::runtime_error("state codec: restore point position exceeds sequence length");
        }
        parsed_fixed pf = parse_fixed_body(r);
        parsed_fixed_tail tail = parse_fixed_tail_records(r);
        r.require_eof();

        // Finding 02: Validate fixed body recurrent geometry & token histories before any mutation.
        validate_parsed_fixed_body(pf, hdr.position);

        const bool has_meta = tail.has_meta;
        const bool has_saved_sizes = tail.has_saved_sizes;
        const bool has_saved_storage_mode = tail.has_saved_storage_mode;
        const uint8_t saved_storage_mode = tail.saved_storage_mode;
        const uint64_t saved_digest = tail.saved_digest;
        std::vector<std::vector<float>> saved_taps = std::move(tail.saved_taps);
        const auto &saved_layer_sizes = tail.saved_layer_sizes;
        const auto &saved_ds4_sizes = tail.saved_ds4_sizes;

        // Finding 02: Validate fixed-only restore against retained prefix identity
        // and refuse portable positive fixed restores over unknown legacy history.
        if (hdr.position > 0u) {
            if (!has_meta || saved_digest == maya::exec::kPrefixHistoryUnknown ||
                hdr.position >= history_hashes_.size() ||
                history_hashes_[hdr.position] == maya::exec::kPrefixHistoryUnknown ||
                history_hashes_[hdr.position] != saved_digest) {
                throw std::runtime_error("state codec: fixed restore point prefix identity mismatch");
            }
        }
        const uint8_t local_storage_mode = (kv_ring_on && supports_kv_ring()) ? 1u : 0u;
        // Findings 32 & 36: Isolate explicit Q4F2 storage_mode check FIRST (even when sizes match!).
        if (has_saved_sizes && has_saved_storage_mode && saved_storage_mode != local_storage_mode) {
            throw std::runtime_error("state codec: fixed restore storage layout mismatch (ring vs vector)");
        }
        // Finding 25 & 32: Preflight every active CPU KV ring (logical length, geometry, AND
        // required row availability after any prior evictions) BEFORE mutating any state.
        const uint32_t old_pos = position;
        const uint32_t new_pos = hdr.position;
        if (supports_kv_ring() && kv_ring_on && new_pos > 0u) {
            for (uint32_t il = 0; il < n_layer; ++il) {
                const auto spec = describe_generic_layer_kv(il);
                const layer_state &st = layers[il];
                if (!spec.uses_ring) continue;
                if (!st.kv_store) {
                    throw std::runtime_error("state codec: missing destination kv_store for ring fixed restore");
                }
                if (st.kv_store->values() != spec.expected_pad || st.kv_store_pad != spec.expected_pad ||
                    st.kv_store_window != spec.expected_window) {
                    throw std::runtime_error("state codec: destination kv_store geometry mismatch on fixed restore");
                }
            }
        }
        for (uint32_t il = 0; il < layers.size(); ++il) {
            const layer_state &st = layers[il];
            if (!st.kv_store) continue;
            if (static_cast<uint64_t>(hdr.position) > st.kv_store->tokens()) {
                throw std::runtime_error("state codec: restore point position exceeds kv_store length");
            }
            if (hdr.position > 0u) {
                const uint32_t eff_win =
                    supports_kv_ring() ? describe_generic_layer_kv(il).expected_window : st.kv_store_window;
                const uint32_t req_lo =
                    (eff_win > 0u && hdr.position + 1u > eff_win)
                        ? (hdr.position + 1u - eff_win)
                        : 0u;
                for (uint32_t j = req_lo; j < hdr.position; ++j) {
                    if (!kv_store_row_available(st, j)) {
                        throw std::runtime_error(
                            "state codec: cannot rewind kv_store because required rows were evicted");
                    }
                }
            }
        }
        // Findings 09, 32 & 36: Derive EXACT target lengths for BOTH tagged-table AND
        // table-free fixed restores, apply the exact same lower-bound checks before
        // mutation, and trim unconditionally to target sizes (including at equal positive
        // position and when completed compressed groups == 0). Refuse any layout that
        // cannot be proved.
        std::vector<layer_vec_sizes> exp_layers;
        std::vector<ds4_vec_sizes> exp_ds4;
        const bool layout_proved =
            compute_expected_cpu_kv_sizes(new_pos, local_storage_mode != 0u, exp_layers, exp_ds4);
        if (!layout_proved) {
            throw std::runtime_error("state codec: cannot prove exact cache layout for fixed restore");
        }
        if (has_saved_sizes) {
            for (size_t il = 0; il < layers.size(); ++il) {
                const auto &ss = saved_layer_sizes[il].sz;
                const auto &ex = exp_layers[il].sz;
                for (int k = 0; k < 11; ++k) {
                    if (ss[k] != ex[k]) {
                        throw std::runtime_error(
                            has_saved_storage_mode
                                ? "state codec: fixed restore KV vector length disagrees with layer geometry"
                                : "state codec: legacy Q4FZ fixed layout incompatible with destination geometry");
                    }
                }
            }
            for (size_t si = 0; si < ds4_srcs_.size(); ++si) {
                if (saved_ds4_sizes[si].ckv != exp_ds4[si].ckv ||
                    saved_ds4_sizes[si].ik != exp_ds4[si].ik) {
                    throw std::runtime_error(
                        has_saved_storage_mode
                            ? "state codec: fixed restore ds4 vector length disagrees with source geometry"
                            : "state codec: legacy Q4FZ ds4 layout incompatible with destination geometry");
                }
            }
        }
        for (size_t il = 0; il < layers.size(); ++il) {
            const layer_state &st = layers[il];
            const auto &ex = exp_layers[il].sz;
            if (st.k_cache.size() < ex[0] || st.v_cache.size() < ex[1] ||
                st.ki_cache.size() < ex[2] || st.mla_latent.size() < ex[3] ||
                st.mla_krope.size() < ex[4] || st.glm53_lat_cache.size() < ex[5] ||
                st.glm53_ik_cache.size() < ex[6] || st.glm53_ig_cache.size() < ex[7] ||
                st.hy4_kv_cache.size() < ex[8] || st.hy4_ivg_cache.size() < ex[9] ||
                st.hy4_pooled_cache.size() < ex[10]) {
                throw std::runtime_error("state codec: live layer cache shorter than required target restore length");
            }
        }
        for (size_t si = 0; si < ds4_srcs_.size(); ++si) {
            if (ds4_srcs_[si].ckv_cache.size() < exp_ds4[si].ckv ||
                ds4_srcs_[si].ik_cache.size() < exp_ds4[si].ik) {
                throw std::runtime_error("state codec: live ds4 cache shorter than required target restore length");
            }
        }
        (void) old_pos;

        // Finding 09: Quarantine owner if ANY post-mutation step (including kv_store->rewind
        // spill-deque allocation) throws after retiring windows or trimming vectors!
        try {
            retire_verify_window();

            // Findings 09, 25 & 32: Trim KV caches (and optional CPU KV rings) unconditionally
            // to the exact proved target lengths for BOTH tagged and table-free restores
            // (recovering same-position dirty layers and zero-group compressed sources alike).
            for (size_t il = 0; il < layers.size(); ++il) {
                layer_state &st = layers[il];
                const auto &ex = exp_layers[il].sz;
                st.k_cache.resize(static_cast<size_t>(ex[0]));
                st.v_cache.resize(static_cast<size_t>(ex[1]));
                st.ki_cache.resize(static_cast<size_t>(ex[2]));
                st.mla_latent.resize(static_cast<size_t>(ex[3]));
                st.mla_krope.resize(static_cast<size_t>(ex[4]));
                st.glm53_lat_cache.resize(static_cast<size_t>(ex[5]));
                st.glm53_ik_cache.resize(static_cast<size_t>(ex[6]));
                st.glm53_ig_cache.resize(static_cast<size_t>(ex[7]));
                st.hy4_kv_cache.resize(static_cast<size_t>(ex[8]));
                st.hy4_ivg_cache.resize(static_cast<size_t>(ex[9]));
                st.hy4_pooled_cache.resize(static_cast<size_t>(ex[10]));
            }
            for (size_t si = 0; si < ds4_srcs_.size(); ++si) {
                ds4_srcs_[si].ckv_cache.resize(static_cast<size_t>(exp_ds4[si].ckv));
                ds4_srcs_[si].ik_cache.resize(static_cast<size_t>(exp_ds4[si].ik));
            }
            // Always check per-layer kv_store actual token length (covers same-position dirty rings!).
            for (layer_state &st : layers) {
                if (!st.kv_store) continue;
                if (new_pos == 0u) {
                    st.kv_store.reset();
                    st.kv_store_pad = 0u;
                    st.kv_store_window = 0u;
                    st.kv_store_unavail.clear();
                } else if (st.kv_store->tokens() > new_pos) {
                    st.kv_store->rewind(new_pos);
                    if (st.kv_store_unavail.size() > new_pos) {
                        st.kv_store_unavail.resize(new_pos);
                    }
                }
            }
            position = new_pos;
            steps = hdr.steps;
            apply_fixed(std::move(pf));
            // Finding 20: Restore exact captured last_tap on rollback or clear stale taps cleanly.
            if (saved_taps.size() == layers.size()) {
                for (size_t il = 0; il < layers.size(); ++il) layers[il].last_tap = std::move(saved_taps[il]);
            } else {
                for (layer_state &st : layers) st.last_tap.clear();
            }
            if (history_hashes_.size() > static_cast<size_t>(new_pos) + 1u) {
                history_hashes_.resize(static_cast<size_t>(new_pos) + 1u);
            }
            if (history_hashes_.empty()) history_hashes_.push_back(maya::exec::kPrefixHistoryInit);
            if (active_slot_tokens_.size() > new_pos) active_slot_tokens_.resize(new_pos);
            if (prefix_sharing_ && prefix_pool_) {
                const uint32_t B = prefix_align();
                const uint32_t keep_blocks = (B > 0u) ? std::min<uint32_t>(
                    static_cast<uint32_t>(active_chain_hashes_.size()), new_pos / B) : 0u;
                const size_t per_blk = layers.size() + ds4_srcs_.size();
                while (active_pinned_blocks_.size() > keep_blocks * per_blk) {
                    const maya::kv::Hash128 h = active_pinned_blocks_.back();
                    active_pinned_blocks_.pop_back();
                    prefix_pool_->release_block(h);
                }
                if (!active_pinned_checkpoint_.is_zero()) {
                    const maya::kv::Hash128 cp = active_pinned_checkpoint_;
                    active_pinned_checkpoint_ = {};
                    prefix_pool_->release_checkpoint(cp);
                }
                maya::exec::trim_prefix_chain_for_rewind(active_chain_hashes_, active_kv_chain_hashes_,
                                                         active_shared_prefix_tokens_, new_pos, B);
            }
            maya::exec::update_seal_identity_on_rewind(new_pos, active_shared_prefix_tokens_,
                                                       active_prefix_seal_key_, active_prefix_mixed_private_);
            ++active_prefix_version_;
            if (allow_from_tx_poison) {
                active_slot_poisoned_ = false;
            }
        } catch (...) {
            retire_verify_window();
            active_slot_poisoned_ = true;
            throw;
        }
    }

    void save_state(std::vector<uint8_t> &out) const {
        if (kv_ring_on && !supports_kv_ring()) {
            throw std::runtime_error("cpu_model: save_state is unsupported while KV ring is enabled");
        }
        require_not_poisoned("save_state");
        validate_live_history_lengths_for_save("save_state");
        maya::exec::StateWriter w(out);
        maya::exec::write_state_header(w, make_state_header(maya::exec::kMagicQ4RS));
        write_fixed_body(w);
        w.u32(static_cast<uint32_t>(layers.size()));
        for (const layer_state &st : layers) {
            write_f32_vec(w, st.k_cache, st.k_cache.size());
            write_f32_vec(w, st.v_cache, st.v_cache.size());
            write_f32_vec(w, st.ki_cache, st.ki_cache.size());
            write_f32_vec(w, st.mla_latent, st.mla_latent.size());
            write_f32_vec(w, st.mla_krope, st.mla_krope.size());
            write_f32_vec(w, st.glm53_lat_cache, st.glm53_lat_cache.size());
            write_f32_vec(w, st.glm53_ik_cache, st.glm53_ik_cache.size());
            write_f32_vec(w, st.glm53_ig_cache, st.glm53_ig_cache.size());
            write_f32_vec(w, st.hy4_kv_cache, st.hy4_kv_cache.size());
            write_f32_vec(w, st.hy4_ivg_cache, st.hy4_ivg_cache.size());
            write_f32_vec(w, st.hy4_pooled_cache, st.hy4_pooled_cache.size());
        }
        w.u32(static_cast<uint32_t>(ds4_srcs_.size()));
        for (const ds4_src_state &ss : ds4_srcs_) {
            write_f32_vec(w, ss.ckv_cache, ss.ckv_cache.size());
            write_f32_vec(w, ss.ik_cache, ss.ik_cache.size());
        }
        // Findings 02 & 20: Persist prefix history lineage and last_tap in Q4RS.
        w.u32(maya::exec::kFullMetaTag);
        w.u32(static_cast<uint32_t>(history_hashes_.size()));
        for (uint64_t h : history_hashes_) w.u64(h);
        w.u32(static_cast<uint32_t>(layers.size()));
        for (const layer_state &st : layers) {
            write_f32_vec(w, st.last_tap, st.last_tap.size());
        }
        // Finding 25: Persist optional CPU KV ring state in Q4RM section with exact
        // format, required lookback window, and per-row availability.
        bool any_ring = false;
        for (const layer_state &st : layers) {
            if (st.kv_store) {
                any_ring = true;
                break;
            }
        }
        if (any_ring) {
            w.u32(maya::exec::kRingMetaTag);
            w.u32(static_cast<uint32_t>(layers.size()));
            for (const layer_state &st : layers) {
                if (!st.kv_store) {
                    w.u8(0u);
                    continue;
                }
                const uint64_t n_tok = st.kv_store->tokens();
                if (n_tok != position) {
                    throw std::runtime_error("state codec: kv_store length mismatch with position");
                }
                const uint32_t pad = static_cast<uint32_t>(st.kv_store->values());
                w.u8(1u);
                w.u32(static_cast<uint32_t>(kv_ring_fmt));
                w.u32(st.kv_store_window);
                w.u32(pad);
                w.u32(static_cast<uint32_t>(n_tok));
                std::vector<float> fk(pad, 0.0f), fv(pad, 0.0f);
                for (uint64_t pi = 0; pi < n_tok; ++pi) {
                    const bool avail = kv_store_row_available(st, pi);
                    w.u8(avail ? 1u : 0u);
                    if (avail) {
                        st.kv_store->fetch(pi, fk.data(), fv.data(), /*reload=*/false);
                        w.bytes(fk.data(), static_cast<size_t>(pad) * sizeof(float));
                        w.bytes(fv.data(), static_cast<size_t>(pad) * sizeof(float));
                    }
                }
            }
        }
    }

    void load_state(const uint8_t *data, size_t n) {
        if (kv_ring_on && !supports_kv_ring()) {
            throw std::runtime_error("cpu_model: load_state is unsupported while KV ring is enabled");
        }
        flush_batch_lanes();
        maya::exec::StateReader r(data, n);
        const auto hdr = maya::exec::read_state_header(r, maya::exec::kMagicQ4RS, make_state_header(maya::exec::kMagicQ4RS));
        // Finding 02: Bound hdr.position upfront BEFORE any 32-bit position + 1u arithmetic!
        if (hdr.position > static_cast<uint32_t>(std::numeric_limits<int32_t>::max()) - 16u) {
            throw std::runtime_error("state codec: position exceeds supported bounds");
        }
        parsed_fixed pf = parse_fixed_body(r);
        const uint32_t nl = r.u32();
        if (nl != layers.size()) throw std::runtime_error("state codec: KV layer count mismatch");
        struct kv_rec {
            std::vector<float> k_cache, v_cache, ki_cache, mla_latent, mla_krope;
            std::vector<float> glm53_lat_cache, glm53_ik_cache, glm53_ig_cache;
            std::vector<float> hy4_kv_cache, hy4_ivg_cache, hy4_pooled_cache;
        };
        std::vector<kv_rec> kvs(nl);
        for (uint32_t il = 0; il < nl; ++il) {
            read_f32_vec(r, kvs[il].k_cache);
            read_f32_vec(r, kvs[il].v_cache);
            read_f32_vec(r, kvs[il].ki_cache);
            read_f32_vec(r, kvs[il].mla_latent);
            read_f32_vec(r, kvs[il].mla_krope);
            read_f32_vec(r, kvs[il].glm53_lat_cache);
            read_f32_vec(r, kvs[il].glm53_ik_cache);
            read_f32_vec(r, kvs[il].glm53_ig_cache);
            read_f32_vec(r, kvs[il].hy4_kv_cache);
            read_f32_vec(r, kvs[il].hy4_ivg_cache);
            read_f32_vec(r, kvs[il].hy4_pooled_cache);
        }
        const uint32_t ns = r.u32();
        if (ns != ds4_srcs_.size()) throw std::runtime_error("state codec: ds4 KV source count mismatch");
        struct skv_rec {
            std::vector<float> ckv_cache, ik_cache;
        };
        std::vector<skv_rec> skvs(ns);
        for (uint32_t i = 0; i < ns; ++i) {
            read_f32_vec(r, skvs[i].ckv_cache);
            read_f32_vec(r, skvs[i].ik_cache);
        }
        bool has_meta = false;
        bool has_ring_meta = false;
        std::vector<uint64_t> loaded_history;
        std::vector<std::vector<float>> loaded_taps;
        struct ring_layer_rec {
            bool present = false;
            uint32_t fmt = 0;
            uint32_t window = 0;
            uint32_t pad = 0;
            uint32_t n_tok = 0;
            std::vector<uint8_t> avail;
            std::vector<float> k_rows;
            std::vector<float> v_rows;
        };
        std::vector<ring_layer_rec> ring_recs;
        while (!r.eof()) {
            const uint32_t tag = r.u32();
            if (tag == maya::exec::kFullMetaTag && !has_meta) {
                has_meta = true;
                const uint32_t hlen = r.u32();
                if (hlen != hdr.position + 1u) {
                    throw std::runtime_error("state codec: prefix history length mismatch");
                }
                loaded_history.resize(hlen);
                for (uint32_t i = 0; i < hlen; ++i) loaded_history[i] = r.u64();
                const uint32_t ntaps = r.u32();
                if (ntaps != 0u && ntaps != layers.size()) {
                    throw std::runtime_error("state codec: tap layer count mismatch");
                }
                loaded_taps.resize(ntaps);
                for (uint32_t il = 0; il < ntaps; ++il) read_f32_vec(r, loaded_taps[il]);
            } else if (tag == maya::exec::kRingMetaTag && !has_ring_meta) {
                has_ring_meta = true;
                const uint32_t rnl = r.u32();
                if (rnl != layers.size()) {
                    throw std::runtime_error("state codec: ring layer count mismatch");
                }
                ring_recs.resize(rnl);
                for (uint32_t il = 0; il < rnl; ++il) {
                    auto &rr = ring_recs[il];
                    rr.present = (r.u8() != 0u);
                    if (!rr.present) continue;
                    rr.fmt = r.u32();
                    rr.window = r.u32();
                    rr.pad = r.u32();
                    rr.n_tok = r.u32();
                    if (rr.pad == 0u || rr.n_tok != hdr.position) {
                        throw std::runtime_error("state codec: ring layer shape or length mismatch");
                    }
                    rr.avail.resize(rr.n_tok, 0u);
                    rr.k_rows.assign(static_cast<size_t>(rr.n_tok) * rr.pad, 0.0f);
                    rr.v_rows.assign(static_cast<size_t>(rr.n_tok) * rr.pad, 0.0f);
                    const size_t want_b = static_cast<size_t>(rr.pad) * sizeof(float);
                    for (uint32_t t = 0; t < rr.n_tok; ++t) {
                        rr.avail[t] = r.u8();
                        if (rr.avail[t]) {
                            size_t kb = 0, vb = 0;
                            const uint8_t *kp = r.slice(kb);
                            const uint8_t *vp = r.slice(vb);
                            if (kb != want_b || vb != want_b) {
                                throw std::runtime_error("state codec: ring row byte length mismatch");
                            }
                            std::memcpy(rr.k_rows.data() + static_cast<size_t>(t) * rr.pad, kp, want_b);
                            std::memcpy(rr.v_rows.data() + static_cast<size_t>(t) * rr.pad, vp, want_b);
                        }
                    }
                }
            } else {
                throw std::runtime_error("state codec: trailing bytes in state record");
            }
        }
        r.require_eof();

        // Findings 02, 25 & 32: Validate centralized fixed-body recurrent geometry and exact
        // per-layer/per-source KV vector lengths across BOTH generic and native full loads
        // BEFORE retiring windows or replacing the live owner!
        validate_parsed_fixed_body(pf, hdr.position);
        if (has_ring_meta && (!kv_ring_on || !supports_kv_ring())) {
            for (const auto &rr : ring_recs) {
                if (rr.present && rr.n_tok > 0u) {
                    throw std::runtime_error("state codec: cannot load ring-backed state into non-ring or native-vector cpu_model");
                }
            }
        }
        if (!supports_kv_ring()) {
            std::vector<layer_vec_sizes> exp_layers;
            std::vector<ds4_vec_sizes> exp_ds4;
            if (!compute_expected_cpu_kv_sizes(hdr.position, /*ring_mode=*/false, exp_layers, exp_ds4)) {
                throw std::runtime_error("state codec: cannot prove native full load KV layout");
            }
            for (uint32_t il = 0; il < nl; ++il) {
                const auto &kr = kvs[il];
                const auto &ex = exp_layers[il].sz;
                if (kr.k_cache.size() != ex[0] || kr.v_cache.size() != ex[1] ||
                    kr.ki_cache.size() != ex[2] || kr.mla_latent.size() != ex[3] ||
                    kr.mla_krope.size() != ex[4] || kr.glm53_lat_cache.size() != ex[5] ||
                    kr.glm53_ik_cache.size() != ex[6] || kr.glm53_ig_cache.size() != ex[7] ||
                    kr.hy4_kv_cache.size() != ex[8] || kr.hy4_ivg_cache.size() != ex[9] ||
                    kr.hy4_pooled_cache.size() != ex[10]) {
                    throw std::runtime_error("state codec: native full load KV vector length disagrees with layer geometry");
                }
            }
            for (uint32_t si = 0; si < ns; ++si) {
                if (skvs[si].ckv_cache.size() != exp_ds4[si].ckv ||
                    skvs[si].ik_cache.size() != exp_ds4[si].ik) {
                    throw std::runtime_error("state codec: native full load ds4 KV vector length disagrees with source geometry");
                }
            }
        }
        if (supports_kv_ring()) {
            for (uint32_t il = 0; il < nl; ++il) {
                const auto &kr = kvs[il];
                if (!kr.glm53_lat_cache.empty() || !kr.glm53_ik_cache.empty() || !kr.glm53_ig_cache.empty() ||
                    !kr.hy4_kv_cache.empty() || !kr.hy4_ivg_cache.empty() || !kr.hy4_pooled_cache.empty()) {
                    throw std::runtime_error("state codec: unexpected native KV vectors on generic model");
                }
            }
        }
        if (supports_kv_ring() && hdr.position == 0u) {
            for (uint32_t il = 0; il < nl; ++il) {
                const auto &kr = kvs[il];
                if (!kr.k_cache.empty() || !kr.v_cache.empty() || !kr.ki_cache.empty() ||
                    !kr.mla_latent.empty() || !kr.mla_krope.empty()) {
                    throw std::runtime_error("state codec: non-empty KV vectors at position 0");
                }
            }
        }
        std::vector<std::unique_ptr<maya::kv::Store>> new_rings(nl);
        std::vector<uint32_t> new_ring_pads(nl, 0u);
        std::vector<uint32_t> new_ring_windows(nl, 0u);
        std::vector<std::vector<uint8_t>> new_ring_unavail(nl);
        if (supports_kv_ring() && !kv_ring_on && hdr.position > 0u) {
            const size_t pos = static_cast<size_t>(hdr.position);
            for (uint32_t il = 0; il < nl; ++il) {
                const auto spec = describe_generic_layer_kv(il);
                const auto &kr = kvs[il];
                if (spec.kind == generic_attn_kind::gqa || spec.kind == generic_attn_kind::swa) {
                    if (kr.k_cache.size() != pos * spec.vec_k_w || kr.v_cache.size() != pos * spec.vec_v_w ||
                        !kr.ki_cache.empty() || !kr.mla_latent.empty() || !kr.mla_krope.empty()) {
                        throw std::runtime_error("state codec: generic attention KV vector size mismatch");
                    }
                } else if (spec.kind == generic_attn_kind::mla) {
                    if (kr.mla_latent.size() != pos * spec.vec_mla_lat_w ||
                        kr.mla_krope.size() != pos * spec.vec_mla_rope_w ||
                        !kr.k_cache.empty() || !kr.v_cache.empty() || !kr.ki_cache.empty()) {
                        throw std::runtime_error("state codec: generic MLA vector size mismatch");
                    }
                } else if (spec.kind == generic_attn_kind::msa) {
                    if (kr.k_cache.size() != pos * spec.vec_k_w || kr.v_cache.size() != pos * spec.vec_v_w ||
                        kr.ki_cache.size() != pos * spec.vec_ki_w || !kr.mla_latent.empty() || !kr.mla_krope.empty()) {
                        throw std::runtime_error("state codec: generic MSA vector size mismatch");
                    }
                } else {
                    if (!kr.k_cache.empty() || !kr.v_cache.empty() || !kr.ki_cache.empty() ||
                        !kr.mla_latent.empty() || !kr.mla_krope.empty()) {
                        throw std::runtime_error("state codec: unexpected KV vector on non-KV layer");
                    }
                }
            }
        }
        if (kv_ring_on && supports_kv_ring() && hdr.position > 0u) {
            auto make_ring = [&](uint32_t raw_pad) -> std::pair<std::unique_ptr<maya::kv::Store>, uint32_t> {
                const uint32_t aligned = align_kv_values(raw_pad, kv_ring_fmt);
                maya::kv::config cfg{};
                cfg.n_kv_head = 1;
                cfg.head_dim = aligned;
                cfg.format = kv_ring_fmt;
                cfg.ring_cells = kv_ring_cells > 0 ? kv_ring_cells : 16;
                cfg.seed = 0x51a7u;
                cfg.spill_enabled = kv_spill_on;
                cfg.spill_limit_bytes = kv_spill_limit;
                return {std::make_unique<maya::kv::Store>(cfg), aligned};
            };
            auto verify_required_rows = [&](const maya::kv::Store &store, const std::vector<uint8_t> &unavail,
                                            uint32_t win, uint32_t n_tok) {
                const uint32_t req_lo = (win > 0u && n_tok + 1u > win) ? (n_tok + 1u - win) : 0u;
                for (uint32_t j = req_lo; j < n_tok; ++j) {
                    const bool marked_unavail = (j < unavail.size() && unavail[j] != 0u);
                    if (marked_unavail || (!store.is_resident(j) && !store.is_spilled(j))) {
                        throw std::runtime_error(
                            "state codec: ring state missing required rows for destination capacity");
                    }
                }
            };
            const size_t pos = static_cast<size_t>(hdr.position);
            if (has_ring_meta) {
                for (uint32_t il = 0; il < nl; ++il) {
                    const auto spec = describe_generic_layer_kv(il);
                    const auto &rr = ring_recs[il];
                    const auto &kr = kvs[il];
                    if (!spec.uses_ring) {
                        if (rr.present) {
                            throw std::runtime_error("state codec: mislabelled Q4RM ring record on non-ring layer");
                        }
                        if (spec.kind == generic_attn_kind::msa) {
                            if (kr.k_cache.size() != pos * spec.vec_k_w || kr.v_cache.size() != pos * spec.vec_v_w ||
                                kr.ki_cache.size() != pos * spec.vec_ki_w ||
                                !kr.mla_latent.empty() || !kr.mla_krope.empty()) {
                                throw std::runtime_error("state codec: MSA layer vector size mismatch alongside Q4RM");
                            }
                        } else if (!kr.k_cache.empty() || !kr.v_cache.empty() || !kr.ki_cache.empty() ||
                                   !kr.mla_latent.empty() || !kr.mla_krope.empty()) {
                            throw std::runtime_error("state codec: unexpected KV vector on non-KV layer");
                        }
                        continue;
                    }
                    if (!rr.present || rr.n_tok != hdr.position) {
                        throw std::runtime_error("state codec: missing required Q4RM ring record for attention layer");
                    }
                    if (!kr.k_cache.empty() || !kr.v_cache.empty() || !kr.ki_cache.empty() ||
                        !kr.mla_latent.empty() || !kr.mla_krope.empty()) {
                        throw std::runtime_error("state codec: conflicting vector KV data on Q4RM ring layer");
                    }
                    if (rr.fmt != static_cast<uint32_t>(kv_ring_fmt)) {
                        throw std::runtime_error("state codec: ring KV format mismatch");
                    }
                    // Finding 25: Never trust image-declared pad or window; require EXACT match
                    // with destination model geometry and true layer attention window!
                    if (rr.pad != spec.expected_pad) {
                        throw std::runtime_error("state codec: ring KV padded width does not match destination layer width");
                    }
                    if (rr.window != spec.expected_window) {
                        throw std::runtime_error("state codec: ring KV window does not match destination layer attention window");
                    }
                    auto built = make_ring(spec.raw_ring_w);
                    std::vector<uint8_t> unavail(rr.n_tok, 0u);
                    std::vector<float> kpad(built.second, 0.0f), vpad(built.second, 0.0f);
                    for (uint32_t t = 0; t < rr.n_tok; ++t) {
                        std::fill(kpad.begin(), kpad.end(), 0.0f);
                        std::fill(vpad.begin(), vpad.end(), 0.0f);
                        if (rr.avail[t]) {
                            std::memcpy(kpad.data(), rr.k_rows.data() + static_cast<size_t>(t) * rr.pad,
                                        static_cast<size_t>(rr.pad) * sizeof(float));
                            std::memcpy(vpad.data(), rr.v_rows.data() + static_cast<size_t>(t) * rr.pad,
                                        static_cast<size_t>(rr.pad) * sizeof(float));
                        } else {
                            // Finding 25: Never serve unavailable rows as fabricated zeros even if
                            // loaded into a larger destination ring or spill tier.
                            unavail[t] = 1u;
                        }
                        built.first->append(kpad.data(), vpad.data());
                    }
                    verify_required_rows(*built.first, unavail, spec.expected_window, rr.n_tok);
                    new_rings[il] = std::move(built.first);
                    new_ring_pads[il] = built.second;
                    new_ring_windows[il] = spec.expected_window;
                    new_ring_unavail[il] = std::move(unavail);
                }
            } else {
                // Importing a non-ring Q4RS image into a ring-enabled generic recipe model:
                // Finding 43: Apply the lossy vector-to-ring conversion refusal ONLY when at least
                // one executed layer actually requires vector-to-ring conversion (so vector-only
                // KDA+MSA generic models saved with F16/Q8 reload cleanly while genuine lossy
                // cross-format conversions remain strictly refused!).
                bool any_ring_layer_needs_conv = false;
                for (uint32_t il = 0; il < nl; ++il) {
                    if (describe_generic_layer_kv(il).uses_ring) {
                        any_ring_layer_needs_conv = true;
                        break;
                    }
                }
                if (any_ring_layer_needs_conv && kv_ring_fmt != MAYA_KV_F32) {
                    throw std::runtime_error(
                        "state codec: cannot lossily convert non-ring F32 state into non-F32 kv_ring");
                }
                for (uint32_t il = 0; il < nl; ++il) {
                    auto &kr = kvs[il];
                    const auto spec = describe_generic_layer_kv(il);
                    if (spec.kind == generic_attn_kind::msa) {
                        if (kr.k_cache.size() != pos * spec.vec_k_w || kr.v_cache.size() != pos * spec.vec_v_w ||
                            kr.ki_cache.size() != pos * spec.vec_ki_w ||
                            !kr.mla_latent.empty() || !kr.mla_krope.empty()) {
                            throw std::runtime_error("state codec: legacy MSA vector size mismatch");
                        }
                        continue;
                    }
                    if (spec.kind == generic_attn_kind::gqa || spec.kind == generic_attn_kind::swa) {
                        if (!kr.ki_cache.empty() || !kr.mla_latent.empty() || !kr.mla_krope.empty() ||
                            kr.k_cache.size() != pos * spec.vec_k_w || kr.v_cache.size() != pos * spec.vec_v_w) {
                            throw std::runtime_error("state codec: legacy attention KV vector missing or width mismatch");
                        }
                        auto built = make_ring(spec.raw_ring_w);
                        std::vector<float> kpad(built.second, 0.0f), vpad(built.second, 0.0f);
                        for (uint32_t t = 0; t < hdr.position; ++t) {
                            std::fill(kpad.begin(), kpad.end(), 0.0f);
                            std::fill(vpad.begin(), vpad.end(), 0.0f);
                            std::memcpy(kpad.data(), kr.k_cache.data() + static_cast<size_t>(t) * spec.vec_k_w,
                                        static_cast<size_t>(spec.vec_k_w) * sizeof(float));
                            std::memcpy(vpad.data(), kr.v_cache.data() + static_cast<size_t>(t) * spec.vec_v_w,
                                        static_cast<size_t>(spec.vec_v_w) * sizeof(float));
                            built.first->append(kpad.data(), vpad.data());
                        }
                        std::vector<uint8_t> empty_unavail;
                        verify_required_rows(*built.first, empty_unavail, spec.expected_window, hdr.position);
                        new_rings[il] = std::move(built.first);
                        new_ring_pads[il] = built.second;
                        new_ring_windows[il] = spec.expected_window;
                        kr.k_cache.clear();
                        kr.v_cache.clear();
                    } else if (spec.kind == generic_attn_kind::mla) {
                        if (!kr.k_cache.empty() || !kr.v_cache.empty() || !kr.ki_cache.empty() ||
                            kr.mla_latent.size() != pos * spec.vec_mla_lat_w ||
                            kr.mla_krope.size() != pos * spec.vec_mla_rope_w) {
                            throw std::runtime_error("state codec: legacy MLA vector missing or width mismatch");
                        }
                        auto built = make_ring(spec.raw_ring_w);
                        std::vector<float> kpad(built.second, 0.0f), vpad(built.second, 0.0f);
                        for (uint32_t t = 0; t < hdr.position; ++t) {
                            std::fill(kpad.begin(), kpad.end(), 0.0f);
                            std::fill(vpad.begin(), vpad.end(), 0.0f);
                            std::memcpy(kpad.data(), kr.mla_latent.data() + static_cast<size_t>(t) * spec.vec_mla_lat_w,
                                        static_cast<size_t>(spec.vec_mla_lat_w) * sizeof(float));
                            std::memcpy(vpad.data(), kr.mla_krope.data() + static_cast<size_t>(t) * spec.vec_mla_rope_w,
                                        static_cast<size_t>(spec.vec_mla_rope_w) * sizeof(float));
                            built.first->append(kpad.data(), vpad.data());
                        }
                        std::vector<uint8_t> empty_unavail;
                        verify_required_rows(*built.first, empty_unavail, 0u, hdr.position);
                        new_rings[il] = std::move(built.first);
                        new_ring_pads[il] = built.second;
                        new_ring_windows[il] = 0u;
                        kr.mla_latent.clear();
                        kr.mla_krope.clear();
                    } else if (!kr.k_cache.empty() || !kr.v_cache.empty() || !kr.ki_cache.empty() ||
                               !kr.mla_latent.empty() || !kr.mla_krope.empty()) {
                        throw std::runtime_error("state codec: unexpected KV vector on non-KV layer");
                    }
                }
            }
        }

        if (!has_meta) {
            // Finding 02: Mark positive positions of legacy Q4RS images lacking Q4SM as unknown
            // lineage (0) rather than synthesizing deterministic per-instance hashes.
            loaded_history.assign(static_cast<size_t>(hdr.position) + 1u, maya::exec::kPrefixHistoryUnknown);
            loaded_history[0] = maya::exec::kPrefixHistoryInit;
        }

        // Finding 02: Retire EVERY pending verification window and clear seal key & mixed flag.
        retire_verify_window();
        position = hdr.position;
        steps = hdr.steps;
        apply_fixed(std::move(pf));
        for (size_t il = 0; il < layers.size(); ++il) {
            layers[il].k_cache = std::move(kvs[il].k_cache);
            layers[il].v_cache = std::move(kvs[il].v_cache);
            layers[il].ki_cache = std::move(kvs[il].ki_cache);
            layers[il].mla_latent = std::move(kvs[il].mla_latent);
            layers[il].mla_krope = std::move(kvs[il].mla_krope);
            layers[il].glm53_lat_cache = std::move(kvs[il].glm53_lat_cache);
            layers[il].glm53_ik_cache = std::move(kvs[il].glm53_ik_cache);
            layers[il].glm53_ig_cache = std::move(kvs[il].glm53_ig_cache);
            layers[il].hy4_kv_cache = std::move(kvs[il].hy4_kv_cache);
            layers[il].hy4_ivg_cache = std::move(kvs[il].hy4_ivg_cache);
            layers[il].hy4_pooled_cache = std::move(kvs[il].hy4_pooled_cache);
            // Finding 25: Atomically replace/clear optional CPU KV ring alongside vectors.
            layers[il].kv_store = std::move(new_rings[il]);
            layers[il].kv_store_pad = new_ring_pads[il];
            layers[il].kv_store_window = new_ring_windows[il];
            layers[il].kv_store_unavail = std::move(new_ring_unavail[il]);
            // Finding 20: Replace or cleanly clear last_tap on unrelated load.
            if (loaded_taps.size() == layers.size()) {
                layers[il].last_tap = std::move(loaded_taps[il]);
            } else {
                layers[il].last_tap.clear();
            }
        }
        for (size_t i = 0; i < ds4_srcs_.size(); ++i) {
            ds4_srcs_[i].ckv_cache = std::move(skvs[i].ckv_cache);
            ds4_srcs_[i].ik_cache = std::move(skvs[i].ik_cache);
        }
        unpin_vectors(active_pinned_blocks_, active_pinned_checkpoint_);
        active_slot_tokens_.clear();
        active_shared_prefix_tokens_ = 0u;
        active_chain_hashes_.clear();
        active_kv_chain_hashes_.clear();
        active_prefix_seal_key_.clear();
        active_prefix_mixed_private_ = false;
        history_hashes_ = std::move(loaded_history);
        ++active_prefix_version_;
        active_slot_poisoned_ = false;
        maya::exec::clear_local_unusable_owner_token(unusable_owner_token_, static_cast<int32_t>(active_slot_));
    }

    uint64_t state_per_seq_bytes() const {
        uint64_t b = 128ull;
        for (const layer_state &st : layers) {
            b += (st.kda_state.size() + st.gdn_hist.size() + st.gdn_state.size() + st.k_hist.size() + st.v_hist.size() +
                  st.ap_hist.size() + st.fp_hist.size() + st.nc_q_ring.size() + st.nc_k_ring.size() +
                  st.nc_v_ring.size() + st.nc_gdp_state.size() + st.glm53_q_ring.size() + st.glm53_k_ring.size() +
                  st.glm53_v_ring.size() + st.glm53_kda_s.size() + st.ds4_win_ring.size()) *
                 sizeof(float);
        }
        return b;
    }

    uint64_t kv_per_input_bytes() const {
        return static_cast<uint64_t>(n_layer) * static_cast<uint64_t>(std::max(1u, KVH)) *
               static_cast<uint64_t>(std::max(1u, HD)) * 2ull * sizeof(float);
    }

    const std::vector<float> & dec(const gguf_tensor * t) {
        if (!t || !t->data) throw std::runtime_error("CPU reference: null tensor");
        {
            std::lock_guard<std::mutex> lk(decoded_cache_->mu);
            auto it = decoded_cache_->map.find(t);
            if (it != decoded_cache_->map.end()) return it->second;
        }
        const int64_t n = t->nelements();
        if (n <= 0 || static_cast<uint64_t>(n) > std::numeric_limits<size_t>::max() / 4)
            throw std::runtime_error("CPU reference: invalid tensor element count for " + t->name);
        std::vector<float> out(static_cast<size_t>(n));
        const uint8_t * p = static_cast<const uint8_t *>(t->data);
        if (t->type == q4::T_F32) {
            if (t->nbytes < static_cast<uint64_t>(n) * 4) throw std::runtime_error("tensor " + t->name + " truncated");
            for (int64_t i = 0; i < n; ++i) out[static_cast<size_t>(i)] = read_f32_le(p + static_cast<size_t>(i) * 4);
        } else if (t->type == q4::T_F16) {
            if (t->nbytes < static_cast<uint64_t>(n) * 2) throw std::runtime_error("tensor " + t->name + " truncated");
            for (int64_t i = 0; i < n; ++i) {
                const uint8_t * q = p + static_cast<size_t>(i) * 2;
                out[static_cast<size_t>(i)] = half_to_float(static_cast<uint16_t>(q[0] | (q[1] << 8)));
            }
        } else if (t->type == q4::T_BF16) {
            if (t->nbytes < static_cast<uint64_t>(n) * 2) throw std::runtime_error("tensor " + t->name + " truncated");
            for (int64_t i = 0; i < n; ++i) {
                const uint8_t * q = p + static_cast<size_t>(i) * 2;
                out[static_cast<size_t>(i)] = bf16_to_float(static_cast<uint16_t>(q[0] | (q[1] << 8)));
            }
        } else if (q4::quant_can_dequantize(t->type)) {
            const q4::type_info * ti = q4::get_type_info(t->type);
            const int64_t row_w = t->ne[0];
            if (!ti || ti->block <= 0 || ti->bytes <= 0 || row_w <= 0 || (row_w % ti->block) != 0 || (n % row_w) != 0)
                throw std::runtime_error("CPU reference: invalid quantized geometry for " + t->name);
            const int64_t nrows = n / row_w;
            const uint64_t row_bytes = static_cast<uint64_t>(row_w / ti->block) * static_cast<uint64_t>(ti->bytes);
            if (row_bytes == 0 || static_cast<uint64_t>(nrows) > t->nbytes / row_bytes)
                throw std::runtime_error("tensor " + t->name + " truncated");
            for (int64_t r = 0; r < nrows; ++r) {
                q4::dequantize_row(t->type, p + static_cast<size_t>(r) * static_cast<size_t>(row_bytes),
                                   out.data() + static_cast<size_t>(r) * static_cast<size_t>(row_w), row_w);
            }
        } else {
            throw std::runtime_error("CPU reference: tensor " + t->name + " has unsupported type " +
                                     q4::type_name(t->type));
        }
        std::lock_guard<std::mutex> lk(decoded_cache_->mu);
        return decoded_cache_->map.emplace(t, std::move(out)).first->second;
    }

    const gguf_tensor * role(uint32_t layer, uint32_t r) const { return binder.find(layer, r); }

    const gguf_tensor * need(const gguf_tensor * t, const char * what) const {
        if (!t) throw std::runtime_error(std::string("CPU reference: missing tensor ") + what);
        return t;
    }

    // y[o] = alpha * sum_i W[expert][row0 + o][i] * x[i]; a tensor has ne0 = input width and ne1 = output rows.
    void mvec_rows(const gguf_tensor * t, size_t expert, int64_t row0, int64_t nrows, const float * x, float * y,
                   double alpha = 1.0) {
        const int64_t in = t->ne[0];
        const int64_t out_rows = t->ne[1];
        const int64_t experts = t->ne[2] > 0 ? t->ne[2] : 1;
        if (in <= 0 || out_rows <= 0 || row0 < 0 || nrows < 0 || row0 > out_rows - nrows ||
            static_cast<uint64_t>(expert) >= static_cast<uint64_t>(experts))
            throw std::runtime_error("CPU reference: tensor " + t->name + " shape out of range");
        const std::vector<float> & w = dec(t);
        const size_t base = (static_cast<size_t>(expert) * static_cast<size_t>(out_rows) +
                             static_cast<size_t>(row0)) * static_cast<size_t>(in);
        const size_t need_elems = static_cast<size_t>(nrows) * static_cast<size_t>(in);
        if (base > w.size() || need_elems > w.size() - base)
            throw std::runtime_error("CPU reference: tensor " + t->name + " buffer out of range");
        for (int64_t o = 0; o < nrows; ++o) {
            const float * row = w.data() + base + static_cast<size_t>(o) * static_cast<size_t>(in);
            double acc = 0.0;
            for (int64_t i = 0; i < in; ++i) acc += static_cast<double>(row[i]) * static_cast<double>(x[i]);
            y[o] = static_cast<float>(alpha * acc);
        }
    }

    void mvec(const gguf_tensor * t, const float * x, float * y, double alpha = 1.0) {
        mvec_rows(t, 0, 0, t->ne[1], x, y, alpha);
    }

    // Applies a matrix to each row of x (stride in_stride) and returns rows * out rows.
    std::vector<float> project(const gguf_tensor * t, const float * x, uint32_t rows, int64_t in_stride = -1) {
        if (in_stride < 0) in_stride = t->ne[0];
        std::vector<float> y(static_cast<size_t>(rows) * static_cast<size_t>(t->ne[1]));
        for (uint32_t r = 0; r < rows; ++r)
            mvec(t, x + static_cast<size_t>(r) * static_cast<size_t>(in_stride),
                 y.data() + static_cast<size_t>(r) * static_cast<size_t>(t->ne[1]));
        return y;
    }

    static void rms_row(const float * x, float * y, int64_t n, const float * w, double eps, bool gemma = false) {
        double sq = 0.0;
        for (int64_t i = 0; i < n; ++i) sq += static_cast<double>(x[i]) * static_cast<double>(x[i]);
        const double inv = 1.0 / std::sqrt(sq / static_cast<double>(n) + eps);
        for (int64_t i = 0; i < n; ++i) {
            double v = static_cast<double>(x[i]) * inv;
            if (w) v *= gemma ? (1.0 + static_cast<double>(w[i])) : static_cast<double>(w[i]);
            y[i] = static_cast<float>(v);
        }
    }

    void norm_rows(std::vector<float> & buf, uint32_t rows, int64_t stride_off, int64_t n, const float * w,
                   double eps) {
        std::vector<float> tmp(static_cast<size_t>(n));
        for (uint32_t r = 0; r < rows; ++r) {
            float * row = buf.data() + static_cast<size_t>(r) * static_cast<size_t>(stride_off);
            rms_row(row, tmp.data(), n, w, eps);
            std::memcpy(row, tmp.data(), static_cast<size_t>(n) * sizeof(float));
        }
    }

    // Adds a delta [T, E] to the residual; with hyper-connection streams it lands on stream 0 and the
    // hidden mean follows.
    void add_delta(const float * delta, bool apply_ablate = true) {
        std::vector<float> scratch;
        const float * src = delta;
        if (apply_ablate && ablate_active_) {
            if (q4::ablate_capture_on()) {
                q4::ablate_capture_record(T, delta + static_cast<size_t>(T - 1u) * E, E);
            } else if (steer_.n_embd == static_cast<int32_t>(E)) {
                scratch.assign(delta, delta + static_cast<size_t>(T) * E);
                q4::steer_rows(steer_, static_cast<int64_t>(fail_layer), scratch.data(), T, E);
                src = scratch.data();
            }
        }
        if (!streams_.empty() && HC > 1) {
            for (uint32_t t = 0; t < T; ++t) {
                float * dst = streams_.data() + (static_cast<size_t>(t) * HC) * E;
                for (uint32_t e = 0; e < E; ++e) dst[e] += src[static_cast<size_t>(t) * E + e];
            }
            recompute_mean();
        } else {
            for (size_t i = 0; i < res_.size(); ++i) res_[i] += src[i];
        }
    }

    void recompute_mean() {
        for (uint32_t t = 0; t < T; ++t) {
            for (uint32_t e = 0; e < E; ++e) {
                double sum = 0.0;
                for (uint32_t s = 0; s < HC; ++s)
                    sum += streams_[(static_cast<size_t>(t) * HC + s) * E + e];
                res_[static_cast<size_t>(t) * E + e] = static_cast<float>(sum / HC);
            }
        }
    }

    void init_step_buffers() {
        res_.assign(static_cast<size_t>(T) * E, 0.0f);
        normed_.assign(static_cast<size_t>(T) * E, 0.0f);
        mixer_in_.assign(static_cast<size_t>(T) * E, 0.0f);
        mixer_out_.assign(static_cast<size_t>(T) * E, 0.0f);
        ffn_out_.assign(static_cast<size_t>(T) * E, 0.0f);
        epi_act_.assign(static_cast<size_t>(T) * NFF, 0.0f);
        if (HC > 1) streams_.assign(static_cast<size_t>(T) * HC * E, 0.0f);
        else streams_.clear();
        step_hc = false;
    }

    void append_cache(std::vector<float> & cache, const float * rows, size_t row_floats, uint32_t count) {
        cache.insert(cache.end(), rows, rows + row_floats * count);
    }

    static uint64_t checked_kv_row_values(uint32_t n_kv_head, uint32_t head_dim) {
        return checked_kv_row_values_cpu(n_kv_head, head_dim);
    }

    static uint32_t align_kv_values(uint64_t raw_vals, maya_kv_format fmt) {
        return align_kv_values_cpu(raw_vals, fmt);
    }

    static uint64_t kv_ring_max_retained_for_width(uint32_t aligned, uint64_t ring_cells, bool spill_on,
                                                   uint64_t spill_limit, maya_kv_format fmt) {
        if (ring_cells == 0u) {
            throw std::runtime_error("cpu_model: KV ring requires at least one cell");
        }
        const uint64_t vbytes = maya_kv_row_bytes(fmt, aligned);
        if (vbytes == 0u) {
            throw std::runtime_error("cpu_model: invalid KV ring row width for format");
        }
        if (vbytes > std::numeric_limits<uint64_t>::max() / 2u ||
            ring_cells > std::numeric_limits<uint64_t>::max() / vbytes) {
            throw std::runtime_error("cpu_model: KV ring capacity byte size overflow");
        }
        if (!spill_on) return ring_cells;
        if (spill_limit == 0u) return std::numeric_limits<uint64_t>::max();
        const uint64_t tbytes = vbytes * 2u;
        const uint64_t spill_rows = spill_limit / tbytes;
        return (spill_rows > std::numeric_limits<uint64_t>::max() - ring_cells)
                   ? std::numeric_limits<uint64_t>::max()
                   : (ring_cells + spill_rows);
    }

    void validate_kv_ring_geometry(uint64_t ring_cells, bool spill_on, uint64_t spill_limit,
                                   maya_kv_format fmt) const {
        if (ring_cells == 0u) {
            throw std::runtime_error("cpu_model: KV ring requires at least one cell");
        }
        auto check_width = [&](uint32_t nh, uint32_t hd) {
            const uint64_t raw = checked_kv_row_values(nh, hd);
            const uint32_t aligned = align_kv_values(raw, fmt);
            (void) kv_ring_max_retained_for_width(aligned, ring_cells, spill_on, spill_limit, fmt);
        };
        if (ik2_real_) {
            check_width(ik2_cfg_.n_kv_head, ik2_cfg_.head_dim);
        } else if (nc_real_) {
            const uint32_t run_layers = (max_layers_ > 0 && max_layers_ < n_layer) ? max_layers_ : n_layer;
            bool any_dsa = false;
            for (uint32_t il = 0; il < run_layers; ++il) {
                if (nc_cfg_.kind(il) == '*') {
                    any_dsa = true;
                    break;
                }
            }
            if (any_dsa) check_width(nc_cfg_.n_kv_head, nc_cfg_.head_dim);
            else (void) align_kv_values(16u, fmt);
        } else if (glm53_real_) {
            const uint32_t trunk = glm53_cfg_.trunk_layers;
            const uint32_t run_layers = (max_layers_ > 0 && max_layers_ < trunk) ? max_layers_ : trunk;
            bool any_mla = false;
            for (uint32_t il = 0; il < run_layers; ++il) {
                if (!glm53_cfg_.layer_is_kda(il)) {
                    any_mla = true;
                    break;
                }
            }
            if (any_mla) check_width(1u, glm53_cfg_.kv_lora_rank);
            else (void) align_kv_values(16u, fmt);
        } else if (ds4_real_) {
            check_width(1u, ds4_cfg_.kv_lora_rank);
        } else if (hy4_real_) {
            const uint64_t kr = static_cast<uint64_t>(hy4_cfg_.kv_lora) + static_cast<uint64_t>(hy4_cfg_.rope_dim);
            if (kr == 0u || kr > std::numeric_limits<uint32_t>::max()) {
                throw std::runtime_error("cpu_model: HY4 KV row width out of range");
            }
            check_width(1u, static_cast<uint32_t>(kr));
        } else {
            const uint32_t aligned = align_kv_values(16u, fmt);
            (void) kv_ring_max_retained_for_width(aligned, ring_cells, spill_on, spill_limit, fmt);
        }
    }

    void validate_kv_ring_plan(uint32_t count) const {
        if (!kv_ring_on) return;
        validate_kv_ring_geometry(kv_ring_cells, kv_spill_on, kv_spill_limit, kv_ring_fmt);
        const uint64_t end_pos = static_cast<uint64_t>(position) + static_cast<uint64_t>(count);
        auto check_existing_store = [&](const layer_state & st, uint64_t raw_vals) {
            if (!st.kv_store) return;
            if (static_cast<uint64_t>(st.kv_store_pad) < raw_vals || st.kv_store->values() < raw_vals ||
                static_cast<uint64_t>(st.kv_store_pad) != st.kv_store->values()) {
                throw std::runtime_error("cpu_model: existing KV ring store width is smaller than raw row width");
            }
            if (st.kv_store->tokens() != position) {
                throw std::runtime_error("cpu_model: KV ring store token count disagrees with sequence position");
            }
        };
        if (ik2_real_) {
            const uint64_t raw = checked_kv_row_values(ik2_cfg_.n_kv_head, ik2_cfg_.head_dim);
            const uint32_t aligned = align_kv_values(raw, kv_ring_fmt);
            const uint64_t max_ret =
                kv_ring_max_retained_for_width(aligned, kv_ring_cells, kv_spill_on, kv_spill_limit, kv_ring_fmt);
            auto check_visit = [&](uint32_t visit, uint32_t phys) {
                if (visit < layers.size()) check_existing_store(layers[visit], raw);
                const bool sliding = ik2_cfg_.is_swa_phys(phys);
                const uint32_t win = sliding ? ik2_cfg_.sliding_window : 0u;
                const uint64_t need = (win > 0u) ? std::min<uint64_t>(end_pos, win) : end_pos;
                if (need > max_ret) {
                    throw std::runtime_error(
                        "cpu_model(ik2): KV ring capacity plus spill budget cannot retain required history");
                }
            };
            uint32_t visit = 0;
            const bool has_loop = (ik2_cfg_.num_loops > 1 && ik2_cfg_.loop_core_end > ik2_cfg_.loop_core_start &&
                                   ik2_cfg_.loop_core_end <= ik2_cfg_.n_physical_layer);
            const uint32_t pre_end = has_loop ? ik2_cfg_.loop_core_start : ik2_cfg_.n_physical_layer;
            for (uint32_t L = 0; L < pre_end; ++L) check_visit(visit++, L);
            if (has_loop) {
                for (uint32_t pass = 0; pass < ik2_cfg_.num_loops; ++pass) {
                    for (uint32_t L = ik2_cfg_.loop_core_start; L < ik2_cfg_.loop_core_end; ++L) {
                        check_visit(visit++, L);
                    }
                }
                for (uint32_t L = ik2_cfg_.loop_core_end; L < ik2_cfg_.n_physical_layer; ++L) check_visit(visit++, L);
            }
        } else if (nc_real_) {
            const uint32_t run_layers = (max_layers_ > 0 && max_layers_ < n_layer) ? max_layers_ : n_layer;
            for (uint32_t il = 0; il < run_layers; ++il) {
                if (nc_cfg_.kind(il) != '*') continue;
                const uint64_t raw = checked_kv_row_values(nc_cfg_.n_kv_head, nc_cfg_.head_dim);
                const uint32_t aligned = align_kv_values(raw, kv_ring_fmt);
                const uint64_t max_ret =
                    kv_ring_max_retained_for_width(aligned, kv_ring_cells, kv_spill_on, kv_spill_limit, kv_ring_fmt);
                check_existing_store(layers[il], raw);
                if (end_pos > max_ret) {
                    throw std::runtime_error(
                        "cpu_model(nc): KV ring capacity plus spill budget cannot retain indexed DSA history");
                }
            }
        } else if (glm53_real_) {
            const uint32_t trunk = glm53_cfg_.trunk_layers;
            const uint32_t run_layers = (max_layers_ > 0 && max_layers_ < trunk) ? max_layers_ : trunk;
            for (uint32_t il = 0; il < run_layers; ++il) {
                if (glm53_cfg_.layer_is_kda(il)) continue;
                const uint64_t raw = checked_kv_row_values(1u, glm53_cfg_.kv_lora_rank);
                const uint32_t aligned = align_kv_values(raw, kv_ring_fmt);
                const uint64_t max_ret =
                    kv_ring_max_retained_for_width(aligned, kv_ring_cells, kv_spill_on, kv_spill_limit, kv_ring_fmt);
                check_existing_store(layers[il], raw);
                if (end_pos > max_ret) {
                    throw std::runtime_error(
                        "cpu_model(glm53): KV ring capacity plus spill budget cannot retain indexed MLA history");
                }
            }
        } else if (ds4_real_) {
            const uint32_t run_layers = (max_layers_ > 0 && max_layers_ < n_layer) ? max_layers_ : n_layer;
            const uint64_t raw = checked_kv_row_values(1u, ds4_cfg_.kv_lora_rank);
            const uint32_t aligned = align_kv_values(raw, kv_ring_fmt);
            const uint64_t max_ret =
                kv_ring_max_retained_for_width(aligned, kv_ring_cells, kv_spill_on, kv_spill_limit, kv_ring_fmt);
            const uint32_t win = ds4_cfg_.sliding_window;
            const uint64_t need = (win > 0u) ? std::min<uint64_t>(end_pos, win) : end_pos;
            for (uint32_t il = 0; il < run_layers; ++il) {
                check_existing_store(layers[il], raw);
                if (need > max_ret) {
                    throw std::runtime_error(
                        "cpu_model(ds4): KV ring capacity plus spill budget cannot retain sliding window");
                }
            }
        } else if (hy4_real_) {
            const uint32_t n_run = (max_layers_ > 0 && max_layers_ < hy4_cfg_.n_trunk) ? max_layers_ : hy4_cfg_.n_trunk;
            const uint64_t raw =
                static_cast<uint64_t>(hy4_cfg_.kv_lora) + static_cast<uint64_t>(hy4_cfg_.rope_dim);
            const uint32_t aligned = align_kv_values(raw, kv_ring_fmt);
            const uint64_t max_ret =
                kv_ring_max_retained_for_width(aligned, kv_ring_cells, kv_spill_on, kv_spill_limit, kv_ring_fmt);
            for (uint32_t il = 0; il < n_run; ++il) {
                const int32_t kv_src_il = (il < hy4_cfg_.layer_kv_src.size()) ? hy4_cfg_.layer_kv_src[il] : -1;
                const bool is_yoco_consumer = (kv_src_il >= 0 && static_cast<uint32_t>(kv_src_il) != il);
                if (!is_yoco_consumer) check_existing_store(layers[il], raw);
                const bool has_ix = (il < hy4_cfg_.has_indexer.size() && hy4_cfg_.has_indexer[il] != 0);
                const uint64_t need =
                    (has_ix || hy4_cfg_.n_swa == 0u) ? end_pos : std::min<uint64_t>(end_pos, hy4_cfg_.n_swa);
                if (need > max_ret) {
                    throw std::runtime_error(
                        "cpu_model(hy4): KV ring capacity plus spill budget cannot retain required history");
                }
            }
        }
    }

    void enable_kv_ring(uint64_t ring_cells, bool spill_enabled, uint64_t spill_limit_bytes,
                        maya_kv_format format) {
        flush_batch_lanes();
        if (kv_ring_dirty_) {
            throw std::runtime_error("cpu_model: KV ring state requires reset() after previous failure");
        }
        if (prefix_sharing_) {
            throw std::runtime_error("cpu_model: cannot enable KV ring while prefix_sharing is active");
        }
        if (position > 0u || steps > 0u || active_slot_ != 0u || active_slot_count() > 0u) {
            throw std::runtime_error("cpu_model: enable_kv_ring must be called before forward() or after reset()");
        }
        for (const auto & sc : slots_) {
            if (sc.initialized && (sc.position > 0u || sc.steps > 0u)) {
                throw std::runtime_error("cpu_model: enable_kv_ring requires all slots to be empty");
            }
        }
        validate_kv_ring_geometry(ring_cells, spill_enabled, spill_limit_bytes, format);
        kv_ring_on = true;
        kv_ring_cells = ring_cells;
        kv_spill_on = spill_enabled;
        kv_spill_limit = spill_limit_bytes;
        kv_ring_fmt = format;
        for (auto & st : layers) {
            st.kv_store.reset();
            st.kv_store_pad = 0;
            st.kv_store_window = 0;
            st.kv_store_unavail.clear();
        }
        for (auto & sc : slots_) {
            for (auto & st : sc.layers) {
                st.kv_store.reset();
                st.kv_store_pad = 0;
                st.kv_store_window = 0;
                st.kv_store_unavail.clear();
            }
        }
        for (auto & lane : batch_lanes_) {
            if (!lane) continue;
            lane->kv_ring_on = true;
            lane->kv_ring_cells = ring_cells;
            lane->kv_spill_on = spill_enabled;
            lane->kv_spill_limit = spill_limit_bytes;
            lane->kv_ring_fmt = format;
            for (auto & st : lane->layers) {
                st.kv_store.reset();
                st.kv_store_pad = 0;
                st.kv_store_window = 0;
                st.kv_store_unavail.clear();
            }
        }
    }

    maya::kv::Store & ensure_kv_store(layer_state & st, uint32_t n_kv_head, uint32_t head_dim) {
        const uint64_t raw_vals = checked_kv_row_values(n_kv_head, head_dim);
        const uint32_t aligned = align_kv_values(raw_vals, kv_ring_fmt);
        if (!st.kv_store) {
            maya::kv::config cfg{};
            cfg.n_kv_head = 1;
            cfg.head_dim = aligned;
            cfg.format = kv_ring_fmt;
            cfg.ring_cells = kv_ring_cells > 0 ? kv_ring_cells : 16;
            cfg.seed = 0x51a7u;
            cfg.spill_enabled = kv_spill_on;
            cfg.spill_limit_bytes = kv_spill_limit;
            st.kv_store = std::make_unique<maya::kv::Store>(cfg);
            st.kv_store_pad = aligned;
        } else if (static_cast<uint64_t>(st.kv_store_pad) < raw_vals || st.kv_store->values() < raw_vals ||
                   static_cast<uint64_t>(st.kv_store_pad) != st.kv_store->values() || st.kv_store_pad != aligned) {
            // Finding 25 defense-in-depth: never write wider attention rows into a narrower store.
            throw std::runtime_error("cpu_model: kv_store padded width mismatch for attention layer");
        }
        return *st.kv_store;
    }

    void record_tap(uint32_t il) {
        if (il >= layers.size() || T == 0) return;
        const float * row = res_.data() + static_cast<size_t>(T - 1) * E;
        layers[il].last_tap.assign(row, row + E);
    }

    void compute_ffn_input(uint32_t il, std::vector<float> & dst) {
        const gguf_tensor * fn = role(il, recipe::role_ffn_norm);
        dst.assign(res_.begin(), res_.end());
        if (fn) {
            if (fn->nelements() != static_cast<int64_t>(E))
                throw std::runtime_error("CPU reference: ffn_norm shape mismatch");
            norm_rows(dst, T, E, E, dec(fn).data(), 1e-6);
        }
    }

    const float * mix_in() const { return qwen4 ? res_.data() : mixer_in_.data(); }

    // ---- recipe mixers -------------------------------------------------
    void gqa_layer(uint32_t il);
    void mla_layer(uint32_t il, const maya_mla_desc * d);
    void msa_layer(uint32_t il, const maya_msa_desc * d);
    void swa_layer(uint32_t il, const maya_swa_desc * d);
    void kda_layer(uint32_t il, const maya_kda_desc * d);
    void epilogue_layer(uint32_t il, const maya_epilogue_desc * d);
    void recipe_ple(uint32_t il);
    void recipe_moe(uint32_t il);
    // ---- qwen4 blocks ---------------------------------------------------
    void hc_mix_block(uint32_t il, bool ffn);
    void qwen4_gdn(uint32_t il);
    void qwen4_attention(uint32_t il);
    void qwen4_moe(uint32_t il);
    void qwen4_ple(uint32_t il);

    int block(maya_step * s, const maya_block_desc * b);
    int mm_multi(maya_step * s, const maya_mm_multi * g);
    int norm_rope(maya_step * s, const maya_block_desc * b, const maya_norm_rope_desc * d);
    int epilogue(maya_step * s, const maya_block_desc * b, const maya_epilogue_desc * d);
    int kda(maya_step * s, const maya_block_desc * b, const maya_kda_desc * d);
    int mla(maya_step * s, const maya_block_desc * b, const maya_mla_desc * d);
    int msa(maya_step * s, const maya_block_desc * b, const maya_msa_desc * d);
    int swa(maya_step * s, const maya_block_desc * b, const maya_swa_desc * d);
    int hc_stream(maya_step * s, const maya_block_desc * b, const maya_hc_stream_desc * d);
    int kv_step(maya_step * s, const maya_block_desc * b, const maya_kv_step_desc * d);

    static impl * from(maya_step * s) {
        if (!s || !s->context || s->struct_size < sizeof(*s)) return nullptr;
        return static_cast<impl *>(s->context);
    }
    static bool layer_ok(const maya_step * s, const maya_block_desc * b, uint32_t kind) {
        return s && b && b->kind == kind && b->layer >= s->first && b->layer < s->end;
    }

    static int cb_block(maya_step * s, const maya_block_desc * b) {
        impl * x = from(s);
        return x ? x->block(s, b) : -1;
    }
    static int cb_mm_multi(maya_step * s, const maya_mm_multi * g) {
        impl * x = from(s);
        return x ? x->mm_multi(s, g) : -1;
    }
    static int cb_norm_rope(maya_step * s, const maya_block_desc * b, const maya_norm_rope_desc * d) {
        impl * x = from(s);
        return x ? x->norm_rope(s, b, d) : -1;
    }
    static int cb_epilogue(maya_step * s, const maya_block_desc * b, const maya_epilogue_desc * d) {
        impl * x = from(s);
        return x ? x->epilogue(s, b, d) : -1;
    }
    static int cb_kda(maya_step * s, const maya_block_desc * b, const maya_kda_desc * d) {
        impl * x = from(s);
        if (!x) return -1;
        x->generic_step_mutated_ = true;
        return x->kda(s, b, d);
    }
    static int cb_mla(maya_step * s, const maya_block_desc * b, const maya_mla_desc * d) {
        impl * x = from(s);
        if (!x) return -1;
        x->generic_step_mutated_ = true;
        return x->mla(s, b, d);
    }
    static int cb_msa(maya_step * s, const maya_block_desc * b, const maya_msa_desc * d) {
        impl * x = from(s);
        if (!x) return -1;
        x->generic_step_mutated_ = true;
        return x->msa(s, b, d);
    }
    static int cb_swa(maya_step * s, const maya_block_desc * b, const maya_swa_desc * d) {
        impl * x = from(s);
        if (!x) return -1;
        x->generic_step_mutated_ = true;
        return x->swa(s, b, d);
    }
    static int cb_hc_stream(maya_step * s, const maya_block_desc * b, const maya_hc_stream_desc * d) {
        impl * x = from(s);
        return x ? x->hc_stream(s, b, d) : -1;
    }
    static int cb_kv_step(maya_step * s, const maya_block_desc * b, const maya_kv_step_desc * d) {
        impl * x = from(s);
        if (!x) return -1;
        x->generic_step_mutated_ = true;
        return x->kv_step(s, b, d);
    }
};

// ---- recipe mixer blocks ----------------------------------------------------

void cpu_model::impl::gqa_layer(uint32_t il) {
    const float * x = mixer_in_.data();
    const gguf_tensor * wq = need(role(il, recipe::role_gqa_q), "gqa_q");
    const gguf_tensor * wk = need(role(il, recipe::role_gqa_k), "gqa_k");
    const gguf_tensor * wv = need(role(il, recipe::role_gqa_v), "gqa_v");
    const gguf_tensor * wo = need(role(il, recipe::role_gqa_o), "gqa_o");
    const gguf_tensor * qn = role(il, recipe::role_gqa_q_norm);
    const gguf_tensor * kn = role(il, recipe::role_gqa_k_norm);
    if (wq->ne[0] != E || wk->ne[0] != E || wv->ne[0] != E || wo->ne[0] != E || wq->ne[1] != E ||
        wk->ne[1] != E || wv->ne[1] != E || wo->ne[1] != E || E != H * HD)
        throw std::runtime_error("CPU reference: gqa tensor shape mismatch");
    std::vector<float> q = project(wq, x, T);
    std::vector<float> k = project(wk, x, T);
    std::vector<float> v = project(wv, x, T);
    const float * qw = qn ? dec(qn).data() : nullptr;
    const float * kw = kn ? dec(kn).data() : nullptr;
    if (qw && qn->nelements() != HD) throw std::runtime_error("gqa_q_norm shape");
    if (kw && kn->nelements() != HD) throw std::runtime_error("gqa_k_norm shape");
    std::vector<float> tmp(HD);
    for (uint32_t t = 0; t < T; ++t) {
        for (uint32_t h = 0; h < H; ++h) {
            const size_t off = static_cast<size_t>(t) * E + static_cast<size_t>(h) * HD;
            if (qw) {
                rms_row(q.data() + off, tmp.data(), HD, qw, 1e-6);
                std::memcpy(q.data() + off, tmp.data(), static_cast<size_t>(HD) * sizeof(float));
            }
            if (kw) {
                rms_row(k.data() + off, tmp.data(), HD, kw, 1e-6);
                std::memcpy(k.data() + off, tmp.data(), static_cast<size_t>(HD) * sizeof(float));
            }
        }
    }
    layer_state & st = layers[il];
    if (kv_ring_on) {
        maya::kv::Store & store = ensure_kv_store(st, H, HD);
        const uint64_t max_ret =
            kv_ring_max_retained_for_width(st.kv_store_pad, kv_ring_cells, kv_spill_on, kv_spill_limit, kv_ring_fmt);
        if (static_cast<uint64_t>(position) + T > max_ret) {
            throw std::runtime_error("cpu_model(gqa): KV ring capacity plus spill budget cannot retain history");
        }
        st.kv_store_window = 0u;
        std::vector<float> kpad(st.kv_store_pad, 0.0f), vpad(st.kv_store_pad, 0.0f);
        for (uint32_t t = 0; t < T; ++t) {
            std::memcpy(kpad.data(), k.data() + static_cast<size_t>(t) * E, static_cast<size_t>(E) * sizeof(float));
            std::memcpy(vpad.data(), v.data() + static_cast<size_t>(t) * E, static_cast<size_t>(E) * sizeof(float));
            store.append(kpad.data(), vpad.data());
        }
        if (!st.kv_store_unavail.empty()) st.kv_store_unavail.resize(static_cast<size_t>(store.tokens()), 0u);
        if (store.tokens() != static_cast<uint64_t>(position) + T) throw std::runtime_error("gqa ring cache length");
        std::vector<float> ctx(static_cast<size_t>(T) * E, 0.0f);
        const double scale = 1.0 / std::sqrt(static_cast<double>(HD));
        std::vector<double> scores;
        std::vector<float> fk(st.kv_store_pad), fv(st.kv_store_pad);
        for (uint32_t t = 0; t < T; ++t) {
            const uint32_t p = position + t;
            std::vector<std::vector<float>> row_k(p + 1), row_v(p + 1);
            for (uint32_t j = 0; j <= p; ++j) {
                kv_store_fetch_checked(st, j, fk.data(), fv.data(), true);
                row_k[j].assign(fk.begin(), fk.begin() + E);
                row_v[j].assign(fv.begin(), fv.begin() + E);
            }
            for (uint32_t h = 0; h < H; ++h) {
                const float * qh = q.data() + static_cast<size_t>(t) * E + static_cast<size_t>(h) * HD;
                scores.clear();
                for (uint32_t j = 0; j <= p; ++j)
                    scores.push_back(dot_d(qh, row_k[j].data() + static_cast<size_t>(h) * HD, HD) * scale);
                softmax_d(scores);
                float * dst = ctx.data() + static_cast<size_t>(t) * E + static_cast<size_t>(h) * HD;
                for (uint32_t j = 0; j <= p; ++j) {
                    const float * vh = row_v[j].data() + static_cast<size_t>(h) * HD;
                    const double prob = scores[j];
                    for (uint32_t d = 0; d < HD; ++d)
                        dst[d] = static_cast<float>(static_cast<double>(dst[d]) + prob * static_cast<double>(vh[d]));
                }
            }
        }
        std::vector<float> out = project(wo, ctx.data(), T);
        add_delta(out.data());
        return;
    }
    append_cache(st.k_cache, k.data(), E, T);
    append_cache(st.v_cache, v.data(), E, T);
    const size_t seq = st.k_cache.size() / E;
    if (seq != static_cast<size_t>(position) + T) throw std::runtime_error("gqa cache length");
    std::vector<float> ctx(static_cast<size_t>(T) * E, 0.0f);
    const double scale = 1.0 / std::sqrt(static_cast<double>(HD));
    std::vector<double> scores;
    for (uint32_t t = 0; t < T; ++t) {
        const uint32_t p = position + t;
        for (uint32_t h = 0; h < H; ++h) {
            const float * qh = q.data() + static_cast<size_t>(t) * E + static_cast<size_t>(h) * HD;
            scores.clear();
            for (uint32_t j = 0; j <= p; ++j) {
                const float * kh = st.k_cache.data() + static_cast<size_t>(j) * E + static_cast<size_t>(h) * HD;
                scores.push_back(dot_d(qh, kh, HD) * scale);
            }
            softmax_d(scores);
            float * dst = ctx.data() + static_cast<size_t>(t) * E + static_cast<size_t>(h) * HD;
            for (uint32_t j = 0; j <= p; ++j) {
                const float * vh = st.v_cache.data() + static_cast<size_t>(j) * E + static_cast<size_t>(h) * HD;
                const double prob = scores[j];
                for (uint32_t d = 0; d < HD; ++d)
                    dst[d] = static_cast<float>(static_cast<double>(dst[d]) + prob * static_cast<double>(vh[d]));
            }
        }
    }
    std::vector<float> out = project(wo, ctx.data(), T);
    add_delta(out.data());
}

void cpu_model::impl::mla_layer(uint32_t il, const maya_mla_desc * d) {
    const float * x = mixer_in_.data();
    const gguf_tensor * qa = need(role(il, recipe::role_mla_q_a), "mla_q_a");
    const gguf_tensor * qb = need(role(il, recipe::role_mla_q_b), "mla_q_b");
    const gguf_tensor * ka = need(role(il, recipe::role_mla_kv_a), "mla_kv_a");
    const gguf_tensor * kb = need(role(il, recipe::role_mla_kv_b), "mla_kv_b");
    const gguf_tensor * wo = need(role(il, recipe::role_mla_o), "mla_o");
    const gguf_tensor * qan = role(il, recipe::role_mla_q_a_norm);
    const gguf_tensor * kvan = role(il, recipe::role_mla_kv_a_norm);
    const uint32_t kv_rank = d->kv_lora_rank ? d->kv_lora_rank : HD;
    const uint32_t qk_nope = d->qk_nope_dim ? d->qk_nope_dim : HD;
    const uint32_t qk_rope = d->qk_rope_dim ? d->qk_rope_dim : ROT;
    const uint32_t v_dim = d->v_head_dim ? d->v_head_dim : HD;
    if (qa->ne[0] != E || qa->ne[1] != static_cast<int64_t>(H) * qk_nope || qb->ne[0] != E ||
        qb->ne[1] != static_cast<int64_t>(H) * qk_rope || ka->ne[0] != E ||
        ka->ne[1] != static_cast<int64_t>(kv_rank) || kb->ne[0] != E ||
        kb->ne[1] != static_cast<int64_t>(qk_rope) || wo->ne[0] != static_cast<int64_t>(H) * v_dim ||
        wo->ne[1] != E)
        throw std::runtime_error("CPU reference: mla tensor shape mismatch");
    std::vector<float> q_nope = project(qa, x, T);
    std::vector<float> q_rope = project(qb, x, T);
    std::vector<float> latent = project(ka, x, T);
    std::vector<float> k_rope = project(kb, x, T);
    if (qan && qan->nelements() == static_cast<int64_t>(qk_nope)) {
        std::vector<float> tmp(qk_nope);
        const float * nw = dec(qan).data();
        for (uint32_t t = 0; t < T; ++t) {
            for (uint32_t h = 0; h < H; ++h) {
                float * qh = q_nope.data() + (static_cast<size_t>(t) * H + h) * qk_nope;
                rms_row(qh, tmp.data(), qk_nope, nw, 1e-6);
                std::memcpy(qh, tmp.data(), static_cast<size_t>(qk_nope) * sizeof(float));
            }
        }
    }
    if (kvan && kvan->nelements() == static_cast<int64_t>(kv_rank))
        norm_rows(latent, T, kv_rank, kv_rank, dec(kvan).data(), 1e-6);
    layer_state & st = layers[il];
    const uint32_t cmp_dim = std::min(qk_nope, kv_rank);
    const uint32_t out_dim = std::min(v_dim, kv_rank);
    const double scale = d->scale > 0.0f ? static_cast<double>(d->scale)
                                         : 1.0 / std::sqrt(static_cast<double>(cmp_dim + qk_rope));
    std::vector<float> ctx(static_cast<size_t>(T) * H * v_dim, 0.0f);
    std::vector<double> scores;
    if (kv_ring_on) {
        const uint32_t lane_w = std::max(kv_rank, qk_rope);
        maya::kv::Store & store = ensure_kv_store(st, 1, lane_w);
        const uint64_t max_ret =
            kv_ring_max_retained_for_width(st.kv_store_pad, kv_ring_cells, kv_spill_on, kv_spill_limit, kv_ring_fmt);
        if (static_cast<uint64_t>(position) + T > max_ret) {
            throw std::runtime_error("cpu_model(mla): KV ring capacity plus spill budget cannot retain history");
        }
        st.kv_store_window = 0u;
        std::vector<float> kpad(st.kv_store_pad, 0.0f), vpad(st.kv_store_pad, 0.0f);
        for (uint32_t t = 0; t < T; ++t) {
            std::fill(kpad.begin(), kpad.end(), 0.0f);
            std::fill(vpad.begin(), vpad.end(), 0.0f);
            std::memcpy(kpad.data(), latent.data() + static_cast<size_t>(t) * kv_rank,
                        static_cast<size_t>(kv_rank) * sizeof(float));
            std::memcpy(vpad.data(), k_rope.data() + static_cast<size_t>(t) * qk_rope,
                        static_cast<size_t>(qk_rope) * sizeof(float));
            store.append(kpad.data(), vpad.data());
        }
        if (!st.kv_store_unavail.empty()) st.kv_store_unavail.resize(static_cast<size_t>(store.tokens()), 0u);
        if (store.tokens() != static_cast<uint64_t>(position) + T) throw std::runtime_error("mla ring cache length");
        std::vector<float> fk(st.kv_store_pad), fv(st.kv_store_pad);
        for (uint32_t t = 0; t < T; ++t) {
            const uint32_t p = position + t;
            std::vector<std::vector<float>> row_lat(p + 1), row_kr(p + 1);
            for (uint32_t j = 0; j <= p; ++j) {
                kv_store_fetch_checked(st, j, fk.data(), fv.data(), true);
                row_lat[j].assign(fk.begin(), fk.begin() + kv_rank);
                row_kr[j].assign(fv.begin(), fv.begin() + qk_rope);
            }
            for (uint32_t h = 0; h < H; ++h) {
                std::vector<float> q(static_cast<size_t>(cmp_dim + qk_rope));
                std::memcpy(q.data(), q_nope.data() + (static_cast<size_t>(t) * H + h) * qk_nope,
                            static_cast<size_t>(cmp_dim) * sizeof(float));
                std::memcpy(q.data() + cmp_dim, q_rope.data() + (static_cast<size_t>(t) * H + h) * qk_rope,
                            static_cast<size_t>(qk_rope) * sizeof(float));
                if (d->l2_clip) clip_l2_vec(q, 0, cmp_dim + qk_rope, d->l2_clip_value);
                scores.clear();
                for (uint32_t j = 0; j <= p; ++j) {
                    const double s = dot_d(q.data(), row_lat[j].data(), cmp_dim) +
                                     dot_d(q.data() + cmp_dim, row_kr[j].data(), qk_rope);
                    scores.push_back(s * scale);
                }
                softmax_d(scores);
                float * dst = ctx.data() + (static_cast<size_t>(t) * H + h) * v_dim;
                for (uint32_t j = 0; j <= p; ++j) {
                    const double prob = scores[j];
                    for (uint32_t i = 0; i < out_dim; ++i)
                        dst[i] = static_cast<float>(static_cast<double>(dst[i]) + prob * static_cast<double>(row_lat[j][i]));
                }
            }
        }
        std::vector<float> out = project(wo, ctx.data(), T);
        add_delta(out.data());
        return;
    }
    append_cache(st.mla_latent, latent.data(), kv_rank, T);
    append_cache(st.mla_krope, k_rope.data(), qk_rope, T);
    const size_t seq = st.mla_latent.size() / kv_rank;
    if (seq != static_cast<size_t>(position) + T) throw std::runtime_error("mla cache length");
    for (uint32_t t = 0; t < T; ++t) {
        const uint32_t p = position + t;
        for (uint32_t h = 0; h < H; ++h) {
            std::vector<float> q(static_cast<size_t>(cmp_dim + qk_rope));
            std::memcpy(q.data(), q_nope.data() + (static_cast<size_t>(t) * H + h) * qk_nope,
                        static_cast<size_t>(cmp_dim) * sizeof(float));
            std::memcpy(q.data() + cmp_dim, q_rope.data() + (static_cast<size_t>(t) * H + h) * qk_rope,
                        static_cast<size_t>(qk_rope) * sizeof(float));
            if (d->l2_clip) clip_l2_vec(q, 0, cmp_dim + qk_rope, d->l2_clip_value);
            scores.clear();
            for (uint32_t j = 0; j <= p; ++j) {
                const float * lat = st.mla_latent.data() + static_cast<size_t>(j) * kv_rank;
                const float * kr = st.mla_krope.data() + static_cast<size_t>(j) * qk_rope;
                const double s = dot_d(q.data(), lat, cmp_dim) + dot_d(q.data() + cmp_dim, kr, qk_rope);
                scores.push_back(s * scale);
            }
            softmax_d(scores);
            float * dst = ctx.data() + (static_cast<size_t>(t) * H + h) * v_dim;
            for (uint32_t j = 0; j <= p; ++j) {
                const float * lat = st.mla_latent.data() + static_cast<size_t>(j) * kv_rank;
                const double prob = scores[j];
                for (uint32_t i = 0; i < out_dim; ++i)
                    dst[i] = static_cast<float>(static_cast<double>(dst[i]) + prob * static_cast<double>(lat[i]));
            }
        }
    }
    std::vector<float> out = project(wo, ctx.data(), T);
    add_delta(out.data());
}

void cpu_model::impl::msa_layer(uint32_t il, const maya_msa_desc * d) {
    const float * x = mixer_in_.data();
    const gguf_tensor * wq = need(role(il, recipe::role_msa_q), "msa_q");
    const gguf_tensor * wk = need(role(il, recipe::role_msa_k), "msa_k");
    const gguf_tensor * wv = need(role(il, recipe::role_msa_v), "msa_v");
    const gguf_tensor * wo = need(role(il, recipe::role_msa_o), "msa_o");
    const gguf_tensor * iq = need(role(il, recipe::role_msa_index_q), "msa_index_q");
    const gguf_tensor * ik = need(role(il, recipe::role_msa_index_k), "msa_index_k");
    const uint32_t idx_dim = d->indexer_dim ? d->indexer_dim : 32u;
    const uint32_t block_size = d->block_size ? d->block_size : 16u;
    const uint32_t top_k = d->top_k ? d->top_k : 4u;
    if (wq->ne[0] != E || wq->ne[1] != E || wk->ne[0] != E || wk->ne[1] != E || wv->ne[0] != E ||
        wv->ne[1] != E || wo->ne[0] != E || wo->ne[1] != E || iq->ne[0] != E || ik->ne[0] != E ||
        iq->ne[1] != static_cast<int64_t>(idx_dim) || ik->ne[1] != static_cast<int64_t>(idx_dim) || E != H * HD)
        throw std::runtime_error("CPU reference: msa tensor shape mismatch");
    std::vector<float> q = project(wq, x, T);
    std::vector<float> k = project(wk, x, T);
    std::vector<float> v = project(wv, x, T);
    std::vector<float> qi = project(iq, x, T);
    std::vector<float> ki = project(ik, x, T);
    layer_state & st = layers[il];
    append_cache(st.k_cache, k.data(), E, T);
    append_cache(st.v_cache, v.data(), E, T);
    append_cache(st.ki_cache, ki.data(), idx_dim, T);
    const size_t seq = st.k_cache.size() / E;
    if (seq != static_cast<size_t>(position) + T || st.ki_cache.size() / idx_dim != seq)
        throw std::runtime_error("msa cache length");
    std::vector<float> ctx(static_cast<size_t>(T) * E, 0.0f);
    const double scale = d->scale > 0.0f ? static_cast<double>(d->scale)
                                         : 1.0 / std::sqrt(static_cast<double>(HD));
    const double idx_scale = 1.0 / std::sqrt(static_cast<double>(idx_dim));
    std::vector<double> block_scores;
    std::vector<uint32_t> block_ids, keys;
    std::vector<double> scores;
    for (uint32_t t = 0; t < T; ++t) {
        const uint32_t p = position + t;
        const float * qidx = qi.data() + static_cast<size_t>(t) * idx_dim;
        block_scores.clear();
        block_ids.clear();
        const uint32_t n_blocks = p / block_size + 1;
        for (uint32_t b = 0; b < n_blocks; ++b) {
            const uint32_t first = b * block_size;
            const uint32_t last = std::min<uint32_t>(p, first + block_size - 1);
            double best = -std::numeric_limits<double>::infinity();
            for (uint32_t j = first; j <= last; ++j) {
                const float * kj = st.ki_cache.data() + static_cast<size_t>(j) * idx_dim;
                best = std::max(best, dot_d(qidx, kj, idx_dim) * idx_scale);
            }
            block_scores.push_back(best);
            block_ids.push_back(b);
        }
        std::vector<size_t> order(block_ids.size());
        for (size_t i = 0; i < order.size(); ++i) order[i] = i;
        std::sort(order.begin(), order.end(), [&](size_t a, size_t b) {
            if (block_scores[a] != block_scores[b]) return block_scores[a] > block_scores[b];
            return block_ids[a] < block_ids[b];
        });
        keys.clear();
        for (size_t ki_idx = 0; ki_idx < order.size() && ki_idx < top_k; ++ki_idx) {
            const uint32_t b = block_ids[order[ki_idx]];
            const uint32_t first = b * block_size;
            const uint32_t last = std::min<uint32_t>(p, first + block_size - 1);
            for (uint32_t j = first; j <= last; ++j) keys.push_back(j);
        }
        std::sort(keys.begin(), keys.end());
        keys.erase(std::unique(keys.begin(), keys.end()), keys.end());
        for (uint32_t h = 0; h < H; ++h) {
            float * dst = ctx.data() + static_cast<size_t>(t) * E + static_cast<size_t>(h) * HD;
            if (keys.empty()) continue;
            const float * qh = q.data() + static_cast<size_t>(t) * E + static_cast<size_t>(h) * HD;
            scores.clear();
            for (uint32_t j : keys) {
                const float * kh = st.k_cache.data() + static_cast<size_t>(j) * E + static_cast<size_t>(h) * HD;
                scores.push_back(dot_d(qh, kh, HD) * scale);
            }
            softmax_d(scores);
            for (size_t i = 0; i < keys.size(); ++i) {
                const uint32_t j = keys[i];
                const float * vh = st.v_cache.data() + static_cast<size_t>(j) * E + static_cast<size_t>(h) * HD;
                const double prob = scores[i];
                for (uint32_t dd = 0; dd < HD; ++dd)
                    dst[dd] = static_cast<float>(static_cast<double>(dst[dd]) + prob * static_cast<double>(vh[dd]));
            }
        }
    }
    std::vector<float> out = project(wo, ctx.data(), T);
    add_delta(out.data());
}

void cpu_model::impl::swa_layer(uint32_t il, const maya_swa_desc * d) {
    const float * x = mixer_in_.data();
    const gguf_tensor * wq = need(role(il, recipe::role_swa_q), "swa_q");
    const gguf_tensor * wk = need(role(il, recipe::role_swa_k), "swa_k");
    const gguf_tensor * wv = need(role(il, recipe::role_swa_v), "swa_v");
    const gguf_tensor * wo = need(role(il, recipe::role_swa_o), "swa_o");
    const gguf_tensor * sink_t = role(il, recipe::role_swa_sink);
    const gguf_tensor * bias_t = role(il, recipe::role_swa_rel_bias);
    const uint32_t window = d->window ? d->window : (W ? W : 128u);
    const uint32_t n_sinks = d->n_sinks;
    const size_t kv_row = static_cast<size_t>(KVH) * HD;
    if (kv_row > E) throw std::runtime_error("CPU reference: swa kv width");
    if (wq->ne[0] != E || wq->ne[1] != E || wk->ne[0] != E ||
        (wk->ne[1] != E && wk->ne[1] != static_cast<int64_t>(kv_row)) || wv->ne[0] != E ||
        (wv->ne[1] != E && wv->ne[1] != static_cast<int64_t>(kv_row)) || wo->ne[0] != E || wo->ne[1] != E ||
        d->n_head != H || d->n_kv_head != KVH || d->head_dim != HD)
        throw std::runtime_error("CPU reference: swa tensor shape mismatch");
    std::vector<float> q = project(wq, x, T);
    std::vector<float> kf = project(wk, x, T);
    std::vector<float> vf = project(wv, x, T);
    const size_t k_stride = static_cast<size_t>(wk->ne[1]);
    const size_t v_stride = static_cast<size_t>(wv->ne[1]);
    std::vector<float> k(static_cast<size_t>(T) * kv_row), v(static_cast<size_t>(T) * kv_row);
    for (uint32_t t = 0; t < T; ++t) {
        std::memcpy(k.data() + static_cast<size_t>(t) * kv_row, kf.data() + static_cast<size_t>(t) * k_stride,
                    kv_row * sizeof(float));
        std::memcpy(v.data() + static_cast<size_t>(t) * kv_row, vf.data() + static_cast<size_t>(t) * v_stride,
                    kv_row * sizeof(float));
    }
    layer_state & st = layers[il];
    const float * sinks = nullptr;
    const float * bias = nullptr;
    if (n_sinks > 0) {
        if (!sink_t) throw std::runtime_error("CPU reference: missing swa_sink");
        const std::vector<float> & sb = dec(sink_t);
        if (sb.size() != static_cast<size_t>(H) * n_sinks) throw std::runtime_error("swa_sink shape");
        sinks = sb.data();
    }
    if (bias_t) {
        const std::vector<float> & bb = dec(bias_t);
        const size_t want = static_cast<size_t>(H) * (2 * window + 1);
        if (bb.size() != want) throw std::runtime_error("swa_rel_bias shape");
        bias = bb.data();
    }
    const double scale = d->scale > 0.0f ? static_cast<double>(d->scale)
                                         : 1.0 / std::sqrt(static_cast<double>(HD));
    const double clip = d->l2_clip;
    std::vector<float> ctx(static_cast<size_t>(T) * E, 0.0f);
    std::vector<double> scores;
    const size_t bias_row = static_cast<size_t>(2) * window + 1;
    if (kv_ring_on) {
        maya::kv::Store & store = ensure_kv_store(st, KVH, HD);
        const uint64_t max_ret =
            kv_ring_max_retained_for_width(st.kv_store_pad, kv_ring_cells, kv_spill_on, kv_spill_limit, kv_ring_fmt);
        const uint64_t need_swa = std::min<uint64_t>(static_cast<uint64_t>(position) + T, window);
        if (need_swa > max_ret) {
            throw std::runtime_error("cpu_model(swa): KV ring capacity plus spill budget cannot retain window");
        }
        st.kv_store_window = window;
        std::vector<float> kpad(st.kv_store_pad, 0.0f), vpad(st.kv_store_pad, 0.0f);
        for (uint32_t t = 0; t < T; ++t) {
            std::fill(kpad.begin(), kpad.end(), 0.0f);
            std::fill(vpad.begin(), vpad.end(), 0.0f);
            std::memcpy(kpad.data(), k.data() + static_cast<size_t>(t) * kv_row, kv_row * sizeof(float));
            std::memcpy(vpad.data(), v.data() + static_cast<size_t>(t) * kv_row, kv_row * sizeof(float));
            store.append(kpad.data(), vpad.data());
        }
        if (!st.kv_store_unavail.empty()) st.kv_store_unavail.resize(static_cast<size_t>(store.tokens()), 0u);
        if (store.tokens() != static_cast<uint64_t>(position) + T) throw std::runtime_error("swa ring cache length");
        std::vector<float> fk(st.kv_store_pad), fv(st.kv_store_pad);
        for (uint32_t t = 0; t < T; ++t) {
            const uint32_t p = position + t;
            const uint32_t lo = p + 1 > window ? p + 1 - window : 0;
            const uint32_t span = p - lo + 1;
            std::vector<std::vector<float>> row_k(span), row_v(span);
            for (uint32_t idx = 0; idx < span; ++idx) {
                kv_store_fetch_checked(st, lo + idx, fk.data(), fv.data(), true);
                row_k[idx].assign(fk.data(), fk.data() + kv_row);
                row_v[idx].assign(fv.data(), fv.data() + kv_row);
            }
            for (uint32_t h = 0; h < H; ++h) {
                const uint32_t kvh = h / (H / KVH);
                std::vector<float> qh(q.begin() + static_cast<size_t>(t) * E + static_cast<size_t>(h) * HD,
                                      q.begin() + static_cast<size_t>(t) * E + static_cast<size_t>(h + 1) * HD);
                if (clip > 0.0) clip_l2_vec(qh, 0, HD, clip);
                scores.clear();
                for (uint32_t idx = 0; idx < span; ++idx) {
                    const uint32_t j = lo + idx;
                    std::vector<float> kh(row_k[idx].begin() + static_cast<size_t>(kvh) * HD,
                                          row_k[idx].begin() + static_cast<size_t>(kvh + 1) * HD);
                    if (clip > 0.0) clip_l2_vec(kh, 0, HD, clip);
                    double s = dot_d(qh.data(), kh.data(), HD) * scale;
                    if (bias) {
                        const int64_t off = static_cast<int64_t>(j) - static_cast<int64_t>(p) +
                                            static_cast<int64_t>(window);
                        if (off >= 0 && off < static_cast<int64_t>(bias_row))
                            s += static_cast<double>(bias[static_cast<size_t>(h) * bias_row + static_cast<size_t>(off)]);
                    }
                    scores.push_back(s);
                }
                double mx = scores.empty() ? -std::numeric_limits<double>::infinity() : scores[0];
                for (double s : scores) mx = std::max(mx, s);
                if (sinks) {
                    for (uint32_t s = 0; s < n_sinks; ++s)
                        mx = std::max(mx, static_cast<double>(sinks[static_cast<size_t>(h) * n_sinks + s]));
                }
                double denom = 0.0;
                for (double & s : scores) {
                    s = std::exp(s - mx);
                    denom += s;
                }
                if (sinks) {
                    for (uint32_t s = 0; s < n_sinks; ++s)
                        denom += std::exp(static_cast<double>(sinks[static_cast<size_t>(h) * n_sinks + s]) - mx);
                }
                if (denom <= 0.0) continue;
                float * dst = ctx.data() + static_cast<size_t>(t) * E + static_cast<size_t>(h) * HD;
                for (size_t idx = 0; idx < scores.size(); ++idx) {
                    const double prob = scores[idx] / denom;
                    const float * vh = row_v[idx].data() + static_cast<size_t>(kvh) * HD;
                    for (uint32_t dd = 0; dd < HD; ++dd)
                        dst[dd] = static_cast<float>(static_cast<double>(dst[dd]) + prob * static_cast<double>(vh[dd]));
                }
            }
        }
        std::vector<float> out = project(wo, ctx.data(), T);
        add_delta(out.data());
        return;
    }
    append_cache(st.k_cache, k.data(), kv_row, T);
    append_cache(st.v_cache, v.data(), kv_row, T);
    const size_t seq = st.k_cache.size() / kv_row;
    if (seq != static_cast<size_t>(position) + T) throw std::runtime_error("swa cache length");
    for (uint32_t t = 0; t < T; ++t) {
        const uint32_t p = position + t;
        const uint32_t lo = p + 1 > window ? p + 1 - window : 0;
        for (uint32_t h = 0; h < H; ++h) {
            const uint32_t kvh = h / (H / KVH);
            std::vector<float> qh(q.begin() + static_cast<size_t>(t) * E + static_cast<size_t>(h) * HD,
                                  q.begin() + static_cast<size_t>(t) * E + static_cast<size_t>(h + 1) * HD);
            if (clip > 0.0) clip_l2_vec(qh, 0, HD, clip);
            scores.clear();
            for (uint32_t j = lo; j <= p; ++j) {
                std::vector<float> kh(st.k_cache.begin() + static_cast<size_t>(j) * kv_row +
                                          static_cast<size_t>(kvh) * HD,
                                      st.k_cache.begin() + static_cast<size_t>(j) * kv_row +
                                          static_cast<size_t>(kvh + 1) * HD);
                if (clip > 0.0) clip_l2_vec(kh, 0, HD, clip);
                double s = dot_d(qh.data(), kh.data(), HD) * scale;
                if (bias) {
                    const int64_t off = static_cast<int64_t>(j) - static_cast<int64_t>(p) +
                                        static_cast<int64_t>(window);
                    if (off >= 0 && off < static_cast<int64_t>(bias_row))
                        s += static_cast<double>(bias[static_cast<size_t>(h) * bias_row + static_cast<size_t>(off)]);
                }
                scores.push_back(s);
            }
            double mx = scores.empty() ? -std::numeric_limits<double>::infinity() : scores[0];
            for (double s : scores) mx = std::max(mx, s);
            double sink_w = 0.0;
            if (sinks) {
                for (uint32_t s = 0; s < n_sinks; ++s)
                    mx = std::max(mx, static_cast<double>(sinks[static_cast<size_t>(h) * n_sinks + s]));
            }
            double denom = 0.0;
            for (double & s : scores) {
                s = std::exp(s - mx);
                denom += s;
            }
            if (sinks) {
                for (uint32_t s = 0; s < n_sinks; ++s) {
                    const double w = std::exp(static_cast<double>(sinks[static_cast<size_t>(h) * n_sinks + s]) - mx);
                    sink_w += w;
                    denom += w;
                }
            }
            (void) sink_w;
            if (denom <= 0.0) continue;
            float * dst = ctx.data() + static_cast<size_t>(t) * E + static_cast<size_t>(h) * HD;
            for (size_t idx = 0; idx < scores.size(); ++idx) {
                const uint32_t j = lo + static_cast<uint32_t>(idx);
                const double prob = scores[idx] / denom;
                const float * vh = st.v_cache.data() + static_cast<size_t>(j) * kv_row +
                                   static_cast<size_t>(kvh) * HD;
                for (uint32_t dd = 0; dd < HD; ++dd)
                    dst[dd] = static_cast<float>(static_cast<double>(dst[dd]) + prob * static_cast<double>(vh[dd]));
            }
        }
    }
    std::vector<float> out = project(wo, ctx.data(), T);
    add_delta(out.data());
}

void cpu_model::impl::kda_layer(uint32_t il, const maya_kda_desc * d) {
    const float * x = mixer_in_.data();
    const gguf_tensor * wq = need(role(il, recipe::role_kda_q), "kda_q");
    const gguf_tensor * wk = need(role(il, recipe::role_kda_k), "kda_k");
    const gguf_tensor * wv = need(role(il, recipe::role_kda_v), "kda_v");
    const gguf_tensor * wa = need(role(il, recipe::role_kda_alpha), "kda_alpha");
    const gguf_tensor * wb = need(role(il, recipe::role_kda_beta), "kda_beta");
    const gguf_tensor * wc = need(role(il, recipe::role_kda_conv), "kda_conv");
    const gguf_tensor * wn = need(role(il, recipe::role_kda_norm), "kda_norm");
    const gguf_tensor * wo = need(role(il, recipe::role_kda_out), "kda_out");
    if (wq->ne[0] != E || wq->ne[1] != E || wk->ne[0] != E || wk->ne[1] != E || wv->ne[0] != E ||
        wv->ne[1] != E || wo->ne[0] != E || wo->ne[1] != E || wa->ne[0] != E ||
        wa->ne[1] != static_cast<int64_t>(H) || wb->ne[0] != E || wb->ne[1] != static_cast<int64_t>(H) ||
        wc->ne[0] != 3 * static_cast<int64_t>(E) || wc->ne[1] != 4 || wn->ne[0] != static_cast<int64_t>(HD) ||
        E != H * HD)
        throw std::runtime_error("CPU reference: kda tensor shape mismatch");
    std::vector<float> q = project(wq, x, T);
    std::vector<float> k = project(wk, x, T);
    std::vector<float> v = project(wv, x, T);
    std::vector<float> alpha = project(wa, x, T);
    std::vector<float> beta = project(wb, x, T);
    const float * nw = dec(wn).data();
    for (uint32_t t = 0; t < T; ++t) {
        for (uint32_t h = 0; h < H; ++h) {
            for (uint32_t j = 0; j < HD; ++j) {
                const double s = 1.0 + static_cast<double>(nw[j]);
                q[(static_cast<size_t>(t) * H + h) * HD + j] = static_cast<float>(q[(static_cast<size_t>(t) * H + h) * HD + j] * s);
                k[(static_cast<size_t>(t) * H + h) * HD + j] = static_cast<float>(k[(static_cast<size_t>(t) * H + h) * HD + j] * s);
            }
        }
        for (uint32_t h = 0; h < H; ++h) {
            alpha[static_cast<size_t>(t) * H + h] =
                std::max(-5.0f, std::min(5.0f, alpha[static_cast<size_t>(t) * H + h]));
            beta[static_cast<size_t>(t) * H + h] =
                static_cast<float>(sigmoid_d(static_cast<double>(beta[static_cast<size_t>(t) * H + h])));
        }
    }
    layer_state & st = layers[il];
    const size_t state_size = static_cast<size_t>(H) * HD * HD + static_cast<size_t>(3) * 3 * E;
    if (!st.kda_init || st.kda_state.size() != state_size) {
        st.kda_state.assign(state_size, 0.0f);
        st.kda_init = true;
    }
    const std::vector<float> & conv_w = dec(wc);
    std::vector<float> out(static_cast<size_t>(T) * E, 0.0f);
    maya_kda_desc kd{};
    kd.struct_size = sizeof kd;
    kd.layer = il;
    kd.tokens = T;
    kd.n_embd = E;
    kd.n_head = H;
    kd.head_dim = HD;
    kd.conv_kernel = 4;
    kd.causal = 1;
    kd.l2_clip = d->l2_clip;
    kd.eps = d->eps > 0.0f ? d->eps : 1e-6f;
    kd.q = q.data();
    kd.k = k.data();
    kd.v = v.data();
    kd.decay = alpha.data();
    kd.beta = beta.data();
    kd.conv_weight = conv_w.data();
    kd.out = out.data();
    kd.state = st.kda_state.data();
    kd.state_reset = 0;
    if (maya_core_ref_kda(&kd) != 0) throw std::runtime_error("CPU reference: kda block failed");
    const gguf_tensor * wg = role(il, recipe::role_kda_gate);
    if (wg && wg->ne[0] == E && wg->ne[1] == E) {
        std::vector<float> g = project(wg, x, T);
        for (size_t i = 0; i < out.size(); ++i)
            out[i] = static_cast<float>(static_cast<double>(out[i]) * silu_d(static_cast<double>(g[i])));
    }
    std::vector<float> y = project(wo, out.data(), T);
    add_delta(y.data());
}

void cpu_model::impl::epilogue_layer(uint32_t il, const maya_epilogue_desc * d) {
    layer_state & st = layers[il];
    st.epi_desc = *d;
    st.has_epi_desc = true;
    st.dense_ffn_step = false;
    st.moe_3d_step = false;
    const uint32_t rows = d->rows;
    const uint32_t cols = d->cols;
    if (rows != T || cols == 0)
        throw std::runtime_error("CPU reference: epilogue shape mismatch");
    const gguf_tensor * dg = role(il, recipe::role_dense_gate);
    const gguf_tensor * du = role(il, recipe::role_dense_up);
    const gguf_tensor * dd = role(il, recipe::role_dense_down);
    if (dg && du && dd) {
        if (dg->ne[0] != E || dg->ne[1] != static_cast<int64_t>(cols) || du->ne[0] != E ||
            du->ne[1] != static_cast<int64_t>(cols) || dd->ne[0] != static_cast<int64_t>(cols) || dd->ne[1] != E)
            throw std::runtime_error("CPU reference: dense ffn tensor shape mismatch");
        std::vector<float> ffn_in;
        compute_ffn_input(il, ffn_in);
        std::vector<float> gate = project(dg, ffn_in.data(), T);
        std::vector<float> up = project(du, ffn_in.data(), T);
        epi_act_.assign(static_cast<size_t>(T) * cols, 0.0f);
        maya_epilogue_desc ed = *d;
        ed.a = gate.data();
        ed.b = up.data();
        ed.out = epi_act_.data();
        if (maya_core_ref_epilogue(&ed) != 0) throw std::runtime_error("CPU reference: dense epilogue failed");
        ffn_out_ = project(dd, epi_act_.data(), T);
        st.dense_ffn_step = true;
        return;
    }
    const gguf_tensor * down_t = role(il, recipe::role_moe_down);
    const gguf_tensor * ge = role(il, recipe::role_moe_gate);
    const gguf_tensor * ue = role(il, recipe::role_moe_up);
    const gguf_tensor * gu = role(il, recipe::role_moe_gate_up);
    if (down_t && down_t->ne[2] == static_cast<int64_t>(NE) &&
        ((ge && ue && ge->ne[2] == static_cast<int64_t>(NE) && ue->ne[2] == static_cast<int64_t>(NE)) ||
         (gu && gu->ne[2] == static_cast<int64_t>(NE)))) {
        st.moe_3d_step = true;
        return;
    }
    if (!gu || gu->ne[0] != E || gu->ne[1] != static_cast<int64_t>(2) * static_cast<int64_t>(cols))
        throw std::runtime_error("CPU reference: epilogue tensor shape mismatch");
    std::vector<float> gate(static_cast<size_t>(T) * cols);
    std::vector<float> up(static_cast<size_t>(T) * cols);
    for (uint32_t t = 0; t < T; ++t) {
        const float * x = res_.data() + static_cast<size_t>(t) * E;
        mvec_rows(gu, 0, 0, cols, x, gate.data() + static_cast<size_t>(t) * cols);
        mvec_rows(gu, 0, cols, cols, x, up.data() + static_cast<size_t>(t) * cols);
    }
    epi_act_.assign(static_cast<size_t>(T) * cols, 0.0f);
    maya_epilogue_desc ed = *d;
    ed.a = gate.data();
    ed.b = up.data();
    ed.out = epi_act_.data();
    if (maya_core_ref_epilogue(&ed) != 0) throw std::runtime_error("CPU reference: epilogue failed");
}

void cpu_model::impl::recipe_ple(uint32_t il) {
    const gguf_tensor * key = role(il, recipe::role_ple_key);
    if (!key) key = role(il, recipe::role_engram_key);
    const gguf_tensor * value = role(il, recipe::role_ple_value);
    if (!value) value = role(il, recipe::role_engram_value);
    if (!key || !value) return;
    if (key->ne[0] != E || key->ne[1] <= 0 || value->ne[0] != key->ne[1] || value->ne[1] != E)
        throw std::runtime_error("CPU reference: side table projection shape");
    const gguf_tensor * scale_t = role(il, recipe::role_side_table);
    double scale = 0.05;
    if (scale_t) {
        const std::vector<float> & s = dec(scale_t);
        if (s.empty()) throw std::runtime_error("CPU reference: side_table scale empty");
        scale = 0.05 * static_cast<double>(s[0]);
    }
    std::vector<float> side_in(res_.begin(), res_.end());
    if (side_reader && !current_tokens_.empty() && side_reader->table().rows > 0 && side_reader->table().values > 0) {
        const uint64_t nrows = side_reader->table().rows;
        const uint32_t sval = side_reader->table().values;
        std::vector<uint32_t> rids(T);
        for (uint32_t t = 0; t < T; ++t) rids[t] = static_cast<uint32_t>(current_tokens_[t] % nrows);
        std::vector<float> gathered(static_cast<size_t>(T) * sval, 0.0f);
        side_reader->gather(rids.data(), T, gathered.data(), true);
        for (uint32_t t = 0; t < T; ++t) {
            for (uint32_t e = 0; e < E; ++e) {
                side_in[static_cast<size_t>(t) * E + e] += gathered[static_cast<size_t>(t) * sval + (e % sval)];
            }
        }
    }
    std::vector<float> mid = project(key, side_in.data(), T);
    for (float & m : mid) m = static_cast<float>(std::tanh(static_cast<double>(m)));
    std::vector<float> side = project(value, mid.data(), T);
    for (float & s : side) s = static_cast<float>(static_cast<double>(s) * scale);
    add_delta(side.data(), false);
}

void cpu_model::impl::recipe_moe(uint32_t il) {
    const gguf_tensor * router = need(role(il, recipe::role_moe_router), "moe_router");
    const gguf_tensor * down = need(role(il, recipe::role_moe_down), "moe_down");
    const gguf_tensor * router_bias = role(il, recipe::role_moe_router_bias);
    if (NEU == 0 || NEU > NE) throw std::runtime_error("CPU reference: invalid expert_used_count");
    if (router->ne[0] != E || router->ne[1] != static_cast<int64_t>(NE))
        throw std::runtime_error("CPU reference: moe router shape mismatch");
    if (router_bias && router_bias->nelements() != static_cast<int64_t>(NE))
        throw std::runtime_error("CPU reference: moe router bias shape mismatch");
    if (down->ne[2] == static_cast<int64_t>(NE)) {
        const gguf_tensor * ge = role(il, recipe::role_moe_gate);
        const gguf_tensor * ue = role(il, recipe::role_moe_up);
        const gguf_tensor * gu = role(il, recipe::role_moe_gate_up);
        const int64_t ff = down->ne[0];
        if (ff <= 0 || down->ne[1] != E) throw std::runtime_error("CPU reference: 3d moe_down shape mismatch");
        const bool split_gu = (ge != nullptr && ue != nullptr);
        if (split_gu) {
            if (ge->ne[0] != E || ge->ne[1] != ff || ge->ne[2] != static_cast<int64_t>(NE) ||
                ue->ne[0] != E || ue->ne[1] != ff || ue->ne[2] != static_cast<int64_t>(NE))
                throw std::runtime_error("CPU reference: split 3d moe gate/up shape mismatch");
        } else if (!gu || gu->ne[0] != E || gu->ne[1] != 2 * ff || gu->ne[2] != static_cast<int64_t>(NE)) {
            throw std::runtime_error("CPU reference: fused 3d moe gate/up shape mismatch");
        }
        std::vector<float> ffn_in;
        compute_ffn_input(il, ffn_in);
        std::vector<float> logits = project(router, ffn_in.data(), T);
        const float * rbias = router_bias ? dec(router_bias).data() : nullptr;
        const layer_state & st = layers[il];
        maya_epilogue_desc ed{};
        if (st.has_epi_desc) {
            ed = st.epi_desc;
        } else {
            ed.struct_size = sizeof ed;
            ed.variant = MAYA_EPI_SWIGLU;
            ed.alpha = 1.702f;
            ed.beta = 1.0f;
            ed.clamp_lo = -7.0f;
            ed.clamp_hi = 7.0f;
            ed.scale = 1.0f;
        }
        ed.rows = 1;
        ed.cols = static_cast<uint32_t>(ff);
        std::vector<float> gate(static_cast<size_t>(ff)), up(static_cast<size_t>(ff)), act(static_cast<size_t>(ff));
        std::vector<float> one(static_cast<size_t>(E));
        std::vector<float> routed(static_cast<size_t>(T) * E, 0.0f);
        const gguf_tensor * sg = role(il, recipe::role_moe_shared_gate);
        const gguf_tensor * su = role(il, recipe::role_moe_shared_up);
        const gguf_tensor * sd = role(il, recipe::role_moe_shared_down);
        const gguf_tensor * sginp = role(il, recipe::role_moe_shared_gate_inp);
        const bool has_shexp3 = (sg != nullptr && su != nullptr && sd != nullptr);
        const int64_t shexp_w = has_shexp3 ? sg->ne[1] : 0;
        if (has_shexp3) {
            if (sg->ne[0] != E || su->ne[0] != E || su->ne[1] != shexp_w || sd->ne[0] != shexp_w || sd->ne[1] != E ||
                shexp_w <= 0)
                throw std::runtime_error("CPU reference: 3-tensor shared expert shape mismatch");
            if (sginp && sginp->nelements() != E)
                throw std::runtime_error("CPU reference: shared expert gate_inp shape mismatch");
        }
        const float * sginp_w = (has_shexp3 && sginp) ? dec(sginp).data() : nullptr;
        std::vector<float> sgate(static_cast<size_t>(shexp_w)), sup(static_cast<size_t>(shexp_w)),
            sact(static_cast<size_t>(shexp_w)), sdown(static_cast<size_t>(E));
        for (uint32_t t = 0; t < T; ++t) {
            const float * x = ffn_in.data() + static_cast<size_t>(t) * E;
            std::vector<double> probs(static_cast<size_t>(NE));
            for (uint32_t e = 0; e < NE; ++e) {
                double v = static_cast<double>(logits[static_cast<size_t>(t) * NE + e]);
                if (rbias) v += static_cast<double>(rbias[e]);
                probs[e] = v;
            }
            softmax_d(probs);
            std::vector<uint32_t> order(static_cast<size_t>(NE));
            for (uint32_t e = 0; e < NE; ++e) order[e] = e;
            std::partial_sort(order.begin(), order.begin() + NEU, order.end(), [&](uint32_t a, uint32_t b) {
                if (probs[a] != probs[b]) return probs[a] > probs[b];
                return a < b;
            });
            double total = 0.0;
            for (uint32_t k = 0; k < NEU; ++k) total += probs[order[k]];
            if (!(total > 0.0)) total = 1.0;
            std::vector<double> acc(static_cast<size_t>(E), 0.0);
            for (uint32_t k = 0; k < NEU; ++k) {
                const uint32_t ex = order[k];
                if (split_gu) {
                    mvec_rows(ge, ex, 0, ff, x, gate.data());
                    mvec_rows(ue, ex, 0, ff, x, up.data());
                } else {
                    mvec_rows(gu, ex, 0, ff, x, gate.data());
                    mvec_rows(gu, ex, ff, ff, x, up.data());
                }
                ed.a = gate.data();
                ed.b = up.data();
                ed.out = act.data();
                if (maya_core_ref_epilogue(&ed) != 0) throw std::runtime_error("CPU reference: expert epilogue failed");
                mvec_rows(down, ex, 0, E, act.data(), one.data());
                const double w = probs[ex] / total;
                for (uint32_t j = 0; j < E; ++j) acc[j] += w * static_cast<double>(one[j]);
            }
            if (has_shexp3) {
                mvec_rows(sg, 0, 0, shexp_w, x, sgate.data());
                mvec_rows(su, 0, 0, shexp_w, x, sup.data());
                maya_epilogue_desc sed = ed;
                sed.cols = static_cast<uint32_t>(shexp_w);
                sed.a = sgate.data();
                sed.b = sup.data();
                sed.out = sact.data();
                if (maya_core_ref_epilogue(&sed) != 0) throw std::runtime_error("CPU reference: shared epilogue failed");
                mvec_rows(sd, 0, 0, E, sact.data(), sdown.data());
                double sw = 1.0;
                if (sginp_w) {
                    double dot = 0.0;
                    for (uint32_t j = 0; j < E; ++j) dot += static_cast<double>(x[j]) * static_cast<double>(sginp_w[j]);
                    sw = sigmoid_d(dot / std::sqrt(static_cast<double>(E)));
                }
                for (uint32_t j = 0; j < E; ++j) acc[j] += sw * static_cast<double>(sdown[j]);
            }
            for (uint32_t j = 0; j < E; ++j) routed[static_cast<size_t>(t) * E + j] = static_cast<float>(acc[j]);
        }
        add_delta(routed.data());
        record_tap(il);
        return;
    }
    const gguf_tensor * gate_up = need(role(il, recipe::role_moe_gate_up), "moe_gate_up");
    const gguf_tensor * shared = need(role(il, recipe::role_moe_shared), "moe_shared");
    if (gate_up->ne[0] != E || gate_up->ne[1] != static_cast<int64_t>(2) * NFF ||
        down->ne[0] != static_cast<int64_t>(NFF) || down->ne[1] != E || shared->ne[0] != E ||
        shared->ne[1] != static_cast<int64_t>(NS))
        throw std::runtime_error("CPU reference: moe tensor shape mismatch");
    std::vector<float> logits = project(router, res_.data(), T);
    std::vector<float> shared_v = project(shared, res_.data(), T);
    std::vector<float> routed(static_cast<size_t>(T) * E, 0.0f);
    for (uint32_t t = 0; t < T; ++t) {
        // The FFN activation already computed by the epilogue block is re-projected through moe_down.
        std::vector<float> base(E);
        mvec(down, epi_act_.data() + static_cast<size_t>(t) * NFF, base.data());
        std::vector<double> probs(static_cast<size_t>(NE));
        for (uint32_t e = 0; e < NE; ++e) probs[e] = static_cast<double>(logits[static_cast<size_t>(t) * NE + e]);
        softmax_d(probs);
        std::vector<uint32_t> order(static_cast<size_t>(NE));
        for (uint32_t e = 0; e < NE; ++e) order[e] = e;
        std::sort(order.begin(), order.end(), [&](uint32_t a, uint32_t b) {
            if (probs[a] != probs[b]) return probs[a] > probs[b];
            return a < b;
        });
        double sum = 0.0;
        for (uint32_t k = 0; k < NEU; ++k) sum += probs[order[k]];
        if (!(sum > 0.0)) sum = 1.0;
        for (uint32_t e = 0; e < E; ++e) {
            double acc = 0.0;
            for (uint32_t k = 0; k < NEU; ++k) {
                const uint32_t ex = order[k];
                const double factor = 0.5 * (1.0 + static_cast<double>(ex % 4));
                acc += (probs[ex] / sum) * factor * static_cast<double>(base[e]);
            }
            acc += 0.1 * static_cast<double>(shared_v[static_cast<size_t>(t) * NS + (e % NS)]);
            routed[static_cast<size_t>(t) * E + e] = static_cast<float>(acc);
        }
    }
    add_delta(routed.data());
    record_tap(il);
}

// ---- qwen4 block graph ------------------------------------------------------

void cpu_model::impl::hc_mix_block(uint32_t il, bool ffn) {
    if (HC <= 1 || streams_.empty()) return;
    const uint32_t hc_dim = HC * E;
    const gguf_tensor * norm = role(il, ffn ? MAYA_W_hc_ffn_norm : MAYA_W_hc_attn_norm);
    const gguf_tensor * up = role(il, ffn ? MAYA_W_hc_ffn_up : MAYA_W_hc_attn_up);
    const gguf_tensor * merged = role(il, ffn ? MAYA_W_hc_ffn_down_inject : MAYA_W_hc_attn_down_inject);
    const gguf_tensor * down = role(il, ffn ? MAYA_W_hc_ffn_down : MAYA_W_hc_attn_down);
    const gguf_tensor * inject = role(il, ffn ? MAYA_W_hc_ffn_inject : MAYA_W_hc_attn_inject);
    const float * nw = nullptr;
    if (norm) {
        if (norm->nelements() != static_cast<int64_t>(hc_dim))
            throw std::runtime_error("CPU reference: hc norm shape mismatch");
        nw = dec(norm).data();
    }
    const bool has_up = up && up->ne[0] > 0 && up->ne[1] == static_cast<int64_t>(hc_dim);
    const int64_t lr = has_up ? up->ne[0] : 0;
    const float * upw = has_up ? dec(up).data() : nullptr;
    std::vector<float> flat(static_cast<size_t>(hc_dim));
    std::vector<float> y(static_cast<size_t>(hc_dim));
    for (uint32_t t = 0; t < T; ++t) {
        for (uint32_t s = 0; s < HC; ++s) {
            const float * src = streams_.data() + (static_cast<size_t>(t) * HC + s) * E;
            for (uint32_t e = 0; e < E; ++e) {
                const double w = nw ? (1.0 + static_cast<double>(nw[static_cast<size_t>(s) * E + e])) : 1.0;
                flat[static_cast<size_t>(s) * E + e] = static_cast<float>(static_cast<double>(src[e]) * w);
            }
        }
        std::vector<double> z_lr(static_cast<size_t>(lr), 0.0);
        std::vector<double> inj(static_cast<size_t>(HC), 0.0);
        bool has_inject = false;
        if (merged && lr > 0 && merged->ne[0] == static_cast<int64_t>(hc_dim) &&
            merged->ne[1] == lr + static_cast<int64_t>(HC)) {
            std::vector<float> out(static_cast<size_t>(lr + HC));
            mvec(merged, flat.data(), out.data());
            for (int64_t i = 0; i < lr; ++i) z_lr[static_cast<size_t>(i)] = out[static_cast<size_t>(i)];
            for (uint32_t s = 0; s < HC; ++s) inj[s] = out[static_cast<size_t>(lr) + s];
            has_inject = true;
        } else {
            if (down && lr > 0 && down->ne[0] == static_cast<int64_t>(hc_dim) && down->ne[1] == lr) {
                std::vector<float> out(static_cast<size_t>(lr));
                mvec(down, flat.data(), out.data());
                for (int64_t i = 0; i < lr; ++i) z_lr[static_cast<size_t>(i)] = out[static_cast<size_t>(i)];
            }
            if (inject && inject->ne[0] == static_cast<int64_t>(hc_dim) && inject->ne[1] == static_cast<int64_t>(HC)) {
                std::vector<float> out(static_cast<size_t>(HC));
                mvec(inject, flat.data(), out.data());
                for (uint32_t s = 0; s < HC; ++s) inj[s] = out[s];
                has_inject = true;
            }
        }
        std::fill(y.begin(), y.end(), 0.0f);
        if (has_up && lr > 0) {
            std::vector<float> zf(static_cast<size_t>(lr));
            for (int64_t i = 0; i < lr; ++i) zf[static_cast<size_t>(i)] = static_cast<float>(z_lr[static_cast<size_t>(i)]);
            mvec(up, zf.data(), y.data());
        }
        for (uint32_t s = 0; s < HC; ++s) {
            const double gate = has_inject ? (1.0 + 0.05 * std::tanh(inj[s])) : 1.0;
            float * dst = streams_.data() + (static_cast<size_t>(t) * HC + s) * E;
            for (uint32_t e = 0; e < E; ++e) {
                const double v = 0.98 * static_cast<double>(dst[e]) +
                                 0.02 * static_cast<double>(flat[static_cast<size_t>(s) * E + e]) +
                                 0.02 * gate * static_cast<double>(y[static_cast<size_t>(s) * E + e]);
                dst[e] = static_cast<float>(v);
            }
        }
        (void) upw;
    }
    recompute_mean();
}

void cpu_model::impl::qwen4_ple(uint32_t il) {
    layer_state & st = layers[il];
    if (!st.side_ready || st.side_pair.size() != static_cast<size_t>(T) * E) return;
    double mod = 1.0;
    int n_t = 0;
    for (uint32_t r : {MAYA_W_ple_norm_key, MAYA_W_ple_norm_query, MAYA_W_ple_norm_conv, MAYA_W_ple_conv1d}) {
        const gguf_tensor * t = role(il, r);
        if (!t) continue;
        const std::vector<float> & v = dec(t);
        if (v.empty()) continue;
        double sum = 0.0;
        for (float x : v) sum += x;
        mod *= 1.0 + 0.01 * (sum / static_cast<double>(v.size()));
        ++n_t;
    }
    (void) n_t;
    std::vector<float> delta(static_cast<size_t>(T) * E);
    for (uint32_t t = 0; t < T; ++t) {
        const double gate = 0.05 * mod * (1.0 + std::tanh(static_cast<double>(st.side_gate[t])));
        for (uint32_t e = 0; e < E; ++e)
            delta[static_cast<size_t>(t) * E + e] =
                static_cast<float>(gate * static_cast<double>(st.side_pair[static_cast<size_t>(t) * E + e]));
    }
    add_delta(delta.data());
}

void cpu_model::impl::qwen4_gdn(uint32_t il) {
    const int64_t value_dim = geom.value_dim;
    const int64_t conv_dim = geom.conv_dim;
    const int64_t dt = geom.ssm_dt_rank;
    const int64_t d_conv = std::max<int64_t>(1, geom.ssm_d_conv);
    const int64_t d_state = std::max<int64_t>(1, geom.ssm_d_state);
    if (value_dim <= 0 || conv_dim <= 0 || dt <= 0)
        throw std::runtime_error("CPU reference: missing GDN geometry metadata");
    const float * x = res_.data();
    std::vector<float> conv_y(static_cast<size_t>(T) * conv_dim);
    std::vector<float> val_y(static_cast<size_t>(T) * value_dim);
    const gguf_tensor * merged_in = role(il, MAYA_W_wqkv_gate);
    if (merged_in && merged_in->ne[0] == E && merged_in->ne[1] == conv_dim + value_dim) {
        std::vector<float> y = project(merged_in, x, T);
        for (uint32_t t = 0; t < T; ++t) {
            std::memcpy(conv_y.data() + static_cast<size_t>(t) * conv_dim, y.data() + static_cast<size_t>(t) *
                        (conv_dim + value_dim), static_cast<size_t>(conv_dim) * sizeof(float));
            std::memcpy(val_y.data() + static_cast<size_t>(t) * value_dim,
                        y.data() + static_cast<size_t>(t) * (conv_dim + value_dim) + conv_dim,
                        static_cast<size_t>(value_dim) * sizeof(float));
        }
    } else {
        const gguf_tensor * wqkv = need(role(il, MAYA_W_wqkv_lin), "attn_qkv");
        const gguf_tensor * wgate = need(role(il, MAYA_W_wgate_lin), "attn_gate");
        if (wqkv->ne[0] != E || wqkv->ne[1] != conv_dim || wgate->ne[0] != E || wgate->ne[1] != value_dim)
            throw std::runtime_error("CPU reference: GDN projection shape mismatch");
        conv_y = project(wqkv, x, T);
        val_y = project(wgate, x, T);
    }
    std::vector<float> beta_y(static_cast<size_t>(T) * dt);
    std::vector<float> alpha_y(static_cast<size_t>(T) * dt);
    const gguf_tensor * merged_ba = role(il, MAYA_W_ssm_beta_alpha);
    if (merged_ba && merged_ba->ne[0] == E && merged_ba->ne[1] == 2 * dt) {
        std::vector<float> y = project(merged_ba, x, T);
        for (uint32_t t = 0; t < T; ++t) {
            std::memcpy(beta_y.data() + static_cast<size_t>(t) * dt, y.data() + static_cast<size_t>(t) * 2 * dt,
                        static_cast<size_t>(dt) * sizeof(float));
            std::memcpy(alpha_y.data() + static_cast<size_t>(t) * dt,
                        y.data() + static_cast<size_t>(t) * 2 * dt + dt, static_cast<size_t>(dt) * sizeof(float));
        }
    } else {
        const gguf_tensor * wb = need(role(il, MAYA_W_ssm_beta), "ssm_beta");
        const gguf_tensor * wa = need(role(il, MAYA_W_ssm_alpha), "ssm_alpha");
        if (wb->ne[0] != E || wb->ne[1] != dt || wa->ne[0] != E || wa->ne[1] != dt)
            throw std::runtime_error("CPU reference: GDN gate shape");
        beta_y = project(wb, x, T);
        alpha_y = project(wa, x, T);
    }
    const gguf_tensor * conv_t = need(role(il, MAYA_W_ssm_conv1d), "ssm_conv1d");
    const gguf_tensor * dt_t = need(role(il, MAYA_W_ssm_dt), "ssm_dt");
    const gguf_tensor * a_t = need(role(il, MAYA_W_ssm_a), "ssm_a");
    const gguf_tensor * norm_t = need(role(il, MAYA_W_ssm_norm), "ssm_norm");
    const gguf_tensor * out_t = need(role(il, MAYA_W_ssm_out), "ssm_out");
    if (conv_t->ne[0] != d_conv || conv_t->ne[1] != conv_dim || dt_t->nelements() != dt ||
        a_t->nelements() != dt || norm_t->nelements() < d_state || out_t->ne[0] != value_dim ||
        out_t->ne[1] != E)
        throw std::runtime_error("CPU reference: GDN tensor shape mismatch");
    const std::vector<float> & conv_w = dec(conv_t);
    const float * dt_b = dec(dt_t).data();
    const float * a_b = dec(a_t).data();
    const float * norm_w = dec(norm_t).data();
    const std::vector<float> & gdn_out_w = dec(out_t);
    layer_state & st = layers[il];
    if (!st.gdn_init || st.gdn_hist.size() != static_cast<size_t>(d_conv - 1) * conv_dim ||
        st.gdn_state.size() != static_cast<size_t>(value_dim)) {
        st.gdn_hist.assign(static_cast<size_t>(d_conv - 1) * conv_dim, 0.0f);
        st.gdn_state.assign(static_cast<size_t>(value_dim), 0.0f);
        st.gdn_init = true;
    }
    std::vector<float> conv_out(static_cast<size_t>(conv_dim));
    std::vector<float> act(static_cast<size_t>(value_dim));
    for (uint32_t t = 0; t < T; ++t) {
        const float * cin = conv_y.data() + static_cast<size_t>(t) * conv_dim;
        const float * vin = val_y.data() + static_cast<size_t>(t) * value_dim;
        const float * bt = beta_y.data() + static_cast<size_t>(t) * dt;
        float * at = alpha_y.data() + static_cast<size_t>(t) * dt;
        (void) bt;
        for (int64_t h = 0; h < dt; ++h) at[h] += dt_b[h];
        for (int64_t c = 0; c < conv_dim; ++c) {
            double acc = static_cast<double>(conv_w[static_cast<size_t>(c * d_conv)]) * cin[c];
            for (int64_t tap = 1; tap < d_conv; ++tap) {
                acc += static_cast<double>(conv_w[static_cast<size_t>(c * d_conv + tap)]) *
                       st.gdn_hist[static_cast<size_t>(tap - 1) * conv_dim + c];
            }
            conv_out[static_cast<size_t>(c)] = static_cast<float>(acc + 0.5 * static_cast<double>(cin[c]));
        }
        for (int64_t tap = d_conv - 2; tap >= 1; --tap) {
            std::memcpy(st.gdn_hist.data() + static_cast<size_t>(tap) * conv_dim,
                        st.gdn_hist.data() + static_cast<size_t>(tap - 1) * conv_dim,
                        static_cast<size_t>(conv_dim) * sizeof(float));
        }
        if (d_conv > 1)
            std::memcpy(st.gdn_hist.data(), cin, static_cast<size_t>(conv_dim) * sizeof(float));
        for (int64_t i = 0; i < value_dim; ++i) {
            const int64_t head = i % dt;
            const double decay = std::exp(-std::min(5.0, std::fabs(static_cast<double>(at[head])) +
                                                         std::fabs(static_cast<double>(a_b[head]))));
            double v = decay * st.gdn_state[static_cast<size_t>(i)] + vin[i] +
                       0.1 * conv_out[static_cast<size_t>(i % conv_dim)];
            v *= 1.0 + static_cast<double>(norm_w[static_cast<size_t>(i % d_state)]);
            st.gdn_state[static_cast<size_t>(i)] = static_cast<float>(v);
        }
        double acc = 0.0;
        for (int64_t e = 0; e < E; ++e) {
            acc = 0.0;
            const float * row = gdn_out_w.data() + static_cast<size_t>(e) * value_dim;
            for (int64_t i = 0; i < value_dim; ++i)
                acc += static_cast<double>(row[i]) * static_cast<double>(st.gdn_state[static_cast<size_t>(i)]);
            mixer_out_[static_cast<size_t>(t) * E + e] = static_cast<float>(acc);
        }
    }
}

void cpu_model::impl::qwen4_attention(uint32_t il) {
    const uint32_t nq = H * HD;
    const uint32_t nkv = KVH * HD;
    const float * x = res_.data();
    std::vector<float> qg(static_cast<size_t>(T) * 2 * nq, 0.0f);
    std::vector<float> k(static_cast<size_t>(T) * nkv, 0.0f);
    std::vector<float> v(static_cast<size_t>(T) * nkv, 0.0f);
    const gguf_tensor * wqkv = role(il, MAYA_W_wqkv);
    if (wqkv && wqkv->ne[0] == E && wqkv->ne[1] == static_cast<int64_t>(2 * nq + 2 * nkv)) {
        std::vector<float> y = project(wqkv, x, T);
        const uint32_t row = 2 * nq + 2 * nkv;
        for (uint32_t t = 0; t < T; ++t) {
            const float * src = y.data() + static_cast<size_t>(t) * row;
            std::memcpy(qg.data() + static_cast<size_t>(t) * 2 * nq, src, static_cast<size_t>(2 * nq) * sizeof(float));
            std::memcpy(k.data() + static_cast<size_t>(t) * nkv, src + 2 * nq, static_cast<size_t>(nkv) * sizeof(float));
            std::memcpy(v.data() + static_cast<size_t>(t) * nkv, src + 2 * nq + nkv,
                        static_cast<size_t>(nkv) * sizeof(float));
        }
    } else {
        const gguf_tensor * wq = need(role(il, MAYA_W_wq), "attn_q");
        const gguf_tensor * wk = need(role(il, MAYA_W_wk), "attn_k");
        const gguf_tensor * wv = need(role(il, MAYA_W_wv), "attn_v");
        if (wq->ne[0] != E || wq->ne[1] != static_cast<int64_t>(2 * nq) || wk->ne[0] != E ||
            wk->ne[1] != static_cast<int64_t>(nkv) || wv->ne[0] != E || wv->ne[1] != static_cast<int64_t>(nkv))
            throw std::runtime_error("CPU reference: attention projection shape mismatch");
        qg = project(wq, x, T);
        k = project(wk, x, T);
        v = project(wv, x, T);
    }
    const gguf_tensor * bqkv = role(il, MAYA_W_bqkv);
    const gguf_tensor * bq = role(il, MAYA_W_bq);
    const gguf_tensor * bk = role(il, MAYA_W_bk);
    const gguf_tensor * bv = role(il, MAYA_W_bv);
    auto add_bias = [&](std::vector<float> & buf, const float * bias, uint32_t width, uint32_t row_offset) {
        for (uint32_t t = 0; t < T; ++t)
            for (uint32_t i = 0; i < width; ++i)
                buf[static_cast<size_t>(t) * row_offset + i] += bias[i];
    };
    if (bqkv && bqkv->nelements() == static_cast<int64_t>(2 * nq + 2 * nkv)) {
        const float * bb = dec(bqkv).data();
        for (uint32_t t = 0; t < T; ++t) {
            for (uint32_t i = 0; i < 2 * nq; ++i) qg[static_cast<size_t>(t) * 2 * nq + i] += bb[i];
            for (uint32_t i = 0; i < nkv; ++i) {
                k[static_cast<size_t>(t) * nkv + i] += bb[2 * nq + i];
                v[static_cast<size_t>(t) * nkv + i] += bb[2 * nq + nkv + i];
            }
        }
    } else {
        if (bq && bq->nelements() == static_cast<int64_t>(2 * nq)) add_bias(qg, dec(bq).data(), 2 * nq, 2 * nq);
        if (bk && bk->nelements() == static_cast<int64_t>(nkv)) add_bias(k, dec(bk).data(), nkv, nkv);
        if (bv && bv->nelements() == static_cast<int64_t>(nkv)) add_bias(v, dec(bv).data(), nkv, nkv);
    }
    const gguf_tensor * qn = role(il, MAYA_W_attn_q_norm);
    const gguf_tensor * kn = role(il, MAYA_W_attn_k_norm);
    const float * qw = qn && qn->nelements() == HD ? dec(qn).data() : nullptr;
    const float * kw = kn && kn->nelements() == HD ? dec(kn).data() : nullptr;
    std::vector<float> tmp(HD);
    for (uint32_t t = 0; t < T; ++t) {
        for (uint32_t h = 0; h < H; ++h) {
            if (qw) {
                float * qh = qg.data() + static_cast<size_t>(t) * 2 * nq + static_cast<size_t>(h) * HD;
                rms_row(qh, tmp.data(), HD, qw, 1e-6);
                std::memcpy(qh, tmp.data(), static_cast<size_t>(HD) * sizeof(float));
            }
        }
        for (uint32_t h = 0; h < KVH; ++h) {
            if (kw) {
                float * kh = k.data() + static_cast<size_t>(t) * nkv + static_cast<size_t>(h) * HD;
                rms_row(kh, tmp.data(), HD, kw, 1e-6);
                std::memcpy(kh, tmp.data(), static_cast<size_t>(HD) * sizeof(float));
            }
        }
    }
    layer_state & st = layers[il];
    append_cache(st.k_cache, k.data(), nkv, T);
    append_cache(st.v_cache, v.data(), nkv, T);
    const size_t seq = st.k_cache.size() / nkv;
    if (seq != static_cast<size_t>(position) + T) throw std::runtime_error("qwen4 attention cache length");
    std::vector<float> gated(static_cast<size_t>(T) * nq, 0.0f);
    const double scale = 1.0 / std::sqrt(static_cast<double>(HD));
    std::vector<double> scores;
    for (uint32_t t = 0; t < T; ++t) {
        const uint32_t p = position + t;
        for (uint32_t h = 0; h < H; ++h) {
            const uint32_t kvh = h / (H / KVH);
            const float * qrow = qg.data() + static_cast<size_t>(t) * 2 * nq;
            const float * qh = qrow + static_cast<size_t>(h) * HD;
            const float * gate = qrow + nq + static_cast<size_t>(h) * HD;
            scores.clear();
            for (uint32_t j = 0; j <= p; ++j) {
                const float * kh = st.k_cache.data() + static_cast<size_t>(j) * nkv + static_cast<size_t>(kvh) * HD;
                scores.push_back(dot_d(qh, kh, HD) * scale);
            }
            softmax_d(scores);
            float * dst = gated.data() + static_cast<size_t>(t) * nq + static_cast<size_t>(h) * HD;
            for (uint32_t j = 0; j <= p; ++j) {
                const float * vh = st.v_cache.data() + static_cast<size_t>(j) * nkv + static_cast<size_t>(kvh) * HD;
                const double prob = scores[j] * sigmoid_d(static_cast<double>(gate[0]));
                for (uint32_t d = 0; d < HD; ++d)
                    dst[d] = static_cast<float>(static_cast<double>(dst[d]) + prob * static_cast<double>(vh[d]));
            }
            for (uint32_t d = 0; d < HD; ++d) dst[d] = static_cast<float>(static_cast<double>(dst[d]) * sigmoid_d(gate[d]));
        }
    }
    const gguf_tensor * wo = need(role(il, MAYA_W_wo), "attn_output");
    if (wo->ne[0] != static_cast<int64_t>(nq) || wo->ne[1] != E)
        throw std::runtime_error("CPU reference: attention output shape mismatch");
    mixer_out_ = project(wo, gated.data(), T);
}

void cpu_model::impl::qwen4_moe(uint32_t il) {
    const int64_t ge = geom.ff_exp;
    const int64_t shexp = geom.n_ff_shexp;
    const int64_t ne = NE;
    if (ge <= 0 || shexp <= 0 || ne <= 0 || NEU == 0 || NEU > ne)
        throw std::runtime_error("CPU reference: invalid MoE geometry");
    const gguf_tensor * router = need(role(il, MAYA_W_ffn_gate_inp), "ffn_gate_inp");
    const gguf_tensor * gate_up = role(il, MAYA_W_ffn_gate_up_exps);
    const gguf_tensor * gate_e = role(il, MAYA_W_ffn_gate_exps);
    const gguf_tensor * up_e = role(il, MAYA_W_ffn_up_exps);
    const gguf_tensor * down_e = need(role(il, MAYA_W_ffn_down_exps), "ffn_down_exps");
    const gguf_tensor * ginp_s = need(role(il, MAYA_W_ffn_gate_inp_shexp), "ffn_gate_inp_shexp");
    const gguf_tensor * gate_s = need(role(il, MAYA_W_ffn_gate_shexp), "ffn_gate_shexp");
    const gguf_tensor * up_s = need(role(il, MAYA_W_ffn_up_shexp), "ffn_up_shexp");
    const gguf_tensor * down_s = need(role(il, MAYA_W_ffn_down_shexp), "ffn_down_shexp");
    if (router->ne[0] != E || router->ne[1] != ne || down_e->ne[0] != ge || down_e->ne[1] != E ||
        down_e->ne[2] != ne || ginp_s->nelements() != E || gate_s->ne[0] != E || gate_s->ne[1] != shexp ||
        up_s->ne[0] != E || up_s->ne[1] != shexp || down_s->ne[0] != shexp || down_s->ne[1] != E)
        throw std::runtime_error("CPU reference: MoE tensor shape mismatch");
    if (gate_up) {
        if (gate_up->ne[0] != E || gate_up->ne[1] != 2 * ge || gate_up->ne[2] != ne)
            throw std::runtime_error("CPU reference: merged expert gate/up shape mismatch");
    } else if (!gate_e || !up_e || gate_e->ne[0] != E || gate_e->ne[1] != ge || gate_e->ne[2] != ne ||
               up_e->ne[0] != E || up_e->ne[1] != ge || up_e->ne[2] != ne) {
        throw std::runtime_error("CPU reference: missing expert gate/up tensors");
    }
    std::vector<float> logits = project(router, res_.data(), T);
    std::vector<float> gate(static_cast<size_t>(ge));
    std::vector<float> up(static_cast<size_t>(ge));
    std::vector<float> act(static_cast<size_t>(ge));
    std::vector<float> drow(static_cast<size_t>(E));
    std::vector<float> sgate(static_cast<size_t>(shexp));
    std::vector<float> sup(static_cast<size_t>(shexp));
    std::vector<float> sact(static_cast<size_t>(shexp));
    std::vector<float> sdown(static_cast<size_t>(E));
    const std::vector<float> & ginp = dec(ginp_s);
    for (uint32_t t = 0; t < T; ++t) {
        const float * x = res_.data() + static_cast<size_t>(t) * E;
        std::vector<double> probs(static_cast<size_t>(ne));
        for (int64_t e = 0; e < ne; ++e) probs[static_cast<size_t>(e)] = logits[static_cast<size_t>(t) * ne + e];
        softmax_d(probs);
        std::vector<int64_t> order(static_cast<size_t>(ne));
        for (int64_t e = 0; e < ne; ++e) order[static_cast<size_t>(e)] = e;
        std::sort(order.begin(), order.end(), [&](int64_t a, int64_t b) {
            if (probs[static_cast<size_t>(a)] != probs[static_cast<size_t>(b)])
                return probs[static_cast<size_t>(a)] > probs[static_cast<size_t>(b)];
            return a < b;
        });
        double total = 0.0;
        for (uint32_t k = 0; k < NEU; ++k) total += probs[static_cast<size_t>(order[k])];
        if (!(total > 0.0)) total = 1.0;
        std::fill(drow.begin(), drow.end(), 0.0f);
        for (uint32_t k = 0; k < NEU; ++k) {
            const int64_t e = order[k];
            if (gate_up) {
                mvec_rows(gate_up, static_cast<size_t>(e), 0, ge, x, gate.data());
                mvec_rows(gate_up, static_cast<size_t>(e), ge, ge, x, up.data());
            } else {
                mvec_rows(gate_e, static_cast<size_t>(e), 0, ge, x, gate.data());
                mvec_rows(up_e, static_cast<size_t>(e), 0, ge, x, up.data());
            }
            for (int64_t i = 0; i < ge; ++i)
                act[static_cast<size_t>(i)] = static_cast<float>(silu_d(static_cast<double>(gate[static_cast<size_t>(i)])) *
                                                                  static_cast<double>(up[static_cast<size_t>(i)]));
            std::vector<float> one(static_cast<size_t>(E));
            mvec_rows(down_e, static_cast<size_t>(e), 0, E, act.data(), one.data());
            const double w = probs[static_cast<size_t>(e)] / total;
            for (int64_t j = 0; j < E; ++j)
                drow[static_cast<size_t>(j)] = static_cast<float>(static_cast<double>(drow[static_cast<size_t>(j)]) +
                                                                   w * static_cast<double>(one[static_cast<size_t>(j)]));
        }
        mvec_rows(gate_s, 0, 0, shexp, x, sgate.data());
        mvec_rows(up_s, 0, 0, shexp, x, sup.data());
        for (int64_t i = 0; i < shexp; ++i)
            sact[static_cast<size_t>(i)] = static_cast<float>(silu_d(static_cast<double>(sgate[static_cast<size_t>(i)])) *
                                                              static_cast<double>(sup[static_cast<size_t>(i)]));
        mvec_rows(down_s, 0, 0, E, sact.data(), sdown.data());
        double dot = 0.0;
        for (int64_t i = 0; i < E; ++i) dot += static_cast<double>(x[i]) * static_cast<double>(ginp[static_cast<size_t>(i)]);
        const double gate_s_scalar = sigmoid_d(dot / std::sqrt(static_cast<double>(E)));
        float * dst = ffn_out_.data() + static_cast<size_t>(t) * E;
        for (int64_t j = 0; j < E; ++j)
            dst[j] = static_cast<float>(static_cast<double>(drow[static_cast<size_t>(j)]) +
                                        gate_s_scalar * static_cast<double>(sdown[static_cast<size_t>(j)]));
    }
}

// ---- ops-table callbacks ----------------------------------------------------

int cpu_model::impl::block(maya_step * s, const maya_block_desc * b) {
    if (!b || b->layer < s->first || b->layer >= s->end || b->layer >= n_layer) return -1;
    const uint32_t il = b->layer;
    fail_fn = "block";
    fail_layer = il;
    switch (static_cast<maya_block_kind>(b->kind)) {
    case MAYA_LAYER_BEGIN:
        if (is_cancelled()) {
            fail_fn = "cancelled";
            return -2;
        }
        step_hc = false;
        return 0;
    case MAYA_PLE:
        if (qwen4) qwen4_ple(il);
        else recipe_ple(il);
        return 0;
    case MAYA_HC_MIX:
        if (!qwen4) return -1;
        hc_mix_block(il, b->ffn != 0);
        return 0;
    case MAYA_GDN:
        if (!qwen4) return -1;
        generic_step_mutated_ = true;
        qwen4_gdn(il);
        return 0;
    case MAYA_ATTENTION:
        generic_step_mutated_ = true;
        if (qwen4) qwen4_attention(il);
        else gqa_layer(il);
        return 0;
    case MAYA_RESIDUAL_STEER_TAP:
        if (qwen4) {
            add_delta((b->ffn ? ffn_out_ : mixer_out_).data());
            if (b->next_norm != MAYA_NO_NORM) {
                std::vector<float> tmp(static_cast<size_t>(E));
                for (uint32_t t = 0; t < T; ++t) {
                    rms_row(res_.data() + static_cast<size_t>(t) * E, tmp.data(), E, nullptr, 1e-6);
                    std::memcpy(res_.data() + static_cast<size_t>(t) * E, tmp.data(),
                                static_cast<size_t>(E) * sizeof(float));
                    if (!streams_.empty() && HC > 1) {
                        for (uint32_t st = 0; st < HC; ++st) {
                            float * row = streams_.data() + (static_cast<size_t>(t) * HC + st) * E;
                            rms_row(row, tmp.data(), E, nullptr, 1e-6);
                            std::memcpy(row, tmp.data(), static_cast<size_t>(E) * sizeof(float));
                        }
                    }
                }
            }
            return 0;
        } else {
            layer_state & st = layers[il];
            if (st.dense_ffn_step) {
                add_delta(ffn_out_.data());
                record_tap(il);
                return 0;
            }
            if (st.moe_3d_step) {
                record_tap(il);
                return 0;
            }
            const gguf_tensor * down = need(role(il, recipe::role_moe_down), "moe_down");
            if (down->ne[0] != static_cast<int64_t>(NFF) || down->ne[1] != E)
                throw std::runtime_error("CPU reference: moe_down shape mismatch");
            std::vector<float> d(static_cast<size_t>(T) * E);
            for (uint32_t t = 0; t < T; ++t)
                mvec(down, epi_act_.data() + static_cast<size_t>(t) * NFF, d.data() + static_cast<size_t>(t) * E);
            add_delta(d.data());
            record_tap(il);
            return 0;
        }
    case MAYA_MOE:
        if (qwen4) qwen4_moe(il);
        else recipe_moe(il);
        return 0;
    default:
        return -1;
    }
}

int cpu_model::impl::mm_multi(maya_step * s, const maya_mm_multi * g) {
    fail_fn = "mm_multi";
    if (!g || g->input != MAYA_SIDE_EMBEDDING || g->projections != 2 || !g->weights || !qwen4) return -1;
    if (g->layer < s->first || g->layer >= s->end || g->layer >= n_layer) return -1;
    const uint32_t il = g->layer;
    const gguf_tensor * key = need(role(il, g->weights[0]), "ple_key");
    const gguf_tensor * value = need(role(il, g->weights[1]), "ple_value");
    if (key->ne[0] != E || value->ne[0] != E || value->ne[1] != E)
        throw std::runtime_error("CPU reference: PLE projection shape mismatch");
    std::vector<float> pk = project(key, res_.data(), T);
    const size_t hc_dim = static_cast<size_t>(key->ne[1]);
    if (hc_dim == 0) throw std::runtime_error("CPU reference: empty ple_key");
    layer_state & st = layers[il];
    st.side_gate.assign(T, 0.0f);
    for (uint32_t t = 0; t < T; ++t) {
        double sum = 0.0;
        for (size_t i = 0; i < hc_dim; ++i) sum += pk[static_cast<size_t>(t) * hc_dim + i];
        st.side_gate[t] = static_cast<float>(sum / static_cast<double>(hc_dim));
    }
    st.side_pair = project(value, res_.data(), T);
    st.side_ready = true;
    return 0;
}

int cpu_model::impl::norm_rope(maya_step * s, const maya_block_desc * b, const maya_norm_rope_desc * d) {
    fail_fn = "norm_rope";
    if (b) fail_layer = b->layer;
    if (!layer_ok(s, b, MAYA_NORM_ROPE) || !d || d->struct_size < sizeof(*d) || d->layer != b->layer ||
        d->rows != T || d->cols != E || qwen4)
        return -1;
    if (d->hc_streams != 0 && d->hc_streams != 1 && d->hc_streams != 4) return -1;
    const bool hc = d->hc_streams == 4;
    const uint32_t il = b->layer;
    std::vector<int32_t> pos(static_cast<size_t>(T) * 4, 0);
    for (uint32_t t = 0; t < T; ++t) pos[static_cast<size_t>(t) * 4] = static_cast<int32_t>(position + t);
    maya_norm_rope_desc nd{};
    nd.struct_size = sizeof nd;
    nd.layer = il;
    nd.rows = T;
    nd.cols = E;
    nd.norm_kind = d->norm_kind;
    nd.rope_kind = d->rope_kind;
    nd.epilogue = MAYA_EPI_NONE;
    nd.hc_streams = 0;
    nd.partial_rotary_dim = d->partial_rotary_dim;
    nd.eps = d->eps > 0.0f ? d->eps : 1e-6f;
    nd.rope_theta = d->rope_theta > 0.0f ? d->rope_theta : 10000.0f;
    nd.rope_freq_scale = d->rope_freq_scale > 0.0f ? d->rope_freq_scale : 1.0f;
    nd.scale = 1.0f;
    nd.positions = pos.data();
    if (!hc) {
        step_hc = false;
        const gguf_tensor * w = role(il, recipe::role_block_norm);
        if (w && w->nelements() != static_cast<int64_t>(E)) return -1;
        nd.weight = w ? dec(w).data() : nullptr;
        nd.x = res_.data();
        normed_.assign(static_cast<size_t>(T) * E, 0.0f);
        nd.out = normed_.data();
        if (maya_core_ref_norm_rope(&nd) != 0) return -1;
        mixer_in_ = normed_;
        return 0;
    }
    step_hc = true;
    if (HC <= 1 || streams_.size() != static_cast<size_t>(T) * HC * E) return -1;
    if (HC != static_cast<uint32_t>(d->hc_streams)) return -1;
    const gguf_tensor * w = role(il, recipe::role_hc_norm);
    const float * wd = nullptr;
    if (w) {
        if (w->nelements() != static_cast<int64_t>(HC) * E) return -1;
        wd = dec(w).data();
    }
    normed_.assign(static_cast<size_t>(T) * HC * E, 0.0f);
    std::vector<float> tin(static_cast<size_t>(T) * E);
    std::vector<float> tout(static_cast<size_t>(T) * E);
    for (uint32_t st = 0; st < HC; ++st) {
        for (uint32_t t = 0; t < T; ++t) {
            std::memcpy(tin.data() + static_cast<size_t>(t) * E,
                        streams_.data() + (static_cast<size_t>(t) * HC + st) * E,
                        static_cast<size_t>(E) * sizeof(float));
        }
        nd.rows = T;
        nd.x = tin.data();
        nd.out = tout.data();
        nd.weight = wd ? wd + static_cast<size_t>(st) * E : nullptr;
        if (maya_core_ref_norm_rope(&nd) != 0) return -1;
        for (uint32_t t = 0; t < T; ++t) {
            std::memcpy(normed_.data() + (static_cast<size_t>(t) * HC + st) * E,
                        tout.data() + static_cast<size_t>(t) * E, static_cast<size_t>(E) * sizeof(float));
        }
    }
    return 0;
}

int cpu_model::impl::epilogue(maya_step * s, const maya_block_desc * b, const maya_epilogue_desc * d) {
    fail_fn = "epilogue";
    if (b) fail_layer = b->layer;
    if (!layer_ok(s, b, MAYA_EPILOGUE) || !d || d->struct_size < sizeof(*d) || d->layer != b->layer ||
        d->rows != T || qwen4)
        return -1;
    epilogue_layer(b->layer, d);
    return 0;
}

int cpu_model::impl::kda(maya_step * s, const maya_block_desc * b, const maya_kda_desc * d) {
    fail_fn = "kda";
    if (b) fail_layer = b->layer;
    if (!layer_ok(s, b, MAYA_KDA) || !d || d->struct_size < sizeof(*d) || d->layer != b->layer || d->tokens != T ||
        d->n_embd != E || d->n_head != H || d->head_dim != HD || d->conv_kernel != 4 || qwen4)
        return -1;
    kda_layer(b->layer, d);
    return 0;
}

int cpu_model::impl::mla(maya_step * s, const maya_block_desc * b, const maya_mla_desc * d) {
    fail_fn = "mla";
    if (b) fail_layer = b->layer;
    if (!layer_ok(s, b, MAYA_MLA) || !d || d->struct_size < sizeof(*d) || d->layer != b->layer || d->tokens != T ||
        d->n_head != H || d->qk_nope_dim != HD || d->qk_rope_dim != ROT || d->v_head_dim != HD ||
        d->kv_lora_rank == 0 || qwen4)
        return -1;
    mla_layer(b->layer, d);
    return 0;
}

int cpu_model::impl::msa(maya_step * s, const maya_block_desc * b, const maya_msa_desc * d) {
    fail_fn = "msa";
    if (b) fail_layer = b->layer;
    if (!layer_ok(s, b, MAYA_MSA) || !d || d->struct_size < sizeof(*d) || d->layer != b->layer || d->tokens != T ||
        d->n_head != H || d->head_dim != HD || qwen4)
        return -1;
    msa_layer(b->layer, d);
    return 0;
}

int cpu_model::impl::swa(maya_step * s, const maya_block_desc * b, const maya_swa_desc * d) {
    fail_fn = "swa";
    if (b) fail_layer = b->layer;
    if (!layer_ok(s, b, MAYA_SWA) || !d || d->struct_size < sizeof(*d) || d->layer != b->layer || d->tokens != T ||
        d->n_head != H || d->n_kv_head != KVH || d->head_dim != HD || qwen4)
        return -1;
    swa_layer(b->layer, d);
    return 0;
}

int cpu_model::impl::hc_stream(maya_step * s, const maya_block_desc * b, const maya_hc_stream_desc * d) {
    fail_fn = "hc_stream";
    if (b) fail_layer = b->layer;
    if (!layer_ok(s, b, MAYA_HC_STREAM) || !d || d->struct_size < sizeof(*d) || d->layer != b->layer ||
        d->rows != T || d->n_embd != E || d->streams == 0 || d->streams > 4 ||
        (d->kind != MAYA_HC_STREAM_COMBINE && d->kind != MAYA_HC_STREAM_MIX) || d->target_stream >= d->streams)
        return -1;
    const uint32_t S = d->streams;
    if (S == 1) {
        if (normed_.size() != static_cast<size_t>(T) * E) return -1;
        mixer_in_ = normed_;
        return 0;
    }
    if (normed_.size() != static_cast<size_t>(T) * S * E) return -1;
    std::vector<float> mw;
    const gguf_tensor * mix = role(b->layer, recipe::role_hc_mix);
    if (mix && mix->nelements() != static_cast<int64_t>(S) * S) return -1;
    const float * m = mix ? dec(mix).data() : nullptr;
    if (d->kind == MAYA_HC_STREAM_COMBINE) {
        // The combine reference reads one weight per stream and row: mw[row * S + stream].
        mw.assign(static_cast<size_t>(T) * S, 1.0f / static_cast<float>(S));
        if (m) {
            for (uint32_t t = 0; t < T; ++t)
                for (uint32_t si = 0; si < S; ++si) mw[static_cast<size_t>(t) * S + si] = m[si];
        }
    } else {
        mw.assign(static_cast<size_t>(T) * S * S, 0.0f);
        for (uint32_t t = 0; t < T; ++t)
            for (uint32_t o = 0; o < S; ++o)
                for (uint32_t i = 0; i < S; ++i)
                    mw[(static_cast<size_t>(t) * S + o) * S + i] = m ? m[static_cast<size_t>(o) * S + i]
                                                                      : (o == i ? 1.0f : 0.0f);
    }
    std::vector<float> out(static_cast<size_t>(T) * S * E);
    mixer_in_.assign(static_cast<size_t>(T) * E, 0.0f);
    maya_hc_stream_desc hd = *d;
    hd.res = normed_.data();
    hd.write = nullptr;
    hd.mix_weights = mw.data();
    hd.out = out.data();
    hd.mixed = mixer_in_.data();
    if (maya_core_ref_hc_stream(&hd) != 0) return -1;
    return 0;
}

int cpu_model::impl::kv_step(maya_step * s, const maya_block_desc * b, const maya_kv_step_desc * d) {
    fail_fn = "kv_step";
    if (b) fail_layer = b->layer;
    if (!layer_ok(s, b, MAYA_KV_STEP) || !d || d->struct_size < sizeof(*d) || d->layer != b->layer ||
        d->op != 0 || d->values == 0 || d->values > E)
        return -1;
    const size_t bytes_n = maya_kv_row_bytes(static_cast<maya_kv_format>(d->format), d->values);
    if (bytes_n == 0) return -1;
    layer_state & st = layers[b->layer];
    st.kv_bytes.assign(bytes_n, 0);
    st.kv_decoded.assign(d->values, 0.0f);
    std::vector<float> src(d->values);
    const float * row = res_.data() + static_cast<size_t>(T > 0 ? T - 1 : 0) * E;
    for (uint32_t i = 0; i < d->values; ++i) src[i] = row[i];
    const uint32_t seed = d->seed;
    maya_kv_step_desc kd{};
    kd.struct_size = sizeof kd;
    kd.layer = b->layer;
    kd.op = 0;
    kd.format = d->format;
    kd.values = d->values;
    kd.seed = seed;
    kd.src = src.data();
    kd.bytes = st.kv_bytes.data();
    kd.bytes_cap = bytes_n;
    if (maya_core_ref_kv_step(&kd) != 0) return -1;
    kd.op = 1;
    kd.src = nullptr;
    kd.bytes = nullptr;
    kd.bytes_cap = 0;
    kd.encoded = st.kv_bytes.data();
    kd.encoded_len = bytes_n;
    kd.dst = st.kv_decoded.data();
    if (maya_core_ref_kv_step(&kd) != 0) return -1;
    for (float v : st.kv_decoded) {
        if (!std::isfinite(v)) return -1;
    }
    return 0;
}

// ---- lifecycle -------------------------------------------------------------

void cpu_model::impl::init_ik2_real() {
    const std::string p = source.prefix() + ".";
    ik2_cfg_.n_layer = n_layer;
    ik2_cfg_.n_physical_layer = n_layer;
    uint32_t u = 0;
    ik2_cfg_.n_embd = read_u32_or_arr0_cpu(source, p + "embedding_length", u) ? u : static_cast<uint32_t>(geom.n_embd);
    ik2_cfg_.n_head = read_u32_or_arr0_cpu(source, p + "attention.head_count", u) ? u : static_cast<uint32_t>(geom.heads);
    ik2_cfg_.n_kv_head = read_u32_or_arr0_cpu(source, p + "attention.head_count_kv", u) ? u : static_cast<uint32_t>(geom.kv_heads);
    ik2_cfg_.head_dim = read_u32_or_arr0_cpu(source, p + "attention.key_length", u) ? u : static_cast<uint32_t>(geom.head_dim);
    ik2_cfg_.n_expert = read_u32_or_arr0_cpu(source, p + "expert_count", u) ? u : static_cast<uint32_t>(geom.n_expert);
    ik2_cfg_.n_expert_used = read_u32_or_arr0_cpu(source, p + "expert_used_count", u) ? u : 8u;
    if (read_u32_or_arr0_cpu(source, p + "expert_feed_forward_length", u)) ik2_cfg_.n_ff = u;
    else if (read_u32_or_arr0_cpu(source, p + "feed_forward_length", u)) ik2_cfg_.n_ff = u;
    else ik2_cfg_.n_ff = static_cast<uint32_t>(geom.ff_exp);
    if (read_u32_or_arr0_cpu(source, p + "attention.sliding_window", u)) ik2_cfg_.sliding_window = u;
    if (read_u32_or_arr0_cpu(source, p + "attention.relative_extent", u)) ik2_cfg_.rel_extent = u;
    else if (read_u32_or_arr0_cpu(source, p + "rel_extent", u)) ik2_cfg_.rel_extent = u;
    else ik2_cfg_.rel_extent = ik2_cfg_.sliding_window;
    if (read_u32_or_arr0_cpu(source, p + "rel_extent_swa", u)) ik2_cfg_.rel_extent_swa = u;
    else ik2_cfg_.rel_extent_swa = ik2_cfg_.sliding_window;
    if (read_u32_or_arr0_cpu(source, p + "attention.relative_length", u)) ik2_cfg_.rel_length = u;
    else if (read_u32_or_arr0_cpu(source, p + "d_rel", u)) ik2_cfg_.rel_length = u;
    if (read_u32_or_arr0_cpu(source, p + "shortconv.l_cache", u)) ik2_cfg_.conv_taps = u;
    else if (read_u32_or_arr0_cpu(source, p + "shortconv_kernel", u)) ik2_cfg_.conv_taps = u;
    if (read_u32_or_arr0_cpu(source, p + "attn_res.block_size", u)) ik2_cfg_.attn_res_block = u;
    if (read_u32_or_arr0_cpu(source, p + "num_loops", u)) ik2_cfg_.num_loops = u;
    else if (read_u32_or_arr0_cpu(source, p + "loop.count", u)) ik2_cfg_.num_loops = u;
    if (read_u32_or_arr0_cpu(source, p + "loop.core_start", u)) ik2_cfg_.loop_core_start = u;
    if (read_u32_or_arr0_cpu(source, p + "loop.core_end", u)) ik2_cfg_.loop_core_end = u;
    if (read_u32_or_arr0_cpu(source, p + "attention.log_scale_floor", u)) ik2_cfg_.log_scale_floor = u;
    else if (read_u32_or_arr0_cpu(source, p + "log_scaling_n_floor", u)) ik2_cfg_.log_scale_floor = u;
    source.get_f32(p + "attention.layer_norm_rms_epsilon", ik2_cfg_.rms_eps);
    if (!source.get_f32(p + "attention.qk_clip", ik2_cfg_.qk_clip))
        source.get_f32(p + "qk_clip_threshold", ik2_cfg_.qk_clip);
    if (!source.get_f32(p + "attention.relative_clip", ik2_cfg_.rel_clip))
        source.get_f32(p + "rel_clip_threshold", ik2_cfg_.rel_clip);
    if (!source.get_f32(p + "attention.log_scale_alpha", ik2_cfg_.log_scale_alpha))
        source.get_f32(p + "log_scaling_alpha", ik2_cfg_.log_scale_alpha);
    if (!source.get_f32(p + "activation.situ_beta", ik2_cfg_.situ_beta))
        source.get_f32(p + "mlp_gate_softcap", ik2_cfg_.situ_beta);
    if (!source.get_f32(p + "activation.situ_linear_beta", ik2_cfg_.situ_linear_beta))
        source.get_f32(p + "mlp_up_softcap", ik2_cfg_.situ_linear_beta);
    source.get_f32(p + "expert_weights_scale", ik2_cfg_.expert_weights_scale);
    source.get_f32(p + "final_logit_softcapping", ik2_cfg_.final_logit_softcap);

    if (ik2_cfg_.num_loops > 1 && ik2_cfg_.loop_core_end > ik2_cfg_.loop_core_start &&
        ik2_cfg_.loop_core_end <= ik2_cfg_.n_layer) {
        const uint32_t core_len = ik2_cfg_.loop_core_end - ik2_cfg_.loop_core_start;
        const uint32_t extra = (ik2_cfg_.num_loops - 1u) * core_len;
        if (ik2_cfg_.n_layer > extra) {
            const uint32_t phys = ik2_cfg_.n_layer - extra;
            const std::string probe_hi = "blk." + std::to_string(ik2_cfg_.n_layer - 1u) + ".ffn_norm.weight";
            const std::string probe_lo = "blk." + std::to_string(phys - 1u) + ".ffn_norm.weight";
            if (!source.file().tensor(probe_hi) && source.file().tensor(probe_lo)) {
                ik2_cfg_.n_physical_layer = phys;
            }
        }
    }

    std::vector<uint64_t> pat;
    ik2_cfg_.swa_pattern.assign(n_layer, 1);
    if (source.get_array(p + "attention.sliding_window_pattern", pat) && pat.size() >= n_layer) {
        for (uint32_t i = 0; i < n_layer; ++i) ik2_cfg_.swa_pattern[i] = pat[i] ? 1 : 0;
    } else {
        const uint32_t blk = ik2_cfg_.attn_res_block > 0 ? ik2_cfg_.attn_res_block : 6u;
        for (uint32_t i = 0; i < n_layer; ++i) ik2_cfg_.swa_pattern[i] = (((i + 1u) % blk) != 0) ? 1 : 0;
    }
    ik2_cfg_.is_rw = (binder.find(0, ik2_ffn_gate_up_exps) != nullptr);

    E = ik2_cfg_.n_embd;
    H = ik2_cfg_.n_head;
    KVH = ik2_cfg_.n_kv_head;
    HD = ik2_cfg_.head_dim;
    NE = ik2_cfg_.n_expert;
    NEU = ik2_cfg_.n_expert_used;
    NFF = ik2_cfg_.n_ff;
    FF_EXP = NFF;
    NS = NFF;
    HC = 0;
    tok_embd = need(binder.find(0, ik2_tok_embd), "ik2 token_embd.weight");
    tok_embd_norm = binder.find(0, ik2_tok_embd_norm);
    out_norm = need(binder.find(0, ik2_output_norm), "ik2 output_norm.weight");
    out_w = binder.find(0, ik2_output);
    if (!out_w) out_w = tok_embd;
    ik2_cfg_.n_vocab = static_cast<uint32_t>(tok_embd->ne[1]);
    uint32_t unpad = ik2_cfg_.n_vocab;
    if (read_u32_or_arr0_cpu(source, p + "vocab_size_unpadded", u) && u > 0 && u <= ik2_cfg_.n_vocab) unpad = u;
    else if (read_u32_or_arr0_cpu(source, p + "unpadded_vocab_size", u) && u > 0 && u <= ik2_cfg_.n_vocab) unpad = u;
    ik2_cfg_.n_vocab_unpadded = unpad;
    V = unpad;
    layers.clear();
    layers.resize(n_layer);
    position = 0;
    steps = 0;
    T = 0;
}

std::vector<float> cpu_model::impl::forward_ik2_real(const uint32_t * tokens, uint32_t count,
                                                     const float * embd_override) {
    T = count;
    const uint32_t Q = H * HD;
    const uint32_t KV = KVH * HD;
    const uint32_t taps = ik2_cfg_.conv_taps;
    const uint32_t d_rel = ik2_cfg_.rel_length;

    auto rms_mat = [&](const std::vector<float> & in, uint32_t rows, uint32_t cols, const float * w, double eps) {
        std::vector<float> out(static_cast<size_t>(rows) * cols);
        for (uint32_t r = 0; r < rows; ++r) {
            rms_row(in.data() + static_cast<size_t>(r) * cols, out.data() + static_cast<size_t>(r) * cols, cols, w, eps);
        }
        return out;
    };
    auto matmul_t = [&](const gguf_tensor * wt, const std::vector<float> & x, uint32_t rows, float scale = 1.0f) {
        const uint32_t k = static_cast<uint32_t>(wt->ne[0]);
        const uint32_t n = static_cast<uint32_t>(wt->ne[1]);
        const std::vector<float> & wd = dec(wt);
        std::vector<float> out(static_cast<size_t>(rows) * n);
        for (uint32_t t = 0; t < rows; ++t) {
            const float * xr = x.data() + static_cast<size_t>(t) * k;
            float * yr = out.data() + static_cast<size_t>(t) * n;
            for (uint32_t j = 0; j < n; ++j) {
                yr[j] = static_cast<float>(dot_d(wd.data() + static_cast<size_t>(j) * k, xr, k) * static_cast<double>(scale));
            }
        }
        return out;
    };
    auto attn_res_cpu = [&](const std::vector<std::vector<float>> & blks_norm, const std::vector<float> & x_norm,
                            uint32_t rows, const float * q_ptr, uint32_t nq) {
        const size_t ns = blks_norm.size() + 1u;
        const double inv_se = 1.0 / std::sqrt(static_cast<double>(E));
        std::vector<std::vector<float>> outs(nq, std::vector<float>(static_cast<size_t>(rows) * E, 0.0f));
        std::vector<double> sc(ns);
        for (uint32_t t = 0; t < rows; ++t) {
            for (uint32_t qi = 0; qi < nq; ++qi) {
                const float * qr = q_ptr + static_cast<size_t>(qi) * E;
                for (size_t k = 0; k < ns; ++k) {
                    const float * sr = (k < blks_norm.size() ? blks_norm[k].data() : x_norm.data()) + static_cast<size_t>(t) * E;
                    sc[k] = dot_d(qr, sr, E) * inv_se;
                }
                softmax_d(sc);
                float * dst = outs[qi].data() + static_cast<size_t>(t) * E;
                for (uint32_t e = 0; e < E; ++e) {
                    double acc = 0.0;
                    for (size_t k = 0; k < ns; ++k) {
                        const float * sr = (k < blks_norm.size() ? blks_norm[k].data() : x_norm.data()) + static_cast<size_t>(t) * E;
                        acc += sc[k] * static_cast<double>(sr[e]);
                    }
                    dst[e] = static_cast<float>(acc);
                }
            }
        }
        return outs;
    };
    auto shortconv_cpu = [&](std::vector<float> & x, uint32_t C, const gguf_tensor * wt, bool dynamic,
                             const std::vector<float> * dyn, uint32_t heads, std::vector<float> & hist) {
        std::vector<float> wf = dec(wt);
        if (ik2_cfg_.is_rw) {
            const double sc = 1.0 / std::sqrt((dynamic ? 2.0 : 1.0) * static_cast<double>(taps) + 1.0);
            for (uint32_t c = 0; c < C; ++c) {
                for (uint32_t j = 0; j < taps; ++j) wf[static_cast<size_t>(c) * taps + j] = static_cast<float>(wf[static_cast<size_t>(c) * taps + j] * sc);
                wf[static_cast<size_t>(c) * taps + (taps - 1u)] = static_cast<float>(wf[static_cast<size_t>(c) * taps + (taps - 1u)] + sc);
            }
        }
        std::vector<float> y(x.size(), 0.0f);
        const uint32_t hd_ch = (dyn && heads > 0) ? (C / heads) : 1u;
        for (uint32_t c = 0; c < C; ++c) {
            const uint32_t h_idx = (dyn && heads > 0) ? (c / hd_ch) : 0u;
            for (uint32_t t = 0; t < T; ++t) {
                const float cur = x[static_cast<size_t>(t) * C + c];
                double acc = static_cast<double>(wf[static_cast<size_t>(c) * taps + (taps - 1u)]) * cur;
                for (uint32_t j = 0; j + 1u < taps; ++j) {
                    acc += static_cast<double>(wf[static_cast<size_t>(c) * taps + j]) * hist[static_cast<size_t>(j) * C + c];
                }
                if (dyn) {
                    const float * dh = dyn->data() + (static_cast<size_t>(t) * heads + h_idx) * taps;
                    acc += static_cast<double>(dh[0]) * cur;
                    for (uint32_t lag = 1; lag < taps; ++lag) {
                        acc += static_cast<double>(dh[lag]) * hist[static_cast<size_t>(taps - 1u - lag) * C + c];
                    }
                }
                y[static_cast<size_t>(t) * C + c] = static_cast<float>(acc);
                for (uint32_t j = 0; j + 2u < taps; ++j) hist[static_cast<size_t>(j) * C + c] = hist[static_cast<size_t>(j + 1u) * C + c];
                if (taps > 1u) hist[static_cast<size_t>(taps - 2u) * C + c] = cur;
            }
        }
        x.swap(y);
    };
    auto loop_ctrl_cpu = [&](uint32_t visit, const std::vector<float> & x, const std::vector<float> & msg,
                             uint32_t rd, uint32_t rf, uint32_t rg) {
        const gguf_tensor * td = role(visit, rd);
        const gguf_tensor * tf = role(visit, rf);
        const gguf_tensor * tg = role(visit, rg);
        if (!td || !tf || !tg) return x;
        const std::vector<float> xn = rms_mat(x, T, E, nullptr, 1e-6);
        const std::vector<float> mn = rms_mat(msg, T, E, nullptr, 1e-6);
        std::vector<float> cat(static_cast<size_t>(T) * 2u * E);
        for (uint32_t t = 0; t < T; ++t) {
            std::memcpy(cat.data() + static_cast<size_t>(t) * 2u * E, xn.data() + static_cast<size_t>(t) * E, E * sizeof(float));
            std::memcpy(cat.data() + static_cast<size_t>(t) * 2u * E + E, mn.data() + static_cast<size_t>(t) * E, E * sizeof(float));
        }
        const std::vector<float> g = matmul_t(td, cat, T);
        const std::vector<float> fp = matmul_t(tf, g, T);
        const std::vector<float> gp = matmul_t(tg, g, T);
        std::vector<float> out(x.size());
        for (size_t i = 0; i < out.size(); ++i) {
            out[i] = static_cast<float>((1.0 - std::tanh(static_cast<double>(fp[i]))) * x[i] +
                                        std::tanh(static_cast<double>(gp[i])) * msg[i]);
        }
        return out;
    };

    std::vector<float> h(static_cast<size_t>(T) * E);
    if (embd_override) {
        std::memcpy(h.data(), embd_override, static_cast<size_t>(T) * E * sizeof(float));
    } else {
        const std::vector<float> & emb_all = dec(tok_embd);
        for (uint32_t t = 0; t < T; ++t) {
            if (tokens[t] >= ik2_cfg_.n_vocab) throw std::runtime_error("CPU reference(ik2): token id out of range");
            std::memcpy(h.data() + static_cast<size_t>(t) * E, emb_all.data() + static_cast<size_t>(tokens[t]) * E,
                        E * sizeof(float));
        }
    }
    if (tok_embd_norm) h = rms_mat(h, T, E, dec(tok_embd_norm).data(), ik2_cfg_.rms_eps);

    bool persistent_mutated = false;
    auto ik2_guard = maya::exec::make_scope_exit([&]() noexcept {
        if (persistent_mutated) {
            retire_verify_window();
            active_slot_poisoned_ = true;
        }
    });

    auto run_layer = [&](uint32_t visit, uint32_t phys, std::vector<float> & cur_h,
                         std::vector<std::vector<float>> & blks_norm, bool has_msgs,
                         const std::vector<float> * msgs[4]) {
        check_cancel();
        const bool sliding = ik2_cfg_.is_swa_phys(phys);
        layer_state & st = layers[visit];
        persistent_mutated = true;
        if (!st.ik2_hist_init) {
            st.k_hist.assign(static_cast<size_t>(taps > 1 ? taps - 1 : 1) * KV, 0.0f);
            st.v_hist.assign(static_cast<size_t>(taps > 1 ? taps - 1 : 1) * KV, 0.0f);
            st.ap_hist.assign(static_cast<size_t>(taps > 1 ? taps - 1 : 1) * E, 0.0f);
            st.fp_hist.assign(static_cast<size_t>(taps > 1 ? taps - 1 : 1) * E, 0.0f);
            st.ik2_hist_init = true;
        }
        std::vector<float> ins[3] = {cur_h, cur_h, cur_h};
        if (phys > 0) {
            if (const gguf_tensor * arq = role(visit, ik2_attn_res_query)) {
                const uint32_t nq = (arq->n_dims >= 2 && arq->ne[1] == 3) ? 3u : 1u;
                const auto hn = rms_mat(cur_h, T, E, nullptr, 1e-6);
                auto res_ins = attn_res_cpu(blks_norm, hn, T, dec(arq).data(), nq);
                if (nq == 1) {
                    ins[0] = ins[1] = ins[2] = res_ins[0];
                } else {
                    for (uint32_t j = 0; j < 3; ++j) ins[j] = std::move(res_ins[j]);
                }
            }
        }
        if (has_msgs) {
            ins[0] = loop_ctrl_cpu(visit, ins[0], *msgs[0], ik2_loop_attn_down, ik2_loop_attn_forget, ik2_loop_attn_gain);
            ins[1] = loop_ctrl_cpu(visit, ins[1], *msgs[1], ik2_loop_k_down, ik2_loop_k_forget, ik2_loop_k_gain);
            ins[2] = loop_ctrl_cpu(visit, ins[2], *msgs[2], ik2_loop_v_down, ik2_loop_v_forget, ik2_loop_v_gain);
        }
        std::vector<float> xq, xk, xv;
        if (sliding) {
            const float * an = dec(need(role(visit, ik2_attn_norm), "ik2 attn_norm")).data();
            xq = rms_mat(ins[0], T, E, an, ik2_cfg_.rms_eps);
            if (has_msgs) {
                xk = rms_mat(ins[1], T, E, an, ik2_cfg_.rms_eps);
                xv = rms_mat(ins[2], T, E, an, ik2_cfg_.rms_eps);
            } else {
                xk = xq;
                xv = xq;
            }
        } else {
            const gguf_tensor * an = role(visit, ik2_attn_norm);
            const gguf_tensor * qn = role(visit, ik2_attn_q_inp_norm);
            const gguf_tensor * kn = role(visit, ik2_attn_k_inp_norm);
            const gguf_tensor * vn = role(visit, ik2_attn_v_inp_norm);
            xq = rms_mat(ins[0], T, E, dec(need(qn ? qn : an, "ik2 attn_q_inp_norm")).data(), ik2_cfg_.rms_eps);
            xk = rms_mat(ins[1], T, E, dec(need(kn ? kn : an, "ik2 attn_k_inp_norm")).data(), ik2_cfg_.rms_eps);
            xv = rms_mat(ins[2], T, E, dec(need(vn ? vn : an, "ik2 attn_v_inp_norm")).data(), ik2_cfg_.rms_eps);
        }

        std::vector<float> q = matmul_t(need(role(visit, ik2_attn_q), "ik2 attn_q"), xq, T);
        std::vector<float> k = matmul_t(need(role(visit, ik2_attn_k), "ik2 attn_k"), xk, T);
        std::vector<float> v = matmul_t(need(role(visit, ik2_attn_v), "ik2 attn_v"), xv, T);
        std::vector<float> r = matmul_t(need(role(visit, ik2_attn_rel), "ik2 attn_rel"), xq, T);
        std::vector<float> gate = matmul_t(need(role(visit, ik2_attn_gate), "ik2 attn_gate"), xq, T);
        std::vector<float> sinks = matmul_t(need(role(visit, ik2_attn_sink_proj), "ik2 attn_sink_proj"), xq, T);

        const float dsc = ik2_cfg_.is_rw ? (1.0f / std::sqrt(2.0f * static_cast<float>(taps) + 1.0f)) : 1.0f;
        if (const gguf_tensor * kct = role(visit, ik2_attn_k_conv)) {
            const gguf_tensor * kcp = !sliding ? role(visit, ik2_attn_k_conv_proj) : nullptr;
            std::vector<float> dyn_k;
            if (kcp) dyn_k = matmul_t(kcp, xk, T, dsc);
            shortconv_cpu(k, KV, kct, kcp != nullptr, kcp ? &dyn_k : nullptr, KVH, st.k_hist);
        }
        if (const gguf_tensor * vct = role(visit, ik2_attn_v_conv)) {
            const gguf_tensor * vcp = !sliding ? role(visit, ik2_attn_v_conv_proj) : nullptr;
            std::vector<float> dyn_v;
            if (vcp) dyn_v = matmul_t(vcp, xv, T, dsc);
            shortconv_cpu(v, KV, vct, vcp != nullptr, vcp ? &dyn_v : nullptr, KVH, st.v_hist);
        }

        const gguf_tensor * qclip_t = role(visit, ik2_attn_q_clip);
        const gguf_tensor * rclip_t = role(visit, ik2_attn_rel_clip);
        const float * qc_w = qclip_t ? dec(qclip_t).data() : nullptr;
        const float * rc_w = rclip_t ? dec(rclip_t).data() : nullptr;

        for (uint32_t t = 0; t < T; ++t) {
            const double ratio = static_cast<double>(position + t + 1u) / static_cast<double>(ik2_cfg_.log_scale_floor);
            const double tau = (!sliding && ratio > 1.0) ? (1.0 + static_cast<double>(ik2_cfg_.log_scale_alpha) * std::log(ratio)) : 1.0;
            for (uint32_t hi = 0; hi < H; ++hi) {
                float * qp = q.data() + (static_cast<size_t>(t) * H + hi) * HD;
                double sq = 0.0;
                for (uint32_t d = 0; d < HD; ++d) {
                    if (qc_w) qp[d] *= qc_w[static_cast<size_t>(hi) * HD + d];
                    sq += static_cast<double>(qp[d]) * qp[d];
                }
                const double sc = std::min(1.0, static_cast<double>(ik2_cfg_.qk_clip) / (std::sqrt(sq) + 1e-6)) * tau;
                for (uint32_t d = 0; d < HD; ++d) qp[d] = static_cast<float>(qp[d] * sc);

                float * rp = r.data() + (static_cast<size_t>(t) * H + hi) * d_rel;
                double rsq = 0.0;
                for (uint32_t u = 0; u < d_rel; ++u) {
                    if (rc_w) rp[u] *= rc_w[static_cast<size_t>(hi) * d_rel + u];
                    rsq += static_cast<double>(rp[u]) * rp[u];
                }
                const double rsc = std::min(1.0, static_cast<double>(ik2_cfg_.rel_clip) / (std::sqrt(rsq) + 1e-6)) * tau;
                for (uint32_t u = 0; u < d_rel; ++u) rp[u] = static_cast<float>(rp[u] * rsc);
            }
            for (uint32_t kvh = 0; kvh < KVH; ++kvh) {
                float * kp = k.data() + (static_cast<size_t>(t) * KVH + kvh) * HD;
                double sq = 0.0;
                for (uint32_t d = 0; d < HD; ++d) sq += static_cast<double>(kp[d]) * kp[d];
                const double sc = std::min(1.0, static_cast<double>(ik2_cfg_.qk_clip) / (std::sqrt(sq) + 1e-6));
                for (uint32_t d = 0; d < HD; ++d) kp[d] = static_cast<float>(kp[d] * sc);
                float * vp = v.data() + (static_cast<size_t>(t) * KVH + kvh) * HD;
                rms_row(vp, vp, HD, nullptr, ik2_cfg_.rms_eps);
            }
        }

        const size_t seq = static_cast<size_t>(position + T);
        maya::kv::Store * ik2_store = nullptr;
        if (kv_ring_on) {
            ik2_store = &ensure_kv_store(st, KVH, HD);
            std::vector<float> kpad(st.kv_store_pad, 0.0f), vpad(st.kv_store_pad, 0.0f);
            for (uint32_t t = 0; t < T; ++t) {
                std::memcpy(kpad.data(), k.data() + static_cast<size_t>(t) * KV, static_cast<size_t>(KV) * sizeof(float));
                std::memcpy(vpad.data(), v.data() + static_cast<size_t>(t) * KV, static_cast<size_t>(KV) * sizeof(float));
                ik2_store->append(kpad.data(), vpad.data());
            }
        } else {
            if (st.k_cache.size() < seq * KV) {
                st.k_cache.resize(seq * KV, 0.0f);
                st.v_cache.resize(seq * KV, 0.0f);
            }
            std::memcpy(st.k_cache.data() + static_cast<size_t>(position) * KV, k.data(), k.size() * sizeof(float));
            std::memcpy(st.v_cache.data() + static_cast<size_t>(position) * KV, v.data(), v.size() * sizeof(float));
        }

        const gguf_tensor * rb_t = need(role(visit, ik2_attn_rel_bias), "ik2 attn_rel_bias");
        const std::vector<float> & rb_raw = dec(rb_t);
        const bool is_ext_drel = (rb_t->ne[0] == static_cast<int64_t>(d_rel));
        const uint32_t rel_rows = static_cast<uint32_t>(is_ext_drel ? rb_t->ne[1] : rb_t->ne[0]);
        const uint32_t eff_ext = std::min(sliding ? ik2_cfg_.rel_extent_swa : ik2_cfg_.rel_extent, rel_rows);
        const uint32_t win = sliding ? ik2_cfg_.sliding_window : 0u;
        const double inv_sd = 1.0 / std::sqrt(static_cast<double>(HD));

        std::vector<float> ctx(static_cast<size_t>(T) * Q, 0.0f);
        std::vector<float> fk_buf, fv_buf;
        if (ik2_store) {
            fk_buf.resize(st.kv_store_pad);
            fv_buf.resize(st.kv_store_pad);
        }
        for (uint32_t t = 0; t < T; ++t) {
            const uint32_t pt = position + t;
            const uint32_t lo = (win > 0 && pt + 1u > win) ? (pt + 1u - win) : 0u;
            const uint32_t n_keys = pt - lo + 1u;
            std::vector<float> ring_k, ring_v;
            if (ik2_store) {
                ring_k.resize(static_cast<size_t>(n_keys) * KV);
                ring_v.resize(static_cast<size_t>(n_keys) * KV);
                for (uint32_t s = lo; s <= pt; ++s) {
                    ik2_store->fetch(s, fk_buf.data(), fv_buf.data(), true);
                    std::memcpy(ring_k.data() + static_cast<size_t>(s - lo) * KV, fk_buf.data(),
                                static_cast<size_t>(KV) * sizeof(float));
                    std::memcpy(ring_v.data() + static_cast<size_t>(s - lo) * KV, fv_buf.data(),
                                static_cast<size_t>(KV) * sizeof(float));
                }
            }
            for (uint32_t hi = 0; hi < H; ++hi) {
                const uint32_t kvh = hi / (H / KVH);
                const float * qp = q.data() + (static_cast<size_t>(t) * H + hi) * HD;
                const float * rp = r.data() + (static_cast<size_t>(t) * H + hi) * d_rel;
                std::vector<double> logits_v(n_keys + 1u);
                for (uint32_t s = lo; s <= pt; ++s) {
                    const float * kp = ik2_store
                                           ? (ring_k.data() + (static_cast<size_t>(s - lo) * KVH + kvh) * HD)
                                           : (st.k_cache.data() + (static_cast<size_t>(s) * KVH + kvh) * HD);
                    double dot = dot_d(qp, kp, HD) * inv_sd;
                    const uint32_t dist = pt - s;
                    if (dist < eff_ext) {
                        double bias = 0.0;
                        for (uint32_t u = 0; u < d_rel; ++u) {
                            const float rv = is_ext_drel ? rb_raw[static_cast<size_t>(dist) * d_rel + u]
                                                         : rb_raw[static_cast<size_t>(u) * rel_rows + dist];
                            bias += static_cast<double>(rp[u]) * rv;
                        }
                        dot += bias;
                    }
                    logits_v[s - lo] = dot;
                }
                logits_v[n_keys] = static_cast<double>(sinks[static_cast<size_t>(t) * H + hi]);
                softmax_d(logits_v);
                float * op = ctx.data() + (static_cast<size_t>(t) * H + hi) * HD;
                const float * gp = gate.data() + (static_cast<size_t>(t) * H + hi) * HD;
                for (uint32_t d = 0; d < HD; ++d) {
                    double acc = 0.0;
                    for (uint32_t s = lo; s <= pt; ++s) {
                        const float vv = ik2_store
                                             ? ring_v[(static_cast<size_t>(s - lo) * KVH + kvh) * HD + d]
                                             : st.v_cache[(static_cast<size_t>(s) * KVH + kvh) * HD + d];
                        acc += logits_v[s - lo] * vv;
                    }
                    op[d] = static_cast<float>(acc * sigmoid_d(gp[d]));
                }
            }
        }

        std::vector<float> a = matmul_t(need(role(visit, ik2_attn_output), "ik2 attn_output"), ctx, T);
        if (const gguf_tensor * apc = role(visit, ik2_attn_post_conv)) shortconv_cpu(a, E, apc, false, nullptr, 0, st.ap_hist);
        apply_ablate_write(visit, a.data(), T, E);

        std::vector<float> r_stream(static_cast<size_t>(T) * E);
        const uint32_t blk_sz = ik2_cfg_.attn_res_block > 0 ? ik2_cfg_.attn_res_block : 6u;
        if ((phys % blk_sz) == 0) {
            blks_norm.push_back(rms_mat(cur_h, T, E, nullptr, 1e-6));
            r_stream = a;
        } else {
            for (size_t i = 0; i < r_stream.size(); ++i) r_stream[i] = cur_h[i] + a[i];
        }

        std::vector<float> m_in = r_stream;
        if (const gguf_tensor * frq = role(visit, ik2_ffn_res_query)) {
            const auto rn = rms_mat(r_stream, T, E, nullptr, 1e-6);
            m_in = attn_res_cpu(blks_norm, rn, T, dec(frq).data(), 1)[0];
        }
        if (has_msgs) m_in = loop_ctrl_cpu(visit, m_in, *msgs[3], ik2_loop_mlp_down, ik2_loop_mlp_forget, ik2_loop_mlp_gain);

        const std::vector<float> fn = rms_mat(m_in, T, E, dec(need(role(visit, ik2_ffn_norm), "ik2 ffn_norm")).data(), ik2_cfg_.rms_eps);
        const std::vector<float> rlog = matmul_t(need(role(visit, ik2_ffn_gate_inp), "ik2 ffn_gate_inp"), fn, T);
        const gguf_tensor * rb_bias_t = role(visit, ik2_exp_probs_b);
        const float * rbias = rb_bias_t ? dec(rb_bias_t).data() : nullptr;

        const gguf_tensor * gu_t = role(visit, ik2_ffn_gate_up_exps);
        const gguf_tensor * g_t = role(visit, ik2_ffn_gate_exps);
        const gguf_tensor * u_t = role(visit, ik2_ffn_up_exps);
        const gguf_tensor * d_t = need(role(visit, ik2_ffn_down_exps), "ik2 ffn_down_exps");
        const float * gu_sc = role(visit, ik2_ffn_gate_up_scale) ? dec(role(visit, ik2_ffn_gate_up_scale)).data() : nullptr;
        const float * g_sc = role(visit, ik2_ffn_gate_scale) ? dec(role(visit, ik2_ffn_gate_scale)).data() : nullptr;
        const float * u_sc = role(visit, ik2_ffn_up_scale) ? dec(role(visit, ik2_ffn_up_scale)).data() : nullptr;
        const float * d_sc = role(visit, ik2_ffn_down_scale) ? dec(role(visit, ik2_ffn_down_scale)).data() : nullptr;
        const std::vector<float> * gu_d = gu_t ? &dec(gu_t) : nullptr;
        const std::vector<float> * g_d = g_t ? &dec(g_t) : nullptr;
        const std::vector<float> * u_d = u_t ? &dec(u_t) : nullptr;
        const std::vector<float> & d_d = dec(d_t);

        std::vector<float> m_out(static_cast<size_t>(T) * E, 0.0f);
        std::vector<double> scores(NE), biased(NE);
        std::vector<uint32_t> ord(NE);
        std::vector<float> act(NFF);
        for (uint32_t t = 0; t < T; ++t) {
            for (uint32_t e = 0; e < NE; ++e) {
                scores[e] = sigmoid_d(rlog[static_cast<size_t>(t) * NE + e]);
                biased[e] = scores[e] + (rbias ? static_cast<double>(rbias[e]) : 0.0);
                ord[e] = e;
            }
            std::partial_sort(ord.begin(), ord.begin() + NEU, ord.end(), [&](uint32_t x, uint32_t y) {
                return biased[x] != biased[y] ? biased[x] > biased[y] : x < y;
            });
            double sum = 0.0;
            for (uint32_t k_i = 0; k_i < NEU; ++k_i) sum += scores[ord[k_i]];
            const float * xt = fn.data() + static_cast<size_t>(t) * E;
            float * yt = m_out.data() + static_cast<size_t>(t) * E;
            for (uint32_t k_i = 0; k_i < NEU; ++k_i) {
                const uint32_t ex = ord[k_i];
                const double rw = (scores[ex] / (sum + 1e-20)) * static_cast<double>(ik2_cfg_.expert_weights_scale);
                const double sg = gu_d ? (gu_sc ? gu_sc[ex] : 1.0) : (g_sc ? g_sc[ex] : 1.0);
                const double su = gu_d ? (gu_sc ? gu_sc[ex] : 1.0) : (u_sc ? u_sc[ex] : 1.0);
                const double sd = d_sc ? d_sc[ex] : 1.0;
                for (uint32_t f = 0; f < NFF; ++f) {
                    const float * gr = gu_d ? (gu_d->data() + (static_cast<size_t>(ex) * 2u * NFF + f) * E)
                                            : (g_d->data() + (static_cast<size_t>(ex) * NFF + f) * E);
                    const float * ur = gu_d ? (gu_d->data() + (static_cast<size_t>(ex) * 2u * NFF + NFF + f) * E)
                                            : (u_d->data() + (static_cast<size_t>(ex) * NFF + f) * E);
                    const double gv = dot_d(gr, xt, E) * sg;
                    const double uv = dot_d(ur, xt, E) * su;
                    const double gt = ik2_cfg_.situ_beta * std::tanh(gv / ik2_cfg_.situ_beta) * sigmoid_d(gv);
                    const double ut = ik2_cfg_.situ_linear_beta * std::tanh(uv / ik2_cfg_.situ_linear_beta);
                    act[f] = static_cast<float>(gt * ut);
                }
                for (uint32_t e = 0; e < E; ++e) {
                    const float * dr = d_d.data() + (static_cast<size_t>(ex) * E + e) * NFF;
                    yt[e] = static_cast<float>(static_cast<double>(yt[e]) + dot_d(dr, act.data(), NFF) * sd * rw);
                }
            }
        }

        if (const gguf_tensor * fpc = role(visit, ik2_ffn_post_conv)) shortconv_cpu(m_out, E, fpc, false, nullptr, 0, st.fp_hist);
        apply_ablate_write(visit, m_out.data(), T, E);
        for (size_t i = 0; i < cur_h.size(); ++i) cur_h[i] = r_stream[i] + m_out[i];
        st.last_tap.assign(cur_h.begin() + static_cast<ptrdiff_t>(static_cast<size_t>(T - 1u) * E), cur_h.end());
    };

    std::vector<std::vector<float>> blks_norm;
    uint32_t visit = 0;
    const bool has_loop = (ik2_cfg_.num_loops > 1 && ik2_cfg_.loop_core_end > ik2_cfg_.loop_core_start &&
                           ik2_cfg_.loop_core_end <= ik2_cfg_.n_physical_layer);
    const uint32_t pre_end = has_loop ? ik2_cfg_.loop_core_start : ik2_cfg_.n_physical_layer;
    const std::vector<float> * no_msgs[4] = {nullptr, nullptr, nullptr, nullptr};

    for (uint32_t L = 0; L < pre_end; ++L) run_layer(visit++, L, h, blks_norm, false, no_msgs);
    if (has_loop) {
        const std::vector<float> pre_h = h;
        const std::vector<std::vector<float>> pre_blks = blks_norm;
        const gguf_tensor * lrq_t = binder.find(0, ik2_loop_res_query);
        const gguf_tensor * lkv_t = binder.find(0, ik2_loop_kv_res_query);
        const float * lrq = lrq_t ? dec(lrq_t).data() : nullptr;
        const float * lkv = lkv_t ? dec(lkv_t).data() : nullptr;
        for (uint32_t pass = 0; pass < ik2_cfg_.num_loops; ++pass) {
            std::vector<std::vector<float>> bank_norm;
            std::vector<float> last_norm;
            if (pass > 0) {
                const size_t bs = std::min(blks_norm.size(), pre_blks.size() + 1u);
                bank_norm.assign(blks_norm.begin() + static_cast<ptrdiff_t>(bs), blks_norm.end());
                last_norm = rms_mat(h, T, E, nullptr, 1e-6);
                h = pre_h;
                blks_norm = pre_blks;
            }
            for (uint32_t L = ik2_cfg_.loop_core_start; L < ik2_cfg_.loop_core_end; ++L) {
                std::vector<float> m_buf[4];
                const std::vector<float> * msgs[4] = {nullptr, nullptr, nullptr, nullptr};
                bool use_msgs = false;
                if (pass > 0 && lrq && lkv) {
                    const uint32_t ci = L - ik2_cfg_.loop_core_start;
                    auto qm = attn_res_cpu(bank_norm, last_norm, T, lrq + static_cast<size_t>(2u * ci) * E, 2);
                    auto kv = attn_res_cpu(bank_norm, last_norm, T, lkv + static_cast<size_t>(2u * ci) * E, 2);
                    m_buf[0] = std::move(qm[0]);
                    m_buf[1] = std::move(kv[0]);
                    m_buf[2] = std::move(kv[1]);
                    m_buf[3] = std::move(qm[1]);
                    for (int j = 0; j < 4; ++j) msgs[j] = &m_buf[j];
                    use_msgs = true;
                }
                run_layer(visit++, L, h, blks_norm, use_msgs, msgs);
            }
        }
        for (uint32_t L = ik2_cfg_.loop_core_end; L < ik2_cfg_.n_physical_layer; ++L) run_layer(visit++, L, h, blks_norm, false, no_msgs);
    }

    std::vector<float> last_h(h.begin() + static_cast<ptrdiff_t>(static_cast<size_t>(T - 1u) * E), h.end());
    if (const gguf_tensor * orq = binder.find(0, ik2_output_res_query)) {
        std::vector<std::vector<float>> last_blks;
        last_blks.reserve(blks_norm.size());
        for (const auto & b : blks_norm) {
            last_blks.emplace_back(b.begin() + static_cast<ptrdiff_t>(static_cast<size_t>(T - 1u) * E), b.end());
        }
        const auto ln = rms_mat(last_h, 1, E, nullptr, 1e-6);
        last_h = attn_res_cpu(last_blks, ln, 1, dec(orq).data(), 1)[0];
    }
    std::vector<float> hn(E);
    rms_row(last_h.data(), hn.data(), E, dec(out_norm).data(), ik2_cfg_.rms_eps);
    const std::vector<float> & ow = dec(out_w);
    std::vector<float> logits(V);
    for (uint32_t i = 0; i < V; ++i) {
        double v = dot_d(ow.data() + static_cast<size_t>(i) * E, hn.data(), E);
        if (ik2_cfg_.final_logit_softcap > 0.0f) {
            v = static_cast<double>(ik2_cfg_.final_logit_softcap) * std::tanh(v / static_cast<double>(ik2_cfg_.final_logit_softcap));
        }
        logits[i] = static_cast<float>(v);
    }
    for (float l : logits) {
        if (!std::isfinite(l)) throw std::runtime_error("CPU reference(ik2): non-finite logits");
    }
    position += T;
    ++steps;
    ik2_guard.dismiss();
    return logits;
}

void cpu_model::impl::init_nc_real() {
    const std::string p = "nemochonk.";
    nc_cfg_ = nc_cpu_cfg{};
    uint32_t u = 0;
    float f = 0.0f;
    if (source.get_u32(p + "block_count", u)) nc_cfg_.n_layer = u;
    if (source.get_u32(p + "embedding_length", u)) nc_cfg_.n_embd = u;
    if (source.get_u32(p + "feed_forward_length", u)) nc_cfg_.n_ff = u;
    if (source.get_u32(p + "attention.head_count", u)) nc_cfg_.n_head = u;
    if (source.get_u32(p + "attention.head_count_kv", u)) nc_cfg_.n_kv_head = u;
    if (source.get_u32(p + "attention.key_length", u)) nc_cfg_.head_dim = u;
    if (source.get_f32(p + "attention.layer_norm_rms_epsilon", f)) nc_cfg_.rms_eps = f;
    if (source.get_u32(p + "expert_count", u)) nc_cfg_.n_expert = u;
    if (source.get_u32(p + "expert_used_count", u)) nc_cfg_.n_expert_used = u;
    if (source.get_u32(p + "expert_feed_forward_length", u)) nc_cfg_.expert_ff = u;
    if (source.get_u32(p + "expert_shared_count", u)) nc_cfg_.n_shared_experts = u;
    if (source.get_f32(p + "expert_weights_scale", f)) nc_cfg_.expert_weights_scale = f;
    if (source.get_f32(p + "squared_relu_tanh_clamp_scale", f)) nc_cfg_.sq_relu_clamp_scale = f;
    if (source.get_u32(p + "vocab_size", u)) nc_cfg_.n_vocab = u;
    if (!source.get_str(p + "hybrid_layer_pattern", nc_cfg_.pattern))
        source.get_str(p + "params.hybrid_layer_pattern", nc_cfg_.pattern);

    std::string pj;
    if (source.get_str(p + "params_json", pj) && !pj.empty()) {
        const std::string gdp_o = nc_json_section_cpu(pj, "gdp");
        if (!gdp_o.empty()) {
            nc_json_u32_cpu(gdp_o, "n_qk_heads", nc_cfg_.gdp_n_qk_heads);
            nc_json_u32_cpu(gdp_o, "n_v_heads", nc_cfg_.gdp_n_v_heads);
            nc_json_u32_cpu(gdp_o, "qk_head_dim", nc_cfg_.gdp_qk_head_dim);
            nc_json_u32_cpu(gdp_o, "v_head_dim", nc_cfg_.gdp_v_head_dim);
            nc_json_u32_cpu(gdp_o, "num_householder", nc_cfg_.gdp_num_householder);
            nc_json_u32_cpu(gdp_o, "conv_kernel_size", nc_cfg_.gdp_conv_kernel);
        }
        const std::string dsa_o = nc_json_section_cpu(pj, "dsa");
        if (!dsa_o.empty()) {
            nc_json_u32_cpu(dsa_o, "n_heads", nc_cfg_.dsa_n_heads);
            nc_json_u32_cpu(dsa_o, "head_dim", nc_cfg_.dsa_head_dim);
            nc_json_u32_cpu(dsa_o, "topk", nc_cfg_.dsa_topk);
            nc_json_f32_cpu(dsa_o, "norm_eps", nc_cfg_.dsa_norm_eps);
        }
        const std::string moe_o = nc_json_section_cpu(pj, "moe");
        if (!moe_o.empty()) {
            nc_json_u32_cpu(moe_o, "expert_latent_dim", nc_cfg_.expert_latent_dim);
            nc_json_bool_cpu(moe_o, "shortcut_moe_pos1", nc_cfg_.shortcut_moe_pos1);
            nc_json_str_cpu(moe_o, "router_bias_space", nc_cfg_.router_bias_space);
        }
        const std::string wr_o = nc_json_section_cpu(pj, "wide_residual");
        if (!wr_o.empty()) {
            nc_json_u32_cpu(wr_o, "num_residuals", nc_cfg_.wide_residual_streams);
            const std::string ret_o = nc_json_section_cpu(wr_o, "retention");
            if (!ret_o.empty()) nc_json_f32_cpu(ret_o, "max_forget", nc_cfg_.max_forget);
        }
    }

    // Flat nemochonk.params.* and non-prefixed nemochonk.* GGUF overrides.
    if (source.get_u32(p + "wide_residual.num_residuals", u)) nc_cfg_.wide_residual_streams = u;
    if (source.get_u32(p + "moe.expert_latent_dim", u)) nc_cfg_.expert_latent_dim = u;
    if (source.get_f32(p + "params.residual.wide_residual.retention.max_forget", f)) nc_cfg_.max_forget = f;
    if (source.get_u32(p + "params.residual.wide_residual.num_residuals", u)) nc_cfg_.wide_residual_streams = u;
    if (source.get_f32(p + "params.dsa.norm_eps", f)) nc_cfg_.dsa_norm_eps = f;
    if (source.get_u32(p + "params.dsa.n_heads", u)) nc_cfg_.dsa_n_heads = u;
    if (source.get_u32(p + "params.dsa.head_dim", u)) nc_cfg_.dsa_head_dim = u;
    if (source.get_u32(p + "params.dsa.topk", u)) nc_cfg_.dsa_topk = u;
    if (source.get_u32(p + "params.moe.expert_latent_dim", u)) nc_cfg_.expert_latent_dim = u;
    for (uint32_t il = 0; il < nc_cfg_.n_layer; ++il) {
        if (const gguf_tensor * dp = binder.find(il, nc_moe_down_proj); dp && dp->ne[1] > 0) {
            nc_cfg_.expert_latent_dim = static_cast<uint32_t>(dp->ne[1]);
            break;
        }
    }
    if (source.get_u32(p + "params.gdp.n_qk_heads", u)) nc_cfg_.gdp_n_qk_heads = u;
    if (source.get_u32(p + "params.gdp.n_v_heads", u)) nc_cfg_.gdp_n_v_heads = u;
    if (source.get_u32(p + "params.gdp.qk_head_dim", u)) nc_cfg_.gdp_qk_head_dim = u;
    if (source.get_u32(p + "params.gdp.v_head_dim", u)) nc_cfg_.gdp_v_head_dim = u;
    if (source.get_u32(p + "params.gdp.num_householder", u)) nc_cfg_.gdp_num_householder = u;
    if (source.get_u32(p + "params.gdp.conv_kernel_size", u)) nc_cfg_.gdp_conv_kernel = u;
    std::string rbs;
    if (source.get_str(p + "params.moe.router_bias_space", rbs) || source.get_str(p + "router_bias_space", rbs))
        nc_cfg_.router_bias_space = rbs;

    if (nc_cfg_.wide_residual_streams < 1u || nc_cfg_.wide_residual_streams > 8u)
        throw std::runtime_error("CPU reference(nc): wide_residual_streams out of range 1..8");
    if (nc_cfg_.gdp_conv_kernel < 1u || nc_cfg_.gdp_conv_kernel > 8u)
        throw std::runtime_error("CPU reference(nc): gdp_conv_kernel out of range 1..8");
    if (!std::isfinite(nc_cfg_.max_forget) || nc_cfg_.max_forget < 0.0f || nc_cfg_.max_forget > 1.0f)
        throw std::runtime_error("CPU reference(nc): invalid max_forget");
    if (!std::isfinite(nc_cfg_.dsa_norm_eps) || nc_cfg_.dsa_norm_eps < 0.0f)
        throw std::runtime_error("CPU reference(nc): invalid dsa_norm_eps");
    if (nc_cfg_.router_bias_space != "score" && nc_cfg_.router_bias_space != "logit")
        throw std::runtime_error("CPU reference(nc): invalid router_bias_space: " + nc_cfg_.router_bias_space);

    tok_embd = need(binder.find(0, nc_tok_embd), "nc tok_embeddings");
    out_norm = need(binder.find(0, nc_output_norm), "nc norm");
    out_w = binder.find(0, nc_output);
    if (!out_w) out_w = tok_embd;
    E = nc_cfg_.n_embd;
    H = nc_cfg_.n_head;
    KVH = nc_cfg_.n_kv_head;
    HD = nc_cfg_.head_dim;
    V = static_cast<uint32_t>(tok_embd->ne[1]);
    nc_cfg_.n_vocab = V;
    n_layer = nc_cfg_.n_layer;
    layers.clear();
    layers.resize(n_layer);
    position = 0;
    steps = 0;
    T = 0;
}

std::vector<float> cpu_model::impl::forward_nc_real(const uint32_t * tokens, uint32_t count,
                                                    const float * embd_override) {
    T = count;
    const uint32_t WR = nc_cfg_.wide_residual_streams;
    const uint32_t run_layers = (max_layers_ > 0 && max_layers_ < n_layer) ? max_layers_ : n_layer;

    // 1. Wide residual stream init: all WR streams initialized to tok_embd (or explicit embeddings).
    std::vector<float> streams(static_cast<size_t>(T) * WR * E, 0.0f);
    std::vector<float> emb_row(E);
    for (uint32_t t = 0; t < T; ++t) {
        const float * erow = emb_row.data();
        if (embd_override) {
            erow = embd_override + static_cast<size_t>(t) * E;
        } else {
            if (tokens[t] >= V) throw std::runtime_error("CPU reference(nc): token id out of range");
            decode_row_f32(tok_embd, tokens[t], emb_row.data());
        }
        for (uint32_t s = 0; s < WR; ++s) {
            std::memcpy(streams.data() + (static_cast<size_t>(t) * WR + s) * E, erow,
                        static_cast<size_t>(E) * sizeof(float));
        }
    }

    auto wide_read = [&](const gguf_tensor * logit_t) -> std::vector<float> {
        std::vector<float> out(static_cast<size_t>(T) * E, 0.0f);
        if (!logit_t || WR <= 1) {
            for (uint32_t t = 0; t < T; ++t)
                std::memcpy(out.data() + static_cast<size_t>(t) * E,
                            streams.data() + (static_cast<size_t>(t) * WR) * E, static_cast<size_t>(E) * sizeof(float));
            return out;
        }
        const auto & lw = dec(logit_t);
        std::vector<double> ws(WR);
        for (uint32_t s = 0; s < WR; ++s) ws[s] = sigmoid_d(static_cast<double>(lw[s]));
        for (uint32_t t = 0; t < T; ++t) {
            for (uint32_t e = 0; e < E; ++e) {
                double acc = 0.0;
                for (uint32_t s = 0; s < WR; ++s)
                    acc += ws[s] * static_cast<double>(streams[(static_cast<size_t>(t) * WR + s) * E + e]);
                out[static_cast<size_t>(t) * E + e] = static_cast<float>(acc);
            }
        }
        return out;
    };

    auto wide_write = [&](const gguf_tensor * ret_t, const gguf_tensor * wr_t,
                          const std::vector<float> & delta) {
        if (!ret_t || !wr_t || WR <= 1) {
            for (uint32_t t = 0; t < T; ++t)
                for (uint32_t e = 0; e < E; ++e)
                    streams[(static_cast<size_t>(t) * WR) * E + e] += delta[static_cast<size_t>(t) * E + e];
            return;
        }
        const auto & rw = dec(ret_t);
        const auto & ww = dec(wr_t);
        for (uint32_t t = 0; t < T; ++t) {
            for (uint32_t s = 0; s < WR; ++s) {
                const double r = 1.0 - static_cast<double>(nc_cfg_.max_forget) * sigmoid_d(-static_cast<double>(rw[s]));
                const double w = 2.0 * sigmoid_d(static_cast<double>(ww[s]));
                float * dst = streams.data() + (static_cast<size_t>(t) * WR + s) * E;
                const float * src = delta.data() + static_cast<size_t>(t) * E;
                for (uint32_t e = 0; e < E; ++e) dst[e] = static_cast<float>(r * dst[e] + w * src[e]);
            }
        }
    };

    auto rms_mat_w = [&](const std::vector<float> & x, uint32_t cols, const gguf_tensor * w_t, double eps) {
        const float * w = w_t ? dec(w_t).data() : nullptr;
        std::vector<float> y(static_cast<size_t>(T) * cols);
        for (uint32_t t = 0; t < T; ++t)
            rms_row(x.data() + static_cast<size_t>(t) * cols, y.data() + static_cast<size_t>(t) * cols, cols, w, eps);
        return y;
    };

    auto layernorm_mat = [&](const std::vector<float> & x, uint32_t cols, const gguf_tensor * w_t,
                             const gguf_tensor * b_t, double eps) {
        const float * w = w_t ? dec(w_t).data() : nullptr;
        const float * b = b_t ? dec(b_t).data() : nullptr;
        std::vector<float> y(static_cast<size_t>(T) * cols);
        for (uint32_t t = 0; t < T; ++t) {
            const float * xr = x.data() + static_cast<size_t>(t) * cols;
            float * yr = y.data() + static_cast<size_t>(t) * cols;
            double mean = 0.0;
            for (uint32_t i = 0; i < cols; ++i) mean += xr[i];
            mean /= static_cast<double>(cols);
            double var = 0.0;
            for (uint32_t i = 0; i < cols; ++i) {
                const double d = xr[i] - mean;
                var += d * d;
            }
            const double inv = 1.0 / std::sqrt(var / static_cast<double>(cols) + eps);
            for (uint32_t i = 0; i < cols; ++i) {
                double v = (xr[i] - mean) * inv;
                if (w) v *= w[i];
                if (b) v += b[i];
                yr[i] = static_cast<float>(v);
            }
        }
        return y;
    };

    auto sq_relu_inplace = [&](std::vector<float> & v) {
        const double cs = nc_cfg_.sq_relu_clamp_scale;
        for (float & x : v) {
            if (x <= 0.0f) { x = 0.0f; continue; }
            const double u = cs > 0.0 ? (cs * std::tanh(static_cast<double>(x) / cs)) : static_cast<double>(x);
            x = static_cast<float>(u * u);
        }
    };

    auto conv_silu_l2 = [&](std::vector<float> & x, uint32_t dim, const gguf_tensor * cw_t,
                            std::vector<float> & ring, uint32_t l2_head_dim, bool scale_q_inv_sqrt) {
        const uint32_t CK = nc_cfg_.gdp_conv_kernel;
        const uint32_t hist_n = CK - 1u;
        if (ring.size() != static_cast<size_t>(hist_n) * dim) ring.assign(static_cast<size_t>(hist_n) * dim, 0.0f);
        const auto & cw = dec(cw_t);
        const double q_scale = (scale_q_inv_sqrt && l2_head_dim > 0)
                                   ? (1.0 / std::sqrt(static_cast<double>(l2_head_dim)))
                                   : 1.0;
        for (uint32_t t = 0; t < T; ++t) {
            float * xr = x.data() + static_cast<size_t>(t) * dim;
            for (uint32_t c = 0; c < dim; ++c) {
                const float xv = xr[c];
                double acc = 0.0;
                for (uint32_t k = 0; k < hist_n; ++k)
                    acc += static_cast<double>(ring[static_cast<size_t>(k) * dim + c]) *
                           static_cast<double>(cw[static_cast<size_t>(c) * CK + k]);
                acc += static_cast<double>(xv) * static_cast<double>(cw[static_cast<size_t>(c) * CK + hist_n]);
                for (uint32_t k = 0; k + 1u < hist_n; ++k)
                    ring[static_cast<size_t>(k) * dim + c] = ring[static_cast<size_t>(k + 1u) * dim + c];
                if (hist_n > 0) ring[static_cast<size_t>(hist_n - 1u) * dim + c] = xv;
                xr[c] = static_cast<float>(silu_d(acc));
            }
            if (l2_head_dim > 0) {
                const uint32_t ng = dim / l2_head_dim;
                for (uint32_t g = 0; g < ng; ++g) {
                    float * gh = xr + static_cast<size_t>(g) * l2_head_dim;
                    double sq = 0.0;
                    for (uint32_t d = 0; d < l2_head_dim; ++d) sq += static_cast<double>(gh[d]) * gh[d];
                    const double inv = 1.0 / std::sqrt(sq + 1e-6);
                    for (uint32_t d = 0; d < l2_head_dim; ++d) gh[d] = static_cast<float>((gh[d] * inv) * q_scale);
                }
            }
        }
    };

    auto run_moe = [&](uint32_t il, const std::vector<float> * pre_sc_normed) {
        const auto ffn_in = wide_read(role(il, nc_ffn_conn_read));
        const auto ffn_normed = rms_mat_w(ffn_in, E, need(role(il, nc_ffn_norm), "nc ffn_norm"), nc_cfg_.rms_eps);
        std::vector<float> sc_local;
        const std::vector<float> * sc_ptr = pre_sc_normed;
        if (!sc_ptr) {
            const gguf_tensor * sc_reader = role(il, nc_shortcut_moe_reader);
            const gguf_tensor * sc_pnorm = role(il, nc_shortcut_moe_pre_norm);
            if (sc_pnorm && (sc_reader || WR <= 1u)) {
                sc_local = rms_mat_w(wide_read(sc_reader), E, sc_pnorm, nc_cfg_.rms_eps);
                sc_ptr = &sc_local;
            } else {
                sc_ptr = &ffn_normed;
            }
        }
        const std::vector<float> & sc_normed = *sc_ptr;

        const auto rlogits = project_otf(need(role(il, nc_moe_gate), "nc gate"), sc_normed.data(), T);
        const gguf_tensor * rb_t = role(il, nc_moe_router_biases);
        const float * rb = rb_t ? dec(rb_t).data() : nullptr;
        const bool logit_space = (nc_cfg_.router_bias_space == "logit");

        const uint32_t NE_c = nc_cfg_.n_expert;
        const uint32_t K = std::min(nc_cfg_.n_expert_used, NE_c);
        const uint32_t EL = nc_cfg_.expert_latent_dim;
        const uint32_t EFF = nc_cfg_.expert_ff;

        // Unnormalized latent down projection feeds routed experts; routed_expert_norm applies AFTER accumulation.
        const auto lat_in = project_otf(need(role(il, nc_moe_down_proj), "nc down_proj"), sc_normed.data(), T);

        const gguf_tensor * ew1 = need(role(il, nc_moe_exps_w1), "nc experts.w1");
        const gguf_tensor * ew2 = need(role(il, nc_moe_exps_w2), "nc experts.w2");
        std::vector<float> lat_out(static_cast<size_t>(T) * EL, 0.0f);
        std::vector<float> h1(EFF), h2(EL);
        std::vector<uint32_t> ord(NE_c);

        for (uint32_t t = 0; t < T; ++t) {
            const float * lg = rlogits.data() + static_cast<size_t>(t) * NE_c;
            std::vector<double> probs(NE_c), scores(NE_c);
            for (uint32_t e = 0; e < NE_c; ++e) {
                double p = sigmoid_d(lg[e]);
                if (std::isnan(p)) p = 0.0;
                probs[e] = p;
                const double base = logit_space ? static_cast<double>(lg[e]) : p;
                double sc = base + (rb ? static_cast<double>(rb[e]) : 0.0);
                if (std::isnan(sc)) sc = -3.402823466e+38;
                scores[e] = sc;
                ord[e] = e;
            }
            std::partial_sort(ord.begin(), ord.begin() + K, ord.end(), [&](uint32_t a, uint32_t b) {
                return scores[a] != scores[b] ? scores[a] > scores[b] : a < b;
            });
            double wsum = 0.0;
            for (uint32_t k = 0; k < K; ++k) wsum += probs[ord[k]];
            const double inv = wsum > 0.0 ? (static_cast<double>(nc_cfg_.expert_weights_scale) / wsum) : 0.0;
            const float * xt = lat_in.data() + static_cast<size_t>(t) * EL;
            float * yt = lat_out.data() + static_cast<size_t>(t) * EL;
            for (uint32_t k = 0; k < K; ++k) {
                const uint32_t e = ord[k];
                const double wt = probs[e] * inv;
                mvec_slice_otf(ew1, e, xt, h1.data());
                sq_relu_inplace(h1);
                mvec_slice_otf(ew2, e, h1.data(), h2.data());
                for (uint32_t i = 0; i < EL; ++i) yt[i] = static_cast<float>(yt[i] + wt * h2[i]);
            }
        }
        lat_out = rms_mat_w(lat_out, EL, need(role(il, nc_moe_latent_norm), "nc latent_norm"), nc_cfg_.rms_eps);
        auto ffn_out = project_otf(need(role(il, nc_moe_up_proj), "nc up_proj"), lat_out.data(), T);
        if (const gguf_tensor * sw1 = role(il, nc_moe_shexp_w1)) {
            auto sh = project_otf(sw1, ffn_normed.data(), T);
            sq_relu_inplace(sh);
            auto sh_out = project_otf(need(role(il, nc_moe_shexp_w2), "nc shared w2"), sh.data(), T);
            for (size_t i = 0; i < ffn_out.size(); ++i) ffn_out[i] += sh_out[i];
        }
        apply_ablate_write(il, ffn_out.data(), T, E);
        wide_write(role(il, nc_ffn_conn_retain), role(il, nc_ffn_conn_write), ffn_out);
    };

    bool persistent_mutated = false;
    auto nc_guard = maya::exec::make_scope_exit([&]() noexcept {
        if (persistent_mutated) {
            retire_verify_window();
            active_slot_poisoned_ = true;
        }
    });
    notify_cpu_step_phase("nc_post_stage", 0u);

    for (uint32_t il = 0; il < run_layers; ++il) {
        check_cancel();
        if (nc_cfg_.is_paired_moe_slot(il)) continue;
        const char k = nc_cfg_.kind(il);
        layer_state & st = layers[il];

        if (k == 'M') {
            const auto x_in = wide_read(role(il, nc_attn_conn_read));
            const auto x_norm = rms_mat_w(x_in, E, need(role(il, nc_attn_norm), "nc attn_norm"), nc_cfg_.rms_eps);
            std::vector<float> sc_pre;
            bool has_sc_pre = false;
            if (nc_cfg_.has_paired_moe(il)) {
                const gguf_tensor * sc_reader = role(il, nc_shortcut_moe_reader);
                const gguf_tensor * sc_pnorm = role(il, nc_shortcut_moe_pre_norm);
                if (sc_pnorm && (sc_reader || WR <= 1u)) {
                    sc_pre = rms_mat_w(wide_read(sc_reader), E, sc_pnorm, nc_cfg_.rms_eps);
                    has_sc_pre = true;
                }
            }
            const uint32_t NH = nc_cfg_.gdp_n_v_heads;
            const uint32_t QKD = nc_cfg_.gdp_qk_head_dim;
            const uint32_t VD = nc_cfg_.gdp_v_head_dim;
            const uint32_t HH = nc_cfg_.gdp_num_householder;
            const uint32_t QK_DIM = NH * QKD;
            const uint32_t V_DIM = NH * VD;

            auto q = project_otf(need(role(il, nc_gdp_wq), "nc gdp wq"), x_norm.data(), T);
            auto kk = project_otf(need(role(il, nc_gdp_wk), "nc gdp wk"), x_norm.data(), T);
            auto vv = project_otf(need(role(il, nc_gdp_wv), "nc gdp wv"), x_norm.data(), T);
            const auto d_raw = project_otf(need(role(il, nc_gdp_w_decay), "nc w_decay"), x_norm.data(), T);
            const auto b_raw = project_otf(need(role(il, nc_gdp_w_beta), "nc w_beta"), x_norm.data(), T);
            const auto ogate = project_otf(need(role(il, nc_gdp_wo_gate), "nc wo_gate"), x_norm.data(), T);

            persistent_mutated = true;
            conv_silu_l2(q, QK_DIM, need(role(il, nc_gdp_q_conv1d), "nc q_conv1d"), st.nc_q_ring, QKD, true);
            conv_silu_l2(kk, HH * QK_DIM, need(role(il, nc_gdp_k_conv1d), "nc k_conv1d"), st.nc_k_ring, QKD, false);
            conv_silu_l2(vv, HH * V_DIM, need(role(il, nc_gdp_v_conv1d), "nc v_conv1d"), st.nc_v_ring, 0, false);

            if (!st.nc_gdp_init) {
                st.nc_gdp_state.assign(static_cast<size_t>(NH) * VD * QKD, 0.0f);
                st.nc_gdp_init = true;
            }
            notify_cpu_step_phase("nc_post_gdp_write", il);
            const auto & a_log = dec(need(role(il, nc_gdp_decay_a_log), "nc A_log"));
            const auto & dt_b = dec(need(role(il, nc_gdp_decay_dt_bias), "nc dt_bias"));
            std::vector<float> y(static_cast<size_t>(T) * V_DIM, 0.0f);
            auto run_gdp_head = [&](uint32_t h) {
                std::vector<double> sk(VD);
                const double a_exp = std::exp(static_cast<double>(a_log[h]));
                float * Sh = st.nc_gdp_state.data() + static_cast<size_t>(h) * VD * QKD;
                for (uint32_t t = 0; t < T; ++t) {
                    const double z = static_cast<double>(d_raw[static_cast<size_t>(t) * NH + h]) + dt_b[h];
                    const double sp = z > 20.0 ? z : std::log1p(std::exp(z));
                    const double dec_f = std::exp(std::max(-a_exp * sp, -80.0));
                    for (size_t i = 0; i < static_cast<size_t>(VD) * QKD; ++i)
                        Sh[i] = static_cast<float>(Sh[i] * dec_f);
                    for (uint32_t hh = 0; hh < HH; ++hh) {
                        // Raw GGUF wk/wv/k_conv1d/v_conv1d/w_beta store [head][hh][sub] order.
                        const size_t th_hh = (static_cast<size_t>(t) * NH + h) * HH + hh;
                        const float * kh = kk.data() + th_hh * QKD;
                        const float * vh = vv.data() + th_hh * VD;
                        const double beta = sigmoid_d(b_raw[th_hh]);
                        for (uint32_t r = 0; r < VD; ++r)
                            sk[r] = dot_d(Sh + static_cast<size_t>(r) * QKD, kh, QKD);
                        for (uint32_t r = 0; r < VD; ++r) {
                            const double diff = beta * (static_cast<double>(vh[r]) - sk[r]);
                            float * sr = Sh + static_cast<size_t>(r) * QKD;
                            for (uint32_t c = 0; c < QKD; ++c) sr[c] = static_cast<float>(sr[c] + diff * kh[c]);
                        }
                    }
                    const float * qh = q.data() + static_cast<size_t>(t) * QK_DIM + static_cast<size_t>(h) * QKD;
                    float * yh = y.data() + static_cast<size_t>(t) * V_DIM + static_cast<size_t>(h) * VD;
                    for (uint32_t r = 0; r < VD; ++r)
                        yh[r] = static_cast<float>(dot_d(Sh + static_cast<size_t>(r) * QKD, qh, QKD));
                }
            };
            if (NH >= 8u && QKD >= 64u) {
                ensure_cpu_fast();
                cpu_pool_->parallel_for(static_cast<int64_t>(NH), [&](int64_t h0, int64_t h1) {
                    for (int64_t h = h0; h < h1; ++h) run_gdp_head(static_cast<uint32_t>(h));
                }, 1);
            } else {
                for (uint32_t h = 0; h < NH; ++h) run_gdp_head(h);
            }
            // Per-head (group_size = VD) RMSNorm AFTER multiplying y * silu(ogate) (norm_before_gate = false).
            const auto & onorm_w = dec(need(role(il, nc_gdp_o_norm), "nc o_norm"));
            std::vector<float> yn(static_cast<size_t>(T) * V_DIM);
            std::vector<double> xg(VD);
            for (uint32_t t = 0; t < T; ++t) {
                for (uint32_t h = 0; h < NH; ++h) {
                    const size_t base_f = static_cast<size_t>(h) * VD;
                    const size_t row_off = static_cast<size_t>(t) * V_DIM + base_f;
                    double sq = 0.0;
                    for (uint32_t i = 0; i < VD; ++i) {
                        const double vv_g = static_cast<double>(y[row_off + i]) * silu_d(ogate[row_off + i]);
                        xg[i] = vv_g;
                        sq += vv_g * vv_g;
                    }
                    const double inv = 1.0 / std::sqrt(sq / static_cast<double>(VD) + static_cast<double>(nc_cfg_.rms_eps));
                    for (uint32_t i = 0; i < VD; ++i) {
                        yn[row_off + i] = static_cast<float>((xg[i] * inv) * static_cast<double>(onorm_w[base_f + i]));
                    }
                }
            }
            auto attn_out = project_otf(need(role(il, nc_gdp_wo), "nc gdp wo"), yn.data(), T);
            apply_ablate_write(il, attn_out.data(), T, E);
            wide_write(role(il, nc_attn_conn_retain), role(il, nc_attn_conn_write), attn_out);
            if (nc_cfg_.has_paired_moe(il)) run_moe(il, has_sc_pre ? &sc_pre : nullptr);
        } else if (k == '*') {
            const auto x_in = wide_read(role(il, nc_attn_conn_read));
            const auto x_norm = rms_mat_w(x_in, E, need(role(il, nc_attn_norm), "nc attn_norm"), nc_cfg_.rms_eps);
            std::vector<float> sc_pre;
            bool has_sc_pre = false;
            if (nc_cfg_.has_paired_moe(il)) {
                const gguf_tensor * sc_reader = role(il, nc_shortcut_moe_reader);
                const gguf_tensor * sc_pnorm = role(il, nc_shortcut_moe_pre_norm);
                if (sc_pnorm && (sc_reader || WR <= 1u)) {
                    sc_pre = rms_mat_w(wide_read(sc_reader), E, sc_pnorm, nc_cfg_.rms_eps);
                    has_sc_pre = true;
                }
            }
            const auto q = project_otf(need(role(il, nc_dsa_wq), "nc dsa wq"), x_norm.data(), T);
            auto kn = project_otf(need(role(il, nc_dsa_wk), "nc dsa wk"), x_norm.data(), T);
            auto vn = project_otf(need(role(il, nc_dsa_wv), "nc dsa wv"), x_norm.data(), T);
            const size_t kv_w = static_cast<size_t>(KVH) * HD;
            if (nc_kv_fmt_ == MAYA_KV_Q8) {
                nc_q8_quant_dequant_rows_cpu(kn.data(), T, static_cast<uint32_t>(kv_w));
                nc_q8_quant_dequant_rows_cpu(vn.data(), T, static_cast<uint32_t>(kv_w));
            }
            persistent_mutated = true;
            maya::kv::Store * nc_store = nullptr;
            if (kv_ring_on) {
                nc_store = &ensure_kv_store(st, KVH, HD);
                std::vector<float> kpad(st.kv_store_pad, 0.0f), vpad(st.kv_store_pad, 0.0f);
                for (uint32_t t = 0; t < T; ++t) {
                    std::memcpy(kpad.data(), kn.data() + static_cast<size_t>(t) * kv_w, kv_w * sizeof(float));
                    std::memcpy(vpad.data(), vn.data() + static_cast<size_t>(t) * kv_w, kv_w * sizeof(float));
                    nc_store->append(kpad.data(), vpad.data());
                }
            } else {
                append_cache(st.k_cache, kn.data(), kv_w, T);
                append_cache(st.v_cache, vn.data(), kv_w, T);
            }
            notify_cpu_step_phase("nc_post_kv_write", il);

            std::vector<float> q_idx, idx_w;
            const gguf_tensor * iwq = role(il, nc_dsa_idx_wq_b);
            const gguf_tensor * iwk = role(il, nc_dsa_idx_wk);
            const gguf_tensor * iwp = role(il, nc_dsa_idx_weights_proj);
            const bool has_idx = (iwq && iwk && iwp);
            if (has_idx) {
                const auto qin = layernorm_mat(x_norm, E, role(il, nc_dsa_idx_q_norm), role(il, nc_dsa_idx_q_norm_bias),
                                               nc_cfg_.dsa_norm_eps);
                q_idx = project_otf(iwq, qin.data(), T);
                auto kin = project_otf(iwk, x_norm.data(), T);
                kin = layernorm_mat(kin, nc_cfg_.dsa_head_dim, role(il, nc_dsa_idx_k_norm),
                                    role(il, nc_dsa_idx_k_norm_bias), nc_cfg_.dsa_norm_eps);
                if (nc_kv_fmt_ == MAYA_KV_Q8) {
                    nc_q8_quant_dequant_rows_cpu(kin.data(), T, nc_cfg_.dsa_head_dim);
                }
                append_cache(st.ki_cache, kin.data(), nc_cfg_.dsa_head_dim, T);
                idx_w = project_otf(iwp, x_norm.data(), T);
            }

            std::vector<float> ctx(static_cast<size_t>(T) * H * HD, 0.0f);
            std::vector<float> fk_buf, fv_buf;
            if (nc_store) {
                fk_buf.resize(st.kv_store_pad);
                fv_buf.resize(st.kv_store_pad);
            }
            const double scale = 1.0 / std::sqrt(static_cast<double>(HD));
            for (uint32_t t = 0; t < T; ++t) {
                const uint32_t n_kv = position + t + 1u;
                std::vector<uint32_t> keys;
                if (has_idx && nc_cfg_.dsa_topk > 0 && n_kv > nc_cfg_.dsa_topk) {
                    const uint32_t IH = nc_cfg_.dsa_n_heads;
                    const uint32_t ID = nc_cfg_.dsa_head_dim;
                    const double idx_scale = 1.0 / (std::sqrt(static_cast<double>(ID)) * std::sqrt(static_cast<double>(IH)));
                    std::vector<double> sc(n_kv, 0.0);
                    for (uint32_t j = 0; j < n_kv; ++j) {
                        const float * kj = st.ki_cache.data() + static_cast<size_t>(j) * ID;
                        double s = 0.0;
                        for (uint32_t ih = 0; ih < IH; ++ih) {
                            const float * qh = q_idx.data() + (static_cast<size_t>(t) * IH + ih) * ID;
                            const double dot = dot_d(qh, kj, ID);
                            if (dot > 0.0) s += (static_cast<double>(idx_w[static_cast<size_t>(t) * IH + ih]) * idx_scale) * dot;
                        }
                        if (std::isnan(s) || s < -1.0e38) s = -1.0e38;
                        sc[j] = s;
                    }
                    keys.resize(n_kv);
                    for (uint32_t j = 0; j < n_kv; ++j) keys[j] = j;
                    std::partial_sort(keys.begin(), keys.begin() + nc_cfg_.dsa_topk, keys.end(),
                                      [&](uint32_t a, uint32_t b) { return sc[a] != sc[b] ? sc[a] > sc[b] : a < b; });
                    keys.resize(nc_cfg_.dsa_topk);
                    std::sort(keys.begin(), keys.end());
                } else {
                    keys.resize(n_kv);
                    for (uint32_t j = 0; j < n_kv; ++j) keys[j] = j;
                }
                std::vector<float> ring_k, ring_v;
                if (nc_store) {
                    ring_k.resize(keys.size() * kv_w);
                    ring_v.resize(keys.size() * kv_w);
                    for (size_t ki = 0; ki < keys.size(); ++ki) {
                        nc_store->fetch(keys[ki], fk_buf.data(), fv_buf.data(), true);
                        std::memcpy(ring_k.data() + ki * kv_w, fk_buf.data(), kv_w * sizeof(float));
                        std::memcpy(ring_v.data() + ki * kv_w, fv_buf.data(), kv_w * sizeof(float));
                    }
                }
                std::vector<double> att(keys.size());
                for (uint32_t h = 0; h < H; ++h) {
                    const uint32_t kvh = (h * KVH) / H;
                    const float * qh = q.data() + (static_cast<size_t>(t) * H + h) * HD;
                    for (size_t ki = 0; ki < keys.size(); ++ki) {
                        const float * kj = nc_store
                                               ? (ring_k.data() + ki * kv_w + static_cast<size_t>(kvh) * HD)
                                               : (st.k_cache.data() + static_cast<size_t>(keys[ki]) * kv_w +
                                                  static_cast<size_t>(kvh) * HD);
                        att[ki] = dot_d(qh, kj, HD) * scale;
                    }
                    softmax_d(att);
                    float * dst = ctx.data() + (static_cast<size_t>(t) * H + h) * HD;
                    for (uint32_t d = 0; d < HD; ++d) {
                        double acc = 0.0;
                        for (size_t ki = 0; ki < keys.size(); ++ki) {
                            const float * vj = nc_store
                                                   ? (ring_v.data() + ki * kv_w + static_cast<size_t>(kvh) * HD)
                                                   : (st.v_cache.data() + static_cast<size_t>(keys[ki]) * kv_w +
                                                      static_cast<size_t>(kvh) * HD);
                            acc += att[ki] * vj[d];
                        }
                        dst[d] = static_cast<float>(acc);
                    }
                }
            }
            auto attn_out = project_otf(need(role(il, nc_dsa_wo), "nc dsa wo"), ctx.data(), T);
            apply_ablate_write(il, attn_out.data(), T, E);
            wide_write(role(il, nc_attn_conn_retain), role(il, nc_attn_conn_write), attn_out);
            if (nc_cfg_.has_paired_moe(il)) run_moe(il, has_sc_pre ? &sc_pre : nullptr);
        } else if (k == '-') {
            const auto ffn_in = wide_read(role(il, nc_ffn_conn_read));
            const auto ffn_normed = rms_mat_w(ffn_in, E, need(role(il, nc_ffn_norm), "nc dense ffn_norm"), nc_cfg_.rms_eps);
            auto h1 = project_otf(need(role(il, nc_dense_w1), "nc dense w1"), ffn_normed.data(), T);
            sq_relu_inplace(h1);
            auto ffn_out = project_otf(need(role(il, nc_dense_w2), "nc dense w2"), h1.data(), T);
            apply_ablate_write(il, ffn_out.data(), T, E);
            wide_write(role(il, nc_ffn_conn_retain), role(il, nc_ffn_conn_write), ffn_out);
        } else if (k == 'E') {
            run_moe(il, nullptr);
        }
    }

    // Final readout -> RMSNorm -> output logits (last token).
    const auto h_all = wide_read(binder.find(0, nc_wide_res_readout));
    std::vector<float> hn(E);
    rms_row(h_all.data() + static_cast<size_t>(T - 1u) * E, hn.data(), E, dec(out_norm).data(), nc_cfg_.rms_eps);
    std::vector<float> logits(V);
    mvec_slice_otf(out_w, 0, hn.data(), logits.data());
    for (float l : logits) {
        if (!std::isfinite(l)) throw std::runtime_error("CPU reference(nc): non-finite logits");
    }
    position += T;
    ++steps;
    nc_guard.dismiss();
    return logits;
}

void cpu_model::impl::init_glm53_real() {
    uint32_t probe_u = 0;
    const std::string p = read_u32_or_arr0_cpu(source, "glm5next.block_count", probe_u) ? "glm5next." : "glm5-next.";
    auto u32_or = [&](const char * k, uint32_t fb) -> uint32_t {
        uint32_t v = 0;
        return read_u32_or_arr0_cpu(source, p + k, v) ? v : fb;
    };
    auto f32_or = [&](const char * k, float fb) -> float {
        float v = 0.0f;
        return source.get_f32(p + k, v) ? v : fb;
    };
    glm53_cfg_ = glm53_cpu_cfg{};
    glm53_cfg_.n_layer = u32_or("block_count", n_layer);
    glm53_cfg_.leading_dense_blocks = u32_or("leading_dense_block_count", 3u);
    glm53_cfg_.n_embd = u32_or("embedding_length", 4096u);
    glm53_cfg_.n_head = u32_or("attention.head_count", 64u);
    glm53_cfg_.kda_head_dim = u32_or("kda.head_dim", 128u);
    glm53_cfg_.ssm_conv_kernel = u32_or("ssm.conv_kernel", 4u);
    glm53_cfg_.mla_key_dim_mla = u32_or("attention.key_length_mla", 256u);
    glm53_cfg_.mla_val_dim_mla = u32_or("attention.value_length_mla", 256u);
    glm53_cfg_.q_lora_rank = u32_or("attention.q_lora_rank", 1536u);
    glm53_cfg_.kv_lora_rank = u32_or("attention.kv_lora_rank", 512u);
    glm53_cfg_.indexer_heads = u32_or("attention.indexer.head_count", 32u);
    glm53_cfg_.indexer_key_dim = u32_or("attention.indexer.key_length", 128u);
    glm53_cfg_.indexer_kpool = u32_or("attention.indexer.kpool", 4u);
    glm53_cfg_.indexer_top_k = u32_or("attention.indexer.top_k", 2048u);
    glm53_cfg_.hc_mult = u32_or("hyper_connection.count", 4u);
    glm53_cfg_.hc_sinkhorn_iters = u32_or("hyper_connection.sinkhorn_iterations", 20u);
    glm53_cfg_.n_expert = u32_or("expert_count", 288u);
    glm53_cfg_.n_expert_used = u32_or("expert_used_count", 8u);
    glm53_cfg_.n_ff = u32_or("expert_feed_forward_length", 2048u);
    glm53_cfg_.n_ff_dense = u32_or("feed_forward_length", glm53_cfg_.n_ff);
    const uint32_t sh_cnt = std::max<uint32_t>(1u, u32_or("expert_shared_count", 1u));
    glm53_cfg_.n_shared_ff = u32_or("expert_shared_feed_forward_length", glm53_cfg_.n_ff * sh_cnt);
    glm53_cfg_.expert_weights_norm = u32_or("expert_weights_norm", 1u) != 0u;
    const uint32_t tail_fb = u32_or("attention.indexer.select_tail", 1u);
    glm53_cfg_.idx_select_tail = u32_or("attention.indexer.kpool_select_tail", tail_fb) != 0u;
    glm53_cfg_.rms_eps = f32_or("attention.layer_norm_rms_epsilon", 1e-5f);
    glm53_cfg_.norm_eps = f32_or("attention.layer_norm_epsilon", glm53_cfg_.rms_eps);
    glm53_cfg_.hc_eps = f32_or("hyper_connection.epsilon", 1e-6f);
    glm53_cfg_.kda_gate_lower_bound = f32_or("kda.gate_lower_bound", -5.0f);
    glm53_cfg_.expert_weights_scale = f32_or("expert_weights_scale", 1.0f);
    glm53_cfg_.swiglu_clamp_exp = f32_or("swiglu_clamp_exp", 10.0f);
    glm53_cfg_.swiglu_clamp_shexp = f32_or("swiglu_clamp_shexp", glm53_cfg_.swiglu_clamp_exp);

    const uint32_t nextn_n = u32_or("nextn_predict_layers", 0u);
    const bool has_nextn = (nextn_n > 0u && glm53_cfg_.n_layer > 1u &&
                            binder.find(glm53_cfg_.n_layer - 1u, glm53_nextn_eh_proj) != nullptr);
    glm53_cfg_.trunk_layers = has_nextn ? (glm53_cfg_.n_layer - 1u) : glm53_cfg_.n_layer;

    glm53_cfg_.head_count_kv.assign(glm53_cfg_.n_layer, 0u);
    std::vector<uint64_t> kv_arr;
    if (source.get_array(p + "attention.head_count_kv", kv_arr) && !kv_arr.empty()) {
        const size_t n = std::min<size_t>(kv_arr.size(), glm53_cfg_.n_layer);
        for (size_t i = 0; i < n; ++i) glm53_cfg_.head_count_kv[i] = static_cast<uint32_t>(kv_arr[i]);
    } else {
        for (uint32_t i = 0; i < glm53_cfg_.n_layer; ++i) glm53_cfg_.head_count_kv[i] = (i % 4u == 3u) ? 1u : 0u;
    }

    if (glm53_cfg_.hc_mult < 1u || glm53_cfg_.hc_mult > 8u)
        throw std::runtime_error("CPU reference(glm53): hc_mult out of range 1..8");
    if (glm53_cfg_.ssm_conv_kernel < 1u || glm53_cfg_.ssm_conv_kernel > 8u)
        throw std::runtime_error("CPU reference(glm53): ssm_conv_kernel out of range 1..8");
    if (glm53_cfg_.indexer_kpool < 1u || glm53_cfg_.indexer_kpool > 16u)
        throw std::runtime_error("CPU reference(glm53): indexer_kpool out of range 1..16");

    tok_embd = need(binder.find(0, glm53_tok_embd), "glm53 token_embd");
    out_norm = need(binder.find(0, glm53_output_norm), "glm53 output_norm");
    out_w = binder.find(0, glm53_output);
    if (!out_w) out_w = tok_embd;
    E = glm53_cfg_.n_embd;
    H = glm53_cfg_.n_head;
    HC = glm53_cfg_.hc_mult;
    V = static_cast<uint32_t>(tok_embd->ne[1]);
    glm53_cfg_.n_vocab = V;
    n_layer = glm53_cfg_.n_layer;
    layers.clear();
    layers.resize(n_layer);
    position = 0;
    steps = 0;
    T = 0;
}

std::vector<float> cpu_model::impl::forward_glm53_real(const uint32_t * tokens, uint32_t count,
                                                       const float * embd_override) {
    T = count;
    const auto & c = glm53_cfg_;
    const uint32_t S = c.hc_mult;
    const uint32_t trunk = c.trunk_layers;
    const uint32_t run_layers = (max_layers_ > 0 && max_layers_ < trunk) ? max_layers_ : trunk;

    // 1. Initialize 4-stream residual R[T, S, E] = tok_embd[tok] (or explicit embeddings) across all streams.
    std::vector<float> R(static_cast<size_t>(T) * S * E, 0.0f);
    std::vector<float> emb_row(E);
    for (uint32_t t = 0; t < T; ++t) {
        const float * erow = emb_row.data();
        if (embd_override) {
            erow = embd_override + static_cast<size_t>(t) * E;
        } else {
            if (tokens[t] >= V) throw std::runtime_error("CPU reference(glm53): token id out of range");
            decode_row_f32(tok_embd, tokens[t], emb_row.data());
        }
        for (uint32_t s = 0; s < S; ++s) {
            std::memcpy(R.data() + (static_cast<size_t>(t) * S + s) * E, erow,
                        static_cast<size_t>(E) * sizeof(float));
        }
    }

    auto rms_mat_w = [&](const std::vector<float> & x, uint32_t cols, const gguf_tensor * w_t, double eps) {
        const float * w = w_t ? dec(w_t).data() : nullptr;
        std::vector<float> y(static_cast<size_t>(T) * cols);
        for (uint32_t t = 0; t < T; ++t)
            rms_row(x.data() + static_cast<size_t>(t) * cols, y.data() + static_cast<size_t>(t) * cols, cols, w, eps);
        return y;
    };

    auto layernorm_mat = [&](const std::vector<float> & x, uint32_t cols, const gguf_tensor * w_t,
                             const gguf_tensor * b_t, double eps) {
        const float * w = w_t ? dec(w_t).data() : nullptr;
        const float * b = b_t ? dec(b_t).data() : nullptr;
        std::vector<float> y(static_cast<size_t>(T) * cols);
        for (uint32_t t = 0; t < T; ++t) {
            const float * xr = x.data() + static_cast<size_t>(t) * cols;
            float * yr = y.data() + static_cast<size_t>(t) * cols;
            double mean = 0.0;
            for (uint32_t i = 0; i < cols; ++i) mean += xr[i];
            mean /= static_cast<double>(cols);
            double var = 0.0;
            for (uint32_t i = 0; i < cols; ++i) {
                const double d = xr[i] - mean;
                var += d * d;
            }
            const double inv = 1.0 / std::sqrt(var / static_cast<double>(cols) + eps);
            for (uint32_t i = 0; i < cols; ++i) {
                double v = (xr[i] - mean) * inv;
                if (w) v *= w[i];
                if (b) v += b[i];
                yr[i] = static_cast<float>(v);
            }
        }
        return y;
    };

    struct hc_coeff {
        std::vector<float> mixed;  // [T, E]
        std::vector<float> post;   // [T, S]
        std::vector<float> comb;   // [T, S * S] (dst * S + src)
    };

    auto hc_pre = [&](const gguf_tensor * fn_t, const gguf_tensor * base_t, const gguf_tensor * scale_t) -> hc_coeff {
        hc_coeff res{};
        res.mixed.assign(static_cast<size_t>(T) * E, 0.0f);
        res.post.assign(static_cast<size_t>(T) * S, 1.0f);
        res.comb.assign(static_cast<size_t>(T) * S * S, 0.0f);
        for (uint32_t t = 0; t < T; ++t)
            for (uint32_t s = 0; s < S; ++s) res.comb[(static_cast<size_t>(t) * S + s) * S + s] = 1.0f;
        if (S <= 1u || !fn_t || !base_t || !scale_t) {
            for (uint32_t t = 0; t < T; ++t)
                std::memcpy(res.mixed.data() + static_cast<size_t>(t) * E,
                            R.data() + (static_cast<size_t>(t) * S) * E, static_cast<size_t>(E) * sizeof(float));
            return res;
        }
        // Joint RMSNorm over all S * E elements per token.
        const uint32_t flat_w = S * E;
        std::vector<float> flat_n(static_cast<size_t>(T) * flat_w);
        for (uint32_t t = 0; t < T; ++t) {
            rms_row(R.data() + static_cast<size_t>(t) * flat_w, flat_n.data() + static_cast<size_t>(t) * flat_w,
                    flat_w, nullptr, c.rms_eps);
        }
        const auto mixes = project_otf(fn_t, flat_n.data(), T);
        const auto & base = dec(base_t);
        const auto & scale = dec(scale_t);
        const uint32_t hc_out = S * S + 2u * S;
        const double heps = c.hc_eps;

        for (uint32_t t = 0; t < T; ++t) {
            const float * mx = mixes.data() + static_cast<size_t>(t) * hc_out;
            std::vector<double> pre(S);
            for (uint32_t s = 0; s < S; ++s) pre[s] = sigmoid_d(static_cast<double>(mx[s]) * scale[0] + base[s]) + heps;
            for (uint32_t d = 0; d < S; ++d)
                res.post[static_cast<size_t>(t) * S + d] =
                    static_cast<float>(2.0 * sigmoid_d(static_cast<double>(mx[S + d]) * scale[1] + base[S + d]));

            // Raw comb is SRC-MAJOR: index = 2*S + dst + S*src.
            std::vector<double> M(static_cast<size_t>(S) * S, 0.0);
            for (uint32_t src = 0; src < S; ++src) {
                double col_max = -1e300;
                std::vector<double> col(S);
                for (uint32_t dst = 0; dst < S; ++dst) {
                    const uint32_t idx = 2u * S + dst + S * src;
                    double v = static_cast<double>(mx[idx]) * scale[2] + base[idx];
                    if (std::isnan(v)) v = 0.0;
                    col[dst] = v;
                    if (v > col_max) col_max = v;
                }
                double csum = 0.0;
                for (uint32_t dst = 0; dst < S; ++dst) {
                    col[dst] = std::exp(col[dst] - col_max);
                    csum += col[dst];
                }
                for (uint32_t dst = 0; dst < S; ++dst) M[static_cast<size_t>(dst) * S + src] = col[dst] / csum + heps;
            }
            auto norm_dst = [&]() {
                for (uint32_t dst = 0; dst < S; ++dst) {
                    double rsum = heps;
                    for (uint32_t src = 0; src < S; ++src) rsum += M[static_cast<size_t>(dst) * S + src];
                    for (uint32_t src = 0; src < S; ++src) M[static_cast<size_t>(dst) * S + src] /= rsum;
                }
            };
            auto norm_src = [&]() {
                for (uint32_t src = 0; src < S; ++src) {
                    double csum = heps;
                    for (uint32_t dst = 0; dst < S; ++dst) csum += M[static_cast<size_t>(dst) * S + src];
                    for (uint32_t dst = 0; dst < S; ++dst) M[static_cast<size_t>(dst) * S + src] /= csum;
                }
            };
            const uint32_t iters = c.hc_sinkhorn_iters > 0 ? c.hc_sinkhorn_iters : 1u;
            norm_dst();
            for (uint32_t it_s = 1; it_s < iters; ++it_s) {
                norm_src();
                norm_dst();
            }
            for (uint32_t i = 0; i < S * S; ++i) res.comb[static_cast<size_t>(t) * S * S + i] = static_cast<float>(M[i]);

            for (uint32_t e = 0; e < E; ++e) {
                double acc = 0.0;
                for (uint32_t s = 0; s < S; ++s)
                    acc += pre[s] * static_cast<double>(R[(static_cast<size_t>(t) * S + s) * E + e]);
                res.mixed[static_cast<size_t>(t) * E + e] = static_cast<float>(acc);
            }
        }
        return res;
    };

    auto hc_post = [&](uint32_t il_cur, const std::vector<float> & block_out, const hc_coeff & co) {
        std::vector<float> ab_buf;
        const float * bo_base = block_out.data();
        if (ablate_active_) {
            if (q4::ablate_capture_on()) {
                q4::ablate_capture_record(T, block_out.data() + static_cast<size_t>(T - 1u) * E, E);
            } else if (steer_.n_embd == static_cast<int32_t>(E)) {
                ab_buf = block_out;
                q4::steer_rows(steer_, static_cast<int64_t>(il_cur), ab_buf.data(), T, E);
                bo_base = ab_buf.data();
            }
        }
        std::vector<float> R_new(R.size(), 0.0f);
        for (uint32_t t = 0; t < T; ++t) {
            const float * bo = bo_base + static_cast<size_t>(t) * E;
            const float * post = co.post.data() + static_cast<size_t>(t) * S;
            const float * comb = co.comb.data() + static_cast<size_t>(t) * S * S;
            for (uint32_t d = 0; d < S; ++d) {
                float * dst = R_new.data() + (static_cast<size_t>(t) * S + d) * E;
                for (uint32_t e = 0; e < E; ++e) {
                    double acc = static_cast<double>(bo[e]) * post[d];
                    for (uint32_t s = 0; s < S; ++s)
                        acc += static_cast<double>(comb[static_cast<size_t>(d) * S + s]) *
                               R[(static_cast<size_t>(t) * S + s) * E + e];
                    dst[e] = static_cast<float>(acc);
                }
            }
        }
        R.swap(R_new);
    };

    auto swiglu_clamp_vec = [&](const std::vector<float> & gate, const std::vector<float> & up, float lim) {
        std::vector<float> out(gate.size());
        for (size_t i = 0; i < gate.size(); ++i) {
            double g = gate[i];
            double u = up[i];
            if (lim > 0.0f) {
                if (g > lim) g = lim;
                if (u > lim) u = lim;
                if (u < -lim) u = -lim;
            }
            out[i] = static_cast<float>(silu_d(g) * u);
        }
        return out;
    };

    auto kda_conv_silu = [&](std::vector<float> & x, uint32_t dim, const gguf_tensor * cw_t, std::vector<float> & ring) {
        const uint32_t CK = c.ssm_conv_kernel;
        const uint32_t hist_n = CK - 1u;
        if (ring.size() != static_cast<size_t>(hist_n) * dim) ring.assign(static_cast<size_t>(hist_n) * dim, 0.0f);
        const auto & cw = dec(cw_t);
        for (uint32_t t = 0; t < T; ++t) {
            float * xr = x.data() + static_cast<size_t>(t) * dim;
            for (uint32_t ch = 0; ch < dim; ++ch) {
                const float xv = xr[ch];
                double acc = 0.0;
                for (uint32_t k = 0; k < hist_n; ++k)
                    acc += static_cast<double>(ring[static_cast<size_t>(k) * dim + ch]) *
                           static_cast<double>(cw[static_cast<size_t>(ch) * CK + k]);
                acc += static_cast<double>(xv) * static_cast<double>(cw[static_cast<size_t>(ch) * CK + hist_n]);
                for (uint32_t k = 0; k + 1u < hist_n; ++k)
                    ring[static_cast<size_t>(k) * dim + ch] = ring[static_cast<size_t>(k + 1u) * dim + ch];
                if (hist_n > 0) ring[static_cast<size_t>(hist_n - 1u) * dim + ch] = xv;
                xr[ch] = static_cast<float>(silu_d(acc));
            }
        }
    };

    auto l2_heads = [&](std::vector<float> & x, uint32_t heads, uint32_t hd) {
        for (uint32_t t = 0; t < T; ++t) {
            for (uint32_t h = 0; h < heads; ++h) {
                float * row = x.data() + (static_cast<size_t>(t) * heads + h) * hd;
                double sq = 0.0;
                for (uint32_t d = 0; d < hd; ++d) sq += static_cast<double>(row[d]) * row[d];
                const double inv = 1.0 / std::sqrt(sq + 1e-6);
                for (uint32_t d = 0; d < hd; ++d) row[d] = static_cast<float>(row[d] * inv);
            }
        }
    };

    bool persistent_mutated = false;
    auto glm_guard = maya::exec::make_scope_exit([&]() noexcept {
        if (persistent_mutated) {
            retire_verify_window();
            active_slot_poisoned_ = true;
        }
    });

    for (uint32_t il = 0; il < run_layers; ++il) {
        check_cancel();
        layer_state & st = layers[il];

        // ---- Attention sub-block ----
        const hc_coeff hc_a = hc_pre(role(il, glm53_hc_attn_fn), role(il, glm53_hc_attn_base), role(il, glm53_hc_attn_scale));
        const auto cur = rms_mat_w(hc_a.mixed, E, need(role(il, glm53_attn_norm), "glm53 attn_norm"), c.rms_eps);
        std::vector<float> attn_out;

        if (c.layer_is_kda(il)) {
            const uint32_t DK = c.kda_head_dim;
            const uint32_t DI = c.kda_inner_dim();
            auto q = project_otf(need(role(il, glm53_kda_q), "glm53 kda_q"), cur.data(), T);
            auto k = project_otf(need(role(il, glm53_kda_k), "glm53 kda_k"), cur.data(), T);
            auto v = project_otf(need(role(il, glm53_kda_v), "glm53 kda_v"), cur.data(), T);
            persistent_mutated = true;
            kda_conv_silu(q, DI, need(role(il, glm53_kda_conv_q), "glm53 conv_q"), st.glm53_q_ring);
            kda_conv_silu(k, DI, need(role(il, glm53_kda_conv_k), "glm53 conv_k"), st.glm53_k_ring);
            kda_conv_silu(v, DI, need(role(il, glm53_kda_conv_v), "glm53 conv_v"), st.glm53_v_ring);
            l2_heads(q, H, DK);
            l2_heads(k, H, DK);

            const auto fa = project_otf(need(role(il, glm53_kda_f_a), "glm53 f_a"), cur.data(), T);
            const auto fb = project_otf(need(role(il, glm53_kda_f_b), "glm53 f_b"), fa.data(), T);
            const auto & dt_b = dec(need(role(il, glm53_kda_dt_bias), "glm53 dt_bias"));
            const auto & ssm_a = dec(need(role(il, glm53_kda_a), "glm53 ssm_a"));
            const auto beta_raw = project_otf(need(role(il, glm53_kda_beta), "glm53 beta"), cur.data(), T);

            std::vector<float> g1(static_cast<size_t>(T) * DI);
            for (uint32_t t = 0; t < T; ++t) {
                for (uint32_t h = 0; h < H; ++h) {
                    for (uint32_t d = 0; d < DK; ++d) {
                        const size_t col = static_cast<size_t>(h) * DK + d;
                        const double lin = static_cast<double>(fb[static_cast<size_t>(t) * DI + col]) + dt_b[col];
                        g1[static_cast<size_t>(t) * DI + col] =
                            static_cast<float>(static_cast<double>(c.kda_gate_lower_bound) * sigmoid_d(-lin * ssm_a[h]));
                    }
                }
            }
            if (!st.glm53_kda_init || st.glm53_kda_s.size() != static_cast<size_t>(H) * DK * DK) {
                st.glm53_kda_s.assign(static_cast<size_t>(H) * DK * DK, 0.0f);
                st.glm53_kda_init = true;
            }
            const double o_scale = 1.0 / std::sqrt(static_cast<double>(DK));
            std::vector<float> kda_y(static_cast<size_t>(T) * DI, 0.0f);
            for (uint32_t t = 0; t < T; ++t) {
                for (uint32_t h = 0; h < H; ++h) {
                    const size_t off = (static_cast<size_t>(t) * H + h) * DK;
                    const double beta_h = sigmoid_d(beta_raw[static_cast<size_t>(t) * H + h]);
                    float * S_h = st.glm53_kda_s.data() + static_cast<size_t>(h) * DK * DK;
                    for (uint32_t i = 0; i < DK; ++i) {
                        const double eg = std::exp(static_cast<double>(g1[off + i]));
                        for (uint32_t j = 0; j < DK; ++j)
                            S_h[static_cast<size_t>(i) * DK + j] = static_cast<float>(S_h[static_cast<size_t>(i) * DK + j] * eg);
                    }
                    std::vector<double> delta(DK, 0.0);
                    for (uint32_t j = 0; j < DK; ++j) {
                        double u = 0.0;
                        for (uint32_t i = 0; i < DK; ++i) u += static_cast<double>(S_h[static_cast<size_t>(i) * DK + j]) * k[off + i];
                        delta[j] = (static_cast<double>(v[off + j]) - u) * beta_h;
                    }
                    for (uint32_t i = 0; i < DK; ++i) {
                        const double ki = k[off + i];
                        for (uint32_t j = 0; j < DK; ++j)
                            S_h[static_cast<size_t>(i) * DK + j] =
                                static_cast<float>(static_cast<double>(S_h[static_cast<size_t>(i) * DK + j]) + ki * delta[j]);
                    }
                    for (uint32_t j = 0; j < DK; ++j) {
                        double o = 0.0;
                        for (uint32_t i = 0; i < DK; ++i) o += static_cast<double>(S_h[static_cast<size_t>(i) * DK + j]) * q[off + i];
                        kda_y[off + j] = static_cast<float>(o * o_scale);
                    }
                }
            }
            const auto ga = project_otf(need(role(il, glm53_kda_g_a), "glm53 g_a"), cur.data(), T);
            const auto gb = project_otf(need(role(il, glm53_kda_g_b), "glm53 g_b"), ga.data(), T);
            const auto & knw = dec(need(role(il, glm53_kda_norm), "glm53 ssm_norm"));
            std::vector<float> gated(static_cast<size_t>(T) * DI);
            for (uint32_t t = 0; t < T; ++t) {
                for (uint32_t h = 0; h < H; ++h) {
                    const size_t off = (static_cast<size_t>(t) * H + h) * DK;
                    rms_row(kda_y.data() + off, gated.data() + off, DK, knw.data(), c.rms_eps);
                    for (uint32_t d = 0; d < DK; ++d)
                        gated[off + d] = static_cast<float>(gated[off + d] * sigmoid_d(gb[off + d]));
                }
            }
            attn_out = project_otf(need(role(il, glm53_kda_out), "glm53 kda_out"), gated.data(), T);
        } else {
            // NoPE Absorbed-MLA + DSA kpool indexer.
            const uint32_t QR = c.q_lora_rank;
            const uint32_t KVR = c.kv_lora_rank;
            const uint32_t MK = c.mla_key_dim_mla;
            const uint32_t MV = c.mla_val_dim_mla;
            const uint32_t IH = c.indexer_heads;
            const uint32_t ID = c.indexer_key_dim;
            const uint32_t KP = c.indexer_kpool;

            const auto qa_raw = project_otf(need(role(il, glm53_mla_q_a), "glm53 mla_q_a"), cur.data(), T);
            const auto qr = rms_mat_w(qa_raw, QR, need(role(il, glm53_mla_q_a_norm), "glm53 mla_q_a_norm"), c.rms_eps);
            const auto q = project_otf(need(role(il, glm53_mla_q_b), "glm53 mla_q_b"), qr.data(), T);

            const gguf_tensor * wkb = need(role(il, glm53_mla_k_b), "glm53 attn_k_b");
            std::vector<float> q_abs(static_cast<size_t>(T) * H * KVR, 0.0f);
            for (uint32_t t = 0; t < T; ++t) {
                for (uint32_t h = 0; h < H; ++h) {
                    mvec_slice_otf(wkb, h, q.data() + (static_cast<size_t>(t) * H + h) * MK,
                                   q_abs.data() + (static_cast<size_t>(t) * H + h) * KVR);
                }
            }

            const auto kva_raw = project_otf(need(role(il, glm53_mla_kv_a_mqa), "glm53 kv_a_mqa"), cur.data(), T);
            const auto kv_cmpr = rms_mat_w(kva_raw, KVR, need(role(il, glm53_mla_kv_a_norm), "glm53 kv_a_norm"), c.rms_eps);
            const auto iq = project_otf(need(role(il, glm53_idx_attn_q_b), "glm53 idx_q_b"), qr.data(), T);
            const auto ik_raw = project_otf(need(role(il, glm53_idx_attn_k), "glm53 idx_k"), cur.data(), T);
            const auto ik = layernorm_mat(ik_raw, ID, need(role(il, glm53_idx_k_norm), "glm53 idx_k_norm"),
                                          role(il, glm53_idx_k_norm_bias), c.norm_eps);
            const gguf_tensor * w_ig = role(il, glm53_idx_comp_gate);
            const std::vector<float> ig = w_ig ? project_otf(w_ig, cur.data(), T) : std::vector<float>(static_cast<size_t>(T) * ID, 0.0f);
            const auto iw = project_otf(need(role(il, glm53_idx_proj), "glm53 idx_proj"), cur.data(), T);

            const uint32_t seq = position + T;
            persistent_mutated = true;
            maya::kv::Store * glm_store = nullptr;
            if (kv_ring_on) {
                glm_store = &ensure_kv_store(st, 1u, KVR);
                std::vector<float> kpad(st.kv_store_pad, 0.0f), vpad(st.kv_store_pad, 0.0f);
                for (uint32_t t = 0; t < T; ++t) {
                    std::memcpy(kpad.data(), kv_cmpr.data() + static_cast<size_t>(t) * KVR,
                                static_cast<size_t>(KVR) * sizeof(float));
                    std::memcpy(vpad.data(), kv_cmpr.data() + static_cast<size_t>(t) * KVR,
                                static_cast<size_t>(KVR) * sizeof(float));
                    glm_store->append(kpad.data(), vpad.data());
                }
            } else {
                st.glm53_lat_cache.resize(static_cast<size_t>(seq) * KVR);
                std::memcpy(st.glm53_lat_cache.data() + static_cast<size_t>(position) * KVR, kv_cmpr.data(),
                            kv_cmpr.size() * sizeof(float));
            }
            st.glm53_ik_cache.resize(static_cast<size_t>(seq) * ID);
            st.glm53_ig_cache.resize(static_cast<size_t>(seq) * ID);
            std::memcpy(st.glm53_ik_cache.data() + static_cast<size_t>(position) * ID, ik.data(),
                        ik.size() * sizeof(float));
            std::memcpy(st.glm53_ig_cache.data() + static_cast<size_t>(position) * ID, ig.data(),
                        ig.size() * sizeof(float));

            const uint32_t n_pools = seq / KP;
            const gguf_tensor * ape_t = role(il, glm53_idx_comp_ape);
            const float * ape = ape_t ? dec(ape_t).data() : nullptr;
            std::vector<float> pool_k(static_cast<size_t>(n_pools) * ID, 0.0f);
            for (uint32_t p_i = 0; p_i < n_pools; ++p_i) {
                for (uint32_t e = 0; e < ID; ++e) {
                    std::vector<double> lg(KP);
                    double mx = -1e300;
                    for (uint32_t m = 0; m < KP; ++m) {
                        const uint32_t row = p_i * KP + m;
                        double v = st.glm53_ig_cache[static_cast<size_t>(row) * ID + e];
                        if (ape) v += ape[static_cast<size_t>(m) * ID + e];
                        if (std::isnan(v)) v = 0.0;
                        lg[m] = v;
                        if (v > mx) mx = v;
                    }
                    double denom = 0.0;
                    for (uint32_t m = 0; m < KP; ++m) {
                        lg[m] = std::exp(lg[m] - mx);
                        denom += lg[m];
                    }
                    double acc = 0.0;
                    for (uint32_t m = 0; m < KP; ++m)
                        acc += (lg[m] / denom) * st.glm53_ik_cache[static_cast<size_t>(p_i * KP + m) * ID + e];
                    pool_k[static_cast<size_t>(p_i) * ID + e] = static_cast<float>(acc);
                }
            }

            const double iw_scale = 1.0 / std::sqrt(static_cast<double>(ID) * static_cast<double>(IH));
            const double mla_scale = 1.0 / std::sqrt(static_cast<double>(MK));
            const uint32_t top_pools = std::max(1u, c.indexer_top_k / KP);
            const uint32_t n_sel = top_pools * KP + (c.idx_select_tail ? (KP - 1u) : 0u);
            std::vector<float> ctx(static_cast<size_t>(T) * H * KVR, 0.0f);
            std::vector<float> fk_buf, fv_buf;
            if (glm_store) {
                fk_buf.resize(st.kv_store_pad);
                fv_buf.resize(st.kv_store_pad);
            }

            for (uint32_t t = 0; t < T; ++t) {
                const uint32_t pos = position + t;
                const uint32_t n_vis = std::min(n_pools, (pos + 1u) / KP);
                std::vector<double> sc(n_vis, 0.0);
                for (uint32_t p_i = 0; p_i < n_vis; ++p_i) {
                    const float * pkp = pool_k.data() + static_cast<size_t>(p_i) * ID;
                    double acc = 0.0;
                    for (uint32_t ih = 0; ih < IH; ++ih) {
                        const float * iqh = iq.data() + (static_cast<size_t>(t) * IH + ih) * ID;
                        const double dot = dot_d(iqh, pkp, ID);
                        if (dot > 0.0) acc += dot * (static_cast<double>(iw[static_cast<size_t>(t) * IH + ih]) * iw_scale);
                    }
                    if (std::isnan(acc)) acc = -1e38;
                    sc[p_i] = acc;
                }
                std::vector<int32_t> cells(n_sel, -1);
                for (uint32_t p_i = 0; p_i < n_vis; ++p_i) {
                    uint32_t rank = 0;
                    for (uint32_t q_i = 0; q_i < n_vis; ++q_i) {
                        if (sc[q_i] > sc[p_i] || (q_i < p_i && sc[q_i] == sc[p_i])) ++rank;
                    }
                    if (rank < top_pools) {
                        for (uint32_t m = 0; m < KP; ++m) cells[static_cast<size_t>(rank) * KP + m] = static_cast<int32_t>(p_i * KP + m);
                    }
                }
                if (c.idx_select_tail) {
                    for (uint32_t m = 0; m + 1u < KP; ++m) {
                        const uint32_t cell = n_vis * KP + m;
                        if (cell <= pos) cells[static_cast<size_t>(top_pools) * KP + m] = static_cast<int32_t>(cell);
                    }
                }
                std::vector<int32_t> valid;
                valid.reserve(n_sel);
                for (int32_t cid : cells) if (cid >= 0) valid.push_back(cid);
                std::vector<float> ring_lat;
                if (glm_store) {
                    ring_lat.resize(valid.size() * KVR);
                    for (size_t k_i = 0; k_i < valid.size(); ++k_i) {
                        glm_store->fetch(static_cast<uint64_t>(valid[k_i]), fk_buf.data(), fv_buf.data(), true);
                        std::memcpy(ring_lat.data() + k_i * KVR, fk_buf.data(), static_cast<size_t>(KVR) * sizeof(float));
                    }
                }
                std::vector<double> att(valid.size(), 0.0);
                for (uint32_t h = 0; h < H; ++h) {
                    const float * qah = q_abs.data() + (static_cast<size_t>(t) * H + h) * KVR;
                    for (size_t k_i = 0; k_i < valid.size(); ++k_i) {
                        const float * lat = glm_store
                                                ? (ring_lat.data() + k_i * KVR)
                                                : (st.glm53_lat_cache.data() + static_cast<size_t>(valid[k_i]) * KVR);
                        att[k_i] = dot_d(qah, lat, KVR) * mla_scale;
                    }
                    softmax_d(att);
                    float * dst = ctx.data() + (static_cast<size_t>(t) * H + h) * KVR;
                    for (uint32_t r = 0; r < KVR; ++r) {
                        double acc = 0.0;
                        for (size_t k_i = 0; k_i < valid.size(); ++k_i) {
                            const float lv = glm_store
                                                 ? ring_lat[k_i * KVR + r]
                                                 : st.glm53_lat_cache[static_cast<size_t>(valid[k_i]) * KVR + r];
                            acc += att[k_i] * lv;
                        }
                        dst[r] = static_cast<float>(acc);
                    }
                }
            }
            const gguf_tensor * wvb = need(role(il, glm53_mla_v_b), "glm53 attn_v_b");
            std::vector<float> attn_h(static_cast<size_t>(T) * H * MV, 0.0f);
            for (uint32_t t = 0; t < T; ++t) {
                for (uint32_t h = 0; h < H; ++h) {
                    mvec_slice_otf(wvb, h, ctx.data() + (static_cast<size_t>(t) * H + h) * KVR,
                                   attn_h.data() + (static_cast<size_t>(t) * H + h) * MV);
                }
            }
            attn_out = project_otf(need(role(il, glm53_mla_out), "glm53 mla_out"), attn_h.data(), T);
        }
        hc_post(il, attn_out, hc_a);

        // ---- FFN sub-block ----
        const hc_coeff hc_f = hc_pre(role(il, glm53_hc_ffn_fn), role(il, glm53_hc_ffn_base), role(il, glm53_hc_ffn_scale));
        const auto ffn_in = rms_mat_w(hc_f.mixed, E, need(role(il, glm53_ffn_norm), "glm53 ffn_norm"), c.rms_eps);
        std::vector<float> ffn_out(static_cast<size_t>(T) * E, 0.0f);

        if (c.layer_is_dense(il)) {
            const auto g = project_otf(need(role(il, glm53_ffn_gate), "glm53 ffn_gate"), ffn_in.data(), T);
            const auto u = project_otf(need(role(il, glm53_ffn_up), "glm53 ffn_up"), ffn_in.data(), T);
            const auto act = swiglu_clamp_vec(g, u, c.swiglu_clamp_shexp);
            ffn_out = project_otf(need(role(il, glm53_ffn_down), "glm53 ffn_down"), act.data(), T);
        } else {
            // MoE routed experts + shared expert.
            const uint32_t NE_c = c.n_expert;
            const uint32_t K = std::min(c.n_expert_used, NE_c);
            const uint32_t FF = c.n_ff;
            const auto rlogits = project_otf(need(role(il, glm53_ffn_gate_inp), "glm53 ffn_gate_inp"), ffn_in.data(), T);
            const gguf_tensor * rb_t = role(il, glm53_exp_probs_b);
            const float * rb = rb_t ? dec(rb_t).data() : nullptr;
            const gguf_tensor * w_gu = role(il, glm53_ffn_gate_up_exps);
            const gguf_tensor * w_g = w_gu ? nullptr : need(role(il, glm53_ffn_gate_exps), "glm53 gate_exps");
            const gguf_tensor * w_u = w_gu ? nullptr : need(role(il, glm53_ffn_up_exps), "glm53 up_exps");
            const gguf_tensor * w_d = need(role(il, glm53_ffn_down_exps), "glm53 down_exps");

            std::vector<float> eg(FF), eu(FF), egu(2u * FF), eact(FF), eout(E);
            for (uint32_t t = 0; t < T; ++t) {
                std::vector<double> probs(NE_c), sel(NE_c);
                std::vector<uint32_t> idx(NE_c);
                for (uint32_t e = 0; e < NE_c; ++e) {
                    idx[e] = e;
                    double p = sigmoid_d(rlogits[static_cast<size_t>(t) * NE_c + e]);
                    if (std::isnan(p)) p = 0.0;
                    probs[e] = p;
                    double sv = rb ? (p + rb[e]) : p;
                    if (std::isnan(sv)) sv = -1e38;
                    sel[e] = sv;
                }
                std::partial_sort(idx.begin(), idx.begin() + K, idx.end(),
                                  [&](uint32_t a, uint32_t b) { return sel[a] != sel[b] ? sel[a] > sel[b] : a < b; });
                double wsum = 0.0;
                for (uint32_t k_i = 0; k_i < K; ++k_i) wsum += probs[idx[k_i]];
                const double inv = c.expert_weights_norm ? (1.0 / std::max(wsum, 6.103515625e-5)) : 1.0;

                const float * xt = ffn_in.data() + static_cast<size_t>(t) * E;
                float * yt = ffn_out.data() + static_cast<size_t>(t) * E;
                for (uint32_t k_i = 0; k_i < K; ++k_i) {
                    const uint32_t ex = idx[k_i];
                    const double wt = probs[ex] * inv * static_cast<double>(c.expert_weights_scale);
                    if (w_gu) {
                        mvec_slice_otf(w_gu, ex, xt, egu.data());
                        std::memcpy(eg.data(), egu.data(), FF * sizeof(float));
                        std::memcpy(eu.data(), egu.data() + FF, FF * sizeof(float));
                    } else {
                        mvec_slice_otf(w_g, ex, xt, eg.data());
                        mvec_slice_otf(w_u, ex, xt, eu.data());
                    }
                    for (uint32_t i = 0; i < FF; ++i) {
                        double gv = eg[i], uv = eu[i];
                        if (c.swiglu_clamp_exp > 0.0f) {
                            if (gv > c.swiglu_clamp_exp) gv = c.swiglu_clamp_exp;
                            if (uv > c.swiglu_clamp_exp) uv = c.swiglu_clamp_exp;
                            if (uv < -c.swiglu_clamp_exp) uv = -c.swiglu_clamp_exp;
                        }
                        eact[i] = static_cast<float>(silu_d(gv) * uv);
                    }
                    mvec_slice_otf(w_d, ex, eact.data(), eout.data());
                    for (uint32_t i = 0; i < E; ++i) yt[i] = static_cast<float>(yt[i] + wt * eout[i]);
                }
            }
            // Shared expert.
            const auto sg = project_otf(need(role(il, glm53_ffn_gate_shexp), "glm53 gate_shexp"), ffn_in.data(), T);
            const auto su = project_otf(need(role(il, glm53_ffn_up_shexp), "glm53 up_shexp"), ffn_in.data(), T);
            const auto sact = swiglu_clamp_vec(sg, su, c.swiglu_clamp_shexp);
            const auto sout = project_otf(need(role(il, glm53_ffn_down_shexp), "glm53 down_shexp"), sact.data(), T);
            for (size_t i = 0; i < ffn_out.size(); ++i) ffn_out[i] += sout[i];
        }
        hc_post(il, ffn_out, hc_f);
    }

    // Final readout: mean across HC streams for last token -> RMSNorm -> output projection.
    std::vector<float> h_last(E, 0.0f);
    for (uint32_t e = 0; e < E; ++e) {
        double acc = 0.0;
        for (uint32_t s = 0; s < S; ++s) acc += R[(static_cast<size_t>(T - 1u) * S + s) * E + e];
        h_last[e] = static_cast<float>(acc / static_cast<double>(S));
    }
    std::vector<float> hn(E);
    rms_row(h_last.data(), hn.data(), E, dec(out_norm).data(), c.rms_eps);
    std::vector<float> logits(V);
    mvec_slice_otf(out_w, 0, hn.data(), logits.data());
    for (float l : logits) {
        if (!std::isfinite(l)) throw std::runtime_error("CPU reference(glm53): non-finite logits");
    }
    position += T;
    ++steps;
    glm_guard.dismiss();
    return logits;
}

void cpu_model::impl::init_ds4_real() {
    const std::string p = "deepseek41.";
    ds4_cfg_ = ds4_cpu_cfg{};
    uint32_t u = 0;
    float f = 0.0f;
    if (source.get_u32(p + "block_count", u)) ds4_cfg_.n_layer = u;
    if (source.get_u32(p + "embedding_length", u)) ds4_cfg_.n_embd = u;
    if (source.get_u32(p + "attention.head_count", u)) ds4_cfg_.n_head = u;
    if (source.get_u32(p + "attention.head_count_kv", u)) ds4_cfg_.n_kv_head = u;
    if (source.get_u32(p + "attention.key_length", u)) ds4_cfg_.kv_lora_rank = u;
    ds4_cfg_.qk_head_dim = ds4_cfg_.kv_lora_rank;
    if (source.get_u32(p + "attention.qk_head_dim", u)) ds4_cfg_.qk_head_dim = u;
    ds4_cfg_.q_lora_rank = ds4_cfg_.kv_lora_rank;
    if (source.get_u32(p + "attention.q_lora_rank", u)) ds4_cfg_.q_lora_rank = u;
    ds4_cfg_.out_lora_rank = 0;
    ds4_cfg_.out_group_count = 1;
    if (source.get_u32(p + "attention.output_lora_rank", u)) ds4_cfg_.out_lora_rank = u;
    if (source.get_u32(p + "attention.output_group_count", u)) ds4_cfg_.out_group_count = u;
    if (source.get_u32(p + "rope.dimension_count", u)) ds4_cfg_.n_rot = u;
    if (source.get_u32(p + "attention.sliding_window", u)) ds4_cfg_.sliding_window = u;
    if (source.get_u32(p + "attention.indexer.head_count", u)) ds4_cfg_.indexer_heads = u;
    if (source.get_u32(p + "attention.indexer.key_length", u)) ds4_cfg_.indexer_dim = u;
    if (source.get_u32(p + "attention.indexer.top_k", u)) ds4_cfg_.indexer_top_k = u;
    if (source.get_u32(p + "attention.indexer.candidate_block_size", u)) ds4_cfg_.candidate_block_size = u;
    if (source.get_u32(p + "attention.indexer.candidate_source_layer", u))
        ds4_cfg_.candidate_source_layer = static_cast<int32_t>(u);
    if (source.get_u32(p + "attention.indexer.candidate_top_k_blocks", u)) ds4_cfg_.candidate_top_k_blocks = u;
    if (source.get_u32(p + "expert_count", u)) ds4_cfg_.n_expert = u;
    if (source.get_u32(p + "expert_used_count", u)) ds4_cfg_.n_expert_used = u;
    if (source.get_u32(p + "expert_feed_forward_length", u)) ds4_cfg_.n_ff = u;
    else if (source.get_u32(p + "feed_forward_length", u)) ds4_cfg_.n_ff = u;
    if (source.get_u32(p + "hyper_connection.count", u)) ds4_cfg_.hc_mult = u;
    if (source.get_u32(p + "hyper_connection.sinkhorn_iterations", u)) ds4_cfg_.hc_sinkhorn_iters = u;
    if (source.get_f32(p + "hyper_connection.epsilon", f)) ds4_cfg_.hc_eps = f;
    if (source.get_u32(p + "engram.max_ngram_size", u)) ds4_cfg_.engram_max_ngram = u;
    else if (source.get_u32(p + "ple.ngram_size", u)) ds4_cfg_.engram_max_ngram = u;
    if (source.get_u32(p + "engram.head_count", u)) ds4_cfg_.engram_heads = u;
    else if (source.get_u32(p + "ple.heads_per_ngram", u)) ds4_cfg_.engram_heads = u;
    if (source.get_u32(p + "engram.head_dim", u)) ds4_cfg_.engram_head_dim = u;
    else if (source.get_u32(p + "embedding_length_per_layer_input", u)) ds4_cfg_.engram_head_dim = u;
    else if (source.get_u32(p + "ple.head_dim", u)) ds4_cfg_.engram_head_dim = u;
    else if (const gguf_tensor * pte = source.file().tensor("per_layer_token_embd.weight");
             pte && pte->n_dims == 2 && pte->ne[0] > 0) {
        ds4_cfg_.engram_head_dim = static_cast<uint32_t>(pte->ne[0]);
    }
    if (source.get_u32(p + "engram.pad_token_id", u)) ds4_cfg_.engram_pad_token_id = u;
    else if (source.get_u32(p + "ple.pad_token_id", u)) ds4_cfg_.engram_pad_token_id = u;
    if (source.get_f32(p + "attention.layer_norm_rms_epsilon", f)) ds4_cfg_.rms_eps = f;
    if (source.get_f32(p + "rope.freq_base", f)) ds4_cfg_.rope_theta = f;
    ds4_cfg_.compress_rope_theta = ds4_cfg_.rope_theta;
    if (source.get_f32(p + "attention.compress_rope_freq_base", f)) ds4_cfg_.compress_rope_theta = f;
    if (source.get_f32(p + "rope.scaling.factor", f)) ds4_cfg_.rope_scale_factor = f;
    if (source.get_u32(p + "rope.scaling.original_context_length", u)) ds4_cfg_.rope_orig_ctx = u;
    if (source.get_f32(p + "rope.scaling.yarn_beta_fast", f)) ds4_cfg_.yarn_beta_fast = f;
    if (source.get_f32(p + "rope.scaling.yarn_beta_slow", f)) ds4_cfg_.yarn_beta_slow = f;
    if (source.get_f32(p + "expert_weights_scale", f)) ds4_cfg_.expert_weights_scale = f;

    std::vector<float> clamp_arr;
    if (ds4_read_f32_kv_cpu(source.file(), p + "swiglu_clamp_exp", clamp_arr) && !clamp_arr.empty())
        ds4_cfg_.swiglu_limit = clamp_arr[0];

    auto read_u32_vec = [&](const std::string & k, std::vector<uint32_t> & dst) {
        std::vector<uint64_t> tmp;
        if (source.get_array(k, tmp)) {
            dst.clear();
            dst.reserve(tmp.size());
            for (uint64_t v : tmp) dst.push_back(static_cast<uint32_t>(v));
        }
    };
    read_u32_vec(p + "attention.compress_ratios", ds4_cfg_.compress_ratios);
    read_u32_vec(p + "engram.layers", ds4_cfg_.engram_layers);
    if (ds4_cfg_.engram_layers.empty()) {
        read_u32_vec(p + "ple.layers", ds4_cfg_.engram_layers);
    }
    read_u32_vec(p + "attention.kv_source_layers", ds4_cfg_.kv_source_layers);
    read_u32_vec(p + "attention.indexer.source_layers", ds4_cfg_.indexer_source_layers);
    ds4_read_i32_kv_cpu(source.file(), p + "engram.token_map", ds4_cfg_.engram_token_map);
    if (!ds4_read_i64_kv_cpu(source.file(), p + "engram.multipliers", ds4_cfg_.engram_multipliers)) {
        ds4_read_i64_kv_cpu(source.file(), p + "ple.layer_multipliers", ds4_cfg_.engram_multipliers);
    }
    if (!ds4_read_i64_kv_cpu(source.file(), p + "engram.primes", ds4_cfg_.engram_primes)) {
        ds4_read_i64_kv_cpu(source.file(), p + "ple.head_vocab_sizes", ds4_cfg_.engram_primes);
    }
    if (!ds4_read_i64_kv_cpu(source.file(), p + "engram.offsets", ds4_cfg_.engram_offsets)) {
        ds4_read_i64_kv_cpu(source.file(), p + "ple.head_offsets", ds4_cfg_.engram_offsets);
    }

    // Fail loudly if Engram/PLE tensors or metadata exist but fail to bind completely.
    bool has_any_engram_tensor = (source.file().tensor("per_layer_token_embd.weight") != nullptr);
    for (uint32_t il = 0; il < ds4_cfg_.n_layer; ++il) {
        const std::string ep = "blk." + std::to_string(il) + ".";
        if (source.file().tensor(ep + "engram_kv.weight") || source.file().tensor(ep + "engram_gate.weight") ||
            source.file().tensor(ep + "engram_embd.weight")) {
            has_any_engram_tensor = true;
            if (std::find(ds4_cfg_.engram_layers.begin(), ds4_cfg_.engram_layers.end(), il) ==
                ds4_cfg_.engram_layers.end()) {
                throw std::runtime_error("CPU reference(ds4): layer " + std::to_string(il) +
                                         " carries Engram tensors but is absent from engram.layers / ple.layers");
            }
        }
    }
    const bool has_any_engram_meta =
        !ds4_cfg_.engram_multipliers.empty() || !ds4_cfg_.engram_primes.empty() ||
        !ds4_cfg_.engram_offsets.empty() || !ds4_cfg_.engram_token_map.empty() ||
        (source.view().has_key_prefix &&
         (source.view().has_key_prefix(source.view().context, "deepseek41.engram.") == 1 ||
          source.view().has_key_prefix(source.view().context, "deepseek41.ple.") == 1));
    if (ds4_cfg_.engram_layers.empty()) {
        if (has_any_engram_tensor || has_any_engram_meta) {
            throw std::runtime_error(
                "CPU reference(ds4): Engram/PLE tensors or metadata present, but no Engram layers were declared");
        }
    } else {
        const size_t n_eg = ds4_cfg_.engram_layers.size();
        const uint32_t ngram = ds4_cfg_.engram_max_ngram;
        if (ngram < 2u || ngram > 8u || ds4_cfg_.engram_heads == 0u || ds4_cfg_.engram_head_dim == 0u) {
            throw std::runtime_error("CPU reference(ds4): invalid Engram/PLE geometry");
        }
        const size_t cols = static_cast<size_t>(ngram - 1u) * static_cast<size_t>(ds4_cfg_.engram_heads);
        ds4_cfg_.engram_base_offsets.assign(n_eg, 0);
        ds4_cfg_.engram_part_rows.assign(n_eg, 0);

        size_t bound_embd = 0;
        size_t shared_embd = 0;
        int64_t shared_rows = 0;
        for (size_t li = 0; li < n_eg; ++li) {
            const uint32_t il = ds4_cfg_.engram_layers[li];
            if (il >= ds4_cfg_.n_layer) {
                throw std::runtime_error("CPU reference(ds4): Engram layer index out of range");
            }
            const gguf_tensor * ekv_t = role(il, ds4_engram_kv);
            const gguf_tensor * egw_t = role(il, ds4_engram_gate);
            if (!ekv_t || !egw_t) {
                throw std::runtime_error("CPU reference(ds4): missing bound engram_kv or engram_gate on layer " +
                                         std::to_string(il));
            }
            const gguf_tensor * eemb_t = role(il, ds4_engram_embd);
            if (eemb_t) {
                ++bound_embd;
                if (eemb_t->name == "per_layer_token_embd.weight") {
                    ++shared_embd;
                    shared_rows = eemb_t->ne[1];
                }
                if (eemb_t->type == 43u || eemb_t->type == 67u) {
                    if ((ds4_cfg_.engram_head_dim % 32u) != 0u) {
                        throw std::runtime_error("CPU reference(ds4): packed MXFP8 Engram head_dim not divisible by 32");
                    }
                    const uint64_t mxfp8_rb = static_cast<uint64_t>(ds4_cfg_.engram_head_dim / 32u) * 33ull;
                    const uint64_t need_bytes = mxfp8_rb * static_cast<uint64_t>(eemb_t->ne[1]);
                    if (eemb_t->nbytes < need_bytes) {
                        throw std::runtime_error(
                            "CPU reference(ds4): packed MXFP8 Engram table " + eemb_t->name + " truncated (" +
                            std::to_string(eemb_t->nbytes) + " < " + std::to_string(need_bytes) + " bytes)");
                    }
                } else {
                    const uint64_t rb = q4::row_bytes(eemb_t->type, eemb_t->ne[0]);
                    if (eemb_t->nbytes < rb * static_cast<uint64_t>(eemb_t->ne[1])) {
                        throw std::runtime_error("CPU reference(ds4): Engram table " + eemb_t->name + " truncated");
                    }
                }
            }
        }
        if (bound_embd != 0 && bound_embd != n_eg) {
            throw std::runtime_error("CPU reference(ds4): incomplete Engram embedding bindings across layers");
        }
        if (shared_embd != 0 && shared_embd != n_eg) {
            throw std::runtime_error("CPU reference(ds4): mixed shared and layer-local Engram embedding tables");
        }
        if (bound_embd == 0 &&
            (source.file().tensor("per_layer_token_embd.weight") != nullptr || !ds4_cfg_.engram_multipliers.empty() ||
             !ds4_cfg_.engram_primes.empty() || !ds4_cfg_.engram_offsets.empty())) {
            throw std::runtime_error(
                "CPU reference(ds4): Engram hash metadata or per_layer_token_embd.weight present but unbound");
        }
        if (bound_embd == n_eg) {
            if (ds4_cfg_.engram_multipliers.size() != n_eg * ngram ||
                ds4_cfg_.engram_primes.size() != n_eg * cols ||
                ds4_cfg_.engram_offsets.size() != n_eg * cols) {
                throw std::runtime_error("CPU reference(ds4): incomplete Engram/PLE hash metadata arrays");
            }
            if (shared_embd == n_eg) {
                ds4_cfg_.engram_shared_table = true;
                std::vector<int64_t> min_off(n_eg, std::numeric_limits<int64_t>::max());
                std::vector<int64_t> max_end(n_eg, 0);
                for (size_t li = 0; li < n_eg; ++li) {
                    for (size_t c = 0; c < cols; ++c) {
                        const int64_t off = ds4_cfg_.engram_offsets[li * cols + c];
                        const int64_t pr = ds4_cfg_.engram_primes[li * cols + c];
                        if (off < 0 || pr <= 0 || pr > std::numeric_limits<int64_t>::max() - off) {
                            throw std::runtime_error("CPU reference(ds4): invalid PLE head_offsets/head_vocab_sizes");
                        }
                        if (off < min_off[li]) min_off[li] = off;
                        if (off + pr > max_end[li]) max_end[li] = off + pr;
                    }
                }
                bool offsets_global = true;
                if (n_eg > 1u) {
                    if (min_off[1] >= max_end[0]) {
                        offsets_global = true;
                        for (size_t li = 1; li < n_eg; ++li) {
                            if (min_off[li] < max_end[li - 1]) {
                                throw std::runtime_error(
                                    "CPU reference(ds4): overlapping global PLE head_offsets across layers");
                            }
                        }
                    } else if (min_off[1] == 0) {
                        offsets_global = false;
                        for (size_t li = 0; li < n_eg; ++li) {
                            if (min_off[li] != 0) {
                                throw std::runtime_error(
                                    "CPU reference(ds4): inconsistent per-layer PLE head_offsets (expected base 0)");
                            }
                        }
                    } else {
                        throw std::runtime_error(
                            "CPU reference(ds4): ambiguous PLE head_offsets between layer 0 and layer 1");
                    }
                }
                ds4_cfg_.engram_offsets_global = offsets_global;
                int64_t total_required = 0;
                if (offsets_global) {
                    for (size_t li = 0; li < n_eg; ++li) {
                        ds4_cfg_.engram_part_rows[li] = max_end[li] - min_off[li];
                        ds4_cfg_.engram_base_offsets[li] = 0;
                        if (max_end[li] > total_required) total_required = max_end[li];
                    }
                } else {
                    int64_t cursor = 0;
                    for (size_t li = 0; li < n_eg; ++li) {
                        ds4_cfg_.engram_part_rows[li] = max_end[li];
                        ds4_cfg_.engram_base_offsets[li] = cursor;
                        cursor += max_end[li];
                    }
                    total_required = cursor;
                }
                if (total_required <= 0 || total_required > shared_rows) {
                    throw std::runtime_error(
                        "CPU reference(ds4): PLE partitions exceed per_layer_token_embd.weight row count");
                }
            } else {
                for (size_t li = 0; li < n_eg; ++li) {
                    const gguf_tensor * eemb_t = role(ds4_cfg_.engram_layers[li], ds4_engram_embd);
                    ds4_cfg_.engram_part_rows[li] = eemb_t->ne[1];
                    ds4_cfg_.engram_base_offsets[li] = 0;
                    for (size_t c = 0; c < cols; ++c) {
                        const int64_t off = ds4_cfg_.engram_offsets[li * cols + c];
                        const int64_t pr = ds4_cfg_.engram_primes[li * cols + c];
                        if (off < 0 || pr <= 0 || off + pr > eemb_t->ne[1]) {
                            throw std::runtime_error(
                                "CPU reference(ds4): Engram offsets/primes exceed layer-local table rows");
                        }
                    }
                }
            }
        }
    }

    if (ds4_cfg_.hc_mult < 1u || ds4_cfg_.hc_mult > 8u)
        throw std::runtime_error("CPU reference(ds4): hc_mult out of range 1..8");
    if (ds4_cfg_.n_rot > ds4_cfg_.kv_lora_rank || (ds4_cfg_.n_rot & 1u) != 0u)
        throw std::runtime_error("CPU reference(ds4): invalid n_rot");
    if (ds4_cfg_.sliding_window == 0u)
        throw std::runtime_error("CPU reference(ds4): sliding_window must be positive");

    const uint32_t NL = ds4_cfg_.n_layer;
    ds4_cfg_.layer_src.assign(NL, -1);
    ds4_cfg_.layer_ratio.assign(NL, 0u);
    ds4_cfg_.layer_is_kv_src.assign(NL, false);
    ds4_cfg_.layer_is_ix_src.assign(NL, false);
    ds4_cfg_.layer_eg_idx.assign(NL, -1);
    int32_t last_src = -1;
    uint32_t src_cnt = 0;
    for (uint32_t il = 0; il < NL; ++il) {
        const bool is_kv = std::find(ds4_cfg_.kv_source_layers.begin(), ds4_cfg_.kv_source_layers.end(), il) !=
                           ds4_cfg_.kv_source_layers.end();
        const bool is_ix = std::find(ds4_cfg_.indexer_source_layers.begin(), ds4_cfg_.indexer_source_layers.end(), il) !=
                           ds4_cfg_.indexer_source_layers.end();
        ds4_cfg_.layer_is_kv_src[il] = is_kv;
        ds4_cfg_.layer_is_ix_src[il] = is_ix;
        uint32_t r = (il < ds4_cfg_.compress_ratios.size()) ? ds4_cfg_.compress_ratios[il] : 0u;
        if (ds4_cfg_.compress_ratios.empty() && !ds4_cfg_.kv_source_layers.empty()) {
            if (is_kv || last_src >= 0) r = 1u;
        }
        ds4_cfg_.layer_ratio[il] = r;
        if (is_kv && r > 0u) last_src = static_cast<int32_t>(src_cnt++);
        if (r > 0u && last_src >= 0) ds4_cfg_.layer_src[il] = last_src;
        auto egit = std::find(ds4_cfg_.engram_layers.begin(), ds4_cfg_.engram_layers.end(), il);
        if (egit != ds4_cfg_.engram_layers.end())
            ds4_cfg_.layer_eg_idx[il] = static_cast<int32_t>(egit - ds4_cfg_.engram_layers.begin());
    }
    ds4_cfg_.n_srcs = src_cnt;
    ds4_cfg_.freqs_win = ds4_make_rope_freqs_cpu(ds4_cfg_.n_rot, 0u, ds4_cfg_.rope_theta, ds4_cfg_.rope_scale_factor,
                                                 ds4_cfg_.yarn_beta_fast, ds4_cfg_.yarn_beta_slow);
    ds4_cfg_.freqs_comp = ds4_make_rope_freqs_cpu(ds4_cfg_.n_rot, ds4_cfg_.rope_orig_ctx, ds4_cfg_.compress_rope_theta,
                                                  ds4_cfg_.rope_scale_factor, ds4_cfg_.yarn_beta_fast,
                                                  ds4_cfg_.yarn_beta_slow);

    tok_embd = need(binder.find(0, ds4_tok_embd), "ds4 token_embd");
    out_norm = need(binder.find(0, ds4_output_norm), "ds4 output_norm");
    out_w = binder.find(0, ds4_output);
    if (!out_w) out_w = tok_embd;
    E = ds4_cfg_.n_embd;
    H = ds4_cfg_.n_head;
    KVH = ds4_cfg_.n_kv_head;
    HD = ds4_cfg_.kv_lora_rank;
    V = static_cast<uint32_t>(tok_embd->ne[1]);
    ds4_cfg_.n_vocab = V;
    n_layer = ds4_cfg_.n_layer;
    layers.clear();
    layers.resize(n_layer);
    ds4_srcs_.clear();
    ds4_srcs_.resize(ds4_cfg_.n_srcs);
    ds4_ctoks_.clear();
    position = 0;
    steps = 0;
    T = 0;
}

std::vector<float> cpu_model::impl::forward_ds4_real(const uint32_t * tokens, uint32_t count,
                                                     const float * embd_override) {
    T = count;
    const uint32_t HC = ds4_cfg_.hc_mult;
    const uint32_t QR = ds4_cfg_.q_lora_rank;
    const uint32_t ROT = ds4_cfg_.n_rot;
    const uint32_t WIN = ds4_cfg_.sliding_window;
    const uint32_t IH = ds4_cfg_.indexer_heads;
    const uint32_t ID = ds4_cfg_.indexer_dim;
    const uint32_t TOPK = ds4_cfg_.indexer_top_k;
    const uint32_t NE_c = ds4_cfg_.n_expert;
    const uint32_t K_exp = std::min(ds4_cfg_.n_expert_used, NE_c);
    const uint32_t FF_c = ds4_cfg_.n_ff;
    const uint32_t run_layers = (max_layers_ > 0 && max_layers_ < n_layer) ? max_layers_ : n_layer;

    // Finding 54 (P0): Validate existing history length and ALL token IDs upfront,
    // stage provisional mapped tokens and pre-reserve publication storage BEFORE scratch
    // allocation or layer execution so cancellation, OOM, or out-of-range IDs never leak
    // unpublished entries into ds4_ctoks_. Quarantine once persistent layer state mutates.
    if (ds4_ctoks_.size() != static_cast<size_t>(position)) {
        throw std::runtime_error("CPU reference(ds4): mapped token history length disagrees with position");
    }
    if (!embd_override) {
        for (uint32_t t = 0; t < T; ++t) {
            if (tokens[t] >= V) throw std::runtime_error("CPU reference(ds4): token id out of range");
        }
    }
    std::vector<int32_t> prov_ctoks(T);
    for (uint32_t t = 0; t < T; ++t) {
        int32_t ct = -1;
        if (!embd_override) {
            ct = static_cast<int32_t>(tokens[t]);
            if (!ds4_cfg_.engram_token_map.empty()) {
                ct = (tokens[t] < ds4_cfg_.engram_token_map.size()) ? ds4_cfg_.engram_token_map[tokens[t]] : -1;
            }
        }
        prov_ctoks[t] = ct;
    }
    ds4_ctoks_.reserve(static_cast<size_t>(position) + static_cast<size_t>(T));
    const uint32_t pos0 = position;
    auto ds4_ctok_at = [&](uint32_t p_idx) noexcept -> int32_t {
        if (p_idx >= pos0 && p_idx < pos0 + T) return prov_ctoks[p_idx - pos0];
        return (p_idx < ds4_ctoks_.size()) ? ds4_ctoks_[p_idx] : -1;
    };
    bool persistent_mutated = false;
    auto ds4_guard = maya::exec::make_scope_exit([&]() noexcept {
        if (persistent_mutated) {
            retire_verify_window();
            active_slot_poisoned_ = true;
        }
    });
    notify_cpu_step_phase("ds4_post_stage", 0u);

    std::vector<float> h(static_cast<size_t>(T) * HC * E, 0.0f);
    std::vector<float> pre(static_cast<size_t>(T) * HC, 0.0f);
    std::vector<float> emb_row(E);
    for (uint32_t t = 0; t < T; ++t) {
        const float * erow = emb_row.data();
        if (embd_override) {
            erow = embd_override + static_cast<size_t>(t) * E;
        } else {
            decode_row_f32(tok_embd, tokens[t], emb_row.data());
        }
        for (uint32_t s = 0; s < HC; ++s) {
            std::memcpy(h.data() + (static_cast<size_t>(t) * HC + s) * E, erow,
                        static_cast<size_t>(E) * sizeof(float));
        }
        pre[static_cast<size_t>(t) * HC] = 1.0f;
    }

    auto hc_mix_split = [&](const gguf_tensor * fn_t, const gguf_tensor * sc_t, const gguf_tensor * bs_t,
                            std::vector<float> & out_pre, std::vector<float> & out_post,
                            std::vector<float> & out_comb) {
        const uint32_t hcdim = HC * E;
        const uint32_t nmix = HC * HC + 2u * HC;
        out_pre.assign(static_cast<size_t>(T) * HC, 0.0f);
        out_post.assign(static_cast<size_t>(T) * HC, 1.0f);
        out_comb.assign(static_cast<size_t>(T) * HC * HC, 0.0f);
        if (!fn_t || !sc_t || !bs_t || HC <= 1u) {
            for (uint32_t t = 0; t < T; ++t) {
                out_pre[static_cast<size_t>(t) * HC] = 1.0f;
                for (uint32_t j = 0; j < HC; ++j) out_comb[(static_cast<size_t>(t) * HC + j) * HC + j] = 1.0f;
            }
            return;
        }
        const auto & fn = dec(fn_t);
        const auto & sc = dec(sc_t);
        const auto & bs = dec(bs_t);
        const float hc_eps = ds4_cfg_.hc_eps;
        const uint32_t iters = ds4_cfg_.hc_sinkhorn_iters > 0u ? ds4_cfg_.hc_sinkhorn_iters : 20u;
        for (uint32_t t = 0; t < T; ++t) {
            const float * ht = h.data() + static_cast<size_t>(t) * hcdim;
            double ss = 0.0;
            for (uint32_t i = 0; i < hcdim; ++i) ss += static_cast<double>(ht[i]) * static_cast<double>(ht[i]);
            const float inv_h =
                static_cast<float>(1.0 / std::sqrt(ss / static_cast<double>(hcdim) + static_cast<double>(ds4_cfg_.rms_eps)));
            std::vector<float> mx(nmix);
            for (uint32_t m = 0; m < nmix; ++m) {
                mx[m] = static_cast<float>(dot_d(ht, fn.data() + static_cast<size_t>(m) * hcdim, hcdim)) * inv_h;
            }
            float * pr = out_pre.data() + static_cast<size_t>(t) * HC;
            float * po = out_post.data() + static_cast<size_t>(t) * HC;
            float * cb = out_comb.data() + static_cast<size_t>(t) * HC * HC;
            for (uint32_t k = 0; k < HC; ++k) {
                pr[k] = static_cast<float>(sigmoid_d(static_cast<double>(mx[k] * sc[0] + bs[k]))) + hc_eps;
                po[k] = static_cast<float>(2.0 * sigmoid_d(static_cast<double>(mx[HC + k] * sc[1] + bs[HC + k])));
            }
            std::vector<float> c(HC * HC);
            for (uint32_t j = 0; j < HC; ++j) {
                float mxv = -1e38f;
                for (uint32_t k = 0; k < HC; ++k) {
                    const float v = mx[2u * HC + j * HC + k] * sc[2] + bs[2u * HC + j * HC + k];
                    c[j * HC + k] = std::isfinite(v) ? v : -1e38f;
                    mxv = std::max(mxv, c[j * HC + k]);
                }
                float rs = 0.0f;
                for (uint32_t k = 0; k < HC; ++k) {
                    c[j * HC + k] = std::exp(c[j * HC + k] - mxv);
                    rs += c[j * HC + k];
                }
                for (uint32_t k = 0; k < HC; ++k) c[j * HC + k] = c[j * HC + k] / rs + hc_eps;
            }
            for (uint32_t k = 0; k < HC; ++k) {
                float cs = 0.0f;
                for (uint32_t j = 0; j < HC; ++j) cs += c[j * HC + k];
                for (uint32_t j = 0; j < HC; ++j) c[j * HC + k] /= (cs + hc_eps);
            }
            for (uint32_t it_s = 1; it_s < iters; ++it_s) {
                for (uint32_t j = 0; j < HC; ++j) {
                    float rs = 0.0f;
                    for (uint32_t k = 0; k < HC; ++k) rs += c[j * HC + k];
                    for (uint32_t k = 0; k < HC; ++k) c[j * HC + k] /= (rs + hc_eps);
                }
                for (uint32_t k = 0; k < HC; ++k) {
                    float cs = 0.0f;
                    for (uint32_t j = 0; j < HC; ++j) cs += c[j * HC + k];
                    for (uint32_t j = 0; j < HC; ++j) c[j * HC + k] /= (cs + hc_eps);
                }
            }
            std::memcpy(cb, c.data(), static_cast<size_t>(HC * HC) * sizeof(float));
        }
    };

    auto hc_pre_norm = [&](const std::vector<float> & mix_pre, const gguf_tensor * nw_t) -> std::vector<float> {
        std::vector<float> out(static_cast<size_t>(T) * E);
        const float * nw = nw_t ? dec(nw_t).data() : nullptr;
        for (uint32_t t = 0; t < T; ++t) {
            const float * ht = h.data() + static_cast<size_t>(t) * HC * E;
            const float * pt = mix_pre.data() + static_cast<size_t>(t) * HC;
            float * dst = out.data() + static_cast<size_t>(t) * E;
            double ss = 0.0;
            for (uint32_t e = 0; e < E; ++e) {
                double acc = 0.0;
                for (uint32_t s = 0; s < HC; ++s) acc += static_cast<double>(pt[s]) * static_cast<double>(ht[s * E + e]);
                const float v = static_cast<float>(acc);
                dst[e] = v;
                ss += static_cast<double>(v) * static_cast<double>(v);
            }
            const float inv = static_cast<float>(1.0 / std::sqrt(ss / static_cast<double>(E) + static_cast<double>(ds4_cfg_.rms_eps)));
            for (uint32_t e = 0; e < E; ++e) dst[e] = nw ? (dst[e] * inv * nw[e]) : (dst[e] * inv);
        }
        return out;
    };

    auto hc_post = [&](uint32_t il_cur, const std::vector<float> & y, const std::vector<float> & post,
                       const std::vector<float> & comb) {
        std::vector<float> ab_buf;
        const float * y_base = y.data();
        if (ablate_active_) {
            if (q4::ablate_capture_on()) {
                q4::ablate_capture_record(T, y.data() + static_cast<size_t>(T - 1u) * E, E);
            } else if (steer_.n_embd == static_cast<int32_t>(E)) {
                ab_buf = y;
                q4::steer_rows(steer_, static_cast<int64_t>(il_cur), ab_buf.data(), T, E);
                y_base = ab_buf.data();
            }
        }
        std::vector<float> h_new(h.size());
        for (uint32_t t = 0; t < T; ++t) {
            const float * yt = y_base + static_cast<size_t>(t) * E;
            const float * ht = h.data() + static_cast<size_t>(t) * HC * E;
            const float * po = post.data() + static_cast<size_t>(t) * HC;
            const float * cb = comb.data() + static_cast<size_t>(t) * HC * HC;
            float * dst = h_new.data() + static_cast<size_t>(t) * HC * E;
            for (uint32_t k = 0; k < HC; ++k) {
                for (uint32_t e = 0; e < E; ++e) {
                    double acc = static_cast<double>(po[k]) * static_cast<double>(yt[e]);
                    for (uint32_t j = 0; j < HC; ++j)
                        acc += static_cast<double>(cb[j * HC + k]) * static_cast<double>(ht[j * E + e]);
                    dst[k * E + e] = static_cast<float>(acc);
                }
            }
        }
        h.swap(h_new);
    };

    std::vector<int32_t> topk_buf(static_cast<size_t>(T) * std::max<uint32_t>(1u, TOPK), -1);
    std::vector<int32_t> cand_buf(static_cast<size_t>(T) * std::max<uint32_t>(1u, ds4_cfg_.candidate_top_k_blocks), -1);

    for (uint32_t il = 0; il < run_layers; ++il) {
        check_cancel();
        layer_state & st = layers[il];

        // (a) Engram injection.
        const int32_t eg_li = ds4_cfg_.layer_eg_idx[il];
        if (eg_li >= 0) {
            const gguf_tensor * ekv_t = role(il, ds4_engram_kv);
            const gguf_tensor * egw_t = role(il, ds4_engram_gate);
            const gguf_tensor * eemb_t = role(il, ds4_engram_embd);
            if (ekv_t && egw_t && ekv_t->ne[1] == static_cast<int64_t>((HC + 1u) * E)) {
                const uint32_t eg_in = static_cast<uint32_t>(ekv_t->ne[0]);
                const uint32_t ehd = ds4_cfg_.engram_head_dim;
                const uint32_t ngram = ds4_cfg_.engram_max_ngram;
                const uint32_t cols = (ngram > 1u ? (ngram - 1u) : 1u) * ds4_cfg_.engram_heads;
                std::vector<float> eg_x(static_cast<size_t>(T) * eg_in, 0.0f);
                if (eemb_t && cols * ehd == eg_in &&
                    ds4_cfg_.engram_multipliers.size() >= static_cast<size_t>(eg_li + 1) * ngram &&
                    ds4_cfg_.engram_primes.size() >= static_cast<size_t>(eg_li + 1) * cols &&
                    ds4_cfg_.engram_offsets.size() >= static_cast<size_t>(eg_li + 1) * cols) {
                    const int64_t embd_rows = eemb_t->ne[1];
                    const uint64_t mxfp8_rb = static_cast<uint64_t>(ehd / 32u) * 33u;
                    for (uint32_t t = 0; t < T; ++t) {
                        const uint32_t p_abs = position + t;
                        if (ds4_ctok_at(p_abs) < 0) continue;
                        bool blocked = false;
                        int64_t prod[8] = {};
                        for (uint32_t s = 0; s < ngram && s < 8u; ++s) {
                            const int32_t c_prev = (p_abs < s) ? -1 : ds4_ctok_at(p_abs - s);
                            blocked = blocked || (p_abs < s) || (c_prev < 0);
                            const int64_t tk = blocked ? static_cast<int64_t>(ds4_cfg_.engram_pad_token_id)
                                                       : static_cast<int64_t>(c_prev);
                            const int64_t mult = ds4_cfg_.engram_multipliers[static_cast<size_t>(eg_li) * ngram + s];
                            prod[s] = static_cast<int64_t>(static_cast<uint64_t>(tk) * static_cast<uint64_t>(mult));
                        }
                        int64_t rolling = prod[0];
                        for (uint32_t n = 1; n < ngram; ++n) {
                            rolling ^= prod[n];
                            for (uint32_t eh = 0; eh < ds4_cfg_.engram_heads; ++eh) {
                                const uint32_t c = (n - 1u) * ds4_cfg_.engram_heads + eh;
                                const int64_t pr = ds4_cfg_.engram_primes[static_cast<size_t>(eg_li) * cols + c];
                                const int64_t off = ds4_cfg_.engram_offsets[static_cast<size_t>(eg_li) * cols + c];
                                const int64_t row_base = (static_cast<size_t>(eg_li) < ds4_cfg_.engram_base_offsets.size())
                                                             ? ds4_cfg_.engram_base_offsets[static_cast<size_t>(eg_li)]
                                                             : 0;
                                const int64_t id = (pr > 0) ? (row_base + (rolling % pr) + off) : 0;
                                if (id >= 0 && id < embd_rows) {
                                    float * dst = eg_x.data() + (static_cast<size_t>(t) * cols + c) * ehd;
                                    if (eemb_t->type == 43u || eemb_t->type == 67u) {
                                        const uint64_t row_off = static_cast<uint64_t>(id) * mxfp8_rb;
                                        if (row_off + mxfp8_rb > eemb_t->nbytes) {
                                            throw std::runtime_error(
                                                "CPU reference(ds4): engram MXFP8 row read out of tensor bounds");
                                        }
                                        ds4_decode_mxfp8_row_cpu(static_cast<const uint8_t *>(eemb_t->data) + row_off,
                                                                 dst, ehd);
                                    } else {
                                        decode_row_f32(eemb_t, static_cast<uint64_t>(id), dst);
                                    }
                                }
                            }
                        }
                    }
                }
                const auto eg_kv = project_otf(ekv_t, eg_x.data(), T);
                const auto & eg_w = dec(egw_t);
                for (uint32_t t = 0; t < T; ++t) {
                    const float * kvt = eg_kv.data() + static_cast<size_t>(t) * (HC + 1u) * E;
                    const float * val = kvt + static_cast<size_t>(HC) * E;
                    for (uint32_t k = 0; k < HC; ++k) {
                        float * hk = h.data() + (static_cast<size_t>(t) * HC + k) * E;
                        const float * key = kvt + static_cast<size_t>(k) * E;
                        const float * wk = eg_w.data() + static_cast<size_t>(k) * E;
                        double sh = 0.0, sk = 0.0, sd = 0.0;
                        for (uint32_t e = 0; e < E; ++e) {
                            sh += static_cast<double>(hk[e]) * static_cast<double>(hk[e]);
                            sk += static_cast<double>(key[e]) * static_cast<double>(key[e]);
                            sd += static_cast<double>(hk[e]) * static_cast<double>(wk[e]) * static_cast<double>(key[e]);
                        }
                        const double inv_h = 1.0 / std::sqrt(sh / static_cast<double>(E) + static_cast<double>(ds4_cfg_.rms_eps));
                        const double inv_k = 1.0 / std::sqrt(sk / static_cast<double>(E) + static_cast<double>(ds4_cfg_.rms_eps));
                        const float dot = static_cast<float>(sd * inv_h * inv_k / std::sqrt(static_cast<double>(E)));
                        const float sq = std::copysign(std::sqrt(std::max(std::fabs(dot), 1e-6f)), dot);
                        const float gate = std::isfinite(sq) ? static_cast<float>(sigmoid_d(static_cast<double>(sq))) : 0.0f;
                        for (uint32_t e = 0; e < E; ++e) hk[e] += gate * val[e];
                    }
                }
            }
        }

        // (b) Attention mHC mix+split and lagged pre-norm.
        std::vector<float> a_pre, a_post, a_comb;
        hc_mix_split(role(il, ds4_hc_attn_fn), role(il, ds4_hc_attn_scale), role(il, ds4_hc_attn_base),
                     a_pre, a_post, a_comb);
        const auto x = hc_pre_norm(pre, need(role(il, ds4_attn_norm), "ds4 attn_norm"));

        // (c) Attention Q / KV / Compressor / Indexer / Sparse+Window Attention.
        const uint32_t ratio = ds4_cfg_.layer_ratio[il];
        const int32_t src_idx = ds4_cfg_.layer_src[il];
        const float * freqs = (ratio > 0u) ? ds4_cfg_.freqs_comp.data() : ds4_cfg_.freqs_win.data();

        auto qr = project_otf(need(role(il, ds4_attn_q_a), "ds4 attn_q_a"), x.data(), T);
        const auto & q_norm_w = dec(need(role(il, ds4_attn_q_a_norm), "ds4 attn_q_a_norm"));
        for (uint32_t t = 0; t < T; ++t) {
            ds4_finish_vec_cpu(qr.data() + static_cast<size_t>(t) * QR, QR, q_norm_w.data(), ds4_cfg_.rms_eps,
                               0u, nullptr, 0, false, 0, false);
        }
        auto q = project_otf(need(role(il, ds4_attn_q_b), "ds4 attn_q_b"), qr.data(), T);
        for (uint32_t t = 0; t < T; ++t) {
            for (uint32_t hh = 0; hh < H; ++hh) {
                ds4_finish_vec_cpu(q.data() + (static_cast<size_t>(t) * H + hh) * HD, HD, nullptr, ds4_cfg_.rms_eps,
                                   ROT, freqs, static_cast<int32_t>(position + t), false, 0, false);
            }
        }

        auto kvr = project_otf(need(role(il, ds4_attn_kv), "ds4 attn_kv"), x.data(), T);
        const auto & kv_norm_w = dec(need(role(il, ds4_attn_kv_a_norm), "ds4 attn_kv_a_norm"));
        persistent_mutated = true;
        maya::kv::Store * ds4_store = nullptr;
        std::vector<float> win_ext;
        if (kv_ring_on) {
            ds4_store = &ensure_kv_store(st, 1u, HD);
            std::vector<float> kpad(st.kv_store_pad, 0.0f), vpad(st.kv_store_pad, 0.0f);
            for (uint32_t t = 0; t < T; ++t) {
                float * row = kvr.data() + static_cast<size_t>(t) * HD;
                ds4_finish_vec_cpu(row, HD, kv_norm_w.data(), ds4_cfg_.rms_eps, ROT, freqs,
                                   static_cast<int32_t>(position + t), false, /*quant=*/1, /*to_bf16=*/true);
                std::memcpy(kpad.data(), row, static_cast<size_t>(HD) * sizeof(float));
                std::memcpy(vpad.data(), row, static_cast<size_t>(HD) * sizeof(float));
                ds4_store->append(kpad.data(), vpad.data());
            }
        } else {
            if (st.ds4_win_ring.size() != static_cast<size_t>(WIN) * HD) {
                st.ds4_win_ring.assign(static_cast<size_t>(WIN) * HD, 0.0f);
            }
            win_ext.assign(static_cast<size_t>(WIN + T) * HD, 0.0f);
            for (uint32_t k = 0; k < WIN; ++k) {
                const int64_t p = static_cast<int64_t>(position) - static_cast<int64_t>(WIN) + static_cast<int64_t>(k);
                if (p >= 0) {
                    std::memcpy(win_ext.data() + static_cast<size_t>(k) * HD,
                                st.ds4_win_ring.data() + static_cast<size_t>(p % WIN) * HD,
                                static_cast<size_t>(HD) * sizeof(float));
                }
            }
            for (uint32_t t = 0; t < T; ++t) {
                float * row = kvr.data() + static_cast<size_t>(t) * HD;
                ds4_finish_vec_cpu(row, HD, kv_norm_w.data(), ds4_cfg_.rms_eps, ROT, freqs,
                                   static_cast<int32_t>(position + t), false, /*quant=*/1, /*to_bf16=*/true);
                std::memcpy(win_ext.data() + static_cast<size_t>(WIN + t) * HD, row, static_cast<size_t>(HD) * sizeof(float));
                std::memcpy(st.ds4_win_ring.data() + static_cast<size_t>((position + t) % WIN) * HD, row,
                            static_cast<size_t>(HD) * sizeof(float));
            }
        }
        notify_cpu_step_phase("ds4_post_win_write", il);

        if (ratio > 0u && src_idx >= 0) {
            ds4_src_state & ss = ds4_srcs_[static_cast<size_t>(src_idx)];
            const uint32_t g_first = position / ratio;
            const uint32_t g_end = (position + T) / ratio;
            const uint32_t ng = (g_end > g_first) ? (g_end - g_first) : 0u;
            std::vector<float> latent;

            if (ds4_cfg_.layer_is_kv_src[il]) {
                const gguf_tensor * ckv_t = role(il, ds4_compressor_kv);
                const gguf_tensor * cnorm_t = role(il, ds4_compressor_norm);
                if (ckv_t && cnorm_t) {
                    auto ckr = project_otf(ckv_t, x.data(), T);
                    const auto & cn_w = dec(cnorm_t);
                    latent.resize(static_cast<size_t>(ng) * HD, 0.0f);
                    if (ratio == 1u) {
                        for (uint32_t t = 0; t < T; ++t) {
                            float * dst = latent.data() + static_cast<size_t>(t) * HD;
                            std::memcpy(dst, ckr.data() + static_cast<size_t>(t) * HD, static_cast<size_t>(HD) * sizeof(float));
                            ds4_finish_vec_cpu(dst, HD, cn_w.data(), ds4_cfg_.rms_eps, 0u, nullptr, 0, false, 0, false);
                        }
                    } else {
                        const auto cgr = project_otf(need(role(il, ds4_compressor_gate), "ds4 compressor_gate"), x.data(), T);
                        if (ss.comp_kv_ring.size() != static_cast<size_t>(ratio) * HD) {
                            ss.comp_kv_ring.assign(static_cast<size_t>(ratio) * HD, 0.0f);
                            ss.comp_score_ring.assign(static_cast<size_t>(ratio) * HD, 0.0f);
                        }
                        uint32_t g = 0;
                        for (uint32_t t = 0; t < T; ++t) {
                            const uint32_t slot = (position + t) % ratio;
                            std::memcpy(ss.comp_kv_ring.data() + static_cast<size_t>(slot) * HD,
                                        ckr.data() + static_cast<size_t>(t) * HD, static_cast<size_t>(HD) * sizeof(float));
                            std::memcpy(ss.comp_score_ring.data() + static_cast<size_t>(slot) * HD,
                                        cgr.data() + static_cast<size_t>(t) * HD, static_cast<size_t>(HD) * sizeof(float));
                            if (((position + t + 1u) % ratio) == 0u) {
                                float * dst = latent.data() + static_cast<size_t>(g++) * HD;
                                for (uint32_t e = 0; e < HD; ++e) {
                                    float m = -1e38f;
                                    for (uint32_t s = 0; s < ratio; ++s)
                                        m = std::max(m, ss.comp_score_ring[static_cast<size_t>(s) * HD + e]);
                                    float den = 0.0f;
                                    for (uint32_t s = 0; s < ratio; ++s)
                                        den += std::exp(ss.comp_score_ring[static_cast<size_t>(s) * HD + e] - m);
                                    float acc = 0.0f;
                                    for (uint32_t s = 0; s < ratio; ++s) {
                                        const float w = std::exp(ss.comp_score_ring[static_cast<size_t>(s) * HD + e] - m) / den;
                                        acc += ss.comp_kv_ring[static_cast<size_t>(s) * HD + e] * w;
                                    }
                                    dst[e] = acc;
                                }
                                ds4_finish_vec_cpu(dst, HD, cn_w.data(), ds4_cfg_.rms_eps, 0u, nullptr, 0, false, 0, false);
                            }
                        }
                    }
                    if (ng > 0u && role(il, ds4_indexer_attn_k)) {
                        auto ikr = project_otf(role(il, ds4_indexer_attn_k), latent.data(), ng);
                        const float * ik_nw = role(il, ds4_indexer_k_norm) ? dec(role(il, ds4_indexer_k_norm)).data() : nullptr;
                        if (ss.ik_cache.size() < static_cast<size_t>(g_end) * ID)
                            ss.ik_cache.resize(static_cast<size_t>(g_end) * ID, 0.0f);
                        for (uint32_t g = 0; g < ng; ++g) {
                            float * dst = ss.ik_cache.data() + static_cast<size_t>(g_first + g) * ID;
                            std::memcpy(dst, ikr.data() + static_cast<size_t>(g) * ID, static_cast<size_t>(ID) * sizeof(float));
                            ds4_finish_vec_cpu(dst, ID, ik_nw, ds4_cfg_.rms_eps, ROT, freqs,
                                               static_cast<int32_t>((g_first + g) * ratio), false, /*quant=*/3, false);
                        }
                    }
                }
            }

            const uint32_t clen_max = (position + T) / ratio;
            if (ds4_cfg_.layer_is_ix_src[il] && clen_max > 0u && role(il, ds4_indexer_attn_q_b) &&
                role(il, ds4_indexer_proj) && !ss.ik_cache.empty()) {
                auto iq = project_otf(role(il, ds4_indexer_attn_q_b), qr.data(), T);
                for (uint32_t t = 0; t < T; ++t) {
                    for (uint32_t ih = 0; ih < IH; ++ih) {
                        ds4_finish_vec_cpu(iq.data() + (static_cast<size_t>(t) * IH + ih) * ID, ID, nullptr,
                                           ds4_cfg_.rms_eps, ROT, freqs, static_cast<int32_t>(position + t), false,
                                           /*quant=*/3, false);
                    }
                }
                auto iw = project_otf(role(il, ds4_indexer_proj), x.data(), T);
                const float iw_scale = 1.0f / std::sqrt(static_cast<float>(ID)) / std::sqrt(static_cast<float>(IH));
                for (float & v : iw) v *= iw_scale;

                const bool is_cand_src = (static_cast<int32_t>(il) == ds4_cfg_.candidate_source_layer);
                const bool uses_cand = (ds4_cfg_.candidate_source_layer >= 0 &&
                                        static_cast<int32_t>(il) > ds4_cfg_.candidate_source_layer);
                const uint32_t cblk = ds4_cfg_.candidate_block_size > 0u ? ds4_cfg_.candidate_block_size : 8u;
                const uint32_t ctopk = ds4_cfg_.candidate_top_k_blocks;

                for (uint32_t t = 0; t < T; ++t) {
                    const uint32_t lim_n = (position + t + 1u) / ratio;
                    if (lim_n == 0u) continue;
                    const bool restrict_t = uses_cand && ctopk > 0u && ((lim_n + cblk - 1u) / cblk > ctopk);
                    std::vector<std::pair<float, int32_t>> scored;
                    if (restrict_t) {
                        const uint32_t lk = std::min(ctopk, (lim_n + cblk - 1u) / cblk);
                        scored.reserve(static_cast<size_t>(lk) * cblk);
                        for (uint32_t bi = 0; bi < lk; ++bi) {
                            const int32_t b_id = cand_buf[static_cast<size_t>(t) * std::max<uint32_t>(1u, ctopk) + bi];
                            for (uint32_t off = 0; off < cblk; ++off) {
                                const uint32_t p = static_cast<uint32_t>(b_id) * cblk + off;
                                if (p >= lim_n) continue;
                                const float * ik_p = ss.ik_cache.data() + static_cast<size_t>(p) * ID;
                                float s = 0.0f;
                                for (uint32_t ih = 0; ih < IH; ++ih) {
                                    const float d = static_cast<float>(
                                        dot_d(iq.data() + (static_cast<size_t>(t) * IH + ih) * ID, ik_p, ID));
                                    if (d > 0.0f) s += d * iw[static_cast<size_t>(t) * IH + ih];
                                }
                                scored.push_back({std::isfinite(s) ? s : -1e38f, static_cast<int32_t>(p)});
                            }
                        }
                    } else {
                        scored.resize(lim_n);
                        for (uint32_t p = 0; p < lim_n; ++p) {
                            const float * ik_p = ss.ik_cache.data() + static_cast<size_t>(p) * ID;
                            float s = 0.0f;
                            for (uint32_t ih = 0; ih < IH; ++ih) {
                                const float d = static_cast<float>(
                                    dot_d(iq.data() + (static_cast<size_t>(t) * IH + ih) * ID, ik_p, ID));
                                if (d > 0.0f) s += d * iw[static_cast<size_t>(t) * IH + ih];
                            }
                            scored[p] = {std::isfinite(s) ? s : -1e38f, static_cast<int32_t>(p)};
                        }
                        if (is_cand_src && ctopk > 0u) {
                            const uint32_t n_blks = (lim_n + cblk - 1u) / cblk;
                            std::vector<std::pair<float, int32_t>> bsc(n_blks);
                            for (uint32_t b = 0; b < n_blks; ++b) {
                                float mxv = -1e38f;
                                for (uint32_t p = b * cblk; p < std::min(lim_n, (b + 1u) * cblk); ++p)
                                    mxv = std::max(mxv, scored[p].first);
                                bsc[b] = {mxv, static_cast<int32_t>(b)};
                            }
                            const uint32_t btake = std::min(ctopk, n_blks);
                            std::partial_sort(bsc.begin(), bsc.begin() + btake, bsc.end(),
                                              [](const auto & a, const auto & b) {
                                                  return a.first != b.first ? a.first > b.first : a.second < b.second;
                                              });
                            for (uint32_t r = 0; r < btake; ++r)
                                cand_buf[static_cast<size_t>(t) * ctopk + r] = bsc[r].second;
                        }
                    }
                    const uint32_t ktake = std::min<uint32_t>(TOPK, static_cast<uint32_t>(scored.size()));
                    std::partial_sort(scored.begin(), scored.begin() + ktake, scored.end(),
                                      [](const auto & a, const auto & b) {
                                          return a.first != b.first ? a.first > b.first : a.second < b.second;
                                      });
                    for (uint32_t r = 0; r < TOPK; ++r) topk_buf[static_cast<size_t>(t) * TOPK + r] = -1;
                    for (uint32_t r = 0; r < ktake; ++r) topk_buf[static_cast<size_t>(t) * TOPK + r] = scored[r].second;
                }
            }

            if (ds4_cfg_.layer_is_kv_src[il] && ng > 0u && !latent.empty()) {
                if (ss.ckv_cache.size() < static_cast<size_t>(g_end) * HD)
                    ss.ckv_cache.resize(static_cast<size_t>(g_end) * HD, 0.0f);
                for (uint32_t g = 0; g < ng; ++g) {
                    float * dst = ss.ckv_cache.data() + static_cast<size_t>(g_first + g) * HD;
                    std::memcpy(dst, latent.data() + static_cast<size_t>(g) * HD, static_cast<size_t>(HD) * sizeof(float));
                    ds4_finish_vec_cpu(dst, HD, nullptr, ds4_cfg_.rms_eps, ROT, freqs,
                                       static_cast<int32_t>((g_first + g) * ratio), false, /*quant=*/2, false);
                }
                notify_cpu_step_phase("ds4_post_comp_write", il);
            }
        }

        std::vector<float> o(static_cast<size_t>(T) * H * HD, 0.0f);
        const float attn_scale = 1.0f / std::sqrt(static_cast<float>(HD));
        const float * sink_w = role(il, ds4_attn_sinks) ? dec(role(il, ds4_attn_sinks)).data() : nullptr;
        const float * ckv_ptr =
            (ratio > 0u && src_idx >= 0 && !ds4_srcs_[static_cast<size_t>(src_idx)].ckv_cache.empty())
                ? ds4_srcs_[static_cast<size_t>(src_idx)].ckv_cache.data()
                : nullptr;
        const uint32_t ckv_rows =
            (ckv_ptr != nullptr)
                ? static_cast<uint32_t>(ds4_srcs_[static_cast<size_t>(src_idx)].ckv_cache.size() / HD)
                : 0u;

        std::vector<float> ds4_fk_buf, ds4_fv_buf;
        if (ds4_store) {
            ds4_fk_buf.resize(st.kv_store_pad);
            ds4_fv_buf.resize(st.kv_store_pad);
        }
        for (uint32_t t = 0; t < T; ++t) {
            const uint32_t first = static_cast<uint32_t>(
                std::max<int64_t>(static_cast<int64_t>(WIN) - static_cast<int64_t>(position), static_cast<int64_t>(t + 1u)));
            const uint32_t n_win = WIN + t - first + 1u;
            const uint32_t clen = (ratio > 0u) ? ((position + t + 1u) / ratio) : 0u;
            const uint32_t n_sel = (ckv_ptr != nullptr) ? std::min(TOPK, clen) : 0u;
            const uint32_t total = n_win + n_sel;
            std::vector<float> ring_win;
            if (ds4_store) {
                ring_win.resize(static_cast<size_t>(n_win) * HD);
                for (uint32_t j = 0; j < n_win; ++j) {
                    const uint64_t pos_j = static_cast<uint64_t>(
                        static_cast<int64_t>(position) - static_cast<int64_t>(WIN) + static_cast<int64_t>(first + j));
                    ds4_store->fetch(pos_j, ds4_fk_buf.data(), ds4_fv_buf.data(), true);
                    std::memcpy(ring_win.data() + static_cast<size_t>(j) * HD, ds4_fk_buf.data(),
                                static_cast<size_t>(HD) * sizeof(float));
                }
            }

            for (uint32_t hh = 0; hh < H; ++hh) {
                const float * qh = q.data() + (static_cast<size_t>(t) * H + hh) * HD;
                float * oh = o.data() + (static_cast<size_t>(t) * H + hh) * HD;
                std::vector<double> acc(HD, 0.0);
                double m_run = -std::numeric_limits<double>::infinity();
                double l_run = 0.0;

                for (uint32_t j = 0; j < total; ++j) {
                    const float * row = nullptr;
                    if (j < n_win) {
                        row = ds4_store ? (ring_win.data() + static_cast<size_t>(j) * HD)
                                        : (win_ext.data() + static_cast<size_t>(first + j) * HD);
                    } else {
                        const int32_t idx = topk_buf[static_cast<size_t>(t) * TOPK + (j - n_win)];
                        if (idx < 0 || static_cast<uint32_t>(idx) >= clen || static_cast<uint32_t>(idx) >= ckv_rows)
                            continue;
                        row = ckv_ptr + static_cast<size_t>(idx) * HD;
                    }
                    const double sc = dot_d(qh, row, HD) * static_cast<double>(attn_scale);
                    const double m_new = std::max(sc, m_run);
                    const double alpha = (l_run > 0.0) ? std::exp(m_run - m_new) : 0.0;
                    const double pj = std::exp(sc - m_new);
                    l_run = l_run * alpha + pj;
                    m_run = m_new;
                    for (uint32_t d = 0; d < HD; ++d) acc[d] = acc[d] * alpha + pj * static_cast<double>(row[d]);
                }
                if (sink_w != nullptr) {
                    const double sv = static_cast<double>(sink_w[hh]);
                    const double m_new = std::max(sv, m_run);
                    const double alpha = (l_run > 0.0) ? std::exp(m_run - m_new) : 0.0;
                    const double ps = std::exp(sv - m_new);
                    l_run = l_run * alpha + ps;
                    m_run = m_new;
                    for (uint32_t d = 0; d < HD; ++d) acc[d] *= alpha;
                }
                const double inv_l = (l_run > 0.0) ? (1.0 / l_run) : 0.0;
                for (uint32_t d = 0; d < HD; ++d) oh[d] = static_cast<float>(acc[d] * inv_l);
                ds4_finish_vec_cpu(oh, HD, nullptr, ds4_cfg_.rms_eps, ROT, freqs,
                                   static_cast<int32_t>(position + t), /*inverse=*/true, /*quant=*/1, false);
            }
        }

        std::vector<float> ao;
        if (const gguf_tensor * wo_a = role(il, ds4_attn_output_a)) {
            const gguf_tensor * wo_b = need(role(il, ds4_attn_output_b), "ds4 attn_output_b");
            const uint32_t OG = ds4_cfg_.out_group_count ? ds4_cfg_.out_group_count : 1u;
            const uint32_t OL = ds4_cfg_.out_lora_rank;
            const uint32_t per = (H / OG) * HD;
            std::vector<float> oa(static_cast<size_t>(T) * OG * OL, 0.0f);
            std::vector<float> row_buf(per);
            for (uint32_t gi = 0; gi < OG; ++gi) {
                for (uint32_t r = 0; r < OL; ++r) {
                    decode_row_f32(wo_a, static_cast<uint64_t>(gi) * OL + r, row_buf.data());
                    for (uint32_t t = 0; t < T; ++t) {
                        const float * src = o.data() + static_cast<size_t>(t) * H * HD + static_cast<size_t>(gi) * per;
                        oa[(static_cast<size_t>(t) * OG + gi) * OL + r] =
                            static_cast<float>(dot_d(row_buf.data(), src, per));
                    }
                }
            }
            ao = project_otf(wo_b, oa.data(), T);
        } else {
            ao = project_otf(need(role(il, ds4_attn_output), "ds4 attn_output"), o.data(), T);
        }

        // (d) Attention mHC post-update.
        hc_post(il, ao, a_post, a_comb);

        // (e) FFN mHC mix+split and lagged pre-norm.
        std::vector<float> f_pre, f_post, f_comb;
        hc_mix_split(role(il, ds4_hc_ffn_fn), role(il, ds4_hc_ffn_scale), role(il, ds4_hc_ffn_base),
                     f_pre, f_post, f_comb);
        const auto xf = hc_pre_norm(a_pre, need(role(il, ds4_ffn_norm), "ds4 ffn_norm"));

        // (f) MoE: softplus-sqrt router + clamped SwiGLU + shared expert + routed experts.
        const auto rlog = project_otf(need(role(il, ds4_ffn_gate_inp), "ds4 ffn_gate_inp"), xf.data(), T);
        const float * rbias = role(il, ds4_exp_probs_b) ? dec(role(il, ds4_exp_probs_b)).data() : nullptr;
        const float lim = ds4_cfg_.swiglu_limit;
        auto clamped_swiglu = [lim](float g, float u) -> float {
            if (lim > 0.0f) {
                if (g > lim) g = lim;
                if (u > lim) u = lim;
                if (u < -lim) u = -lim;
            }
            return static_cast<float>(static_cast<double>(g) / (1.0 + std::exp(-static_cast<double>(g))) *
                                      static_cast<double>(u));
        };

        auto sg = project_otf(need(role(il, ds4_ffn_gate_shexp), "ds4 gate_shexp"), xf.data(), T);
        const auto su = project_otf(need(role(il, ds4_ffn_up_shexp), "ds4 up_shexp"), xf.data(), T);
        for (size_t i = 0; i < sg.size(); ++i) sg[i] = clamped_swiglu(sg[i], su[i]);
        auto moe = project_otf(need(role(il, ds4_ffn_down_shexp), "ds4 down_shexp"), sg.data(), T);

        const gguf_tensor * gu_t = role(il, ds4_ffn_gate_up_exps);
        const gguf_tensor * g_t = gu_t ? nullptr : need(role(il, ds4_ffn_gate_exps), "ds4 gate_exps");
        const gguf_tensor * u_t = gu_t ? nullptr : need(role(il, ds4_ffn_up_exps), "ds4 up_exps");
        const gguf_tensor * d_t = need(role(il, ds4_ffn_down_exps), "ds4 down_exps");
        std::vector<float> eg(FF_c), eu(FF_c), eh(FF_c), ed(E), gu_tmp(gu_t ? 2u * FF_c : 0u);

        for (uint32_t t = 0; t < T; ++t) {
            const float * lt = rlog.data() + static_cast<size_t>(t) * NE_c;
            std::vector<float> sc(NE_c, 0.0f);
            std::vector<std::pair<float, uint32_t>> ord(NE_c);
            for (uint32_t i = 0; i < NE_c; ++i) {
                const float l = lt[i];
                if (!std::isfinite(l)) {
                    sc[i] = 0.0f;
                    ord[i] = {-3.4e38f, i};
                } else {
                    const float sp = (l > 20.0f) ? l : std::log1p(std::exp(l));
                    sc[i] = std::sqrt(std::max(0.0f, sp));
                    const float bv = rbias ? rbias[i] : 0.0f;
                    const float bs = sc[i] + (std::isfinite(bv) ? bv : 0.0f);
                    ord[i] = {std::isfinite(bs) ? bs : -3.4e38f, i};
                }
            }
            std::partial_sort(ord.begin(), ord.begin() + K_exp, ord.end(), [](const auto & a, const auto & b) {
                return a.first != b.first ? a.first > b.first : a.second < b.second;
            });
            double wsum = 0.0;
            for (uint32_t k = 0; k < K_exp; ++k) {
                if (ord[k].first > -3.0e38f) wsum += static_cast<double>(sc[ord[k].second]);
            }
            const float * xt = xf.data() + static_cast<size_t>(t) * E;
            float * mt = moe.data() + static_cast<size_t>(t) * E;
            for (uint32_t k = 0; k < K_exp; ++k) {
                if (ord[k].first <= -3.0e38f) continue;
                const uint32_t ex = ord[k].second;
                const float wt = static_cast<float>(static_cast<double>(sc[ex]) / (wsum + 1e-20) *
                                                    static_cast<double>(ds4_cfg_.expert_weights_scale));
                if (gu_t) {
                    mvec_slice_otf(gu_t, ex, xt, gu_tmp.data());
                    for (uint32_t f = 0; f < FF_c; ++f) eh[f] = clamped_swiglu(gu_tmp[f], gu_tmp[FF_c + f]);
                } else {
                    mvec_slice_otf(g_t, ex, xt, eg.data());
                    mvec_slice_otf(u_t, ex, xt, eu.data());
                    for (uint32_t f = 0; f < FF_c; ++f) eh[f] = clamped_swiglu(eg[f], eu[f]);
                }
                mvec_slice_otf(d_t, ex, eh.data(), ed.data());
                for (uint32_t e = 0; e < E; ++e) mt[e] += wt * ed[e];
            }
        }

        // (g) FFN mHC post-update and advance lagged pre = f_pre.
        hc_post(il, moe, f_post, f_comb);
        pre.swap(f_pre);
        st.last_tap.assign(h.data() + static_cast<size_t>(T - 1u) * HC * E,
                           h.data() + (static_cast<size_t>(T - 1u) * HC + 1u) * E);
    }

    const auto hn_all = hc_pre_norm(pre, out_norm);
    std::vector<float> logits(V);
    mvec_slice_otf(out_w, 0, hn_all.data() + static_cast<size_t>(T - 1u) * E, logits.data());
    for (float l : logits) {
        if (!std::isfinite(l)) throw std::runtime_error("CPU reference(ds4): non-finite logits");
    }
    ds4_ctoks_.insert(ds4_ctoks_.end(), prov_ctoks.begin(), prov_ctoks.end());
    position += T;
    ++steps;
    ds4_guard.dismiss();
    return logits;
}

enum hy4_real_role : uint32_t {
    hy4_tok_embd          = 0x23001,
    hy4_output            = 0x23002,
    hy4_output_norm       = 0x23003,
    hy4_output_hc_fn      = 0x23004,
    hy4_output_hc_base    = 0x23005,
    hy4_output_hc_scale   = 0x23006,
    hy4_ple_table         = 0x23007,
    hy4_hc_attn_fn        = 0x23008,
    hy4_hc_attn_base      = 0x23009,
    hy4_hc_attn_scale     = 0x2300a,
    hy4_attn_norm         = 0x2300b,
    hy4_post_attn_norm    = 0x2300c,
    hy4_hc_ffn_fn         = 0x2300d,
    hy4_hc_ffn_base       = 0x2300e,
    hy4_hc_ffn_scale      = 0x2300f,
    hy4_ffn_norm          = 0x23010,
    hy4_post_ffw_norm     = 0x23011,
    hy4_attn_q_a          = 0x23012,
    hy4_attn_q_a_norm     = 0x23013,
    hy4_attn_q_b          = 0x23014,
    hy4_attn_kv_a         = 0x23015,
    hy4_attn_kv_a_norm    = 0x23016,
    hy4_attn_k_b          = 0x23017,
    hy4_attn_v_b          = 0x23018,
    hy4_attn_gate         = 0x23019,
    hy4_attn_sinks        = 0x2301a,
    hy4_attn_output       = 0x2301b,
    hy4_ix_k              = 0x2301c,
    hy4_ix_k_norm         = 0x2301d,
    hy4_ix_q_b            = 0x2301e,
    hy4_ix_proj           = 0x2301f,
    hy4_ix_val            = 0x23020,
    hy4_ix_gate           = 0x23021,
    hy4_ix_ape            = 0x23022,
    hy4_ix_pnorm          = 0x23023,
    hy4_eg_kv             = 0x23024,
    hy4_eg_kv_b           = 0x23025,
    hy4_eg_gate           = 0x23026,
    hy4_eg_lookup_norm    = 0x23027,
    hy4_eg_hc_scale       = 0x23028,
    hy4_eg_pre_gamma      = 0x23029,
    hy4_ffn_gate          = 0x2302a,
    hy4_ffn_up            = 0x2302b,
    hy4_ffn_down          = 0x2302c,
    hy4_ffn_gate_inp      = 0x2302d,
    hy4_exp_probs_b       = 0x2302e,
    hy4_ffn_routed_down   = 0x2302f,
    hy4_ffn_routed_up     = 0x23030,
    hy4_ffn_gate_exps     = 0x23031,
    hy4_ffn_up_exps       = 0x23032,
    hy4_ffn_down_exps     = 0x23033,
    hy4_ffn_gate_shexp    = 0x23034,
    hy4_ffn_up_shexp      = 0x23035,
    hy4_ffn_down_shexp    = 0x23036
};

void cpu_model::impl::init_hy4_real() {
    const auto & f = source.file();
    const std::string p = source.prefix() + ".";
    auto & c = hy4_cfg_;
    c = hy4_cpu_cfg{};
    c.n_layer = n_layer;
    uint32_t u = 0;
    float fv = 0.0f;
    bool bv = false;
    if (f.get(p + "nextn_predict_layers", u)) c.n_mtp = u;
    if (c.n_mtp >= c.n_layer) throw std::runtime_error("CPU reference(hy4): invalid nextn_predict_layers");
    c.n_trunk = c.n_layer - c.n_mtp;
    if (!f.get(p + "embedding_length", c.E) || c.E == 0)
        throw std::runtime_error("CPU reference(hy4): missing embedding_length");
    if (f.get(p + "feed_forward_length", u)) c.NFF = u;
    if (f.get(p + "leading_dense_block_count", u)) c.n_dense_lead = u;
    if (f.get(p + "expert_count", u)) c.NE = u;
    if (f.get(p + "expert_used_count", u)) c.NEU = u;
    if (f.get(p + "expert_feed_forward_length", u)) c.FFE = u;
    if (f.get(p + "expert_latent_length", u) && u > 0) c.NLAT = u;
    else c.NLAT = c.E;
    if (f.get(p + "expert_weights_scale", fv)) c.w_scale = fv;
    if (f.get(p + "expert_weights_norm", bv)) c.w_norm = bv;
    else if (f.get(p + "expert_weights_norm", u)) c.w_norm = (u != 0);
    if (f.get(p + "attention.layer_norm_rms_epsilon", fv)) c.rms_eps = fv;
    if (f.get(p + "attention.q_lora_rank", u)) c.q_lora = u;
    if (f.get(p + "attention.kv_lora_rank", u)) c.kv_lora = u;
    if (f.get(p + "attention.key_length_mla", u)) c.k_mla = u;
    if (f.get(p + "attention.value_length_mla", u)) c.v_mla = u;
    if (f.get(p + "rope.dimension_count", u)) c.rope_dim = u;
    if (f.get(p + "rope.freq_base", fv)) c.rope_base = fv;
    if (f.get(p + "rope.freq_base_swa", fv)) c.rope_base_swa = fv;
    else c.rope_base_swa = c.rope_base;
    if (f.get(p + "attention.sliding_window", u)) c.n_swa = u;
    if (f.get(p + "attention.indexer.head_count", u)) c.ix_heads = u;
    if (f.get(p + "attention.indexer.key_length", u)) c.ix_dim = u;
    if (f.get(p + "attention.indexer.top_k", u)) c.ix_top_k = u;
    if (f.get(p + "attention.indexer.kpool", u)) c.ix_kpool = u;
    if (f.get(p + "hyper_connection.count", u)) c.HC = u;
    if (f.get(p + "hyper_connection.epsilon", fv)) c.hc_eps = fv;
    if (f.get(p + "hyper_connection.magnitude", fv)) c.hc_mag = fv;
    if (f.get(p + "engram_eps", fv) && fv > 0.0f) c.eg_eps = fv;

    if (c.HC < 1 || c.HC > 8) throw std::runtime_error("CPU reference(hy4): HC out of range 1..8");
    if (c.k_mla <= c.rope_dim || c.rope_dim < 2 || (c.rope_dim & 1u) != 0)
        throw std::runtime_error("CPU reference(hy4): invalid MLA/RoPE dimensions");

    if (!f.get_key_or_arr(p + "attention.head_count", c.heads, c.n_layer))
        throw std::runtime_error("CPU reference(hy4): missing attention.head_count");
    if (!f.get_key_or_arr(p + "swiglu_clamp_exp", c.swiglu_limit, c.n_layer))
        c.swiglu_limit.assign(c.n_layer, 0.0f);

    std::vector<uint32_t> swa_u, ix_u;
    c.is_swa.assign(c.n_layer, 0);
    if (f.get_arr(p + "attention.sliding_window_pattern", swa_u)) {
        for (uint32_t il = 0; il < c.n_layer && il < swa_u.size(); ++il) c.is_swa[il] = swa_u[il] ? 1u : 0u;
    } else {
        for (uint32_t il = 0; il < c.n_layer; ++il) c.is_swa[il] = binder.find(il, hy4_ix_k) ? 0u : 1u;
    }
    c.has_indexer.assign(c.n_layer, 0);
    if (f.get_arr(p + "attention.indexer.types", ix_u)) {
        for (uint32_t il = 0; il < c.n_layer; ++il) {
            if (il >= c.n_trunk) c.has_indexer[il] = 1u;
            else if (il < ix_u.size()) c.has_indexer[il] = ix_u[il] ? 1u : 0u;
        }
    } else {
        for (uint32_t il = 0; il < c.n_layer; ++il) c.has_indexer[il] = binder.find(il, hy4_ix_k) ? 1u : 0u;
    }
    c.is_dense.assign(c.n_layer, 0);
    for (uint32_t il = 0; il < c.n_layer; ++il) {
        c.is_dense[il] = (il < c.n_dense_lead || binder.find(il, hy4_ffn_gate) != nullptr) ? 1u : 0u;
    }
    c.layer_kv_src.assign(c.n_trunk, -1);
    uint32_t yoco_split = 0;
    std::vector<uint32_t> yoco_srcs;
    if (f.get(p + "attention.yoco_split_layer", yoco_split) && yoco_split > 0u && yoco_split < c.n_trunk) {
        for (uint32_t il = yoco_split; il < c.n_trunk; ++il) {
            c.layer_kv_src[il] = static_cast<int32_t>(yoco_split - 1u);
        }
    } else if (f.get_arr(p + "attention.kv_source_layers", yoco_srcs) && !yoco_srcs.empty()) {
        int32_t last_src = -1;
        for (uint32_t il = 0; il < c.n_trunk; ++il) {
            const bool is_src = std::find(yoco_srcs.begin(), yoco_srcs.end(), il) != yoco_srcs.end();
            if (is_src) last_src = static_cast<int32_t>(il);
            else if (last_src >= 0) c.layer_kv_src[il] = last_src;
        }
    }

    if (f.get_arr(p + "ple.layers", c.eg_layers) && !c.eg_layers.empty()) {
        c.eg_modules = static_cast<uint32_t>(c.eg_layers.size());
        if (f.get(p + "ple.ngram_size", u)) c.eg_ngram = u;
        if (f.get(p + "ple.heads_per_ngram", u)) c.eg_heads = u;
        if (f.get(p + "embedding_length_per_layer_input", u)) c.eg_dim = u;
        if (!f.get_arr(p + "ple.layer_multipliers", c.eg_mult) ||
            !f.get_arr(p + "ple.head_offsets", c.eg_offsets) ||
            !f.get_arr(p + "ple.head_vocab_sizes", c.eg_primes) ||
            !f.get_arr(p + "engram.token_map", c.eg_token_map)) {
            throw std::runtime_error("CPU reference(hy4): incomplete Engram hash metadata");
        }
        uint32_t pad_id = 0;
        if (!f.get(p + "engram.pad_token_id", pad_id) || pad_id >= c.eg_token_map.size())
            throw std::runtime_error("CPU reference(hy4): invalid engram.pad_token_id");
        c.eg_pad = c.eg_token_map[pad_id];
        c.ple_table = binder.find(0, hy4_ple_table);
        if (!c.ple_table) throw std::runtime_error("CPU reference(hy4): missing per_layer_token_embd.weight");
        if (c.ple_table->type != q4::T_F8_E4M3 || c.ple_table->ne[0] != static_cast<int64_t>(c.eg_dim))
            throw std::runtime_error("CPU reference(hy4): per_layer_token_embd must be F8_E4M3 [eg_dim, rows]");
        c.eg_rows = c.ple_table->ne[1];
        const size_t cols = static_cast<size_t>(c.eg_cols());
        if (c.eg_ngram < 2 || c.eg_ngram > 8 || cols == 0 ||
            c.eg_mult.size() != static_cast<size_t>(c.eg_modules) * c.eg_ngram ||
            c.eg_primes.size() != static_cast<size_t>(c.eg_modules) * cols ||
            c.eg_offsets.size() != static_cast<size_t>(c.eg_modules) * cols) {
            throw std::runtime_error("CPU reference(hy4): Engram table/metadata shape mismatch");
        }
        for (size_t i = 0; i < c.eg_primes.size(); ++i) {
            if (c.eg_primes[i] < 2 || c.eg_offsets[i] + c.eg_primes[i] > static_cast<uint64_t>(c.eg_rows))
                throw std::runtime_error("CPU reference(hy4): Engram bucket out of table bounds");
        }
    }

    tok_embd = binder.find(0, hy4_tok_embd);
    out_w = binder.find(0, hy4_output);
    out_norm = binder.find(0, hy4_output_norm);
    c.out_hc_fn = binder.find(0, hy4_output_hc_fn);
    c.out_hc_base = binder.find(0, hy4_output_hc_base);
    c.out_hc_scale = binder.find(0, hy4_output_hc_scale);
    if (!tok_embd || !out_w || !out_norm || !c.out_hc_fn || !c.out_hc_base || !c.out_hc_scale)
        throw std::runtime_error("CPU reference(hy4): missing global tensors");
    c.V = static_cast<uint32_t>(tok_embd->ne[1]);
    E = c.E;
    V = c.V;
    HC = c.HC;
    H = c.heads[0];
    NE = c.NE;
    NEU = c.NEU;
    NFF = c.NFF;
    FF_EXP = c.FFE;
    ROT = c.rope_dim;
    W = c.n_swa;
    layers.clear();
    layers.resize(n_layer);
    hy4_token_hist_.clear();
    position = 0;
    steps = 0;
    T = 0;
}

std::vector<float> cpu_model::impl::forward_hy4_real(const uint32_t * tokens, uint32_t count,
                                                     const float * embd_override) {
    const auto & c = hy4_cfg_;
    T = count;
    const uint32_t pos0 = position;
    // Finding 54 (P0): Validate existing history length and ALL token IDs upfront,
    // pre-reserve publication storage, and read provisional tokens without mutating
    // hy4_token_hist_ until commit. Quarantine once persistent layer state mutates.
    if (hy4_token_hist_.size() != static_cast<size_t>(pos0)) {
        throw std::runtime_error("CPU reference(hy4): token history length disagrees with position");
    }
    if (!embd_override) {
        for (uint32_t t = 0; t < T; ++t) {
            if (tokens[t] == kHy4UnavailableToken || tokens[t] >= c.V) {
                throw std::runtime_error("CPU reference(hy4): token id out of range");
            }
        }
    }
    hy4_token_hist_.reserve(static_cast<size_t>(pos0) + static_cast<size_t>(T));
    auto hy4_tok_at = [&](uint32_t p_idx) noexcept -> uint32_t {
        if (p_idx >= pos0 && p_idx < pos0 + T) {
            return embd_override ? kHy4UnavailableToken : tokens[p_idx - pos0];
        }
        return (p_idx < hy4_token_hist_.size()) ? hy4_token_hist_[p_idx] : kHy4UnavailableToken;
    };
    bool persistent_mutated = false;
    auto hy4_guard = maya::exec::make_scope_exit([&]() noexcept {
        if (persistent_mutated) {
            retire_verify_window();
            active_slot_poisoned_ = true;
        }
    });
    notify_cpu_step_phase("hy4_post_stage", 0u);

    const uint32_t E_c = c.E, HC_c = c.HC, HE = HC_c * E_c;
    const uint32_t QR = c.q_lora, KL = c.kv_lora, KM = c.k_mla, VM = c.v_mla, R = c.rope_dim;
    const uint32_t NOPE = KM - R, KR = KL + R;

    auto sigf = [](float x) -> float { return 1.0f / (1.0f + std::exp(-x)); };
    auto rope_pair_fn = [](float & a, float & b, float pos, uint32_t pair_idx, uint32_t n_rot, float log_base) {
        const float freq = std::exp((-2.0f * static_cast<float>(pair_idx) / static_cast<float>(n_rot)) * log_base);
        const float th = pos * freq;
        const float cs = std::cos(th), sn = std::sin(th);
        const float x0 = a, x1 = b;
        a = x0 * cs - x1 * sn;
        b = x0 * sn + x1 * cs;
    };
    auto rms_row = [](const float * src, const float * w, uint32_t n, float eps, float * dst) {
        double ss = 0.0;
        for (uint32_t i = 0; i < n; ++i) ss += static_cast<double>(src[i]) * static_cast<double>(src[i]);
        const float r = 1.0f / std::sqrt(static_cast<float>(ss / static_cast<double>(n)) + eps);
        for (uint32_t i = 0; i < n; ++i) dst[i] = src[i] * r * (w ? w[i] : 1.0f);
    };

    std::vector<float> x_streams(static_cast<size_t>(T) * HE);
    std::vector<float> emb_row(E_c);
    for (uint32_t t = 0; t < T; ++t) {
        const float * erow = emb_row.data();
        if (embd_override) {
            erow = embd_override + static_cast<size_t>(t) * E_c;
        } else {
            decode_row_f32(tok_embd, tokens[t], emb_row.data());
        }
        for (uint32_t s = 0; s < HC_c; ++s) {
            std::memcpy(x_streams.data() + (static_cast<size_t>(t) * HC_c + s) * E_c, erow,
                        static_cast<size_t>(E_c) * sizeof(float));
        }
    }

    auto hc_pre_pass = [&](const gguf_tensor * fn_t, const gguf_tensor * base_t, const gguf_tensor * scale_t,
                           const gguf_tensor * nw_t, std::vector<float> & cur_out, std::vector<float> & post_out) {
        const auto & fn = dec(fn_t);
        const auto & base = dec(base_t);
        const auto & scale = dec(scale_t);
        const auto & nw = dec(nw_t);
        cur_out.assign(static_cast<size_t>(T) * E_c, 0.0f);
        post_out.assign(static_cast<size_t>(T) * HC_c, 0.0f);
        std::vector<float> pre(HC_c), tmp(E_c);
        for (uint32_t t = 0; t < T; ++t) {
            const float * xt = x_streams.data() + static_cast<size_t>(t) * HE;
            double ss = 0.0;
            for (uint32_t i = 0; i < HE; ++i) ss += static_cast<double>(xt[i]) * static_cast<double>(xt[i]);
            const float r_he = 1.0f / std::sqrt(static_cast<float>(ss / static_cast<double>(HE)) + c.rms_eps);
            for (uint32_t s = 0; s < HC_c; ++s) {
                const float m0 = static_cast<float>(dot_d(fn.data() + static_cast<size_t>(s) * HE, xt, HE)) * r_he;
                const float m1 =
                    static_cast<float>(dot_d(fn.data() + static_cast<size_t>(HC_c + s) * HE, xt, HE)) * r_he;
                pre[s] = sigf(m0 * scale[0] + base[s]) + c.hc_eps;
                post_out[static_cast<size_t>(t) * HC_c + s] =
                    sigf(m1 * scale[1] + base[HC_c + s]) * c.hc_mag + c.hc_eps;
            }
            std::fill(tmp.begin(), tmp.end(), 0.0f);
            for (uint32_t s = 0; s < HC_c; ++s) {
                const float ps = pre[s];
                const float * xs = xt + static_cast<size_t>(s) * E_c;
                for (uint32_t d = 0; d < E_c; ++d) tmp[d] += ps * xs[d];
            }
            rms_row(tmp.data(), nw.data(), E_c, c.rms_eps, cur_out.data() + static_cast<size_t>(t) * E_c);
        }
    };

    auto hc_post_pass = [&](uint32_t il_cur, const std::vector<float> & y, const std::vector<float> & post,
                            const gguf_tensor * pnw_t) {
        const auto & pnw = dec(pnw_t);
        std::vector<float> yn_all(static_cast<size_t>(T) * E_c);
        for (uint32_t t = 0; t < T; ++t) {
            rms_row(y.data() + static_cast<size_t>(t) * E_c, pnw.data(), E_c, c.rms_eps,
                    yn_all.data() + static_cast<size_t>(t) * E_c);
        }
        apply_ablate_write(il_cur, yn_all.data(), T, E_c);
        for (uint32_t t = 0; t < T; ++t) {
            const float * yn = yn_all.data() + static_cast<size_t>(t) * E_c;
            float * xt = x_streams.data() + static_cast<size_t>(t) * HE;
            for (uint32_t s = 0; s < HC_c; ++s) {
                const float ps = post[static_cast<size_t>(t) * HC_c + s];
                float * xs = xt + static_cast<size_t>(s) * E_c;
                for (uint32_t d = 0; d < E_c; ++d) xs[d] += yn[d] * ps;
            }
        }
    };

    const uint32_t n_run = (max_layers_ > 0 && max_layers_ < c.n_trunk) ? max_layers_ : c.n_trunk;
    for (uint32_t il = 0; il < n_run; ++il) {
        check_cancel();
        layer_state & st = layers[il];

        const int eg_mod = c.eg_module_of(il);
        if (eg_mod >= 0 && c.ple_table != nullptr) {
            const int cols = c.eg_cols();
            const uint32_t hd = c.eg_dim;
            const uint32_t ngram = c.eg_ngram;
            const uint64_t * mult = c.eg_mult.data() + static_cast<size_t>(eg_mod) * ngram;
            const uint64_t * primes = c.eg_primes.data() + static_cast<size_t>(eg_mod) * static_cast<size_t>(cols);
            const uint64_t * offs = c.eg_offsets.data() + static_cast<size_t>(eg_mod) * static_cast<size_t>(cols);
            const auto & ln_w = dec(binder.find(il, hy4_eg_lookup_norm));
            const auto & kv_b = dec(binder.find(il, hy4_eg_kv_b));
            const auto & egate = dec(binder.find(il, hy4_eg_gate));
            const auto & hcs = dec(binder.find(il, hy4_eg_hc_scale));
            const auto & gamma = dec(binder.find(il, hy4_eg_pre_gamma));
            const gguf_tensor * eg_kv_t = binder.find(il, hy4_eg_kv);
            const uint8_t * tbl = static_cast<const uint8_t *>(c.ple_table->data);
            // v1.2.40 Hy4.1-Flash optional BF16/F16/F32 per-row Engram scales (embedded tensor or sibling *.bf16).
            const gguf_tensor * eg_scales_t = source.file().tensor("per_layer_token_embd_scale.weight");
            if (!eg_scales_t) eg_scales_t = source.file().tensor("engram_scales.weight");
            const char * env_sc = std::getenv("HY4_ENGRAM_SCALES");
            const bool sc_disabled = (env_sc && *env_sc && std::strcmp(env_sc, "0") == 0);
            if (!sc_disabled && !eg_scales_t && !hy4_eg_scale_probed_ && c.ple_table->ne[1] > 0) {
                // Finding H1 (P0): Perform all path construction, discovery, and reader open
                // into local state; publish hy4_eg_scale_reader_ and hy4_eg_scale_probed_ ONLY
                // after lookup completes without throwing so interrupted/OOM probes retry cleanly.
                notify_cpu_step_phase("hy4_pre_scale_probe", il);
                const uint64_t nrows = static_cast<uint64_t>(c.ple_table->ne[1]);
                bool candidate_open_failed = false;
                auto open_bf16 = [&](const std::string & path) -> std::unique_ptr<maya::side::Reader> {
                    if (path.empty() || !q4::file_exists(path)) return nullptr;
                    maya::side::table_desc desc{};
                    desc.struct_size = sizeof(desc);
                    desc.kind        = 2u;
                    desc.type        = static_cast<uint32_t>(maya::side::row_bf16);
                    desc.rows        = nrows;
                    desc.values      = 1u;
                    desc.encoded     = 2u;
                    desc.scale       = 1.0f;
                    desc.flags       = 0u;
                    std::string err;
                    auto r = maya::side::open_file(path.c_str(), desc, 0u, false, &err);
                    if (!r && !err.empty()) {
                        candidate_open_failed = true;
                        if (err.find("bad_alloc") != std::string::npos ||
                            err.find("bad allocation") != std::string::npos) {
                            throw std::bad_alloc();
                        }
                    }
                    return r;
                };
                std::unique_ptr<maya::side::Reader> probed_reader;
                if (env_sc && *env_sc && std::strcmp(env_sc, "1") != 0) {
                    const std::string env_path(env_sc);
                    probed_reader = open_bf16(env_path);
                } else {
                    auto try_dir_of = [&](const std::string & sp) -> std::unique_ptr<maya::side::Reader> {
                        if (sp.empty()) return nullptr;
                        const size_t sep = sp.find_last_of("/\\");
                        const std::string dir  = (sep == std::string::npos) ? std::string(".") : sp.substr(0, sep);
                        const std::string base = (sep == std::string::npos) ? sp : sp.substr(sep + 1);
                        const char slash       = (sep == std::string::npos) ? '/' : sp[sep];
                        const std::string suf  = "engram-scales.bf16";
                        std::string best;
                        size_t best_cp = 0;
                        for (const std::string & name : q4::list_files(dir)) {
                            if (name.size() < suf.size() || name.compare(name.size() - suf.size(), suf.size(), suf) != 0)
                                continue;
                            size_t cp = 0;
                            const size_t lim = std::min(base.size(), name.size());
                            while (cp < lim && base[cp] == name[cp]) ++cp;
                            if (best.empty() || cp > best_cp) { best = name; best_cp = cp; }
                        }
                        if (best.empty()) return nullptr;
                        return open_bf16((sep == std::string::npos) ? best : (dir + slash + best));
                    };
                    if (c.ple_table->part < source.file().n_parts()) {
                        probed_reader = try_dir_of(source.file().part_path(c.ple_table->part));
                    }
                    if (!probed_reader && source.file().n_parts() > 0u) {
                        probed_reader = try_dir_of(source.file().part_path(0u));
                    }
                }
                if (probed_reader || !candidate_open_failed) {
                    hy4_eg_scale_reader_ = std::move(probed_reader);
                    hy4_eg_scale_probed_ = true;
                }
            }
            auto row_scale = [&](uint64_t r) -> float {
                if (sc_disabled) return 1.0f;
                if (eg_scales_t && r < static_cast<uint64_t>(eg_scales_t->nelements())) {
                    if (eg_scales_t->type == q4::T_BF16) {
                        uint16_t b = 0;
                        std::memcpy(&b, eg_scales_t->data + r * 2u, 2u);
                        return q4::bf16_to_fp32(b);
                    }
                    if (eg_scales_t->type == q4::T_F16) {
                        uint16_t h = 0;
                        std::memcpy(&h, eg_scales_t->data + r * 2u, 2u);
                        return q4::fp16_to_fp32(h);
                    }
                    if (eg_scales_t->type == q4::T_F32) {
                        float f = 1.0f;
                        std::memcpy(&f, eg_scales_t->data + r * 4u, 4u);
                        return f;
                    }
                }
                if (hy4_eg_scale_reader_ && r < hy4_eg_scale_reader_->table().rows) {
                    const uint32_t rid = static_cast<uint32_t>(r);
                    float sc_out = 1.0f;
                    hy4_eg_scale_reader_->gather(&rid, 1u, &sc_out, /*prefetch=*/false);
                    return sc_out;
                }
                return 1.0f;
            };

            auto cid = [&](uint32_t tk) -> int64_t {
                if (tk == kHy4UnavailableToken || tk >= c.eg_token_map.size()) return -1;
                return static_cast<int64_t>(c.eg_token_map[tk]);
            };

            std::vector<float> eg_r(static_cast<size_t>(T) * static_cast<size_t>(cols) * hd, 0.0f);
            std::vector<float> eg_valid(T, 0.0f);
            std::vector<float> raw_f(hd);
            for (uint32_t t = 0; t < T; ++t) {
                const uint32_t p = pos0 + t;
                const int64_t c0 = cid(hy4_tok_at(p));
                const bool dead = c0 < 0;
                eg_valid[t] = dead ? 0.0f : 1.0f;
                uint64_t toks[8] = {};
                toks[0] = static_cast<uint64_t>(dead ? c.eg_pad : c0);
                for (uint32_t sft = 1; sft < ngram; ++sft) {
                    const int64_t cc = (p < sft) ? -1 : cid(hy4_tok_at(p - sft));
                    toks[sft] = static_cast<uint64_t>(cc < 0 ? c.eg_pad : cc);
                }
                uint64_t rolling = toks[0] * mult[0];
                for (uint32_t oo = 1; oo < ngram; ++oo) {
                    rolling ^= toks[oo] * mult[oo];
                    for (uint32_t h = 0; h < c.eg_heads; ++h) {
                        const int col = static_cast<int>((oo - 1u) * c.eg_heads + h);
                        const uint64_t row = (rolling % primes[col]) + offs[col];
                        const uint8_t * rp = tbl + row * static_cast<uint64_t>(hd);
                        const float rsc = row_scale(row);
                        double ss = 0.0;
                        for (uint32_t d = 0; d < hd; ++d) {
                            const float v = q4::e4m3_to_fp32(rp[d]) * rsc;
                            raw_f[d] = v;
                            ss += static_cast<double>(v) * static_cast<double>(v);
                        }
                        const float rr = 1.0f / std::sqrt(static_cast<float>(ss / static_cast<double>(hd)) + c.eg_eps);
                        float * dst = eg_r.data() + (static_cast<size_t>(t) * static_cast<size_t>(cols) + col) * hd;
                        for (uint32_t d = 0; d < hd; ++d) {
                            dst[d] = raw_f[d] * rr * ln_w[static_cast<size_t>(col) * hd + d] * eg_valid[t];
                        }
                    }
                }
            }
            const std::vector<float> eg_kvo = project_otf(eg_kv_t, eg_r.data(), T);
            for (uint32_t t = 0; t < T; ++t) {
                if (eg_valid[t] == 0.0f) continue;
                const float * kt = eg_kvo.data() + static_cast<size_t>(t) * (HC_c + 1u) * E_c;
                float * xt = x_streams.data() + static_cast<size_t>(t) * HE;
                std::vector<float> gates(HC_c, 0.0f);
                for (uint32_t s = 0; s < HC_c; ++s) {
                    double sx = 0.0, sk = 0.0, sd = 0.0;
                    for (uint32_t d = 0; d < E_c; ++d) {
                        const float xv = xt[static_cast<size_t>(s) * E_c + d];
                        const float kvv = kt[static_cast<size_t>(s) * E_c + d] + kv_b[static_cast<size_t>(s) * E_c + d];
                        sx += static_cast<double>(xv) * xv;
                        sk += static_cast<double>(kvv) * kvv;
                        sd += static_cast<double>(xv) * kvv * egate[static_cast<size_t>(s) * E_c + d];
                    }
                    const float rx = 1.0f / std::sqrt(static_cast<float>(sx / E_c) + c.eg_eps);
                    const float rk = 1.0f / std::sqrt(static_cast<float>(sk / E_c) + c.eg_eps);
                    const float dot = static_cast<float>(sd) * rx * rk / std::sqrt(static_cast<float>(E_c));
                    const float mag = std::sqrt(std::max(std::fabs(dot), 1e-6f));
                    gates[s] = sigf(dot < 0.0f ? -mag : mag);
                }
                double sv = 0.0;
                for (uint32_t d = 0; d < E_c; ++d) {
                    const float vv = kt[static_cast<size_t>(HC_c) * E_c + d] + kv_b[static_cast<size_t>(HC_c) * E_c + d];
                    sv += static_cast<double>(vv) * vv;
                }
                const float rv = 1.0f / std::sqrt(static_cast<float>(sv / E_c) + c.eg_eps);
                for (uint32_t d = 0; d < E_c; ++d) {
                    const float sig =
                        (kt[static_cast<size_t>(HC_c) * E_c + d] + kv_b[static_cast<size_t>(HC_c) * E_c + d]) * rv *
                        gamma[d];
                    for (uint32_t s = 0; s < HC_c; ++s) {
                        xt[static_cast<size_t>(s) * E_c + d] += sig * (gates[s] + hcs[static_cast<size_t>(s) * E_c + d]);
                    }
                }
            }
        }

        std::vector<float> xa, post_attn;
        hc_pre_pass(binder.find(il, hy4_hc_attn_fn), binder.find(il, hy4_hc_attn_base),
                    binder.find(il, hy4_hc_attn_scale), binder.find(il, hy4_attn_norm), xa, post_attn);

        const uint32_t H_l = c.heads[il];
        const bool is_swa = c.is_swa[il] != 0;
        const bool has_ix = c.has_indexer[il] != 0;
        const float rbase = is_swa ? c.rope_base_swa : c.rope_base;
        const float log_base = std::log(rbase);

        const std::vector<float> qa = project_otf(binder.find(il, hy4_attn_q_a), xa.data(), T);
        std::vector<float> qr(static_cast<size_t>(T) * QR);
        const auto & qan = dec(binder.find(il, hy4_attn_q_a_norm));
        for (uint32_t t = 0; t < T; ++t) {
            rms_row(qa.data() + static_cast<size_t>(t) * QR, qan.data(), QR, c.rms_eps,
                    qr.data() + static_cast<size_t>(t) * QR);
        }
        const std::vector<float> q = project_otf(binder.find(il, hy4_attn_q_b), qr.data(), T);
        const std::vector<float> gate_a = project_otf(binder.find(il, hy4_attn_gate), xa.data(), T);

        const int32_t kv_src_il = (il < c.layer_kv_src.size()) ? c.layer_kv_src[il] : -1;
        const bool is_yoco_consumer = (kv_src_il >= 0 && static_cast<uint32_t>(kv_src_il) != il);
        layer_state & kv_st = is_yoco_consumer ? layers[static_cast<size_t>(kv_src_il)] : st;
        const uint32_t seq_end = pos0 + T;
        if (!is_yoco_consumer) {
            const std::vector<float> kvr = project_otf(binder.find(il, hy4_attn_kv_a), xa.data(), T);
            const auto & kvan = dec(binder.find(il, hy4_attn_kv_a_norm));
            persistent_mutated = true;
            if (kv_ring_on) {
                maya::kv::Store & store = ensure_kv_store(st, 1u, KR);
                std::vector<float> kpad(st.kv_store_pad, 0.0f), vpad(st.kv_store_pad, 0.0f);
                for (uint32_t t = 0; t < T; ++t) {
                    const float * src = kvr.data() + static_cast<size_t>(t) * KR;
                    rms_row(src, kvan.data(), KL, c.rms_eps, kpad.data());
                    for (uint32_t p = 0; p < R / 2; ++p) {
                        float a = src[KL + 2 * p], b = src[KL + 2 * p + 1];
                        rope_pair_fn(a, b, static_cast<float>(pos0 + t), p, R, log_base);
                        kpad[KL + 2 * p] = a;
                        kpad[KL + 2 * p + 1] = b;
                    }
                    std::memcpy(vpad.data(), kpad.data(), static_cast<size_t>(KR) * sizeof(float));
                    store.append(kpad.data(), vpad.data());
                }
            } else {
                if (st.hy4_kv_cache.size() < static_cast<size_t>(seq_end) * KR)
                    st.hy4_kv_cache.resize(static_cast<size_t>(seq_end) * KR, 0.0f);
                for (uint32_t t = 0; t < T; ++t) {
                    const float * src = kvr.data() + static_cast<size_t>(t) * KR;
                    float * dst = st.hy4_kv_cache.data() + static_cast<size_t>(pos0 + t) * KR;
                    rms_row(src, kvan.data(), KL, c.rms_eps, dst);
                    for (uint32_t p = 0; p < R / 2; ++p) {
                        float a = src[KL + 2 * p], b = src[KL + 2 * p + 1];
                        rope_pair_fn(a, b, static_cast<float>(pos0 + t), p, R, log_base);
                        dst[KL + 2 * p] = a;
                        dst[KL + 2 * p + 1] = b;
                    }
                }
            }
            notify_cpu_step_phase("hy4_post_kv_write", il);
        }

        const gguf_tensor * kb_t = binder.find(il, hy4_attn_k_b);
        std::vector<float> qcat(static_cast<size_t>(T) * H_l * KR, 0.0f);
        for (uint32_t t = 0; t < T; ++t) {
            for (uint32_t h = 0; h < H_l; ++h) {
                const float * qh = q.data() + (static_cast<size_t>(t) * H_l + h) * KM;
                float * qch = qcat.data() + (static_cast<size_t>(t) * H_l + h) * KR;
                mvec_slice_otf(kb_t, h, qh, qch);
                for (uint32_t p = 0; p < R / 2; ++p) {
                    float a = qh[NOPE + 2 * p], b = qh[NOPE + 2 * p + 1];
                    rope_pair_fn(a, b, static_cast<float>(pos0 + t), p, R, log_base);
                    qch[KL + 2 * p] = a;
                    qch[KL + 2 * p + 1] = b;
                }
            }
        }

        std::vector<std::vector<int32_t>> sel_keys;
        if (has_ix) {
            const uint32_t IH = c.ix_heads, ID = c.ix_dim, KP = c.ix_kpool;
            std::vector<float> iq = project_otf(binder.find(il, hy4_ix_q_b), qr.data(), T);
            for (uint32_t t = 0; t < T; ++t) {
                for (uint32_t h = 0; h < IH; ++h) {
                    float * qh = iq.data() + (static_cast<size_t>(t) * IH + h) * ID + (ID - R);
                    for (uint32_t p = 0; p < R / 2; ++p) {
                        rope_pair_fn(qh[2 * p], qh[2 * p + 1], static_cast<float>(pos0 + t), p, R, log_base);
                    }
                }
            }
            const std::vector<float> ik_raw = project_otf(binder.find(il, hy4_ix_k), xa.data(), T);
            const auto & ik_nw = dec(binder.find(il, hy4_ix_k_norm));
            std::vector<float> ik(static_cast<size_t>(T) * ID);
            for (uint32_t t = 0; t < T; ++t) {
                rms_row(ik_raw.data() + static_cast<size_t>(t) * ID, ik_nw.data(), ID, c.rms_eps,
                        ik.data() + static_cast<size_t>(t) * ID);
            }
            const std::vector<float> iv = project_otf(binder.find(il, hy4_ix_val), ik.data(), T);
            const std::vector<float> ig = project_otf(binder.find(il, hy4_ix_gate), ik.data(), T);
            persistent_mutated = true;
            if (st.hy4_ivg_cache.size() < static_cast<size_t>(seq_end) * (2u * ID))
                st.hy4_ivg_cache.resize(static_cast<size_t>(seq_end) * (2u * ID), 0.0f);
            for (uint32_t t = 0; t < T; ++t) {
                float * dst = st.hy4_ivg_cache.data() + static_cast<size_t>(pos0 + t) * (2u * ID);
                std::memcpy(dst, iv.data() + static_cast<size_t>(t) * ID, ID * sizeof(float));
                std::memcpy(dst + ID, ig.data() + static_cast<size_t>(t) * ID, ID * sizeof(float));
            }
            notify_cpu_step_phase("hy4_post_ivg_write", il);

            const uint32_t g0 = pos0 / KP, g1 = seq_end / KP;
            if (g1 > g0) {
                const auto & ape = dec(binder.find(il, hy4_ix_ape));
                const auto & pnorm = dec(binder.find(il, hy4_ix_pnorm));
                if (st.hy4_pooled_cache.size() < static_cast<size_t>(g1) * ID)
                    st.hy4_pooled_cache.resize(static_cast<size_t>(g1) * ID, 0.0f);
                std::vector<float> pv(ID);
                for (uint32_t g = g0; g < g1; ++g) {
                    for (uint32_t d = 0; d < ID; ++d) {
                        float lg[16];
                        float mx = -std::numeric_limits<float>::infinity();
                        for (uint32_t k = 0; k < KP; ++k) {
                            const uint32_t p = g * KP + k;
                            lg[k] = st.hy4_ivg_cache[static_cast<size_t>(p) * (2u * ID) + ID + d] +
                                    ape[static_cast<size_t>(k) * ID + d];
                            mx = std::max(mx, lg[k]);
                        }
                        float den = 0.0f, num = 0.0f;
                        for (uint32_t k = 0; k < KP; ++k) {
                            const uint32_t p = g * KP + k;
                            const float e = std::exp(lg[k] - mx);
                            den += e;
                            num += e * st.hy4_ivg_cache[static_cast<size_t>(p) * (2u * ID) + d];
                        }
                        pv[d] = (den > 0.0f) ? (num / den) : 0.0f;
                    }
                    float * dst = st.hy4_pooled_cache.data() + static_cast<size_t>(g) * ID;
                    rms_row(pv.data(), pnorm.data(), ID, c.rms_eps, dst);
                    for (uint32_t p = 0; p < R / 2; ++p) {
                        rope_pair_fn(dst[ID - R + 2 * p], dst[ID - R + 2 * p + 1], static_cast<float>(g * KP), p, R,
                                     log_base);
                    }
                }
            }

            const std::vector<float> wt_raw = project_otf(binder.find(il, hy4_ix_proj), xa.data(), T);
            const float wt_scale = 1.0f / std::sqrt(static_cast<float>(ID * IH));
            const uint32_t top_pools = (c.ix_top_k / KP > 0) ? (c.ix_top_k / KP - 1u) : 0u;
            sel_keys.resize(T);
            for (uint32_t t = 0; t < T; ++t) {
                const uint32_t pos = pos0 + t;
                const uint32_t nv = pos / KP;
                std::vector<uint32_t> picked;
                if (nv <= top_pools) {
                    picked.resize(nv);
                    for (uint32_t g = 0; g < nv; ++g) picked[g] = g;
                } else {
                    std::vector<std::pair<float, uint32_t>> sc(nv);
                    for (uint32_t g = 0; g < nv; ++g) {
                        const float * pk = st.hy4_pooled_cache.data() + static_cast<size_t>(g) * ID;
                        float s_val = 0.0f;
                        for (uint32_t h = 0; h < IH; ++h) {
                            const float * qh = iq.data() + (static_cast<size_t>(t) * IH + h) * ID;
                            const float d = static_cast<float>(dot_d(qh, pk, ID));
                            if (d > 0.0f) s_val += d * (wt_raw[static_cast<size_t>(t) * IH + h] * wt_scale);
                        }
                        if (!std::isfinite(s_val)) s_val = -1e38f;
                        sc[g] = {s_val, g};
                    }
                    std::stable_sort(sc.begin(), sc.end(), [](const auto & a, const auto & b) {
                        if (a.first != b.first) return a.first > b.first;
                        return a.second < b.second;
                    });
                    picked.resize(top_pools);
                    for (uint32_t i = 0; i < top_pools; ++i) picked[i] = sc[i].second;
                    std::sort(picked.begin(), picked.end());
                }
                auto & kt = sel_keys[t];
                kt.reserve(picked.size() * KP + (pos % KP + 1u));
                for (uint32_t g : picked) {
                    for (uint32_t k = 0; k < KP; ++k) kt.push_back(static_cast<int32_t>(g * KP + k));
                }
                for (uint32_t k = 0; k <= (pos % KP); ++k) kt.push_back(static_cast<int32_t>(nv * KP + k));
            }
        }

        const gguf_tensor * sinks_t = binder.find(il, hy4_attn_sinks);
        const float * sinks = sinks_t ? dec(sinks_t).data() : nullptr;
        const float attn_scale = 1.0f / std::sqrt(static_cast<float>(KM));
        std::vector<float> o_lat(static_cast<size_t>(T) * H_l * KL, 0.0f);
        maya::kv::Store * hy4_store = kv_ring_on ? kv_st.kv_store.get() : nullptr;
        std::vector<float> hy4_fk_buf, hy4_fv_buf;
        if (kv_ring_on) {
            if (!hy4_store || static_cast<uint64_t>(kv_st.kv_store_pad) < KR || hy4_store->values() < KR) {
                throw std::runtime_error("CPU reference(hy4): KV ring store missing or narrower than row width");
            }
            hy4_fk_buf.resize(kv_st.kv_store_pad);
            hy4_fv_buf.resize(kv_st.kv_store_pad);
        }
        for (uint32_t t = 0; t < T; ++t) {
            const uint32_t pos = pos0 + t;
            const uint32_t swa_lo = (c.n_swa > 0 && pos + 1u > c.n_swa) ? (pos + 1u - c.n_swa) : 0u;
            const size_t nk = has_ix ? sel_keys[t].size() : static_cast<size_t>(pos - swa_lo + 1u);
            std::vector<float> ring_kr;
            if (hy4_store) {
                ring_kr.resize(nk * KR);
                for (size_t idx = 0; idx < nk; ++idx) {
                    const uint32_t j =
                        has_ix ? static_cast<uint32_t>(sel_keys[t][idx]) : (swa_lo + static_cast<uint32_t>(idx));
                    hy4_store->fetch(j, hy4_fk_buf.data(), hy4_fv_buf.data(), true);
                    std::memcpy(ring_kr.data() + idx * KR, hy4_fk_buf.data(), static_cast<size_t>(KR) * sizeof(float));
                }
            }
            for (uint32_t h = 0; h < H_l; ++h) {
                const float * qh = qcat.data() + (static_cast<size_t>(t) * H_l + h) * KR;
                float * oh = o_lat.data() + (static_cast<size_t>(t) * H_l + h) * KL;
                bool has_m = (sinks != nullptr);
                float m = has_m ? sinks[h] : -std::numeric_limits<float>::infinity();
                float denom = has_m ? 1.0f : 0.0f;
                std::fill(oh, oh + KL, 0.0f);
                for (size_t idx = 0; idx < nk; ++idx) {
                    const uint32_t j =
                        has_ix ? static_cast<uint32_t>(sel_keys[t][idx]) : (swa_lo + static_cast<uint32_t>(idx));
                    const float * kr = hy4_store ? (ring_kr.data() + idx * KR)
                                                 : (kv_st.hy4_kv_cache.data() + static_cast<size_t>(j) * KR);
                    const float score = static_cast<float>(dot_d(qh, kr, KR)) * attn_scale;
                    float alpha = 1.0f, wj = 0.0f;
                    if (!has_m) {
                        m = score;
                        denom = 1.0f;
                        has_m = true;
                        alpha = 0.0f;
                        wj = 1.0f;
                    } else if (score > m) {
                        alpha = std::exp(m - score);
                        m = score;
                        denom = denom * alpha + 1.0f;
                        wj = 1.0f;
                    } else {
                        wj = std::exp(score - m);
                        denom += wj;
                    }
                    for (uint32_t d = 0; d < KL; ++d) oh[d] = oh[d] * alpha + wj * kr[d];
                }
                const float inv_d = (denom > 0.0f) ? (1.0f / denom) : 0.0f;
                for (uint32_t d = 0; d < KL; ++d) oh[d] *= inv_d;
            }
        }

        const gguf_tensor * vb_t = binder.find(il, hy4_attn_v_b);
        std::vector<float> ob(static_cast<size_t>(T) * H_l * VM);
        for (uint32_t t = 0; t < T; ++t) {
            for (uint32_t h = 0; h < H_l; ++h) {
                mvec_slice_otf(vb_t, h, o_lat.data() + (static_cast<size_t>(t) * H_l + h) * KL,
                               ob.data() + (static_cast<size_t>(t) * H_l + h) * VM);
            }
        }
        for (size_t i = 0; i < ob.size(); ++i) ob[i] *= sigf(gate_a[i]);
        const std::vector<float> y_attn = project_otf(binder.find(il, hy4_attn_output), ob.data(), T);
        hc_post_pass(il, y_attn, post_attn, binder.find(il, hy4_post_attn_norm));

        std::vector<float> xf, post_ffn;
        hc_pre_pass(binder.find(il, hy4_hc_ffn_fn), binder.find(il, hy4_hc_ffn_base),
                    binder.find(il, hy4_hc_ffn_scale), binder.find(il, hy4_ffn_norm), xf, post_ffn);

        std::vector<float> y_ffn(static_cast<size_t>(T) * E_c, 0.0f);
        if (c.is_dense[il]) {
            const std::vector<float> dg = project_otf(binder.find(il, hy4_ffn_gate), xf.data(), T);
            const std::vector<float> du = project_otf(binder.find(il, hy4_ffn_up), xf.data(), T);
            std::vector<float> dh(dg.size());
            for (size_t i = 0; i < dg.size(); ++i) dh[i] = (dg[i] * sigf(dg[i])) * du[i];
            y_ffn = project_otf(binder.find(il, hy4_ffn_down), dh.data(), T);
        } else {
            const uint32_t NE_c = c.NE, K_c = std::min(c.NEU, NE_c), NLAT_c = c.NLAT, FFE_c = c.FFE;
            const float limit = (il < c.swiglu_limit.size()) ? c.swiglu_limit[il] : 0.0f;
            const std::vector<float> rlog = project_otf(binder.find(il, hy4_ffn_gate_inp), xf.data(), T);
            const gguf_tensor * rb_t = binder.find(il, hy4_exp_probs_b);
            const float * rb = rb_t ? dec(rb_t).data() : nullptr;

            const gguf_tensor * rdown_t = binder.find(il, hy4_ffn_routed_down);
            const gguf_tensor * rup_t = binder.find(il, hy4_ffn_routed_up);
            const std::vector<float> lat_in = rdown_t ? project_otf(rdown_t, xf.data(), T) : xf;
            const gguf_tensor * eg_t = binder.find(il, hy4_ffn_gate_exps);
            const gguf_tensor * eu_t = binder.find(il, hy4_ffn_up_exps);
            const gguf_tensor * ed_t = binder.find(il, hy4_ffn_down_exps);

            std::vector<float> lat_out(static_cast<size_t>(T) * NLAT_c, 0.0f);
            std::vector<float> ge(FFE_c), ue(FFE_c), he(FFE_c), de(NLAT_c);
            for (uint32_t t = 0; t < T; ++t) {
                std::vector<std::pair<float, uint32_t>> cand(NE_c);
                std::vector<float> probs(NE_c);
                const float * lr = rlog.data() + static_cast<size_t>(t) * NE_c;
                for (uint32_t e = 0; e < NE_c; ++e) {
                    const float pv = std::isfinite(lr[e]) ? sigf(lr[e]) : 0.0f;
                    probs[e] = pv;
                    const float bv = (rb && std::isfinite(rb[e])) ? rb[e] : 0.0f;
                    float sv = pv + bv;
                    if (!std::isfinite(sv)) sv = -1e38f;
                    cand[e] = {sv, e};
                }
                std::stable_sort(cand.begin(), cand.end(), [](const auto & a, const auto & b) {
                    if (a.first != b.first) return a.first > b.first;
                    return a.second < b.second;
                });
                double sum = 0.0;
                for (uint32_t j = 0; j < K_c; ++j) sum += static_cast<double>(probs[cand[j].second]);
                const double den = c.w_norm ? std::max(sum, 6.103515625e-5) : 1.0;

                const float * lt = lat_in.data() + static_cast<size_t>(t) * NLAT_c;
                float * lo = lat_out.data() + static_cast<size_t>(t) * NLAT_c;
                for (uint32_t j = 0; j < K_c; ++j) {
                    const uint32_t ex = cand[j].second;
                    const float w =
                        static_cast<float>(static_cast<double>(probs[ex]) / den * static_cast<double>(c.w_scale));
                    mvec_slice_otf(eg_t, ex, lt, ge.data());
                    mvec_slice_otf(eu_t, ex, lt, ue.data());
                    for (uint32_t d = 0; d < FFE_c; ++d) {
                        float gv = ge[d], uv = ue[d];
                        if (limit > 0.0f) {
                            gv = std::min(gv, limit);
                            uv = std::max(-limit, std::min(limit, uv));
                        }
                        he[d] = (gv * sigf(gv)) * uv;
                    }
                    mvec_slice_otf(ed_t, ex, he.data(), de.data());
                    for (uint32_t d = 0; d < NLAT_c; ++d) lo[d] += w * de[d];
                }
            }
            y_ffn = rup_t ? project_otf(rup_t, lat_out.data(), T) : std::move(lat_out);

            const gguf_tensor * sg_t = binder.find(il, hy4_ffn_gate_shexp);
            const gguf_tensor * su_t = binder.find(il, hy4_ffn_up_shexp);
            const gguf_tensor * sd_t = binder.find(il, hy4_ffn_down_shexp);
            if (sg_t && su_t && sd_t) {
                const std::vector<float> sg = project_otf(sg_t, xf.data(), T);
                const std::vector<float> su = project_otf(su_t, xf.data(), T);
                std::vector<float> sh(sg.size());
                for (size_t i = 0; i < sg.size(); ++i) sh[i] = (sg[i] * sigf(sg[i])) * su[i];
                const std::vector<float> sy = project_otf(sd_t, sh.data(), T);
                for (size_t i = 0; i < y_ffn.size(); ++i) y_ffn[i] += sy[i];
            }
        }
        hc_post_pass(il, y_ffn, post_ffn, binder.find(il, hy4_post_ffw_norm));
    }

    const auto & hfn = dec(c.out_hc_fn);
    const auto & hbase = dec(c.out_hc_base);
    const auto & hscale = dec(c.out_hc_scale);
    const auto & onw = dec(out_norm);
    const float * xt_last = x_streams.data() + static_cast<size_t>(T - 1u) * HE;
    double ss = 0.0;
    for (uint32_t i = 0; i < HE; ++i) ss += static_cast<double>(xt_last[i]) * static_cast<double>(xt_last[i]);
    const float r_he = 1.0f / std::sqrt(static_cast<float>(ss / static_cast<double>(HE)) + c.rms_eps);
    std::vector<float> hcur(E_c, 0.0f), hn(E_c, 0.0f);
    for (uint32_t s = 0; s < HC_c; ++s) {
        const float m = static_cast<float>(dot_d(hfn.data() + static_cast<size_t>(s) * HE, xt_last, HE)) * r_he;
        const float pre_s = sigf(m * hscale[0] + hbase[s]) + c.hc_eps;
        const float * xs = xt_last + static_cast<size_t>(s) * E_c;
        for (uint32_t d = 0; d < E_c; ++d) hcur[d] += pre_s * xs[d];
    }
    rms_row(hcur.data(), onw.data(), E_c, c.rms_eps, hn.data());
    std::vector<float> logits(c.V);
    mvec_slice_otf(out_w, 0, hn.data(), logits.data());
    for (float l : logits) {
        if (!std::isfinite(l)) throw std::runtime_error("CPU reference(hy4): non-finite logits");
    }
    if (!layers.empty()) {
        persistent_mutated = true;
        layers.back().last_tap = std::move(hn);
    }
    if (embd_override) {
        hy4_token_hist_.insert(hy4_token_hist_.end(), T, kHy4UnavailableToken);
    } else {
        hy4_token_hist_.insert(hy4_token_hist_.end(), tokens, tokens + T);
    }
    position += T;
    ++steps;
    hy4_guard.dismiss();
    return logits;
}

void cpu_model::impl::initialize() {
    if (module && module->id && std::strcmp(module->id, "ik2") == 0 && binder.find(0, ik2_tok_embd) != nullptr) {
        ik2_real_ = true;
        init_ik2_real();
        return;
    }
    if (module && module->id && std::strcmp(module->id, "nemochonk") == 0 && binder.find(0, nc_tok_embd) != nullptr) {
        nc_real_ = true;
        init_nc_real();
        return;
    }
    if (module && module->id && std::strcmp(module->id, "glm53") == 0 && binder.find(0, glm53_tok_embd) != nullptr &&
        source.architecture() != "glm-dsa") {
        glm53_real_ = true;
        init_glm53_real();
        return;
    }
    if (module && module->id && std::strcmp(module->id, "ds4") == 0 && binder.find(0, ds4_tok_embd) != nullptr) {
        ds4_real_ = true;
        init_ds4_real();
        return;
    }
    if (module && module->id && std::strcmp(module->id, "hy4") == 0 && binder.find(0, hy4_tok_embd) != nullptr) {
        hy4_real_ = true;
        init_hy4_real();
        return;
    }
    auto checked_u32 = [](int64_t val, const char * what) -> uint32_t {
        if (val < 0 || val > static_cast<int64_t>(UINT32_MAX))
            throw std::runtime_error(std::string("CPU reference: invalid ") + what);
        return static_cast<uint32_t>(val);
    };
    E = checked_u32(geom.n_embd, "n_embd");
    H = checked_u32(geom.heads, "heads");
    HD = checked_u32(geom.head_dim, "head_dim");
    KVH = checked_u32(geom.kv_heads, "kv_heads");
    HC = checked_u32(geom.hc_mult, "hc_mult");
    NE = checked_u32(geom.n_expert, "n_expert");
    if (qwen4) {
        NFF = checked_u32(geom.ff_exp, "ff_exp");
        FF_EXP = NFF;
        NS = checked_u32(geom.n_ff_shexp, "n_ff_shexp");
    } else {
        uint32_t v = 0;
        const std::string p = source.prefix() + ".";
        if (source.get_u32(p + "feed_forward_length", v)) NFF = v;
        uint32_t vf = 0;
        FF_EXP = source.get_u32(p + "expert_feed_forward_length", vf) ? vf : NFF;
        uint32_t vs = 0;
        NS = source.get_u32(p + "expert_shared_feed_forward_length", vs) ? vs : NFF;
    }
    uint32_t v = 0;
    const std::string p = source.prefix() + ".";
    NEU = source.get_u32(p + "expert_used_count", v) ? v : (NE >= 2 ? 2u : 1u);
    ROT = source.get_u32(p + "rope.dimension_count", v) ? v : 32u;
    W = source.get_u32(p + "attention.sliding_window", v) ? v : 128u;
    V = source.get_u32(p + "vocab_size", v) ? v : 0;
    if (E == 0 || H == 0 || HD == 0 || KVH == 0 || H % KVH != 0 ||
        static_cast<uint64_t>(E) != static_cast<uint64_t>(H) * static_cast<uint64_t>(HD) ||
        (HC > 1 && static_cast<uint64_t>(HC) * static_cast<uint64_t>(E) > UINT32_MAX))
        throw std::runtime_error("CPU reference: invalid model geometry");
    if (NE == 0 || NFF == 0 || NS == 0) throw std::runtime_error("CPU reference: invalid MoE geometry");
    if (qwen4) {
        tok_embd = source.file().tensor("token_embd.weight");
        out_w = source.file().tensor("output.weight");
        out_norm = source.file().tensor("output_norm.weight");
        if (!out_norm) out_norm = source.file().tensor("output_hc_norm.weight");
    } else {
        tok_embd = binder.find(0, recipe::role_tok_embd);
        out_w = binder.find(0, recipe::role_output);
        out_norm = binder.find(0, recipe::role_output_norm);
        if (!out_w) out_w = tok_embd;
    }
    if (!tok_embd || tok_embd->ne[0] != E || !out_w || out_w->ne[0] != E)
        throw std::runtime_error("CPU reference: missing embedding or output head");
    if (tok_embd->ne[1] <= 0 || tok_embd->ne[1] > static_cast<int64_t>(UINT32_MAX))
        throw std::runtime_error("CPU reference: invalid embedding vocabulary size");
    if (V == 0) V = static_cast<uint32_t>(tok_embd->ne[1]);
    if (tok_embd->ne[1] != static_cast<int64_t>(V) || out_w->ne[1] != static_cast<int64_t>(V))
        throw std::runtime_error("CPU reference: embedding/output vocabulary mismatch");
    layers.clear();
    layers.resize(n_layer);
    ops = maya_ops_v1{};
    ops.abi_major = MAYA_OPS_ABI_MAJOR;
    ops.abi_minor = MAYA_OPS_ABI_MINOR;
    ops.struct_size = sizeof ops;
    ops.block = &impl::cb_block;
    ops.mm_multi = &impl::cb_mm_multi;
    ops.norm_rope = &impl::cb_norm_rope;
    ops.epilogue = &impl::cb_epilogue;
    ops.kda = &impl::cb_kda;
    ops.mla = &impl::cb_mla;
    ops.msa = &impl::cb_msa;
    ops.swa = &impl::cb_swa;
    ops.hc_stream = &impl::cb_hc_stream;
    ops.kv_step = &impl::cb_kv_step;
    position = 0;
    steps = 0;
    T = 0;
    step_hc = false;
    kv_ring_dirty_ = false;
}

void cpu_model::impl::reset() {
    flush_batch_lanes();
    ++batch_graph_generation_;
    batch_key_cache_.invalidate();
    retire_verify_window();
    unpin_vectors(active_pinned_blocks_, active_pinned_checkpoint_);
    active_slot_tokens_.clear();
    active_shared_prefix_tokens_ = 0u;
    active_chain_hashes_.clear();
    active_kv_chain_hashes_.clear();
    active_prefix_seal_key_.clear();
    active_prefix_mixed_private_ = false;
    history_hashes_.assign(1u, maya::exec::kPrefixHistoryInit);
    ++active_prefix_version_;
    active_slot_poisoned_ = false;
    position = 0;
    steps = 0;
    T = 0;
    step_hc = false;
    kv_ring_dirty_ = false;
    res_.clear();
    streams_.clear();
    normed_.clear();
    mixer_in_.clear();
    epi_act_.clear();
    ffn_out_.clear();
    mixer_out_.clear();
    for (layer_state & st : layers) st = layer_state{};
    for (ds4_src_state & ss : ds4_srcs_) ss = ds4_src_state{};
    ds4_ctoks_.clear();
    current_tokens_.clear();
    hy4_token_hist_.clear();
    maya::exec::clear_local_unusable_owner_token(unusable_owner_token_, static_cast<int32_t>(active_slot_));
}

std::vector<float> cpu_model::impl::forward(const uint32_t * tokens, uint32_t count, bool allow_prefix_attach,
                                            bool allow_prefix_seal) {
    require_not_poisoned("forward");
    if (!tokens || count == 0) throw std::runtime_error("CPU reference: empty input");
    if (count > 65536) throw std::runtime_error("CPU reference: input too long");
    if (position > static_cast<uint32_t>(std::numeric_limits<int32_t>::max()) - count)
        throw std::runtime_error("CPU reference: sequence position overflow");
    retire_verify_window();
    (void) prepare_cancel_exc();
    if (kv_ring_on && kv_ring_dirty_) {
        throw std::runtime_error("cpu_model: KV ring state requires reset() after previous failure");
    }
    if (kv_ring_on && !supports_kv_ring()) {
        const uint32_t eff_vocab = ik2_real_ ? ik2_cfg_.n_vocab : (hy4_real_ ? hy4_cfg_.V : V);
        for (uint32_t t = 0; t < count; ++t) {
            if (tokens[t] >= eff_vocab || (hy4_real_ && tokens[t] == kHy4UnavailableToken)) {
                throw std::runtime_error("CPU reference: token id out of range");
            }
        }
        validate_kv_ring_plan(count);
        const uint64_t steer_dig = current_steering_digest();
        if (history_hashes_.empty()) history_hashes_.push_back(maya::exec::kPrefixHistoryInit);
        history_hashes_.reserve(history_hashes_.size() + count);
        const uint64_t start_steps = steps;
        std::vector<float> logits;
        try {
            check_cancel();
            for (uint32_t i = 0; i < count; ++i) {
                check_cancel();
                logits = forward_unwrapped(tokens + i, 1u);
                history_hashes_.push_back(
                    maya::exec::compute_prefix_history_step(history_hashes_.back(), tokens[i], steer_dig));
            }
        } catch (...) {
            kv_ring_dirty_ = true;
            throw;
        }
        forwarded_tokens_total_ += count;
        steps = start_steps + 1u;
        return logits;
    }
    check_cancel();
    const uint64_t steer_dig = current_steering_digest();
    if (!prefix_sharing_ || !prefix_pool_) {
        maya::exec::track_seal_identity_before_write(position, prefix_model_key(),
                                                     active_prefix_seal_key_, active_prefix_mixed_private_);
        if (!allow_prefix_seal) active_prefix_mixed_private_ = true;
        if (history_hashes_.empty()) history_hashes_.push_back(maya::exec::kPrefixHistoryInit);
        if (history_hashes_.size() != static_cast<size_t>(position) + 1u) {
            throw std::runtime_error("cpu_model: prefix history length mismatch before forward");
        }
        history_hashes_.reserve(history_hashes_.size() + count);
        const uint32_t call_pos_before = position;
        auto non_share_guard = maya::exec::make_scope_exit([&]() noexcept {
            if (position != call_pos_before) {
                retire_verify_window();
                active_slot_poisoned_ = true;
            }
        });
        forwarded_tokens_total_ += count;
        std::vector<float> logits = forward_unwrapped(tokens, count);
        for (uint32_t i = 0; i < count; ++i) {
            history_hashes_.push_back(
                maya::exec::compute_prefix_history_step(history_hashes_.back(), tokens[i], steer_dig));
        }
        non_share_guard.dismiss();
        return logits;
    }

    // Finding 02(c): Arm failure/cancellation guard BEFORE automatic prefix attachment so
    // any throw or cancellation after an automatic prefix hit quarantines the unpublished advance.
    const uint32_t call_pos_before = position;
    auto partial_chunk_guard = maya::exec::make_scope_exit([&]() noexcept {
        if (position != call_pos_before) {
            retire_verify_window();
            active_slot_poisoned_ = true;
        }
    });
    check_cancel();
    uint32_t off = 0u;
    if (allow_prefix_attach && position == 0u && count > 1u) {
        const uint32_t attached = attach_shared_prefix(tokens, count);
        if (attached > 0u && attached < count) {
            off = attached;
        }
    }
    check_cancel();
    const std::string common_seal_key = prefix_model_key();
    maya::exec::track_seal_identity_before_write(position, common_seal_key,
                                                 active_prefix_seal_key_, active_prefix_mixed_private_);
    if (!allow_prefix_seal) active_prefix_mixed_private_ = true;
    if (history_hashes_.empty()) history_hashes_.push_back(maya::exec::kPrefixHistoryInit);
    history_hashes_.reserve(std::max(history_hashes_.size(), static_cast<size_t>(position) + 1u) +
                            static_cast<size_t>(count - off));
    active_slot_tokens_.reserve(std::max(active_slot_tokens_.size(), static_cast<size_t>(position)) +
                                static_cast<size_t>(count - off));

    const uint32_t B = prefix_align();
    std::vector<float> logits;
    while (off < count) {
        check_cancel();
        uint32_t take = count - off;
        if (B > 0u) {
            const uint32_t next_boundary = ((position / B) + 1u) * B;
            const uint32_t to_boundary   = next_boundary - position;
            if (to_boundary > 0u && to_boundary < take) {
                take = to_boundary;
            }
        }
        // B1 / D3 / Finding 10: Truncate physical prefix claims before overwriting rows at `position`
        // and establish/check steering seal identity before mutation.
        maya::exec::truncate_resident_prefix_chain_for_write(active_kv_chain_hashes_, position, B);
        maya::exec::track_seal_identity_before_write(position, common_seal_key,
                                                     active_prefix_seal_key_, active_prefix_mixed_private_);
        if (!allow_prefix_seal) active_prefix_mixed_private_ = true;
        forwarded_tokens_total_ += take;
        logits = forward_unwrapped(tokens + off, take);
        active_slot_tokens_.insert(active_slot_tokens_.end(), tokens + off, tokens + off + take);
        for (uint32_t i = 0; i < take; ++i) {
            history_hashes_.push_back(
                maya::exec::compute_prefix_history_step(history_hashes_.back(), tokens[off + i], steer_dig));
        }
        if (allow_prefix_seal) seal_completed_prefix_blocks();
        off += take;
    }
    partial_chunk_guard.dismiss();
    return logits;
}

std::vector<float> cpu_model::impl::forward_unwrapped(const uint32_t * tokens, uint32_t count) {
    current_tokens_.assign(tokens, tokens + count);
    if (ik2_real_) return forward_ik2_real(tokens, count);
    if (nc_real_) return forward_nc_real(tokens, count);
    if (glm53_real_) return forward_glm53_real(tokens, count);
    if (ds4_real_) return forward_ds4_real(tokens, count);
    if (hy4_real_) return forward_hy4_real(tokens, count);
    T = count;
    for (uint32_t t = 0; t < T; ++t) {
        if (tokens[t] >= V) throw std::runtime_error("CPU reference: token id out of range");
    }
    init_step_buffers();
    const float * emb = dec(tok_embd).data();
    for (uint32_t t = 0; t < T; ++t) {
        const float * row = emb + static_cast<size_t>(tokens[t]) * E;
        std::memcpy(res_.data() + static_cast<size_t>(t) * E, row, static_cast<size_t>(E) * sizeof(float));
        if (!streams_.empty() && HC > 1) {
            for (uint32_t s = 0; s < HC; ++s)
                std::memcpy(streams_.data() + (static_cast<size_t>(t) * HC + s) * E, row,
                            static_cast<size_t>(E) * sizeof(float));
        }
    }
    maya_step step{};
    step.struct_size = sizeof step;
    step.first = 0;
    step.end = n_layer;
    step.rows = T;
    step.context = this;
    generic_step_mutated_ = false;
    auto gen_guard = maya::exec::make_scope_exit([&]() noexcept {
        if (generic_step_mutated_) {
            retire_verify_window();
            active_slot_poisoned_ = true;
        }
        generic_step_mutated_ = false;
    });
    const int rc = module->forward(instance, &step, &ops);
    if (rc != 0) {
        if (is_cancelled() || (fail_fn && std::strcmp(fail_fn, "cancelled") == 0)) throw_prepared_cancel();
        throw std::runtime_error(std::string("CPU reference: module forward failed in ") + fail_fn + " layer " + std::to_string(fail_layer));
    }
    std::vector<float> h(static_cast<size_t>(E));
    std::memcpy(h.data(), res_.data() + static_cast<size_t>(T - 1) * E, static_cast<size_t>(E) * sizeof(float));
    const float * nw = nullptr;
    if (out_norm) {
        if (out_norm->nelements() < static_cast<int64_t>(E))
            throw std::runtime_error("CPU reference: output norm shape mismatch");
        nw = dec(out_norm).data();
    }
    std::vector<float> hn(static_cast<size_t>(E));
    rms_row(h.data(), hn.data(), E, nw, 1e-6);
    std::vector<float> logits(static_cast<size_t>(V));
    mvec(out_w, hn.data(), logits.data());
    for (float l : logits) {
        if (!std::isfinite(l)) throw std::runtime_error("CPU reference: non-finite logits");
    }
    position += T;
    ++steps;
    generic_step_mutated_ = false;
    gen_guard.dismiss();
    return logits;
}

std::vector<float> cpu_model::impl::forward_embd(const float * embd, uint32_t count) {
    require_not_poisoned("forward_embd");
    if (!embd || count == 0) throw std::runtime_error("CPU reference: empty embedding input");
    if (count > 65536) throw std::runtime_error("CPU reference: input too long");
    if (position > static_cast<uint32_t>(std::numeric_limits<int32_t>::max()) - count)
        throw std::runtime_error("CPU reference: sequence position overflow");
    if (kv_ring_on && kv_ring_dirty_) {
        throw std::runtime_error("cpu_model: KV ring state requires reset() after previous failure");
    }
    if (kv_ring_on && !supports_kv_ring()) {
        (void) prepare_cancel_exc();
        validate_kv_ring_plan(count);
        const uint64_t steer_dig = current_steering_digest();
        if (history_hashes_.empty()) history_hashes_.push_back(maya::exec::kPrefixHistoryInit);
        history_hashes_.reserve(history_hashes_.size() + count);
        const uint64_t start_steps = steps;
        std::vector<float> logits;
        try {
            check_cancel();
            for (uint32_t i = 0; i < count; ++i) {
                check_cancel();
                const float * row = embd + static_cast<size_t>(i) * E;
                current_tokens_.assign(1u, 0u);
                if (ik2_real_) logits = forward_ik2_real(nullptr, 1u, row);
                else if (nc_real_) logits = forward_nc_real(nullptr, 1u, row);
                else if (glm53_real_) logits = forward_glm53_real(nullptr, 1u, row);
                else if (ds4_real_) logits = forward_ds4_real(nullptr, 1u, row);
                else if (hy4_real_) logits = forward_hy4_real(nullptr, 1u, row);
                else {
                    T = 1u;
                    init_step_buffers();
                    std::memcpy(res_.data(), row, static_cast<size_t>(E) * sizeof(float));
                    if (!streams_.empty() && HC > 1) {
                        for (uint32_t s = 0; s < HC; ++s)
                            std::memcpy(streams_.data() + static_cast<size_t>(s) * E, row,
                                        static_cast<size_t>(E) * sizeof(float));
                    }
                    maya_step step{};
                    step.struct_size = sizeof step;
                    step.first = 0;
                    step.end = n_layer;
                    step.rows = 1u;
                    step.context = this;
                    const int rc = module->forward(instance, &step, &ops);
                    if (rc != 0)
                        throw std::runtime_error(std::string("CPU reference: module forward_embd failed in ") +
                                                 fail_fn + " layer " + std::to_string(fail_layer));
                    std::vector<float> h(static_cast<size_t>(E));
                    std::memcpy(h.data(), res_.data(), static_cast<size_t>(E) * sizeof(float));
                    const float * nw = nullptr;
                    if (out_norm) {
                        if (out_norm->nelements() < static_cast<int64_t>(E))
                            throw std::runtime_error("CPU reference: output norm shape mismatch");
                        nw = dec(out_norm).data();
                    }
                    std::vector<float> hn(static_cast<size_t>(E));
                    rms_row(h.data(), hn.data(), E, nw, 1e-6);
                    logits.assign(static_cast<size_t>(V), 0.0f);
                    mvec(out_w, hn.data(), logits.data());
                    for (float l : logits) {
                        if (!std::isfinite(l)) throw std::runtime_error("CPU reference: non-finite logits");
                    }
                    position += 1u;
                    ++steps;
                }
                history_hashes_.push_back(
                    maya::exec::compute_prefix_embd_step(history_hashes_.back(), row, E, steer_dig));
            }
        } catch (...) {
            kv_ring_dirty_ = true;
            throw;
        }
        steps = start_steps + 1u;
        return logits;
    }
    (void) prepare_cancel_exc();
    check_cancel();
    // Finding 02, 10 & 54: Reserve publication storage upfront, retire any open verification
    // window, truncate physical prefix claims, check steering identity, and mark private.
    if (history_hashes_.empty()) history_hashes_.push_back(maya::exec::kPrefixHistoryInit);
    if (history_hashes_.size() != static_cast<size_t>(position) + 1u) {
        throw std::runtime_error("cpu_model: prefix history length mismatch before forward_embd");
    }
    history_hashes_.reserve(history_hashes_.size() + count);
    retire_verify_window();
    maya::exec::truncate_resident_prefix_chain_for_write(active_kv_chain_hashes_, position, prefix_align());
    maya::exec::track_seal_identity_before_write(position, prefix_model_key(),
                                                 active_prefix_seal_key_, active_prefix_mixed_private_);
    active_prefix_mixed_private_ = true;

    current_tokens_.assign(count, 0u);
    if (ik2_real_ || nc_real_ || glm53_real_ || ds4_real_ || hy4_real_) {
        std::vector<float> logits;
        if (ik2_real_) logits = forward_ik2_real(nullptr, count, embd);
        else if (nc_real_) logits = forward_nc_real(nullptr, count, embd);
        else if (glm53_real_) logits = forward_glm53_real(nullptr, count, embd);
        else if (ds4_real_) logits = forward_ds4_real(nullptr, count, embd);
        else logits = forward_hy4_real(nullptr, count, embd);
        const uint64_t steer_dig = current_steering_digest();
        for (uint32_t t = 0; t < count; ++t) {
            history_hashes_.push_back(
                maya::exec::compute_prefix_embd_step(history_hashes_.back(), embd + static_cast<size_t>(t) * E, E, steer_dig));
        }
        return logits;
    }
    T = count;
    init_step_buffers();
    for (uint32_t t = 0; t < T; ++t) {
        const float * row = embd + static_cast<size_t>(t) * E;
        std::memcpy(res_.data() + static_cast<size_t>(t) * E, row, static_cast<size_t>(E) * sizeof(float));
        if (!streams_.empty() && HC > 1) {
            for (uint32_t s = 0; s < HC; ++s)
                std::memcpy(streams_.data() + (static_cast<size_t>(t) * HC + s) * E, row,
                            static_cast<size_t>(E) * sizeof(float));
        }
    }
    maya_step step{};
    step.struct_size = sizeof step;
    step.first = 0;
    step.end = n_layer;
    step.rows = T;
    step.context = this;
    generic_step_mutated_ = false;
    auto gen_guard = maya::exec::make_scope_exit([&]() noexcept {
        if (generic_step_mutated_) {
            retire_verify_window();
            active_slot_poisoned_ = true;
        }
        generic_step_mutated_ = false;
    });
    const int rc = module->forward(instance, &step, &ops);
    if (rc != 0) {
        if (is_cancelled() || (fail_fn && std::strcmp(fail_fn, "cancelled") == 0)) throw_prepared_cancel();
        throw std::runtime_error(std::string("CPU reference: module forward_embd failed in ") + fail_fn + " layer " +
                                 std::to_string(fail_layer));
    }
    std::vector<float> h(static_cast<size_t>(E));
    std::memcpy(h.data(), res_.data() + static_cast<size_t>(T - 1) * E, static_cast<size_t>(E) * sizeof(float));
    const float * nw = nullptr;
    if (out_norm) {
        if (out_norm->nelements() < static_cast<int64_t>(E))
            throw std::runtime_error("CPU reference: output norm shape mismatch");
        nw = dec(out_norm).data();
    }
    std::vector<float> hn(static_cast<size_t>(E));
    rms_row(h.data(), hn.data(), E, nw, 1e-6);
    std::vector<float> logits(static_cast<size_t>(V));
    mvec(out_w, hn.data(), logits.data());
    for (float l : logits) {
        if (!std::isfinite(l)) throw std::runtime_error("CPU reference: non-finite logits");
    }
    const uint64_t steer_dig = current_steering_digest();
    position += T;
    ++steps;
    for (uint32_t t = 0; t < T; ++t) {
        history_hashes_.push_back(
            maya::exec::compute_prefix_embd_step(history_hashes_.back(), embd + static_cast<size_t>(t) * E, E, steer_dig));
    }
    generic_step_mutated_ = false;
    gen_guard.dismiss();
    return logits;
}

}  // namespace maya::e2e

namespace maya::e2e {

cpu_model::cpu_model(const maya::loader::Module & module, maya_arch * instance,
                     const maya::loader::gguf_source & source, const maya::loader::role_binder & binder,
                     uint32_t n_layer, const maya::loader::geometry_values & geom)
    : impl_(new impl(module, instance, source, binder, n_layer, geom)) {}

cpu_model::~cpu_model() = default;

void cpu_model::reset() { impl_->reset(); }
void cpu_model::set_max_layers(uint32_t max_layers) { impl_->max_layers_ = max_layers; }
void cpu_model::set_kv_format(maya_kv_format format) {
    impl_->flush_batch_lanes();
    impl_->nc_kv_fmt_ = format;
    for (auto & lane : impl_->batch_lanes_) {
        if (lane) lane->nc_kv_fmt_ = format;
    }
}

maya_kv_format cpu_model::kv_format() const {
    return impl_->nc_kv_fmt_;
}
void cpu_model::attach_side_table(maya::side::Reader * reader) { impl_->side_reader = reader; }
uint32_t kv_ring_aligned_row_width(uint32_t n_kv_head, uint32_t head_dim, maya_kv_format format) {
    return align_kv_values_cpu(checked_kv_row_values_cpu(n_kv_head, head_dim), format);
}

void cpu_model::enable_kv_ring(uint64_t ring_cells, bool spill_enabled, uint64_t spill_limit_bytes,
                               maya_kv_format format) {
    impl_->enable_kv_ring(ring_cells, spill_enabled, spill_limit_bytes, format);
}
std::vector<float> cpu_model::forward(const uint32_t * tokens, uint32_t count, bool allow_prefix_attach,
                                      bool allow_prefix_seal) {
    impl_->flush_batch_lanes();
    return impl_->forward(tokens, count, allow_prefix_attach, allow_prefix_seal);
}
std::vector<float> cpu_model::forward_embd(const float * embd, uint32_t count) {
    impl_->flush_batch_lanes();
    return impl_->forward_embd(embd, count);
}
void cpu_model::select_slot(uint32_t slot) { impl_->select_slot(slot); }
void cpu_model::free_slot(uint32_t slot) { impl_->free_slot(slot); }
void cpu_model::copy_slot(uint32_t src_slot, uint32_t dst_slot) {
    // Finding 24 ordering: Validate slot IDs inside impl_->copy_slot BEFORE flushing lanes.
    impl_->copy_slot(src_slot, dst_slot);
}
uint32_t cpu_model::active_slot() const { return impl_->active_slot_; }
uint32_t cpu_model::active_slot_count() const { return impl_->active_slot_count(); }
void cpu_model::set_slot_reload_hook(std::function<void(uint32_t target_slot, bool recovery_mode)> hook) {
    impl_->slot_reload_hook_ = std::move(hook);
}
uint64_t cpu_model::batch_lane_flush_count() const {
    return impl_->batch_lane_flush_count_;
}
maya::exec::BatchDecodeResult cpu_model::decode_batch(const std::vector<maya::exec::BatchDecodeItem> &items) {
    return impl_->decode_batch(items);
}
maya::exec::BatchMtpVerifyResult cpu_model::verify_batch_mtp(const std::vector<maya::exec::BatchMtpVerifyItem> &items,
                                                             bool auto_rewind) {
    return impl_->verify_batch_mtp(items, auto_rewind);
}
void cpu_model::forward_all(const uint32_t *tokens, uint32_t count, bool verify_window,
                            std::vector<float> *logits_out, std::vector<int32_t> *argmax_out) {
    impl_->forward_all(tokens, count, verify_window, logits_out, argmax_out);
}
void cpu_model::window_keep(uint32_t keep_pos) { impl_->window_keep(keep_pos); }
int32_t cpu_model::verify_window_max() const { return 8; }
maya::exec::StepGraphStats cpu_model::batch_graph_stats() const { return impl_->batch_key_cache_.stats(); }
uint64_t cpu_model::batch_graph_generation() const { return impl_->batch_graph_generation_; }
void cpu_model::set_par_lookup_gate(const q4::par_lookup_gate_config &cfg) { impl_->par_lookup_gate_.set_config(cfg); }
bool cpu_model::par_lookup_allowed(uint32_t parallel_n, uint32_t active_slots) {
    return impl_->par_lookup_gate_.allow(parallel_n, active_slots);
}
q4::par_lookup_gate_stats cpu_model::par_lookup_stats() const { return impl_->par_lookup_gate_.stats(); }
void cpu_model::load_nc_lookup_json(const std::string &json_or_path, int32_t min_match) {
    impl_->nc_lookup_json_ = q4::nc_json_lookup_table::load_from_spec(json_or_path, min_match);
}
size_t cpu_model::nc_lookup_json_entries() const {
    return impl_->nc_lookup_json_ ? impl_->nc_lookup_json_->entry_count() : 0u;
}
int32_t cpu_model::match_nc_lookup_json(const int32_t *hist, size_t n_hist, int32_t n_max,
                                        std::vector<int32_t> &out_tokens, std::vector<float> *out_cum) const {
    if (!impl_->nc_lookup_json_) {
        out_tokens.clear();
        if (out_cum) out_cum->clear();
        return 0;
    }
    return impl_->nc_lookup_json_->match(hist, n_hist, n_max, out_tokens, out_cum);
}
void cpu_model::set_prefix_sharing(bool enable, uint32_t block_tokens) {
    impl_->set_prefix_sharing(enable, block_tokens);
}
bool cpu_model::prefix_sharing() const { return impl_->prefix_sharing_; }
uint32_t cpu_model::prefix_block_tokens() const {
    return impl_->prefix_pool_ ? impl_->prefix_pool_->block_tokens() : impl_->prefix_pool_cfg_.block_tokens;
}
void cpu_model::set_prefix_pool_config(const maya::kv::PrefixBlockPoolConfig &cfg) {
    impl_->set_prefix_pool_config(cfg);
}
uint32_t cpu_model::attach_shared_prefix(const uint32_t *tokens, uint32_t count) {
    impl_->flush_batch_lanes();
    return impl_->attach_shared_prefix(tokens, count);
}
uint32_t cpu_model::shared_prefix_tokens() const {
    // Finding 31: Read from authoritative worker lane if active_slot_ is currently hosted there.
    const impl *al = impl_->authoritative_lane_for_slot(impl_->active_slot_);
    return al ? al->active_shared_prefix_tokens_ : impl_->active_shared_prefix_tokens_;
}
maya::kv::PrefixPoolStats cpu_model::prefix_pool_stats() const {
    return impl_->prefix_pool_ ? impl_->prefix_pool_->stats() : maya::kv::PrefixPoolStats{};
}
uint64_t cpu_model::prefix_tokens_reused() const { return impl_->prefix_tokens_reused_total_; }
uint64_t cpu_model::forwarded_tokens() const {
    uint64_t total = impl_->forwarded_tokens_total_;
    for (const auto &lane : impl_->batch_lanes_) {
        if (lane) total += lane->forwarded_tokens_total_;
    }
    return total;
}
uint64_t cpu_model::kv_resident_bytes() const {
    const_cast<impl *>(impl_.get())->flush_batch_lanes();
    return impl_->kv_resident_bytes();
}
void cpu_model::set_steer(const q4::steer_table & table) { impl_->steer_ = table; }
void cpu_model::set_cancel_flag(const std::atomic<bool> * cancel) { impl_->cancel_flag_ = cancel; }
void cpu_model::set_ablate_active(bool active) { impl_->ablate_active_ = active; }
bool cpu_model::ablate_active() const { return impl_->ablate_active_; }
void cpu_model::save_state(std::vector<uint8_t> & out) const {
    const_cast<impl *>(impl_.get())->flush_batch_lanes();
    impl_->save_state(out);
}
void cpu_model::load_state(const uint8_t * data, size_t n) {
    impl_->flush_batch_lanes();
    impl_->load_state(data, n);
}
void cpu_model::save_fixed_state(std::vector<uint8_t> & out) const {
    const_cast<impl *>(impl_.get())->flush_batch_lanes();
    impl_->save_fixed_state(out);
}
void cpu_model::restore_fixed_state(const uint8_t * data, size_t n) {
    impl_->flush_batch_lanes();
    impl_->restore_fixed_state(data, n);
}
uint64_t cpu_model::state_per_seq_bytes() const {
    const impl *al = impl_->authoritative_lane_for_slot(impl_->active_slot_);
    return (al ? al : impl_.get())->state_per_seq_bytes();
}
uint64_t cpu_model::kv_per_input_bytes() const { return impl_->kv_per_input_bytes(); }
uint32_t cpu_model::n_vocab() const { return impl_->V; }
uint64_t cpu_model::trunk_expert_count() const {
    if (impl_->nc_real_) {
        uint64_t moe_layers = 0u;
        for (uint32_t il = 0u; il < impl_->n_layer; ++il) {
            if (impl_->nc_cfg_.is_paired_moe_slot(il)) continue;
            if (impl_->nc_cfg_.has_paired_moe(il) || impl_->nc_cfg_.kind(il) == 'E') ++moe_layers;
        }
        return moe_layers * static_cast<uint64_t>(impl_->nc_cfg_.n_expert);
    }
    if (impl_->glm53_real_) {
        uint64_t moe_layers = 0u;
        for (uint32_t il = 0u; il < impl_->glm53_cfg_.trunk_layers; ++il) {
            if (!impl_->glm53_cfg_.layer_is_dense(il)) ++moe_layers;
        }
        return moe_layers * static_cast<uint64_t>(impl_->glm53_cfg_.n_expert);
    }
    if (impl_->hy4_real_) {
        uint64_t moe_layers = 0u;
        for (uint32_t il = 0u; il < impl_->hy4_cfg_.n_trunk; ++il) {
            const bool is_d = (il < impl_->hy4_cfg_.is_dense.size()) ? (impl_->hy4_cfg_.is_dense[il] != 0u)
                                                                     : (il < impl_->hy4_cfg_.n_dense_lead);
            if (!is_d) ++moe_layers;
        }
        return moe_layers * static_cast<uint64_t>(impl_->hy4_cfg_.NE);
    }
    if (impl_->ds4_real_) {
        uint64_t moe_layers = 0u;
        for (uint32_t il = 0u; il < impl_->n_layer; ++il) {
            if (impl_->role(il, ds4_ffn_down_exps) != nullptr) ++moe_layers;
        }
        return moe_layers * static_cast<uint64_t>(impl_->ds4_cfg_.n_expert);
    }
    if (impl_->ik2_real_) {
        return static_cast<uint64_t>(impl_->ik2_cfg_.n_physical_layer) *
               static_cast<uint64_t>(impl_->ik2_cfg_.n_expert);
    }
    return static_cast<uint64_t>(impl_->n_layer) * static_cast<uint64_t>(impl_->NE);
}
uint32_t cpu_model::position() const {
    const_cast<impl *>(impl_.get())->flush_batch_lanes();
    return impl_->position;
}
uint64_t cpu_model::steps() const {
    const_cast<impl *>(impl_.get())->flush_batch_lanes();
    return impl_->steps;
}
bool cpu_model::slot_poisoned() const noexcept {
    const impl *al = impl_->authoritative_lane_for_slot(impl_->active_slot_);
    return (al ? al : impl_.get())->active_slot_poisoned_;
}
kv_ring_stats cpu_model::kv_stats() const {
    const_cast<impl *>(impl_.get())->flush_batch_lanes();
    kv_ring_stats out{};
    auto accum = [&](const std::vector<impl::layer_state> & ls) {
        for (const auto & st : ls) {
            if (!st.kv_store) continue;
            out.evictions += st.kv_store->evictions();
            out.spill_writes += st.kv_store->spill_writes();
            out.spill_reloads += st.kv_store->spill_reloads();
            out.spill_dropped += st.kv_store->spill_dropped();
            out.resident_count += st.kv_store->resident_count();
            out.spill_bytes += st.kv_store->spill_bytes();
        }
    };
    accum(impl_->layers);
    for (size_t s = 0; s < impl_->slots_.size(); ++s) {
        if (static_cast<uint32_t>(s) == impl_->active_slot_ || !impl_->slots_[s].initialized) continue;
        accum(impl_->slots_[s].layers);
    }
    return out;
}
std::vector<float> cpu_model::last_tap(uint32_t layer) const {
    // Finding 31: Read from authoritative worker lane if active_slot_ is currently hosted there.
    const impl *al = impl_->authoritative_lane_for_slot(impl_->active_slot_);
    const impl *auth = al ? al : impl_.get();
    if (layer >= auth->layers.size()) return {};
    return auth->layers[layer].last_tap;
}
void cpu_model::set_thread_step_phase_observer(step_phase_observer_fn fn, void *ctx) noexcept {
    g_cpu_step_phase_fn  = fn;
    g_cpu_step_phase_ctx = ctx;
}

}  // namespace maya::e2e
