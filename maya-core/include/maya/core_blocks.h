// SPDX-License-Identifier: MIT
// Spec: docs/maya-core/spec/backend-table.md
#pragma once

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// Structural block descriptors shared by the ops table, the backend ABI
// extensions and the CPU reference implementations. All pointers are borrowed
// for the duration of one call. Rows are processed independently and in a
// fixed order, so a row's result does not depend on neighbouring rows.
#define MAYA_CORE_BLOCKS_ABI_MAJOR 1u
#define MAYA_CORE_BLOCKS_ABI_MINOR 0u

typedef enum maya_norm_kind {
    MAYA_NORM_RMS = 1,        // x * rsqrt(mean(x^2) + eps) * weight + bias
    MAYA_NORM_GEMMA_RMS = 2,  // x * rsqrt(mean(x^2) + eps) * (1 + weight)
    MAYA_NORM_LAYER = 3       // centred LayerNorm with weight and bias
} maya_norm_kind;

typedef enum maya_rope_kind {
    MAYA_ROPE_NONE = 0,
    MAYA_ROPE_FULL = 1,     // full row rotated, positions[0]
    MAYA_ROPE_PARTIAL = 2,  // first partial_rotary_dim values rotated, positions[0]
    MAYA_ROPE_YARN = 3,     // partial RoPE with YaRN frequency interpolation
    MAYA_ROPE_MROPE = 4     // multi-section rotary using (t, y, x, z)
} maya_rope_kind;

typedef enum maya_epi_kind {
    MAYA_EPI_NONE = 0,
    MAYA_EPI_SILU = 1,
    MAYA_EPI_SILU_CLAMP = 2,    // clamp(silu(a), clamp_lo, clamp_hi)
    MAYA_EPI_SWIGLU = 3,        // silu(a) * b
    MAYA_EPI_SWIGLU_CLAMP = 4,  // clamp(silu(a), clamp_lo, clamp_hi) * b
    MAYA_EPI_SWIGLU_OAI = 5,    // clamp(a, -hi, hi) * sigmoid(alpha * clamp(a)) * (b + beta)
    MAYA_EPI_GELU = 6,          // tanh-approximation GELU
    MAYA_EPI_SCALE = 7          // scale * a
} maya_epi_kind;

typedef enum maya_kv_format {
    MAYA_KV_F32 = 1,
    MAYA_KV_F16 = 2,
    MAYA_KV_Q8 = 3,
    MAYA_KV_FP8 = 4,           // E4M3 with a UE8M0 exponent per 32 values
    MAYA_KV_FP4 = 5,           // E2M1 with an E4M3 scale per 16 values
    MAYA_KV_MLA_FP8 = 6,       // compressed latent vector, same layout as FP8
    MAYA_KV_MLA_FP4 = 7,       // compressed latent vector, same layout as FP4
    MAYA_KV_FP4_HADAMARD = 8   // rotated by a signed Walsh-Hadamard transform, then FP4
} maya_kv_format;

typedef enum maya_hc_kind {
    MAYA_HC_STREAM_COMBINE = 1,  // add write into the target stream and mix the streams
    MAYA_HC_STREAM_MIX = 2       // rotate the streams by a per-row stream matrix
} maya_hc_kind;

typedef struct maya_norm_rope_desc {
    uint32_t struct_size;
    uint32_t layer;
    uint32_t rows;
    uint32_t cols;
    uint32_t norm_kind;
    uint32_t rope_kind;
    uint32_t epilogue;
    uint32_t hc_streams;        // 0 or 1: plain; 4: four-stream hyper-connection variant
    uint32_t partial_rotary_dim;
    uint32_t sections[4];       // M-RoPE dimension sections, sum <= rotated dims
    float    eps;
    float    rope_theta;
    float    rope_freq_scale;
    float    yarn_attn_factor;
    float    yarn_ext_factor;
    float    yarn_beta_fast;
    float    yarn_beta_slow;
    uint32_t yarn_ctx_orig;
    float    scale;             // epilogue scale when epilogue == MAYA_EPI_SCALE
    float    clamp_lo;
    float    clamp_hi;
    const float * x;            // rows * cols
    float *       out;          // rows * cols
    const float * weight;       // cols, optional
    const float * bias;         // cols, optional
    const int32_t * positions;  // rows * 4 (t, y, x, z), optional
} maya_norm_rope_desc;

typedef struct maya_epilogue_desc {
    uint32_t struct_size;
    uint32_t layer;
    uint32_t rows;
    uint32_t cols;
    uint32_t variant;
    float    alpha;
    float    beta;
    float    clamp_lo;
    float    clamp_hi;
    float    scale;
    const float * a;    // rows * cols
    const float * b;    // rows * cols, used by SwiGLU variants
    float *       out;  // rows * cols
} maya_epilogue_desc;

typedef struct maya_kda_desc {
    uint32_t struct_size;
    uint32_t layer;
    uint32_t tokens;
    uint32_t n_embd;
    uint32_t n_head;
    uint32_t head_dim;
    uint32_t conv_kernel;    // 1 or larger; > 1 enables the causal depthwise conv
    uint32_t causal;
    float    l2_clip;        // 0 disables the L2 norm clip on q and k
    float    eps;
    const float * q;         // tokens * n_embd
    const float * k;         // tokens * n_embd
    const float * v;         // tokens * n_embd
    const float * decay;     // tokens * n_head, log decay g (decay = exp(g))
    const float * beta;      // tokens * n_head, gate in [0, 1]
    const float * conv_weight; // conv_kernel * 3 * n_embd, optional when conv_kernel == 1
    float *       out;       // tokens * n_embd
    float *       state;     // n_head * head_dim * head_dim + (conv_kernel - 1) * 3 * n_embd
    uint32_t      state_reset;
} maya_kda_desc;

typedef struct maya_mla_desc {
    uint32_t struct_size;
    uint32_t layer;
    uint32_t tokens;
    uint32_t n_head;
    uint32_t qk_nope_dim;
    uint32_t qk_rope_dim;
    uint32_t v_head_dim;
    uint32_t kv_lora_rank;
    uint32_t causal;
    uint32_t l2_clip;  // 0 disables; non-zero enables the L2 clip on q
    float    l2_clip_value;
    float    scale;    // <= 0 uses 1 / sqrt(qk_nope_dim + qk_rope_dim)
    const float * q_nope;  // tokens * n_head * qk_nope_dim
    const float * q_rope;  // tokens * n_head * qk_rope_dim
    const float * kv_latent; // tokens * kv_lora_rank
    const float * k_rope;  // tokens * qk_rope_dim
    const float * w_uk;    // n_head * qk_nope_dim * kv_lora_rank, optional
    const float * w_uv;    // n_head * v_head_dim * kv_lora_rank, optional
    float *       out;     // tokens * n_head * v_head_dim
} maya_mla_desc;

typedef struct maya_msa_desc {
    uint32_t struct_size;
    uint32_t layer;
    uint32_t tokens;
    uint32_t n_head;
    uint32_t head_dim;
    uint32_t block_size;
    uint32_t top_k;
    uint32_t causal;
    uint32_t indexer_dim;
    uint32_t write_selected; // non-zero fills selected with tokens * top_k block ids
    float    scale;
    const float * q;        // tokens * n_head * head_dim
    const float * k;        // tokens * n_head * head_dim
    const float * v;        // tokens * n_head * head_dim
    const float * q_idx;    // tokens * indexer_dim
    const float * k_idx;    // tokens * indexer_dim
    float *       out;      // tokens * n_head * head_dim
    int32_t *     selected; // optional, tokens * top_k
} maya_msa_desc;

typedef struct maya_swa_desc {
    uint32_t struct_size;
    uint32_t layer;
    uint32_t tokens;
    uint32_t n_head;
    uint32_t n_kv_head;
    uint32_t head_dim;
    uint32_t window;      // causal: keys in [t - window + 1, t]
    uint32_t causal;
    uint32_t n_sinks;
    float    scale;       // <= 0 uses 1 / sqrt(head_dim)
    float    l2_clip;     // 0 disables
    const float * q;      // tokens * n_head * head_dim
    const float * k;      // tokens * n_kv_head * head_dim
    const float * v;      // tokens * n_kv_head * head_dim
    const float * sinks;  // n_head * n_sinks, optional
    const float * rel_bias; // n_head * (2 * window + 1), optional; index = j - t + window
    float *       out;    // tokens * n_head * head_dim
} maya_swa_desc;

typedef struct maya_hc_stream_desc {
    uint32_t struct_size;
    uint32_t layer;
    uint32_t rows;
    uint32_t n_embd;
    uint32_t streams;     // 1 to 4
    uint32_t kind;
    uint32_t target_stream; // COMBINE: stream receiving the write
    const float * res;      // rows * streams * n_embd
    const float * write;    // rows * n_embd, optional for MIX
    const float * mix_weights; // rows * streams * streams: [row][out][in], optional
    float *       out;      // rows * streams * n_embd
    float *       mixed;    // rows * n_embd, optional; row-major stream average or matrix result
} maya_hc_stream_desc;

typedef struct maya_kv_step_desc {
    uint32_t struct_size;
    uint32_t layer;
    uint32_t op;       // 0 encode, 1 decode, 2 hadamard rotate
    uint32_t format;   // maya_kv_format
    uint32_t values;   // values in one vector
    uint32_t seed;     // Hadamard sign seed
    uint32_t inverse;  // rotate direction
    const float *   src;        // values
    float *         dst;        // values
    uint8_t *       bytes;      // encoded output
    size_t          bytes_cap;
    const uint8_t * encoded;    // encoded input
    size_t          encoded_len;
} maya_kv_step_desc;

// CPU reference entry points. Return 0 on success and -1 for an invalid
// descriptor, shape or enum value.
int maya_core_ref_norm_rope(const maya_norm_rope_desc * d);
int maya_core_ref_epilogue(const maya_epilogue_desc * d);
int maya_core_ref_kda(const maya_kda_desc * d);
int maya_core_ref_mla(const maya_mla_desc * d);
int maya_core_ref_msa(const maya_msa_desc * d);
int maya_core_ref_swa(const maya_swa_desc * d);
int maya_core_ref_hc_stream(const maya_hc_stream_desc * d);
int maya_core_ref_kv_step(const maya_kv_step_desc * d);

// KV codec references (implemented in src/mem/kv_cache.cpp).
size_t maya_kv_row_bytes(maya_kv_format format, uint32_t values);
int maya_kv_encode_ref(maya_kv_format format, uint32_t values, const float * src, uint8_t * dst, uint32_t seed);
int maya_kv_decode_ref(maya_kv_format format, uint32_t values, const uint8_t * src, float * dst, uint32_t seed);
int maya_kv_hadamard_ref(uint32_t values, const float * src, uint32_t seed, int inverse, float * dst);

struct maya_ops_v1;
const struct maya_ops_v1 * maya_core_cpu_ops(void);

#ifdef __cplusplus
}
#endif
