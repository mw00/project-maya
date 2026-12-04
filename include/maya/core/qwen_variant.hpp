// include/maya/core/qwen_variant.hpp - the qwen4exp geometry this binary is compiled for.
//
// The qwen4exp engine is specialised to ONE model: every number here is a kernel contract (loop bounds,
// buffer sizes, blob offsets), not a tuning knob.  The default is Qwen3.8-Flash-Next ("CYBER-FROST-3.8-PS":
// 48 layers, hidden 2560, 512 experts / 10 used, 24 heads, 320-wide hyper-connections).  Building with
// MAYA_QWEN_VARIANT_35B compiles the same sources for Qwen4-35B-A3B (40 layers, hidden 2048, 256 experts /
// 8 used, 16 heads, 256-wide hyper-connections, a 128-wide PLE table) - the model's own GGUF metadata.
//
// The variant is selected at configure time (CMake option MAYA_QWEN_VARIANT_35B); it produces a separate
// build directory/engine, so the canonical binary is byte-for-byte the same path it always was.
#pragma once

#include <cstddef>
#include <cstdint>

namespace maya::qwen_geom {

#if defined(MAYA_QWEN_VARIANT_35B)

// ---- Qwen4-35B-A3B (qwen4exp, 35B total / 3B active) ----
// tensor facts, from the GGUF metadata and the tensor directory (2026-12-04):
//   qwen4exp.block_count 40, embedding_length 2048, expert_count 256, expert_used_count 8,
//   attention.head_count 16, head_count_kv 2, key/value_length 256, full_attention_interval 4,
//   ssm.conv_kernel 4, ssm.group_count 16, ssm.inner_size 4096, ssm.state_size 128,
//   hyper_connection.count 4, low_rank 256, ple.ngram_size 3, ple.heads_per_ngram 8,
//   embedding_length_per_layer_input 128.
inline constexpr int64_t n_embd = 2048;
inline constexpr int64_t n_layers = 40;
inline constexpr int64_t qsa_interval = 4;

inline constexpr int64_t ssm_state_size = 128;
inline constexpr int64_t ssm_k_heads = 16;        // ssm.group_count
inline constexpr int64_t ssm_v_heads = 32;        // ssm.inner_size / ssm.state_size
inline constexpr int64_t ssm_d_conv = 4;
inline constexpr int64_t ssm_conv_channels = 8192;   // 2*128*16 + 128*32
inline constexpr int64_t ssm_value_dim = 4096;       // 128 * 32

inline constexpr int64_t n_head = 16;
inline constexpr int64_t n_head_kv = 2;
inline constexpr int qsa_gqa = (int) (n_head / n_head_kv);   // query heads per KV head (8)
inline constexpr int64_t head_dim = 256;
inline constexpr int64_t idx_q_heads = 4;
inline constexpr int64_t idx_key_dim = 128;

inline constexpr int64_t hc = 4;
inline constexpr int64_t hc_lr = 256;

inline constexpr int64_t n_expert = 256;
inline constexpr int64_t n_expert_used = 8;
inline constexpr int64_t n_ff = 512;

// ---- the PLE / n-gram table ----
inline constexpr int64_t ple_n_embd = 2048;
inline constexpr int64_t ple_head_dim = 128;
inline constexpr uint64_t ple_table_rows = 160003584ull;   // sum of the 16 heads' vocabs
inline constexpr int ple_row_bytes = (ple_head_dim / 32) * 18;   // IQ4_NL: 4 blocks x 18 B = 72

// ---- the routed-expert kernel geometry ----
inline constexpr int expert_h = 2048;
inline constexpr int expert_ff = 512;

// ---- the architecture guard ----
inline constexpr uint32_t guard_block_count = 40;
inline constexpr uint32_t guard_hidden = 2048;
inline constexpr uint32_t guard_head_count = 16;
inline constexpr uint32_t guard_head_count_kv = 2;

#else  // ---- Qwen3.8-Flash-Next (canonical) ----

inline constexpr int64_t n_embd = 2560;
inline constexpr int64_t n_layers = 48;
inline constexpr int64_t qsa_interval = 4;

inline constexpr int64_t ssm_state_size = 128;
inline constexpr int64_t ssm_k_heads = 16;
inline constexpr int64_t ssm_v_heads = 48;
inline constexpr int64_t ssm_d_conv = 4;
inline constexpr int64_t ssm_conv_channels = 10240;   // 2*128*16 + 128*48
inline constexpr int64_t ssm_value_dim = 6144;        // 128 * 48

inline constexpr int64_t n_head = 24;
inline constexpr int64_t n_head_kv = 2;
inline constexpr int qsa_gqa = (int) (n_head / n_head_kv);   // query heads per KV head (12)
inline constexpr int64_t head_dim = 256;
inline constexpr int64_t idx_q_heads = 4;
inline constexpr int64_t idx_key_dim = 128;

inline constexpr int64_t hc = 4;
inline constexpr int64_t hc_lr = 320;

inline constexpr int64_t n_expert = 512;
inline constexpr int64_t n_expert_used = 10;
inline constexpr int64_t n_ff = 640;

inline constexpr int64_t ple_n_embd = 2560;
inline constexpr int64_t ple_head_dim = 160;
inline constexpr uint64_t ple_table_rows = 320001536ull;
inline constexpr int ple_row_bytes = (ple_head_dim / 32) * 18;   // 90

inline constexpr int expert_h = 2560;
inline constexpr int expert_ff = 640;

inline constexpr uint32_t guard_block_count = 48;
inline constexpr uint32_t guard_hidden = 2560;
inline constexpr uint32_t guard_head_count = 24;
inline constexpr uint32_t guard_head_count_kv = 2;

#endif

}  // namespace maya::qwen_geom
