// include/maya/kernels/kv_ext.hpp - Clean-room MIT Precision Tail & extended KV configuration/equations.
//
// SPDX-License-Identifier: MIT
//
// Defines orthogonal predicates for KVarN (`is_kvarn`) vs extended KV (`is_extended = is_kvarn || tail > 0`),
// canonical Precision Tail cutoff and ring-capacity equations, Qwen 3.8 capability validation (positive
// default-deny), and graph-safe fixed-size device descriptor/state structs.
#pragma once

#include "maya/kernels/kv_kvarn.hpp"

#include <cstdint>
#include <string>
#include <string_view>
#include <type_traits>

namespace maya::kernels {

/// Per-side (K or V) KV cache storage format.
enum class KvSideFormat : int32_t {
    Fp16 = 0,
    Int8 = 1,
    Q4_0 = 2,
    KVarN2 = 3,
    KVarN3 = 4,
    KVarN4 = 5,
    KVarN5 = 6,
    KVarN6 = 7,
    KVarN7 = 8,
    KVarN8 = 9,
};

MAYA_KVARN_HD constexpr bool kv_side_is_kvarn(KvSideFormat fmt) {
    return static_cast<int>(fmt) >= static_cast<int>(KvSideFormat::KVarN2) &&
           static_cast<int>(fmt) <= static_cast<int>(KvSideFormat::KVarN8);
}

MAYA_KVARN_HD constexpr int kv_side_kvarn_bits(KvSideFormat fmt) {
    if (!kv_side_is_kvarn(fmt)) return 0;
    return 2 + (static_cast<int>(fmt) - static_cast<int>(KvSideFormat::KVarN2));
}

MAYA_KVARN_HD constexpr KvSideFormat kv_side_from_kvarn_bits(int bits) {
    if (bits < kKvarnMinBits || bits > kKvarnMaxBits) return KvSideFormat::Fp16;
    return static_cast<KvSideFormat>(static_cast<int>(KvSideFormat::KVarN2) + (bits - kKvarnMinBits));
}

inline constexpr const char* kv_side_name(KvSideFormat fmt) {
    switch (fmt) {
        case KvSideFormat::Fp16:   return "fp16";
        case KvSideFormat::Int8:   return "int8";
        case KvSideFormat::Q4_0:   return "q4_0";
        case KvSideFormat::KVarN2: return "kvarn2";
        case KvSideFormat::KVarN3: return "kvarn3";
        case KvSideFormat::KVarN4: return "kvarn4";
        case KvSideFormat::KVarN5: return "kvarn5";
        case KvSideFormat::KVarN6: return "kvarn6";
        case KvSideFormat::KVarN7: return "kvarn7";
        case KvSideFormat::KVarN8: return "kvarn8";
    }
    return "unknown";
}

/// Parse a single-side format token (`fp16`, `f16`, `int8`, `q8`, `q4_0`, `q4`, `kvarn2`..`kvarn8`).
inline bool kv_parse_side_format(std::string_view s, KvSideFormat& out) {
    if (s == "fp16" || s == "f16") { out = KvSideFormat::Fp16; return true; }
    if (s == "int8" || s == "q8" || s == "q8_0") { out = KvSideFormat::Int8; return true; }
    if (s == "q4_0" || s == "q4") { out = KvSideFormat::Q4_0; return true; }
    if (s == "kvarn2") { out = KvSideFormat::KVarN2; return true; }
    if (s == "kvarn3") { out = KvSideFormat::KVarN3; return true; }
    if (s == "kvarn4") { out = KvSideFormat::KVarN4; return true; }
    if (s == "kvarn5") { out = KvSideFormat::KVarN5; return true; }
    if (s == "kvarn6") { out = KvSideFormat::KVarN6; return true; }
    if (s == "kvarn7") { out = KvSideFormat::KVarN7; return true; }
    if (s == "kvarn8") { out = KvSideFormat::KVarN8; return true; }
    return false;
}

/// Parse a combined `--kv` format token (`fp16`, `int8`, `q4_0`, `q4`, `k8v4`, `kvarn2`..`kvarn8`).
/// Asymmetric pairs must be passed separately via `-k`/`-v`; combined tokens like `kvarn_k6v4` are rejected.
inline bool kv_parse_combined_format(std::string_view s, KvSideFormat& k_out, KvSideFormat& v_out) {
    if (s == "k8v4") {
        k_out = KvSideFormat::Int8;
        v_out = KvSideFormat::Q4_0;
        return true;
    }
    KvSideFormat f;
    if (!kv_parse_side_format(s, f)) return false;
    k_out = f;
    v_out = f;
    return true;
}

// ============================================================================
// Canonical Precision Tail equations
// ============================================================================

/// KVarN group-delayed cutoff B(q) = 128 * floor(max(0, q - tail) / 128).
/// Sealed KVarN groups cover p < B(q); unrotated FP16 ring covers B(q) <= p <= q.
MAYA_KVARN_HD constexpr int kv_ext_kvarn_cutoff(int q, int tail) {
    return q > tail ? ((q - tail) / kKvarnTileTokens) * kKvarnTileTokens : 0;
}

/// Standard quantized (int8 / q4_0 / k8v4) eager overlay cutoff L(q) = max(0, q + 1 - tail).
/// Quantized body covers p < L(q); unrotated FP16 ring covers L(q) <= p <= q.
MAYA_KVARN_HD constexpr int kv_ext_std_cutoff(int q, int tail) {
    return q >= tail ? (q - tail) + 1 : 0;
}

/// Compact 128-aligned modulo FP16 ring capacity:
///   0 when !is_kvarn && tail == 0,
///   else ceil_to_128(tail + max_verify_t + (is_kvarn ? 127 : 0)).
MAYA_KVARN_HD constexpr int kv_ext_ring_capacity(int tail, int max_verify_t, bool is_kvarn) {
    if (!is_kvarn && tail == 0) return 0;
    const int need = tail + max_verify_t + (is_kvarn ? (kKvarnTileTokens - 1) : 0);
    return ((need + kKvarnTileTokens - 1) / kKvarnTileTokens) * kKvarnTileTokens;
}

/// Total KVarN body pool bytes across all QSA layers (excluding ring and sparse indexer).
MAYA_KVARN_HD constexpr uint64_t kv_ext_kvarn_body_bytes(int k_bits, int v_bits, int max_ctx,
                                                         int n_qsa_layers, int n_kv_heads) {
    if (max_ctx <= 0 || n_qsa_layers <= 0 || n_kv_heads <= 0) return 0;
    const uint64_t n_groups = (uint64_t) ((max_ctx + kKvarnTileTokens - 1) / kKvarnTileTokens);
    return n_groups * (uint64_t) n_qsa_layers * kvarn_group_bytes_layer(k_bits, v_bits, n_kv_heads, 256);
}

/// Total FP16 ring bytes (K and V) across all QSA layers.
MAYA_KVARN_HD constexpr uint64_t kv_ext_ring_bytes(int ring_cap, int n_qsa_layers, int n_kv_heads, int head_dim) {
    if (ring_cap <= 0 || n_qsa_layers <= 0 || n_kv_heads <= 0 || head_dim <= 0) return 0;
    return (uint64_t) ring_cap * (uint64_t) n_qsa_layers * (uint64_t) n_kv_heads *
           (uint64_t) head_dim * sizeof(uint16_t) * 2u;
}

// ============================================================================
// Configuration & positive default-deny Qwen 3.8 capability validation
// ============================================================================

/// Standard quantized body layout identifier (meaningful when `!is_kvarn`).
enum class KvExtStdMode : int32_t {
    None = 0,
    Int8 = 1,
    Q4_0 = 2,
    K8V4 = 3,
};

struct KvExtConfig {
    KvSideFormat k_fmt = KvSideFormat::Fp16;
    KvSideFormat v_fmt = KvSideFormat::Fp16;
    int tail_tokens = 0;
    int kvarn_iters = kKvarnDefaultIters;

    constexpr bool is_kvarn() const {
        return kv_side_is_kvarn(k_fmt) || kv_side_is_kvarn(v_fmt);
    }

    constexpr bool is_extended() const {
        return is_kvarn() || tail_tokens > 0;
    }

    constexpr int k_bits() const { return kv_side_kvarn_bits(k_fmt); }
    constexpr int v_bits() const { return kv_side_kvarn_bits(v_fmt); }

    constexpr KvExtStdMode std_mode() const {
        if (k_fmt == KvSideFormat::Int8 && v_fmt == KvSideFormat::Int8) return KvExtStdMode::Int8;
        if (k_fmt == KvSideFormat::Q4_0 && v_fmt == KvSideFormat::Q4_0) return KvExtStdMode::Q4_0;
        if (k_fmt == KvSideFormat::Int8 && v_fmt == KvSideFormat::Q4_0) return KvExtStdMode::K8V4;
        return KvExtStdMode::None;
    }

    /// Canonical KV format string for INFO/logs (e.g. `fp16`, `int8`, `q4_0`, `k8v4`, `kvarn6`, `kvarn6_v4`).
    std::string canonical_name() const {
        if (is_kvarn()) {
            const int kb = k_bits();
            const int vb = v_bits();
            if (kb == vb) return "kvarn" + std::to_string(kb);
            return "kvarn" + std::to_string(kb) + "_v" + std::to_string(vb);
        }
        if (k_fmt == KvSideFormat::Int8 && v_fmt == KvSideFormat::Q4_0) return "k8v4";
        if (k_fmt == v_fmt) return kv_side_name(k_fmt);
        return std::string(kv_side_name(k_fmt)) + "_" + kv_side_name(v_fmt);
    }

    /// Positive default-deny validation for Qwen 3.8 Flash-Next KVarN / Precision Tail.
    /// Rejects unsupported SM, geometry, streaming mode, tail alignment, fp16+tail, mixed KVarN/non-KVarN,
    /// uncompiled KVarN pairs, and invalid Sinkhorn iteration counts cleanly before mutating state.
    bool validate_qwen_capability(int sm_major, int sm_minor,
                                  int64_t n_layers, int64_t qsa_interval,
                                  int64_t n_head, int64_t n_head_kv, int64_t head_dim,
                                  int64_t idx_block, int64_t idx_key_dim, int64_t idx_top_k,
                                  int64_t max_ctx, int kv_mode,
                                  std::string& err) const {
        if (tail_tokens < 0) {
            err = "kv_ext: tail_tokens must be >= 0";
            return false;
        }
        if (kv_side_is_kvarn(k_fmt) != kv_side_is_kvarn(v_fmt)) {
            err = "kv_ext: mixed KVarN and non-KVarN K/V formats are not supported";
            return false;
        }
        if (!is_kvarn() && !(k_fmt == KvSideFormat::Fp16 && v_fmt == KvSideFormat::Fp16) &&
            std_mode() == KvExtStdMode::None) {
            err = "kv_ext: unsupported non-KVarN K/V pair (supported: fp16, int8, q4_0, k8v4)";
            return false;
        }
        if (!is_extended()) {
            return true;
        }
        if (sm_major * 10 + sm_minor < 75) {
            err = "kv_ext: KVarN / Precision Tail requires CUDA SM >= 75";
            return false;
        }
        if (n_layers != 48 || qsa_interval != 4 ||
            n_head != 24 || n_head_kv != 2 || head_dim != 256 ||
            idx_block != 4 || idx_key_dim != 128 || idx_top_k != 2048) {
            err = "kv_ext: geometry does not match Qwen 3.8 Flash-Next QSA contract "
                  "(layers=48, qsa_interval=4, n_head=24, n_head_kv=2, head_dim=256, "
                  "idx_block=4, idx_key_dim=128, idx_top_k=2048)";
            return false;
        }
        if (kv_mode != 0) {
            err = "kv_ext: KV streaming (kv_mode != 0) is not yet supported with KVarN or Precision Tail";
            return false;
        }
        if (tail_tokens % kKvarnTileTokens != 0) {
            err = "kv_ext: tail_tokens must be a multiple of 128";
            return false;
        }
        if (max_ctx <= 0 || tail_tokens > max_ctx) {
            err = "kv_ext: tail_tokens must be <= max_ctx (and max_ctx > 0)";
            return false;
        }
        if (k_fmt == KvSideFormat::Fp16 && v_fmt == KvSideFormat::Fp16 && tail_tokens > 0) {
            err = "kv_ext: Precision Tail (tail_tokens > 0) is not valid with fp16 KV";
            return false;
        }
        if (is_kvarn()) {
            const int kb = k_bits();
            const int vb = v_bits();
            if (!maya_kvarn_pair_compiled(kb, vb)) {
                err = "kv_ext: requested KVarN pair (" + std::to_string(kb) + "/" + std::to_string(vb) +
                      ") is not compiled in this build";
                return false;
            }
            if (!kvarn_valid_iters(kvarn_iters)) {
                err = "kv_ext: kvarn_iters must be 8 or 16";
                return false;
            }
        } else if (std_mode() == KvExtStdMode::None) {
            err = "kv_ext: unsupported standard K/V format pair for Precision Tail";
            return false;
        }
        return true;
    }
};

// ============================================================================
// Graph-safe fixed-size device structs
// ============================================================================

/// Mutable per-layer device scalars updated via capturable copy (never baked as host kernel args).
struct alignas(8) KvExtState {
    int32_t sealed_groups = 0;  ///< Number of sealed 128-token KVarN groups [0 .. sealed_groups)
    int32_t committed_end = 0;  ///< Number of committed tokens [0 .. committed_end)
};

static_assert(sizeof(KvExtState) == 8, "KvExtState must be 8 bytes");
static_assert(alignof(KvExtState) == 8, "KvExtState must be 8-byte aligned");
static_assert(std::is_trivially_copyable_v<KvExtState>, "KvExtState must be trivially copyable");

/// Immutable per-layer device pool descriptor safe to pass by value into captured CUDA graph kernels.
struct alignas(8) KvExtDesc {
    uint8_t* k_kvarn = nullptr;
    uint8_t* v_kvarn = nullptr;
    uint16_t* k_ring = nullptr;
    uint16_t* v_ring = nullptr;
    int32_t k_bits = 0;
    int32_t v_bits = 0;
    int32_t ring_cap = 0;
    int32_t pt_tail = 0;
    int32_t kvarn_iters = kKvarnDefaultIters;
    int32_t n_head_kv = 0;
    int32_t head_dim = 0;
    int32_t is_kvarn = 0;
    int32_t std_mode = 0;
    int32_t max_groups = 0;
};

static_assert(sizeof(KvExtDesc) == 72, "KvExtDesc must be 72 bytes");
static_assert(alignof(KvExtDesc) == 8, "KvExtDesc must be 8-byte aligned");
static_assert(std::is_trivially_copyable_v<KvExtDesc>, "KvExtDesc must be trivially copyable");

}  // namespace maya::kernels
