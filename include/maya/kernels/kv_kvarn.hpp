// include/maya/kernels/kv_kvarn.hpp - Clean-room MIT KVarN KV-cache codec specification and host declarations.
//
// SPDX-License-Identifier: MIT
//
// Mathematical format for 128x128 token-major KVarN slices:
//   - Group size: 128 tokens (kKvarnTileTokens).
//   - Slice dim:  128 elements (kKvarnSliceDim); a 256-dim KV head splits into 2 independent slices.
//   - WHT basis:  128-point orthonormal Walsh-Hadamard Transform (H_128 / sqrt(128)), applied post-RoPE to K
//                 and directly to V, independently per 128-dim slice.
//   - Balancing:  Dual-axis variance-based Sinkhorn normalization (iters in {8, 16}, default 16) with
//                 deterministic IEEE-754 log/exp/tree-reduction arithmetic and log-scale clamp [-0.3, 10.0].
//   - Quantizer:  Unsigned asymmetric per-row RTN to b in [2, 8] bits (q in [0, 2^b - 1]), using FP16
//                 col_scale[128], row_min[128], and row_step[128] rounded before quantization.
//   - Layout:     768-byte header (col_scale[128] @ 0, row_min[128] @ 256, row_step[128] @ 512 in FP16)
//                 followed by token-major packed payload of 128 rows * (16 * b) bytes/row (channel c packed
//                 LSB-first starting at bit c * b). Total slice size = 768 + 2048 * b bytes.
#pragma once

#include "maya/kernels/f16_bits.hpp"

#include <cstdint>
#include <cstring>

#if defined(__CUDACC__) || defined(__HIPCC__)
#define MAYA_KVARN_HD __host__ __device__
#else
#define MAYA_KVARN_HD
#endif

namespace maya::kernels {

struct KvExtState;

inline constexpr int kKvarnTileTokens = 128;
inline constexpr int kKvarnSliceDim = 128;
inline constexpr int kKvarnSlicesPerHead = 2;  // for head_dim == 256

inline constexpr int kKvarnColScaleOffset = 0;
inline constexpr int kKvarnRowMinOffset = 256;
inline constexpr int kKvarnRowStepOffset = 512;
inline constexpr int kKvarnHeaderBytes = 768;

inline constexpr int kKvarnMinBits = 2;
inline constexpr int kKvarnMaxBits = 8;
inline constexpr int kKvarnDefaultIters = 16;

inline constexpr float kKvarnInvSqrt128 = 0.08838834764831844f;  // 1 / sqrt(128)
inline constexpr float kKvarnLogScaleMin = -0.3f;
inline constexpr float kKvarnLogScaleMax = 10.0f;
inline constexpr float kKvarnVarFloor = 1e-12f;

/// Bytes per token row inside a slice's packed payload (128 * bits / 8 = 16 * bits).
MAYA_KVARN_HD constexpr int kvarn_row_payload_bytes(int bits) {
    return (kKvarnSliceDim / 8) * bits;
}

/// Bytes in the packed payload of one 128x128 slice.
MAYA_KVARN_HD constexpr int kvarn_payload_bytes(int bits) {
    return kKvarnTileTokens * kvarn_row_payload_bytes(bits);
}

/// Total bytes of one 128x128 slice (header + payload = 768 + 2048 * bits).
MAYA_KVARN_HD constexpr int kvarn_slice_bytes(int bits) {
    return kKvarnHeaderBytes + kvarn_payload_bytes(bits);
}

/// Bytes for one side (K or V) of one 128-token group for a single QSA layer.
MAYA_KVARN_HD constexpr uint64_t kvarn_group_bytes_side(int bits, int n_kv_heads, int head_dim = 256) {
    return (uint64_t) n_kv_heads * (uint64_t) (head_dim / kKvarnSliceDim) * (uint64_t) kvarn_slice_bytes(bits);
}

/// Bytes for both K and V of one 128-token group for a single QSA layer.
MAYA_KVARN_HD constexpr uint64_t kvarn_group_bytes_layer(int k_bits, int v_bits, int n_kv_heads, int head_dim = 256) {
    return kvarn_group_bytes_side(k_bits, n_kv_heads, head_dim) + kvarn_group_bytes_side(v_bits, n_kv_heads, head_dim);
}

/// Single-source-of-truth compiled (k_bits, v_bits) pair predicate.
///   - MAYA_KVARN_ALL_PAIRS: 49 pairs (2 <= k <= 8, 2 <= v <= 8)
///   - MAYA_KVARN_K_GE_V:    28 pairs (2 <= v <= k <= 8)
///   - Default:              17 pairs (k==v, k==v+1, 8/5, 8/6, 7/5, 6/4)
MAYA_KVARN_HD constexpr bool maya_kvarn_pair_compiled(int k_bits, int v_bits) {
#if defined(MAYA_KVARN_ALL_PAIRS)
    return k_bits >= kKvarnMinBits && k_bits <= kKvarnMaxBits &&
           v_bits >= kKvarnMinBits && v_bits <= kKvarnMaxBits;
#elif defined(MAYA_KVARN_K_GE_V)
    return v_bits >= kKvarnMinBits && v_bits <= k_bits && k_bits <= kKvarnMaxBits;
#else
    if (k_bits < kKvarnMinBits || k_bits > kKvarnMaxBits ||
        v_bits < kKvarnMinBits || v_bits > kKvarnMaxBits) {
        return false;
    }
    return k_bits == v_bits ||
           k_bits == v_bits + 1 ||
           (k_bits == 8 && (v_bits == 5 || v_bits == 6)) ||
           (k_bits == 7 && v_bits == 5) ||
           (k_bits == 6 && v_bits == 4);
#endif
}

MAYA_KVARN_HD constexpr bool kvarn_valid_iters(int iters) {
    return iters == 8 || iters == 16;
}

// ============================================================================
// Shared deterministic math helpers (bit-exact across host CPU & CUDA/HIP/SYCL)
// ============================================================================

MAYA_KVARN_HD inline uint32_t kvarn_f32_bits(float f) {
    uint32_t u;
#if defined(__HIP_DEVICE_COMPILE__)
    __builtin_memcpy(&u, &f, 4);
#else
    std::memcpy(&u, &f, 4);
#endif
    return u;
}

MAYA_KVARN_HD inline float kvarn_bits_f32(uint32_t u) {
    float f;
#if defined(__HIP_DEVICE_COMPILE__)
    __builtin_memcpy(&f, &u, 4);
#else
    std::memcpy(&f, &u, 4);
#endif
    return f;
}

MAYA_KVARN_HD inline bool kvarn_is_finite(float f) {
    return ((kvarn_f32_bits(f) >> 23) & 0xFFu) != 0xFFu;
}

MAYA_KVARN_HD inline float kvarn_clamp(float x, float lo, float hi) {
    return x < lo ? lo : (x > hi ? hi : x);
}

/// Deterministic min/max that ignore NaN symmetrically and never depend on operand order.
MAYA_KVARN_HD inline float kvarn_fmin(float a, float b) {
    if (!kvarn_is_finite(a)) return b;
    if (!kvarn_is_finite(b)) return a;
    return a < b ? a : b;
}

MAYA_KVARN_HD inline float kvarn_fmax(float a, float b) {
    if (!kvarn_is_finite(a)) return b;
    if (!kvarn_is_finite(b)) return a;
    return a > b ? a : b;
}

/// Exact round-to-nearest-even for signed float in [-127, 127], independent of fesetround().
MAYA_KVARN_HD inline int kvarn_rtn_i32_small(float x) {
    const bool neg = x < 0.0f;
    const float a = neg ? -x : x;
    const float fl = (float) ((uint32_t) a);
    const float frac = a - fl;
    uint32_t q = (uint32_t) fl;
    if (frac > 0.5f || (frac == 0.5f && (q & 1u) != 0u)) ++q;
    return neg ? -(int) q : (int) q;
}

/// Exact round-to-nearest-even clamped to [0, qmax] (qmax <= 255), independent of fesetround().
MAYA_KVARN_HD inline uint32_t kvarn_rtn_clamp(float u, uint32_t qmax) {
    if (!(u > 0.0f) || !kvarn_is_finite(u)) return 0u;
    const float fqmax = (float) qmax;
    if (u >= fqmax) return qmax;
    const float fl = (float) ((uint32_t) u);
    const float frac = u - fl;
    uint32_t q = (uint32_t) fl;
    if (frac > 0.5f || (frac == 0.5f && (q & 1u) != 0u)) ++q;
    return q <= qmax ? q : qmax;
}

/// Deterministic natural log for finite positive float32 using pure IEEE-754 arithmetic (no libm/libdevice drift).
MAYA_KVARN_HD inline float kvarn_logf(float x) {
    constexpr float kLn2Hi = 0.693145751953125f;       // 0x3f317200
    constexpr float kLn2Lo = 1.428606765330187e-6f;
    constexpr float kSqrt2 = 1.4142135623730950f;
    if (!(x > 0.0f) || !kvarn_is_finite(x)) return 0.0f;

    int e = 0;
    uint32_t b = kvarn_f32_bits(x);
    if (((b >> 23) & 0xFFu) == 0u) {
        x = x * 16777216.0f;  // 2^24 to normalize subnormals
        e -= 24;
        b = kvarn_f32_bits(x);
    }
    e += (int) ((b >> 23) & 0xFFu) - 127;
    float m = kvarn_bits_f32((b & 0x007FFFFFu) | 0x3F800000u);  // [1, 2)
    if (m > kSqrt2) {
        m = m * 0.5f;
        e += 1;
    }
    const float f = (m - 1.0f) / (m + 1.0f);
    const float s = f * f;
    float p = (1.0f / 11.0f);
    p = p * s + (1.0f / 9.0f);
    p = p * s + (1.0f / 7.0f);
    p = p * s + (1.0f / 5.0f);
    p = p * s + (1.0f / 3.0f);
    p = p * s + 1.0f;
    const float ln_m = (2.0f * f) * p;
    const float fe = (float) e;
    return fe * kLn2Hi + (fe * kLn2Lo + ln_m);
}

/// Deterministic exp for float32 using pure IEEE-754 arithmetic (no libm/libdevice drift).
MAYA_KVARN_HD inline float kvarn_expf(float x) {
    constexpr float kInvLn2 = 1.4426950408889634f;
    constexpr float kLn2Hi = 0.693145751953125f;
    constexpr float kLn2Lo = 1.428606765330187e-6f;
    if (!kvarn_is_finite(x)) return x > 0.0f ? kvarn_bits_f32(0x7F800000u) : 0.0f;
    x = kvarn_clamp(x, -87.0f, 88.0f);
    const int k = kvarn_rtn_i32_small(x * kInvLn2);
    const float kf = (float) k;
    const float r = (x - kf * kLn2Hi) - kf * kLn2Lo;
    float p = (1.0f / 720.0f);
    p = p * r + (1.0f / 120.0f);
    p = p * r + (1.0f / 24.0f);
    p = p * r + (1.0f / 6.0f);
    p = p * r + 0.5f;
    p = p * r + 1.0f;
    p = p * r + 1.0f;
    const uint32_t pow2_bits = (uint32_t) (k + 127) << 23;
    return p * kvarn_bits_f32(pow2_bits);
}

/// Canonical balanced binary-tree sum of 128 floats (matches GPU warp+register+block tree order identically).
MAYA_KVARN_HD inline float kvarn_tree_sum_128(const float* x) {
    float buf[128];
    for (int i = 0; i < 128; ++i) buf[i] = x[i];
    for (int stride = 1; stride < 128; stride <<= 1) {
        for (int i = 0; i < 128; i += (stride << 1)) {
            buf[i] = buf[i] + buf[i + stride];
        }
    }
    return buf[0];
}

/// Centered population variance matching GPU Sinkhorn: max(0, (sum_sq - sum*sum/128) / 128).
MAYA_KVARN_HD inline float kvarn_pop_variance(float sum, float sum_sq) {
    constexpr float kInv128 = 1.0f / 128.0f;
    const float var = (sum_sq - (sum * sum) * kInv128) * kInv128;
    return (var > 0.0f && kvarn_is_finite(var)) ? var : 0.0f;
}

/// In-place 128-point orthonormal Sylvester Walsh-Hadamard Transform (self-inverse).
inline void kvarn_wht128_cpu(float* x) {
    for (int s = 1; s < kKvarnSliceDim; s <<= 1) {
        for (int i = 0; i < kKvarnSliceDim; i += (s << 1)) {
            for (int j = 0; j < s; ++j) {
                const float u = x[i + j];
                const float v = x[i + j + s];
                x[i + j] = u + v;
                x[i + j + s] = u - v;
            }
        }
    }
    for (int i = 0; i < kKvarnSliceDim; ++i) {
        x[i] = x[i] * kKvarnInvSqrt128;
    }
}

/// Read packed unsigned code for channel c in [0..127] from one token-major payload row (16 * bits bytes).
MAYA_KVARN_HD inline uint32_t kvarn_unpack_code(const uint8_t* row_ptr, int c, int bits) {
    const int bit_pos = c * bits;
    const int byte_idx = bit_pos >> 3;
    const int bit_off = bit_pos & 7;
    const uint32_t mask = (1u << bits) - 1u;
    uint32_t v = (uint32_t) row_ptr[byte_idx] >> bit_off;
    if (bit_off + bits > 8) {
        v |= (uint32_t) row_ptr[byte_idx + 1] << (8 - bit_off);
    }
    return v & mask;
}

// ============================================================================
// Deterministic CPU scalar reference oracle
// ============================================================================

/// Encode one 128x128 FP16 slice (row-major [token][channel]) into KVarN token-major slice bytes.
/// Output buffer `dst` must hold at least `kvarn_slice_bytes(bits)` bytes.
inline void kvarn_encode_slice_cpu(const uint16_t* src_fp16, int src_stride,
                                   uint8_t* dst, int bits, int iters = kKvarnDefaultIters) {
    // 1. Load FP16 -> FP32 and apply 128-pt orthonormal WHT per token row.
    float w[kKvarnTileTokens * kKvarnSliceDim];
    for (int t = 0; t < kKvarnTileTokens; ++t) {
        float* row = w + t * kKvarnSliceDim;
        const uint16_t* srow = src_fp16 + t * src_stride;
        for (int c = 0; c < kKvarnSliceDim; ++c) {
            row[c] = f32_from_f16(srow[c]);
        }
        kvarn_wht128_cpu(row);
    }

    // 2. Dual-axis variance-based Sinkhorn normalization.
    float log_r[kKvarnTileTokens];
    float r_s[kKvarnTileTokens];
    float log_c[kKvarnSliceDim];
    float c_s[kKvarnSliceDim];
    for (int i = 0; i < kKvarnTileTokens; ++i) {
        log_r[i] = 0.0f;
        r_s[i] = 1.0f;
    }
    for (int i = 0; i < kKvarnSliceDim; ++i) {
        log_c[i] = 0.0f;
        c_s[i] = 1.0f;
    }

    float tmp[128];
    float tmp_sq[128];
    float var_r[kKvarnTileTokens];
    float var_c[kKvarnSliceDim];
    float act_var[128];

    for (int it = 0; it < iters; ++it) {
        // Row variance pass.
        int n_act_r = 0;
        for (int t = 0; t < kKvarnTileTokens; ++t) {
            const float* row = w + t * kKvarnSliceDim;
            const float rs = r_s[t];
            for (int c = 0; c < kKvarnSliceDim; ++c) {
                const float x = (row[c] * rs) * c_s[c];
                tmp[c] = x;
                tmp_sq[c] = x * x;
            }
            const float sum = kvarn_tree_sum_128(tmp);
            const float sum_sq = kvarn_tree_sum_128(tmp_sq);
            const float v = kvarn_pop_variance(sum, sum_sq);
            var_r[t] = v;
            if (v > kKvarnVarFloor) {
                act_var[t] = v;
                ++n_act_r;
            } else {
                act_var[t] = 0.0f;
            }
        }
        if (n_act_r > 0) {
            const float mean_v = kvarn_tree_sum_128(act_var) / (float) n_act_r;
            const float log_mean = kvarn_logf(mean_v);
            for (int t = 0; t < kKvarnTileTokens; ++t) {
                if (var_r[t] > kKvarnVarFloor) {
                    const float nl = kvarn_clamp(log_r[t] + 0.5f * (log_mean - kvarn_logf(var_r[t])),
                                                 kKvarnLogScaleMin, kKvarnLogScaleMax);
                    log_r[t] = nl;
                    r_s[t] = kvarn_expf(nl);
                }
            }
        }

        // Column variance pass.
        int n_act_c = 0;
        for (int c = 0; c < kKvarnSliceDim; ++c) {
            const float cs = c_s[c];
            for (int t = 0; t < kKvarnTileTokens; ++t) {
                const float x = (w[t * kKvarnSliceDim + c] * r_s[t]) * cs;
                tmp[t] = x;
                tmp_sq[t] = x * x;
            }
            const float sum = kvarn_tree_sum_128(tmp);
            const float sum_sq = kvarn_tree_sum_128(tmp_sq);
            const float v = kvarn_pop_variance(sum, sum_sq);
            var_c[c] = v;
            if (v > kKvarnVarFloor) {
                act_var[c] = v;
                ++n_act_c;
            } else {
                act_var[c] = 0.0f;
            }
        }
        if (n_act_c > 0) {
            const float mean_v = kvarn_tree_sum_128(act_var) / (float) n_act_c;
            const float log_mean = kvarn_logf(mean_v);
            for (int c = 0; c < kKvarnSliceDim; ++c) {
                if (var_c[c] > kKvarnVarFloor) {
                    const float nl = kvarn_clamp(log_c[c] + 0.5f * (log_mean - kvarn_logf(var_c[c])),
                                                 kKvarnLogScaleMin, kKvarnLogScaleMax);
                    log_c[c] = nl;
                    c_s[c] = kvarn_expf(nl);
                }
            }
        }
    }

    // 3. Emit FP16 header col_scale[128] and round-trip exact values before row quantization.
    uint16_t* col_scale_h = reinterpret_cast<uint16_t*>(dst + kKvarnColScaleOffset);
    uint16_t* row_min_h = reinterpret_cast<uint16_t*>(dst + kKvarnRowMinOffset);
    uint16_t* row_step_h = reinterpret_cast<uint16_t*>(dst + kKvarnRowStepOffset);
    float c_scale_q[kKvarnSliceDim];
    for (int c = 0; c < kKvarnSliceDim; ++c) {
        col_scale_h[c] = f16_from_f32(c_s[c]);
        c_scale_q[c] = f32_from_f16(col_scale_h[c]);
    }

    // 4. Unsigned asymmetric per-row RTN quantization + token-major LSB-first bit packing.
    const uint32_t qmax = (1u << bits) - 1u;
    const float fqmax = (float) qmax;
    const int row_bytes = kvarn_row_payload_bytes(bits);
    uint8_t* payload = dst + kKvarnHeaderBytes;
    std::memset(payload, 0, (size_t) kvarn_payload_bytes(bits));

    for (int t = 0; t < kKvarnTileTokens; ++t) {
        const float* row = w + t * kKvarnSliceDim;
        float y[kKvarnSliceDim];
        for (int c = 0; c < kKvarnSliceDim; ++c) {
            y[c] = row[c] * c_scale_q[c];
        }
        float rmin = y[0];
        float rmax = y[0];
        for (int c = 1; c < kKvarnSliceDim; ++c) {
            rmin = kvarn_fmin(rmin, y[c]);
            rmax = kvarn_fmax(rmax, y[c]);
        }
        if (!kvarn_is_finite(rmin)) rmin = 0.0f;
        if (!kvarn_is_finite(rmax)) rmax = 0.0f;

        const uint16_t rmin_bits = f16_from_f32(rmin);
        row_min_h[t] = rmin_bits;
        const float rmin_q = f32_from_f16(rmin_bits);

        const float span = rmax - rmin_q;
        const float step_raw = (span > 0.0f && kvarn_is_finite(span)) ? (span / fqmax) : 0.0f;
        const uint16_t step_bits = f16_from_f32(step_raw > 0.0f ? step_raw : 0.0f);
        row_step_h[t] = step_bits;
        const float step_q = f32_from_f16(step_bits);

        uint8_t* dst_row = payload + t * row_bytes;
        const bool active = (step_q > 0.0f) && kvarn_is_finite(step_q) && kvarn_is_finite(rmin_q);
        for (int c = 0; c < kKvarnSliceDim; ++c) {
            uint32_t q = 0u;
            if (active) {
                q = kvarn_rtn_clamp((y[c] - rmin_q) / step_q, qmax);
            }
            const int bit_pos = c * bits;
            const int byte_idx = bit_pos >> 3;
            const int bit_off = bit_pos & 7;
            dst_row[byte_idx] |= (uint8_t) ((q << bit_off) & 0xFFu);
            if (bit_off + bits > 8) {
                dst_row[byte_idx + 1] |= (uint8_t) (q >> (8 - bit_off));
            }
        }
    }
}

/// Decode one KVarN token-major slice back to FP32 [128][128] (including inverse 128-pt WHT).
inline void kvarn_decode_slice_cpu(const uint8_t* src, int bits, float* dst_f32, int dst_stride = kKvarnSliceDim) {
    const uint16_t* col_scale_h = reinterpret_cast<const uint16_t*>(src + kKvarnColScaleOffset);
    const uint16_t* row_min_h = reinterpret_cast<const uint16_t*>(src + kKvarnRowMinOffset);
    const uint16_t* row_step_h = reinterpret_cast<const uint16_t*>(src + kKvarnRowStepOffset);
    const uint8_t* payload = src + kKvarnHeaderBytes;
    const int row_bytes = kvarn_row_payload_bytes(bits);

    float inv_col_s[kKvarnSliceDim];
    for (int c = 0; c < kKvarnSliceDim; ++c) {
        const float cs = f32_from_f16(col_scale_h[c]);
        inv_col_s[c] = (cs > 0.0f && kvarn_is_finite(cs)) ? (1.0f / cs) : 0.0f;
    }

    for (int t = 0; t < kKvarnTileTokens; ++t) {
        const float rmin = f32_from_f16(row_min_h[t]);
        const float rstep = f32_from_f16(row_step_h[t]);
        const uint8_t* row_ptr = payload + t * row_bytes;
        float row[kKvarnSliceDim];
        for (int c = 0; c < kKvarnSliceDim; ++c) {
            const uint32_t q = kvarn_unpack_code(row_ptr, c, bits);
            row[c] = (rmin + (float) q * rstep) * inv_col_s[c];
        }
        kvarn_wht128_cpu(row);
        float* dst_row = dst_f32 + t * dst_stride;
        for (int c = 0; c < kKvarnSliceDim; ++c) {
            dst_row[c] = row[c];
        }
    }
}

// ============================================================================
// CUDA / HIP host launcher declarations (src/kernels/cuda/kv_kvarn.cu)
// ============================================================================

/// Append `n_tokens` rows of unrotated FP32 K and V (`[n_tokens, n_head_kv, head_dim]`) into the
/// modulo FP16 ring (`[ring_cap, n_head_kv, head_dim]`) starting at logical position `pos0`.
/// Ring index for token `t` is `(pos0 + t) % ring_cap`. `n_tokens <= 0` is a safe no-op.
void kv_kvarn_ring_append_cuda(uint16_t* k_ring, uint16_t* v_ring,
                               const float* k_src, const float* v_src,
                               int64_t pos0, int64_t n_tokens,
                               int ring_cap, int n_head_kv, int head_dim,
                               void* stream);

/// Seal `n_groups` consecutive 128-token groups starting at `group0` directly from the modulo FP16 rings
/// into the token-major KVarN pools. Seals all `n_head_kv * (head_dim / 128) * 2` slices (8 slices for
/// Qwen 3.8: 2 KV heads x 2 halves x {K, V}) in a single kernel launch.
///
/// Pool layout per side (K or V):
///   `[group][slice_idx]` where `slice_idx = kv_head * (head_dim / 128) + half` and each slice occupies
///   `kvarn_slice_bytes(bits)` bytes.
///
/// `n_groups <= 0` is a safe no-op. Supports both bulk prefill sealing (`n_groups > 1`) and single-group
/// decode sealing (`n_groups == 1`).
void kv_kvarn_seal_groups_cuda(const uint16_t* k_ring, const uint16_t* v_ring,
                               uint8_t* k_kvarn, uint8_t* v_kvarn,
                               int64_t group0, int64_t n_groups,
                               int ring_cap, int n_head_kv, int head_dim,
                               int k_bits, int v_bits, int iters,
                               void* stream);

/// Graph-safe single-token ring append reading logical position `pos = step[kStepPos]` on device.
void kv_kvarn_ring_append_step_cuda(uint16_t* k_ring, uint16_t* v_ring,
                                    const float* k_src, const float* v_src,
                                    const int32_t* step,
                                    int ring_cap, int n_head_kv, int head_dim,
                                    void* stream);

/// Graph-safe conditional single-group seal reading `pos = step[kStepPos]` and `state->sealed_groups`
/// directly on device. Always launches fixed topology (no host syncs); does NOT mutate `state`.
void kv_kvarn_seal_step_cuda(const uint16_t* k_ring, const uint16_t* v_ring,
                             uint8_t* k_kvarn, uint8_t* v_kvarn,
                             const int32_t* step, const KvExtState* state,
                             int pt_tail, int max_groups,
                             int ring_cap, int n_head_kv, int head_dim,
                             int k_bits, int v_bits, int iters,
                             void* stream);

/// Conditional single-group seal for speculative commit (`n_keep <= 8`, so at most 1 group completes).
/// Reads `state->sealed_groups` on device and seals group `sealed` if `sealed < min(B(new_end)/128, max_groups)`.
/// Does NOT mutate `state`.
void kv_kvarn_seal_until_cuda(const uint16_t* k_ring, const uint16_t* v_ring,
                              uint8_t* k_kvarn, uint8_t* v_kvarn,
                              const KvExtState* state, int32_t new_end,
                              int pt_tail, int max_groups,
                              int ring_cap, int n_head_kv, int head_dim,
                              int k_bits, int v_bits, int iters,
                              void* stream);

/// Graph-safe 1-thread device state commit reading `pos = step[kStepPos]`.
/// Updates `state->committed_end = pos + 1` and (when `is_kvarn != 0`) `state->sealed_groups`.
void kv_ext_state_commit_step_cuda(KvExtState* state, const int32_t* step,
                                   int pt_tail, int is_kvarn, int max_groups,
                                   void* stream);

/// Async 1-thread device state setter (avoids host staging races across back-to-back launches).
void kv_ext_state_set_cuda(KvExtState* state, int32_t sealed_groups, int32_t committed_end,
                           void* stream);

}  // namespace maya::kernels
