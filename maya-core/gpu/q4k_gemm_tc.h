// SPDX-License-Identifier: Apache-2.0
// Project Maya - Maya-Core
// Spec: docs/maya-core/spec/backend-table.md
//
// gpu/q4k_gemm_tc.h - two-stage Dequant-to-F16x2 (FP22) + WMMA FP16->FP32 Tensor Core GEMM for batched prompt
// reading (T > 8) and fast hyper-connection stream mixing on NVIDIA sm_70+.
//
// Design:
//   Each FP32 activation/weight row is scaled by an exact power of two so max|v| lies in [16, 32), then split into
//   two F16 halves: hi = f16(vs), lo = f16((vs - f32(hi)) * 2048). Because |vs - f32(hi)| <= 2^-11 * |vs|, both hi
//   and lo fit cleanly in normal F16 range and together preserve ~22 bits of mantissa (within a few ULPs of FP32).
//   1. q4k_tc_x_to_f16<256, SPLIT>  converts X[T, n_in] -> X_hi (and X_lo when SPLIT) + inv_cs[T].
//   2. q4k_tc_w_to_f16<256, T, SPLIT> dequantizes W[n_rows, n_in] ONCE -> W_hi (and W_lo when SPLIT) + inv_wr[n_rows].
//   3. q4k_tc_hgemm_fp22<BM, BN>    computes acc_hi = W_hi * X_hi, acc_lo = W_hi * X_lo + W_lo * X_hi on WMMA 16x16x16
//                                   Tensor Cores, and writes epilogue((acc_hi + acc_lo / 2048) * inv_wr * inv_cs).
//   4. q4k_tc_hgemm<BM, BN>         single-pass F16 GEMM. The Ampere path uses asynchronous tile copies and
//                                   m16n8k16, and writes results directly from the accumulator fragments.
//   5. HC up projection              the four-stream Ampere epilogue computes the sigmoid-weighted mean in registers.
//                                   Other shapes use q4k_tc_hc_mix_gate over the projected gate buffer.

#pragma once

#include "q4a_hc.h"
#include "q4k_gemm.h"
#include "q4k_gemvf.h"

#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU)
#    include <mma.h>
#elif defined(Q4_GPU_HIP)
#    include "q4k_amd_mma.h"
typedef uint32_t q4_v2u __attribute__((ext_vector_type(2)));
typedef uint32_t q4_v4u __attribute__((ext_vector_type(4)));
#endif

#define Q4_TC_NT 256
#define Q4_TC_BK 32
#define Q4_TC_AMD_BK 64
#define Q4_TC_STR 40  // 32 + 8 halfs = 80 bytes (16-byte aligned, bank-conflict-free for WMMA)

// Row stride in F16 elements for staged W/X panels. On HIP, round up to 64 halfs (128 B cacheline) and pad by +64
// halfs when a multiple of 256 (512 B) to avoid power-of-two L1/L2/MALL set and channel conflicts on RDNA/CDNA.
inline int32_t q4k_tc_ldk(int32_t n_in) {
#if defined(Q4_GPU_HIP)
    int32_t ldk = (n_in + 63) & ~63;
    if ((ldk & 255) == 0) {
        ldk += 64;
    }
    return ldk;
#else
    return (n_in + 31) & ~31;
#endif
}

// Dynamic epilogue store identical to q4k_mm_store<TYPE>, taking is_f8 at runtime so the WMMA kernel compiles once
// per tile size instead of once per weight type.
Q4_DEV void q4k_tc_store(const q4a_mm & a, int r, int t, float v, bool is_f8) {
    if (t < 0 || t >= a.T) {
        return;
    }
    const int ct       = a.cols != nullptr ? a.cols[t] : t;
    const int slot_lim = (a.tiles != nullptr && a.max_slots > 0) ? a.max_slots : a.T;
    if (ct < 0 || ct >= slot_lim) {
        return;
    }
    if (is_f8) {
        v = v * a.w.scale;
    }
    if (a.epi == q4_epi_scale) {
        v = v * a.alpha;
    } else if (a.epi == q4_epi_col) {
        v = v * a.col_scale[t];
    } else if (a.epi == q4_epi_scale_silu_lo) {
        v = v * a.alpha;
        if (r < a.n_lo) {
            v = q4x_silu(v);
        } else if (a.y2 != nullptr) {
            a.y2[(int64_t) ct * a.ldy2 + (r - a.n_lo)] = v;
            return;
        }
    }
    a.y[(int64_t) ct * a.ldy + r] = v;
}

// Power-of-two exponent e so amax * 2^-e lies in [16, 32), safe for both hi and 2048 * (vs - hi) in normal F16.
Q4_DEV int q4k_tc_f16_expo(float amax) {
    const uint32_t u  = q4_as_u32(amax);
    const int      be = (int) ((u >> 23) & 0xffu);
    if (be == 0 || be == 255) {
        return 0;
    }
    int e = (be - 127) - 4;
    if (e < -110) {
        e = -110;
    }
    if (e > 110) {
        e = 110;
    }
    return e;
}

// Single-pass F16 activation exponent: 0 for normal magnitudes [2^-8, 2^14) so fast vector
// conversion stays single-pass, and non-zero for huge (>= 2^14) or tiny (< 2^-8) rows so
// F16 never overflows or flushes tiny activations (e.g. 2^-100 / 2^-122) to zero.
Q4_DEV int q4k_tc_x_f16_expo(float amax) {
    const uint32_t u  = q4_as_u32(amax);
    const int      be = (int) ((u >> 23) & 0xffu);
    if (be == 0 || be == 255) {
        return 0;
    }
    const int hi = q4k_f16_expo(amax);
    if (hi > 0) {
        return hi;
    }
    if (be < (127 - 8)) {
        int e = (be - 127) - 4;
        if (e < -110) {
            e = -110;
        }
        return e;
    }
    return 0;
}

Q4_DEV void q4k_tc_split_f16(float vs, uint16_t & hi, uint16_t & lo) {
    const uint16_t h = q4_f32_to_f16(vs);
    const float    r = (vs - q4_f16_to_f32(h)) * 2048.0f;
    hi               = h;
    lo               = q4_f32_to_f16(r);
}

// Block-wide float maximum across 256 threads using 16-lane sub-group reductions + 16-float SMEM scratch.
Q4_DEV float q4k_tc_block_max(const q4_item & it, float * sm, float v) {
    v = q4_max16(it, v);
    if (q4_lane16(it) == 0) {
        sm[q4_group16(it)] = v;
    }
    q4_sync(it);
    if (it.tid() == 0) {
        float m = sm[0];
        Q4_UNROLL
        for (int i = 1; i < 16; ++i) {
            m = q4_max(m, sm[i]);
        }
        sm[0] = m;
    }
    q4_sync(it);
    return sm[0];
}

// ----------------------------------------------------------------------------------------------------------------
// Stage 1: X[T, n_in] FP32 -> X_hi[T, ldk] (+ X_lo[T, ldk] when SPLIT) + inv_cs[T]
// Grid: (T), NT = 256. Single HBM read for n_in <= 8192 (registers hold up to 32 floats/thread).

struct q4a_tc_x {
    const float *   x;
    int32_t         ldx;
    int32_t         n_in;
    int32_t         ldk;
    int32_t         T;
    uint16_t *      x16;
    uint16_t *      x16_lo;
    float *         inv_cs;
    const int32_t * sel   = nullptr;
    int32_t         sel_k = 1;
};

Q4_DEV bool q4k_tc_x_row_live(const q4a_tc_x & a, int t) {
    if (t >= a.T) return false;
    if (a.sel == nullptr) return true;
    if (a.sel_k <= 1) return a.sel[t] >= 0;
    const int64_t base = (int64_t) t * a.sel_k;
    for (int k = 0; k < a.sel_k; ++k) {
        if (a.sel[base + k] >= 0) return true;
    }
    return false;
}

template <int NT, bool SPLIT>
Q4_DEV void q4k_tc_x_to_f16(const q4_item & it, unsigned char * lds, const q4a_tc_x & a) {
    static_assert(NT == Q4_TC_NT, "q4k_tc_x_to_f16: NT is 256");
    const int t = it.bx();
    if (!q4k_tc_x_row_live(a, t)) {
        return;
    }
    const int     tid    = it.tid();
    const int     n      = a.n_in;
    const int     ldk    = a.ldk;
    const float * src    = a.x + (int64_t) t * a.ldx;
    uint16_t *    dst    = a.x16 + (int64_t) t * ldk;
    [[maybe_unused]] uint16_t * dst_lo = SPLIT ? (a.x16_lo + (int64_t) t * ldk) : nullptr;
    float *       sm     = q4_lds_take<float>(lds, 16);

#if defined(Q4_GPU_CUDA) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    if constexpr (!SPLIT) {
        // An aligned full row needs no padding. Convert contiguous vectors
        // directly, then repeat with the computed scale only for wide rows.
        if (n == ldk && (n & 3) == 0 && ((uintptr_t) src & 15u) == 0) {
            float m = 0.0f;
            for (int k = tid * 4; k < n; k += NT * 4) {
                const float4 v = *reinterpret_cast<const float4 *>(src + k);
                *reinterpret_cast<ushort4 *>(dst + k) =
                    make_ushort4(q4_f32_to_f16(v.x), q4_f32_to_f16(v.y), q4_f32_to_f16(v.z), q4_f32_to_f16(v.w));
                m = q4_max(m, q4_max(q4_max(q4_fabsf(v.x), q4_fabsf(v.y)), q4_max(q4_fabsf(v.z), q4_fabsf(v.w))));
            }
            const int expo = q4k_tc_x_f16_expo(q4k_tc_block_max(it, sm, m));
            if (tid == 0) {
                a.inv_cs[t] = q4k_pow2(expo);
            }
            if (expo != 0) {
                const float sc = q4k_pow2(-expo);
                for (int k = tid * 4; k < n; k += NT * 4) {
                    const float4 v = *reinterpret_cast<const float4 *>(src + k);
                    *reinterpret_cast<ushort4 *>(dst + k) = make_ushort4(
                        q4_f32_to_f16(v.x * sc), q4_f32_to_f16(v.y * sc),
                        q4_f32_to_f16(v.z * sc), q4_f32_to_f16(v.w * sc));
                }
            }
            return;
        }
    }
#elif defined(Q4_GPU_HIP) && defined(__HIP_DEVICE_COMPILE__)
    if constexpr (!SPLIT) {
        if ((n & 3) == 0 && ((uintptr_t) src & 15u) == 0 && ((uintptr_t) dst & 7u) == 0) {
            float m = 0.0f;
            for (int k = tid * 4; k < n; k += NT * 4) {
                const q4f_w4   u  = q4f_ld16(src + k);
                const float    v0 = q4_as_f32(u.v[0]);
                const float    v1 = q4_as_f32(u.v[1]);
                const float    v2 = q4_as_f32(u.v[2]);
                const float    v3 = q4_as_f32(u.v[3]);
                const uint32_t p0 = __builtin_bit_cast(uint32_t, (_Float16 __attribute__((ext_vector_type(2)))){(_Float16) v0, (_Float16) v1});
                const uint32_t p1 = __builtin_bit_cast(uint32_t, (_Float16 __attribute__((ext_vector_type(2)))){(_Float16) v2, (_Float16) v3});
                *reinterpret_cast<q4_v2u *>(dst + k) = q4_v2u{p0, p1};
                m = q4_max(m, q4_max(q4_max(q4_fabsf(v0), q4_fabsf(v1)), q4_max(q4_fabsf(v2), q4_fabsf(v3))));
            }
            const int expo = q4k_tc_x_f16_expo(q4k_tc_block_max(it, sm, m));
            if (tid == 0) {
                a.inv_cs[t] = q4k_pow2(expo);
            }
            if (expo != 0) {
                const float sc = q4k_pow2(-expo);
                for (int k = tid * 4; k < n; k += NT * 4) {
                    const q4f_w4   u  = q4f_ld16(src + k);
                    const float    v0 = q4_as_f32(u.v[0]) * sc;
                    const float    v1 = q4_as_f32(u.v[1]) * sc;
                    const float    v2 = q4_as_f32(u.v[2]) * sc;
                    const float    v3 = q4_as_f32(u.v[3]) * sc;
                    const uint32_t p0 = __builtin_bit_cast(uint32_t, (_Float16 __attribute__((ext_vector_type(2)))){(_Float16) v0, (_Float16) v1});
                    const uint32_t p1 = __builtin_bit_cast(uint32_t, (_Float16 __attribute__((ext_vector_type(2)))){(_Float16) v2, (_Float16) v3});
                    *reinterpret_cast<q4_v2u *>(dst + k) = q4_v2u{p0, p1};
                }
            }
            for (int k = n + tid; k < ldk; k += NT) {
                dst[k] = 0;
            }
            return;
        }
    }
#endif

    if (n <= 8192 && (n & 3) == 0) {
        const bool a16 = (((uintptr_t) src & 15u) == 0u);
        float      rv[32];
        float      m  = 0.0f;
        int        ni = 0;
        for (int k = tid * 4; k < n; k += NT * 4) {
            float v0, v1, v2, v3;
            if (a16) {
                const q4f_w4 u = q4f_ld16(src + k);
                v0             = q4_as_f32(u.v[0]);
                v1             = q4_as_f32(u.v[1]);
                v2             = q4_as_f32(u.v[2]);
                v3             = q4_as_f32(u.v[3]);
            } else {
                v0 = src[k + 0];
                v1 = src[k + 1];
                v2 = src[k + 2];
                v3 = src[k + 3];
            }
            rv[ni + 0] = v0;
            rv[ni + 1] = v1;
            rv[ni + 2] = v2;
            rv[ni + 3] = v3;
            m          = q4_max(m, q4_max(q4_max(q4_fabsf(v0), q4_fabsf(v1)), q4_max(q4_fabsf(v2), q4_fabsf(v3))));
            ni += 4;
        }
        const float amax = q4k_tc_block_max(it, sm, m);
        const int   expo = SPLIT ? q4k_tc_f16_expo(amax) : q4k_tc_x_f16_expo(amax);
        const float sc   = q4k_pow2(-expo);
        if (tid == 0) {
            a.inv_cs[t] = q4k_pow2(expo);
        }
        int idx = 0;
        for (int k = tid * 4; k < n; k += NT * 4) {
            const float v0 = expo != 0 ? rv[idx + 0] * sc : rv[idx + 0];
            const float v1 = expo != 0 ? rv[idx + 1] * sc : rv[idx + 1];
            const float v2 = expo != 0 ? rv[idx + 2] * sc : rv[idx + 2];
            const float v3 = expo != 0 ? rv[idx + 3] * sc : rv[idx + 3];
            if constexpr (SPLIT) {
                q4k_tc_split_f16(v0, dst[k + 0], dst_lo[k + 0]);
                q4k_tc_split_f16(v1, dst[k + 1], dst_lo[k + 1]);
                q4k_tc_split_f16(v2, dst[k + 2], dst_lo[k + 2]);
                q4k_tc_split_f16(v3, dst[k + 3], dst_lo[k + 3]);
            } else {
                dst[k + 0] = q4_f32_to_f16(v0);
                dst[k + 1] = q4_f32_to_f16(v1);
                dst[k + 2] = q4_f32_to_f16(v2);
                dst[k + 3] = q4_f32_to_f16(v3);
            }
            idx += 4;
        }
        for (int k = n + tid; k < ldk; k += NT) {
            dst[k] = 0;
            if constexpr (SPLIT) {
                dst_lo[k] = 0;
            }
        }
        return;
    }

    float m = 0.0f;
    for (int k = tid; k < n; k += NT) {
        m = q4_max(m, q4_fabsf(src[k]));
    }
    const float amax = q4k_tc_block_max(it, sm, m);
    const int   expo = SPLIT ? q4k_tc_f16_expo(amax) : q4k_tc_x_f16_expo(amax);
    const float sc   = q4k_pow2(-expo);
    if (tid == 0) {
        a.inv_cs[t] = q4k_pow2(expo);
    }
    for (int k = tid; k < n; k += NT) {
        const float vs = expo != 0 ? src[k] * sc : src[k];
        if constexpr (SPLIT) {
            q4k_tc_split_f16(vs, dst[k], dst_lo[k]);
        } else {
            dst[k] = q4_f32_to_f16(vs);
        }
    }
    for (int k = n + tid; k < ldk; k += NT) {
        dst[k] = 0;
        if constexpr (SPLIT) {
            dst_lo[k] = 0;
        }
    }
}

// ----------------------------------------------------------------------------------------------------------------
// Stage 2: W[row_off .. row_off + n_rows, n_in] -> W_hi[n_rows, ldk] (+ W_lo when SPLIT) + inv_wr[n_rows]

struct q4a_tc_w {
    q4_wdesc   w;
    int32_t    row_off;
    int32_t    n_rows;
    int32_t    ldk;
    uint16_t * w16;
    uint16_t * w16_lo;
    float *    inv_wr;
};

template <uint32_t TYPE>
Q4_DEV void q4k_tc_decode_k256_lane(const uint8_t * b, int l, float (&v)[8]) {
    if constexpr (TYPE == q4::T_Q4_K) {
        const float d    = q4_f16_to_f32((uint16_t) q4d_le16(b));
        const float dmin = q4_f16_to_f32((uint16_t) q4d_le16(b + 2));
        Q4_UNROLL
        for (int c = 0; c < 4; ++c) {
            int sc0, mn0, sc1, mn1;
            q4d_k4_scale_min(b + 4, 2 * c, sc0, mn0);
            q4d_k4_scale_min(b + 4, 2 * c + 1, sc1, mn1);
            const uint32_t qb = b[16 + 32 * c + l];
            v[2 * c + 0]      = (d * (float) sc0) * (float) (qb & 15u) - dmin * (float) mn0;
            v[2 * c + 1]      = (d * (float) sc1) * (float) (qb >> 4) - dmin * (float) mn1;
        }
    } else if constexpr (TYPE == q4::T_Q5_K) {
        const float    d    = q4_f16_to_f32((uint16_t) q4d_le16(b));
        const float    dmin = q4_f16_to_f32((uint16_t) q4d_le16(b + 2));
        const uint32_t hb   = b[16 + l];
        Q4_UNROLL
        for (int c = 0; c < 4; ++c) {
            int sc0, mn0, sc1, mn1;
            q4d_k4_scale_min(b + 4, 2 * c, sc0, mn0);
            q4d_k4_scale_min(b + 4, 2 * c + 1, sc1, mn1);
            const uint32_t qb = b[48 + 32 * c + l];
            const uint32_t q0 = (qb & 15u) + (((hb >> (2 * c)) & 1u) << 4);
            const uint32_t q1 = (qb >> 4) + (((hb >> (2 * c + 1)) & 1u) << 4);
            v[2 * c + 0]      = (d * (float) sc0) * (float) q0 - dmin * (float) mn0;
            v[2 * c + 1]      = (d * (float) sc1) * (float) q1 - dmin * (float) mn1;
        }
    } else if constexpr (TYPE == q4::T_Q6_K) {
        const float d = q4_f16_to_f32((uint16_t) q4d_le16(b + 208));
        Q4_UNROLL
        for (int h = 0; h < 2; ++h) {
            const uint32_t ql0   = b[64 * h + l];
            const uint32_t ql1   = b[64 * h + 32 + l];
            const uint32_t qh    = b[128 + 32 * h + l];
            const int      sbase = 192 + 8 * h + (l >> 4);
            const float    d0    = d * (float) (int) (int8_t) b[sbase + 0];
            const float    d1    = d * (float) (int) (int8_t) b[sbase + 2];
            const float    d2    = d * (float) (int) (int8_t) b[sbase + 4];
            const float    d3    = d * (float) (int) (int8_t) b[sbase + 6];
            const int      q0    = (int) ((ql0 & 15u) | ((qh & 3u) << 4)) - 32;
            const int      q1    = (int) ((ql1 & 15u) | (((qh >> 2) & 3u) << 4)) - 32;
            const int      q2    = (int) ((ql0 >> 4) | (((qh >> 4) & 3u) << 4)) - 32;
            const int      q3    = (int) ((ql1 >> 4) | (((qh >> 6) & 3u) << 4)) - 32;
            v[4 * h + 0]         = d0 * (float) q0;
            v[4 * h + 1]         = d1 * (float) q1;
            v[4 * h + 2]         = d2 * (float) q2;
            v[4 * h + 3]         = d3 * (float) q3;
        }
    }
}

template <uint32_t TYPE, bool SPLIT>
Q4_DEV void q4k_tc_store_k256_lane(uint16_t * dst, uint16_t * dst_lo, int l, const float (&v)[8], int expo, float sc) {
    if constexpr (TYPE == q4::T_Q4_K || TYPE == q4::T_Q5_K) {
        Q4_UNROLL
        for (int c = 0; c < 4; ++c) {
            const float a0 = expo != 0 ? v[2 * c + 0] * sc : v[2 * c + 0];
            const float a1 = expo != 0 ? v[2 * c + 1] * sc : v[2 * c + 1];
            if constexpr (SPLIT) {
                q4k_tc_split_f16(a0, dst[64 * c + l], dst_lo[64 * c + l]);
                q4k_tc_split_f16(a1, dst[64 * c + 32 + l], dst_lo[64 * c + 32 + l]);
            } else {
                dst[64 * c + l]      = q4_f32_to_f16(a0);
                dst[64 * c + 32 + l] = q4_f32_to_f16(a1);
            }
        }
    } else if constexpr (TYPE == q4::T_Q6_K) {
        Q4_UNROLL
        for (int h = 0; h < 2; ++h) {
            const float a0 = expo != 0 ? v[4 * h + 0] * sc : v[4 * h + 0];
            const float a1 = expo != 0 ? v[4 * h + 1] * sc : v[4 * h + 1];
            const float a2 = expo != 0 ? v[4 * h + 2] * sc : v[4 * h + 2];
            const float a3 = expo != 0 ? v[4 * h + 3] * sc : v[4 * h + 3];
            if constexpr (SPLIT) {
                q4k_tc_split_f16(a0, dst[128 * h + 0 + l], dst_lo[128 * h + 0 + l]);
                q4k_tc_split_f16(a1, dst[128 * h + 32 + l], dst_lo[128 * h + 32 + l]);
                q4k_tc_split_f16(a2, dst[128 * h + 64 + l], dst_lo[128 * h + 64 + l]);
                q4k_tc_split_f16(a3, dst[128 * h + 96 + l], dst_lo[128 * h + 96 + l]);
            } else {
                dst[128 * h + 0 + l]  = q4_f32_to_f16(a0);
                dst[128 * h + 32 + l] = q4_f32_to_f16(a1);
                dst[128 * h + 64 + l] = q4_f32_to_f16(a2);
                dst[128 * h + 96 + l] = q4_f32_to_f16(a3);
            }
        }
    }
}

template <int NT, uint32_t TYPE, bool SPLIT>
Q4_DEV void q4k_tc_w_k256_n256(const q4_item & it, unsigned char * lds, const q4a_tc_w & a) {
    static_assert(NT == Q4_TC_NT, "q4k_tc_w_k256_n256: NT is 256");
    const int tid = it.tid();
    const int w   = tid >> 5;
    const int l   = tid & 31;
    const int rl  = it.bx() * 8 + w;
    float *   sm  = q4_lds_take<float>(lds, 16);
    float     v[8];
    float     m = 0.0f;
    if (rl < a.n_rows) {
        const uint8_t * base = q4d_expert(a.w, 0);
        if (base != nullptr) {
            const uint8_t * row = base + (uint64_t) (a.row_off + rl) * a.w.row_bytes;
            q4k_tc_decode_k256_lane<TYPE>(row, l, v);
            Q4_UNROLL
            for (int i = 0; i < 8; ++i) {
                m = q4_max(m, q4_fabsf(v[i]));
            }
        } else {
            Q4_UNROLL
            for (int i = 0; i < 8; ++i) {
                v[i] = 0.0f;
            }
        }
    }
    const float m16 = q4_max16(it, m);
    if (q4_lane16(it) == 0) {
        sm[q4_group16(it)] = m16;
    }
    q4_sync(it);
    if (rl >= a.n_rows) {
        return;
    }
    const float amax = q4_max(sm[2 * w], sm[2 * w + 1]);
    const int   expo = SPLIT ? q4k_tc_f16_expo(amax) : q4k_f16_expo(amax);
    const float sc   = q4k_pow2(-expo);
    if (l == 0) {
        a.inv_wr[rl] = q4k_pow2(expo);
    }
    uint16_t * dst    = a.w16 + (int64_t) rl * a.ldk;
    uint16_t * dst_lo = SPLIT ? (a.w16_lo + (int64_t) rl * a.ldk) : nullptr;
    q4k_tc_store_k256_lane<TYPE, SPLIT>(dst, dst_lo, l, v, expo, sc);
    for (int k = 256 + l; k < a.ldk; k += 32) {
        dst[k] = 0;
        if constexpr (SPLIT) {
            dst_lo[k] = 0;
        }
    }
}

template <int NT, uint32_t TYPE, bool SPLIT>
Q4_DEV void q4k_tc_w_to_f16(const q4_item & it, unsigned char * lds, const q4a_tc_w & a) {
    static_assert(NT == Q4_TC_NT, "q4k_tc_w_to_f16: NT is 256");
    const int rl = it.bx();
    if (rl >= a.n_rows) {
        return;
    }
    const uint8_t * base = q4d_expert(a.w, 0);
    if (base == nullptr) {
        return;
    }
    const int       tid    = it.tid();
    const int       n      = a.w.n_in;
    const int       ldk    = a.ldk;
    const uint8_t * row    = base + (uint64_t) (a.row_off + rl) * a.w.row_bytes;
    uint16_t *      dst    = a.w16 + (int64_t) rl * ldk;
    [[maybe_unused]] uint16_t * dst_lo = SPLIT ? (a.w16_lo + (int64_t) rl * ldk) : nullptr;
    float *         sm     = q4_lds_take<float>(lds, 16);

    if constexpr (TYPE == q4::T_F16) {
        const uint16_t * src = reinterpret_cast<const uint16_t *>(row);
        if (tid == 0) {
            a.inv_wr[rl] = 1.0f;
        }
        for (int k = tid; k < n; k += NT) {
            dst[k] = src[k];
            if constexpr (SPLIT) {
                dst_lo[k] = 0;
            }
        }
        for (int k = n + tid; k < ldk; k += NT) {
            dst[k] = 0;
            if constexpr (SPLIT) {
                dst_lo[k] = 0;
            }
        }
        return;
    }

    if constexpr (TYPE == q4::T_Q4_K || TYPE == q4::T_Q5_K || TYPE == q4::T_Q6_K) {
        constexpr int BYTES = q4d<TYPE>::BYTES;
        const int     nb    = n >> 8;
        const int     w     = tid >> 5;
        const int     l     = tid & 31;
#if defined(Q4_GPU_HIP) && !defined(Q4_GPU_EMU)
        if constexpr (!SPLIT) {
            if ((n & 255) == 0) {
                if (tid == 0) {
                    a.inv_wr[rl] = 1.0f;
                }
                for (int b = w; b < nb; b += 8) {
                    float rv[8];
                    q4k_tc_decode_k256_lane<TYPE>(row + (uint64_t) b * BYTES, l, rv);
                    q4k_tc_store_k256_lane<TYPE, false>(dst + (int64_t) b * 256, nullptr, l, rv, 0, 1.0f);
                }
                for (int k = n + tid; k < ldk; k += NT) {
                    dst[k] = 0;
                }
                return;
            }
        }
#endif
        if (nb <= 32) {
            float rv[4][8];
            float m  = 0.0f;
            int   ni = 0;
            for (int b = w; b < nb; b += 8) {
                q4k_tc_decode_k256_lane<TYPE>(row + (uint64_t) b * BYTES, l, rv[ni]);
                Q4_UNROLL
                for (int i = 0; i < 8; ++i) {
                    m = q4_max(m, q4_fabsf(rv[ni][i]));
                }
                ++ni;
            }
            const float amax = q4k_tc_block_max(it, sm, m);
            const int   expo = SPLIT ? q4k_tc_f16_expo(amax) : q4k_f16_expo(amax);
            const float sc   = q4k_pow2(-expo);
            if (tid == 0) {
                a.inv_wr[rl] = q4k_pow2(expo);
            }
            int idx = 0;
            for (int b = w; b < nb; b += 8) {
                q4k_tc_store_k256_lane<TYPE, SPLIT>(dst + (int64_t) b * 256,
                                                    SPLIT ? (dst_lo + (int64_t) b * 256) : nullptr, l, rv[idx], expo,
                                                    sc);
                ++idx;
            }
            for (int k = n + tid; k < ldk; k += NT) {
                dst[k] = 0;
                if constexpr (SPLIT) {
                    dst_lo[k] = 0;
                }
            }
            return;
        }
    }

    if constexpr (TYPE == q4::T_Q8_0) {
        const int nb = n >> 5;
        const int bi = tid >> 3;
        const int q  = tid & 7;
#if defined(Q4_GPU_HIP) && !defined(Q4_GPU_EMU)
        if constexpr (!SPLIT) {
            if ((n & 31) == 0) {
                if (tid == 0) {
                    a.inv_wr[rl] = 1.0f;
                }
                for (int b = bi; b < nb; b += 32) {
                    const uint8_t * bp = row + (uint64_t) b * 34;
                    uint16_t        dh;
                    uint32_t        qw;
                    __builtin_memcpy(&dh, bp, 2);
                    __builtin_memcpy(&qw, bp + 2 + 4 * q, 4);
                    const float     d  = q4_f16_to_f32(dh);
                    uint16_t *      od = dst + (int64_t) b * 32 + 4 * q;
                    od[0] = q4_f32_to_f16(d * (float) (int) (int8_t) (qw & 0xffu));
                    od[1] = q4_f32_to_f16(d * (float) (int) (int8_t) ((qw >> 8) & 0xffu));
                    od[2] = q4_f32_to_f16(d * (float) (int) (int8_t) ((qw >> 16) & 0xffu));
                    od[3] = q4_f32_to_f16(d * (float) (int) (int8_t) (qw >> 24));
                }
                for (int k = n + tid; k < ldk; k += NT) {
                    dst[k] = 0;
                }
                return;
            }
        }
#endif
        if (nb <= 256) {
            float rv[8][4];
            float m  = 0.0f;
            int   ni = 0;
            for (int b = bi; b < nb; b += 32) {
                const uint8_t * bp  = row + (uint64_t) b * 34;
                const float     d   = q4_f16_to_f32((uint16_t) q4d_le16(bp));
                const uint32_t  w01 = q4d_le16(bp + 2 + 4 * q);
                const uint32_t  w23 = q4d_le16(bp + 4 + 4 * q);
                const float     v0  = d * (float) (int) (int8_t) (w01 & 0xffu);
                const float     v1  = d * (float) (int) (int8_t) (w01 >> 8);
                const float     v2  = d * (float) (int) (int8_t) (w23 & 0xffu);
                const float     v3  = d * (float) (int) (int8_t) (w23 >> 8);
                rv[ni][0]           = v0;
                rv[ni][1]           = v1;
                rv[ni][2]           = v2;
                rv[ni][3]           = v3;
                m = q4_max(m, q4_max(q4_max(q4_fabsf(v0), q4_fabsf(v1)), q4_max(q4_fabsf(v2), q4_fabsf(v3))));
                ++ni;
            }
            const float amax = q4k_tc_block_max(it, sm, m);
            const int   expo = SPLIT ? q4k_tc_f16_expo(amax) : q4k_f16_expo(amax);
            const float sc   = q4k_pow2(-expo);
            if (tid == 0) {
                a.inv_wr[rl] = q4k_pow2(expo);
            }
            int idx = 0;
            for (int b = bi; b < nb; b += 32) {
                uint16_t *  dp = dst + (int64_t) b * 32 + 4 * q;
                const float v0 = expo != 0 ? rv[idx][0] * sc : rv[idx][0];
                const float v1 = expo != 0 ? rv[idx][1] * sc : rv[idx][1];
                const float v2 = expo != 0 ? rv[idx][2] * sc : rv[idx][2];
                const float v3 = expo != 0 ? rv[idx][3] * sc : rv[idx][3];
                if constexpr (SPLIT) {
                    uint16_t * dpl = dst_lo + (int64_t) b * 32 + 4 * q;
                    q4k_tc_split_f16(v0, dp[0], dpl[0]);
                    q4k_tc_split_f16(v1, dp[1], dpl[1]);
                    q4k_tc_split_f16(v2, dp[2], dpl[2]);
                    q4k_tc_split_f16(v3, dp[3], dpl[3]);
                } else {
                    dp[0] = q4_f32_to_f16(v0);
                    dp[1] = q4_f32_to_f16(v1);
                    dp[2] = q4_f32_to_f16(v2);
                    dp[3] = q4_f32_to_f16(v3);
                }
                ++idx;
            }
            for (int k = n + tid; k < ldk; k += NT) {
                dst[k] = 0;
                if constexpr (SPLIT) {
                    dst_lo[k] = 0;
                }
            }
            return;
        }
    }

    if constexpr (TYPE == q4::T_I8G128) {
        const int8_t * qs = reinterpret_cast<const int8_t *>(row);
        const float *  sc = reinterpret_cast<const float *>(row + n);
        if (n <= 8192 && (n & 3) == 0) {
            float rv[32];
            float m  = 0.0f;
            int   ni = 0;
            for (int k = tid * 4; k < n; k += NT * 4) {
                const float sg = sc[k >> 7];
                const float v0 = (float) qs[k + 0] * sg;
                const float v1 = (float) qs[k + 1] * sg;
                const float v2 = (float) qs[k + 2] * sg;
                const float v3 = (float) qs[k + 3] * sg;
                rv[ni + 0]     = v0;
                rv[ni + 1]     = v1;
                rv[ni + 2]     = v2;
                rv[ni + 3]     = v3;
                m = q4_max(m, q4_max(q4_max(q4_fabsf(v0), q4_fabsf(v1)), q4_max(q4_fabsf(v2), q4_fabsf(v3))));
                ni += 4;
            }
            const float amax = q4k_tc_block_max(it, sm, m);
            const int   expo = SPLIT ? q4k_tc_f16_expo(amax) : q4k_f16_expo(amax);
            const float rsc  = q4k_pow2(-expo);
            if (tid == 0) {
                a.inv_wr[rl] = q4k_pow2(expo);
            }
            int idx = 0;
            for (int k = tid * 4; k < n; k += NT * 4) {
                const float v0 = expo != 0 ? rv[idx + 0] * rsc : rv[idx + 0];
                const float v1 = expo != 0 ? rv[idx + 1] * rsc : rv[idx + 1];
                const float v2 = expo != 0 ? rv[idx + 2] * rsc : rv[idx + 2];
                const float v3 = expo != 0 ? rv[idx + 3] * rsc : rv[idx + 3];
                if constexpr (SPLIT) {
                    q4k_tc_split_f16(v0, dst[k + 0], dst_lo[k + 0]);
                    q4k_tc_split_f16(v1, dst[k + 1], dst_lo[k + 1]);
                    q4k_tc_split_f16(v2, dst[k + 2], dst_lo[k + 2]);
                    q4k_tc_split_f16(v3, dst[k + 3], dst_lo[k + 3]);
                } else {
                    dst[k + 0] = q4_f32_to_f16(v0);
                    dst[k + 1] = q4_f32_to_f16(v1);
                    dst[k + 2] = q4_f32_to_f16(v2);
                    dst[k + 3] = q4_f32_to_f16(v3);
                }
                idx += 4;
            }
            for (int k = n + tid; k < ldk; k += NT) {
                dst[k] = 0;
                if constexpr (SPLIT) {
                    dst_lo[k] = 0;
                }
            }
            return;
        }
        float m = 0.0f;
        for (int k = tid; k < n; k += NT) {
            const float v = (float) qs[k] * sc[k >> 7];
            m             = q4_max(m, q4_fabsf(v));
        }
        const float amax = q4k_tc_block_max(it, sm, m);
        const int   expo = SPLIT ? q4k_tc_f16_expo(amax) : q4k_f16_expo(amax);
        const float rsc  = q4k_pow2(-expo);
        if (tid == 0) {
            a.inv_wr[rl] = q4k_pow2(expo);
        }
        for (int k = tid; k < n; k += NT) {
            const float v = (float) qs[k] * sc[k >> 7] * (expo != 0 ? rsc : 1.0f);
            if constexpr (SPLIT) {
                q4k_tc_split_f16(v, dst[k], dst_lo[k]);
            } else {
                dst[k] = q4_f32_to_f16(v);
            }
        }
        for (int k = n + tid; k < ldk; k += NT) {
            dst[k] = 0;
            if constexpr (SPLIT) {
                dst_lo[k] = 0;
            }
        }
        return;
    }

    if constexpr (TYPE == q4::T_BF16) {
        const uint16_t * src = reinterpret_cast<const uint16_t *>(row);
        if (n <= 8192 && (n & 3) == 0) {
            float rv[32];
            float m  = 0.0f;
            int   ni = 0;
            for (int k = tid * 4; k < n; k += NT * 4) {
                const float v0 = q4_as_f32((uint32_t) src[k + 0] << 16);
                const float v1 = q4_as_f32((uint32_t) src[k + 1] << 16);
                const float v2 = q4_as_f32((uint32_t) src[k + 2] << 16);
                const float v3 = q4_as_f32((uint32_t) src[k + 3] << 16);
                rv[ni + 0]     = v0;
                rv[ni + 1]     = v1;
                rv[ni + 2]     = v2;
                rv[ni + 3]     = v3;
                m = q4_max(m, q4_max(q4_max(q4_fabsf(v0), q4_fabsf(v1)), q4_max(q4_fabsf(v2), q4_fabsf(v3))));
                ni += 4;
            }
            const float amax = q4k_tc_block_max(it, sm, m);
            const int   expo = SPLIT ? q4k_tc_f16_expo(amax) : q4k_f16_expo(amax);
            const float sc   = q4k_pow2(-expo);
            if (tid == 0) {
                a.inv_wr[rl] = q4k_pow2(expo);
            }
            int idx = 0;
            for (int k = tid * 4; k < n; k += NT * 4) {
                const float v0 = expo != 0 ? rv[idx + 0] * sc : rv[idx + 0];
                const float v1 = expo != 0 ? rv[idx + 1] * sc : rv[idx + 1];
                const float v2 = expo != 0 ? rv[idx + 2] * sc : rv[idx + 2];
                const float v3 = expo != 0 ? rv[idx + 3] * sc : rv[idx + 3];
                if constexpr (SPLIT) {
                    q4k_tc_split_f16(v0, dst[k + 0], dst_lo[k + 0]);
                    q4k_tc_split_f16(v1, dst[k + 1], dst_lo[k + 1]);
                    q4k_tc_split_f16(v2, dst[k + 2], dst_lo[k + 2]);
                    q4k_tc_split_f16(v3, dst[k + 3], dst_lo[k + 3]);
                } else {
                    dst[k + 0] = q4_f32_to_f16(v0);
                    dst[k + 1] = q4_f32_to_f16(v1);
                    dst[k + 2] = q4_f32_to_f16(v2);
                    dst[k + 3] = q4_f32_to_f16(v3);
                }
                idx += 4;
            }
            for (int k = n + tid; k < ldk; k += NT) {
                dst[k] = 0;
                if constexpr (SPLIT) {
                    dst_lo[k] = 0;
                }
            }
            return;
        }
    }

    if constexpr (TYPE == q4::T_F32) {
        const float * src = reinterpret_cast<const float *>(row);
        if (n <= 8192 && (n & 3) == 0) {
            const bool a16 = (((uintptr_t) src & 15u) == 0u);
            float      rv[32];
            float      m  = 0.0f;
            int        ni = 0;
            for (int k = tid * 4; k < n; k += NT * 4) {
                float v0, v1, v2, v3;
                if (a16) {
                    const q4f_w4 u = q4f_ld16(src + k);
                    v0             = q4_as_f32(u.v[0]);
                    v1             = q4_as_f32(u.v[1]);
                    v2             = q4_as_f32(u.v[2]);
                    v3             = q4_as_f32(u.v[3]);
                } else {
                    v0 = src[k + 0];
                    v1 = src[k + 1];
                    v2 = src[k + 2];
                    v3 = src[k + 3];
                }
                rv[ni + 0] = v0;
                rv[ni + 1] = v1;
                rv[ni + 2] = v2;
                rv[ni + 3] = v3;
                m = q4_max(m, q4_max(q4_max(q4_fabsf(v0), q4_fabsf(v1)), q4_max(q4_fabsf(v2), q4_fabsf(v3))));
                ni += 4;
            }
            const float amax = q4k_tc_block_max(it, sm, m);
            const int   expo = SPLIT ? q4k_tc_f16_expo(amax) : q4k_f16_expo(amax);
            const float sc   = q4k_pow2(-expo);
            if (tid == 0) {
                a.inv_wr[rl] = q4k_pow2(expo);
            }
            int idx = 0;
            for (int k = tid * 4; k < n; k += NT * 4) {
                const float v0 = expo != 0 ? rv[idx + 0] * sc : rv[idx + 0];
                const float v1 = expo != 0 ? rv[idx + 1] * sc : rv[idx + 1];
                const float v2 = expo != 0 ? rv[idx + 2] * sc : rv[idx + 2];
                const float v3 = expo != 0 ? rv[idx + 3] * sc : rv[idx + 3];
                if constexpr (SPLIT) {
                    q4k_tc_split_f16(v0, dst[k + 0], dst_lo[k + 0]);
                    q4k_tc_split_f16(v1, dst[k + 1], dst_lo[k + 1]);
                    q4k_tc_split_f16(v2, dst[k + 2], dst_lo[k + 2]);
                    q4k_tc_split_f16(v3, dst[k + 3], dst_lo[k + 3]);
                } else {
                    dst[k + 0] = q4_f32_to_f16(v0);
                    dst[k + 1] = q4_f32_to_f16(v1);
                    dst[k + 2] = q4_f32_to_f16(v2);
                    dst[k + 3] = q4_f32_to_f16(v3);
                }
                idx += 4;
            }
            for (int k = n + tid; k < ldk; k += NT) {
                dst[k] = 0;
                if constexpr (SPLIT) {
                    dst_lo[k] = 0;
                }
            }
            return;
        }
    }

    if constexpr (TYPE != q4::T_I8G128) {
    using D = q4d<TYPE>;
    float m = 0.0f;
    if constexpr (D::QK == 1) {
        for (int k = tid; k < n; k += NT) {
            float v[1];
            D::template run<1>(row + (uint64_t) k * D::BYTES, 0, v);
            m = q4_max(m, q4_fabsf(v[0]));
        }
    } else {
        for (int k = tid * 32; k < n; k += NT * 32) {
            float v[32];
            D::template run<32>(row + (uint64_t) (k / D::QK) * D::BYTES, k % D::QK, v);
            for (int j = 0; j < 32; ++j) {
                m = q4_max(m, q4_fabsf(v[j]));
            }
        }
    }
    const float amax = q4k_tc_block_max(it, sm, m);
    const int   expo = SPLIT ? q4k_tc_f16_expo(amax) : q4k_f16_expo(amax);
    const float sc   = q4k_pow2(-expo);
    if (tid == 0) {
        a.inv_wr[rl] = q4k_pow2(expo);
    }
    if constexpr (D::QK == 1) {
        for (int k = tid; k < n; k += NT) {
            float v[1];
            D::template run<1>(row + (uint64_t) k * D::BYTES, 0, v);
            const float vs = expo != 0 ? v[0] * sc : v[0];
            if constexpr (SPLIT) {
                q4k_tc_split_f16(vs, dst[k], dst_lo[k]);
            } else {
                dst[k] = q4_f32_to_f16(vs);
            }
        }
    } else {
        for (int k = tid * 32; k < n; k += NT * 32) {
            float v[32];
            D::template run<32>(row + (uint64_t) (k / D::QK) * D::BYTES, k % D::QK, v);
            for (int j = 0; j < 32; ++j) {
                const float vs = expo != 0 ? v[j] * sc : v[j];
                if constexpr (SPLIT) {
                    q4k_tc_split_f16(vs, dst[k + j], dst_lo[k + j]);
                } else {
                    dst[k + j] = q4_f32_to_f16(vs);
                }
            }
        }
    }
    for (int k = n + tid; k < ldk; k += NT) {
        dst[k] = 0;
        if constexpr (SPLIT) {
            dst_lo[k] = 0;
        }
    }
    }
}

// ----------------------------------------------------------------------------------------------------------------
// Stage 3a: FP22 (hi+lo F16 split, 3-pass WMMA) GEMM
// Computes Y[t, row_off + r] = epilogue((W_hi*X_hi + (W_hi*X_lo + W_lo*X_hi)/2048) * inv_wr[r] * inv_cs[t])

struct q4a_tc_gemm {
    q4a_mm           mm;
    const uint16_t * w16;
    const uint16_t * w16_lo;
    const uint16_t * x16;
    const uint16_t * x16_lo;
    const float *    inv_wr;
    const float *    inv_cs;
    int32_t          row_off;
    int32_t          n_rows;
    int32_t          ldk;
    int32_t          is_f8;
    int32_t          swz;  // L2 CTA swizzle width (0: backend default)
};

template <int BM, int BN>
constexpr size_t q4k_tc_hgemm_lds() {
    return (size_t) 2 * (size_t) (BM + BN) * (size_t) Q4_TC_STR * sizeof(uint16_t);
}

// Ampere+ (sm_80+) cp.async + ldmatrix 1-pass F16 kernel uses BK = 32 (not Volta's padded stride 40),
// cutting SMEM from 40/30/20 KiB to 32/24/16 KiB and raising occupancy from 2 to 3 CTAs/SM on 100 KiB SMs.
template <int BM, int BN>
constexpr size_t q4k_tc_ampere_lds() {
    return (size_t) 2 * (size_t) (BM + BN) * (size_t) Q4_TC_BK * sizeof(uint16_t);
}

template <int BM, int BN>
constexpr size_t q4k_tc_hgemm_x22_lds() {
    const size_t ab = (size_t) (BM + 2 * BN) * (size_t) Q4_TC_STR * sizeof(uint16_t);
    const size_t wb = (size_t) 8 * 16u * 17u * sizeof(float);
    return ab > wb ? ab : wb;
}

template <int BM, int BN>
constexpr size_t q4k_tc_hgemm_1p_lds() {
    const size_t ab = (size_t) (BM + BN) * (size_t) Q4_TC_STR * sizeof(uint16_t);
    const size_t wb = (size_t) 8 * 16u * 17u * sizeof(float);
    return ab > wb ? ab : wb;
}

template <int BM, int BN>
constexpr size_t q4k_tc_hgemm_amd_lds() {
    return (size_t) (BM + BN) * (size_t) Q4_TC_AMD_BK * sizeof(uint16_t);
}

// Group adjacent weight tiles across the token grid for L2 reuse (swz=0 keeps the v1.2.6 4-tile swizzle).
template <int BM, int BN>
Q4_DEV void q4k_tc_fp22_origin(const q4_item & it, const q4a_tc_gemm & a, int & r0, int & t0) {
    r0 = it.bx() * BM;
    t0 = it.by() * BN;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    const int nr = (a.n_rows + BM - 1) / BM;
    const int nt = (a.mm.T + BN - 1) / BN;
    if (a.swz <= 0) {
        if (nr % 4 == 0) {
            const int64_t idx = (int64_t) it.by() * nr + it.bx();
            r0 = (int) (idx / (4 * (int64_t) nt) * 4 + idx % 4) * BM;
            t0 = (int) (idx / 4 % nt) * BN;
        }
    } else if (nr > 1 && nt > 1) {
        const int     g        = a.swz < nr ? a.swz : nr;
        const int64_t idx      = (int64_t) it.by() * nr + it.bx();
        const int64_t strip_sz = (int64_t) g * nt;
        const int     strip    = (int) (idx / strip_sz);
        const int     rem      = (int) (idx - (int64_t) strip * strip_sz);
        const int     bx_base  = strip * g;
        const int     w_strip  = (nr - bx_base < g) ? (nr - bx_base) : g;
        r0 = (bx_base + (rem % w_strip)) * BM;
        t0 = (rem / w_strip) * BN;
    }
#else
    (void) a;
#endif
}

#if defined(Q4_GPU_CUDA) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
// Stage a row-major panel in 16-byte transactions. Rotating the K vector by
// the row index spreads each ldmatrix group of eight rows over all 32 banks.
template <int BK>
Q4_DEV int q4k_tc_panel_index(int row, int k) {
    return row * BK + (k ^ (((row / (64 / BK)) & (BK / 8 - 1)) * 8));
}

template <int ROWS, int BK, bool MIX = false>
Q4_DEV void q4k_tc_stage(uint16_t * sm, const uint16_t * src, int row0, int rows, int ldk, int k, int tid) {
    Q4_UNROLL
    for (int v = tid; v < ROWS * BK / 8; v += Q4_TC_NT) {
        const int row = v / (BK / 8);
        const int col = (v % (BK / 8)) * 8;
        // In the fused mixer four adjacent eight-row fragments are the four
        // streams at the same embedding offset. One warp reduces them in registers.
        const int source_row = MIX ? row0 + (row / 32) * 8 + row % 8 + ((row / 8) % 4) * (rows / 4) : row0 + row;
        const bool valid = source_row < rows && k < ldk;
        const uint16_t * p = valid ? src + (int64_t) source_row * ldk + k + col : src;
        const unsigned addr = (unsigned) __cvta_generic_to_shared(sm + q4k_tc_panel_index<BK>(row, col));
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" :: "r"(addr), "l"(p), "r"(valid ? 16 : 0) : "memory");
    }
}

struct q4k_tc_frag_a { unsigned v[4]; };
struct q4k_tc_frag_b { unsigned v[2]; };

Q4_DEV q4k_tc_frag_a q4k_tc_load_a(const uint16_t * p) {
    q4k_tc_frag_a a;
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(a.v[0]), "=r"(a.v[1]), "=r"(a.v[2]), "=r"(a.v[3])
                 : "r"((unsigned) __cvta_generic_to_shared(p)));
    return a;
}

Q4_DEV q4k_tc_frag_b q4k_tc_load_b(const uint16_t * p) {
    q4k_tc_frag_b b;
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];"
                 : "=r"(b.v[0]), "=r"(b.v[1]) : "r"((unsigned) __cvta_generic_to_shared(p)));
    return b;
}

Q4_DEV void q4k_tc_dot(const q4k_tc_frag_a & a, const q4k_tc_frag_b & b, float (&c)[4]) {
    asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a.v[0]), "r"(a.v[1]), "r"(a.v[2]), "r"(a.v[3]), "r"(b.v[0]), "r"(b.v[1]));
}

// The MMA rows are tokens, so register pairs in each lane cover adjacent
// output channels. The epilogue can write directly from the accumulators.
template <int BM, int BN, bool MIX = false>
Q4_DEV void q4k_tc_ampere(const q4_item & it, unsigned char * lds, const q4a_tc_gemm & a,
                             const float * xn = nullptr, int ldx = 0) {
    constexpr int BK = 32;
    constexpr int PANEL = BK * (BN + BM);
    constexpr int STAGES = 2;
    constexpr int MT = BN / (2 * 16);
    constexpr int MR = BM / (4 * 8);
    const int warp = q4_warp_id(it);
    const int lane = q4_lane(it);
    const int rt = (warp / 4) * MT * 16;
    const int rr = (warp % 4) * MR * 8;
    int r0, t0;
    if constexpr (MIX) {
        t0 = it.by() * BN;
        r0 = it.bx() * (BM / 4);
    } else {
        q4k_tc_fp22_origin<BM, BN>(it, a, r0, t0);
    }
    float hi[MT][MR][4] = {};
    auto stage = [&](int step, int k) {
        uint16_t * x = reinterpret_cast<uint16_t *>(lds) + (step % STAGES) * PANEL;
        uint16_t * w = x + BN * BK;
        q4k_tc_stage<BN, BK>(x, a.x16, t0, a.mm.T, a.ldk, k, it.tid());
        q4k_tc_stage<BM, BK, MIX>(w, a.w16, r0, a.n_rows, a.ldk, k, it.tid());
        asm volatile("cp.async.commit_group;" ::: "memory");
    };
    stage(0, 0);
    for (int k = 0, step = 0; k < a.ldk; k += BK, ++step) {
        asm volatile("cp.async.wait_group 0;" ::: "memory");
        q4_sync(it);
        if (k + BK < a.ldk) {
            stage(step + 1, k + BK);
        }
        const uint16_t * x = reinterpret_cast<const uint16_t *>(lds) + (step % STAGES) * PANEL;
        const uint16_t * w = x + BN * BK;
        Q4_UNROLL
        for (int ks = 0; ks < BK; ks += 16) {
            q4k_tc_frag_b bh[MR];
            Q4_UNROLL
            for (int j = 0; j < MR; ++j) {
                const int idx = q4k_tc_panel_index<BK>(rr + j * 8 + (lane & 7), ks + ((lane >> 3) & 1) * 8);
                bh[j] = q4k_tc_load_b(w + idx);
            }
            Q4_UNROLL
            for (int i = 0; i < MT; ++i) {
                const int idx = q4k_tc_panel_index<BK>(rt + i * 16 + (lane & 15), ks + (lane >> 4) * 8);
                const auto ah = q4k_tc_load_a(x + idx);
                Q4_UNROLL
                for (int j = 0; j < MR; ++j) {
                    q4k_tc_dot(ah, bh[j], hi[i][j]);
                }
            }
        }
    }
    if constexpr (MIX) {
        static_assert(BM == 128, "four single-pass stream fragments per warp");
        Q4_UNROLL
        for (int i = 0; i < MT; ++i) {
            Q4_UNROLL
            for (int e = 0; e < 4; ++e) {
                const int t = t0 + rt + 16 * i + (lane >> 2) + (e / 2) * 8;
                if (t >= a.mm.T) {
                    continue;
                }
                const int c = r0 + (warp % 4) * 8 + (lane & 3) * 2 + e % 2;
                float sum = 0.0f;
                Q4_UNROLL
                for (int j = 0; j < 4; ++j) {
                    const int r = c + j * (a.n_rows / 4);
                    const float gate = hi[i][j][e] * a.inv_wr[r] * a.inv_cs[t] * a.mm.alpha;
                    sum += xn[(int64_t) t * ldx + r] * q4x_sigmoid(gate);
                }
                a.mm.y[(int64_t) t * a.mm.ldy + c] = sum * 0.25f;
            }
        }
    } else {
        Q4_UNROLL
        for (int i = 0; i < MT; ++i) {
            Q4_UNROLL
            for (int j = 0; j < MR; ++j) {
                Q4_UNROLL
                for (int e = 0; e < 4; ++e) {
                    const int t = t0 + rt + 16 * i + (lane >> 2) + (e / 2) * 8;
                    const int r = r0 + rr + 8 * j + (lane & 3) * 2 + e % 2;
                    if (t < a.mm.T && r < a.n_rows) {
                        const float v = hi[i][j][e];
                        q4k_tc_store(a.mm, a.row_off + r, t, v * (a.inv_wr[r] * a.inv_cs[t]), a.is_f8 != 0);
                    }
                }
            }
        }
    }
}
#endif

#if defined(Q4_GPU_CUDA) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
// The large prompt FP22 products use 16 warps per block. Each warp retains two
// token fragments and four output fragments in FP32 registers. Boundary tiles
// (n_rows or T not divisible by 128) zero-fill via cp.async src-size.
Q4_DEV void q4k_tc_ampere_fp22(const q4_item & it, uint16_t * sm, const q4a_tc_gemm & a) {
    constexpr int BK = 16, tile = 128, panel = tile * BK;
    const int warp = q4_warp_id(it), lane = q4_lane(it);
    const int rt = (warp / 4) * 32, rr = (warp % 4) * 32;
    int r0, t0;
    q4k_tc_fp22_origin<tile, tile>(it, a, r0, t0);
    float hi[2][4][4] = {}, lo[2][4][4] = {};
    auto stage = [&](int step, int k) {
        uint16_t * base = sm + (step & 1) * 4 * panel;
        if (it.tid() < 256) {
            const int row = it.tid() / 2, col = (it.tid() % 2) * 8;
            const int ix = q4k_tc_panel_index<BK>(row, col);
            const bool x_ok = (t0 + row) < a.mm.T && (k + col) < a.ldk;
            const bool w_ok = (r0 + row) < a.n_rows && (k + col) < a.ldk;
            const int64_t xo = x_ok ? (int64_t) (t0 + row) * a.ldk + k + col : 0;
            const int64_t wo = w_ok ? (int64_t) (r0 + row) * a.ldk + k + col : 0;
            auto copy = [](uint16_t * dst, const uint16_t * src, bool ok) {
                asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::
                             "r"((unsigned) __cvta_generic_to_shared(dst)), "l"(src), "r"(ok ? 16 : 0) : "memory");
            };
            copy(base + ix, a.x16 + xo, x_ok);
            copy(base + panel + ix, a.w16 + wo, w_ok);
            copy(base + 2 * panel + ix, a.x16_lo + xo, x_ok);
            copy(base + 3 * panel + ix, a.w16_lo + wo, w_ok);
        }
        asm volatile("cp.async.commit_group;" ::: "memory");
    };
    stage(0, 0);
    for (int k = 0, step = 0; k < a.ldk; k += BK, ++step) {
        asm volatile("cp.async.wait_group 0;" ::: "memory");
        q4_sync(it);
        if (k + BK < a.ldk) {
            stage(step + 1, k + BK);
        }
        const uint16_t * x = sm + (step & 1) * 4 * panel;
        const uint16_t * w = x + panel;
        q4k_tc_frag_b wh[4], wl[4];
        Q4_UNROLL
        for (int j = 0; j < 4; ++j) {
            const int ix = q4k_tc_panel_index<BK>(rr + j * 8 + (lane & 7), ((lane / 8) & 1) * 8);
            wh[j] = q4k_tc_load_b(w + ix);
            wl[j] = q4k_tc_load_b(w + 2 * panel + ix);
        }
        Q4_UNROLL
        for (int i = 0; i < 2; ++i) {
            const int ix = q4k_tc_panel_index<BK>(rt + i * 16 + (lane & 15), (lane / 16) * 8);
            const auto xh = q4k_tc_load_a(x + ix);
            const auto xl = q4k_tc_load_a(x + 2 * panel + ix);
            Q4_UNROLL
            for (int j = 0; j < 4; ++j) {
                q4k_tc_dot(xh, wh[j], hi[i][j]);
                q4k_tc_dot(xl, wh[j], lo[i][j]);
                q4k_tc_dot(xh, wl[j], lo[i][j]);
            }
        }
    }
    Q4_UNROLL
    for (int i = 0; i < 2; ++i) {
        Q4_UNROLL
        for (int j = 0; j < 4; ++j) {
            Q4_UNROLL
            for (int e = 0; e < 4; ++e) {
                const int t = t0 + rt + i * 16 + lane / 4 + (e / 2) * 8;
                const int r = r0 + rr + j * 8 + (lane & 3) * 2 + e % 2;
                if (t < a.mm.T && r < a.n_rows) {
                    const float v = (hi[i][j][e] + lo[i][j][e] * (1.0f / 2048.0f)) * (a.inv_wr[r] * a.inv_cs[t]);
                    q4k_tc_store(a.mm, a.row_off + r, t, v, a.is_f8 != 0);
                }
            }
        }
    }
}

Q4_DEV uint32_t q4k_tc_half2_bits(__half2 v) {
    const __half2_raw raw = v;
    return (uint32_t) raw.x | ((uint32_t) raw.y << 16);
}

// A block handles 32 tokens and 128 output rows. The first block also
// computes the four inject rows, using the same activation fragments.
template <bool SCALED>
Q4_DEV bool q4k_tc_hc_down_tile(const q4_item & it, uint16_t * sm, const q4a_tc_gemm & a, const float * scale) {
    constexpr int BK = 64, BN = 32, BM = 128;
    constexpr int panel = (BN + BM + 8) * BK;
    const int lane = q4_lane(it), warp = q4_warp_id(it);
    const int t0 = it.by() * BN, r0 = it.bx() * BM;
    const int rt = (warp / 8) * 16, rr = (warp % 8) * 16;
    __half2 peak = __float2half2_rn(0.0f);
    float acc[3][4] = {};
    auto stage = [&](int step, int k) {
        uint16_t * x = sm + (step & 1) * panel;
        uint16_t * w = x + BN * BK;
        if (it.tid() < 256) {
            q4k_tc_stage<BM, BK>(w, a.w16, r0, a.n_rows, a.ldk, k, it.tid());
            if (r0 == 0) {
                q4k_tc_stage<8, BK>(w + BM * BK, a.w16, 256, a.n_rows, a.ldk, k, it.tid());
            }
        }
        asm volatile("cp.async.commit_group;" ::: "memory");
        const int row = it.tid() / (BK / 4), off = it.tid() % (BK / 4) * 4;
        float4 v = {};
        if (t0 + row < a.mm.T) {
            v = *reinterpret_cast<const float4 *>(a.mm.x + (int64_t) (t0 + row) * a.mm.ldx + k + off);
        }
        if constexpr (SCALED) {
            const float s = scale[row];
            v = make_float4(v.x * s, v.y * s, v.z * s, v.w * s);
        }
        const __half2 lo = __floats2half2_rn(v.x, v.y), hi = __floats2half2_rn(v.z, v.w);
        if constexpr (!SCALED) {
            peak = __hmax2(peak, __habs2(lo));
            peak = __hmax2(peak, __habs2(hi));
        }
        *reinterpret_cast<uint2 *>(x + q4k_tc_panel_index<BK>(row, off)) =
            make_uint2(q4k_tc_half2_bits(lo), q4k_tc_half2_bits(hi));
    };
    stage(0, 0);
    for (int k = 0, step = 0; k < a.ldk; k += BK, ++step) {
        asm volatile("cp.async.wait_group 0;" ::: "memory");
        q4_sync(it);
        if (k + BK < a.ldk) {
            stage(step + 1, k + BK);
        }
        const uint16_t * x = sm + (step & 1) * panel;
        const uint16_t * w = x + BN * BK;
        Q4_UNROLL
        for (int ks = 0; ks < BK; ks += 16) {
            const auto af = q4k_tc_load_a(x + q4k_tc_panel_index<BK>(rt + (lane & 15), ks + (lane / 16) * 8));
            Q4_UNROLL
            for (int j = 0; j < 3; ++j) {
                if (j < 2 || (r0 == 0 && warp % 8 == 0)) {
                    const int row = (j < 2 ? rr + 8 * j : BM) + (lane & 7);
                    const auto bf = q4k_tc_load_b(w + q4k_tc_panel_index<BK>(row, ks + ((lane / 8) & 1) * 8));
                    q4k_tc_dot(af, bf, acc[j]);
                }
            }
        }
    }
    if constexpr (!SCALED) {
        const unsigned bits = q4k_tc_half2_bits(peak);
        if (__syncthreads_or((bits & 0x7fff) >= 0x7400 || (bits >> 16) >= 0x7400)) {
            return false;
        }
    }
    Q4_UNROLL
    for (int j = 0; j < 3; ++j) {
        if (j < 2 || (r0 == 0 && warp % 8 == 0)) {
            Q4_UNROLL
            for (int e = 0; e < 4; ++e) {
                const int tr = rt + lane / 4 + 8 * (e / 2);
                const int r = (j < 2 ? r0 + rr + j * 8 : 256) + 2 * (lane % 4) + e % 2;
                if (r < a.n_rows && t0 + tr < a.mm.T) {
                    float v = acc[j][e] * a.inv_wr[r];
                    if constexpr (SCALED) {
                        v *= 1.0f / scale[tr];
                    }
                    q4k_tc_store(a.mm, r, t0 + tr, v, false);
                }
            }
        }
    }
    return true;
}

Q4_DEV void q4k_tc_hc_down(const q4_item & it, uint16_t * sm, const q4a_tc_gemm & a) {
    if (q4k_tc_hc_down_tile<false>(it, sm, a, nullptr)) {
        return;
    }
    // A half rounded to 2^14 is enough to request the guarded path. Only
    // this tile repeats, using the regular GEMM's power of two per token.
    float * scale = reinterpret_cast<float *>(sm + 2 * (128 + 32 + 8) * 64);
    for (int tr = q4_warp_id(it); tr < 32; tr += 16) {
        const int t = it.by() * 32 + tr;
        float m = 0.0f;
        if (t < a.mm.T) {
            const float * row = a.mm.x + (int64_t) t * a.mm.ldx;
            for (int k = q4_lane(it); k < a.ldk; k += 32) {
                m = fmaxf(m, fabsf(row[k]));
            }
        }
        Q4_UNROLL
        for (int d = 16; d > 0; d /= 2) {
            m = fmaxf(m, __shfl_down_sync(0xffffffff, m, d));
        }
        if (q4_lane(it) == 0) {
            scale[tr] = q4k_pow2(-q4k_f16_expo(m));
        }
    }
    q4_sync(it);
    q4k_tc_hc_down_tile<true>(it, sm, a, scale);
}
#endif

template <int BM, int BN>
Q4_DEV void q4k_tc_hgemm_fp22(const q4_item & it, unsigned char * lds, const q4a_tc_gemm & a) {
#if defined(Q4_GPU_CUDA) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    static_assert(BM == 64 || BM == 128, "q4k_tc_hgemm_fp22: BM is 64 or 128");
    static_assert(BN == 64 || BN == 128, "q4k_tc_hgemm_fp22: BN is 64 or 128");
    namespace wm          = nvcuda::wmma;
    constexpr int WM      = (BM == 128 && BN == 128) ? 2 : 4;
    constexpr int WN      = 8 / WM;
    constexpr int M_FRAGS = BM / (WM * 16);
    constexpr int N_FRAGS = BN / (WN * 16);
    constexpr int A_VEC   = BM / 64;
    constexpr int B_VEC   = BN / 64;

    const int tid   = it.tid();
    const int wrp   = q4_warp_id(it);
    const int lane  = q4_lane(it);
    int r0, t0;
    q4k_tc_fp22_origin<BM, BN>(it, a, r0, t0);
    const int ldk   = a.ldk;
    const int r_vec = tid >> 2;
    const int k_vec = (tid & 3) * 8;

    uint16_t * smAh = reinterpret_cast<uint16_t *>(lds);
    uint16_t * smAl = smAh + (size_t) BM * Q4_TC_STR;
    uint16_t * smBh = smAl + (size_t) BM * Q4_TC_STR;
    uint16_t * smBl = smBh + (size_t) BN * Q4_TC_STR;

    wm::fragment<wm::accumulator, 16, 16, 16, float> acc_hi[M_FRAGS][N_FRAGS];
    wm::fragment<wm::accumulator, 16, 16, 16, float> acc_lo[M_FRAGS][N_FRAGS];
    Q4_UNROLL
    for (int mi = 0; mi < M_FRAGS; ++mi) {
        Q4_UNROLL
        for (int ni = 0; ni < N_FRAGS; ++ni) {
            wm::fill_fragment(acc_hi[mi][ni], 0.0f);
            wm::fill_fragment(acc_lo[mi][ni], 0.0f);
        }
    }

    const uint4 zero4  = make_uint4(0u, 0u, 0u, 0u);
    const int   warp_m = wrp / WN;
    const int   warp_n = wrp % WN;
    const int   r_warp = warp_m * (M_FRAGS * 16);
    const int   c_warp = warp_n * (N_FRAGS * 16);

    uint4 vah[A_VEC], val[A_VEC], vbh[B_VEC], vbl[B_VEC];

    // Prologue: load k0 = 0
    if (ldk > 0) {
        Q4_UNROLL
        for (int i = 0; i < A_VEC; ++i) {
            const int rl = r_vec + i * 64;
            const int rg = r0 + rl;
            const bool ok = rg < a.n_rows;
            *reinterpret_cast<uint4 *>(smAh + (size_t) rl * Q4_TC_STR + k_vec) =
                ok ? *reinterpret_cast<const uint4 *>(a.w16 + (int64_t) rg * ldk + k_vec) : zero4;
            *reinterpret_cast<uint4 *>(smAl + (size_t) rl * Q4_TC_STR + k_vec) =
                ok ? *reinterpret_cast<const uint4 *>(a.w16_lo + (int64_t) rg * ldk + k_vec) : zero4;
        }
        Q4_UNROLL
        for (int i = 0; i < B_VEC; ++i) {
            const int cl = r_vec + i * 64;
            const int tg = t0 + cl;
            const bool ok = tg < a.mm.T;
            *reinterpret_cast<uint4 *>(smBh + (size_t) cl * Q4_TC_STR + k_vec) =
                ok ? *reinterpret_cast<const uint4 *>(a.x16 + (int64_t) tg * ldk + k_vec) : zero4;
            *reinterpret_cast<uint4 *>(smBl + (size_t) cl * Q4_TC_STR + k_vec) =
                ok ? *reinterpret_cast<const uint4 *>(a.x16_lo + (int64_t) tg * ldk + k_vec) : zero4;
        }
        q4_sync(it);
    }

    for (int k0 = 0; k0 < ldk; k0 += Q4_TC_BK) {
        const int kn = k0 + Q4_TC_BK;
        if (kn < ldk) {
            Q4_UNROLL
            for (int i = 0; i < A_VEC; ++i) {
                const int  rg = r0 + r_vec + i * 64;
                const bool ok = rg < a.n_rows;
                vah[i] = ok ? *reinterpret_cast<const uint4 *>(a.w16 + (int64_t) rg * ldk + kn + k_vec) : zero4;
                val[i] = ok ? *reinterpret_cast<const uint4 *>(a.w16_lo + (int64_t) rg * ldk + kn + k_vec) : zero4;
            }
            Q4_UNROLL
            for (int i = 0; i < B_VEC; ++i) {
                const int  tg = t0 + r_vec + i * 64;
                const bool ok = tg < a.mm.T;
                vbh[i] = ok ? *reinterpret_cast<const uint4 *>(a.x16 + (int64_t) tg * ldk + kn + k_vec) : zero4;
                vbl[i] = ok ? *reinterpret_cast<const uint4 *>(a.x16_lo + (int64_t) tg * ldk + kn + k_vec) : zero4;
            }
        }

        Q4_UNROLL
        for (int ks = 0; ks < Q4_TC_BK; ks += 16) {
            wm::fragment<wm::matrix_a, 16, 16, 16, __half, wm::row_major> afh[M_FRAGS];
            wm::fragment<wm::matrix_b, 16, 16, 16, __half, wm::col_major> bfh[N_FRAGS];
            Q4_UNROLL
            for (int mi = 0; mi < M_FRAGS; ++mi) {
                wm::load_matrix_sync(
                    afh[mi], reinterpret_cast<const __half *>(smAh + (size_t) (r_warp + mi * 16) * Q4_TC_STR + ks),
                    Q4_TC_STR);
            }
            Q4_UNROLL
            for (int ni = 0; ni < N_FRAGS; ++ni) {
                wm::load_matrix_sync(
                    bfh[ni], reinterpret_cast<const __half *>(smBh + (size_t) (c_warp + ni * 16) * Q4_TC_STR + ks),
                    Q4_TC_STR);
            }
            Q4_UNROLL
            for (int mi = 0; mi < M_FRAGS; ++mi) {
                Q4_UNROLL
                for (int ni = 0; ni < N_FRAGS; ++ni) {
                    wm::mma_sync(acc_hi[mi][ni], afh[mi], bfh[ni], acc_hi[mi][ni]);
                }
            }
            {
                wm::fragment<wm::matrix_b, 16, 16, 16, __half, wm::col_major> bfl[N_FRAGS];
                Q4_UNROLL
                for (int ni = 0; ni < N_FRAGS; ++ni) {
                    wm::load_matrix_sync(
                        bfl[ni], reinterpret_cast<const __half *>(smBl + (size_t) (c_warp + ni * 16) * Q4_TC_STR + ks),
                        Q4_TC_STR);
                }
                Q4_UNROLL
                for (int mi = 0; mi < M_FRAGS; ++mi) {
                    Q4_UNROLL
                    for (int ni = 0; ni < N_FRAGS; ++ni) {
                        wm::mma_sync(acc_lo[mi][ni], afh[mi], bfl[ni], acc_lo[mi][ni]);
                    }
                }
            }
            {
                wm::fragment<wm::matrix_a, 16, 16, 16, __half, wm::row_major> afl[M_FRAGS];
                Q4_UNROLL
                for (int mi = 0; mi < M_FRAGS; ++mi) {
                    wm::load_matrix_sync(
                        afl[mi], reinterpret_cast<const __half *>(smAl + (size_t) (r_warp + mi * 16) * Q4_TC_STR + ks),
                        Q4_TC_STR);
                }
                Q4_UNROLL
                for (int mi = 0; mi < M_FRAGS; ++mi) {
                    Q4_UNROLL
                    for (int ni = 0; ni < N_FRAGS; ++ni) {
                        wm::mma_sync(acc_lo[mi][ni], afl[mi], bfh[ni], acc_lo[mi][ni]);
                    }
                }
            }
        }
        q4_sync(it);

        if (kn < ldk) {
            Q4_UNROLL
            for (int i = 0; i < A_VEC; ++i) {
                const int rl = r_vec + i * 64;
                *reinterpret_cast<uint4 *>(smAh + (size_t) rl * Q4_TC_STR + k_vec) = vah[i];
                *reinterpret_cast<uint4 *>(smAl + (size_t) rl * Q4_TC_STR + k_vec) = val[i];
            }
            Q4_UNROLL
            for (int i = 0; i < B_VEC; ++i) {
                const int cl = r_vec + i * 64;
                if (cl < BN) {
                    *reinterpret_cast<uint4 *>(smBh + (size_t) cl * Q4_TC_STR + k_vec) = vbh[i];
                    *reinterpret_cast<uint4 *>(smBl + (size_t) cl * Q4_TC_STR + k_vec) = vbl[i];
                }
            }
            q4_sync(it);
        }
    }

    float *    wbuf  = reinterpret_cast<float *>(lds) + (size_t) wrp * 256;
    const bool is_f8 = a.is_f8 != 0;
    Q4_UNROLL
    for (int mi = 0; mi < M_FRAGS; ++mi) {
        Q4_UNROLL
        for (int ni = 0; ni < N_FRAGS; ++ni) {
            Q4_UNROLL
            for (int t = 0; t < acc_hi[mi][ni].num_elements; ++t) {
                acc_hi[mi][ni].x[t] = acc_hi[mi][ni].x[t] + acc_lo[mi][ni].x[t] * (1.0f / 2048.0f);
            }
            wm::store_matrix_sync(wbuf, acc_hi[mi][ni], 16, wm::mem_col_major);
            const int rb = r0 + r_warp + mi * 16;
            const int tb = t0 + c_warp + ni * 16;
            Q4_UNROLL
            for (int k = 0; k < 8; ++k) {
                const int o  = k * 32 + lane;
                const int rl = rb + (o & 15);
                const int t  = tb + (o >> 4);
                if (rl < a.n_rows && t < a.mm.T) {
                    const float v = wbuf[o] * (a.inv_wr[rl] * a.inv_cs[t]);
                    q4k_tc_store(a.mm, a.row_off + rl, t, v, is_f8);
                }
            }
            __syncwarp();
        }
    }
#elif defined(Q4_MMA_AMD_WMMA)
    static_assert(BM == 64 || BM == 128, "q4k_tc_hgemm_fp22: BM is 64 or 128");
    static_assert(BN == 64 || BN == 128, "q4k_tc_hgemm_fp22: BN is 64 or 128");
    constexpr int WM      = (BM == 128 && BN == 128) ? 2 : 4;
    constexpr int WN      = 8 / WM;
    constexpr int M_FRAGS = BM / (WM * 16);
    constexpr int N_FRAGS = BN / (WN * 16);
    constexpr int A_VEC   = BM / 64;
    constexpr int B_VEC   = BN / 64;

    const int tid   = it.tid();
    const int wrp   = q4_warp_id(it);
    const int lane  = (int) q4_lane(it);
    const int row   = lane & 15;
    const int hi    = lane >> 4;
    const int r0    = it.bx() * BM;
    const int t0    = it.by() * BN;
    const int ldk   = a.ldk;
    const int r_vec = tid >> 2;
    const int k_vec = (tid & 3) * 8;

    uint16_t * smAh = reinterpret_cast<uint16_t *>(lds);
    uint16_t * smAl = smAh + (size_t) BM * Q4_TC_STR;
    uint16_t * smBh = smAl + (size_t) BM * Q4_TC_STR;
    uint16_t * smBl = smBh + (size_t) BN * Q4_TC_STR;

    q4_wmma_f8 acc_hi[M_FRAGS][N_FRAGS];
    q4_wmma_f8 acc_lo[M_FRAGS][N_FRAGS];
    Q4_UNROLL
    for (int mi = 0; mi < M_FRAGS; ++mi) {
        Q4_UNROLL
        for (int ni = 0; ni < N_FRAGS; ++ni) {
            acc_hi[mi][ni] = q4_wmma_f8{};
            acc_lo[mi][ni] = q4_wmma_f8{};
        }
    }

    const q4_v4u zero4  = {0u, 0u, 0u, 0u};
    const int    warp_m = wrp / WN;
    const int    warp_n = wrp % WN;
    const int    r_warp = warp_m * (M_FRAGS * 16);
    const int    c_warp = warp_n * (N_FRAGS * 16);

    for (int k0 = 0; k0 < ldk; k0 += Q4_TC_BK) {
        Q4_UNROLL
        for (int i = 0; i < A_VEC; ++i) {
            const int  rl = r_vec + i * 64;
            const int  rg = r0 + rl;
            const bool ok = rg < a.n_rows;
            *reinterpret_cast<q4_v4u *>(smAh + (size_t) rl * Q4_TC_STR + k_vec) =
                ok ? *reinterpret_cast<const q4_v4u *>(a.w16 + (int64_t) rg * ldk + k0 + k_vec) : zero4;
            *reinterpret_cast<q4_v4u *>(smAl + (size_t) rl * Q4_TC_STR + k_vec) =
                ok ? *reinterpret_cast<const q4_v4u *>(a.w16_lo + (int64_t) rg * ldk + k0 + k_vec) : zero4;
        }
        Q4_UNROLL
        for (int i = 0; i < B_VEC; ++i) {
            const int  cl = r_vec + i * 64;
            const int  tg = t0 + cl;
            const bool ok = tg < a.mm.T;
            *reinterpret_cast<q4_v4u *>(smBh + (size_t) cl * Q4_TC_STR + k_vec) =
                ok ? *reinterpret_cast<const q4_v4u *>(a.x16 + (int64_t) tg * ldk + k0 + k_vec) : zero4;
            *reinterpret_cast<q4_v4u *>(smBl + (size_t) cl * Q4_TC_STR + k_vec) =
                ok ? *reinterpret_cast<const q4_v4u *>(a.x16_lo + (int64_t) tg * ldk + k0 + k_vec) : zero4;
        }
        q4_sync(it);

        Q4_UNROLL
        for (int ks = 0; ks < Q4_TC_BK; ks += 16) {
            q4_wmma_frag bfh[N_FRAGS];
            Q4_UNROLL
            for (int ni = 0; ni < N_FRAGS; ++ni) {
                bfh[ni] = q4p_frag_str(smBh, c_warp + ni * 16 + row, Q4_TC_STR, ks, hi);
            }
            Q4_UNROLL
            for (int mi = 0; mi < M_FRAGS; ++mi) {
                const q4_wmma_frag afh = q4p_frag_str(smAh, r_warp + mi * 16 + row, Q4_TC_STR, ks, hi);
                Q4_UNROLL
                for (int ni = 0; ni < N_FRAGS; ++ni) {
                    acc_hi[mi][ni] = q4p_mma_fast(afh, bfh[ni], acc_hi[mi][ni]);
                }
                const q4_wmma_frag afl = q4p_frag_str(smAl, r_warp + mi * 16 + row, Q4_TC_STR, ks, hi);
                Q4_UNROLL
                for (int ni = 0; ni < N_FRAGS; ++ni) {
                    acc_lo[mi][ni] = q4p_mma_fast(afl, bfh[ni], acc_lo[mi][ni]);
                }
            }
            Q4_UNROLL
            for (int ni = 0; ni < N_FRAGS; ++ni) {
                const q4_wmma_frag bfl = q4p_frag_str(smBl, c_warp + ni * 16 + row, Q4_TC_STR, ks, hi);
                Q4_UNROLL
                for (int mi = 0; mi < M_FRAGS; ++mi) {
                    const q4_wmma_frag afh = q4p_frag_str(smAh, r_warp + mi * 16 + row, Q4_TC_STR, ks, hi);
                    acc_lo[mi][ni]         = q4p_mma_fast(afh, bfl, acc_lo[mi][ni]);
                }
            }
        }
        q4_sync(it);
    }

    float *    wbuf  = reinterpret_cast<float *>(lds) + (size_t) wrp * (16u * 17u);
    const bool is_f8 = a.is_f8 != 0;
    Q4_UNROLL
    for (int mi = 0; mi < M_FRAGS; ++mi) {
        Q4_UNROLL
        for (int ni = 0; ni < N_FRAGS; ++ni) {
            Q4_UNROLL
            for (int i = 0; i < 8; ++i) {
                wbuf[row * 17 + q4p_mma_row(i, hi)] = acc_hi[mi][ni][i] + acc_lo[mi][ni][i] * (1.0f / 2048.0f);
            }
            q4_sync(it);
            const int rb = r0 + r_warp + mi * 16;
            const int tb = t0 + c_warp + ni * 16;
            Q4_UNROLL
            for (int k = 0; k < 8; ++k) {
                const int o  = k * 32 + lane;
                const int rl = rb + (o & 15);
                const int t  = tb + (o >> 4);
                if (rl < a.n_rows && t < a.mm.T) {
                    const float v = wbuf[(o >> 4) * 17 + (o & 15)] * (a.inv_wr[rl] * a.inv_cs[t]);
                    q4k_tc_store(a.mm, a.row_off + rl, t, v, is_f8);
                }
            }
            q4_sync(it);
        }
    }
#else
    (void) it;
    (void) lds;
    (void) a;
#endif
}

template <int BM, int BN>
Q4_DEV void q4k_tc_hgemm_x22(const q4_item & it, unsigned char * lds, const q4a_tc_gemm & a) {
#if defined(Q4_GPU_CUDA) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    static_assert(BM == 64 || BM == 128, "q4k_tc_hgemm_x22: BM is 64 or 128");
    static_assert(BN == 32 || BN == 64 || BN == 128, "q4k_tc_hgemm_x22: BN is 32, 64, or 128");
    namespace wm          = nvcuda::wmma;
    constexpr int WM      = (BM == 128 && BN == 128) ? 2 : 4;
    constexpr int WN      = 8 / WM;
    constexpr int M_FRAGS = BM / (WM * 16);
    constexpr int N_FRAGS = BN / (WN * 16);
    constexpr int A_VEC   = BM / 64;
    constexpr int B_VEC   = (BN + 63) / 64;

    const int tid   = it.tid();
    const int wrp   = q4_warp_id(it);
    const int lane  = q4_lane(it);
    int r0, t0;
    q4k_tc_fp22_origin<BM, BN>(it, a, r0, t0);
    const int ldk   = a.ldk;
    const int r_vec = tid >> 2;
    const int k_vec = (tid & 3) * 8;

    uint16_t * smA  = reinterpret_cast<uint16_t *>(lds);
    uint16_t * smBh = smA + (size_t) BM * Q4_TC_STR;
    uint16_t * smBl = smBh + (size_t) BN * Q4_TC_STR;

    wm::fragment<wm::accumulator, 16, 16, 16, float> acc_hi[M_FRAGS][N_FRAGS];
    wm::fragment<wm::accumulator, 16, 16, 16, float> acc_lo[M_FRAGS][N_FRAGS];
    Q4_UNROLL
    for (int mi = 0; mi < M_FRAGS; ++mi) {
        Q4_UNROLL
        for (int ni = 0; ni < N_FRAGS; ++ni) {
            wm::fill_fragment(acc_hi[mi][ni], 0.0f);
            wm::fill_fragment(acc_lo[mi][ni], 0.0f);
        }
    }

    const uint4 zero4  = make_uint4(0u, 0u, 0u, 0u);
    const int   warp_m = wrp / WN;
    const int   warp_n = wrp % WN;
    const int   r_warp = warp_m * (M_FRAGS * 16);
    const int   c_warp = warp_n * (N_FRAGS * 16);

    uint4 va[A_VEC], vbh[B_VEC], vbl[B_VEC];

    if (ldk > 0) {
        Q4_UNROLL
        for (int i = 0; i < A_VEC; ++i) {
            const int rl = r_vec + i * 64;
            const int rg = r0 + rl;
            *reinterpret_cast<uint4 *>(smA + (size_t) rl * Q4_TC_STR + k_vec) =
                (rg < a.n_rows) ? *reinterpret_cast<const uint4 *>(a.w16 + (int64_t) rg * ldk + k_vec) : zero4;
        }
        Q4_UNROLL
        for (int i = 0; i < B_VEC; ++i) {
            const int cl = r_vec + i * 64;
            if (cl < BN) {
                const int  tg = t0 + cl;
                const bool ok = tg < a.mm.T;
                *reinterpret_cast<uint4 *>(smBh + (size_t) cl * Q4_TC_STR + k_vec) =
                    ok ? *reinterpret_cast<const uint4 *>(a.x16 + (int64_t) tg * ldk + k_vec) : zero4;
                *reinterpret_cast<uint4 *>(smBl + (size_t) cl * Q4_TC_STR + k_vec) =
                    ok ? *reinterpret_cast<const uint4 *>(a.x16_lo + (int64_t) tg * ldk + k_vec) : zero4;
            }
        }
        q4_sync(it);
    }

    for (int k0 = 0; k0 < ldk; k0 += Q4_TC_BK) {
        const int kn = k0 + Q4_TC_BK;
        if (kn < ldk) {
            Q4_UNROLL
            for (int i = 0; i < A_VEC; ++i) {
                const int rg = r0 + r_vec + i * 64;
                va[i] = (rg < a.n_rows) ? *reinterpret_cast<const uint4 *>(a.w16 + (int64_t) rg * ldk + kn + k_vec)
                                        : zero4;
            }
            Q4_UNROLL
            for (int i = 0; i < B_VEC; ++i) {
                const int cl = r_vec + i * 64;
                if (cl < BN) {
                    const int  tg = t0 + cl;
                    const bool ok = tg < a.mm.T;
                    vbh[i] = ok ? *reinterpret_cast<const uint4 *>(a.x16 + (int64_t) tg * ldk + kn + k_vec) : zero4;
                    vbl[i] = ok ? *reinterpret_cast<const uint4 *>(a.x16_lo + (int64_t) tg * ldk + kn + k_vec) : zero4;
                }
            }
        }

        Q4_UNROLL
        for (int ks = 0; ks < Q4_TC_BK; ks += 16) {
            wm::fragment<wm::matrix_a, 16, 16, 16, __half, wm::row_major> af[M_FRAGS];
            wm::fragment<wm::matrix_b, 16, 16, 16, __half, wm::col_major> bf[N_FRAGS];
            Q4_UNROLL
            for (int mi = 0; mi < M_FRAGS; ++mi) {
                wm::load_matrix_sync(
                    af[mi], reinterpret_cast<const __half *>(smA + (size_t) (r_warp + mi * 16) * Q4_TC_STR + ks),
                    Q4_TC_STR);
            }
            Q4_UNROLL
            for (int ni = 0; ni < N_FRAGS; ++ni) {
                wm::load_matrix_sync(
                    bf[ni], reinterpret_cast<const __half *>(smBh + (size_t) (c_warp + ni * 16) * Q4_TC_STR + ks),
                    Q4_TC_STR);
            }
            Q4_UNROLL
            for (int mi = 0; mi < M_FRAGS; ++mi) {
                Q4_UNROLL
                for (int ni = 0; ni < N_FRAGS; ++ni) {
                    wm::mma_sync(acc_hi[mi][ni], af[mi], bf[ni], acc_hi[mi][ni]);
                }
            }
            Q4_UNROLL
            for (int ni = 0; ni < N_FRAGS; ++ni) {
                wm::load_matrix_sync(
                    bf[ni], reinterpret_cast<const __half *>(smBl + (size_t) (c_warp + ni * 16) * Q4_TC_STR + ks),
                    Q4_TC_STR);
            }
            Q4_UNROLL
            for (int mi = 0; mi < M_FRAGS; ++mi) {
                Q4_UNROLL
                for (int ni = 0; ni < N_FRAGS; ++ni) {
                    wm::mma_sync(acc_lo[mi][ni], af[mi], bf[ni], acc_lo[mi][ni]);
                }
            }
        }
        q4_sync(it);

        if (kn < ldk) {
            Q4_UNROLL
            for (int i = 0; i < A_VEC; ++i) {
                const int rl = r_vec + i * 64;
                *reinterpret_cast<uint4 *>(smA + (size_t) rl * Q4_TC_STR + k_vec) = va[i];
            }
            Q4_UNROLL
            for (int i = 0; i < B_VEC; ++i) {
                const int cl = r_vec + i * 64;
                if (cl < BN) {
                    *reinterpret_cast<uint4 *>(smBh + (size_t) cl * Q4_TC_STR + k_vec) = vbh[i];
                    *reinterpret_cast<uint4 *>(smBl + (size_t) cl * Q4_TC_STR + k_vec) = vbl[i];
                }
            }
            q4_sync(it);
        }
    }

    float *    wbuf  = reinterpret_cast<float *>(lds) + (size_t) wrp * 256;
    const bool is_f8 = a.is_f8 != 0;
    Q4_UNROLL
    for (int mi = 0; mi < M_FRAGS; ++mi) {
        Q4_UNROLL
        for (int ni = 0; ni < N_FRAGS; ++ni) {
            Q4_UNROLL
            for (int t = 0; t < acc_hi[mi][ni].num_elements; ++t) {
                acc_hi[mi][ni].x[t] = acc_hi[mi][ni].x[t] + acc_lo[mi][ni].x[t] * (1.0f / 2048.0f);
            }
            wm::store_matrix_sync(wbuf, acc_hi[mi][ni], 16, wm::mem_col_major);
            const int rb = r0 + r_warp + mi * 16;
            const int tb = t0 + c_warp + ni * 16;
            Q4_UNROLL
            for (int k = 0; k < 8; ++k) {
                const int o  = k * 32 + lane;
                const int rl = rb + (o & 15);
                const int t  = tb + (o >> 4);
                if (rl < a.n_rows && t < a.mm.T) {
                    const float v = wbuf[o] * (a.inv_wr[rl] * a.inv_cs[t]);
                    q4k_tc_store(a.mm, a.row_off + rl, t, v, is_f8);
                }
            }
            __syncwarp();
        }
    }
#elif defined(Q4_MMA_AMD_WMMA)
    static_assert(BM == 64 || BM == 128, "q4k_tc_hgemm_x22: BM is 64 or 128");
    static_assert(BN == 64 || BN == 128, "q4k_tc_hgemm_x22: BN is 64 or 128");
    constexpr int WM      = (BM == 128 && BN == 128) ? 2 : 4;
    constexpr int WN      = 8 / WM;
    constexpr int M_FRAGS = BM / (WM * 16);
    constexpr int N_FRAGS = BN / (WN * 16);
    constexpr int A_VEC   = BM / 64;
    constexpr int B_VEC   = BN / 64;

    const int tid   = it.tid();
    const int wrp   = q4_warp_id(it);
    const int lane  = (int) q4_lane(it);
    const int row   = lane & 15;
    const int hi    = lane >> 4;
    const int r0    = it.bx() * BM;
    const int t0    = it.by() * BN;
    const int ldk   = a.ldk;
    const int r_vec = tid >> 2;
    const int k_vec = (tid & 3) * 8;

    uint16_t * smA  = reinterpret_cast<uint16_t *>(lds);
    uint16_t * smBh = smA + (size_t) BM * Q4_TC_STR;
    uint16_t * smBl = smBh + (size_t) BN * Q4_TC_STR;

    q4_wmma_f8 acc_hi[M_FRAGS][N_FRAGS];
    q4_wmma_f8 acc_lo[M_FRAGS][N_FRAGS];
    Q4_UNROLL
    for (int mi = 0; mi < M_FRAGS; ++mi) {
        Q4_UNROLL
        for (int ni = 0; ni < N_FRAGS; ++ni) {
            acc_hi[mi][ni] = q4_wmma_f8{};
            acc_lo[mi][ni] = q4_wmma_f8{};
        }
    }

    const q4_v4u zero4  = {0u, 0u, 0u, 0u};
    const int    warp_m = wrp / WN;
    const int    warp_n = wrp % WN;
    const int    r_warp = warp_m * (M_FRAGS * 16);
    const int    c_warp = warp_n * (N_FRAGS * 16);

    for (int k0 = 0; k0 < ldk; k0 += Q4_TC_BK) {
        Q4_UNROLL
        for (int i = 0; i < A_VEC; ++i) {
            const int rl = r_vec + i * 64;
            const int rg = r0 + rl;
            *reinterpret_cast<q4_v4u *>(smA + (size_t) rl * Q4_TC_STR + k_vec) =
                (rg < a.n_rows) ? *reinterpret_cast<const q4_v4u *>(a.w16 + (int64_t) rg * ldk + k0 + k_vec) : zero4;
        }
        Q4_UNROLL
        for (int i = 0; i < B_VEC; ++i) {
            const int  cl = r_vec + i * 64;
            const int  tg = t0 + cl;
            const bool ok = tg < a.mm.T;
            *reinterpret_cast<q4_v4u *>(smBh + (size_t) cl * Q4_TC_STR + k_vec) =
                ok ? *reinterpret_cast<const q4_v4u *>(a.x16 + (int64_t) tg * ldk + k0 + k_vec) : zero4;
            *reinterpret_cast<q4_v4u *>(smBl + (size_t) cl * Q4_TC_STR + k_vec) =
                ok ? *reinterpret_cast<const q4_v4u *>(a.x16_lo + (int64_t) tg * ldk + k0 + k_vec) : zero4;
        }
        q4_sync(it);

        Q4_UNROLL
        for (int ks = 0; ks < Q4_TC_BK; ks += 16) {
            q4_wmma_h16 af[M_FRAGS];
            Q4_UNROLL
            for (int mi = 0; mi < M_FRAGS; ++mi) {
                af[mi] = q4p_frag(smA + (size_t) (r_warp + mi * 16 + row) * Q4_TC_STR + ks);
            }
            Q4_UNROLL
            for (int ni = 0; ni < N_FRAGS; ++ni) {
                const q4_wmma_h16 bfh = q4p_frag(smBh + (size_t) (c_warp + ni * 16 + row) * Q4_TC_STR + ks);
                Q4_UNROLL
                for (int mi = 0; mi < M_FRAGS; ++mi) {
                    acc_hi[mi][ni] = q4p_mma(af[mi], bfh, acc_hi[mi][ni], hi);
                }
            }
            Q4_UNROLL
            for (int ni = 0; ni < N_FRAGS; ++ni) {
                const q4_wmma_h16 bfl = q4p_frag(smBl + (size_t) (c_warp + ni * 16 + row) * Q4_TC_STR + ks);
                Q4_UNROLL
                for (int mi = 0; mi < M_FRAGS; ++mi) {
                    acc_lo[mi][ni] = q4p_mma(af[mi], bfl, acc_lo[mi][ni], hi);
                }
            }
        }
        q4_sync(it);
    }

    float *    wbuf  = reinterpret_cast<float *>(lds) + (size_t) wrp * (16u * 17u);
    const bool is_f8 = a.is_f8 != 0;
    Q4_UNROLL
    for (int mi = 0; mi < M_FRAGS; ++mi) {
        Q4_UNROLL
        for (int ni = 0; ni < N_FRAGS; ++ni) {
            Q4_UNROLL
            for (int i = 0; i < 8; ++i) {
                wbuf[row * 17 + q4p_mma_row(i, hi)] = acc_hi[mi][ni][i] + acc_lo[mi][ni][i] * (1.0f / 2048.0f);
            }
            q4_sync(it);
            const int rb = r0 + r_warp + mi * 16;
            const int tb = t0 + c_warp + ni * 16;
            Q4_UNROLL
            for (int k = 0; k < 8; ++k) {
                const int o  = k * 32 + lane;
                const int rl = rb + (o & 15);
                const int t  = tb + (o >> 4);
                if (rl < a.n_rows && t < a.mm.T) {
                    const float v = wbuf[(o >> 4) * 17 + (o & 15)] * (a.inv_wr[rl] * a.inv_cs[t]);
                    q4k_tc_store(a.mm, a.row_off + rl, t, v, is_f8);
                }
            }
            q4_sync(it);
        }
    }
#else
    (void) it;
    (void) lds;
    (void) a;
#endif
}

// ----------------------------------------------------------------------------------------------------------------
// Stage 3b: Double-buffered software-pipelined 1-pass WMMA FP16->FP32 GEMM (for hc_up_mix)

template <int BM, int BN>
Q4_DEV void q4k_tc_hgemm(const q4_item & it, unsigned char * lds, const q4a_tc_gemm & a) {
#if defined(Q4_GPU_CUDA) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    q4k_tc_ampere<BM, BN>(it, lds, a);
#elif defined(Q4_GPU_CUDA) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    static_assert(BM == 64 || BM == 128, "q4k_tc_hgemm: BM is 64 or 128");
    static_assert(BN == 64 || BN == 128, "q4k_tc_hgemm: BN is 64 or 128");
    namespace wm          = nvcuda::wmma;
    constexpr int WM      = (BM == 128 && BN == 128) ? 2 : 4;
    constexpr int WN      = 8 / WM;
    constexpr int M_FRAGS = BM / (WM * 16);
    constexpr int N_FRAGS = BN / (WN * 16);
    constexpr int A_VEC   = BM / 64;
    constexpr int B_VEC   = BN / 64;

    const int tid   = it.tid();
    const int wrp   = q4_warp_id(it);
    const int lane  = q4_lane(it);
    int r0, t0;
    q4k_tc_fp22_origin<BM, BN>(it, a, r0, t0);
    const int ldk   = a.ldk;
    const int r_vec = tid >> 2;
    const int k_vec = (tid & 3) * 8;

    uint16_t * smA[2];
    uint16_t * smB[2];
    smA[0] = reinterpret_cast<uint16_t *>(lds);
    smB[0] = smA[0] + (size_t) BM * Q4_TC_STR;
    smA[1] = smB[0] + (size_t) BN * Q4_TC_STR;
    smB[1] = smA[1] + (size_t) BM * Q4_TC_STR;

    wm::fragment<wm::accumulator, 16, 16, 16, float> acc[M_FRAGS][N_FRAGS];
    Q4_UNROLL
    for (int mi = 0; mi < M_FRAGS; ++mi) {
        Q4_UNROLL
        for (int ni = 0; ni < N_FRAGS; ++ni) {
            wm::fill_fragment(acc[mi][ni], 0.0f);
        }
    }

    const uint4 zero4 = make_uint4(0u, 0u, 0u, 0u);
    uint4       wa[A_VEC];
    uint4       xb[B_VEC];

    Q4_UNROLL
    for (int i = 0; i < A_VEC; ++i) {
        const int rl = r_vec + i * 64;
        const int rg = r0 + rl;
        wa[i]        = (rg < a.n_rows)
                           ? *reinterpret_cast<const uint4 *>(a.w16 + (int64_t) rg * ldk + k_vec)
                           : zero4;
        *reinterpret_cast<uint4 *>(smA[0] + (size_t) rl * Q4_TC_STR + k_vec) = wa[i];
    }
    Q4_UNROLL
    for (int i = 0; i < B_VEC; ++i) {
        const int cl = r_vec + i * 64;
        const int tg = t0 + cl;
        xb[i]        = (tg < a.mm.T)
                           ? *reinterpret_cast<const uint4 *>(a.x16 + (int64_t) tg * ldk + k_vec)
                           : zero4;
        *reinterpret_cast<uint4 *>(smB[0] + (size_t) cl * Q4_TC_STR + k_vec) = xb[i];
    }
    q4_sync(it);

    const int warp_m = wrp / WN;
    const int warp_n = wrp % WN;
    const int r_warp = warp_m * (M_FRAGS * 16);
    const int c_warp = warp_n * (N_FRAGS * 16);

    int buf = 0;
    for (int k0 = 0; k0 < ldk; k0 += Q4_TC_BK) {
        const int kn = k0 + Q4_TC_BK;
        if (kn < ldk) {
            Q4_UNROLL
            for (int i = 0; i < A_VEC; ++i) {
                const int rg = r0 + r_vec + i * 64;
                wa[i]        = (rg < a.n_rows)
                                   ? *reinterpret_cast<const uint4 *>(a.w16 + (int64_t) rg * ldk + kn + k_vec)
                                   : zero4;
            }
            Q4_UNROLL
            for (int i = 0; i < B_VEC; ++i) {
                const int tg = t0 + r_vec + i * 64;
                xb[i]        = (tg < a.mm.T)
                                   ? *reinterpret_cast<const uint4 *>(a.x16 + (int64_t) tg * ldk + kn + k_vec)
                                   : zero4;
            }
        }

        const uint16_t * curA = smA[buf];
        const uint16_t * curB = smB[buf];
        Q4_UNROLL
        for (int ks = 0; ks < Q4_TC_BK; ks += 16) {
            wm::fragment<wm::matrix_a, 16, 16, 16, __half, wm::row_major> af[M_FRAGS];
            wm::fragment<wm::matrix_b, 16, 16, 16, __half, wm::col_major> bf[N_FRAGS];
            Q4_UNROLL
            for (int mi = 0; mi < M_FRAGS; ++mi) {
                wm::load_matrix_sync(
                    af[mi], reinterpret_cast<const __half *>(curA + (size_t) (r_warp + mi * 16) * Q4_TC_STR + ks),
                    Q4_TC_STR);
            }
            Q4_UNROLL
            for (int ni = 0; ni < N_FRAGS; ++ni) {
                wm::load_matrix_sync(
                    bf[ni], reinterpret_cast<const __half *>(curB + (size_t) (c_warp + ni * 16) * Q4_TC_STR + ks),
                    Q4_TC_STR);
            }
            Q4_UNROLL
            for (int mi = 0; mi < M_FRAGS; ++mi) {
                Q4_UNROLL
                for (int ni = 0; ni < N_FRAGS; ++ni) {
                    wm::mma_sync(acc[mi][ni], af[mi], bf[ni], acc[mi][ni]);
                }
            }
        }

        if (kn < ldk) {
            const int nxt = buf ^ 1;
            Q4_UNROLL
            for (int i = 0; i < A_VEC; ++i) {
                const int rl = r_vec + i * 64;
                *reinterpret_cast<uint4 *>(smA[nxt] + (size_t) rl * Q4_TC_STR + k_vec) = wa[i];
            }
            Q4_UNROLL
            for (int i = 0; i < B_VEC; ++i) {
                const int cl = r_vec + i * 64;
                *reinterpret_cast<uint4 *>(smB[nxt] + (size_t) cl * Q4_TC_STR + k_vec) = xb[i];
            }
            q4_sync(it);
            buf = nxt;
        }
    }

    q4_sync(it);
    float *    wbuf  = reinterpret_cast<float *>(lds) + (size_t) wrp * 256;
    const bool is_f8 = a.is_f8 != 0;
    Q4_UNROLL
    for (int mi = 0; mi < M_FRAGS; ++mi) {
        Q4_UNROLL
        for (int ni = 0; ni < N_FRAGS; ++ni) {
            wm::store_matrix_sync(wbuf, acc[mi][ni], 16, wm::mem_col_major);
            const int rb = r0 + r_warp + mi * 16;
            const int tb = t0 + c_warp + ni * 16;
            Q4_UNROLL
            for (int k = 0; k < 8; ++k) {
                const int o  = k * 32 + lane;
                const int rl = rb + (o & 15);
                const int t  = tb + (o >> 4);
                if (rl < a.n_rows && t < a.mm.T) {
                    const float v = wbuf[o] * (a.inv_wr[rl] * a.inv_cs[t]);
                    q4k_tc_store(a.mm, a.row_off + rl, t, v, is_f8);
                }
            }
            __syncwarp();
        }
    }
#elif defined(Q4_MMA_AMD_WMMA)
    static_assert(BM == 64 || BM == 128, "q4k_tc_hgemm: BM is 64 or 128");
    static_assert(BN == 64 || BN == 128, "q4k_tc_hgemm: BN is 64 or 128");
    constexpr int BK      = Q4_TC_AMD_BK;  // 64 halfs = 128 B cacheline per row
    constexpr int WM      = (BM == 128 && BN == 128) ? 2 : (BM == 128 ? 4 : 2);
    constexpr int WN      = 8 / WM;
    constexpr int M_FRAGS = BM / (WM * 16);
    constexpr int N_FRAGS = BN / (WN * 16);
    constexpr int RSTEP   = Q4_TC_NT / (BK / 8);  // 256 / 8 = 32 rows per pass
    constexpr int A_VEC   = BM / RSTEP;
    constexpr int B_VEC   = BN / RSTEP;

    const int tid  = it.tid();
    const int wrp  = q4_warp_id(it);
    const int lane = (int) q4_lane(it);
    const int row  = lane & 15;
    const int hi   = lane >> 4;
    // Aspect-adaptive CTA swizzle: stream the larger operand once while keeping the smaller operand hot in L2/MALL
    const int gx  = (a.n_rows + BM - 1) / BM;
    const int gy  = (a.mm.T + BN - 1) / BN;
    const int lin = it.by() * gx + it.bx();
    int       swz_bx, swz_by;
    if (gx >= gy) {
        const int SWZ      = a.swz > 0 ? a.swz : 16;
        const int strip_sz = SWZ * gx;
        const int strip    = lin / strip_sz;
        const int rem      = lin - strip * strip_sz;
        const int by_base  = strip * SWZ;
        const int h_strip  = (gy - by_base < SWZ) ? (gy - by_base) : SWZ;
        swz_by             = by_base + (rem % h_strip);
        swz_bx             = rem / h_strip;
    } else {
        const int SWZ      = a.swz > 0 ? (a.swz > 2 ? a.swz / 2 : 2) : 8;
        const int strip_sz = SWZ * gy;
        const int strip    = lin / strip_sz;
        const int rem      = lin - strip * strip_sz;
        const int bx_base  = strip * SWZ;
        const int w_strip  = (gx - bx_base < SWZ) ? (gx - bx_base) : SWZ;
        swz_bx             = bx_base + (rem % w_strip);
        swz_by             = rem / w_strip;
    }
    const int r0    = swz_bx * BM;
    const int t0    = swz_by * BN;
    const int ldk   = a.ldk;
    const int n_in  = a.mm.w.n_in;
    const int r_vec = tid >> 3;  // 0..31
    const int k_chk = tid & 7;   // 0..7 (8 threads x 16 B = 128 B cacheline)
    const int k_vec = k_chk * 8;
    const int k_swz = (k_chk ^ (r_vec & 7)) * 8;

    uint16_t * sm = reinterpret_cast<uint16_t *>(lds);

    q4_wmma_f8 acc[M_FRAGS][N_FRAGS];
    Q4_UNROLL
    for (int mi = 0; mi < M_FRAGS; ++mi) {
        Q4_UNROLL
        for (int ni = 0; ni < N_FRAGS; ++ni) {
            acc[mi][ni] = q4_wmma_f8{};
        }
    }

    const q4_v4u zero4 = {0u, 0u, 0u, 0u};
    q4_v4u       wa[A_VEC];
    q4_v4u       xb[B_VEC];

    if (n_in > 0) {
        Q4_UNROLL
        for (int i = 0; i < A_VEC; ++i) {
            const int rl = r_vec + i * RSTEP;
            const int rg = r0 + rl;
            *reinterpret_cast<q4_v4u *>(sm + (size_t) rl * BK + k_swz) =
                (rg < a.n_rows) ? *reinterpret_cast<const q4_v4u *>(a.w16 + (int64_t) rg * ldk + k_vec) : zero4;
        }
        Q4_UNROLL
        for (int i = 0; i < B_VEC; ++i) {
            const int cl = r_vec + i * RSTEP;
            const int tg = t0 + cl;
            *reinterpret_cast<q4_v4u *>(sm + (size_t) (BM + cl) * BK + k_swz) =
                (tg < a.mm.T) ? *reinterpret_cast<const q4_v4u *>(a.x16 + (int64_t) tg * ldk + k_vec) : zero4;
        }
        q4_sync(it);
    }

    const int warp_m = wrp / WN;
    const int warp_n = wrp % WN;
    const int r_warp = warp_m * (M_FRAGS * 16);
    const int c_warp = warp_n * (N_FRAGS * 16);

    for (int k0 = 0; k0 < n_in; k0 += BK) {
        const int kn = k0 + BK;
        if (kn < n_in) {
            Q4_UNROLL
            for (int i = 0; i < A_VEC; ++i) {
                const int rg = r0 + r_vec + i * RSTEP;
                wa[i]        = (rg < a.n_rows)
                                   ? *reinterpret_cast<const q4_v4u *>(a.w16 + (int64_t) rg * ldk + kn + k_vec)
                                   : zero4;
            }
            Q4_UNROLL
            for (int i = 0; i < B_VEC; ++i) {
                const int tg = t0 + r_vec + i * RSTEP;
                xb[i]        = (tg < a.mm.T)
                                   ? *reinterpret_cast<const q4_v4u *>(a.x16 + (int64_t) tg * ldk + kn + k_vec)
                                   : zero4;
            }
        }

        Q4_UNROLL
        for (int ks = 0; ks < BK; ks += 16) {
            q4_wmma_frag bf[N_FRAGS];
            Q4_UNROLL
            for (int ni = 0; ni < N_FRAGS; ++ni) {
                bf[ni] = q4p_frag_swz64(sm + (size_t) BM * BK, c_warp + ni * 16 + row, ks, hi);
            }
            Q4_UNROLL
            for (int mi = 0; mi < M_FRAGS; ++mi) {
                const q4_wmma_frag af = q4p_frag_swz64(sm, r_warp + mi * 16 + row, ks, hi);
                Q4_UNROLL
                for (int ni = 0; ni < N_FRAGS; ++ni) {
                    acc[mi][ni] = q4p_mma_fast(bf[ni], af, acc[mi][ni]);
                }
            }
        }

        if (kn < n_in) {
            q4_sync(it);
            Q4_UNROLL
            for (int i = 0; i < A_VEC; ++i) {
                const int rl = r_vec + i * RSTEP;
                *reinterpret_cast<q4_v4u *>(sm + (size_t) rl * BK + k_swz) = wa[i];
            }
            Q4_UNROLL
            for (int i = 0; i < B_VEC; ++i) {
                const int cl = r_vec + i * RSTEP;
                *reinterpret_cast<q4_v4u *>(sm + (size_t) (BM + cl) * BK + k_swz) = xb[i];
            }
            q4_sync(it);
        }
    }

    // Direct coalesced register-to-global epilogue (zero LDS bounce, zero epilogue barriers)
    const bool is_f8 = a.is_f8 != 0;
    Q4_UNROLL
    for (int mi = 0; mi < M_FRAGS; ++mi) {
        const int rl = r0 + r_warp + mi * 16 + row;
        if (rl < a.n_rows) {
            const float iwr = a.inv_wr[rl];
            Q4_UNROLL
            for (int ni = 0; ni < N_FRAGS; ++ni) {
                const int tb = t0 + c_warp + ni * 16;
                Q4_UNROLL
                for (int i = 0; i < 8; ++i) {
                    const int t = tb + q4p_mma_row(i, hi);
                    if (t < a.mm.T) {
                        const float v = acc[mi][ni][i] * iwr * a.inv_cs[t];
                        q4k_tc_store(a.mm, a.row_off + rl, t, v, is_f8);
                    }
                }
            }
        }
    }
#else
    (void) it;
    (void) lds;
    (void) a;
#endif
}

// Fused 4-stream HC up-mix WMMA kernel on AMD RDNA3/3.5/4: computes all 4 stream gates for 32 embedding channels x
// 64 tokens in registers using BK=64 XOR-swizzled LDS and writes mixed[t, e] directly.
Q4_DEV void q4k_tc_mix4_amd(const q4_item & it, unsigned char * lds, const q4a_tc_gemm & a, const float * xn,
                            int ldx) {
#if defined(Q4_MMA_AMD_WMMA)
    constexpr int BE    = 32;
    constexpr int BM    = 128;  // 4 streams * 32 channels
    constexpr int BN    = 64;
    constexpr int BK    = Q4_TC_AMD_BK;
    constexpr int RSTEP = Q4_TC_NT / (BK / 8);  // 32 rows per pass
    const int n_embd    = a.n_rows >> 2;
    const int tid       = it.tid();
    const int wrp       = q4_warp_id(it);
    const int lane      = (int) q4_lane(it);
    const int row       = lane & 15;
    const int hi        = lane >> 4;

    // Keep token strip (by) outer and channels (bx) inner so each 64-token strip streams xn[64, 8192] (2 MiB)
    // contiguously through DRAM while w16 (4 MiB) stays hot in MALL/L2.
    const int e0    = it.bx() * BE;
    const int t0    = it.by() * BN;
    const int ldk   = a.ldk;
    const int     n_in     = a.mm.w.n_in;
    const int     r_vec    = tid >> 3;  // 0..31
    const int     k_chk    = tid & 7;   // 0..7
    const int     k_vec    = k_chk * 8;
    const int     k_swz    = (k_chk ^ (r_vec & 7)) * 8;

    uint16_t * sm = reinterpret_cast<uint16_t *>(lds);

    q4_wmma_f8 acc[4];
    Q4_UNROLL
    for (int s = 0; s < 4; ++s) {
        acc[s] = q4_wmma_f8{};
    }

    const q4_v4u zero4 = {0u, 0u, 0u, 0u};
    const int    tg0   = t0 + r_vec;
    const int    tg1   = t0 + r_vec + RSTEP;

    q4_v4u wa[4];
    q4_v4u xb[2];

    if (n_in > 0) {
        Q4_UNROLL
        for (int s = 0; s < 4; ++s) {
            const int rg = s * n_embd + e0 + r_vec;
            *reinterpret_cast<q4_v4u *>(sm + (size_t) (s * BE + r_vec) * BK + k_swz) =
                *reinterpret_cast<const q4_v4u *>(a.w16 + (int64_t) rg * ldk + k_vec);
        }
        *reinterpret_cast<q4_v4u *>(sm + (size_t) (BM + r_vec) * BK + k_swz) =
            (tg0 < a.mm.T) ? *reinterpret_cast<const q4_v4u *>(a.x16 + (int64_t) tg0 * ldk + k_vec) : zero4;
        *reinterpret_cast<q4_v4u *>(sm + (size_t) (BM + r_vec + RSTEP) * BK + k_swz) =
            (tg1 < a.mm.T) ? *reinterpret_cast<const q4_v4u *>(a.x16 + (int64_t) tg1 * ldk + k_vec) : zero4;
        q4_sync(it);
    }

    const int warp_e = wrp >> 2;  // 0 or 1 -> 16 channels each
    const int warp_n = wrp & 3;   // 0..3   -> 16 tokens each
    const int e_warp = warp_e * 16;
    const int c_warp = warp_n * 16;

    for (int k0 = 0; k0 < n_in; k0 += BK) {
        const int kn = k0 + BK;
        if (kn < n_in) {
            Q4_UNROLL
            for (int s = 0; s < 4; ++s) {
                const int rg = s * n_embd + e0 + r_vec;
                wa[s]        = *reinterpret_cast<const q4_v4u *>(a.w16 + (int64_t) rg * ldk + kn + k_vec);
            }
            xb[0] = (tg0 < a.mm.T) ? *reinterpret_cast<const q4_v4u *>(a.x16 + (int64_t) tg0 * ldk + kn + k_vec) : zero4;
            xb[1] = (tg1 < a.mm.T) ? *reinterpret_cast<const q4_v4u *>(a.x16 + (int64_t) tg1 * ldk + kn + k_vec) : zero4;
        }

        Q4_UNROLL
        for (int ks = 0; ks < BK; ks += 16) {
            const q4_wmma_frag bf = q4p_frag_swz64(sm + (size_t) BM * BK, c_warp + row, ks, hi);
            Q4_UNROLL
            for (int s = 0; s < 4; ++s) {
                const q4_wmma_frag af = q4p_frag_swz64(sm, s * BE + e_warp + row, ks, hi);
                acc[s]                = q4p_mma_fast(bf, af, acc[s]);
            }
        }

        if (kn < n_in) {
            q4_sync(it);
            Q4_UNROLL
            for (int s = 0; s < 4; ++s) {
                *reinterpret_cast<q4_v4u *>(sm + (size_t) (s * BE + r_vec) * BK + k_swz) = wa[s];
            }
            *reinterpret_cast<q4_v4u *>(sm + (size_t) (BM + r_vec) * BK + k_swz)         = xb[0];
            *reinterpret_cast<q4_v4u *>(sm + (size_t) (BM + r_vec + RSTEP) * BK + k_swz) = xb[1];
            q4_sync(it);
        }
    }

    const int   e    = e0 + e_warp + row;
    const float iwr0 = a.inv_wr[0 * n_embd + e];
    const float iwr1 = a.inv_wr[1 * n_embd + e];
    const float iwr2 = a.inv_wr[2 * n_embd + e];
    const float iwr3 = a.inv_wr[3 * n_embd + e];
    const float alp  = a.mm.alpha;
    const int   tb   = t0 + c_warp;
    Q4_UNROLL
    for (int i = 0; i < 8; ++i) {
        const int t = tb + q4p_mma_row(i, hi);
        if (t < a.mm.T) {
            const float   ics = a.inv_cs[t];
            const float * xp  = xn + (int64_t) t * ldx + e;
            const float   sum = xp[0 * n_embd] * q4x_sigmoid((acc[0][i] * iwr0 * ics) * alp) +
                                xp[1 * n_embd] * q4x_sigmoid((acc[1][i] * iwr1 * ics) * alp) +
                                xp[2 * n_embd] * q4x_sigmoid((acc[2][i] * iwr2 * ics) * alp) +
                                xp[3 * n_embd] * q4x_sigmoid((acc[3][i] * iwr3 * ics) * alp);
            a.mm.y[(int64_t) t * a.mm.ldy + e] = sum * 0.25f;
        }
    }
#else
    (void) it;
    (void) lds;
    (void) a;
    (void) xn;
    (void) ldx;
#endif
}

// ----------------------------------------------------------------------------------------------------------------
// Stage 4: HC mix epilogue from precomputed gate[ts, hc * n_embd]

struct q4a_tc_hcmix {
    const float * gate;
    const float * xn;
    float *       mixed;
    int32_t       ldx;
    int32_t       ldm;
    int32_t       t0;
    int32_t       ts;
    int32_t       hc;
    int32_t       n_embd;
};

template <int NT>
Q4_DEV void q4k_tc_hc_mix_gate(const q4_item & it, unsigned char * lds, const q4a_tc_hcmix & a) {
    static_assert(NT == Q4_TC_NT, "q4k_tc_hc_mix_gate: NT is 256");
    (void) lds;
    const int64_t g   = (int64_t) it.bx() * NT + it.tid();
    const int64_t tot = (int64_t) a.ts * a.n_embd;
    if (g >= tot) {
        return;
    }
    const int64_t t   = g / a.n_embd;
    const int64_t i   = g - t * a.n_embd;
    const int64_t D   = (int64_t) a.hc * a.n_embd;
    const float * gp  = a.gate + t * D + i;
    const float * xp  = a.xn + (int64_t) (a.t0 + t) * a.ldx + i;
    float         sum = 0.0f;
    for (int s = 0; s < a.hc; ++s) {
        sum = sum + xp[s * a.n_embd] * q4x_sigmoid(gp[s * a.n_embd]);
    }
    a.mixed[(int64_t) (a.t0 + t) * a.ldm + i] = sum * (1.0f / (float) a.hc);
}

#if defined(Q4_GPU_CUDA) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
// Double-buffered 256-thread Volta WMMA FP22 128x128 GEMM (80 KB dynamic SMEM, 1 barrier per BK = 32 step, 0 spills).
Q4_DEV void q4k_tc_hgemm_fp22_db(const q4_item & it, unsigned char * lds, const q4a_tc_gemm & a) {
    namespace wm          = nvcuda::wmma;
    constexpr int BM      = 128;
    constexpr int BN      = 128;
    constexpr int WN      = 4;
    constexpr int M_FRAGS = 4;
    constexpr int N_FRAGS = 2;
    constexpr int PNL     = BM * Q4_TC_STR;
    constexpr int STG     = 4 * PNL;

    const int tid   = it.tid();
    const int wrp   = q4_warp_id(it);
    const int lane  = q4_lane(it);
    int r0, t0;
    q4k_tc_fp22_origin<BM, BN>(it, a, r0, t0);
    const int ldk   = a.ldk;
    const int r_vec = tid >> 2;
    const int k_vec = (tid & 3) * 8;

    uint16_t * sm = reinterpret_cast<uint16_t *>(lds);

    wm::fragment<wm::accumulator, 16, 16, 16, float> acc_hi[M_FRAGS][N_FRAGS];
    wm::fragment<wm::accumulator, 16, 16, 16, float> acc_lo[M_FRAGS][N_FRAGS];
    Q4_UNROLL
    for (int mi = 0; mi < M_FRAGS; ++mi) {
        Q4_UNROLL
        for (int ni = 0; ni < N_FRAGS; ++ni) {
            wm::fill_fragment(acc_hi[mi][ni], 0.0f);
            wm::fill_fragment(acc_lo[mi][ni], 0.0f);
        }
    }

    const uint4 zero4  = make_uint4(0u, 0u, 0u, 0u);
    const int   warp_m = wrp / WN;
    const int   warp_n = wrp % WN;
    const int   r_warp = warp_m * (M_FRAGS * 16);
    const int   c_warp = warp_n * (N_FRAGS * 16);

    uint4 vah[2], val[2], vbh[2], vbl[2];

    if (ldk > 0) {
        Q4_UNROLL
        for (int i = 0; i < 2; ++i) {
            const int  rl = r_vec + i * 64;
            const int  rg = r0 + rl;
            const int  tg = t0 + rl;
            const bool or_ok = rg < a.n_rows;
            const bool ot_ok = tg < a.mm.T;
            *reinterpret_cast<uint4 *>(sm + 0 * PNL + (size_t) rl * Q4_TC_STR + k_vec) =
                or_ok ? *reinterpret_cast<const uint4 *>(a.w16 + (int64_t) rg * ldk + k_vec) : zero4;
            *reinterpret_cast<uint4 *>(sm + 1 * PNL + (size_t) rl * Q4_TC_STR + k_vec) =
                or_ok ? *reinterpret_cast<const uint4 *>(a.w16_lo + (int64_t) rg * ldk + k_vec) : zero4;
            *reinterpret_cast<uint4 *>(sm + 2 * PNL + (size_t) rl * Q4_TC_STR + k_vec) =
                ot_ok ? *reinterpret_cast<const uint4 *>(a.x16 + (int64_t) tg * ldk + k_vec) : zero4;
            *reinterpret_cast<uint4 *>(sm + 3 * PNL + (size_t) rl * Q4_TC_STR + k_vec) =
                ot_ok ? *reinterpret_cast<const uint4 *>(a.x16_lo + (int64_t) tg * ldk + k_vec) : zero4;
        }
        q4_sync(it);
    }

    int buf = 0;
    for (int k0 = 0; k0 < ldk; k0 += Q4_TC_BK) {
        const int kn = k0 + Q4_TC_BK;
        if (kn < ldk) {
            Q4_UNROLL
            for (int i = 0; i < 2; ++i) {
                const int  rg    = r0 + r_vec + i * 64;
                const int  tg    = t0 + r_vec + i * 64;
                const bool or_ok = rg < a.n_rows;
                const bool ot_ok = tg < a.mm.T;
                vah[i] = or_ok ? *reinterpret_cast<const uint4 *>(a.w16 + (int64_t) rg * ldk + kn + k_vec) : zero4;
                val[i] = or_ok ? *reinterpret_cast<const uint4 *>(a.w16_lo + (int64_t) rg * ldk + kn + k_vec) : zero4;
                vbh[i] = ot_ok ? *reinterpret_cast<const uint4 *>(a.x16 + (int64_t) tg * ldk + kn + k_vec) : zero4;
                vbl[i] = ot_ok ? *reinterpret_cast<const uint4 *>(a.x16_lo + (int64_t) tg * ldk + kn + k_vec) : zero4;
            }
        }

        const uint16_t * cur  = sm + (size_t) buf * STG;
        const uint16_t * smAh = cur;
        const uint16_t * smAl = cur + PNL;
        const uint16_t * smBh = cur + 2 * PNL;
        const uint16_t * smBl = cur + 3 * PNL;

        Q4_UNROLL
        for (int ks = 0; ks < Q4_TC_BK; ks += 16) {
            wm::fragment<wm::matrix_a, 16, 16, 16, __half, wm::row_major> afh[M_FRAGS];
            wm::fragment<wm::matrix_b, 16, 16, 16, __half, wm::col_major> bfh[N_FRAGS];
            Q4_UNROLL
            for (int mi = 0; mi < M_FRAGS; ++mi) {
                wm::load_matrix_sync(
                    afh[mi], reinterpret_cast<const __half *>(smAh + (size_t) (r_warp + mi * 16) * Q4_TC_STR + ks),
                    Q4_TC_STR);
            }
            Q4_UNROLL
            for (int ni = 0; ni < N_FRAGS; ++ni) {
                wm::load_matrix_sync(
                    bfh[ni], reinterpret_cast<const __half *>(smBh + (size_t) (c_warp + ni * 16) * Q4_TC_STR + ks),
                    Q4_TC_STR);
            }
            Q4_UNROLL
            for (int mi = 0; mi < M_FRAGS; ++mi) {
                Q4_UNROLL
                for (int ni = 0; ni < N_FRAGS; ++ni) {
                    wm::mma_sync(acc_hi[mi][ni], afh[mi], bfh[ni], acc_hi[mi][ni]);
                }
            }
            {
                wm::fragment<wm::matrix_b, 16, 16, 16, __half, wm::col_major> bfl[N_FRAGS];
                Q4_UNROLL
                for (int ni = 0; ni < N_FRAGS; ++ni) {
                    wm::load_matrix_sync(
                        bfl[ni], reinterpret_cast<const __half *>(smBl + (size_t) (c_warp + ni * 16) * Q4_TC_STR + ks),
                        Q4_TC_STR);
                }
                Q4_UNROLL
                for (int mi = 0; mi < M_FRAGS; ++mi) {
                    Q4_UNROLL
                    for (int ni = 0; ni < N_FRAGS; ++ni) {
                        wm::mma_sync(acc_lo[mi][ni], afh[mi], bfl[ni], acc_lo[mi][ni]);
                    }
                }
            }
            {
                wm::fragment<wm::matrix_a, 16, 16, 16, __half, wm::row_major> afl[M_FRAGS];
                Q4_UNROLL
                for (int mi = 0; mi < M_FRAGS; ++mi) {
                    wm::load_matrix_sync(
                        afl[mi], reinterpret_cast<const __half *>(smAl + (size_t) (r_warp + mi * 16) * Q4_TC_STR + ks),
                        Q4_TC_STR);
                }
                Q4_UNROLL
                for (int mi = 0; mi < M_FRAGS; ++mi) {
                    Q4_UNROLL
                    for (int ni = 0; ni < N_FRAGS; ++ni) {
                        wm::mma_sync(acc_lo[mi][ni], afl[mi], bfh[ni], acc_lo[mi][ni]);
                    }
                }
            }
        }

        if (kn < ldk) {
            const int  nxt = buf ^ 1;
            uint16_t * nb  = sm + (size_t) nxt * STG;
            Q4_UNROLL
            for (int i = 0; i < 2; ++i) {
                const int rl = r_vec + i * 64;
                *reinterpret_cast<uint4 *>(nb + 0 * PNL + (size_t) rl * Q4_TC_STR + k_vec) = vah[i];
                *reinterpret_cast<uint4 *>(nb + 1 * PNL + (size_t) rl * Q4_TC_STR + k_vec) = val[i];
                *reinterpret_cast<uint4 *>(nb + 2 * PNL + (size_t) rl * Q4_TC_STR + k_vec) = vbh[i];
                *reinterpret_cast<uint4 *>(nb + 3 * PNL + (size_t) rl * Q4_TC_STR + k_vec) = vbl[i];
            }
            q4_sync(it);
            buf = nxt;
        }
    }

    q4_sync(it);
    float *    wbuf  = reinterpret_cast<float *>(lds) + (size_t) wrp * 256;
    const bool is_f8 = a.is_f8 != 0;
    Q4_UNROLL
    for (int mi = 0; mi < M_FRAGS; ++mi) {
        Q4_UNROLL
        for (int ni = 0; ni < N_FRAGS; ++ni) {
            Q4_UNROLL
            for (int t = 0; t < acc_hi[mi][ni].num_elements; ++t) {
                acc_hi[mi][ni].x[t] = acc_hi[mi][ni].x[t] + acc_lo[mi][ni].x[t] * (1.0f / 2048.0f);
            }
            wm::store_matrix_sync(wbuf, acc_hi[mi][ni], 16, wm::mem_col_major);
            const int rb = r0 + r_warp + mi * 16;
            const int tb = t0 + c_warp + ni * 16;
            Q4_UNROLL
            for (int k = 0; k < 8; ++k) {
                const int o  = k * 32 + lane;
                const int rl = rb + (o & 15);
                const int t  = tb + (o >> 4);
                if (rl < a.n_rows && t < a.mm.T) {
                    const float v = wbuf[o] * (a.inv_wr[rl] * a.inv_cs[t]);
                    q4k_tc_store(a.mm, a.row_off + rl, t, v, is_f8);
                }
            }
            __syncwarp();
        }
    }
}

// Volta/Turing WMMA fused 4-stream HC up-mix (BM = 128 = 4 streams x 32 channels, BN = 64 tokens, 256 threads).
// Eliminates the b.hc_gate global round-trip and 4x strip launches. Needs 32768 B dynamic SMEM.
Q4_DEV void q4k_tc_mix4_wmma(const q4_item & it, unsigned char * lds, const q4a_tc_gemm & a,
                             const float * xn, int ldx) {
    namespace wm      = nvcuda::wmma;
    constexpr int BM  = 128;
    constexpr int BN  = 64;

    const int tid    = it.tid();
    const int wrp    = q4_warp_id(it);
    const int lane   = q4_lane(it);
    const int n_embd = a.n_rows >> 2;
    const int c0     = it.bx() * 32;
    const int t0     = it.by() * BN;
    const int ldk    = a.ldk;
    const int r_vec  = tid >> 2;
    const int k_vec  = (tid & 3) * 8;

    uint16_t * smA[2];
    uint16_t * smB[2];
    smA[0] = reinterpret_cast<uint16_t *>(lds);
    smB[0] = smA[0] + (size_t) BM * Q4_TC_STR;
    smA[1] = smB[0] + (size_t) BN * Q4_TC_STR;
    smB[1] = smA[1] + (size_t) BM * Q4_TC_STR;

    wm::fragment<wm::accumulator, 16, 16, 16, float> acc[4];
    Q4_UNROLL
    for (int s = 0; s < 4; ++s) {
        wm::fill_fragment(acc[s], 0.0f);
    }

    const uint4 zero4 = make_uint4(0u, 0u, 0u, 0u);
    uint4       wa[2];
    uint4       xb;

    auto load_w = [&](int k0) {
        Q4_UNROLL
        for (int i = 0; i < 2; ++i) {
            const int rl = r_vec + i * 64;
            const int st = rl >> 5;
            const int lc = rl & 31;
            const int rg = st * n_embd + c0 + lc;
            wa[i]        = (c0 + lc < n_embd)
                               ? *reinterpret_cast<const uint4 *>(a.w16 + (int64_t) rg * ldk + k0 + k_vec)
                               : zero4;
        }
    };
    const int  tg   = t0 + r_vec;
    const bool ok_t = tg < a.mm.T;

    if (ldk > 0) {
        load_w(0);
        xb = ok_t ? *reinterpret_cast<const uint4 *>(a.x16 + (int64_t) tg * ldk + k_vec) : zero4;
        *reinterpret_cast<uint4 *>(smA[0] + (size_t) r_vec * Q4_TC_STR + k_vec)        = wa[0];
        *reinterpret_cast<uint4 *>(smA[0] + (size_t) (r_vec + 64) * Q4_TC_STR + k_vec) = wa[1];
        *reinterpret_cast<uint4 *>(smB[0] + (size_t) r_vec * Q4_TC_STR + k_vec)        = xb;
        q4_sync(it);
    }

    const int c_warp = (wrp & 1) * 16;
    const int t_warp = (wrp >> 1) * 16;
    int       buf    = 0;

    for (int k0 = 0; k0 < ldk; k0 += Q4_TC_BK) {
        const int kn = k0 + Q4_TC_BK;
        if (kn < ldk) {
            load_w(kn);
            xb = ok_t ? *reinterpret_cast<const uint4 *>(a.x16 + (int64_t) tg * ldk + kn + k_vec) : zero4;
        }

        const uint16_t * curA = smA[buf];
        const uint16_t * curB = smB[buf];
        Q4_UNROLL
        for (int ks = 0; ks < Q4_TC_BK; ks += 16) {
            wm::fragment<wm::matrix_b, 16, 16, 16, __half, wm::col_major> bf;
            wm::load_matrix_sync(bf, reinterpret_cast<const __half *>(curB + (size_t) t_warp * Q4_TC_STR + ks),
                                 Q4_TC_STR);
            Q4_UNROLL
            for (int s = 0; s < 4; ++s) {
                wm::fragment<wm::matrix_a, 16, 16, 16, __half, wm::row_major> af;
                wm::load_matrix_sync(
                    af, reinterpret_cast<const __half *>(curA + (size_t) (s * 32 + c_warp) * Q4_TC_STR + ks),
                    Q4_TC_STR);
                wm::mma_sync(acc[s], af, bf, acc[s]);
            }
        }

        if (kn < ldk) {
            const int nxt = buf ^ 1;
            *reinterpret_cast<uint4 *>(smA[nxt] + (size_t) r_vec * Q4_TC_STR + k_vec)        = wa[0];
            *reinterpret_cast<uint4 *>(smA[nxt] + (size_t) (r_vec + 64) * Q4_TC_STR + k_vec) = wa[1];
            *reinterpret_cast<uint4 *>(smB[nxt] + (size_t) r_vec * Q4_TC_STR + k_vec)        = xb;
            q4_sync(it);
            buf = nxt;
        }
    }

    q4_sync(it);
    float * wbuf = reinterpret_cast<float *>(lds) + (size_t) wrp * 1024;
    Q4_UNROLL
    for (int s = 0; s < 4; ++s) {
        wm::store_matrix_sync(wbuf + (size_t) s * 256, acc[s], 16, wm::mem_col_major);
    }
    const int cb = c0 + c_warp;
    const int tb = t0 + t_warp;
    Q4_UNROLL
    for (int k = 0; k < 8; ++k) {
        const int o = k * 32 + lane;
        const int c = cb + (o & 15);
        const int t = tb + (o >> 4);
        if (c < n_embd && t < a.mm.T) {
            const float csa = a.inv_cs[t] * a.mm.alpha;
            float       sum = 0.0f;
            Q4_UNROLL
            for (int s = 0; s < 4; ++s) {
                const int   r    = s * n_embd + c;
                const float gate = wbuf[(size_t) s * 256 + o] * a.inv_wr[r] * csa;
                sum              = sum + xn[(int64_t) t * ldx + r] * q4x_sigmoid(gate);
            }
            a.mm.y[(int64_t) t * a.mm.ldy + c] = sum * 0.25f;
        }
    }
}
#endif

#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700 && __CUDA_ARCH__ < 750
// ----------------------------------------------------------------------------------------------------------------
// Volta (sm_70) native HMMA.884 Direct-BF16 prompt GEMM, fused 4-stream HC up-mix, and fused HC down+inject kernels
// (MAYA_Q4_GPU_KERNELS2, probed per device: the m8n8k4 matrix instruction, has_hmma884).

static __device__ __forceinline__ void q4k_tc_v70_mma884(
    float & d0, float & d1, float & d2, float & d3, float & d4, float & d5, float & d6, float & d7,
    uint32_t a0, uint32_t a1, uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, {%0,%1,%2,%3,%4,%5,%6,%7};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3), "+f"(d4), "+f"(d5), "+f"(d6), "+f"(d7)
        : "r"(a0), "r"(a1), "r"(b0), "r"(b1));
}

static __device__ __forceinline__ int32_t q4k_tc_v70_swz32(int32_t row, int32_t col8) {
    return (row << 5) + ((col8 ^ (row & 3)) << 3);
}

static __device__ __forceinline__ uint32_t q4k_tc_v70_bf16x2_to_f16x2(uint32_t b, uint32_t & ovf) {
    const uint32_t b0 = b & 0xffffu;
    const uint32_t b1 = b >> 16;
    ovf |= (uint32_t) ((b0 & 0x7fffu) >= 0x4680u) | (uint32_t) ((b1 & 0x7fffu) >= 0x4680u);
    const __half2 h = __floats2half2_rn(__uint_as_float(b0 << 16), __uint_as_float(b1 << 16));
    return *reinterpret_cast<const uint32_t *>(&h);
}

static __device__ __forceinline__ uint32_t q4k_tc_v70_bf16x2_to_f16x2_sc(uint32_t b, float sc) {
    const float   f0 = __uint_as_float((b & 0xffffu) << 16) * sc;
    const float   f1 = __uint_as_float(b & 0xffff0000u) * sc;
    const __half2 h  = __floats2half2_rn(f0, f1);
    return *reinterpret_cast<const uint32_t *>(&h);
}

static __device__ __forceinline__ uint4 q4k_tc_v70_bf16x8(uint4 b, uint32_t & ovf) {
    return make_uint4(q4k_tc_v70_bf16x2_to_f16x2(b.x, ovf), q4k_tc_v70_bf16x2_to_f16x2(b.y, ovf),
                      q4k_tc_v70_bf16x2_to_f16x2(b.z, ovf), q4k_tc_v70_bf16x2_to_f16x2(b.w, ovf));
}

static __device__ __forceinline__ uint4 q4k_tc_v70_bf16x8_sc(uint4 b, float sc) {
    return make_uint4(q4k_tc_v70_bf16x2_to_f16x2_sc(b.x, sc), q4k_tc_v70_bf16x2_to_f16x2_sc(b.y, sc),
                      q4k_tc_v70_bf16x2_to_f16x2_sc(b.z, sc), q4k_tc_v70_bf16x2_to_f16x2_sc(b.w, sc));
}

static __device__ __forceinline__ uint4 q4k_tc_v70_i8x8(uint4 b, float sg, uint32_t & ovf) {
    // Branchless exact int8 -> FP16 via 0x4c00 (16 + u8/64 = 18 + i8/64) and (sg * 64.0f).
    // Exact full 10-bit FP16 precision for all |sg| in [2^-20, 128); |sg| >= 128 triggers SCALED retry.
    const float    asg  = fabsf(sg);
    ovf |= (uint32_t) (asg >= 128.0f);
    const uint32_t q0   = b.x ^ 0x80808080u;
    const uint32_t q1   = b.y ^ 0x80808080u;
    const __half2  bias = __halves2half2(__ushort_as_half(0x4c80u), __ushort_as_half(0x4c80u));
    const __half2  hsg  = __float2half2_rn(sg * 64.0f);
    const uint32_t p0   = __byte_perm(q0, 0x4c004c00u, 0x5150u);
    const uint32_t p1   = __byte_perm(q0, 0x4c004c00u, 0x5352u);
    const uint32_t p2   = __byte_perm(q1, 0x4c004c00u, 0x5150u);
    const uint32_t p3   = __byte_perm(q1, 0x4c004c00u, 0x5352u);
    const __half2  h0   = __hmul2(__hsub2(*reinterpret_cast<const __half2 *>(&p0), bias), hsg);
    const __half2  h1   = __hmul2(__hsub2(*reinterpret_cast<const __half2 *>(&p1), bias), hsg);
    const __half2  h2   = __hmul2(__hsub2(*reinterpret_cast<const __half2 *>(&p2), bias), hsg);
    const __half2  h3   = __hmul2(__hsub2(*reinterpret_cast<const __half2 *>(&p3), bias), hsg);
    return make_uint4(*reinterpret_cast<const uint32_t *>(&h0), *reinterpret_cast<const uint32_t *>(&h1),
                      *reinterpret_cast<const uint32_t *>(&h2), *reinterpret_cast<const uint32_t *>(&h3));
}

template <bool IS_I8>
static __device__ __forceinline__ void q4k_tc_v70_load_w8(
    const uint8_t * w_data, uint64_t row_bytes, int n_in, int rg, int n_rows, int k0, int k_vec,
    uint4 & wv, float & wsg) {
    if (rg < n_rows) {
        const uint8_t * row = w_data + (uint64_t) rg * row_bytes;
        if constexpr (IS_I8) {
            const uint2 q = *reinterpret_cast<const uint2 *>(row + k0 + k_vec);
            wv            = make_uint4(q.x, q.y, 0u, 0u);
            if ((k0 & 127) == 0) {
                wsg = reinterpret_cast<const float *>(row + n_in)[k0 >> 7];
            }
        } else {
            wv  = *reinterpret_cast<const uint4 *>(row + (size_t) (k0 + k_vec) * 2u);
            wsg = 1.0f;
        }
    } else {
        wv  = make_uint4(0u, 0u, 0u, 0u);
        wsg = 0.0f;
    }
}

template <bool IS_I8, bool SCALED>
static __device__ __forceinline__ uint4 q4k_tc_v70_conv_w8(uint4 wv, float wsg, float r_sc, uint32_t & ovf) {
    if constexpr (IS_I8) {
        if constexpr (SCALED) {
            uint32_t dummy = 0u;
            return q4k_tc_v70_i8x8(wv, wsg * r_sc, dummy);
        } else {
            return q4k_tc_v70_i8x8(wv, wsg, ovf);
        }
    } else {
        if constexpr (SCALED) {
            return q4k_tc_v70_bf16x8_sc(wv, r_sc);
        } else {
            return q4k_tc_v70_bf16x8(wv, ovf);
        }
    }
}

template <bool IS_I8>
static __device__ __forceinline__ float q4k_tc_v70_row_amax(const uint8_t * row, int n_in, int lane) {
    float m = 0.0f;
    if constexpr (IS_I8) {
        const int    ng = n_in >> 7;
        const float * sc = reinterpret_cast<const float *>(row + n_in);
        for (int g = lane; g < ng; g += 32) {
            m = fmaxf(m, fabsf(sc[g]) * 127.0f);
        }
    } else {
        const uint16_t * rp = reinterpret_cast<const uint16_t *>(row);
        for (int k = lane; k < n_in; k += 32) {
            m = fmaxf(m, fabsf(__uint_as_float((uint32_t) rp[k] << 16)));
        }
    }
    Q4_UNROLL for (int d = 16; d > 0; d >>= 1) {
        m = fmaxf(m, __shfl_down_sync(0xffffffffu, m, d));
    }
    return m;
}

template <int BM, int BN, bool SCALED, bool IS_I8 = false, int NT = Q4_TC_NT>
Q4_DEV bool q4k_tc_hgemm_v70_bf16_tile(const q4_item & it, unsigned char * lds, const q4a_tc_gemm & a,
                                       const float * inv_wr_sm) {
    static_assert(BM == 32 || BM == 64 || BM == 128, "q4k_tc_hgemm_v70_bf16: BM is 32, 64, or 128");
    static_assert(BN == 16 || BN == 32 || BN == 64 || BN == 128, "q4k_tc_hgemm_v70_bf16: BN is 16, 32, 64, or 128");
    static_assert(NT == 64 || NT == 256, "q4k_tc_hgemm_v70_bf16: NT is 64 or 256");
    constexpr int NW     = NT / 32;
    constexpr int R_STEP = NT / 4;
    constexpr int WT     = (BN == 128) ? 4 : (BN == 16 ? 1 : 2);
    constexpr int WR     = NW / WT;
    constexpr int MT     = BN / (WT * 16);
    constexpr int MR     = BM / (WR * 16);
    constexpr int X_VEC  = (BN + R_STEP - 1) / R_STEP;
    constexpr int W_VEC  = BM / R_STEP;

    const int tid  = it.tid();
    const int wid  = tid >> 5;
    const int lane = tid & 31;
    int       r0, t0;
    q4k_tc_fp22_origin<BM, BN>(it, a, r0, t0);

    const int       n_in      = a.mm.w.n_in;
    const int       ldk       = a.ldk;
    const uint64_t  w_rb      = a.mm.w.row_bytes;
    const uint8_t * w_data    = a.mm.w.data;
    const int       r_vec     = tid >> 2;
    const int       k_col8    = tid & 3;
    const int       k_vec     = k_col8 << 3;
    const int       a_row_off = (lane & 3) + ((lane & 16) ? 4 : 0) + ((lane & 4) ? 8 : 0);
    const int       b_row_off = (lane & 3) + ((lane & 16) ? 4 : 0) + ((lane & 8) ? 8 : 0);
    const int       wt        = (wid % WT) * (MT * 16);
    const int       wr        = (wid / WT) * (MR * 16);

    constexpr size_t X_H     = (size_t) BN * 32u;
    constexpr size_t STG_H   = (size_t) (BN + BM) * 32u;
    uint16_t * const sm_base = reinterpret_cast<uint16_t *>(lds);

    float c[MT][MR][8];
    Q4_UNROLL for (int i = 0; i < MT; ++i) {
        Q4_UNROLL for (int j = 0; j < MR; ++j) {
            Q4_UNROLL for (int e = 0; e < 8; ++e) {
                c[i][j][e] = 0.0f;
            }
        }
    }

    float w_sc[W_VEC];
    if constexpr (SCALED) {
        Q4_UNROLL for (int i = 0; i < W_VEC; ++i) {
            w_sc[i] = 1.0f / inv_wr_sm[r_vec + i * R_STEP];
        }
    } else {
        Q4_UNROLL for (int i = 0; i < W_VEC; ++i) {
            w_sc[i] = 1.0f;
        }
    }

    const uint4 zero4 = make_uint4(0u, 0u, 0u, 0u);
    uint4       xv[X_VEC];
    uint4       wv[W_VEC];
    float       wsg[W_VEC];
    uint32_t    ovf = 0u;

    auto load_g = [&](int k0) {
        Q4_UNROLL for (int i = 0; i < X_VEC; ++i) {
            const int cl = r_vec + i * R_STEP;
            if (cl < BN) {
                const int tg = t0 + cl;
                xv[i]        = (tg < a.mm.T) ? *reinterpret_cast<const uint4 *>(a.x16 + (int64_t) tg * ldk + k0 + k_vec)
                                             : zero4;
            }
        }
        Q4_UNROLL for (int i = 0; i < W_VEC; ++i) {
            const int rg = r0 + r_vec + i * R_STEP;
            q4k_tc_v70_load_w8<IS_I8>(w_data, w_rb, n_in, rg, a.n_rows, k0, k_vec, wv[i], wsg[i]);
        }
    };
    auto store_sm = [&](int buf) {
        uint16_t * const sx = sm_base + (size_t) buf * STG_H;
        uint16_t * const sw = sx + X_H;
        Q4_UNROLL for (int i = 0; i < X_VEC; ++i) {
            const int cl = r_vec + i * R_STEP;
            if (cl < BN) {
                *reinterpret_cast<uint4 *>(sx + q4k_tc_v70_swz32(cl, k_col8)) = xv[i];
            }
        }
        Q4_UNROLL for (int i = 0; i < W_VEC; ++i) {
            *reinterpret_cast<uint4 *>(sw + q4k_tc_v70_swz32(r_vec + i * R_STEP, k_col8)) =
                q4k_tc_v70_conv_w8<IS_I8, SCALED>(wv[i], wsg[i], w_sc[i], ovf);
        }
    };

    if (n_in > 0) {
        load_g(0);
        store_sm(0);
        q4_sync(it);
    }

    int buf = 0;
    for (int k0 = 0; k0 < n_in; k0 += 32) {
        const int kn = k0 + 32;
        if (kn < n_in) {
            load_g(kn);
        }

        const uint16_t * curX = sm_base + (size_t) buf * STG_H;
        const uint16_t * curW = curX + X_H;
        if (r0 + wr < a.n_rows && t0 + wt < a.mm.T) {
            #pragma unroll 1
            for (int kc = 0; kc < 4; ++kc) {
                uint4 af[MT];
                Q4_UNROLL for (int i = 0; i < MT; ++i) {
                    af[i] = *reinterpret_cast<const uint4 *>(curX + q4k_tc_v70_swz32(wt + i * 16 + a_row_off, kc));
                }
                Q4_UNROLL for (int j = 0; j < MR; ++j) {
                    const uint4 bf = *reinterpret_cast<const uint4 *>(curW + q4k_tc_v70_swz32(wr + j * 16 + b_row_off, kc));
                    Q4_UNROLL for (int i = 0; i < MT; ++i) {
                        q4k_tc_v70_mma884(c[i][j][0], c[i][j][1], c[i][j][2], c[i][j][3],
                                          c[i][j][4], c[i][j][5], c[i][j][6], c[i][j][7],
                                          af[i].x, af[i].y, bf.x, bf.y);
                        q4k_tc_v70_mma884(c[i][j][0], c[i][j][1], c[i][j][2], c[i][j][3],
                                          c[i][j][4], c[i][j][5], c[i][j][6], c[i][j][7],
                                          af[i].z, af[i].w, bf.z, bf.w);
                    }
                }
            }
        }

        if (kn < n_in) {
            const int nxt = buf ^ 1;
            store_sm(nxt);
            q4_sync(it);
            buf = nxt;
        }
    }

    if constexpr (!SCALED) {
        if (__syncthreads_or(ovf != 0u)) {
            return false;
        }
    }

    const int d_a = (lane & 1) + ((lane & 16) ? 4 : 0) + ((lane & 4) ? 8 : 0);
    const int d_b = ((lane & 2) ? 2 : 0) + ((lane & 8) ? 8 : 0);
    Q4_UNROLL for (int i = 0; i < MT; ++i) {
        const int   t_lo   = t0 + wt + i * 16 + d_a;
        const int   t_hi   = t_lo + 2;
        const bool  ok_lo  = t_lo < a.mm.T;
        const bool  ok_hi  = t_hi < a.mm.T;
        const float ics_lo = ok_lo ? a.inv_cs[t_lo] : 0.0f;
        const float ics_hi = ok_hi ? a.inv_cs[t_hi] : 0.0f;
        Q4_UNROLL for (int j = 0; j < MR; ++j) {
            const int rlb = wr + j * 16 + d_b;
            const int rb  = r0 + rlb;
            const int roffs[4] = {0, 1, 4, 5};
            const int e_lo[4]  = {0, 1, 4, 5};
            const int e_hi[4]  = {2, 3, 6, 7};
            Q4_UNROLL for (int q = 0; q < 4; ++q) {
                const int r = rb + roffs[q];
                if (r < a.n_rows) {
                    const float iwr = SCALED ? inv_wr_sm[rlb + roffs[q]] : 1.0f;
                    if (ok_lo) {
                        q4k_tc_store(a.mm, a.row_off + r, t_lo, c[i][j][e_lo[q]] * iwr * ics_lo, false);
                    }
                    if (ok_hi) {
                        q4k_tc_store(a.mm, a.row_off + r, t_hi, c[i][j][e_hi[q]] * iwr * ics_hi, false);
                    }
                }
            }
        }
    }
    return true;
}

template <int BM, int BN, bool IS_I8 = false, int NT = Q4_TC_NT>
Q4_DEV void q4k_tc_hgemm_v70_bf16(const q4_item & it, unsigned char * lds, const q4a_tc_gemm & a) {
    if (q4k_tc_hgemm_v70_bf16_tile<BM, BN, false, IS_I8, NT>(it, lds, a, nullptr)) {
        return;
    }
    float * inv_wr_sm = reinterpret_cast<float *>(lds + 2u * (size_t) (BM + BN) * 32u * sizeof(uint16_t));
    int     r0, t0;
    q4k_tc_fp22_origin<BM, BN>(it, a, r0, t0);
    constexpr int nw   = NT / 32;
    const int     wid  = it.tid() >> 5;
    const int     lane = it.tid() & 31;
    for (int rl = wid; rl < BM; rl += nw) {
        const int rg = r0 + rl;
        const float m = (rg < a.n_rows) ? q4k_tc_v70_row_amax<IS_I8>(a.mm.w.data + (uint64_t) rg * a.mm.w.row_bytes,
                                                                     a.mm.w.n_in, lane)
                                        : 0.0f;
        if (lane == 0) {
            inv_wr_sm[rl] = q4k_pow2(q4k_f16_expo(m));
        }
    }
    q4_sync(it);
    q4k_tc_hgemm_v70_bf16_tile<BM, BN, true, IS_I8, NT>(it, lds, a, inv_wr_sm);
}

// Volta HMMA.884 fused 4-stream HC up-mix reading BF16 weights directly (BE=32 -> BM=128, BN=128, BK=32, 32.5 KiB SMEM).
// L2-swizzled channel strips (swz along c0) keep the 4-stream weights pinned in L2 across all token tiles.
Q4_DEV void q4k_tc_mix4_v70_origin(const q4_item & it, const q4a_tc_gemm & a, int & c0, int & t0) {
    const int n_embd = a.n_rows >> 2;
    const int nc     = (n_embd + 31) / 32;
    const int nt     = (a.mm.T + 127) / 128;
    const int swz    = a.swz > 0 ? a.swz : 4;
    if (nc > 1 && nt > 1) {
        const int     g        = swz < nc ? swz : nc;
        const int64_t idx      = (int64_t) it.by() * nc + it.bx();
        const int64_t strip_sz = (int64_t) g * nt;
        const int     strip    = (int) (idx / strip_sz);
        const int     rem      = (int) (idx - (int64_t) strip * strip_sz);
        const int     bx_base  = strip * g;
        const int     w_strip  = (nc - bx_base < g) ? (nc - bx_base) : g;
        c0                     = (bx_base + (rem % w_strip)) * 32;
        t0                     = (rem / w_strip) * 128;
    } else {
        c0 = it.bx() * 32;
        t0 = it.by() * 128;
    }
}

template <bool SCALED, bool IS_I8 = false>
Q4_DEV bool q4k_tc_mix4_v70_bf16_tile(const q4_item & it, unsigned char * lds, const q4a_tc_gemm & a,
                                      const float * xn, int ldx, const float * inv_wr_sm) {
    constexpr int BM = 128;
    constexpr int BN = 128;

    const int       tid       = it.tid();
    const int       wid       = tid >> 5;
    const int       lane      = tid & 31;
    const int       n_embd    = a.n_rows >> 2;
    int             c0, t0;
    q4k_tc_mix4_v70_origin(it, a, c0, t0);
    const int       n_in      = a.mm.w.n_in;
    const int       ldk       = a.ldk;
    const uint64_t  w_rb      = a.mm.w.row_bytes;
    const uint8_t * w_data    = a.mm.w.data;
    const int       r_vec     = tid >> 2;
    const int       k_col8    = tid & 3;
    const int       k_vec     = k_col8 << 3;
    const int       a_row_off = (lane & 3) + ((lane & 16) ? 4 : 0) + ((lane & 4) ? 8 : 0);
    const int       b_row_off = (lane & 3) + ((lane & 16) ? 4 : 0) + ((lane & 8) ? 8 : 0);
    const int       wt        = (wid >> 1) * 32;  // 4 token groups x 32 tokens (MT = 2)
    const int       we        = (wid & 1) * 16;   // 2 channel groups x 16 channels

    constexpr size_t X_H     = (size_t) BN * 32u;
    constexpr size_t STG_H   = (size_t) (BN + BM) * 32u;
    uint16_t * const sm_base = reinterpret_cast<uint16_t *>(lds);

    float c[2][4][8];
    Q4_UNROLL for (int m = 0; m < 2; ++m) {
        Q4_UNROLL for (int s = 0; s < 4; ++s) {
            Q4_UNROLL for (int e = 0; e < 8; ++e) {
                c[m][s][e] = 0.0f;
            }
        }
    }

    float w_sc[2] = {1.0f, 1.0f};
    if constexpr (SCALED) {
        w_sc[0] = 1.0f / inv_wr_sm[r_vec];
        w_sc[1] = 1.0f / inv_wr_sm[r_vec + 64];
    }

    const uint4 zero4 = make_uint4(0u, 0u, 0u, 0u);
    uint4       xv[2], wv[2];
    float       wsg[2];
    uint32_t    ovf = 0u;

    auto load_g = [&](int k0) {
        Q4_UNROLL for (int i = 0; i < 2; ++i) {
            const int tg = t0 + r_vec + i * 64;
            xv[i]        = (tg < a.mm.T) ? *reinterpret_cast<const uint4 *>(a.x16 + (int64_t) tg * ldk + k0 + k_vec)
                                         : zero4;
        }
        Q4_UNROLL for (int i = 0; i < 2; ++i) {
            const int rl = r_vec + i * 64;
            const int st = rl >> 5;
            const int lc = rl & 31;
            const int rg = (c0 + lc < n_embd) ? (st * n_embd + c0 + lc) : a.n_rows;
            q4k_tc_v70_load_w8<IS_I8>(w_data, w_rb, n_in, rg, a.n_rows, k0, k_vec, wv[i], wsg[i]);
        }
    };
    auto store_sm = [&](int buf) {
        uint16_t * const sx = sm_base + (size_t) buf * STG_H;
        uint16_t * const sw = sx + X_H;
        Q4_UNROLL for (int i = 0; i < 2; ++i) {
            *reinterpret_cast<uint4 *>(sx + q4k_tc_v70_swz32(r_vec + i * 64, k_col8)) = xv[i];
        }
        Q4_UNROLL for (int i = 0; i < 2; ++i) {
            *reinterpret_cast<uint4 *>(sw + q4k_tc_v70_swz32(r_vec + i * 64, k_col8)) =
                q4k_tc_v70_conv_w8<IS_I8, SCALED>(wv[i], wsg[i], w_sc[i], ovf);
        }
    };

    if (n_in > 0) {
        load_g(0);
        store_sm(0);
        q4_sync(it);
    }

    int buf = 0;
    for (int k0 = 0; k0 < n_in; k0 += 32) {
        const int kn = k0 + 32;
        if (kn < n_in) {
            load_g(kn);
        }

        const uint16_t * curX = sm_base + (size_t) buf * STG_H;
        const uint16_t * curW = curX + X_H;
        #pragma unroll 1
        for (int kc = 0; kc < 4; ++kc) {
            const uint4 af0 = *reinterpret_cast<const uint4 *>(curX + q4k_tc_v70_swz32(wt + 0 + a_row_off, kc));
            const uint4 af1 = *reinterpret_cast<const uint4 *>(curX + q4k_tc_v70_swz32(wt + 16 + a_row_off, kc));
            Q4_UNROLL for (int s = 0; s < 4; ++s) {
                const uint4 bf =
                    *reinterpret_cast<const uint4 *>(curW + q4k_tc_v70_swz32(s * 32 + we + b_row_off, kc));
                q4k_tc_v70_mma884(c[0][s][0], c[0][s][1], c[0][s][2], c[0][s][3],
                                  c[0][s][4], c[0][s][5], c[0][s][6], c[0][s][7],
                                  af0.x, af0.y, bf.x, bf.y);
                q4k_tc_v70_mma884(c[1][s][0], c[1][s][1], c[1][s][2], c[1][s][3],
                                  c[1][s][4], c[1][s][5], c[1][s][6], c[1][s][7],
                                  af1.x, af1.y, bf.x, bf.y);
                q4k_tc_v70_mma884(c[0][s][0], c[0][s][1], c[0][s][2], c[0][s][3],
                                  c[0][s][4], c[0][s][5], c[0][s][6], c[0][s][7],
                                  af0.z, af0.w, bf.z, bf.w);
                q4k_tc_v70_mma884(c[1][s][0], c[1][s][1], c[1][s][2], c[1][s][3],
                                  c[1][s][4], c[1][s][5], c[1][s][6], c[1][s][7],
                                  af1.z, af1.w, bf.z, bf.w);
            }
        }

        if (kn < n_in) {
            const int nxt = buf ^ 1;
            store_sm(nxt);
            q4_sync(it);
            buf = nxt;
        }
    }

    if constexpr (!SCALED) {
        if (__syncthreads_or(ovf != 0u)) {
            return false;
        }
    }

    auto fast_sig = [](float g) -> float { return 1.0f / (1.0f + __expf(-g)); };
    const int d_a = (lane & 1) + ((lane & 16) ? 4 : 0) + ((lane & 4) ? 8 : 0);
    const int d_b = ((lane & 2) ? 2 : 0) + ((lane & 8) ? 8 : 0);
    const int cb  = c0 + we + d_b;
    const int lb  = we + d_b;
    // Direct float2 vectorized register-to-global epilogue (cb is always even, zero SMEM bounce, zero barrier).
    Q4_UNROLL for (int m = 0; m < 2; ++m) {
        const int ts[2] = {t0 + wt + m * 16 + d_a, t0 + wt + m * 16 + d_a + 2};
        Q4_UNROLL for (int th = 0; th < 2; ++th) {
            const int t = ts[th];
            if (t < a.mm.T) {
                const float   csa = a.inv_cs[t] * a.mm.alpha;
                const float * xp  = xn + (int64_t) t * ldx;
                float *       yp  = a.mm.y + (int64_t) t * a.mm.ldy;
                const int     eo0 = th * 2;
                const int     eo4 = 4 + th * 2;
                if (cb + 1 < n_embd) {
                    float s0 = 0.0f, s1 = 0.0f;
                    Q4_UNROLL for (int s = 0; s < 4; ++s) {
                        const float2 xv2 = *reinterpret_cast<const float2 *>(xp + (int64_t) s * n_embd + cb);
                        const float  iw0 = SCALED ? inv_wr_sm[s * 32 + lb + 0] : 1.0f;
                        const float  iw1 = SCALED ? inv_wr_sm[s * 32 + lb + 1] : 1.0f;
                        s0               = s0 + xv2.x * fast_sig(c[m][s][eo0 + 0] * iw0 * csa);
                        s1               = s1 + xv2.y * fast_sig(c[m][s][eo0 + 1] * iw1 * csa);
                    }
                    *reinterpret_cast<float2 *>(yp + cb) = make_float2(s0 * 0.25f, s1 * 0.25f);
                }
                if (cb + 5 < n_embd) {
                    float s4 = 0.0f, s5 = 0.0f;
                    Q4_UNROLL for (int s = 0; s < 4; ++s) {
                        const float2 xv2 = *reinterpret_cast<const float2 *>(xp + (int64_t) s * n_embd + cb + 4);
                        const float  iw4 = SCALED ? inv_wr_sm[s * 32 + lb + 4] : 1.0f;
                        const float  iw5 = SCALED ? inv_wr_sm[s * 32 + lb + 5] : 1.0f;
                        s4               = s4 + xv2.x * fast_sig(c[m][s][eo4 + 0] * iw4 * csa);
                        s5               = s5 + xv2.y * fast_sig(c[m][s][eo4 + 1] * iw5 * csa);
                    }
                    *reinterpret_cast<float2 *>(yp + cb + 4) = make_float2(s4 * 0.25f, s5 * 0.25f);
                }
            }
        }
    }
    return true;
}

template <bool IS_I8 = false>
Q4_DEV void q4k_tc_mix4_v70_bf16(const q4_item & it, unsigned char * lds, const q4a_tc_gemm & a,
                                 const float * xn, int ldx) {
    if (q4k_tc_mix4_v70_bf16_tile<false, IS_I8>(it, lds, a, xn, ldx, nullptr)) {
        return;
    }
    float *   inv_wr_sm = reinterpret_cast<float *>(lds + 32768u);
    const int wid       = it.tid() >> 5;
    const int lane      = it.tid() & 31;
    const int n_embd    = a.n_rows >> 2;
    int       c0, t0;
    q4k_tc_mix4_v70_origin(it, a, c0, t0);
    for (int rl = wid; rl < 128; rl += 8) {
        const int   st = rl >> 5;
        const int   lc = rl & 31;
        const int   rg = st * n_embd + c0 + lc;
        const float m  = (c0 + lc < n_embd) ? q4k_tc_v70_row_amax<IS_I8>(a.mm.w.data + (uint64_t) rg * a.mm.w.row_bytes,
                                                                         a.mm.w.n_in, lane)
                                            : 0.0f;
        if (lane == 0) {
            inv_wr_sm[rl] = q4k_pow2(q4k_f16_expo(m));
        }
    }
    q4_sync(it);
    q4k_tc_mix4_v70_bf16_tile<true, IS_I8>(it, lds, a, xn, ldx, inv_wr_sm);
}

// Volta HMMA.884 fused HC down (BM=128) + inject (<= 16 rows on bx==0) reading pre-converted x16 ONCE across both
// matrices and BF16 or T_I8G128 weights directly (BN in {32, 64} tokens/CTA: BN=32 halves accumulators and doubles
// CTAs so 256x2048 fills 80+ SMs at 128 CTAs with 22.5 KiB SMEM).
template <bool SCALED>
static __device__ __forceinline__ uint4 q4k_tc_v70_f32x8_to_h8(float4 f0, float4 f1, float x_sc, uint32_t & ovf) {
    if constexpr (SCALED) {
        f0.x *= x_sc; f0.y *= x_sc; f0.z *= x_sc; f0.w *= x_sc;
        f1.x *= x_sc; f1.y *= x_sc; f1.z *= x_sc; f1.w *= x_sc;
    } else {
        const float m0 = fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f0.z), fabsf(f0.w)));
        const float m1 = fmaxf(fmaxf(fabsf(f1.x), fabsf(f1.y)), fmaxf(fabsf(f1.z), fabsf(f1.w)));
        ovf |= (uint32_t) (fmaxf(m0, m1) >= 32768.0f);
    }
    const __half2 h0 = __float22half2_rn(make_float2(f0.x, f0.y));
    const __half2 h1 = __float22half2_rn(make_float2(f0.z, f0.w));
    const __half2 h2 = __float22half2_rn(make_float2(f1.x, f1.y));
    const __half2 h3 = __float22half2_rn(make_float2(f1.z, f1.w));
    return make_uint4(*reinterpret_cast<const uint32_t *>(&h0), *reinterpret_cast<const uint32_t *>(&h1),
                      *reinterpret_cast<const uint32_t *>(&h2), *reinterpret_cast<const uint32_t *>(&h3));
}

template <bool SCALED, bool IS_I8 = false, int BN = 64>
Q4_DEV bool q4k_tc_hc_down_v70_bf16_tile(const q4_item & it, unsigned char * lds, const q4a_mm & a0,
                                         const q4a_mm & a1, const uint16_t * x16, const float * inv_cs, int32_t ldk,
                                         const float * inv_w0_sm, const float * inv_w1_sm,
                                         const float * inv_x_sm = nullptr) {
    static_assert(BN == 32 || BN == 64, "q4k_tc_hc_down_v70_bf16: BN is 32 or 64");
    constexpr int BM  = 128;
    constexpr int BM1 = 16;
    constexpr int MT  = BN / 32;

    const int       tid       = it.tid();
    const int       wid       = tid >> 5;
    const int       lane      = tid & 31;
    const int       r0        = it.bx() * BM;
    const int       t0        = it.by() * BN;
    const bool      do_inj    = (it.bx() == 0);
    const int       n_in      = a0.w.n_in;
    const uint64_t  rb0       = a0.w.row_bytes;
    const uint64_t  rb1       = a1.w.row_bytes;
    const uint8_t * w0_p      = a0.w.data;
    const uint8_t * w1_p      = a1.w.data;
    const int       r_vec     = tid >> 2;  // 0..63
    const int       k_col8    = tid & 3;   // 0..3
    const int       k_vec     = k_col8 << 3;
    const int       a_row_off = (lane & 3) + ((lane & 16) ? 4 : 0) + ((lane & 4) ? 8 : 0);
    const int       b_row_off = (lane & 3) + ((lane & 16) ? 4 : 0) + ((lane & 8) ? 8 : 0);
    const int       wt        = (wid & 1) * (MT * 16);
    const int       wr        = (wid >> 1) * 32;  // 4 row groups x 32 (MR = 2)

    constexpr size_t X_H     = (size_t) BN * 32u;
    constexpr size_t W0_H    = (size_t) BM * 32u;
    constexpr size_t STG_H   = (size_t) (BN + BM + BM1) * 32u;
    uint16_t * const sm_base = reinterpret_cast<uint16_t *>(lds);

    float c0[MT][2][8];
    float c1[MT][8];
    Q4_UNROLL for (int i = 0; i < MT; ++i) {
        Q4_UNROLL for (int j = 0; j < 2; ++j) {
            Q4_UNROLL for (int e = 0; e < 8; ++e) {
                c0[i][j][e] = 0.0f;
            }
        }
        Q4_UNROLL for (int e = 0; e < 8; ++e) {
            c1[i][e] = 0.0f;
        }
    }

    const bool w1_ld = do_inj && tid < 64;
    const int  w1_r  = tid >> 2;  // 0..15 when w1_ld
    const int  w1_k8 = tid & 3;

    float w0_sc[2] = {1.0f, 1.0f};
    float w1_sc    = 1.0f;
    float x_sc     = 1.0f;
    if constexpr (SCALED) {
        w0_sc[0] = 1.0f / inv_w0_sm[r_vec];
        w0_sc[1] = 1.0f / inv_w0_sm[r_vec + 64];
        if (w1_ld) {
            w1_sc = 1.0f / inv_w1_sm[w1_r];
        }
        if (x16 == nullptr && ((BN == 64) || (r_vec < BN))) {
            x_sc = 1.0f / inv_x_sm[r_vec];
        }
    }

    const uint4  zero4 = make_uint4(0u, 0u, 0u, 0u);
    const float4 zf4   = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    const bool   x_in  = (BN == 64) || (r_vec < BN);
    const int    tg    = t0 + r_vec;
    const bool   x_ok  = x_in && (tg < a0.T);
    const bool   x_dir = (x16 == nullptr);
    uint4        xv, w0v[2], w1v;
    float4       fx0 = zf4, fx1 = zf4;
    float        w0sg[2], w1sg = 0.0f;
    uint32_t     ovf = 0u;

    auto load_g = [&](int k0) {
        if (x_in) {
            if (x_dir) {
                if (x_ok) {
                    const float * xp = a0.x + (int64_t) tg * a0.ldx + k0 + k_vec;
                    fx0              = *reinterpret_cast<const float4 *>(xp);
                    fx1              = *reinterpret_cast<const float4 *>(xp + 4);
                } else {
                    fx0 = zf4;
                    fx1 = zf4;
                }
            } else {
                xv = x_ok ? *reinterpret_cast<const uint4 *>(x16 + (int64_t) tg * ldk + k0 + k_vec) : zero4;
            }
        }
        Q4_UNROLL for (int i = 0; i < 2; ++i) {
            q4k_tc_v70_load_w8<IS_I8>(w0_p, rb0, n_in, r0 + r_vec + i * 64, a0.w.n_out, k0, k_vec, w0v[i], w0sg[i]);
        }
        if (w1_ld) {
            q4k_tc_v70_load_w8<IS_I8>(w1_p, rb1, n_in, w1_r, a1.w.n_out, k0, w1_k8 << 3, w1v, w1sg);
        }
    };
    auto store_sm = [&](int buf) {
        uint16_t * const sx  = sm_base + (size_t) buf * STG_H;
        uint16_t * const sw0 = sx + X_H;
        uint16_t * const sw1 = sw0 + W0_H;
        if (x_in) {
            *reinterpret_cast<uint4 *>(sx + q4k_tc_v70_swz32(r_vec, k_col8)) =
                x_dir ? q4k_tc_v70_f32x8_to_h8<SCALED>(fx0, fx1, x_sc, ovf) : xv;
        }
        Q4_UNROLL for (int i = 0; i < 2; ++i) {
            *reinterpret_cast<uint4 *>(sw0 + q4k_tc_v70_swz32(r_vec + i * 64, k_col8)) =
                q4k_tc_v70_conv_w8<IS_I8, SCALED>(w0v[i], w0sg[i], w0_sc[i], ovf);
        }
        if (w1_ld) {
            *reinterpret_cast<uint4 *>(sw1 + q4k_tc_v70_swz32(w1_r, w1_k8)) =
                q4k_tc_v70_conv_w8<IS_I8, SCALED>(w1v, w1sg, w1_sc, ovf);
        }
    };

    if (n_in > 0) {
        load_g(0);
        store_sm(0);
        q4_sync(it);
    }

    int buf = 0;
    for (int k0 = 0; k0 < n_in; k0 += 32) {
        const int kn = k0 + 32;
        if (kn < n_in) {
            load_g(kn);
        }

        const uint16_t * curX  = sm_base + (size_t) buf * STG_H;
        const uint16_t * curW0 = curX + X_H;
        const uint16_t * curW1 = curW0 + W0_H;
        #pragma unroll 1
        for (int kc = 0; kc < 4; ++kc) {
            uint4 af[MT];
            Q4_UNROLL for (int i = 0; i < MT; ++i) {
                af[i] = *reinterpret_cast<const uint4 *>(curX + q4k_tc_v70_swz32(wt + i * 16 + a_row_off, kc));
            }
            Q4_UNROLL for (int j = 0; j < 2; ++j) {
                const uint4 bf = *reinterpret_cast<const uint4 *>(curW0 + q4k_tc_v70_swz32(wr + j * 16 + b_row_off, kc));
                Q4_UNROLL for (int i = 0; i < MT; ++i) {
                    q4k_tc_v70_mma884(c0[i][j][0], c0[i][j][1], c0[i][j][2], c0[i][j][3],
                                      c0[i][j][4], c0[i][j][5], c0[i][j][6], c0[i][j][7],
                                      af[i].x, af[i].y, bf.x, bf.y);
                    q4k_tc_v70_mma884(c0[i][j][0], c0[i][j][1], c0[i][j][2], c0[i][j][3],
                                      c0[i][j][4], c0[i][j][5], c0[i][j][6], c0[i][j][7],
                                      af[i].z, af[i].w, bf.z, bf.w);
                }
            }
            if (do_inj && (wid >> 1) == 0) {
                const uint4 bfi = *reinterpret_cast<const uint4 *>(curW1 + q4k_tc_v70_swz32(b_row_off, kc));
                Q4_UNROLL for (int i = 0; i < MT; ++i) {
                    q4k_tc_v70_mma884(c1[i][0], c1[i][1], c1[i][2], c1[i][3],
                                      c1[i][4], c1[i][5], c1[i][6], c1[i][7],
                                      af[i].x, af[i].y, bfi.x, bfi.y);
                    q4k_tc_v70_mma884(c1[i][0], c1[i][1], c1[i][2], c1[i][3],
                                      c1[i][4], c1[i][5], c1[i][6], c1[i][7],
                                      af[i].z, af[i].w, bfi.z, bfi.w);
                }
            }
        }

        if (kn < n_in) {
            const int nxt = buf ^ 1;
            store_sm(nxt);
            q4_sync(it);
            buf = nxt;
        }
    }

    if constexpr (!SCALED) {
        if (__syncthreads_or(ovf != 0u)) {
            return false;
        }
    }

    const int d_a   = (lane & 1) + ((lane & 16) ? 4 : 0) + ((lane & 4) ? 8 : 0);
    const int d_b   = ((lane & 2) ? 2 : 0) + ((lane & 8) ? 8 : 0);
    const int ro[4] = {0, 1, 4, 5};
    const int el[4] = {0, 1, 4, 5};
    const int eh[4] = {2, 3, 6, 7};

    Q4_UNROLL for (int i = 0; i < MT; ++i) {
        const int   tl_lo  = wt + i * 16 + d_a;
        const int   tl_hi  = tl_lo + 2;
        const int   t_lo   = t0 + tl_lo;
        const int   t_hi   = t0 + tl_hi;
        const bool  ok_lo  = t_lo < a0.T;
        const bool  ok_hi  = t_hi < a0.T;
        const float ics_lo = ok_lo ? (x_dir ? (SCALED ? inv_x_sm[tl_lo] : 1.0f) : inv_cs[t_lo]) : 0.0f;
        const float ics_hi = ok_hi ? (x_dir ? (SCALED ? inv_x_sm[tl_hi] : 1.0f) : inv_cs[t_hi]) : 0.0f;
        Q4_UNROLL for (int j = 0; j < 2; ++j) {
            const int rlb = wr + j * 16 + d_b;
            const int rb  = r0 + rlb;
            Q4_UNROLL for (int q = 0; q < 4; ++q) {
                const int r = rb + ro[q];
                if (r < a0.w.n_out) {
                    const float iwr = SCALED ? inv_w0_sm[rlb + ro[q]] : 1.0f;
                    if (ok_lo) {
                        q4k_tc_store(a0, r, t_lo, c0[i][j][el[q]] * iwr * ics_lo, false);
                    }
                    if (ok_hi) {
                        q4k_tc_store(a0, r, t_hi, c0[i][j][eh[q]] * iwr * ics_hi, false);
                    }
                }
            }
        }
        if (do_inj && (wid >> 1) == 0) {
            Q4_UNROLL for (int q = 0; q < 4; ++q) {
                const int r = d_b + ro[q];
                if (r < a1.w.n_out) {
                    const float iwr = SCALED ? inv_w1_sm[r] : 1.0f;
                    if (ok_lo) {
                        q4k_tc_store(a1, r, t_lo, c1[i][el[q]] * iwr * ics_lo, false);
                    }
                    if (ok_hi) {
                        q4k_tc_store(a1, r, t_hi, c1[i][eh[q]] * iwr * ics_hi, false);
                    }
                }
            }
        }
    }
    return true;
}

template <bool IS_I8 = false, int BN = 64>
Q4_DEV void q4k_tc_hc_down_v70_bf16(const q4_item & it, unsigned char * lds, const q4a_mm & a0, const q4a_mm & a1,
                                    const uint16_t * x16, const float * inv_cs, int32_t ldk) {
    if (q4k_tc_hc_down_v70_bf16_tile<false, IS_I8, BN>(it, lds, a0, a1, x16, inv_cs, ldk, nullptr, nullptr)) {
        return;
    }
    float *   inv_w0_sm = reinterpret_cast<float *>(lds + 2u * ((size_t) BN + 128u + 16u) * 32u * sizeof(uint16_t));
    float *   inv_w1_sm = inv_w0_sm + 128;
    float *   inv_x_sm  = inv_w1_sm + 16;
    const int wid       = it.tid() >> 5;
    const int lane      = it.tid() & 31;
    const int r0        = it.bx() * 128;
    const int n_in      = a0.w.n_in;
    for (int rl = wid; rl < 128; rl += 8) {
        const int   rg = r0 + rl;
        const float m  = (rg < a0.w.n_out) ? q4k_tc_v70_row_amax<IS_I8>(a0.w.data + (uint64_t) rg * a0.w.row_bytes,
                                                                        n_in, lane)
                                           : 0.0f;
        if (lane == 0) {
            inv_w0_sm[rl] = q4k_pow2(q4k_f16_expo(m));
        }
    }
    if (it.bx() == 0) {
        for (int rl = wid; rl < 16; rl += 8) {
            const float m = (rl < a1.w.n_out) ? q4k_tc_v70_row_amax<IS_I8>(a1.w.data + (uint64_t) rl * a1.w.row_bytes,
                                                                           n_in, lane)
                                              : 0.0f;
            if (lane == 0) {
                inv_w1_sm[rl] = q4k_pow2(q4k_f16_expo(m));
            }
        }
    }
    if (x16 == nullptr) {
        const int t0 = it.by() * BN;
        for (int tl = wid; tl < BN; tl += 8) {
            const int tg = t0 + tl;
            float     m  = 0.0f;
            if (tg < a0.T) {
                const float * xp = a0.x + (int64_t) tg * a0.ldx;
                for (int k = lane; k < n_in; k += 32) {
                    m = fmaxf(m, fabsf(xp[k]));
                }
                Q4_UNROLL for (int d = 16; d > 0; d >>= 1) {
                    m = fmaxf(m, __shfl_down_sync(0xffffffffu, m, d));
                }
            }
            if (lane == 0) {
                inv_x_sm[tl] = q4k_pow2(q4k_f16_expo(m));
            }
        }
    }
    q4_sync(it);
    q4k_tc_hc_down_v70_bf16_tile<true, IS_I8, BN>(it, lds, a0, a1, x16, inv_cs, ldk, inv_w0_sm, inv_w1_sm, inv_x_sm);
}
#endif

template <int BM, int BN>
constexpr size_t q4k_tc_v70_hgemm_bf16_lds() {
    return 2u * (size_t) (BM + BN) * 32u * sizeof(uint16_t) + (size_t) BM * sizeof(float);
}

constexpr size_t q4k_tc_v70_mix4_bf16_lds() {
    return 2u * (128u + 128u) * 32u * sizeof(uint16_t) + 128u * sizeof(float);
}

template <int BN = 64>
constexpr size_t q4k_tc_v70_hc_down_bf16_lds() {
    return 2u * ((size_t) BN + 128u + 16u) * 32u * sizeof(uint16_t) + (128u + 16u + (size_t) BN) * sizeof(float);
}

// ================================================================================================================
// AMD RDNA3 / 3.5 / 4 (gfx11 / gfx12) native direct-BF16 / direct-I8G128 WMMA prompt kernels (MAYA_Q4_GPU_KERNELS2).
// Native BF16 WMMA shares FP32's exponent range, eliminating per-row/per-col scaling, all q4k_tc_w dequant launches
// for T_BF16 / T_I8G128 weights, and q4k_tc_x launches for hc_down+hc_inj, hc_up_mix, and narrow projections.

#if defined(Q4_GPU_HIP) && defined(__HIP_DEVICE_COMPILE__)
Q4_DEV uint32_t q4p_f32_to_bf16_u(uint32_t u) {
    return (u + 0x7fffu + ((u >> 16) & 1u)) >> 16;
}

Q4_DEV uint32_t q4p_pack_bf16_2(float a, float b) {
    return q4p_f32_to_bf16_u(q4_as_u32(a)) | (q4p_f32_to_bf16_u(q4_as_u32(b)) << 16);
}

Q4_DEV q4_v4u q4p_f32x8_to_bf16x8(const float * src) {
    const q4f_w4 u0 = q4f_ld16(src);
    const q4f_w4 u1 = q4f_ld16(src + 4);
    return q4_v4u{
        q4p_f32_to_bf16_u(u0.v[0]) | (q4p_f32_to_bf16_u(u0.v[1]) << 16),
        q4p_f32_to_bf16_u(u0.v[2]) | (q4p_f32_to_bf16_u(u0.v[3]) << 16),
        q4p_f32_to_bf16_u(u1.v[0]) | (q4p_f32_to_bf16_u(u1.v[1]) << 16),
        q4p_f32_to_bf16_u(u1.v[2]) | (q4p_f32_to_bf16_u(u1.v[3]) << 16),
    };
}

Q4_DEV q4_v4u q4p_i8g128_to_bf16x8(const uint8_t * row, int n_in, int k) {
    const float  sc  = reinterpret_cast<const float *>(row + n_in)[k >> 7];
    const q4_v2u raw = *reinterpret_cast<const q4_v2u *>(row + k);
    const uint32_t w0 = raw[0];
    const uint32_t w1 = raw[1];
    return q4_v4u{
        q4p_pack_bf16_2((float) (int8_t) (w0 & 0xffu) * sc, (float) (int8_t) ((w0 >> 8) & 0xffu) * sc),
        q4p_pack_bf16_2((float) (int8_t) ((w0 >> 16) & 0xffu) * sc, (float) (int8_t) (w0 >> 24) * sc),
        q4p_pack_bf16_2((float) (int8_t) (w1 & 0xffu) * sc, (float) (int8_t) ((w1 >> 8) & 0xffu) * sc),
        q4p_pack_bf16_2((float) (int8_t) ((w1 >> 16) & 0xffu) * sc, (float) (int8_t) (w1 >> 24) * sc),
    };
}

Q4_DEV q4_v4u q4p_q8_0_to_bf16x8(const uint8_t * row, int k) {
    const uint8_t * b  = row + (uint64_t) (k >> 5) * 34u;
    const float     d  = q4d_f16(q4d_le16(b));
    const uint8_t * q  = b + 2 + (k & 31);
    const uint32_t  w0 = q4d_le32(q);
    const uint32_t  w1 = q4d_le32(q + 4);
    return q4_v4u{
        q4p_pack_bf16_2((float) (int) (int8_t) (w0 & 0xffu) * d, (float) (int) (int8_t) ((w0 >> 8) & 0xffu) * d),
        q4p_pack_bf16_2((float) (int) (int8_t) ((w0 >> 16) & 0xffu) * d, (float) (int) (int8_t) (w0 >> 24) * d),
        q4p_pack_bf16_2((float) (int) (int8_t) (w1 & 0xffu) * d, (float) (int) (int8_t) ((w1 >> 8) & 0xffu) * d),
        q4p_pack_bf16_2((float) (int) (int8_t) ((w1 >> 16) & 0xffu) * d, (float) (int) (int8_t) (w1 >> 24) * d),
    };
}

Q4_DEV q4_v4u q4p_q4_k_to_bf16x8(const uint8_t * row, int k) {
    const int       jb   = (k >> 5) & 7;
    const uint8_t * b    = row + (uint64_t) (k >> 8) * 144u;
    const float     d    = q4d_f16(q4d_le16(b));
    const float     dmin = q4d_f16(q4d_le16(b + 2));
    int             sc, mn;
    q4d_k4_scale_min(b + 4, jb, sc, mn);
    const float     dl = d * (float) sc;
    const float     ml = dmin * (float) mn;
    const int       sh = (jb & 1) << 2;
    const uint8_t * qp = b + 16 + 32 * (jb >> 1) + (k & 31);
    const uint32_t  q0 = q4d_le32(qp) >> sh;
    const uint32_t  q1 = q4d_le32(qp + 4) >> sh;
    return q4_v4u{
        q4p_pack_bf16_2(dl * (float) (q0 & 15u) - ml, dl * (float) ((q0 >> 8) & 15u) - ml),
        q4p_pack_bf16_2(dl * (float) ((q0 >> 16) & 15u) - ml, dl * (float) ((q0 >> 24) & 15u) - ml),
        q4p_pack_bf16_2(dl * (float) (q1 & 15u) - ml, dl * (float) ((q1 >> 8) & 15u) - ml),
        q4p_pack_bf16_2(dl * (float) ((q1 >> 16) & 15u) - ml, dl * (float) ((q1 >> 24) & 15u) - ml),
    };
}

Q4_DEV q4_v4u q4p_q5_k_to_bf16x8(const uint8_t * row, int k) {
    const int       jb   = (k >> 5) & 7;
    const uint8_t * b    = row + (uint64_t) (k >> 8) * 176u;
    const float     d    = q4d_f16(q4d_le16(b));
    const float     dmin = q4d_f16(q4d_le16(b + 2));
    int             sc, mn;
    q4d_k4_scale_min(b + 4, jb, sc, mn);
    const float     dl  = d * (float) sc;
    const float     ml  = dmin * (float) mn;
    const int       off = k & 31;
    const int       sh  = (jb & 1) << 2;
    const uint8_t * qh  = b + 16 + off;
    const uint8_t * qs  = b + 48 + 32 * (jb >> 1) + off;
    const uint32_t  q0  = q4d_le32(qs) >> sh;
    const uint32_t  q1  = q4d_le32(qs + 4) >> sh;
    const uint32_t  h0  = q4d_le32(qh) >> jb;
    const uint32_t  h1  = q4d_le32(qh + 4) >> jb;
    return q4_v4u{
        q4p_pack_bf16_2(dl * (float) ((q0 & 15u) + ((h0 & 1u) << 4)) - ml,
                        dl * (float) (((q0 >> 8) & 15u) + (((h0 >> 8) & 1u) << 4)) - ml),
        q4p_pack_bf16_2(dl * (float) (((q0 >> 16) & 15u) + (((h0 >> 16) & 1u) << 4)) - ml,
                        dl * (float) (((q0 >> 24) & 15u) + (((h0 >> 24) & 1u) << 4)) - ml),
        q4p_pack_bf16_2(dl * (float) ((q1 & 15u) + ((h1 & 1u) << 4)) - ml,
                        dl * (float) (((q1 >> 8) & 15u) + (((h1 >> 8) & 1u) << 4)) - ml),
        q4p_pack_bf16_2(dl * (float) (((q1 >> 16) & 15u) + (((h1 >> 16) & 1u) << 4)) - ml,
                        dl * (float) (((q1 >> 24) & 15u) + (((h1 >> 24) & 1u) << 4)) - ml),
    };
}

Q4_DEV q4_v4u q4p_q6_k_to_bf16x8(const uint8_t * row, int k) {
    const uint8_t * b     = row + (uint64_t) (k >> 8) * 210u;
    const float     d     = q4d_f16(q4d_le16(b + 208));
    const int       ib    = k & 255;
    const int       h     = ib >> 7;
    const int       qq    = (ib >> 5) & 3;
    const int       lo_sh = (qq >> 1) << 2;
    const int       hi_sh = 2 * qq;
    const uint8_t * ql    = b + 64 * h + ((qq & 1) << 5) + (ib & 31);
    const uint8_t * qh    = b + 128 + 32 * h + (ib & 31);
    const float     ds    = d * (float) (int) (int8_t) b[192 + (ib >> 4)];
    uint32_t        o[4];
    Q4_UNROLL
    for (int i = 0; i < 4; ++i) {
        const uint32_t lo0 = ((uint32_t) ql[2 * i + 0] >> lo_sh) & 15u;
        const uint32_t hi0 = ((uint32_t) qh[2 * i + 0] >> hi_sh) & 3u;
        const uint32_t lo1 = ((uint32_t) ql[2 * i + 1] >> lo_sh) & 15u;
        const uint32_t hi1 = ((uint32_t) qh[2 * i + 1] >> hi_sh) & 3u;
        o[i]               = q4p_pack_bf16_2(ds * (float) ((int) (lo0 | (hi0 << 4)) - 32),
                                             ds * (float) ((int) (lo1 | (hi1 << 4)) - 32));
    }
    return q4_v4u{o[0], o[1], o[2], o[3]};
}

template <uint32_t WTYPE>
Q4_DEV q4_v4u q4p_load_w_bf16x8(const uint8_t * row, int n_in, int k) {
    if constexpr (WTYPE == q4::T_I8G128) {
        return q4p_i8g128_to_bf16x8(row, n_in, k);
    } else if constexpr (WTYPE == q4::T_Q8_0) {
        (void) n_in;
        return q4p_q8_0_to_bf16x8(row, k);
    } else if constexpr (WTYPE == q4::T_Q4_K) {
        (void) n_in;
        return q4p_q4_k_to_bf16x8(row, k);
    } else if constexpr (WTYPE == q4::T_Q5_K) {
        (void) n_in;
        return q4p_q5_k_to_bf16x8(row, k);
    } else if constexpr (WTYPE == q4::T_Q6_K) {
        (void) n_in;
        return q4p_q6_k_to_bf16x8(row, k);
    } else {
        (void) n_in;
        return *reinterpret_cast<const q4_v4u *>(row + (size_t) k * 2u);
    }
}

Q4_DEV uint16_t q4p_ld16_u16(const uint8_t * p) {
    uint16_t u;
    __builtin_memcpy(&u, p, 2);
    return u;
}

Q4_DEV uint32_t q4p_ld32_u16(const uint8_t * p) {
    uint32_t u;
    __builtin_memcpy(&u, p, 4);
    return u;
}

Q4_DEV uint32_t q4p_pack_f16_2(float a, float b) {
    typedef _Float16 q4p_h2 __attribute__((ext_vector_type(2)));
    return __builtin_bit_cast(uint32_t, q4p_h2{(_Float16) a, (_Float16) b});
}

template <uint32_t WTYPE>
Q4_DEV q4_v4u q4p_load_w_f16x8(const uint8_t * row, int n_in, int k) {
    (void) n_in;
    if constexpr (WTYPE == q4::T_F16) {
        q4_v4u out;
        __builtin_memcpy(&out, row + (size_t) k * 2u, 16);
        return out;
    } else if constexpr (WTYPE == q4::T_F32) {
        float v[8];
        __builtin_memcpy(v, row + (size_t) k * 4u, 32);
        auto cl = [](float x) -> float {
            if (x > 65500.0f) return 65500.0f;
            if (x < -65500.0f) return -65500.0f;
            return x;
        };
        return q4_v4u{
            q4p_pack_f16_2(cl(v[0]), cl(v[1])),
            q4p_pack_f16_2(cl(v[2]), cl(v[3])),
            q4p_pack_f16_2(cl(v[4]), cl(v[5])),
            q4p_pack_f16_2(cl(v[6]), cl(v[7])),
        };
    } else if constexpr (WTYPE == q4::T_Q8_0) {
        const uint8_t * const b  = row + (size_t) (k >> 5) * 34u;
        const float           d  = q4_f16_to_f32(q4p_ld16_u16(b));
        const int             l  = k & 31;
        const uint32_t        w0 = q4p_ld32_u16(b + 2 + l);
        const uint32_t        w1 = q4p_ld32_u16(b + 6 + l);
        return q4_v4u{
            q4p_pack_f16_2((float) (int) (int8_t) (w0 & 0xffu) * d, (float) (int) (int8_t) ((w0 >> 8) & 0xffu) * d),
            q4p_pack_f16_2((float) (int) (int8_t) ((w0 >> 16) & 0xffu) * d, (float) (int) (int8_t) (w0 >> 24) * d),
            q4p_pack_f16_2((float) (int) (int8_t) (w1 & 0xffu) * d, (float) (int) (int8_t) ((w1 >> 8) & 0xffu) * d),
            q4p_pack_f16_2((float) (int) (int8_t) ((w1 >> 16) & 0xffu) * d, (float) (int) (int8_t) (w1 >> 24) * d),
        };
    } else if constexpr (WTYPE == q4::T_Q6_K) {
        const uint8_t * const b     = row + (size_t) (k >> 8) * 210u;
        const int             in_sb = k & 255;
        const int             half  = in_sb >> 7;
        const int             q     = (in_sb >> 5) & 3;
        const int             l     = in_sb & 31;
        const float           d     = q4_f16_to_f32(q4p_ld16_u16(b + 208));
        const float           sc    = d * (float) (int) (int8_t) b[192 + 8 * half + 2 * q + (l >> 4)];
        const int             ls    = 4 * (q >> 1);
        const int             sh    = 2 * q;
        const uint8_t * const ql_p  = b + 64 * half + 32 * (q & 1) + l;
        const uint8_t * const qh_p  = b + 128 + 32 * half + l;
        const uint32_t        ql0   = q4p_ld32_u16(ql_p);
        const uint32_t        ql1   = q4p_ld32_u16(ql_p + 4);
        const uint32_t        qh0   = q4p_ld32_u16(qh_p);
        const uint32_t        qh1   = q4p_ld32_u16(qh_p + 4);
        auto dec = [&](uint32_t ql, uint32_t qh, int j) -> float {
            const uint32_t lo = (ql >> (8 * j + ls)) & 0xfu;
            const uint32_t hi = (qh >> (8 * j + sh)) & 0x3u;
            return (float) ((int) (lo | (hi << 4)) - 32) * sc;
        };
        return q4_v4u{
            q4p_pack_f16_2(dec(ql0, qh0, 0), dec(ql0, qh0, 1)),
            q4p_pack_f16_2(dec(ql0, qh0, 2), dec(ql0, qh0, 3)),
            q4p_pack_f16_2(dec(ql1, qh1, 0), dec(ql1, qh1, 1)),
            q4p_pack_f16_2(dec(ql1, qh1, 2), dec(ql1, qh1, 3)),
        };
    } else if constexpr (WTYPE == q4::T_Q4_K) {
        const uint8_t * const b     = row + (size_t) (k >> 8) * 144u;
        const int             in_sb = k & 255;
        const int             sub   = in_sb >> 5;
        const int             l     = in_sb & 31;
        const float           d     = q4_f16_to_f32(q4p_ld16_u16(b));
        const float           dmin  = q4_f16_to_f32(q4p_ld16_u16(b + 2));
        uint32_t              sc_u, mn_u;
        if (sub < 4) {
            sc_u = b[4 + sub] & 63u;
            mn_u = b[8 + sub] & 63u;
        } else {
            sc_u = (b[8 + sub] & 15u) | ((uint32_t) (b[sub] >> 6) << 4);
            mn_u = (b[8 + sub] >> 4) | ((uint32_t) (b[4 + sub] >> 6) << 4);
        }
        const float           ds  = d * (float) sc_u;
        const float           dm  = dmin * (float) mn_u;
        const uint8_t * const qs  = b + 16 + 32 * (sub >> 1) + l;
        const int             sh  = 4 * (sub & 1);
        const uint32_t        q0  = q4p_ld32_u16(qs);
        const uint32_t        q1  = q4p_ld32_u16(qs + 4);
        auto dec = [&](uint32_t q, int j) -> float {
            return q4_fma(ds, (float) ((q >> (8 * j + sh)) & 0xfu), -dm);
        };
        return q4_v4u{
            q4p_pack_f16_2(dec(q0, 0), dec(q0, 1)),
            q4p_pack_f16_2(dec(q0, 2), dec(q0, 3)),
            q4p_pack_f16_2(dec(q1, 0), dec(q1, 1)),
            q4p_pack_f16_2(dec(q1, 2), dec(q1, 3)),
        };
    } else if constexpr (WTYPE == q4::T_Q5_K) {
        const uint8_t * const b     = row + (size_t) (k >> 8) * 176u;
        const int             in_sb = k & 255;
        const int             sub   = in_sb >> 5;
        const int             l     = in_sb & 31;
        const float           d     = q4_f16_to_f32(q4p_ld16_u16(b));
        const float           dmin  = q4_f16_to_f32(q4p_ld16_u16(b + 2));
        uint32_t              sc_u, mn_u;
        if (sub < 4) {
            sc_u = b[4 + sub] & 63u;
            mn_u = b[8 + sub] & 63u;
        } else {
            sc_u = (b[8 + sub] & 15u) | ((uint32_t) (b[sub] >> 6) << 4);
            mn_u = (b[8 + sub] >> 4) | ((uint32_t) (b[4 + sub] >> 6) << 4);
        }
        const float           ds  = d * (float) sc_u;
        const float           dm  = dmin * (float) mn_u;
        const uint8_t * const qh  = b + 16 + l;
        const uint8_t * const qs  = b + 48 + 32 * (sub >> 1) + l;
        const int             sh  = 4 * (sub & 1);
        const uint32_t        hm  = 1u << sub;
        const uint32_t        q0  = q4p_ld32_u16(qs);
        const uint32_t        q1  = q4p_ld32_u16(qs + 4);
        const uint32_t        h0  = q4p_ld32_u16(qh);
        const uint32_t        h1  = q4p_ld32_u16(qh + 4);
        auto dec = [&](uint32_t q, uint32_t h, int j) -> float {
            const uint32_t lo = (q >> (8 * j + sh)) & 0xfu;
            const uint32_t hi = (((h >> (8 * j)) & hm) != 0u) ? 16u : 0u;
            return q4_fma(ds, (float) (lo | hi), -dm);
        };
        return q4_v4u{
            q4p_pack_f16_2(dec(q0, h0, 0), dec(q0, h0, 1)),
            q4p_pack_f16_2(dec(q0, h0, 2), dec(q0, h0, 3)),
            q4p_pack_f16_2(dec(q1, h1, 0), dec(q1, h1, 1)),
            q4p_pack_f16_2(dec(q1, h1, 2), dec(q1, h1, 3)),
        };
    } else {
        return q4_v4u{0u, 0u, 0u, 0u};
    }
}
#endif

// 1-pass streaming FP32 -> BF16 activation converter (zero reductions, zero barriers, zero inv_cs).
template <int NT>
Q4_DEV void q4k_tc_x_bf16(const q4_item & it, const q4a_tc_x & a) {
#if defined(Q4_GPU_HIP) && defined(__HIP_DEVICE_COMPILE__)
    const int t = it.bx();
    if (t >= a.T) {
        return;
    }
    const int     tid = it.tid();
    const int     n   = a.n_in;
    const int     ldk = a.ldk;
    const float * src = a.x + (int64_t) t * a.ldx;
    uint16_t *    dst = a.x16 + (int64_t) t * ldk;
    if ((n & 3) == 0 && ((uintptr_t) src & 15u) == 0 && ((uintptr_t) dst & 7u) == 0) {
        for (int k = tid * 4; k < n; k += NT * 4) {
            const q4f_w4   u  = q4f_ld16(src + k);
            const uint32_t p0 = q4p_f32_to_bf16_u(u.v[0]) | (q4p_f32_to_bf16_u(u.v[1]) << 16);
            const uint32_t p1 = q4p_f32_to_bf16_u(u.v[2]) | (q4p_f32_to_bf16_u(u.v[3]) << 16);
            *reinterpret_cast<q4_v2u *>(dst + k) = q4_v2u{p0, p1};
        }
    } else {
        for (int k = tid; k < n; k += NT) {
            dst[k] = (uint16_t) q4p_f32_to_bf16_u(q4_as_u32(src[k]));
        }
    }
    for (int k = n + tid; k < ldk; k += NT) {
        dst[k] = 0u;
    }
#else
    (void) it;
    (void) a;
#endif
}

// 1-pass vectorized quantized weight -> BF16 converter (zero reductions, zero inv_wr, 16-byte q4_v4u stores).
// Linearizes over all 32-element blocks (4 threads per 32-element block, 64 blocks per 256-thread CTA) so every
// projection width (256..8192) runs at 100% thread utilization.
template <int NT, uint32_t WTYPE>
Q4_DEV void q4k_tc_w_bf16(const q4_item & it, const q4a_tc_w & a) {
#if defined(Q4_GPU_HIP) && defined(__HIP_DEVICE_COMPILE__)
    static_assert(NT == Q4_TC_NT, "q4k_tc_w_bf16: NT is 256");
    const uint8_t * base = q4d_expert(a.w, 0);
    if (base == nullptr) {
        return;
    }
    const int nb_row = a.w.n_in >> 5;
    const int64_t tot_blk = (int64_t) a.n_rows * (int64_t) nb_row;
    const int     tid     = it.tid();
    const int64_t blk_g   = (int64_t) it.bx() * (NT >> 2) + (tid >> 2);
    if (blk_g >= tot_blk) {
        return;
    }
    const int       rl    = (int) (blk_g / nb_row);
    const int       b     = (int) (blk_g - (int64_t) rl * nb_row);
    const int       lane4 = tid & 3;
    const int       k     = (b << 5) + (lane4 << 3);
    const uint8_t * row   = base + (uint64_t) (a.row_off + rl) * a.w.row_bytes;
    uint16_t *      dst   = a.w16 + (int64_t) rl * a.ldk + k;
    *reinterpret_cast<q4_v4u *>(dst) = q4p_load_w_bf16x8<WTYPE>(row, a.w.n_in, k);
#else
    (void) it;
    (void) a;
#endif
}

template <int BM, int BN, uint32_t WTYPE>
Q4_DEV void q4k_tc_hgemm_hip_bf16(const q4_item & it, unsigned char * lds, const q4a_tc_gemm & a) {
#if defined(Q4_MMA_AMD_WMMA)
    static_assert((BM == 128 && BN == 128) || (BM == 128 && BN == 64) || (BM == 64 && BN == 128) ||
                      (BM == 64 && BN == 64),
                  "q4k_tc_hgemm_hip_bf16: tile must be 128x128, 128x64, 64x128 or 64x64");
    constexpr int BK      = Q4_TC_AMD_BK;
    constexpr int WM      = (BM == 128 && BN == 64) ? 4 : 2;
    constexpr int WN      = 8 / WM;
    constexpr int M_FRAGS = BM / (WM * 16);
    constexpr int N_FRAGS = BN / (WN * 16);
    constexpr int RSTEP   = Q4_TC_NT / (BK / 8);  // 32 rows per pass
    constexpr int A_VEC   = BM / RSTEP;
    constexpr int B_VEC   = BN / RSTEP;

    const int tid  = it.tid();
    const int wrp  = q4_warp_id(it);
    const int lane = (int) q4_lane(it);
    const int row  = lane & 15;
    const int hi   = lane >> 4;

    int bx = it.bx();
    int by = it.by();
    if (a.swz > 1) {
        const int gx  = (a.n_rows + BM - 1) / BM;
        const int gy  = (a.mm.T + BN - 1) / BN;
        const int lin = bx + by * gx;
        const int sw  = a.swz;
        const int gsz = sw * gy;
        const int grp = lin / gsz;
        const int rem = lin - grp * gsz;
        const int x0  = grp * sw;
        const int csw = (gx - x0) < sw ? (gx - x0) : sw;
        by            = rem / csw;
        bx            = x0 + (rem - by * csw);
    }

    const int       r0      = bx * BM;
    const int       t0      = by * BN;
    const int       ldk     = a.ldk;
    const int       n_in    = a.mm.w.n_in;
    const bool      use_w16 = (WTYPE == q4::T_BF16) && (a.w16 != nullptr);
    const uint64_t  rb      = use_w16 ? ((uint64_t) ldk * 2u) : a.mm.w.row_bytes;
    const uint8_t * wbase   = use_w16 ? reinterpret_cast<const uint8_t *>(a.w16)
                                      : (a.mm.w.data + (uint64_t) a.row_off * rb);
    const int       r_vec   = tid >> 3;  // 0..31
    const int       k_chk   = tid & 7;   // 0..7
    const int       k_vec   = k_chk * 8;
    const int       k_swz   = (k_chk ^ (r_vec & 7)) * 8;

    uint16_t * sm = reinterpret_cast<uint16_t *>(lds);

    q4_wmma_f8 acc[M_FRAGS][N_FRAGS];
    Q4_UNROLL
    for (int mi = 0; mi < M_FRAGS; ++mi) {
        Q4_UNROLL
        for (int ni = 0; ni < N_FRAGS; ++ni) {
            acc[mi][ni] = q4_wmma_f8{};
        }
    }

    const int n_kb = n_in / BK;

    const q4_v4u zero4 = {0u, 0u, 0u, 0u};
    q4_v4u       wa[A_VEC];
    q4_v4u       xb[B_VEC];

    if (n_kb > 0) {
        Q4_UNROLL
        for (int i = 0; i < A_VEC; ++i) {
            const int rl = r_vec + i * RSTEP;
            const int rg = r0 + rl;
            *reinterpret_cast<q4_v4u *>(sm + (size_t) rl * BK + k_swz) =
                (rg < a.n_rows) ? q4p_load_w_bf16x8<WTYPE>(wbase + (uint64_t) rg * rb, n_in, k_vec) : zero4;
        }
        Q4_UNROLL
        for (int i = 0; i < B_VEC; ++i) {
            const int cl = r_vec + i * RSTEP;
            const int tg = t0 + cl;
            *reinterpret_cast<q4_v4u *>(sm + (size_t) (BM + cl) * BK + k_swz) =
                (tg < a.mm.T) ? *reinterpret_cast<const q4_v4u *>(a.x16 + (int64_t) tg * ldk + k_vec) : zero4;
        }
        q4_sync(it);
    }

    const int warp_m = wrp / WN;
    const int warp_n = wrp % WN;
    const int r_warp = warp_m * (M_FRAGS * 16);
    const int c_warp = warp_n * (N_FRAGS * 16);

    for (int ki = 0; ki < n_kb; ++ki) {
        const bool has_next = (ki + 1 < n_kb);
        if (has_next) {
            const int kn = (ki + 1) * BK;
            Q4_UNROLL
            for (int i = 0; i < A_VEC; ++i) {
                const int rg = r0 + r_vec + i * RSTEP;
                wa[i] = (rg < a.n_rows) ? q4p_load_w_bf16x8<WTYPE>(wbase + (uint64_t) rg * rb, n_in, kn + k_vec)
                                        : zero4;
            }
            Q4_UNROLL
            for (int i = 0; i < B_VEC; ++i) {
                const int tg = t0 + r_vec + i * RSTEP;
                xb[i] = (tg < a.mm.T) ? *reinterpret_cast<const q4_v4u *>(a.x16 + (int64_t) tg * ldk + kn + k_vec)
                                      : zero4;
            }
        }

        Q4_UNROLL_N(1)
        for (int ks = 0; ks < BK; ks += 16) {
            q4_wmma_frag af[M_FRAGS];
            q4_wmma_frag bf[N_FRAGS];
            Q4_UNROLL
            for (int mi = 0; mi < M_FRAGS; ++mi) {
                af[mi] = q4p_frag_swz64(sm, r_warp + mi * 16 + row, ks, hi);
            }
            Q4_UNROLL
            for (int ni = 0; ni < N_FRAGS; ++ni) {
                bf[ni] = q4p_frag_swz64(sm + (size_t) BM * BK, c_warp + ni * 16 + row, ks, hi);
            }
            Q4_UNROLL
            for (int mi = 0; mi < M_FRAGS; ++mi) {
                Q4_UNROLL
                for (int ni = 0; ni < N_FRAGS; ++ni) {
                    acc[mi][ni] = q4p_mma_bf16(bf[ni], af[mi], acc[mi][ni]);
                }
            }
        }

        if (has_next) {
            q4_sync(it);
            Q4_UNROLL
            for (int i = 0; i < A_VEC; ++i) {
                const int rl = r_vec + i * RSTEP;
                *reinterpret_cast<q4_v4u *>(sm + (size_t) rl * BK + k_swz) = wa[i];
            }
            Q4_UNROLL
            for (int i = 0; i < B_VEC; ++i) {
                const int cl = r_vec + i * RSTEP;
                *reinterpret_cast<q4_v4u *>(sm + (size_t) (BM + cl) * BK + k_swz) = xb[i];
            }
            q4_sync(it);
        }
    }

    Q4_UNROLL
    for (int mi = 0; mi < M_FRAGS; ++mi) {
        const int rl = r0 + r_warp + mi * 16 + row;
        if (rl < a.n_rows) {
            Q4_UNROLL
            for (int ni = 0; ni < N_FRAGS; ++ni) {
                const int tb = t0 + c_warp + ni * 16;
                Q4_UNROLL
                for (int i = 0; i < 8; ++i) {
                    const int t = tb + q4p_mma_row(i, hi);
                    if (t < a.mm.T) {
                        q4k_tc_store(a.mm, a.row_off + rl, t, acc[mi][ni][i], false);
                    }
                }
            }
        }
    }
#else
    (void) it;
    (void) lds;
    (void) a;
#endif
}

// Direct-from-quantized FP16 WMMA dense GEMM on AMD RDNA3 / 3.5 / 4 (gfx11 / gfx12):
// decodes quantized weight rows inline into swizzled LDS (eliminating q4k_tc_w dequant launch and w16 DRAM traffic).
template <int BM, int BN, uint32_t WTYPE>
Q4_DEV void q4k_tc_hgemm_hip_f16(const q4_item & it, unsigned char * lds, const q4a_tc_gemm & a) {
#if defined(Q4_MMA_AMD_WMMA)
    static_assert((BM == 128 && BN == 128) || (BM == 128 && BN == 64) || (BM == 64 && BN == 128) ||
                      (BM == 64 && BN == 64),
                  "q4k_tc_hgemm_hip_f16: tile must be 128x128, 128x64, 64x128 or 64x64");
    constexpr int BK      = Q4_TC_AMD_BK;
    constexpr int WM      = (BM == 128 || BN == 64) ? 2 : 1;
    constexpr int WN      = 8 / WM;
    constexpr int M_FRAGS = BM / (WM * 16);
    constexpr int N_FRAGS = BN / (WN * 16);
    constexpr int RSTEP   = Q4_TC_NT / (BK / 8);  // 32 rows per pass
    constexpr int A_VEC   = BM / RSTEP;
    constexpr int B_VEC   = BN / RSTEP;

    const int tid  = it.tid();
    const int wrp  = q4_warp_id(it);
    const int lane = (int) q4_lane(it);
    const int row  = lane & 15;
    const int hi   = lane >> 4;

    int bx = it.bx();
    int by = it.by();
    if (a.swz > 1) {
        const int gx  = (a.n_rows + BM - 1) / BM;
        const int gy  = (a.mm.T + BN - 1) / BN;
        const int lin = bx + by * gx;
        const int sw  = a.swz;
        const int gsz = sw * gy;
        const int grp = lin / gsz;
        const int rem = lin - grp * gsz;
        const int x0  = grp * sw;
        const int csw = (gx - x0) < sw ? (gx - x0) : sw;
        by            = rem / csw;
        bx            = x0 + (rem - by * csw);
    }

    const int       r0    = bx * BM;
    const int       t0    = by * BN;
    const int       ldk   = a.ldk;
    const int       n_in  = a.mm.w.n_in;
    const uint64_t  rb    = a.mm.w.row_bytes;
    const uint8_t * wbase = a.mm.w.data + (uint64_t) a.row_off * rb;
    const int       r_vec = tid >> 3;  // 0..31
    const int       k_chk = tid & 7;   // 0..7
    const int       k_vec = k_chk * 8;
    const int       k_swz = (k_chk ^ (r_vec & 7)) * 8;

    uint16_t * sm = reinterpret_cast<uint16_t *>(lds);

    q4_wmma_f8 acc[M_FRAGS][N_FRAGS];
    Q4_UNROLL
    for (int mi = 0; mi < M_FRAGS; ++mi) {
        Q4_UNROLL
        for (int ni = 0; ni < N_FRAGS; ++ni) {
            acc[mi][ni] = q4_wmma_f8{};
        }
    }

    const int n_kb  = n_in / BK;
    const int k_rot = n_kb > 0 ? (((r0 >> 7) + (t0 >> 7) * 7) % n_kb) : 0;
    auto      k_of  = [&](int ki) -> int {
        const int idx = ki + k_rot;
        return (idx < n_kb ? idx : idx - n_kb) * BK;
    };

    const q4_v4u zero4 = {0u, 0u, 0u, 0u};
    q4_v4u       wa[A_VEC];
    q4_v4u       xb[B_VEC];

    if (n_kb > 0) {
        const int k00 = k_of(0);
        Q4_UNROLL
        for (int i = 0; i < A_VEC; ++i) {
            const int rl = r_vec + i * RSTEP;
            const int rg = r0 + rl;
            *reinterpret_cast<q4_v4u *>(sm + (size_t) rl * BK + k_swz) =
                (rg < a.n_rows) ? q4p_load_w_f16x8<WTYPE>(wbase + (uint64_t) rg * rb, n_in, k00 + k_vec) : zero4;
        }
        Q4_UNROLL
        for (int i = 0; i < B_VEC; ++i) {
            const int cl = r_vec + i * RSTEP;
            const int tg = t0 + cl;
            *reinterpret_cast<q4_v4u *>(sm + (size_t) (BM + cl) * BK + k_swz) =
                (tg < a.mm.T) ? *reinterpret_cast<const q4_v4u *>(a.x16 + (int64_t) tg * ldk + k00 + k_vec) : zero4;
        }
        q4_sync(it);
    }

    const int warp_m = wrp / WN;
    const int warp_n = wrp % WN;
    const int r_warp = warp_m * (M_FRAGS * 16);
    const int c_warp = warp_n * (N_FRAGS * 16);

    for (int ki = 0; ki < n_kb; ++ki) {
        const bool has_next = (ki + 1 < n_kb);
        if (has_next) {
            const int kn = k_of(ki + 1);
            Q4_UNROLL
            for (int i = 0; i < A_VEC; ++i) {
                const int rg = r0 + r_vec + i * RSTEP;
                wa[i] = (rg < a.n_rows) ? q4p_load_w_f16x8<WTYPE>(wbase + (uint64_t) rg * rb, n_in, kn + k_vec)
                                        : zero4;
            }
            Q4_UNROLL
            for (int i = 0; i < B_VEC; ++i) {
                const int tg = t0 + r_vec + i * RSTEP;
                xb[i] = (tg < a.mm.T) ? *reinterpret_cast<const q4_v4u *>(a.x16 + (int64_t) tg * ldk + kn + k_vec)
                                      : zero4;
            }
        }

        Q4_UNROLL
        for (int ks = 0; ks < BK; ks += 16) {
            q4_wmma_frag bf[N_FRAGS];
            Q4_UNROLL
            for (int ni = 0; ni < N_FRAGS; ++ni) {
                bf[ni] = q4p_frag_swz64(sm + (size_t) BM * BK, c_warp + ni * 16 + row, ks, hi);
            }
            Q4_UNROLL
            for (int mi = 0; mi < M_FRAGS; ++mi) {
                const q4_wmma_frag af = q4p_frag_swz64(sm, r_warp + mi * 16 + row, ks, hi);
                Q4_UNROLL
                for (int ni = 0; ni < N_FRAGS; ++ni) {
                    acc[mi][ni] = q4p_mma_fast(bf[ni], af, acc[mi][ni]);
                }
            }
        }

        if (has_next) {
            q4_sync(it);
            Q4_UNROLL
            for (int i = 0; i < A_VEC; ++i) {
                const int rl = r_vec + i * RSTEP;
                *reinterpret_cast<q4_v4u *>(sm + (size_t) rl * BK + k_swz) = wa[i];
            }
            Q4_UNROLL
            for (int i = 0; i < B_VEC; ++i) {
                const int cl = r_vec + i * RSTEP;
                *reinterpret_cast<q4_v4u *>(sm + (size_t) (BM + cl) * BK + k_swz) = xb[i];
            }
            q4_sync(it);
        }
    }

    Q4_UNROLL
    for (int mi = 0; mi < M_FRAGS; ++mi) {
        const int rl = r0 + r_warp + mi * 16 + row;
        if (rl < a.n_rows) {
            Q4_UNROLL
            for (int ni = 0; ni < N_FRAGS; ++ni) {
                const int tb = t0 + c_warp + ni * 16;
                Q4_UNROLL
                for (int i = 0; i < 8; ++i) {
                    const int t = tb + q4p_mma_row(i, hi);
                    if (t < a.mm.T) {
                        const float s_col = (a.inv_cs != nullptr) ? a.inv_cs[t] : 1.0f;
                        q4k_tc_store(a.mm, a.row_off + rl, t, acc[mi][ni][i] * s_col, false);
                    }
                }
            }
        }
    }
#else
    (void) it;
    (void) lds;
    (void) a;
#endif
}

// Fused 4-stream HC up-mix direct-BF16/I8G128 WMMA kernel on AMD RDNA3/3.5/4: reads w_up and optionally FP32 lo
// directly (zero q4k_tc_w, zero q4k_tc_x, zero scaling) and optionally BF16 xn16 (halving xn reads), writing mixed[t, e].
template <uint32_t WTYPE, bool DIRECT_LO = false, bool BF16_XN = false>
Q4_DEV void q4k_tc_mix4_hip_bf16(const q4_item & it, unsigned char * lds, const q4a_tc_gemm & a, const void * xn_ptr,
                                 int ldx) {
#if defined(Q4_MMA_AMD_WMMA)
    constexpr int BE    = 32;
    constexpr int BM    = 128;
    constexpr int BN    = 64;
    constexpr int BK    = Q4_TC_AMD_BK;
    constexpr int RSTEP = Q4_TC_NT / (BK / 8);  // 32 rows per pass
    const int     n_embd = a.n_rows >> 2;
    const int     tid    = it.tid();
    const int     wrp    = q4_warp_id(it);
    const int     lane   = (int) q4_lane(it);
    const int     row    = lane & 15;
    const int     hi     = lane >> 4;

    const int       e0      = it.bx() * BE;
    const int       t0      = it.by() * BN;
    const int       n_in    = a.mm.w.n_in;
    const int       ldk     = a.ldk;
    const bool      use_w16 = (WTYPE == q4::T_BF16) && (a.w16 != nullptr);
    const uint64_t  rb      = use_w16 ? ((uint64_t) ldk * 2u) : a.mm.w.row_bytes;
    const uint8_t * wbase   = use_w16 ? reinterpret_cast<const uint8_t *>(a.w16) : a.mm.w.data;
    const int       r_vec = tid >> 3;  // 0..31
    const int       k_chk = tid & 7;   // 0..7
    const int       k_vec = k_chk * 8;
    const int       k_swz = (k_chk ^ (r_vec & 7)) * 8;

    uint16_t * sm = reinterpret_cast<uint16_t *>(lds);

    q4_wmma_f8 acc[4];
    Q4_UNROLL
    for (int s = 0; s < 4; ++s) {
        acc[s] = q4_wmma_f8{};
    }

    const q4_v4u zero4 = {0u, 0u, 0u, 0u};
    const int    tg0   = t0 + r_vec;
    const int    tg1   = t0 + r_vec + RSTEP;
    const int    n_kb  = n_in / BK;
    const int    k_rot = n_kb > 0 ? ((it.bx() + it.by()) % n_kb) : 0;
    auto         k_of  = [&](int ki) -> int {
        const int idx = ki + k_rot;
        return (idx < n_kb ? idx : idx - n_kb) * BK;
    };
    auto load_xb = [&](int tg, int k_base) -> q4_v4u {
        if (tg >= a.mm.T) {
            return zero4;
        }
        if constexpr (DIRECT_LO) {
            return q4p_f32x8_to_bf16x8(a.mm.x + (int64_t) tg * a.mm.ldx + k_base + k_vec);
        } else {
            return *reinterpret_cast<const q4_v4u *>(a.x16 + (int64_t) tg * ldk + k_base + k_vec);
        }
    };

    q4_v4u wa[4];
    q4_v4u xb[2];

    if (n_kb > 0) {
        const int k00 = k_of(0);
        Q4_UNROLL
        for (int s = 0; s < 4; ++s) {
            const int rl    = (r_vec + s * 8) & 31;
            const int rg    = s * n_embd + e0 + rl;
            const int swz_s = (k_chk ^ (rl & 7)) * 8;
            *reinterpret_cast<q4_v4u *>(sm + (size_t) (s * BE + rl) * BK + swz_s) =
                q4p_load_w_bf16x8<WTYPE>(wbase + (uint64_t) rg * rb, n_in, k00 + k_vec);
        }
        *reinterpret_cast<q4_v4u *>(sm + (size_t) (BM + r_vec) * BK + k_swz)         = load_xb(tg0, k00);
        *reinterpret_cast<q4_v4u *>(sm + (size_t) (BM + r_vec + RSTEP) * BK + k_swz) = load_xb(tg1, k00);
        q4_sync(it);
    }

    const int warp_e = wrp >> 2;
    const int warp_n = wrp & 3;
    const int e_warp = warp_e * 16;
    const int c_warp = warp_n * 16;

    for (int ki = 0; ki < n_kb; ++ki) {
        const bool has_next = (ki + 1 < n_kb);
        if (has_next) {
            const int kn = k_of(ki + 1);
            Q4_UNROLL
            for (int s = 0; s < 4; ++s) {
                const int rl = (r_vec + s * 8) & 31;
                const int rg = s * n_embd + e0 + rl;
                wa[s]        = q4p_load_w_bf16x8<WTYPE>(wbase + (uint64_t) rg * rb, n_in, kn + k_vec);
            }
            xb[0] = load_xb(tg0, kn);
            xb[1] = load_xb(tg1, kn);
        }

        Q4_UNROLL
        for (int ks = 0; ks < BK; ks += 16) {
            const q4_wmma_frag bf = q4p_frag_swz64(sm + (size_t) BM * BK, c_warp + row, ks, hi);
            q4_wmma_frag       af[4];
            Q4_UNROLL
            for (int s = 0; s < 4; ++s) {
                af[s] = q4p_frag_swz64(sm, s * BE + e_warp + row, ks, hi);
            }
            Q4_UNROLL
            for (int s = 0; s < 4; ++s) {
                acc[s] = q4p_mma_bf16(bf, af[s], acc[s]);
            }
        }

        if (has_next) {
            q4_sync(it);
            Q4_UNROLL
            for (int s = 0; s < 4; ++s) {
                const int rl    = (r_vec + s * 8) & 31;
                const int swz_s = (k_chk ^ (rl & 7)) * 8;
                *reinterpret_cast<q4_v4u *>(sm + (size_t) (s * BE + rl) * BK + swz_s) = wa[s];
            }
            *reinterpret_cast<q4_v4u *>(sm + (size_t) (BM + r_vec) * BK + k_swz)         = xb[0];
            *reinterpret_cast<q4_v4u *>(sm + (size_t) (BM + r_vec + RSTEP) * BK + k_swz) = xb[1];
            q4_sync(it);
        }
    }

    const int   e   = e0 + e_warp + row;
    const float alp = a.mm.alpha;
    const int   tb  = t0 + c_warp;
    Q4_UNROLL
    for (int i = 0; i < 8; ++i) {
        const int t = tb + q4p_mma_row(i, hi);
        if (t < a.mm.T) {
            const float g0 = q4x_sigmoid(acc[0][i] * alp);
            const float g1 = q4x_sigmoid(acc[1][i] * alp);
            const float g2 = q4x_sigmoid(acc[2][i] * alp);
            const float g3 = q4x_sigmoid(acc[3][i] * alp);
            if constexpr (BF16_XN) {
                const uint16_t * x16 = reinterpret_cast<const uint16_t *>(xn_ptr) + (int64_t) t * ldx + e;
                const float      x0  = q4_as_f32((uint32_t) x16[0 * n_embd] << 16);
                const float      x1  = q4_as_f32((uint32_t) x16[1 * n_embd] << 16);
                const float      x2  = q4_as_f32((uint32_t) x16[2 * n_embd] << 16);
                const float      x3  = q4_as_f32((uint32_t) x16[3 * n_embd] << 16);
                a.mm.y[(int64_t) t * a.mm.ldy + e] = 0.25f * (g0 * x0 + g1 * x1 + g2 * x2 + g3 * x3);
            } else {
                const float * x = reinterpret_cast<const float *>(xn_ptr) + (int64_t) t * ldx + e;
                a.mm.y[(int64_t) t * a.mm.ldy + e] =
                    0.25f * (g0 * x[0 * n_embd] + g1 * x[1 * n_embd] + g2 * x[2 * n_embd] + g3 * x[3 * n_embd]);
            }
        }
    }
#else
    (void) it;
    (void) lds;
    (void) a;
    (void) xn_ptr;
    (void) ldx;
#endif
}

// Fused HC down + HC inject direct-BF16/I8G128 WMMA kernel on AMD RDNA3/3.5/4 (BM=128, BN=128, BK=64, 34 KiB LDS):
// reads padded BF16 x16 (written once by 1-pass q4k_tc_x_bf16) and direct W_down/W_inj (zero q4k_tc_w, 4x less W traffic
// than BN=32, fused hc_down+hc_inj in 1 GEMM launch).
constexpr size_t q4k_tc_hc_down_hip_bf16_lds() {
    return (size_t) (128 + 128 + 16) * 64u * sizeof(uint16_t);
}

template <uint32_t WTYPE>
Q4_DEV void q4k_tc_hc_down_hip_bf16(const q4_item & it, unsigned char * lds, const q4a_mm & a0, const q4a_mm & a1,
                                    const uint16_t * x16, int32_t ldk) {
#if defined(Q4_MMA_AMD_WMMA)
    constexpr int BM    = 128;
    constexpr int BN    = 128;
    constexpr int BK    = Q4_TC_AMD_BK;
    constexpr int RSTEP = Q4_TC_NT / (BK / 8);  // 32 rows per pass
    constexpr int A_VEC = BM / RSTEP;           // 4
    constexpr int B_VEC = BN / RSTEP;           // 4

    const int tid  = it.tid();
    const int wrp  = q4_warp_id(it);
    const int lane = (int) q4_lane(it);
    const int row  = lane & 15;
    const int hi   = lane >> 4;

    const int       bx     = it.bx();
    const int       r0     = bx * BM;
    const int       t0     = it.by() * BN;
    const int       n_in   = a0.w.n_in;
    const uint64_t  rb0    = a0.w.row_bytes;
    const uint64_t  rb1    = a1.w.row_bytes;
    const uint8_t * w0base = a0.w.data;
    const uint8_t * w1base = a1.w.data;
    const int       r_vec  = tid >> 3;  // 0..31
    const int       k_chk  = tid & 7;   // 0..7
    const int       k_vec  = k_chk * 8;
    const int       k_swz  = (k_chk ^ (r_vec & 7)) * 8;
    const bool      do_inj = (bx == 0 && a1.w.n_out > 0);
    const int       n_kb   = n_in / BK;
    const int       k_rot  = n_kb > 0 ? ((it.by() * 7 + bx * 13) % n_kb) : 0;
    auto            k_of   = [&](int ki) -> int {
        const int idx = ki + k_rot;
        return (idx < n_kb ? idx : idx - n_kb) * BK;
    };

    uint16_t * sm    = reinterpret_cast<uint16_t *>(lds);
    uint16_t * smB   = sm + (size_t) BM * BK;
    uint16_t * smInj = smB + (size_t) BN * BK;

    q4_wmma_f8 acc[4][2];
    Q4_UNROLL
    for (int mi = 0; mi < 4; ++mi) {
        acc[mi][0] = q4_wmma_f8{};
        acc[mi][1] = q4_wmma_f8{};
    }
    q4_wmma_f8 acc_inj[2];
    acc_inj[0] = q4_wmma_f8{};
    acc_inj[1] = q4_wmma_f8{};

    const q4_v4u zero4 = {0u, 0u, 0u, 0u};
    q4_v4u       wa[A_VEC];
    q4_v4u       xb[B_VEC];
    q4_v4u       wi = zero4;

    if (n_kb > 0) {
        const int k00 = k_of(0);
        Q4_UNROLL
        for (int i = 0; i < A_VEC; ++i) {
            const int rl = r_vec + i * RSTEP;
            const int rg = r0 + rl;
            *reinterpret_cast<q4_v4u *>(sm + (size_t) rl * BK + k_swz) =
                (rg < a0.w.n_out) ? q4p_load_w_bf16x8<WTYPE>(w0base + (uint64_t) rg * rb0, n_in, k00 + k_vec) : zero4;
        }
        Q4_UNROLL
        for (int i = 0; i < B_VEC; ++i) {
            const int cl = r_vec + i * RSTEP;
            const int tg = t0 + cl;
            *reinterpret_cast<q4_v4u *>(smB + (size_t) cl * BK + k_swz) =
                (tg < a0.T) ? *reinterpret_cast<const q4_v4u *>(x16 + (int64_t) tg * ldk + k00 + k_vec) : zero4;
        }
        if (do_inj && r_vec < 16) {
            *reinterpret_cast<q4_v4u *>(smInj + (size_t) r_vec * BK + k_swz) =
                (r_vec < a1.w.n_out) ? q4p_load_w_bf16x8<WTYPE>(w1base + (uint64_t) r_vec * rb1, n_in, k00 + k_vec)
                                     : zero4;
        }
        q4_sync(it);
    }

    const int  warp_m   = wrp >> 2;  // 0..1 -> 64 rows each
    const int  warp_n   = wrp & 3;   // 0..3 -> 32 cols each
    const int  r_warp   = warp_m * 64;
    const int  c_warp   = warp_n * 32;
    const bool wave_inj = do_inj && (warp_m == 0);

    for (int ki = 0; ki < n_kb; ++ki) {
        const bool has_next = (ki + 1 < n_kb);
        if (has_next) {
            const int kn = k_of(ki + 1);
            Q4_UNROLL
            for (int i = 0; i < A_VEC; ++i) {
                const int rg = r0 + r_vec + i * RSTEP;
                wa[i] = (rg < a0.w.n_out) ? q4p_load_w_bf16x8<WTYPE>(w0base + (uint64_t) rg * rb0, n_in, kn + k_vec)
                                          : zero4;
            }
            Q4_UNROLL
            for (int i = 0; i < B_VEC; ++i) {
                const int tg = t0 + r_vec + i * RSTEP;
                xb[i] = (tg < a0.T) ? *reinterpret_cast<const q4_v4u *>(x16 + (int64_t) tg * ldk + kn + k_vec) : zero4;
            }
            if (do_inj && r_vec < 16) {
                wi = (r_vec < a1.w.n_out)
                         ? q4p_load_w_bf16x8<WTYPE>(w1base + (uint64_t) r_vec * rb1, n_in, kn + k_vec)
                         : zero4;
            }
        }

        Q4_UNROLL
        for (int ks = 0; ks < BK; ks += 16) {
            const q4_wmma_frag bf0 = q4p_frag_swz64(smB, c_warp + 0 + row, ks, hi);
            const q4_wmma_frag bf1 = q4p_frag_swz64(smB, c_warp + 16 + row, ks, hi);
            Q4_UNROLL
            for (int mi = 0; mi < 4; ++mi) {
                const q4_wmma_frag af = q4p_frag_swz64(sm, r_warp + mi * 16 + row, ks, hi);
                acc[mi][0]            = q4p_mma_bf16(bf0, af, acc[mi][0]);
                acc[mi][1]            = q4p_mma_bf16(bf1, af, acc[mi][1]);
            }
            if (wave_inj) {
                const q4_wmma_frag afi = q4p_frag_swz64(smInj, row, ks, hi);
                acc_inj[0]             = q4p_mma_bf16(bf0, afi, acc_inj[0]);
                acc_inj[1]             = q4p_mma_bf16(bf1, afi, acc_inj[1]);
            }
        }

        if (has_next) {
            q4_sync(it);
            Q4_UNROLL
            for (int i = 0; i < A_VEC; ++i) {
                const int rl = r_vec + i * RSTEP;
                *reinterpret_cast<q4_v4u *>(sm + (size_t) rl * BK + k_swz) = wa[i];
            }
            Q4_UNROLL
            for (int i = 0; i < B_VEC; ++i) {
                const int cl = r_vec + i * RSTEP;
                *reinterpret_cast<q4_v4u *>(smB + (size_t) cl * BK + k_swz) = xb[i];
            }
            if (do_inj && r_vec < 16) {
                *reinterpret_cast<q4_v4u *>(smInj + (size_t) r_vec * BK + k_swz) = wi;
            }
            q4_sync(it);
        }
    }

    Q4_UNROLL
    for (int mi = 0; mi < 4; ++mi) {
        const int rl = r0 + r_warp + mi * 16 + row;
        if (rl < a0.w.n_out) {
            Q4_UNROLL
            for (int ni = 0; ni < 2; ++ni) {
                const int tb = t0 + c_warp + ni * 16;
                Q4_UNROLL
                for (int i = 0; i < 8; ++i) {
                    const int t = tb + q4p_mma_row(i, hi);
                    if (t < a0.T) {
                        q4k_tc_store(a0, rl, t, acc[mi][ni][i], false);
                    }
                }
            }
        }
    }
    if (wave_inj && row < a1.w.n_out) {
        Q4_UNROLL
        for (int ni = 0; ni < 2; ++ni) {
            const int tb = t0 + c_warp + ni * 16;
            Q4_UNROLL
            for (int i = 0; i < 8; ++i) {
                const int t = tb + q4p_mma_row(i, hi);
                if (t < a1.T) {
                    q4k_tc_store(a1, row, t, acc_inj[ni][i], false);
                }
            }
        }
    }
#else
    (void) it;
    (void) lds;
    (void) a0;
    (void) a1;
    (void) x16;
    (void) ldk;
#endif
}

#if defined(Q4_GPU_HIP) && !defined(Q4_GPU_EMU)
// ================================================================================================================
// AMD RDNA3 / 3.5 (gfx11) native INT8 WMMA prompt kernels for T_I8G128 dense layers (2x WMMA rate vs BF16,
// zero weight dequant, exact int32 per-128-element group dot + ascending group FMA, <= 18.5 KiB LDS).

template <int BM, int BN>
constexpr size_t q4k_tc_hgemm_hip_i8g128_lds() {
    return (size_t) (BM + BN) * 64u + (size_t) (BM + BN) * sizeof(float);
}

#    if defined(__GFX11__)
using q4p_i8_v4  = int __attribute__((ext_vector_type(4)));
using q4p_i8_acc = int __attribute__((ext_vector_type(8)));

Q4_DEV int q4p_i8_swz16(int row, int seg) {
    return (seg ^ ((row >> 1) & 3)) << 2;
}

Q4_DEV q4p_i8_acc q4p_wmma_i8_gfx11(q4p_i8_v4 a, q4p_i8_v4 b, q4p_i8_acc c) {
    return __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a, true, b, c, false);
}
#    endif

template <int BM, int BN>
Q4_DEV void q4k_tc_hgemm_hip_i8g128(const q4_item & it, unsigned char * lds, const q4a_tc_gemm & a,
                                    const uint8_t * xq, uint64_t xq_rb) {
#    if defined(__GFX11__)
    static_assert((BM == 128 && BN == 128) || (BM == 128 && BN == 64) || (BM == 64 && BN == 128) ||
                      (BM == 64 && BN == 64),
                  "q4k_tc_hgemm_hip_i8g128: tile must be 128x128, 128x64, 64x128 or 64x64");
    constexpr int WM      = (BM == 128 || BN == 64) ? 2 : 1;
    constexpr int WN      = 8 / WM;
    constexpr int M_FRAGS = BM / (WM * 16);
    constexpr int N_FRAGS = BN / (WN * 16);
    constexpr int A_VEC   = BM / 64;
    constexpr int B_VEC   = BN / 64;

    const int tid  = it.tid();
    const int wrp  = q4_warp_id(it);
    const int lane = (int) q4_lane(it);
    const int row  = lane & 15;
    const int hi   = lane >> 4;

    int bx = it.bx();
    int by = it.by();
    if (a.swz > 1) {
        const int gx  = (a.n_rows + BM - 1) / BM;
        const int gy  = (a.mm.T + BN - 1) / BN;
        const int lin = bx + by * gx;
        const int sw  = a.swz;
        const int gsz = sw * gy;
        const int grp = lin / gsz;
        const int rem = lin - grp * gsz;
        const int x0  = grp * sw;
        const int csw = (gx - x0) < sw ? (gx - x0) : sw;
        by            = rem / csw;
        bx            = x0 + (rem - by * csw);
    }

    const int       r0    = bx * BM;
    const int       t0    = by * BN;
    const int       n_in  = a.mm.w.n_in;
    const int       ng    = n_in >> 7;
    const uint64_t  rb    = a.mm.w.row_bytes;
    const uint8_t * wbase = a.mm.w.data + (uint64_t) a.row_off * rb;
    const int       r_vec = tid >> 2;  // 0..63
    const int       k_seg = tid & 3;   // 0..3
    const int       k_off = k_seg * 16;
    const int       k_swz = q4p_i8_swz16(r_vec, k_seg);

    int32_t * smA  = reinterpret_cast<int32_t *>(lds);
    int32_t * smB  = smA + (size_t) BM * 16u;
    float *   smSw = reinterpret_cast<float *>(smB + (size_t) BN * 16u);
    float *   smSx = smSw + BM;

    q4_wmma_f8 facc[M_FRAGS][N_FRAGS];
    Q4_UNROLL
    for (int mi = 0; mi < M_FRAGS; ++mi) {
        Q4_UNROLL
        for (int ni = 0; ni < N_FRAGS; ++ni) {
            facc[mi][ni] = q4_wmma_f8{};
        }
    }

    const q4_v4u zero4 = {0u, 0u, 0u, 0u};
    q4_v4u       wa[A_VEC];
    q4_v4u       xb[B_VEC];

    if (ng > 0) {
        Q4_UNROLL
        for (int i = 0; i < A_VEC; ++i) {
            const int rl = r_vec + i * 64;
            const int rg = r0 + rl;
            *reinterpret_cast<q4_v4u *>(smA + (size_t) rl * 16u + k_swz) =
                (rg < a.n_rows) ? *reinterpret_cast<const q4_v4u *>(wbase + (uint64_t) rg * rb + k_off) : zero4;
        }
        Q4_UNROLL
        for (int i = 0; i < B_VEC; ++i) {
            const int cl = r_vec + i * 64;
            const int tg = t0 + cl;
            *reinterpret_cast<q4_v4u *>(smB + (size_t) cl * 16u + k_swz) =
                (tg < a.mm.T) ? *reinterpret_cast<const q4_v4u *>(xq + (uint64_t) tg * xq_rb + k_off) : zero4;
        }
        if (tid < BM) {
            const int rg = r0 + tid;
            smSw[tid]    = (rg < a.n_rows) ? reinterpret_cast<const float *>(wbase + (uint64_t) rg * rb + n_in)[0] : 0.0f;
        }
        if (tid < BN) {
            const int tg = t0 + tid;
            smSx[tid]    = (tg < a.mm.T) ? reinterpret_cast<const float *>(xq + (uint64_t) tg * xq_rb + n_in)[0] : 0.0f;
        }
        q4_sync(it);
    }

    const int warp_m = wrp / WN;
    const int warp_n = wrp % WN;
    const int r_warp = warp_m * (M_FRAGS * 16);
    const int c_warp = warp_n * (N_FRAGS * 16);

    for (int g = 0; g < ng; ++g) {
        q4p_i8_acc iacc[M_FRAGS][N_FRAGS];
        Q4_UNROLL
        for (int mi = 0; mi < M_FRAGS; ++mi) {
            Q4_UNROLL
            for (int ni = 0; ni < N_FRAGS; ++ni) {
                iacc[mi][ni] = {0, 0, 0, 0, 0, 0, 0, 0};
            }
        }

        // Half 0 (k = g*128 + 0..63), prefetch Half 1 (k = g*128 + 64..127)
        const int k1 = g * 128 + 64 + k_off;
        Q4_UNROLL
        for (int i = 0; i < A_VEC; ++i) {
            const int rg = r0 + r_vec + i * 64;
            wa[i]        = (rg < a.n_rows) ? *reinterpret_cast<const q4_v4u *>(wbase + (uint64_t) rg * rb + k1) : zero4;
        }
        Q4_UNROLL
        for (int i = 0; i < B_VEC; ++i) {
            const int tg = t0 + r_vec + i * 64;
            xb[i]        = (tg < a.mm.T) ? *reinterpret_cast<const q4_v4u *>(xq + (uint64_t) tg * xq_rb + k1) : zero4;
        }

        Q4_UNROLL_N(1)
        for (int seg = 0; seg < 4; ++seg) {
            q4p_i8_v4 bf[N_FRAGS];
            Q4_UNROLL
            for (int ni = 0; ni < N_FRAGS; ++ni) {
                const int  c  = c_warp + ni * 16 + row;
                const int4 bv = *reinterpret_cast<const int4 *>(smB + (size_t) c * 16u + q4p_i8_swz16(c, seg));
                bf[ni]        = {bv.x, bv.y, bv.z, bv.w};
            }
            Q4_UNROLL
            for (int mi = 0; mi < M_FRAGS; ++mi) {
                const int       r  = r_warp + mi * 16 + row;
                const int4      av = *reinterpret_cast<const int4 *>(smA + (size_t) r * 16u + q4p_i8_swz16(r, seg));
                const q4p_i8_v4 af = {av.x, av.y, av.z, av.w};
                Q4_UNROLL
                for (int ni = 0; ni < N_FRAGS; ++ni) {
                    iacc[mi][ni] = q4p_wmma_i8_gfx11(bf[ni], af, iacc[mi][ni]);
                }
            }
        }

        q4_sync(it);
        Q4_UNROLL
        for (int i = 0; i < A_VEC; ++i) {
            *reinterpret_cast<q4_v4u *>(smA + (size_t) (r_vec + i * 64) * 16u + k_swz) = wa[i];
        }
        Q4_UNROLL
        for (int i = 0; i < B_VEC; ++i) {
            *reinterpret_cast<q4_v4u *>(smB + (size_t) (r_vec + i * 64) * 16u + k_swz) = xb[i];
        }
        q4_sync(it);

        // Half 1 (k = g*128 + 64..127)
        constexpr bool PREFETCH_OVLP = (M_FRAGS * N_FRAGS <= 4);
        const bool     has_next      = (g + 1 < ng);
        float          nsw = 0.0f, nsx = 0.0f;
        if constexpr (PREFETCH_OVLP) {
            if (has_next) {
                const int kn = (g + 1) * 128 + k_off;
                Q4_UNROLL
                for (int i = 0; i < A_VEC; ++i) {
                    const int rg = r0 + r_vec + i * 64;
                    wa[i]        = (rg < a.n_rows) ? *reinterpret_cast<const q4_v4u *>(wbase + (uint64_t) rg * rb + kn) : zero4;
                }
                Q4_UNROLL
                for (int i = 0; i < B_VEC; ++i) {
                    const int tg = t0 + r_vec + i * 64;
                    xb[i]        = (tg < a.mm.T) ? *reinterpret_cast<const q4_v4u *>(xq + (uint64_t) tg * xq_rb + kn) : zero4;
                }
                if (tid < BM) {
                    const int rg = r0 + tid;
                    nsw = (rg < a.n_rows) ? reinterpret_cast<const float *>(wbase + (uint64_t) rg * rb + n_in)[g + 1] : 0.0f;
                }
                if (tid < BN) {
                    const int tg = t0 + tid;
                    nsx = (tg < a.mm.T) ? reinterpret_cast<const float *>(xq + (uint64_t) tg * xq_rb + n_in)[g + 1] : 0.0f;
                }
            }
        }

        Q4_UNROLL_N(1)
        for (int seg = 0; seg < 4; ++seg) {
            q4p_i8_v4 bf[N_FRAGS];
            Q4_UNROLL
            for (int ni = 0; ni < N_FRAGS; ++ni) {
                const int  c  = c_warp + ni * 16 + row;
                const int4 bv = *reinterpret_cast<const int4 *>(smB + (size_t) c * 16u + q4p_i8_swz16(c, seg));
                bf[ni]        = {bv.x, bv.y, bv.z, bv.w};
            }
            Q4_UNROLL
            for (int mi = 0; mi < M_FRAGS; ++mi) {
                const int       r  = r_warp + mi * 16 + row;
                const int4      av = *reinterpret_cast<const int4 *>(smA + (size_t) r * 16u + q4p_i8_swz16(r, seg));
                const q4p_i8_v4 af = {av.x, av.y, av.z, av.w};
                Q4_UNROLL
                for (int ni = 0; ni < N_FRAGS; ++ni) {
                    iacc[mi][ni] = q4p_wmma_i8_gfx11(bf[ni], af, iacc[mi][ni]);
                }
            }
        }

        // Exact per-128-group fold in ascending group order
        Q4_UNROLL
        for (int ni = 0; ni < N_FRAGS; ++ni) {
            const int tb = c_warp + ni * 16;
            Q4_UNROLL
            for (int i = 0; i < 8; ++i) {
                const float sx = smSx[tb + q4p_mma_row(i, hi)];
                Q4_UNROLL
                for (int mi = 0; mi < M_FRAGS; ++mi) {
                    const float sw  = smSw[r_warp + mi * 16 + row];
                    facc[mi][ni][i] = q4_fma((float) iacc[mi][ni][i], sw * sx, facc[mi][ni][i]);
                }
            }
        }

        if (has_next) {
            if constexpr (!PREFETCH_OVLP) {
                const int kn = (g + 1) * 128 + k_off;
                Q4_UNROLL
                for (int i = 0; i < A_VEC; ++i) {
                    const int rg = r0 + r_vec + i * 64;
                    wa[i] = (rg < a.n_rows) ? *reinterpret_cast<const q4_v4u *>(wbase + (uint64_t) rg * rb + kn) : zero4;
                }
                Q4_UNROLL
                for (int i = 0; i < B_VEC; ++i) {
                    const int tg = t0 + r_vec + i * 64;
                    xb[i] = (tg < a.mm.T) ? *reinterpret_cast<const q4_v4u *>(xq + (uint64_t) tg * xq_rb + kn) : zero4;
                }
                if (tid < BM) {
                    const int rg = r0 + tid;
                    nsw = (rg < a.n_rows) ? reinterpret_cast<const float *>(wbase + (uint64_t) rg * rb + n_in)[g + 1] : 0.0f;
                }
                if (tid < BN) {
                    const int tg = t0 + tid;
                    nsx = (tg < a.mm.T) ? reinterpret_cast<const float *>(xq + (uint64_t) tg * xq_rb + n_in)[g + 1] : 0.0f;
                }
            }
            q4_sync(it);
            Q4_UNROLL
            for (int i = 0; i < A_VEC; ++i) {
                *reinterpret_cast<q4_v4u *>(smA + (size_t) (r_vec + i * 64) * 16u + k_swz) = wa[i];
            }
            Q4_UNROLL
            for (int i = 0; i < B_VEC; ++i) {
                *reinterpret_cast<q4_v4u *>(smB + (size_t) (r_vec + i * 64) * 16u + k_swz) = xb[i];
            }
            if (tid < BM) {
                smSw[tid] = nsw;
            }
            if (tid < BN) {
                smSx[tid] = nsx;
            }
            q4_sync(it);
        }
    }

    Q4_UNROLL
    for (int mi = 0; mi < M_FRAGS; ++mi) {
        const int rl = r0 + r_warp + mi * 16 + row;
        if (rl < a.n_rows) {
            Q4_UNROLL
            for (int ni = 0; ni < N_FRAGS; ++ni) {
                const int tb = t0 + c_warp + ni * 16;
                Q4_UNROLL
                for (int i = 0; i < 8; ++i) {
                    const int t = tb + q4p_mma_row(i, hi);
                    if (t < a.mm.T) {
                        q4k_tc_store(a.mm, a.row_off + rl, t, facc[mi][ni][i], false);
                    }
                }
            }
        }
    }
#    else
    (void) it;
    (void) lds;
    (void) a;
    (void) xq;
    (void) xq_rb;
#    endif
}
#endif

struct q4g_tc_bufs {
    uint16_t * w16     = nullptr;
    uint16_t * w16_lo  = nullptr;
    uint16_t * x16     = nullptr;
    uint16_t * x16_lo  = nullptr;
    float *    inv_wr  = nullptr;
    float *    inv_cs  = nullptr;
    float *    hc_gate = nullptr;
    uint64_t   cap_w16 = 0;
    uint64_t   cap_x16    = 0;
    uint64_t   cap_x16_lo = 0;
    uint64_t   cap_wr  = 0;
    uint64_t   cap_cs  = 0;
    uint64_t   cap_hcg = 0;
};

#if !defined(Q4_GPU_SYCL)
bool q4g_gemm_tc_supported();
bool q4g_tc_bf16_direct_ok(const q4_wdesc & w);
bool q4g_tc_v70_bf16_capable();
bool q4g_tc_hip_bf16_direct_ok(const q4_wdesc & w);
void q4g_gemm_tc(q4g_stream_t s, const q4a_mm & a, const q4g_tc_bufs & b, bool reuse_x = false, bool fp22 = true,
                 const q4_gpu_caps * caps = nullptr, bool kernels2 = false);
bool q4g_hc_down_tc_supported(const q4a_mm & a);
void q4g_hc_down_tc(q4g_stream_t s, const q4a_mm & a, const q4g_tc_bufs & b);
bool q4g_hc_down_v70_bf16_supported(const q4a_mm & a0, const q4a_mm & a1);
void q4g_hc_down_v70_bf16(q4g_stream_t s, const q4a_mm & a0, const q4a_mm & a1, const q4g_tc_bufs & b,
                          const q4_gpu_caps * caps = nullptr);
bool q4g_hc_down_hip_bf16_supported(const q4a_mm & a0, const q4a_mm & a1, const q4_gpu_caps * caps);
void q4g_hc_down_hip_bf16(q4g_stream_t s, const q4a_mm & a0, const q4a_mm & a1, const q4g_tc_bufs & b,
                          bool reuse_x = false);
bool q4g_hc_mix4_supported(const q4a_hc_mix & a);
void q4g_hc_up_mix_tc(q4g_stream_t s, const q4a_hc_mix & a, const q4g_tc_bufs & b, int32_t t_strip,
                      bool mix4 = false, const q4_gpu_caps * caps = nullptr, bool kernels2 = false);
#if defined(Q4_GPU_HIP) && !defined(Q4_GPU_EMU)
void q4g_hc_up_mix_hip_bf16_direct(q4g_stream_t s, const q4a_hc_mix & a, const uint16_t * xn16, int32_t ldx16,
                                   uint16_t * w16_scratch = nullptr, uint64_t cap_w16 = 0);
void q4g_gemm_tc_hip_i8g128(q4g_stream_t s, const q4a_mm & a, const uint8_t * xq, const q4_gpu_caps * caps);
#endif
void q4g_gemm_tc_check();
#endif
