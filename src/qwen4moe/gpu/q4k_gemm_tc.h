// Project Maya - qwen4moe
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
//   4. q4k_tc_hgemm<BM, BN>         double-buffered 1-pass F16 WMMA GEMM used for hc_up_mix (where F16 suffices).
//   5. q4k_tc_hc_mix_gate<256>      fuses sigmoid(gate) * xn stream mean after computing gate = W_up @ lo via WMMA.

#pragma once

#include "q4k_gemm.h"
#include "q4k_gemvf.h"

#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU)
#    include <mma.h>
#elif defined(Q4_GPU_HIP)
#    include "q4k_amd_mma.h"
typedef uint32_t q4_v4u __attribute__((ext_vector_type(4)));
#endif

#define Q4_TC_NT 256
#define Q4_TC_BK 32
#define Q4_TC_STR 40  // 32 + 8 halfs = 80 bytes (16-byte aligned, bank-conflict-free for WMMA)

// Dynamic epilogue store identical to q4k_mm_store<TYPE>, taking is_f8 at runtime so the WMMA kernel compiles once
// per tile size instead of once per weight type.
Q4_DEV void q4k_tc_store(const q4a_mm & a, int r, int t, float v, bool is_f8) {
    const int ct = a.cols != nullptr ? a.cols[t] : t;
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
    const float * x;
    int32_t       ldx;
    int32_t       n_in;
    int32_t       ldk;
    int32_t       T;
    uint16_t *    x16;
    uint16_t *    x16_lo;
    float *       inv_cs;
};

template <int NT, bool SPLIT>
Q4_DEV void q4k_tc_x_to_f16(const q4_item & it, unsigned char * lds, const q4a_tc_x & a) {
    static_assert(NT == Q4_TC_NT, "q4k_tc_x_to_f16: NT is 256");
    const int t = it.bx();
    if (t >= a.T) {
        return;
    }
    const int     tid    = it.tid();
    const int     n      = a.n_in;
    const int     ldk    = a.ldk;
    const float * src    = a.x + (int64_t) t * a.ldx;
    uint16_t *    dst    = a.x16 + (int64_t) t * ldk;
    uint16_t *    dst_lo = SPLIT ? (a.x16_lo + (int64_t) t * ldk) : nullptr;
    float *       sm     = q4_lds_take<float>(lds, 16);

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
        const int   expo = SPLIT ? q4k_tc_f16_expo(amax) : q4k_f16_expo(amax);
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
    const int   expo = SPLIT ? q4k_tc_f16_expo(amax) : q4k_f16_expo(amax);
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
    uint16_t *      dst_lo = SPLIT ? (a.w16_lo + (int64_t) rl * ldk) : nullptr;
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
};

template <int BM, int BN>
constexpr size_t q4k_tc_hgemm_lds() {
    return (size_t) 2 * (size_t) (BM + BN) * (size_t) Q4_TC_STR * sizeof(uint16_t);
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
    const int r0    = it.bx() * BM;
    const int t0    = it.by() * BN;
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
                *reinterpret_cast<uint4 *>(smBh + (size_t) cl * Q4_TC_STR + k_vec) = vbh[i];
                *reinterpret_cast<uint4 *>(smBl + (size_t) cl * Q4_TC_STR + k_vec) = vbl[i];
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
            q4_sync(it);
            const int rb = r0 + r_warp + mi * 16;
            const int tb = t0 + c_warp + ni * 16;
            Q4_UNROLL
            for (int k = 0; k < 8; ++k) {
                const int o  = k * 32 + lane;
                const int rl = rb + (o & 15);
                const int t  = tb + (o >> 4);
                if (rl < a.n_rows && t < a.mm.T) {
                    const float v = wbuf[o] * a.inv_wr[rl] * a.inv_cs[t];
                    q4k_tc_store(a.mm, a.row_off + rl, t, v, is_f8);
                }
            }
            q4_sync(it);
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
            q4_wmma_h16 bfh[N_FRAGS];
            Q4_UNROLL
            for (int ni = 0; ni < N_FRAGS; ++ni) {
                bfh[ni] = q4p_frag(smBh + (size_t) (c_warp + ni * 16 + row) * Q4_TC_STR + ks);
            }
            Q4_UNROLL
            for (int mi = 0; mi < M_FRAGS; ++mi) {
                const q4_wmma_h16 afh = q4p_frag(smAh + (size_t) (r_warp + mi * 16 + row) * Q4_TC_STR + ks);
                Q4_UNROLL
                for (int ni = 0; ni < N_FRAGS; ++ni) {
                    acc_hi[mi][ni] = q4p_mma(afh, bfh[ni], acc_hi[mi][ni], hi);
                }
                const q4_wmma_h16 afl = q4p_frag(smAl + (size_t) (r_warp + mi * 16 + row) * Q4_TC_STR + ks);
                Q4_UNROLL
                for (int ni = 0; ni < N_FRAGS; ++ni) {
                    acc_lo[mi][ni] = q4p_mma(afl, bfh[ni], acc_lo[mi][ni], hi);
                }
            }
            Q4_UNROLL
            for (int ni = 0; ni < N_FRAGS; ++ni) {
                const q4_wmma_h16 bfl = q4p_frag(smBl + (size_t) (c_warp + ni * 16 + row) * Q4_TC_STR + ks);
                Q4_UNROLL
                for (int mi = 0; mi < M_FRAGS; ++mi) {
                    const q4_wmma_h16 afh = q4p_frag(smAh + (size_t) (r_warp + mi * 16 + row) * Q4_TC_STR + ks);
                    acc_lo[mi][ni]        = q4p_mma(afh, bfl, acc_lo[mi][ni], hi);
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
                    const float v = wbuf[(o >> 4) * 17 + (o & 15)] * a.inv_wr[rl] * a.inv_cs[t];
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
    static_assert(BN == 64 || BN == 128, "q4k_tc_hgemm_x22: BN is 64 or 128");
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
    const int r0    = it.bx() * BM;
    const int t0    = it.by() * BN;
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
            const int  cl = r_vec + i * 64;
            const int  tg = t0 + cl;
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
                const int rg = r0 + r_vec + i * 64;
                va[i] = (rg < a.n_rows) ? *reinterpret_cast<const uint4 *>(a.w16 + (int64_t) rg * ldk + kn + k_vec)
                                        : zero4;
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
                *reinterpret_cast<uint4 *>(smBh + (size_t) cl * Q4_TC_STR + k_vec) = vbh[i];
                *reinterpret_cast<uint4 *>(smBl + (size_t) cl * Q4_TC_STR + k_vec) = vbl[i];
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
            q4_sync(it);
            const int rb = r0 + r_warp + mi * 16;
            const int tb = t0 + c_warp + ni * 16;
            Q4_UNROLL
            for (int k = 0; k < 8; ++k) {
                const int o  = k * 32 + lane;
                const int rl = rb + (o & 15);
                const int t  = tb + (o >> 4);
                if (rl < a.n_rows && t < a.mm.T) {
                    const float v = wbuf[o] * a.inv_wr[rl] * a.inv_cs[t];
                    q4k_tc_store(a.mm, a.row_off + rl, t, v, is_f8);
                }
            }
            q4_sync(it);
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
                    const float v = wbuf[(o >> 4) * 17 + (o & 15)] * a.inv_wr[rl] * a.inv_cs[t];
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
#if defined(Q4_GPU_CUDA) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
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
    const int r0    = it.bx() * BM;
    const int t0    = it.by() * BN;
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
            q4_sync(it);
            const int rb = r0 + r_warp + mi * 16;
            const int tb = t0 + c_warp + ni * 16;
            Q4_UNROLL
            for (int k = 0; k < 8; ++k) {
                const int o  = k * 32 + lane;
                const int rl = rb + (o & 15);
                const int t  = tb + (o >> 4);
                if (rl < a.n_rows && t < a.mm.T) {
                    const float v = wbuf[o] * a.inv_wr[rl] * a.inv_cs[t];
                    q4k_tc_store(a.mm, a.row_off + rl, t, v, is_f8);
                }
            }
            q4_sync(it);
        }
    }
#elif defined(Q4_MMA_AMD_WMMA)
    static_assert(BM == 64 || BM == 128, "q4k_tc_hgemm: BM is 64 or 128");
    static_assert(BN == 64 || BN == 128, "q4k_tc_hgemm: BN is 64 or 128");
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
    // Swizzle CTA grid into 8-row-block vertical strips so W tiles stay hot in L2/MALL across all N-tiles
    const int gx    = (a.n_rows + BM - 1) / BM;
    const int gy    = (a.mm.T + BN - 1) / BN;
    const int lin   = it.by() * gx + it.bx();
    constexpr int SWZ = 8;
    const int strip_sz = SWZ * gy;
    const int strip    = lin / strip_sz;
    const int rem      = lin - strip * strip_sz;
    const int bx_base  = strip * SWZ;
    const int w_strip  = (gx - bx_base < SWZ) ? (gx - bx_base) : SWZ;
    const int swz_bx   = bx_base + (rem % w_strip);
    const int swz_by   = rem / w_strip;
    const int r0    = swz_bx * BM;
    const int t0    = swz_by * BN;
    const int ldk   = a.ldk;
    const int r_vec = tid >> 2;
    const int k_vec = (tid & 3) * 8;

    uint16_t * smA = reinterpret_cast<uint16_t *>(lds);
    uint16_t * smB = smA + (size_t) BM * Q4_TC_STR;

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

    if (ldk > 0) {
        Q4_UNROLL
        for (int i = 0; i < A_VEC; ++i) {
            const int rl = r_vec + i * 64;
            const int rg = r0 + rl;
            *reinterpret_cast<q4_v4u *>(smA + (size_t) rl * Q4_TC_STR + k_vec) =
                (rg < a.n_rows) ? *reinterpret_cast<const q4_v4u *>(a.w16 + (int64_t) rg * ldk + k_vec) : zero4;
        }
        Q4_UNROLL
        for (int i = 0; i < B_VEC; ++i) {
            const int cl = r_vec + i * 64;
            const int tg = t0 + cl;
            *reinterpret_cast<q4_v4u *>(smB + (size_t) cl * Q4_TC_STR + k_vec) =
                (tg < a.mm.T) ? *reinterpret_cast<const q4_v4u *>(a.x16 + (int64_t) tg * ldk + k_vec) : zero4;
        }
        q4_sync(it);
    }

    const int warp_m = wrp / WN;
    const int warp_n = wrp % WN;
    const int r_warp = warp_m * (M_FRAGS * 16);
    const int c_warp = warp_n * (N_FRAGS * 16);

    for (int k0 = 0; k0 < ldk; k0 += Q4_TC_BK) {
        const int kn = k0 + Q4_TC_BK;
        if (kn < ldk) {
            Q4_UNROLL
            for (int i = 0; i < A_VEC; ++i) {
                const int rg = r0 + r_vec + i * 64;
                wa[i]        = (rg < a.n_rows)
                                   ? *reinterpret_cast<const q4_v4u *>(a.w16 + (int64_t) rg * ldk + kn + k_vec)
                                   : zero4;
            }
            Q4_UNROLL
            for (int i = 0; i < B_VEC; ++i) {
                const int tg = t0 + r_vec + i * 64;
                xb[i]        = (tg < a.mm.T)
                                   ? *reinterpret_cast<const q4_v4u *>(a.x16 + (int64_t) tg * ldk + kn + k_vec)
                                   : zero4;
            }
        }

        for (int ks = 0; ks < Q4_TC_BK; ks += 16) {
            q4_wmma_h16 bf[N_FRAGS];
            Q4_UNROLL
            for (int ni = 0; ni < N_FRAGS; ++ni) {
                bf[ni] = q4p_frag(smB + (size_t) (c_warp + ni * 16 + row) * Q4_TC_STR + ks);
            }
            Q4_UNROLL
            for (int mi = 0; mi < M_FRAGS; ++mi) {
                const q4_wmma_h16 af = q4p_frag(smA + (size_t) (r_warp + mi * 16 + row) * Q4_TC_STR + ks);
                Q4_UNROLL
                for (int ni = 0; ni < N_FRAGS; ++ni) {
                    acc[mi][ni] = q4p_mma(af, bf[ni], acc[mi][ni], hi);
                }
            }
        }
        q4_sync(it);

        if (kn < ldk) {
            Q4_UNROLL
            for (int i = 0; i < A_VEC; ++i) {
                const int rl = r_vec + i * 64;
                *reinterpret_cast<q4_v4u *>(smA + (size_t) rl * Q4_TC_STR + k_vec) = wa[i];
            }
            Q4_UNROLL
            for (int i = 0; i < B_VEC; ++i) {
                const int cl = r_vec + i * 64;
                *reinterpret_cast<q4_v4u *>(smB + (size_t) cl * Q4_TC_STR + k_vec) = xb[i];
            }
            q4_sync(it);
        }
    }

    float *    wbuf  = reinterpret_cast<float *>(lds) + (size_t) wrp * (16u * 17u);
    const bool is_f8 = a.is_f8 != 0;
    Q4_UNROLL
    for (int mi = 0; mi < M_FRAGS; ++mi) {
        Q4_UNROLL
        for (int ni = 0; ni < N_FRAGS; ++ni) {
            Q4_UNROLL
            for (int i = 0; i < 8; ++i) {
                wbuf[row * 17 + q4p_mma_row(i, hi)] = acc[mi][ni][i];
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
                    const float v = wbuf[(o >> 4) * 17 + (o & 15)] * a.inv_wr[rl] * a.inv_cs[t];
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

struct q4a_hc_mix;

#if !defined(Q4_GPU_SYCL)
bool q4g_gemm_tc_supported();
void q4g_gemm_tc(q4g_stream_t s, const q4a_mm & a, const q4g_tc_bufs & b, bool reuse_x = false, bool fp22 = true);
void q4g_hc_up_mix_tc(q4g_stream_t s, const q4a_hc_mix & a, const q4g_tc_bufs & b);
void q4g_gemm_tc_check();
#endif
