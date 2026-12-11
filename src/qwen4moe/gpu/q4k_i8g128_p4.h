// SPDX-License-Identifier: LicenseRef-Maya-Attribution-1.0
// Project Maya - qwen4moe
//
// gpu/q4k_i8g128_p4.h - Pascal (sm_61..69) tiled INT8 __dp4a prompt GEMM and fused 4-stream HC up-mix for T_I8G128
// dense layers (MAYA_Q4_GPU_DENSE8).
//
// Integer-exact per group of 128: exact int32 dot I_g over each 128-byte group followed by
// q4_fma((float) I_g, sw_g * sx_g, acc) in strictly ascending group order g = 0 .. ng-1, bit-identical to
// q4k_i8g128_imma_gemm and q4k_i8g128_imma_hc_mix4.
//
// Compiles as a no-op stub outside CUDA sm_61..69.

#pragma once

#include "../q4_gguf.h"
#include "q4_gpu.h"
#include "q4a_hc.h"
#include "q4a_mm.h"
#include "q4k_gemv.h"
#include "q4k_i8g128_imma.h"

#include <cstddef>
#include <cstdint>

constexpr int q4k_i8_p4_nt = 256;

Q4_HD size_t q4k_i8g128_p4_gemm_lds() {
    // s_W[8][128] int32 (4096 B) + s_X[8][64] int32 (2048 B) + s_sx[64] float (256 B) = 6400 B
    return (8u * 128u + 8u * 64u) * sizeof(int32_t) + 64u * sizeof(float);
}

Q4_HD size_t q4k_i8g128_p4_hc_mix4_lds() {
    // Epilogue reduces all 4 streams in-warp via shuffle (0 extra SMEM), keeping LDS at 6400 B for higher occupancy.
    return q4k_i8g128_p4_gemm_lds();
}

template <int NT>
Q4_DEV void q4k_i8g128_p4_gemm(const q4_item & it, unsigned char * lds, const q4a_i8g128_imma_gemm & a) {
    static_assert(NT == 256, "q4k_i8g128_p4_gemm: requires NT == 256");
#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 520 && __CUDA_ARCH__ < 700
    const int32_t   N      = a.mm.w.n_out;
    const int32_t   K      = a.mm.w.n_in;
    const int32_t   T      = a.mm.T;
    const int32_t   ng     = K >> 7;
    const uint64_t  w_rb   = a.mm.w.row_bytes;
    const uint64_t  xq_rb  = a.xq_rb;
    const uint8_t * w_base = a.mm.w.data;
    if (w_base == nullptr || a.xq == nullptr || N <= 0 || T <= 0 || ng <= 0) {
        return;
    }

    const int32_t m0 = it.bx() << 7;
    const int32_t n0 = it.by() << 6;
    if (m0 >= N || n0 >= T) {
        return;
    }
    const int32_t col_n = (T - n0) < 64 ? (T - n0) : 64;

    const int32_t tid  = it.tid();
    const int32_t wid  = tid >> 5;   // 0..7 -> 8 tokens each
    const int32_t lane = tid & 31;   // 0..31 -> 4 rows each

    int32_t * const s_W  = q4_lds_take<int32_t>(lds, 8u * 128u);
    int32_t * const s_X  = q4_lds_take<int32_t>(lds, 8u * 64u);
    float * const   s_sx = q4_lds_take<float>(lds, 64u);

    const int32_t wr_idx  = tid >> 1;  // 0..127
    const int32_t wh_idx  = tid & 1;   // 0..1 (16-byte half of BK=32)
    const int32_t w_row   = m0 + wr_idx;
    const bool    w_live  = (w_row < N);
    const uint8_t * w_ptr = w_live ? (w_base + (uint64_t) w_row * w_rb) : nullptr;

    const int32_t xt_idx   = tid >> 1;  // 0..63 when tid < 128
    const int32_t xh_idx   = tid & 1;   // 0..1
    const bool    x_live   = (tid < 128) && (xt_idx < col_n);
    const uint8_t * x_ptr  = x_live ? (a.xq + (uint64_t) (n0 + xt_idx) * xq_rb) : nullptr;

    const int32_t r4_off = lane << 2;
    const int32_t t8_off = wid << 3;
    const int32_t r0_e   = m0 + r4_off;

    const float * sw_ptr[4];
    Q4_UNROLL for (int32_t ir = 0; ir < 4; ++ir) {
        sw_ptr[ir] = (r0_e + ir < N) ? reinterpret_cast<const float *>(w_base + (uint64_t) (r0_e + ir) * w_rb + K) : nullptr;
    }

    float acc[4][8];
    Q4_UNROLL for (int32_t ir = 0; ir < 4; ++ir) {
        Q4_UNROLL for (int32_t jt = 0; jt < 8; ++jt) {
            acc[ir][jt] = 0.0f;
        }
    }

    for (int32_t g = 0; g < ng; ++g) {
        int32_t ig[4][8];
        Q4_UNROLL for (int32_t ir = 0; ir < 4; ++ir) {
            Q4_UNROLL for (int32_t jt = 0; jt < 8; ++jt) {
                ig[ir][jt] = 0;
            }
        }
        if (tid < 64) {
            s_sx[tid] = (tid < col_n) ? reinterpret_cast<const float *>(a.xq + (uint64_t) (n0 + tid) * xq_rb + K)[g] : 0.0f;
        }
        const uint64_t k_g = (uint64_t) g * 128u;
        Q4_UNROLL for (int32_t st = 0; st < 4; ++st) {
            const uint64_t k_off = k_g + (uint64_t) st * 32u + (uint64_t) (wh_idx << 4);
            uint4          wv    = make_uint4(0u, 0u, 0u, 0u);
            if (w_live) {
                wv = *reinterpret_cast<const uint4 *>(w_ptr + k_off);
            }
            const int32_t wk0        = wh_idx << 2;
            s_W[(wk0 + 0) * 128 + wr_idx] = (int32_t) wv.x;
            s_W[(wk0 + 1) * 128 + wr_idx] = (int32_t) wv.y;
            s_W[(wk0 + 2) * 128 + wr_idx] = (int32_t) wv.z;
            s_W[(wk0 + 3) * 128 + wr_idx] = (int32_t) wv.w;

            if (tid < 128) {
                uint4 xv = make_uint4(0u, 0u, 0u, 0u);
                if (x_live) {
                    xv = *reinterpret_cast<const uint4 *>(x_ptr + k_g + (uint64_t) st * 32u + (uint64_t) (xh_idx << 4));
                }
                const int32_t xk0        = xh_idx << 2;
                s_X[(xk0 + 0) * 64 + xt_idx] = (int32_t) xv.x;
                s_X[(xk0 + 1) * 64 + xt_idx] = (int32_t) xv.y;
                s_X[(xk0 + 2) * 64 + xt_idx] = (int32_t) xv.z;
                s_X[(xk0 + 3) * 64 + xt_idx] = (int32_t) xv.w;
            }
            q4_sync(it);

            Q4_UNROLL for (int32_t kk = 0; kk < 8; ++kk) {
                const int4    wv4     = *reinterpret_cast<const int4 *>(s_W + kk * 128 + r4_off);
                const int4    xv0     = *reinterpret_cast<const int4 *>(s_X + kk * 64 + t8_off + 0);
                const int4    xv1     = *reinterpret_cast<const int4 *>(s_X + kk * 64 + t8_off + 4);
                const int32_t wa[4]   = {wv4.x, wv4.y, wv4.z, wv4.w};
                const int32_t xa[8]   = {xv0.x, xv0.y, xv0.z, xv0.w, xv1.x, xv1.y, xv1.z, xv1.w};
                Q4_UNROLL for (int32_t ir = 0; ir < 4; ++ir) {
                    Q4_UNROLL for (int32_t jt = 0; jt < 8; ++jt) {
                        ig[ir][jt] = q4_dp4a(wa[ir], xa[jt], ig[ir][jt]);
                    }
                }
            }
            q4_sync(it);
        }

        // Fold exact int32 group dot into FP32 accumulator in strictly ascending group order
        float sx[8];
        Q4_UNROLL for (int32_t jt = 0; jt < 8; ++jt) {
            sx[jt] = s_sx[t8_off + jt];
        }
        q4_sync(it);  // prevent next group g+1 from overwriting s_sx before all warps finish reading it
        Q4_UNROLL for (int32_t ir = 0; ir < 4; ++ir) {
            const float sw = (sw_ptr[ir] != nullptr) ? sw_ptr[ir][g] : 0.0f;
            Q4_UNROLL for (int32_t jt = 0; jt < 8; ++jt) {
                acc[ir][jt] = q4_fma((float) ig[ir][jt], sw * sx[jt], acc[ir][jt]);
            }
        }
    }

    Q4_UNROLL for (int32_t ir = 0; ir < 4; ++ir) {
        const int32_t r = r0_e + ir;
        if (r < N) {
            Q4_UNROLL for (int32_t jt = 0; jt < 8; ++jt) {
                const int32_t c = n0 + t8_off + jt;
                if (c < T) {
                    q4k_mm_store<q4::T_I8G128>(a.mm, r, c, acc[ir][jt]);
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

// Fused 4-stream T_I8G128 prompt HC up-mix on Pascal:
// Grid: (ceil(n_embd / 32), ceil(T / 64), 1), NT = 256.
// Row layout matches q4k_i8g128_imma_hc_mix4: logical row r = s * 32 + e (s = 0..3, e = 0..31) maps to
// weight row (s * E + e0 + e). Exact ((v0 + v1) + (v2 + v3)) * 0.25f reduction.
template <int NT>
Q4_DEV void q4k_i8g128_p4_hc_mix4(const q4_item & it, unsigned char * lds, const q4a_i8g128_imma_hc_mix4 & a) {
    static_assert(NT == 256, "q4k_i8g128_p4_hc_mix4: requires NT == 256");
#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 520 && __CUDA_ARCH__ < 700
    const int32_t   E      = a.mix.n_embd;
    const int32_t   K      = a.mix.w_up.n_in;
    const int32_t   T      = a.mix.T;
    const int32_t   ng     = K >> 7;
    const uint64_t  w_rb   = a.mix.w_up.row_bytes;
    const uint64_t  xq_rb  = a.xq_rb;
    const uint8_t * w_base = a.mix.w_up.data;
    if (w_base == nullptr || a.xq == nullptr || E <= 0 || T <= 0 || ng <= 0) {
        return;
    }

    const int32_t e0 = it.bx() << 5;
    const int32_t n0 = it.by() << 6;
    if (e0 >= E || n0 >= T) {
        return;
    }
    const int32_t e_valid = (E - e0) < 32 ? (E - e0) : 32;
    const int32_t col_n   = (T - n0) < 64 ? (T - n0) : 64;

    const int32_t tid  = it.tid();
    const int32_t wid  = tid >> 5;
    const int32_t lane = tid & 31;

    unsigned char * p    = lds;
    int32_t * const s_W  = q4_lds_take<int32_t>(p, 8u * 128u);
    int32_t * const s_X  = q4_lds_take<int32_t>(p, 8u * 64u);
    float * const   s_sx = q4_lds_take<float>(p, 64u);

    const int32_t   wr_idx = tid >> 1;   // 0..127 -> stream = wr_idx >> 5, le = wr_idx & 31
    const int32_t   wh_idx = tid & 1;
    const int32_t   ws_ld  = wr_idx >> 5;
    const int32_t   le_ld  = wr_idx & 31;
    const bool      w_live = (le_ld < e_valid);
    const uint8_t * w_ptr  = w_live ? (w_base + (uint64_t) (ws_ld * E + e0 + le_ld) * w_rb) : nullptr;

    const int32_t   xt_idx = tid >> 1;
    const int32_t   xh_idx = tid & 1;
    const bool      x_live = (tid < 128) && (xt_idx < col_n);
    const uint8_t * x_ptr  = x_live ? (a.xq + (uint64_t) (n0 + xt_idx) * xq_rb) : nullptr;

    const int32_t r4_off = lane << 2;  // 4 consecutive elems inside stream (lane >> 3)
    const int32_t t8_off = wid << 3;
    const int32_t my_s   = lane >> 3;         // 0..3
    const int32_t my_le0 = (lane & 7) << 2;   // 0, 4, ..., 28

    const float * sw_ptr[4];
    Q4_UNROLL for (int32_t ir = 0; ir < 4; ++ir) {
        sw_ptr[ir] = (my_le0 + ir < e_valid)
                         ? reinterpret_cast<const float *>(w_base + (uint64_t) (my_s * E + e0 + my_le0 + ir) * w_rb + K)
                         : nullptr;
    }

    float gate[4][8];
    Q4_UNROLL for (int32_t ir = 0; ir < 4; ++ir) {
        Q4_UNROLL for (int32_t jt = 0; jt < 8; ++jt) {
            gate[ir][jt] = 0.0f;
        }
    }

    for (int32_t g = 0; g < ng; ++g) {
        int32_t ig[4][8];
        Q4_UNROLL for (int32_t ir = 0; ir < 4; ++ir) {
            Q4_UNROLL for (int32_t jt = 0; jt < 8; ++jt) {
                ig[ir][jt] = 0;
            }
        }
        if (tid < 64) {
            s_sx[tid] = (tid < col_n) ? reinterpret_cast<const float *>(a.xq + (uint64_t) (n0 + tid) * xq_rb + K)[g] : 0.0f;
        }
        const uint64_t k_g = (uint64_t) g * 128u;
        Q4_UNROLL for (int32_t st = 0; st < 4; ++st) {
            uint4 wv = make_uint4(0u, 0u, 0u, 0u);
            if (w_live) {
                wv = *reinterpret_cast<const uint4 *>(w_ptr + k_g + (uint64_t) st * 32u + (uint64_t) (wh_idx << 4));
            }
            const int32_t wk0             = wh_idx << 2;
            s_W[(wk0 + 0) * 128 + wr_idx] = (int32_t) wv.x;
            s_W[(wk0 + 1) * 128 + wr_idx] = (int32_t) wv.y;
            s_W[(wk0 + 2) * 128 + wr_idx] = (int32_t) wv.z;
            s_W[(wk0 + 3) * 128 + wr_idx] = (int32_t) wv.w;

            if (tid < 128) {
                uint4 xv = make_uint4(0u, 0u, 0u, 0u);
                if (x_live) {
                    xv = *reinterpret_cast<const uint4 *>(x_ptr + k_g + (uint64_t) st * 32u + (uint64_t) (xh_idx << 4));
                }
                const int32_t xk0             = xh_idx << 2;
                s_X[(xk0 + 0) * 64 + xt_idx] = (int32_t) xv.x;
                s_X[(xk0 + 1) * 64 + xt_idx] = (int32_t) xv.y;
                s_X[(xk0 + 2) * 64 + xt_idx] = (int32_t) xv.z;
                s_X[(xk0 + 3) * 64 + xt_idx] = (int32_t) xv.w;
            }
            q4_sync(it);

            Q4_UNROLL for (int32_t kk = 0; kk < 8; ++kk) {
                const int4    wv4   = *reinterpret_cast<const int4 *>(s_W + kk * 128 + r4_off);
                const int4    xv0   = *reinterpret_cast<const int4 *>(s_X + kk * 64 + t8_off + 0);
                const int4    xv1   = *reinterpret_cast<const int4 *>(s_X + kk * 64 + t8_off + 4);
                const int32_t wa[4] = {wv4.x, wv4.y, wv4.z, wv4.w};
                const int32_t xa[8] = {xv0.x, xv0.y, xv0.z, xv0.w, xv1.x, xv1.y, xv1.z, xv1.w};
                Q4_UNROLL for (int32_t ir = 0; ir < 4; ++ir) {
                    Q4_UNROLL for (int32_t jt = 0; jt < 8; ++jt) {
                        ig[ir][jt] = q4_dp4a(wa[ir], xa[jt], ig[ir][jt]);
                    }
                }
            }
            q4_sync(it);
        }

        float sx[8];
        Q4_UNROLL for (int32_t jt = 0; jt < 8; ++jt) {
            sx[jt] = s_sx[t8_off + jt];
        }
        q4_sync(it);  // prevent next group g+1 from overwriting s_sx before all warps finish reading it
        Q4_UNROLL for (int32_t ir = 0; ir < 4; ++ir) {
            const float sw = (sw_ptr[ir] != nullptr) ? sw_ptr[ir][g] : 0.0f;
            Q4_UNROLL for (int32_t jt = 0; jt < 8; ++jt) {
                gate[ir][jt] = q4_fma((float) ig[ir][jt], sw * sx[jt], gate[ir][jt]);
            }
        }
    }

    const float w_scale = a.mix.w_up.scale;
    const bool  vec4_ok = (my_le0 + 3 < e_valid) && ((e0 & 3) == 0) && ((E & 3) == 0) &&
                          ((a.mix.ldx & 3) == 0) && ((a.mix.ldm & 3) == 0) &&
                          (((uintptr_t) a.mix.xn & 15u) == 0u) && (((uintptr_t) a.mix.mixed & 15u) == 0u);
    Q4_UNROLL for (int32_t jt = 0; jt < 8; ++jt) {
        const int32_t lt = t8_off + jt;
        if (lt < col_n) {
            float xv[4];
            const float * xbase = a.mix.xn + (int64_t) (n0 + lt) * a.mix.ldx + (int64_t) my_s * E + (e0 + my_le0);
            if (vec4_ok) {
                const float4 f4 = *reinterpret_cast<const float4 *>(xbase);
                xv[0] = f4.x;
                xv[1] = f4.y;
                xv[2] = f4.z;
                xv[3] = f4.w;
            } else {
                Q4_UNROLL for (int32_t ir = 0; ir < 4; ++ir) {
                    xv[ir] = (my_le0 + ir < e_valid) ? xbase[ir] : 0.0f;
                }
            }
            float mv[4];
            Q4_UNROLL for (int32_t ir = 0; ir < 4; ++ir) {
                const float v    = xv[ir] * q4x_sigmoid(gate[ir][jt] * w_scale);
                const float v01  = v + q4_shfl_xor(it, v, 8);
                const float v0123 = v01 + q4_shfl_xor(it, v01, 16);
                mv[ir] = v0123 * 0.25f;
            }
            if (my_s == 0) {
                float * dst = a.mix.mixed + (int64_t) (n0 + lt) * a.mix.ldm + (e0 + my_le0);
                if (vec4_ok) {
                    *reinterpret_cast<float4 *>(dst) = make_float4(mv[0], mv[1], mv[2], mv[3]);
                } else {
                    Q4_UNROLL for (int32_t ir = 0; ir < 4; ++ir) {
                        if (my_le0 + ir < e_valid) {
                            dst[ir] = mv[ir];
                        }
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
