// SPDX-License-Identifier: LicenseRef-Maya-Attribution-1.0
// Project Maya - qwen4moe
//
// gpu/q4k_fitq_rot_a8.h - Portable FITQ 1.0 input rotation + symmetric per-row A8 quantization
// (xq packed 4x int8 per int32, x_scale = amax/127, exact int32 x_sum, plus optional scaled FP16 xh).
// Shared across CUDA, HIP, SYCL, and CPU emulation. Zero Q4_WARP assumptions, zero FP64, zero GNU extensions.

#pragma once

#include "q4_gpu.h"
#include "q4k_fitq_canon.h"

#include <cstddef>
#include <cstdint>

struct q4a_fitq_rot_a8 {
    const float *              x         = nullptr;  // input activations (original basis)
    const float *              xrot_in   = nullptr;  // optional pre-rotated float buffer (K > 4096 fallback)
    int32_t *                  xq        = nullptr;  // output packed int8 [rows][K / 4]
    float *                    x_scale   = nullptr;  // output per-row scale [rows] (amax / 127.0f)
    int32_t *                  x_sum     = nullptr;  // output per-row exact sum of int8 xq [rows]
    uint16_t *                 xh        = nullptr;  // optional scaled FP16 [rows][K] (values in [-127, 127])
    const q4_fitq_slice_desc * fitq      = nullptr;  // device slice descriptors
    const int32_t *            cols      = nullptr;  // optional gather indices (mode 0 or mode 2)
    const int32_t *            tiles     = nullptr;  // grouped MoE tiles [n_tiles][3] = {expert, c0, nc} (mode 2)
    const int32_t *            sel       = nullptr;  // per-slot expert ids [T][lsel] (mode 1)
    int32_t                    K         = 0;
    int32_t                    ldx       = 0;
    int32_t                    T         = 0;        // rows (mode 0), tokens (mode 1), or tiles (mode 2)
    int32_t                    t0        = 0;        // starting row / token / tile offset
    int32_t                    k0        = 0;        // mode 1: 0 = row t, >0 = row (t0+lt)*k0+j
    int32_t                    k_il      = 0;        // mode 1: active experts per token
    int32_t                    lsel      = 0;        // mode 1: stride of sel
    int32_t                    mode      = 0;        // 0 = 2-D/shared, 1 = per-slot MoE, 2 = grouped tiles
};

constexpr int q4k_fitq_a8_max_fused_k = 4096;

Q4_HD size_t q4k_fitq_rot_a8_lds(int32_t K, int32_t nt) {
    return q4k_fitq_align16((size_t) K * sizeof(float)) +
           q4k_fitq_align16((size_t) nt * sizeof(float));
}

Q4_HD size_t q4k_fitq_quant_row_lds(int32_t nt) {
    return q4k_fitq_align16((size_t) nt * sizeof(float));
}

Q4_DEV int32_t q4k_fitq_clamp_i8(float v) {
    int32_t q = (int32_t) q4_rintf(v);
    if (q < -127) {
        q = -127;
    } else if (q > 127) {
        q = 127;
    }
    return q;
}

// Fused input rotation + A8 quantization for one row of K <= 4096 elements inside a single work-group of NT threads.
// Uses portable sub-group/warp shuffles (valid for all Q4_WARP >= 16) for FWHT stages h = 1, 2, 4, 8 and for
// amax / x_sum reductions, cutting work-group barriers from 27 down to 9 while staying bit-identical.
template <int NT>
Q4_DEV void q4k_fitq_rot_a8_one(const q4_item & it, float * s, float * red_f, const float * x_row,
                                int32_t * xq_row, float * scale_out, int32_t * sum_out, uint16_t * xh_row,
                                const q4_fitq_slice_desc & d, int32_t K) {
    const int tid    = it.tid();
    const int rot_in = d.rot_in > 1 ? d.rot_in : 1;
    const int lane   = (int) q4_lane(it);
    const int wid    = q4_warp_id(it);
    const int nw     = NT / Q4_WARP;

    // 1. Load with optional in_perm + in_signs; when rot_in >= 16, run FWHT stages h = 1, 2, 4, 8 in registers
    const bool reg_fwht = (rot_in >= 16);
    for (int base = 0; base < K; base += NT) {
        const int i = base + tid;
        float     v = 0.0f;
        if (i < K) {
            const int col = d.in_perm != nullptr ? d.in_perm[i] : i;
            v             = x_row[col];
            if (rot_in > 1 && d.in_signs != nullptr) {
                const uint32_t sw = d.in_signs[i >> 5];
                if ((sw >> (i & 31)) & 1u) {
                    v = -v;
                }
            }
        }
        if (reg_fwht) {
            const float o1 = q4_shfl_xor(it, v, 1);
            v              = (tid & 1) ? (o1 - v) : (v + o1);
            const float o2 = q4_shfl_xor(it, v, 2);
            v              = (tid & 2) ? (o2 - v) : (v + o2);
            const float o4 = q4_shfl_xor(it, v, 4);
            v              = (tid & 4) ? (o4 - v) : (v + o4);
            const float o8 = q4_shfl_xor(it, v, 8);
            v              = (tid & 8) ? (o8 - v) : (v + o8);
        }
        if (i < K) {
            s[i] = v;
        }
    }

    // 2. Remaining orthonormal Sylvester FWHT stages in LDS
    if (rot_in > 1) {
        const int half_b      = rot_in >> 1;
        const int total_pairs = K >> 1;
        for (int h = reg_fwht ? 16 : 1; h < rot_in; h <<= 1) {
            q4_sync(it);
            for (int p = tid; p < total_pairs; p += NT) {
                const int   bi = p / half_b;
                const int   q  = p - bi * half_b;
                const int   lo = q & (h - 1);
                const int   i0 = bi * rot_in + ((q - lo) << 1) + lo;
                const int   i1 = i0 + h;
                const float u  = s[i0];
                const float v  = s[i1];
                s[i0]          = u + v;
                s[i1]          = u - v;
            }
        }
        q4_sync(it);
    } else {
        q4_sync(it);
    }

    // 3. Apply 1/sqrt(rot_in) and find per-row amax via warp/sub-group shuffle reduction
    const float inv_sqrt = rot_in > 1 ? q4k_fitq_inv_sqrt_pow2(rot_in) : 1.0f;
    float       local_mx = 0.0f;
    for (int i = tid; i < K; i += NT) {
        const float v = s[i] * inv_sqrt;
        s[i]          = v;
        const float a = q4_fabsf(v);
        if (a > local_mx) {
            local_mx = a;
        }
    }
    const float wmx = q4_warp_max(it, local_mx);
    if (lane == 0) {
        red_f[wid] = wmx;
    }
    q4_sync(it);
    float amax = 0.0f;
    for (int w = 0; w < nw; ++w) {
        if (red_f[w] > amax) {
            amax = red_f[w];
        }
    }
    const float scale = amax > 0.0f ? (amax * (1.0f / 127.0f)) : 0.0f;
    const float inv_s = amax > 0.0f ? (127.0f / amax) : 0.0f;

    // 4. Quantize groups of 4 into packed int32_t xq (+ optional scaled FP16 xh) and accumulate exact x_sum
    const int k4_n      = K >> 2;
    int32_t   local_sum = 0;
    for (int k4 = tid; k4 < k4_n; k4 += NT) {
        const int     b  = k4 << 2;
        const float   v0 = s[b + 0] * inv_s;
        const float   v1 = s[b + 1] * inv_s;
        const float   v2 = s[b + 2] * inv_s;
        const float   v3 = s[b + 3] * inv_s;
        const int32_t q0 = q4k_fitq_clamp_i8(v0);
        const int32_t q1 = q4k_fitq_clamp_i8(v1);
        const int32_t q2 = q4k_fitq_clamp_i8(v2);
        const int32_t q3 = q4k_fitq_clamp_i8(v3);
        const uint32_t pk = (uint32_t) (uint8_t) (int8_t) q0 |
                            ((uint32_t) (uint8_t) (int8_t) q1 << 8) |
                            ((uint32_t) (uint8_t) (int8_t) q2 << 16) |
                            ((uint32_t) (uint8_t) (int8_t) q3 << 24);
        xq_row[k4] = (int32_t) pk;
        local_sum += (q0 + q1 + q2 + q3);
        if (xh_row != nullptr) {
            xh_row[b + 0] = q4_f32_to_f16(v0);
            xh_row[b + 1] = q4_f32_to_f16(v1);
            xh_row[b + 2] = q4_f32_to_f16(v2);
            xh_row[b + 3] = q4_f32_to_f16(v3);
        }
    }

    // Exact int32 warp/sub-group sum reduction (1 barrier instead of 8)
    int32_t wsum = local_sum;
    for (int off = Q4_WARP >> 1; off > 0; off >>= 1) {
        wsum += q4_shfl_xor(it, wsum, off);
    }
    int32_t * const red_i = reinterpret_cast<int32_t *>(red_f);
    q4_sync(it);
    if (lane == 0) {
        red_i[wid] = wsum;
    }
    q4_sync(it);
    if (tid == 0) {
        int32_t total = 0;
        for (int w = 0; w < nw; ++w) {
            total += red_i[w];
        }
        *scale_out = scale;
        *sum_out   = total;
    }
}

// Kernel body: fused input rotation + A8 quantization for K <= 4096 (all 3 modes: dense, per-slot MoE, grouped tiles).
template <int NT>
Q4_DEV void q4k_fitq_rot_a8(const q4_item & it, unsigned char * lds, const q4a_fitq_rot_a8 & a) {
    static_assert(NT % 64 == 0 && NT <= Q4_NT_MAX, "q4k_fitq_rot_a8: NT must be multiple of 64, <= Q4_NT_MAX");
    float * const s     = q4_lds_take<float>(lds, (size_t) a.K);
    float * const red_f = q4_lds_take<float>(lds, (size_t) NT);
    const int     k4    = a.K >> 2;

    if (a.mode == 0) {
        const int r = it.bx();
        if (r >= a.T) {
            return;
        }
        const int     src_idx = a.cols != nullptr ? a.cols[a.t0 + r] : (a.t0 + r);
        const float * x_row   = a.x + (int64_t) src_idx * a.ldx;
        uint16_t *    xh_row  = a.xh != nullptr ? (a.xh + (int64_t) r * a.K) : nullptr;
        q4k_fitq_rot_a8_one<NT>(it, s, red_f, x_row, a.xq + (int64_t) r * k4, a.x_scale + r, a.x_sum + r, xh_row,
                                a.fitq[0], a.K);
        return;
    }
    if (a.mode == 1) {
        const int slot = it.bx();
        if (slot >= a.T * a.k_il) {
            return;
        }
        const int     lt    = slot / a.k_il;
        const int     j     = slot - lt * a.k_il;
        const int     t     = a.t0 + lt;
        const int     e     = a.sel[(int64_t) t * a.lsel + j];
        const int     xr    = a.k0 > 0 ? (t * a.k0 + j) : t;
        const float * x_row = a.x + (int64_t) xr * a.ldx;
        uint16_t *    xh_row = a.xh != nullptr ? (a.xh + (int64_t) slot * a.K) : nullptr;
        q4k_fitq_rot_a8_one<NT>(it, s, red_f, x_row, a.xq + (int64_t) slot * k4, a.x_scale + slot, a.x_sum + slot,
                                xh_row, a.fitq[e], a.K);
        return;
    }
    // Mode 2: grouped MoE tiles (bx = local tile index in [0, a.T), loops over nc <= 64 slots in tile)
    const int lti = it.bx();
    if (lti >= a.T) {
        return;
    }
    const int ti = a.t0 + lti;
    const int e  = a.tiles[3 * ti + 0];
    const int c0 = a.tiles[3 * ti + 1];
    const int nc = a.tiles[3 * ti + 2];
    if (e < 0 || nc <= 0) {
        return;
    }
    const q4_fitq_slice_desc d = a.fitq[e];
    for (int j = 0; j < nc; ++j) {
        const int     src_col = a.cols != nullptr ? a.cols[c0 + j] : (c0 + j);
        const int     dst_row = lti * 64 + j;
        const float * x_row   = a.x + (int64_t) src_col * a.ldx;
        uint16_t *    xh_row  = a.xh != nullptr ? (a.xh + (int64_t) dst_row * a.K) : nullptr;
        q4k_fitq_rot_a8_one<NT>(it, s, red_f, x_row, a.xq + (int64_t) dst_row * k4, a.x_scale + dst_row,
                                a.x_sum + dst_row, xh_row, d, a.K);
        q4_sync(it);
    }
}

// Fallback row quantizer for arbitrary K > 4096 (reads pre-rotated float rows from a.xrot_in, grid = (n_rows, 1)).
template <int NT>
Q4_DEV void q4k_fitq_quant_row_a8(const q4_item & it, unsigned char * lds, const q4a_fitq_rot_a8 & a) {
    static_assert(NT % 64 == 0 && NT <= Q4_NT_MAX, "q4k_fitq_quant_row_a8: NT must be multiple of 64, <= Q4_NT_MAX");
    const int r = it.bx();
    if (r >= a.T) {
        return;
    }
    const int     tid   = it.tid();
    float * const red_f = q4_lds_take<float>(lds, (size_t) NT);
    const float * xr    = a.xrot_in + (int64_t) r * a.K;
    float         lmx   = 0.0f;
    for (int i = tid; i < a.K; i += NT) {
        const float v = q4_fabsf(xr[i]);
        if (v > lmx) {
            lmx = v;
        }
    }
    red_f[tid] = lmx;
    q4_sync(it);
    for (int off = NT >> 1; off > 0; off >>= 1) {
        if (tid < off) {
            const float o = red_f[tid + off];
            if (o > red_f[tid]) {
                red_f[tid] = o;
            }
        }
        q4_sync(it);
    }
    const float amax  = red_f[0];
    const float scale = amax > 0.0f ? (amax * (1.0f / 127.0f)) : 0.0f;
    const float inv_s = amax > 0.0f ? (127.0f / amax) : 0.0f;

    const int       k4_n   = a.K >> 2;
    int32_t * const xq_row = a.xq + (int64_t) r * k4_n;
    uint16_t *      xh_row = a.xh != nullptr ? (a.xh + (int64_t) r * a.K) : nullptr;
    int32_t         lsum   = 0;
    for (int k4 = tid; k4 < k4_n; k4 += NT) {
        const int   b  = k4 << 2;
        const float v0 = xr[b + 0] * inv_s;
        const float v1 = xr[b + 1] * inv_s;
        const float v2 = xr[b + 2] * inv_s;
        const float v3 = xr[b + 3] * inv_s;
        const int32_t q0 = q4k_fitq_clamp_i8(v0);
        const int32_t q1 = q4k_fitq_clamp_i8(v1);
        const int32_t q2 = q4k_fitq_clamp_i8(v2);
        const int32_t q3 = q4k_fitq_clamp_i8(v3);
        const uint32_t pk = (uint32_t) (uint8_t) (int8_t) q0 |
                            ((uint32_t) (uint8_t) (int8_t) q1 << 8) |
                            ((uint32_t) (uint8_t) (int8_t) q2 << 16) |
                            ((uint32_t) (uint8_t) (int8_t) q3 << 24);
        xq_row[k4] = (int32_t) pk;
        lsum += (q0 + q1 + q2 + q3);
        if (xh_row != nullptr) {
            xh_row[b + 0] = q4_f32_to_f16(v0);
            xh_row[b + 1] = q4_f32_to_f16(v1);
            xh_row[b + 2] = q4_f32_to_f16(v2);
            xh_row[b + 3] = q4_f32_to_f16(v3);
        }
    }
    int32_t * const red_i = reinterpret_cast<int32_t *>(red_f);
    q4_sync(it);
    red_i[tid] = lsum;
    q4_sync(it);
    for (int off = NT >> 1; off > 0; off >>= 1) {
        if (tid < off) {
            red_i[tid] += red_i[tid + off];
        }
        q4_sync(it);
    }
    if (tid == 0) {
        a.x_scale[r] = scale;
        a.x_sum[r]   = red_i[0];
    }
}
