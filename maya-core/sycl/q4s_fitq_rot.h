// SPDX-License-Identifier: Apache-2.0
// Project Maya - Maya-Core
//
// sycl/q4s_fitq_rot.h - Fast Intel SYCL (SG=16 and SG=32) radix input rotation + A8 quantization for FITQ 1.0:
//   - K = rot_in = 512: zero-barrier, zero-SLM sub-group-per-row kernel (16 rows/WG on SG=16, 8 rows/WG on SG=32).
//   - K = rot_in = 2048 (SG=16): 64-thread WG (4 SGs), 32 values/thread, single SLM pass (3 barriers total, quantize
//     directly from registers with zero SLM round-trip).
//   - K = rot_in = 4096 (SG=16): 128-thread WG (8 SGs), 32 values/thread, single SLM pass (3 barriers total, quantize
//     directly from registers with zero SLM round-trip).
// All variants preserve exact Sylvester FWHT butterfly order (h = 1, 2, 4, ..., K/2), zero FP64, zero fixed GPU grids.

#pragma once

#include "../gpu/q4_gpu.h"
#include "../gpu/q4k_fitq_rot_a8.h"
#include "q4s_ctx.h"

#include <cstddef>
#include <cstdint>

constexpr int q4s_fitq_rot512_nt  = 256;  // 16 rows/WG on SG=16, 8 rows/WG on SG=32
constexpr int q4s_fitq_rot2048_nt = 64;   // 4 sub-groups of 16
constexpr int q4s_fitq_rot4096_nt = 128;  // 8 sub-groups of 16

inline size_t q4s_fitq_rot2048_lds() {
    // s[2048] floats + red_f[8] + red_i[8] = 8256 B
    return q4k_fitq_align16(2048u * sizeof(float)) + 64u;
}

inline size_t q4s_fitq_rot4096_lds() {
    // s[4096] floats + red_f[16] + red_i[16] = 16512 B
    return q4k_fitq_align16(4096u * sizeof(float)) + 128u;
}

inline void q4s_fitq_fwht32(float v[32]) {
    q4k_fitq_fwht16(v);
    q4k_fitq_fwht16(v + 16);
    Q4_UNROLL for (int k = 0; k < 16; ++k) {
        const float a = v[k], b = v[k + 16];
        v[k]      = a + b;
        v[k + 16] = a - b;
    }
}

inline uint32_t q4s_fitq_pack4_i8(float v0, float v1, float v2, float v3, int32_t & sum) {
    const int32_t q0 = q4k_fitq_clamp_i8(v0);
    const int32_t q1 = q4k_fitq_clamp_i8(v1);
    const int32_t q2 = q4k_fitq_clamp_i8(v2);
    const int32_t q3 = q4k_fitq_clamp_i8(v3);
    sum += (q0 + q1 + q2 + q3);
    return (uint32_t) (uint8_t) (int8_t) q0 | ((uint32_t) (uint8_t) (int8_t) q1 << 8) |
           ((uint32_t) (uint8_t) (int8_t) q2 << 16) | ((uint32_t) (uint8_t) (int8_t) q3 << 24);
}

// Zero-barrier, zero-SLM 512-pt FWHT + A8 quantization on one 16-lane sub-group (32 elements/lane).
// When SWIGLU_BF16 is true, x_row points to compact BF16 gate[0..511] followed by up[512..1023].
template <bool SWIGLU_BF16 = false>
inline void q4s_fitq_rot_a8_sg16_512_one(const q4_item & it, const float * x_row, int32_t * xq_row, float * scale_out,
                                         int32_t * sum_out, const q4_fitq_slice_desc & d) {
    const int      ln   = (int) q4_lane(it);
    const int      base = ln << 5;
    const uint32_t sw   = (d.in_signs != nullptr) ? d.in_signs[ln] : 0u;
    float          v[32];

    if constexpr (SWIGLU_BF16) {
        const uint16_t * const gx = reinterpret_cast<const uint16_t *>(x_row);
        const uint16_t * const ux = gx + 512;
        if (d.in_perm == nullptr) {
            const sycl::uint4 * gp = reinterpret_cast<const sycl::uint4 *>(gx + base);
            const sycl::uint4 * up = reinterpret_cast<const sycl::uint4 *>(ux + base);
            Q4_UNROLL for (int g = 0; g < 4; ++g) {
                const sycl::uint4 gv = gp[g];
                const sycl::uint4 uv = up[g];
                const uint32_t    gw[4] = {gv.x(), gv.y(), gv.z(), gv.w()};
                const uint32_t    uw[4] = {uv.x(), uv.y(), uv.z(), uv.w()};
                const uint32_t    m     = (sw >> (g << 3)) & 0xFFu;
                Q4_UNROLL for (int p = 0; p < 4; ++p) {
                    float x0 = q4x_silu(q4_bf16_to_f32((uint16_t) (gw[p] & 0xFFFFu))) *
                               q4_bf16_to_f32((uint16_t) (uw[p] & 0xFFFFu));
                    float x1 = q4x_silu(q4_bf16_to_f32((uint16_t) (gw[p] >> 16))) *
                               q4_bf16_to_f32((uint16_t) (uw[p] >> 16));
                    if ((m >> (p * 2 + 0)) & 1u) x0 = -x0;
                    if ((m >> (p * 2 + 1)) & 1u) x1 = -x1;
                    v[g * 8 + p * 2 + 0] = x0;
                    v[g * 8 + p * 2 + 1] = x1;
                }
            }
        } else {
            Q4_UNROLL for (int k = 0; k < 32; ++k) {
                const int col = d.in_perm[base + k];
                float     x   = q4x_silu(q4_bf16_to_f32(gx[col])) * q4_bf16_to_f32(ux[col]);
                if ((sw >> k) & 1u) {
                    x = -x;
                }
                v[k] = x;
            }
        }
    } else if (d.in_perm == nullptr) {
        const sycl::float4 * xp = reinterpret_cast<const sycl::float4 *>(x_row + base);
        Q4_UNROLL for (int g = 0; g < 8; ++g) {
            const sycl::float4 f = xp[g];
            float              x0 = f.x(), x1 = f.y(), x2 = f.z(), x3 = f.w();
            const uint32_t     m = (sw >> (g << 2)) & 0xFu;
            if (m & 1u) x0 = -x0;
            if (m & 2u) x1 = -x1;
            if (m & 4u) x2 = -x2;
            if (m & 8u) x3 = -x3;
            v[g * 4 + 0] = x0;
            v[g * 4 + 1] = x1;
            v[g * 4 + 2] = x2;
            v[g * 4 + 3] = x3;
        }
    } else {
        Q4_UNROLL for (int k = 0; k < 32; ++k) {
            float x = x_row[d.in_perm[base + k]];
            if ((sw >> k) & 1u) {
                x = -x;
            }
            v[k] = x;
        }
    }

    // Stages h = 1, 2, 4, 8, 16 in registers
    q4s_fitq_fwht32(v);

    // Stages h = 32, 64, 128, 256 via 4 sub-group shuffles
    Q4_UNROLL for (int s = 1; s <= 8; s <<= 1) {
        const bool hi = (ln & s) != 0;
        Q4_UNROLL for (int k = 0; k < 32; ++k) {
            const float o = q4_shfl_xor(it, v[k], s);
            v[k]          = hi ? (o - v[k]) : (v[k] + o);
        }
    }

    const float inv_sqrt = q4k_fitq_inv_sqrt_pow2(512);
    float       local_mx = 0.0f;
    Q4_UNROLL for (int k = 0; k < 32; ++k) {
        v[k] *= inv_sqrt;
        const float a = q4_fabsf(v[k]);
        if (a > local_mx) {
            local_mx = a;
        }
    }
    const float amax  = q4_warp_max(it, local_mx);
    const float scale = amax > 0.0f ? (amax * (1.0f / 127.0f)) : 0.0f;
    const float inv_s = amax > 0.0f ? (127.0f / amax) : 0.0f;

    int32_t local_sum = 0;
    sycl::int4 p0, p1;
    p0.x() = (int32_t) q4s_fitq_pack4_i8(v[0] * inv_s, v[1] * inv_s, v[2] * inv_s, v[3] * inv_s, local_sum);
    p0.y() = (int32_t) q4s_fitq_pack4_i8(v[4] * inv_s, v[5] * inv_s, v[6] * inv_s, v[7] * inv_s, local_sum);
    p0.z() = (int32_t) q4s_fitq_pack4_i8(v[8] * inv_s, v[9] * inv_s, v[10] * inv_s, v[11] * inv_s, local_sum);
    p0.w() = (int32_t) q4s_fitq_pack4_i8(v[12] * inv_s, v[13] * inv_s, v[14] * inv_s, v[15] * inv_s, local_sum);
    p1.x() = (int32_t) q4s_fitq_pack4_i8(v[16] * inv_s, v[17] * inv_s, v[18] * inv_s, v[19] * inv_s, local_sum);
    p1.y() = (int32_t) q4s_fitq_pack4_i8(v[20] * inv_s, v[21] * inv_s, v[22] * inv_s, v[23] * inv_s, local_sum);
    p1.z() = (int32_t) q4s_fitq_pack4_i8(v[24] * inv_s, v[25] * inv_s, v[26] * inv_s, v[27] * inv_s, local_sum);
    p1.w() = (int32_t) q4s_fitq_pack4_i8(v[28] * inv_s, v[29] * inv_s, v[30] * inv_s, v[31] * inv_s, local_sum);
    sycl::int4 * xd = reinterpret_cast<sycl::int4 *>(xq_row + (ln << 3));
    xd[0]           = p0;
    xd[1]           = p1;

    int32_t wsum = local_sum;
    Q4_UNROLL for (int off = 8; off > 0; off >>= 1) {
        wsum += q4_shfl_xor(it, wsum, off);
    }
    if (ln == 0) {
        *scale_out = scale;
        *sum_out   = wsum;
    }
}

// Kernel body: zero-barrier sub-group-per-row 512-pt FWHT + A8 quantization.
// Grid:
//   mode 0 -> (ceil(T / ROWS_PER_WG), 1)
//   mode 1 -> (ceil(T * k_il / ROWS_PER_WG), 1)
//   mode 2 -> (bt, 64 / ROWS_PER_WG)
// When COMPACT_OUT is true in mode 2, writes xq/x_scale/x_sum compactly at row (c0 + j) instead of (lti * 64 + j).
template <int NT, bool SWIGLU_BF16 = false, bool COMPACT_OUT = false>
inline void q4s_fitq_rot_a8_sg512_body(const q4_item & it, const q4a_fitq_rot_a8 & a) {
    static_assert(NT == q4s_fitq_rot512_nt, "q4s_fitq_rot_a8_sg512_body: requires NT == 256");
    constexpr int rows_per_wg = NT / Q4_SYCL_SG;  // 16 on SG=16, 8 on SG=32
    const int     wid         = q4_warp_id(it);
    constexpr int k4          = 128;

    auto row_ptr = [&](int64_t row_i) -> const float * {
        if constexpr (SWIGLU_BF16) {
            return reinterpret_cast<const float *>(reinterpret_cast<const uint16_t *>(a.x) + row_i * a.ldx);
        } else {
            return a.x + row_i * a.ldx;
        }
    };

    auto run_one = [&](const float * x_row, int32_t * xq_row, float * scale_out, int32_t * sum_out,
                       const q4_fitq_slice_desc & d) {
        if constexpr (Q4_SYCL_SG == 16) {
            q4s_fitq_rot_a8_sg16_512_one<SWIGLU_BF16>(it, x_row, xq_row, scale_out, sum_out, d);
        } else {
            q4k_fitq_rot_a8_warp512_one<SWIGLU_BF16>(it, x_row, xq_row, scale_out, sum_out, d);
        }
    };

    if (a.mode == 0) {
        const int r = it.bx() * rows_per_wg + wid;
        if (r < 0 || r >= a.T) {
            return;
        }
        const int     row_pos = a.t0 + r;
        int32_t *     xq_row  = a.xq + (int64_t) r * k4;
        const bool    pos_ok  = (a.total_cols > 0 && row_pos >= 0 && row_pos < a.total_cols);
        const int     src_idx = pos_ok ? (a.cols != nullptr ? a.cols[row_pos] : row_pos) : -1;
        if (src_idx < 0 || src_idx >= a.total_cols) {
            const int lane = (int) q4_lane(it);
            for (int i = lane; i < k4; i += Q4_SYCL_SG) {
                xq_row[i] = 0;
            }
            if (lane == 0) {
                a.x_scale[r] = 0.0f;
                a.x_sum[r]   = 0;
            }
            return;
        }
        const float * x_row   = row_ptr(src_idx);
        run_one(x_row, xq_row, a.x_scale + r, a.x_sum + r, a.fitq[0]);
        return;
    }
    if (a.mode == 1) {
        const int slot = it.bx() * rows_per_wg + wid;
        if (slot >= a.T * a.k_il) {
            return;
        }
        const int     lt    = slot / a.k_il;
        const int     j     = slot - lt * a.k_il;
        const int     t     = a.t0 + lt;
        const int     e     = a.sel[(int64_t) t * a.lsel + j];
        const int     xr    = a.k0 > 0 ? (t * a.k0 + j) : t;
        const float * x_row = row_ptr(xr);
        run_one(x_row, a.xq + (int64_t) slot * k4, a.x_scale + slot, a.x_sum + slot, a.fitq[e]);
        return;
    }
    const int lti = it.bx();
    const int j   = it.by() * rows_per_wg + wid;
    if (lti >= a.T) {
        return;
    }
    const int ti     = a.t0 + lti;
    const int e      = a.tiles[3 * ti + 0];
    const int c0     = a.tiles[3 * ti + 1];
    const int nc     = a.tiles[3 * ti + 2];
    const int max_nc = (a.max_nc > 0) ? a.max_nc : 64;
    if (!q4k_fitq_tile_valid(e, c0, nc, a.max_experts, a.total_cols, max_nc) || j < 0 || j >= nc) {
        return;
    }
    const int src_col = a.cols != nullptr ? a.cols[c0 + j] : (c0 + j);
    if (src_col < 0 || src_col >= a.total_cols) {
        return;
    }
    const int     dst_row = COMPACT_OUT ? (c0 + j) : (lti * max_nc + j);
    const float * x_row   = row_ptr(src_col);
    run_one(x_row, a.xq + (int64_t) dst_row * k4, a.x_scale + dst_row, a.x_sum + dst_row, a.fitq[e]);
}

// Helper: resolve (x_row, xq_row, scale_out, sum_out, d) for single-row-per-WG fast kernels (modes 0, 1, 2).
inline bool q4s_fitq_rot_resolve_row(const q4_item & it, const q4a_fitq_rot_a8 & a, const float *& x_row,
                                     int32_t *& xq_row, float *& scale_out, int32_t *& sum_out,
                                     q4_fitq_slice_desc & d) {
    const int k4 = a.K >> 2;
    if (a.mode == 0) {
        const int r = it.bx();
        if (r < 0 || r >= a.T) {
            return false;
        }
        const int  row_pos = a.t0 + r;
        const bool pos_ok  = (a.total_cols > 0 && row_pos >= 0 && row_pos < a.total_cols);
        const int  src_idx = pos_ok ? (a.cols != nullptr ? a.cols[row_pos] : row_pos) : -1;
        xq_row             = a.xq + (int64_t) r * k4;
        scale_out          = a.x_scale + r;
        sum_out            = a.x_sum + r;
        if (src_idx < 0 || src_idx >= a.total_cols) {
            const int tid = it.tid();
            const int nt  = (int) it.nt();
            for (int i = tid; i < k4; i += nt) {
                xq_row[i] = 0;
            }
            if (tid == 0) {
                *scale_out = 0.0f;
                *sum_out   = 0;
            }
            return false;
        }
        x_row = a.x + (int64_t) src_idx * a.ldx;
        d     = a.fitq[0];
        return true;
    }
    if (a.mode == 1) {
        const int slot = it.bx();
        if (slot >= a.T * a.k_il) {
            return false;
        }
        const int lt = slot / a.k_il;
        const int j  = slot - lt * a.k_il;
        const int t  = a.t0 + lt;
        const int e  = a.sel[(int64_t) t * a.lsel + j];
        const int xr = a.k0 > 0 ? (t * a.k0 + j) : t;
        x_row        = a.x + (int64_t) xr * a.ldx;
        xq_row       = a.xq + (int64_t) slot * k4;
        scale_out    = a.x_scale + slot;
        sum_out      = a.x_sum + slot;
        d            = a.fitq[e];
        return true;
    }
    const int lti = it.bx();
    const int j   = it.by();
    if (lti >= a.T) {
        return false;
    }
    const int ti     = a.t0 + lti;
    const int e      = a.tiles[3 * ti + 0];
    const int c0     = a.tiles[3 * ti + 1];
    const int nc     = a.tiles[3 * ti + 2];
    const int max_nc = (a.max_nc > 0) ? a.max_nc : 64;
    if (!q4k_fitq_tile_valid(e, c0, nc, a.max_experts, a.total_cols, max_nc) || j < 0 || j >= nc) {
        return false;
    }
    const int src_col = a.cols != nullptr ? a.cols[c0 + j] : (c0 + j);
    if (src_col < 0 || src_col >= a.total_cols) {
        return false;
    }
    const int dst_row = lti * max_nc + j;
    x_row             = a.x + (int64_t) src_col * a.ldx;
    xq_row            = a.xq + (int64_t) dst_row * k4;
    scale_out         = a.x_scale + dst_row;
    sum_out           = a.x_sum + dst_row;
    d                 = a.fitq[e];
    return true;
}

// Fast 64-thread (4 SG=16) single-SLM-pass K=rot_in=2048 FWHT + A8 quantization (3 barriers total, zero SLM quant round-trip).
inline void q4s_fitq_rot_a8_sg16_2048_body(const q4_item & it, unsigned char * lds, const q4a_fitq_rot_a8 & a) {
    if constexpr (Q4_SYCL_SG == 16) {
        const float *      x_row     = nullptr;
        int32_t *          xq_row    = nullptr;
        float *            scale_out = nullptr;
        int32_t *          sum_out   = nullptr;
        q4_fitq_slice_desc d{};
        if (!q4s_fitq_rot_resolve_row(it, a, x_row, xq_row, scale_out, sum_out, d)) {
            return;
        }

        float * const   s     = q4_lds_take<float>(lds, 2048u);
        float * const   red_f = q4_lds_take<float>(lds, 8u);
        int32_t * const red_i = q4_lds_take<int32_t>(lds, 8u);

        const int      tid  = it.tid();  // 0..63
        const int      wid  = tid >> 4;  // 0..3
        const int      ln   = tid & 15;  // 0..15
        const int      base = tid << 5;  // 0..2016
        const uint32_t sw   = (d.in_signs != nullptr) ? d.in_signs[tid] : 0u;

        float v[32];
        if (d.in_perm == nullptr) {
            const sycl::float4 * xp = reinterpret_cast<const sycl::float4 *>(x_row + base);
            Q4_UNROLL for (int g = 0; g < 8; ++g) {
                const sycl::float4 f = xp[g];
                float              x0 = f.x(), x1 = f.y(), x2 = f.z(), x3 = f.w();
                const uint32_t     m = (sw >> (g << 2)) & 0xFu;
                if (m & 1u) x0 = -x0;
                if (m & 2u) x1 = -x1;
                if (m & 4u) x2 = -x2;
                if (m & 8u) x3 = -x3;
                v[g * 4 + 0] = x0;
                v[g * 4 + 1] = x1;
                v[g * 4 + 2] = x2;
                v[g * 4 + 3] = x3;
            }
        } else {
            Q4_UNROLL for (int k = 0; k < 32; ++k) {
                float x = x_row[d.in_perm[base + k]];
                if ((sw >> k) & 1u) {
                    x = -x;
                }
                v[k] = x;
            }
        }

        // Stages h = 1, 2, 4, 8, 16 in registers; h = 32, 64, 128, 256 via 4 SG=16 shuffles
        q4s_fitq_fwht32(v);
        Q4_UNROLL for (int st = 1; st <= 8; st <<= 1) {
            const bool hi = (ln & st) != 0;
            Q4_UNROLL for (int k = 0; k < 32; ++k) {
                const float o = q4_shfl_xor(it, v[k], st);
                v[k]          = hi ? (o - v[k]) : (v[k] + o);
            }
        }

        sycl::float4 * sp = reinterpret_cast<sycl::float4 *>(s + base);
        Q4_UNROLL for (int g = 0; g < 8; ++g) {
            sp[g] = sycl::float4{v[g * 4 + 0], v[g * 4 + 1], v[g * 4 + 2], v[g * 4 + 3]};
        }
        q4_sync(it);

        // Gather 4 strides of 512 for 8 contiguous elements (b = tid * 8): stages h = 512, 1024 in registers
        const int b = tid << 3;
        float     g[4][8];
        Q4_UNROLL for (int p = 0; p < 4; ++p) {
            const sycl::float4 * gp = reinterpret_cast<const sycl::float4 *>(s + b + (p << 9));
            const sycl::float4   f0 = gp[0], f1 = gp[1];
            g[p][0] = f0.x();
            g[p][1] = f0.y();
            g[p][2] = f0.z();
            g[p][3] = f0.w();
            g[p][4] = f1.x();
            g[p][5] = f1.y();
            g[p][6] = f1.z();
            g[p][7] = f1.w();
        }
        const float inv_sqrt = q4k_fitq_inv_sqrt_pow2(2048);
        float       local_mx = 0.0f;
        Q4_UNROLL for (int k = 0; k < 8; ++k) {
            const float a0 = g[0][k] + g[1][k], a1 = g[0][k] - g[1][k];
            const float a2 = g[2][k] + g[3][k], a3 = g[2][k] - g[3][k];
            g[0][k]        = (a0 + a2) * inv_sqrt;
            g[2][k]        = (a0 - a2) * inv_sqrt;
            g[1][k]        = (a1 + a3) * inv_sqrt;
            g[3][k]        = (a1 - a3) * inv_sqrt;
            Q4_UNROLL for (int p = 0; p < 4; ++p) {
                const float av = q4_fabsf(g[p][k]);
                if (av > local_mx) {
                    local_mx = av;
                }
            }
        }

        const float wmx = q4_warp_max(it, local_mx);
        if (ln == 0) {
            red_f[wid] = wmx;
        }
        q4_sync(it);
        float amax = red_f[0];
        if (red_f[1] > amax) amax = red_f[1];
        if (red_f[2] > amax) amax = red_f[2];
        if (red_f[3] > amax) amax = red_f[3];
        const float scale = amax > 0.0f ? (amax * (1.0f / 127.0f)) : 0.0f;
        const float inv_s = amax > 0.0f ? (127.0f / amax) : 0.0f;

        // Quantize directly from registers (coalesced int2 stores across all 64 threads, zero SLM round-trip)
        int32_t local_sum = 0;
        Q4_UNROLL for (int p = 0; p < 4; ++p) {
            const uint32_t pk0 =
                q4s_fitq_pack4_i8(g[p][0] * inv_s, g[p][1] * inv_s, g[p][2] * inv_s, g[p][3] * inv_s, local_sum);
            const uint32_t pk1 =
                q4s_fitq_pack4_i8(g[p][4] * inv_s, g[p][5] * inv_s, g[p][6] * inv_s, g[p][7] * inv_s, local_sum);
            *reinterpret_cast<sycl::int2 *>(xq_row + (p << 7) + (tid << 1)) = sycl::int2{(int32_t) pk0, (int32_t) pk1};
        }

        int32_t wsum = local_sum;
        Q4_UNROLL for (int off = 8; off > 0; off >>= 1) {
            wsum += q4_shfl_xor(it, wsum, off);
        }
        if (ln == 0) {
            red_i[wid] = wsum;
        }
        q4_sync(it);
        if (tid == 0) {
            *scale_out = scale;
            *sum_out   = red_i[0] + red_i[1] + red_i[2] + red_i[3];
        }
    }
}

// Fast 128-thread (8 SG=16) single-SLM-pass K=rot_in=4096 FWHT + A8 quantization (3 barriers total, zero SLM quant round-trip).
inline void q4s_fitq_rot_a8_sg16_4096_body(const q4_item & it, unsigned char * lds, const q4a_fitq_rot_a8 & a) {
    if constexpr (Q4_SYCL_SG == 16) {
        const float *      x_row     = nullptr;
        int32_t *          xq_row    = nullptr;
        float *            scale_out = nullptr;
        int32_t *          sum_out   = nullptr;
        q4_fitq_slice_desc d{};
        if (!q4s_fitq_rot_resolve_row(it, a, x_row, xq_row, scale_out, sum_out, d)) {
            return;
        }

        float * const   s     = q4_lds_take<float>(lds, 4096u);
        float * const   red_f = q4_lds_take<float>(lds, 16u);
        int32_t * const red_i = q4_lds_take<int32_t>(lds, 16u);

        const int      tid  = it.tid();  // 0..127
        const int      wid  = tid >> 4;  // 0..7
        const int      ln   = tid & 15;  // 0..15
        const int      base = tid << 5;  // 0..4064
        const uint32_t sw   = (d.in_signs != nullptr) ? d.in_signs[tid] : 0u;

        float v[32];
        if (d.in_perm == nullptr) {
            const sycl::float4 * xp = reinterpret_cast<const sycl::float4 *>(x_row + base);
            Q4_UNROLL for (int g = 0; g < 8; ++g) {
                const sycl::float4 f = xp[g];
                float              x0 = f.x(), x1 = f.y(), x2 = f.z(), x3 = f.w();
                const uint32_t     m = (sw >> (g << 2)) & 0xFu;
                if (m & 1u) x0 = -x0;
                if (m & 2u) x1 = -x1;
                if (m & 4u) x2 = -x2;
                if (m & 8u) x3 = -x3;
                v[g * 4 + 0] = x0;
                v[g * 4 + 1] = x1;
                v[g * 4 + 2] = x2;
                v[g * 4 + 3] = x3;
            }
        } else {
            Q4_UNROLL for (int k = 0; k < 32; ++k) {
                float x = x_row[d.in_perm[base + k]];
                if ((sw >> k) & 1u) {
                    x = -x;
                }
                v[k] = x;
            }
        }

        q4s_fitq_fwht32(v);
        Q4_UNROLL for (int st = 1; st <= 8; st <<= 1) {
            const bool hi = (ln & st) != 0;
            Q4_UNROLL for (int k = 0; k < 32; ++k) {
                const float o = q4_shfl_xor(it, v[k], st);
                v[k]          = hi ? (o - v[k]) : (v[k] + o);
            }
        }

        sycl::float4 * sp = reinterpret_cast<sycl::float4 *>(s + base);
        Q4_UNROLL for (int g = 0; g < 8; ++g) {
            sp[g] = sycl::float4{v[g * 4 + 0], v[g * 4 + 1], v[g * 4 + 2], v[g * 4 + 3]};
        }
        q4_sync(it);

        // Gather 8 strides of 512 for 4 contiguous elements (b = tid * 4): stages h = 512, 1024, 2048 in registers
        const int b = tid << 2;
        float     g[4][8];
        Q4_UNROLL for (int p = 0; p < 8; ++p) {
            const sycl::float4 f = *reinterpret_cast<const sycl::float4 *>(s + b + (p << 9));
            g[0][p]              = f.x();
            g[1][p]              = f.y();
            g[2][p]              = f.z();
            g[3][p]              = f.w();
        }
        const float inv_sqrt = q4k_fitq_inv_sqrt_pow2(4096);
        float       local_mx = 0.0f;
        Q4_UNROLL for (int k = 0; k < 4; ++k) {
            q4k_fitq_fwht8(g[k]);
            Q4_UNROLL for (int p = 0; p < 8; ++p) {
                g[k][p] *= inv_sqrt;
                const float av = q4_fabsf(g[k][p]);
                if (av > local_mx) {
                    local_mx = av;
                }
            }
        }

        const float wmx = q4_warp_max(it, local_mx);
        if (ln == 0) {
            red_f[wid] = wmx;
        }
        q4_sync(it);
        float amax = 0.0f;
        Q4_UNROLL for (int w = 0; w < 8; ++w) {
            if (red_f[w] > amax) {
                amax = red_f[w];
            }
        }
        const float scale = amax > 0.0f ? (amax * (1.0f / 127.0f)) : 0.0f;
        const float inv_s = amax > 0.0f ? (127.0f / amax) : 0.0f;

        int32_t local_sum = 0;
        Q4_UNROLL for (int p = 0; p < 8; ++p) {
            const uint32_t pk =
                q4s_fitq_pack4_i8(g[0][p] * inv_s, g[1][p] * inv_s, g[2][p] * inv_s, g[3][p] * inv_s, local_sum);
            xq_row[(p << 7) + tid] = (int32_t) pk;
        }

        int32_t wsum = local_sum;
        Q4_UNROLL for (int off = 8; off > 0; off >>= 1) {
            wsum += q4_shfl_xor(it, wsum, off);
        }
        if (ln == 0) {
            red_i[wid] = wsum;
        }
        q4_sync(it);
        if (tid == 0) {
            int32_t total = 0;
            Q4_UNROLL for (int w = 0; w < 8; ++w) {
                total += red_i[w];
            }
            *scale_out = scale;
            *sum_out   = total;
        }
    }
}
