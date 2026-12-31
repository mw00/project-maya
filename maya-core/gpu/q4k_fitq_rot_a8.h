// SPDX-License-Identifier: Apache-2.0
// Project Maya - Maya-Core
//
// gpu/q4k_fitq_rot_a8.h - Portable FITQ 1.0 input rotation + symmetric per-row A8 quantization
// (xq packed 4x int8 per int32, x_scale = amax/127, exact int32 x_sum, plus optional scaled FP16 xh).
// Fast radix register+shuffle FWHT paths for K = rot_in in {512, 2048, 4096} (0 barriers / 0 SMEM for 512
// warp-per-row on Q4_WARP == 32; 3 barriers total for 2048/4096) with bit-identical Sylvester butterfly order.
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
    int32_t                    mode        = 0;      // 0 = 2-D/shared, 1 = per-slot MoE, 2 = grouped tiles
    int32_t                    swiglu_bf16 = 0;      // !=0: x is compact BF16 [rows][ldx] with gate[0..K-1], up[K..2K-1]
    int32_t                    max_experts = 0;      // mode 2: expert table length bound
    int32_t                    total_cols  = 0;      // mode 0/2: logical/gathered row bound (a.mm.T)
    int32_t                    max_nc      = 64;     // mode 2: per-tile column workspace bound
};

constexpr int q4k_fitq_a8_max_fused_k = 4096;

Q4_HD size_t q4k_fitq_rot_a8_lds(int32_t K, int32_t nt) {
    // Extra 64 floats for separate red_i[nw] so amax and x_sum reductions do not alias across barriers.
    return q4k_fitq_align16((size_t) K * sizeof(float)) +
           q4k_fitq_align16((size_t) (nt + 64) * sizeof(float));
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

Q4_DEV void q4k_fitq_fwht8(float v[8]) {
    // Stage 1: stride 1
    Q4_UNROLL for (int k = 0; k < 8; k += 2) {
        const float a = v[k], b = v[k + 1];
        v[k]     = a + b;
        v[k + 1] = a - b;
    }
    // Stage 2: stride 2
    Q4_UNROLL for (int k = 0; k < 8; k += 4) {
        const float a0 = v[k + 0], b0 = v[k + 2];
        const float a1 = v[k + 1], b1 = v[k + 3];
        v[k + 0] = a0 + b0;
        v[k + 2] = a0 - b0;
        v[k + 1] = a1 + b1;
        v[k + 3] = a1 - b1;
    }
    // Stage 3: stride 4
    Q4_UNROLL for (int k = 0; k < 4; ++k) {
        const float a = v[k], b = v[k + 4];
        v[k]     = a + b;
        v[k + 4] = a - b;
    }
}

Q4_DEV void q4k_fitq_fwht16(float v[16]) {
    q4k_fitq_fwht8(v);
    q4k_fitq_fwht8(v + 8);
    Q4_UNROLL for (int k = 0; k < 8; ++k) {
        const float a = v[k], b = v[k + 8];
        v[k]     = a + b;
        v[k + 8] = a - b;
    }
}

Q4_DEV void q4k_fitq_ld4_x(const float * p, bool a16, float & v0, float & v1, float & v2, float & v3) {
#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU)
    if (a16) {
        const float4 fv = *reinterpret_cast<const float4 *>(p);
        v0              = fv.x;
        v1              = fv.y;
        v2              = fv.z;
        v3              = fv.w;
        return;
    }
#else
    (void) a16;
#endif
    v0 = p[0];
    v1 = p[1];
    v2 = p[2];
    v3 = p[3];
}

// Vectorized 4-element BF16 gate+up load with fused SwiGLU: silu(bf16(g)) * bf16(u).
// Fast hardware sigmoid on CUDA (swiglu_bf16 only runs on prompt_fast paths, never --repeatable).
Q4_DEV float q4k_fitq_fast_silu(float x) {
#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    float ex, r;
    const float t = x * (-1.4426950408889634f);
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(ex) : "f"(t));
    const float d = 1.0f + ex;
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(d));
    return x * r;
#else
    return q4x_silu(x);
#endif
}

Q4_DEV void q4k_fitq_ld4_swiglu_bf16(const uint16_t * gp, const uint16_t * up, bool a8, float & v0, float & v1,
                                     float & v2, float & v3) {
    uint16_t g0, g1, g2, g3, u0, u1, u2, u3;
#if (defined(Q4_GPU_CUDA) || defined(Q4_GPU_HIP)) && !defined(Q4_GPU_EMU)
    if (a8) {
        const uint2 gv = *reinterpret_cast<const uint2 *>(gp);
        const uint2 uv = *reinterpret_cast<const uint2 *>(up);
        g0             = (uint16_t) (gv.x & 0xFFFFu);
        g1             = (uint16_t) (gv.x >> 16);
        g2             = (uint16_t) (gv.y & 0xFFFFu);
        g3             = (uint16_t) (gv.y >> 16);
        u0             = (uint16_t) (uv.x & 0xFFFFu);
        u1             = (uint16_t) (uv.x >> 16);
        u2             = (uint16_t) (uv.y & 0xFFFFu);
        u3             = (uint16_t) (uv.y >> 16);
    } else
#else
    (void) a8;
#endif
    {
        g0 = gp[0]; g1 = gp[1]; g2 = gp[2]; g3 = gp[3];
        u0 = up[0]; u1 = up[1]; u2 = up[2]; u3 = up[3];
    }
    v0 = q4k_fitq_fast_silu(q4_bf16_to_f32(g0)) * q4_bf16_to_f32(u0);
    v1 = q4k_fitq_fast_silu(q4_bf16_to_f32(g1)) * q4_bf16_to_f32(u1);
    v2 = q4k_fitq_fast_silu(q4_bf16_to_f32(g2)) * q4_bf16_to_f32(u2);
    v3 = q4k_fitq_fast_silu(q4_bf16_to_f32(g3)) * q4_bf16_to_f32(u3);
}

// Zero-barrier, zero-SMEM warp-per-row 512-pt FWHT + A8 quantization (requires Q4_WARP == 32, K == rot_in == 512).
// When SWIGLU_BF16 is true, x_row points to compact BF16 gate[0..511] followed by up[512..1023].
template <bool SWIGLU_BF16 = false>
Q4_DEV void q4k_fitq_rot_a8_warp512_one(const q4_item & it, const float * x_row, int32_t * xq_row, float * scale_out,
                                        int32_t * sum_out, const q4_fitq_slice_desc & d
#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
                                        , bool swiglu_f32 = false
#endif
) {
    const int lane = (int) q4_lane(it);
    const int base = lane << 4;
    float     v[16];
    const uint32_t sw  = (d.in_signs != nullptr) ? d.in_signs[lane >> 1] : 0u;
    const int      sb  = (lane & 1) << 4;

    if constexpr (SWIGLU_BF16) {
#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
        if (swiglu_f32) {
            const float * const gx = x_row;
            const float * const ux = x_row + 512;
            if (d.in_perm == nullptr) {
                const bool a16 = (((uintptr_t) gx) & 15u) == 0u;
                Q4_UNROLL for (int g = 0; g < 4; ++g) {
                    float g0, g1, g2, g3, u0, u1, u2, u3;
                    q4k_fitq_ld4_x(gx + base + g * 4, a16, g0, g1, g2, g3);
                    q4k_fitq_ld4_x(ux + base + g * 4, a16, u0, u1, u2, u3);
                    const float x0 = q4x_silu(g0) * u0;
                    const float x1 = q4x_silu(g1) * u1;
                    const float x2 = q4x_silu(g2) * u2;
                    const float x3 = q4x_silu(g3) * u3;
                    v[g * 4 + 0] = ((sw >> (sb + g * 4 + 0)) & 1u) ? -x0 : x0;
                    v[g * 4 + 1] = ((sw >> (sb + g * 4 + 1)) & 1u) ? -x1 : x1;
                    v[g * 4 + 2] = ((sw >> (sb + g * 4 + 2)) & 1u) ? -x2 : x2;
                    v[g * 4 + 3] = ((sw >> (sb + g * 4 + 3)) & 1u) ? -x3 : x3;
                }
            } else {
                Q4_UNROLL for (int k = 0; k < 16; ++k) {
                    const int col = d.in_perm[base + k];
                    float     x   = q4x_silu(gx[col]) * ux[col];
                    if ((sw >> (sb + k)) & 1u) {
                        x = -x;
                    }
                    v[k] = x;
                }
            }
        } else
#endif
        {
        const uint16_t * const gx = reinterpret_cast<const uint16_t *>(x_row);
        const uint16_t * const ux = gx + 512;
        if (d.in_perm == nullptr) {
            const bool a8 = (((uintptr_t) gx) & 7u) == 0u;
            Q4_UNROLL for (int g = 0; g < 4; ++g) {
                float x0, x1, x2, x3;
                q4k_fitq_ld4_swiglu_bf16(gx + base + g * 4, ux + base + g * 4, a8, x0, x1, x2, x3);
                v[g * 4 + 0] = ((sw >> (sb + g * 4 + 0)) & 1u) ? -x0 : x0;
                v[g * 4 + 1] = ((sw >> (sb + g * 4 + 1)) & 1u) ? -x1 : x1;
                v[g * 4 + 2] = ((sw >> (sb + g * 4 + 2)) & 1u) ? -x2 : x2;
                v[g * 4 + 3] = ((sw >> (sb + g * 4 + 3)) & 1u) ? -x3 : x3;
            }
        } else {
            Q4_UNROLL for (int k = 0; k < 16; ++k) {
                const int col = d.in_perm[base + k];
                float     x   = q4x_silu(q4_bf16_to_f32(gx[col])) * q4_bf16_to_f32(ux[col]);
                if ((sw >> (sb + k)) & 1u) {
                    x = -x;
                }
                v[k] = x;
            }
        }
        }
    } else if (d.in_perm == nullptr) {
        const bool a16 = (((uintptr_t) x_row) & 15u) == 0u;
        Q4_UNROLL for (int g = 0; g < 4; ++g) {
            float x0, x1, x2, x3;
            q4k_fitq_ld4_x(x_row + base + g * 4, a16, x0, x1, x2, x3);
            v[g * 4 + 0] = ((sw >> (sb + g * 4 + 0)) & 1u) ? -x0 : x0;
            v[g * 4 + 1] = ((sw >> (sb + g * 4 + 1)) & 1u) ? -x1 : x1;
            v[g * 4 + 2] = ((sw >> (sb + g * 4 + 2)) & 1u) ? -x2 : x2;
            v[g * 4 + 3] = ((sw >> (sb + g * 4 + 3)) & 1u) ? -x3 : x3;
        }
    } else {
        Q4_UNROLL for (int k = 0; k < 16; ++k) {
            float x = x_row[d.in_perm[base + k]];
            if ((sw >> (sb + k)) & 1u) {
                x = -x;
            }
            v[k] = x;
        }
    }

    // Stages h = 1, 2, 4, 8 in registers
    q4k_fitq_fwht16(v);

    // Stages h = 16, 32, 64, 128, 256 via warp shuffles (s = 1, 2, 4, 8, 16)
    Q4_UNROLL for (int s = 1; s <= 16; s <<= 1) {
        const bool hi = (lane & s) != 0;
        Q4_UNROLL for (int k = 0; k < 16; ++k) {
            const float o = q4_shfl_xor(it, v[k], s);
            v[k]          = hi ? (o - v[k]) : (v[k] + o);
        }
    }

    const float inv_sqrt = q4k_fitq_inv_sqrt_pow2(512);
    float       local_mx = 0.0f;
    Q4_UNROLL for (int k = 0; k < 16; ++k) {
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
    int32_t pk[4];
    Q4_UNROLL for (int g = 0; g < 4; ++g) {
        const int32_t q0 = q4k_fitq_clamp_i8(v[g * 4 + 0] * inv_s);
        const int32_t q1 = q4k_fitq_clamp_i8(v[g * 4 + 1] * inv_s);
        const int32_t q2 = q4k_fitq_clamp_i8(v[g * 4 + 2] * inv_s);
        const int32_t q3 = q4k_fitq_clamp_i8(v[g * 4 + 3] * inv_s);
        pk[g]            = (int32_t) ((uint32_t) (uint8_t) (int8_t) q0 |
                                      ((uint32_t) (uint8_t) (int8_t) q1 << 8) |
                                      ((uint32_t) (uint8_t) (int8_t) q2 << 16) |
                                      ((uint32_t) (uint8_t) (int8_t) q3 << 24));
        local_sum += (q0 + q1 + q2 + q3);
    }
#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU)
    if ((((uintptr_t) xq_row) & 15u) == 0u) {
        reinterpret_cast<int4 *>(xq_row)[lane] = make_int4(pk[0], pk[1], pk[2], pk[3]);
    } else
#endif
    {
        Q4_UNROLL for (int g = 0; g < 4; ++g) {
            xq_row[lane * 4 + g] = pk[g];
        }
    }

    int32_t wsum = local_sum;
    Q4_UNROLL for (int off = 16; off > 0; off >>= 1) {
        wsum += q4_shfl_xor(it, wsum, off);
    }
    if (lane == 0) {
        *scale_out = scale;
        *sum_out   = wsum;
    }
}

// Kernel body: 1-warp-per-CTA 512-pt FWHT + A8 quantization for mode 0 / mode 1 (spreads small row counts across SMs).
template <int NT, bool SWIGLU_BF16 = false>
Q4_DEV void q4k_fitq_rot_a8_w512_1w(const q4_item & it, unsigned char * /*lds*/, const q4a_fitq_rot_a8 & a) {
    static_assert(NT == 32, "q4k_fitq_rot_a8_w512_1w: requires NT == 32");
    if constexpr (Q4_WARP == 32) {
        const int k4 = 128;  // 512 / 4
        if (a.mode == 0) {
            const int r = it.bx();
            if (r < 0 || r >= a.T) {
                return;
            }
            const int  row_pos = a.t0 + r;
            const bool pos_ok  = (a.total_cols > 0 && row_pos >= 0 && row_pos < a.total_cols);
            const int  src_idx = pos_ok ? (a.cols != nullptr ? a.cols[row_pos] : row_pos) : -1;
            int32_t *  xq_row  = a.xq + (int64_t) r * k4;
            if (src_idx < 0 || src_idx >= a.total_cols) {
                const int lane = (int) q4_lane(it);
                for (int i = lane; i < k4; i += 32) {
                    xq_row[i] = 0;
                }
                if (lane == 0) {
                    a.x_scale[r] = 0.0f;
                    a.x_sum[r]   = 0;
                }
                return;
            }
            const float * x_row = a.x + (int64_t) src_idx * a.ldx;
            q4k_fitq_rot_a8_warp512_one<SWIGLU_BF16>(it, x_row, xq_row, a.x_scale + r, a.x_sum + r,
                                                     a.fitq[0]
#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
                                                     , a.swiglu_bf16 == 2
#endif
            );
            return;
        }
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
        q4k_fitq_rot_a8_warp512_one<SWIGLU_BF16>(it, x_row, a.xq + (int64_t) slot * k4, a.x_scale + slot,
                                                 a.x_sum + slot, a.fitq[e]
#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
                                                 , a.swiglu_bf16 == 2
#endif
        );
    }
}

#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU)
// Kernel body: 128-thread (4-warp, 4 floats/thread) fused FP32 SwiGLU + 512-pt FWHT + A8 quantization for MoE down.
// 4x fewer silu() calls and 4x fewer warp shuffles per thread than 1-warp w512_1w; 0-ULP bit-exact evaluation order.
template <int NT>
Q4_DEV void q4k_fitq_rot_a8_fast512_swiglu_f32(const q4_item & it, unsigned char * lds, const q4a_fitq_rot_a8 & a) {
    static_assert(NT == 128, "q4k_fitq_rot_a8_fast512_swiglu_f32: requires NT == 128");
    if constexpr (Q4_WARP == 32) {
        const int slot = it.bx();
        if (slot >= a.T * a.k_il) {
            return;
        }
        const int                  lt    = slot / a.k_il;
        const int                  j     = slot - lt * a.k_il;
        const int                  t     = a.t0 + lt;
        const int                  e     = a.sel[(int64_t) t * a.lsel + j];
        const int                  xr    = a.k0 > 0 ? (t * a.k0 + j) : t;
        const float * const        gx    = a.x + (int64_t) xr * a.ldx;
        const float * const        ux    = gx + 512;
        const q4_fitq_slice_desc & d     = a.fitq[e];
        const int                  tid   = it.tid();
        const int                  wid   = tid >> 5;  // 0..3
        const int                  lane  = tid & 31;  // 0..31
        const int                  base  = tid << 2;  // 0..508 (4 consecutive floats)

        float          v[4];
        const uint32_t sw = (d.in_signs != nullptr) ? d.in_signs[tid >> 3] : 0u;
        const int      sb = (tid & 7) << 2;
        if (d.in_perm == nullptr) {
            const bool a16 = (((uintptr_t) gx) & 15u) == 0u;
            float      g0, g1, g2, g3, u0, u1, u2, u3;
            q4k_fitq_ld4_x(gx + base, a16, g0, g1, g2, g3);
            q4k_fitq_ld4_x(ux + base, a16, u0, u1, u2, u3);
            const float x0 = q4x_silu(g0) * u0;
            const float x1 = q4x_silu(g1) * u1;
            const float x2 = q4x_silu(g2) * u2;
            const float x3 = q4x_silu(g3) * u3;
            v[0]           = ((sw >> (sb + 0)) & 1u) ? -x0 : x0;
            v[1]           = ((sw >> (sb + 1)) & 1u) ? -x1 : x1;
            v[2]           = ((sw >> (sb + 2)) & 1u) ? -x2 : x2;
            v[3]           = ((sw >> (sb + 3)) & 1u) ? -x3 : x3;
        } else {
            Q4_UNROLL for (int k = 0; k < 4; ++k) {
                const int col = d.in_perm[base + k];
                float     x   = q4x_silu(gx[col]) * ux[col];
                if ((sw >> (sb + k)) & 1u) {
                    x = -x;
                }
                v[k] = x;
            }
        }

        // Stages h = 1, 2 in registers (4-pt FWHT)
        {
            const float a0 = v[0] + v[1], a1 = v[0] - v[1];
            const float a2 = v[2] + v[3], a3 = v[2] - v[3];
            v[0] = a0 + a2;
            v[1] = a1 + a3;
            v[2] = a0 - a2;
            v[3] = a1 - a3;
        }
        // Stages h = 4, 8, 16, 32, 64 via warp shuffles (5 stages x 4 floats = 20 shuffles)
        Q4_UNROLL for (int s = 1; s <= 16; s <<= 1) {
            const bool hi = (lane & s) != 0;
            Q4_UNROLL for (int k = 0; k < 4; ++k) {
                const float o = q4_shfl_xor(it, v[k], s);
                v[k]          = hi ? (o - v[k]) : (v[k] + o);
            }
        }

        float * const sm = reinterpret_cast<float *>(lds);  // 512 floats + 4 floats red_mx + 4 int32 red_sum
        *reinterpret_cast<float4 *>(sm + base) = make_float4(v[0], v[1], v[2], v[3]);
        q4_sync(it);

        // Stages h = 128, 256 across the 4 warps (exact same evaluation order as warp512_one)
        const int    col = lane << 2;
        const float4 f0  = *reinterpret_cast<const float4 *>(sm + 0 * 128 + col);
        const float4 f1  = *reinterpret_cast<const float4 *>(sm + 1 * 128 + col);
        const float4 f2  = *reinterpret_cast<const float4 *>(sm + 2 * 128 + col);
        const float4 f3  = *reinterpret_cast<const float4 *>(sm + 3 * 128 + col);
        auto comb4 = [&](float a0, float a1, float a2, float a3) -> float {
            const float b0 = (wid & 1) ? (a0 - a1) : (a0 + a1);
            const float b1 = (wid & 1) ? (a2 - a3) : (a2 + a3);
            return (wid & 2) ? (b0 - b1) : (b0 + b1);
        };
        const float inv_sqrt = q4k_fitq_inv_sqrt_pow2(512);
        v[0]                 = comb4(f0.x, f1.x, f2.x, f3.x) * inv_sqrt;
        v[1]                 = comb4(f0.y, f1.y, f2.y, f3.y) * inv_sqrt;
        v[2]                 = comb4(f0.z, f1.z, f2.z, f3.z) * inv_sqrt;
        v[3]                 = comb4(f0.w, f1.w, f2.w, f3.w) * inv_sqrt;

        float lmx = q4_max(q4_max(q4_fabsf(v[0]), q4_fabsf(v[1])), q4_max(q4_fabsf(v[2]), q4_fabsf(v[3])));
        lmx       = q4_warp_max(it, lmx);
        float * const red_mx = sm + 512;
        if (lane == 0) {
            red_mx[wid] = lmx;
        }
        q4_sync(it);
        const float amax  = q4_max(q4_max(red_mx[0], red_mx[1]), q4_max(red_mx[2], red_mx[3]));
        const float scale = amax > 0.0f ? (amax * (1.0f / 127.0f)) : 0.0f;
        const float inv_s = amax > 0.0f ? (127.0f / amax) : 0.0f;

        const int32_t q0 = q4k_fitq_clamp_i8(v[0] * inv_s);
        const int32_t q1 = q4k_fitq_clamp_i8(v[1] * inv_s);
        const int32_t q2 = q4k_fitq_clamp_i8(v[2] * inv_s);
        const int32_t q3 = q4k_fitq_clamp_i8(v[3] * inv_s);
        const int32_t pk = (int32_t) ((uint32_t) (uint8_t) (int8_t) q0 |
                                      ((uint32_t) (uint8_t) (int8_t) q1 << 8) |
                                      ((uint32_t) (uint8_t) (int8_t) q2 << 16) |
                                      ((uint32_t) (uint8_t) (int8_t) q3 << 24));
        a.xq[(int64_t) slot * 128 + tid] = pk;

        int32_t wsum = q0 + q1 + q2 + q3;
        Q4_UNROLL for (int off = 16; off > 0; off >>= 1) {
            wsum += q4_shfl_xor(it, wsum, off);
        }
        int32_t * const red_sum = reinterpret_cast<int32_t *>(sm + 516);
        if (lane == 0) {
            red_sum[wid] = wsum;
        }
        q4_sync(it);
        if (tid == 0) {
            a.x_scale[slot] = scale;
            a.x_sum[slot]   = red_sum[0] + red_sum[1] + red_sum[2] + red_sum[3];
        }
    }
}
#endif

// Kernel body: zero-barrier warp-per-row 512-pt FWHT + A8 quantization (8 rows per 256-thread CTA).
// Grid: mode 0 -> (ceil(T/8), 1), mode 1 -> (ceil(T*k_il/8), 1), mode 2 -> (bt, 8).
template <int NT, bool SWIGLU_BF16 = false>
Q4_DEV void q4k_fitq_rot_a8_w512(const q4_item & it, unsigned char * /*lds*/, const q4a_fitq_rot_a8 & a) {
    static_assert(NT == 256, "q4k_fitq_rot_a8_w512: requires NT == 256");
    if constexpr (Q4_WARP == 32) {
        const int wid = q4_warp_id(it);  // 0..7
        const int k4  = 128;             // 512 / 4
        auto row_ptr = [&](int64_t row_i) -> const float * {
            if constexpr (SWIGLU_BF16) {
#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
                if (a.swiglu_bf16 == 2) {
                    return a.x + row_i * a.ldx;
                }
#endif
                return reinterpret_cast<const float *>(reinterpret_cast<const uint16_t *>(a.x) + row_i * a.ldx);
            } else {
                return a.x + row_i * a.ldx;
            }
        };
        if (a.mode == 0) {
            const int r = it.bx() * 8 + wid;
            if (r < 0 || r >= a.T) {
                return;
            }
            const int  row_pos = a.t0 + r;
            const bool pos_ok  = (a.total_cols > 0 && row_pos >= 0 && row_pos < a.total_cols);
            const int  src_idx = pos_ok ? (a.cols != nullptr ? a.cols[row_pos] : row_pos) : -1;
            int32_t *  xq_row  = a.xq + (int64_t) r * k4;
            if (src_idx < 0 || src_idx >= a.total_cols) {
                const int lane = (int) q4_lane(it);
                for (int i = lane; i < k4; i += 32) {
                    xq_row[i] = 0;
                }
                if (lane == 0) {
                    a.x_scale[r] = 0.0f;
                    a.x_sum[r]   = 0;
                }
                return;
            }
            const float * x_row = row_ptr(src_idx);
            q4k_fitq_rot_a8_warp512_one<SWIGLU_BF16>(it, x_row, xq_row, a.x_scale + r, a.x_sum + r,
                                                     a.fitq[0]
#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
                                                     , a.swiglu_bf16 == 2
#endif
            );
            return;
        }
        if (a.mode == 1) {
            const int slot = it.bx() * 8 + wid;
            if (slot >= a.T * a.k_il) {
                return;
            }
            const int     lt    = slot / a.k_il;
            const int     j     = slot - lt * a.k_il;
            const int     t     = a.t0 + lt;
            const int     e     = a.sel[(int64_t) t * a.lsel + j];
            const int     xr    = a.k0 > 0 ? (t * a.k0 + j) : t;
            const float * x_row = row_ptr(xr);
            q4k_fitq_rot_a8_warp512_one<SWIGLU_BF16>(it, x_row, a.xq + (int64_t) slot * k4, a.x_scale + slot,
                                                     a.x_sum + slot, a.fitq[e]
#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
                                                     , a.swiglu_bf16 == 2
#endif
            );
            return;
        }
        // Mode 2: grid = (bt, 8), warp wid handles slot j = it.by() * 8 + wid
        const int lti = it.bx();
        const int j   = it.by() * 8 + wid;
        if (lti >= a.T) {
            return;
        }
        const int ti     = a.t0 + lti;
        const int e      = a.tiles[3 * ti + 0];
        const int c0     = a.tiles[3 * ti + 1];
        const int nc     = a.tiles[3 * ti + 2];
#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
        const int max_nc = (a.max_nc > 0) ? a.max_nc : (a.k0 == 128 ? 128 : 64);
#else
        const int max_nc = (a.max_nc > 0) ? a.max_nc : 64;
#endif
        if (!q4k_fitq_tile_valid(e, c0, nc, a.max_experts, a.total_cols, max_nc) || j < 0 || j >= nc) {
            return;
        }
        const int src_col = a.cols != nullptr ? a.cols[c0 + j] : (c0 + j);
        if (src_col < 0 || src_col >= a.total_cols) {
            return;
        }
        const int     dst_row = lti * max_nc + j;
        const float * x_row   = row_ptr(src_col);
        q4k_fitq_rot_a8_warp512_one<SWIGLU_BF16>(it, x_row, a.xq + (int64_t) dst_row * k4, a.x_scale + dst_row,
                                                 a.x_sum + dst_row, a.fitq[e]
#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
                                                 , a.swiglu_bf16 == 2
#endif
        );
    }
}

// Fused input rotation + A8 quantization for one row of K <= 4096 elements inside a single work-group of NT threads.
// Uses radix register+shuffle fast paths for K == rot_in in {2048, 4096} (3 barriers total) and portable fallback.
template <int NT>
Q4_DEV void q4k_fitq_rot_a8_one(const q4_item & it, float * s, float * red_f, const float * x_row,
                                int32_t * xq_row, float * scale_out, int32_t * sum_out, uint16_t * xh_row,
                                const q4_fitq_slice_desc & d, int32_t K, bool swiglu_bf16 = false) {
    const int tid    = it.tid();
    const int rot_in = d.rot_in > 1 ? d.rot_in : 1;
    const int lane   = (int) q4_lane(it);
    const int wid    = q4_warp_id(it);
    const int nw     = NT / Q4_WARP;
    int32_t * red_i  = reinterpret_cast<int32_t *>(red_f + NT);

    float local_mx = 0.0f;

    if (!swiglu_bf16 && NT == 256 && K == 1024 && rot_in == 1024) {
        // Fast 3-barrier radix path for K = rot_in = 1024 (4 values/thread)
        float          v[4];
        const int      base = tid << 2;
        const uint32_t sw   = (d.in_signs != nullptr) ? d.in_signs[base >> 5] : 0u;
        const int      sb   = base & 31;
        if (d.in_perm == nullptr) {
            Q4_UNROLL for (int k = 0; k < 4; ++k) {
                float x = x_row[base + k];
                if ((sw >> (sb + k)) & 1u) {
                    x = -x;
                }
                v[k] = x;
            }
        } else {
            Q4_UNROLL for (int k = 0; k < 4; ++k) {
                float x = x_row[d.in_perm[base + k]];
                if ((sw >> (sb + k)) & 1u) {
                    x = -x;
                }
                v[k] = x;
            }
        }
        // Stages h = 1, 2 in registers
        {
            const float a0 = v[0] + v[1], a1 = v[0] - v[1];
            const float a2 = v[2] + v[3], a3 = v[2] - v[3];
            v[0] = a0 + a2;
            v[2] = a0 - a2;
            v[1] = a1 + a3;
            v[3] = a1 - a3;
        }
        // Stages h = 4, 8, 16, 32 (s = 1, 2, 4, 8) + h = 64 (s = 16 when Q4_WARP >= 32)
        constexpr int max_s = (Q4_WARP >= 32) ? 16 : 8;
        Q4_UNROLL for (int st = 1; st <= max_s; st <<= 1) {
            const bool hi = (tid & st) != 0;
            Q4_UNROLL for (int k = 0; k < 4; ++k) {
                const float o = q4_shfl_xor(it, v[k], st);
                v[k]          = hi ? (o - v[k]) : (v[k] + o);
            }
        }
        Q4_UNROLL for (int k = 0; k < 4; ++k) {
            s[base + k] = v[k];
        }
        q4_sync(it);
        if constexpr (Q4_WARP < 32) {
            // Stage h = 64 in LDS for 16-wide sub-groups
            for (int p = tid; p < 512; p += 256) {
                const int   lo = p & 63;
                const int   i0 = ((p - lo) << 1) + lo;
                const float u  = s[i0];
                const float w  = s[i0 + 64];
                s[i0]          = u + w;
                s[i0 + 64]     = u - w;
            }
            q4_sync(it);
        }
        // Stage h = 128 in LDS, then final stages h = 256, 512 in registers
        for (int p = tid; p < 512; p += 256) {
            const int   lo = p & 127;
            const int   i0 = ((p - lo) << 1) + lo;
            const float u  = s[i0];
            const float w  = s[i0 + 128];
            s[i0]          = u + w;
            s[i0 + 128]    = u - w;
        }
        q4_sync(it);
        Q4_UNROLL for (int k = 0; k < 4; ++k) {
            v[k] = s[tid + (k << 8)];
        }
        {
            const float a0 = v[0] + v[1], a1 = v[0] - v[1];
            const float a2 = v[2] + v[3], a3 = v[2] - v[3];
            v[0] = a0 + a2;
            v[2] = a0 - a2;
            v[1] = a1 + a3;
            v[3] = a1 - a3;
        }
        const float inv_sqrt = q4k_fitq_inv_sqrt_pow2(1024);
        Q4_UNROLL for (int k = 0; k < 4; ++k) {
            const float val   = v[k] * inv_sqrt;
            s[tid + (k << 8)] = val;
            const float a     = q4_fabsf(val);
            if (a > local_mx) {
                local_mx = a;
            }
        }
    } else if (!swiglu_bf16 && NT == 256 && K == 2048 && rot_in == 2048) {
        // Fast 3-barrier radix path for K = rot_in = 2048 (8 values/thread)
        float          v[8];
        const int      base = tid << 3;
        const uint32_t sw   = (d.in_signs != nullptr) ? d.in_signs[base >> 5] : 0u;
        const int      sb   = base & 31;
        if (d.in_perm == nullptr) {
            Q4_UNROLL for (int k = 0; k < 8; ++k) {
                float x = x_row[base + k];
                if ((sw >> (sb + k)) & 1u) {
                    x = -x;
                }
                v[k] = x;
            }
        } else {
            Q4_UNROLL for (int k = 0; k < 8; ++k) {
                float x = x_row[d.in_perm[base + k]];
                if ((sw >> (sb + k)) & 1u) {
                    x = -x;
                }
                v[k] = x;
            }
        }
        // Stages h = 1, 2, 4 in registers
        q4k_fitq_fwht8(v);
        // Stages h = 8, 16, 32, 64 (s = 1, 2, 4, 8) + h = 128 (s = 16 when Q4_WARP >= 32)
        constexpr int max_s = (Q4_WARP >= 32) ? 16 : 8;
        Q4_UNROLL for (int st = 1; st <= max_s; st <<= 1) {
            const bool hi = (tid & st) != 0;
            Q4_UNROLL for (int k = 0; k < 8; ++k) {
                const float o = q4_shfl_xor(it, v[k], st);
                v[k]          = hi ? (o - v[k]) : (v[k] + o);
            }
        }
        Q4_UNROLL for (int k = 0; k < 8; ++k) {
            s[base + k] = v[k];
        }
        q4_sync(it);
        if constexpr (Q4_WARP < 32) {
            // Stage h = 128 in LDS for 16-wide sub-groups
            for (int p = tid; p < 1024; p += 256) {
                const int   lo = p & 127;
                const int   i0 = ((p - lo) << 1) + lo;
                const float u  = s[i0];
                const float w  = s[i0 + 128];
                s[i0]          = u + w;
                s[i0 + 128]    = u - w;
            }
            q4_sync(it);
        }
        // Final 3 stages h = 256, 512, 1024 in registers + inv_sqrt + local_mx
        Q4_UNROLL for (int k = 0; k < 8; ++k) {
            v[k] = s[tid + (k << 8)];
        }
        q4k_fitq_fwht8(v);
        const float inv_sqrt = q4k_fitq_inv_sqrt_pow2(2048);
        Q4_UNROLL for (int k = 0; k < 8; ++k) {
            const float val = v[k] * inv_sqrt;
            s[tid + (k << 8)] = val;
            const float a = q4_fabsf(val);
            if (a > local_mx) {
                local_mx = a;
            }
        }
    } else if (!swiglu_bf16 && NT == 256 && K == 4096 && rot_in == 4096) {
        // Fast 3-barrier radix path for K = rot_in = 4096 (16 values/thread)
        float          v[16];
        const int      base = tid << 4;
        const uint32_t sw   = (d.in_signs != nullptr) ? d.in_signs[base >> 5] : 0u;
        const int      sb   = base & 31;
        if (d.in_perm == nullptr) {
            Q4_UNROLL for (int k = 0; k < 16; ++k) {
                float x = x_row[base + k];
                if ((sw >> (sb + k)) & 1u) {
                    x = -x;
                }
                v[k] = x;
            }
        } else {
            Q4_UNROLL for (int k = 0; k < 16; ++k) {
                float x = x_row[d.in_perm[base + k]];
                if ((sw >> (sb + k)) & 1u) {
                    x = -x;
                }
                v[k] = x;
            }
        }
        q4k_fitq_fwht16(v);
        constexpr int max_s = (Q4_WARP >= 32) ? 16 : 8;
        Q4_UNROLL for (int st = 1; st <= max_s; st <<= 1) {
            const bool hi = (tid & st) != 0;
            Q4_UNROLL for (int k = 0; k < 16; ++k) {
                const float o = q4_shfl_xor(it, v[k], st);
                v[k]          = hi ? (o - v[k]) : (v[k] + o);
            }
        }
        Q4_UNROLL for (int k = 0; k < 16; ++k) {
            s[base + k] = v[k];
        }
        q4_sync(it);
        if constexpr (Q4_WARP < 32) {
            for (int p = tid; p < 2048; p += 256) {
                const int   lo = p & 255;
                const int   i0 = ((p - lo) << 1) + lo;
                const float u  = s[i0];
                const float w  = s[i0 + 256];
                s[i0]          = u + w;
                s[i0 + 256]    = u - w;
            }
            q4_sync(it);
        }
        const float inv_sqrt = q4k_fitq_inv_sqrt_pow2(4096);
        Q4_UNROLL for (int pass = 0; pass < 2; ++pass) {
            const int lo = tid + (pass << 8);
            float     g[8];
            Q4_UNROLL for (int k = 0; k < 8; ++k) {
                g[k] = s[lo + (k << 9)];
            }
            q4k_fitq_fwht8(g);
            Q4_UNROLL for (int k = 0; k < 8; ++k) {
                const float val = g[k] * inv_sqrt;
                s[lo + (k << 9)] = val;
                const float a = q4_fabsf(val);
                if (a > local_mx) {
                    local_mx = a;
                }
            }
        }
    } else {
        // Generic portable path (handles arbitrary K <= 4096 and any power-of-two rot_in)
        const bool reg_fwht = (rot_in >= 16);
        for (int base = 0; base < K; base += NT) {
            const int i = base + tid;
            float     v = 0.0f;
            if (i < K) {
                const int col = d.in_perm != nullptr ? d.in_perm[i] : i;
                if (swiglu_bf16) {
                    const uint16_t * const xb = reinterpret_cast<const uint16_t *>(x_row);
                    v                         = q4x_silu(q4_bf16_to_f32(xb[col])) * q4_bf16_to_f32(xb[K + col]);
                } else {
                    v = x_row[col];
                }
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

        const float inv_sqrt = rot_in > 1 ? q4k_fitq_inv_sqrt_pow2(rot_in) : 1.0f;
        for (int i = tid; i < K; i += NT) {
            const float v = s[i] * inv_sqrt;
            s[i]          = v;
            const float a = q4_fabsf(v);
            if (a > local_mx) {
                local_mx = a;
            }
        }
    }

    // Reduce amax across warps (single barrier ALSO makes s[] visible for quantization!)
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

    // Quantize groups of 4 into packed int32_t xq (+ optional scaled FP16 xh) and accumulate exact x_sum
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

    int32_t wsum = local_sum;
    for (int off = Q4_WARP >> 1; off > 0; off >>= 1) {
        wsum += q4_shfl_xor(it, wsum, off);
    }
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

// Specialized zero-spill, zero-bank-conflict, in-register quantize+pack K = rot_in in {512, 2048, 4096}
// (requires Q4_WARP == 32, xh == nullptr; NT = 128 for K=512, NT = 256 for K=2048, NT = 512 for K=4096).
// Uses XOR-swizzled SMEM transpose (0 bank conflicts) and 2-shuffle quad byte packing directly from registers.
template <int K_SPEC>
Q4_DEV void q4k_fitq_rot_a8_fast_k_one(const q4_item & it, float * s, float * red_f, const float * x_row,
                                       int32_t * xq_row, float * scale_out, int32_t * sum_out,
                                       const q4_fitq_slice_desc & d) {
    static_assert(K_SPEC == 512 || K_SPEC == 2048 || K_SPEC == 4096,
                  "q4k_fitq_rot_a8_fast_k_one: K_SPEC must be 512, 2048, or 4096");
    if constexpr (Q4_WARP == 32) {
        const int  tid  = it.tid();
        const int  lane = (int) q4_lane(it);
        const int  wid  = q4_warp_id(it);
        const bool a16  = (((uintptr_t) x_row) & 15u) == 0u;

        if constexpr (K_SPEC == 512) {
            // NT = 128 (4 warps x 32 lanes x 4 elems): 1 warp per sub-core of a 4-partition SM, 20 SHFL total, 0 bank conflicts
            int32_t *      red_i = reinterpret_cast<int32_t *>(red_f + 128);
            float          v[4];
            const int      base = tid << 2;
            const uint32_t sw   = (d.in_signs != nullptr) ? d.in_signs[base >> 5] : 0u;
            const int      sb   = base & 31;
            if (d.in_perm == nullptr) {
                float x0, x1, x2, x3;
                q4k_fitq_ld4_x(x_row + base, a16, x0, x1, x2, x3);
                v[0] = ((sw >> (sb + 0)) & 1u) ? -x0 : x0;
                v[1] = ((sw >> (sb + 1)) & 1u) ? -x1 : x1;
                v[2] = ((sw >> (sb + 2)) & 1u) ? -x2 : x2;
                v[3] = ((sw >> (sb + 3)) & 1u) ? -x3 : x3;
            } else {
                Q4_UNROLL for (int k = 0; k < 4; ++k) {
                    float x = x_row[d.in_perm[base + k]];
                    if ((sw >> (sb + k)) & 1u) {
                        x = -x;
                    }
                    v[k] = x;
                }
            }
            {
                const float a0 = v[0] + v[1], a1 = v[0] - v[1];
                const float a2 = v[2] + v[3], a3 = v[2] - v[3];
                v[0] = a0 + a2;
                v[2] = a0 - a2;
                v[1] = a1 + a3;
                v[3] = a1 - a3;
            }
            Q4_UNROLL for (int st = 1; st <= 16; st <<= 1) {
                const bool hi = (lane & st) != 0;
                Q4_UNROLL for (int k = 0; k < 4; ++k) {
                    const float o = q4_shfl_xor(it, v[k], st);
                    v[k]          = hi ? (o - v[k]) : (v[k] + o);
                }
            }
            const int w_off = wid << 7;
            Q4_UNROLL for (int k = 0; k < 4; ++k) {
                s[w_off + (k << 5) + (lane ^ (k << 3))] = v[k];
            }
            q4_sync(it);

            const int orig_lane = tid >> 2;
            const int orig_k    = tid & 3;
            const int rd_off    = (orig_k << 5) + (orig_lane ^ (orig_k << 3));
            Q4_UNROLL for (int k = 0; k < 4; ++k) {
                v[k] = s[(k << 7) + rd_off];
            }
            {
                const float a0 = v[0] + v[1], a1 = v[0] - v[1];
                const float a2 = v[2] + v[3], a3 = v[2] - v[3];
                v[0] = a0 + a2;
                v[2] = a0 - a2;
                v[1] = a1 + a3;
                v[3] = a1 - a3;
            }
            const float inv_sqrt = q4k_fitq_inv_sqrt_pow2(512);
            float       local_mx = 0.0f;
            Q4_UNROLL for (int k = 0; k < 4; ++k) {
                v[k] *= inv_sqrt;
                const float av = q4_fabsf(v[k]);
                if (av > local_mx) {
                    local_mx = av;
                }
            }
            const float wmx = q4_warp_max(it, local_mx);
            if (lane == 0) {
                red_f[wid] = wmx;
            }
            q4_sync(it);
            float amax = 0.0f;
            Q4_UNROLL for (int w = 0; w < 4; ++w) {
                if (red_f[w] > amax) {
                    amax = red_f[w];
                }
            }
            const float scale = amax > 0.0f ? (amax * (1.0f / 127.0f)) : 0.0f;
            const float inv_s = amax > 0.0f ? (127.0f / amax) : 0.0f;

            int32_t    local_sum = 0;
            const bool q_lead    = (tid & 3) == 0;
            const int  q_col     = tid >> 2;
            Q4_UNROLL for (int k = 0; k < 4; ++k) {
                const int32_t  qk  = q4k_fitq_clamp_i8(v[k] * inv_s);
                local_sum += qk;
                const uint32_t b0  = (uint32_t) (uint8_t) (int8_t) qk;
                const uint32_t b1  = (uint32_t) q4_shfl_xor(it, (int) b0, 1);
                const uint32_t p16 = b0 | (b1 << 8);
                const uint32_t p32 = p16 | ((uint32_t) q4_shfl_xor(it, (int) p16, 2) << 16);
                if (q_lead) {
                    xq_row[(k << 5) + q_col] = (int32_t) p32;
                }
            }
            int32_t wsum = local_sum;
            Q4_UNROLL for (int off = 16; off > 0; off >>= 1) {
                wsum += q4_shfl_xor(it, wsum, off);
            }
            if (lane == 0) {
                red_i[wid] = wsum;
            }
            q4_sync(it);
            if (tid == 0) {
                int32_t total = 0;
                Q4_UNROLL for (int w = 0; w < 4; ++w) {
                    total += red_i[w];
                }
                *scale_out = scale;
                *sum_out   = total;
            }
        } else if constexpr (K_SPEC == 2048) {
            // NT = 512 (16 warps x 32 lanes x 4 elems): 1x float4 load, 20 SHFL + 2 cross-side SHFL, 0 bank conflicts
            int32_t *      red_i = reinterpret_cast<int32_t *>(red_f + 512);
            float          v[4];
            const int      base = tid << 2;
            const uint32_t sw   = (d.in_signs != nullptr) ? d.in_signs[base >> 5] : 0u;
            const int      sb   = base & 31;
            if (d.in_perm == nullptr) {
                float x0, x1, x2, x3;
                q4k_fitq_ld4_x(x_row + base, a16, x0, x1, x2, x3);
                v[0] = ((sw >> (sb + 0)) & 1u) ? -x0 : x0;
                v[1] = ((sw >> (sb + 1)) & 1u) ? -x1 : x1;
                v[2] = ((sw >> (sb + 2)) & 1u) ? -x2 : x2;
                v[3] = ((sw >> (sb + 3)) & 1u) ? -x3 : x3;
            } else {
                Q4_UNROLL for (int k = 0; k < 4; ++k) {
                    float x = x_row[d.in_perm[base + k]];
                    if ((sw >> (sb + k)) & 1u) {
                        x = -x;
                    }
                    v[k] = x;
                }
            }
            {
                const float a0 = v[0] + v[1], a1 = v[0] - v[1];
                const float a2 = v[2] + v[3], a3 = v[2] - v[3];
                v[0] = a0 + a2;
                v[2] = a0 - a2;
                v[1] = a1 + a3;
                v[3] = a1 - a3;
            }
            Q4_UNROLL for (int st = 1; st <= 16; st <<= 1) {
                const bool hi = (lane & st) != 0;
                Q4_UNROLL for (int k = 0; k < 4; ++k) {
                    const float o = q4_shfl_xor(it, v[k], st);
                    v[k]          = hi ? (o - v[k]) : (v[k] + o);
                }
            }
            const int w_off = wid << 7;
            const int g_bit = (wid >> 2) << 1;
            Q4_UNROLL for (int k = 0; k < 4; ++k) {
                s[w_off + (k << 5) + (lane ^ (k << 3) ^ g_bit)] = v[k];
            }
            q4_sync(it);

            const int pos       = tid >> 2;
            const int side      = tid & 3;
            const int orig_lane = pos >> 2;
            const int orig_k    = pos & 3;
            const int rd_off    = (orig_k << 5) + (orig_lane ^ (orig_k << 3) ^ (side << 1));
            const int w_base    = side << 2;
            Q4_UNROLL for (int k = 0; k < 4; ++k) {
                v[k] = s[((w_base + k) << 7) + rd_off];
            }
            {
                const float a0 = v[0] + v[1], a1 = v[0] - v[1];
                const float a2 = v[2] + v[3], a3 = v[2] - v[3];
                v[0] = a0 + a2;
                v[2] = a0 - a2;
                v[1] = a1 + a3;
                v[3] = a1 - a3;
            }
            // Final stages h = 512 and h = 1024 across adjacent 4 lanes (side = 0..3) with zero extra barrier!
            Q4_UNROLL for (int k = 0; k < 4; ++k) {
                const float o1 = q4_shfl_xor(it, v[k], 1);
                v[k]           = (side & 1) ? (o1 - v[k]) : (v[k] + o1);
                const float o2 = q4_shfl_xor(it, v[k], 2);
                v[k]           = (side & 2) ? (o2 - v[k]) : (v[k] + o2);
            }
            const float inv_sqrt = q4k_fitq_inv_sqrt_pow2(2048);
            float       local_mx = 0.0f;
            Q4_UNROLL for (int k = 0; k < 4; ++k) {
                v[k] *= inv_sqrt;
                const float av = q4_fabsf(v[k]);
                if (av > local_mx) {
                    local_mx = av;
                }
            }
            const float wmx = q4_warp_max(it, local_mx);
            if (lane == 0) {
                red_f[wid] = wmx;
            }
            q4_sync(it);
            float amax = 0.0f;
            Q4_UNROLL for (int w = 0; w < 16; ++w) {
                if (red_f[w] > amax) {
                    amax = red_f[w];
                }
            }
            const float scale = amax > 0.0f ? (amax * (1.0f / 127.0f)) : 0.0f;
            const float inv_s = amax > 0.0f ? (127.0f / amax) : 0.0f;

            int32_t    local_sum = 0;
            const bool q_lead    = (pos & 3) == 0;
            const int  q_col     = pos >> 2;
            Q4_UNROLL for (int k = 0; k < 4; ++k) {
                const int32_t  qk  = q4k_fitq_clamp_i8(v[k] * inv_s);
                local_sum += qk;
                const uint32_t b0  = (uint32_t) (uint8_t) (int8_t) qk;
                const uint32_t b1  = (uint32_t) q4_shfl_xor(it, (int) b0, 4);
                const uint32_t p16 = b0 | (b1 << 8);
                const uint32_t p32 = p16 | ((uint32_t) q4_shfl_xor(it, (int) p16, 8) << 16);
                if (q_lead) {
                    xq_row[((w_base + k) << 5) + q_col] = (int32_t) p32;
                }
            }
            int32_t wsum = local_sum;
            Q4_UNROLL for (int off = 16; off > 0; off >>= 1) {
                wsum += q4_shfl_xor(it, wsum, off);
            }
            if (lane == 0) {
                red_i[wid] = wsum;
            }
            q4_sync(it);
            if (tid == 0) {
                int32_t total = 0;
                Q4_UNROLL for (int w = 0; w < 16; ++w) {
                    total += red_i[w];
                }
                *scale_out = scale;
                *sum_out   = total;
            }
        } else {
            // K_SPEC == 4096, NT = 512 (16 warps x 32 lanes x 8 elems): half the serial work/thread, 0 bank conflicts
            int32_t *      red_i = reinterpret_cast<int32_t *>(red_f + 512);
            float          v[8];
            const int      base = tid << 3;
            const uint32_t sw   = (d.in_signs != nullptr) ? d.in_signs[base >> 5] : 0u;
            const int      sb   = base & 31;
            if (d.in_perm == nullptr) {
                Q4_UNROLL for (int g = 0; g < 2; ++g) {
                    float x0, x1, x2, x3;
                    q4k_fitq_ld4_x(x_row + base + g * 4, a16, x0, x1, x2, x3);
                    v[g * 4 + 0] = ((sw >> (sb + g * 4 + 0)) & 1u) ? -x0 : x0;
                    v[g * 4 + 1] = ((sw >> (sb + g * 4 + 1)) & 1u) ? -x1 : x1;
                    v[g * 4 + 2] = ((sw >> (sb + g * 4 + 2)) & 1u) ? -x2 : x2;
                    v[g * 4 + 3] = ((sw >> (sb + g * 4 + 3)) & 1u) ? -x3 : x3;
                }
            } else {
                Q4_UNROLL for (int k = 0; k < 8; ++k) {
                    float x = x_row[d.in_perm[base + k]];
                    if ((sw >> (sb + k)) & 1u) {
                        x = -x;
                    }
                    v[k] = x;
                }
            }
            q4k_fitq_fwht8(v);
            Q4_UNROLL for (int st = 1; st <= 16; st <<= 1) {
                const bool hi = (lane & st) != 0;
                Q4_UNROLL for (int k = 0; k < 8; ++k) {
                    const float o = q4_shfl_xor(it, v[k], st);
                    v[k]          = hi ? (o - v[k]) : (v[k] + o);
                }
            }
            const int w_off    = wid << 8;
            const int w_hi_bit = (wid >> 3) << 1;
            Q4_UNROLL for (int k = 0; k < 8; ++k) {
                s[w_off + (k << 5) + (lane ^ (k << 2) ^ w_hi_bit)] = v[k];
            }
            q4_sync(it);

            const int pos       = tid >> 1;
            const int side      = tid & 1;
            const int orig_lane = pos >> 3;
            const int orig_k    = pos & 7;
            const int rd_off    = (orig_k << 5) + (orig_lane ^ (orig_k << 2) ^ (side << 1));
            const int w_base    = side << 3;
            Q4_UNROLL for (int k = 0; k < 8; ++k) {
                v[k] = s[((w_base + k) << 8) + rd_off];
            }
            q4k_fitq_fwht8(v);
            // Final stage h = 2048 across adjacent lanes (side = 0 vs 1) with zero extra barrier!
            Q4_UNROLL for (int k = 0; k < 8; ++k) {
                const float o = q4_shfl_xor(it, v[k], 1);
                v[k]          = side ? (o - v[k]) : (v[k] + o);
            }
            const float inv_sqrt = q4k_fitq_inv_sqrt_pow2(4096);
            float       local_mx = 0.0f;
            Q4_UNROLL for (int k = 0; k < 8; ++k) {
                v[k] *= inv_sqrt;
                const float av = q4_fabsf(v[k]);
                if (av > local_mx) {
                    local_mx = av;
                }
            }
            const float wmx = q4_warp_max(it, local_mx);
            if (lane == 0) {
                red_f[wid] = wmx;
            }
            q4_sync(it);
            float amax = 0.0f;
            Q4_UNROLL for (int w = 0; w < 16; ++w) {
                if (red_f[w] > amax) {
                    amax = red_f[w];
                }
            }
            const float scale = amax > 0.0f ? (amax * (1.0f / 127.0f)) : 0.0f;
            const float inv_s = amax > 0.0f ? (127.0f / amax) : 0.0f;

            int32_t    local_sum = 0;
            const bool q_lead    = (pos & 3) == 0;
            const int  q_col     = pos >> 2;
            Q4_UNROLL for (int k = 0; k < 8; ++k) {
                const int32_t  qk  = q4k_fitq_clamp_i8(v[k] * inv_s);
                local_sum += qk;
                const uint32_t b0  = (uint32_t) (uint8_t) (int8_t) qk;
                const uint32_t b1  = (uint32_t) q4_shfl_xor(it, (int) b0, 2);
                const uint32_t p16 = b0 | (b1 << 8);
                const uint32_t p32 = p16 | ((uint32_t) q4_shfl_xor(it, (int) p16, 4) << 16);
                if (q_lead) {
                    xq_row[((w_base + k) << 6) + q_col] = (int32_t) p32;
                }
            }
            int32_t wsum = local_sum;
            Q4_UNROLL for (int off = 16; off > 0; off >>= 1) {
                wsum += q4_shfl_xor(it, wsum, off);
            }
            if (lane == 0) {
                red_i[wid] = wsum;
            }
            q4_sync(it);
            if (tid == 0) {
                int32_t total = 0;
                Q4_UNROLL for (int w = 0; w < 16; ++w) {
                    total += red_i[w];
                }
                *scale_out = scale;
                *sum_out   = total;
            }
        }
    }
}

template <int K_SPEC>
Q4_DEV void q4k_fitq_rot_a8_fast_k(const q4_item & it, unsigned char * lds, const q4a_fitq_rot_a8 & a,
                                   int32_t row_off = 0) {
    constexpr int nt_k  = (K_SPEC == 512) ? 128 : 512;
    float * const s     = q4_lds_take<float>(lds, (size_t) K_SPEC);
    float * const red_f = q4_lds_take<float>(lds, (size_t) (nt_k + 64));
    constexpr int k4    = K_SPEC >> 2;
    if (a.mode == 0) {
        const int r = it.bx() - row_off;
        if (r < 0 || r >= a.T) {
            return;
        }
        const int  row_pos = a.t0 + r;
        const bool pos_ok  = (a.total_cols > 0 && row_pos >= 0 && row_pos < a.total_cols);
        const int  src_idx = pos_ok ? (a.cols != nullptr ? a.cols[row_pos] : row_pos) : -1;
        int32_t *  xq_row  = a.xq + (int64_t) r * k4;
        if (src_idx < 0 || src_idx >= a.total_cols) {
            for (int i = it.tid(); i < k4; i += nt_k) {
                xq_row[i] = 0;
            }
            if (it.tid() == 0) {
                a.x_scale[r] = 0.0f;
                a.x_sum[r]   = 0;
            }
            return;
        }
        const float * x_row = a.x + (int64_t) src_idx * a.ldx;
        q4k_fitq_rot_a8_fast_k_one<K_SPEC>(it, s, red_f, x_row, xq_row, a.x_scale + r, a.x_sum + r,
                                           a.fitq[0]);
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
        q4k_fitq_rot_a8_fast_k_one<K_SPEC>(it, s, red_f, x_row, a.xq + (int64_t) slot * k4, a.x_scale + slot,
                                           a.x_sum + slot, a.fitq[e]);
        return;
    }
    const int lti = it.bx();
    const int j   = it.by();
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
    const int     dst_row = lti * max_nc + j;
    const float * x_row   = a.x + (int64_t) src_col * a.ldx;
    q4k_fitq_rot_a8_fast_k_one<K_SPEC>(it, s, red_f, x_row, a.xq + (int64_t) dst_row * k4, a.x_scale + dst_row,
                                       a.x_sum + dst_row, a.fitq[e]);
}

// Kernel body: fused input rotation + A8 quantization for K <= 4096 (all 3 modes: dense, per-slot MoE, grouped tiles).
// Mode 2 grid is (bt, 64, 1) so all <= 64 slots in each tile rotate in parallel!
template <int NT>
Q4_DEV void q4k_fitq_rot_a8(const q4_item & it, unsigned char * lds, const q4a_fitq_rot_a8 & a) {
    static_assert(NT % 64 == 0 && NT <= Q4_NT_MAX, "q4k_fitq_rot_a8: NT must be multiple of 64, <= Q4_NT_MAX");
    float * const s     = q4_lds_take<float>(lds, (size_t) a.K);
    float * const red_f = q4_lds_take<float>(lds, (size_t) (NT + 64));
    const int     k4    = a.K >> 2;

    const bool swb = (a.swiglu_bf16 != 0);
    auto row_ptr = [&](int64_t row_i) -> const float * {
        return swb ? reinterpret_cast<const float *>(reinterpret_cast<const uint16_t *>(a.x) + row_i * a.ldx)
                   : (a.x + row_i * a.ldx);
    };
    if (a.mode == 0) {
        const int r = it.bx();
        if (r < 0 || r >= a.T) {
            return;
        }
        const int  row_pos = a.t0 + r;
        const bool pos_ok  = (a.total_cols > 0 && row_pos >= 0 && row_pos < a.total_cols);
        const int  src_idx = pos_ok ? (a.cols != nullptr ? a.cols[row_pos] : row_pos) : -1;
        int32_t *  xq_row  = a.xq + (int64_t) r * k4;
        uint16_t * xh_row  = a.xh != nullptr ? (a.xh + (int64_t) r * a.K) : nullptr;
        if (src_idx < 0 || src_idx >= a.total_cols) {
            for (int i = it.tid(); i < k4; i += NT) {
                xq_row[i] = 0;
            }
            if (xh_row != nullptr) {
                for (int i = it.tid(); i < a.K; i += NT) {
                    xh_row[i] = 0u;
                }
            }
            if (it.tid() == 0) {
                a.x_scale[r] = 0.0f;
                a.x_sum[r]   = 0;
            }
            return;
        }
        const float * x_row = row_ptr(src_idx);
        q4k_fitq_rot_a8_one<NT>(it, s, red_f, x_row, xq_row, a.x_scale + r, a.x_sum + r, xh_row,
                                a.fitq[0], a.K, swb);
        return;
    }
    if (a.mode == 1) {
        const int slot = it.bx();
        if (slot >= a.T * a.k_il) {
            return;
        }
        const int     lt     = slot / a.k_il;
        const int     j      = slot - lt * a.k_il;
        const int     t      = a.t0 + lt;
        const int     e      = a.sel[(int64_t) t * a.lsel + j];
        const int     xr     = a.k0 > 0 ? (t * a.k0 + j) : t;
        const float * x_row  = row_ptr(xr);
        uint16_t *    xh_row = a.xh != nullptr ? (a.xh + (int64_t) slot * a.K) : nullptr;
        q4k_fitq_rot_a8_one<NT>(it, s, red_f, x_row, a.xq + (int64_t) slot * k4, a.x_scale + slot, a.x_sum + slot,
                                xh_row, a.fitq[e], a.K, swb);
        return;
    }
    // Mode 2: grouped MoE tiles, parallel across (bx = local tile index in [0, a.T), by = slot j in [0, nc))
    const int lti = it.bx();
    const int j   = it.by();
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
    const int     dst_row = lti * max_nc + j;
    const float * x_row   = row_ptr(src_col);
    uint16_t *    xh_row  = a.xh != nullptr ? (a.xh + (int64_t) dst_row * a.K) : nullptr;
    q4k_fitq_rot_a8_one<NT>(it, s, red_f, x_row, a.xq + (int64_t) dst_row * k4, a.x_scale + dst_row,
                            a.x_sum + dst_row, xh_row, a.fitq[e], a.K, swb);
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

#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU)
// Fused GDN gated RMSNorm (S=128, Hv=32 -> 4096) + 4096-pt FWHT + A8 quantization (NT=512, 1 CTA/token).
// Eliminates B_Y (67 MB) write + read across all GDN layers in prompt_fast mode (never --repeatable).
Q4_DEV float q4k_fitq_fast_sigmoid(float x) {
#    if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    float ex, r;
    const float t = x * (-1.4426950408889634f);
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(ex) : "f"(t));
    const float d = 1.0f + ex;
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(d));
    return r;
#    else
    return q4x_sigmoid(x);
#    endif
}

template <bool Z_BF16, bool O_BF16 = false>
Q4_DEV void q4k_fitq_gdn_out_rot_a8_4096(const q4_item & it, unsigned char * lds, const float * o_base,
                                         const float * z_base, int32_t ld_z, const float * norm_w, float eps,
                                         int32_t t_off, int32_t T_chunk, const q4_fitq_slice_desc & d, int32_t * xq,
                                         float * x_scale, int32_t * x_sum) {
    const int r = it.bx();
    if (r >= T_chunk) {
        return;
    }
    const int       t     = t_off + r;
    const int       tid   = it.tid();  // 0..511 -> 16 threads per 128-ch head (8 elems/thread)
    const int       wid   = tid >> 5;
    const int       lane  = tid & 31;
    const int       e0    = (tid & 15) << 3;  // 0..120 inside 128-ch value head
    const int       base  = tid << 3;         // 0..4088 inside 4096-ch token
    float * const   s     = q4_lds_take<float>(lds, 4096u);
    float * const   red_f = q4_lds_take<float>(lds, 512u + 64u);
    int32_t * const red_i = reinterpret_cast<int32_t *>(red_f + 512);

    float4 o0, o1;
    if constexpr (O_BF16) {
        const uint16_t * const op16 = reinterpret_cast<const uint16_t *>(o_base) + (int64_t) t * 4096ll + base;
        const uint4            ou   = *reinterpret_cast<const uint4 *>(op16);
        o0 = make_float4(q4_bf16_to_f32((uint16_t) (ou.x & 0xFFFFu)), q4_bf16_to_f32((uint16_t) (ou.x >> 16)),
                         q4_bf16_to_f32((uint16_t) (ou.y & 0xFFFFu)), q4_bf16_to_f32((uint16_t) (ou.y >> 16)));
        o1 = make_float4(q4_bf16_to_f32((uint16_t) (ou.z & 0xFFFFu)), q4_bf16_to_f32((uint16_t) (ou.z >> 16)),
                         q4_bf16_to_f32((uint16_t) (ou.w & 0xFFFFu)), q4_bf16_to_f32((uint16_t) (ou.w >> 16)));
    } else {
        const float * const op = o_base + (int64_t) t * 4096ll + base;
        o0                     = *reinterpret_cast<const float4 *>(op + 0);
        o1                     = *reinterpret_cast<const float4 *>(op + 4);
    }

    float ss = o0.x * o0.x + o0.y * o0.y + o0.z * o0.z + o0.w * o0.w +
               o1.x * o1.x + o1.y * o1.y + o1.z * o1.z + o1.w * o1.w;
    ss += q4_shfl_xor(it, ss, 8);
    ss += q4_shfl_xor(it, ss, 4);
    ss += q4_shfl_xor(it, ss, 2);
    ss += q4_shfl_xor(it, ss, 1);
    const float sc = 1.0f / q4_sqrtf(ss * (1.0f / 128.0f) + eps);

    const float4 nw0 = *reinterpret_cast<const float4 *>(norm_w + e0 + 0);
    const float4 nw1 = *reinterpret_cast<const float4 *>(norm_w + e0 + 4);
    float        zv[8];
    if constexpr (Z_BF16) {
        const uint16_t * const zp = reinterpret_cast<const uint16_t *>(z_base) + (int64_t) t * (int64_t) ld_z + base;
        const uint4            zu = *reinterpret_cast<const uint4 *>(zp);
        zv[0] = q4_bf16_to_f32((uint16_t) (zu.x & 0xFFFFu));
        zv[1] = q4_bf16_to_f32((uint16_t) (zu.x >> 16));
        zv[2] = q4_bf16_to_f32((uint16_t) (zu.y & 0xFFFFu));
        zv[3] = q4_bf16_to_f32((uint16_t) (zu.y >> 16));
        zv[4] = q4_bf16_to_f32((uint16_t) (zu.z & 0xFFFFu));
        zv[5] = q4_bf16_to_f32((uint16_t) (zu.z >> 16));
        zv[6] = q4_bf16_to_f32((uint16_t) (zu.w & 0xFFFFu));
        zv[7] = q4_bf16_to_f32((uint16_t) (zu.w >> 16));
    } else {
        const float * const zp = z_base + (int64_t) t * (int64_t) ld_z + base;
        const float4        z0 = *reinterpret_cast<const float4 *>(zp + 0);
        const float4        z1 = *reinterpret_cast<const float4 *>(zp + 4);
        zv[0] = z0.x; zv[1] = z0.y; zv[2] = z0.z; zv[3] = z0.w;
        zv[4] = z1.x; zv[5] = z1.y; zv[6] = z1.z; zv[7] = z1.w;
    }

    float v[8];
    v[0] = ((o0.x * sc) * nw0.x) * q4k_fitq_fast_sigmoid(zv[0]);
    v[1] = ((o0.y * sc) * nw0.y) * q4k_fitq_fast_sigmoid(zv[1]);
    v[2] = ((o0.z * sc) * nw0.z) * q4k_fitq_fast_sigmoid(zv[2]);
    v[3] = ((o0.w * sc) * nw0.w) * q4k_fitq_fast_sigmoid(zv[3]);
    v[4] = ((o1.x * sc) * nw1.x) * q4k_fitq_fast_sigmoid(zv[4]);
    v[5] = ((o1.y * sc) * nw1.y) * q4k_fitq_fast_sigmoid(zv[5]);
    v[6] = ((o1.z * sc) * nw1.z) * q4k_fitq_fast_sigmoid(zv[6]);
    v[7] = ((o1.w * sc) * nw1.w) * q4k_fitq_fast_sigmoid(zv[7]);

    if (d.in_perm != nullptr) {
        Q4_UNROLL for (int k = 0; k < 8; ++k) {
            s[base + k] = v[k];
        }
        q4_sync(it);
        Q4_UNROLL for (int k = 0; k < 8; ++k) {
            v[k] = s[d.in_perm[base + k]];
        }
        q4_sync(it);
    }

    const uint32_t sw = (d.in_signs != nullptr) ? d.in_signs[base >> 5] : 0u;
    const int      sb = base & 31;
    Q4_UNROLL for (int k = 0; k < 8; ++k) {
        if ((sw >> (sb + k)) & 1u) {
            v[k] = -v[k];
        }
    }

    q4k_fitq_fwht8(v);
    Q4_UNROLL for (int st = 1; st <= 16; st <<= 1) {
        const bool hi = (lane & st) != 0;
        Q4_UNROLL for (int k = 0; k < 8; ++k) {
            const float o = q4_shfl_xor(it, v[k], st);
            v[k]          = hi ? (o - v[k]) : (v[k] + o);
        }
    }
    const int w_off    = wid << 8;
    const int w_hi_bit = (wid >> 3) << 1;
    Q4_UNROLL for (int k = 0; k < 8; ++k) {
        s[w_off + (k << 5) + (lane ^ (k << 2) ^ w_hi_bit)] = v[k];
    }
    q4_sync(it);

    const int pos       = tid >> 1;
    const int side      = tid & 1;
    const int orig_lane = pos >> 3;
    const int orig_k    = pos & 7;
    const int rd_off    = (orig_k << 5) + (orig_lane ^ (orig_k << 2) ^ (side << 1));
    const int w_base    = side << 3;
    Q4_UNROLL for (int k = 0; k < 8; ++k) {
        v[k] = s[((w_base + k) << 8) + rd_off];
    }
    q4k_fitq_fwht8(v);
    Q4_UNROLL for (int k = 0; k < 8; ++k) {
        const float o = q4_shfl_xor(it, v[k], 1);
        v[k]          = side ? (o - v[k]) : (v[k] + o);
    }
    const float inv_sqrt = q4k_fitq_inv_sqrt_pow2(4096);
    float       local_mx = 0.0f;
    Q4_UNROLL for (int k = 0; k < 8; ++k) {
        v[k] *= inv_sqrt;
        const float av = q4_fabsf(v[k]);
        if (av > local_mx) {
            local_mx = av;
        }
    }
    const float wmx = q4_warp_max(it, local_mx);
    if (lane == 0) {
        red_f[wid] = wmx;
    }
    q4_sync(it);
    float amax = 0.0f;
    Q4_UNROLL for (int w = 0; w < 16; ++w) {
        if (red_f[w] > amax) {
            amax = red_f[w];
        }
    }
    const float scale = amax > 0.0f ? (amax * (1.0f / 127.0f)) : 0.0f;
    const float inv_s = amax > 0.0f ? (127.0f / amax) : 0.0f;

    int32_t * const xq_row    = xq + (int64_t) r * 1024ll;
    int32_t         local_sum = 0;
    const bool      q_lead    = (pos & 3) == 0;
    const int       q_col     = pos >> 2;
    Q4_UNROLL for (int k = 0; k < 8; ++k) {
        const int32_t  qk  = q4k_fitq_clamp_i8(v[k] * inv_s);
        local_sum += qk;
        const uint32_t b0  = (uint32_t) (uint8_t) (int8_t) qk;
        const uint32_t b1  = (uint32_t) q4_shfl_xor(it, (int) b0, 2);
        const uint32_t p16 = b0 | (b1 << 8);
        const uint32_t p32 = p16 | ((uint32_t) q4_shfl_xor(it, (int) p16, 4) << 16);
        if (q_lead) {
            xq_row[((w_base + k) << 6) + q_col] = (int32_t) p32;
        }
    }
    int32_t wsum = local_sum;
    Q4_UNROLL for (int off = 16; off > 0; off >>= 1) {
        wsum += q4_shfl_xor(it, wsum, off);
    }
    if (lane == 0) {
        red_i[wid] = wsum;
    }
    q4_sync(it);
    if (tid == 0) {
        int32_t total = 0;
        Q4_UNROLL for (int w = 0; w < 16; ++w) {
            total += red_i[w];
        }
        x_scale[r] = scale;
        x_sum[r]   = total;
    }
}

// 2-way fused K=2048 rot_a8 (NT=512, 1 CTA/token): reads x_row (B_CUR) ONCE into registers and produces
// rotated/quantized activations for two FITQ matrices sharing the same input (e.g. GDN in_proj_qkv + in_proj_z).
Q4_DEV void q4k_fitq_rot_a8_2x_2048(const q4_item & it, unsigned char * lds, const float * x_base, int32_t ldx,
                                    int32_t t_off, int32_t T_chunk, const q4_fitq_slice_desc & d0, int32_t * xq0,
                                    float * xsc0, int32_t * xsum0, const q4_fitq_slice_desc & d1, int32_t * xq1,
                                    float * xsc1, int32_t * xsum1) {
    const int r = it.bx();
    if (r >= T_chunk) {
        return;
    }
    const int       tid   = it.tid();
    const int       wid   = tid >> 5;
    const int       lane  = tid & 31;
    const int       base  = tid << 2;
    float * const   s     = q4_lds_take<float>(lds, 2048u);
    float * const   red_f = q4_lds_take<float>(lds, 512u + 64u);
    int32_t * const red_i = reinterpret_cast<int32_t *>(red_f + 512);

    const float * const x_row = x_base + (int64_t) (t_off + r) * (int64_t) ldx;
    const bool          a16   = (((uintptr_t) x_row) & 15u) == 0u;
    float               x0 = 0.0f, x1 = 0.0f, x2 = 0.0f, x3 = 0.0f;
    if (d0.in_perm == nullptr && d1.in_perm == nullptr) {
        q4k_fitq_ld4_x(x_row + base, a16, x0, x1, x2, x3);
    }

    const int  w_off     = wid << 7;
    const int  g_bit     = (wid >> 2) << 1;
    const int  pos       = tid >> 2;
    const int  side      = tid & 3;
    const int  orig_lane = pos >> 2;
    const int  orig_k    = pos & 3;
    const int  rd_off    = (orig_k << 5) + (orig_lane ^ (orig_k << 3) ^ (side << 1));
    const int  w_base    = side << 2;
    const bool q_lead    = (pos & 3) == 0;
    const int  q_col     = pos >> 2;
    const int  sb        = base & 31;
    const float inv_sqrt = q4k_fitq_inv_sqrt_pow2(2048);

    auto run_one = [&](const q4_fitq_slice_desc & d, int32_t * xq_row, float * scale_out, int32_t * sum_out) {
        float          v[4];
        const uint32_t sw = (d.in_signs != nullptr) ? d.in_signs[base >> 5] : 0u;
        if (d.in_perm == nullptr && d0.in_perm == nullptr && d1.in_perm == nullptr) {
            v[0] = ((sw >> (sb + 0)) & 1u) ? -x0 : x0;
            v[1] = ((sw >> (sb + 1)) & 1u) ? -x1 : x1;
            v[2] = ((sw >> (sb + 2)) & 1u) ? -x2 : x2;
            v[3] = ((sw >> (sb + 3)) & 1u) ? -x3 : x3;
        } else {
            Q4_UNROLL for (int k = 0; k < 4; ++k) {
                float xv = (d.in_perm != nullptr) ? x_row[d.in_perm[base + k]] : x_row[base + k];
                if ((sw >> (sb + k)) & 1u) {
                    xv = -xv;
                }
                v[k] = xv;
            }
        }
        {
            const float a0 = v[0] + v[1], a1 = v[0] - v[1];
            const float a2 = v[2] + v[3], a3 = v[2] - v[3];
            v[0] = a0 + a2;
            v[2] = a0 - a2;
            v[1] = a1 + a3;
            v[3] = a1 - a3;
        }
        Q4_UNROLL for (int st = 1; st <= 16; st <<= 1) {
            const bool hi = (lane & st) != 0;
            Q4_UNROLL for (int k = 0; k < 4; ++k) {
                const float o = q4_shfl_xor(it, v[k], st);
                v[k]          = hi ? (o - v[k]) : (v[k] + o);
            }
        }
        Q4_UNROLL for (int k = 0; k < 4; ++k) {
            s[w_off + (k << 5) + (lane ^ (k << 3) ^ g_bit)] = v[k];
        }
        q4_sync(it);

        Q4_UNROLL for (int k = 0; k < 4; ++k) {
            v[k] = s[((w_base + k) << 7) + rd_off];
        }
        {
            const float a0 = v[0] + v[1], a1 = v[0] - v[1];
            const float a2 = v[2] + v[3], a3 = v[2] - v[3];
            v[0] = a0 + a2;
            v[2] = a0 - a2;
            v[1] = a1 + a3;
            v[3] = a1 - a3;
        }
        Q4_UNROLL for (int k = 0; k < 4; ++k) {
            const float o1 = q4_shfl_xor(it, v[k], 1);
            v[k]           = (side & 1) ? (o1 - v[k]) : (v[k] + o1);
            const float o2 = q4_shfl_xor(it, v[k], 2);
            v[k]           = (side & 2) ? (o2 - v[k]) : (v[k] + o2);
        }
        float local_mx = 0.0f;
        Q4_UNROLL for (int k = 0; k < 4; ++k) {
            v[k] *= inv_sqrt;
            const float av = q4_fabsf(v[k]);
            if (av > local_mx) {
                local_mx = av;
            }
        }
        const float wmx = q4_warp_max(it, local_mx);
        if (lane == 0) {
            red_f[wid] = wmx;
        }
        q4_sync(it);
        float amax = 0.0f;
        Q4_UNROLL for (int w = 0; w < 16; ++w) {
            if (red_f[w] > amax) {
                amax = red_f[w];
            }
        }
        const float scale = amax > 0.0f ? (amax * (1.0f / 127.0f)) : 0.0f;
        const float inv_s = amax > 0.0f ? (127.0f / amax) : 0.0f;

        int32_t local_sum = 0;
        Q4_UNROLL for (int k = 0; k < 4; ++k) {
            const int32_t  qk  = q4k_fitq_clamp_i8(v[k] * inv_s);
            local_sum += qk;
            const uint32_t b0  = (uint32_t) (uint8_t) (int8_t) qk;
            const uint32_t b1  = (uint32_t) q4_shfl_xor(it, (int) b0, 4);
            const uint32_t p16 = b0 | (b1 << 8);
            const uint32_t p32 = p16 | ((uint32_t) q4_shfl_xor(it, (int) p16, 8) << 16);
            if (q_lead) {
                xq_row[((w_base + k) << 5) + q_col] = (int32_t) p32;
            }
        }
        int32_t wsum = local_sum;
        Q4_UNROLL for (int off = 16; off > 0; off >>= 1) {
            wsum += q4_shfl_xor(it, wsum, off);
        }
        if (lane == 0) {
            red_i[wid] = wsum;
        }
        q4_sync(it);
        if (tid == 0) {
            int32_t total = 0;
            Q4_UNROLL for (int w = 0; w < 16; ++w) {
                total += red_i[w];
            }
            *scale_out = scale;
            *sum_out   = total;
        }
    };

    run_one(d0, xq0 + (int64_t) r * 512ll, xsc0 + r, xsum0 + r);
    q4_sync(it);
    run_one(d1, xq1 + (int64_t) r * 512ll, xsc1 + r, xsum1 + r);
}
#endif
