// SPDX-License-Identifier: Apache-2.0
// Project Maya - Maya-Core
// Spec: docs/maya-core/spec/backend-table.md
//
// gpu/q4k_hcfast.h - fast decode kernels for RMSNorm, fused HC combine + RMSNorm, and Q4_K HC up-mix.
// All reductions use q4_sum16 + a 16-float scratch so they run at sub-group widths 16, 32 and 64.
//
#pragma once

#include "q4_gpu.h"
#include "q4_dev_forward.h"
#include "q4a_hc.h"
#include "q4a_norm.h"
#include "q4k_gemvf.h"
#include "q4k_hc.h"
#include "q4k_norm.h"

#include <cstdint>

constexpr int q4k_hcfast_nt = 256;

#if defined(Q4_GPU_HIP)
typedef uint32_t q4h_v4u_hip __attribute__((ext_vector_type(4)));
typedef float    q4h_v4f_hip __attribute__((ext_vector_type(4)));
#    if defined(__HIP_DEVICE_COMPILE__)
typedef const q4h_v4u_hip __attribute__((address_space(1))) * q4h_gptr_v4u_hip;
#    endif
#endif

Q4_DEV q4f_w4 q4h_ld16_g(const void * p) {
#if defined(Q4_GPU_HIP) && defined(__HIP_DEVICE_COMPILE__)
    const q4h_v4u_hip uv = *reinterpret_cast<q4h_gptr_v4u_hip>(reinterpret_cast<uintptr_t>(p));
    q4f_w4            out;
    out.v[0] = uv[0];
    out.v[1] = uv[1];
    out.v[2] = uv[2];
    out.v[3] = uv[3];
    return out;
#else
    return q4f_ld16(p);
#endif
}

Q4_DEV q4f_w4 q4h_ld16_stream(const void * p) {
#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    q4f_w4 out;
    asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(out.v[0]), "=r"(out.v[1]), "=r"(out.v[2]), "=r"(out.v[3])
                 : "l"(p));
    return out;
#else
    return q4h_ld16_g(p);
#endif
}

Q4_DEV void q4h_ld4(const float * p, bool a16, float & v0, float & v1, float & v2, float & v3) {
    if (a16) {
        const q4f_w4 u = q4f_ld16(p);
        v0             = q4_as_f32(u.v[0]);
        v1             = q4_as_f32(u.v[1]);
        v2             = q4_as_f32(u.v[2]);
        v3             = q4_as_f32(u.v[3]);
    } else {
        v0 = p[0];
        v1 = p[1];
        v2 = p[2];
        v3 = p[3];
    }
}

Q4_DEV void q4h_st4(float * p, bool a16, float v0, float v1, float v2, float v3) {
#if defined(Q4_GPU_EMU)
    (void) a16;
    p[0] = v0;
    p[1] = v1;
    p[2] = v2;
    p[3] = v3;
#else
    if (a16) {
        q4f_w4 u;
        u.v[0]        = q4_as_u32(v0);
        u.v[1]        = q4_as_u32(v1);
        u.v[2]        = q4_as_u32(v2);
        u.v[3]        = q4_as_u32(v3);
        *(q4f_w4 *) p = u;
    } else {
        p[0] = v0;
        p[1] = v1;
        p[2] = v2;
        p[3] = v3;
    }
#endif
}

// Rebuilt-kernel 16-byte vector load/store helpers (used by KERNELS2 / DENSE8 bodies; v1.2.8 GGUF kernels use q4h_ld4/st4).
Q4_DEV void q4h_ld4_v2(const float * p, bool a16, float & v0, float & v1, float & v2, float & v3) {
#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU)
    if (a16) {
        const float4 fv = *reinterpret_cast<const float4 *>(p);
        v0              = fv.x;
        v1              = fv.y;
        v2              = fv.z;
        v3              = fv.w;
        return;
    }
#endif
    q4h_ld4(p, a16, v0, v1, v2, v3);
}

Q4_DEV void q4h_st4_v2(float * p, bool a16, float v0, float v1, float v2, float v3) {
#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU)
    if (a16) {
        *reinterpret_cast<float4 *>(p) = make_float4(v0, v1, v2, v3);
        return;
    }
#endif
    q4h_st4(p, a16, v0, v1, v2, v3);
}

Q4_DEV void q4h_scale_store4_v2(float * yr, bool ya16, const float * wr, bool wa16, int e, float scale, float v0,
                                float v1, float v2, float v3) {
    float o0 = v0 * scale, o1 = v1 * scale, o2 = v2 * scale, o3 = v3 * scale;
    if (wr != nullptr) {
        float w0, w1, w2, w3;
        q4h_ld4_v2(wr + e, wa16, w0, w1, w2, w3);
        o0 = o0 * w0;
        o1 = o1 * w1;
        o2 = o2 * w2;
        o3 = o3 * w3;
    }
    q4h_st4_v2(yr + e, ya16, o0, o1, o2, o3);
}

Q4_DEV float q4h_block_sum256(const q4_item & it, float * red, float acc) {
    const float s16 = q4_sum16(it, acc);
    if (q4_lane16(it) == 0) {
        red[q4_group16(it)] = s16;
    }
    q4_sync(it);
    float ss = red[0];
    Q4_UNROLL
    for (int k = 1; k < 16; ++k) {
        ss = ss + red[k];
    }
    return ss;
}

Q4_DEV void q4h_scale_store4(float * yr, bool ya16, const float * wr, bool wa16, int e, float scale, float v0,
                             float v1, float v2, float v3) {
    float o0 = v0 * scale, o1 = v1 * scale, o2 = v2 * scale, o3 = v3 * scale;
    if (wr != nullptr) {
        float w0, w1, w2, w3;
        q4h_ld4(wr + e, wa16, w0, w1, w2, w3);
        o0 = o0 * w0;
        o1 = o1 * w1;
        o2 = o2 * w2;
        o3 = o3 * w3;
    }
    q4h_st4(yr + e, ya16, o0, o1, o2, o3);
}

template <int NT>
Q4_DEV void q4k_norm_fast(const q4_item & it, unsigned char * lds, const q4a_norm & a) {
    static_assert(NT == 256, "q4k_norm_fast: NT is 256");
    const int r = it.bx();
    if (r >= a.rows) {
        return;
    }
    const int     tid  = it.tid();
    const int     n    = a.n;
    const int     n4   = n >> 2;
    const float * xr   = a.x + (int64_t) r * a.ldx;
    float *       yr   = a.y + (int64_t) r * a.ldy;
    const float * wr   = a.w != nullptr ? a.w + (int64_t) (r % a.w_groups) * n : nullptr;
    const bool    xa16 = ((uintptr_t) xr & 15u) == 0u;
    const bool    ya16 = ((uintptr_t) yr & 15u) == 0u;
    const bool    wa16 = wr != nullptr && ((uintptr_t) wr & 15u) == 0u;
    float *       red  = (float *) lds;
    float         acc  = 0.0f;

    if (n4 <= 2 * NT) {
        float      v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
        float      v4 = 0.0f, v5 = 0.0f, v6 = 0.0f, v7 = 0.0f;
        const bool ok0 = tid < n4;
        const bool ok1 = (tid + NT) < n4;
        if (ok0) {
            q4h_ld4(xr + 4 * tid, xa16, v0, v1, v2, v3);
            acc = q4_fma(v0, v0, q4_fma(v1, v1, q4_fma(v2, v2, q4_fma(v3, v3, acc))));
        }
        if (ok1) {
            q4h_ld4(xr + 4 * (tid + NT), xa16, v4, v5, v6, v7);
            acc = q4_fma(v4, v4, q4_fma(v5, v5, q4_fma(v6, v6, q4_fma(v7, v7, acc))));
        }
        const float ss    = q4h_block_sum256(it, red, acc);
        const float scale = 1.0f / q4_sqrtf(ss / (float) n + a.eps);
        if (ok0) {
            q4h_scale_store4(yr, ya16, wr, wa16, 4 * tid, scale, v0, v1, v2, v3);
        }
        if (ok1) {
            q4h_scale_store4(yr, ya16, wr, wa16, 4 * (tid + NT), scale, v4, v5, v6, v7);
        }
        return;
    }

    for (int i = tid; i < n4; i += NT) {
        float a0, a1, a2, a3;
        q4h_ld4(xr + 4 * i, xa16, a0, a1, a2, a3);
        acc = q4_fma(a0, a0, q4_fma(a1, a1, q4_fma(a2, a2, q4_fma(a3, a3, acc))));
    }
    const float ss    = q4h_block_sum256(it, red, acc);
    const float scale = 1.0f / q4_sqrtf(ss / (float) n + a.eps);
    for (int i = tid; i < n4; i += NT) {
        float a0, a1, a2, a3;
        q4h_ld4(xr + 4 * i, xa16, a0, a1, a2, a3);
        q4h_scale_store4(yr, ya16, wr, wa16, 4 * i, scale, a0, a1, a2, a3);
    }
}

Q4_DEV void q4h_scale_store4_bf16(float * yr, bool ya16, const float * wr, bool wa16, int e, float scale, float v0,
                                  float v1, float v2, float v3, uint16_t * x16_row) {
    float o0 = v0 * scale, o1 = v1 * scale, o2 = v2 * scale, o3 = v3 * scale;
    if (wr != nullptr) {
        float w0, w1, w2, w3;
        q4h_ld4_v2(wr + e, wa16, w0, w1, w2, w3);
        o0 = o0 * w0;
        o1 = o1 * w1;
        o2 = o2 * w2;
        o3 = o3 * w3;
    }
    q4h_st4_v2(yr + e, ya16, o0, o1, o2, o3);
    if (x16_row != nullptr) {
        const uint32_t u0 = q4_as_u32(o0), u1 = q4_as_u32(o1), u2 = q4_as_u32(o2), u3 = q4_as_u32(o3);
        const uint32_t p0 = ((u0 + 0x7fffu + ((u0 >> 16) & 1u)) >> 16) |
                            (((u1 + 0x7fffu + ((u1 >> 16) & 1u)) >> 16) << 16);
        const uint32_t p1 = ((u2 + 0x7fffu + ((u2 >> 16) & 1u)) >> 16) |
                            (((u3 + 0x7fffu + ((u3 >> 16) & 1u)) >> 16) << 16);
        uint32_t * dst = reinterpret_cast<uint32_t *>(x16_row + e);
        dst[0]         = p0;
        dst[1]         = p1;
    }
}

#if defined(Q4_GPU_HIP) && !defined(Q4_GPU_EMU)
Q4_DEV void q4h_scale_store4_bf16_only(const float * wr, bool wa16, int e, float scale, float v0, float v1, float v2,
                                       float v3, uint16_t * x16_row) {
    float o0 = v0 * scale, o1 = v1 * scale, o2 = v2 * scale, o3 = v3 * scale;
    if (wr != nullptr) {
        float w0, w1, w2, w3;
        q4h_ld4(wr + e, wa16, w0, w1, w2, w3);
        o0 = o0 * w0;
        o1 = o1 * w1;
        o2 = o2 * w2;
        o3 = o3 * w3;
    }
    const uint32_t u0 = q4_as_u32(o0), u1 = q4_as_u32(o1), u2 = q4_as_u32(o2), u3 = q4_as_u32(o3);
    const uint32_t p0 = ((u0 + 0x7fffu + ((u0 >> 16) & 1u)) >> 16) |
                        (((u1 + 0x7fffu + ((u1 >> 16) & 1u)) >> 16) << 16);
    const uint32_t p1 = ((u2 + 0x7fffu + ((u2 >> 16) & 1u)) >> 16) |
                        (((u3 + 0x7fffu + ((u3 >> 16) & 1u)) >> 16) << 16);
    *reinterpret_cast<uint64_t *>(x16_row + e) = (uint64_t) p0 | ((uint64_t) p1 << 32);
}

// HIP compact BF16-only prompt HC combine + RMSNorm: skips FP32 n.y write (saves 64 MB/layer at 2K), uses 64-bit
// BF16 stores, and separates per-stream reduction slots in LDS (256 B) to eliminate 3 inter-stream barriers.
template <int NT>
Q4_DEV void q4k_hc_combine_norm_bf16_only(const q4_item & it, unsigned char * lds, const q4a_hc_combine & c,
                                          const q4a_norm & n, uint16_t * x16, int32_t ldk) {
    static_assert(NT == 256, "q4k_hc_combine_norm_bf16_only: NT is 256");
    const int t = it.bx();
    if (t >= c.T) {
        return;
    }
    const int     tid  = it.tid();
    const int     E    = c.n_embd;
    const int     n4   = E >> 2;
    const float * blk  = c.blk + (int64_t) t * c.ldb;
    const bool    ba16 = ((uintptr_t) blk & 15u) == 0u;
    float *       red  = (float *) lds;
    float         b0 = 0.0f, b1 = 0.0f, b2 = 0.0f, b3 = 0.0f;
    float         b4 = 0.0f, b5 = 0.0f, b6 = 0.0f, b7 = 0.0f;
    const bool    ok0 = tid < n4;
    const bool    ok1 = (tid + NT) < n4;
    if (ok0) {
        q4h_ld4(blk + 4 * tid, ba16, b0, b1, b2, b3);
    }
    if (ok1) {
        q4h_ld4(blk + 4 * (tid + NT), ba16, b4, b5, b6, b7);
    }
    Q4_UNROLL
    for (int s = 0; s < 4; ++s) {
        const int     r    = t * 4 + s;
        const float   winj = 2.0f * q4x_sigmoid(c.inject[(int64_t) t * 4 + s]);
        float *       res  = c.res + (int64_t) t * c.ldr + (int64_t) s * E;
        const float * wr   = n.w != nullptr ? n.w + (int64_t) (r % n.w_groups) * E : nullptr;
        const bool    ra16 = ((uintptr_t) res & 15u) == 0u;
        const bool    wa16 = wr != nullptr && ((uintptr_t) wr & 15u) == 0u;
        float         v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
        float         v4 = 0.0f, v5 = 0.0f, v6 = 0.0f, v7 = 0.0f;
        float         acc = 0.0f;
        if (ok0) {
            const int e = 4 * tid;
            float     r0, r1, r2, r3;
            q4h_ld4(res + e, ra16, r0, r1, r2, r3);
            v0 = b0 * winj + r0;
            v1 = b1 * winj + r1;
            v2 = b2 * winj + r2;
            v3 = b3 * winj + r3;
            q4h_st4(res + e, ra16, v0, v1, v2, v3);
            acc = q4_fma(v0, v0, q4_fma(v1, v1, q4_fma(v2, v2, q4_fma(v3, v3, acc))));
        }
        if (ok1) {
            const int e = 4 * (tid + NT);
            float     r4, r5, r6, r7;
            q4h_ld4(res + e, ra16, r4, r5, r6, r7);
            v4 = b4 * winj + r4;
            v5 = b5 * winj + r5;
            v6 = b6 * winj + r6;
            v7 = b7 * winj + r7;
            q4h_st4(res + e, ra16, v4, v5, v6, v7);
            acc = q4_fma(v4, v4, q4_fma(v5, v5, q4_fma(v6, v6, q4_fma(v7, v7, acc))));
        }
        const float ss    = q4h_block_sum256(it, red + s * 16, acc);
        const float scale = 1.0f / q4_sqrtf(ss / (float) E + n.eps);
        uint16_t *  x16_s = x16 + (int64_t) t * ldk + (int64_t) s * E;
        if (ok0) {
            q4h_scale_store4_bf16_only(wr, wa16, 4 * tid, scale, v0, v1, v2, v3, x16_s);
        }
        if (ok1) {
            q4h_scale_store4_bf16_only(wr, wa16, 4 * (tid + NT), scale, v4, v5, v6, v7, x16_s);
        }
    }
    if (ldk > 4 * E) {
        uint16_t * row16 = x16 + (int64_t) t * ldk;
        for (int k = 4 * E + tid; k < ldk; k += NT) {
            row16[k] = 0u;
        }
    }
}

// Fallback materializer if a non-BF16 consumer ever needs FP32 B_XN after compact BF16 HC combine+norm.
template <int NT>
Q4_DEV void q4k_bf16_to_f32_rows(const q4_item & it, const uint16_t * src, int32_t lds16, float * dst, int32_t T,
                                 int32_t cols) {
    const int t = it.bx();
    if (t >= T) {
        return;
    }
    const uint16_t * sr = src + (int64_t) t * lds16;
    float *          dr = dst + (int64_t) t * cols;
    for (int k = it.tid(); k < cols; k += NT) {
        dr[k] = q4_as_f32((uint32_t) sr[k] << 16);
    }
}
#endif

template <int NT>
Q4_DEV void q4k_hc_combine_norm(const q4_item & it, unsigned char * lds, const q4a_hc_combine & c,
                                const q4a_norm & n, uint16_t * x16 = nullptr, int32_t ldk = 0,
                                bool one_wg_per_tok = false) {
    static_assert(NT == 256, "q4k_hc_combine_norm: NT is 256");
    const int tid = it.tid();
    const int E   = c.n_embd;
    const int n4  = E >> 2;
    if (one_wg_per_tok && c.hc == 4 && c.T > 8) {
        // Prompt path: 1 CTA per token reads blk[t] ONCE into registers and loops across all 4 streams (saves 3x blk HBM reads).
        const int t = it.bx();
        if (t >= c.T) {
            return;
        }
        const float * blk  = c.blk + (int64_t) t * c.ldb;
        const bool    ba16 = ((uintptr_t) blk & 15u) == 0u;
        float *       red  = (float *) lds;
        float         b0 = 0.0f, b1 = 0.0f, b2 = 0.0f, b3 = 0.0f;
        float         b4 = 0.0f, b5 = 0.0f, b6 = 0.0f, b7 = 0.0f;
        const bool    ok0 = tid < n4;
        const bool    ok1 = (tid + NT) < n4;
        if (ok0) {
            q4h_ld4(blk + 4 * tid, ba16, b0, b1, b2, b3);
        }
        if (ok1) {
            q4h_ld4(blk + 4 * (tid + NT), ba16, b4, b5, b6, b7);
        }
        Q4_UNROLL
        for (int s = 0; s < 4; ++s) {
            const int     r    = t * 4 + s;
            const float   winj = 2.0f * q4x_sigmoid(c.inject[(int64_t) t * 4 + s]);
            float *       res  = c.res + (int64_t) t * c.ldr + (int64_t) s * E;
            float *       yr   = n.y + (int64_t) r * n.ldy;
            const float * wr   = n.w != nullptr ? n.w + (int64_t) (r % n.w_groups) * E : nullptr;
            const bool    ra16 = ((uintptr_t) res & 15u) == 0u;
            const bool    ya16 = ((uintptr_t) yr & 15u) == 0u;
            const bool    wa16 = wr != nullptr && ((uintptr_t) wr & 15u) == 0u;
            float         v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
            float         v4 = 0.0f, v5 = 0.0f, v6 = 0.0f, v7 = 0.0f;
            float         acc = 0.0f;
            if (ok0) {
                const int e = 4 * tid;
                float     r0, r1, r2, r3;
                q4h_ld4(res + e, ra16, r0, r1, r2, r3);
                v0 = b0 * winj + r0;
                v1 = b1 * winj + r1;
                v2 = b2 * winj + r2;
                v3 = b3 * winj + r3;
                q4h_st4(res + e, ra16, v0, v1, v2, v3);
                acc = q4_fma(v0, v0, q4_fma(v1, v1, q4_fma(v2, v2, q4_fma(v3, v3, acc))));
            }
            if (ok1) {
                const int e = 4 * (tid + NT);
                float     r4, r5, r6, r7;
                q4h_ld4(res + e, ra16, r4, r5, r6, r7);
                v4 = b4 * winj + r4;
                v5 = b5 * winj + r5;
                v6 = b6 * winj + r6;
                v7 = b7 * winj + r7;
                q4h_st4(res + e, ra16, v4, v5, v6, v7);
                acc = q4_fma(v4, v4, q4_fma(v5, v5, q4_fma(v6, v6, q4_fma(v7, v7, acc))));
            }
            const float ss    = q4h_block_sum256(it, red, acc);
            const float scale = 1.0f / q4_sqrtf(ss / (float) E + n.eps);
            uint16_t * x16_s = x16 != nullptr ? (x16 + (int64_t) t * ldk + (int64_t) s * E) : nullptr;
            if (ok0) {
                q4h_scale_store4_bf16(yr, ya16, wr, wa16, 4 * tid, scale, v0, v1, v2, v3, x16_s);
            }
            if (ok1) {
                q4h_scale_store4_bf16(yr, ya16, wr, wa16, 4 * (tid + NT), scale, v4, v5, v6, v7, x16_s);
            }
            if (s < 3) {
                q4_sync(it);
            }
        }
        if (x16 != nullptr && ldk > 4 * E) {
            uint16_t * row16 = x16 + (int64_t) t * ldk;
            for (int k = 4 * E + tid; k < ldk; k += NT) {
                row16[k] = 0u;
            }
        }
        return;
    }
    const int r = it.bx();
    if (r >= n.rows) {
        return;
    }
    const int     t    = r / c.hc;
    const int     s    = r - t * c.hc;
    const float   winj = 2.0f * q4x_sigmoid(c.inject[(int64_t) t * c.hc + s]);
    float *       res  = c.res + (int64_t) t * c.ldr + (int64_t) s * E;
    const float * blk  = c.blk + (int64_t) t * c.ldb;
    float *       yr   = n.y + (int64_t) r * n.ldy;
    const float * wr   = n.w != nullptr ? n.w + (int64_t) (r % n.w_groups) * E : nullptr;
    const bool    ra16 = ((uintptr_t) res & 15u) == 0u;
    const bool    ba16 = ((uintptr_t) blk & 15u) == 0u;
    const bool    ya16 = ((uintptr_t) yr & 15u) == 0u;
    const bool    wa16 = wr != nullptr && ((uintptr_t) wr & 15u) == 0u;
    float *       red  = (float *) lds;

    float      v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
    float      v4 = 0.0f, v5 = 0.0f, v6 = 0.0f, v7 = 0.0f;
    float      acc = 0.0f;
    const bool ok0 = tid < n4;
    const bool ok1 = (tid + NT) < n4;
    if (ok0) {
        const int e = 4 * tid;
        float     r0, r1, r2, r3, b0, b1, b2, b3;
        q4h_ld4(res + e, ra16, r0, r1, r2, r3);
        q4h_ld4(blk + e, ba16, b0, b1, b2, b3);
        v0 = b0 * winj + r0;
        v1 = b1 * winj + r1;
        v2 = b2 * winj + r2;
        v3 = b3 * winj + r3;
        q4h_st4(res + e, ra16, v0, v1, v2, v3);
        acc = q4_fma(v0, v0, q4_fma(v1, v1, q4_fma(v2, v2, q4_fma(v3, v3, acc))));
    }
    if (ok1) {
        const int e = 4 * (tid + NT);
        float     r4, r5, r6, r7, b4, b5, b6, b7;
        q4h_ld4(res + e, ra16, r4, r5, r6, r7);
        q4h_ld4(blk + e, ba16, b4, b5, b6, b7);
        v4 = b4 * winj + r4;
        v5 = b5 * winj + r5;
        v6 = b6 * winj + r6;
        v7 = b7 * winj + r7;
        q4h_st4(res + e, ra16, v4, v5, v6, v7);
        acc = q4_fma(v4, v4, q4_fma(v5, v5, q4_fma(v6, v6, q4_fma(v7, v7, acc))));
    }
    const float ss    = q4h_block_sum256(it, red, acc);
    const float scale = 1.0f / q4_sqrtf(ss / (float) E + n.eps);
    if (ok0) {
        q4h_scale_store4(yr, ya16, wr, wa16, 4 * tid, scale, v0, v1, v2, v3);
    }
    if (ok1) {
        q4h_scale_store4(yr, ya16, wr, wa16, 4 * (tid + NT), scale, v4, v5, v6, v7);
    }
}

// Rebuilt (KERNELS2) fast RMSNorm using 16-byte vector loads/stores; GGUF uses v1.2.8 q4k_norm_fast.
template <int NT>
Q4_DEV void q4k_norm_fast_v2(const q4_item & it, unsigned char * lds, const q4a_norm & a) {
    static_assert(NT == 256, "q4k_norm_fast_v2: NT is 256");
    const int r = it.bx();
    if (r >= a.rows) {
        return;
    }
    const int     tid  = it.tid();
    const int     n    = a.n;
    const int     n4   = n >> 2;
    const float * xr   = a.x + (int64_t) r * a.ldx;
    float *       yr   = a.y + (int64_t) r * a.ldy;
    const float * wr   = a.w != nullptr ? a.w + (int64_t) (r % a.w_groups) * n : nullptr;
    const bool    xa16 = ((uintptr_t) xr & 15u) == 0u;
    const bool    ya16 = ((uintptr_t) yr & 15u) == 0u;
    const bool    wa16 = wr != nullptr && ((uintptr_t) wr & 15u) == 0u;
    float *       red  = (float *) lds;
    float         acc  = 0.0f;

    if (n4 <= 2 * NT) {
        float      v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
        float      v4 = 0.0f, v5 = 0.0f, v6 = 0.0f, v7 = 0.0f;
        const bool ok0 = tid < n4;
        const bool ok1 = (tid + NT) < n4;
        if (ok0) {
            q4h_ld4_v2(xr + 4 * tid, xa16, v0, v1, v2, v3);
            acc = q4_fma(v0, v0, q4_fma(v1, v1, q4_fma(v2, v2, q4_fma(v3, v3, acc))));
        }
        if (ok1) {
            q4h_ld4_v2(xr + 4 * (tid + NT), xa16, v4, v5, v6, v7);
            acc = q4_fma(v4, v4, q4_fma(v5, v5, q4_fma(v6, v6, q4_fma(v7, v7, acc))));
        }
        const float ss    = q4h_block_sum256(it, red, acc);
        const float scale = 1.0f / q4_sqrtf(ss / (float) n + a.eps);
        if (ok0) {
            q4h_scale_store4_v2(yr, ya16, wr, wa16, 4 * tid, scale, v0, v1, v2, v3);
        }
        if (ok1) {
            q4h_scale_store4_v2(yr, ya16, wr, wa16, 4 * (tid + NT), scale, v4, v5, v6, v7);
        }
        return;
    }

    for (int i = tid; i < n4; i += NT) {
        float a0, a1, a2, a3;
        q4h_ld4_v2(xr + 4 * i, xa16, a0, a1, a2, a3);
        acc = q4_fma(a0, a0, q4_fma(a1, a1, q4_fma(a2, a2, q4_fma(a3, a3, acc))));
    }
    const float ss    = q4h_block_sum256(it, red, acc);
    const float scale = 1.0f / q4_sqrtf(ss / (float) n + a.eps);
    for (int i = tid; i < n4; i += NT) {
        float a0, a1, a2, a3;
        q4h_ld4_v2(xr + 4 * i, xa16, a0, a1, a2, a3);
        q4h_scale_store4_v2(yr, ya16, wr, wa16, 4 * i, scale, a0, a1, a2, a3);
    }
}

Q4_DEV float q4h_finite_f32(float v) {
    const uint32_t u = q4_as_u32(v);
    return ((u & 0x7f800000u) == 0x7f800000u) ? 0.0f : v;
}

Q4_DEV float q4h_abs_f32(float v) {
    return q4_as_f32(q4_as_u32(v) & 0x7fffffffu);
}

Q4_DEV int32_t q4h_quant_rne_i8(float v) {
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
    float q = rintf(v);
#else
    float q = std::nearbyintf(v);
#endif
    if (q > 127.0f) {
        q = 127.0f;
    } else if (q < -127.0f) {
        q = -127.0f;
    }
    return (int32_t) q;
}

Q4_DEV uint32_t q4h_pack4_i8(float v0, float v1, float v2, float v3, float inv) {
    const uint32_t b0 = (uint32_t) (uint8_t) (int8_t) q4h_quant_rne_i8(v0 * inv);
    const uint32_t b1 = (uint32_t) (uint8_t) (int8_t) q4h_quant_rne_i8(v1 * inv);
    const uint32_t b2 = (uint32_t) (uint8_t) (int8_t) q4h_quant_rne_i8(v2 * inv);
    const uint32_t b3 = (uint32_t) (uint8_t) (int8_t) q4h_quant_rne_i8(v3 * inv);
    return b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
}

// Rebuilt (KERNELS2) fused HC combine + RMSNorm using 16-byte vector loads/stores; GGUF uses v1.2.8 q4k_hc_combine_norm.
Q4_DEV void q4h_ld4_res16(const uint16_t * p, int32_t fmt, float & v0, float & v1, float & v2, float & v3) {
#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU)
    uint32_t w0, w1;
    asm volatile("ld.global.cs.v2.u32 {%0,%1}, [%2];" : "=r"(w0), "=r"(w1) : "l"(p));
    if (fmt == 1) {
        v0 = q4_bf16_to_f32((uint16_t) (w0 & 0xffffu));
        v1 = q4_bf16_to_f32((uint16_t) (w0 >> 16));
        v2 = q4_bf16_to_f32((uint16_t) (w1 & 0xffffu));
        v3 = q4_bf16_to_f32((uint16_t) (w1 >> 16));
    } else {
        v0 = q4_f16_to_f32((uint16_t) (w0 & 0xffffu));
        v1 = q4_f16_to_f32((uint16_t) (w0 >> 16));
        v2 = q4_f16_to_f32((uint16_t) (w1 & 0xffffu));
        v3 = q4_f16_to_f32((uint16_t) (w1 >> 16));
    }
#else
    if (fmt == 1) {
        v0 = q4_bf16_to_f32(p[0]); v1 = q4_bf16_to_f32(p[1]); v2 = q4_bf16_to_f32(p[2]); v3 = q4_bf16_to_f32(p[3]);
    } else {
        v0 = q4_f16_to_f32(p[0]); v1 = q4_f16_to_f32(p[1]); v2 = q4_f16_to_f32(p[2]); v3 = q4_f16_to_f32(p[3]);
    }
#endif
}

Q4_DEV void q4h_st4_res16(uint16_t * p, int32_t fmt, float v0, float v1, float v2, float v3) {
#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU)
    uint32_t w0, w1;
    if (fmt == 1) {
        w0 = (uint32_t) q4_f32_to_bf16(v0) | ((uint32_t) q4_f32_to_bf16(v1) << 16);
        w1 = (uint32_t) q4_f32_to_bf16(v2) | ((uint32_t) q4_f32_to_bf16(v3) << 16);
    } else {
        const float c0 = q4_max(-65504.0f, q4_min(65504.0f, v0));
        const float c1 = q4_max(-65504.0f, q4_min(65504.0f, v1));
        const float c2 = q4_max(-65504.0f, q4_min(65504.0f, v2));
        const float c3 = q4_max(-65504.0f, q4_min(65504.0f, v3));
        w0 = (uint32_t) q4_f32_to_f16(c0) | ((uint32_t) q4_f32_to_f16(c1) << 16);
        w1 = (uint32_t) q4_f32_to_f16(c2) | ((uint32_t) q4_f32_to_f16(c3) << 16);
    }
    asm volatile("st.global.cs.v2.u32 [%0], {%1,%2};" :: "l"(p), "r"(w0), "r"(w1) : "memory");
#else
    if (fmt == 1) {
        p[0] = q4_f32_to_bf16(v0); p[1] = q4_f32_to_bf16(v1); p[2] = q4_f32_to_bf16(v2); p[3] = q4_f32_to_bf16(v3);
    } else {
        p[0] = q4_f32_to_f16(q4_max(-65504.0f, q4_min(65504.0f, v0)));
        p[1] = q4_f32_to_f16(q4_max(-65504.0f, q4_min(65504.0f, v1)));
        p[2] = q4_f32_to_f16(q4_max(-65504.0f, q4_min(65504.0f, v2)));
        p[3] = q4_f32_to_f16(q4_max(-65504.0f, q4_min(65504.0f, v3)));
    }
#endif
}

template <int NT>
Q4_DEV void q4k_hc_combine_norm_v2(const q4_item & it, unsigned char * lds, const q4a_hc_combine & c,
                                   const q4a_norm & n, uint16_t * x16 = nullptr, int32_t ldk = 0,
                                   bool skip_xn = false, int32_t res_in_fmt = 0, int32_t res_out_fmt = 0,
                                   bool blk_bf16 = false) {
    static_assert(NT == 256, "q4k_hc_combine_norm_v2: NT is 256");
    const int tid = it.tid();
    const int E   = c.n_embd;
    const int n4  = E >> 2;
#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU)
    // On CUDA prefill (hc == 4, T > 8, ldk > 0, x16 holds uint8_t* xq): 1 CTA per token reads blk ONCE into
    // registers (4x less blk DRAM traffic), uses 4 separate 16-float reduction slots in LDS (zero inter-stream
    // barriers), fuses T_I8G128 quantisation in registers, and when skip_xn is true stores only rstd[t*4+s]
    // into n.y[0..4*T-1] instead of writing the full 4*E FP32 B_XN tensor (recomputed 0-ULP identically in hc_mix4).
    if (c.hc == 4 && c.T > 8 && x16 != nullptr && ldk > 0) {
        const int t = it.bx();
        if (t >= c.T) {
            return;
        }
        const float * blk  = c.blk + (int64_t) t * c.ldb;
        const bool    ba16 = ((uintptr_t) blk & 15u) == 0u;
        float *       red  = (float *) lds;
        float         b0 = 0.0f, b1 = 0.0f, b2 = 0.0f, b3 = 0.0f;
        float         b4 = 0.0f, b5 = 0.0f, b6 = 0.0f, b7 = 0.0f;
        const bool    ok0    = tid < n4;
        const bool    ok1    = (tid + NT) < n4;
        const int     wid    = tid >> 5;
        const int     lane32 = tid & 31;
        const int     ng_s   = E >> 7;
        const int     n_tot  = 4 * E;
        uint8_t *     xq_row = reinterpret_cast<uint8_t *>(x16) + (uint64_t) t * (uint64_t) ldk;
        if (blk_bf16) {
            const uint16_t * const blk16 = reinterpret_cast<const uint16_t *>(c.blk) + (int64_t) t * c.ldb;
            if (ok0) {
                q4h_ld4_res16(blk16 + 4 * tid, 1, b0, b1, b2, b3);
            }
            if (ok1) {
                q4h_ld4_res16(blk16 + 4 * (tid + NT), 1, b4, b5, b6, b7);
            }
        } else {
            if (ok0) {
                q4h_ld4_v2(blk + 4 * tid, ba16, b0, b1, b2, b3);
            }
            if (ok1) {
                q4h_ld4_v2(blk + 4 * (tid + NT), ba16, b4, b5, b6, b7);
            }
        }
        Q4_UNROLL
        for (int s = 0; s < 4; ++s) {
            const int     r    = t * 4 + s;
            const float   winj = 2.0f * q4x_sigmoid(c.inject[(int64_t) t * 4 + s]);
            float *       res  = c.res + (int64_t) t * c.ldr + (int64_t) s * E;
            uint16_t *    r16  = reinterpret_cast<uint16_t *>(c.res + (int64_t) t * c.ldr) + (int64_t) s * E;
            float *       yr   = n.y + (int64_t) r * n.ldy;
            const float * wr   = n.w != nullptr ? n.w + (int64_t) (r % n.w_groups) * E : nullptr;
            const bool    ra16 = ((uintptr_t) res & 15u) == 0u;
            const bool    ya16 = ((uintptr_t) yr & 15u) == 0u;
            const bool    wa16 = wr != nullptr && ((uintptr_t) wr & 15u) == 0u;
            float         v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
            float         v4 = 0.0f, v5 = 0.0f, v6 = 0.0f, v7 = 0.0f;
            float         acc = 0.0f;
            if (ok0) {
                const int e = 4 * tid;
                float     r0, r1, r2, r3;
                if (res_in_fmt > 0) {
                    q4h_ld4_res16(r16 + e, res_in_fmt, r0, r1, r2, r3);
                } else {
                    q4h_ld4_v2(res + e, ra16, r0, r1, r2, r3);
                }
                v0 = b0 * winj + r0;
                v1 = b1 * winj + r1;
                v2 = b2 * winj + r2;
                v3 = b3 * winj + r3;
                acc = q4_fma(v0, v0, q4_fma(v1, v1, q4_fma(v2, v2, q4_fma(v3, v3, acc))));
            }
            if (ok1) {
                const int e = 4 * (tid + NT);
                float     r4, r5, r6, r7;
                if (res_in_fmt > 0) {
                    q4h_ld4_res16(r16 + e, res_in_fmt, r4, r5, r6, r7);
                } else {
                    q4h_ld4_v2(res + e, ra16, r4, r5, r6, r7);
                }
                v4 = b4 * winj + r4;
                v5 = b5 * winj + r5;
                v6 = b6 * winj + r6;
                v7 = b7 * winj + r7;
                acc = q4_fma(v4, v4, q4_fma(v5, v5, q4_fma(v6, v6, q4_fma(v7, v7, acc))));
            }
            if (res_in_fmt == 0 && res_out_fmt > 0 && s == 0) {
                q4_sync(it);
            }
            if (ok0) {
                const int e = 4 * tid;
                if (res_out_fmt > 0) {
                    q4h_st4_res16(r16 + e, res_out_fmt, v0, v1, v2, v3);
                } else {
                    q4h_st4_v2(res + e, ra16, v0, v1, v2, v3);
                }
            }
            if (ok1) {
                const int e = 4 * (tid + NT);
                if (res_out_fmt > 0) {
                    q4h_st4_res16(r16 + e, res_out_fmt, v4, v5, v6, v7);
                } else {
                    q4h_st4_v2(res + e, ra16, v4, v5, v6, v7);
                }
            }
            const float ss    = q4h_block_sum256(it, red + s * 16, acc);
            const float scale = 1.0f / q4_sqrtf(ss / (float) E + n.eps);
            if (skip_xn && tid == 0) {
                n.y[(int64_t) t * 4 + s] = scale;
            }
            auto emit4 = [&](int e_off, int g_idx, float a0, float a1, float a2, float a3) {
                float o0 = a0 * scale, o1 = a1 * scale, o2 = a2 * scale, o3 = a3 * scale;
                if (wr != nullptr) {
                    float w0, w1, w2, w3;
                    q4h_ld4_v2(wr + e_off, wa16, w0, w1, w2, w3);
                    o0 = o0 * w0; o1 = o1 * w1; o2 = o2 * w2; o3 = o3 * w3;
                }
                if (!skip_xn) {
                    q4h_st4_v2(yr + e_off, ya16, o0, o1, o2, o3);
                }
                const float f0 = q4h_finite_f32(o0);
                const float f1 = q4h_finite_f32(o1);
                const float f2 = q4h_finite_f32(o2);
                const float f3 = q4h_finite_f32(o3);
                float       mx = q4_max(q4_max(q4h_abs_f32(f0), q4h_abs_f32(f1)), q4_max(q4h_abs_f32(f2), q4h_abs_f32(f3)));
                Q4_UNROLL for (int sh = 16; sh >= 1; sh >>= 1) {
                    mx = q4_max(mx, q4_shfl_xor(it, mx, sh));
                }
                const float sc  = mx / 127.0f;
                const float inv = mx > 0.0f ? (127.0f / mx) : 0.0f;
                reinterpret_cast<uint32_t *>(xq_row)[g_idx * 32 + lane32] = q4h_pack4_i8(f0, f1, f2, f3, inv);
                if (lane32 == 0) {
                    reinterpret_cast<float *>(xq_row + n_tot)[g_idx] = sc;
                }
            };
            if (ok0) {
                emit4(4 * tid, s * ng_s + wid, v0, v1, v2, v3);
            }
            if (ok1) {
                emit4(4 * (tid + NT), s * ng_s + wid + 8, v4, v5, v6, v7);
            }
        }
        return;
    }
#endif
#if !defined(Q4_GPU_CUDA) || defined(Q4_GPU_EMU)
    (void) skip_xn;
    (void) blk_bf16;
    if (c.hc == 4 && c.T > 8) {
        const int t = it.bx();
        if (t >= c.T) {
            return;
        }
        const float * blk  = c.blk + (int64_t) t * c.ldb;
        const bool    ba16 = ((uintptr_t) blk & 15u) == 0u;
        float *       red  = (float *) lds;
        float         b0 = 0.0f, b1 = 0.0f, b2 = 0.0f, b3 = 0.0f;
        float         b4 = 0.0f, b5 = 0.0f, b6 = 0.0f, b7 = 0.0f;
        const bool    ok0 = tid < n4;
        const bool    ok1 = (tid + NT) < n4;
        if (ok0) {
            q4h_ld4_v2(blk + 4 * tid, ba16, b0, b1, b2, b3);
        }
        if (ok1) {
            q4h_ld4_v2(blk + 4 * (tid + NT), ba16, b4, b5, b6, b7);
        }
        Q4_UNROLL
        for (int s = 0; s < 4; ++s) {
            const int     r    = t * 4 + s;
            const float   winj = 2.0f * q4x_sigmoid(c.inject[(int64_t) t * 4 + s]);
            float *       res  = c.res + (int64_t) t * c.ldr + (int64_t) s * E;
            uint16_t *    r16  = reinterpret_cast<uint16_t *>(c.res + (int64_t) t * c.ldr) + (int64_t) s * E;
            float *       yr   = n.y + (int64_t) r * n.ldy;
            const float * wr   = n.w != nullptr ? n.w + (int64_t) (r % n.w_groups) * E : nullptr;
            const bool    ra16 = ((uintptr_t) res & 15u) == 0u;
            const bool    ya16 = ((uintptr_t) yr & 15u) == 0u;
            const bool    wa16 = wr != nullptr && ((uintptr_t) wr & 15u) == 0u;
            float         v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
            float         v4 = 0.0f, v5 = 0.0f, v6 = 0.0f, v7 = 0.0f;
            float         acc = 0.0f;
            if (ok0) {
                const int e = 4 * tid;
                float     r0, r1, r2, r3;
                if (res_in_fmt > 0) {
                    q4h_ld4_res16(r16 + e, res_in_fmt, r0, r1, r2, r3);
                } else {
                    q4h_ld4_v2(res + e, ra16, r0, r1, r2, r3);
                }
                v0 = b0 * winj + r0;
                v1 = b1 * winj + r1;
                v2 = b2 * winj + r2;
                v3 = b3 * winj + r3;
                acc = q4_fma(v0, v0, q4_fma(v1, v1, q4_fma(v2, v2, q4_fma(v3, v3, acc))));
            }
            if (ok1) {
                const int e = 4 * (tid + NT);
                float     r4, r5, r6, r7;
                if (res_in_fmt > 0) {
                    q4h_ld4_res16(r16 + e, res_in_fmt, r4, r5, r6, r7);
                } else {
                    q4h_ld4_v2(res + e, ra16, r4, r5, r6, r7);
                }
                v4 = b4 * winj + r4;
                v5 = b5 * winj + r5;
                v6 = b6 * winj + r6;
                v7 = b7 * winj + r7;
                acc = q4_fma(v4, v4, q4_fma(v5, v5, q4_fma(v6, v6, q4_fma(v7, v7, acc))));
            }
            if (res_in_fmt == 0 && res_out_fmt > 0 && s == 0) {
                q4_sync(it);
            }
            if (ok0) {
                const int e = 4 * tid;
                if (res_out_fmt > 0) {
                    q4h_st4_res16(r16 + e, res_out_fmt, v0, v1, v2, v3);
                } else {
                    q4h_st4_v2(res + e, ra16, v0, v1, v2, v3);
                }
            }
            if (ok1) {
                const int e = 4 * (tid + NT);
                if (res_out_fmt > 0) {
                    q4h_st4_res16(r16 + e, res_out_fmt, v4, v5, v6, v7);
                } else {
                    q4h_st4_v2(res + e, ra16, v4, v5, v6, v7);
                }
            }
            const float ss    = q4h_block_sum256(it, red, acc);
            const float scale = 1.0f / q4_sqrtf(ss / (float) E + n.eps);
            uint16_t * x16_s = x16 != nullptr ? (x16 + (int64_t) t * ldk + (int64_t) s * E) : nullptr;
            if (ok0) {
                q4h_scale_store4_bf16(yr, ya16, wr, wa16, 4 * tid, scale, v0, v1, v2, v3, x16_s);
            }
            if (ok1) {
                q4h_scale_store4_bf16(yr, ya16, wr, wa16, 4 * (tid + NT), scale, v4, v5, v6, v7, x16_s);
            }
            if (s < 3) {
                q4_sync(it);
            }
        }
        if (x16 != nullptr && ldk > 4 * E) {
            uint16_t * row16 = x16 + (int64_t) t * ldk;
            for (int k = 4 * E + tid; k < ldk; k += NT) {
                row16[k] = 0u;
            }
        }
        return;
    }
#endif
    const int r = it.bx();
    if (r >= n.rows) {
        return;
    }
    const int     t    = r / c.hc;
    const int     s    = r - t * c.hc;
    const float   winj = 2.0f * q4x_sigmoid(c.inject[(int64_t) t * c.hc + s]);
    float *       res  = c.res + (int64_t) t * c.ldr + (int64_t) s * E;
    const float * blk  = c.blk + (int64_t) t * c.ldb;
    float *       yr   = n.y + (int64_t) r * n.ldy;
    const float * wr   = n.w != nullptr ? n.w + (int64_t) (r % n.w_groups) * E : nullptr;
    const bool    ra16 = ((uintptr_t) res & 15u) == 0u;
    const bool    ba16 = ((uintptr_t) blk & 15u) == 0u;
    const bool    ya16 = ((uintptr_t) yr & 15u) == 0u;
    const bool    wa16 = wr != nullptr && ((uintptr_t) wr & 15u) == 0u;
    float *       red  = (float *) lds;

    float      v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
    float      v4 = 0.0f, v5 = 0.0f, v6 = 0.0f, v7 = 0.0f;
    float      acc = 0.0f;
    const bool ok0 = tid < n4;
    const bool ok1 = (tid + NT) < n4;
    if (ok0) {
        const int e = 4 * tid;
        float     r0, r1, r2, r3, b0, b1, b2, b3;
        q4h_ld4_v2(res + e, ra16, r0, r1, r2, r3);
        q4h_ld4_v2(blk + e, ba16, b0, b1, b2, b3);
        v0 = b0 * winj + r0;
        v1 = b1 * winj + r1;
        v2 = b2 * winj + r2;
        v3 = b3 * winj + r3;
        q4h_st4_v2(res + e, ra16, v0, v1, v2, v3);
        acc = q4_fma(v0, v0, q4_fma(v1, v1, q4_fma(v2, v2, q4_fma(v3, v3, acc))));
    }
    if (ok1) {
        const int e = 4 * (tid + NT);
        float     r4, r5, r6, r7, b4, b5, b6, b7;
        q4h_ld4_v2(res + e, ra16, r4, r5, r6, r7);
        q4h_ld4_v2(blk + e, ba16, b4, b5, b6, b7);
        v4 = b4 * winj + r4;
        v5 = b5 * winj + r5;
        v6 = b6 * winj + r6;
        v7 = b7 * winj + r7;
        q4h_st4_v2(res + e, ra16, v4, v5, v6, v7);
        acc = q4_fma(v4, v4, q4_fma(v5, v5, q4_fma(v6, v6, q4_fma(v7, v7, acc))));
    }
    const float ss    = q4h_block_sum256(it, red, acc);
    const float scale = 1.0f / q4_sqrtf(ss / (float) E + n.eps);
#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU)
    // On CUDA prefill (ldk > 0, x16 holds uint8_t* xq), fuse T_I8G128 quantisation directly in registers
    // (zero barriers, zero extra B_XN DRAM read; each warp owns exact 128-element groups).
    if (x16 != nullptr && ldk > 0) {
        const int     wid    = tid >> 5;
        const int     lane32 = tid & 31;
        const int     ng_s   = E >> 7;
        const int     n_tot  = c.hc * E;
        uint8_t *     xq_row = reinterpret_cast<uint8_t *>(x16) + (uint64_t) t * (uint64_t) ldk;
        auto emit4 = [&](int e_off, int g_idx, float a0, float a1, float a2, float a3) {
            float o0 = a0 * scale, o1 = a1 * scale, o2 = a2 * scale, o3 = a3 * scale;
            if (wr != nullptr) {
                float w0, w1, w2, w3;
                q4h_ld4_v2(wr + e_off, wa16, w0, w1, w2, w3);
                o0 = o0 * w0; o1 = o1 * w1; o2 = o2 * w2; o3 = o3 * w3;
            }
            q4h_st4_v2(yr + e_off, ya16, o0, o1, o2, o3);
            const float f0 = q4h_finite_f32(o0);
            const float f1 = q4h_finite_f32(o1);
            const float f2 = q4h_finite_f32(o2);
            const float f3 = q4h_finite_f32(o3);
            float       mx = q4_max(q4_max(q4h_abs_f32(f0), q4h_abs_f32(f1)), q4_max(q4h_abs_f32(f2), q4h_abs_f32(f3)));
            Q4_UNROLL for (int sh = 16; sh >= 1; sh >>= 1) {
                mx = q4_max(mx, q4_shfl_xor(it, mx, sh));
            }
            const float sc  = mx / 127.0f;
            const float inv = mx > 0.0f ? (127.0f / mx) : 0.0f;
            reinterpret_cast<uint32_t *>(xq_row)[g_idx * 32 + lane32] = q4h_pack4_i8(f0, f1, f2, f3, inv);
            if (lane32 == 0) {
                reinterpret_cast<float *>(xq_row + n_tot)[g_idx] = sc;
            }
        };
        if (ok0) {
            emit4(4 * tid, s * ng_s + wid, v0, v1, v2, v3);
        }
        if (ok1) {
            emit4(4 * (tid + NT), s * ng_s + wid + 8, v4, v5, v6, v7);
        }
        return;
    }
#endif
    if (ok0) {
        q4h_scale_store4_v2(yr, ya16, wr, wa16, 4 * tid, scale, v0, v1, v2, v3);
    }
    if (ok1) {
        q4h_scale_store4_v2(yr, ya16, wr, wa16, 4 * (tid + NT), scale, v4, v5, v6, v7);
    }
}

#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU)
// Fused BF16 MoE expert combine + shared-expert add + 4-stream HC combine + RMSNorm + T_I8G128 quantisation
// (0-ULP bit-exact to q4fb_moe_comb_vec4<true> + q4k_hc_combine_norm_v2; eliminates B_BLK round-trip and B_XN write).
template <int NT>
Q4_DEV void q4k_moe_comb_hc_norm_v2(const q4_item & it, unsigned char * lds, const q4a_fb & comb,
                                    const q4a_hc_combine & c, const q4a_norm & n, uint16_t * x16, int32_t ldk,
                                    bool skip_xn, int32_t res_in_fmt = 0, int32_t res_out_fmt = 0) {
    static_assert(NT == 256, "q4k_moe_comb_hc_norm_v2: NT is 256");
    const int t = it.bx();
    if (t >= c.T) {
        return;
    }
    const int  tid    = it.tid();
    const int  E      = c.n_embd;
    const int  n4     = E >> 2;
    const bool ok0    = tid < n4;
    const bool ok1    = (tid + NT) < n4;
    const int  e0     = tid << 2;
    const int  e1     = (tid + NT) << 2;
    const int  wid    = tid >> 5;
    const int  lane32 = tid & 31;
    const int  ng_s   = E >> 7;
    const int  n_tot  = 4 * E;
    float *    red    = (float *) lds;
    uint8_t *  xq_row = (x16 != nullptr && ldk > 0) ? (reinterpret_cast<uint8_t *>(x16) + (uint64_t) t * (uint64_t) ldk) : nullptr;

    float b0 = 0.0f, b1 = 0.0f, b2 = 0.0f, b3 = 0.0f;
    float b4 = 0.0f, b5 = 0.0f, b6 = 0.0f, b7 = 0.0f;
    const uint16_t * const a16 = reinterpret_cast<const uint16_t *>(comb.a);
    for (int32_t j = 0; j < comb.k_il; ++j) {
        const float            w    = comb.wts[(int64_t) t * comb.lwt + j];
        const int32_t          slot = t * comb.k0 + j;
        const int32_t          row  = (comb.idx != nullptr) ? comb.idx[slot] : slot;
        const uint16_t * const base = a16 + (int64_t) row * E;
        if (ok0) {
            const uint2 u  = *reinterpret_cast<const uint2 *>(base + e0);
            const float v0 = q4_bf16_to_f32((uint16_t) (u.x & 0xFFFFu)) * w;
            const float v1 = q4_bf16_to_f32((uint16_t) (u.x >> 16)) * w;
            const float v2 = q4_bf16_to_f32((uint16_t) (u.y & 0xFFFFu)) * w;
            const float v3 = q4_bf16_to_f32((uint16_t) (u.y >> 16)) * w;
            b0 = (j == 0) ? v0 : (b0 + v0);
            b1 = (j == 0) ? v1 : (b1 + v1);
            b2 = (j == 0) ? v2 : (b2 + v2);
            b3 = (j == 0) ? v3 : (b3 + v3);
        }
        if (ok1) {
            const uint2 u  = *reinterpret_cast<const uint2 *>(base + e1);
            const float v4 = q4_bf16_to_f32((uint16_t) (u.x & 0xFFFFu)) * w;
            const float v5 = q4_bf16_to_f32((uint16_t) (u.x >> 16)) * w;
            const float v6 = q4_bf16_to_f32((uint16_t) (u.y & 0xFFFFu)) * w;
            const float v7 = q4_bf16_to_f32((uint16_t) (u.y >> 16)) * w;
            b4 = (j == 0) ? v4 : (b4 + v4);
            b5 = (j == 0) ? v5 : (b5 + v5);
            b6 = (j == 0) ? v6 : (b6 + v6);
            b7 = (j == 0) ? v7 : (b7 + v7);
        }
    }
    const float * const sh = comb.b + (int64_t) t * E;
    if (ok0) {
        const float4 sv = *reinterpret_cast<const float4 *>(sh + e0);
        b0 = b0 + sv.x; b1 = b1 + sv.y; b2 = b2 + sv.z; b3 = b3 + sv.w;
    }
    if (ok1) {
        const float4 sv = *reinterpret_cast<const float4 *>(sh + e1);
        b4 = b4 + sv.x; b5 = b5 + sv.y; b6 = b6 + sv.z; b7 = b7 + sv.w;
    }

    Q4_UNROLL
    for (int s = 0; s < 4; ++s) {
        const int     r    = t * 4 + s;
        const float   winj = 2.0f * q4x_sigmoid(c.inject[(int64_t) t * 4 + s]);
        float *       res  = c.res + (int64_t) t * c.ldr + (int64_t) s * E;
        uint16_t *    r16  = reinterpret_cast<uint16_t *>(c.res + (int64_t) t * c.ldr) + (int64_t) s * E;
        float *       yr   = n.y + (int64_t) r * n.ldy;
        const float * wr   = n.w != nullptr ? n.w + (int64_t) (r % n.w_groups) * E : nullptr;
        const bool    ra16 = ((uintptr_t) res & 15u) == 0u;
        const bool    ya16 = ((uintptr_t) yr & 15u) == 0u;
        const bool    wa16 = wr != nullptr && ((uintptr_t) wr & 15u) == 0u;
        float         v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
        float         v4 = 0.0f, v5 = 0.0f, v6 = 0.0f, v7 = 0.0f;
        float         acc = 0.0f;
        if (ok0) {
            float r0, r1, r2, r3;
            if (res_in_fmt > 0) {
                q4h_ld4_res16(r16 + e0, res_in_fmt, r0, r1, r2, r3);
            } else {
                q4h_ld4_v2(res + e0, ra16, r0, r1, r2, r3);
            }
            v0 = b0 * winj + r0;
            v1 = b1 * winj + r1;
            v2 = b2 * winj + r2;
            v3 = b3 * winj + r3;
            acc = q4_fma(v0, v0, q4_fma(v1, v1, q4_fma(v2, v2, q4_fma(v3, v3, acc))));
        }
        if (ok1) {
            float r4, r5, r6, r7;
            if (res_in_fmt > 0) {
                q4h_ld4_res16(r16 + e1, res_in_fmt, r4, r5, r6, r7);
            } else {
                q4h_ld4_v2(res + e1, ra16, r4, r5, r6, r7);
            }
            v4 = b4 * winj + r4;
            v5 = b5 * winj + r5;
            v6 = b6 * winj + r6;
            v7 = b7 * winj + r7;
            acc = q4_fma(v4, v4, q4_fma(v5, v5, q4_fma(v6, v6, q4_fma(v7, v7, acc))));
        }
        if (res_in_fmt == 0 && res_out_fmt > 0 && s == 0) {
            q4_sync(it);
        }
        if (ok0) {
            if (res_out_fmt > 0) {
                q4h_st4_res16(r16 + e0, res_out_fmt, v0, v1, v2, v3);
            } else {
                q4h_st4_v2(res + e0, ra16, v0, v1, v2, v3);
            }
        }
        if (ok1) {
            if (res_out_fmt > 0) {
                q4h_st4_res16(r16 + e1, res_out_fmt, v4, v5, v6, v7);
            } else {
                q4h_st4_v2(res + e1, ra16, v4, v5, v6, v7);
            }
        }
        const float ss    = q4h_block_sum256(it, red + s * 16, acc);
        const float scale = 1.0f / q4_sqrtf(ss / (float) E + n.eps);
        if (skip_xn && tid == 0) {
            n.y[(int64_t) t * 4 + s] = scale;
        }
        auto emit4 = [&](int e_off, int g_idx, float a0, float a1, float a2, float a3) {
            float o0 = a0 * scale, o1 = a1 * scale, o2 = a2 * scale, o3 = a3 * scale;
            if (wr != nullptr) {
                float w0, w1, w2, w3;
                q4h_ld4_v2(wr + e_off, wa16, w0, w1, w2, w3);
                o0 = o0 * w0; o1 = o1 * w1; o2 = o2 * w2; o3 = o3 * w3;
            }
            if (!skip_xn) {
                q4h_st4_v2(yr + e_off, ya16, o0, o1, o2, o3);
            }
            if (xq_row != nullptr) {
                const float f0 = q4h_finite_f32(o0);
                const float f1 = q4h_finite_f32(o1);
                const float f2 = q4h_finite_f32(o2);
                const float f3 = q4h_finite_f32(o3);
                float       mx = q4_max(q4_max(q4h_abs_f32(f0), q4h_abs_f32(f1)), q4_max(q4h_abs_f32(f2), q4h_abs_f32(f3)));
                Q4_UNROLL for (int sh = 16; sh >= 1; sh >>= 1) {
                    mx = q4_max(mx, q4_shfl_xor(it, mx, sh));
                }
                const float sc  = mx / 127.0f;
                const float inv = mx > 0.0f ? (127.0f / mx) : 0.0f;
                reinterpret_cast<uint32_t *>(xq_row)[g_idx * 32 + lane32] = q4h_pack4_i8(f0, f1, f2, f3, inv);
                if (lane32 == 0) {
                    reinterpret_cast<float *>(xq_row + n_tot)[g_idx] = sc;
                }
            }
        };
        if (ok0) {
            emit4(e0, s * ng_s + wid, v0, v1, v2, v3);
        }
        if (ok1) {
            emit4(e1, s * ng_s + wid + 8, v4, v5, v6, v7);
        }
    }
}

template <int NT>
Q4_DEV void q4k_res16_to_f32(const q4_item & it, float * res, int32_t ldr, int32_t T, int32_t E, int32_t hc,
                             int32_t in_fmt) {
    static_assert(NT == 256, "q4k_res16_to_f32: NT is 256");
    const int32_t t = it.bx();
    if (t >= T) {
        return;
    }
    const int32_t    tid = it.tid();
    const int32_t    n4  = E >> 2;
    const bool       ok0 = tid < n4;
    const bool       ok1 = (tid + NT) < n4;
    const int32_t    e0  = tid << 2;
    const int32_t    e1  = (tid + NT) << 2;
    float *          r32 = res + (int64_t) t * ldr;
    const uint16_t * r16 = reinterpret_cast<const uint16_t *>(r32);
    for (int32_t s = hc - 1; s >= 0; --s) {
        float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
        float v4 = 0.0f, v5 = 0.0f, v6 = 0.0f, v7 = 0.0f;
        const uint16_t * sp = r16 + (int64_t) s * E;
        if (ok0) {
            q4h_ld4_res16(sp + e0, in_fmt, v0, v1, v2, v3);
        }
        if (ok1) {
            q4h_ld4_res16(sp + e1, in_fmt, v4, v5, v6, v7);
        }
        q4_sync(it);
        float * dp = r32 + (int64_t) s * E;
        if (ok0) {
            q4h_st4_v2(dp + e0, true, v0, v1, v2, v3);
        }
        if (ok1) {
            q4h_st4_v2(dp + e1, true, v4, v5, v6, v7);
        }
    }
}
#endif

template <int NT, int TC = 1>
Q4_DEV void q4k_hc_up_mix_q4k(const q4_item & it, unsigned char * lds, const q4a_hc_mix & a) {
    static_assert(NT == 256, "q4k_hc_up_mix_q4k: NT is 256");
    static_assert(TC == 1 || TC == 2 || TC == 4 || TC == 8, "q4k_hc_up_mix_q4k: TC is 1, 2, 4 or 8");
    const int tid = it.tid();
#if defined(Q4_GPU_HIP)
    (void) lds;
    // 8 lanes per output channel (32 channels per 256-thread CTA): zero LDS, zero barriers, 128-bit weight loads.
    const int ch = it.bx() * (NT / 8) + (tid >> 3);
    if (ch >= a.n_embd) {
        return;
    }
    const int  l8    = tid & 7;
    const int  j64   = l8 >> 1;
    const int  sub16 = (l8 & 1) * 16;
    const bool hi64  = j64 >= 2;
    const int  sh    = (2 * (j64 & 1)) * 8;
    const bool al16  = ((uintptr_t) a.w_up.data & 15u) == 0u;
    const bool loa16 = ((uintptr_t) a.lo & 15u) == 0u;

    float sum[TC];
    Q4_UNROLL
    for (int t = 0; t < TC; ++t) {
        sum[t] = 0.0f;
    }
    const int xoff = 64 * j64 + sub16;

    auto run_stream = [&](int s, const uint32_t * hdr, const uint32_t * qv) {
        const uint32_t dm = hdr[0], s0 = hdr[1], s1 = hdr[2], s2 = hdr[3];
        uint32_t       sc0, sc1, mn0, mn1;
        if (!hi64) {
            sc0 = (s0 >> sh) & 63u;
            sc1 = (s0 >> (sh + 8)) & 63u;
            mn0 = (s1 >> sh) & 63u;
            mn1 = (s1 >> (sh + 8)) & 63u;
        } else {
            const uint32_t b8 = (s2 >> sh) & 255u;
            const uint32_t b9 = (s2 >> (sh + 8)) & 255u;
            sc0 = (b8 & 15u) | (((s0 >> (sh + 6)) & 3u) << 4);
            sc1 = (b9 & 15u) | (((s0 >> (sh + 14)) & 3u) << 4);
            mn0 = (b8 >> 4)  | (((s1 >> (sh + 6)) & 3u) << 4);
            mn1 = (b9 >> 4)  | (((s1 >> (sh + 14)) & 3u) << 4);
        }
        const float d    = q4_f16_to_f32((uint16_t) (dm & 0xffffu));
        const float dmin = q4_f16_to_f32((uint16_t) (dm >> 16));
        const float dl0  = d * (float) sc0;
        const float ml0  = -(dmin * (float) mn0);
        const float dl1  = d * (float) sc1;
        const float ml1  = -(dmin * (float) mn1);
        float slo[TC], shi[TC], xls[TC], xhs[TC];
        Q4_UNROLL
        for (int t = 0; t < TC; ++t) {
            slo[t] = 0.0f;
            shi[t] = 0.0f;
            xls[t] = 0.0f;
            xhs[t] = 0.0f;
        }
        Q4_UNROLL
        for (int k = 0; k < 4; ++k) {
            const uint32_t q  = qv[k];
            const float    q0 = (float) (q & 15u);
            const float    q1 = (float) ((q >> 8) & 15u);
            const float    q2 = (float) ((q >> 16) & 15u);
            const float    q3 = (float) ((q >> 24) & 15u);
            const float    p0 = (float) ((q >> 4) & 15u);
            const float    p1 = (float) ((q >> 12) & 15u);
            const float    p2 = (float) ((q >> 20) & 15u);
            const float    p3 = (float) ((q >> 28) & 15u);
            Q4_UNROLL
            for (int t = 0; t < TC; ++t) {
                if (TC == 1 || t < a.T) {
                    const float * xlo = a.lo + (int64_t) t * 256 + xoff + 4 * k;
                    float         l0, l1, l2, l3, h0, h1, h2, h3;
                    if (loa16) {
                        const q4h_v4f_hip vlo = *(const q4h_v4f_hip *) xlo;
                        const q4h_v4f_hip vhi = *(const q4h_v4f_hip *) (xlo + 32);
                        l0 = vlo[0]; l1 = vlo[1]; l2 = vlo[2]; l3 = vlo[3];
                        h0 = vhi[0]; h1 = vhi[1]; h2 = vhi[2]; h3 = vhi[3];
                    } else {
                        l0 = xlo[0]; l1 = xlo[1]; l2 = xlo[2]; l3 = xlo[3];
                        h0 = xlo[32]; h1 = xlo[33]; h2 = xlo[34]; h3 = xlo[35];
                    }
                    xls[t] = xls[t] + ((l0 + l1) + (l2 + l3));
                    xhs[t] = xhs[t] + ((h0 + h1) + (h2 + h3));
                    slo[t] = q4_fma(q0, l0, q4_fma(q1, l1, q4_fma(q2, l2, q4_fma(q3, l3, slo[t]))));
                    shi[t] = q4_fma(p0, h0, q4_fma(p1, h1, q4_fma(p2, h2, q4_fma(p3, h3, shi[t]))));
                }
            }
        }
        Q4_UNROLL
        for (int t = 0; t < TC; ++t) {
            if (TC == 1 || t < a.T) {
                float v = q4_fma(dl0, slo[t], ml0 * xls[t]);
                v       = q4_fma(dl1, shi[t], v);
                v       = q4_fma(ml1, xhs[t], v);
                v       = v + q4_shfl_xor(it, v, 4);
                v       = v + q4_shfl_xor(it, v, 2);
                v       = v + q4_shfl_xor(it, v, 1);
                if (l8 == 0) {
                    const float gate = v * a.w_up.scale;
                    sum[t] = sum[t] + a.xn[((int64_t) t * a.hc + s) * a.n_embd + ch] * q4x_sigmoid(gate);
                }
            }
        }
    };

    if (a.hc == 4 && al16) {
        uint32_t hdr[4][4], qv[4][4];
        Q4_UNROLL
        for (int s = 0; s < 4; ++s) {
            const uint8_t *   b  = a.w_up.data + (uint64_t) (s * a.n_embd + ch) * 144u;
            const q4h_v4u_hip h4 = *(const q4h_v4u_hip *) b;
            const q4h_v4u_hip q4 = *(const q4h_v4u_hip *) (b + 16 + 16 * l8);
            hdr[s][0] = h4[0]; hdr[s][1] = h4[1]; hdr[s][2] = h4[2]; hdr[s][3] = h4[3];
            qv[s][0]  = q4[0]; qv[s][1]  = q4[1]; qv[s][2]  = q4[2]; qv[s][3]  = q4[3];
        }
        Q4_UNROLL
        for (int s = 0; s < 4; ++s) {
            run_stream(s, hdr[s], qv[s]);
        }
    } else {
        for (int s = 0; s < a.hc; ++s) {
            const uint8_t * b = a.w_up.data + (uint64_t) (s * a.n_embd + ch) * 144u;
            uint32_t        hdr[4], qv[4];
            if (al16) {
                const q4h_v4u_hip h4 = *(const q4h_v4u_hip *) b;
                const q4h_v4u_hip q4 = *(const q4h_v4u_hip *) (b + 16 + 16 * l8);
                hdr[0] = h4[0]; hdr[1] = h4[1]; hdr[2] = h4[2]; hdr[3] = h4[3];
                qv[0]  = q4[0]; qv[1]  = q4[1]; qv[2]  = q4[2]; qv[3]  = q4[3];
            } else {
                hdr[0] = q4d_le32(b);      hdr[1] = q4d_le32(b + 4);
                hdr[2] = q4d_le32(b + 8);  hdr[3] = q4d_le32(b + 12);
                qv[0]  = q4d_le32(b + 16 + 16 * l8); qv[1] = q4d_le32(b + 20 + 16 * l8);
                qv[2]  = q4d_le32(b + 24 + 16 * l8); qv[3] = q4d_le32(b + 28 + 16 * l8);
            }
            run_stream(s, hdr, qv);
        }
    }
    if (l8 == 0) {
        const float inv_hc = 1.0f / (float) a.hc;
        Q4_UNROLL
        for (int t = 0; t < TC; ++t) {
            if (TC == 1 || t < a.T) {
                a.mixed[(int64_t) t * a.n_embd + ch] = sum[t] * inv_hc;
            }
        }
    }
#else
    float *   xs  = (float *) lds;
    float *   red = xs + TC * 256;
    Q4_UNROLL
    for (int t = 0; t < TC; ++t) {
        if (TC == 1 || t < a.T) {
            xs[t * 256 + tid] = a.lo[(int64_t) t * 256 + tid];
        }
    }
    q4_sync(it);

    const int  w32      = tid >> 5;
    const int  lane     = tid & 31;
    const int  i        = it.bx() * 8 + w32;
    const bool live     = i < a.n_embd;
    const bool aligned4 = ((uintptr_t) a.w_up.data & 3u) == 0u;
    const int  j64      = lane >> 3;
    const int  o        = (lane & 7) * 4;
    const int  s0_idx   = 2 * j64;
    const int  s1_idx   = s0_idx + 1;

    for (int s = 0; s < a.hc; ++s) {
        float acc[TC];
        Q4_UNROLL
        for (int t = 0; t < TC; ++t) {
            acc[t] = 0.0f;
        }
        if (live) {
            const uint8_t * b    = a.w_up.data + (uint64_t) (s * a.n_embd + i) * 144u;
            const uint32_t  dm   = aligned4 ? q4q_ld32(b) : q4d_le32(b);
            const float     d    = q4_f16_to_f32((uint16_t) (dm & 0xffffu));
            const float     dmin = q4_f16_to_f32((uint16_t) (dm >> 16));
            const uint32_t  q4   = aligned4 ? q4q_ld32(b + 16 + 4 * lane) : q4d_le32(b + 16 + 4 * lane);
            int             sc0, mn0, sc1, mn1;
            q4d_k4_scale_min(b + 4, s0_idx, sc0, mn0);
            q4d_k4_scale_min(b + 4, s1_idx, sc1, mn1);
            const float dl0 = d * (float) sc0;
            const float ml0 = dmin * (float) mn0;
            const float dl1 = d * (float) sc1;
            const float ml1 = dmin * (float) mn1;
            const float q0  = (float) (q4 & 15u);
            const float q1  = (float) ((q4 >> 8) & 15u);
            const float q2  = (float) ((q4 >> 16) & 15u);
            const float q3  = (float) ((q4 >> 24) & 15u);
            const float p0  = (float) ((q4 >> 4) & 15u);
            const float p1  = (float) ((q4 >> 12) & 15u);
            const float p2  = (float) ((q4 >> 20) & 15u);
            const float p3  = (float) ((q4 >> 28) & 15u);
            Q4_UNROLL
            for (int t = 0; t < TC; ++t) {
                if (TC == 1 || t < a.T) {
                    const float * xlo = xs + t * 256 + 64 * j64 + o;
                    const q4f_w4  vlo = q4f_ld16(xlo);
                    const q4f_w4  vhi = q4f_ld16(xlo + 32);
                    const float   l0  = q4_as_f32(vlo.v[0]);
                    const float   l1  = q4_as_f32(vlo.v[1]);
                    const float   l2  = q4_as_f32(vlo.v[2]);
                    const float   l3  = q4_as_f32(vlo.v[3]);
                    const float   h0  = q4_as_f32(vhi.v[0]);
                    const float   h1  = q4_as_f32(vhi.v[1]);
                    const float   h2  = q4_as_f32(vhi.v[2]);
                    const float   h3  = q4_as_f32(vhi.v[3]);
                    float         slo = q0 * l0;
                    slo               = q4_fma(q1, l1, slo);
                    slo               = q4_fma(q2, l2, slo);
                    slo               = q4_fma(q3, l3, slo);
                    float shi         = p0 * h0;
                    shi               = q4_fma(p1, h1, shi);
                    shi               = q4_fma(p2, h2, shi);
                    shi               = q4_fma(p3, h3, shi);
                    float v           = q4_fma(dl0, slo, 0.0f);
                    v                 = q4_fma(-ml0, (l0 + l1) + (l2 + l3), v);
                    v                 = q4_fma(dl1, shi, v);
                    v                 = q4_fma(-ml1, (h0 + h1) + (h2 + h3), v);
                    acc[t]            = v;
                }
            }
        }
        Q4_UNROLL
        for (int t = 0; t < TC; ++t) {
            const float s16 = q4_sum16(it, acc[t]);
            if (q4_lane16(it) == 0) {
                red[(q4_group16(it) * TC + t) * a.hc + s] = s16;
            }
        }
    }
    q4_sync(it);
    if (live && lane == 0) {
        Q4_UNROLL
        for (int t = 0; t < TC; ++t) {
            if (TC == 1 || t < a.T) {
                float sum = 0.0f;
                for (int s = 0; s < a.hc; ++s) {
                    const float gate = (red[((2 * w32) * TC + t) * a.hc + s] +
                                        red[((2 * w32 + 1) * TC + t) * a.hc + s]) *
                                       a.w_up.scale;
                    sum = sum + a.xn[((int64_t) t * a.hc + s) * a.n_embd + i] * q4x_sigmoid(gate);
                }
                a.mixed[(int64_t) t * a.n_embd + i] = sum * (1.0f / (float) a.hc);
            }
        }
    }
#endif
}

#if defined(Q4_GPU_CUDA)
// 16-lane half-warp Q4_K HC up-mix for CUDA: zero SMEM, zero barriers, 16-byte header loads, 8-byte qs loads,
// register-cached a.lo across all hc streams, bit-exact 8-lane+8-lane reduction order matching q4k_hc_up_mix_q4k.
template <int NT, int TC>
Q4_DEV void q4k_hc_up_mix_q4k_hw16(const q4_item & it, unsigned char * lds, const q4a_hc_mix & a) {
    static_assert(NT == 128, "q4k_hc_up_mix_q4k_hw16: NT is 128");
    static_assert(TC == 1 || TC == 2 || TC == 4 || TC == 8, "q4k_hc_up_mix_q4k_hw16: TC is 1, 2, 4 or 8");
    (void) lds;
    const int tid  = it.tid();
    const int hw   = tid >> 4;
    const int lane = tid & 15;
    const int i    = it.bx() * (NT / 16) + hw;
    if (i >= a.n_embd) {
        return;
    }
    const int  j64  = lane >> 2;
    const int  o    = (lane & 3) * 8;
    const int  xoff = 64 * j64 + o;
    const int  qoff = 16 + 8 * lane;
    const bool hi64 = j64 >= 2;
    const int  sh   = (2 * (j64 & 1)) * 8;
    const bool la16 = ((uintptr_t) a.lo & 15u) == 0u;

    const bool  wa16    = ((uintptr_t) a.w_up.data & 15u) == 0u;
    const bool  wa8     = ((uintptr_t) a.w_up.data & 7u) == 0u;
    const bool  wa4     = ((uintptr_t) a.w_up.data & 3u) == 0u;
    const float inv_hc  = 1.0f / (float) a.hc;
    const float w_scale = a.w_up.scale;

    float sum[TC];
    Q4_UNROLL
    for (int t = 0; t < TC; ++t) {
        sum[t] = 0.0f;
    }

    // For TC == 1, cache the lane's 16 floats of a.lo in registers across all hc streams.
    // For TC > 1, read a.lo from L1 inside the t loop so register usage stays low (~44 regs) and occupancy stays high.
    float cl0 = 0.0f, cl1 = 0.0f, cl2 = 0.0f, cl3 = 0.0f, cl4 = 0.0f, cl5 = 0.0f, cl6 = 0.0f, cl7 = 0.0f;
    float ch0 = 0.0f, ch1 = 0.0f, ch2 = 0.0f, ch3 = 0.0f, ch4 = 0.0f, ch5 = 0.0f, ch6 = 0.0f, ch7 = 0.0f;
    float csl0 = 0.0f, csl1 = 0.0f, csh0 = 0.0f, csh1 = 0.0f;
    if constexpr (TC == 1) {
        const float * xlo = a.lo + xoff;
        q4h_ld4(xlo, la16, cl0, cl1, cl2, cl3);
        q4h_ld4(xlo + 4, la16, cl4, cl5, cl6, cl7);
        q4h_ld4(xlo + 32, la16, ch0, ch1, ch2, ch3);
        q4h_ld4(xlo + 36, la16, ch4, ch5, ch6, ch7);
        csl0 = (cl0 + cl1) + (cl2 + cl3);
        csl1 = (cl4 + cl5) + (cl6 + cl7);
        csh0 = (ch0 + ch1) + (ch2 + ch3);
        csh1 = (ch4 + ch5) + (ch6 + ch7);
    }

    for (int s = 0; s < a.hc; ++s) {
        const uint8_t * b = a.w_up.data + (uint64_t) (s * a.n_embd + i) * 144u;
        uint32_t        dm, s0, s1, s2;
        if (wa16) {
            const q4f_w4 hdr = q4f_ld16(b);
            dm               = hdr.v[0];
            s0               = hdr.v[1];
            s1               = hdr.v[2];
            s2               = hdr.v[3];
        } else if (wa4) {
            dm = q4q_ld32(b);
            s0 = q4q_ld32(b + 4);
            s1 = q4q_ld32(b + 8);
            s2 = q4q_ld32(b + 12);
        } else {
            dm = q4d_le32(b);
            s0 = q4d_le32(b + 4);
            s1 = q4d_le32(b + 8);
            s2 = q4d_le32(b + 12);
        }
        uint32_t qa, qb;
        if (wa8) {
            const uint2 q8 = *(const uint2 *) (b + qoff);
            qa             = q8.x;
            qb             = q8.y;
        } else if (wa4) {
            qa = q4q_ld32(b + qoff);
            qb = q4q_ld32(b + qoff + 4);
        } else {
            qa = q4d_le32(b + qoff);
            qb = q4d_le32(b + qoff + 4);
        }
        uint32_t sc0, sc1, mn0, mn1;
        if (!hi64) {
            sc0 = (s0 >> sh) & 63u;
            sc1 = (s0 >> (sh + 8)) & 63u;
            mn0 = (s1 >> sh) & 63u;
            mn1 = (s1 >> (sh + 8)) & 63u;
        } else {
            const uint32_t b8 = (s2 >> sh) & 255u;
            const uint32_t b9 = (s2 >> (sh + 8)) & 255u;
            sc0               = (b8 & 15u) | (((s0 >> (sh + 6)) & 3u) << 4);
            sc1               = (b9 & 15u) | (((s0 >> (sh + 14)) & 3u) << 4);
            mn0               = (b8 >> 4) | (((s1 >> (sh + 6)) & 3u) << 4);
            mn1               = (b9 >> 4) | (((s1 >> (sh + 14)) & 3u) << 4);
        }
        const float d   = q4_f16_to_f32((uint16_t) (dm & 0xffffu));
        const float dmn = q4_f16_to_f32((uint16_t) (dm >> 16));
        const float dl0 = d * (float) sc0;
        const float ml0 = -(dmn * (float) mn0);
        const float dl1 = d * (float) sc1;
        const float ml1 = -(dmn * (float) mn1);

        Q4_UNROLL
        for (int t = 0; t < TC; ++t) {
            if (TC == 1 || t < a.T) {
                float l0, l1, l2, l3, l4, l5, l6, l7;
                float h0, h1, h2, h3, h4, h5, h6, h7;
                float sl0, sl1, sh0, sh1;
                if constexpr (TC == 1) {
                    l0 = cl0; l1 = cl1; l2 = cl2; l3 = cl3; l4 = cl4; l5 = cl5; l6 = cl6; l7 = cl7;
                    h0 = ch0; h1 = ch1; h2 = ch2; h3 = ch3; h4 = ch4; h5 = ch5; h6 = ch6; h7 = ch7;
                    sl0 = csl0; sl1 = csl1; sh0 = csh0; sh1 = csh1;
                } else {
                    const float * xlo = a.lo + (int64_t) t * a.ldl + xoff;
                    q4h_ld4(xlo, la16, l0, l1, l2, l3);
                    q4h_ld4(xlo + 4, la16, l4, l5, l6, l7);
                    q4h_ld4(xlo + 32, la16, h0, h1, h2, h3);
                    q4h_ld4(xlo + 36, la16, h4, h5, h6, h7);
                    sl0 = (l0 + l1) + (l2 + l3);
                    sl1 = (l4 + l5) + (l6 + l7);
                    sh0 = (h0 + h1) + (h2 + h3);
                    sh1 = (h4 + h5) + (h6 + h7);
                }

                float sloa = (float) (qa & 15u) * l0;
                sloa       = q4_fma((float) ((qa >> 8) & 15u), l1, sloa);
                sloa       = q4_fma((float) ((qa >> 16) & 15u), l2, sloa);
                sloa       = q4_fma((float) ((qa >> 24) & 15u), l3, sloa);
                float shia = (float) ((qa >> 4) & 15u) * h0;
                shia       = q4_fma((float) ((qa >> 12) & 15u), h1, shia);
                shia       = q4_fma((float) ((qa >> 20) & 15u), h2, shia);
                shia       = q4_fma((float) ((qa >> 28) & 15u), h3, shia);
                float va   = q4_fma(dl0, sloa, 0.0f);
                va         = q4_fma(ml0, sl0, va);
                va         = q4_fma(dl1, shia, va);
                va         = q4_fma(ml1, sh0, va);

                float slob = (float) (qb & 15u) * l4;
                slob       = q4_fma((float) ((qb >> 8) & 15u), l5, slob);
                slob       = q4_fma((float) ((qb >> 16) & 15u), l6, slob);
                slob       = q4_fma((float) ((qb >> 24) & 15u), l7, slob);
                float shib = (float) ((qb >> 4) & 15u) * h4;
                shib       = q4_fma((float) ((qb >> 12) & 15u), h5, shib);
                shib       = q4_fma((float) ((qb >> 20) & 15u), h6, shib);
                shib       = q4_fma((float) ((qb >> 28) & 15u), h7, shib);
                float vb   = q4_fma(dl0, slob, 0.0f);
                vb         = q4_fma(ml0, sl1, vb);
                vb         = q4_fma(dl1, shib, vb);
                vb         = q4_fma(ml1, sh1, vb);

                va        = va + q4_shfl_xor(it, va, 4);
                vb        = vb + q4_shfl_xor(it, vb, 4);
                va        = va + q4_shfl_xor(it, va, 2);
                vb        = vb + q4_shfl_xor(it, vb, 2);
                va        = va + q4_shfl_xor(it, va, 1);
                vb        = vb + q4_shfl_xor(it, vb, 1);
                float s16 = va + vb;
                float v   = s16 + q4_shfl_xor(it, s16, 8);
                if (lane == 0) {
                    const float gate = v * w_scale;
                    sum[t]           = sum[t] + a.xn[((int64_t) t * a.hc + s) * a.n_embd + i] * q4x_sigmoid(gate);
                }
            }
        }
    }

    if (lane == 0) {
        Q4_UNROLL
        for (int t = 0; t < TC; ++t) {
            if (TC == 1 || t < a.T) {
                a.mixed[(int64_t) t * a.n_embd + i] = sum[t] * inv_hc;
            }
        }
    }
}
#endif

inline bool q4g_norm_fast_supported(const q4a_norm & a, bool allow_many_rows = false) {
#if defined(Q4_GPU_HIP)
    (void) allow_many_rows;
    return a.rows > 0 && a.n >= 256 && (a.n % 4) == 0 && a.rope == nullptr && a.z == nullptr &&
           a.post == 1.0f && a.x != nullptr && a.y != nullptr;
#else
    return a.rows > 0 && (allow_many_rows || a.rows <= 8) && a.n >= 256 && (a.n % 4) == 0 && a.rope == nullptr &&
           a.z == nullptr && a.post == 1.0f && a.x != nullptr && a.y != nullptr;
#endif
}

inline bool q4g_hc_combine_norm_supported(const q4a_hc_combine & c, const q4a_norm & n, bool allow_many = false) {
#if defined(Q4_GPU_HIP)
    (void) allow_many;
    return c.T >= 1 && c.hc >= 1 && c.hc <= 64 && c.n_embd >= 4 && c.n_embd <= 2048 &&
           (c.n_embd % 4) == 0 && n.n == c.n_embd && n.rows == c.T * c.hc && c.ldr == c.hc * c.n_embd &&
           n.x == c.res && n.ldx == c.n_embd && n.rope == nullptr && n.z == nullptr && n.post == 1.0f &&
           c.res != nullptr && c.blk != nullptr && c.inject != nullptr && n.y != nullptr;
#else
    return c.T >= 1 && (allow_many || c.T <= 8) && c.hc >= 1 && c.hc <= 64 && c.n_embd >= 4 && c.n_embd <= 2048 &&
           (c.n_embd % 4) == 0 && n.n == c.n_embd && n.rows == c.T * c.hc && c.ldr == c.hc * c.n_embd &&
           n.x == c.res && n.ldx == c.n_embd && n.rope == nullptr && n.z == nullptr && n.post == 1.0f &&
           c.res != nullptr && c.blk != nullptr && c.inject != nullptr && n.y != nullptr;
#endif
}

inline bool q4g_hc_up_mix_q4k_supported(const q4a_hc_mix & a) {
    return a.w_up.type == q4::T_Q4_K && a.T >= 1 && a.T <= 8 && a.w_up.n_in == 256 && a.hc >= 1 && a.hc <= 8 &&
           a.n_embd > 0 && a.w_up.data != nullptr && a.xn != nullptr && a.lo != nullptr && a.mixed != nullptr;
}

// Rebuilt 16-bit BF16 HC up-mix (MAYA_Q4_GPU_KERNELS2): one 32-lane sub-group per output element
// (4 streams x 8 lanes/stream; at wave64, 2 elements per 64-lane wave), all weight loads issued before the
// barrier, bottleneck staged once per work-group into bank-conflict-free shared memory and reused across all
// TC tokens, zero-LDS shuffle reduction over lanes and streams. Invariant to T and n_cu.
template <int NT, int TC>
Q4_DEV void q4k_hc_up_mix_bf16_v2(const q4_item & it, unsigned char * lds, const q4a_hc_mix & a) {
    static_assert(NT == 128 || NT == 256, "q4k_hc_up_mix_bf16_v2: NT is 128 or 256");
    static_assert(TC == 1 || TC == 2 || TC == 4 || TC == 8, "q4k_hc_up_mix_bf16_v2: TC is 1, 2, 4 or 8");
    const int  tid    = it.tid();
    const int  g32    = tid >> 5;
    const int  lane32 = tid & 31;
    const int  s      = lane32 >> 3;
    const int  l8     = lane32 & 7;
    const int  ch     = it.bx() * (NT / 32) + g32;
    const bool live   = ch < a.n_embd;
    float *    xs     = (float *) lds;

    float acc[TC];
    Q4_UNROLL
    for (int t = 0; t < TC; ++t) {
        acc[t] = 0.0f;
    }

    if (a.w_up.n_in == 256) {
        // Phase 0: issue all 4 16-byte global weight loads up front (staggered by (ch + s) & 3) before staging lo.
        q4f_w4 w[4];
        if (live) {
            const uint8_t * row = a.w_up.data + (uint64_t) (s * a.n_embd + ch) * a.w_up.row_bytes;
            const int       p0  = (ch + s) & 3;
            Q4_UNROLL
            for (int k = 0; k < 4; ++k) {
                const int p = (p0 + k) & 3;
                w[p]        = q4h_ld16_g(row + 16 * (8 * p + l8));
            }
        }
        // Phase 1: cooperatively stage lo[0..a.T-1][0..255] with 4-float bank padding per 32 floats (288 floats/tok).
        for (int idx = tid; idx < a.T * 256; idx += NT) {
            const int t                       = idx >> 8;
            const int k                       = idx & 255;
            xs[t * 288 + k + ((k >> 5) << 2)] = a.lo[(int64_t) t * a.ldl + k];
        }
        q4_sync(it);
        // Phase 2: unpack each weight vector once and multiply across all TC tokens in ascending order.
        if (live) {
            Q4_UNROLL
            for (int p = 0; p < 4; ++p) {
                const float w0 = q4_as_f32((w[p].v[0] & 0xffffu) << 16);
                const float w1 = q4_as_f32(w[p].v[0] & 0xffff0000u);
                const float w2 = q4_as_f32((w[p].v[1] & 0xffffu) << 16);
                const float w3 = q4_as_f32(w[p].v[1] & 0xffff0000u);
                const float w4 = q4_as_f32((w[p].v[2] & 0xffffu) << 16);
                const float w5 = q4_as_f32(w[p].v[2] & 0xffff0000u);
                const float w6 = q4_as_f32((w[p].v[3] & 0xffffu) << 16);
                const float w7 = q4_as_f32(w[p].v[3] & 0xffff0000u);
                const int   xb = 64 * p + 8 * l8;
                const int   xp = xb + ((xb >> 5) << 2);
                Q4_UNROLL
                for (int t = 0; t < TC; ++t) {
                    if (TC == 1 || t < a.T) {
                        const float * xsp = xs + t * 288 + xp;
                        float         x0, x1, x2, x3, x4, x5, x6, x7;
                        q4h_ld4(xsp, true, x0, x1, x2, x3);
                        q4h_ld4(xsp + 4, true, x4, x5, x6, x7);
                        acc[t] = q4_fma(w0, x0, q4_fma(w1, x1, q4_fma(w2, x2, q4_fma(w3, x3, acc[t]))));
                        acc[t] = q4_fma(w4, x4, q4_fma(w5, x5, q4_fma(w6, x6, q4_fma(w7, x7, acc[t]))));
                    }
                }
            }
        }
    } else {
        // General path for any n_in % 64 == 0: 64-wide chunks staged in shared memory.
        const uint8_t * row = live ? (a.w_up.data + (uint64_t) (s * a.n_embd + ch) * a.w_up.row_bytes) : nullptr;
        for (int k0 = 0; k0 < a.w_up.n_in; k0 += 64) {
            q4f_w4 u{};
            if (live) {
                u = q4h_ld16_g(row + 2 * (k0 + 8 * l8));
            }
            for (int idx = tid; idx < a.T * 64; idx += NT) {
                const int t                      = idx >> 6;
                const int k                      = idx & 63;
                xs[t * 72 + k + ((k >> 5) << 2)] = a.lo[(int64_t) t * a.ldl + k0 + k];
            }
            q4_sync(it);
            if (live) {
                const float w0 = q4_as_f32((u.v[0] & 0xffffu) << 16);
                const float w1 = q4_as_f32(u.v[0] & 0xffff0000u);
                const float w2 = q4_as_f32((u.v[1] & 0xffffu) << 16);
                const float w3 = q4_as_f32(u.v[1] & 0xffff0000u);
                const float w4 = q4_as_f32((u.v[2] & 0xffffu) << 16);
                const float w5 = q4_as_f32(u.v[2] & 0xffff0000u);
                const float w6 = q4_as_f32((u.v[3] & 0xffffu) << 16);
                const float w7 = q4_as_f32(u.v[3] & 0xffff0000u);
                const int   xb = 8 * l8;
                const int   xp = xb + ((xb >> 5) << 2);
                Q4_UNROLL
                for (int t = 0; t < TC; ++t) {
                    if (TC == 1 || t < a.T) {
                        const float * xsp = xs + t * 72 + xp;
                        float         x0, x1, x2, x3, x4, x5, x6, x7;
                        q4h_ld4(xsp, true, x0, x1, x2, x3);
                        q4h_ld4(xsp + 4, true, x4, x5, x6, x7);
                        acc[t] = q4_fma(w0, x0, q4_fma(w1, x1, q4_fma(w2, x2, q4_fma(w3, x3, acc[t]))));
                        acc[t] = q4_fma(w4, x4, q4_fma(w5, x5, q4_fma(w6, x6, q4_fma(w7, x7, acc[t]))));
                    }
                }
            }
            q4_sync(it);
        }
    }

    // Phase 3: 3-shuffle gate sum per stream + 2-shuffle sum over the 4 streams, zero LDS / barrier.
    Q4_UNROLL
    for (int t = 0; t < TC; ++t) {
        float g = acc[t];
        g       = g + q4_shfl_xor(it, g, 4);
        g       = g + q4_shfl_xor(it, g, 2);
        g       = g + q4_shfl_xor(it, g, 1);
        float v = 0.0f;
        if (live && l8 == 0 && (TC == 1 || t < a.T)) {
            const float gate = g * a.w_up.scale;
            v                = a.xn[(int64_t) t * a.ldx + (int64_t) s * a.n_embd + ch] * q4x_sigmoid(gate);
        }
        v = v + q4_shfl_xor(it, v, 8);
        v = v + q4_shfl_xor(it, v, 16);
        if (live && lane32 == 0 && (TC == 1 || t < a.T)) {
            a.mixed[(int64_t) t * a.ldm + ch] = v * 0.25f;
        }
    }
}

inline bool q4g_hc_up_mix_bf16_v2_supported(const q4a_hc_mix & a, size_t smem_per_block = 0) {
#if defined(Q4_GPU_EMU) && Q4_EMU_WARP < 32
    (void) a;
    (void) smem_per_block;
    return false;
#else
    if (a.w_up.type != q4::T_BF16 || a.T < 1 || a.T > 8 || a.hc != 4 || a.w_up.n_in <= 0 || (a.w_up.n_in % 64) != 0 ||
        a.n_embd <= 0 || a.w_up.data == nullptr || a.xn == nullptr || a.lo == nullptr || a.mixed == nullptr) {
        return false;
    }
    if (((uintptr_t) a.w_up.data & 15u) != 0u || (a.w_up.row_bytes & 15u) != 0u) {
        return false;
    }
    const int    tc  = a.T <= 1 ? 1 : (a.T <= 2 ? 2 : (a.T <= 4 ? 4 : 8));
    const size_t lds = (size_t) tc * (a.w_up.n_in == 256 ? 288u : 72u) * sizeof(float);
    if (smem_per_block > 0 && lds > smem_per_block) {
        return false;
    }
    return true;
#endif
}

// Dense 8-bit group-128 HC up-mix (T_I8G128, MAYA_Q4_GPU_DENSE8=auto|off|on; auto = on for FITQ, off for GGUF):
// One 32-lane sub-group per output element (4 streams x 8 lanes/stream). Issues both 16B weight loads and
// both group scales up front before cooperatively quantising lo[0..T-1][0..255] into T_I8G128 in shared memory.
// Exact int32 group dot products with ascending FMA order; keeps xn in full FP32. Invariant to T and n_cu.
template <int NT, int TC>
Q4_DEV void q4k_hc_up_mix_i8g128(const q4_item & it, unsigned char * lds, const q4a_hc_mix & a) {
    static_assert(NT == 128 || NT == 256, "q4k_hc_up_mix_i8g128: NT is 128 or 256");
    static_assert(TC == 1 || TC == 2 || TC == 4 || TC == 8, "q4k_hc_up_mix_i8g128: TC is 1, 2, 4 or 8");
    constexpr int  W      = NT / 32;
    const int      tid    = it.tid();
    const int      g32    = tid >> 5;
    const int      lane32 = tid & 31;
    const int      s      = lane32 >> 3;
    const int      l8     = lane32 & 7;
    const int      ch     = it.bx() * W + g32;
    const bool     live   = ch < a.n_embd;
    const int      n_in   = a.w_up.n_in;
    const int      ng     = n_in >> 7;
    const uint64_t xrb    = q4_i8g128_row_bytes(n_in);

    // Phase 0: issue both 16B weight loads and both scales up front for n_in == 256 (ng == 2) before barrier.
    q4f_w4 w0{}, w1{};
    float  sw0 = 0.0f, sw1 = 0.0f;
    if (live && ng == 2) {
        const uint8_t * row = a.w_up.data + (uint64_t) (s * a.n_embd + ch) * a.w_up.row_bytes;
        const float *   wsc = reinterpret_cast<const float *>(row + 256);
        w0                  = q4h_ld16_g(row + l8 * 16);
        w1                  = q4h_ld16_g(row + 128 + l8 * 16);
        sw0                 = wsc[0];
        sw1                 = wsc[1];
    }

    // Phase 1: cooperatively quantise lo[0..a.T-1][0..n_in-1] into T_I8G128 in shared memory.
    const int n_tg = a.T * ng;
    for (int tg = g32; tg < n_tg; tg += W) {
        const int     t   = tg / ng;
        const int     g   = tg - t * ng;
        const float * lp  = a.lo + (int64_t) t * a.ldl + g * 128 + 4 * lane32;
        const bool    a16 = ((uintptr_t) lp & 15u) == 0u;
        float         v0, v1, v2, v3;
        q4h_ld4_v2(lp, a16, v0, v1, v2, v3);
        v0 = q4h_finite_f32(v0);
        v1 = q4h_finite_f32(v1);
        v2 = q4h_finite_f32(v2);
        v3 = q4h_finite_f32(v3);
        float mx = q4_max(q4_max(q4h_abs_f32(v0), q4h_abs_f32(v1)), q4_max(q4h_abs_f32(v2), q4h_abs_f32(v3)));
        Q4_UNROLL
        for (int off = 16; off >= 1; off >>= 1) {
            mx = q4_max(mx, q4_shfl_xor(it, mx, off));
        }
        const float sc  = mx / 127.0f;
        const float inv = mx > 0.0f ? (127.0f / mx) : 0.0f;
        uint8_t *   yr  = lds + (uint64_t) t * xrb;
        reinterpret_cast<uint32_t *>(yr)[g * 32 + lane32] = q4h_pack4_i8(v0, v1, v2, v3, inv);
        if (lane32 == 0) {
            reinterpret_cast<float *>(yr + n_in)[g] = sc;
        }
    }
    q4_sync(it);

    // Phase 2: per token, exact int32 group dots + ascending FMA + sigmoid-gated FP32 stream mix.
    const uint8_t * row_g = live ? (a.w_up.data + (uint64_t) (s * a.n_embd + ch) * a.w_up.row_bytes) : nullptr;
    const float *   wsc_g = live ? reinterpret_cast<const float *>(row_g + n_in) : nullptr;
    Q4_UNROLL
    for (int t = 0; t < TC; ++t) {
        const uint8_t * xr   = lds + (uint64_t) t * xrb;
        const float *   xsc  = reinterpret_cast<const float *>(xr + n_in);
        float           gate = 0.0f;
        if (ng == 2) {
            int32_t i0 = 0, i1 = 0;
            if (live && (TC == 1 || t < a.T)) {
                const q4f_w4 x0 = q4f_ld16(xr + l8 * 16);
                const q4f_w4 x1 = q4f_ld16(xr + 128 + l8 * 16);
                i0              = q4_dp4a((int) w0.v[0], (int) x0.v[0], i0);
                i0              = q4_dp4a((int) w0.v[1], (int) x0.v[1], i0);
                i0              = q4_dp4a((int) w0.v[2], (int) x0.v[2], i0);
                i0              = q4_dp4a((int) w0.v[3], (int) x0.v[3], i0);
                i1              = q4_dp4a((int) w1.v[0], (int) x1.v[0], i1);
                i1              = q4_dp4a((int) w1.v[1], (int) x1.v[1], i1);
                i1              = q4_dp4a((int) w1.v[2], (int) x1.v[2], i1);
                i1              = q4_dp4a((int) w1.v[3], (int) x1.v[3], i1);
            }
            i0 = i0 + q4_shfl_xor(it, i0, 4);
            i0 = i0 + q4_shfl_xor(it, i0, 2);
            i0 = i0 + q4_shfl_xor(it, i0, 1);
            i1 = i1 + q4_shfl_xor(it, i1, 4);
            i1 = i1 + q4_shfl_xor(it, i1, 2);
            i1 = i1 + q4_shfl_xor(it, i1, 1);
            if (live && (TC == 1 || t < a.T)) {
                gate = q4_fma((float) i0, sw0 * xsc[0], 0.0f);
                gate = q4_fma((float) i1, sw1 * xsc[1], gate);
            }
        } else {
            for (int g = 0; g < ng; ++g) {
                int32_t ig = 0;
                if (live && (TC == 1 || t < a.T)) {
                    const q4f_w4 wg = q4h_ld16_g(row_g + g * 128 + l8 * 16);
                    const q4f_w4 xg = q4f_ld16(xr + g * 128 + l8 * 16);
                    ig              = q4_dp4a((int) wg.v[0], (int) xg.v[0], ig);
                    ig              = q4_dp4a((int) wg.v[1], (int) xg.v[1], ig);
                    ig              = q4_dp4a((int) wg.v[2], (int) xg.v[2], ig);
                    ig              = q4_dp4a((int) wg.v[3], (int) xg.v[3], ig);
                }
                ig = ig + q4_shfl_xor(it, ig, 4);
                ig = ig + q4_shfl_xor(it, ig, 2);
                ig = ig + q4_shfl_xor(it, ig, 1);
                if (live && (TC == 1 || t < a.T)) {
                    gate = q4_fma((float) ig, wsc_g[g] * xsc[g], gate);
                }
            }
        }
        float v = 0.0f;
        if (live && l8 == 0 && (TC == 1 || t < a.T)) {
            v = a.xn[(int64_t) t * a.ldx + (int64_t) s * a.n_embd + ch] * q4x_sigmoid(gate * a.w_up.scale);
        }
        v = v + q4_shfl_xor(it, v, 8);
        v = v + q4_shfl_xor(it, v, 16);
        if (live && lane32 == 0 && (TC == 1 || t < a.T)) {
            a.mixed[(int64_t) t * a.ldm + ch] = v * 0.25f;
        }
    }
}

#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU)
// 2-channel-per-warp (16 channels/CTA -> 128 CTAs for E=2048) DP4A HC up-mix:
// halves redundant Phase-1 lo quantization + __syncthreads() and halves SMEM xr reads; 0-ULP bit-exact.
template <int NT, int TC>
Q4_DEV void q4k_hc_up_mix_i8g128_mr2(const q4_item & it, unsigned char * lds, const q4a_hc_mix & a) {
    static_assert(NT == 128 || NT == 256, "q4k_hc_up_mix_i8g128_mr2: NT is 128 or 256");
    static_assert(TC == 1 || TC == 2 || TC == 4 || TC == 8, "q4k_hc_up_mix_i8g128_mr2: TC is 1, 2, 4 or 8");
    constexpr int  W      = NT / 32;
    const int      tid    = it.tid();
    const int      g32    = tid >> 5;
    const int      lane32 = tid & 31;
    const int      s      = lane32 >> 3;
    const int      l8     = lane32 & 7;
    const int      ch0    = (it.bx() * W + g32) * 2;
    const int      ch1    = ch0 + 1;
    const bool     live0  = ch0 < a.n_embd;
    const bool     live1  = ch1 < a.n_embd;
    const int      n_in   = a.w_up.n_in;
    const uint64_t xrb    = q4_i8g128_row_bytes(n_in);

    // Phase 0: hoist both channels' 2x16B weights + scales via non-allocating streaming loads before Phase 1 quant.
    q4f_w4 w0a{}, w1a{}, w0b{}, w1b{};
    float  sw0a = 0.0f, sw1a = 0.0f, sw0b = 0.0f, sw1b = 0.0f;
    if (live0) {
        const uint8_t * row = a.w_up.data + (uint64_t) (s * a.n_embd + ch0) * a.w_up.row_bytes;
        const float *   wsc = reinterpret_cast<const float *>(row + 256);
        w0a                 = q4h_ld16_stream(row + l8 * 16);
        w1a                 = q4h_ld16_stream(row + 128 + l8 * 16);
        sw0a                = wsc[0];
        sw1a                = wsc[1];
    }
    if (live1) {
        const uint8_t * row = a.w_up.data + (uint64_t) (s * a.n_embd + ch1) * a.w_up.row_bytes;
        const float *   wsc = reinterpret_cast<const float *>(row + 256);
        w0b                 = q4h_ld16_stream(row + l8 * 16);
        w1b                 = q4h_ld16_stream(row + 128 + l8 * 16);
        sw0b                = wsc[0];
        sw1b                = wsc[1];
    }

    // Phase 1: cooperatively quantise lo[0..a.T-1][0..255] into T_I8G128 in shared memory.
    const int n_tg = a.T * 2;
    for (int tg = g32; tg < n_tg; tg += W) {
        const int     t   = tg >> 1;
        const int     g   = tg & 1;
        const float * lp  = a.lo + (int64_t) t * a.ldl + g * 128 + 4 * lane32;
        const bool    a16 = ((uintptr_t) lp & 15u) == 0u;
        float         v0, v1, v2, v3;
        q4h_ld4_v2(lp, a16, v0, v1, v2, v3);
        v0 = q4h_finite_f32(v0);
        v1 = q4h_finite_f32(v1);
        v2 = q4h_finite_f32(v2);
        v3 = q4h_finite_f32(v3);
        float mx = q4_max(q4_max(q4h_abs_f32(v0), q4h_abs_f32(v1)), q4_max(q4h_abs_f32(v2), q4h_abs_f32(v3)));
        Q4_UNROLL
        for (int off = 16; off >= 1; off >>= 1) {
            mx = q4_max(mx, q4_shfl_xor(it, mx, off));
        }
        const float sc  = mx / 127.0f;
        const float inv = mx > 0.0f ? (127.0f / mx) : 0.0f;
        uint8_t *   yr  = lds + (uint64_t) t * xrb;
        reinterpret_cast<uint32_t *>(yr)[g * 32 + lane32] = q4h_pack4_i8(v0, v1, v2, v3, inv);
        if (lane32 == 0) {
            reinterpret_cast<float *>(yr + 256)[g] = sc;
        }
    }
    q4_sync(it);

    // Phase 2: share each SMEM x0/x1 load across ch0 and ch1 with exact 0-ULP dp4a + FMA + sigmoid order.
    Q4_UNROLL
    for (int t = 0; t < TC; ++t) {
        const uint8_t * xr  = lds + (uint64_t) t * xrb;
        const float *   xsc = reinterpret_cast<const float *>(xr + 256);
        int32_t         i0a = 0, i1a = 0, i0b = 0, i1b = 0;
        if (live0 && (TC == 1 || t < a.T)) {
            const q4f_w4 x0 = q4f_ld16(xr + l8 * 16);
            const q4f_w4 x1 = q4f_ld16(xr + 128 + l8 * 16);
            i0a = q4_dp4a((int) w0a.v[0], (int) x0.v[0], i0a);
            i0a = q4_dp4a((int) w0a.v[1], (int) x0.v[1], i0a);
            i0a = q4_dp4a((int) w0a.v[2], (int) x0.v[2], i0a);
            i0a = q4_dp4a((int) w0a.v[3], (int) x0.v[3], i0a);
            i1a = q4_dp4a((int) w1a.v[0], (int) x1.v[0], i1a);
            i1a = q4_dp4a((int) w1a.v[1], (int) x1.v[1], i1a);
            i1a = q4_dp4a((int) w1a.v[2], (int) x1.v[2], i1a);
            i1a = q4_dp4a((int) w1a.v[3], (int) x1.v[3], i1a);
            if (live1) {
                i0b = q4_dp4a((int) w0b.v[0], (int) x0.v[0], i0b);
                i0b = q4_dp4a((int) w0b.v[1], (int) x0.v[1], i0b);
                i0b = q4_dp4a((int) w0b.v[2], (int) x0.v[2], i0b);
                i0b = q4_dp4a((int) w0b.v[3], (int) x0.v[3], i0b);
                i1b = q4_dp4a((int) w1b.v[0], (int) x1.v[0], i1b);
                i1b = q4_dp4a((int) w1b.v[1], (int) x1.v[1], i1b);
                i1b = q4_dp4a((int) w1b.v[2], (int) x1.v[2], i1b);
                i1b = q4_dp4a((int) w1b.v[3], (int) x1.v[3], i1b);
            }
        }
        i0a = i0a + q4_shfl_xor(it, i0a, 4); i0a = i0a + q4_shfl_xor(it, i0a, 2); i0a = i0a + q4_shfl_xor(it, i0a, 1);
        i1a = i1a + q4_shfl_xor(it, i1a, 4); i1a = i1a + q4_shfl_xor(it, i1a, 2); i1a = i1a + q4_shfl_xor(it, i1a, 1);
        i0b = i0b + q4_shfl_xor(it, i0b, 4); i0b = i0b + q4_shfl_xor(it, i0b, 2); i0b = i0b + q4_shfl_xor(it, i0b, 1);
        i1b = i1b + q4_shfl_xor(it, i1b, 4); i1b = i1b + q4_shfl_xor(it, i1b, 2); i1b = i1b + q4_shfl_xor(it, i1b, 1);
        float va = 0.0f, vb = 0.0f;
        if (l8 == 0 && (TC == 1 || t < a.T)) {
            const float   xsc0  = xsc[0], xsc1 = xsc[1];
            const int64_t xbase = (int64_t) t * a.ldx + (int64_t) s * a.n_embd;
            float         xna   = 0.0f, xnb = 0.0f;
            if (live1 && ((((uintptr_t) (a.xn + xbase + ch0)) & 7u) == 0u)) {
                const float2 xv = *reinterpret_cast<const float2 *>(a.xn + xbase + ch0);
                xna             = xv.x;
                xnb             = xv.y;
            } else {
                if (live0) xna = a.xn[xbase + ch0];
                if (live1) xnb = a.xn[xbase + ch1];
            }
            if (live0) {
                float ga = q4_fma((float) i0a, sw0a * xsc0, 0.0f);
                ga       = q4_fma((float) i1a, sw1a * xsc1, ga);
                va       = xna * q4x_sigmoid(ga * a.w_up.scale);
            }
            if (live1) {
                float gb = q4_fma((float) i0b, sw0b * xsc0, 0.0f);
                gb       = q4_fma((float) i1b, sw1b * xsc1, gb);
                vb       = xnb * q4x_sigmoid(gb * a.w_up.scale);
            }
        }
        va = va + q4_shfl_xor(it, va, 8); va = va + q4_shfl_xor(it, va, 16);
        vb = vb + q4_shfl_xor(it, vb, 8); vb = vb + q4_shfl_xor(it, vb, 16);
        if (lane32 == 0 && (TC == 1 || t < a.T)) {
            if (live0) a.mixed[(int64_t) t * a.ldm + ch0] = va * 0.25f;
            if (live1) a.mixed[(int64_t) t * a.ldm + ch1] = vb * 0.25f;
        }
    }
}
#endif

#if defined(Q4_GPU_HIP) && !defined(Q4_GPU_EMU)
template <int NT, int TC, bool RECOMP = true>
Q4_DEV void q4k_hc_up_mix_i8g128_body(const q4_item & it, unsigned char * lds, const q4a_hc_mix & a,
                                      const float * res = nullptr, const float * nw = nullptr, int32_t w_groups = 1,
                                      const float * rstd = nullptr) {
    static_assert(NT == 128 || NT == 256, "q4k_hc_up_mix_i8g128: NT is 128 or 256");
    static_assert(TC == 1 || TC == 2 || TC == 4 || TC == 8, "q4k_hc_up_mix_i8g128: TC is 1, 2, 4 or 8");
    constexpr int  W      = NT / 32;
    const int      tid    = it.tid();
    const int      g32    = tid >> 5;
    const int      lane32 = tid & 31;
    const int      s      = lane32 >> 3;
    const int      l8     = lane32 & 7;
    const int      ch     = it.bx() * W + g32;
    const bool     live   = ch < a.n_embd;
    const int      n_in   = a.w_up.n_in;
    const int      ng     = n_in >> 7;
    const uint64_t xrb    = q4_i8g128_row_bytes(n_in);

    q4f_w4 w0{}, w1{};
    float  sw0 = 0.0f, sw1 = 0.0f;
    if (live && ng == 2) {
        const uint8_t * row = a.w_up.data + (uint64_t) (s * a.n_embd + ch) * a.w_up.row_bytes;
        const float *   wsc = reinterpret_cast<const float *>(row + 256);
        w0                  = q4h_ld16_g(row + l8 * 16);
        w1                  = q4h_ld16_g(row + 128 + l8 * 16);
        sw0                 = wsc[0];
        sw1                 = wsc[1];
    }

    const int n_tg = a.T * ng;
    for (int tg = g32; tg < n_tg; tg += W) {
        const int     t   = tg / ng;
        const int     g   = tg - t * ng;
        const float * lp  = a.lo + (int64_t) t * a.ldl + g * 128 + 4 * lane32;
        const bool    a16 = ((uintptr_t) lp & 15u) == 0u;
        float         v0, v1, v2, v3;
        q4h_ld4_v2(lp, a16, v0, v1, v2, v3);
        v0 = q4h_finite_f32(v0);
        v1 = q4h_finite_f32(v1);
        v2 = q4h_finite_f32(v2);
        v3 = q4h_finite_f32(v3);
        float mx = q4_max(q4_max(q4h_abs_f32(v0), q4h_abs_f32(v1)), q4_max(q4h_abs_f32(v2), q4h_abs_f32(v3)));
        Q4_UNROLL
        for (int off = 16; off >= 1; off >>= 1) {
            mx = q4_max(mx, q4_shfl_xor(it, mx, off));
        }
        const float sc  = mx / 127.0f;
        const float inv = mx > 0.0f ? (127.0f / mx) : 0.0f;
        uint8_t *   yr  = lds + (uint64_t) t * xrb;
        reinterpret_cast<uint32_t *>(yr)[g * 32 + lane32] = q4h_pack4_i8(v0, v1, v2, v3, inv);
        if (lane32 == 0) {
            reinterpret_cast<float *>(yr + n_in)[g] = sc;
        }
    }
    q4_sync(it);

    const uint8_t * row_g = live ? (a.w_up.data + (uint64_t) (s * a.n_embd + ch) * a.w_up.row_bytes) : nullptr;
    const float *   wsc_g = live ? reinterpret_cast<const float *>(row_g + n_in) : nullptr;
    float           nw_v  = 1.0f;
    if constexpr (RECOMP) {
        if (live && l8 == 0 && nw != nullptr) {
            nw_v = nw[(int64_t) (s % w_groups) * a.n_embd + ch];
        }
    } else {
        (void) res;
        (void) nw;
        (void) w_groups;
        (void) rstd;
        (void) nw_v;
    }
    Q4_UNROLL
    for (int t = 0; t < TC; ++t) {
        const uint8_t * xr   = lds + (uint64_t) t * xrb;
        const float *   xsc  = reinterpret_cast<const float *>(xr + n_in);
        float           gate = 0.0f;
        if (ng == 2) {
            int32_t i0 = 0, i1 = 0;
            if (live && (TC == 1 || t < a.T)) {
                const q4f_w4 x0 = q4f_ld16(xr + l8 * 16);
                const q4f_w4 x1 = q4f_ld16(xr + 128 + l8 * 16);
                i0              = q4_dp4a((int) w0.v[0], (int) x0.v[0], i0);
                i0              = q4_dp4a((int) w0.v[1], (int) x0.v[1], i0);
                i0              = q4_dp4a((int) w0.v[2], (int) x0.v[2], i0);
                i0              = q4_dp4a((int) w0.v[3], (int) x0.v[3], i0);
                i1              = q4_dp4a((int) w1.v[0], (int) x1.v[0], i1);
                i1              = q4_dp4a((int) w1.v[1], (int) x1.v[1], i1);
                i1              = q4_dp4a((int) w1.v[2], (int) x1.v[2], i1);
                i1              = q4_dp4a((int) w1.v[3], (int) x1.v[3], i1);
            }
            i0 = i0 + q4_shfl_xor(it, i0, 4);
            i0 = i0 + q4_shfl_xor(it, i0, 2);
            i0 = i0 + q4_shfl_xor(it, i0, 1);
            i1 = i1 + q4_shfl_xor(it, i1, 4);
            i1 = i1 + q4_shfl_xor(it, i1, 2);
            i1 = i1 + q4_shfl_xor(it, i1, 1);
            if (live && (TC == 1 || t < a.T)) {
                gate = q4_fma((float) i0, sw0 * xsc[0], 0.0f);
                gate = q4_fma((float) i1, sw1 * xsc[1], gate);
            }
        } else {
            for (int g = 0; g < ng; ++g) {
                int32_t ig = 0;
                if (live && (TC == 1 || t < a.T)) {
                    const q4f_w4 wg = q4h_ld16_g(row_g + g * 128 + l8 * 16);
                    const q4f_w4 xg = q4f_ld16(xr + g * 128 + l8 * 16);
                    ig              = q4_dp4a((int) wg.v[0], (int) xg.v[0], ig);
                    ig              = q4_dp4a((int) wg.v[1], (int) xg.v[1], ig);
                    ig              = q4_dp4a((int) wg.v[2], (int) xg.v[2], ig);
                    ig              = q4_dp4a((int) wg.v[3], (int) xg.v[3], ig);
                }
                ig = ig + q4_shfl_xor(it, ig, 4);
                ig = ig + q4_shfl_xor(it, ig, 2);
                ig = ig + q4_shfl_xor(it, ig, 1);
                if (live && (TC == 1 || t < a.T)) {
                    gate = q4_fma((float) ig, wsc_g[g] * xsc[g], gate);
                }
            }
        }
        float v = 0.0f;
        if (live && l8 == 0 && (TC == 1 || t < a.T)) {
            float hn;
            if constexpr (RECOMP) {
                const float hv = res[(int64_t) t * 4 * a.n_embd + (int64_t) s * a.n_embd + ch];
                const float rs = rstd[(int64_t) t * 4 + s];
                hn             = (nw != nullptr) ? ((hv * rs) * nw_v) : (hv * rs);
            } else {
                hn = a.xn[(int64_t) t * a.ldx + (int64_t) s * a.n_embd + ch];
            }
            v = hn * q4x_sigmoid(gate * a.w_up.scale);
        }
        v = v + q4_shfl_xor(it, v, 8);
        v = v + q4_shfl_xor(it, v, 16);
        if (live && lane32 == 0 && (TC == 1 || t < a.T)) {
            a.mixed[(int64_t) t * a.ldm + ch] = v * 0.25f;
        }
    }
}

// HIP-only fused decode RMSNorm + T_I8G128 HC down + HC inject (E=2048, hc=4, n_in=8192, NT=256, G32=4 -> 2 rows/WG).
// Streams s=0..3 one stream at a time in 8..32 KiB LDS (zero B_XN write, 0-bit identical to norm + dec_i8g128_f32x).
struct q4a_hc_ndi {
    const float *   res      = nullptr;  // [T][4*2048]
    const float *   nw       = nullptr;  // [w_groups][2048]
    float *         rstd_out = nullptr;  // [T][4]
    const uint8_t * w_down   = nullptr;  // [n_down][8448] T_I8G128
    const uint8_t * w_inj    = nullptr;  // [n_inj][8448] T_I8G128 (or nullptr)
    float *         y_down   = nullptr;  // [T][ld_down]
    float *         y_inj    = nullptr;  // [T][ld_inj]
    uint64_t        rb_down  = 0;
    uint64_t        rb_inj   = 0;
    int32_t         n_down   = 0;
    int32_t         n_inj    = 0;
    int32_t         ld_down  = 0;
    int32_t         ld_inj   = 0;
    int32_t         w_groups = 1;
    int32_t         T        = 0;
    int32_t         s0       = 0;  // ceil(n_down / 2)
    float           eps      = 1e-6f;
    float           alpha    = 0.25f;
};

template <int TC>
Q4_DEV void q4k_hc_norm_down_inj_i8g128(const q4_item & it, unsigned char * lds, const q4a_hc_ndi & a) {
    static_assert(TC == 1 || TC == 2 || TC == 4 || TC == 8, "q4k_hc_norm_down_inj_i8g128: TC is 1, 2, 4 or 8");
    constexpr int NT    = 256;
    constexpr int H     = (TC == 8) ? 2 : 1;
    constexpr int CHUNK = 2048 / H;  // 2048 for TC<=4, 1024 for TC==8

    const int      tid     = it.tid();
    const int      rl      = tid >> 7;   // 0 or 1
    const int      lane    = tid & 127;  // 0..127 (each handles 16 elements of the 2048-elem stream)
    const int      bx      = it.bx();
    const bool     use_inj = (bx >= a.s0);
    const uint8_t * base   = use_inj ? a.w_inj : a.w_down;
    const int32_t  n_out   = use_inj ? a.n_inj : a.n_down;
    const uint64_t rb      = use_inj ? a.rb_inj : a.rb_down;
    const int32_t  r       = (bx - (use_inj ? a.s0 : 0)) * 2 + rl;
    const bool     live    = base != nullptr && r < n_out;
    const uint8_t * wrow   = live ? (base + (uint64_t) r * rb) : nullptr;
    const float *   wsc    = live ? reinterpret_cast<const float *>(wrow + 8192) : nullptr;

    float * red = reinterpret_cast<float *>(lds);
    float * xs  = red + 16;

    float acc[TC];
    Q4_UNROLL
    for (int t = 0; t < TC; ++t) {
        acc[t] = 0.0f;
    }

    auto dot_chunk = [&](const q4f_w4 & uv, float sw, int x_off) {
        const float w0  = (float) (int) (int8_t) (uv.v[0] & 0xffu);
        const float w1  = (float) (int) (int8_t) ((uv.v[0] >> 8) & 0xffu);
        const float w2  = (float) (int) (int8_t) ((uv.v[0] >> 16) & 0xffu);
        const float w3  = (float) (int) (int8_t) (uv.v[0] >> 24);
        const float w4  = (float) (int) (int8_t) (uv.v[1] & 0xffu);
        const float w5  = (float) (int) (int8_t) ((uv.v[1] >> 8) & 0xffu);
        const float w6  = (float) (int) (int8_t) ((uv.v[1] >> 16) & 0xffu);
        const float w7  = (float) (int) (int8_t) (uv.v[1] >> 24);
        const float w8  = (float) (int) (int8_t) (uv.v[2] & 0xffu);
        const float w9  = (float) (int) (int8_t) ((uv.v[2] >> 8) & 0xffu);
        const float w10 = (float) (int) (int8_t) ((uv.v[2] >> 16) & 0xffu);
        const float w11 = (float) (int) (int8_t) (uv.v[2] >> 24);
        const float w12 = (float) (int) (int8_t) (uv.v[3] & 0xffu);
        const float w13 = (float) (int) (int8_t) ((uv.v[3] >> 8) & 0xffu);
        const float w14 = (float) (int) (int8_t) ((uv.v[3] >> 16) & 0xffu);
        const float w15 = (float) (int) (int8_t) (uv.v[3] >> 24);
        Q4_UNROLL
        for (int t = 0; t < TC; ++t) {
            if (TC == 1 || t < a.T) {
                const float * xp = xs + t * CHUNK + x_off;
                float         x0, x1, x2, x3, x4, x5, x6, x7;
                q4h_ld4_v2(xp + 0, true, x0, x1, x2, x3);
                q4h_ld4_v2(xp + 4, true, x4, x5, x6, x7);
                float d0 = q4_fma(w0, x0, q4_fma(w1, x1, q4_fma(w2, x2, w3 * x3)));
                d0       = q4_fma(w4, x4, q4_fma(w5, x5, q4_fma(w6, x6, q4_fma(w7, x7, d0))));
                q4h_ld4_v2(xp + 8, true, x0, x1, x2, x3);
                q4h_ld4_v2(xp + 12, true, x4, x5, x6, x7);
                d0       = q4_fma(w8, x0, q4_fma(w9, x1, q4_fma(w10, x2, q4_fma(w11, x3, d0))));
                d0       = q4_fma(w12, x4, q4_fma(w13, x5, q4_fma(w14, x6, q4_fma(w15, x7, d0))));
                acc[t]   = q4_fma(d0, sw, acc[t]);
            }
        }
    };

    for (int s = 0; s < 4; ++s) {
        const float * wr   = a.nw != nullptr ? (a.nw + (int64_t) (s % a.w_groups) * 2048) : nullptr;
        const bool    wa16 = wr != nullptr && (((uintptr_t) wr & 15u) == 0u);
        if constexpr (H == 1) {
            float nw0 = 1.0f, nw1 = 1.0f, nw2 = 1.0f, nw3 = 1.0f;
            float nw4 = 1.0f, nw5 = 1.0f, nw6 = 1.0f, nw7 = 1.0f;
            if (wr != nullptr) {
                q4h_ld4_v2(wr + 4 * tid, wa16, nw0, nw1, nw2, nw3);
                q4h_ld4_v2(wr + 4 * (tid + NT), wa16, nw4, nw5, nw6, nw7);
            }
            for (int t = 0; t < a.T; ++t) {
                const float * rp   = a.res + (int64_t) (t * 4 + s) * 2048;
                const bool    ra16 = ((uintptr_t) rp & 15u) == 0u;
                float         v0, v1, v2, v3, v4, v5, v6, v7;
                q4h_ld4(rp + 4 * tid, ra16, v0, v1, v2, v3);
                q4h_ld4(rp + 4 * (tid + NT), ra16, v4, v5, v6, v7);
                float ss_l = q4_fma(v0, v0, q4_fma(v1, v1, q4_fma(v2, v2, q4_fma(v3, v3, 0.0f))));
                ss_l       = q4_fma(v4, v4, q4_fma(v5, v5, q4_fma(v6, v6, q4_fma(v7, v7, ss_l))));
                const float ss    = q4h_block_sum256(it, red, ss_l);
                const float scale = 1.0f / q4_sqrtf(ss / 2048.0f + a.eps);
                if (bx == 0 && tid == 0) {
                    a.rstd_out[(int64_t) t * 4 + s] = scale;
                }
                float * dst = xs + t * 2048;
                q4h_st4_v2(dst + 4 * tid, true, (v0 * scale) * nw0, (v1 * scale) * nw1, (v2 * scale) * nw2,
                           (v3 * scale) * nw3);
                q4h_st4_v2(dst + 4 * (tid + NT), true, (v4 * scale) * nw4, (v5 * scale) * nw5, (v6 * scale) * nw6,
                           (v7 * scale) * nw7);
                if (TC > 1 && t + 1 < a.T) {
                    q4_sync(it);
                }
            }
            // Prefetch weights while LDS sync finishes
            q4f_w4 uv{};
            float  sw = 0.0f;
            if (live) {
                const int i16 = s * 128 + lane;
                uv            = q4h_ld16_g(wrow + 16 * i16);
                sw            = wsc[i16 >> 3];
            }
            q4_sync(it);
            if (live) {
                dot_chunk(uv, sw, 16 * lane);
            }
            if (s < 3) {
                q4_sync(it);
            }
        } else {
            float rs_arr[TC];
            Q4_UNROLL
            for (int t = 0; t < TC; ++t) {
                rs_arr[t] = 0.0f;
            }
            for (int t = 0; t < a.T; ++t) {
                const float * rp   = a.res + (int64_t) (t * 4 + s) * 2048;
                const bool    ra16 = ((uintptr_t) rp & 15u) == 0u;
                float         v0, v1, v2, v3, v4, v5, v6, v7;
                q4h_ld4(rp + 4 * tid, ra16, v0, v1, v2, v3);
                q4h_ld4(rp + 4 * (tid + NT), ra16, v4, v5, v6, v7);
                float ss_l = q4_fma(v0, v0, q4_fma(v1, v1, q4_fma(v2, v2, q4_fma(v3, v3, 0.0f))));
                ss_l       = q4_fma(v4, v4, q4_fma(v5, v5, q4_fma(v6, v6, q4_fma(v7, v7, ss_l))));
                const float ss    = q4h_block_sum256(it, red, ss_l);
                const float scale = 1.0f / q4_sqrtf(ss / 2048.0f + a.eps);
                rs_arr[t]         = scale;
                if (bx == 0 && tid == 0) {
                    a.rstd_out[(int64_t) t * 4 + s] = scale;
                }
                if (t + 1 < a.T) {
                    q4_sync(it);
                }
            }
            Q4_UNROLL
            for (int h = 0; h < 2; ++h) {
                const int e0 = h * 1024 + 4 * tid;
                float     nw0 = 1.0f, nw1 = 1.0f, nw2 = 1.0f, nw3 = 1.0f;
                if (wr != nullptr) {
                    q4h_ld4_v2(wr + e0, wa16, nw0, nw1, nw2, nw3);
                }
                for (int t = 0; t < a.T; ++t) {
                    const float * rp   = a.res + (int64_t) (t * 4 + s) * 2048;
                    const bool    ra16 = ((uintptr_t) rp & 15u) == 0u;
                    float         v0, v1, v2, v3;
                    q4h_ld4(rp + e0, ra16, v0, v1, v2, v3);
                    const float sc = rs_arr[t];
                    q4h_st4_v2(xs + t * 1024 + 4 * tid, true, (v0 * sc) * nw0, (v1 * sc) * nw1, (v2 * sc) * nw2,
                               (v3 * sc) * nw3);
                }
                q4f_w4 uv{};
                float  sw = 0.0f;
                const bool act_h = live && ((lane >> 6) == h);
                if (act_h) {
                    const int i16 = s * 128 + lane;
                    uv            = q4h_ld16_g(wrow + 16 * i16);
                    sw            = wsc[i16 >> 3];
                }
                q4_sync(it);
                if (act_h) {
                    dot_chunk(uv, sw, 16 * (lane & 63));
                }
                if (h == 0 || s < 3) {
                    q4_sync(it);
                }
            }
        }
    }

    // Final half-warp reduction matching q4k_dec_i8g128_f32x<256, 4, TC> bit-for-bit.
    q4_sync(it);
    float *   red_out = reinterpret_cast<float *>(lds);
    const int w16     = tid >> 4;
    const int l16     = tid & 15;
    Q4_UNROLL
    for (int t = 0; t < TC; ++t) {
        const float sm = q4_sum16(it, acc[t]);
        if (l16 == 0) {
            red_out[w16 * TC + t] = sm;
        }
    }
    q4_sync(it);
    if (live && lane == 0) {
        const int     base_w = rl * 8;
        float *       y_dst  = use_inj ? a.y_inj : a.y_down;
        const int32_t ldy    = use_inj ? a.ld_inj : a.ld_down;
        Q4_UNROLL
        for (int t = 0; t < TC; ++t) {
            if (TC == 1 || t < a.T) {
                float v = red_out[base_w * TC + t];
                Q4_UNROLL
                for (int k = 1; k < 8; ++k) {
                    v = v + red_out[(base_w + k) * TC + t];
                }
                v = v * a.alpha;
                if (!use_inj) {
                    v = q4x_silu(v);
                }
                y_dst[(int64_t) t * ldy + r] = v;
            }
        }
    }
}
#endif

inline bool q4g_hc_up_mix_i8g128_supported(const q4a_hc_mix & a, size_t smem_per_block = 0) {
#if defined(Q4_GPU_EMU) && Q4_EMU_WARP < 32
    (void) a;
    (void) smem_per_block;
    return false;
#else
    if (a.w_up.type != q4::T_I8G128 || a.T < 1 || a.T > 8 || a.hc != 4 || a.w_up.n_in <= 0 || (a.w_up.n_in % 128) != 0 ||
        a.n_embd <= 0 || a.w_up.data == nullptr || a.xn == nullptr || a.lo == nullptr || a.mixed == nullptr) {
        return false;
    }
    const int    tc  = a.T <= 1 ? 1 : (a.T <= 2 ? 2 : (a.T <= 4 ? 4 : 8));
    const size_t lds = (size_t) tc * (size_t) q4_i8g128_row_bytes(a.w_up.n_in);
    return smem_per_block == 0 || lds <= smem_per_block;
#endif
}

void q4g_norm_fast(q4g_stream_t s, const q4a_norm & a);
void q4g_hc_combine_norm(q4g_stream_t s, const q4a_hc_combine & c, const q4a_norm & n,
                         uint16_t * x16 = nullptr, int32_t ldk = 0, bool kernels2 = false);
#if defined(Q4_GPU_HIP) && !defined(Q4_GPU_EMU)
void q4g_hc_norm_down_inj_i8g128(q4g_stream_t s, const q4a_norm & n, const q4a_mm & down, const q4a_mm & inj,
                                 float * rstd_out);
void q4g_hc_up_mix_i8g128_recomp(q4g_stream_t s, const q4a_hc_mix & a, const float * res, const float * nw,
                                 int32_t w_groups, const float * rstd, int n_cu);
#endif
void q4g_hc_up_mix_q4k(q4g_stream_t s, const q4a_hc_mix & a);
void q4g_hc_up_mix_bf16_v2(q4g_stream_t s, const q4a_hc_mix & a, int n_cu);
void q4g_hc_up_mix_i8g128(q4g_stream_t s, const q4a_hc_mix & a, int n_cu);
#if defined(Q4_GPU_CUDA)
inline bool q4g_hc_rank256_supported(const q4a_hc_mix & a) {
    return a.T >= 1 && a.T <= 8 && a.hc == 4 && a.w_up.n_in == 256 && a.n_embd > 0 && a.n_embd % 4 == 0 &&
           a.w_up.data != nullptr && (reinterpret_cast<uintptr_t>(a.w_up.data) & 7u) == 0 &&
           (a.w_up.type == q4::T_Q6_K || a.w_up.type == q4::T_Q8_0);
}
void q4g_hc_mix_rank256(q4g_stream_t s, const q4a_hc_mix & a);
#endif
void q4g_norm_fast_v2(q4g_stream_t s, const q4a_norm & a);
void q4g_hc_combine_norm_v2(q4g_stream_t s, const q4a_hc_combine & c, const q4a_norm & n,
                            uint16_t * x16 = nullptr, int32_t ldk = 0, bool skip_xn = false,
                            int32_t res_in_fmt = 0, int32_t res_out_fmt = 0, bool blk_bf16 = false);
#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU)
void q4g_moe_comb_hc_norm_v2(q4g_stream_t s, const q4a_fb & comb, const q4a_hc_combine & c, const q4a_norm & n,
                             uint16_t * x16 = nullptr, int32_t ldk = 0, bool skip_xn = false,
                             int32_t res_in_fmt = 0, int32_t res_out_fmt = 0);
void q4g_res16_to_f32(q4g_stream_t s, float * res, int32_t ldr, int32_t T, int32_t E, int32_t hc, int32_t in_fmt);
#endif
#if defined(Q4_GPU_HIP) && !defined(Q4_GPU_EMU)
void q4g_hc_combine_norm_bf16_only(q4g_stream_t s, const q4a_hc_combine & c, const q4a_norm & n, uint16_t * x16,
                                   int32_t ldk);
void q4g_bf16_to_f32_rows(q4g_stream_t s, const uint16_t * src, int32_t lds16, float * dst, int32_t T, int32_t cols);
#endif
// Fast single-row BF16 / F32 prompt dot product (N == 1, K % 4 == 0, epi == none): 16 lanes per token (16 tokens per
// 256-thread block), coalesced float4 x loads, zero barriers and zero LDS, portable across sub-group widths 16/32/64.
template <int NT, bool IS_F32 = false>
Q4_DEV void q4k_bf16_row1_pf(const q4_item & it, const q4a_mm & a) {
    static_assert(NT == 256, "q4k_bf16_row1_pf: NT is 256");
    const int32_t t = it.bx() * 16 + q4_group16(it);
    const int32_t l = q4_lane16(it);
    float         acc = 0.0f;
    if (t < a.T) {
        const int32_t k4   = a.w.n_in >> 2;
        const float * xr   = a.x + (int64_t) t * a.ldx;
        const bool    xa16 = ((uintptr_t) xr & 15u) == 0u;
        if constexpr (IS_F32) {
            const float * wr   = reinterpret_cast<const float *>(a.w.data);
            const bool    wa16 = ((uintptr_t) wr & 15u) == 0u;
            for (int32_t i = l; i < k4; i += 16) {
                const int32_t k = i << 2;
                float         x0, x1, x2, x3, w0, w1, w2, w3;
                q4h_ld4_v2(xr + k, xa16, x0, x1, x2, x3);
                q4h_ld4_v2(wr + k, wa16, w0, w1, w2, w3);
                acc = q4_fma(x0, w0, q4_fma(x1, w1, q4_fma(x2, w2, q4_fma(x3, w3, acc))));
            }
        } else {
            const uint16_t * wr = reinterpret_cast<const uint16_t *>(a.w.data);
            for (int32_t i = l; i < k4; i += 16) {
                const int32_t k = i << 2;
                float         x0, x1, x2, x3;
                q4h_ld4_v2(xr + k, xa16, x0, x1, x2, x3);
                const float w0 = q4_as_f32((uint32_t) wr[k + 0] << 16);
                const float w1 = q4_as_f32((uint32_t) wr[k + 1] << 16);
                const float w2 = q4_as_f32((uint32_t) wr[k + 2] << 16);
                const float w3 = q4_as_f32((uint32_t) wr[k + 3] << 16);
                acc            = q4_fma(x0, w0, q4_fma(x1, w1, q4_fma(x2, w2, q4_fma(x3, w3, acc))));
            }
        }
    }
    const float sum = q4_sum16(it, acc);
    if (t < a.T && l == 0) {
        a.y[(int64_t) t * a.ldy] = sum;
    }
}

void q4g_bf16_row1_pf(q4g_stream_t s, const q4a_mm & a);
void q4g_f32_row1_pf(q4g_stream_t s, const q4a_mm & a);
void q4g_hcfast_check();
