// Spec: docs/maya-core/spec/backend-table.md
// SPDX-License-Identifier: Apache-2.0
// Project Maya - Maya-Core
//
// q4k_v1243_ds4_hy4.h - Backend-neutral CUDA / HIP / SYCL / Metal / EMU GPU kernels
// for v1.2.43 Hy4.1-Flash & DeepSeek-V4.1-Flash standalone catch-up (Track 3A):
//   1. Hy4 graph-safe 2-stage parallel row_top (part + merge) for large vocabularies (V >= 16384)
//   2. Hy4/DS4 compact active-expert light_lpr16 (16-lanes/row Q8_0 bucketed GEMV with canonical q4_sum16)
//   3. DS4 NE={1,2,4,8} grouped MXFP4 down-projection rows2 kernel (#2233)
//   4. DS4 int8 sdot4/dp4a DSA indexer scorer (gfx906 + gfx1030 RDNA2 + CUDA cc >= 61, #2237)
#pragma once

#include "q4_gpu.h"
#include "q4k_decode.h"

#include <cstdint>

// ================================================================================================
// 1. Hy4 2-Stage Parallel row_top (graph-safe, deterministic lowest-index tie-break, NaN -> -1)
// ================================================================================================

constexpr int q4k_row_top_blocks   = 64;
constexpr int q4k_row_top_part_nt  = 256;
constexpr int q4k_row_top_merge_nt = 64;
constexpr int q4k_row_top_max_rows = 64;

struct alignas(16) q4_row_top_part {
    float   val;
    int32_t idx;
    int32_t nan;
    int32_t pad;
};

struct q4a_row_top_part {
    const float *     x     = nullptr;
    q4_row_top_part * parts = nullptr;
    int32_t           n     = 0;
    uint32_t          ld    = 0;
};

struct q4a_row_top_merge {
    const q4_row_top_part * parts = nullptr;
    int32_t *               out_i = nullptr;  // [rows] argmax index (i0 + idx, or -1 if NaN/empty)
    float *                 out_v = nullptr;  // [rows] max value (optional; nullptr allowed)
    int32_t                 i0    = 0;
};

Q4_HD size_t q4a_row_top_lds(int nt) {
    // 3 arrays of nt floats/ints for portable block-wide max/idx/nan reduction (works for any Q4_WARP)
    return ((size_t) nt * 3u * 4u + 15u) & ~(size_t) 15u;
}

template <int NT>
Q4_DEV void q4k_hy4_row_top_part(const q4_item & it, unsigned char * lds, const q4a_row_top_part a) {
    static_assert(NT == 256, "q4k_hy4_row_top_part: NT must be 256");
    float *   sv = q4_lds_take<float>(lds, (size_t) NT);
    int32_t * si = q4_lds_take<int32_t>(lds, (size_t) NT);
    int32_t * sn = q4_lds_take<int32_t>(lds, (size_t) NT);

    const int     row_i  = it.by();
    const int     blk    = it.bx();
    const int     tid    = it.tid();
    const float * row    = a.x + (size_t) row_i * (size_t) a.ld;
    const int     stride = q4k_row_top_blocks * NT;

    float   best = -3.402823466e+38f;
    int32_t bi   = 0x7fffffff;
    int32_t nan  = 0;
    for (int i = blk * NT + tid; i < a.n; i += stride) {
        const float v = row[i];
        if (v != v) {
            nan = 1;
        } else if (bi == 0x7fffffff || v > best) {
            best = v;
            bi   = i;
        }
    }

    sv[tid] = best;
    si[tid] = bi;
    sn[tid] = nan;
    q4_sync(it);

    for (int off = NT / 2; off > 0; off >>= 1) {
        if (tid < off) {
            const float   ob = sv[tid + off];
            const int32_t oi = si[tid + off];
            sn[tid] |= sn[tid + off];
            if (oi != 0x7fffffff && (si[tid] == 0x7fffffff || ob > sv[tid] || (ob == sv[tid] && oi < si[tid]))) {
                sv[tid] = ob;
                si[tid] = oi;
            }
        }
        q4_sync(it);
    }

    if (tid == 0) {
        q4_row_top_part p{};
        p.val = sv[0];
        p.idx = si[0];
        p.nan = sn[0];
        p.pad = 0;
        a.parts[row_i * q4k_row_top_blocks + blk] = p;
    }
}

template <int NT>
Q4_DEV void q4k_hy4_row_top_merge(const q4_item & it, unsigned char * lds, const q4a_row_top_merge a) {
    static_assert(NT == q4k_row_top_blocks, "q4k_hy4_row_top_merge: NT must equal q4k_row_top_blocks");
    float *   sv = q4_lds_take<float>(lds, (size_t) NT);
    int32_t * si = q4_lds_take<int32_t>(lds, (size_t) NT);
    int32_t * sn = q4_lds_take<int32_t>(lds, (size_t) NT);

    const int             row_i = it.bx();
    const int             tid   = it.tid();
    const q4_row_top_part p     = a.parts[row_i * q4k_row_top_blocks + tid];

    sv[tid] = p.val;
    si[tid] = p.idx;
    sn[tid] = p.nan;
    q4_sync(it);

    for (int off = NT / 2; off > 0; off >>= 1) {
        if (tid < off) {
            const float   ob = sv[tid + off];
            const int32_t oi = si[tid + off];
            sn[tid] |= sn[tid + off];
            if (oi != 0x7fffffff && (si[tid] == 0x7fffffff || ob > sv[tid] || (ob == sv[tid] && oi < si[tid]))) {
                sv[tid] = ob;
                si[tid] = oi;
            }
        }
        q4_sync(it);
    }

    if (tid == 0) {
        const bool none = (sn[0] != 0) || (si[0] == 0x7fffffff);
        a.out_i[row_i]  = none ? -1 : (a.i0 + si[0]);
        if (a.out_v != nullptr) {
            a.out_v[row_i] = none ? 0.0f : sv[0];
        }
    }
}

// ================================================================================================
// 2. Compact Active-Expert light_lpr16 (16-lanes/row Q8_0 bucketed GEMV, canonical q4_sum16)
// ================================================================================================

constexpr int q4k_light_lpr16_nt = 256;  // 16 groups of 16 lanes => 16 output rows per work-group

struct q4a_light_lpr16 {
    const uint8_t * const * expert_w = nullptr;  // [n_active] pointers to Q8_0 weight matrices [n_out, n_in]
    const float *           x_bucket = nullptr;  // [n_active, n_in] compact active-expert inputs
    float *                 y_bucket = nullptr;  // [n_active, n_out] compact active-expert outputs
    const float *           scales   = nullptr;  // optional [n_active] routing weights (nullptr => 1.0f)
    int32_t                 n_active = 0;
    int32_t                 n_out    = 0;
    int32_t                 n_in     = 0;        // multiple of 32
};

template <int NT>
Q4_DEV void q4k_hy4_light_lpr16(const q4_item & it, unsigned char * /*lds*/, const q4a_light_lpr16 a) {
    static_assert(NT == 256, "q4k_hy4_light_lpr16: NT must be 256");
    const int e_slot = it.by();
    if (e_slot >= a.n_active) return;

    const int lane16 = q4_lane16(it);
    const int grp16  = q4_group16(it);
    const int row    = it.bx() * (NT / 16) + grp16;
    const int nb     = a.n_in / 32;

    float acc = 0.0f;
    if (row < a.n_out) {
        const uint8_t * const w_base = a.expert_w[e_slot];
        const size_t          rb     = (size_t) nb * 34u;
        const uint8_t * const wrow   = w_base + (size_t) row * rb;
        const float * const   xrow   = a.x_bucket + (size_t) e_slot * (size_t) a.n_in;

        for (int bi = lane16; bi < nb; bi += 16) {
            const uint8_t * const b = wrow + (size_t) bi * 34u;
            const uint16_t        dh = (uint16_t) b[0] | ((uint16_t) b[1] << 8);
            const float           d  = q4_f16_to_f32(dh);
            const int8_t * const  qs = reinterpret_cast<const int8_t *>(b + 2);
            const float * const   xb = xrow + (size_t) bi * 32u;
            float                 s  = 0.0f;
            Q4_UNROLL
            for (int k = 0; k < 32; ++k) {
                s = s + (float) qs[k] * xb[k];
            }
            acc = acc + d * s;
        }
    }

    const float total = q4_sum16(it, acc);
    if (row < a.n_out && lane16 == 0) {
        const float sc = (a.scales != nullptr) ? a.scales[e_slot] : 1.0f;
        a.y_bucket[(size_t) e_slot * (size_t) a.n_out + (size_t) row] = total * sc;
    }
}

// ================================================================================================
// 3. DS4 Grouped MXFP4 Down-Projection rows2 Kernel (#2233, NE = 1, 2, 4, 8)
// ================================================================================================

constexpr int q4k_mx_down_nt = 256;  // 16 groups of 16 lanes => processes 2 rows per group (32 rows/block)

struct q4a_mx_down_rows2 {
    const uint8_t * const * expert_w = nullptr;  // [n_groups * ne] MXFP4 weights [n_embd, n_ff]
    const float *           x        = nullptr;  // [n_groups * ne, n_ff]
    const float *           wts      = nullptr;  // [n_groups * ne] routing weights
    float *                 y        = nullptr;  // [n_groups, n_embd] accumulated output per group
    int32_t                 n_groups = 0;
    int32_t                 ne       = 0;        // active experts per group (1..8)
    int32_t                 n_embd   = 0;        // even
    int32_t                 n_ff     = 0;        // multiple of 32
};

template <int NT, int NE_MAX>
Q4_DEV void q4k_ds4_mx_down_rows2(const q4_item & it, unsigned char * /*lds*/, const q4a_mx_down_rows2 a) {
    static_assert(NT == 256, "q4k_ds4_mx_down_rows2: NT must be 256");
    const int g = it.by();
    if (g >= a.n_groups) return;

    const int lane16 = q4_lane16(it);
    const int grp16  = q4_group16(it);
    const int row0   = (it.bx() * (NT / 16) + grp16) * 2;
    const int row1   = row0 + 1;
    const int nb     = a.n_ff / 32;
    const size_t rb  = (size_t) nb * 17u;  // MXFP4 block: 1 UE8M0 scale + 16 packed bytes (32 elements)

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    const int ne = a.ne < NE_MAX ? a.ne : NE_MAX;

    if (row0 < a.n_embd) {
        const bool do_r1 = (row1 < a.n_embd);
        for (int e = 0; e < ne; ++e) {
            const int             slot   = g * a.ne + e;
            const uint8_t * const w_base = a.expert_w[slot];
            if (w_base == nullptr) continue;
            const float           wt     = a.wts[slot];
            const float * const   xrow   = a.x + (size_t) slot * (size_t) a.n_ff;
            const uint8_t * const wr0    = w_base + (size_t) row0 * rb;
            const uint8_t * const wr1    = do_r1 ? (w_base + (size_t) row1 * rb) : wr0;

            float e0 = 0.0f;
            float e1 = 0.0f;
            for (int bi = lane16; bi < nb; bi += 16) {
                float v0[32];
                q4d<q4::T_MXFP4>::template run<32>(wr0 + (size_t) bi * 17u, 0, v0);
                const float * const xb = xrow + (size_t) bi * 32u;
                float s0 = 0.0f;
                Q4_UNROLL
                for (int k = 0; k < 32; ++k) s0 = s0 + v0[k] * xb[k];
                e0 = e0 + s0;

                if (do_r1) {
                    float v1[32];
                    q4d<q4::T_MXFP4>::template run<32>(wr1 + (size_t) bi * 17u, 0, v1);
                    float s1 = 0.0f;
                    Q4_UNROLL
                    for (int k = 0; k < 32; ++k) s1 = s1 + v1[k] * xb[k];
                    e1 = e1 + s1;
                }
            }
            acc0 = acc0 + wt * e0;
            if (do_r1) acc1 = acc1 + wt * e1;
        }
    }

    const float tot0 = q4_sum16(it, acc0);
    const float tot1 = q4_sum16(it, acc1);
    if (lane16 == 0) {
        if (row0 < a.n_embd) a.y[(size_t) g * (size_t) a.n_embd + (size_t) row0] = tot0;
        if (row1 < a.n_embd) a.y[(size_t) g * (size_t) a.n_embd + (size_t) row1] = tot1;
    }
}

// ================================================================================================
// 4. DS4 Int8 sdot4 / dp4a DSA Indexer Scorer (#2237: gfx906 + gfx1030 + CUDA cc >= 61)
// ================================================================================================

constexpr int q4k_index_sdot4_nt = 256;

struct q4a_index_sdot4 {
    const int8_t * q_i8     = nullptr;  // [n_heads, head_dim] quantized query per head
    const float *  q_scale  = nullptr;  // [n_heads] query dequant scale
    const float *  h_weight = nullptr;  // [n_heads] ReLU head weights
    const int8_t * k_i8     = nullptr;  // [n_keys, head_dim] quantized indexer keys
    const float *  k_scale  = nullptr;  // [n_keys] key dequant scale
    float *        scores   = nullptr;  // [n_keys] output DSA indexer scores
    int32_t        n_heads  = 0;
    int32_t        head_dim = 0;        // multiple of 4 (typically 128)
    int32_t        n_keys   = 0;
};

Q4_DEV int32_t q4k_sdot4_i8(int32_t a, int32_t b, int32_t c) {
#if defined(Q4_GPU_HIP) && (defined(__gfx906__) || defined(__gfx1030__))
    return __builtin_amdgcn_sdot4(a, b, c, false);
#elif defined(Q4_GPU_CUDA) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 610)
    return __dp4a(a, b, c);
#else
    const int32_t a0 = (int8_t) (a & 0xff), b0 = (int8_t) (b & 0xff);
    const int32_t a1 = (int8_t) ((a >> 8) & 0xff), b1 = (int8_t) ((b >> 8) & 0xff);
    const int32_t a2 = (int8_t) ((a >> 16) & 0xff), b2 = (int8_t) ((b >> 16) & 0xff);
    const int32_t a3 = (int8_t) ((a >> 24) & 0xff), b3 = (int8_t) ((b >> 24) & 0xff);
    return c + a0 * b0 + a1 * b1 + a2 * b2 + a3 * b3;
#endif
}

template <int NT>
Q4_DEV void q4k_ds4_index_sdot4(const q4_item & it, unsigned char * /*lds*/, const q4a_index_sdot4 a) {
    static_assert(NT == 256, "q4k_ds4_index_sdot4: NT must be 256");
    const int key = it.bx() * NT + it.tid();
    if (key >= a.n_keys) return;

    const int           n4    = a.head_dim / 4;
    const int32_t *     k_i32 = reinterpret_cast<const int32_t *>(a.k_i8 + (size_t) key * (size_t) a.head_dim);
    const float         ks    = a.k_scale[key];
    float               total = 0.0f;

    for (int h = 0; h < a.n_heads; ++h) {
        const int32_t * q_i32 = reinterpret_cast<const int32_t *>(a.q_i8 + (size_t) h * (size_t) a.head_dim);
        int32_t         dot   = 0;
        for (int u = 0; u < n4; ++u) {
            dot = q4k_sdot4_i8(q_i32[u], k_i32[u], dot);
        }
        const float val = (float) dot * (a.q_scale[h] * ks);
        if (val > 0.0f) {
            total = total + a.h_weight[h] * val;
        }
    }
    a.scores[key] = total;
}
