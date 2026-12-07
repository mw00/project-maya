// Project Maya - qwen4moe
//
// q4k_mma_nv.h - the NVIDIA tensor-core GEMM (docs/qwen4moe/GPU_DESIGN.md 4.3): the F16 fast path of gpu/q4k_gemm.h
// with the 16 x 16 x 16 inner product on the matrix units of the SM instead of FP32 multiplies in registers.
//
// The staging is q4k_gemm_f16's, unchanged: one power-of-two scale per weight row and per activation column (so no F16
// overflow: 2^-e brings the largest |value| to 2^14 or below and the epilogue multiplies 2^e back, which is what an
// epilogue can undo, 4.3), the round's weights and activations decoded to F16 into group-local memory, FP32
// accumulators, the epilogue of q4k_mm_store. The bar is therefore the F16 path's: F(2e-3) against the canonical path.
// Only the inner product changes, and the tile is the same 64 rows x 64 columns, so a launch shape and a work-group
// size are the same for every path (and a target without matrix units falls back to the F16 twin under the same grid).
//
// Targets:
//   sm_70 (Volta, the V100s) - WMMA fragments: matrix_a 16 x 16 x 16 F16 row_major over the weight rows, matrix_b
//     16 x 16 x 16 F16 col_major over the activation columns (load_matrix_sync's col_major B reads B[n][k], which is
//     one x column's round of K), FP32 accumulator. The compiler lowers the fragments to HMMA.
//   sm_80 and later - the same fragments, which the backend lowers to the mma.sync.aligned.m16n8k16 instruction of
//     Ampere and later: 4.3's shape. BF16 fragments (F(1e-2)) are not used: F16 runs at the same rate on these SMs
//     and carries the tighter bar of the two.
//   everything else - a CUDA target below sm_70, the emulation, and the HIP/SYCL compilations of this header - the
//     body is q4k_gemm_f16 of q4k_gemm.h, so every target compiles and one code path is the tested twin (7.3).
//
// Tile: NT = 256 = 8 warps of 32 lanes; warp w computes the 16 rows of row tile (w & 3) against the 32 columns of
// column tiles (w >> 2) * 2 and + 1 of a 64 row x 64 column tile, so the group has 16 of the 16 x 16 tiles of the
// design's tile. K in rounds of RK = 64 values, four 16-wide steps. Group-local memory: 64 weight rows and 64
// activation columns of (RK + 8) F16 (the + 8 makes a row stride a multiple of 8, which load_matrix_sync requires),
// the two scale arrays, and 2 x 16 x 16 FP32 per warp for the epilogue. 34.5 KiB.
//
// Specification: llama.cpp PR #33626 (MIT) - the shapes and the per-column scaling are 4.3's; the tile and the staging
// are this engine's. The code here is written for this engine.

#pragma once

#include "q4k_gemm.h"

#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU)
#    include <mma.h>  // nvcuda::wmma, and through crt/mma.h the F16 type
#endif

// values of K per round, the row stride of the staged F16 tiles, and the number of 16 x 16 tiles a warp computes
#define Q4_MMA_NV_RK 64
#define Q4_MMA_NV_STRIDE (Q4_MMA_NV_RK + 8)
#define Q4_MMA_NV_TILES 2

// group-local memory at a 32-byte boundary (load_matrix_sync reads its rows aligned)
template <class T>
Q4_DEV T * q4k_lds_take32(unsigned char *& p, size_t n) {
    uintptr_t a = (uintptr_t) p;
    a           = (a + 31u) & ~(uintptr_t) 31u;
    T * r       = reinterpret_cast<T *>(a);
    p           = reinterpret_cast<unsigned char *>(a) + ((n * sizeof(T) + 31u) & ~(size_t) 31u);
    return r;
}

template <int NT, uint32_t TYPE>
Q4_DEV void q4k_gemm_mma_nv(const q4_item & it, unsigned char * lds, const q4a_mm & a) {
#if defined(Q4_GPU_CUDA) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    static_assert(NT == Q4_GEMM_NT, "q4k_gemm_mma_nv: NT is 256 (8 warps)");
    static_assert(Q4_WARP == 32, "q4k_gemm_mma_nv: a CUDA warp is 32 lanes");
    namespace wm = nvcuda::wmma;
    const int       tid  = it.tid();
    const int       n    = a.w.n_in;
    const uint8_t * base = q4d_expert(a.w, 0);
    unsigned char * p    = lds;
    uint16_t * ws = q4k_lds_take32<uint16_t>(p, (size_t) 64 * Q4_MMA_NV_STRIDE);  // 64 weight rows
    uint16_t * xs = q4k_lds_take32<uint16_t>(p, (size_t) 64 * Q4_MMA_NV_STRIDE);  // 64 activation columns
    float *    cs = q4_lds_take<float>(p, 64);                                    // 2^-e of each column of x
    float *    wr = q4_lds_take<float>(p, 64);                                    // 2^-e of each row of w
    float *    cb = q4_lds_take<float>(p, (size_t) 8 * Q4_MMA_NV_TILES * 256);    // the warps' 16 x 16 results
    const int wrp = q4_warp_id(it);
    wm::fragment<wm::accumulator, 16, 16, 16, float> c[Q4_MMA_NV_TILES];
    Q4_UNROLL
    for (int j = 0; j < Q4_MMA_NV_TILES; ++j) {
        wm::fill_fragment(c[j], 0.0f);
    }
    const int rt = (wrp & 3) * 16;   // this warp's first row of the tile
    const int ct = (wrp >> 2) * 32;  // this warp's first column of the tile (two 16-wide tiles)
    bool      used_fast_f16 = false;
    if constexpr (TYPE == q4::T_F16) {
        if ((n & 63) == 0 && (a.ldx & 3) == 0 && a.cols == nullptr && base != nullptr) {
            used_fast_f16 = true;
            // Fast F16 weight path: weights are already valid FP16 (wr = 1.0f, zero weight-scan pass); compute activation
            // column power-of-two scales with coalesced float4 loads and stream weights/activations via uint4/float4.
            {
                const int j = tid >> 2;
                const int q = tid & 3;
                const int t = it.by() * 64 + j;
                float     m = 0.0f;
                if (t < a.T) {
                    const float4 * x4 = reinterpret_cast<const float4 *>(a.x + (int64_t) t * a.ldx);
                    const int      n4 = n >> 2;
                    for (int k = q; k < n4; k += 4) {
                        const float4 v = x4[k];
                        m              = q4_max(m, q4_max(q4_max(q4_fabsf(v.x), q4_fabsf(v.y)),
                                                          q4_max(q4_fabsf(v.z), q4_fabsf(v.w))));
                    }
                }
                m = q4_max(m, q4_shfl_xor(it, m, 1));
                m = q4_max(m, q4_shfl_xor(it, m, 2));
                if (q == 0) {
                    cs[j] = q4k_pow2(-q4k_f16_expo(m));
                    wr[j] = 1.0f;
                }
            }
            q4_sync(it);

            const int        wr0 = tid >> 3;
            const int        wr1 = (tid + NT) >> 3;
            const int        wck = (tid & 7) << 3;
            const int        gr0 = it.bx() * 64 + wr0;
            const int        gr1 = it.bx() * 64 + wr1;
            const uint16_t * wp0 =
                gr0 < a.w.n_out ? (reinterpret_cast<const uint16_t *>(base + (uint64_t) gr0 * a.w.row_bytes) + wck)
                                : nullptr;
            const uint16_t * wp1 =
                gr1 < a.w.n_out ? (reinterpret_cast<const uint16_t *>(base + (uint64_t) gr1 * a.w.row_bytes) + wck)
                                : nullptr;

            uint4 vw0 = wp0 != nullptr ? *reinterpret_cast<const uint4 *>(wp0) : make_uint4(0u, 0u, 0u, 0u);
            uint4 vw1 = wp1 != nullptr ? *reinterpret_cast<const uint4 *>(wp1) : make_uint4(0u, 0u, 0u, 0u);

            for (int k0 = 0; k0 < n; k0 += Q4_MMA_NV_RK) {
                *reinterpret_cast<uint4 *>(ws + (size_t) wr0 * Q4_MMA_NV_STRIDE + wck) = vw0;
                *reinterpret_cast<uint4 *>(ws + (size_t) wr1 * Q4_MMA_NV_STRIDE + wck) = vw1;

                Q4_UNROLL
                for (int u = 0; u < 4; ++u) {
                    const int idx = tid + u * NT;
                    const int col = idx >> 4;
                    const int ck  = (idx & 15) << 2;
                    const int t   = it.by() * 64 + col;
                    uint2     vh  = make_uint2(0u, 0u);
                    if (t < a.T) {
                        const float  s  = cs[col];
                        const float4 xv = *reinterpret_cast<const float4 *>(a.x + (int64_t) t * a.ldx + k0 + ck);
                        vh              = make_uint2(q4_f32x2_to_f16x2(xv.x * s, xv.y * s),
                                                     q4_f32x2_to_f16x2(xv.z * s, xv.w * s));
                    }
                    *reinterpret_cast<uint2 *>(xs + (size_t) col * Q4_MMA_NV_STRIDE + ck) = vh;
                }
                q4_sync(it);

                uint4 nw0 = make_uint4(0u, 0u, 0u, 0u);
                uint4 nw1 = make_uint4(0u, 0u, 0u, 0u);
                if (k0 + Q4_MMA_NV_RK < n) {
                    if (wp0 != nullptr) {
                        nw0 = *reinterpret_cast<const uint4 *>(wp0 + k0 + Q4_MMA_NV_RK);
                    }
                    if (wp1 != nullptr) {
                        nw1 = *reinterpret_cast<const uint4 *>(wp1 + k0 + Q4_MMA_NV_RK);
                    }
                }
                Q4_UNROLL
                for (int k = 0; k < Q4_MMA_NV_RK; k += 16) {
                    wm::fragment<wm::matrix_a, 16, 16, 16, __half, wm::row_major> af;
                    wm::load_matrix_sync(af, reinterpret_cast<const __half *>(ws + (size_t) rt * Q4_MMA_NV_STRIDE + k),
                                         Q4_MMA_NV_STRIDE);
                    Q4_UNROLL
                    for (int j = 0; j < Q4_MMA_NV_TILES; ++j) {
                        wm::fragment<wm::matrix_b, 16, 16, 16, __half, wm::col_major> bf;
                        wm::load_matrix_sync(
                            bf, reinterpret_cast<const __half *>(xs + (size_t) (ct + 16 * j) * Q4_MMA_NV_STRIDE + k),
                            Q4_MMA_NV_STRIDE);
                        wm::mma_sync(c[j], af, bf, c[j]);
                    }
                }
                vw0 = nw0;
                vw1 = nw1;
                q4_sync(it);
            }
        }
    }
    if (!used_fast_f16) {
        // the scales of the tile, as q4k_gemm_f16 computes them (cb is free until the epilogue: the partial maxima)
        q4k_gemm_scales<TYPE>(it, a, base, cs, wr, cb);
        for (int k0 = 0; k0 < n; k0 += Q4_MMA_NV_RK) {
            const int nr = (n - k0 < Q4_MMA_NV_RK) ? n - k0 : Q4_MMA_NV_RK;
            // the weights: this thread stages row tid / 4, one quarter of the round
            {
                const int  r   = tid / 4;
                const int  gr  = it.bx() * 64 + r;
                const int  q   = tid % 4;
                const int  per = nr / 4;
                const int  r16 = (nr + 15) & ~15;  // the K steps go in 16s: [nr, r16) is zeroed, not left from the last round
                uint16_t * dst = ws + (size_t) r * Q4_MMA_NV_STRIDE;
                if (gr < a.w.n_out && base != nullptr) {
                    // k0 + q * per ..: the decoder indexes the row's blocks by the absolute element index
                    q4k_row_to_f16<TYPE>(base + (uint64_t) gr * a.w.row_bytes, k0 + q * per,
                                         k0 + ((q == 3) ? nr : (q + 1) * per), wr[r], dst + q * per);
                } else {
                    for (int k = q * per; k < ((q == 3) ? nr : (q + 1) * per); ++k) {
                        dst[k] = 0;
                    }
                }
                for (int k = nr + q; k < r16; k += 4) {
                    dst[k] = 0;
                }
            }
            // the activations: this thread stages column tid / 4, its elements tid % 4, + 4, ...
            {
                const int     c   = tid / 4;
                const int     t   = it.by() * 64 + c;
                const float   s   = cs[c];
                const int     r16 = (nr + 15) & ~15;
                const float * src = a.x + (int64_t) q4k_mm_col(a, t) * a.ldx + k0;
                uint16_t *    dst = xs + (size_t) c * Q4_MMA_NV_STRIDE;
                for (int k = tid % 4; k < nr; k += 4) {
                    dst[k] = q4_f32_to_f16(t < a.T ? src[k] * s : 0.0f);
                }
                for (int k = nr + (tid % 4); k < r16; k += 4) {
                    dst[k] = 0;
                }
            }
            q4_sync(it);
            for (int k = 0; k < nr; k += 16) {
                wm::fragment<wm::matrix_a, 16, 16, 16, __half, wm::row_major> af;
                wm::load_matrix_sync(af, reinterpret_cast<const __half *>(ws + (size_t) rt * Q4_MMA_NV_STRIDE + k),
                                     Q4_MMA_NV_STRIDE);
                Q4_UNROLL
                for (int j = 0; j < Q4_MMA_NV_TILES; ++j) {
                    wm::fragment<wm::matrix_b, 16, 16, 16, __half, wm::col_major> bf;
                    wm::load_matrix_sync(
                        bf, reinterpret_cast<const __half *>(xs + (size_t) (ct + 16 * j) * Q4_MMA_NV_STRIDE + k),
                        Q4_MMA_NV_STRIDE);
                    wm::mma_sync(c[j], af, bf, c[j]);
                }
            }
            q4_sync(it);  // the next round overwrites the tiles
        }
    }
    // each tile's 16 x 16 results through the epilogue: 8 outputs per lane, row major
    Q4_UNROLL
    for (int j = 0; j < Q4_MMA_NV_TILES; ++j) {
        float * buf = cb + (size_t) (wrp * Q4_MMA_NV_TILES + j) * 256;
        wm::store_matrix_sync(buf, c[j], 16, wm::mem_row_major);
        q4_sync(it);
        const int lane = q4_lane(it);
        for (int o = lane; o < 256; o += 32) {
            const int r = it.bx() * 64 + rt + o / 16;
            const int t = it.by() * 64 + ct + 16 * j + o % 16;
            if (r < a.w.n_out && t < a.T && base != nullptr) {
                const float ew = 1.0f / wr[rt + o / 16];
                const float ex = 1.0f / cs[ct + 16 * j + o % 16];
                q4k_mm_store<TYPE>(a, r, t, buf[o] * ex * ew);
            }
        }
        q4_sync(it);
    }
#else
    q4k_gemm_f16<NT, TYPE>(it, lds, a);  // no matrix units on this target: the tested F16 twin (4.3, 7.3)
#endif
}
