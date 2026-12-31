// Project Maya - Maya-Core
//
// gpu/q4k_pfil.h - the batched prompt path's grouped expert GEMM (docs/maya-core/GPU_DESIGN.md 4.3 and 4.7, the MoE's
// prefill dispatch): one work-group per (64-row tile, tile of the dispatch's list) computes the rows of one expert
// against the tile's packed columns, with the weights decoded once into group-local memory as F16 and multiplied
// against the staged F16 columns - the F16 body's inner product (4.3), over the tile list q4k_moe_count / q4k_moe_scan
// / q4k_moe_fill build (q4a_moe::tiles, q4a_moe::counts, q4a_moe::bucket).
//
// Why it exists: the canonical grouped GEMM (q4k_gemm.h, tiles) decodes each weight row once per 4 columns, so a
// prompt pays the low-bit decoders (IQ1_S, IQ2_XXS) once per 4 slots. Here the weights are decoded once per 64-column
// tile and every column of the tile reuses them, which is what makes the routed experts affordable at a prompt; the
// tile is the dispatch's, so an expert with few slots pays only for its own columns.
//
// Arithmetic (4.3's F class, repeatable off): the weights and the columns are staged as F16 with one power-of-two
// scale per weight row and per column (so no F16 overflow; the scales are exact powers of two and are undone in the
// epilogue), the products accumulate in FP32 in a 4 x 4 micro-tile per thread, and the epilogue is the GEMV's
// (q4k_mm_store: alpha, the shared expert's column scale, the gathered row). F(2e-3) against the canonical path.
//
// Specification: llama.cpp PR #33626 (commit c1ba741d), MIT - build_moe_ffn's per-expert matmuls (llama-graph.cpp).
// The code here is written for this engine.
//
// A work-group: 256 threads = 16 x 16, thread (i, c) holding the 4 x 4 micro-tile of rows 4i .. 4i + 3 and columns
// 4c .. 4c + 3 of the block's 64 x 64 tile. Grid (ceil(n_out / 64), n_tiles).

#pragma once

#include "q4k_gemm.h"  // the decoders, q4k_row_to_f16, q4k_mm_store, q4_lds_take

#include <cstdint>
#include <string>

// The power-of-two scales of the block's tile: cs[c] for column col0 + c (1 past the tile's columns), wr[r] for row
// row0 + r (1 past n_out). Every thread takes part: thread tid reads one column's quarter and one row's quarter
// (q4k_row_absmax4), and the four quarters are combined through part[] (a maximum, so its order is free).
template <uint32_t TYPE>
Q4_DEV void q4k_pf_scales(const q4_item & it, const q4a_mm & a, const uint8_t * base, int row0, int col0, int ncol,
                          float * cs, float * wr, float * part) {
    const int tid = it.tid();
    const int j   = tid >> 2;  // this thread's column of the tile and row of the tile
    const int q   = tid & 3;   // its quarter
    const int n   = a.w.n_in;
    {
        const int t = col0 + j;
        float     m = 0.0f;
        if (j < ncol && t >= 0 && t < a.T) {
            const int32_t sl       = a.cols != nullptr ? a.cols[t] : t;
            const int32_t slot_lim = (a.max_slots > 0) ? a.max_slots : a.T;
            if (sl >= 0 && sl < slot_lim) {
                const float * x = a.x + (int64_t) sl * a.ldx;
                for (int k = q; k < n; k += 4) {
                    m = q4_max(m, q4_fabsf(x[k]));
                }
            }
        }
        part[tid] = m;
    }
    q4_sync(it);
    if (tid < 64) {
        const float m = q4_max(q4_max(part[4 * tid], part[4 * tid + 1]), q4_max(part[4 * tid + 2], part[4 * tid + 3]));
        cs[tid]       = q4k_pow2(-q4k_f16_expo(m));
    }
    q4_sync(it);
    {
        const int r = row0 + j;
        part[tid]   = (r < a.w.n_out && base != nullptr) ? q4k_row_absmax4<TYPE>(base + (uint64_t) r * a.w.row_bytes, n, q)
                                                        : 0.0f;
    }
    q4_sync(it);
    if (tid < 64) {
        const float m = q4_max(q4_max(part[4 * tid], part[4 * tid + 1]), q4_max(part[4 * tid + 2], part[4 * tid + 3]));
        wr[tid]       = q4k_pow2(-q4k_f16_expo(m));
    }
    q4_sync(it);
}

// The grouped block: rows row0 .. row0 + 63 of the tile's expert, the tile's packed columns col0 .. col0 + ncol - 1.
// Column t of the launch reads x row cols[t] and writes y row cols[t] (q4k_mm_store), so a slot's result does not
// depend on which tile it lands in.
template <int NT, uint32_t TYPE>
Q4_DEV void q4k_pf_gemm(const q4_item & it, unsigned char * lds, const q4a_mm & a) {
    static_assert(NT == Q4_GEMM_NT, "q4k_pf_gemm: NT is 256 (16 x 16 threads of a 4 x 4 micro-tile)");
    const int ti = it.by();  // the dispatch's tile
    if (a.tiles == nullptr || ti >= a.n_tiles) {
        return;
    }
    const int e    = (int) a.tiles[3 * ti + 0];
    const int col0 = (int) a.tiles[3 * ti + 1];
    const int ncol = (int) a.tiles[3 * ti + 2];
    if (e < 0 || a.max_experts <= 0 || e >= a.max_experts ||
        col0 < 0 || col0 >= a.T || ncol <= 0 || ncol > 64 ||
        (int64_t) col0 + (int64_t) ncol > (int64_t) a.T) {
        return;
    }
    const int       n    = a.w.n_in;
    const int       row0 = it.bx() * 64;
    const uint8_t * base = q4d_expert(a.w, e);
    const int       R    = Q4_GEMM_F16_R;
    const int       tid  = it.tid();
    unsigned char * p    = lds;
    uint16_t * xs = q4_lds_take<uint16_t>(p, (size_t) 64 * (size_t) (R + 2));
    uint16_t * ws = q4_lds_take<uint16_t>(p, (size_t) 64 * (size_t) (R + 2));
    float *    cs = q4_lds_take<float>(p, 64);
    float *    wr = q4_lds_take<float>(p, 64);
    float *    pt = q4_lds_take<float>(p, NT);
    const int  rr = 4 * (tid / 16);
    const int  cc = 4 * (tid % 16);
    const bool live = cc < ncol;  // a tile of fewer than 64 columns leaves the threads past it out of the products
    q4k_pf_scales<TYPE>(it, a, base, row0, col0, ncol, cs, wr, pt);
    float acc[4][4];
    Q4_UNROLL
    for (int i = 0; i < 4; ++i) {
        Q4_UNROLL
        for (int c = 0; c < 4; ++c) {
            acc[i][c] = 0.0f;
        }
    }
    for (int k0 = 0; k0 < n; k0 += R) {
        const int nr = (n - k0 < R) ? n - k0 : R;
        {  // x: this thread stages column tid / 4 of the tile, elements tid % 4, + 4, ...
            const int     c   = tid / 4;
            const float   s   = cs[c];
            const int     t   = col0 + c;
            const int32_t sl       = (c < ncol && t >= 0 && t < a.T) ? (a.cols != nullptr ? a.cols[t] : t) : -1;
            const int32_t slot_lim = (a.max_slots > 0) ? a.max_slots : a.T;
            const bool    on       = (sl >= 0 && sl < slot_lim);
            const float * src = on ? a.x + (int64_t) sl * a.ldx + k0 : a.x;
            uint16_t *    dst = xs + (size_t) c * (size_t) (R + 2);
            for (int k = tid % 4; k < nr; k += 4) {
                dst[k] = q4_f32_to_f16(on ? src[k] * s : 0.0f);
            }
        }
        {  // the weights: this thread stages row tid / 4 of the tile, its quarter of the round
            const int   r   = tid / 4;
            const int   gr  = row0 + r;
            const int   q   = tid % 4;
            const int   per = nr / 4;
            const int   k0s = q * per;
            const int   k1s = (q == 3) ? nr : (q + 1) * per;
            uint16_t *  dst = ws + (size_t) r * (size_t) (R + 2);
            if (gr < a.w.n_out && base != nullptr) {
                q4k_row_to_f16<TYPE>(base + (uint64_t) gr * a.w.row_bytes, k0 + k0s, k0 + k1s, wr[r], dst + k0s);
            } else {
                for (int k = k0s; k < k1s; ++k) {
                    dst[k] = 0;
                }
            }
        }
        q4_sync(it);
        for (int k = 0; live && k < nr; ++k) {
            float xv[4], wv[4];
            Q4_UNROLL
            for (int c = 0; c < 4; ++c) {
                xv[c] = q4_f16_to_f32(xs[(size_t) (cc + c) * (size_t) (R + 2) + k]);
            }
            Q4_UNROLL
            for (int i = 0; i < 4; ++i) {
                wv[i] = q4_f16_to_f32(ws[(size_t) (rr + i) * (size_t) (R + 2) + k]);
            }
            Q4_UNROLL
            for (int i = 0; i < 4; ++i) {
                Q4_UNROLL
                for (int c = 0; c < 4; ++c) {
                    acc[i][c] = q4_fma(wv[i], xv[c], acc[i][c]);
                }
            }
        }
        q4_sync(it);
    }
    Q4_UNROLL
    for (int i = 0; i < 4; ++i) {
        const int r = row0 + rr + i;
        if (r >= a.w.n_out || base == nullptr) {
            break;
        }
        const float ew = 1.0f / wr[rr + i];
        Q4_UNROLL
        for (int c = 0; c < 4; ++c) {
            const int t = col0 + cc + c;
            if (cc + c < ncol && t < a.T) {
                q4k_mm_store<TYPE>(a, r, t, acc[i][c] * (1.0f / cs[cc + c]) * ew);
            }
        }
    }
}

// the group-local bytes of a launch (xs and ws of a round, the two scale rows and their partial maxima)
inline size_t q4k_pf_lds() {
    const size_t r = (size_t) Q4_GEMM_F16_R + 2;
    return 2 * 64 * r * sizeof(uint16_t) + 2 * 64 * sizeof(float) + Q4_GEMM_NT * sizeof(float);
}

// the checks of a launch (before anything is queued): the grouped launch of 4.3's F16 body
void q4a_check_pf_gemm(const q4a_mm & a, const char * what);

// the launchers (gpu/q4g_pfil.cu for CUDA, HIP and the emulation)
#if defined(Q4_GPU_SYCL)
void q4s_pf_gemm(sycl::queue & q, const q4a_mm & a);
void q4s_pf_check(sycl::queue & q);
#else
void q4g_pf_gemm(q4g_stream_t s, const q4a_mm & a);
#endif
