// Project Maya - qwen4moe
//
// q4k_gemm.h - the GEMM kernels, T > 8 columns (docs/qwen4moe/GPU_DESIGN.md 4.3; the argument struct q4a_mm is in
// gpu/q4a_mm.h): y[t][r] = epilogue(row r of w . x[t]) for the T columns of x, the epilogues of the GEMV (4.2).
//
//   q4k_gemm<NT, TYPE>       the canonical path: bit for bit the GEMV's column. A token's result does not depend on T
//                            or on its place in the batch, so every output is the GEMV's dot of row r with column t:
//                            lane l of a 16-group runs the q4_fma chain of slot l over the segments l, l + 16, ... of
//                            Lr = q4_seg_len(n_in) values in increasing order (rule R1, 5.3), and the group combines
//                            the 16 chains with q4_sum16. Bit for bit q4c_gemv_row (q4_canon.h) at every sub-group width
//                            and every backend (class B), column by column (7.3).
//   q4k_gemm_f16<NT, TYPE>   the fast path (repeatable off): decode the round's weights and activations to F16 in
//                            group-local memory with one power-of-two scale per weight row and per activation column
//                            (so no F16 overflow: 4.3), multiply them into FP32 accumulators of a 4 x 4 tile, and undo
//                            the scales in the epilogue. F(2e-3) against the canonical path (4.0's F class, N(2e-3)).
//                            This is the body the vendor tensor-core files replace with their own inner product
//                            (gpu/q4k_mma_nv.h, gpu/q4k_mma_amd.h, sycl/q4s_xmx.h), and the path a device without
//                            tensor cores runs.
//
// The tile. 4.3 asks for a work-group tile of 64 rows x 64 columns with a 4 x 4 micro-tile per thread and one chain
// accumulator per output. Sixteen chains per output and 16 outputs per thread are 256 accumulators per thread, not
// the 16 a 4 x 4 micro-tile holds, and its two staged halves (64 rows and 64 columns of 16 * (Lr + 1) floats, 33.8 KB
// each at Lr = 8, 132 KB at Lr = 32) exceed Q4_LDS_MAX = 48 KiB from Lr = 8 on. This implementation keeps the design's
// chain structure, micro-tile and canonical order in a tile that fits: a work-group of NT = 256 threads (16 groups of
// 16) computes 16 rows x 16 columns, group g the 4 rows 4 * (g & 3) .. + 3 and the 4 columns 4 * (g >> 2) .. + 3, each
// thread the 16 accumulators of its lane's chain slot for the group's 4 x 4 micro-tile. The group stages the round's
// x tile in group-local memory (16 columns of 16 segments of Lr + 1 floats, the + 1 so that the 16 lanes, each reading
// its own segment, read 16 different banks; 33.8 KB at Lr = 32) and
// decodes each weight row it owns in registers: one decoded value then serves the thread's 4 columns, and the round is
// the GEMV's 16 segments, so every lane carries work in every round. F16 keeps the design's 64 x 64 tile: there one
// thread owns its 16 outputs alone (no chain split), so 256 threads x 16 outputs = 64 rows x 64 columns, and both
// halves of the round fit in group-local memory as F16 (2 x 64 x (R + 2) uint16_t, R = 128).
//
// Shapes. T >= 1 (the backend gives T <= 8 to the GEMV, 4.2); n_out >= 0; n_in a multiple of the type's block. Columns
// past T and rows past n_out are computed and not stored. The weight is a 2-D view (q4d_expert(w, 0); an absent
// expert leaves y unwritten). Columns read x row cols[t] and write y row cols[t] when cols is set, and q4_epi_col
// indexes col_scale by the launch column t (as q4a_mm.h and the GEMV).
//
// Grouped launch (4.7, the MoE prefill). With q4a_mm::tiles the canonical path is the grouped GEMM the design gives
// gate / up and down: tiles[3 * i .. + 2] is (expert, first packed column, columns <= 64) of tile i, the work-group's
// rows come from expert tiles[3 * i] (q4d_expert), its columns are the packed columns first .. first + columns - 1
// (cols: the token of each slot), and grid.y is 4 * n_tiles - four 16-column blocks per tile, so the same body with
// the same chain order computes every slot: a slot's result still does not depend on where it lands in the list.
//
// Specification: every projection is ggml_mul_mat of the weight with FP32 activations (llama.cpp PR #33626,
// build_lora_mm, graph.cpp:1908); the epilogues are the graph's next ops (qwen4exp.cpp:384-393, :1271). The fast
// path's shapes and its per-column power-of-two scale are 4.3's. The code here is written for this engine.

#pragma once

#include "q4k_gemv.h"  // q4k_mm_store, q4k_mm_col, q4k_min_seg, and through it the decoders and q4_gpu.h

#include <cstdint>
#include <string>

// the work-group size of every GEMM launch (rule R4: the launchers launch exactly NT threads). NT = 256 is 16 groups
// of 16 lanes, the tile above.
#define Q4_GEMM_NT 256

// values of K in one round of the F16 path (a multiple of 4 and of the 16-wide K step of a tensor-core fragment)
#define Q4_GEMM_F16_R 128

// The canonical path's round: 16 segments, one per lane, 16 * Lr values of K (R <= 512).
Q4_HD int q4k_gemm_round(int L) {
    return 16 * L;
}

// The staged x tile's column stride in floats: 16 segments of L + 1. Value k of a column's round sits at k + k / L, so
// the 16 lanes, which read the same place of their 16 segments, read 16 different banks. At most 16 * 16 * 33 floats
// (33.8 KB) for the tile.
Q4_HD int q4k_gemm_xcol(int L) {
    return 16 * (L + 1);
}

// ----------------------------------------------------------------------------------------------------------------
// the canonical path

// The products of one weight row's segment [b0, b1) into acc[0 .. 3], the thread's 4 columns of the round. The values
// are decoded in chunks of CH, as q4k_gemv_dot decodes them (CH = 32 for segments of 32 values, else the type's
// smallest segment length), and x comes from the round's group-local tile at xs[(c0 + c) * xc] (xc = q4k_gemm_xcol(L)).
template <uint32_t TYPE, int CH>
Q4_DEV void q4k_gemm_row(const uint8_t * row, int b0, int b1, int kx0, const float * xs, int xc, int c0,
                         float (&acc)[4]) {
    using D = q4d<TYPE>;
    for (int e = b0; e < b1;) {
        const int left = b1 - e;
        if (CH > 1 && D::QK == 1 && left < CH) {  // the short tail of an element-type row, value by value
            for (int e1 = e; e1 < b1; ++e1) {
                float w[1];
                D::template run<1>(row + (uint64_t) e1 * D::BYTES, 0, w);
                const int kx = kx0 + (e1 - b0);
                Q4_UNROLL
                for (int c = 0; c < 4; ++c) {
                    acc[c] = q4_fma(w[0], xs[(c0 + c) * xc + kx], acc[c]);
                }
            }
            return;
        }
        float w[CH];
        D::template run<CH>(row + (uint64_t) (e / D::QK) * D::BYTES, e % D::QK, w);
        const int nch = (left < CH) ? left : CH;
        for (int j = 0; j < nch; ++j) {
            const int kx = kx0 + (e - b0) + j;
            Q4_UNROLL
            for (int c = 0; c < 4; ++c) {
                acc[c] = q4_fma(w[j], xs[(c0 + c) * xc + kx], acc[c]);
            }
        }
        e += CH;
    }
}

template <int NT, uint32_t TYPE>
Q4_DEV void q4k_gemm(const q4_item & it, unsigned char * lds, const q4a_mm & a) {
    static_assert(NT == Q4_GEMM_NT, "q4k_gemm: NT is 256 (16 groups of 16 lanes)");
    const int g    = q4_group16(it);  // 0 .. 15: the 4 rows 4 * (g & 3), the 4 columns 4 * (g >> 2)
    const int l    = q4_lane16(it);   // this lane's chain slot of every output of the group
    const int tid  = it.tid();
    const int r0   = it.bx() * 16 + 4 * (g & 3);
    // A grouped launch (4.7) gives one work-group 16 of the at most 64 columns of one tile: it.by() is 4 * tile + block,
    // the rows are the expert's (tiles[3 * tile] = expert, tiles[3 * tile + 1] = its first packed column) and its
    // columns are that first one .. + tiles[3 * tile + 2] - 1 of the packed list (cols: the token of every slot).
    const int     ti   = a.tiles != nullptr ? (int) (it.by() >> 2) : 0;
    const int     nb   = a.tiles != nullptr ? (int) (it.by() & 3) : (int) it.by();  // the work-group's 16-column block
    const int     nlim = a.tiles != nullptr ? (int) a.tiles[3 * ti + 2] - nb * 16 : 16;  // its columns (<= 16)
    const int     tc   = (a.tiles != nullptr ? (int) a.tiles[3 * ti + 1] : 0) + nb * 16;  // its first packed column
    const int     t0   = 4 * (g >> 2);  // this group's first column of the block
    if (nlim <= 0) {
        return;  // a block past the tile's last column; uniform across the work-group (no barrier was passed)
    }
    const int       n    = a.w.n_in;
    const int       L    = q4_seg_len(n);
    const int       nseg = (n + L - 1) / L;
    const int       R    = q4k_gemm_round(L);
    const uint8_t * base = q4d_expert(a.w, a.tiles != nullptr ? (int) a.tiles[3 * ti] : 0);
    unsigned char * p    = lds;
    const int       XC   = q4k_gemm_xcol(L);
    float *         xs   = q4_lds_take<float>(p, (size_t) 16 * (size_t) XC);
    float           acc[4][4];
    Q4_UNROLL
    for (int i = 0; i < 4; ++i) {
        Q4_UNROLL
        for (int c = 0; c < 4; ++c) {
            acc[i][c] = 0.0f;
        }
    }
    for (int s0 = 0; s0 < nseg; s0 += 16) {
        const int e0 = s0 * L;
        const int nr = (n - e0 < R) ? n - e0 : R;
        // stage the round's x tile: this thread stages column tid / 16 of the tile, its elements tid % 16, + 16, ...
        {
            const int     cS  = tid / 16;
            const int     ts  = tc + cS;
            const float * src = a.x + (int64_t) q4k_mm_col(a, ts) * a.ldx + e0;
            float *       dst = xs + (size_t) cS * (size_t) XC;
            for (int k = tid % 16; k < nr; k += 16) {
                dst[k + k / L] = (cS < nlim && ts < a.T) ? src[k] : 0.0f;
            }
        }
        q4_sync(it);
        // this lane's segment: s = s0 + l, the 16 segments of the round belong to the 16 lanes (an expert that is
        // not on this device has no rows to read; its outputs are left unwritten, as in the GEMV)
        const int s = s0 + l;
        if (s < nseg && base != nullptr) {
            const int b0  = s * L;
            const int b1  = (n - b0 < L) ? n : b0 + L;
            const int kx0 = l * (L + 1);  // the segment's place in the tile (b0 - e0 = l * L values in)
            // rows past the end are guarded, not left with a break: the OpenCL CPU device's sub-group 32 build lost
            // stores of the row after such a break (a group of 16 whose 4 rows straddle n_out)
            Q4_UNROLL
            for (int i = 0; i < 4; ++i) {
                const int r = r0 + i;
                if (r < a.w.n_out) {
                    const uint8_t * row = base + (uint64_t) r * a.w.row_bytes;
                    if (L == 32) {
                        q4k_gemm_row<TYPE, 32>(row, b0, b1, kx0, xs, XC, t0, acc[i]);
                    } else {
                        q4k_gemm_row<TYPE, q4k_min_seg<q4d<TYPE>::QK>::L>(row, b0, b1, kx0, xs, XC, t0, acc[i]);
                    }
                }
            }
        }
        q4_sync(it);  // the next round overwrites the tile
    }
    // every lane of the 16-group combines (rule R5), rows and columns past the end included
    Q4_UNROLL
    for (int i = 0; i < 4; ++i) {
        Q4_UNROLL
        for (int c = 0; c < 4; ++c) {
            acc[i][c] = q4_sum16(it, acc[i][c]);
        }
    }
    if (l == 0 && base != nullptr) {
        Q4_UNROLL
        for (int i = 0; i < 4; ++i) {
            const int r = r0 + i;
            Q4_UNROLL
            for (int c = 0; c < 4; ++c) {
                const int t = tc + t0 + c;
                if (r < a.w.n_out && t0 + c < nlim && t < a.T) {
                    q4k_mm_store<TYPE>(a, r, t, acc[i][c]);
                }
            }
        }
    }
}

// ----------------------------------------------------------------------------------------------------------------
// the F16 fast path

// 2^e as a float, for the powers of two the scaling here makes (|e| <= 127; the caller clamps)
Q4_DEV float q4k_pow2(int e) {
    const uint32_t u = (uint32_t) (e + 127) << 23;
    return q4_as_f32(u);
}

// The smallest e >= 0 with m * 2^-e <= 2^14 (m a finite float >= 0), so an F16 can hold the scaled value: m's
// exponent above 2^14, plus one when m is not a power of two (m in (2^(14+f), 2^(15+f)) needs e = f + 1), else 0.
Q4_DEV int q4k_f16_expo(float m) {
    const uint32_t u = q4_as_u32(m);
    const int      e = (int) ((u >> 23) & 0xffu) - (127 + 14) + ((u & 0x7fffffu) != 0u ? 1 : 0);
    return e > 0 ? e : 0;
}

// The largest |value| of the chunks q, q + 4, q + 8, ... of one weight row (the row's F16 scale, a quarter of it: four
// threads share a row): chunks of 32 values, or single values for the element types.
template <uint32_t TYPE>
Q4_DEV float q4k_row_absmax4(const uint8_t * row, int n, int q) {
    using D = q4d<TYPE>;
    float m = 0.0f;
    if (D::QK == 1) {
        for (int e = q; e < n; e += 4) {
            float v[1];
            D::template run<1>(row + (uint64_t) e * D::BYTES, 0, v);
            m = q4_max(m, q4_fabsf(v[0]));
        }
        return m;
    }
    const int CQ = 32;
    if constexpr (D::QK >= CQ) {
        for (int e = q * CQ; e < n; e += 4 * CQ) {
            float v[CQ];
            D::template run<CQ>(row + (uint64_t) (e / D::QK) * D::BYTES, e % D::QK, v);
            for (int j = 0; j < CQ; ++j) {
                m = q4_max(m, q4_fabsf(v[j]));
            }
        }
    }
    return m;
}

// The activation columns' power-of-two scales (4.3's per-column scaling) into a.y[0 .. a.T): a 16-lane group owns a
// column and its lanes read consecutive values, so the tile's reads are coalesced, and the maximum is the width-
// independent q4_max16. The AMD prompt bodies read these instead of computing them again in every row tile of the
// weight (at the first projection of a 512-input chunk that is 192 passes over the whole activation tile: measured at
// 22% of the launch on gfx1151); the backend launches it once above a prompt GEMM and a grouped expert GEMM.
template <int NT>
Q4_DEV void q4k_csx_body(const q4_item & it, const q4a_mm & a) {
    const int tid = it.tid();
    const int c   = (int) it.bx() * (NT / 16) + (tid >> 4);
    float     m   = 0.0f;
    if (c < a.T) {
        const float * x = a.x + (int64_t) q4k_mm_col(a, c) * a.ldx;
        for (int k = tid & 15; k < a.w.n_in; k += 16) {
            m = q4_max(m, q4_fabsf(x[k]));
        }
    }
    m = q4_max16(it, m);
    if ((tid & 15) == 0 && c < a.T) {
        a.y[c] = q4k_pow2(-q4k_f16_expo(m));
    }
}

// The power-of-two scales of a 64 x 64 tile (4.3), with every one of the NT = 256 threads: four per column of x (its
// elements q, q + 4, ...) and four per weight row (q4k_row_absmax4), the four maxima combined through part (256 floats
// of group-local memory; a maximum does not depend on the order, so the scales are those of one thread per column and
// per row). cs[c] = 2^-e of column c of the tile, wr[r] = 2^-e of its row r (1 past the end). Ends with a barrier.
template <uint32_t TYPE>
Q4_DEV void q4k_gemm_scales(const q4_item & it, const q4a_mm & a, const uint8_t * base, float * cs, float * wr,
                            float * part) {
    const int tid = it.tid();
    const int j   = tid >> 2;  // this thread's column of x and row of w
    const int q   = tid & 3;   // its quarter
    const int n   = a.w.n_in;
    if (a.csx == nullptr) {  // the columns' largest |x|: four threads a column (the caller's scales when it passed them)
        const int t = it.by() * 64 + j;
        float     m = 0.0f;
        if (t < a.T) {
            const float * x = a.x + (int64_t) q4k_mm_col(a, t) * a.ldx;
            for (int k = q; k < n; k += 4) {
                m = q4_max(m, q4_fabsf(x[k]));
            }
        }
        part[tid] = m;
        q4_sync(it);
    }
    if (tid < 64) {
        const int t = it.by() * 64 + tid;
        cs[tid]     = a.csx != nullptr
                          ? (t < a.T ? a.csx[t] : 1.0f)
                          : q4k_pow2(-q4k_f16_expo(
                                q4_max(q4_max(part[4 * tid], part[4 * tid + 1]), q4_max(part[4 * tid + 2], part[4 * tid + 3]))));
    }
    q4_sync(it);
    {
        const int r = it.bx() * 64 + j;
        part[tid]   = (r < a.w.n_out && base != nullptr)
                          ? q4k_row_absmax4<TYPE>(base + (uint64_t) r * a.w.row_bytes, n, q)
                          : 0.0f;
    }
    q4_sync(it);
    if (tid < 64) {
        const float m = q4_max(q4_max(part[4 * tid], part[4 * tid + 1]), q4_max(part[4 * tid + 2], part[4 * tid + 3]));
        wr[tid]       = q4k_pow2(-q4k_f16_expo(m));
    }
    q4_sync(it);
}

// n values of one weight row, from element k0, into F16 at dst, scaled by s: chunks of 8 values through the decoder
// (the decoder's values are exact, so the chunking is free), a value at a time where 8 of them do not stay inside one
// block or past the end of the row.
template <uint32_t TYPE>
Q4_DEV void q4k_row_to_f16(const uint8_t * row, int k0, int k1, float s, uint16_t * dst) {
    using D = q4d<TYPE>;
    int k   = k0;
    while (k < k1) {
        if (D::QK > 1 && k1 - k >= 8 && (k % 8) == 0) {
            float v[8];
            D::template run<8>(row + (uint64_t) (k / D::QK) * D::BYTES, k % D::QK, v);
            Q4_UNROLL
            for (int j = 0; j < 8; ++j) {
                dst[k - k0 + j] = q4_f32_to_f16(v[j] * s);
            }
            k += 8;
        } else {
            float v[1];
            D::template run<1>(row + (uint64_t) k * D::BYTES, 0, v);
            dst[k - k0] = q4_f32_to_f16(v[0] * s);
            ++k;
        }
    }
}

// one round of the F16 path: stage x (64 columns of the tile) and the weights (64 rows) as F16, then multiply the
// thread's 4 x 4 micro-tile. xs / ws have stride R + 2 (4-byte aligned rows of F16).
template <int NT, uint32_t TYPE>
Q4_DEV void q4k_gemm_f16(const q4_item & it, unsigned char * lds, const q4a_mm & a) {
    static_assert(NT == Q4_GEMM_NT, "q4k_gemm_f16: NT is 256 (16 x 16 threads of a 4 x 4 micro-tile)");
    const int       tid  = it.tid();
    const int       n    = a.w.n_in;
    const uint8_t * base = q4d_expert(a.w, 0);
    unsigned char * p    = lds;
    const int       R    = Q4_GEMM_F16_R;
    uint16_t * xs = q4_lds_take<uint16_t>(p, (size_t) 64 * (size_t) (R + 2));
    uint16_t * ws = q4_lds_take<uint16_t>(p, (size_t) 64 * (size_t) (R + 2));
    float *    cs = q4_lds_take<float>(p, 64);  // 2^-e of each column of the tile
    float *    wr = q4_lds_take<float>(p, 64);  // 2^-e of each row of the tile
    float *    pt = q4_lds_take<float>(p, NT);  // the scales' partial maxima
    const int  rr = 4 * (tid / 16);             // this thread's first row of the tile
    const int  cc = 4 * (tid % 16);             // this thread's first column of the tile
    // one power-of-two scale per column of x and per row of w: the smallest e >= 0 that brings the largest |value| to
    // 2^14 or below (4.3)
    q4k_gemm_scales<TYPE>(it, a, base, cs, wr, pt);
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
        // x: this thread stages column tid / 4, elements tid % 4, + 4, ...
        {
            const int     c   = tid / 4;
            const int     t   = it.by() * 64 + c;
            const float   s   = cs[c];
            const float * src = a.x + (int64_t) q4k_mm_col(a, t) * a.ldx + k0;
            uint16_t *    dst = xs + (size_t) c * (size_t) (R + 2);
            for (int k = tid % 4; k < nr; k += 4) {
                dst[k] = q4_f32_to_f16(t < a.T ? src[k] * s : 0.0f);
            }
        }
        // the weights: this thread stages row tid / 4, the values of one quarter of the round
        {
            const int   r  = tid / 4;
            const int   gr = it.bx() * 64 + r;
            const int   q  = tid % 4;
            const int   per = nr / 4;
            const int   k0s = q * per;
            const int   k1s = (q == 3) ? nr : (q + 1) * per;
            uint16_t *  dst = ws + (size_t) r * (size_t) (R + 2);
            if (gr < a.w.n_out && base != nullptr) {
                // k0 + k0s .. k0 + k1s: the decoder indexes the row's blocks by the absolute element index
                q4k_row_to_f16<TYPE>(base + (uint64_t) gr * a.w.row_bytes, k0 + k0s, k0 + k1s, wr[r], dst + k0s);
            } else {
                for (int k = k0s; k < k1s; ++k) {
                    dst[k] = 0;
                }
            }
        }
        q4_sync(it);
        for (int k = 0; k < nr; ++k) {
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
        q4_sync(it);  // the next round overwrites the tiles
    }
    Q4_UNROLL
    for (int i = 0; i < 4; ++i) {
        const int r = it.bx() * 64 + rr + i;
        if (r >= a.w.n_out || base == nullptr) {
            break;
        }
        const float ew = 1.0f / wr[rr + i];  // 2^e, exact (a power of two)
        Q4_UNROLL
        for (int c = 0; c < 4; ++c) {
            const int t = it.by() * 64 + cc + c;
            if (t < a.T) {
                q4k_mm_store<TYPE>(a, r, t, acc[i][c] * (1.0f / cs[cc + c]) * ew);
            }
        }
    }
}

// Fast thin-N F16/F32 prefill GEMM (T >= 16, n_out <= 32, n_in % 8 == 0, ldx % 4 == 0, epi == none):
// Grid: (ceil(T / 8), n_out), NT = 256 (8 warps = 8 tokens sharing weight row r in L1).
template <int NT, bool IS_F16>
Q4_DEV void q4k_gemm_thin(const q4_item & it, unsigned char * lds, const q4a_mm & a) {
    static_assert(NT == 256, "q4k_gemm_thin: NT = 256");
    const int tid = it.tid();
    const int w32 = tid >> 5;
    const int l32 = tid & 31;
    const int t   = it.bx() * 8 + w32;
    const int r   = it.by();
    const int D8  = a.w.n_in >> 3;
    float *   sh  = q4_lds_take<float>(lds, 16u);
    float     acc = 0.0f;

    if (t < a.T && r < a.w.n_out) {
        const float4 * x4 = reinterpret_cast<const float4 *>(a.x + (size_t) t * (size_t) a.ldx);
        if constexpr (IS_F16) {
            const uint4 * w8 = reinterpret_cast<const uint4 *>(a.w.data + (uint64_t) r * a.w.row_bytes);
            for (int c = l32; c < D8; c += 32) {
                const uint4  pk = q4_ldcs_u4(w8 + c);
                const float2 f0 = q4_f16x2_to_f32x2(pk.x);
                const float2 f1 = q4_f16x2_to_f32x2(pk.y);
                const float2 f2 = q4_f16x2_to_f32x2(pk.z);
                const float2 f3 = q4_f16x2_to_f32x2(pk.w);
                const float4 x0 = x4[2 * c];
                const float4 x1 = x4[2 * c + 1];
                acc = q4_fma(x0.x, f0.x, acc);
                acc = q4_fma(x0.y, f0.y, acc);
                acc = q4_fma(x0.z, f1.x, acc);
                acc = q4_fma(x0.w, f1.y, acc);
                acc = q4_fma(x1.x, f2.x, acc);
                acc = q4_fma(x1.y, f2.y, acc);
                acc = q4_fma(x1.z, f3.x, acc);
                acc = q4_fma(x1.w, f3.y, acc);
            }
        } else {
            const float4 * w4 = reinterpret_cast<const float4 *>(a.w.data + (uint64_t) r * a.w.row_bytes);
            for (int c = l32; c < D8; c += 32) {
                const float4 w0 = w4[2 * c];
                const float4 w1 = w4[2 * c + 1];
                const float4 x0 = x4[2 * c];
                const float4 x1 = x4[2 * c + 1];
                acc = q4_fma(x0.x, w0.x, acc);
                acc = q4_fma(x0.y, w0.y, acc);
                acc = q4_fma(x0.z, w0.z, acc);
                acc = q4_fma(x0.w, w0.w, acc);
                acc = q4_fma(x1.x, w1.x, acc);
                acc = q4_fma(x1.y, w1.y, acc);
                acc = q4_fma(x1.z, w1.z, acc);
                acc = q4_fma(x1.w, w1.w, acc);
            }
        }
    }

    float s = q4_sum16(it, acc);
    if constexpr (Q4_WARP >= 32) {
        (void) sh;
        s += q4_shfl_xor(it, s, 16);
    } else {
        if ((l32 & 15) == 0) {
            sh[w32 * 2 + (l32 >> 4)] = s;
        }
        q4_sync(it);
        if (l32 == 0) {
            s += sh[w32 * 2 + 1];
        }
        q4_sync(it);
    }
    if (t < a.T && r < a.w.n_out && l32 == 0) {
        a.y[(size_t) t * (size_t) a.ldy + (size_t) r] = s;
    }
}

// ----------------------------------------------------------------------------------------------------------------
// host side of the launchers (gpu/q4g_gemm.cu, sycl/q4s_gemm.cpp)

// The checks of a GEMM launch, before anything is queued; what: "gemm" (the canonical path) or "gemm_f16" (the fast
// one, which also reads x at least n_in floats per row). The GEMV's q4a_check_mm of 4.2 is the same check with T <= 8
// and the q8 rows; this one is written here because q4a_mm.h belongs to G2 and the GEMM takes T > 8. Throws
// q4::error naming what is wrong.
inline void q4a_check_gemm(const q4a_mm & a, const char * what) {
    int         qk = 0, bytes = 0;
    std::string why;
    if (!q4d_block_of(a.w.type, qk, bytes)) {
        why = "no decoder for this type";
    } else if (a.w.n_in <= 0 || a.w.n_out < 0 || a.w.n_in % qk != 0) {
        why = "n_in must be a positive multiple of the block size";
    } else if (a.w.row_bytes != (uint64_t) (a.w.n_in / qk) * (uint64_t) bytes) {
        why = "row_bytes does not match the type and n_in";
    } else if (a.T < 1 || a.T > 65535) {
        why = "T must be 1 to 65535";
    } else if (a.tiles != nullptr && (a.n_tiles <= 0 || a.cols == nullptr)) {
        why = "a grouped launch (tiles) needs n_tiles > 0 and cols";
    } else if (a.tiles != nullptr && a.n_tiles > 16383) {
        why = "n_tiles must be at most 16383 (a grouped launch has 4 * n_tiles work-groups in y, R4)";
    } else if (a.tiles != nullptr && std::string(what) != "gemm") {
        why = "a grouped launch (tiles) runs on the canonical path only";
    } else if (a.tiles == nullptr && a.n_tiles != 0) {
        why = "n_tiles is set but tiles is not";
    } else if (a.x == nullptr || a.y == nullptr || (a.w.data == nullptr && a.w.experts == nullptr)) {
        why = "missing x, y or weight";
    } else if (a.ldx < a.w.n_in) {
        why = "ldx is smaller than a row of x";
    } else if (a.epi < q4_epi_none || a.epi > q4_epi_scale_silu_lo) {
        why = "unknown epilogue";
    } else if (a.epi == q4_epi_col && a.col_scale == nullptr) {
        why = "q4_epi_col needs col_scale";
    } else if (a.epi == q4_epi_scale_silu_lo && (a.n_lo < 0 || a.n_lo > a.w.n_out)) {
        why = "n_lo must be 0 to n_out";
    } else if (a.epi == q4_epi_scale_silu_lo && a.y2 != nullptr &&
               (a.ldy < a.n_lo || a.ldy2 < a.w.n_out - a.n_lo)) {
        why = "ldy or ldy2 is smaller than its rows of y";
    } else if (!(a.epi == q4_epi_scale_silu_lo && a.y2 != nullptr) && a.ldy < a.w.n_out) {
        why = "ldy is smaller than a row of y";
    }
    if (!why.empty()) {
        throw q4::error(std::string(what) + ": " + why + " (type " + std::to_string(a.w.type) + ", n_in " +
                        std::to_string(a.w.n_in) + ", n_out " + std::to_string(a.w.n_out) + ", T " +
                        std::to_string(a.T) + ")");
    }
}

// the launchers (gpu/q4g_gemm.cu for CUDA, HIP and the emulation; sycl/q4s_gemm.cpp for SYCL):
//   q4g_gemm / q4s_gemm          the canonical path, every type of Q4_WTYPES, T >= 1; bit for bit the GEMV's column
//   q4g_gemm_f16 / q4s_gemm_f16  the F16 fast path (repeatable off), F(2e-3) against the canonical path
//   q4g_gemm_mma / q4s_gemm_mma  the vendor tensor-core path where the target has one (gpu/q4k_mma_nv.h,
//                                gpu/q4k_mma_amd.h, sycl/q4s_xmx.h), else the F16 path: the same tile, the same bar
//   q4*g_gemm_supported(type)    a canonical GEMM for the type
//   q4*g_gemm_mma_supported()    the device runs a matrix-unit body of this compilation (read from the device)
//   q4*g_gemm_check()            at context creation (rule R4): every instance the launchers use runs NT threads
#if defined(Q4_GPU_SYCL)
void q4s_gemm(sycl::queue & q, const q4a_mm & a);
void q4s_gemm_f16(sycl::queue & q, const q4a_mm & a);
void q4s_gemm_mma(sycl::queue & q, const q4a_mm & a);
bool q4s_gemm_supported(uint32_t type);
bool q4s_gemm_mma_supported();
void q4s_gemm_check(sycl::queue & q);
#else
void q4g_gemm(q4g_stream_t s, const q4a_mm & a);
void q4g_gemm_f16(q4g_stream_t s, const q4a_mm & a);
void q4g_gemm_mma(q4g_stream_t s, const q4a_mm & a);
void q4g_gemm_thin(q4g_stream_t s, const q4a_mm & a);
bool q4g_gemm_supported(uint32_t type);
bool q4g_gemm_mma_supported();
void q4g_gemm_check();
#endif
