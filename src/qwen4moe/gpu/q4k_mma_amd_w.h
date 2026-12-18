// Project Maya - qwen4moe
//
// gpu/q4k_mma_amd_w.h - the wide AMD matrix-unit GEMM of the prompt's dense projections (docs/qwen4moe/GPU_DESIGN.md
// 4.3): the same arithmetic and the same bar as gpu/q4k_mma_amd.h's body (F16 values, one power-of-two scale per
// weight row and per activation column, F32 sums of the 16 x 16 x 16 units, class F 2e-3), at a tile four times as
// wide, because on a Radeon the body of q4k_mma_amd.h is bound by what it does per product rather than by the
// products:
//
//   - its wave keeps one 16-row x 32-column rectangle, so it loads three 16-value operands from group-local memory
//     per two products; a wave of this body keeps 32 rows x 64 columns, eight products per five operands (measured
//     on gfx1151: 11.4 -> 25.4 TFLOP/s of the same staged tiles);
//   - a 64-column tile decodes every weight row once per output column tile, i.e. T / 64 times over a chunk, and
//     stages every activation column once per output row tile; here a tile is 256 columns wide, so a chunk of 512
//     inputs decodes the row twice rather than eight times.
//
// A work-group: 256 threads = 8 waves, wave w the rows 32 * (w & 1) (two 16-row tiles) and the columns
// 64 * (w >> 1) (four 16-column tiles). K in rounds of 32 values, two 16-value steps; two threads stage each weight
// row's round and each activation column's (sixteen values each), so all 64 rows and 256 columns of the block are in
// group-local memory at once. Grid (ceil(n_out / 64), ceil(T / 256)).
//
// Specification: llama.cpp PR #33626 (commit c1ba741d), MIT - the shapes and the per-column scaling are 4.3's; the
// tile is this engine's. The code here is written for this engine.

#pragma once

#include "q4k_gemm.h"

#include "q4k_amd_mma.h"

#define Q4W_M 64
#define Q4W_N 256
#define Q4W_RK 32
#define Q4W_STR (Q4W_RK + 8)

// the group-local bytes of a launch: the weight tile, the activation tile, the two scale arrays and the activation
// columns' partial maxima (four quarters each); a target without wave32 matrix units runs q4k_gemm_f16 through the
// same entry, so the larger of the two
constexpr size_t q4g_gemm_mma_w_lds() {
    const size_t mine = (size_t) (Q4W_M + Q4W_N) * Q4W_STR * sizeof(uint16_t) +
                        (size_t) (Q4W_M + Q4W_N + 4 * Q4W_N) * sizeof(float);
    const size_t f16 = (size_t) 2 * 64 * (Q4_GEMM_F16_R + 2) * sizeof(uint16_t) +
                       (size_t) (2 * 64 + Q4_GEMM_NT) * sizeof(float);
    return mine > f16 ? mine : f16;
}

template <int NT, uint32_t TYPE>
Q4_DEV void q4k_gemm_mma_amd_w(const q4_item & it, unsigned char * lds, const q4a_mm & a) {
#if defined(Q4_MMA_AMD_WMMA)
    static_assert(NT == Q4_GEMM_NT, "q4k_gemm_mma_amd_w: NT is 256");
    const int       n     = a.w.n_in;
    const int       row0  = it.bx() * Q4W_M;
    const int       col0  = it.by() * Q4W_N;
    const int       ncol  = (a.T - col0 < Q4W_N) ? (a.T - col0) : Q4W_N;
    const int       tid   = it.tid();
    const uint8_t * base  = q4d_expert(a.w, 0);
    unsigned char * p     = lds;
    uint16_t *      ws    = q4_lds_take<uint16_t>(p, (size_t) Q4W_M * Q4W_STR);
    uint16_t *      xs    = q4_lds_take<uint16_t>(p, (size_t) Q4W_N * Q4W_STR);
    float *         cs    = q4_lds_take<float>(p, Q4W_N);
    float *         wr    = q4_lds_take<float>(p, Q4W_M);
    if (ncol <= 0) {
        return;
    }
    const int wv   = q4_warp_id(it);
    const int lane = (int) q4_lane(it);
    const int sr = tid >> 1;  // this thread's row of the weight tile and column of the activation tile
    const int sh = tid & 1;   // its half of the round (sixteen values)
    {   // the activation columns' scales: the caller's if it passed them (gpu/q4g_gemm.cu's q4g_csx, one pass a
        // launch), else a wave a column with its lanes on consecutive values - coalesced, where four threads a column
        // each striding by four values cost this launch 22% of its time on gfx1151 (measured). Both compute the same
        // set's largest |x|, so the scale is bit for bit the same.
        if (a.csx != nullptr) {
            if (tid < Q4W_N) {
                cs[tid] = col0 + tid < a.T ? a.csx[col0 + tid] : 1.0f;
            }
        } else {
            for (int c = wv; c < Q4W_N; c += 8) {
                float m = 0.0f;
                if (c < ncol) {
                    const float * x = a.x + (int64_t) q4k_mm_col(a, col0 + c) * a.ldx;
                    for (int k = lane; k < n; k += 32) {
                        m = q4_max(m, q4_fabsf(x[k]));
                    }
                }
                m = q4_warp_max(it, m);
                if (lane == 0) {
                    cs[c] = q4k_pow2(-q4k_f16_expo(m));
                }
            }
        }
    }
    if (tid < Q4W_M) {  // a thread a weight row: its bound from the blocks' scale fields
        const int r = row0 + tid;
        wr[tid]     = q4k_pow2(-q4k_f16_expo((r < a.w.n_out && base != nullptr)
                                                 ? q4p_row_absmax<TYPE>(base + (uint64_t) r * a.w.row_bytes, n)
                                                 : 0.0f));
    }
    q4_sync(it);
    const int row = lane & 15;       // this lane's row of A, column of B and column of D
    const int hi  = lane >> 4;       // its half of the wave
    const int rt  = 32 * (wv & 1);   // this wave's first row of the block
    const int ct  = 64 * (wv >> 1);  // its first column
    q4_wmma_f8 acc[2][4];
    Q4_UNROLL
    for (int i = 0; i < 2; ++i) {
        Q4_UNROLL
        for (int j = 0; j < 4; ++j) {
            Q4_UNROLL
            for (int q = 0; q < 8; ++q) {
                acc[i][j][q] = 0.0f;
            }
        }
    }
    for (int k0 = 0; k0 < n; k0 += Q4W_RK) {
        const int nr = (n - k0 < Q4W_RK) ? n - k0 : Q4W_RK;
        const int k  = k0 + 16 * sh;
        const int nv = (k0 + nr - k < 16) ? (k0 + nr - k) : 16;
        if (tid < 2 * Q4W_M) {  // the weights: sixteen values of half sh of row sr
            const int      gr  = row0 + sr;
            uint16_t *     dst = ws + (size_t) sr * Q4W_STR + 16 * sh;
            const uint8_t *rp  = base != nullptr ? base + (uint64_t) gr * a.w.row_bytes : nullptr;
            if (gr < a.w.n_out && rp != nullptr && nv > 0) {
                q4p_row16<TYPE>(rp, k, nv, wr[sr], dst);
            } else {
                Q4_UNROLL
                for (int i = 0; i < 8; ++i) {
                    ((uint32_t *) dst)[i] = 0;
                }
            }
        }
        {  // the activation columns: two passes of sixteen values of half sh of column c
            Q4_UNROLL
            for (int q = 0; q < 2; ++q) {
                const int  c   = 128 * q + sr;
                uint16_t * dst = xs + (size_t) c * Q4W_STR + 16 * sh;
                if (c < ncol && nv > 0) {
                    const float   s   = cs[c];
                    const float * src = a.x + (int64_t) q4k_mm_col(a, col0 + c) * a.ldx + k;
                    Q4_UNROLL
                    for (int i = 0; i < 16; ++i) {
                        dst[i] = (i < nv) ? q4_f32_to_f16(src[i] * s) : (uint16_t) 0;
                    }
                } else {
                    Q4_UNROLL
                    for (int i = 0; i < 8; ++i) {
                        ((uint32_t *) dst)[i] = 0;
                    }
                }
            }
        }
        q4_sync(it);
        for (int kk = 0; kk < nr; kk += 16) {
            const q4_wmma_h16 af0 = q4p_frag(ws + (size_t) (rt + row) * Q4W_STR + kk);
            const q4_wmma_h16 af1 = q4p_frag(ws + (size_t) (rt + 16 + row) * Q4W_STR + kk);
            Q4_UNROLL
            for (int j = 0; j < 4; ++j) {
                const q4_wmma_h16 bf = q4p_frag(xs + (size_t) (ct + 16 * j + row) * Q4W_STR + kk);
                acc[0][j]            = q4p_mma(af0, bf, acc[0][j], hi);
                acc[1][j]            = q4p_mma(af1, bf, acc[1][j], hi);
            }
        }
        q4_sync(it);  // the next round overwrites the tiles
    }
    // The epilogue. The accumulator's own layout would store one 4-byte value per lane at a stride of a.ldy (a lane's
    // register i is D[row][col l % 16]), i.e. thirty-two separate transactions per instruction: on gfx1151 that store
    // alone was 26% of this body's time. Here a column strip of 64 columns (the rows of the two waves that own it) is
    // transposed through group-local memory, and the whole work-group stores it with one lane per row - a warp's
    // thirty-two values are one 128-byte line. The value each element gets is unchanged: acc * (1/cs) * (1/wr), the
    // reciprocals of the same two powers of two (exact, so hoisting them changes no bit).
    {
        q4_sync(it);  // every wave has finished reading cs and wr
        cs[tid] = 1.0f / cs[tid];
        if (tid < Q4W_M) {
            wr[tid] = 1.0f / wr[tid];
        }
        q4_sync(it);
        constexpr int RS = 65;                 // the strip's row stride in floats: 16 lanes of a column hit 16 banks
        float *       tb = (float *) xs;       // 64 columns x 65 values (16.6 KiB of the staged tiles' room)
        for (int s = 0; s < 4; ++s) {          // the four column strips of the block
            q4_sync(it);
            if ((wv >> 1) == s) {              // the two waves that own this strip lay their 32 rows x 64 columns out
                Q4_UNROLL
                for (int a_i = 0; a_i < 2; ++a_i) {
                    Q4_UNROLL
                    for (int j = 0; j < 4; ++j) {
                        Q4_UNROLL
                        for (int i = 0; i < 8; ++i) {
                            const int dr = q4p_mma_row(i, hi);
                            const int rr = 32 * (wv & 1) + 16 * a_i + dr;  // the row of the strip: 0 .. 63
                            tb[(16 * j + row) * RS + rr] = acc[a_i][j][i] * cs[64 * s + 16 * j + row] * wr[rr];
                        }
                    }
                }
            }
            q4_sync(it);
            if (base != nullptr) {             // the whole work-group stores it: a lane a row, a warp a column
                const int lane2 = lane;
                const int warp2 = wv;
                for (int c = warp2; c < 64; c += 8) {
                    const int t = col0 + 64 * s + c;
                    for (int rr = lane2; rr < Q4W_M; rr += 32) {
                        const int r = row0 + rr;
                        if (t < a.T && r < a.w.n_out) {
                            q4k_mm_store<TYPE>(a, r, t, tb[c * RS + rr]);
                        }
                    }
                }
            }
        }
    }
#else
    q4k_gemm_f16<NT, TYPE>(it, lds, a);  // no matrix units for wave32 RDNA on this target: the tested F16 body
#endif
}
