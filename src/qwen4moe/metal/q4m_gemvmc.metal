// Project Maya - qwen4moe
//
// q4m_gemvmc.metal - the GEMV of 2 to 8 columns (a verify step of drafts, a short prompt cut) over Q8_0 rows, for
// Apple GPUs, in place of the shared q4k_gemv<NT, Q8_0, TC> (gpu/q4k_gemv.h) where it applies (q4m_gemv in
// metal/q4m_backend.cpp picks it). Bit for bit q4k_gemv:
//
//   q4m_gemvmc_q8_<TC>_<R>   q4m_gemvmc_q8<64, TC, R>, TC the launch's T (2 to 8: a column it does not have costs a
//                            third of the kernel's time at T = 3 and more at 5 to 7, measured on the M4 Max, so no
//                            column is padded), or TC = 1 with a work-group row a column (grid y = T, column
//                            by(): at outputs of up to 1024 rows, where a lane of 3 to 8 columns measured 2 to 3 times
//                            slower than the T = 1 kernels): the 16-group g of a work-group owns the R rows
//                            R * (4 * bx + g) + k, lane l the segments l, l + 16, ... of one Q8_0 block each (n_in a
//                            multiple of 512: q4_seg_len is 32); per block the values q * d (one rounding each, the
//                            decoder's), then for each column t, in increasing order, q4_fma into the chain of
//                            (row, t); then q4_sum16 per (row, column) and the epilogue (q4k_mm_store), lane t storing
//                            column t. Each value is decoded once for the TC columns, each x value loaded once for the
//                            R rows. The block arrives by aligned word loads (the same instructions in every lane; a
//                            34-byte block is only 2-byte aligned), x by float4 loads.
//
// x must be 16-byte aligned with a leading dimension a multiple of 4 (q4m_gemv checks). The Q8_0 format is ggml's
// (llama.cpp ggml-quants.c, MIT); the code here is written for this engine.

#include "q4_metal.h"  // first: the shared headers below need its limits
#include "../gpu/q4k_gemv.h"
#include "q4m_q8.metal"  // q4m_q8_ld

template <int NT, int TC, int R>
void q4m_gemvmc_q8(const q4_item & it, unsigned char * lds, const q4a_mm & a) {
    static_assert(NT % 32 == 0, "q4m_gemvmc_q8: whole SIMD-groups");
    static_assert(TC >= 1 && TC <= 8, "q4m_gemvmc_q8: TC is 1 to 8");
    (void) lds;
    const int       r0   = R * (it.bx() * (NT / 16) + q4_group16(it));
    const int       l    = q4_lane16(it);
    const int       c0   = it.by() * TC;  // the work-group's first column (a launch of several column groups)
    const uint8_t * base = q4d_expert(a.w, 0);
    bool            live[R];
    const uint8_t * blk[R];
    float           acc[R][TC];
    Q4_UNROLL
    for (int k = 0; k < R; ++k) {
        live[k] = r0 + k < a.w.n_out && base != nullptr;
        blk[k]  = base + (uint64_t) (live[k] ? r0 + k : 0) * a.w.row_bytes + 34 * l;
        Q4_UNROLL
        for (int t = 0; t < TC; ++t) {
            acc[k][t] = 0.0f;
        }
    }
    const float4 * xs[TC];
    Q4_UNROLL
    for (int t = 0; t < TC; ++t) {
        xs[t] = reinterpret_cast<const float4 *>(a.x + (int64_t) q4k_mm_col(a, c0 + t) * a.ldx + 32 * l);
    }
    if (live[0]) {  // (a row past the end reads row 0 and stores nothing)
        for (int nb = a.w.n_in / 512; nb > 0; --nb) {
            float d[R];
            uint  c[R][8];
            Q4_UNROLL
            for (int k = 0; k < R; ++k) {
                q4m_q8_ld(blk[k], d[k], c[k]);
            }
            Q4_UNROLL
            for (int q = 0; q < 8; ++q) {
                float4 v[R];
                Q4_UNROLL
                for (int k = 0; k < R; ++k) {
                    v[k] = float4(as_type<char4>(c[k][q])) * d[k];
                }
                Q4_UNROLL
                for (int t = 0; t < TC; ++t) {
                    const float4 xv = xs[t][q];
                    Q4_UNROLL
                    for (int k = 0; k < R; ++k) {
                        acc[k][t] = q4_fma(v[k].x, xv.x, acc[k][t]);
                        acc[k][t] = q4_fma(v[k].y, xv.y, acc[k][t]);
                        acc[k][t] = q4_fma(v[k].z, xv.z, acc[k][t]);
                        acc[k][t] = q4_fma(v[k].w, xv.w, acc[k][t]);
                    }
                }
            }
            Q4_UNROLL
            for (int k = 0; k < R; ++k) {
                blk[k] += 34 * 16;
            }
            Q4_UNROLL
            for (int t = 0; t < TC; ++t) {
                xs[t] += 8 * 16;
            }
        }
    }
    // every lane of the sub-group reduces (rule R5), rows past the end included
    Q4_UNROLL
    for (int k = 0; k < R; ++k) {
        Q4_UNROLL
        for (int t = 0; t < TC; ++t) {
            const float y = q4_sum16(it, acc[k][t]);
            if (live[k] && l == t && c0 + t < a.T) {
                q4k_mm_store<q4::T_Q8_0>(a, r0 + k, c0 + t, y);
            }
        }
    }
}

// 64 threads a work-group (four 16-groups), one or two rows a 16-group (q4m_gemv in metal/q4m_backend.cpp picks)
constant constexpr int q4m_gemvmc_nt = 64;
#define Q4M_GEMVMC_Q8(TC, R) \
    Q4M_ENTRY(q4m_gemvmc_q8_##TC##_##R, q4m_gemvmc_nt, q4a_mm, q4m_gemvmc_q8<q4m_gemvmc_nt, TC, R>)
Q4M_GEMVMC_Q8(1, 1) Q4M_GEMVMC_Q8(2, 1) Q4M_GEMVMC_Q8(3, 1) Q4M_GEMVMC_Q8(4, 1) Q4M_GEMVMC_Q8(5, 1) Q4M_GEMVMC_Q8(6, 1) Q4M_GEMVMC_Q8(7, 1)
Q4M_GEMVMC_Q8(8, 1)
Q4M_GEMVMC_Q8(2, 2) Q4M_GEMVMC_Q8(3, 2) Q4M_GEMVMC_Q8(4, 2) Q4M_GEMVMC_Q8(5, 2) Q4M_GEMVMC_Q8(6, 2) Q4M_GEMVMC_Q8(7, 2)
Q4M_GEMVMC_Q8(8, 2)
#undef Q4M_GEMVMC_Q8
