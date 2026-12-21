// Project Maya - qwen4moe
//
// q4m_gemv1.metal - the GEMV of one column (T = 1: a decode step) over Q8_0 rows, for Apple GPUs, in place of the
// shared q4k_gemv<NT, Q8_0, 1> (gpu/q4k_gemv.h) where it applies (q4m_gemv1 in metal/q4m_backend.cpp picks it). At the
// decode shapes of Qwen4-35B-A3B on the M4 Max, the shared body waits on its loads: a lane's block arrives in 2- or
// 4-byte pieces as its address allows, so the lanes of a 16-group take both paths, and outputs of 64 to 512 rows ran at
// 20 to 150 GB/s.
//
//   q4m_gemv1c<NT>        the canonical path, bit for bit q4k_gemv (and q4c_gemv_row): the 16-group g of a work-group
//                         owns row r = (NT / 16) * bx + g, lane l the segments l, l + 16, ... of one Q8_0 block each
//                         (n_in a multiple of 512: q4_seg_len is 32, and every lane has n_in / 512 of them); per block
//                         the values q * d (one rounding each) into the lane's q4_fma chain in increasing order, then
//                         q4_sum16 and the epilogue (q4k_mm_store). What differs is how the bytes arrive: the block
//                         by aligned loads only (q4m_q8_ld: the same instructions in every lane), x by float4 loads.
//   q4m_gemv1f<NR, SG>    the fast path (set_fast; never with --repeatable, whose schedule keeps the fast switch
//                         off): ggml's Metal matrix-vector layout. A work-group of SG SIMD-groups owns NR rows; thread
//                         t of a SIMD-group takes the blocks ib = 8 sg + t / 4 + 8 SG i of each row and in them the
//                         codes 8 (t % 4) .. 8 (t % 4) + 7: a float dot of the codes with x, times d, into the row's
//                         sum (one fma); then simd_sum and the SG partial sums in SIMD-group order. FP32 x: another
//                         order than the canonical one, so other bits, within 2^-18 * sum_i |w_i x_i| of it
//                         (tests/qwen4moe/metal/test_gemv1_metal.cpp); the same bits on every run (fixed orders).
//                         Launched as NR 1, SG 4 for outputs of at most 1024 rows: of the plans measured (NR 1 to 8,
//                         SG 1 to 4, and SG 8 at NR 1) the only one that beat the canonical kernel, and only on such
//                         outputs (on the M4 Max: 260 x 8192 in 9 us against 13 to 16; 512 x 2048 even). Wider
//                         outputs run at 360 to 480 GB/s either way and keep the canonical kernel.
//
// Both read x by float4 loads, so x must be 16-byte aligned (q4m_gemv1 checks); a weight block may sit at any
// 2-byte aligned address.
//
// The Q8_0 format is ggml's (llama.cpp ggml-quants.c, MIT); the code here is written for this engine.

#include "q4_metal.h"  // first: the shared headers below need its limits
#include "../gpu/q4k_gemv.h"
#include "q4m_q8.metal"  // q4m_q8_ld

// the four codes of word cw times d (a rounding each), each into acc against x by q4_fma, in order
inline float q4m_q8_fma4(uint cw, float d, float4 xv, float acc) {
    const float4 v = float4(as_type<char4>(cw)) * d;
    acc            = q4_fma(v.x, xv.x, acc);
    acc            = q4_fma(v.y, xv.y, acc);
    acc            = q4_fma(v.z, xv.z, acc);
    acc            = q4_fma(v.w, xv.w, acc);
    return acc;
}

template <int NT>
void q4m_gemv1c(const q4_item & it, const q4a_mm & a) {
    static_assert(NT % 32 == 0, "q4m_gemv1c: whole SIMD-groups");
    const int       r    = it.bx() * (NT / 16) + q4_group16(it);
    const int       l    = q4_lane16(it);
    const uint8_t * base = q4d_expert(a.w, 0);
    const bool      live = r < a.w.n_out && base != nullptr;
    float           acc  = 0.0f;
    if (live) {
        const uint8_t * blk = base + (uint64_t) r * a.w.row_bytes + 34 * l;
        const float4 *  xs  = reinterpret_cast<const float4 *>(a.x + (int64_t) q4k_mm_col(a, 0) * a.ldx + 32 * l);
        for (int k = a.w.n_in / 512; k > 0; --k) {
            float d;
            uint  c[8];
            q4m_q8_ld(blk, d, c);
            for (int q = 0; q < 8; ++q) {
                acc = q4m_q8_fma4(c[q], d, xs[q], acc);
            }
            blk += 34 * 16;
            xs += 8 * 16;
        }
    }
    // every lane of the sub-group reduces (rule R5), rows past the end included
    acc = q4_sum16(it, acc);
    if (live && l == 0) {
        q4k_mm_store<q4::T_Q8_0>(a, r, 0, acc);
    }
}

template <int NR, int SG>
void q4m_gemv1f(const q4_item & it, unsigned char * lds, const q4a_mm & a) {
    const uint      t    = it.tid() & 31;
    const uint      sg   = it.tid() >> 5;
    const int       r0   = it.bx() * NR;
    const int       nb   = a.w.n_in / 32;
    const uint8_t * base = q4d_expert(a.w, 0);
    if (base == nullptr) {
        return;  // the whole grid leaves
    }
    const int       c  = it.by();  // the column: a launch of T columns has a work-group row each (grid y = T)
    const float *   x  = a.x + (int64_t) q4k_mm_col(a, c) * a.ldx + 8 * (t & 3);
    const int       ix = (int) (t >> 2);
    const uint8_t * rows[NR];  // the thread's 8 codes in block 0 of each row (rows past the end read the last row)
    for (int r = 0; r < NR; ++r) {
        const int rr = r0 + r < a.w.n_out ? r0 + r : a.w.n_out - 1;
        rows[r]      = base + (uint64_t) rr * a.w.row_bytes + 2 + 8 * (t & 3);
    }
    float sum[NR];
    for (int r = 0; r < NR; ++r) {
        sum[r] = 0.0f;
    }
    for (int ib = (int) sg * 8 + ix; ib < nb; ib += 8 * SG) {
        const float4 * xp = reinterpret_cast<const float4 *>(x + 32 * ib);
        const float4   x0 = xp[0], x1 = xp[1];
        for (int r = 0; r < NR; ++r) {
            const uint8_t * p   = rows[r] + 34 * ib;  // 2-byte aligned
            const bool      mid = (((uintptr_t) p) & 3u) != 0u;
            const uint *    p4  = reinterpret_cast<const uint *>(((uintptr_t) p) & ~(uintptr_t) 3);
            const uint      w0 = p4[0], w1 = p4[1];
            const uint      w2 = *reinterpret_cast<const ushort *>(p + 6);
            const uint      c0 = mid ? ((w0 >> 16) | (w1 << 16)) : w0;
            const uint      c1 = mid ? ((w1 >> 16) | (w2 << 16)) : w1;
            const float     d  = (float) *reinterpret_cast<const half *>(p - 2 - 8 * (t & 3));
            const float     s = metal::dot(float4(as_type<char4>(c0)), x0) + metal::dot(float4(as_type<char4>(c1)), x1);
            sum[r]            = metal::fma(s, d, sum[r]);
        }
    }
    for (int r = 0; r < NR; ++r) {
        sum[r] = metal::simd_sum(sum[r]);
    }
    if (SG > 1) {  // the SIMD-groups' partial sums, added in SIMD-group order by SIMD-group 0
        float * red = reinterpret_cast<float *>(lds);
        if (t == 0) {
            for (int r = 0; r < NR; ++r) {
                red[sg * NR + r] = sum[r];
            }
        }
        q4_sync(it);
        if (sg != 0) {
            return;
        }
        for (int r = 0; r < NR; ++r) {
            float v = red[r];
            for (int g = 1; g < SG; ++g) {
                v += red[g * NR + r];
            }
            sum[r] = v;
        }
    }
    for (int r = 0; r < NR; ++r) {
        if ((int) t == r && r0 + r < a.w.n_out) {
            q4k_mm_store<q4::T_Q8_0>(a, r0 + r, c, sum[r]);
        }
    }
}

// the work-group sizes and plans: q4m_gemv1 in metal/q4m_backend.cpp
Q4M_ENTRY_NOLDS(q4m_gemv1c_Q8_0, 64, q4a_mm, q4m_gemv1c<64>)
Q4M_ENTRY(q4m_gemv1f_Q8_0, 128, q4a_mm, q4m_gemv1f<1, 4>)
