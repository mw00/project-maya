// Project Maya - qwen4moe
//
// q4m_gemv1.metal - the GEMV of one column (T = 1: a decode step) over Q8_0 rows, for Apple GPUs, in place of the
// shared q4k_gemv<NT, Q8_0, 1> (gpu/q4k_gemv.h) where it applies (q4m_gemv1 in metal/q4m_backend.cpp picks it;
// MAYA_Q4M_GEMV=0 turns it off). At the decode shapes of
// Qwen4-35B-A3B on the M4 Max, the shared body waits on its loads: a lane's block arrives in 2- or 4-byte pieces as
// its address allows, so the lanes of a 16-group take both paths, and outputs of 64 to 512 rows ran at 20 to 150 GB/s.
//
//   q4m_gemv1c<NT>        the canonical path, bit for bit q4k_gemv (and q4c_gemv_row): the 16-group g of a work-group
//                         owns row r = (NT / 16) * bx + g, lane l the segments l, l + 16, ... of one Q8_0 block each
//                         (n_in a multiple of 512: q4_seg_len is 32, and every lane has n_in / 512 of them); per block
//                         the values q * d (one rounding each) into the lane's q4_fma chain in increasing order, then
//                         q4_sum16 and the epilogue (q4k_mm_store). What differs is how the bytes arrive: the block
//                         by aligned loads only (q4m_q8_ld: the same instructions in every lane), x by float4 loads.
// It reads x by float4 loads, so x must be 16-byte aligned (q4m_gemv1 checks); a weight block may sit at any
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

// the work-group size: q4m_gemv1 in metal/q4m_backend.cpp
Q4M_ENTRY_NOLDS(q4m_gemv1c_Q8_0, 64, q4a_mm, q4m_gemv1c<64>)
