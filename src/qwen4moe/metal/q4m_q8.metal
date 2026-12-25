// Project Maya - qwen4moe
//
// q4m_q8.metal - the aligned load of one Q8_0 block that the Q8_0 GEMVs of metal/q4m_gemv1.metal (T = 1) and
// metal/q4m_gemvmc.metal (2 to 8 columns) share. The Q8_0 format is ggml's (llama.cpp ggml-quants.c, MIT); the code
// here is written for this engine.

#pragma once

#include "q4_metal.h"  // first: the shared headers below need its limits
#include "../gpu/q4k_gemv.h"

// One Q8_0 block at a 2-byte aligned address b (34 bytes: d as FP16, then 32 int8 codes): d, and the codes as 8
// little-endian words. Aligned loads only, the same in every lane whatever the block's address (the shared decoder
// loads a block in 2- or 4-byte pieces as its address allows, so the lanes of a 16-group take both paths): a ushort
// for d, the 8 words from the codes' start rounded down to a word, a ushort for the last two codes; when the codes
// start in the middle of a word, each word is put together from two (funnel shift).
inline void q4m_q8_ld(const uint8_t * b, thread float & d, thread uint (&c)[8]) {
    const bool   mid = (((uintptr_t) b) & 3u) == 0u;  // the codes start 2 bytes into a word
    const uint * p   = reinterpret_cast<const uint *>(((uintptr_t) (b + 2)) & ~(uintptr_t) 3);
    uint         w[9];
    Q4_UNROLL
    for (int m = 0; m < 8; ++m) {
        w[m] = p[m];
    }
    w[8] = *reinterpret_cast<const ushort *>(b + 32);
    d    = q4d_f16(*reinterpret_cast<const ushort *>(b));
    Q4_UNROLL
    for (int m = 0; m < 8; ++m) {
        c[m] = mid ? ((w[m] >> 16) | (w[m + 1] << 16)) : w[m];
    }
}
