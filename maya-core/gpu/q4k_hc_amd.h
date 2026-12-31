// Project Maya - Maya-Core
//
// gpu/q4k_hc_amd.h - the AMD (HIP) body of the hyper-connection stream mixer, gpu/q4k_hc.h's q4k_hc_up_mix, with each
// gate row read once for a block of tokens instead of once per token.
//
// Why: the canonical body gives one 16-lane group one output element of one token, so a chunk of T tokens reads the
// whole gate matrix T times - 4.6 GB for a 512-input chunk of this model, at the card's full read rate and still
// 217 ms of it (a fifth of the chunk). A gate row does not depend on the token, so here:
//
//   - a 16-lane group still owns one output element i of the block of 16 elements bx() * 16 .., and it now runs the
//     hc gate dots of that element for Q4_HCA_T = 16 consecutive tokens (by(): a block of 16 tokens), so a wg covers
//     16 elements x 16 tokens and reads each of their hc rows once, not once a token: 16x fewer bytes;
//   - a lane holds its 16 values of a row in registers (k = 256 = 16 segments of 16: lane l takes segment l, the one
//     segment the canonical order gives it) and multiplies them with the 16 tokens' low-rank rows - no group-local
//     memory and no barrier anywhere;
//   - the streams are the outer loop and the tokens the inner one, so the sums of a token still see their streams in
//     order 0, 1, ..., hc-1: the same additions, in the same order, as the canonical body.
//
// Numerics: the same decoded values, the same per-lane FMA chain over the same 16 values, the same q4_sum16, the same
// sigmoid-gated stream sum - bit for bit the canonical body's result (tests/maya-core/gpu_real/q4_real_hc_amd.cpp holds
// the two together on the device). It is not a fast path that trades accuracy: nothing here rounds differently.
//
// Where it runs: a HIP compilation, when n_rank (w_up.n_in) is 256 and the chunk holds at least 16 tokens (a shorter
// chunk, or a model whose low rank is not 256, keeps the canonical body). MAYA_Q4_GPU_HC16=0 keeps the canonical body
// everywhere (the A/B of the two).
//
// Specification: llama.cpp PR #33626 (commit c1ba741d), MIT - build_hc_mix of src/models/qwen4exp.cpp and the design's
// 4.6 and 5.3 (the canonical dot product). The code here is written for this engine.

#pragma once

#include "q4k_hc.h"

#define Q4_HCA_T 16  // tokens a work-group mixes at once (one per 16-lane group, 16 groups of 256 threads)
#define Q4_HCA_K 256  // the low rank whose canonical dot is exactly one segment per lane (q4_seg_len(256) = 16)

// Whether this compilation carries the body (a HIP build; the emulation, CUDA and SYCL builds keep q4k_hc_up_mix).
#if defined(Q4_GPU_HIP)
#    define Q4_HCA 1
#endif

#if defined(Q4_HCA)

// One lane's 16 values of a gate row (segment lr of 16, q4_seg_len(256) = 16 for k = 256): the canonical decoder of
// the row's blocks, the values the canonical body's q4k_hc_seg_dot<TYPE, 16> decodes.
template <uint32_t TYPE>
Q4_DEV void q4k_hca_row16(const uint8_t * row, int e0, float (&v)[16]) {
    constexpr int QK = q4d<TYPE>::QK, BYTES = q4d<TYPE>::BYTES;
    q4d<TYPE>::template run<16>(row + (uint64_t) (e0 / QK) * BYTES, e0 % QK, v);
}

template <int NT, uint32_t TYPE>
Q4_DEV void q4k_hc_up_mix_b(const q4_item & it, unsigned char * lds, const q4a_hc_mix & a) {
    static_assert(NT == 256, "q4k_hc_up_mix_b: NT = 256 (sixteen 16-lane groups, one output element each)");
    static_assert(NT / 16 == Q4_HCA_T, "q4k_hc_up_mix_b: one token per 16-lane group");
    (void) lds;
    const int  i    = it.bx() * 16 + q4_group16(it);  // the output element of this 16-group
    const int  lane = q4_lane16(it);
    const int  t0   = it.by() * Q4_HCA_T;             // this work-group's block of tokens
    const bool live = i < a.n_embd;
    float      sum[Q4_HCA_T];
    Q4_UNROLL
    for (int t = 0; t < Q4_HCA_T; ++t) {
        sum[t] = 0.0f;
    }
    for (int s = 0; s < a.hc; ++s) {
        float r[16];
        if (live) {  // stream s of element i, read and decoded once for the block's tokens
            const uint8_t * row = a.w_up.data + (uint64_t) (s * a.n_embd + i) * a.w_up.row_bytes;
            q4k_hca_row16<TYPE>(row, 16 * lane, r);
        } else {
            Q4_UNROLL
            for (int j = 0; j < 16; ++j) {
                r[j] = 0.0f;
            }
        }
        Q4_UNROLL
        for (int t = 0; t < Q4_HCA_T; ++t) {  // the same 16 values against each token's low-rank row
            const int tt = t0 + t;
            if (tt >= a.T) {
                continue;  // (every lane of the group sees the same tt: the shuffles below stay convergent)
            }
            const float4 * x   = (const float4 *) (a.lo + (int64_t) tt * a.ldl + 16 * lane);
            float          acc = 0.0f;
            Q4_UNROLL
            for (int j = 0; j < 4; ++j) {  // (four 16-byte loads, the same 16 products in the same order)
                const float4 v = x[j];
                acc            = q4_fma(r[4 * j + 0], v.x, acc);
                acc            = q4_fma(r[4 * j + 1], v.y, acc);
                acc            = q4_fma(r[4 * j + 2], v.z, acc);
                acc            = q4_fma(r[4 * j + 3], v.w, acc);
            }
            const float gate = q4_sum16(it, acc) * a.w_up.scale;
            sum[t]           = sum[t] + a.xn[(int64_t) tt * a.ldx + s * a.n_embd + i] * q4x_sigmoid(gate);
        }
    }
    if (live && lane == 0) {  // one lane of the group: all 16 hold the same bits after q4_sum16
        Q4_UNROLL
        for (int t = 0; t < Q4_HCA_T; ++t) {
            const int tt = t0 + t;
            if (tt < a.T) {
                a.mixed[(int64_t) tt * a.ldm + i] = sum[t] * (1.0f / (float) a.hc);
            }
        }
    }
}

#endif  // Q4_HCA
