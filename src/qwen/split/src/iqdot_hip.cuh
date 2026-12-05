// src/iqdot_hip.cuh - HIP decode dots of IQ3_S, IQ3_XXS and IQ2_S weights against Q8_1 activations (split engine, AMD multi-GPU).
//
// Written from the packet spec (phaseA-tests/clean/P2-INTERFACES.md 2.13) and FORMAT-SPEC Part II sections 15 and 16.  Replaces iqdot_hip.cuh.
//
// One call returns the partial dot of ONE sub-block (32 weights, s = iqs / 2) with bq8_1[s]:
//     result = ((float) d_w * (float) d_a) * (float) sumi
// d_w the weight block's half scale, d_a the low half of bq8_1[s].ds, sumi an int built from P, the exact integer sum over the 32 elements
// of (grid value x sign) x q_i, with the sub-block scale applied IN INTEGERS (C truncating division; this is the bit contract):
//     IQ3_S    sumi = P * (1 + 2 * nibble)
//     IQ3_XXS  sumi = (ls * P + P / 2) / 2                      ls = the sub-block word >> 28
//     IQ2_S    sumi = (P0 * ls0 + P1 * ls1 + (P0 + P1) / 2) / 4  P0 elements 0..15, P1 elements 16..31
//
// Signs: the four (or eight) sign bits of a run are spread to one byte each, and a grid byte g (never 0: the grids hold 1..62) becomes
// -g by (g ^ 0xFF) + 1, so the signed grid word is (g ^ m) + u with u = 0x01 in the bytes to negate and m = 0xFF there: no compare, no
// per-byte subtract, no carry between bytes.  The products then run through qd_dp4a.
#pragma once

#if FNX_HIP

namespace fnx {
namespace {

// bit j (0..3) of `bits` -> byte j = 0x01 (the multiplier puts bit j at bit 8 j; no two partial products meet, so nothing carries)
static __device__ __forceinline__ unsigned sgn_ones(unsigned bits) { return (bits * 0x00204081u) & 0x01010101u; }

// the signed grid word: bytes of g negated where u has 0x01
static __device__ __forceinline__ int sgn_apply(unsigned g, unsigned u) { return (int) ((g ^ (u * 0xFFu)) + u); }

// sign byte of a 7-bit sign index: bit 7 makes the byte's one-bits even (FORMAT-SPEC section 15)
static __device__ __forceinline__ unsigned sgn_byte7(unsigned v) { return v | ((__popc(v) & 1u) << 7); }

static __device__ __forceinline__ float sub_scale(const unsigned char* blk, const block_q8_1* y, int s, int sumi) {
    const float dw = __half2float(__ushort_as_half((unsigned short) (blk[0] | (blk[1] << 8))));
    const float da = __half2float(__low2half(y[s].ds));
    const float dd = dw * da;
    return dd * (float) sumi;
}

static __device__ __forceinline__ float fnx_vec_dot_iq3_s_q8_1(const void* __restrict__ vbq, const block_q8_1* __restrict__ bq8_1, const int& kbx,
                                                               const int& iqs) {
    const unsigned char* blk = (const unsigned char*) vbq + (size_t) kbx * sizeof(block_iq3_s);
    const int s = iqs >> 1;
    const unsigned char* qs = blk + 2;
    const unsigned qlo = (unsigned) get_int_b2(qs, 2 * s), qhi = (unsigned) get_int_b2(qs, 2 * s + 1);   // grid index low bytes of the 8 runs
    const unsigned qh = blk[66 + s];                                                                      // their ninth bits
    const unsigned sg = (unsigned) get_int_b2(blk + 74, s);                                                // 32 sign bits, 4 per run
    const int* q8 = (const int*) bq8_1[s].qs;
    int p = 0;
#pragma unroll
    for (int l = 0; l < 8; ++l) {
        const unsigned lowbyte = ((l < 4 ? qlo : qhi) >> (8 * (l & 3))) & 0xFFu;
        const unsigned idx = lowbyte | (((qh >> l) & 1u) << 8);
        const int w = sgn_apply(iq3s_grid[idx], sgn_ones((sg >> (4 * l)) & 0xFu));
        p = qd_dp4a(w, get_int_b4(q8, l), p);
    }
    const unsigned sc = blk[106 + (s >> 1)];
    const int nib = (int) ((s & 1) ? (sc >> 4) : (sc & 0xFu));
    return sub_scale(blk, bq8_1, s, p * (1 + 2 * nib));
}

static __device__ __forceinline__ float fnx_vec_dot_iq3_xxs_q8_1(const void* __restrict__ vbq, const block_q8_1* __restrict__ bq8_1, const int& kbx,
                                                                 const int& iqs) {
    const unsigned char* blk = (const unsigned char*) vbq + (size_t) kbx * sizeof(block_iq3_xxs);
    const int s = iqs >> 1;
    const unsigned char* qs = blk + 2;
    const unsigned g0 = (unsigned) get_int_b2(qs, 2 * s), g1 = (unsigned) get_int_b2(qs, 2 * s + 1);   // 8 grid indices: byte 2 l + h
    const unsigned w = (unsigned) get_int_b2(blk + 66, s);                                              // four 7-bit sign indices, scale in the top 4 bits
    const int* q8 = (const int*) bq8_1[s].qs;
    int p = 0;
#pragma unroll
    for (int l = 0; l < 4; ++l) {
        const unsigned sb = sgn_byte7((w >> (7 * l)) & 127u);
        const unsigned gw = l < 2 ? g0 : g1;
        const unsigned i0 = (gw >> (16 * (l & 1))) & 0xFFu, i1 = (gw >> (16 * (l & 1) + 8)) & 0xFFu;
        p = qd_dp4a(sgn_apply(iq3xxs_grid[i0], sgn_ones(sb & 0xFu)), get_int_b4(q8, 2 * l), p);
        p = qd_dp4a(sgn_apply(iq3xxs_grid[i1], sgn_ones(sb >> 4)), get_int_b4(q8, 2 * l + 1), p);
    }
    const int ls = (int) (w >> 28);
    return sub_scale(blk, bq8_1, s, (ls * p + p / 2) / 2);
}

static __device__ __forceinline__ float fnx_vec_dot_iq2_s_q8_1(const void* __restrict__ vbq, const block_q8_1* __restrict__ bq8_1, const int& kbx,
                                                               const int& iqs) {
    const unsigned char* blk = (const unsigned char*) vbq + (size_t) kbx * sizeof(block_iq2_s);
    const int s = iqs >> 1;
    const unsigned char* qs = blk + 2;
    const unsigned lo = (unsigned) get_int_b2(qs, s);            // grid index low bytes of the 4 runs
    const unsigned sg = (unsigned) get_int_b2(qs + 32, s);       // their sign bytes, stored as they are
    const unsigned qh = blk[66 + s];                             // two more index bits per run
    const int* q8 = (const int*) bq8_1[s].qs;
    int p01[2] = {0, 0};   // [0]: runs 0 and 1 (elements 0..15), [1]: runs 2 and 3
#pragma unroll
    for (int l = 0; l < 4; ++l) {
        const unsigned idx = ((lo >> (8 * l)) & 0xFFu) | (((qh >> (2 * l)) & 3u) << 8);
        const unsigned long long g = iq2s_grid[idx];
        const unsigned sb = (sg >> (8 * l)) & 0xFFu;
        int a = p01[l >> 1];
        a = qd_dp4a(sgn_apply((unsigned) g, sgn_ones(sb & 0xFu)), get_int_b4(q8, 2 * l), a);
        a = qd_dp4a(sgn_apply((unsigned) (g >> 32), sgn_ones(sb >> 4)), get_int_b4(q8, 2 * l + 1), a);
        p01[l >> 1] = a;
    }
    const unsigned sc = blk[74 + s];
    const int p0 = p01[0], p1 = p01[1];
    const int sumi = (p0 * (int) (sc & 0xFu) + p1 * (int) (sc >> 4) + (p0 + p1) / 2) / 4;
    return sub_scale(blk, bq8_1, s, sumi);
}

}  // namespace
}  // namespace fnx

#endif  // FNX_HIP
