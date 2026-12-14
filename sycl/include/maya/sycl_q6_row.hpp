// sycl/include/maya/sycl_q6_row.hpp - one Q6_K row against one q8_1 activation, summed as the twin's row_dot<14> sums
// it (a lane the slice iqs = lane of every block, the blocks ascending, a block one product, the sums each on their
// own), with the block's fields read where they lie by the lanes that need them (native/mv_q6.cpp's reading).
#pragma once
#include <sycl/sycl.hpp>
#include <dpct/dpct.hpp>

#include <cstdint>

#define GGML_COMMON_DECL_SYCL
#include "ggml-common.h"

#include "maya/sycl_math.hpp"

namespace maya::gpuport::q6 {
inline constexpr int kBlock = sizeof(block_q6_K);

__dpct_inline__ float h2f(uint16_t h) {
    return sycl::vec<sycl::half, 1>(sycl::bit_cast<sycl::half>(h)).convert<float, sycl::rounding_mode::automatic>()[0];
}
__dpct_inline__ float warp_sum(float v) {
    const auto sg = sycl::ext::oneapi::this_work_item::get_sub_group();
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += sycl::permute_group_by_xor(sg, v, o);
    return v;
}

// The lane's slice of every block of its row (the twin's dot_q6_K at iqs = lane): the offsets, in the block, of its
// word of low nibbles and of high bits, the shift of the latter, of its first scale byte (the second four on), and the
// first of its two q8_1 blocks (the second next).
struct Lane {
    int vl, vh, sh, sc, blk;
};
__dpct_inline__ Lane lane_of(int lane) {
    return Lane{4 * lane, 128 + 32 * (lane >> 4) + 4 * (lane & 7), 2 * ((lane & 15) >> 3),
                192 + 8 * (lane >> 4) + ((lane & 15) >> 2), 4 * (lane >> 4) + ((lane & 15) >> 3)};
}

// The block's term for the lane: the twin's dot, d * (the sum of its two 4-weight terms), fused as the twin's is.
// Odd: the block starts two bytes past a word boundary (a block is 210 bytes), so the lane's fields are read from the
// aligned words that hold them, the rest of each taken from a neighbour's word by one shift of the sub-group.
template <bool Odd>
__dpct_inline__ float term(const uint8_t* blk, const uint8_t* xq, int st, int lane, const Lane L) {
    uint32_t vl, vh;
    if (!Odd) {
        vl = *(const uint32_t*)(blk + L.vl);
        vh = *(const uint32_t*)(blk + L.vh);
    } else {
        const auto sg = sycl::ext::oneapi::this_work_item::get_sub_group();
        const uint32_t A = *(const uint32_t*)(blk + 4 * lane + 2);   // the block's bytes 4 L + 2 .. 4 L + 5
        uint32_t B = sycl::shift_group_right(sg, A, 1);              // the lane above's: 4 L - 2 .. 4 L + 1
        if (lane == 0) B = *(const uint32_t*)(blk - 2);              // the block before's scale, then this block's first two
        vl = (B >> 16) | (A << 16);
        const uint32_t C = *(const uint32_t*)(blk + L.vh - 2);       // the high bits' word two bytes down
        uint32_t D = sycl::shift_group_left(sg, C, 1);               // the lane below's
        if ((lane & 7) == 7) D = *(const uint32_t*)(blk + L.vh + 2);
        vh = (C >> 16) | (D << 16);
    }
    vh >>= L.sh;
    const int8_t* scales = (const int8_t*)(blk + L.sc);
    float sumf = 0.0f;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const uint8_t* xb = xq + 288 * st + 36 * (L.blk + 2 * i);
        const int u = *(const int*)(xb + 4 + 4 * (lane & 7));
        const float d8 = h2f(*(const uint16_t*)xb);
        const int vil = (vl >> (4 * i)) & 0x0f0f0f0f;
        const int vih = ((vh >> (4 * i)) << 4) & 0x30303030;
        const int vi = ((vil | vih) + 0x60606060) ^ 0x80808080;
        sumf = sycl::fma(d8, float(dpct::dp4a(vi, u, 0) * int(scales[4 * i])), sumf);
    }
    return fmul_rn(h2f(*(const uint16_t*)(blk + 208)), sumf);
}

// The lane's part of the row: its blocks from 0 up, a block at a word boundary, then one two bytes past it.
__dpct_inline__ float lane_sum(const uint8_t* rowp, const uint8_t* xq, int n_in, int lane) {
    const Lane L = lane_of(lane);
    const int steps = n_in >> 8;
    float acc = 0.0f;
    int st = 0;
    for (; st + 1 < steps; st += 2) {
        const uint8_t* blk = rowp + kBlock * st;
        const float a = term<false>(blk, xq, st, lane, L);
        const float c = term<true>(blk + kBlock, xq, st + 1, lane, L);
        acc = fadd_rn(acc, a);
        acc = fadd_rn(acc, c);
    }
    if (st < steps) acc = fadd_rn(acc, term<false>(rowp + kBlock * st, xq, st, lane, L));
    return acc;
}

template <bool Odd, int NT>
__dpct_inline__ void term_nt(const uint8_t* blk, const uint8_t* xq, size_t xq_stride, int st, int lane, const Lane L,
                             float (&acc)[NT]) {
    uint32_t vl, vh;
    if (!Odd) {
        vl = *(const uint32_t*)(blk + L.vl);
        vh = *(const uint32_t*)(blk + L.vh);
    } else {
        const auto sg = sycl::ext::oneapi::this_work_item::get_sub_group();
        const uint32_t A = *(const uint32_t*)(blk + 4 * lane + 2);
        uint32_t B = sycl::shift_group_right(sg, A, 1);
        if (lane == 0) B = *(const uint32_t*)(blk - 2);
        vl = (B >> 16) | (A << 16);
        const uint32_t C = *(const uint32_t*)(blk + L.vh - 2);
        uint32_t D = sycl::shift_group_left(sg, C, 1);
        if ((lane & 7) == 7) D = *(const uint32_t*)(blk + L.vh + 2);
        vh = (C >> 16) | (D << 16);
    }
    vh >>= L.sh;
    const int8_t* scales = (const int8_t*)(blk + L.sc);
    const int sc0 = int(scales[0]);
    const int sc1 = int(scales[4]);
    const float d = h2f(*(const uint16_t*)(blk + 208));
    const int vil0 = vl & 0x0f0f0f0f;
    const int vih0 = (vh << 4) & 0x30303030;
    const int vi0 = ((vil0 | vih0) + 0x60606060) ^ 0x80808080;
    const int vil1 = (vl >> 4) & 0x0f0f0f0f;
    const int vih1 = ((vh >> 4) << 4) & 0x30303030;
    const int vi1 = ((vil1 | vih1) + 0x60606060) ^ 0x80808080;
    const size_t off0 = size_t(288) * st + size_t(36) * L.blk;
    const size_t off1 = off0 + 72;
    const int q_off = 4 + 4 * (lane & 7);
#pragma unroll
    for (int t = 0; t < NT; ++t) {
        const uint8_t* xqt = xq + size_t(t) * xq_stride;
        const uint8_t* xb0 = xqt + off0;
        const uint8_t* xb1 = xqt + off1;
        const int u0 = *(const int*)(xb0 + q_off);
        const float d8_0 = h2f(*(const uint16_t*)xb0);
        const int u1 = *(const int*)(xb1 + q_off);
        const float d8_1 = h2f(*(const uint16_t*)xb1);
        float sumf = sycl::fma(d8_0, float(dpct::dp4a(vi0, u0, 0) * sc0), 0.0f);
        sumf = sycl::fma(d8_1, float(dpct::dp4a(vi1, u1, 0) * sc1), sumf);
        acc[t] = fadd_rn(acc[t], fmul_rn(d, sumf));
    }
}

template <int NT>
__dpct_inline__ void lane_sum_nt(const uint8_t* rowp, const uint8_t* xq, int n_in, int lane, float (&acc)[NT]) {
    const Lane L = lane_of(lane);
    const int steps = n_in >> 8;
    const size_t xq_stride = size_t(steps) * 288;
#pragma unroll
    for (int t = 0; t < NT; ++t) acc[t] = 0.0f;
    int st = 0;
    for (; st + 1 < steps; st += 2) {
        const uint8_t* blk = rowp + kBlock * st;
        term_nt<false, NT>(blk, xq, xq_stride, st, lane, L, acc);
        term_nt<true, NT>(blk + kBlock, xq, xq_stride, st + 1, lane, L, acc);
    }
    if (st < steps) term_nt<false, NT>(rowp + kBlock * st, xq, xq_stride, st, lane, L, acc);
}
}  // namespace maya::gpuport::q6
