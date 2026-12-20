// SPDX-License-Identifier: LicenseRef-Maya-Attribution-1.0
// Split-precision BF16 operands for an F32 matrix product on BF16 matrix cores (MAYA_NC_ROUTE_WMMA).
//
// A float v is cut into BF16 pieces: p0 = bf16_rn(v), p1 = bf16_rn(v - p0), p2 = bf16_rn(v - p0 - p1) (each
// difference is exact in F32).  p0 + p1 leaves at most 2^-17 |v|, and p0 + p1 + p2 is v (while the pieces stay normal).
// A dot product of F32 rows x, w is then a BF16 GEMM of several times the depth, every term exact in F32 (8 x 8
// significant bits) and accumulated in F32:
//   3 segments ("bf16x3", MAYA_NC_ROUTE_WMMA=1): x1 w0 + x0 w1 + x0 w0 - drops x1 w1 and the pieces past p1,
//     each <= ~2^-16 of |x_i w_i|: ~30x the rounding noise of gemm_f32_tile_kernel at 5632 inputs
//     (tests/nemochonk/test_split_bf16.cpp).
//   6 segments ("bf16x6", =2): x2 w0 + x0 w2 + x1 w1 + x1 w0 + x0 w1 + x0 w0 - drops terms <= ~2^-24: what is left
//     is F32 rounding (a sequential sum of 16-term steps, ~2.5x the tile kernel's 32-lane tree).
// The input row is laid out as [x_a | x_b | ...] and the matrix row as [w_a | w_b | ...] (the tables below), each
// segment padded with zeros to a multiple of 64 (the kernels' K step).  The small terms come first, so the F32
// accumulator rounds them at their own magnitude and the big product adds onto them - the rounding of the last pass
// is that of a plain F32 dot product.
//
// Plain C++ (the host tests) and HIP / CUDA device code (nc_gpu_backend.cu) share these helpers.
#pragma once

#include <cstdint>
#include <string.h>

#if defined(__CUDACC__) || defined(__HIPCC__) || defined(__HIP__)
#define NC_SPLIT_HD __host__ __device__ __forceinline__
#else
#define NC_SPLIT_HD inline
#endif

namespace nc_split {

NC_SPLIT_HD uint32_t f2u(float v) {
    uint32_t u;
    memcpy(&u, &v, sizeof(u));
    return u;
}

NC_SPLIT_HD float u2f(uint32_t u) {
    float v;
    memcpy(&v, &u, sizeof(v));
    return v;
}

NC_SPLIT_HD float bf16_to_f32(uint16_t h) { return u2f((uint32_t) h << 16); }

// Round to nearest even; NaN stays a quiet NaN.  A finite value that would round up to infinity is truncated instead
// (its hi then stays finite and its lo takes the rest), so hi + lo never overflows where v does not.
NC_SPLIT_HD uint16_t bf16_rn(float v) {
    uint32_t u = f2u(v);
    if ((u & 0x7fffffffu) > 0x7f800000u) { return 0x7fc0u; }
    const uint32_t r = u + 0x7fffu + ((u >> 16) & 1u);
    if ((u & 0x7f800000u) != 0x7f800000u && (r & 0x7f800000u) == 0x7f800000u) { return (uint16_t) (u >> 16); }
    return (uint16_t) (r >> 16);
}

// v = p0 + p1 (+ p2) + a residual; an infinity or NaN keeps the later pieces 0 (the product's sign and NaN follow
// p0 as in F32).
NC_SPLIT_HD void split3(float v, uint16_t & p0, uint16_t & p1, uint16_t & p2) {
    p0 = bf16_rn(v);
    if ((f2u(v) & 0x7f800000u) == 0x7f800000u) {
        p1 = p2 = 0;
        return;
    }
    const float r1 = v - bf16_to_f32(p0);
    p1 = bf16_rn(r1);
    p2 = bf16_rn(r1 - bf16_to_f32(p1));
}

NC_SPLIT_HD void split2(float v, uint16_t & hi, uint16_t & lo) {
    uint16_t p2;
    split3(v, hi, lo, p2);
}

// Which piece segment seg of an input row (x) or a matrix row (w) holds, for 3 or 6 segments.
NC_SPLIT_HD int x_piece(int nseg, int seg) {
    return nseg == 3 ? (seg == 0 ? 1 : 0) : (int) ((0x001102u >> (4 * seg)) & 0xfu);   // {2, 0, 1, 1, 0, 0}
}
NC_SPLIT_HD int w_piece(int nseg, int seg) {
    return nseg == 3 ? (seg == 1 ? 1 : 0) : (int) ((0x010120u >> (4 * seg)) & 0xfu);   // {0, 2, 1, 0, 1, 0}
}

NC_SPLIT_HD uint16_t piece(float v, int which) {
    uint16_t p[3];
    split3(v, p[0], p[1], p[2]);
    return p[which];
}

// The padded depth of one segment (the BF16 GEMM kernels step K by 64).
NC_SPLIT_HD int seg_k(int n_in) { return (n_in + 63) & ~63; }

}  // namespace nc_split
