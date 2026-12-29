// src/ik2/ik2_exact_x3.h - the exact lane's arithmetic for an EXL3 routed expert (ik2_exact.h's, for an EXL3 pack's
// mul1 experts): the same bits on the CPU (ik2_lane.cpp) and on the GPU (ik2_off.cu's off_*_x3), so an answer does not
// depend on where an expert ran (the offload path's lane-parity mode, IK2_LANE).
//
// The format (exllamav3's, tests/testlib/trellis.py there): a matrix y = x W of k inputs and n outputs is
// W = diag(suh) H What H diag(svh), H the 128-point Sylvester Hadamard over sqrt(128) on each block of 128; What in
// 16 x 16 tiles [k / 16][n / 16], each a ring of 256 positions over 128 K2 bits (K2 = 2 K; an odd K2 the half-integer
// K = KA + 0.5: KA bits a position and one more at the odd ones), stored as 4 K2 32-bit words, ring bit 0 the MSB of word
// 0.  Position i's 16-bit state is the ring's bits [S(i) - 16, S(i)) read MSB first (wrapping), S(i) its end; it holds
// row-major tile element (r, c) - r an input, c an output - of tile_pos.  The mul1 codebook value of a state is the
// FP16 fp16(1024 + s) fp16(0x1eee) + fp16(0xc931) rounded once (exllamav3's __hfma), s the byte sum of
// (state * 0x83DCD12D) mod 2^32: the product and the sum are exact in F32, so it is round_f16 of their F32 value -
// the weights the quantizer chose, exactly (exllamav3's own decode).
//
// The exact arithmetic (every operation ik2_exact.h's, rounded once):
//   * the input rotation: per block of 128, v = x * suh (h2f), the 128-point transform in place - stages h = 1, 2, 4,
//     .. 64, each pair (i, i + h) with i & h == 0 made (v[i] + v[i + h], v[i] - v[i + h]) - then v * kRScale;
//   * z[col] = the sum of weight times rotated input: fused multiply-adds into chain kt % 4 (kt the tile row), tile row
//     by tile row in order, r = 0 .. 15 within one, the chains (a0 + a1) + (a2 + a3);
//   * per block of 128 outputs the same transform of z, then (v * kRScale) * svh;
//   * gate / up: h = ik2_exact.h's swiglu(g * sg, u * su) (rounded to FP16 as the GPU stores it); down: y raw.
// Both sides include this header; tests/ik2_off_test.cu holds the CPU's forms and the GPU's kernels to these bits.
#pragma once

#include "ik2_exact.h"

#if defined(__CUDACC__) && !defined(MAYA_USE_HIP) && !defined(MAYA_USE_SYCL)
#include <cuda_fp16.h>
#endif

namespace ik2::x3x {

constexpr float kKInv = 0.00676727294921875f;      // fp16 0x1eee
constexpr float kKBias = -10.3828125f;             // fp16 0xc931
constexpr float kRScale = 0.08838834764831845f;    // 1 / sqrt(128) (rounded once, the same float everywhere)
constexpr uint32_t kMul1 = 0x83DCD12Du;

/// The ring's end of position i (S(i)) for K2 = 2 K
IK2X_HD int ring_end(int K2, int i) {
    if (!(K2 & 1)) return (K2 >> 1) * (i + 1);
    return (K2 >> 1) * (i + 1) + 8 * (i >> 4) + (((i & 15) + 1) >> 1);   // (one bit more at the odd positions)
}
/// A tile's 32-bit words (4 K2 of them)
IK2X_HD int tile_words(int K2) { return 4 * K2; }
/// The 16-bit state ending at ring bit E (exclusive) of a tile's words w
IK2X_HD uint32_t window(const uint32_t* w, int K2, int E) {
    const int R = 128 * K2, nw = 4 * K2;
    int b0 = E - 16;
    if (b0 < 0) b0 += R;
    const int wi = b0 >> 5, off = b0 & 31;
    const uint64_t v = ((uint64_t) w[wi] << 32) | w[wi + 1 == nw ? 0 : wi + 1];
    return (uint32_t) (v >> (48 - off)) & 0xffffu;
}
/// The ring position of tile element (r, c) (exllamav3's tile_perm inverted)
IK2X_HD int tile_pos(int r, int c) {
    const int t = 4 * (c & 7) + ((r & 7) >> 1), j = (r & 1) | ((r >> 3) << 1) | ((c >> 3) << 2);
    return 8 * t + j;
}
/// 1024 + s of a state (mul1): s the byte sum, 1024 + s in [1024, 2044]
IK2X_HD int q(uint32_t state) {
    const uint32_t t = (state & 0xffffu) * kMul1;
    return (int) ((t & 0xffu) + ((t >> 8) & 0xffu) + ((t >> 16) & 0xffu) + (t >> 24)) + 1024;
}
/// v rounded to FP16 (to nearest even) and back: ik2_exact.h's round_f16 - on an NVIDIA device its conversion
/// instructions, the same rounding
IK2X_HD float round_h(float v) {
#if defined(__CUDA_ARCH__)
    return __half2float(__float2half_rn(v));
#else
    return x::round_f16(v);
#endif
}
/// The weight of a state: fp16(q kKInv + kKBias) (exact before the one rounding)
IK2X_HD float wt(uint32_t state) { return round_h(x::fma((float) q(state), kKInv, kKBias)); }
/// The 128-point transform of v [128] in place (stages h = 1 .. 64)
IK2X_HD void fwht128(float* v) {
    for (int h = 1; h < 128; h <<= 1)
        for (int i = 0; i < 128; ++i)
            if (!(i & h)) {
                const float a = v[i], b = v[i + h];
                v[i] = x::add(a, b);
                v[i + h] = x::sub(a, b);
            }
}
/// xr [k] = the input rotation of x [k] (suh: k FP16 values)
IK2X_HD void rot_in(const float* xin, const uint16_t* suh, int k, float* xr) {
    for (int b = 0; b < k; b += 128) {
        for (int i = 0; i < 128; ++i) xr[b + i] = x::mul(xin[b + i], x::h2f(suh[b + i]));
        fwht128(xr + b);
        for (int i = 0; i < 128; ++i) xr[b + i] = x::mul(xr[b + i], kRScale);
    }
}
/// z of output col: the trellis tr (k x n, K2) and the rotated input xr [k]
IK2X_HD float col_z(const uint32_t* tr, int k, int n, int K2, int col, const float* xr) {
    const int nw = 4 * K2, tc = col >> 4, c = col & 15;
    float a[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int kt = 0; kt < k / 16; ++kt) {
        const uint32_t* w = tr + ((size_t) kt * (n / 16) + tc) * nw;
        for (int r = 0; r < 16; ++r)
            a[kt & 3] = x::fma(wt(window(w, K2, ring_end(K2, tile_pos(r, c)))), xr[16 * kt + r], a[kt & 3]);
    }
    return x::add(x::add(a[0], a[1]), x::add(a[2], a[3]));
}
/// y [n0 .. n0 + 128) of block n0 from its z [128] in place (svh: the matrix's n FP16 values)
IK2X_HD void rot_out(float* z, const uint16_t* svh, int n0) {
    fwht128(z);
    for (int i = 0; i < 128; ++i) z[i] = x::mul(x::mul(z[i], kRScale), x::h2f(svh[n0 + i]));
}
/// The reference: y [n] = x [k] W for one matrix (xr scratch [k]) - every form matches these bits
inline void mat_ref(const uint32_t* tr, const uint16_t* suh, const uint16_t* svh, int k, int n, int K2, const float* xin,
                    float* xr, float* y) {
    rot_in(xin, suh, k, xr);
    for (int n0 = 0; n0 < n; n0 += 128) {
        for (int i = 0; i < 128; ++i) y[n0 + i] = col_z(tr, k, n, K2, n0 + i, xr);
        rot_out(y + n0, svh, n0);
    }
}

}  // namespace ik2::x3x
