// SPDX-License-Identifier: LicenseRef-Maya-Attribution-1.0
// Project Maya - nemochonk
//
// EXL3 routed experts on the device (the format: ../nc_exl3.h; the blobs: tools/nemochonk/pack_exl3.py).
//
// maya-nemochonk's own copy of the decode core of the shared EXL3 kernels (src/kernels/cuda/exl3.cu - as maya-mm3's
// and maya-ik2's copies of it, each with its model's expert): the codebooks, the input rotation, the block GEMV and
// the epilogue are that file's between the BEGIN / END marks below (its lines 69-895 without kMaxKR and the FP16-row
// input XinHalf, which only its dense and prompt paths use, and with [[maybe_unused]] on five helpers its other
// kernels call, and with its nontemporal
// tile loads, NT, which that file does not have yet; tools/nemochonk/gen_nc_exl3_gpu.py writes this file from it).  The codebooks and the trellis window arithmetic follow exllamav3 (MIT, turboderp - exllamav3_ext/quant/
// codebook.cuh, exl3_dq.cuh, hadamard_inner.cuh), and so does decoding a tile straight into tensor-core fragments.
//
// Around it, NemoChonk's routed expert - two matrices and a squared ReLU:
//   h   = clamped_relu2(up x)          up:   n_in = L (the latent), n_out = Fx
//   out = sum over the picks of w * (down h)   down: n_in = Fx, n_out = L
// An expert matrix is one blob (nc_exl3.h): the trellis as exllamav3 stores it, then svh, then suh.  Expert e's blob
// is table[e] when the layer has a pointer table (null: not on this device - the pick is skipped, as the engine's
// other expert kernels do) and W + e * stride otherwise, so VRAM, the helper's unified memory, pinned host memory and
// the SSD staging ring all run the same kernels.
//
//   * a token's picks (T below the grouping threshold): grid (n_out / 128, k, T), a block = 128 outputs of one pick;
//   * grouped (a verify window, a prompt batch): the engine's moe_group_kernel CSR - each distinct expert's weights are
//     read and decoded once for up to 8 of the tokens that picked it (the shared file's win_* kernels' scheme).
// Activations are F32 on both sides (the latent in, the up's output between): the engine's int8 / FP16 activation
// buffers of its MXFP4 and IQ kernels are not used.  The down kernels write the slot rows the engine's
// moe_down_reduce_kernel adds up.
//
// And its dense matrices (pack_exl3.py --dense exl3; MAYA_NC_DENSE_EXL3): a matrix is one blob as well.  A decode
// step's products (at most 8 rows) are block_gemv blocks again - several matrices of one input in a launch (a GDP
// mixer's projections), a matrix of few outputs with its inputs split over more blocks, the squared ReLU and a row
// permutation in the epilogue; a prompt batch decodes the matrix once into BF16 rows for the engine's GEMM kernels.
//
// Not built for Intel (SYCL): nc_exl3_gpu.h answers "not here" there.
#include "nc_exl3_gpu.h"

#if NC_HAS_EXL3_GPU

#include "nc_exl3.h"
#include "nc_gguf.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#if !defined(MAYA_USE_HIP)
#include <mma.h>
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 610
// sm_60 (Tesla P100) has no dp4a instruction: the codebook's byte sum through vmad, as nc_iq_gpu.cu's
[[maybe_unused]] __device__ __forceinline__ unsigned nc_exl3_dp4a_sm60(unsigned a, unsigned b, unsigned c) {
    unsigned r = c;
    asm("vmad.u32.u32.u32 %0, %1.b0, %2.b0, %0;\n\t"
        "vmad.u32.u32.u32 %0, %1.b1, %2.b1, %0;\n\t"
        "vmad.u32.u32.u32 %0, %1.b2, %2.b2, %0;\n\t"
        "vmad.u32.u32.u32 %0, %1.b3, %2.b3, %0;"
        : "+r"(r) : "r"(a), "r"(b));
    return r;
}
#define __dp4a(a, b, c) nc_exl3_dp4a_sm60((a), (b), (c))
#endif
#endif

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <string>
#include <type_traits>
#include <utility>

namespace nc {
namespace {

// ================================================================================================
// BEGIN src/kernels/cuda/exl3.cu (v1.2.31): constants, the codebooks, the rotation, the block GEMV, the epilogue
// ================================================================================================
constexpr int kThreads = 256, kWarps = 8;
constexpr int kCols = 128;                // outputs per block: 8 tiles, one rotation block
// a routed expert's widths at most (moe_* / win_*: a block streams its inputs through block_gemv's two 128-value chunk
// buffers, so the shared memory does not grow with them; DeepSeek-V4.1's n_embd is 5120)
constexpr int kMaxMoeK = 8192;
constexpr float kHad = 0.088388347648f;   // 1 / sqrt(128)

struct Q81 {   // the engine's q8_1 block (ggml block_q8_1): d, sum, 32 int8
    __half2 ds;
    int8_t qs[32];
};

// ---------------------------------------------------------------- the codebooks
[[maybe_unused]] __device__ __forceinline__ uint32_t bytesum_plus(uint32_t x, uint32_t acc) {
#if defined(MAYA_USE_HIP)
    return __builtin_amdgcn_sad_u8(x, 0u, acc);   // (v_sad_u8: the bytes' |x - 0| summed onto acc, one instruction)
#else
    return __dp4a(x, 0x01010101u, acc);
#endif
}

// codebook 2's two products -> the half2 (0x6400 + bytes of x0, 0x6400 + bytes of x1): on AMD the second byte sum goes
// straight into the high half (v_sad_hi_u8: its sum << 16 onto the first's 0x6400 + sum : 0x6400) - no mask, no pack,
// the same bits (a sum of 4 bytes is at most 1020: nothing carries into the high half)
__device__ __forceinline__ __half2 bytesum2h(uint32_t x0, uint32_t x1) {
#if defined(MAYA_USE_HIP)
    const uint32_t pk = __builtin_amdgcn_sad_hi_u8(x1, 0u, __builtin_amdgcn_sad_u8(x0, 0u, 0x64006400u));
    return *reinterpret_cast<const __half2*>(&pk);
#else
    const uint32_t a = bytesum_plus(x0, 0x6400u), b = bytesum_plus(x1, 0x6400u);
    return __halves2half2(__ushort_as_half((unsigned short) a), __ushort_as_half((unsigned short) b));
#endif
}
// two states -> two values, FP16 arithmetic as exllamav3's decode_3inst_2 (the tensor-core kernels take the half2)
template <int cb>
__device__ __forceinline__ __half2 decode2h(uint32_t s0, uint32_t s1) {
    if constexpr (cb == 2) {
        const __half2 h = bytesum2h(s0 * 0x83DCD12Du, s1 * 0x83DCD12Du);
        return __hfma2(h, __half2half2(__ushort_as_half(0x1eee)), __half2half2(__ushort_as_half(0xc931)));
    } else {
        uint32_t x0 = cb == 1 ? s0 * 0xCBAC1FEDu : s0 * 89226354u + 64248484u;
        uint32_t x1 = cb == 1 ? s1 * 0xCBAC1FEDu : s1 * 89226354u + 64248484u;
        x0 = (x0 & 0x8fff8fffu) ^ 0x3b603b60u;
        x1 = (x1 & 0x8fff8fffu) ^ 0x3b603b60u;
        const __half2 lo = __halves2half2(__ushort_as_half((unsigned short) (x0 & 0xffffu)),
                                          __ushort_as_half((unsigned short) (x1 & 0xffffu)));
        const __half2 hi = __halves2half2(__ushort_as_half((unsigned short) (x0 >> 16)),
                                          __ushort_as_half((unsigned short) (x1 >> 16)));
        return __hadd2(lo, hi);
    }
}
#if defined(MAYA_USE_HIP)
// codebook 2's products s 0x83DCD12D (mod 2^32) of two 16-bit states - the LOW halves of s0 and s1, their high halves
// not read - at full rate (AMD's 32-bit multiply is quarter rate): s 0x83DCD12D = s 0xD12D + (s 0x83DC mod 2^16) 2^16.
// One byte permute packs the two states, two packed 16-bit multiplies by (0x83DC : 0) give each state's high part
// already in the high half, and a 16 x 16 multiply-add each adds the low part.  The same products, so the same bits
__device__ __forceinline__ void mul_3inst2(uint32_t s0, uint32_t s1, uint32_t& x0, uint32_t& x1) {
    const uint32_t p = __builtin_amdgcn_perm(s1, s0, 0x05040100u);   // s1's low half : s0's low half
    uint32_t h0, h1;
    asm("v_pk_mul_lo_u16 %0, %1, %2 op_sel_hi:[0,1]" : "=v"(h0) : "v"(p), "s"(0x83DC0000u));   // s0 0x83DC : 0
    asm("v_pk_mul_lo_u16 %0, %1, %2" : "=v"(h1) : "v"(p), "s"(0x83DC0000u));                   // s1 0x83DC : 0
    asm("v_mad_u32_u16 %0, %1, %2, %3" : "=v"(x0) : "v"(p), "s"(0xD12Du), "v"(h0));
    asm("v_mad_u32_u16 %0, %1, %2, %3 op_sel:[1,0,0,0]" : "=v"(x1) : "v"(p), "s"(0xD12Du), "v"(h1));
}
// decode2h<2> through mul_3inst2: the decode GEMV's (block_gemv's) - in the prompt's WMMA kernels it measured slower
// than v_mul_lo_u32 (exl3_test --bench-set), so they keep decode2h
__device__ __forceinline__ __half2 decode2h_pk(uint32_t s0, uint32_t s1) {
    uint32_t x0, x1;
    mul_3inst2(s0, s1, x0, x1);
    const __half2 h = bytesum2h(x0, x1);   // (v_sad_hi_u8: no mask, no pack - the same bits)
    return __hfma2(h, __half2half2(__ushort_as_half(0x1eee)), __half2half2(__ushort_as_half(0xc931)));
}
#endif
template <int cb>
__device__ __forceinline__ float2 decode2(uint32_t s0, uint32_t s1) {
    return __half22float2(decode2h<cb>(s0, s1));
}

__device__ __forceinline__ uint32_t h2u(__half2 h) { return *reinterpret_cast<uint32_t*>(&h); }
[[maybe_unused]] __device__ __forceinline__ __half2 u2h(uint32_t u) { return *reinterpret_cast<__half2*>(&u); }

// (hi : lo) >> s, the low 32 bits
[[maybe_unused]] __device__ __forceinline__ uint32_t fsh(uint32_t lo, uint32_t hi, int s) {
    return (uint32_t) ((((uint64_t) hi << 32) | (uint64_t) lo) >> s);
}
// the same for 0 <= s < 32: on AMD one funnel shift, v_alignbit_b32 at full rate (RDNA 3's 64-bit shift is half rate)
__device__ __forceinline__ uint32_t fsh32(uint32_t lo, uint32_t hi, int s) {
#if defined(MAYA_USE_HIP)
    return __builtin_amdgcn_alignbit(hi, lo, (uint32_t) s);
#elif defined(__CUDA_ARCH__)
    return __funnelshift_r(lo, hi, (unsigned) s);
#else
    return fsh(lo, hi, s);
#endif
}

// Step p's state is the 16-bit window ending at bit S(p) of the tile's MSB-first bit stream (w: its 4 K2 words, K2 =
// 2 K), wrapping around the tile: S(p) = (p + 1) K for an integer K, floor((p + 1) K2 / 2) for exllamav3 1.6's
// half-integer K = KA + 0.5 (steps of KA and KA + 1 bits alternating, even steps KA).  A lane decodes its 8 consecutive
// steps lane * 8 .. + 7 together, the windows of a group of steps cut from one or two words with funnel shifts -
// exllamav3's grouping per K (exl3_dq.cuh: dq8_aligned_*bits, dq8, dq4, dq2x2, dq8_half), which the steps' fixed
// offsets keep within two words.  f[i]: steps 2i, 2i + 1 as FP16 values.
// Step lane * 8 + j sits at tile row (lane & 3) * 2 + (j & 1) + 8 (j >> 1 & 1), column (lane >> 2) + 8 (j >> 2).
// Pk: codebook 2 through decode2h_pk on AMD (the decode GEMV's; its states unmasked - it reads their low halves only)
template <int cb, bool Pk = false>
__device__ __forceinline__ void decode_states(const uint32_t (&s)[8], uint32_t (&f)[4]) {
#if defined(MAYA_USE_HIP)
    if constexpr (Pk && cb == 2) {
#pragma unroll
        for (int i = 0; i < 4; ++i) f[i] = h2u(decode2h_pk(s[2 * i], s[2 * i + 1]));
        return;
    }
#endif
#pragma unroll
    for (int i = 0; i < 4; ++i) f[i] = h2u(decode2h<cb>(s[2 * i] & 0xffffu, s[2 * i + 1] & 0xffffu));
}
// K = 4: the lane's steps end in its own word b (word lane), the first three reach into a (word lane - 1)
__device__ __forceinline__ void states4(uint32_t a, uint32_t b, uint32_t (&s)[8]) {
    const uint32_t x = fsh32(b, a, 20);
    s[0] = x >> 8;
    s[1] = x >> 4;
    s[2] = x;
    s[3] = b >> 16;
    s[4] = b >> 12;
    s[5] = b >> 8;
    s[6] = b >> 4;
    s[7] = b;
}
#if !defined(MAYA_USE_HIP)
// K = 6 (W = 48 words: w0_reg in lanes 0..31, w1_reg in lanes 0..15): exact frag8_int<6> windows via warp shuffle, no stage smem
__device__ __forceinline__ void states6_shfl(uint32_t w0_reg, uint32_t w1_reg, int lane, uint32_t (&s)[8]) {
    const int q = lane >> 1;
    const int odd = lane & 1;
    const int idx0 = odd ? (3 * q + 1) : (q == 0 ? 47 : 3 * q - 1);
    const int idx1 = 3 * q + 2 * odd;
    const int idx2 = 3 * q + 1 + odd;
    auto get_w = [&](int idx) -> uint32_t {
        const uint32_t v0 = __shfl_sync(0xffffffffu, w0_reg, idx & 31);
        const uint32_t v1 = __shfl_sync(0xffffffffu, w1_reg, idx & 15);
        return idx < 32 ? v0 : v1;
    };
    const uint32_t w0 = get_w(idx0);
    const uint32_t w1 = get_w(idx1);
    const uint32_t w2 = get_w(idx2);
    const int s2_0 = odd ? 24 : 8;
    const uint32_t t0 = fsh32(w1, w0, s2_0), h0 = w0 >> s2_0;
    s[3] = t0;
    s[2] = fsh32(t0, h0, 6);
    s[1] = fsh32(t0, h0, 12);
    s[0] = fsh32(t0, h0, 18);
    const uint32_t a1 = odd ? w0 : w1;
    const int s2_1 = odd ? 0 : 16;
    const uint32_t t1 = fsh32(w2, a1, s2_1), h1 = a1 >> s2_1;
    s[7] = t1;
    s[6] = fsh32(t1, h1, 6);
    s[5] = fsh32(t1, h1, 12);
    s[4] = fsh32(t1, h1, 18);
}
#endif
// step p .. p + G - 1's windows (G = 4 or 2) from the two words that hold them
template <int K, int G>
__device__ __forceinline__ void states_group(const uint32_t* w, int p, uint32_t* s) {
    constexpr int NW = 8 * K;
    const int b0 = (p + 257) * K - 16, b2 = b0 + (G - 1) * K + 16;
    const int i0 = b0 >> 5, i2 = (b2 - 1) >> 5, s2 = ((i2 + 1) << 5) - b2;
    const uint32_t a = w[i0 % NW], b = w[i2 % NW];
    // (a : b) >> (s2 + j K): (a : b) >> s2 once (s2 < 32: its low word t, its high word h), then shifts of (h : t) by
    // j K < 32 - funnel shifts under 32 only, the same words
    const uint32_t t = fsh32(b, a, s2), h = a >> s2;
#pragma unroll
    for (int j = 0; j < G; ++j) s[G - 1 - j] = j == 0 ? t : fsh32(t, h, j * K);
}
// an integer K
template <int K, int cb, bool Pk = false>
__device__ __forceinline__ void frag8_int(const uint32_t* w, int lane, uint32_t (&f)[4]) {
    const int p = lane * 8;
    uint32_t s[8];
    if constexpr (K == 4) {
        states4(w[(lane + 31) & 31], w[lane], s);
    } else if constexpr (K == 1 || K == 2) {
        // the 8 windows overlap in one 32-bit window: steps p + j end 8 - 1 - j K bits apart
        constexpr int NW = 8 * K, per = 32 / (8 * K);   // lanes per word
        const int i1 = lane / per, i0 = (i1 + NW - 1) % NW;
        const uint32_t b = fsh32(w[i1], w[i0], (per - 1 - lane % per) * 8 * K);
#pragma unroll
        for (int j = 0; j < 8; ++j) s[j] = b >> ((7 - j) * K);
    } else if constexpr (K == 3) {
        // all 8 windows within two words: two funnel shifts, the rest by shifting
        constexpr int NW = 24;
        const int b1 = (p + 257) * 3, b0 = b1 - 16, b2 = b1 + 21;
        const int i0 = b0 >> 5, i2 = (b2 - 1) >> 5, s2 = ((i2 + 1) << 5) - b2;
        const uint32_t a = w[i0 % NW], b = w[i2 % NW];
        const uint32_t hi = fsh32(b, a, s2), lo = fsh32(hi, a >> s2, 12);   // (s2 < 32; lo: (a : b) >> (s2 + 12))
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            s[7 - j] = hi >> (3 * j);
            s[3 - j] = lo >> (3 * j);
        }
    } else if constexpr (K == 7) {
#pragma unroll
        for (int g = 0; g < 4; ++g) states_group<K, 2>(w, p + 2 * g, s + 2 * g);
    } else {   // 5, 6, 8
        states_group<K, 4>(w, p, s);
        states_group<K, 4>(w, p + 4, s + 4);
    }
    decode_states<cb, Pk>(s, f);
}
// a half-integer K (K2 = 2 KA + 1, mul1): exllamav3's dq8_half.  The lane's steps start even, so their windows end at
// S(p + 7) = (p / 2 + 4) K2 and then KA + 1, KA, KA + 1, ... bits earlier; four windows span 18 + 3 KA <= 27 bits, one
// funnel shift of two words each (steps 4..7 from window 7's end, 0..3 from window 3's, 2 K2 bits earlier)
template <int K2, int cb, bool Pk = false>
__device__ __forceinline__ void frag8_half(const uint32_t* w, int lane, uint32_t (&f)[4]) {
    constexpr int KA = K2 / 2, NW = 4 * K2, span = 18 + 3 * KA;
    const int e7 = (lane * 4 + 4) * K2 + 128 * K2;   // one ring on: no negative bit index
    uint32_t s[8];
#pragma unroll
    for (int g = 0; g < 2; ++g) {
        const int e = e7 - (1 - g) * 2 * K2;
        const int hi = (e - 1) >> 5, lo = (e - span) >> 5, sh = ((hi + 1) << 5) - e;
        const uint32_t x = fsh32(w[hi % NW], w[lo % NW], sh);   // the window ending at e in the low bits (sh < 32)
        s[4 * g + 3] = x;
        s[4 * g + 2] = x >> (KA + 1);
        s[4 * g + 1] = x >> (2 * KA + 1);
        s[4 * g + 0] = x >> (3 * KA + 2);
    }
    decode_states<cb, Pk>(s, f);
}
// K2 = 2 K: an even K2 is the integer K2 / 2, an odd one a half-integer K (mul1 only: exllamav3 has no other)
template <int K2, int cb, bool Pk = false>
__device__ __forceinline__ void frag8(const uint32_t* w, int lane, uint32_t (&f)[4]) {
    if constexpr ((K2 & 1) != 0) {
        static_assert(cb == 2 && K2 >= 3 && K2 <= 7, "a half-integer K: 1.5, 2.5 or 3.5, mul1");
        frag8_half<K2, cb, Pk>(w, lane, f);
    } else {
        frag8_int<K2 / 2, cb, Pk>(w, lane, f);
    }
}

// the lane's 8 steps as F32: v[j] = step lane * 8 + j
template <int K2, int cb>
__device__ __forceinline__ void decode8(const uint32_t* w, int lane, float* v) {
    uint32_t f[4];
    frag8<K2, cb>(w, lane, f);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float2 d = __half22float2(u2h(f[i]));
        v[2 * i] = d.x;
        v[2 * i + 1] = d.y;
    }
}

// ---------------------------------------------------------------- the rotation
// the 128-point transform of the 128 values a warp holds 4 per lane (value lane * 4 + i), over sqrt(128)
// a lane's value from lane ^ M (32-lane waves): on RDNA (gfx10 and later) in registers - DPP for 1 and 2 (quad_perm)
// and 4 and 8 (row_xmask), v_permlanex16 for 16 - instead of ds_bpermute's LDS round trip each.  The same value moved,
// so the same bits.  EXL3_XOR_BPERMUTE: the shuffle, as before
template <int M>
__device__ __forceinline__ float xor_lane(float v) {
#if defined(MAYA_USE_HIP) && !defined(MAYA_HIP_WAVE64) && !defined(EXL3_XOR_BPERMUTE) &&                          \
    (defined(__GFX10__) || defined(__GFX11__) || defined(__GFX12__))
    const int x = __builtin_bit_cast(int, v);
    int r;
    if constexpr (M == 1) r = __builtin_amdgcn_update_dpp(0, x, 0xB1, 0xF, 0xF, false);         // quad_perm [1,0,3,2]
    else if constexpr (M == 2) r = __builtin_amdgcn_update_dpp(0, x, 0x4E, 0xF, 0xF, false);    // quad_perm [2,3,0,1]
    else if constexpr (M == 4) r = __builtin_amdgcn_update_dpp(0, x, 0x164, 0xF, 0xF, false);   // row_xmask:4
    else if constexpr (M == 8) r = __builtin_amdgcn_update_dpp(0, x, 0x168, 0xF, 0xF, false);   // row_xmask:8
    else {
        static_assert(M == 16, "xor_lane: 1, 2, 4, 8 or 16");
        r = (int) __builtin_amdgcn_permlanex16((unsigned) x, (unsigned) x, 0x76543210u, 0xFEDCBA98u, false, false);
    }
    return __builtin_bit_cast(float, r);
#else
    return __shfl_xor_sync(0xffffffffu, v, M);
#endif
}
template <int M>
__device__ __forceinline__ void had_stage(float* v, int lane) {
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float o = xor_lane<M>(v[i]);
        v[i] = (lane & M) ? o - v[i] : v[i] + o;
    }
}
__device__ __forceinline__ void had128(float* v, int lane) {
    const float s0 = v[0] + v[1], d0 = v[0] - v[1], s1 = v[2] + v[3], d1 = v[2] - v[3];
    v[0] = s0 + s1;
    v[1] = d0 + d1;
    v[2] = s0 - s1;
    v[3] = d0 - d1;
    had_stage<1>(v, lane);
    had_stage<2>(v, lane);
    had_stage<4>(v, lane);
    had_stage<8>(v, lane);
    had_stage<16>(v, lane);
#pragma unroll
    for (int i = 0; i < 4; ++i) v[i] *= kHad;
}

__device__ __forceinline__ float h2f(uint16_t b) { return __half2float(__ushort_as_half(b)); }

// an expert's blob from its address in the plan / group / expert tables (an integer) - on AMD straight into the global
// address space, then generic: the loads through it stay global (vmcnt).  From a plain integer cast they were flat
// loads, which count on lgkmcnt too, so every LDS wait of block_gemv's slice loop also waited for the next chunk's tile
// loads it had issued ahead.  Expert blobs are never LDS or scratch: the same addresses, the same bits
__device__ __forceinline__ const uint8_t* blob_at(unsigned long long v) {
#if defined(MAYA_USE_HIP)
    return (const uint8_t*) (const __attribute__((address_space(1))) uint8_t*) v;
#else
    return (const uint8_t*) v;
#endif
}

// the activation a warp rotates into its block's FP16 chunks: F32 (f) or the engine's q8_1 blocks (q)
struct Xin {
    const float* f = nullptr;
    const Q81* q = nullptr;
};

// the 128-input chunk of x from k0 on: the lane's 4 values and their suh ...
__device__ __forceinline__ void chunk_load(const Xin& x, const uint16_t* __restrict__ suh, int k0, int lane,
                                           float (&v)[4], float (&s)[4]) {
    const int base = k0 + lane * 4;
    if (x.f != nullptr) {
        if (((uintptr_t) x.f & 15u) == 0u) {
            const float4 f4 = *reinterpret_cast<const float4*>(x.f + base);
            v[0] = f4.x;
            v[1] = f4.y;
            v[2] = f4.z;
            v[3] = f4.w;
        } else {
#pragma unroll
            for (int i = 0; i < 4; ++i) v[i] = x.f[base + i];
        }
    } else {
        const Q81* b = x.q + base / 32;
        const float d = __low2float(b->ds);
#pragma unroll
        for (int i = 0; i < 4; ++i) v[i] = d * (float) b->qs[base % 32 + i];
    }
    if (((uintptr_t) suh & 7u) == 0u) {
        const uint2 u = *reinterpret_cast<const uint2*>(suh + base);
        const __half2* h2 = reinterpret_cast<const __half2*>(&u);
        const float2 f0 = __half22float2(h2[0]);
        const float2 f1 = __half22float2(h2[1]);
        s[0] = f0.x;
        s[1] = f0.y;
        s[2] = f1.x;
        s[3] = f1.y;
    } else {
#pragma unroll
        for (int i = 0; i < 4; ++i) s[i] = h2f(suh[base + i]);
    }
}
#if !defined(MAYA_USE_HIP) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
__device__ __forceinline__ void prefetch_l1(const void* p) {
    asm volatile("prefetch.global.L1 [%0];" :: "l"(p));
}
__device__ __forceinline__ void chunk_prefetch(const Xin& x, const uint16_t* __restrict__ suh, int k0, int lane) {
    const int base = k0 + lane * 4;
    if (x.f != nullptr) prefetch_l1(x.f + base);
    else if (x.q != nullptr) prefetch_l1(x.q + base / 32);
    prefetch_l1(suh + base);
}
#endif
// ... and H(x * suh) of the chunk, FP16, into dst[0..127]
__device__ __forceinline__ void chunk_store(float (&v)[4], const float (&s)[4], int lane, __half* dst) {
#pragma unroll
    for (int i = 0; i < 4; ++i) v[i] *= s[i];
    had128(v, lane);
    __half2* d = reinterpret_cast<__half2*>(dst + lane * 4);
    d[0] = __floats2half2_rn(v[0], v[1]);
    d[1] = __floats2half2_rn(v[2], v[3]);
}

// ---------------------------------------------------------------- the block GEMV
// A block owns 128 outputs - 8 tiles, warp w the tile column tc0 + w through all of the block's inputs [k0, k1) - for
// nc <= kTok activations at once.  Per 128-input chunk, warp c (< nc) scales activation c's chunk by suh and rotates
// it into FP16 (xb, two buffers), then each warp decodes its tile of each of the chunk's 8 slices and multiplies it
// with every activation: on sm_80 and later as one mma.m16n8k16 a tile (the decoded tile is the A operand - a lane's 8
// steps are its A fragment - and the activations are the B operand's columns, as exllamav3's small-m GEMV and its
// tensor-core GEMM decode tiles straight into fragments), F32 accumulation; elsewhere on the CUDA cores, in F32.  An
// activation's sums do not depend on the other columns, so a window's token gets the token path's bits.  The next
// chunk's tile words are loaded while this one is decoded.  out[c * 128 + i]: activation c's sum for output i.  Ends
// with a __syncthreads (out complete).
constexpr int kTok = 8;   // activations a block takes at once (the MMA's n)

#if !defined(MAYA_USE_HIP) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
#define EXL3_TC 1
#endif

// RDNA 3 / 4: v_dot2_f32_f16 - two FP16 products and their FP32 sum onto c in one instruction (no conversions)
#if defined(MAYA_USE_HIP) && (defined(__GFX11__) || defined(__GFX12__))
#define EXL3_DOT2 1
typedef _Float16 exl3_h2 __attribute__((ext_vector_type(2)));
__device__ __forceinline__ float dot2_acc(uint32_t a, uint32_t b, float c) {
    return __builtin_amdgcn_fdot2(__builtin_bit_cast(exl3_h2, a), __builtin_bit_cast(exl3_h2, b), c, false);
}
#endif

#if !defined(EXL3_TC)
// a lane's 4 weights of one column times the activation's 4 inputs, added to a (the CUDA-core product)
[[maybe_unused]] __device__ __forceinline__ float dot4_acc(float a, const float* v, float x0, float x1, float x2, float x3) {
    return __fadd_rn(a, __fmaf_rn(v[3], x3, __fmaf_rn(v[2], x2, __fmaf_rn(v[1], x1, __fmul_rn(v[0], x0)))));
}
#else
__device__ __forceinline__ void mma_f32(float (&c)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                        uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                 "{%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
#endif

#if defined(MAYA_USE_HIP)
// Preserve the scalar fallback rounding tree when one-row specialization changes compiler scheduling.
// Empty VGPR constraints prevent reassociation without adding arithmetic instructions.
[[maybe_unused]] __device__ __forceinline__ float dot4_acc_exact(float a, const float* v, float x0, float x1, float x2, float x3) {
    float p = __fmul_rn(v[0], x0);
    asm volatile("" : "+v"(p));
    p = __fmaf_rn(v[1], x1, p);
    asm volatile("" : "+v"(p));
    p = __fmaf_rn(v[2], x2, p);
    asm volatile("" : "+v"(p));
    p = __fmaf_rn(v[3], x3, p);
    asm volatile("" : "+v"(p));
    return __fadd_rn(a, p);
}
#endif
// a tile's words, and a lane's share of them (word lane + 32 r)
template <int K2>
struct Words {
    static constexpr int W = 4 * K2, R = (W + 31) / 32;
};

// the warp's tile of each of a chunk's 8 slices (slice s at tile0 + s sstride)
// NT (MAYA_NC_EXL3_NT, AMD): the words as nontemporal loads - weights a decode step reads once; the same words, so
// the same bits
template <int K2, bool NT = false>
__device__ __forceinline__ void load_tiles(const uint32_t* __restrict__ tile0, size_t sstride, int lane,
                                           uint32_t (&w)[8][Words<K2>::R]) {
    constexpr int W = Words<K2>::W, R = Words<K2>::R;
#pragma unroll
    for (int s = 0; s < 8; ++s)
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const int i = lane + 32 * r;
#if defined(MAYA_USE_HIP)
            // (AMD: every lane loads - a lane past the tile's words its last word again, a value no path reads - so no
            //  exec mask around each load and no select after it)
            const uint32_t* p = tile0 + (size_t) s * sstride + ((W % 32 == 0 || i < W) ? i : W - 1);
            if constexpr (NT) w[s][r] = __builtin_nontemporal_load(p);
            else w[s][r] = __ldg(p);
#else
            w[s][r] = (W % 32 == 0 || i < W) ? __ldcs(tile0 + (size_t) s * sstride + i) : 0u;
#endif
        }
}

// one slice's fragment from the lane's words: K = 4 straight from the registers (the lane's steps end in its own word,
// the first three reach into the previous lane's), other K (a half-integer one too) through the warp's stage (4 K2
// words)
template <int K2, int cb, bool Perm = false, bool Pk = false>
__device__ __forceinline__ void slice_frags(const uint32_t (&w)[Words<K2>::R], uint32_t* st, int lane, uint32_t (&f)[4]) {
#if defined(MAYA_USE_HIP) && (defined(__GFX10__) || defined(__GFX11__) || defined(__GFX12__))
    if constexpr (Perm && K2 == 4) {
        // K = 2 without the stage: lane l's steps are in words l / 2 and l / 2 - 1 (the tile's last for l < 2), which
        // lanes 0-15 hold - v_permlane16 within a row of 16 lanes, v_permlanex16 from the other row for lanes 16-31;
        // no LDS round trip a slice.  The same words, so the same states and bits
        const uint32_t v = w[0];
        const uint32_t a0 = __builtin_amdgcn_permlane16(v, v, 0x33221100u, 0x77665544u, false, false);
        const uint32_t a1 = __builtin_amdgcn_permlanex16(v, v, 0xBBAA9988u, 0xFFEEDDCCu, false, false);
        const uint32_t b0 = __builtin_amdgcn_permlane16(v, v, 0x221100FFu, 0x66554433u, false, false);
        const uint32_t b1 = __builtin_amdgcn_permlanex16(v, v, 0xAA998877u, 0xEEDDCCBBu, false, false);
        const bool row1 = lane >= 16;
        const uint32_t b = fsh32(row1 ? a1 : a0, row1 ? b1 : b0, (1 - (lane & 1)) * 16);
        uint32_t s[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) s[j] = b >> ((7 - j) * 2);
        decode_states<cb>(s, f);
        return;
    }
    if constexpr (Perm && (K2 & 1) != 0 && Words<K2>::R == 1) {
        // a half-integer K without the stage: frag8_half's four words fetched from the lanes holding them (lane i
        // holds word i) by ds_bpermute - no LDS write, no syncs.  The same words, so the same states and bits
        constexpr int KA = K2 / 2, NW = 4 * K2, span = 18 + 3 * KA;
        const int v = (int) w[0];
        const int e7 = (lane * 4 + 4) * K2 + 128 * K2;   // (frag8_half's: one ring on, no negative bit index)
        uint32_t s[8];
#pragma unroll
        for (int g = 0; g < 2; ++g) {
            const int e = e7 - (1 - g) * 2 * K2;
            const int hi = (e - 1) >> 5, lo = (e - span) >> 5, sh = ((hi + 1) << 5) - e;
            const uint32_t whi = (uint32_t) __builtin_amdgcn_ds_bpermute((hi % NW) << 2, v);
            const uint32_t wlo = (uint32_t) __builtin_amdgcn_ds_bpermute((lo % NW) << 2, v);
            const uint32_t x = fsh32(whi, wlo, sh);   // (sh < 32)
            s[4 * g + 3] = x;
            s[4 * g + 2] = x >> (KA + 1);
            s[4 * g + 1] = x >> (2 * KA + 1);
            s[4 * g + 0] = x >> (3 * KA + 2);
        }
        decode_states<cb>(s, f);
        return;
    }
#endif
    if constexpr (K2 == 8) {
        uint32_t s[8];
        states4(__shfl_sync(0xffffffffu, w[0], (lane + 31) & 31), w[0], s);
        decode_states<cb, Pk>(s, f);
#if !defined(MAYA_USE_HIP)
    } else if constexpr (K2 == 12) {
        uint32_t s[8];
        states6_shfl(w[0], w[1], lane, s);
        decode_states<cb, Pk>(s, f);
#endif
    } else {
        constexpr int W = Words<K2>::W, R = Words<K2>::R;
        __syncwarp();
#pragma unroll
        for (int r = 0; r < R; ++r)
            if (W % 32 == 0 || lane + 32 * r < W) st[lane + 32 * r] = w[r];
        __syncwarp();
        frag8<K2, cb, Pk>(st, lane, f);
    }
}

// the blocks an SM keeps of the block_gemv kernels (their registers), as measured on an RTX 3090 and an RTX 5060 Ti:
// the routed experts four at K <= 4 (a token's 8 experts, 256 blocks, are one wave on 82 SMs), two at wider codes;
// mv two, three at K > 4 on sm_80 .. sm_90 (sm_120 spills at the 80 registers that takes).  Before sm_80 (the CUDA
// cores' product, more registers) two; HIP reads the second bound differently and keeps its default.  (K2 = 2 K.)
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
template <int K2>
constexpr int kMinBlocksX = K2 == 8 ? 6 : K2 < 8 ? 4 : 2;
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
template <int K2>
constexpr int kMinBlocksX = K2 <= 8 ? 4 : 2;
#else
template <int K2>
constexpr int kMinBlocksX = 2;
#endif
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
template <int K2>
constexpr int kMinBlocksMv = K2 == 8 ? 6 : K2 < 8 ? 4 : 2;
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800 && __CUDA_ARCH__ < 1000
template <int K2>
constexpr int kMinBlocksMv = K2 <= 8 ? 2 : 3;
#else
template <int K2>
constexpr int kMinBlocksMv = 2;
#endif
#if defined(MAYA_USE_HIP)
#define EXL3_BOUNDS(n) __launch_bounds__(kThreads)
#else
#define EXL3_BOUNDS(n) __launch_bounds__(kThreads, n)
#endif
// HIP: the decode kernels' block_gemv (moe_*, win_*, and mv_kernel's for the dense matrices) inlined into the kernel.
// Left to the compiler it can stay a call - it did in v1.1.52, and mv_kernel's still was in v1.1.57 - and a call's
// arguments arrive in vector registers, so the block's activation count reads as per-lane and every `cc < nc` of the
// token loop is a branch on the lane mask.  The same arithmetic, the same bits.
#if defined(MAYA_USE_HIP)
#define EXL3_DECODE_INLINE [[clang::always_inline]]
#else
#define EXL3_DECODE_INLINE
#endif

// the shared memory of a block_gemv block
// H23: xb (+ stage when K2!=8) and out are never live at the same time; aliasing them cuts K2==8 smem from 9216 B -> 4096 B.
template <int K2, int Tokens = kTok>
struct BlockSmem {
    union {
        struct {
            __half xb[2 * Tokens * kCols];       // two chunk buffers, kTok activations each
            uint32_t stage[kWarps * 4 * K2];     // a tile per warp (K != 4)
        };
        float out[Tokens * kCols];
    };
};
template <int Tokens>
struct BlockSmem<8, Tokens> {
    union {
        __half xb[2 * Tokens * kCols];
        float out[Tokens * kCols];
    };
    static constexpr uint32_t* stage = nullptr;  // unused for K2 == 8 (__shfl_sync)
};
#if !defined(MAYA_USE_HIP)
template <int Tokens>
struct BlockSmem<12, Tokens> {
    union {
        __half xb[2 * Tokens * kCols];
        float out[Tokens * kCols];
    };
    static constexpr uint32_t* stage = nullptr;  // unused for K2 == 12 (__shfl_sync)
};
#endif

// the block's warp index - on AMD with 32-lane waves the wave's, read into a scalar register: block_gemv's tile
// addresses (tc0 + warp) are then the wave's too, a slice's load a scalar base and the lane's word offset instead of a
// 64-bit vector address each, and `warp < nc` a scalar branch.  The same values: the same bits
#if defined(MAYA_USE_HIP) && !defined(MAYA_HIP_WAVE64)
#define EXL3_WARP() __builtin_amdgcn_readfirstlane((int) (threadIdx.x >> 5))
#else
#define EXL3_WARP() ((int) (threadIdx.x >> 5))
#endif

// The next chunk's input is loaded before its tile words: a wave's loads complete in issue order for its waits
// (vmcnt), so the rotating warp's wait for its input - before the chunk store and the barrier every warp waits at -
// no longer waits for its 8 slices of tile words too; those are needed only by the products after the barrier.
// The same loads, the same bits
// (kTag 1: the mixed kernels' own copy - sharing one with them changes how AMD compiles the others' arithmetic)
template <int K2, int cb, class Input = Xin, int kTag = 0, int Tokens = kTok, bool NT = false>
__device__ void block_gemv(const uint32_t* __restrict__ tr, int ld, int tc0, int k0, int k1, const Input& x,
                           const uint16_t* __restrict__ suh, int nc, BlockSmem<K2, Tokens>& sm) {
    constexpr int W = Words<K2>::W, R = Words<K2>::R;
    const int lane = threadIdx.x & 31, warp = EXL3_WARP(), g = lane >> 2, t = lane & 3;
    const size_t sstride = (size_t) ld * W;
    const uint32_t* tile = tr + ((size_t) (k0 / 16) * ld + tc0 + warp) * W;
#if !defined(MAYA_USE_HIP)
    constexpr bool kNoStage = (K2 == 8 || K2 == 12);
#else
    constexpr bool kNoStage = (K2 == 8);
#endif
    uint32_t* st = kNoStage ? nullptr : (sm.stage + warp * W);
    const bool rot = warp < nc;
    const int nq = (k1 - k0) / kCols;
    uint32_t wc[8][R], wn[8][R];
#if !defined(MAYA_USE_HIP) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
    constexpr bool kDeferX = (K2 == 8 || K2 == 12);
#else
    constexpr bool kDeferX = false;
#endif
    float xv[4], xs4[4];
    if constexpr (!kDeferX) {
        if (rot) chunk_load(x, suh, k0, lane, xv, xs4);   // (the input's loads first: block_gemv's note on their order)
    }
    load_tiles<K2, NT>(tile, sstride, lane, wc);
#if defined(EXL3_TC)
    float c[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#else
    float acc[Tokens][2];
#pragma unroll
    for (int cc = 0; cc < Tokens; ++cc) acc[cc][0] = acc[cc][1] = 0.0f;
#endif
    for (int q = 0; q < nq; ++q) {
        __half* xq = sm.xb + (q & 1) * (Tokens * kCols);
        if constexpr (kDeferX) {
            if (rot) {
                float xvl[4], xsl[4];
                chunk_load(x, suh, k0 + q * kCols, lane, xvl, xsl);
                chunk_store(xvl, xsl, lane, xq + warp * kCols);
            }
        } else {
            if (rot) chunk_store(xv, xs4, lane, xq + warp * kCols);
        }
        __syncthreads();
        if (q + 1 < nq) {
            const int nxt = k0 + (q + 1) * kCols;
            if constexpr (!kDeferX) {
                if (rot) chunk_load(x, suh, nxt, lane, xv, xs4);
            }
#if !defined(MAYA_USE_HIP) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
            else if (rot) {
                chunk_prefetch(x, suh, nxt, lane);
            }
#endif
            load_tiles<K2, NT>(tile + (size_t) (q + 1) * 8 * sstride, sstride, lane, wn);
        }
#pragma unroll
        for (int s = 0; s < 8; ++s) {
            uint32_t f[4];
            slice_frags<K2, cb, false, true>(wc[s], st, lane, f);   // (Pk: the decode GEMV's multiply)
#if defined(EXL3_TC)
            uint32_t b0 = 0u, b1 = 0u;
            if (g < nc) {
                const __half* xr = xq + g * kCols + s * 16 + 2 * t;
                b0 = *reinterpret_cast<const uint32_t*>(xr);
                b1 = *reinterpret_cast<const uint32_t*>(xr + 8);
            }
            // A: rows (outputs) g / g + 8, columns (inputs) 2t.. / 2t + 8..: steps 0,1 / 4,5 / 2,3 / 6,7
            mma_f32(c, f[0], f[2], f[1], f[3], b0, b1);
#elif defined(EXL3_DOT2)
            // the pairs straight from FP16 (f[i]: steps 2i, 2i + 1; the activation's 2t, 2t + 1 / 2t + 8, 2t + 9)
#pragma unroll
            for (int cc = 0; cc < Tokens; ++cc)
                if (cc < nc) {
                    const __half* xr = xq + cc * kCols + s * 16 + 2 * t;
                    const uint32_t xa = *reinterpret_cast<const uint32_t*>(xr);
                    const uint32_t xb = *reinterpret_cast<const uint32_t*>(xr + 8);
                    acc[cc][0] = dot2_acc(f[1], xb, dot2_acc(f[0], xa, acc[cc][0]));
                    acc[cc][1] = dot2_acc(f[3], xb, dot2_acc(f[2], xa, acc[cc][1]));
                }
#else
            float v[8];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float2 d = __half22float2(u2h(f[i]));
                v[2 * i] = d.x;
                v[2 * i + 1] = d.y;
            }
#pragma unroll
            for (int cc = 0; cc < Tokens; ++cc)
                if (cc < nc) {
                    const __half* xr = xq + cc * kCols + s * 16 + 2 * t;
                    const float x0 = __half2float(xr[0]), x1 = __half2float(xr[1]);
                    const float x2 = __half2float(xr[8]), x3 = __half2float(xr[9]);
                    #if defined(MAYA_USE_HIP)
                    if constexpr (Tokens == 1) {
                        acc[cc][0] = dot4_acc_exact(acc[cc][0], v, x0, x1, x2, x3);
                        acc[cc][1] = dot4_acc_exact(acc[cc][1], v + 4, x0, x1, x2, x3);
                    } else
#endif
                    {
                        acc[cc][0] = dot4_acc(acc[cc][0], v, x0, x1, x2, x3);
                        acc[cc][1] = dot4_acc(acc[cc][1], v + 4, x0, x1, x2, x3);
                    }
                }
#endif
        }
#pragma unroll
        for (int s = 0; s < 8; ++s)
#pragma unroll
            for (int r = 0; r < R; ++r) wc[s][r] = wn[s][r];
    }
    __syncthreads();   // sm.out aliases sm.xb: ensure every warp finished reading sm.xb
    const int o = warp * 16 + g;
#if defined(EXL3_TC)
    // c: the tile's outputs g (c[0], c[1]) and g + 8 (c[2], c[3]) for activations 2t (c[0], c[2]) and 2t + 1
    if (2 * t < nc) {
        sm.out[(2 * t) * kCols + o] = c[0];
        sm.out[(2 * t) * kCols + o + 8] = c[2];
    }
    if (2 * t + 1 < nc) {
        sm.out[(2 * t + 1) * kCols + o] = c[1];
        sm.out[(2 * t + 1) * kCols + o + 8] = c[3];
    }
#else
    // the 4 lanes of one g hold parts of the same two outputs
#pragma unroll
    for (int cc = 0; cc < Tokens; ++cc)
        if (cc < nc) {
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                acc[cc][h] += xor_lane<1>(acc[cc][h]);
                acc[cc][h] += xor_lane<2>(acc[cc][h]);
            }
            if (t == 0) {
                sm.out[cc * kCols + o] = acc[cc][0];
                sm.out[cc * kCols + o + 8] = acc[cc][1];
            }
        }
#endif
    __syncthreads();
}

// one warp: y[c] = alpha * (H(red) * svh)[c] + bias[c] for the block's 128 outputs
__device__ __forceinline__ void epilogue(const float* red, const uint16_t* svh, float alpha, const float* bias,
                                         float* y) {
    const int lane = threadIdx.x & 31;
    const int c0 = lane * 4;
    float v[4], s[4], b[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) v[i] = red[c0 + i];
    had128(v, lane);
    if (((uintptr_t) svh & 7u) == 0u) {
        const uint2 u = *reinterpret_cast<const uint2*>(svh + c0);
        const __half2* h2 = reinterpret_cast<const __half2*>(&u);
        const float2 f0 = __half22float2(h2[0]);
        const float2 f1 = __half22float2(h2[1]);
        s[0] = f0.x;
        s[1] = f0.y;
        s[2] = f1.x;
        s[3] = f1.y;
    } else {
#pragma unroll
        for (int i = 0; i < 4; ++i) s[i] = h2f(svh[c0 + i]);
    }
    if (bias != nullptr) {
        if (((uintptr_t) bias & 15u) == 0u) {
            const float4 b4 = *reinterpret_cast<const float4*>(bias + c0);
            b[0] = b4.x;
            b[1] = b4.y;
            b[2] = b4.z;
            b[3] = b4.w;
        } else {
#pragma unroll
            for (int i = 0; i < 4; ++i) b[i] = bias[c0 + i];
        }
    } else {
        b[0] = b[1] = b[2] = b[3] = 0.0f;
    }
    if (((uintptr_t) y & 15u) == 0u) {
        float4 o;
        o.x = __fmaf_rn(__fmul_rn(alpha, v[0]), s[0], b[0]);
        o.y = __fmaf_rn(__fmul_rn(alpha, v[1]), s[1], b[1]);
        o.z = __fmaf_rn(__fmul_rn(alpha, v[2]), s[2], b[2]);
        o.w = __fmaf_rn(__fmul_rn(alpha, v[3]), s[3], b[3]);
        *reinterpret_cast<float4*>(y + c0) = o;
    } else {
#pragma unroll
        for (int i = 0; i < 4; ++i) y[c0 + i] = __fmaf_rn(__fmul_rn(alpha, v[i]), s[i], b[i]);
    }
}

// ================================================================================================
// END src/kernels/cuda/exl3.cu
// ================================================================================================

#define NC_EXL3_CK(call)                                                                               \
    do {                                                                                               \
        cudaError_t _e = (call);                                                                       \
        if (_e != cudaSuccess) {                                                                       \
            throw nc::error(std::string(#call " failed: ") + cudaGetErrorString(_e));                  \
        }                                                                                              \
    } while (0)

// ---------------------------------------------------------------- NemoChonk's routed experts
constexpr int kNcDenseJobs = 8;       // the dense matrices of one launch at most

struct KNc {
    const uint8_t* W;                 // expert e's blob: table ? table[e] (null: skipped) : W + e * stride
    const uint8_t* const* table;
    unsigned long long stride;
    const int32_t* ids;               // [T k]: the picks (the token kernels)
    const float* wts;                 // [T k]: the router weights (down)
    const float* x;                   // up: [T][n_in]; down: [pairs][n_in] (the up's output)
    float* y;                         // up: [pairs][n_out]; down: [pairs][n_out] slot rows
    size_t svh, suh;                  // byte offsets in a blob (the trellis is at 0)
    int k, n_in, n_out;
    const int32_t *uniq, *off, *pairs, *n_uniq;   // (grouped) moe_group_kernel's CSR
    float* part;                      // (split down) [pairs][ns][n_out]: the slices' partial slot rows
    int ns;                           // (split down) slices of a block's inputs
};

__device__ __forceinline__ const uint8_t* nc_blob(const KNc& a, int32_t eid) {
    const uint8_t* base = a.table != nullptr ? a.table[eid] : a.W + (unsigned long long) eid * a.stride;
    return base != nullptr ? blob_at((unsigned long long) (uintptr_t) base) : nullptr;
}

// the engine's clamped squared ReLU (nc_iq_gpu.cu's iq_clamped_relu2, the same expression)
__device__ __forceinline__ float nc_clamped_relu2(float v) {
    const float tv = 16.0f * tanhf(v / 16.0f);
    const float rv = fmaxf(tv, 0.0f);
    return rv * rv;
}

// one warp: dst[c] = clamped_relu2((H(red) * svh)[c]) for the block's 128 outputs (the shared file's block_out with
// the activation)
__device__ __forceinline__ void nc_block_out_relu2(const float* red, const uint16_t* svh, float* dst) {
    const int lane = threadIdx.x & 31;
    const int c0 = lane * 4;
    float v[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) v[i] = red[c0 + i];
    had128(v, lane);
#pragma unroll
    for (int i = 0; i < 4; ++i) dst[c0 + i] = nc_clamped_relu2(__fmul_rn(v[i], h2f(svh[c0 + i])));
}

// grid (n_out / 128, k, T): pick (t, slot)'s up rows for 128 h values, with the activation
template <int K2, int cb, bool NT = false>
__global__ void EXL3_BOUNDS(kMinBlocksX<K2>) nc_up_kernel(const KNc a) {
    __shared__ __align__(16) BlockSmem<K2, 1> sm;
    const int g = blockIdx.x, slot = blockIdx.y, t = blockIdx.z;
    const size_t pair = (size_t) t * a.k + slot;
    const uint8_t* blob = nc_blob(a, a.ids[pair]);
    if (blob == nullptr) return;
    const int warp = threadIdx.x >> 5;
    Xin x;
    x.f = a.x + (size_t) t * a.n_in;
    EXL3_DECODE_INLINE block_gemv<K2, cb, Xin, 0, 1, NT>((const uint32_t*) blob, a.n_out / 16, g * 8, 0, a.n_in, x,
                                                         (const uint16_t*) (blob + a.suh), 1, sm);
    if (warp == 0)
        nc_block_out_relu2(sm.out, (const uint16_t*) (blob + a.svh) + g * kCols, a.y + pair * a.n_out + g * kCols);
}

// grid (n_out / 128, k, T): pick (t, slot)'s down rows for 128 outputs, times its router weight, into its slot row
template <int K2, int cb, bool NT = false>
__global__ void EXL3_BOUNDS(kMinBlocksX<K2>) nc_down_kernel(const KNc a) {
    __shared__ __align__(16) BlockSmem<K2, 1> sm;
    const int g = blockIdx.x, slot = blockIdx.y, t = blockIdx.z;
    const size_t pair = (size_t) t * a.k + slot;
    const uint8_t* blob = nc_blob(a, a.ids[pair]);
    if (blob == nullptr) return;
    const int warp = threadIdx.x >> 5;
    Xin x;
    x.f = a.x + pair * a.n_in;
    EXL3_DECODE_INLINE block_gemv<K2, cb, Xin, 0, 1, NT>((const uint32_t*) blob, a.n_out / 16, g * 8, 0, a.n_in, x,
                                                         (const uint16_t*) (blob + a.suh), 1, sm);
    if (warp == 0)
        epilogue(sm.out, (const uint16_t*) (blob + a.svh) + g * kCols, a.wts[pair], nullptr,
                 a.y + pair * a.n_out + g * kCols);
}

// grid (n_out / 128, experts at most): distinct expert blockIdx.y's up rows for 128 h values of each of its pairs, Tok
// pairs a pass - the weights read and decoded once a pass
template <int K2, int cb, int Tok, bool NT = false>
__global__ void EXL3_BOUNDS(kMinBlocksX<K2>) nc_up_grp_kernel(const KNc a) {
    __shared__ __align__(16) BlockSmem<K2, Tok> sm;
    const int g = blockIdx.x, u = blockIdx.y;
    if (u >= *a.n_uniq) return;
    const uint8_t* blob = nc_blob(a, a.uniq[u]);
    if (blob == nullptr) return;
    const int warp = threadIdx.x >> 5;
    const int m0 = a.off[u], m1 = a.off[u + 1];
    for (int mm = m0; mm < m1; mm += Tok) {
        const int nc = (m1 - mm) < Tok ? (m1 - mm) : Tok;
        Xin x;
        int pr = 0;
        if (warp < nc) {
            pr = a.pairs[mm + warp];
            x.f = a.x + (size_t) (pr / a.k) * a.n_in;
        }
        EXL3_DECODE_INLINE block_gemv<K2, cb, Xin, 0, Tok, NT>((const uint32_t*) blob, a.n_out / 16, g * 8, 0, a.n_in, x,
                                                               (const uint16_t*) (blob + a.suh), nc, sm);
        if (warp < nc)
            nc_block_out_relu2(sm.out + warp * kCols, (const uint16_t*) (blob + a.svh) + g * kCols,
                               a.y + (size_t) pr * a.n_out + g * kCols);
        __syncthreads();
    }
}

// grid (n_out / 128, experts at most): distinct expert blockIdx.y's down rows for 128 outputs of each of its pairs
template <int K2, int cb, int Tok, bool NT = false>
__global__ void EXL3_BOUNDS(kMinBlocksX<K2>) nc_down_grp_kernel(const KNc a) {
    __shared__ __align__(16) BlockSmem<K2, Tok> sm;
    const int g = blockIdx.x, u = blockIdx.y;
    if (u >= *a.n_uniq) return;
    const uint8_t* blob = nc_blob(a, a.uniq[u]);
    if (blob == nullptr) return;
    const int warp = threadIdx.x >> 5;
    const int m0 = a.off[u], m1 = a.off[u + 1];
    for (int mm = m0; mm < m1; mm += Tok) {
        const int nc = (m1 - mm) < Tok ? (m1 - mm) : Tok;
        Xin x;
        int pr = 0;
        if (warp < nc) {
            pr = a.pairs[mm + warp];
            x.f = a.x + (size_t) pr * a.n_in;
        }
        EXL3_DECODE_INLINE block_gemv<K2, cb, Xin, 0, Tok, NT>((const uint32_t*) blob, a.n_out / 16, g * 8, 0, a.n_in, x,
                                                               (const uint16_t*) (blob + a.suh), nc, sm);
        if (warp < nc)
            epilogue(sm.out + warp * kCols, (const uint16_t*) (blob + a.svh) + g * kCols, a.wts[pr], nullptr,
                     a.y + (size_t) pr * a.n_out + g * kCols);
        __syncthreads();
    }
}

// ---------------------------------------------------------------- a prompt batch's experts on the matrix cores
// gfx11 (RX 7900, Radeon 8060S): the grouped kernels with NR (16 or 32) pairs a pass instead of 8 - an expert's weights
// read and decoded once for all of them - and the products as v_wmma_f32_16x16x16_f16 (the shared file's block_gemm_w,
// its gfx11 branch: a warp's decoded tile through LDS into A's layout, lane m and m + 16 output m's 16 inputs; each 16
// activations of the slice a B; D's element i output 2 i + lane / 16 of the tile for activation lane % 16).  The same
// FP16 operands and F32 sums as block_gemv, grouped differently: the low bits differ from the 8-a-pass kernels', so
// only prompt batches take it, and only on request (MAYA_NC_EXL3_WMMA).
// (the host launches them on a gfx11 device only - nc_exl3_wmma(); the device code of another GPU of the build, and the
// host's own pass over this file, get an empty block: __GFX11__ is the device compile's macro)
#if defined(MAYA_USE_HIP)
#define NC_EXL3_WMMA 1
#if defined(__GFX11__)
typedef _Float16 nc_h16 __attribute__((ext_vector_type(16)));
typedef float nc_f8 __attribute__((ext_vector_type(8)));
typedef uint32_t nc_u8 __attribute__((ext_vector_type(8)));
#endif
constexpr int kNcXS = kCols + 8;   // an activation's pitch in xb (halves)
constexpr int kNcWtP = 12;         // a decoded output row's pitch in wt (words: two 16-byte loads, distinct banks)
template <int K2, int NR>
struct NcWmmaSmem {
    union {                        // (out is written once every warp has read xb's last chunk)
        float out[NR * kCols];
        __half xb[2 * NR * kNcXS];
    };
    uint32_t wt[kWarps * 16 * kNcWtP];
    uint32_t stage[kWarps * 4 * K2];
};

// block_gemv for nc <= NR activations (warp w loads activations w, w + 8, ..: in[j] the one at w + 8 j) -
// sm.out[n * kCols + o].  Ends with a __syncthreads (out complete)
template <int K2, int cb, int NR>
__device__ void nc_block_wmma(const uint32_t* __restrict__ tr, int ld, int tc0, int k0, int k1, const Xin (&in)[NR / 8],
                              const uint16_t* __restrict__ suh, int nc, NcWmmaSmem<K2, NR>& sm) {
#if !defined(__GFX11__)
    (void) tr; (void) ld; (void) tc0; (void) k0; (void) k1; (void) in; (void) suh; (void) nc; (void) sm;
#else
    constexpr int W = Words<K2>::W, R = Words<K2>::R, NJ = NR / 8, NB = NR / 16;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, g = lane >> 2, t = lane & 3, m = lane & 15;
    const size_t sstride = (size_t) ld * W;
    const uint32_t* tile = tr + ((size_t) (k0 / 16) * ld + tc0 + warp) * W;
    uint32_t* st = sm.stage + warp * W;
    uint32_t* wt = sm.wt + warp * 16 * kNcWtP;
    const int nq = (k1 - k0) / kCols;
    uint32_t wc[8][R], wn[8][R];
    float xv[NJ][4], xs[NJ][4];
    load_tiles<K2>(tile, sstride, lane, wc);
#pragma unroll
    for (int j = 0; j < NJ; ++j)
        if (warp + 8 * j < nc) chunk_load(in[j], suh, k0, lane, xv[j], xs[j]);
    nc_f8 c[NB];
#pragma unroll
    for (int b = 0; b < NB; ++b) c[b] = nc_f8{};
    for (int q = 0; q < nq; ++q) {
        __half* xq = sm.xb + (q & 1) * (NR * kNcXS);
#pragma unroll
        for (int j = 0; j < NJ; ++j)
            if (warp + 8 * j < nc) chunk_store(xv[j], xs[j], lane, xq + (warp + 8 * j) * kNcXS);
        __syncthreads();
        if (q + 1 < nq) {
            load_tiles<K2>(tile + (size_t) (q + 1) * 8 * sstride, sstride, lane, wn);
#pragma unroll
            for (int j = 0; j < NJ; ++j)
                if (warp + 8 * j < nc) chunk_load(in[j], suh, k0 + (q + 1) * kCols, lane, xv[j], xs[j]);
        }
#pragma unroll
        for (int s = 0; s < 8; ++s) {
            uint32_t f[4];
            slice_frags<K2, cb>(wc[s], st, lane, f);
            // f: outputs g (f[0], f[1]) and g + 8 (f[2], f[3]), inputs 2t, 2t + 1 (f[0], f[2]) / 2t + 8, 2t + 9
            wt[g * kNcWtP + t] = f[0];
            wt[g * kNcWtP + 4 + t] = f[1];
            wt[(g + 8) * kNcWtP + t] = f[2];
            wt[(g + 8) * kNcWtP + 4 + t] = f[3];
            __syncwarp();
            const uint4* wr = reinterpret_cast<const uint4*>(wt + m * kNcWtP);
            const uint4 w0 = wr[0], w1 = wr[1];
            const nc_u8 aw = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};
            __syncwarp();   // (wt: the next slice's)
            const nc_h16 a = __builtin_bit_cast(nc_h16, aw);
#pragma unroll
            for (int b = 0; b < NB; ++b) {   // (activations past nc: whatever xb holds - their outputs are not written)
                const uint4* xr = reinterpret_cast<const uint4*>(xq + (b * 16 + m) * kNcXS + s * 16);
                const uint4 x0 = xr[0], x1 = xr[1];
                const nc_u8 bw = {x0.x, x0.y, x0.z, x0.w, x1.x, x1.y, x1.z, x1.w};
                c[b] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, __builtin_bit_cast(nc_h16, bw), c[b]);
            }
        }
#pragma unroll
        for (int s = 0; s < 8; ++s)
#pragma unroll
            for (int r = 0; r < R; ++r) wc[s][r] = wn[s][r];
    }
    __syncthreads();   // (out over xb: every warp past its last chunk)
#pragma unroll
    for (int b = 0; b < NB; ++b)
        if (b * 16 + m < nc)
#pragma unroll
            for (int i = 0; i < 8; ++i) sm.out[(b * 16 + m) * kCols + warp * 16 + 2 * i + (lane >> 4)] = c[b][i];
    __syncthreads();
#endif
}

// nc_block_wmma with the activations not held in registers ahead (MAYA_NC_EXL3_WMMA_SYNC): chunk q + 1's activations
// are loaded, scaled and rotated into the other xb buffer after chunk q's slices, one at a time - registers no longer
// grow with NR (NR 32 / 64 spilled with the prefetch, 411), so a decoded slice feeds NR / 16 matrix ops: the trellis
// decode, not the matrix cores, bounds the helper (410: ~33 ALU ops a decoded weight a pass).  Same xb contents, same
// sums in the same order as nc_block_wmma: the same bits.
template <int K2, int cb, int NR>
__device__ void nc_block_wmma_s(const uint32_t* __restrict__ tr, int ld, int tc0, int k0, int k1, const Xin (&in)[NR / 8],
                                const uint16_t* __restrict__ suh, int nc, NcWmmaSmem<K2, NR>& sm) {
#if !defined(__GFX11__)
    (void) tr; (void) ld; (void) tc0; (void) k0; (void) k1; (void) in; (void) suh; (void) nc; (void) sm;
#else
    constexpr int W = Words<K2>::W, R = Words<K2>::R, NJ = NR / 8, NB = NR / 16;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, g = lane >> 2, t = lane & 3, m = lane & 15;
    const size_t sstride = (size_t) ld * W;
    const uint32_t* tile = tr + ((size_t) (k0 / 16) * ld + tc0 + warp) * W;
    uint32_t* st = sm.stage + warp * W;
    uint32_t* wt = sm.wt + warp * 16 * kNcWtP;
    const int nq = (k1 - k0) / kCols;
    uint32_t wc[8][R], wn[8][R];
    load_tiles<K2>(tile, sstride, lane, wc);
#pragma unroll   // (in[j] by a constant index: registers, not scratch)
    for (int j = 0; j < NJ; ++j)
        if (warp + 8 * j < nc) {
            float xv[4], xs[4];
            chunk_load(in[j], suh, k0, lane, xv, xs);
            chunk_store(xv, xs, lane, sm.xb + (warp + 8 * j) * kNcXS);
            __builtin_amdgcn_sched_barrier(0);   // (one pair's loads live at a time)
        }
    __syncthreads();
    nc_f8 c[NB];
#pragma unroll
    for (int b = 0; b < NB; ++b) c[b] = nc_f8{};
    for (int q = 0; q < nq; ++q) {
        const __half* xq = sm.xb + (q & 1) * (NR * kNcXS);
        if (q + 1 < nq) load_tiles<K2>(tile + (size_t) (q + 1) * 8 * sstride, sstride, lane, wn);
#pragma unroll
        for (int s = 0; s < 8; ++s) {
            uint32_t f[4];
            slice_frags<K2, cb>(wc[s], st, lane, f);
            wt[g * kNcWtP + t] = f[0];
            wt[g * kNcWtP + 4 + t] = f[1];
            wt[(g + 8) * kNcWtP + t] = f[2];
            wt[(g + 8) * kNcWtP + 4 + t] = f[3];
            __syncwarp();
            const uint4* wr = reinterpret_cast<const uint4*>(wt + m * kNcWtP);
            const uint4 w0 = wr[0], w1 = wr[1];
            const nc_u8 aw = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};
            __syncwarp();
            const nc_h16 a = __builtin_bit_cast(nc_h16, aw);
#pragma unroll
            for (int b = 0; b < NB; ++b) {
                const uint4* xr = reinterpret_cast<const uint4*>(xq + (b * 16 + m) * kNcXS + s * 16);
                const uint4 x0 = xr[0], x1 = xr[1];
                const nc_u8 bw = {x0.x, x0.y, x0.z, x0.w, x1.x, x1.y, x1.z, x1.w};
                c[b] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, __builtin_bit_cast(nc_h16, bw), c[b]);
                // (the slice's matrix op here, before the next slice's wt stores: unpinned, the compiler decoded all 8
                //  slices first and ran the 8 matrix ops last, 8 slices x (A + NB B) operands live - 236 VGPRs at NR
                //  16, spills from 32, 415 ISA; sched_barrier did not hold it)
                asm volatile("" : "+v"(c[b]) : : "memory");
            }
            __builtin_amdgcn_sched_barrier(0);
        }
        if (q + 1 < nq) {   // (the other buffer: every warp left it at the last iteration's barrier)
            __half* xn = sm.xb + ((q + 1) & 1) * (NR * kNcXS);
#pragma unroll
            for (int j = 0; j < NJ; ++j)
                if (warp + 8 * j < nc) {
                    float xv[4], xs[4];
                    chunk_load(in[j], suh, k0 + (q + 1) * kCols, lane, xv, xs);
                    chunk_store(xv, xs, lane, xn + (warp + 8 * j) * kNcXS);
                    __builtin_amdgcn_sched_barrier(0);
                }
#pragma unroll
            for (int s = 0; s < 8; ++s)
#pragma unroll
                for (int r = 0; r < R; ++r) wc[s][r] = wn[s][r];
        }
        __syncthreads();
    }
#pragma unroll
    for (int b = 0; b < NB; ++b)
        if (b * 16 + m < nc)
#pragma unroll
            for (int i = 0; i < 8; ++i) sm.out[(b * 16 + m) * kCols + warp * 16 + 2 * i + (lane >> 4)] = c[b][i];
    __syncthreads();
#endif
}

// grid (n_out / 128, experts at most): nc_up_grp_kernel, NR pairs a pass
template <int K2, int cb, int NR, bool Sync = false>
__global__ void __launch_bounds__(kThreads) nc_up_grp_wmma_kernel(const KNc a) {
    __shared__ __align__(32) NcWmmaSmem<K2, NR> sm;
    const int g = blockIdx.x, u = blockIdx.y;
    if (u >= *a.n_uniq) return;
    const uint8_t* blob = nc_blob(a, a.uniq[u]);
    if (blob == nullptr) return;
    const int warp = threadIdx.x >> 5;
    const int m0 = a.off[u], m1 = a.off[u + 1];
    for (int mm = m0; mm < m1; mm += NR) {
        const int nc = (m1 - mm) < NR ? (m1 - mm) : NR;
        Xin x[NR / 8];
        int pr[NR / 8];
#pragma unroll
        for (int j = 0; j < NR / 8; ++j) {
            pr[j] = 0;
            if (warp + 8 * j < nc) {
                pr[j] = a.pairs[mm + warp + 8 * j];
                x[j].f = a.x + (size_t) (pr[j] / a.k) * a.n_in;
            }
        }
        if constexpr (Sync)
            nc_block_wmma_s<K2, cb, NR>((const uint32_t*) blob, a.n_out / 16, g * 8, 0, a.n_in, x,
                                        (const uint16_t*) (blob + a.suh), nc, sm);
        else
            nc_block_wmma<K2, cb, NR>((const uint32_t*) blob, a.n_out / 16, g * 8, 0, a.n_in, x,
                                      (const uint16_t*) (blob + a.suh), nc, sm);
#pragma unroll
        for (int j = 0; j < NR / 8; ++j)
            if (warp + 8 * j < nc)
                nc_block_out_relu2(sm.out + (warp + 8 * j) * kCols, (const uint16_t*) (blob + a.svh) + g * kCols,
                                   a.y + (size_t) pr[j] * a.n_out + g * kCols);
        __syncthreads();
    }
}

// grid (n_out / 128, experts at most): nc_down_grp_kernel, NR pairs a pass
template <int K2, int cb, int NR, bool Sync = false>
__global__ void __launch_bounds__(kThreads) nc_down_grp_wmma_kernel(const KNc a) {
    __shared__ __align__(32) NcWmmaSmem<K2, NR> sm;
    const int g = blockIdx.x, u = blockIdx.y;
    if (u >= *a.n_uniq) return;
    const uint8_t* blob = nc_blob(a, a.uniq[u]);
    if (blob == nullptr) return;
    const int warp = threadIdx.x >> 5;
    const int m0 = a.off[u], m1 = a.off[u + 1];
    for (int mm = m0; mm < m1; mm += NR) {
        const int nc = (m1 - mm) < NR ? (m1 - mm) : NR;
        Xin x[NR / 8];
        int pr[NR / 8];
#pragma unroll
        for (int j = 0; j < NR / 8; ++j) {
            pr[j] = 0;
            if (warp + 8 * j < nc) {
                pr[j] = a.pairs[mm + warp + 8 * j];
                x[j].f = a.x + (size_t) pr[j] * a.n_in;
            }
        }
        if constexpr (Sync)
            nc_block_wmma_s<K2, cb, NR>((const uint32_t*) blob, a.n_out / 16, g * 8, 0, a.n_in, x,
                                        (const uint16_t*) (blob + a.suh), nc, sm);
        else
            nc_block_wmma<K2, cb, NR>((const uint32_t*) blob, a.n_out / 16, g * 8, 0, a.n_in, x,
                                      (const uint16_t*) (blob + a.suh), nc, sm);
#pragma unroll
        for (int j = 0; j < NR / 8; ++j)
            if (warp + 8 * j < nc)
                epilogue(sm.out + (warp + 8 * j) * kCols, (const uint16_t*) (blob + a.svh) + g * kCols, a.wts[pr[j]],
                         nullptr, a.y + (size_t) pr[j] * a.n_out + g * kCols);
        __syncthreads();
    }
}
#endif

// ---------------------------------------------------------------- the down matrix of a few rows, split
// A pick's down matrix is n_out / 128 blocks, each streaming all of its n_in inputs: a round of a few rows launches
// too few blocks to fill a card (NemoChonk Flash: 1536 outputs = 12 blocks a pick, 7168 inputs each).  Split: a
// block's inputs in ns slices, one block a slice, each with the epilogue (it is linear) into a partial slot row;
// nc_fold_kernel then adds a pair's ns partial rows in a fixed order.

// grid (n_out / 128 * ns, k, T)
template <int K2, int cb, bool NT = false>
__global__ void EXL3_BOUNDS(kMinBlocksX<K2>) nc_down_split_kernel(const KNc a) {
    __shared__ __align__(16) BlockSmem<K2, 1> sm;
    const int g = blockIdx.x / a.ns, sp = blockIdx.x % a.ns, slot = blockIdx.y, t = blockIdx.z;
    const size_t pair = (size_t) t * a.k + slot;
    const uint8_t* blob = nc_blob(a, a.ids[pair]);
    if (blob == nullptr) return;
    const int warp = threadIdx.x >> 5;
    const int nq = a.n_in / kCols;
    const int k0 = (int) ((long long) sp * nq / a.ns) * kCols, k1 = (int) ((long long) (sp + 1) * nq / a.ns) * kCols;
    Xin x;
    x.f = a.x + pair * a.n_in;
    EXL3_DECODE_INLINE block_gemv<K2, cb, Xin, 0, 1, NT>((const uint32_t*) blob, a.n_out / 16, g * 8, k0, k1, x,
                                                         (const uint16_t*) (blob + a.suh), 1, sm);
    if (warp == 0)
        epilogue(sm.out, (const uint16_t*) (blob + a.svh) + g * kCols, a.wts[pair], nullptr,
                 a.part + (pair * a.ns + sp) * a.n_out + g * kCols);
}

// grid (n_out / 128 * ns, experts at most)
template <int K2, int cb, int Tok, bool NT = false>
__global__ void EXL3_BOUNDS(kMinBlocksX<K2>) nc_down_grp_split_kernel(const KNc a) {
    __shared__ __align__(16) BlockSmem<K2, Tok> sm;
    const int g = blockIdx.x / a.ns, sp = blockIdx.x % a.ns, u = blockIdx.y;
    if (u >= *a.n_uniq) return;
    const uint8_t* blob = nc_blob(a, a.uniq[u]);
    if (blob == nullptr) return;
    const int warp = threadIdx.x >> 5;
    const int nq = a.n_in / kCols;
    const int k0 = (int) ((long long) sp * nq / a.ns) * kCols, k1 = (int) ((long long) (sp + 1) * nq / a.ns) * kCols;
    const int m0 = a.off[u], m1 = a.off[u + 1];
    for (int mm = m0; mm < m1; mm += Tok) {
        const int nc = (m1 - mm) < Tok ? (m1 - mm) : Tok;
        Xin x;
        int pr = 0;
        if (warp < nc) {
            pr = a.pairs[mm + warp];
            x.f = a.x + (size_t) pr * a.n_in;
        }
        EXL3_DECODE_INLINE block_gemv<K2, cb, Xin, 0, Tok, NT>((const uint32_t*) blob, a.n_out / 16, g * 8, k0, k1, x,
                                                               (const uint16_t*) (blob + a.suh), nc, sm);
        if (warp < nc)
            epilogue(sm.out + warp * kCols, (const uint16_t*) (blob + a.svh) + g * kCols, a.wts[pr], nullptr,
                     a.part + ((size_t) pr * a.ns + sp) * a.n_out + g * kCols);
        __syncthreads();
    }
}

// grid (ceil(n_out / 256), pairs): a present pair's slot row = its ns partial rows, added in order
__global__ void nc_fold_kernel(const KNc a) {
    const size_t pair = blockIdx.y;
    if (nc_blob(a, a.ids[pair]) == nullptr) return;
    const int c = (int) (blockIdx.x * 256u + threadIdx.x);
    if (c >= a.n_out) return;
    const float* p = a.part + pair * a.ns * a.n_out + c;
    float v = p[0];
    for (int s = 1; s < a.ns; ++s) v = __fadd_rn(v, p[(size_t) s * a.n_out]);
    a.y[pair * a.n_out + c] = v;
}

// ---------------------------------------------------------------- the dense matrices
// A launch: up to kNcDenseJobs matrices, each its own input rows, output rows and blob, T <= kTok rows of each at once
// (block_gemv's activations).  A job's blocks are its n_out / 128 output blocks times ns slices of its inputs: ns = 1
// ends in the epilogue; ns > 1 (a matrix of few outputs - NemoChonk Flash's latent down is 12 blocks of 5632 inputs,
// a sparse mixer's attn_k 2) writes the block's sums to part and nc_dense_reduce_kernel adds a block's ns slices in
// order and runs the epilogue (the shared file's mv_reduce_kernel scheme).
struct KDj {
    const uint8_t* blob;              // the trellis at 0
    const float* x;                   // [T][x_stride]
    float* y;                         // [T][y_stride]
    float* part;                      // (ns > 1) [T][ns][n_out]: the slices' sums
    const int32_t* perm;              // [n_out]: the blob's output o is row perm[o] (null: o)
    size_t svh, suh;                  // byte offsets in the blob
    int n_in, n_out, ns, relu2;
    int x_stride, y_stride;
    int rbase;                        // (MAYA_NC_DENSE_FOLD, ns > 1) the job's first output block's ticket in cnt
};
struct KDense {
    KDj j[kNcDenseJobs];
    int blk_end[kNcDenseJobs];        // a job's last block + 1 (the reduce: its last output block + 1, split jobs only)
    int T;
    unsigned* cnt;                    // (MAYA_NC_DENSE_FOLD) an output block's tickets: its slices done; null: the
                                      // reduce kernel runs after the launch
};

// (MAYA_NC_DENSE_FOLD) a slice's sums written by another block of the launch, read past this compute unit's caches
__device__ __forceinline__ float nc_ld_part(const float* p) {
#if defined(MAYA_USE_HIP)
    return __hip_atomic_load(const_cast<float*>(p), __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
#else
    return *(const volatile float*) p;
#endif
}

// one warp: an activation's 128 outputs of a block - (H(red) * svh), through the squared ReLU when the matrix feeds
// one - to its row y: the columns c00 on, or the rows perm names
__device__ __forceinline__ void nc_dense_out(const float* red, const uint16_t* svh, bool relu2, const int32_t* perm,
                                             float* y, int c00) {
    const int lane = threadIdx.x & 31;
    const int c0 = lane * 4;
    float v[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) v[i] = red[c0 + i];
    had128(v, lane);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        float o = __fmul_rn(v[i], h2f(svh[c0 + i]));
        if (relu2) o = nc_clamped_relu2(o);
        if (perm != nullptr) y[perm[c0 + i]] = o;
        else y[c00 + c0 + i] = o;
    }
}

// grid (the jobs' blocks): job j's (output block, input slice) for the launch's T rows
template <int K2, int cb, int Tok, bool NT = false>
__global__ void EXL3_BOUNDS(kMinBlocksMv<K2>) nc_dense_mv_kernel(const KDense b) {
    __shared__ __align__(16) BlockSmem<K2, Tok> sm;
    int ji = 0;
    while ((int) blockIdx.x >= b.blk_end[ji]) ++ji;
    const KDj& J = b.j[ji];
    const int local = (int) blockIdx.x - (ji > 0 ? b.blk_end[ji - 1] : 0);
    const int g = local / J.ns, sp = local % J.ns;
    const int nq = J.n_in / kCols;
    const int k0 = (int) ((long long) sp * nq / J.ns) * kCols, k1 = (int) ((long long) (sp + 1) * nq / J.ns) * kCols;
    const int warp = threadIdx.x >> 5;
    const int nc = b.T;
    const uint8_t* blob = blob_at((unsigned long long) (uintptr_t) J.blob);
    Xin x;
    if (warp < nc) x.f = J.x + (size_t) warp * J.x_stride;
    EXL3_DECODE_INLINE block_gemv<K2, cb, Xin, 0, Tok, NT>((const uint32_t*) blob, J.n_out / 16, g * 8, k0, k1, x,
                                                           (const uint16_t*) (blob + J.suh), nc, sm);
    if (J.ns == 1) {
        if (warp < nc)
            nc_dense_out(sm.out + warp * kCols, (const uint16_t*) (blob + J.svh) + g * kCols, J.relu2 != 0,
                         J.perm != nullptr ? J.perm + g * kCols : nullptr, J.y + (size_t) warp * J.y_stride, g * kCols);
        return;
    }
    const int half = threadIdx.x >> 7, col = threadIdx.x & 127;
    for (int c = half; c < nc; c += 2)
        J.part[((size_t) c * J.ns + sp) * J.n_out + g * kCols + col] = sm.out[c * kCols + col];
    if (b.cnt == nullptr) return;
    // (MAYA_NC_DENSE_FOLD) the output block's last slice to finish adds its ns slices in order and runs the epilogue:
    // nc_dense_reduce_kernel's sums and order, without its launch; the ticket goes back to 0 for the next launch
    __shared__ unsigned last;
    __syncthreads();
    if (threadIdx.x == 0) {
        __threadfence();
        unsigned* tk = b.cnt + J.rbase + g;
        last = atomicAdd(tk, 1u) == (unsigned) (J.ns - 1) ? 1u : 0u;
        if (last) *(volatile unsigned*) tk = 0u;
    }
    __syncthreads();
    if (!last) return;
    __threadfence();
    for (int c = half; c < nc; c += 2) {
        const float* p = J.part + (size_t) c * J.ns * J.n_out + g * kCols + col;
        float s = nc_ld_part(p);
        for (int i = 1; i < J.ns; ++i) s = __fadd_rn(s, nc_ld_part(p + (size_t) i * J.n_out));
        sm.out[c * kCols + col] = s;
    }
    __syncthreads();
    if (warp < nc)
        nc_dense_out(sm.out + warp * kCols, (const uint16_t*) (blob + J.svh) + g * kCols, J.relu2 != 0,
                     J.perm != nullptr ? J.perm + g * kCols : nullptr, J.y + (size_t) warp * J.y_stride, g * kCols);
}

// grid (the split jobs' output blocks, T), 128 threads: a block's ns slices added in order, then the epilogue
__global__ void __launch_bounds__(kCols) nc_dense_reduce_kernel(const KDense b) {
    __shared__ float out[kCols];
    int ji = 0;
    while ((int) blockIdx.x >= b.blk_end[ji]) ++ji;
    const KDj& J = b.j[ji];
    const int g = (int) blockIdx.x - (ji > 0 ? b.blk_end[ji - 1] : 0);
    const int c = (int) blockIdx.y;
    const float* p = J.part + (size_t) c * J.ns * J.n_out + g * kCols + threadIdx.x;
    float s = p[0];
    for (int i = 1; i < J.ns; ++i) s = __fadd_rn(s, p[(size_t) i * J.n_out]);
    out[threadIdx.x] = s;
    __syncthreads();
    const uint8_t* blob = blob_at((unsigned long long) (uintptr_t) J.blob);
    if (threadIdx.x < 32)
        nc_dense_out(out, (const uint16_t*) (blob + J.svh) + g * kCols, J.relu2 != 0,
                     J.perm != nullptr ? J.perm + g * kCols : nullptr, J.y + (size_t) c * J.y_stride, g * kCols);
}

// grid (output blocks, n_in / 128): the 128 x 128 block of the weight itself, W = diag(svh) H Wi^T H diag(suh), as
// BF16 rows of n_in - dst[row][i], row = perm ? perm[o] : o - 128 ob0 (the shared file's recon_rows_kernel, with the
// permutation, and from output block ob0 on: a matrix larger than the scratch is decoded in strips of its outputs)
template <int K2, int cb>
__global__ void __launch_bounds__(kThreads) nc_dense_rows_kernel(const uint8_t* blob0, size_t svh_off, size_t suh_off,
                                                                 int n_in, int n_out, const int32_t* perm,
                                                                 uint16_t* dst, int ob0) {
    constexpr int W = 4 * K2;
    constexpr int P = kCols + 2;   // padded row (halves)
    __shared__ __half tile[kCols * P];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int nb = ob0 + (int) blockIdx.x, kb = blockIdx.y;
    const uint8_t* blob = blob_at((unsigned long long) (uintptr_t) blob0);
    const uint32_t* tr = (const uint32_t*) blob;
    const uint16_t* svh = (const uint16_t*) (blob + svh_off);
    const uint16_t* suh = (const uint16_t*) (blob + suh_off);
    const int ld = n_out / 16;
    // decode: warp w takes the block's 16-input slice w (8 tiles): tile[input][output]
    {
        const uint32_t* src = tr + ((size_t) (kb * 8 + warp) * ld + nb * 8) * W;
        for (int t = 0; t < 8; ++t) {
            uint32_t f[4];
            frag8<K2, cb>(src + t * W, lane, f);
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const __half2 h2 = u2h(f[i]);
                const int r = warp * 16 + (lane & 3) * 2 + 8 * (i & 1);
                const int c = t * 16 + (lane >> 2) + 8 * (i >> 1);
                tile[r * P + c] = __low2half(h2);
                tile[(r + 1) * P + c] = __high2half(h2);
            }
        }
    }
    __syncthreads();
    // H along the outputs (each row of 128 is one block)
    for (int r = warp; r < kCols; r += kWarps) {
        float v[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) v[i] = __half2float(tile[r * P + lane * 4 + i]);
        had128(v, lane);
#pragma unroll
        for (int i = 0; i < 4; ++i) tile[r * P + lane * 4 + i] = __float2half_rn(v[i]);
    }
    __syncthreads();
    // H along the inputs, the scales, the row
    float su[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) su[i] = h2f(suh[kb * kCols + lane * 4 + i]);
    for (int c = warp; c < kCols; c += kWarps) {
        float v[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) v[i] = __half2float(tile[(lane * 4 + i) * P + c]);
        had128(v, lane);
        const int o = nb * kCols + c;
        const float sv = h2f(svh[o]);
        uint16_t* d = dst + (size_t) (perm != nullptr ? perm[o] : o - ob0 * kCols) * n_in + kb * kCols + lane * 4;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint32_t u = __float_as_uint(v[i] * sv * su[i]);
            d[i] = (uint16_t) ((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);   // BF16, round to nearest even
        }
    }
}

// ---------------------------------------------------------------- dispatch (the shared file's, mul1 only)
// F<K2, 2>::run for K 1..8 (K2 = 2 K) and the half-integer K 1.5 / 2.5 / 3.5 (K2 3, 5, 7); false: nothing launched
template <template <int, int> class F, typename... A>
bool dispatch(int K2, A&&... args) {
#define NC_EXL3_CASE(KK)                                                 \
    case KK:                                                             \
        F<KK, 2>::run(std::forward<A>(args)...);                         \
        return true;
    switch (K2) {
        NC_EXL3_CASE(2) NC_EXL3_CASE(4) NC_EXL3_CASE(6) NC_EXL3_CASE(8) NC_EXL3_CASE(10) NC_EXL3_CASE(12)
        NC_EXL3_CASE(14) NC_EXL3_CASE(16) NC_EXL3_CASE(3) NC_EXL3_CASE(5) NC_EXL3_CASE(7)
        default: return false;
    }
#undef NC_EXL3_CASE
}

// the dense matrices' K: 4 .. 8 bits (K2 8 .. 16, even)
template <template <int, int> class F, typename... A>
bool dispatch_dense(int K2, A&&... args) {
#define NC_EXL3_CASE(KK)                                                 \
    case KK:                                                             \
        F<KK, 2>::run(std::forward<A>(args)...);                         \
        return true;
    switch (K2) {
        NC_EXL3_CASE(8) NC_EXL3_CASE(10) NC_EXL3_CASE(12) NC_EXL3_CASE(14) NC_EXL3_CASE(16)
        default: return false;
    }
#undef NC_EXL3_CASE
}

#if defined(MAYA_USE_HIP)
// MAYA_NC_EXL3_NT<dev>, else MAYA_NC_EXL3_NT (opt-in, AMD; the DS4 engine's DS4_EXL3_NT): the current device's expert
// kernels read their weight tiles as nontemporal loads.  Only where a block reads its tiles once: the token kernels,
// and a grouped batch whose groups fit one pass (T <= kTok).  Off by default
// (name: MAYA_NC_DENSE_EXL3_NT is the same switch for the dense matrices' decode kernels, apart)
static bool nc_exl3_nt_env(const char* name, int* known) {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) return false;
    if (known[dev] == 0) {
        const char* v = std::getenv((name + std::to_string(dev)).c_str());
        if (v == nullptr) v = std::getenv(name);
        known[dev] = 1 + ((v != nullptr && std::atoi(v) != 0) ? 1 : 0);
    }
    return known[dev] == 2;
}
static bool nc_exl3_nt() {
    thread_local int known[64] = {};   // the flag + 1 once read
    return nc_exl3_nt_env("MAYA_NC_EXL3_NT", known);
}
static bool nc_dense_nt() {
    thread_local int known[64] = {};
    return nc_exl3_nt_env("MAYA_NC_DENSE_EXL3_NT", known);
}
#else
static bool nc_exl3_nt() { return false; }
static bool nc_dense_nt() { return false; }
#endif

// MAYA_NC_EXL3_WMMA<dev>, else MAYA_NC_EXL3_WMMA (opt-in, gfx11): 16 or 32 - the pairs a pass of the current device's
// grouped expert kernels in a prompt batch (more than kTok rows), on the matrix cores.  0 / unset: 8 a pass, as before
static int nc_exl3_wmma() {
#if defined(NC_EXL3_WMMA)
    thread_local int known[64] = {};   // the rows + 1 once read
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) return 0;
    if (known[dev] == 0) {
        const char* v = std::getenv(("MAYA_NC_EXL3_WMMA" + std::to_string(dev)).c_str());
        if (v == nullptr) v = std::getenv("MAYA_NC_EXL3_WMMA");
        const int n = v != nullptr ? std::atoi(v) : 0;
        cudaDeviceProp p{};
        const bool gfx11 = n >= 16 && cudaGetDeviceProperties(&p, dev) == cudaSuccess &&
                           std::strncmp(p.gcnArchName, "gfx11", 5) == 0;
        known[dev] = 1 + (!gfx11 ? 0 : n >= 32 ? 32 : 16);
    }
    return known[dev] - 1;
#else
    return 0;
#endif
}

// MAYA_NC_EXL3_WMMA_SYNC<dev>, else MAYA_NC_EXL3_WMMA_SYNC (opt-in, gfx11, needs MAYA_NC_EXL3_WMMA): 32 or 64 - the
// grouped expert kernels' pairs a pass with nc_block_wmma_s (activations not prefetched into registers); 0: off
static int nc_exl3_wmma_sync() {
#if defined(NC_EXL3_WMMA)
    thread_local int known[64] = {};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) return 0;
    if (known[dev] == 0) {
        const char* v = std::getenv(("MAYA_NC_EXL3_WMMA_SYNC" + std::to_string(dev)).c_str());
        if (v == nullptr) v = std::getenv("MAYA_NC_EXL3_WMMA_SYNC");
        const int n = v != nullptr ? std::atoi(v) : 0;
        known[dev] = 1 + (nc_exl3_wmma() == 0 ? 0 : n >= 64 ? 64 : n >= 32 ? 32 : n >= 16 ? 16 : 0);
    }
    return known[dev] - 1;
#else
    return 0;
#endif
}

template <int K2, int cb> struct RunUp {
    static void run(const KNc& a, int T, cudaStream_t s) {
        const dim3 grid((unsigned) (a.n_out / kCols), (unsigned) a.k, (unsigned) T);
        if (nc_exl3_nt()) nc_up_kernel<K2, cb, true><<<grid, kThreads, 0, s>>>(a);
        else nc_up_kernel<K2, cb><<<grid, kThreads, 0, s>>>(a);
    }
};
template <int K2, int cb> struct RunDown {
    static void run(const KNc& a, int T, cudaStream_t s) {
        const dim3 grid((unsigned) (a.n_out / kCols), (unsigned) a.k, (unsigned) T);
        if (nc_exl3_nt()) nc_down_kernel<K2, cb, true><<<grid, kThreads, 0, s>>>(a);
        else nc_down_kernel<K2, cb><<<grid, kThreads, 0, s>>>(a);
    }
};
// a batch's groups hold at most its T pairs: blocks sized for 2 or 4 activations when T is that small (the shared
// file's win_tok)
template <int K2, int cb> struct RunUpGrp {
    static void run(const KNc& a, int T, int max_u, cudaStream_t s) {
        const dim3 grid((unsigned) (a.n_out / kCols), (unsigned) max_u);
#if defined(NC_EXL3_WMMA)
        if (T > kTok) {
            const int ns = nc_exl3_wmma_sync();
            if (ns == 64) { nc_up_grp_wmma_kernel<K2, cb, 64, true><<<grid, kThreads, 0, s>>>(a); return; }
            if (ns == 32) { nc_up_grp_wmma_kernel<K2, cb, 32, true><<<grid, kThreads, 0, s>>>(a); return; }
            if (ns == 16) { nc_up_grp_wmma_kernel<K2, cb, 16, true><<<grid, kThreads, 0, s>>>(a); return; }
            const int nr = nc_exl3_wmma();
            if (nr == 32) { nc_up_grp_wmma_kernel<K2, cb, 32><<<grid, kThreads, 0, s>>>(a); return; }
            if (nr == 16) { nc_up_grp_wmma_kernel<K2, cb, 16><<<grid, kThreads, 0, s>>>(a); return; }
        }
#endif
        if (T <= kTok && nc_exl3_nt()) {
            if (T <= 2) nc_up_grp_kernel<K2, cb, 2, true><<<grid, kThreads, 0, s>>>(a);
            else if (T <= 4) nc_up_grp_kernel<K2, cb, 4, true><<<grid, kThreads, 0, s>>>(a);
            else nc_up_grp_kernel<K2, cb, kTok, true><<<grid, kThreads, 0, s>>>(a);
            return;
        }
        if (T <= 2) nc_up_grp_kernel<K2, cb, 2><<<grid, kThreads, 0, s>>>(a);
        else if (T <= 4) nc_up_grp_kernel<K2, cb, 4><<<grid, kThreads, 0, s>>>(a);
        else nc_up_grp_kernel<K2, cb, kTok><<<grid, kThreads, 0, s>>>(a);
    }
};
template <int K2, int cb> struct RunDownGrp {
    static void run(const KNc& a, int T, int max_u, cudaStream_t s) {
        const dim3 grid((unsigned) (a.n_out / kCols), (unsigned) max_u);
#if defined(NC_EXL3_WMMA)
        if (T > kTok) {
            const int ns = nc_exl3_wmma_sync();
            if (ns == 64) { nc_down_grp_wmma_kernel<K2, cb, 64, true><<<grid, kThreads, 0, s>>>(a); return; }
            if (ns == 32) { nc_down_grp_wmma_kernel<K2, cb, 32, true><<<grid, kThreads, 0, s>>>(a); return; }
            if (ns == 16) { nc_down_grp_wmma_kernel<K2, cb, 16, true><<<grid, kThreads, 0, s>>>(a); return; }
            const int nr = nc_exl3_wmma();
            if (nr == 32) { nc_down_grp_wmma_kernel<K2, cb, 32><<<grid, kThreads, 0, s>>>(a); return; }
            if (nr == 16) { nc_down_grp_wmma_kernel<K2, cb, 16><<<grid, kThreads, 0, s>>>(a); return; }
        }
#endif
        if (T <= kTok && nc_exl3_nt()) {
            if (T <= 2) nc_down_grp_kernel<K2, cb, 2, true><<<grid, kThreads, 0, s>>>(a);
            else if (T <= 4) nc_down_grp_kernel<K2, cb, 4, true><<<grid, kThreads, 0, s>>>(a);
            else nc_down_grp_kernel<K2, cb, kTok, true><<<grid, kThreads, 0, s>>>(a);
            return;
        }
        if (T <= 2) nc_down_grp_kernel<K2, cb, 2><<<grid, kThreads, 0, s>>>(a);
        else if (T <= 4) nc_down_grp_kernel<K2, cb, 4><<<grid, kThreads, 0, s>>>(a);
        else nc_down_grp_kernel<K2, cb, kTok><<<grid, kThreads, 0, s>>>(a);
    }
};

template <int K2, int cb> struct RunDownSplit {
    static void run(const KNc& a, int T, cudaStream_t s) {
        const dim3 grid((unsigned) (a.n_out / kCols * a.ns), (unsigned) a.k, (unsigned) T);
        if (nc_exl3_nt()) nc_down_split_kernel<K2, cb, true><<<grid, kThreads, 0, s>>>(a);
        else nc_down_split_kernel<K2, cb><<<grid, kThreads, 0, s>>>(a);
    }
};
template <int K2, int cb> struct RunDownGrpSplit {
    static void run(const KNc& a, int T, int max_u, cudaStream_t s) {
        const dim3 grid((unsigned) (a.n_out / kCols * a.ns), (unsigned) max_u);
        if (T <= kTok && nc_exl3_nt()) {
            if (T <= 2) nc_down_grp_split_kernel<K2, cb, 2, true><<<grid, kThreads, 0, s>>>(a);
            else if (T <= 4) nc_down_grp_split_kernel<K2, cb, 4, true><<<grid, kThreads, 0, s>>>(a);
            else nc_down_grp_split_kernel<K2, cb, kTok, true><<<grid, kThreads, 0, s>>>(a);
            return;
        }
        if (T <= 2) nc_down_grp_split_kernel<K2, cb, 2><<<grid, kThreads, 0, s>>>(a);
        else if (T <= 4) nc_down_grp_split_kernel<K2, cb, 4><<<grid, kThreads, 0, s>>>(a);
        else nc_down_grp_split_kernel<K2, cb, kTok><<<grid, kThreads, 0, s>>>(a);
    }
};

// (blocks sized for the launch's rows, as the grouped expert kernels')
template <int K2, int cb> struct RunDenseMv {
    static void run(const KDense& b, int blocks, cudaStream_t s) {
        const dim3 grid((unsigned) blocks);
        if (nc_dense_nt()) {
            if (b.T <= 1) nc_dense_mv_kernel<K2, cb, 1, true><<<grid, kThreads, 0, s>>>(b);
            else if (b.T <= 2) nc_dense_mv_kernel<K2, cb, 2, true><<<grid, kThreads, 0, s>>>(b);
            else if (b.T <= 4) nc_dense_mv_kernel<K2, cb, 4, true><<<grid, kThreads, 0, s>>>(b);
            else nc_dense_mv_kernel<K2, cb, kTok, true><<<grid, kThreads, 0, s>>>(b);
            return;
        }
        if (b.T <= 1) nc_dense_mv_kernel<K2, cb, 1><<<grid, kThreads, 0, s>>>(b);
        else if (b.T <= 2) nc_dense_mv_kernel<K2, cb, 2><<<grid, kThreads, 0, s>>>(b);
        else if (b.T <= 4) nc_dense_mv_kernel<K2, cb, 4><<<grid, kThreads, 0, s>>>(b);
        else nc_dense_mv_kernel<K2, cb, kTok><<<grid, kThreads, 0, s>>>(b);
    }
};
template <int K2, int cb> struct RunDenseRows {
    static void run(const uint8_t* blob, size_t svh, size_t suh, int n_in, int n_out, const int32_t* perm,
                    uint16_t* dst, int ob0, int n_ob, cudaStream_t s) {
        const dim3 grid((unsigned) n_ob, (unsigned) (n_in / kCols));
        nc_dense_rows_kernel<K2, cb><<<grid, kThreads, 0, s>>>(blob, svh, suh, n_in, n_out, perm, dst, ob0);
    }
};

KNc knc(uint32_t type, const uint8_t* W, const uint8_t* const* table, uint64_t stride, int n_in, int n_out, int k) {
    if (!exl3_gpu_expert_supported(type, n_in, n_out)) {
        throw nc::error("nc_exl3_gpu: routed expert not covered (" + std::string(type_name(type)) + ", " +
                        std::to_string(n_in) + " -> " + std::to_string(n_out) + ")");
    }
    KNc a{};
    a.W = W;
    a.table = table;
    a.stride = stride;
    a.svh = (size_t) nc_exl3_svh_off(type, n_in, n_out);
    a.suh = (size_t) nc_exl3_suh_off(type, n_in, n_out);
    a.k = k;
    a.n_in = n_in;
    a.n_out = n_out;
    return a;
}

}  // namespace

bool exl3_gpu_expert_supported(uint32_t type, int64_t n_in, int64_t n_out) {
    if (!nc_exl3_is(type) || !nc_exl3_dims_ok(type, n_in, n_out)) { return false; }
    const int k2 = nc_exl3_k2(type);
    // (the trellis words are read as uint32: a blob is 4-byte aligned - its stride a multiple of 4)
    return k2 >= 2 && k2 <= 16 && (k2 % 2 == 0 || k2 == 3 || k2 == 5 || k2 == 7) && n_in <= kMaxMoeK &&
           n_out <= kMaxMoeK && (nc_exl3_row_bytes(type, n_in) * (uint64_t) n_out) % 4u == 0u;
}

void exl3_gpu_launch_moe_up(uint32_t type, const uint8_t* W, const uint8_t* const* table, uint64_t expert_stride,
                            int n_in, int n_out, const int32_t* ids, int k, int T, const float* x, float* y,
                            void* stream) {
    if (T <= 0 || k <= 0) { return; }
    KNc a = knc(type, W, table, expert_stride, n_in, n_out, k);
    a.ids = ids;
    a.x = x;
    a.y = y;
    dispatch<RunUp>(nc_exl3_k2(type), a, T, reinterpret_cast<cudaStream_t>(stream));
    NC_EXL3_CK(cudaGetLastError());
}

void exl3_gpu_launch_moe_down(uint32_t type, const uint8_t* W, const uint8_t* const* table, uint64_t expert_stride,
                              int n_in, int n_out, const int32_t* ids, const float* wts, int k, int T,
                              const float* x, float* slot_out, void* stream) {
    if (T <= 0 || k <= 0) { return; }
    KNc a = knc(type, W, table, expert_stride, n_in, n_out, k);
    a.ids = ids;
    a.wts = wts;
    a.x = x;
    a.y = slot_out;
    dispatch<RunDown>(nc_exl3_k2(type), a, T, reinterpret_cast<cudaStream_t>(stream));
    NC_EXL3_CK(cudaGetLastError());
}

void exl3_gpu_launch_moe_up_grouped(uint32_t type, const uint8_t* W, const uint8_t* const* table,
                                    uint64_t expert_stride, int n_in, int n_out, int k, int T, int max_u,
                                    const int32_t* uniq_eids, const int32_t* exp_off, const int32_t* sorted_pairs,
                                    const int32_t* d_n_uniq, const float* x, float* y, void* stream) {
    if (T <= 0 || k <= 0 || max_u <= 0) { return; }
    KNc a = knc(type, W, table, expert_stride, n_in, n_out, k);
    a.uniq = uniq_eids;
    a.off = exp_off;
    a.pairs = sorted_pairs;
    a.n_uniq = d_n_uniq;
    a.x = x;
    a.y = y;
    dispatch<RunUpGrp>(nc_exl3_k2(type), a, T, max_u, reinterpret_cast<cudaStream_t>(stream));
    NC_EXL3_CK(cudaGetLastError());
}

void exl3_gpu_launch_moe_down_grouped(uint32_t type, const uint8_t* W, const uint8_t* const* table,
                                      uint64_t expert_stride, int n_in, int n_out, int k, int T, int max_u,
                                      const int32_t* uniq_eids, const int32_t* exp_off, const int32_t* sorted_pairs,
                                      const int32_t* d_n_uniq, const float* wts, const float* x, float* slot_out,
                                      void* stream) {
    if (T <= 0 || k <= 0 || max_u <= 0) { return; }
    KNc a = knc(type, W, table, expert_stride, n_in, n_out, k);
    a.uniq = uniq_eids;
    a.off = exp_off;
    a.pairs = sorted_pairs;
    a.n_uniq = d_n_uniq;
    a.wts = wts;
    a.x = x;
    a.y = slot_out;
    dispatch<RunDownGrp>(nc_exl3_k2(type), a, T, max_u, reinterpret_cast<cudaStream_t>(stream));
    NC_EXL3_CK(cudaGetLastError());
}

int exl3_gpu_down_split(int n_in, int n_out, int k, int T, int want, size_t part_floats) {
    if (want < 2 || T <= 0 || k <= 0) { return 0; }
    const int ns = std::min(want, n_in / kCols);
    if (ns < 2 || (size_t) ns * (size_t) T * (size_t) k * (size_t) n_out > part_floats) { return 0; }
    return ns;
}

static void nc_fold(const KNc& a, int T, cudaStream_t s) {
    const dim3 grid((unsigned) ((a.n_out + 255) / 256), (unsigned) (T * a.k));
    nc_fold_kernel<<<grid, 256, 0, s>>>(a);
}

void exl3_gpu_launch_moe_down_split(uint32_t type, const uint8_t* W, const uint8_t* const* table,
                                    uint64_t expert_stride, int n_in, int n_out, const int32_t* ids, const float* wts,
                                    int k, int T, const float* x, float* slot_out, float* part, int ns, void* stream) {
    if (T <= 0 || k <= 0) { return; }
    KNc a = knc(type, W, table, expert_stride, n_in, n_out, k);
    a.ids = ids;
    a.wts = wts;
    a.x = x;
    a.y = slot_out;
    a.part = part;
    a.ns = ns;
    dispatch<RunDownSplit>(nc_exl3_k2(type), a, T, reinterpret_cast<cudaStream_t>(stream));
    nc_fold(a, T, reinterpret_cast<cudaStream_t>(stream));
    NC_EXL3_CK(cudaGetLastError());
}

void exl3_gpu_launch_moe_down_grouped_split(uint32_t type, const uint8_t* W, const uint8_t* const* table,
                                            uint64_t expert_stride, int n_in, int n_out, int k, int T, int max_u,
                                            const int32_t* uniq_eids, const int32_t* exp_off,
                                            const int32_t* sorted_pairs, const int32_t* d_n_uniq, const int32_t* ids,
                                            const float* wts, const float* x, float* slot_out, float* part, int ns,
                                            void* stream) {
    if (T <= 0 || k <= 0 || max_u <= 0) { return; }
    KNc a = knc(type, W, table, expert_stride, n_in, n_out, k);
    a.uniq = uniq_eids;
    a.off = exp_off;
    a.pairs = sorted_pairs;
    a.n_uniq = d_n_uniq;
    a.ids = ids;
    a.wts = wts;
    a.x = x;
    a.y = slot_out;
    a.part = part;
    a.ns = ns;
    dispatch<RunDownGrpSplit>(nc_exl3_k2(type), a, T, max_u, reinterpret_cast<cudaStream_t>(stream));
    nc_fold(a, T, reinterpret_cast<cudaStream_t>(stream));
    NC_EXL3_CK(cudaGetLastError());
}

bool exl3_gpu_dense_supported(uint32_t type, int64_t n_in, int64_t n_out) {
    if (!nc_exl3_is(type) || !nc_exl3_dims_ok(type, n_in, n_out)) { return false; }
    const int k2 = nc_exl3_k2(type);
    // (ints in the kernels: the widths, and a matrix's tiles a row; the trellis words are read as uint32)
    return k2 >= 8 && k2 <= 16 && k2 % 2 == 0 && n_in <= (1 << 24) && n_out <= (1 << 24) &&
           (nc_exl3_row_bytes(type, n_in) * (uint64_t) n_out) % 4u == 0u;
}

int exl3_gpu_dense_max_jobs() { return kNcDenseJobs; }

void exl3_gpu_launch_dense(const exl3_dense_job* jobs, int n_jobs, int T, int want_blocks, float* part,
                           size_t part_floats, void* stream) {
    if (n_jobs <= 0 || T <= 0) { return; }
    if (T > kTok) { throw nc::error("nc_exl3_gpu: a dense launch takes at most 8 rows"); }
    const cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
    bool   done[64] = {};
    size_t part_used = 0;
    // MAYA_NC_DENSE_FOLD=1 (opt-in): a split matrix's reduce in its last slice's block (nc_dense_mv_kernel), not a
    // second launch - the same sums in the same order.  Its tickets: the scratch's last kFoldCnt words (zeroed at
    // allocation; every ticket goes back to 0)
    static const bool fold = [] {
        const char* v = std::getenv("MAYA_NC_DENSE_FOLD");
        return v != nullptr && std::atoi(v) > 0;
    }();
    constexpr size_t kFoldCnt = 4096;
    unsigned* cnt = nullptr;
    if (fold && part != nullptr && part_floats > 2 * kFoldCnt) {
        part_floats -= kFoldCnt;
        cnt = reinterpret_cast<unsigned*>(part + part_floats);
    }
    if (n_jobs > 64) { throw nc::error("nc_exl3_gpu: too many dense jobs"); }
    for (int first = 0; first < n_jobs; ++first) {
        if (done[first]) { continue; }
        // a launch: the jobs of this one's K, kNcDenseJobs at most
        const int k2 = nc_exl3_k2(jobs[first].type);
        KDense b{}, r{};
        b.T = r.T = T;
        b.cnt = cnt;
        int n = 0, blocks = 0, rblocks = 0;
        for (int i = first; i < n_jobs && n < kNcDenseJobs; ++i) {
            const exl3_dense_job& q = jobs[i];
            if (done[i] || nc_exl3_k2(q.type) != k2) { continue; }
            if (!exl3_gpu_dense_supported(q.type, q.n_in, q.n_out)) {
                throw nc::error("nc_exl3_gpu: dense matrix not covered (" + std::string(type_name(q.type)) + ", " +
                                std::to_string(q.n_in) + " -> " + std::to_string(q.n_out) + ")");
            }
            done[i] = true;
            KDj& J = b.j[n];
            J.blob = q.blob;
            J.x = q.x;
            J.y = q.y;
            J.perm = q.row_perm;
            J.svh = (size_t) nc_exl3_svh_off(q.type, q.n_in, q.n_out);
            J.suh = (size_t) nc_exl3_suh_off(q.type, q.n_in, q.n_out);
            J.n_in = q.n_in;
            J.n_out = q.n_out;
            J.relu2 = q.relu2 ? 1 : 0;
            J.x_stride = q.x_stride;
            J.y_stride = q.y_stride;
            // the split: enough slices of the inputs for want_blocks blocks, as far as the scratch goes
            const int ob = q.n_out / kCols;
            int       ns = 1;
            if (want_blocks > ob && part != nullptr) {
                ns = std::min(q.n_in / kCols, (want_blocks + ob - 1) / ob);
                const size_t row = (size_t) T * (size_t) q.n_out;
                const size_t fit = (part_floats - part_used) / row;
                if ((size_t) ns > fit) { ns = (int) fit; }
                if (ns < 2) { ns = 1; }
            }
            J.ns = ns;
            J.rbase = rblocks;
            if (ns > 1) {
                J.part = part + part_used;
                part_used += (size_t) T * (size_t) ns * (size_t) q.n_out;
                rblocks += ob;
            }
            blocks += ob * ns;
            b.blk_end[n] = blocks;
            r.j[n] = J;
            r.blk_end[n] = rblocks;
            ++n;
        }
        for (int i = n; i < kNcDenseJobs; ++i) {   // (no block is past the last job: the kernels' search ends there)
            b.blk_end[i] = blocks;
            r.blk_end[i] = rblocks;
        }
        if (rblocks > (int) kFoldCnt && cnt != nullptr) {
            throw nc::error("nc_exl3_gpu: too many split output blocks for MAYA_NC_DENSE_FOLD");
        }
        if (!dispatch_dense<RunDenseMv>(k2, b, blocks, s)) {
            throw nc::error("nc_exl3_gpu: dense K not covered");
        }
        if (rblocks > 0 && cnt == nullptr) {
            const dim3 grid((unsigned) rblocks, (unsigned) T);
            nc_dense_reduce_kernel<<<grid, kCols, 0, s>>>(r);
        }
    }
    NC_EXL3_CK(cudaGetLastError());
}

void exl3_gpu_launch_dense_rows(uint32_t type, const uint8_t* blob, int n_in, int n_out, const int32_t* row_perm,
                                uint16_t* dst_bf16, void* stream, int ob0, int n_ob) {
    if (n_ob < 0) { n_ob = n_out / kCols - ob0; }
    if (n_ob == 0) { return; }
    // (a strip of a permuted matrix is not a run of rows)
    if (!exl3_gpu_dense_supported(type, n_in, n_out) || ob0 < 0 || n_ob < 0 || ob0 + n_ob > n_out / kCols ||
        (row_perm != nullptr && n_ob != n_out / kCols) ||
        !dispatch_dense<RunDenseRows>(nc_exl3_k2(type), blob, (size_t) nc_exl3_svh_off(type, n_in, n_out),
                                      (size_t) nc_exl3_suh_off(type, n_in, n_out), n_in, n_out, row_perm, dst_bf16,
                                      ob0, n_ob, reinterpret_cast<cudaStream_t>(stream))) {
        throw nc::error("nc_exl3_gpu: dense matrix not covered (" + std::string(type_name(type)) + ", " +
                        std::to_string(n_in) + " -> " + std::to_string(n_out) + ")");
    }
    NC_EXL3_CK(cudaGetLastError());
}

}  // namespace nc

#endif  // NC_HAS_EXL3_GPU
