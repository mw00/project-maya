// src/kernels/cuda/exl3_legacy.cu - v1.1.8's EXL3 decode kernels, kept for NVIDIA GPUs before sm_80 (V100, T4,
// RTX 20): #180's decode kernels run the tiles on the tensor cores from sm_80 on, and their CUDA-core fallback was
// slower here than these (a V100 with EXL3-3.05bpw: decode 4.9 -> 4.4 tok/s).  exl3.cu's mv / moe_gate_up / moe_down
// / win_experts / prepare / several_ok call these on such a GPU (MAYA_GLM_EXL3_DECODE=legacy|new picks one on any
// GPU); the prompt path is exl3.cu's on every GPU.  The code below is v1.1.8's, the prompt path's kernels left out
// and decode8's trellis windows cut eight at a time (as exl3.cu's frag8) - the same values.  =legacy-f32 runs these
// kernels with the weights decoded in F32 instead of FP16 (decode2f, for Pascal), the same bits; those kernels are
// built for sm_6x only (EXL3_F32_KERNEL).
//
// The codebooks and the trellis window arithmetic follow exllamav3 (MIT, turboderp - exllamav3_ext/quant/
// codebook.cuh, exl3_dq.cuh, hadamard_inner.cuh); the kernels around them are shaped for this engine's decode:
//
//   * a block owns 128 outputs (8 tiles - exactly one output rotation block) over a slice of at most 4096 inputs;
//     its 8 warps take the slice's 16-row tile rows in turn, each staging the row's 8 tiles in shared memory with
//     coalesced loads and decoding 8 weights per lane (one fragment: 2 columns x 4 rows), F32 accumulation;
//   * the input rotation runs per block on the slice it reads (F32 or q8_1 in, FP16 in shared memory), so the
//     engine's activation buffers are used as they are;
//   * a matrix with more than 4096 inputs, or too few output blocks to fill the device, splits its inputs over
//     blocks: the partial sums go to a per-stream scratch and the LAST block of an output block adds them up in
//     split order (deterministic) and runs the output rotation.
#if !defined(MAYA_USE_HIP)   // (AMD runs exl3.cu's kernels; EXL3 does not run there anyway)
#define DPCT_PROFILING_ENABLED
#include <sycl/sycl.hpp>
#include <dpct/dpct.hpp>
#include "maya/sycl_math.hpp"
#include "maya/sycl_doorbell.hpp"
#include "maya/kernels/exl3.hpp"

#include "maya/kernels/dp4a.hpp" // sm_60: __dp4a -> the vmad fallback

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <mutex>
#include <utility>
#include <cmath>

namespace maya::kernels::exl3::legacy {
namespace {

constexpr int kThreads = 256, kWarps = 8;
constexpr int kCols = 128;                // outputs per block: 8 tiles, one rotation block
constexpr int kMaxKR = 4096;              // inputs per block (the rotated slice lives in shared memory)
constexpr float kHad = 0.088388347648f;   // 1 / sqrt(128)

struct Q81 {   // the engine's q8_1 block (ggml block_q8_1): d, sum, 32 int8
    sycl::half2 ds;
    int8_t qs[32];
};

std::atomic<int> g_launch_errors{0};
void launch_check(const char* what) {
    /*
    DPCT1010: SYCL uses exceptions to report errors and does not use the
    error codes. The cudaGetLastError function call was replaced with 0. You
    need to rewrite this code.
    */
    const dpct::err0 e = 0;
    /*
    DPCT1000: Error handling if-stmt was detected but could not be
    rewritten.
    */
    if (e != 0) {
        /*
        DPCT1009: SYCL reports errors using exceptions and does not use
        error codes. Please replace the "get_error_string_dummy(...)" with a
        real error-handling function.
        */
        std::fprintf(stderr, "exl3 %s: %s\n", what,
                     "SYCL error (its message is on stderr above)");
        /*
        DPCT1001: The statement could not be removed.
        */
        g_launch_errors.fetch_add(1, std::memory_order_relaxed);
    }
}

// ---------------------------------------------------------------- the codebooks
__dpct_inline__ uint32_t bytesum_plus(uint32_t x, uint32_t acc) {
#if defined(MAYA_USE_HIP)
    return acc + (x & 0xffu) + ((x >> 8) & 0xffu) + ((x >> 16) & 0xffu) + (x >> 24);
#else
    return dpct::dp4a(x, 0x01010101u, acc);
#endif
}

// two states -> two values, FP16 arithmetic as exllamav3's decode_3inst_2 (the tensor-core kernels take the half2)
template <int cb>
__dpct_inline__ sycl::half2 decode2h(uint32_t s0, uint32_t s1) {
    if constexpr (cb == 2) {
        const uint32_t a = bytesum_plus(s0 * 0x83DCD12Du, 0x6400u);
        const uint32_t b = bytesum_plus(s1 * 0x83DCD12Du, 0x6400u);
        const sycl::half2 h = sycl::half2(
            sycl::bit_cast<sycl::half, unsigned short>((unsigned short)a),
            sycl::bit_cast<sycl::half, unsigned short>((unsigned short)b));
        return sycl::fma(
            h, sycl::half2(sycl::bit_cast<sycl::half, unsigned short>(0x1eee)),
            sycl::half2(sycl::bit_cast<sycl::half, unsigned short>(0xc931)));
    } else {
        uint32_t x0 = cb == 1 ? s0 * 0xCBAC1FEDu : s0 * 89226354u + 64248484u;
        uint32_t x1 = cb == 1 ? s1 * 0xCBAC1FEDu : s1 * 89226354u + 64248484u;
        x0 = (x0 & 0x8fff8fffu) ^ 0x3b603b60u;
        x1 = (x1 & 0x8fff8fffu) ^ 0x3b603b60u;
        const sycl::half2 lo =
            sycl::half2(sycl::bit_cast<sycl::half, unsigned short>(
                            (unsigned short)(x0 & 0xffffu)),
                        sycl::bit_cast<sycl::half, unsigned short>(
                            (unsigned short)(x1 & 0xffffu)));
        const sycl::half2 hi =
            sycl::half2(sycl::bit_cast<sycl::half, unsigned short>(
                            (unsigned short)(x0 >> 16)),
                        sycl::bit_cast<sycl::half, unsigned short>(
                            (unsigned short)(x1 >> 16)));
        return lo + hi;
    }
}
template <int cb>
__dpct_inline__ sycl::float2 decode2(uint32_t s0, uint32_t s1) {
    return decode2h<cb>(s0, s1)
        .template convert<float, sycl::rounding_mode::automatic>();
}

// The same values without FP16 arithmetic (MAYA_GLM_EXL3_DECODE=legacy-f32): Pascal's sm_61 (P4000, P40, GTX 10)
// runs FP16 at 1/64 of its F32 rate, so decode2h's one HFMA2 / HADD2 a pair was most of the decode's time there.
// Each FP16 op is done exactly in F32 and rounded once to FP16's 11 significant bits (to nearest, ties to even, as the
// FP16 unit rounds) with integer ops; every result is a normal FP16 number, so that rounding is all FP16 does to it.
// decode2f is __half22float2(decode2h) bit for bit, for every state and codebook (legacy_decode_table compares them).
__dpct_inline__ float
round_f16(float x) { // x: F32, |x| within FP16's normal range
    const uint32_t u = sycl::bit_cast<unsigned int>(x);
    return sycl::bit_cast<float>((u + 0xfffu + ((u >> 13) & 1u)) & 0xffffe000u);
}
// (a & 0x81ffe000) ^ 0x3f6c0000 in one LOP3 (the compiler makes two LOP32I of it): an FP16 half of decode1f's x, its
// sign at bit 31 and its 12 low bits at 24..13, to F32
__dpct_inline__ uint32_t and_xor(uint32_t a) {
    uint32_t d;
#if defined(__SYCL_DEVICE_ONLY__) && defined(__NVPTX__)
    asm("lop3.b32 %0, %1, %2, %3, 0x6a;"
        : "=r"(d)
        : "r"(a), "r"(0x81ffe000u), "r"(0x3f6c0000u));
#else
    d = (~a & ~0x81ffe000u & 0x3f6c0000u) | (~a & 0x81ffe000u & 0x3f6c0000u) |
        (a & ~0x81ffe000u & 0x3f6c0000u) | (a & 0x81ffe000u & ~0x3f6c0000u);
#endif
    return d;
}
template <int cb> __dpct_inline__ float decode1f(uint32_t s) { // s < 2^16
    if constexpr (cb == 2) {
        // with b the bytesum (at most 1020): t = 2^23 + 8 b exactly (dp4a adds 8 b to the F32 bits 0x4b000000), and
        //   t * fp16(0x1eee) / 8 - 7099.453125 = (1024 + b) * fp16(0x1eee) + fp16(0xc931)
        // exactly (fp16(0x1eee) = 1774 * 2^-18, fp16(0xc931) = -10632 * 2^-10; both F32 constants exact).  That is
        // (1774 b - 905216) * 2^-18, under 4 in magnitude: the one F32 FMA is exact and the one rounding is
        // round_f16's, as the HFMA2's.  The results lie 476 * 2^-18 or more from 0 (b 510): normal FP16
        const float t = sycl::bit_cast<float>(
            dpct::dp4a(s * 0x83DCD12Du, 0x08080808u, 0x4b000000u));
        return round_f16(maya::gpuport::fmaf_rn(t, 0x1.bb8p-11f, -7099.453125f));
    } else {
        // x's two FP16 halves after (x & 0x8fff8fff) ^ 0x3b603b60 have the exponents 12..15 (magnitudes 1/8 to 2),
        // so each widens to F32 by moving its sign, its exponent's two free bits and its mantissa (the rest of the
        // F32 exponent is 0x7c..0x7f's 011111): sign to bit 31, x's 12 bits under it to bits 24..13 (the arithmetic
        // shifts), and the mask's and xor's constants in their F32 places.  Their F32 sum is exact (two 11-bit
        // significands within a factor of 16, a multiple of 2^-13 under 4), 0 or 2^-13 or more: normal FP16.  (The low
        // half moves up with a byte permute: written as a shift, the compiler folds it into a second multiply.)
        const uint32_t x = cb == 1 ? s * 0xCBAC1FEDu : s * 89226354u + 64248484u;
        const float lo = sycl::bit_cast<float>(and_xor((
            uint32_t)((int32_t)dpct::byte_level_permute(x, 0u, 0x1044u) >> 3)));
        const float hi =
            sycl::bit_cast<float>(and_xor((uint32_t)((int32_t)x >> 3)));
        return round_f16(maya::gpuport::fadd_rn(lo, hi));
    }
}
template <int cb>
__dpct_inline__ sycl::float2 decode2f(uint32_t s0, uint32_t s1) {
    return sycl::float2(decode1f<cb>(s0), decode1f<cb>(s1));
}
// legacy-f32 is for Pascal: the kernels' F32 instantiations have their bodies on sm_6x only and are empty on sm_70 and
// newer, where the host never launches them (exl3.cu's decode_kernels takes the FP16 decode there, the same bits).
// Built for every architecture they made a Turing (sm_75) module 5.3 MB larger, its expert pool a slot smaller.
#if defined(DPCT_COMPATIBILITY_TEMP) && DPCT_COMPATIBILITY_TEMP >= 700
#define EXL3_F32_KERNEL(F32) \
    if constexpr (F32) return
#else
#define EXL3_F32_KERNEL(F32) (void) 0
#endif

// The lane's 8 steps (lane * 8 + j): v[j] sits at tile row (lane & 3) * 2 + (j & 1) + 8 (j >> 1 & 1), column
// (lane >> 2) + 8 (j >> 2).  Step p's state is the 16-bit window ending at bit S(p) = floor((p + 1) K2 / 2) of the
// tile's MSB-first bit stream (w: its 4 K2 words), wrapping around the tile.  v1.1.8 cut every step's window on its
// own (two shared-memory words and a 64-bit shift a step); the lane's 8 windows are cut together here, from one or two
// words with funnel shifts, as exl3.cu's frag8 (exllamav3's grouping per K, exl3_dq.cuh) - the same states, so the
// same values bit for bit (v1.1.8's per-step windows were most of the ~10 instructions a weight here; a V100 with
// EXL3-2.05bpw: the routed gate/up 237 -> 179 us, down 85 -> 68 us)
__dpct_inline__ uint32_t fsh(uint32_t lo, uint32_t hi, int s) {
    return (uint32_t) ((((uint64_t) hi << 32) | (uint64_t) lo) >> s);
}
__dpct_inline__ void states4(uint32_t a, uint32_t b, uint32_t (&s)[8]) {
    const uint32_t x = fsh(b, a, 20);
    s[0] = x >> 8;
    s[1] = x >> 4;
    s[2] = x;
    s[3] = b >> 16;
    s[4] = b >> 12;
    s[5] = b >> 8;
    s[6] = b >> 4;
    s[7] = b;
}
template <int K, int G>
__dpct_inline__ void states_group(const uint32_t *w, int p, uint32_t *s) {
    constexpr int NW = 8 * K;
    const int b0 = (p + 257) * K - 16, b2 = b0 + (G - 1) * K + 16;
    const int i0 = b0 >> 5, i2 = (b2 - 1) >> 5, s2 = ((i2 + 1) << 5) - b2;
    const uint32_t a = w[i0 % NW], b = w[i2 % NW];
#pragma unroll
    for (int j = 0; j < G; ++j) s[G - 1 - j] = fsh(b, a, s2 + j * K);
}
template <int K>
__dpct_inline__ void states8_int(const uint32_t *w, int lane,
                                 uint32_t (&s)[8]) {
    const int p = lane * 8;
    if constexpr (K == 4) {
        states4(w[(lane + 31) & 31], w[lane], s);
    } else if constexpr (K == 1 || K == 2) {
        constexpr int NW = 8 * K, per = 32 / (8 * K);
        const int i1 = lane / per, i0 = (i1 + NW - 1) % NW;
        const uint32_t b = fsh(w[i1], w[i0], (per - 1 - lane % per) * 8 * K);
#pragma unroll
        for (int j = 0; j < 8; ++j) s[j] = b >> ((7 - j) * K);
    } else if constexpr (K == 3) {
        constexpr int NW = 24;
        const int b1 = (p + 257) * 3, b0 = b1 - 16, b2 = b1 + 21;
        const int i0 = b0 >> 5, i2 = (b2 - 1) >> 5, s2 = ((i2 + 1) << 5) - b2;
        const uint32_t a = w[i0 % NW], b = w[i2 % NW];
        const uint32_t hi = fsh(b, a, s2), lo = fsh(b, a, s2 + 12);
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
}
template <int K2>
__dpct_inline__ void states8_half(const uint32_t *w, int lane,
                                  uint32_t (&s)[8]) {
    constexpr int KA = K2 / 2, NW = 4 * K2, span = 18 + 3 * KA;
    const int e7 = (lane * 4 + 4) * K2 + 128 * K2;
#pragma unroll
    for (int g = 0; g < 2; ++g) {
        const int e = e7 - (1 - g) * 2 * K2;
        const int hi = (e - 1) >> 5, lo = (e - span) >> 5, sh = ((hi + 1) << 5) - e;
        const uint32_t x = fsh(w[hi % NW], w[lo % NW], sh);
        s[4 * g + 3] = x;
        s[4 * g + 2] = x >> (KA + 1);
        s[4 * g + 1] = x >> (2 * KA + 1);
        s[4 * g + 0] = x >> (3 * KA + 2);
    }
}
template <int K2, int cb, bool F32>
__dpct_inline__ void decode8(const uint32_t *w, int lane, float *v) {
    uint32_t s[8];
    if constexpr ((K2 & 1) != 0) states8_half<K2>(w, lane, s);
    else states8_int<K2 / 2>(w, lane, s);
#pragma unroll
    for (int j = 0; j < 8; j += 2) {
        sycl::float2 d;
        if constexpr (F32) d = decode2f<cb>(s[j] & 0xffffu, s[j + 1] & 0xffffu);
        else d = decode2<cb>(s[j] & 0xffffu, s[j + 1] & 0xffffu);
        v[j] = d.x();
        v[j + 1] = d.y();
    }
}

// ---------------------------------------------------------------- the rotation
// the 128-point transform of the 128 values a warp holds 4 per lane (value lane * 4 + i), over sqrt(128)
__dpct_inline__ void had128(float *v, int lane) {
    const float s0 = v[0] + v[1], d0 = v[0] - v[1], s1 = v[2] + v[3], d1 = v[2] - v[3];
    v[0] = s0 + s1;
    v[1] = d0 + d1;
    v[2] = s0 - s1;
    v[3] = d0 - d1;
#pragma unroll
    for (int m = 1; m < 32; m <<= 1) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            /*
            DPCT1108: '__shfl_xor_sync' was migrated with the experimental
            feature masked sub_group function which may not be supported by all
            compilers or runtimes. You may need to adjust the code.
            */
            const float o = dpct::experimental::permute_sub_group_by_xor(
                0xffffffffu, sycl::ext::oneapi::this_work_item::get_sub_group(),
                v[i], m);
            v[i] = (lane & m) ? o - v[i] : v[i] + o;
        }
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) v[i] *= kHad;
}

__dpct_inline__ float h2f(uint16_t b) {
    return sycl::vec<sycl::half, 1>(
               sycl::bit_cast<sycl::half, unsigned short>(b))
        .convert<float, sycl::rounding_mode::automatic>()[0];
}

// xs[i] = H(x * suh)[k0 + i] for i < kr (kr % 128 == 0); x from xf (F32) or xq (q8_1); every warp of the block
inline void rotate_in(const float *__restrict__ xf, const Q81 *__restrict__ xq,
                      const uint16_t *__restrict__ suh, int k0, int kr,
                      sycl::half *xs) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    const int lane = item_ct1.get_local_id(2) & 31,
              warp = item_ct1.get_local_id(2) >> 5;
    for (int c = warp; c < kr / 128; c += kWarps) {
        const int base = k0 + c * 128 + lane * 4;
        float v[4];
        if (xf != nullptr) {
#pragma unroll
            for (int i = 0; i < 4; ++i) v[i] = xf[base + i];
        } else {
            const Q81* b = xq + base / 32;
            const float d = b->ds[0];
#pragma unroll
            for (int i = 0; i < 4; ++i) v[i] = d * (float) b->qs[base % 32 + i];
        }
#pragma unroll
        for (int i = 0; i < 4; ++i) v[i] *= h2f(suh[base + i]);
        had128(v, lane);
#pragma unroll
        for (int i = 0; i < 4; ++i) xs[c * 128 + lane * 4 + i] =
            sycl::vec<float, 1>(v[i])
                .convert<sycl::half, sycl::rounding_mode::rte>()[0];
    }
}

// ---------------------------------------------------------------- the block GEMV
// a lane's 4 weights of one column times the activation's 4 inputs, added to a: the rounding spelled out, so the
// one-activation and the several-activation GEMVs (block_gemv, block_gemv_n) give each activation the same bits
__dpct_inline__ float dot4_acc(float a, const float *v, float x0, float x1,
                               float x2, float x3) {
    return maya::gpuport::fadd_rn(a, maya::gpuport::fmaf_rn(v[3], x3, maya::gpuport::fmaf_rn(v[2], x2, maya::gpuport::fmaf_rn(v[1], x1, maya::gpuport::fmul_rn(v[0], x0)))));
}

// red[c] (c < 128) = sum over the 16-row slices [ks0, ks1) of x' . W'[:, tc0 * 16 + c], x' = xs from slice ks0 on.
// tr: the matrix's first tile, ld tiles per slice row.  stage: kWarps * 32 K2 words, red: kWarps * 128 floats.
// Ends with a __syncthreads (red[0..127] complete).
template <int K2, int cb, bool F32>
/*
DPCT1110: The total declared local variable size in device function
block_gemv exceeds 128 bytes and may cause high register pressure. Consult with
your hardware vendor to find the total register size available and adjust the
code, or use smaller sub-group size to avoid high register pressure.
*/
inline void block_gemv(const uint32_t *__restrict__ tr, int ld, int tc0,
                       int ks0, int ks1, const sycl::half *xs, uint32_t *stage,
                       float *red) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    constexpr int W = 4 * K2, TW = 8 * W;
    const int lane = item_ct1.get_local_id(2) & 31,
              warp = item_ct1.get_local_id(2) >> 5;
    uint32_t* st = stage + warp * TW;
    float acc[8][2];
#pragma unroll
    for (int t = 0; t < 8; ++t) acc[t][0] = acc[t][1] = 0.0f;
    const int kk = (lane & 3) * 2;
    for (int ks = ks0 + warp; ks < ks1; ks += kWarps) {
        const uint32_t* src = tr + ((size_t) ks * ld + tc0) * W;
        sycl::group_barrier(sycl::ext::oneapi::this_work_item::get_sub_group());
#pragma unroll
        for (int i = lane; i < TW; i += 32) st[i] = src[i];
        sycl::group_barrier(sycl::ext::oneapi::this_work_item::get_sub_group());
        const sycl::half *xk = xs + (ks - ks0) * 16;
        const float
            x0 = sycl::vec<sycl::half, 1>(xk[kk])
                     .convert<float, sycl::rounding_mode::automatic>()[0],
            x1 = sycl::vec<sycl::half, 1>(xk[kk + 1])
                     .convert<float, sycl::rounding_mode::automatic>()[0];
        const float
            x2 = sycl::vec<sycl::half, 1>(xk[kk + 8])
                     .convert<float, sycl::rounding_mode::automatic>()[0],
            x3 = sycl::vec<sycl::half, 1>(xk[kk + 9])
                     .convert<float, sycl::rounding_mode::automatic>()[0];
#pragma unroll
        for (int t = 0; t < 8; ++t) {
            float v[8];
            decode8<K2, cb, F32>(st + t * W, lane, v);
            acc[t][0] = dot4_acc(acc[t][0], v, x0, x1, x2, x3);
            acc[t][1] = dot4_acc(acc[t][1], v + 4, x0, x1, x2, x3);
        }
    }
    // the 4 lanes of one lane / 4 hold the same two columns of every tile
#pragma unroll
    for (int t = 0; t < 8; ++t)
#pragma unroll
        for (int c = 0; c < 2; ++c) {
            /*
            DPCT1108: '__shfl_xor_sync' was migrated with the experimental
            feature masked sub_group function which may not be supported by all
            compilers or runtimes. You may need to adjust the code.
            */
            acc[t][c] += dpct::experimental::permute_sub_group_by_xor(
                0xffffffffu, sycl::ext::oneapi::this_work_item::get_sub_group(),
                acc[t][c], 1);
            /*
            DPCT1108: '__shfl_xor_sync' was migrated with the experimental
            feature masked sub_group function which may not be supported by all
            compilers or runtimes. You may need to adjust the code.
            */
            acc[t][c] += dpct::experimental::permute_sub_group_by_xor(
                0xffffffffu, sycl::ext::oneapi::this_work_item::get_sub_group(),
                acc[t][c], 2);
        }
    if ((lane & 3) == 0)
#pragma unroll
        for (int t = 0; t < 8; ++t) {
            red[warp * kCols + t * 16 + (lane >> 2)] = acc[t][0];
            red[warp * kCols + t * 16 + 8 + (lane >> 2)] = acc[t][1];
        }
    /*
    DPCT1065: Consider replacing sycl::nd_item::barrier() with
    sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better
    performance if there is no access to global memory.
    */
    item_ct1.barrier();
    if (item_ct1.get_local_id(2) < kCols) {
        float s = 0.0f;
#pragma unroll
        for (int w = 0; w < kWarps; ++w) s +=
            red[w * kCols + item_ct1.get_local_id(2)];
        red[item_ct1.get_local_id(2)] = s;
    }
    /*
    DPCT1065: Consider replacing sycl::nd_item::barrier() with
    sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better
    performance if there is no access to global memory.
    */
    item_ct1.barrier();
}

// block_gemv for nc activations at once (nc <= kNC; activation c's rotated slice at xs + c * kMaxKR): each lane decodes
// its 8 weights of a tile once and adds them into every activation's sums - as exllamav3's small-m GEMV and fused MoE
// kernels share a tile's decode among the rows of an MMA, but with block_gemv's own F32 arithmetic, so outc[c * 128 +
// i] (i < 128) is bit for bit block_gemv's red[i] for activation c alone.  Ends with a __syncthreads.
constexpr int kNC = 4;
template <int K2, int cb, bool F32>
/*
DPCT1110: The total declared local variable size in device function
block_gemv_n exceeds 128 bytes and may cause high register pressure. Consult
with your hardware vendor to find the total register size available and adjust
the code, or use smaller sub-group size to avoid high register pressure.
*/
inline void block_gemv_n(const uint32_t *__restrict__ tr, int ld, int tc0,
                         int ks0, int ks1, const sycl::half *xs, int nc,
                         uint32_t *stage, float *red, float *outc) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    constexpr int W = 4 * K2, TW = 8 * W;
    const int lane = item_ct1.get_local_id(2) & 31,
              warp = item_ct1.get_local_id(2) >> 5;
    uint32_t* st = stage + warp * TW;
    float acc[kNC][8][2];
#pragma unroll
    for (int c = 0; c < kNC; ++c)
#pragma unroll
        for (int t = 0; t < 8; ++t) acc[c][t][0] = acc[c][t][1] = 0.0f;
    const int kk = (lane & 3) * 2;
    for (int ks = ks0 + warp; ks < ks1; ks += kWarps) {
        const uint32_t* src = tr + ((size_t) ks * ld + tc0) * W;
        sycl::group_barrier(sycl::ext::oneapi::this_work_item::get_sub_group());
#pragma unroll
        for (int i = lane; i < TW; i += 32) st[i] = src[i];
        sycl::group_barrier(sycl::ext::oneapi::this_work_item::get_sub_group());
        float x[kNC][4];
#pragma unroll
        for (int c = 0; c < kNC; ++c) {
            const sycl::half *xk = xs + c * kMaxKR + (ks - ks0) * 16;
            if (c < nc) {
                x[c][0] =
                    sycl::vec<sycl::half, 1>(xk[kk])
                        .convert<float, sycl::rounding_mode::automatic>()[0];
                x[c][1] =
                    sycl::vec<sycl::half, 1>(xk[kk + 1])
                        .convert<float, sycl::rounding_mode::automatic>()[0];
                x[c][2] =
                    sycl::vec<sycl::half, 1>(xk[kk + 8])
                        .convert<float, sycl::rounding_mode::automatic>()[0];
                x[c][3] =
                    sycl::vec<sycl::half, 1>(xk[kk + 9])
                        .convert<float, sycl::rounding_mode::automatic>()[0];
            }
        }
#pragma unroll
        for (int t = 0; t < 8; ++t) {
            float v[8];
            decode8<K2, cb, F32>(st + t * W, lane, v);
#pragma unroll
            for (int c = 0; c < kNC; ++c)
                if (c < nc) {
                    acc[c][t][0] = dot4_acc(acc[c][t][0], v, x[c][0], x[c][1], x[c][2], x[c][3]);
                    acc[c][t][1] = dot4_acc(acc[c][t][1], v + 4, x[c][0], x[c][1], x[c][2], x[c][3]);
                }
        }
    }
    // per activation, block_gemv's reduction
#pragma unroll
    for (int c = 0; c < kNC; ++c) {
        if (c >= nc) break;
#pragma unroll
        for (int t = 0; t < 8; ++t)
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                /*
                DPCT1108: '__shfl_xor_sync' was migrated with the
                experimental feature masked sub_group function which may not be
                supported by all compilers or runtimes. You may need to adjust
                the code.
                */
                acc[c][t][h] += dpct::experimental::permute_sub_group_by_xor(
                    0xffffffffu,
                    sycl::ext::oneapi::this_work_item::get_sub_group(),
                    acc[c][t][h], 1);
                /*
                DPCT1108: '__shfl_xor_sync' was migrated with the
                experimental feature masked sub_group function which may not be
                supported by all compilers or runtimes. You may need to adjust
                the code.
                */
                acc[c][t][h] += dpct::experimental::permute_sub_group_by_xor(
                    0xffffffffu,
                    sycl::ext::oneapi::this_work_item::get_sub_group(),
                    acc[c][t][h], 2);
            }
        if ((lane & 3) == 0)
#pragma unroll
            for (int t = 0; t < 8; ++t) {
                red[warp * kCols + t * 16 + (lane >> 2)] = acc[c][t][0];
                red[warp * kCols + t * 16 + 8 + (lane >> 2)] = acc[c][t][1];
            }
        /*
        DPCT1118: SYCL group functions and algorithms must be encountered in
        converged control flow. You may need to adjust the code.
        */
        /*
        DPCT1065: Consider replacing sycl::nd_item::barrier() with
        sycl::nd_item::barrier(sycl::access::fence_space::local_space) for
        better performance if there is no access to global memory.
        */
        item_ct1.barrier();
        if (item_ct1.get_local_id(2) < kCols) {
            float s = 0.0f;
#pragma unroll
            for (int w = 0; w < kWarps; ++w) s +=
                red[w * kCols + item_ct1.get_local_id(2)];
            outc[c * kCols + item_ct1.get_local_id(2)] = s;
        }
        /*
        DPCT1118: SYCL group functions and algorithms must be encountered in
        converged control flow. You may need to adjust the code.
        */
        /*
        DPCT1065: Consider replacing sycl::nd_item::barrier() with
        sycl::nd_item::barrier(sycl::access::fence_space::local_space) for
        better performance if there is no access to global memory.
        */
        item_ct1.barrier();
    }
}

// one warp: y[c] = alpha * (H(red) * svh)[c] + bias[c] for the block's 128 outputs
__dpct_inline__ void epilogue(const float *red, const uint16_t *svh,
                              float alpha, const float *bias, float *y) {
    const int lane =
        sycl::ext::oneapi::this_work_item::get_nd_item<3>().get_local_id(2) &
        31;
    float v[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) v[i] = red[lane * 4 + i];
    had128(v, lane);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int c = lane * 4 + i;
        y[c] = maya::gpuport::fmaf_rn(maya::gpuport::fmul_rn(alpha, v[i]), h2f(svh[c]), bias != nullptr ? bias[c] : 0.0f);
    }
}

// ---------------------------------------------------------------- mv
struct KJob {
    const uint32_t* tr;
    const uint16_t* suh;
    const uint16_t* svh;
    const float* xf;
    const Q81* xq;
    float* y;
    const float* bias;
    float* part;       // S x n partial sums (S > 1); mv_n_kernel: nc x S x n
    unsigned* cnt;     // n / 128 counters, zero between launches
    float alpha;
    int k, n, ld, S, kr;
    int nc;            // mv_n_kernel: the activations (1..kNC), xf / xq / y advanced by these per activation
    size_t xf_cs, xq_cs, y_cs;   // (floats, bytes, floats)
};
struct KBatch {
    KJob j[kMaxMvJobs];
    int blk_end[kMaxMvJobs];
    int n;
};

// the dynamic shared memory of the several-activation kernels (mv_n_kernel, win_gu_kernel, win_down_kernel):
// red[kWarps][128] outc[kNC][128] gu[2][kNC][128] (F32), stage[kWarps * 32 K2] (words), xs[kNC][kMaxKR] (FP16) - up to
// 58 KB, past the 48 KB a launch gets without asking (set_smem)
constexpr size_t smem_n_bytes(int K2) {
    return (size_t) (kWarps * kCols + kNC * kCols + 2 * kNC * kCols) * 4 + (size_t) kWarps * 32 * K2 * 4 +
           (size_t) kNC * kMaxKR * 2;
}
struct SmemN {
    float *red, *outc, *gu;
    uint32_t* stage;
    sycl::half *xs;
};
template <int K2> __dpct_inline__ SmemN smem_n(unsigned char *p) {
    SmemN s;
    s.red = (float*) p;
    s.outc = s.red + kWarps * kCols;
    s.gu = s.outc + kNC * kCols;
    s.stage = (uint32_t*) (s.gu + 2 * kNC * kCols);
    s.xs = (sycl::half *)(s.stage + kWarps * 32 * K2);
    return s;
}

template <int K2, int cb, bool F32>
__dpct_inline__ void mv_kernel(const KBatch b) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
EXL3_F32_KERNEL(F32);
    auto &xs = *sycl::ext::oneapi::group_local_memory_for_overwrite<
        sycl::half[kMaxKR]>(
        sycl::ext::oneapi::this_work_item::get_work_group<3>());
    auto &stage = *sycl::ext::oneapi::group_local_memory_for_overwrite<
        uint32_t[kWarps * 32 * K2]>(
        sycl::ext::oneapi::this_work_item::get_work_group<3>());
    auto &red = *sycl::ext::oneapi::group_local_memory_for_overwrite<
        float[kWarps * kCols]>(
        sycl::ext::oneapi::this_work_item::get_work_group<3>());
    auto &last = *sycl::ext::oneapi::group_local_memory_for_overwrite<int>(
        sycl::ext::oneapi::this_work_item::get_work_group<3>());
    int ji = 0;
    while ((int)item_ct1.get_group(2) >= b.blk_end[ji])++ ji;
    const KJob& J = b.j[ji];
    const int local =
        (int)item_ct1.get_group(2) - (ji > 0 ? b.blk_end[ji - 1] : 0);
    const int g = local / J.S, sp = local % J.S;
    const int k0 = sp * J.kr, k1 = sycl::min(J.k, k0 + J.kr);
    rotate_in(J.xf, J.xq, J.suh, k0, k1 - k0, xs);
    /*
    DPCT1065: Consider replacing sycl::nd_item::barrier() with
    sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better
    performance if there is no access to global memory.
    */
    item_ct1.barrier();
    block_gemv<K2, cb, F32>(J.tr, J.ld, g * 8, k0 / 16, k1 / 16, xs, stage, red);
    const int warp = item_ct1.get_local_id(2) >> 5;
    if (J.S == 1) {
        if (warp == 0)
            epilogue(red, J.svh + g * kCols, J.alpha, J.bias != nullptr ? J.bias + g * kCols : nullptr,
                     J.y + g * kCols);
        return;
    }
    if (item_ct1.get_local_id(2) < kCols)
        J.part[(size_t)sp * J.n + g * kCols + item_ct1.get_local_id(2)] =
        red[item_ct1.get_local_id(2)];
    /*
    DPCT1078: Consider replacing memory_order::acq_rel with
    memory_order::seq_cst for correctness if strong memory order restrictions
    are needed.
    */
    sycl::atomic_fence(sycl::memory_order::acq_rel, sycl::memory_scope::device);
    /*
    DPCT1065: Consider replacing sycl::nd_item::barrier() with
    sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better
    performance if there is no access to global memory.
    */
    item_ct1.barrier();
    if (item_ct1.get_local_id(2) == 0) last =
        dpct::atomic_fetch_add<sycl::access::address_space::generic_space>(
            &J.cnt[g], 1u) == (unsigned)(J.S - 1);
    /*
    DPCT1065: Consider replacing sycl::nd_item::barrier() with
    sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better
    performance if there is no access to global memory.
    */
    item_ct1.barrier();
    if (!last) return;
    /*
    DPCT1078: Consider replacing memory_order::acq_rel with
    memory_order::seq_cst for correctness if strong memory order restrictions
    are needed.
    */
    sycl::atomic_fence(sycl::memory_order::acq_rel, sycl::memory_scope::device);
    if (item_ct1.get_local_id(2) < kCols) {
        float s = 0.0f;
#pragma unroll
        for (int i = 0; i < J.S; ++i) s +=
            maya::gpuport::dev_load((const float *)&J
                 .part[(size_t)i * J.n + g * kCols + item_ct1.get_local_id(2)]);
        red[item_ct1.get_local_id(2)] = s;
    }
    /*
    DPCT1065: Consider replacing sycl::nd_item::barrier() with
    sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better
    performance if there is no access to global memory.
    */
    item_ct1.barrier();
    if (warp == 0)
        epilogue(red, J.svh + g * kCols, J.alpha, J.bias != nullptr ? J.bias + g * kCols : nullptr, J.y + g * kCols);
    if (item_ct1.get_local_id(2) == 0) J.cnt[g] = 0u;
}

// mv_kernel for a job's nc activations at once (a verify window's tokens): the same input split, the weights read and
// decoded once for all of them (block_gemv_n), each activation's partials and sums in mv_kernel's order - every
// activation's y is mv_kernel's for it alone, bit for bit
template <int K2, int cb, bool F32>
__dpct_inline__ void mv_n_kernel(const KBatch b, uint8_t *dpct_local) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
EXL3_F32_KERNEL(F32);
    auto smem_raw = (unsigned char *)dpct_local;
    const SmemN sm = smem_n<K2>(smem_raw);
    auto &last = *sycl::ext::oneapi::group_local_memory_for_overwrite<int>(
        sycl::ext::oneapi::this_work_item::get_work_group<3>());
    int ji = 0;
    while ((int)item_ct1.get_group(2) >= b.blk_end[ji])++ ji;
    const KJob& J = b.j[ji];
    const int local =
        (int)item_ct1.get_group(2) - (ji > 0 ? b.blk_end[ji - 1] : 0);
    const int g = local / J.S, sp = local % J.S;
    const int k0 = sp * J.kr, k1 = sycl::min(J.k, k0 + J.kr);
#pragma unroll
    for (int c = 0; c < J.nc; ++c)
        rotate_in(J.xf != nullptr ? J.xf + c * J.xf_cs : nullptr,
                  J.xq != nullptr ? (const Q81*) ((const uint8_t*) J.xq + c * J.xq_cs) : nullptr, J.suh, k0, k1 - k0,
                  sm.xs + c * kMaxKR);
    /*
    DPCT1065: Consider replacing sycl::nd_item::barrier() with
    sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better
    performance if there is no access to global memory.
    */
    item_ct1.barrier();
    block_gemv_n<K2, cb, F32>(J.tr, J.ld, g * 8, k0 / 16, k1 / 16, sm.xs, J.nc, sm.stage, sm.red, sm.outc);
    const int warp = item_ct1.get_local_id(2) >> 5;
    const float* bias = J.bias != nullptr ? J.bias + g * kCols : nullptr;
    if (J.S == 1) {
        if (warp < J.nc)
            epilogue(sm.outc + warp * kCols, J.svh + g * kCols, J.alpha, bias, J.y + warp * J.y_cs + g * kCols);
        return;
    }
    if (item_ct1.get_local_id(2) < kCols)
#pragma unroll
        for (int c = 0; c < J.nc; ++c)
            J.part[((size_t)c * J.S + sp) * J.n + g * kCols +
                   item_ct1.get_local_id(2)] =
                sm.outc[c * kCols + item_ct1.get_local_id(2)];
    /*
    DPCT1078: Consider replacing memory_order::acq_rel with
    memory_order::seq_cst for correctness if strong memory order restrictions
    are needed.
    */
    sycl::atomic_fence(sycl::memory_order::acq_rel, sycl::memory_scope::device);
    /*
    DPCT1065: Consider replacing sycl::nd_item::barrier() with
    sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better
    performance if there is no access to global memory.
    */
    item_ct1.barrier();
    if (item_ct1.get_local_id(2) == 0) last =
        dpct::atomic_fetch_add<sycl::access::address_space::generic_space>(
            &J.cnt[g], 1u) == (unsigned)(J.S - 1);
    /*
    DPCT1065: Consider replacing sycl::nd_item::barrier() with
    sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better
    performance if there is no access to global memory.
    */
    item_ct1.barrier();
    if (!last) return;
    /*
    DPCT1078: Consider replacing memory_order::acq_rel with
    memory_order::seq_cst for correctness if strong memory order restrictions
    are needed.
    */
    sycl::atomic_fence(sycl::memory_order::acq_rel, sycl::memory_scope::device);
    if (item_ct1.get_local_id(2) < kCols)
        for (int c = 0; c < J.nc; ++c) {
            float s = 0.0f;
#pragma unroll
            for (int i = 0; i < J.S; ++i)
                s += maya::gpuport::dev_load((const float *)&J
                          .part[((size_t)c * J.S + i) * J.n + g * kCols +
                                item_ct1.get_local_id(2)]);
            sm.outc[c * kCols + item_ct1.get_local_id(2)] = s;
        }
    /*
    DPCT1065: Consider replacing sycl::nd_item::barrier() with
    sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better
    performance if there is no access to global memory.
    */
    item_ct1.barrier();
    if (warp < J.nc) epilogue(sm.outc + warp * kCols, J.svh + g * kCols, J.alpha, bias, J.y + warp * J.y_cs + g * kCols);
    if (item_ct1.get_local_id(2) == 0) J.cnt[g] = 0u;
}

// ---------------------------------------------------------------- the routed experts
struct KMoe {
    const unsigned long long* plan_ptr;
    const float* plan_w;
    const float* cpu_part;
    const int* cpu_flag;
    const float* x;
    float* h;            // [k][n_ff]
    const float* sh_out;
    float* out;
    float* part;         // [k][n_embd]
    unsigned* cnt;       // n_embd / 128
    size_t suh[3], svh[3], tr[3];
    int k, n_embd, n_ff;
    float limit;
};

// the pieces the token's experts (moe_*_kernel) and a window's grouped experts (win_*_kernel) share, so each window
// token gets the token path's bits: one warp's output block of 128 (H, then svh) ...
__dpct_inline__ void block_out(const float *red, const uint16_t *svh,
                               float *dst) {
    const int lane =
        sycl::ext::oneapi::this_work_item::get_nd_item<3>().get_local_id(2) &
        31;
    float v[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) v[i] = red[lane * 4 + i];
    had128(v, lane);
#pragma unroll
    for (int i = 0; i < 4; ++i) dst[lane * 4 + i] = maya::gpuport::fmul_rn(v[i], h2f(svh[lane * 4 + i]));
}
// ... the clamped swiglu ...
__dpct_inline__ float swiglu(float gv, float uv, float limit) {
    if (limit > 0.0f) {
        gv = sycl::fmin(gv, limit);
        uv = sycl::fmin(sycl::fmax(uv, -limit), limit);
    }
    return maya::gpuport::fmul_rn(maya::gpuport::fdiv_rn(gv, maya::gpuport::fadd_rn(1.0f, sycl::native::exp(-gv))), uv);
}
// ... and one output's sum: the experts' rows in plan order (p[i]: expert i's, 0 for one not on the device), the CPU
// lane's part when flagged (cpu_part: null when not), the shared expert's row (sh: 0 without one)
__dpct_inline__ float combine(const float *plan_w, const float *p, int k,
                              const float *cpu_part, float sh) {
    float m = 0.0f;
#pragma unroll
    for (int i = 0; i < k; ++i) m = maya::gpuport::fmaf_rn(plan_w[i], p[i], m);
    if (cpu_part != nullptr) m = maya::gpuport::fadd_rn(m, *cpu_part);
    return maya::gpuport::fadd_rn(m, sh);
}

// grid (n_ff / 128, k): expert blockIdx.y's gate and up for 128 h values, then the clamped swiglu
template <int K2, int cb, bool F32>
__dpct_inline__ void moe_gate_up_kernel(const KMoe a) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
EXL3_F32_KERNEL(F32);
    auto &xs = *sycl::ext::oneapi::group_local_memory_for_overwrite<
        sycl::half[2][kMaxKR]>(
        sycl::ext::oneapi::this_work_item::get_work_group<3>());
    auto &stage = *sycl::ext::oneapi::group_local_memory_for_overwrite<
        uint32_t[kWarps * 32 * K2]>(
        sycl::ext::oneapi::this_work_item::get_work_group<3>());
    auto &red = *sycl::ext::oneapi::group_local_memory_for_overwrite<
        float[kWarps * kCols]>(
        sycl::ext::oneapi::this_work_item::get_work_group<3>());
    auto &gu =
        *sycl::ext::oneapi::group_local_memory_for_overwrite<float[2][kCols]>(
            sycl::ext::oneapi::this_work_item::get_work_group<3>());
    const int ei = item_ct1.get_group(1), g = item_ct1.get_group(2);
    const unsigned long long ptr = a.plan_ptr[ei];
    if (ptr == 0ull) return;
    const uint8_t* blob = (const uint8_t*) ptr;
    const int warp = item_ct1.get_local_id(2) >> 5;
#pragma unroll
    for (int r = 0; r < 2; ++r) rotate_in(
        a.x, nullptr, (const uint16_t *)(blob + a.suh[r]), 0, a.n_embd, xs[r]);
    /*
    DPCT1065: Consider replacing sycl::nd_item::barrier() with
    sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better
    performance if there is no access to global memory.
    */
    item_ct1.barrier();
#pragma unroll
    for (int r = 0; r < 2; ++r) {
        block_gemv<K2, cb, F32>((const uint32_t*) (blob + a.tr[r]), a.n_ff / 16, g * 8, 0, a.n_embd / 16, xs[r], stage,
                                red);
        if (warp == 0) block_out(red, (const uint16_t*) (blob + a.svh[r]) + g * kCols, gu[r]);
        /*
        DPCT1118: SYCL group functions and algorithms must be encountered in
        converged control flow. You may need to adjust the code.
        */
        /*
        DPCT1065: Consider replacing sycl::nd_item::barrier() with
        sycl::nd_item::barrier(sycl::access::fence_space::local_space) for
        better performance if there is no access to global memory.
        */
        item_ct1.barrier();
    }
    if (item_ct1.get_local_id(2) < kCols)
        a.h[(size_t)ei * a.n_ff + g * kCols + item_ct1.get_local_id(2)] =
            swiglu(gu[0][item_ct1.get_local_id(2)],
                   gu[1][item_ct1.get_local_id(2)], a.limit);
}

// moe_gate_up_kernel with gate and up in blocks of their own (grid (n_ff / 128, k, 2), z: gate / up): a token's ~5
// VRAM experts gave the V100's 80 SMs 80 blocks, each through 2 x 4096 inputs in turn (179 us against moe_down's 68
// for as many bytes).  Each block's product and block_out are moe_gate_up_kernel's; it leaves its 128 values in part
// ([k][2][n_ff], the stream's scratch - live only within the kernel), and the second of an (expert, output block)'s
// pair to finish takes both through the swiglu - the same bits (MAYA_EXL3_GU_SPLIT=0: moe_gate_up_kernel)
template <int K2, int cb, bool F32>
__dpct_inline__ void moe_gate_up2_kernel(const KMoe a) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
EXL3_F32_KERNEL(F32);
    auto &xs = *sycl::ext::oneapi::group_local_memory_for_overwrite<
        sycl::half[kMaxKR]>(
        sycl::ext::oneapi::this_work_item::get_work_group<3>());
    auto &stage = *sycl::ext::oneapi::group_local_memory_for_overwrite<
        uint32_t[kWarps * 32 * K2]>(
        sycl::ext::oneapi::this_work_item::get_work_group<3>());
    auto &red = *sycl::ext::oneapi::group_local_memory_for_overwrite<
        float[kWarps * kCols]>(
        sycl::ext::oneapi::this_work_item::get_work_group<3>());
    auto &last = *sycl::ext::oneapi::group_local_memory_for_overwrite<int>(
        sycl::ext::oneapi::this_work_item::get_work_group<3>());
    const int ei = item_ct1.get_group(1), g = item_ct1.get_group(2),
              r = item_ct1.get_group(0);
    const unsigned long long ptr = a.plan_ptr[ei];
    if (ptr == 0ull) return;
    const uint8_t* blob = (const uint8_t*) ptr;
    const int warp = item_ct1.get_local_id(2) >> 5;
    rotate_in(a.x, nullptr, (const uint16_t*) (blob + a.suh[r]), 0, a.n_embd, xs);
    /*
    DPCT1065: Consider replacing sycl::nd_item::barrier() with
    sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better
    performance if there is no access to global memory.
    */
    item_ct1.barrier();
    block_gemv<K2, cb, F32>((const uint32_t*) (blob + a.tr[r]), a.n_ff / 16, g * 8, 0, a.n_embd / 16, xs, stage, red);
    float* gu = a.part + ((size_t) ei * 2) * a.n_ff + g * kCols;
    if (warp == 0) block_out(red, (const uint16_t*) (blob + a.svh[r]) + g * kCols, gu + (size_t) r * a.n_ff);
    /*
    DPCT1078: Consider replacing memory_order::acq_rel with
    memory_order::seq_cst for correctness if strong memory order restrictions
    are needed.
    */
    sycl::atomic_fence(sycl::memory_order::acq_rel, sycl::memory_scope::device);
    /*
    DPCT1065: Consider replacing sycl::nd_item::barrier() with
    sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better
    performance if there is no access to global memory.
    */
    item_ct1.barrier();
    unsigned* cnt = a.cnt + (size_t) ei * (a.n_ff / kCols) + g;
    if (item_ct1.get_local_id(2) == 0) last =
        dpct::atomic_fetch_add<sycl::access::address_space::generic_space>(
            cnt, 1u) == 1u;
    /*
    DPCT1065: Consider replacing sycl::nd_item::barrier() with
    sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better
    performance if there is no access to global memory.
    */
    item_ct1.barrier();
    if (!last) return;
    /*
    DPCT1078: Consider replacing memory_order::acq_rel with
    memory_order::seq_cst for correctness if strong memory order restrictions
    are needed.
    */
    sycl::atomic_fence(sycl::memory_order::acq_rel, sycl::memory_scope::device);
    if (item_ct1.get_local_id(2) < kCols)
        a.h[(size_t)ei * a.n_ff + g * kCols + item_ct1.get_local_id(2)] =
            swiglu(
                maya::gpuport::dev_load((const float *)&gu[item_ct1.get_local_id(2)]),
                maya::gpuport::dev_load((const float *)&gu[a.n_ff + item_ct1.get_local_id(2)]),
                a.limit);
    if (item_ct1.get_local_id(2) == 0) *cnt = 0u;
}

// grid (n_embd / 128, k): expert blockIdx.y's down rows for 128 outputs; the last block of each output block adds
// the experts up in plan order (as the engine's moe_down), then the CPU lane's part and the shared expert
template <int K2, int cb, bool F32>
__dpct_inline__ void moe_down_kernel(const KMoe a) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
EXL3_F32_KERNEL(F32);
    auto &xs = *sycl::ext::oneapi::group_local_memory_for_overwrite<
        sycl::half[kMaxKR]>(
        sycl::ext::oneapi::this_work_item::get_work_group<3>());
    auto &stage = *sycl::ext::oneapi::group_local_memory_for_overwrite<
        uint32_t[kWarps * 32 * K2]>(
        sycl::ext::oneapi::this_work_item::get_work_group<3>());
    auto &red = *sycl::ext::oneapi::group_local_memory_for_overwrite<
        float[kWarps * kCols]>(
        sycl::ext::oneapi::this_work_item::get_work_group<3>());
    auto &last = *sycl::ext::oneapi::group_local_memory_for_overwrite<int>(
        sycl::ext::oneapi::this_work_item::get_work_group<3>());
    const int ei = item_ct1.get_group(1), g = item_ct1.get_group(2);
    const unsigned long long ptr = a.plan_ptr[ei];
    const int warp = item_ct1.get_local_id(2) >> 5;
    float* part = a.part + (size_t) ei * a.n_embd + g * kCols;
    if (ptr != 0ull) {
        const uint8_t* blob = (const uint8_t*) ptr;
        rotate_in(a.h + (size_t) ei * a.n_ff, nullptr, (const uint16_t*) (blob + a.suh[2]), 0, a.n_ff, xs);
        /*
        DPCT1118: SYCL group functions and algorithms must be encountered in
        converged control flow. You may need to adjust the code.
        */
        /*
        DPCT1065: Consider replacing sycl::nd_item::barrier() with
        sycl::nd_item::barrier(sycl::access::fence_space::local_space) for
        better performance if there is no access to global memory.
        */
        item_ct1.barrier();
        block_gemv<K2, cb, F32>((const uint32_t*) (blob + a.tr[2]), a.n_embd / 16, g * 8, 0, a.n_ff / 16, xs, stage,
                                red);
        if (warp == 0) block_out(red, (const uint16_t*) (blob + a.svh[2]) + g * kCols, part);
    } else if (item_ct1.get_local_id(2) < kCols) {
        part[item_ct1.get_local_id(2)] = 0.0f;
    }
    /*
    DPCT1078: Consider replacing memory_order::acq_rel with
    memory_order::seq_cst for correctness if strong memory order restrictions
    are needed.
    */
    sycl::atomic_fence(sycl::memory_order::acq_rel, sycl::memory_scope::device);
    /*
    DPCT1065: Consider replacing sycl::nd_item::barrier() with
    sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better
    performance if there is no access to global memory.
    */
    item_ct1.barrier();
    if (item_ct1.get_local_id(2) == 0) last =
        dpct::atomic_fetch_add<sycl::access::address_space::generic_space>(
            &a.cnt[g], 1u) == (unsigned)(a.k - 1);
    /*
    DPCT1065: Consider replacing sycl::nd_item::barrier() with
    sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better
    performance if there is no access to global memory.
    */
    item_ct1.barrier();
    if (!last) return;
    /*
    DPCT1078: Consider replacing memory_order::acq_rel with
    memory_order::seq_cst for correctness if strong memory order restrictions
    are needed.
    */
    sycl::atomic_fence(sycl::memory_order::acq_rel, sycl::memory_scope::device);
    if (item_ct1.get_local_id(2) < kCols) {
        const int r = g * kCols + item_ct1.get_local_id(2);
        float p[8];
#pragma unroll
        for (int i = 0; i < a.k; ++i)
            p[i] = maya::gpuport::dev_load((const float *)&a.part[(size_t)i * a.n_embd + r]);
        a.out[r] = combine(a.plan_w, p, a.k, a.cpu_flag != nullptr && *a.cpu_flag ? a.cpu_part + r : nullptr,
                           a.sh_out != nullptr ? a.sh_out[r] : 0.0f);
    }
    if (item_ct1.get_local_id(2) == 0) a.cnt[g] = 0u;
}

// ---------------------------------------------------------------- a verify window's routed experts
// gf::moe_win_experts' grouping (group g: one expert, its blob at grp_ptr[g]; its entries e = t * 8 + i at
// grp_ent[grp_start[g] ..)), each group's weights read and decoded once for up to kNC of its tokens at a time (as
// exllamav3's fused MoE runs a run of slots that picked one expert as the rows of one MMA tile), with the token
// path's arithmetic per entry: every token's output is moe_gate_up + moe_down's for it alone, bit for bit
struct KWin {
    const unsigned long long* grp_ptr;
    const int *grp_start, *grp_ent, *n_groups;
    const unsigned long long* plan_ptr;
    const float* plan_w;
    const float* cpu_part;
    const int* cpu_flag;
    const float* x;
    size_t x_stride;
    float* h;            // [T * 8][n_ff]
    float* part;         // [T * 8][n_embd]
    const float* sh_out; // [T][n_embd]
    float* out;
    size_t out_stride;
    size_t suh[3], svh[3], tr[3];
    int k, n_embd, n_ff;
    float limit;
};

// grid (n_ff / 128, groups at most): group blockIdx.y's gate and up for 128 h values of each entry, the clamped swiglu
template <int K2, int cb, bool F32>
__dpct_inline__ void win_gu_kernel(const KWin a, uint8_t *dpct_local) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
EXL3_F32_KERNEL(F32);
    auto smem_raw = (unsigned char *)dpct_local;
    const SmemN sm = smem_n<K2>(smem_raw);
    const int grp = item_ct1.get_group(1), g = item_ct1.get_group(2);
    if (grp >= *a.n_groups) return;
    const uint8_t* blob = (const uint8_t*) a.grp_ptr[grp];
    const int warp = item_ct1.get_local_id(2) >> 5;
    const int m1 = a.grp_start[grp + 1];
    for (int m0 = a.grp_start[grp]; m0 < m1; m0 += kNC) {
        const int nc = sycl::min(kNC, m1 - m0);
#pragma unroll
        for (int r = 0; r < 2; ++r) {
#pragma unroll
            for (int c = 0; c < nc; ++c)
                rotate_in(a.x + (size_t) (a.grp_ent[m0 + c] >> 3) * a.x_stride, nullptr,
                          (const uint16_t*) (blob + a.suh[r]), 0, a.n_embd, sm.xs + c * kMaxKR);
            /*
            DPCT1118: SYCL group functions and algorithms must be encountered
            in converged control flow. You may need to adjust the code.
            */
            /*
            DPCT1065: Consider replacing sycl::nd_item::barrier() with
            sycl::nd_item::barrier(sycl::access::fence_space::local_space) for
            better performance if there is no access to global memory.
            */
            item_ct1.barrier();
            block_gemv_n<K2, cb, F32>((const uint32_t*) (blob + a.tr[r]), a.n_ff / 16, g * 8, 0, a.n_embd / 16, sm.xs,
                                      nc, sm.stage, sm.red, sm.outc);
            if (warp < nc)
                block_out(sm.outc + warp * kCols, (const uint16_t*) (blob + a.svh[r]) + g * kCols,
                          sm.gu + (r * kNC + warp) * kCols);
            /*
            DPCT1118: SYCL group functions and algorithms must be encountered
            in converged control flow. You may need to adjust the code.
            */
            /*
            DPCT1065: Consider replacing sycl::nd_item::barrier() with
            sycl::nd_item::barrier(sycl::access::fence_space::local_space) for
            better performance if there is no access to global memory.
            */
            item_ct1.barrier();
        }
        if (item_ct1.get_local_id(2) < kCols)
#pragma unroll
            for (int c = 0; c < nc; ++c)
                a.h[(size_t)a.grp_ent[m0 + c] * a.n_ff + g * kCols +
                    item_ct1.get_local_id(2)] =
                    swiglu(sm.gu[c * kCols + item_ct1.get_local_id(2)],
                           sm.gu[(kNC + c) * kCols + item_ct1.get_local_id(2)],
                           a.limit);
        /*
        DPCT1118: SYCL group functions and algorithms must be encountered in
        converged control flow. You may need to adjust the code.
        */
        /*
        DPCT1065: Consider replacing sycl::nd_item::barrier() with
        sycl::nd_item::barrier(sycl::access::fence_space::local_space) for
        better performance if there is no access to global memory.
        */
        item_ct1.barrier();
    }
}

// grid (n_embd / 128, groups at most): group blockIdx.y's down rows for 128 outputs of each entry into its part rows
template <int K2, int cb, bool F32>
__dpct_inline__ void win_down_kernel(const KWin a, uint8_t *dpct_local) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
EXL3_F32_KERNEL(F32);
    auto smem_raw = (unsigned char *)dpct_local;
    const SmemN sm = smem_n<K2>(smem_raw);
    const int grp = item_ct1.get_group(1), g = item_ct1.get_group(2);
    if (grp >= *a.n_groups) return;
    const uint8_t* blob = (const uint8_t*) a.grp_ptr[grp];
    const int warp = item_ct1.get_local_id(2) >> 5;
    const int m1 = a.grp_start[grp + 1];
    for (int m0 = a.grp_start[grp]; m0 < m1; m0 += kNC) {
        const int nc = sycl::min(kNC, m1 - m0);
#pragma unroll
        for (int c = 0; c < nc; ++c)
            rotate_in(a.h + (size_t) a.grp_ent[m0 + c] * a.n_ff, nullptr, (const uint16_t*) (blob + a.suh[2]), 0,
                      a.n_ff, sm.xs + c * kMaxKR);
        /*
        DPCT1118: SYCL group functions and algorithms must be encountered in
        converged control flow. You may need to adjust the code.
        */
        /*
        DPCT1065: Consider replacing sycl::nd_item::barrier() with
        sycl::nd_item::barrier(sycl::access::fence_space::local_space) for
        better performance if there is no access to global memory.
        */
        item_ct1.barrier();
        block_gemv_n<K2, cb, F32>((const uint32_t*) (blob + a.tr[2]), a.n_embd / 16, g * 8, 0, a.n_ff / 16, sm.xs, nc,
                                  sm.stage, sm.red, sm.outc);
        if (warp < nc)
            block_out(sm.outc + warp * kCols, (const uint16_t*) (blob + a.svh[2]) + g * kCols,
                      a.part + (size_t) a.grp_ent[m0 + warp] * a.n_embd + g * kCols);
        /*
        DPCT1118: SYCL group functions and algorithms must be encountered in
        converged control flow. You may need to adjust the code.
        */
        /*
        DPCT1065: Consider replacing sycl::nd_item::barrier() with
        sycl::nd_item::barrier(sycl::access::fence_space::local_space) for
        better performance if there is no access to global memory.
        */
        item_ct1.barrier();
    }
}

// grid (n_embd / 128, T): each token's outputs, moe_down_kernel's combine (an entry off the device adds 0)
__dpct_inline__ void win_combine_kernel(const KWin a) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    const int t = item_ct1.get_group(1),
              r = item_ct1.get_group(2) * kCols + item_ct1.get_local_id(2);
    float p[8];
    for (int i = 0; i < a.k; ++i) {
        const int e = t * 8 + i;
        p[i] = a.plan_ptr[e] != 0ull ? a.part[(size_t) e * a.n_embd + r] : 0.0f;
    }
    a.out[(size_t) t * a.out_stride + r] =
        combine(a.plan_w + t * 8, p, a.k, a.cpu_flag[t] ? a.cpu_part + (size_t) t * a.n_embd + r : nullptr,
                a.sh_out != nullptr ? a.sh_out[(size_t) t * a.n_embd + r] : 0.0f);
}

// ---------------------------------------------------------------- dispatch
// F(K2, cb, F32) for K 1..8 (K2 = 2 K) and the three codebooks, and for the half-integer K 1.5 / 2.5 / 3.5 (K2 3, 5, 7)
// with mul1 (exl3.cu's dispatch); F32: the decode without FP16 arithmetic (decode2f, legacy_f32())
template <template <int, int, bool> class F, typename... A>
bool dispatch(int K2, int cb, bool f32, A&&... args) {
#define EXL3_RUN(KK, CB)                                                 \
    if (f32) F<KK, CB, true>::run(std::forward<A>(args)...);             \
    else F<KK, CB, false>::run(std::forward<A>(args)...);
#define EXL3_CASE(KK)                                                    \
    case KK:                                                             \
        if (cb == 2) {                                                   \
            EXL3_RUN(KK, 2)                                              \
        } else if (cb == 1) {                                            \
            EXL3_RUN(KK, 1)                                              \
        } else {                                                         \
            EXL3_RUN(KK, 0)                                              \
        }                                                                \
        return true;
#define EXL3_HALF(KK)                                                    \
    case KK:                                                             \
        if (cb != 2) return false;                                       \
        EXL3_RUN(KK, 2)                                                  \
        return true;
    if (cb < 0 || cb > 2) return false;
    switch (K2) {
        EXL3_CASE(2) EXL3_CASE(4) EXL3_CASE(6) EXL3_CASE(8) EXL3_CASE(10) EXL3_CASE(12) EXL3_CASE(14) EXL3_CASE(16)
        EXL3_HALF(3) EXL3_HALF(5) EXL3_HALF(7)
        default: return false;
    }
#undef EXL3_HALF
#undef EXL3_CASE
#undef EXL3_RUN
}

template <int K2, int cb, bool F32> struct RunMv {
    static void run(const KBatch &b, int blocks, dpct::queue_ptr s) {
        auto exp_props = sycl::ext::oneapi::experimental::properties{
            sycl::ext::oneapi::experimental::use_root_sync};
        dpct::has_capability_or_fail(s->get_device(), {sycl::aspect::fp16});

        s->parallel_for<
            dpct_kernel_name<class mv_kernel_371c5e, dpct_kernel_scalar<K2>,
                             dpct_kernel_scalar<cb>, dpct_kernel_scalar<F32>>>(
            sycl::nd_range<3>(sycl::range(1, 1, blocks) *
                                  sycl::range(1, 1, kThreads),
                              sycl::range(1, 1, kThreads)),
            exp_props,
            [=](sycl::nd_item<3> item_ct1) [[sycl::reqd_sub_group_size(32)]] {
                mv_kernel<K2, cb, F32>(b);
            });
    }
};
template <int K2, int cb, bool F32> struct RunMvN {
    static void run(const KBatch &b, int blocks, dpct::queue_ptr s) {
        auto exp_props = sycl::ext::oneapi::experimental::properties{
            sycl::ext::oneapi::experimental::use_root_sync};
        dpct::has_capability_or_fail(s->get_device(), {sycl::aspect::fp16});

        s->submit([&](sycl::handler &cgh) {
            sycl::local_accessor<uint8_t, 1> dpct_local_acc_ct1(
                sycl::range(smem_n_bytes(K2)), cgh);

            cgh.parallel_for<dpct_kernel_name<
                class mv_n_kernel_a7127c, dpct_kernel_scalar<K2>,
                dpct_kernel_scalar<cb>, dpct_kernel_scalar<F32>>>(
                sycl::nd_range<3>(sycl::range(1, 1, blocks) *
                                      sycl::range(1, 1, kThreads),
                                  sycl::range(1, 1, kThreads)),
                exp_props,
                [=](sycl::nd_item<3> item_ct1)
                    [[sycl::reqd_sub_group_size(32)]] {
                        mv_n_kernel<K2, cb, F32>(
                            b, dpct_local_acc_ct1
                                   .get_multi_ptr<sycl::access::decorated::no>()
                                   .get());
                    });
        });
    }
};
template <int K2, int cb, bool F32> struct RunWin {
    static void run(const KWin &a, int groups, dpct::queue_ptr s) {
        auto exp_props = sycl::ext::oneapi::experimental::properties{
            sycl::ext::oneapi::experimental::use_root_sync};
        dpct::has_capability_or_fail(s->get_device(), {sycl::aspect::fp16});

        s->submit([&](sycl::handler &cgh) {
            sycl::local_accessor<uint8_t, 1> dpct_local_acc_ct1(
                sycl::range(smem_n_bytes(K2)), cgh);

            cgh.parallel_for<dpct_kernel_name<
                class win_gu_kernel_86cdd3, dpct_kernel_scalar<K2>,
                dpct_kernel_scalar<cb>, dpct_kernel_scalar<F32>>>(
                sycl::nd_range<3>(sycl::range(1, (unsigned)groups,
                                              (unsigned)(a.n_ff / kCols)) *
                                      sycl::range(1, 1, kThreads),
                                  sycl::range(1, 1, kThreads)),
                exp_props,
                [=](sycl::nd_item<3> item_ct1)
                    [[sycl::reqd_sub_group_size(32)]] {
                        win_gu_kernel<K2, cb, F32>(
                            a, dpct_local_acc_ct1
                                   .get_multi_ptr<sycl::access::decorated::no>()
                                   .get());
                    });
        });
    }
};
template <int K2, int cb, bool F32> struct RunWinDown {
    static void run(const KWin &a, int groups, dpct::queue_ptr s) {
        auto exp_props = sycl::ext::oneapi::experimental::properties{
            sycl::ext::oneapi::experimental::use_root_sync};
        dpct::has_capability_or_fail(s->get_device(), {sycl::aspect::fp16});

        s->submit([&](sycl::handler &cgh) {
            sycl::local_accessor<uint8_t, 1> dpct_local_acc_ct1(
                sycl::range(smem_n_bytes(K2)), cgh);

            cgh.parallel_for<dpct_kernel_name<
                class win_down_kernel_f66e00, dpct_kernel_scalar<K2>,
                dpct_kernel_scalar<cb>, dpct_kernel_scalar<F32>>>(
                sycl::nd_range<3>(sycl::range(1, (unsigned)groups,
                                              (unsigned)(a.n_embd / kCols)) *
                                      sycl::range(1, 1, kThreads),
                                  sycl::range(1, 1, kThreads)),
                exp_props,
                [=](sycl::nd_item<3> item_ct1)
                    [[sycl::reqd_sub_group_size(32)]] {
                        win_down_kernel<K2, cb, F32>(
                            a, dpct_local_acc_ct1
                                   .get_multi_ptr<sycl::access::decorated::no>()
                                   .get());
                    });
        });
    }
};
template <int K2, int cb, bool F32> struct AllowSmemN {
    static void run() {
        const int b = (int) smem_n_bytes(K2);
        /*
        DPCT1026: The call to cudaFuncSetAttribute was removed because SYCL
        currently does not support corresponding setting.
        */
        /*
        DPCT1026: The call to cudaFuncSetAttribute was removed because SYCL
        currently does not support corresponding setting.
        */
        /*
        DPCT1026: The call to cudaFuncSetAttribute was removed because SYCL
        currently does not support corresponding setting.
        */
    }
};
template <int K2, int cb, bool F32> struct RunGU {
    static void run(const KMoe &a, dpct::queue_ptr s) {
        auto exp_props = sycl::ext::oneapi::experimental::properties{
            sycl::ext::oneapi::experimental::use_root_sync};
        dpct::has_capability_or_fail(s->get_device(), {sycl::aspect::fp16});

        s->parallel_for<dpct_kernel_name<
            class moe_gate_up_kernel_5fbc72, dpct_kernel_scalar<K2>,
            dpct_kernel_scalar<cb>, dpct_kernel_scalar<F32>>>(
            sycl::nd_range<3>(
                sycl::range(1, (unsigned)a.k, (unsigned)(a.n_ff / kCols)) *
                    sycl::range(1, 1, kThreads),
                sycl::range(1, 1, kThreads)),
            exp_props,
            [=](sycl::nd_item<3> item_ct1) [[sycl::reqd_sub_group_size(32)]] {
                moe_gate_up_kernel<K2, cb, F32>(a);
            });
    }
};
template <int K2, int cb, bool F32> struct RunGU2 {
    static void run(const KMoe &a, dpct::queue_ptr s) {
        auto exp_props = sycl::ext::oneapi::experimental::properties{
            sycl::ext::oneapi::experimental::use_root_sync};
        dpct::has_capability_or_fail(s->get_device(), {sycl::aspect::fp16});

        s->parallel_for<dpct_kernel_name<
            class moe_gate_up2_kernel_186a0e, dpct_kernel_scalar<K2>,
            dpct_kernel_scalar<cb>, dpct_kernel_scalar<F32>>>(
            sycl::nd_range<3>(
                sycl::range(2u, (unsigned)a.k, (unsigned)(a.n_ff / kCols)) *
                    sycl::range(1, 1, kThreads),
                sycl::range(1, 1, kThreads)),
            exp_props,
            [=](sycl::nd_item<3> item_ct1) [[sycl::reqd_sub_group_size(32)]] {
                moe_gate_up2_kernel<K2, cb, F32>(a);
            });
    }
};
template <int K2, int cb, bool F32> struct RunDown {
    static void run(const KMoe &a, dpct::queue_ptr s) {
        auto exp_props = sycl::ext::oneapi::experimental::properties{
            sycl::ext::oneapi::experimental::use_root_sync};
        dpct::has_capability_or_fail(s->get_device(), {sycl::aspect::fp16});

        s->parallel_for<dpct_kernel_name<
            class moe_down_kernel_c9f437, dpct_kernel_scalar<K2>,
            dpct_kernel_scalar<cb>, dpct_kernel_scalar<F32>>>(
            sycl::nd_range<3>(
                sycl::range(1, (unsigned)a.k, (unsigned)(a.n_embd / kCols)) *
                    sycl::range(1, 1, kThreads),
                sycl::range(1, 1, kThreads)),
            exp_props,
            [=](sycl::nd_item<3> item_ct1) [[sycl::reqd_sub_group_size(32)]] {
                moe_down_kernel<K2, cb, F32>(a);
            });
    }
};

// every state's pair (s, s ^ 0xffff) through decode2 (FP16) or decode2f (legacy_decode_table)
template <int cb, bool F32>
__dpct_inline__ void decode_table_kernel(sycl::float2 *out) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
EXL3_F32_KERNEL(F32);
    const uint32_t s = item_ct1.get_group(2) * item_ct1.get_local_range(2) +
                       item_ct1.get_local_id(2);
    if (s < 65536u) out[s] = F32 ? decode2f<cb>(s, s ^ 0xffffu) : decode2<cb>(s, s ^ 0xffffu);
}

// ---------------------------------------------------------------- per-stream scratch
constexpr size_t kPartFloats = (size_t) 2 << 20;   // split partials: 8 MB
constexpr size_t kCounters = 16384;
constexpr size_t kHFloats = (size_t) 8 * 8192;     // the experts' h
struct Scratch {
    float* part = nullptr;
    unsigned* cnt = nullptr;
    float* h = nullptr;
};
std::mutex g_mu;
std::map<std::pair<int, dpct::queue_ptr>, Scratch> g_scratch;

Scratch *scratch(dpct::queue_ptr s) try {
    int dev = 0;
    dev = dpct::get_current_device_id();
    std::lock_guard<std::mutex> lk(g_mu);
    auto it = g_scratch.find({dev, s});
    if (it != g_scratch.end()) return &it->second;
    sycl::ext::oneapi::experimental::queue_state cs =
        sycl::ext::oneapi::experimental::queue_state::executing;
    if (DPCT_CHECK_ERROR((cs = s->ext_oneapi_get_state())) == 0 &&
        cs != sycl::ext::oneapi::experimental::queue_state::executing) {
        std::fprintf(stderr, "exl3: scratch for a stream first seen inside a graph capture (call exl3::prepare)\n");
        return nullptr;
    }
    Scratch sc;
    if (DPCT_CHECK_ERROR(sc.part = sycl::malloc_device<float>(
                             kPartFloats, dpct::get_in_order_queue())) != 0 ||
        DPCT_CHECK_ERROR(sc.cnt = sycl::malloc_device<unsigned int>(
                             kCounters, dpct::get_in_order_queue())) != 0 ||
        DPCT_CHECK_ERROR(sc.h = sycl::malloc_device<float>(
                             kHFloats, dpct::get_in_order_queue())) != 0 ||
        DPCT_CHECK_ERROR(s->memset(sc.cnt, 0, kCounters * sizeof(unsigned))) !=
            0) {
        std::fprintf(stderr, "exl3: scratch did not allocate\n");
        return nullptr;
    }
    s->wait();
    return &(g_scratch[{dev, s}] = sc);
}
catch (sycl::exception const &exc) {
  std::cerr << exc.what() << "Exception caught at file:" << __FILE__
            << ", line:" << __LINE__ << std::endl;
  std::exit(1);
}

int sm_count() {
    int dev = 0, sms = 0;
    dev = dpct::get_current_device_id();
    sms = dpct::get_device(dev).get_max_compute_units();
    return std::max(1, sms);
}

// the several-activation kernels may use smem_n_bytes of shared memory: asked once per device (prepare, before a graph
// capture; else at the first such launch).  A device that cannot give a block that much (48 KB GPUs) runs one
// activation at a time instead
constexpr int kMaxDev = 64;
std::atomic<int> g_smem_n[kMaxDev];   // 0 not asked, 1 allowed, 2 refused
bool allow_smem_n() {
    int dev = 0;
    dev = dpct::get_current_device_id();
    if (dev < 0 || dev >= kMaxDev) return false;
    const int st = g_smem_n[dev].load(std::memory_order_acquire);
    if (st != 0) return st == 1;
    std::lock_guard<std::mutex> lk(g_mu);
    if (g_smem_n[dev].load(std::memory_order_relaxed) != 0) return g_smem_n[dev].load() == 1;
    int optin = 0, major = 0;
    /*
    DPCT1019: local_mem_size in SYCL is not a complete equivalent of
    cudaDevAttrMaxSharedMemoryPerBlockOptin in CUDA. You may need to adjust the
    code.
    */
    optin = dpct::get_device(dev).get_local_mem_size();
    major = dpct::get_device(dev).get_major_version();
    bool ok = (size_t) optin >= smem_n_bytes(16);   // the widest bitrate, K 8
    if (ok) {
        for (int k2 = 2; k2 <= 16; ++k2)
            for (int cb = 0; cb <= 2; ++cb)
                if (k2_supported(k2, cb))
                    for (const bool f32 : {false, true})
                        if (!f32 || major < 7) dispatch<AllowSmemN>(k2, cb, f32);   // (F32: sm_6x's only)
        /*
        DPCT1010: SYCL uses exceptions to report errors and does not use the
        error codes. The cudaGetLastError function call was replaced with 0. You
        need to rewrite this code.
        */
        ok = 0 == 0;
    }
    if (!ok)
        std::fprintf(stderr, "exl3: CUDA%d gives a block %d bytes of shared memory, the several-activation kernels "
                             "need %zu - a verify window's tokens run one at a time there\n", dev, optin,
                     smem_n_bytes(16));
    g_smem_n[dev].store(ok ? 1 : 2, std::memory_order_release);
    return ok;
}

// mv's input split for m: S blocks of kr inputs per output block, at most kMaxKR inputs a block and about two blocks
// per SM (the same for every activation count: mv_kernel and mv_n_kernel sum each activation alike)
void mv_split(const Mat& m, int sms, int& S, int& kr) {
    const int groups = m.n / kCols;
    S = (m.k + kMaxKR - 1) / kMaxKR;
    while (groups * S < 2 * sms && m.k / (S * 2) >= 256) S *= 2;
    kr = ((m.k + S - 1) / S + 127) / 128 * 128;
    S = (m.k + kr - 1) / kr;
}

}  // namespace

int launch_errors() { return g_launch_errors.load(std::memory_order_relaxed); }

bool prepare(dpct::queue_ptr s) {
    if (scratch(s) == nullptr) return false;
    (void) allow_smem_n();
    return true;
}

bool several_ok() { return allow_smem_n(); }

void decode_table(int cb, bool f32, float *d_out, dpct::queue_ptr s) {
    if (d_out == nullptr) {
        std::fprintf(stderr, "exl3 legacy_decode_table: no output\n");
        g_launch_errors.fetch_add(1, std::memory_order_relaxed);
        return;
    }
    sycl::float2 *out = reinterpret_cast<sycl::float2 *>(d_out);
    const unsigned blocks = 65536u / kThreads;
    if (cb == 2) {
        if (f32) {
            auto exp_props = sycl::ext::oneapi::experimental::properties{
                sycl::ext::oneapi::experimental::use_root_sync};
            dpct::has_capability_or_fail(s->get_device(), {sycl::aspect::fp16});

            s->parallel_for<dpct_kernel_name<class decode_table_kernel_bd0b68,
                                             dpct_kernel_scalar<2>,
                                             dpct_kernel_scalar<true>>>(
                sycl::nd_range<3>(sycl::range(1, 1, blocks) *
                                      sycl::range(1, 1, kThreads),
                                  sycl::range(1, 1, kThreads)),
                exp_props, [=](sycl::nd_item<3> item_ct1) {
                    decode_table_kernel<2, true>(out);
                });
        } else {
            auto exp_props = sycl::ext::oneapi::experimental::properties{
                sycl::ext::oneapi::experimental::use_root_sync};
            dpct::has_capability_or_fail(s->get_device(), {sycl::aspect::fp16});

            s->parallel_for<dpct_kernel_name<class decode_table_kernel_4627c8,
                                             dpct_kernel_scalar<2>,
                                             dpct_kernel_scalar<false>>>(
                sycl::nd_range<3>(sycl::range(1, 1, blocks) *
                                      sycl::range(1, 1, kThreads),
                                  sycl::range(1, 1, kThreads)),
                exp_props, [=](sycl::nd_item<3> item_ct1) {
                    decode_table_kernel<2, false>(out);
                });
        }
    } else if (cb == 1) {
        if (f32) {
            auto exp_props = sycl::ext::oneapi::experimental::properties{
                sycl::ext::oneapi::experimental::use_root_sync};
            dpct::has_capability_or_fail(s->get_device(), {sycl::aspect::fp16});

            s->parallel_for<dpct_kernel_name<class decode_table_kernel_7bdef0,
                                             dpct_kernel_scalar<1>,
                                             dpct_kernel_scalar<true>>>(
                sycl::nd_range<3>(sycl::range(1, 1, blocks) *
                                      sycl::range(1, 1, kThreads),
                                  sycl::range(1, 1, kThreads)),
                exp_props, [=](sycl::nd_item<3> item_ct1) {
                    decode_table_kernel<1, true>(out);
                });
        } else {
            auto exp_props = sycl::ext::oneapi::experimental::properties{
                sycl::ext::oneapi::experimental::use_root_sync};
            dpct::has_capability_or_fail(s->get_device(), {sycl::aspect::fp16});

            s->parallel_for<dpct_kernel_name<class decode_table_kernel_dc7b71,
                                             dpct_kernel_scalar<1>,
                                             dpct_kernel_scalar<false>>>(
                sycl::nd_range<3>(sycl::range(1, 1, blocks) *
                                      sycl::range(1, 1, kThreads),
                                  sycl::range(1, 1, kThreads)),
                exp_props, [=](sycl::nd_item<3> item_ct1) {
                    decode_table_kernel<1, false>(out);
                });
        }
    } else if (cb == 0) {
        if (f32) {
            auto exp_props = sycl::ext::oneapi::experimental::properties{
                sycl::ext::oneapi::experimental::use_root_sync};
            dpct::has_capability_or_fail(s->get_device(), {sycl::aspect::fp16});

            s->parallel_for<dpct_kernel_name<class decode_table_kernel_f84191,
                                             dpct_kernel_scalar<0>,
                                             dpct_kernel_scalar<true>>>(
                sycl::nd_range<3>(sycl::range(1, 1, blocks) *
                                      sycl::range(1, 1, kThreads),
                                  sycl::range(1, 1, kThreads)),
                exp_props, [=](sycl::nd_item<3> item_ct1) {
                    decode_table_kernel<0, true>(out);
                });
        } else {
            auto exp_props = sycl::ext::oneapi::experimental::properties{
                sycl::ext::oneapi::experimental::use_root_sync};
            dpct::has_capability_or_fail(s->get_device(), {sycl::aspect::fp16});

            s->parallel_for<dpct_kernel_name<class decode_table_kernel_58c0ca,
                                             dpct_kernel_scalar<0>,
                                             dpct_kernel_scalar<false>>>(
                sycl::nd_range<3>(sycl::range(1, 1, blocks) *
                                      sycl::range(1, 1, kThreads),
                                  sycl::range(1, 1, kThreads)),
                exp_props, [=](sycl::nd_item<3> item_ct1) {
                    decode_table_kernel<0, false>(out);
                });
        }
    } else {
        std::fprintf(stderr, "exl3 legacy_decode_table: no codebook %d\n", cb);
        g_launch_errors.fetch_add(1, std::memory_order_relaxed);
        return;
    }
    launch_check("legacy_decode_table");
}

bool mv(const MvJob *jobs, int n, dpct::queue_ptr s) {
    if (n <= 0 || n > kMaxMvJobs) return false;
    Scratch* sc = scratch(s);
    if (sc == nullptr) return false;
    const int sms = sm_count();
    const bool f32 = legacy_f32();
    // the launch units: a job of one activation is mv_kernel's, a job of several mv_n_kernel's in runs of up to kNC
    // (one mv_kernel unit an activation where the device lacks the shared memory)
    struct Unit {
        int j, c0, nc;
    };
    Unit units[kMaxMvJobs * kMaxMvCols];
    int nu = 0;
    bool several = false;
    for (int j = 0; j < n; ++j) several = several || jobs[j].ncol > 1;
    const int run = several && allow_smem_n() ? kNC : 1;
    for (int j = 0; j < n; ++j) {
        const Mat& m = *jobs[j].m;
        if (!supported(m) || jobs[j].y == nullptr || (jobs[j].xf == nullptr && jobs[j].xq == nullptr) ||
            jobs[j].ncol < 1 || jobs[j].ncol > kMaxMvCols) {
            std::fprintf(stderr, "exl3 mv: job %d unsupported (k %d n %d K %g cb %d, %d activations)\n", j, m.k, m.n,
                         m.k2 / 2.0, m.cb, jobs[j].ncol);
            return false;
        }
        for (int c0 = 0; c0 < jobs[j].ncol; c0 += run) units[nu++] = {j, c0, std::min(run, jobs[j].ncol - c0)};
    }
    bool done[sizeof(units) / sizeof(units[0])] = {};
    for (int i = 0; i < nu; ++i) {
        if (done[i]) continue;
        const Mat& m0 = *jobs[units[i].j].m;
        const bool multi = units[i].nc > 1;
        // a launch: the units of one (K, codebook, kernel), as many as KBatch and the split scratch take (the next
        // launch on the stream may use the scratch again: this one's last blocks are done with it by then)
        KBatch b{};
        int blocks = 0, nb = 0;
        size_t part_at = 0, cnt_at = 0;
        for (int u = i; u < nu && nb < kMaxMvJobs; ++u) {
            const MvJob& job = jobs[units[u].j];
            const Mat& m = *job.m;
            if (done[u] || m.k2 != m0.k2 || m.cb != m0.cb || (units[u].nc > 1) != multi) continue;
            const int c0 = units[u].c0, nc = units[u].nc, groups = m.n / kCols;
            int S = 1, kr = 0;
            mv_split(m, sms, S, kr);
            const size_t need = S > 1 ? (size_t) S * m.n * nc : 0;
            if (S > 1 && (part_at + need > kPartFloats || cnt_at + (size_t) groups > kCounters)) {
                if (nb > 0) continue;   // the next launch
                std::fprintf(stderr, "exl3 mv: scratch too small for k %d n %d (%d activations)\n", m.k, m.n, nc);
                return false;
            }
            done[u] = true;
            KJob& J = b.j[nb];
            J.tr = m.trellis;
            J.suh = m.suh;
            J.svh = m.svh;
            J.xf = job.xf != nullptr ? job.xf + c0 * job.xf_cs : nullptr;
            J.xq = job.xq != nullptr ? (const Q81*) ((const uint8_t*) job.xq + c0 * job.xq_cs) : nullptr;
            J.y = job.y + c0 * job.y_cs;
            J.bias = job.bias;
            J.alpha = job.alpha;
            J.k = m.k;
            J.n = m.n;
            J.ld = m.ld > 0 ? m.ld : m.n / 16;
            J.S = S;
            J.kr = kr;
            J.part = sc->part + part_at;
            J.cnt = sc->cnt + cnt_at;
            J.nc = nc;
            J.xf_cs = job.xf_cs;
            J.xq_cs = job.xq_cs;
            J.y_cs = job.y_cs;
            part_at += need;
            if (S > 1) cnt_at += (size_t) groups;
            blocks += groups * S;
            b.blk_end[nb++] = blocks;
        }
        b.n = nb;
        if (!(multi ? dispatch<RunMvN>(m0.k2, m0.cb, f32, b, blocks, s)
                    : dispatch<RunMv>(m0.k2, m0.cb, f32, b, blocks, s)))
            return false;
    }
    launch_check("mv");
    return true;
}

static bool moe_args(const MoeArgs &a, KMoe &m, dpct::queue_ptr s) {
    Scratch* sc = scratch(s);
    if (sc == nullptr) return false;
    if (a.k < 1 || a.k > 8 || a.n_embd % kCols != 0 || a.n_ff % kCols != 0 || a.n_embd > kMaxKR ||
        a.n_ff > kMaxKR || (size_t) a.k * a.n_ff > kHFloats || (size_t) a.k * a.n_embd > kPartFloats ||
        (size_t) (a.n_embd / kCols) > kCounters) {
        std::fprintf(stderr, "exl3 moe: geometry not covered (k %d n_embd %d n_ff %d)\n", a.k, a.n_embd, a.n_ff);
        return false;
    }
    m = KMoe{};
    m.plan_ptr = a.plan_ptr;
    m.plan_w = a.plan_w;
    m.cpu_part = a.cpu_part;
    m.cpu_flag = a.cpu_flag;
    m.h = sc->h;
    m.part = sc->part;
    m.cnt = sc->cnt;
    for (int r = 0; r < 3; ++r) {
        m.suh[r] = a.lay.suh[r];
        m.svh[r] = a.lay.svh[r];
        m.tr[r] = a.lay.trellis[r];
    }
    m.k = a.k;
    m.n_embd = a.n_embd;
    m.n_ff = a.n_ff;
    m.limit = a.limit;
    return true;
}

void moe_gate_up(const MoeArgs &a, const float *x, float *h,
                 dpct::queue_ptr s) {
    KMoe m;
    if (!moe_args(a, m, s)) return;
    if (a.lay.k2[0] != a.lay.k2[1]) {
        std::fprintf(stderr, "exl3 moe_gate_up: gate K %g != up K %g\n", a.lay.k2[0] / 2.0, a.lay.k2[1] / 2.0);
        return;
    }
    m.x = x;
    if (h != nullptr) m.h = h;
    static const bool split = [] {
        const char* e = std::getenv("MAYA_EXL3_GU_SPLIT");
        return e == nullptr || std::atoi(e) != 0;
    }();
    // (the split's scratch: [k][2][n_ff] partials, k * n_ff / 128 counters)
    if (split && (size_t) a.k * 2 * a.n_ff <= kPartFloats && (size_t) a.k * (a.n_ff / kCols) <= kCounters) {
        if (!dispatch<RunGU2>(a.lay.k2[0], a.lay.cb, legacy_f32(), m, s))
            std::fprintf(stderr, "exl3 moe_gate_up: K %g cb %d\n", a.lay.k2[0] / 2.0, a.lay.cb);
        launch_check("moe_gate_up (split)");
        return;
    }
    if (!dispatch<RunGU>(a.lay.k2[0], a.lay.cb, legacy_f32(), m, s))
        std::fprintf(stderr, "exl3 moe_gate_up: K %g cb %d\n", a.lay.k2[0] / 2.0, a.lay.cb);
    launch_check("moe_gate_up");
}

void moe_down(const MoeArgs &a, const float *h, const float *sh_out, float *out,
              dpct::queue_ptr s) {
    KMoe m;
    if (!moe_args(a, m, s)) return;
    if (h != nullptr) m.h = const_cast<float*>(h);
    m.sh_out = sh_out;
    m.out = out;
    if (!dispatch<RunDown>(a.lay.k2[2], a.lay.cb, legacy_f32(), m, s))
        std::fprintf(stderr, "exl3 moe_down: K %g cb %d\n", a.lay.k2[2] / 2.0, a.lay.cb);
    launch_check("moe_down");
}

bool win_experts(const WinArgs &a, dpct::queue_ptr s) {
    if (a.T < 1 || a.k < 1 || a.k > 8 || a.n_embd % kCols != 0 || a.n_ff % kCols != 0 || a.n_embd > kMaxKR ||
        a.n_ff > kMaxKR || a.lay.k2[0] != a.lay.k2[1] || a.h == nullptr || a.part == nullptr || a.out == nullptr) {
        std::fprintf(stderr, "exl3 win_experts: not covered (T %d k %d n_embd %d n_ff %d, gate K %g up K %g)\n", a.T,
                     a.k, a.n_embd, a.n_ff, a.lay.k2[0] / 2.0, a.lay.k2[1] / 2.0);
        return false;
    }
    if (!allow_smem_n()) return false;
    const bool f32 = legacy_f32();
    KWin w{};
    w.grp_ptr = a.grp_ptr;
    w.grp_start = a.grp_start;
    w.grp_ent = a.grp_ent;
    w.n_groups = a.n_groups;
    w.plan_ptr = a.plan_ptr;
    w.plan_w = a.plan_w;
    w.cpu_part = a.cpu_part;
    w.cpu_flag = a.cpu_flag;
    w.x = a.x;
    w.x_stride = a.x_stride;
    w.h = a.h;
    w.part = a.part;
    w.sh_out = a.sh_out;
    w.out = a.out;
    w.out_stride = a.out_stride;
    for (int r = 0; r < 3; ++r) {
        w.suh[r] = a.lay.suh[r];
        w.svh[r] = a.lay.svh[r];
        w.tr[r] = a.lay.trellis[r];
    }
    w.k = a.k;
    w.n_embd = a.n_embd;
    w.n_ff = a.n_ff;
    w.limit = a.limit;
    const int groups = a.T * a.k;   // at most (the blocks past the real count return at once)
    if (!dispatch<RunWin>(a.lay.k2[0], a.lay.cb, f32, w, groups, s) ||
        !dispatch<RunWinDown>(a.lay.k2[2], a.lay.cb, f32, w, groups, s))
        return false;
    {
        auto exp_props = sycl::ext::oneapi::experimental::properties{
            sycl::ext::oneapi::experimental::use_root_sync};

        s->parallel_for<dpct_kernel_name<class win_combine_kernel_948f1c>>(
            sycl::nd_range<3>(
                sycl::range(1, (unsigned)a.T, (unsigned)(a.n_embd / kCols)) *
                    sycl::range(1, 1, kCols),
                sycl::range(1, 1, kCols)),
            exp_props, [=](sycl::nd_item<3> item_ct1) {
                win_combine_kernel(w);
            });
    }
    launch_check("win_experts");
    return true;
}

}  // namespace maya::kernels::exl3::legacy
#endif
