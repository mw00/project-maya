// src/kernels/cuda/exl3.cu - the EXL3 device kernels (the format: include/maya/kernels/exl3.hpp).
//
// The codebooks and the trellis window arithmetic follow exllamav3 (MIT, turboderp - exllamav3_ext/quant/
// codebook.cuh, exl3_dq.cuh, hadamard_inner.cuh), and so does decoding a tile straight into tensor-core fragments
// (its small-m GEMV and GEMM); the kernels around them are shaped for this engine's decode:
//
//   * a block owns 128 outputs (8 tiles - exactly one output rotation block) over a slice of at most 4096 inputs;
//     warp w takes tile column w through every 16-row slice, decoding 8 weights per lane (one fragment: 2 columns x
//     4 rows) - on sm_80 and later straight into one mma.m16n8k16 a tile with up to 8 activations as its columns,
//     F32 accumulation; before sm_80 (and on HIP) F32 FMAs on the CUDA cores;
//   * the input rotation runs per block, 128 inputs at a time (F32 or q8_1 in, FP16 in shared memory), so the
//     engine's activation buffers are used as they are; the next 128 inputs' tile words load while these decode;
//   * a matrix with more than 4096 inputs, or too few output blocks to fill the device, splits its inputs over
//     blocks: the partial sums go to a per-stream scratch and the LAST block of an output block adds them up in
//     split order (deterministic) and runs the output rotation.
//
// NVIDIA GPUs before sm_80 (V100, T4, RTX 20) decode with v1.1.8's kernels instead (exl3_legacy.cu, use_legacy
// below): this file's CUDA-core fallback was slower there (a V100 with EXL3-3.05bpw: decode 4.9 -> 4.4 tok/s).  The
// prompt path below is this file's on every GPU.
#include "maya/kernels/exl3.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#if !defined(MAYA_USE_HIP)
#include <mma.h>
#endif
#if defined(MAYA_USE_HIP)
#include "exl3_hip_scalar.hpp"
#endif
#include "maya/kernels/dp4a.hpp"   // sm_60: __dp4a -> the vmad fallback

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <mutex>
#include <string>
#include <tuple>
#include <type_traits>
#include <utility>

#if !defined(MAYA_USE_HIP)
namespace maya::kernels::exl3::legacy {   // exl3_legacy.cu: v1.1.8's decode kernels
int launch_errors();
bool prepare(cudaStream_t s);
bool several_ok();
bool mv(const MvJob* jobs, int n, cudaStream_t s);
void moe_gate_up(const MoeArgs& a, const float* x, float* h, cudaStream_t s);
void moe_down(const MoeArgs& a, const float* h, const float* sh_out, float* out, cudaStream_t s);
bool win_experts(const WinArgs& a, cudaStream_t s);
void decode_table(int cb, bool f32, float* d_out, cudaStream_t s);
}  // namespace maya::kernels::exl3::legacy
#define EXL3_LEGACY(call) \
    if (use_legacy()) return legacy::call
// ... the experts' kernels only where v1.1.8's cover the model: their rotated input slice is at most 4096 wide (GLM's);
// a wider one (DeepSeek-V4.1's 5120) takes this file's kernels on every GPU - the token path and a window's alike, so
// their results stay the same bits
#define EXL3_LEGACY_MOE(a, call) \
    if ((a).n_embd <= 4096 && (a).n_ff <= 4096 && use_legacy()) return legacy::call
#define EXL3_LEGACY_MOE_WAIT(a, ev, s, call) \
    if ((a).n_embd <= 4096 && (a).n_ff <= 4096 && use_legacy()) { \
        if ((ev) != nullptr) cudaStreamWaitEvent((s), (ev), 0); \
        return legacy::call; \
    }
#else
#define EXL3_LEGACY(call) (void) 0
#define EXL3_LEGACY_MOE(a, call) (void) 0
#define EXL3_LEGACY_MOE_WAIT(a, ev, s, call) (void) 0
#endif

namespace maya::kernels::exl3 {
namespace {

constexpr int kThreads = 256, kWarps = 8;
constexpr int kCols = 128;                // outputs per block: 8 tiles, one rotation block
constexpr int kMaxKR = 4096;              // inputs per block at most (mv's split)
// a routed expert's widths at most (moe_* / win_*: a block streams its inputs through block_gemv's two 128-value chunk
// buffers, so the shared memory does not grow with them; DeepSeek-V4.1's n_embd is 5120)
constexpr int kMaxMoeK = 8192;
constexpr float kHad = 0.088388347648f;   // 1 / sqrt(128)

struct Q81 {   // the engine's q8_1 block (ggml block_q8_1): d, sum, 32 int8
    __half2 ds;
    int8_t qs[32];
};

std::atomic<int> g_launch_errors{0};
thread_local const int* g_skip = nullptr;   // set_skip: the calling thread's flag (nullptr: none)
void launch_check(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "exl3 %s: %s\n", what, cudaGetErrorString(e));
        g_launch_errors.fetch_add(1, std::memory_order_relaxed);
    }
}

// ---------------------------------------------------------------- the codebooks
__device__ __forceinline__ uint32_t bytesum_plus(uint32_t x, uint32_t acc) {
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
__device__ __forceinline__ __half2 u2h(uint32_t u) { return *reinterpret_cast<__half2*>(&u); }

// (hi : lo) >> s, the low 32 bits
__device__ __forceinline__ uint32_t fsh(uint32_t lo, uint32_t hi, int s) {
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
// K = 3 (W = 24 words: w0_reg in lanes 0..23): exact frag8_int<3> windows via warp shuffle, no stage smem
__device__ __forceinline__ void states3_shfl(uint32_t w0_reg, int lane, uint32_t (&s)[8]) {
    const int q = lane >> 2, rem = lane & 3;
    const int idx2 = 3 * q + (rem == 3 ? 2 : rem);
    const int idx0 = idx2 == 0 ? 23 : idx2 - 1;
    const int s2 = ((lane + 1) & 3) << 3;
    const uint32_t a = __shfl_sync(0xffffffffu, w0_reg, idx0);
    const uint32_t b = __shfl_sync(0xffffffffu, w0_reg, idx2);
    const uint32_t hi = fsh32(b, a, s2), lo = fsh32(hi, a >> s2, 12);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        s[7 - j] = hi >> (3 * j);
        s[3 - j] = lo >> (3 * j);
    }
}

struct Shfl3Meta {
    int src0;
    int src1;
    int s2;
};
__device__ __forceinline__ Shfl3Meta make_shfl3_meta(int lane) {
    constexpr int NW = 24;
    const int p = lane * 8;
    const int b1 = (p + 257) * 3, b0 = b1 - 16, b2 = b1 + 21;
    const int i0 = b0 >> 5, i2 = (b2 - 1) >> 5;
    return {i0 % NW, i2 % NW, ((i2 + 1) << 5) - b2};
}
__device__ __forceinline__ void states3_shfl_pre(uint32_t w0, const Shfl3Meta& m, uint32_t (&s)[8]) {
    const uint32_t a = __shfl_sync(0xffffffffu, w0, m.src0);
    const uint32_t b = __shfl_sync(0xffffffffu, w0, m.src1);
    const uint32_t hi = fsh32(b, a, m.s2), lo = fsh32(hi, a >> m.s2, 12);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        s[7 - j] = hi >> (3 * j);
        s[3 - j] = lo >> (3 * j);
    }
}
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
// Clean-room K = 5 (W = 40 words: w0_reg in lanes 0..31, w1_reg in lanes 0..7): exact frag8_int<5> via warp shuffle.
__device__ __forceinline__ void states5_shfl(uint32_t w0_reg, uint32_t w1_reg, int lane, uint32_t (&s)[8]) {
    const int p = lane * 8;
    const int b0 = (p + 257) * 5 - 16;
    const int b2_0 = b0 + 31;
    const int b0_1 = b0 + 20;
    const int b2_1 = b0 + 51;
    const int base = b0 >> 5;
    const int idx0 = base % 40;
    const int idx1 = (idx0 + 1 >= 40) ? (idx0 - 39) : (idx0 + 1);
    const int idx2 = (idx1 + 1 >= 40) ? (idx1 - 39) : (idx1 + 1);
    auto get_w = [&](int idx) -> uint32_t {
        const uint32_t v0 = __shfl_sync(0xffffffffu, w0_reg, idx & 31);
        const uint32_t v1 = __shfl_sync(0xffffffffu, w1_reg, idx & 7);
        return idx < 32 ? v0 : v1;
    };
    const uint32_t w0 = get_w(idx0);
    const uint32_t w1 = get_w(idx1);
    const uint32_t w2 = get_w(idx2);
    const int i2_0 = (b2_0 - 1) >> 5;
    const uint32_t b0w = (i2_0 != base) ? w1 : w0;
    const int s2_0 = ((i2_0 + 1) << 5) - b2_0;
    const uint32_t t0 = fsh32(b0w, w0, s2_0), h0 = w0 >> s2_0;
    s[3] = t0;
    s[2] = fsh32(t0, h0, 5);
    s[1] = fsh32(t0, h0, 10);
    s[0] = fsh32(t0, h0, 15);
    const int i0_1 = b0_1 >> 5;
    const int i2_1 = (b2_1 - 1) >> 5;
    const uint32_t a1 = (i0_1 != base) ? w1 : w0;
    const uint32_t b1w = (i2_1 - base == 2) ? w2 : w1;
    const int s2_1 = ((i2_1 + 1) << 5) - b2_1;
    const uint32_t t1 = fsh32(b1w, a1, s2_1), h1 = a1 >> s2_1;
    s[7] = t1;
    s[6] = fsh32(t1, h1, 5);
    s[5] = fsh32(t1, h1, 10);
    s[4] = fsh32(t1, h1, 15);
}
// Clean-room warp-shuffle state extractor for half-integer K2 in {3, 5, 7} (1.5, 2.5, 3.5 bpw EXL3).
// All NW = 4 * K2 <= 28 words reside in register w0_reg across lanes 0..NW-1 (R == 1); each lane's two
// 4-step windows span at most 3 consecutive ring words (lo0, lo0+1, lo0+2 mod NW), eliminating SMEM staging.
template <int K2>
__device__ __forceinline__ void states_half_shfl(uint32_t w0_reg, int lane, uint32_t (&s)[8]) {
    constexpr int KA = K2 / 2, NW = 4 * K2, span = 18 + 3 * KA;
    const int e7 = (lane * 4 + 4) * K2 + 128 * K2;
    const int e0 = e7 - 2 * K2;
    const int lo0 = (e0 - span) >> 5, hi0 = (e0 - 1) >> 5;
    const int lo1 = (e7 - span) >> 5, hi1 = (e7 - 1) >> 5;
    const int i0 = lo0 % NW;
    const int i1 = (i0 + 1 >= NW) ? (i0 + 1 - NW) : (i0 + 1);
    const int i2 = (i1 + 1 >= NW) ? (i1 + 1 - NW) : (i1 + 1);
    const uint32_t w0 = __shfl_sync(0xffffffffu, w0_reg, i0);
    const uint32_t w1 = __shfl_sync(0xffffffffu, w0_reg, i1);
    const uint32_t w2 = (K2 > 3) ? __shfl_sync(0xffffffffu, w0_reg, i2) : w1;
    const uint32_t whi0 = (hi0 != lo0) ? w1 : w0;
    const uint32_t wlo1 = (lo1 != lo0) ? w1 : w0;
    const uint32_t whi1 = (hi1 - lo0 == 2) ? w2 : ((hi1 != lo0) ? w1 : w0);
    const uint32_t x0 = fsh32(whi0, w0, ((hi0 + 1) << 5) - e0);
    const uint32_t x1 = fsh32(whi1, wlo1, ((hi1 + 1) << 5) - e7);
    s[3] = x0;
    s[2] = x0 >> (KA + 1);
    s[1] = x0 >> (2 * KA + 1);
    s[0] = x0 >> (3 * KA + 2);
    s[7] = x1;
    s[6] = x1 >> (KA + 1);
    s[5] = x1 >> (2 * KA + 1);
    s[4] = x1 >> (3 * KA + 2);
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
            const float4 f4 = __ldg(reinterpret_cast<const float4*>(x.f + base));
            v[0] = f4.x;
            v[1] = f4.y;
            v[2] = f4.z;
            v[3] = f4.w;
        } else {
#pragma unroll
            for (int i = 0; i < 4; ++i) v[i] = __ldg(x.f + base + i);
        }
    } else {
        const Q81* b = x.q + base / 32;
        const float d = __low2float(b->ds);
#pragma unroll
        for (int i = 0; i < 4; ++i) v[i] = d * (float) b->qs[base % 32 + i];
    }
    if (((uintptr_t) suh & 7u) == 0u) {
        const uint2 u = __ldg(reinterpret_cast<const uint2*>(suh + base));
        const __half2* h2 = reinterpret_cast<const __half2*>(&u);
        const float2 f0 = __half22float2(h2[0]);
        const float2 f1 = __half22float2(h2[1]);
        s[0] = f0.x;
        s[1] = f0.y;
        s[2] = f1.x;
        s[3] = f1.y;
    } else {
#pragma unroll
        for (int i = 0; i < 4; ++i) s[i] = h2f(__ldg(suh + base + i));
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
struct XinHalf { const uint16_t* h = nullptr; };   // (FP16 rows: the portable prompt kernels' input)
struct XinPreRot { const uint16_t* h = nullptr; };   // (pre-rotated FP16 rows: skip suh mul and had128 in block_gemm_w)
__device__ __forceinline__ uint2 prerot_load_u2(const XinPreRot& x, int k0, int lane) {
    // Caller (can_prerot_down) guarantees h is 8-byte aligned and (ldh & 3) == 0.
    return *reinterpret_cast<const uint2*>(x.h + k0 + lane * 4);
}
// (decode DS4_EXL3_WIN_PREROT): each 128-float slot stores its pre-rotated FP16 chunk in the first 256 bytes.
struct XinPreRotSlot { const float* h = nullptr; };
__device__ __forceinline__ uint2 prerot_slot_load_u2(const XinPreRotSlot& x, int k0, int lane) {
    return *reinterpret_cast<const uint2*>(reinterpret_cast<const uint16_t*>(x.h + k0) + lane * 4);
}
__device__ __forceinline__ void chunk_load(const XinHalf& x, const uint16_t* suh, int k0, int lane,
                                         float (&v)[4], float (&s)[4]) {
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int c = k0 + lane * 4 + i;
        v[i] = h2f(x.h[c]);
        s[i] = h2f(suh[c]);
    }
}
#if !defined(MAYA_USE_HIP) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
__device__ __forceinline__ void chunk_prefetch(const XinHalf& x, const uint16_t* suh, int k0, int lane) {
    const int base = k0 + lane * 4;
    prefetch_l1(x.h + base);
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
__device__ __forceinline__ float dot4_acc(float a, const float* v, float x0, float x1, float x2, float x3) {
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
__device__ __forceinline__ float dot4_acc_exact(float a, const float* v, float x0, float x1, float x2, float x3) {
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
template <int K2>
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
            w[s][r] = __ldg(tile0 + (size_t) s * sstride + ((W % 32 == 0 || i < W) ? i : W - 1));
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
    if constexpr (Perm && K2 == 6) {
        // K = 3 without the stage: 24 words per tile held by lanes 0..23; each lane fetches the two words spanning
        // its 8 3-bit states via ds_bpermute (no LDS round-trip, identical bits).
        constexpr int NW = 24;
        const int p = lane * 8;
        const int b1 = (p + 257) * 3, b0 = b1 - 16, b2 = b1 + 21;
        const int i0 = b0 >> 5, i2 = (b2 - 1) >> 5, s2 = ((i2 + 1) << 5) - b2;
        const int v = (int) w[0];
        const uint32_t a = (uint32_t) __builtin_amdgcn_ds_bpermute((i0 % NW) << 2, v);
        const uint32_t b = (uint32_t) __builtin_amdgcn_ds_bpermute((i2 % NW) << 2, v);
        const uint32_t hi = fsh32(b, a, s2), lo = fsh32(hi, a >> s2, 12);
        uint32_t s[8];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            s[7 - j] = hi >> (3 * j);
            s[3 - j] = lo >> (3 * j);
        }
        decode_states<cb, Pk>(s, f);
        return;
    }
#endif
    if constexpr (K2 == 8) {
        uint32_t s[8];
        states4(__shfl_sync(0xffffffffu, w[0], (lane + 31) & 31), w[0], s);
        decode_states<cb, Pk>(s, f);
#if !defined(MAYA_USE_HIP)
    } else if constexpr (K2 == 3 || K2 == 5 || K2 == 7) {
        uint32_t s[8];
        states_half_shfl<K2>(w[0], lane, s);
        decode_states<cb, Pk>(s, f);
    } else if constexpr (K2 == 6) {
        uint32_t s[8];
        states3_shfl(w[0], lane, s);
        decode_states<cb, Pk>(s, f);
    } else if constexpr (K2 == 10) {
        uint32_t s[8];
        states5_shfl(w[0], w[1], lane, s);
        decode_states<cb, Pk>(s, f);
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
constexpr int kMinBlocksMv = K2 == 8 ? 5 : K2 < 8 ? 4 : 2;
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
struct BlockSmem<3, Tokens> {
    union {
        __half xb[2 * Tokens * kCols];
        float out[Tokens * kCols];
    };
    static constexpr uint32_t* stage = nullptr;  // unused for K2 == 3 (__shfl_sync)
};
template <int Tokens>
struct BlockSmem<5, Tokens> {
    union {
        __half xb[2 * Tokens * kCols];
        float out[Tokens * kCols];
    };
    static constexpr uint32_t* stage = nullptr;  // unused for K2 == 5 (__shfl_sync)
};
template <int Tokens>
struct BlockSmem<6, Tokens> {
    union {
        __half xb[2 * Tokens * kCols];
        float out[Tokens * kCols];
    };
    static constexpr uint32_t* stage = nullptr;  // unused for K2 == 6 (__shfl_sync)
};
template <int Tokens>
struct BlockSmem<7, Tokens> {
    union {
        __half xb[2 * Tokens * kCols];
        float out[Tokens * kCols];
    };
    static constexpr uint32_t* stage = nullptr;  // unused for K2 == 7 (__shfl_sync)
};
template <int Tokens>
struct BlockSmem<10, Tokens> {
    union {
        __half xb[2 * Tokens * kCols];
        float out[Tokens * kCols];
    };
    static constexpr uint32_t* stage = nullptr;  // unused for K2 == 10 (__shfl_sync)
};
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

#if !defined(MAYA_USE_HIP)
// Programmatic Dependent Launch (PDL2) helpers for Hopper/Blackwell (sm_90+).
// Read-only EXL3 weights may be prefetched before exl3_pdl_wait(); producer-written activations and dynamic routing
// tables are read strictly after exl3_pdl_wait(). exl3_pdl_trigger() is issued just before epilogue writes so the
// dependent kernel can begin staging its own weights while outputs retire.
__device__ __forceinline__ void exl3_pdl_wait() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
}
__device__ __forceinline__ void exl3_pdl_trigger() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
}
#else
__device__ __forceinline__ void exl3_pdl_wait() {}
__device__ __forceinline__ void exl3_pdl_trigger() {}
#endif

// The next chunk's input is loaded before its tile words: a wave's loads complete in issue order for its waits
// (vmcnt), so the rotating warp's wait for its input - before the chunk store and the barrier every warp waits at -
// no longer waits for its 8 slices of tile words too; those are needed only by the products after the barrier.
// The same loads, the same bits
// (kTag 1: the mixed kernels' own copy - sharing one with them changes how AMD compiles the others' arithmetic)
template <int K2, int cb, class Input = Xin, int kTag = 0, int Tokens = kTok, bool kPdlWait = false>
__device__ void block_gemv(const uint32_t* __restrict__ tr, int ld, int tc0, int k0, int k1, const Input& x,
                           const uint16_t* __restrict__ suh, int nc, BlockSmem<K2, Tokens>& sm) {
    constexpr int W = Words<K2>::W, R = Words<K2>::R;
    const int lane = threadIdx.x & 31, warp = EXL3_WARP(), g = lane >> 2, t = lane & 3;
    const size_t sstride = (size_t) ld * W;
    const uint32_t* tile = tr + ((size_t) (k0 / 16) * ld + tc0 + warp) * W;
#if !defined(MAYA_USE_HIP)
    constexpr bool kNoStage = (K2 == 3 || K2 == 5 || K2 == 6 || K2 == 7 || K2 == 8 || K2 == 10 || K2 == 12);
#else
    constexpr bool kNoStage = (K2 == 8);
#endif
    uint32_t* st = kNoStage ? nullptr : (sm.stage + warp * W);
    const bool rot = warp < nc;
    const int nq = (k1 - k0) / kCols;
    uint32_t wc[8][R], wn[8][R];
#if !defined(MAYA_USE_HIP) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
    constexpr bool kDeferX = (K2 == 3 || K2 == 5 || K2 == 6 || K2 == 7 || K2 == 8 || K2 == 10 || K2 == 12);
#else
    constexpr bool kDeferX = false;
#endif
    constexpr bool kPreRotSlot = std::is_same_v<Input, XinPreRotSlot>;
    float xv[kPreRotSlot ? 1 : 4], xs4[kPreRotSlot ? 1 : 4];
    uint2 xpr = make_uint2(0u, 0u);
    if constexpr (kPdlWait) {
        // PDL2: kick off first 8 read-only EXL3 weight tiles before waiting for the preceding kernel's activation write.
        load_tiles<K2>(tile, sstride, lane, wc);
        exl3_pdl_wait();
        if constexpr (kPreRotSlot) {
            if (rot) xpr = prerot_slot_load_u2(x, k0, lane);
        } else if constexpr (!kDeferX) {
            if (rot) chunk_load(x, suh, k0, lane, xv, xs4);
        }
    } else {
        if constexpr (kPreRotSlot) {
            if (rot) xpr = prerot_slot_load_u2(x, k0, lane);
        } else if constexpr (!kDeferX) {
            if (rot) chunk_load(x, suh, k0, lane, xv, xs4);   // (the input's loads first: block_gemv's note on their order)
        }
        load_tiles<K2>(tile, sstride, lane, wc);
    }
#if defined(EXL3_TC)
    float c[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#else
    float acc[Tokens][2];
#pragma unroll
    for (int cc = 0; cc < Tokens; ++cc) acc[cc][0] = acc[cc][1] = 0.0f;
#endif
    for (int q = 0; q < nq; ++q) {
        __half* xq = sm.xb + (q & 1) * (Tokens * kCols);
        if constexpr (kPreRotSlot) {
            if (rot) *reinterpret_cast<uint2*>(xq + warp * kCols + lane * 4) = xpr;
        } else if constexpr (kDeferX) {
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
            if constexpr (kPreRotSlot) {
                if (rot) xpr = prerot_slot_load_u2(x, nxt, lane);
            } else if constexpr (!kDeferX) {
                if (rot) chunk_load(x, suh, nxt, lane, xv, xs4);
            }
#if !defined(MAYA_USE_HIP) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
            else if (rot) {
                chunk_prefetch(x, suh, nxt, lane);
            }
#endif
            load_tiles<K2>(tile + (size_t) (q + 1) * 8 * sstride, sstride, lane, wn);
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

// ---------------------------------------------------------------- mv
struct KJob {
    const uint32_t* tr;
    const uint16_t* suh;
    const uint16_t* svh;
    const float* xf;
    const Q81* xq;
    float* y;
    const float* bias;
    float* part;       // nc x S x n partial sums (S > 1)
    unsigned* cnt;     // n / 128 counters, zero between launches
    float alpha;
    int k, n, ld, S, kr;
    int nc;            // the activations (1..kTok), xf / xq / y advanced by these per activation
    size_t xf_cs, xq_cs, y_cs;   // (floats, bytes, floats)
};
struct KBatch {
    KJob j[kMaxMvJobs];
    int blk_end[kMaxMvJobs];
    int n;
    const int* skip;   // set_skip's flag: non-zero = a pipelined window's token past a wrong draft (nullptr: none)
};

// AMD CDNA3 / CDNA4 (gfx942, gfx950): a split's sums, a gate / up pair's swiglu and the experts' combine run as kernels
// of their own after the GEMVs (mv_reduce_kernel's note), and the experts' input split (EXL3_XSPLIT) is offered - the
// device code of those GPUs (EXL3_SEP_DEV) and the host's choice per GPU (sep_sums) go together.  Every other GPU keeps
// the last block's hand-off (on a Radeon 8060S, gfx1151, the same bits but not faster: the routed experts ~4% slower)
#if defined(MAYA_USE_HIP) && (defined(__gfx942__) || defined(__gfx950__))
#define EXL3_SEP_DEV 1
#endif

// a launch's blocks: its jobs' (output block, input split) pairs, each for all of the job's nc activations at once
// (block_gemv).  S > 1: the partial sums go to the scratch and the last block of an output block adds them up in split
// order (deterministic) and runs the epilogue
template <int K2, int cb, bool Single = false, bool SepRed = false>
__global__ void EXL3_BOUNDS(kMinBlocksMv<K2>) mv_kernel(const KBatch b) {
    __shared__ __align__(16) BlockSmem<K2, Single ? 1 : kTok> sm;
    __shared__ int last;
    int ji = 0;
    while ((int) blockIdx.x >= b.blk_end[ji]) ++ji;
    const KJob& J = b.j[ji];
    const int nc = Single ? 1 : J.nc;
    const int local = (int) blockIdx.x - (ji > 0 ? b.blk_end[ji - 1] : 0);
    const int g = local / J.S, sp = local % J.S;
    const int k0 = sp * J.kr, k1 = min(J.k, k0 + J.kr);
    const int warp = threadIdx.x >> 5;
    // a skipped token (set_skip): no work.  The flag changes only between launches (skip_gate, on the same stream), so
    // every block of the launch returns and no split counter moves
    if (b.skip != nullptr) {
        exl3_pdl_wait();
        if (*b.skip) return;
    }
    constexpr bool kMvPdl2 = (K2 != 6 && K2 != 8);
    if constexpr (!kMvPdl2) exl3_pdl_wait();
    Xin x;
    if (warp < nc) {
        if (J.xf != nullptr) x.f = J.xf + warp * J.xf_cs;
        else x.q = (const Q81*) ((const uint8_t*) J.xq + warp * J.xq_cs);
    }
    EXL3_DECODE_INLINE block_gemv<K2, cb, Xin, 0, Single ? 1 : kTok, kMvPdl2>(J.tr, J.ld, g * 8, k0, k1, x, J.suh, nc, sm);
    const float* bias = J.bias != nullptr ? J.bias + g * kCols : nullptr;
    if (J.S == 1) {
        exl3_pdl_trigger();
        if (warp < nc)
            epilogue(sm.out + warp * kCols, J.svh + g * kCols, J.alpha, bias, J.y + warp * J.y_cs + g * kCols);
        return;
    }
    {
        const int half = threadIdx.x >> 7, col = threadIdx.x & 127;
        for (int c = half; c < nc; c += 2)
            J.part[((size_t) c * J.S + sp) * J.n + g * kCols + col] = sm.out[c * kCols + col];
    }
#if defined(EXL3_SEP_DEV)
    return;   // (mv_reduce_kernel adds them up)
#endif
    if constexpr (SepRed) {
        exl3_pdl_trigger();
        return;
    }
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0) last = atomicAdd(&J.cnt[g], 1u) == (unsigned) (J.S - 1);
    __syncthreads();
    if (!last) return;
    __threadfence();
    {
        const int half = threadIdx.x >> 7, col = threadIdx.x & 127;
        for (int c = half; c < nc; c += 2) {
            const float* p = J.part + (size_t) c * J.S * J.n + g * kCols + col;
            float s = 0.0f;
            int i = 0;
            for (; i + 4 <= J.S; i += 4) {
                const float v0 = *(volatile const float*) (p + (size_t) (i + 0) * J.n);
                const float v1 = *(volatile const float*) (p + (size_t) (i + 1) * J.n);
                const float v2 = *(volatile const float*) (p + (size_t) (i + 2) * J.n);
                const float v3 = *(volatile const float*) (p + (size_t) (i + 3) * J.n);
                s = (((s + v0) + v1) + v2) + v3;
            }
            for (; i < J.S; ++i) s += *(volatile const float*) (p + (size_t) i * J.n);
            sm.out[c * kCols + col] = s;
        }
    }
    __syncthreads();
    exl3_pdl_trigger();
    if (warp < nc)
        epilogue(sm.out + warp * kCols, J.svh + g * kCols, J.alpha, bias, J.y + warp * J.y_cs + g * kCols);
    if (threadIdx.x == 0) J.cnt[g] = 0u;
}

// Split launch's sums, added up by a second kernel (AMD MI350X default; CUDA opt-in MAYA_EXL3_MV8_ZB=1).  mv_kernel's last-block hand-off costs a fence per block,
// and at agent scope that is a write-back and an invalidate of the XCD's whole L2 (buffer_wbl2 / buffer_inv: on a
// MI350X most of a 6-bit attention GEMV's time - DeepSeek-V4.1's wq_b, 512 blocks: 77.7 -> 30.1 us, wo_b 125.8 -> 40.9
// us; its decode with DSpark 52.0 -> 74.3 tok/s); the launch boundary orders them once instead.  The same sums in split order and the same epilogue: the same bits.  Block: one output
// block of a split job for one activation (blockIdx.y), a thread a column; the split's loads go out 8 at a time ahead
// of their adds (a block for all the activations, a thread's nc x S loads one after another: 19.3 us a call with
// DSpark, half the GEMV's own)
__global__ void __launch_bounds__(kCols) mv_reduce_kernel(const KBatch b) {
    __shared__ float out[kCols];
    exl3_pdl_wait();
    if (b.skip != nullptr && *b.skip) return;
    int ji = 0, g = (int) blockIdx.x;
    for (;; ++ji) {
        const int groups = b.j[ji].S > 1 ? b.j[ji].n / kCols : 0;
        if (g < groups) break;
        g -= groups;
    }
    const KJob& J = b.j[ji];
    const int c = (int) blockIdx.y;
    if (c >= J.nc) return;
    const float* p = J.part + (size_t) c * J.S * J.n + g * kCols + threadIdx.x;
    float s = 0.0f;
    int i = 0;
    for (; i + 8 <= J.S; i += 8) {
        float v[8];
#pragma unroll
        for (int u = 0; u < 8; ++u) v[u] = p[(size_t) (i + u) * J.n];
#pragma unroll
        for (int u = 0; u < 8; ++u) s += v[u];
    }
    for (; i < J.S; ++i) s += p[(size_t) i * J.n];
    out[threadIdx.x] = s;
    __syncthreads();
    const float* bias = J.bias != nullptr ? J.bias + g * kCols : nullptr;
    exl3_pdl_trigger();
    if (threadIdx.x < 32) epilogue(out, J.svh + g * kCols, J.alpha, bias, J.y + c * J.y_cs + g * kCols);
}

// ---------------------------------------------------------------- the routed experts
struct KMoe {
    const unsigned long long* plan_ptr;
    const float* plan_w;
    const float* cpu_part;
    const int* cpu_flag;
    const float* x;
    float* h;            // [k][n_ff]: the gate's values, then the swiglu
    float* u;            // [k][n_ff]: the up's values
    const float* sh_out;
    float* out;
    float* part;         // [k][n_embd]
    unsigned* cnt;       // n_embd / 128
    unsigned* cnt_gu;    // k x n_ff / 128: the gate / up pairs
    size_t suh[3], svh[3], tr[3];
    int k, n_embd, n_ff;
    float limit;
    const int* skip;     // set_skip's flag (nullptr: none)
    float* xp;           // gS / dS > 1: the input splits' partial sums
    int gS, gkr;         // gate / up: the input splits and their width (1, the whole input: none)
    int dS, dkr;         // down: the input splits and their width (AMD / CUDA K6_KCOOP)
    int pre_rot_down;    // 1: epilogue stores down.suh*had128 halves in first 256B of each 128-float slot of h
    size_t prerot_off;   // offset into a.part for pre-rotated gate/up input halves (K6_KCOOP)
};

// the pieces the token's experts (moe_*_kernel) and a window's grouped experts (win_*_kernel) share, so each window
// token gets the token path's bits: one warp's output block of 128 (H, then svh) ...
__device__ __forceinline__ void block_out(const float* red, const uint16_t* svh, float* dst) {
    const int lane = threadIdx.x & 31;
    const int c0 = lane * 4;
    float v[4], s[4];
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
    if (((uintptr_t) dst & 15u) == 0u) {
        float4 o;
        o.x = __fmul_rn(v[0], s[0]);
        o.y = __fmul_rn(v[1], s[1]);
        o.z = __fmul_rn(v[2], s[2]);
        o.w = __fmul_rn(v[3], s[3]);
        *reinterpret_cast<float4*>(dst + c0) = o;
    } else {
#pragma unroll
        for (int i = 0; i < 4; ++i) dst[c0 + i] = __fmul_rn(v[i], s[i]);
    }
}
// Fused weighted scatter-add into acc[tok] (DS4_FUSED_MOE_ACC): had128 -> svh * w -> atomicAdd
__device__ __forceinline__ void block_out_acc(const float* red, const uint16_t* svh, float w, float* acc_row) {
    const int lane = threadIdx.x & 31;
    const int c0 = lane * 4;
    float v[4], s[4];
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
#pragma unroll
    for (int i = 0; i < 4; ++i) atomicAdd(acc_row + c0 + i, __fmul_rn(v[i], __fmul_rn(s[i], w)));
}
// ... the same into the lane's own 4 (the shaped kernels' gate in registers: the lane that makes them uses them)
__device__ __forceinline__ void block_out_r(const float* red, const uint16_t* svh, float (&dst)[4]) {
    const int lane = threadIdx.x & 31;
    float v[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) v[i] = red[lane * 4 + i];
    had128(v, lane);
#pragma unroll
    for (int i = 0; i < 4; ++i) dst[i] = __fmul_rn(v[i], h2f(svh[lane * 4 + i]));
}
// ... the clamped swiglu ...
__device__ __forceinline__ float swiglu(float gv, float uv, float limit) {
    if (limit > 0.0f) {
        gv = fminf(gv, limit);
        uv = fminf(fmaxf(uv, -limit), limit);
    }
    return __fmul_rn(__fdiv_rn(gv, __fadd_rn(1.0f, expf(-gv))), uv);
}
// ... the second block of a (gate, up) pair to finish (its counter back at zero for the next launch) ...
__device__ __forceinline__ bool pair_last(unsigned* cnt, int& last) {
#if defined(EXL3_SEP_DEV)
    (void) cnt;
    (void) last;
    return false;   // (moe_swiglu_kernel / win_swiglu_kernel: mv_reduce_kernel's note)
#endif
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0) last = atomicAdd(cnt, 1u) == 1u;
    __syncthreads();
    if (!last) return false;
#if defined(MAYA_USE_HIP)
    __threadfence();
#endif
    if (threadIdx.x == 0) *cnt = 0u;
    return true;
}
// ... and one output's sum: the experts' rows in plan order (p[i]: expert i's, 0 for one not on the device), the CPU
// lane's part when flagged (cpu_part: null when not), the shared expert's row (sh: 0 without one)
__device__ __forceinline__ float combine(const float* plan_w, const float* p, int k, const float* cpu_part, float sh) {
    float m = 0.0f;
    for (int i = 0; i < k; ++i) m = __fmaf_rn(plan_w[i], p[i], m);
    if (cpu_part != nullptr) m = __fadd_rn(m, *cpu_part);
    return __fadd_rn(m, sh);
}
// an input split's sums for one output in split order (p: split 0's, the next split's `stride` floats on), the loads
// 8 at a time ahead of their adds
__device__ __forceinline__ float split_sum(const float* p, int S, size_t stride) {
    float s = 0.0f;
    int i = 0;
    for (; i + 8 <= S; i += 8) {
        float v[8];
#pragma unroll
        for (int u = 0; u < 8; ++u) v[u] = p[(size_t) (i + u) * stride];
#pragma unroll
        for (int u = 0; u < 8; ++u) s += v[u];
    }
    for (; i < S; ++i) s += p[(size_t) i * stride];
    return s;
}
// a block's raw sums (before block_out) for nc activations into the split scratch: activation c's at row(c)
template <class Row>
__device__ __forceinline__ void split_store(const float* out, int nc, Row row) {
    for (int i = threadIdx.x; i < nc * kCols; i += kThreads) row(i / kCols)[i % kCols] = out[i];
}

#if defined(MAYA_USE_HIP)
// Store 128 pre-rotated FP16 swiglu outputs (down.suh * had128) in the first 256 bytes of a 128-float slot.
__device__ __forceinline__ void slot_prerot_store4(float* slot_base, const uint16_t* suh2, int lane, float (&v)[4]) {
    const uint16_t* sp = suh2 + lane * 4;
    if (((uintptr_t) sp & 7u) == 0u) {
        const uint2 u = *reinterpret_cast<const uint2*>(sp);
        const __half2* h2 = reinterpret_cast<const __half2*>(&u);
        const float2 f0 = __half22float2(h2[0]);
        const float2 f1 = __half22float2(h2[1]);
        v[0] *= f0.x; v[1] *= f0.y; v[2] *= f1.x; v[3] *= f1.y;
    } else {
#pragma unroll
        for (int i = 0; i < 4; ++i) v[i] *= h2f(sp[i]);
    }
    had128(v, lane);
    uint2 out;
    __half2* oh = reinterpret_cast<__half2*>(&out);
    oh[0] = __floats2half2_rn(v[0], v[1]);
    oh[1] = __floats2half2_rn(v[2], v[3]);
    *reinterpret_cast<uint2*>(reinterpret_cast<uint16_t*>(slot_base) + lane * 4) = out;
}
#endif

// grid (n_ff / 128, k, 2): expert blockIdx.y's gate (z 0, into h) or up (z 1, into u) for 128 h values; the pair's
// second block to finish turns them into the clamped swiglu, in h
template <int K2, int cb, bool PreRot = false>
__global__ void EXL3_BOUNDS(kMinBlocksX<K2>) moe_gate_up_kernel(const KMoe a) {
    exl3_pdl_wait();
    __shared__ __align__(16) BlockSmem<K2, 1> sm;
    __shared__ int last;
#if defined(EXL3_SEP_DEV)
    const int ei = blockIdx.y, g = blockIdx.x, r = (int) blockIdx.z / a.gS, sp = (int) blockIdx.z % a.gS;
#else
    const int ei = blockIdx.y, g = blockIdx.x, r = blockIdx.z;
#endif
    const unsigned long long ptr = a.plan_ptr[ei];
    if (ptr == 0ull) return;
    if (a.skip != nullptr && *a.skip) return;   // a skipped token (set_skip, as mv_kernel)
    const uint8_t* blob = blob_at(ptr);
    const int warp = threadIdx.x >> 5;
    Xin x;
    x.f = a.x;
#if defined(EXL3_SEP_DEV)
    block_gemv<K2, cb, Xin, 0, 1>((const uint32_t*) (blob + a.tr[r]), a.n_ff / 16, g * 8, sp * a.gkr,
                                  min(a.n_embd, (sp + 1) * a.gkr), x, (const uint16_t*) (blob + a.suh[r]), 1, sm);
    if (a.gS > 1) {   // (moe_gu_red_kernel)
        split_store(sm.out, 1, [&](int) { return a.xp + (((size_t) ei * 2 + r) * a.gS + sp) * a.n_ff + g * kCols; });
        return;
    }
#else
    EXL3_DECODE_INLINE block_gemv<K2, cb, Xin, 0, 1>((const uint32_t*) (blob + a.tr[r]), a.n_ff / 16, g * 8, 0,
                                                     a.n_embd, x, (const uint16_t*) (blob + a.suh[r]), 1, sm);
#endif
    const size_t row = (size_t) ei * a.n_ff + g * kCols;
    if (warp == 0) block_out(sm.out, (const uint16_t*) (blob + a.svh[r]) + g * kCols, (r == 0 ? a.h : a.u) + row);
    if (!pair_last(a.cnt_gu + ei * (a.n_ff / kCols) + g, last)) return;
    exl3_pdl_trigger();
#if defined(MAYA_USE_HIP)
    if constexpr (PreRot) {
        if (warp == 0) {
            const int lane = threadIdx.x & 31;
            const int c0 = lane * 4;
            asm volatile("" ::: "memory");
            const float4 hg = *reinterpret_cast<const float4*>(a.h + row + c0);
            const float4 hu = *reinterpret_cast<const float4*>(a.u + row + c0);
            float v[4] = {
                swiglu(hg.x, hu.x, a.limit),
                swiglu(hg.y, hu.y, a.limit),
                swiglu(hg.z, hu.z, a.limit),
                swiglu(hg.w, hu.w, a.limit),
            };
            slot_prerot_store4(a.h + row, (const uint16_t*) (blob + a.suh[2]) + g * kCols, lane, v);
        }
        return;
    }
#endif
    if (threadIdx.x < kCols)
        a.h[row + threadIdx.x] = swiglu(*(volatile const float*) &a.h[row + threadIdx.x],
                                        *(volatile const float*) &a.u[row + threadIdx.x], a.limit);
}
#if !defined(MAYA_USE_HIP)
// Split-K gate/up for small grids (e.g. TP4 where (n_ff/128)*k*2 < 4*sms): saturates SMs, then fused reduce+block_out+swiglu.
template <int K2, int cb>
__global__ void EXL3_BOUNDS(kMinBlocksX<K2>) moe_gate_up_sk_kernel(const KMoe a) {
    exl3_pdl_wait();
    __shared__ __align__(16) BlockSmem<K2, 1> sm;
    const int ei = blockIdx.y, g = blockIdx.x, r = (int) blockIdx.z / a.gS, sp = (int) blockIdx.z % a.gS;
    const unsigned long long ptr = a.plan_ptr[ei];
    if (ptr == 0ull) return;
    if (a.skip != nullptr && *a.skip) return;
    const uint8_t* blob = blob_at(ptr);
    Xin x;
    x.f = a.x;
    EXL3_DECODE_INLINE block_gemv<K2, cb, Xin, 0, 1>((const uint32_t*) (blob + a.tr[r]), a.n_ff / 16, g * 8, sp * a.gkr,
                                                     min(a.n_embd, (sp + 1) * a.gkr), x, (const uint16_t*) (blob + a.suh[r]),
                                                     1, sm);
    exl3_pdl_trigger();
    split_store(sm.out, 1, [&](int) { return a.xp + (((size_t) ei * 2 + r) * a.gS + sp) * a.n_ff + g * kCols; });
}
__global__ void __launch_bounds__(kCols) moe_gu_red_swiglu_kernel(const KMoe a) {
    exl3_pdl_wait();
    __shared__ float red[2][kCols];
    __shared__ float out[2][kCols];
    const int ei = blockIdx.y, g = blockIdx.x, warp = threadIdx.x >> 5;
    const unsigned long long ptr = a.plan_ptr[ei];
    if (ptr == 0ull) return;
    if (a.skip != nullptr && *a.skip) return;
    for (int r = 0; r < 2; ++r)
        red[r][threadIdx.x] =
            split_sum(a.xp + ((size_t) ei * 2 + r) * a.gS * a.n_ff + g * kCols + threadIdx.x, a.gS, a.n_ff);
    __syncthreads();
    const uint8_t* blob = blob_at(ptr);
    if (warp < 2) block_out(red[warp], (const uint16_t*) (blob + a.svh[warp]) + g * kCols, out[warp]);
    __syncthreads();
    exl3_pdl_trigger();
    a.h[(size_t) ei * a.n_ff + g * kCols + threadIdx.x] = swiglu(out[0][threadIdx.x], out[1][threadIdx.x], a.limit);
}
#endif

// grid (n_embd / 128, k): expert blockIdx.y's down rows for 128 outputs; the last block of each output block adds
// the experts up in plan order (as the engine's moe_down), then the CPU lane's part and the shared expert
template <int K2, int cb, bool PreRot = false>
__global__ void EXL3_BOUNDS(kMinBlocksX<K2>) moe_down_kernel(const KMoe a) {
    __shared__ __align__(16) BlockSmem<K2, 1> sm;
    __shared__ int last;
    const int ei = blockIdx.y, g = blockIdx.x;
    const unsigned long long ptr = a.plan_ptr[ei];
    const int warp = threadIdx.x >> 5;
    float* part = a.part + (size_t) ei * a.n_embd + g * kCols;
    if (a.skip != nullptr && *a.skip) return;   // a skipped token (set_skip, as mv_kernel)
#if defined(EXL3_SEP_DEV)
    const int sp = blockIdx.z;
    if (a.dS > 1 && ptr == 0ull) return;        // (moe_down_red_kernel writes its zeros)
#endif
    if (ptr != 0ull) {
        const uint8_t* blob = blob_at(ptr);
#if defined(MAYA_USE_HIP)
        if constexpr (PreRot) {
            XinPreRotSlot x;
            x.h = a.h + (size_t) ei * a.n_ff;
            EXL3_DECODE_INLINE block_gemv<K2, cb, XinPreRotSlot, 0, 1>(
                (const uint32_t*) (blob + a.tr[2]), a.n_embd / 16, g * 8, 0, a.n_ff, x, nullptr, 1, sm);
        } else
#endif
        {
            Xin x;
            x.f = a.h + (size_t) ei * a.n_ff;
#if defined(EXL3_SEP_DEV)
            block_gemv<K2, cb, Xin, 0, 1>((const uint32_t*) (blob + a.tr[2]), a.n_embd / 16, g * 8, sp * a.dkr,
                                          min(a.n_ff, (sp + 1) * a.dkr), x, (const uint16_t*) (blob + a.suh[2]), 1, sm);
            if (a.dS > 1) {
                split_store(sm.out, 1, [&](int) { return a.xp + ((size_t) ei * a.dS + sp) * a.n_embd + g * kCols; });
                return;
            }
#else
            EXL3_DECODE_INLINE block_gemv<K2, cb, Xin, 0, 1, true>((const uint32_t*) (blob + a.tr[2]), a.n_embd / 16, g * 8, 0,
                                                                   a.n_ff, x, (const uint16_t*) (blob + a.suh[2]), 1, sm);
#endif
        }
        if (warp == 0) block_out(sm.out, (const uint16_t*) (blob + a.svh[2]) + g * kCols, part);
    } else {
        exl3_pdl_wait();
        if (threadIdx.x < kCols) part[threadIdx.x] = 0.0f;
    }
#if defined(EXL3_SEP_DEV)
    return;   // (moe_combine_kernel)
#endif
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0) last = atomicAdd(&a.cnt[g], 1u) == (unsigned) (a.k - 1);
    __syncthreads();
    if (!last) return;
    __threadfence();
    exl3_pdl_trigger();
    if (threadIdx.x < kCols) {
        const int r = g * kCols + threadIdx.x;
        float m = 0.0f;
        for (int i = 0; i < a.k; ++i)
            m = __fmaf_rn(a.plan_w[i], *(volatile const float*) &a.part[(size_t) i * a.n_embd + r], m);
        if (a.cpu_flag != nullptr && *a.cpu_flag) m = __fadd_rn(m, a.cpu_part[r]);
        a.out[r] = __fadd_rn(m, a.sh_out != nullptr ? a.sh_out[r] : 0.0f);
    }
    if (threadIdx.x == 0) a.cnt[g] = 0u;
}

#if !defined(MAYA_USE_HIP)
// Separate zero-atomic epilogue for moe_gate_up_kernel<..., SepEpi=true>: sums gS splits, applies had128+svh, swiglu, pre_rot_down.
__global__ void __launch_bounds__(128) moe_gu_epilogue_cuda_kernel(const KMoe a) {
    if (a.skip != nullptr && *a.skip) return;
    const int ei = blockIdx.y, g = blockIdx.x;
    const unsigned long long ptr = a.plan_ptr[ei];
    if (ptr == 0ull) return;
    const uint8_t* blob = blob_at(ptr);
    const int gS = a.gS > 1 ? a.gS : 1;
    const int tid = threadIdx.x;
    __shared__ float sm_g[kCols], sm_u[kCols];
    float sg = 0.0f, su = 0.0f;
    for (int si = 0; si < gS; ++si) {
        sg = __fadd_rn(sg, a.part[(((size_t) ei * 2 + 0) * gS + si) * a.n_ff + g * kCols + tid]);
        su = __fadd_rn(su, a.part[(((size_t) ei * 2 + 1) * gS + si) * a.n_ff + g * kCols + tid]);
    }
    sm_g[tid] = sg;
    sm_u[tid] = su;
    __syncthreads();
    const int warp = tid >> 5, lane = tid & 31;
    const size_t row = (size_t) ei * a.n_ff + g * kCols;
    if (warp == 0) block_out(sm_g, (const uint16_t*) (blob + a.svh[0]) + g * kCols, sm_g);
    else if (warp == 1) block_out(sm_u, (const uint16_t*) (blob + a.svh[1]) + g * kCols, sm_u);
    __syncthreads();
    if (a.pre_rot_down) {
        if (warp == 0) {
            const uint2 sv = *reinterpret_cast<const uint2*>((const uint16_t*) (blob + a.suh[2]) + g * kCols + lane * 4);
            const __half2* h2 = reinterpret_cast<const __half2*>(&sv);
            const float2 s0 = __half22float2(h2[0]);
            const float2 s1 = __half22float2(h2[1]);
            float v[4];
            v[0] = swiglu(sm_g[lane * 4 + 0], sm_u[lane * 4 + 0], a.limit) * s0.x;
            v[1] = swiglu(sm_g[lane * 4 + 1], sm_u[lane * 4 + 1], a.limit) * s0.y;
            v[2] = swiglu(sm_g[lane * 4 + 2], sm_u[lane * 4 + 2], a.limit) * s1.x;
            v[3] = swiglu(sm_g[lane * 4 + 3], sm_u[lane * 4 + 3], a.limit) * s1.y;
            had128(v, lane);
            __syncwarp();
            __half2 out2[2] = { __floats2half2_rn(v[0], v[1]), __floats2half2_rn(v[2], v[3]) };
            *reinterpret_cast<uint2*>(reinterpret_cast<__half*>(a.h + row) + lane * 4) = *reinterpret_cast<const uint2*>(out2);
        }
    } else {
        a.h[row + tid] = swiglu(sm_g[tid], sm_u[tid], a.limit);
    }
}

// Separate zero-atomic 8-warp-parallel combine for moe_down_kernel<..., SepEpi=true>:
// Each warp owns 1 expert (i = 0..a.k-1), sums its dS raw splits with float4 loads, applies had128 + svh ONCE,
// scales by plan_w[i], and reduces across warps + cpu_part + sh_out.
__global__ void __launch_bounds__(256) moe_down_combine_cuda_kernel(const KMoe a) {
    if (a.skip != nullptr && *a.skip) return;
    const int g = blockIdx.x, tid = threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31;
    const int dS = a.dS > 1 ? a.dS : 1;
    __shared__ __align__(16) float sm[8][kCols];
    if (warp < a.k) {
        const unsigned long long ptr = a.plan_ptr[warp];
        const int c0 = lane * 4;
        if (ptr != 0ull) {
            const uint8_t* blob = blob_at(ptr);
            float v[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            for (int si = 0; si < dS; ++si) {
                const float* p = a.part + ((size_t) (warp * dS + si)) * a.n_embd + g * kCols + c0;
                const float4 pv = *reinterpret_cast<const float4*>(p);
                v[0] = __fadd_rn(v[0], pv.x);
                v[1] = __fadd_rn(v[1], pv.y);
                v[2] = __fadd_rn(v[2], pv.z);
                v[3] = __fadd_rn(v[3], pv.w);
            }
            had128(v, lane);
            const uint16_t* svh = (const uint16_t*) (blob + a.svh[2]) + g * kCols;
            const uint2 u = *reinterpret_cast<const uint2*>(svh + c0);
            const __half2* h2 = reinterpret_cast<const __half2*>(&u);
            const float2 f0 = __half22float2(h2[0]);
            const float2 f1 = __half22float2(h2[1]);
            float4 o;
            o.x = __fmul_rn(v[0], f0.x);
            o.y = __fmul_rn(v[1], f0.y);
            o.z = __fmul_rn(v[2], f1.x);
            o.w = __fmul_rn(v[3], f1.y);
            *reinterpret_cast<float4*>(&sm[warp][c0]) = o;
        } else {
            *reinterpret_cast<float4*>(&sm[warp][c0]) = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
    }
    __syncthreads();
    if (tid < kCols) {
        const int r = g * kCols + tid;
        float m = 0.0f;
        for (int i = 0; i < a.k; ++i) m = __fmaf_rn(a.plan_w[i], sm[i][tid], m);
        if (a.cpu_part != nullptr && a.cpu_flag != nullptr && *a.cpu_flag) m = __fadd_rn(m, a.cpu_part[r]);
        if (a.sh_out != nullptr) m = __fadd_rn(m, a.sh_out[r]);
        a.out[r] = m;
    }
}

// ---------------------------------------------------------------- 4-tile coalesced K-COOP decode kernels (K2=6 & K2=10)
#if defined(EXL3_TC)
static __device__ __forceinline__ uint32_t kcoop_bfe16(uint32_t x, int pos) {
    uint32_t r;
    asm("bfe.u32 %0, %1, %2, 16;" : "=r"(r) : "r"(x), "r"(pos));
    return r;
}
static __device__ __forceinline__ uint32_t kcoop_decode2h_mul1(uint32_t s0_16, uint32_t s1_16) {
    const uint32_t a = __dp4a(s0_16 * 0x83DCD12Du, 0x01010101u, 0x6400u);
    const uint32_t b = __dp4a(s1_16 * 0x83DCD12Du, 0x01010101u, 0x6400u);
    uint32_t hu;
    asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(hu) : "r"(a), "r"(b));
    const __half2 r = __hfma2(*reinterpret_cast<const __half2*>(&hu),
                              __half2half2(__ushort_as_half(0x1eee)),
                              __half2half2(__ushort_as_half(0xc931)));
    return *reinterpret_cast<const uint32_t*>(&r);
}
#endif

// Fast 512-block (1 warp per 128-elem chunk) PreRot GU kernel: grid=(n_embd/128, k, 2), 32 threads/block.
__global__ void __launch_bounds__(32, 16) moe_prerot_gu_fast_kernel(const KMoe a) {
    if (a.skip != nullptr && *a.skip) return;
    const int c = blockIdx.x * 128, ei = blockIdx.y, r = blockIdx.z;
    const unsigned long long ptr = a.plan_ptr[ei];
    if (ptr == 0ull) return;
    const int lane = threadIdx.x;
    const uint8_t* blob = blob_at(ptr);
    const uint16_t* suh = (const uint16_t*) (blob + a.suh[r]);
    Xin x;
    x.f = a.x;
    float xv[4], xs4[4];
    chunk_load(x, suh, c, lane, xv, xs4);
    __half* dst = reinterpret_cast<__half*>(a.part + a.prerot_off) + ((size_t) ei * 2 + r) * a.n_embd + c;
    chunk_store(xv, xs4, lane, dst);
}

// K2=6 (3.0 bpw, mul1) 4-tile 3x128B coalesced K-COOP MoE kernel (IsDown=false: gate/up; IsDown=true: down).
// All NW=4 warps compute the SAME 4 contiguous 16x16 tiles (64 output cols), splitting K inside SMEM with 0 idle lanes.
template <bool IsDown, int NW = 4, int MinB = 8>
__global__ void __launch_bounds__(NW * 32, MinB) moe_k6_kcoop_kernel(const KMoe a) {
#if defined(EXL3_TC)
    __shared__ __align__(16) uint32_t sm_w[NW][2][96];
    __shared__ __align__(16) float sm_red[NW][64];
    if (a.skip != nullptr && *a.skip) return;
    const int g = blockIdx.x, ei = blockIdx.y;
    const unsigned long long ptr = a.plan_ptr[ei];
    if (ptr == 0ull) return;
    const int S = IsDown ? (a.dS > 1 ? a.dS : 1) : (a.gS > 1 ? a.gS : 1);
    const int r = IsDown ? 0 : ((int) blockIdx.z / S);
    const int sp = IsDown ? (int) blockIdx.z : ((int) blockIdx.z % S);
    const int K = IsDown ? a.n_ff : a.n_embd;
    const int N = IsDown ? a.n_embd : a.n_ff;
    const int kr = IsDown ? (S > 1 ? a.dkr : K) : (S > 1 ? a.gkr : K);
    const uint8_t* blob = blob_at(ptr);
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int gl = lane >> 2, tl = lane & 3;
    const int ld = N / 16;
    const size_t sstride = (size_t) ld * 24;
    const int k0 = sp * kr, k1 = min(K, k0 + kr);
    const int spw = ((k1 - k0) / 16) / NW;
    const int s0 = warp * spw;
    const size_t tr_off = IsDown ? a.tr[2] : (r == 0 ? a.tr[0] : a.tr[1]);
    const int tc = g * 4;
    const uint32_t* tile = (const uint32_t*) (blob + tr_off) + ((size_t) (k0 / 16 + s0) * ld + tc) * 24;
    const __half* xr_base = IsDown
        ? reinterpret_cast<const __half*>(a.h + (size_t) ei * a.n_ff + (size_t) (k0 + s0 * 16))
        : (reinterpret_cast<const __half*>(a.part + a.prerot_off) + ((size_t) ei * 2 + r) * a.n_embd + k0 + s0 * 16);
    const Shfl3Meta m0 = make_shfl3_meta(lane);

    auto dec_mma = [&](uint32_t wa, uint32_t wb, uint32_t b0, uint32_t b1, float (&c)[4]) {
        const uint32_t hi = fsh32(wb, wa, m0.s2), lo = fsh32(hi, wa >> m0.s2, 12);
        const uint32_t f0 = kcoop_decode2h_mul1(kcoop_bfe16(lo, 9), kcoop_bfe16(lo, 6));
        const uint32_t f1 = kcoop_decode2h_mul1(kcoop_bfe16(lo, 3), lo & 0xffffu);
        const uint32_t f2 = kcoop_decode2h_mul1(kcoop_bfe16(hi, 9), kcoop_bfe16(hi, 6));
        const uint32_t f3 = kcoop_decode2h_mul1(kcoop_bfe16(hi, 3), hi & 0xffffu);
        mma_f32(c, f0, f2, f1, f3, b0, b1);
    };

    uint32_t w0 = __ldcs(tile + lane), w1 = __ldcs(tile + 32 + lane), w2 = __ldcs(tile + 64 + lane);
    float c0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float c1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float c2[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float c3[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int s = 0; s < spw; ++s) {
        uint32_t* sw = &sm_w[warp][s & 1][0];
        sw[lane] = w0;
        sw[32 + lane] = w1;
        sw[64 + lane] = w2;
        __syncwarp();
        if (s + 1 < spw) {
            const uint32_t* pn = tile + (size_t) (s + 1) * sstride + lane;
            w0 = __ldcs(pn);
            w1 = __ldcs(pn + 32);
            w2 = __ldcs(pn + 64);
        }
        const uint32_t wa0 = sw[0 + m0.src0],  wb0 = sw[0 + m0.src1];
        const uint32_t wa1 = sw[24 + m0.src0], wb1 = sw[24 + m0.src1];
        uint32_t b0 = 0u, b1 = 0u;
        if (gl == 0) {
            const __half* xr = IsDown
                ? (xr_base + ((s >> 3) << 8) + ((s & 7) << 4) + 2 * tl)
                : (xr_base + s * 16 + 2 * tl);
            b0 = __ldg(reinterpret_cast<const uint32_t*>(xr));
            b1 = __ldg(reinterpret_cast<const uint32_t*>(xr + 8));
        }
        dec_mma(wa0, wb0, b0, b1, c0);
        const uint32_t wa2 = sw[48 + m0.src0], wb2 = sw[48 + m0.src1];
        dec_mma(wa1, wb1, b0, b1, c1);
        const uint32_t wa3 = sw[72 + m0.src0], wb3 = sw[72 + m0.src1];
        dec_mma(wa2, wb2, b0, b1, c2);
        dec_mma(wa3, wb3, b0, b1, c3);
    }
    if (tl == 0) {
        sm_red[warp][0 + gl]  = c0[0]; sm_red[warp][8 + gl]  = c0[2];
        sm_red[warp][16 + gl] = c1[0]; sm_red[warp][24 + gl] = c1[2];
        sm_red[warp][32 + gl] = c2[0]; sm_red[warp][40 + gl] = c2[2];
        sm_red[warp][48 + gl] = c3[0]; sm_red[warp][56 + gl] = c3[2];
    }
    __syncthreads();
    const int tid = threadIdx.x;
    if (tid < 64) {
        float sum = sm_red[0][tid];
#pragma unroll
        for (int w = 1; w < NW; ++w) sum = __fadd_rn(sum, sm_red[w][tid]);
        const size_t dst_idx = IsDown
            ? ((size_t) (ei * S + sp) * N + (size_t) tc * 16 + tid)
            : ((((size_t) ei * 2 + r) * S + sp) * N + (size_t) tc * 16 + tid);
        a.part[dst_idx] = sum;
    }
#else
    (void) a;
#endif
}

#endif

// ---------------------------------------------------------------- a verify window's routed experts
// gf::moe_win_experts' grouping (group g: one expert, its blob at grp_ptr[g]; its entries e = t * 8 + i at
// grp_ent[grp_start[g] ..)), each group's weights read and decoded once for up to kTok of its tokens at a time (as
// exllamav3's fused MoE runs a run of slots that picked one expert as the rows of one MMA tile), with the token
// path's arithmetic per entry: every token's output is moe_gate_up + moe_down's for it alone, bit for bit
struct KWin {
    const unsigned long long* grp_ptr;
    const int *grp_start, *grp_ent, *n_groups;
    const unsigned long long* plan_ptr;
    const float* plan_w;
    const float* cpu_part;
    size_t cpu_stride;
    const int* cpu_flag;
    const float* x;
    size_t x_stride;
    float* h;            // [T * 8][n_ff]: the gate's values, then the swiglu
    float* u;            // [T * 8][n_ff]: the up's values
    float* part;         // [T * 8][n_embd]
    const float* sh_out; // [T][n_embd]
    float* out;
    size_t out_stride;
    unsigned* cnt_gu;    // groups x n_ff / 128: the gate / up pairs
    size_t suh[3], svh[3], tr[3];
    int T, k, n_embd, n_ff;
    float limit;
    float* xp;           // gS > 1: input splits' partial sums
    int gS, gkr;
#if defined(MAYA_USE_HIP)
    int dS, dkr;
#endif
};

// grid (n_ff / 128, groups at most, 2): group blockIdx.y's gate (z 0, into h) or up (z 1, into u) for 128 h values of
// each of its entries, kTok entries a pass; the pair's second block to finish turns them into the clamped swiglu
template <int K2, int cb, int Tok = kTok, bool PreRot = false>
__global__ void EXL3_BOUNDS(kMinBlocksX<K2>) win_gu_kernel(const KWin a) {
    exl3_pdl_wait();
    __shared__ __align__(16) BlockSmem<K2, Tok> sm;
    __shared__ int last;
#if defined(EXL3_SEP_DEV)
    const int grp = blockIdx.y, g = blockIdx.x, r = (int) blockIdx.z / a.gS, sp = (int) blockIdx.z % a.gS;
#else
    const int grp = blockIdx.z, g = blockIdx.x, r = blockIdx.y;
#endif
    if (grp >= *a.n_groups) return;
    const uint8_t* blob = blob_at(a.grp_ptr[grp]);
    const int warp = threadIdx.x >> 5;
    const int m0 = a.grp_start[grp], m1 = a.grp_start[grp + 1];
    float* dst = r == 0 ? a.h : a.u;
    for (int mm = m0; mm < m1; mm += Tok) {
        const int nc = min(Tok, m1 - mm);
        Xin x;
        if (warp < nc) x.f = a.x + (size_t) (a.grp_ent[mm + warp] >> 3) * a.x_stride;
#if defined(EXL3_SEP_DEV)
        block_gemv<K2, cb, Xin, 0, Tok>((const uint32_t*) (blob + a.tr[r]), a.n_ff / 16, g * 8, sp * a.gkr,
                          min(a.n_embd, (sp + 1) * a.gkr), x, (const uint16_t*) (blob + a.suh[r]), nc, sm);
        if (a.gS > 1)   // (win_gu_red_kernel)
            split_store(sm.out, nc, [&](int c) {
                return a.xp + (((size_t) a.grp_ent[mm + c] * 2 + r) * a.gS + sp) * a.n_ff + g * kCols;
            });
        else if (warp < nc)
#else
        EXL3_DECODE_INLINE block_gemv<K2, cb, Xin, 0, Tok>((const uint32_t*) (blob + a.tr[r]), a.n_ff / 16, g * 8, 0, a.n_embd, x,
                                             (const uint16_t*) (blob + a.suh[r]), nc, sm);
        if (warp < nc)
#endif
            block_out(sm.out + warp * kCols, (const uint16_t*) (blob + a.svh[r]) + g * kCols,
                      dst + (size_t) a.grp_ent[mm + warp] * a.n_ff + g * kCols);
        __syncthreads();
    }
    if (!pair_last(a.cnt_gu + grp * (a.n_ff / kCols) + g, last)) return;
#if defined(MAYA_USE_HIP)
    if constexpr (PreRot) {
        const int lane = threadIdx.x & 31;
        const int c0 = lane * 4;
        const uint16_t* suh2 = (const uint16_t*) (blob + a.suh[2]) + g * kCols;
        asm volatile("" ::: "memory");
        for (int m = m0 + warp; m < m1; m += kWarps) {
            const size_t row = (size_t) a.grp_ent[m] * a.n_ff + g * kCols;
            const float4 hg = *reinterpret_cast<const float4*>(a.h + row + c0);
            const float4 hu = *reinterpret_cast<const float4*>(a.u + row + c0);
            float v[4] = {
                swiglu(hg.x, hu.x, a.limit),
                swiglu(hg.y, hu.y, a.limit),
                swiglu(hg.z, hu.z, a.limit),
                swiglu(hg.w, hu.w, a.limit),
            };
            slot_prerot_store4(a.h + row, suh2, lane, v);
        }
        return;
    }
#endif
    {
        const int half = threadIdx.x >> 7, col = threadIdx.x & 127;
        for (int m = m0 + half; m < m1; m += 2) {
            const size_t row = (size_t) a.grp_ent[m] * a.n_ff + g * kCols + col;
            a.h[row] = swiglu(*(volatile const float*) &a.h[row], *(volatile const float*) &a.u[row], a.limit);
        }
    }
}
#if !defined(MAYA_USE_HIP)
// Matching split-K win_gu + fused reduce+block_out+swiglu (bit-for-bit identical to moe_gate_up_sk_kernel).
template <int K2, int cb, int Tok = kTok>
__global__ void EXL3_BOUNDS(kMinBlocksX<K2>) win_gu_sk_kernel(const KWin a) {
    exl3_pdl_wait();
    __shared__ __align__(16) BlockSmem<K2, Tok> sm;
    const int grp = blockIdx.z, g = blockIdx.x, r = (int) blockIdx.y / a.gS, sp = (int) blockIdx.y % a.gS;
    if (grp >= *a.n_groups) return;
    const uint8_t* blob = blob_at(a.grp_ptr[grp]);
    const int warp = threadIdx.x >> 5;
    const int m0 = a.grp_start[grp], m1 = a.grp_start[grp + 1];
    const int k0 = sp * a.gkr, k1 = min(a.n_embd, k0 + a.gkr);
    const size_t x_off = ((size_t) r * a.gS + sp) * a.n_ff + g * kCols;
    const size_t x_ent_stride = (size_t) 2 * a.gS * a.n_ff;
    const uint32_t* tr_p = (const uint32_t*) (blob + a.tr[r]);
    const uint16_t* suh_p = (const uint16_t*) (blob + a.suh[r]);
    for (int mm = m0; mm < m1; mm += Tok) {
        const int nc = min(Tok, m1 - mm);
        Xin x;
        if (warp < nc) x.f = a.x + (size_t) (a.grp_ent[mm + warp] >> 3) * a.x_stride;
        EXL3_DECODE_INLINE block_gemv<K2, cb, Xin, 0, Tok>(tr_p, a.n_ff / 16, g * 8, k0, k1, x, suh_p, nc, sm);
        if (mm + Tok >= m1) exl3_pdl_trigger();
        split_store(sm.out, nc, [&](int c) {
            return a.xp + (size_t) a.grp_ent[mm + c] * x_ent_stride + x_off;
        });
        __syncthreads();
    }
}
__global__ void __launch_bounds__(kCols) win_gu_red_swiglu_kernel(const KWin a) {
    exl3_pdl_wait();
    __shared__ float red[2][kCols];
    __shared__ float out[2][kCols];
    const int grp = blockIdx.y, g = blockIdx.x, warp = threadIdx.x >> 5;
    if (grp >= *a.n_groups) return;
    const uint8_t* blob = blob_at(a.grp_ptr[grp]);
    for (int m = a.grp_start[grp]; m < a.grp_start[grp + 1]; ++m) {
        const int ent = a.grp_ent[m];
        for (int r = 0; r < 2; ++r)
            red[r][threadIdx.x] =
                split_sum(a.xp + ((size_t) ent * 2 + r) * a.gS * a.n_ff + g * kCols + threadIdx.x, a.gS, a.n_ff);
        __syncthreads();
        if (warp < 2) block_out(red[warp], (const uint16_t*) (blob + a.svh[warp]) + g * kCols, out[warp]);
        __syncthreads();
        if (m + 1 == a.grp_start[grp + 1]) exl3_pdl_trigger();
        a.h[(size_t) ent * a.n_ff + g * kCols + threadIdx.x] = swiglu(out[0][threadIdx.x], out[1][threadIdx.x], a.limit);
        __syncthreads();
    }
}
#endif

// grid (n_embd / 128, groups at most): group blockIdx.y's down rows for 128 outputs of each entry into its part rows
template <int K2, int cb, int Tok = kTok, bool PreRot = false>
__global__ void EXL3_BOUNDS(kMinBlocksX<K2>) win_down_kernel(const KWin a) {
#if !defined(MAYA_USE_HIP) && !defined(EXL3_SEP_DEV)
    constexpr bool kDownPdl2 = true;
#else
    constexpr bool kDownPdl2 = false;
#endif
    if constexpr (!kDownPdl2) exl3_pdl_wait();
    __shared__ __align__(16) BlockSmem<K2, Tok> sm;
    const int grp = blockIdx.y, g = blockIdx.x;
#if defined(EXL3_SEP_DEV)
    const int sp = blockIdx.z;
#endif
    if (grp >= *a.n_groups) return;
    const uint8_t* blob = blob_at(a.grp_ptr[grp]);
    const int warp = threadIdx.x >> 5;
    const int m0 = a.grp_start[grp], m1 = a.grp_start[grp + 1];
    for (int mm = m0; mm < m1; mm += Tok) {
        const int nc = min(Tok, m1 - mm);
#if defined(MAYA_USE_HIP)
        if constexpr (PreRot) {
            XinPreRotSlot x;
            if (warp < nc) x.h = a.h + (size_t) a.grp_ent[mm + warp] * a.n_ff;
            EXL3_DECODE_INLINE block_gemv<K2, cb, XinPreRotSlot, 0, Tok>(
                (const uint32_t*) (blob + a.tr[2]), a.n_embd / 16, g * 8, 0, a.n_ff, x, nullptr, nc, sm);
            if (mm + Tok >= m1) exl3_pdl_trigger();
            if (warp < nc)
                block_out(sm.out + warp * kCols, (const uint16_t*) (blob + a.svh[2]) + g * kCols,
                          a.part + (size_t) a.grp_ent[mm + warp] * a.n_embd + g * kCols);
            __syncthreads();
            continue;
        }
#endif
        Xin x;
        if (warp < nc) x.f = a.h + (size_t) a.grp_ent[mm + warp] * a.n_ff;
#if defined(EXL3_SEP_DEV)
        block_gemv<K2, cb, Xin, 0, Tok>((const uint32_t*) (blob + a.tr[2]), a.n_embd / 16, g * 8, sp * a.dkr,
                          min(a.n_ff, (sp + 1) * a.dkr), x, (const uint16_t*) (blob + a.suh[2]), nc, sm);
        if (a.dS > 1)   // (win_down_red_kernel)
            split_store(sm.out, nc, [&](int c) {
                return a.xp + ((size_t) a.grp_ent[mm + c] * a.dS + sp) * a.n_embd + g * kCols;
            });
        else if (warp < nc)
#else
        if constexpr (kDownPdl2) {
            if (mm == m0) {
                EXL3_DECODE_INLINE block_gemv<K2, cb, Xin, 0, Tok, true>((const uint32_t*) (blob + a.tr[2]),
                                                                         a.n_embd / 16, g * 8, 0, a.n_ff, x,
                                                                         (const uint16_t*) (blob + a.suh[2]), nc, sm);
            } else {
                EXL3_DECODE_INLINE block_gemv<K2, cb, Xin, 0, Tok, false>((const uint32_t*) (blob + a.tr[2]),
                                                                          a.n_embd / 16, g * 8, 0, a.n_ff, x,
                                                                          (const uint16_t*) (blob + a.suh[2]), nc, sm);
            }
        } else {
            EXL3_DECODE_INLINE block_gemv<K2, cb, Xin, 0, Tok>((const uint32_t*) (blob + a.tr[2]), a.n_embd / 16, g * 8, 0, a.n_ff, x,
                                                 (const uint16_t*) (blob + a.suh[2]), nc, sm);
        }
        if (mm + Tok >= m1) exl3_pdl_trigger();
        if (warp < nc)
#endif
            block_out(sm.out + warp * kCols, (const uint16_t*) (blob + a.svh[2]) + g * kCols,
                      a.part + (size_t) a.grp_ent[mm + warp] * a.n_embd + g * kCols);
        __syncthreads();
    }
}

// grid (n_embd / 128, T): each token's outputs, moe_down_kernel's combine (an entry off the device adds 0)
__global__ void __launch_bounds__(kCols) win_combine_kernel(const KWin a) {
    exl3_pdl_wait();
    exl3_pdl_trigger();
    const int t = blockIdx.y, r = blockIdx.x * kCols + threadIdx.x;
    float m = 0.0f;
    for (int i = 0; i < a.k; ++i) {
        const int e = t * 8 + i;
        const float pv = a.plan_ptr[e] != 0ull ? a.part[(size_t) e * a.n_embd + r] : 0.0f;
        m = __fmaf_rn(a.plan_w[e], pv, m);
    }
    if (a.cpu_flag != nullptr && a.cpu_flag[t]) m = __fadd_rn(m, a.cpu_part[(size_t) t * a.cpu_stride + r]);
    const float sh = a.sh_out != nullptr ? a.sh_out[(size_t) t * a.n_embd + r] : 0.0f;
    a.out[(size_t) t * a.out_stride + r] = __fadd_rn(m, sh);
}

#if defined(MAYA_USE_HIP)
// AMD: the pieces the last block of a pair / an output block runs elsewhere, as kernels of their own after the GEMVs
// (mv_reduce_kernel's note: a fence a block is a write-back of the XCD's L2) - the same arithmetic, the same bits.
// grid (n_ff / 128, k): moe_gate_up_kernel's clamped swiglu
__global__ void __launch_bounds__(kCols) moe_swiglu_kernel(const KMoe a) {
    const int ei = blockIdx.y;
    if (a.plan_ptr[ei] == 0ull) return;
    if (a.skip != nullptr && *a.skip) return;
    const size_t row = (size_t) ei * a.n_ff + blockIdx.x * kCols + threadIdx.x;
    a.h[row] = swiglu(a.h[row], a.u[row], a.limit);
}
// grid (n_embd / 128): moe_down_kernel's combine
__global__ void __launch_bounds__(kCols) moe_combine_kernel(const KMoe a) {
    if (a.skip != nullptr && *a.skip) return;
    const int r = blockIdx.x * kCols + threadIdx.x;
    float p[8];
    for (int i = 0; i < a.k; ++i) p[i] = a.part[(size_t) i * a.n_embd + r];
    a.out[r] = combine(a.plan_w, p, a.k, a.cpu_flag != nullptr && *a.cpu_flag ? a.cpu_part + r : nullptr,
                       a.sh_out != nullptr ? a.sh_out[r] : 0.0f);
}
// grid (n_ff / 128, groups at most): win_gu_kernel's clamped swiglu, each entry of the group
__global__ void __launch_bounds__(kCols) win_swiglu_kernel(const KWin a) {
    const int grp = blockIdx.y;
    if (grp >= *a.n_groups) return;
    for (int m = a.grp_start[grp]; m < a.grp_start[grp + 1]; ++m) {
        const size_t row = (size_t) a.grp_ent[m] * a.n_ff + blockIdx.x * kCols + threadIdx.x;
        a.h[row] = swiglu(a.h[row], a.u[row], a.limit);
    }
}
// whether this GPU's device code runs those pieces as kernels of their own (EXL3_SEP_DEV above): gfx942 / gfx950,
// cached per device
static bool sep_sums() {
    thread_local int known[64] = {};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) return false;
    if (known[dev] == 0) {
        cudaDeviceProp p{};
        known[dev] = cudaGetDeviceProperties(&p, dev) == cudaSuccess &&
                     (std::strncmp(p.gcnArchName, "gfx942", 6) == 0 || std::strncmp(p.gcnArchName, "gfx950", 6) == 0)
                         ? 2 : 1;
    }
    return known[dev] == 2;
}
#define EXL3_MOE_SWIGLU(a, s) \
    do { if (sep_sums()) moe_swiglu_kernel<<<dim3((unsigned) ((a).n_ff / kCols), (unsigned) (a).k), kCols, 0, s>>>(a); } while (0)
#define EXL3_MOE_COMBINE(a, s) \
    do { if (sep_sums()) moe_combine_kernel<<<(unsigned) ((a).n_embd / kCols), kCols, 0, s>>>(a); } while (0)
#define EXL3_WIN_SWIGLU(a, groups, s) \
    do { if (sep_sums()) win_swiglu_kernel<<<dim3((unsigned) ((a).n_ff / kCols), (unsigned) (groups)), kCols, 0, s>>>(a); } while (0)
#else
#define EXL3_MOE_SWIGLU(a, s) (void) 0
#define EXL3_MOE_COMBINE(a, s) (void) 0
#define EXL3_WIN_SWIGLU(a, groups, s) (void) 0
#endif

#if defined(MAYA_USE_HIP)
// an input split's (xsplit) sums, added up in split order and then on as the unsplit kernels: block_out into h / u
// (gate / up) or the part rows (down).  grid (n_ff / 128, k): moe_gate_up_kernel's
__global__ void __launch_bounds__(kCols) moe_gu_red_kernel(const KMoe a) {
    __shared__ float red[2][kCols];
    const int ei = blockIdx.y, g = blockIdx.x, warp = threadIdx.x >> 5;
    const unsigned long long ptr = a.plan_ptr[ei];
    if (ptr == 0ull) return;
    if (a.skip != nullptr && *a.skip) return;
    for (int r = 0; r < 2; ++r)
        red[r][threadIdx.x] =
            split_sum(a.xp + ((size_t) ei * 2 + r) * a.gS * a.n_ff + g * kCols + threadIdx.x, a.gS, a.n_ff);
    __syncthreads();
    const uint8_t* blob = blob_at(ptr);
    if (warp < 2)
        block_out(red[warp], (const uint16_t*) (blob + a.svh[warp]) + g * kCols,
                  (warp == 0 ? a.h : a.u) + (size_t) ei * a.n_ff + g * kCols);
}
// grid (n_embd / 128, k): moe_down_kernel's
__global__ void __launch_bounds__(kCols) moe_down_red_kernel(const KMoe a) {
    __shared__ float red[kCols];
    const int ei = blockIdx.y, g = blockIdx.x;
    if (a.skip != nullptr && *a.skip) return;
    const unsigned long long ptr = a.plan_ptr[ei];
    float* part = a.part + (size_t) ei * a.n_embd + g * kCols;
    if (ptr == 0ull) {
        part[threadIdx.x] = 0.0f;
        return;
    }
    red[threadIdx.x] = split_sum(a.xp + (size_t) ei * a.dS * a.n_embd + g * kCols + threadIdx.x, a.dS, a.n_embd);
    __syncthreads();
    if (threadIdx.x < 32) block_out(red, (const uint16_t*) (blob_at(ptr) + a.svh[2]) + g * kCols, part);
}
// grid (n_ff / 128, groups at most): win_gu_kernel's, each entry of the group
__global__ void __launch_bounds__(kCols) win_gu_red_kernel(const KWin a) {
    __shared__ float red[2][kCols];
    const int grp = blockIdx.y, g = blockIdx.x, warp = threadIdx.x >> 5;
    if (grp >= *a.n_groups) return;
    const uint8_t* blob = blob_at(a.grp_ptr[grp]);
    for (int m = a.grp_start[grp]; m < a.grp_start[grp + 1]; ++m) {
        const size_t e = (size_t) a.grp_ent[m];
        for (int r = 0; r < 2; ++r)
            red[r][threadIdx.x] = split_sum(a.xp + (e * 2 + r) * a.gS * a.n_ff + g * kCols + threadIdx.x, a.gS, a.n_ff);
        __syncthreads();
        if (warp < 2)
            block_out(red[warp], (const uint16_t*) (blob + a.svh[warp]) + g * kCols,
                      (warp == 0 ? a.h : a.u) + e * a.n_ff + g * kCols);
        __syncthreads();
    }
}
// grid (n_embd / 128, groups at most): win_down_kernel's, each entry of the group into its part row
__global__ void __launch_bounds__(kCols) win_down_red_kernel(const KWin a) {
    __shared__ float red[kCols];
    const int grp = blockIdx.y, g = blockIdx.x;
    if (grp >= *a.n_groups) return;
    const uint8_t* blob = blob_at(a.grp_ptr[grp]);
    for (int m = a.grp_start[grp]; m < a.grp_start[grp + 1]; ++m) {
        const size_t e = (size_t) a.grp_ent[m];
        red[threadIdx.x] = split_sum(a.xp + e * a.dS * a.n_embd + g * kCols + threadIdx.x, a.dS, a.n_embd);
        __syncthreads();
        if (threadIdx.x < 32)
            block_out(red, (const uint16_t*) (blob + a.svh[2]) + g * kCols, a.part + e * a.n_embd + g * kCols);
        __syncthreads();
    }
}
#endif

// ---------------------------------------------------------------- a mixed-precision layer's experts (MixedLayouts)
// Each expert's layout by its class (the class whose VRAM range holds its blob), each part's K picked per block - the
// same arithmetic as the one-layout kernels above for an expert of that K.  K 1-4 (K2 2, 4, 6, 8).
struct KMix {   // (compact: 32 classes in ~1.8 KB of kernel arguments - a blob's offsets fit 32 bits)
    int n;
    unsigned long long lo[kMaxClasses], hi[kMaxClasses];
    unsigned char k2[kMaxClasses][3];
    unsigned tr[kMaxClasses][3], suh[kMaxClasses][3], svh[kMaxClasses][3];
};
static KMix kmix(const MixedLayouts& m) {
    KMix k{};
    k.n = m.n;
    for (int c = 0; c < m.n; ++c) {
        k.lo[c] = m.lo[c];
        k.hi[c] = m.hi[c];
        for (int r = 0; r < 3; ++r) {
            k.k2[c][r] = (unsigned char) m.lay[c].k2[r];
            k.tr[c][r] = (unsigned) m.lay[c].trellis[r];
            k.suh[c][r] = (unsigned) m.lay[c].suh[r];
            k.svh[c][r] = (unsigned) m.lay[c].svh[r];
        }
    }
    return k;
}
__device__ __forceinline__ int mix_cls(const KMix& m, unsigned long long p) {
    for (int c = 0; c < m.n; ++c)
        if (p >= m.lo[c] && p < m.hi[c]) return c;
    return 0;
}
union MixSmem {
    BlockSmem<2> k1;
    BlockSmem<4> k2;
    BlockSmem<6> k3;
    BlockSmem<8> k4;
};
__device__ __forceinline__ float* mix_out(int k2, MixSmem& u) {
    return k2 == 2 ? u.k1.out : k2 == 4 ? u.k2.out : k2 == 6 ? u.k3.out : u.k4.out;
}
// (the token and the window kernels inline it each their own way: their bits agree because the HIP build fuses
// multiply-adds only where the source writes them - CMakeLists.txt, -ffp-contract=on for this file)
template <int cb, class Input>
__device__ __forceinline__ void mix_gemv(int k2, const uint32_t* tr, int ld, int tc0, int k0, int k1, const Input& x,
                                         const uint16_t* suh, int nc, MixSmem& u) {
    switch (k2) {
    case 2: block_gemv<2, cb, Input, 1>(tr, ld, tc0, k0, k1, x, suh, nc, u.k1); break;
    case 4: block_gemv<4, cb, Input, 1>(tr, ld, tc0, k0, k1, x, suh, nc, u.k2); break;
    case 6: block_gemv<6, cb, Input, 1>(tr, ld, tc0, k0, k1, x, suh, nc, u.k3); break;
    default: block_gemv<8, cb, Input, 1>(tr, ld, tc0, k0, k1, x, suh, nc, u.k4); break;
    }
}

// moe_gate_up_kernel, each expert at its class's K
template <int cb>
__global__ void EXL3_BOUNDS(2) moe_gate_up_mix_kernel(const KMoe a, const KMix mx) {
    __shared__ __align__(16) MixSmem sm;
    __shared__ int last;
    const int ei = blockIdx.y, g = blockIdx.x, r = blockIdx.z;
    const unsigned long long ptr = a.plan_ptr[ei];
    if (ptr == 0ull) return;
    if (a.skip != nullptr && *a.skip) return;
    const int c = mix_cls(mx, ptr), k2 = mx.k2[c][r];
    const uint8_t* blob = blob_at(ptr);
    const int warp = threadIdx.x >> 5;
    Xin x;
    x.f = a.x;
    mix_gemv<cb>(k2, (const uint32_t*) (blob + mx.tr[c][r]), a.n_ff / 16, g * 8, 0, a.n_embd, x,
                 (const uint16_t*) (blob + mx.suh[c][r]), 1, sm);
    const size_t row = (size_t) ei * a.n_ff + g * kCols;
    if (warp == 0) block_out(mix_out(k2, sm), (const uint16_t*) (blob + mx.svh[c][r]) + g * kCols, (r == 0 ? a.h : a.u) + row);
    if (!pair_last(a.cnt_gu + ei * (a.n_ff / kCols) + g, last)) return;
    if (threadIdx.x < kCols)
        a.h[row + threadIdx.x] = swiglu(*(volatile const float*) &a.h[row + threadIdx.x],
                                        *(volatile const float*) &a.u[row + threadIdx.x], a.limit);
}

// moe_down_kernel, each expert at its class's K
template <int cb>
__global__ void EXL3_BOUNDS(2) moe_down_mix_kernel(const KMoe a, const KMix mx) {
    __shared__ __align__(16) MixSmem sm;
    __shared__ int last;
    const int ei = blockIdx.y, g = blockIdx.x;
    const unsigned long long ptr = a.plan_ptr[ei];
    const int warp = threadIdx.x >> 5;
    float* part = a.part + (size_t) ei * a.n_embd + g * kCols;
    if (a.skip != nullptr && *a.skip) return;
    if (ptr != 0ull) {
        const int c = mix_cls(mx, ptr), k2 = mx.k2[c][2];
        const uint8_t* blob = blob_at(ptr);
        Xin x;
        x.f = a.h + (size_t) ei * a.n_ff;
        mix_gemv<cb>(k2, (const uint32_t*) (blob + mx.tr[c][2]), a.n_embd / 16, g * 8, 0, a.n_ff, x,
                     (const uint16_t*) (blob + mx.suh[c][2]), 1, sm);
        if (warp == 0) block_out(mix_out(k2, sm), (const uint16_t*) (blob + mx.svh[c][2]) + g * kCols, part);
    } else if (threadIdx.x < kCols) {
        part[threadIdx.x] = 0.0f;
    }
#if defined(EXL3_SEP_DEV)
    return;   // (moe_combine_kernel)
#endif
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0) last = atomicAdd(&a.cnt[g], 1u) == (unsigned) (a.k - 1);
    __syncthreads();
    if (!last) return;
    __threadfence();
    exl3_pdl_trigger();
    if (threadIdx.x < kCols) {
        const int r = g * kCols + threadIdx.x;
        float p[8];
        for (int i = 0; i < a.k; ++i) p[i] = *(volatile const float*) &a.part[(size_t) i * a.n_embd + r];
        a.out[r] = combine(a.plan_w, p, a.k, a.cpu_flag != nullptr && *a.cpu_flag ? a.cpu_part + r : nullptr,
                           a.sh_out != nullptr ? a.sh_out[r] : 0.0f);
    }
    if (threadIdx.x == 0) a.cnt[g] = 0u;
}

// win_gu_kernel / win_down_kernel, each group's expert at its class's K
template <int cb>
__global__ void EXL3_BOUNDS(2) win_gu_mix_kernel(const KWin a, const KMix mx) {
    __shared__ __align__(16) MixSmem sm;
    __shared__ int last;
    const int grp = blockIdx.y, g = blockIdx.x, r = blockIdx.z;
    if (grp >= *a.n_groups) return;
    const unsigned long long ptr = a.grp_ptr[grp];
    const int c = mix_cls(mx, ptr), k2 = mx.k2[c][r];
    const uint8_t* blob = blob_at(ptr);
    const int warp = threadIdx.x >> 5;
    const int m0 = a.grp_start[grp], m1 = a.grp_start[grp + 1];
    float* dst = r == 0 ? a.h : a.u;
    for (int mm = m0; mm < m1; mm += kTok) {
        const int nc = min(kTok, m1 - mm);
        Xin x;
        if (warp < nc) x.f = a.x + (size_t) (a.grp_ent[mm + warp] >> 3) * a.x_stride;
        mix_gemv<cb>(k2, (const uint32_t*) (blob + mx.tr[c][r]), a.n_ff / 16, g * 8, 0, a.n_embd, x,
                     (const uint16_t*) (blob + mx.suh[c][r]), nc, sm);
        if (warp < nc)
            block_out(mix_out(k2, sm) + warp * kCols, (const uint16_t*) (blob + mx.svh[c][r]) + g * kCols,
                      dst + (size_t) a.grp_ent[mm + warp] * a.n_ff + g * kCols);
        __syncthreads();
    }
    if (!pair_last(a.cnt_gu + grp * (a.n_ff / kCols) + g, last)) return;
    if (threadIdx.x < kCols)
        for (int m = m0; m < m1; ++m) {
            const size_t row = (size_t) a.grp_ent[m] * a.n_ff + g * kCols + threadIdx.x;
            a.h[row] = swiglu(*(volatile const float*) &a.h[row], *(volatile const float*) &a.u[row], a.limit);
        }
}
template <int cb>
__global__ void EXL3_BOUNDS(2) win_down_mix_kernel(const KWin a, const KMix mx) {
    __shared__ __align__(16) MixSmem sm;
    const int grp = blockIdx.y, g = blockIdx.x;
    if (grp >= *a.n_groups) return;
    const unsigned long long ptr = a.grp_ptr[grp];
    const int c = mix_cls(mx, ptr), k2 = mx.k2[c][2];
    const uint8_t* blob = blob_at(ptr);
    const int warp = threadIdx.x >> 5;
    const int m0 = a.grp_start[grp], m1 = a.grp_start[grp + 1];
    for (int mm = m0; mm < m1; mm += kTok) {
        const int nc = min(kTok, m1 - mm);
        Xin x;
        if (warp < nc) x.f = a.h + (size_t) a.grp_ent[mm + warp] * a.n_ff;
        mix_gemv<cb>(k2, (const uint32_t*) (blob + mx.tr[c][2]), a.n_embd / 16, g * 8, 0, a.n_ff, x,
                     (const uint16_t*) (blob + mx.suh[c][2]), nc, sm);
        if (warp < nc)
            block_out(mix_out(k2, sm) + warp * kCols, (const uint16_t*) (blob + mx.svh[c][2]) + g * kCols,
                      a.part + (size_t) a.grp_ent[mm + warp] * a.n_embd + g * kCols);
        __syncthreads();
    }
}

__global__ void win_wait_kernel(const unsigned* p, unsigned v) {
    if (threadIdx.x != 0) return;
    while (*(volatile const unsigned*) p != v) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
        __nanosleep(200);
#endif
    }
    __threadfence_system();
}

// ---------------------------------------------------------------- reconstruction
__device__ __forceinline__ uint32_t ld_trellis_u32(const uint32_t* p) {
#if defined(MAYA_USE_HIP)
    return __ldg(p);
#else
    return __ldcs(p);
#endif
}

template <int K2>
constexpr bool kReconShfl =
#if defined(MAYA_USE_HIP)
    (K2 == 8);
#else
    (K2 == 3 || K2 == 5 || K2 == 6 || K2 == 7 || K2 == 8 || K2 == 10 || K2 == 12);
#endif

template <int K2>
__device__ __forceinline__ void recon_load_tile(const uint32_t* __restrict__ p, int lane,
                                                uint32_t (&w)[Words<K2>::R]) {
    constexpr int W = Words<K2>::W, R = Words<K2>::R;
#pragma unroll
    for (int r = 0; r < R; ++r) {
        const int i = lane + 32 * r;
        w[r] = (W % 32 == 0 || i < W) ? ld_trellis_u32(p + i) : 0u;
    }
}

template <int K2, int cb>
__device__ __forceinline__ void recon_decode_shfl(const uint32_t (&w)[Words<K2>::R], int lane, uint32_t (&f)[4]) {
    uint32_t s[8];
    if constexpr (K2 == 8) {
        const uint32_t w_prev = __shfl_sync(0xffffffffu, w[0], (lane + 31) & 31);
        states4(w_prev, w[0], s);
#if !defined(MAYA_USE_HIP)
    } else if constexpr (K2 == 3 || K2 == 5 || K2 == 7) {
        states_half_shfl<K2>(w[0], lane, s);
    } else if constexpr (K2 == 6) {
        states3_shfl(w[0], lane, s);
    } else if constexpr (K2 == 10) {
        states5_shfl(w[0], w[1], lane, s);
    } else if constexpr (K2 == 12) {
        states6_shfl(w[0], w[1], lane, s);
#endif
    }
    decode_states<cb, false>(s, f);
}

__device__ __forceinline__ void load_h16_4(const uint16_t* __restrict__ p, float (&sc)[4]) {
    if (((uintptr_t) p & 7u) == 0u) {
        const uint2 u = *reinterpret_cast<const uint2*>(p);
        const __half2* h2 = reinterpret_cast<const __half2*>(&u);
        const float2 f0 = __half22float2(h2[0]);
        const float2 f1 = __half22float2(h2[1]);
        sc[0] = f0.x; sc[1] = f0.y; sc[2] = f1.x; sc[3] = f1.y;
    } else {
#pragma unroll
        for (int i = 0; i < 4; ++i) sc[i] = h2f(p[i]);
    }
}

// grid (n / 128, k / 128): the 128 x 128 block of W = diag(suh) H W' H diag(svh), written transposed (dst[c][r])
// Bank-conflict-free XOR swizzle on exact 32 KB SMEM (128x128 halves -> fits 3 blocks/SM on Ampere 100 KB SMEM):
//   group = (c >> 2) ^ ((r >> 2) & 15), sub = (c & 3) ^ (((r >> 6) & 1) << 1)
// Pass 1 loads/stores aligned uint2 (half4, 0 conflicts); Pass 2 hits 32 distinct banks across all 32 lanes (0 conflicts).
template <int K2, int cb>
__global__ void EXL3_BOUNDS(3) recon_rows_kernel(const uint32_t* __restrict__ tr, int ld,
                                                 const uint16_t* __restrict__ suh,
                                                 const uint16_t* __restrict__ svh, int k, uint16_t* dst,
                                                 bool bf16) {
    constexpr int W = 4 * K2;
    __shared__ __align__(16) __half tile[kCols * kCols];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int nb = blockIdx.x, kb = blockIdx.y;
    // decode: warp w takes the 16-row slices w (8 tiles each)
    for (int ks = warp; ks < 8; ks += kWarps) {
        const uint32_t* src = tr + ((size_t) (kb * 8 + ks) * ld + nb * 8) * W;
        uint32_t w_cur[Words<K2>::R];
        if constexpr (kReconShfl<K2>) recon_load_tile<K2>(src, lane, w_cur);
        for (int t = 0; t < 8; ++t) {
            uint32_t f[4];
            if constexpr (kReconShfl<K2>) {
                uint32_t w_next[Words<K2>::R];
                if (t + 1 < 8) recon_load_tile<K2>(src + (t + 1) * W, lane, w_next);
                recon_decode_shfl<K2, cb>(w_cur, lane, f);
#pragma unroll
                for (int r = 0; r < Words<K2>::R; ++r) w_cur[r] = w_next[r];
            } else {
                frag8<K2, cb>(src + t * W, lane, f);
            }
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const __half2 h2 = u2h(f[i]);
                const int r = ks * 16 + (lane & 3) * 2 + 8 * (i & 1);
                const int c = t * 16 + (lane >> 2) + 8 * (i >> 1);
                // r is always even, so r and r+1 share (r >> 2) and (r >> 6)
                const int sc = ((((c >> 2) ^ ((r >> 2) & 15)) << 2) | ((c & 3) ^ (((r >> 6) & 1) << 1)));
                tile[r * kCols + sc] = __low2half(h2);
                tile[(r + 1) * kCols + sc] = __high2half(h2);
            }
        }
    }
    __syncthreads();
    // H along the outputs (each row of 128 is one block): aligned uint2 load/store, 0 bank conflicts
    for (int r = warp; r < kCols; r += kWarps) {
        const int gsw = lane ^ ((r >> 2) & 15);
        const int hw = (r >> 6) & 1;
        uint2* tp = reinterpret_cast<uint2*>(&tile[r * kCols + (gsw << 2)]);
        uint2 raw = *tp;
        if (hw) { const uint32_t tmp = raw.x; raw.x = raw.y; raw.y = tmp; }
        const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&raw.x));
        const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&raw.y));
        float v[4] = {f0.x, f0.y, f1.x, f1.y};
        had128(v, lane);
        const __half2 h0 = __floats2half2_rn(v[0], v[1]);
        const __half2 h1 = __floats2half2_rn(v[2], v[3]);
        uint2 out_u;
        if (hw) {
            out_u.x = *reinterpret_cast<const uint32_t*>(&h1);
            out_u.y = *reinterpret_cast<const uint32_t*>(&h0);
        } else {
            out_u.x = *reinterpret_cast<const uint32_t*>(&h0);
            out_u.y = *reinterpret_cast<const uint32_t*>(&h1);
        }
        *tp = out_u;
    }
    __syncthreads();
    // H along the inputs, the scales, the transposed store: 0 bank conflicts across all 32 lanes
    float su[4];
    load_h16_4(suh + kb * kCols + lane * 4, su);
    const int r0 = lane * 4;
    const int grp_xor = lane & 15;
    const int sub_xor = (lane >> 4) << 1;
    for (int c = warp; c < kCols; c += kWarps) {
        const int sc = ((((c >> 2) ^ grp_xor) << 2) | ((c & 3) ^ sub_xor));
        float v[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) v[i] = __half2float(tile[(r0 + i) * kCols + sc]);
        had128(v, lane);
        const float sv = h2f(svh[nb * kCols + c]);
        uint16_t* d = dst + (size_t) (nb * kCols + c) * k + kb * kCols + r0;
        uint16_t out[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float w = v[i] * sv * su[i];
            if (bf16) {
                const uint32_t u = __float_as_uint(w);
                out[i] = (uint16_t) ((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);   // round to nearest even
            } else {
                out[i] = __half_as_ushort(__float2half_rn(w));
            }
        }
        if (((uintptr_t) d & 7u) == 0u) {
            *reinterpret_cast<uint2*>(d) = *reinterpret_cast<const uint2*>(out);
        } else {
#pragma unroll
            for (int i = 0; i < 4; ++i) d[i] = out[i];
        }
    }
}

// grid (n / 128, k / 16): W' row-major, one tile per warp
template <int K2, int cb>
__global__ void __launch_bounds__(kThreads) recon_inner_kernel(const uint32_t* __restrict__ tr, int ld, int n,
                                                               uint16_t* dst) {
    constexpr int W = 4 * K2;
    const int lane = threadIdx.x & 31, t = threadIdx.x >> 5;
    const int tc = blockIdx.x * 8 + t, ks = blockIdx.y;
    float v[8];
    decode8<K2, cb>(tr + ((size_t) ks * ld + tc) * W, lane, v);
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int r = ks * 16 + (lane & 3) * 2 + (j & 1) + 8 * ((j >> 1) & 1);
        const int c = tc * 16 + (lane >> 2) + 8 * (j >> 2);
        dst[(size_t) r * n + c] = __half_as_ushort(__float2half_rn(v[j]));
    }
}

// grid (n / 128, k / 128): W' of the 128 x 128 block, transposed (dst[c][r]) - the decoded values alone.  Each warp
// decodes its slice's 8 tiles into the block's tile (half2 pairs of rows, conflict-free), then writes 256-byte rows.
template <int K2, int cb>
__global__ void __launch_bounds__(kThreads) inner_rows_kernel(const uint32_t* __restrict__ tr, int ld, int k,
                                                              uint16_t* __restrict__ dst) {
    constexpr int W = 4 * K2;
    constexpr int P = kCols + 8;   // a column's 128 rows, padded (halves; 16-byte rows)
    __shared__ __align__(16) __half tile[kCols * P];   // tile[c * P + r]
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, g = lane >> 2, t = lane & 3;
    const int nb = blockIdx.x, kb = blockIdx.y;
    for (int ks = warp; ks < 8; ks += kWarps) {
        const uint32_t* src = tr + ((size_t) (kb * 8 + ks) * ld + nb * 8) * W;
        const int r = ks * 16 + 2 * t;
        uint32_t w_cur[Words<K2>::R];
        if constexpr (kReconShfl<K2>) recon_load_tile<K2>(src, lane, w_cur);
#pragma unroll
        for (int tc = 0; tc < 8; ++tc) {
            uint32_t f[4];
            if constexpr (kReconShfl<K2>) {
                uint32_t w_next[Words<K2>::R];
                if (tc + 1 < 8) recon_load_tile<K2>(src + (tc + 1) * W, lane, w_next);
                recon_decode_shfl<K2, cb>(w_cur, lane, f);
#pragma unroll
                for (int ri = 0; ri < Words<K2>::R; ++ri) w_cur[ri] = w_next[ri];
            } else {
                frag8<K2, cb>(src + tc * W, lane, f);
            }
            const int c = tc * 16 + g;
            *reinterpret_cast<uint32_t*>(&tile[c * P + r]) = f[0];
            *reinterpret_cast<uint32_t*>(&tile[c * P + r + 8]) = f[1];
            *reinterpret_cast<uint32_t*>(&tile[(c + 8) * P + r]) = f[2];
            *reinterpret_cast<uint32_t*>(&tile[(c + 8) * P + r + 8]) = f[3];
        }
    }
    __syncthreads();
    for (int c = warp; c < kCols; c += kWarps)
        *reinterpret_cast<uint2*>(dst + (size_t) (nb * kCols + c) * k + kb * kCols + lane * 4) =
            *reinterpret_cast<const uint2*>(&tile[c * P + lane * 4]);
}

// one warp per 128 values of a row: the rotated FP16 input of an EXL3 matrix (rows_rot_f16) ...
__global__ void __launch_bounds__(kThreads) rows_rot_f16_kernel(const float* __restrict__ x, int ldx,
                                                                const int* __restrict__ idx, int nrows, int ncols,
                                                                const uint16_t* __restrict__ suh, uint16_t* out) {
    const int lane = threadIdx.x & 31, nb = ncols / kCols;
    const int w = blockIdx.x * kWarps + (threadIdx.x >> 5);
    if (w >= nrows * nb) return;
    const int r = w / nb, b = w % nb;
    Xin xin;
    xin.f = x + (size_t) (idx != nullptr ? idx[r] : r) * ldx;
    float v[4], sc[4];
    chunk_load(xin, suh, b * kCols, lane, v, sc);
    chunk_store(v, sc, lane, reinterpret_cast<__half*>(out) + (size_t) r * ncols + b * kCols);
}
__global__ void __launch_bounds__(kThreads) rows_rot_f16_from_f16_kernel(
    const uint16_t* __restrict__ x16, int ldx, int nrows, int ncols, const uint16_t* __restrict__ suh, uint16_t* out) {
    const int lane = threadIdx.x & 31, nb = ncols / kCols;
    const int w = blockIdx.x * kWarps + (threadIdx.x >> 5);
    if (w >= nrows * nb) return;
    const int r = w / nb, b = w % nb;
    XinHalf xin{x16 + (size_t) r * ldx};
    float v[4], sc[4];
    chunk_load(xin, suh, b * kCols, lane, v, sc);
    chunk_store(v, sc, lane, reinterpret_cast<__half*>(out) + (size_t) r * ncols + b * kCols);
}
// ... pair of rotated FP16 inputs (gate + up), reading scattered x[idx[r]] once
__global__ void __launch_bounds__(kThreads) rows_rot_f16_pair_kernel(
    const float* __restrict__ x, int ldx, const int* __restrict__ idx, int nrows, int ncols,
    const uint16_t* __restrict__ suh0, const uint16_t* __restrict__ suh1, uint16_t* __restrict__ out0,
    uint16_t* __restrict__ out1) {
    const int lane = threadIdx.x & 31, nb = ncols / kCols;
    const int w = blockIdx.x * kWarps + (threadIdx.x >> 5);
    if (w >= nrows * nb) return;
    const int r = w / nb, b = w % nb;
    const int base = b * kCols + lane * 4;
    const float* src = x + (size_t) (idx != nullptr ? idx[r] : r) * ldx + base;
    float v0[4], v1[4];
    if (((uintptr_t) src & 15u) == 0u) {
        const float4 f4 = *reinterpret_cast<const float4*>(src);
        v0[0] = v1[0] = f4.x; v0[1] = v1[1] = f4.y; v0[2] = v1[2] = f4.z; v0[3] = v1[3] = f4.w;
    } else {
#pragma unroll
        for (int i = 0; i < 4; ++i) v0[i] = v1[i] = src[i];
    }
    float sc0[4], sc1[4];
    load_h16_4(suh0 + base, sc0);
    load_h16_4(suh1 + base, sc1);
    chunk_store(v0, sc0, lane, reinterpret_cast<__half*>(out0) + (size_t) r * ncols + b * kCols);
    chunk_store(v1, sc1, lane, reinterpret_cast<__half*>(out1) + (size_t) r * ncols + b * kCols);
}
// ... fused rows_rot_out(gate) + rows_rot_out(up) + clamped SwiGLU + rows_rot_f16(down) in one pass
__global__ void __launch_bounds__(kThreads) rows_rot_swiglu_rot_f16_kernel(
    const float* __restrict__ gu, int ldg, int nrows, int nff, const uint16_t* __restrict__ sv_g,
    const uint16_t* __restrict__ sv_u, const uint16_t* __restrict__ su_d, float limit, uint16_t* __restrict__ h16) {
    const int lane = threadIdx.x & 31, nb = nff / kCols;
    const int w = blockIdx.x * kWarps + (threadIdx.x >> 5);
    if (w >= nrows * nb) return;
    const int r = w / nb, b = w % nb;
    const int base = b * kCols + lane * 4;
    const float* pg = gu + (size_t) r * ldg + base;
    const float* pu = gu + (size_t) r * ldg + nff + base;
    float vg[4], vu[4];
    if (((uintptr_t) pg & 15u) == 0u) {
        const float4 fg = *reinterpret_cast<const float4*>(pg);
        vg[0] = fg.x; vg[1] = fg.y; vg[2] = fg.z; vg[3] = fg.w;
    } else {
#pragma unroll
        for (int i = 0; i < 4; ++i) vg[i] = pg[i];
    }
    if (((uintptr_t) pu & 15u) == 0u) {
        const float4 fu = *reinterpret_cast<const float4*>(pu);
        vu[0] = fu.x; vu[1] = fu.y; vu[2] = fu.z; vu[3] = fu.w;
    } else {
#pragma unroll
        for (int i = 0; i < 4; ++i) vu[i] = pu[i];
    }
    had128(vg, lane);
    had128(vu, lane);
    float svg[4], svu[4], sud[4];
    load_h16_4(sv_g + base, svg);
    load_h16_4(sv_u + base, svu);
    load_h16_4(su_d + base, sud);
    float h[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float g = fminf(__fmul_rn(vg[i], svg[i]), limit);
        const float u = fminf(fmaxf(__fmul_rn(vu[i], svu[i]), -limit), limit);
        h[i] = (g / (1.0f + expf(-g))) * u;
    }
    chunk_store(h, sud, lane, reinterpret_cast<__half*>(h16) + (size_t) r * nff + b * kCols);
}
__global__ void __launch_bounds__(kThreads) rows_rot_swiglu_rot_f16_from_f16_kernel(
    const uint16_t* __restrict__ gu16, int ldg, int nrows, int nff, const uint16_t* __restrict__ sv_g,
    const uint16_t* __restrict__ sv_u, const uint16_t* __restrict__ su_d, float limit, uint16_t* __restrict__ h16) {
    const int lane = threadIdx.x & 31, nb = nff / kCols;
    const int w = blockIdx.x * kWarps + (threadIdx.x >> 5);
    if (w >= nrows * nb) return;
    const int r = w / nb, b = w % nb;
    const int base = b * kCols + lane * 4;
    float vg[4], vu[4];
    load_h16_4(gu16 + (size_t) r * ldg + base, vg);
    load_h16_4(gu16 + (size_t) r * ldg + nff + base, vu);
    had128(vg, lane);
    had128(vu, lane);
    float svg[4], svu[4], sud[4];
    load_h16_4(sv_g + base, svg);
    load_h16_4(sv_u + base, svu);
    load_h16_4(su_d + base, sud);
    float h[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float g = fminf(__fmul_rn(vg[i], svg[i]), limit);
        const float u = fminf(fmaxf(__fmul_rn(vu[i], svu[i]), -limit), limit);
        h[i] = (g / (1.0f + expf(-g))) * u;
    }
    chunk_store(h, sud, lane, reinterpret_cast<__half*>(h16) + (size_t) r * nff + b * kCols);
}
__global__ void __launch_bounds__(kThreads) rows_rot_swiglu_rot_f16_2buf_kernel(
    const uint16_t* g16, const uint16_t* __restrict__ u16, int nrows, int nff, const uint16_t* __restrict__ sv_g,
    const uint16_t* __restrict__ sv_u, const uint16_t* __restrict__ su_d, float limit, uint16_t* h16) {
    const int lane = threadIdx.x & 31, nb = nff / kCols;
    const int w = blockIdx.x * kWarps + (threadIdx.x >> 5);
    if (w >= nrows * nb) return;
    const int r = w / nb, b = w % nb;
    const int base = b * kCols + lane * 4;
    float vg[4], vu[4];
    load_h16_4(g16 + (size_t) r * nff + base, vg);
    load_h16_4(u16 + (size_t) r * nff + base, vu);
    had128(vg, lane);
    had128(vu, lane);
    float svg[4], svu[4], sud[4];
    load_h16_4(sv_g + base, svg);
    load_h16_4(sv_u + base, svu);
    load_h16_4(su_d + base, sud);
    float h[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float g = fminf(__fmul_rn(vg[i], svg[i]), limit);
        const float u = fminf(fmaxf(__fmul_rn(vu[i], svu[i]), -limit), limit);
        h[i] = (g / (1.0f + expf(-g))) * u;
    }
    chunk_store(h, sud, lane, reinterpret_cast<__half*>(h16) + (size_t) r * nff + b * kCols);
}
// ... and its output rotation in place (block_out's arithmetic)
__global__ void __launch_bounds__(kThreads) rows_rot_out_kernel(float* y, int ldy, int nrows, int ncols,
                                                                const uint16_t* __restrict__ svh) {
    const int lane = threadIdx.x & 31, nb = ncols / kCols;
    const int w = blockIdx.x * kWarps + (threadIdx.x >> 5);
    if (w >= nrows * nb) return;
    const int r = w / nb, b = w % nb;
    const int base = b * kCols + lane * 4;
    float* p = y + (size_t) r * ldy + base;
    float v[4], sv[4];
    if (((uintptr_t) p & 15u) == 0u) {
        const float4 f4 = *reinterpret_cast<const float4*>(p);
        v[0] = f4.x; v[1] = f4.y; v[2] = f4.z; v[3] = f4.w;
    } else {
#pragma unroll
        for (int i = 0; i < 4; ++i) v[i] = p[i];
    }
    had128(v, lane);
    load_h16_4(svh + base, sv);
    if (((uintptr_t) p & 15u) == 0u) {
        *reinterpret_cast<float4*>(p) = make_float4(__fmul_rn(v[0], sv[0]), __fmul_rn(v[1], sv[1]),
                                                    __fmul_rn(v[2], sv[2]), __fmul_rn(v[3], sv[3]));
    } else {
#pragma unroll
        for (int i = 0; i < 4; ++i) p[i] = __fmul_rn(v[i], sv[i]);
    }
}


__global__ void __launch_bounds__(kThreads) rows_rot_out_f16_to_f32_kernel(
    const uint16_t* __restrict__ y16, int ld16, float* __restrict__ y, int ldy, int nrows, int ncols,
    const uint16_t* __restrict__ svh) {
    const int lane = threadIdx.x & 31, nb = ncols / kCols;
    const int w = blockIdx.x * kWarps + (threadIdx.x >> 5);
    if (w >= nrows * nb) return;
    const int r = w / nb, b = w % nb;
    const int base = b * kCols + lane * 4;
    const uint16_t* sp = y16 + (size_t) r * ld16 + base;
    float* dp = y + (size_t) r * ldy + base;
    float v[4], sv[4];
    load_h16_4(sp, v);
    had128(v, lane);
    load_h16_4(svh + base, sv);
    if (((uintptr_t) dp & 15u) == 0u) {
        *reinterpret_cast<float4*>(dp) = make_float4(__fmul_rn(v[0], sv[0]), __fmul_rn(v[1], sv[1]),
                                                     __fmul_rn(v[2], sv[2]), __fmul_rn(v[3], sv[3]));
    } else {
#pragma unroll
        for (int i = 0; i < 4; ++i) dp[i] = __fmul_rn(v[i], sv[i]);
    }
}

__global__ void rows_f16_kernel(const float* __restrict__ x, int ldx, const int* __restrict__ idx, int ncols,
                                uint16_t* __restrict__ out) {
    const int r = blockIdx.y;
    const float* src = x + (size_t) (idx != nullptr ? idx[r] : r) * ldx;
    uint16_t* dst = out + (size_t) r * ncols;
    for (int c = blockIdx.x * blockDim.x + threadIdx.x; c < ncols; c += gridDim.x * blockDim.x)
        dst[c] = __half_as_ushort(__float2half_rn(src[c]));
}

// ---------------------------------------------------------------- the prompt path's tensor-core GEMMs (sm_80+)
// A block: BM rows x 128 outputs (one output rotation block).  Per 128 inputs the block's rows are scaled by suh,
// rotated and stored FP16 in shared memory (the A operands); per 16-row slice each warp decodes its 16 x 16 tile
// straight into mma.m16n8k16's B fragments - a lane's 8 steps ARE the fragment order (steps 0,1 / 2,3 rows 2t+{0,1} /
// 2t+8+{0,1} of column g, steps 4..7 the same of column g + 8) - and multiplies every m-tile of the block with them.
// The output rotation and svh run on the F32 tile in shared memory.
#if !defined(MAYA_USE_HIP)
namespace tc {

constexpr int BM = 32, AP = 136;   // default rows a block, the A rows' pitch (halves)

__device__ __forceinline__ void mma16816(float* c, const uint32_t* a, uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                 "{%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#endif
}
// the lane's 4 B registers of tile t (words staged in st): b[0..1] columns 0..7, b[2..3] columns 8..15
template <int K2, int cb>
__device__ __forceinline__ void tile_frags(const uint32_t* st, int lane, uint32_t* b) {
    uint32_t f[4];
    frag8<K2, cb>(st, lane, f);
#pragma unroll
    for (int i = 0; i < 4; ++i) b[i] = f[i];
}

// K2 <= 8 (W = 4 * K2 <= 32 words/tile): decode one pre-fetched trellis word per lane via warp shuffle (zero SMEM stage)
template <int K2, int cb>
__device__ __forceinline__ void decode_shfl_word(uint32_t w_me, int lane, uint32_t* b) {
    uint32_t s[8];
    if constexpr (K2 == 8) {
        const uint32_t w_prev = __shfl_sync(0xffffffffu, w_me, (lane + 31) & 31);
        states4(w_prev, w_me, s);
    } else if constexpr (K2 == 6) {
        states3_shfl(w_me, lane, s);
    } else if constexpr (K2 == 2 || K2 == 4) {
        constexpr int K = K2 / 2, NW = 8 * K, per = 32 / (8 * K);
        const int i1 = lane / per, i0 = (i1 + NW - 1) % NW;
        const uint32_t w1 = __shfl_sync(0xffffffffu, w_me, i1);
        const uint32_t w0 = __shfl_sync(0xffffffffu, w_me, i0);
        const uint32_t bw = fsh32(w1, w0, (per - 1 - lane % per) * 8 * K);
#pragma unroll
        for (int j = 0; j < 8; ++j) s[j] = bw >> ((7 - j) * K);
    } else {   // half-integer K2 == 3, 5, 7 (mul1)
        constexpr int KA = K2 / 2, NW = 4 * K2, span = 18 + 3 * KA;
        const int e7 = (lane * 4 + 4) * K2 + 128 * K2;
#pragma unroll
        for (int g = 0; g < 2; ++g) {
            const int e = e7 - (1 - g) * 2 * K2;
            const int hi = (e - 1) >> 5, lo = (e - span) >> 5, sh = ((hi + 1) << 5) - e;
            const uint32_t whi = __shfl_sync(0xffffffffu, w_me, hi % NW);
            const uint32_t wlo = __shfl_sync(0xffffffffu, w_me, lo % NW);
            const uint32_t x = fsh32(whi, wlo, sh);
            s[4 * g + 3] = x;
            s[4 * g + 2] = x >> (KA + 1);
            s[4 * g + 1] = x >> (2 * KA + 1);
            s[4 * g + 0] = x >> (3 * KA + 2);
        }
    }
    uint32_t f[4];
    decode_states<cb, false>(s, f);
#pragma unroll
    for (int i = 0; i < 4; ++i) b[i] = f[i];
}

__device__ __forceinline__ void load_suh4(const uint16_t* __restrict__ suhp, float (&sc)[4]) {
    if (((uintptr_t) suhp & 7u) == 0u) {
        const uint2 u = __ldg(reinterpret_cast<const uint2*>(suhp));
        const __half2* h2 = reinterpret_cast<const __half2*>(&u);
        const float2 f0 = __half22float2(h2[0]);
        const float2 f1 = __half22float2(h2[1]);
        sc[0] = f0.x; sc[1] = f0.y; sc[2] = f1.x; sc[3] = f1.y;
    } else {
#pragma unroll
        for (int i = 0; i < 4; ++i) sc[i] = h2f(__ldg(suhp + i));
    }
}

__device__ __forceinline__ void load_x4(const float* __restrict__ xf, const int* __restrict__ idx,
                                        const __half* __restrict__ xh, int ldx, int r, int c, float (&v)[4]) {
    if (xf != nullptr) {
        const float* src = xf + (size_t) __ldg(idx + r) * ldx + c;
        if (((uintptr_t) src & 15u) == 0u) {
            const float4 f4 = __ldg(reinterpret_cast<const float4*>(src));
            v[0] = f4.x; v[1] = f4.y; v[2] = f4.z; v[3] = f4.w;
        } else {
#pragma unroll
            for (int i = 0; i < 4; ++i) v[i] = __ldg(src + i);
        }
    } else {
        const __half* src = xh + (size_t) r * ldx + c;
        if (((uintptr_t) src & 7u) == 0u) {
            const uint2 u = __ldg(reinterpret_cast<const uint2*>(src));
            const __half2* h2 = reinterpret_cast<const __half2*>(&u);
            const float2 f0 = __half22float2(h2[0]);
            const float2 f1 = __half22float2(h2[1]);
            v[0] = f0.x; v[1] = f0.y; v[2] = f1.x; v[3] = f1.y;
        } else {
#pragma unroll
            for (int i = 0; i < 4; ++i) v[i] = __half2float(__ldg(src + i));
        }
    }
}

#if !defined(MAYA_USE_HIP) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
__device__ __forceinline__ void ld256_nc_u32(const void* p, uint4& lo, uint4& hi) {
    asm volatile("ld.global.v8.u32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];\n"
                 : "=r"(lo.x), "=r"(lo.y), "=r"(lo.z), "=r"(lo.w),
                   "=r"(hi.x), "=r"(hi.y), "=r"(hi.z), "=r"(hi.w)
                 : "l"(p));
}
#endif

// A[r][j] = FP16(H(x_r * suh)[j]), j < 128, for the block's rows (zero past nrows).  x_r: F32 row idx[r] of xf (ldx)
// when xf is given, else FP16 row r of xh (ldx).  Every warp, BM / 8 rows each.
template <int BM_T>
__device__ __forceinline__ void load_a(const float* __restrict__ xf, const int* __restrict__ idx,
                                       const __half* __restrict__ xh, int ldx, int r0, int nrows, int k0,
                                       const uint16_t* __restrict__ suh, __half* A) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int c = k0 + lane * 4;
    float sc[4];
    load_suh4(suh + c, sc);
    for (int rr = warp; rr < BM_T; rr += kWarps) {
        float v[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        const int r = r0 + rr;
        if (rr < nrows) {
            load_x4(xf, idx, xh, ldx, r, c, v);
#pragma unroll
            for (int i = 0; i < 4; ++i) v[i] *= sc[i];
            had128(v, lane);
        }
        __half2 h2[2] = {__floats2half2_rn(v[0], v[1]), __floats2half2_rn(v[2], v[3])};
        *reinterpret_cast<uint2*>(&A[rr * AP + lane * 4]) = *reinterpret_cast<const uint2*>(h2);
    }
}

// Fused gate + up A-tile load: reads each scattered activation row once and rotates with both suh0 and suh1.
template <int BM_T>
__device__ __forceinline__ void load_a_pair(const float* __restrict__ xf, const int* __restrict__ idx,
                                            const __half* __restrict__ xh, int ldx, int r0, int nrows, int k0,
                                            const uint16_t* __restrict__ suh0, const uint16_t* __restrict__ suh1,
                                            __half* A0, __half* A1) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int c = k0 + lane * 4;
    float sc0[4], sc1[4];
    load_suh4(suh0 + c, sc0);
    load_suh4(suh1 + c, sc1);
    for (int rr = warp; rr < BM_T; rr += kWarps) {
        float v0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float v1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        const int r = r0 + rr;
        if (rr < nrows) {
            float x[4];
            load_x4(xf, idx, xh, ldx, r, c, x);
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                v0[i] = x[i] * sc0[i];
                v1[i] = x[i] * sc1[i];
            }
            had128(v0, lane);
            had128(v1, lane);
        }
        __half2 h0[2] = {__floats2half2_rn(v0[0], v0[1]), __floats2half2_rn(v0[2], v0[3])};
        *reinterpret_cast<uint2*>(&A0[rr * AP + lane * 4]) = *reinterpret_cast<const uint2*>(h0);
        __half2 h1[2] = {__floats2half2_rn(v1[0], v1[1]), __floats2half2_rn(v1[2], v1[3])};
        *reinterpret_cast<uint2*>(&A1[rr * AP + lane * 4]) = *reinterpret_cast<const uint2*>(h1);
    }
}

// the m-tile's A registers for the 16-column slice s of A
__device__ __forceinline__ void a_frags(const __half* A, int mt, int s, int lane, uint32_t* a) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const __half* p = A + (mt * 16 + (lane & 15)) * AP + s * 16 + ((lane >> 4) << 3);
    const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(p));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(a[0]), "=r"(a[1]), "=r"(a[2]), "=r"(a[3])
                 : "r"(addr));
#else
    const int g = lane >> 2, t = lane & 3;
    const __half* p = A + (mt * 16 + g) * AP + s * 16 + 2 * t;
    a[0] = *reinterpret_cast<const uint32_t*>(p);
    a[1] = *reinterpret_cast<const uint32_t*>(p + 8 * AP);
    a[2] = *reinterpret_cast<const uint32_t*>(p + 8);
    a[3] = *reinterpret_cast<const uint32_t*>(p + 8 * AP + 8);
#endif
}

// acc (this warp's 16 columns of the block's BM_T rows) -> T[BM_T][128] F32
template <int MT_T>
__device__ __forceinline__ void store_acc(const float (&acc)[MT_T][2][4], float* T) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, g = lane >> 2, t = lane & 3;
#pragma unroll
    for (int mt = 0; mt < MT_T; ++mt)
#pragma unroll
        for (int ns = 0; ns < 2; ++ns) {
            const int c = warp * 16 + ns * 8 + 2 * t, r = mt * 16 + g;
            *reinterpret_cast<float2*>(&T[r * 128 + c]) = make_float2(acc[mt][ns][0], acc[mt][ns][1]);
            *reinterpret_cast<float2*>(&T[(r + 8) * 128 + c]) = make_float2(acc[mt][ns][2], acc[mt][ns][3]);
        }
}

struct GArgs {
    const uint8_t* wbase;     // expert e's blob at wbase + e * stride (dense: 0, the offsets are pointers)
    size_t stride;
    size_t tr[3], suh[3], svh[3];
    int ld[3];                // tiles per 16-row slice of each matrix
    const int* bounds;        // device: expert e's rows [bounds[e], bounds[e + 1]) (null: one matrix, rows [0, m))
    int row0, m;              // local row of a sorted row: bounds[e] - row0 + r
    int k, n;                 // of the matrix (gate/up: n_embd, n_ff)
    const float* xf;          // F32 input rows by index (idx[local row]) ...
    const int* idx;
    const __half* xh;         // ... or FP16 rows by local row
    int ldx;
    float* y;                 // F32 output rows (ldy), y = beta y + out ...
    int ldy;
    float beta;
    __half* h;                // ... or (gate/up) the swiglu as FP16 rows (ldh)
    int ldh;
    float limit;
    const int* acc_tok;       // optional fused MoE down atomicAdd target token & weight (indexed by local row)
    const float* acc_w;
    int pre_rot_down;         // 1: set_gate_up pre-rotates h16 with suh[2] + had128; set_down loads raw uint4s
};

// one matrix: y = beta y + H(H(x * suh) W') * svh.  grid (row blocks, n / 128, experts)
template <int K2, int cb, int BM_T = BM, bool kPreRot = false, bool kSwizzle = false>
__global__ void __launch_bounds__(kThreads, 2) gemm_kernel(const GArgs a) {
    constexpr int MT_T = BM_T / 16;
    constexpr int W = 4 * K2;
    constexpr bool kShfl = (K2 <= 8);
    constexpr int kStageWords = kShfl ? 1 : 64;
    __shared__ __align__(16) unsigned char sm[BM_T * 128 * 4];   // A (BM_T x AP halves), then the F32 tile
    __shared__ uint32_t stage[kWarps][kStageWords];
    __half* A = reinterpret_cast<__half*>(sm);
    float* T = reinterpret_cast<float*>(sm);
    const int e = blockIdx.z;
    const int g = kSwizzle ? blockIdx.x : blockIdx.y;
    const int rb = kSwizzle ? blockIdx.y : blockIdx.x;
    const int e0 = a.bounds != nullptr ? a.bounds[e] - a.row0 : 0;
    const int ne = a.bounds != nullptr ? a.bounds[e + 1] - a.bounds[e] : a.m;
    const int r0 = e0 + rb * BM_T, nrows = min(BM_T, ne - rb * BM_T);
    if (nrows <= 0) return;
    const uint8_t* blob = a.wbase + (size_t) e * a.stride;
    const uint32_t* tr = (const uint32_t*) (blob + a.tr[0]);
    const uint16_t* suh = (const uint16_t*) (blob + a.suh[0]);
    const uint16_t* svh = (const uint16_t*) (blob + a.svh[0]);
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const size_t s_step = (size_t) a.ld[0] * W;
    const uint32_t* tr_lane = tr + (size_t) (g * 8 + warp) * W + lane;
    const int ks_end = a.k / 16;
    uint32_t w_cur = 0u;
    if constexpr (kShfl) {
        if (ks_end > 0 && (W == 32 || lane < W)) w_cur = __ldg(tr_lane);
    }
    float acc[MT_T][2][4] = {};
    for (int k0 = 0; k0 < a.k; k0 += 128) {
        __syncthreads();
        if constexpr (kPreRot) {
#if !defined(MAYA_USE_HIP) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
            if (((uintptr_t) a.xh & 31u) == 0u && (a.ldx & 15) == 0) {
                const int r_in = threadIdx.x >> 3, c16 = (threadIdx.x & 7) * 16;
#pragma unroll
                for (int rr = r_in; rr < BM_T; rr += 32) {
                    uint4 lo = make_uint4(0u, 0u, 0u, 0u), hi = make_uint4(0u, 0u, 0u, 0u);
                    if (rr < nrows) ld256_nc_u32(a.xh + (size_t) (r0 + rr) * a.ldx + k0 + c16, lo, hi);
                    *reinterpret_cast<uint4*>(A + rr * AP + c16) = lo;
                    *reinterpret_cast<uint4*>(A + rr * AP + c16 + 8) = hi;
                }
            } else
#endif
            {
                const int r_in = threadIdx.x >> 4, c8 = (threadIdx.x & 15) * 8;
#pragma unroll
                for (int rr = r_in; rr < BM_T; rr += 16) {
                    const uint4 v = (rr < nrows)
                                        ? __ldg(reinterpret_cast<const uint4*>(a.xh + (size_t) (r0 + rr) * a.ldx + k0 + c8))
                                        : make_uint4(0u, 0u, 0u, 0u);
                    *reinterpret_cast<uint4*>(A + rr * AP + c8) = v;
                }
            }
        } else {
            load_a<BM_T>(a.xf, a.idx, a.xh, a.ldx, r0, nrows, k0, suh, A);
        }
        __syncthreads();
#pragma unroll 1
        for (int s = 0; s < 8; ++s) {
            const int ks = k0 / 16 + s;
            uint32_t b[4];
            if constexpr (kShfl) {
                const int ks_next = ks + 1;
                const uint32_t w_next =
                    (ks_next < ks_end && (W == 32 || lane < W)) ? __ldg(tr_lane + (size_t) ks_next * s_step) : 0u;
                decode_shfl_word<K2, cb>(w_cur, lane, b);
#pragma unroll
                for (int mt = 0; mt < MT_T; ++mt) {
                    uint32_t af[4];
                    a_frags(A, mt, s, lane, af);
                    mma16816(acc[mt][0], af, b[0], b[1]);
                    mma16816(acc[mt][1], af, b[2], b[3]);
                }
                w_cur = w_next;
            } else {
                const uint32_t* src = tr + ((size_t) ks * a.ld[0] + g * 8 + warp) * W;
                __syncwarp();
                for (int i = lane; i < W; i += 32) stage[warp][i] = src[i];
                __syncwarp();
                tile_frags<K2, cb>(stage[warp], lane, b);
#pragma unroll
                for (int mt = 0; mt < MT_T; ++mt) {
                    uint32_t af[4];
                    a_frags(A, mt, s, lane, af);
                    mma16816(acc[mt][0], af, b[0], b[1]);
                    mma16816(acc[mt][1], af, b[2], b[3]);
                }
            }
        }
    }
    __syncthreads();
    store_acc<MT_T>(acc, T);
    __syncthreads();
    float sv[4];
    load_suh4(svh + g * 128 + lane * 4, sv);
    for (int rr = warp; rr < nrows; rr += kWarps) {
        const float4 f4 = *reinterpret_cast<const float4*>(&T[rr * 128 + lane * 4]);
        float v[4] = {f4.x, f4.y, f4.z, f4.w};
        had128(v, lane);
        if (a.acc_tok != nullptr) {
            const int tok = a.acc_tok[r0 + rr];
            const float w = a.acc_w[r0 + rr];
            float* yr = a.y + (size_t) tok * a.ldy + g * 128 + lane * 4;
#pragma unroll
            for (int i = 0; i < 4; ++i) atomicAdd(yr + i, w * (v[i] * sv[i]));
        } else {
            float* yr = a.y + (size_t) (r0 + rr) * a.ldy + g * 128 + lane * 4;
            if (a.beta == 0.0f && ((uintptr_t) yr & 15u) == 0u) {
                *reinterpret_cast<float4*>(yr) = make_float4(v[0] * sv[0], v[1] * sv[1], v[2] * sv[2], v[3] * sv[3]);
            } else {
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const float o = v[i] * sv[i];
                    yr[i] = a.beta != 0.0f ? a.beta * yr[i] + o : o;
                }
            }
        }
    }
}

// gate and up (matrices 0 and 1) over the same rows, the clamped swiglu, FP16 h.  grid (row blocks, n / 128, experts)
// or swizzled (n / 128, row blocks, experts) when kSwizzle == true (keeps c.x hot in L2 across g = 0..3).
template <int K2, int cb, int BM_T = BM, bool kSwizzle = false>
__global__ void __launch_bounds__(kThreads, BM_T <= 48 ? 2 : 1) gate_up_kernel(const GArgs a) {
    constexpr int MT_T = BM_T / 16;
    constexpr int R_PER_W = BM_T / kWarps;
    constexpr int W = 4 * K2;
    constexpr bool kShfl = (K2 <= 8);
    constexpr int kStageWords = kShfl ? 1 : 64;
    constexpr size_t kASize = (size_t) 2 * BM_T * AP * sizeof(__half);
    constexpr size_t kTSize = (size_t) BM_T * 128 * sizeof(float);
    constexpr size_t kSmBytes = kASize > kTSize ? kASize : kTSize;
    __shared__ __align__(16) unsigned char sm[kSmBytes];   // A_g, A_u, then sequential F32 T
    __shared__ uint32_t stage[kWarps][kStageWords];
    __half* A[2] = {reinterpret_cast<__half*>(sm), reinterpret_cast<__half*>(sm) + BM_T * AP};
    float* T = reinterpret_cast<float*>(sm);
    const int e = blockIdx.z;
    const int g = kSwizzle ? blockIdx.x : blockIdx.y;
    const int rb = kSwizzle ? blockIdx.y : blockIdx.x;
    const int e0 = a.bounds[e] - a.row0, ne = a.bounds[e + 1] - a.bounds[e];
    const int r0 = e0 + rb * BM_T, nrows = min(BM_T, ne - rb * BM_T);
    if (nrows <= 0) return;
    const uint8_t* blob = a.wbase + (size_t) e * a.stride;
    const uint16_t* suh0 = (const uint16_t*) (blob + a.suh[0]);
    const uint16_t* suh1 = (const uint16_t*) (blob + a.suh[1]);
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const size_t s_step0 = (size_t) a.ld[0] * W;
    const size_t s_step1 = (size_t) a.ld[1] * W;
    const uint32_t* tr0_lane = (const uint32_t*) (blob + a.tr[0]) + (size_t) (g * 8 + warp) * W + lane;
    const uint32_t* tr1_lane = (const uint32_t*) (blob + a.tr[1]) + (size_t) (g * 8 + warp) * W + lane;
    const int ks_end = a.k / 16;
    uint32_t w0_cur = 0u, w1_cur = 0u;
    if constexpr (kShfl) {
        if (ks_end > 0 && (W == 32 || lane < W)) {
            w0_cur = __ldg(tr0_lane);
            w1_cur = __ldg(tr1_lane);
        }
    }
    int tok_r[R_PER_W];
#pragma unroll
    for (int ri = 0; ri < R_PER_W; ++ri) {
        const int rr = warp + ri * kWarps;
        tok_r[ri] = (rr < nrows && a.xf != nullptr) ? a.idx[r0 + rr] : 0;
    }
    float acc[2][MT_T][2][4] = {};
    for (int k0 = 0; k0 < a.k; k0 += 128) {
        __syncthreads();
        const int c = k0 + lane * 4;
        float sc0[4], sc1[4];
        load_suh4(suh0 + c, sc0);
        load_suh4(suh1 + c, sc1);
        float xbuf[R_PER_W][4];
#pragma unroll
        for (int ri = 0; ri < R_PER_W; ++ri) {
            const int rr = warp + ri * kWarps;
            if (rr < nrows) {
                if (a.xf != nullptr) {
                    const float* src = a.xf + (size_t) tok_r[ri] * a.ldx + c;
                    if (((uintptr_t) src & 15u) == 0u) {
                        const float4 f4 = __ldg(reinterpret_cast<const float4*>(src));
                        xbuf[ri][0] = f4.x; xbuf[ri][1] = f4.y; xbuf[ri][2] = f4.z; xbuf[ri][3] = f4.w;
                    } else {
#pragma unroll
                        for (int i = 0; i < 4; ++i) xbuf[ri][i] = src[i];
                    }
                } else {
                    load_x4(nullptr, nullptr, a.xh, a.ldx, r0 + rr, c, xbuf[ri]);
                }
            }
        }
#pragma unroll
        for (int ri = 0; ri < R_PER_W; ++ri) {
            const int rr = warp + ri * kWarps;
            float v0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            float v1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            if (rr < nrows) {
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    v0[i] = xbuf[ri][i] * sc0[i];
                    v1[i] = xbuf[ri][i] * sc1[i];
                }
                had128(v0, lane);
                had128(v1, lane);
            }
            __half2 h0[2] = {__floats2half2_rn(v0[0], v0[1]), __floats2half2_rn(v0[2], v0[3])};
            *reinterpret_cast<uint2*>(&A[0][rr * AP + lane * 4]) = *reinterpret_cast<const uint2*>(h0);
            __half2 h1[2] = {__floats2half2_rn(v1[0], v1[1]), __floats2half2_rn(v1[2], v1[3])};
            *reinterpret_cast<uint2*>(&A[1][rr * AP + lane * 4]) = *reinterpret_cast<const uint2*>(h1);
        }
        __syncthreads();
#pragma unroll 1
        for (int s = 0; s < 8; ++s) {
            const int ks = k0 / 16 + s;
            if constexpr (kShfl) {
                const int ks_next = ks + 1;
                const uint32_t w0_next =
                    (ks_next < ks_end && (W == 32 || lane < W)) ? __ldg(tr0_lane + (size_t) ks_next * s_step0) : 0u;
                const uint32_t w1_next =
                    (ks_next < ks_end && (W == 32 || lane < W)) ? __ldg(tr1_lane + (size_t) ks_next * s_step1) : 0u;
                uint32_t b0[4];
                decode_shfl_word<K2, cb>(w0_cur, lane, b0);
#pragma unroll
                for (int mt = 0; mt < MT_T; ++mt) {
                    uint32_t af[4];
                    a_frags(A[0], mt, s, lane, af);
                    mma16816(acc[0][mt][0], af, b0[0], b0[1]);
                    mma16816(acc[0][mt][1], af, b0[2], b0[3]);
                }
                uint32_t b1[4];
                decode_shfl_word<K2, cb>(w1_cur, lane, b1);
#pragma unroll
                for (int mt = 0; mt < MT_T; ++mt) {
                    uint32_t af[4];
                    a_frags(A[1], mt, s, lane, af);
                    mma16816(acc[1][mt][0], af, b1[0], b1[1]);
                    mma16816(acc[1][mt][1], af, b1[2], b1[3]);
                }
                w0_cur = w0_next;
                w1_cur = w1_next;
            } else {
#pragma unroll
                for (int m = 0; m < 2; ++m) {
                    const uint32_t* src = (const uint32_t*) (blob + a.tr[m]) + ((size_t) ks * a.ld[m] + g * 8 + warp) * W;
                    uint32_t b[4];
                    __syncwarp();
                    for (int i = lane; i < W; i += 32) stage[warp][i] = src[i];
                    __syncwarp();
                    tile_frags<K2, cb>(stage[warp], lane, b);
#pragma unroll
                    for (int mt = 0; mt < MT_T; ++mt) {
                        uint32_t af[4];
                        a_frags(A[m], mt, s, lane, af);
                        mma16816(acc[m][mt][0], af, b[0], b[1]);
                        mma16816(acc[m][mt][1], af, b[2], b[3]);
                    }
                }
            }
        }
    }
    const uint16_t* svg = (const uint16_t*) (a.wbase + (size_t) e * a.stride + a.svh[0]) + g * 128;
    const uint16_t* svu = (const uint16_t*) (a.wbase + (size_t) e * a.stride + a.svh[1]) + g * 128;
    float sv_g[4], sv_u[4], su_d[4];
    load_suh4(svg + lane * 4, sv_g);
    load_suh4(svu + lane * 4, sv_u);
    if (a.pre_rot_down) {
        const uint16_t* sud = (const uint16_t*) (a.wbase + (size_t) e * a.stride + a.suh[2]) + g * 128;
        load_suh4(sud + lane * 4, su_d);
    }
    float gv_reg[BM_T / kWarps][4];
    __syncthreads();
    store_acc<MT_T>(acc[0], T);
    __syncthreads();
#pragma unroll
    for (int ri = 0; ri < BM_T / kWarps; ++ri) {
        const int rr = warp + ri * kWarps;
        if (rr < nrows) {
            const float4 f4 = *reinterpret_cast<const float4*>(&T[rr * 128 + lane * 4]);
            float vg[4] = {f4.x, f4.y, f4.z, f4.w};
            had128(vg, lane);
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                float gv = vg[i] * sv_g[i];
                if (a.limit > 0.0f) gv = fminf(gv, a.limit);
                gv_reg[ri][i] = gv / (1.0f + expf(-gv));
            }
        }
    }
    __syncthreads();
    store_acc<MT_T>(acc[1], T);
    __syncthreads();
#pragma unroll
    for (int ri = 0; ri < BM_T / kWarps; ++ri) {
        const int rr = warp + ri * kWarps;
        if (rr < nrows) {
            const float4 f4 = *reinterpret_cast<const float4*>(&T[rr * 128 + lane * 4]);
            float vu[4] = {f4.x, f4.y, f4.z, f4.w};
            had128(vu, lane);
            __half* hr = a.h + (size_t) (r0 + rr) * a.ldh + g * 128 + lane * 4;
            float out[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                float uv = vu[i] * sv_u[i];
                if (a.limit > 0.0f) uv = fminf(fmaxf(uv, -a.limit), a.limit);
                out[i] = gv_reg[ri][i] * uv;
            }
            if (a.pre_rot_down) {
                // Bit-exact match with FP16 h16 intermediate + down's load_a(suh[2], had128) performed once instead of D/128 times.
                const __half2 t0 = __floats2half2_rn(out[0], out[1]), t1 = __floats2half2_rn(out[2], out[3]);
                const float2 f0 = __half22float2(t0), f1 = __half22float2(t1);
                out[0] = f0.x * su_d[0]; out[1] = f0.y * su_d[1];
                out[2] = f1.x * su_d[2]; out[3] = f1.y * su_d[3];
                had128(out, lane);
            }
            if (((uintptr_t) hr & 7u) == 0u) {
                __half2 h2[2] = {__floats2half2_rn(out[0], out[1]), __floats2half2_rn(out[2], out[3])};
                *reinterpret_cast<uint2*>(hr) = *reinterpret_cast<const uint2*>(h2);
            } else {
#pragma unroll
                for (int i = 0; i < 4; ++i) hr[i] = __float2half_rn(out[i]);
            }
        }
    }
}

}  // namespace tc

namespace tc_compact {

constexpr int BM = 64, MT = BM / 16, AP = 136;   // rows a block, its m-tiles, the A rows' pitch (halves)

__device__ __forceinline__ void mma16816(float* c, const uint32_t* a, uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                 "{%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#endif
}

// Full-rate GeForce sm_86 FP16-accum Tensor Core MMA (142 TFLOPS vs 71 TFLOPS f32-accum)
__device__ __forceinline__ void mma16816_f16(uint32_t* d, const uint32_t* a, uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};\n"
                 : "+r"(d[0]), "+r"(d[1])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#endif
}
__device__ __forceinline__ void acc_add_f16(float (&dst)[4], const uint32_t (&src)[2]) {
    const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&src[0]));
    const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&src[1]));
    dst[0] += f0.x;
    dst[1] += f0.y;
    dst[2] += f1.x;
    dst[3] += f1.y;
}
// the lane's 4 B registers of tile t (words staged in st): b[0..1] columns 0..7, b[2..3] columns 8..15
template <int K2, int cb>
__device__ __forceinline__ void tile_frags(const uint32_t* st, int lane, uint32_t* b) {
    uint32_t f[4];
    frag8<K2, cb>(st, lane, f);
#pragma unroll
    for (int i = 0; i < 4; ++i) b[i] = f[i];
}

// K2 == 8 (K = 4, 32 words/tile): decode one pre-fetched trellis word per lane via warp shuffle (zero SMEM stage)
template <int cb>
__device__ __forceinline__ void decode_k2_8_word(uint32_t w_me, int lane, uint32_t* b) {
    const uint32_t w_prev = __shfl_sync(0xffffffffu, w_me, (lane + 31) & 31);
    uint32_t s[8];
    states4(w_prev, w_me, s);
    uint32_t f[4];
    decode_states<cb, false>(s, f);
#pragma unroll
    for (int i = 0; i < 4; ++i) b[i] = f[i];
}

// K2 == 6 (K = 3, 24 words/tile in lanes 0..23): decode one pre-fetched trellis word per lane via warp shuffle (zero SMEM stage)
template <int cb>
__device__ __forceinline__ void decode_k2_6_word(uint32_t w_me, int lane, uint32_t* b) {
    uint32_t s[8];
    states3_shfl(w_me, lane, s);
    uint32_t f[4];
    decode_states<cb, false>(s, f);
#pragma unroll
    for (int i = 0; i < 4; ++i) b[i] = f[i];
}
template <int cb>
__device__ __forceinline__ void decode_k2_6_word_pre(uint32_t w_me, const Shfl3Meta& m, uint32_t* b) {
    uint32_t s[8];
    states3_shfl_pre(w_me, m, s);
    uint32_t f[4];
    decode_states<cb, false>(s, f);
#pragma unroll
    for (int i = 0; i < 4; ++i) b[i] = f[i];
}

__device__ __forceinline__ void load_suh4(const uint16_t* __restrict__ suhp, float (&sc)[4]) {
    if (((uintptr_t) suhp & 7u) == 0u) {
        const uint2 u = *reinterpret_cast<const uint2*>(suhp);
        const __half2* h2 = reinterpret_cast<const __half2*>(&u);
        const float2 f0 = __half22float2(h2[0]);
        const float2 f1 = __half22float2(h2[1]);
        sc[0] = f0.x; sc[1] = f0.y; sc[2] = f1.x; sc[3] = f1.y;
    } else {
#pragma unroll
        for (int i = 0; i < 4; ++i) sc[i] = h2f(suhp[i]);
    }
}

__device__ __forceinline__ void load_x4(const float* __restrict__ xf, const int* __restrict__ idx,
                                        const __half* __restrict__ xh, int ldx, int r, int c, float (&v)[4]) {
    if (xf != nullptr) {
        const float* src = xf + (size_t) idx[r] * ldx + c;
        if (((uintptr_t) src & 15u) == 0u) {
            const float4 f4 = *reinterpret_cast<const float4*>(src);
            v[0] = f4.x; v[1] = f4.y; v[2] = f4.z; v[3] = f4.w;
        } else {
#pragma unroll
            for (int i = 0; i < 4; ++i) v[i] = src[i];
        }
    } else {
        const __half* src = xh + (size_t) (idx != nullptr ? idx[r] : r) * ldx + c;
        if (((uintptr_t) src & 7u) == 0u) {
            const uint2 u = *reinterpret_cast<const uint2*>(src);
            const __half2* h2 = reinterpret_cast<const __half2*>(&u);
            const float2 f0 = __half22float2(h2[0]);
            const float2 f1 = __half22float2(h2[1]);
            v[0] = f0.x; v[1] = f0.y; v[2] = f1.x; v[3] = f1.y;
        } else {
#pragma unroll
            for (int i = 0; i < 4; ++i) v[i] = __half2float(src[i]);
        }
    }
}

// A[r][j] = FP16(H(x_r * suh)[j]), j < 128, for the block's rows (zero past nrows).  x_r: F32 row idx[r] of xf (ldx)
// when xf is given, else FP16 row r of xh (ldx).  Every warp, BM / 8 rows each.
template <int BM_ = BM>
__device__ __forceinline__ void load_a(const float* __restrict__ xf, const int* __restrict__ idx,
                                       const __half* __restrict__ xh, int ldx, int r0, int nrows, int k0,
                                       const uint16_t* __restrict__ suh, __half* A) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int c = k0 + lane * 4;
    float sc[4];
    load_suh4(suh + c, sc);
    for (int rr = warp; rr < BM_; rr += kWarps) {
        float v[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        const int r = r0 + rr;
        if (rr < nrows) {
            load_x4(xf, idx, xh, ldx, r, c, v);
#pragma unroll
            for (int i = 0; i < 4; ++i) v[i] *= sc[i];
            had128(v, lane);
        }
        __half2 h2[2] = {__floats2half2_rn(v[0], v[1]), __floats2half2_rn(v[2], v[3])};
        *reinterpret_cast<uint2*>(&A[rr * AP + lane * 4]) = *reinterpret_cast<const uint2*>(h2);
    }
}

// Pre-rotated FP16 A-tile load: 16-byte cp.async (8 halves/thread = 16 rows/iter, zero reg pressure) on SM80+.
template <int BM_ = BM>
__device__ __forceinline__ void load_a_prerot_issue(const __half* __restrict__ xh, int ldx, int r0, int nrows, int k0,
                                                    __half* A) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const int row0 = threadIdx.x >> 4;        // 0..15 (16 rows at once)
    const int col = (threadIdx.x & 15) * 8;   // 0, 8, ..., 120 (16 bytes each)
    const bool aligned16 = ((((uintptr_t) xh) & 15u) == 0u) && ((ldx & 7) == 0);
    if (aligned16) {
#pragma unroll
        for (int rr = row0; rr < BM_; rr += 16) {
            if (rr < nrows) {
                const uint32_t sm_addr = static_cast<uint32_t>(__cvta_generic_to_shared(&A[rr * AP + col]));
                const void* g_ptr = static_cast<const void*>(xh + (size_t) (r0 + rr) * ldx + k0 + col);
                asm volatile("cp.async.ca.shared.global [%0], [%1], 16;\n" :: "r"(sm_addr), "l"(g_ptr));
            } else {
                *reinterpret_cast<uint4*>(&A[rr * AP + col]) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        return;
    }
#endif
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int c = k0 + lane * 4;
    for (int rr = warp; rr < BM_; rr += kWarps) {
        if (rr < nrows) {
            const uint2 u = *reinterpret_cast<const uint2*>(xh + (size_t) (r0 + rr) * ldx + c);
            *reinterpret_cast<uint2*>(&A[rr * AP + lane * 4]) = u;
        } else {
            *reinterpret_cast<uint2*>(&A[rr * AP + lane * 4]) = make_uint2(0u, 0u);
        }
    }
}

__device__ __forceinline__ void cp_async_commit() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.commit_group;\n" ::);
#endif
}
__device__ __forceinline__ void cp_async_wait0() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.wait_group 0;\n" ::);
#endif
}

template <int BM_ = BM>
__device__ __forceinline__ void load_a_prerot_u2(const __half* __restrict__ xh, int ldx, int r0, int nrows, int k0,
                                                 __half* A) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int c = k0 + lane * 4;
    for (int rr = warp; rr < BM_; rr += kWarps) {
        if (rr < nrows) {
            const uint2 u = *reinterpret_cast<const uint2*>(xh + (size_t) (r0 + rr) * ldx + c);
            *reinterpret_cast<uint2*>(&A[rr * AP + lane * 4]) = u;
        } else {
            *reinterpret_cast<uint2*>(&A[rr * AP + lane * 4]) = make_uint2(0u, 0u);
        }
    }
}

// Fused gate + up A-tile load: reads each scattered activation row once and rotates with both suh0 and suh1.
template <int BM_ = BM>
__device__ __forceinline__ void load_a_pair(const float* __restrict__ xf, const int* __restrict__ idx,
                                            const __half* __restrict__ xh, int ldx, int r0, int nrows, int k0,
                                            const uint16_t* __restrict__ suh0, const uint16_t* __restrict__ suh1,
                                            __half* A0, __half* A1) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int c = k0 + lane * 4;
    float sc0[4], sc1[4];
    load_suh4(suh0 + c, sc0);
    load_suh4(suh1 + c, sc1);
    for (int rr = warp; rr < BM_; rr += kWarps) {
        float v0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float v1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        const int r = r0 + rr;
        if (rr < nrows) {
            float x[4];
            load_x4(xf, idx, xh, ldx, r, c, x);
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                v0[i] = x[i] * sc0[i];
                v1[i] = x[i] * sc1[i];
            }
            had128(v0, lane);
            had128(v1, lane);
        }
        __half2 h0[2] = {__floats2half2_rn(v0[0], v0[1]), __floats2half2_rn(v0[2], v0[3])};
        *reinterpret_cast<uint2*>(&A0[rr * AP + lane * 4]) = *reinterpret_cast<const uint2*>(h0);
        __half2 h1[2] = {__floats2half2_rn(v1[0], v1[1]), __floats2half2_rn(v1[2], v1[3])};
        *reinterpret_cast<uint2*>(&A1[rr * AP + lane * 4]) = *reinterpret_cast<const uint2*>(h1);
    }
}

// the m-tile's A registers for the 16-column slice s of A
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
__device__ __forceinline__ void a_frags_addr(uint32_t addr, uint32_t* a) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(a[0]), "=r"(a[1]), "=r"(a[2]), "=r"(a[3])
                 : "r"(addr));
}
#endif
__device__ __forceinline__ void a_frags(const __half* A, int mt, int s, int lane, uint32_t* a) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const __half* p = A + (mt * 16 + (lane & 15)) * AP + s * 16 + ((lane >> 4) << 3);
    const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(p));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(a[0]), "=r"(a[1]), "=r"(a[2]), "=r"(a[3])
                 : "r"(addr));
#else
    const int g = lane >> 2, t = lane & 3;
    const __half* p = A + (mt * 16 + g) * AP + s * 16 + 2 * t;
    a[0] = *reinterpret_cast<const uint32_t*>(p);
    a[1] = *reinterpret_cast<const uint32_t*>(p + 8 * AP);
    a[2] = *reinterpret_cast<const uint32_t*>(p + 8);
    a[3] = *reinterpret_cast<const uint32_t*>(p + 8 * AP + 8);
#endif
}

// acc (this warp's 16 columns of the block's BM rows) -> T[BM][128] F32
template <int MT_ = MT>
__device__ __forceinline__ void store_acc(const float (&acc)[MT_][2][4], float* T) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, g = lane >> 2, t = lane & 3;
#pragma unroll
    for (int mt = 0; mt < MT_; ++mt)
#pragma unroll
        for (int ns = 0; ns < 2; ++ns) {
            const int c = warp * 16 + ns * 8 + 2 * t, r = mt * 16 + g;
            *reinterpret_cast<float2*>(&T[r * 128 + c]) = make_float2(acc[mt][ns][0], acc[mt][ns][1]);
            *reinterpret_cast<float2*>(&T[(r + 8) * 128 + c]) = make_float2(acc[mt][ns][2], acc[mt][ns][3]);
        }
}

template <int MT_, int SliceMT>
__device__ __forceinline__ void store_acc_slice(const float (&acc)[MT_][2][4], int mt0, float* T) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, g = lane >> 2, t = lane & 3;
#pragma unroll
    for (int mt = 0; mt < SliceMT; ++mt)
#pragma unroll
        for (int ns = 0; ns < 2; ++ns) {
            const int c = warp * 16 + ns * 8 + 2 * t, r = mt * 16 + g;
            *reinterpret_cast<float2*>(&T[r * 128 + c]) = make_float2(acc[mt0 + mt][ns][0], acc[mt0 + mt][ns][1]);
            *reinterpret_cast<float2*>(&T[(r + 8) * 128 + c]) = make_float2(acc[mt0 + mt][ns][2], acc[mt0 + mt][ns][3]);
        }
}

template <int MT_, int SliceMT>
__device__ __forceinline__ void store_acc16_slice(const uint32_t (&acc16)[MT_][2][2], int mt0, float* T) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, g = lane >> 2, t = lane & 3;
#pragma unroll
    for (int mt = 0; mt < SliceMT; ++mt)
#pragma unroll
        for (int ns = 0; ns < 2; ++ns) {
            const int c = warp * 16 + ns * 8 + 2 * t, r = mt * 16 + g;
            *reinterpret_cast<float2*>(&T[r * 128 + c]) = __half22float2(*reinterpret_cast<const __half2*>(&acc16[mt0 + mt][ns][0]));
            *reinterpret_cast<float2*>(&T[(r + 8) * 128 + c]) = __half22float2(*reinterpret_cast<const __half2*>(&acc16[mt0 + mt][ns][1]));
        }
}

struct Tile {
    int32_t e;
    int32_t r0;
    int32_t nrows;
};

struct GArgs {
    const uint8_t* wbase;     // expert e's blob at wbase + e * stride (dense: 0, the offsets are pointers)
    size_t stride;
    size_t tr[3], suh[3], svh[3];
    int ld[3];                // tiles per 16-row slice of each matrix
    const int* bounds;        // device: expert e's rows [bounds[e], bounds[e + 1]) (null: one matrix, rows [0, m))
    int row0, m;              // local row of a sorted row: bounds[e] - row0 + r
    int k, n;                 // of the matrix (gate/up: n_embd, n_ff)
    const float* xf;          // F32 input rows by index (idx[local row]) ...
    const int* idx;
    const __half* xh;         // ... or FP16 rows by local row
    int ldx;
    float* y;                 // F32 output rows (ldy), y = beta y + out ...
    int ldy;
    float beta;
    __half* h;                // ... or (gate/up) the swiglu as FP16 rows (ldh)
    int ldh;
    float limit;
    const Tile* tiles;        // optional compact tile worklist: blockIdx.x -> (e, r0, nrows)
    bool pre_rot;             // gate_up: fuse suh[2]+had128 into h; gemm: xh is already rotated
    __half* xh0;              // pre-rotated gate input rows [nrows * k] (null: rotate in gate_up_kernel)
    __half* xh1;              // pre-rotated up input rows [nrows * k]
};

// one matrix: y = beta y + H(H(x * suh) W') * svh.  grid (row blocks or tiles, n / 128, experts or 1)
template <int K2, int cb, int BM_ = BM, bool F16Acc = false, bool PreRot = false>
__global__ void __launch_bounds__(kThreads, 2) gemm_kernel(const GArgs a) {
    constexpr int MT_ = BM_ / 16;
    constexpr int W = 4 * K2;
    constexpr bool kShfl = (K2 == 8 || K2 == 6);
    constexpr int kStageWords = kShfl ? 1 : 64;
    constexpr bool kDoubleBuf = PreRot && (BM_ <= 64);
    constexpr int kEpiMT = (BM_ == 96) ? 3 : ((BM_ > 64) ? 4 : MT_);
    constexpr size_t kASize = (size_t) (kDoubleBuf ? 2 : 1) * BM_ * AP * sizeof(__half);
    constexpr size_t kTSize = (size_t) (kEpiMT * 16) * 128 * sizeof(float);
    constexpr size_t kSmBytes = kASize > kTSize ? kASize : kTSize;
    __shared__ __align__(16) unsigned char sm[kSmBytes];   // double-buffered A when PreRot & BM<=64, else single A, then F32 tile
    __shared__ uint32_t stage[kWarps][kStageWords];
    __half* A_buf[2] = {reinterpret_cast<__half*>(sm), reinterpret_cast<__half*>(sm) + (kDoubleBuf ? BM_ * AP : 0)};
    float* T = reinterpret_cast<float*>(sm);
    int g, e, r0, nrows;
    if (a.tiles != nullptr) {
        g = blockIdx.x;
        const Tile tl = a.tiles[blockIdx.y];
        e = tl.e;
        r0 = tl.r0;
        nrows = tl.nrows;
    } else {
        g = blockIdx.y;
        e = blockIdx.z;
        const int rb = blockIdx.x;
        const int e0 = a.bounds != nullptr ? a.bounds[e] - a.row0 : 0;
        const int ne = a.bounds != nullptr ? a.bounds[e + 1] - a.bounds[e] : a.m;
        r0 = e0 + rb * BM_;
        nrows = min(BM_, ne - rb * BM_);
        if (nrows <= 0) return;
    }
    const uint8_t* blob = a.wbase + (size_t) e * a.stride;
    const uint32_t* tr = (const uint32_t*) (blob + a.tr[0]);
    const uint16_t* suh = PreRot ? nullptr : (const uint16_t*) (blob + a.suh[0]);
    const uint16_t* svh = (const uint16_t*) (blob + a.svh[0]);
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const size_t s_step = (size_t) a.ld[0] * W;
    const uint32_t* tr_lane = tr + (size_t) (g * 8 + warp) * W + lane;
    const int ks_end = a.k / 16;
    const bool lane_rd = (K2 == 8) || (lane < W);
    uint32_t w_cur = 0u;
    if constexpr (kShfl) {
        if (ks_end > 0 && lane_rd) w_cur = __ldcs(tr_lane);
    }
    constexpr bool kPureF16 = kShfl && F16Acc;
    const Shfl3Meta sh3 = make_shfl3_meta(lane);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const uint32_t a_sm[2] = {
        static_cast<uint32_t>(__cvta_generic_to_shared(A_buf[0] + (lane & 15) * AP + ((lane >> 4) << 3))),
        static_cast<uint32_t>(__cvta_generic_to_shared(A_buf[1] + (lane & 15) * AP + ((lane >> 4) << 3))),
    };
#endif
    float acc[kPureF16 ? 1 : MT_][2][4] = {};
    uint32_t acc16[kPureF16 ? MT_ : 1][2][2] = {};
    int cur = 0;
    if constexpr (kDoubleBuf) {
        if (a.k > 0) {
            load_a_prerot_issue<BM_>(a.xh, a.ldx, r0, nrows, 0, A_buf[0]);
            cp_async_commit();
            cp_async_wait0();
            __syncthreads();
        }
    }
    for (int k0 = 0; k0 < a.k; k0 += 128) {
        __half* A = A_buf[cur];
        if constexpr (kDoubleBuf) {
            if (k0 + 128 < a.k) {
                load_a_prerot_issue<BM_>(a.xh, a.ldx, r0, nrows, k0 + 128, A_buf[cur ^ 1]);
                cp_async_commit();
            }
        } else if constexpr (PreRot) {
            if (k0 > 0) __syncthreads();
            load_a_prerot_issue<BM_>(a.xh, a.ldx, r0, nrows, k0, A);
            cp_async_commit();
            cp_async_wait0();
            __syncthreads();
        } else {
            __syncthreads();
            load_a<BM_>(a.xf, a.idx, a.xh, a.ldx, r0, nrows, k0, suh, A);
            __syncthreads();
        }
        uint32_t p16[(!kPureF16 && F16Acc) ? MT_ : 1][2][2] = {};
#pragma unroll 1
        for (int s = 0; s < 8; ++s) {
            const int ks = k0 / 16 + s;
            uint32_t b[4];
            if constexpr (kShfl) {
                const int ks_next = ks + 1;
                const uint32_t w_next = (ks_next < ks_end && lane_rd) ? __ldcs(tr_lane + (size_t) ks_next * s_step) : 0u;
                if constexpr (K2 == 8) decode_k2_8_word<cb>(w_cur, lane, b);
                else decode_k2_6_word_pre<cb>(w_cur, sh3, b);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
                if constexpr (kPureF16) {
                    constexpr uint32_t kMtStride = (uint32_t) (16 * AP * sizeof(__half));
                    const uint32_t a_s = a_sm[cur] + (uint32_t) (s * 16 * sizeof(__half));
                    uint32_t af[2][4];
                    a_frags_addr(a_s, af[0]);
#pragma unroll
                    for (int mt = 0; mt < MT_; ++mt) {
                        if (mt + 1 < MT_) a_frags_addr(a_s + (uint32_t) (mt + 1) * kMtStride, af[(mt + 1) & 1]);
                        mma16816_f16(acc16[mt][0], af[mt & 1], b[0], b[1]);
                        mma16816_f16(acc16[mt][1], af[mt & 1], b[2], b[3]);
                    }
                } else
#endif
                {
#pragma unroll
                    for (int mt = 0; mt < MT_; ++mt) {
                        if (mt * 16 >= nrows) continue;
                        uint32_t af[4];
                        a_frags(A, mt, s, lane, af);
                        if constexpr (kPureF16) {
                            mma16816_f16(acc16[mt][0], af, b[0], b[1]);
                            mma16816_f16(acc16[mt][1], af, b[2], b[3]);
                        } else {
                            mma16816(acc[mt][0], af, b[0], b[1]);
                            mma16816(acc[mt][1], af, b[2], b[3]);
                        }
                    }
                }
                w_cur = w_next;
            } else {
                const uint32_t* src = tr + ((size_t) ks * a.ld[0] + g * 8 + warp) * W;
                __syncwarp();
                for (int i = lane; i < W; i += 32) stage[warp][i] = src[i];
                __syncwarp();
                tile_frags<K2, cb>(stage[warp], lane, b);
#pragma unroll
                for (int mt = 0; mt < MT_; ++mt) {
                    if (mt * 16 >= nrows) continue;
                    uint32_t af[4];
                    a_frags(A, mt, s, lane, af);
                    if constexpr (F16Acc) {
                        mma16816_f16(p16[mt][0], af, b[0], b[1]);
                        mma16816_f16(p16[mt][1], af, b[2], b[3]);
                    } else {
                        mma16816(acc[mt][0], af, b[0], b[1]);
                        mma16816(acc[mt][1], af, b[2], b[3]);
                    }
                }
            }
        }
        if constexpr (!kPureF16 && F16Acc) {
#pragma unroll
            for (int mt = 0; mt < MT_; ++mt) {
                if (mt * 16 >= nrows) continue;
                acc_add_f16(acc[mt][0], p16[mt][0]);
                acc_add_f16(acc[mt][1], p16[mt][1]);
            }
        }
        if constexpr (kDoubleBuf) {
            if (k0 + 128 < a.k) {
                cp_async_wait0();
                __syncthreads();
                cur ^= 1;
            }
        }
    }
    float sv[4];
    load_suh4(svh + g * 128 + lane * 4, sv);
#pragma unroll
    for (int mt0 = 0; mt0 < MT_; mt0 += kEpiMT) {
        const int row_base = mt0 * 16;
        if (row_base < nrows) {
            const int chunk_rows = min(kEpiMT * 16, nrows - row_base);
            __syncthreads();
            if constexpr (kPureF16) store_acc16_slice<MT_, kEpiMT>(acc16, mt0, T);
            else store_acc_slice<MT_, kEpiMT>(acc, mt0, T);
            __syncthreads();
            for (int rr = warp; rr < chunk_rows; rr += kWarps) {
                const float4 f4 = *reinterpret_cast<const float4*>(&T[rr * 128 + lane * 4]);
                float v[4] = {f4.x, f4.y, f4.z, f4.w};
                had128(v, lane);
                float* yr = a.y + (size_t) (r0 + row_base + rr) * a.ldy + g * 128 + lane * 4;
                if (a.beta == 0.0f && ((uintptr_t) yr & 15u) == 0u) {
                    *reinterpret_cast<float4*>(yr) = make_float4(v[0] * sv[0], v[1] * sv[1], v[2] * sv[2], v[3] * sv[3]);
                } else {
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        const float o = v[i] * sv[i];
                        yr[i] = a.beta != 0.0f ? a.beta * yr[i] + o : o;
                    }
                }
            }
        }
    }
}

// Pre-rotate scattered input rows once per (k0, tile) for both gate (suh0) and up (suh1), avoiding 12x redundant gathers & had128 across n_ff/128 blocks.
__global__ void __launch_bounds__(kThreads) pre_rot_gu_kernel(const GArgs a) {
    const Tile tl = a.tiles[blockIdx.y];
    const int e = tl.e, r0 = tl.r0, nrows = tl.nrows;
    const int k0 = blockIdx.x * kCols;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int c = k0 + lane * 4;
    const uint8_t* blob = a.wbase + (size_t) e * a.stride;
    float sc0[4], sc1[4];
    load_suh4((const uint16_t*) (blob + a.suh[0]) + c, sc0);
    load_suh4((const uint16_t*) (blob + a.suh[1]) + c, sc1);
    for (int rr = warp; rr < nrows; rr += kWarps) {
        const int r = r0 + rr;
        float x[4];
        load_x4(a.xf, a.idx, a.xh, a.ldx, r, c, x);
        float v0[4], v1[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            v0[i] = x[i] * sc0[i];
            v1[i] = x[i] * sc1[i];
        }
        had128(v0, lane);
        had128(v1, lane);
        __half2 h0[2] = {__floats2half2_rn(v0[0], v0[1]), __floats2half2_rn(v0[2], v0[3])};
        __half2 h1[2] = {__floats2half2_rn(v1[0], v1[1]), __floats2half2_rn(v1[2], v1[3])};
        *reinterpret_cast<uint2*>(a.xh0 + (size_t) r * a.k + c) = *reinterpret_cast<const uint2*>(h0);
        *reinterpret_cast<uint2*>(a.xh1 + (size_t) r * a.k + c) = *reinterpret_cast<const uint2*>(h1);
    }
}

// gate and up (matrices 0 and 1) over the same rows, the clamped swiglu, FP16 h.  grid (row blocks or tiles, n / 128, experts or 1)
template <int K2, int cb, int BM_ = BM, bool F16Acc = false, bool PreRot = false>
__global__ void __launch_bounds__(kThreads, 2) gate_up_kernel(const GArgs a) {
    constexpr int MT_ = BM_ / 16;
    constexpr int W = 4 * K2;
    constexpr bool kShfl = (K2 == 8 || K2 == 6);
    constexpr bool kSingleA = (BM_ > 64) && PreRot && kShfl && F16Acc;
    constexpr int kEpiMT = (BM_ == 96) ? 3 : ((BM_ > 64) ? 4 : MT_);
    constexpr int kEpiRows = kEpiMT * 16;
    constexpr int kStageWords = kShfl ? 1 : 64;
    constexpr size_t kASize = (size_t) (kSingleA ? 1 : 2) * BM_ * AP * sizeof(__half);
    constexpr size_t kTSize = (size_t) kEpiRows * 128 * sizeof(float);
    constexpr size_t kSmBytes = kASize > kTSize ? kASize : kTSize;
    __shared__ __align__(16) unsigned char sm[kSmBytes];   // A_g (+ A_u when BM_<=64), then sequential F32 T
    __shared__ uint32_t stage[kWarps][kStageWords];
    __half* A[2] = {reinterpret_cast<__half*>(sm),
                    kSingleA ? reinterpret_cast<__half*>(sm) : (reinterpret_cast<__half*>(sm) + BM_ * AP)};
    float* T = reinterpret_cast<float*>(sm);
    int g, e, r0, nrows;
    if (a.tiles != nullptr) {
        g = blockIdx.x;
        const Tile tl = a.tiles[blockIdx.y];
        e = tl.e;
        r0 = tl.r0;
        nrows = tl.nrows;
    } else {
        g = blockIdx.y;
        e = blockIdx.z;
        const int rb = blockIdx.x;
        const int e0 = a.bounds[e] - a.row0, ne = a.bounds[e + 1] - a.bounds[e];
        r0 = e0 + rb * BM_;
        nrows = min(BM_, ne - rb * BM_);
        if (nrows <= 0) return;
    }
    const uint8_t* blob = a.wbase + (size_t) e * a.stride;
    const uint16_t* suh0 = PreRot ? nullptr : (const uint16_t*) (blob + a.suh[0]);
    const uint16_t* suh1 = PreRot ? nullptr : (const uint16_t*) (blob + a.suh[1]);
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const size_t s_step0 = (size_t) a.ld[0] * W;
    const size_t s_step1 = (size_t) a.ld[1] * W;
    const uint32_t* tr0_lane = (const uint32_t*) (blob + a.tr[0]) + (size_t) (g * 8 + warp) * W + lane;
    const uint32_t* tr1_lane = (const uint32_t*) (blob + a.tr[1]) + (size_t) (g * 8 + warp) * W + lane;
    const int ks_end = a.k / 16;
    const bool lane_rd = (K2 == 8) || (lane < W);
    uint32_t w0_cur = 0u, w1_cur = 0u;
    if constexpr (kShfl) {
        if (ks_end > 0 && lane_rd) {
            w0_cur = __ldcs(tr0_lane);
            w1_cur = __ldcs(tr1_lane);
        }
    }
    constexpr bool kPureF16 = kShfl && F16Acc;
    const Shfl3Meta sh3 = make_shfl3_meta(lane);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const uint32_t a_sm0 = static_cast<uint32_t>(__cvta_generic_to_shared(A[0] + (lane & 15) * AP + ((lane >> 4) << 3)));
    const uint32_t a_sm1 = static_cast<uint32_t>(__cvta_generic_to_shared(A[1] + (lane & 15) * AP + ((lane >> 4) << 3)));
#endif
    float acc[kPureF16 ? 1 : 2][kPureF16 ? 1 : MT_][2][4] = {};
    uint32_t acc16[kPureF16 ? 2 : 1][kPureF16 ? MT_ : 1][2][2] = {};
    for (int k0 = 0; k0 < a.k; k0 += 128) {
        __syncthreads();
        if constexpr (kSingleA) {
            load_a_prerot_issue<BM_>(a.xh0, a.k, r0, nrows, k0, A[0]);
            cp_async_commit();
            cp_async_wait0();
        } else if constexpr (PreRot) {
            load_a_prerot_issue<BM_>(a.xh0, a.k, r0, nrows, k0, A[0]);
            load_a_prerot_issue<BM_>(a.xh1, a.k, r0, nrows, k0, A[1]);
            cp_async_commit();
            cp_async_wait0();
        } else {
            load_a_pair<BM_>(a.xf, a.idx, a.xh, a.ldx, r0, nrows, k0, suh0, suh1, A[0], A[1]);
        }
        __syncthreads();
        if constexpr (kPureF16) {
#pragma unroll 1
            for (int s = 0; s < 8; ++s) {
                const int ks = k0 / 16 + s;
                const int ks_next = ks + 1;
                const uint32_t w0_next = (ks_next < ks_end && lane_rd) ? __ldcs(tr0_lane + (size_t) ks_next * s_step0) : 0u;
                uint32_t b0[4];
                if constexpr (K2 == 8) decode_k2_8_word<cb>(w0_cur, lane, b0);
                else decode_k2_6_word_pre<cb>(w0_cur, sh3, b0);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
                constexpr uint32_t kMtStride = (uint32_t) (16 * AP * sizeof(__half));
                const uint32_t a_s0 = a_sm0 + (uint32_t) (s * 16 * sizeof(__half));
                uint32_t af[2][4];
                a_frags_addr(a_s0, af[0]);
#pragma unroll
                for (int mt = 0; mt < MT_; ++mt) {
                    if (mt + 1 < MT_) a_frags_addr(a_s0 + (uint32_t) (mt + 1) * kMtStride, af[(mt + 1) & 1]);
                    mma16816_f16(acc16[0][mt][0], af[mt & 1], b0[0], b0[1]);
                    mma16816_f16(acc16[0][mt][1], af[mt & 1], b0[2], b0[3]);
                }
#else
#pragma unroll
                for (int mt = 0; mt < MT_; ++mt) {
                    if (mt * 16 >= nrows) continue;
                    uint32_t af[4];
                    a_frags(A[0], mt, s, lane, af);
                    mma16816_f16(acc16[0][mt][0], af, b0[0], b0[1]);
                    mma16816_f16(acc16[0][mt][1], af, b0[2], b0[3]);
                }
#endif
                w0_cur = w0_next;
            }
            if constexpr (kSingleA) {
                __syncthreads();
                load_a_prerot_issue<BM_>(a.xh1, a.k, r0, nrows, k0, A[0]);
                cp_async_commit();
                cp_async_wait0();
                __syncthreads();
            }
#pragma unroll 1
            for (int s = 0; s < 8; ++s) {
                const int ks = k0 / 16 + s;
                const int ks_next = ks + 1;
                const uint32_t w1_next = (ks_next < ks_end && lane_rd) ? __ldcs(tr1_lane + (size_t) ks_next * s_step1) : 0u;
                uint32_t b1[4];
                if constexpr (K2 == 8) decode_k2_8_word<cb>(w1_cur, lane, b1);
                else decode_k2_6_word_pre<cb>(w1_cur, sh3, b1);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
                constexpr uint32_t kMtStride = (uint32_t) (16 * AP * sizeof(__half));
                const uint32_t a_s1 = a_sm1 + (uint32_t) (s * 16 * sizeof(__half));
                uint32_t af[2][4];
                a_frags_addr(a_s1, af[0]);
#pragma unroll
                for (int mt = 0; mt < MT_; ++mt) {
                    if (mt + 1 < MT_) a_frags_addr(a_s1 + (uint32_t) (mt + 1) * kMtStride, af[(mt + 1) & 1]);
                    mma16816_f16(acc16[1][mt][0], af[mt & 1], b1[0], b1[1]);
                    mma16816_f16(acc16[1][mt][1], af[mt & 1], b1[2], b1[3]);
                }
#else
#pragma unroll
                for (int mt = 0; mt < MT_; ++mt) {
                    if (mt * 16 >= nrows) continue;
                    uint32_t af[4];
                    a_frags(A[1], mt, s, lane, af);
                    mma16816_f16(acc16[1][mt][0], af, b1[0], b1[1]);
                    mma16816_f16(acc16[1][mt][1], af, b1[2], b1[3]);
                }
#endif
                w1_cur = w1_next;
            }
        } else {
            uint32_t p16[2][MT_][2][2] = {};
#pragma unroll 1
            for (int s = 0; s < 8; ++s) {
                const int ks = k0 / 16 + s;
                if constexpr (kShfl) {
                    const int ks_next = ks + 1;
                    const uint32_t w0_next = (ks_next < ks_end && lane_rd) ? __ldcs(tr0_lane + (size_t) ks_next * s_step0) : 0u;
                    const uint32_t w1_next = (ks_next < ks_end && lane_rd) ? __ldcs(tr1_lane + (size_t) ks_next * s_step1) : 0u;
                    uint32_t b0[4];
                    if constexpr (K2 == 8) decode_k2_8_word<cb>(w0_cur, lane, b0);
                    else decode_k2_6_word<cb>(w0_cur, lane, b0);
#pragma unroll
                    for (int mt = 0; mt < MT_; ++mt) {
                        if (mt * 16 >= nrows) continue;
                        uint32_t af[4];
                        a_frags(A[0], mt, s, lane, af);
                        mma16816(acc[0][mt][0], af, b0[0], b0[1]);
                        mma16816(acc[0][mt][1], af, b0[2], b0[3]);
                    }
                    uint32_t b1[4];
                    if constexpr (K2 == 8) decode_k2_8_word<cb>(w1_cur, lane, b1);
                    else decode_k2_6_word<cb>(w1_cur, lane, b1);
#pragma unroll
                    for (int mt = 0; mt < MT_; ++mt) {
                        if (mt * 16 >= nrows) continue;
                        uint32_t af[4];
                        a_frags(A[1], mt, s, lane, af);
                        mma16816(acc[1][mt][0], af, b1[0], b1[1]);
                        mma16816(acc[1][mt][1], af, b1[2], b1[3]);
                    }
                    w0_cur = w0_next;
                    w1_cur = w1_next;
                } else {
#pragma unroll
                    for (int m = 0; m < 2; ++m) {
                        const uint32_t* src = (const uint32_t*) (blob + a.tr[m]) + ((size_t) ks * a.ld[m] + g * 8 + warp) * W;
                        uint32_t b[4];
                        __syncwarp();
                        for (int i = lane; i < W; i += 32) stage[warp][i] = src[i];
                        __syncwarp();
                        tile_frags<K2, cb>(stage[warp], lane, b);
#pragma unroll
                        for (int mt = 0; mt < MT_; ++mt) {
                            if (mt * 16 >= nrows) continue;
                            uint32_t af[4];
                            a_frags(A[m], mt, s, lane, af);
                            if constexpr (F16Acc) {
                                mma16816_f16(p16[m][mt][0], af, b[0], b[1]);
                                mma16816_f16(p16[m][mt][1], af, b[2], b[3]);
                            } else {
                                mma16816(acc[m][mt][0], af, b[0], b[1]);
                                mma16816(acc[m][mt][1], af, b[2], b[3]);
                            }
                        }
                    }
                }
            }
            if constexpr (F16Acc) {
#pragma unroll
                for (int m = 0; m < 2; ++m) {
#pragma unroll
                    for (int mt = 0; mt < MT_; ++mt) {
                        if (mt * 16 >= nrows) continue;
                        acc_add_f16(acc[m][mt][0], p16[m][mt][0]);
                        acc_add_f16(acc[m][mt][1], p16[m][mt][1]);
                    }
                }
            }
        }
    }
    const uint16_t* svg = (const uint16_t*) (a.wbase + (size_t) e * a.stride + a.svh[0]) + g * 128;
    const uint16_t* svu = (const uint16_t*) (a.wbase + (size_t) e * a.stride + a.svh[1]) + g * 128;
    float sv_g[4], sv_u[4], su_d[4];
    load_suh4(svg + lane * 4, sv_g);
    load_suh4(svu + lane * 4, sv_u);
    if (a.pre_rot) {
        const uint16_t* sud = (const uint16_t*) (a.wbase + (size_t) e * a.stride + a.suh[2]) + g * 128;
        load_suh4(sud + lane * 4, su_d);
    }
    float gv_reg[kEpiRows / kWarps][4];
#pragma unroll
    for (int mt0 = 0; mt0 < MT_; mt0 += kEpiMT) {
        const int row_base = mt0 * 16;
        if (row_base < nrows) {
            const int chunk_rows = min(kEpiRows, nrows - row_base);
            __syncthreads();
            if constexpr (kPureF16) store_acc16_slice<MT_, kEpiMT>(acc16[0], mt0, T);
            else store_acc_slice<MT_, kEpiMT>(acc[0], mt0, T);
            __syncthreads();
#pragma unroll
            for (int ri = 0; ri < kEpiRows / kWarps; ++ri) {
                const int rr = warp + ri * kWarps;
                if (rr < chunk_rows) {
                    const float4 f4 = *reinterpret_cast<const float4*>(&T[rr * 128 + lane * 4]);
                    float vg[4] = {f4.x, f4.y, f4.z, f4.w};
                    had128(vg, lane);
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        float gv = vg[i] * sv_g[i];
                        if (a.limit > 0.0f) gv = fminf(gv, a.limit);
                        gv_reg[ri][i] = gv / (1.0f + expf(-gv));
                    }
                }
            }
            __syncthreads();
            if constexpr (kPureF16) store_acc16_slice<MT_, kEpiMT>(acc16[1], mt0, T);
            else store_acc_slice<MT_, kEpiMT>(acc[1], mt0, T);
            __syncthreads();
#pragma unroll
            for (int ri = 0; ri < kEpiRows / kWarps; ++ri) {
                const int rr = warp + ri * kWarps;
                if (rr < chunk_rows) {
                    const float4 f4 = *reinterpret_cast<const float4*>(&T[rr * 128 + lane * 4]);
                    float vu[4] = {f4.x, f4.y, f4.z, f4.w};
                    had128(vu, lane);
                    __half* hr = a.h + (size_t) (r0 + row_base + rr) * a.ldh + g * 128 + lane * 4;
                    float out[4];
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        float uv = vu[i] * sv_u[i];
                        if (a.limit > 0.0f) uv = fminf(fmaxf(uv, -a.limit), a.limit);
                        out[i] = gv_reg[ri][i] * uv;
                    }
                    if (a.pre_rot) {
#pragma unroll
                        for (int i = 0; i < 4; ++i) out[i] *= su_d[i];
                        had128(out, lane);
                    }
                    if (((uintptr_t) hr & 7u) == 0u) {
                        __half2 h2[2] = {__floats2half2_rn(out[0], out[1]), __floats2half2_rn(out[2], out[3])};
                        *reinterpret_cast<uint2*>(hr) = *reinterpret_cast<const uint2*>(h2);
                    } else {
#pragma unroll
                        for (int i = 0; i < 4; ++i) hr[i] = __float2half_rn(out[i]);
                    }
                }
            }
        }
    }
}

}  // namespace tc_compact
#endif

// The prompt path's portable kernels (#298): the tested 8-activation GEMV decoder (block_gemv) on the CUDA cores, F32
// sums - a block owns one expert, up to eight of its routed rows and 128 outputs; no host bounds readback, no expanded
// weights.  AMD runs them (no tensor-core port yet), and NVIDIA before sm_80 (V100, T4, RTX 20: the tensor-core
// kernels below need mma.m16n8k16), which had no prompt path for EXL3 experts before.
// hip_set_kernel / wmma_set_kernel's share of SetArgs: the fields they read, leaving out MixedLayouts (~3.9 KB) and
// host/launcher-only pointers so kernel parameters stay far under the 4 KB Pascal (sm_6x) limit.
struct KSet {
    const uint8_t* wbase;
    size_t stride;
    ExpertLayout lay;
    const unsigned long long* eptr;
    const int* bounds;
    int row0, n_embd, n_ff;
    float limit;
    const int* acc_tok;
    const float* acc_w;
};
static KSet kset(const SetArgs& a) {
    return KSet{a.wbase, a.stride, a.lay, a.eptr, a.bounds, a.row0, a.n_embd, a.n_ff, a.limit, a.acc_tok, a.acc_w};
}
static_assert(sizeof(KSet) + 5 * sizeof(void*) + 3 * sizeof(int) <= 4096,
              "hip_set_kernel / wmma_set_kernel parameters must fit the 4 KB Pascal (sm_6x) allows");

template <int K2, int cb, bool gate_up>
__global__ void __launch_bounds__(kThreads) hip_set_kernel(KSet a, const float* x, int ldx,
                                                        const int* idx, uint16_t* h, int ldh,
                                                        float* y, int ldy) {
    __shared__ __align__(16) BlockSmem<K2> sm;
    __shared__ float gate[kTok * kCols];
    const int e = blockIdx.z, g = blockIdx.y, warp = threadIdx.x >> 5;
    const int start = a.bounds[e], end = a.bounds[e + 1];
    const int row = start - a.row0 + (int) blockIdx.x * kTok;
    const int nc = min(kTok, end - start - (int) blockIdx.x * kTok);
    if (nc <= 0) return;
    const uint8_t* blob = a.eptr != nullptr ? (const uint8_t*) (uintptr_t) a.eptr[e]
                                            : (a.wbase + (size_t) e * a.stride);
    if constexpr (gate_up) {
        Xin in;
        if (warp < nc) in.f = x + (size_t) idx[row + warp] * ldx;
        block_gemv<K2, cb>((const uint32_t*) (blob + a.lay.trellis[0]), a.n_ff / 16,
                          g * 8, 0, a.n_embd, in, (const uint16_t*) (blob + a.lay.suh[0]), nc, sm);
        if (warp < nc)
            block_out(sm.out + warp * kCols, (const uint16_t*) (blob + a.lay.svh[0]) + g * kCols,
                      gate + warp * kCols);
        __syncthreads();
        block_gemv<K2, cb>((const uint32_t*) (blob + a.lay.trellis[1]), a.n_ff / 16,
                          g * 8, 0, a.n_embd, in, (const uint16_t*) (blob + a.lay.suh[1]), nc, sm);
        if (warp < nc) {
            const int lane = threadIdx.x & 31;
            float v[4];
            for (int i = 0; i < 4; ++i) v[i] = sm.out[warp * kCols + lane * 4 + i];
            had128(v, lane);
            for (int i = 0; i < 4; ++i) {
                const int c = lane * 4 + i;
                const float up = v[i] * h2f(((const uint16_t*) (blob + a.lay.svh[1]))[g * kCols + c]);
                h[(size_t) (row + warp) * ldh + g * kCols + c] =
                    __half_as_ushort(__float2half_rn(swiglu(gate[warp * kCols + c], up, a.limit)));
            }
        }
    } else {
        XinHalf in;
        if (warp < nc) in.h = h + (size_t) (row + warp) * ldh;
        block_gemv<K2, cb>((const uint32_t*) (blob + a.lay.trellis[2]), a.n_embd / 16,
                          g * 8, 0, a.n_ff, in, (const uint16_t*) (blob + a.lay.suh[2]), nc, sm);
        if (warp < nc)
            block_out(sm.out + warp * kCols, (const uint16_t*) (blob + a.lay.svh[2]) + g * kCols,
                      y + (size_t) (row + warp) * ldy + g * kCols);
    }
}

#if defined(MAYA_USE_HIP)
// Wider scalar tiles reuse each decoded fragment across more routed rows.
// Keep DOT2/FMA order, rotations and output rounding identical to block_gemv.
template <int K2, int NR> struct HipScalarSmem {
    __half xb[2 * NR * kCols];
    uint32_t stage[kWarps * 4 * K2];
    float out[NR * kCols];
};
template <int K2, int cb, int NR, class Input = Xin>
__device__ void hip_scalar_gemv(const uint32_t* __restrict__ tr, int ld, int tc0, int k0, int k1, const Input (&x)[(NR + 7) / 8],
                           const uint16_t* __restrict__ suh, int nc, HipScalarSmem<K2, NR>& sm) {
    constexpr int W = Words<K2>::W, R = Words<K2>::R;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, g = lane >> 2, t = lane & 3;
    const size_t sstride = (size_t) ld * W;
    const uint32_t* tile = tr + ((size_t) (k0 / 16) * ld + tc0 + warp) * W;
    uint32_t* st = sm.stage + warp * W;

    const int nq = (k1 - k0) / kCols;
    uint32_t wc[8][R], wn[8][R];
    float xv[(NR + 7) / 8][4], xs4[(NR + 7) / 8][4];
    for (int j = 0; j < (NR + 7) / 8; ++j)   // (the input's loads first: block_gemv's note on their order)
        if (warp + j * 8 < nc) chunk_load(x[j], suh, k0, lane, xv[j], xs4[j]);
    load_tiles<K2>(tile, sstride, lane, wc);
    float acc[NR][2];
#pragma unroll
    for (int cc = 0; cc < NR; ++cc) acc[cc][0] = acc[cc][1] = 0.0f;

    for (int q = 0; q < nq; ++q) {
        __half* xq = sm.xb + (q & 1) * (NR * kCols);
        for (int j = 0; j < (NR + 7) / 8; ++j)
            if (warp + j * 8 < nc) chunk_store(xv[j], xs4[j], lane, xq + (warp + j * 8) * kCols);
        __syncthreads();
        if (q + 1 < nq) {
            for (int j = 0; j < (NR + 7) / 8; ++j)
                if (warp + j * 8 < nc) chunk_load(x[j], suh, k0 + (q + 1) * kCols, lane, xv[j], xs4[j]);
            load_tiles<K2>(tile + (size_t) (q + 1) * 8 * sstride, sstride, lane, wn);
        }
#pragma unroll
        for (int s = 0; s < 8; ++s) {
            uint32_t f[4];
            slice_frags<K2, cb>(wc[s], st, lane, f);
#if defined(EXL3_DOT2)
#pragma unroll
            for (int cc = 0; cc < NR; ++cc)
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
            for (int cc = 0; cc < NR; ++cc)
                if (cc < nc) {
                    const __half* xr = xq + cc * kCols + s * 16 + 2 * t;
                    const float x0 = __half2float(xr[0]), x1 = __half2float(xr[1]);
                    const float x2 = __half2float(xr[8]), x3 = __half2float(xr[9]);
                    acc[cc][0] = dot4_acc(acc[cc][0], v, x0, x1, x2, x3);
                    acc[cc][1] = dot4_acc(acc[cc][1], v + 4, x0, x1, x2, x3);
                }
#endif

        }
#pragma unroll
        for (int s = 0; s < 8; ++s)
#pragma unroll
            for (int r = 0; r < R; ++r) wc[s][r] = wn[s][r];
    }
    const int o = warp * 16 + g;
    // the 4 lanes of one g hold parts of the same two outputs
#pragma unroll
    for (int cc = 0; cc < NR; ++cc)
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

    __syncthreads();
}

template <int K2, int cb, bool gate_up, int NR>
__global__ void __launch_bounds__(kThreads) hip_scalar_set_kernel(KSet a, const float* x, int ldx,
                                                          const int* idx, uint16_t* h, int ldh,
                                                          float* y, int ldy) {
    __shared__ __align__(16) HipScalarSmem<K2, NR> sm;
    __shared__ float gate[NR * kCols];
    const int e = blockIdx.z, g = blockIdx.y, warp = threadIdx.x >> 5;
    const int start = a.bounds[e], end = a.bounds[e + 1];
    const int row = start - a.row0 + (int) blockIdx.x * NR;
    const int nc = min(NR, end - start - (int) blockIdx.x * NR);
    if (nc <= 0) return;
    const uint8_t* blob = a.eptr != nullptr ? (const uint8_t*) (uintptr_t) a.eptr[e]
                                            : (a.wbase + (size_t) e * a.stride);
    if constexpr (gate_up) {
        Xin in[(NR + 7) / 8];
        for (int j = 0; j < (NR + 7) / 8; ++j)
            if (warp + j * 8 < nc) in[j].f = x + (size_t) idx[row + warp + j * 8] * ldx;
        hip_scalar_gemv<K2, cb, NR>((const uint32_t*) (blob + a.lay.trellis[0]), a.n_ff / 16,
                              g * 8, 0, a.n_embd, in, (const uint16_t*) (blob + a.lay.suh[0]), nc, sm);
        for (int j = 0; j < (NR + 7) / 8; ++j) {
            const int c = warp + j * 8;
            if (c < nc) block_out(sm.out + c * kCols, (const uint16_t*) (blob + a.lay.svh[0]) + g * kCols,
                                  gate + c * kCols);
        }
        __syncthreads();
        hip_scalar_gemv<K2, cb, NR>((const uint32_t*) (blob + a.lay.trellis[1]), a.n_ff / 16,
                              g * 8, 0, a.n_embd, in, (const uint16_t*) (blob + a.lay.suh[1]), nc, sm);
        for (int j = 0; j < (NR + 7) / 8; ++j) {
            const int r = warp + j * 8;
            if (r < nc) {
                const int lane = threadIdx.x & 31;
                float v[4];
                for (int i = 0; i < 4; ++i) v[i] = sm.out[r * kCols + lane * 4 + i];
                had128(v, lane);
                for (int i = 0; i < 4; ++i) {
                    const int c = lane * 4 + i;
                    const float up = v[i] * h2f(((const uint16_t*) (blob + a.lay.svh[1]))[g * kCols + c]);
                    h[(size_t) (row + r) * ldh + g * kCols + c] =
                        __half_as_ushort(__float2half_rn(swiglu(gate[r * kCols + c], up, a.limit)));
                }
            }
        }
    } else {
        XinHalf in[(NR + 7) / 8];
        for (int j = 0; j < (NR + 7) / 8; ++j)
            if (warp + j * 8 < nc) in[j].h = h + (size_t) (row + warp + j * 8) * ldh;
        hip_scalar_gemv<K2, cb, NR>((const uint32_t*) (blob + a.lay.trellis[2]), a.n_embd / 16,
                              g * 8, 0, a.n_ff, in, (const uint16_t*) (blob + a.lay.suh[2]), nc, sm);
        for (int j = 0; j < (NR + 7) / 8; ++j) {
            const int c = warp + j * 8;
            if (c < nc) block_out(sm.out + c * kCols, (const uint16_t*) (blob + a.lay.svh[2]) + g * kCols,
                                  y + (size_t) (row + c) * ldy + g * kCols);
        }
    }
}
#endif

// set_mix_kernel's share of SetArgs: the fields it reads.  The whole SetArgs (its MixedLayouts ~3.9 KB) beside KMix
// made 5.8 KB of kernel parameters - over the 4 KB Pascal (sm_6x) allows, so a Pascal build stopped there (#479;
// Volta and newer take 32 KB).  The same values, the same arithmetic: the same bits everywhere.
struct KSetMix {
    const unsigned long long* eptr;
    const int* bounds;
    int row0, n_embd, n_ff;
    float limit;
};
static KSetMix ksetmix(const SetArgs& a) { return KSetMix{a.eptr, a.bounds, a.row0, a.n_embd, a.n_ff, a.limit}; }
static_assert(sizeof(KSetMix) + sizeof(KMix) + 6 * sizeof(void*) + 3 * sizeof(int) <= 4096,
              "set_mix_kernel's parameters must fit the 4 KB Pascal (sm_6x) allows");

// hip_set_kernel for a mixed-precision layer: expert e's blob at a.eptr[e], each part at its class's K
template <int cb, bool gate_up>
__global__ void __launch_bounds__(kThreads) set_mix_kernel(const KSetMix a, KMix mx, const float* x, int ldx,
                                                        const int* idx, uint16_t* h, int ldh,
                                                        float* y, int ldy) {
    __shared__ __align__(16) MixSmem sm;
    __shared__ float gate[kTok * kCols];
    const int e = blockIdx.z, g = blockIdx.y, warp = threadIdx.x >> 5;
    const int start = a.bounds[e], end = a.bounds[e + 1];
    const int row = start - a.row0 + (int) blockIdx.x * kTok;
    const int nc = min(kTok, end - start - (int) blockIdx.x * kTok);
    if (nc <= 0) return;
    const unsigned long long ptr = a.eptr[e];
    const uint8_t* blob = blob_at(ptr);
    const int c = mix_cls(mx, ptr);
    if constexpr (gate_up) {
        Xin in;
        if (warp < nc) in.f = x + (size_t) idx[row + warp] * ldx;
        const int kg = mx.k2[c][0], ku = mx.k2[c][1];
        mix_gemv<cb>(kg, (const uint32_t*) (blob + mx.tr[c][0]), a.n_ff / 16, g * 8, 0, a.n_embd, in,
                     (const uint16_t*) (blob + mx.suh[c][0]), nc, sm);
        if (warp < nc)
            block_out(mix_out(kg, sm) + warp * kCols, (const uint16_t*) (blob + mx.svh[c][0]) + g * kCols,
                      gate + warp * kCols);
        __syncthreads();
        mix_gemv<cb>(ku, (const uint32_t*) (blob + mx.tr[c][1]), a.n_ff / 16, g * 8, 0, a.n_embd, in,
                     (const uint16_t*) (blob + mx.suh[c][1]), nc, sm);
        if (warp < nc) {
            const int lane = threadIdx.x & 31;
            const float* out = mix_out(ku, sm);
            float v[4];
            for (int i = 0; i < 4; ++i) v[i] = out[warp * kCols + lane * 4 + i];
            had128(v, lane);
            for (int i = 0; i < 4; ++i) {
                const int cc = lane * 4 + i;
                const float up = v[i] * h2f(((const uint16_t*) (blob + mx.svh[c][1]))[g * kCols + cc]);
                h[(size_t) (row + warp) * ldh + g * kCols + cc] =
                    __half_as_ushort(__float2half_rn(swiglu(gate[warp * kCols + cc], up, a.limit)));
            }
        }
    } else {
        XinHalf in;
        if (warp < nc) in.h = h + (size_t) (row + warp) * ldh;
        const int kd = mx.k2[c][2];
        mix_gemv<cb>(kd, (const uint32_t*) (blob + mx.tr[c][2]), a.n_embd / 16, g * 8, 0, a.n_ff, in,
                     (const uint16_t*) (blob + mx.suh[c][2]), nc, sm);
        if (warp < nc)
            block_out(mix_out(kd, sm) + warp * kCols, (const uint16_t*) (blob + mx.svh[c][2]) + g * kCols,
                      y + (size_t) (row + warp) * ldy + g * kCols);
    }
}

// ---------------------------------------------------------------- the prompt path on RDNA matrix cores
// gfx11's v_wmma_f32_16x16x16_f16: hip_set_kernel's work with NR (16 or 32) routed rows a block - each weight tile
// decoded once for all of them - and the products on the matrix cores.  A warp's decoded tile goes through LDS into
// A's layout (lane m and m + 16: output m's 16 inputs); each 16 activations of the slice are a B (lane n and n + 16:
// activation n's 16 inputs); D's element i is output 2i + lane / 16 of the tile for activation lane % 16.  The host
// uses this layout on gfx11 and, through the MFMA branch below, on gfx950; the gfx12 implementation follows below.
// All use EXL3_WMMA_ROWS 16 or 32 (by default 16). The decode and verify kernels keep
// block_gemv (their bits are the token path's).
// Volta / Turing (sm_70 .. sm_75: no mma.m16n8k16, so not the tensor-core kernels below) run the same kernel on
// nvcuda::wmma's 16x16x16 FP16 product with F32 sums: A the warp's decoded tile from wt (row-major, output by input),
// B 16 activations' slice from xb (col-major: an activation's inputs in a row), D stored col-major into out - the same
// operands as gfx11's, the fragments loaded by the library instead of by hand (wt's pitch 12 words: wmma's ldm is a
// multiple of 8 halves; the 8 rows a store takes stay on distinct banks).  wmma_now(): sm_7x unless
// MAYA_EXL3_WMMA=0.
constexpr int kXS = kCols + 8;   // an activation's pitch in xb (halves: 2-way LDS reads)
#if defined(MAYA_USE_HIP)
constexpr int kWtP = 9;          // wt's pitch, words a decoded output row (8 + 1: banks)
#else
constexpr int kWtP = 12;
#endif
// gfx11's own pitch: 12 words, so a decoded output row is two 16-byte loads (ds_load_b128) instead of eight single
// words, its rows still on distinct banks for the eight a phase takes
constexpr int kWtP11 = 12;
template <int K2, int NR>
struct WmmaSmem {   // (out, xb and wt at the same offsets for every K2: the mixed kernel keeps one for all classes)
    static constexpr bool kUnion = false;
    float out[NR * kCols];
    __half xb[2 * NR * kXS];
    uint32_t wt[kWarps * 16 * (kWtP > kWtP11 ? kWtP : kWtP11)];   // a warp's decoded tile by output, 8 words a row
    uint32_t stage[kWarps * 4 * K2];
};
// gfx11's shaped kernels: out over xb (out is written only once every warp has read xb's last chunk), so a block's
// LDS no longer caps the waves a SIMD below what its registers allow (a 32-row gate / up block: 57 -> 41 KB, with the
// gate in registers 24 KB; two blocks a WGP were 4 waves a SIMD)
template <int K2, int NR, bool NoStage = false>
struct WmmaSmem11 {
    static constexpr bool kUnion = true;
    union {
        float out[NR * kCols];
        __half xb[2 * NR * kXS];
    };
    uint32_t wt[kWarps * 16 * kWtP11];
    uint32_t stage[NoStage ? 1 : kWarps * 4 * K2];
};
#if defined(MAYA_USE_HIP) && defined(__GFX11__)
#define EXL3_WMMA 1
typedef _Float16 exl3_h16 __attribute__((ext_vector_type(16)));
typedef float exl3_f8 __attribute__((ext_vector_type(8)));
typedef uint32_t exl3_u8 __attribute__((ext_vector_type(8)));
#endif
#if !defined(MAYA_USE_HIP) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700 && __CUDA_ARCH__ < 800
#define EXL3_WMMA_V70 1
#endif
// CDNA 4 (gfx950): v_mfma_f32_16x16x16_f16 on the wave64 - the wave's two logical warps' tiles are two products
#if defined(MAYA_USE_HIP) && defined(__gfx950__)
#define EXL3_MFMA 1
typedef _Float16 exl3_h4 __attribute__((ext_vector_type(4)));
typedef float exl3_f4 __attribute__((ext_vector_type(4)));
typedef uint32_t exl3_u2 __attribute__((ext_vector_type(2)));
#endif

// RDNA4's WMMA has eight FP16 inputs per lane and a different accumulator layout.
// Keep compressed weight words in registers; decode only the tile being consumed.
// Padded activation rows retain 8-byte alignment for two exact 64-bit LDS loads.
// Numerical contract: the EXL3 weights, FP16 operands (including chunk_store's activation rounding),
// and FP32 accumulation are the same formats as block_gemv's RDNA4 DOT2 path. WMMA groups the products
// and additions differently from DOT2's partial accumulators and warp reduction, so rounding and
// low output bits can differ. Full-model routing can amplify those differences in later layers.
// Bitwise equality with the DOT2 path is therefore not the accuracy contract; the existing
// CPU-reference tolerances, finite checks and output guards remain the operator contract.
#if defined(MAYA_USE_HIP) && defined(__GFX12__)
#define EXL3_WMMA_RDNA4 1
typedef _Float16 rdna4_h8 __attribute__((ext_vector_type(8)));
typedef float rdna4_f8 __attribute__((ext_vector_type(8)));
constexpr int kRdna4Stride = kCols + 4;
template <int NR> struct Rdna4Smem {
    __half xb[NR * kRdna4Stride];
    float out[NR * kCols];
};
__device__ __forceinline__ rdna4_h8 rdna4_load_operand(const __half* p, bool valid) {
    if (!valid) return rdna4_h8{};
    const uint2 lo = *reinterpret_cast<const uint2*>(p);
    const uint2 hi = *reinterpret_cast<const uint2*>(p + 4);
    return __builtin_bit_cast(rdna4_h8, make_uint4(lo.x, lo.y, hi.x, hi.y));
}
template <int K2>
__device__ __forceinline__ uint32_t rdna4_tile_word(const uint32_t (&w)[Words<K2>::R], int index) {
    index %= Words<K2>::W;
    const uint32_t lo = __shfl_sync(0xffffffffu, w[0], index & 31);
    if constexpr (Words<K2>::R > 1) {
        const uint32_t hi = __shfl_sync(0xffffffffu, w[1], index & 31);
        return index < 32 ? lo : hi;
    }
    return lo;
}
template <int K2, int cb, int Rows, class Input>
__device__ void rdna4_block_wmma(const uint32_t* tr, int ld, int tc0, int k0, int k1, const Input (&x)[Rows / kWarps],
                              const uint16_t* suh, int nc, Rdna4Smem<Rows>& sm) {
    constexpr int W = Words<K2>::W, R = Words<K2>::R;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, col = lane & 15;
    const int kh = (lane >> 4) * 8;
    const size_t stride = (size_t) ld * W;
    rdna4_f8 acc[Rows / 16] = {};
    for (int q = k0; q < k1; q += kCols) {
#pragma unroll
        for (int j = 0; j < Rows / kWarps; ++j) {
            const int row = warp + j * kWarps;
            if (row < nc) {
                float v[4], scales[4];
                chunk_load(x[j], suh, q, lane, v, scales);
                chunk_store(v, scales, lane, sm.xb + row * kRdna4Stride);
            }
        }
        __syncthreads();
        uint32_t words[8][R];
        load_tiles<K2>(tr + ((size_t) (q / 16) * ld + tc0 + warp) * W, stride, lane, words);
#pragma unroll
        for (int step = 0; step < 8; ++step) {
            rdna4_h8 av, bv;
#pragma unroll
            for (int pair = 0; pair < 4; ++pair) {
                const int row = kh + pair * 2;
                const int p = (col & 7) * 32 + (col & 8) / 2 + (row & 6) * 4 + (row & 8) / 4;
                // K2 = twice the bitrate, including half-integer codes.
                const int b0 = (p + 257) * K2 / 2 - 16, b2 = (p + 258) * K2 / 2;
                const int i0 = b0 >> 5, i2 = (b2 - 1) >> 5, shift = (i2 + 1) * 32 - b2;
                const uint32_t lo = rdna4_tile_word<K2>(words[step], i0), hi = rdna4_tile_word<K2>(words[step], i2);
                const uint32_t bits = h2u(decode2h<cb>(fsh(hi, lo, shift + (K2 + 1) / 2) & 0xffffu, fsh(hi, lo, shift) & 0xffffu));
                bv[2 * pair] = __builtin_bit_cast(_Float16, (uint16_t) bits);
                bv[2 * pair + 1] = __builtin_bit_cast(_Float16, (uint16_t) (bits >> 16));
            }
#pragma unroll
            for (int m = 0; m < Rows / 16; ++m) {
                av = rdna4_load_operand(sm.xb + (m * 16 + col) * kRdna4Stride + step * 16 + kh, m * 16 + col < nc);
                acc[m] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(av, bv, acc[m]);
            }
        }
        __syncthreads();
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int row = 8 * (lane >> 4) + i;
#pragma unroll
        for (int m = 0; m < Rows / 16; ++m)
            if (m * 16 + row < nc) sm.out[(m * 16 + row) * kCols + warp * 16 + col] = acc[m][i];
    }
    __syncthreads();
}

#endif

// block_gemv for nc <= NR activations (warp w loads activations w, w + 8, ..: in[j] the one at w + 8 j):
// sm.out[n * kCols + o]
template <int K2, int cb, int KS, int NR, bool Perm = false, bool OneXs = false, class Input, class Smem>
__device__ void block_gemm_w(const uint32_t* __restrict__ tr, int ld, int tc0, int k0, int k1, const Input (&in)[NR / 8],
                             const uint16_t* __restrict__ suh, int nc, Smem& sm) {
#if defined(EXL3_WMMA_RDNA4)
    rdna4_block_wmma<K2, cb, NR>(tr, ld, tc0, k0, k1, in, suh, nc, sm);
#elif defined(EXL3_WMMA)
    static_assert(K2 <= KS, "the shared memory's stage holds K2 words a lane");
    constexpr int W = Words<K2>::W, R = Words<K2>::R, NJ = NR / 8, NB = NR / 16;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, g = lane >> 2, t = lane & 3, m = lane & 15;
    const size_t sstride = (size_t) ld * W;
    const uint32_t* tile = tr + ((size_t) (k0 / 16) * ld + tc0 + warp) * W;
    uint32_t* st = sm.stage + warp * W;
    uint32_t* wt = sm.wt + warp * 16 * kWtP11;
    const int nq = (k1 - k0) / kCols;
    uint32_t wc[8][R], wn[8][R];
    if constexpr (std::is_same_v<Input, XinPreRot>) {
        // Pre-rotated FP16 input (DS4_PREROT_DOWN): load 8-byte uint2 chunks straight into xb,
        // skipping suh loads, FP16<->FP32 conversion, and had128 across all output-column blocks.
        uint2 xh[NJ];
        load_tiles<K2>(tile, sstride, lane, wc);
#pragma unroll
        for (int j = 0; j < NJ; ++j)
            if (warp + 8 * j < nc) xh[j] = prerot_load_u2(in[j], k0, lane);
        exl3_f8 c[NB];
#pragma unroll
        for (int b = 0; b < NB; ++b) c[b] = exl3_f8{};
        for (int q = 0; q < nq; ++q) {
            __half* xq = sm.xb + (q & 1) * (NR * kXS);
#pragma unroll
            for (int j = 0; j < NJ; ++j)
                if (warp + 8 * j < nc)
                    *reinterpret_cast<uint2*>(xq + (warp + 8 * j) * kXS + lane * 4) = xh[j];
            __syncthreads();
            if (q + 1 < nq) {
                load_tiles<K2>(tile + (size_t) (q + 1) * 8 * sstride, sstride, lane, wn);
#pragma unroll
                for (int j = 0; j < NJ; ++j)
                    if (warp + 8 * j < nc) xh[j] = prerot_load_u2(in[j], k0 + (q + 1) * kCols, lane);
            }
#pragma unroll
            for (int s = 0; s < 8; ++s) {
                uint32_t f[4];
                slice_frags<K2, cb, Perm>(wc[s], st, lane, f);
                wt[g * kWtP11 + t] = f[0];
                wt[g * kWtP11 + 4 + t] = f[1];
                wt[(g + 8) * kWtP11 + t] = f[2];
                wt[(g + 8) * kWtP11 + 4 + t] = f[3];
                __syncwarp();
                const uint4* wr = reinterpret_cast<const uint4*>(wt + m * kWtP11);
                const uint4 w0 = wr[0], w1 = wr[1];
                const exl3_u8 aw = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};
                __syncwarp();
                const exl3_h16 a = __builtin_bit_cast(exl3_h16, aw);
#pragma unroll
                for (int b = 0; b < NB; ++b) {
                    const uint4* xr = reinterpret_cast<const uint4*>(xq + (b * 16 + m) * kXS + s * 16);
                    const uint4 x0 = xr[0], x1 = xr[1];
                    const exl3_u8 bw = {x0.x, x0.y, x0.z, x0.w, x1.x, x1.y, x1.z, x1.w};
                    c[b] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, __builtin_bit_cast(exl3_h16, bw), c[b]);
                }
            }
#pragma unroll
            for (int s = 0; s < 8; ++s)
#pragma unroll
                for (int r = 0; r < R; ++r) wc[s][r] = wn[s][r];
        }
        if constexpr (Smem::kUnion) __syncthreads();
#pragma unroll
        for (int b = 0; b < NB; ++b)
            if (b * 16 + m < nc)
#pragma unroll
                for (int i = 0; i < 8; ++i) sm.out[(b * 16 + m) * kCols + warp * 16 + 2 * i + (lane >> 4)] = c[b][i];
        __syncthreads();
        return;
    } else {
    float xv[NJ][4], xs[OneXs ? 1 : NJ][4];   // (OneXs: suh is the same for every row - one copy, its registers freed)
    load_tiles<K2>(tile, sstride, lane, wc);
#pragma unroll
    for (int j = 0; j < NJ; ++j)
        if (warp + 8 * j < nc) chunk_load(in[j], suh, k0, lane, xv[j], xs[OneXs ? 0 : j]);
    exl3_f8 c[NB];
#pragma unroll
    for (int b = 0; b < NB; ++b) c[b] = exl3_f8{};
    for (int q = 0; q < nq; ++q) {
        __half* xq = sm.xb + (q & 1) * (NR * kXS);
#pragma unroll
        for (int j = 0; j < NJ; ++j)
            if (warp + 8 * j < nc) chunk_store(xv[j], xs[OneXs ? 0 : j], lane, xq + (warp + 8 * j) * kXS);
        __syncthreads();
        if (q + 1 < nq) {
            load_tiles<K2>(tile + (size_t) (q + 1) * 8 * sstride, sstride, lane, wn);
#pragma unroll
            for (int j = 0; j < NJ; ++j)
                if (warp + 8 * j < nc) chunk_load(in[j], suh, k0 + (q + 1) * kCols, lane, xv[j], xs[OneXs ? 0 : j]);
        }
#pragma unroll
        for (int s = 0; s < 8; ++s) {
            uint32_t f[4];
            slice_frags<K2, cb, Perm>(wc[s], st, lane, f);
            // f: outputs g (f[0], f[1]) and g + 8 (f[2], f[3]), inputs 2t, 2t + 1 (f[0], f[2]) / 2t + 8, 2t + 9
            wt[g * kWtP11 + t] = f[0];
            wt[g * kWtP11 + 4 + t] = f[1];
            wt[(g + 8) * kWtP11 + t] = f[2];
            wt[(g + 8) * kWtP11 + 4 + t] = f[3];
            __syncwarp();
            const uint4* wr = reinterpret_cast<const uint4*>(wt + m * kWtP11);   // (two ds_load_b128: 16-byte rows)
            const uint4 w0 = wr[0], w1 = wr[1];
            const exl3_u8 aw = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};
            __syncwarp();   // (wt: the next slice's)
            const exl3_h16 a = __builtin_bit_cast(exl3_h16, aw);
#pragma unroll
            for (int b = 0; b < NB; ++b) {   // (activations past nc: whatever xb holds - their outputs are not written)
                // (an activation's 16 inputs: two ds_load_b128 - xb's rows are 272 bytes, a slice 32)
                const uint4* xr = reinterpret_cast<const uint4*>(xq + (b * 16 + m) * kXS + s * 16);
                const uint4 x0 = xr[0], x1 = xr[1];
                const exl3_u8 bw = {x0.x, x0.y, x0.z, x0.w, x1.x, x1.y, x1.z, x1.w};
                c[b] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, __builtin_bit_cast(exl3_h16, bw), c[b]);
            }
        }
#pragma unroll
        for (int s = 0; s < 8; ++s)
#pragma unroll
            for (int r = 0; r < R; ++r) wc[s][r] = wn[s][r];
    }
    if constexpr (Smem::kUnion) __syncthreads();   // (out over xb: every warp past its last chunk)
#pragma unroll
    for (int b = 0; b < NB; ++b)
        if (b * 16 + m < nc)
#pragma unroll
            for (int i = 0; i < 8; ++i) sm.out[(b * 16 + m) * kCols + warp * 16 + 2 * i + (lane >> 4)] = c[b][i];
    __syncthreads();
    }
#elif defined(EXL3_MFMA)
    // Each logical warp decodes its tile into wt as on gfx11; the wave (warps w0, w0 + 1) then multiplies both: A
    // (lane L: output L % 16, inputs 4 (L / 16) ..) from wt, B (lane L: activation L % 16, the same inputs) from xb, D
    // (lane L: outputs 4 (L / 16) + i, activation L % 16).
    static_assert(K2 <= KS, "the shared memory's stage holds K2 words a lane");
    constexpr int W = Words<K2>::W, R = Words<K2>::R, NJ = NR / 8, NB = NR / 16;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, g = lane >> 2, t = lane & 3;
    const int m = threadIdx.x & 15, kq = (threadIdx.x >> 4) & 3, w0 = warp & ~1;
    const size_t sstride = (size_t) ld * W;
    const uint32_t* tile = tr + ((size_t) (k0 / 16) * ld + tc0 + warp) * W;
    uint32_t* st = sm.stage + warp * W;
    uint32_t* wt = sm.wt + warp * 16 * kWtP;
    const int nq = (k1 - k0) / kCols;
    uint32_t wc[8][R], wn[8][R];
    float xv[NJ][4], xs[NJ][4];
    load_tiles<K2>(tile, sstride, lane, wc);
#pragma unroll
    for (int j = 0; j < NJ; ++j)
        if (warp + 8 * j < nc) chunk_load(in[j], suh, k0, lane, xv[j], xs[j]);
    exl3_f4 c[2][NB];
#pragma unroll
    for (int u = 0; u < 2; ++u)
#pragma unroll
        for (int b = 0; b < NB; ++b) c[u][b] = exl3_f4{};
    for (int q = 0; q < nq; ++q) {
        __half* xq = sm.xb + (q & 1) * (NR * kXS);
#pragma unroll
        for (int j = 0; j < NJ; ++j)
            if (warp + 8 * j < nc) chunk_store(xv[j], xs[j], lane, xq + (warp + 8 * j) * kXS);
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
            wt[g * kWtP + t] = f[0];
            wt[g * kWtP + 4 + t] = f[1];
            wt[(g + 8) * kWtP + t] = f[2];
            wt[(g + 8) * kWtP + 4 + t] = f[3];
            __syncwarp();
            exl3_h4 a[2];
#pragma unroll
            for (int u = 0; u < 2; ++u) {
                const uint32_t* wr = sm.wt + ((w0 + u) * 16 + m) * kWtP + 2 * kq;
                a[u] = __builtin_bit_cast(exl3_h4, exl3_u2{wr[0], wr[1]});
            }
            __syncwarp();   // (wt: the next slice's)
#pragma unroll
            for (int b = 0; b < NB; ++b) {   // (activations past nc: whatever xb holds - their outputs are not written)
                const uint32_t* xr = reinterpret_cast<const uint32_t*>(xq + (b * 16 + m) * kXS + s * 16) + 2 * kq;
                const exl3_h4 bx = __builtin_bit_cast(exl3_h4, exl3_u2{xr[0], xr[1]});
#pragma unroll
                for (int u = 0; u < 2; ++u) c[u][b] = __builtin_amdgcn_mfma_f32_16x16x16f16(a[u], bx, c[u][b], 0, 0, 0);
            }
        }
#pragma unroll
        for (int s = 0; s < 8; ++s)
#pragma unroll
            for (int r = 0; r < R; ++r) wc[s][r] = wn[s][r];
    }
#pragma unroll
    for (int b = 0; b < NB; ++b)
        if (b * 16 + m < nc)
#pragma unroll
            for (int u = 0; u < 2; ++u)
#pragma unroll
                for (int i = 0; i < 4; ++i) sm.out[(b * 16 + m) * kCols + (w0 + u) * 16 + 4 * kq + i] = c[u][b][i];
    __syncthreads();
#elif defined(EXL3_WMMA_V70)
    namespace wm = nvcuda::wmma;
    static_assert(K2 <= KS, "the shared memory's stage holds K2 words a lane");
    constexpr int W = Words<K2>::W, R = Words<K2>::R, NJ = NR / 8, NB = NR / 16;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, g = lane >> 2, t = lane & 3;
    const size_t sstride = (size_t) ld * W;
    const uint32_t* tile = tr + ((size_t) (k0 / 16) * ld + tc0 + warp) * W;
    uint32_t* st = sm.stage + warp * W;
    uint32_t* wt = sm.wt + warp * 16 * kWtP;
    const int nq = (k1 - k0) / kCols;
    uint32_t wc[8][R], wn[8][R];
    float xv[NJ][4], xs[NJ][4];
    load_tiles<K2>(tile, sstride, lane, wc);
#pragma unroll
    for (int j = 0; j < NJ; ++j)
        if (warp + 8 * j < nc) chunk_load(in[j], suh, k0, lane, xv[j], xs[j]);
    wm::fragment<wm::accumulator, 16, 16, 16, float> c[NB];
#pragma unroll
    for (int b = 0; b < NB; ++b) wm::fill_fragment(c[b], 0.0f);
    for (int q = 0; q < nq; ++q) {
        __half* xq = sm.xb + (q & 1) * (NR * kXS);
#pragma unroll
        for (int j = 0; j < NJ; ++j)
            if (warp + 8 * j < nc) chunk_store(xv[j], xs[j], lane, xq + (warp + 8 * j) * kXS);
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
            wt[g * kWtP + t] = f[0];
            wt[g * kWtP + 4 + t] = f[1];
            wt[(g + 8) * kWtP + t] = f[2];
            wt[(g + 8) * kWtP + 4 + t] = f[3];
            __syncwarp();
            wm::fragment<wm::matrix_a, 16, 16, 16, __half, wm::row_major> a;
            wm::load_matrix_sync(a, reinterpret_cast<const __half*>(wt), 2 * kWtP);
#pragma unroll
            for (int b = 0; b < NB; ++b) {   // (activations past nc: whatever xb holds - their outputs are not used)
                wm::fragment<wm::matrix_b, 16, 16, 16, __half, wm::col_major> bx;
                wm::load_matrix_sync(bx, xq + b * 16 * kXS + s * 16, kXS);
                wm::mma_sync(c[b], a, bx, c[b]);
            }
            __syncwarp();   // (wt: the next slice's)
        }
#pragma unroll
        for (int s = 0; s < 8; ++s)
#pragma unroll
            for (int r = 0; r < R; ++r) wc[s][r] = wn[s][r];
    }
#pragma unroll
    for (int b = 0; b < NB; ++b)
        wm::store_matrix_sync(sm.out + b * 16 * kCols + warp * 16, c[b], kCols, wm::mem_col_major);
    __syncthreads();
#endif
}

// a block's rows [row, row + nc) of one expert (gemm(r, in): part r's NR-row product, its out): gate / up into h
// through the clamped swiglu, or down into y - hip_set_kernel's arithmetic around the product
template <int NR, bool gate_up, bool GateReg = false, bool PreRot = false, bool FusedAcc = false,
          class Args, class Gemm>
__device__ __forceinline__ void set_rows_w(const Args& a, Gemm&& gemm, const uint16_t* svh0, const uint16_t* svh1,
                                           const uint16_t* svh2, const float* x, int ldx, const int* idx, uint16_t* h,
                                           int ldh, float* y, int ldy, int row, int nc, int g, float* gate,
                                           const uint16_t* suh2 = nullptr) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    auto load_vec4 = [&](const uint16_t* base, float (&out)[4]) {
        const uint16_t* p = base + g * kCols + lane * 4;
        if (((uintptr_t) p & 7u) == 0u) {
            const uint2 u = *reinterpret_cast<const uint2*>(p);
            const __half2* h2 = reinterpret_cast<const __half2*>(&u);
            const float2 f0 = __half22float2(h2[0]);
            const float2 f1 = __half22float2(h2[1]);
            out[0] = f0.x; out[1] = f0.y; out[2] = f1.x; out[3] = f1.y;
        } else {
#pragma unroll
            for (int i = 0; i < 4; ++i) out[i] = h2f(p[i]);
        }
    };
    auto store_h4 = [&](int rr, float (&outv)[4], const float (&sd)[4]) {
        uint16_t* dst = h + (size_t) (row + rr) * ldh + g * kCols + lane * 4;
        if constexpr (PreRot) {
#pragma unroll
            for (int i = 0; i < 4; ++i) outv[i] *= sd[i];
            had128(outv, lane);
            // Caller (can_prerot_down) guarantees h is 8-byte aligned and (ldh & 3) == 0.
            uint2 u;
            __half2* h2 = reinterpret_cast<__half2*>(&u);
            h2[0] = __floats2half2_rn(outv[0], outv[1]);
            h2[1] = __floats2half2_rn(outv[2], outv[3]);
            *reinterpret_cast<uint2*>(dst) = u;
            return;
        }
#pragma unroll
        for (int i = 0; i < 4; ++i) dst[i] = __half_as_ushort(__float2half_rn(outv[i]));
    };
    if constexpr (gate_up && GateReg) {   // (the gate in the lane's registers, no LDS for it)
        Xin in[NR / 8];
#pragma unroll
        for (int j = 0; j < NR / 8; ++j)
            if (warp + 8 * j < nc) in[j].f = x + (size_t) idx[row + warp + 8 * j] * ldx;
        float gr[NR / kWarps][4];
        const float* o = gemm(0, in);
#pragma unroll
        for (int j = 0; j < NR / kWarps; ++j)
            if (warp + kWarps * j < nc) block_out_r(o + (warp + kWarps * j) * kCols, svh0 + g * kCols, gr[j]);
        __syncthreads();
        o = gemm(1, in);
        float sd[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float s1[4];
        load_vec4(svh1, s1);
        if constexpr (PreRot) load_vec4(suh2, sd);
#pragma unroll
        for (int j = 0; j < NR / kWarps; ++j) {
            const int rr = warp + kWarps * j;
            if (rr >= nc) continue;
            float v[4], outv[4];
            for (int i = 0; i < 4; ++i) v[i] = o[rr * kCols + lane * 4 + i];
            had128(v, lane);
            for (int i = 0; i < 4; ++i) outv[i] = swiglu(gr[j][i], v[i] * s1[i], a.limit);
            store_h4(rr, outv, sd);
        }
    } else if constexpr (gate_up) {
        Xin in[NR / 8];
#pragma unroll
        for (int j = 0; j < NR / 8; ++j)
            if (warp + 8 * j < nc) in[j].f = x + (size_t) idx[row + warp + 8 * j] * ldx;
        const float* o = gemm(0, in);
        for (int rr = warp; rr < nc; rr += kWarps) block_out(o + rr * kCols, svh0 + g * kCols, gate + rr * kCols);
        __syncthreads();
        o = gemm(1, in);
        float sd[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float s1[4];
        load_vec4(svh1, s1);
        if constexpr (PreRot) load_vec4(suh2, sd);
        for (int rr = warp; rr < nc; rr += kWarps) {
            float v[4], outv[4];
            for (int i = 0; i < 4; ++i) v[i] = o[rr * kCols + lane * 4 + i];
            had128(v, lane);
            for (int i = 0; i < 4; ++i) {
                const int cc = lane * 4 + i;
                outv[i] = swiglu(gate[rr * kCols + cc], v[i] * s1[i], a.limit);
            }
            store_h4(rr, outv, sd);
        }
    } else {
        using InT = typename std::conditional<PreRot, XinPreRot, XinHalf>::type;
        InT in[NR / 8];
#pragma unroll
        for (int j = 0; j < NR / 8; ++j)
            if (warp + 8 * j < nc) in[j].h = h + (size_t) (row + warp + 8 * j) * ldh;
        const float* o = gemm(2, in);
        for (int rr = warp; rr < nc; rr += kWarps) {
            if constexpr (FusedAcc) {
                const int tok = a.acc_tok[row + rr];
                const float w = a.acc_w[row + rr];
                block_out_acc(o + rr * kCols, svh2 + g * kCols, w, y + (size_t) tok * ldy + g * kCols);
            } else {
                block_out(o + rr * kCols, svh2 + g * kCols, y + (size_t) (row + rr) * ldy + g * kCols);
            }
        }
    }
}

template <int K2, int cb, bool gate_up, int NR, bool Perm, bool Shaped = false, bool PreRot = false,
          bool FusedAcc = false>
__device__ __forceinline__ void wmma_set_body(const KSet& a, const float* x, int ldx, const int* idx, uint16_t* h,
                                              int ldh, float* y, int ldy) {
#if defined(EXL3_WMMA_RDNA4)
    __shared__ __align__(16) Rdna4Smem<NR> sm;
#else
    // (wmma: 256-bit aligned operands; the shaped kernels: out over xb)
    constexpr bool kNoStage = (Perm && (K2 == 4 || K2 == 5 || K2 == 6)) || (K2 == 8);
    __shared__ __align__(32) typename std::conditional<Shaped, WmmaSmem11<K2, NR, kNoStage>, WmmaSmem<K2, NR>>::type sm;
#endif
    // the shaped kernels' 32-row blocks: the gate in registers (-13 to -15 % kernel time from 128 rows a set); their
    // 16-row blocks keep it in LDS (in registers 1-8 rows a set lost up to 2 %)
    constexpr bool kGateReg = Shaped && NR >= 32;
    __shared__ float gate[(Shaped && (kGateReg || !gate_up)) ? 1 : NR * kCols];
    const int e = blockIdx.z, g = blockIdx.y;
    const int start = a.bounds[e], end = a.bounds[e + 1];
    const int row = start - a.row0 + (int) blockIdx.x * NR;
    const int nc = min(NR, end - start - (int) blockIdx.x * NR);
    if (nc <= 0) return;
    const uint8_t* blob = a.eptr != nullptr ? (const uint8_t*) (uintptr_t) a.eptr[e]
                                            : (a.wbase + (size_t) e * a.stride);
    auto gemm = [&](int r, const auto& in) -> const float* {
        const int ld = r < 2 ? a.n_ff / 16 : a.n_embd / 16, k1 = r < 2 ? a.n_embd : a.n_ff;
        block_gemm_w<K2, cb, K2, NR, Perm, Shaped>((const uint32_t*) (blob + a.lay.trellis[r]), ld, g * 8, 0, k1, in,
                                           (const uint16_t*) (blob + a.lay.suh[r]), nc, sm);
        return sm.out;
    };
    const uint16_t* suh2 = PreRot && gate_up ? (const uint16_t*) (blob + a.lay.suh[2]) : nullptr;
    set_rows_w<NR, gate_up, kGateReg, PreRot, FusedAcc>(
        a, gemm, (const uint16_t*) (blob + a.lay.svh[0]), (const uint16_t*) (blob + a.lay.svh[1]),
        (const uint16_t*) (blob + a.lay.svh[2]), x, ldx, idx, h, ldh, y, ldy, row, nc, g, gate, suh2);
}
template <int K2, int cb, bool gate_up, int NR, bool Perm = false>
__global__ void __launch_bounds__(kThreads) wmma_set_kernel(KSet a, const float* x, int ldx, const int* idx,
                                                         uint16_t* h, int ldh, float* y, int ldy) {
    wmma_set_body<K2, cb, gate_up, NR, Perm>(a, x, ldx, idx, h, ldh, y, ldy);
}
#if defined(MAYA_USE_HIP)
// gfx11's shaped prompt kernels (wmma_shape): the same, with the compiler fitting the registers to 8 waves a SIMD
template <int K2, int cb, bool gate_up, int NR, bool Perm, bool PreRot = false, bool FusedAcc = false>
__global__ void __launch_bounds__(kThreads) __attribute__((amdgpu_waves_per_eu(8)))
wmma_set8_kernel(KSet a, const float* x, int ldx, const int* idx, uint16_t* h, int ldh, float* y, int ldy) {
    wmma_set_body<K2, cb, gate_up, NR, Perm, true, PreRot, FusedAcc>(a, x, ldx, idx, h, ldh, y, ldy);
}
// ... 64-row blocks fitted to 6 waves a SIMD: their LDS (~41 KB) lets three blocks a WGP run, 6 waves, and the decoded
// tile feeds four activation tiles (-7 to -12 % kernel time from 128 rows a set against 32-row blocks at 8 waves)
template <int K2, int cb, bool gate_up, int NR, bool Perm, bool PreRot = false, bool FusedAcc = false>
__global__ void __launch_bounds__(kThreads) __attribute__((amdgpu_waves_per_eu(6)))
wmma_set6_kernel(KSet a, const float* x, int ldx, const int* idx, uint16_t* h, int ldh, float* y, int ldy) {
    wmma_set_body<K2, cb, gate_up, NR, Perm, true, PreRot, FusedAcc>(a, x, ldx, idx, h, ldh, y, ldy);
}
#endif

template <int cb, bool gate_up, int NR>
__global__ void __launch_bounds__(kThreads) wmma_set_mix_kernel(KSetMix a, KMix mx, const float* x, int ldx,
                                                             const int* idx, uint16_t* h, int ldh, float* y,
                                                             int ldy) {
#if defined(EXL3_WMMA_RDNA4)
    __shared__ __align__(16) Rdna4Smem<NR> sm;
#else
    __shared__ __align__(16) WmmaSmem<8, NR> sm;
#endif
    __shared__ float gate[NR * kCols];
    const int e = blockIdx.z, g = blockIdx.y;
    const int start = a.bounds[e], end = a.bounds[e + 1];
    const int row = start - a.row0 + (int) blockIdx.x * NR;
    const int nc = min(NR, end - start - (int) blockIdx.x * NR);
    if (nc <= 0) return;
    const unsigned long long ptr = a.eptr[e];
    const uint8_t* blob = blob_at(ptr);
    const int c = mix_cls(mx, ptr);
    auto gemm = [&](int r, const auto& in) -> const float* {
        const int ld = r < 2 ? a.n_ff / 16 : a.n_embd / 16, k1 = r < 2 ? a.n_embd : a.n_ff;
        const uint32_t* tr = (const uint32_t*) (blob + mx.tr[c][r]);
        const uint16_t* suh = (const uint16_t*) (blob + mx.suh[c][r]);
        switch (mx.k2[c][r]) {
        case 2: block_gemm_w<2, cb, 8, NR>(tr, ld, g * 8, 0, k1, in, suh, nc, sm); break;
        case 4: block_gemm_w<4, cb, 8, NR>(tr, ld, g * 8, 0, k1, in, suh, nc, sm); break;
        case 6: block_gemm_w<6, cb, 8, NR>(tr, ld, g * 8, 0, k1, in, suh, nc, sm); break;
        default: block_gemm_w<8, cb, 8, NR>(tr, ld, g * 8, 0, k1, in, suh, nc, sm); break;
        }
        return sm.out;
    };
    set_rows_w<NR, gate_up>(a, gemm, (const uint16_t*) (blob + mx.svh[c][0]), (const uint16_t*) (blob + mx.svh[c][1]),
                            (const uint16_t*) (blob + mx.svh[c][2]), x, ldx, idx, h, ldh, y, ldy, row, nc, g, gate);
}

template <int K2, int cb>
__global__ void __launch_bounds__(kThreads) hip_rows_kernel(Mat m, const uint16_t* x, int ldx, int rows,
                                                         float* y, int ldy, float beta) {
    __shared__ __align__(16) BlockSmem<K2> sm;
    const int row = blockIdx.x * kTok, g = blockIdx.y, warp = threadIdx.x >> 5;
    const int nc = min(kTok, rows - row);
    XinHalf in;
    if (warp < nc) in.h = x + (size_t) (row + warp) * ldx;
    block_gemv<K2, cb>(m.trellis, m.ld > 0 ? m.ld : m.n / 16, g * 8, 0, m.k, in, m.suh, nc, sm);
    if (warp < nc) {
        const int lane = threadIdx.x & 31;
        float v[4];
        for (int i = 0; i < 4; ++i) v[i] = sm.out[warp * kCols + lane * 4 + i];
        had128(v, lane);
        for (int i = 0; i < 4; ++i) {
            const int c = g * kCols + lane * 4 + i;
            float* dst = y + (size_t) (row + warp) * ldy + c;
            const float value = v[i] * h2f(m.svh[c]);
            *dst = beta == 0.0f ? value : value + beta * *dst;
        }
    }
}
#if defined(MAYA_USE_HIP)
static const char* hip_scalar_env(const char* internal, const char* maya, const char* native) {
    const char* v = std::getenv(internal);
    if (v == nullptr) v = std::getenv(maya);
    return v != nullptr ? v : std::getenv(native);
}
// RDNA4 only for now. Each launch thread caches capability per visible device, not a workstation GPU ID.
static bool hip_scalar_device() {
    thread_local int known[64] = {};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) return false;
    if (known[dev] == 0) {
        cudaDeviceProp p{};
        known[dev] = cudaGetDeviceProperties(&p, dev) == cudaSuccess &&
                     std::strncmp(p.gcnArchName, "gfx12", 5) == 0 ? 2 : 1;
    }
    return known[dev] == 2;
}
template <int K2, int cb, bool GU>
static bool hip_scalar_set(const SetArgs& a, const float* x, int ldx, const int* idx, uint16_t* h, int ldh,
                            float* y, int ldy, cudaStream_t s) {
    // Only the tested integer 3/4-bit mul1 layouts. Mixed and other layouts retain their original path.
    if constexpr ((K2 == 6 || K2 == 8) && cb == 2) {
        const int mode = hip_scalar::mode(hip_scalar_env("MAYA_EXL3_HIP_SCALAR_ROWS",
            "MAYA_EXL3_HIP_SCALAR_ROWS", "EXL3_HIP_SCALAR_ROWS"));
        if (mode == 8 || !hip_scalar_device()) return false;
        int gu_min = 48, down_min = 128;
        if (mode == -1) {
            gu_min = hip_scalar::cutoff(hip_scalar_env("MAYA_EXL3_HIP_SCALAR_GU_MIN_ROWS",
                "MAYA_EXL3_HIP_SCALAR_GU_MIN_ROWS", "EXL3_HIP_SCALAR_GU_MIN_ROWS"), gu_min);
            down_min = hip_scalar::cutoff(hip_scalar_env("MAYA_EXL3_HIP_SCALAR_DOWN_MIN_ROWS",
                "MAYA_EXL3_HIP_SCALAR_DOWN_MIN_ROWS", "EXL3_HIP_SCALAR_DOWN_MIN_ROWS"), down_min);
        }
        const int nr = hip_scalar::rows(mode, GU, a.max_rows, gu_min, down_min);
        if (nr == 8) return false;
        const dim3 grid((a.max_rows + nr - 1) / nr, (GU ? a.n_ff : a.n_embd) / kCols, a.n_exp);
        if (nr == 12) hip_scalar_set_kernel<K2, cb, GU, 12><<<grid, kThreads, 0, s>>>(kset(a), x, ldx, idx, h, ldh, y, ldy);
        else if (nr == 16) hip_scalar_set_kernel<K2, cb, GU, 16><<<grid, kThreads, 0, s>>>(kset(a), x, ldx, idx, h, ldh, y, ldy);
        else hip_scalar_set_kernel<K2, cb, GU, 24><<<grid, kThreads, 0, s>>>(kset(a), x, ldx, idx, h, ldh, y, ldy);
        return true;
    }
    return false;
}
#endif
template <int K2, int cb> struct RunHipGateUp {
    static void run(const SetArgs& a, const float* x, int ldx, const int* idx, uint16_t* h, int ldh, cudaStream_t s) {
#if defined(MAYA_USE_HIP)
        if (hip_scalar_set<K2, cb, true>(a, x, ldx, idx, h, ldh, nullptr, 0, s)) return;
#endif
        hip_set_kernel<K2, cb, true><<<dim3((a.max_rows + kTok - 1) / kTok, a.n_ff / kCols, a.n_exp), kThreads, 0, s>>>
            (kset(a), x, ldx, idx, h, ldh, nullptr, 0);
    }
};
template <int K2, int cb> struct RunHipDown {
    static void run(const SetArgs& a, const uint16_t* h, int ldh, float* y, int ldy, cudaStream_t s) {
#if defined(MAYA_USE_HIP)
        if (hip_scalar_set<K2, cb, false>(a, nullptr, 0, nullptr, const_cast<uint16_t*>(h), ldh, y, ldy, s)) return;
#endif
        hip_set_kernel<K2, cb, false><<<dim3((a.max_rows + kTok - 1) / kTok, a.n_embd / kCols, a.n_exp), kThreads, 0, s>>>
            (kset(a), nullptr, 0, nullptr, const_cast<uint16_t*>(h), ldh, y, ldy);
    }
};
template <int K2, int cb> struct RunHipRows {
    static void run(const Mat& m, const uint16_t* x, int ldx, int rows, float* y, int ldy, float beta, cudaStream_t s) {
        hip_rows_kernel<K2, cb><<<dim3((rows + kTok - 1) / kTok, m.n / kCols), kThreads, 0, s>>>
            (m, x, ldx, rows, y, ldy, beta);
    }
};
#if defined(MAYA_USE_HIP)
// Returns the default minimum output-block count on gfx11 when EXL3_WMMA != 0, or 0 on non-gfx11/disabled devices.
// On HIP RDNA3/3.5, multiProcessorCount reports WGPs (CU/2): RX 7900 XT has 42 WGPs (-> 48) and 8060S has 20 (-> 32).
static int wmma_gfx11_min_blk() {
    static const bool off = std::getenv("EXL3_WMMA") != nullptr && std::atoi(std::getenv("EXL3_WMMA")) == 0;
    static int min_blk_cache[64] = {};
    int dev = -1;
    if (off || cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) return 0;
    if (min_blk_cache[dev] == 0) {
        cudaDeviceProp p{};
        if (cudaGetDeviceProperties(&p, dev) == cudaSuccess && std::strncmp(p.gcnArchName, "gfx11", 5) == 0)
            min_blk_cache[dev] = p.multiProcessorCount >= 32 ? 48 : 32;
        else
            min_blk_cache[dev] = -1;
    }
    return min_blk_cache[dev] > 0 ? min_blk_cache[dev] : 0;
}

static int wmma_shape_dense_min_blk() {
    static const bool off = std::getenv("EXL3_WMMA_SHAPE") != nullptr && std::atoi(std::getenv("EXL3_WMMA_SHAPE")) == 0;
    if (off) return 0;
    return wmma_gfx11_min_blk();
}

template <int K2, int cb, int NR, bool Perm>
__device__ __forceinline__ void wmma_mv_body(Mat m, const float* x, size_t x_cs, float* y, size_t y_cs,
                                             const float* bias, float alpha, int ncol, const int* skip) {
#if defined(EXL3_WMMA_RDNA4)
    __shared__ __align__(16) Rdna4Smem<NR> sm;
#else
    constexpr bool kNoStage = (Perm && (K2 == 4 || K2 == 5 || K2 == 6)) || (K2 == 8);
    __shared__ __align__(32) WmmaSmem11<K2, NR, kNoStage> sm;
#endif
    if (skip != nullptr && *skip != 0) return;
    constexpr int NJ = NR / 8;
    const int c0 = blockIdx.x * NR, nc = min(NR, ncol - c0), warp = threadIdx.x >> 5;
    Xin in[NJ];
#pragma unroll
    for (int j = 0; j < NJ; ++j)
        if (warp + j * 8 < nc) in[j].f = x + (size_t) (c0 + warp + j * 8) * x_cs;
    block_gemm_w<K2, cb, K2, NR, Perm, true>(m.trellis, m.ld > 0 ? m.ld : m.n / 16, blockIdx.y * 8, 0, m.k, in, m.suh, nc, sm);
    const float* block_bias = bias != nullptr ? bias + blockIdx.y * kCols : nullptr;
#pragma unroll
    for (int j = 0; j < NJ; ++j) {
        const int r = warp + j * 8;
        if (r < nc) epilogue(sm.out + r * kCols, m.svh + blockIdx.y * kCols, alpha, block_bias, y + (size_t) (c0 + r) * y_cs + blockIdx.y * kCols);
    }
}
template <int K2, int cb, int NR = 16, bool Perm = false>
__global__ void __launch_bounds__(kThreads) wmma_mv_kernel(Mat m, const float* x, size_t x_cs, float* y, size_t y_cs, const float* bias, float alpha, int ncol, const int* skip) {
    wmma_mv_body<K2, cb, NR, Perm>(m, x, x_cs, y, y_cs, bias, alpha, ncol, skip);
}
template <int K2, int cb, int NR, bool Perm>
__global__ void __launch_bounds__(kThreads) __attribute__((amdgpu_waves_per_eu(8)))
wmma_mv8_kernel(Mat m, const float* x, size_t x_cs, float* y, size_t y_cs, const float* bias, float alpha, int ncol, const int* skip) {
    wmma_mv_body<K2, cb, NR, Perm>(m, x, x_cs, y, y_cs, bias, alpha, ncol, skip);
}
template <int K2, int cb> struct RunWmmaMv {
    static void run(const Mat& m, const float* x, size_t x_cs, float* y, size_t y_cs, const float* bias, float alpha, int ncol, const int* skip, cudaStream_t s) {
        const int nblk = m.n / kCols;
        if constexpr (K2 == 4 || K2 == 5 || K2 == 6 || K2 == 8) {
            if (const int min_blk = wmma_shape_dense_min_blk(); min_blk > 0) {
                if (ncol >= 32 && ((ncol + 31) / 32) * nblk >= min_blk) {
                    wmma_mv8_kernel<K2, cb, 32, true><<<dim3((ncol + 31) / 32, nblk), kThreads, 0, s>>>(m, x, x_cs, y, y_cs, bias, alpha, ncol, skip);
                    return;
                }
                wmma_mv8_kernel<K2, cb, 16, true><<<dim3((ncol + 15) / 16, nblk), kThreads, 0, s>>>(m, x, x_cs, y, y_cs, bias, alpha, ncol, skip);
                return;
            }
        }
        wmma_mv_kernel<K2, cb, 16, false><<<dim3((ncol + 15) / 16, nblk), kThreads, 0, s>>>(m, x, x_cs, y, y_cs, bias, alpha, ncol, skip);
    }
};

template <int K2, int cb, int NR, bool Perm>
__device__ __forceinline__ void wmma_rows_body(Mat m, const uint16_t* x, int ldx, int rows, float* y, int ldy, float beta) {
#if defined(EXL3_WMMA_RDNA4)
    __shared__ __align__(16) Rdna4Smem<NR> sm;
#else
    constexpr bool kNoStage = (Perm && (K2 == 4 || K2 == 5 || K2 == 6)) || (K2 == 8);
    __shared__ __align__(32) WmmaSmem11<K2, NR, kNoStage> sm;
#endif
    constexpr int NJ = NR / 8;
    const int row = blockIdx.x * NR, nc = min(NR, rows - row), warp = threadIdx.x >> 5;
    XinHalf in[NJ];
#pragma unroll
    for (int j = 0; j < NJ; ++j)
        if (warp + j * 8 < nc) in[j].h = x + (size_t) (row + warp + j * 8) * ldx;
    block_gemm_w<K2, cb, K2, NR, Perm, true>(m.trellis, m.ld > 0 ? m.ld : m.n / 16, blockIdx.y * 8, 0, m.k, in, m.suh, nc, sm);
#pragma unroll
    for (int j = 0; j < NJ; ++j) {
        const int r = warp + j * 8;
        if (r < nc) {
            const int lane = threadIdx.x & 31;
            float v[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) v[i] = sm.out[r * kCols + lane * 4 + i];
            had128(v, lane);
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int c = blockIdx.y * kCols + lane * 4 + i;
                float* dst = y + (size_t) (row + r) * ldy + c;
                const float value = v[i] * h2f(m.svh[c]);
                *dst = beta == 0.0f ? value : value + beta * *dst;
            }
        }
    }
}
template <int K2, int cb, int NR = 16, bool Perm = false>
__global__ void __launch_bounds__(kThreads) wmma_rows_kernel(Mat m, const uint16_t* x, int ldx, int rows, float* y, int ldy, float beta) {
    wmma_rows_body<K2, cb, NR, Perm>(m, x, ldx, rows, y, ldy, beta);
}
template <int K2, int cb, int NR, bool Perm>
__global__ void __launch_bounds__(kThreads) __attribute__((amdgpu_waves_per_eu(8)))
wmma_rows8_kernel(Mat m, const uint16_t* x, int ldx, int rows, float* y, int ldy, float beta) {
    wmma_rows_body<K2, cb, NR, Perm>(m, x, ldx, rows, y, ldy, beta);
}
template <int K2, int cb, int NR, bool Perm>
__global__ void __launch_bounds__(kThreads) __attribute__((amdgpu_waves_per_eu(6)))
wmma_rows6_kernel(Mat m, const uint16_t* x, int ldx, int rows, float* y, int ldy, float beta) {
    wmma_rows_body<K2, cb, NR, Perm>(m, x, ldx, rows, y, ldy, beta);
}
template <int K2, int cb> struct RunWmmaRows {
    static void run(const Mat& m, const uint16_t* x, int ldx, int rows, float* y, int ldy, float beta, cudaStream_t s) {
        const int nblk = m.n / kCols;
        if constexpr (K2 == 4 || K2 == 5 || K2 == 6 || K2 == 8) {
            if (const int min_blk = wmma_shape_dense_min_blk(); min_blk > 0) {
                static const int force_nr = []() {
                    const char* v = std::getenv("EXL3_WMMA_GEMM_NR");
                    return v && *v ? std::atoi(v) : 0;
                }();
                int nr = force_nr;
                if (nr != 16 && nr != 32 && nr != 64) {
                    if (rows >= 128 && ((rows + 63) / 64) * nblk >= min_blk) nr = 64;
                    else if (rows >= 32 && ((rows + 31) / 32) * nblk >= min_blk) nr = 32;
                    else nr = 16;
                }
                if (nr == 64) wmma_rows6_kernel<K2, cb, 64, true><<<dim3((rows + 63) / 64, nblk), kThreads, 0, s>>>(m, x, ldx, rows, y, ldy, beta);
                else if (nr == 32) wmma_rows8_kernel<K2, cb, 32, true><<<dim3((rows + 31) / 32, nblk), kThreads, 0, s>>>(m, x, ldx, rows, y, ldy, beta);
                else wmma_rows8_kernel<K2, cb, 16, true><<<dim3((rows + 15) / 16, nblk), kThreads, 0, s>>>(m, x, ldx, rows, y, ldy, beta);
                return;
            }
        }
        wmma_rows_kernel<K2, cb, 16, false><<<dim3((rows + 15) / 16, nblk), kThreads, 0, s>>>(m, x, ldx, rows, y, ldy, beta);
    }
};
#endif

// ---------------------------------------------------------------- dispatch
// F(K2, cb) for K 1..8 (K2 = 2 K) and the three codebooks, and for the half-integer K 1.5 / 2.5 / 3.5 (K2 3, 5, 7)
// with mul1 - exllamav3 1.6 writes no other codebook for them; any other pair is refused (false: nothing launched)
template <template <int, int> class F, typename... A>
bool dispatch(int K2, int cb, A&&... args) {
#define EXL3_CASE(KK)                                                    \
    case KK:                                                             \
        if (cb == 2) F<KK, 2>::run(std::forward<A>(args)...);            \
        else if (cb == 1) F<KK, 1>::run(std::forward<A>(args)...);       \
        else F<KK, 0>::run(std::forward<A>(args)...);                    \
        return true;
#define EXL3_HALF(KK)                                                    \
    case KK:                                                             \
        if (cb != 2) return false;                                       \
        F<KK, 2>::run(std::forward<A>(args)...);                         \
        return true;
    if (cb < 0 || cb > 2) return false;
    switch (K2) {
        EXL3_CASE(2) EXL3_CASE(4) EXL3_CASE(6) EXL3_CASE(8) EXL3_CASE(10) EXL3_CASE(12) EXL3_CASE(14) EXL3_CASE(16)
        EXL3_HALF(3) EXL3_HALF(5) EXL3_HALF(7)
        default: return false;
    }
#undef EXL3_HALF
#undef EXL3_CASE
}

#if !defined(MAYA_USE_HIP)
// K = 6 (W = 48 words: w0_reg in lanes 0..31, w1_reg in lanes 0..15): exact frag8_int<6> windows via warp shuffle, no stage smem
__device__ __forceinline__ void k12_v2_states6_shfl(uint32_t w0_reg, uint32_t w1_reg, int lane, uint32_t (&s)[8]) {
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

// Low-register K2=12 (K=6) rolling-slice-prefetch mv kernel with single-pass support up to 32 tokens.
// Preserves exact slice order s_abs=0..nq*8-1 and exact split S reduction -> 0 bit diffs vs mv_kernel<12, cb>.
template <int Tokens, bool StageSmem>
struct SmemK12 {
    union {
        struct {
            __half xb[2 * Tokens * kCols];
            uint32_t stage[StageSmem ? kWarps * 48 : 1];
        };
        float out[Tokens * kCols];
    };
};

template <int cb, int Tokens, int PF, bool StageSmem, int MinB>
__global__ void __launch_bounds__(kThreads, MinB) mv_kernel_k12_v2(const KBatch b) {
    __shared__ __align__(16) SmemK12<Tokens, StageSmem> sm;
    __shared__ int last;
    int ji = 0;
    while ((int) blockIdx.x >= b.blk_end[ji]) ++ji;
    const KJob& J = b.j[ji];
    if (b.skip != nullptr) {
        exl3_pdl_wait();
        if (*b.skip) return;
    }
    const int nc = J.nc;
    const int local = (int) blockIdx.x - (ji > 0 ? b.blk_end[ji - 1] : 0);
    const int g = local / J.S, sp = local % J.S;
    const int k0 = sp * J.kr, k1 = min(J.k, k0 + J.kr);
    const int lane = threadIdx.x & 31, warp = EXL3_WARP(), g_l = lane >> 2, t = lane & 3;

#if defined(EXL3_TC)
    constexpr int W = 48;
    const size_t sstride = (size_t) J.ld * W;
    const uint32_t* tile = J.tr + ((size_t) (k0 / 16) * J.ld + (g * 8 + warp)) * W;
    const int nq = (k1 - k0) / kCols;
    const int n_slices = nq * 8;
    if constexpr (MinB >= 5) exl3_pdl_wait();
    uint32_t pf[PF][2];
#pragma unroll
    for (int d = 0; d < PF; ++d) {
        if (d < n_slices) {
            const uint32_t* p = tile + (size_t) d * sstride + lane;
            pf[d][0] = __ldcs(p);
            pf[d][1] = lane < 16 ? __ldcs(p + 32) : 0u;
        }
    }
    // PDL2: weight prefetch above is read-only; wait for preceding activation writes before reading J.xf/J.xq.
    if constexpr (MinB < 5) exl3_pdl_wait();
    constexpr int n_batches = (Tokens + 7) / 8;
    float c[n_batches][4];
#pragma unroll
    for (int bt = 0; bt < n_batches; ++bt) c[bt][0] = c[bt][1] = c[bt][2] = c[bt][3] = 0.0f;

    for (int q = 0; q < nq; ++q) {
        __half* xq = sm.xb + (q & 1) * (Tokens * kCols);
        for (int act = warp; act < nc; act += kWarps) {
            Xin xa;
            if (J.xf != nullptr) xa.f = J.xf + act * J.xf_cs;
            else xa.q = (const Q81*) ((const uint8_t*) J.xq + act * J.xq_cs);
            float xvl[4], xsl[4];
            chunk_load(xa, J.suh, k0 + q * kCols, lane, xvl, xsl);
            chunk_store(xvl, xsl, lane, xq + act * kCols);
        }
        __syncthreads();
        for (int sb = 0; sb < 8; sb += PF) {
#pragma unroll
            for (int d = 0; d < PF; ++d) {
                const int s = sb + d;
                const int abs_s = q * 8 + s;
                const uint32_t w0 = pf[d][0], w1 = pf[d][1];
                if (abs_s + PF < n_slices) {
                    const uint32_t* p = tile + (size_t) (abs_s + PF) * sstride + lane;
                    pf[d][0] = __ldcs(p);
                    pf[d][1] = lane < 16 ? __ldcs(p + 32) : 0u;
                }
                uint32_t f[4];
                if constexpr (StageSmem) {
                    uint32_t* st = sm.stage + warp * 48;
                    __syncwarp();
                    st[lane] = w0;
                    if (lane < 16) st[32 + lane] = w1;
                    __syncwarp();
                    frag8_int<6, cb, false>(st, lane, f);
                } else {
                    uint32_t st[8];
                    k12_v2_states6_shfl(w0, w1, lane, st);
                    decode_states<cb, false>(st, f);
                }
#pragma unroll
                for (int bt = 0; bt < n_batches; ++bt) {
                    const int rb = bt * 8;
                    uint32_t b0 = 0u, b1 = 0u;
                    if (rb + g_l < nc) {
                        const __half* xr = xq + (rb + g_l) * kCols + s * 16 + 2 * t;
                        b0 = *reinterpret_cast<const uint32_t*>(xr);
                        b1 = *reinterpret_cast<const uint32_t*>(xr + 8);
                    }
                    mma_f32(c[bt], f[0], f[2], f[1], f[3], b0, b1);
                }
            }
        }
    }
    __syncthreads();
#pragma unroll
    for (int bt = 0; bt < n_batches; ++bt) {
        const int rb = bt * 8;
        const int o = warp * 16 + g_l;
        if (rb + 2 * t < nc) {
            sm.out[(rb + 2 * t) * kCols + o] = c[bt][0];
            sm.out[(rb + 2 * t) * kCols + o + 8] = c[bt][2];
        }
        if (rb + 2 * t + 1 < nc) {
            sm.out[(rb + 2 * t + 1) * kCols + o] = c[bt][1];
            sm.out[(rb + 2 * t + 1) * kCols + o + 8] = c[bt][3];
        }
    }
    __syncthreads();
#endif

    const float* bias = J.bias != nullptr ? J.bias + g * kCols : nullptr;
    if (J.S == 1) {
        exl3_pdl_trigger();
        for (int act = warp; act < nc; act += kWarps)
            epilogue(sm.out + act * kCols, J.svh + g * kCols, J.alpha, bias, J.y + act * J.y_cs + g * kCols);
        return;
    }
    {
        const int half = threadIdx.x >> 7, col = threadIdx.x & 127;
        for (int act = half; act < nc; act += 2)
            J.part[((size_t) act * J.S + sp) * J.n + g * kCols + col] = sm.out[act * kCols + col];
    }
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0) last = atomicAdd(&J.cnt[g], 1u) == (unsigned) (J.S - 1);
    __syncthreads();
    if (!last) return;
    __threadfence();
    {
        const int half = threadIdx.x >> 7, col = threadIdx.x & 127;
        for (int act = half; act < nc; act += 2) {
            const float* p = J.part + (size_t) act * J.S * J.n + g * kCols + col;
            float sum = 0.0f;
            int i = 0;
            for (; i + 4 <= J.S; i += 4) {
                const float v0 = *(volatile const float*) (p + (size_t) (i + 0) * J.n);
                const float v1 = *(volatile const float*) (p + (size_t) (i + 1) * J.n);
                const float v2 = *(volatile const float*) (p + (size_t) (i + 2) * J.n);
                const float v3 = *(volatile const float*) (p + (size_t) (i + 3) * J.n);
                sum = (((sum + v0) + v1) + v2) + v3;
            }
            for (; i < J.S; ++i) sum += *(volatile const float*) (p + (size_t) i * J.n);
            sm.out[act * kCols + col] = sum;
        }
    }
    __syncthreads();
    exl3_pdl_trigger();
    for (int act = warp; act < nc; act += kWarps)
        epilogue(sm.out + act * kCols, J.svh + g * kCols, J.alpha, bias, J.y + act * J.y_cs + g * kCols);
    if (threadIdx.x == 0) J.cnt[g] = 0u;
}
#endif

#if !defined(MAYA_USE_HIP)
using Exl3LaunchHook = void (*)(const void* kernel, dim3 grid, dim3 block, size_t smem, cudaStream_t s,
                                int n, const unsigned short* sizes, void* const* vals);
Exl3LaunchHook g_exl3_launch_hook = nullptr;

// Per-device PDL eligibility for EXL3 decode kernels (cc >= 9.0, opt-out via EXL3_PDL=0 or DS4_PDL=0).
inline bool exl3_pdl_on() {
#if defined(CUDART_VERSION) && CUDART_VERSION >= 12030
    static const bool env_on = [] {
        if (const char* e = std::getenv("EXL3_PDL"); e != nullptr && std::atoi(e) == 0) return false;
        if (const char* e = std::getenv("DS4_PDL"); e != nullptr && std::atoi(e) == 0) return false;
        return true;
    }();
    if (!env_on) return false;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) return false;
    static std::atomic<int8_t> cached[64];
    int8_t v = cached[dev].load(std::memory_order_relaxed);
    if (v == 0) {
        int maj = 0;
        const bool ok = cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess && maj >= 9;
        v = ok ? 1 : -1;
        cached[dev].store(v, std::memory_order_relaxed);
    }
    return v > 0;
#else
    return false;
#endif
}

template <class... P, class... A>
inline void exl3_launch(void (*kernel)(P...), dim3 grid, dim3 block, size_t smem, cudaStream_t s, A&&... args) {
    if (g_exl3_launch_hook != nullptr) {
        std::tuple<P...> staged(std::forward<A>(args)...);
        const unsigned short sz[sizeof...(P)] = {(unsigned short) sizeof(P)...};
        void* vp[sizeof...(P)];
        [&]<size_t... I>(std::index_sequence<I...>) {
            ((vp[I] = &std::get<I>(staged)), ...);
        }(std::index_sequence_for<P...>{});
        const void* kp = nullptr;
        std::memcpy(&kp, &kernel, sizeof kp);
        g_exl3_launch_hook(kp, grid, block, smem, s, (int) sizeof...(P), sz, vp);
    } else {
#if defined(CUDART_VERSION) && CUDART_VERSION >= 12030
        if (exl3_pdl_on()) {
            cudaLaunchAttribute attr{};
            attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
            attr.val.programmaticStreamSerializationAllowed = 1;
            cudaLaunchConfig_t cfg{};
            cfg.gridDim = grid;
            cfg.blockDim = block;
            cfg.dynamicSmemBytes = smem;
            cfg.stream = s;
            cfg.attrs = &attr;
            cfg.numAttrs = 1;
            cudaLaunchKernelEx(&cfg, kernel, static_cast<P>(std::forward<A>(args))...);
            return;
        }
#endif
        kernel<<<grid, block, smem, s>>>(std::forward<A>(args)...);
    }
}

// Launch hook-compatible without PDL (for host-spinning wait kernels like win_wait_kernel).
template <class... P, class... A>
inline void exl3_launch_nopdl(void (*kernel)(P...), dim3 grid, dim3 block, size_t smem, cudaStream_t s, A&&... args) {
    if (g_exl3_launch_hook != nullptr) {
        std::tuple<P...> staged(std::forward<A>(args)...);
        const unsigned short sz[sizeof...(P)] = {(unsigned short) sizeof(P)...};
        void* vp[sizeof...(P)];
        [&]<size_t... I>(std::index_sequence<I...>) {
            ((vp[I] = &std::get<I>(staged)), ...);
        }(std::index_sequence_for<P...>{});
        const void* kp = nullptr;
        std::memcpy(&kp, &kernel, sizeof kp);
        g_exl3_launch_hook(kp, grid, block, smem, s, (int) sizeof...(P), sz, vp);
    } else {
        kernel<<<grid, block, smem, s>>>(std::forward<A>(args)...);
    }
}

static int cached_dev_major() {
    static std::atomic<int> cache[64];
    int dev = 0;
    cudaGetDevice(&dev);
    if (dev < 0 || dev >= 64) {
        int major = 0;
        cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev);
        return major;
    }
    int m = cache[dev].load(std::memory_order_acquire);
    if (m == 0) {
        cudaDeviceGetAttribute(&m, cudaDevAttrComputeCapabilityMajor, dev);
        cache[dev].store(m > 0 ? m : -1, std::memory_order_release);
    }
    return m > 0 ? m : 0;
}

// mv_kernel_k12_v2 by default only on the cards it was measured on (sm_120 and newer); MAYA_EXL3_MV12_OPT=1 turns it
// on for every sm_80+ card, MAYA_EXL3_MV12_OPT=0 off everywhere. (Other cards keep the generic mv_kernel<12, 2>.)
static bool mv12_opt_on() {
    static const int env = [] {
        const char* v = std::getenv("MAYA_EXL3_MV12_OPT");
        return v == nullptr ? -1 : (std::atoi(v) != 0 ? 1 : 0);
    }();
    if (env >= 0) return env == 1;
    return cached_dev_major() >= 12;
}
#endif

int sm_count();
template <int K2, int cb> struct RunMv {
    static void run(const KBatch& b, int blocks, cudaStream_t s) {
#if defined(MAYA_USE_HIP)
        // A one-row batch needs only one row of accumulators/scratch. Keep the input-split planner
        // and reduction order unchanged; a mixed/multi-row batch always uses the generic kernel.
        // Enabled by default on HIP; DS4_EXL3_MV1=0 is the explicit rollback.
        static const bool enabled = [] { const char* v = std::getenv("DS4_EXL3_MV1"); return !v || std::atoi(v) != 0; }();
        bool single = enabled;
        for (int i = 0; i < b.n && single; ++i) single = b.j[i].nc == 1;
        if (single) { mv_kernel<K2, cb, true><<<blocks, kThreads, 0, s>>>(b); return; }
#endif
#if !defined(MAYA_USE_HIP)
        if constexpr (K2 == 8) {
            static const bool mv8_zb = [] {
                const char* v = std::getenv("MAYA_EXL3_MV8_ZB");
                return v != nullptr && std::atoi(v) != 0;
            }();
            if (mv8_zb && mma_supported()) {
                bool single = true;
                int rblocks = 0;
                for (int q = 0; q < b.n; ++q) {
                    if (b.j[q].nc != 1 || (b.j[q].S > 1 && b.j[q].part == nullptr)) { single = false; break; }
                    if (b.j[q].S > 1) rblocks += b.j[q].n / kCols;
                }
                if (single && rblocks > 0) {
                    exl3_launch(mv_kernel<K2, cb, true, true>, dim3(blocks), dim3(kThreads), 0, s, b);
                    exl3_launch(mv_reduce_kernel, dim3((unsigned) rblocks, 1u), dim3(kCols), 0, s, b);
                    return;
                }
            }
        }
        if constexpr (K2 == 12 && cb == 2) {
            if (mv12_opt_on() && mma_supported()) {
                int max_nc = 1;
                for (int q = 0; q < b.n; ++q) max_nc = std::max(max_nc, b.j[q].nc);
                // On 36-SM cards (e.g. RTX 5060 Ti), 3 blocks/SM = 108/wave spills 112..180 blocks into a 2nd tail wave,
                // whereas 5 blocks/SM = 180/wave runs them in a single wave. MAYA_EXL3_MV12_MINB5 overrides the cutoff.
                static const int minb5_env = [] {
                    const char* v = std::getenv("MAYA_EXL3_MV12_MINB5");
                    return v == nullptr ? -1 : std::atoi(v);
                }();
                const int sms = sm_count();
                const int w3 = (blocks + 3 * sms - 1) / (3 * sms);
                const int w5 = (blocks + 5 * sms - 1) / (5 * sms);
                const bool use_5b = (minb5_env >= 0) ? (minb5_env > 0 && blocks >= minb5_env) : (w5 < w3);
                if (use_5b && max_nc <= 12) {
                    if (max_nc > 8) exl3_launch(mv_kernel_k12_v2<2, 16, 2, true, 5>, dim3(blocks), dim3(kThreads), 0, s, b);
                    else            exl3_launch(mv_kernel_k12_v2<2,  8, 2, true, 5>, dim3(blocks), dim3(kThreads), 0, s, b);
                } else {
                    if (max_nc > 16)     exl3_launch(mv_kernel_k12_v2<2, 32, 2, true, 3>, dim3(blocks), dim3(kThreads), 0, s, b);
                    else if (max_nc > 8) exl3_launch(mv_kernel_k12_v2<2, 16, 4, false, 3>, dim3(blocks), dim3(kThreads), 0, s, b);
                    else                 exl3_launch(mv_kernel_k12_v2<2,  8, 4, false, 3>, dim3(blocks), dim3(kThreads), 0, s, b);
                }
                return;
            }
        }
        exl3_launch(mv_kernel<K2, cb, false>, dim3(blocks), dim3(kThreads), 0, s, b);
#else
        mv_kernel<K2, cb><<<blocks, kThreads, 0, s>>>(b);
#endif
    }
};
// AMD: the experts' launches with their input split (xsplit) - its blocks' z and the kernel that adds them up
#if defined(MAYA_USE_HIP)
#define EXL3_XS(n) (n)
#define EXL3_XS_RED(on, kernel, grid, a, s) \
    if (on) kernel<<<grid, kCols, 0, s>>>(a)
#else
#define EXL3_XS(n) 1u
#define EXL3_XS_RED(on, kernel, grid, a, s) (void) 0
#endif
// (HIP) a window's groups hold at most its T entries: blocks sized for 2 or 4 activations when T is that small - the
// unrolled per-activation code and its registers for 8 go unused otherwise (the same arithmetic each, the same bits)
template <int K2, int cb, class F> void win_tok(int T, F&& f) {
#if defined(MAYA_USE_HIP)
    if (T <= 2) return f(std::integral_constant<int, 2>{});
    if (T <= 4) return f(std::integral_constant<int, 4>{});
#else
    static const bool wt = [] {
        const char* v = std::getenv("MAYA_EXL3_WIN_TOK");
        return v != nullptr && std::atoi(v) != 0;
    }();
    if (wt) {
        if (T <= 2) return f(std::integral_constant<int, 2>{});
        if (T <= 4) return f(std::integral_constant<int, 4>{});
    }
#endif
    (void) T;
    f(std::integral_constant<int, kTok>{});
}
#if defined(MAYA_USE_HIP)
static bool hip_win_prerot_on(int k2_gu, int k2_dn, int cb) {
#if defined(EXL3_SEP_DEV)
    (void) k2_gu; (void) k2_dn; (void) cb;
    return false;
#else
    static const bool on = [] {
        const char* v = std::getenv("DS4_EXL3_WIN_PREROT");
        if (v == nullptr) v = std::getenv("MAYA_EXL3_WIN_PREROT");
        return v != nullptr && std::atoi(v) != 0;
    }();
    return on && !sep_sums() && cb == 2 && (k2_gu == 4 || k2_gu == 5 || k2_gu == 6) &&
           (k2_dn == 4 || k2_dn == 5 || k2_dn == 6);
#endif
}
#endif
template <int K2, int cb> struct RunWin {
    static void run(const KWin& a, int groups, cudaStream_t s) {
#if defined(MAYA_USE_HIP) && !defined(EXL3_SEP_DEV)
        if constexpr (cb == 2 && (K2 == 4 || K2 == 5 || K2 == 6)) {
            if (a.gS < 0) {
                KWin w = a;
                w.gS = -w.gS;
                win_tok<K2, cb>(w.T, [&](auto tk) {
                    const dim3 grid((unsigned) (w.n_ff / kCols), 2u, (unsigned) groups);
                    win_gu_kernel<K2, cb, decltype(tk)::value, true><<<grid, kThreads, 0, s>>>(w);
                });
                return;
            }
        }
#endif
        win_tok<K2, cb>(a.T, [&](auto tk) {
#if defined(EXL3_SEP_DEV)
            const dim3 grid((unsigned) (a.n_ff / kCols), (unsigned) groups, 2u * EXL3_XS(a.gS));
#else
            const dim3 grid((unsigned) (a.n_ff / kCols), 2u, (unsigned) groups);
#endif
#if !defined(MAYA_USE_HIP)
            if (a.gS > 1) {
                const dim3 gsk((unsigned) (a.n_ff / kCols), (unsigned) (2 * a.gS), (unsigned) groups);
                exl3_launch(win_gu_sk_kernel<K2, cb, decltype(tk)::value>, gsk, dim3(kThreads), 0, s, a);
                exl3_launch(win_gu_red_swiglu_kernel, dim3((unsigned) (a.n_ff / kCols), (unsigned) groups), dim3(kCols), 0, s, a);
            } else {
                exl3_launch(win_gu_kernel<K2, cb, decltype(tk)::value>, grid, dim3(kThreads), 0, s, a);
            }
#else
            win_gu_kernel<K2, cb, decltype(tk)::value><<<grid, kThreads, 0, s>>>(a);
#endif
        });
        EXL3_XS_RED(a.gS > 1, win_gu_red_kernel, dim3((unsigned) (a.n_ff / kCols), (unsigned) groups), a, s);
        EXL3_WIN_SWIGLU(a, groups, s);
    }
};
template <int K2, int cb> struct RunWinDown {
    static void run(const KWin& a, int groups, cudaStream_t s) {
#if defined(MAYA_USE_HIP) && !defined(EXL3_SEP_DEV)
        if constexpr (cb == 2 && (K2 == 4 || K2 == 5 || K2 == 6)) {
            if (a.gS < 0) {
                KWin w = a;
                w.gS = -w.gS;
                win_tok<K2, cb>(w.T, [&](auto tk) {
                    const dim3 grid((unsigned) (w.n_embd / kCols), (unsigned) groups, 1u);
                    win_down_kernel<K2, cb, decltype(tk)::value, true><<<grid, kThreads, 0, s>>>(w);
                });
                return;
            }
        }
#endif
        win_tok<K2, cb>(a.T, [&](auto tk) {
            const dim3 grid((unsigned) (a.n_embd / kCols), (unsigned) groups, EXL3_XS((unsigned) a.dS));
#if !defined(MAYA_USE_HIP)
            exl3_launch(win_down_kernel<K2, cb, decltype(tk)::value>, grid, dim3(kThreads), 0, s, a);
#else
            win_down_kernel<K2, cb, decltype(tk)::value><<<grid, kThreads, 0, s>>>(a);
#endif
        });
        EXL3_XS_RED(a.dS > 1, win_down_red_kernel, dim3((unsigned) (a.n_embd / kCols), (unsigned) groups), a, s);
    }
};
template <int K2, int cb> struct RunGU {
    static void run(const KMoe& a, cudaStream_t s) {
        const dim3 grid((unsigned) (a.n_ff / kCols), (unsigned) a.k, 2u * EXL3_XS(a.gS));
#if !defined(MAYA_USE_HIP)
        if constexpr (K2 == 6 && cb == 2) {
            static const int k6_kcoop = [] {
                const char* v = std::getenv("MAYA_EXL3_K6_KCOOP");
                return v != nullptr ? std::atoi(v) : 0;
            }();
            if (k6_kcoop > 0 && mma_supported() && (a.n_embd % 512) == 0 && (a.n_ff % 128) == 0 && a.k <= 8) {
                const int gs = (k6_kcoop >= 2 && (a.n_embd % 1024) == 0) ? 2 : 1;
                const size_t part_used = (size_t) a.k * 2 * gs * a.n_ff;
                const size_t prerot_need = (size_t) a.k * 2 * a.n_embd;
                if (part_used + prerot_need <= (size_t) (2u << 20)) {
                    KMoe a2 = a;
                    a2.gS = gs;
                    a2.gkr = a.n_embd / gs;
                    a2.prerot_off = part_used;
                    exl3_launch_nopdl(moe_prerot_gu_fast_kernel, dim3((unsigned) (a.n_embd / 128), (unsigned) a.k, 2u), dim3(32), 0, s, a2);
                    exl3_launch_nopdl(moe_k6_kcoop_kernel<false, 4, 8>, dim3((unsigned) (a.n_ff / 64), (unsigned) a.k, 2u * (unsigned) gs), dim3(128), 0, s, a2);
                    exl3_launch_nopdl(moe_gu_epilogue_cuda_kernel, dim3((unsigned) (a.n_ff / kCols), (unsigned) a.k), dim3(kCols), 0, s, a2);
                    return;
                }
            }
        }
        if (a.gS > 1) {
            const dim3 gsk((unsigned) (a.n_ff / kCols), (unsigned) a.k, (unsigned) (2 * a.gS));
            exl3_launch(moe_gate_up_sk_kernel<K2, cb>, gsk, dim3(kThreads), 0, s, a);
            exl3_launch(moe_gu_red_swiglu_kernel, dim3((unsigned) (a.n_ff / kCols), (unsigned) a.k), dim3(kCols), 0, s, a);
        } else {
            exl3_launch(moe_gate_up_kernel<K2, cb>, grid, dim3(kThreads), 0, s, a);
        }
#else
        if constexpr (cb == 2 && (K2 == 4 || K2 == 5 || K2 == 6)) {
            if (a.gS < 0) {
                KMoe m = a;
                m.gS = -m.gS;
                moe_gate_up_kernel<K2, cb, true><<<dim3((unsigned) (m.n_ff / kCols), (unsigned) m.k, 2u), kThreads, 0, s>>>(m);
                return;
            }
        }
        moe_gate_up_kernel<K2, cb><<<grid, kThreads, 0, s>>>(a);
#endif
        EXL3_XS_RED(a.gS > 1, moe_gu_red_kernel, dim3((unsigned) (a.n_ff / kCols), (unsigned) a.k), a, s);
        EXL3_MOE_SWIGLU(a, s);
    }
};
template <int K2, int cb> struct RunDown {
    static void run(const KMoe& a, cudaStream_t s, cudaEvent_t sh_ready) {
        const dim3 grid((unsigned) (a.n_embd / kCols), (unsigned) a.k, EXL3_XS((unsigned) a.dS));
#if !defined(MAYA_USE_HIP)
        if constexpr (K2 == 6 && cb == 2) {
            static const int k6_kcoop = [] {
                const char* v = std::getenv("MAYA_EXL3_K6_KCOOP");
                return v != nullptr ? std::atoi(v) : 0;
            }();
            if (k6_kcoop > 0 && a.pre_rot_down && mma_supported() && (a.n_ff % 512) == 0 && (a.n_embd % 128) == 0 && a.k <= 8) {
                const int ds = (k6_kcoop == 2 && (a.n_ff % 1024) == 0) ? 2 : 1;
                if ((size_t) a.k * ds * a.n_embd <= (size_t) (2u << 20)) {
                    KMoe a2 = a;
                    a2.dS = ds;
                    a2.dkr = a.n_ff / ds;
                    exl3_launch_nopdl(moe_k6_kcoop_kernel<true, 4, 8>, dim3((unsigned) (a.n_embd / 64), (unsigned) a.k, (unsigned) ds), dim3(128), 0, s, a2);
                    if (sh_ready != nullptr) cudaStreamWaitEvent(s, sh_ready, 0);
                    exl3_launch_nopdl(moe_down_combine_cuda_kernel, dim3((unsigned) (a.n_embd / kCols)), dim3(kThreads), 0, s, a2);
                    return;
                }
            }
        }
        if (sh_ready != nullptr) cudaStreamWaitEvent(s, sh_ready, 0);
        exl3_launch(moe_down_kernel<K2, cb>, grid, dim3(kThreads), 0, s, a);
#else
        if (sh_ready != nullptr) cudaStreamWaitEvent(s, sh_ready, 0);
        if constexpr (cb == 2 && (K2 == 4 || K2 == 5 || K2 == 6)) {
            if (a.gS < 0) {
                KMoe m = a;
                m.gS = -m.gS;
                moe_down_kernel<K2, cb, true><<<dim3((unsigned) (m.n_embd / kCols), (unsigned) m.k, 1u), kThreads, 0, s>>>(m);
                return;
            }
        }
        moe_down_kernel<K2, cb><<<grid, kThreads, 0, s>>>(a);
#endif
        EXL3_XS_RED(a.dS > 1, moe_down_red_kernel, dim3((unsigned) (a.n_embd / kCols), (unsigned) a.k), a, s);
        EXL3_MOE_COMBINE(a, s);
    }
};
template <int K2, int cb> struct RunRows {
    static void run(const Mat& m, uint16_t* dst, bool bf16, cudaStream_t s) {
#if !defined(MAYA_USE_HIP)
        static std::atomic<unsigned long long> carved{0};
        int dev = 0;
        if (cudaGetDevice(&dev) == cudaSuccess && dev >= 0 && dev < 64 &&
            !((carved.load(std::memory_order_relaxed) >> dev) & 1ull)) {
            if (cudaFuncSetAttribute(recon_rows_kernel<K2, cb>,
                                     cudaFuncAttributePreferredSharedMemoryCarveout, 100) != cudaSuccess) {
                cudaGetLastError();
            }
            carved.fetch_or(1ull << dev, std::memory_order_relaxed);
        }
#endif
        recon_rows_kernel<K2, cb><<<dim3((unsigned) (m.n / kCols), (unsigned) (m.k / kCols)), kThreads, 0, s>>>(
            m.trellis, m.ld > 0 ? m.ld : m.n / 16, m.suh, m.svh, m.k, dst, bf16);
    }
};
#if !defined(MAYA_USE_HIP)
template <int K2, int cb> struct RunGemm {
    static void run(const tc::GArgs& a, int max_rows, int cols, int n_exp, cudaStream_t s) {
        static const int force_bm = [] {
            const char* e = std::getenv("DS4_EXL3_BM");
            return e != nullptr ? std::atoi(e) : 0;
        }();
        if constexpr (K2 <= 8) {
            if (a.pre_rot_down) {
                const int bm = force_bm == 16 ? 16 : (force_bm == 32 ? 32 : (force_bm == 64 ? 64 : (max_rows <= 16 ? 16 : 32)));
                if (bm == 32) {
                    const dim3 grid((unsigned) (cols / kCols), (unsigned) ((max_rows + 31) / 32), (unsigned) n_exp);
                    tc::gemm_kernel<K2, cb, 32, true, true><<<grid, kThreads, 0, s>>>(a);
                } else if (bm == 16) {
                    const dim3 grid((unsigned) ((max_rows + 15) / 16), (unsigned) (cols / kCols), (unsigned) n_exp);
                    tc::gemm_kernel<K2, cb, 16, true, false><<<grid, kThreads, 0, s>>>(a);
                } else {
                    const dim3 grid((unsigned) ((max_rows + 63) / 64), (unsigned) (cols / kCols), (unsigned) n_exp);
                    tc::gemm_kernel<K2, cb, 64, true, false><<<grid, kThreads, 0, s>>>(a);
                }
                return;
            }
        }
        const int bm = force_bm == 16 ? 16 : (force_bm == 32 ? 32 : (max_rows <= 16 ? 16 : 32));
        const dim3 grid((unsigned) ((max_rows + bm - 1) / bm), (unsigned) (cols / kCols), (unsigned) n_exp);
        if (bm == 16) tc::gemm_kernel<K2, cb, 16, false><<<grid, kThreads, 0, s>>>(a);
        else tc::gemm_kernel<K2, cb, 32, false><<<grid, kThreads, 0, s>>>(a);
    }
};
template <int K2, int cb> struct RunGateUp {
    static void run(const tc::GArgs& a, int max_rows, int cols, int n_exp, cudaStream_t s) {
        static const int force_bm = [] {
            const char* e = std::getenv("DS4_EXL3_BM");
            return e != nullptr ? std::atoi(e) : 0;
        }();
        if constexpr (K2 <= 8) {
            const int bm = force_bm == 16 ? 16 : (force_bm == 32 ? 32 : (force_bm == 48 ? 48 : (max_rows <= 16 ? 16 : (max_rows > 64 ? 48 : 32))));
            if (bm == 48) {
                const dim3 grid((unsigned) (cols / kCols), (unsigned) ((max_rows + 47) / 48), (unsigned) n_exp);
                tc::gate_up_kernel<K2, cb, 48, true><<<grid, kThreads, 0, s>>>(a);
                return;
            }
            const dim3 grid((unsigned) ((max_rows + bm - 1) / bm), (unsigned) (cols / kCols), (unsigned) n_exp);
            if (bm == 16) tc::gate_up_kernel<K2, cb, 16, false><<<grid, kThreads, 0, s>>>(a);
            else tc::gate_up_kernel<K2, cb, 32, false><<<grid, kThreads, 0, s>>>(a);
            return;
        }
        const int bm = force_bm == 16 ? 16 : (force_bm == 32 ? 32 : (max_rows <= 16 ? 16 : 32));
        const dim3 grid((unsigned) ((max_rows + bm - 1) / bm), (unsigned) (cols / kCols), (unsigned) n_exp);
        if (bm == 16) tc::gate_up_kernel<K2, cb, 16, false><<<grid, kThreads, 0, s>>>(a);
        else tc::gate_up_kernel<K2, cb, 32, false><<<grid, kThreads, 0, s>>>(a);
    }
};
#endif
#if !defined(MAYA_USE_HIP)
static inline int pick_tc_bm(int max_rows, bool is_moe) {
    static const int forced = [] {
        const char* v = getenv("MAYA_EXL3_TC_BM");
        return v ? std::atoi(v) : 0;
    }();
    if (forced == 16 || forced == 32 || forced == 64) return forced;
    if (is_moe) {
        if (max_rows <= 32) return 16;
        if (max_rows <= 64) return 32;
        return 64;
    }
    if (max_rows <= 16) return 16;
    if (max_rows <= 32) return 32;
    return 64;
}
static inline bool tc_f16_acc_on() {
    static const bool on = [] {
        const char* v = getenv("MAYA_EXL3_TC_F16_ACC");
        return v != nullptr && std::atoi(v) != 0;
    }();
    return on;
}
static inline bool tc_compact_on() {
    static const bool on = [] {
        const char* v = getenv("MAYA_EXL3_TC_COMPACT");
        return v == nullptr || std::atoi(v) != 0;
    }();
    return on;
}
static inline int tc_gu_max_bm() {
    static const int v = [] {
        const char* e = getenv("MAYA_EXL3_TC_GU_MAX_BM");
        const int x = e ? std::atoi(e) : 32;
        int r = (x == 16 || x == 32 || x == 64 || x == 128) ? x : 32;
        if (!tc_f16_acc_on() && r > 64) r = 64;
        return r;
    }();
    return v;
}
static inline int tc_down_max_bm() {
    static const int v = [] {
        const char* e = getenv("MAYA_EXL3_TC_DOWN_MAX_BM");
        const int x = e ? std::atoi(e) : 128;
        return (x == 16 || x == 32 || x == 64 || x == 128) ? x : 128;
    }();
    return v;
}
template <int K2, int cb>
constexpr bool kFastTc = ((K2 == 6 || K2 == 8) && cb == 2);

template <int K2, int cb> struct RunGemmCompact {
    static void run(const tc_compact::GArgs& a, dim3 grid, int bm, cudaStream_t s) {
        const bool pr = (a.pre_rot != 0);
        if constexpr (kFastTc<K2, cb>) {
            const bool f16 = tc_f16_acc_on();
            if (bm == 16) {
                if (pr) {
                    if (f16) tc_compact::gemm_kernel<K2, cb, 16, true, true><<<grid, kThreads, 0, s>>>(a);
                    else tc_compact::gemm_kernel<K2, cb, 16, false, true><<<grid, kThreads, 0, s>>>(a);
                } else {
                    if (f16) tc_compact::gemm_kernel<K2, cb, 16, true, false><<<grid, kThreads, 0, s>>>(a);
                    else tc_compact::gemm_kernel<K2, cb, 16, false, false><<<grid, kThreads, 0, s>>>(a);
                }
            } else if (bm == 32) {
                if (pr) {
                    if (f16) tc_compact::gemm_kernel<K2, cb, 32, true, true><<<grid, kThreads, 0, s>>>(a);
                    else tc_compact::gemm_kernel<K2, cb, 32, false, true><<<grid, kThreads, 0, s>>>(a);
                } else {
                    if (f16) tc_compact::gemm_kernel<K2, cb, 32, true, false><<<grid, kThreads, 0, s>>>(a);
                    else tc_compact::gemm_kernel<K2, cb, 32, false, false><<<grid, kThreads, 0, s>>>(a);
                }
            } else if (bm == 96) {
                if (pr && f16) tc_compact::gemm_kernel<K2, cb, 96, true, true><<<grid, kThreads, 0, s>>>(a);
                else if (pr) tc_compact::gemm_kernel<K2, cb, 128, false, true><<<grid, kThreads, 0, s>>>(a);
                else tc_compact::gemm_kernel<K2, cb, 128, false, false><<<grid, kThreads, 0, s>>>(a);
            } else if (bm == 128) {
                if (pr) {
                    if (f16) tc_compact::gemm_kernel<K2, cb, 128, true, true><<<grid, kThreads, 0, s>>>(a);
                    else tc_compact::gemm_kernel<K2, cb, 128, false, true><<<grid, kThreads, 0, s>>>(a);
                } else {
                    if (f16) tc_compact::gemm_kernel<K2, cb, 128, true, false><<<grid, kThreads, 0, s>>>(a);
                    else tc_compact::gemm_kernel<K2, cb, 128, false, false><<<grid, kThreads, 0, s>>>(a);
                }
            } else {
                if (pr) {
                    if (f16) tc_compact::gemm_kernel<K2, cb, 64, true, true><<<grid, kThreads, 0, s>>>(a);
                    else tc_compact::gemm_kernel<K2, cb, 64, false, true><<<grid, kThreads, 0, s>>>(a);
                } else {
                    if (f16) tc_compact::gemm_kernel<K2, cb, 64, true, false><<<grid, kThreads, 0, s>>>(a);
                    else tc_compact::gemm_kernel<K2, cb, 64, false, false><<<grid, kThreads, 0, s>>>(a);
                }
            }
        } else {
            if (pr) tc_compact::gemm_kernel<K2, cb, 64, false, true><<<grid, kThreads, 0, s>>>(a);
            else tc_compact::gemm_kernel<K2, cb, 64, false, false><<<grid, kThreads, 0, s>>>(a);
        }
    }
};
static inline bool tc_gu_bm64_f16_on() {
    static const bool on = [] {
        const char* e = getenv("MAYA_EXL3_TC_GU_BM64_F16");
        return e == nullptr || std::atoi(e) != 0;
    }();
    return on;
}
template <int K2, int cb> struct RunGateUpCompact {
    static void run(const tc_compact::GArgs& a, dim3 grid, int bm, cudaStream_t s) {
        const bool pr = (a.xh0 != nullptr);
        if constexpr (kFastTc<K2, cb>) {
            const bool f16 = tc_f16_acc_on();
            if (bm == 16) {
                if (pr) {
                    if (f16) tc_compact::gate_up_kernel<K2, cb, 16, true, true><<<grid, kThreads, 0, s>>>(a);
                    else tc_compact::gate_up_kernel<K2, cb, 16, false, true><<<grid, kThreads, 0, s>>>(a);
                } else {
                    if (f16) tc_compact::gate_up_kernel<K2, cb, 16, true, false><<<grid, kThreads, 0, s>>>(a);
                    else tc_compact::gate_up_kernel<K2, cb, 16, false, false><<<grid, kThreads, 0, s>>>(a);
                }
            } else if (bm == 32) {
                if (pr) {
                    if (f16) tc_compact::gate_up_kernel<K2, cb, 32, true, true><<<grid, kThreads, 0, s>>>(a);
                    else tc_compact::gate_up_kernel<K2, cb, 32, false, true><<<grid, kThreads, 0, s>>>(a);
                } else {
                    if (f16) tc_compact::gate_up_kernel<K2, cb, 32, true, false><<<grid, kThreads, 0, s>>>(a);
                    else tc_compact::gate_up_kernel<K2, cb, 32, false, false><<<grid, kThreads, 0, s>>>(a);
                }
            } else if (bm == 96) {
                if (pr && f16) tc_compact::gate_up_kernel<K2, cb, 96, true, true><<<grid, kThreads, 0, s>>>(a);
                else if (pr) tc_compact::gate_up_kernel<K2, cb, 64, false, true><<<grid, kThreads, 0, s>>>(a);
                else tc_compact::gate_up_kernel<K2, cb, 64, false, false><<<grid, kThreads, 0, s>>>(a);
            } else if (bm == 128) {
                if (pr && f16) tc_compact::gate_up_kernel<K2, cb, 128, true, true><<<grid, kThreads, 0, s>>>(a);
                else if (pr) tc_compact::gate_up_kernel<K2, cb, 64, false, true><<<grid, kThreads, 0, s>>>(a);
                else tc_compact::gate_up_kernel<K2, cb, 64, false, false><<<grid, kThreads, 0, s>>>(a);
            } else {
                if (pr) {
                    if (f16 && tc_gu_bm64_f16_on()) tc_compact::gate_up_kernel<K2, cb, 64, true, true><<<grid, kThreads, 0, s>>>(a);
                    else tc_compact::gate_up_kernel<K2, cb, 64, false, true><<<grid, kThreads, 0, s>>>(a);
                } else {
                    tc_compact::gate_up_kernel<K2, cb, 64, false, false><<<grid, kThreads, 0, s>>>(a);
                }
            }
        } else {
            if (pr) tc_compact::gate_up_kernel<K2, cb, 64, false, true><<<grid, kThreads, 0, s>>>(a);
            else tc_compact::gate_up_kernel<K2, cb, 64, false, false><<<grid, kThreads, 0, s>>>(a);
        }
    }
};

__global__ void copy_tile_i32_kernel(int* __restrict__ dst, const int* __restrict__ src, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = src[i];
}

constexpr int kTileRingSlots = 64;
constexpr int kTileMaxPerSlot = 4096;
struct TileRing {
    tc_compact::Tile* h = nullptr;
    tc_compact::Tile* h_dev = nullptr;
    tc_compact::Tile* d = nullptr;
    int slot = 0;
};
static std::mutex g_tile_mu;
static std::map<std::pair<int, cudaStream_t>, TileRing> g_tile_ring;
static TileRing* get_tile_ring(cudaStream_t s) {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) return nullptr;
    thread_local int t_dev = -1;
    thread_local cudaStream_t t_s = nullptr;
    thread_local TileRing* t_tr = nullptr;
    if (t_tr != nullptr && t_dev == dev && t_s == s) return t_tr;
    {
        std::lock_guard<std::mutex> lk(g_tile_mu);
        auto it = g_tile_ring.find({dev, s});
        if (it != g_tile_ring.end()) {
            t_dev = dev; t_s = s; t_tr = &it->second;
            return t_tr;
        }
    }
    TileRing tr;
    const size_t bytes = (size_t) kTileRingSlots * kTileMaxPerSlot * sizeof(tc_compact::Tile);
    if (cudaHostAlloc(&tr.h, bytes, cudaHostAllocMapped) != cudaSuccess ||
        cudaHostGetDevicePointer(&tr.h_dev, tr.h, 0) != cudaSuccess ||
        cudaMalloc(&tr.d, bytes) != cudaSuccess) {
        if (tr.h) cudaFreeHost(tr.h);
        if (tr.d) cudaFree(tr.d);
        cudaGetLastError();
        return nullptr;
    }
    TileRing dup;
    {
        std::lock_guard<std::mutex> lk(g_tile_mu);
        auto [it, inserted] = g_tile_ring.emplace(std::make_pair(dev, s), tr);
        if (!inserted) dup = tr;
        t_dev = dev; t_s = s; t_tr = &it->second;
    }
    if (dup.h) cudaFreeHost(dup.h);
    if (dup.d) cudaFree(dup.d);
    return t_tr;
}

template <template <int, int> class RunFn>
static bool launch_compact_set(int k2, int cb, const SetArgs& sa, tc_compact::GArgs& a, int n_cols, int max_bm, cudaStream_t s) {
    if (!tc_compact_on() || sa.h_bounds == nullptr || !((k2 == 6 || k2 == 8) && cb == 2)) return false;
    TileRing* tr = get_tile_ring(s);
    if (tr == nullptr) return false;
    // Count tiles per exact BM bucket (16, 32, 64, 96, 128)
    const bool use96 = (max_bm >= 128) && tc_f16_acc_on() && ((sa.gu_x0 != nullptr) || (a.pre_rot != 0));
    int n16 = 0, n32 = 0, n64 = 0, n96 = 0, n128 = 0;
    for (int e = 0; e < sa.n_exp; ++e) {
        int rem = sa.h_bounds[e + 1] - sa.h_bounds[e];
        while (rem > 0) {
            if (max_bm >= 128 && rem > (use96 ? 96 : 64)) { ++n128; rem -= 128; }
            else if (use96 && rem > 64) { ++n96; rem -= 96; }
            else if (max_bm >= 64 && rem > 32) { ++n64; rem -= 64; }
            else if (max_bm >= 32 && rem > 16) { ++n32; rem -= 32; }
            else { ++n16; rem -= 16; }
        }
    }
    const int tot = n16 + n32 + n64 + n96 + n128;
    if (tot == 0) return true;
    if (tot > kTileMaxPerSlot) return false;
    const int sl = tr->slot;
    tr->slot = (tr->slot + 1) % kTileRingSlots;
    tc_compact::Tile* hbase = tr->h + (size_t) sl * kTileMaxPerSlot;
    tc_compact::Tile* dbase = tr->d + (size_t) sl * kTileMaxPerSlot;
    int i16 = 0, i32 = n16, i64 = n16 + n32, i96 = n16 + n32 + n64, i128 = n16 + n32 + n64 + n96;
    for (int e = 0; e < sa.n_exp; ++e) {
        const int e0 = sa.h_bounds[e] - sa.row0;
        int ne = sa.h_bounds[e + 1] - sa.h_bounds[e];
        int off = 0;
        while (ne > 0) {
            if (max_bm >= 128 && ne > (use96 ? 96 : 64)) {
                const int nr = ne < 128 ? ne : 128;
                hbase[i128++] = {e, e0 + off, nr};
                off += nr; ne -= nr;
            } else if (use96 && ne > 64) {
                const int nr = ne < 96 ? ne : 96;
                hbase[i96++] = {e, e0 + off, nr};
                off += nr; ne -= nr;
            } else if (max_bm >= 64 && ne > 32) {
                const int nr = ne < 64 ? ne : 64;
                hbase[i64++] = {e, e0 + off, nr};
                off += nr; ne -= nr;
            } else if (max_bm >= 32 && ne > 16) {
                const int nr = ne < 32 ? ne : 32;
                hbase[i32++] = {e, e0 + off, nr};
                off += nr; ne -= nr;
            } else {
                const int nr = ne < 16 ? ne : 16;
                hbase[i16++] = {e, e0 + off, nr};
                off += nr; ne -= nr;
            }
        }
    }
    static_assert(sizeof(tc_compact::Tile) % sizeof(int) == 0, "tc_compact::Tile must be int32-aligned");
    tc_compact::Tile* hbase_dev = tr->h_dev + (size_t) sl * kTileMaxPerSlot;
    const int n_i32 = tot * (int) (sizeof(tc_compact::Tile) / sizeof(int));
    copy_tile_i32_kernel<<<(unsigned) ((n_i32 + 255) / 256), 256, 0, s>>>(
        reinterpret_cast<int*>(dbase), reinterpret_cast<const int*>(hbase_dev), n_i32);
    if (sa.gu_x0 != nullptr && sa.gu_x1 != nullptr) {
        a.tiles = dbase;
        a.xh0 = (__half*) sa.gu_x0;
        a.xh1 = (__half*) sa.gu_x1;
        tc_compact::pre_rot_gu_kernel<<<dim3((unsigned) (a.k / kCols), (unsigned) tot, 1u), kThreads, 0, s>>>(a);
    }
    const unsigned ny = (unsigned) (n_cols / kCols);
    if (n128 > 0) {
        a.tiles = dbase + n16 + n32 + n64 + n96;
        dispatch<RunFn>(k2, cb, a, dim3(ny, (unsigned) n128, 1u), 128, s);
    }
    if (n96 > 0) {
        a.tiles = dbase + n16 + n32 + n64;
        dispatch<RunFn>(k2, cb, a, dim3(ny, (unsigned) n96, 1u), 96, s);
    }
    if (n64 > 0) {
        a.tiles = dbase + n16 + n32;
        dispatch<RunFn>(k2, cb, a, dim3(ny, (unsigned) n64, 1u), 64, s);
    }
    if (n32 > 0) {
        a.tiles = dbase + n16;
        dispatch<RunFn>(k2, cb, a, dim3(ny, (unsigned) n32, 1u), 32, s);
    }
    if (n16 > 0) {
        a.tiles = dbase;
        dispatch<RunFn>(k2, cb, a, dim3(ny, (unsigned) n16, 1u), 16, s);
    }
    return true;
}
#endif
template <int K2, int cb> struct RunInnerRows {
    static void run(const Mat& m, uint16_t* dst, cudaStream_t s) {
        inner_rows_kernel<K2, cb><<<dim3((unsigned) (m.n / kCols), (unsigned) (m.k / kCols)), kThreads, 0, s>>>(
            m.trellis, m.ld > 0 ? m.ld : m.n / 16, m.k, dst);
    }
};
template <int K2, int cb> struct RunInner {
    static void run(const Mat& m, uint16_t* dst, cudaStream_t s) {
        recon_inner_kernel<K2, cb><<<dim3((unsigned) (m.n / kCols), (unsigned) (m.k / 16)), kThreads, 0, s>>>(
            m.trellis, m.ld > 0 ? m.ld : m.n / 16, m.n, dst);
    }
};

// ---------------------------------------------------------------- per-stream scratch
constexpr size_t kPartFloats = (size_t) 2 << 20;   // split partials: 8 MB
constexpr size_t kCounters = 16384;
constexpr size_t kCntGU = 8192;                    // the counters from here on: the experts' gate / up pairs
constexpr size_t kHFloats = (size_t) 8 * 8192;     // the experts' h
constexpr size_t kUFloats = (size_t) 128 * 4096;   // the experts' up values: a window's 16 tokens x 8, n_ff <= 4096
#if defined(MAYA_USE_HIP)
constexpr size_t kXPFloats = (size_t) 6 << 20;     // the experts' input split partials (xsplit, AMD): 24 MB
// the split EXL3_XSPLIT asks for (1: none) - on gfx942 / gfx950 only (sep_sums: elsewhere the device code has no split)
int xsplit_want() {
    static const int env = [] {
        const char* v = std::getenv("EXL3_XSPLIT");
        return v != nullptr ? std::max(1, std::min(8, std::atoi(v))) : 1;
    }();
    return env > 1 && sep_sums() ? env : 1;
}
#endif
struct Scratch {
#if defined(MAYA_USE_HIP)
    float* xp = nullptr;   // (xsplit_want() > 1 only)
#endif
    float* part = nullptr;
    unsigned* cnt = nullptr;
    float* h = nullptr;
    float* u = nullptr;
};
std::mutex g_mu;
std::map<std::pair<int, cudaStream_t>, Scratch> g_scratch;

Scratch* scratch(cudaStream_t s) {
    int dev = 0;
    cudaGetDevice(&dev);
    // (the last stream this thread used: an engine thread per device launches without the lock)
    thread_local int t_dev = -1;
    thread_local cudaStream_t t_s = nullptr;
    thread_local Scratch* t_sc = nullptr;
    if (t_sc != nullptr && t_dev == dev && t_s == s) return t_sc;
    std::lock_guard<std::mutex> lk(g_mu);
    auto it = g_scratch.find({dev, s});
    if (it != g_scratch.end()) {
        t_dev = dev, t_s = s, t_sc = &it->second;
        return &it->second;
    }
    cudaStreamCaptureStatus cs = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(s, &cs) == cudaSuccess && cs != cudaStreamCaptureStatusNone) {
        std::fprintf(stderr, "exl3: scratch for a stream first seen inside a graph capture (call exl3::prepare)\n");
        return nullptr;
    }
    Scratch sc;
    if (cudaMalloc(&sc.part, kPartFloats * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&sc.cnt, kCounters * sizeof(unsigned)) != cudaSuccess ||
        cudaMalloc(&sc.h, kHFloats * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&sc.u, kUFloats * sizeof(float)) != cudaSuccess ||
#if defined(MAYA_USE_HIP)
        (xsplit_want() > 1 && cudaMalloc(&sc.xp, kXPFloats * sizeof(float)) != cudaSuccess) ||
#endif
        cudaMemsetAsync(sc.cnt, 0, kCounters * sizeof(unsigned), s) != cudaSuccess) {
        std::fprintf(stderr, "exl3: scratch did not allocate\n");
        return nullptr;
    }
    cudaStreamSynchronize(s);
    return &(g_scratch[{dev, s}] = sc);
}

int sm_count() {
    static std::atomic<int> cache[64];
    int dev = 0;
    cudaGetDevice(&dev);
    if (dev >= 0 && dev < 64) {
        int sms = cache[dev].load(std::memory_order_acquire);
        if (sms > 0) return sms;
        cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
        sms = std::max(1, sms);
        cache[dev].store(sms, std::memory_order_release);
        return sms;
    }
    int sms = 0;
    cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
    return std::max(1, sms);
}

// A device's decode kernels: 1 v1.1.8's (exl3_legacy.cu), 2 this file's, 3 v1.1.8's with the weights decoded in F32
// (legacy_f32).  NVIDIA before sm_80 takes v1.1.8's, where this file's tiles run on the CUDA cores and were slower;
// MAYA_GLM_EXL3_DECODE=legacy | new | legacy-f32 picks one on every GPU (A/B), MAYA_GLM_EXL3_DECODE<n> on CUDA<n>
// alone (its ordinal as this process sees it), over the first: a Pascal expert helper on legacy-f32 beside an RTX 20
// trunk on legacy.  Neither set: the engine's default for the device (prefer_legacy_f32), else by its architecture.
// legacy-f32 on sm_6x only: its kernels are built for Pascal alone (exl3_legacy.cu's EXL3_F32_KERNEL), so sm_70 and
// newer take v1.1.8's FP16 decode for it, the same bits.  The token path and the verify windows take the same family
// on a device, so a window stays bit for bit its token path.  Asked once per device.
#if !defined(MAYA_USE_HIP)
// a decode-kernel name (MAYA_GLM_EXL3_DECODE's values) -> its number; 0 for none of them (unset, empty, other)
int decode_choice(const char* v) {
    return v == nullptr                         ? 0
           : std::strcmp(v, "legacy") == 0     ? 1
           : std::strcmp(v, "new") == 0        ? 2
           : std::strcmp(v, "legacy-f32") == 0 ? 3
                                               : 0;
}
// an explicit choice for CUDA<dev>: MAYA_GLM_EXL3_DECODE<dev>, else MAYA_GLM_EXL3_DECODE (0: none)
int decode_env(int dev) {
    const int c = decode_choice(std::getenv(("MAYA_GLM_EXL3_DECODE" + std::to_string(dev)).c_str()));
    return c != 0 ? c : decode_choice(std::getenv("MAYA_GLM_EXL3_DECODE"));
}
std::atomic<int> g_decode_cache[64];     // a device's kernels once asked (0: not asked)
std::atomic<int> g_decode_default[64];   // the engine's default where no setting picks (0: by architecture)

int decode_kernels_of(int dev) {
    if (dev < 0 || dev >= 64) return 2;
    int c = g_decode_cache[dev].load(std::memory_order_acquire);
    if (c == 0) {
        int major = 0;
        cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev);
        c = decode_env(dev);
        if (c == 0) c = g_decode_default[dev].load(std::memory_order_acquire);
        if (c == 0) c = major < 8 ? 1 : 2;
        const bool f32_off = c == 3 && major >= 7;   // (legacy-f32's kernels: sm_6x's only)
        if (f32_off) c = 1;
        int first = 0;   // (two threads asking at once: the first answer stands, printed once)
        if (!g_decode_cache[dev].compare_exchange_strong(first, c, std::memory_order_acq_rel)) return first;
        if (f32_off)
            std::fprintf(stderr, "exl3: CUDA%d decodes with v1.1.8's kernels (legacy-f32 is built for sm_6x only; the "
                                 "same bits)\n", dev);
        else if (c == 1) std::fprintf(stderr, "exl3: CUDA%d decodes with v1.1.8's kernels\n", dev);
        if (c == 3) std::fprintf(stderr, "exl3: CUDA%d decodes with v1.1.8's kernels, FP32 decode\n", dev);
    }
    return c;
}
#endif
// the current device's
int decode_kernels() {
#if defined(MAYA_USE_HIP)
    return 2;
#else
    int dev = 0;
    cudaGetDevice(&dev);
    return decode_kernels_of(dev);
#endif
}
// Whether the current device decodes with v1.1.8's kernels (FP16 or F32 decode)
bool use_legacy() {
    const int c = decode_kernels();
    return c == 1 || c == 3;
}

// the blocks of mv_kernel<K2> an SM of the current device keeps at once (its registers and shared memory), asked once
// per device and bitrate
template <int K2, int cb> struct OccMv {
    static void run(int& n) {
#if !defined(MAYA_USE_HIP)
        if constexpr (K2 == 12 && cb == 2) {
            static const bool occ12 = [] {
                const char* v = std::getenv("MAYA_EXL3_MV12_OCC");
                return v == nullptr || std::atoi(v) != 0;
            }();
            if (occ12 && mv12_opt_on() && mma_supported()) {
                if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&n, mv_kernel_k12_v2<2, 8, 4, false, 3>, kThreads,
                                                                  0) != cudaSuccess) {
                    cudaGetLastError();
                    n = 3;
                }
                return;
            }
        }
#endif
        if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&n, mv_kernel<K2, cb>, kThreads, 0) != cudaSuccess) {
            cudaGetLastError();
            n = 2;
        }
    }
};
int mv_occ(int k2) {
    static std::atomic<int> cache[64][17];   // [device][k2]; 0: not asked
    int dev = 0;
    cudaGetDevice(&dev);
    if (dev < 0 || dev >= 64 || !k2_supported(k2, 2)) return 2;
    int n = cache[dev][k2].load(std::memory_order_acquire);
    if (n == 0) {
        n = 2;
        dispatch<OccMv>(k2, 2, n);
        n = std::max(1, n);
        cache[dev][k2].store(n, std::memory_order_release);
    }
    return n;
}

// mv's input split for m: S blocks of kr inputs per output block, at most kMaxKR inputs a block (the same for every
// activation count, so a job of several sums each activation as a job of one).  About two blocks per SM; where an SM
// keeps three or more (`occ`: the RTX 3090's at K > 4) four a SM, down to 128 inputs a block - its decode sets the pace
// there, and the more, shorter blocks balance it over the SMs (RTX 3090, K6 / K5, us: a KDA layer's 8192 x 4096
// output 47.6 -> 45.5, the dense layers' 4096 x 12288 gate 58.9 -> 52.5 and 12288 x 4096 down 59.3 -> 52.2, the
// shared expert's 4096 x 2048 17.4 -> 16.5); with two a SM, a launch that would spill a short second wave (more blocks
// than the SMs keep, less than one and a half times) takes twice the splits (RTX 5060 Ti, K5: that gate 99.4 -> 84.8
// us, that down 100.6 -> 84.9)
// call_groups: the output blocks the call's jobs of this code count together against the target, not the job's own -
// where an SM keeps three or more, all of them (RTX 3090, K6, a KDA layer's q, k and v, three 4096 x 8192 jobs: 1536
// blocks 119.6 us, 384 blocks 105.9); at two a SM only jobs of the same shape (RTX 5060 Ti: those q, k and v 191 ->
// 185 us, a shared expert's gate and up 35.9 -> 35.0; the MLA layer's q_a and kv_a together would lose 8%).  Never the
// activations: a window's token gets the token path's split
void mv_split(const Mat& m, int sms, int occ, int& S, int& kr, int call_groups = 0) {
    const bool many = occ >= 3;
    const int groups = std::max(m.n / kCols, call_groups);
    const int kr_min = many ? 128 : 256, target = (many ? 4 : 2) * sms, P = occ * sms;
    S = (m.k + kMaxKR - 1) / kMaxKR;
    while (groups * S < target && m.k / (S * 2) >= kr_min) S *= 2;
    if (!many && groups * S > P && 2 * groups * S < 3 * P && m.k / (S * 2) >= kr_min) S *= 2;
    kr = ((m.k + S - 1) / S + 127) / 128 * 128;
    S = (m.k + kr - 1) / kr;
}

}  // namespace

Mat view(const Mat& m, int c0, int nc) {
    Mat v = m;
    v.ld = m.ld > 0 ? m.ld : m.n / 16;
    v.trellis = m.trellis + (size_t) (c0 / 16) * 4 * m.k2;
    v.svh = m.svh + c0;
    v.n = nc;
    return v;
}

bool k2_supported(int k2, int cb) {
    return (k2 >= 2 && k2 <= 16 && (k2 & 1) == 0 && cb >= 0 && cb <= 2) || ((k2 == 3 || k2 == 5 || k2 == 7) && cb == 2);
}

bool supported(const Mat& m) {
    return m.trellis != nullptr && m.suh != nullptr && m.svh != nullptr && m.k > 0 && m.n > 0 && m.k % 128 == 0 &&
           m.n % 128 == 0 && k2_supported(m.k2, m.cb);
}

void set_skip(const int* flag) { g_skip = flag; }

int mv_splits(const Mat& m) {
    if (!supported(m)) return 0;
    int S = 1, kr = 0;
    mv_split(m, sm_count(), mv_occ(m.k2), S, kr);
    return S;
}

int mv_cols(const Mat& m) {
    if (!supported(m)) return 0;
#if !defined(MAYA_USE_HIP)
    if (use_legacy()) return 4;   // (v1.1.8's kernels: the runs of four their callers have always used)
#endif
    const int S = mv_splits(m);
    if (S <= 0) return 0;
    if (S == 1) return kTok;
    return (int) std::max<size_t>(1, std::min<size_t>(kTok, kPartFloats / ((size_t) S * m.n)));
}

bool legacy_f32() { return decode_kernels() == 3; }

bool prefer_legacy_f32(int dev) {
#if defined(MAYA_USE_HIP)
    (void) dev;
    return false;
#else
    if (dev < 0 || dev >= 64) return false;
    if (decode_env(dev) == 0) g_decode_default[dev].store(3, std::memory_order_release);
    return decode_kernels_of(dev) == 3;
#endif
}

void legacy_decode_table(int cb, bool f32, float* d_out, cudaStream_t s) {
#if !defined(MAYA_USE_HIP)
    int dev = 0, major = 0;
    cudaGetDevice(&dev);
    cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev);
    legacy::decode_table(cb, f32 && major < 7, d_out, s);   // (the F32 decode is built for sm_6x only)
#else
    (void) cb, (void) f32, (void) d_out, (void) s;
    std::fprintf(stderr, "exl3 legacy_decode_table: v1.1.8's kernels are NVIDIA's only\n");
    g_launch_errors.fetch_add(1, std::memory_order_relaxed);
#endif
}

int launch_errors() {
#if !defined(MAYA_USE_HIP)
    return g_launch_errors.load(std::memory_order_relaxed) + legacy::launch_errors();
#else
    return g_launch_errors.load(std::memory_order_relaxed);
#endif
}

bool prepare(cudaStream_t s) {
    EXL3_LEGACY(prepare(s));
    return scratch(s) != nullptr;
}

bool several_ok() {
    EXL3_LEGACY(several_ok());
    return true;
}

bool mv(const MvJob* jobs, int n, cudaStream_t s) {
    EXL3_LEGACY(mv(jobs, n, s));
    if (n <= 0 || n > kMaxMvJobs) return false;
    Scratch* sc = scratch(s);
    if (sc == nullptr) return false;
    const int sms = sm_count();
    // the launch units: a job's activations in runs of up to kTok (one pass over its weights each)
    struct Unit {
        int j, c0, nc;
    };
    Unit units[kMaxMvJobs * kMaxMvCols];
    int nu = 0;
    const int run = kTok;
    for (int j = 0; j < n; ++j) {
        const Mat& m = *jobs[j].m;
        if (!supported(m) || jobs[j].y == nullptr || (jobs[j].xf == nullptr && jobs[j].xq == nullptr) ||
            jobs[j].ncol < 1 || jobs[j].ncol > kMaxMvCols) {
            std::fprintf(stderr, "exl3 mv: job %d unsupported (k %d n %d K %g cb %d, %d activations)\n", j, m.k, m.n,
                         m.k2 / 2.0, m.cb, jobs[j].ncol);
            return false;
        }
    }
#if defined(MAYA_USE_HIP)
    static const bool wmma_mv_on = [] {
        const char* v = std::getenv("EXL3_WMMA_MV");
        return v == nullptr || std::atoi(v) != 0;
    }();
    static const int min_blocks_override = [] {
        const char* v = std::getenv("EXL3_WMMA_MV_MIN_BLOCKS");
        return v != nullptr ? std::atoi(v) : 0;
    }();
    const int default_min_blocks = wmma_gfx11_min_blk();
    const int min_blocks = min_blocks_override > 0 ? min_blocks_override : default_min_blocks;
    const bool use_wmma_mv = wmma_mv_on && default_min_blocks > 0;
    MvJob scalar_jobs[kMaxMvJobs];
    int scalar_count = 0;
    const int* skip = g_skip;
    for (int j = 0; j < n; ++j) {
        const MvJob& job = jobs[j];
        const int out_blocks = job.m->n / kCols;
        if (use_wmma_mv && job.xf != nullptr && job.ncol >= 16 && out_blocks >= min_blocks &&
            dispatch<RunWmmaMv>(job.m->k2, job.m->cb, *job.m, job.xf, job.xf_cs, job.y, job.y_cs, job.bias,
                                job.alpha, job.ncol, skip, s)) {
            continue;
        }
        scalar_jobs[scalar_count++] = job;
    }
    if (scalar_count == 0) {
        launch_check("HIP mv WMMA");
        return true;
    }
    jobs = scalar_jobs;
    n = scalar_count;
#endif
    // each job's call_groups (mv_split): the output blocks of the call's jobs of its code - of its shape too where an SM
    // keeps fewer than three
    int cg[kMaxMvJobs] = {};
    for (int j = 0; j < n; ++j) {
        const Mat& a = *jobs[j].m;
        const bool many = mv_occ(a.k2) >= 3;
        for (int q = 0; q < n; ++q) {
            const Mat& b = *jobs[q].m;
            if (b.k2 == a.k2 && b.cb == a.cb && (many || (b.k == a.k && b.n == a.n))) cg[j] += b.n / kCols;
        }
    }
    for (int j = 0; j < n; ++j) {
#if !defined(MAYA_USE_HIP)
        const Mat& m = *jobs[j].m;
        int jrun = run;
        if (mv12_opt_on() && !use_legacy() && mma_supported() && m.k2 == 12 && m.cb == 2 && jobs[j].ncol > run) {
            int S_chk = 1, kr_chk = 0;
            mv_split(m, sms, mv_occ(m.k2), S_chk, kr_chk, cg[j]);
            const int want32 = std::min(jobs[j].ncol, 32);
            const int want16 = std::min(jobs[j].ncol, 16);
            if (want32 > 16 && S_chk <= 16 &&
                (S_chk == 1 || (m.n >= 4096 && (size_t) S_chk * m.n * want32 <= kPartFloats)))
                jrun = want32;
            else if (S_chk == 1 || (size_t) S_chk * m.n * want16 <= kPartFloats)
                jrun = want16;
        }
        for (int c0 = 0; c0 < jobs[j].ncol; c0 += jrun) units[nu++] = {j, c0, std::min(jrun, jobs[j].ncol - c0)};
#else
        for (int c0 = 0; c0 < jobs[j].ncol; c0 += run) units[nu++] = {j, c0, std::min(run, jobs[j].ncol - c0)};
#endif
    }
    bool done[sizeof(units) / sizeof(units[0])] = {};
    for (int i = 0; i < nu; ++i) {
        if (done[i]) continue;
        const Mat& m0 = *jobs[units[i].j].m;
        // a launch: the units of one (K, codebook), as many as KBatch and the split scratch take (the next launch on
        // the stream may use the scratch again: this one's last blocks are done with it by then)
        KBatch b{};
        int blocks = 0, nb = 0;
        size_t part_at = 0, cnt_at = 0;
        for (int u = i; u < nu && nb < kMaxMvJobs; ++u) {
            const MvJob& job = jobs[units[u].j];
            const Mat& m = *job.m;
            if (done[u] || m.k2 != m0.k2 || m.cb != m0.cb) continue;
            const int c0 = units[u].c0, nc = units[u].nc, groups = m.n / kCols;
            int S = 1, kr = 0;
            mv_split(m, sms, mv_occ(m.k2), S, kr, cg[units[u].j]);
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
        b.skip = g_skip;
        if (!dispatch<RunMv>(m0.k2, m0.cb, b, blocks, s)) return false;
#if defined(MAYA_USE_HIP)
        int rblocks = 0, rnc = 0;
        for (int j = 0; j < nb; ++j)
            if (b.j[j].S > 1) rblocks += b.j[j].n / kCols, rnc = std::max(rnc, b.j[j].nc);
        if (rblocks > 0 && sep_sums()) mv_reduce_kernel<<<dim3(rblocks, rnc), kCols, 0, s>>>(b);
#endif
    }
    launch_check("mv");
    return true;
}

#if defined(MAYA_USE_HIP)
// the routed experts' input split for an input of k (EXL3_XSPLIT, default 1 - the whole input a block): S blocks of
// kr inputs, their partial sums added up in split order by the *_red kernels
static void xsplit(int k, int& S, int& kr) {
    const int want = xsplit_want();
    kr = ((k + want - 1) / want + kCols - 1) / kCols * kCols;
    S = (k + kr - 1) / kr;
}
static bool xsplit_set(int rows, int n_embd, int n_ff, float* xp, float*& dst, int& gS, int& gkr, int& dS, int& dkr) {
    xsplit(n_embd, gS, gkr);
    xsplit(n_ff, dS, dkr);
    dst = xp;
    if ((size_t) rows * 2 * gS * n_ff > kXPFloats || (size_t) rows * dS * n_embd > kXPFloats) {
        std::fprintf(stderr, "exl3: the experts' input split takes more than its scratch (%d rows)\n", rows);
        return false;
    }
    return true;
}
#endif

static bool moe_args(const MoeArgs& a, KMoe& m, cudaStream_t s) {
    Scratch* sc = scratch(s);
    if (sc == nullptr) return false;
    if (a.k < 1 || a.k > 8 || a.n_embd % kCols != 0 || a.n_ff % kCols != 0 || a.n_embd > kMaxMoeK ||
        a.n_ff > kMaxMoeK || (size_t) a.k * a.n_ff > kHFloats || (size_t) a.k * a.n_embd > kPartFloats ||
        (size_t) (a.n_embd / kCols) > kCntGU || kCntGU + (size_t) a.k * (a.n_ff / kCols) > kCounters) {
        std::fprintf(stderr, "exl3 moe: geometry not covered (k %d n_embd %d n_ff %d)\n", a.k, a.n_embd, a.n_ff);
        return false;
    }
    m = KMoe{};
    m.plan_ptr = a.plan_ptr;
    m.plan_w = a.plan_w;
    m.cpu_part = a.cpu_part;
    m.cpu_flag = a.cpu_flag;
    m.h = sc->h;
    m.u = sc->u;
    m.part = sc->part;
    m.cnt = sc->cnt;
    m.cnt_gu = sc->cnt + kCntGU;
    for (int r = 0; r < 3; ++r) {
        m.suh[r] = a.lay.suh[r];
        m.svh[r] = a.lay.svh[r];
        m.tr[r] = a.lay.trellis[r];
    }
    m.k = a.k;
    m.n_embd = a.n_embd;
    m.n_ff = a.n_ff;
    m.limit = a.limit;
    m.skip = g_skip;
#if defined(MAYA_USE_HIP)
    return xsplit_set(a.k, a.n_embd, a.n_ff, sc->xp, m.xp, m.gS, m.gkr, m.dS, m.dkr);
#else
    m.xp = sc->part;
    m.gS = 1;
    m.gkr = a.n_embd;
    m.dS = 1;
    m.dkr = a.n_ff;
    static const int k6_kcoop = [] {
        const char* v = std::getenv("MAYA_EXL3_K6_KCOOP");
        return v != nullptr ? std::atoi(v) : 0;
    }();
    const int gs_k6 = (k6_kcoop >= 2 && (a.n_embd % 1024) == 0) ? 2 : 1;
    const int ds_k6 = (k6_kcoop == 2 && (a.n_ff % 1024) == 0) ? 2 : 1;
    m.pre_rot_down = (k6_kcoop > 0 && a.mix.n == 0 && a.lay.k2[0] == 6 && a.lay.k2[1] == 6 && a.lay.k2[2] == 6 &&
                      a.lay.cb == 2 && mma_supported() && (a.n_embd % 512) == 0 && (a.n_ff % 512) == 0 && a.k <= 8 &&
                      (size_t) a.k * 2 * gs_k6 * a.n_ff + (size_t) a.k * 2 * a.n_embd <= kPartFloats &&
                      (size_t) a.k * ds_k6 * a.n_embd <= kPartFloats) ? 1 : 0;
    if (a.mix.n == 0) {
        static const int env_s = [] {
            const char* v = std::getenv("MAYA_EXL3_GU_SPLIT");
            return v == nullptr ? -1 : std::atoi(v);
        }();
        if (env_s != 0 && env_s != 1 && a.n_embd >= 2048 && (a.n_embd % kCols) == 0) {
            const int sms = sm_count();
            const int base_blocks = (a.n_ff / kCols) * a.k * 2;
            int want = 1;
            if (env_s > 1) want = env_s;
            else if (base_blocks < 4 * sms) want = (base_blocks * 2 < 4 * sms && a.n_embd >= 4096) ? 4 : 2;
            while (want > 1 && (size_t) 128 * 2 * (size_t) want * (size_t) a.n_ff > kPartFloats) want >>= 1;
            if (want > 1) {
                m.gkr = ((a.n_embd + want - 1) / want + kCols - 1) / kCols * kCols;
                m.gS = (a.n_embd + m.gkr - 1) / m.gkr;
            }
        }
    }
    return true;
#endif
}

// a mixed layer's launch: the classes' codebook (one for all of them; mixed_ok checked it), as a template argument
template <class F>
static bool mix_launch(const MixedLayouts& mx, F&& f) {
    switch (mx.lay[0].cb) {
    case 0: f(std::integral_constant<int, 0>{}); return true;
    case 1: f(std::integral_constant<int, 1>{}); return true;
    case 2: f(std::integral_constant<int, 2>{}); return true;
    default: return false;
    }
}
bool mixed_supported(const ExpertLayout& lay) {
    if (lay.fmt != 0 || lay.cb < 0 || lay.cb > 2) return false;
    for (int r = 0; r < 3; ++r)
        if (lay.k2[r] != 2 && lay.k2[r] != 4 && lay.k2[r] != 6 && lay.k2[r] != 8) return false;
    return true;
}
static bool mixed_ok(const MixedLayouts& mx, const char* what) {
    bool ok = mx.n >= 1 && mx.n <= kMaxClasses;
    for (int c = 0; ok && c < mx.n; ++c) ok = mixed_supported(mx.lay[c]) && mx.lay[c].cb == mx.lay[0].cb;
    if (!ok) {
        std::fprintf(stderr, "exl3 %s: a mixed layer's classes not covered (K 1-4, one codebook)\n", what);
        g_launch_errors.fetch_add(1, std::memory_order_relaxed);
    }
    return ok;
}

void moe_gate_up(const MoeArgs& a, const float* x, float* h, cudaStream_t s) {
    if (a.mix.n > 0) {   // (a mixed layer: the same arithmetic on every GPU, no legacy kernels)
        KMoe m;
        if (!mixed_ok(a.mix, "moe_gate_up") || !moe_args(a, m, s)) return;
        m.x = x;
        if (h != nullptr) m.h = h;
        const KMix k = kmix(a.mix);
        mix_launch(a.mix, [&](auto cb) {
            moe_gate_up_mix_kernel<decltype(cb)::value><<<dim3((unsigned) (a.n_ff / kCols), (unsigned) a.k, 2u), kThreads, 0, s>>>(m, k);
        });
        EXL3_MOE_SWIGLU(m, s);
        launch_check("moe_gate_up (mixed)");
        return;
    }
    EXL3_LEGACY_MOE(a, moe_gate_up(a, x, h, s));
    KMoe m;
    if (!moe_args(a, m, s)) return;
    if (a.lay.k2[0] != a.lay.k2[1]) {
        std::fprintf(stderr, "exl3 moe_gate_up: gate K %g != up K %g\n", a.lay.k2[0] / 2.0, a.lay.k2[1] / 2.0);
        return;
    }
    m.x = x;
    if (h != nullptr) { m.h = h; m.pre_rot_down = 0; }
#if defined(MAYA_USE_HIP)
    if (!sep_sums() && a.lay.k2[0] == a.lay.k2[1] && hip_win_prerot_on(a.lay.k2[0], a.lay.k2[2], a.lay.cb))
        m.gS = -std::max(1, m.gS);
#endif
    if (!dispatch<RunGU>(a.lay.k2[0], a.lay.cb, m, s))
        std::fprintf(stderr, "exl3 moe_gate_up: K %g cb %d\n", a.lay.k2[0] / 2.0, a.lay.cb);
    launch_check("moe_gate_up");
}

void moe_down(const MoeArgs& a, const float* h, const float* sh_out, float* out, cudaStream_t s, cudaEvent_t sh_ready) {
    if (a.mix.n > 0) {
        if (sh_ready != nullptr) cudaStreamWaitEvent(s, sh_ready, 0);
        KMoe m;
        if (!mixed_ok(a.mix, "moe_down") || !moe_args(a, m, s)) return;
        if (h != nullptr) m.h = const_cast<float*>(h);
        m.sh_out = sh_out;
        m.out = out;
        const KMix k = kmix(a.mix);
        mix_launch(a.mix, [&](auto cb) {
            moe_down_mix_kernel<decltype(cb)::value><<<dim3((unsigned) (a.n_embd / kCols), (unsigned) a.k), kThreads, 0, s>>>(m, k);
        });
        EXL3_MOE_COMBINE(m, s);
        launch_check("moe_down (mixed)");
        return;
    }
    EXL3_LEGACY_MOE_WAIT(a, sh_ready, s, moe_down(a, h, sh_out, out, s));
    KMoe m;
    if (!moe_args(a, m, s)) return;
    if (h != nullptr) { m.h = const_cast<float*>(h); m.pre_rot_down = 0; }
    m.sh_out = sh_out;
    m.out = out;
#if defined(MAYA_USE_HIP)
    if (!sep_sums() && a.lay.k2[0] == a.lay.k2[1] && hip_win_prerot_on(a.lay.k2[0], a.lay.k2[2], a.lay.cb))
        m.gS = -std::max(1, m.gS);
#endif
    if (!dispatch<RunDown>(a.lay.k2[2], a.lay.cb, m, s, sh_ready))
        std::fprintf(stderr, "exl3 moe_down: K %g cb %d\n", a.lay.k2[2] / 2.0, a.lay.cb);
    launch_check("moe_down");
}

bool win_experts(const WinArgs& a, cudaStream_t s) {
    if (a.mix.n == 0) EXL3_LEGACY_MOE(a, win_experts(a, s));
    if (a.mix.n > 0 && !mixed_ok(a.mix, "win_experts")) return false;
    if (a.T < 1 || a.k < 1 || a.k > 8 || a.n_embd % kCols != 0 || a.n_ff % kCols != 0 || a.n_embd > kMaxMoeK ||
        a.n_ff > kMaxMoeK || (a.mix.n == 0 && a.lay.k2[0] != a.lay.k2[1]) || a.h == nullptr || a.part == nullptr ||
        a.out == nullptr) {
        std::fprintf(stderr, "exl3 win_experts: not covered (T %d k %d n_embd %d n_ff %d, gate K %g up K %g)\n", a.T,
                     a.k, a.n_embd, a.n_ff, a.lay.k2[0] / 2.0, a.lay.k2[1] / 2.0);
        return false;
    }
    Scratch* sc = scratch(s);
    if (sc == nullptr) return false;
    const int groups = (a.max_groups > 0 && a.max_groups < a.T * a.k) ? a.max_groups : a.T * a.k;
    if ((size_t) a.T * 8 * a.n_ff > kUFloats || kCntGU + (size_t) groups * (a.n_ff / kCols) > kCounters) {
        std::fprintf(stderr, "exl3 win_experts: %d tokens are more than the scratch takes\n", a.T);
        return false;
    }
    KWin w{};
    w.grp_ptr = a.grp_ptr;
    w.grp_start = a.grp_start;
    w.grp_ent = a.grp_ent;
    w.n_groups = a.n_groups;
    w.plan_ptr = a.plan_ptr;
    w.plan_w = a.plan_w;
    w.cpu_part = a.cpu_part;
    w.cpu_stride = a.cpu_stride != 0 ? a.cpu_stride : (size_t) a.n_embd;
    w.cpu_flag = a.cpu_flag;
    w.x = a.x;
    w.x_stride = a.x_stride;
    w.h = a.h;
    w.u = sc->u;
    w.cnt_gu = sc->cnt + kCntGU;
    w.part = a.part;
    w.sh_out = a.sh_out;
    w.out = a.out;
    w.out_stride = a.out_stride;
    for (int r = 0; r < 3; ++r) {
        w.suh[r] = a.lay.suh[r];
        w.svh[r] = a.lay.svh[r];
        w.tr[r] = a.lay.trellis[r];
    }
    w.T = a.T;
    w.k = a.k;
    w.n_embd = a.n_embd;
    w.n_ff = a.n_ff;
    w.limit = a.limit;
#if defined(MAYA_USE_HIP)
    if (!xsplit_set(a.T * 8, a.n_embd, a.n_ff, sc->xp, w.xp, w.gS, w.gkr, w.dS, w.dkr)) return false;
#else
    w.xp = sc->part;
    w.gS = 1;
    w.gkr = a.n_embd;
    if (a.mix.n == 0) {
        static const int env_s = [] {
            const char* v = std::getenv("MAYA_EXL3_GU_SPLIT");
            return v == nullptr ? -1 : std::atoi(v);
        }();
        if (env_s != 0 && env_s != 1 && a.n_embd >= 2048 && (a.n_embd % kCols) == 0) {
            const int sms = sm_count();
            const int base_blocks = (a.n_ff / kCols) * a.k * 2;
            int want = 1;
            if (env_s > 1) want = env_s;
            else if (base_blocks < 4 * sms) want = (base_blocks * 2 < 4 * sms && a.n_embd >= 4096) ? 4 : 2;
            while (want > 1 && (size_t) 128 * 2 * (size_t) want * (size_t) a.n_ff > kPartFloats) want >>= 1;
            if (want > 1) {
                w.gkr = ((a.n_embd + want - 1) / want + kCols - 1) / kCols * kCols;
                w.gS = (a.n_embd + w.gkr - 1) / w.gkr;
            }
        }
    }
#endif
    if (a.do_experts) {
        if (a.mix.n > 0) {
            const KMix k = kmix(a.mix);
            mix_launch(a.mix, [&](auto cb) {
                win_gu_mix_kernel<decltype(cb)::value><<<dim3((unsigned) (a.n_ff / kCols), (unsigned) groups, 2u), kThreads, 0, s>>>(w, k);
                EXL3_WIN_SWIGLU(w, groups, s);
                win_down_mix_kernel<decltype(cb)::value><<<dim3((unsigned) (a.n_embd / kCols), (unsigned) groups), kThreads, 0, s>>>(w, k);
            });
        } else {
#if defined(MAYA_USE_HIP)
            if (!sep_sums() && a.lay.k2[0] == a.lay.k2[1] && hip_win_prerot_on(a.lay.k2[0], a.lay.k2[2], a.lay.cb))
                w.gS = -std::max(1, w.gS);
#endif
            if (!dispatch<RunWin>(a.lay.k2[0], a.lay.cb, w, groups, s) ||
                !dispatch<RunWinDown>(a.lay.k2[2], a.lay.cb, w, groups, s)) {
                return false;
            }
        }
    }
    if (a.do_combine) {
#if !defined(MAYA_USE_HIP)
        if (a.wait_ptr != nullptr) exl3_launch_nopdl(win_wait_kernel, dim3(1), dim3(32), 0, s, a.wait_ptr, a.wait_val);
        exl3_launch(win_combine_kernel, dim3((unsigned) (a.n_embd / kCols), (unsigned) a.T), dim3(kCols), 0, s, w);
#else
        if (a.wait_ptr != nullptr) win_wait_kernel<<<1, 32, 0, s>>>(a.wait_ptr, a.wait_val);
        win_combine_kernel<<<dim3((unsigned) (a.n_embd / kCols), (unsigned) a.T), kCols, 0, s>>>(w);
#endif
    }
    launch_check("win_experts");
    return true;
}

// mma_supported() for the current device, cached (the prompt path's launches ask it each time)
bool mma_now() {
#if defined(MAYA_USE_HIP)
    return false;
#else
    static int known[64];   // 0: not asked yet, 1: no, 2: yes
    int dev = 0;
    cudaGetDevice(&dev);
    if (dev < 0 || dev >= 64) return mma_supported();
    if (known[dev] == 0) known[dev] = mma_supported() ? 2 : 1;
    return known[dev] == 2;
#endif
}

// Matrix prompt path: gfx11 by default, gfx12 with EXL3_WMMA_GFX12=1 (opt-in until it is measured on an
// RDNA4 GPU of ours; unset or 0 keeps gfx12 on the portable path), gfx950 with EXL3_WMMA_GFX950=1 (opt-in: it changes
// the sums' grouping, so the answers, against the portable path gfx950 had); EXL3_WMMA=0 disables all three. The RDNA4 numerical
// differences are accumulation grouping/rounding, as documented above rdna4_block_wmma,
// with the same weight and operand formats. Decode/verify kernels keep their arithmetic;
// a changed prefill state can still change later routing or generated tokens.
static bool wmma_now() {
#if defined(MAYA_USE_HIP)
    static const bool off = std::getenv("EXL3_WMMA") != nullptr && std::atoi(std::getenv("EXL3_WMMA")) == 0;
    static int known[64];   // 0: not asked yet, 1: no, 2: yes
    int dev = 0;
    cudaGetDevice(&dev);
    if (off || dev < 0 || dev >= 64) return false;
    if (known[dev] == 0) {
        cudaDeviceProp p{};
        const char* v = std::getenv("EXL3_WMMA_GFX12");
        const bool rdna4 = v != nullptr && std::atoi(v) != 0;
        const char* v950 = std::getenv("EXL3_WMMA_GFX950");
        const bool cdna4 = v950 != nullptr && std::atoi(v950) != 0;
        known[dev] = cudaGetDeviceProperties(&p, dev) == cudaSuccess &&
                     (std::strncmp(p.gcnArchName, "gfx11", 5) == 0 ||
                      (cdna4 && std::strncmp(p.gcnArchName, "gfx950", 6) == 0) ||
                      (rdna4 && std::strncmp(p.gcnArchName, "gfx12", 5) == 0)) ? 2 : 1;
    }
    return known[dev] == 2;
#else
    // sm_7x: the Volta / Turing wmma kernels (sm_80 and later take the mma.m16n8k16 ones)
    static const bool off = std::getenv("MAYA_EXL3_WMMA") != nullptr && std::atoi(std::getenv("MAYA_EXL3_WMMA")) == 0;
    static int known[64];
    int dev = 0;
    cudaGetDevice(&dev);
    if (off || dev < 0 || dev >= 64) return false;
    if (known[dev] == 0) {
        int major = 0;
        cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev);
        known[dev] = major == 7 ? 2 : 1;
    }
    return known[dev] == 2;
#endif
}
// the matrix-core prompt kernels' rows a block: 16 (EXL3_WMMA_ROWS=32: each weight tile decoded once for 32 rows -
// slower on a Radeon 8065S, 167 against 208 tokens/s on a 4K prompt: twice the shared memory, half the blocks a CU)
static int wmma_rows() {
    static const char* v = std::getenv("EXL3_WMMA_ROWS");
    static const int r = v != nullptr && std::atoi(v) == 32 ? 32 : 16;
    return r;
}
template <class F>
static void with_rows(F&& f) {   // (f(std::integral_constant<int, wmma_rows()>{}))
#if defined(MAYA_USE_HIP)
    if (wmma_rows() == 16) f(std::integral_constant<int, 16>{});
    else f(std::integral_constant<int, 32>{});
#else
    f(std::integral_constant<int, 16>{});   // (sm_7x: 32 rows' gate/up block is over the 48 KB of static shared memory)
#endif
}
// gfx11 (an RX 7900 XTX, DeepSeek-V4.1's experts): K2 4 and 5 (K = 2 and 2.5) with their tile words moved between
// lanes (permlane / ds_bpermute, no LDS stage), fitted to 8 waves a SIMD, 32 rows a block once a set has 64 rows
// (-17 to -18.5 % kernel time from 128 rows a set, none lost below; the freed registers let 32 rows and 8 waves fit
// together), and their LDS cut to let those waves run (out over xb, a 32-row block's gate in registers: another -13 to
// -15 %); from 128 rows a set, 64-row blocks at 6 waves (another -7 / -12 % at K2 4 / 5).  The same bits.  Other K2,
// other GPUs, EXL3_WMMA_ROWS set or EXL3_WMMA_SHAPE=0: the uniform blocks
static bool wmma_shape() {
#if defined(MAYA_USE_HIP)
    static const bool off = std::getenv("EXL3_WMMA_ROWS") != nullptr ||
                            (std::getenv("EXL3_WMMA_SHAPE") != nullptr && std::atoi(std::getenv("EXL3_WMMA_SHAPE")) == 0);
    static signed char known[64] = {};
    int dev = -1;
    cudaGetDevice(&dev);
    if (off || dev < 0 || dev >= 64) return false;
    if (known[dev] == 0) {
        cudaDeviceProp p;
        known[dev] = cudaGetDeviceProperties(&p, dev) == cudaSuccess && std::strncmp(p.gcnArchName, "gfx11", 5) == 0
                         ? 1
                         : -1;
    }
    return known[dev] == 1;
#else
    return false;
#endif
}
static bool k2_prerot_ok(int k2) { return k2 == 4 || k2 == 5 || k2 == 6 || k2 == 8; }
static bool can_prerot_down(const SetArgs& sa, const uint16_t* h16, int ldh) {
    return sa.pre_rot_down && wmma_now() && wmma_shape() && sa.mix.n == 0 && sa.lay.cb == 2 &&
           sa.lay.k2[0] == sa.lay.k2[1] && k2_prerot_ok(sa.lay.k2[0]) && k2_prerot_ok(sa.lay.k2[2]) &&
           (ldh & 3) == 0 && (((uintptr_t) h16 & 7u) == 0u);
}
bool hip_set_prerot_supported(const ExpertLayout& lay) {
#if defined(MAYA_USE_HIP)
    return wmma_now() && wmma_shape() && lay.cb == 2 && lay.k2[0] == lay.k2[1] &&
           k2_prerot_ok(lay.k2[0]) && k2_prerot_ok(lay.k2[2]);
#else
    (void) lay;
    return false;
#endif
}
bool hip_set_fused_supported(const ExpertLayout& lay) {
#if defined(MAYA_USE_HIP)
    return wmma_now() && wmma_shape() && lay.cb == 2 && k2_prerot_ok(lay.k2[2]);
#else
    (void) lay;
    return false;
#endif
}
template <int K2, int cb> struct RunWmmaGateUp {
    static void run(const SetArgs& a, const float* x, int ldx, const int* idx, uint16_t* h, int ldh, cudaStream_t s) {
#if defined(MAYA_USE_HIP)
        if constexpr (K2 == 4 || K2 == 5 || K2 == 6 || K2 == 8)
            if (wmma_shape()) {
                const bool pre_rot = (cb == 2) && can_prerot_down(a, h, ldh);
                auto go = [&](auto nr, auto w6) {
                    constexpr int NR = decltype(nr)::value;
                    const dim3 grid((a.max_rows + NR - 1) / NR, a.n_ff / kCols, a.n_exp);
                    auto launch = [&](auto pr_c) {
                        constexpr bool PR = decltype(pr_c)::value;
                        if constexpr (decltype(w6)::value)
                            wmma_set6_kernel<K2, cb, true, NR, true, PR><<<grid, kThreads, 0, s>>>(
                                kset(a), x, ldx, idx, h, ldh, nullptr, 0);
                        else
                            wmma_set8_kernel<K2, cb, true, NR, true, PR><<<grid, kThreads, 0, s>>>(
                                kset(a), x, ldx, idx, h, ldh, nullptr, 0);
                    };
                    if constexpr (cb == 2) {
                        if (pre_rot) launch(std::true_type{});
                        else launch(std::false_type{});
                    } else {
                        launch(std::false_type{});
                    }
                };
                if (a.max_rows >= 128) go(std::integral_constant<int, 64>{}, std::true_type{});
                else if (a.max_rows >= 64) go(std::integral_constant<int, 32>{}, std::false_type{});
                else go(std::integral_constant<int, 16>{}, std::false_type{});
                return;
            }
#endif
        with_rows([&](auto nr) {
            constexpr int NR = decltype(nr)::value;
            wmma_set_kernel<K2, cb, true, NR><<<dim3((a.max_rows + NR - 1) / NR, a.n_ff / kCols, a.n_exp), kThreads, 0,
                                                s>>>(kset(a), x, ldx, idx, h, ldh, nullptr, 0);
        });
    }
};
template <int K2, int cb> struct RunWmmaDown {
    static void run(const SetArgs& a, const uint16_t* h, int ldh, float* y, int ldy, cudaStream_t s) {
#if defined(MAYA_USE_HIP)
        if constexpr (K2 == 4 || K2 == 5 || K2 == 6 || K2 == 8)
            if (wmma_shape()) {
                const bool pre_rot = (cb == 2) && can_prerot_down(a, h, ldh);
                const bool fused_acc = (cb == 2) && a.acc_tok != nullptr && a.acc_w != nullptr && a.mix.n == 0;
                auto go = [&](auto nr, auto w6) {
                    constexpr int NR = decltype(nr)::value;
                    const dim3 grid((a.max_rows + NR - 1) / NR, a.n_embd / kCols, a.n_exp);
                    auto launch = [&](auto pr_c, auto fa_c) {
                        constexpr bool PR = decltype(pr_c)::value;
                        constexpr bool FA = decltype(fa_c)::value;
                        if constexpr (decltype(w6)::value)
                            wmma_set6_kernel<K2, cb, false, NR, true, PR, FA><<<grid, kThreads, 0, s>>>(
                                kset(a), nullptr, 0, nullptr, const_cast<uint16_t*>(h), ldh, y, ldy);
                        else
                            wmma_set8_kernel<K2, cb, false, NR, true, PR, FA><<<grid, kThreads, 0, s>>>(
                                kset(a), nullptr, 0, nullptr, const_cast<uint16_t*>(h), ldh, y, ldy);
                    };
                    if constexpr (cb == 2) {
                        if (pre_rot && fused_acc) launch(std::true_type{}, std::true_type{});
                        else if (pre_rot) launch(std::true_type{}, std::false_type{});
                        else if (fused_acc) launch(std::false_type{}, std::true_type{});
                        else launch(std::false_type{}, std::false_type{});
                    } else {
                        launch(std::false_type{}, std::false_type{});
                    }
                };
                if (a.max_rows >= 128) go(std::integral_constant<int, 64>{}, std::true_type{});
                else if (a.max_rows >= 64) go(std::integral_constant<int, 32>{}, std::false_type{});
                else go(std::integral_constant<int, 16>{}, std::false_type{});
                return;
            }
#endif
        with_rows([&](auto nr) {
            constexpr int NR = decltype(nr)::value;
            wmma_set_kernel<K2, cb, false, NR><<<dim3((a.max_rows + NR - 1) / NR, a.n_embd / kCols, a.n_exp), kThreads,
                                                 0, s>>>(kset(a), nullptr, 0, nullptr, const_cast<uint16_t*>(h), ldh, y, ldy);
        });
    }
};

bool prompt_tc() {
#if defined(MAYA_USE_HIP)
    return false;
#else
    return mma_supported() || wmma_now();
#endif
}

bool prompt_wmma() { return wmma_now(); }

bool mma_supported() {
#if defined(MAYA_USE_HIP)
    return false;
#else
    return cached_dev_major() >= 8;
#endif
}

void set_gate_up(const SetArgs& sa, const float* x, int ldx, const int* row_idx, uint16_t* h16, int ldh,
                 cudaStream_t s) {
    if (sa.mix.n > 0) {   // (a mixed layer: every expert's own address and class, the portable kernels everywhere)
        if (sa.n_exp <= 0 || sa.max_rows <= 0) return;
        if (sa.eptr == nullptr || !mixed_ok(sa.mix, "set_gate_up")) return;
        const KMix k = kmix(sa.mix);
#if defined(MAYA_USE_HIP)
        if (wmma_now()) {
            mix_launch(sa.mix, [&](auto cb) {
                with_rows([&](auto nr) {
                    constexpr int NR = decltype(nr)::value;
                    wmma_set_mix_kernel<decltype(cb)::value, true, NR>
                        <<<dim3((sa.max_rows + NR - 1) / NR, sa.n_ff / kCols, sa.n_exp), kThreads, 0, s>>>(
                            ksetmix(sa), k, x, ldx, row_idx, h16, ldh, nullptr, 0);
                });
            });
            launch_check("set_gate_up (mixed, matrix cores)");
            return;
        }
#endif
        mix_launch(sa.mix, [&](auto cb) {
            set_mix_kernel<decltype(cb)::value, true>
                <<<dim3((sa.max_rows + kTok - 1) / kTok, sa.n_ff / kCols, sa.n_exp), kThreads, 0, s>>>(
                    ksetmix(sa), k, x, ldx, row_idx, h16, ldh, nullptr, 0);
        });
        launch_check("set_gate_up (mixed)");
        return;
    }
#if !defined(MAYA_USE_HIP)
    if (!mma_now()) {   // (before sm_80: the portable kernels - on sm_7x the wmma ones)
        if (sa.n_exp <= 0 || sa.max_rows <= 0) return;
        if (wmma_now() && sa.lay.k2[0] == sa.lay.k2[1] &&
            dispatch<RunWmmaGateUp>(sa.lay.k2[0], sa.lay.cb, sa, x, ldx, row_idx, h16, ldh, s)) {
            launch_check("set_gate_up (Volta tensor cores)");
            return;
        }
        if (sa.lay.k2[0] != sa.lay.k2[1] || !dispatch<RunHipGateUp>(sa.lay.k2[0], sa.lay.cb, sa, x, ldx, row_idx, h16, ldh, s)) {
            std::fprintf(stderr, "exl3 set_gate_up: unsupported layout\n");
            g_launch_errors.fetch_add(1, std::memory_order_relaxed);
            return;
        }
        launch_check("set_gate_up (portable)");
        return;
    }
    if (sa.lay.k2[0] != sa.lay.k2[1]) {
        std::fprintf(stderr, "exl3 set_gate_up: gate K %g != up K %g\n", sa.lay.k2[0] / 2.0, sa.lay.k2[1] / 2.0);
        g_launch_errors.fetch_add(1, std::memory_order_relaxed);
        return;
    }
    if (sa.n_exp <= 0 || sa.max_rows <= 0) return;
    tc::GArgs a{};
    a.wbase = sa.wbase;
    a.stride = sa.stride;
    for (int r = 0; r < 2; ++r) {
        a.tr[r] = sa.lay.trellis[r];
        a.suh[r] = sa.lay.suh[r];
        a.svh[r] = sa.lay.svh[r];
        a.ld[r] = sa.n_ff / 16;
    }
    a.bounds = sa.bounds;
    a.row0 = sa.row0;
    a.k = sa.n_embd;
    a.n = sa.n_ff;
    a.xf = x;
    a.idx = row_idx;
    a.ldx = ldx;
    a.h = (__half*) h16;
    a.ldh = ldh;
    a.limit = sa.limit;
    a.suh[2] = sa.lay.suh[2];
    a.pre_rot_down = (sa.pre_rot_down && sa.lay.k2[2] <= 8 && (sa.n_ff & 7) == 0 && (((uintptr_t) h16) & 15u) == 0u) ? 1 : 0;
    if (sa.h_bounds != nullptr) {
        tc_compact::GArgs ca{};
        ca.wbase = sa.wbase;
        ca.stride = sa.stride;
        for (int r = 0; r < 2; ++r) {
            ca.tr[r] = sa.lay.trellis[r];
            ca.suh[r] = sa.lay.suh[r];
            ca.svh[r] = sa.lay.svh[r];
            ca.ld[r] = sa.n_ff / 16;
        }
        ca.suh[2] = sa.lay.suh[2];
        ca.bounds = sa.bounds;
        ca.row0 = sa.row0;
        ca.k = sa.n_embd;
        ca.n = sa.n_ff;
        static const bool gu_x16 = [] {
            const char* v = getenv("MAYA_EXL3_GU_X16");
            return v == nullptr || std::atoi(v) != 0;
        }();
        if (gu_x16 && sa.x16 != nullptr) {
            ca.xf = nullptr;
            ca.xh = (const __half*) sa.x16;
        } else {
            ca.xf = x;
        }
        ca.idx = row_idx;
        ca.ldx = ldx;
        ca.h = (__half*) h16;
        ca.ldh = ldh;
        ca.limit = sa.limit;
        ca.pre_rot = sa.pre_rot_down;
        if (launch_compact_set<RunGateUpCompact>(sa.lay.k2[0], sa.lay.cb, sa, ca, sa.n_ff, tc_gu_max_bm(), s)) {
            launch_check("set_gate_up (compact)");
            return;
        }
    }
    if (!dispatch<RunGateUp>(sa.lay.k2[0], sa.lay.cb, a, sa.max_rows, sa.n_ff, sa.n_exp, s))
        std::fprintf(stderr, "exl3 set_gate_up: K %g cb %d\n", sa.lay.k2[0] / 2.0, sa.lay.cb);
    launch_check("set_gate_up");
#else
    if (sa.n_exp <= 0 || sa.max_rows <= 0) return;
    if (wmma_now() && sa.lay.k2[0] == sa.lay.k2[1] &&
        dispatch<RunWmmaGateUp>(sa.lay.k2[0], sa.lay.cb, sa, x, ldx, row_idx, h16, ldh, s)) {
        launch_check("HIP set_gate_up (matrix cores)");
        return;
    }
    if (sa.lay.k2[0] != sa.lay.k2[1] || !dispatch<RunHipGateUp>(sa.lay.k2[0], sa.lay.cb, sa, x, ldx, row_idx, h16, ldh, s)) {
        std::fprintf(stderr, "exl3 HIP set_gate_up: unsupported layout\n");
        g_launch_errors.fetch_add(1, std::memory_order_relaxed);
        return;
    }
    launch_check("HIP set_gate_up");
#endif
}

void set_down(const SetArgs& sa, const uint16_t* h16, int ldh, float* y, int ldy, cudaStream_t s) {
    if (sa.mix.n > 0) {
        if (sa.n_exp <= 0 || sa.max_rows <= 0) return;
        if (sa.eptr == nullptr || !mixed_ok(sa.mix, "set_down")) return;
        const KMix k = kmix(sa.mix);
#if defined(MAYA_USE_HIP)
        if (wmma_now()) {
            mix_launch(sa.mix, [&](auto cb) {
                with_rows([&](auto nr) {
                    constexpr int NR = decltype(nr)::value;
                    wmma_set_mix_kernel<decltype(cb)::value, false, NR>
                        <<<dim3((sa.max_rows + NR - 1) / NR, sa.n_embd / kCols, sa.n_exp), kThreads, 0, s>>>(
                            ksetmix(sa), k, nullptr, 0, nullptr, const_cast<uint16_t*>(h16), ldh, y, ldy);
                });
            });
            launch_check("set_down (mixed, matrix cores)");
            return;
        }
#endif
        mix_launch(sa.mix, [&](auto cb) {
            set_mix_kernel<decltype(cb)::value, false>
                <<<dim3((sa.max_rows + kTok - 1) / kTok, sa.n_embd / kCols, sa.n_exp), kThreads, 0, s>>>(
                    ksetmix(sa), k, nullptr, 0, nullptr, const_cast<uint16_t*>(h16), ldh, y, ldy);
        });
        launch_check("set_down (mixed)");
        return;
    }
#if !defined(MAYA_USE_HIP)
    if (sa.n_exp <= 0 || sa.max_rows <= 0) return;
    if (!mma_now()) {   // (before sm_80: the portable kernels - on sm_7x the wmma ones)
        if (wmma_now() && dispatch<RunWmmaDown>(sa.lay.k2[2], sa.lay.cb, sa, h16, ldh, y, ldy, s)) {
            launch_check("set_down (Volta tensor cores)");
            return;
        }
        if (!dispatch<RunHipDown>(sa.lay.k2[2], sa.lay.cb, sa, h16, ldh, y, ldy, s))
            g_launch_errors.fetch_add(1, std::memory_order_relaxed);
        else
            launch_check("set_down (portable)");
        return;
    }
    tc::GArgs a{};
    a.wbase = sa.wbase;
    a.stride = sa.stride;
    a.tr[0] = sa.lay.trellis[2];
    a.suh[0] = sa.lay.suh[2];
    a.svh[0] = sa.lay.svh[2];
    a.ld[0] = sa.n_embd / 16;
    a.bounds = sa.bounds;
    a.row0 = sa.row0;
    a.k = sa.n_ff;
    a.n = sa.n_embd;
    a.xh = (const __half*) h16;
    a.ldx = ldh;
    a.y = y;
    a.ldy = ldy;
    a.acc_tok = sa.acc_tok;
    a.acc_w = sa.acc_w;
    a.pre_rot_down = (sa.pre_rot_down && sa.lay.k2[2] <= 8 && (sa.n_ff & 7) == 0 && (((uintptr_t) h16) & 15u) == 0u) ? 1 : 0;
    if (sa.h_bounds != nullptr && sa.acc_tok == nullptr) {
        tc_compact::GArgs ca{};
        ca.wbase = sa.wbase;
        ca.stride = sa.stride;
        ca.tr[0] = sa.lay.trellis[2];
        ca.suh[0] = sa.lay.suh[2];
        ca.svh[0] = sa.lay.svh[2];
        ca.ld[0] = sa.n_embd / 16;
        ca.bounds = sa.bounds;
        ca.row0 = sa.row0;
        ca.k = sa.n_ff;
        ca.n = sa.n_embd;
        ca.xh = (const __half*) h16;
        ca.ldx = ldh;
        ca.y = y;
        ca.ldy = ldy;
        ca.pre_rot = sa.pre_rot_down;
        if (launch_compact_set<RunGemmCompact>(sa.lay.k2[2], sa.lay.cb, sa, ca, sa.n_embd, tc_down_max_bm(), s)) {
            launch_check("set_down (compact)");
            return;
        }
    }
    if (!dispatch<RunGemm>(sa.lay.k2[2], sa.lay.cb, a, sa.max_rows, sa.n_embd, sa.n_exp, s))
        std::fprintf(stderr, "exl3 set_down: K %g cb %d\n", sa.lay.k2[2] / 2.0, sa.lay.cb);
    launch_check("set_down");
#else
    if (sa.n_exp <= 0 || sa.max_rows <= 0) return;
    if (wmma_now() && dispatch<RunWmmaDown>(sa.lay.k2[2], sa.lay.cb, sa, h16, ldh, y, ldy, s)) {
        launch_check("HIP set_down (matrix cores)");
        return;
    }
    if (!dispatch<RunHipDown>(sa.lay.k2[2], sa.lay.cb, sa, h16, ldh, y, ldy, s)) {
        g_launch_errors.fetch_add(1, std::memory_order_relaxed);
        return;
    }
    launch_check("HIP set_down");
#endif
}

void gemm_rows(const Mat& m, const uint16_t* x16, int ldx, int rows, float* y, int ldy, float beta, cudaStream_t s) {
#if !defined(MAYA_USE_HIP)
    if (rows <= 0) return;
    if (!mma_now()) {   // (before sm_80: the portable kernels)
        if (!supported(m) || !dispatch<RunHipRows>(m.k2, m.cb, m, x16, ldx, rows, y, ldy, beta, s))
            g_launch_errors.fetch_add(1, std::memory_order_relaxed);
        else
            launch_check("gemm_rows (portable)");
        return;
    }
    tc::GArgs a{};
    a.wbase = nullptr;
    a.tr[0] = (size_t) m.trellis;
    a.suh[0] = (size_t) m.suh;
    a.svh[0] = (size_t) m.svh;
    a.ld[0] = m.ld > 0 ? m.ld : m.n / 16;
    a.m = rows;
    a.k = m.k;
    a.n = m.n;
    a.xh = (const __half*) x16;
    a.ldx = ldx;
    a.y = y;
    a.ldy = ldy;
    a.beta = beta;
    if (!supported(m) || !dispatch<RunGemm>(m.k2, m.cb, a, rows, m.n, 1, s)) {
        std::fprintf(stderr, "exl3 gemm_rows: unsupported matrix\n");
        g_launch_errors.fetch_add(1, std::memory_order_relaxed);
        return;
    }
    launch_check("gemm_rows");
#else
    if (rows <= 0) return;
#if defined(MAYA_USE_HIP)
    static const bool gemm_wmma_on = [] {
        const char* v = std::getenv("EXL3_WMMA_GEMM");
        return v == nullptr || std::atoi(v) != 0;
    }();
    if (gemm_wmma_on && rows >= 16 && wmma_gfx11_min_blk() > 0 && supported(m) &&
        dispatch<RunWmmaRows>(m.k2, m.cb, m, x16, ldx, rows, y, ldy, beta, s)) {
        launch_check("HIP gemm_rows WMMA");
        return;
    }
#endif
    if (!supported(m) || !dispatch<RunHipRows>(m.k2, m.cb, m, x16, ldx, rows, y, ldy, beta, s)) {
        g_launch_errors.fetch_add(1, std::memory_order_relaxed);
        return;
    }
    launch_check("HIP gemm_rows");
#endif
}

void reconstruct_rows(const Mat& m, uint16_t* dst, bool bf16, cudaStream_t s) {
    if (!supported(m) || !dispatch<RunRows>(m.k2, m.cb, m, dst, bf16, s)) {
        std::fprintf(stderr, "exl3 reconstruct_rows: unsupported matrix\n");
        g_launch_errors.fetch_add(1, std::memory_order_relaxed);
        return;
    }
    launch_check("reconstruct_rows");
}

void reconstruct_inner_rows(const Mat& m, uint16_t* dst, cudaStream_t s) {
    if (!supported(m) || !dispatch<RunInnerRows>(m.k2, m.cb, m, dst, s)) {
        std::fprintf(stderr, "exl3 reconstruct_inner_rows: unsupported matrix\n");
        g_launch_errors.fetch_add(1, std::memory_order_relaxed);
        return;
    }
    launch_check("reconstruct_inner_rows");
}

void rows_rot_f16(const float* x, int ldx, const int* idx, int nrows, int ncols, const uint16_t* suh, uint16_t* out,
                  cudaStream_t s) {
    if (nrows <= 0) return;
    const long long warps = (long long) nrows * (ncols / kCols);
    rows_rot_f16_kernel<<<(unsigned) ((warps + kWarps - 1) / kWarps), kThreads, 0, s>>>(x, ldx, idx, nrows, ncols, suh,
                                                                                         out);
    launch_check("rows_rot_f16");
}

void rows_rot_f16_from_f16(const uint16_t* x16, int ldx, int nrows, int ncols, const uint16_t* suh, uint16_t* out,
                           cudaStream_t s) {
    if (nrows <= 0) return;
    const long long warps = (long long) nrows * (ncols / kCols);
    rows_rot_f16_from_f16_kernel<<<(unsigned) ((warps + kWarps - 1) / kWarps), kThreads, 0, s>>>(
        x16, ldx, nrows, ncols, suh, out);
    launch_check("rows_rot_f16_from_f16");
}

void rows_rot_f16_pair(const float* x, int ldx, const int* idx, int nrows, int ncols, const uint16_t* suh0,
                       const uint16_t* suh1, uint16_t* out0, uint16_t* out1, cudaStream_t s) {
    if (nrows <= 0) return;
    const long long warps = (long long) nrows * (ncols / kCols);
    rows_rot_f16_pair_kernel<<<(unsigned) ((warps + kWarps - 1) / kWarps), kThreads, 0, s>>>(
        x, ldx, idx, nrows, ncols, suh0, suh1, out0, out1);
    launch_check("rows_rot_f16_pair");
}

void rows_rot_swiglu_rot_f16(const float* gu, int ldg, int nrows, int nff, const uint16_t* sv_g, const uint16_t* sv_u,
                             const uint16_t* su_d, float limit, uint16_t* h16, cudaStream_t s) {
    if (nrows <= 0) return;
    const long long warps = (long long) nrows * (nff / kCols);
    rows_rot_swiglu_rot_f16_kernel<<<(unsigned) ((warps + kWarps - 1) / kWarps), kThreads, 0, s>>>(
        gu, ldg, nrows, nff, sv_g, sv_u, su_d, limit, h16);
    launch_check("rows_rot_swiglu_rot_f16");
}

void rows_rot_swiglu_rot_f16_from_f16(const uint16_t* gu16, int ldg, int nrows, int nff, const uint16_t* sv_g,
                                      const uint16_t* sv_u, const uint16_t* su_d, float limit, uint16_t* h16,
                                      cudaStream_t s) {
    if (nrows <= 0) return;
    const int64_t warps = (int64_t) nrows * (nff / kCols);
    rows_rot_swiglu_rot_f16_from_f16_kernel<<<(unsigned) ((warps + kWarps - 1) / kWarps), kThreads, 0, s>>>(
        gu16, ldg, nrows, nff, sv_g, sv_u, su_d, limit, h16);
    launch_check("rows_rot_swiglu_rot_f16_from_f16");
}
void rows_rot_swiglu_rot_f16_2buf(const uint16_t* g16, const uint16_t* u16, int nrows, int nff,
                                  const uint16_t* sv_g, const uint16_t* sv_u, const uint16_t* su_d, float limit,
                                  uint16_t* h16, cudaStream_t s) {
    if (nrows <= 0) return;
    const int64_t warps = (int64_t) nrows * (nff / kCols);
    rows_rot_swiglu_rot_f16_2buf_kernel<<<(unsigned) ((warps + kWarps - 1) / kWarps), kThreads, 0, s>>>(
        g16, u16, nrows, nff, sv_g, sv_u, su_d, limit, h16);
    launch_check("rows_rot_swiglu_rot_f16_2buf");
}


void rows_rot_out(float* y, int ldy, int nrows, int ncols, const uint16_t* svh, cudaStream_t s) {
    if (nrows <= 0) return;
    const long long warps = (long long) nrows * (ncols / kCols);
    rows_rot_out_kernel<<<(unsigned) ((warps + kWarps - 1) / kWarps), kThreads, 0, s>>>(y, ldy, nrows, ncols, svh);
    launch_check("rows_rot_out");
}

void rows_f16(const float* x, int ldx, const int* idx, int nrows, int ncols, uint16_t* out, cudaStream_t s) {
    if (nrows <= 0) return;
    rows_f16_kernel<<<dim3((unsigned) std::min(8, (ncols + 255) / 256), (unsigned) nrows), 256, 0, s>>>(x, ldx, idx,
                                                                                                         ncols, out);
    launch_check("rows_f16");
}

void rows_rot_out_f16_to_f32(const uint16_t* y16, int ld16, float* y, int ldy, int nrows, int ncols,
                             const uint16_t* svh, cudaStream_t s) {
    if (nrows <= 0) return;
    const long long warps = (long long) nrows * (ncols / kCols);
    rows_rot_out_f16_to_f32_kernel<<<(unsigned) ((warps + kWarps - 1) / kWarps), kThreads, 0, s>>>(
        y16, ld16, y, ldy, nrows, ncols, svh);
    launch_check("rows_rot_out_f16_to_f32");
}

void reconstruct_inner(const Mat& m, uint16_t* dst, cudaStream_t s) {
    if (!supported(m) || !dispatch<RunInner>(m.k2, m.cb, m, dst, s)) {
        std::fprintf(stderr, "exl3 reconstruct_inner: unsupported matrix\n");
        g_launch_errors.fetch_add(1, std::memory_order_relaxed);
        return;
    }
    launch_check("reconstruct_inner");
}

#if !defined(MAYA_USE_HIP)
extern "C" void exl3_install_launch_hook(void (*h)(const void*, dim3, dim3, size_t, cudaStream_t, int,
                                                   const unsigned short*, void* const*)) {
    g_exl3_launch_hook = h;
}
#endif

}  // namespace maya::kernels::exl3
