// src/kernels/cuda/dense_i8_tc.cu - Clean-room MIT INT8 Tensor Core dense GEMM (sm_75+: Turing..Blackwell).
//
// MIT License
// Copyright (c) 2026 Niko1221 and the Strata contributors
//
// Derived strictly from NVIDIA PTX ISA mma.sync.aligned.m16n8k32 / m16n8k16 (sm_80+) and m8n8k16 (sm_75)
// (.s32.s8.s8.s32) and standard GGUF block layouts (Q8_0=8, Q2_K=10, Q3_K=11, Q4_K=12, Q5_K=13, Q6_K=14,
// IQ3_XXS=18, IQ4_NL=20, IQ3_S=21, IQ4_XS=23).
//   - Decode / verify (`dense_i8_tc_mmvq`): K-chunked shared-memory activation caching (K_CHUNK=256 -> only ~5 KB smem
//     per CTA for T <= 16, high occupancy across all K = 256..10240) + warp-level INT8 Tensor Core accumulation.
//   - Prompt prefill (`dense_i8_tc_prefill`): quantizes FP16 activations -> block_q8_1 into caller's scratch, then runs
//     64-row x 64-token INT8 Tensor Core tiles reading quantized GGUF weight blocks directly (no global FP16 weight
//     dequantization round-trip).
#include "strata/kernels/dense_i8_tc.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/kernels/window_limits.hpp"
#include "strata/kernels/pdl.hpp"
#include "strata/core/defaults_026.hpp"
#include "strata/core/sm120_series.hpp"
#include "strata/core/nv8211.hpp"
#include "strata/core/emulate.hpp"
#include "strata/core/kqp_cuda.hpp"
#include "strata/core/kqp_amd.hpp"
#include "strata/core/kqp_parallel.hpp"
#include "strata/core/r9700_q4.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#define GGML_COMMON_DECL_CUDA
#define GGML_COMMON_IMPL_CUDA
#include "ggml-common.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace strata::kernels {
namespace {

constexpr int kTypeQ8_0 = 8;
constexpr int kTypeQ2_K = 10;
constexpr int kTypeQ3_K = 11;
constexpr int kTypeQ4_K = 12;
constexpr int kTypeQ5_K = 13;
constexpr int kTypeQ6_K = 14;
constexpr int kTypeIQ3_XXS = 18;
constexpr int kTypeIQ4_NL = 20;
constexpr int kTypeIQ3_S = 21;
constexpr int kTypeIQ4_XS = 23;

struct Q81Block {
    half2 ds;
    int8_t qs[32];
};
static_assert(sizeof(Q81Block) == 36);

#if !defined(__HIPCC__) && (!defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 750)
#define STRATA_DENSE_I8_SM80 1
#else
#define STRATA_DENSE_I8_SM80 0
#endif

// Standard IQ4_NL / IQ4_XS non-linear int8 codebook packed as 4 little-endian uint32 immediates:
//   {-127, -104, -83, -65}, {-49, -35, -22, -10}, {1, 13, 25, 38}, {53, 69, 89, 113}
constexpr uint32_t kIq4NlW0 = 0xBFAD9881u;
constexpr uint32_t kIq4NlW1 = 0xF6EADDCFu;
constexpr uint32_t kIq4NlW2 = 0x26190D01u;
constexpr uint32_t kIq4NlW3 = 0x71594535u;

// Unaligned-safe 32-bit load from 2-byte-aligned GGUF blocks (Q8_0=34B, Q3_K=110B, Q6_K=210B, IQ3_XXS=98B, IQ4_NL=18B, IQ3_S=110B, IQ4_XS=136B).
__device__ __forceinline__ uint32_t ld32_b2(const uint8_t* p) {
    const uint16_t* p16 = reinterpret_cast<const uint16_t*>(p);
    return (uint32_t) __ldg(p16) | ((uint32_t) __ldg(p16 + 1) << 16);
}

__device__ __forceinline__ float ld_fp16_b2(const uint8_t* p) {
    const uint16_t bits = __ldg(reinterpret_cast<const uint16_t*>(p));
    return __half2float(__ushort_as_half(bits));
}

// Fast 16-entry signed int8 LUT: maps 4 low nibbles -> .x and 4 high nibbles -> .y.
#if defined(__HIPCC__)
__device__ __forceinline__ uint2 iq4nl_lut8(uint32_t q4_bytes) {
#if defined(__HIP_DEVICE_COMPILE__)
    // Fast 6-inst AMDGPU v_perm_b32 16-entry LUT (bit-identical to native_mmvq.cu:480).
    const uint32_t q_even = q4_bytes;
    const uint32_t q_odd  = q4_bytes >> 4;
    const uint32_t el = __builtin_amdgcn_perm(kIq4NlW1, kIq4NlW0, q_even & 0x07070707u);
    const uint32_t ol = __builtin_amdgcn_perm(kIq4NlW1, kIq4NlW0, q_odd  & 0x07070707u);
    const uint32_t eh = __builtin_amdgcn_perm(kIq4NlW3, kIq4NlW2, q_even & 0x07070707u);
    const uint32_t oh = __builtin_amdgcn_perm(kIq4NlW3, kIq4NlW2, q_odd  & 0x07070707u);
    return make_uint2(
        __builtin_amdgcn_perm(eh, el, 0x03020100u | ((q_even & 0x08080808u) >> 1)),
        __builtin_amdgcn_perm(oh, ol, 0x03020100u | ((q_odd  & 0x08080808u) >> 1)));
#else
    static constexpr int8_t kTab[16] = {
        -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113
    };
    uint32_t lo = 0u, hi = 0u;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint32_t b = (q4_bytes >> (8 * i)) & 0xFFu;
        lo |= (static_cast<uint32_t>(static_cast<uint8_t>(kTab[b & 0xFu])) << (8 * i));
        hi |= (static_cast<uint32_t>(static_cast<uint8_t>(kTab[b >> 4])) << (8 * i));
    }
    return make_uint2(lo, hi);
#endif
}
#else
__device__ __forceinline__ uint2 iq4nl_lut8(uint32_t q4_bytes) {
    const uint32_t sel = 0x32103210u | ((q4_bytes & 0x88888888u) >> 1);
    const uint32_t lo0 = __byte_perm(kIq4NlW0, kIq4NlW1, q4_bytes);
    const uint32_t hi0 = __byte_perm(kIq4NlW2, kIq4NlW3, q4_bytes);
    const uint32_t t0 = __byte_perm(lo0, hi0, sel);
    const uint32_t lo1 = __byte_perm(kIq4NlW0, kIq4NlW1, q4_bytes >> 16);
    const uint32_t hi1 = __byte_perm(kIq4NlW2, kIq4NlW3, q4_bytes >> 16);
    const uint32_t t1 = __byte_perm(lo1, hi1, sel >> 16);
    return make_uint2(__byte_perm(t0, t1, 0x6420), __byte_perm(t0, t1, 0x7531));
}
#endif

// Expand 4 sign bits (low nibble of n) into per-byte 0x00 / 0xFF mask, then negate masked positive grid bytes.
__device__ __forceinline__ uint32_t apply_sign_nib4(uint32_t g, uint32_t n) {
    const uint32_t b = ((n & 0xFu) * 0x00204081u) & 0x01010101u;
    const uint32_t m = (b << 8) - b;
    return (g ^ m) + b;
}

// Decode Q3_K signed 6-bit scale (us - 32) at sub-block index is in 0..15.
__device__ __forceinline__ int decode_q3k_scale(const uint8_t* scales, int is) {
    const int us = is < 4  ? ((scales[is] & 0xF) | (((scales[is + 8] >> 0) & 3) << 4)) :
                   is < 8  ? ((scales[is] & 0xF) | (((scales[is + 4] >> 2) & 3) << 4)) :
                   is < 12 ? ((scales[is - 8] >> 4) | (((scales[is] >> 4) & 3) << 4)) :
                             ((scales[is - 8] >> 4) | (((scales[is - 4] >> 6) & 3) << 4));
    return us - 32;
}

// Decode Q4_K / Q5_K 6-bit scale and min for sub-block sb in 0..7.
__device__ __forceinline__ void decode_k4_scale_min(const uint8_t* scales, int sb, float& sc, float& mn) {
    uint8_t s, m;
    if (sb < 4) {
        s = scales[sb] & 63u;
        m = scales[sb + 4] & 63u;
    } else {
        s = (scales[sb + 4] & 0x0Fu) | ((scales[sb - 4] >> 6) << 4);
        m = (scales[sb + 4] >> 4) | ((scales[sb] >> 6) << 4);
    }
    sc = (float) s;
    mn = (float) m;
}

#if STRATA_DENSE_I8_SM80
__device__ __forceinline__ void mma_s8_m16n8k32(int32_t (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                                uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
    asm volatile(
        "mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0, %1}, {%2}, {%3}, {%0, %1};\n"
        "mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0, %1}, {%4}, {%5}, {%0, %1};\n"
        : "+r"(d[0]), "+r"(d[1])
        : "r"(a0), "r"(b0), "r"(a2), "r"(b1));
    asm volatile(
        "mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0, %1}, {%2}, {%3}, {%0, %1};\n"
        "mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0, %1}, {%4}, {%5}, {%0, %1};\n"
        : "+r"(d[2]), "+r"(d[3])
        : "r"(a1), "r"(b0), "r"(a3), "r"(b1));
#else
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#endif
}

__device__ __forceinline__ void mma_s8_m16n8k16(int32_t (&d)[4], uint32_t a0, uint32_t a1, uint32_t b0) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
    asm volatile(
        "mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0, %1}, {%2}, {%3}, {%0, %1};\n"
        : "+r"(d[0]), "+r"(d[1])
        : "r"(a0), "r"(b0));
    asm volatile(
        "mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0, %1}, {%2}, {%3}, {%0, %1};\n"
        : "+r"(d[2]), "+r"(d[3])
        : "r"(a1), "r"(b0));
#else
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 "
        "{%0, %1, %2, %3}, {%4, %5}, {%6}, {%0, %1, %2, %3};\n"
        : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
        : "r"(a0), "r"(a1), "r"(b0));
#endif
}
#endif

// ---- FP16 -> block_q8_1 quantizer for prefill activations (1 warp = 32 elements = 1 block_q8_1) ----
__global__ void quantize_f16_to_q8_1_kernel(const uint16_t* __restrict__ x_f16, Q81Block* __restrict__ out,
                                            int64_t total_blocks) {
    const int lane = threadIdx.x & 31;
    const int64_t warps_per_blk = (int64_t) (blockDim.x >> 5);
    const int64_t stride = (int64_t) gridDim.x * warps_per_blk;
    for (int64_t b = (int64_t) blockIdx.x * warps_per_blk + (threadIdx.x >> 5); b < total_blocks; b += stride) {
        const float rv = __half2float(__ushort_as_half(x_f16[b * 32 + lane]));
        const float v = isfinite(rv) ? rv : 0.0f;
        float amax = fabsf(v);
        float sum = v;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
            sum += __shfl_xor_sync(0xffffffffu, sum, o);
        }
        const float d = isfinite(amax) ? (amax / 127.0f) : 0.0f;
        const int q = (d > 0.0f && isfinite(d)) ? __float2int_rn(v / d) : 0;
        const int qc = max(-127, min(127, q));
        out[b].qs[lane] = (int8_t) qc;
        if (lane == 0) out[b].ds = __floats2half2_rn(d, isfinite(sum) ? sum : 0.0f);
    }
}

template <int GTYPE>
__device__ __host__ constexpr int grid_u32_of() {
    if constexpr (GTYPE == kTypeIQ3_XXS) return 256;
    else if constexpr (GTYPE == kTypeIQ3_S) return 512;
    else return 1;
}

template <int GTYPE>
__device__ __forceinline__ void stage_type_grid(uint32_t* s_grid, int tid, int nthreads) {
    if constexpr (GTYPE == kTypeIQ3_XXS) {
        for (int i = tid; i < 256; i += nthreads) s_grid[i] = iq3xxs_grid[i];
    } else if constexpr (GTYPE == kTypeIQ3_S) {
        for (int i = tid; i < 512; i += nthreads) s_grid[i] = iq3s_grid[i];
    }
}

// ---- Core quantized weight-tile x activation-slab INT8 TC evaluator ----
// Evaluates one 16-row weight tile (rows r0 = r_base + g, r1 = r_base + 8 + g) against NTILES*8 activation columns
// stored in shared memory for a K-chunk of 256 elements (8 block_q8_1s; or fewer on Q8_0/IQ4_NL tail).
template <int GTYPE, int NTILES>
__device__ __forceinline__ void eval_kchunk_tc(
    const uint8_t* __restrict__ w0, const uint8_t* __restrict__ w1,
    bool v0, bool v1, int nb_here, int k_blk0,
    const int8_t* __restrict__ s_xq, const float* __restrict__ s_dx, const float* __restrict__ s_xs,
    int g, int tig, float (&acc)[NTILES][4], const uint32_t* __restrict__ s_grid = nullptr) {
#if STRATA_DENSE_I8_SM80
    if constexpr (GTYPE == kTypeQ8_0) {
        for (int b = 0; b < nb_here; ++b) {
            const uint8_t* blk0 = w0 + (size_t) (k_blk0 + b) * 34u;
            const uint8_t* blk1 = w1 + (size_t) (k_blk0 + b) * 34u;
            const float dw0 = v0 ? ld_fp16_b2(blk0) : 0.0f;
            const float dw1 = v1 ? ld_fp16_b2(blk1) : 0.0f;
            const uint32_t a0 = v0 ? ld32_b2(blk0 + 2 + tig * 4) : 0u;
            const uint32_t a2 = v0 ? ld32_b2(blk0 + 2 + 16 + tig * 4) : 0u;
            const uint32_t a1 = v1 ? ld32_b2(blk1 + 2 + tig * 4) : 0u;
            const uint32_t a3 = v1 ? ld32_b2(blk1 + 2 + 16 + tig * 4) : 0u;

#pragma unroll
            for (int nt = 0; nt < NTILES; ++nt) {
                const int tg = nt * 8 + g;
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(s_xq + (tg * 8 + b) * 32 + tig * 4);
                const uint32_t b1 = *reinterpret_cast<const uint32_t*>(s_xq + (tg * 8 + b) * 32 + 16 + tig * 4);
                int32_t d[4] = {0, 0, 0, 0};
                mma_s8_m16n8k32(d, a0, a1, a2, a3, b0, b1);

                const int t0 = nt * 8 + 2 * tig;
                const int t1 = t0 + 1;
                const float dx0 = s_dx[t0 * 8 + b];
                const float dx1 = s_dx[t1 * 8 + b];
                acc[nt][0] = fmaf(dw0 * dx0, (float) d[0], acc[nt][0]);
                acc[nt][1] = fmaf(dw0 * dx1, (float) d[1], acc[nt][1]);
                acc[nt][2] = fmaf(dw1 * dx0, (float) d[2], acc[nt][2]);
                acc[nt][3] = fmaf(dw1 * dx1, (float) d[3], acc[nt][3]);
            }
        }
    } else if constexpr (GTYPE == kTypeQ4_K) {
        const int sb_idx = k_blk0 >> 3;
        const uint8_t* blk0 = w0 + (size_t) sb_idx * 144u;
        const uint8_t* blk1 = w1 + (size_t) sb_idx * 144u;
        const half2 dm0 = v0 ? *reinterpret_cast<const half2*>(blk0) : __floats2half2_rn(0.0f, 0.0f);
        const half2 dm1 = v1 ? *reinterpret_cast<const half2*>(blk1) : __floats2half2_rn(0.0f, 0.0f);
        const float d0_all = __low2float(dm0), m0_all = __high2float(dm0);
        const float d1_all = __low2float(dm1), m1_all = __high2float(dm1);
        const uint8_t* sc0_p = blk0 + 4;
        const uint8_t* sc1_p = blk1 + 4;
        const uint8_t* qs0_p = blk0 + 16;
        const uint8_t* qs1_p = blk1 + 16;

#pragma unroll
        for (int j = 0; j < 4; ++j) {
            // Load 32 bytes for pair of sub-blocks (2*j = low nibbles, 2*j+1 = high nibbles) ONCE!
            const uint32_t raw0_lo = v0 ? __ldg(reinterpret_cast<const uint32_t*>(qs0_p + 32 * j + tig * 4)) : 0u;
            const uint32_t raw0_hi = v0 ? __ldg(reinterpret_cast<const uint32_t*>(qs0_p + 32 * j + 16 + tig * 4)) : 0u;
            const uint32_t raw1_lo = v1 ? __ldg(reinterpret_cast<const uint32_t*>(qs1_p + 32 * j + tig * 4)) : 0u;
            const uint32_t raw1_hi = v1 ? __ldg(reinterpret_cast<const uint32_t*>(qs1_p + 32 * j + 16 + tig * 4)) : 0u;

#pragma unroll
            for (int hi = 0; hi < 2; ++hi) {
                const int b = 2 * j + hi;
                float s0 = 0.0f, mn0 = 0.0f, s1 = 0.0f, mn1 = 0.0f;
                if (v0) decode_k4_scale_min(sc0_p, b, s0, mn0);
                if (v1) decode_k4_scale_min(sc1_p, b, s1, mn1);
                const float ds0 = d0_all * s0, ms0 = m0_all * mn0;
                const float ds1 = d1_all * s1, ms1 = m1_all * mn1;

                const uint32_t a0 = (hi == 0) ? (raw0_lo & 0x0F0F0F0Fu) : ((raw0_lo >> 4) & 0x0F0F0F0Fu);
                const uint32_t a2 = (hi == 0) ? (raw0_hi & 0x0F0F0F0Fu) : ((raw0_hi >> 4) & 0x0F0F0F0Fu);
                const uint32_t a1 = (hi == 0) ? (raw1_lo & 0x0F0F0F0Fu) : ((raw1_lo >> 4) & 0x0F0F0F0Fu);
                const uint32_t a3 = (hi == 0) ? (raw1_hi & 0x0F0F0F0Fu) : ((raw1_hi >> 4) & 0x0F0F0F0Fu);

#pragma unroll
                for (int nt = 0; nt < NTILES; ++nt) {
                    const int tg = nt * 8 + g;
                    const uint32_t b0 = *reinterpret_cast<const uint32_t*>(s_xq + (tg * 8 + b) * 32 + tig * 4);
                    const uint32_t b1 = *reinterpret_cast<const uint32_t*>(s_xq + (tg * 8 + b) * 32 + 16 + tig * 4);
                    int32_t d[4] = {0, 0, 0, 0};
                    mma_s8_m16n8k32(d, a0, a1, a2, a3, b0, b1);

                    const int t0 = nt * 8 + 2 * tig;
                    const int t1 = t0 + 1;
                    acc[nt][0] = fmaf(ds0 * s_dx[t0 * 8 + b], (float) d[0], fmaf(-ms0, s_xs[t0 * 8 + b], acc[nt][0]));
                    acc[nt][1] = fmaf(ds0 * s_dx[t1 * 8 + b], (float) d[1], fmaf(-ms0, s_xs[t1 * 8 + b], acc[nt][1]));
                    acc[nt][2] = fmaf(ds1 * s_dx[t0 * 8 + b], (float) d[2], fmaf(-ms1, s_xs[t0 * 8 + b], acc[nt][2]));
                    acc[nt][3] = fmaf(ds1 * s_dx[t1 * 8 + b], (float) d[3], fmaf(-ms1, s_xs[t1 * 8 + b], acc[nt][3]));
                }
            }
        }
    } else if constexpr (GTYPE == kTypeQ5_K) {
        const int sb_idx = k_blk0 >> 3;
        const uint8_t* blk0 = w0 + (size_t) sb_idx * 176u;
        const uint8_t* blk1 = w1 + (size_t) sb_idx * 176u;
        const half2 dm0 = v0 ? *reinterpret_cast<const half2*>(blk0) : __floats2half2_rn(0.0f, 0.0f);
        const half2 dm1 = v1 ? *reinterpret_cast<const half2*>(blk1) : __floats2half2_rn(0.0f, 0.0f);
        const float d0_all = __low2float(dm0), m0_all = __high2float(dm0);
        const float d1_all = __low2float(dm1), m1_all = __high2float(dm1);
        const uint8_t* sc0_p = blk0 + 4;
        const uint8_t* sc1_p = blk1 + 4;
        const uint32_t qh0_lo = v0 ? __ldg(reinterpret_cast<const uint32_t*>(blk0 + 16 + tig * 4)) : 0u;
        const uint32_t qh0_hi = v0 ? __ldg(reinterpret_cast<const uint32_t*>(blk0 + 16 + 16 + tig * 4)) : 0u;
        const uint32_t qh1_lo = v1 ? __ldg(reinterpret_cast<const uint32_t*>(blk1 + 16 + tig * 4)) : 0u;
        const uint32_t qh1_hi = v1 ? __ldg(reinterpret_cast<const uint32_t*>(blk1 + 16 + 16 + tig * 4)) : 0u;
        const uint8_t* qs0_p = blk0 + 48;
        const uint8_t* qs1_p = blk1 + 48;

#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint32_t raw0_lo = v0 ? __ldg(reinterpret_cast<const uint32_t*>(qs0_p + 32 * j + tig * 4)) : 0u;
            const uint32_t raw0_hi = v0 ? __ldg(reinterpret_cast<const uint32_t*>(qs0_p + 32 * j + 16 + tig * 4)) : 0u;
            const uint32_t raw1_lo = v1 ? __ldg(reinterpret_cast<const uint32_t*>(qs1_p + 32 * j + tig * 4)) : 0u;
            const uint32_t raw1_hi = v1 ? __ldg(reinterpret_cast<const uint32_t*>(qs1_p + 32 * j + 16 + tig * 4)) : 0u;

#pragma unroll
            for (int hi = 0; hi < 2; ++hi) {
                const int b = 2 * j + hi;
                float s0 = 0.0f, mn0 = 0.0f, s1 = 0.0f, mn1 = 0.0f;
                if (v0) decode_k4_scale_min(sc0_p, b, s0, mn0);
                if (v1) decode_k4_scale_min(sc1_p, b, s1, mn1);
                const float ds0 = d0_all * s0, ms0 = m0_all * mn0;
                const float ds1 = d1_all * s1, ms1 = m1_all * mn1;

                const uint32_t q4_0l = (hi == 0) ? (raw0_lo & 0x0F0F0F0Fu) : ((raw0_lo >> 4) & 0x0F0F0F0Fu);
                const uint32_t q4_0h = (hi == 0) ? (raw0_hi & 0x0F0F0F0Fu) : ((raw0_hi >> 4) & 0x0F0F0F0Fu);
                const uint32_t q4_1l = (hi == 0) ? (raw1_lo & 0x0F0F0F0Fu) : ((raw1_lo >> 4) & 0x0F0F0F0Fu);
                const uint32_t q4_1h = (hi == 0) ? (raw1_hi & 0x0F0F0F0Fu) : ((raw1_hi >> 4) & 0x0F0F0F0Fu);

                const uint32_t a0 = q4_0l | (((qh0_lo >> b) & 0x01010101u) << 4);
                const uint32_t a2 = q4_0h | (((qh0_hi >> b) & 0x01010101u) << 4);
                const uint32_t a1 = q4_1l | (((qh1_lo >> b) & 0x01010101u) << 4);
                const uint32_t a3 = q4_1h | (((qh1_hi >> b) & 0x01010101u) << 4);

#pragma unroll
                for (int nt = 0; nt < NTILES; ++nt) {
                    const int tg = nt * 8 + g;
                    const uint32_t b0 = *reinterpret_cast<const uint32_t*>(s_xq + (tg * 8 + b) * 32 + tig * 4);
                    const uint32_t b1 = *reinterpret_cast<const uint32_t*>(s_xq + (tg * 8 + b) * 32 + 16 + tig * 4);
                    int32_t d[4] = {0, 0, 0, 0};
                    mma_s8_m16n8k32(d, a0, a1, a2, a3, b0, b1);

                    const int t0 = nt * 8 + 2 * tig;
                    const int t1 = t0 + 1;
                    acc[nt][0] = fmaf(ds0 * s_dx[t0 * 8 + b], (float) d[0], fmaf(-ms0, s_xs[t0 * 8 + b], acc[nt][0]));
                    acc[nt][1] = fmaf(ds0 * s_dx[t1 * 8 + b], (float) d[1], fmaf(-ms0, s_xs[t1 * 8 + b], acc[nt][1]));
                    acc[nt][2] = fmaf(ds1 * s_dx[t0 * 8 + b], (float) d[2], fmaf(-ms1, s_xs[t0 * 8 + b], acc[nt][2]));
                    acc[nt][3] = fmaf(ds1 * s_dx[t1 * 8 + b], (float) d[3], fmaf(-ms1, s_xs[t1 * 8 + b], acc[nt][3]));
                }
            }
        }
    } else if constexpr (GTYPE == kTypeQ6_K) {
        const int sb_idx = k_blk0 >> 3;
        const uint8_t* blk0 = w0 + (size_t) sb_idx * 210u;
        const uint8_t* blk1 = w1 + (size_t) sb_idx * 210u;
        const float d0_all = v0 ? ld_fp16_b2(blk0 + 208) : 0.0f;
        const float d1_all = v1 ? ld_fp16_b2(blk1 + 208) : 0.0f;
        const int8_t* sc0_p = reinterpret_cast<const int8_t*>(blk0 + 192);
        const int8_t* sc1_p = reinterpret_cast<const int8_t*>(blk1 + 192);

#pragma unroll
        for (int n = 0; n < 2; ++n) {
#pragma unroll
            for (int half16 = 0; half16 < 2; ++half16) {
                const int l0 = half16 * 16;
                const uint32_t qh0 = v0 ? ld32_b2(blk0 + 128 + 32 * n + l0 + tig * 4) : 0u;
                const uint32_t qh1 = v1 ? ld32_b2(blk1 + 128 + 32 * n + l0 + tig * 4) : 0u;
                const uint32_t ql0_a = v0 ? ld32_b2(blk0 + 64 * n + l0 + tig * 4) : 0u;
                const uint32_t ql0_b = v0 ? ld32_b2(blk0 + 64 * n + 32 + l0 + tig * 4) : 0u;
                const uint32_t ql1_a = v1 ? ld32_b2(blk1 + 64 * n + l0 + tig * 4) : 0u;
                const uint32_t ql1_b = v1 ? ld32_b2(blk1 + 64 * n + 32 + l0 + tig * 4) : 0u;

#pragma unroll
                for (int qid = 0; qid < 4; ++qid) {
                    const int sub = 8 * n + 2 * qid + half16;
                    const int b32 = sub >> 1;
                    const float dw0 = v0 ? (d0_all * (float) __ldg(sc0_p + sub)) : 0.0f;
                    const float dw1 = v1 ? (d1_all * (float) __ldg(sc1_p + sub)) : 0.0f;

                    const uint32_t src0 = (qid & 1) ? ql0_b : ql0_a;
                    const uint32_t src1 = (qid & 1) ? ql1_b : ql1_a;
                    const uint32_t lo0 = (qid < 2) ? (src0 & 0x0F0F0F0Fu) : ((src0 >> 4) & 0x0F0F0F0Fu);
                    const uint32_t lo1 = (qid < 2) ? (src1 & 0x0F0F0F0Fu) : ((src1 >> 4) & 0x0F0F0F0Fu);
                    const uint32_t a0 = __vsub4(lo0 | (((qh0 >> (2 * qid)) & 0x03030303u) << 4), 0x20202020u);
                    const uint32_t a1 = __vsub4(lo1 | (((qh1 >> (2 * qid)) & 0x03030303u) << 4), 0x20202020u);

#pragma unroll
                    for (int nt = 0; nt < NTILES; ++nt) {
                        const int tg = nt * 8 + g;
                        const uint32_t b0 = *reinterpret_cast<const uint32_t*>(
                            s_xq + (tg * 8 + b32) * 32 + half16 * 16 + tig * 4);
                        int32_t d[4] = {0, 0, 0, 0};
                        mma_s8_m16n8k16(d, a0, a1, b0);

                        const int t0 = nt * 8 + 2 * tig;
                        const int t1 = t0 + 1;
                        acc[nt][0] = fmaf(dw0 * s_dx[t0 * 8 + b32], (float) d[0], acc[nt][0]);
                        acc[nt][1] = fmaf(dw0 * s_dx[t1 * 8 + b32], (float) d[1], acc[nt][1]);
                        acc[nt][2] = fmaf(dw1 * s_dx[t0 * 8 + b32], (float) d[2], acc[nt][2]);
                        acc[nt][3] = fmaf(dw1 * s_dx[t1 * 8 + b32], (float) d[3], acc[nt][3]);
                    }
                }
            }
        }
    } else if constexpr (GTYPE == kTypeIQ4_XS) {
        const int sb_idx = k_blk0 >> 3;
        const uint8_t* blk0 = w0 + (size_t) sb_idx * 136u;
        const uint8_t* blk1 = w1 + (size_t) sb_idx * 136u;
        const float d0_all = v0 ? ld_fp16_b2(blk0) : 0.0f;
        const float d1_all = v1 ? ld_fp16_b2(blk1) : 0.0f;
        const uint16_t sh0 = v0 ? __ldg(reinterpret_cast<const uint16_t*>(blk0 + 2)) : 0u;
        const uint16_t sh1 = v1 ? __ldg(reinterpret_cast<const uint16_t*>(blk1 + 2)) : 0u;
        const uint32_t sl0 = v0 ? ld32_b2(blk0 + 4) : 0u;
        const uint32_t sl1 = v1 ? ld32_b2(blk1 + 4) : 0u;

#pragma unroll
        for (int b = 0; b < 8; ++b) {
            const int ls0 = (int) (((sl0 >> (4 * b)) & 0x0Fu) | (((sh0 >> (2 * b)) & 3u) << 4)) - 32;
            const int ls1 = (int) (((sl1 >> (4 * b)) & 0x0Fu) | (((sh1 >> (2 * b)) & 3u) << 4)) - 32;
            const float dw0 = v0 ? (d0_all * (float) ls0) : 0.0f;
            const float dw1 = v1 ? (d1_all * (float) ls1) : 0.0f;

            const uint32_t raw0 = v0 ? ld32_b2(blk0 + 8 + b * 16 + tig * 4) : 0u;
            const uint32_t raw1 = v1 ? ld32_b2(blk1 + 8 + b * 16 + tig * 4) : 0u;
            const uint2 w0_lh = iq4nl_lut8(raw0);
            const uint2 w1_lh = iq4nl_lut8(raw1);

#pragma unroll
            for (int nt = 0; nt < NTILES; ++nt) {
                const int tg = nt * 8 + g;
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(s_xq + (tg * 8 + b) * 32 + tig * 4);
                const uint32_t b1 = *reinterpret_cast<const uint32_t*>(s_xq + (tg * 8 + b) * 32 + 16 + tig * 4);
                int32_t d[4] = {0, 0, 0, 0};
                mma_s8_m16n8k32(d, w0_lh.x, w1_lh.x, w0_lh.y, w1_lh.y, b0, b1);

                const int t0 = nt * 8 + 2 * tig;
                const int t1 = t0 + 1;
                acc[nt][0] = fmaf(dw0 * s_dx[t0 * 8 + b], (float) d[0], acc[nt][0]);
                acc[nt][1] = fmaf(dw0 * s_dx[t1 * 8 + b], (float) d[1], acc[nt][1]);
                acc[nt][2] = fmaf(dw1 * s_dx[t0 * 8 + b], (float) d[2], acc[nt][2]);
                acc[nt][3] = fmaf(dw1 * s_dx[t1 * 8 + b], (float) d[3], acc[nt][3]);
            }
        }
    } else if constexpr (GTYPE == kTypeIQ4_NL) {
        for (int b = 0; b < nb_here; ++b) {
            const uint8_t* blk0 = w0 + (size_t) (k_blk0 + b) * 18u;
            const uint8_t* blk1 = w1 + (size_t) (k_blk0 + b) * 18u;
            const float dw0 = v0 ? ld_fp16_b2(blk0) : 0.0f;
            const float dw1 = v1 ? ld_fp16_b2(blk1) : 0.0f;
            const uint32_t raw0 = v0 ? ld32_b2(blk0 + 2 + tig * 4) : 0u;
            const uint32_t raw1 = v1 ? ld32_b2(blk1 + 2 + tig * 4) : 0u;
            const uint2 w0_lh = iq4nl_lut8(raw0);
            const uint2 w1_lh = iq4nl_lut8(raw1);
#pragma unroll
            for (int nt = 0; nt < NTILES; ++nt) {
                const int tg = nt * 8 + g;
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(s_xq + (tg * 8 + b) * 32 + tig * 4);
                const uint32_t b1 = *reinterpret_cast<const uint32_t*>(s_xq + (tg * 8 + b) * 32 + 16 + tig * 4);
                int32_t d[4] = {0, 0, 0, 0};
                mma_s8_m16n8k32(d, w0_lh.x, w1_lh.x, w0_lh.y, w1_lh.y, b0, b1);
                const int t0 = nt * 8 + 2 * tig;
                const int t1 = t0 + 1;
                acc[nt][0] = fmaf(dw0 * s_dx[t0 * 8 + b], (float) d[0], acc[nt][0]);
                acc[nt][1] = fmaf(dw0 * s_dx[t1 * 8 + b], (float) d[1], acc[nt][1]);
                acc[nt][2] = fmaf(dw1 * s_dx[t0 * 8 + b], (float) d[2], acc[nt][2]);
                acc[nt][3] = fmaf(dw1 * s_dx[t1 * 8 + b], (float) d[3], acc[nt][3]);
            }
        }
    } else if constexpr (GTYPE == kTypeQ2_K) {
        const int sb_idx = k_blk0 >> 3;
        const uint8_t* blk0 = w0 + (size_t) sb_idx * 84u;
        const uint8_t* blk1 = w1 + (size_t) sb_idx * 84u;
        const half2 dm0 = v0 ? *reinterpret_cast<const half2*>(blk0 + 80) : __floats2half2_rn(0.0f, 0.0f);
        const half2 dm1 = v1 ? *reinterpret_cast<const half2*>(blk1 + 80) : __floats2half2_rn(0.0f, 0.0f);
        const float d0_all = __low2float(dm0), m0_all = __high2float(dm0);
        const float d1_all = __low2float(dm1), m1_all = __high2float(dm1);
#pragma unroll
        for (int n = 0; n < 2; ++n) {
            const uint32_t q0_lo = v0 ? __ldg(reinterpret_cast<const uint32_t*>(blk0 + 16 + 32 * n + tig * 4)) : 0u;
            const uint32_t q0_hi = v0 ? __ldg(reinterpret_cast<const uint32_t*>(blk0 + 16 + 32 * n + 16 + tig * 4)) : 0u;
            const uint32_t q1_lo = v1 ? __ldg(reinterpret_cast<const uint32_t*>(blk1 + 16 + 32 * n + tig * 4)) : 0u;
            const uint32_t q1_hi = v1 ? __ldg(reinterpret_cast<const uint32_t*>(blk1 + 16 + 32 * n + 16 + tig * 4)) : 0u;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int b = 4 * n + j;
                const int shift = 2 * j;
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const uint8_t sc0 = v0 ? __ldg(blk0 + 2 * b + h) : 0u;
                    const uint8_t sc1 = v1 ? __ldg(blk1 + 2 * b + h) : 0u;
                    const float ds0 = d0_all * (float) (sc0 & 0x0Fu), ms0 = m0_all * (float) (sc0 >> 4);
                    const float ds1 = d1_all * (float) (sc1 & 0x0Fu), ms1 = m1_all * (float) (sc1 >> 4);
                    const uint32_t a0 = ((h == 0 ? q0_lo : q0_hi) >> shift) & 0x03030303u;
                    const uint32_t a1 = ((h == 0 ? q1_lo : q1_hi) >> shift) & 0x03030303u;
#pragma unroll
                    for (int nt = 0; nt < NTILES; ++nt) {
                        const int tg = nt * 8 + g;
                        const uint32_t b0 = *reinterpret_cast<const uint32_t*>(
                            s_xq + (tg * 8 + b) * 32 + h * 16 + tig * 4);
                        int32_t d[4] = {0, 0, 0, 0};
                        mma_s8_m16n8k16(d, a0, a1, b0);
                        const int t0 = nt * 8 + 2 * tig;
                        const int t1 = t0 + 1;
                        acc[nt][0] = fmaf(ds0 * s_dx[t0 * 8 + b], (float) d[0], fmaf(-ms0, s_xs[(t0 * 8 + b) * 2 + h], acc[nt][0]));
                        acc[nt][1] = fmaf(ds0 * s_dx[t1 * 8 + b], (float) d[1], fmaf(-ms0, s_xs[(t1 * 8 + b) * 2 + h], acc[nt][1]));
                        acc[nt][2] = fmaf(ds1 * s_dx[t0 * 8 + b], (float) d[2], fmaf(-ms1, s_xs[(t0 * 8 + b) * 2 + h], acc[nt][2]));
                        acc[nt][3] = fmaf(ds1 * s_dx[t1 * 8 + b], (float) d[3], fmaf(-ms1, s_xs[(t1 * 8 + b) * 2 + h], acc[nt][3]));
                    }
                }
            }
        }
    } else if constexpr (GTYPE == kTypeQ3_K) {
        const int sb_idx = k_blk0 >> 3;
        const uint8_t* blk0 = w0 + (size_t) sb_idx * 110u;
        const uint8_t* blk1 = w1 + (size_t) sb_idx * 110u;
        const float d0_all = v0 ? ld_fp16_b2(blk0 + 108) : 0.0f;
        const float d1_all = v1 ? ld_fp16_b2(blk1 + 108) : 0.0f;
        const uint32_t hm0_lo = v0 ? ld32_b2(blk0 + tig * 4) : 0u;
        const uint32_t hm0_hi = v0 ? ld32_b2(blk0 + 16 + tig * 4) : 0u;
        const uint32_t hm1_lo = v1 ? ld32_b2(blk1 + tig * 4) : 0u;
        const uint32_t hm1_hi = v1 ? ld32_b2(blk1 + 16 + tig * 4) : 0u;
        uint8_t sc0[12], sc1[12];
#pragma unroll
        for (int i = 0; i < 12; ++i) {
            sc0[i] = v0 ? __ldg(blk0 + 96 + i) : 0u;
            sc1[i] = v1 ? __ldg(blk1 + 96 + i) : 0u;
        }
#pragma unroll
        for (int n = 0; n < 2; ++n) {
            const uint32_t q0_lo = v0 ? ld32_b2(blk0 + 32 + 32 * n + tig * 4) : 0u;
            const uint32_t q0_hi = v0 ? ld32_b2(blk0 + 32 + 32 * n + 16 + tig * 4) : 0u;
            const uint32_t q1_lo = v1 ? ld32_b2(blk1 + 32 + 32 * n + tig * 4) : 0u;
            const uint32_t q1_hi = v1 ? ld32_b2(blk1 + 32 + 32 * n + 16 + tig * 4) : 0u;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int b = 4 * n + j;
                const int shift = 2 * j;
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const float dw0 = v0 ? (d0_all * (float) decode_q3k_scale(sc0, 2 * b + h)) : 0.0f;
                    const float dw1 = v1 ? (d1_all * (float) decode_q3k_scale(sc1, 2 * b + h)) : 0.0f;
                    const uint32_t ql0 = ((h == 0 ? q0_lo : q0_hi) >> shift) & 0x03030303u;
                    const uint32_t ql1 = ((h == 0 ? q1_lo : q1_hi) >> shift) & 0x03030303u;
                    const uint32_t mh0 = (((h == 0 ? hm0_lo : hm0_hi) >> b) & 0x01010101u) << 2;
                    const uint32_t mh1 = (((h == 0 ? hm1_lo : hm1_hi) >> b) & 0x01010101u) << 2;
                    const uint32_t a0 = (uint32_t) __vsub4((int) (ql0 | mh0), 0x04040404);
                    const uint32_t a1 = (uint32_t) __vsub4((int) (ql1 | mh1), 0x04040404);
#pragma unroll
                    for (int nt = 0; nt < NTILES; ++nt) {
                        const int tg = nt * 8 + g;
                        const uint32_t b0 = *reinterpret_cast<const uint32_t*>(
                            s_xq + (tg * 8 + b) * 32 + h * 16 + tig * 4);
                        int32_t d[4] = {0, 0, 0, 0};
                        mma_s8_m16n8k16(d, a0, a1, b0);
                        const int t0 = nt * 8 + 2 * tig;
                        const int t1 = t0 + 1;
                        acc[nt][0] = fmaf(dw0 * s_dx[t0 * 8 + b], (float) d[0], acc[nt][0]);
                        acc[nt][1] = fmaf(dw0 * s_dx[t1 * 8 + b], (float) d[1], acc[nt][1]);
                        acc[nt][2] = fmaf(dw1 * s_dx[t0 * 8 + b], (float) d[2], acc[nt][2]);
                        acc[nt][3] = fmaf(dw1 * s_dx[t1 * 8 + b], (float) d[3], acc[nt][3]);
                    }
                }
            }
        }
    } else if constexpr (GTYPE == kTypeIQ3_XXS) {
        const int sb_idx = k_blk0 >> 3;
        const uint8_t* blk0 = w0 + (size_t) sb_idx * 98u;
        const uint8_t* blk1 = w1 + (size_t) sb_idx * 98u;
        const float d0_all = v0 ? (ld_fp16_b2(blk0) * 0.25f) : 0.0f;
        const float d1_all = v1 ? (ld_fp16_b2(blk1) * 0.25f) : 0.0f;
        const uint32_t* grid = s_grid ? s_grid : iq3xxs_grid;
        const int p_lo = tig >> 1;
        const int s_sh = 4 * (tig & 1);
#pragma unroll
        for (int b = 0; b < 8; ++b) {
            const uint32_t aux0 = v0 ? ld32_b2(blk0 + 66 + 4 * b) : 0u;
            const uint32_t aux1 = v1 ? ld32_b2(blk1 + 66 + 4 * b) : 0u;
            const float dw0 = v0 ? (d0_all * (float) (2u * (aux0 >> 28) + 1u)) : 0.0f;
            const float dw1 = v1 ? (d1_all * (float) (2u * (aux1 >> 28) + 1u)) : 0.0f;
            const uint32_t a0 = v0 ? apply_sign_nib4(grid[__ldg(blk0 + 2 + 8 * b + tig)],
                                                     ksigns_iq2xs[(aux0 >> (7 * p_lo)) & 127u] >> s_sh) : 0u;
            const uint32_t a2 = v0 ? apply_sign_nib4(grid[__ldg(blk0 + 2 + 8 * b + 4 + tig)],
                                                     ksigns_iq2xs[(aux0 >> (7 * (2 + p_lo))) & 127u] >> s_sh) : 0u;
            const uint32_t a1 = v1 ? apply_sign_nib4(grid[__ldg(blk1 + 2 + 8 * b + tig)],
                                                     ksigns_iq2xs[(aux1 >> (7 * p_lo)) & 127u] >> s_sh) : 0u;
            const uint32_t a3 = v1 ? apply_sign_nib4(grid[__ldg(blk1 + 2 + 8 * b + 4 + tig)],
                                                     ksigns_iq2xs[(aux1 >> (7 * (2 + p_lo))) & 127u] >> s_sh) : 0u;
#pragma unroll
            for (int nt = 0; nt < NTILES; ++nt) {
                const int tg = nt * 8 + g;
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(s_xq + (tg * 8 + b) * 32 + tig * 4);
                const uint32_t b1 = *reinterpret_cast<const uint32_t*>(s_xq + (tg * 8 + b) * 32 + 16 + tig * 4);
                int32_t d[4] = {0, 0, 0, 0};
                mma_s8_m16n8k32(d, a0, a1, a2, a3, b0, b1);
                const int t0 = nt * 8 + 2 * tig;
                const int t1 = t0 + 1;
                acc[nt][0] = fmaf(dw0 * s_dx[t0 * 8 + b], (float) d[0], acc[nt][0]);
                acc[nt][1] = fmaf(dw0 * s_dx[t1 * 8 + b], (float) d[1], acc[nt][1]);
                acc[nt][2] = fmaf(dw1 * s_dx[t0 * 8 + b], (float) d[2], acc[nt][2]);
                acc[nt][3] = fmaf(dw1 * s_dx[t1 * 8 + b], (float) d[3], acc[nt][3]);
            }
        }
    } else if constexpr (GTYPE == kTypeIQ3_S) {
        const int sb_idx = k_blk0 >> 3;
        const uint8_t* blk0 = w0 + (size_t) sb_idx * 110u;
        const uint8_t* blk1 = w1 + (size_t) sb_idx * 110u;
        const float d0_all = v0 ? ld_fp16_b2(blk0) : 0.0f;
        const float d1_all = v1 ? ld_fp16_b2(blk1) : 0.0f;
        const uint32_t* grid = s_grid ? s_grid : iq3s_grid;
        const int p_lo = tig >> 1;
        const int s_sh = 4 * (tig & 1);
#pragma unroll
        for (int b = 0; b < 8; ++b) {
            const uint32_t ls0 = v0 ? (1u + 2u * ((__ldg(blk0 + 106 + (b >> 1)) >> (4 * (b & 1))) & 0x0Fu)) : 0u;
            const uint32_t ls1 = v1 ? (1u + 2u * ((__ldg(blk1 + 106 + (b >> 1)) >> (4 * (b & 1))) & 0x0Fu)) : 0u;
            const float dw0 = d0_all * (float) ls0;
            const float dw1 = d1_all * (float) ls1;
            const uint32_t qh0 = v0 ? (uint32_t) __ldg(blk0 + 66 + b) : 0u;
            const uint32_t qh1 = v1 ? (uint32_t) __ldg(blk1 + 66 + b) : 0u;
            const uint32_t a0 = v0 ? apply_sign_nib4(grid[__ldg(blk0 + 2 + 8 * b + tig) | (((qh0 >> tig) & 1u) << 8)],
                                                     __ldg(blk0 + 74 + 4 * b + p_lo) >> s_sh) : 0u;
            const uint32_t a2 = v0 ? apply_sign_nib4(grid[__ldg(blk0 + 2 + 8 * b + 4 + tig) | (((qh0 >> (4 + tig)) & 1u) << 8)],
                                                     __ldg(blk0 + 74 + 4 * b + 2 + p_lo) >> s_sh) : 0u;
            const uint32_t a1 = v1 ? apply_sign_nib4(grid[__ldg(blk1 + 2 + 8 * b + tig) | (((qh1 >> tig) & 1u) << 8)],
                                                     __ldg(blk1 + 74 + 4 * b + p_lo) >> s_sh) : 0u;
            const uint32_t a3 = v1 ? apply_sign_nib4(grid[__ldg(blk1 + 2 + 8 * b + 4 + tig) | (((qh1 >> (4 + tig)) & 1u) << 8)],
                                                     __ldg(blk1 + 74 + 4 * b + 2 + p_lo) >> s_sh) : 0u;
#pragma unroll
            for (int nt = 0; nt < NTILES; ++nt) {
                const int tg = nt * 8 + g;
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(s_xq + (tg * 8 + b) * 32 + tig * 4);
                const uint32_t b1 = *reinterpret_cast<const uint32_t*>(s_xq + (tg * 8 + b) * 32 + 16 + tig * 4);
                int32_t d[4] = {0, 0, 0, 0};
                mma_s8_m16n8k32(d, a0, a1, a2, a3, b0, b1);
                const int t0 = nt * 8 + 2 * tig;
                const int t1 = t0 + 1;
                acc[nt][0] = fmaf(dw0 * s_dx[t0 * 8 + b], (float) d[0], acc[nt][0]);
                acc[nt][1] = fmaf(dw0 * s_dx[t1 * 8 + b], (float) d[1], acc[nt][1]);
                acc[nt][2] = fmaf(dw1 * s_dx[t0 * 8 + b], (float) d[2], acc[nt][2]);
                acc[nt][3] = fmaf(dw1 * s_dx[t1 * 8 + b], (float) d[3], acc[nt][3]);
            }
        }
    }
#else
    (void) w0; (void) w1; (void) v0; (void) v1; (void) nb_here; (void) k_blk0;
    (void) s_xq; (void) s_dx; (void) s_xs; (void) g; (void) tig; (void) acc; (void) s_grid;
#endif
}

__device__ __forceinline__ size_t row_bytes_of(int ggml_type, int n_in) {
    switch (ggml_type) {
        case kTypeQ8_0: return (size_t) (n_in / 32) * 34u;
        case kTypeQ2_K: return (size_t) (n_in / 256) * 84u;
        case kTypeQ3_K: return (size_t) (n_in / 256) * 110u;
        case kTypeQ4_K: return (size_t) (n_in / 256) * 144u;
        case kTypeQ5_K: return (size_t) (n_in / 256) * 176u;
        case kTypeQ6_K: return (size_t) (n_in / 256) * 210u;
        case kTypeIQ3_XXS: return (size_t) (n_in / 256) * 98u;
        case kTypeIQ4_NL: return (size_t) (n_in / 32) * 18u;
        case kTypeIQ3_S: return (size_t) (n_in / 256) * 110u;
        case kTypeIQ4_XS: return (size_t) (n_in / 256) * 136u;
        default: return 0;
    }
}

// Byte count of one K<=256 chunk for a single weight row, padded up to a multiple of 4 bytes.
template <int GTYPE>
__device__ __host__ constexpr int chunk_u32_of() {
    if constexpr (GTYPE == kTypeQ8_0) return 68;         // 8 * 34 = 272 B
    else if constexpr (GTYPE == kTypeQ2_K) return 21;    // 84 B
    else if constexpr (GTYPE == kTypeQ3_K) return 28;    // 110 B -> 112 B
    else if constexpr (GTYPE == kTypeQ4_K) return 36;    // 144 B
    else if constexpr (GTYPE == kTypeQ5_K) return 44;    // 176 B
    else if constexpr (GTYPE == kTypeQ6_K) return 53;    // 210 B -> 212 B
    else if constexpr (GTYPE == kTypeIQ3_XXS) return 25; // 98 B -> 100 B
    else if constexpr (GTYPE == kTypeIQ4_NL) return 36;  // 8 * 18 = 144 B
    else if constexpr (GTYPE == kTypeIQ3_S) return 28;   // 110 B -> 112 B
    else return 34;                                      // IQ4_XS: 136 B
}

template <int GTYPE>
__device__ __host__ constexpr size_t chunk_bytes_of() {
    if constexpr (GTYPE == kTypeQ8_0) return 272u;
    else if constexpr (GTYPE == kTypeQ2_K) return 84u;
    else if constexpr (GTYPE == kTypeQ3_K) return 110u;
    else if constexpr (GTYPE == kTypeQ4_K) return 144u;
    else if constexpr (GTYPE == kTypeQ5_K) return 176u;
    else if constexpr (GTYPE == kTypeQ6_K) return 210u;
    else if constexpr (GTYPE == kTypeIQ3_XXS) return 98u;
    else if constexpr (GTYPE == kTypeIQ4_NL) return 144u;
    else if constexpr (GTYPE == kTypeIQ3_S) return 110u;
    else return 136u;
}

// 100%-coalesced warp-wide weight stager: all 32 lanes read contiguous words along each of 16 rows in turn.
template <int GTYPE>
__device__ __forceinline__ void stage_dense_rows16(
    const uint8_t* __restrict__ weights, int r_base, int n_out, size_t rbytes,
    int k_blk0, int nb_here, int lane, uint32_t (&s_w)[16][chunk_u32_of<GTYPE>()]) {
    constexpr int MAX_U32 = chunk_u32_of<GTYPE>();
    const size_t blk_off = (GTYPE == kTypeQ8_0)
                               ? (size_t) k_blk0 * 34u
                               : (size_t) (k_blk0 >> 3) * (GTYPE == kTypeQ4_K ? 144u :
                                                           GTYPE == kTypeQ5_K ? 176u :
                                                           GTYPE == kTypeQ6_K ? 210u : 136u);
    const int n_bytes = (GTYPE == kTypeQ8_0)
                            ? nb_here * 34
                            : (GTYPE == kTypeQ4_K ? 144 :
                               GTYPE == kTypeQ5_K ? 176 :
                               GTYPE == kTypeQ6_K ? 210 : 136);
    const int full_u32 = n_bytes >> 2;
    const bool has_tail2 = (n_bytes & 2) != 0;

#pragma unroll
    for (int rr = 0; rr < 16; ++rr) {
        if (r_base + rr < n_out) {
            const uint8_t* p = weights + (size_t) (r_base + rr) * rbytes + blk_off;
            if constexpr (GTYPE == kTypeQ4_K || GTYPE == kTypeQ5_K) {
                const uint32_t* p32 = reinterpret_cast<const uint32_t*>(p);
                for (int u = lane; u < full_u32; u += 32) s_w[rr][u] = __ldg(p32 + u);
            } else {
                for (int u = lane; u < full_u32; u += 32) {
                    const uint16_t* p16 = reinterpret_cast<const uint16_t*>(p + u * 4);
                    s_w[rr][u] = (uint32_t) __ldg(p16) | ((uint32_t) __ldg(p16 + 1) << 16);
                }
                if (has_tail2 && lane == 0) {
                    s_w[rr][full_u32] = (uint32_t) __ldg(reinterpret_cast<const uint16_t*>(p + full_u32 * 4));
                }
            }
        } else {
            for (int u = lane; u < MAX_U32; u += 32) s_w[rr][u] = 0u;
        }
    }
    __syncwarp();
}

// Fast shared-memory byte/half/u32 readers for staged rows in s_w (already 4-byte aligned at row start!).
__device__ __forceinline__ uint32_t smem_ld32_b2(const uint8_t* p) {
    const uint16_t* p16 = reinterpret_cast<const uint16_t*>(p);
    return (uint32_t) p16[0] | ((uint32_t) p16[1] << 16);
}

__device__ __forceinline__ float smem_ld_fp16_b2(const uint8_t* p) {
    return __half2float(__ushort_as_half(*reinterpret_cast<const uint16_t*>(p)));
}

template <int GTYPE, int NTILES>
__device__ __forceinline__ void eval_kchunk_tc_smem(
    const uint32_t (&s_w)[16][chunk_u32_of<GTYPE>()],
    bool v0, bool v1, int nb_here,
    const int8_t* __restrict__ s_xq, const float* __restrict__ s_dx, const float* __restrict__ s_xs,
    int g, int tig, float (&acc)[NTILES][4]) {
#if STRATA_DENSE_I8_SM80
    const uint8_t* blk0 = reinterpret_cast<const uint8_t*>(s_w[g]);
    const uint8_t* blk1 = reinterpret_cast<const uint8_t*>(s_w[8 + g]);

    if constexpr (GTYPE == kTypeQ8_0) {
        for (int b = 0; b < nb_here; ++b) {
            const uint8_t* p0 = blk0 + b * 34;
            const uint8_t* p1 = blk1 + b * 34;
            const float dw0 = v0 ? smem_ld_fp16_b2(p0) : 0.0f;
            const float dw1 = v1 ? smem_ld_fp16_b2(p1) : 0.0f;
            const uint32_t a0 = v0 ? smem_ld32_b2(p0 + 2 + tig * 4) : 0u;
            const uint32_t a2 = v0 ? smem_ld32_b2(p0 + 18 + tig * 4) : 0u;
            const uint32_t a1 = v1 ? smem_ld32_b2(p1 + 2 + tig * 4) : 0u;
            const uint32_t a3 = v1 ? smem_ld32_b2(p1 + 18 + tig * 4) : 0u;

#pragma unroll
            for (int nt = 0; nt < NTILES; ++nt) {
                const int tg = nt * 8 + g;
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(s_xq + (tg * 8 + b) * 32 + tig * 4);
                const uint32_t b1 = *reinterpret_cast<const uint32_t*>(s_xq + (tg * 8 + b) * 32 + 16 + tig * 4);
                int32_t d[4] = {0, 0, 0, 0};
                mma_s8_m16n8k32(d, a0, a1, a2, a3, b0, b1);

                const int t0 = nt * 8 + 2 * tig;
                const int t1 = t0 + 1;
                const float dx0 = s_dx[t0 * 8 + b];
                const float dx1 = s_dx[t1 * 8 + b];
                acc[nt][0] = fmaf(dw0 * dx0, (float) d[0], acc[nt][0]);
                acc[nt][1] = fmaf(dw0 * dx1, (float) d[1], acc[nt][1]);
                acc[nt][2] = fmaf(dw1 * dx0, (float) d[2], acc[nt][2]);
                acc[nt][3] = fmaf(dw1 * dx1, (float) d[3], acc[nt][3]);
            }
        }
    } else if constexpr (GTYPE == kTypeQ4_K) {
        const half2 dm0 = v0 ? *reinterpret_cast<const half2*>(blk0) : __floats2half2_rn(0.0f, 0.0f);
        const half2 dm1 = v1 ? *reinterpret_cast<const half2*>(blk1) : __floats2half2_rn(0.0f, 0.0f);
        const float d0_all = __low2float(dm0), m0_all = __high2float(dm0);
        const float d1_all = __low2float(dm1), m1_all = __high2float(dm1);
        const uint8_t* sc0_p = blk0 + 4;
        const uint8_t* sc1_p = blk1 + 4;
        const uint8_t* qs0_p = blk0 + 16;
        const uint8_t* qs1_p = blk1 + 16;

#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint32_t raw0_lo = v0 ? *reinterpret_cast<const uint32_t*>(qs0_p + 32 * j + tig * 4) : 0u;
            const uint32_t raw0_hi = v0 ? *reinterpret_cast<const uint32_t*>(qs0_p + 32 * j + 16 + tig * 4) : 0u;
            const uint32_t raw1_lo = v1 ? *reinterpret_cast<const uint32_t*>(qs1_p + 32 * j + tig * 4) : 0u;
            const uint32_t raw1_hi = v1 ? *reinterpret_cast<const uint32_t*>(qs1_p + 32 * j + 16 + tig * 4) : 0u;

#pragma unroll
            for (int hi = 0; hi < 2; ++hi) {
                const int b = 2 * j + hi;
                float s0 = 0.0f, mn0 = 0.0f, s1 = 0.0f, mn1 = 0.0f;
                if (v0) decode_k4_scale_min(sc0_p, b, s0, mn0);
                if (v1) decode_k4_scale_min(sc1_p, b, s1, mn1);
                const float ds0 = d0_all * s0, ms0 = m0_all * mn0;
                const float ds1 = d1_all * s1, ms1 = m1_all * mn1;

                const uint32_t a0 = (hi == 0) ? (raw0_lo & 0x0F0F0F0Fu) : ((raw0_lo >> 4) & 0x0F0F0F0Fu);
                const uint32_t a2 = (hi == 0) ? (raw0_hi & 0x0F0F0F0Fu) : ((raw0_hi >> 4) & 0x0F0F0F0Fu);
                const uint32_t a1 = (hi == 0) ? (raw1_lo & 0x0F0F0F0Fu) : ((raw1_lo >> 4) & 0x0F0F0F0Fu);
                const uint32_t a3 = (hi == 0) ? (raw1_hi & 0x0F0F0F0Fu) : ((raw1_hi >> 4) & 0x0F0F0F0Fu);

#pragma unroll
                for (int nt = 0; nt < NTILES; ++nt) {
                    const int tg = nt * 8 + g;
                    const uint32_t b0 = *reinterpret_cast<const uint32_t*>(s_xq + (tg * 8 + b) * 32 + tig * 4);
                    const uint32_t b1 = *reinterpret_cast<const uint32_t*>(s_xq + (tg * 8 + b) * 32 + 16 + tig * 4);
                    int32_t d[4] = {0, 0, 0, 0};
                    mma_s8_m16n8k32(d, a0, a1, a2, a3, b0, b1);

                    const int t0 = nt * 8 + 2 * tig;
                    const int t1 = t0 + 1;
                    acc[nt][0] = fmaf(ds0 * s_dx[t0 * 8 + b], (float) d[0], fmaf(-ms0, s_xs[t0 * 8 + b], acc[nt][0]));
                    acc[nt][1] = fmaf(ds0 * s_dx[t1 * 8 + b], (float) d[1], fmaf(-ms0, s_xs[t1 * 8 + b], acc[nt][1]));
                    acc[nt][2] = fmaf(ds1 * s_dx[t0 * 8 + b], (float) d[2], fmaf(-ms1, s_xs[t0 * 8 + b], acc[nt][2]));
                    acc[nt][3] = fmaf(ds1 * s_dx[t1 * 8 + b], (float) d[3], fmaf(-ms1, s_xs[t1 * 8 + b], acc[nt][3]));
                }
            }
        }
    } else if constexpr (GTYPE == kTypeQ5_K) {
        const half2 dm0 = v0 ? *reinterpret_cast<const half2*>(blk0) : __floats2half2_rn(0.0f, 0.0f);
        const half2 dm1 = v1 ? *reinterpret_cast<const half2*>(blk1) : __floats2half2_rn(0.0f, 0.0f);
        const float d0_all = __low2float(dm0), m0_all = __high2float(dm0);
        const float d1_all = __low2float(dm1), m1_all = __high2float(dm1);
        const uint8_t* sc0_p = blk0 + 4;
        const uint8_t* sc1_p = blk1 + 4;
        const uint32_t qh0_lo = v0 ? *reinterpret_cast<const uint32_t*>(blk0 + 16 + tig * 4) : 0u;
        const uint32_t qh0_hi = v0 ? *reinterpret_cast<const uint32_t*>(blk0 + 32 + tig * 4) : 0u;
        const uint32_t qh1_lo = v1 ? *reinterpret_cast<const uint32_t*>(blk1 + 16 + tig * 4) : 0u;
        const uint32_t qh1_hi = v1 ? *reinterpret_cast<const uint32_t*>(blk1 + 32 + tig * 4) : 0u;
        const uint8_t* qs0_p = blk0 + 48;
        const uint8_t* qs1_p = blk1 + 48;

#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint32_t raw0_lo = v0 ? *reinterpret_cast<const uint32_t*>(qs0_p + 32 * j + tig * 4) : 0u;
            const uint32_t raw0_hi = v0 ? *reinterpret_cast<const uint32_t*>(qs0_p + 32 * j + 16 + tig * 4) : 0u;
            const uint32_t raw1_lo = v1 ? *reinterpret_cast<const uint32_t*>(qs1_p + 32 * j + tig * 4) : 0u;
            const uint32_t raw1_hi = v1 ? *reinterpret_cast<const uint32_t*>(qs1_p + 32 * j + 16 + tig * 4) : 0u;

#pragma unroll
            for (int hi = 0; hi < 2; ++hi) {
                const int b = 2 * j + hi;
                float s0 = 0.0f, mn0 = 0.0f, s1 = 0.0f, mn1 = 0.0f;
                if (v0) decode_k4_scale_min(sc0_p, b, s0, mn0);
                if (v1) decode_k4_scale_min(sc1_p, b, s1, mn1);
                const float ds0 = d0_all * s0, ms0 = m0_all * mn0;
                const float ds1 = d1_all * s1, ms1 = m1_all * mn1;

                const uint32_t q4_0l = (hi == 0) ? (raw0_lo & 0x0F0F0F0Fu) : ((raw0_lo >> 4) & 0x0F0F0F0Fu);
                const uint32_t q4_0h = (hi == 0) ? (raw0_hi & 0x0F0F0F0Fu) : ((raw0_hi >> 4) & 0x0F0F0F0Fu);
                const uint32_t q4_1l = (hi == 0) ? (raw1_lo & 0x0F0F0F0Fu) : ((raw1_lo >> 4) & 0x0F0F0F0Fu);
                const uint32_t q4_1h = (hi == 0) ? (raw1_hi & 0x0F0F0F0Fu) : ((raw1_hi >> 4) & 0x0F0F0F0Fu);

                const uint32_t a0 = q4_0l | (((qh0_lo >> b) & 0x01010101u) << 4);
                const uint32_t a2 = q4_0h | (((qh0_hi >> b) & 0x01010101u) << 4);
                const uint32_t a1 = q4_1l | (((qh1_lo >> b) & 0x01010101u) << 4);
                const uint32_t a3 = q4_1h | (((qh1_hi >> b) & 0x01010101u) << 4);

#pragma unroll
                for (int nt = 0; nt < NTILES; ++nt) {
                    const int tg = nt * 8 + g;
                    const uint32_t b0 = *reinterpret_cast<const uint32_t*>(s_xq + (tg * 8 + b) * 32 + tig * 4);
                    const uint32_t b1 = *reinterpret_cast<const uint32_t*>(s_xq + (tg * 8 + b) * 32 + 16 + tig * 4);
                    int32_t d[4] = {0, 0, 0, 0};
                    mma_s8_m16n8k32(d, a0, a1, a2, a3, b0, b1);

                    const int t0 = nt * 8 + 2 * tig;
                    const int t1 = t0 + 1;
                    acc[nt][0] = fmaf(ds0 * s_dx[t0 * 8 + b], (float) d[0], fmaf(-ms0, s_xs[t0 * 8 + b], acc[nt][0]));
                    acc[nt][1] = fmaf(ds0 * s_dx[t1 * 8 + b], (float) d[1], fmaf(-ms0, s_xs[t1 * 8 + b], acc[nt][1]));
                    acc[nt][2] = fmaf(ds1 * s_dx[t0 * 8 + b], (float) d[2], fmaf(-ms1, s_xs[t0 * 8 + b], acc[nt][2]));
                    acc[nt][3] = fmaf(ds1 * s_dx[t1 * 8 + b], (float) d[3], fmaf(-ms1, s_xs[t1 * 8 + b], acc[nt][3]));
                }
            }
        }
    } else if constexpr (GTYPE == kTypeQ6_K) {
        const float d0_all = v0 ? smem_ld_fp16_b2(blk0 + 208) : 0.0f;
        const float d1_all = v1 ? smem_ld_fp16_b2(blk1 + 208) : 0.0f;
        const int8_t* sc0_p = reinterpret_cast<const int8_t*>(blk0 + 192);
        const int8_t* sc1_p = reinterpret_cast<const int8_t*>(blk1 + 192);

#pragma unroll
        for (int n = 0; n < 2; ++n) {
#pragma unroll
            for (int half16 = 0; half16 < 2; ++half16) {
                const int l0 = half16 * 16;
                const uint32_t qh0 = v0 ? *reinterpret_cast<const uint32_t*>(blk0 + 128 + 32 * n + l0 + tig * 4) : 0u;
                const uint32_t qh1 = v1 ? *reinterpret_cast<const uint32_t*>(blk1 + 128 + 32 * n + l0 + tig * 4) : 0u;
                const uint32_t ql0_a = v0 ? *reinterpret_cast<const uint32_t*>(blk0 + 64 * n + l0 + tig * 4) : 0u;
                const uint32_t ql0_b = v0 ? *reinterpret_cast<const uint32_t*>(blk0 + 64 * n + 32 + l0 + tig * 4) : 0u;
                const uint32_t ql1_a = v1 ? *reinterpret_cast<const uint32_t*>(blk1 + 64 * n + l0 + tig * 4) : 0u;
                const uint32_t ql1_b = v1 ? *reinterpret_cast<const uint32_t*>(blk1 + 64 * n + 32 + l0 + tig * 4) : 0u;

#pragma unroll
                for (int qid = 0; qid < 4; ++qid) {
                    const int sub = 8 * n + 2 * qid + half16;
                    const int b32 = sub >> 1;
                    const float dw0 = v0 ? (d0_all * (float) sc0_p[sub]) : 0.0f;
                    const float dw1 = v1 ? (d1_all * (float) sc1_p[sub]) : 0.0f;

                    const uint32_t src0 = (qid & 1) ? ql0_b : ql0_a;
                    const uint32_t src1 = (qid & 1) ? ql1_b : ql1_a;
                    const uint32_t lo0 = (qid < 2) ? (src0 & 0x0F0F0F0Fu) : ((src0 >> 4) & 0x0F0F0F0Fu);
                    const uint32_t lo1 = (qid < 2) ? (src1 & 0x0F0F0F0Fu) : ((src1 >> 4) & 0x0F0F0F0Fu);
                    const uint32_t a0 = __vsub4(lo0 | (((qh0 >> (2 * qid)) & 0x03030303u) << 4), 0x20202020u);
                    const uint32_t a1 = __vsub4(lo1 | (((qh1 >> (2 * qid)) & 0x03030303u) << 4), 0x20202020u);

#pragma unroll
                    for (int nt = 0; nt < NTILES; ++nt) {
                        const int tg = nt * 8 + g;
                        const uint32_t b0 = *reinterpret_cast<const uint32_t*>(
                            s_xq + (tg * 8 + b32) * 32 + half16 * 16 + tig * 4);
                        int32_t d[4] = {0, 0, 0, 0};
                        mma_s8_m16n8k16(d, a0, a1, b0);

                        const int t0 = nt * 8 + 2 * tig;
                        const int t1 = t0 + 1;
                        acc[nt][0] = fmaf(dw0 * s_dx[t0 * 8 + b32], (float) d[0], acc[nt][0]);
                        acc[nt][1] = fmaf(dw0 * s_dx[t1 * 8 + b32], (float) d[1], acc[nt][1]);
                        acc[nt][2] = fmaf(dw1 * s_dx[t0 * 8 + b32], (float) d[2], acc[nt][2]);
                        acc[nt][3] = fmaf(dw1 * s_dx[t1 * 8 + b32], (float) d[3], acc[nt][3]);
                    }
                }
            }
        }
    } else if constexpr (GTYPE == kTypeIQ4_XS) {
        const float d0_all = v0 ? smem_ld_fp16_b2(blk0) : 0.0f;
        const float d1_all = v1 ? smem_ld_fp16_b2(blk1) : 0.0f;
        const uint16_t sh0 = v0 ? *reinterpret_cast<const uint16_t*>(blk0 + 2) : 0u;
        const uint16_t sh1 = v1 ? *reinterpret_cast<const uint16_t*>(blk1 + 2) : 0u;
        const uint32_t sl0 = v0 ? *reinterpret_cast<const uint32_t*>(blk0 + 4) : 0u;
        const uint32_t sl1 = v1 ? *reinterpret_cast<const uint32_t*>(blk1 + 4) : 0u;

#pragma unroll
        for (int b = 0; b < 8; ++b) {
            const int ls0 = (int) (((sl0 >> (4 * b)) & 0x0Fu) | (((sh0 >> (2 * b)) & 3u) << 4)) - 32;
            const int ls1 = (int) (((sl1 >> (4 * b)) & 0x0Fu) | (((sh1 >> (2 * b)) & 3u) << 4)) - 32;
            const float dw0 = v0 ? (d0_all * (float) ls0) : 0.0f;
            const float dw1 = v1 ? (d1_all * (float) ls1) : 0.0f;

            const uint32_t raw0 = v0 ? *reinterpret_cast<const uint32_t*>(blk0 + 8 + b * 16 + tig * 4) : 0u;
            const uint32_t raw1 = v1 ? *reinterpret_cast<const uint32_t*>(blk1 + 8 + b * 16 + tig * 4) : 0u;
            const uint2 w0_lh = iq4nl_lut8(raw0);
            const uint2 w1_lh = iq4nl_lut8(raw1);

#pragma unroll
            for (int nt = 0; nt < NTILES; ++nt) {
                const int tg = nt * 8 + g;
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(s_xq + (tg * 8 + b) * 32 + tig * 4);
                const uint32_t b1 = *reinterpret_cast<const uint32_t*>(s_xq + (tg * 8 + b) * 32 + 16 + tig * 4);
                int32_t d[4] = {0, 0, 0, 0};
                mma_s8_m16n8k32(d, w0_lh.x, w1_lh.x, w0_lh.y, w1_lh.y, b0, b1);

                const int t0 = nt * 8 + 2 * tig;
                const int t1 = t0 + 1;
                acc[nt][0] = fmaf(dw0 * s_dx[t0 * 8 + b], (float) d[0], acc[nt][0]);
                acc[nt][1] = fmaf(dw0 * s_dx[t1 * 8 + b], (float) d[1], acc[nt][1]);
                acc[nt][2] = fmaf(dw1 * s_dx[t0 * 8 + b], (float) d[2], acc[nt][2]);
                acc[nt][3] = fmaf(dw1 * s_dx[t1 * 8 + b], (float) d[3], acc[nt][3]);
            }
        }
    }
#else
    (void) s_w; (void) v0; (void) v1; (void) nb_here;
    (void) s_xq; (void) s_dx; (void) s_xs; (void) g; (void) tig; (void) acc;
#endif
}

// ---- High-Occupancy 8-Warp K-Split Decode / Verify Kernel: 16 output rows x (NTILES*8) tokens per 256-thread CTA ----
// All 8 warps cooperate on ONE 16-row tile per K=256 superblock:
//   - Load phase: each warp loads ONLY 2 rows coalesced into shared s_w[16][U32] (~3.4 KB total for the whole CTA!),
//     while cooperatively loading T*8 activation blocks into s_xq (~2.0 KB). Total smem ~6-9 KB -> 6+ CTAs/SM = 48 warps/SM!
//   - Compute phase: warp w (0..7) owns sub-block b = w (32 elements of the 256-elem superblock), executing just ONE
//     mma.m16n8k32.s8 (or two m16n8k16 for Q6_K) per 8-token tile!
//   - Epilogue: single warp-reduction across the 8 warps at the very end of the K loop!
template <int GTYPE, int NTILES>
__global__ void __launch_bounds__(256) dense_i8_tc_decode_ksplit_kernel(
    const uint8_t* __restrict__ weights, const Q81Block* __restrict__ xq, float* __restrict__ y,
    int n_in, int n_out, int T) {
#if STRATA_DENSE_I8_SM80
    constexpr int MAX_T = NTILES * 8;
    constexpr int MAX_U32 = chunk_u32_of<GTYPE>();
    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5;   // 0..7 -> sub-block b = warp within each K=256 chunk!
    const int lane = tid & 31;
    const int g = lane >> 2;     // 0..7
    const int tig = lane & 3;    // 0..3

    const int r_base = (int) blockIdx.x * 16;
    const int r0 = r_base + g;
    const int r1 = r_base + 8 + g;
    const bool v0 = r0 < n_out;
    const bool v1 = r1 < n_out;

    const int nb32 = n_in >> 5;
    const int t_off = (int) blockIdx.y * MAX_T;
    if (t_off >= T) return;
    xq += (size_t) t_off * (size_t) nb32;
    y += (size_t) t_off * (size_t) n_out;
    T = min(MAX_T, T - t_off);
    const size_t rbytes = row_bytes_of(GTYPE, n_in);
    constexpr size_t kChunkBytes = chunk_bytes_of<GTYPE>();
    constexpr int kXsMul = (GTYPE == kTypeQ2_K) ? 2 : 1;
    constexpr bool kNeedXs = (GTYPE == kTypeQ4_K || GTYPE == kTypeQ5_K || GTYPE == kTypeQ2_K);

    __shared__ alignas(16) int8_t s_xq[MAX_T * 256];
    __shared__ float s_dx[MAX_T * 8];
    __shared__ float s_xs[kNeedXs ? (MAX_T * 8 * kXsMul) : 1];
    __shared__ alignas(16) uint32_t s_w[16][MAX_U32];
    __shared__ alignas(16) uint32_t s_grid[grid_u32_of<GTYPE>()];
    stage_type_grid<GTYPE>(s_grid, tid, 256);

    float acc[NTILES][4];
#pragma unroll
    for (int nt = 0; nt < NTILES; ++nt) {
        acc[nt][0] = 0.0f; acc[nt][1] = 0.0f; acc[nt][2] = 0.0f; acc[nt][3] = 0.0f;
    }

    const uint8_t* blk0 = reinterpret_cast<const uint8_t*>(s_w[g]);
    const uint8_t* blk1 = reinterpret_cast<const uint8_t*>(s_w[8 + g]);

    for (int k_blk0 = 0; k_blk0 < nb32; k_blk0 += 8) {
        const int nb_here = min(8, nb32 - k_blk0);
        const int n_bytes = (GTYPE == kTypeQ8_0) ? (nb_here * 34) :
                            (GTYPE == kTypeIQ4_NL) ? (nb_here * 18) : (int) kChunkBytes;
        const int full_u32 = n_bytes >> 2;
        const bool has_tail2 = (n_bytes & 2) != 0;
        const size_t blk_off = (GTYPE == kTypeQ8_0) ? ((size_t) k_blk0 * 34u) :
                               (GTYPE == kTypeIQ4_NL) ? ((size_t) k_blk0 * 18u) :
                               ((size_t) (k_blk0 >> 3) * kChunkBytes);

        // 256 threads load <= 128 activation blocks (at most 1 block per 2 threads -> 1 cycle!).
        if (tid < MAX_T * 8) {
            const int t = tid >> 3;
            const int b = tid & 7;
            if (t < T && b < nb_here) {
                const Q81Block& blk = xq[(size_t) t * nb32 + k_blk0 + b];
                const float dx = __low2float(blk.ds);
                s_dx[tid] = dx;
                const uint32_t* src32 = reinterpret_cast<const uint32_t*>(blk.qs);
                const uint32_t x0 = src32[0], x1 = src32[1], x2 = src32[2], x3 = src32[3];
                const uint32_t x4 = src32[4], x5 = src32[5], x6 = src32[6], x7 = src32[7];
                if constexpr (kNeedXs) {
                    int qsum0 = __dp4a(0x01010101, (int) x0, 0);
                    qsum0 = __dp4a(0x01010101, (int) x1, qsum0);
                    qsum0 = __dp4a(0x01010101, (int) x2, qsum0);
                    qsum0 = __dp4a(0x01010101, (int) x3, qsum0);
                    int qsum1 = __dp4a(0x01010101, (int) x4, 0);
                    qsum1 = __dp4a(0x01010101, (int) x5, qsum1);
                    qsum1 = __dp4a(0x01010101, (int) x6, qsum1);
                    qsum1 = __dp4a(0x01010101, (int) x7, qsum1);
                    if constexpr (GTYPE == kTypeQ2_K) {
                        s_xs[tid * 2 + 0] = dx * (float) qsum0;
                        s_xs[tid * 2 + 1] = dx * (float) qsum1;
                    } else {
                        s_xs[tid] = dx * (float) (qsum0 + qsum1);
                    }
                }
                uint4* dst4 = reinterpret_cast<uint4*>(s_xq + tid * 32);
                dst4[0] = make_uint4(x0, x1, x2, x3);
                dst4[1] = make_uint4(x4, x5, x6, x7);
            } else {
                s_dx[tid] = 0.0f;
                if constexpr (GTYPE == kTypeQ2_K) {
                    s_xs[tid * 2 + 0] = 0.0f;
                    s_xs[tid * 2 + 1] = 0.0f;
                } else if constexpr (kNeedXs) {
                    s_xs[tid] = 0.0f;
                }
                uint4* dst4 = reinterpret_cast<uint4*>(s_xq + tid * 32);
                dst4[0] = make_uint4(0u, 0u, 0u, 0u);
                dst4[1] = make_uint4(0u, 0u, 0u, 0u);
            }
        }

        // 8 warps cooperatively load 16 weight rows (ONLY 2 rows per warp, 100% coalesced 128B transactions!).
#pragma unroll
        for (int rr = 0; rr < 2; ++rr) {
            const int lr = warp * 2 + rr;
            if (r_base + lr < n_out) {
                const uint8_t* p = weights + (size_t) (r_base + lr) * rbytes + blk_off;
                if constexpr (GTYPE == kTypeQ4_K || GTYPE == kTypeQ5_K || GTYPE == kTypeQ2_K) {
                    const uint32_t* p32 = reinterpret_cast<const uint32_t*>(p);
                    for (int u = lane; u < full_u32; u += 32) s_w[lr][u] = __ldg(p32 + u);
                } else {
                    const bool al4 = (((uintptr_t) p & 3u) == 0u);
                    for (int u = lane; u < full_u32; u += 32) {
                        if (al4) {
                            s_w[lr][u] = __ldg(reinterpret_cast<const uint32_t*>(p) + u);
                        } else {
                            const uint16_t* p16 = reinterpret_cast<const uint16_t*>(p + u * 4);
                            s_w[lr][u] = (uint32_t) __ldg(p16) | ((uint32_t) __ldg(p16 + 1) << 16);
                        }
                    }
                    if (has_tail2 && lane == 0) {
                        s_w[lr][full_u32] = (uint32_t) __ldg(reinterpret_cast<const uint16_t*>(p + full_u32 * 4));
                    }
                }
            }
        }
        __syncthreads();

        // Each warp w (0..7) evaluates ONLY sub-block b = warp (32 elements)!
        const int b = warp;
        if (b < nb_here) {
            if constexpr (GTYPE == kTypeQ8_0) {
                const uint8_t* p0 = blk0 + b * 34;
                const uint8_t* p1 = blk1 + b * 34;
                const float dw0 = v0 ? smem_ld_fp16_b2(p0) : 0.0f;
                const float dw1 = v1 ? smem_ld_fp16_b2(p1) : 0.0f;
                const uint32_t a0 = v0 ? smem_ld32_b2(p0 + 2 + tig * 4) : 0u;
                const uint32_t a2 = v0 ? smem_ld32_b2(p0 + 18 + tig * 4) : 0u;
                const uint32_t a1 = v1 ? smem_ld32_b2(p1 + 2 + tig * 4) : 0u;
                const uint32_t a3 = v1 ? smem_ld32_b2(p1 + 18 + tig * 4) : 0u;
#pragma unroll
                for (int nt = 0; nt < NTILES; ++nt) {
                    const int tg = nt * 8 + g;
                    const uint32_t b0 = *reinterpret_cast<const uint32_t*>(s_xq + (tg * 8 + b) * 32 + tig * 4);
                    const uint32_t b1 = *reinterpret_cast<const uint32_t*>(s_xq + (tg * 8 + b) * 32 + 16 + tig * 4);
                    int32_t d[4] = {0, 0, 0, 0};
                    mma_s8_m16n8k32(d, a0, a1, a2, a3, b0, b1);
                    const int t0 = nt * 8 + 2 * tig;
                    const int t1 = t0 + 1;
                    acc[nt][0] = fmaf(dw0 * s_dx[t0 * 8 + b], (float) d[0], acc[nt][0]);
                    acc[nt][1] = fmaf(dw0 * s_dx[t1 * 8 + b], (float) d[1], acc[nt][1]);
                    acc[nt][2] = fmaf(dw1 * s_dx[t0 * 8 + b], (float) d[2], acc[nt][2]);
                    acc[nt][3] = fmaf(dw1 * s_dx[t1 * 8 + b], (float) d[3], acc[nt][3]);
                }
            } else if constexpr (GTYPE == kTypeQ4_K) {
                const half2 dm0 = v0 ? *reinterpret_cast<const half2*>(blk0) : __floats2half2_rn(0.0f, 0.0f);
                const half2 dm1 = v1 ? *reinterpret_cast<const half2*>(blk1) : __floats2half2_rn(0.0f, 0.0f);
                float s0 = 0.0f, mn0 = 0.0f, s1 = 0.0f, mn1 = 0.0f;
                if (v0) decode_k4_scale_min(blk0 + 4, b, s0, mn0);
                if (v1) decode_k4_scale_min(blk1 + 4, b, s1, mn1);
                const float ds0 = __low2float(dm0) * s0, ms0 = __high2float(dm0) * mn0;
                const float ds1 = __low2float(dm1) * s1, ms1 = __high2float(dm1) * mn1;
                const int j = b >> 1, hi = b & 1;
                const uint32_t raw0_lo = v0 ? *reinterpret_cast<const uint32_t*>(blk0 + 16 + 32 * j + tig * 4) : 0u;
                const uint32_t raw0_hi = v0 ? *reinterpret_cast<const uint32_t*>(blk0 + 16 + 32 * j + 16 + tig * 4) : 0u;
                const uint32_t raw1_lo = v1 ? *reinterpret_cast<const uint32_t*>(blk1 + 16 + 32 * j + tig * 4) : 0u;
                const uint32_t raw1_hi = v1 ? *reinterpret_cast<const uint32_t*>(blk1 + 16 + 32 * j + 16 + tig * 4) : 0u;
                const uint32_t a0 = hi ? ((raw0_lo >> 4) & 0x0F0F0F0Fu) : (raw0_lo & 0x0F0F0F0Fu);
                const uint32_t a2 = hi ? ((raw0_hi >> 4) & 0x0F0F0F0Fu) : (raw0_hi & 0x0F0F0F0Fu);
                const uint32_t a1 = hi ? ((raw1_lo >> 4) & 0x0F0F0F0Fu) : (raw1_lo & 0x0F0F0F0Fu);
                const uint32_t a3 = hi ? ((raw1_hi >> 4) & 0x0F0F0F0Fu) : (raw1_hi & 0x0F0F0F0Fu);
#pragma unroll
                for (int nt = 0; nt < NTILES; ++nt) {
                    const int tg = nt * 8 + g;
                    const uint32_t b0 = *reinterpret_cast<const uint32_t*>(s_xq + (tg * 8 + b) * 32 + tig * 4);
                    const uint32_t b1 = *reinterpret_cast<const uint32_t*>(s_xq + (tg * 8 + b) * 32 + 16 + tig * 4);
                    int32_t d[4] = {0, 0, 0, 0};
                    mma_s8_m16n8k32(d, a0, a1, a2, a3, b0, b1);
                    const int t0 = nt * 8 + 2 * tig;
                    const int t1 = t0 + 1;
                    acc[nt][0] = fmaf(ds0 * s_dx[t0 * 8 + b], (float) d[0], fmaf(-ms0, s_xs[t0 * 8 + b], acc[nt][0]));
                    acc[nt][1] = fmaf(ds0 * s_dx[t1 * 8 + b], (float) d[1], fmaf(-ms0, s_xs[t1 * 8 + b], acc[nt][1]));
                    acc[nt][2] = fmaf(ds1 * s_dx[t0 * 8 + b], (float) d[2], fmaf(-ms1, s_xs[t0 * 8 + b], acc[nt][2]));
                    acc[nt][3] = fmaf(ds1 * s_dx[t1 * 8 + b], (float) d[3], fmaf(-ms1, s_xs[t1 * 8 + b], acc[nt][3]));
                }
            } else if constexpr (GTYPE == kTypeQ5_K) {
                const half2 dm0 = v0 ? *reinterpret_cast<const half2*>(blk0) : __floats2half2_rn(0.0f, 0.0f);
                const half2 dm1 = v1 ? *reinterpret_cast<const half2*>(blk1) : __floats2half2_rn(0.0f, 0.0f);
                float s0 = 0.0f, mn0 = 0.0f, s1 = 0.0f, mn1 = 0.0f;
                if (v0) decode_k4_scale_min(blk0 + 4, b, s0, mn0);
                if (v1) decode_k4_scale_min(blk1 + 4, b, s1, mn1);
                const float ds0 = __low2float(dm0) * s0, ms0 = __high2float(dm0) * mn0;
                const float ds1 = __low2float(dm1) * s1, ms1 = __high2float(dm1) * mn1;
                const int j = b >> 1, hi = b & 1;
                const uint32_t qh0_lo = v0 ? *reinterpret_cast<const uint32_t*>(blk0 + 16 + tig * 4) : 0u;
                const uint32_t qh0_hi = v0 ? *reinterpret_cast<const uint32_t*>(blk0 + 32 + tig * 4) : 0u;
                const uint32_t qh1_lo = v1 ? *reinterpret_cast<const uint32_t*>(blk1 + 16 + tig * 4) : 0u;
                const uint32_t qh1_hi = v1 ? *reinterpret_cast<const uint32_t*>(blk1 + 32 + tig * 4) : 0u;
                const uint32_t raw0_lo = v0 ? *reinterpret_cast<const uint32_t*>(blk0 + 48 + 32 * j + tig * 4) : 0u;
                const uint32_t raw0_hi = v0 ? *reinterpret_cast<const uint32_t*>(blk0 + 48 + 32 * j + 16 + tig * 4) : 0u;
                const uint32_t raw1_lo = v1 ? *reinterpret_cast<const uint32_t*>(blk1 + 48 + 32 * j + tig * 4) : 0u;
                const uint32_t raw1_hi = v1 ? *reinterpret_cast<const uint32_t*>(blk1 + 48 + 32 * j + 16 + tig * 4) : 0u;
                const uint32_t q4_0l = hi ? ((raw0_lo >> 4) & 0x0F0F0F0Fu) : (raw0_lo & 0x0F0F0F0Fu);
                const uint32_t q4_0h = hi ? ((raw0_hi >> 4) & 0x0F0F0F0Fu) : (raw0_hi & 0x0F0F0F0Fu);
                const uint32_t q4_1l = hi ? ((raw1_lo >> 4) & 0x0F0F0F0Fu) : (raw1_lo & 0x0F0F0F0Fu);
                const uint32_t q4_1h = hi ? ((raw1_hi >> 4) & 0x0F0F0F0Fu) : (raw1_hi & 0x0F0F0F0Fu);
                const uint32_t a0 = q4_0l | (((qh0_lo >> b) & 0x01010101u) << 4);
                const uint32_t a2 = q4_0h | (((qh0_hi >> b) & 0x01010101u) << 4);
                const uint32_t a1 = q4_1l | (((qh1_lo >> b) & 0x01010101u) << 4);
                const uint32_t a3 = q4_1h | (((qh1_hi >> b) & 0x01010101u) << 4);
#pragma unroll
                for (int nt = 0; nt < NTILES; ++nt) {
                    const int tg = nt * 8 + g;
                    const uint32_t b0 = *reinterpret_cast<const uint32_t*>(s_xq + (tg * 8 + b) * 32 + tig * 4);
                    const uint32_t b1 = *reinterpret_cast<const uint32_t*>(s_xq + (tg * 8 + b) * 32 + 16 + tig * 4);
                    int32_t d[4] = {0, 0, 0, 0};
                    mma_s8_m16n8k32(d, a0, a1, a2, a3, b0, b1);
                    const int t0 = nt * 8 + 2 * tig;
                    const int t1 = t0 + 1;
                    acc[nt][0] = fmaf(ds0 * s_dx[t0 * 8 + b], (float) d[0], fmaf(-ms0, s_xs[t0 * 8 + b], acc[nt][0]));
                    acc[nt][1] = fmaf(ds0 * s_dx[t1 * 8 + b], (float) d[1], fmaf(-ms0, s_xs[t1 * 8 + b], acc[nt][1]));
                    acc[nt][2] = fmaf(ds1 * s_dx[t0 * 8 + b], (float) d[2], fmaf(-ms1, s_xs[t0 * 8 + b], acc[nt][2]));
                    acc[nt][3] = fmaf(ds1 * s_dx[t1 * 8 + b], (float) d[3], fmaf(-ms1, s_xs[t1 * 8 + b], acc[nt][3]));
                }
            } else if constexpr (GTYPE == kTypeQ6_K) {
                const float d0_all = v0 ? smem_ld_fp16_b2(blk0 + 208) : 0.0f;
                const float d1_all = v1 ? smem_ld_fp16_b2(blk1 + 208) : 0.0f;
                const int8_t* sc0_p = reinterpret_cast<const int8_t*>(blk0 + 192);
                const int8_t* sc1_p = reinterpret_cast<const int8_t*>(blk1 + 192);
                const int n = b >> 2;
                const int qid = b & 3;
                const int ql_off = 64 * n + ((qid & 1) ? 32 : 0);
#pragma unroll
                for (int half16 = 0; half16 < 2; ++half16) {
                    const int l0 = half16 * 16;
                    const int sub = 2 * b + half16;
                    const float dw0 = v0 ? (d0_all * (float) sc0_p[sub]) : 0.0f;
                    const float dw1 = v1 ? (d1_all * (float) sc1_p[sub]) : 0.0f;
                    const uint32_t qh0 = v0 ? *reinterpret_cast<const uint32_t*>(blk0 + 128 + 32 * n + l0 + tig * 4) : 0u;
                    const uint32_t qh1 = v1 ? *reinterpret_cast<const uint32_t*>(blk1 + 128 + 32 * n + l0 + tig * 4) : 0u;
                    const uint32_t src0 = v0 ? *reinterpret_cast<const uint32_t*>(blk0 + ql_off + l0 + tig * 4) : 0u;
                    const uint32_t src1 = v1 ? *reinterpret_cast<const uint32_t*>(blk1 + ql_off + l0 + tig * 4) : 0u;
                    const uint32_t lo0 = (qid < 2) ? (src0 & 0x0F0F0F0Fu) : ((src0 >> 4) & 0x0F0F0F0Fu);
                    const uint32_t lo1 = (qid < 2) ? (src1 & 0x0F0F0F0Fu) : ((src1 >> 4) & 0x0F0F0F0Fu);
                    const uint32_t a0 = __vsub4(lo0 | (((qh0 >> (2 * qid)) & 0x03030303u) << 4), 0x20202020u);
                    const uint32_t a1 = __vsub4(lo1 | (((qh1 >> (2 * qid)) & 0x03030303u) << 4), 0x20202020u);
#pragma unroll
                    for (int nt = 0; nt < NTILES; ++nt) {
                        const int tg = nt * 8 + g;
                        const uint32_t b0 = *reinterpret_cast<const uint32_t*>(
                            s_xq + (tg * 8 + b) * 32 + l0 + tig * 4);
                        int32_t d[4] = {0, 0, 0, 0};
                        mma_s8_m16n8k16(d, a0, a1, b0);
                        const int t0 = nt * 8 + 2 * tig;
                        const int t1 = t0 + 1;
                        acc[nt][0] = fmaf(dw0 * s_dx[t0 * 8 + b], (float) d[0], acc[nt][0]);
                        acc[nt][1] = fmaf(dw0 * s_dx[t1 * 8 + b], (float) d[1], acc[nt][1]);
                        acc[nt][2] = fmaf(dw1 * s_dx[t0 * 8 + b], (float) d[2], acc[nt][2]);
                        acc[nt][3] = fmaf(dw1 * s_dx[t1 * 8 + b], (float) d[3], acc[nt][3]);
                    }
                }
            } else if constexpr (GTYPE == kTypeIQ4_XS) {
                const float d0_all = v0 ? smem_ld_fp16_b2(blk0) : 0.0f;
                const float d1_all = v1 ? smem_ld_fp16_b2(blk1) : 0.0f;
                const uint16_t sh0 = v0 ? *reinterpret_cast<const uint16_t*>(blk0 + 2) : 0u;
                const uint16_t sh1 = v1 ? *reinterpret_cast<const uint16_t*>(blk1 + 2) : 0u;
                const uint32_t sl0 = v0 ? *reinterpret_cast<const uint32_t*>(blk0 + 4) : 0u;
                const uint32_t sl1 = v1 ? *reinterpret_cast<const uint32_t*>(blk1 + 4) : 0u;
                const int ls0 = (int) (((sl0 >> (4 * b)) & 0x0Fu) | (((sh0 >> (2 * b)) & 3u) << 4)) - 32;
                const int ls1 = (int) (((sl1 >> (4 * b)) & 0x0Fu) | (((sh1 >> (2 * b)) & 3u) << 4)) - 32;
                const float dw0 = v0 ? (d0_all * (float) ls0) : 0.0f;
                const float dw1 = v1 ? (d1_all * (float) ls1) : 0.0f;
                const uint32_t raw0 = v0 ? *reinterpret_cast<const uint32_t*>(blk0 + 8 + b * 16 + tig * 4) : 0u;
                const uint32_t raw1 = v1 ? *reinterpret_cast<const uint32_t*>(blk1 + 8 + b * 16 + tig * 4) : 0u;
                const uint2 w0_lh = iq4nl_lut8(raw0);
                const uint2 w1_lh = iq4nl_lut8(raw1);
#pragma unroll
                for (int nt = 0; nt < NTILES; ++nt) {
                    const int tg = nt * 8 + g;
                    const uint32_t b0 = *reinterpret_cast<const uint32_t*>(s_xq + (tg * 8 + b) * 32 + tig * 4);
                    const uint32_t b1 = *reinterpret_cast<const uint32_t*>(s_xq + (tg * 8 + b) * 32 + 16 + tig * 4);
                    int32_t d[4] = {0, 0, 0, 0};
                    mma_s8_m16n8k32(d, w0_lh.x, w1_lh.x, w0_lh.y, w1_lh.y, b0, b1);
                    const int t0 = nt * 8 + 2 * tig;
                    const int t1 = t0 + 1;
                    acc[nt][0] = fmaf(dw0 * s_dx[t0 * 8 + b], (float) d[0], acc[nt][0]);
                    acc[nt][1] = fmaf(dw0 * s_dx[t1 * 8 + b], (float) d[1], acc[nt][1]);
                    acc[nt][2] = fmaf(dw1 * s_dx[t0 * 8 + b], (float) d[2], acc[nt][2]);
                    acc[nt][3] = fmaf(dw1 * s_dx[t1 * 8 + b], (float) d[3], acc[nt][3]);
                }
            } else if constexpr (GTYPE == kTypeIQ4_NL) {
                const uint8_t* p0 = blk0 + b * 18;
                const uint8_t* p1 = blk1 + b * 18;
                const float dw0 = v0 ? smem_ld_fp16_b2(p0) : 0.0f;
                const float dw1 = v1 ? smem_ld_fp16_b2(p1) : 0.0f;
                const uint32_t raw0 = v0 ? smem_ld32_b2(p0 + 2 + tig * 4) : 0u;
                const uint32_t raw1 = v1 ? smem_ld32_b2(p1 + 2 + tig * 4) : 0u;
                const uint2 w0_lh = iq4nl_lut8(raw0);
                const uint2 w1_lh = iq4nl_lut8(raw1);
#pragma unroll
                for (int nt = 0; nt < NTILES; ++nt) {
                    const int tg = nt * 8 + g;
                    const uint32_t b0 = *reinterpret_cast<const uint32_t*>(s_xq + (tg * 8 + b) * 32 + tig * 4);
                    const uint32_t b1 = *reinterpret_cast<const uint32_t*>(s_xq + (tg * 8 + b) * 32 + 16 + tig * 4);
                    int32_t d[4] = {0, 0, 0, 0};
                    mma_s8_m16n8k32(d, w0_lh.x, w1_lh.x, w0_lh.y, w1_lh.y, b0, b1);
                    const int t0 = nt * 8 + 2 * tig;
                    const int t1 = t0 + 1;
                    acc[nt][0] = fmaf(dw0 * s_dx[t0 * 8 + b], (float) d[0], acc[nt][0]);
                    acc[nt][1] = fmaf(dw0 * s_dx[t1 * 8 + b], (float) d[1], acc[nt][1]);
                    acc[nt][2] = fmaf(dw1 * s_dx[t0 * 8 + b], (float) d[2], acc[nt][2]);
                    acc[nt][3] = fmaf(dw1 * s_dx[t1 * 8 + b], (float) d[3], acc[nt][3]);
                }
            } else if constexpr (GTYPE == kTypeQ2_K) {
                const half2 dm0 = v0 ? *reinterpret_cast<const half2*>(blk0 + 80) : __floats2half2_rn(0.0f, 0.0f);
                const half2 dm1 = v1 ? *reinterpret_cast<const half2*>(blk1 + 80) : __floats2half2_rn(0.0f, 0.0f);
                const float d0_all = __low2float(dm0), m0_all = __high2float(dm0);
                const float d1_all = __low2float(dm1), m1_all = __high2float(dm1);
                const int n = b >> 2, shift = 2 * (b & 3);
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const uint8_t sc0 = v0 ? blk0[2 * b + h] : 0u;
                    const uint8_t sc1 = v1 ? blk1[2 * b + h] : 0u;
                    const float ds0 = d0_all * (float) (sc0 & 0x0Fu), ms0 = m0_all * (float) (sc0 >> 4);
                    const float ds1 = d1_all * (float) (sc1 & 0x0Fu), ms1 = m1_all * (float) (sc1 >> 4);
                    const uint32_t q0 = v0 ? *reinterpret_cast<const uint32_t*>(blk0 + 16 + 32 * n + h * 16 + tig * 4) : 0u;
                    const uint32_t q1 = v1 ? *reinterpret_cast<const uint32_t*>(blk1 + 16 + 32 * n + h * 16 + tig * 4) : 0u;
                    const uint32_t a0 = (q0 >> shift) & 0x03030303u;
                    const uint32_t a1 = (q1 >> shift) & 0x03030303u;
#pragma unroll
                    for (int nt = 0; nt < NTILES; ++nt) {
                        const int tg = nt * 8 + g;
                        const uint32_t b0 = *reinterpret_cast<const uint32_t*>(s_xq + (tg * 8 + b) * 32 + h * 16 + tig * 4);
                        int32_t d[4] = {0, 0, 0, 0};
                        mma_s8_m16n8k16(d, a0, a1, b0);
                        const int t0 = nt * 8 + 2 * tig;
                        const int t1 = t0 + 1;
                        acc[nt][0] = fmaf(ds0 * s_dx[t0 * 8 + b], (float) d[0], fmaf(-ms0, s_xs[(t0 * 8 + b) * 2 + h], acc[nt][0]));
                        acc[nt][1] = fmaf(ds0 * s_dx[t1 * 8 + b], (float) d[1], fmaf(-ms0, s_xs[(t1 * 8 + b) * 2 + h], acc[nt][1]));
                        acc[nt][2] = fmaf(ds1 * s_dx[t0 * 8 + b], (float) d[2], fmaf(-ms1, s_xs[(t0 * 8 + b) * 2 + h], acc[nt][2]));
                        acc[nt][3] = fmaf(ds1 * s_dx[t1 * 8 + b], (float) d[3], fmaf(-ms1, s_xs[(t1 * 8 + b) * 2 + h], acc[nt][3]));
                    }
                }
            } else if constexpr (GTYPE == kTypeQ3_K) {
                const float d0_all = v0 ? smem_ld_fp16_b2(blk0 + 108) : 0.0f;
                const float d1_all = v1 ? smem_ld_fp16_b2(blk1 + 108) : 0.0f;
                const int n = b >> 2, shift = 2 * (b & 3);
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const float dw0 = v0 ? (d0_all * (float) decode_q3k_scale(blk0 + 96, 2 * b + h)) : 0.0f;
                    const float dw1 = v1 ? (d1_all * (float) decode_q3k_scale(blk1 + 96, 2 * b + h)) : 0.0f;
                    const uint32_t ql0 = v0 ? ((smem_ld32_b2(blk0 + 32 + 32 * n + h * 16 + tig * 4) >> shift) & 0x03030303u) : 0u;
                    const uint32_t ql1 = v1 ? ((smem_ld32_b2(blk1 + 32 + 32 * n + h * 16 + tig * 4) >> shift) & 0x03030303u) : 0u;
                    const uint32_t mh0 = v0 ? (((smem_ld32_b2(blk0 + h * 16 + tig * 4) >> b) & 0x01010101u) << 2) : 0u;
                    const uint32_t mh1 = v1 ? (((smem_ld32_b2(blk1 + h * 16 + tig * 4) >> b) & 0x01010101u) << 2) : 0u;
                    const uint32_t a0 = v0 ? (uint32_t) __vsub4((int) (ql0 | mh0), 0x04040404) : 0u;
                    const uint32_t a1 = v1 ? (uint32_t) __vsub4((int) (ql1 | mh1), 0x04040404) : 0u;
#pragma unroll
                    for (int nt = 0; nt < NTILES; ++nt) {
                        const int tg = nt * 8 + g;
                        const uint32_t b0 = *reinterpret_cast<const uint32_t*>(s_xq + (tg * 8 + b) * 32 + h * 16 + tig * 4);
                        int32_t d[4] = {0, 0, 0, 0};
                        mma_s8_m16n8k16(d, a0, a1, b0);
                        const int t0 = nt * 8 + 2 * tig;
                        const int t1 = t0 + 1;
                        acc[nt][0] = fmaf(dw0 * s_dx[t0 * 8 + b], (float) d[0], acc[nt][0]);
                        acc[nt][1] = fmaf(dw0 * s_dx[t1 * 8 + b], (float) d[1], acc[nt][1]);
                        acc[nt][2] = fmaf(dw1 * s_dx[t0 * 8 + b], (float) d[2], acc[nt][2]);
                        acc[nt][3] = fmaf(dw1 * s_dx[t1 * 8 + b], (float) d[3], acc[nt][3]);
                    }
                }
            } else if constexpr (GTYPE == kTypeIQ3_XXS) {
                const float d0_all = v0 ? (smem_ld_fp16_b2(blk0) * 0.25f) : 0.0f;
                const float d1_all = v1 ? (smem_ld_fp16_b2(blk1) * 0.25f) : 0.0f;
                const uint32_t aux0 = v0 ? smem_ld32_b2(blk0 + 66 + 4 * b) : 0u;
                const uint32_t aux1 = v1 ? smem_ld32_b2(blk1 + 66 + 4 * b) : 0u;
                const float dw0 = v0 ? (d0_all * (float) (2u * (aux0 >> 28) + 1u)) : 0.0f;
                const float dw1 = v1 ? (d1_all * (float) (2u * (aux1 >> 28) + 1u)) : 0.0f;
                const int p_lo = tig >> 1, s_sh = 4 * (tig & 1);
                const uint32_t a0 = v0 ? apply_sign_nib4(s_grid[blk0[2 + 8 * b + tig]],
                                                         ksigns_iq2xs[(aux0 >> (7 * p_lo)) & 127u] >> s_sh) : 0u;
                const uint32_t a2 = v0 ? apply_sign_nib4(s_grid[blk0[2 + 8 * b + 4 + tig]],
                                                         ksigns_iq2xs[(aux0 >> (7 * (2 + p_lo))) & 127u] >> s_sh) : 0u;
                const uint32_t a1 = v1 ? apply_sign_nib4(s_grid[blk1[2 + 8 * b + tig]],
                                                         ksigns_iq2xs[(aux1 >> (7 * p_lo)) & 127u] >> s_sh) : 0u;
                const uint32_t a3 = v1 ? apply_sign_nib4(s_grid[blk1[2 + 8 * b + 4 + tig]],
                                                         ksigns_iq2xs[(aux1 >> (7 * (2 + p_lo))) & 127u] >> s_sh) : 0u;
#pragma unroll
                for (int nt = 0; nt < NTILES; ++nt) {
                    const int tg = nt * 8 + g;
                    const uint32_t b0 = *reinterpret_cast<const uint32_t*>(s_xq + (tg * 8 + b) * 32 + tig * 4);
                    const uint32_t b1 = *reinterpret_cast<const uint32_t*>(s_xq + (tg * 8 + b) * 32 + 16 + tig * 4);
                    int32_t d[4] = {0, 0, 0, 0};
                    mma_s8_m16n8k32(d, a0, a1, a2, a3, b0, b1);
                    const int t0 = nt * 8 + 2 * tig;
                    const int t1 = t0 + 1;
                    acc[nt][0] = fmaf(dw0 * s_dx[t0 * 8 + b], (float) d[0], acc[nt][0]);
                    acc[nt][1] = fmaf(dw0 * s_dx[t1 * 8 + b], (float) d[1], acc[nt][1]);
                    acc[nt][2] = fmaf(dw1 * s_dx[t0 * 8 + b], (float) d[2], acc[nt][2]);
                    acc[nt][3] = fmaf(dw1 * s_dx[t1 * 8 + b], (float) d[3], acc[nt][3]);
                }
            } else if constexpr (GTYPE == kTypeIQ3_S) {
                const float d0_all = v0 ? smem_ld_fp16_b2(blk0) : 0.0f;
                const float d1_all = v1 ? smem_ld_fp16_b2(blk1) : 0.0f;
                const uint32_t ls0 = v0 ? (1u + 2u * ((blk0[106 + (b >> 1)] >> (4 * (b & 1))) & 0x0Fu)) : 0u;
                const uint32_t ls1 = v1 ? (1u + 2u * ((blk1[106 + (b >> 1)] >> (4 * (b & 1))) & 0x0Fu)) : 0u;
                const float dw0 = d0_all * (float) ls0;
                const float dw1 = d1_all * (float) ls1;
                const uint32_t qh0 = v0 ? (uint32_t) blk0[66 + b] : 0u;
                const uint32_t qh1 = v1 ? (uint32_t) blk1[66 + b] : 0u;
                const int p_lo = tig >> 1, s_sh = 4 * (tig & 1);
                const uint32_t a0 = v0 ? apply_sign_nib4(s_grid[blk0[2 + 8 * b + tig] | (((qh0 >> tig) & 1u) << 8)],
                                                         blk0[74 + 4 * b + p_lo] >> s_sh) : 0u;
                const uint32_t a2 = v0 ? apply_sign_nib4(s_grid[blk0[2 + 8 * b + 4 + tig] | (((qh0 >> (4 + tig)) & 1u) << 8)],
                                                         blk0[74 + 4 * b + 2 + p_lo] >> s_sh) : 0u;
                const uint32_t a1 = v1 ? apply_sign_nib4(s_grid[blk1[2 + 8 * b + tig] | (((qh1 >> tig) & 1u) << 8)],
                                                         blk1[74 + 4 * b + p_lo] >> s_sh) : 0u;
                const uint32_t a3 = v1 ? apply_sign_nib4(s_grid[blk1[2 + 8 * b + 4 + tig] | (((qh1 >> (4 + tig)) & 1u) << 8)],
                                                         blk1[74 + 4 * b + 2 + p_lo] >> s_sh) : 0u;
#pragma unroll
                for (int nt = 0; nt < NTILES; ++nt) {
                    const int tg = nt * 8 + g;
                    const uint32_t b0 = *reinterpret_cast<const uint32_t*>(s_xq + (tg * 8 + b) * 32 + tig * 4);
                    const uint32_t b1 = *reinterpret_cast<const uint32_t*>(s_xq + (tg * 8 + b) * 32 + 16 + tig * 4);
                    int32_t d[4] = {0, 0, 0, 0};
                    mma_s8_m16n8k32(d, a0, a1, a2, a3, b0, b1);
                    const int t0 = nt * 8 + 2 * tig;
                    const int t1 = t0 + 1;
                    acc[nt][0] = fmaf(dw0 * s_dx[t0 * 8 + b], (float) d[0], acc[nt][0]);
                    acc[nt][1] = fmaf(dw0 * s_dx[t1 * 8 + b], (float) d[1], acc[nt][1]);
                    acc[nt][2] = fmaf(dw1 * s_dx[t0 * 8 + b], (float) d[2], acc[nt][2]);
                    acc[nt][3] = fmaf(dw1 * s_dx[t1 * 8 + b], (float) d[3], acc[nt][3]);
                }
            }
        }
        __syncthreads();
    }

    // Reduce the 8 warps' partial sums using s_w as scratch (8 * MAX_T * 16 floats <= 8 * 16 * 16 * 4 = 8 KB;
    // use a dedicated small 4 KB / 8 KB smem buffer).
    __shared__ float s_red[8][MAX_T][16];
#pragma unroll
    for (int nt = 0; nt < NTILES; ++nt) {
        const int t0 = nt * 8 + 2 * tig;
        const int t1 = t0 + 1;
        s_red[warp][t0][g] = acc[nt][0];
        s_red[warp][t1][g] = acc[nt][1];
        s_red[warp][t0][8 + g] = acc[nt][2];
        s_red[warp][t1][8 + g] = acc[nt][3];
    }
    __syncthreads();

    for (int idx = tid; idx < T * 16; idx += 256) {
        const int tk = idx >> 4;
        const int lr = idx & 15;
        const int row = r_base + lr;
        if (row < n_out) {
            float sum = 0.0f;
#pragma unroll
            for (int w = 0; w < 8; ++w) sum += s_red[w][tk][lr];
            y[(size_t) tk * n_out + row] = sum;
        }
    }
#else
    (void) weights; (void) xq; (void) y; (void) n_in; (void) n_out; (void) T;
#endif
}

// ---- Decode / Verify Kernel (legacy multi-warp, unused when ksplit runs) ----
template <int GTYPE, int NTILES, int WARPS = 2>
__global__ void __launch_bounds__(WARPS * 32) dense_i8_tc_decode_kernel(
    const uint8_t* __restrict__ weights, const Q81Block* __restrict__ xq, float* __restrict__ y,
    int n_in, int n_out, int T) {
#if STRATA_DENSE_I8_SM80
    constexpr int MAX_T = NTILES * 8;
    constexpr int NTHREADS = WARPS * 32;
    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int tig = lane & 3;

    const int r_base = (int) blockIdx.x * (WARPS * 16) + warp * 16;
    const int r0 = r_base + g;
    const int r1 = r_base + 8 + g;
    const bool v0 = r0 < n_out;
    const bool v1 = r1 < n_out;

    const int nb32 = n_in >> 5;
    const size_t rbytes = row_bytes_of(GTYPE, n_in);

    __shared__ alignas(16) int8_t s_xq[MAX_T * 256];
    __shared__ float s_dx[MAX_T * 8];
    __shared__ float s_xs[MAX_T * 8];
    __shared__ alignas(16) uint32_t s_w[WARPS][16][chunk_u32_of<GTYPE>()];

    float acc[NTILES][4];
#pragma unroll
    for (int nt = 0; nt < NTILES; ++nt) {
        acc[nt][0] = 0.0f; acc[nt][1] = 0.0f; acc[nt][2] = 0.0f; acc[nt][3] = 0.0f;
    }

    for (int k_blk0 = 0; k_blk0 < nb32; k_blk0 += 8) {
        const int nb_here = min(8, nb32 - k_blk0);
        for (int idx = tid; idx < MAX_T * 8; idx += NTHREADS) {
            const int t = idx >> 3;
            const int b = idx & 7;
            if (t < T && b < nb_here) {
                const Q81Block& blk = xq[(size_t) t * nb32 + k_blk0 + b];
                const float dx = __low2float(blk.ds);
                s_dx[idx] = dx;
                const uint32_t* src32 = reinterpret_cast<const uint32_t*>(blk.qs);
                const uint32_t x0 = src32[0], x1 = src32[1], x2 = src32[2], x3 = src32[3];
                const uint32_t x4 = src32[4], x5 = src32[5], x6 = src32[6], x7 = src32[7];
                if constexpr (GTYPE == kTypeQ4_K || GTYPE == kTypeQ5_K) {
                    int qsum = __dp4a(0x01010101, (int) x0, 0);
                    qsum = __dp4a(0x01010101, (int) x1, qsum);
                    qsum = __dp4a(0x01010101, (int) x2, qsum);
                    qsum = __dp4a(0x01010101, (int) x3, qsum);
                    qsum = __dp4a(0x01010101, (int) x4, qsum);
                    qsum = __dp4a(0x01010101, (int) x5, qsum);
                    qsum = __dp4a(0x01010101, (int) x6, qsum);
                    qsum = __dp4a(0x01010101, (int) x7, qsum);
                    s_xs[idx] = dx * (float) qsum;
                }
                uint4* dst4 = reinterpret_cast<uint4*>(s_xq + idx * 32);
                dst4[0] = make_uint4(x0, x1, x2, x3);
                dst4[1] = make_uint4(x4, x5, x6, x7);
            } else {
                s_dx[idx] = 0.0f;
                if constexpr (GTYPE == kTypeQ4_K || GTYPE == kTypeQ5_K) s_xs[idx] = 0.0f;
                uint4* dst4 = reinterpret_cast<uint4*>(s_xq + idx * 32);
                dst4[0] = make_uint4(0u, 0u, 0u, 0u);
                dst4[1] = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        stage_dense_rows16<GTYPE>(weights, r_base, n_out, rbytes, k_blk0, nb_here, lane, s_w[warp]);
        __syncthreads();

        if (r_base < n_out) {
            eval_kchunk_tc_smem<GTYPE, NTILES>(s_w[warp], v0, v1, nb_here, s_xq, s_dx, s_xs, g, tig, acc);
        }
        __syncthreads();
    }

    if (v0) {
#pragma unroll
        for (int nt = 0; nt < NTILES; ++nt) {
            const int t0 = nt * 8 + 2 * tig;
            const int t1 = t0 + 1;
            if (t0 < T) y[(size_t) t0 * n_out + r0] = acc[nt][0];
            if (t1 < T) y[(size_t) t1 * n_out + r0] = acc[nt][1];
        }
    }
    if (v1) {
#pragma unroll
        for (int nt = 0; nt < NTILES; ++nt) {
            const int t0 = nt * 8 + 2 * tig;
            const int t1 = t0 + 1;
            if (t0 < T) y[(size_t) t0 * n_out + r1] = acc[nt][2];
            if (t1 < T) y[(size_t) t1 * n_out + r1] = acc[nt][3];
        }
    }
#else
    (void) weights; (void) xq; (void) y; (void) n_in; (void) n_out; (void) T;
#endif
}

#ifdef STRATA_RTX30_CUDA
// ---- Fast Ampere+ (sm_80+) Block-32 Q8_0 x Q8_1 Prefill Kernel: BM=128, BN=64, BK=64 ----
// Coalesced 8-thread-per-row Q8_0 & Q8_1 SMEM staging + ldmatrix.m8n8.x4 + MAGIC-biased mma.m16n8k32
// (0-ULP bit-exact I2F) + 100% coalesced 2-pass SMEM epilogue. Keeps exact block-32 Q8_0 x Q8_1 math!
// mma.m16n8k32 needs sm_80: the sm_70 / sm_75 code of the release arch lists holds a trap in its place (the launcher below only runs on sm_80+).
#if STRATA_DENSE_I8_SM80
__device__ __forceinline__ void ldsm4_q8pf(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
                 : "r"((unsigned) __cvta_generic_to_shared(p)));
}

__device__ __forceinline__ void mma_s8_m16n8k32_magic(int32_t (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2,
                                                      uint32_t a3, uint32_t b0, uint32_t b1) {
    constexpr int32_t kMagic = 0x4B400000;
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};\n"
                 : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(kMagic));
}

__device__ __forceinline__ float magic_dotf(int32_t d) { return __int_as_float(d) - 12582912.0f; }
#endif  // STRATA_DENSE_I8_SM80: the kernel itself is always defined (the launcher names it on every arch), a trap where it cannot run
#if !defined(__HIPCC__)   // no HIP twin: the launcher below is CUDA-only

__global__ void __launch_bounds__(256) dense_q8_0_tc_prefill_sm80_kernel(
    const uint8_t* __restrict__ weights, const Q81Block* __restrict__ xq, float* __restrict__ y,
    int64_t T, int64_t N, int64_t K, int64_t ldy, float beta) {
#if !STRATA_DENSE_I8_SM80 || (defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800)
    __trap();   // mma.m16n8k32 needs sm_80 (never launched below it)
#else
    constexpr int BM = 128;
    constexpr int BN = 64;
    constexpr int LD_Q = 80;     // 64 int8 + 16B bank-conflict padding (16B aligned)
    constexpr int LD_EP = 132;   // 128 floats + 4 floats padding (bank-conflict-free)

    __shared__ union {
        struct {
            alignas(16) int8_t wq[BM][LD_Q];    // 10,240 B
            alignas(16) int8_t xq[BN][LD_Q];    //  5,120 B
            float dw[BM][2];                    //  1,024 B
            float dx[BN][2];                    //    512 B
        } st;
        float ep[32][LD_EP];                    // 16,896 B (exact union match!)
    } smem;

    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int wm = warp >> 1;   // 0..3 -> 32 rows/warp
    const int wn = warp & 1;    // 0..1 -> 32 tokens/warp
    const int g = lane >> 2;    // 0..7
    const int tig = lane & 3;   // 0..3

    const int n0 = (int) blockIdx.x * BN;
    if (n0 >= T) return;

    const int nb32 = (int) (K >> 5);
    const size_t rbytes = (size_t) nb32 * 34u;
    const int sub = tid & 7;      // 0..7 -> 8 threads per row (2 blocks x 4 chunks of 8B)
    const int rstep = tid >> 3;   // 0..31
    const int sb_idx = sub >> 2;  // 0 or 1
    const int c8 = (sub & 3) * 8;

    // Precompute ldmatrix per-lane shared offsets for this warp (constant across K loop!)
    const int a_row_off = ((lane >> 3) & 1) * 8 + (lane & 7);
    const int a_col_off = (lane >> 4) * 16;
    const int b_row_off = ((lane >> 4) & 1) * 8 + (lane & 7);
    const int b_col_off = ((lane >> 3) & 1) * 16;

    for (int m0 = (int) blockIdx.y * BM; m0 < N; m0 += (int) gridDim.y * BM) {
        float acc[2][4][4];
#pragma unroll
        for (int mi = 0; mi < 2; ++mi)
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                acc[mi][nt][0] = 0.0f; acc[mi][nt][1] = 0.0f;
                acc[mi][nt][2] = 0.0f; acc[mi][nt][3] = 0.0f;
            }

        for (int kb = 0; kb < nb32; kb += 2) {
            // 1. Coalesced load of 128 rows x 2 Q8_0 blocks (68 contiguous bytes/row!)
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int r = i * 32 + rstep;
                const int gr = m0 + r;
                if (gr < N) {
                    const uint8_t* blk = weights + (size_t) gr * rbytes + (size_t) (kb + sb_idx) * 34u;
                    const uint16_t* p16 = reinterpret_cast<const uint16_t*>(blk + 2 + c8);
                    const uint32_t u0 = (uint32_t) __ldg(p16) | ((uint32_t) __ldg(p16 + 1) << 16);
                    const uint32_t u1 = (uint32_t) __ldg(p16 + 2) | ((uint32_t) __ldg(p16 + 3) << 16);
                    *reinterpret_cast<uint2*>(&smem.st.wq[r][sb_idx * 32 + c8]) = make_uint2(u0, u1);
                    if ((sub & 3) == 0) {
                        const uint16_t dh = __ldg(reinterpret_cast<const uint16_t*>(blk));
                        smem.st.dw[r][sb_idx] = __half2float(__ushort_as_half(dh));
                    }
                } else {
                    *reinterpret_cast<uint2*>(&smem.st.wq[r][sb_idx * 32 + c8]) = make_uint2(0u, 0u);
                    if ((sub & 3) == 0) smem.st.dw[r][sb_idx] = 0.0f;
                }
            }
            // 2. Coalesced load of 64 tokens x 2 Q8_1 blocks (72 contiguous bytes/token!)
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                const int tl = i * 32 + rstep;
                const int gt = n0 + tl;
                if (gt < T) {
                    const Q81Block& xb = xq[(size_t) gt * (size_t) nb32 + (size_t) (kb + sb_idx)];
                    const uint32_t* q32 = reinterpret_cast<const uint32_t*>(xb.qs + c8);
                    *reinterpret_cast<uint2*>(&smem.st.xq[tl][sb_idx * 32 + c8]) = make_uint2(__ldg(q32), __ldg(q32 + 1));
                    if ((sub & 3) == 0) smem.st.dx[tl][sb_idx] = __low2float(xb.ds);
                } else {
                    *reinterpret_cast<uint2*>(&smem.st.xq[tl][sb_idx * 32 + c8]) = make_uint2(0u, 0u);
                    if ((sub & 3) == 0) smem.st.dx[tl][sb_idx] = 0.0f;
                }
            }
            __syncthreads();

            // 3. Tensor Core compute for both 32-element blocks b = 0, 1
#pragma unroll
            for (int b = 0; b < 2; ++b) {
                uint32_t a0[4], a1[4], b0[4], b1[4];
                const int col_b = b * 32;
                ldsm4_q8pf(a0[0], a0[1], a0[2], a0[3], &smem.st.wq[wm * 32 + a_row_off][col_b + a_col_off]);
                ldsm4_q8pf(a1[0], a1[1], a1[2], a1[3], &smem.st.wq[wm * 32 + 16 + a_row_off][col_b + a_col_off]);
                ldsm4_q8pf(b0[0], b0[1], b0[2], b0[3], &smem.st.xq[wn * 32 + b_row_off][col_b + b_col_off]);
                ldsm4_q8pf(b1[0], b1[1], b1[2], b1[3], &smem.st.xq[wn * 32 + 16 + b_row_off][col_b + b_col_off]);

                const float dw0a = smem.st.dw[wm * 32 + g][b];
                const float dw0b = smem.st.dw[wm * 32 + g + 8][b];
                const float dw1a = smem.st.dw[wm * 32 + 16 + g][b];
                const float dw1b = smem.st.dw[wm * 32 + 24 + g][b];

                const uint32_t bv[4][2] = {{b0[0], b0[1]}, {b0[2], b0[3]}, {b1[0], b1[1]}, {b1[2], b1[3]}};
#pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    const int ta = wn * 32 + nt * 8 + 2 * tig;
                    const float dxa = smem.st.dx[ta][b];
                    const float dxb = smem.st.dx[ta + 1][b];
                    int32_t d[4];
                    mma_s8_m16n8k32_magic(d, a0[0], a0[1], a0[2], a0[3], bv[nt][0], bv[nt][1]);
                    acc[0][nt][0] = fmaf(dw0a * dxa, magic_dotf(d[0]), acc[0][nt][0]);
                    acc[0][nt][1] = fmaf(dw0a * dxb, magic_dotf(d[1]), acc[0][nt][1]);
                    acc[0][nt][2] = fmaf(dw0b * dxa, magic_dotf(d[2]), acc[0][nt][2]);
                    acc[0][nt][3] = fmaf(dw0b * dxb, magic_dotf(d[3]), acc[0][nt][3]);

                    mma_s8_m16n8k32_magic(d, a1[0], a1[1], a1[2], a1[3], bv[nt][0], bv[nt][1]);
                    acc[1][nt][0] = fmaf(dw1a * dxa, magic_dotf(d[0]), acc[1][nt][0]);
                    acc[1][nt][1] = fmaf(dw1a * dxb, magic_dotf(d[1]), acc[1][nt][1]);
                    acc[1][nt][2] = fmaf(dw1b * dxa, magic_dotf(d[2]), acc[1][nt][2]);
                    acc[1][nt][3] = fmaf(dw1b * dxb, magic_dotf(d[3]), acc[1][nt][3]);
                }
            }
            __syncthreads();
        }

        // 4. 100% Coalesced 2-pass SMEM epilogue (32 tokens x 128 rows per pass -> float4 stores along row axis!)
#pragma unroll
        for (int pass = 0; pass < 2; ++pass) {
            if (wn == pass) {
#pragma unroll
                for (int mi = 0; mi < 2; ++mi) {
                    const int r_a = wm * 32 + mi * 16 + g;
                    const int r_b = r_a + 8;
#pragma unroll
                    for (int nt = 0; nt < 4; ++nt) {
                        const int t_a = nt * 8 + 2 * tig;
                        smem.ep[t_a][r_a]     = acc[mi][nt][0];
                        smem.ep[t_a + 1][r_a] = acc[mi][nt][1];
                        smem.ep[t_a][r_b]     = acc[mi][nt][2];
                        smem.ep[t_a + 1][r_b] = acc[mi][nt][3];
                    }
                }
            }
            __syncthreads();
            const int t_base = n0 + pass * 32;
            const bool aligned4 = (((m0 & 3) == 0) && ((ldy & 3) == 0));
            for (int idx = tid; idx < 32 * 32; idx += 256) {
                const int tl = idx >> 5;       // 0..31
                const int r4 = (idx & 31) * 4; // 0, 4, ..., 124
                const int gt = t_base + tl;
                const int gr = m0 + r4;
                if (gt < T && gr < N) {
                    if (aligned4 && gr + 3 < N) {
                        float4 v = *reinterpret_cast<const float4*>(&smem.ep[tl][r4]);
                        float* dp = y + (size_t) gt * (size_t) ldy + (size_t) gr;
                        if (beta != 0.0f) {
                            const float4 prev = *reinterpret_cast<const float4*>(dp);
                            v.x = fmaf(beta, prev.x, v.x);
                            v.y = fmaf(beta, prev.y, v.y);
                            v.z = fmaf(beta, prev.z, v.z);
                            v.w = fmaf(beta, prev.w, v.w);
                        }
                        *reinterpret_cast<float4*>(dp) = v;
                    } else {
                        for (int j = 0; j < 4 && gr + j < N; ++j) {
                            const float v = smem.ep[tl][r4 + j];
                            float* dp = y + (size_t) gt * (size_t) ldy + (size_t) (gr + j);
                            *dp = (beta == 0.0f) ? v : fmaf(beta, *dp, v);
                        }
                    }
                }
            }
            __syncthreads();
        }
    }
#endif  // __CUDA_ARCH__ < 800
}
#endif  // !__HIPCC__

#endif  // STRATA_RTX30_CUDA
// ---- Prompt Prefill Kernel: 8 warps (256 threads) = 64 output rows x 64 tokens per CTA ----
// Grid: (ceil(T / 64), min(65535, ceil(N / 64))). Token axis T sits on gridDim.x (2^31 - 1 limit).
template <int GTYPE>
__global__ void __launch_bounds__(256) dense_i8_tc_prefill_kernel(
    const uint8_t* __restrict__ weights, const Q81Block* __restrict__ xq, float* __restrict__ y,
    int64_t T, int64_t N, int64_t K, int64_t ldy, float beta) {
#if STRATA_DENSE_I8_SM80
    constexpr int BM = 64;
    constexpr int BN = 64;
    constexpr int NTILES_W = 4;  // 32 tokens per warp
    constexpr int kXsMul = (GTYPE == kTypeQ2_K) ? 2 : 1;
    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int wm = warp >> 1;    // 0..3
    const int wn = warp & 1;     // 0..1
    const int g = lane >> 2;
    const int tig = lane & 3;

    const int n0 = (int) blockIdx.x * BN;
    if (n0 >= T) return;

    const int nb32 = (int) (K >> 5);
    const size_t rbytes = row_bytes_of(GTYPE, (int) K);

    __shared__ alignas(16) int8_t s_xq[BN * 256];
    __shared__ float s_dx[BN * 8];
    __shared__ float s_xs[BN * 8 * kXsMul];
    __shared__ alignas(16) uint32_t s_grid[grid_u32_of<GTYPE>()];
    stage_type_grid<GTYPE>(s_grid, tid, 256);

    const int tok_base = wn * 32;
    const int8_t* my_xq = s_xq + tok_base * 256;
    const float* my_dx = s_dx + tok_base * 8;
    const float* my_xs = s_xs + tok_base * 8 * kXsMul;

    for (int m0 = (int) blockIdx.y * BM; m0 < N; m0 += (int) gridDim.y * BM) {
        const int r0 = m0 + wm * 16 + g;
        const int r1 = r0 + 8;
        const bool v0 = r0 < N;
        const bool v1 = r1 < N;

        const uint8_t* w0 = weights + (size_t) (v0 ? r0 : 0) * rbytes;
        const uint8_t* w1 = weights + (size_t) (v1 ? r1 : 0) * rbytes;

        float acc[NTILES_W][4];
#pragma unroll
        for (int nt = 0; nt < NTILES_W; ++nt) {
            acc[nt][0] = 0.0f; acc[nt][1] = 0.0f; acc[nt][2] = 0.0f; acc[nt][3] = 0.0f;
        }

        for (int k_blk0 = 0; k_blk0 < nb32; k_blk0 += 8) {
            const int nb_here = min(8, nb32 - k_blk0);
            // 256 threads load 64*8 = 512 Q81Blocks (2 blocks per thread) cooperatively.
            for (int idx = tid; idx < BN * 8; idx += 256) {
                const int t_loc = idx >> 3;
                const int b = idx & 7;
                const int t_glob = n0 + t_loc;
                if (t_glob < T && b < nb_here) {
                    const Q81Block& blk = xq[(size_t) t_glob * nb32 + k_blk0 + b];
                    const float dx = __low2float(blk.ds);
                    s_dx[idx] = dx;
                    const uint32_t* src32 = reinterpret_cast<const uint32_t*>(blk.qs);
                    const uint32_t w0u = src32[0], w1u = src32[1], w2u = src32[2], w3u = src32[3];
                    const uint32_t w4u = src32[4], w5u = src32[5], w6u = src32[6], w7u = src32[7];
                    if constexpr (GTYPE == kTypeQ4_K || GTYPE == kTypeQ5_K || GTYPE == kTypeQ2_K) {
                        int qsum0 = __dp4a(0x01010101, (int) w0u, 0);
                        qsum0 = __dp4a(0x01010101, (int) w1u, qsum0);
                        qsum0 = __dp4a(0x01010101, (int) w2u, qsum0);
                        qsum0 = __dp4a(0x01010101, (int) w3u, qsum0);
                        int qsum1 = __dp4a(0x01010101, (int) w4u, 0);
                        qsum1 = __dp4a(0x01010101, (int) w5u, qsum1);
                        qsum1 = __dp4a(0x01010101, (int) w6u, qsum1);
                        qsum1 = __dp4a(0x01010101, (int) w7u, qsum1);
                        if constexpr (GTYPE == kTypeQ2_K) {
                            s_xs[idx * 2 + 0] = dx * (float) qsum0;
                            s_xs[idx * 2 + 1] = dx * (float) qsum1;
                        } else {
                            s_xs[idx] = dx * (float) (qsum0 + qsum1);
                        }
                    }
                    uint4* dst4 = reinterpret_cast<uint4*>(s_xq + idx * 32);
                    dst4[0] = make_uint4(w0u, w1u, w2u, w3u);
                    dst4[1] = make_uint4(w4u, w5u, w6u, w7u);
                } else {
                    s_dx[idx] = 0.0f;
                    if constexpr (GTYPE == kTypeQ2_K) {
                        s_xs[idx * 2 + 0] = 0.0f;
                        s_xs[idx * 2 + 1] = 0.0f;
                    } else if constexpr (GTYPE == kTypeQ4_K || GTYPE == kTypeQ5_K) {
                        s_xs[idx] = 0.0f;
                    }
                    uint4* dst4 = reinterpret_cast<uint4*>(s_xq + idx * 32);
                    dst4[0] = make_uint4(0u, 0u, 0u, 0u);
                    dst4[1] = make_uint4(0u, 0u, 0u, 0u);
                }
            }
            __syncthreads();

            if ((m0 + wm * 16 < N) && (n0 + tok_base < T)) {
                eval_kchunk_tc<GTYPE, NTILES_W>(w0, w1, v0, v1, nb_here, k_blk0, my_xq, my_dx, my_xs, g, tig, acc, s_grid);
            }
            __syncthreads();
        }

        auto store = [&](int row, int tok, float val) {
            if (tok < T) {
                float* dst = y + (size_t) tok * (size_t) ldy + (size_t) row;
                *dst = (beta == 0.0f) ? val : fmaf(beta, *dst, val);
            }
        };
        if (v0) {
#pragma unroll
            for (int nt = 0; nt < NTILES_W; ++nt) {
                const int t0 = n0 + tok_base + nt * 8 + 2 * tig;
                store(r0, t0, acc[nt][0]);
                store(r0, t0 + 1, acc[nt][1]);
            }
        }
        if (v1) {
#pragma unroll
            for (int nt = 0; nt < NTILES_W; ++nt) {
                const int t0 = n0 + tok_base + nt * 8 + 2 * tig;
                store(r1, t0, acc[nt][2]);
                store(r1, t0 + 1, acc[nt][3]);
            }
        }
    }
#else
    (void) weights; (void) xq; (void) y; (void) T; (void) N; (void) K; (void) ldy; (void) beta;
#endif
}


// ---- Wide Decode Kernel (T = 9..32): BM = 32 (2 warps) or BM = 64 (4 warps), BN = NTILES*8 ----
// Reuses eval_kchunk_tc directly: 2x-4x less s_xq smem churn than ksplit (BM=16), ZERO k-split epilogue sync!
template <int GTYPE, int BM, int NTILES>
__global__ void __launch_bounds__((BM / 16) * 32) dense_i8_tc_decode_wide_kernel(
    const uint8_t* __restrict__ weights, const Q81Block* __restrict__ xq, float* __restrict__ y,
    int n_in, int n_out, int T) {
#if !defined(__HIPCC__) && (!defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800)
    constexpr int WARPS = BM / 16;
    constexpr int THREADS = WARPS * 32;
    constexpr int BN = NTILES * 8;
    constexpr int kXsMul = (GTYPE == kTypeQ2_K) ? 2 : 1;
    constexpr bool kNeedXs = (GTYPE == kTypeQ4_K || GTYPE == kTypeQ5_K || GTYPE == kTypeQ2_K);

    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int tig = lane & 3;

    const int m0 = (int) blockIdx.x * BM;
    const int r0 = m0 + warp * 16 + g;
    const int r1 = r0 + 8;
    const bool v0 = r0 < n_out;
    const bool v1 = r1 < n_out;

    const int nb32 = n_in >> 5;
    const int t_off = (int) blockIdx.y * BN;
    if (t_off >= T) return;
    xq += (size_t) t_off * (size_t) nb32;
    y += (size_t) t_off * (size_t) n_out;
    T = min(BN, T - t_off);
    const size_t rbytes = row_bytes_of(GTYPE, n_in);
    const uint8_t* w0 = weights + (size_t) (v0 ? r0 : 0) * rbytes;
    const uint8_t* w1 = weights + (size_t) (v1 ? r1 : 0) * rbytes;

    __shared__ alignas(16) int8_t s_xq[BN * 256];
    __shared__ float s_dx[BN * 8];
    __shared__ float s_xs[kNeedXs ? (BN * 8 * kXsMul) : 1];
    __shared__ alignas(16) uint32_t s_grid[grid_u32_of<GTYPE>()];
    stage_type_grid<GTYPE>(s_grid, tid, THREADS);

    float acc[NTILES][4];
#pragma unroll
    for (int nt = 0; nt < NTILES; ++nt) {
        acc[nt][0] = 0.0f; acc[nt][1] = 0.0f; acc[nt][2] = 0.0f; acc[nt][3] = 0.0f;
    }

    for (int k_blk0 = 0; k_blk0 < nb32; k_blk0 += 8) {
        const int nb_here = min(8, nb32 - k_blk0);
        for (int idx = tid; idx < BN * 8; idx += THREADS) {
            const int t_loc = idx >> 3;
            const int b = idx & 7;
            if (t_loc < T && b < nb_here) {
                const Q81Block& blk = xq[(size_t) t_loc * nb32 + k_blk0 + b];
                const float dx = __low2float(blk.ds);
                s_dx[idx] = dx;
                const uint32_t* src32 = reinterpret_cast<const uint32_t*>(blk.qs);
                const uint32_t x0 = src32[0], x1 = src32[1], x2 = src32[2], x3 = src32[3];
                const uint32_t x4 = src32[4], x5 = src32[5], x6 = src32[6], x7 = src32[7];
                if constexpr (kNeedXs) {
                    int qsum0 = __dp4a(0x01010101, (int) x0, 0);
                    qsum0 = __dp4a(0x01010101, (int) x1, qsum0);
                    qsum0 = __dp4a(0x01010101, (int) x2, qsum0);
                    qsum0 = __dp4a(0x01010101, (int) x3, qsum0);
                    int qsum1 = __dp4a(0x01010101, (int) x4, 0);
                    qsum1 = __dp4a(0x01010101, (int) x5, qsum1);
                    qsum1 = __dp4a(0x01010101, (int) x6, qsum1);
                    qsum1 = __dp4a(0x01010101, (int) x7, qsum1);
                    if constexpr (GTYPE == kTypeQ2_K) {
                        s_xs[idx * 2 + 0] = dx * (float) qsum0;
                        s_xs[idx * 2 + 1] = dx * (float) qsum1;
                    } else {
                        s_xs[idx] = dx * (float) (qsum0 + qsum1);
                    }
                }
                uint4* dst4 = reinterpret_cast<uint4*>(s_xq + idx * 32);
                dst4[0] = make_uint4(x0, x1, x2, x3);
                dst4[1] = make_uint4(x4, x5, x6, x7);
            } else {
                s_dx[idx] = 0.0f;
                if constexpr (GTYPE == kTypeQ2_K) {
                    s_xs[idx * 2 + 0] = 0.0f;
                    s_xs[idx * 2 + 1] = 0.0f;
                } else if constexpr (kNeedXs) {
                    s_xs[idx] = 0.0f;
                }
                uint4* dst4 = reinterpret_cast<uint4*>(s_xq + idx * 32);
                dst4[0] = make_uint4(0u, 0u, 0u, 0u);
                dst4[1] = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        __syncthreads();
        if (m0 + warp * 16 < n_out) {
            eval_kchunk_tc<GTYPE, NTILES>(w0, w1, v0, v1, nb_here, k_blk0, s_xq, s_dx, s_xs, g, tig, acc, s_grid);
        }
        __syncthreads();
    }

    if (v0) {
#pragma unroll
        for (int nt = 0; nt < NTILES; ++nt) {
            const int t0 = nt * 8 + 2 * tig;
            if (t0 < T) y[(size_t) t0 * (size_t) n_out + (size_t) r0] = acc[nt][0];
            if (t0 + 1 < T) y[(size_t) (t0 + 1) * (size_t) n_out + (size_t) r0] = acc[nt][1];
        }
    }
    if (v1) {
#pragma unroll
        for (int nt = 0; nt < NTILES; ++nt) {
            const int t0 = nt * 8 + 2 * tig;
            if (t0 < T) y[(size_t) t0 * (size_t) n_out + (size_t) r1] = acc[nt][2];
            if (t0 + 1 < T) y[(size_t) (t0 + 1) * (size_t) n_out + (size_t) r1] = acc[nt][3];
        }
    }
#else
    (void) weights; (void) xq; (void) y; (void) n_in; (void) n_out; (void) T;
#endif
}

int current_cc() {
#if defined(__HIPCC__)
    return 0;
#else
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0) { (void) cudaGetLastError(); return 0; }
    int mj = 0, mn = 0;
    if (cudaDeviceGetAttribute(&mj, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess ||
        cudaDeviceGetAttribute(&mn, cudaDevAttrComputeCapabilityMinor, dev) != cudaSuccess) {
        (void) cudaGetLastError();
        return 0;
    }
    return strata::cc_of(mj, mn);
#endif
}

#if !defined(__HIPCC__) && (STRATA_VERIFY_MAX_T > 32)
// Q8_0 wide decode (T=33..64): each 16-row weight tile is staged once per K=256 step via cp.async.cg.
// Activation blocks stay in global memory (L2-cached on >=32 MiB L2 GPUs); all 8 warps preserve the
// exact K-split FMA order. Reduction SMEM is reused one 8-token tile at a time (12,800 B total SMEM).
template <int NTILES>
__global__ void __launch_bounds__(256) dense_i8_tc_l2act_kernel(
        const uint8_t* __restrict__ weights, const Q81Block* __restrict__ xq, float* __restrict__ y,
        int n_in, int n_out, int T) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    constexpr int WB = 272, WSEG = 17;
    __shared__ alignas(16) uint8_t sw[2][16][WB];
    __shared__ float red[8][8][16];
    const int tid = (int) threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int g = lane >> 2, tig = lane & 3, rbase = (int) blockIdx.x * 16;
    const bool v0 = rbase + g < n_out, v1 = rbase + 8 + g < n_out;
    const int nb32 = n_in / 32, chunks = n_in / 256;
    const size_t rbytes = (size_t) nb32 * 34u;
    float acc[NTILES][4] = {};
    auto stage = [&](int chunk, int slot) {
        for (int i = tid; i < 16 * WSEG; i += 256) {
            const int row = i / WSEG, seg = i % WSEG;
            const bool valid = rbase + row < n_out;
            const uint8_t* src = weights + (size_t) (valid ? rbase + row : 0) * rbytes + (size_t) chunk * WB + seg * 16;
            const unsigned dst = (unsigned) __cvta_generic_to_shared(&sw[slot][row][seg * 16]);
            const int bytes = valid ? 16 : 0;
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" :: "r"(dst), "l"(src), "r"(bytes));
        }
        asm volatile("cp.async.commit_group;" ::: "memory");
    };
    stage(0, 0);
    for (int chunk = 0; chunk < chunks; ++chunk) {
        const int cur = chunk & 1;
        if (chunk + 1 < chunks) { stage(chunk + 1, cur ^ 1); asm volatile("cp.async.wait_group 1;" ::: "memory"); }
        else asm volatile("cp.async.wait_group 0;" ::: "memory");
        __syncthreads();
        const uint8_t* p0 = sw[cur][g] + warp * 34;
        const uint8_t* p1 = sw[cur][8 + g] + warp * 34;
        const float dw0 = v0 ? smem_ld_fp16_b2(p0) : 0.0f;
        const float dw1 = v1 ? smem_ld_fp16_b2(p1) : 0.0f;
        const uint32_t a0 = v0 ? smem_ld32_b2(p0 + 2 + tig * 4) : 0u;
        const uint32_t a2 = v0 ? smem_ld32_b2(p0 + 18 + tig * 4) : 0u;
        const uint32_t a1 = v1 ? smem_ld32_b2(p1 + 2 + tig * 4) : 0u;
        const uint32_t a3 = v1 ? smem_ld32_b2(p1 + 18 + tig * 4) : 0u;
#pragma unroll
        for (int nt = 0; nt < NTILES; ++nt) {
            const int tg = nt * 8 + g, t0 = nt * 8 + 2 * tig, t1 = t0 + 1;
            const int kb = chunk * 8 + warp;
            uint32_t b0 = 0u, b1 = 0u;
            if (tg < T) {
                const uint32_t* src = reinterpret_cast<const uint32_t*>(xq[(size_t) tg * nb32 + kb].qs);
                b0 = __ldg(src + tig); b1 = __ldg(src + 4 + tig);
            }
            int32_t d[4] = {0, 0, 0, 0};
            mma_s8_m16n8k32(d, a0, a1, a2, a3, b0, b1);
            const uint16_t dx0bits = t0 < T ? __ldg(reinterpret_cast<const uint16_t*>(&xq[(size_t) t0 * nb32 + kb].ds)) : 0u;
            const uint16_t dx1bits = t1 < T ? __ldg(reinterpret_cast<const uint16_t*>(&xq[(size_t) t1 * nb32 + kb].ds)) : 0u;
            const float dx0 = __half2float(__ushort_as_half(dx0bits)), dx1 = __half2float(__ushort_as_half(dx1bits));
            acc[nt][0] = fmaf(dw0 * dx0, (float) d[0], acc[nt][0]);
            acc[nt][1] = fmaf(dw0 * dx1, (float) d[1], acc[nt][1]);
            acc[nt][2] = fmaf(dw1 * dx0, (float) d[2], acc[nt][2]);
            acc[nt][3] = fmaf(dw1 * dx1, (float) d[3], acc[nt][3]);
        }
        __syncthreads();
    }
#pragma unroll
    for (int nt = 0; nt < NTILES; ++nt) {
        const int t0 = 2 * tig, t1 = t0 + 1;
        red[warp][t0][g] = acc[nt][0]; red[warp][t1][g] = acc[nt][1];
        red[warp][t0][8 + g] = acc[nt][2]; red[warp][t1][8 + g] = acc[nt][3];
        __syncthreads();
        if (tid < 128) {
            const int t = nt * 8 + tid / 16, row = rbase + tid % 16;
            if (t < T && row < n_out) {
                float sum = 0.0f;
#pragma unroll
                for (int w = 0; w < 8; ++w) sum += red[w][tid / 16][tid % 16];
                y[(size_t) t * n_out + row] = sum;
            }
        }
        __syncthreads();
    }
#else
    (void) weights; (void) xq; (void) y; (void) n_in; (void) n_out; (void) T;
#endif
}

static int current_l2_bytes_cached(int dev) {
    static std::atomic<int> l2_cache[64]{};
    int v = l2_cache[dev].load(std::memory_order_acquire);
    if (v == 0) {
        int l2 = 0;
        if (cudaDeviceGetAttribute(&l2, cudaDevAttrL2CacheSize, dev) != cudaSuccess || l2 <= 0) {
            (void) cudaGetLastError();
            v = -1;
        } else {
            v = l2;
        }
        l2_cache[dev].store(v, std::memory_order_release);
    }
    return v > 0 ? v : 0;
}

// Read dynamically so tests/A-B harnesses can toggle 0 / 1 / auto in one process.
static bool dense_i8_tc_l2act_ok(int type, const void* w, const void* xq, int n_in, int T) {
    const char* e = std::getenv("STRATA_DENSE_I8_TC_L2ACT");
    if (!e || !e[0]) return false;
    const bool is_force = (e[0] == '1' && !e[1]);
    const bool is_auto = (!is_force && std::strcmp(e, "auto") == 0);
    if (!is_force && !is_auto) return false;
    if (type != kTypeQ8_0 || T <= 32 || T > 64 || (n_in % 256) != 0 ||
        ((uintptr_t) w & 15u) != 0 || ((uintptr_t) xq & 3u) != 0 || current_cc() < 80)
        return false;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { (void) cudaGetLastError(); return false; }
    if (is_auto && current_l2_bytes_cached(dev) < (32 << 20)) return false;
    static std::atomic<int> ready[64]{};
    int v = ready[dev].load(std::memory_order_acquire);
    if (v == 0) {
        cudaFuncAttributes attr{};
        const bool ok = cudaFuncGetAttributes(&attr, dense_i8_tc_l2act_kernel<8>) == cudaSuccess &&
                        attr.ptxVersion >= 80 && attr.binaryVersion >= 80;
        if (!ok) (void) cudaGetLastError();
        v = ok ? 1 : -1;
        ready[dev].store(v, std::memory_order_release);
    }
    return v > 0;
}
#endif

}  // namespace

#if defined(__HIPCC__)
namespace r97_dense {

#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx1200__) || defined(__gfx1201__))
#define R97_DENSE_HAS_WMMA 1
using i8x8_t  = int __attribute__((ext_vector_type(2)));
using i32x8_t = int __attribute__((ext_vector_type(8)));
__device__ __forceinline__ i32x8_t wmma_s8(i8x8_t a, i8x8_t b, i32x8_t c) {
    return __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a, true, b, c, false);
}
#else
#define R97_DENSE_HAS_WMMA 0
#endif

constexpr int kMaxSplitK = 8;
constexpr int kMaxSplitOut = 2048;
constexpr int kMaxSplitT = 16;
constexpr int kSplitSlots = 8;
constexpr int kActPad = 264;  // 256B + 8B pad for low-conflict LDS reads

static float* g_split_part[64] = {};
static std::atomic<int> g_split_init[64]{};
static std::atomic<uintptr_t> g_split_stream_key[64][kSplitSlots]{};

static int split_slot_for_stream(int dev, cudaStream_t st) {
    const uintptr_t key = reinterpret_cast<uintptr_t>(st) + 1u;
    for (int i = 0; i < kSplitSlots; ++i) {
        uintptr_t cur = g_split_stream_key[dev][i].load(std::memory_order_acquire);
        if (cur == key) return i;
        if (cur == 0u) {
            uintptr_t expected = 0u;
            if (g_split_stream_key[dev][i].compare_exchange_strong(expected, key, std::memory_order_acq_rel)) {
                return i;
            }
            if (expected == key) return i;
        }
    }
    return -1;
}

static float* ensure_split_part(int dev, cudaStream_t st) {
    if (dev < 0 || dev >= 64) return nullptr;
    const size_t slot_floats = (size_t) kMaxSplitK * (size_t) kMaxSplitT * (size_t) kMaxSplitOut;
    int state = g_split_init[dev].load(std::memory_order_acquire);
    if (state == 1) {
        const int slot = split_slot_for_stream(dev, st);
        return slot >= 0 ? (g_split_part[dev] + (size_t) slot * slot_floats) : nullptr;
    }
    if (state == 2) return nullptr;
    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
    if (st != nullptr && cudaStreamIsCapturing(st, &cap) == cudaSuccess && cap != cudaStreamCaptureStatusNone)
        return nullptr;
    int exp = 0;
    if (!g_split_init[dev].compare_exchange_strong(exp, 3, std::memory_order_acq_rel)) {
        if (g_split_init[dev].load(std::memory_order_acquire) != 1) return nullptr;
        const int slot = split_slot_for_stream(dev, st);
        return slot >= 0 ? (g_split_part[dev] + (size_t) slot * slot_floats) : nullptr;
    }
    float* buf = nullptr;
    const size_t bytes = (size_t) kSplitSlots * slot_floats * sizeof(float);
    if (cudaMalloc(&buf, bytes) == cudaSuccess && buf != nullptr) {
        g_split_part[dev] = buf;
        g_split_init[dev].store(1, std::memory_order_release);
        const int slot = split_slot_for_stream(dev, st);
        return slot >= 0 ? (buf + (size_t) slot * slot_floats) : nullptr;
    }
    (void) cudaGetLastError();
    g_split_init[dev].store(2, std::memory_order_release);
    return nullptr;
}

__global__ void __launch_bounds__(256) reduce_split_k_kernel(
    const float* __restrict__ part, float* __restrict__ y, int n_out, int T, int split_k) {
    const int idx = (int) blockIdx.x * 256 + (int) threadIdx.x;
    const int tot = T * n_out;
    if (idx >= tot) return;
    const size_t stride = (size_t) tot;
    float sum = 0.0f;
#pragma unroll
    for (int ks = 0; ks < kMaxSplitK; ++ks) {
        if (ks < split_k) sum += part[(size_t) ks * stride + idx];
    }
    y[idx] = sum;
}

template <int GTYPE>
__device__ __forceinline__ size_t row_bytes_of(int n_in) {
    if constexpr (GTYPE == kTypeQ8_0) return (size_t) (n_in / 32) * 34u;
    else if constexpr (GTYPE == kTypeQ4_K) return (size_t) (n_in / 256) * 144u;
    else if constexpr (GTYPE == kTypeQ5_K) return (size_t) (n_in / 256) * 176u;
    else if constexpr (GTYPE == kTypeQ6_K) return (size_t) (n_in / 256) * 210u;
    else if constexpr (GTYPE == kTypeIQ4_XS) return (size_t) (n_in / 256) * 136u;
    else return 0u;
}

// gfx1201 Wave32 16x16x16 INT8 WMMA single-pass dense verify kernel (T = 1..16).
// 4 waves/CTA = 64 output rows x <=16 tokens per CTA; LDS = 5.25 KB; ~60 VGPRs, 0 spills.
__device__ __forceinline__ uint2 ld64_u(const uint8_t* p) {
    uint2 v;
    __builtin_memcpy(&v, p, 8);
    return v;
}
__device__ __forceinline__ uint32_t ld32_u(const uint8_t* p) {
    uint32_t v;
    __builtin_memcpy(&v, p, 4);
    return v;
}

template <int GTYPE, int WAVES>
__global__ void __launch_bounds__(WAVES * 32) dense_i8_wmma_r97_kernel(
    const uint8_t* __restrict__ weights, const Q81Block* __restrict__ xq,
    float* __restrict__ out, int n_in, int n_out, int T, int split_k) {
#if R97_DENSE_HAS_WMMA
    __shared__ __align__(8) int8_t s_xq[16][kActPad];
    __shared__ float s_xd[16][8];
    __shared__ float s_xs[16][8];

    const int tid  = (int) threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int l16  = lane & 15;
    const int hi   = lane >> 4;

    const int row_cta = (int) blockIdx.x * (WAVES * 16);
    const int ks      = (int) blockIdx.y;
    const int row_w   = row_cta + wave * 16;
    const int r_my    = row_w + l16;
    const bool r_ok   = (r_my < n_out);

    const int nb32   = n_in >> 5;
    const int nchunks = (nb32 + 7) >> 3;
    const int c_per  = (nchunks + split_k - 1) / split_k;
    const int c0     = ks * c_per;
    const int c1     = min(nchunks, c0 + c_per);

    for (int i = tid; i < 16 * 32; i += WAVES * 32) {
        const int tk = i >> 5;
        const int c8 = i & 31;
        if (tk >= T) {
            *reinterpret_cast<uint2*>(&s_xq[tk][c8 * 8]) = make_uint2(0u, 0u);
        }
    }
    for (int i = tid; i < 16 * 8; i += WAVES * 32) {
        const int tk = i >> 3;
        const int b  = i & 7;
        if (tk >= T) {
            s_xd[tk][b] = 0.0f;
            s_xs[tk][b] = 0.0f;
        }
    }

    const size_t rbytes = row_bytes_of<GTYPE>(n_in);
    const uint8_t* w_my = r_ok ? (weights + (size_t) r_my * rbytes) : nullptr;

    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    for (int ch = c0; ch < c1; ++ch) {
        const int kb0 = ch << 3;
        const int nb_here = min(8, nb32 - kb0);

        for (int idx = tid; idx < T * 8; idx += WAVES * 32) {
            const int tk = idx >> 3;
            const int b  = idx & 7;
            if (b < nb_here) {
                const Q81Block& xb = xq[(size_t) tk * nb32 + (size_t) (kb0 + b)];
                const float2 ds = __half22float2(xb.ds);
                s_xd[tk][b] = ds.x;
                const uint32_t* s32 = reinterpret_cast<const uint32_t*>(xb.qs);
                const uint32_t q0 = s32[0], q1 = s32[1], q2 = s32[2], q3 = s32[3];
                const uint32_t q4 = s32[4], q5 = s32[5], q6 = s32[6], q7 = s32[7];
                uint2* d2 = reinterpret_cast<uint2*>(&s_xq[tk][b * 32]);
                d2[0] = make_uint2(q0, q1);
                d2[1] = make_uint2(q2, q3);
                d2[2] = make_uint2(q4, q5);
                d2[3] = make_uint2(q6, q7);
                if constexpr (GTYPE == kTypeQ4_K || GTYPE == kTypeQ5_K) {
                    // Exact integer sum(qs[0..31]) * ds.x matches native_mmvq.cu q4/q5_q8_dot_impl bit-for-bit!
                    int qsum = 0;
                    qsum = __builtin_amdgcn_sudot4(true, 0x01010101, true, (int) q0, qsum, false);
                    qsum = __builtin_amdgcn_sudot4(true, 0x01010101, true, (int) q1, qsum, false);
                    qsum = __builtin_amdgcn_sudot4(true, 0x01010101, true, (int) q2, qsum, false);
                    qsum = __builtin_amdgcn_sudot4(true, 0x01010101, true, (int) q3, qsum, false);
                    qsum = __builtin_amdgcn_sudot4(true, 0x01010101, true, (int) q4, qsum, false);
                    qsum = __builtin_amdgcn_sudot4(true, 0x01010101, true, (int) q5, qsum, false);
                    qsum = __builtin_amdgcn_sudot4(true, 0x01010101, true, (int) q6, qsum, false);
                    qsum = __builtin_amdgcn_sudot4(true, 0x01010101, true, (int) q7, qsum, false);
                    s_xs[tk][b] = ds.x * (float) qsum;
                } else {
                    s_xs[tk][b] = ds.y;
                }
            } else {
                s_xd[tk][b] = 0.0f;
                s_xs[tk][b] = 0.0f;
                uint2* d2 = reinterpret_cast<uint2*>(&s_xq[tk][b * 32]);
                d2[0] = make_uint2(0u, 0u);
                d2[1] = make_uint2(0u, 0u);
                d2[2] = make_uint2(0u, 0u);
                d2[3] = make_uint2(0u, 0u);
            }
        }
        __syncthreads();

        if constexpr (GTYPE == kTypeQ8_0) {
#pragma unroll 1
            for (int b = 0; b < nb_here; ++b) {
                const uint8_t* blk = r_ok ? (w_my + (size_t) (kb0 + b) * 34u) : nullptr;
                const float dw_my = r_ok ? ld_fp16_b2(blk) : 0.0f;
                const uint2 a0 = r_ok ? ld64_u(blk + 2 + hi * 8) : make_uint2(0u, 0u);
                const uint2 a1 = r_ok ? ld64_u(blk + 18 + hi * 8) : make_uint2(0u, 0u);
                const int2 bv0 = *reinterpret_cast<const int2*>(&s_xq[l16][b * 32 + hi * 8]);
                const int2 bv1 = *reinterpret_cast<const int2*>(&s_xq[l16][b * 32 + 16 + hi * 8]);
                i32x8_t dot = {0, 0, 0, 0, 0, 0, 0, 0};
                dot = wmma_s8(i8x8_t{(int) a0.x, (int) a0.y}, i8x8_t{bv0.x, bv0.y}, dot);
                dot = wmma_s8(i8x8_t{(int) a1.x, (int) a1.y}, i8x8_t{bv1.x, bv1.y}, dot);
                const float dx = s_xd[l16][b];
#pragma unroll
                for (int k = 0; k < 8; ++k) {
                    const float dw = __shfl_sync(0xFFFFFFFFu, dw_my, hi * 8 + k);
                    acc[k] = fmaf(dw * dx, (float) dot[k], acc[k]);
                }
            }
        } else if constexpr (GTYPE == kTypeQ4_K) {
            const uint8_t* blk = r_ok ? (w_my + (size_t) ch * 144u) : nullptr;
            const half2 dm = r_ok ? *reinterpret_cast<const half2*>(blk) : __floats2half2_rn(0.0f, 0.0f);
            const float d_all = __low2float(dm), m_all = __high2float(dm);
            const uint8_t* sc_p = blk + 4;
            const uint8_t* qs_p = blk + 16;
#pragma unroll 1
            for (int j = 0; j < 4; ++j) {
                const uint2 r0 = r_ok ? ld64_u(qs_p + 32 * j + hi * 8) : make_uint2(0u, 0u);
                const uint2 r1 = r_ok ? ld64_u(qs_p + 32 * j + 16 + hi * 8) : make_uint2(0u, 0u);
#pragma unroll
                for (int hn = 0; hn < 2; ++hn) {
                    const int b = 2 * j + hn;
                    float sc = 0.0f, mn = 0.0f;
                    if (r_ok) decode_k4_scale_min(sc_p, b, sc, mn);
                    const float ds_my = d_all * sc, ms_my = m_all * mn;
                    const uint32_t a00 = (hn == 0) ? (r0.x & 0x0F0F0F0Fu) : ((r0.x >> 4) & 0x0F0F0F0Fu);
                    const uint32_t a01 = (hn == 0) ? (r0.y & 0x0F0F0F0Fu) : ((r0.y >> 4) & 0x0F0F0F0Fu);
                    const uint32_t a10 = (hn == 0) ? (r1.x & 0x0F0F0F0Fu) : ((r1.x >> 4) & 0x0F0F0F0Fu);
                    const uint32_t a11 = (hn == 0) ? (r1.y & 0x0F0F0F0Fu) : ((r1.y >> 4) & 0x0F0F0F0Fu);
                    const int2 bv0 = *reinterpret_cast<const int2*>(&s_xq[l16][b * 32 + hi * 8]);
                    const int2 bv1 = *reinterpret_cast<const int2*>(&s_xq[l16][b * 32 + 16 + hi * 8]);
                    i32x8_t dot = {0, 0, 0, 0, 0, 0, 0, 0};
                    dot = wmma_s8(i8x8_t{(int) a00, (int) a01}, i8x8_t{bv0.x, bv0.y}, dot);
                    dot = wmma_s8(i8x8_t{(int) a10, (int) a11}, i8x8_t{bv1.x, bv1.y}, dot);
                    const float dx = s_xd[l16][b], sx = s_xs[l16][b];
#pragma unroll
                    for (int k = 0; k < 8; ++k) {
                        const float ds = __shfl_sync(0xFFFFFFFFu, ds_my, hi * 8 + k);
                        const float ms = __shfl_sync(0xFFFFFFFFu, ms_my, hi * 8 + k);
                        acc[k] = fmaf(ds * dx, (float) dot[k], fmaf(-ms, sx, acc[k]));
                    }
                }
            }
        } else if constexpr (GTYPE == kTypeQ5_K) {
            const uint8_t* blk = r_ok ? (w_my + (size_t) ch * 176u) : nullptr;
            const half2 dm = r_ok ? *reinterpret_cast<const half2*>(blk) : __floats2half2_rn(0.0f, 0.0f);
            const float d_all = __low2float(dm), m_all = __high2float(dm);
            const uint8_t* sc_p = blk + 4;
            const uint2 qh0 = r_ok ? ld64_u(blk + 16 + hi * 8) : make_uint2(0u, 0u);
            const uint2 qh1 = r_ok ? ld64_u(blk + 32 + hi * 8) : make_uint2(0u, 0u);
            const uint8_t* qs_p = blk + 48;
#pragma unroll 1
            for (int j = 0; j < 4; ++j) {
                const uint2 r0 = r_ok ? ld64_u(qs_p + 32 * j + hi * 8) : make_uint2(0u, 0u);
                const uint2 r1 = r_ok ? ld64_u(qs_p + 32 * j + 16 + hi * 8) : make_uint2(0u, 0u);
#pragma unroll
                for (int hn = 0; hn < 2; ++hn) {
                    const int b = 2 * j + hn;
                    float sc = 0.0f, mn = 0.0f;
                    if (r_ok) decode_k4_scale_min(sc_p, b, sc, mn);
                    const float ds_my = d_all * sc, ms_my = m_all * mn;
                    const uint32_t a00 = ((hn == 0) ? (r0.x & 0x0F0F0F0Fu) : ((r0.x >> 4) & 0x0F0F0F0Fu)) | (((qh0.x >> b) & 0x01010101u) << 4);
                    const uint32_t a01 = ((hn == 0) ? (r0.y & 0x0F0F0F0Fu) : ((r0.y >> 4) & 0x0F0F0F0Fu)) | (((qh0.y >> b) & 0x01010101u) << 4);
                    const uint32_t a10 = ((hn == 0) ? (r1.x & 0x0F0F0F0Fu) : ((r1.x >> 4) & 0x0F0F0F0Fu)) | (((qh1.x >> b) & 0x01010101u) << 4);
                    const uint32_t a11 = ((hn == 0) ? (r1.y & 0x0F0F0F0Fu) : ((r1.y >> 4) & 0x0F0F0F0Fu)) | (((qh1.y >> b) & 0x01010101u) << 4);
                    const int2 bv0 = *reinterpret_cast<const int2*>(&s_xq[l16][b * 32 + hi * 8]);
                    const int2 bv1 = *reinterpret_cast<const int2*>(&s_xq[l16][b * 32 + 16 + hi * 8]);
                    i32x8_t dot = {0, 0, 0, 0, 0, 0, 0, 0};
                    dot = wmma_s8(i8x8_t{(int) a00, (int) a01}, i8x8_t{bv0.x, bv0.y}, dot);
                    dot = wmma_s8(i8x8_t{(int) a10, (int) a11}, i8x8_t{bv1.x, bv1.y}, dot);
                    const float dx = s_xd[l16][b], sx = s_xs[l16][b];
#pragma unroll
                    for (int k = 0; k < 8; ++k) {
                        const float ds = __shfl_sync(0xFFFFFFFFu, ds_my, hi * 8 + k);
                        const float ms = __shfl_sync(0xFFFFFFFFu, ms_my, hi * 8 + k);
                        acc[k] = fmaf(ds * dx, (float) dot[k], fmaf(-ms, sx, acc[k]));
                    }
                }
            }
        } else if constexpr (GTYPE == kTypeQ6_K) {
            const uint8_t* blk = r_ok ? (w_my + (size_t) ch * 210u) : nullptr;
            const float d_all = r_ok ? ld_fp16_b2(blk + 208) : 0.0f;
            const int8_t* sc_p = reinterpret_cast<const int8_t*>(blk + 192);
#pragma unroll 1
            for (int n = 0; n < 2; ++n) {
#pragma unroll 1
                for (int half16 = 0; half16 < 2; ++half16) {
                    const int l0 = half16 * 16;
                    const uint2 qh = r_ok ? ld64_u(blk + 128 + 32 * n + l0 + hi * 8) : make_uint2(0u, 0u);
                    const uint2 qa = r_ok ? ld64_u(blk + 64 * n + l0 + hi * 8) : make_uint2(0u, 0u);
                    const uint2 qb = r_ok ? ld64_u(blk + 64 * n + 32 + l0 + hi * 8) : make_uint2(0u, 0u);
#pragma unroll
                    for (int qid = 0; qid < 4; ++qid) {
                        const int sub = 8 * n + 2 * qid + half16;
                        const int b32 = sub >> 1;
                        const float dw_my = r_ok ? (d_all * (float) sc_p[sub]) : 0.0f;
                        const uint32_t s0 = (qid & 1) ? qb.x : qa.x;
                        const uint32_t s1 = (qid & 1) ? qb.y : qa.y;
                        const uint32_t lo0 = (qid < 2) ? (s0 & 0x0F0F0F0Fu) : ((s0 >> 4) & 0x0F0F0F0Fu);
                        const uint32_t lo1 = (qid < 2) ? (s1 & 0x0F0F0F0Fu) : ((s1 >> 4) & 0x0F0F0F0Fu);
                        const uint32_t u0 = lo0 | (((qh.x >> (2 * qid)) & 0x03030303u) << 4);
                        const uint32_t u1 = lo1 | (((qh.y >> (2 * qid)) & 0x03030303u) << 4);
                        const uint32_t a0 = ((u0 | 0x80808080u) - 0x20202020u) ^ 0x80808080u;
                        const uint32_t a1 = ((u1 | 0x80808080u) - 0x20202020u) ^ 0x80808080u;
                        const int2 bv = *reinterpret_cast<const int2*>(&s_xq[l16][b32 * 32 + half16 * 16 + hi * 8]);
                        i32x8_t dot = {0, 0, 0, 0, 0, 0, 0, 0};
                        dot = wmma_s8(i8x8_t{(int) a0, (int) a1}, i8x8_t{bv.x, bv.y}, dot);
                        const float dx = s_xd[l16][b32];
#pragma unroll
                        for (int k = 0; k < 8; ++k) {
                            const float dw = __shfl_sync(0xFFFFFFFFu, dw_my, hi * 8 + k);
                            acc[k] = fmaf(dw * dx, (float) dot[k], acc[k]);
                        }
                    }
                }
            }
        } else if constexpr (GTYPE == kTypeIQ4_XS) {
            const uint8_t* blk = r_ok ? (w_my + (size_t) ch * 136u) : nullptr;
            const float d_all = r_ok ? ld_fp16_b2(blk) : 0.0f;
            const uint16_t sh = r_ok ? *reinterpret_cast<const uint16_t*>(blk + 2) : (uint16_t) 0u;
            const uint32_t sl = r_ok ? ld32_u(blk + 4) : 0u;
#pragma unroll 1
            for (int b = 0; b < 8; ++b) {
                const int ls = (int) (((sl >> (4 * b)) & 0x0Fu) | (((sh >> (2 * b)) & 3u) << 4)) - 32;
                const float dw_my = r_ok ? (d_all * (float) ls) : 0.0f;
                const uint2 r = r_ok ? ld64_u(blk + 8 + b * 16 + hi * 8) : make_uint2(0u, 0u);
                const uint2 w0 = iq4nl_lut8(r.x);
                const uint2 w1 = iq4nl_lut8(r.y);
                const int2 bv0 = *reinterpret_cast<const int2*>(&s_xq[l16][b * 32 + hi * 8]);
                const int2 bv1 = *reinterpret_cast<const int2*>(&s_xq[l16][b * 32 + 16 + hi * 8]);
                i32x8_t dot = {0, 0, 0, 0, 0, 0, 0, 0};
                dot = wmma_s8(i8x8_t{(int) w0.x, (int) w1.x}, i8x8_t{bv0.x, bv0.y}, dot);
                dot = wmma_s8(i8x8_t{(int) w0.y, (int) w1.y}, i8x8_t{bv1.x, bv1.y}, dot);
                const float dx = s_xd[l16][b];
#pragma unroll
                for (int k = 0; k < 8; ++k) {
                    const float dw = __shfl_sync(0xFFFFFFFFu, dw_my, hi * 8 + k);
                    acc[k] = fmaf(dw * dx, (float) dot[k], acc[k]);
                }
            }
        }
        __syncthreads();
    }

    if (l16 < T) {
        float* dst_base = out + ((size_t) ks * (size_t) T + (size_t) l16) * (size_t) n_out + row_w + hi * 8;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            if (row_w + hi * 8 + k < n_out) dst_base[k] = acc[k];
        }
    }
#else
    (void) weights; (void) xq; (void) out; (void) n_in; (void) n_out; (void) T; (void) split_k;
#endif
}


// gfx1201 Wave32 Intra-CTA 4-way sub-block K-split INT8 WMMA kernel (T = 1..16).
// 4 waves (128 threads) share ONE 16-row tile (row0 = blockIdx.x * 16) and split each 256-elem chunk
// 4 ways across waves: 5.25 KB LDS (max occupancy!), 4x L0 cache-line sharing across all 4 waves,
// and 4x higher CTA/wave count for n_out <= 8192 (out-proj, z, qkv, q) with ZERO reduce_split_k for split_k=1!
template <int GTYPE>
__global__ void __launch_bounds__(128) dense_i8_wmma_ks4_r97_kernel(
    const uint8_t* __restrict__ weights, const Q81Block* __restrict__ xq,
    float* __restrict__ out, int n_in, int n_out, int T, int split_k) {
#if R97_DENSE_HAS_WMMA
    __shared__ union {
        struct {
            __align__(8) int8_t s_xq[16][kActPad];
            float s_xd[16][8];
            float s_xs[16][8];
        } x;
        float s_red[4][16][16];
    } u;

    const int tid  = (int) threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int l16  = lane & 15;
    const int hi   = lane >> 4;

    const int row0 = (int) blockIdx.x * 16;
    const int ks   = (int) blockIdx.y;
    const int r_my = row0 + l16;
    const bool r_ok = (r_my < n_out);

    const int nb32    = n_in >> 5;
    const int nchunks = (nb32 + 7) >> 3;
    const int c_per   = (nchunks + split_k - 1) / split_k;
    const int c0      = ks * c_per;
    const int c1      = min(nchunks, c0 + c_per);

    // Zero inactive token slots once
    for (int i = tid; i < 16 * 32; i += 128) {
        const int tk = i >> 5;
        if (tk >= T) *reinterpret_cast<uint2*>(&u.x.s_xq[tk][(i & 31) * 8]) = make_uint2(0u, 0u);
    }
    {
        const int tk = tid >> 3;
        const int b  = tid & 7;
        if (tk >= T) {
            u.x.s_xd[tk][b] = 0.0f;
            u.x.s_xs[tk][b] = 0.0f;
        }
    }

    const size_t rbytes = row_bytes_of<GTYPE>(n_in);
    const uint8_t* w_my = r_ok ? (weights + (size_t) r_my * rbytes) : nullptr;

    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    for (int ch = c0; ch < c1; ++ch) {
        const int kb0 = ch << 3;
        const int nb_here = min(8, nb32 - kb0);

        {
            const int tk = tid >> 3;
            const int b  = tid & 7;
            if (tk < T) {
                if (b < nb_here) {
                    const Q81Block& xb = xq[(size_t) tk * nb32 + (size_t) (kb0 + b)];
                    const float2 ds = __half22float2(xb.ds);
                    u.x.s_xd[tk][b] = ds.x;
                    const uint32_t* s32 = reinterpret_cast<const uint32_t*>(xb.qs);
                    const uint32_t q0 = s32[0], q1 = s32[1], q2 = s32[2], q3 = s32[3];
                    const uint32_t q4 = s32[4], q5 = s32[5], q6 = s32[6], q7 = s32[7];
                    uint2* d2 = reinterpret_cast<uint2*>(&u.x.s_xq[tk][b * 32]);
                    d2[0] = make_uint2(q0, q1);
                    d2[1] = make_uint2(q2, q3);
                    d2[2] = make_uint2(q4, q5);
                    d2[3] = make_uint2(q6, q7);
                    if constexpr (GTYPE == kTypeQ4_K || GTYPE == kTypeQ5_K) {
                        int qsum = 0;
                        qsum = __builtin_amdgcn_sudot4(true, 0x01010101, true, (int) q0, qsum, false);
                        qsum = __builtin_amdgcn_sudot4(true, 0x01010101, true, (int) q1, qsum, false);
                        qsum = __builtin_amdgcn_sudot4(true, 0x01010101, true, (int) q2, qsum, false);
                        qsum = __builtin_amdgcn_sudot4(true, 0x01010101, true, (int) q3, qsum, false);
                        qsum = __builtin_amdgcn_sudot4(true, 0x01010101, true, (int) q4, qsum, false);
                        qsum = __builtin_amdgcn_sudot4(true, 0x01010101, true, (int) q5, qsum, false);
                        qsum = __builtin_amdgcn_sudot4(true, 0x01010101, true, (int) q6, qsum, false);
                        qsum = __builtin_amdgcn_sudot4(true, 0x01010101, true, (int) q7, qsum, false);
                        u.x.s_xs[tk][b] = ds.x * (float) qsum;
                    } else {
                        u.x.s_xs[tk][b] = ds.y;
                    }
                } else {
                    u.x.s_xd[tk][b] = 0.0f;
                    u.x.s_xs[tk][b] = 0.0f;
                    uint2* d2 = reinterpret_cast<uint2*>(&u.x.s_xq[tk][b * 32]);
                    d2[0] = make_uint2(0u, 0u); d2[1] = make_uint2(0u, 0u);
                    d2[2] = make_uint2(0u, 0u); d2[3] = make_uint2(0u, 0u);
                }
            }
        }
        __syncthreads();

        if constexpr (GTYPE == kTypeQ8_0) {
#pragma unroll
            for (int bi = 0; bi < 2; ++bi) {
                const int b = wave * 2 + bi;
                if (b < nb_here) {
                    const uint8_t* blk = r_ok ? (w_my + (size_t) (kb0 + b) * 34u) : nullptr;
                    const float dw_my = r_ok ? ld_fp16_b2(blk) : 0.0f;
                    const uint2 a0 = r_ok ? ld64_u(blk + 2 + hi * 8) : make_uint2(0u, 0u);
                    const uint2 a1 = r_ok ? ld64_u(blk + 18 + hi * 8) : make_uint2(0u, 0u);
                    const int2 bv0 = *reinterpret_cast<const int2*>(&u.x.s_xq[l16][b * 32 + hi * 8]);
                    const int2 bv1 = *reinterpret_cast<const int2*>(&u.x.s_xq[l16][b * 32 + 16 + hi * 8]);
                    i32x8_t dot = {0, 0, 0, 0, 0, 0, 0, 0};
                    dot = wmma_s8(i8x8_t{(int) a0.x, (int) a0.y}, i8x8_t{bv0.x, bv0.y}, dot);
                    dot = wmma_s8(i8x8_t{(int) a1.x, (int) a1.y}, i8x8_t{bv1.x, bv1.y}, dot);
                    const float dx = u.x.s_xd[l16][b];
#pragma unroll
                    for (int k = 0; k < 8; ++k) {
                        const float dw = __shfl_sync(0xFFFFFFFFu, dw_my, hi * 8 + k);
                        acc[k] = fmaf(dw * dx, (float) dot[k], acc[k]);
                    }
                }
            }
        } else if constexpr (GTYPE == kTypeQ4_K) {
            const uint8_t* blk = r_ok ? (w_my + (size_t) ch * 144u) : nullptr;
            const half2 dm = r_ok ? *reinterpret_cast<const half2*>(blk) : __floats2half2_rn(0.0f, 0.0f);
            const float d_all = __low2float(dm), m_all = __high2float(dm);
            const uint8_t* sc_p = blk + 4;
            const uint8_t* qs_p = blk + 16;
            const int j = wave;
            const uint2 r0 = r_ok ? ld64_u(qs_p + 32 * j + hi * 8) : make_uint2(0u, 0u);
            const uint2 r1 = r_ok ? ld64_u(qs_p + 32 * j + 16 + hi * 8) : make_uint2(0u, 0u);
#pragma unroll
            for (int hn = 0; hn < 2; ++hn) {
                const int b = 2 * j + hn;
                float sc = 0.0f, mn = 0.0f;
                if (r_ok) decode_k4_scale_min(sc_p, b, sc, mn);
                const float ds_my = d_all * sc, ms_my = m_all * mn;
                const uint32_t a00 = (hn == 0) ? (r0.x & 0x0F0F0F0Fu) : ((r0.x >> 4) & 0x0F0F0F0Fu);
                const uint32_t a01 = (hn == 0) ? (r0.y & 0x0F0F0F0Fu) : ((r0.y >> 4) & 0x0F0F0F0Fu);
                const uint32_t a10 = (hn == 0) ? (r1.x & 0x0F0F0F0Fu) : ((r1.x >> 4) & 0x0F0F0F0Fu);
                const uint32_t a11 = (hn == 0) ? (r1.y & 0x0F0F0F0Fu) : ((r1.y >> 4) & 0x0F0F0F0Fu);
                const int2 bv0 = *reinterpret_cast<const int2*>(&u.x.s_xq[l16][b * 32 + hi * 8]);
                const int2 bv1 = *reinterpret_cast<const int2*>(&u.x.s_xq[l16][b * 32 + 16 + hi * 8]);
                i32x8_t dot = {0, 0, 0, 0, 0, 0, 0, 0};
                dot = wmma_s8(i8x8_t{(int) a00, (int) a01}, i8x8_t{bv0.x, bv0.y}, dot);
                dot = wmma_s8(i8x8_t{(int) a10, (int) a11}, i8x8_t{bv1.x, bv1.y}, dot);
                const float dx = u.x.s_xd[l16][b], sx = u.x.s_xs[l16][b];
#pragma unroll
                for (int k = 0; k < 8; ++k) {
                    const float ds = __shfl_sync(0xFFFFFFFFu, ds_my, hi * 8 + k);
                    const float ms = __shfl_sync(0xFFFFFFFFu, ms_my, hi * 8 + k);
                    acc[k] = fmaf(ds * dx, (float) dot[k], fmaf(-ms, sx, acc[k]));
                }
            }
        } else if constexpr (GTYPE == kTypeQ5_K) {
            const uint8_t* blk = r_ok ? (w_my + (size_t) ch * 176u) : nullptr;
            const half2 dm = r_ok ? *reinterpret_cast<const half2*>(blk) : __floats2half2_rn(0.0f, 0.0f);
            const float d_all = __low2float(dm), m_all = __high2float(dm);
            const uint8_t* sc_p = blk + 4;
            const uint2 qh0 = r_ok ? ld64_u(blk + 16 + hi * 8) : make_uint2(0u, 0u);
            const uint2 qh1 = r_ok ? ld64_u(blk + 32 + hi * 8) : make_uint2(0u, 0u);
            const uint8_t* qs_p = blk + 48;
            const int j = wave;
            const uint2 r0 = r_ok ? ld64_u(qs_p + 32 * j + hi * 8) : make_uint2(0u, 0u);
            const uint2 r1 = r_ok ? ld64_u(qs_p + 32 * j + 16 + hi * 8) : make_uint2(0u, 0u);
#pragma unroll
            for (int hn = 0; hn < 2; ++hn) {
                const int b = 2 * j + hn;
                float sc = 0.0f, mn = 0.0f;
                if (r_ok) decode_k4_scale_min(sc_p, b, sc, mn);
                const float ds_my = d_all * sc, ms_my = m_all * mn;
                const uint32_t a00 = ((hn == 0) ? (r0.x & 0x0F0F0F0Fu) : ((r0.x >> 4) & 0x0F0F0F0Fu)) | (((qh0.x >> b) & 0x01010101u) << 4);
                const uint32_t a01 = ((hn == 0) ? (r0.y & 0x0F0F0F0Fu) : ((r0.y >> 4) & 0x0F0F0F0Fu)) | (((qh0.y >> b) & 0x01010101u) << 4);
                const uint32_t a10 = ((hn == 0) ? (r1.x & 0x0F0F0F0Fu) : ((r1.x >> 4) & 0x0F0F0F0Fu)) | (((qh1.x >> b) & 0x01010101u) << 4);
                const uint32_t a11 = ((hn == 0) ? (r1.y & 0x0F0F0F0Fu) : ((r1.y >> 4) & 0x0F0F0F0Fu)) | (((qh1.y >> b) & 0x01010101u) << 4);
                const int2 bv0 = *reinterpret_cast<const int2*>(&u.x.s_xq[l16][b * 32 + hi * 8]);
                const int2 bv1 = *reinterpret_cast<const int2*>(&u.x.s_xq[l16][b * 32 + 16 + hi * 8]);
                i32x8_t dot = {0, 0, 0, 0, 0, 0, 0, 0};
                dot = wmma_s8(i8x8_t{(int) a00, (int) a01}, i8x8_t{bv0.x, bv0.y}, dot);
                dot = wmma_s8(i8x8_t{(int) a10, (int) a11}, i8x8_t{bv1.x, bv1.y}, dot);
                const float dx = u.x.s_xd[l16][b], sx = u.x.s_xs[l16][b];
#pragma unroll
                for (int k = 0; k < 8; ++k) {
                    const float ds = __shfl_sync(0xFFFFFFFFu, ds_my, hi * 8 + k);
                    const float ms = __shfl_sync(0xFFFFFFFFu, ms_my, hi * 8 + k);
                    acc[k] = fmaf(ds * dx, (float) dot[k], fmaf(-ms, sx, acc[k]));
                }
            }
        } else if constexpr (GTYPE == kTypeQ6_K) {
            const uint8_t* blk = r_ok ? (w_my + (size_t) ch * 210u) : nullptr;
            const float d_all = r_ok ? ld_fp16_b2(blk + 208) : 0.0f;
            const int8_t* sc_p = reinterpret_cast<const int8_t*>(blk + 192);
            const int n = wave >> 1;
            const int half16 = wave & 1;
            const int l0 = half16 * 16;
            const uint2 qh = r_ok ? ld64_u(blk + 128 + 32 * n + l0 + hi * 8) : make_uint2(0u, 0u);
            const uint2 qa = r_ok ? ld64_u(blk + 64 * n + l0 + hi * 8) : make_uint2(0u, 0u);
            const uint2 qb = r_ok ? ld64_u(blk + 64 * n + 32 + l0 + hi * 8) : make_uint2(0u, 0u);
#pragma unroll
            for (int qid = 0; qid < 4; ++qid) {
                const int sub = 8 * n + 2 * qid + half16;
                const int b32 = sub >> 1;
                const float dw_my = r_ok ? (d_all * (float) sc_p[sub]) : 0.0f;
                const uint32_t s0 = (qid & 1) ? qb.x : qa.x;
                const uint32_t s1 = (qid & 1) ? qb.y : qa.y;
                const uint32_t lo0 = (qid < 2) ? (s0 & 0x0F0F0F0Fu) : ((s0 >> 4) & 0x0F0F0F0Fu);
                const uint32_t lo1 = (qid < 2) ? (s1 & 0x0F0F0F0Fu) : ((s1 >> 4) & 0x0F0F0F0Fu);
                const uint32_t u0 = lo0 | (((qh.x >> (2 * qid)) & 0x03030303u) << 4);
                const uint32_t u1 = lo1 | (((qh.y >> (2 * qid)) & 0x03030303u) << 4);
                const uint32_t a0 = ((u0 | 0x80808080u) - 0x20202020u) ^ 0x80808080u;
                const uint32_t a1 = ((u1 | 0x80808080u) - 0x20202020u) ^ 0x80808080u;
                const int2 bv = *reinterpret_cast<const int2*>(&u.x.s_xq[l16][b32 * 32 + half16 * 16 + hi * 8]);
                i32x8_t dot = {0, 0, 0, 0, 0, 0, 0, 0};
                dot = wmma_s8(i8x8_t{(int) a0, (int) a1}, i8x8_t{bv.x, bv.y}, dot);
                const float dx = u.x.s_xd[l16][b32];
#pragma unroll
                for (int k = 0; k < 8; ++k) {
                    const float dw = __shfl_sync(0xFFFFFFFFu, dw_my, hi * 8 + k);
                    acc[k] = fmaf(dw * dx, (float) dot[k], acc[k]);
                }
            }
        } else if constexpr (GTYPE == kTypeIQ4_XS) {
            const uint8_t* blk = r_ok ? (w_my + (size_t) ch * 136u) : nullptr;
            const float d_all = r_ok ? ld_fp16_b2(blk) : 0.0f;
            const uint16_t sh = r_ok ? *reinterpret_cast<const uint16_t*>(blk + 2) : (uint16_t) 0u;
            const uint32_t sl = r_ok ? ld32_u(blk + 4) : 0u;
#pragma unroll
            for (int bi = 0; bi < 2; ++bi) {
                const int b = wave * 2 + bi;
                const int ls = (int) (((sl >> (4 * b)) & 0x0Fu) | (((sh >> (2 * b)) & 3u) << 4)) - 32;
                const float dw_my = r_ok ? (d_all * (float) ls) : 0.0f;
                const uint2 r = r_ok ? ld64_u(blk + 8 + b * 16 + hi * 8) : make_uint2(0u, 0u);
                const uint2 w0 = iq4nl_lut8(r.x);
                const uint2 w1 = iq4nl_lut8(r.y);
                const int2 bv0 = *reinterpret_cast<const int2*>(&u.x.s_xq[l16][b * 32 + hi * 8]);
                const int2 bv1 = *reinterpret_cast<const int2*>(&u.x.s_xq[l16][b * 32 + 16 + hi * 8]);
                i32x8_t dot = {0, 0, 0, 0, 0, 0, 0, 0};
                dot = wmma_s8(i8x8_t{(int) w0.x, (int) w1.x}, i8x8_t{bv0.x, bv0.y}, dot);
                dot = wmma_s8(i8x8_t{(int) w0.y, (int) w1.y}, i8x8_t{bv1.x, bv1.y}, dot);
                const float dx = u.x.s_xd[l16][b];
#pragma unroll
                for (int k = 0; k < 8; ++k) {
                    const float dw = __shfl_sync(0xFFFFFFFFu, dw_my, hi * 8 + k);
                    acc[k] = fmaf(dw * dx, (float) dot[k], acc[k]);
                }
            }
        }
        __syncthreads();
    }

    if (l16 < T) {
#pragma unroll
        for (int k = 0; k < 8; ++k) u.s_red[wave][l16][hi * 8 + k] = acc[k];
    }
    __syncthreads();
    for (int idx = tid; idx < T * 16; idx += 128) {
        const int tk = idx >> 4;
        const int rr = idx & 15;
        if (row0 + rr < n_out) {
            out[((size_t) ks * (size_t) T + (size_t) tk) * (size_t) n_out + row0 + rr] =
                (u.s_red[0][tk][rr] + u.s_red[1][tk][rr]) + (u.s_red[2][tk][rr] + u.s_red[3][tk][rr]);
        }
    }
#else
    (void) weights; (void) xq; (void) out; (void) n_in; (void) n_out; (void) T; (void) split_k;
#endif
}


// ---- Addition 2 Stage 1: Native MTILE=2 (T=17..32 single weight-read!) & Multi-Segment Horizontal Fusion ----
template <int GTYPE, int MTILE>
__device__ __forceinline__ void ks4_accum_chunk_r97(
    const uint8_t* __restrict__ w_my, bool r_ok, int ch, int kb0, int nb_here,
    const int8_t (*s_xq)[kActPad], const float (*s_xd)[8], const float (*s_xs)[8],
    int wave, int l16, int hi, float (&acc)[MTILE][8]) {
#if R97_DENSE_HAS_WMMA
    if constexpr (GTYPE == kTypeQ8_0) {
#pragma unroll
        for (int bi = 0; bi < 2; ++bi) {
            const int b = wave * 2 + bi;
            if (b < nb_here) {
                const uint8_t* blk = r_ok ? (w_my + (size_t) (kb0 + b) * 34u) : nullptr;
                const float dw_my = r_ok ? ld_fp16_b2(blk) : 0.0f;
                const uint2 a0 = r_ok ? ld64_u(blk + 2 + hi * 8) : make_uint2(0u, 0u);
                const uint2 a1 = r_ok ? ld64_u(blk + 18 + hi * 8) : make_uint2(0u, 0u);
                float dw_v[8];
#pragma unroll
                for (int k = 0; k < 8; ++k) dw_v[k] = __shfl_sync(0xFFFFFFFFu, dw_my, hi * 8 + k);
#pragma unroll
                for (int mt = 0; mt < MTILE; ++mt) {
                    const int tk = mt * 16 + l16;
                    const int2 bv0 = *reinterpret_cast<const int2*>(&s_xq[tk][b * 32 + hi * 8]);
                    const int2 bv1 = *reinterpret_cast<const int2*>(&s_xq[tk][b * 32 + 16 + hi * 8]);
                    i32x8_t dot = {0, 0, 0, 0, 0, 0, 0, 0};
                    dot = wmma_s8(i8x8_t{(int) a0.x, (int) a0.y}, i8x8_t{bv0.x, bv0.y}, dot);
                    dot = wmma_s8(i8x8_t{(int) a1.x, (int) a1.y}, i8x8_t{bv1.x, bv1.y}, dot);
                    const float dx = s_xd[tk][b];
#pragma unroll
                    for (int k = 0; k < 8; ++k) acc[mt][k] = fmaf(dw_v[k] * dx, (float) dot[k], acc[mt][k]);
                }
            }
        }
    } else if constexpr (GTYPE == kTypeQ4_K) {
        const uint8_t* blk = r_ok ? (w_my + (size_t) ch * 144u) : nullptr;
        const half2 dm = r_ok ? *reinterpret_cast<const half2*>(blk) : __floats2half2_rn(0.0f, 0.0f);
        const float d_all = __low2float(dm), m_all = __high2float(dm);
        const uint8_t* sc_p = blk + 4;
        const uint8_t* qs_p = blk + 16;
        const int j = wave;
        const uint2 r0 = r_ok ? ld64_u(qs_p + 32 * j + hi * 8) : make_uint2(0u, 0u);
        const uint2 r1 = r_ok ? ld64_u(qs_p + 32 * j + 16 + hi * 8) : make_uint2(0u, 0u);
#pragma unroll
        for (int hn = 0; hn < 2; ++hn) {
            const int b = 2 * j + hn;
            float sc = 0.0f, mn = 0.0f;
            if (r_ok) decode_k4_scale_min(sc_p, b, sc, mn);
            const float ds_my = d_all * sc, ms_my = m_all * mn;
            const uint32_t a00 = (hn == 0) ? (r0.x & 0x0F0F0F0Fu) : ((r0.x >> 4) & 0x0F0F0F0Fu);
            const uint32_t a01 = (hn == 0) ? (r0.y & 0x0F0F0F0Fu) : ((r0.y >> 4) & 0x0F0F0F0Fu);
            const uint32_t a10 = (hn == 0) ? (r1.x & 0x0F0F0F0Fu) : ((r1.x >> 4) & 0x0F0F0F0Fu);
            const uint32_t a11 = (hn == 0) ? (r1.y & 0x0F0F0F0Fu) : ((r1.y >> 4) & 0x0F0F0F0Fu);
            float ds_v[8], ms_v[8];
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                ds_v[k] = __shfl_sync(0xFFFFFFFFu, ds_my, hi * 8 + k);
                ms_v[k] = __shfl_sync(0xFFFFFFFFu, ms_my, hi * 8 + k);
            }
#pragma unroll
            for (int mt = 0; mt < MTILE; ++mt) {
                const int tk = mt * 16 + l16;
                const int2 bv0 = *reinterpret_cast<const int2*>(&s_xq[tk][b * 32 + hi * 8]);
                const int2 bv1 = *reinterpret_cast<const int2*>(&s_xq[tk][b * 32 + 16 + hi * 8]);
                i32x8_t dot = {0, 0, 0, 0, 0, 0, 0, 0};
                dot = wmma_s8(i8x8_t{(int) a00, (int) a01}, i8x8_t{bv0.x, bv0.y}, dot);
                dot = wmma_s8(i8x8_t{(int) a10, (int) a11}, i8x8_t{bv1.x, bv1.y}, dot);
                const float dx = s_xd[tk][b], sx = s_xs[tk][b];
#pragma unroll
                for (int k = 0; k < 8; ++k) acc[mt][k] = fmaf(ds_v[k] * dx, (float) dot[k], fmaf(-ms_v[k], sx, acc[mt][k]));
            }
        }
    } else if constexpr (GTYPE == kTypeQ5_K) {
        const uint8_t* blk = r_ok ? (w_my + (size_t) ch * 176u) : nullptr;
        const half2 dm = r_ok ? *reinterpret_cast<const half2*>(blk) : __floats2half2_rn(0.0f, 0.0f);
        const float d_all = __low2float(dm), m_all = __high2float(dm);
        const uint8_t* sc_p = blk + 4;
        const uint2 qh0 = r_ok ? ld64_u(blk + 16 + hi * 8) : make_uint2(0u, 0u);
        const uint2 qh1 = r_ok ? ld64_u(blk + 32 + hi * 8) : make_uint2(0u, 0u);
        const uint8_t* qs_p = blk + 48;
        const int j = wave;
        const uint2 r0 = r_ok ? ld64_u(qs_p + 32 * j + hi * 8) : make_uint2(0u, 0u);
        const uint2 r1 = r_ok ? ld64_u(qs_p + 32 * j + 16 + hi * 8) : make_uint2(0u, 0u);
#pragma unroll
        for (int hn = 0; hn < 2; ++hn) {
            const int b = 2 * j + hn;
            float sc = 0.0f, mn = 0.0f;
            if (r_ok) decode_k4_scale_min(sc_p, b, sc, mn);
            const float ds_my = d_all * sc, ms_my = m_all * mn;
            const uint32_t a00 = ((hn == 0) ? (r0.x & 0x0F0F0F0Fu) : ((r0.x >> 4) & 0x0F0F0F0Fu)) | (((qh0.x >> b) & 0x01010101u) << 4);
            const uint32_t a01 = ((hn == 0) ? (r0.y & 0x0F0F0F0Fu) : ((r0.y >> 4) & 0x0F0F0F0Fu)) | (((qh0.y >> b) & 0x01010101u) << 4);
            const uint32_t a10 = ((hn == 0) ? (r1.x & 0x0F0F0F0Fu) : ((r1.x >> 4) & 0x0F0F0F0Fu)) | (((qh1.x >> b) & 0x01010101u) << 4);
            const uint32_t a11 = ((hn == 0) ? (r1.y & 0x0F0F0F0Fu) : ((r1.y >> 4) & 0x0F0F0F0Fu)) | (((qh1.y >> b) & 0x01010101u) << 4);
            float ds_v[8], ms_v[8];
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                ds_v[k] = __shfl_sync(0xFFFFFFFFu, ds_my, hi * 8 + k);
                ms_v[k] = __shfl_sync(0xFFFFFFFFu, ms_my, hi * 8 + k);
            }
#pragma unroll
            for (int mt = 0; mt < MTILE; ++mt) {
                const int tk = mt * 16 + l16;
                const int2 bv0 = *reinterpret_cast<const int2*>(&s_xq[tk][b * 32 + hi * 8]);
                const int2 bv1 = *reinterpret_cast<const int2*>(&s_xq[tk][b * 32 + 16 + hi * 8]);
                i32x8_t dot = {0, 0, 0, 0, 0, 0, 0, 0};
                dot = wmma_s8(i8x8_t{(int) a00, (int) a01}, i8x8_t{bv0.x, bv0.y}, dot);
                dot = wmma_s8(i8x8_t{(int) a10, (int) a11}, i8x8_t{bv1.x, bv1.y}, dot);
                const float dx = s_xd[tk][b], sx = s_xs[tk][b];
#pragma unroll
                for (int k = 0; k < 8; ++k) acc[mt][k] = fmaf(ds_v[k] * dx, (float) dot[k], fmaf(-ms_v[k], sx, acc[mt][k]));
            }
        }
    } else if constexpr (GTYPE == kTypeQ6_K) {
        const uint8_t* blk = r_ok ? (w_my + (size_t) ch * 210u) : nullptr;
        const float d_all = r_ok ? ld_fp16_b2(blk + 208) : 0.0f;
        const int8_t* sc_p = reinterpret_cast<const int8_t*>(blk + 192);
        const int n = wave >> 1;
        const int half16 = wave & 1;
        const int l0 = half16 * 16;
        const uint2 qh = r_ok ? ld64_u(blk + 128 + 32 * n + l0 + hi * 8) : make_uint2(0u, 0u);
        const uint2 qa = r_ok ? ld64_u(blk + 64 * n + l0 + hi * 8) : make_uint2(0u, 0u);
        const uint2 qb = r_ok ? ld64_u(blk + 64 * n + 32 + l0 + hi * 8) : make_uint2(0u, 0u);
#pragma unroll
        for (int qid = 0; qid < 4; ++qid) {
            const int sub = 8 * n + 2 * qid + half16;
            const int b32 = sub >> 1;
            const float dw_my = r_ok ? (d_all * (float) sc_p[sub]) : 0.0f;
            const uint32_t s0 = (qid & 1) ? qb.x : qa.x;
            const uint32_t s1 = (qid & 1) ? qb.y : qa.y;
            const uint32_t lo0 = (qid < 2) ? (s0 & 0x0F0F0F0Fu) : ((s0 >> 4) & 0x0F0F0F0Fu);
            const uint32_t lo1 = (qid < 2) ? (s1 & 0x0F0F0F0Fu) : ((s1 >> 4) & 0x0F0F0F0Fu);
            const uint32_t u0 = lo0 | (((qh.x >> (2 * qid)) & 0x03030303u) << 4);
            const uint32_t u1 = lo1 | (((qh.y >> (2 * qid)) & 0x03030303u) << 4);
            const uint32_t a0 = ((u0 | 0x80808080u) - 0x20202020u) ^ 0x80808080u;
            const uint32_t a1 = ((u1 | 0x80808080u) - 0x20202020u) ^ 0x80808080u;
            float dw_v[8];
#pragma unroll
            for (int k = 0; k < 8; ++k) dw_v[k] = __shfl_sync(0xFFFFFFFFu, dw_my, hi * 8 + k);
#pragma unroll
            for (int mt = 0; mt < MTILE; ++mt) {
                const int tk = mt * 16 + l16;
                const int2 bv = *reinterpret_cast<const int2*>(&s_xq[tk][b32 * 32 + half16 * 16 + hi * 8]);
                i32x8_t dot = {0, 0, 0, 0, 0, 0, 0, 0};
                dot = wmma_s8(i8x8_t{(int) a0, (int) a1}, i8x8_t{bv.x, bv.y}, dot);
                const float dx = s_xd[tk][b32];
#pragma unroll
                for (int k = 0; k < 8; ++k) acc[mt][k] = fmaf(dw_v[k] * dx, (float) dot[k], acc[mt][k]);
            }
        }
    } else if constexpr (GTYPE == kTypeIQ4_XS) {
        const uint8_t* blk = r_ok ? (w_my + (size_t) ch * 136u) : nullptr;
        const float d_all = r_ok ? ld_fp16_b2(blk) : 0.0f;
        const uint16_t sh = r_ok ? *reinterpret_cast<const uint16_t*>(blk + 2) : (uint16_t) 0u;
        const uint32_t sl = r_ok ? ld32_u(blk + 4) : 0u;
#pragma unroll
        for (int bi = 0; bi < 2; ++bi) {
            const int b = wave * 2 + bi;
            const int ls = (int) (((sl >> (4 * b)) & 0x0Fu) | (((sh >> (2 * b)) & 3u) << 4)) - 32;
            const float dw_my = r_ok ? (d_all * (float) ls) : 0.0f;
            const uint2 r = r_ok ? ld64_u(blk + 8 + b * 16 + hi * 8) : make_uint2(0u, 0u);
            const uint2 w0 = iq4nl_lut8(r.x);
            const uint2 w1 = iq4nl_lut8(r.y);
            float dw_v[8];
#pragma unroll
            for (int k = 0; k < 8; ++k) dw_v[k] = __shfl_sync(0xFFFFFFFFu, dw_my, hi * 8 + k);
#pragma unroll
            for (int mt = 0; mt < MTILE; ++mt) {
                const int tk = mt * 16 + l16;
                const int2 bv0 = *reinterpret_cast<const int2*>(&s_xq[tk][b * 32 + hi * 8]);
                const int2 bv1 = *reinterpret_cast<const int2*>(&s_xq[tk][b * 32 + 16 + hi * 8]);
                i32x8_t dot = {0, 0, 0, 0, 0, 0, 0, 0};
                dot = wmma_s8(i8x8_t{(int) w0.x, (int) w1.x}, i8x8_t{bv0.x, bv0.y}, dot);
                dot = wmma_s8(i8x8_t{(int) w0.y, (int) w1.y}, i8x8_t{bv1.x, bv1.y}, dot);
                const float dx = s_xd[tk][b];
#pragma unroll
                for (int k = 0; k < 8; ++k) acc[mt][k] = fmaf(dw_v[k] * dx, (float) dot[k], acc[mt][k]);
            }
        }
    }
#else
    (void) w_my; (void) r_ok; (void) ch; (void) kb0; (void) nb_here;
    (void) s_xq; (void) s_xd; (void) s_xs; (void) wave; (void) l16; (void) hi; (void) acc;
#endif
}

template <int GTYPE>
__global__ void __launch_bounds__(128) dense_i8_wmma_ks4_t32_r97_kernel(
    const uint8_t* __restrict__ weights, const Q81Block* __restrict__ xq,
    float* __restrict__ out, int n_in, int n_out, int T, int split_k) {
#if R97_DENSE_HAS_WMMA
    constexpr int MTILE = 2;
    constexpr int kRows = 32;
    __shared__ union {
        struct {
            __align__(8) int8_t s_xq[kRows][kActPad];
            float s_xd[kRows][8];
            float s_xs[kRows][8];
        } x;
        float s_red[4][kRows][16];
    } u;

    const int tid  = (int) threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int l16  = lane & 15;
    const int hi   = lane >> 4;
    const int row0 = (int) blockIdx.x * 16;
    const int ks   = (int) blockIdx.y;
    const int r_my = row0 + l16;
    const bool r_ok = (r_my < n_out);

    const int nb32    = n_in >> 5;
    const int nchunks = (nb32 + 7) >> 3;
    const int c_per   = (nchunks + split_k - 1) / split_k;
    const int c0      = ks * c_per;
    const int c1      = min(nchunks, c0 + c_per);

    for (int i = tid; i < kRows * 32; i += 128) {
        const int tk = i >> 5;
        if (tk >= T) *reinterpret_cast<uint2*>(&u.x.s_xq[tk][(i & 31) * 8]) = make_uint2(0u, 0u);
    }
    for (int i = tid; i < kRows * 8; i += 128) {
        const int tk = i >> 3;
        if (tk >= T) { u.x.s_xd[tk][i & 7] = 0.0f; u.x.s_xs[tk][i & 7] = 0.0f; }
    }

    const size_t rbytes = row_bytes_of<GTYPE>(n_in);
    const uint8_t* w_my = r_ok ? (weights + (size_t) r_my * rbytes) : nullptr;
    float acc[MTILE][8] = {{0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f},{0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f}};

    for (int ch = c0; ch < c1; ++ch) {
        const int kb0 = ch << 3;
        const int nb_here = min(8, nb32 - kb0);
        for (int idx = tid; idx < T * 8; idx += 128) {
            const int tk = idx >> 3;
            const int b  = idx & 7;
            if (b < nb_here) {
                const Q81Block& xb = xq[(size_t) tk * nb32 + (size_t) (kb0 + b)];
                const float2 ds = __half22float2(xb.ds);
                u.x.s_xd[tk][b] = ds.x;
                const uint32_t* s32 = reinterpret_cast<const uint32_t*>(xb.qs);
                const uint32_t q0 = s32[0], q1 = s32[1], q2 = s32[2], q3 = s32[3];
                const uint32_t q4 = s32[4], q5 = s32[5], q6 = s32[6], q7 = s32[7];
                uint2* d2 = reinterpret_cast<uint2*>(&u.x.s_xq[tk][b * 32]);
                d2[0] = make_uint2(q0, q1); d2[1] = make_uint2(q2, q3);
                d2[2] = make_uint2(q4, q5); d2[3] = make_uint2(q6, q7);
                if constexpr (GTYPE == kTypeQ4_K || GTYPE == kTypeQ5_K) {
                    int qsum = 0;
                    qsum = __builtin_amdgcn_sudot4(true, 0x01010101, true, (int) q0, qsum, false);
                    qsum = __builtin_amdgcn_sudot4(true, 0x01010101, true, (int) q1, qsum, false);
                    qsum = __builtin_amdgcn_sudot4(true, 0x01010101, true, (int) q2, qsum, false);
                    qsum = __builtin_amdgcn_sudot4(true, 0x01010101, true, (int) q3, qsum, false);
                    qsum = __builtin_amdgcn_sudot4(true, 0x01010101, true, (int) q4, qsum, false);
                    qsum = __builtin_amdgcn_sudot4(true, 0x01010101, true, (int) q5, qsum, false);
                    qsum = __builtin_amdgcn_sudot4(true, 0x01010101, true, (int) q6, qsum, false);
                    qsum = __builtin_amdgcn_sudot4(true, 0x01010101, true, (int) q7, qsum, false);
                    u.x.s_xs[tk][b] = ds.x * (float) qsum;
                } else {
                    u.x.s_xs[tk][b] = ds.y;
                }
            } else {
                u.x.s_xd[tk][b] = 0.0f; u.x.s_xs[tk][b] = 0.0f;
                uint2* d2 = reinterpret_cast<uint2*>(&u.x.s_xq[tk][b * 32]);
                d2[0] = make_uint2(0u, 0u); d2[1] = make_uint2(0u, 0u);
                d2[2] = make_uint2(0u, 0u); d2[3] = make_uint2(0u, 0u);
            }
        }
        __syncthreads();
        ks4_accum_chunk_r97<GTYPE, 2>(w_my, r_ok, ch, kb0, nb_here, u.x.s_xq, u.x.s_xd, u.x.s_xs, wave, l16, hi, acc);
        __syncthreads();
    }

#pragma unroll
    for (int mt = 0; mt < 2; ++mt) {
        const int tk = mt * 16 + l16;
        if (tk < T) {
#pragma unroll
            for (int k = 0; k < 8; ++k) u.s_red[wave][tk][hi * 8 + k] = acc[mt][k];
        }
    }
    __syncthreads();
    for (int idx = tid; idx < T * 16; idx += 128) {
        const int tk = idx >> 4;
        const int rr = idx & 15;
        if (row0 + rr < n_out) {
            out[((size_t) ks * (size_t) T + (size_t) tk) * (size_t) n_out + row0 + rr] =
                (u.s_red[0][tk][rr] + u.s_red[1][tk][rr]) + (u.s_red[2][tk][rr] + u.s_red[3][tk][rr]);
        }
    }
#else
    (void) weights; (void) xq; (void) out; (void) n_in; (void) n_out; (void) T; (void) split_k;
#endif
}

struct MultiSegParamR97 {
    int type[3];
    const uint8_t* w[3];
    float* out[3];
    int n_out[3];
    int blk_end[3];
    int n_segs;
};


// Addition 2 Milestone 3: Format-specialized horizontal multi-segment INT8 WMMA kernel!
// Eliminates runtime 5-way gtype switch inside the K-loop -> drops VGPRs from 122/166 to ~75/105 (2x occupancy!).
template <int GTYPE, int MTILE>
__global__ void __launch_bounds__(128) dense_i8_wmma_multi_same_r97_kernel(
    MultiSegParamR97 p, const Q81Block* __restrict__ xq, int n_in, int T) {
#if R97_DENSE_HAS_WMMA
    constexpr int kRows = MTILE * 16;
    __shared__ union {
        struct {
            __align__(8) int8_t s_xq[kRows][kActPad];
            float s_xd[kRows][8];
            float s_xs[kRows][8];
        } x;
        float s_red[4][kRows][16];
    } u;

    const int bx = (int) blockIdx.x;
    int s = 0;
    int blk_base = 0;
    if (bx >= p.blk_end[0]) {
        s = 1; blk_base = p.blk_end[0];
        if (p.n_segs > 2 && bx >= p.blk_end[1]) { s = 2; blk_base = p.blk_end[1]; }
    }
    const uint8_t* weights = p.w[s];
    float* out = p.out[s];
    const int n_out = p.n_out[s];
    const int row0 = (bx - blk_base) * 16;

    const int tid  = (int) threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int l16  = lane & 15;
    const int hi   = lane >> 4;
    const int r_my = row0 + l16;
    const bool r_ok = (r_my < n_out);

    const int nb32    = n_in >> 5;
    const int nchunks = (nb32 + 7) >> 3;

    for (int i = tid; i < kRows * 32; i += 128) {
        const int tk = i >> 5;
        if (tk >= T) *reinterpret_cast<uint2*>(&u.x.s_xq[tk][(i & 31) * 8]) = make_uint2(0u, 0u);
    }
    for (int i = tid; i < kRows * 8; i += 128) {
        const int tk = i >> 3;
        if (tk >= T) { u.x.s_xd[tk][i & 7] = 0.0f; u.x.s_xs[tk][i & 7] = 0.0f; }
    }

    const size_t rbytes = row_bytes_of<GTYPE>(n_in);
    const uint8_t* w_my = r_ok ? (weights + (size_t) r_my * rbytes) : nullptr;

    float acc[MTILE][8];
#pragma unroll
    for (int mt = 0; mt < MTILE; ++mt)
#pragma unroll
        for (int k = 0; k < 8; ++k) acc[mt][k] = 0.0f;

    for (int ch = 0; ch < nchunks; ++ch) {
        const int kb0 = ch << 3;
        const int nb_here = min(8, nb32 - kb0);
        for (int idx = tid; idx < T * 8; idx += 128) {
            const int tk = idx >> 3;
            const int b  = idx & 7;
            if (b < nb_here) {
                const Q81Block& xb = xq[(size_t) tk * nb32 + (size_t) (kb0 + b)];
                const float2 ds = __half22float2(xb.ds);
                u.x.s_xd[tk][b] = ds.x;
                const uint32_t* s32 = reinterpret_cast<const uint32_t*>(xb.qs);
                const uint32_t q0 = s32[0], q1 = s32[1], q2 = s32[2], q3 = s32[3];
                const uint32_t q4 = s32[4], q5 = s32[5], q6 = s32[6], q7 = s32[7];
                uint2* d2 = reinterpret_cast<uint2*>(&u.x.s_xq[tk][b * 32]);
                d2[0] = make_uint2(q0, q1); d2[1] = make_uint2(q2, q3);
                d2[2] = make_uint2(q4, q5); d2[3] = make_uint2(q6, q7);
                if constexpr (GTYPE == kTypeQ4_K || GTYPE == kTypeQ5_K) {
                    int qsum = 0;
                    qsum = __builtin_amdgcn_sudot4(true, 0x01010101, true, (int) q0, qsum, false);
                    qsum = __builtin_amdgcn_sudot4(true, 0x01010101, true, (int) q1, qsum, false);
                    qsum = __builtin_amdgcn_sudot4(true, 0x01010101, true, (int) q2, qsum, false);
                    qsum = __builtin_amdgcn_sudot4(true, 0x01010101, true, (int) q3, qsum, false);
                    qsum = __builtin_amdgcn_sudot4(true, 0x01010101, true, (int) q4, qsum, false);
                    qsum = __builtin_amdgcn_sudot4(true, 0x01010101, true, (int) q5, qsum, false);
                    qsum = __builtin_amdgcn_sudot4(true, 0x01010101, true, (int) q6, qsum, false);
                    qsum = __builtin_amdgcn_sudot4(true, 0x01010101, true, (int) q7, qsum, false);
                    u.x.s_xs[tk][b] = ds.x * (float) qsum;
                } else {
                    u.x.s_xs[tk][b] = ds.y;
                }
            } else {
                u.x.s_xd[tk][b] = 0.0f; u.x.s_xs[tk][b] = 0.0f;
                uint2* d2 = reinterpret_cast<uint2*>(&u.x.s_xq[tk][b * 32]);
                d2[0] = make_uint2(0u, 0u); d2[1] = make_uint2(0u, 0u);
                d2[2] = make_uint2(0u, 0u); d2[3] = make_uint2(0u, 0u);
            }
        }
        __syncthreads();
        ks4_accum_chunk_r97<GTYPE, MTILE>(w_my, r_ok, ch, kb0, nb_here, u.x.s_xq, u.x.s_xd, u.x.s_xs, wave, l16, hi, acc);
        __syncthreads();
    }

#pragma unroll
    for (int mt = 0; mt < MTILE; ++mt) {
        const int tk = mt * 16 + l16;
        if (tk < T) {
#pragma unroll
            for (int k = 0; k < 8; ++k) u.s_red[wave][tk][hi * 8 + k] = acc[mt][k];
        }
    }
    __syncthreads();
    for (int idx = tid; idx < T * 16; idx += 128) {
        const int tk = idx >> 4;
        const int rr = idx & 15;
        const int r  = row0 + rr;
        if (r < n_out) {
            out[(size_t) tk * n_out + r] =
                (u.s_red[0][tk][rr] + u.s_red[1][tk][rr]) + (u.s_red[2][tk][rr] + u.s_red[3][tk][rr]);
        }
    }
#else
    (void) p; (void) xq; (void) n_in; (void) T;
#endif
}

template <int MTILE>
__global__ void __launch_bounds__(128) dense_i8_wmma_multi_r97_kernel(
    MultiSegParamR97 p, const Q81Block* __restrict__ xq, int n_in, int T) {
#if R97_DENSE_HAS_WMMA
    constexpr int kRows = MTILE * 16;
    __shared__ union {
        struct {
            __align__(8) int8_t s_xq[kRows][kActPad];
            float s_xd[kRows][8];
            float s_xs[kRows][8];
        } x;
        float s_red[4][kRows][16];
    } u;

    const int bx = (int) blockIdx.x;
    int s = 0;
    int blk_base = 0;
    if (bx >= p.blk_end[0]) {
        s = 1; blk_base = p.blk_end[0];
        if (p.n_segs > 2 && bx >= p.blk_end[1]) { s = 2; blk_base = p.blk_end[1]; }
    }
    const int gtype = p.type[s];
    const uint8_t* weights = p.w[s];
    float* out = p.out[s];
    const int n_out = p.n_out[s];
    const int row0 = (bx - blk_base) * 16;

    const int tid  = (int) threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int l16  = lane & 15;
    const int hi   = lane >> 4;
    const int r_my = row0 + l16;
    const bool r_ok = (r_my < n_out);

    const int nb32    = n_in >> 5;
    const int nchunks = (nb32 + 7) >> 3;
    const bool need_qsum = (gtype == kTypeQ4_K || gtype == kTypeQ5_K);

    for (int i = tid; i < kRows * 32; i += 128) {
        const int tk = i >> 5;
        if (tk >= T) *reinterpret_cast<uint2*>(&u.x.s_xq[tk][(i & 31) * 8]) = make_uint2(0u, 0u);
    }
    for (int i = tid; i < kRows * 8; i += 128) {
        const int tk = i >> 3;
        if (tk >= T) { u.x.s_xd[tk][i & 7] = 0.0f; u.x.s_xs[tk][i & 7] = 0.0f; }
    }

    size_t rbytes = 0;
    if (gtype == kTypeQ8_0)       rbytes = row_bytes_of<kTypeQ8_0>(n_in);
    else if (gtype == kTypeQ4_K)  rbytes = row_bytes_of<kTypeQ4_K>(n_in);
    else if (gtype == kTypeQ5_K)  rbytes = row_bytes_of<kTypeQ5_K>(n_in);
    else if (gtype == kTypeQ6_K)  rbytes = row_bytes_of<kTypeQ6_K>(n_in);
    else                          rbytes = row_bytes_of<kTypeIQ4_XS>(n_in);
    const uint8_t* w_my = r_ok ? (weights + (size_t) r_my * rbytes) : nullptr;

    float acc[MTILE][8];
#pragma unroll
    for (int mt = 0; mt < MTILE; ++mt)
#pragma unroll
        for (int k = 0; k < 8; ++k) acc[mt][k] = 0.0f;

    auto run_loop = [&](auto gtype_tag) {
        constexpr int GT = decltype(gtype_tag)::value;
        for (int ch = 0; ch < nchunks; ++ch) {
            const int kb0 = ch << 3;
            const int nb_here = min(8, nb32 - kb0);
            for (int idx = tid; idx < T * 8; idx += 128) {
                const int tk = idx >> 3;
                const int b  = idx & 7;
                if (b < nb_here) {
                    const Q81Block& xb = xq[(size_t) tk * nb32 + (size_t) (kb0 + b)];
                    const float2 ds = __half22float2(xb.ds);
                    u.x.s_xd[tk][b] = ds.x;
                    const uint32_t* s32 = reinterpret_cast<const uint32_t*>(xb.qs);
                    const uint32_t q0 = s32[0], q1 = s32[1], q2 = s32[2], q3 = s32[3];
                    const uint32_t q4 = s32[4], q5 = s32[5], q6 = s32[6], q7 = s32[7];
                    uint2* d2 = reinterpret_cast<uint2*>(&u.x.s_xq[tk][b * 32]);
                    d2[0] = make_uint2(q0, q1); d2[1] = make_uint2(q2, q3);
                    d2[2] = make_uint2(q4, q5); d2[3] = make_uint2(q6, q7);
                    if constexpr (GT == kTypeQ4_K || GT == kTypeQ5_K) {
                        int qsum = 0;
                        qsum = __builtin_amdgcn_sudot4(true, 0x01010101, true, (int) q0, qsum, false);
                        qsum = __builtin_amdgcn_sudot4(true, 0x01010101, true, (int) q1, qsum, false);
                        qsum = __builtin_amdgcn_sudot4(true, 0x01010101, true, (int) q2, qsum, false);
                        qsum = __builtin_amdgcn_sudot4(true, 0x01010101, true, (int) q3, qsum, false);
                        qsum = __builtin_amdgcn_sudot4(true, 0x01010101, true, (int) q4, qsum, false);
                        qsum = __builtin_amdgcn_sudot4(true, 0x01010101, true, (int) q5, qsum, false);
                        qsum = __builtin_amdgcn_sudot4(true, 0x01010101, true, (int) q6, qsum, false);
                        qsum = __builtin_amdgcn_sudot4(true, 0x01010101, true, (int) q7, qsum, false);
                        u.x.s_xs[tk][b] = ds.x * (float) qsum;
                    } else {
                        u.x.s_xs[tk][b] = ds.y;
                    }
                } else {
                    u.x.s_xd[tk][b] = 0.0f; u.x.s_xs[tk][b] = 0.0f;
                    uint2* d2 = reinterpret_cast<uint2*>(&u.x.s_xq[tk][b * 32]);
                    d2[0] = make_uint2(0u, 0u); d2[1] = make_uint2(0u, 0u);
                    d2[2] = make_uint2(0u, 0u); d2[3] = make_uint2(0u, 0u);
                }
            }
            __syncthreads();
            ks4_accum_chunk_r97<GT, MTILE>(w_my, r_ok, ch, kb0, nb_here, u.x.s_xq, u.x.s_xd, u.x.s_xs, wave, l16, hi, acc);
            __syncthreads();
        }
    };
    (void) need_qsum;
    if (gtype == kTypeQ8_0)       run_loop(std::integral_constant<int, kTypeQ8_0>{});
    else if (gtype == kTypeQ4_K)  run_loop(std::integral_constant<int, kTypeQ4_K>{});
    else if (gtype == kTypeQ5_K)  run_loop(std::integral_constant<int, kTypeQ5_K>{});
    else if (gtype == kTypeQ6_K)  run_loop(std::integral_constant<int, kTypeQ6_K>{});
    else                          run_loop(std::integral_constant<int, kTypeIQ4_XS>{});

#pragma unroll
    for (int mt = 0; mt < MTILE; ++mt) {
        const int tk = mt * 16 + l16;
        if (tk < T) {
#pragma unroll
            for (int k = 0; k < 8; ++k) u.s_red[wave][tk][hi * 8 + k] = acc[mt][k];
        }
    }
    __syncthreads();
    for (int idx = tid; idx < T * 16; idx += 128) {
        const int tk = idx >> 4;
        const int rr = idx & 15;
        if (row0 + rr < n_out) {
            out[(size_t) tk * (size_t) n_out + row0 + rr] =
                (u.s_red[0][tk][rr] + u.s_red[1][tk][rr]) + (u.s_red[2][tk][rr] + u.s_red[3][tk][rr]);
        }
    }
#else
    (void) p; (void) xq; (void) n_in; (void) T;
#endif
}

// Addition 2 Milestone 5: 256-thread (8-wave = 2 wave-groups of 4 waves) INT8 WMMA kernel for out-proj (n_out <= 2048)!
// Doubles occupancy on all 40 GDN/QSA out-proj layers (8 -> 16 waves/CU) with ZERO split_k reduce kernel launch!
template <int GTYPE, int MTILE>
__global__ void __launch_bounds__(256) dense_i8_wmma_ks8_r97_kernel(
    const uint8_t* __restrict__ weights, const Q81Block* __restrict__ xq,
    float* __restrict__ out, int n_in, int n_out, int T) {
#if R97_DENSE_HAS_WMMA
    constexpr int kRows = MTILE * 16;
    __shared__ union {
        struct {
            __align__(8) int8_t s_xq[2][kRows][kActPad];
            float s_xd[2][kRows][8];
            float s_xs[2][kRows][8];
        } x;
        float s_red[4][kRows][16];
    } u;

    const int tid  = (int) threadIdx.x;  // 0..255
    const int wave = tid >> 5;           // 0..7
    const int wg   = wave >> 2;          // 0 or 1 (2 chunk-groups in parallel!)
    const int lw   = wave & 3;           // 0..3
    const int lane = tid & 31;
    const int l16  = lane & 15;
    const int hi   = lane >> 4;

    const int row0 = (int) blockIdx.x * 16;
    const int r_my = row0 + l16;
    const bool r_ok = (r_my < n_out);

    const int nb32    = n_in >> 5;
    const int nchunks = (nb32 + 7) >> 3;

    for (int i = tid; i < 2 * kRows * 32; i += 256) {
        const int tmp = i >> 5;
        const int g = tmp / kRows;
        const int tk = tmp - g * kRows;
        if (tk >= T) *reinterpret_cast<uint2*>(&u.x.s_xq[g][tk][(i & 31) * 8]) = make_uint2(0u, 0u);
    }
    for (int i = tid; i < 2 * kRows * 8; i += 256) {
        const int tmp = i >> 3;
        const int g = tmp / kRows;
        const int tk = tmp - g * kRows;
        if (tk >= T) { u.x.s_xd[g][tk][i & 7] = 0.0f; u.x.s_xs[g][tk][i & 7] = 0.0f; }
    }

    const size_t rbytes = row_bytes_of<GTYPE>(n_in);
    const uint8_t* w_my = r_ok ? (weights + (size_t) r_my * rbytes) : nullptr;

    float acc[MTILE][8];
#pragma unroll
    for (int mt = 0; mt < MTILE; ++mt)
#pragma unroll
        for (int k = 0; k < 8; ++k) acc[mt][k] = 0.0f;

    for (int ch0 = 0; ch0 < nchunks; ch0 += 2) {
        // Wave-group wg loads chunk ch0 + wg (128 threads per chunk!)
        const int ch_my = ch0 + wg;
        const int kb0_my = ch_my << 3;
        const int nb_my = (ch_my < nchunks) ? min(8, nb32 - kb0_my) : 0;
        const int ltid = tid & 127;
        for (int idx = ltid; idx < T * 8; idx += 128) {
            const int tk = idx >> 3;
            const int b  = idx & 7;
            if (b < nb_my) {
                const Q81Block& xb = xq[(size_t) tk * nb32 + (size_t) (kb0_my + b)];
                const float2 ds = __half22float2(xb.ds);
                u.x.s_xd[wg][tk][b] = ds.x;
                const uint32_t* s32 = reinterpret_cast<const uint32_t*>(xb.qs);
                const uint32_t q0 = s32[0], q1 = s32[1], q2 = s32[2], q3 = s32[3];
                const uint32_t q4 = s32[4], q5 = s32[5], q6 = s32[6], q7 = s32[7];
                uint2* d2 = reinterpret_cast<uint2*>(&u.x.s_xq[wg][tk][b * 32]);
                d2[0] = make_uint2(q0, q1); d2[1] = make_uint2(q2, q3);
                d2[2] = make_uint2(q4, q5); d2[3] = make_uint2(q6, q7);
                if constexpr (GTYPE == kTypeQ4_K || GTYPE == kTypeQ5_K) {
                    int qsum = 0;
                    qsum = __builtin_amdgcn_sudot4(true, 0x01010101, true, (int) q0, qsum, false);
                    qsum = __builtin_amdgcn_sudot4(true, 0x01010101, true, (int) q1, qsum, false);
                    qsum = __builtin_amdgcn_sudot4(true, 0x01010101, true, (int) q2, qsum, false);
                    qsum = __builtin_amdgcn_sudot4(true, 0x01010101, true, (int) q3, qsum, false);
                    qsum = __builtin_amdgcn_sudot4(true, 0x01010101, true, (int) q4, qsum, false);
                    qsum = __builtin_amdgcn_sudot4(true, 0x01010101, true, (int) q5, qsum, false);
                    qsum = __builtin_amdgcn_sudot4(true, 0x01010101, true, (int) q6, qsum, false);
                    qsum = __builtin_amdgcn_sudot4(true, 0x01010101, true, (int) q7, qsum, false);
                    u.x.s_xs[wg][tk][b] = ds.x * (float) qsum;
                } else {
                    u.x.s_xs[wg][tk][b] = ds.y;
                }
            } else {
                u.x.s_xd[wg][tk][b] = 0.0f; u.x.s_xs[wg][tk][b] = 0.0f;
                uint2* d2 = reinterpret_cast<uint2*>(&u.x.s_xq[wg][tk][b * 32]);
                d2[0] = make_uint2(0u, 0u); d2[1] = make_uint2(0u, 0u);
                d2[2] = make_uint2(0u, 0u); d2[3] = make_uint2(0u, 0u);
            }
        }
        __syncthreads();
        if (ch_my < nchunks) {
            ks4_accum_chunk_r97<GTYPE, MTILE>(w_my, r_ok, ch_my, kb0_my, nb_my, u.x.s_xq[wg], u.x.s_xd[wg], u.x.s_xs[wg], lw, l16, hi, acc);
        }
        __syncthreads();
    }

    // 2-step 8-wave -> 4-slot LDS reduction (keeps u.s_red tiny!)
    if (wg == 0) {
#pragma unroll
        for (int mt = 0; mt < MTILE; ++mt) {
            const int tk = mt * 16 + l16;
            if (tk < T) {
#pragma unroll
                for (int k = 0; k < 8; ++k) u.s_red[lw][tk][hi * 8 + k] = acc[mt][k];
            }
        }
    }
    __syncthreads();
    if (wg == 1) {
#pragma unroll
        for (int mt = 0; mt < MTILE; ++mt) {
            const int tk = mt * 16 + l16;
            if (tk < T) {
#pragma unroll
                for (int k = 0; k < 8; ++k) u.s_red[lw][tk][hi * 8 + k] += acc[mt][k];
            }
        }
    }
    __syncthreads();
    for (int idx = tid; idx < T * 16; idx += 256) {
        const int tk = idx >> 4;
        const int rr = idx & 15;
        if (row0 + rr < n_out) {
            out[(size_t) tk * (size_t) n_out + row0 + rr] =
                (u.s_red[0][tk][rr] + u.s_red[1][tk][rr]) + (u.s_red[2][tk][rr] + u.s_red[3][tk][rr]);
        }
    }
#else
    (void) weights; (void) xq; (void) out; (void) n_in; (void) n_out; (void) T;
#endif
}

template <int GTYPE>
static bool dispatch_type(const uint8_t* w, const Q81Block* xq, float* y,
                          int n_in, int n_out, int T, cudaStream_t s) {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) { (void) cudaGetLastError(); return false; }
    const int nchunks = ((n_in >> 5) + 7) >> 3;
    const size_t x_col_blk = (size_t) (n_in >> 5);

    static const bool use_t32 = strata::core::r9700_q4_env_sub("STRATA_R9700_Q4_DENSE_T32", true);
    static const bool use_ks8 = strata::core::r9700_q4_env_sub("STRATA_R9700_Q4_DENSE_KS8", true);
    static const bool use_ks4 = strata::core::r9700_q4_env_sub("STRATA_R9700_Q4_DENSE_KS4", true);
    static const bool use_t64 = strata::core::r9700_q4_env_sub("STRATA_R9700_Q4_DENSE_T64", true);
    if (T > 32) {
        if (use_t64 && use_ks8 && n_out >= 1024 && n_out <= 2048 && nchunks >= 8 && T <= 64) {
            const unsigned nb = (unsigned) ((n_out + 15) / 16);
            dense_i8_wmma_ks8_r97_kernel<GTYPE, 4><<<nb, 256u, 0, s>>>(w, xq, y, n_in, n_out, T);
            return cudaGetLastError() == cudaSuccess;
        }
        for (int t0 = 0; t0 < T; t0 += 32) {
            const int nt = (T - t0 > 32) ? 32 : (T - t0);
            if (!dispatch_type<GTYPE>(w, xq + (size_t) t0 * x_col_blk, y + (size_t) t0 * (size_t) n_out, n_in, n_out, nt, s))
                return false;
        }
        return true;
    }

    if (use_ks8 && n_out >= 1024 && n_out <= 2048 && nchunks >= 8 && T >= 1 && T <= 32) {
        const unsigned nb = (unsigned) ((n_out + 15) / 16);
        if (T <= 16) dense_i8_wmma_ks8_r97_kernel<GTYPE, 1><<<nb, 256u, 0, s>>>(w, xq, y, n_in, n_out, T);
        else         dense_i8_wmma_ks8_r97_kernel<GTYPE, 2><<<nb, 256u, 0, s>>>(w, xq, y, n_in, n_out, T);
        return cudaGetLastError() == cudaSuccess;
    }
    static const int ks4_max_n = strata::core::r9700_q4_env_int("STRATA_R9700_Q4_DENSE_KS4_MAX_N", 4096);
    static const int out_sk    = strata::core::r9700_q4_env_int("STRATA_R9700_Q4_DENSE_OUT_SK", 1);
    static const bool allow_split = strata::core::r9700_q4_env_sub("STRATA_R9700_Q4_DENSE_SPLITK", true);

    if (use_t32 && T > 16 && T <= 32 && n_out <= 8192) {
        int split_k = 1;
        float* part = nullptr;
        if (allow_split && n_out <= 512 && nchunks >= 4) {
            part = ensure_split_part(dev, s);
            if (part != nullptr) {
                split_k = (n_out <= 256 && nchunks >= 4) ? 4 : 2;
                if (split_k > nchunks) split_k = nchunks;
            }
        }
        const dim3 grid((unsigned) ((n_out + 15) / 16), (unsigned) split_k);
        if (split_k > 1) {
            dense_i8_wmma_ks4_t32_r97_kernel<GTYPE><<<grid, 128, 0, s>>>(w, xq, part, n_in, n_out, T, split_k);
            const unsigned rblk = (unsigned) ((T * n_out + 255) / 256);
            reduce_split_k_kernel<<<rblk, 256, 0, s>>>(part, y, n_out, T, split_k);
        } else {
            dense_i8_wmma_ks4_t32_r97_kernel<GTYPE><<<grid, 128, 0, s>>>(w, xq, y, n_in, n_out, T, 1);
        }
        return cudaGetLastError() == cudaSuccess;
    }

    for (int t0 = 0; t0 < T; t0 += 16) {
        const int nt = (T - t0 < 16) ? (T - t0) : 16;
        const Q81Block* x_sub = xq + (size_t) t0 * x_col_blk;
        float* y_sub = y + (size_t) t0 * (size_t) n_out;

        if (use_ks4 && n_out <= ks4_max_n) {
            int split_k = 1;
            float* part = nullptr;
            if (allow_split && n_out <= kMaxSplitOut) {
                if (n_out <= 512 && nchunks >= 4) {
                    part = ensure_split_part(dev, s);
                    if (part != nullptr) {
                        split_k = (n_out <= 256 && nchunks >= 4) ? 4 : 2;
                        if (split_k > nchunks) split_k = nchunks;
                    }
                } else if (n_out <= 2048 && nchunks >= 8 && out_sk > 1) {
                    part = ensure_split_part(dev, s);
                    if (part != nullptr) {
                        split_k = (out_sk > kMaxSplitK) ? kMaxSplitK : out_sk;
                        if (split_k > nchunks) split_k = nchunks;
                    }
                }
            }
            const dim3 grid((unsigned) ((n_out + 15) / 16), (unsigned) split_k);
            if (split_k > 1) {
                dense_i8_wmma_ks4_r97_kernel<GTYPE><<<grid, 128, 0, s>>>(w, x_sub, part, n_in, n_out, nt, split_k);
                const unsigned rblk = (unsigned) ((nt * n_out + 255) / 256);
                reduce_split_k_kernel<<<rblk, 256, 0, s>>>(part, y_sub, n_out, nt, split_k);
            } else {
                dense_i8_wmma_ks4_r97_kernel<GTYPE><<<grid, 128, 0, s>>>(w, x_sub, y_sub, n_in, n_out, nt, 1);
            }
            continue;
        }

        int split_k = 1;
        float* part = nullptr;
        if (allow_split && n_out <= kMaxSplitOut && ((n_out <= 512 && nchunks >= 4) || (n_out <= 2048 && nchunks >= 8))) {
            part = ensure_split_part(dev, s);
            if (part != nullptr) {
                if (n_out <= 256 && nchunks >= 8) split_k = 8;
                else if (n_out <= 512) split_k = 4;
                else split_k = (nchunks >= 16) ? 4 : 2;
                if (split_k > nchunks) split_k = nchunks;
            }
        }

        if (split_k > 1) {
            const dim3 grid((unsigned) ((n_out + 63) / 64), (unsigned) split_k);
            dense_i8_wmma_r97_kernel<GTYPE, 4><<<grid, 128, 0, s>>>(w, x_sub, part, n_in, n_out, nt, split_k);
            const unsigned rblk = (unsigned) ((nt * n_out + 255) / 256);
            reduce_split_k_kernel<<<rblk, 256, 0, s>>>(part, y_sub, n_out, nt, split_k);
        } else if (n_out <= 512) {
            const dim3 grid((unsigned) ((n_out + 15) / 16), 1u);
            dense_i8_wmma_r97_kernel<GTYPE, 1><<<grid, 32, 0, s>>>(w, x_sub, y_sub, n_in, n_out, nt, 1);
        } else if (n_out <= 2048) {
            const dim3 grid((unsigned) ((n_out + 31) / 32), 1u);
            dense_i8_wmma_r97_kernel<GTYPE, 2><<<grid, 64, 0, s>>>(w, x_sub, y_sub, n_in, n_out, nt, 1);
        } else {
            const dim3 grid((unsigned) ((n_out + 63) / 64), 1u);
            dense_i8_wmma_r97_kernel<GTYPE, 4><<<grid, 128, 0, s>>>(w, x_sub, y_sub, n_in, n_out, nt, 1);
        }
    }
    return cudaGetLastError() == cudaSuccess;
}


// ---- Phase 4F-Final: Single-Pass Sequential-Weight 0-ULP Exact-Tree INT8 WMMA IQ4_XS Kernel (gfx1201) ----
// Matches Q4=1 ks4's sequential single-read weight loop (100% cache-line utilization, ZERO weight re-reads!)
// with NGRP=2 (256t = 32 rows/CTA for n_out>=4096 -> 2x less L2 x traffic!) and NGRP=1 (128t = 16 rows/CTA
// for n_out<=2048 -> 128 CTAs on 64-CU R9700!).
// Fused (gw, gw+4) shuffle loop packs (ls_a, ls_b) and shares d_all -> 16 shuffles/sb (50% fewer shuffles!),
// exact 4-warp + warp_sum(xor 16,8,4,2,1) binary tree with v0 barrier -> 0.000000 ULP vs T=1 native_mmvq!

template <int N_IN, int NGRP>
__global__ void __launch_bounds__(NGRP * 128, 2) dense_i8_wmma_iq4xs_exact_r97_kernel(
    const uint8_t* __restrict__ weights, const Q81Block* __restrict__ xq,
    float* __restrict__ out, int n_out, int T) {
#if R97_DENSE_HAS_WMMA
    static_assert(N_IN == 2048 || N_IN == 4096, "IQ4_XS exact WMMA supports n_in 2048 or 4096");
    static_assert(NGRP == 1 || NGRP == 2, "IQ4_XS exact WMMA supports NGRP=1 or 2");
    constexpr int NTHREADS = NGRP * 128;
    constexpr int NB32     = N_IN >> 5;
    constexpr int NSB      = N_IN >> 8;
    constexpr int NW4      = NSB / 4;   // 2 for 2048, 4 for 4096
    constexpr size_t RBYTES = (size_t) NSB * 136u;

    __shared__ union {
        struct {
            __align__(16) int8_t s_xq[2][16][kActPad];  // 8,448 B
            float s_xd[2][16][8];                       // 1,024 B -> 9,472 B
        } x;
        float s_red[NGRP][4][16][16];                   // 4,096 B (NGRP=1) or 8,192 B (NGRP=2)
    } u;

    const int tid  = (int) threadIdx.x;
    const int wave = tid >> 5;
    const int grp  = wave >> 2;  // 0 or 1
    const int gw   = wave & 3;   // 0..3 -> owns sub-blocks b_a = gw, b_b = gw + 4!
    const int lane = tid & 31;
    const int l16  = lane & 15;
    const int hi   = lane >> 4;
    const int row0 = ((int) blockIdx.x * NGRP + grp) * 16;
    const int r_my = row0 + l16;
    const bool r_ok = (r_my < n_out);
    const uint8_t* w_my = r_ok ? (weights + (size_t) r_my * RBYTES) : nullptr;

    // Zero pad inactive tokens (tk >= T) once in both ping-pong buffers
    if (T < 16) {
        for (int i = tid; i < 16 * 32; i += NTHREADS) {
            const int tk = i >> 5;
            const int c8 = i & 31;
            if (tk >= T) {
                *reinterpret_cast<uint2*>(&u.x.s_xq[0][tk][c8 * 8]) = make_uint2(0u, 0u);
                *reinterpret_cast<uint2*>(&u.x.s_xq[1][tk][c8 * 8]) = make_uint2(0u, 0u);
            }
        }
        for (int i = tid; i < 128; i += NTHREADS) {
            const int tk = i >> 3;
            const int b  = i & 7;
            if (tk >= T) { u.x.s_xd[0][tk][b] = 0.0f; u.x.s_xd[1][tk][b] = 0.0f; }
        }
    }

    auto stage_ch = [&](int ch, int buf) {
        if constexpr (NGRP == 2) {
            const int st_blk  = tid >> 1;
            const int st_half = tid & 1;
            const int st_tk   = st_blk >> 3;
            const int st_b    = st_blk & 7;
            if (st_tk < T) {
                const Q81Block& xb = xq[(size_t) st_tk * NB32 + (size_t) ((ch << 3) + st_b)];
                if (st_half == 0) u.x.s_xd[buf][st_tk][st_b] = __low2float(xb.ds);
                const uint32_t* s32 = reinterpret_cast<const uint32_t*>(xb.qs) + st_half * 4;
                uint2* d2 = reinterpret_cast<uint2*>(&u.x.s_xq[buf][st_tk][st_b * 32 + st_half * 16]);
                d2[0] = make_uint2(s32[0], s32[1]);
                d2[1] = make_uint2(s32[2], s32[3]);
            }
        } else {
            const int st_tk = tid >> 3;
            const int st_b  = tid & 7;
            if (st_tk < T) {
                const Q81Block& xb = xq[(size_t) st_tk * NB32 + (size_t) ((ch << 3) + st_b)];
                u.x.s_xd[buf][st_tk][st_b] = __low2float(xb.ds);
                const uint32_t* s32 = reinterpret_cast<const uint32_t*>(xb.qs);
                uint2* d2 = reinterpret_cast<uint2*>(&u.x.s_xq[buf][st_tk][st_b * 32]);
                d2[0] = make_uint2(s32[0], s32[1]);
                d2[1] = make_uint2(s32[2], s32[3]);
                d2[2] = make_uint2(s32[4], s32[5]);
                d2[3] = make_uint2(s32[6], s32[7]);
            }
        }
    };

    float b0_a[8], b1_a[8], b0_b[8], b1_b[8];
#pragma unroll
    for (int k = 0; k < 8; ++k) { b0_a[k] = 0.0f; b1_a[k] = 0.0f; b0_b[k] = 0.0f; b1_b[k] = 0.0f; }

    constexpr int kChBase[4] = {0, 2, 1, 3};
    int step = 0;
    stage_ch(kChBase[0], 0);
    __syncthreads();

#pragma unroll 1
    for (int g4 = 0; g4 < 4; ++g4) {
        const int cb = kChBase[g4];
        float p_a[8], p_b[8];
#pragma unroll 1
        for (int w4 = 0; w4 < NW4; ++w4) {
            const int cur_buf  = step & 1;
            const int nxt_step = step + 1;
            if (nxt_step < NSB) {
                const int ng4 = (NW4 == 2) ? (nxt_step >> 1) : (nxt_step >> 2);
                const int nw4 = (NW4 == 2) ? (nxt_step & 1)  : (nxt_step & 3);
                stage_ch(kChBase[ng4] + (nw4 << 2), nxt_step & 1);
            }
            const int ch = cb + (w4 << 2);
            const uint8_t* blk = r_ok ? (w_my + (size_t) ch * 136u) : nullptr;
            const float d_all_my = r_ok ? ld_fp16_b2(blk) : 0.0f;
            const uint16_t sh = r_ok ? *reinterpret_cast<const uint16_t*>(blk + 2) : (uint16_t) 0u;
            const uint32_t sl = r_ok ? ld32_u(blk + 4) : 0u;
            const int ba = gw, bb = gw + 4;
            const uint32_t ls_au = ((sl >> (4 * ba)) & 0x0Fu) | (((sh >> (2 * ba)) & 3u) << 4);
            const uint32_t ls_bu = ((sl >> (4 * bb)) & 0x0Fu) | (((sh >> (2 * bb)) & 3u) << 4);
            const uint32_t ls_ab_my = r_ok ? (ls_au | (ls_bu << 8)) : (32u | (32u << 8));

            const uint2 ra = r_ok ? ld64_u(blk + 8 + ba * 16 + hi * 8) : make_uint2(0u, 0u);
            const uint2 w0a = iq4nl_lut8(ra.x), w1a = iq4nl_lut8(ra.y);
            const int2 bv0a = *reinterpret_cast<const int2*>(&u.x.s_xq[cur_buf][l16][ba * 32 + hi * 8]);
            const int2 bv1a = *reinterpret_cast<const int2*>(&u.x.s_xq[cur_buf][l16][ba * 32 + 16 + hi * 8]);
            i32x8_t dota = {0, 0, 0, 0, 0, 0, 0, 0};
            dota = wmma_s8(i8x8_t{(int) w0a.x, (int) w1a.x}, i8x8_t{bv0a.x, bv0a.y}, dota);
            dota = wmma_s8(i8x8_t{(int) w0a.y, (int) w1a.y}, i8x8_t{bv1a.x, bv1a.y}, dota);

            const uint2 rb = r_ok ? ld64_u(blk + 8 + bb * 16 + hi * 8) : make_uint2(0u, 0u);
            const uint2 w0b = iq4nl_lut8(rb.x), w1b = iq4nl_lut8(rb.y);
            const int2 bv0b = *reinterpret_cast<const int2*>(&u.x.s_xq[cur_buf][l16][bb * 32 + hi * 8]);
            const int2 bv1b = *reinterpret_cast<const int2*>(&u.x.s_xq[cur_buf][l16][bb * 32 + 16 + hi * 8]);
            i32x8_t dotb = {0, 0, 0, 0, 0, 0, 0, 0};
            dotb = wmma_s8(i8x8_t{(int) w0b.x, (int) w1b.x}, i8x8_t{bv0b.x, bv0b.y}, dotb);
            dotb = wmma_s8(i8x8_t{(int) w0b.y, (int) w1b.y}, i8x8_t{bv1b.x, bv1b.y}, dotb);

            const float dxa = u.x.s_xd[cur_buf][l16][ba];
            const float dxb = u.x.s_xd[cur_buf][l16][bb];
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                const float d_all    = __shfl_sync(0xFFFFFFFFu, d_all_my, hi * 8 + k);
                const uint32_t ls_ab = __shfl_sync(0xFFFFFFFFu, ls_ab_my, hi * 8 + k);
                const int ls_a = (int) (ls_ab & 0xFFu) - 32;
                const int ls_b = (int) ((ls_ab >> 8) & 0xFFu) - 32;
                const float va = __fadd_rn(0.0f, __fmul_rn(__fmul_rn(d_all, dxa), (float) (dota[k] * ls_a)));
                const float vb = __fadd_rn(0.0f, __fmul_rn(__fmul_rn(d_all, dxb), (float) (dotb[k] * ls_b)));
                p_a[k] = (w4 == 0) ? va : __fadd_rn(p_a[k], va);
                p_b[k] = (w4 == 0) ? vb : __fadd_rn(p_b[k], vb);
            }

            step = nxt_step;
            __syncthreads();
        }
        if (g4 == 0) {
#pragma unroll
            for (int k = 0; k < 8; ++k) { b0_a[k] = p_a[k]; b0_b[k] = p_b[k]; }
        } else if (g4 == 1) {
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                b0_a[k] = __fadd_rn(b0_a[k], p_a[k]);
                b0_b[k] = __fadd_rn(b0_b[k], p_b[k]);
            }
        } else if (g4 == 2) {
#pragma unroll
            for (int k = 0; k < 8; ++k) { b1_a[k] = p_a[k]; b1_b[k] = p_b[k]; }
        } else {
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                b1_a[k] = __fadd_rn(b1_a[k], p_a[k]);
                b1_b[k] = __fadd_rn(b1_b[k], p_b[k]);
            }
        }
    }

    // Write d_gw = C(gw) + C(gw+4) into u.s_red[grp][gw][tk][rr]
    if (l16 < T) {
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const float ca = __fadd_rn(b0_a[k], b1_a[k]);
            const float cb = __fadd_rn(b0_b[k], b1_b[k]);
            u.s_red[grp][gw][l16][hi * 8 + k] = __fadd_rn(ca, cb);
        }
    }
    __syncthreads();

    const int g_tid = tid & 127;
    for (int idx = g_tid; idx < T * 16; idx += 128) {
        const int tk = idx >> 4;
        const int rr = idx & 15;
        if (row0 + rr < n_out) {
            const float e0 = __fadd_rn(u.s_red[grp][0][tk][rr], u.s_red[grp][2][tk][rr]);
            const float e1 = __fadd_rn(u.s_red[grp][1][tk][rr], u.s_red[grp][3][tk][rr]);
            out[(size_t) tk * (size_t) n_out + row0 + rr] = __fadd_rn(e0, e1);
        }
    }
#else
    (void) weights; (void) xq; (void) out; (void) n_out; (void) T;
#endif
}


// ---- Phase 3 Exact-Mode MTILE=2 (T=17..32) Single-Pass 0-ULP INT8 WMMA IQ4_XS Kernel ----
template <int N_IN>
__global__ void __launch_bounds__(128, 2) dense_i8_wmma_iq4xs_exact_t32_r97_kernel(
    const uint8_t* __restrict__ weights, const Q81Block* __restrict__ xq,
    float* __restrict__ out, int n_out, int T) {
#if R97_DENSE_HAS_WMMA
    static_assert(N_IN == 2048 || N_IN == 4096, "IQ4_XS exact T32 supports n_in 2048 or 4096");
    constexpr int NB32 = N_IN >> 5;
    constexpr int NSB  = N_IN >> 8;
    constexpr int NW4  = NSB / 4;
    constexpr size_t RBYTES = (size_t) NSB * 136u;

    __shared__ union {
        struct {
            __align__(16) int8_t s_xq[32][kActPad];
            float s_xd[32][8];
        } x;
        float s_red[4][32][16];
    } u;

    const int tid  = (int) threadIdx.x;
    const int gw   = tid >> 5;
    const int lane = tid & 31;
    const int l16  = lane & 15;
    const int hi   = lane >> 4;
    const int row0 = (int) blockIdx.x * 16;
    const int r_my = row0 + l16;
    const bool r_ok = (r_my < n_out);
    const uint8_t* w_my = r_ok ? (weights + (size_t) r_my * RBYTES) : nullptr;

    if (T < 32) {
        for (int i = tid; i < 32 * 32; i += 128) {
            const int tk = i >> 5;
            if (tk >= T) *reinterpret_cast<uint2*>(&u.x.s_xq[tk][(i & 31) * 8]) = make_uint2(0u, 0u);
        }
        for (int i = tid; i < 256; i += 128) {
            const int tk = i >> 3;
            if (tk >= T) u.x.s_xd[tk][i & 7] = 0.0f;
        }
    }

    auto stage_ch = [&](int ch) {
        for (int idx = tid; idx < 32 * 8; idx += 128) {
            const int tk = idx >> 3;
            const int b  = idx & 7;
            if (tk < T) {
                const Q81Block& xb = xq[(size_t) tk * NB32 + (size_t) ((ch << 3) + b)];
                u.x.s_xd[tk][b] = __low2float(xb.ds);
                const uint32_t* s32 = reinterpret_cast<const uint32_t*>(xb.qs);
                uint2* d2 = reinterpret_cast<uint2*>(&u.x.s_xq[tk][b * 32]);
                d2[0] = make_uint2(s32[0], s32[1]);
                d2[1] = make_uint2(s32[2], s32[3]);
                d2[2] = make_uint2(s32[4], s32[5]);
                d2[3] = make_uint2(s32[6], s32[7]);
            }
        }
    };

    float b0_a[2][8], b1_a[2][8], b0_b[2][8], b1_b[2][8];
#pragma unroll
    for (int mt = 0; mt < 2; ++mt)
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            b0_a[mt][k] = 0.0f; b1_a[mt][k] = 0.0f; b0_b[mt][k] = 0.0f; b1_b[mt][k] = 0.0f;
        }

    constexpr int kChBase[4] = {0, 2, 1, 3};
#pragma unroll 1
    for (int g4 = 0; g4 < 4; ++g4) {
        const int cb = kChBase[g4];
        float p_a[2][8], p_b[2][8];
#pragma unroll 1
        for (int w4 = 0; w4 < NW4; ++w4) {
            const int ch = cb + (w4 << 2);
            stage_ch(ch);
            __syncthreads();

            const uint8_t* blk = r_ok ? (w_my + (size_t) ch * 136u) : nullptr;
            const float d_all_my = r_ok ? ld_fp16_b2(blk) : 0.0f;
            const uint16_t sh = r_ok ? *reinterpret_cast<const uint16_t*>(blk + 2) : (uint16_t) 0u;
            const uint32_t sl = r_ok ? ld32_u(blk + 4) : 0u;
            const int ba = gw, bb = gw + 4;
            const uint32_t ls_au = ((sl >> (4 * ba)) & 0x0Fu) | (((sh >> (2 * ba)) & 3u) << 4);
            const uint32_t ls_bu = ((sl >> (4 * bb)) & 0x0Fu) | (((sh >> (2 * bb)) & 3u) << 4);
            const uint32_t ls_ab_my = r_ok ? (ls_au | (ls_bu << 8)) : (32u | (32u << 8));

            const uint2 ra = r_ok ? ld64_u(blk + 8 + ba * 16 + hi * 8) : make_uint2(0u, 0u);
            const uint2 w0a = iq4nl_lut8(ra.x), w1a = iq4nl_lut8(ra.y);
            const uint2 rb = r_ok ? ld64_u(blk + 8 + bb * 16 + hi * 8) : make_uint2(0u, 0u);
            const uint2 w0b = iq4nl_lut8(rb.x), w1b = iq4nl_lut8(rb.y);

            float d_sh[8];
            int lsa_sh[8], lsb_sh[8];
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                d_sh[k] = __shfl_sync(0xFFFFFFFFu, d_all_my, hi * 8 + k);
                const uint32_t ls_ab = __shfl_sync(0xFFFFFFFFu, ls_ab_my, hi * 8 + k);
                lsa_sh[k] = (int) (ls_ab & 0xFFu) - 32;
                lsb_sh[k] = (int) ((ls_ab >> 8) & 0xFFu) - 32;
            }

#pragma unroll
            for (int mt = 0; mt < 2; ++mt) {
                const int tk = mt * 16 + l16;
                const int2 bv0a = *reinterpret_cast<const int2*>(&u.x.s_xq[tk][ba * 32 + hi * 8]);
                const int2 bv1a = *reinterpret_cast<const int2*>(&u.x.s_xq[tk][ba * 32 + 16 + hi * 8]);
                i32x8_t dota = {0, 0, 0, 0, 0, 0, 0, 0};
                dota = wmma_s8(i8x8_t{(int) w0a.x, (int) w1a.x}, i8x8_t{bv0a.x, bv0a.y}, dota);
                dota = wmma_s8(i8x8_t{(int) w0a.y, (int) w1a.y}, i8x8_t{bv1a.x, bv1a.y}, dota);

                const int2 bv0b = *reinterpret_cast<const int2*>(&u.x.s_xq[tk][bb * 32 + hi * 8]);
                const int2 bv1b = *reinterpret_cast<const int2*>(&u.x.s_xq[tk][bb * 32 + 16 + hi * 8]);
                i32x8_t dotb = {0, 0, 0, 0, 0, 0, 0, 0};
                dotb = wmma_s8(i8x8_t{(int) w0b.x, (int) w1b.x}, i8x8_t{bv0b.x, bv0b.y}, dotb);
                dotb = wmma_s8(i8x8_t{(int) w0b.y, (int) w1b.y}, i8x8_t{bv1b.x, bv1b.y}, dotb);

                const float dxa = u.x.s_xd[tk][ba];
                const float dxb = u.x.s_xd[tk][bb];
#pragma unroll
                for (int k = 0; k < 8; ++k) {
                    const float va = __fadd_rn(0.0f, __fmul_rn(__fmul_rn(d_sh[k], dxa), (float) (dota[k] * lsa_sh[k])));
                    const float vb = __fadd_rn(0.0f, __fmul_rn(__fmul_rn(d_sh[k], dxb), (float) (dotb[k] * lsb_sh[k])));
                    p_a[mt][k] = (w4 == 0) ? va : __fadd_rn(p_a[mt][k], va);
                    p_b[mt][k] = (w4 == 0) ? vb : __fadd_rn(p_b[mt][k], vb);
                }
            }
            __syncthreads();
        }
        if (g4 == 0) {
#pragma unroll
            for (int mt = 0; mt < 2; ++mt)
#pragma unroll
                for (int k = 0; k < 8; ++k) { b0_a[mt][k] = p_a[mt][k]; b0_b[mt][k] = p_b[mt][k]; }
        } else if (g4 == 1) {
#pragma unroll
            for (int mt = 0; mt < 2; ++mt)
#pragma unroll
                for (int k = 0; k < 8; ++k) {
                    b0_a[mt][k] = __fadd_rn(b0_a[mt][k], p_a[mt][k]);
                    b0_b[mt][k] = __fadd_rn(b0_b[mt][k], p_b[mt][k]);
                }
        } else if (g4 == 2) {
#pragma unroll
            for (int mt = 0; mt < 2; ++mt)
#pragma unroll
                for (int k = 0; k < 8; ++k) { b1_a[mt][k] = p_a[mt][k]; b1_b[mt][k] = p_b[mt][k]; }
        } else {
#pragma unroll
            for (int mt = 0; mt < 2; ++mt)
#pragma unroll
                for (int k = 0; k < 8; ++k) {
                    b1_a[mt][k] = __fadd_rn(b1_a[mt][k], p_a[mt][k]);
                    b1_b[mt][k] = __fadd_rn(b1_b[mt][k], p_b[mt][k]);
                }
        }
    }

#pragma unroll
    for (int mt = 0; mt < 2; ++mt) {
        const int tk = mt * 16 + l16;
        if (tk < T) {
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                const float ca = __fadd_rn(b0_a[mt][k], b1_a[mt][k]);
                const float cb = __fadd_rn(b0_b[mt][k], b1_b[mt][k]);
                u.s_red[gw][tk][hi * 8 + k] = __fadd_rn(ca, cb);
            }
        }
    }
    __syncthreads();

    for (int idx = tid; idx < T * 16; idx += 128) {
        const int tk = idx >> 4;
        const int rr = idx & 15;
        if (row0 + rr < n_out) {
            const float e0 = __fadd_rn(u.s_red[0][tk][rr], u.s_red[2][tk][rr]);
            const float e1 = __fadd_rn(u.s_red[1][tk][rr], u.s_red[3][tk][rr]);
            out[(size_t) tk * (size_t) n_out + row0 + rr] = __fadd_rn(e0, e1);
        }
    }
#else
    (void) weights; (void) xq; (void) out; (void) n_out; (void) T;
#endif
}

// ---- Phase 3 v2: High-Bandwidth 0-ULP Exact-Tree INT8 WMMA Q5_K & Q4_K Kernel (n_in=2048/4096, MTILE=1/2, T=4..32) ----
// Hoists dm/scales decode & half2->float2 conversion outside (qi, mt), ping-pongs s_xq for N_IN=2048 (1 barrier/sb!),
// and preserves exact native_mmvq_multi_kernel<Q5K/Q4K, NC, 4, 2> warp-ascending + XOR-16,8,4,2,1 reduction (0 ULP, PRIV=0).
template <int N_IN, bool IS_Q5K, int MTILE>
__global__ void __launch_bounds__(256, (MTILE == 1 ? 2 : 1)) dense_i8_wmma_q45k_exact_r97_kernel(
    const uint8_t* __restrict__ weights, const Q81Block* __restrict__ xq,
    float* __restrict__ out, int n_out, int T) {
#if R97_DENSE_HAS_WMMA
    static_assert(N_IN == 2048 || N_IN == 4096, "Q4K/Q5K exact WMMA supports n_in 2048 or 4096");
    static_assert(MTILE == 1 || MTILE == 2, "MTILE must be 1 or 2");
    constexpr int kRows = MTILE * 16;
    constexpr int NB32  = N_IN >> 5;
    constexpr int NSB   = N_IN >> 8;
    constexpr int NITER = NSB >> 3;      // 1 for 2048, 2 for 4096
    constexpr int NBUF  = (N_IN == 2048) ? 2 : 1;
    constexpr size_t BSZ = IS_Q5K ? 176u : 144u;
    constexpr size_t RBYTES = (size_t) NSB * BSZ;

    __shared__ union {
        struct {
            __align__(8) int8_t s_xq[NBUF][NITER][kRows][kActPad];
            float s_xd[NBUF][NITER][kRows][8];
            int16_t s_xsum[NBUF][NITER][kRows][8][4];
        } x;
        float s_red[4][4][16][16];
    } u;

    const int tid  = (int) threadIdx.x;
    const int wave = tid >> 5;
    const int j    = wave >> 1;
    const int qp   = wave & 1;
    const int lane = tid & 31;
    const int l16  = lane & 15;
    const int hi   = lane >> 4;
    const int row0 = (int) blockIdx.x * 16;
    const int r_my = row0 + l16;
    const bool r_ok = (r_my < n_out);
    const uint8_t* w_my = r_ok ? (weights + (size_t) r_my * RBYTES) : nullptr;

    if (T < kRows) {
#pragma unroll
        for (int buf = 0; buf < NBUF; ++buf) {
#pragma unroll
            for (int it = 0; it < NITER; ++it) {
                for (int i = tid; i < kRows * 32; i += 256) {
                    const int tk = i >> 5;
                    if (tk >= T) *reinterpret_cast<uint2*>(&u.x.s_xq[buf][it][tk][(i & 31) * 8]) = make_uint2(0u, 0u);
                }
                for (int i = tid; i < kRows * 8; i += 256) {
                    const int tk = i >> 3;
                    const int b  = i & 7;
                    if (tk >= T) {
                        u.x.s_xd[buf][it][tk][b] = 0.0f;
                        u.x.s_xsum[buf][it][tk][b][0] = 0; u.x.s_xsum[buf][it][tk][b][1] = 0;
                        u.x.s_xsum[buf][it][tk][b][2] = 0; u.x.s_xsum[buf][it][tk][b][3] = 0;
                    }
                }
            }
        }
    }

    auto stage_sb = [&](int ch_base, int buf) {
#pragma unroll
        for (int it = 0; it < NITER; ++it) {
            const int ch = ch_base + (it << 3);
            for (int idx = tid; idx < kRows * 8; idx += 256) {
                const int tk = idx >> 3;
                const int b  = idx & 7;
                if (tk < T) {
                    const Q81Block& xb = xq[(size_t) tk * NB32 + (size_t) ((ch << 3) + b)];
                    u.x.s_xd[buf][it][tk][b] = __low2float(xb.ds);
                    const uint32_t* s32 = reinterpret_cast<const uint32_t*>(xb.qs);
                    uint2* d2 = reinterpret_cast<uint2*>(&u.x.s_xq[buf][it][tk][b * 32]);
#pragma unroll
                    for (int q4 = 0; q4 < 4; ++q4) {
                        const uint32_t u0 = s32[q4];
                        const uint32_t u1 = s32[q4 + 4];
                        d2[q4] = make_uint2(u0, u1);
                        const int s0 = __builtin_amdgcn_sudot4(true, 0x01010101, true, (int) u0, 0, false);
                        const int s1 = __builtin_amdgcn_sudot4(true, 0x01010101, true, (int) u1, s0, false);
                        u.x.s_xsum[buf][it][tk][b][q4] = (int16_t) s1;
                    }
                }
            }
        }
    };

    float acc_e[MTILE][2][8];
    float acc_o[MTILE][2][8];
#pragma unroll
    for (int mt = 0; mt < MTILE; ++mt)
#pragma unroll
        for (int qi = 0; qi < 2; ++qi)
#pragma unroll
            for (int k = 0; k < 8; ++k) { acc_e[mt][qi][k] = 0.0f; acc_o[mt][qi][k] = 0.0f; }

    const int b0 = 2 * j;
    const int jm = j & 1;
    const uint32_t j_hi = (uint32_t) (-int32_t(j >= 2));

    if constexpr (NBUF == 2) {
        stage_sb(0, 0);
        __syncthreads();
    }

#pragma unroll 1
    for (int step = 0; step < 8; ++step) {
        const int w  = step >> 1;
        const int eo = step & 1;
        const int buf = (NBUF == 2) ? (step & 1) : 0;
        if constexpr (NBUF == 2) {
            if (step + 1 < 8) stage_sb(step + 1, (step + 1) & 1);
        } else {
            stage_sb(step, 0);
            __syncthreads();
        }

        // Hoist per-superblock dm & scales decode + shuffle ONCE across both qi=0,1 and all MTILE!
        float dmx[NITER][8], dmy[NITER][8];
        uint32_t scm_sh[NITER][8];
#pragma unroll
        for (int it = 0; it < NITER; ++it) {
            const int ch = step + (it << 3);
            const uint8_t* blk = r_ok ? (w_my + (size_t) ch * BSZ) : nullptr;
            uint32_t dm_my = 0u, scm_my = 0u;
            if (r_ok) {
                dm_my = ld32_u(blk);
                const uint16_t* sc16 = reinterpret_cast<const uint16_t*>(blk + 4);
                const uint32_t s0 = sc16[jm];
                const uint32_t s2 = sc16[jm + 2];
                const uint32_t s4 = sc16[jm + 4];
                const uint16_t aux0 = (uint16_t) (((s0 & 0x3f3fu) & ~j_hi) |
                                      ((((s4 >> 0) & 0x0f0fu) | ((s0 & 0xc0c0u) >> 2)) & j_hi));
                const uint16_t aux1 = (uint16_t) (((s2 & 0x3f3fu) & ~j_hi) |
                                      ((((s4 >> 4) & 0x0f0fu) | ((s2 & 0xc0c0u) >> 2)) & j_hi));
                scm_my = (uint32_t) aux0 | ((uint32_t) aux1 << 16);
            }
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                const uint32_t dmp = __shfl_sync(0xFFFFFFFFu, dm_my, hi * 8 + k);
                const float2 dmf = __half22float2(*reinterpret_cast<const half2*>(&dmp));
                dmx[it][k] = dmf.x;
                dmy[it][k] = dmf.y;
                scm_sh[it][k] = __shfl_sync(0xFFFFFFFFu, scm_my, hi * 8 + k);
            }
        }

#pragma unroll
        for (int qi = 0; qi < 2; ++qi) {
            const int q4 = qp * 2 + qi;
            float sum_w[MTILE][8];

#pragma unroll
            for (int it = 0; it < NITER; ++it) {
                const int ch = step + (it << 3);
                const uint8_t* blk = r_ok ? (w_my + (size_t) ch * BSZ) : nullptr;
                uint32_t a0_0 = 0u, a0_1 = 0u, a1_0 = 0u, a1_1 = 0u;
                if (r_ok && hi == 0) {
                    const uint8_t* ql_p = blk + (IS_Q5K ? 48 : 16) + 16 * b0 + 4 * q4;
                    const uint32_t vl0 = ld32_u(ql_p);
                    const uint32_t vl1 = ld32_u(ql_p + 16);
                    a0_0 = vl0 & 0x0f0f0f0fu;
                    a0_1 = vl1 & 0x0f0f0f0fu;
                    a1_0 = (vl0 >> 4) & 0x0f0f0f0fu;
                    a1_1 = (vl1 >> 4) & 0x0f0f0f0fu;
                    if constexpr (IS_Q5K) {
                        const uint8_t* qh_p = blk + 16 + 4 * q4;
                        const uint32_t vh0 = ld32_u(qh_p) >> b0;
                        const uint32_t vh1 = ld32_u(qh_p + 16) >> b0;
                        a0_0 |= (vh0 << 4) & 0x10101010u;
                        a0_1 |= (vh1 << 4) & 0x10101010u;
                        a1_0 |= ((vh0 >> 1) << 4) & 0x10101010u;
                        a1_1 |= ((vh1 >> 1) << 4) & 0x10101010u;
                    }
                }

#pragma unroll
                for (int mt = 0; mt < MTILE; ++mt) {
                    const int tk = mt * 16 + l16;
                    const int2 b0v = (hi == 0) ? *reinterpret_cast<const int2*>(&u.x.s_xq[buf][it][tk][(b0 + 0) * 32 + q4 * 8]) : make_int2(0, 0);
                    const int2 b1v = (hi == 0) ? *reinterpret_cast<const int2*>(&u.x.s_xq[buf][it][tk][(b0 + 1) * 32 + q4 * 8]) : make_int2(0, 0);
                    i32x8_t dot0 = {0, 0, 0, 0, 0, 0, 0, 0};
                    i32x8_t dot1 = {0, 0, 0, 0, 0, 0, 0, 0};
                    dot0 = wmma_s8(i8x8_t{(int) a0_0, (int) a0_1}, i8x8_t{b0v.x, b0v.y}, dot0);
                    dot1 = wmma_s8(i8x8_t{(int) a1_0, (int) a1_1}, i8x8_t{b1v.x, b1v.y}, dot1);

                    const float d8_0 = u.x.s_xd[buf][it][tk][b0 + 0];
                    const float d8_1 = u.x.s_xd[buf][it][tk][b0 + 1];
                    const int s8_0 = (int) u.x.s_xsum[buf][it][tk][b0 + 0][q4];
                    const int s8_1 = (int) u.x.s_xsum[buf][it][tk][b0 + 1][q4];

#pragma unroll
                    for (int k = 0; k < 8; ++k) {
                        const uint32_t sc_pack = scm_sh[it][k];
                        const int sc0 = (int) (sc_pack & 0xFFu);
                        const int sc1 = (int) ((sc_pack >> 8) & 0xFFu);
                        const int m0  = (int) ((sc_pack >> 16) & 0xFFu);
                        const int m1  = (int) ((sc_pack >> 24) & 0xFFu);
                        float sumf_d = 0.0f;
                        float sumf_m = 0.0f;
                        sumf_d += d8_0 * (float) (dot0[k] * sc0);
                        sumf_m += d8_0 * (float) (s8_0 * m0);
                        sumf_d += d8_1 * (float) (dot1[k] * sc1);
                        sumf_m += d8_1 * (float) (s8_1 * m1);
                        const float val = dmx[it][k] * sumf_d - dmy[it][k] * sumf_m;
                        sum_w[mt][k] = (it == 0) ? val : __fadd_rn(sum_w[mt][k], val);
                    }
                }
            }

            if (eo == 0) {
#pragma unroll
                for (int mt = 0; mt < MTILE; ++mt)
#pragma unroll
                    for (int k = 0; k < 8; ++k)
                        acc_e[mt][qi][k] = (w == 0) ? sum_w[mt][k] : __fadd_rn(acc_e[mt][qi][k], sum_w[mt][k]);
            } else {
#pragma unroll
                for (int mt = 0; mt < MTILE; ++mt)
#pragma unroll
                    for (int k = 0; k < 8; ++k)
                        acc_o[mt][qi][k] = (w == 0) ? sum_w[mt][k] : __fadd_rn(acc_o[mt][qi][k], sum_w[mt][k]);
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int mt = 0; mt < MTILE; ++mt) {
        const int tk = mt * 16 + l16;
        if (tk < T) {
#pragma unroll
            for (int qi = 0; qi < 2; ++qi) {
                const int q4 = qp * 2 + qi;
#pragma unroll
                for (int k = 0; k < 8; ++k) {
                    u.s_red[j][q4][l16][hi * 8 + k] = __fadd_rn(acc_e[mt][qi][k], acc_o[mt][qi][k]);
                }
            }
        }
        __syncthreads();

        const int tk_end = (T - mt * 16 < 16) ? (T - mt * 16) : 16;
        if (tk_end > 0) {
            for (int idx = tid; idx < tk_end * 16; idx += 256) {
                const int t16 = idx >> 4;
                const int rr  = idx & 15;
                if (row0 + rr < n_out) {
                    float s4[4];
#pragma unroll
                    for (int q4 = 0; q4 < 4; ++q4) {
                        const float s8_0 = __fadd_rn(u.s_red[0][q4][t16][rr], u.s_red[2][q4][t16][rr]);
                        const float s8_1 = __fadd_rn(u.s_red[1][q4][t16][rr], u.s_red[3][q4][t16][rr]);
                        s4[q4] = __fadd_rn(s8_0, s8_1);
                    }
                    const float s2_0 = __fadd_rn(s4[0], s4[2]);
                    const float s2_1 = __fadd_rn(s4[1], s4[3]);
                    out[(size_t) (mt * 16 + t16) * (size_t) n_out + row0 + rr] = __fadd_rn(s2_0, s2_1);
                }
            }
        }
        if constexpr (MTILE == 2) {
            if (mt == 0) __syncthreads();
        }
    }
#else
    (void) weights; (void) xq; (void) out; (void) n_out; (void) T;
#endif
}

// ---- Phase 3 v2b: High-Bandwidth LDS-Staged 0-ULP Exact-Tree INT8 WMMA Q8_0 Kernel (n_in=512/2048/4096, MTILE=1/2) ----
// 8 waves (256t) / 16 rows: wave = b8 (0..7). Stages all NITER slots into LDS (1 barrier/w!),
// accumulates exact warp-ascending ((((w0+w1)+w2)+w3)) across NITER in registers with PRIV=0!
template <int N_IN, int MTILE>
__global__ void __launch_bounds__(256, (MTILE == 1 ? 2 : 1)) dense_i8_wmma_q80_exact_r97_kernel(
    const uint8_t* __restrict__ weights, const Q81Block* __restrict__ xq,
    float* __restrict__ out, int n_out, int T) {
#if R97_DENSE_HAS_WMMA
    static_assert(N_IN == 512 || N_IN == 2048 || N_IN == 4096, "Q8_0 exact WMMA supports n_in 512, 2048, or 4096");
    static_assert(MTILE == 1 || MTILE == 2, "MTILE must be 1 or 2");
    constexpr int kRows  = MTILE * 16;
    constexpr int NB32   = N_IN >> 5;
    constexpr int NW_ACT = (NB32 >= 32) ? 4 : (NB32 >> 3);  // 2 for 512, 4 for 2048/4096
    constexpr int NITER  = (NB32 >= 32) ? (NB32 >> 5) : 1;  // 1 for 512, 2 for 2048, 4 for 4096
    constexpr size_t RBYTES = (size_t) NB32 * 34u;

    __shared__ union {
        struct {
            __align__(8) int8_t s_xq[NITER][kRows][kActPad];
            float s_xd[NITER][kRows][8];
        } x;
        struct {
            float s_red[8][16][16];
            float s_q4[4][16][16];
        } r;
    } u;

    const int tid  = (int) threadIdx.x;
    const int b8   = tid >> 5;          // 0..7
    const int lane = tid & 31;
    const int l16  = lane & 15;
    const int hi   = lane >> 4;
    const int row0 = (int) blockIdx.x * 16;
    const int r_my = row0 + l16;
    const bool r_ok = (r_my < n_out);
    const uint8_t* w_my = r_ok ? (weights + (size_t) r_my * RBYTES) : nullptr;

    if (T < kRows) {
#pragma unroll
        for (int st = 0; st < NITER; ++st) {
            for (int i = tid; i < kRows * 32; i += 256) {
                const int tk = i >> 5;
                if (tk >= T) *reinterpret_cast<uint2*>(&u.x.s_xq[st][tk][(i & 31) * 8]) = make_uint2(0u, 0u);
            }
            for (int i = tid; i < kRows * 8; i += 256) {
                const int tk = i >> 3;
                if (tk >= T) u.x.s_xd[st][tk][i & 7] = 0.0f;
            }
        }
    }

    auto stage_slot = [&](int slot, int kb0) {
        for (int idx = tid; idx < kRows * 8; idx += 256) {
            const int tk = idx >> 3;
            const int b  = idx & 7;
            if (tk < T) {
                const Q81Block& xb = xq[(size_t) tk * NB32 + (size_t) (kb0 + b)];
                u.x.s_xd[slot][tk][b] = __low2float(xb.ds);
                const uint32_t* s32 = reinterpret_cast<const uint32_t*>(xb.qs);
                uint2* d2 = reinterpret_cast<uint2*>(&u.x.s_xq[slot][tk][b * 32]);
                d2[0] = make_uint2(s32[0], s32[1]);
                d2[1] = make_uint2(s32[2], s32[3]);
                d2[2] = make_uint2(s32[4], s32[5]);
                d2[3] = make_uint2(s32[6], s32[7]);
            }
        }
    };

    float acc[MTILE][4][8];
#pragma unroll
    for (int mt = 0; mt < MTILE; ++mt)
#pragma unroll
        for (int q4 = 0; q4 < 4; ++q4)
#pragma unroll
            for (int k = 0; k < 8; ++k) acc[mt][q4][k] = 0.0f;

#pragma unroll 1
    for (int w = 0; w < NW_ACT; ++w) {
#pragma unroll
        for (int it = 0; it < NITER; ++it) {
            stage_slot(it, w * 8 + it * 32);
        }
        __syncthreads();

#pragma unroll
        for (int q4 = 0; q4 < 4; ++q4) {
            float sw[MTILE][8];
#pragma unroll 1
            for (int it = 0; it < NITER; ++it) {
                const uint8_t* blk = r_ok ? (w_my + (size_t) (w * 8 + it * 32 + b8) * 34u) : nullptr;
                const float dw_my = r_ok ? ld_fp16_b2(blk) : 0.0f;
                const uint2 av = (r_ok && hi == 0) ? ld64_u(blk + 2 + q4 * 8) : make_uint2(0u, 0u);
                float dw_sh[8];
#pragma unroll
                for (int k = 0; k < 8; ++k) dw_sh[k] = __shfl_sync(0xFFFFFFFFu, dw_my, hi * 8 + k);
#pragma unroll
                for (int mt = 0; mt < MTILE; ++mt) {
                    const int tk = mt * 16 + l16;
                    const int2 bv = (hi == 0) ? *reinterpret_cast<const int2*>(&u.x.s_xq[it][tk][b8 * 32 + q4 * 8]) : make_int2(0, 0);
                    i32x8_t dot = {0, 0, 0, 0, 0, 0, 0, 0};
                    dot = wmma_s8(i8x8_t{(int) av.x, (int) av.y}, i8x8_t{bv.x, bv.y}, dot);
                    const float dx = u.x.s_xd[it][tk][b8];
#pragma unroll
                    for (int k = 0; k < 8; ++k) {
                        const float val = __fmul_rn(__fmul_rn(dw_sh[k], dx), (float) dot[k]);
                        sw[mt][k] = (it == 0) ? val : __fadd_rn(sw[mt][k], val);
                    }
                }
            }
#pragma unroll
            for (int mt = 0; mt < MTILE; ++mt)
#pragma unroll
                for (int k = 0; k < 8; ++k)
                    acc[mt][q4][k] = (w == 0) ? sw[mt][k] : __fadd_rn(acc[mt][q4][k], sw[mt][k]);
        }
        __syncthreads();
    }

    // Exact XOR-16, 8, 4 (over b8=0..7) then XOR-2, 1 (over q4=0..3)
#pragma unroll
    for (int mt = 0; mt < MTILE; ++mt) {
        const int tk = mt * 16 + l16;
        const int tk_end = (T - mt * 16 < 16) ? (T - mt * 16) : 16;
        if (tk_end > 0) {
#pragma unroll
            for (int q4 = 0; q4 < 4; ++q4) {
                if (tk < T) {
#pragma unroll
                    for (int k = 0; k < 8; ++k) u.r.s_red[b8][l16][hi * 8 + k] = acc[mt][q4][k];
                }
                __syncthreads();
                for (int idx = tid; idx < tk_end * 16; idx += 256) {
                    const int t16 = idx >> 4;
                    const int rr  = idx & 15;
                    const float p0 = __fadd_rn(u.r.s_red[0][t16][rr], u.r.s_red[4][t16][rr]);
                    const float p1 = __fadd_rn(u.r.s_red[1][t16][rr], u.r.s_red[5][t16][rr]);
                    const float p2 = __fadd_rn(u.r.s_red[2][t16][rr], u.r.s_red[6][t16][rr]);
                    const float p3 = __fadd_rn(u.r.s_red[3][t16][rr], u.r.s_red[7][t16][rr]);
                    const float e0 = __fadd_rn(p0, p2);
                    const float e1 = __fadd_rn(p1, p3);
                    u.r.s_q4[q4][t16][rr] = __fadd_rn(e0, e1);
                }
                __syncthreads();
            }
            for (int idx = tid; idx < tk_end * 16; idx += 256) {
                const int t16 = idx >> 4;
                const int rr  = idx & 15;
                if (row0 + rr < n_out) {
                    const float s2_0 = __fadd_rn(u.r.s_q4[0][t16][rr], u.r.s_q4[2][t16][rr]);
                    const float s2_1 = __fadd_rn(u.r.s_q4[1][t16][rr], u.r.s_q4[3][t16][rr]);
                    out[(size_t) (mt * 16 + t16) * (size_t) n_out + row0 + rr] = __fadd_rn(s2_0, s2_1);
                }
            }
            if constexpr (MTILE == 2) {
                if (mt == 0) __syncthreads();
            }
        }
    }
#else
    (void) weights; (void) xq; (void) out; (void) n_out; (void) T;
#endif
}

static bool launch_exact_r97(int ggml_type, const void* weights, const void* x_q8_1, float* y,
                             int n_in, int n_out, int T, cudaStream_t s) {
    if (T < 1 || n_out <= 0) return false;
    const auto* w = reinterpret_cast<const uint8_t*>(weights);
    const auto* xq = reinterpret_cast<const Q81Block*>(x_q8_1);
    const size_t x_col_blk = (size_t) (n_in >> 5);

    if (ggml_type == kTypeIQ4_XS && (n_in == 2048 || n_in == 4096)) {
        static const bool iq4_on = strata::core::r9700_q4_env_sub("STRATA_R9700_Q4_IQ4XS_EXACT_WMMA", true);
        if (!iq4_on) return false;
        if (T > 16 && T <= 32) {
            const unsigned grid = (unsigned) ((n_out + 15) / 16);
            if (n_in == 2048)
                dense_i8_wmma_iq4xs_exact_t32_r97_kernel<2048><<<grid, 128u, 0, s>>>(w, xq, y, n_out, T);
            else
                dense_i8_wmma_iq4xs_exact_t32_r97_kernel<4096><<<grid, 128u, 0, s>>>(w, xq, y, n_out, T);
            return cudaGetLastError() == cudaSuccess;
        }
        const bool use_g2 = (n_out >= 4096);
        const unsigned grid = use_g2 ? (unsigned) ((n_out + 31) / 32) : (unsigned) ((n_out + 15) / 16);
        const unsigned tpb  = use_g2 ? 256u : 128u;
        for (int t0 = 0; t0 < T; t0 += 16) {
            const int nt = (T - t0 < 16) ? (T - t0) : 16;
            if (n_in == 2048) {
                if (use_g2)
                    dense_i8_wmma_iq4xs_exact_r97_kernel<2048, 2><<<grid, tpb, 0, s>>>(w, xq + (size_t) t0 * x_col_blk, y + (size_t) t0 * n_out, n_out, nt);
                else
                    dense_i8_wmma_iq4xs_exact_r97_kernel<2048, 1><<<grid, tpb, 0, s>>>(w, xq + (size_t) t0 * x_col_blk, y + (size_t) t0 * n_out, n_out, nt);
            } else {
                if (use_g2)
                    dense_i8_wmma_iq4xs_exact_r97_kernel<4096, 2><<<grid, tpb, 0, s>>>(w, xq + (size_t) t0 * x_col_blk, y + (size_t) t0 * n_out, n_out, nt);
                else
                    dense_i8_wmma_iq4xs_exact_r97_kernel<4096, 1><<<grid, tpb, 0, s>>>(w, xq + (size_t) t0 * x_col_blk, y + (size_t) t0 * n_out, n_out, nt);
            }
        }
        return cudaGetLastError() == cudaSuccess;
    }

    static const bool all_on = strata::core::r9700_q4_env_sub("STRATA_R9700_Q4_DENSE_EXACT_ALL", true);
    static const int min_t_q45 = strata::core::r9700_q4_env_int("STRATA_R9700_Q4_DENSE_EXACT_MIN_T", 9);
    if (!all_on || T < min_t_q45 || T > 32) return false;
    const unsigned grid16 = (unsigned) ((n_out + 15) / 16);

    if ((ggml_type == kTypeQ5_K || ggml_type == kTypeQ4_K) && (n_in == 2048 || n_in == 4096)) {
        if (ggml_type == kTypeQ5_K) {
            if (n_in == 2048) {
                if (T <= 16) dense_i8_wmma_q45k_exact_r97_kernel<2048, true, 1><<<grid16, 256u, 0, s>>>(w, xq, y, n_out, T);
                else         dense_i8_wmma_q45k_exact_r97_kernel<2048, true, 2><<<grid16, 256u, 0, s>>>(w, xq, y, n_out, T);
            } else {
                if (T <= 16) dense_i8_wmma_q45k_exact_r97_kernel<4096, true, 1><<<grid16, 256u, 0, s>>>(w, xq, y, n_out, T);
                else         dense_i8_wmma_q45k_exact_r97_kernel<4096, true, 2><<<grid16, 256u, 0, s>>>(w, xq, y, n_out, T);
            }
        } else {
            if (n_in == 2048) {
                if (T <= 16) dense_i8_wmma_q45k_exact_r97_kernel<2048, false, 1><<<grid16, 256u, 0, s>>>(w, xq, y, n_out, T);
                else         dense_i8_wmma_q45k_exact_r97_kernel<2048, false, 2><<<grid16, 256u, 0, s>>>(w, xq, y, n_out, T);
            } else {
                if (T <= 16) dense_i8_wmma_q45k_exact_r97_kernel<4096, false, 1><<<grid16, 256u, 0, s>>>(w, xq, y, n_out, T);
                else         dense_i8_wmma_q45k_exact_r97_kernel<4096, false, 2><<<grid16, 256u, 0, s>>>(w, xq, y, n_out, T);
            }
        }
        return cudaGetLastError() == cudaSuccess;
    }

    if (ggml_type == kTypeQ8_0 && T > 16 && (n_in == 2048 || n_in == 4096)) {
        if (n_in == 2048)
            dense_i8_wmma_q80_exact_r97_kernel<2048, 2><<<grid16, 256u, 0, s>>>(w, xq, y, n_out, T);
        else
            dense_i8_wmma_q80_exact_r97_kernel<4096, 2><<<grid16, 256u, 0, s>>>(w, xq, y, n_out, T);
        return cudaGetLastError() == cudaSuccess;
    }

    return false;
}

static bool launch_pair_exact_r97(int, const void*, const void*, const void*,
                                  float*, float*, int, int, int, cudaStream_t) {
    return false;
}

#include "dense_wmma_exact_hip.cuh"

static bool launch(int ggml_type, const void* weights, const void* x_q8_1, float* y,
                   int n_in, int n_out, int T, cudaStream_t s) {
    const auto* w = reinterpret_cast<const uint8_t*>(weights);
    const auto* xq = reinterpret_cast<const Q81Block*>(x_q8_1);
    switch (ggml_type) {
        case kTypeQ8_0:   return dispatch_type<kTypeQ8_0>(w, xq, y, n_in, n_out, T, s);
        case kTypeQ4_K:   return dispatch_type<kTypeQ4_K>(w, xq, y, n_in, n_out, T, s);
        case kTypeQ5_K:   return dispatch_type<kTypeQ5_K>(w, xq, y, n_in, n_out, T, s);
        case kTypeQ6_K:   return dispatch_type<kTypeQ6_K>(w, xq, y, n_in, n_out, T, s);
        case kTypeIQ4_XS: return dispatch_type<kTypeIQ4_XS>(w, xq, y, n_in, n_out, T, s);
        default:          return false;
    }
}

}  // namespace r97_dense
#endif  // __HIPCC__

bool dense_i8_tc_supported() {
#if defined(__HIPCC__)
    if (!strata::core::r9700_q4_dense_wmma()) return false;
    int dev = 0;
    if (cudaGetDevice(&dev) == cudaSuccess) (void) r97_dense::ensure_split_part(dev, nullptr);
    else (void) cudaGetLastError();
    return true;
#else
    return current_cc() >= 75;
#endif
}

bool dense_i8_tc_type_ok(int ggml_type) noexcept {
#if defined(__HIPCC__)
    return ggml_type == kTypeQ8_0 || ggml_type == kTypeQ4_K || ggml_type == kTypeQ5_K ||
           ggml_type == kTypeQ6_K || ggml_type == kTypeIQ4_XS;
#else
    return ggml_type == kTypeQ8_0 || ggml_type == kTypeQ2_K || ggml_type == kTypeQ3_K ||
           ggml_type == kTypeQ4_K || ggml_type == kTypeQ5_K || ggml_type == kTypeQ6_K ||
           ggml_type == kTypeIQ3_XXS || ggml_type == kTypeIQ4_NL || ggml_type == kTypeIQ3_S ||
           ggml_type == kTypeIQ4_XS;
#endif
}

bool dense_i8_tc_decode_enabled() {
    static const int env = [] {
        const char* v = std::getenv("STRATA_DENSE_I8_TC");
        if (v == nullptr || v[0] == '\0') return -1;
        return std::atoi(v) != 0 ? 1 : 0;
    }();
    if (env == 0) return false;
    return dense_i8_tc_supported();
}

bool dense_i8_tc_prefill_enabled() {
#if defined(__HIPCC__)
    return false;
#else
    static const int env = [] {
        const char* v = std::getenv("STRATA_PREFILL_DENSE_I8_TC");
        if (v == nullptr || v[0] == '\0') return -1;
        return std::atoi(v) != 0 ? 1 : 0;
    }();
    if (env == 0) return false;
    return dense_i8_tc_supported();
#endif
}


// ---- Coalesced uint4 SMEM-staged Q8_0 INT8 Tensor Core Kernel (BM=16, K_CHUNK=256 = 8 Q8_0 blocks = 272 B/row) ----
// Fixes the 75-87.5% GDDR6X cache-line waste of strided ld32_b2 reads on Q8_0: all 256 threads cooperatively load
// 16 rows x 272 bytes via 100%-coalesced 128-bit uint4 transactions (16 threads/row, zero integer division) into
// 4.35 KB of shared memory, then KW*TW=8 warps execute mma.m16n8k32 over all T <= 64 tokens in ONE weight pass!

template <int KW, int TW, int NTILES>
__global__ void __launch_bounds__(256) dense_i8_tc_q8_smem_kernel(
    const uint8_t* __restrict__ weights, const Q81Block* __restrict__ xq, float* __restrict__ y,
    int n_in, int n_out, int T) {
#if STRATA_DENSE_I8_SM80
    static_assert(KW * TW == 8, "8 warps per CTA");
    static_assert((8 % KW) == 0, "KW divides 8 Q8_0 blocks per 256-col chunk");
    constexpr int B_PER_W = 8 / KW;
    constexpr int BN_W = NTILES * 8;
    constexpr int BN = TW * BN_W;

    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;      // 0..7
    const int tig = lane & 3;     // 0..3
    const int kw = (TW == 2) ? (warp >> 1) : warp;
    const int tw = (TW == 2) ? (warp & 1) : 0;

    const int m0 = (int) blockIdx.x * 16;
    const int r0 = m0 + g;
    const int r1 = r0 + 8;
    const bool v0 = r0 < n_out;
    const bool v1 = r1 < n_out;

    const int nb32 = n_in >> 5;
    const size_t rbytes = (size_t) nb32 * 34u;

    __shared__ alignas(16) uint8_t s_w[16 * 272];
    __shared__ union {
        struct {
            alignas(16) int8_t xq[BN * 256];
            float dx[BN * 8];
        } x;
        float red[KW * BN * 16];
    } u;

    const int tok_base = tw * BN_W;
    const int8_t* my_xq = u.x.xq + tok_base * 256;
    const float* my_dx = u.x.dx + tok_base * 8;
    const int b_start = kw * B_PER_W;

    float acc[NTILES][4];
#pragma unroll
    for (int nt = 0; nt < NTILES; ++nt) {
        acc[nt][0] = 0.0f; acc[nt][1] = 0.0f; acc[nt][2] = 0.0f; acc[nt][3] = 0.0f;
    }

    const int w_row = tid >> 4;   // 0..15
    const int w_vec = tid & 15;   // 0..15
    const bool w_ok = (m0 + w_row) < n_out;
    const bool w16_ok = (tid < 16) && ((m0 + tid) < n_out);

    for (int k_blk0 = 0; k_blk0 < nb32; k_blk0 += 8) {
        if (w_ok) {
            const uint8_t* src = weights + (size_t) (m0 + w_row) * rbytes + (size_t) k_blk0 * 34u;
            reinterpret_cast<uint4*>(s_w + w_row * 272)[w_vec] = __ldg(reinterpret_cast<const uint4*>(src) + w_vec);
        }
        if (w16_ok) {
            const uint8_t* src = weights + (size_t) (m0 + tid) * rbytes + (size_t) k_blk0 * 34u;
            reinterpret_cast<uint4*>(s_w + tid * 272)[16] = __ldg(reinterpret_cast<const uint4*>(src) + 16);
        }

        for (int idx = tid; idx < BN * 8; idx += 256) {
            const int tk = idx >> 3;
            const int b = idx & 7;
            if (tk < T) {
                const Q81Block& blk = xq[(size_t) tk * nb32 + k_blk0 + b];
                u.x.dx[idx] = __low2float(blk.ds);
                const uint32_t* s32 = reinterpret_cast<const uint32_t*>(blk.qs);
                uint4* d4 = reinterpret_cast<uint4*>(u.x.xq + idx * 32);
                d4[0] = make_uint4(s32[0], s32[1], s32[2], s32[3]);
                d4[1] = make_uint4(s32[4], s32[5], s32[6], s32[7]);
            } else {
                u.x.dx[idx] = 0.0f;
                uint4* d4 = reinterpret_cast<uint4*>(u.x.xq + idx * 32);
                d4[0] = make_uint4(0u, 0u, 0u, 0u);
                d4[1] = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        __syncthreads();

        if (tok_base < T) {
#pragma unroll
            for (int bi = 0; bi < B_PER_W; ++bi) {
                const int b = b_start + bi;
                const uint8_t* blk0 = s_w + g * 272 + b * 34;
                const uint8_t* blk1 = s_w + (g + 8) * 272 + b * 34;
                const float dw0 = v0 ? smem_ld_fp16_b2(blk0) : 0.0f;
                const float dw1 = v1 ? smem_ld_fp16_b2(blk1) : 0.0f;
                const uint32_t a0 = v0 ? smem_ld32_b2(blk0 + 2 + tig * 4) : 0u;
                const uint32_t a2 = v0 ? smem_ld32_b2(blk0 + 2 + 16 + tig * 4) : 0u;
                const uint32_t a1 = v1 ? smem_ld32_b2(blk1 + 2 + tig * 4) : 0u;
                const uint32_t a3 = v1 ? smem_ld32_b2(blk1 + 2 + 16 + tig * 4) : 0u;
#pragma unroll
                for (int nt = 0; nt < NTILES; ++nt) {
                    const int tg = nt * 8 + g;
                    const uint32_t b0 = *reinterpret_cast<const uint32_t*>(my_xq + (tg * 8 + b) * 32 + tig * 4);
                    const uint32_t b1 = *reinterpret_cast<const uint32_t*>(my_xq + (tg * 8 + b) * 32 + 16 + tig * 4);
                    int32_t d[4] = {0, 0, 0, 0};
                    mma_s8_m16n8k32(d, a0, a1, a2, a3, b0, b1);
                    const int t0 = nt * 8 + 2 * tig;
                    const int t1 = t0 + 1;
                    acc[nt][0] = fmaf(dw0 * my_dx[t0 * 8 + b], (float) d[0], acc[nt][0]);
                    acc[nt][1] = fmaf(dw0 * my_dx[t1 * 8 + b], (float) d[1], acc[nt][1]);
                    acc[nt][2] = fmaf(dw1 * my_dx[t0 * 8 + b], (float) d[2], acc[nt][2]);
                    acc[nt][3] = fmaf(dw1 * my_dx[t1 * 8 + b], (float) d[3], acc[nt][3]);
                }
            }
        }
        __syncthreads();
    }

    // All threads synchronized after final K chunk -> safe to reuse union u for KW reduction!
#pragma unroll
    for (int nt = 0; nt < NTILES; ++nt) {
        const int t0 = tok_base + nt * 8 + 2 * tig;
        const int t1 = t0 + 1;
        u.red[(kw * BN + t0) * 16 + g] = acc[nt][0];
        u.red[(kw * BN + t1) * 16 + g] = acc[nt][1];
        u.red[(kw * BN + t0) * 16 + 8 + g] = acc[nt][2];
        u.red[(kw * BN + t1) * 16 + 8 + g] = acc[nt][3];
    }
    __syncthreads();

    for (int idx = tid; idx < T * 16; idx += 256) {
        const int tk = idx >> 4;
        const int lr = idx & 15;
        const int row = m0 + lr;
        if (row < n_out) {
            float sum = 0.0f;
#pragma unroll
            for (int k = 0; k < KW; ++k) sum += u.red[(k * BN + tk) * 16 + lr];
            y[(size_t) tk * n_out + row] = sum;
        }
    }
#else
    (void) weights; (void) xq; (void) y; (void) n_in; (void) n_out; (void) T;
#endif
}


// ---- BM=32 Coalesced uint4 SMEM-staged Q8_0 INT8 TC Kernel for n_out >= 4096, T = 33..64 ----
// Halves X (s_xq) traffic & CTAs vs BM=16: 8 warps = 2 row-halves (RM=2) x 2 token-halves (TW=2) x 2 K-slices (KW=2).
__global__ void __launch_bounds__(256) dense_i8_tc_q8_smem_bm32_kernel(
    const uint8_t* __restrict__ weights, const Q81Block* __restrict__ xq, float* __restrict__ y,
    int n_in, int n_out, int T) {
#if STRATA_DENSE_I8_SM80
    constexpr int BN_W = 32;
    constexpr int BN = 64;
    constexpr int NTILES = 4;

    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int tig = lane & 3;
    const int rm = warp >> 2;         // 0..1 (row half: +0 or +16)
    const int kw = (warp >> 1) & 1;   // 0..1 (K half: blocks 0..3 or 4..7)
    const int tw = warp & 1;          // 0..1 (token half: 0..31 or 32..63)

    const int m0 = (int) blockIdx.x * 32;
    const int r0 = m0 + rm * 16 + g;
    const int r1 = r0 + 8;
    const bool v0 = r0 < n_out;
    const bool v1 = r1 < n_out;

    const int nb32 = n_in >> 5;
    const size_t rbytes = (size_t) nb32 * 34u;

    __shared__ alignas(16) uint8_t s_w[32 * 272];
    __shared__ union {
        struct {
            alignas(16) int8_t xq[BN * 256];
            float dx[BN * 8];
        } x;
        float red[2 * BN * 32];  // 2 * 64 * 32 * 4 = 16,384 B (fits inside x!)
    } u;

    const int tok_base = tw * BN_W;
    const int8_t* my_xq = u.x.xq + tok_base * 256;
    const float* my_dx = u.x.dx + tok_base * 8;
    const int b_start = kw * 4;

    float acc[NTILES][4];
#pragma unroll
    for (int nt = 0; nt < NTILES; ++nt) {
        acc[nt][0] = 0.0f; acc[nt][1] = 0.0f; acc[nt][2] = 0.0f; acc[nt][3] = 0.0f;
    }

    const int w_row0 = tid >> 4;   // 0..15
    const int w_vec = tid & 15;    // 0..15

    for (int k_blk0 = 0; k_blk0 < nb32; k_blk0 += 8) {
        // Load 32 rows x 17 uint4 (two batches of 16 rows + 32 threads for vec 16!)
        if (m0 + w_row0 < n_out) {
            const uint8_t* src = weights + (size_t) (m0 + w_row0) * rbytes + (size_t) k_blk0 * 34u;
            reinterpret_cast<uint4*>(s_w + w_row0 * 272)[w_vec] = __ldg(reinterpret_cast<const uint4*>(src) + w_vec);
        }
        if (m0 + 16 + w_row0 < n_out) {
            const uint8_t* src = weights + (size_t) (m0 + 16 + w_row0) * rbytes + (size_t) k_blk0 * 34u;
            reinterpret_cast<uint4*>(s_w + (16 + w_row0) * 272)[w_vec] = __ldg(reinterpret_cast<const uint4*>(src) + w_vec);
        }
        if (tid < 32 && m0 + tid < n_out) {
            const uint8_t* src = weights + (size_t) (m0 + tid) * rbytes + (size_t) k_blk0 * 34u;
            reinterpret_cast<uint4*>(s_w + tid * 272)[16] = __ldg(reinterpret_cast<const uint4*>(src) + 16);
        }

        for (int idx = tid; idx < BN * 8; idx += 256) {
            const int tk = idx >> 3;
            const int b = idx & 7;
            if (tk < T) {
                const Q81Block& blk = xq[(size_t) tk * nb32 + k_blk0 + b];
                u.x.dx[idx] = __low2float(blk.ds);
                const uint32_t* s32 = reinterpret_cast<const uint32_t*>(blk.qs);
                uint4* d4 = reinterpret_cast<uint4*>(u.x.xq + idx * 32);
                d4[0] = make_uint4(s32[0], s32[1], s32[2], s32[3]);
                d4[1] = make_uint4(s32[4], s32[5], s32[6], s32[7]);
            } else {
                u.x.dx[idx] = 0.0f;
                uint4* d4 = reinterpret_cast<uint4*>(u.x.xq + idx * 32);
                d4[0] = make_uint4(0u, 0u, 0u, 0u);
                d4[1] = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        __syncthreads();

        if (tok_base < T) {
            const int sr0 = rm * 16 + g;
            const int sr1 = sr0 + 8;
#pragma unroll
            for (int bi = 0; bi < 4; ++bi) {
                const int b = b_start + bi;
                const uint8_t* blk0 = s_w + sr0 * 272 + b * 34;
                const uint8_t* blk1 = s_w + sr1 * 272 + b * 34;
                const float dw0 = v0 ? smem_ld_fp16_b2(blk0) : 0.0f;
                const float dw1 = v1 ? smem_ld_fp16_b2(blk1) : 0.0f;
                const uint32_t a0 = v0 ? smem_ld32_b2(blk0 + 2 + tig * 4) : 0u;
                const uint32_t a2 = v0 ? smem_ld32_b2(blk0 + 18 + tig * 4) : 0u;
                const uint32_t a1 = v1 ? smem_ld32_b2(blk1 + 2 + tig * 4) : 0u;
                const uint32_t a3 = v1 ? smem_ld32_b2(blk1 + 18 + tig * 4) : 0u;
#pragma unroll
                for (int nt = 0; nt < NTILES; ++nt) {
                    const int tg = nt * 8 + g;
                    const uint32_t b0 = *reinterpret_cast<const uint32_t*>(my_xq + (tg * 8 + b) * 32 + tig * 4);
                    const uint32_t b1 = *reinterpret_cast<const uint32_t*>(my_xq + (tg * 8 + b) * 32 + 16 + tig * 4);
                    int32_t d[4] = {0, 0, 0, 0};
                    mma_s8_m16n8k32(d, a0, a1, a2, a3, b0, b1);
                    const int t0 = nt * 8 + 2 * tig;
                    const int t1 = t0 + 1;
                    acc[nt][0] = fmaf(dw0 * my_dx[t0 * 8 + b], (float) d[0], acc[nt][0]);
                    acc[nt][1] = fmaf(dw0 * my_dx[t1 * 8 + b], (float) d[1], acc[nt][1]);
                    acc[nt][2] = fmaf(dw1 * my_dx[t0 * 8 + b], (float) d[2], acc[nt][2]);
                    acc[nt][3] = fmaf(dw1 * my_dx[t1 * 8 + b], (float) d[3], acc[nt][3]);
                }
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int nt = 0; nt < NTILES; ++nt) {
        const int t0 = tok_base + nt * 8 + 2 * tig;
        const int t1 = t0 + 1;
        const int lr0 = rm * 16 + g;
        u.red[(kw * BN + t0) * 32 + lr0] = acc[nt][0];
        u.red[(kw * BN + t1) * 32 + lr0] = acc[nt][1];
        u.red[(kw * BN + t0) * 32 + lr0 + 8] = acc[nt][2];
        u.red[(kw * BN + t1) * 32 + lr0 + 8] = acc[nt][3];
    }
    __syncthreads();

    for (int idx = tid; idx < T * 32; idx += 256) {
        const int tk = idx >> 5;
        const int lr = idx & 31;
        const int row = m0 + lr;
        if (row < n_out) {
            y[(size_t) tk * n_out + row] = u.red[tk * 32 + lr] + u.red[(BN + tk) * 32 + lr];
        }
    }
#else
    (void) weights; (void) xq; (void) y; (void) n_in; (void) n_out; (void) T;
#endif
}

#include "dense_q6k_cpasync.cuh"

// ---- Double-Buffered cp.async.cg Q8_0 INT8 Tensor Core Kernel (BM=16, K_CHUNK=256, T=1..64) ----
// Double-buffers Q8_0 weights and Q8_1 activations via L2-coherent cp.async.cg (LDGSTS.E.BYPASS.128, zero L1 stale
// hazard) pipelined across INT8 mma.m16n8k32 tiles.  Reuses sx/red in a union so T<=8 fits in 13.0 KiB (<= 16 KiB
// sm_120 SMEM carveout).  0-ULP bitwise identical to dense_i8_tc_q8_smem_kernel (T<=32 and T>32 n_out<4096) and to
// dense_i8_tc_q8_smem_bm32_kernel (T>32 n_out>=4096 via KW=2, TW=4, NTILES=2).
template <int KW, int TW, int NTILES, bool UsePdl>
__global__ void __launch_bounds__(256) dense_i8_tc_q8_cpasync_kernel(
    const uint8_t* __restrict__ weights, const Q81Block* xq_, float* y_,
    int n_in, int n_out, int T) {
#if !defined(__HIPCC__) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    static_assert(KW * TW == 8, "8 warps per CTA");
    static_assert((8 % KW) == 0, "KW divides 8 Q8_0 blocks per 256-col chunk");
    constexpr int B_PER_W = 8 / KW;
    constexpr int BN_W = NTILES * 8;
    constexpr int BN = TW * BN_W;
    constexpr int XSEG = 18;   // 288 / 16 = 18 uint4 segments per 8-block Q8_1 activation row

    const Q81Block* STRATA_PDL_RESTRICT xq = xq_;
    float* STRATA_PDL_RESTRICT y = y_;

    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;      // 0..7
    const int tig = lane & 3;     // 0..3
    const int kw = (TW == 1) ? warp : (warp / TW);
    const int tw = (TW == 1) ? 0 : (warp % TW);

    const int m0 = (int) blockIdx.x * 16;
    const int r0 = m0 + g;
    const int r1 = r0 + 8;
    const bool v0 = r0 < n_out;
    const bool v1 = r1 < n_out;

    const int chunks = n_in >> 8;   // n_in / 256 >= 1
    const size_t rbytes = (size_t) chunks * 272u;

    __shared__ alignas(16) uint8_t sw[2][16][272];
    __shared__ union {
        alignas(16) uint8_t sx[2][BN][288];
        float red[KW * BN * 16];
    } u;

    const int w_row = tid >> 4;   // 0..15
    const int w_seg = tid & 15;   // 0..15
    const bool w_ok = (m0 + w_row) < n_out;
    const bool w16_ok = (tid < 16) && ((m0 + tid) < n_out);
    const uint8_t* const w_base0 = weights + (size_t) (w_ok ? (m0 + w_row) : 0) * rbytes + (size_t) w_seg * 16u;
    const uint8_t* const w_base1 = weights + (size_t) (w16_ok ? (m0 + tid) : 0) * rbytes + 256u;
    const int w_z0 = w_ok ? 16 : 0;
    const int w_z1 = w16_ok ? 16 : 0;

    auto stage_w = [&](int chunk, int slot) {
        const size_t coff = (size_t) chunk * 272u;
        const unsigned smem0 = (unsigned) __cvta_generic_to_shared(&sw[slot][w_row][w_seg * 16]);
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" :: "r"(smem0), "l"(w_base0 + coff), "r"(w_z0) : "memory");
        if (tid < 16) {
            const unsigned smem1 = (unsigned) __cvta_generic_to_shared(&sw[slot][tid][256]);
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" :: "r"(smem1), "l"(w_base1 + coff), "r"(w_z1) : "memory");
        }
    };

    const uint8_t* const x_bytes = reinterpret_cast<const uint8_t*>(xq);
    const size_t x_rbytes = (size_t) chunks * 288u;
    auto stage_x = [&](int chunk, int slot) {
        const size_t coff = (size_t) chunk * 288u;
        const int x_end = T * XSEG;
        for (int i = tid; i < x_end; i += 256) {
            const int tk = i / XSEG;
            const int seg = i - tk * XSEG;
            const uint8_t* src = x_bytes + (size_t) tk * x_rbytes + coff + (size_t) seg * 16u;
            const unsigned smem = (unsigned) __cvta_generic_to_shared(&u.sx[slot][tk][seg * 16]);
            // Use L2-coherent cp.async.cg (LDGSTS.E.BYPASS.128) so xq_ is never served from stale SM L1.
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(smem), "l"(src) : "memory");
        }
    };

    if constexpr (UsePdl) {
        stage_w(0, 0);
        asm volatile("cp.async.commit_group;" ::: "memory");
        pdl_wait();
        stage_x(0, 0);
        asm volatile("cp.async.commit_group;" ::: "memory");
    } else {
        stage_w(0, 0);
        stage_x(0, 0);
        asm volatile("cp.async.commit_group;" ::: "memory");
    }

    const int tok_base = tw * BN_W;
    const int b_start = kw * B_PER_W;
    float acc[NTILES][4];
#pragma unroll
    for (int nt = 0; nt < NTILES; ++nt) {
        acc[nt][0] = 0.0f; acc[nt][1] = 0.0f; acc[nt][2] = 0.0f; acc[nt][3] = 0.0f;
    }

    for (int chunk = 0; chunk < chunks; ++chunk) {
        const int cur = chunk & 1;
        if (chunk + 1 < chunks) {
            stage_w(chunk + 1, cur ^ 1);
            stage_x(chunk + 1, cur ^ 1);
            asm volatile("cp.async.commit_group;" ::: "memory");
            asm volatile("cp.async.wait_group 1;" ::: "memory");
        } else {
            asm volatile("cp.async.wait_group 0;" ::: "memory");
        }
        __syncthreads();

        if (tok_base < T) {
#pragma unroll
            for (int bi = 0; bi < B_PER_W; ++bi) {
                const int b = b_start + bi;
                const uint8_t* blk0 = sw[cur][g] + b * 34;
                const uint8_t* blk1 = sw[cur][g + 8] + b * 34;
                const float dw0 = v0 ? smem_ld_fp16_b2(blk0) : 0.0f;
                const float dw1 = v1 ? smem_ld_fp16_b2(blk1) : 0.0f;
                const uint32_t a0 = v0 ? smem_ld32_b2(blk0 + 2 + tig * 4) : 0u;
                const uint32_t a2 = v0 ? smem_ld32_b2(blk0 + 18 + tig * 4) : 0u;
                const uint32_t a1 = v1 ? smem_ld32_b2(blk1 + 2 + tig * 4) : 0u;
                const uint32_t a3 = v1 ? smem_ld32_b2(blk1 + 18 + tig * 4) : 0u;
#pragma unroll
                for (int nt = 0; nt < NTILES; ++nt) {
                    const int tg = tok_base + nt * 8 + g;
                    const uint32_t b0 = (tg < T) ? *reinterpret_cast<const uint32_t*>(u.sx[cur][tg] + b * 36 + 4 + tig * 4) : 0u;
                    const uint32_t b1 = (tg < T) ? *reinterpret_cast<const uint32_t*>(u.sx[cur][tg] + b * 36 + 20 + tig * 4) : 0u;
                    int32_t d[4] = {0, 0, 0, 0};
                    mma_s8_m16n8k32(d, a0, a1, a2, a3, b0, b1);
                    const int t0 = tok_base + nt * 8 + 2 * tig;
                    const int t1 = t0 + 1;
                    if (t0 < T) {
                        const float dx0 = smem_ld_fp16_b2(u.sx[cur][t0] + b * 36);
                        acc[nt][0] = fmaf(dw0 * dx0, (float) d[0], acc[nt][0]);
                        acc[nt][2] = fmaf(dw1 * dx0, (float) d[2], acc[nt][2]);
                    }
                    if (t1 < T) {
                        const float dx1 = smem_ld_fp16_b2(u.sx[cur][t1] + b * 36);
                        acc[nt][1] = fmaf(dw0 * dx1, (float) d[1], acc[nt][1]);
                        acc[nt][3] = fmaf(dw1 * dx1, (float) d[3], acc[nt][3]);
                    }
                }
            }
        }
        __syncthreads();
    }

    // Trigger dependent launch AFTER the main K-loop finishes so a consumer on this stream
    // (e.g. gdn_conv) does not wake early and contend with concurrent side-stream projections (attn_gate).
    if constexpr (UsePdl) pdl_trigger();

    // All cp.async groups drained (wait_group 0 on final chunk) -> safe to reuse union u for KW reduction.
#pragma unroll
    for (int nt = 0; nt < NTILES; ++nt) {
        const int t0 = tok_base + nt * 8 + 2 * tig;
        const int t1 = t0 + 1;
        u.red[(kw * BN + t0) * 16 + g] = acc[nt][0];
        u.red[(kw * BN + t1) * 16 + g] = acc[nt][1];
        u.red[(kw * BN + t0) * 16 + 8 + g] = acc[nt][2];
        u.red[(kw * BN + t1) * 16 + 8 + g] = acc[nt][3];
    }
    __syncthreads();

    for (int idx = tid; idx < T * 16; idx += 256) {
        const int tk = idx >> 4;
        const int lr = idx & 15;
        const int row = m0 + lr;
        if (row < n_out) {
            float sum = 0.0f;
#pragma unroll
            for (int k = 0; k < KW; ++k) sum += u.red[(k * BN + tk) * 16 + lr];
            y[(size_t) tk * n_out + row] = sum;
        }
    }
#else
    (void) weights; (void) xq_; (void) y_; (void) n_in; (void) n_out; (void) T;
#endif
}

// ---- Swizzled cp.async.cg Q8_0 INT8 Tensor Core Kernel (BM=16/32/64, T=17..64, single or 2/3-output) ----
// Replaces the 45.5 KiB SMEM / integer-division staging of <2,4,2>/<8,1,3>/<8,1,4> with:
//   - 0-bank-conflict XOR-swizzled s_xq4[BN*16] + transposed half2 broadcast s_dx[8][BN] (zero /18 div!)
//   - L2-streaming cp.async.cg weights (double-buffered for BM=16/32 single-out) + L1-cached X loads after pdl_wait()
//   - Exact 0-ULP bitwise identity to dense_i8_tc_q8_smem_bm32_kernel (KW=2) & dense_i8_tc_q8_smem_kernel (KW=8)
//   - Scalar-argument multi-output selection (STACK:0, LOCAL:0 on sm_86 and sm_120!)
template <int RM, int KW, int TW, int NTILES, int WBUFS, int MIN_CTA, bool UsePdl, bool MultiOut>
__global__ void __launch_bounds__(256, MIN_CTA) dense_i8_tc_q8_swiz_cpasync_kernel(
    const uint8_t* __restrict__ w0, float* y0_, int n0, int be0,
    const uint8_t* __restrict__ w1, float* y1_, int n1, int be1,
    const uint8_t* __restrict__ w2, float* y2_, int n2,
    const Q81Block* xq_, int n_in, int T) {
#if !defined(__HIPCC__) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    static_assert(RM * KW * TW == 8, "8 warps per CTA");
    static_assert((8 % KW) == 0, "KW divides 8 Q8_0 blocks per 256-col chunk");
    constexpr int BM = RM * 16;
    constexpr int B_PER_W = 8 / KW;
    constexpr int BN_W = NTILES * 8;
    constexpr int BN = TW * BN_W;

    const Q81Block* STRATA_PDL_RESTRICT xq = xq_;
    const uint8_t* weights = w0;
    float* STRATA_PDL_RESTRICT y = y0_;
    int n_out = n0;
    int bx = (int) blockIdx.x;
    if constexpr (MultiOut) {
        if (bx < be0) {
            weights = w0; y = y0_; n_out = n0;
        } else if (bx < be1) {
            weights = w1; y = y1_; n_out = n1; bx -= be0;
        } else {
            weights = w2; y = y2_; n_out = n2; bx -= be1;
        }
    } else {
        (void) be0; (void) w1; (void) y1_; (void) n1; (void) be1; (void) w2; (void) y2_; (void) n2;
    }

    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;      // 0..7
    const int tig = lane & 3;     // 0..3
    const int rm = warp / (KW * TW);
    const int rem = warp - rm * (KW * TW);
    const int kw = rem / TW;
    const int tw = rem - kw * TW;

    const int m0 = bx * BM;
    const int lr0 = rm * 16 + g;
    const int lr1 = lr0 + 8;
    const int r0 = m0 + lr0;
    const int r1 = m0 + lr1;
    const bool v0 = r0 < n_out;
    const bool v1 = r1 < n_out;

    const int chunks = n_in >> 8;
    const int nb32 = n_in >> 5;
    const size_t rbytes = (size_t) chunks * 272u;

    __shared__ union {
        struct {
            alignas(16) uint8_t sw[WBUFS][BM][272];
            alignas(16) uint4 xq4[BN * 16];
            alignas(16) __half dx[8][BN];
        } k;
        float red[KW * BN * BM];
    } u;

    const int w_row0 = tid >> 4;   // 0..15
    const int w_seg = tid & 15;    // 0..15
    auto stage_w = [&](int chunk, int slot) {
        const size_t coff = (size_t) chunk * 272u;
#pragma unroll
        for (int p = 0; p < RM; ++p) {
            const int lr = p * 16 + w_row0;
            const bool ok = (m0 + lr) < n_out;
            const uint8_t* src = weights + (size_t) (ok ? (m0 + lr) : 0) * rbytes + coff + (size_t) w_seg * 16u;
            const unsigned smem = (unsigned) __cvta_generic_to_shared(&u.k.sw[slot][lr][w_seg * 16]);
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" :: "r"(smem), "l"(src), "r"(ok ? 16 : 0) : "memory");
        }
        if (tid < BM) {
            const bool ok = (m0 + tid) < n_out;
            const uint8_t* src = weights + (size_t) (ok ? (m0 + tid) : 0) * rbytes + coff + 256u;
            const unsigned smem = (unsigned) __cvta_generic_to_shared(&u.k.sw[slot][tid][256]);
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" :: "r"(smem), "l"(src), "r"(ok ? 16 : 0) : "memory");
        }
    };

    if constexpr (UsePdl) {
        // Prefetch constant chunk-0 weights before waiting on predecessor kernel writes (REVIEW-NV S4: wait before trigger).
        stage_w(0, 0);
        asm volatile("cp.async.commit_group;" ::: "memory");
        pdl_wait();
        pdl_trigger();
    } else if constexpr (WBUFS == 2) {
        stage_w(0, 0);
        asm volatile("cp.async.commit_group;" ::: "memory");
    }

    const int tok_base = tw * BN_W;
    const int b_start = kw * B_PER_W;
    float acc[NTILES][4];
#pragma unroll
    for (int nt = 0; nt < NTILES; ++nt) {
        acc[nt][0] = 0.0f; acc[nt][1] = 0.0f; acc[nt][2] = 0.0f; acc[nt][3] = 0.0f;
    }

    const uint32_t* const s_xq32 = reinterpret_cast<const uint32_t*>(u.k.xq4);

    for (int chunk = 0; chunk < chunks; ++chunk) {
        const int cur = (WBUFS == 2) ? (chunk & 1) : 0;
        if constexpr (WBUFS == 1) {
            if (!(UsePdl && chunk == 0)) {
                stage_w(chunk, 0);
                asm volatile("cp.async.commit_group;" ::: "memory");
            }
        }

        const int kb0 = chunk << 3;
        for (int idx = tid; idx < BN * 8; idx += 256) {
            const int tk = idx >> 3;
            const int b = idx & 7;
            const int bs = b ^ (tk & 7);
            if (tk < T) {
                const Q81Block& blk = xq[(size_t) tk * (size_t) nb32 + (size_t) (kb0 + b)];
                const uint32_t* s32 = reinterpret_cast<const uint32_t*>(blk.qs);
                u.k.dx[b][tk] = __low2half(blk.ds);
                u.k.xq4[tk * 16 + bs] = make_uint4(s32[0], s32[1], s32[2], s32[3]);
                u.k.xq4[tk * 16 + 8 + bs] = make_uint4(s32[4], s32[5], s32[6], s32[7]);
            } else {
                u.k.dx[b][tk] = __ushort_as_half(0u);
                u.k.xq4[tk * 16 + bs] = make_uint4(0u, 0u, 0u, 0u);
                u.k.xq4[tk * 16 + 8 + bs] = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        asm volatile("cp.async.wait_group 0;" ::: "memory");
        __syncthreads();

        if constexpr (WBUFS == 2) {
            if (chunk + 1 < chunks) {
                stage_w(chunk + 1, cur ^ 1);
                asm volatile("cp.async.commit_group;" ::: "memory");
            }
        }

        if (tok_base < T) {
#pragma unroll
            for (int bi = 0; bi < B_PER_W; ++bi) {
                const int b = b_start + bi;
                const uint8_t* blk0 = u.k.sw[cur][lr0] + b * 34;
                const uint8_t* blk1 = u.k.sw[cur][lr1] + b * 34;
                const float dw0 = v0 ? smem_ld_fp16_b2(blk0) : 0.0f;
                const float dw1 = v1 ? smem_ld_fp16_b2(blk1) : 0.0f;
                const uint32_t a0 = v0 ? ((b & 1) ? *reinterpret_cast<const uint32_t*>(blk0 + 2 + tig * 4) : smem_ld32_b2(blk0 + 2 + tig * 4)) : 0u;
                const uint32_t a2 = v0 ? ((b & 1) ? *reinterpret_cast<const uint32_t*>(blk0 + 18 + tig * 4) : smem_ld32_b2(blk0 + 18 + tig * 4)) : 0u;
                const uint32_t a1 = v1 ? ((b & 1) ? *reinterpret_cast<const uint32_t*>(blk1 + 2 + tig * 4) : smem_ld32_b2(blk1 + 2 + tig * 4)) : 0u;
                const uint32_t a3 = v1 ? ((b & 1) ? *reinterpret_cast<const uint32_t*>(blk1 + 18 + tig * 4) : smem_ld32_b2(blk1 + 18 + tig * 4)) : 0u;
                const int bs = b ^ g;
#pragma unroll
                for (int nt = 0; nt < NTILES; ++nt) {
                    const int tg = tok_base + nt * 8 + g;
                    const uint32_t b0 = s_xq32[(tg * 16 + bs) * 4 + tig];
                    const uint32_t b1 = s_xq32[(tg * 16 + 8 + bs) * 4 + tig];
                    int32_t d[4] = {0, 0, 0, 0};
                    mma_s8_m16n8k32(d, a0, a1, a2, a3, b0, b1);
                    const int t0 = tok_base + nt * 8 + 2 * tig;
                    const float2 dx01 = __half22float2(*reinterpret_cast<const __half2*>(&u.k.dx[b][t0]));
                    acc[nt][0] = fmaf(dw0 * dx01.x, (float) d[0], acc[nt][0]);
                    acc[nt][1] = fmaf(dw0 * dx01.y, (float) d[1], acc[nt][1]);
                    acc[nt][2] = fmaf(dw1 * dx01.x, (float) d[2], acc[nt][2]);
                    acc[nt][3] = fmaf(dw1 * dx01.y, (float) d[3], acc[nt][3]);
                }
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int nt = 0; nt < NTILES; ++nt) {
        const int t0 = tok_base + nt * 8 + 2 * tig;
        const int t1 = t0 + 1;
        u.red[(kw * BN + t0) * BM + lr0] = acc[nt][0];
        u.red[(kw * BN + t1) * BM + lr0] = acc[nt][1];
        u.red[(kw * BN + t0) * BM + lr1] = acc[nt][2];
        u.red[(kw * BN + t1) * BM + lr1] = acc[nt][3];
    }
    __syncthreads();

    for (int idx = tid; idx < T * BM; idx += 256) {
        const int tk = idx / BM;
        const int lr = idx - tk * BM;
        const int row = m0 + lr;
        if (row < n_out) {
            float sum = 0.0f;
#pragma unroll
            for (int k = 0; k < KW; ++k) sum += u.red[(k * BN + tk) * BM + lr];
            y[(size_t) tk * (size_t) n_out + (size_t) row] = sum;
        }
    }
#else
    (void) w0; (void) y0_; (void) n0; (void) be0; (void) w1; (void) y1_; (void) n1; (void) be1;
    (void) w2; (void) y2_; (void) n2; (void) xq_; (void) n_in; (void) T;
#endif
}

static int dense_i8_tc_cpasync_mode(const void* w, const void* xq, int n_in) {
#if !defined(__HIPCC__)
    static const int env_mode = [] {
        const char* e = std::getenv("STRATA_DENSE_I8_TC_CPASYNC");
        if (e == nullptr || e[0] == '\0') return -1;
        const int m = std::atoi(e);
        return m <= 0 ? 0 : m;
    }();
    if (env_mode == 0 || (n_in % 256) != 0 || (((uintptr_t) w & 15u) != 0) || (((uintptr_t) xq & 15u) != 0)) {
        return 0;
    }
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) {
        (void) cudaGetLastError();
        return 0;
    }
    // Cached per-device capability: -1 = unsupported (<sm_80), 1 = cp.async, 2 = desktop sm_120 PDL default.
    static std::atomic<int> ready[64];
    int v = ready[dev].load(std::memory_order_acquire);
    if (v == 0) {
        cudaFuncAttributes fa{};
        bool ok = cudaFuncGetAttributes(&fa, dense_i8_tc_q8_cpasync_kernel<8, 1, 1, false>) == cudaSuccess &&
                  fa.binaryVersion >= 80 && fa.ptxVersion >= 80;
#if STRATA_VERIFY_MAX_T > 8
        if (ok) {
            cudaFuncAttributes fa2{};
            ok = cudaFuncGetAttributes(&fa2, dense_i8_tc_q8_swiz_cpasync_kernel<2, 2, 2, 4, 2, 2, false, false>) == cudaSuccess &&
                 fa2.binaryVersion >= 80 && fa2.ptxVersion >= 80;
        }
#endif
        if (!ok) {
            (void) cudaGetLastError();
            v = -1;
        } else {
            int ma = 0, mi = 0;
            const bool cc_ok = cudaDeviceGetAttribute(&ma, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
                               cudaDeviceGetAttribute(&mi, cudaDevAttrComputeCapabilityMinor, dev) == cudaSuccess;
            if (!cc_ok) (void) cudaGetLastError();
            const bool sm120_pdl = cc_ok && strata::sm120_default(ma, mi) && !strata::qwen_defaults_026() && pdl_supported() && strata::nv8211_device(dev);
            v = sm120_pdl ? 2 : 1;
        }
        ready[dev].store(v, std::memory_order_release);
    }
    if (v < 0) return 0;
    return env_mode > 0 ? env_mode : v;
#else
    (void) w; (void) xq; (void) n_in;
    return 0;
#endif
}

#if !defined(__HIPCC__)
// 512-col double-buffered coalesced cp.async.cg Q8_0 INT8 TC kernel for T <= 8 (n_in % 512 == 0, 16B-aligned w & xq).
// Eliminates tid<16 stride-rbytes scattered tail loads, uses 4x fewer barriers than k256, and unrolls (b_even, b_odd)
// with 32-bit aligned SMEM + __funnelshift_r (hits 1,528 GB/s = 96% of RTX 5090 GDDR7 peak!).
__device__ __forceinline__ void dense_i8_tc_q8_k512_body(const uint8_t* __restrict__ weights,
                                                         const uint8_t* __restrict__ x_bytes,
                                                         float* __restrict__ y,
                                                         int n_in, int n_out, int T, int m0) {
#if !defined(__HIPCC__) && (!defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800)
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int tig = lane & 3;
    const int chunks = n_in >> 9;   // n_in / 512 >= 1
    const size_t rbytes = (size_t) (n_in >> 5) * 34u;
    const size_t x_rbytes = (size_t) (n_in >> 5) * 36u;

    __shared__ alignas(16) uint8_t sw[2][16][544];   // 17,408 B
    __shared__ union {
        alignas(16) uint8_t sx[2][8][576];           //  9,216 B
        float red[8 * 8 * 16];                       //  4,096 B
    } u;

    auto stage = [&](int chunk, int slot) {
        const size_t wcoff = (size_t) chunk * 544u;
#pragma unroll
        for (int p = 0; p < 3; ++p) {
            const int i = tid + p * 256;
            if (i < 544) {
                const int r = i / 34;
                const int seg = i - r * 34;
                const bool ok = (m0 + r) < n_out;
                const uint8_t* src = ok ? (weights + (size_t) (m0 + r) * rbytes + wcoff + (size_t) seg * 16u) : weights;
                const unsigned sm = (unsigned) __cvta_generic_to_shared(&sw[slot][r][seg * 16]);
                const int z = ok ? 16 : 0;
                asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" :: "r"(sm), "l"(src), "r"(z) : "memory");
            }
        }
        const size_t xcoff = (size_t) chunk * 576u;
        const int xend = T * 36;
        for (int i = tid; i < xend; i += 256) {
            const int tk = i / 36;
            const int seg = i - tk * 36;
            const unsigned sm = (unsigned) __cvta_generic_to_shared(&u.sx[slot][tk][seg * 16]);
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(sm),
                         "l"(x_bytes + (size_t) tk * x_rbytes + xcoff + (size_t) seg * 16u) : "memory");
        }
    };

    stage(0, 0);
    asm volatile("cp.async.commit_group;" ::: "memory");

    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    // Process blocks (warp, warp + 8) per 512-col chunk so each warp accumulates blocks warp + 8*k in the
    // exact same FP32 summation order as dense_i8_tc_q8_smem_kernel<8, 1, 1> (0-ULP bitwise identical!).
    const int b0 = warp;
    const int b1 = warp + 8;
    const bool even_w = (warp & 1) == 0;
    const int t0 = 2 * tig;
    const int t1 = t0 + 1;
    const bool v0 = (m0 + g) < n_out;
    const bool v1 = (m0 + g + 8) < n_out;

    for (int chunk = 0; chunk < chunks; ++chunk) {
        const int cur = chunk & 1;
        if (chunk + 1 < chunks) {
            stage(chunk + 1, cur ^ 1);
            asm volatile("cp.async.commit_group; cp.async.wait_group 1;" ::: "memory");
        } else {
            asm volatile("cp.async.wait_group 0;" ::: "memory");
        }
        __syncthreads();
        const int bs[2] = {b0, b1};
        if (even_w) {
#pragma unroll
            for (int bi = 0; bi < 2; ++bi) {
                const int b = bs[bi];
                const uint32_t* p0 = reinterpret_cast<const uint32_t*>(sw[cur][g] + b * 34);
                const uint32_t* p1 = reinterpret_cast<const uint32_t*>(sw[cur][g + 8] + b * 34);
                const float dw0 = v0 ? __half2float(__ushort_as_half((uint16_t) (p0[0] & 0xffffu))) : 0.0f;
                const float dw1 = v1 ? __half2float(__ushort_as_half((uint16_t) (p1[0] & 0xffffu))) : 0.0f;
                const uint32_t a0 = v0 ? __funnelshift_r(p0[tig], p0[tig + 1], 16) : 0u;
                const uint32_t a2 = v0 ? __funnelshift_r(p0[4 + tig], p0[5 + tig], 16) : 0u;
                const uint32_t a1 = v1 ? __funnelshift_r(p1[tig], p1[tig + 1], 16) : 0u;
                const uint32_t a3 = v1 ? __funnelshift_r(p1[4 + tig], p1[5 + tig], 16) : 0u;
                const uint32_t bv0 = (g < T) ? *reinterpret_cast<const uint32_t*>(u.sx[cur][g] + b * 36 + 4 + tig * 4) : 0u;
                const uint32_t bv1 = (g < T) ? *reinterpret_cast<const uint32_t*>(u.sx[cur][g] + b * 36 + 20 + tig * 4) : 0u;
                int32_t d[4] = {0, 0, 0, 0};
                mma_s8_m16n8k32(d, a0, a1, a2, a3, bv0, bv1);
                if (t0 < T) {
                    const float dx0 = smem_ld_fp16_b2(u.sx[cur][t0] + b * 36);
                    acc[0] = fmaf(dw0 * dx0, (float) d[0], acc[0]);
                    acc[2] = fmaf(dw1 * dx0, (float) d[2], acc[2]);
                }
                if (t1 < T) {
                    const float dx1 = smem_ld_fp16_b2(u.sx[cur][t1] + b * 36);
                    acc[1] = fmaf(dw0 * dx1, (float) d[1], acc[1]);
                    acc[3] = fmaf(dw1 * dx1, (float) d[3], acc[3]);
                }
            }
        } else {
#pragma unroll
            for (int bi = 0; bi < 2; ++bi) {
                const int b = bs[bi];
                const uint32_t* p0 = reinterpret_cast<const uint32_t*>(sw[cur][g] + b * 34 - 2);
                const uint32_t* p1 = reinterpret_cast<const uint32_t*>(sw[cur][g + 8] + b * 34 - 2);
                const float dw0 = v0 ? __half2float(__ushort_as_half((uint16_t) (p0[0] >> 16))) : 0.0f;
                const float dw1 = v1 ? __half2float(__ushort_as_half((uint16_t) (p1[0] >> 16))) : 0.0f;
                const uint32_t a0 = v0 ? p0[1 + tig] : 0u;
                const uint32_t a2 = v0 ? p0[5 + tig] : 0u;
                const uint32_t a1 = v1 ? p1[1 + tig] : 0u;
                const uint32_t a3 = v1 ? p1[5 + tig] : 0u;
                const uint32_t bv0 = (g < T) ? *reinterpret_cast<const uint32_t*>(u.sx[cur][g] + b * 36 + 4 + tig * 4) : 0u;
                const uint32_t bv1 = (g < T) ? *reinterpret_cast<const uint32_t*>(u.sx[cur][g] + b * 36 + 20 + tig * 4) : 0u;
                int32_t d[4] = {0, 0, 0, 0};
                mma_s8_m16n8k32(d, a0, a1, a2, a3, bv0, bv1);
                if (t0 < T) {
                    const float dx0 = smem_ld_fp16_b2(u.sx[cur][t0] + b * 36);
                    acc[0] = fmaf(dw0 * dx0, (float) d[0], acc[0]);
                    acc[2] = fmaf(dw1 * dx0, (float) d[2], acc[2]);
                }
                if (t1 < T) {
                    const float dx1 = smem_ld_fp16_b2(u.sx[cur][t1] + b * 36);
                    acc[1] = fmaf(dw0 * dx1, (float) d[1], acc[1]);
                    acc[3] = fmaf(dw1 * dx1, (float) d[3], acc[3]);
                }
            }
        }
        __syncthreads();
    }

    u.red[(warp * 8 + t0) * 16 + g] = acc[0];
    u.red[(warp * 8 + t1) * 16 + g] = acc[1];
    u.red[(warp * 8 + t0) * 16 + 8 + g] = acc[2];
    u.red[(warp * 8 + t1) * 16 + 8 + g] = acc[3];
    __syncthreads();

    for (int idx = tid; idx < T * 16; idx += 256) {
        const int tk = idx >> 4;
        const int lr = idx & 15;
        const int row = m0 + lr;
        if (row < n_out) {
            float s = 0.0f;
#pragma unroll
            for (int k = 0; k < 8; ++k) s += u.red[(k * 8 + tk) * 16 + lr];
            y[(size_t) tk * n_out + row] = s;
        }
    }
#else
    (void) weights; (void) x_bytes; (void) y; (void) n_in; (void) n_out; (void) T; (void) m0;
#endif
}

__global__ void __launch_bounds__(256, 2)
dense_i8_tc_q8_k512_kernel(const uint8_t* __restrict__ weights, const uint8_t* __restrict__ x_bytes,
                           float* __restrict__ y, int n_in, int n_out, int T) {
    dense_i8_tc_q8_k512_body(weights, x_bytes, y, n_in, n_out, T, (int) blockIdx.x * 16);
}

struct DenseI8TcQ8MultiArgs {
    const uint8_t* w0;
    const uint8_t* w1;
    const uint8_t* w2;
    float* y0;
    float* y1;
    float* y2;
    int n_out0;
    int n_out1;
    int n_out2;
    int g_end0;
    int g_end1;
    int n_outs;
};

__global__ void __launch_bounds__(256, 2)
dense_i8_tc_q8_multi_k512_kernel(DenseI8TcQ8MultiArgs args, const uint8_t* __restrict__ x_bytes, int n_in, int T) {
    const int bid = (int) blockIdx.x;
    const uint8_t* w;
    float* y;
    int n_out;
    int local_bid;
    if (bid < args.g_end0) {
        w = args.w0; y = args.y0; n_out = args.n_out0; local_bid = bid;
    } else if (args.n_outs <= 2 || bid < args.g_end1) {
        w = args.w1; y = args.y1; n_out = args.n_out1; local_bid = bid - args.g_end0;
    } else {
        w = args.w2; y = args.y2; n_out = args.n_out2; local_bid = bid - args.g_end1;
    }
    dense_i8_tc_q8_k512_body(w, x_bytes, y, n_in, n_out, T, local_bid * 16);
}

static bool dense_i8_tc_k512_hw_ok(int& out_dev) {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { (void) cudaGetLastError(); return false; }
    out_dev = dev;
    static std::atomic<int> ready[64]{};
    int v = ready[dev].load(std::memory_order_acquire);
    if (v == 0) {
        cudaStreamCaptureMode prev_mode = cudaStreamCaptureModeRelaxed;
        const bool swapped = (cudaThreadExchangeStreamCaptureMode(&prev_mode) == cudaSuccess);
        cudaFuncAttributes fa{};
        const bool ok = cudaFuncGetAttributes(&fa, dense_i8_tc_q8_k512_kernel) == cudaSuccess &&
                        fa.binaryVersion >= 80 && fa.ptxVersion >= 80;
        if (!ok) (void) cudaGetLastError();
        if (swapped) cudaThreadExchangeStreamCaptureMode(&prev_mode);
        v = ok ? 1 : -1;
        ready[dev].store(v, std::memory_order_release);
    }
    return v > 0;
}

static int dense_i8_tc_k512_mode() {
    static const int env_mode = [] {
        const char* e = std::getenv("STRATA_DENSE_I8_TC_K512");
        if (e == nullptr || e[0] == '\0') return -1;
        return e[0] == '0' ? 0 : 1;
    }();
    return env_mode;
}

static int dense_i8_tc_fuse_mode() {
    static const int mode = [] {
        const char* e = std::getenv("STRATA_DENSE_I8_TC_FUSE");
        if (e == nullptr || e[0] == '\0') return -1;
        return e[0] == '0' ? 0 : 1;
    }();
    return mode;
}

bool dense_i8_tc_q8_small_fuse_enabled() {
    const int mode = dense_i8_tc_fuse_mode();
    return dense_i8_tc_k512_mode() != 0 && (mode == 1 || (mode < 0 && strata::nv8211_current()));
}

// A separate packed copy leaves the original GGUF blocks intact. In-place packing
// replaces them with codes followed by scales, which neither fused kernel reads.
static bool q8_inplace_weights(const void* weights) {
    const int8_t* qs = nullptr;
    return native_q8_0_packed_lookup(weights, &qs, nullptr, nullptr, nullptr) && qs == weights;
}

static bool dense_i8_tc_k512_ok() {
    const int env_mode = dense_i8_tc_k512_mode();
    if (env_mode == 0) return false;
    int dev = 0;
    if (!dense_i8_tc_k512_hw_ok(dev)) return false;
    if (env_mode < 0) {
        cudaStreamCaptureMode prev_mode = cudaStreamCaptureModeRelaxed;
        const bool swapped = (cudaThreadExchangeStreamCaptureMode(&prev_mode) == cudaSuccess);
        const bool on = strata::nv8211_device(dev);
        if (swapped) cudaThreadExchangeStreamCaptureMode(&prev_mode);
        if (!on) return false;
    }
    return true;
}
// ---- CUDA sm_80+ 0.000000-ULP Exact Single-Weight-Pass Q6_K LM Head Kernel (K=2048, T=1..128) ----
// Exact bit-for-bit match to native_q6_k_mmvq (Q6KTraits):
//   - i2f_small (full-rate FMA pipe) + sub32_bytes (2 ops vs 8) eliminates quarter-rate I2F stalls.
//   - T<=16: stages all 16 rows x 1,680 B via 128-bit cp.async.cg.
//   - T=17..128: streams 2 superblocks (w, w+4) per step in sw[ROWS][2][224] + 0-bank-conflict permuted
//     s_xq[BN][2][64] + s_dx[BN][2][8] (41 KiB static SMEM @ BM=16 BN=64, 1 HBM weight read for T<=64!).
__device__ __forceinline__ float q6k_i2f_small(int p) {
    return __int_as_float(p + 0x4B400000) - 12582912.0f;
}
__device__ __forceinline__ int q6k_sub32_bytes(int x) {
    return (x + 0x60606060) ^ 0x80808080;
}

template <int RW, int TW, int RPW, int NT>
__global__ void __launch_bounds__(RW * TW * 32, (RW * TW <= 8 && RPW * NT <= 16) ? 3 : (RW * TW <= 8 ? 2 : 1)) dense_i8_tc_q6k_exact_k2048_kernel(
    const uint8_t* __restrict__ weights, const Q81Block* __restrict__ xq,
    float* __restrict__ y, int n_out, int T) {
#if !defined(__HIPCC__) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    constexpr int kThreads = RW * TW * 32;
    constexpr int ROWS = RW * RPW;
    constexpr size_t kRowBytes = 8u * 210u;   // 1,680 B
    constexpr int kSlabBytes = 1696;          // 106 x 16 B covers any 2-byte aligned 1,680 B row

    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5;
    const int iqs = tid & 31;
    const int rw = (TW == 1) ? warp : (warp / TW);
    const int tw = (TW == 1) ? 0 : (warp % TW);
    const int tok_base = (int) blockIdx.y * (TW * NT) + tw * NT;

    const int m0 = (int) blockIdx.x * ROWS;

    const uintptr_t w_lo = reinterpret_cast<uintptr_t>(weights);
    const uintptr_t w_hi = w_lo + (size_t) n_out * kRowBytes;
    const uintptr_t safe16 = (w_lo + 15u) & ~uintptr_t(15);

    __shared__ alignas(16) uint8_t sw[ROWS][kSlabBytes];

    const bool tile_has_edge = ((m0 == 0) && ((w_lo & 15u) != 0u)) || (m0 + ROWS >= n_out);
    for (int idx = tid; idx < ROWS * 106; idx += kThreads) {
        const int sr = idx / 106;
        const int seg = idx - sr * 106;
        const int gr = m0 + sr;
        const bool ok = gr < n_out;
        const uintptr_t raw = w_lo + (size_t) (ok ? gr : 0) * kRowBytes;
        const uintptr_t base16 = raw & ~uintptr_t(15);
        const uintptr_t addr = base16 + (size_t) seg * 16u;
        const bool full16 = ok && (addr >= w_lo) && (addr + 16u <= w_hi);
        const uintptr_t src = full16 ? addr : safe16;
        const int z = full16 ? 16 : 0;
        const unsigned sm = (unsigned) __cvta_generic_to_shared(&sw[sr][seg * 16]);
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" :: "r"(sm), "l"(src), "r"(z) : "memory");
    }
    asm volatile("cp.async.commit_group; cp.async.wait_group 0;" ::: "memory");
    if (__builtin_expect(tile_has_edge, 0)) {
        for (int idx = tid; idx < ROWS * 106; idx += kThreads) {
            const int sr = idx / 106;
            const int seg = idx - sr * 106;
            const int gr = m0 + sr;
            if (gr < n_out) {
                const uintptr_t raw = w_lo + (size_t) gr * kRowBytes;
                const uintptr_t base16 = raw & ~uintptr_t(15);
                const uintptr_t addr = base16 + (size_t) seg * 16u;
                if ((addr < w_lo) || (addr + 16u > w_hi)) {
                    const uintptr_t lo = addr > raw ? addr : raw;
                    const uintptr_t hi = (addr + 16u) < (raw + kRowBytes) ? (addr + 16u) : (raw + kRowBytes);
                    for (uintptr_t p = lo; p < hi; ++p) {
                        sw[sr][(int) (p - base16)] = *reinterpret_cast<const uint8_t*>(p);
                    }
                }
            }
        }
    }
    __syncthreads();

    if (tok_base >= T) return;

    const int wr_base = rw * RPW;
    const uint8_t* row_p[RPW];
    bool row_ok[RPW];
#pragma unroll
    for (int r = 0; r < RPW; ++r) {
        const int sr = wr_base + r;
        const int gr = m0 + sr;
        row_ok[r] = gr < n_out;
        const int off = (int) ((w_lo + (size_t) (row_ok[r] ? gr : 0) * kRowBytes) & 15u);
        row_p[r] = &sw[sr][off];
    }

    const int n = iqs >> 4;
    const int rem = iqs & 15;
    const int qhalf = rem >> 3;
    const int w8 = iqs & 7;
    const int b0 = 4 * n + qhalf;
    const int b1 = b0 + 2;
    const int scale_off = 8 * n + (rem >> 2);
    const int vh_shift = 2 * qhalf;
    const int qh_word = 8 * n + w8;

    float acc[RPW][NT];
#pragma unroll
    for (int r = 0; r < RPW; ++r) {
#pragma unroll
        for (int lt = 0; lt < NT; ++lt) acc[r][lt] = 0.0f;
    }

#pragma unroll 1
    for (int w = 0; w < 4; ++w) {
        const int kb0 = w;
        const int kb1 = w + 4;
        int w0a[RPW], w1a[RPW], w0b[RPW], w1b[RPW];
        float d0[RPW], d1[RPW];
        int sc0a[RPW], sc1a[RPW], sc0b[RPW], sc1b[RPW];
#pragma unroll
        for (int r = 0; r < RPW; ++r) {
            if (row_ok[r]) {
                const uint8_t* blk0 = row_p[r] + kb0 * 210;
                const uint8_t* blk1 = row_p[r] + kb1 * 210;
                d0[r] = smem_ld_fp16_b2(blk0 + 208);
                d1[r] = smem_ld_fp16_b2(blk1 + 208);
                const int8_t* sc0_p = reinterpret_cast<const int8_t*>(blk0 + 192 + scale_off);
                const int8_t* sc1_p = reinterpret_cast<const int8_t*>(blk1 + 192 + scale_off);
                sc0a[r] = (int) sc0_p[0];
                sc1a[r] = (int) sc0_p[4];
                sc0b[r] = (int) sc1_p[0];
                sc1b[r] = (int) sc1_p[4];
                const uint32_t vl0 = smem_ld32_b2(blk0 + 4 * iqs);
                const uint32_t vh0 = smem_ld32_b2(blk0 + 128 + 4 * qh_word) >> vh_shift;
                w0a[r] = q6k_sub32_bytes((int) ((vl0 & 0x0F0F0F0Fu) | ((vh0 << 4) & 0x30303030u)));
                w1a[r] = q6k_sub32_bytes((int) (((vl0 >> 4) & 0x0F0F0F0Fu) | (vh0 & 0x30303030u)));
                const uint32_t vl1 = smem_ld32_b2(blk1 + 4 * iqs);
                const uint32_t vh1 = smem_ld32_b2(blk1 + 128 + 4 * qh_word) >> vh_shift;
                w0b[r] = q6k_sub32_bytes((int) ((vl1 & 0x0F0F0F0Fu) | ((vh1 << 4) & 0x30303030u)));
                w1b[r] = q6k_sub32_bytes((int) (((vl1 >> 4) & 0x0F0F0F0Fu) | (vh1 & 0x30303030u)));
            } else {
                d0[r] = 0.0f; d1[r] = 0.0f;
                sc0a[r] = 0; sc1a[r] = 0; sc0b[r] = 0; sc1b[r] = 0;
                w0a[r] = 0; w1a[r] = 0; w0b[r] = 0; w1b[r] = 0;
            }
        }

        const int xa0 = kb0 * 8 + b0;
        const int xa1 = kb0 * 8 + b1;
        const int xb0 = kb1 * 8 + b0;
        const int xb1 = kb1 * 8 + b1;
#pragma unroll
        for (int lt = 0; lt < NT; ++lt) {
            const int t = tok_base + lt;
            if (t < T) {
                const Q81Block* xt = xq + (size_t) t * 64u;
                const int x0a = __ldg(reinterpret_cast<const int*>(xt[xa0].qs) + w8);
                const int x1a = __ldg(reinterpret_cast<const int*>(xt[xa1].qs) + w8);
                const float dx0a = __low2float(__ldg(&xt[xa0].ds));
                const float dx1a = __low2float(__ldg(&xt[xa1].ds));
                const int x0b = __ldg(reinterpret_cast<const int*>(xt[xb0].qs) + w8);
                const int x1b = __ldg(reinterpret_cast<const int*>(xt[xb1].qs) + w8);
                const float dx0b = __low2float(__ldg(&xt[xb0].ds));
                const float dx1b = __low2float(__ldg(&xt[xb1].ds));
#pragma unroll
                for (int r = 0; r < RPW; ++r) {
                    float s0 = 0.0f;
                    s0 += dx0a * q6k_i2f_small(__dp4a(w0a[r], x0a, 0) * sc0a[r]);
                    s0 += dx1a * q6k_i2f_small(__dp4a(w1a[r], x1a, 0) * sc1a[r]);
                    float s1 = 0.0f;
                    s1 += dx0b * q6k_i2f_small(__dp4a(w0b[r], x0b, 0) * sc0b[r]);
                    s1 += dx1b * q6k_i2f_small(__dp4a(w1b[r], x1b, 0) * sc1b[r]);
                    float sw_v = 0.0f;
                    sw_v += d0[r] * s0;
                    sw_v += d1[r] * s1;
                    acc[r][lt] = (w == 0) ? sw_v : __fadd_rn(acc[r][lt], sw_v);
                }
            }
        }
    }

#pragma unroll
    for (int r = 0; r < RPW; ++r) {
        if (row_ok[r]) {
            const int gr = m0 + wr_base + r;
#pragma unroll
            for (int lt = 0; lt < NT; ++lt) {
                const int t = tok_base + lt;
                if (t < T) {
                    float v = acc[r][lt];
                    v += __shfl_xor_sync(0xFFFFFFFFu, v, 16);
                    v += __shfl_xor_sync(0xFFFFFFFFu, v, 8);
                    v += __shfl_xor_sync(0xFFFFFFFFu, v, 4);
                    v += __shfl_xor_sync(0xFFFFFFFFu, v, 2);
                    v += __shfl_xor_sync(0xFFFFFFFFu, v, 1);
                    if (iqs == 0) y[(size_t) t * (size_t) n_out + (size_t) gr] = v;
                }
            }
        }
    }
#else
    (void) weights; (void) xq; (void) y; (void) n_out; (void) T;
#endif
}

// High-throughput 0.000000-ULP exact Q6_K K=2048 kernel for T=33..128 (e.g. LM head 248,320 x 2,048):
//   - 512 threads = 16 warps (RW=4 row-pairs x TW=4 token-quarters of 16 tokens) -> 8 rows/CTA, BN=64 in 1 weight pass!
//   - acc[2][16] = 32 floats with compile-time #pragma unroll NT=16 -> 0 bytes local stack spill!
//   - Stages 2 super-blocks (kb0=w, kb1=w+4) of 8 rows (3.5 KiB) via cp.async.cg overlapped with 64-tok xq staging
//     into 0-bank-conflict SMEM sx_q[64][16][8] + sx_d[64][16] (34.8 KiB -> 38.4 KiB total < 48 KiB static SMEM).
//   - Exact same per-lane s0/s1/sw_v/__fadd_rn/xor-reduction arithmetic as native_q6_k_mmvq (0.000000 ULP!).
__global__ void __launch_bounds__(512, 1) dense_i8_tc_q6k_exact_k2048_wide_kernel(
    const uint8_t* __restrict__ weights, const Q81Block* __restrict__ xq,
    float* __restrict__ y, int n_out, int T) {
#if !defined(__HIPCC__) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    constexpr int kThreads = 512;
    constexpr int ROWS = 8;
    constexpr int RPW = 2;
    constexpr int NT = 16;
    constexpr int BN = 64;
    constexpr size_t kRowBytes = 8u * 210u;

    const int blk_t0 = (int) blockIdx.y * BN;
    if (blk_t0 >= T) return;

    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5;   // 0..15
    const int iqs = tid & 31;    // 0..31
    const int rw = warp >> 2;    // 0..3 (each handles 2 rows -> 8 rows/CTA)
    const int tw = warp & 3;     // 0..3 (each handles 16 tokens -> 64 tokens/CTA)
    const int m0 = (int) blockIdx.x * ROWS;
    const int tok_base = blk_t0 + tw * NT;

    // Static SMEM = 3,584 + 32,768 + 2,048 = 38,400 B (37.5 KiB < 48 KiB).
    __shared__ alignas(16) uint8_t sw[ROWS][2][224];
    __shared__ alignas(16) int sx_q[BN][16][8];
    __shared__ alignas(16) __half sx_d[BN][16];

    const uintptr_t w_lo = reinterpret_cast<uintptr_t>(weights);
    const uintptr_t w_hi = w_lo + (size_t) n_out * kRowBytes;
    const uintptr_t safe16 = (w_lo + 15u) & ~uintptr_t(15);

    const int wr_base = rw * RPW;
    bool row_ok[RPW];
    int row_gr[RPW];
#pragma unroll
    for (int r = 0; r < RPW; ++r) {
        row_gr[r] = m0 + wr_base + r;
        row_ok[r] = row_gr[r] < n_out;
    }

    const int n = iqs >> 4;
    const int rem = iqs & 15;
    const int qhalf = rem >> 3;
    const int w8 = iqs & 7;
    // Swizzled slot = (b & 1) | (((b >> 2) & 1) << 1) | (((b >> 1) & 1) << 2) | (b & 8):
    // maps b0={0,1,4,5} -> slots {0,1,2,3} and b1={2,3,6,7} -> slots {4,5,6,7} -> 0-way SMEM bank conflicts!
    const int s0a = 2 * n + qhalf;       // 0..3 (for kb0 b0)
    const int s1a = s0a + 4;             // 4..7 (for kb0 b1)
    const int s0b = s0a + 8;             // 8..11 (for kb1 b0)
    const int s1b = s1a + 8;             // 12..15 (for kb1 b1)
    const int scale_off = 8 * n + (rem >> 2);
    const int vh_shift = 2 * qhalf;
    const int qh_word = 8 * n + w8;

    float acc[RPW][NT];
#pragma unroll
    for (int r = 0; r < RPW; ++r) {
#pragma unroll
        for (int lt = 0; lt < NT; ++lt) acc[r][lt] = 0.0f;
    }

#pragma unroll 1
    for (int w = 0; w < 4; ++w) {
        const int kb0 = w;
        const int kb1 = w + 4;

        // 1. Async-stage kb0 and kb1 for all 8 rows (8 * 2 * 14 = 224 16B segments < 512 threads -> 1 seg/thread!).
        if (tid < ROWS * 2 * 14) {
            const int sr = tid / 28;
            const int rem28 = tid - sr * 28;
            const int which = rem28 / 14;
            const int seg = rem28 - which * 14;
            const int gr = m0 + sr;
            const bool ok = gr < n_out;
            const int kb = which == 0 ? kb0 : kb1;
            const uintptr_t raw = w_lo + (size_t) (ok ? gr : 0) * kRowBytes + (size_t) kb * 210u;
            const uintptr_t base16 = raw & ~uintptr_t(15);
            const uintptr_t addr = base16 + (size_t) seg * 16u;
            const bool full16 = ok && (addr >= w_lo) && (addr + 16u <= w_hi);
            const uintptr_t src = full16 ? addr : safe16;
            const unsigned sm = (unsigned) __cvta_generic_to_shared(&sw[sr][which][seg * 16]);
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" :: "r"(sm), "l"(src), "r"(full16 ? 16 : 0) : "memory");
        }
        asm volatile("cp.async.commit_group;" ::: "memory");

        // 2. Stage 64 tokens x 16 Q8_1 blocks (1,024 blocks = 2 blocks/thread) overlapped with sw cp.async.cg!
#pragma unroll
        for (int pass = 0; pass < 2; ++pass) {
            const int idx = pass * kThreads + tid;
            const int lt = idx >> 4;     // 0..63
            const int b = idx & 15;      // 0..15 (0..7 -> kb0, 8..15 -> kb1)
            const int slot = (b & 1) | (((b >> 2) & 1) << 1) | (((b >> 1) & 1) << 2) | (b & 8);
            const int t_glob = blk_t0 + lt;
            if (t_glob < T) {
                const int xb = ((b < 8) ? (kb0 * 8 + b) : (kb1 * 8 + (b - 8)));
                const Q81Block& blk = xq[(size_t) t_glob * 64u + (size_t) xb];
                sx_d[lt][slot] = __low2half(blk.ds);
                const uint32_t* s32 = reinterpret_cast<const uint32_t*>(blk.qs);
                *reinterpret_cast<uint4*>(&sx_q[lt][slot][0]) = make_uint4(s32[0], s32[1], s32[2], s32[3]);
                *reinterpret_cast<uint4*>(&sx_q[lt][slot][4]) = make_uint4(s32[4], s32[5], s32[6], s32[7]);
            } else {
                sx_d[lt][slot] = __ushort_as_half(0u);
                *reinterpret_cast<uint4*>(&sx_q[lt][slot][0]) = make_uint4(0u, 0u, 0u, 0u);
                *reinterpret_cast<uint4*>(&sx_q[lt][slot][4]) = make_uint4(0u, 0u, 0u, 0u);
            }
        }

        asm volatile("cp.async.wait_group 0;" ::: "memory");
        // Rare unaligned head/tail edge repair (first or last row of tensor only).
        if (__builtin_expect((m0 == 0 && (w_lo & 15u) != 0u) || (m0 + ROWS >= n_out && (w_hi & 15u) != 0u), 0)) {
            if (tid < ROWS * 2 * 14) {
                const int sr = tid / 28;
                const int rem28 = tid - sr * 28;
                const int which = rem28 / 14;
                const int seg = rem28 - which * 14;
                const int gr = m0 + sr;
                if (gr < n_out) {
                    const int kb = which == 0 ? kb0 : kb1;
                    const uintptr_t raw = w_lo + (size_t) gr * kRowBytes + (size_t) kb * 210u;
                    const uintptr_t base16 = raw & ~uintptr_t(15);
                    const uintptr_t addr = base16 + (size_t) seg * 16u;
                    if ((addr < w_lo) || (addr + 16u > w_hi)) {
                        const uintptr_t lo = addr > raw ? addr : raw;
                        const uintptr_t hi = (addr + 16u) < (raw + 210u) ? (addr + 16u) : (raw + 210u);
                        for (uintptr_t p = lo; p < hi; ++p) {
                            sw[sr][which][(int) (p - base16)] = *reinterpret_cast<const uint8_t*>(p);
                        }
                    }
                }
            }
        }
        __syncthreads();

        if (tok_base < T) {
            int w0a[RPW], w1a[RPW], w0b[RPW], w1b[RPW];
            float d0[RPW], d1[RPW];
            int sc0a[RPW], sc1a[RPW], sc0b[RPW], sc1b[RPW];
#pragma unroll
            for (int r = 0; r < RPW; ++r) {
                if (row_ok[r]) {
                    const int sr = wr_base + r;
                    const int off0 = (int) ((w_lo + (size_t) row_gr[r] * kRowBytes + (size_t) kb0 * 210u) & 15u);
                    const int off1 = (int) ((w_lo + (size_t) row_gr[r] * kRowBytes + (size_t) kb1 * 210u) & 15u);
                    const uint8_t* blk0 = &sw[sr][0][off0];
                    const uint8_t* blk1 = &sw[sr][1][off1];
                    d0[r] = smem_ld_fp16_b2(blk0 + 208);
                    d1[r] = smem_ld_fp16_b2(blk1 + 208);
                    const int8_t* sc0_p = reinterpret_cast<const int8_t*>(blk0 + 192 + scale_off);
                    const int8_t* sc1_p = reinterpret_cast<const int8_t*>(blk1 + 192 + scale_off);
                    sc0a[r] = (int) sc0_p[0];
                    sc1a[r] = (int) sc0_p[4];
                    sc0b[r] = (int) sc1_p[0];
                    sc1b[r] = (int) sc1_p[4];
                    const uint32_t vl0 = smem_ld32_b2(blk0 + 4 * iqs);
                    const uint32_t vh0 = smem_ld32_b2(blk0 + 128 + 4 * qh_word) >> vh_shift;
                    w0a[r] = q6k_sub32_bytes((int) ((vl0 & 0x0F0F0F0Fu) | ((vh0 << 4) & 0x30303030u)));
                    w1a[r] = q6k_sub32_bytes((int) (((vl0 >> 4) & 0x0F0F0F0Fu) | (vh0 & 0x30303030u)));
                    const uint32_t vl1 = smem_ld32_b2(blk1 + 4 * iqs);
                    const uint32_t vh1 = smem_ld32_b2(blk1 + 128 + 4 * qh_word) >> vh_shift;
                    w0b[r] = q6k_sub32_bytes((int) ((vl1 & 0x0F0F0F0Fu) | ((vh1 << 4) & 0x30303030u)));
                    w1b[r] = q6k_sub32_bytes((int) (((vl1 >> 4) & 0x0F0F0F0Fu) | (vh1 & 0x30303030u)));
                } else {
                    d0[r] = 0.0f; d1[r] = 0.0f;
                    sc0a[r] = 0; sc1a[r] = 0; sc0b[r] = 0; sc1b[r] = 0;
                    w0a[r] = 0; w1a[r] = 0; w0b[r] = 0; w1b[r] = 0;
                }
            }

            const int lt_off = tw * NT;
#pragma unroll
            for (int lt = 0; lt < NT; ++lt) {
                const int s_lt = lt_off + lt;
                const int x0a = sx_q[s_lt][s0a][w8];
                const int x1a = sx_q[s_lt][s1a][w8];
                const float dx0a = __half2float(sx_d[s_lt][s0a]);
                const float dx1a = __half2float(sx_d[s_lt][s1a]);
                const int x0b = sx_q[s_lt][s0b][w8];
                const int x1b = sx_q[s_lt][s1b][w8];
                const float dx0b = __half2float(sx_d[s_lt][s0b]);
                const float dx1b = __half2float(sx_d[s_lt][s1b]);
#pragma unroll
                for (int r = 0; r < RPW; ++r) {
                    float s0 = 0.0f;
                    s0 += dx0a * q6k_i2f_small(__dp4a(w0a[r], x0a, 0) * sc0a[r]);
                    s0 += dx1a * q6k_i2f_small(__dp4a(w1a[r], x1a, 0) * sc1a[r]);
                    float s1 = 0.0f;
                    s1 += dx0b * q6k_i2f_small(__dp4a(w0b[r], x0b, 0) * sc0b[r]);
                    s1 += dx1b * q6k_i2f_small(__dp4a(w1b[r], x1b, 0) * sc1b[r]);
                    float sw_v = 0.0f;
                    sw_v += d0[r] * s0;
                    sw_v += d1[r] * s1;
                    acc[r][lt] = (w == 0) ? sw_v : __fadd_rn(acc[r][lt], sw_v);
                }
            }
        }
        __syncthreads();
    }

    if (tok_base < T) {
#pragma unroll
        for (int r = 0; r < RPW; ++r) {
            if (row_ok[r]) {
                const int gr = row_gr[r];
#pragma unroll
                for (int lt = 0; lt < NT; ++lt) {
                    const int t = tok_base + lt;
                    if (t < T) {
                        float v = acc[r][lt];
                        v += __shfl_xor_sync(0xFFFFFFFFu, v, 16);
                        v += __shfl_xor_sync(0xFFFFFFFFu, v, 8);
                        v += __shfl_xor_sync(0xFFFFFFFFu, v, 4);
                        v += __shfl_xor_sync(0xFFFFFFFFu, v, 2);
                        v += __shfl_xor_sync(0xFFFFFFFFu, v, 1);
                        if (iqs == 0) y[(size_t) t * (size_t) n_out + (size_t) gr] = v;
                    }
                }
            }
        }
    }
#else
    (void) weights; (void) xq; (void) y; (void) n_out; (void) T;
#endif
}

// ---- CUDA sm_80+ 0.000000-ULP High-Bandwidth Swizzled INT8 TC Q8_0 Dense Kernel (n_in % 256 == 0, T=1..128) ----
// Matches SmallTraits<Q80Block, 8> (native_q8_0_mmvq) bit-for-bit at full HBM bandwidth:
//   - TW token warp groups x 8 b8 warps (256t for TW=1 BN<=32, 512t for TW=2 BN=64 -> 1 weight pass @ T=64!).
//   - 128-bit cp.async.cg weights + 0-bank-conflict XOR-swizzled xq4 + transposed half2 dx[b8][t0].
//   - Aligned 32-bit SMEM weight loads (direct LDS.32 for odd b8, __funnelshift_r for even b8: zero smem_ld32_b2!).
//   - KMODE=1 (chunks<=4, K=512): zero sw_w overhead.
//   - KMODE=2 (chunks==8, K=2048): stages both (w, w+4) chunks at once and loops q4 outside it=0..1 so
//     sw_w is only [NTILES][4] (16 floats -> 80 floats total -> zero register spills even at 512t BN=64!).
//   - KMODE=0 (general chunks>4, e.g. K=4096): double-buffered sw[2] + xq4[1], BN<=32 (256t).
template <int TW, int NTILES, int KMODE>
__global__ void __launch_bounds__(TW * 256, (TW == 1 && NTILES <= 2) ? 2 : 1) dense_i8_tc_q8_exact_swiz_kernel(
    const uint8_t* __restrict__ weights, const Q81Block* __restrict__ xq,
    float* __restrict__ y, int n_in, int n_out, int T) {
#if !defined(__HIPCC__) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    constexpr int kThreads = TW * 256;
    constexpr int BN_W = NTILES * 8;
    constexpr int BN = TW * BN_W;
    constexpr int XBUFS = (KMODE == 2) ? 2 : 1;

    const int blk_t0 = (int) blockIdx.y * BN;
    if (blk_t0 >= T) return;

    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5;
    const int b8 = warp & 7;      // 0..7
    const int tw = warp >> 3;     // 0..TW-1
    const int lane = tid & 31;
    const int g = lane >> 2;      // 0..7
    const int tig = lane & 3;     // 0..3
    const int lt_base = tw * BN_W;
    const int tok_base = blk_t0 + lt_base;

    const int m0 = (int) blockIdx.x * 16;
    const int r0 = m0 + g;
    const int r1 = r0 + 8;
    const bool v0 = r0 < n_out;
    const bool v1 = r1 < n_out;

    const int chunks = n_in >> 8;
    const int nb32 = n_in >> 5;
    const size_t rbytes = (size_t) chunks * 272u;
    const int nw_act = (chunks < 4) ? chunks : 4;

    constexpr int kRedChunk = (BN_W < 16) ? BN_W : 16;
    __shared__ union {
        struct {
            alignas(16) uint8_t sw[2][16][272];
            alignas(16) uint4 xq4[XBUFS][BN * 16];
            alignas(16) __half dx[XBUFS][8][BN];
        } k;
        struct {
            float red[8][kRedChunk][16];
            float sq4[4][kRedChunk][16];
        } r;
    } u;

    auto stage_w = [&](int chunk, int slot) {
        const size_t coff = (size_t) chunk * 272u;
        if (tid < 256) {
            const int w_row = tid >> 4;
            const int w_seg = tid & 15;
            const bool ok = (m0 + w_row) < n_out;
            const uint8_t* src = weights + (size_t) (ok ? (m0 + w_row) : 0) * rbytes + coff + (size_t) w_seg * 16u;
            const unsigned sm = (unsigned) __cvta_generic_to_shared(&u.k.sw[slot][w_row][w_seg * 16]);
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" :: "r"(sm), "l"(src), "r"(ok ? 16 : 0) : "memory");
        } else if (tid < 272) {
            const int lr = tid - 256;
            const bool ok = (m0 + lr) < n_out;
            const uint8_t* src = weights + (size_t) (ok ? (m0 + lr) : 0) * rbytes + coff + 256u;
            const unsigned sm = (unsigned) __cvta_generic_to_shared(&u.k.sw[slot][lr][256]);
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" :: "r"(sm), "l"(src), "r"(ok ? 16 : 0) : "memory");
        }
        if constexpr (kThreads == 256) {
            if (tid < 16) {
                const bool ok = (m0 + tid) < n_out;
                const uint8_t* src = weights + (size_t) (ok ? (m0 + tid) : 0) * rbytes + coff + 256u;
                const unsigned sm = (unsigned) __cvta_generic_to_shared(&u.k.sw[slot][tid][256]);
                asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" :: "r"(sm), "l"(src), "r"(ok ? 16 : 0) : "memory");
            }
        }
    };

    auto stage_x = [&](int chunk, int xslot) {
        const int kb0 = chunk << 3;
        for (int idx = tid; idx < BN * 8; idx += kThreads) {
            const int tk = idx >> 3;
            const int b = idx & 7;
            const int bs = b ^ (tk & 7);
            const int t_glob = blk_t0 + tk;
            if (t_glob < T) {
                const Q81Block& blk = xq[(size_t) t_glob * (size_t) nb32 + (size_t) (kb0 + b)];
                const uint32_t* s32 = reinterpret_cast<const uint32_t*>(blk.qs);
                u.k.dx[xslot][b][tk] = __low2half(blk.ds);
                u.k.xq4[xslot][tk * 16 + bs] = make_uint4(s32[0], s32[1], s32[2], s32[3]);
                u.k.xq4[xslot][tk * 16 + 8 + bs] = make_uint4(s32[4], s32[5], s32[6], s32[7]);
            } else {
                u.k.dx[xslot][b][tk] = __ushort_as_half(0u);
                u.k.xq4[xslot][tk * 16 + bs] = make_uint4(0u, 0u, 0u, 0u);
                u.k.xq4[xslot][tk * 16 + 8 + bs] = make_uint4(0u, 0u, 0u, 0u);
            }
        }
    };

    auto load_a_q4 = [&](const uint8_t* blk0, const uint8_t* blk1, int q4, uint32_t& a0, uint32_t& a1) {
        a0 = 0u;
        a1 = 0u;
        if (tig < 2) {
            const int widx = q4 * 2 + tig;
            if (b8 & 1) {
                const uint32_t* p0 = reinterpret_cast<const uint32_t*>(blk0 + 2);
                const uint32_t* p1 = reinterpret_cast<const uint32_t*>(blk1 + 2);
                a0 = v0 ? p0[widx] : 0u;
                a1 = v1 ? p1[widx] : 0u;
            } else {
                const uint32_t* p0 = reinterpret_cast<const uint32_t*>(blk0);
                const uint32_t* p1 = reinterpret_cast<const uint32_t*>(blk1);
                a0 = v0 ? __funnelshift_r(p0[widx], p0[widx + 1], 16) : 0u;
                a1 = v1 ? __funnelshift_r(p1[widx], p1[widx + 1], 16) : 0u;
            }
        }
    };

    float acc[4][NTILES][4];
#pragma unroll
    for (int q4 = 0; q4 < 4; ++q4)
#pragma unroll
        for (int nt = 0; nt < NTILES; ++nt) {
            acc[q4][nt][0] = 0.f; acc[q4][nt][1] = 0.f; acc[q4][nt][2] = 0.f; acc[q4][nt][3] = 0.f;
        }

    const int bs = b8 ^ g;

    if constexpr (KMODE == 1) {
        // chunks <= 4 (e.g. K=512): each w has 1 chunk -> zero sw_w array!
        stage_w(0, 0);
        asm volatile("cp.async.commit_group;" ::: "memory");
        for (int w = 0; w < nw_act; ++w) {
            const int cur = w & 1;
            stage_x(w, 0);
            asm volatile("cp.async.wait_group 0;" ::: "memory");
            __syncthreads();
            if (w + 1 < nw_act) {
                stage_w(w + 1, cur ^ 1);
                asm volatile("cp.async.commit_group;" ::: "memory");
            }
            if (tok_base < T) {
                const uint8_t* blk0 = u.k.sw[cur][g] + b8 * 34;
                const uint8_t* blk1 = u.k.sw[cur][g + 8] + b8 * 34;
                const float dw0 = v0 ? smem_ld_fp16_b2(blk0) : 0.0f;
                const float dw1 = v1 ? smem_ld_fp16_b2(blk1) : 0.0f;
                const uint32_t* const s_xq32 = reinterpret_cast<const uint32_t*>(u.k.xq4[0]);
#pragma unroll
                for (int q4 = 0; q4 < 4; ++q4) {
                    uint32_t a0, a1;
                    load_a_q4(blk0, blk1, q4, a0, a1);
                    const int q4_hi = (q4 >> 1) * 8;
                    const int q4_lo = (q4 & 1) * 2 + tig;
#pragma unroll
                    for (int nt = 0; nt < NTILES; ++nt) {
                        const int tg = lt_base + nt * 8 + g;
                        const uint32_t bv = (tig < 2) ? s_xq32[(tg * 16 + q4_hi + bs) * 4 + q4_lo] : 0u;
                        int32_t d[4] = {0, 0, 0, 0};
                        mma_s8_m16n8k16(d, a0, a1, bv);
                        const int t0 = lt_base + nt * 8 + 2 * tig;
                        const float2 dx01 = __half22float2(*reinterpret_cast<const __half2*>(&u.k.dx[0][b8][t0]));
                        const float v00 = (dw0 * dx01.x) * (float) d[0];
                        const float v01 = (dw0 * dx01.y) * (float) d[1];
                        const float v10 = (dw1 * dx01.x) * (float) d[2];
                        const float v11 = (dw1 * dx01.y) * (float) d[3];
                        acc[q4][nt][0] = (w == 0) ? v00 : __fadd_rn(acc[q4][nt][0], v00);
                        acc[q4][nt][1] = (w == 0) ? v01 : __fadd_rn(acc[q4][nt][1], v01);
                        acc[q4][nt][2] = (w == 0) ? v10 : __fadd_rn(acc[q4][nt][2], v10);
                        acc[q4][nt][3] = (w == 0) ? v11 : __fadd_rn(acc[q4][nt][3], v11);
                    }
                }
            }
            __syncthreads();
        }
    } else if constexpr (KMODE == 2) {
        // chunks == 8 (K=2048): stage both (w, w+4) at once, loop q4 outside it=0..1 -> sw_w is scalar!
#pragma unroll 1
        for (int w = 0; w < 4; ++w) {
            stage_w(w, 0);
            stage_w(w + 4, 1);
            asm volatile("cp.async.commit_group;" ::: "memory");
            stage_x(w, 0);
            stage_x(w + 4, 1);
            asm volatile("cp.async.wait_group 0;" ::: "memory");
            __syncthreads();

            if (tok_base < T) {
                const uint8_t* blk0_a = u.k.sw[0][g] + b8 * 34;
                const uint8_t* blk1_a = u.k.sw[0][g + 8] + b8 * 34;
                const uint8_t* blk0_b = u.k.sw[1][g] + b8 * 34;
                const uint8_t* blk1_b = u.k.sw[1][g + 8] + b8 * 34;
                const float dw0_a = v0 ? smem_ld_fp16_b2(blk0_a) : 0.0f;
                const float dw1_a = v1 ? smem_ld_fp16_b2(blk1_a) : 0.0f;
                const float dw0_b = v0 ? smem_ld_fp16_b2(blk0_b) : 0.0f;
                const float dw1_b = v1 ? smem_ld_fp16_b2(blk1_b) : 0.0f;
                const uint32_t* const s_xq32_a = reinterpret_cast<const uint32_t*>(u.k.xq4[0]);
                const uint32_t* const s_xq32_b = reinterpret_cast<const uint32_t*>(u.k.xq4[1]);
#pragma unroll
                for (int q4 = 0; q4 < 4; ++q4) {
                    const int q4_hi = (q4 >> 1) * 8;
                    const int q4_lo = (q4 & 1) * 2 + tig;
                    uint32_t a0_a, a1_a, a0_b, a1_b;
                    load_a_q4(blk0_a, blk1_a, q4, a0_a, a1_a);
                    load_a_q4(blk0_b, blk1_b, q4, a0_b, a1_b);
#pragma unroll
                    for (int nt = 0; nt < NTILES; ++nt) {
                        const int tg = lt_base + nt * 8 + g;
                        const int xoff = (tg * 16 + q4_hi + bs) * 4 + q4_lo;
                        const int t0 = lt_base + nt * 8 + 2 * tig;
                        const uint32_t bv_a = (tig < 2) ? s_xq32_a[xoff] : 0u;
                        const uint32_t bv_b = (tig < 2) ? s_xq32_b[xoff] : 0u;
                        int32_t da[4] = {0, 0, 0, 0};
                        int32_t db[4] = {0, 0, 0, 0};
                        mma_s8_m16n8k16(da, a0_a, a1_a, bv_a);
                        mma_s8_m16n8k16(db, a0_b, a1_b, bv_b);
                        const float2 dxa = __half22float2(*reinterpret_cast<const __half2*>(&u.k.dx[0][b8][t0]));
                        const float2 dxb = __half22float2(*reinterpret_cast<const __half2*>(&u.k.dx[1][b8][t0]));
                        float sw0 = 0.0f, sw1 = 0.0f, sw2 = 0.0f, sw3 = 0.0f;
                        sw0 += (dw0_a * dxa.x) * (float) da[0];
                        sw1 += (dw0_a * dxa.y) * (float) da[1];
                        sw2 += (dw1_a * dxa.x) * (float) da[2];
                        sw3 += (dw1_a * dxa.y) * (float) da[3];
                        sw0 += (dw0_b * dxb.x) * (float) db[0];
                        sw1 += (dw0_b * dxb.y) * (float) db[1];
                        sw2 += (dw1_b * dxb.x) * (float) db[2];
                        sw3 += (dw1_b * dxb.y) * (float) db[3];
                        acc[q4][nt][0] = (w == 0) ? sw0 : __fadd_rn(acc[q4][nt][0], sw0);
                        acc[q4][nt][1] = (w == 0) ? sw1 : __fadd_rn(acc[q4][nt][1], sw1);
                        acc[q4][nt][2] = (w == 0) ? sw2 : __fadd_rn(acc[q4][nt][2], sw2);
                        acc[q4][nt][3] = (w == 0) ? sw3 : __fadd_rn(acc[q4][nt][3], sw3);
                    }
                }
            }
            __syncthreads();
        }
    } else {
        // General chunks > 4 (e.g. K=4096): double-buffered sw[2] + xq4[1], TW=1 (256t).
        stage_w(0, 0);
        asm volatile("cp.async.commit_group;" ::: "memory");
        int slot = 0;
        for (int w = 0; w < nw_act; ++w) {
            float sw_w[4][NTILES][4];
#pragma unroll
            for (int q4 = 0; q4 < 4; ++q4)
#pragma unroll
                for (int nt = 0; nt < NTILES; ++nt) {
                    sw_w[q4][nt][0] = 0.f; sw_w[q4][nt][1] = 0.f; sw_w[q4][nt][2] = 0.f; sw_w[q4][nt][3] = 0.f;
                }
            for (int chunk = w; chunk < chunks; chunk += 4) {
                const int cur = slot;
                stage_x(chunk, 0);
                asm volatile("cp.async.wait_group 0;" ::: "memory");
                __syncthreads();
                const int next_chunk = (chunk + 4 < chunks) ? (chunk + 4) : ((w + 1 < nw_act) ? (w + 1) : -1);
                if (next_chunk >= 0) {
                    stage_w(next_chunk, cur ^ 1);
                    asm volatile("cp.async.commit_group;" ::: "memory");
                }
                if (tok_base < T) {
                    const uint8_t* blk0 = u.k.sw[cur][g] + b8 * 34;
                    const uint8_t* blk1 = u.k.sw[cur][g + 8] + b8 * 34;
                    const float dw0 = v0 ? smem_ld_fp16_b2(blk0) : 0.0f;
                    const float dw1 = v1 ? smem_ld_fp16_b2(blk1) : 0.0f;
                    const uint32_t* const s_xq32 = reinterpret_cast<const uint32_t*>(u.k.xq4[0]);
#pragma unroll
                    for (int q4 = 0; q4 < 4; ++q4) {
                        uint32_t a0, a1;
                        load_a_q4(blk0, blk1, q4, a0, a1);
                        const int q4_hi = (q4 >> 1) * 8;
                        const int q4_lo = (q4 & 1) * 2 + tig;
#pragma unroll
                        for (int nt = 0; nt < NTILES; ++nt) {
                            const int tg = lt_base + nt * 8 + g;
                            const uint32_t bv = (tig < 2) ? s_xq32[(tg * 16 + q4_hi + bs) * 4 + q4_lo] : 0u;
                            int32_t d[4] = {0, 0, 0, 0};
                            mma_s8_m16n8k16(d, a0, a1, bv);
                            const int t0 = lt_base + nt * 8 + 2 * tig;
                            const float2 dx01 = __half22float2(*reinterpret_cast<const __half2*>(&u.k.dx[0][b8][t0]));
                            sw_w[q4][nt][0] += (dw0 * dx01.x) * (float) d[0];
                            sw_w[q4][nt][1] += (dw0 * dx01.y) * (float) d[1];
                            sw_w[q4][nt][2] += (dw1 * dx01.x) * (float) d[2];
                            sw_w[q4][nt][3] += (dw1 * dx01.y) * (float) d[3];
                        }
                    }
                }
                slot ^= 1;
                __syncthreads();
            }
#pragma unroll
            for (int q4 = 0; q4 < 4; ++q4)
#pragma unroll
                for (int nt = 0; nt < NTILES; ++nt)
#pragma unroll
                    for (int k = 0; k < 4; ++k)
                        acc[q4][nt][k] = (w == 0) ? sw_w[q4][nt][k] : __fadd_rn(acc[q4][nt][k], sw_w[q4][nt][k]);
        }
    }

    // Exact xor-16,8,4 (over b8=0..7) then xor-2,1 (over q4=0..3) reduction in compact 16-tok chunks (12 KiB union!).
    constexpr int kRedTiles = kRedChunk >> 3;
#pragma unroll
    for (int tw_i = 0; tw_i < TW; ++tw_i) {
#pragma unroll
        for (int nt_base = 0; nt_base < NTILES; nt_base += kRedTiles) {
            const int g_t0 = blk_t0 + tw_i * BN_W + nt_base * 8;
            const int g_tcnt = (g_t0 < T) ? ((T - g_t0 < kRedChunk) ? (T - g_t0) : kRedChunk) : 0;
            if (g_tcnt > 0) {
#pragma unroll
                for (int q4 = 0; q4 < 4; ++q4) {
                    if (tw == tw_i) {
#pragma unroll
                        for (int nti = 0; nti < kRedTiles; ++nti) {
                            const int nt = nt_base + nti;
                            const int lt0 = nti * 8 + 2 * tig;
                            const int lt1 = lt0 + 1;
                            u.r.red[b8][lt0][g] = acc[q4][nt][0];
                            u.r.red[b8][lt1][g] = acc[q4][nt][1];
                            u.r.red[b8][lt0][8 + g] = acc[q4][nt][2];
                            u.r.red[b8][lt1][8 + g] = acc[q4][nt][3];
                        }
                    }
                    __syncthreads();
                    for (int idx = tid; idx < g_tcnt * 16; idx += kThreads) {
                        const int lt = idx >> 4;
                        const int lr = idx & 15;
                        const float p0 = __fadd_rn(u.r.red[0][lt][lr], u.r.red[4][lt][lr]);
                        const float p1 = __fadd_rn(u.r.red[1][lt][lr], u.r.red[5][lt][lr]);
                        const float p2 = __fadd_rn(u.r.red[2][lt][lr], u.r.red[6][lt][lr]);
                        const float p3 = __fadd_rn(u.r.red[3][lt][lr], u.r.red[7][lt][lr]);
                        u.r.sq4[q4][lt][lr] = __fadd_rn(__fadd_rn(p0, p2), __fadd_rn(p1, p3));
                    }
                    __syncthreads();
                }
                for (int idx = tid; idx < g_tcnt * 16; idx += kThreads) {
                    const int lt = idx >> 4;
                    const int lr = idx & 15;
                    const int row = m0 + lr;
                    if (row < n_out) {
                        const float s0 = __fadd_rn(u.r.sq4[0][lt][lr], u.r.sq4[2][lt][lr]);
                        const float s1 = __fadd_rn(u.r.sq4[1][lt][lr], u.r.sq4[3][lt][lr]);
                        y[(size_t) (g_t0 + lt) * (size_t) n_out + (size_t) row] = __fadd_rn(s0, s1);
                    }
                }
                if (nt_base + kRedTiles < NTILES || tw_i + 1 < TW) __syncthreads();
            }
        }
    }
#else
    (void) weights; (void) xq; (void) y; (void) n_in; (void) n_out; (void) T;
#endif
}

static bool dense_i8_tc_exact_cuda_hw_ok() {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { (void) cudaGetLastError(); return false; }
    static std::atomic<int> ready[64]{};
    int v = ready[dev].load(std::memory_order_acquire);
    if (v == 0) {
        cudaStreamCaptureMode prev_mode = cudaStreamCaptureModeRelaxed;
        const bool swapped = (cudaThreadExchangeStreamCaptureMode(&prev_mode) == cudaSuccess);
        cudaFuncAttributes fa0{}, fa1{}, fa2{}, fa3{};
        const bool ok = cudaFuncGetAttributes(&fa0, dense_i8_tc_q6k_exact_k2048_wide_kernel) == cudaSuccess &&
                        fa0.binaryVersion >= 80 && fa0.ptxVersion >= 80 &&
                        cudaFuncGetAttributes(&fa1, dense_i8_tc_q8_exact_swiz_kernel<2, 4, 2>) == cudaSuccess &&
                        fa1.binaryVersion >= 80 && fa1.ptxVersion >= 80 &&
                        cudaFuncGetAttributes(&fa2, dense_i8_tc_q8_exact_swiz_kernel<2, 4, 1>) == cudaSuccess &&
                        fa2.binaryVersion >= 80 && fa2.ptxVersion >= 80 &&
                        cudaFuncGetAttributes(&fa3, dense_i8_tc_q8_exact_swiz_kernel<1, 4, 0>) == cudaSuccess &&
                        fa3.binaryVersion >= 80 && fa3.ptxVersion >= 80;
        if (!ok) (void) cudaGetLastError();
        if (swapped) cudaThreadExchangeStreamCaptureMode(&prev_mode);
        v = ok ? 1 : -1;
        ready[dev].store(v, std::memory_order_release);
    }
    return v > 0;
}
#endif

bool dense_i8_tc_mmvq_exact_cuda(int ggml_type, const void* weights, const void* x_q8_1, float* y,
                                 int n_in, int n_out, int T, void* stream) {
#if !defined(__HIPCC__)
    if (weights == nullptr || x_q8_1 == nullptr || y == nullptr || T < 1 || T > 128 || n_out <= 0 || n_in <= 0)
        return false;
    if ((n_in % 256) != 0 || !dense_i8_tc_exact_cuda_hw_ok()) return false;
    const auto* w = reinterpret_cast<const uint8_t*>(weights);
    const auto* xq = reinterpret_cast<const Q81Block*>(x_q8_1);
    const cudaStream_t s = static_cast<cudaStream_t>(stream);

    if (ggml_type == kTypeQ6_K && n_in == 2048) {
        if (T <= 8) {
            dense_i8_tc_q6k_exact_k2048_kernel<8, 1, 2, 8><<<dim3((unsigned) ((n_out + 15) / 16), 1u), 256, 0, s>>>(w, xq, y, n_out, T);
        } else if (T <= 16) {
            dense_i8_tc_q6k_exact_k2048_kernel<4, 2, 4, 8><<<dim3((unsigned) ((n_out + 15) / 16), 1u), 256, 0, s>>>(w, xq, y, n_out, T);
        } else if (T <= 32) {
            dense_i8_tc_q6k_exact_k2048_kernel<2, 4, 4, 8><<<dim3((unsigned) ((n_out + 7) / 8), 1u), 256, 0, s>>>(w, xq, y, n_out, T);
        } else {
            const unsigned grid_m = (unsigned) ((n_out + 7) / 8);
            const unsigned grid_t = (unsigned) ((T + 63) / 64);
            dense_i8_tc_q6k_exact_k2048_wide_kernel<<<dim3(grid_m, grid_t), 512, 0, s>>>(w, xq, y, n_out, T);
        }
        return cudaGetLastError() == cudaSuccess;
    }
    if (ggml_type == kTypeQ8_0 && (((uintptr_t) w & 15u) == 0)) {
        const unsigned grid_m = (unsigned) ((n_out + 15) / 16);
        const int chunks = n_in >> 8;
        if (chunks <= 4) {
            if (T <= 8)       dense_i8_tc_q8_exact_swiz_kernel<1, 1, 1><<<dim3(grid_m, 1u), 256, 0, s>>>(w, xq, y, n_in, n_out, T);
            else if (T <= 16) dense_i8_tc_q8_exact_swiz_kernel<1, 2, 1><<<dim3(grid_m, 1u), 256, 0, s>>>(w, xq, y, n_in, n_out, T);
            else if (T <= 32) dense_i8_tc_q8_exact_swiz_kernel<1, 4, 1><<<dim3(grid_m, 1u), 256, 0, s>>>(w, xq, y, n_in, n_out, T);
            else if (n_out >= 2048) dense_i8_tc_q8_exact_swiz_kernel<2, 4, 1><<<dim3(grid_m, (unsigned) ((T + 63) / 64)), 512, 0, s>>>(w, xq, y, n_in, n_out, T);
            else              dense_i8_tc_q8_exact_swiz_kernel<1, 4, 1><<<dim3(grid_m, (unsigned) ((T + 31) / 32)), 256, 0, s>>>(w, xq, y, n_in, n_out, T);
        } else if (chunks == 8) {
            if (T <= 8)       dense_i8_tc_q8_exact_swiz_kernel<1, 1, 2><<<dim3(grid_m, 1u), 256, 0, s>>>(w, xq, y, n_in, n_out, T);
            else if (T <= 16) dense_i8_tc_q8_exact_swiz_kernel<1, 2, 2><<<dim3(grid_m, 1u), 256, 0, s>>>(w, xq, y, n_in, n_out, T);
            else if (T <= 32) dense_i8_tc_q8_exact_swiz_kernel<1, 4, 2><<<dim3(grid_m, 1u), 256, 0, s>>>(w, xq, y, n_in, n_out, T);
            else if (n_out >= 2048) dense_i8_tc_q8_exact_swiz_kernel<2, 4, 2><<<dim3(grid_m, (unsigned) ((T + 63) / 64)), 512, 0, s>>>(w, xq, y, n_in, n_out, T);
            else              dense_i8_tc_q8_exact_swiz_kernel<1, 4, 2><<<dim3(grid_m, (unsigned) ((T + 31) / 32)), 256, 0, s>>>(w, xq, y, n_in, n_out, T);
        } else {
            if (T <= 8)       dense_i8_tc_q8_exact_swiz_kernel<1, 1, 0><<<dim3(grid_m, 1u), 256, 0, s>>>(w, xq, y, n_in, n_out, T);
            else if (T <= 16) dense_i8_tc_q8_exact_swiz_kernel<1, 2, 0><<<dim3(grid_m, 1u), 256, 0, s>>>(w, xq, y, n_in, n_out, T);
            else              dense_i8_tc_q8_exact_swiz_kernel<1, 4, 0><<<dim3(grid_m, (unsigned) ((T + 31) / 32)), 256, 0, s>>>(w, xq, y, n_in, n_out, T);
        }
        return cudaGetLastError() == cudaSuccess;
    }
    return false;
#else
    (void) ggml_type; (void) weights; (void) x_q8_1; (void) y; (void) n_in; (void) n_out; (void) T; (void) stream;
    return false;
#endif
}

bool dense_i8_tc_mmvq(int ggml_type, const void* weights, const void* x_q8_1, float* y,
                      int n_in, int n_out, int T, void* stream) {
    if (!dense_i8_tc_supported() || !dense_i8_tc_type_ok(ggml_type)) return false;
    if (weights == nullptr || x_q8_1 == nullptr || y == nullptr || T < 1 || T > 128 || n_out <= 0 || n_in <= 0)
        return false;
    const int align_k = (ggml_type == kTypeQ8_0 || ggml_type == kTypeIQ4_NL) ? 32 : 256;
    if ((n_in % align_k) != 0) return false;

    const cudaStream_t s = static_cast<cudaStream_t>(stream);
#if defined(__HIPCC__)
    if (T > 64) {
        const auto* xq_all = reinterpret_cast<const Q81Block*>(x_q8_1);
        const size_t x_col_blk = (size_t) (n_in >> 5);
        for (int t0 = 0; t0 < T; t0 += 64) {
            const int nt = (T - t0 > 64) ? 64 : (T - t0);
            if (!r97_dense::launch(ggml_type, weights, xq_all + (size_t) t0 * x_col_blk,
                                   y + (size_t) t0 * (size_t) n_out, n_in, n_out, nt, s))
                return false;
        }
        return true;
    }
    return r97_dense::launch(ggml_type, weights, x_q8_1, y, n_in, n_out, T, s);
#else
    if ((strata::core::kqp_cuda_exact() || strata::core::kqp_parallel_exact()) &&
        (ggml_type == kTypeQ8_0 || ggml_type == kTypeQ6_K)) {
        if (dense_i8_tc_mmvq_exact_cuda(ggml_type, weights, x_q8_1, y, n_in, n_out, T, stream)) {
            return true;
        }
    }
    if (T > 64) {
        const auto* xq_all = reinterpret_cast<const Q81Block*>(x_q8_1);
        const size_t x_col_blk = (size_t) (n_in >> 5);
        for (int t0 = 0; t0 < T; t0 += 64) {
            const int nt = (T - t0 > 64) ? 64 : (T - t0);
            if (!dense_i8_tc_mmvq(ggml_type, weights, xq_all + (size_t) t0 * x_col_blk,
                                  y + (size_t) t0 * (size_t) n_out, n_in, n_out, nt, stream))
                return false;
        }
        return true;
    }
    const unsigned grid = (unsigned) ((n_out + 15) / 16);
    const auto* w = reinterpret_cast<const uint8_t*>(weights);
    const auto* xq = reinterpret_cast<const Q81Block*>(x_q8_1);

#if !defined(__HIPCC__) && (STRATA_VERIFY_MAX_T > 32)
    if (T > 32 && dense_i8_tc_l2act_ok(ggml_type, w, xq, n_in, T)) {
        dense_i8_tc_l2act_kernel<8><<<grid, 256, 0, s>>>(w, xq, y, n_in, n_out, T);
        return cudaGetLastError() == cudaSuccess;
    }
#endif
    static const bool q8_smem = [] {
        const char* e = std::getenv("STRATA_Q8_SMEM");
        return !(e != nullptr && e[0] == '0');
    }();
#if !defined(__HIPCC__)
    if (q8_smem && ggml_type == kTypeQ8_0 && T <= 8 && (n_in % 512) == 0 &&
        (((uintptr_t) w & 15u) == 0) && (((uintptr_t) xq & 15u) == 0) && dense_i8_tc_k512_ok()) {
        dense_i8_tc_q8_k512_kernel<<<grid, 256, 0, s>>>(w, reinterpret_cast<const uint8_t*>(xq), y, n_in, n_out, T);
        return cudaGetLastError() == cudaSuccess;
    }
#endif
    if (q8_smem && ggml_type == kTypeQ8_0 && (n_in % 256) == 0 && (((uintptr_t) w & 15u) == 0)) {
        const int cpmode = dense_i8_tc_cpasync_mode(w, xq, n_in);
        if (cpmode == 2 && (T <= 8 || STRATA_VERIFY_MAX_T > 8)) {
            if (T <= 8)       launch_pdl(dense_i8_tc_q8_cpasync_kernel<8, 1, 1, true>, dim3(grid), dim3(256), 0, s, w, xq, y, n_in, n_out, T);
#if STRATA_VERIFY_MAX_T > 8
            else if (T <= 16) launch_pdl(dense_i8_tc_q8_cpasync_kernel<8, 1, 2, true>, dim3(grid), dim3(256), 0, s, w, xq, y, n_in, n_out, T);
            else if (T <= 24) launch_pdl(dense_i8_tc_q8_swiz_cpasync_kernel<1, 8, 1, 3, 2, 4, true, false>, dim3(grid), dim3(256), 0, s, w, y, n_out, 0, (const uint8_t*) nullptr, (float*) nullptr, 0, 0, (const uint8_t*) nullptr, (float*) nullptr, 0, xq, n_in, T);
            else if (T <= 32) launch_pdl(dense_i8_tc_q8_swiz_cpasync_kernel<1, 8, 1, 4, 2, 4, true, false>, dim3(grid), dim3(256), 0, s, w, y, n_out, 0, (const uint8_t*) nullptr, (float*) nullptr, 0, 0, (const uint8_t*) nullptr, (float*) nullptr, 0, xq, n_in, T);
            else if (n_out >= 4096) launch_pdl(dense_i8_tc_q8_swiz_cpasync_kernel<2, 2, 2, 4, 2, 2, true, false>, dim3((unsigned) ((n_out + 31) / 32)), dim3(256), 0, s, w, y, n_out, 0, (const uint8_t*) nullptr, (float*) nullptr, 0, 0, (const uint8_t*) nullptr, (float*) nullptr, 0, xq, n_in, T);
            else              launch_pdl(dense_i8_tc_q8_cpasync_kernel<4, 2, 4, true>, dim3(grid), dim3(256), 0, s, w, xq, y, n_in, n_out, T);
#endif
            return cudaGetLastError() == cudaSuccess;
        } else if (cpmode == 1 && (T <= 8 || STRATA_VERIFY_MAX_T > 8)) {
            if (T <= 8)       dense_i8_tc_q8_cpasync_kernel<8, 1, 1, false><<<grid, 256, 0, s>>>(w, xq, y, n_in, n_out, T);
#if STRATA_VERIFY_MAX_T > 8
            else if (T <= 16) dense_i8_tc_q8_cpasync_kernel<8, 1, 2, false><<<grid, 256, 0, s>>>(w, xq, y, n_in, n_out, T);
            else if (T <= 24) dense_i8_tc_q8_swiz_cpasync_kernel<1, 8, 1, 3, 2, 4, false, false><<<grid, 256, 0, s>>>(w, y, n_out, 0, nullptr, nullptr, 0, 0, nullptr, nullptr, 0, xq, n_in, T);
            else if (T <= 32) dense_i8_tc_q8_swiz_cpasync_kernel<1, 8, 1, 4, 2, 4, false, false><<<grid, 256, 0, s>>>(w, y, n_out, 0, nullptr, nullptr, 0, 0, nullptr, nullptr, 0, xq, n_in, T);
            else if (n_out >= 4096) dense_i8_tc_q8_swiz_cpasync_kernel<2, 2, 2, 4, 2, 2, false, false><<<(unsigned) ((n_out + 31) / 32), 256, 0, s>>>(w, y, n_out, 0, nullptr, nullptr, 0, 0, nullptr, nullptr, 0, xq, n_in, T);
            else              dense_i8_tc_q8_cpasync_kernel<4, 2, 4, false><<<grid, 256, 0, s>>>(w, xq, y, n_in, n_out, T);
#endif
            return cudaGetLastError() == cudaSuccess;
        }
        if (T <= 8)       dense_i8_tc_q8_smem_kernel<8, 1, 1><<<grid, 256, 0, s>>>(w, xq, y, n_in, n_out, T);
        else if (T <= 16) dense_i8_tc_q8_smem_kernel<8, 1, 2><<<grid, 256, 0, s>>>(w, xq, y, n_in, n_out, T);
        else if (T <= 24) dense_i8_tc_q8_smem_kernel<8, 1, 3><<<grid, 256, 0, s>>>(w, xq, y, n_in, n_out, T);
        else if (T <= 32) dense_i8_tc_q8_smem_kernel<8, 1, 4><<<grid, 256, 0, s>>>(w, xq, y, n_in, n_out, T);
        else if (n_out >= 4096) dense_i8_tc_q8_smem_bm32_kernel<<<(unsigned) ((n_out + 31) / 32), 256, 0, s>>>(w, xq, y, n_in, n_out, T);
        else              dense_i8_tc_q8_smem_kernel<4, 2, 4><<<grid, 256, 0, s>>>(w, xq, y, n_in, n_out, T);
        return cudaGetLastError() == cudaSuccess;
    }

    if (ggml_type == kTypeQ6_K) {
        const int q6mode = dense_i8_tc_q6k_cpasync_mode(w, xq, n_in);
        if (q6mode > 0) {
            if (T <= 8) {
                dense_i8_tc_q6k_bm16_cpasync_kernel<8, 1, 1><<<grid, 256, 0, s>>>(w, xq, y, n_in, n_out, T);
            } else if (T <= 16) {
                dense_i8_tc_q6k_bm16_cpasync_kernel<8, 1, 2><<<grid, 256, 0, s>>>(w, xq, y, n_in, n_out, T);
            } else if (T <= 24) {
                if (n_out >= 16384) {
                    const unsigned gy = (unsigned) std::min<int64_t>(((int64_t) n_out + 31) / 32, 65535LL);
                    dense_i8_tc_q6k_wide_cpasync_kernel<4, 1><<<dim3(1u, gy), 256, 0, s>>>(
                        w, xq, y, (int64_t) T, (int64_t) n_out, (int64_t) n_in, (int64_t) n_out, 0.0f);
                } else {
                    dense_i8_tc_q6k_bm16_cpasync_kernel<8, 1, 3><<<grid, 256, 0, s>>>(w, xq, y, n_in, n_out, T);
                }
            } else if (T <= 32) {
                if (n_out >= 16384) {
                    const unsigned gy = (unsigned) std::min<int64_t>(((int64_t) n_out + 31) / 32, 65535LL);
                    dense_i8_tc_q6k_wide_cpasync_kernel<4, 1><<<dim3(1u, gy), 256, 0, s>>>(
                        w, xq, y, (int64_t) T, (int64_t) n_out, (int64_t) n_in, (int64_t) n_out, 0.0f);
                } else {
                    dense_i8_tc_q6k_bm16_cpasync_kernel<8, 1, 4><<<grid, 256, 0, s>>>(w, xq, y, n_in, n_out, T);
                }
            } else if (n_out >= 4096) {
                const unsigned gy = (unsigned) std::min<int64_t>(((int64_t) n_out + 63) / 64, 65535LL);
                dense_i8_tc_q6k_bm64_cpasync_kernel<<<dim3(1u, gy), 256, 0, s>>>(
                    w, xq, y, (int64_t) T, (int64_t) n_out, (int64_t) n_in, (int64_t) n_out, 0.0f);
            } else {
                dense_i8_tc_q6k_bm16_cpasync_kernel<2, 4, 2><<<grid, 256, 0, s>>>(w, xq, y, n_in, n_out, T);
            }
            return cudaGetLastError() == cudaSuccess;
        }
    }

    static const int wide_min_t = [] {
        const char* e = std::getenv("STRATA_DENSE_WIDE_MIN_T");
        return (e != nullptr && e[0] != '\0') ? std::atoi(e) : 12;
    }();
    static const int wide_min_n = [] {
        const char* e = std::getenv("STRATA_DENSE_WIDE_MIN_N");
        return (e != nullptr && e[0] != '\0') ? std::atoi(e) : 16384;
    }();
    static const int prefill_min_n = [] {
        const char* e = std::getenv("STRATA_DENSE_PREFILL_MIN_N");
        return (e != nullptr && e[0] != '\0') ? std::atoi(e) : 4096;
    }();
    auto launch = [&](auto type_tag) {
        constexpr int GT = decltype(type_tag)::value;
        static const bool head_wide2 = [] {
            const char* e = std::getenv("STRATA_HEAD_WIDE2");
            return e != nullptr && e[0] == '1';
        }();
#if STRATA_VERIFY_MAX_T > 8
        // REVIEW-NV S9: asked per device (a process-wide answer from the first card left y unwritten on an sm_75 card beside an sm_86 one)
        const bool wide_sm80_ok = [] {
#if defined(__HIPCC__) || defined(STRATA_USE_HIP)
            return false;   // the wide kernel's body is compiled out on HIP (and hip_compat maps no cudaFuncGetAttributes)
#else
            static strata::core::PerDeviceFlag<> flag;
            int dev = 0;
            if (cudaGetDevice(&dev) != cudaSuccess) { (void) cudaGetLastError(); return false; }
            return flag.get(dev, [](int) {
                cudaFuncAttributes fa{};
                const bool ok = cudaFuncGetAttributes(&fa, dense_i8_tc_decode_wide_kernel<kTypeQ6_K, 64, 2>) == cudaSuccess &&
                                fa.binaryVersion >= 80 && fa.ptxVersion >= 80;
                if (!ok) (void) cudaGetLastError();
                return ok;
            });
#endif
        }();
        if (T > 32) {
            if constexpr (GT != kTypeIQ3_S) {
                if (head_wide2 && wide_sm80_ok && n_out >= wide_min_n) {
                    const unsigned gw = (unsigned) ((n_out + 63) / 64);
                    dense_i8_tc_decode_wide_kernel<GT, 64, 4><<<dim3(gw, 2u), 128, 0, s>>>(w, xq, y, n_in, n_out, T);
                    return;
                }
            }
            if (n_out >= prefill_min_n) {
                const unsigned gy = (unsigned) std::min<int64_t>(((int64_t) n_out + 63) / 64, 65535LL);
                dense_i8_tc_prefill_kernel<GT><<<dim3(1u, gy), 256, 0, s>>>(
                    w, xq, y, (int64_t) T, (int64_t) n_out, (int64_t) n_in, (int64_t) n_out, 0.0f);
            } else {
                dense_i8_tc_decode_ksplit_kernel<GT, 4><<<dim3(grid, 2u), 256, 0, s>>>(w, xq, y, n_in, n_out, T);
            }
        } else if (wide_min_t > 0 && wide_sm80_ok && T >= wide_min_t && n_out >= wide_min_n && GT != kTypeIQ3_S) {
            if constexpr (GT != kTypeIQ3_S) {
                const unsigned gw = (unsigned) ((n_out + 63) / 64);
                if (T <= 16) dense_i8_tc_decode_wide_kernel<GT, 64, 2><<<gw, 128, 0, s>>>(w, xq, y, n_in, n_out, T);
                else if (T <= 24) dense_i8_tc_decode_wide_kernel<GT, 64, 3><<<gw, 128, 0, s>>>(w, xq, y, n_in, n_out, T);
                else dense_i8_tc_decode_wide_kernel<GT, 64, 4><<<gw, 128, 0, s>>>(w, xq, y, n_in, n_out, T);
            }
        } else
#endif
        if (T <= 8) {
            dense_i8_tc_decode_ksplit_kernel<GT, 1><<<grid, 256, 0, s>>>(w, xq, y, n_in, n_out, T);
        } else if (T <= 16) {
            dense_i8_tc_decode_ksplit_kernel<GT, 2><<<grid, 256, 0, s>>>(w, xq, y, n_in, n_out, T);
        } else if (T <= 24) {
            dense_i8_tc_decode_ksplit_kernel<GT, 3><<<grid, 256, 0, s>>>(w, xq, y, n_in, n_out, T);
        } else if (T <= 32) {
            dense_i8_tc_decode_ksplit_kernel<GT, 4><<<grid, 256, 0, s>>>(w, xq, y, n_in, n_out, T);
        } else {
            dense_i8_tc_decode_ksplit_kernel<GT, 4><<<dim3(grid, 2u), 256, 0, s>>>(w, xq, y, n_in, n_out, T);
        }
    };

    switch (ggml_type) {
        case kTypeQ8_0: launch(std::integral_constant<int, kTypeQ8_0>{}); break;
        case kTypeQ2_K: launch(std::integral_constant<int, kTypeQ2_K>{}); break;
        case kTypeQ3_K: launch(std::integral_constant<int, kTypeQ3_K>{}); break;
        case kTypeQ4_K: launch(std::integral_constant<int, kTypeQ4_K>{}); break;
        case kTypeQ5_K: launch(std::integral_constant<int, kTypeQ5_K>{}); break;
        case kTypeQ6_K: launch(std::integral_constant<int, kTypeQ6_K>{}); break;
        case kTypeIQ3_XXS: launch(std::integral_constant<int, kTypeIQ3_XXS>{}); break;
        case kTypeIQ4_NL: launch(std::integral_constant<int, kTypeIQ4_NL>{}); break;
        case kTypeIQ3_S: launch(std::integral_constant<int, kTypeIQ3_S>{}); break;
        case kTypeIQ4_XS: launch(std::integral_constant<int, kTypeIQ4_XS>{}); break;
        default: return false;
    }
    return cudaGetLastError() == cudaSuccess;
#endif
}


bool dense_i8_tc_mmvq_exact_r97(int ggml_type, const void* weights, const void* x_q8_1, float* y,
                                int n_in, int n_out, int T, void* stream) {
#if defined(__HIPCC__) && !defined(STRATA_HIP_GFX906)
    if (strata::core::kqp_amd_wmma_dense()) {
        if (r97_dense::launch_kqp_exact_hip(ggml_type, weights, x_q8_1, y, n_in, n_out, T, static_cast<cudaStream_t>(stream)))
            return true;
    }
    if (!strata::core::r9700_q4_dense_exact_wmma()) return false;
    return r97_dense::launch_exact_r97(ggml_type, weights, x_q8_1, y, n_in, n_out, T, static_cast<cudaStream_t>(stream));
#else
    (void) ggml_type; (void) weights; (void) x_q8_1; (void) y; (void) n_in; (void) n_out; (void) T; (void) stream;
    return false;
#endif
}

bool dense_i8_tc_mmvq_multi_r97(const DenseI8SegR97* segs, int n_segs, const void* x_q8_1,
                                int n_in, int T, void* stream) {
#if defined(__HIPCC__) && !defined(STRATA_HIP_GFX906)
    if (!strata::core::r9700_q4_dense_wmma()) return false;
    static const bool on = strata::core::r9700_q4_env_sub("STRATA_R9700_Q4_DENSE_HFUSE", true);
    if (!on) return false;
    if (segs == nullptr || n_segs < 2 || n_segs > 3 || x_q8_1 == nullptr || stream == nullptr) return false;
    if (T < strata::core::r9700_q4_dense_wmma_min_t() || T > 64) return false;
    if (n_in < 256 || (n_in & 255) != 0) return false;
    static const bool use_t64 = strata::core::r9700_q4_env_sub("STRATA_R9700_Q4_DENSE_T64", true);
    if (T > 32 && !use_t64) {
        const auto* xq_all = reinterpret_cast<const Q81Block*>(x_q8_1);
        const size_t x_col_blk = (size_t) (n_in >> 5);
        for (int t0 = 0; t0 < T; t0 += 32) {
            const int nt = (T - t0 > 32) ? 32 : (T - t0);
            DenseI8SegR97 sub[3];
            for (int i = 0; i < n_segs; ++i) {
                sub[i] = segs[i];
                sub[i].out = segs[i].out + (size_t) t0 * (size_t) segs[i].n_out;
            }
            if (!dense_i8_tc_mmvq_multi_r97(sub, n_segs, xq_all + (size_t) t0 * x_col_blk, n_in, nt, stream))
                return false;
        }
        return true;
    }
    r97_dense::MultiSegParamR97 p{};
    p.n_segs = n_segs;
    int total_blk = 0;
    for (int i = 0; i < n_segs; ++i) {
        if (!dense_i8_tc_type_ok(segs[i].ggml_type) || segs[i].weights == nullptr ||
            segs[i].out == nullptr || segs[i].n_out < 16) return false;
        p.type[i] = segs[i].ggml_type;
        p.w[i] = reinterpret_cast<const uint8_t*>(segs[i].weights);
        p.out[i] = segs[i].out;
        p.n_out[i] = segs[i].n_out;
        total_blk += (segs[i].n_out + 15) / 16;
        p.blk_end[i] = total_blk;
    }
    const auto* xq = reinterpret_cast<const Q81Block*>(x_q8_1);
    const cudaStream_t s = static_cast<cudaStream_t>(stream);
    bool all_same = true;
    for (int i = 1; i < n_segs; ++i) {
        if (p.type[i] != p.type[0]) { all_same = false; break; }
    }
    if (all_same) {
        if (T <= 16) {
            switch (p.type[0]) {
                case kTypeQ8_0:   r97_dense::dense_i8_wmma_multi_same_r97_kernel<kTypeQ8_0, 1>  <<<(unsigned) total_blk, 128u, 0, s>>>(p, xq, n_in, T); break;
                case kTypeQ4_K:   r97_dense::dense_i8_wmma_multi_same_r97_kernel<kTypeQ4_K, 1>  <<<(unsigned) total_blk, 128u, 0, s>>>(p, xq, n_in, T); break;
                case kTypeQ5_K:   r97_dense::dense_i8_wmma_multi_same_r97_kernel<kTypeQ5_K, 1>  <<<(unsigned) total_blk, 128u, 0, s>>>(p, xq, n_in, T); break;
                case kTypeQ6_K:   r97_dense::dense_i8_wmma_multi_same_r97_kernel<kTypeQ6_K, 1>  <<<(unsigned) total_blk, 128u, 0, s>>>(p, xq, n_in, T); break;
                case kTypeIQ4_XS: r97_dense::dense_i8_wmma_multi_same_r97_kernel<kTypeIQ4_XS, 1><<<(unsigned) total_blk, 128u, 0, s>>>(p, xq, n_in, T); break;
                default:                     r97_dense::dense_i8_wmma_multi_r97_kernel<1><<<(unsigned) total_blk, 128u, 0, s>>>(p, xq, n_in, T); break;
            }
        } else if (T <= 32) {
            switch (p.type[0]) {
                case kTypeQ8_0:   r97_dense::dense_i8_wmma_multi_same_r97_kernel<kTypeQ8_0, 2>  <<<(unsigned) total_blk, 128u, 0, s>>>(p, xq, n_in, T); break;
                case kTypeQ4_K:   r97_dense::dense_i8_wmma_multi_same_r97_kernel<kTypeQ4_K, 2>  <<<(unsigned) total_blk, 128u, 0, s>>>(p, xq, n_in, T); break;
                case kTypeQ5_K:   r97_dense::dense_i8_wmma_multi_same_r97_kernel<kTypeQ5_K, 2>  <<<(unsigned) total_blk, 128u, 0, s>>>(p, xq, n_in, T); break;
                case kTypeQ6_K:   r97_dense::dense_i8_wmma_multi_same_r97_kernel<kTypeQ6_K, 2>  <<<(unsigned) total_blk, 128u, 0, s>>>(p, xq, n_in, T); break;
                case kTypeIQ4_XS: r97_dense::dense_i8_wmma_multi_same_r97_kernel<kTypeIQ4_XS, 2><<<(unsigned) total_blk, 128u, 0, s>>>(p, xq, n_in, T); break;
                default:                     r97_dense::dense_i8_wmma_multi_r97_kernel<2><<<(unsigned) total_blk, 128u, 0, s>>>(p, xq, n_in, T); break;
            }
        } else {
            switch (p.type[0]) {
                case kTypeQ8_0:   r97_dense::dense_i8_wmma_multi_same_r97_kernel<kTypeQ8_0, 4>  <<<(unsigned) total_blk, 128u, 0, s>>>(p, xq, n_in, T); break;
                case kTypeQ4_K:   r97_dense::dense_i8_wmma_multi_same_r97_kernel<kTypeQ4_K, 4>  <<<(unsigned) total_blk, 128u, 0, s>>>(p, xq, n_in, T); break;
                case kTypeQ5_K:   r97_dense::dense_i8_wmma_multi_same_r97_kernel<kTypeQ5_K, 4>  <<<(unsigned) total_blk, 128u, 0, s>>>(p, xq, n_in, T); break;
                case kTypeQ6_K:   r97_dense::dense_i8_wmma_multi_same_r97_kernel<kTypeQ6_K, 4>  <<<(unsigned) total_blk, 128u, 0, s>>>(p, xq, n_in, T); break;
                case kTypeIQ4_XS: r97_dense::dense_i8_wmma_multi_same_r97_kernel<kTypeIQ4_XS, 4><<<(unsigned) total_blk, 128u, 0, s>>>(p, xq, n_in, T); break;
                default:                     r97_dense::dense_i8_wmma_multi_r97_kernel<4><<<(unsigned) total_blk, 128u, 0, s>>>(p, xq, n_in, T); break;
            }
        }
    } else if (T <= 16)
        r97_dense::dense_i8_wmma_multi_r97_kernel<1><<<(unsigned) total_blk, 128u, 0, s>>>(p, xq, n_in, T);
    else if (T <= 32)
        r97_dense::dense_i8_wmma_multi_r97_kernel<2><<<(unsigned) total_blk, 128u, 0, s>>>(p, xq, n_in, T);
    else
        r97_dense::dense_i8_wmma_multi_r97_kernel<4><<<(unsigned) total_blk, 128u, 0, s>>>(p, xq, n_in, T);
    return cudaGetLastError() == cudaSuccess;
#else
    (void) segs; (void) n_segs; (void) x_q8_1; (void) n_in; (void) T; (void) stream;
    return false;
#endif
}

bool dense_i8_tc_mmvq_pair_exact_r97(int ggml_type, const void* w1, const void* w2, const void* x_q8_1,
                                     float* y1, float* y2, int n_in, int n_out, int T, void* stream) {
#if defined(__HIPCC__) && !defined(STRATA_HIP_GFX906)
    if (strata::core::kqp_amd_wmma_dense()) {
        if (r97_dense::launch_kqp_pair_exact_hip(ggml_type, w1, w2, x_q8_1, y1, y2, n_in, n_out, T, static_cast<cudaStream_t>(stream)))
            return true;
    }
    if (!strata::core::r9700_q4_dense_exact_wmma()) return false;
    return r97_dense::launch_pair_exact_r97(ggml_type, w1, w2, x_q8_1, y1, y2, n_in, n_out, T, static_cast<cudaStream_t>(stream));
#else
    (void) ggml_type; (void) w1; (void) w2; (void) x_q8_1; (void) y1; (void) y2; (void) n_in; (void) n_out; (void) T; (void) stream;
    return false;
#endif
}

bool dense_i8_tc_q8_multi_mmvq(
    int ggml_type, const void* x_q8_1, int n_in, int T,
    const void* w0, float* y0, int n_out0,
    const void* w1, float* y1, int n_out1,
    const void* w2, float* y2, int n_out2,
    void* stream) {
#if !defined(__HIPCC__) && (STRATA_VERIFY_MAX_T > 8)
    if (!dense_i8_tc_supported() || !dense_i8_tc_decode_enabled() || ggml_type != kTypeQ8_0) return false;
    // In 0-ULP exact mode, route Q8_0 through dense_i8_tc_mmvq_exact_cuda for bit-exact T=1 parity.
    if (strata::core::kqp_cuda_exact() || strata::core::kqp_parallel_exact()) return false;
    static const int min_t = [] {
        const char* e = std::getenv("STRATA_DENSE_I8_TC_MIN_T");
        return (e != nullptr && e[0] != '\0') ? std::max(1, std::atoi(e)) : 9;
    }();
    const int lo_t = strata::core::kqp_cuda_active() ? 9 : 17;
    if (T < lo_t || T > 64 || T < min_t || n_in <= 0 || (n_in % 256) != 0 || x_q8_1 == nullptr) return false;
    if (w0 == nullptr || y0 == nullptr || n_out0 <= 0 || w1 == nullptr || y1 == nullptr || n_out1 <= 0) return false;
    const bool has2 = (w2 != nullptr);
    if (has2 && (y2 == nullptr || n_out2 <= 0)) return false;
    if (!has2 && (y2 != nullptr || n_out2 != 0)) return false;
    if (dense_i8_tc_fuse_mode() == 0 || q8_inplace_weights(w0) || q8_inplace_weights(w1) ||
        (has2 && q8_inplace_weights(w2))) return false;

#if STRATA_VERIFY_MAX_T > 32
    if (T > 32 && dense_i8_tc_l2act_ok(ggml_type, w0, x_q8_1, n_in, T)) return false;
#endif

    static const bool q8_smem = [] {
        const char* e = std::getenv("STRATA_Q8_SMEM");
        return !(e != nullptr && e[0] == '0');
    }();
    if (!q8_smem) return false;
    if ((((uintptr_t) w0 & 15u) != 0) || (((uintptr_t) w1 & 15u) != 0) ||
        (has2 && (((uintptr_t) w2 & 15u) != 0)) || (((uintptr_t) x_q8_1 & 15u) != 0)) {
        return false;
    }

    // 0-ULP / #8211 invariant:
    //   - T=17..32 (KW=8) and T=33..64 with all n_out>=4096 (KW=2) are 0-ULP bitwise identical to dense_i8_tc_mmvq.
    //   - T=33..64 with any n_out<4096 (e.g. QSA wq+wk+wv) uses KW=2 vs KW=4 (~1 ULP FP32 sum order) -> #8211 opt-in only.
    const bool exact_0ulp = (T <= 32) || (n_out0 >= 4096 && n_out1 >= 4096 && (!has2 || n_out2 >= 4096));
    if (!exact_0ulp && !strata::nv8211_current()) return false;

    const int cpmode = dense_i8_tc_cpasync_mode(w0, x_q8_1, n_in);
    if (cpmode <= 0) return false;

    const cudaStream_t s = static_cast<cudaStream_t>(stream);
    const auto* p0 = reinterpret_cast<const uint8_t*>(w0);
    const auto* p1 = reinterpret_cast<const uint8_t*>(w1);
    const auto* p2 = reinterpret_cast<const uint8_t*>(w2);
    const auto* xq = reinterpret_cast<const Q81Block*>(x_q8_1);

    auto launch_multi = [&](auto bm_tag) {
        constexpr int BM = decltype(bm_tag)::value;
        const int b0 = (n_out0 + BM - 1) / BM;
        const int b1 = b0 + (n_out1 + BM - 1) / BM;
        const int tot = b1 + (has2 ? ((n_out2 + BM - 1) / BM) : 0);
        if constexpr (BM == 64) {
            if (cpmode == 2) {
                launch_pdl(dense_i8_tc_q8_swiz_cpasync_kernel<4, 2, 1, 8, 1, 2, true, true>,
                           dim3((unsigned) tot), dim3(256), 0, s,
                           p0, y0, n_out0, b0, p1, y1, n_out1, b1, p2, y2, n_out2, xq, n_in, T);
            } else {
                dense_i8_tc_q8_swiz_cpasync_kernel<4, 2, 1, 8, 1, 2, false, true><<<(unsigned) tot, 256, 0, s>>>(
                    p0, y0, n_out0, b0, p1, y1, n_out1, b1, p2, y2, n_out2, xq, n_in, T);
            }
        } else if constexpr (BM == 32) {
            if (cpmode == 2) {
                launch_pdl(dense_i8_tc_q8_swiz_cpasync_kernel<2, 2, 2, 4, 1, 3, true, true>,
                           dim3((unsigned) tot), dim3(256), 0, s,
                           p0, y0, n_out0, b0, p1, y1, n_out1, b1, p2, y2, n_out2, xq, n_in, T);
            } else {
                dense_i8_tc_q8_swiz_cpasync_kernel<2, 2, 2, 4, 1, 3, false, true><<<(unsigned) tot, 256, 0, s>>>(
                    p0, y0, n_out0, b0, p1, y1, n_out1, b1, p2, y2, n_out2, xq, n_in, T);
            }
        } else {
            if (T <= 16) {
                if (cpmode == 2) {
                    launch_pdl(dense_i8_tc_q8_swiz_cpasync_kernel<1, 8, 1, 2, 2, 4, true, true>,
                               dim3((unsigned) tot), dim3(256), 0, s,
                               p0, y0, n_out0, b0, p1, y1, n_out1, b1, p2, y2, n_out2, xq, n_in, T);
                } else {
                    dense_i8_tc_q8_swiz_cpasync_kernel<1, 8, 1, 2, 2, 4, false, true><<<(unsigned) tot, 256, 0, s>>>(
                        p0, y0, n_out0, b0, p1, y1, n_out1, b1, p2, y2, n_out2, xq, n_in, T);
                }
            } else if (T <= 24) {
                if (cpmode == 2) {
                    launch_pdl(dense_i8_tc_q8_swiz_cpasync_kernel<1, 8, 1, 3, 2, 4, true, true>,
                               dim3((unsigned) tot), dim3(256), 0, s,
                               p0, y0, n_out0, b0, p1, y1, n_out1, b1, p2, y2, n_out2, xq, n_in, T);
                } else {
                    dense_i8_tc_q8_swiz_cpasync_kernel<1, 8, 1, 3, 2, 4, false, true><<<(unsigned) tot, 256, 0, s>>>(
                        p0, y0, n_out0, b0, p1, y1, n_out1, b1, p2, y2, n_out2, xq, n_in, T);
                }
            } else {
                if (cpmode == 2) {
                    launch_pdl(dense_i8_tc_q8_swiz_cpasync_kernel<1, 8, 1, 4, 2, 4, true, true>,
                               dim3((unsigned) tot), dim3(256), 0, s,
                               p0, y0, n_out0, b0, p1, y1, n_out1, b1, p2, y2, n_out2, xq, n_in, T);
                } else {
                    dense_i8_tc_q8_swiz_cpasync_kernel<1, 8, 1, 4, 2, 4, false, true><<<(unsigned) tot, 256, 0, s>>>(
                        p0, y0, n_out0, b0, p1, y1, n_out1, b1, p2, y2, n_out2, xq, n_in, T);
                }
            }
        }
    };

    if (T <= 32) {
        launch_multi(std::integral_constant<int, 16>{});
    } else if (!has2 && n_out0 >= 4096 && n_out1 >= 4096) {
        // Large 2-output pair (e.g. GDN wqkv 8192 + wg 4096 = 12288 rows -> 192 CTAs at BM=64, 911 GB/s, 0-ULP!)
        launch_multi(std::integral_constant<int, 64>{});
    } else {
        // General 2/3-output (e.g. QSA wq 8192 + wk 512 + wv 512 = 9216 rows -> 288 CTAs at BM=32, 890 GB/s!)
        launch_multi(std::integral_constant<int, 32>{});
    }
    return cudaGetLastError() == cudaSuccess;
#else
    (void) ggml_type; (void) x_q8_1; (void) n_in; (void) T;
    (void) w0; (void) y0; (void) n_out0; (void) w1; (void) y1; (void) n_out1;
    (void) w2; (void) y2; (void) n_out2; (void) stream;
    return false;
#endif
}

size_t dense_i8_tc_prefill_scratch_bytes(int64_t T, int64_t K) {
#ifdef STRATA_RTX30_CUDA
    if (T <= 0 || K <= 0 || (K & 31) != 0) return 0;
    return (size_t) T * (size_t) (K / 32) * sizeof(Q81Block);
}

DenseI8PrefillStatus dense_i8_tc_prefill_quantize_x(const uint16_t* X_f16, int64_t T, int64_t K,
                                                    void* xq_out, size_t xq_bytes, void* stream) {
#if defined(__HIPCC__)
    (void) X_f16; (void) T; (void) K; (void) xq_out; (void) xq_bytes; (void) stream;
    return DenseI8PrefillStatus::Unsupported;
#else
    if (!dense_i8_tc_supported()) return DenseI8PrefillStatus::Unsupported;
    if (X_f16 == nullptr || xq_out == nullptr) return DenseI8PrefillStatus::Unsupported;
    if (T <= 0 || K <= 0 || (K & 31) != 0) return DenseI8PrefillStatus::Unsupported;
    if (((uintptr_t) xq_out & 3u) != 0) return DenseI8PrefillStatus::Unsupported;
    const size_t need = dense_i8_tc_prefill_scratch_bytes(T, K);
    if (need == 0 || xq_bytes < need) return DenseI8PrefillStatus::Unsupported;

    const cudaStream_t s = static_cast<cudaStream_t>(stream);
    auto* xq = reinterpret_cast<Q81Block*>(xq_out);
    const int64_t total_blocks = T * (K / 32);
    const unsigned q_grid = (unsigned) std::min<int64_t>((total_blocks + 7) / 8, 0x7fffffffLL);
    quantize_f16_to_q8_1_kernel<<<q_grid, 256, 0, s>>>(X_f16, xq, total_blocks);
    return (cudaGetLastError() == cudaSuccess) ? DenseI8PrefillStatus::Submitted : DenseI8PrefillStatus::CudaError;
#endif
}

DenseI8PrefillStatus dense_i8_tc_prefill_from_q8(const void* xq_in, int ggml_type, const void* W_blocks, float* Y,
                                                 int64_t T, int64_t N, int64_t K, int64_t ldy, float beta,
                                                 void* stream) {
#if defined(__HIPCC__)
    (void) xq_in; (void) ggml_type; (void) W_blocks; (void) Y; (void) T; (void) N; (void) K; (void) ldy; (void) beta; (void) stream;
    return DenseI8PrefillStatus::Unsupported;
#else
    if (!dense_i8_tc_supported() || !dense_i8_tc_type_ok(ggml_type)) return DenseI8PrefillStatus::Unsupported;
    if (xq_in == nullptr || W_blocks == nullptr || Y == nullptr) return DenseI8PrefillStatus::Unsupported;
    if (T <= 0 || N <= 0 || K <= 0) return DenseI8PrefillStatus::Unsupported;
    const int align_k = (ggml_type == kTypeQ8_0 || ggml_type == kTypeIQ4_NL) ? 32 : 256;
    if ((K % align_k) != 0) return DenseI8PrefillStatus::Unsupported;
    if (ldy <= 0) ldy = N;
    if (ldy < N) return DenseI8PrefillStatus::Unsupported;
    if (((uintptr_t) xq_in & 3u) != 0) return DenseI8PrefillStatus::Unsupported;
    const int64_t gx64 = (T + 63) / 64;
    if (gx64 <= 0 || gx64 > 0x7fffffffLL) return DenseI8PrefillStatus::Unsupported;

    const cudaStream_t s = static_cast<cudaStream_t>(stream);
    const auto* xq = reinterpret_cast<const Q81Block*>(xq_in);
    const unsigned gx = (unsigned) gx64;
    const unsigned gy = (unsigned) std::min<int64_t>((N + 63) / 64, 65535LL);
    const dim3 grid(gx, gy);
    const auto* w = reinterpret_cast<const uint8_t*>(W_blocks);

    switch (ggml_type) {
        case kTypeQ8_0: {
            if ((K & 63) == 0 && ((uintptr_t) w & 1u) == 0 && current_cc() >= 80) {
                const unsigned gy128 = (unsigned) std::min<int64_t>((N + 127) / 128, 65535LL);
                dense_q8_0_tc_prefill_sm80_kernel<<<dim3(gx, gy128), 256, 0, s>>>(w, xq, Y, T, N, K, ldy, beta);
            } else {
                dense_i8_tc_prefill_kernel<kTypeQ8_0><<<grid, 256, 0, s>>>(w, xq, Y, T, N, K, ldy, beta);
            }
            break;
        }
        case kTypeQ2_K: dense_i8_tc_prefill_kernel<kTypeQ2_K><<<grid, 256, 0, s>>>(w, xq, Y, T, N, K, ldy, beta); break;
        case kTypeQ3_K: dense_i8_tc_prefill_kernel<kTypeQ3_K><<<grid, 256, 0, s>>>(w, xq, Y, T, N, K, ldy, beta); break;
        case kTypeQ4_K: dense_i8_tc_prefill_kernel<kTypeQ4_K><<<grid, 256, 0, s>>>(w, xq, Y, T, N, K, ldy, beta); break;
        case kTypeQ5_K: dense_i8_tc_prefill_kernel<kTypeQ5_K><<<grid, 256, 0, s>>>(w, xq, Y, T, N, K, ldy, beta); break;
        case kTypeQ6_K: {
            const int q6mode = dense_i8_tc_q6k_cpasync_mode(w, xq, K);
            if (q6mode == 1 || q6mode == 3) {
                dense_i8_tc_q6k_bm64_cpasync_kernel<<<grid, 256, 0, s>>>(w, xq, Y, T, N, K, ldy, beta);
            } else {
                dense_i8_tc_prefill_kernel<kTypeQ6_K><<<grid, 256, 0, s>>>(w, xq, Y, T, N, K, ldy, beta);
            }
            break;
        }
        case kTypeIQ3_XXS: dense_i8_tc_prefill_kernel<kTypeIQ3_XXS><<<grid, 256, 0, s>>>(w, xq, Y, T, N, K, ldy, beta); break;
        case kTypeIQ4_NL: dense_i8_tc_prefill_kernel<kTypeIQ4_NL><<<grid, 256, 0, s>>>(w, xq, Y, T, N, K, ldy, beta); break;
        case kTypeIQ3_S: dense_i8_tc_prefill_kernel<kTypeIQ3_S><<<grid, 256, 0, s>>>(w, xq, Y, T, N, K, ldy, beta); break;
        case kTypeIQ4_XS: dense_i8_tc_prefill_kernel<kTypeIQ4_XS><<<grid, 256, 0, s>>>(w, xq, Y, T, N, K, ldy, beta); break;
        default: return DenseI8PrefillStatus::Unsupported;
    }
    return (cudaGetLastError() == cudaSuccess) ? DenseI8PrefillStatus::Submitted : DenseI8PrefillStatus::CudaError;
#endif
}

DenseI8PrefillStatus dense_i8_tc_prefill_ex(const uint16_t* X_f16, int ggml_type, const void* W_blocks, float* Y,
                                            int64_t T, int64_t N, int64_t K, int64_t ldy, float beta,
                                            void* scratch, size_t scratch_bytes, void* stream) {
#if defined(__HIPCC__)
    (void) X_f16; (void) ggml_type; (void) W_blocks; (void) Y; (void) T; (void) N; (void) K; (void) ldy; (void) beta; (void) scratch; (void) scratch_bytes; (void) stream;
    return DenseI8PrefillStatus::Unsupported;
#else
    if (!dense_i8_tc_supported() || !dense_i8_tc_type_ok(ggml_type)) return DenseI8PrefillStatus::Unsupported;
    if (X_f16 == nullptr || W_blocks == nullptr || Y == nullptr || scratch == nullptr) return DenseI8PrefillStatus::Unsupported;
    if (T <= 0 || N <= 0 || K <= 0) return DenseI8PrefillStatus::Unsupported;
    const int align_k = (ggml_type == kTypeQ8_0 || ggml_type == kTypeIQ4_NL) ? 32 : 256;
    if ((K % align_k) != 0) return DenseI8PrefillStatus::Unsupported;
    if (ldy <= 0) ldy = N;
    if (ldy < N) return DenseI8PrefillStatus::Unsupported;
    const size_t need = dense_i8_tc_prefill_scratch_bytes(T, K);
    if (need == 0 || scratch_bytes < need) return DenseI8PrefillStatus::Unsupported;
    const int64_t gx64 = (T + 63) / 64;
    if (gx64 <= 0 || gx64 > 0x7fffffffLL) return DenseI8PrefillStatus::Unsupported;

    const DenseI8PrefillStatus qst = dense_i8_tc_prefill_quantize_x(X_f16, T, K, scratch, scratch_bytes, stream);
    if (qst != DenseI8PrefillStatus::Submitted) return qst;
    return dense_i8_tc_prefill_from_q8(scratch, ggml_type, W_blocks, Y, T, N, K, ldy, beta, stream);
#endif
}

bool dense_i8_tc_prefill(const uint16_t* X_f16, int ggml_type, const void* W_blocks, float* Y,
                         int64_t T, int64_t N, int64_t K, int64_t ldy, float beta,
                         void* scratch, size_t scratch_bytes, void* stream) {
    return dense_i8_tc_prefill_ex(X_f16, ggml_type, W_blocks, Y, T, N, K, ldy, beta, scratch, scratch_bytes, stream)
           == DenseI8PrefillStatus::Submitted;
}

#else  // not STRATA_RTX30_CUDA: the base text
    return (size_t) T * (size_t) (K / 32) * sizeof(Q81Block);
}

bool dense_i8_tc_prefill(const uint16_t* X_f16, int ggml_type, const void* W_blocks, float* Y,
                         int64_t T, int64_t N, int64_t K, int64_t ldy, float beta,
                         void* scratch, size_t scratch_bytes, void* stream) {
#if defined(__HIPCC__)
    (void) X_f16; (void) ggml_type; (void) W_blocks; (void) Y; (void) T; (void) N; (void) K; (void) ldy; (void) beta; (void) scratch; (void) scratch_bytes; (void) stream;
    return false;
#else
    if (!dense_i8_tc_supported() || !dense_i8_tc_type_ok(ggml_type)) return false;
    if (X_f16 == nullptr || W_blocks == nullptr || Y == nullptr || scratch == nullptr) return false;
    if (T <= 0 || N <= 0 || K <= 0) return false;
    const int align_k = (ggml_type == kTypeQ8_0 || ggml_type == kTypeIQ4_NL) ? 32 : 256;
    if ((K % align_k) != 0) return false;
    if (ldy <= 0) ldy = N;

    const size_t need = dense_i8_tc_prefill_scratch_bytes(T, K);
    if (scratch_bytes < need) return false;

    const cudaStream_t s = static_cast<cudaStream_t>(stream);
    auto* xq = reinterpret_cast<Q81Block*>(scratch);
    const int64_t total_blocks = T * (K / 32);
    const unsigned q_grid = (unsigned) std::min<int64_t>((total_blocks + 7) / 8, 0x7fffffffLL);
    quantize_f16_to_q8_1_kernel<<<q_grid, 256, 0, s>>>(X_f16, xq, total_blocks);

    const unsigned gx = (unsigned) ((T + 63) / 64);
    const unsigned gy = (unsigned) std::min<int64_t>((N + 63) / 64, 65535LL);
    const dim3 grid(gx, gy);
    const auto* w = reinterpret_cast<const uint8_t*>(W_blocks);

    switch (ggml_type) {
        case kTypeQ8_0: dense_i8_tc_prefill_kernel<kTypeQ8_0><<<grid, 256, 0, s>>>(w, xq, Y, T, N, K, ldy, beta); break;
        case kTypeQ2_K: dense_i8_tc_prefill_kernel<kTypeQ2_K><<<grid, 256, 0, s>>>(w, xq, Y, T, N, K, ldy, beta); break;
        case kTypeQ3_K: dense_i8_tc_prefill_kernel<kTypeQ3_K><<<grid, 256, 0, s>>>(w, xq, Y, T, N, K, ldy, beta); break;
        case kTypeQ4_K: dense_i8_tc_prefill_kernel<kTypeQ4_K><<<grid, 256, 0, s>>>(w, xq, Y, T, N, K, ldy, beta); break;
        case kTypeQ5_K: dense_i8_tc_prefill_kernel<kTypeQ5_K><<<grid, 256, 0, s>>>(w, xq, Y, T, N, K, ldy, beta); break;
        case kTypeQ6_K: {
            const int q6mode = dense_i8_tc_q6k_cpasync_mode(w, xq, K);
            if (q6mode == 1 || q6mode == 3) {
                dense_i8_tc_q6k_bm64_cpasync_kernel<<<grid, 256, 0, s>>>(w, xq, Y, T, N, K, ldy, beta);
            } else {
                dense_i8_tc_prefill_kernel<kTypeQ6_K><<<grid, 256, 0, s>>>(w, xq, Y, T, N, K, ldy, beta);
            }
            break;
        }
        case kTypeIQ3_XXS: dense_i8_tc_prefill_kernel<kTypeIQ3_XXS><<<grid, 256, 0, s>>>(w, xq, Y, T, N, K, ldy, beta); break;
        case kTypeIQ4_NL: dense_i8_tc_prefill_kernel<kTypeIQ4_NL><<<grid, 256, 0, s>>>(w, xq, Y, T, N, K, ldy, beta); break;
        case kTypeIQ3_S: dense_i8_tc_prefill_kernel<kTypeIQ3_S><<<grid, 256, 0, s>>>(w, xq, Y, T, N, K, ldy, beta); break;
        case kTypeIQ4_XS: dense_i8_tc_prefill_kernel<kTypeIQ4_XS><<<grid, 256, 0, s>>>(w, xq, Y, T, N, K, ldy, beta); break;
        default: return false;
    }
    return cudaGetLastError() == cudaSuccess;
#endif
}

#endif  // STRATA_RTX30_CUDA
bool dense_i8_tc_q8_multi_mmvq(const void* x_q8_1, int n_in, int T, const DenseI8TcQ8Out* outs, int n_outs,
                               void* stream) {
#if !defined(__HIPCC__)
    if (dense_i8_tc_fuse_mode() == 0 || dense_i8_tc_k512_mode() == 0) return false;
    int dev_unused = 0;
    if (!dense_i8_tc_supported() || !dense_i8_tc_k512_hw_ok(dev_unused)) return false;
    if (x_q8_1 == nullptr || outs == nullptr || n_outs < 2 || n_outs > 3 || T < 1 || T > 8 || n_in <= 0 ||
        (n_in % 512) != 0 || (((uintptr_t) x_q8_1 & 15u) != 0))
        return false;
    DenseI8TcQ8MultiArgs args{};
    args.n_outs = n_outs;
    for (int i = 0; i < n_outs; ++i) {
        if (outs[i].weights == nullptr || outs[i].y == nullptr || outs[i].n_out <= 0 || (outs[i].n_out % 16) != 0 ||
            (((uintptr_t) outs[i].weights & 15u) != 0) || q8_inplace_weights(outs[i].weights))
            return false;
    }
    args.w0 = reinterpret_cast<const uint8_t*>(outs[0].weights);
    args.y0 = outs[0].y;
    args.n_out0 = outs[0].n_out;
    args.g_end0 = outs[0].n_out / 16;
    args.w1 = reinterpret_cast<const uint8_t*>(outs[1].weights);
    args.y1 = outs[1].y;
    args.n_out1 = outs[1].n_out;
    args.g_end1 = args.g_end0 + outs[1].n_out / 16;
    int total_g = args.g_end1;
    if (n_outs == 3) {
        args.w2 = reinterpret_cast<const uint8_t*>(outs[2].weights);
        args.y2 = outs[2].y;
        args.n_out2 = outs[2].n_out;
        total_g += outs[2].n_out / 16;
    }
    const cudaStream_t s = static_cast<cudaStream_t>(stream);
    dense_i8_tc_q8_multi_k512_kernel<<<(unsigned) total_g, 256, 0, s>>>(
        args, reinterpret_cast<const uint8_t*>(x_q8_1), n_in, T);
    return cudaGetLastError() == cudaSuccess;
#else
    (void) x_q8_1; (void) n_in; (void) T; (void) outs; (void) n_outs; (void) stream;
    return false;
#endif
}

}  // namespace strata::kernels
