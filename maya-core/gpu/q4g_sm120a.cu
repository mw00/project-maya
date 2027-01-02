// SPDX-License-Identifier: Apache-2.0
// Project Maya - Maya-Core
// Spec: docs/maya-core/spec/gguf-quant-blocks.md
//
// Blackwell (sm_120a / sm_121a) native block-scaled kernels:
//   1. W4A8 MXFP4 (E2M1 x E4M3 with UE8M0 scales): dense, grouped MoE, 64x16 small-M (0% warp waste),
//      and single-pass fused Gate+Up+SwiGLU(+clamp) grouped MoE.
//   2. Native mxf4nvf4 NVFP4 (E2M1 x E2M1 with UE4M3 per-16 scales): dense, grouped MoE (ik2 Mini-NVFP4),
//      64x16 small-M (0% warp waste), and hy4 dense_nvfp4 (q4_hy4_nvfp4_mm).
//
// All sm_120a/sm_121a PTX instructions are guarded by Q4G_SM120A_DEV so this translation unit also
// compiles cleanly with 0B stack/spill under sm_75, sm_86, and non-a sm_120 (safe runtime fallback).

#include "q4g_sm120a.cuh"
#include "q4_gguf.h"

#include <cuda_fp16.h>
#include <atomic>
#include <cmath>
#include <cstdint>

#if !defined(__HIP_PLATFORM_AMD__) && \
    (defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL))
#    define Q4G_SM120A_DEV 1
#else
#    define Q4G_SM120A_DEV 0
#endif

namespace q4g_sm120a {
namespace {

#if Q4G_SM120A_DEV

__device__ __forceinline__ void ld256_f32(const float * p, float4 & lo, float4 & hi) {
    asm volatile("ld.global.v8.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];\n"
                 : "=f"(lo.x), "=f"(lo.y), "=f"(lo.z), "=f"(lo.w),
                   "=f"(hi.x), "=f"(hi.y), "=f"(hi.z), "=f"(hi.w)
                 : "l"(p));
}

// Convert two FP32 values (lo -> low byte [7:0], hi -> high byte [15:8]) into packed E4M3x2.
__device__ __forceinline__ uint16_t cvt_f32x2_to_e4m3x2(float lo, float hi) {
    uint16_t out;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;\n" : "=h"(out) : "f"(hi), "f"(lo));
    return out;
}

// Convert a single non-negative FP32 value to a positive finite UE4M3 byte [0x00..0x7e].
__device__ __forceinline__ uint8_t cvt_f32_to_ue4m3(float v) {
    if (!(v > 0.0f)) { return 0u; }
    const uint16_t h = cvt_f32x2_to_e4m3x2(v, 0.0f);
    return static_cast<uint8_t>(h & 0x7fu);
}

// Exact decode of positive finite UE4M3 byte [0x00..0x7e] to FP32.
__device__ __forceinline__ float ue4m3_to_f32(uint32_t s) {
    const uint32_t e = (s >> 3) & 0xfu;
    const uint32_t m = s & 0x7u;
    if (e == 0u) {
        return static_cast<float>(m) * (1.0f / 512.0f);
    }
    return __uint_as_float(((e + 120u) << 23) | (m << 20));
}

// Convert two FP32 values (lo -> low nibble [3:0], hi -> high nibble [7:4]) into packed E2M1x2 in low byte.
__device__ __forceinline__ uint16_t cvt_f32x2_to_e2m1x2(float lo, float hi) {
    uint16_t out;
    asm("{\n"
        "  .reg .b8 tmp;\n"
        "  cvt.rn.satfinite.e2m1x2.f32 tmp, %1, %2;\n"
        "  cvt.u16.u8 %0, tmp;\n"
        "}\n"
        : "=h"(out) : "f"(hi), "f"(lo));
    return out;
}

// Convert packed E2M1x2 (in low byte of b8) back to two FP32 values (lo, hi).
__device__ __forceinline__ void cvt_e2m1x2_to_f32x2(uint16_t b8, float & lo, float & hi) {
    uint32_t h2;
    asm("{\n"
        "  .reg .b8 tmp;\n"
        "  cvt.u8.u16 tmp, %1;\n"
        "  cvt.rn.f16x2.e2m1x2 %0, tmp;\n"
        "}\n"
        : "=r"(h2) : "h"(b8));
    const __half2 hh = *reinterpret_cast<const __half2 *>(&h2);
    const float2  ff = __half22float2(hh);
    lo = ff.x;
    hi = ff.y;
}

// Pack 8 FP32 values into 8 sequential E2M1 nibbles (uint32_t).
__device__ __forceinline__ uint32_t cvt_f32x8_to_e2m1x8(const float4 & f0, const float4 & f1, float inv) {
    const uint32_t b0 = static_cast<uint32_t>(cvt_f32x2_to_e2m1x2(f0.x * inv, f0.y * inv));
    const uint32_t b1 = static_cast<uint32_t>(cvt_f32x2_to_e2m1x2(f0.z * inv, f0.w * inv));
    const uint32_t b2 = static_cast<uint32_t>(cvt_f32x2_to_e2m1x2(f1.x * inv, f1.y * inv));
    const uint32_t b3 = static_cast<uint32_t>(cvt_f32x2_to_e2m1x2(f1.z * inv, f1.w * inv));
    return b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
}

// Subtract dequantized E2M1x8 * scale from f0, f1 in place to form residual.
__device__ __forceinline__ void sub_e2m1x8_f32x8(float4 & f0, float4 & f1, uint32_t pk, float sc) {
    float q0, q1;
    cvt_e2m1x2_to_f32x2(static_cast<uint16_t>(pk & 0xffu), q0, q1);
    f0.x -= q0 * sc;
    f0.y -= q1 * sc;
    cvt_e2m1x2_to_f32x2(static_cast<uint16_t>((pk >> 8) & 0xffu), q0, q1);
    f0.z -= q0 * sc;
    f0.w -= q1 * sc;
    cvt_e2m1x2_to_f32x2(static_cast<uint16_t>((pk >> 16) & 0xffu), q0, q1);
    f1.x -= q0 * sc;
    f1.y -= q1 * sc;
    cvt_e2m1x2_to_f32x2(static_cast<uint16_t>((pk >> 24) & 0xffu), q0, q1);
    f1.z -= q0 * sc;
    f1.w -= q1 * sc;
}

// Strict in-bounds unaligned 16-byte load of blk[1..16] (never reads before blk[0] or past blk[16]).
__device__ __forceinline__ uint4 ldg_u128_mxfp4(const uint8_t * blk) {
    const uint8_t *  p    = blk + 1;
    const uintptr_t  addr = reinterpret_cast<uintptr_t>(p);
    const uint32_t   mis  = static_cast<uint32_t>(addr & 3u);
    if (mis == 0u) {
        const uint32_t * a = reinterpret_cast<const uint32_t *>(p);
        return make_uint4(__ldg(a + 0), __ldg(a + 1), __ldg(a + 2), __ldg(a + 3));
    }
    if (mis == 1u) {
        const uint32_t * a  = reinterpret_cast<const uint32_t *>(blk);
        const uint32_t   w0 = __ldg(a + 0);
        const uint32_t   w1 = __ldg(a + 1);
        const uint32_t   w2 = __ldg(a + 2);
        const uint32_t   w3 = __ldg(a + 3);
        const uint32_t   b4 = static_cast<uint32_t>(__ldg(p + 15));
        return make_uint4(__funnelshift_r(w0, w1, 8u),
                          __funnelshift_r(w1, w2, 8u),
                          __funnelshift_r(w2, w3, 8u),
                          __funnelshift_r(w3, b4, 8u));
    }
    if (mis == 2u) {
        const uint32_t   lo = static_cast<uint32_t>(__ldg(reinterpret_cast<const uint16_t *>(p)));
        const uint32_t * a  = reinterpret_cast<const uint32_t *>(p + 2);
        const uint32_t   w0 = __ldg(a + 0);
        const uint32_t   w1 = __ldg(a + 1);
        const uint32_t   w2 = __ldg(a + 2);
        const uint32_t   hi = static_cast<uint32_t>(__ldg(reinterpret_cast<const uint16_t *>(p + 14)));
        return make_uint4(lo | (w0 << 16),
                          __funnelshift_r(w0, w1, 16u),
                          __funnelshift_r(w1, w2, 16u),
                          (w2 >> 16) | (hi << 16));
    }
    const uint32_t   b0  = static_cast<uint32_t>(__ldg(p));
    const uint32_t * a   = reinterpret_cast<const uint32_t *>(p + 1);
    const uint32_t   w0  = __ldg(a + 0);
    const uint32_t   w1  = __ldg(a + 1);
    const uint32_t   w2  = __ldg(a + 2);
    const uint32_t   b13 = static_cast<uint32_t>(__ldg(p + 13));
    const uint32_t   b14 = static_cast<uint32_t>(__ldg(p + 14));
    const uint32_t   b15 = static_cast<uint32_t>(__ldg(p + 15));
    const uint32_t   hi  = b13 | (b14 << 8) | (b15 << 16);
    return make_uint4(b0 | (w0 << 8),
                      __funnelshift_r(w0, w1, 24u),
                      __funnelshift_r(w1, w2, 24u),
                      (w2 >> 24) | (hi << 8));
}

// Strict in-bounds 32-bit load (fast path when 4B-aligned).
__device__ __forceinline__ uint32_t ldg_u32_safe(const uint8_t * p) {
    if ((reinterpret_cast<uintptr_t>(p) & 3u) == 0u) {
        return __ldg(reinterpret_cast<const uint32_t *>(p));
    }
    return static_cast<uint32_t>(__ldg(p + 0)) |
           (static_cast<uint32_t>(__ldg(p + 1)) << 8) |
           (static_cast<uint32_t>(__ldg(p + 2)) << 16) |
           (static_cast<uint32_t>(__ldg(p + 3)) << 24);
}

// Pack the 4 low nibbles of a uint32_t (bytes 0..3) into the low 16 bits sequentially.
__device__ __forceinline__ uint32_t pack_lo4_nibbles(uint32_t w) {
    uint32_t t = w & 0x0f0f0f0fu;
    t          = (t | (t >> 4)) & 0x00ff00ffu;
    return (t | (t >> 8)) & 0x0000ffffu;
}

// De-interleave 8 bytes (w0, w1) of a T_NVFP4 16-element sub-block (low nibbles = 0..7, high = 8..15)
// into two sequential uint32_t words: lo8 = k[0..7], hi8 = k[8..15].
__device__ __forceinline__ void deinterleave_nvfp4_sb(uint32_t w0, uint32_t w1, uint32_t & lo8, uint32_t & hi8) {
    lo8 = pack_lo4_nibbles(w0) | (pack_lo4_nibbles(w1) << 16);
    hi8 = pack_lo4_nibbles(w0 >> 4) | (pack_lo4_nibbles(w1 >> 4) << 16);
}

// Split 4 packed GGUF NVFP4 UE4M3 scale bytes into hardware-valid UE4M3 (main_s, extra_s) BEFORE masking:
//   - 0x7f (GGUF E4M3 NaN)   -> (0x00, 0x00)  (exact 0.0)
//   - 0xff (GGUF finite 480) -> (0x77, 0x77)  (exact 240.0 + 240.0 = 480.0 in hardware UE4M3)
//   - other b                -> (b & 0x7f, 0x00)  (top bit ignored, finite UE4M3 [0x00..0x7e])
__device__ __forceinline__ void split_nvfp4_ue4m3x4(uint32_t raw_s, uint32_t & main_s, uint32_t & extra_s) {
    uint32_t m = 0u;
    uint32_t x = 0u;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint32_t b  = (raw_s >> (i * 8)) & 0xffu;
        uint32_t       mb = b & 0x7fu;
        uint32_t       xb = 0u;
        if (b == 0x7fu) {
            mb = 0x00u;
        } else if (b == 0xffu) {
            mb = 0x77u;
            xb = 0x77u;
        }
        m |= mb << (i * 8);
        x |= xb << (i * 8);
    }
    main_s  = m;
    extra_s = x;
}

// Split GGUF MXFP4 E8M0 scale byte: 0xff encodes 2^128 (= 2^127 + 2^127 = 0xfe + 0xfe) in GGUF,
// whereas hardware ue8m0 treats 0xff as NaN. Record out_ff=1 so a second masked MMA adds the other 2^127.
__device__ __forceinline__ void split_mxfp4_ue8m0(uint8_t raw_s, uint8_t & out_s, uint8_t & out_ff) {
    if (raw_s == 0xffu) {
        out_s  = 0xfeu;
        out_ff = 1u;
    } else {
        out_s  = raw_s;
        out_ff = 0u;
    }
}

__device__ __forceinline__ void calc_mxfp8_scale(float amax, uint8_t & out_sb, float & out_inv) {
    if (amax > 0.0f) {
        const float need  = amax * (1.0f / 448.0f);
        uint32_t    exp_u = (__float_as_uint(need) + 0x007fffffu) >> 23;
        if (exp_u < 1u) { exp_u = 1u; }
        if (exp_u > 254u) { exp_u = 254u; }
        out_sb  = static_cast<uint8_t>(exp_u);
        out_inv = __uint_as_float((254u - exp_u) << 23);
    } else {
        out_sb  = 0u;
        out_inv = 0.0f;
    }
}

template <uint16_t kBid>
__device__ __forceinline__ void mma_w4a8_16832(float (&d)[4], const uint32_t (&a)[4],
                                               uint32_t b0, uint32_t b1,
                                               uint32_t sfa, uint32_t sfb) {
    constexpr uint16_t kTid = 0;
    asm volatile(
        "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e2m1.e4m3.f32.ue8m0 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, %10, {%11,%12}, %13, {%11,%12};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
          "r"(b0), "r"(b1),
          "r"(sfa), "h"(kBid), "h"(kTid),
          "r"(sfb));
}

__device__ __forceinline__ void mma_nvf4_16864(float (&d)[4], const uint32_t (&a)[4],
                                               uint32_t b0, uint32_t b1,
                                               uint32_t sfa, uint32_t sfb) {
    constexpr uint16_t kBid = 0;
    constexpr uint16_t kTid = 0;
    asm volatile(
        "mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, %10, {%11,%12}, %13, {%11,%12};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
          "r"(b0), "r"(b1),
          "r"(sfa), "h"(kBid), "h"(kTid),
          "r"(sfb));
}

__device__ __forceinline__ float silu_f32(float v) {
    return v / (1.0f + expf(-v));
}

__device__ __forceinline__ float swiglu_clamp_f32(float g, float u, float limit) {
    if (limit > 0.0f) {
        if (g > limit)  { g = limit; }
        if (u > limit)  { u = limit; }
        if (u < -limit) { u = -limit; }
    }
    return silu_f32(g) * u;
}

__device__ __forceinline__ float relu2_soft_clamp_f32(float v, float clamp_limit) {
    if (!(v > 0.0f)) { return 0.0f; }
    if (clamp_limit > 0.0f) {
        const float u = clamp_limit * tanhf(v / clamp_limit);
        return u * u;
    }
    return v * v;
}

__device__ __forceinline__ void store_epilogue(const q4a_mm & a, int gr, int dst_col, float col_sc, float v) {
    if (a.epi == q4_epi_scale) {
        a.y[static_cast<size_t>(dst_col) * static_cast<size_t>(a.ldy) + static_cast<size_t>(gr)] = v * a.alpha;
    } else if (a.epi == q4_epi_col) {
        a.y[static_cast<size_t>(dst_col) * static_cast<size_t>(a.ldy) + static_cast<size_t>(gr)] = v * col_sc;
    } else if (a.epi == q4_epi_scale_silu_lo) {
        const float s = v * a.alpha;
        if (gr < a.n_lo) {
            a.y[static_cast<size_t>(dst_col) * static_cast<size_t>(a.ldy) + static_cast<size_t>(gr)] = silu_f32(s);
        } else if (a.y2 != nullptr) {
            a.y2[static_cast<size_t>(dst_col) * static_cast<size_t>(a.ldy2) + static_cast<size_t>(gr - a.n_lo)] = s;
        } else {
            a.y[static_cast<size_t>(dst_col) * static_cast<size_t>(a.ldy) + static_cast<size_t>(gr)] = s;
        }
    } else {
        a.y[static_cast<size_t>(dst_col) * static_cast<size_t>(a.ldy) + static_cast<size_t>(gr)] = v;
    }
}

__device__ __forceinline__ void load_f32x8(const float * p, float4 & f0, float4 & f1) {
    if ((reinterpret_cast<uintptr_t>(p) & 31u) == 0u) {
        ld256_f32(p, f0, f1);
    } else if ((reinterpret_cast<uintptr_t>(p) & 15u) == 0u) {
        f0 = *reinterpret_cast<const float4 *>(p);
        f1 = *reinterpret_cast<const float4 *>(p + 4);
    } else {
        f0 = make_float4(p[0], p[1], p[2], p[3]);
        f1 = make_float4(p[4], p[5], p[6], p[7]);
    }
}

__device__ __forceinline__ float amax_f32x8(const float4 & f0, const float4 & f1) {
    float a = fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f0.z), fabsf(f0.w)));
    return fmaxf(a, fmaxf(fmaxf(fabsf(f1.x), fabsf(f1.y)), fmaxf(fabsf(f1.z), fabsf(f1.w))));
}

__device__ __forceinline__ bool any_nonfinite_f32x8(const float4 & f0, const float4 & f1) {
    return !isfinite(f0.x) || !isfinite(f0.y) || !isfinite(f0.z) || !isfinite(f0.w) ||
           !isfinite(f1.x) || !isfinite(f1.y) || !isfinite(f1.z) || !isfinite(f1.w);
}

// Compute exact power-of-2 row normalization (row_rsc, row_inv) with row_rsc * row_inv == 1.0f,
// keeping both factors strictly in normal FP32 range [2^-126 .. 2^+126] so tiny norms (e.g. 2^-122)
// never overflow the reciprocal.
__device__ __forceinline__ void calc_nvfp4_row_norm(float gmax, bool row_bad, float & out_rsc, float & out_inv) {
    if (row_bad || !isfinite(gmax)) {
        out_rsc = __uint_as_float(0x7fc00000u);  // quiet NaN
        out_inv = 0.0f;
        return;
    }
    if (gmax > 0.0f) {
        const int exp_e = static_cast<int>((__float_as_uint(gmax) >> 23) & 0xffu) - 127;
        int       k     = 7 - exp_e;
        if (k > 126)  { k = 126; }
        if (k < -126) { k = -126; }
        out_rsc = __uint_as_float(static_cast<uint32_t>(127 - k) << 23);
        out_inv = __uint_as_float(static_cast<uint32_t>(127 + k) << 23);
    } else {
        out_rsc = 0.0f;
        out_inv = 0.0f;
    }
}

#endif  // Q4G_SM120A_DEV

struct atomic_dispatch_stats {
    std::atomic<uint64_t> mxfp4_dense_64x16{0};
    std::atomic<uint64_t> mxfp4_dense_128x64{0};
    std::atomic<uint64_t> mxfp4_group_64x16{0};
    std::atomic<uint64_t> mxfp4_group_128x64{0};
    std::atomic<uint64_t> mxfp4_swiglu_unfused{0};
    std::atomic<uint64_t> mxfp4_swiglu_merged{0};
    std::atomic<uint64_t> nvfp4_dense_64x16{0};
    std::atomic<uint64_t> nvfp4_dense_128x64{0};
    std::atomic<uint64_t> nvfp4_group_64x16{0};
    std::atomic<uint64_t> nvfp4_group_128x64{0};
    std::atomic<uint64_t> hy4_nvfp4_dense{0};
    std::atomic<uint64_t> quant_mxfp8{0};
    std::atomic<uint64_t> quant_nvfp4{0};
};
atomic_dispatch_stats g_stats;
std::atomic<uint64_t> g_relu2_mxfp8_dispatches{0};

// -----------------------------------------------------------------------------------------------------------------
// 1. W4A8 MXFP4 (E2M1 x E4M3 + UE8M0) kernels
// -----------------------------------------------------------------------------------------------------------------

// Quantize float[n_rows][x_stride] (or x[cols[row]] when cols != nullptr) -> E4M3[n_rows][n_in] + UE8M0[n_rows][n_in/32].
// When tiles != nullptr, grid is (tile_cap, n_tiles) and only defined bucket entries (< n_rows, cols[row] >= 0) are read.
__global__ __launch_bounds__(256)
void quant_f32_to_mxfp8_kernel(const float * __restrict__ x, int32_t x_stride, int32_t n_rows, int32_t n_in,
                               const int32_t * __restrict__ cols,
                               const int32_t * __restrict__ tiles, int32_t n_tiles,
                               uint8_t * __restrict__ out_fp8, uint8_t * __restrict__ out_sf) {
#if Q4G_SM120A_DEV
    int row = static_cast<int>(blockIdx.x);
    if (tiles != nullptr) {
        const int ti = static_cast<int>(blockIdx.y);
        if (ti >= n_tiles) { return; }
        const int e  = static_cast<int>(tiles[3 * ti + 0]);
        const int c0 = static_cast<int>(tiles[3 * ti + 1]);
        const int m  = static_cast<int>(tiles[3 * ti + 2]);
        if (e < 0 || c0 < 0 || m <= 0 || row >= m || c0 + row >= n_rows) { return; }
        row = c0 + row;
    } else if (row >= n_rows) {
        return;
    }
    const int src_row = (cols != nullptr) ? cols[row] : row;
    if (src_row < 0) { return; }
    const int      tid   = static_cast<int>(threadIdx.x);
    const int      quad  = tid >> 2;
    const int      ql    = tid & 3;
    const int      nb    = n_in >> 5;
    const uint32_t qmask = 0xFu << (tid & 28);

    const float * xr = x + static_cast<size_t>(src_row) * static_cast<size_t>(x_stride);
    uint8_t *     od = out_fp8 + static_cast<size_t>(row) * static_cast<size_t>(n_in);
    uint8_t *     os = out_sf + static_cast<size_t>(row) * static_cast<size_t>(nb);

    for (int b = quad; b < nb; b += 64) {
        const float * p = xr + static_cast<size_t>(b) * 32u + static_cast<size_t>(ql) * 8u;
        float4 f0, f1;
        load_f32x8(p, f0, f1);
        uint32_t bad = any_nonfinite_f32x8(f0, f1) ? 1u : 0u;
        bad |= __shfl_xor_sync(qmask, bad, 1);
        bad |= __shfl_xor_sync(qmask, bad, 2);

        if (bad != 0u) {
            *reinterpret_cast<uint2 *>(od + static_cast<size_t>(b) * 32u + static_cast<size_t>(ql) * 8u) =
                make_uint2(0u, 0u);
            if (ql == 0) { os[b] = 0xffu; }  // hardware UE8M0 NaN propagates cleanly to this column
            continue;
        }

        float amax = amax_f32x8(f0, f1);
        amax       = fmaxf(amax, __shfl_xor_sync(qmask, amax, 1));
        amax       = fmaxf(amax, __shfl_xor_sync(qmask, amax, 2));

        uint8_t sb  = 0u;
        float   inv = 0.0f;
        calc_mxfp8_scale(amax, sb, inv);

        const uint16_t h0   = cvt_f32x2_to_e4m3x2(f0.x * inv, f0.y * inv);
        const uint16_t h1   = cvt_f32x2_to_e4m3x2(f0.z * inv, f0.w * inv);
        const uint16_t h2   = cvt_f32x2_to_e4m3x2(f1.x * inv, f1.y * inv);
        const uint16_t h3   = cvt_f32x2_to_e4m3x2(f1.z * inv, f1.w * inv);
        const uint2    pack = make_uint2(static_cast<uint32_t>(h0) | (static_cast<uint32_t>(h1) << 16),
                                         static_cast<uint32_t>(h2) | (static_cast<uint32_t>(h3) << 16));
        *reinterpret_cast<uint2 *>(od + static_cast<size_t>(b) * 32u + static_cast<size_t>(ql) * 8u) = pack;
        if (ql == 0) { os[b] = sb; }
    }
#else
    (void) x; (void) x_stride; (void) n_rows; (void) n_in; (void) cols; (void) tiles; (void) n_tiles;
    (void) out_fp8; (void) out_sf;
#endif
}

// Dedicated 64x16x64 W4A8 MXFP4 kernel for m <= 16 (4 warps x 16 rows = 0% warp waste, 2x CTAs on 36 SMs).
template <bool GROUPED>
__global__ __launch_bounds__(128, 4)
void mxfp4_w4a8_64x16_k64_kernel(const q4a_mm a, int32_t x_div, bool compact_x, int32_t x_rows,
                                 const uint8_t * __restrict__ x_fp8,
                                 const uint8_t * __restrict__ x_sf) {
#if Q4G_SM120A_DEV
    __shared__ __align__(16) uint32_t sm_W[2][64][8];
    __shared__ __align__(16) uint16_t sm_Ws[2][64];
    __shared__ __align__(16) uint16_t sm_Wff[2][64];
    __shared__ __align__(16) uint32_t sm_X[2][16][20];
    __shared__ __align__(16) uint16_t sm_Xs[2][16];
    __shared__ int32_t s_dst[16];
    __shared__ int32_t s_src[16];
    __shared__ float   s_csc[16];

    const int tid   = static_cast<int>(threadIdx.x);
    const int n_in  = a.w.n_in;
    const int n_out = a.w.n_out;
    const int nb    = n_in >> 5;
    const int nk    = nb >> 1;

    const uint8_t * exp_base = nullptr;
    int             m        = 0;
    int             c0       = 0;

    if constexpr (GROUPED) {
        if (a.tiles == nullptr || a.max_experts <= 0 || a.T <= 0) { return; }
        const int ti = static_cast<int>(blockIdx.y);
        if (ti >= a.n_tiles) { return; }
        const int e = static_cast<int>(a.tiles[3 * ti + 0]);
        c0          = static_cast<int>(a.tiles[3 * ti + 1]);
        m           = static_cast<int>(a.tiles[3 * ti + 2]);
        if (e < 0 || e >= a.max_experts || c0 < 0 || m <= 0 || m > 16 ||
            static_cast<int64_t>(c0) + static_cast<int64_t>(m) > static_cast<int64_t>(a.T)) {
            return;
        }
        exp_base = (a.w.experts != nullptr) ? a.w.experts[e]
                                            : (a.w.data + static_cast<uint64_t>(e) * a.w.expert_stride);
        if (exp_base == nullptr) { return; }
    } else {
        c0       = static_cast<int>(blockIdx.y) * 16;
        m        = (a.T - c0 < 16) ? (a.T - c0) : 16;
        if (m <= 0) { return; }
        exp_base = a.w.data;
        if (exp_base == nullptr) { return; }
    }

    if (tid < 16) {
        if (tid < m && (!GROUPED || (c0 + tid >= 0 && c0 + tid < a.T))) {
            const int32_t dc = (GROUPED && a.cols != nullptr) ? a.cols[c0 + tid] : (c0 + tid);
            if (dc >= 0) {
                const int32_t sr = (GROUPED && compact_x) ? (c0 + tid) : ((GROUPED && x_div > 1) ? (dc / x_div) : dc);
                if (!GROUPED || (sr >= 0 && (x_rows <= 0 || sr < x_rows))) {
                    s_dst[tid] = dc;
                    s_src[tid] = sr;
                    s_csc[tid] = (a.epi == q4_epi_col && a.col_scale != nullptr) ? __ldg(&a.col_scale[c0 + tid]) : 1.0f;
                } else {
                    s_dst[tid] = -1;
                    s_src[tid] = -1;
                    s_csc[tid] = 0.0f;
                }
            } else {
                s_dst[tid] = -1;
                s_src[tid] = -1;
                s_csc[tid] = 0.0f;
            }
        } else {
            s_dst[tid] = -1;
            s_src[tid] = -1;
            s_csc[tid] = 0.0f;
        }
    }
    __syncthreads();

    const int warp    = tid >> 5;
    const int lane    = tid & 31;
    const int g       = lane >> 2;
    const int t       = lane & 3;
    const int row0    = static_cast<int>(blockIdx.x) * 64;
    const int r_base  = warp * 16;
    const int n_tiles = (m <= 8) ? 1 : 2;

    const int       w_rr  = tid >> 1;
    const int       w_bi  = tid & 1;
    const int       gr_w  = row0 + w_rr;
    const uint8_t * row_w = (gr_w < n_out) ? (exp_base + static_cast<size_t>(gr_w) * static_cast<size_t>(a.w.row_bytes))
                                           : nullptr;

    const int       x_tt     = tid >> 2;
    const int       x_q4     = tid & 3;
    const int32_t   x_row_id = (x_tt < m) ? s_src[x_tt] : -1;
    const bool      has_x    = (x_tt < m) && (x_row_id >= 0);
    const uint8_t * row_x    = has_x ? (x_fp8 + static_cast<size_t>(x_row_id) * static_cast<size_t>(n_in) + static_cast<size_t>(x_q4) * 16u)
                                     : nullptr;
    const uint8_t * row_xs   = (has_x && x_q4 < 2) ? (x_sf + static_cast<size_t>(x_row_id) * static_cast<size_t>(nb) + x_q4)
                                                   : nullptr;

    auto fetch_stage = [&](int b, uint4 & out_w, uint8_t & out_ws, uint8_t & out_wff, uint4 & out_x, uint8_t & out_xs) {
        if (row_w != nullptr) {
            const uint8_t * blk = row_w + static_cast<size_t>(b * 2 + w_bi) * 17u;
            split_mxfp4_ue8m0(__ldg(blk), out_ws, out_wff);
            out_w               = ldg_u128_mxfp4(blk);
        } else {
            out_ws  = 0u;
            out_wff = 0u;
            out_w   = make_uint4(0u, 0u, 0u, 0u);
        }
        if (row_x != nullptr) {
            out_x = *reinterpret_cast<const uint4 *>(row_x + static_cast<size_t>(b) * 64u);
        } else {
            out_x = make_uint4(0u, 0u, 0u, 0u);
        }
        if (row_xs != nullptr) {
            out_xs = row_xs[b * 2];
        } else {
            out_xs = 0u;
        }
    };

    auto store_stage = [&](int st, const uint4 & in_w, uint8_t in_ws, uint8_t in_wff, const uint4 & in_x, uint8_t in_xs) {
        *reinterpret_cast<uint4 *>(&sm_W[st][w_rr][w_bi * 4]) = in_w;
        reinterpret_cast<uint8_t *>(&sm_Ws[st][w_rr])[w_bi]   = in_ws;
        reinterpret_cast<uint8_t *>(&sm_Wff[st][w_rr])[w_bi]  = in_wff;
        if (x_tt < 16) {
            *reinterpret_cast<uint4 *>(&sm_X[st][x_tt][x_q4 * 4]) = in_x;
            if (x_q4 < 2) { reinterpret_cast<uint8_t *>(&sm_Xs[st][x_tt])[x_q4] = in_xs; }
        }
    };

    float acc[2][4];
    #pragma unroll
    for (int ni = 0; ni < 2; ++ni) {
        acc[ni][0] = 0.0f;
        acc[ni][1] = 0.0f;
        acc[ni][2] = 0.0f;
        acc[ni][3] = 0.0f;
    }

    if (nk > 0) {
        uint4   w0, x0;
        uint8_t ws0, wff0, xs0;
        fetch_stage(0, w0, ws0, wff0, x0, xs0);
        store_stage(0, w0, ws0, wff0, x0, xs0);
        __syncthreads();
    }

    int cur = 0;
    for (int b = 0; b < nk; ++b) {
        uint4   nw = make_uint4(0u, 0u, 0u, 0u), nx = make_uint4(0u, 0u, 0u, 0u);
        uint8_t nws = 0u, nwff = 0u, nxs = 0u;
        if (b + 1 < nk) { fetch_stage(b + 1, nw, nws, nwff, nx, nxs); }

        const uint32_t sfa0  = (t < 2) ? static_cast<uint32_t>(sm_Ws[cur][r_base + g + t * 8]) : 0u;
        const uint32_t sfb0  = (t == 0) ? static_cast<uint32_t>(sm_Xs[cur][g]) : 0u;
        const uint32_t sfb1  = (n_tiles > 1 && t == 0) ? static_cast<uint32_t>(sm_Xs[cur][8 + g]) : 0u;

        {
            const uint32_t w00   = sm_W[cur][r_base + 0 + g][t];
            const uint32_t w01   = sm_W[cur][r_base + 8 + g][t];
            const uint32_t a0[4] = {(w00 & 0x0f0f0f0fu) << 2, (w01 & 0x0f0f0f0fu) << 2,
                                    (w00 >> 2) & 0x3c3c3c3cu, (w01 >> 2) & 0x3c3c3c3cu};
            mma_w4a8_16832<0>(acc[0], a0, sm_X[cur][g][t], sm_X[cur][g][4 + t], sfa0, sfb0);
            if (n_tiles > 1) {
                mma_w4a8_16832<0>(acc[1], a0, sm_X[cur][8 + g][t], sm_X[cur][8 + g][4 + t], sfa0, sfb1);
            }
            const bool ff0 = reinterpret_cast<const uint8_t *>(&sm_Wff[cur][r_base + 0 + g])[0] != 0u;
            const bool ff1 = reinterpret_cast<const uint8_t *>(&sm_Wff[cur][r_base + 8 + g])[0] != 0u;
            if (__any_sync(0xffffffffu, ff0 || ff1)) {
                const uint32_t a_ex[4] = {ff0 ? a0[0] : 0u, ff1 ? a0[1] : 0u, ff0 ? a0[2] : 0u, ff1 ? a0[3] : 0u};
                mma_w4a8_16832<0>(acc[0], a_ex, sm_X[cur][g][t], sm_X[cur][g][4 + t], sfa0, sfb0);
                if (n_tiles > 1) {
                    mma_w4a8_16832<0>(acc[1], a_ex, sm_X[cur][8 + g][t], sm_X[cur][8 + g][4 + t], sfa0, sfb1);
                }
            }
        }
        {
            const uint32_t w00   = sm_W[cur][r_base + 0 + g][4 + t];
            const uint32_t w01   = sm_W[cur][r_base + 8 + g][4 + t];
            const uint32_t a0[4] = {(w00 & 0x0f0f0f0fu) << 2, (w01 & 0x0f0f0f0fu) << 2,
                                    (w00 >> 2) & 0x3c3c3c3cu, (w01 >> 2) & 0x3c3c3c3cu};
            mma_w4a8_16832<1>(acc[0], a0, sm_X[cur][g][8 + t], sm_X[cur][g][12 + t], sfa0, sfb0);
            if (n_tiles > 1) {
                mma_w4a8_16832<1>(acc[1], a0, sm_X[cur][8 + g][8 + t], sm_X[cur][8 + g][12 + t], sfa0, sfb1);
            }
            const bool ff0 = reinterpret_cast<const uint8_t *>(&sm_Wff[cur][r_base + 0 + g])[1] != 0u;
            const bool ff1 = reinterpret_cast<const uint8_t *>(&sm_Wff[cur][r_base + 8 + g])[1] != 0u;
            if (__any_sync(0xffffffffu, ff0 || ff1)) {
                const uint32_t a_ex[4] = {ff0 ? a0[0] : 0u, ff1 ? a0[1] : 0u, ff0 ? a0[2] : 0u, ff1 ? a0[3] : 0u};
                mma_w4a8_16832<1>(acc[0], a_ex, sm_X[cur][g][8 + t], sm_X[cur][g][12 + t], sfa0, sfb0);
                if (n_tiles > 1) {
                    mma_w4a8_16832<1>(acc[1], a_ex, sm_X[cur][8 + g][8 + t], sm_X[cur][8 + g][12 + t], sfa0, sfb1);
                }
            }
        }

        if (b + 1 < nk) {
            const int nxt = cur ^ 1;
            store_stage(nxt, nw, nws, nwff, nx, nxs);
            __syncthreads();
            cur = nxt;
        }
    }

    const int gr_base = row0 + r_base;
    #pragma unroll
    for (int ni = 0; ni < 2; ++ni) {
        if (ni >= n_tiles) { break; }
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int lc = ni * 8 + 2 * t + h;
            if (lc < m) {
                const int32_t dc = s_dst[lc];
                if (dc >= 0) {
                    const float csc = s_csc[lc];
                    if (gr_base + 0 + g < n_out) { store_epilogue(a, gr_base + 0 + g, dc, csc, acc[ni][0 + h]); }
                    if (gr_base + 8 + g < n_out) { store_epilogue(a, gr_base + 8 + g, dc, csc, acc[ni][2 + h]); }
                }
            }
        }
    }
#else
    (void) a; (void) x_div; (void) compact_x; (void) x_rows; (void) x_fp8; (void) x_sf;
#endif
}

// Double-buffered 128x64x64 W4A8 MXFP4 GEMM with 8x1 zero-warp-waste remap when m <= 16.
template <bool GROUPED>
__global__ __launch_bounds__(256, 2)
void mxfp4_w4a8_128x64_k64_kernel(const q4a_mm a, int32_t x_div, bool compact_x, int32_t x_rows,
                                  const uint8_t * __restrict__ x_fp8,
                                  const uint8_t * __restrict__ x_sf) {
#if Q4G_SM120A_DEV
    __shared__ __align__(16) uint32_t sm_W[2][128][8];
    __shared__ __align__(16) uint16_t sm_Ws[2][128];
    __shared__ __align__(16) uint16_t sm_Wff[2][128];
    __shared__ __align__(16) uint32_t sm_X[2][64][20];
    __shared__ __align__(16) uint16_t sm_Xs[2][64];
    __shared__ int32_t s_dst[64];
    __shared__ int32_t s_src[64];
    __shared__ float   s_csc[64];

    const int tid   = static_cast<int>(threadIdx.x);
    const int n_in  = a.w.n_in;
    const int n_out = a.w.n_out;
    const int nb    = n_in >> 5;
    const int nk    = nb >> 1;

    const uint8_t * exp_base = nullptr;
    int             m        = 0;
    int             c0       = 0;

    if constexpr (GROUPED) {
        if (a.tiles == nullptr || a.max_experts <= 0 || a.T <= 0) { return; }
        const int ti = static_cast<int>(blockIdx.y);
        if (ti >= a.n_tiles) { return; }
        const int e = static_cast<int>(a.tiles[3 * ti + 0]);
        c0          = static_cast<int>(a.tiles[3 * ti + 1]);
        m           = static_cast<int>(a.tiles[3 * ti + 2]);
        if (e < 0 || e >= a.max_experts || c0 < 0 || m <= 0 || m > 64 ||
            static_cast<int64_t>(c0) + static_cast<int64_t>(m) > static_cast<int64_t>(a.T)) {
            return;
        }
        exp_base = (a.w.experts != nullptr) ? a.w.experts[e]
                                            : (a.w.data + static_cast<uint64_t>(e) * a.w.expert_stride);
        if (exp_base == nullptr) { return; }
    } else {
        c0       = static_cast<int>(blockIdx.y) * 64;
        m        = (a.T - c0 < 64) ? (a.T - c0) : 64;
        if (m <= 0) { return; }
        exp_base = a.w.data;
        if (exp_base == nullptr) { return; }
    }

    if (tid < 64) {
        if (tid < m && (!GROUPED || (c0 + tid >= 0 && c0 + tid < a.T))) {
            const int32_t dc = (GROUPED && a.cols != nullptr) ? a.cols[c0 + tid] : (c0 + tid);
            if (dc >= 0) {
                const int32_t sr = (GROUPED && compact_x) ? (c0 + tid) : ((GROUPED && x_div > 1) ? (dc / x_div) : dc);
                if (!GROUPED || (sr >= 0 && (x_rows <= 0 || sr < x_rows))) {
                    s_dst[tid] = dc;
                    s_src[tid] = sr;
                    s_csc[tid] = (a.epi == q4_epi_col && a.col_scale != nullptr) ? __ldg(&a.col_scale[c0 + tid]) : 1.0f;
                } else {
                    s_dst[tid] = -1;
                    s_src[tid] = -1;
                    s_csc[tid] = 0.0f;
                }
            } else {
                s_dst[tid] = -1;
                s_src[tid] = -1;
                s_csc[tid] = 0.0f;
            }
        } else {
            s_dst[tid] = -1;
            s_src[tid] = -1;
            s_csc[tid] = 0.0f;
        }
    }
    __syncthreads();

    const int  warp        = tid >> 5;
    const int  lane        = tid & 31;
    const int  g           = lane >> 2;
    const int  t           = lane & 3;
    const int  w_row       = warp & 3;
    const int  w_col       = warp >> 2;
    const int  row0        = static_cast<int>(blockIdx.x) * 128;
    const bool tiny_m      = (m <= 16);
    const bool small_m     = (m <= 32);
    const int  c_base      = tiny_m ? 0 : (small_m ? (w_col * 16) : (w_col * 32));
    const int  n_tiles     = (m <= 8) ? 1 : (small_m ? 2 : 4);
    const bool active_warp = tiny_m ? true : (c_base < m);

    const int       w_rr  = tid >> 1;
    const int       w_bi  = tid & 1;
    const int       gr_w  = row0 + w_rr;
    const uint8_t * row_w = (gr_w < n_out) ? (exp_base + static_cast<size_t>(gr_w) * static_cast<size_t>(a.w.row_bytes))
                                           : nullptr;

    const int       x_tt     = tid >> 2;
    const int       x_q4     = tid & 3;
    const int32_t   x_row_id = (x_tt < m) ? s_src[x_tt] : -1;
    const bool      has_x    = (x_tt < m) && (x_row_id >= 0);
    const uint8_t * row_x    = has_x ? (x_fp8 + static_cast<size_t>(x_row_id) * static_cast<size_t>(n_in) + static_cast<size_t>(x_q4) * 16u)
                                     : nullptr;
    const uint8_t * row_xs   = (has_x && x_q4 < 2) ? (x_sf + static_cast<size_t>(x_row_id) * static_cast<size_t>(nb) + x_q4)
                                                   : nullptr;

    auto fetch_stage = [&](int b, uint4 & out_w, uint8_t & out_ws, uint8_t & out_wff, uint4 & out_x, uint8_t & out_xs) {
        if (row_w != nullptr) {
            const uint8_t * blk = row_w + static_cast<size_t>(b * 2 + w_bi) * 17u;
            split_mxfp4_ue8m0(__ldg(blk), out_ws, out_wff);
            out_w               = ldg_u128_mxfp4(blk);
        } else {
            out_ws  = 0u;
            out_wff = 0u;
            out_w   = make_uint4(0u, 0u, 0u, 0u);
        }
        if (row_x != nullptr) {
            out_x = *reinterpret_cast<const uint4 *>(row_x + static_cast<size_t>(b) * 64u);
        } else {
            out_x = make_uint4(0u, 0u, 0u, 0u);
        }
        if (row_xs != nullptr) {
            out_xs = row_xs[b * 2];
        } else {
            out_xs = 0u;
        }
    };

    auto store_stage = [&](int st, const uint4 & in_w, uint8_t in_ws, uint8_t in_wff, const uint4 & in_x, uint8_t in_xs) {
        *reinterpret_cast<uint4 *>(&sm_W[st][w_rr][w_bi * 4]) = in_w;
        reinterpret_cast<uint8_t *>(&sm_Ws[st][w_rr])[w_bi]   = in_ws;
        reinterpret_cast<uint8_t *>(&sm_Wff[st][w_rr])[w_bi]  = in_wff;
        *reinterpret_cast<uint4 *>(&sm_X[st][x_tt][x_q4 * 4]) = in_x;
        if (x_q4 < 2) { reinterpret_cast<uint8_t *>(&sm_Xs[st][x_tt])[x_q4] = in_xs; }
    };

    float acc[2][4][4];
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            acc[mi][ni][0] = 0.0f;
            acc[mi][ni][1] = 0.0f;
            acc[mi][ni][2] = 0.0f;
            acc[mi][ni][3] = 0.0f;
        }
    }

    if (nk > 0) {
        uint4   w0, x0;
        uint8_t ws0, wff0, xs0;
        fetch_stage(0, w0, ws0, wff0, x0, xs0);
        store_stage(0, w0, ws0, wff0, x0, xs0);
        __syncthreads();
    }

    int cur = 0;
    for (int b = 0; b < nk; ++b) {
        uint4   nw = make_uint4(0u, 0u, 0u, 0u), nx = make_uint4(0u, 0u, 0u, 0u);
        uint8_t nws = 0u, nwff = 0u, nxs = 0u;
        if (b + 1 < nk) { fetch_stage(b + 1, nw, nws, nwff, nx, nxs); }

        if (tiny_m) {
            // 8x1 warp layout: every warp computes 16 rows x up to 16 cols (0% warp waste).
            const int      r_base = warp * 16;
            const uint32_t sfa0   = (t < 2) ? static_cast<uint32_t>(sm_Ws[cur][r_base + g + t * 8]) : 0u;
            const uint32_t sfb0   = (t == 0) ? static_cast<uint32_t>(sm_Xs[cur][g]) : 0u;
            const uint32_t sfb1   = (n_tiles > 1 && t == 0) ? static_cast<uint32_t>(sm_Xs[cur][8 + g]) : 0u;
            {
                const uint32_t w00   = sm_W[cur][r_base + 0 + g][t];
                const uint32_t w01   = sm_W[cur][r_base + 8 + g][t];
                const uint32_t a0[4] = {(w00 & 0x0f0f0f0fu) << 2, (w01 & 0x0f0f0f0fu) << 2,
                                        (w00 >> 2) & 0x3c3c3c3cu, (w01 >> 2) & 0x3c3c3c3cu};
                mma_w4a8_16832<0>(acc[0][0], a0, sm_X[cur][g][t], sm_X[cur][g][4 + t], sfa0, sfb0);
                if (n_tiles > 1) {
                    mma_w4a8_16832<0>(acc[0][1], a0, sm_X[cur][8 + g][t], sm_X[cur][8 + g][4 + t], sfa0, sfb1);
                }
                const bool ff0 = reinterpret_cast<const uint8_t *>(&sm_Wff[cur][r_base + 0 + g])[0] != 0u;
                const bool ff1 = reinterpret_cast<const uint8_t *>(&sm_Wff[cur][r_base + 8 + g])[0] != 0u;
                if (__any_sync(0xffffffffu, ff0 || ff1)) {
                    const uint32_t a_ex[4] = {ff0 ? a0[0] : 0u, ff1 ? a0[1] : 0u, ff0 ? a0[2] : 0u, ff1 ? a0[3] : 0u};
                    mma_w4a8_16832<0>(acc[0][0], a_ex, sm_X[cur][g][t], sm_X[cur][g][4 + t], sfa0, sfb0);
                    if (n_tiles > 1) {
                        mma_w4a8_16832<0>(acc[0][1], a_ex, sm_X[cur][8 + g][t], sm_X[cur][8 + g][4 + t], sfa0, sfb1);
                    }
                }
            }
            {
                const uint32_t w00   = sm_W[cur][r_base + 0 + g][4 + t];
                const uint32_t w01   = sm_W[cur][r_base + 8 + g][4 + t];
                const uint32_t a0[4] = {(w00 & 0x0f0f0f0fu) << 2, (w01 & 0x0f0f0f0fu) << 2,
                                        (w00 >> 2) & 0x3c3c3c3cu, (w01 >> 2) & 0x3c3c3c3cu};
                mma_w4a8_16832<1>(acc[0][0], a0, sm_X[cur][g][8 + t], sm_X[cur][g][12 + t], sfa0, sfb0);
                if (n_tiles > 1) {
                    mma_w4a8_16832<1>(acc[0][1], a0, sm_X[cur][8 + g][8 + t], sm_X[cur][8 + g][12 + t], sfa0, sfb1);
                }
                const bool ff0 = reinterpret_cast<const uint8_t *>(&sm_Wff[cur][r_base + 0 + g])[1] != 0u;
                const bool ff1 = reinterpret_cast<const uint8_t *>(&sm_Wff[cur][r_base + 8 + g])[1] != 0u;
                if (__any_sync(0xffffffffu, ff0 || ff1)) {
                    const uint32_t a_ex[4] = {ff0 ? a0[0] : 0u, ff1 ? a0[1] : 0u, ff0 ? a0[2] : 0u, ff1 ? a0[3] : 0u};
                    mma_w4a8_16832<1>(acc[0][0], a_ex, sm_X[cur][g][8 + t], sm_X[cur][g][12 + t], sfa0, sfb0);
                    if (n_tiles > 1) {
                        mma_w4a8_16832<1>(acc[0][1], a_ex, sm_X[cur][8 + g][8 + t], sm_X[cur][8 + g][12 + t], sfa0, sfb1);
                    }
                }
            }
        } else if (active_warp) {
            const int      r_base = w_row * 32;
            const uint32_t sfa0   = (t < 2) ? static_cast<uint32_t>(sm_Ws[cur][r_base + 0  + g + t * 8]) : 0u;
            const uint32_t sfa1   = (t < 2) ? static_cast<uint32_t>(sm_Ws[cur][r_base + 16 + g + t * 8]) : 0u;

            uint32_t sfb[4];
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                sfb[ni] = (ni < n_tiles && t == 0) ? static_cast<uint32_t>(sm_Xs[cur][c_base + ni * 8 + g]) : 0u;
            }

            {
                const uint32_t w00   = sm_W[cur][r_base + 0  + g][t];
                const uint32_t w01   = sm_W[cur][r_base + 8  + g][t];
                const uint32_t w10   = sm_W[cur][r_base + 16 + g][t];
                const uint32_t w11   = sm_W[cur][r_base + 24 + g][t];
                const uint32_t a0[4] = {(w00 & 0x0f0f0f0fu) << 2, (w01 & 0x0f0f0f0fu) << 2,
                                        (w00 >> 2) & 0x3c3c3c3cu, (w01 >> 2) & 0x3c3c3c3cu};
                const uint32_t a1[4] = {(w10 & 0x0f0f0f0fu) << 2, (w11 & 0x0f0f0f0fu) << 2,
                                        (w10 >> 2) & 0x3c3c3c3cu, (w11 >> 2) & 0x3c3c3c3cu};
                const bool f00 = reinterpret_cast<const uint8_t *>(&sm_Wff[cur][r_base + 0  + g])[0] != 0u;
                const bool f01 = reinterpret_cast<const uint8_t *>(&sm_Wff[cur][r_base + 8  + g])[0] != 0u;
                const bool f10 = reinterpret_cast<const uint8_t *>(&sm_Wff[cur][r_base + 16 + g])[0] != 0u;
                const bool f11 = reinterpret_cast<const uint8_t *>(&sm_Wff[cur][r_base + 24 + g])[0] != 0u;
                const bool any_ff = __any_sync(0xffffffffu, f00 || f01 || f10 || f11);
                #pragma unroll
                for (int ni = 0; ni < 4; ++ni) {
                    if (ni < n_tiles) {
                        const int      col = c_base + ni * 8 + g;
                        const uint32_t b0  = sm_X[cur][col][t];
                        const uint32_t b1  = sm_X[cur][col][4 + t];
                        mma_w4a8_16832<0>(acc[0][ni], a0, b0, b1, sfa0, sfb[ni]);
                        mma_w4a8_16832<0>(acc[1][ni], a1, b0, b1, sfa1, sfb[ni]);
                        if (any_ff) {
                            const uint32_t a0_ex[4] = {f00 ? a0[0] : 0u, f01 ? a0[1] : 0u, f00 ? a0[2] : 0u, f01 ? a0[3] : 0u};
                            const uint32_t a1_ex[4] = {f10 ? a1[0] : 0u, f11 ? a1[1] : 0u, f10 ? a1[2] : 0u, f11 ? a1[3] : 0u};
                            mma_w4a8_16832<0>(acc[0][ni], a0_ex, b0, b1, sfa0, sfb[ni]);
                            mma_w4a8_16832<0>(acc[1][ni], a1_ex, b0, b1, sfa1, sfb[ni]);
                        }
                    }
                }
            }
            {
                const uint32_t w00   = sm_W[cur][r_base + 0  + g][4 + t];
                const uint32_t w01   = sm_W[cur][r_base + 8  + g][4 + t];
                const uint32_t w10   = sm_W[cur][r_base + 16 + g][4 + t];
                const uint32_t w11   = sm_W[cur][r_base + 24 + g][4 + t];
                const uint32_t a0[4] = {(w00 & 0x0f0f0f0fu) << 2, (w01 & 0x0f0f0f0fu) << 2,
                                        (w00 >> 2) & 0x3c3c3c3cu, (w01 >> 2) & 0x3c3c3c3cu};
                const uint32_t a1[4] = {(w10 & 0x0f0f0f0fu) << 2, (w11 & 0x0f0f0f0fu) << 2,
                                        (w10 >> 2) & 0x3c3c3c3cu, (w11 >> 2) & 0x3c3c3c3cu};
                const bool f00 = reinterpret_cast<const uint8_t *>(&sm_Wff[cur][r_base + 0  + g])[1] != 0u;
                const bool f01 = reinterpret_cast<const uint8_t *>(&sm_Wff[cur][r_base + 8  + g])[1] != 0u;
                const bool f10 = reinterpret_cast<const uint8_t *>(&sm_Wff[cur][r_base + 16 + g])[1] != 0u;
                const bool f11 = reinterpret_cast<const uint8_t *>(&sm_Wff[cur][r_base + 24 + g])[1] != 0u;
                const bool any_ff = __any_sync(0xffffffffu, f00 || f01 || f10 || f11);
                #pragma unroll
                for (int ni = 0; ni < 4; ++ni) {
                    if (ni < n_tiles) {
                        const int      col = c_base + ni * 8 + g;
                        const uint32_t b0  = sm_X[cur][col][8 + t];
                        const uint32_t b1  = sm_X[cur][col][12 + t];
                        mma_w4a8_16832<1>(acc[0][ni], a0, b0, b1, sfa0, sfb[ni]);
                        mma_w4a8_16832<1>(acc[1][ni], a1, b0, b1, sfa1, sfb[ni]);
                        if (any_ff) {
                            const uint32_t a0_ex[4] = {f00 ? a0[0] : 0u, f01 ? a0[1] : 0u, f00 ? a0[2] : 0u, f01 ? a0[3] : 0u};
                            const uint32_t a1_ex[4] = {f10 ? a1[0] : 0u, f11 ? a1[1] : 0u, f10 ? a1[2] : 0u, f11 ? a1[3] : 0u};
                            mma_w4a8_16832<1>(acc[0][ni], a0_ex, b0, b1, sfa0, sfb[ni]);
                            mma_w4a8_16832<1>(acc[1][ni], a1_ex, b0, b1, sfa1, sfb[ni]);
                        }
                    }
                }
            }
        }

        if (b + 1 < nk) {
            const int nxt = cur ^ 1;
            store_stage(nxt, nw, nws, nwff, nx, nxs);
            __syncthreads();
            cur = nxt;
        }
    }

    if (!active_warp) { return; }

    if (tiny_m) {
        const int gr_base = row0 + warp * 16;
        #pragma unroll
        for (int ni = 0; ni < 2; ++ni) {
            if (ni >= n_tiles) { break; }
            #pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int lc = ni * 8 + 2 * t + h;
                if (lc < m) {
                    const int32_t dc = s_dst[lc];
                    if (dc >= 0) {
                        const float csc = s_csc[lc];
                        if (gr_base + 0 + g < n_out) { store_epilogue(a, gr_base + 0 + g, dc, csc, acc[0][ni][0 + h]); }
                        if (gr_base + 8 + g < n_out) { store_epilogue(a, gr_base + 8 + g, dc, csc, acc[0][ni][2 + h]); }
                    }
                }
            }
        }
        return;
    }

    const int gr_base = row0 + w_row * 32;
    #pragma unroll
    for (int ni = 0; ni < 4; ++ni) {
        if (ni >= n_tiles) { break; }
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int lc = c_base + ni * 8 + 2 * t + h;
            if (lc < m) {
                const int32_t dc = s_dst[lc];
                if (dc >= 0) {
                    const float csc = s_csc[lc];
                    if (gr_base + 0  + g < n_out) { store_epilogue(a, gr_base + 0  + g, dc, csc, acc[0][ni][0 + h]); }
                    if (gr_base + 8  + g < n_out) { store_epilogue(a, gr_base + 8  + g, dc, csc, acc[0][ni][2 + h]); }
                    if (gr_base + 16 + g < n_out) { store_epilogue(a, gr_base + 16 + g, dc, csc, acc[1][ni][0 + h]); }
                    if (gr_base + 24 + g < n_out) { store_epilogue(a, gr_base + 24 + g, dc, csc, acc[1][ni][2 + h]); }
                }
            }
        }
    }
#else
    (void) a; (void) x_div; (void) compact_x; (void) x_rows; (void) x_fp8; (void) x_sf;
#endif
}

// -----------------------------------------------------------------------------------------------------------------
// 1b. Fused W4A8 MXFP4 Grouped MoE-Up + Clamped ReLU^2 + Register-Level 32-Row MXFP8 Requant (#2009)
//     Writes MXFP8 (E4M3 + UE8M0) directly from accumulator registers so moe_down consumes MXFP8
//     without an F32 round-trip or separate requantization kernel.
// -----------------------------------------------------------------------------------------------------------------

__global__ __launch_bounds__(256, 2)
void mxfp4_w4a8_moe_up_relu2_mxfp8_128x64_k64_kernel(const q4a_mm a, int32_t x_div, int32_t x_rows,
                                                     const uint8_t * __restrict__ x_fp8,
                                                     const uint8_t * __restrict__ x_sf,
                                                     uint8_t * __restrict__ out_fp8,
                                                     uint8_t * __restrict__ out_sf,
                                                     float clamp_limit) {
#if Q4G_SM120A_DEV
    __shared__ __align__(16) uint32_t sm_W[2][128][8];
    __shared__ __align__(16) uint16_t sm_Ws[2][128];
    __shared__ __align__(16) uint16_t sm_Wff[2][128];
    __shared__ __align__(16) uint32_t sm_X[2][64][20];
    __shared__ __align__(16) uint16_t sm_Xs[2][64];
    __shared__ int32_t s_dst[64];
    __shared__ int32_t s_src[64];

    if (a.tiles == nullptr || a.max_experts <= 0 || a.T <= 0 || out_fp8 == nullptr || out_sf == nullptr) { return; }
    const int ti = static_cast<int>(blockIdx.y);
    if (ti >= a.n_tiles) { return; }
    const int e  = static_cast<int>(a.tiles[3 * ti + 0]);
    const int c0 = static_cast<int>(a.tiles[3 * ti + 1]);
    const int m  = static_cast<int>(a.tiles[3 * ti + 2]);
    if (e < 0 || e >= a.max_experts || c0 < 0 || m <= 0 || m > 64 ||
        static_cast<int64_t>(c0) + static_cast<int64_t>(m) > static_cast<int64_t>(a.T)) {
        return;
    }
    const uint8_t * const exp_base =
        (a.w.experts != nullptr) ? a.w.experts[e] : (a.w.data + static_cast<uint64_t>(e) * a.w.expert_stride);
    if (exp_base == nullptr) { return; }

    const int tid   = static_cast<int>(threadIdx.x);
    const int n_in  = a.w.n_in;
    const int n_out = a.w.n_out;
    const int nb    = n_in >> 5;
    const int nk    = nb >> 1;

    if (tid < 64) {
        if (tid < m && c0 + tid < a.T) {
            const int32_t dc = (a.cols != nullptr) ? a.cols[c0 + tid] : (c0 + tid);
            if (dc >= 0) {
                const int32_t sr = (x_div > 1) ? (dc / x_div) : dc;
                if (sr >= 0 && (x_rows <= 0 || sr < x_rows)) {
                    s_dst[tid] = dc;
                    s_src[tid] = sr;
                } else {
                    s_dst[tid] = -1;
                    s_src[tid] = -1;
                }
            } else {
                s_dst[tid] = -1;
                s_src[tid] = -1;
            }
        } else {
            s_dst[tid] = -1;
            s_src[tid] = -1;
        }
    }
    __syncthreads();

    const int  warp        = tid >> 5;
    const int  lane        = tid & 31;
    const int  g           = lane >> 2;
    const int  t           = lane & 3;
    const int  w_row       = warp & 3;
    const int  w_col       = warp >> 2;
    const int  row0        = static_cast<int>(blockIdx.x) * 128;
    const bool tiny_m      = (m <= 16);
    const bool small_m     = (m <= 32);
    const int  c_base      = tiny_m ? 0 : (small_m ? (w_col * 16) : (w_col * 32));
    const int  n_tiles     = (m <= 8) ? 1 : (small_m ? 2 : 4);
    const bool active_warp = tiny_m ? true : (c_base < m);

    const int       w_rr  = tid >> 1;
    const int       w_bi  = tid & 1;
    const int       gr_w  = row0 + w_rr;
    const uint8_t * row_w = (gr_w < n_out) ? (exp_base + static_cast<size_t>(gr_w) * static_cast<size_t>(a.w.row_bytes))
                                           : nullptr;

    const int       x_tt     = tid >> 2;
    const int       x_q4     = tid & 3;
    const int32_t   x_row_id = (x_tt < m) ? s_src[x_tt] : -1;
    const bool      has_x    = (x_tt < m) && (x_row_id >= 0);
    const uint8_t * row_x    = has_x ? (x_fp8 + static_cast<size_t>(x_row_id) * static_cast<size_t>(n_in) + static_cast<size_t>(x_q4) * 16u)
                                     : nullptr;
    const uint8_t * row_xs   = (has_x && x_q4 < 2) ? (x_sf + static_cast<size_t>(x_row_id) * static_cast<size_t>(nb) + x_q4)
                                                   : nullptr;

    auto fetch_stage = [&](int b, uint4 & out_w, uint8_t & out_ws, uint8_t & out_wff, uint4 & out_x, uint8_t & out_xs) {
        if (row_w != nullptr) {
            const uint8_t * blk = row_w + static_cast<size_t>(b * 2 + w_bi) * 17u;
            split_mxfp4_ue8m0(__ldg(blk), out_ws, out_wff);
            out_w               = ldg_u128_mxfp4(blk);
        } else {
            out_ws  = 0u;
            out_wff = 0u;
            out_w   = make_uint4(0u, 0u, 0u, 0u);
        }
        if (row_x != nullptr) {
            out_x = *reinterpret_cast<const uint4 *>(row_x + static_cast<size_t>(b) * 64u);
        } else {
            out_x = make_uint4(0u, 0u, 0u, 0u);
        }
        if (row_xs != nullptr) {
            out_xs = row_xs[b * 2];
        } else {
            out_xs = 0u;
        }
    };

    auto store_stage = [&](int st, const uint4 & in_w, uint8_t in_ws, uint8_t in_wff, const uint4 & in_x, uint8_t in_xs) {
        *reinterpret_cast<uint4 *>(&sm_W[st][w_rr][w_bi * 4]) = in_w;
        reinterpret_cast<uint8_t *>(&sm_Ws[st][w_rr])[w_bi]   = in_ws;
        reinterpret_cast<uint8_t *>(&sm_Wff[st][w_rr])[w_bi]  = in_wff;
        *reinterpret_cast<uint4 *>(&sm_X[st][x_tt][x_q4 * 4]) = in_x;
        if (x_q4 < 2) { reinterpret_cast<uint8_t *>(&sm_Xs[st][x_tt])[x_q4] = in_xs; }
    };

    float acc[2][4][4];
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            acc[mi][ni][0] = 0.0f;
            acc[mi][ni][1] = 0.0f;
            acc[mi][ni][2] = 0.0f;
            acc[mi][ni][3] = 0.0f;
        }
    }

    if (nk > 0) {
        uint4   w0, x0;
        uint8_t ws0, wff0, xs0;
        fetch_stage(0, w0, ws0, wff0, x0, xs0);
        store_stage(0, w0, ws0, wff0, x0, xs0);
        __syncthreads();
    }

    int cur = 0;
    for (int b = 0; b < nk; ++b) {
        uint4   nw = make_uint4(0u, 0u, 0u, 0u), nx = make_uint4(0u, 0u, 0u, 0u);
        uint8_t nws = 0u, nwff = 0u, nxs = 0u;
        if (b + 1 < nk) { fetch_stage(b + 1, nw, nws, nwff, nx, nxs); }

        if (tiny_m) {
            const int      r_base = warp * 16;
            const uint32_t sfa0   = (t < 2) ? static_cast<uint32_t>(sm_Ws[cur][r_base + g + t * 8]) : 0u;
            const uint32_t sfb0   = (t == 0) ? static_cast<uint32_t>(sm_Xs[cur][g]) : 0u;
            const uint32_t sfb1   = (n_tiles > 1 && t == 0) ? static_cast<uint32_t>(sm_Xs[cur][8 + g]) : 0u;
            {
                const uint32_t w00   = sm_W[cur][r_base + 0 + g][t];
                const uint32_t w01   = sm_W[cur][r_base + 8 + g][t];
                const uint32_t a0[4] = {(w00 & 0x0f0f0f0fu) << 2, (w01 & 0x0f0f0f0fu) << 2,
                                        (w00 >> 2) & 0x3c3c3c3cu, (w01 >> 2) & 0x3c3c3c3cu};
                mma_w4a8_16832<0>(acc[0][0], a0, sm_X[cur][g][t], sm_X[cur][g][4 + t], sfa0, sfb0);
                if (n_tiles > 1) {
                    mma_w4a8_16832<0>(acc[0][1], a0, sm_X[cur][8 + g][t], sm_X[cur][8 + g][4 + t], sfa0, sfb1);
                }
                const bool ff0 = reinterpret_cast<const uint8_t *>(&sm_Wff[cur][r_base + 0 + g])[0] != 0u;
                const bool ff1 = reinterpret_cast<const uint8_t *>(&sm_Wff[cur][r_base + 8 + g])[0] != 0u;
                if (__any_sync(0xffffffffu, ff0 || ff1)) {
                    const uint32_t a_ex[4] = {ff0 ? a0[0] : 0u, ff1 ? a0[1] : 0u, ff0 ? a0[2] : 0u, ff1 ? a0[3] : 0u};
                    mma_w4a8_16832<0>(acc[0][0], a_ex, sm_X[cur][g][t], sm_X[cur][g][4 + t], sfa0, sfb0);
                    if (n_tiles > 1) {
                        mma_w4a8_16832<0>(acc[0][1], a_ex, sm_X[cur][8 + g][t], sm_X[cur][8 + g][4 + t], sfa0, sfb1);
                    }
                }
            }
            {
                const uint32_t w00   = sm_W[cur][r_base + 0 + g][4 + t];
                const uint32_t w01   = sm_W[cur][r_base + 8 + g][4 + t];
                const uint32_t a0[4] = {(w00 & 0x0f0f0f0fu) << 2, (w01 & 0x0f0f0f0fu) << 2,
                                        (w00 >> 2) & 0x3c3c3c3cu, (w01 >> 2) & 0x3c3c3c3cu};
                mma_w4a8_16832<1>(acc[0][0], a0, sm_X[cur][g][8 + t], sm_X[cur][g][12 + t], sfa0, sfb0);
                if (n_tiles > 1) {
                    mma_w4a8_16832<1>(acc[0][1], a0, sm_X[cur][8 + g][8 + t], sm_X[cur][8 + g][12 + t], sfa0, sfb1);
                }
                const bool ff0 = reinterpret_cast<const uint8_t *>(&sm_Wff[cur][r_base + 0 + g])[1] != 0u;
                const bool ff1 = reinterpret_cast<const uint8_t *>(&sm_Wff[cur][r_base + 8 + g])[1] != 0u;
                if (__any_sync(0xffffffffu, ff0 || ff1)) {
                    const uint32_t a_ex[4] = {ff0 ? a0[0] : 0u, ff1 ? a0[1] : 0u, ff0 ? a0[2] : 0u, ff1 ? a0[3] : 0u};
                    mma_w4a8_16832<1>(acc[0][0], a_ex, sm_X[cur][g][8 + t], sm_X[cur][g][12 + t], sfa0, sfb0);
                    if (n_tiles > 1) {
                        mma_w4a8_16832<1>(acc[0][1], a_ex, sm_X[cur][8 + g][8 + t], sm_X[cur][8 + g][12 + t], sfa0, sfb1);
                    }
                }
            }
        } else if (active_warp) {
            const int      r_base = w_row * 32;
            const uint32_t sfa0   = (t < 2) ? static_cast<uint32_t>(sm_Ws[cur][r_base + 0  + g + t * 8]) : 0u;
            const uint32_t sfa1   = (t < 2) ? static_cast<uint32_t>(sm_Ws[cur][r_base + 16 + g + t * 8]) : 0u;

            uint32_t sfb[4];
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                sfb[ni] = (ni < n_tiles && t == 0) ? static_cast<uint32_t>(sm_Xs[cur][c_base + ni * 8 + g]) : 0u;
            }

            {
                const uint32_t w00   = sm_W[cur][r_base + 0  + g][t];
                const uint32_t w01   = sm_W[cur][r_base + 8  + g][t];
                const uint32_t w10   = sm_W[cur][r_base + 16 + g][t];
                const uint32_t w11   = sm_W[cur][r_base + 24 + g][t];
                const uint32_t a0[4] = {(w00 & 0x0f0f0f0fu) << 2, (w01 & 0x0f0f0f0fu) << 2,
                                        (w00 >> 2) & 0x3c3c3c3cu, (w01 >> 2) & 0x3c3c3c3cu};
                const uint32_t a1[4] = {(w10 & 0x0f0f0f0fu) << 2, (w11 & 0x0f0f0f0fu) << 2,
                                        (w10 >> 2) & 0x3c3c3c3cu, (w11 >> 2) & 0x3c3c3c3cu};
                const bool f00 = reinterpret_cast<const uint8_t *>(&sm_Wff[cur][r_base + 0  + g])[0] != 0u;
                const bool f01 = reinterpret_cast<const uint8_t *>(&sm_Wff[cur][r_base + 8  + g])[0] != 0u;
                const bool f10 = reinterpret_cast<const uint8_t *>(&sm_Wff[cur][r_base + 16 + g])[0] != 0u;
                const bool f11 = reinterpret_cast<const uint8_t *>(&sm_Wff[cur][r_base + 24 + g])[0] != 0u;
                const bool any_ff = __any_sync(0xffffffffu, f00 || f01 || f10 || f11);
                #pragma unroll
                for (int ni = 0; ni < 4; ++ni) {
                    if (ni < n_tiles) {
                        const int      col = c_base + ni * 8 + g;
                        const uint32_t b0  = sm_X[cur][col][t];
                        const uint32_t b1  = sm_X[cur][col][4 + t];
                        mma_w4a8_16832<0>(acc[0][ni], a0, b0, b1, sfa0, sfb[ni]);
                        mma_w4a8_16832<0>(acc[1][ni], a1, b0, b1, sfa1, sfb[ni]);
                        if (any_ff) {
                            const uint32_t a0_ex[4] = {f00 ? a0[0] : 0u, f01 ? a0[1] : 0u, f00 ? a0[2] : 0u, f01 ? a0[3] : 0u};
                            const uint32_t a1_ex[4] = {f10 ? a1[0] : 0u, f11 ? a1[1] : 0u, f10 ? a1[2] : 0u, f11 ? a1[3] : 0u};
                            mma_w4a8_16832<0>(acc[0][ni], a0_ex, b0, b1, sfa0, sfb[ni]);
                            mma_w4a8_16832<0>(acc[1][ni], a1_ex, b0, b1, sfa1, sfb[ni]);
                        }
                    }
                }
            }
            {
                const uint32_t w00   = sm_W[cur][r_base + 0  + g][4 + t];
                const uint32_t w01   = sm_W[cur][r_base + 8  + g][4 + t];
                const uint32_t w10   = sm_W[cur][r_base + 16 + g][4 + t];
                const uint32_t w11   = sm_W[cur][r_base + 24 + g][4 + t];
                const uint32_t a0[4] = {(w00 & 0x0f0f0f0fu) << 2, (w01 & 0x0f0f0f0fu) << 2,
                                        (w00 >> 2) & 0x3c3c3c3cu, (w01 >> 2) & 0x3c3c3c3cu};
                const uint32_t a1[4] = {(w10 & 0x0f0f0f0fu) << 2, (w11 & 0x0f0f0f0fu) << 2,
                                        (w10 >> 2) & 0x3c3c3c3cu, (w11 >> 2) & 0x3c3c3c3cu};
                const bool f00 = reinterpret_cast<const uint8_t *>(&sm_Wff[cur][r_base + 0  + g])[1] != 0u;
                const bool f01 = reinterpret_cast<const uint8_t *>(&sm_Wff[cur][r_base + 8  + g])[1] != 0u;
                const bool f10 = reinterpret_cast<const uint8_t *>(&sm_Wff[cur][r_base + 16 + g])[1] != 0u;
                const bool f11 = reinterpret_cast<const uint8_t *>(&sm_Wff[cur][r_base + 24 + g])[1] != 0u;
                const bool any_ff = __any_sync(0xffffffffu, f00 || f01 || f10 || f11);
                #pragma unroll
                for (int ni = 0; ni < 4; ++ni) {
                    if (ni < n_tiles) {
                        const int      col = c_base + ni * 8 + g;
                        const uint32_t b0  = sm_X[cur][col][8 + t];
                        const uint32_t b1  = sm_X[cur][col][12 + t];
                        mma_w4a8_16832<1>(acc[0][ni], a0, b0, b1, sfa0, sfb[ni]);
                        mma_w4a8_16832<1>(acc[1][ni], a1, b0, b1, sfa1, sfb[ni]);
                        if (any_ff) {
                            const uint32_t a0_ex[4] = {f00 ? a0[0] : 0u, f01 ? a0[1] : 0u, f00 ? a0[2] : 0u, f01 ? a0[3] : 0u};
                            const uint32_t a1_ex[4] = {f10 ? a1[0] : 0u, f11 ? a1[1] : 0u, f10 ? a1[2] : 0u, f11 ? a1[3] : 0u};
                            mma_w4a8_16832<1>(acc[0][ni], a0_ex, b0, b1, sfa0, sfb[ni]);
                            mma_w4a8_16832<1>(acc[1][ni], a1_ex, b0, b1, sfa1, sfb[ni]);
                        }
                    }
                }
            }
        }

        if (b + 1 < nk) {
            const int nxt = cur ^ 1;
            store_stage(nxt, nw, nws, nwff, nx, nxs);
            __syncthreads();
            cur = nxt;
        }
    }

    const float alpha  = (a.epi == q4_epi_scale) ? a.alpha : 1.0f;
    const int   nb_out = n_out >> 5;

    if (tiny_m) {
        // 8x1 warp layout: pairs of warps (2*p, 2*p+1) own one 32-row MXFP8 block.
        // Reduce 16-row amax + nonfinite per warp in registers, merge across each pair in SMEM.
        __syncthreads();
        float * const    sm_amax = reinterpret_cast<float *>(&sm_X[0][0][0]);          // [8][16] = 512 B
        uint32_t * const sm_bad  = reinterpret_cast<uint32_t *>(sm_amax + 8 * 16);     // [8][16] = 512 B
        const int        gr_base = row0 + warp * 16;
        const int        blk_out = (row0 + (warp >> 1) * 32) >> 5;

        float    v0_r[2][2], v1_r[2][2];
        #pragma unroll
        for (int ni = 0; ni < 2; ++ni) {
            #pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int lc = ni * 8 + 2 * t + h;
                const float r0 = (gr_base + 0 + g < n_out) ? relu2_soft_clamp_f32(acc[0][ni][0 + h] * alpha, clamp_limit) : 0.0f;
                const float r1 = (gr_base + 8 + g < n_out) ? relu2_soft_clamp_f32(acc[0][ni][2 + h] * alpha, clamp_limit) : 0.0f;
                v0_r[ni][h] = r0;
                v1_r[ni][h] = r1;
                uint32_t bad = (!isfinite(r0) || !isfinite(r1)) ? 1u : 0u;
                bad |= __shfl_xor_sync(0xffffffffu, bad, 4);
                bad |= __shfl_xor_sync(0xffffffffu, bad, 8);
                bad |= __shfl_xor_sync(0xffffffffu, bad, 16);
                float amax = fmaxf(r0, r1);
                amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 4));
                amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 8));
                amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 16));
                if (g == 0 && lc < 16) {
                    sm_amax[warp * 16 + lc] = amax;
                    sm_bad[warp * 16 + lc]  = bad;
                }
            }
        }
        __syncthreads();

        const int w_lo = warp & ~1;
        const int w_hi = w_lo | 1;
        #pragma unroll
        for (int ni = 0; ni < 2; ++ni) {
            if (ni >= n_tiles) { break; }
            #pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int lc = ni * 8 + 2 * t + h;
                if (lc < m) {
                    const int32_t dc = s_dst[lc];
                    if (dc >= 0) {
                        const uint32_t bad = sm_bad[w_lo * 16 + lc] | sm_bad[w_hi * 16 + lc];
                        uint8_t * const dst = out_fp8 + static_cast<size_t>(dc) * static_cast<size_t>(n_out) +
                                              static_cast<size_t>(gr_base);
                        if (bad != 0u) {
                            if (gr_base + 0 + g < n_out) { dst[0 + g] = 0u; }
                            if (gr_base + 8 + g < n_out) { dst[8 + g] = 0u; }
                            if ((warp & 1) == 0 && g == 0 && blk_out < nb_out) {
                                out_sf[static_cast<size_t>(dc) * static_cast<size_t>(nb_out) + static_cast<size_t>(blk_out)] = 0xffu;
                            }
                        } else {
                            const float amax = fmaxf(sm_amax[w_lo * 16 + lc], sm_amax[w_hi * 16 + lc]);
                            uint8_t     sb   = 0u;
                            float       inv  = 0.0f;
                            calc_mxfp8_scale(amax, sb, inv);
                            const uint16_t p01 = cvt_f32x2_to_e4m3x2(v0_r[ni][h] * inv, v1_r[ni][h] * inv);
                            if (gr_base + 0 + g < n_out) { dst[0 + g] = static_cast<uint8_t>(p01 & 0xffu); }
                            if (gr_base + 8 + g < n_out) { dst[8 + g] = static_cast<uint8_t>(p01 >> 8); }
                            if ((warp & 1) == 0 && g == 0 && blk_out < nb_out) {
                                out_sf[static_cast<size_t>(dc) * static_cast<size_t>(nb_out) + static_cast<size_t>(blk_out)] = sb;
                            }
                        }
                    }
                }
            }
        }
        return;
    }

    if (!active_warp) { return; }

    // 4x2 warp layout: each warp owns exact 32 consecutive output rows (gr_base + 0..31).
    // Pure register-level 32-row MXFP8 requantization via 3 warp shuffles (0 SMEM, 0 barriers).
    const int gr_base = row0 + w_row * 32;
    const int blk_out = gr_base >> 5;
    #pragma unroll
    for (int ni = 0; ni < 4; ++ni) {
        if (ni >= n_tiles) { break; }
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int   lc = c_base + ni * 8 + 2 * t + h;
            const float v0 = (gr_base + 0  + g < n_out) ? relu2_soft_clamp_f32(acc[0][ni][0 + h] * alpha, clamp_limit) : 0.0f;
            const float v1 = (gr_base + 8  + g < n_out) ? relu2_soft_clamp_f32(acc[0][ni][2 + h] * alpha, clamp_limit) : 0.0f;
            const float v2 = (gr_base + 16 + g < n_out) ? relu2_soft_clamp_f32(acc[1][ni][0 + h] * alpha, clamp_limit) : 0.0f;
            const float v3 = (gr_base + 24 + g < n_out) ? relu2_soft_clamp_f32(acc[1][ni][2 + h] * alpha, clamp_limit) : 0.0f;

            uint32_t bad = (!isfinite(v0) || !isfinite(v1) || !isfinite(v2) || !isfinite(v3)) ? 1u : 0u;
            bad |= __shfl_xor_sync(0xffffffffu, bad, 4);
            bad |= __shfl_xor_sync(0xffffffffu, bad, 8);
            bad |= __shfl_xor_sync(0xffffffffu, bad, 16);

            float amax = fmaxf(fmaxf(v0, v1), fmaxf(v2, v3));
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 4));
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 8));
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 16));

            if (lc < m) {
                const int32_t dc = s_dst[lc];
                if (dc >= 0) {
                    uint8_t * const dst = out_fp8 + static_cast<size_t>(dc) * static_cast<size_t>(n_out) +
                                          static_cast<size_t>(gr_base);
                    if (bad != 0u) {
                        if (gr_base + 0  + g < n_out) { dst[0  + g] = 0u; }
                        if (gr_base + 8  + g < n_out) { dst[8  + g] = 0u; }
                        if (gr_base + 16 + g < n_out) { dst[16 + g] = 0u; }
                        if (gr_base + 24 + g < n_out) { dst[24 + g] = 0u; }
                        if (g == 0 && blk_out < nb_out) {
                            out_sf[static_cast<size_t>(dc) * static_cast<size_t>(nb_out) + static_cast<size_t>(blk_out)] = 0xffu;
                        }
                    } else {
                        uint8_t sb  = 0u;
                        float   inv = 0.0f;
                        calc_mxfp8_scale(amax, sb, inv);
                        const uint16_t p01 = cvt_f32x2_to_e4m3x2(v0 * inv, v1 * inv);
                        const uint16_t p23 = cvt_f32x2_to_e4m3x2(v2 * inv, v3 * inv);
                        if (gr_base + 0  + g < n_out) { dst[0  + g] = static_cast<uint8_t>(p01 & 0xffu); }
                        if (gr_base + 8  + g < n_out) { dst[8  + g] = static_cast<uint8_t>(p01 >> 8); }
                        if (gr_base + 16 + g < n_out) { dst[16 + g] = static_cast<uint8_t>(p23 & 0xffu); }
                        if (gr_base + 24 + g < n_out) { dst[24 + g] = static_cast<uint8_t>(p23 >> 8); }
                        if (g == 0 && blk_out < nb_out) {
                            out_sf[static_cast<size_t>(dc) * static_cast<size_t>(nb_out) + static_cast<size_t>(blk_out)] = sb;
                        }
                    }
                }
            }
        }
    }
#else
    (void) a; (void) x_div; (void) x_rows; (void) x_fp8; (void) x_sf;
    (void) out_fp8; (void) out_sf; (void) clamp_limit;
#endif
}

// -----------------------------------------------------------------------------------------------------------------
// 2. Single-pass fused W4A8 MXFP4 Grouped MoE Gate+Up+SwiGLU(+clamp) kernel (64 output rows x 64 cols)
//    Shares sm_X between Gate and Up, eliminates tmp_g/tmp_u DRAM writes/reads and separate SwiGLU launch,
//    and splits Gate (warps 0..3) / Up (warps 4..7) on m <= 16 for 0% warp waste.
// -----------------------------------------------------------------------------------------------------------------

__global__ __launch_bounds__(256, 2)
void mxfp4_w4a8_swiglu_64x64_k64_kernel(const q4a_mm a_g, const q4a_mm a_u, int32_t x_div,
                                        const uint8_t * __restrict__ x_fp8,
                                        const uint8_t * __restrict__ x_sf,
                                        float clamp_limit, bool merged_gu) {
#if Q4G_SM120A_DEV
    __shared__ __align__(16) uint32_t sm_W[2][128][8];
    __shared__ __align__(16) uint16_t sm_Ws[2][128];
    __shared__ __align__(16) uint16_t sm_Wff[2][128];
    __shared__ __align__(16) uint32_t sm_X[2][64][20];
    __shared__ __align__(16) uint16_t sm_Xs[2][64];
    __shared__ int32_t s_dst[64];
    __shared__ int32_t s_src[64];

    if (a_g.tiles == nullptr) { return; }
    const int ti = static_cast<int>(blockIdx.y);
    if (ti >= a_g.n_tiles) { return; }
    const int e  = static_cast<int>(a_g.tiles[3 * ti + 0]);
    const int c0 = static_cast<int>(a_g.tiles[3 * ti + 1]);
    const int m  = static_cast<int>(a_g.tiles[3 * ti + 2]);
    if (e < 0 || c0 < 0 || m <= 0 || m > 64) { return; }

    const uint8_t * exp_g = (a_g.w.experts != nullptr) ? a_g.w.experts[e]
                                                       : (a_g.w.data + static_cast<uint64_t>(e) * a_g.w.expert_stride);
    const uint8_t * exp_u = merged_gu
        ? exp_g
        : ((a_u.w.experts != nullptr) ? a_u.w.experts[e]
                                      : (a_u.w.data + static_cast<uint64_t>(e) * a_u.w.expert_stride));
    if (exp_g == nullptr || exp_u == nullptr) { return; }

    const int tid   = static_cast<int>(threadIdx.x);
    const int n_in  = a_g.w.n_in;
    const int n_out = merged_gu ? (a_g.w.n_out >> 1) : a_g.w.n_out;
    const int nb    = n_in >> 5;
    const int nk    = nb >> 1;

    if (tid < 64) {
        if (tid < m && c0 + tid < a_g.T) {
            const int32_t dc = (a_g.cols != nullptr) ? a_g.cols[c0 + tid] : (c0 + tid);
            if (dc >= 0) {
                s_dst[tid] = dc;
                s_src[tid] = (x_div > 1) ? (dc / x_div) : dc;
            } else {
                s_dst[tid] = -1;
                s_src[tid] = -1;
            }
        } else {
            s_dst[tid] = -1;
            s_src[tid] = -1;
        }
    }
    __syncthreads();

    const int  warp        = tid >> 5;
    const int  lane        = tid & 31;
    const int  g           = lane >> 2;
    const int  t           = lane & 3;
    const int  w_row       = warp & 3;
    const int  w_col       = warp >> 2;
    const int  row0        = static_cast<int>(blockIdx.x) * 64;
    const bool tiny_m      = (m <= 16);
    const bool small_m     = (m <= 32);
    const int  c_base      = tiny_m ? 0 : (small_m ? (w_col * 16) : (w_col * 32));
    const int  n_tiles     = (m <= 8) ? 1 : (small_m ? 2 : 4);
    const bool active_warp = tiny_m ? true : (c_base < m);

    // Threads 0..127 load 64 gate rows into sm_W[st][0..63]; threads 128..255 load 64 up rows into sm_W[st][64..127].
    const int       w_rr   = tid >> 1;
    const int       w_bi   = tid & 1;
    const bool      is_up  = (w_rr >= 64);
    const int       loc_r  = w_rr & 63;
    const int       gr_w   = row0 + loc_r;
    const uint64_t  rb_w   = is_up ? (merged_gu ? a_g.w.row_bytes : a_u.w.row_bytes) : a_g.w.row_bytes;
    const size_t    row_id = is_up ? static_cast<size_t>(merged_gu ? (n_out + gr_w) : gr_w) : static_cast<size_t>(gr_w);
    const uint8_t * row_w  = (gr_w < n_out) ? ((is_up ? exp_u : exp_g) + row_id * static_cast<size_t>(rb_w)) : nullptr;

    const int       x_tt     = tid >> 2;
    const int       x_q4     = tid & 3;
    const bool      has_x    = (x_tt < m);
    const int32_t   x_row_id = has_x ? s_src[x_tt] : 0;
    const uint8_t * row_x    = (has_x && x_row_id >= 0)
                                   ? (x_fp8 + static_cast<size_t>(x_row_id) * static_cast<size_t>(n_in) + static_cast<size_t>(x_q4) * 16u)
                                   : nullptr;
    const uint8_t * row_xs   = (has_x && x_row_id >= 0 && x_q4 < 2)
                                   ? (x_sf + static_cast<size_t>(x_row_id) * static_cast<size_t>(nb) + x_q4)
                                   : nullptr;

    auto fetch_stage = [&](int b, uint4 & out_w, uint8_t & out_ws, uint8_t & out_wff, uint4 & out_x, uint8_t & out_xs) {
        if (row_w != nullptr) {
            const uint8_t * blk = row_w + static_cast<size_t>(b * 2 + w_bi) * 17u;
            split_mxfp4_ue8m0(__ldg(blk), out_ws, out_wff);
            out_w               = ldg_u128_mxfp4(blk);
        } else {
            out_ws  = 0u;
            out_wff = 0u;
            out_w   = make_uint4(0u, 0u, 0u, 0u);
        }
        if (row_x != nullptr) {
            out_x = *reinterpret_cast<const uint4 *>(row_x + static_cast<size_t>(b) * 64u);
        } else {
            out_x = make_uint4(0u, 0u, 0u, 0u);
        }
        if (row_xs != nullptr) {
            out_xs = row_xs[b * 2];
        } else {
            out_xs = 0u;
        }
    };

    auto store_stage = [&](int st, const uint4 & in_w, uint8_t in_ws, uint8_t in_wff, const uint4 & in_x, uint8_t in_xs) {
        *reinterpret_cast<uint4 *>(&sm_W[st][w_rr][w_bi * 4]) = in_w;
        reinterpret_cast<uint8_t *>(&sm_Ws[st][w_rr])[w_bi]   = in_ws;
        reinterpret_cast<uint8_t *>(&sm_Wff[st][w_rr])[w_bi]  = in_wff;
        *reinterpret_cast<uint4 *>(&sm_X[st][x_tt][x_q4 * 4]) = in_x;
        if (x_q4 < 2) { reinterpret_cast<uint8_t *>(&sm_Xs[st][x_tt])[x_q4] = in_xs; }
    };

    float acc[2][4][4];
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            acc[mi][ni][0] = 0.0f;
            acc[mi][ni][1] = 0.0f;
            acc[mi][ni][2] = 0.0f;
            acc[mi][ni][3] = 0.0f;
        }
    }

    if (nk > 0) {
        uint4   w0, x0;
        uint8_t ws0, wff0, xs0;
        fetch_stage(0, w0, ws0, wff0, x0, xs0);
        store_stage(0, w0, ws0, wff0, x0, xs0);
        __syncthreads();
    }

    int cur = 0;
    for (int b = 0; b < nk; ++b) {
        uint4   nw = make_uint4(0u, 0u, 0u, 0u), nx = make_uint4(0u, 0u, 0u, 0u);
        uint8_t nws = 0u, nwff = 0u, nxs = 0u;
        if (b + 1 < nk) { fetch_stage(b + 1, nw, nws, nwff, nx, nxs); }

        if (tiny_m) {
            // Warps 0..3 compute Gate (sm_W[0..63]); warps 4..7 compute Up (sm_W[64..127]) -> 0% warp waste!
            const int      r_base = w_col * 64 + w_row * 16;
            const uint32_t sfa0   = (t < 2) ? static_cast<uint32_t>(sm_Ws[cur][r_base + g + t * 8]) : 0u;
            const uint32_t sfb0   = (t == 0) ? static_cast<uint32_t>(sm_Xs[cur][g]) : 0u;
            const uint32_t sfb1   = (n_tiles > 1 && t == 0) ? static_cast<uint32_t>(sm_Xs[cur][8 + g]) : 0u;
            {
                const uint32_t w00   = sm_W[cur][r_base + 0 + g][t];
                const uint32_t w01   = sm_W[cur][r_base + 8 + g][t];
                const uint32_t a0[4] = {(w00 & 0x0f0f0f0fu) << 2, (w01 & 0x0f0f0f0fu) << 2,
                                        (w00 >> 2) & 0x3c3c3c3cu, (w01 >> 2) & 0x3c3c3c3cu};
                mma_w4a8_16832<0>(acc[0][0], a0, sm_X[cur][g][t], sm_X[cur][g][4 + t], sfa0, sfb0);
                if (n_tiles > 1) {
                    mma_w4a8_16832<0>(acc[0][1], a0, sm_X[cur][8 + g][t], sm_X[cur][8 + g][4 + t], sfa0, sfb1);
                }
                const bool ff0 = reinterpret_cast<const uint8_t *>(&sm_Wff[cur][r_base + 0 + g])[0] != 0u;
                const bool ff1 = reinterpret_cast<const uint8_t *>(&sm_Wff[cur][r_base + 8 + g])[0] != 0u;
                if (__any_sync(0xffffffffu, ff0 || ff1)) {
                    const uint32_t a_ex[4] = {ff0 ? a0[0] : 0u, ff1 ? a0[1] : 0u, ff0 ? a0[2] : 0u, ff1 ? a0[3] : 0u};
                    mma_w4a8_16832<0>(acc[0][0], a_ex, sm_X[cur][g][t], sm_X[cur][g][4 + t], sfa0, sfb0);
                    if (n_tiles > 1) {
                        mma_w4a8_16832<0>(acc[0][1], a_ex, sm_X[cur][8 + g][t], sm_X[cur][8 + g][4 + t], sfa0, sfb1);
                    }
                }
            }
            {
                const uint32_t w00   = sm_W[cur][r_base + 0 + g][4 + t];
                const uint32_t w01   = sm_W[cur][r_base + 8 + g][4 + t];
                const uint32_t a0[4] = {(w00 & 0x0f0f0f0fu) << 2, (w01 & 0x0f0f0f0fu) << 2,
                                        (w00 >> 2) & 0x3c3c3c3cu, (w01 >> 2) & 0x3c3c3c3cu};
                mma_w4a8_16832<1>(acc[0][0], a0, sm_X[cur][g][8 + t], sm_X[cur][g][12 + t], sfa0, sfb0);
                if (n_tiles > 1) {
                    mma_w4a8_16832<1>(acc[0][1], a0, sm_X[cur][8 + g][8 + t], sm_X[cur][8 + g][12 + t], sfa0, sfb1);
                }
                const bool ff0 = reinterpret_cast<const uint8_t *>(&sm_Wff[cur][r_base + 0 + g])[1] != 0u;
                const bool ff1 = reinterpret_cast<const uint8_t *>(&sm_Wff[cur][r_base + 8 + g])[1] != 0u;
                if (__any_sync(0xffffffffu, ff0 || ff1)) {
                    const uint32_t a_ex[4] = {ff0 ? a0[0] : 0u, ff1 ? a0[1] : 0u, ff0 ? a0[2] : 0u, ff1 ? a0[3] : 0u};
                    mma_w4a8_16832<1>(acc[0][0], a_ex, sm_X[cur][g][8 + t], sm_X[cur][g][12 + t], sfa0, sfb0);
                    if (n_tiles > 1) {
                        mma_w4a8_16832<1>(acc[0][1], a_ex, sm_X[cur][8 + g][8 + t], sm_X[cur][8 + g][12 + t], sfa0, sfb1);
                    }
                }
            }
        } else if (active_warp) {
            const int      rg_base = w_row * 16;
            const int      ru_base = 64 + rg_base;
            const uint32_t sfa_g   = (t < 2) ? static_cast<uint32_t>(sm_Ws[cur][rg_base + g + t * 8]) : 0u;
            const uint32_t sfa_u   = (t < 2) ? static_cast<uint32_t>(sm_Ws[cur][ru_base + g + t * 8]) : 0u;

            uint32_t sfb[4];
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                sfb[ni] = (ni < n_tiles && t == 0) ? static_cast<uint32_t>(sm_Xs[cur][c_base + ni * 8 + g]) : 0u;
            }

            {
                const uint32_t wg0   = sm_W[cur][rg_base + 0 + g][t];
                const uint32_t wg1   = sm_W[cur][rg_base + 8 + g][t];
                const uint32_t wu0   = sm_W[cur][ru_base + 0 + g][t];
                const uint32_t wu1   = sm_W[cur][ru_base + 8 + g][t];
                const uint32_t ag[4] = {(wg0 & 0x0f0f0f0fu) << 2, (wg1 & 0x0f0f0f0fu) << 2,
                                        (wg0 >> 2) & 0x3c3c3c3cu, (wg1 >> 2) & 0x3c3c3c3cu};
                const uint32_t au[4] = {(wu0 & 0x0f0f0f0fu) << 2, (wu1 & 0x0f0f0f0fu) << 2,
                                        (wu0 >> 2) & 0x3c3c3c3cu, (wu1 >> 2) & 0x3c3c3c3cu};
                const bool fg0 = reinterpret_cast<const uint8_t *>(&sm_Wff[cur][rg_base + 0 + g])[0] != 0u;
                const bool fg1 = reinterpret_cast<const uint8_t *>(&sm_Wff[cur][rg_base + 8 + g])[0] != 0u;
                const bool fu0 = reinterpret_cast<const uint8_t *>(&sm_Wff[cur][ru_base + 0 + g])[0] != 0u;
                const bool fu1 = reinterpret_cast<const uint8_t *>(&sm_Wff[cur][ru_base + 8 + g])[0] != 0u;
                const bool any_ff = __any_sync(0xffffffffu, fg0 || fg1 || fu0 || fu1);
                #pragma unroll
                for (int ni = 0; ni < 4; ++ni) {
                    if (ni < n_tiles) {
                        const int      col = c_base + ni * 8 + g;
                        const uint32_t b0  = sm_X[cur][col][t];
                        const uint32_t b1  = sm_X[cur][col][4 + t];
                        mma_w4a8_16832<0>(acc[0][ni], ag, b0, b1, sfa_g, sfb[ni]);
                        mma_w4a8_16832<0>(acc[1][ni], au, b0, b1, sfa_u, sfb[ni]);
                        if (any_ff) {
                            const uint32_t ag_ex[4] = {fg0 ? ag[0] : 0u, fg1 ? ag[1] : 0u, fg0 ? ag[2] : 0u, fg1 ? ag[3] : 0u};
                            const uint32_t au_ex[4] = {fu0 ? au[0] : 0u, fu1 ? au[1] : 0u, fu0 ? au[2] : 0u, fu1 ? au[3] : 0u};
                            mma_w4a8_16832<0>(acc[0][ni], ag_ex, b0, b1, sfa_g, sfb[ni]);
                            mma_w4a8_16832<0>(acc[1][ni], au_ex, b0, b1, sfa_u, sfb[ni]);
                        }
                    }
                }
            }
            {
                const uint32_t wg0   = sm_W[cur][rg_base + 0 + g][4 + t];
                const uint32_t wg1   = sm_W[cur][rg_base + 8 + g][4 + t];
                const uint32_t wu0   = sm_W[cur][ru_base + 0 + g][4 + t];
                const uint32_t wu1   = sm_W[cur][ru_base + 8 + g][4 + t];
                const uint32_t ag[4] = {(wg0 & 0x0f0f0f0fu) << 2, (wg1 & 0x0f0f0f0fu) << 2,
                                        (wg0 >> 2) & 0x3c3c3c3cu, (wg1 >> 2) & 0x3c3c3c3cu};
                const uint32_t au[4] = {(wu0 & 0x0f0f0f0fu) << 2, (wu1 & 0x0f0f0f0fu) << 2,
                                        (wu0 >> 2) & 0x3c3c3c3cu, (wu1 >> 2) & 0x3c3c3c3cu};
                const bool fg0 = reinterpret_cast<const uint8_t *>(&sm_Wff[cur][rg_base + 0 + g])[1] != 0u;
                const bool fg1 = reinterpret_cast<const uint8_t *>(&sm_Wff[cur][rg_base + 8 + g])[1] != 0u;
                const bool fu0 = reinterpret_cast<const uint8_t *>(&sm_Wff[cur][ru_base + 0 + g])[1] != 0u;
                const bool fu1 = reinterpret_cast<const uint8_t *>(&sm_Wff[cur][ru_base + 8 + g])[1] != 0u;
                const bool any_ff = __any_sync(0xffffffffu, fg0 || fg1 || fu0 || fu1);
                #pragma unroll
                for (int ni = 0; ni < 4; ++ni) {
                    if (ni < n_tiles) {
                        const int      col = c_base + ni * 8 + g;
                        const uint32_t b0  = sm_X[cur][col][8 + t];
                        const uint32_t b1  = sm_X[cur][col][12 + t];
                        mma_w4a8_16832<1>(acc[0][ni], ag, b0, b1, sfa_g, sfb[ni]);
                        mma_w4a8_16832<1>(acc[1][ni], au, b0, b1, sfa_u, sfb[ni]);
                        if (any_ff) {
                            const uint32_t ag_ex[4] = {fg0 ? ag[0] : 0u, fg1 ? ag[1] : 0u, fg0 ? ag[2] : 0u, fg1 ? ag[3] : 0u};
                            const uint32_t au_ex[4] = {fu0 ? au[0] : 0u, fu1 ? au[1] : 0u, fu0 ? au[2] : 0u, fu1 ? au[3] : 0u};
                            mma_w4a8_16832<1>(acc[0][ni], ag_ex, b0, b1, sfa_g, sfb[ni]);
                            mma_w4a8_16832<1>(acc[1][ni], au_ex, b0, b1, sfa_u, sfb[ni]);
                        }
                    }
                }
            }
        }

        if (b + 1 < nk) {
            const int nxt = cur ^ 1;
            store_stage(nxt, nw, nws, nwff, nx, nxs);
            __syncthreads();
            cur = nxt;
        }
    }

    const float alpha_g = (a_g.epi == q4_epi_scale) ? a_g.alpha : 1.0f;
    const float alpha_u = merged_gu ? alpha_g : ((a_u.epi == q4_epi_scale) ? a_u.alpha : 1.0f);

    if (tiny_m) {
        __syncthreads();
        float * const sm_up = reinterpret_cast<float *>(&sm_X[0][0][0]);  // 64 x 16 float = 4 KiB
        const int     r0_l  = w_row * 16;
        if (w_col == 1) {
            #pragma unroll
            for (int ni = 0; ni < 2; ++ni) {
                if (ni >= n_tiles) { break; }
                #pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const int lc = ni * 8 + 2 * t + h;
                    if (lc < m) {
                        sm_up[(r0_l + 0 + g) * 16 + lc] = acc[0][ni][0 + h] * alpha_u;
                        sm_up[(r0_l + 8 + g) * 16 + lc] = acc[0][ni][2 + h] * alpha_u;
                    }
                }
            }
        }
        __syncthreads();
        if (w_col == 0) {
            const int gr_base = row0 + r0_l;
            #pragma unroll
            for (int ni = 0; ni < 2; ++ni) {
                if (ni >= n_tiles) { break; }
                #pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const int lc = ni * 8 + 2 * t + h;
                    if (lc < m) {
                        const int32_t dc = s_dst[lc];
                        if (dc >= 0) {
                            if (gr_base + 0 + g < n_out) {
                                const float gv = acc[0][ni][0 + h] * alpha_g;
                                const float uv = sm_up[(r0_l + 0 + g) * 16 + lc];
                                a_g.y[static_cast<size_t>(dc) * static_cast<size_t>(a_g.ldy) + static_cast<size_t>(gr_base + 0 + g)] =
                                    swiglu_clamp_f32(gv, uv, clamp_limit);
                            }
                            if (gr_base + 8 + g < n_out) {
                                const float gv = acc[0][ni][2 + h] * alpha_g;
                                const float uv = sm_up[(r0_l + 8 + g) * 16 + lc];
                                a_g.y[static_cast<size_t>(dc) * static_cast<size_t>(a_g.ldy) + static_cast<size_t>(gr_base + 8 + g)] =
                                    swiglu_clamp_f32(gv, uv, clamp_limit);
                            }
                        }
                    }
                }
            }
        }
        return;
    }

    if (!active_warp) { return; }

    const int gr_base = row0 + w_row * 16;
    #pragma unroll
    for (int ni = 0; ni < 4; ++ni) {
        if (ni >= n_tiles) { break; }
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int lc = c_base + ni * 8 + 2 * t + h;
            if (lc < m) {
                const int32_t dc = s_dst[lc];
                if (dc >= 0) {
                    if (gr_base + 0 + g < n_out) {
                        const float gv = acc[0][ni][0 + h] * alpha_g;
                        const float uv = acc[1][ni][0 + h] * alpha_u;
                        a_g.y[static_cast<size_t>(dc) * static_cast<size_t>(a_g.ldy) + static_cast<size_t>(gr_base + 0 + g)] =
                            swiglu_clamp_f32(gv, uv, clamp_limit);
                    }
                    if (gr_base + 8 + g < n_out) {
                        const float gv = acc[0][ni][2 + h] * alpha_g;
                        const float uv = acc[1][ni][2 + h] * alpha_u;
                        a_g.y[static_cast<size_t>(dc) * static_cast<size_t>(a_g.ldy) + static_cast<size_t>(gr_base + 8 + g)] =
                            swiglu_clamp_f32(gv, uv, clamp_limit);
                    }
                }
            }
        }
    }
#else
    (void) a_g; (void) a_u; (void) x_div; (void) x_fp8; (void) x_sf; (void) clamp_limit; (void) merged_gu;
#endif
}

// -----------------------------------------------------------------------------------------------------------------
// 3. Native sm_120a mxf4nvf4 (E2M1 x E2M1 + UE4M3 per-16 scale) kernels for T_NVFP4 (ik2 Mini-NVFP4 & dense)
// -----------------------------------------------------------------------------------------------------------------

// Interleaved K=64 activation layout in scratch:
//   HILO=true : out_fp4[row][k64 * 64 + 0..31 = hi, 32..63 = lo], out_sf[row][k64 * 8 + 0..3 = hi, 4..7 = lo], out_rsc[row]
//   HILO=false: out_fp4[row][k64 * 32 + 0..31 = hi],              out_sf[row][k64 * 4 + 0..3 = hi],              out_rsc[row]
template <bool HILO>
__global__ __launch_bounds__(256)
void quant_f32_to_nvfp4_kernel(const float * __restrict__ x, int32_t x_stride, int32_t n_rows, int32_t n_in,
                               const int32_t * __restrict__ cols,
                               const int32_t * __restrict__ tiles, int32_t n_tiles,
                               uint8_t * __restrict__ out_fp4, uint8_t * __restrict__ out_sf,
                               float * __restrict__ out_rsc) {
#if Q4G_SM120A_DEV
    __shared__ float    sm_red[8];
    __shared__ uint32_t sm_bad[8];

    int row = static_cast<int>(blockIdx.x);
    if (tiles != nullptr) {
        const int ti = static_cast<int>(blockIdx.y);
        if (ti >= n_tiles) { return; }
        const int e  = static_cast<int>(tiles[3 * ti + 0]);
        const int c0 = static_cast<int>(tiles[3 * ti + 1]);
        const int m  = static_cast<int>(tiles[3 * ti + 2]);
        if (e < 0 || c0 < 0 || m <= 0 || row >= m || c0 + row >= n_rows) { return; }
        row = c0 + row;
    } else if (row >= n_rows) {
        return;
    }
    const int src_row = (cols != nullptr) ? cols[row] : row;
    if (src_row < 0) {
        if (threadIdx.x == 0) { out_rsc[row] = 0.0f; }
        return;
    }
    const int      tid   = static_cast<int>(threadIdx.x);
    const int      warp  = tid >> 5;
    const int      lane  = tid & 31;
    const uint32_t pmask = 0x3u << (tid & 30);
    const float *  xr    = x + static_cast<size_t>(src_row) * static_cast<size_t>(x_stride);

    // Pass 1: per-row global max and non-finite detection so every 16-block sits cleanly in UE4M3 normal range.
    float    rmax = 0.0f;
    uint32_t rbad = 0u;
    for (int i = tid * 8; i < n_in; i += 256 * 8) {
        float4 f0, f1;
        load_f32x8(xr + i, f0, f1);
        if (any_nonfinite_f32x8(f0, f1)) {
            rbad = 1u;
        } else {
            rmax = fmaxf(rmax, amax_f32x8(f0, f1));
        }
    }
    rmax = fmaxf(rmax, __shfl_xor_sync(0xffffffffu, rmax, 16));
    rmax = fmaxf(rmax, __shfl_xor_sync(0xffffffffu, rmax, 8));
    rmax = fmaxf(rmax, __shfl_xor_sync(0xffffffffu, rmax, 4));
    rmax = fmaxf(rmax, __shfl_xor_sync(0xffffffffu, rmax, 2));
    rmax = fmaxf(rmax, __shfl_xor_sync(0xffffffffu, rmax, 1));
    rbad = __any_sync(0xffffffffu, rbad != 0u) ? 1u : 0u;
    if (lane == 0) {
        sm_red[warp] = rmax;
        sm_bad[warp] = rbad;
    }
    __syncthreads();
    if (tid == 0) {
        float    gmax = sm_red[0];
        uint32_t gbad = sm_bad[0];
        #pragma unroll
        for (int w = 1; w < 8; ++w) {
            gmax = fmaxf(gmax, sm_red[w]);
            gbad |= sm_bad[w];
        }
        float rsc = 0.0f;
        float inv = 0.0f;
        calc_nvfp4_row_norm(gmax, gbad != 0u, rsc, inv);
        out_rsc[row] = rsc;
        sm_red[0]    = inv;
    }
    __syncthreads();

    const float row_inv = sm_red[0];
    const int   nb16    = n_in >> 4;
    const int   pair    = tid >> 1;
    const int   hl      = tid & 1;

    uint8_t * const od = out_fp4 + static_cast<size_t>(row) * static_cast<size_t>(HILO ? n_in : (n_in >> 1));
    uint8_t * const os = out_sf + static_cast<size_t>(row) * static_cast<size_t>(HILO ? (n_in >> 3) : (n_in >> 4));

    // Pass 2: 2 threads per 16-element block (8 floats/thread).
    for (int b = pair; b < nb16; b += 128) {
        const int    k64   = b >> 2;
        const int    sub   = b & 3;
        const size_t d_off = static_cast<size_t>(k64) * (HILO ? 64u : 32u) + static_cast<size_t>(sub) * 8u + static_cast<size_t>(hl) * 4u;
        const size_t s_off = static_cast<size_t>(k64) * (HILO ? 8u : 4u) + static_cast<size_t>(sub);

        if (row_inv == 0.0f) {
            *reinterpret_cast<uint32_t *>(od + d_off) = 0u;
            if (hl == 0) { os[s_off] = 0u; }
            if constexpr (HILO) {
                *reinterpret_cast<uint32_t *>(od + d_off + 32u) = 0u;
                if (hl == 0) { os[s_off + 4u] = 0u; }
            }
            continue;
        }

        float4 f0, f1;
        load_f32x8(xr + static_cast<size_t>(b) * 16u + static_cast<size_t>(hl) * 8u, f0, f1);
        f0.x *= row_inv; f0.y *= row_inv; f0.z *= row_inv; f0.w *= row_inv;
        f1.x *= row_inv; f1.y *= row_inv; f1.z *= row_inv; f1.w *= row_inv;

        float amax_hi = amax_f32x8(f0, f1);
        amax_hi       = fmaxf(amax_hi, __shfl_xor_sync(pmask, amax_hi, 1));

        const uint8_t  sb_hi  = cvt_f32_to_ue4m3(amax_hi * (1.0f / 6.0f));
        const float    s_hi   = ue4m3_to_f32(sb_hi);
        const float    inv_hi = (s_hi > 0.0f) ? (1.0f / s_hi) : 0.0f;
        const uint32_t pk_hi  = cvt_f32x8_to_e2m1x8(f0, f1, inv_hi);

        *reinterpret_cast<uint32_t *>(od + d_off) = pk_hi;
        if (hl == 0) { os[s_off] = sb_hi; }

        if constexpr (HILO) {
            sub_e2m1x8_f32x8(f0, f1, pk_hi, s_hi);
            float amax_lo = amax_f32x8(f0, f1);
            amax_lo       = fmaxf(amax_lo, __shfl_xor_sync(pmask, amax_lo, 1));

            const uint8_t  sb_lo  = cvt_f32_to_ue4m3(amax_lo * (1.0f / 6.0f));
            const float    s_lo   = ue4m3_to_f32(sb_lo);
            const float    inv_lo = (s_lo > 0.0f) ? (1.0f / s_lo) : 0.0f;
            const uint32_t pk_lo  = cvt_f32x8_to_e2m1x8(f0, f1, inv_lo);

            *reinterpret_cast<uint32_t *>(od + d_off + 32u) = pk_lo;
            if (hl == 0) { os[s_off + 4u] = sb_lo; }
        }
    }
#else
    (void) x; (void) x_stride; (void) n_rows; (void) n_in; (void) cols; (void) tiles; (void) n_tiles;
    (void) out_fp4; (void) out_sf; (void) out_rsc;
#endif
}

// Dedicated 64x16x64 native mxf4nvf4 kernel for m <= 16 (4 warps x 16 rows = 0% warp waste).
template <bool GROUPED, bool HILO>
__global__ __launch_bounds__(128, 4)
void nvfp4_mxf4nvf4_64x16_k64_kernel(const q4a_mm a, int32_t x_div, bool compact_x,
                                     const uint8_t * __restrict__ x_fp4,
                                     const uint8_t * __restrict__ x_sf,
                                     const float * __restrict__ x_rsc) {
#if Q4G_SM120A_DEV
    constexpr int X_STR  = HILO ? 20 : 12;
    constexpr int XS_CNT = HILO ? 2 : 1;
    __shared__ __align__(16) uint32_t sm_W[2][64][8];
    __shared__ __align__(16) uint32_t sm_Ws[2][64];
    __shared__ __align__(16) uint32_t sm_Ws_ex[2][64];
    __shared__ __align__(16) uint32_t sm_X[2][16][X_STR];
    __shared__ __align__(16) uint32_t sm_Xs[2][16][XS_CNT];
    __shared__ int32_t s_dst[16];
    __shared__ int32_t s_src[16];
    __shared__ float   s_csc[16];
    __shared__ float   s_rsc[16];

    const int tid   = static_cast<int>(threadIdx.x);
    const int n_in  = a.w.n_in;
    const int n_out = a.w.n_out;
    const int nk    = n_in >> 6;  // number of K=64 T_NVFP4 blocks

    const uint8_t * exp_base = nullptr;
    int             m        = 0;
    int             c0       = 0;

    if constexpr (GROUPED) {
        if (a.tiles == nullptr) { return; }
        const int ti = static_cast<int>(blockIdx.y);
        if (ti >= a.n_tiles) { return; }
        const int e = static_cast<int>(a.tiles[3 * ti + 0]);
        c0          = static_cast<int>(a.tiles[3 * ti + 1]);
        m           = static_cast<int>(a.tiles[3 * ti + 2]);
        if (e < 0 || c0 < 0 || m <= 0 || m > 16) { return; }
        exp_base = (a.w.experts != nullptr) ? a.w.experts[e]
                                            : (a.w.data + static_cast<uint64_t>(e) * a.w.expert_stride);
        if (exp_base == nullptr) { return; }
    } else {
        c0       = static_cast<int>(blockIdx.y) * 16;
        m        = (a.T - c0 < 16) ? (a.T - c0) : 16;
        if (m <= 0) { return; }
        exp_base = a.w.data;
        if (exp_base == nullptr) { return; }
    }

    if (tid < 16) {
        if (tid < m && (!GROUPED || c0 + tid < a.T)) {
            const int32_t dc = (GROUPED && a.cols != nullptr) ? a.cols[c0 + tid] : (c0 + tid);
            if (dc >= 0) {
                const int32_t sr = (GROUPED && compact_x) ? (c0 + tid) : ((GROUPED && x_div > 1) ? (dc / x_div) : dc);
                s_dst[tid]       = dc;
                s_src[tid]       = sr;
                s_csc[tid]       = (a.epi == q4_epi_col && a.col_scale != nullptr) ? __ldg(&a.col_scale[c0 + tid]) : 1.0f;
                s_rsc[tid]       = (sr >= 0) ? __ldg(&x_rsc[sr]) : 0.0f;
            } else {
                s_dst[tid] = -1;
                s_src[tid] = -1;
                s_csc[tid] = 0.0f;
                s_rsc[tid] = 0.0f;
            }
        } else {
            s_dst[tid] = -1;
            s_src[tid] = -1;
            s_csc[tid] = 0.0f;
            s_rsc[tid] = 0.0f;
        }
    }
    __syncthreads();

    const int warp    = tid >> 5;
    const int lane    = tid & 31;
    const int g       = lane >> 2;
    const int t       = lane & 3;
    const int row0    = static_cast<int>(blockIdx.x) * 64;
    const int r_base  = warp * 16;
    const int n_tiles = (m <= 8) ? 1 : 2;

    const int       w_rr  = tid >> 1;
    const int       w_bi  = tid & 1;  // 0: sub-blocks 0,1 (+ scales); 1: sub-blocks 2,3
    const int       gr_w  = row0 + w_rr;
    const uint8_t * row_w = (gr_w < n_out) ? (exp_base + static_cast<size_t>(gr_w) * static_cast<size_t>(a.w.row_bytes))
                                           : nullptr;

    const int       x_tt      = tid >> 2;
    const int       x_q4      = tid & 3;
    const int32_t   x_row_id  = (x_tt < m) ? s_src[x_tt] : 0;
    const bool      has_x     = (x_tt < m) && (x_row_id >= 0) && (HILO || x_q4 < 2);
    const size_t    x_row_b   = static_cast<size_t>(HILO ? n_in : (n_in >> 1));
    const size_t    xs_row_b  = static_cast<size_t>(HILO ? (n_in >> 3) : (n_in >> 4));
    const uint8_t * row_x     = has_x ? (x_fp4 + static_cast<size_t>(x_row_id) * x_row_b + static_cast<size_t>(x_q4) * 16u)
                                      : nullptr;
    const uint8_t * row_xs    = (x_tt < m && x_row_id >= 0 && x_q4 < XS_CNT)
                                    ? (x_sf + static_cast<size_t>(x_row_id) * xs_row_b + static_cast<size_t>(x_q4) * 4u)
                                    : nullptr;

    auto fetch_stage = [&](int b, uint4 & out_w, uint32_t & out_ws, uint32_t & out_ws_ex,
                           uint4 & out_x, uint32_t & out_xs) {
        if (row_w != nullptr) {
            const uint8_t * blk = row_w + static_cast<size_t>(b) * 36u;
            if (w_bi == 0) {
                split_nvfp4_ue4m3x4(ldg_u32_safe(blk), out_ws, out_ws_ex);
            } else {
                out_ws    = 0u;
                out_ws_ex = 0u;
            }
            const uint8_t * qs  = blk + 4u + static_cast<size_t>(w_bi) * 16u;
            const uint32_t  q0  = ldg_u32_safe(qs + 0);
            const uint32_t  q1  = ldg_u32_safe(qs + 4);
            const uint32_t  q2  = ldg_u32_safe(qs + 8);
            const uint32_t  q3  = ldg_u32_safe(qs + 12);
            deinterleave_nvfp4_sb(q0, q1, out_w.x, out_w.y);
            deinterleave_nvfp4_sb(q2, q3, out_w.z, out_w.w);
        } else {
            out_ws    = 0u;
            out_ws_ex = 0u;
            out_w     = make_uint4(0u, 0u, 0u, 0u);
        }
        if (row_x != nullptr) {
            out_x = *reinterpret_cast<const uint4 *>(row_x + static_cast<size_t>(b) * (HILO ? 64u : 32u));
        } else {
            out_x = make_uint4(0u, 0u, 0u, 0u);
        }
        if (row_xs != nullptr) {
            out_xs = *reinterpret_cast<const uint32_t *>(row_xs + static_cast<size_t>(b) * (HILO ? 8u : 4u));
        } else {
            out_xs = 0u;
        }
    };

    auto store_stage = [&](int st, const uint4 & in_w, uint32_t in_ws, uint32_t in_ws_ex,
                           const uint4 & in_x, uint32_t in_xs) {
        *reinterpret_cast<uint4 *>(&sm_W[st][w_rr][w_bi * 4]) = in_w;
        if (w_bi == 0) {
            sm_Ws[st][w_rr]    = in_ws;
            sm_Ws_ex[st][w_rr] = in_ws_ex;
        }
        if (x_tt < 16) {
            if (HILO || x_q4 < 2) {
                *reinterpret_cast<uint4 *>(&sm_X[st][x_tt][x_q4 * 4]) = in_x;
            }
            if (x_q4 < XS_CNT) { sm_Xs[st][x_tt][x_q4] = in_xs; }
        }
    };

    float acc[2][4];
    #pragma unroll
    for (int ni = 0; ni < 2; ++ni) {
        acc[ni][0] = 0.0f;
        acc[ni][1] = 0.0f;
        acc[ni][2] = 0.0f;
        acc[ni][3] = 0.0f;
    }

    if (nk > 0) {
        uint4    w0, x0;
        uint32_t ws0, ws_ex0, xs0;
        fetch_stage(0, w0, ws0, ws_ex0, x0, xs0);
        store_stage(0, w0, ws0, ws_ex0, x0, xs0);
        __syncthreads();
    }

    int cur = 0;
    for (int b = 0; b < nk; ++b) {
        uint4    nw = make_uint4(0u, 0u, 0u, 0u), nx = make_uint4(0u, 0u, 0u, 0u);
        uint32_t nws = 0u, nws_ex = 0u, nxs = 0u;
        if (b + 1 < nk) { fetch_stage(b + 1, nw, nws, nws_ex, nx, nxs); }

        const uint32_t sfa0    = (t < 2) ? sm_Ws[cur][r_base + g + t * 8] : 0u;
        const uint32_t sfa0_ex = (t < 2) ? sm_Ws_ex[cur][r_base + g + t * 8] : 0u;
        const bool     any_ff  = __any_sync(0xffffffffu, sfa0_ex != 0u);
        const uint32_t a0[4]   = {sm_W[cur][r_base + 0 + g][t], sm_W[cur][r_base + 8 + g][t],
                                  sm_W[cur][r_base + 0 + g][4 + t], sm_W[cur][r_base + 8 + g][4 + t]};

        const uint32_t sfb0_hi = (t == 0) ? sm_Xs[cur][g][0] : 0u;
        mma_nvf4_16864(acc[0], a0, sm_X[cur][g][t], sm_X[cur][g][4 + t], sfa0, sfb0_hi);
        if (any_ff) {
            mma_nvf4_16864(acc[0], a0, sm_X[cur][g][t], sm_X[cur][g][4 + t], sfa0_ex, sfb0_hi);
        }
        if constexpr (HILO) {
            const uint32_t sfb0_lo = (t == 0) ? sm_Xs[cur][g][1] : 0u;
            mma_nvf4_16864(acc[0], a0, sm_X[cur][g][8 + t], sm_X[cur][g][12 + t], sfa0, sfb0_lo);
            if (any_ff) {
                mma_nvf4_16864(acc[0], a0, sm_X[cur][g][8 + t], sm_X[cur][g][12 + t], sfa0_ex, sfb0_lo);
            }
        }
        if (n_tiles > 1) {
            const uint32_t sfb1_hi = (t == 0) ? sm_Xs[cur][8 + g][0] : 0u;
            mma_nvf4_16864(acc[1], a0, sm_X[cur][8 + g][t], sm_X[cur][8 + g][4 + t], sfa0, sfb1_hi);
            if (any_ff) {
                mma_nvf4_16864(acc[1], a0, sm_X[cur][8 + g][t], sm_X[cur][8 + g][4 + t], sfa0_ex, sfb1_hi);
            }
            if constexpr (HILO) {
                const uint32_t sfb1_lo = (t == 0) ? sm_Xs[cur][8 + g][1] : 0u;
                mma_nvf4_16864(acc[1], a0, sm_X[cur][8 + g][8 + t], sm_X[cur][8 + g][12 + t], sfa0, sfb1_lo);
                if (any_ff) {
                    mma_nvf4_16864(acc[1], a0, sm_X[cur][8 + g][8 + t], sm_X[cur][8 + g][12 + t], sfa0_ex, sfb1_lo);
                }
            }
        }

        if (b + 1 < nk) {
            const int nxt = cur ^ 1;
            store_stage(nxt, nw, nws, nws_ex, nx, nxs);
            __syncthreads();
            cur = nxt;
        }
    }

    const int gr_base = row0 + r_base;
    #pragma unroll
    for (int ni = 0; ni < 2; ++ni) {
        if (ni >= n_tiles) { break; }
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int lc = ni * 8 + 2 * t + h;
            if (lc < m) {
                const int32_t dc = s_dst[lc];
                if (dc >= 0) {
                    const float csc = s_csc[lc];
                    const float rsc = s_rsc[lc];
                    if (gr_base + 0 + g < n_out) { store_epilogue(a, gr_base + 0 + g, dc, csc, acc[ni][0 + h] * rsc); }
                    if (gr_base + 8 + g < n_out) { store_epilogue(a, gr_base + 8 + g, dc, csc, acc[ni][2 + h] * rsc); }
                }
            }
        }
    }
#else
    (void) a; (void) x_div; (void) compact_x; (void) x_fp4; (void) x_sf; (void) x_rsc;
#endif
}

// Double-buffered 128x64x64 native mxf4nvf4 GEMM for T_NVFP4 with 8x1 zero-warp-waste remap on m <= 16.
template <bool GROUPED, bool HILO>
__global__ __launch_bounds__(256, 2)
void nvfp4_mxf4nvf4_128x64_k64_kernel(const q4a_mm a, int32_t x_div, bool compact_x,
                                      const uint8_t * __restrict__ x_fp4,
                                      const uint8_t * __restrict__ x_sf,
                                      const float * __restrict__ x_rsc) {
#if Q4G_SM120A_DEV
    constexpr int X_STR  = HILO ? 20 : 12;
    constexpr int XS_CNT = HILO ? 2 : 1;
    __shared__ __align__(16) uint32_t sm_W[2][128][8];
    __shared__ __align__(16) uint32_t sm_Ws[2][128];
    __shared__ __align__(16) uint32_t sm_Ws_ex[2][128];
    __shared__ __align__(16) uint32_t sm_X[2][64][X_STR];
    __shared__ __align__(16) uint32_t sm_Xs[2][64][XS_CNT];
    __shared__ int32_t s_dst[64];
    __shared__ int32_t s_src[64];
    __shared__ float   s_csc[64];
    __shared__ float   s_rsc[64];

    const int tid   = static_cast<int>(threadIdx.x);
    const int n_in  = a.w.n_in;
    const int n_out = a.w.n_out;
    const int nk    = n_in >> 6;

    const uint8_t * exp_base = nullptr;
    int             m        = 0;
    int             c0       = 0;

    if constexpr (GROUPED) {
        if (a.tiles == nullptr) { return; }
        const int ti = static_cast<int>(blockIdx.y);
        if (ti >= a.n_tiles) { return; }
        const int e = static_cast<int>(a.tiles[3 * ti + 0]);
        c0          = static_cast<int>(a.tiles[3 * ti + 1]);
        m           = static_cast<int>(a.tiles[3 * ti + 2]);
        if (e < 0 || c0 < 0 || m <= 0 || m > 64) { return; }
        exp_base = (a.w.experts != nullptr) ? a.w.experts[e]
                                            : (a.w.data + static_cast<uint64_t>(e) * a.w.expert_stride);
        if (exp_base == nullptr) { return; }
    } else {
        c0       = static_cast<int>(blockIdx.y) * 64;
        m        = (a.T - c0 < 64) ? (a.T - c0) : 64;
        if (m <= 0) { return; }
        exp_base = a.w.data;
        if (exp_base == nullptr) { return; }
    }

    if (tid < 64) {
        if (tid < m && (!GROUPED || c0 + tid < a.T)) {
            const int32_t dc = (GROUPED && a.cols != nullptr) ? a.cols[c0 + tid] : (c0 + tid);
            if (dc >= 0) {
                const int32_t sr = (GROUPED && compact_x) ? (c0 + tid) : ((GROUPED && x_div > 1) ? (dc / x_div) : dc);
                s_dst[tid]       = dc;
                s_src[tid]       = sr;
                s_csc[tid]       = (a.epi == q4_epi_col && a.col_scale != nullptr) ? __ldg(&a.col_scale[c0 + tid]) : 1.0f;
                s_rsc[tid]       = (sr >= 0) ? __ldg(&x_rsc[sr]) : 0.0f;
            } else {
                s_dst[tid] = -1;
                s_src[tid] = -1;
                s_csc[tid] = 0.0f;
                s_rsc[tid] = 0.0f;
            }
        } else {
            s_dst[tid] = -1;
            s_src[tid] = -1;
            s_csc[tid] = 0.0f;
            s_rsc[tid] = 0.0f;
        }
    }
    __syncthreads();

    const int  warp        = tid >> 5;
    const int  lane        = tid & 31;
    const int  g           = lane >> 2;
    const int  t           = lane & 3;
    const int  w_row       = warp & 3;
    const int  w_col       = warp >> 2;
    const int  row0        = static_cast<int>(blockIdx.x) * 128;
    const bool tiny_m      = (m <= 16);
    const bool small_m     = (m <= 32);
    const int  c_base      = tiny_m ? 0 : (small_m ? (w_col * 16) : (w_col * 32));
    const int  n_tiles     = (m <= 8) ? 1 : (small_m ? 2 : 4);
    const bool active_warp = tiny_m ? true : (c_base < m);

    const int       w_rr  = tid >> 1;
    const int       w_bi  = tid & 1;
    const int       gr_w  = row0 + w_rr;
    const uint8_t * row_w = (gr_w < n_out) ? (exp_base + static_cast<size_t>(gr_w) * static_cast<size_t>(a.w.row_bytes))
                                           : nullptr;

    const int       x_tt      = tid >> 2;
    const int       x_q4      = tid & 3;
    const int32_t   x_row_id  = (x_tt < m) ? s_src[x_tt] : 0;
    const bool      has_x     = (x_tt < m) && (x_row_id >= 0) && (HILO || x_q4 < 2);
    const size_t    x_row_b   = static_cast<size_t>(HILO ? n_in : (n_in >> 1));
    const size_t    xs_row_b  = static_cast<size_t>(HILO ? (n_in >> 3) : (n_in >> 4));
    const uint8_t * row_x     = has_x ? (x_fp4 + static_cast<size_t>(x_row_id) * x_row_b + static_cast<size_t>(x_q4) * 16u)
                                      : nullptr;
    const uint8_t * row_xs    = (x_tt < m && x_row_id >= 0 && x_q4 < XS_CNT)
                                    ? (x_sf + static_cast<size_t>(x_row_id) * xs_row_b + static_cast<size_t>(x_q4) * 4u)
                                    : nullptr;

    auto fetch_stage = [&](int b, uint4 & out_w, uint32_t & out_ws, uint32_t & out_ws_ex,
                           uint4 & out_x, uint32_t & out_xs) {
        if (row_w != nullptr) {
            const uint8_t * blk = row_w + static_cast<size_t>(b) * 36u;
            if (w_bi == 0) {
                split_nvfp4_ue4m3x4(ldg_u32_safe(blk), out_ws, out_ws_ex);
            } else {
                out_ws    = 0u;
                out_ws_ex = 0u;
            }
            const uint8_t * qs  = blk + 4u + static_cast<size_t>(w_bi) * 16u;
            const uint32_t  q0  = ldg_u32_safe(qs + 0);
            const uint32_t  q1  = ldg_u32_safe(qs + 4);
            const uint32_t  q2  = ldg_u32_safe(qs + 8);
            const uint32_t  q3  = ldg_u32_safe(qs + 12);
            deinterleave_nvfp4_sb(q0, q1, out_w.x, out_w.y);
            deinterleave_nvfp4_sb(q2, q3, out_w.z, out_w.w);
        } else {
            out_ws    = 0u;
            out_ws_ex = 0u;
            out_w     = make_uint4(0u, 0u, 0u, 0u);
        }
        if (row_x != nullptr) {
            out_x = *reinterpret_cast<const uint4 *>(row_x + static_cast<size_t>(b) * (HILO ? 64u : 32u));
        } else {
            out_x = make_uint4(0u, 0u, 0u, 0u);
        }
        if (row_xs != nullptr) {
            out_xs = *reinterpret_cast<const uint32_t *>(row_xs + static_cast<size_t>(b) * (HILO ? 8u : 4u));
        } else {
            out_xs = 0u;
        }
    };

    auto store_stage = [&](int st, const uint4 & in_w, uint32_t in_ws, uint32_t in_ws_ex,
                           const uint4 & in_x, uint32_t in_xs) {
        *reinterpret_cast<uint4 *>(&sm_W[st][w_rr][w_bi * 4]) = in_w;
        if (w_bi == 0) {
            sm_Ws[st][w_rr]    = in_ws;
            sm_Ws_ex[st][w_rr] = in_ws_ex;
        }
        if (HILO || x_q4 < 2) {
            *reinterpret_cast<uint4 *>(&sm_X[st][x_tt][x_q4 * 4]) = in_x;
        }
        if (x_q4 < XS_CNT) { sm_Xs[st][x_tt][x_q4] = in_xs; }
    };

    float acc[2][4][4];
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            acc[mi][ni][0] = 0.0f;
            acc[mi][ni][1] = 0.0f;
            acc[mi][ni][2] = 0.0f;
            acc[mi][ni][3] = 0.0f;
        }
    }

    if (nk > 0) {
        uint4    w0, x0;
        uint32_t ws0, ws_ex0, xs0;
        fetch_stage(0, w0, ws0, ws_ex0, x0, xs0);
        store_stage(0, w0, ws0, ws_ex0, x0, xs0);
        __syncthreads();
    }

    int cur = 0;
    for (int b = 0; b < nk; ++b) {
        uint4    nw = make_uint4(0u, 0u, 0u, 0u), nx = make_uint4(0u, 0u, 0u, 0u);
        uint32_t nws = 0u, nws_ex = 0u, nxs = 0u;
        if (b + 1 < nk) { fetch_stage(b + 1, nw, nws, nws_ex, nx, nxs); }

        if (tiny_m) {
            const int      r_base  = warp * 16;
            const uint32_t sfa0    = (t < 2) ? sm_Ws[cur][r_base + g + t * 8] : 0u;
            const uint32_t sfa0_ex = (t < 2) ? sm_Ws_ex[cur][r_base + g + t * 8] : 0u;
            const bool     any_ff  = __any_sync(0xffffffffu, sfa0_ex != 0u);
            const uint32_t a0[4]   = {sm_W[cur][r_base + 0 + g][t], sm_W[cur][r_base + 8 + g][t],
                                      sm_W[cur][r_base + 0 + g][4 + t], sm_W[cur][r_base + 8 + g][4 + t]};
            const uint32_t sfb0_hi = (t == 0) ? sm_Xs[cur][g][0] : 0u;
            mma_nvf4_16864(acc[0][0], a0, sm_X[cur][g][t], sm_X[cur][g][4 + t], sfa0, sfb0_hi);
            if (any_ff) {
                mma_nvf4_16864(acc[0][0], a0, sm_X[cur][g][t], sm_X[cur][g][4 + t], sfa0_ex, sfb0_hi);
            }
            if constexpr (HILO) {
                const uint32_t sfb0_lo = (t == 0) ? sm_Xs[cur][g][1] : 0u;
                mma_nvf4_16864(acc[0][0], a0, sm_X[cur][g][8 + t], sm_X[cur][g][12 + t], sfa0, sfb0_lo);
                if (any_ff) {
                    mma_nvf4_16864(acc[0][0], a0, sm_X[cur][g][8 + t], sm_X[cur][g][12 + t], sfa0_ex, sfb0_lo);
                }
            }
            if (n_tiles > 1) {
                const uint32_t sfb1_hi = (t == 0) ? sm_Xs[cur][8 + g][0] : 0u;
                mma_nvf4_16864(acc[0][1], a0, sm_X[cur][8 + g][t], sm_X[cur][8 + g][4 + t], sfa0, sfb1_hi);
                if (any_ff) {
                    mma_nvf4_16864(acc[0][1], a0, sm_X[cur][8 + g][t], sm_X[cur][8 + g][4 + t], sfa0_ex, sfb1_hi);
                }
                if constexpr (HILO) {
                    const uint32_t sfb1_lo = (t == 0) ? sm_Xs[cur][8 + g][1] : 0u;
                    mma_nvf4_16864(acc[0][1], a0, sm_X[cur][8 + g][8 + t], sm_X[cur][8 + g][12 + t], sfa0, sfb1_lo);
                    if (any_ff) {
                        mma_nvf4_16864(acc[0][1], a0, sm_X[cur][8 + g][8 + t], sm_X[cur][8 + g][12 + t], sfa0_ex, sfb1_lo);
                    }
                }
            }
        } else if (active_warp) {
            const int      r_base  = w_row * 32;
            const uint32_t sfa0    = (t < 2) ? sm_Ws[cur][r_base + 0  + g + t * 8] : 0u;
            const uint32_t sfa1    = (t < 2) ? sm_Ws[cur][r_base + 16 + g + t * 8] : 0u;
            const uint32_t sfa0_ex = (t < 2) ? sm_Ws_ex[cur][r_base + 0  + g + t * 8] : 0u;
            const uint32_t sfa1_ex = (t < 2) ? sm_Ws_ex[cur][r_base + 16 + g + t * 8] : 0u;
            const bool     any_ff  = __any_sync(0xffffffffu, (sfa0_ex | sfa1_ex) != 0u);
            const uint32_t a0[4]   = {sm_W[cur][r_base + 0  + g][t], sm_W[cur][r_base + 8  + g][t],
                                      sm_W[cur][r_base + 0  + g][4 + t], sm_W[cur][r_base + 8  + g][4 + t]};
            const uint32_t a1[4]   = {sm_W[cur][r_base + 16 + g][t], sm_W[cur][r_base + 24 + g][t],
                                      sm_W[cur][r_base + 16 + g][4 + t], sm_W[cur][r_base + 24 + g][4 + t]};
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                if (ni < n_tiles) {
                    const int      col    = c_base + ni * 8 + g;
                    const uint32_t sfb_hi = (t == 0) ? sm_Xs[cur][col][0] : 0u;
                    const uint32_t b0_hi  = sm_X[cur][col][t];
                    const uint32_t b1_hi  = sm_X[cur][col][4 + t];
                    mma_nvf4_16864(acc[0][ni], a0, b0_hi, b1_hi, sfa0, sfb_hi);
                    mma_nvf4_16864(acc[1][ni], a1, b0_hi, b1_hi, sfa1, sfb_hi);
                    if (any_ff) {
                        mma_nvf4_16864(acc[0][ni], a0, b0_hi, b1_hi, sfa0_ex, sfb_hi);
                        mma_nvf4_16864(acc[1][ni], a1, b0_hi, b1_hi, sfa1_ex, sfb_hi);
                    }
                    if constexpr (HILO) {
                        const uint32_t sfb_lo = (t == 0) ? sm_Xs[cur][col][1] : 0u;
                        const uint32_t b0_lo  = sm_X[cur][col][8 + t];
                        const uint32_t b1_lo  = sm_X[cur][col][12 + t];
                        mma_nvf4_16864(acc[0][ni], a0, b0_lo, b1_lo, sfa0, sfb_lo);
                        mma_nvf4_16864(acc[1][ni], a1, b0_lo, b1_lo, sfa1, sfb_lo);
                        if (any_ff) {
                            mma_nvf4_16864(acc[0][ni], a0, b0_lo, b1_lo, sfa0_ex, sfb_lo);
                            mma_nvf4_16864(acc[1][ni], a1, b0_lo, b1_lo, sfa1_ex, sfb_lo);
                        }
                    }
                }
            }
        }

        if (b + 1 < nk) {
            const int nxt = cur ^ 1;
            store_stage(nxt, nw, nws, nws_ex, nx, nxs);
            __syncthreads();
            cur = nxt;
        }
    }

    if (!active_warp) { return; }

    if (tiny_m) {
        const int gr_base = row0 + warp * 16;
        #pragma unroll
        for (int ni = 0; ni < 2; ++ni) {
            if (ni >= n_tiles) { break; }
            #pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int lc = ni * 8 + 2 * t + h;
                if (lc < m) {
                    const int32_t dc = s_dst[lc];
                    if (dc >= 0) {
                        const float csc = s_csc[lc];
                        const float rsc = s_rsc[lc];
                        if (gr_base + 0 + g < n_out) { store_epilogue(a, gr_base + 0 + g, dc, csc, acc[0][ni][0 + h] * rsc); }
                        if (gr_base + 8 + g < n_out) { store_epilogue(a, gr_base + 8 + g, dc, csc, acc[0][ni][2 + h] * rsc); }
                    }
                }
            }
        }
        return;
    }

    const int gr_base = row0 + w_row * 32;
    #pragma unroll
    for (int ni = 0; ni < 4; ++ni) {
        if (ni >= n_tiles) { break; }
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int lc = c_base + ni * 8 + 2 * t + h;
            if (lc < m) {
                const int32_t dc = s_dst[lc];
                if (dc >= 0) {
                    const float csc = s_csc[lc];
                    const float rsc = s_rsc[lc];
                    if (gr_base + 0  + g < n_out) { store_epilogue(a, gr_base + 0  + g, dc, csc, acc[0][ni][0 + h] * rsc); }
                    if (gr_base + 8  + g < n_out) { store_epilogue(a, gr_base + 8  + g, dc, csc, acc[0][ni][2 + h] * rsc); }
                    if (gr_base + 16 + g < n_out) { store_epilogue(a, gr_base + 16 + g, dc, csc, acc[1][ni][0 + h] * rsc); }
                    if (gr_base + 24 + g < n_out) { store_epilogue(a, gr_base + 24 + g, dc, csc, acc[1][ni][2 + h] * rsc); }
                }
            }
        }
    }
#else
    (void) a; (void) x_div; (void) compact_x; (void) x_fp4; (void) x_sf; (void) x_rsc;
#endif
}

// -----------------------------------------------------------------------------------------------------------------
// 4. Native sm_120a mxf4nvf4 (E2M1 x E2M1 + UE4M3) kernel path for hy4 dense_nvfp4 (q4_hy4_nvfp4_mm)
//    Consumes hy4 Q8 activations (xq_h + xd_h) and packed signed-INT4 gs=32 weights (1..3 fused projections).
// -----------------------------------------------------------------------------------------------------------------

#if Q4G_SM120A_DEV

// Branchless 64-bit LUT exact decomposition of signed 4-bit integer q in [-8..+7] into (hi, lo) E2M1 nibbles:
//   0->(0,0), 1->(1,0), 2->(2,0), 3->(3,0), 4->(4,0), 5->(4,1), 6->(6,0), 7->(6,1),
//   -8->(-6,-2), -7->(-6,-1), -6->(-6,0), -5->(-4,-1), -4->(-4,0), -3->(-3,0), -2->(-2,0), -1->(-1,0).
__device__ __forceinline__ void s4x8_to_e2m1_hilo(uint32_t s4, uint32_t & hi8, uint32_t & lo8) {
    constexpr uint64_t kLutHi = 0xacdeefff77665420ull;
    constexpr uint64_t kLutLo = 0x0000a0ac20200000ull;
    uint32_t h = 0u;
    uint32_t l = 0u;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const uint32_t sh = ((s4 >> (i * 4)) & 15u) << 2;
        h |= (static_cast<uint32_t>(kLutHi >> sh) & 15u) << (i * 4);
        l |= (static_cast<uint32_t>(kLutLo >> sh) & 15u) << (i * 4);
    }
    hi8 = h;
    lo8 = l;
}

#endif  // Q4G_SM120A_DEV

template <bool HILO>
__global__ __launch_bounds__(256)
void quant_hy4_q8_to_nvfp4_kernel(const uint8_t * __restrict__ x_q8_buf, int32_t T, int32_t n_in,
                                  uint8_t * __restrict__ out_fp4, uint8_t * __restrict__ out_sf,
                                  float * __restrict__ out_rsc) {
#if Q4G_SM120A_DEV
    __shared__ float    sm_red[8];
    __shared__ uint32_t sm_bad[8];

    const int      row       = static_cast<int>(blockIdx.x);
    const int      tid       = static_cast<int>(threadIdx.x);
    const int      warp      = tid >> 5;
    const int      lane      = tid & 31;
    const int      nb32      = n_in >> 5;
    const size_t   q_plane_b = static_cast<size_t>(T) * static_cast<size_t>(n_in);
    const int8_t * x_qh      = reinterpret_cast<const int8_t *>(x_q8_buf) + static_cast<size_t>(row) * static_cast<size_t>(n_in);
    const float *  x_dh      = reinterpret_cast<const float *>(x_q8_buf + 2u * q_plane_b) + static_cast<size_t>(row) * static_cast<size_t>(nb32);

    // Pass 1: per-row global max from xd_h * 127, with non-finite detection and overflow-safe scaling.
    float    rmax = 0.0f;
    uint32_t rbad = 0u;
    for (int b = tid; b < nb32; b += 256) {
        const float d = x_dh[b];
        if (!isfinite(d)) {
            rbad = 1u;
        } else {
            const float ad = fabsf(d);
            const float m  = (ad <= (3.402823466e+38f / 127.0f)) ? (ad * 127.0f) : 3.402823466e+38f;
            rmax           = fmaxf(rmax, m);
        }
    }
    rmax = fmaxf(rmax, __shfl_xor_sync(0xffffffffu, rmax, 16));
    rmax = fmaxf(rmax, __shfl_xor_sync(0xffffffffu, rmax, 8));
    rmax = fmaxf(rmax, __shfl_xor_sync(0xffffffffu, rmax, 4));
    rmax = fmaxf(rmax, __shfl_xor_sync(0xffffffffu, rmax, 2));
    rmax = fmaxf(rmax, __shfl_xor_sync(0xffffffffu, rmax, 1));
    rbad = __any_sync(0xffffffffu, rbad != 0u) ? 1u : 0u;
    if (lane == 0) {
        sm_red[warp] = rmax;
        sm_bad[warp] = rbad;
    }
    __syncthreads();
    if (tid == 0) {
        float    gmax = sm_red[0];
        uint32_t gbad = sm_bad[0];
        #pragma unroll
        for (int w = 1; w < 8; ++w) {
            gmax = fmaxf(gmax, sm_red[w]);
            gbad |= sm_bad[w];
        }
        float rsc = 0.0f;
        float inv = 0.0f;
        calc_nvfp4_row_norm(gmax, gbad != 0u, rsc, inv);
        out_rsc[row] = rsc;
        sm_red[0]    = inv;
    }
    __syncthreads();

    const float row_inv = sm_red[0];
    const int   nb16    = n_in >> 4;
    const int   pair    = tid >> 1;
    const int   hl      = tid & 1;

    uint8_t * const od = out_fp4 + static_cast<size_t>(row) * static_cast<size_t>(HILO ? n_in : (n_in >> 1));
    uint8_t * const os = out_sf + static_cast<size_t>(row) * static_cast<size_t>(HILO ? (n_in >> 3) : (n_in >> 4));

    for (int b = pair; b < nb16; b += 128) {
        const int    k64   = b >> 2;
        const int    sub   = b & 3;
        const size_t d_off = static_cast<size_t>(k64) * (HILO ? 64u : 32u) + static_cast<size_t>(sub) * 8u + static_cast<size_t>(hl) * 4u;
        const size_t s_off = static_cast<size_t>(k64) * (HILO ? 8u : 4u) + static_cast<size_t>(sub);

        if (row_inv == 0.0f) {
            *reinterpret_cast<uint32_t *>(od + d_off) = 0u;
            if (hl == 0) { os[s_off] = 0u; }
            if constexpr (HILO) {
                *reinterpret_cast<uint32_t *>(od + d_off + 32u) = 0u;
                if (hl == 0) { os[s_off + 4u] = 0u; }
            }
            continue;
        }

        const float   sc = x_dh[b >> 1] * row_inv;
        const uint2   q8 = *reinterpret_cast<const uint2 *>(x_qh + static_cast<size_t>(b) * 16u + static_cast<size_t>(hl) * 8u);
        float4 f0 = make_float4(static_cast<float>(static_cast<int8_t>(q8.x & 0xffu)) * sc,
                                static_cast<float>(static_cast<int8_t>((q8.x >> 8) & 0xffu)) * sc,
                                static_cast<float>(static_cast<int8_t>((q8.x >> 16) & 0xffu)) * sc,
                                static_cast<float>(static_cast<int8_t>((q8.x >> 24) & 0xffu)) * sc);
        float4 f1 = make_float4(static_cast<float>(static_cast<int8_t>(q8.y & 0xffu)) * sc,
                                static_cast<float>(static_cast<int8_t>((q8.y >> 8) & 0xffu)) * sc,
                                static_cast<float>(static_cast<int8_t>((q8.y >> 16) & 0xffu)) * sc,
                                static_cast<float>(static_cast<int8_t>((q8.y >> 24) & 0xffu)) * sc);

        const uint32_t pmask   = 0x3u << (tid & 30);
        float          amax_hi = amax_f32x8(f0, f1);
        amax_hi                = fmaxf(amax_hi, __shfl_xor_sync(pmask, amax_hi, 1));

        const uint8_t  sb_hi  = cvt_f32_to_ue4m3(amax_hi * (1.0f / 6.0f));
        const float    s_hi   = ue4m3_to_f32(sb_hi);
        const float    inv_hi = (s_hi > 0.0f) ? (1.0f / s_hi) : 0.0f;
        const uint32_t pk_hi  = cvt_f32x8_to_e2m1x8(f0, f1, inv_hi);

        *reinterpret_cast<uint32_t *>(od + d_off) = pk_hi;
        if (hl == 0) { os[s_off] = sb_hi; }

        if constexpr (HILO) {
            sub_e2m1x8_f32x8(f0, f1, pk_hi, s_hi);
            float amax_lo = amax_f32x8(f0, f1);
            amax_lo       = fmaxf(amax_lo, __shfl_xor_sync(pmask, amax_lo, 1));

            const uint8_t  sb_lo  = cvt_f32_to_ue4m3(amax_lo * (1.0f / 6.0f));
            const float    s_lo   = ue4m3_to_f32(sb_lo);
            const float    inv_lo = (s_lo > 0.0f) ? (1.0f / s_lo) : 0.0f;
            const uint32_t pk_lo  = cvt_f32x8_to_e2m1x8(f0, f1, inv_lo);

            *reinterpret_cast<uint32_t *>(od + d_off + 32u) = pk_lo;
            if (hl == 0) { os[s_off + 4u] = sb_lo; }
        }
    }
#else
    (void) x_q8_buf; (void) T; (void) n_in; (void) out_fp4; (void) out_sf; (void) out_rsc;
#endif
}

// Double-buffered 128x64x64 native mxf4nvf4 kernel for hy4 dense_nvfp4 (1..3 fused projections).
// Uses branchless exact s4 -> (e2m1_hi + e2m1_lo) decomposition, exact FP32 per-32 weight scales
// (preserving sign, subnormals/tiny scales, large scales >28, and full FP16 mantissa), all 4 products
// (Wh*Xh + Wl*Xh + Wh*Xl + Wl*Xl), and 8x1 remap on m <= 16.
template <bool HILO>
__global__ __launch_bounds__(256, 2)
void hy4_dense_nvfp4_mxf4nvf4_128x64_k64_kernel(const q4a_hy4 a,
                                                const uint8_t * __restrict__ x_fp4,
                                                const uint8_t * __restrict__ x_sf,
                                                const float * __restrict__ x_rsc) {
#if Q4G_SM120A_DEV
    constexpr int X_STR  = HILO ? 20 : 12;
    constexpr int XS_CNT = HILO ? 2 : 1;

    __shared__ __align__(16) uint32_t sm_Whi[2][128][8];
    __shared__ __align__(16) uint32_t sm_Wlo[2][128][8];
    __shared__ __align__(16) float    sm_Wd[2][128][2];
    __shared__ __align__(16) uint32_t sm_X[2][64][X_STR];
    __shared__ __align__(16) uint32_t sm_Xs[2][64][XS_CNT];
    __shared__ float s_rsc[64];

    const int n_proj = (a.slot > 0) ? a.slot : 1;
    const int gx0    = (a.w_g.n_out + 127) / 128;
    const int gx1    = (n_proj >= 2) ? ((a.w_u.n_out + 127) / 128) : 0;
    int       proj   = 0;
    int       lbx    = static_cast<int>(blockIdx.x);
    if (n_proj >= 2 && lbx >= gx0) {
        lbx -= gx0;
        proj = 1;
        if (n_proj >= 3 && lbx >= gx1) {
            lbx -= gx1;
            proj = 2;
        }
    }

    const uint8_t * const w_raw =
        (proj == 0) ? a.w_g.data : (proj == 1) ? a.w_u.data : reinterpret_cast<const uint8_t *>(a.x2);
    float * const y_out = (proj == 0) ? a.out : (proj == 1) ? a.out2 : a.state;
    const int     n_out = (proj == 0) ? a.w_g.n_out : (proj == 1) ? a.w_u.n_out : a.H;
    const int     n_in  = a.E;
    const int     nb32  = n_in >> 5;
    const int     nk    = n_in >> 6;

    const int c0 = static_cast<int>(blockIdx.y) * 64;
    const int m  = (a.T - c0 < 64) ? (a.T - c0) : 64;
    if (m <= 0 || w_raw == nullptr || y_out == nullptr) { return; }

    const int tid = static_cast<int>(threadIdx.x);
    if (tid < 64) {
        s_rsc[tid] = (tid < m) ? __ldg(&x_rsc[c0 + tid]) : 0.0f;
    }
    __syncthreads();

    const int  warp        = tid >> 5;
    const int  lane        = tid & 31;
    const int  g           = lane >> 2;
    const int  t           = lane & 3;
    const int  w_row       = warp & 3;
    const int  w_col       = warp >> 2;
    const int  row0        = lbx * 128;
    const bool tiny_m      = (m <= 16);
    const bool small_m     = (m <= 32);
    const int  c_base      = tiny_m ? 0 : (small_m ? (w_col * 16) : (w_col * 32));
    const int  n_tiles     = (m <= 8) ? 1 : (small_m ? 2 : 4);
    const bool active_warp = tiny_m ? true : (c_base < m);

    const size_t           nib_rb = static_cast<size_t>(n_in >> 1);
    const uint16_t * const w_ds   = reinterpret_cast<const uint16_t *>(w_raw + static_cast<size_t>(n_out) * nib_rb);

    // All 256 threads load 128 rows x 2 blocks of 32 weights (16B uint4/thread) + exact FP16->FP32 block scale.
    const int        w_rr  = tid >> 1;
    const int        w_bi  = tid & 1;
    const int        gr_w  = row0 + w_rr;
    const bool       has_w = (gr_w < n_out);
    const uint8_t *  row_w = has_w ? (w_raw + static_cast<size_t>(gr_w) * nib_rb) : nullptr;
    const uint16_t * row_d = has_w ? (w_ds + static_cast<size_t>(gr_w) * static_cast<size_t>(nb32)) : nullptr;

    const int       x_tt      = tid >> 2;
    const int       x_q4      = tid & 3;
    const bool      has_x     = (x_tt < m) && (HILO || x_q4 < 2);
    const size_t    x_row_b   = static_cast<size_t>(HILO ? n_in : (n_in >> 1));
    const size_t    xs_row_b  = static_cast<size_t>(HILO ? (n_in >> 3) : (n_in >> 4));
    const uint8_t * row_x     = has_x ? (x_fp4 + static_cast<size_t>(c0 + x_tt) * x_row_b + static_cast<size_t>(x_q4) * 16u)
                                      : nullptr;
    const uint8_t * row_xs    = (x_tt < m && x_q4 < XS_CNT)
                                    ? (x_sf + static_cast<size_t>(c0 + x_tt) * xs_row_b + static_cast<size_t>(x_q4) * 4u)
                                    : nullptr;

    auto fetch_stage = [&](int b, uint4 & out_whi, uint4 & out_wlo, float & out_wd,
                           uint4 & out_x, uint32_t & out_xs) {
        if (has_w) {
            const uint4 pk = *reinterpret_cast<const uint4 *>(row_w + static_cast<size_t>(b * 2 + w_bi) * 16u);
            uint32_t s_lo0, s_hi0, s_lo1, s_hi1;
            deinterleave_nvfp4_sb(pk.x, pk.y, s_lo0, s_hi0);
            deinterleave_nvfp4_sb(pk.z, pk.w, s_lo1, s_hi1);
            s4x8_to_e2m1_hilo(s_lo0, out_whi.x, out_wlo.x);
            s4x8_to_e2m1_hilo(s_lo1, out_whi.y, out_wlo.y);
            s4x8_to_e2m1_hilo(s_hi0, out_whi.z, out_wlo.z);
            s4x8_to_e2m1_hilo(s_hi1, out_whi.w, out_wlo.w);
            const uint16_t d16 = __ldg(row_d + b * 2 + w_bi);
            out_wd             = __half2float(*reinterpret_cast<const __half *>(&d16));
        } else {
            out_whi = make_uint4(0u, 0u, 0u, 0u);
            out_wlo = make_uint4(0u, 0u, 0u, 0u);
            out_wd  = 0.0f;
        }
        if (row_x != nullptr) {
            out_x = *reinterpret_cast<const uint4 *>(row_x + static_cast<size_t>(b) * (HILO ? 64u : 32u));
        } else {
            out_x = make_uint4(0u, 0u, 0u, 0u);
        }
        if (row_xs != nullptr) {
            out_xs = *reinterpret_cast<const uint32_t *>(row_xs + static_cast<size_t>(b) * (HILO ? 8u : 4u));
        } else {
            out_xs = 0u;
        }
    };

    auto store_stage = [&](int st, const uint4 & in_whi, const uint4 & in_wlo, float in_wd,
                           const uint4 & in_x, uint32_t in_xs) {
        *reinterpret_cast<uint4 *>(&sm_Whi[st][w_rr][w_bi * 4]) = in_whi;
        *reinterpret_cast<uint4 *>(&sm_Wlo[st][w_rr][w_bi * 4]) = in_wlo;
        sm_Wd[st][w_rr][w_bi]                                   = in_wd;
        if (HILO || x_q4 < 2) {
            *reinterpret_cast<uint4 *>(&sm_X[st][x_tt][x_q4 * 4]) = in_x;
        }
        if (x_q4 < XS_CNT) { sm_Xs[st][x_tt][x_q4] = in_xs; }
    };

    float acc[2][4][4];
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            acc[mi][ni][0] = 0.0f;
            acc[mi][ni][1] = 0.0f;
            acc[mi][ni][2] = 0.0f;
            acc[mi][ni][3] = 0.0f;
        }
    }

    if (nk > 0) {
        uint4    whi0, wlo0, x0;
        float    wd0;
        uint32_t xs0;
        fetch_stage(0, whi0, wlo0, wd0, x0, xs0);
        store_stage(0, whi0, wlo0, wd0, x0, xs0);
        __syncthreads();
    }

    // Exact unit UE4M3 scale selectors: 0x38 = 1.0f, 0x00 = 0.0f.
    // sfa_b0 selects k=0..31 (sub-blocks 0,1); sfa_b1 selects k=32..63 (sub-blocks 2,3).
    const uint32_t sfa_b0 = (t < 2) ? 0x00003838u : 0u;
    const uint32_t sfa_b1 = (t < 2) ? 0x38380000u : 0u;

    auto mma_half_accum = [&](float (&dst)[4], const uint32_t (&ahi)[4], const uint32_t (&alo)[4],
                              uint32_t b0_hi, uint32_t b1_hi, uint32_t sfb_hi,
                              uint32_t b0_lo, uint32_t b1_lo, uint32_t sfb_lo,
                              uint32_t sfa_sel, float wd_row0, float wd_row1) {
        float tmp[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        mma_nvf4_16864(tmp, ahi, b0_hi, b1_hi, sfa_sel, sfb_hi);
        mma_nvf4_16864(tmp, alo, b0_hi, b1_hi, sfa_sel, sfb_hi);
        if constexpr (HILO) {
            mma_nvf4_16864(tmp, ahi, b0_lo, b1_lo, sfa_sel, sfb_lo);
            mma_nvf4_16864(tmp, alo, b0_lo, b1_lo, sfa_sel, sfb_lo);
        }
        dst[0] = fmaf(tmp[0], wd_row0, dst[0]);
        dst[1] = fmaf(tmp[1], wd_row0, dst[1]);
        dst[2] = fmaf(tmp[2], wd_row1, dst[2]);
        dst[3] = fmaf(tmp[3], wd_row1, dst[3]);
    };

    int cur = 0;
    for (int b = 0; b < nk; ++b) {
        uint4    nwhi = make_uint4(0u, 0u, 0u, 0u), nwlo = make_uint4(0u, 0u, 0u, 0u);
        uint4    nx   = make_uint4(0u, 0u, 0u, 0u);
        float    nwd  = 0.0f;
        uint32_t nxs  = 0u;
        if (b + 1 < nk) { fetch_stage(b + 1, nwhi, nwlo, nwd, nx, nxs); }

        if (tiny_m) {
            const int      r_base  = warp * 16;
            const float    wd0_0   = sm_Wd[cur][r_base + 0 + g][0];
            const float    wd0_1   = sm_Wd[cur][r_base + 0 + g][1];
            const float    wd1_0   = sm_Wd[cur][r_base + 8 + g][0];
            const float    wd1_1   = sm_Wd[cur][r_base + 8 + g][1];
            const uint32_t ahi[4]  = {sm_Whi[cur][r_base + 0 + g][t], sm_Whi[cur][r_base + 8 + g][t],
                                      sm_Whi[cur][r_base + 0 + g][4 + t], sm_Whi[cur][r_base + 8 + g][4 + t]};
            const uint32_t alo[4]  = {sm_Wlo[cur][r_base + 0 + g][t], sm_Wlo[cur][r_base + 8 + g][t],
                                      sm_Wlo[cur][r_base + 0 + g][4 + t], sm_Wlo[cur][r_base + 8 + g][4 + t]};
            const uint32_t sfb0_hi = (t == 0) ? sm_Xs[cur][g][0] : 0u;
            const uint32_t sfb0_lo = (HILO && t == 0) ? sm_Xs[cur][g][1] : 0u;
            const uint32_t b0_hi   = sm_X[cur][g][t];
            const uint32_t b1_hi   = sm_X[cur][g][4 + t];
            const uint32_t b0_lo   = HILO ? sm_X[cur][g][8 + t] : 0u;
            const uint32_t b1_lo   = HILO ? sm_X[cur][g][12 + t] : 0u;
            mma_half_accum(acc[0][0], ahi, alo, b0_hi, b1_hi, sfb0_hi, b0_lo, b1_lo, sfb0_lo, sfa_b0, wd0_0, wd1_0);
            mma_half_accum(acc[0][0], ahi, alo, b0_hi, b1_hi, sfb0_hi, b0_lo, b1_lo, sfb0_lo, sfa_b1, wd0_1, wd1_1);
            if (n_tiles > 1) {
                const uint32_t sfb1_hi = (t == 0) ? sm_Xs[cur][8 + g][0] : 0u;
                const uint32_t sfb1_lo = (HILO && t == 0) ? sm_Xs[cur][8 + g][1] : 0u;
                const uint32_t c0_hi   = sm_X[cur][8 + g][t];
                const uint32_t c1_hi   = sm_X[cur][8 + g][4 + t];
                const uint32_t c0_lo   = HILO ? sm_X[cur][8 + g][8 + t] : 0u;
                const uint32_t c1_lo   = HILO ? sm_X[cur][8 + g][12 + t] : 0u;
                mma_half_accum(acc[0][1], ahi, alo, c0_hi, c1_hi, sfb1_hi, c0_lo, c1_lo, sfb1_lo, sfa_b0, wd0_0, wd1_0);
                mma_half_accum(acc[0][1], ahi, alo, c0_hi, c1_hi, sfb1_hi, c0_lo, c1_lo, sfb1_lo, sfa_b1, wd0_1, wd1_1);
            }
        } else if (active_warp) {
            const int      r_base  = w_row * 32;
            const float    w00_0   = sm_Wd[cur][r_base + 0  + g][0];
            const float    w00_1   = sm_Wd[cur][r_base + 0  + g][1];
            const float    w01_0   = sm_Wd[cur][r_base + 8  + g][0];
            const float    w01_1   = sm_Wd[cur][r_base + 8  + g][1];
            const float    w10_0   = sm_Wd[cur][r_base + 16 + g][0];
            const float    w10_1   = sm_Wd[cur][r_base + 16 + g][1];
            const float    w11_0   = sm_Wd[cur][r_base + 24 + g][0];
            const float    w11_1   = sm_Wd[cur][r_base + 24 + g][1];
            const uint32_t a0hi[4] = {sm_Whi[cur][r_base + 0  + g][t], sm_Whi[cur][r_base + 8  + g][t],
                                      sm_Whi[cur][r_base + 0  + g][4 + t], sm_Whi[cur][r_base + 8  + g][4 + t]};
            const uint32_t a1hi[4] = {sm_Whi[cur][r_base + 16 + g][t], sm_Whi[cur][r_base + 24 + g][t],
                                      sm_Whi[cur][r_base + 16 + g][4 + t], sm_Whi[cur][r_base + 24 + g][4 + t]};
            const uint32_t a0lo[4] = {sm_Wlo[cur][r_base + 0  + g][t], sm_Wlo[cur][r_base + 8  + g][t],
                                      sm_Wlo[cur][r_base + 0  + g][4 + t], sm_Wlo[cur][r_base + 8  + g][4 + t]};
            const uint32_t a1lo[4] = {sm_Wlo[cur][r_base + 16 + g][t], sm_Wlo[cur][r_base + 24 + g][t],
                                      sm_Wlo[cur][r_base + 16 + g][4 + t], sm_Wlo[cur][r_base + 24 + g][4 + t]};
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                if (ni < n_tiles) {
                    const int      col    = c_base + ni * 8 + g;
                    const uint32_t sfb_hi = (t == 0) ? sm_Xs[cur][col][0] : 0u;
                    const uint32_t sfb_lo = (HILO && t == 0) ? sm_Xs[cur][col][1] : 0u;
                    const uint32_t b0_hi  = sm_X[cur][col][t];
                    const uint32_t b1_hi  = sm_X[cur][col][4 + t];
                    const uint32_t b0_lo  = HILO ? sm_X[cur][col][8 + t] : 0u;
                    const uint32_t b1_lo  = HILO ? sm_X[cur][col][12 + t] : 0u;
                    mma_half_accum(acc[0][ni], a0hi, a0lo, b0_hi, b1_hi, sfb_hi, b0_lo, b1_lo, sfb_lo, sfa_b0, w00_0, w01_0);
                    mma_half_accum(acc[0][ni], a0hi, a0lo, b0_hi, b1_hi, sfb_hi, b0_lo, b1_lo, sfb_lo, sfa_b1, w00_1, w01_1);
                    mma_half_accum(acc[1][ni], a1hi, a1lo, b0_hi, b1_hi, sfb_hi, b0_lo, b1_lo, sfb_lo, sfa_b0, w10_0, w11_0);
                    mma_half_accum(acc[1][ni], a1hi, a1lo, b0_hi, b1_hi, sfb_hi, b0_lo, b1_lo, sfb_lo, sfa_b1, w10_1, w11_1);
                }
            }
        }

        if (b + 1 < nk) {
            const int nxt = cur ^ 1;
            store_stage(nxt, nwhi, nwlo, nwd, nx, nxs);
            __syncthreads();
            cur = nxt;
        }
    }

    if (!active_warp) { return; }

    if (tiny_m) {
        const int gr_base = row0 + warp * 16;
        #pragma unroll
        for (int ni = 0; ni < 2; ++ni) {
            if (ni >= n_tiles) { break; }
            #pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int lc = ni * 8 + 2 * t + h;
                if (lc < m) {
                    const float rsc = s_rsc[lc];
                    if (gr_base + 0 + g < n_out) {
                        y_out[static_cast<size_t>(c0 + lc) * static_cast<size_t>(n_out) + static_cast<size_t>(gr_base + 0 + g)] =
                            acc[0][ni][0 + h] * rsc;
                    }
                    if (gr_base + 8 + g < n_out) {
                        y_out[static_cast<size_t>(c0 + lc) * static_cast<size_t>(n_out) + static_cast<size_t>(gr_base + 8 + g)] =
                            acc[0][ni][2 + h] * rsc;
                    }
                }
            }
        }
        return;
    }

    const int gr_base = row0 + w_row * 32;
    #pragma unroll
    for (int ni = 0; ni < 4; ++ni) {
        if (ni >= n_tiles) { break; }
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int lc = c_base + ni * 8 + 2 * t + h;
            if (lc < m) {
                const float rsc = s_rsc[lc];
                if (gr_base + 0  + g < n_out) {
                    y_out[static_cast<size_t>(c0 + lc) * static_cast<size_t>(n_out) + static_cast<size_t>(gr_base + 0  + g)] =
                        acc[0][ni][0 + h] * rsc;
                }
                if (gr_base + 8  + g < n_out) {
                    y_out[static_cast<size_t>(c0 + lc) * static_cast<size_t>(n_out) + static_cast<size_t>(gr_base + 8  + g)] =
                        acc[0][ni][2 + h] * rsc;
                }
                if (gr_base + 16 + g < n_out) {
                    y_out[static_cast<size_t>(c0 + lc) * static_cast<size_t>(n_out) + static_cast<size_t>(gr_base + 16 + g)] =
                        acc[1][ni][0 + h] * rsc;
                }
                if (gr_base + 24 + g < n_out) {
                    y_out[static_cast<size_t>(c0 + lc) * static_cast<size_t>(n_out) + static_cast<size_t>(gr_base + 24 + g)] =
                        acc[1][ni][2 + h] * rsc;
                }
            }
        }
    }
#else
    (void) a; (void) x_fp4; (void) x_sf; (void) x_rsc;
#endif
}

inline void nvfp4_scratch_ptrs(const uint8_t * scratch, int32_t n_rows, int32_t n_in, bool hilo,
                               const uint8_t *& fp4, const uint8_t *& sf, const float *& rsc) {
    const uint64_t fp4_b = (((uint64_t) n_rows * (uint64_t) (hilo ? n_in : (n_in >> 1))) + 255ull) & ~255ull;
    const uint64_t sf_b  = (((uint64_t) n_rows * (uint64_t) (hilo ? (n_in >> 3) : (n_in >> 4))) + 255ull) & ~255ull;
    fp4 = scratch;
    sf  = scratch + fp4_b;
    rsc = reinterpret_cast<const float *>(scratch + fp4_b + sf_b);
}

}  // namespace

bool binary_ready(int major, int minor) {
    cudaFuncAttributes fa{};
    if (cudaFuncGetAttributes(&fa, mxfp4_w4a8_128x64_k64_kernel<false>) == cudaSuccess &&
        fa.binaryVersion == major * 10 + minor && fa.sharedSizeBytes > 0u) {
        return true;
    }
    (void) cudaGetLastError();
    return false;
}

dispatch_stats get_dispatch_stats() {
    dispatch_stats s{};
    s.mxfp4_dense_64x16    = g_stats.mxfp4_dense_64x16.load(std::memory_order_relaxed);
    s.mxfp4_dense_128x64   = g_stats.mxfp4_dense_128x64.load(std::memory_order_relaxed);
    s.mxfp4_group_64x16    = g_stats.mxfp4_group_64x16.load(std::memory_order_relaxed);
    s.mxfp4_group_128x64   = g_stats.mxfp4_group_128x64.load(std::memory_order_relaxed);
    s.mxfp4_swiglu_unfused = g_stats.mxfp4_swiglu_unfused.load(std::memory_order_relaxed);
    s.mxfp4_swiglu_merged  = g_stats.mxfp4_swiglu_merged.load(std::memory_order_relaxed);
    s.nvfp4_dense_64x16    = g_stats.nvfp4_dense_64x16.load(std::memory_order_relaxed);
    s.nvfp4_dense_128x64   = g_stats.nvfp4_dense_128x64.load(std::memory_order_relaxed);
    s.nvfp4_group_64x16    = g_stats.nvfp4_group_64x16.load(std::memory_order_relaxed);
    s.nvfp4_group_128x64   = g_stats.nvfp4_group_128x64.load(std::memory_order_relaxed);
    s.hy4_nvfp4_dense      = g_stats.hy4_nvfp4_dense.load(std::memory_order_relaxed);
    s.quant_mxfp8          = g_stats.quant_mxfp8.load(std::memory_order_relaxed);
    s.quant_nvfp4          = g_stats.quant_nvfp4.load(std::memory_order_relaxed);
    return s;
}

void reset_dispatch_stats() {
    g_stats.mxfp4_dense_64x16.store(0, std::memory_order_relaxed);
    g_stats.mxfp4_dense_128x64.store(0, std::memory_order_relaxed);
    g_stats.mxfp4_group_64x16.store(0, std::memory_order_relaxed);
    g_stats.mxfp4_group_128x64.store(0, std::memory_order_relaxed);
    g_stats.mxfp4_swiglu_unfused.store(0, std::memory_order_relaxed);
    g_stats.mxfp4_swiglu_merged.store(0, std::memory_order_relaxed);
    g_stats.nvfp4_dense_64x16.store(0, std::memory_order_relaxed);
    g_stats.nvfp4_dense_128x64.store(0, std::memory_order_relaxed);
    g_stats.nvfp4_group_64x16.store(0, std::memory_order_relaxed);
    g_stats.nvfp4_group_128x64.store(0, std::memory_order_relaxed);
    g_stats.hy4_nvfp4_dense.store(0, std::memory_order_relaxed);
    g_stats.quant_mxfp8.store(0, std::memory_order_relaxed);
    g_stats.quant_nvfp4.store(0, std::memory_order_relaxed);
}

void launch_quant_f32_to_mxfp8_indexed(const float * x, int32_t x_stride, int32_t n_rows, int32_t n_in,
                                       const int32_t * cols, uint8_t * out_fp8, uint8_t * out_sf, cudaStream_t st,
                                       const int32_t * tiles, int32_t n_tiles) {
    if (n_rows <= 0 || n_in <= 0) { return; }
    g_stats.quant_mxfp8.fetch_add(1, std::memory_order_relaxed);
    if (cols != nullptr && tiles != nullptr && n_tiles > 0) {
        const unsigned tile_cap = (n_rows <= 16) ? 16u : 64u;
        const dim3     grid(tile_cap, static_cast<unsigned>(n_tiles), 1u);
        quant_f32_to_mxfp8_kernel<<<grid, 256u, 0u, st>>>(
            x, x_stride, n_rows, n_in, cols, tiles, n_tiles, out_fp8, out_sf);
        return;
    }
    quant_f32_to_mxfp8_kernel<<<static_cast<unsigned>(n_rows), 256u, 0u, st>>>(
        x, x_stride, n_rows, n_in, cols, nullptr, 0, out_fp8, out_sf);
}

void launch_quant_f32_to_mxfp8(const float * x, int32_t x_stride, int32_t n_rows, int32_t n_in,
                               uint8_t * out_fp8, uint8_t * out_sf, cudaStream_t st) {
    launch_quant_f32_to_mxfp8_indexed(x, x_stride, n_rows, n_in, nullptr, out_fp8, out_sf, st, nullptr, 0);
}

void launch_dense_mxfp4_w4a8(const q4a_mm & a, const uint8_t * x_fp8, const uint8_t * x_sf, cudaStream_t st) {
    if (a.T <= 0 || a.w.n_out <= 0 || a.w.n_in <= 0) { return; }
    if (a.T <= 16) {
        g_stats.mxfp4_dense_64x16.fetch_add(1, std::memory_order_relaxed);
        const dim3 grid(static_cast<unsigned>((static_cast<uint64_t>(a.w.n_out) + 63ull) / 64ull), 1u, 1u);
        mxfp4_w4a8_64x16_k64_kernel<false><<<grid, 128u, 0u, st>>>(a, 1, false, a.T, x_fp8, x_sf);
        return;
    }
    g_stats.mxfp4_dense_128x64.fetch_add(1, std::memory_order_relaxed);
    const dim3 grid(static_cast<unsigned>((static_cast<uint64_t>(a.w.n_out) + 127ull) / 128ull),
                    static_cast<unsigned>((static_cast<uint64_t>(a.T) + 63ull) / 64ull), 1u);
    mxfp4_w4a8_128x64_k64_kernel<false><<<grid, 256u, 0u, st>>>(a, 1, false, a.T, x_fp8, x_sf);
}

void launch_grouped_mxfp4_w4a8_ext(const q4a_mm & a, int32_t x_div, bool compact_x,
                                   const uint8_t * x_fp8, const uint8_t * x_sf, cudaStream_t st,
                                   int32_t x_rows) {
    if (a.n_tiles <= 0 || a.T <= 0 || a.w.n_out <= 0 || a.w.n_in <= 0 || a.tiles == nullptr) { return; }
    if (a.max_experts <= 0 || x_div < 1) { return; }
    if (a.T <= 16) {
        g_stats.mxfp4_group_64x16.fetch_add(1, std::memory_order_relaxed);
        const dim3 grid(static_cast<unsigned>((static_cast<uint64_t>(a.w.n_out) + 63ull) / 64ull),
                        static_cast<unsigned>(a.n_tiles), 1u);
        mxfp4_w4a8_64x16_k64_kernel<true><<<grid, 128u, 0u, st>>>(a, x_div, compact_x, x_rows, x_fp8, x_sf);
        return;
    }
    g_stats.mxfp4_group_128x64.fetch_add(1, std::memory_order_relaxed);
    const dim3 grid(static_cast<unsigned>((static_cast<uint64_t>(a.w.n_out) + 127ull) / 128ull),
                    static_cast<unsigned>(a.n_tiles), 1u);
    mxfp4_w4a8_128x64_k64_kernel<true><<<grid, 256u, 0u, st>>>(a, x_div, compact_x, x_rows, x_fp8, x_sf);
}

void launch_grouped_mxfp4_w4a8(const q4a_mm & a, int32_t x_div, int32_t x_rows, const uint8_t * x_fp8,
                               const uint8_t * x_sf, cudaStream_t st) {
    if (x_rows <= 0) { return; }
    launch_grouped_mxfp4_w4a8_ext(a, x_div, false, x_fp8, x_sf, st, x_rows);
}

void launch_grouped_mxfp4_w4a8(const q4a_mm & a, int32_t x_div, const uint8_t * x_fp8, const uint8_t * x_sf,
                               cudaStream_t st) {
    launch_grouped_mxfp4_w4a8_ext(a, x_div, false, x_fp8, x_sf, st, 0);
}

void launch_grouped_mxfp4_w4a8_relu2_mxfp8(const q4a_mm & a, int32_t x_div, int32_t x_rows,
                                           const uint8_t * x_fp8, const uint8_t * x_sf,
                                           uint8_t * out_fp8, uint8_t * out_sf,
                                           float clamp_limit, cudaStream_t st) {
    if (a.n_tiles <= 0 || a.T <= 0 || a.w.n_out <= 0 || a.w.n_in <= 0 || (a.w.n_in & 63) != 0 ||
        (a.w.n_out & 31) != 0 || a.tiles == nullptr || a.max_experts <= 0 || x_div < 1 || x_rows <= 0 ||
        x_fp8 == nullptr || x_sf == nullptr || out_fp8 == nullptr || out_sf == nullptr) {
        return;
    }
    g_relu2_mxfp8_dispatches.fetch_add(1, std::memory_order_relaxed);
    const dim3 grid(static_cast<unsigned>((static_cast<uint64_t>(a.w.n_out) + 127ull) / 128ull),
                    static_cast<unsigned>(a.n_tiles), 1u);
    mxfp4_w4a8_moe_up_relu2_mxfp8_128x64_k64_kernel<<<grid, 256u, 0u, st>>>(
        a, x_div, x_rows, x_fp8, x_sf, out_fp8, out_sf, clamp_limit);
}

void launch_grouped_mxfp4_w4a8_swiglu(const q4a_mm & a_g, const q4a_mm & a_u, int32_t x_div,
                                      const uint8_t * x_fp8, const uint8_t * x_sf, float clamp_limit,
                                      bool merged_gu, cudaStream_t st) {
    const int32_t n_out = merged_gu ? (a_g.w.n_out >> 1) : a_g.w.n_out;
    if (a_g.n_tiles <= 0 || n_out <= 0 || a_g.w.n_in <= 0 || a_g.tiles == nullptr) { return; }
    if (merged_gu) {
        g_stats.mxfp4_swiglu_merged.fetch_add(1, std::memory_order_relaxed);
    } else {
        g_stats.mxfp4_swiglu_unfused.fetch_add(1, std::memory_order_relaxed);
    }
    const dim3 grid(static_cast<unsigned>((n_out + 63) / 64),
                    static_cast<unsigned>(a_g.n_tiles), 1u);
    mxfp4_w4a8_swiglu_64x64_k64_kernel<<<grid, 256u, 0u, st>>>(
        a_g, a_u, x_div, x_fp8, x_sf, clamp_limit, merged_gu);
}

void launch_quant_f32_to_nvfp4(const float * x, int32_t x_stride, int32_t n_rows, int32_t n_in,
                               uint8_t * scratch, bool hilo, cudaStream_t st,
                               const int32_t * cols, const int32_t * tiles, int32_t n_tiles) {
    if (n_rows <= 0 || n_in <= 0 || scratch == nullptr) { return; }
    g_stats.quant_nvfp4.fetch_add(1, std::memory_order_relaxed);
    const uint64_t fp4_b = (((uint64_t) n_rows * (uint64_t) (hilo ? n_in : (n_in >> 1))) + 255ull) & ~255ull;
    const uint64_t sf_b  = (((uint64_t) n_rows * (uint64_t) (hilo ? (n_in >> 3) : (n_in >> 4))) + 255ull) & ~255ull;
    uint8_t * const out_fp4 = scratch;
    uint8_t * const out_sf  = scratch + fp4_b;
    float * const   out_rsc = reinterpret_cast<float *>(scratch + fp4_b + sf_b);
    const bool      use_t   = (cols != nullptr && tiles != nullptr && n_tiles > 0);
    const dim3      grid    = use_t ? dim3((n_rows <= 16) ? 16u : 64u, static_cast<unsigned>(n_tiles), 1u)
                                    : dim3(static_cast<unsigned>(n_rows), 1u, 1u);
    if (hilo) {
        quant_f32_to_nvfp4_kernel<true><<<grid, 256u, 0u, st>>>(
            x, x_stride, n_rows, n_in, cols, use_t ? tiles : nullptr, use_t ? n_tiles : 0, out_fp4, out_sf, out_rsc);
    } else {
        quant_f32_to_nvfp4_kernel<false><<<grid, 256u, 0u, st>>>(
            x, x_stride, n_rows, n_in, cols, use_t ? tiles : nullptr, use_t ? n_tiles : 0, out_fp4, out_sf, out_rsc);
    }
}

void launch_dense_nvfp4_mxf4nvf4(const q4a_mm & a, const uint8_t * scratch, int32_t n_x_rows,
                                 bool hilo, cudaStream_t st) {
    if (a.T <= 0 || a.w.n_out <= 0 || a.w.n_in <= 0 || scratch == nullptr) { return; }
    const uint8_t * x_fp4 = nullptr;
    const uint8_t * x_sf  = nullptr;
    const float *   x_rsc = nullptr;
    nvfp4_scratch_ptrs(scratch, n_x_rows > 0 ? n_x_rows : a.T, a.w.n_in, hilo, x_fp4, x_sf, x_rsc);
    if (a.T <= 16) {
        g_stats.nvfp4_dense_64x16.fetch_add(1, std::memory_order_relaxed);
        const dim3 grid(static_cast<unsigned>((a.w.n_out + 63) / 64), 1u, 1u);
        if (hilo) {
            nvfp4_mxf4nvf4_64x16_k64_kernel<false, true><<<grid, 128u, 0u, st>>>(a, 1, false, x_fp4, x_sf, x_rsc);
        } else {
            nvfp4_mxf4nvf4_64x16_k64_kernel<false, false><<<grid, 128u, 0u, st>>>(a, 1, false, x_fp4, x_sf, x_rsc);
        }
        return;
    }
    g_stats.nvfp4_dense_128x64.fetch_add(1, std::memory_order_relaxed);
    const dim3 grid(static_cast<unsigned>((a.w.n_out + 127) / 128),
                    static_cast<unsigned>((a.T + 63) / 64), 1u);
    if (hilo) {
        nvfp4_mxf4nvf4_128x64_k64_kernel<false, true><<<grid, 256u, 0u, st>>>(a, 1, false, x_fp4, x_sf, x_rsc);
    } else {
        nvfp4_mxf4nvf4_128x64_k64_kernel<false, false><<<grid, 256u, 0u, st>>>(a, 1, false, x_fp4, x_sf, x_rsc);
    }
}

void launch_grouped_nvfp4_mxf4nvf4(const q4a_mm & a, int32_t x_div, const uint8_t * scratch, int32_t n_x_rows,
                                   bool hilo, cudaStream_t st, bool compact_x) {
    if (a.n_tiles <= 0 || a.w.n_out <= 0 || a.w.n_in <= 0 || a.tiles == nullptr || scratch == nullptr) { return; }
    const uint8_t * x_fp4 = nullptr;
    const uint8_t * x_sf  = nullptr;
    const float *   x_rsc = nullptr;
    const int32_t   xr    = n_x_rows > 0 ? n_x_rows : ((x_div > 1) ? ((a.T + x_div - 1) / x_div) : a.T);
    nvfp4_scratch_ptrs(scratch, xr, a.w.n_in, hilo, x_fp4, x_sf, x_rsc);
    if (a.T > 0 && a.T <= 16) {
        g_stats.nvfp4_group_64x16.fetch_add(1, std::memory_order_relaxed);
        const dim3 grid(static_cast<unsigned>((a.w.n_out + 63) / 64),
                        static_cast<unsigned>(a.n_tiles), 1u);
        if (hilo) {
            nvfp4_mxf4nvf4_64x16_k64_kernel<true, true><<<grid, 128u, 0u, st>>>(a, x_div, compact_x, x_fp4, x_sf, x_rsc);
        } else {
            nvfp4_mxf4nvf4_64x16_k64_kernel<true, false><<<grid, 128u, 0u, st>>>(a, x_div, compact_x, x_fp4, x_sf, x_rsc);
        }
        return;
    }
    g_stats.nvfp4_group_128x64.fetch_add(1, std::memory_order_relaxed);
    const dim3 grid(static_cast<unsigned>((a.w.n_out + 127) / 128),
                    static_cast<unsigned>(a.n_tiles), 1u);
    if (hilo) {
        nvfp4_mxf4nvf4_128x64_k64_kernel<true, true><<<grid, 256u, 0u, st>>>(a, x_div, compact_x, x_fp4, x_sf, x_rsc);
    } else {
        nvfp4_mxf4nvf4_128x64_k64_kernel<true, false><<<grid, 256u, 0u, st>>>(a, x_div, compact_x, x_fp4, x_sf, x_rsc);
    }
}

void launch_quant_hy4_q8_to_nvfp4(const q4a_hy4 & a, uint8_t * scratch, bool hilo, cudaStream_t st) {
    if (a.T <= 0 || a.E <= 0 || (a.E & 63) != 0 || scratch == nullptr) { return; }
    g_stats.quant_nvfp4.fetch_add(1, std::memory_order_relaxed);
    const uint64_t fp4_b = (((uint64_t) a.T * (uint64_t) (hilo ? a.E : (a.E >> 1))) + 255ull) & ~255ull;
    const uint64_t sf_b  = (((uint64_t) a.T * (uint64_t) (hilo ? (a.E >> 3) : (a.E >> 4))) + 255ull) & ~255ull;
    uint8_t * const x_fp4 = scratch;
    uint8_t * const x_sf  = scratch + fp4_b;
    float * const   x_rsc = reinterpret_cast<float *>(scratch + fp4_b + sf_b);
    const uint8_t * const q8_in = reinterpret_cast<const uint8_t *>(a.x);
    if (hilo) {
        quant_hy4_q8_to_nvfp4_kernel<true><<<static_cast<unsigned>(a.T), 256u, 0u, st>>>(
            q8_in, a.T, a.E, x_fp4, x_sf, x_rsc);
    } else {
        quant_hy4_q8_to_nvfp4_kernel<false><<<static_cast<unsigned>(a.T), 256u, 0u, st>>>(
            q8_in, a.T, a.E, x_fp4, x_sf, x_rsc);
    }
}

void launch_hy4_dense_nvfp4_mxf4nvf4_gemm(const q4a_hy4 & a, const uint8_t * scratch, bool hilo, cudaStream_t st) {
    const int n_proj = (a.slot > 0) ? a.slot : 1;
    if (a.T <= 0 || a.E <= 0 || (a.E & 63) != 0 || scratch == nullptr) { return; }
    const uint8_t * x_fp4 = nullptr;
    const uint8_t * x_sf  = nullptr;
    const float *   x_rsc = nullptr;
    nvfp4_scratch_ptrs(scratch, a.T, a.E, hilo, x_fp4, x_sf, x_rsc);
    g_stats.hy4_nvfp4_dense.fetch_add(1, std::memory_order_relaxed);
    const unsigned gx0 = static_cast<unsigned>((a.w_g.n_out + 127) / 128);
    const unsigned gx1 = (n_proj >= 2) ? static_cast<unsigned>((a.w_u.n_out + 127) / 128) : 0u;
    const unsigned gx2 = (n_proj >= 3) ? static_cast<unsigned>((a.H + 127) / 128) : 0u;
    const dim3     grid(gx0 + gx1 + gx2, static_cast<unsigned>((a.T + 63) / 64), 1u);
    if (hilo) {
        hy4_dense_nvfp4_mxf4nvf4_128x64_k64_kernel<true><<<grid, 256u, 0u, st>>>(a, x_fp4, x_sf, x_rsc);
    } else {
        hy4_dense_nvfp4_mxf4nvf4_128x64_k64_kernel<false><<<grid, 256u, 0u, st>>>(a, x_fp4, x_sf, x_rsc);
    }
}

void launch_hy4_dense_nvfp4_mxf4nvf4(const q4a_hy4 & a, uint8_t * scratch, bool hilo, cudaStream_t st) {
    launch_quant_hy4_q8_to_nvfp4(a, scratch, hilo, st);
    if (cudaPeekAtLastError() != cudaSuccess) { return; }
    launch_hy4_dense_nvfp4_mxf4nvf4_gemm(a, scratch, hilo, st);
}

}  // namespace q4g_sm120a

// Ready-to-hook C ABI entrypoint for q4g_backend.cu (1-line dispatch at moe_pf_grouped_mm) and tests (#2009).
extern "C" bool q4g_sm120a_mxfp4_moe_up_relu2_mxfp8(void * stream, const q4a_mm * a, int32_t x_div,
                                                    int32_t x_rows, const uint8_t * x_fp8,
                                                    const uint8_t * x_sf, uint8_t * out_fp8,
                                                    uint8_t * out_sf, float clamp_limit) {
    if (q4g_sm120a::disabled_env() || a == nullptr || a->w.type != q4::T_MXFP4 ||
        a->n_tiles <= 0 || a->T <= 0 || a->w.n_out <= 0 || a->w.n_in <= 0 ||
        (a->w.n_in & 63) != 0 || (a->w.n_out & 31) != 0 || a->tiles == nullptr ||
        a->max_experts <= 0 || x_div < 1 || x_rows <= 0 ||
        x_fp8 == nullptr || x_sf == nullptr || out_fp8 == nullptr || out_sf == nullptr) {
        return false;
    }
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) { return false; }
    cudaDeviceProp pr{};
    if (cudaGetDeviceProperties(&pr, dev) != cudaSuccess || pr.major < 12 ||
        !q4g_sm120a::binary_ready(pr.major, pr.minor)) {
        return false;
    }
    q4g_sm120a::launch_grouped_mxfp4_w4a8_relu2_mxfp8(
        *a, x_div, x_rows, x_fp8, x_sf, out_fp8, out_sf, clamp_limit, static_cast<cudaStream_t>(stream));
    return cudaPeekAtLastError() == cudaSuccess;
}

extern "C" uint64_t q4g_sm120a_relu2_mxfp8_dispatch_count() {
    return q4g_sm120a::g_relu2_mxfp8_dispatches.load(std::memory_order_relaxed);
}

extern "C" void q4g_sm120a_reset_relu2_mxfp8_dispatch_count() {
    q4g_sm120a::g_relu2_mxfp8_dispatches.store(0u, std::memory_order_relaxed);
}
