// src/hy4/hy4_sm120a.cu - Native Blackwell (sm_120a / sm_121a) NVFP4 (CUDA_R_4F_E2M1 + VEC16_UE4M3) quantization kernels.
// Isolated compilation unit built with CUDA_ARCHITECTURES "120a-real" so hardware cvt.rn.satfinite.e2m1x2.f32
// executes natively (~3.4x faster than generic sm_120 emulation) while keeping hy4_kernels.cu portable across sm_80+.
#include "hy4_kernels.cuh"

#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_fp4.h>

#include <algorithm>
#include <atomic>
#include <cstdint>

namespace hy4::k {

namespace {

__device__ __forceinline__ uint8_t f2_to_e2m1x2_sm120a(float a, float b) {
    return (uint8_t) __nv_cvt_float2_to_fp4x2(make_float2(a, b), __NV_E2M1, cudaRoundNearest);
}

__device__ __forceinline__ uint8_t f1_to_e4m3_sm120a(float a) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    uint16_t out;
    asm volatile("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %1;" : "=h"(out) : "f"(a));
    return (uint8_t) (out & 0xffu);
#else
    return __nv_fp8_e4m3(a).__x;
#endif
}

__device__ __forceinline__ float e4m3_to_f32_sm120a(uint8_t u) {
    __nv_fp8_e4m3 x;
    x.__x = u;
    return (float) x;
}

__device__ __forceinline__ float4 bf16x4_to_f32_sm120a(uint2 raw) {
    return make_float4(__uint_as_float(raw.x << 16), __uint_as_float(raw.x & 0xffff0000u),
                       __uint_as_float(raw.y << 16), __uint_as_float(raw.y & 0xffff0000u));
}

__device__ __forceinline__ uint32_t f32_to_bf16_bits_sm120a(float f) {
    uint32_t u = __float_as_uint(f);
    u += 0x7fffu + ((u >> 16) & 1u);
    return u >> 16;
}

__device__ __forceinline__ uint2 f32_to_bf16x4_sm120a(float4 v) {
    return make_uint2(f32_to_bf16_bits_sm120a(v.x) | (f32_to_bf16_bits_sm120a(v.y) << 16),
                      f32_to_bf16_bits_sm120a(v.z) | (f32_to_bf16_bits_sm120a(v.w) << 16));
}

__device__ __forceinline__ float2 e2m1x2_to_f2_sm120a(uint8_t b) {
    const __half2 h = static_cast<__half2>(__nv_cvt_fp4x2_to_halfraw2((__nv_fp4x2_storage_t) b, __NV_E2M1));
    return make_float2(__low2float(h), __high2float(h));
}

// Standard NVIDIA Blackwell (sm_100/sm_120) 128x4 swizzled VEC16 block-scale factor index:
// Tile (r/128, kb/4) occupies 512 bytes: (r % 32) * 16 + ((r % 128) / 32) * 4 + (kb % 4)
__device__ __forceinline__ size_t sf_idx_sm120a(int r, int kb, int n_ktiles) {
    return ((size_t) (r >> 7) * (size_t) n_ktiles + (size_t) (kb >> 2)) * 512ull +
           (size_t) (r & 31) * 16ull + (size_t) ((r & 127) >> 5) * 4ull + (size_t) (kb & 3);
}

__global__ void __launch_bounds__(256) zero_u32_sm120a_kernel(uint32_t* __restrict__ p, size_t n4) {
    for (size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x; i < n4; i += (size_t) gridDim.x * blockDim.x)
        p[i] = 0u;
}

static inline void zero_sf_sm120a(uint8_t* sf, size_t bytes, cudaStream_t s) {
    const size_t n4 = bytes >> 2;
    if (n4 == 0) return;
    const unsigned nb = (unsigned) std::min<size_t>(512, (n4 + 255) / 256);
    zero_u32_sm120a_kernel<<<nb, 256, 0, s>>>((uint32_t*) sf, n4);
}

// Quantize Q8_0 [N][K] -> NVFP4 [N][K/2] + 128x4 swizzled UE4M3 scales [sf_bytes]
// 8 threads per Q8_0 block = 4 threads per 16-element NVFP4 micro-block!
__global__ void __launch_bounds__(256)
q80_to_nvfp4_vec16_kernel(const uint8_t* __restrict__ w, size_t w_ld, int N, int nkb32, float prescale,
                          uint8_t* __restrict__ w4, uint8_t* __restrict__ sf, int n_ktiles) {
    const int KB = nkb32 * 2;   // 16-element micro-blocks per row
    const int tid = (int) threadIdx.x;
    const int sub = tid & 3;    // 0..3 within 16-element micro-block (4 weights/thread)
    const int grp = tid >> 2;   // 0..63 micro-blocks per 256-thread block
    const size_t total_blk = (size_t) N * (size_t) KB;
    const size_t bi = (size_t) blockIdx.x * 64ull + (size_t) grp;
    if (bi >= total_blk) return;
    const int r = (int) (bi / (size_t) KB);
    const int kb16 = (int) (bi % (size_t) KB);
    const int b32 = kb16 >> 1;
    const int half = kb16 & 1;   // 0: elements 0..15, 1: elements 16..31 of Q8_0 block
    const uint8_t* blk = w + (size_t) r * w_ld + (size_t) b32 * 34ull;
    const float d = __half2float(__ushort_as_half(*(const uint16_t*) blk));
    const int off = 2 + half * 16 + sub * 4;
    const uint16_t h0 = *(const uint16_t*) (blk + off);
    const uint16_t h1 = *(const uint16_t*) (blk + off + 2);
    const uint32_t q = (uint32_t) h0 | ((uint32_t) h1 << 16);
    const char4 c = *(const char4*) &q;
    const float v0 = (float) c.x * d, v1 = (float) c.y * d, v2 = (float) c.z * d, v3 = (float) c.w * d;
    float am = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
    am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 1));
    am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 2));
    const float s_raw = fmaxf(am * prescale / 6.0f, 1e-6f);
    const uint8_t sf_u = f1_to_e4m3_sm120a(s_raw);
    const float s_real = e4m3_to_f32_sm120a(sf_u);
    const float inv = (s_real > 0.0f) ? (prescale / s_real) : 0.0f;
    const uint8_t b0 = f2_to_e2m1x2_sm120a(v0 * inv, v1 * inv);
    const uint8_t b1 = f2_to_e2m1x2_sm120a(v2 * inv, v3 * inv);
    *(uint16_t*) (w4 + (size_t) r * (size_t) (nkb32 * 16) + (size_t) kb16 * 8ull + (size_t) sub * 2ull) =
        (uint16_t) b0 | ((uint16_t) b1 << 8);
    if (sub == 0) sf[sf_idx_sm120a(r, kb16, n_ktiles)] = sf_u;
}

// Quantize BF16 [N][K] weights (row stride w_ld_bytes) -> NVFP4 + swizzled UE4M3 scales
__global__ void __launch_bounds__(256)
bf16_w_to_nvfp4_vec16_kernel(const uint8_t* __restrict__ w, size_t w_ld_bytes, int N, int K, float prescale,
                             uint8_t* __restrict__ w4, uint8_t* __restrict__ sf, int n_ktiles) {
    const int KB = K >> 4;
    const int tid = (int) threadIdx.x;
    const int sub = tid & 3;
    const int grp = tid >> 2;
    const size_t total_blk = (size_t) N * (size_t) KB;
    const size_t bi = (size_t) blockIdx.x * 64ull + (size_t) grp;
    if (bi >= total_blk) return;
    const int r = (int) (bi / (size_t) KB);
    const int kb16 = (int) (bi % (size_t) KB);
    const uint2 raw = *(const uint2*) (w + (size_t) r * w_ld_bytes + (size_t) (kb16 * 16 + sub * 4) * 2ull);
    const float4 v = bf16x4_to_f32_sm120a(raw);
    float am = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
    am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 1));
    am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 2));
    const float s_raw = fmaxf(am * prescale / 6.0f, 1e-6f);
    const uint8_t sf_u = f1_to_e4m3_sm120a(s_raw);
    const float s_real = e4m3_to_f32_sm120a(sf_u);
    const float inv = (s_real > 0.0f) ? (prescale / s_real) : 0.0f;
    const uint8_t b0 = f2_to_e2m1x2_sm120a(v.x * inv, v.y * inv);
    const uint8_t b1 = f2_to_e2m1x2_sm120a(v.z * inv, v.w * inv);
    *(uint16_t*) (w4 + (size_t) r * (size_t) (K >> 1) + (size_t) kb16 * 8ull + (size_t) sub * 2ull) =
        (uint16_t) b0 | ((uint16_t) b1 << 8);
    if (sub == 0) sf[sf_idx_sm120a(r, kb16, n_ktiles)] = sf_u;
}

// Quantize activations x [T][K] (SRC_MODE: 0=F32 strided, 1=F16 packed, 2=BF16 packed) -> NVFP4 [Tp][K/2] + swizzled UE4M3 scales
template <int SRC_MODE>
__global__ void __launch_bounds__(256)
to_nvfp4_vec16_kernel(const void* __restrict__ x_raw, size_t ldx, int T, int Tp, int K, float prescale,
                      uint8_t* __restrict__ x4, uint8_t* __restrict__ sf, int n_ktiles) {
    const int KB = K >> 4;
    const size_t total_blk = (size_t) Tp * (size_t) KB;
    const int tid = (int) threadIdx.x;
    const int sub = tid & 3;
    const int grp = tid >> 2;
    for (size_t bi = (size_t) blockIdx.x * 64ull + (size_t) grp; bi < total_blk;
         bi += (size_t) gridDim.x * 64ull) {
        const int r = (int) (bi / (size_t) KB);
        const int kb = (int) (bi % (size_t) KB);
        if (r >= T) {
            *(uint16_t*) (x4 + (size_t) r * (size_t) (K >> 1) + (size_t) kb * 8ull + (size_t) sub * 2ull) = 0u;
            if (sub == 0) sf[sf_idx_sm120a(r, kb, n_ktiles)] = 0u;
            continue;
        }
        float4 v;
        if constexpr (SRC_MODE == 0) {
            v = *(const float4*) ((const float*) x_raw + (size_t) r * ldx + (size_t) kb * 16ull + sub * 4);
        } else if constexpr (SRC_MODE == 1) {
            const uint2 raw =
                *(const uint2*) ((const uint16_t*) x_raw + (size_t) r * (size_t) K + (size_t) kb * 16ull + sub * 4);
            const __half2 h0 = *(const __half2*) &raw.x, h1 = *(const __half2*) &raw.y;
            v = make_float4(__low2float(h0), __high2float(h0), __low2float(h1), __high2float(h1));
        } else {
            const uint2 raw =
                *(const uint2*) ((const uint16_t*) x_raw + (size_t) r * (size_t) K + (size_t) kb * 16ull + sub * 4);
            v = bf16x4_to_f32_sm120a(raw);
        }
        float am = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
        am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 1));
        am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 2));
        const float s_raw = fmaxf(am * prescale / 6.0f, 1e-6f);
        const uint8_t sf_u = f1_to_e4m3_sm120a(s_raw);
        const float s_real = e4m3_to_f32_sm120a(sf_u);
        const float inv = (s_real > 0.0f) ? (prescale / s_real) : 0.0f;
        const uint8_t b0 = f2_to_e2m1x2_sm120a(v.x * inv, v.y * inv);
        const uint8_t b1 = f2_to_e2m1x2_sm120a(v.z * inv, v.w * inv);
        *(uint16_t*) (x4 + (size_t) r * (size_t) (K >> 1) + (size_t) kb * 8ull + (size_t) sub * 2ull) =
            (uint16_t) b0 | ((uint16_t) b1 << 8);
        if (sub == 0) sf[sf_idx_sm120a(r, kb, n_ktiles)] = sf_u;
    }
}

// Fused SwiGLU (silu(gate) * up) -> NVFP4 + swizzled UE4M3 scales (eliminates intermediate gp.hd DRAM round-trip!)
__global__ void __launch_bounds__(256)
swiglu_to_nvfp4_vec16_kernel(const float* __restrict__ gate, const float* __restrict__ up, int T, int Tp, int K,
                             float prescale, uint8_t* __restrict__ x4, uint8_t* __restrict__ sf, int n_ktiles) {
    const int KB = K >> 4;
    const size_t total_blk = (size_t) Tp * (size_t) KB;
    const int tid = (int) threadIdx.x, sub = tid & 3, grp = tid >> 2;
    for (size_t bi = (size_t) blockIdx.x * 64ull + (size_t) grp; bi < total_blk;
         bi += (size_t) gridDim.x * 64ull) {
        const int r = (int) (bi / (size_t) KB);
        const int kb = (int) (bi % (size_t) KB);
        if (r >= T) {
            *(uint16_t*) (x4 + (size_t) r * (size_t) (K >> 1) + (size_t) kb * 8ull + (size_t) sub * 2ull) = 0u;
            if (sub == 0) sf[sf_idx_sm120a(r, kb, n_ktiles)] = 0u;
            continue;
        }
        const size_t off = (size_t) r * (size_t) K + (size_t) kb * 16ull + (size_t) sub * 4ull;
        const float4 gv = *(const float4*) (gate + off);
        const float4 uv = *(const float4*) (up + off);
        const float4 v = make_float4((gv.x / (1.0f + __expf(-gv.x))) * uv.x,
                                     (gv.y / (1.0f + __expf(-gv.y))) * uv.y,
                                     (gv.z / (1.0f + __expf(-gv.z))) * uv.z,
                                     (gv.w / (1.0f + __expf(-gv.w))) * uv.w);
        float am = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
        am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 1));
        am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 2));
        const float s_raw = fmaxf(am * prescale / 6.0f, 1e-6f);
        const uint8_t sf_u = f1_to_e4m3_sm120a(s_raw);
        const float s_real = e4m3_to_f32_sm120a(sf_u);
        const float inv = (s_real > 0.0f) ? (prescale / s_real) : 0.0f;
        const uint8_t b0 = f2_to_e2m1x2_sm120a(v.x * inv, v.y * inv);
        const uint8_t b1 = f2_to_e2m1x2_sm120a(v.z * inv, v.w * inv);
        *(uint16_t*) (x4 + (size_t) r * (size_t) (K >> 1) + (size_t) kb * 8ull + (size_t) sub * 2ull) =
            (uint16_t) b0 | ((uint16_t) b1 << 8);
        if (sub == 0) sf[sf_idx_sm120a(r, kb, n_ktiles)] = sf_u;
    }
}

// Fused sigmoid_mul_f16 (a16 * sigmoid(g)) -> NVFP4 + swizzled UE4M3 scales (eliminates intermediate gp.ob DRAM!)
__global__ void __launch_bounds__(256)
sigmoid_mul_f16_to_nvfp4_vec16_kernel(const uint16_t* __restrict__ a16, const float* __restrict__ g, int T, int Tp,
                                      int K, float prescale, uint8_t* __restrict__ x4, uint8_t* __restrict__ sf,
                                      int n_ktiles) {
    const int KB = K >> 4;
    const size_t total_blk = (size_t) Tp * (size_t) KB;
    const int tid = (int) threadIdx.x, sub = tid & 3, grp = tid >> 2;
    for (size_t bi = (size_t) blockIdx.x * 64ull + (size_t) grp; bi < total_blk;
         bi += (size_t) gridDim.x * 64ull) {
        const int r = (int) (bi / (size_t) KB);
        const int kb = (int) (bi % (size_t) KB);
        if (r >= T) {
            *(uint16_t*) (x4 + (size_t) r * (size_t) (K >> 1) + (size_t) kb * 8ull + (size_t) sub * 2ull) = 0u;
            if (sub == 0) sf[sf_idx_sm120a(r, kb, n_ktiles)] = 0u;
            continue;
        }
        const size_t off = (size_t) r * (size_t) K + (size_t) kb * 16ull + (size_t) sub * 4ull;
        const uint2 au = *(const uint2*) (a16 + off);
        const __half2 h0 = *(const __half2*) &au.x, h1 = *(const __half2*) &au.y;
        const float4 gv = *(const float4*) (g + off);
        const float4 v = make_float4(__low2float(h0) / (1.0f + __expf(-gv.x)),
                                     __high2float(h0) / (1.0f + __expf(-gv.y)),
                                     __low2float(h1) / (1.0f + __expf(-gv.z)),
                                     __high2float(h1) / (1.0f + __expf(-gv.w)));
        float am = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
        am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 1));
        am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 2));
        const float s_raw = fmaxf(am * prescale / 6.0f, 1e-6f);
        const uint8_t sf_u = f1_to_e4m3_sm120a(s_raw);
        const float s_real = e4m3_to_f32_sm120a(sf_u);
        const float inv = (s_real > 0.0f) ? (prescale / s_real) : 0.0f;
        const uint8_t b0 = f2_to_e2m1x2_sm120a(v.x * inv, v.y * inv);
        const uint8_t b1 = f2_to_e2m1x2_sm120a(v.z * inv, v.w * inv);
        *(uint16_t*) (x4 + (size_t) r * (size_t) (K >> 1) + (size_t) kb * 8ull + (size_t) sub * 2ull) =
            (uint16_t) b0 | ((uint16_t) b1 << 8);
        if (sub == 0) sf[sf_idx_sm120a(r, kb, n_ktiles)] = sf_u;
    }
}

__device__ __forceinline__ float warp_sum_sm120a(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}
__device__ __forceinline__ float sigmoidf_sm120a(float x) { return 1.0f / (1.0f + __expf(-x)); }

// Fused HC post + pre directly emitting NVFP4 (x4 + 128x4 swizzled UE4M3 scales) from Pass-2 registers!
// Eliminates 12.6 MB cur_16 write (when cur_16 == nullptr) AND eliminates to_nvfp4_vec16_kernel completely!
template <int MAX_Q, bool Y_BF16>
__global__ void __launch_bounds__(256)
hc_post_pre_prompt_bf16_fn16_2tok_smem_nvfp4_kernel(
    uint16_t* __restrict__ x16, int T, int Tp, int E, const void* __restrict__ y_raw,
    const void* __restrict__ y_add_raw, const float* __restrict__ post_prev, const float* __restrict__ w_post,
    float eps, const uint16_t* __restrict__ fn16, const float* __restrict__ scale, const float* __restrict__ base,
    float hc_eps, float mag, float* __restrict__ post_next, const float* __restrict__ nw, float neps,
    uint8_t* __restrict__ x4, uint8_t* __restrict__ xsf, float prescale, int n_ktiles,
    uint16_t* __restrict__ cur_16, bool cur_as_f16) {
    extern __shared__ uint2 s_x[];   // [2][4][MAX_Q][256] uint2 (48 KB for MAX_Q=3)
    __shared__ float sh_w[8][2][9];
    __shared__ float s_ry[2], s_rc;
    __shared__ float s_pre[2][4];
    const int t0 = (int) blockIdx.x * 2;
    const int nt = min(2, max(0, T - t0));
    const int ntp = min(2, max(0, Tp - t0));
    const int tid = (int) threadIdx.x, wp = tid >> 5, lane = tid & 31;
    const int sub = tid & 3;
    const int HE = 4 * E;

    if (nt == 0) {
        for (int b = 0; b < ntp; ++b) {
            const int r = t0 + b;
#pragma unroll
            for (int q = 0; q < MAX_Q; ++q) {
                const int d = (q * 256 + tid) * 4;
                if (d < E) {
                    const int kb = d >> 4;
                    *(uint16_t*) (x4 + (size_t) r * (size_t) (E >> 1) + (size_t) (d >> 1)) = 0u;
                    if (sub == 0) xsf[sf_idx_sm120a(r, kb, n_ktiles)] = 0u;
                }
            }
        }
        return;
    }

    float pw[2][4];
#pragma unroll
    for (int b = 0; b < 2; ++b) {
        if (b < nt) {
            const float4 p4 = *(const float4*) (post_prev + (size_t) (t0 + b) * 4);
            pw[b][0] = p4.x; pw[b][1] = p4.y; pw[b][2] = p4.z; pw[b][3] = p4.w;
        } else {
            pw[b][0] = pw[b][1] = pw[b][2] = pw[b][3] = 0.0f;
        }
    }

    // Pass 0: compute RMS of y (+ y_add) AND cache exact FP32 (y + y_add) into s_x slots s=2,3
    // (0 extra SMEM, 0 extra regs, eliminates 100% of Pass-1 y + y_add DRAM reads = -7.1 GB over 8K!)
    float ss_y[2] = {};
#pragma unroll
    for (int q = 0; q < MAX_Q; ++q) {
        const int d = (q * 256 + tid) * 4;
        if (d < E) {
#pragma unroll
            for (int b = 0; b < 2; ++b) {
                if (b < nt) {
                    float4 v = Y_BF16 ? bf16x4_to_f32_sm120a(*(const uint2*) ((const uint16_t*) y_raw + (size_t) (t0 + b) * E + d))
                                      : *(const float4*) ((const float*) y_raw + (size_t) (t0 + b) * E + d);
                    if (y_add_raw) {
                        const float4 va =
                            Y_BF16 ? bf16x4_to_f32_sm120a(*(const uint2*) ((const uint16_t*) y_add_raw + (size_t) (t0 + b) * E + d))
                                   : *(const float4*) ((const float*) y_add_raw + (size_t) (t0 + b) * E + d);
                        v.x += va.x; v.y += va.y; v.z += va.z; v.w += va.w;
                    }
                    ss_y[b] += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
                    s_x[((b * 4 + 2) * MAX_Q + q) * 256 + tid] = make_uint2(__float_as_uint(v.x), __float_as_uint(v.y));
                    s_x[((b * 4 + 3) * MAX_Q + q) * 256 + tid] = make_uint2(__float_as_uint(v.z), __float_as_uint(v.w));
                }
            }
        }
    }
#pragma unroll
    for (int b = 0; b < 2; ++b) {
        const float v = warp_sum_sm120a(ss_y[b]);
        if (lane == 0) sh_w[wp][b][0] = v;
    }
    __syncthreads();
    if (tid < 2) {
        float s = 0.0f;
#pragma unroll
        for (int w = 0; w < 8; ++w) s += sh_w[w][tid][0];
        s_ry[tid] = rsqrtf(s / (float) E + eps);
    }
    __syncthreads();
    const float ry[2] = {s_ry[0], s_ry[1]};

    float acc[2][9] = {};
#pragma unroll
    for (int q = 0; q < MAX_Q; ++q) {
        const int d = (q * 256 + tid) * 4;
        if (d < E) {
            const float4 wv = *(const float4*) (w_post + d);
            float4 yv[2];
#pragma unroll
            for (int b = 0; b < 2; ++b) {
                if (b < nt) {
                    const uint2 p0 = s_x[((b * 4 + 2) * MAX_Q + q) * 256 + tid];
                    const uint2 p1 = s_x[((b * 4 + 3) * MAX_Q + q) * 256 + tid];
                    const float sc = ry[b];
                    yv[b] = make_float4(__uint_as_float(p0.x) * sc * wv.x, __uint_as_float(p0.y) * sc * wv.y,
                                        __uint_as_float(p1.x) * sc * wv.z, __uint_as_float(p1.y) * sc * wv.w);
                } else {
                    yv[b] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                }
            }
#pragma unroll
            for (int s = 0; s < 4; ++s) {
                const int idx = s * E + d;
                const uint4 f0 = *(const uint4*) (fn16 + (size_t) (idx + 0) * 8);
                const uint4 f1 = *(const uint4*) (fn16 + (size_t) (idx + 1) * 8);
                const uint4 f2 = *(const uint4*) (fn16 + (size_t) (idx + 2) * 8);
                const uint4 f3 = *(const uint4*) (fn16 + (size_t) (idx + 3) * 8);
                const float4 w0a = bf16x4_to_f32_sm120a(make_uint2(f0.x, f0.y)), w0b = bf16x4_to_f32_sm120a(make_uint2(f0.z, f0.w));
                const float4 w1a = bf16x4_to_f32_sm120a(make_uint2(f1.x, f1.y)), w1b = bf16x4_to_f32_sm120a(make_uint2(f1.z, f1.w));
                const float4 w2a = bf16x4_to_f32_sm120a(make_uint2(f2.x, f2.y)), w2b = bf16x4_to_f32_sm120a(make_uint2(f2.z, f2.w));
                const float4 w3a = bf16x4_to_f32_sm120a(make_uint2(f3.x, f3.y)), w3b = bf16x4_to_f32_sm120a(make_uint2(f3.z, f3.w));
#pragma unroll
                for (int b = 0; b < 2; ++b) {
                    if (b < nt) {
                        uint2* xp = (uint2*) (x16 + (size_t) (t0 + b) * HE + idx);
                        float4 xv = bf16x4_to_f32_sm120a(*xp);
                        const float p = pw[b][s];
                        xv.x = fmaf(yv[b].x, p, xv.x);
                        xv.y = fmaf(yv[b].y, p, xv.y);
                        xv.z = fmaf(yv[b].z, p, xv.z);
                        xv.w = fmaf(yv[b].w, p, xv.w);
                        const uint2 xb = f32_to_bf16x4_sm120a(xv);
                        *xp = xb;
                        s_x[((b * 4 + s) * MAX_Q + q) * 256 + tid] = xb;
                        acc[b][8] += xv.x * xv.x + xv.y * xv.y + xv.z * xv.z + xv.w * xv.w;
                        acc[b][0] = fmaf(w3a.x, xv.w, fmaf(w2a.x, xv.z, fmaf(w1a.x, xv.y, fmaf(w0a.x, xv.x, acc[b][0]))));
                        acc[b][1] = fmaf(w3a.y, xv.w, fmaf(w2a.y, xv.z, fmaf(w1a.y, xv.y, fmaf(w0a.y, xv.x, acc[b][1]))));
                        acc[b][2] = fmaf(w3a.z, xv.w, fmaf(w2a.z, xv.z, fmaf(w1a.z, xv.y, fmaf(w0a.z, xv.x, acc[b][2]))));
                        acc[b][3] = fmaf(w3a.w, xv.w, fmaf(w2a.w, xv.z, fmaf(w1a.w, xv.y, fmaf(w0a.w, xv.x, acc[b][3]))));
                        acc[b][4] = fmaf(w3b.x, xv.w, fmaf(w2b.x, xv.z, fmaf(w1b.x, xv.y, fmaf(w0b.x, xv.x, acc[b][4]))));
                        acc[b][5] = fmaf(w3b.y, xv.w, fmaf(w2b.y, xv.z, fmaf(w1b.y, xv.y, fmaf(w0b.y, xv.x, acc[b][5]))));
                        acc[b][6] = fmaf(w3b.z, xv.w, fmaf(w2b.z, xv.z, fmaf(w1b.z, xv.y, fmaf(w0b.z, xv.x, acc[b][6]))));
                        acc[b][7] = fmaf(w3b.w, xv.w, fmaf(w2b.w, xv.z, fmaf(w1b.w, xv.y, fmaf(w0b.w, xv.x, acc[b][7]))));
                    }
                }
            }
        }
    }
#pragma unroll
    for (int b = 0; b < 2; ++b)
#pragma unroll
        for (int m = 0; m < 9; ++m) {
            const float v = warp_sum_sm120a(acc[b][m]);
            if (lane == 0) sh_w[wp][b][m] = v;
        }
    __syncthreads();
    if (tid < 18) {
        const int b = tid / 9, m = tid % 9;
        float s = 0.0f;
#pragma unroll
        for (int w = 0; w < 8; ++w) s += sh_w[w][b][m];
        sh_w[0][b][m] = s;
    }
    __syncthreads();
    if (tid < 8) {
        const int b = tid >> 2, s = tid & 3;
        if (b < nt) {
            const float rx = rsqrtf(sh_w[0][b][8] / (float) HE + eps);
            const float m0 = sh_w[0][b][s] * rx;
            const float m1 = sh_w[0][b][4 + s] * rx;
            s_pre[b][s] = sigmoidf_sm120a(m0 * scale[0] + base[s]) + hc_eps;
            post_next[(size_t) (t0 + b) * 4 + s] = sigmoidf_sm120a(m1 * scale[1] + base[4 + s]) * mag + hc_eps;
        }
    }
    __syncthreads();

    for (int b = 0; b < ntp; ++b) {
        const int r = t0 + b;
        if (b >= nt) {
#pragma unroll
            for (int q = 0; q < MAX_Q; ++q) {
                const int d = (q * 256 + tid) * 4;
                if (d < E) {
                    const int kb = d >> 4;
                    *(uint16_t*) (x4 + (size_t) r * (size_t) (E >> 1) + (size_t) (d >> 1)) = 0u;
                    if (sub == 0) xsf[sf_idx_sm120a(r, kb, n_ktiles)] = 0u;
                }
            }
            continue;
        }
        const float p0 = s_pre[b][0], p1 = s_pre[b][1], p2 = s_pre[b][2], p3 = s_pre[b][3];
        float4 cv[MAX_Q];
        float ss_c = 0.0f;
#pragma unroll
        for (int q = 0; q < MAX_Q; ++q) {
            const int d = (q * 256 + tid) * 4;
            if (d < E) {
                const float4 x0 = bf16x4_to_f32_sm120a(s_x[((b * 4 + 0) * MAX_Q + q) * 256 + tid]);
                const float4 x1 = bf16x4_to_f32_sm120a(s_x[((b * 4 + 1) * MAX_Q + q) * 256 + tid]);
                const float4 x2 = bf16x4_to_f32_sm120a(s_x[((b * 4 + 2) * MAX_Q + q) * 256 + tid]);
                const float4 x3 = bf16x4_to_f32_sm120a(s_x[((b * 4 + 3) * MAX_Q + q) * 256 + tid]);
                float4 v;
                v.x = fmaf(p3, x3.x, fmaf(p2, x2.x, fmaf(p1, x1.x, p0 * x0.x)));
                v.y = fmaf(p3, x3.y, fmaf(p2, x2.y, fmaf(p1, x1.y, p0 * x0.y)));
                v.z = fmaf(p3, x3.z, fmaf(p2, x2.z, fmaf(p1, x1.z, p0 * x0.z)));
                v.w = fmaf(p3, x3.w, fmaf(p2, x2.w, fmaf(p1, x1.w, p0 * x0.w)));
                cv[q] = v;
                ss_c += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
            }
        }
        float rc = 1.0f;
        if (nw) {
            ss_c = warp_sum_sm120a(ss_c);
            if (lane == 0) sh_w[wp][0][0] = ss_c;
            __syncthreads();
            if (tid == 0) {
                float s = 0.0f;
#pragma unroll
                for (int w = 0; w < 8; ++w) s += sh_w[w][0][0];
                s_rc = rsqrtf(s / (float) E + neps);
            }
            __syncthreads();
            rc = s_rc;
        }
#pragma unroll
        for (int q = 0; q < MAX_Q; ++q) {
            const int d = (q * 256 + tid) * 4;
            if (d < E) {
                float4 v = cv[q];
                if (nw) {
                    const float4 nwv = *(const float4*) (nw + d);
                    v.x *= rc * nwv.x; v.y *= rc * nwv.y; v.z *= rc * nwv.z; v.w *= rc * nwv.w;
                }
                if (cur_16) {
                    if (cur_as_f16) {
                        const __half2 h0 = __floats2half2_rn(v.x, v.y), h1 = __floats2half2_rn(v.z, v.w);
                        *(uint2*) (cur_16 + (size_t) r * E + d) =
                            make_uint2(*(const uint32_t*) &h0, *(const uint32_t*) &h1);
                    } else {
                        *(uint2*) (cur_16 + (size_t) r * E + d) = f32_to_bf16x4_sm120a(v);
                    }
                }
                float am = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
                am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 1));
                am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 2));
                const float s_raw = fmaxf(am * prescale / 6.0f, 1e-6f);
                const uint8_t sf_u = f1_to_e4m3_sm120a(s_raw);
                const float s_real = e4m3_to_f32_sm120a(sf_u);
                const float inv = (s_real > 0.0f) ? (prescale / s_real) : 0.0f;
                const uint8_t b0 = f2_to_e2m1x2_sm120a(v.x * inv, v.y * inv);
                const uint8_t b1 = f2_to_e2m1x2_sm120a(v.z * inv, v.w * inv);
                *(uint16_t*) (x4 + (size_t) r * (size_t) (E >> 1) + (size_t) (d >> 1)) =
                    (uint16_t) b0 | ((uint16_t) b1 << 8);
                if (sub == 0) xsf[sf_idx_sm120a(r, d >> 4, n_ktiles)] = sf_u;
            }
        }
    }
}

// Fast 2-tokens-per-block HC pre-only kernel using BF16 fn16 + 48 KB SMEM x16 cache + direct NVFP4 output!
// Replaces slow 654 us hc_pre_prompt_kernel on Layer 0 + Engram layers (~180 us, -9.5 ms/8K!)
template <int MAX_Q>
__global__ void __launch_bounds__(256)
hc_pre_prompt_bf16_fn16_2tok_smem_nvfp4_kernel(
    const uint16_t* __restrict__ x16, int T, int Tp, int E, const uint16_t* __restrict__ fn16,
    const float* __restrict__ scale, const float* __restrict__ base, float eps, float hc_eps, float mag,
    float* __restrict__ post_next, const float* __restrict__ nw, float neps, uint8_t* __restrict__ x4,
    uint8_t* __restrict__ xsf, float prescale, int n_ktiles) {
    extern __shared__ uint2 s_x[];   // [2][4][MAX_Q][256] uint2 (48 KB for MAX_Q=3)
    __shared__ float sh_w[8][2][9];
    __shared__ float s_rc;
    __shared__ float s_pre[2][4];
    const int t0 = (int) blockIdx.x * 2;
    const int nt = min(2, max(0, T - t0));
    const int ntp = min(2, max(0, Tp - t0));
    const int tid = (int) threadIdx.x, wp = tid >> 5, lane = tid & 31, sub = tid & 3;
    const int HE = 4 * E;

    if (nt == 0) {
        for (int b = 0; b < ntp; ++b) {
            const int r = t0 + b;
#pragma unroll
            for (int q = 0; q < MAX_Q; ++q) {
                const int d = (q * 256 + tid) * 4;
                if (d < E) {
                    *(uint16_t*) (x4 + (size_t) r * (size_t) (E >> 1) + (size_t) (d >> 1)) = 0u;
                    if (sub == 0) xsf[sf_idx_sm120a(r, d >> 4, n_ktiles)] = 0u;
                }
            }
        }
        return;
    }

    float acc[2][9] = {};
#pragma unroll
    for (int q = 0; q < MAX_Q; ++q) {
        const int d = (q * 256 + tid) * 4;
        if (d < E) {
#pragma unroll
            for (int s = 0; s < 4; ++s) {
                const int idx = s * E + d;
                const uint4 f0 = *(const uint4*) (fn16 + (size_t) (idx + 0) * 8);
                const uint4 f1 = *(const uint4*) (fn16 + (size_t) (idx + 1) * 8);
                const uint4 f2 = *(const uint4*) (fn16 + (size_t) (idx + 2) * 8);
                const uint4 f3 = *(const uint4*) (fn16 + (size_t) (idx + 3) * 8);
                const float4 w0a = bf16x4_to_f32_sm120a(make_uint2(f0.x, f0.y)), w0b = bf16x4_to_f32_sm120a(make_uint2(f0.z, f0.w));
                const float4 w1a = bf16x4_to_f32_sm120a(make_uint2(f1.x, f1.y)), w1b = bf16x4_to_f32_sm120a(make_uint2(f1.z, f1.w));
                const float4 w2a = bf16x4_to_f32_sm120a(make_uint2(f2.x, f2.y)), w2b = bf16x4_to_f32_sm120a(make_uint2(f2.z, f2.w));
                const float4 w3a = bf16x4_to_f32_sm120a(make_uint2(f3.x, f3.y)), w3b = bf16x4_to_f32_sm120a(make_uint2(f3.z, f3.w));
#pragma unroll
                for (int b = 0; b < 2; ++b) {
                    if (b < nt) {
                        const uint2 xb = *(const uint2*) (x16 + (size_t) (t0 + b) * HE + idx);
                        s_x[((b * 4 + s) * MAX_Q + q) * 256 + tid] = xb;
                        const float4 xv = bf16x4_to_f32_sm120a(xb);
                        acc[b][8] += xv.x * xv.x + xv.y * xv.y + xv.z * xv.z + xv.w * xv.w;
                        acc[b][0] = fmaf(w3a.x, xv.w, fmaf(w2a.x, xv.z, fmaf(w1a.x, xv.y, fmaf(w0a.x, xv.x, acc[b][0]))));
                        acc[b][1] = fmaf(w3a.y, xv.w, fmaf(w2a.y, xv.z, fmaf(w1a.y, xv.y, fmaf(w0a.y, xv.x, acc[b][1]))));
                        acc[b][2] = fmaf(w3a.z, xv.w, fmaf(w2a.z, xv.z, fmaf(w1a.z, xv.y, fmaf(w0a.z, xv.x, acc[b][2]))));
                        acc[b][3] = fmaf(w3a.w, xv.w, fmaf(w2a.w, xv.z, fmaf(w1a.w, xv.y, fmaf(w0a.w, xv.x, acc[b][3]))));
                        acc[b][4] = fmaf(w3b.x, xv.w, fmaf(w2b.x, xv.z, fmaf(w1b.x, xv.y, fmaf(w0b.x, xv.x, acc[b][4]))));
                        acc[b][5] = fmaf(w3b.y, xv.w, fmaf(w2b.y, xv.z, fmaf(w1b.y, xv.y, fmaf(w0b.y, xv.x, acc[b][5]))));
                        acc[b][6] = fmaf(w3b.z, xv.w, fmaf(w2b.z, xv.z, fmaf(w1b.z, xv.y, fmaf(w0b.z, xv.x, acc[b][6]))));
                        acc[b][7] = fmaf(w3b.w, xv.w, fmaf(w2b.w, xv.z, fmaf(w1b.w, xv.y, fmaf(w0b.w, xv.x, acc[b][7]))));
                    }
                }
            }
        }
    }
#pragma unroll
    for (int b = 0; b < 2; ++b)
#pragma unroll
        for (int m = 0; m < 9; ++m) {
            const float v = warp_sum_sm120a(acc[b][m]);
            if (lane == 0) sh_w[wp][b][m] = v;
        }
    __syncthreads();
    if (tid < 18) {
        const int b = tid / 9, m = tid % 9;
        float s = 0.0f;
#pragma unroll
        for (int w = 0; w < 8; ++w) s += sh_w[w][b][m];
        sh_w[0][b][m] = s;
    }
    __syncthreads();
    if (tid < 8) {
        const int b = tid >> 2, s = tid & 3;
        if (b < nt) {
            const float rx = rsqrtf(sh_w[0][b][8] / (float) HE + eps);
            const float m0 = sh_w[0][b][s] * rx;
            const float m1 = sh_w[0][b][4 + s] * rx;
            s_pre[b][s] = sigmoidf_sm120a(m0 * scale[0] + base[s]) + hc_eps;
            post_next[(size_t) (t0 + b) * 4 + s] = sigmoidf_sm120a(m1 * scale[1] + base[4 + s]) * mag + hc_eps;
        }
    }
    __syncthreads();

    for (int b = 0; b < ntp; ++b) {
        const int r = t0 + b;
        if (b >= nt) {
#pragma unroll
            for (int q = 0; q < MAX_Q; ++q) {
                const int d = (q * 256 + tid) * 4;
                if (d < E) {
                    *(uint16_t*) (x4 + (size_t) r * (size_t) (E >> 1) + (size_t) (d >> 1)) = 0u;
                    if (sub == 0) xsf[sf_idx_sm120a(r, d >> 4, n_ktiles)] = 0u;
                }
            }
            continue;
        }
        const float p0 = s_pre[b][0], p1 = s_pre[b][1], p2 = s_pre[b][2], p3 = s_pre[b][3];
        float4 cv[MAX_Q];
        float ss_c = 0.0f;
#pragma unroll
        for (int q = 0; q < MAX_Q; ++q) {
            const int d = (q * 256 + tid) * 4;
            if (d < E) {
                const float4 x0 = bf16x4_to_f32_sm120a(s_x[((b * 4 + 0) * MAX_Q + q) * 256 + tid]);
                const float4 x1 = bf16x4_to_f32_sm120a(s_x[((b * 4 + 1) * MAX_Q + q) * 256 + tid]);
                const float4 x2 = bf16x4_to_f32_sm120a(s_x[((b * 4 + 2) * MAX_Q + q) * 256 + tid]);
                const float4 x3 = bf16x4_to_f32_sm120a(s_x[((b * 4 + 3) * MAX_Q + q) * 256 + tid]);
                float4 v;
                v.x = fmaf(p3, x3.x, fmaf(p2, x2.x, fmaf(p1, x1.x, p0 * x0.x)));
                v.y = fmaf(p3, x3.y, fmaf(p2, x2.y, fmaf(p1, x1.y, p0 * x0.y)));
                v.z = fmaf(p3, x3.z, fmaf(p2, x2.z, fmaf(p1, x1.z, p0 * x0.z)));
                v.w = fmaf(p3, x3.w, fmaf(p2, x2.w, fmaf(p1, x1.w, p0 * x0.w)));
                cv[q] = v;
                ss_c += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
            }
        }
        float rc = 1.0f;
        if (nw) {
            ss_c = warp_sum_sm120a(ss_c);
            if (lane == 0) sh_w[wp][0][0] = ss_c;
            __syncthreads();
            if (tid == 0) {
                float s = 0.0f;
#pragma unroll
                for (int w = 0; w < 8; ++w) s += sh_w[w][0][0];
                s_rc = rsqrtf(s / (float) E + neps);
            }
            __syncthreads();
            rc = s_rc;
        }
#pragma unroll
        for (int q = 0; q < MAX_Q; ++q) {
            const int d = (q * 256 + tid) * 4;
            if (d < E) {
                float4 v = cv[q];
                if (nw) {
                    const float4 nwv = *(const float4*) (nw + d);
                    v.x *= rc * nwv.x; v.y *= rc * nwv.y; v.z *= rc * nwv.z; v.w *= rc * nwv.w;
                }
                float am = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
                am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 1));
                am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 2));
                const float s_raw = fmaxf(am * prescale / 6.0f, 1e-6f);
                const uint8_t sf_u = f1_to_e4m3_sm120a(s_raw);
                const float s_real = e4m3_to_f32_sm120a(sf_u);
                const float inv = (s_real > 0.0f) ? (prescale / s_real) : 0.0f;
                const uint8_t b0 = f2_to_e2m1x2_sm120a(v.x * inv, v.y * inv);
                const uint8_t b1 = f2_to_e2m1x2_sm120a(v.z * inv, v.w * inv);
                *(uint16_t*) (x4 + (size_t) r * (size_t) (E >> 1) + (size_t) (d >> 1)) =
                    (uint16_t) b0 | ((uint16_t) b1 << 8);
                if (sub == 0) xsf[sf_idx_sm120a(r, d >> 4, n_ktiles)] = sf_u;
            }
        }
    }
}

// Fused RMSNorm -> NVFP4 (x4 + 128x4 swizzled UE4M3 scales) for K <= 2048 (e.g. q_lora = 1536 before q_b!)
template <int MAX_Q>
__global__ void __launch_bounds__(256)
rmsnorm_to_nvfp4_vec16_kernel(const float* __restrict__ x, int T, int K, const float* __restrict__ nw, float eps,
                              uint8_t* __restrict__ x4, uint8_t* __restrict__ xsf, float prescale, int n_ktiles) {
    __shared__ float sh_w[8];
    __shared__ float s_rc;
    const int r = (int) blockIdx.x;
    const int tid = (int) threadIdx.x, wp = tid >> 5, lane = tid & 31, sub = tid & 3;
    if (r >= T) {
#pragma unroll
        for (int q = 0; q < MAX_Q; ++q) {
            const int d = (q * 256 + tid) * 4;
            if (d < K) {
                *(uint16_t*) (x4 + (size_t) r * (size_t) (K >> 1) + (size_t) (d >> 1)) = 0u;
                if (sub == 0) xsf[sf_idx_sm120a(r, d >> 4, n_ktiles)] = 0u;
            }
        }
        return;
    }
    float4 xv[MAX_Q];
    float ss = 0.0f;
#pragma unroll
    for (int q = 0; q < MAX_Q; ++q) {
        const int d = (q * 256 + tid) * 4;
        if (d < K) {
            const float4 v = *(const float4*) (x + (size_t) r * (size_t) K + d);
            xv[q] = v;
            ss += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
        }
    }
    ss = warp_sum_sm120a(ss);
    if (lane == 0) sh_w[wp] = ss;
    __syncthreads();
    if (tid == 0) {
        float s = 0.0f;
#pragma unroll
        for (int w = 0; w < 8; ++w) s += sh_w[w];
        s_rc = rsqrtf(s / (float) K + eps);
    }
    __syncthreads();
    const float rc = s_rc;
#pragma unroll
    for (int q = 0; q < MAX_Q; ++q) {
        const int d = (q * 256 + tid) * 4;
        if (d < K) {
            const float4 wv = *(const float4*) (nw + d);
            const float4 v = make_float4(xv[q].x * rc * wv.x, xv[q].y * rc * wv.y,
                                         xv[q].z * rc * wv.z, xv[q].w * rc * wv.w);
            float am = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
            am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 1));
            am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 2));
            const float s_raw = fmaxf(am * prescale / 6.0f, 1e-6f);
            const uint8_t sf_u = f1_to_e4m3_sm120a(s_raw);
            const float s_real = e4m3_to_f32_sm120a(sf_u);
            const float inv = (s_real > 0.0f) ? (prescale / s_real) : 0.0f;
            const uint8_t b0 = f2_to_e2m1x2_sm120a(v.x * inv, v.y * inv);
            const uint8_t b1 = f2_to_e2m1x2_sm120a(v.z * inv, v.w * inv);
            *(uint16_t*) (x4 + (size_t) r * (size_t) (K >> 1) + (size_t) (d >> 1)) =
                (uint16_t) b0 | ((uint16_t) b1 << 8);
            if (sub == 0) xsf[sf_idx_sm120a(r, d >> 4, n_ktiles)] = sf_u;
        }
    }
}

// Native Blackwell FP4_32 (E2M1 + FP16 scale per 32 elements = 0.5625 B/elem -> 1.39x smaller PCIe ring than Q6_64)
// Vectorized float4 (LDG.128/STG.128): 8 threads per 32-elem block = 32 blocks per 256-thread CTA, 3-step shuffle!
__global__ void __launch_bounds__(256)
ce_quant_fp4_32_kernel(const float* __restrict__ src, uint8_t* __restrict__ spkt, size_t n, size_t q_off) {
    const int tid = (int) threadIdx.x, sub = tid & 7, grp = tid >> 3;   // 32 blocks of 32 elems per CTA
    const size_t nblk = n >> 5;
    uint16_t* sp16 = (uint16_t*) spkt;
    uint16_t* dsc = (uint16_t*) (spkt + q_off);
    for (size_t blk = (size_t) blockIdx.x * 32ull + (size_t) grp; blk < nblk; blk += (size_t) gridDim.x * 32ull) {
        const float4 v = ((const float4*) (src + blk * 32ull))[sub];
        float am = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
        am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 4));
        am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 2));
        am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 1));
        const __half hs = __float2half_rn(am > 0.0f ? (am / 6.0f) : 1.0f);
        const float sc = __half2float(hs);
        const float inv = (am > 0.0f && sc > 0.0f) ? (1.0f / sc) : 0.0f;
        const uint8_t b0 = f2_to_e2m1x2_sm120a(v.x * inv, v.y * inv);
        const uint8_t b1 = f2_to_e2m1x2_sm120a(v.z * inv, v.w * inv);
        sp16[blk * 8ull + (size_t) sub] = (uint16_t) b0 | ((uint16_t) b1 << 8);
        if (sub == 0) dsc[blk] = __half_as_ushort(hs);
    }
}

template <bool OUT_BF16>
__global__ void __launch_bounds__(256)
ce_dequant_add_quant_fp4_32_kernel(float* __restrict__ out, const uint8_t* __restrict__ rpkt,
                                   uint8_t* __restrict__ spkt, size_t n, size_t q_off, int wb,
                                   uint16_t* __restrict__ out_bf16_ptr) {
    const int tid = (int) threadIdx.x, sub = tid & 7, grp = tid >> 3;
    const size_t nblk = n >> 5;
    const uint16_t* rp16 = (const uint16_t*) rpkt;
    const __half* rsc = (const __half*) (rpkt + q_off);
    uint16_t* sp16 = (uint16_t*) spkt;
    uint16_t* dsc = spkt ? (uint16_t*) (spkt + q_off) : nullptr;
    for (size_t blk = (size_t) blockIdx.x * 32ull + (size_t) grp; blk < nblk; blk += (size_t) gridDim.x * 32ull) {
        const float rs = __half2float(rsc[blk]);
        const uint16_t rq = rp16[blk * 8ull + (size_t) sub];
        const float2 rv0 = e2m1x2_to_f2_sm120a((uint8_t) (rq & 0xffu));
        const float2 rv1 = e2m1x2_to_f2_sm120a((uint8_t) (rq >> 8));
        float4* o4 = (float4*) (out + blk * 32ull);
        float4 v = o4[sub];
        v.x += rv0.x * rs;
        v.y += rv0.y * rs;
        v.z += rv1.x * rs;
        v.w += rv1.y * rs;
        if (spkt) {
            float am = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
            am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 4));
            am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 2));
            am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 1));
            const __half hs = __float2half_rn(am > 0.0f ? (am / 6.0f) : 1.0f);
            const float sc = __half2float(hs);
            const float inv = (am > 0.0f && sc > 0.0f) ? (1.0f / sc) : 0.0f;
            const uint8_t b0 = f2_to_e2m1x2_sm120a(v.x * inv, v.y * inv);
            const uint8_t b1 = f2_to_e2m1x2_sm120a(v.z * inv, v.w * inv);
            sp16[blk * 8ull + (size_t) sub] = (uint16_t) b0 | ((uint16_t) b1 << 8);
            if (sub == 0) dsc[blk] = __half_as_ushort(hs);
            if (wb) {
                const float2 q0 = e2m1x2_to_f2_sm120a(b0);
                const float2 q1 = e2m1x2_to_f2_sm120a(b1);
                const float4 qv = make_float4(q0.x * sc, q0.y * sc, q1.x * sc, q1.y * sc);
                if constexpr (OUT_BF16) {
                    ((uint2*) (out_bf16_ptr + blk * 32ull))[sub] = f32_to_bf16x4_sm120a(qv);
                } else {
                    o4[sub] = qv;
                }
            } else {
                o4[sub] = v;
            }
        } else {
            o4[sub] = v;
        }
    }
}

__global__ void __launch_bounds__(256)
ce_dequant_q8_add_quant_fp4_32_kernel(float* __restrict__ out, const uint8_t* __restrict__ rpkt_q8,
                                      uint8_t* __restrict__ spkt_fp4, size_t n, size_t q8_off, size_t fp4_off, int wb) {
    const int tid = (int) threadIdx.x, sub = tid & 7, grp = tid >> 3;
    const size_t nblk = n >> 5;
    const char4* rq = (const char4*) rpkt_q8;
    const __half* rsc = (const __half*) (rpkt_q8 + q8_off);
    uint16_t* sp16 = (uint16_t*) spkt_fp4;
    uint16_t* dsc = (uint16_t*) (spkt_fp4 + fp4_off);
    for (size_t blk = (size_t) blockIdx.x * 32ull + (size_t) grp; blk < nblk; blk += (size_t) gridDim.x * 32ull) {
        const float rs = __half2float(rsc[blk >> 1]);
        const char4 rc = rq[blk * 8ull + (size_t) sub];
        float4* o4 = (float4*) (out + blk * 32ull);
        float4 v = o4[sub];
        v.x += (float) rc.x * rs;
        v.y += (float) rc.y * rs;
        v.z += (float) rc.z * rs;
        v.w += (float) rc.w * rs;
        float am = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
        am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 4));
        am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 2));
        am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 1));
        const __half hs = __float2half_rn(am > 0.0f ? (am / 6.0f) : 1.0f);
        const float sc = __half2float(hs);
        const float inv = (am > 0.0f && sc > 0.0f) ? (1.0f / sc) : 0.0f;
        const uint8_t b0 = f2_to_e2m1x2_sm120a(v.x * inv, v.y * inv);
        const uint8_t b1 = f2_to_e2m1x2_sm120a(v.z * inv, v.w * inv);
        sp16[blk * 8ull + (size_t) sub] = (uint16_t) b0 | ((uint16_t) b1 << 8);
        if (sub == 0) dsc[blk] = __half_as_ushort(hs);
        if (wb) {
            const float2 q0 = e2m1x2_to_f2_sm120a(b0);
            const float2 q1 = e2m1x2_to_f2_sm120a(b1);
            o4[sub] = make_float4(q0.x * sc, q0.y * sc, q1.x * sc, q1.y * sc);
        } else {
            o4[sub] = v;
        }
    }
}

template <bool OUT_BF16>
__global__ void __launch_bounds__(256)
ce_dequant_fp4_32_kernel(void* __restrict__ dst_raw, const uint8_t* __restrict__ pkt, size_t n, size_t q_off) {
    const uint32_t* sq = (const uint32_t*) pkt;   // 4 bytes = 8 elements
    const __half* ssc = (const __half*) (pkt + q_off);
    const size_t n8 = n >> 3;
    for (size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x; i < n8; i += (size_t) gridDim.x * blockDim.x) {
        const float s = __half2float(ssc[i >> 2]);   // 4 * 8 = 32 elements per scale!
        const uint32_t w = sq[i];
        const float2 p0 = e2m1x2_to_f2_sm120a((uint8_t) (w & 0xffu));
        const float2 p1 = e2m1x2_to_f2_sm120a((uint8_t) ((w >> 8) & 0xffu));
        const float2 p2 = e2m1x2_to_f2_sm120a((uint8_t) ((w >> 16) & 0xffu));
        const float2 p3 = e2m1x2_to_f2_sm120a((uint8_t) ((w >> 24) & 0xffu));
        const float4 f0 = make_float4(p0.x * s, p0.y * s, p1.x * s, p1.y * s);
        const float4 f1 = make_float4(p2.x * s, p2.y * s, p3.x * s, p3.y * s);
        if constexpr (OUT_BF16) {
            uint2* d2 = (uint2*) ((uint16_t*) dst_raw + i * 8ull);
            d2[0] = f32_to_bf16x4_sm120a(f0);
            d2[1] = f32_to_bf16x4_sm120a(f1);
        } else {
            float4* d4 = (float4*) ((float*) dst_raw + i * 8ull);
            d4[0] = f0;
            d4[1] = f1;
        }
    }
}

template <bool OUT_BF16>
__global__ void __launch_bounds__(256)
ce_dequant_fp4_32_pair_kernel(void* __restrict__ dst_raw, const uint8_t* __restrict__ pkt0, size_t n0, size_t q0_off,
                              const uint8_t* __restrict__ pkt1, size_t n1, size_t q1_off) {
    const size_t n0_8 = n0 >> 3, ntot_8 = (n0 + n1) >> 3;
    const uint32_t* sq0 = (const uint32_t*) pkt0;
    const __half* sc0 = (const __half*) (pkt0 + q0_off);
    const uint32_t* sq1 = (const uint32_t*) pkt1;
    const __half* sc1 = (const __half*) (pkt1 + q1_off);
    for (size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x; i < ntot_8; i += (size_t) gridDim.x * blockDim.x) {
        const bool is1 = (i >= n0_8);
        const size_t j = is1 ? (i - n0_8) : i;
        const float s = __half2float(is1 ? sc1[j >> 2] : sc0[j >> 2]);
        const uint32_t w = is1 ? sq1[j] : sq0[j];
        const float2 p0 = e2m1x2_to_f2_sm120a((uint8_t) (w & 0xffu));
        const float2 p1 = e2m1x2_to_f2_sm120a((uint8_t) ((w >> 8) & 0xffu));
        const float2 p2 = e2m1x2_to_f2_sm120a((uint8_t) ((w >> 16) & 0xffu));
        const float2 p3 = e2m1x2_to_f2_sm120a((uint8_t) ((w >> 24) & 0xffu));
        const float4 f0 = make_float4(p0.x * s, p0.y * s, p1.x * s, p1.y * s);
        const float4 f1 = make_float4(p2.x * s, p2.y * s, p3.x * s, p3.y * s);
        if constexpr (OUT_BF16) {
            uint2* d2 = (uint2*) ((uint16_t*) dst_raw + i * 8ull);
            d2[0] = f32_to_bf16x4_sm120a(f0);
            d2[1] = f32_to_bf16x4_sm120a(f1);
        } else {
            float4* d4 = (float4*) ((float*) dst_raw + i * 8ull);
            d4[0] = f0;
            d4[1] = f1;
        }
    }
}

}   // namespace

size_t nvfp4_sf_bytes(int rows, int K) {
    const size_t r_tiles = (size_t) ((rows + 127) / 128);
    const size_t k_tiles = (size_t) (((K / 16) + 3) / 4);
    return r_tiles * k_tiles * 512ull;
}

void q80_to_nvfp4_vec16(const uint8_t* w, size_t w_ld, int N, int K, uint8_t* w4, uint8_t* sf, float prescale,
                        cudaStream_t s) {
    if (N <= 0 || K <= 0) return;
    const int nkb32 = K / 32;
    const int KB = K / 16;
    const int n_ktiles = (KB + 3) / 4;
    if ((N & 127) != 0 || (KB & 3) != 0) zero_sf_sm120a(sf, nvfp4_sf_bytes(N, K), s);
    const size_t total_blk = (size_t) N * (size_t) KB;
    const unsigned nb = (unsigned) ((total_blk + 63ull) / 64ull);
    q80_to_nvfp4_vec16_kernel<<<nb, 256, 0, s>>>(w, w_ld, N, nkb32, prescale, w4, sf, n_ktiles);
}

void bf16_w_to_nvfp4_vec16(const uint16_t* w, size_t w_ld_bytes, int N, int K, uint8_t* w4, uint8_t* sf, float prescale,
                           cudaStream_t s) {
    if (N <= 0 || K <= 0) return;
    const int KB = K / 16;
    const int n_ktiles = (KB + 3) / 4;
    if ((N & 127) != 0 || (KB & 3) != 0) zero_sf_sm120a(sf, nvfp4_sf_bytes(N, K), s);
    const size_t total_blk = (size_t) N * (size_t) KB;
    const unsigned nb = (unsigned) ((total_blk + 63ull) / 64ull);
    bf16_w_to_nvfp4_vec16_kernel<<<nb, 256, 0, s>>>((const uint8_t*) w, w_ld_bytes, N, K, prescale, w4, sf, n_ktiles);
}

void to_nvfp4_vec16_f32(const float* x, size_t ldx, int T, int K, uint8_t* x4, uint8_t* sf, float prescale,
                        cudaStream_t s, int Tp) {
    if (T <= 0 || K <= 0) return;
    const int tp = Tp >= T ? Tp : T;
    const int KB = K / 16;
    const int n_ktiles = (KB + 3) / 4;
    if ((tp & 127) != 0 || (KB & 3) != 0) zero_sf_sm120a(sf, nvfp4_sf_bytes(tp, K), s);
    const size_t total_blk = (size_t) tp * (size_t) KB;
    const unsigned nb = (unsigned) std::min<size_t>(1024, (total_blk + 63ull) / 64ull);
    to_nvfp4_vec16_kernel<0><<<nb, 256, 0, s>>>(x, ldx, T, tp, K, prescale, x4, sf, n_ktiles);
}

void to_nvfp4_vec16_f16(const uint16_t* x16, int T, int K, uint8_t* x4, uint8_t* sf, float prescale, cudaStream_t s,
                        int Tp) {
    if (T <= 0 || K <= 0) return;
    const int tp = Tp >= T ? Tp : T;
    const int KB = K / 16;
    const int n_ktiles = (KB + 3) / 4;
    if ((tp & 127) != 0 || (KB & 3) != 0) zero_sf_sm120a(sf, nvfp4_sf_bytes(tp, K), s);
    const size_t total_blk = (size_t) tp * (size_t) KB;
    const unsigned nb = (unsigned) std::min<size_t>(1024, (total_blk + 63ull) / 64ull);
    to_nvfp4_vec16_kernel<1><<<nb, 256, 0, s>>>(x16, (size_t) K, T, tp, K, prescale, x4, sf, n_ktiles);
}

void to_nvfp4_vec16_bf16(const uint16_t* x16, int T, int K, uint8_t* x4, uint8_t* sf, float prescale, cudaStream_t s,
                         int Tp) {
    if (T <= 0 || K <= 0) return;
    const int tp = Tp >= T ? Tp : T;
    const int KB = K / 16;
    const int n_ktiles = (KB + 3) / 4;
    if ((tp & 127) != 0 || (KB & 3) != 0) zero_sf_sm120a(sf, nvfp4_sf_bytes(tp, K), s);
    const size_t total_blk = (size_t) tp * (size_t) KB;
    const unsigned nb = (unsigned) std::min<size_t>(1024, (total_blk + 63ull) / 64ull);
    to_nvfp4_vec16_kernel<2><<<nb, 256, 0, s>>>(x16, (size_t) K, T, tp, K, prescale, x4, sf, n_ktiles);
}

void swiglu_to_nvfp4_vec16(const float* gate, const float* up, int T, int K, uint8_t* x4, uint8_t* sf, float prescale,
                           cudaStream_t s, int Tp) {
    if (T <= 0 || K <= 0) return;
    const int tp = Tp >= T ? Tp : T;
    const int KB = K / 16;
    const int n_ktiles = (KB + 3) / 4;
    if ((tp & 127) != 0 || (KB & 3) != 0) zero_sf_sm120a(sf, nvfp4_sf_bytes(tp, K), s);
    const size_t total_blk = (size_t) tp * (size_t) KB;
    const unsigned nb = (unsigned) std::min<size_t>(1024, (total_blk + 63ull) / 64ull);
    swiglu_to_nvfp4_vec16_kernel<<<nb, 256, 0, s>>>(gate, up, T, tp, K, prescale, x4, sf, n_ktiles);
}

void sigmoid_mul_f16_to_nvfp4_vec16(const uint16_t* a16, const float* g, int T, int K, uint8_t* x4, uint8_t* sf,
                                    float prescale, cudaStream_t s, int Tp) {
    if (T <= 0 || K <= 0) return;
    const int tp = Tp >= T ? Tp : T;
    const int KB = K / 16;
    const int n_ktiles = (KB + 3) / 4;
    if ((tp & 127) != 0 || (KB & 3) != 0) zero_sf_sm120a(sf, nvfp4_sf_bytes(tp, K), s);
    const size_t total_blk = (size_t) tp * (size_t) KB;
    const unsigned nb = (unsigned) std::min<size_t>(1024, (total_blk + 63ull) / 64ull);
    sigmoid_mul_f16_to_nvfp4_vec16_kernel<<<nb, 256, 0, s>>>(a16, g, T, tp, K, prescale, x4, sf, n_ktiles);
}

bool hc_post_pre_prompt_bf16_fn16_nvfp4(uint16_t* x16, int T, int Tp, int hc, int E, const float* y,
                                        const float* post_prev, const float* w_post, float eps, const uint16_t* fn16,
                                        const float* scale, const float* base, float hc_eps, float mag,
                                        float* post_next, const float* nw, float neps, uint8_t* x4, uint8_t* xsf,
                                        float prescale, cudaStream_t s, const float* y_add, uint16_t* cur_16,
                                        bool cur_as_f16, bool y_bf16) {
    if (T <= 0 || hc != 4 || E <= 0 || E > 3072 || (E & 63) != 0) return false;
    const int tp = Tp >= T ? Tp : T;
    const int KB = E / 16;
    const int n_ktiles = (KB + 3) / 4;
    if ((tp & 127) != 0 || (KB & 3) != 0) zero_sf_sm120a(xsf, nvfp4_sf_bytes(tp, E), s);
    const size_t smem = 2ull * 4ull * 3ull * 256ull * sizeof(uint2);   // 48 KB
    static std::atomic<uint64_t> attr_mask{0};
    int dev = 0;
    cudaGetDevice(&dev);
    const uint64_t bit = (dev >= 0 && dev < 64) ? (1ull << dev) : 0ull;
    if (!bit || (attr_mask.load(std::memory_order_relaxed) & bit) == 0) {
        cudaFuncSetAttribute(hc_post_pre_prompt_bf16_fn16_2tok_smem_nvfp4_kernel<3, false>,
                             cudaFuncAttributeMaxDynamicSharedMemorySize, (int) smem);
        cudaFuncSetAttribute(hc_post_pre_prompt_bf16_fn16_2tok_smem_nvfp4_kernel<3, true>,
                             cudaFuncAttributeMaxDynamicSharedMemorySize, (int) smem);
        if (bit) attr_mask.fetch_or(bit, std::memory_order_relaxed);
    }
    const unsigned nb = (unsigned) ((tp + 1) / 2);
    if (y_bf16)
        hc_post_pre_prompt_bf16_fn16_2tok_smem_nvfp4_kernel<3, true><<<nb, 256, smem, s>>>(
            x16, T, tp, E, (const void*) y, (const void*) y_add, post_prev, w_post, eps, fn16, scale, base, hc_eps,
            mag, post_next, nw, neps, x4, xsf, prescale, n_ktiles, cur_16, cur_as_f16);
    else
        hc_post_pre_prompt_bf16_fn16_2tok_smem_nvfp4_kernel<3, false><<<nb, 256, smem, s>>>(
            x16, T, tp, E, (const void*) y, (const void*) y_add, post_prev, w_post, eps, fn16, scale, base, hc_eps,
            mag, post_next, nw, neps, x4, xsf, prescale, n_ktiles, cur_16, cur_as_f16);
    return true;
}

bool hc_pre_prompt_bf16_fn16_nvfp4(const uint16_t* x16, int T, int Tp, int hc, int E, const uint16_t* fn16,
                                   const float* scale, const float* base, float eps, float hc_eps, float mag,
                                   float* post_next, const float* nw, float neps, uint8_t* x4, uint8_t* xsf,
                                   float prescale, cudaStream_t s) {
    if (T <= 0 || hc != 4 || E <= 0 || E > 3072 || (E & 63) != 0) return false;
    const int tp = Tp >= T ? Tp : T;
    const int KB = E / 16;
    const int n_ktiles = (KB + 3) / 4;
    if ((tp & 127) != 0 || (KB & 3) != 0) zero_sf_sm120a(xsf, nvfp4_sf_bytes(tp, E), s);
    const size_t smem = 2ull * 4ull * 3ull * 256ull * sizeof(uint2);   // 48 KB
    static std::atomic<uint64_t> attr_mask_pre{0};
    int dev = 0;
    cudaGetDevice(&dev);
    const uint64_t bit = (dev >= 0 && dev < 64) ? (1ull << dev) : 0ull;
    if (!bit || (attr_mask_pre.load(std::memory_order_relaxed) & bit) == 0) {
        cudaFuncSetAttribute(hc_pre_prompt_bf16_fn16_2tok_smem_nvfp4_kernel<3>,
                             cudaFuncAttributeMaxDynamicSharedMemorySize, (int) smem);
        if (bit) attr_mask_pre.fetch_or(bit, std::memory_order_relaxed);
    }
    const unsigned nb = (unsigned) ((tp + 1) / 2);
    hc_pre_prompt_bf16_fn16_2tok_smem_nvfp4_kernel<3><<<nb, 256, smem, s>>>(
        x16, T, tp, E, fn16, scale, base, eps, hc_eps, mag, post_next, nw, neps, x4, xsf, prescale, n_ktiles);
    return true;
}

bool rmsnorm_to_nvfp4_vec16(const float* x, int T, int Tp, int K, const float* nw, float eps, uint8_t* x4,
                            uint8_t* xsf, float prescale, cudaStream_t s) {
    if (T <= 0 || K <= 0 || K > 2048 || (K & 63) != 0) return false;
    const int tp = Tp >= T ? Tp : T;
    const int KB = K / 16;
    const int n_ktiles = (KB + 3) / 4;
    if ((tp & 127) != 0 || (KB & 3) != 0) zero_sf_sm120a(xsf, nvfp4_sf_bytes(tp, K), s);
    rmsnorm_to_nvfp4_vec16_kernel<2><<<(unsigned) tp, 256, 0, s>>>(x, T, K, nw, eps, x4, xsf, prescale, n_ktiles);
    return true;
}

void ce_quant_fp4_32(const float* in, uint8_t* pkt, size_t n, cudaStream_t s) {
    if (n == 0) return;
    const size_t q_off = ((n / 2) + 255) & ~255ull;
    const unsigned nb = (unsigned) std::min<size_t>(128, std::max<size_t>(1, ((n / 32) + 31) / 32));
    ce_quant_fp4_32_kernel<<<nb, 256, 0, s>>>(in, pkt, n, q_off);
}

void ce_dequant_add_quant_fp4_32(float* out, const uint8_t* recv_pkt, uint8_t* send_pkt, size_t n, bool wb,
                                 cudaStream_t s, uint16_t* out_bf16) {
    if (n == 0) return;
    const size_t q_off = ((n / 2) + 255) & ~255ull;
    const unsigned nb = (unsigned) std::min<size_t>(128, std::max<size_t>(1, ((n / 32) + 31) / 32));
    if (out_bf16 != nullptr)
        ce_dequant_add_quant_fp4_32_kernel<true><<<nb, 256, 0, s>>>(out, recv_pkt, send_pkt, n, q_off, wb ? 1 : 0,
                                                                    out_bf16);
    else
        ce_dequant_add_quant_fp4_32_kernel<false><<<nb, 256, 0, s>>>(out, recv_pkt, send_pkt, n, q_off, wb ? 1 : 0,
                                                                     nullptr);
}

void ce_dequant_q8_add_quant_fp4_32(float* out, const uint8_t* recv_q8_pkt, uint8_t* send_fp4_pkt, size_t n, bool wb,
                                    cudaStream_t s) {
    if (n == 0) return;
    const size_t q8_off = (n + 255) & ~255ull;
    const size_t fp4_off = ((n / 2) + 255) & ~255ull;
    const unsigned nb = (unsigned) std::min<size_t>(128, std::max<size_t>(1, ((n / 32) + 31) / 32));
    ce_dequant_q8_add_quant_fp4_32_kernel<<<nb, 256, 0, s>>>(out, recv_q8_pkt, send_fp4_pkt, n, q8_off, fp4_off,
                                                             wb ? 1 : 0);
}

void ce_dequant_fp4_32(float* out, const uint8_t* pkt, size_t n, cudaStream_t s, bool out_bf16) {
    if (n == 0) return;
    const size_t q_off = ((n / 2) + 255) & ~255ull;
    const unsigned nb = (unsigned) std::min<size_t>(128, std::max<size_t>(1, ((n / 8) + 255) / 256));
    if (out_bf16) ce_dequant_fp4_32_kernel<true><<<nb, 256, 0, s>>>((void*) out, pkt, n, q_off);
    else ce_dequant_fp4_32_kernel<false><<<nb, 256, 0, s>>>((void*) out, pkt, n, q_off);
}

void ce_dequant_fp4_32_pair(float* out, const uint8_t* pkt0, size_t n0, const uint8_t* pkt1, size_t n1,
                            cudaStream_t s, bool out_bf16) {
    if (n0 + n1 == 0) return;
    if (n1 == 0) { ce_dequant_fp4_32(out, pkt0, n0, s, out_bf16); return; }
    const size_t q0_off = ((n0 / 2) + 255) & ~255ull;
    const size_t q1_off = ((n1 / 2) + 255) & ~255ull;
    const unsigned nb = (unsigned) std::min<size_t>(128, std::max<size_t>(1, (((n0 + n1) / 8) + 255) / 256));
    if (out_bf16) ce_dequant_fp4_32_pair_kernel<true><<<nb, 256, 0, s>>>((void*) out, pkt0, n0, q0_off, pkt1, n1, q1_off);
    else ce_dequant_fp4_32_pair_kernel<false><<<nb, 256, 0, s>>>((void*) out, pkt0, n0, q0_off, pkt1, n1, q1_off);
}

template <bool OUT_BF16>
__global__ void __launch_bounds__(256)
ce_dequant_fp4_32_pair_kernel(void* __restrict__ dst_raw, const uint8_t* __restrict__ pkt0, size_t n0, size_t q0_off,
                              const uint8_t* __restrict__ pkt1, size_t n1, size_t q1_off) {
    const size_t n0_8 = n0 >> 3, ntot_8 = (n0 + n1) >> 3;
    const uint32_t* sq0 = (const uint32_t*) pkt0;
    const __half* sc0 = (const __half*) (pkt0 + q0_off);
    const uint32_t* sq1 = (const uint32_t*) pkt1;
    const __half* sc1 = (const __half*) (pkt1 + q1_off);
    for (size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x; i < ntot_8; i += (size_t) gridDim.x * blockDim.x) {
        const bool is1 = (i >= n0_8);
        const size_t j = is1 ? (i - n0_8) : i;
        const float s = __half2float(is1 ? sc1[j >> 2] : sc0[j >> 2]);
        const uint32_t w = is1 ? sq1[j] : sq0[j];
        const float2 p0 = e2m1x2_to_f2_sm120a((uint8_t) (w & 0xffu));
        const float2 p1 = e2m1x2_to_f2_sm120a((uint8_t) ((w >> 8) & 0xffu));
        const float2 p2 = e2m1x2_to_f2_sm120a((uint8_t) ((w >> 16) & 0xffu));
        const float2 p3 = e2m1x2_to_f2_sm120a((uint8_t) ((w >> 24) & 0xffu));
        const float4 f0 = make_float4(p0.x * s, p0.y * s, p1.x * s, p1.y * s);
        const float4 f1 = make_float4(p2.x * s, p2.y * s, p3.x * s, p3.y * s);
        if constexpr (OUT_BF16) {
            uint2* d2 = (uint2*) ((uint16_t*) dst_raw + i * 8ull);
            d2[0] = f32_to_bf16x4_sm120a(f0);
            d2[1] = f32_to_bf16x4_sm120a(f1);
        } else {
            float4* d4 = (float4*) ((float*) dst_raw + i * 8ull);
            d4[0] = f0;
            d4[1] = f1;
        }
    }
}

__global__ void __launch_bounds__(256)
extract_nvfp4_tail_rows_kernel(const uint8_t* __restrict__ x4, const uint8_t* __restrict__ xsf, int T0, int Tr, int K,
                               int N_tail, uint8_t* __restrict__ tail_x4, uint8_t* __restrict__ tail_xsf,
                               int n_ktiles) {
    const int KB = K >> 4;
    const size_t total = (size_t) N_tail * (size_t) KB;
    for (size_t bi = (size_t) blockIdx.x * blockDim.x + threadIdx.x; bi < total;
         bi += (size_t) gridDim.x * blockDim.x) {
        const int r = (int) (bi / (size_t) KB);
        const int kb = (int) (bi % (size_t) KB);
        uint2* dst4 = (uint2*) (tail_x4 + (size_t) r * (size_t) (K >> 1) + (size_t) kb * 8ull);
        if (r < Tr) {
            const uint2* src4 = (const uint2*) (x4 + (size_t) (T0 + r) * (size_t) (K >> 1) + (size_t) kb * 8ull);
            *dst4 = *src4;
            tail_xsf[sf_idx_sm120a(r, kb, n_ktiles)] = xsf[sf_idx_sm120a(T0 + r, kb, n_ktiles)];
        } else {
            *dst4 = make_uint2(0u, 0u);
            tail_xsf[sf_idx_sm120a(r, kb, n_ktiles)] = 0u;
        }
    }
}

void extract_nvfp4_tail_rows(const uint8_t* x4, const uint8_t* xsf, int T0, int Tr, int K, int N_tail,
                             uint8_t* tail_x4, uint8_t* tail_xsf, cudaStream_t s) {
    if (Tr <= 0 || N_tail <= 0 || K <= 0) return;
    const int KB = K >> 4;
    const int n_ktiles = (KB + 3) >> 2;
    const size_t total = (size_t) N_tail * (size_t) KB;
    const unsigned nb = (unsigned) std::min<size_t>(256, (total + 255) / 256);
    extract_nvfp4_tail_rows_kernel<<<nb, 256, 0, s>>>(x4, xsf, T0, Tr, K, N_tail, tail_x4, tail_xsf, n_ktiles);
}

bool sm120a_binary_ready() {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) return false;
    static std::atomic<int8_t> cached[64];
    int8_t v = cached[dev].load(std::memory_order_relaxed);
    if (v == 0) {
        int maj = 0, min = 0;
        bool ok = cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
                  cudaDeviceGetAttribute(&min, cudaDevAttrComputeCapabilityMinor, dev) == cudaSuccess &&
                  maj == 12 && (min == 0 || min == 1);
        if (ok) {
            cudaFuncAttributes fa{};
            ok = cudaFuncGetAttributes(&fa, zero_u32_sm120a_kernel) == cudaSuccess &&
                 fa.binaryVersion == maj * 10 + min;
            if (!ok) (void) cudaGetLastError();
        }
        v = ok ? 1 : -1;
        cached[dev].store(v, std::memory_order_relaxed);
    }
    return v > 0;
}

}   // namespace hy4::k
