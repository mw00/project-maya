// src/hy4/hy4_kernels.cu - maya-hy4's own kernels (hy4_kernels.cuh).  Correctness first: plain F32 arithmetic on the
// CUDA cores, the latent cache in F16 as the reference keeps it; the reference is AngelSlim's hy4-flash graph
// (src/models/hy-v4-flash.cpp of their hy4-flash patch).
#include <string>
#if defined(MAYA_USE_HIP) && !defined(_WIN32)
#include <dirent.h>
#include <sys/stat.h>
#endif
#include "hy4_kernels.cuh"
#include "hy4_kv_quant.hpp"   // same KvFmt / row-width numbers the host plan already uses
#include "hy4_lend.hpp"
#include "maya/kernels/fresh_load.hpp"
#include "maya/kernels/lane_xor.hpp"   // warp sums in registers on RDNA
#include "maya/kernels/rdna_wmma.hpp"

#if !defined(MAYA_USE_HIP)
#include <mma.h>
#ifdef __has_include
#if __has_include(<cuda_fp4.h>)
#include <cuda_fp4.h>
#define HY4_HAVE_FP4_H 1
#endif
#elif defined(CUDA_VERSION) && CUDA_VERSION >= 12080
#include <cuda_fp4.h>
#define HY4_HAVE_FP4_H 1
#endif
#include <cuda_fp8.h>
#endif

#include <cuda_fp16.h>

#include <algorithm>
#include <atomic>
#include <cfloat>
#include <cmath>
#include <map>
#include <mutex>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

namespace hy4::k {

namespace {

std::atomic<int> g_err{0};
float* g_mix_out = nullptr;   // (tests: hc_pre's mixes, set_mix_out)
// the first failed launch's kernel and error (first_fault), and how many were printed: a fault in a kernel is sticky -
// every launch after it fails the same way, so past the first few they are counted, not printed (hundreds of lines
// hid the first one)
std::mutex g_fault_mu;
std::string g_fault;
int g_printed = 0;
constexpr int kPrintMax = 8;

void check(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        bool print = true;
        {
            std::lock_guard<std::mutex> lk(g_fault_mu);
            if (g_fault.empty()) g_fault = what;
            print = g_printed < kPrintMax;
            ++g_printed;
            if (g_printed == kPrintMax + 1)
                std::fprintf(stderr, "maya-hy4: more kernels failed the same way - counted, not printed\n");
        }
        if (print) std::fprintf(stderr, "maya-hy4 kernel %s: %s\n", what, cudaGetErrorString(e));
        g_err.fetch_add(1, std::memory_order_relaxed);
    }
}

// the shuffle's xor order 16, 8, 4, 2, 1; maya_lane_xor moves the same values in registers on RDNA (the same bits)
__device__ __forceinline__ float warp_sum(float v) {
    v += maya_lane_xor<16>(v);
    v += maya_lane_xor<8>(v);
    v += maya_lane_xor<4>(v);
    v += maya_lane_xor<2>(v);
    v += maya_lane_xor<1>(v);
    return v;
}
__device__ __forceinline__ float warp_max(float v) {
    v = fmaxf(v, maya_lane_xor<16>(v));
    v = fmaxf(v, maya_lane_xor<8>(v));
    v = fmaxf(v, maya_lane_xor<4>(v));
    v = fmaxf(v, maya_lane_xor<2>(v));
    v = fmaxf(v, maya_lane_xor<1>(v));
    return v;
}
// a block's sum (blockDim.x a multiple of 32, at most 1024); every thread gets it
__device__ float block_sum(float v) {
    __shared__ float sh[32];
    __syncthreads();
    v = warp_sum(v);
    const int w = threadIdx.x >> 5, l = threadIdx.x & 31, nw = blockDim.x >> 5;
    if (l == 0) sh[w] = v;
    __syncthreads();
    float r = l < nw ? sh[l] : 0.0f;
    r = warp_sum(r);
    return r;
}
__device__ __forceinline__ float sigmoidf_(float x) { return 1.0f / (1.0f + expf(-x)); }
__device__ __forceinline__ float bf16f(uint16_t b) { return __uint_as_float((uint32_t) b << 16); }

// ---------------------------------------------------------------- 4-bit: 4-bit latent KV codec (device)
// Mirrors the host codec in hy4_kv_quant.hpp.  One latent row is `kv_lora` normed/weighted values
// (512) followed by `n_rot` rotated k_pe values (64), the latter always F16.  Byte layout of a
// 4-bit row (rb = 400, 16B aligned so kv_gather/kv_pick's uint4 copies keep working):
//   nvfp4 : code[0 .. kv_lora/2) = 256B, E4M3 scale[256 .. 272) = 16B, k_pe F16[272 .. 400)
//   rq4   : code[0 .. kv_lora/2) = 256B, FP16 row scale [256 .. 258), pad [258 .. 272), k_pe[272 .. 400)
// The H256 rotation is a normalized FWHT over two halves of 256 (H*H = I), self-inverse.  Hy4's
// store prefix v[i] = x[i]*r*w[i] must precede it; readers dequantize, then rotate back, then use
// the values exactly like the F16 rows' first kv_lora values.
__device__ __forceinline__ float e4m3_dec_(uint8_t c) {
    if ((c & 0x7fu) == 0x7fu) return __int_as_float(0x7fc00000);   // NaN (never emitted)
    const int e = (c >> 3) & 0x0fu, m = c & 7u;
    const float v = e ? __uint_as_float(((uint32_t) (e + 120) << 23) | ((uint32_t) m << 20))
                      : __uint_as_float(118u << 23) * (float) m;   // subnormal: m * 2^-9
    return (c & 0x80u) ? -v : v;
}
__device__ __forceinline__ uint8_t e4m3_enc_(float f) {   // E4M3FN, round to nearest even
    const uint32_t b = __float_as_uint(f);
    const int sg = (int) (b >> 31);
    const int e = (int) ((b >> 23) & 0xffu);
    const uint32_t m = b & 0x7fffffu;
    if (e == 0xff) return (uint8_t) (sg ? 0xffu : 0x7fu);
    const float af = fabsf(f);
    int he = e - 127 + 7;
    if (he >= 16 || af > 448.0f) return (uint8_t) (sg ? 0xfeu : 0x7eu);
    if (he <= 0) {   // f < 2^-6: subnormal code = round(af * 2^9); rounding to 8 is the smallest normal
        int q = __float2int_rn(af * 512.0f);
        if (q >= 8) return (uint8_t) ((sg << 7) | 0x08u);
        return (uint8_t) ((sg << 7) | (uint32_t) q);
    }
    const uint32_t mm = m | 0x800000u;
    uint32_t h = mm >> 20;
    const uint32_t rem = mm & 0xfffffu, half = 1u << 19;
    if (rem > half || (rem == half && (h & 1u))) ++h;
    if (h == 16u) { h = 8u; ++he; if (he >= 16) return (uint8_t) (sg ? 0xffu : 0x7fu); }
    return (uint8_t) ((sg << 7) | (he << 3) | (h & 7u));
}
__device__ __forceinline__ float e2m1_dec_(uint8_t q) {
    // Arithmetic decode (no local-memory table): matches the 8 E2M1 magnitudes exactly.
    const uint8_t m = q & 7u;
    const float v = (m < 4u) ? ((float) (m >> 1) + 0.5f * (float) (m & 1u))
                             : ((float) (m - 2u) + (m == 7u ? 1.0f : 0.0f));
    return __uint_as_float(__float_as_uint(v) ^ ((uint32_t) (q & 8u) << 28));
}
__device__ __forceinline__ uint8_t e2m1_enc_(float x) {   // x already divided by the E4M3 scale
    const float tab[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
    const bool neg = ((__float_as_uint(x) >> 31) != 0u);
    const float af = fabsf(x);
    int best = 0;
    float bd = INFINITY;
    for (int k = 0; k < 8; ++k) {
        const float d = fabsf(tab[k] - af);
        if (d < bd || (d == bd && (k & 1) == 0)) { bd = d; best = k; }
    }
    return (uint8_t) (best | (neg ? 8 : 0));
}
__device__ __forceinline__ float rq4_lvl_(uint8_t c) {
    const float lvl[8] = {0.12549f, 0.38868f, 0.66122f, 0.94022f,
                          1.22955f, 1.53576f, 1.88177f, 2.30285f};
    return c < 8u ? -lvl[7u - c] : lvl[c - 8u];
}
__device__ __forceinline__ uint8_t rq4_enc_(float x) {   // x already divided by the FP16 row scale
    const float y = fmaxf(-2.30285f, fminf(2.30285f, x));
    int best = 8;
    float bd = INFINITY;
    for (int c = 0; c < 16; ++c) {
        const float d = fabsf(rq4_lvl_((uint8_t) c) - y);
        if (d < bd || (d == bd && (c & 1) == 0)) { bd = d; best = c; }
    }
    return (uint8_t) best;
}
__device__ float block_max_(float v) {
    __shared__ float sh[32];
    __syncthreads();
    v = warp_max(v);
    const int w = threadIdx.x >> 5, l = threadIdx.x & 31, nw = blockDim.x >> 5;
    if (l == 0) sh[w] = v;
    __syncthreads();
    float r = l < nw ? sh[l] : -INFINITY;
    return warp_max(r);
}
// v[512] in shared; 256 threads (blockDim.x a multiple of 256) cooperate, H is self-inverse.
__device__ void h256_rot_block_(float* v) {
    for (int len = 1; len < 256; len <<= 1) {
        for (int p = (int) threadIdx.x; p < 256; p += (int) blockDim.x) {
            const int half = p >> 7, u = p & 127;
            const int i = half * 256 + (u / len) * (2 * len) + (u % len);
            const float a = v[i], b = v[i + len];
            v[i] = a + b; v[i + len] = a - b;
        }
        __syncthreads();
    }
    for (int i = (int) threadIdx.x; i < 512; i += (int) blockDim.x) v[i] *= 1.0f / 16.0f;
    __syncthreads();
}
// v[512] in a warp-private shared slice; `lane` its caller's lane id.  No block barrier: eight
// pairs per lane per stage, __syncwarp between stages (the pairs are disjoint within a stage).
__device__ __forceinline__ void h256_rot_warp_(float* v, int lane) {
    for (int len = 1; len < 256; len <<= 1) {
        for (int k = 0; k < 8; ++k) {
            const int p = lane * 8 + k, half = p >> 7, u = p & 127;
            const int i = half * 256 + (u / len) * (2 * len) + (u % len);
            const float a = v[i], b = v[i + len];
            v[i] = a + b; v[i + len] = a - b;
        }
        __syncwarp();
    }
    for (int i = lane; i < 512; i += 32) v[i] *= 1.0f / 16.0f;
    __syncwarp();
}
// dequantize a 4-bit row into v[512], warp-private (one lane per 16 values).
template <int FMT>
__device__ __forceinline__ void kv4_deq_warp_(const uint8_t* rp, float* v, int lane) {
    if constexpr (FMT == 2) {
        for (int i = lane; i < 512; i += 32) {
            const uint8_t c = rp[i >> 1], q = (i & 1) ? (uint8_t) (c >> 4) : (uint8_t) (c & 0x0fu);
            v[i] = e2m1_dec_(q) * e4m3_dec_(rp[256 + (i >> 5)]);
        }
    } else {
        const float s = __half2float(__ushort_as_half(*(const uint16_t*) (rp + 256)));
        for (int i = lane; i < 512; i += 32) {
            const uint8_t c = rp[i >> 1], q = (i & 1) ? (uint8_t) (c >> 4) : (uint8_t) (c & 0x0fu);
            v[i] = rq4_lvl_(q) * s;
        }
    }
    __syncwarp();
}
// ... block cooperative (all blockDim.x threads), for kv_deq_4bit_kernel.
template <int FMT>
__device__ void kv4_deq_block_(const uint8_t* rp, float* v) {
    if constexpr (FMT == 2) {
        for (int i = (int) threadIdx.x; i < 512; i += (int) blockDim.x) {
            const uint8_t c = rp[i >> 1], q = (i & 1) ? (uint8_t) (c >> 4) : (uint8_t) (c & 0x0fu);
            v[i] = e2m1_dec_(q) * e4m3_dec_(rp[256 + (i >> 5)]);
        }
    } else {
        const float s = __half2float(__ushort_as_half(*(const uint16_t*) (rp + 256)));
        for (int i = (int) threadIdx.x; i < 512; i += (int) blockDim.x) {
            const uint8_t c = rp[i >> 1], q = (i & 1) ? (uint8_t) (c >> 4) : (uint8_t) (c & 0x0fu);
            v[i] = rq4_lvl_(q) * s;
        }
    }
    __syncthreads();
}
// Warp-register H256 for 16 contiguous values a lane (lane l holds dims l*16 .. l*16+15):
// the same butterfly stages and order as h256_rot_block_ (two 256 halves stay separate).
__device__ __forceinline__ void h256_rot_reg16_contig_(float* v, int lane) {
#pragma unroll
    for (int len = 1; len <= 8; len <<= 1) {
#pragma unroll
        for (int base = 0; base < 16; base += 2 * len) {
#pragma unroll
            for (int j = 0; j < len; ++j) {
                const float a = v[base + j], b = v[base + j + len];
                v[base + j] = a + b;
                v[base + j + len] = a - b;
            }
        }
    }
#pragma unroll
    for (int d = 1; d <= 8; d <<= 1) {
        const bool up = (lane & d) != 0;
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            const float o = v[j];
            const float p = __shfl_xor_sync(0xffffffffu, o, d);
            v[j] = up ? (p - o) : (o + p);
        }
    }
#pragma unroll
    for (int j = 0; j < 16; ++j) v[j] *= 1.0f / 16.0f;
}
// The same H256 for the query-header/acc layout of attn2_kernel / attn_kernel:
// dim = 64*i + 2*lane + p, held as v[2*i + p] (i=0..7, p=0/1).
__device__ __forceinline__ void h256_rot_reg16_qr_(float* v, int lane) {
#pragma unroll
    for (int i = 0; i < 8; ++i) {   // len = 1 (p)
        const float a = v[2 * i], b = v[2 * i + 1];
        v[2 * i] = a + b;
        v[2 * i + 1] = a - b;
    }
#pragma unroll
    for (int d = 1; d <= 16; d <<= 1) {   // len = 2, 4, 8, 16, 32 (lane bits)
        const bool up = (lane & d) != 0;
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            const float o = v[j];
            const float p = __shfl_xor_sync(0xffffffffu, o, d);
            v[j] = up ? (p - o) : (o + p);
        }
    }
#pragma unroll
    for (int i = 0; i < 8; i += 2)   // len = 64 (i bit 0)
#pragma unroll
        for (int p = 0; p < 2; ++p) {
            const float a = v[2 * i + p], b = v[2 * (i + 1) + p];
            v[2 * i + p] = a + b;
            v[2 * (i + 1) + p] = a - b;
        }
#pragma unroll
    for (int i = 0; i < 8; i += 4)   // len = 128 (i bit 1)
#pragma unroll
        for (int k = 0; k < 2; ++k)
#pragma unroll
            for (int p = 0; p < 2; ++p) {
                const float a = v[2 * (i + k) + p], b = v[2 * (i + k + 2) + p];
                v[2 * (i + k) + p] = a + b;
                v[2 * (i + k + 2) + p] = a - b;
            }
#pragma unroll
    for (int j = 0; j < 16; ++j) v[j] *= 1.0f / 16.0f;
}
// Dequantize 16 contiguous latent values per lane: 8 code bytes (one uint2) + one scale.
// v[j] is dim lane*16 + j; no inverse H256 here when the caller uses the Q/O basis shift.
template <int FMT>
__device__ __forceinline__ void kv4_deq_row_reg16_(const uint8_t* rp, float* v, int lane) {
    if constexpr (FMT == 2) {
        const float sc = e4m3_dec_(rp[256 + (lane >> 1)]);
        const uint8_t* cb = rp + 8 * lane;
#if !defined(MAYA_USE_HIP) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000 && defined(HY4_HAVE_FP4_H)
        // sm_100+: hardware E2M1x2 -> half2.  The values are exact in half, so the float
        // multiply by the E4M3 scale matches the arithmetic decode bit for bit.
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const __half2_raw h = __nv_cvt_fp4x2_to_halfraw2((__nv_fp4x2_storage_t) cb[k], __NV_E2M1);
            const __half2 h2 = __halves2half2(__ushort_as_half(h.x), __ushort_as_half(h.y));
            const float2 f = __half22float2(h2);
            v[2 * k] = f.x * sc;
            v[2 * k + 1] = f.y * sc;
        }
#else
        const uint2 u = *(const uint2*) (rp + 8 * lane);
        const uint32_t w[2] = {u.x, u.y};
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            const int b = j >> 1;
            const uint32_t sh = 8u * (uint32_t) (b & 3) + 4u * (uint32_t) (j & 1);
            v[j] = e2m1_dec_((uint8_t) ((w[b >> 2] >> sh) & 0x0fu)) * sc;
        }
#endif
    } else {
        const uint2 u = *(const uint2*) (rp + 8 * lane);
        const uint32_t w[2] = {u.x, u.y};
        const float sc = __half2float(__ushort_as_half(*(const uint16_t*) (rp + 256)));
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            const int b = j >> 1;
            const uint32_t sh = 8u * (uint32_t) (b & 3) + 4u * (uint32_t) (j & 1);
            v[j] = rq4_lvl_((uint8_t) ((w[b >> 2] >> sh) & 0x0fu)) * sc;
        }
    }
}
// NVFP4 row directly as half2 (8 pairs/lane) for F16 consumers: the E2M1 value and E4M3 scale
// are exact in half, and half multiply equals float multiply + half rounding for these ranges.
__device__ __forceinline__ void kv4_deq_row_reg16_h2_(const uint8_t* rp, __half2* hv, int lane) {
#if !defined(MAYA_USE_HIP) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000 && defined(HY4_HAVE_FP4_H)
    const __half sh = __float2half_rn(e4m3_dec_(rp[256 + (lane >> 1)]));
    const __half2 sc2 = __halves2half2(sh, sh);
    const uint8_t* cb = rp + 8 * lane;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        const __half2_raw h = __nv_cvt_fp4x2_to_halfraw2((__nv_fp4x2_storage_t) cb[k], __NV_E2M1);
        const __half2 h2 = __halves2half2(__ushort_as_half(h.x), __ushort_as_half(h.y));
        hv[k] = __hmul2(h2, sc2);
    }
#else
    float v[16];
    kv4_deq_row_reg16_<2>(rp, v, lane);
#pragma unroll
    for (int k = 0; k < 8; ++k) hv[k] = __floats2half2_rn(v[2 * k], v[2 * k + 1]);
#endif
}



// ---------------------------------------------------------------- int8 rows
__global__ void q8_kernel(const float* __restrict__ x, size_t ldx, int rows, int k, int8_t* __restrict__ q,
                          float* __restrict__ d) {
    const int b = blockIdx.x * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (b * 32 >= k) return;
    for (int r = (int) blockIdx.y; r < rows; r += (int) gridDim.y) {
        const float v = x[(size_t) r * ldx + (size_t) b * 32 + lane];
        const float am = warp_max(fabsf(v));
        const float sc = am / 127.0f;
        q[(size_t) r * k + (size_t) b * 32 + lane] = (int8_t) (am > 0.0f ? __float2int_rn(v / sc) : 0);
        if (lane == 0) d[(size_t) r * (k / 32) + b] = sc;
    }
}

// A kernel's own values as the next GEMV's int8 rows too (Q8Out): a warp's 32 lanes hold 32 consecutive values of a row
// - block at / 32 of q8_kernel's layout - and make its code and scale, q8_kernel's arithmetic on the values written.
// Every lane of the warp calls it (the row a multiple of 32 values).
__device__ __forceinline__ void q8_put(float v, size_t at, const Q8Out& o) {
    const float am = warp_max(fabsf(v));
    const float sc = am / 127.0f;
    const int8_t c = (int8_t) (am > 0.0f ? __float2int_rn(v / sc) : 0);
    o.q[at] = c;
    if (o.q2 != nullptr) o.q2[at] = c;
    if ((threadIdx.x & 31) == 0) {
        o.d[at / 32] = sc;
        if (o.d2 != nullptr) o.d2[at / 32] = sc;
    }
}
// q8_kernel's rows, each written twice - rows 2 r and 2 r + 1 of q2 / d2 (q8_rows then dup_rows_q8, in one launch)
__global__ void q8_dup_kernel(const float* __restrict__ x, size_t ldx, int rows, int k, int8_t* __restrict__ q2,
                              float* __restrict__ d2) {
    const int b = blockIdx.x * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (b * 32 >= k) return;
    for (int r = (int) blockIdx.y; r < rows; r += (int) gridDim.y) {
        const float v = x[(size_t) r * ldx + (size_t) b * 32 + lane];
        const float am = warp_max(fabsf(v));
        const float sc = am / 127.0f;
        const int8_t c = (int8_t) (am > 0.0f ? __float2int_rn(v / sc) : 0);
        q2[(size_t) (2 * r) * k + (size_t) b * 32 + lane] = c;
        q2[(size_t) (2 * r + 1) * k + (size_t) b * 32 + lane] = c;
        if (lane == 0) {
            d2[(size_t) (2 * r) * (k / 32) + b] = sc;
            d2[(size_t) (2 * r + 1) * (k / 32) + b] = sc;
        }
    }
}

__global__ void q8_heads_kernel(const float* __restrict__ x, size_t ldt, size_t ldh, int T, int TH, int k,
                                int8_t* __restrict__ q, float* __restrict__ d) {
    const int b = blockIdx.x * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (b * 32 >= k) return;
    for (int r = (int) blockIdx.y; r < TH; r += (int) gridDim.y) {
        const int h = r / T, t = r % T;
        const float v = x[(size_t) t * ldt + (size_t) h * ldh + (size_t) b * 32 + lane];
        const float am = warp_max(fabsf(v));
        const float sc = am / 127.0f;
        q[(size_t) r * k + (size_t) b * 32 + lane] = (int8_t) (am > 0.0f ? __float2int_rn(v / sc) : 0);
        if (lane == 0) d[(size_t) r * (k / 32) + b] = sc;
    }
}
__global__ void copy_cols_kernel(const float* __restrict__ src, size_t lds, float* __restrict__ dst, size_t ldd, int n,
                                 size_t total) {
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    const size_t r = i / n, c = i % n;
    dst[r * ldd + c] = src[r * lds + c];
}
struct NoBatch {};
template <typename D, bool BATCH = false, typename B = NoBatch>
__global__ void store_rows_kernel(const float* __restrict__ src, int T, int n, D* __restrict__ ring, int R,
                                  const int* __restrict__ pos, B rings = {}) {
    for (int t = (int) blockIdx.y; t < T; t += (int) gridDim.y) {
        D* rptr = ring;
        if constexpr (BATCH) rptr = (D*) rings.p[t];
        for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x)
            rptr[(size_t) (pos[t] % R) * n + i] = (D) src[(size_t) t * n + i];
    }
}

// ---------------------------------------------------------------- F32 / BF16 GEMV: a warp a row, up to 8 columns a pass
template <typename W, int NC>
__global__ void gemv_kernel(const W* __restrict__ w, size_t ld, int k, int n, const float* __restrict__ x, size_t ldx,
                            int ncol, float* __restrict__ y, size_t ldy, float alpha) {
    const int row = blockIdx.x * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (row >= n) return;
    const W* wr = w + (size_t) row * ld;
    for (int c0 = (int) blockIdx.y * NC; c0 < ncol; c0 += (int) gridDim.y * NC) {
        float acc[NC];
#pragma unroll
        for (int c = 0; c < NC; ++c) acc[c] = 0.0f;
        for (int i = lane * 2; i < k; i += 64) {
            float w0, w1;
            if constexpr (sizeof(W) == 2) {
                const uint32_t p = *(const uint32_t*) (wr + i);
                w0 = __uint_as_float(p << 16);
                w1 = __uint_as_float(p & 0xffff0000u);
            } else {
                const float2 p = *(const float2*) (wr + i);
                w0 = p.x;
                w1 = p.y;
            }
#pragma unroll
            for (int c = 0; c < NC; ++c)
                if (c0 + c < ncol) {
                    const float2 xv = *(const float2*) (x + (size_t) (c0 + c) * ldx + i);
                    acc[c] = fmaf(w0, xv.x, fmaf(w1, xv.y, acc[c]));
                }
        }
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            const float v = warp_sum(acc[c]);
            if (lane == 0 && c0 + c < ncol) y[(size_t) (c0 + c) * ldy + row] = alpha * v;
        }
    }
}
template <typename W>
__global__ void __launch_bounds__(256) gemv_rows_kernel(const W* __restrict__ w, size_t ld, int k,
                                                        const float* __restrict__ x, size_t ldx, int ncol,
                                                        float* __restrict__ y, size_t ldy, float alpha) {
    const int row = blockIdx.x;
    const W* wr = w + (size_t) row * ld;
    for (int c = (int) blockIdx.y; c < ncol; c += (int) gridDim.y) {
        const float* xc = x + (size_t) c * ldx;
        float acc = 0.0f;
        for (int i = threadIdx.x; i < k; i += blockDim.x) {
            float wv;
            if constexpr (sizeof(W) == 2) wv = __uint_as_float((uint32_t) wr[i] << 16);
            else wv = (float) wr[i];
            acc = fmaf(wv, xc[i], acc);
        }
        acc = block_sum(acc);
        if (threadIdx.x == 0) y[(size_t) c * ldy + row] = alpha * acc;
        if (c + (int) gridDim.y < ncol) __syncthreads();
    }
}
// (a row's 4 weights at k index i: W F32 or BF16)
template <typename W>
__device__ __forceinline__ float4 gemv4_w(const W* __restrict__ wr, int i) {
    float4 wv;
    if constexpr (sizeof(W) == 2) {
        const uint2 p = *(const uint2*) (wr + i);
        wv.x = __uint_as_float(p.x << 16);
        wv.y = __uint_as_float(p.x & 0xffff0000u);
        wv.z = __uint_as_float(p.y << 16);
        wv.w = __uint_as_float(p.y & 0xffff0000u);
    } else {
        wv = *(const float4*) (wr + i);
    }
    return wv;
}
// AMD, a window's columns: gemv4_kernel's sums with x's columns staged in shared memory 1024 values at a time - the
// block's 8 rows read x there, where every row re-read it from the caches (a verify window's 4 columns put the router's
// F32 rows at a quarter of the memory's speed on a Radeon; one column gains nothing from it).  Each lane's steps, their
// order and the warp's sum are gemv4_kernel's: the same bits.
template <typename W, int NC>
__global__ void __launch_bounds__(128) gemv4s_kernel(const W* __restrict__ w, size_t ld, int k, int n,
                                                     const float* __restrict__ x, size_t ldx, int ncol,
                                                     float* __restrict__ y, size_t ldy, float alpha) {
    constexpr int KC = 512;
    __shared__ float4 xs[NC][KC / 4];
    const int row = blockIdx.x * 4 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    const bool live = row < n;
    const W* wr = w + (size_t) (live ? row : 0) * ld;
    for (int c0 = (int) blockIdx.y * NC; c0 < ncol; c0 += (int) gridDim.y * NC) {
        float acc[NC];
#pragma unroll
        for (int c = 0; c < NC; ++c) acc[c] = 0.0f;
        for (int k0 = 0; k0 < k; k0 += KC) {
            const int kq = min(KC, k - k0) / 4;   // (k a multiple of 128)
            __syncthreads();
            for (int idx = (int) threadIdx.x; idx < NC * kq; idx += 128) {
                const int c = idx / kq, q = idx - c * kq;
                xs[c][q] = c0 + c < ncol ? *(const float4*) (x + (size_t) (c0 + c) * ldx + k0 + 4 * q)
                                         : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            }
            __syncthreads();
            if (!live) continue;
#pragma unroll 4
            for (int i = lane * 4; i < 4 * kq; i += 128) {
                const float4 wv = gemv4_w(wr, k0 + i);
#pragma unroll
                for (int c = 0; c < NC; ++c)
                    if (c0 + c < ncol) {
                        const float4 xv = xs[c][i / 4];
                        acc[c] = fmaf(wv.w, xv.w, fmaf(wv.z, xv.z, fmaf(wv.y, xv.y, fmaf(wv.x, xv.x, acc[c]))));
                    }
            }
        }
        if (live) {
#pragma unroll
            for (int c = 0; c < NC; ++c) {
                const float v = warp_sum(acc[c]);
                if (lane == 0 && c0 + c < ncol) y[(size_t) (c0 + c) * ldy + row] = alpha * v;
            }
        }
    }
}
// ... 16-byte loads (4 values a lane a step, rows and columns 16-byte aligned, k a multiple of 128): a column's sums in
// the same order whatever NC, so a window's rows are a token's bits
template <typename W, int NC>
__global__ void gemv4_kernel(const W* __restrict__ w, size_t ld, int k, int n, const float* __restrict__ x, size_t ldx,
                             int ncol, float* __restrict__ y, size_t ldy, float alpha) {
    const int row = blockIdx.x * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (row >= n) return;
    const W* wr = w + (size_t) row * ld;
    for (int c0 = (int) blockIdx.y * NC; c0 < ncol; c0 += (int) gridDim.y * NC) {
        float acc[NC];
#pragma unroll
        for (int c = 0; c < NC; ++c) acc[c] = 0.0f;
        for (int i = lane * 4; i < k; i += 128) {
            float4 wv;
            if constexpr (sizeof(W) == 2) {
                const uint2 p = *(const uint2*) (wr + i);
                wv.x = __uint_as_float(p.x << 16);
                wv.y = __uint_as_float(p.x & 0xffff0000u);
                wv.z = __uint_as_float(p.y << 16);
                wv.w = __uint_as_float(p.y & 0xffff0000u);
            } else {
                wv = *(const float4*) (wr + i);
            }
#pragma unroll
            for (int c = 0; c < NC; ++c)
                if (c0 + c < ncol) {
                    const float4 xv = *(const float4*) (x + (size_t) (c0 + c) * ldx + i);
                    acc[c] = fmaf(wv.w, xv.w, fmaf(wv.z, xv.z, fmaf(wv.y, xv.y, fmaf(wv.x, xv.x, acc[c]))));
                }
        }
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            const float v = warp_sum(acc[c]);
            if (lane == 0 && c0 + c < ncol) y[(size_t) (c0 + c) * ldy + row] = alpha * v;
        }
    }
}
// gemv4_kernel with a lane's loads asked for AH steps at a time: a lane's 24 steps of a row of 3072 each waited for
// its own weight load and its columns' x loads before the next step's were asked for - a row's time was those round
// trips, one after another.  Here the AH steps' weights and x are asked for together, then their products made in
// gemv4_kernel's order (a column's chain x, y, z, w of step after step), and the columns' sums over the lanes go level
// by level together - each column's own additions.  The same bits.
template <typename W, int NC, int AH, int RPB = 8>
__global__ void gemv4a_kernel(const W* __restrict__ w, size_t ld, int k, int n, const float* __restrict__ x, size_t ldx,
                              int ncol, float* __restrict__ y, size_t ldy, float alpha) {
    const int row = blockIdx.x * RPB + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (row >= n) return;
    const W* wr = w + (size_t) row * ld;
    for (int c0 = (int) blockIdx.y * NC; c0 < ncol; c0 += (int) gridDim.y * NC) {
        float acc[NC];
#pragma unroll
        for (int c = 0; c < NC; ++c) acc[c] = 0.0f;
        for (int i0 = lane * 4; i0 < k; i0 += 128 * AH) {
            float4 wv[AH], xs[AH][NC];
#pragma unroll
            for (int a = 0; a < AH; ++a) {
                const int i = i0 + 128 * a;
                if constexpr (sizeof(W) == 2) {
                    const uint2 p = i < k ? *(const uint2*) (wr + i) : make_uint2(0u, 0u);
                    wv[a].x = __uint_as_float(p.x << 16);
                    wv[a].y = __uint_as_float(p.x & 0xffff0000u);
                    wv[a].z = __uint_as_float(p.y << 16);
                    wv[a].w = __uint_as_float(p.y & 0xffff0000u);
                } else {
                    wv[a] = i < k ? *(const float4*) (wr + i) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                }
            }
#pragma unroll
            for (int a = 0; a < AH; ++a)
#pragma unroll
                for (int c = 0; c < NC; ++c) {
                    const int i = i0 + 128 * a;
                    const bool in = i < k && c0 + c < ncol;
                    xs[a][c] = in ? *(const float4*) (x + (size_t) (c0 + c) * ldx + i) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                }
#pragma unroll
            for (int a = 0; a < AH; ++a)
                if (i0 + 128 * a < k) {
#pragma unroll
                    for (int c = 0; c < NC; ++c)
                        if (c0 + c < ncol) acc[c] = fmaf(wv[a].x, xs[a][c].x, acc[c]);
#pragma unroll
                    for (int c = 0; c < NC; ++c)
                        if (c0 + c < ncol) acc[c] = fmaf(wv[a].y, xs[a][c].y, acc[c]);
#pragma unroll
                    for (int c = 0; c < NC; ++c)
                        if (c0 + c < ncol) acc[c] = fmaf(wv[a].z, xs[a][c].z, acc[c]);
#pragma unroll
                    for (int c = 0; c < NC; ++c)
                        if (c0 + c < ncol) acc[c] = fmaf(wv[a].w, xs[a][c].w, acc[c]);
                }
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            float t[NC];
#pragma unroll
            for (int c = 0; c < NC; ++c) t[c] = __shfl_xor_sync(0xffffffffu, acc[c], o);
#pragma unroll
            for (int c = 0; c < NC; ++c) acc[c] += t[c];
        }
        if (lane == 0) {
#pragma unroll
            for (int c = 0; c < NC; ++c)
                if (c0 + c < ncol) y[(size_t) (c0 + c) * ldy + row] = alpha * acc[c];
        }
    }
}
#if !defined(MAYA_USE_HIP)
// High-precision BF16 Tensor Core GEMV (m16n8k16 with x = x_hi + x_lo -> ~15-bit mantissa, ~2e-6 rel err).
// Uses half the threadblocks of gemv4a (16 rows/block, WK warps splitting K) for faster L2-hot router GEMVs and
// lower SM contention with concurrent side-stream kernels.
template <int WK>
__global__ void __launch_bounds__(WK * 32) gemv_bf16_mma_hilo_kernel(
    const uint16_t* __restrict__ w, size_t ld, int k, int n,
    const float* __restrict__ x, size_t ldx, int ncol, float* __restrict__ y, size_t ldy, float alpha) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    __shared__ float red[WK * 128];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int row_base = blockIdx.x * 16;
    if (row_base >= n) return;
    const int g = lane >> 2, t = lane & 3;
    const uint16_t* w0 = w + (size_t) min(row_base + g, n - 1) * ld;
    const uint16_t* w1 = w + (size_t) min(row_base + g + 8, n - 1) * ld;
    const bool vx = g < ncol;
    const float* xcol = x + (size_t) (vx ? g : 0) * ldx;

    auto f2bf = [](float f) -> uint16_t {
        uint32_t u = __float_as_uint(f);
        u += 0x7fffu + ((u >> 16) & 1u);
        return (uint16_t) (u >> 16);
    };
    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    const int nstep = k >> 4;
    for (int st = warp; st < nstep; st += WK) {
        const int kk = st << 4;
        const uint32_t a0 = *(const uint32_t*) (w0 + kk + 2 * t);
        const uint32_t a1 = *(const uint32_t*) (w1 + kk + 2 * t);
        const uint32_t a2 = *(const uint32_t*) (w0 + kk + 8 + 2 * t);
        const uint32_t a3 = *(const uint32_t*) (w1 + kk + 8 + 2 * t);
        const float2 x0f = vx ? *(const float2*) (xcol + kk + 2 * t) : make_float2(0.0f, 0.0f);
        const float2 x1f = vx ? *(const float2*) (xcol + kk + 8 + 2 * t) : make_float2(0.0f, 0.0f);
        const uint16_t h0x = f2bf(x0f.x), h0y = f2bf(x0f.y);
        const uint16_t h1x = f2bf(x1f.x), h1y = f2bf(x1f.y);
        const uint32_t b0 = (uint32_t) h0x | ((uint32_t) h0y << 16);
        const uint32_t b1 = (uint32_t) h1x | ((uint32_t) h1y << 16);
        asm volatile(
            "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
            "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
            : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
        const uint16_t l0x = f2bf(x0f.x - __uint_as_float((uint32_t) h0x << 16));
        const uint16_t l0y = f2bf(x0f.y - __uint_as_float((uint32_t) h0y << 16));
        const uint16_t l1x = f2bf(x1f.x - __uint_as_float((uint32_t) h1x << 16));
        const uint16_t l1y = f2bf(x1f.y - __uint_as_float((uint32_t) h1y << 16));
        const uint32_t bl0 = (uint32_t) l0x | ((uint32_t) l0y << 16);
        const uint32_t bl1 = (uint32_t) l1x | ((uint32_t) l1y << 16);
        asm volatile(
            "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
            "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
            : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(bl0), "r"(bl1));
    }
    const int c0 = 2 * t, c1 = 2 * t + 1;
    float* mr = red + warp * 128;
    mr[g * 8 + c0] = d0;
    mr[g * 8 + c1] = d1;
    mr[(g + 8) * 8 + c0] = d2;
    mr[(g + 8) * 8 + c1] = d3;
    __syncthreads();
    if (warp == 0) {
        float s0 = d0, s1 = d1, s2 = d2, s3 = d3;
#pragma unroll
        for (int q = 1; q < WK; ++q) {
            const float* o = red + q * 128;
            s0 += o[g * 8 + c0];
            s1 += o[g * 8 + c1];
            s2 += o[(g + 8) * 8 + c0];
            s3 += o[(g + 8) * 8 + c1];
        }
        const int r0 = row_base + g, r1 = row_base + g + 8;
        if (r0 < n) {
            if (c0 < ncol) y[(size_t) c0 * ldy + r0] = alpha * s0;
            if (c1 < ncol) y[(size_t) c1 * ldy + r0] = alpha * s1;
        }
        if (r1 < n) {
            if (c0 < ncol) y[(size_t) c0 * ldy + r1] = alpha * s2;
            if (c1 < ncol) y[(size_t) c1 * ldy + r1] = alpha * s3;
        }
    }
#else
    (void) w, (void) ld, (void) k, (void) n, (void) x, (void) ldx, (void) ncol, (void) y, (void) ldy, (void) alpha;
#endif
}
static bool sm80_on() {
    static std::atomic<int> known[64];
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) return false;
    int v = known[dev].load(std::memory_order_relaxed);
    if (v == 0) {
        int major = 0;
        const bool ok = cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess && major >= 8;
        if (!ok) (void) cudaGetLastError();
        v = ok ? 2 : 1;
        known[dev].store(v, std::memory_order_relaxed);
    }
    return v == 2;
}
static int dev_sm_count_k() {
    static std::atomic<int> known[64];
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) return 0;
    int v = known[dev].load(std::memory_order_relaxed);
    if (v == 0) {
        int sms = 0;
        if (cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess) {
            (void) cudaGetLastError();
            sms = -1;
        }
        v = sms > 0 ? sms : -1;
        known[dev].store(v, std::memory_order_relaxed);
    }
    return v > 0 ? v : 0;
}
#endif
template <typename W>
void gemv(const W* w, size_t ld, int k, int n, const float* x, size_t ldx, int ncol, float* y, size_t ldy, float alpha,
          cudaStream_t s) {
    if (ncol <= 0 || n <= 0) return;
#if !defined(MAYA_USE_HIP)
    if constexpr (std::is_same_v<W, uint16_t>) {
        static const bool bf16_mma = !(std::getenv("HY4_BF16_MMA") && std::atoi(std::getenv("HY4_BF16_MMA")) == 0);
        if (bf16_mma && ncol >= 4 && ncol <= 8 && k >= 1024 && (k & 15) == 0 &&
            (ld & 1) == 0 && (ldx & 1) == 0 && (((uintptr_t) w & 3u) == 0u) && (((uintptr_t) x & 7u) == 0u) &&
            sm80_on()) {
            if (n >= 128 && n <= 1024) {
                gemv_bf16_mma_hilo_kernel<12><<<(unsigned) ((n + 15) / 16), 384, 0, s>>>(
                    w, ld, k, n, x, ldx, ncol, y, ldy, alpha);
                check("gemv_bf16_mma");
                return;
            }
            if (n >= 4096 && dev_sm_count_k() >= 64) {
                gemv_bf16_mma_hilo_kernel<8><<<(unsigned) ((n + 15) / 16), 256, 0, s>>>(
                    w, ld, k, n, x, ldx, ncol, y, ldy, alpha);
                check("gemv_bf16_mma");
                return;
            }
        }
    }
#endif
    static const bool old = std::getenv("HY4_GEMV_OLD") != nullptr;
    const bool v4 = !old && n >= 128 && k % 128 == 0 && ld % 8 == 0 && ldx % 4 == 0 && ((uintptr_t) w & 15) == 0 &&
                    ((uintptr_t) x & 15) == 0;
#if defined(MAYA_USE_HIP)
    static const int hip_ahead = [] {
        const char* e = std::getenv("HY4_GEMV_HIP_AHEAD");
        return e && *e ? std::atoi(e) : 2;   // 1: ncol==1 uses gemv4a_kernel; 2: all ncol use gemv4a_kernel
    }();
    if (v4 && ncol > 1 && hip_ahead < 2) {   // (AMD, a window's columns: x staged in shared memory - the same sums; one column: below)
        const dim3 b(128), g1((unsigned) ((n + 3) / 4), 1);
        if (ncol <= 4) gemv4s_kernel<W, 4><<<g1, b, 0, s>>>(w, ld, k, n, x, ldx, ncol, y, ldy, alpha);
        else if (ncol <= 6) gemv4s_kernel<W, 6><<<g1, b, 0, s>>>(w, ld, k, n, x, ldx, ncol, y, ldy, alpha);
        else
            gemv4s_kernel<W, 8><<<dim3((unsigned) ((n + 3) / 4), (unsigned) std::min((ncol + 7) / 8, 65535)), b, 0, s>>>(
                w, ld, k, n, x, ldx, ncol, y, ldy, alpha);
        check("gemv4s");
        return;
    }
#endif
    if (v4) {
        const dim3 b(256), g1((unsigned) ((n + 7) / 8), 1);
        // (5 and 6 columns: their own instances - a window of 5 tokens paid for the 8-column one's code; a column's
        //  sums are the same lanes' in the same order whatever the instance.  HY4_GEMV56=0: as before)
        static const bool nc56 = !(std::getenv("HY4_GEMV56") && std::getenv("HY4_GEMV56")[0] == '0');
#if defined(MAYA_USE_SYCL)
        // On Intel SYCL (SIMD32, 128 GRFs), gemv4a_kernel's float4 xs[AH][NC] spills heavily for ncol > 1;
        // keep gemv4a_kernel<W, 1, 4> for T=1 decode and use spill-free gemv4_kernel for ncol > 1.
        static const bool ahead = !(std::getenv("HY4_GEMV_AHEAD") && std::getenv("HY4_GEMV_AHEAD")[0] == '0');
        if (ahead && ncol == 1) {
            gemv4a_kernel<W, 1, 4><<<g1, b, 0, s>>>(w, ld, k, n, x, ldx, ncol, y, ldy, alpha);
            check("gemv4a");
            return;
        }
#elif defined(MAYA_USE_HIP)
        if (hip_ahead >= 1 && nc56) {
            static const int rpb_env = [] {
                const char* e = std::getenv("HY4_GEMV_RPB");
                return e && *e ? std::atoi(e) : (cdna2_gpu() ? 4 : 8);   // RPB=4 default on gfx90a (8: as upstream)
            }();
            if (ncol == 1 && rpb_env == 4) {
                const dim3 bb(128), gg((unsigned) ((n + 3) / 4), 1);
                gemv4a_kernel<W, 1, 4, 4><<<gg, bb, 0, s>>>(w, ld, k, n, x, ldx, ncol, y, ldy, alpha);
            } else if (ncol == 1 && rpb_env == 2) {
                const dim3 bb(64), gg((unsigned) ((n + 1) / 2), 1);
                gemv4a_kernel<W, 1, 4, 2><<<gg, bb, 0, s>>>(w, ld, k, n, x, ldx, ncol, y, ldy, alpha);
            } else if (ncol == 1) gemv4a_kernel<W, 1, 4><<<g1, b, 0, s>>>(w, ld, k, n, x, ldx, ncol, y, ldy, alpha);
            else if (ncol == 2) gemv4a_kernel<W, 2, 4><<<g1, b, 0, s>>>(w, ld, k, n, x, ldx, ncol, y, ldy, alpha);
            else if (ncol <= 4) gemv4a_kernel<W, 4, 4><<<g1, b, 0, s>>>(w, ld, k, n, x, ldx, ncol, y, ldy, alpha);
            else if (ncol == 5) gemv4a_kernel<W, 5, 3><<<g1, b, 0, s>>>(w, ld, k, n, x, ldx, ncol, y, ldy, alpha);
            else if (ncol == 6) gemv4a_kernel<W, 6, 3><<<g1, b, 0, s>>>(w, ld, k, n, x, ldx, ncol, y, ldy, alpha);
            else
                gemv4a_kernel<W, 8, 3><<<dim3((unsigned) ((n + 7) / 8), (unsigned) std::min((ncol + 7) / 8, 65535)), b, 0, s>>>(
                    w, ld, k, n, x, ldx, ncol, y, ldy, alpha);
            check("gemv4a");
            return;
        }
#else
        // (gemv4a_kernel: 4 steps' loads together up to 4 columns, 3 with more - the registers; HY4_GEMV_AHEAD=0: as before)
        static const bool ahead = !(std::getenv("HY4_GEMV_AHEAD") && std::getenv("HY4_GEMV_AHEAD")[0] == '0');
        if (ahead && nc56) {
            if (ncol == 1) gemv4a_kernel<W, 1, 4><<<g1, b, 0, s>>>(w, ld, k, n, x, ldx, ncol, y, ldy, alpha);
            else if (ncol == 2) gemv4a_kernel<W, 2, 4><<<g1, b, 0, s>>>(w, ld, k, n, x, ldx, ncol, y, ldy, alpha);
            else if (ncol <= 4) gemv4a_kernel<W, 4, 4><<<g1, b, 0, s>>>(w, ld, k, n, x, ldx, ncol, y, ldy, alpha);
            else if (ncol == 5) gemv4a_kernel<W, 5, 3><<<g1, b, 0, s>>>(w, ld, k, n, x, ldx, ncol, y, ldy, alpha);
            else if (ncol == 6) gemv4a_kernel<W, 6, 3><<<g1, b, 0, s>>>(w, ld, k, n, x, ldx, ncol, y, ldy, alpha);
            else
                gemv4a_kernel<W, 8, 3><<<dim3((unsigned) ((n + 7) / 8), (unsigned) std::min((ncol + 7) / 8, 65535)), b, 0, s>>>(
                    w, ld, k, n, x, ldx, ncol, y, ldy, alpha);
            check("gemv4a");
            return;
        }
#endif
        if (ncol == 1) gemv4_kernel<W, 1><<<g1, b, 0, s>>>(w, ld, k, n, x, ldx, ncol, y, ldy, alpha);
        else if (ncol <= 4) gemv4_kernel<W, 4><<<g1, b, 0, s>>>(w, ld, k, n, x, ldx, ncol, y, ldy, alpha);
        else if (ncol == 5 && nc56) gemv4_kernel<W, 5><<<g1, b, 0, s>>>(w, ld, k, n, x, ldx, ncol, y, ldy, alpha);
        else if (ncol == 6 && nc56) gemv4_kernel<W, 6><<<g1, b, 0, s>>>(w, ld, k, n, x, ldx, ncol, y, ldy, alpha);
        else
            gemv4_kernel<W, 8><<<dim3((unsigned) ((n + 7) / 8), (unsigned) std::min((ncol + 7) / 8, 65535)), b, 0, s>>>(
                w, ld, k, n, x, ldx, ncol, y, ldy, alpha);
        check("gemv4");
        return;
    }
    if (n < 128) {   // (few rows: a block each, every one of its warps on a part of k)
        gemv_rows_kernel<W><<<dim3((unsigned) n, (unsigned) std::min(ncol, 65535)), 256, 0, s>>>(
            w, ld, k, x, ldx, ncol, y, ldy, alpha);
        check("gemv_rows");
        return;
    }
    const dim3 b(256);
    if (ncol == 1) {
        gemv_kernel<W, 1><<<dim3((unsigned) ((n + 7) / 8), 1), b, 0, s>>>(w, ld, k, n, x, ldx, ncol, y, ldy, alpha);
    } else {
        gemv_kernel<W, 8><<<dim3((unsigned) ((n + 7) / 8), (unsigned) std::min((ncol + 7) / 8, 65535)), b, 0, s>>>(
            w, ld, k, n, x, ldx, ncol, y, ldy, alpha);
    }
    check("gemv");
}

// ---------------------------------------------------------------- norms
// (a thread's values and their weights read first - their loads in flight together - then summed and scaled in the
//  order they were: a thread's 12 values of 3072 were 12 memory trips one after another, and its 12 weights - cold, a
//  layer's are read once a window - 12 more.  Up to kRmsPer values a thread; wider rows as before)
constexpr int kRmsPer = 16;
__global__ void rms_kernel(const float* __restrict__ x, size_t ldx, int n, const float* __restrict__ w, float eps,
                           float* __restrict__ y, size_t ldy, const Q8Out q8, const int ahead) {
    const float* xr = x + (size_t) blockIdx.x * ldx;
    float ss = 0.0f;
    if (ahead && n <= kRmsPer * (int) blockDim.x) {
        float* yo = y + (size_t) blockIdx.x * ldy;
        float v[kRmsPer], wv[kRmsPer];
#pragma unroll
        for (int j = 0; j < kRmsPer; ++j) {
            const int i = (int) threadIdx.x + j * (int) blockDim.x;
            v[j] = i < n ? xr[i] : 0.0f;
            wv[j] = i < n && w ? w[i] : 1.0f;
        }
#pragma unroll
        for (int j = 0; j < kRmsPer; ++j)
            if ((int) threadIdx.x + j * (int) blockDim.x < n) ss += v[j] * v[j];
        ss = block_sum(ss);
        const float r = 1.0f / sqrtf(ss / (float) n + eps);
#pragma unroll
        for (int j = 0; j < kRmsPer; ++j) {
            const int i = (int) threadIdx.x + j * (int) blockDim.x;
            if (i < n) {
                const float o = v[j] * r * wv[j];
                yo[i] = o;
                if (q8.q != nullptr) q8_put(o, (size_t) blockIdx.x * n + i, q8);
            }
        }
        return;
    }
    for (int i = threadIdx.x; i < n; i += blockDim.x) ss += xr[i] * xr[i];
    ss = block_sum(ss);
    const float r = 1.0f / sqrtf(ss / (float) n + eps);
    float* yr = y + (size_t) blockIdx.x * ldy;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {   // (n a multiple of 32 with q8: a warp's lanes together)
        const float o = xr[i] * r * (w ? w[i] : 1.0f);
        yr[i] = o;
        if (q8.q != nullptr) q8_put(o, (size_t) blockIdx.x * n + i, q8);
    }
}

// rms_kernel over more of the GPU for a few rows (HY4_RMS_SPLIT, on by default, rows <= 32): a row's 256-thread block
// was one SM's work.  Pass a: grid (4, rows) of 2 warps, warp w of the 8 doing rms_kernel's warp w - its threads'
// squares (i = 32 w + lane + 256 j) summed in rms_kernel's order and warp_sum'd - each warp's sum aside.  Pass b: the
// 8 sums warp_sum'd as block_sum's second step, then the row scaled and rounded as before (grid (n / 256, rows): the
// same element a thread as rms_kernel's, so in place works).  The same sums in the same order: the same bits.
template <int JMAX = kRmsPer>
__global__ void __launch_bounds__(64) rms_a_kernel(const float* __restrict__ x, size_t ldx, int n,
                                                   float* __restrict__ wsum) {
    const int w = blockIdx.x * 2 + (threadIdx.x >> 5), lane = threadIdx.x & 31, vt = w * 32 + lane;
    const float* xr = x + (size_t) blockIdx.y * ldx;
    float v[JMAX];
#pragma unroll
    for (int j = 0; j < JMAX; ++j) {
        const int i = vt + j * 256;
        v[j] = i < n ? xr[i] : 0.0f;
    }
    float ss = 0.0f;
#pragma unroll
    for (int j = 0; j < JMAX; ++j)
        if (vt + j * 256 < n) ss += v[j] * v[j];
    ss = warp_sum(ss);
    if (lane == 0) wsum[(size_t) blockIdx.y * 8 + w] = ss;
}
__global__ void __launch_bounds__(256) rms_b_kernel(const float* __restrict__ x, size_t ldx, int n,
                                                    const float* __restrict__ w, float eps, float* __restrict__ y,
                                                    size_t ldy, const float* __restrict__ wsum, const Q8Out q8) {
    const int lane = threadIdx.x & 31;
    float r = lane < 8 ? wsum[(size_t) blockIdx.y * 8 + lane] : 0.0f;
    r = warp_sum(r);
    r = 1.0f / sqrtf(r / (float) n + eps);
    const int i = blockIdx.x * 256 + threadIdx.x;
    if (i < n) {   // (n a multiple of 32 with q8: a warp's lanes together)
        const float o = x[(size_t) blockIdx.y * ldx + i] * r * (w ? w[i] : 1.0f);
        y[(size_t) blockIdx.y * ldy + i] = o;
        if (q8.q != nullptr) q8_put(o, (size_t) blockIdx.y * n + i, q8);
    }
}

// ---------------------------------------------------------------- hyper-connections
// a block a token: rmsnorm of the hc E values, the 2 hc (head: hc) mixes, pre / post, cur
// Two passes so a token's 12288 values are read by many blocks: hc_part (grid (kHcBlocks, T)) - each block a slice's
// sum of squares and its 2 hc (head: hc) partial dots with fn's rows; hc_fin (a block a token) - the sums, the mixes,
// pre / post, cur
constexpr int kHcBlocks = 24, kMaxM = 16;
// (BYEL: fn by element - [HE][nm], nm a multiple of 4 - so an element's nm weights come in nm / 4 loads of 16 bytes,
//  not nm loads a memory trip each: the same products summed in the same order)
template <bool BYEL>
__device__ __forceinline__ void hc_part_body(int t, int b, const float* __restrict__ x, int HE, int nm,
                                             const float* __restrict__ fn, float* __restrict__ part) {
    __shared__ float sh[8][kMaxM + 1];
    const int per = (HE + kHcBlocks - 1) / kHcBlocks, i0 = b * per, i1 = min(HE, i0 + per);
    const float* xt = x + (size_t) t * HE;
    float acc[kMaxM + 1];
#pragma unroll
    for (int j = 0; j <= kMaxM; ++j) acc[j] = 0.0f;
    // (BYEL, a thread's values two at most - a token's 12288 over 24 blocks of 256: both values and their weights
    //  read first, the loads in flight together - the weights are cold, a layer's read once a window - then the same
    //  products summed in the same order)
    constexpr int kIt = 2;
    bool ahead = false;
    if constexpr (BYEL) ahead = i1 - i0 <= kIt * (int) blockDim.x;
    if (ahead) {
        float v[kIt];
        float4 wv[kIt][kMaxM / 4];
#pragma unroll
        for (int q = 0; q < kIt; ++q) {
            const int i = i0 + (int) threadIdx.x + q * (int) blockDim.x;
            const bool in = i < i1;
            v[q] = in ? xt[i] : 0.0f;
            const float4* f4 = (const float4*) (fn + (size_t) (in ? i : i0) * nm);
#pragma unroll
            for (int j = 0; j < kMaxM; j += 4)
                wv[q][j / 4] = in && j < nm ? f4[j / 4] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
#pragma unroll
        for (int q = 0; q < kIt; ++q)
            if (i0 + (int) threadIdx.x + q * (int) blockDim.x < i1) {
                acc[kMaxM] = fmaf(v[q], v[q], acc[kMaxM]);
#pragma unroll
                for (int j = 0; j < kMaxM; j += 4)
                    if (j < nm) {
                        acc[j] = fmaf(wv[q][j / 4].x, v[q], acc[j]);
                        acc[j + 1] = fmaf(wv[q][j / 4].y, v[q], acc[j + 1]);
                        acc[j + 2] = fmaf(wv[q][j / 4].z, v[q], acc[j + 2]);
                        acc[j + 3] = fmaf(wv[q][j / 4].w, v[q], acc[j + 3]);
                    }
            }
    }
    for (int i = i0 + (int) threadIdx.x; i < i1 && !ahead; i += blockDim.x) {
        const float v = xt[i];
        acc[kMaxM] = fmaf(v, v, acc[kMaxM]);
        if constexpr (BYEL) {
            const float4* f4 = (const float4*) (fn + (size_t) i * nm);
#pragma unroll
            for (int j = 0; j < kMaxM; j += 4)
                if (j < nm) {
                    const float4 wv = f4[j / 4];
                    acc[j] = fmaf(wv.x, v, acc[j]);
                    acc[j + 1] = fmaf(wv.y, v, acc[j + 1]);
                    acc[j + 2] = fmaf(wv.z, v, acc[j + 2]);
                    acc[j + 3] = fmaf(wv.w, v, acc[j + 3]);
                }
        } else {
#pragma unroll
            for (int j = 0; j < kMaxM; ++j)
                if (j < nm) acc[j] = fmaf(fn[(size_t) j * HE + i], v, acc[j]);
        }
    }
    const int w = threadIdx.x >> 5, l = threadIdx.x & 31;
#pragma unroll
    for (int j = 0; j <= kMaxM; ++j) {
        // (the sums past nm are zeros: written as such without their shuffles - the same bits)
        const float v = j < nm || j == kMaxM ? warp_sum(acc[j]) : 0.0f;
        if (l == 0) sh[w][j] = v;
    }
    __syncthreads();
    if ((int) threadIdx.x <= kMaxM) {
        float v = 0.0f;
        for (int q = 0; q < (int) (blockDim.x >> 5); ++q) v += sh[q][threadIdx.x];
        part[((size_t) t * kHcBlocks + b) * (kMaxM + 1) + threadIdx.x] = v;
    }
}
template <bool BYEL>
__global__ void __launch_bounds__(256) hc_part_kernel(const float* __restrict__ x, int T, int HE, int nm,
                                                      const float* __restrict__ fn, float* __restrict__ part) {
    for (int t = (int) blockIdx.y; t < T; t += (int) gridDim.y) {
        hc_part_body<BYEL>(t, blockIdx.x, x, HE, nm, fn, part);
        if (t + (int) gridDim.y < T) __syncthreads();
    }
}
// hc_fin's work for token t, KPER values a thread (E <= blockDim KPER); part read past L1 (another block's writes)
template <bool HEAD, int KPER>
__device__ __forceinline__ void hc_fin_body(int t, const float* __restrict__ x, int hc, int E,
                                            const float* __restrict__ part, const float* __restrict__ scale,
                                            const float* __restrict__ base, float eps, float hc_eps, float mag,
                                            float* __restrict__ cur, float* __restrict__ post,
                                            float* __restrict__ mix_out, const float* __restrict__ nw, float neps,
                                            const Q8Out& q8) {
    __shared__ float s_mix[kMaxM + 1], s_pre[8];
    __shared__ float s_part[kHcBlocks * (kMaxM + 1)];
    const int nm = HEAD ? hc : 2 * hc, HE = hc * E;
    // (the streams' values and the norm's weights - cold, a layer's read once a window - asked for at the start: a
    //  thread's loads in flight together while the mixes are made, not each behind the sum before it, the weights' six
    //  one after another at the end; the same sums in the same order)
    const float* xt = x + (size_t) t * HE;
    constexpr int kPer = KPER;   // (E <= blockDim kPer: a thread's values kept for the norm)
    float xa[kPer][8], nwv[kPer];
#pragma unroll
    for (int q = 0; q < kPer; ++q) {
        const int d = threadIdx.x + q * blockDim.x;
        nwv[q] = nw && d < E ? nw[d] : 1.0f;
#pragma unroll
        for (int j = 0; j < 8; ++j) xa[q][j] = d < E && j < hc ? xt[(size_t) j * E + d] : 0.0f;
    }
    // (the slices' partial sums: a thread a value into shared memory - 17 threads read their 24 one after another,
    //  each a trip past L1 - then summed in the slices' order as before: the same bits)
    constexpr int kNp = kHcBlocks * (kMaxM + 1);
    for (int i = threadIdx.x; i < kNp; i += blockDim.x)
        s_part[i] = maya::kernels::ld_l2(part + (size_t) t * kNp + i);
    __syncthreads();
    if ((int) threadIdx.x <= kMaxM) {
        float v = 0.0f;
        for (int b = 0; b < kHcBlocks; ++b) v += s_part[b * (kMaxM + 1) + threadIdx.x];
        s_mix[threadIdx.x] = v;
    }
    __syncthreads();
    // (a thread a stream, not thread 0 looping over them: CUDA 13.0's ptxas (V13.0.88) built that loop for sm_120
    //  with base + hc's address in 32 bits - its upper half dropped, an illegal read at the warm-up; the same products.
    //  12.9's ptxas builds it the same way, 12.8's and 13.3's do not; hc_pre1 (HY4_HC_ONE=1) shares this body)
    if ((int) threadIdx.x < hc) {
        const int j = threadIdx.x;
        const float r = 1.0f / sqrtf(s_mix[kMaxM] / (float) HE + eps);
        const float m0 = s_mix[j] * r;
        if (mix_out) mix_out[(size_t) t * nm + j] = m0;
        s_pre[j] = sigmoidf_(m0 * scale[0] + base[j]) + hc_eps;
        if (!HEAD) {
            const float m1 = s_mix[hc + j] * r;
            if (mix_out) mix_out[(size_t) t * nm + hc + j] = m1;
            post[(size_t) t * hc + j] = sigmoidf_(m1 * scale[1] + base[hc + j]) * mag + hc_eps;
        }
    }
    __syncthreads();
    float vals[kPer], ss = 0.0f, pre[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) pre[j] = j < hc ? s_pre[j] : 0.0f;
#pragma unroll
    for (int q = 0; q < kPer; ++q) {
        float v = 0.0f;
#pragma unroll
        for (int j = 0; j < 8; ++j) v = fmaf(pre[j], xa[q][j], v);
        vals[q] = v;
        ss += v * v;
    }
    float r = 1.0f;
    if (nw) {
        ss = block_sum(ss);
        r = 1.0f / sqrtf(ss / (float) E + neps);
    }
#pragma unroll
    for (int q = 0; q < kPer; ++q) {
        const int d = threadIdx.x + q * blockDim.x;
        if (d < E) {   // (E a multiple of 32 with q8: a warp's lanes together, 32 values in a row)
            const float o = nw ? vals[q] * r * nwv[q] : vals[q];
            cur[(size_t) t * E + d] = o;
            if (q8.q != nullptr) q8_put(o, (size_t) t * E + d, q8);
        }
    }
}
template <bool HEAD>
__global__ void __launch_bounds__(512) hc_fin_kernel(const float* __restrict__ x, int hc, int E,
                                                     const float* __restrict__ part, const float* __restrict__ scale,
                                                     const float* __restrict__ base, float eps, float hc_eps, float mag,
                                                     float* __restrict__ cur, float* __restrict__ post,
                                                     float* __restrict__ mix_out, const float* __restrict__ nw,
                                                     float neps, const Q8Out q8) {
    hc_fin_body<HEAD, 8>(blockIdx.x, x, hc, E, part, scale, base, eps, hc_eps, mag, cur, post, mix_out, nw, neps, q8);
}
// hc_fin over more of the GPU (HY4_HC_SPLIT, on by default): a token's 512-thread block was one SM's work, 4 blocks for
// a 4-token window.  Pass a: grid (4, T) of 4 warps, warp w of the 16 doing hc_fin's warp w - its thread's values,
// d = 32 w + lane + 512 q, their squares summed in hc_fin's order and warp_sum'd - the mixes made again in each block
// (the same products); the un-normed values to cur, each warp's sum to wsum.  Pass b: the 16 sums warp_sum'd as
// block_sum's second step (lane l the l-th warp's, 0 past them), then the row normed and rounded to int8 as hc_fin's
// end.  The same products and sums in the same order: the same bits.
#if defined(MAYA_HIP_WAVE64) && defined(__gfx90a__)
constexpr int kFinSplitW = 1;   // CDNA2: 16 blocks/row fills CUs at decode's small T (bit-identical per-warp sums)
#else
constexpr int kFinSplitW = 4;   // (warps a block of pass a)
#endif
__global__ void __launch_bounds__(128) hc_fin_a_kernel(const float* __restrict__ x, int hc, int E,
                                                       const float* __restrict__ part, const float* __restrict__ scale,
                                                       const float* __restrict__ base, float eps, float hc_eps,
                                                       float mag, float* __restrict__ cur, float* __restrict__ post,
                                                       float* __restrict__ mix_out, float* __restrict__ wsum) {
    constexpr int kPer = 8, kBd = 512;
    const int t = blockIdx.y, w = blockIdx.x * kFinSplitW + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    const int vt = w * 32 + lane;   // (hc_fin's thread)
    __shared__ float s_mix[kMaxM + 1], s_pre[8];
    __shared__ float s_part[kHcBlocks * (kMaxM + 1)];
    __shared__ float sh[kFinSplitW][kMaxM + 1];
    (void) sh;
    const int nm = 2 * hc, HE = hc * E;
    const float* xt = x + (size_t) t * HE;
    float xa[kPer][8];
#pragma unroll
    for (int q = 0; q < kPer; ++q) {
        const int d = vt + q * kBd;
#pragma unroll
        for (int j = 0; j < 8; ++j) xa[q][j] = d < E && j < hc ? xt[(size_t) j * E + d] : 0.0f;
    }
    constexpr int kNp = kHcBlocks * (kMaxM + 1);
    for (int i = threadIdx.x; i < kNp; i += blockDim.x) s_part[i] = maya::kernels::ld_l2(part + (size_t) t * kNp + i);
    __syncthreads();
    if ((int) threadIdx.x <= kMaxM) {
        float v = 0.0f;
        for (int b = 0; b < kHcBlocks; ++b) v += s_part[b * (kMaxM + 1) + threadIdx.x];
        s_mix[threadIdx.x] = v;
    }
    __syncthreads();
    if ((int) threadIdx.x < hc) {
        const int j = threadIdx.x;
        const float r = 1.0f / sqrtf(s_mix[kMaxM] / (float) HE + eps);
        const float m0 = s_mix[j] * r;
        s_pre[j] = sigmoidf_(m0 * scale[0] + base[j]) + hc_eps;
        if (blockIdx.x == 0) {
            if (mix_out) mix_out[(size_t) t * nm + j] = m0;
            const float m1 = s_mix[hc + j] * r;
            if (mix_out) mix_out[(size_t) t * nm + hc + j] = m1;
            post[(size_t) t * hc + j] = sigmoidf_(m1 * scale[1] + base[hc + j]) * mag + hc_eps;
        }
    }
    __syncthreads();
    float ss = 0.0f, pre[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) pre[j] = j < hc ? s_pre[j] : 0.0f;
#pragma unroll
    for (int q = 0; q < kPer; ++q) {
        float v = 0.0f;
#pragma unroll
        for (int j = 0; j < 8; ++j) v = fmaf(pre[j], xa[q][j], v);
        ss += v * v;
        const int d = vt + q * kBd;
        if (d < E) cur[(size_t) t * E + d] = v;
    }
    ss = warp_sum(ss);
    if (lane == 0) wsum[(size_t) t * 16 + w] = ss;
}
// Full-wave (64-thread) hc_fin_a4 with 16 blocks kept on 16 CUs: lanes 0..31 compute the exact same
// logical warp w = blockIdx.x and wsum/cur bits, while all 64 threads vector-load part via L2-fresh
// float4 loads; s_pre computed in 4 threads directly from LDS (2 barriers instead of 3). Bit-exact.
template <int NQ>
__global__ void __launch_bounds__(64) hc_fin_a4_fast_kernel(const float* __restrict__ x, int E,
                                                           const float* __restrict__ part, const float* __restrict__ scale,
                                                           const float* __restrict__ base, float eps, float hc_eps,
                                                           float mag, float* __restrict__ cur, float* __restrict__ post,
                                                           float* __restrict__ mix_out, float* __restrict__ wsum) {
    constexpr int kPer = NQ, kBd = 512, HC = 4;
    const int t = blockIdx.y, w = blockIdx.x, lane = threadIdx.x & 31, tid = threadIdx.x;
    const int vt = w * 32 + lane;
    __shared__ __align__(16) float s_pre[HC];
    __shared__ __align__(16) float s_part[kHcBlocks * (kMaxM + 1)];
    const int HE = HC * E;
    const float* xt = x + (size_t) t * HE;
    float xa[kPer][HC];
    if (tid < 32) {
#pragma unroll
        for (int q = 0; q < kPer; ++q) {
            const int d = vt + q * kBd;
#pragma unroll
            for (int j = 0; j < HC; ++j) xa[q][j] = d < E ? xt[(size_t) j * E + d] : 0.0f;
        }
    }
    constexpr int kNp = kHcBlocks * (kMaxM + 1);   // 408 (multiple of 4; row offset 408 floats = 16B multiple)
    for (int i = (int) tid; i < kNp / 4; i += blockDim.x)
        ((float4*) s_part)[i] = maya::kernels::ld_fresh_v((const float4*) (part + (size_t) t * kNp) + i);
    __syncthreads();
    if (tid < HC) {
        const int j = tid;
        float s16 = 0.0f;
        for (int b = 0; b < kHcBlocks; ++b) s16 += s_part[b * (kMaxM + 1) + kMaxM];
        float vj = 0.0f, vj1 = 0.0f;
        for (int b = 0; b < kHcBlocks; ++b) {
            vj += s_part[b * (kMaxM + 1) + j];
            vj1 += s_part[b * (kMaxM + 1) + HC + j];
        }
        const float r = 1.0f / sqrtf(s16 / (float) HE + eps);
        const float m0 = vj * r;
        s_pre[j] = sigmoidf_(m0 * scale[0] + base[j]) + hc_eps;
        if (blockIdx.x == 0) {
            if (mix_out) mix_out[(size_t) t * (2 * HC) + j] = m0;
            const float m1 = vj1 * r;
            if (mix_out) mix_out[(size_t) t * (2 * HC) + HC + j] = m1;
            post[(size_t) t * HC + j] = sigmoidf_(m1 * scale[1] + base[HC + j]) * mag + hc_eps;
        }
    }
    __syncthreads();
    float ss = 0.0f;
    if (tid < 32) {
        float pre[HC];
#pragma unroll
        for (int j = 0; j < HC; ++j) pre[j] = s_pre[j];
#pragma unroll
        for (int q = 0; q < kPer; ++q) {
            float v = 0.0f;
#pragma unroll
            for (int j = 0; j < HC; ++j) v = fmaf(pre[j], xa[q][j], v);
            ss += v * v;
            const int d = vt + q * kBd;
            if (d < E) cur[(size_t) t * E + d] = v;
        }
    }
    ss = warp_sum(ss);
    if (tid < 32 && lane == 0) wsum[(size_t) t * 16 + w] = ss;
}
// HC=4 specialization of hc_fin_a_kernel: Hy4's hyper-connection count (the four inactive channels of the generic
// kernel cost registers and predicated FMAs; this is the same arithmetic and reduction order for hc == 4).
template <int NQ>
__global__ void __launch_bounds__(128) hc_fin_a4_kernel(const float* __restrict__ x, int E,
                                                       const float* __restrict__ part, const float* __restrict__ scale,
                                                       const float* __restrict__ base, float eps, float hc_eps,
                                                       float mag, float* __restrict__ cur, float* __restrict__ post,
                                                       float* __restrict__ mix_out, float* __restrict__ wsum) {
    constexpr int kPer = NQ, kBd = 512, HC = 4;
    const int t = blockIdx.y, w = blockIdx.x * kFinSplitW + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    const int vt = w * 32 + lane;
    __shared__ float s_mix[kMaxM + 1], s_pre[HC];
    __shared__ float s_part[kHcBlocks * (kMaxM + 1)];
    const int HE = HC * E;
    const float* xt = x + (size_t) t * HE;
    float xa[kPer][HC];
#pragma unroll
    for (int q = 0; q < kPer; ++q) {
        const int d = vt + q * kBd;
#pragma unroll
        for (int j = 0; j < HC; ++j) xa[q][j] = d < E ? xt[(size_t) j * E + d] : 0.0f;
    }
    constexpr int kNp = kHcBlocks * (kMaxM + 1);
    for (int i = threadIdx.x; i < kNp; i += blockDim.x) s_part[i] = maya::kernels::ld_l2(part + (size_t) t * kNp + i);
    __syncthreads();
    if ((int) threadIdx.x <= kMaxM) {
        float v = 0.0f;
        for (int b = 0; b < kHcBlocks; ++b) v += s_part[b * (kMaxM + 1) + threadIdx.x];
        s_mix[threadIdx.x] = v;
    }
    __syncthreads();
    if ((int) threadIdx.x < HC) {
        const int j = threadIdx.x;
        const float r = 1.0f / sqrtf(s_mix[kMaxM] / (float) HE + eps);
        const float m0 = s_mix[j] * r;
        s_pre[j] = sigmoidf_(m0 * scale[0] + base[j]) + hc_eps;
        if (blockIdx.x == 0) {
            if (mix_out) mix_out[(size_t) t * (2 * HC) + j] = m0;
            const float m1 = s_mix[HC + j] * r;
            if (mix_out) mix_out[(size_t) t * (2 * HC) + HC + j] = m1;
            post[(size_t) t * HC + j] = sigmoidf_(m1 * scale[1] + base[HC + j]) * mag + hc_eps;
        }
    }
    __syncthreads();
    float ss = 0.0f, pre[HC];
#pragma unroll
    for (int j = 0; j < HC; ++j) pre[j] = s_pre[j];
#pragma unroll
    for (int q = 0; q < kPer; ++q) {
        float v = 0.0f;
#pragma unroll
        for (int j = 0; j < HC; ++j) v = fmaf(pre[j], xa[q][j], v);
        ss += v * v;
        const int d = vt + q * kBd;
        if (d < E) cur[(size_t) t * E + d] = v;
    }
    ss = warp_sum(ss);
    if (lane == 0) wsum[(size_t) t * 16 + w] = ss;
}
__global__ void __launch_bounds__(256) hc_fin_b_kernel(float* __restrict__ cur, int E, const float* __restrict__ wsum,
                                                       const float* __restrict__ nw, float neps, const Q8Out q8) {
    const int t = blockIdx.y, lane = threadIdx.x & 31;
    float r = lane < 16 ? wsum[(size_t) t * 16 + lane] : 0.0f;
    r = warp_sum(r);
    r = 1.0f / sqrtf(r / (float) E + neps);
    const int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d < E) {   // (E a multiple of 32 with q8: a warp's lanes together)
        const float o = cur[(size_t) t * E + d] * r * nw[d];
        cur[(size_t) t * E + d] = o;
        if (q8.q != nullptr) q8_put(o, (size_t) t * E + d, q8);
    }
}
// ... in one launch: the slices' blocks as hc_part, the last of a token's to finish its hc_fin (a counter a token)
__global__ void __launch_bounds__(256) hc_pre1_kernel(const float* __restrict__ x, int T, int hc, int E,
                                                      const float* __restrict__ fn, float* __restrict__ part,
                                                      unsigned* __restrict__ cnt, const float* __restrict__ scale,
                                                      const float* __restrict__ base, float eps, float hc_eps, float mag,
                                                      float* __restrict__ cur, float* __restrict__ post,
                                                      float* __restrict__ mix_out, const float* __restrict__ nw,
                                                      float neps) {
    __shared__ bool last;
    for (int t = (int) blockIdx.y; t < T; t += (int) gridDim.y) {
        hc_part_body<false>(t, blockIdx.x, x, hc * E, 2 * hc, fn, part);
        __threadfence();
        __syncthreads();
        if (threadIdx.x == 0) last = atomicAdd(&cnt[t], 1u) == (unsigned) kHcBlocks - 1;
        __syncthreads();
        if (last) {
            __threadfence();
            hc_fin_body<false, 12>(t, x, hc, E, part, scale, base, eps, hc_eps, mag, cur, post, mix_out, nw, neps, Q8Out{});
            if (threadIdx.x == 0) cnt[t] = 0u;
        }
        if (t + (int) gridDim.y < T) __syncthreads();
    }
}
// hc_pre1's counters (a token's, back to 0 after each launch), a zeroed buffer a device, grown as needed
unsigned* hc_cnt_buf(int T) {
    int dev = 0;
    cudaGetDevice(&dev);
    static std::mutex mu;
    static std::map<int, std::pair<unsigned*, size_t>> bufs;
    std::lock_guard<std::mutex> lk(mu);
    auto& b = bufs[dev];
    if (b.second < (size_t) T) {
        if (b.first) cudaFree(b.first);
        b.first = nullptr;
        b.second = 0;
        const size_t n = std::max<size_t>((size_t) T, 1024);
        if (cudaMalloc(&b.first, n * sizeof(unsigned)) != cudaSuccess || cudaMemset(b.first, 0, n * sizeof(unsigned)) != cudaSuccess)
            return nullptr;
        b.second = n;
    }
    return b.first;
}
// hc_part's sums (kHcBlocks x (kMaxM + 1) floats a token), a buffer a device, grown as needed
float* hc_part_buf(int T) {
    int dev = 0;
    cudaGetDevice(&dev);
    static std::mutex mu;
    static std::map<int, std::pair<float*, size_t>> bufs;
    std::lock_guard<std::mutex> lk(mu);
    auto& b = bufs[dev];
    const size_t need = (size_t) T * kHcBlocks * (kMaxM + 1);
    if (b.second < need) {
        if (b.first) cudaFree(b.first);
        b.first = nullptr;
        b.second = 0;
        if (cudaMalloc(&b.first, need * sizeof(float)) != cudaSuccess) return nullptr;
        b.second = need;
    }
    return b.first;
}
// hc_fin_a's warp sums (16 floats a token), a buffer a device, grown as needed
float* hc_wsum_buf(int T) {
    int dev = 0;
    cudaGetDevice(&dev);
    static std::mutex mu;
    static std::map<int, std::pair<float*, size_t>> bufs;
    std::lock_guard<std::mutex> lk(mu);
    auto& b = bufs[dev];
    const size_t need = (size_t) 16 * std::max(T, 1024);
    if (b.second < need) {
        if (b.first) cudaFree(b.first);
        b.first = nullptr;
        b.second = 0;
        if (cudaMalloc(&b.first, need * sizeof(float)) != cudaSuccess) return nullptr;
        b.second = need;
    }
    return b.first;
}
// grid (kPostBlocks, T): every block the RMS of y's row (12 KB from L2), then its slice: x[s] += y r w post[s]
// (yo: the normed y written there too - the debug read-outs)
constexpr int kPostBlocks = 12;
__global__ void __launch_bounds__(256) hc_post_norm_kernel(float* __restrict__ x, int T, int hc, int E,
                                                           const float* __restrict__ y, const float* __restrict__ post,
                                                           const float* __restrict__ w, float eps,
                                                           float* __restrict__ yo) {
    const int b = blockIdx.x;
    const int per_one = (E + kPostBlocks - 1) / kPostBlocks, d_one = b * per_one + (int) threadIdx.x;
    const bool one = per_one <= (int) blockDim.x;
    const int d0 = b * per_one, d1 = min(E, d0 + per_one);
    const bool in_one = one && d_one < d1;
    const float w_one = in_one ? w[d_one] : 0.0f;
    for (int t = (int) blockIdx.y; t < T; t += (int) gridDim.y) {
        const float* yt = y + (size_t) t * E;
        const float y_one = in_one ? yt[d_one] : 0.0f;
        float xs_one[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) xs_one[j] = in_one && j < hc ? x[((size_t) t * hc + j) * E + d_one] : 0.0f;
        float ss = 0.0f;
        if (E <= 4 * 4 * (int) blockDim.x) {   // (a thread's up to 4 loads in flight together, summed in the same order)
            float4 yv[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int d = ((int) threadIdx.x + j * (int) blockDim.x) * 4;
                yv[j] = d < E ? *(const float4*) (yt + d) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            }
#pragma unroll
            for (int j = 0; j < 4; ++j)
                if (((int) threadIdx.x + j * (int) blockDim.x) * 4 < E) {
                    const float4 v = yv[j];
                    ss += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
                }
        } else {
            for (int d = threadIdx.x * 4; d < E; d += blockDim.x * 4) {
                const float4 v = *(const float4*) (yt + d);
                ss += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
            }
        }
        ss = block_sum(ss);
        const float r = 1.0f / sqrtf(ss / (float) E + eps);
        float* xt = x + (size_t) t * hc * E;
        float pw[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) pw[j] = j < hc ? post[(size_t) t * hc + j] : 0.0f;
        if (one) {   // (the slice's one value a thread: its loads were asked for before the sum)
            if (d_one < d1) {
                const float v = y_one * r * w_one;
                if (yo) yo[(size_t) t * E + d_one] = v;
#pragma unroll
                for (int j = 0; j < 8; ++j)
                    if (j < hc) xt[(size_t) j * E + d_one] = xs_one[j] + v * pw[j];
            }
        } else {
            for (int d = d0 + (int) threadIdx.x; d < d1; d += blockDim.x) {
                const float v = yt[d] * r * w[d];
                if (yo) yo[(size_t) t * E + d] = v;
#pragma unroll
                for (int j = 0; j < 8; ++j)
                    if (j < hc) xt[(size_t) j * E + d] += v * pw[j];
            }
        }
        if (t + (int) gridDim.y < T) __syncthreads();
    }
}
// Fused hc_post_norm + next hc_pre's partial sums (grid (kPostBlocks=12, T), writing slots 0..11 of part and zeroing
// slots 12..23 so hc_fin_a/hc_fin reduce over all kHcBlocks=24 unchanged). Eliminates 1 kernel launch + full residual
// DRAM read per sublayer transition.
template <bool BYEL>
__global__ void __launch_bounds__(256) hc_post_norm_part_kernel(float* __restrict__ x, int T, int hc, int E,
                                                                const float* __restrict__ y,
                                                                const float* __restrict__ post,
                                                                const float* __restrict__ w, float eps,
                                                                const float* __restrict__ fn,
                                                                float* __restrict__ part) {
    __shared__ float sh[8][kMaxM + 1];
    const int b = blockIdx.x, nm = 2 * hc, HE = hc * E;
    const int per_one = (E + kPostBlocks - 1) / kPostBlocks, d_one = b * per_one + (int) threadIdx.x;
    const bool one = per_one <= (int) blockDim.x;
    const int d0 = b * per_one, d1 = min(E, d0 + per_one);
    const bool in_one = one && d_one < d1;
    const float w_one = in_one ? w[d_one] : 0.0f;
    for (int t = (int) blockIdx.y; t < T; t += (int) gridDim.y) {
        const float* yt = y + (size_t) t * E;
        const float y_one = in_one ? yt[d_one] : 0.0f;
        float xs_one[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) xs_one[j] = in_one && j < hc ? x[((size_t) t * hc + j) * E + d_one] : 0.0f;
        float ss = 0.0f;
        if (E <= 4 * 4 * (int) blockDim.x) {
            float4 yv[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int d = ((int) threadIdx.x + j * (int) blockDim.x) * 4;
                yv[j] = d < E ? *(const float4*) (yt + d) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            }
#pragma unroll
            for (int j = 0; j < 4; ++j)
                if (((int) threadIdx.x + j * (int) blockDim.x) * 4 < E) {
                    const float4 v = yv[j];
                    ss += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
                }
        } else {
            for (int d = threadIdx.x * 4; d < E; d += blockDim.x * 4) {
                const float4 v = *(const float4*) (yt + d);
                ss += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
            }
        }
        ss = block_sum(ss);
        const float r = 1.0f / sqrtf(ss / (float) E + eps);
        float* xt = x + (size_t) t * HE;
        float pw[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) pw[j] = j < hc ? post[(size_t) t * hc + j] : 0.0f;
        float acc[kMaxM + 1];
#pragma unroll
        for (int m = 0; m <= kMaxM; ++m) acc[m] = 0.0f;
        auto accum = [&](int idx, float nx) {
            acc[kMaxM] = fmaf(nx, nx, acc[kMaxM]);
            if constexpr (BYEL) {
                const float4* f4 = (const float4*) (fn + (size_t) idx * nm);
#pragma unroll
                for (int m = 0; m < kMaxM; m += 4)
                    if (m < nm) {
                        const float4 wv = f4[m / 4];
                        acc[m] = fmaf(wv.x, nx, acc[m]);
                        acc[m + 1] = fmaf(wv.y, nx, acc[m + 1]);
                        acc[m + 2] = fmaf(wv.z, nx, acc[m + 2]);
                        acc[m + 3] = fmaf(wv.w, nx, acc[m + 3]);
                    }
            } else {
#pragma unroll
                for (int m = 0; m < kMaxM; ++m)
                    if (m < nm) acc[m] = fmaf(fn[(size_t) m * HE + idx], nx, acc[m]);
            }
        };
        if (one) {
            if (d_one < d1) {
                const float v = y_one * r * w_one;
#pragma unroll
                for (int j = 0; j < 8; ++j)
                    if (j < hc) {
                        const int idx = j * E + d_one;
                        const float nx = xs_one[j] + v * pw[j];
                        xt[idx] = nx;
                        accum(idx, nx);
                    }
            }
        } else {
            for (int d = d0 + (int) threadIdx.x; d < d1; d += blockDim.x) {
                const float v = yt[d] * r * w[d];
#pragma unroll
                for (int j = 0; j < 8; ++j)
                    if (j < hc) {
                        const int idx = j * E + d;
                        const float nx = xt[idx] + v * pw[j];
                        xt[idx] = nx;
                        accum(idx, nx);
                    }
            }
        }
        const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
#pragma unroll
        for (int m = 0; m <= kMaxM; ++m) {
            const float v = m < nm || m == kMaxM ? warp_sum(acc[m]) : 0.0f;
            if (lane == 0) sh[warp][m] = v;
        }
        __syncthreads();
        if ((int) threadIdx.x <= kMaxM) {
            float v = 0.0f;
            for (int q = 0; q < 8; ++q) v += sh[q][threadIdx.x];
            part[((size_t) t * kHcBlocks + b) * (kMaxM + 1) + threadIdx.x] = v;
            if (b + kPostBlocks < kHcBlocks)
                part[((size_t) t * kHcBlocks + b + kPostBlocks) * (kMaxM + 1) + threadIdx.x] = 0.0f;
        }
        if (t + (int) gridDim.y < T) __syncthreads();
    }
}
// HC=4 specialization of hc_post_norm_part_kernel (same products, sums and store order for hc == 4).
template <bool BYEL>
__global__ void __launch_bounds__(256) hc_post_norm_part4_kernel(float* __restrict__ x, int T, int E,
                                                                 const float* __restrict__ y,
                                                                 const float* __restrict__ post,
                                                                 const float* __restrict__ w, float eps,
                                                                 const float* __restrict__ fn,
                                                                 float* __restrict__ part) {
    constexpr int HC = 4, NM = 2 * HC;
    __shared__ float sh[8][kMaxM + 1];
    const int b = blockIdx.x, HE = HC * E;
    const int per_one = (E + kPostBlocks - 1) / kPostBlocks, d_one = b * per_one + (int) threadIdx.x;
    const bool one = per_one <= (int) blockDim.x;
    const int d0 = b * per_one, d1 = min(E, d0 + per_one);
    const bool in_one = one && d_one < d1;
    const float w_one = in_one ? w[d_one] : 0.0f;
    for (int t = (int) blockIdx.y; t < T; t += (int) gridDim.y) {
        const float* yt = y + (size_t) t * E;
        const float y_one = in_one ? yt[d_one] : 0.0f;
        float xs_one[HC];
#pragma unroll
        for (int j = 0; j < HC; ++j) xs_one[j] = in_one ? x[((size_t) t * HC + j) * E + d_one] : 0.0f;
        float ss = 0.0f;
        if (E <= 4 * 4 * (int) blockDim.x) {
            float4 yv[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int d = ((int) threadIdx.x + j * (int) blockDim.x) * 4;
                yv[j] = d < E ? *(const float4*) (yt + d) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            }
#pragma unroll
            for (int j = 0; j < 4; ++j)
                if (((int) threadIdx.x + j * (int) blockDim.x) * 4 < E) {
                    const float4 v = yv[j];
                    ss += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
                }
        } else {
            for (int d = threadIdx.x * 4; d < E; d += blockDim.x * 4) {
                const float4 v = *(const float4*) (yt + d);
                ss += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
            }
        }
        ss = block_sum(ss);
        const float r = 1.0f / sqrtf(ss / (float) E + eps);
        float* xt = x + (size_t) t * HE;
        float pw[HC];
#pragma unroll
        for (int j = 0; j < HC; ++j) pw[j] = post[(size_t) t * HC + j];
        float acc[NM + 1];
#pragma unroll
        for (int m = 0; m <= NM; ++m) acc[m] = 0.0f;
        auto accum = [&](int idx, float nx) {
            acc[NM] = fmaf(nx, nx, acc[NM]);
            if constexpr (BYEL) {
                const float4* f4 = (const float4*) (fn + (size_t) idx * NM);
#pragma unroll
                for (int m = 0; m < NM; m += 4) {
                    const float4 wv = f4[m / 4];
                    acc[m] = fmaf(wv.x, nx, acc[m]);
                    acc[m + 1] = fmaf(wv.y, nx, acc[m + 1]);
                    acc[m + 2] = fmaf(wv.z, nx, acc[m + 2]);
                    acc[m + 3] = fmaf(wv.w, nx, acc[m + 3]);
                }
            } else {
#pragma unroll
                for (int m = 0; m < NM; ++m) acc[m] = fmaf(fn[(size_t) m * HE + idx], nx, acc[m]);
            }
        };
        if (one) {
            if (d_one < d1) {
                const float v = y_one * r * w_one;
#pragma unroll
                for (int j = 0; j < HC; ++j) {
                    const int idx = j * E + d_one;
                    const float nx = xs_one[j] + v * pw[j];
                    xt[idx] = nx;
                    accum(idx, nx);
                }
            }
        } else {
            for (int d = d0 + (int) threadIdx.x; d < d1; d += blockDim.x) {
                const float v = yt[d] * r * w[d];
#pragma unroll
                for (int j = 0; j < HC; ++j) {
                    const int idx = j * E + d;
                    const float nx = xt[idx] + v * pw[j];
                    xt[idx] = nx;
                    accum(idx, nx);
                }
            }
        }
        const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
#pragma unroll
        for (int m = 0; m < NM; ++m) {
            const float v = warp_sum(acc[m]);
            if (lane == 0) sh[warp][m] = v;
        }
        {
            const float v = warp_sum(acc[NM]);
            if (lane == 0) sh[warp][kMaxM] = v;
        }
#pragma unroll
        for (int m = NM; m < kMaxM; ++m)
            if (lane == 0) sh[warp][m] = 0.0f;
        __syncthreads();
        if ((int) threadIdx.x <= kMaxM) {
            float v = 0.0f;
            for (int q = 0; q < 8; ++q) v += sh[q][threadIdx.x];
            part[((size_t) t * kHcBlocks + b) * (kMaxM + 1) + threadIdx.x] = v;
            if (b + kPostBlocks < kHcBlocks)
                part[((size_t) t * kHcBlocks + b + kPostBlocks) * (kMaxM + 1) + threadIdx.x] = 0.0f;
        }
        if (t + (int) gridDim.y < T) __syncthreads();
    }
}
__device__ __forceinline__ float4 bf16x4_to_f32(uint2 u) {
    return make_float4(__uint_as_float((u.x & 0xffffu) << 16), __uint_as_float(u.x & 0xffff0000u),
                       __uint_as_float((u.y & 0xffffu) << 16), __uint_as_float(u.y & 0xffff0000u));
}
__device__ __forceinline__ uint2 f32_to_bf16x4(float4 v) {
    auto cvt = [](float f) -> uint16_t {
        uint32_t u = __float_as_uint(f);
        u += 0x7fffu + ((u >> 16) & 1u);
        return (uint16_t) (u >> 16);
    };
    return make_uint2((uint32_t) cvt(v.x) | ((uint32_t) cvt(v.y) << 16),
                      (uint32_t) cvt(v.z) | ((uint32_t) cvt(v.w) << 16));
}
// 1-block-per-token prompt HC kernels (T >= 32, E % 4 == 0, E <= 4096): eliminate 12x redundant y reads,
// 24x partial buffer writes, and second DRAM read of x when fusing hc_post_norm + next hc_pre.
template <bool BYEL, int MAX_Q, bool XBF16>
__global__ void __launch_bounds__(256)
hc_post_pre_prompt_kernel(void* __restrict__ x_raw, int E, const float* __restrict__ y, const float* __restrict__ y_add,
                          const float* __restrict__ post_prev, const float* __restrict__ w_post, float eps,
                          const float* __restrict__ fn, const float* __restrict__ scale, const float* __restrict__ base,
                          float hc_eps, float mag, float* __restrict__ cur, float* __restrict__ post_next,
                          const float* __restrict__ nw, float neps, uint16_t* __restrict__ cur_f16 = nullptr,
                          int ldc16 = 0) {
    __shared__ float sh[8][9];
    __shared__ float s_mix[9], s_pre[4];
    const int t = blockIdx.x, tid = threadIdx.x, wp = tid >> 5, lane = tid & 31;
    const int HE = 4 * E;
    const float* yt = y + (size_t) t * E;
    const float* yat = y_add ? (y_add + (size_t) t * E) : nullptr;
    float* xt32 = XBF16 ? nullptr : ((float*) x_raw + (size_t) t * HE);
    uint16_t* xt16 = XBF16 ? ((uint16_t*) x_raw + (size_t) t * HE) : nullptr;
    float pw[4];
#pragma unroll
    for (int s = 0; s < 4; ++s) pw[s] = post_prev[(size_t) t * 4 + s];

    float4 yv[MAX_Q];
    float ss_y = 0.0f;
#pragma unroll
    for (int q = 0; q < MAX_Q; ++q) {
        const int d = (q * 256 + tid) * 4;
        if (d < E) {
            float4 v = *(const float4*) (yt + d);
            if (yat) {
                const float4 va = *(const float4*) (yat + d);
                v.x += va.x;
                v.y += va.y;
                v.z += va.z;
                v.w += va.w;
            }
            yv[q] = v;
            ss_y += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
        } else {
            yv[q] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
    }
    ss_y = block_sum(ss_y);
    const float ry = 1.0f / sqrtf(ss_y / (float) E + eps);
#pragma unroll
    for (int q = 0; q < MAX_Q; ++q) {
        const int d = (q * 256 + tid) * 4;
        if (d < E) {
            const float4 wv = *(const float4*) (w_post + d);
            yv[q].x = yv[q].x * ry * wv.x;
            yv[q].y = yv[q].y * ry * wv.y;
            yv[q].z = yv[q].z * ry * wv.z;
            yv[q].w = yv[q].w * ry * wv.w;
        }
    }

    float4 xr[4][MAX_Q];
    float acc[9] = {};
#pragma unroll
    for (int s = 0; s < 4; ++s) {
#pragma unroll
        for (int q = 0; q < MAX_Q; ++q) {
            const int d = (q * 256 + tid) * 4;
            if (d < E) {
                const int idx = s * E + d;
                float4 xv = XBF16 ? bf16x4_to_f32(*(const uint2*) (xt16 + idx)) : *(const float4*) (xt32 + idx);
                xv.x = fmaf(yv[q].x, pw[s], xv.x);
                xv.y = fmaf(yv[q].y, pw[s], xv.y);
                xv.z = fmaf(yv[q].z, pw[s], xv.z);
                xv.w = fmaf(yv[q].w, pw[s], xv.w);
                if constexpr (XBF16) *(uint2*) (xt16 + idx) = f32_to_bf16x4(xv);
                else *(float4*) (xt32 + idx) = xv;
                xr[s][q] = xv;
                acc[8] += xv.x * xv.x + xv.y * xv.y + xv.z * xv.z + xv.w * xv.w;
                if constexpr (BYEL) {
                    const float vals[4] = {xv.x, xv.y, xv.z, xv.w};
#pragma unroll
                    for (int c = 0; c < 4; ++c) {
                        const float4* f4 = (const float4*) (fn + (size_t) (idx + c) * 8);
                        const float4 w0 = f4[0], w1 = f4[1];
                        const float vv = vals[c];
                        acc[0] = fmaf(w0.x, vv, acc[0]);
                        acc[1] = fmaf(w0.y, vv, acc[1]);
                        acc[2] = fmaf(w0.z, vv, acc[2]);
                        acc[3] = fmaf(w0.w, vv, acc[3]);
                        acc[4] = fmaf(w1.x, vv, acc[4]);
                        acc[5] = fmaf(w1.y, vv, acc[5]);
                        acc[6] = fmaf(w1.z, vv, acc[6]);
                        acc[7] = fmaf(w1.w, vv, acc[7]);
                    }
                } else {
#pragma unroll
                    for (int m = 0; m < 8; ++m) {
                        const float4 fw = *(const float4*) (fn + (size_t) m * HE + idx);
                        acc[m] += fw.x * xv.x + fw.y * xv.y + fw.z * xv.z + fw.w * xv.w;
                    }
                }
            } else {
                xr[s][q] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            }
        }
    }
#pragma unroll
    for (int m = 0; m < 9; ++m) {
        const float v = warp_sum(acc[m]);
        if (lane == 0) sh[wp][m] = v;
    }
    __syncthreads();
    if (tid < 9) {
        float v = 0.0f;
#pragma unroll
        for (int q = 0; q < 8; ++q) v += sh[q][tid];
        s_mix[tid] = v;
    }
    __syncthreads();
    if (tid < 4) {
        const float rx = 1.0f / sqrtf(s_mix[8] / (float) HE + eps);
        const float m0 = s_mix[tid] * rx;
        const float m1 = s_mix[4 + tid] * rx;
        s_pre[tid] = sigmoidf_(m0 * scale[0] + base[tid]) + hc_eps;
        post_next[(size_t) t * 4 + tid] = sigmoidf_(m1 * scale[1] + base[4 + tid]) * mag + hc_eps;
    }
    __syncthreads();
    const float p0 = s_pre[0], p1 = s_pre[1], p2 = s_pre[2], p3 = s_pre[3];
    float4 cv[MAX_Q];
    float ss_c = 0.0f;
#pragma unroll
    for (int q = 0; q < MAX_Q; ++q) {
        const int d = (q * 256 + tid) * 4;
        if (d < E) {
            float4 v;
            v.x = fmaf(p3, xr[3][q].x, fmaf(p2, xr[2][q].x, fmaf(p1, xr[1][q].x, p0 * xr[0][q].x)));
            v.y = fmaf(p3, xr[3][q].y, fmaf(p2, xr[2][q].y, fmaf(p1, xr[1][q].y, p0 * xr[0][q].y)));
            v.z = fmaf(p3, xr[3][q].z, fmaf(p2, xr[2][q].z, fmaf(p1, xr[1][q].z, p0 * xr[0][q].z)));
            v.w = fmaf(p3, xr[3][q].w, fmaf(p2, xr[2][q].w, fmaf(p1, xr[1][q].w, p0 * xr[0][q].w)));
            cv[q] = v;
            ss_c += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
        }
    }
    float rc = 1.0f;
    if (nw) {
        ss_c = block_sum(ss_c);
        rc = 1.0f / sqrtf(ss_c / (float) E + neps);
    }
#pragma unroll
    for (int q = 0; q < MAX_Q; ++q) {
        const int d = (q * 256 + tid) * 4;
        if (d < E) {
            float4 v = cv[q];
            if (nw) {
                const float4 nwv = *(const float4*) (nw + d);
                v.x *= rc * nwv.x;
                v.y *= rc * nwv.y;
                v.z *= rc * nwv.z;
                v.w *= rc * nwv.w;
            }
            if (cur != nullptr) *(float4*) (cur + (size_t) t * E + d) = v;
            if (cur_f16 != nullptr) {
                const __half2 h0 = __floats2half2_rn(v.x, v.y);
                const __half2 h1 = __floats2half2_rn(v.z, v.w);
                *(uint2*) (cur_f16 + (size_t) t * (size_t) ldc16 + d) =
                    make_uint2(*(const uint32_t*) &h0, *(const uint32_t*) &h1);
            }
        }
    }
}
// Fast SM zeroing helpers (avoid cudaMemsetAsync contending with concurrent Copy-Engine ce_ring!)
__global__ void __launch_bounds__(32) zero_f32_scalar_kernel(float* __restrict__ p) { *p = 0.0f; }
__global__ void __launch_bounds__(256) zero_f32_vec4_kernel(float4* __restrict__ p, size_t n4) {
    for (size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x; i < n4; i += (size_t) gridDim.x * blockDim.x)
        p[i] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
}
static inline void sm_zero_f32_scalar(float* p, cudaStream_t s) { zero_f32_scalar_kernel<<<1, 1, 0, s>>>(p); }
static inline void sm_zero_f32_buf(float* p, size_t n, cudaStream_t s) {
    if ((n & 3) == 0 && (((uintptr_t) p) & 15) == 0) {
        const size_t n4 = n >> 2;
        zero_f32_vec4_kernel<<<(unsigned) std::min<size_t>(512, (n4 + 255) / 256), 256, 0, s>>>((float4*) p, n4);
    } else {
        cudaMemsetAsync(p, 0, n * sizeof(float), s);
    }
}
// 2-tokens-per-block fused HC post + pre kernel using BF16 fn16 ([4*E][8]) with dynamic SMEM-cached x16
// (48 KB SMEM -> ZERO Pass-2 DRAM reads of x16 AND ZERO register spills! Y_BF16 halves y + y_add DRAM traffic!)
template <int MAX_Q, bool Y_BF16>
__global__ void __launch_bounds__(256)
hc_post_pre_prompt_bf16_fn16_2tok_smem_kernel(uint16_t* __restrict__ x16, int T, int E, const void* __restrict__ y_raw,
                                              const void* __restrict__ y_add_raw, const float* __restrict__ post_prev,
                                              const float* __restrict__ w_post, float eps,
                                              const uint16_t* __restrict__ fn16, const float* __restrict__ scale,
                                              const float* __restrict__ base, float hc_eps, float mag,
                                              float* __restrict__ cur, float* __restrict__ post_next,
                                              const float* __restrict__ nw, float neps, float* __restrict__ amax_out,
                                              uint16_t* __restrict__ cur_16, bool cur_as_f16) {
    extern __shared__ uint2 s_x[];   // [2][4][MAX_Q][256] uint2 (48 KB for MAX_Q=3)
    __shared__ float sh_w[8][2][9];
    __shared__ float s_ry[2], s_rc;
    __shared__ float s_pre[2][4];
    const int t0 = (int) blockIdx.x * 2;
    const int nt = min(2, T - t0);
    const int tid = threadIdx.x, wp = tid >> 5, lane = tid & 31;
    const int HE = 4 * E;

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

    // Pass 0: RMS of y (+ y_add) for nt tokens (y hits L2 on Pass 1 -> lower register pressure, 0 spills!)
    float ss_y[2] = {};
#pragma unroll
    for (int q = 0; q < MAX_Q; ++q) {
        const int d = (q * 256 + tid) * 4;
        if (d < E) {
#pragma unroll
            for (int b = 0; b < 2; ++b) {
                if (b < nt) {
                    float4 v = Y_BF16 ? bf16x4_to_f32(*(const uint2*) ((const uint16_t*) y_raw + (size_t) (t0 + b) * E + d))
                                      : *(const float4*) ((const float*) y_raw + (size_t) (t0 + b) * E + d);
                    if (y_add_raw) {
                        const float4 va =
                            Y_BF16 ? bf16x4_to_f32(*(const uint2*) ((const uint16_t*) y_add_raw + (size_t) (t0 + b) * E + d))
                                   : *(const float4*) ((const float*) y_add_raw + (size_t) (t0 + b) * E + d);
                        v.x += va.x; v.y += va.y; v.z += va.z; v.w += va.w;
                    }
                    ss_y[b] += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
                }
            }
        }
    }
#pragma unroll
    for (int b = 0; b < 2; ++b) {
        const float v = warp_sum(ss_y[b]);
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

    // Pass 1: update x16, store updated x16 to DRAM AND cache BF16 uint2 in dynamic SMEM (0 spills, 0 Pass-2 DRAM!)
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
                    float4 v = Y_BF16 ? bf16x4_to_f32(*(const uint2*) ((const uint16_t*) y_raw + (size_t) (t0 + b) * E + d))
                                      : *(const float4*) ((const float*) y_raw + (size_t) (t0 + b) * E + d);
                    if (y_add_raw) {
                        const float4 va =
                            Y_BF16 ? bf16x4_to_f32(*(const uint2*) ((const uint16_t*) y_add_raw + (size_t) (t0 + b) * E + d))
                                   : *(const float4*) ((const float*) y_add_raw + (size_t) (t0 + b) * E + d);
                        v.x += va.x; v.y += va.y; v.z += va.z; v.w += va.w;
                    }
                    const float sc = ry[b];
                    yv[b] = make_float4(v.x * sc * wv.x, v.y * sc * wv.y, v.z * sc * wv.z, v.w * sc * wv.w);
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
                const float4 w0a = bf16x4_to_f32(make_uint2(f0.x, f0.y)), w0b = bf16x4_to_f32(make_uint2(f0.z, f0.w));
                const float4 w1a = bf16x4_to_f32(make_uint2(f1.x, f1.y)), w1b = bf16x4_to_f32(make_uint2(f1.z, f1.w));
                const float4 w2a = bf16x4_to_f32(make_uint2(f2.x, f2.y)), w2b = bf16x4_to_f32(make_uint2(f2.z, f2.w));
                const float4 w3a = bf16x4_to_f32(make_uint2(f3.x, f3.y)), w3b = bf16x4_to_f32(make_uint2(f3.z, f3.w));
#pragma unroll
                for (int b = 0; b < 2; ++b) {
                    if (b < nt) {
                        uint2* xp = (uint2*) (x16 + (size_t) (t0 + b) * HE + idx);
                        float4 xv = bf16x4_to_f32(*xp);
                        const float p = pw[b][s];
                        xv.x = fmaf(yv[b].x, p, xv.x);
                        xv.y = fmaf(yv[b].y, p, xv.y);
                        xv.z = fmaf(yv[b].z, p, xv.z);
                        xv.w = fmaf(yv[b].w, p, xv.w);
                        const uint2 xb = f32_to_bf16x4(xv);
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
            const float v = warp_sum(acc[b][m]);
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
            s_pre[b][s] = sigmoidf_(m0 * scale[0] + base[s]) + hc_eps;
            post_next[(size_t) (t0 + b) * 4 + s] = sigmoidf_(m1 * scale[1] + base[4 + s]) * mag + hc_eps;
        }
    }
    __syncthreads();

    // Pass 2: mix streams directly from SMEM-cached BF16 s_x (ZERO DRAM reads of x16!)
    float am_cur = 0.0f;
    for (int b = 0; b < nt; ++b) {
        const float p0 = s_pre[b][0], p1 = s_pre[b][1], p2 = s_pre[b][2], p3 = s_pre[b][3];
        float4 cv[MAX_Q];
        float ss_c = 0.0f;
#pragma unroll
        for (int q = 0; q < MAX_Q; ++q) {
            const int d = (q * 256 + tid) * 4;
            if (d < E) {
                const float4 x0 = bf16x4_to_f32(s_x[((b * 4 + 0) * MAX_Q + q) * 256 + tid]);
                const float4 x1 = bf16x4_to_f32(s_x[((b * 4 + 1) * MAX_Q + q) * 256 + tid]);
                const float4 x2 = bf16x4_to_f32(s_x[((b * 4 + 2) * MAX_Q + q) * 256 + tid]);
                const float4 x3 = bf16x4_to_f32(s_x[((b * 4 + 3) * MAX_Q + q) * 256 + tid]);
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
            ss_c = warp_sum(ss_c);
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
                if (cur) *(float4*) (cur + (size_t) (t0 + b) * E + d) = v;
                if (cur_16) {
                    if (cur_as_f16) {
                        const __half2 h0 = __floats2half2_rn(v.x, v.y), h1 = __floats2half2_rn(v.z, v.w);
                        *(uint2*) (cur_16 + (size_t) (t0 + b) * E + d) =
                            make_uint2(*(const uint32_t*) &h0, *(const uint32_t*) &h1);
                    } else {
                        *(uint2*) (cur_16 + (size_t) (t0 + b) * E + d) = f32_to_bf16x4(v);
                    }
                }
                if (amax_out)
                    am_cur = fmaxf(am_cur, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
            }
        }
    }
    if (amax_out) {
        am_cur = warp_max(am_cur);
        if (lane == 0) sh_w[wp][0][0] = am_cur;
        __syncthreads();
        if (tid == 0) {
            float a = sh_w[0][0][0];
#pragma unroll
            for (int w = 1; w < 8; ++w) a = fmaxf(a, sh_w[w][0][0]);
            atomicMax((int*) amax_out, __float_as_int(a));
        }
    }
}
// 4-tokens-per-block fused HC post + pre kernel using BF16 fn16 ([4*E][8]) -> 8x less L2 traffic on fn!
template <int MAX_Q>
__global__ void __launch_bounds__(256)
hc_post_pre_prompt_bf16_fn16_4tok_kernel(uint16_t* __restrict__ x16, int T, int E, const float* __restrict__ y,
                                         const float* __restrict__ y_add, const float* __restrict__ post_prev,
                                         const float* __restrict__ w_post, float eps, const uint16_t* __restrict__ fn16,
                                         const float* __restrict__ scale, const float* __restrict__ base, float hc_eps,
                                         float mag, float* __restrict__ cur, float* __restrict__ post_next,
                                         const float* __restrict__ nw, float neps, float* __restrict__ amax_out) {
    __shared__ float sh_w[8][4][9];
    __shared__ float s_ry[4];
    __shared__ float s_pre[4][4];
    const int t0 = (int) blockIdx.x * 4;
    const int nt = min(4, T - t0);
    const int tid = threadIdx.x, wp = tid >> 5, lane = tid & 31;
    const int HE = 4 * E;

    float pw[4][4];
#pragma unroll
    for (int b = 0; b < 4; ++b) {
        if (b < nt) {
            const float4 p4 = *(const float4*) (post_prev + (size_t) (t0 + b) * 4);
            pw[b][0] = p4.x; pw[b][1] = p4.y; pw[b][2] = p4.z; pw[b][3] = p4.w;
        } else {
            pw[b][0] = pw[b][1] = pw[b][2] = pw[b][3] = 0.0f;
        }
    }

    // Pass 0: RMS of y (+ y_add) for all nt tokens
    float ss_y[4] = {};
#pragma unroll
    for (int q = 0; q < MAX_Q; ++q) {
        const int d = (q * 256 + tid) * 4;
        if (d < E) {
#pragma unroll
            for (int b = 0; b < 4; ++b) {
                if (b < nt) {
                    float4 v = *(const float4*) (y + (size_t) (t0 + b) * E + d);
                    if (y_add) {
                        const float4 va = *(const float4*) (y_add + (size_t) (t0 + b) * E + d);
                        v.x += va.x; v.y += va.y; v.z += va.z; v.w += va.w;
                    }
                    ss_y[b] += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
                }
            }
        }
    }
#pragma unroll
    for (int b = 0; b < 4; ++b) {
        const float v = warp_sum(ss_y[b]);
        if (lane == 0) sh_w[wp][b][0] = v;
    }
    __syncthreads();
    if (tid < 4) {
        float s = 0.0f;
#pragma unroll
        for (int w = 0; w < 8; ++w) s += sh_w[w][tid][0];
        s_ry[tid] = 1.0f / sqrtf(s / (float) E + eps);
    }
    __syncthreads();
    const float ry[4] = {s_ry[0], s_ry[1], s_ry[2], s_ry[3]};

    // Pass 1: outer loop over q, load each BF16 fn16 row (uint4 = 8 weights!) ONCE and reuse across all 4 tokens!
    float acc[4][9];
#pragma unroll
    for (int b = 0; b < 4; ++b)
#pragma unroll
        for (int m = 0; m < 9; ++m) acc[b][m] = 0.0f;

#pragma unroll
    for (int q = 0; q < MAX_Q; ++q) {
        const int d = (q * 256 + tid) * 4;
        if (d < E) {
            const float4 wv = *(const float4*) (w_post + d);
            float4 yv[4];
#pragma unroll
            for (int b = 0; b < 4; ++b) {
                if (b < nt) {
                    float4 v = *(const float4*) (y + (size_t) (t0 + b) * E + d);
                    if (y_add) {
                        const float4 va = *(const float4*) (y_add + (size_t) (t0 + b) * E + d);
                        v.x += va.x; v.y += va.y; v.z += va.z; v.w += va.w;
                    }
                    const float sc = ry[b];
                    yv[b] = make_float4(v.x * sc * wv.x, v.y * sc * wv.y, v.z * sc * wv.z, v.w * sc * wv.w);
                } else {
                    yv[b] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                }
            }
#pragma unroll
            for (int s = 0; s < 4; ++s) {
                const int idx = s * E + d;
                // Load 4 rows x 8 BF16 weights ONCE for all 4 tokens (4 x uint4 = 64 B)!
                const uint4 f0 = *(const uint4*) (fn16 + (size_t) (idx + 0) * 8);
                const uint4 f1 = *(const uint4*) (fn16 + (size_t) (idx + 1) * 8);
                const uint4 f2 = *(const uint4*) (fn16 + (size_t) (idx + 2) * 8);
                const uint4 f3 = *(const uint4*) (fn16 + (size_t) (idx + 3) * 8);
                const float4 w0a = bf16x4_to_f32(make_uint2(f0.x, f0.y)), w0b = bf16x4_to_f32(make_uint2(f0.z, f0.w));
                const float4 w1a = bf16x4_to_f32(make_uint2(f1.x, f1.y)), w1b = bf16x4_to_f32(make_uint2(f1.z, f1.w));
                const float4 w2a = bf16x4_to_f32(make_uint2(f2.x, f2.y)), w2b = bf16x4_to_f32(make_uint2(f2.z, f2.w));
                const float4 w3a = bf16x4_to_f32(make_uint2(f3.x, f3.y)), w3b = bf16x4_to_f32(make_uint2(f3.z, f3.w));
#pragma unroll
                for (int b = 0; b < 4; ++b) {
                    if (b < nt) {
                        uint2* xp = (uint2*) (x16 + (size_t) (t0 + b) * HE + idx);
                        float4 xv = bf16x4_to_f32(*xp);
                        const float p = pw[b][s];
                        xv.x = fmaf(yv[b].x, p, xv.x);
                        xv.y = fmaf(yv[b].y, p, xv.y);
                        xv.z = fmaf(yv[b].z, p, xv.z);
                        xv.w = fmaf(yv[b].w, p, xv.w);
                        *xp = f32_to_bf16x4(xv);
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

    // Reduce acc[0..3][0..8] across block
#pragma unroll
    for (int b = 0; b < 4; ++b)
#pragma unroll
        for (int m = 0; m < 9; ++m) {
            const float v = warp_sum(acc[b][m]);
            if (lane == 0) sh_w[wp][b][m] = v;
        }
    __syncthreads();
    if (tid < 36) {
        const int b = tid / 9, m = tid % 9;
        float s = 0.0f;
#pragma unroll
        for (int w = 0; w < 8; ++w) s += sh_w[w][b][m];
        sh_w[0][b][m] = s;
    }
    __syncthreads();
    if (tid < 16) {
        const int b = tid >> 2, s = tid & 3;
        if (b < nt) {
            const float rx = 1.0f / sqrtf(sh_w[0][b][8] / (float) HE + eps);
            const float m0 = sh_w[0][b][s] * rx;
            const float m1 = sh_w[0][b][4 + s] * rx;
            s_pre[b][s] = sigmoidf_(m0 * scale[0] + base[s]) + hc_eps;
            post_next[(size_t) (t0 + b) * 4 + s] = sigmoidf_(m1 * scale[1] + base[4 + s]) * mag + hc_eps;
        }
    }
    __syncthreads();

    // Pass 2: mix streams from L1/L2-hot updated x16 and write (optionally RMSNorm'd) cur
    float am_cur = 0.0f;
    for (int b = 0; b < nt; ++b) {
        const float p0 = s_pre[b][0], p1 = s_pre[b][1], p2 = s_pre[b][2], p3 = s_pre[b][3];
        const uint16_t* xb = x16 + (size_t) (t0 + b) * HE;
        float4 cv[MAX_Q];
        float ss_c = 0.0f;
#pragma unroll
        for (int q = 0; q < MAX_Q; ++q) {
            const int d = (q * 256 + tid) * 4;
            if (d < E) {
                const float4 x0 = bf16x4_to_f32(*(const uint2*) (xb + 0 * E + d));
                const float4 x1 = bf16x4_to_f32(*(const uint2*) (xb + 1 * E + d));
                const float4 x2 = bf16x4_to_f32(*(const uint2*) (xb + 2 * E + d));
                const float4 x3 = bf16x4_to_f32(*(const uint2*) (xb + 3 * E + d));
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
            ss_c = block_sum(ss_c);
            rc = 1.0f / sqrtf(ss_c / (float) E + neps);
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
                if (cur) *(float4*) (cur + (size_t) (t0 + b) * E + d) = v;
                if (amax_out)
                    am_cur = fmaxf(am_cur, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
            }
        }
    }
    if (amax_out) {
        am_cur = warp_max(am_cur);
        if (lane == 0) sh_w[wp][0][0] = am_cur;
        __syncthreads();
        if (tid == 0) {
            float a = sh_w[0][0][0];
#pragma unroll
            for (int w = 1; w < 8; ++w) a = fmaxf(a, sh_w[w][0][0]);
            atomicMax((int*) amax_out, __float_as_int(a));
        }
    }
}

template <bool BYEL, int MAX_Q, bool XBF16>
__global__ void __launch_bounds__(256)
hc_pre_prompt_kernel(const void* __restrict__ x_raw, int E, const float* __restrict__ fn, const float* __restrict__ scale,
                     const float* __restrict__ base, float eps, float hc_eps, float mag, float* __restrict__ cur,
                     float* __restrict__ post, const float* __restrict__ nw, float neps) {
    __shared__ float sh[8][9];
    __shared__ float s_mix[9], s_pre[4];
    const int t = blockIdx.x, tid = threadIdx.x, wp = tid >> 5, lane = tid & 31;
    const int HE = 4 * E;
    const float* xt32 = XBF16 ? nullptr : ((const float*) x_raw + (size_t) t * HE);
    const uint16_t* xt16 = XBF16 ? ((const uint16_t*) x_raw + (size_t) t * HE) : nullptr;
    float4 xr[4][MAX_Q];
    float acc[9] = {};
#pragma unroll
    for (int s = 0; s < 4; ++s) {
#pragma unroll
        for (int q = 0; q < MAX_Q; ++q) {
            const int d = (q * 256 + tid) * 4;
            if (d < E) {
                const int idx = s * E + d;
                const float4 xv = XBF16 ? bf16x4_to_f32(*(const uint2*) (xt16 + idx)) : *(const float4*) (xt32 + idx);
                xr[s][q] = xv;
                acc[8] += xv.x * xv.x + xv.y * xv.y + xv.z * xv.z + xv.w * xv.w;
                if constexpr (BYEL) {
                    const float vals[4] = {xv.x, xv.y, xv.z, xv.w};
#pragma unroll
                    for (int c = 0; c < 4; ++c) {
                        const float4* f4 = (const float4*) (fn + (size_t) (idx + c) * 8);
                        const float4 w0 = f4[0], w1 = f4[1];
                        const float vv = vals[c];
                        acc[0] = fmaf(w0.x, vv, acc[0]);
                        acc[1] = fmaf(w0.y, vv, acc[1]);
                        acc[2] = fmaf(w0.z, vv, acc[2]);
                        acc[3] = fmaf(w0.w, vv, acc[3]);
                        acc[4] = fmaf(w1.x, vv, acc[4]);
                        acc[5] = fmaf(w1.y, vv, acc[5]);
                        acc[6] = fmaf(w1.z, vv, acc[6]);
                        acc[7] = fmaf(w1.w, vv, acc[7]);
                    }
                } else {
#pragma unroll
                    for (int m = 0; m < 8; ++m) {
                        const float4 fw = *(const float4*) (fn + (size_t) m * HE + idx);
                        acc[m] += fw.x * xv.x + fw.y * xv.y + fw.z * xv.z + fw.w * xv.w;
                    }
                }
            } else {
                xr[s][q] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            }
        }
    }
#pragma unroll
    for (int m = 0; m < 9; ++m) {
        const float v = warp_sum(acc[m]);
        if (lane == 0) sh[wp][m] = v;
    }
    __syncthreads();
    if (tid < 9) {
        float v = 0.0f;
#pragma unroll
        for (int q = 0; q < 8; ++q) v += sh[q][tid];
        s_mix[tid] = v;
    }
    __syncthreads();
    if (tid < 4) {
        const float rx = 1.0f / sqrtf(s_mix[8] / (float) HE + eps);
        const float m0 = s_mix[tid] * rx;
        const float m1 = s_mix[4 + tid] * rx;
        s_pre[tid] = sigmoidf_(m0 * scale[0] + base[tid]) + hc_eps;
        post[(size_t) t * 4 + tid] = sigmoidf_(m1 * scale[1] + base[4 + tid]) * mag + hc_eps;
    }
    __syncthreads();
    const float p0 = s_pre[0], p1 = s_pre[1], p2 = s_pre[2], p3 = s_pre[3];
    float4 cv[MAX_Q];
    float ss_c = 0.0f;
#pragma unroll
    for (int q = 0; q < MAX_Q; ++q) {
        const int d = (q * 256 + tid) * 4;
        if (d < E) {
            float4 v;
            v.x = fmaf(p3, xr[3][q].x, fmaf(p2, xr[2][q].x, fmaf(p1, xr[1][q].x, p0 * xr[0][q].x)));
            v.y = fmaf(p3, xr[3][q].y, fmaf(p2, xr[2][q].y, fmaf(p1, xr[1][q].y, p0 * xr[0][q].y)));
            v.z = fmaf(p3, xr[3][q].z, fmaf(p2, xr[2][q].z, fmaf(p1, xr[1][q].z, p0 * xr[0][q].z)));
            v.w = fmaf(p3, xr[3][q].w, fmaf(p2, xr[2][q].w, fmaf(p1, xr[1][q].w, p0 * xr[0][q].w)));
            cv[q] = v;
            ss_c += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
        }
    }
    float rc = 1.0f;
    if (nw) {
        ss_c = block_sum(ss_c);
        rc = 1.0f / sqrtf(ss_c / (float) E + neps);
    }
#pragma unroll
    for (int q = 0; q < MAX_Q; ++q) {
        const int d = (q * 256 + tid) * 4;
        if (d < E) {
            float4 v = cv[q];
            if (nw) {
                const float4 nwv = *(const float4*) (nw + d);
                v.x *= rc * nwv.x;
                v.y *= rc * nwv.y;
                v.z *= rc * nwv.z;
                v.w *= rc * nwv.w;
            }
            *(float4*) (cur + (size_t) t * E + d) = v;
        }
    }
}
template <bool XBF16, bool Y_BF16 = false>
__global__ void __launch_bounds__(256)
hc_post_norm_prompt_kernel(void* __restrict__ x_raw, int hc, int E, const void* __restrict__ y_raw,
                           const void* __restrict__ y_add_raw, const float* __restrict__ post,
                           const float* __restrict__ w, float eps) {
    const int t = blockIdx.x, tid = threadIdx.x;
    float* xt32 = XBF16 ? nullptr : ((float*) x_raw + (size_t) t * hc * E);
    uint16_t* xt16 = XBF16 ? ((uint16_t*) x_raw + (size_t) t * hc * E) : nullptr;
    float pw[8];
#pragma unroll
    for (int s = 0; s < 8; ++s) pw[s] = s < hc ? post[(size_t) t * hc + s] : 0.0f;
    float4 yv[4];
    float ss = 0.0f;
#pragma unroll
    for (int q = 0; q < 4; ++q) {
        const int d = (q * 256 + tid) * 4;
        if (d < E) {
            float4 v = Y_BF16 ? bf16x4_to_f32(*(const uint2*) ((const uint16_t*) y_raw + (size_t) t * E + d))
                              : *(const float4*) ((const float*) y_raw + (size_t) t * E + d);
            if (y_add_raw) {
                const float4 va =
                    Y_BF16 ? bf16x4_to_f32(*(const uint2*) ((const uint16_t*) y_add_raw + (size_t) t * E + d))
                           : *(const float4*) ((const float*) y_add_raw + (size_t) t * E + d);
                v.x += va.x;
                v.y += va.y;
                v.z += va.z;
                v.w += va.w;
            }
            yv[q] = v;
            ss += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
        } else {
            yv[q] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
    }
    ss = block_sum(ss);
    const float r = 1.0f / sqrtf(ss / (float) E + eps);
#pragma unroll
    for (int q = 0; q < 4; ++q) {
        const int d = (q * 256 + tid) * 4;
        if (d < E) {
            const float4 wv = *(const float4*) (w + d);
            const float4 vy = make_float4(yv[q].x * r * wv.x, yv[q].y * r * wv.y, yv[q].z * r * wv.z,
                                          yv[q].w * r * wv.w);
            for (int s = 0; s < hc; ++s) {
                const int idx = s * E + d;
                float4 xv = XBF16 ? bf16x4_to_f32(*(const uint2*) (xt16 + idx)) : *(const float4*) (xt32 + idx);
                xv.x = fmaf(vy.x, pw[s], xv.x);
                xv.y = fmaf(vy.y, pw[s], xv.y);
                xv.z = fmaf(vy.z, pw[s], xv.z);
                xv.w = fmaf(vy.w, pw[s], xv.w);
                if constexpr (XBF16) *(uint2*) (xt16 + idx) = f32_to_bf16x4(xv);
                else *(float4*) (xt32 + idx) = xv;
            }
        }
    }
}
__global__ void hc_post_kernel(float* __restrict__ x, int hc, int E, const float* __restrict__ y,
                               const float* __restrict__ post, size_t total) {
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    const size_t t = i / ((size_t) hc * E), s = (i / E) % hc, d = i % E;
    x[i] += y[t * E + d] * post[t * hc + s];
}

// ---------------------------------------------------------------- RoPE (NORM: consecutive pairs)
__device__ __forceinline__ void rope_pair(float& a, float& b, float pos, int i, int n_rot, float base) {
    const float theta_scale = powf(base, -2.0f / (float) n_rot);
    const float theta = pos * powf(theta_scale, (float) i);
    const float c = cosf(theta), s = sinf(theta);
    const float x0 = a, x1 = b;
    a = x0 * c - x1 * s;
    b = x0 * s + x1 * c;
}
__global__ void rope_kernel(float* __restrict__ x, int T, int nh, size_t ld, size_t ldt, int off, int n_rot,
                            const int* __restrict__ pos, float base) {
    const int half = n_rot / 2;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;   // (head, pair)
    if (i >= nh * half) return;
    const int h = i / half, p = i % half;
    for (int t = (int) blockIdx.y; t < T; t += (int) gridDim.y) {
        float* v = x + (size_t) t * ldt + (size_t) h * ld + off + 2 * p;
        rope_pair(v[0], v[1], (float) pos[t], p, n_rot, base);
    }
}
__global__ void rope_copy_f16_kernel(const float* __restrict__ q, int T, int nh, size_t ld, int off, int n_rot,
                                     const int* __restrict__ pos, float base, uint16_t* __restrict__ qcat16,
                                     size_t ldq, int kl) {
    const int half = n_rot / 2;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= nh * half) return;
    const int h = i / half, p = i % half;
    for (int t = (int) blockIdx.y; t < T; t += (int) gridDim.y) {
        const size_t r = (size_t) t * nh + (size_t) h;
        const float* v = q + r * ld + off + 2 * p;
        float a = v[0], b = v[1];
        rope_pair(a, b, (float) pos[t], p, n_rot, base);
        const __half2 h2 = __floats2half2_rn(a, b);
        *(uint32_t*) (qcat16 + r * ldq + kl + 2 * p) = *(const uint32_t*) &h2;
    }
}

// A window's queries in one launch (a block a (head, token), a thread a value of the head's k = nope + n_rot): the
// rotated part rotated in place as rope_kernel does and copied to qcat's rotated columns (copy_cols), the first nope
// values' int8 rows for k_b (q8_heads' layout: row h T + t) - three launches' work, each value's arithmetic the same
__global__ void __launch_bounds__(256) rope_q8_copy_kernel(float* __restrict__ q, int T, int k, int nope, int n_rot,
                                                           const int* __restrict__ pos, float base,
                                                           float* __restrict__ qcat, size_t ldq, int kl, const Q8Out q8) {
    const int h = blockIdx.x, c = threadIdx.x;
    for (int t = (int) blockIdx.y; t < T; t += (int) gridDim.y) {
        const size_t r = (size_t) t * gridDim.x + h;
        float* v = q + r * k;
        if (c < nope) {   // (nope a multiple of 32: a warp's lanes together)
            q8_put(v[c], ((size_t) h * T + t) * nope + c, q8);
        } else if (c < nope + n_rot && ((c - nope) & 1) == 0) {
            rope_pair(v[c], v[c + 1], (float) pos[t], (c - nope) >> 1, n_rot, base);
            float* d = qcat + r * ldq + kl + (c - nope);
            d[0] = v[c];
            d[1] = v[c + 1];
        }
    }
}

// ---------------------------------------------------------------- the latent cache
// KV streaming: the row just written (words 32-bit words) into the host's row of its position as well, and the slot's
// tag
// (KV spill: the newest tier's slot p % hres, its last position's hidx dropped where it still names the slot)
__device__ __forceinline__ void kv_mirror(const void* row, uint32_t* host, int words, int* tag, int slot, int p,
                                          int* htag, int* hidx, int hres) {
    __syncthreads();
    const size_t hs = hidx ? (size_t) (p % hres) : (size_t) p;
    if (host) {
        uint32_t* host_row = host + hs * (size_t) words;
        const uint32_t* src = (const uint32_t*) row;
        if ((words & 3) == 0 && (((uintptr_t) host_row | (uintptr_t) src) & 15u) == 0) {
            const int w4 = words >> 2;
            uint4* hd4 = (uint4*) host_row;
            const uint4* s4 = (const uint4*) src;
            for (int i = threadIdx.x; i < w4; i += blockDim.x) hd4[i] = s4[i];
        } else {
            for (int i = threadIdx.x; i < words; i += blockDim.x) host_row[i] = src[i];
        }
    }
    if (threadIdx.x == 0) {
        tag[slot] = p;
        if (hidx) {
            const int old = htag[hs];
            if (old >= 0 && old != p && hidx[old] == (int) hs) hidx[old] = -1;
            htag[hs] = p;
            hidx[p] = (int) hs;
        }
    }
}
// a reader's row of position p: the VRAM ring's where its tag is p, else the host's
// (KV spill: the host's row of p in slot hidx[p] - kv_need put it there before the read)
__device__ __forceinline__ size_t kv_src(int p, int ring, const int* tag, const int* hidx, bool& host) {
    const int r = ring > 0 ? p % ring : p;
    host = tag != nullptr && tag[r] != p;
    return host ? (size_t) (hidx ? max(hidx[p], 0) : p) : (size_t) r;
}
template <bool BATCH = false, typename B = NoBatch>
__global__ void kv_store_kernel(const float* __restrict__ kv, int kv_lora, int n_rot, const float* __restrict__ w,
                                float eps, const int* __restrict__ pos, float base, __half* __restrict__ cache,
                                int ring, int* __restrict__ tag, uint32_t* __restrict__ host, int* htag, int* hidx,
                                int hres, B caches = {}) {
    const int t = blockIdx.x, row = kv_lora + n_rot;
    if constexpr (BATCH) cache = (__half*) caches.p[t];
    const float* x = kv + (size_t) t * row;
    const int p = pos[t];
    const int slot = ring > 0 ? p % ring : p;
    __half* dst = cache + (size_t) slot * row;
    float ss = 0.0f;
    for (int i = threadIdx.x; i < kv_lora; i += blockDim.x) ss += x[i] * x[i];
    ss = block_sum(ss);
    const float r = 1.0f / sqrtf(ss / (float) kv_lora + eps);
    for (int i = threadIdx.x; i < kv_lora; i += blockDim.x) dst[i] = __float2half_rn(x[i] * r * w[i]);
    for (int i = threadIdx.x; i < n_rot / 2; i += blockDim.x) {
        float a = x[kv_lora + 2 * i], b = x[kv_lora + 2 * i + 1];
        rope_pair(a, b, (float) p, i, n_rot, base);
        dst[kv_lora + 2 * i] = __float2half_rn(a);
        dst[kv_lora + 2 * i + 1] = __float2half_rn(b);
    }
    if (tag) kv_mirror(dst, host, row / 2, tag, slot, p, htag, hidx, hres);
}

// ... in Q8_0 rows (kv_q8_row_bytes): the row's values staged in shared memory, then each block of 32 of the latent by
// a warp - its largest magnitude / 127 the F16 scale, every value rounded to an int8 of it (ggml's Q8_0 rounding; the
// values the F16 kernel stores, before their F16 rounding); the rotated part as F16 after the scales
template <bool BATCH = false, typename B = NoBatch>
__global__ void kv_store_q8_kernel(const float* __restrict__ kv, int kv_lora, int n_rot, const float* __restrict__ w,
                                   float eps, const int* __restrict__ pos, float base, uint8_t* __restrict__ cache,
                                   int ring, int rb, int* __restrict__ tag, uint32_t* __restrict__ host,
                                   int* htag, int* hidx, int hres, B caches = {}) {
    __shared__ float v[1024];
    const int t = blockIdx.x, row = kv_lora + n_rot;
    if constexpr (BATCH) cache = (uint8_t*) caches.p[t];
    const float* x = kv + (size_t) t * row;
    const int p = pos[t];
    const int slot = ring > 0 ? p % ring : p;
    uint8_t* dst = cache + (size_t) slot * rb;
    float ss = 0.0f;
    for (int i = threadIdx.x; i < kv_lora; i += blockDim.x) ss += x[i] * x[i];
    ss = block_sum(ss);
    const float r = 1.0f / sqrtf(ss / (float) kv_lora + eps);
    for (int i = threadIdx.x; i < kv_lora; i += blockDim.x) v[i] = x[i] * r * w[i];
    for (int i = threadIdx.x; i < n_rot / 2; i += blockDim.x) {
        float a = x[kv_lora + 2 * i], b = x[kv_lora + 2 * i + 1];
        rope_pair(a, b, (float) p, i, n_rot, base);
        v[kv_lora + 2 * i] = a;
        v[kv_lora + 2 * i + 1] = b;
    }
    __syncthreads();
    const int wp = threadIdx.x >> 5, lane = threadIdx.x & 31, nw = blockDim.x >> 5;
    __half* sc = (__half*) (dst + kv_lora);
    __half* rp = sc + kv_lora / 32;
    for (int i = threadIdx.x; i < n_rot; i += blockDim.x) rp[i] = __float2half_rn(v[kv_lora + i]);
    for (int b = wp; b < kv_lora / 32; b += nw) {
        const float x0 = v[32 * b + lane];
        float am = fabsf(x0);
        for (int o = 16; o > 0; o >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, o));
        const __half dh = __float2half_rn(am / 127.0f);
        const float d = __half2float(dh);
        const int q = d > 0.0f ? max(-127, min(127, __float2int_rn(x0 / d))) : 0;
        dst[32 * b + lane] = (uint8_t) (int8_t) q;
        if (lane == 0) sc[b] = dh;
    }
    for (int i = kv_lora + kv_lora / 16 + 2 * n_rot + threadIdx.x; i < rb; i += blockDim.x) dst[i] = 0;   // (its pad)
    if (tag) kv_mirror(dst, host, rb / 4, tag, slot, p, htag, hidx, hres);
}

// 4-bit: nvfp4 / rq4 latent rows.  The r*w prefix and the rope tail are exactly kv_store_q8_kernel's;
// after them the latent is H256-rotated and quantized, k_pe is written as plain F16.  FMT=2 nvfp4,
// FMT=3 rq4.  A row is 400B (256 code + 16 scale / 2 scale + pad + 128 k_pe), 16B aligned.
template <int FMT, bool BATCH = false, typename B = NoBatch>
__global__ void kv_store_4bit_kernel(const float* __restrict__ kv, int kv_lora, int n_rot,
                                    const float* __restrict__ w, float eps, const int* __restrict__ pos,
                                    float base, uint8_t* __restrict__ cache, int ring, int rb,
                                    int* __restrict__ tag, uint32_t* __restrict__ host,
                                    int* htag, int* hidx, int hres, B caches = {}) {
    __shared__ float v[1024];
    const int t = blockIdx.x, row = kv_lora + n_rot;
    if constexpr (BATCH) cache = (uint8_t*) caches.p[t];
    const float* x = kv + (size_t) t * row;
    const int p = pos[t];
    const int slot = ring > 0 ? p % ring : p;
    uint8_t* dst = cache + (size_t) slot * rb;
    float ss = 0.0f;
    for (int i = threadIdx.x; i < kv_lora; i += blockDim.x) ss += x[i] * x[i];
    ss = block_sum(ss);
    const float r = 1.0f / sqrtf(ss / (float) kv_lora + eps);
    for (int i = threadIdx.x; i < kv_lora; i += blockDim.x) v[i] = x[i] * r * w[i];
    for (int i = threadIdx.x; i < n_rot / 2; i += blockDim.x) {
        float a = x[kv_lora + 2 * i], b = x[kv_lora + 2 * i + 1];
        rope_pair(a, b, (float) p, i, n_rot, base);
        v[kv_lora + 2 * i] = a; v[kv_lora + 2 * i + 1] = b;
    }
    __syncthreads();
    h256_rot_block_(v);   // self-inverse; readers apply the same transform to the dequantized values
    const int wp = threadIdx.x >> 5, lane = threadIdx.x & 31, nw = blockDim.x >> 5;
    if constexpr (FMT == 2) {
        // 16 groups of 32 values; one warp a group, its two values per lane packed in a byte
        for (int g = wp; g < kv_lora / 32; g += nw) {
            // (only lanes 0..15 own this group's 16 code bytes; the upper half still joins the
            //  amax reduction with 0, otherwise 32 byte writes per 32-value group overwrite the
            //  next groups' codes and the scale/k_pe tail - the needle then silently goes wrong)
            const float x0 = lane < 16 ? v[32 * g + 2 * lane] : 0.0f;
            const float x1 = lane < 16 ? v[32 * g + 2 * lane + 1] : 0.0f;
            float am = fmaxf(fabsf(x0), fabsf(x1));
            for (int o = 16; o > 0; o >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, o));
            const uint8_t sb = e4m3_enc_(am / 6.0f);
            if (lane == 0) dst[kv_lora / 2 + g] = sb;
            const float d = e4m3_dec_(sb);
            if (lane < 16) {
                const uint8_t q0 = e2m1_enc_(d > 0.0f ? x0 / d : 0.0f);
                const uint8_t q1 = e2m1_enc_(d > 0.0f ? x1 / d : 0.0f);
                dst[16 * g + lane] = (uint8_t) (q0 | (q1 << 4));
            }
        }
    } else {
        float am = 0.0f;
        for (int i = (int) threadIdx.x; i < kv_lora; i += (int) blockDim.x) am = fmaxf(am, fabsf(v[i]));
        am = block_max_(am);
        const uint16_t sb = __half_as_ushort(__float2half_rn(am / 2.30285f));   // bit pattern, NOT a numeric cast
        if (threadIdx.x == 0) *(uint16_t*) (dst + kv_lora / 2) = sb;
        const float d = __half2float(__ushort_as_half(sb));   // (bit reinterpretation, never a numeric cast)
        for (int i = threadIdx.x; i < kv_lora / 2; i += blockDim.x) {
            const uint8_t q0 = rq4_enc_(d > 0.0f ? v[2 * i] / d : 0.0f);
            const uint8_t q1 = rq4_enc_(d > 0.0f ? v[2 * i + 1] / d : 0.0f);
            dst[i] = (uint8_t) (q0 | (q1 << 4));
        }
        for (int i = kv_lora / 2 + 2 + threadIdx.x; i < kv_lora / 2 + 16; i += blockDim.x) dst[i] = 0;
    }
    const int ko = kv_lora / 2 + 16;   // 272: k_pe starts here in both 4-bit formats
    for (int i = threadIdx.x; i < n_rot / 2; i += blockDim.x)
        *(__half2*) (dst + ko + 4 * i) = __floats2half2_rn(v[kv_lora + 2 * i], v[kv_lora + 2 * i + 1]);
    for (int i = ko + 2 * n_rot + threadIdx.x; i < rb; i += blockDim.x) dst[i] = 0;
    if (tag) kv_mirror(dst, host, rb / 4, tag, slot, p, htag, hidx, hres);
}


// ---------------------------------------------------------------- MLA attention over the latent cache
// grid (chunks, ceil(H / 8), T); a warp a head, the chunk's keys in tiles of 32 rows through shared memory.  A row is
// 576 F16 = 288 words; lane l reads the words l + 32 i (bank l: no conflicts): q's dims 2 (l + 32 i) and the next, the
// value's (i < 8) the same.  Partial (m, l, acc[512]) a (t, head, chunk) -> attn_combine.
constexpr int kKC = 128, kKCmin = 32, kTile = 32;   // (a chunk's keys: kKC, or kKCmin for a few tokens - decode)
constexpr int kRowW = 288;   // words a row (kv_lora 512 + rope 64, F16)
// (Q8: the cache's Q8_0 rows of rb bytes - the latent's int8 values, its 16 blocks' F16 scales, the rotated part's F16
// values -, dequantized to F16 as the tile is loaded: the same arithmetic after it)
// HB: the heads a block (a warp each; grid y ceil(H / HB)) - every head's sums the same whichever HB, only the tiles a
// key is read into: 8 (NVIDIA), 32 on AMD (a gathered key read once for 32 heads rather than 4 times: the indexed
// layers' prompt attention past the dense span and the decode steps' attention are bound by those reads on a Radeon)
// 4-bit: FMT = 0 F16 / 1 Q8 / 2 NVFP4 / 3 RQ4.  FMT 0/1 stay the original code path.
// HY4_ATTN_Q8ST: bit-exact Q8 staging (fixed warp row, col = lane + 32*k, no /288 %288) + float2 ws stores (default on on gfx90a, 0 off).
__host__ __device__ static int attn_q8_st_mode() {
#if defined(__HIP_DEVICE_COMPILE__)
    return 1;
#else
    static const int v = [] {
        const char* e = std::getenv("HY4_ATTN_Q8ST");
        return e != nullptr && *e != '\0' ? std::atoi(e) : (cdna2_gpu() ? 1 : 0);
    }();
    return v;
#endif
}

// HY4_ATTN_Q8ST2=1 additionally keeps row indices in registers instead of LDS rows[] (off by default: no extra gain over Q8ST).
__host__ __device__ static int attn_q8_st2_mode() {
#if defined(__HIP_DEVICE_COMPILE__)
    return 0;
#else
    static const int v = [] {
        const char* e = std::getenv("HY4_ATTN_Q8ST2");
        return e != nullptr && *e != '\0' ? std::atoi(e) : 0;
    }();
    return v;
#endif
}
template <int FMT, int HB = 8, bool BATCH = false, typename B = NoBatch>
__global__ void __launch_bounds__(32 * HB) attn_kernel(const float* __restrict__ q, int H, const void* __restrict__ cache_v,
                                                       int ring, const int* __restrict__ keys, int ldk,
                                                       const int* __restrict__ lo, const int* __restrict__ nk, float scale,
                                                       int nchunk, int kc, float* __restrict__ ws, int rb, bool fast4,
                                                       B caches = {}, int q8_st = attn_q8_st_mode(), int q8_st2 = attn_q8_st2_mode()) {
    __shared__ __half2 tile[kTile][kRowW];
    __shared__ int rows[kTile];
    __shared__ float q4[(FMT >= 2) ? 512 : 1];   // (4-bit: legacy block-wide scratch; fast4 path does not use it)
    const int c = blockIdx.x, t = blockIdx.z, w = threadIdx.x >> 5, lane = threadIdx.x & 31;
    if constexpr (BATCH) cache_v = caches.p[t];
    const int h = blockIdx.y * HB + w;
    const int n = nk[t], k0 = c * kc, k1 = min(n, k0 + kc);
    if (k0 >= n) return;
    float qr[18];
    if (h < H) {
        const float* qh = q + ((size_t) t * H + h) * (2 * kRowW);
#pragma unroll
        for (int i = 0; i < 9; ++i) {
            qr[2 * i] = qh[2 * (lane + 32 * i)];
            qr[2 * i + 1] = qh[2 * (lane + 32 * i) + 1];
        }
        if constexpr (FMT >= 2)
            if (fast4) h256_rot_reg16_qr_(qr, lane);
    }
    float m = -INFINITY, l = 0.0f, acc[16];
#pragma unroll
    for (int i = 0; i < 16; ++i) acc[i] = 0.0f;
    for (int kt = k0; kt < k1; kt += kTile) {
        const int nt = min(kTile, k1 - kt);
        const bool reg_rows = (FMT == 1 && q8_st && q8_st2);
        __syncthreads();   // (no warp starts the next tile's staging while another still reads the last)
        if (!reg_rows) {
            if ((int) threadIdx.x < nt) {
                const int p = keys ? keys[(size_t) t * ldk + kt + threadIdx.x] : (lo ? lo[t] : 0) + kt + (int) threadIdx.x;
                rows[threadIdx.x] = ring > 0 ? p % ring : p;
            }
            __syncthreads();
        }
        if constexpr (FMT >= 2) {
            if (fast4) {
                // Warp-per-row dequant into K_rot; Q is rotated once per head and the output is
                // rotated back once per head (see h256_rot_reg16_qr_).
                const uint8_t* base = (const uint8_t*) cache_v;
                const int nwarps = (int) blockDim.x >> 5;
                for (int r = w; r < nt; r += nwarps) {
                    const uint8_t* rp = base + (size_t) rows[r] * rb;
                    __half2* dst = tile[r] + lane * 8;
                    if constexpr (FMT == 2) {
                        __half2 hv[8];
                        kv4_deq_row_reg16_h2_(rp, hv, lane);
#pragma unroll
                        for (int j = 0; j < 8; ++j) dst[j] = hv[j];
                    } else {
                        float v[16];
                        kv4_deq_row_reg16_<FMT>(rp, v, lane);
#pragma unroll
                        for (int j = 0; j < 8; ++j) dst[j] = __floats2half2_rn(v[2 * j], v[2 * j + 1]);
                    }
                    tile[r][256 + lane] = *(const __half2*) (rp + 272 + 4 * lane);
                }
            } else {
                // Legacy: block-wide dequant + inverse H256 one row at a time.
                const uint8_t* base = (const uint8_t*) cache_v;
                for (int r = 0; r < nt; ++r) {
                    __syncthreads();
                    const uint8_t* rp = base + (size_t) rows[r] * rb;
                    kv4_deq_block_<FMT>(rp, q4);
                    h256_rot_block_(q4);
                    for (int i = (int) threadIdx.x; i < 256; i += (int) blockDim.x)
                        tile[r][i] = __floats2half2_rn(q4[2 * i], q4[2 * i + 1]);
                    for (int i = (int) threadIdx.x; i < 32; i += (int) blockDim.x)
                        tile[r][256 + i] = *(const __half2*) (rp + 272 + 4 * i);
                    __syncthreads();
                }
            }
        } else {
            if constexpr (FMT == 1) {
                if (q8_st) {
                    // Bit-exact Q8 staging: lane covers col = lane + 32*k (k<8) and 256+lane (rope), no /288 %288.
                    const int w0 = threadIdx.x >> 5, nw = blockDim.x >> 5;
                    for (int r = w0; r < nt; r += nw) {
                        const int row_s = reg_rows
                            ? [&]() { const int pk = keys ? keys[(size_t) t * ldk + kt + r] : (lo ? lo[t] : 0) + kt + r; return ring > 0 ? pk % ring : pk; }()
                            : rows[r];
                        const uint8_t* rp = (const uint8_t*) cache_v + (size_t) row_s * rb;
#pragma unroll
                        for (int k = 0; k < 8; ++k) {
                            const int col = lane + 32 * k;
                            const char2 qv = *(const char2*) (rp + 2 * col);
                            const float d = __half2float(*(const __half*) (rp + 512 + 2 * ((lane >> 4) + 2 * k)));
                            tile[r][col] = __floats2half2_rn(d * (float) qv.x, d * (float) qv.y);
                        }
                        tile[r][256 + lane] = *(const __half2*) (rp + 544 + 4 * lane);
                    }
                } else {
                    for (int i = threadIdx.x; i < nt * kRowW; i += blockDim.x) {
                        const int r = i / kRowW, col = i % kRowW;
                        const uint8_t* rp = (const uint8_t*) cache_v + (size_t) rows[r] * rb;
                        if (col < 256) {
                            const char2 qv = *(const char2*) (rp + 2 * col);
                            const float d = __half2float(*(const __half*) (rp + 512 + 2 * (col >> 4)));
                            tile[r][col] = __floats2half2_rn(d * (float) qv.x, d * (float) qv.y);
                        } else {
                            tile[r][col] = *(const __half2*) (rp + 544 + 4 * (col - 256));
                        }
                    }
                }
            } else {
                for (int i = threadIdx.x; i < nt * kRowW; i += blockDim.x) {
                    const int r = i / kRowW, col = i % kRowW;
                    tile[r][col] = ((const __half2*) cache_v)[(size_t) rows[r] * kRowW + col];
                }
            }
        }
        __syncthreads();
        if (h >= H) continue;
        constexpr bool fast_sm =
#if defined(MAYA_HIP_WAVE64) && defined(__gfx90a__)
            true;
#else
            false;
#endif
        for (int j = 0; j < nt; ++j) {
            float s = 0.0f;
            float vv[18];
#pragma unroll
            for (int i = 0; i < 9; ++i) {
                const float2 kv = __half22float2(tile[j][lane + 32 * i]);
                vv[2 * i] = kv.x;
                vv[2 * i + 1] = kv.y;
                s = fmaf(qr[2 * i], kv.x, fmaf(qr[2 * i + 1], kv.y, s));
            }
            s = warp_sum(s) * scale;
            if (fast_sm && s > m) {
                const float corr = expf(m - s);
                l = l * corr + 1.0f;
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    acc[2 * i] = fmaf(1.0f, vv[2 * i], acc[2 * i] * corr);
                    acc[2 * i + 1] = fmaf(1.0f, vv[2 * i + 1], acc[2 * i + 1] * corr);
                }
                m = s;
            } else if (fast_sm) {
                const float pj = expf(s - m);
                l += pj;
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    acc[2 * i] = fmaf(pj, vv[2 * i], acc[2 * i]);
                    acc[2 * i + 1] = fmaf(pj, vv[2 * i + 1], acc[2 * i + 1]);
                }
            } else {
                const float mn = fmaxf(m, s);
                const float corr = expf(m - mn), pj = expf(s - mn);
                l = l * corr + pj;
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    acc[2 * i] = fmaf(pj, vv[2 * i], acc[2 * i] * corr);
                    acc[2 * i + 1] = fmaf(pj, vv[2 * i + 1], acc[2 * i + 1] * corr);
                }
                m = mn;
            }
        }
    }
    if (h >= H) return;
    if constexpr (FMT >= 2)
        if (fast4) h256_rot_reg16_qr_(acc, lane);
    float* o = ws + (((size_t) t * H + h) * nchunk + c) * (512 + 2);
    if (lane == 0) {
        o[0] = m;
        o[1] = l;
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        if (q8_st) *reinterpret_cast<float2*>(o + 2 + 2 * (lane + 32 * i)) = make_float2(acc[2 * i], acc[2 * i + 1]);
        else { o[2 + 2 * (lane + 32 * i)] = acc[2 * i]; o[2 + 2 * (lane + 32 * i) + 1] = acc[2 * i + 1]; }
    }
}
// ... the same sums, sooner.  A thread's loads from the cache come back one after another, each a trip to memory - so
// the tile is read 16 bytes a load (a row's 42 such words spread over the block's threads: two or three loads a thread
// where attn_kernel made dozens), its scales first.  The tile holds F32 - the F16 values, widened as they are loaded -
// in half the rows; a key that is not a new maximum (most) leaves the sums unscaled (their factor is expf(0) = 1:
// x * 1 = x).  Every product, sum and rounding as attn_kernel's: the same bits.
constexpr int kTile2 = 16;
// 4-bit: FMT is hy4::kv_quant::KvFmt's code (0 F16, 1 Q8, 2 NVFP4, 3 RQ4).  FMT 0/1 keep the
// original Q8/F16 staging byte-for-byte; 2/3 dequantize and undo H256 per row in a warp-private
// shared slice, writing F16 pairs like the Q8 path (never uint16_t* accumulators).
template <int FMT, bool BATCH = false, typename B = NoBatch>
__global__ void __launch_bounds__(256) attn2_kernel(const float* __restrict__ q, int H, const void* __restrict__ cache_v,
                                                    int ring, const int* __restrict__ keys, int ldk,
                                                    const int* __restrict__ lo, const int* __restrict__ nk, float scale,
                                                    int nchunk, int kc, float* __restrict__ ws, int rb, bool fast4,
                                                    B caches = {}) {
    __shared__ float2 tile[kTile2][kRowW];
    __shared__ int rows[kTile2];
    __shared__ float sc[kTile2][16];   // (Q8: a row's 16 scales)
    __shared__ float q4[(FMT >= 2) ? 512 : 1];   // (4-bit: legacy block-wide scratch; fast4 path does not use it)
    const int c = blockIdx.x, t = blockIdx.z, w = threadIdx.x >> 5, lane = threadIdx.x & 31;
    if constexpr (BATCH) cache_v = caches.p[t];
    const int h = blockIdx.y * 8 + w;
    const int n = nk[t], k0 = c * kc, k1 = min(n, k0 + kc);
    if (k0 >= n) return;
    float qr[18];
    if (h < H) {   // (the head's query: this lane's 18 of its 576 values, in 16-byte loads where they are aligned)
        const float* qh = q + ((size_t) t * H + h) * (2 * kRowW);
#pragma unroll
        for (int i = 0; i < 9; ++i) {
            const float2 v = *(const float2*) (qh + 2 * (lane + 32 * i));
            qr[2 * i] = v.x;
            qr[2 * i + 1] = v.y;
        }
        if constexpr (FMT >= 2)
            if (fast4) h256_rot_reg16_qr_(qr, lane);
    }
    float m = -INFINITY, l = 0.0f, acc[16];
#pragma unroll
    for (int i = 0; i < 16; ++i) acc[i] = 0.0f;
    for (int kt = k0; kt < k1; kt += kTile2) {
        const int nt = min(kTile2, k1 - kt);
        __syncthreads();
        if ((int) threadIdx.x < nt) {
            const int p = keys ? keys[(size_t) t * ldk + kt + threadIdx.x] : (lo ? lo[t] : 0) + kt + (int) threadIdx.x;
            rows[threadIdx.x] = ring > 0 ? p % ring : p;
        }
        __syncthreads();
        if constexpr (FMT == 1) {
            // a row: 512 int8 (32 words of 16 bytes), its 16 F16 scales (2 words), 64 F16 rotated values (8 words)
            if ((int) threadIdx.x < 2 * nt) {
                const int r = threadIdx.x >> 1, hf = threadIdx.x & 1;
                const uint4 u = *(const uint4*) ((const uint8_t*) cache_v + (size_t) rows[r] * rb + 512 + 16 * hf);
                const unsigned wd[4] = {u.x, u.y, u.z, u.w};
#pragma unroll
                for (int qd = 0; qd < 4; ++qd) {
                    sc[r][hf * 8 + 2 * qd] = __half2float(__ushort_as_half((unsigned short) (wd[qd] & 0xffffu)));
                    sc[r][hf * 8 + 2 * qd + 1] = __half2float(__ushort_as_half((unsigned short) (wd[qd] >> 16)));
                }
            }
            __syncthreads();
            for (int it = threadIdx.x; it < nt * 40; it += blockDim.x) {
                const int r = it / 40, ci = it % 40;
                const uint8_t* rp = (const uint8_t*) cache_v + (size_t) rows[r] * rb;
                if (ci < 32) {   // (16 int8: 8 pairs, one scale - the block of 32 values they are in)
                    const uint4 u = *(const uint4*) (rp + 16 * ci);
                    const unsigned wd[4] = {u.x, u.y, u.z, u.w};
                    const float d = sc[r][ci >> 1];
#pragma unroll
                    for (int qd = 0; qd < 4; ++qd) {
                        const float a0 = (float) (signed char) (wd[qd] & 0xffu), a1 = (float) (signed char) ((wd[qd] >> 8) & 0xffu);
                        const float a2 = (float) (signed char) ((wd[qd] >> 16) & 0xffu), a3 = (float) (signed char) (wd[qd] >> 24);
                        tile[r][8 * ci + 2 * qd] = __half22float2(__floats2half2_rn(d * a0, d * a1));
                        tile[r][8 * ci + 2 * qd + 1] = __half22float2(__floats2half2_rn(d * a2, d * a3));
                    }
                } else {         // (the rotated part: 4 pairs of F16)
                    const uint4 u = *(const uint4*) (rp + 544 + 16 * (ci - 32));
                    const unsigned wd[4] = {u.x, u.y, u.z, u.w};
#pragma unroll
                    for (int qd = 0; qd < 4; ++qd)
                        tile[r][256 + 4 * (ci - 32) + qd] =
                            make_float2(__half2float(__ushort_as_half((unsigned short) (wd[qd] & 0xffffu))),
                                        __half2float(__ushort_as_half((unsigned short) (wd[qd] >> 16))));
                }
            }
        } else if constexpr (FMT == 0) {   // (F16 rows: 72 words of 4 pairs)
            for (int it = threadIdx.x; it < nt * 72; it += blockDim.x) {
                const int r = it / 72, ci = it % 72;
                const uint4 u = *(const uint4*) ((const uint8_t*) cache_v + ((size_t) rows[r] * kRowW + 4 * ci) * 4);
                const unsigned wd[4] = {u.x, u.y, u.z, u.w};
#pragma unroll
                for (int qd = 0; qd < 4; ++qd)
                    tile[r][4 * ci + qd] = make_float2(__half2float(__ushort_as_half((unsigned short) (wd[qd] & 0xffffu))),
                                                       __half2float(__ushort_as_half((unsigned short) (wd[qd] >> 16))));
            }
        } else {   // (4-bit)
            const uint8_t* base = (const uint8_t*) cache_v;
            if (fast4) {   // warp-per-row dequant into K_rot; Q/O rotated once per head
                for (int r = w; r < nt; r += 8) {
                    const uint8_t* rp = base + (size_t) rows[r] * rb;
                    float2* dst = tile[r] + lane * 8;
                    if constexpr (FMT == 2) {
                        __half2 hv[8];
                        kv4_deq_row_reg16_h2_(rp, hv, lane);
#pragma unroll
                        for (int j = 0; j < 8; ++j) dst[j] = __half22float2(hv[j]);
                    } else {
                        float v[16];
                        kv4_deq_row_reg16_<FMT>(rp, v, lane);
#pragma unroll
                        for (int j = 0; j < 8; ++j)
                            dst[j] = __half22float2(__floats2half2_rn(v[2 * j], v[2 * j + 1]));
                    }
                    tile[r][256 + lane] = __half22float2(*(const __half2*) (rp + 272 + 4 * lane));
                }
            } else {   // legacy: block-wide dequant + inverse H256 one row at a time
                for (int r = 0; r < nt; ++r) {
                    __syncthreads();
                    const uint8_t* rp = base + (size_t) rows[r] * rb;
                    kv4_deq_block_<FMT>(rp, q4);
                    h256_rot_block_(q4);
                    for (int i = (int) threadIdx.x; i < 256; i += (int) blockDim.x)
                        tile[r][i] = __half22float2(__floats2half2_rn(q4[2 * i], q4[2 * i + 1]));
                    const uint16_t* kp = (const uint16_t*) (rp + 272);
                    for (int i = (int) threadIdx.x; i < 32; i += (int) blockDim.x)
                        tile[r][256 + i] = make_float2(__half2float(__ushort_as_half(kp[2 * i])),
                                                       __half2float(__ushort_as_half(kp[2 * i + 1])));
                    __syncthreads();
                }
            }
        }
        __syncthreads();
        if (h >= H) continue;
        for (int j = 0; j < nt; ++j) {
            float s = 0.0f;
#pragma unroll
            for (int i = 0; i < 9; ++i) {
                const float2 kv = tile[j][lane + 32 * i];
                s = fmaf(qr[2 * i], kv.x, fmaf(qr[2 * i + 1], kv.y, s));
            }
            s = warp_sum(s) * scale;
            const float mn = fmaxf(m, s);
            if (mn == m) {   // (not a new maximum: corr = expf(m - m) = 1)
                const float pj = expf(s - mn);
                l = l * 1.0f + pj;
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const float2 v = tile[j][lane + 32 * i];
                    acc[2 * i] = fmaf(pj, v.x, acc[2 * i]);
                    acc[2 * i + 1] = fmaf(pj, v.y, acc[2 * i + 1]);
                }
            } else {         // (a new maximum, s: pj = expf(s - s) = 1 - or a NaN, as attn_kernel takes it)
                const float corr = expf(m - mn), pj = expf(s - mn);
                l = l * corr + pj;
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const float2 v = tile[j][lane + 32 * i];
                    acc[2 * i] = fmaf(pj, v.x, acc[2 * i] * corr);
                    acc[2 * i + 1] = fmaf(pj, v.y, acc[2 * i + 1] * corr);
                }
            }
            m = mn;
        }
    }
    if (h >= H) return;
    if constexpr (FMT >= 2)
        if (fast4) h256_rot_reg16_qr_(acc, lane);
    float* o = ws + (((size_t) t * H + h) * nchunk + c) * (512 + 2);
    if (lane == 0) {
        o[0] = m;
        o[1] = l;
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        o[2 + 2 * (lane + 32 * i)] = acc[2 * i];
        o[2 + 2 * (lane + 32 * i) + 1] = acc[2 * i + 1];
    }
}
// ---------------------------------------------------------------- the same attention on an RDNA GPU's matrix cores
// A prompt sub-batch's tokens over their picked keys (the indexed layers past the dense span), maya-ds4's WMMA pattern
// (sparse_attn_wmma_kernel) on this cache's rows: grid (H / (16 G), T), 256 threads (8 warps) a group of 16 heads, G
// groups a block over one token's keys - each tile of 16 rows staged once into shared memory as F16 for all G (a
// thread's 16-byte loads of the next tile in flight under this tile's sums; Q8 rows dequantized as they are stored).
// The dots: A = 16 heads' queries, B = the tile's 16 rows; warp w over the latent's dimensions w * 64 .. + 64 and, for
// w < 4, the rotated part's 512 + 16 w .. + 16; the warps' parts summed in shared memory in warp order.  The query and
// the probabilities split into an F16 high and a low part (two products each: ~22 bits of mantissa), the rows exact
// in F16 - within rounding of attn_kernel's F32 sums, in another order.  Then a thread a (head, row): the online
// softmax; warp w's output dimensions w * 64 .. + 64; the sink and the division at the end (attn_combine's sums, in
// one pass: no partial results).  Only past the dense span on the prompt path: every token window - decode, a draft's
// verify - keeps attn_kernel's own sums.
#if defined(MAYA_RDNA_WMMA)
// gfx12 splits each K step between lanes l and l+16. Load just the native half.
#if defined(__GFX12__)
constexpr int kFrag = 8;
#else
constexpr int kFrag = 16;
#endif
using HyFrag = _Float16 __attribute__((ext_vector_type(kFrag)));
__device__ __forceinline__ int hy_offset() {
    return (threadIdx.x & 16) ? 16 - kFrag : 0;
}
__device__ __forceinline__ HyFrag hy_load(const uint4* p) {
    HyFrag v;
    __builtin_memcpy(&v, p + hy_offset() / 8, sizeof(v));
    return v;
}
__device__ __forceinline__ maya::kernels::wmma_f8 hy_mma(HyFrag a, HyFrag b, maya::kernels::wmma_f8 c) {
#if defined(__GFX12__)
    return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a, b, c);
#else
    return maya::kernels::wmma_f16(a, b, c);
#endif
}
#endif

// On gfx12 a wave writes rows i and i+8. Swap adjacent rows in the
// upper half so both the WMMA stores and linear reads span 32 LDS banks.
__device__ __forceinline__ int hy_score_row(int h) {
#if defined(__GFX12__)
    return h ^ (h >> 3);
#else
    return h;
#endif
}
constexpr int kWR = 16, kWDS = 576 + 8;   // (the tile's rows; a row's stride in F16 values: 16-byte reads on other banks)
// (AMD: registers for 8 waves a SIMD - two blocks of 512 threads a WGP rather than one at the 200 the compiler takes
//  on its own: the kernel waits on its loads and barriers, so the second block hides them)
#if defined(MAYA_USE_HIP) && defined(MAYA_RDNA_WMMA)
#define HY4_WMMA_OCC __attribute__((amdgpu_waves_per_eu(8)))
#else
#define HY4_WMMA_OCC
#endif
template <bool Q8, int G>
__global__ void __launch_bounds__(256 * G) HY4_WMMA_OCC attn_wmma_kernel(const float* __restrict__ q, int H,
                                                           const void* __restrict__ cache_v, int ring,
                                                           const int* __restrict__ keys, int ldk,
                                                           const int* __restrict__ nk, float scale,
                                                           const float* __restrict__ sinks, float* __restrict__ out,
                                                           int rb, const int* __restrict__ pos, int window, int split) {
#if defined(MAYA_RDNA_WMMA)
    using namespace maya::kernels;
    constexpr int NT = 256 * G, NQ = (kWR * 72 + NT - 1) / NT;   // (a tile: 16 rows x 72 16-byte words)
    constexpr int PS = kWR + 4;
    const int g = G == 1 ? 0 : (int) (threadIdx.x >> 8), lt = (int) (threadIdx.x & 255);
    const int hb = (blockIdx.x * G + g) * 16, t = blockIdx.y;
    // (keys: the token's list - the indexer's picks; null: its window's positions lo .. p, lo = p - window + 1, as
    //  attn_prompt's mask - HY4_ATTN_WIN_WMMA's window layers)
    int n, lo = 0;
    const int* kt = nullptr;
    if (keys) {
        n = nk[t];
        kt = keys + (size_t) t * ldk;
    } else {
        const int pt = pos[t];
        lo = window > 0 ? max(0, pt - window + 1) : 0;
        n = pt - lo + 1;
    }
    __shared__ __align__(16) _Float16 tile[kWR * kWDS];
    __shared__ float sp_[G][8][kWR * kWR];
    __shared__ float pr_[G][16 * PS];
    __shared__ float m_run_[G][16], den_[G][16], tsc_[G][16];
    float(*sp)[kWR * kWR] = sp_[g];
    float* pr = pr_[g];
    float *m_run = m_run_[g], *den = den_[g], *tsc = tsc_[g];
    const int lane = lt & 31, wp = lt >> 5, m16 = lane & 15, hi = lane >> 4;
    const int nkk = wp < 4 ? 5 : 4;   // (k-steps: the latent's 4, the rotated part's 1 for warps 0 .. 3)
    HyFrag qa[5], qb[5];
    {
        const float* qh = q + ((size_t) t * H + hb + m16) * 576;
#pragma unroll
        for (int kk = 0; kk < 5; ++kk) {
            const int d0 = kk < 4 ? wp * 64 + kk * 16 : 512 + wp * 16;
#pragma unroll
            for (int e = 0; e < kFrag; ++e) {
                const float v = kk < nkk ? qh[d0 + hy_offset() + e] : 0.0f;
                const _Float16 h = (_Float16) v;
                qa[kk][e] = h;
                qb[kk][e] = (_Float16) (v - (float) h);
            }
        }
    }
    if (lt < 16) {
        m_run[lt] = -1e30f;
        den[lt] = 0.0f;
    }
    lds_sync();
    wmma_f8 acc[4];
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) acc[nt] = wmma_f8{};
    // the staging: word i of the tile (row i / 72, 16-byte word i % 72 of it) - thread x's words x, x + NT, ..
    uint4 nx[NQ];
    auto fetch = [&](int f0) {
#pragma unroll
        for (int k = 0; k < NQ; ++k) {
            const int i = (int) threadIdx.x + k * NT, r = i / 72, w = i % 72;
            if (i >= kWR * 72 || f0 + r >= n) continue;
            const int p = kt ? kt[f0 + r] : lo + f0 + r, row = ring > 0 ? p % ring : p;
            if (!Q8) {
                nx[k] = ((const uint4*) cache_v)[(size_t) row * 72 + w];
            } else {
                const uint8_t* rp = (const uint8_t*) cache_v + (size_t) row * rb;
                if (w < 64) {   // (8 int8 values and their block's scale)
                    const uint2 b = *(const uint2*) (rp + 8 * w);
                    nx[k].x = b.x;
                    nx[k].y = b.y;
                    nx[k].z = *(const uint16_t*) (rp + 512 + 2 * (w >> 2));
                } else {
                    nx[k] = *(const uint4*) (rp + 544 + 16 * (w - 64));
                }
            }
        }
    };
    auto stage = [&](int f0) {
#pragma unroll
        for (int k = 0; k < NQ; ++k) {
            const int i = (int) threadIdx.x + k * NT, r = i / 72, w = i % 72;
            if (i >= kWR * 72) continue;
            uint4* dst = (uint4*) (tile + r * kWDS) + w;
            if (f0 + r >= n) {
                *dst = make_uint4(0u, 0u, 0u, 0u);
            } else if (!Q8 || w >= 64) {
                *dst = nx[k];
            } else {   // (attn_kernel's dequantization: d * q rounded to F16)
                const float d = (float) __builtin_bit_cast(_Float16, (unsigned short) nx[k].z);
                const uint32_t b[2] = {nx[k].x, nx[k].y};
                _Float16 o[8];
#pragma unroll
                for (int j = 0; j < 8; ++j) o[j] = (_Float16) (d * (float) (int8_t) ((b[j >> 2] >> (8 * (j & 3))) & 0xff));
                *dst = *(const uint4*) o;
            }
        }
    };
    fetch(0);
    for (int t0 = 0; t0 < n; t0 += kWR) {
        const int nr = min(kWR, n - t0);
        stage(t0);   // (this tile's readers before: done at the loop's last barrier)
        lds_sync();
        if (t0 + kWR < n) fetch(t0 + kWR);
        wmma_f8 s = {};
#pragma unroll
        for (int kk = 0; kk < 5; ++kk) {   // B: row m16, the k-step's 16 dimensions
            if (kk >= nkk) break;
            const int d0 = kk < 4 ? wp * 64 + kk * 16 : 512 + wp * 16;
            const uint4* kr = (const uint4*) (tile + m16 * kWDS + d0);
            const HyFrag kb = hy_load(kr);
            s = hy_mma(qa[kk], kb, s);
            if (split) s = hy_mma(qb[kk], kb, s);   // (split 0: F16 queries alone, as attn_prompt's GEMMs)
        }
#pragma unroll
        for (int i = 0; i < 8; ++i) sp[wp][hy_score_row(wmma_row(i, hi)) * kWR + m16] = s[i];
        lds_sync();
        {   // thread (head lt / 16, row lt % 16): the tile's score, the head's running max and denominator
            const int h = lt >> 4, r = lt & 15;
            float v = 0.0f;
#pragma unroll
            for (int w = 0; w < 8; ++w) v += sp[w][hy_score_row(h) * kWR + r];
            v = r < nr ? v * scale : -INFINITY;
            float mx = v;
#pragma unroll
            for (int k = 8; k >= 1; k >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, k));
            const float m_old = m_run[h], m_new = fmaxf(m_old, mx);
            const float p = r < nr ? expf(v - m_new) : 0.0f;
            float sum = p;
#pragma unroll
            for (int k = 8; k >= 1; k >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, k);
            pr[h * PS + r] = p;
            if (r == 0) {   // (the head's 16 lanes read m_run above, in this same instruction stream)
                const float ts = expf(m_old - m_new);
                tsc[h] = ts;
                den[h] = den[h] * ts + sum;
                m_run[h] = m_new;
            }
        }
        lds_sync();
        HyFrag pa, pb;   // A of the weighted sums: head m16's probabilities of the tile's rows
#pragma unroll
        for (int r = 0; r < kFrag; ++r) {
            const float p = pr[m16 * PS + hy_offset() + r];
            const _Float16 h = (_Float16) p;
            pa[r] = h;
            pb[r] = (_Float16) (p - (float) h);
        }
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {   // B: output dimension wp * 64 + nt * 16 + m16 of the tile's rows
#pragma unroll
            for (int i = 0; i < 8; ++i) acc[nt][i] *= tsc[wmma_row(i, hi)];
            const _Float16* vc = tile + wp * 64 + nt * 16 + m16;
            HyFrag vb;
#pragma unroll
            for (int r = 0; r < kFrag; ++r) vb[r] = vc[(hy_offset() + r) * kWDS];
            acc[nt] = hy_mma(pa, vb, acc[nt]);
            if (split) acc[nt] = hy_mma(pb, vb, acc[nt]);
        }
        lds_sync();
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        // Reuse each head's normalization across its four output fragments.
        const int h = wmma_row(i, hi);
        const float mr = m_run[h], M = sinks ? fmaxf(mr, sinks[hb + h]) : mr, f = expf(mr - M);
        const float dn = den[h] * f + (sinks ? expf(sinks[hb + h] - M) : 0.0f);
#pragma unroll
        for (int nt = 0; nt < 4; ++nt)
            out[((size_t) t * H + hb + h) * 512 + wp * 64 + nt * 16 + m16] = dn > 0.0f ? acc[nt][i] * f / dn : 0.0f;
    }
#else
    (void) q, (void) H, (void) cache_v, (void) ring, (void) keys, (void) ldk, (void) nk, (void) scale, (void) sinks;
    (void) out, (void) rb, (void) pos, (void) window, (void) split;
#endif
}
#if !defined(MAYA_USE_HIP)
// A token window's attention on NVIDIA's tensor cores (Volta on; HY4_ATTN_TC=0: attn2_kernel): grid (chunk, 16 heads,
// token), 8 warps, a chunk of kKCmin = 32 keys - attn2_kernel's chunks, its ws and attn_combine_kernel's merge.  The
// query split into an F16 high and a low part (two products each, ~22 bits of mantissa, as attn_wmma_kernel), the
// chunk's 32 rows staged as F16 (Q8 rows dequantized to attn2_kernel's F16 values).  Scores: warp w over k-steps w,
// w + 8, .. of the 36 (the latent's 32, the rotated part's 4), each warp's 16 x 16 partial per tile summed in warp
// order; the chunk's softmax in one pass (its maximum known before the weighted sums: no rescaling); the weighted sums
// with the probabilities split in two F16 parts as well, warp w over output dimensions w * 64 .. + 64.  ws gets the
// chunk's maximum, sum and unnormalised sums, as attn2_kernel's.  attn2_kernel takes a key at a time a warp with a
// warp's reduction each (a V100: ~88 us a layer's window, 4 ms a decode round of Hy4-flash); this, 16 heads x 16 keys
// an MMA.  Not attn2_kernel's bits: its sums in another order, within F32 / ~22-bit rounding.
constexpr int kTcLd = 584, kTcLdP = 40, kTcLdO = 516;   // (smem strides: F16 rows, F16 probabilities, F32 outputs)
constexpr size_t kTcTileB = (size_t) 2 * 16 * kTcLd * 2;                   // (2 x 16 rows of F16: the Q staging alike)
constexpr size_t kTcOutB = (size_t) 16 * kTcLdO * 4;
constexpr size_t kTcUnionB = kTcTileB > kTcOutB ? kTcTileB : kTcOutB;
constexpr size_t kTcSmemBase = kTcUnionB + (size_t) 8 * 2 * 256 * 4 + (size_t) 16 * 33 * 4 + (size_t) 2 * 16 * kTcLdP * 2;
// (4-bit fix: q4 is warp-private - `q4 + wp*512`, 8 warps, each a 512-float row.  The original
//  512*4 sized only ONE warp's slice, so warps 1..7 wrote past the dynamic smem reservation
//  (illegal access / silent miscalc when TC attention + 4-bit both on).  Reserve all 8.)
constexpr size_t kTcSmemQ4 = (size_t) 8 * 512 * 4;   // 8 warps x 512 float = 16384B
constexpr size_t kTcSmem = kTcSmemBase + kTcSmemQ4;  // = 74816 < sm_120's 101376B opt-in
// 4-bit: FMT = 0 F16 / 1 Q8 / 2 NVFP4 / 3 RQ4; 0/1 keep the original staging.
template <int FMT, bool BATCH = false, typename B = NoBatch>
__global__ void __launch_bounds__(256) attn_tc_kernel(const float* __restrict__ q, int H, const void* __restrict__ cache_v,
                                                      int ring, const int* __restrict__ keys, int ldk,
                                                      const int* __restrict__ lo, const int* __restrict__ nk, float scale,
                                                      int nchunk, float* __restrict__ ws, int rb, B caches = {}) {
    namespace wm = nvcuda::wmma;
    extern __shared__ __align__(128) uint8_t smem[];
    __half* tile = (__half*) smem;                                    // [32][kTcLd] (first: Q hi [16][kTcLd], lo [16][kTcLd])
    float* outst = (float*) smem;                                     // [16][kTcLdO] (last)
    float* sp = (float*) (smem + kTcUnionB);                          // [8 warps][2 tiles][256]
    float* S = sp + 8 * 2 * 256;                                      // [16][33]
    __half* Ph = (__half*) (S + 16 * 33);                             // [16][kTcLdP]
    __half* Pl = Ph + 16 * kTcLdP;
    float* q4 = (float*) (smem + kTcSmemBase);                        // (4-bit: warp-private 4-bit scratch)
    const int c = blockIdx.x, hb = blockIdx.y * 16, t = blockIdx.z, tid = threadIdx.x, wp = tid >> 5;
    if constexpr (BATCH) cache_v = caches.p[t];
    const int n = nk[t], k0 = c * kKCmin;
    if (k0 >= n) return;   // (attn_combine_kernel reads the chunks with keys only)
    const int nr = min(kKCmin, n - k0);
    // the queries, split, through the staging room into each warp's fragments of its k-steps
    for (int i = tid; i < 16 * 576; i += 256) {
        const int h = i / 576, d = i % 576;
        const float v = (hb + h < H) ? q[((size_t) t * H + hb + h) * 576 + d] : 0.0f;
        const __half hi = __float2half_rn(v);
        tile[h * kTcLd + d] = hi;
        tile[(16 + h) * kTcLd + d] = __float2half_rn(v - __half2float(hi));
    }
    __syncthreads();
    const int nks = wp < 4 ? 5 : 4;   // (k-steps w, w + 8, w + 16, w + 24 of the latent; w < 4: 32 + w, the rotated part)
    wm::fragment<wm::matrix_a, 16, 16, 16, __half, wm::row_major> qa[5], qb[5];
#pragma unroll
    for (int j = 0; j < 5; ++j)
        if (j < nks) {
            const int d0 = 16 * (j < 4 ? wp + 8 * j : 32 + wp);
            wm::load_matrix_sync(qa[j], tile + d0, kTcLd);
            wm::load_matrix_sync(qb[j], tile + 16 * kTcLd + d0, kTcLd);
        }
    __syncthreads();
    // the chunk's 32 rows as F16 (rows past the keys: zero - their probabilities are 0, a NaN would not be)
    if constexpr (FMT >= 2) {
        // (4-bit: one warp a row; dequant + inverse H256, then the F16 staging tile the WMMA reads)
        const uint8_t* base = (const uint8_t*) cache_v;
        const int lane = tid & 31;
        for (int r = wp; r < kKCmin; r += 8) {
            if (r < nr) {
                const int p = keys ? keys[(size_t) t * ldk + k0 + r] : (lo ? lo[t] : 0) + k0 + r;
                const int row = ring > 0 ? p % ring : p;
                const uint8_t* rp = base + (size_t) row * rb;
                float* v = q4 + wp * 512;
                kv4_deq_warp_<FMT>(rp, v, lane);
                h256_rot_warp_(v, lane);
                for (int i = lane; i < 512; i += 32)
                    tile[r * kTcLd + i] = __float2half_rn(v[i]);
                for (int i = lane; i < 64; i += 32)
                    tile[r * kTcLd + 512 + i] = __ushort_as_half(((const uint16_t*) (rp + 272))[i]);
            } else {
                for (int i = lane; i < 576; i += 32) tile[r * kTcLd + i] = __float2half_rn(0.0f);
            }
            __syncwarp();   // (the warp reuses its v slice for its next row)
        }
    } else {
        for (int i = tid; i < kKCmin * 72; i += 256) {
            const int r = i / 72, w = i % 72;
            uint4 u = make_uint4(0u, 0u, 0u, 0u);
            if (r < nr) {
                const int p = keys ? keys[(size_t) t * ldk + k0 + r] : (lo ? lo[t] : 0) + k0 + r, row = ring > 0 ? p % ring : p;
                if constexpr (FMT == 0) {
                    u = ((const uint4*) cache_v)[(size_t) row * 72 + w];
                } else {
                    const uint8_t* rp = (const uint8_t*) cache_v + (size_t) row * rb;
                    if (w < 64) {   // (8 int8 values times their block's scale, rounded to F16 as attn2_kernel's)
                        const uint2 b = *(const uint2*) (rp + 8 * w);
                        const float d = __half2float(__ushort_as_half(*(const uint16_t*) (rp + 512 + 2 * (w >> 2))));
                        const uint32_t bw[2] = {b.x, b.y};
                        __half2 o[4];
#pragma unroll
                        for (int j = 0; j < 4; ++j)
                            o[j] = __floats2half2_rn(d * (float) (int8_t) ((bw[j >> 1] >> (16 * (j & 1))) & 0xff),
                                                     d * (float) (int8_t) ((bw[j >> 1] >> (16 * (j & 1) + 8)) & 0xff));
                        u = *(const uint4*) o;
                    } else {
                        u = *(const uint4*) (rp + 544 + 16 * (w - 64));
                    }
                }
            }
            *((uint4*) (tile + r * kTcLd) + w) = u;
        }
    }
    __syncthreads();
    // the scores: each warp's partial of its k-steps for the two tiles of 16 rows
#pragma unroll
    for (int tl = 0; tl < 2; ++tl) {
        wm::fragment<wm::accumulator, 16, 16, 16, float> acc;
        wm::fill_fragment(acc, 0.0f);
#pragma unroll
        for (int j = 0; j < 5; ++j)
            if (j < nks) {
                const int d0 = 16 * (j < 4 ? wp + 8 * j : 32 + wp);
                wm::fragment<wm::matrix_b, 16, 16, 16, __half, wm::col_major> kb;
                wm::load_matrix_sync(kb, tile + 16 * tl * kTcLd + d0, kTcLd);
                wm::mma_sync(acc, qa[j], kb, acc);
                wm::mma_sync(acc, qb[j], kb, acc);
            }
        wm::store_matrix_sync(sp + (wp * 2 + tl) * 256, acc, 16, wm::mem_row_major);
    }
    __syncthreads();
    // thread (head tid / 16, rows tid % 16 and + 16): the scores, the chunk's maximum and sum, the probabilities
    {
        const int h = tid >> 4, r = tid & 15;
        float v[2];
#pragma unroll
        for (int tl = 0; tl < 2; ++tl) {
            float a = 0.0f;
#pragma unroll
            for (int w = 0; w < 8; ++w) a += sp[(w * 2 + tl) * 256 + h * 16 + r];
            v[tl] = 16 * tl + r < nr ? a * scale : -INFINITY;
        }
        float mx = fmaxf(v[0], v[1]);
#pragma unroll
        for (int k = 8; k >= 1; k >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, k));
        float sum = 0.0f;
#pragma unroll
        for (int tl = 0; tl < 2; ++tl) {
            const float p = 16 * tl + r < nr ? expf(v[tl] - mx) : 0.0f;
            sum += p;
            const __half ph = __float2half_rn(p);
            Ph[h * kTcLdP + 16 * tl + r] = ph;
            Pl[h * kTcLdP + 16 * tl + r] = __float2half_rn(p - __half2float(ph));
        }
#pragma unroll
        for (int k = 8; k >= 1; k >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, k);
        if (r == 0 && hb + h < H) {
            float* o = ws + (((size_t) t * H + hb + h) * nchunk + c) * (512 + 2);
            o[0] = mx;
            o[1] = sum;
        }
    }
    __syncthreads();
    // the weighted sums: warp w's 4 tiles of 16 output dimensions over the chunk's 32 rows
    wm::fragment<wm::accumulator, 16, 16, 16, float> ov[4];
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) wm::fill_fragment(ov[nt], 0.0f);
#pragma unroll
    for (int kt = 0; kt < 2; ++kt) {
        wm::fragment<wm::matrix_a, 16, 16, 16, __half, wm::row_major> pa, pb;
        wm::load_matrix_sync(pa, Ph + 16 * kt, kTcLdP);
        wm::load_matrix_sync(pb, Pl + 16 * kt, kTcLdP);
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            wm::fragment<wm::matrix_b, 16, 16, 16, __half, wm::row_major> vb;
            wm::load_matrix_sync(vb, tile + 16 * kt * kTcLd + wp * 64 + nt * 16, kTcLd);
            wm::mma_sync(ov[nt], pa, vb, ov[nt]);
            wm::mma_sync(ov[nt], pb, vb, ov[nt]);
        }
    }
    __syncthreads();   // (the rows read: their room takes the outputs)
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) wm::store_matrix_sync(outst + wp * 64 + nt * 16, ov[nt], kTcLdO, wm::mem_row_major);
    __syncthreads();
    for (int i = tid; i < 16 * 512; i += 256) {
        const int h = i >> 9, d = i & 511;
        if (hb + h < H)
            ws[(((size_t) t * H + hb + h) * nchunk + c) * (512 + 2) + 2 + d] = outst[h * kTcLdO + d];
    }
}
// Multi-token shared-KV FP16 Tensor Core attention for SWA ring-cache layers when H divides 16 (H=8 -> 2 tokens/block,
// H=4 -> 4 tokens/block). Packs MT = 16 / H_PER tokens into the 16 WMMA query rows and loads each 32-key KV chunk once,
// applying exact per-token [lo[t], lo[t] + nk[t]) masks before softmax.
template <bool Q8, int H_PER>
__global__ void __launch_bounds__(256) attn_tc_mt_kernel(const float* __restrict__ q, int T, int H,
                                                         const void* __restrict__ cache_v, int ring,
                                                         const int* __restrict__ lo, const int* __restrict__ nk,
                                                         float scale, int nchunk, float* __restrict__ ws, int rb) {
    namespace wm = nvcuda::wmma;
    constexpr int MT = 16 / H_PER;
    extern __shared__ __align__(128) uint8_t smem[];
    __half* tile = (__half*) smem;
    float* outst = (float*) smem;
    float* sp = (float*) (smem + kTcUnionB);
    float* S = sp + 8 * 2 * 256;
    __half* Ph = (__half*) (S + 16 * 33);
    __half* Pl = Ph + 16 * kTcLdP;
    const int c = blockIdx.x, tg = blockIdx.y, tid = threadIdx.x, wp = tid >> 5;
    const int t0 = tg * MT;
    const int nt_live = min(MT, T - t0);
    const int lo0 = lo ? lo[t0] : 0;
    int hi_max = 0;
#pragma unroll
    for (int dt = 0; dt < MT; ++dt)
        if (dt < nt_live) hi_max = max(hi_max, (lo ? lo[t0 + dt] : 0) + nk[t0 + dt]);
    const int k_start = lo0 + c * kKCmin;
    if (k_start >= hi_max) {
        if (ring > 0 && tid < 16) {
            const int dt = tid / H_PER, h = tid % H_PER;
            if (dt < nt_live) {
                float* o = ws + (((size_t) (t0 + dt) * H + h) * nchunk + c) * (512 + 2);
                o[0] = -INFINITY;
                o[1] = 0.0f;
            }
        }
        return;
    }
    const int nr = min(kKCmin, hi_max - k_start);
    for (int i = tid; i < 16 * 576; i += 256) {
        const int row16 = i / 576, d = i % 576;
        const int dt = row16 / H_PER, h = row16 % H_PER;
        const float v = (dt < nt_live) ? q[((size_t) (t0 + dt) * H + h) * 576 + d] : 0.0f;
        const __half hi = __float2half_rn(v);
        tile[row16 * kTcLd + d] = hi;
        tile[(16 + row16) * kTcLd + d] = __float2half_rn(v - __half2float(hi));
    }
    __syncthreads();
    const int nks = wp < 4 ? 5 : 4;
    wm::fragment<wm::matrix_a, 16, 16, 16, __half, wm::row_major> qa[5], qb[5];
#pragma unroll
    for (int j = 0; j < 5; ++j)
        if (j < nks) {
            const int d0 = 16 * (j < 4 ? wp + 8 * j : 32 + wp);
            wm::load_matrix_sync(qa[j], tile + d0, kTcLd);
            wm::load_matrix_sync(qb[j], tile + 16 * kTcLd + d0, kTcLd);
        }
    __syncthreads();
    for (int i = tid; i < kKCmin * 72; i += 256) {
        const int r = i / 72, w = i % 72;
        uint4 u = make_uint4(0u, 0u, 0u, 0u);
        if (r < nr) {
            const int p = k_start + r, row = ring > 0 ? p % ring : p;
            if (!Q8) {
                u = ((const uint4*) cache_v)[(size_t) row * 72 + w];
            } else {
                const uint8_t* rp = (const uint8_t*) cache_v + (size_t) row * rb;
                if (w < 64) {
                    const uint2 b = *(const uint2*) (rp + 8 * w);
                    const float d = __half2float(__ushort_as_half(*(const uint16_t*) (rp + 512 + 2 * (w >> 2))));
                    const uint32_t bw[2] = {b.x, b.y};
                    __half2 o[4];
#pragma unroll
                    for (int j = 0; j < 4; ++j)
                        o[j] = __floats2half2_rn(d * (float) (int8_t) ((bw[j >> 1] >> (16 * (j & 1))) & 0xff),
                                                 d * (float) (int8_t) ((bw[j >> 1] >> (16 * (j & 1) + 8)) & 0xff));
                    u = *(const uint4*) o;
                } else {
                    u = *(const uint4*) (rp + 544 + 16 * (w - 64));
                }
            }
        }
        *((uint4*) (tile + r * kTcLd) + w) = u;
    }
    __syncthreads();
#pragma unroll
    for (int tl = 0; tl < 2; ++tl) {
        wm::fragment<wm::accumulator, 16, 16, 16, float> acc;
        wm::fill_fragment(acc, 0.0f);
#pragma unroll
        for (int j = 0; j < 5; ++j)
            if (j < nks) {
                const int d0 = 16 * (j < 4 ? wp + 8 * j : 32 + wp);
                wm::fragment<wm::matrix_b, 16, 16, 16, __half, wm::col_major> kb;
                wm::load_matrix_sync(kb, tile + 16 * tl * kTcLd + d0, kTcLd);
                wm::mma_sync(acc, qa[j], kb, acc);
                wm::mma_sync(acc, qb[j], kb, acc);
            }
        wm::store_matrix_sync(sp + (wp * 2 + tl) * 256, acc, 16, wm::mem_row_major);
    }
    __syncthreads();
    {
        const int row16 = tid >> 4, r = tid & 15;
        const int dt = row16 / H_PER, h = row16 % H_PER;
        const bool live = dt < nt_live;
        const int tlo = (live && lo) ? lo[t0 + dt] : 0;
        const int thi = live ? (tlo + nk[t0 + dt]) : 0;
        float v[2];
#pragma unroll
        for (int tl = 0; tl < 2; ++tl) {
            float a = 0.0f;
#pragma unroll
            for (int w = 0; w < 8; ++w) a += sp[(w * 2 + tl) * 256 + row16 * 16 + r];
            const int kp = k_start + 16 * tl + r;
            v[tl] = (live && kp >= tlo && kp < thi) ? a * scale : -INFINITY;
        }
        float mx = fmaxf(v[0], v[1]);
#pragma unroll
        for (int k = 8; k >= 1; k >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, k));
        float sum = 0.0f;
#pragma unroll
        for (int tl = 0; tl < 2; ++tl) {
            const float p = (isfinite(v[tl]) && isfinite(mx)) ? expf(v[tl] - mx) : 0.0f;
            sum += p;
            const __half ph = __float2half_rn(p);
            Ph[row16 * kTcLdP + 16 * tl + r] = ph;
            Pl[row16 * kTcLdP + 16 * tl + r] = __float2half_rn(p - __half2float(ph));
        }
#pragma unroll
        for (int k = 8; k >= 1; k >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, k);
        if (r == 0 && live) {
            float* o = ws + (((size_t) (t0 + dt) * H + h) * nchunk + c) * (512 + 2);
            o[0] = mx;
            o[1] = sum;
        }
    }
    __syncthreads();
    wm::fragment<wm::accumulator, 16, 16, 16, float> ov[4];
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) wm::fill_fragment(ov[nt], 0.0f);
#pragma unroll
    for (int kt = 0; kt < 2; ++kt) {
        wm::fragment<wm::matrix_a, 16, 16, 16, __half, wm::row_major> pa, pb;
        wm::load_matrix_sync(pa, Ph + 16 * kt, kTcLdP);
        wm::load_matrix_sync(pb, Pl + 16 * kt, kTcLdP);
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            wm::fragment<wm::matrix_b, 16, 16, 16, __half, wm::row_major> vb;
            wm::load_matrix_sync(vb, tile + 16 * kt * kTcLd + wp * 64 + nt * 16, kTcLd);
            wm::mma_sync(ov[nt], pa, vb, ov[nt]);
            wm::mma_sync(ov[nt], pb, vb, ov[nt]);
        }
    }
    __syncthreads();
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) wm::store_matrix_sync(outst + wp * 64 + nt * 16, ov[nt], kTcLdO, wm::mem_row_major);
    __syncthreads();
    for (int i = tid; i < 16 * 512; i += 256) {
        const int row16 = i >> 9, d = i & 511;
        const int dt = row16 / H_PER, h = row16 % H_PER;
        if (dt < nt_live && (ring > 0 || k_start < nk[t0 + dt]))
            ws[(((size_t) (t0 + dt) * H + h) * nchunk + c) * (512 + 2) + 2 + d] = outst[row16 * kTcLdO + d];
    }
}
// Multi-token shared-KV FP16 Tensor Core attention for indexed layers (`keys != nullptr`, `ring == 0`) when H == 4
// (4 tokens x 4 heads = 16 WMMA rows). Uses a single-warp ballot at runtime to detect whether all live tokens in the
// 4-token group share the same key indices in chunk `c` (100% of chunks for pos < ix_top_k and most chunks even at
// long sparse context); falls back cleanly to exact per-token attention inside the same kernel for divergent chunks.
template <bool Q8>
__global__ void __launch_bounds__(256) attn_tc_ix4_kernel(const float* __restrict__ q, int T, int H,
                                                          const void* __restrict__ cache_v,
                                                          const int* __restrict__ keys, int ldk,
                                                          const int* __restrict__ nk, float scale, int nchunk,
                                                          float* __restrict__ ws, int rb) {
    namespace wm = nvcuda::wmma;
    constexpr int H_PER = 4, MT = 4;
    extern __shared__ __align__(128) uint8_t smem[];
    __half* tile = (__half*) smem;
    float* outst = (float*) smem;
    float* sp = (float*) (smem + kTcUnionB);
    float* S = sp + 8 * 2 * 256;
    __half* Ph = (__half*) (S + 16 * 33);
    __half* Pl = Ph + 16 * kTcLdP;
    __shared__ int s_shared;
    __shared__ int s_rk[kKCmin];

    const int c = blockIdx.x, tg = blockIdx.y, tid = threadIdx.x, wp = tid >> 5, lane = tid & 31;
    const int t0 = tg * MT;
    const int nt_live = min(MT, T - t0);
    int hi_max = 0, dt_ref = 0;
#pragma unroll
    for (int dt = 0; dt < MT; ++dt) {
        if (dt < nt_live) {
            const int n_dt = nk[t0 + dt];
            if (n_dt > hi_max) { hi_max = n_dt; dt_ref = dt; }
        }
    }
    const int k0 = c * kKCmin;
    if (k0 >= hi_max) return;
    const int nr_max = min(kKCmin, hi_max - k0);

    if (wp == 0) {
        const int rk = (lane < nr_max) ? keys[(size_t) (t0 + dt_ref) * ldk + k0 + lane] : -1;
        s_rk[lane] = rk;
        bool ok = true;
#pragma unroll
        for (int dt = 0; dt < MT; ++dt) {
            if (dt < nt_live && k0 + lane < nk[t0 + dt]) {
                if (keys[(size_t) (t0 + dt) * ldk + k0 + lane] != rk) ok = false;
            }
        }
        const int all_ok = __all_sync(0xffffffffu, ok);
        if (lane == 0) s_shared = all_ok;
    }
    __syncthreads();

    if (s_shared) {
        for (int i = tid; i < 16 * 576; i += 256) {
            const int row16 = i / 576, d = i % 576;
            const int dt = row16 / H_PER, h = row16 % H_PER;
            const float v = (dt < nt_live) ? q[((size_t) (t0 + dt) * H + h) * 576 + d] : 0.0f;
            const __half hi = __float2half_rn(v);
            tile[row16 * kTcLd + d] = hi;
            tile[(16 + row16) * kTcLd + d] = __float2half_rn(v - __half2float(hi));
        }
        __syncthreads();
        const int nks = wp < 4 ? 5 : 4;
        wm::fragment<wm::matrix_a, 16, 16, 16, __half, wm::row_major> qa[5], qb[5];
#pragma unroll
        for (int j = 0; j < 5; ++j)
            if (j < nks) {
                const int d0 = 16 * (j < 4 ? wp + 8 * j : 32 + wp);
                wm::load_matrix_sync(qa[j], tile + d0, kTcLd);
                wm::load_matrix_sync(qb[j], tile + 16 * kTcLd + d0, kTcLd);
            }
        __syncthreads();
        for (int i = tid; i < kKCmin * 72; i += 256) {
            const int r = i / 72, w = i % 72;
            uint4 u = make_uint4(0u, 0u, 0u, 0u);
            if (r < nr_max) {
                const int row = s_rk[r];
                if (!Q8) {
                    u = ((const uint4*) cache_v)[(size_t) row * 72 + w];
                } else {
                    const uint8_t* rp = (const uint8_t*) cache_v + (size_t) row * rb;
                    if (w < 64) {
                        const uint2 b = *(const uint2*) (rp + 8 * w);
                        const float d = __half2float(__ushort_as_half(*(const uint16_t*) (rp + 512 + 2 * (w >> 2))));
                        const uint32_t bw[2] = {b.x, b.y};
                        __half2 o[4];
#pragma unroll
                        for (int j = 0; j < 4; ++j)
                            o[j] = __floats2half2_rn(d * (float) (int8_t) ((bw[j >> 1] >> (16 * (j & 1))) & 0xff),
                                                     d * (float) (int8_t) ((bw[j >> 1] >> (16 * (j & 1) + 8)) & 0xff));
                        u = *(const uint4*) o;
                    } else {
                        u = *(const uint4*) (rp + 544 + 16 * (w - 64));
                    }
                }
            }
            *((uint4*) (tile + r * kTcLd) + w) = u;
        }
        __syncthreads();
#pragma unroll
        for (int tl = 0; tl < 2; ++tl) {
            wm::fragment<wm::accumulator, 16, 16, 16, float> acc;
            wm::fill_fragment(acc, 0.0f);
#pragma unroll
            for (int j = 0; j < 5; ++j)
                if (j < nks) {
                    const int d0 = 16 * (j < 4 ? wp + 8 * j : 32 + wp);
                    wm::fragment<wm::matrix_b, 16, 16, 16, __half, wm::col_major> kb;
                    wm::load_matrix_sync(kb, tile + 16 * tl * kTcLd + d0, kTcLd);
                    wm::mma_sync(acc, qa[j], kb, acc);
                    wm::mma_sync(acc, qb[j], kb, acc);
                }
            wm::store_matrix_sync(sp + (wp * 2 + tl) * 256, acc, 16, wm::mem_row_major);
        }
        __syncthreads();
        {
            const int row16 = tid >> 4, r = tid & 15;
            const int dt = row16 / H_PER, h = row16 % H_PER;
            const bool live = dt < nt_live;
            const int n_dt = live ? nk[t0 + dt] : 0;
            float v[2];
#pragma unroll
            for (int tl = 0; tl < 2; ++tl) {
                float a = 0.0f;
#pragma unroll
                for (int w = 0; w < 8; ++w) a += sp[(w * 2 + tl) * 256 + row16 * 16 + r];
                v[tl] = (live && k0 + 16 * tl + r < n_dt) ? a * scale : -INFINITY;
            }
            float mx = fmaxf(v[0], v[1]);
#pragma unroll
            for (int k = 8; k >= 1; k >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, k));
            float sum = 0.0f;
#pragma unroll
            for (int tl = 0; tl < 2; ++tl) {
                const float p = (isfinite(v[tl]) && isfinite(mx)) ? expf(v[tl] - mx) : 0.0f;
                sum += p;
                const __half ph = __float2half_rn(p);
                Ph[row16 * kTcLdP + 16 * tl + r] = ph;
                Pl[row16 * kTcLdP + 16 * tl + r] = __float2half_rn(p - __half2float(ph));
            }
#pragma unroll
            for (int k = 8; k >= 1; k >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, k);
            if (r == 0 && live && k0 < n_dt) {
                float* o = ws + (((size_t) (t0 + dt) * H + h) * nchunk + c) * (512 + 2);
                o[0] = mx;
                o[1] = sum;
            }
        }
        __syncthreads();
        wm::fragment<wm::accumulator, 16, 16, 16, float> ov[4];
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) wm::fill_fragment(ov[nt], 0.0f);
#pragma unroll
        for (int kt = 0; kt < 2; ++kt) {
            wm::fragment<wm::matrix_a, 16, 16, 16, __half, wm::row_major> pa, pb;
            wm::load_matrix_sync(pa, Ph + 16 * kt, kTcLdP);
            wm::load_matrix_sync(pb, Pl + 16 * kt, kTcLdP);
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                wm::fragment<wm::matrix_b, 16, 16, 16, __half, wm::row_major> vb;
                wm::load_matrix_sync(vb, tile + 16 * kt * kTcLd + wp * 64 + nt * 16, kTcLd);
                wm::mma_sync(ov[nt], pa, vb, ov[nt]);
                wm::mma_sync(ov[nt], pb, vb, ov[nt]);
            }
        }
        __syncthreads();
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) wm::store_matrix_sync(outst + wp * 64 + nt * 16, ov[nt], kTcLdO, wm::mem_row_major);
        __syncthreads();
        for (int i = tid; i < 16 * 512; i += 256) {
            const int row16 = i >> 9, d = i & 511;
            const int dt = row16 / H_PER, h = row16 % H_PER;
            if (dt < nt_live && k0 < nk[t0 + dt])
                ws[(((size_t) (t0 + dt) * H + h) * nchunk + c) * (512 + 2) + 2 + d] = outst[row16 * kTcLdO + d];
        }
        return;
    }

    // Divergent sparse keys fallback: exact per-token FP32 accumulation (reusing tile smem, 1 warp/head for H=4)
    for (int dt = 0; dt < nt_live; ++dt) {
        const int t = t0 + dt, n_dt = nk[t];
        if (k0 >= n_dt) continue;
        const int nr = min(kKCmin, n_dt - k0);
        for (int i = tid; i < nr * 72; i += 256) {
            const int r = i / 72, w = i % 72;
            const int row = keys[(size_t) t * ldk + k0 + r];
            uint4 u;
            if (!Q8) {
                u = ((const uint4*) cache_v)[(size_t) row * 72 + w];
            } else {
                const uint8_t* rp = (const uint8_t*) cache_v + (size_t) row * rb;
                if (w < 64) {
                    const uint2 b = *(const uint2*) (rp + 8 * w);
                    const float d = __half2float(__ushort_as_half(*(const uint16_t*) (rp + 512 + 2 * (w >> 2))));
                    const uint32_t bw[2] = {b.x, b.y};
                    __half2 o[4];
#pragma unroll
                    for (int j = 0; j < 4; ++j)
                        o[j] = __floats2half2_rn(d * (float) (int8_t) ((bw[j >> 1] >> (16 * (j & 1))) & 0xff),
                                                 d * (float) (int8_t) ((bw[j >> 1] >> (16 * (j & 1) + 8)) & 0xff));
                    u = *(const uint4*) o;
                } else {
                    u = *(const uint4*) (rp + 544 + 16 * (w - 64));
                }
            }
            *((uint4*) (tile + r * kTcLd) + w) = u;
        }
        __syncthreads();
        if (wp < H_PER) {
            const int h = wp;
            const float* qp = q + ((size_t) t * H + h) * 576;
            float qr[18];
#pragma unroll
            for (int j = 0; j < 18; ++j) qr[j] = qp[lane + j * 32];
            float scores[kKCmin];
            float mx = -INFINITY;
            for (int r = 0; r < nr; ++r) {
                float s = 0.0f;
                const __half* kr = tile + r * kTcLd;
#pragma unroll
                for (int j = 0; j < 18; ++j) s = fmaf(qr[j], __half2float(kr[lane + j * 32]), s);
                s = warp_sum(s) * scale;
                scores[r] = s;
                mx = fmaxf(mx, s);
            }
            float den = 0.0f, acc[16] = {};
            for (int r = 0; r < nr; ++r) {
                const float p = expf(scores[r] - mx);
                den += p;
                const __half* vr = tile + r * kTcLd;
#pragma unroll
                for (int j = 0; j < 16; ++j) acc[j] = fmaf(p, __half2float(vr[lane + j * 32]), acc[j]);
            }
            float* o = ws + (((size_t) t * H + h) * nchunk + c) * (512 + 2);
            if (lane == 0) { o[0] = mx; o[1] = den; }
#pragma unroll
            for (int j = 0; j < 16; ++j) o[2 + lane + j * 32] = acc[j];
        }
        __syncthreads();
    }
}
#endif
#if !defined(MAYA_USE_HIP)
// A prompt's attention in one pass on NVIDIA's tensor cores (Volta on; HY4_ATTN_FLASH=0: the two GEMMs and the softmax
// between them, attn_prompt): grid (32 heads, token), 8 warps.  A block holds one token's 32 heads' queries (F16) and
// walks that token's keys - its window's positions (keys null: lo .. p, lo = p - window + 1) or its list (keys[t]
// .. + nk[t]: the indexer's picks) - 32 rows at a time staged as F16 (Q8 rows dequantized to attn_prompt's values):
// the 32 x 32 scores (WMMA, the 36 k-steps split over two warps a tile, summed in a fixed order), the online softmax
// (the head's sink the running maximum's start, its term the sum's), the probabilities F16 and the value sums
// (WMMA, each warp 4 of the 32 output tiles of 16 dimensions for both groups of 16 heads, rescaled a row at a time by
// way of a fragment of row numbers - the accumulators' layout, whatever the architecture's).  The precision of
// attn_prompt's (F16 queries and probabilities, F32 sums); the scores never leave shared memory, and a token of an
// indexed layer reads its picks alone where attn_prompt multiplies every key of the span and masks.
constexpr int kFlLd = 584, kFlLdP = 40;
constexpr size_t kFlSmemBase = (size_t) 2 * 32 * kFlLd * 2 + (size_t) 8 * 256 * 4 + (size_t) 32 * kFlLdP * 2 +
                               (size_t) 3 * 32 * 4 + (size_t) 256 * 4;
constexpr size_t kFlSmem = kFlSmemBase;   // (no q4 scratch: 4-bit path dequantizes in warp registers)
// 4-bit: FMT 0/1 keep the original pipelined staging; 2/3 use warp-register K_rot dequant and the
// Q/O H256 basis shift (no H256 per key row, no q4 scratch).
template <int FMT>
__global__ void __launch_bounds__(256) attn_flash_kernel(const float* __restrict__ q, int H, const void* __restrict__ cache_v,
                                                         int ring, int rb, const int* __restrict__ keys, int ldk,
                                                         const int* __restrict__ nk, const int* __restrict__ pos,
                                                         int window, float scale, const float* __restrict__ sinks,
                                                         float* __restrict__ out) {
    namespace wm = nvcuda::wmma;
    extern __shared__ __align__(128) uint8_t smem[];
    __half* Qs = (__half*) smem;                     // [32][kFlLd]
    __half* Ks = Qs + 32 * kFlLd;                    // [32][kFlLd]
    float* Sp = (float*) (Ks + 32 * kFlLd);          // [2 halves of K][4 tiles][256]
    __half* Ps = (__half*) (Sp + 8 * 256);           // [32][kFlLdP]
    float* mrow = (float*) (Ps + 32 * kFlLdP);
    float* lrow = mrow + 32;
    float* arow = lrow + 32;
    float* rmap = arow + 32;                         // [16][16]: each element its row
    const int hb = blockIdx.x * 32, t = blockIdx.y, tid = threadIdx.x, wp = tid >> 5;
    int n, lo = 0;
    const int* kl = nullptr;
    if (keys) {
        n = nk[t];
        kl = keys + (size_t) t * ldk;
    } else {
        const int p = pos[t];
        lo = window > 0 ? max(0, p - window + 1) : 0;
        n = p - lo + 1;
    }
    if constexpr (FMT >= 2) {
        // Q is rotated once into the cache's stored basis (K_rot = H K_latent); K rows stay K_rot and
        // the output is rotated back once per head after the attention sums. See h256_rot_reg16_*.
        const int lane = tid & 31, wq = tid >> 5;
        const float* qb = q + ((size_t) t * H + hb) * 576;
#pragma unroll
        for (int r = wq; r < 32; r += 8) {
            const float* qh = qb + (size_t) r * 576;
            float v[16];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float4 u = *(const float4*) (qh + lane * 16 + 4 * j);
                v[4 * j] = u.x; v[4 * j + 1] = u.y; v[4 * j + 2] = u.z; v[4 * j + 3] = u.w;
            }
            h256_rot_reg16_contig_(v, lane);
            __half2* dst = (__half2*) (Qs + r * kFlLd + lane * 16);
#pragma unroll
            for (int j = 0; j < 8; ++j) dst[j] = __floats2half2_rn(v[2 * j], v[2 * j + 1]);
            const float2 rt = *(const float2*) (qh + 512 + 2 * lane);
            *(__half2*) (Qs + r * kFlLd + 512 + 2 * lane) = __floats2half2_rn(rt.x, rt.y);
        }
    } else {
        for (int i = tid; i < 32 * 576; i += 256) {
            const int r = i / 576, d = i % 576;
            Qs[r * kFlLd + d] = __float2half_rn(q[((size_t) t * H + hb + r) * 576 + d]);
        }
    }
    if (tid < 32) {
        mrow[tid] = sinks ? sinks[hb + tid] : -INFINITY;
        lrow[tid] = sinks ? 1.0f : 0.0f;   // (the sink's term: exp(sink - sink))
    }
    rmap[tid] = (float) (tid >> 4);
    __syncthreads();
    wm::fragment<wm::accumulator, 16, 16, 16, float> frow;
    wm::load_matrix_sync(frow, rmap, 16, wm::mem_row_major);
    wm::fragment<wm::accumulator, 16, 16, 16, float> ov[2][4];
#pragma unroll
    for (int mi = 0; mi < 2; ++mi)
#pragma unroll
        for (int nj = 0; nj < 4; ++nj) wm::fill_fragment(ov[mi][nj], 0.0f);
    const int ti = wp & 3, kh = wp >> 2, smi = ti >> 1, sni = ti & 1;
    // (the next 32 rows' bytes fetched into registers while this tile's sums run: 9 words a thread, a Q8 word its 8
    //  int8 values and their block's scale, dequantized as it is stored)
    uint4 pre[9];
    auto fetch = [&](int kf) {
        if constexpr (FMT >= 2) return;   // (4-bit rows are dequantized in store(kf), no prefetch bytes)
        const int ntf = min(32, n - kf);
#pragma unroll
        for (int j = 0; j < 9; ++j) {
            const int i = tid + 256 * j, r = i / 72, w = i % 72;
            uint4 u = make_uint4(0u, 0u, 0u, 0u);
            if (r < ntf) {
                const int p = kl ? kl[kf + r] : lo + kf + r, row = ring > 0 ? p % ring : p;
                if constexpr (FMT == 0) {
                    u = ((const uint4*) cache_v)[(size_t) row * 72 + w];
                } else {
                    const uint8_t* rp = (const uint8_t*) cache_v + (size_t) row * rb;
                    if (w < 64) {
                        const uint2 b = *(const uint2*) (rp + 8 * w);
                        u.x = b.x;
                        u.y = b.y;
                        u.z = *(const uint16_t*) (rp + 512 + 2 * (w >> 2));
                    } else {
                        u = *(const uint4*) (rp + 544 + 16 * (w - 64));
                    }
                }
            }
            pre[j] = u;
        }
    };
    auto store = [&](int kf) {
        if constexpr (FMT >= 2) {
            // Warp-per-row dequant into K_rot (no inverse H256: the Q/O basis shift above/below
            // already accounts for the rotation). No per-row block barriers, no q4 scratch.
            const int ntf = min(32, n - kf);
            const uint8_t* base = (const uint8_t*) cache_v;
            const int lane = tid & 31, wq = tid >> 5;
#pragma unroll
            for (int r = wq; r < 32; r += 8) {
                __half* kr = Ks + r * kFlLd;
                if (r < ntf) {
                    const int p = kl ? kl[kf + r] : lo + kf + r;
                    const int row = ring > 0 ? p % ring : p;
                    const uint8_t* rp = base + (size_t) row * rb;
                    __half2* dst = (__half2*) (kr + lane * 16);
                    if constexpr (FMT == 2) {
                        __half2 hv[8];
                        kv4_deq_row_reg16_h2_(rp, hv, lane);
#pragma unroll
                        for (int j = 0; j < 8; ++j) dst[j] = hv[j];
                    } else {
                        float v[16];
                        kv4_deq_row_reg16_<FMT>(rp, v, lane);
#pragma unroll
                        for (int j = 0; j < 8; ++j) dst[j] = __floats2half2_rn(v[2 * j], v[2 * j + 1]);
                    }
                    if (lane < 8) *(uint4*) (kr + 512 + lane * 8) = *(const uint4*) (rp + 272 + lane * 16);
                } else {
                    __half2* dst = (__half2*) (kr + lane * 16);
#pragma unroll
                    for (int j = 0; j < 8; ++j) dst[j] = __floats2half2_rn(0.0f, 0.0f);
                    if (lane < 8) *(uint4*) (kr + 512 + lane * 8) = make_uint4(0u, 0u, 0u, 0u);
                }
            }
        } else {
#pragma unroll
            for (int j = 0; j < 9; ++j) {
                const int i = tid + 256 * j, r = i / 72, w = i % 72;
                uint4 u = pre[j];
                if constexpr (FMT == 1) {
                    if (w < 64) {
                        const float d = __half2float(__ushort_as_half((uint16_t) u.z));
                        const uint32_t bw[2] = {u.x, u.y};
                        __half2 o[4];
#pragma unroll
                        for (int c = 0; c < 4; ++c)
                            o[c] = __floats2half2_rn(d * (float) (int8_t) ((bw[c >> 1] >> (16 * (c & 1))) & 0xff),
                                                     d * (float) (int8_t) ((bw[c >> 1] >> (16 * (c & 1) + 8)) & 0xff));
                        u = *(const uint4*) o;
                    }
                }
                *((uint4*) (Ks + r * kFlLd) + w) = u;
            }
        }
    };
    fetch(0);
    for (int k0 = 0; k0 < n; k0 += 32) {
        const int nt = min(32, n - k0);
        store(k0);
        __syncthreads();
        if (k0 + 32 < n) fetch(k0 + 32);
        {   // the scores: warp (tile ti, half kh of the 36 k-steps)
            wm::fragment<wm::accumulator, 16, 16, 16, float> sc;
            wm::fill_fragment(sc, 0.0f);
#pragma unroll 6
            for (int j = 0; j < 18; ++j) {
                const int d0 = 16 * (kh * 18 + j);
                wm::fragment<wm::matrix_a, 16, 16, 16, __half, wm::row_major> fa;
                wm::fragment<wm::matrix_b, 16, 16, 16, __half, wm::col_major> fb;
                wm::load_matrix_sync(fa, Qs + smi * 16 * kFlLd + d0, kFlLd);
                wm::load_matrix_sync(fb, Ks + sni * 16 * kFlLd + d0, kFlLd);
                wm::mma_sync(sc, fa, fb, sc);
            }
            wm::store_matrix_sync(Sp + (kh * 4 + ti) * 256, sc, 16, wm::mem_row_major);
        }
        __syncthreads();
        {   // thread (row tid / 8, keys 4 (tid % 8) .. + 4): the online softmax
            const int r = tid >> 3, c0 = (tid & 7) * 4, mi = r >> 4, rr = r & 15;
            float v[4], mx = -INFINITY;
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                const int key = c0 + c, tt = mi * 2 + (key >> 4), at = rr * 16 + (key & 15);
                const float sv = (Sp[tt * 256 + at] + Sp[(4 + tt) * 256 + at]) * scale;
                v[c] = key < nt ? sv : -INFINITY;
                mx = fmaxf(mx, v[c]);
            }
#pragma unroll
            for (int o = 4; o >= 1; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
            const float m_old = mrow[r], m_new = fmaxf(m_old, mx);
            const float alpha = m_old == m_new ? 1.0f : expf(m_old - m_new);
            float sum = 0.0f;
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                const float pv = v[c] == -INFINITY ? 0.0f : expf(v[c] - m_new);
                sum += pv;
                Ps[r * kFlLdP + c0 + c] = __float2half_rn(pv);
            }
#pragma unroll
            for (int o = 4; o >= 1; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
            __syncwarp();
            if ((tid & 7) == 0) {
                mrow[r] = m_new;
                lrow[r] = lrow[r] * alpha + sum;
                arow[r] = alpha;
            }
        }
        __syncthreads();
#pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
#pragma unroll
            for (int nj = 0; nj < 4; ++nj)
                for (int i = 0; i < ov[mi][nj].num_elements; ++i) ov[mi][nj].x[i] *= arow[mi * 16 + (int) frow.x[i]];
#pragma unroll
            for (int kk = 0; kk < 2; ++kk) {
                wm::fragment<wm::matrix_a, 16, 16, 16, __half, wm::row_major> pa;
                wm::load_matrix_sync(pa, Ps + mi * 16 * kFlLdP + kk * 16, kFlLdP);
#pragma unroll
                for (int nj = 0; nj < 4; ++nj) {
                    wm::fragment<wm::matrix_b, 16, 16, 16, __half, wm::row_major> vb;
                    wm::load_matrix_sync(vb, Ks + kk * 16 * kFlLd + (wp * 4 + nj) * 16, kFlLd);
                    wm::mma_sync(ov[mi][nj], pa, vb, ov[mi][nj]);
                }
            }
        }
        __syncthreads();   // (Ks, Ps: the next keys')
    }
    if constexpr (FMT >= 2) {
        float* Osh = (float*) smem;   // [32][512] reuses Qs+Ks after the key loop
#pragma unroll
        for (int mi = 0; mi < 2; ++mi)
#pragma unroll
            for (int nj = 0; nj < 4; ++nj) {
                for (int i = 0; i < ov[mi][nj].num_elements; ++i) {
                    const float l = lrow[mi * 16 + (int) frow.x[i]];
                    ov[mi][nj].x[i] = l > 0.0f ? ov[mi][nj].x[i] / l : 0.0f;
                }
                wm::store_matrix_sync(Osh + (size_t) (mi * 16) * 512 + (wp * 4 + nj) * 16, ov[mi][nj], 512,
                                      wm::mem_row_major);
            }
        __syncthreads();
        const int lane = tid & 31;
#pragma unroll
        for (int r = wp; r < 32; r += 8) {
            float v[16];
            const float* row = Osh + (size_t) r * 512;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float4 u = *(const float4*) (row + lane * 16 + 4 * j);
                v[4 * j] = u.x; v[4 * j + 1] = u.y; v[4 * j + 2] = u.z; v[4 * j + 3] = u.w;
            }
            h256_rot_reg16_contig_(v, lane);
            float* dst = out + ((size_t) t * H + hb + r) * 512 + lane * 16;
#pragma unroll
            for (int j = 0; j < 4; ++j)
                *(float4*) (dst + 4 * j) = make_float4(v[4 * j], v[4 * j + 1], v[4 * j + 2], v[4 * j + 3]);
        }
    } else {
#pragma unroll
    for (int mi = 0; mi < 2; ++mi)
#pragma unroll
        for (int nj = 0; nj < 4; ++nj) {
            for (int i = 0; i < ov[mi][nj].num_elements; ++i) {
                const float l = lrow[mi * 16 + (int) frow.x[i]];
                ov[mi][nj].x[i] = l > 0.0f ? ov[mi][nj].x[i] / l : 0.0f;
            }
            wm::store_matrix_sync(out + ((size_t) t * H + hb + mi * 16) * 512 + (wp * 4 + nj) * 16, ov[mi][nj], 512,
                                  wm::mem_row_major);
        }
    }
}
// Multi-token causal/SWA FlashAttention for TP splits where H divides 32 (H = 4, 8, 16, 32): packs B = 32 / H
// consecutive tokens into one 32-row WMMA tile so all B tokens share each KV tile load (8x less KV DRAM traffic at H=4).
template <bool Q8>
__global__ void __launch_bounds__(256)
attn_flash_mt_kernel(const float* __restrict__ q, int T, int H, const void* __restrict__ cache_v, int ring, int rb,
                     const int* __restrict__ pos, int window, float scale, const float* __restrict__ sinks,
                     float* __restrict__ out) {
    namespace wm = nvcuda::wmma;
    extern __shared__ __align__(128) uint8_t smem[];
    __half* Qs = (__half*) smem;                     // [32][kFlLd]
    __half* Ks = Qs + 32 * kFlLd;                    // [32][kFlLd]
    float* Sp = (float*) (Ks + 32 * kFlLd);          // [2 halves of K][4 tiles][256]
    __half* Ps = (__half*) (Sp + 8 * 256);           // [32][kFlLdP]
    float* mrow = (float*) (Ps + 32 * kFlLdP);
    float* lrow = mrow + 32;
    float* arow = lrow + 32;
    float* rmap = arow + 32;                         // [16][16]
    __shared__ int s_lo[8], s_pos[8], s_lomin, s_n;

    const int B = 32 / H;
    const int t0 = blockIdx.y * B;
    const int nb = min(B, T - t0);
    const int tid = threadIdx.x, wp = tid >> 5;
    if (tid < B) {
        if (tid < nb) {
            const int p = pos[t0 + tid];
            s_pos[tid] = p;
            s_lo[tid] = window > 0 ? max(0, p - window + 1) : 0;
        } else {
            s_pos[tid] = -1;
            s_lo[tid] = 0x7fffffff;
        }
    }
    __syncthreads();
    if (tid == 0) {
        int lo_m = s_lo[0], p_m = s_pos[0];
        for (int b = 1; b < nb; ++b) {
            lo_m = min(lo_m, s_lo[b]);
            p_m = max(p_m, s_pos[b]);
        }
        s_lomin = lo_m;
        s_n = max(0, p_m - lo_m + 1);
    }
    for (int i = tid; i < 32 * 576; i += 256) {
        const int r = i / 576, d = i % 576, bt = r / H, hr = r % H;
        Qs[r * kFlLd + d] = (bt < nb) ? __float2half_rn(q[((size_t) (t0 + bt) * H + hr) * 576 + d]) : __float2half(0.0f);
    }
    if (tid < 32) {
        const int bt = tid / H, hr = tid % H;
        mrow[tid] = (bt < nb && sinks) ? sinks[hr] : -INFINITY;
        lrow[tid] = (bt < nb && sinks) ? 1.0f : 0.0f;
    }
    rmap[tid] = (float) (tid >> 4);
    __syncthreads();

    const int lo_min = s_lomin, n = s_n;
    wm::fragment<wm::accumulator, 16, 16, 16, float> frow;
    wm::load_matrix_sync(frow, rmap, 16, wm::mem_row_major);
    wm::fragment<wm::accumulator, 16, 16, 16, float> ov[2][4];
#pragma unroll
    for (int mi = 0; mi < 2; ++mi)
#pragma unroll
        for (int nj = 0; nj < 4; ++nj) wm::fill_fragment(ov[mi][nj], 0.0f);
    const int ti = wp & 3, kh = wp >> 2, smi = ti >> 1, sni = ti & 1;

    uint4 pre[9];
    auto fetch = [&](int kf) {
        const int ntf = min(32, n - kf);
#pragma unroll
        for (int j = 0; j < 9; ++j) {
            const int i = tid + 256 * j, r = i / 72, w = i % 72;
            uint4 u = make_uint4(0u, 0u, 0u, 0u);
            if (r < ntf) {
                const int p = lo_min + kf + r, row = ring > 0 ? p % ring : p;
                if (!Q8) {
                    u = ((const uint4*) cache_v)[(size_t) row * 72 + w];
                } else {
                    const uint8_t* rp = (const uint8_t*) cache_v + (size_t) row * rb;
                    if (w < 64) {
                        const uint2 b = *(const uint2*) (rp + 8 * w);
                        u.x = b.x;
                        u.y = b.y;
                        u.z = *(const uint16_t*) (rp + 512 + 2 * (w >> 2));
                    } else {
                        u = *(const uint4*) (rp + 544 + 16 * (w - 64));
                    }
                }
            }
            pre[j] = u;
        }
    };
    auto store = [&]() {
#pragma unroll
        for (int j = 0; j < 9; ++j) {
            const int i = tid + 256 * j, r = i / 72, w = i % 72;
            uint4 u = pre[j];
            if (Q8 && w < 64) {
                const float d = __half2float(__ushort_as_half((uint16_t) u.z));
                const uint32_t bw[2] = {u.x, u.y};
                __half2 o[4];
#pragma unroll
                for (int c = 0; c < 4; ++c)
                    o[c] = __floats2half2_rn(d * (float) (int8_t) ((bw[c >> 1] >> (16 * (c & 1))) & 0xff),
                                             d * (float) (int8_t) ((bw[c >> 1] >> (16 * (c & 1) + 8)) & 0xff));
                u = *(const uint4*) o;
            }
            *((uint4*) (Ks + r * kFlLd) + w) = u;
        }
    };
    if (n > 0) fetch(0);
    for (int k0 = 0; k0 < n; k0 += 32) {
        const int nt = min(32, n - k0);
        store();
        __syncthreads();
        if (k0 + 32 < n) fetch(k0 + 32);
        {
            wm::fragment<wm::accumulator, 16, 16, 16, float> sc;
            wm::fill_fragment(sc, 0.0f);
#pragma unroll 6
            for (int j = 0; j < 18; ++j) {
                const int d0 = 16 * (kh * 18 + j);
                wm::fragment<wm::matrix_a, 16, 16, 16, __half, wm::row_major> fa;
                wm::fragment<wm::matrix_b, 16, 16, 16, __half, wm::col_major> fb;
                wm::load_matrix_sync(fa, Qs + smi * 16 * kFlLd + d0, kFlLd);
                wm::load_matrix_sync(fb, Ks + sni * 16 * kFlLd + d0, kFlLd);
                wm::mma_sync(sc, fa, fb, sc);
            }
            wm::store_matrix_sync(Sp + (kh * 4 + ti) * 256, sc, 16, wm::mem_row_major);
        }
        __syncthreads();
        {
            const int r = tid >> 3, c0 = (tid & 7) * 4, mi = r >> 4, rr = r & 15;
            const int bt = r / H, lo_t = s_lo[bt], pos_t = s_pos[bt];
            float v[4], mx = -INFINITY;
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                const int key = c0 + c, kp = lo_min + k0 + key;
                const int tt = mi * 2 + (key >> 4), at = rr * 16 + (key & 15);
                const float sv = (Sp[tt * 256 + at] + Sp[(4 + tt) * 256 + at]) * scale;
                const bool ok = (bt < nb) && (key < nt) && (kp >= lo_t) && (kp <= pos_t);
                v[c] = ok ? sv : -INFINITY;
                mx = fmaxf(mx, v[c]);
            }
#pragma unroll
            for (int o = 4; o >= 1; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
            const float m_old = mrow[r], m_new = fmaxf(m_old, mx);
            const float alpha = (m_old == m_new || m_old == -INFINITY) ? 1.0f : expf(m_old - m_new);
            float sum = 0.0f;
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                const float pv = (v[c] == -INFINITY || m_new == -INFINITY) ? 0.0f : expf(v[c] - m_new);
                sum += pv;
                Ps[r * kFlLdP + c0 + c] = __float2half_rn(pv);
            }
#pragma unroll
            for (int o = 4; o >= 1; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
            __syncwarp();
            if ((tid & 7) == 0) {
                mrow[r] = m_new;
                lrow[r] = lrow[r] * alpha + sum;
                arow[r] = alpha;
            }
        }
        __syncthreads();
#pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
#pragma unroll
            for (int nj = 0; nj < 4; ++nj)
                for (int i = 0; i < ov[mi][nj].num_elements; ++i) ov[mi][nj].x[i] *= arow[mi * 16 + (int) frow.x[i]];
#pragma unroll
            for (int kk = 0; kk < 2; ++kk) {
                wm::fragment<wm::matrix_a, 16, 16, 16, __half, wm::row_major> pa;
                wm::load_matrix_sync(pa, Ps + mi * 16 * kFlLdP + kk * 16, kFlLdP);
#pragma unroll
                for (int nj = 0; nj < 4; ++nj) {
                    wm::fragment<wm::matrix_b, 16, 16, 16, __half, wm::row_major> vb;
                    wm::load_matrix_sync(vb, Ks + kk * 16 * kFlLd + (wp * 4 + nj) * 16, kFlLd);
                    wm::mma_sync(ov[mi][nj], pa, vb, ov[mi][nj]);
                }
            }
        }
        __syncthreads();
    }
    if (nb == B) {
#pragma unroll
        for (int mi = 0; mi < 2; ++mi)
#pragma unroll
            for (int nj = 0; nj < 4; ++nj) {
                for (int i = 0; i < ov[mi][nj].num_elements; ++i) {
                    const float l = lrow[mi * 16 + (int) frow.x[i]];
                    ov[mi][nj].x[i] = l > 0.0f ? ov[mi][nj].x[i] / l : 0.0f;
                }
                wm::store_matrix_sync(out + ((size_t) t0 * H + mi * 16) * 512 + (wp * 4 + nj) * 16, ov[mi][nj], 512,
                                      wm::mem_row_major);
            }
    } else {
        float* Os = (float*) smem;   // 32 * 512 * 4 = 64 KB <= kFlSmem (82 KB)
#pragma unroll
        for (int mi = 0; mi < 2; ++mi)
#pragma unroll
            for (int nj = 0; nj < 4; ++nj) {
                for (int i = 0; i < ov[mi][nj].num_elements; ++i) {
                    const float l = lrow[mi * 16 + (int) frow.x[i]];
                    ov[mi][nj].x[i] = l > 0.0f ? ov[mi][nj].x[i] / l : 0.0f;
                }
                wm::store_matrix_sync(Os + mi * 16 * 512 + (wp * 4 + nj) * 16, ov[mi][nj], 512, wm::mem_row_major);
            }
        __syncthreads();
        const int n_rows = nb * H;
        for (int i = tid; i < n_rows * 512; i += 256) out[(size_t) t0 * H * 512 + i] = Os[i];
    }
}
#endif
// a block a (t, head): the chunks merged with the sink, 512 threads (a value dim each)
__global__ void attn_combine_kernel(int T, int H, int nchunk, int kc, const int* __restrict__ nk,
                                    const float* __restrict__ sinks, const float* __restrict__ ws,
                                    float* __restrict__ out, const Q8Out q8, int mt_extra = 0) {
    const int h = blockIdx.x, d = threadIdx.x;
    constexpr int kCombS = 128;
    __shared__ float s_m[kCombS], s_l[kCombS];
    for (int t = (int) blockIdx.y; t < T; t += (int) gridDim.y) {
        const int used = min(nchunk, (nk[t] + mt_extra + kc - 1) / kc);
        const float* base = ws + ((size_t) t * H + h) * nchunk * (512 + 2);
        float M = sinks ? sinks[h] : -INFINITY;
        float den, num = 0.0f;
        if (used <= kCombS && (int) blockDim.x >= kCombS) {
            if (d < used) {
                s_m[d] = base[(size_t) d * 514];
                s_l[d] = base[(size_t) d * 514 + 1];
            }
            __syncthreads();
            for (int c = 0; c < used; ++c) M = fmaxf(M, s_m[c]);
            den = sinks ? expf(sinks[h] - M) : 0.0f;
            __syncthreads();
            if (d < used) s_m[d] = s_m[d] == -INFINITY ? -INFINITY : expf(s_m[d] - M);
            __syncthreads();
#pragma unroll 4
            for (int c = 0; c < used; ++c) {
                const float f = s_m[c];
                if (f == -INFINITY) continue;
                den += s_l[c] * f;
                num += base[(size_t) c * 514 + 2 + d] * f;
            }
        } else {
            for (int c = 0; c < used; ++c) M = fmaxf(M, base[(size_t) c * 514]);
            den = sinks ? expf(sinks[h] - M) : 0.0f;
            for (int c = 0; c < used; ++c) {
                const float* o = base + (size_t) c * 514;
                if (o[0] == -INFINITY) continue;
                const float f = expf(o[0] - M);
                den += o[1] * f;
                num += o[2 + d] * f;
            }
        }
        const float o = den > 0.0f ? num / den : 0.0f;
        out[((size_t) t * H + h) * 512 + d] = o;
        // (q8_heads' rows for the 512 values a head: row h T + t)
        if (q8.q != nullptr) q8_put(o, ((size_t) h * T + t) * 512 + d, q8);
        if (t + (int) gridDim.y < T) __syncthreads();
    }
}

// ---------------------------------------------------------------- elementwise
__global__ void sigmoid_mul_kernel(float* x, const float* g, size_t n, const Q8Out q8) {
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {   // (n a multiple of 32 with q8: a warp's lanes together)
        const float o = x[i] * sigmoidf_(g[i]);
        x[i] = o;
        if (q8.q != nullptr) q8_put(o, i, q8);
    }
}
__global__ void __launch_bounds__(256)
sigmoid_mul_vec4_kernel(float* __restrict__ x, const float* __restrict__ g, size_t n4, float* __restrict__ amax_out) {
    __shared__ float sm[8];
    const int tid = threadIdx.x, wp = tid >> 5, lane = tid & 31;
    float am = 0.0f;
    for (size_t i = (size_t) blockIdx.x * blockDim.x + tid; i < n4; i += (size_t) gridDim.x * blockDim.x) {
        float4 xv = ((float4*) x)[i];
        const float4 gv = ((const float4*) g)[i];
        xv.x *= sigmoidf_(gv.x);
        xv.y *= sigmoidf_(gv.y);
        xv.z *= sigmoidf_(gv.z);
        xv.w *= sigmoidf_(gv.w);
        ((float4*) x)[i] = xv;
        if (amax_out) am = fmaxf(am, fmaxf(fmaxf(fabsf(xv.x), fabsf(xv.y)), fmaxf(fabsf(xv.z), fabsf(xv.w))));
    }
    if (amax_out) {
        am = warp_max(am);
        if (lane == 0) sm[wp] = am;
        __syncthreads();
        if (tid == 0) {
            float a = sm[0];
#pragma unroll
            for (int w = 1; w < 8; ++w) a = fmaxf(a, sm[w]);
            atomicMax((int*) amax_out, __float_as_int(a));
        }
    }
}
__global__ void __launch_bounds__(256)
sigmoid_mul_f16_to_f32_vec4_kernel(const uint16_t* __restrict__ x16, const float* __restrict__ g,
                                   float* __restrict__ out, size_t n4, float* __restrict__ amax_out) {
    __shared__ float sm[8];
    const int tid = threadIdx.x, wp = tid >> 5, lane = tid & 31;
    float am = 0.0f;
    const uint2* src = (const uint2*) x16;
    const float4* gp = (const float4*) g;
    float4* dst = (float4*) out;
    for (size_t i = (size_t) blockIdx.x * blockDim.x + tid; i < n4; i += (size_t) gridDim.x * blockDim.x) {
        const uint2 u = src[i];
        const __half2 h0 = *(const __half2*) &u.x;
        const __half2 h1 = *(const __half2*) &u.y;
        const float4 gv = gp[i];
        float4 o;
        o.x = __low2float(h0) * sigmoidf_(gv.x);
        o.y = __high2float(h0) * sigmoidf_(gv.y);
        o.z = __low2float(h1) * sigmoidf_(gv.z);
        o.w = __high2float(h1) * sigmoidf_(gv.w);
        dst[i] = o;
        if (amax_out) am = fmaxf(am, fmaxf(fmaxf(fabsf(o.x), fabsf(o.y)), fmaxf(fabsf(o.z), fabsf(o.w))));
    }
    if (amax_out) {
        am = warp_max(am);
        if (lane == 0) sm[wp] = am;
        __syncthreads();
        if (tid == 0) {
            float a = sm[0];
#pragma unroll
            for (int w = 1; w < 8; ++w) a = fmaxf(a, sm[w]);
            atomicMax((int*) amax_out, __float_as_int(a));
        }
    }
}
__global__ void swiglu_kernel(const float* g, const float* u, size_t ldg, int n, float* h, size_t ldh, size_t total,
                              const Q8Out q8) {
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    const size_t r = i / n, c = i % n;
    const float gv = g[r * ldg + c];
    const float o = gv / (1.0f + expf(-gv)) * u[r * ldg + c];
    h[r * ldh + c] = o;
    if (q8.q != nullptr) q8_put(o, i, q8);   // (n a multiple of 32: row r's block c / 32)
}
// Matches swiglu_vec4_kernel's __expf(-gv) bit-for-bit while emitting Q8Out in the same launch.
__global__ void __launch_bounds__(256)
swiglu_fast_q8_kernel(const float* __restrict__ g, const float* __restrict__ u, float* __restrict__ h, size_t total,
                      const Q8Out q8) {
    const size_t i = (size_t) blockIdx.x * 256 + threadIdx.x;
    if (i >= total) return;
    const float gv = g[i];
    const float o = gv / (1.0f + __expf(-gv)) * u[i];
    h[i] = o;
    if (q8.q != nullptr) q8_put(o, i, q8);
}
__global__ void __launch_bounds__(256)
swiglu_vec4_kernel(const float* __restrict__ g, const float* __restrict__ u, float* __restrict__ h, size_t n4,
                   float* __restrict__ amax_out) {
    __shared__ float sm[8];
    const int tid = threadIdx.x, wp = tid >> 5, lane = tid & 31;
    float am = 0.0f;
    const float4* gp = (const float4*) g;
    const float4* up = (const float4*) u;
    float4* hp = (float4*) h;
    for (size_t i = (size_t) blockIdx.x * blockDim.x + tid; i < n4; i += (size_t) gridDim.x * blockDim.x) {
        const float4 gv = gp[i], uv = up[i];
        float4 o;
        o.x = gv.x / (1.0f + __expf(-gv.x)) * uv.x;
        o.y = gv.y / (1.0f + __expf(-gv.y)) * uv.y;
        o.z = gv.z / (1.0f + __expf(-gv.z)) * uv.z;
        o.w = gv.w / (1.0f + __expf(-gv.w)) * uv.w;
        hp[i] = o;
        if (amax_out) am = fmaxf(am, fmaxf(fmaxf(fabsf(o.x), fabsf(o.y)), fmaxf(fabsf(o.z), fabsf(o.w))));
    }
    if (amax_out) {
        am = warp_max(am);
        if (lane == 0) sm[wp] = am;
        __syncthreads();
        if (tid == 0) {
            float a = sm[0];
#pragma unroll
            for (int w = 1; w < 8; ++w) a = fmaxf(a, sm[w]);
            atomicMax((int*) amax_out, __float_as_int(a));
        }
    }
}
__global__ void add_kernel(float* y, const float* x, size_t n) {
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] += x[i];
}
__global__ void __launch_bounds__(256) add_vec4_kernel(float* __restrict__ y, const float* __restrict__ x, size_t n4) {
    float4* yp = (float4*) y;
    const float4* xp = (const float4*) x;
    for (size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x; i < n4; i += (size_t) gridDim.x * blockDim.x) {
        float4 a = yp[i];
        const float4 b = xp[i];
        a.x += b.x; a.y += b.y; a.z += b.z; a.w += b.w;
        yp[i] = a;
    }
}
__global__ void addmul_kernel(float* y, const float* x, const float* w, size_t n) {
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] += x[i] * w[i];
}

// ---------------------------------------------------------------- the router and the experts' bookkeeping
// a block (1024 threads) a token: n_exp <= 1024 candidates (sigmoid + bias, the index) bitonic-sorted in shared memory
// (larger first, ties: the lower index), the first n_used the picks
__global__ void __launch_bounds__(1024) router_kernel(const float* __restrict__ logits, int n_exp,
                                                      const float* __restrict__ bias, int n_used, int norm, float scale,
                                                      int* __restrict__ ids, float* __restrict__ wout) {
    __shared__ float sv[1024], sp[1024];
    __shared__ int si[1024];
    const int t = blockIdx.x, i = threadIdx.x;
    const float* lr = logits + (size_t) t * n_exp;
    if (i < n_exp) {
        const float p = sigmoidf_(lr[i]);
        sp[i] = p;
        sv[i] = p + (bias ? bias[i] : 0.0f);
        si[i] = i;
    } else {
        sv[i] = -INFINITY;
        si[i] = 0x7fffffff;
    }
    __syncthreads();
    for (int k = 2; k <= 1024; k <<= 1)
        for (int j = k >> 1; j > 0; j >>= 1) {
            const int ixj = i ^ j;
            if (ixj > i) {
                const float a = sv[i], b = sv[ixj];
                const int ia = si[i], ib = si[ixj];
                // "first" in the descending order: larger value, then lower index
                const bool b_first = b > a || (b == a && ib < ia);
                const bool desc = (i & k) == 0;
                if (desc ? b_first : !b_first) {
                    sv[i] = b;
                    sv[ixj] = a;
                    si[i] = ib;
                    si[ixj] = ia;
                }
            }
            __syncthreads();
        }
    if (i < 32) {
        const float p = i < n_used ? sp[si[i]] : 0.0f;
        const float sum = warp_sum(p);
        const float den = norm ? fmaxf(sum, 6.103515625e-5f) : 1.0f;
        if (i < n_used) {
            ids[(size_t) t * n_used + i] = si[i];
            wout[(size_t) t * n_used + i] = p / den * scale;
        }
    }
}
// ... a warp a token: each lane holds every 32nd candidate in registers, n_used rounds of a warp-wide argmax (larger value,
// then the lower index - the sort's order) pick them; the weights summed as above (pick r in lane r)
template <int PER>
__global__ void __launch_bounds__(32) router_warp_kernel(const float* __restrict__ logits, int n_exp,
                                                        const float* __restrict__ bias, int n_used, int norm,
                                                        float scale, int* __restrict__ ids, float* __restrict__ wout) {
    const int t = blockIdx.x, lane = threadIdx.x;
    const float* lr = logits + (size_t) t * n_exp;
    float v[PER];
#pragma unroll
    for (int k = 0; k < PER; ++k) {
        const int i = lane + 32 * k;
        v[k] = i < n_exp ? sigmoidf_(lr[i]) + (bias ? bias[i] : 0.0f) : -INFINITY;
    }
    int mine = -1;   // (the pick this lane reports: round `lane`'s)
    for (int r = 0; r < n_used; ++r) {
        float bv = -INFINITY;
        int bi = 0x7fffffff;
#pragma unroll
        for (int k = 0; k < PER; ++k) {
            const int i = lane + 32 * k;
            if (v[k] > bv || (v[k] == bv && i < bi)) {
                bv = v[k];
                bi = i;
            }
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
            const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
            if (ov > bv || (ov == bv && oi < bi)) {
                bv = ov;
                bi = oi;
            }
        }
        if ((bi & 31) == lane) {
#pragma unroll
            for (int k = 0; k < PER; ++k)
                if (lane + 32 * k == bi) v[k] = -INFINITY;
        }
        if (lane == r) mine = bi;
    }
    const float p = lane < n_used ? sigmoidf_(lr[mine]) : 0.0f;
    const float sum = warp_sum(p);
    const float den = norm ? fmaxf(sum, 6.103515625e-5f) : 1.0f;
    if (lane < n_used) {
        ids[(size_t) t * n_used + lane] = mine;
        wout[(size_t) t * n_used + lane] = p / den * scale;
    }
}
// ... 512 candidates at most, 16 picks at most: a thread a candidate, each warp sorting its 32 (a register bitonic
// sort, larger first, then the lower index), the warps' top 16s merged pairwise (16 lists, 8, 4, 2, 1) - the same picks
// in the same order, the weights summed as above
__device__ __forceinline__ bool rk_before(float av, int ai, float bv, int bi) { return av > bv || (av == bv && ai < bi); }
__device__ __forceinline__ void rk_step(float& v, int& i, int j, bool up, int lane) {
    const float pv = __shfl_xor_sync(0xffffffffu, v, j);
    const int pi = __shfl_xor_sync(0xffffffffu, i, j);
    const bool lower = (lane & j) == 0, pb = rk_before(pv, pi, v, i);
    if (lower == up ? pb : !pb) {
        v = pv;
        i = pi;
    }
}
__global__ void __launch_bounds__(512) router_bitonic_kernel(const float* __restrict__ logits, int n_exp,
                                                             const float* __restrict__ bias, int n_used, int norm,
                                                             float scale, int* __restrict__ ids, float* __restrict__ wout) {
    __shared__ float lv[16][16];
    __shared__ int li[16][16];
    const int t = blockIdx.x, e = threadIdx.x, w = e >> 5, lane = e & 31;
    const float* lr = logits + (size_t) t * n_exp;
    float v = e < n_exp ? sigmoidf_(lr[e]) + (bias ? bias[e] : 0.0f) : -INFINITY;
    int i = e < n_exp ? e : 0x7fffffff;
    for (int k = 2; k <= 32; k <<= 1)
        for (int j = k >> 1; j > 0; j >>= 1) rk_step(v, i, j, (lane & k) == 0, lane);
    if (lane < 16) {
        lv[w][lane] = v;
        li[w][lane] = i;
    }
    __syncthreads();
    for (int lists = 16; lists > 1; lists >>= 1) {
        // warp q < lists / 2 merges lists 2q and 2q + 1: the first ascending, the second reversed - a bitonic 32
        float mv = -INFINITY;
        int mi = 0x7fffffff;
        if (w < lists / 2) {
            mv = lane < 16 ? lv[2 * w][lane] : lv[2 * w + 1][31 - lane];
            mi = lane < 16 ? li[2 * w][lane] : li[2 * w + 1][31 - lane];
            for (int j = 16; j > 0; j >>= 1) rk_step(mv, mi, j, true, lane);
        }
        __syncthreads();
        if (w < lists / 2 && lane < 16) {
            lv[w][lane] = mv;
            li[w][lane] = mi;
        }
        __syncthreads();
    }
    if (w == 0) {
        const int pick = lane < n_used ? li[0][lane] : 0;
        const float p = lane < n_used ? sigmoidf_(lr[pick]) : 0.0f;
        const float sum = warp_sum(p);
        const float den = norm ? fmaxf(sum, 6.103515625e-5f) : 1.0f;
        if (lane < n_used) {
            ids[(size_t) t * n_used + lane] = pick;
            wout[(size_t) t * n_used + lane] = p / den * scale;
        }
    }
}
// one thread (a window has at most 16 x 16 entries): counting sort of the entries by expert
__global__ void group_kernel(const int* __restrict__ ids, int T, int n_used, int n_exp, const uint8_t* base,
                             size_t stride, unsigned long long* grp_ptr, int* grp_start, int* grp_ent, int* n_groups,
                             const int* __restrict__ slot, float* __restrict__ w,
                             const unsigned long long* __restrict__ eptr, const int* __restrict__ who) {
    __shared__ int cnt[1024], at[1024];
    // (an entry left out: the CPU lane's - who's flag, else no blob in eptr, else no slot)
    auto out_of = [&](int i, int e) { return who ? who[i] != 0 : eptr ? eptr[e] == 0ull : slot && slot[e] < 0; };
    for (int e = threadIdx.x; e < n_exp; e += blockDim.x) cnt[e] = 0;
    __syncthreads();
    if (threadIdx.x != 0) return;
    for (int t = 0; t < T; ++t)
        for (int j = 0; j < n_used; ++j) {
            const int e = ids[t * n_used + j];
            if (out_of(t * n_used + j, e)) w[t * n_used + j] = 0.0f;   // (the CPU lane's)
            else ++cnt[e];
        }
    int g = 0, off = 0;
    for (int e = 0; e < n_exp; ++e) {
        at[e] = off;
        if (cnt[e]) {
            grp_ptr[g] = eptr ? eptr[e] : (unsigned long long) (base + (size_t) (slot ? slot[e] : e) * stride);
            grp_start[g] = off;
            ++g;
            off += cnt[e];
        }
    }
    grp_start[g] = off;
    *n_groups = g;
    for (int t = 0; t < T; ++t)
        for (int j = 0; j < n_used; ++j) {
            const int e = ids[t * n_used + j];
            if (!out_of(t * n_used + j, e)) grp_ent[at[e]++] = t * 16 + j;
        }
}
// ... the same groups and the same entry order (by expert, then t 16 + j), a thread an expert: the window's entries
// staged in shared memory, each thread counting and then listing its expert's, a block scan for the offsets and the
// group numbers
__global__ void __launch_bounds__(1024) group_par_kernel(const int* __restrict__ ids, int T, int n_used, int n_exp,
                                                         const uint8_t* base, size_t stride,
                                                         unsigned long long* grp_ptr, int* grp_start, int* grp_ent,
                                                         int* n_groups, const int* __restrict__ slot,
                                                         float* __restrict__ w,
                                                         const unsigned long long* __restrict__ eptr,
                                                         const int* __restrict__ who) {
    __shared__ int ent[16 * 16];
    __shared__ int sc[1024], sg[1024];
    const int e = threadIdx.x, n_ent = T * n_used;
    for (int i = threadIdx.x; i < n_ent; i += blockDim.x) {
        const int x = ids[i];
        const bool out = who ? who[i] != 0 : eptr ? eptr[x] == 0ull : slot && slot[x] < 0;
        if (out) w[i] = 0.0f;   // (not this GPU's)
        ent[i] = out ? -1 : x;
    }
    __syncthreads();
    int c = 0;
    if (e < n_exp)
        for (int i = 0; i < n_ent; ++i) c += ent[i] == e;
    sc[e] = c;
    sg[e] = c > 0;
    __syncthreads();
    // inclusive scans of the counts and of the non-empty flags (Hillis-Steele over the block)
    for (int o = 1; o < 1024; o <<= 1) {
        const int a = e >= o ? sc[e - o] : 0, b = e >= o ? sg[e - o] : 0;
        __syncthreads();
        sc[e] += a;
        sg[e] += b;
        __syncthreads();
    }
    const int off = sc[e] - c, gi = sg[e] - (c > 0);
    if (e < n_exp && c > 0) {
        grp_ptr[gi] = eptr ? eptr[e] : (unsigned long long) (base + (size_t) (slot ? slot[e] : e) * stride);
        grp_start[gi] = off;
        int k = off;
        for (int i = 0; i < n_ent; ++i)
            if (ent[i] == e) grp_ent[k++] = (i / n_used) * 16 + i % n_used;
    }
    if (e == 1023 || e == n_exp - 1) {
        if (e == n_exp - 1) {
            grp_start[sg[e]] = sc[e];
            *n_groups = sg[e];
        }
    }
}
// ... group_par_kernel's groups with few barriers: the entries count themselves into their experts' cells (an atomic
// add an entry, where every expert's thread compared itself with every entry), and the two scans go warp by warp over
// the lanes (shuffles), the warps' totals by one warp, where Hillis-Steele over the block took two barriers a step, ten
// steps.  The same counts, offsets, group numbers and entry order.  A block of 1024 threads
__global__ void __launch_bounds__(1024) group_par2_kernel(const int* __restrict__ ids, int T, int n_used, int n_exp,
                                                          const uint8_t* base, size_t stride,
                                                          unsigned long long* grp_ptr, int* grp_start, int* grp_ent,
                                                          int* n_groups, const int* __restrict__ slot,
                                                          float* __restrict__ w,
                                                          const unsigned long long* __restrict__ eptr,
                                                          const int* __restrict__ who, int cap,
                                                          int gp_fast = 0) {
    // (cap > 0: an expert with more than cap entries - a window of more than cap tokens that route to it - is as many
    //  groups of at most cap, its entries in their order: the kernels that take the groups then need no more than cap
    //  entries an expert, and an entry's sums are its own whatever group it is in)
    __shared__ int ent[16 * 16];
    __shared__ int sc[1024];
    __shared__ int wt[32], wf[32], wo[32], wg[32];
    const int e = threadIdx.x, n_ent = T * n_used, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    if (gp_fast) {
        for (int i = threadIdx.x; i < n_exp; i += blockDim.x) sc[i] = 0;
        if (e < 32) { wt[e] = 0; wf[e] = 0; }   // (16 warps at gp_fast: the warp-0 scan reads wt/wf[0..31])
    } else sc[e] = 0;
    int mine = -1;
    if (e < n_ent) {
        const int x = ids[e];
        const bool out = who ? who[e] != 0 : eptr ? eptr[x] == 0ull : slot && slot[x] < 0;
        if (out) w[e] = 0.0f;   // (not this GPU's)
        mine = out ? -1 : x;
        ent[e] = mine;
    }
    __syncthreads();
    if (mine >= 0) atomicAdd(&sc[mine], 1);
    __syncthreads();
    const int c = e < n_exp ? sc[e] : 0;
    const int ng = c <= 0 ? 0 : cap > 0 ? (c + cap - 1) / cap : 1;   // (this expert's groups)
    int v = c, f = ng;   // (inclusive scans over the warp's lanes)
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const int a = __shfl_up_sync(0xffffffffu, v, o), b = __shfl_up_sync(0xffffffffu, f, o);
        if (lane >= o) {
            v += a;
            f += b;
        }
    }
    if (lane == 31) {
        wt[warp] = v;
        wf[warp] = f;
    }
    __syncthreads();
    if (warp == 0) {   // (the warps before each warp)
        const int t0 = wt[lane], f0 = wf[lane];
        int tv = t0, fv = f0;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const int a = __shfl_up_sync(0xffffffffu, tv, o), b = __shfl_up_sync(0xffffffffu, fv, o);
            if (lane >= o) {
                tv += a;
                fv += b;
            }
        }
        wo[lane] = tv - t0;
        wg[lane] = fv - f0;
    }
    __syncthreads();
    const int Sc = v + wo[warp], Sg = f + wg[warp];
    const int off = Sc - c, gi = Sg - ng;
    if (e < n_exp && c > 0) {
        const unsigned long long wp = eptr ? eptr[e] : (unsigned long long) (base + (size_t) (slot ? slot[e] : e) * stride);
        for (int q = 0; q < ng; ++q) {
            grp_ptr[gi + q] = wp;
            grp_start[gi + q] = off + q * cap;   // (ng 1: off)
        }
        int k = off;
        if (gp_fast) {
#pragma unroll 4
            for (int i = 0; i < n_ent; ++i)
                if (ent[i] == e) grp_ent[k++] = (i / n_used) * 16 + i % n_used;
        } else {
            for (int i = 0; i < n_ent; ++i)
                if (ent[i] == e) grp_ent[k++] = (i / n_used) * 16 + i % n_used;
        }
    }
    if (e == n_exp - 1) {
        grp_start[Sg] = Sc;
        *n_groups = Sg;
    }
}
__global__ void plan_kernel(const int* ids, int n_used, const uint8_t* base, size_t stride, unsigned long long* plan,
                            const int* __restrict__ slot, float* __restrict__ w,
                            const unsigned long long* __restrict__ eptr, const int* __restrict__ who) {
    const int j = threadIdx.x;
    if (j >= n_used) return;
    if (eptr) {   // (the GPU fetch: the blob where it lies, or the CPU lane's)
        const unsigned long long p = who && who[j] != 0 ? 0ull : eptr[ids[j]];
        plan[j] = p;
        if (p == 0ull) w[j] = 0.0f;
        return;
    }
    const int s = slot ? slot[ids[j]] : ids[j];
    plan[j] = s >= 0 ? (unsigned long long) (base + (size_t) s * stride) : 0ull;   // (0: the CPU lane's)
    if (s < 0) w[j] = 0.0f;
}
// HY4_LEND: after group_experts' kernel (launched as without lending), each group whose expert has a lent slot (s >= n1)
// takes its blob's address from the lend table (slot_addr) - the group's expert is its first entry's.  One thread a
// group (a window has 256 entries at most)
__global__ void group_lend_kernel(const int* __restrict__ ids, int n_used, const uint8_t* base, size_t stride,
                                  unsigned long long* grp_ptr, const int* __restrict__ grp_start,
                                  const int* __restrict__ grp_ent, const int* __restrict__ n_groups,
                                  const int* __restrict__ slot, const unsigned long long* __restrict__ lend, int n1) {
    const int g = threadIdx.x;
    if (g >= *n_groups) return;
    const int i0 = grp_ent[grp_start[g]];   // (t 16 + j)
    const int e = ids[(i0 / 16) * n_used + i0 % 16], s = slot ? slot[e] : e;
    if (s >= n1) grp_ptr[g] = slot_addr(base, stride, s, lend, n1);
}
// ... plan_experts' plan: a lent slot's entry from the lend table
__global__ void plan_lend_kernel(const int* ids, int n_used, const uint8_t* base, size_t stride, unsigned long long* plan,
                                 const int* __restrict__ slot, const unsigned long long* __restrict__ lend, int n1) {
    const int j = threadIdx.x;
    if (j >= n_used) return;
    const int s = slot ? slot[ids[j]] : ids[j];
    if (s >= 0 && s >= n1) plan[j] = slot_addr(base, stride, s, lend, n1);
}
template <bool P16 = false>
__global__ void moe_sum_kernel(const float* __restrict__ part, int T, int n_used, int n, const float* __restrict__ w,
                               float* __restrict__ out, int stride16, const Q8Out q8) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    for (int t = (int) blockIdx.y; t < T; t += (int) gridDim.y) {
        float v = 0.0f;
        if constexpr (P16) {
            if (n_used == 16) {
                float pv[16], wv[16];
#pragma unroll
                for (int j = 0; j < 16; ++j) {
                    wv[j] = w[(size_t) t * n_used + j];
                    pv[j] = part[((size_t) t * stride16 + j) * n + i];
                }
#pragma unroll
                for (int j = 0; j < 16; ++j)
                    if (wv[j] != 0.0f) v = fmaf(wv[j], pv[j], v);
            } else {
                for (int j = 0; j < n_used; ++j) {
                    const float wj = w[(size_t) t * n_used + j];
                    if (wj != 0.0f) v = fmaf(wj, part[((size_t) t * stride16 + j) * n + i], v);
                }
            }
        } else {
            for (int j = 0; j < n_used; ++j) {
                const float wj = w[(size_t) t * n_used + j];
                if (wj != 0.0f) v = fmaf(wj, part[((size_t) t * stride16 + j) * n + i], v);
            }
        }
        out[(size_t) t * n + i] = v;
        if (q8.q != nullptr) q8_put(v, (size_t) t * n + i, q8);   // (n a multiple of 32: a warp's lanes together)
    }
}
__global__ void dup_q8_kernel(const int8_t* q, const float* d, int rows, int k, int8_t* q2, float* d2) {
    for (int r = (int) blockIdx.y; r < rows; r += (int) gridDim.y) {
        for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < k; i += gridDim.x * blockDim.x) {
            const int8_t v = q[(size_t) r * k + i];
            q2[(size_t) (2 * r) * k + i] = v;
            q2[(size_t) (2 * r + 1) * k + i] = v;
            if (i < k / 32) {
                const float dv = d[(size_t) r * (k / 32) + i];
                d2[(size_t) (2 * r) * (k / 32) + i] = dv;
                d2[(size_t) (2 * r + 1) * (k / 32) + i] = dv;
            }
        }
    }
}

// ---------------------------------------------------------------- the prompt path's attention (around two GEMMs)
// a block (256 threads) a (token, head) row
__global__ void __launch_bounds__(256) attn_softmax_kernel(const float* __restrict__ S, size_t ldS, int H, int nkr,
                                                           int k0, const int* __restrict__ pos, int window,
                                                           const float* __restrict__ mask, size_t ldm, float scale,
                                                           const float* __restrict__ sinks, __half* __restrict__ P,
                                                           size_t ldP, int nv) {
    __shared__ float sh[32];
    const int r = blockIdx.x, t = r / H, h = r % H;
    const int p = pos[t];
    const float* sr = S + (size_t) r * ldS;
    __half* pr = P + (size_t) r * ldP;
    const int lo = window > 0 ? max(0, p - window + 1) : 0;
    auto seen = [&](int j) {
        if (j >= nv) return false;   // (the padding)
        if (window < 0) return mask[(size_t) t * ldm + j] == 0.0f;   // (the columns a list of keys: the mask alone)
        const int q = k0 + j;
        if (q > p || q < lo) return false;
        return window > 0 || mask[(size_t) t * ldm + j] == 0.0f;
    };
    float m = sinks ? sinks[h] : -INFINITY;
    for (int j = threadIdx.x; j < nkr; j += blockDim.x)
        if (seen(j)) m = fmaxf(m, sr[j] * scale);
    m = warp_max(m);
    if ((threadIdx.x & 31) == 0) sh[threadIdx.x >> 5] = m;
    __syncthreads();
    if (threadIdx.x < 32) {
        float v = threadIdx.x < (blockDim.x >> 5) ? sh[threadIdx.x] : -INFINITY;
        v = warp_max(v);
        if (threadIdx.x == 0) sh[0] = v;
    }
    __syncthreads();
    m = sh[0];
    __syncthreads();
    float sum = 0.0f;
    for (int j = threadIdx.x; j < nkr; j += blockDim.x)
        if (seen(j)) sum += expf(sr[j] * scale - m);
    sum = block_sum(sum) + (sinks ? expf(sinks[h] - m) : 0.0f);
    const float inv = sum > 0.0f ? 1.0f / sum : 0.0f;
    for (int j = threadIdx.x; j < nkr; j += blockDim.x)
        pr[j] = __float2half_rn(seen(j) ? expf(sr[j] * scale - m) * inv : 0.0f);
}
// Same sums as attn_softmax_kernel for nkr <= 8192 (<= 32 values a thread): read S once, keep the expf values in
// registers and write P once instead of three passes over S and two expf per element.
__global__ void __launch_bounds__(256) attn_softmax_reg_kernel(const float* __restrict__ S, size_t ldS, int H, int nkr,
                                                              int k0, const int* __restrict__ pos, int window,
                                                              const float* __restrict__ mask, size_t ldm, float scale,
                                                              const float* __restrict__ sinks, __half* __restrict__ P,
                                                              size_t ldP, int nv) {
    __shared__ float sh[8];
    const int r = blockIdx.x, t = r / H, h = r % H;
    const int p = pos[t];
    const float* sr = S + (size_t) r * ldS;
    __half* pr = P + (size_t) r * ldP;
    const int lo = window > 0 ? max(0, p - window + 1) : 0;
    auto seen = [&](int j) {
        if (j >= nv) return false;
        if (window < 0) return mask[(size_t) t * ldm + j] == 0.0f;
        const int q = k0 + j;
        if (q > p || q < lo) return false;
        return window > 0 || mask[(size_t) t * ldm + j] == 0.0f;
    };
    float v[32];
    float m = sinks ? sinks[h] : -INFINITY;
#pragma unroll
    for (int i = 0; i < 32; ++i) {
        const int j = threadIdx.x + i * 256;
        v[i] = j < nkr && seen(j) ? sr[j] * scale : -INFINITY;
        m = fmaxf(m, v[i]);
    }
    m = warp_max(m);
    if ((threadIdx.x & 31) == 0) sh[threadIdx.x >> 5] = m;
    __syncthreads();
    if (threadIdx.x < 32) {
        float x = threadIdx.x < 8 ? sh[threadIdx.x] : -INFINITY;
        x = warp_max(x);
        if (threadIdx.x == 0) sh[0] = x;
    }
    __syncthreads();
    m = sh[0];
    float sum = 0.0f;
#pragma unroll
    for (int i = 0; i < 32; ++i) {
        v[i] = v[i] == -INFINITY ? 0.0f : expf(v[i] - m);
        sum += v[i];
    }
    sum = block_sum(sum) + (sinks ? expf(sinks[h] - m) : 0.0f);
    const float inv = sum > 0.0f ? 1.0f / sum : 0.0f;
#pragma unroll
    for (int i = 0; i < 32; ++i) {
        const int j = threadIdx.x + i * 256;
        if (j < nkr) pr[j] = __float2half_rn(v[i] * inv);
    }
}
// the same a warp a row, for rows of at most 32 N keys: the row read once into registers, the maximum and the sum
// warp reductions (8 rows a block).  A window layer's row is ~575 keys: a block of 256 threads a row spent its time in
// three passes' barriers (a V100: ~97 us for 4096 rows of 575)
template <int N>
__global__ void __launch_bounds__(256) attn_softmax_warp_kernel(const float* __restrict__ S, size_t ldS, int R, int H,
                                                                int nkr, int k0, const int* __restrict__ pos, int window,
                                                                const float* __restrict__ mask, size_t ldm, float scale,
                                                                const float* __restrict__ sinks, __half* __restrict__ P,
                                                                size_t ldP, int nv) {
    const int r = blockIdx.x * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (r >= R) return;
    const int t = r / H, h = r % H;
    const int p = pos[t];
    const float* sr = S + (size_t) r * ldS;
    __half* pr = P + (size_t) r * ldP;
    const int lo = window > 0 ? max(0, p - window + 1) : 0;
    float v[N];
    float m = sinks ? sinks[h] : -INFINITY;
#pragma unroll
    for (int i = 0; i < N; ++i) {
        const int j = lane + 32 * i;
        bool ok = j < nv;
        if (ok) {
            if (window < 0) ok = mask[(size_t) t * ldm + j] == 0.0f;
            else {
                const int q = k0 + j;
                ok = q <= p && q >= lo && (window > 0 || mask[(size_t) t * ldm + j] == 0.0f);
            }
        }
        v[i] = ok ? sr[j] * scale : -INFINITY;
        m = fmaxf(m, v[i]);
    }
    m = warp_max(m);
    float sum = 0.0f;
#pragma unroll
    for (int i = 0; i < N; ++i) {
        v[i] = v[i] == -INFINITY ? 0.0f : expf(v[i] - m);
        sum += v[i];
    }
    sum = warp_sum(sum) + (sinks ? expf(sinks[h] - m) : 0.0f);
    const float inv = sum > 0.0f ? 1.0f / sum : 0.0f;
#pragma unroll
    for (int i = 0; i < N; ++i) {
        const int j = lane + 32 * i;
        if (j < nkr) pr[j] = __float2half_rn(v[i] * inv);
    }
}
__global__ void dsa_mask_kernel(const int* __restrict__ keys, int ldk, const int* __restrict__ nk, int k0, int nkr,
                                float* __restrict__ mask, size_t ldm) {
    const int t = blockIdx.x;
    float* mr = mask + (size_t) t * ldm;
    for (int j = threadIdx.x; j < nkr; j += blockDim.x) mr[j] = -INFINITY;
    __syncthreads();
    for (int i = threadIdx.x; i < nk[t]; i += blockDim.x) {
        const int j = keys[(size_t) t * ldk + i] - k0;
        if (j >= 0 && j < nkr) mr[j] = 0.0f;
    }
}
// ... over the columns of a list of pools (col[g]: pool g's rank in it; a pool kpool columns): ncol columns
__global__ void dsa_mask_list_kernel(const int* __restrict__ keys, int ldk, const int* __restrict__ nk,
                                     const int* __restrict__ col, int kpool, int ncol, float* __restrict__ mask,
                                     size_t ldm) {
    const int t = blockIdx.x;
    float* mr = mask + (size_t) t * ldm;
    for (int j = threadIdx.x; j < ncol; j += blockDim.x) mr[j] = -INFINITY;
    __syncthreads();
    for (int i = threadIdx.x; i < nk[t]; i += blockDim.x) {
        const int p = keys[(size_t) t * ldk + i];
        mr[col[p / kpool] * kpool + p % kpool] = 0.0f;
    }
}
// one block (1024 threads): the pools the keys of T tokens name (a token's keys whole pools, then its own pool's first
// positions: every kpool-th key names one) -> col[g] = pool g's rank among them (-1: not named), list[rank] = g, *n
__global__ void __launch_bounds__(1024) ix_union_kernel(const int* __restrict__ keys, int ldk,
                                                        const int* __restrict__ nk, int T, int kpool, int n_pool,
                                                        int* __restrict__ col, int* __restrict__ list, int* n) {
    __shared__ int cnt[1024];
    const int nth = blockDim.x, tid = threadIdx.x;
    for (int g = tid; g < n_pool; g += nth) col[g] = 0;
    __syncthreads();
    const int per_t = (ldk + kpool - 1) / kpool;
    for (int e = tid; e < T * per_t; e += nth) {
        const int t = e / per_t, i = (e % per_t) * kpool;
        if (i < nk[t]) col[keys[(size_t) t * ldk + i] / kpool] = 1;
    }
    __syncthreads();
    const int per = (n_pool + nth - 1) / nth, b0 = min(n_pool, tid * per), b1 = min(n_pool, b0 + per);
    int c = 0;
    for (int g = b0; g < b1; ++g) c += col[g];
    cnt[tid] = c;
    __syncthreads();
    if (tid == 0) {
        int a = 0;
        for (int i = 0; i < nth; ++i) {
            const int x = cnt[i];
            cnt[i] = a;
            a += x;
        }
        *n = a;
    }
    __syncthreads();
    int r = cnt[tid];
    for (int g = b0; g < b1; ++g) {
        if (col[g]) {
            col[g] = r;
            list[r++] = g;
        } else {
            col[g] = -1;
        }
    }
}
// Q8_0 rows (rb bytes) -> F16 rows of kv_lora + n_rot values, a thread a value pair
// (list: row j the position list[j / kpool] kpool + j % kpool - a list of pools' rows; zeros from position kend on)
__global__ void kv_deq_kernel(const uint8_t* __restrict__ cache, int ring, int kv_lora, int n_rot, int rb, int k0, int n,
                              __half2* __restrict__ dst, const int* __restrict__ list, int kpool,
                              int kend, const int* __restrict__ tag, const uint8_t* __restrict__ host,
                              const int* __restrict__ hidx) {
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int half_row = (kv_lora + n_rot) / 2;
    if (i >= (size_t) n * half_row) return;
    const int j = (int) (i / half_row), c = (int) (i % half_row);
    const int q = list ? list[j / kpool] * kpool + j % kpool : k0 + j;
    if (list && q >= kend) {
        dst[i] = __floats2half2_rn(0.0f, 0.0f);
        return;
    }
    bool fh = false;
    const size_t r = kv_src(q, ring, tag, hidx, fh);
    const uint8_t* rp = (fh ? host : cache) + r * rb;
    if (2 * c < kv_lora) {
        const char2 qv = *(const char2*) (rp + 2 * c);
        const float d = __half2float(*(const __half*) (rp + kv_lora + 2 * (c >> 4)));
        dst[i] = __floats2half2_rn(d * (float) qv.x, d * (float) qv.y);
    } else {
        dst[i] = *(const __half2*) (rp + kv_lora + kv_lora / 16 + 2 * (2 * c - kv_lora));
    }
}

// 4-bit: 4-bit rows -> F16 pairs for the cuBLAS prompt path (one block per row).  Dequantize into
// shared, undo H256, write the latent as F16; the untouched k_pe tail is copied from byte 272.
// The Q8 kernel above is left byte-for-byte in place for the Legacy path.
template <int FMT>
__global__ void __launch_bounds__(256) kv_deq_4bit_fast_kernel(const uint8_t* __restrict__ cache, int ring, int kv_lora,
                                                               int n_rot, int rb, int k0, int n,
                                                               __half2* __restrict__ dst, const int* __restrict__ list,
                                                               int kpool, int kend, const int* __restrict__ tag,
                                                               const uint8_t* __restrict__ host,
                                                               const int* __restrict__ hidx) {
    // One warp per row: 16 contiguous latent values/lane, register H256 (no shared scratch/barriers),
    // then the F16 k_pe tail; 8 rows a block.
    const int lane = (int) threadIdx.x & 31, wp = (int) threadIdx.x >> 5;
    const int j = (int) blockIdx.x * 8 + wp;
    if (j >= n) return;
    const int half_row = (kv_lora + n_rot) / 2;
    const int q = list ? list[j / kpool] * kpool + j % kpool : k0 + j;
    __half2* d = dst + (size_t) j * half_row;
    if (list && q >= kend) {
        const __half2 z = __floats2half2_rn(0.0f, 0.0f);
        for (int c = lane; c < half_row; c += 32) d[c] = z;
        return;
    }
    bool fh = false;
    const size_t r = kv_src(q, ring, tag, hidx, fh);
    const uint8_t* rp = (fh ? host : cache) + r * rb;
    float v[16];
    if constexpr (FMT == 2) {
        __half2 hv[8];
        kv4_deq_row_reg16_h2_(rp, hv, lane);
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const float2 f = __half22float2(hv[k]);
            v[2 * k] = f.x;
            v[2 * k + 1] = f.y;
        }
    } else {
        kv4_deq_row_reg16_<FMT>(rp, v, lane);
    }
    h256_rot_reg16_contig_(v, lane);   // original basis for attn_prompt / attn_sparse GEMMs
#pragma unroll
    for (int k = 0; k < 8; ++k) d[lane * 8 + k] = __floats2half2_rn(v[2 * k], v[2 * k + 1]);
    d[256 + lane] = *(const __half2*) (rp + 272 + 4 * lane);
}
// Legacy block-per-row path (HY4_ATTN_4BIT_FAST=0): byte-identical to the original 4-bit implementation.
template <int FMT>
__global__ void kv_deq_4bit_kernel(const uint8_t* __restrict__ cache, int ring, int kv_lora, int n_rot, int rb,
                                  int k0, int n, __half2* __restrict__ dst, const int* __restrict__ list,
                                  int kpool, int kend, const int* __restrict__ tag,
                                  const uint8_t* __restrict__ host, const int* __restrict__ hidx) {
    __shared__ float v[512];
    const int j = blockIdx.x;
    const int half_row = (kv_lora + n_rot) / 2;
    const int q = list ? list[j / kpool] * kpool + j % kpool : k0 + j;
    if (list && q >= kend) {
        for (int c = (int) threadIdx.x; c < half_row; c += (int) blockDim.x)
            dst[(size_t) j * half_row + c] = __floats2half2_rn(0.0f, 0.0f);
        return;
    }
    bool fh = false;
    const size_t r = kv_src(q, ring, tag, hidx, fh);
    const uint8_t* rp = (fh ? host : cache) + r * rb;
    kv4_deq_block_<FMT>(rp, v);
    h256_rot_block_(v);
    for (int c = (int) threadIdx.x; c < kv_lora / 2; c += (int) blockDim.x)
        dst[(size_t) j * half_row + c] = __floats2half2_rn(v[2 * c], v[2 * c + 1]);
    const int ko = kv_lora / 2 + 16;
    for (int c = (int) threadIdx.x; c < n_rot / 2; c += (int) blockDim.x)
        dst[(size_t) j * half_row + kv_lora / 2 + c] = *(const __half2*) (rp + ko + 4 * c);
}

__global__ void kv_gather_kernel(const uint4* __restrict__ cache, int ring, int row16, int k0, int n,
                                 uint4* __restrict__ dst, const int* __restrict__ list, int kpool,
                                 int kend, const int* __restrict__ tag, const uint4* __restrict__ host,
                                 const int* __restrict__ hidx) {
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (size_t) n * row16) return;
    const int j = (int) (i / row16), c = (int) (i % row16);
    const int q = list ? list[j / kpool] * kpool + j % kpool : k0 + j;
    if (list && q >= kend) {
        dst[i] = make_uint4(0, 0, 0, 0);
        return;
    }
    bool fh = false;
    const size_t r = kv_src(q, ring, tag, hidx, fh);
    dst[i] = (fh ? host : cache)[r * row16 + c];
}
// a block row a token: its picked rows (row16 uint4s each) side by side
__global__ void kv_pick_kernel(const uint4* __restrict__ cache, int T, int ring, int row16, const int* __restrict__ keys,
                               int ldk, const int* __restrict__ nk, uint4* __restrict__ dst,
                               const int* __restrict__ tag, const uint4* __restrict__ host,
                               const int* __restrict__ hidx) {
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int j = (int) (i / row16), c = (int) (i % row16);
    for (int t = (int) blockIdx.y; t < T; t += (int) gridDim.y) {
        if (j >= nk[t]) continue;
        bool fh = false;
        const size_t r = kv_src(keys[(size_t) t * ldk + j], ring, tag, hidx, fh);
        dst[((size_t) t * ldk + j) * row16 + c] = (fh ? host : cache)[r * row16 + c];
    }
}

// ---------------------------------------------------------------- the prompt path
__global__ void to_f16_kernel(const float* __restrict__ src, size_t lds, int n, __half* __restrict__ dst, size_t ldd,
                              size_t total) {
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    const size_t r = i / n, c = i % n;
    dst[r * ldd + c] = __float2half_rn(src[r * lds + c]);
}
// The same conversions a row at a time (grid y: the rows, a stride gridDim.y), 4 values a thread - for AMD, where the
// one-value kernel's 64-bit division a value made it slower than the memory (the prompt's queries a sub-batch, the
// GEMMs' inputs).  Rows 16-byte aligned in src, 8 in dst; the same values written.
__global__ void to_f16_rows_kernel(const float* __restrict__ src, size_t lds, int n, __half* __restrict__ dst, size_t ldd,
                                   int rows) {
    const int c = (int) (blockIdx.x * blockDim.x + threadIdx.x) * 4;
    if (c >= n) return;
    for (int r = (int) blockIdx.y; r < rows; r += (int) gridDim.y) {
        const float* sp = src + (size_t) r * lds + c;
        __half* dp = dst + (size_t) r * ldd + c;
        if (c + 4 <= n) {
            const float4 v = *(const float4*) sp;
            *(__half2*) dp = __floats2half2_rn(v.x, v.y);
            *(__half2*) (dp + 2) = __floats2half2_rn(v.z, v.w);
        } else {
            for (int j = 0; c + j < n; ++j) dp[j] = __float2half_rn(sp[j]);
        }
    }
}
// (the row kernel's threads a block: a row's 4-value groups rounded up to a warp, 256 at most)
inline int rows_threads(int n) { return std::min(256, ((n + 3) / 4 + 31) / 32 * 32); }
// (whether the row kernel takes these operands: AMD only - NVIDIA keeps the one-value kernel)
inline bool f16_rows_form(const void* src, size_t lds, const void* dst, size_t ldd) {
#if defined(MAYA_USE_HIP)
    return ((uintptr_t) src & 15) == 0 && lds % 4 == 0 && ((uintptr_t) dst & 7) == 0 && ldd % 4 == 0;
#else
    (void) src, (void) lds, (void) dst, (void) ldd;
    return false;
#endif
}
// one block: the counts, their scan, the scatter (the order within an expert does not change a row's sums)
__global__ void __launch_bounds__(1024) moe_sort_kernel(const int* __restrict__ ids, int n_ent, int n_exp,
                                                        int* __restrict__ bounds, int* __restrict__ tok,
                                                        int* __restrict__ row_of, int n_used,
                                                        const int* __restrict__ slot, float* __restrict__ w,
                                                        int pack_idx, const float* __restrict__ rw_in,
                                                        float* __restrict__ rw_sorted) {
    __shared__ int cnt[1024];
    for (int e = threadIdx.x; e < n_exp; e += blockDim.x) cnt[e] = 0;
    __syncthreads();
    for (int i = threadIdx.x; i < n_ent; i += blockDim.x) {
        const int s = slot ? slot[ids[i]] : ids[i];
        if (s >= 0) atomicAdd(&cnt[s], 1);
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        int off = 0;
        for (int e = 0; e < n_exp; ++e) {
            const int c = cnt[e];
            bounds[e] = off;
            cnt[e] = off;
            off += c;
        }
        bounds[n_exp] = off;
    }
    __syncthreads();
    for (int i = threadIdx.x; i < n_ent; i += blockDim.x) {
        const int s = slot ? slot[ids[i]] : ids[i];
        if (s < 0) {   // (not in this set: no row here)
            row_of[i] = -1;
            if (w) w[i] = 0.0f;
            continue;
        }
        const int r = atomicAdd(&cnt[s], 1);
        tok[r] = pack_idx ? i : (i / n_used);
        row_of[i] = r;
        if (rw_sorted && rw_in) rw_sorted[r] = rw_in[i];
    }
#if defined(MAYA_USE_HIP)
    if (!pack_idx) {
        // Fallback for T > 4096: deterministic ascending token order within each expert
        __syncthreads();
        for (int i = threadIdx.x; i < n_ent; i += blockDim.x) {
            const int s = slot ? slot[ids[i]] : ids[i];
            if (s < 0) continue;
            const int t = i / n_used, b0 = bounds[s], b1 = cnt[s];
            int rank = 0;
            for (int r = b0; r < b1; ++r) rank += tok[r] < t ? 1 : 0;
            row_of[i] = b0 + rank;
        }
        __syncthreads();
        for (int i = threadIdx.x; i < n_ent; i += blockDim.x)
            if (row_of[i] >= 0) tok[row_of[i]] = i / n_used;
    }
#endif
}
#if defined(MAYA_USE_HIP)
// Multi-block O(N log^2 N) bitonic sort per expert: deterministic ascending token order across all CUs (T <= 8192).
__global__ void __launch_bounds__(256) moe_sort_order_kernel(const int* __restrict__ bounds, int* __restrict__ tok,
                                                             int* __restrict__ row_of, int n_used) {
    const int s = (int) blockIdx.x;
    const int b0 = bounds[s], b1 = bounds[s + 1], n = b1 - b0;
    if (n <= 0) return;
    const int tid = (int) threadIdx.x;
    if (n == 1) {
        if (tid == 0) {
            const int idx = tok[b0];
            tok[b0] = idx / n_used;
            row_of[idx] = b0;
        }
        return;
    }
    __shared__ int sh[8192];   // (an expert's rows: at most a row a token, T <= 8192)
    int m = 1;
    while (m < n) m <<= 1;
    for (int i = tid; i < m; i += 256) sh[i] = i < n ? tok[b0 + i] : 0x7fffffff;
    __syncthreads();
    for (int k = 2; k <= m; k <<= 1) {
        for (int j = k >> 1; j > 0; j >>= 1) {
            for (int i = tid; i < m; i += 256) {
                const int ixj = i ^ j;
                if (ixj > i) {
                    const int a = sh[i], b = sh[ixj];
                    const bool asc = (i & k) == 0;
                    if ((asc && a > b) || (!asc && a < b)) {
                        sh[i] = b;
                        sh[ixj] = a;
                    }
                }
            }
            __syncthreads();
        }
    }
    for (int i = tid; i < n; i += 256) {
        const int idx = sh[i];
        tok[b0 + i] = idx / n_used;
        row_of[idx] = b0 + i;
    }
}
#endif
__global__ void __launch_bounds__(256) moe_combine_vec4_kernel(const float4* __restrict__ y4,
                                                               const int* __restrict__ row_of,
                                                               const float* __restrict__ w, int T, int n_used, int n4,
                                                               float4* __restrict__ out4, int acc) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n4) return;
    for (int t = (int) blockIdx.y; t < T; t += (int) gridDim.y) {
        float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
        const size_t base = (size_t) t * n_used;
        for (int j = 0; j < n_used; ++j) {
            const int r = row_of[base + j];
            if (r >= 0) {
                const float wt = w[base + j];
                const float4 yv = y4[(size_t) r * n4 + i];
                v0 = fmaf(wt, yv.x, v0);
                v1 = fmaf(wt, yv.y, v1);
                v2 = fmaf(wt, yv.z, v2);
                v3 = fmaf(wt, yv.w, v3);
            }
        }
        const size_t oi = (size_t) t * n4 + i;
        if (acc) {
            const float4 cur = out4[oi];
            out4[oi] = make_float4(cur.x + v0, cur.y + v1, cur.z + v2, cur.w + v3);
        } else {
            out4[oi] = make_float4(v0, v1, v2, v3);
        }
    }
}
__global__ void moe_combine_kernel(const float* __restrict__ y, const int* __restrict__ row_of,
                                   const float* __restrict__ w, int T, int n_used, int n, float* __restrict__ out,
                                   int acc) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    for (int t = (int) blockIdx.y; t < T; t += (int) gridDim.y) {
        float v = 0.0f;
        for (int j = 0; j < n_used; ++j) {
            const int r = row_of[(size_t) t * n_used + j];
            if (r >= 0) v = fmaf(w[(size_t) t * n_used + j], y[(size_t) r * n + i], v);
        }
        out[(size_t) t * n + i] = acc ? out[(size_t) t * n + i] + v : v;
    }
}
__global__ void __launch_bounds__(256) moe_combine_f16_kernel(const uint2* __restrict__ y4,
                                                              const int* __restrict__ row_of,
                                                              const float* __restrict__ w, int T, int n_used, int n4,
                                                              float4* __restrict__ out4, int acc) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n4) return;
    for (int t = (int) blockIdx.y; t < T; t += (int) gridDim.y) {
        float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
        const size_t base = (size_t) t * n_used;
        for (int j = 0; j < n_used; ++j) {
            const int r = row_of[base + j];
            if (r >= 0) {
                const float wt = w[base + j];
                const uint2 u = y4[(size_t) r * n4 + i];
                const float2 a = __half22float2(*(const __half2*) &u.x);
                const float2 b = __half22float2(*(const __half2*) &u.y);
                v0 = fmaf(wt, a.x, v0);
                v1 = fmaf(wt, a.y, v1);
                v2 = fmaf(wt, b.x, v2);
                v3 = fmaf(wt, b.y, v3);
            }
        }
        const size_t oi = (size_t) t * n4 + i;
        if (acc) {
            float4 cur = out4[oi];
            cur.x += v0;
            cur.y += v1;
            cur.z += v2;
            cur.w += v3;
            out4[oi] = cur;
        } else {
            out4[oi] = make_float4(v0, v1, v2, v3);
        }
    }
}
__global__ void __launch_bounds__(1024) moe_build_tiles_kernel(const int* __restrict__ bounds, int n_exp,
                                                               uint32_t* __restrict__ tiles, int* __restrict__ n_tiles,
                                                               int max_tiles, int bm) {
    __shared__ int ws[32];
    const int tid = threadIdx.x, wp = tid >> 5, lane = tid & 31;
    const int cnt = tid < n_exp ? (bounds[tid + 1] - bounds[tid]) : 0;
    const int nt = (cnt + bm - 1) / bm;
    int inc = nt;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const int v = __shfl_up_sync(0xffffffffu, inc, o);
        if (lane >= o) inc += v;
    }
    if (lane == 31) ws[wp] = inc;
    __syncthreads();
    if (wp == 0) {
        int wv = ws[lane];
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const int v = __shfl_up_sync(0xffffffffu, wv, o);
            if (lane >= o) wv += v;
        }
        ws[lane] = wv;
    }
    __syncthreads();
    const int w_off = wp > 0 ? ws[wp - 1] : 0;
    const int off = w_off + inc - nt;
    if (tid == 0) *n_tiles = min(ws[31], max_tiles);
    for (int r = 0; r < nt; ++r) {
        if (off + r < max_tiles) tiles[off + r] = ((uint32_t) tid << 16) | (uint32_t) r;
    }
}
#if !defined(MAYA_USE_HIP)
__device__ __forceinline__ void mma_s8_m16n8k32(int& d0, int& d1, int& d2, int& d3, uint32_t a0, uint32_t a1,
                                                uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};\n"
        : "=r"(d0), "=r"(d1), "=r"(d2), "=r"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(0), "r"(0), "r"(0), "r"(0));
#else
    d0 = d1 = d2 = d3 = 0;
#endif
}
__device__ __forceinline__ uint32_t q40_nib_sub8_swar(uint32_t nib4) {
    const uint32_t t = (nib4 & 0x0f0f0f0fu) ^ 0x08080808u;
    return t | ((t & 0x08080808u) * 30u);
}
__device__ __forceinline__ void stage_q40_64x128(const uint8_t* wmat, size_t rb, int c0, int N, int kb0, int tid,
                                                 int8_t s_w[4][64][32], float s_dw[4][64]) {
    const int r = tid >> 2, kk = tid & 3;
    if (c0 + r < N) {
        const uint8_t* blk = wmat + (size_t) (c0 + r) * rb + (size_t) (kb0 + kk) * 18;
        s_dw[kk][r] = __half2float(__ushort_as_half(*(const uint16_t*) blk));
        const uint16_t* hp = (const uint16_t*) (blk + 2);
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            const uint32_t q = (uint32_t) hp[2 * u] | ((uint32_t) hp[2 * u + 1] << 16);
            *(uint32_t*) &s_w[kk][r][4 * u] = q40_nib_sub8_swar(q);
            *(uint32_t*) &s_w[kk][r][16 + 4 * u] = q40_nib_sub8_swar(q >> 4);
        }
    } else {
        s_dw[kk][r] = 0.0f;
#pragma unroll
        for (int u = 0; u < 8; ++u) *(uint32_t*) &s_w[kk][r][4 * u] = 0u;
    }
}
// BM=64 x BN=64 x BK=128 (256 threads = 4x2 warps, 1.4x faster on GPU 1 & 1.2x faster on GPU 0!)
__global__ void __launch_bounds__(256)
moe_q40_gu_bk128_kernel(const uint8_t* __restrict__ wbase, size_t stride, size_t tr_g, size_t tr_u, int K, int N,
                        float limit, const int* __restrict__ bounds, const int* __restrict__ tok,
                        const uint32_t* __restrict__ tiles, const int* __restrict__ d_ntiles,
                        const int8_t* __restrict__ xq, const float* __restrict__ xd, int8_t* __restrict__ hq,
                        float* __restrict__ hd) {
    const int n_tiles = *d_ntiles;
    const int tile_idx = blockIdx.x;
    if (tile_idx >= n_tiles) return;
    const int c0 = blockIdx.y * 64;
    if (c0 >= N) return;
    __shared__ int8_t s_xq[64][128];
    __shared__ float s_xd[64][4];
    __shared__ int8_t s_wg[4][64][32];
    __shared__ int8_t s_wu[4][64][32];
    __shared__ float s_dwg[4][64];
    __shared__ float s_dwu[4][64];
    __shared__ int s_tok[64];

    const uint32_t td = tiles[tile_idx];
    const int e = (int) (td >> 16);
    const int r_tile = (int) (td & 0xffffu);
    const int lo = bounds[e], hi = bounds[e + 1];
    const int r0 = lo + r_tile * 64;
    const int nr = min(64, hi - r0);
    const int tid = threadIdx.x, wp = tid >> 5, lane = tid & 31;
    const int wm = wp >> 1, wn = wp & 1;
    const int g = lane >> 2, t = lane & 3;

    if (tid < 64) s_tok[tid] = (tid < nr) ? tok[r0 + tid] : -1;
    __syncthreads();

    const int nkb = K / 32;
    const size_t rb = (size_t) nkb * 18;
    const uint8_t* wg = wbase + (size_t) e * stride + tr_g;
    const uint8_t* wu = wbase + (size_t) e * stride + tr_u;

    float fg0[4] = {}, fg1[4] = {}, fg2[4] = {}, fg3[4] = {};
    float fu0[4] = {}, fu1[4] = {}, fu2[4] = {}, fu3[4] = {};
    const int row_a0 = wm * 16 + g, row_a1 = wm * 16 + g + 8;
    const bool warp_active = (wm * 16 < nr) && (c0 + wn * 32 < N);

    for (int kb0 = 0; kb0 < nkb; kb0 += 4) {
        const int lr_base = tid >> 3, lc = (tid & 7) * 16;
#pragma unroll
        for (int it = 0; it < 2; ++it) {
            const int lr = lr_base + it * 32;
            const int sr = s_tok[lr];
            *(uint4*) &s_xq[lr][lc] = (sr >= 0) ? *(const uint4*) (xq + (size_t) sr * K + (size_t) kb0 * 32 + lc)
                                                : make_uint4(0u, 0u, 0u, 0u);
        }
        if (tid < 64) {
            const int sr = s_tok[tid];
            *(float4*) s_xd[tid] =
                (sr >= 0) ? *(const float4*) (xd + (size_t) sr * nkb + kb0) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
        stage_q40_64x128(wg, rb, c0, N, kb0, tid, s_wg, s_dwg);
        stage_q40_64x128(wu, rb, c0, N, kb0, tid, s_wu, s_dwu);
        __syncthreads();

        if (warp_active) {
#pragma unroll
            for (int kk = 0; kk < 4; ++kk) {
                const uint32_t a0 = *(const uint32_t*) &s_xq[row_a0][kk * 32 + 4 * t];
                const uint32_t a1 = *(const uint32_t*) &s_xq[row_a1][kk * 32 + 4 * t];
                const uint32_t a2 = *(const uint32_t*) &s_xq[row_a0][kk * 32 + 16 + 4 * t];
                const uint32_t a3 = *(const uint32_t*) &s_xq[row_a1][kk * 32 + 16 + 4 * t];
                const float dxa0 = s_xd[row_a0][kk], dxa1 = s_xd[row_a1][kk];
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int cr = wn * 32 + j * 8 + g;
                    const uint32_t bg0 = *(const uint32_t*) &s_wg[kk][cr][4 * t];
                    const uint32_t bg1 = *(const uint32_t*) &s_wg[kk][cr][16 + 4 * t];
                    const uint32_t bu0 = *(const uint32_t*) &s_wu[kk][cr][4 * t];
                    const uint32_t bu1 = *(const uint32_t*) &s_wu[kk][cr][16 + 4 * t];
                    const float dwg0 = s_dwg[kk][wn * 32 + j * 8 + 2 * t], dwg1 = s_dwg[kk][wn * 32 + j * 8 + 2 * t + 1];
                    const float dwu0 = s_dwu[kk][wn * 32 + j * 8 + 2 * t], dwu1 = s_dwu[kk][wn * 32 + j * 8 + 2 * t + 1];
                    int d0, d1, d2, d3;
                    mma_s8_m16n8k32(d0, d1, d2, d3, a0, a1, a2, a3, bg0, bg1);
                    fg0[j] = fmaf(dxa0 * dwg0, (float) d0, fg0[j]);
                    fg1[j] = fmaf(dxa0 * dwg1, (float) d1, fg1[j]);
                    fg2[j] = fmaf(dxa1 * dwg0, (float) d2, fg2[j]);
                    fg3[j] = fmaf(dxa1 * dwg1, (float) d3, fg3[j]);
                    mma_s8_m16n8k32(d0, d1, d2, d3, a0, a1, a2, a3, bu0, bu1);
                    fu0[j] = fmaf(dxa0 * dwu0, (float) d0, fu0[j]);
                    fu1[j] = fmaf(dxa0 * dwu1, (float) d1, fu1[j]);
                    fu2[j] = fmaf(dxa1 * dwu0, (float) d2, fu2[j]);
                    fu3[j] = fmaf(dxa1 * dwu1, (float) d3, fu3[j]);
                }
            }
        }
        __syncthreads();
    }

    if (!warp_active) return;
    auto swiglu_c = [&](float gv, float uv) -> float {
        if (limit > 0.0f) {
            gv = fminf(gv, limit);
            uv = fminf(fmaxf(uv, -limit), limit);
        }
        return (gv / (1.0f + __expf(-gv))) * uv;
    };
    const int nkb_out = N / 32, kb_out = (c0 + wn * 32) / 32;
    auto quant_write_row = [&](int r_local, float v0[4], float v1[4]) {
        if (r_local >= nr) return;
        float s0[4], s1[4], am = 0.0f;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            s0[j] = swiglu_c(v0[j], (r_local == row_a0) ? fu0[j] : fu2[j]);
            s1[j] = swiglu_c(v1[j], (r_local == row_a0) ? fu1[j] : fu3[j]);
            am = fmaxf(am, fmaxf(fabsf(s0[j]), fabsf(s1[j])));
        }
        am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 1));
        am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 2));
        const float d = am / 127.0f;
        const float inv = am > 0.0f ? (127.0f / am) : 0.0f;
        int8_t* dst = hq + (size_t) (r0 + r_local) * N + c0 + wn * 32;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            dst[j * 8 + 2 * t] = (int8_t) max(-127, min(127, __float2int_rn(s0[j] * inv)));
            dst[j * 8 + 2 * t + 1] = (int8_t) max(-127, min(127, __float2int_rn(s1[j] * inv)));
        }
        if (t == 0) hd[(size_t) (r0 + r_local) * nkb_out + kb_out] = d;
    };
    quant_write_row(row_a0, fg0, fg1);
    quant_write_row(row_a1, fg2, fg3);
}
template <bool ATOMIC_OUT>
__global__ void __launch_bounds__(128)
moe_q40_down_bm64_bn64_kernel(const uint8_t* __restrict__ wbase, size_t stride, size_t tr_d, int K, int N,
                              const int* __restrict__ bounds, const uint32_t* __restrict__ tiles,
                              const int* __restrict__ d_ntiles, const int8_t* __restrict__ hq,
                              const float* __restrict__ hd, __half* __restrict__ sy16,
                              const int* __restrict__ tok, const float* __restrict__ rw_sorted,
                              float* __restrict__ latout) {
    const int n_tiles = *d_ntiles;
    const int tile_idx = blockIdx.x;
    if (tile_idx >= n_tiles) return;
    const int c0 = blockIdx.y * 64;
    if (c0 >= N) return;
    __shared__ int8_t s_xq[64][64];
    __shared__ float s_xd[64][2];
    __shared__ int8_t s_wd[2][64][32];
    __shared__ float s_dwd[2][64];
    __shared__ int s_tok[64];
    __shared__ float s_rw[64];

    const uint32_t td = tiles[tile_idx];
    const int e = (int) (td >> 16);
    const int r_tile = (int) (td & 0xffffu);
    const int lo = bounds[e], hi = bounds[e + 1];
    const int r0 = lo + r_tile * 64;
    const int nr = min(64, hi - r0);
    const int tid = threadIdx.x, wp = tid >> 5, lane = tid & 31;
    const int g = lane >> 2, t = lane & 3;
    if constexpr (ATOMIC_OUT) {
        if (tid < 64) {
            s_tok[tid] = (tid < nr) ? tok[r0 + tid] : -1;
            s_rw[tid] = (tid < nr) ? rw_sorted[r0 + tid] : 0.0f;
        }
        __syncthreads();
    }
    const int nkb = K / 32;
    const size_t rb = (size_t) nkb * 18;
    const uint8_t* wd = wbase + (size_t) e * stride + tr_d;

    float f0[8] = {}, f1[8] = {}, f2[8] = {}, f3[8] = {};
    const int row_a0 = wp * 16 + g, row_a1 = wp * 16 + g + 8;
    const bool warp_active = (wp * 16 < nr);

    // BK=64 main loop (2 consecutive Q4_0 blocks per barrier = 2x fewer syncs & 36B contiguous loads!)
    int kb0 = 0;
    for (; kb0 + 1 < nkb; kb0 += 2) {
        // Load 64 rows x 64 int8 = 4096 B: 128 threads x 2 uint4 (4 threads/row -> 32 rows/iter x 2 iters)
        const int lr_b = tid >> 2, lc = (tid & 3) * 16;
#pragma unroll
        for (int it = 0; it < 2; ++it) {
            const int lr = lr_b + it * 32;
            *(uint4*) &s_xq[lr][lc] = (lr < nr) ? *(const uint4*) (hq + (size_t) (r0 + lr) * K + (size_t) kb0 * 32 + lc)
                                                : make_uint4(0u, 0u, 0u, 0u);
        }
        if (tid < 64) {
            if (tid < nr) {
                s_xd[tid][0] = hd[(size_t) (r0 + tid) * nkb + kb0];
                s_xd[tid][1] = hd[(size_t) (r0 + tid) * nkb + kb0 + 1];
            } else {
                s_xd[tid][0] = 0.0f;
                s_xd[tid][1] = 0.0f;
            }
        }
        // Stage 64 rows x 2 consecutive Q4_0 blocks = 128 blocks -> 1 thread per Q4_0 block!!
        const int r = tid >> 1, kk = tid & 1;
        if (c0 + r < N) {
            const uint8_t* blk = wd + (size_t) (c0 + r) * rb + (size_t) (kb0 + kk) * 18;
            s_dwd[kk][r] = __half2float(__ushort_as_half(*(const uint16_t*) blk));
            const uint16_t* hp = (const uint16_t*) (blk + 2);
#pragma unroll
            for (int u = 0; u < 4; ++u) {
                const uint32_t q = (uint32_t) hp[2 * u] | ((uint32_t) hp[2 * u + 1] << 16);
                *(uint32_t*) &s_wd[kk][r][4 * u] = q40_nib_sub8_swar(q);
                *(uint32_t*) &s_wd[kk][r][16 + 4 * u] = q40_nib_sub8_swar(q >> 4);
            }
        } else {
            s_dwd[kk][r] = 0.0f;
#pragma unroll
            for (int u = 0; u < 8; ++u) *(uint32_t*) &s_wd[kk][r][4 * u] = 0u;
        }
        __syncthreads();

        if (warp_active) {
#pragma unroll
            for (int kk_i = 0; kk_i < 2; ++kk_i) {
                const uint32_t a0 = *(const uint32_t*) &s_xq[row_a0][kk_i * 32 + 4 * t];
                const uint32_t a1 = *(const uint32_t*) &s_xq[row_a1][kk_i * 32 + 4 * t];
                const uint32_t a2 = *(const uint32_t*) &s_xq[row_a0][kk_i * 32 + 16 + 4 * t];
                const uint32_t a3 = *(const uint32_t*) &s_xq[row_a1][kk_i * 32 + 16 + 4 * t];
                const float dxa0 = s_xd[row_a0][kk_i], dxa1 = s_xd[row_a1][kk_i];
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const int cr = j * 8 + g;
                    const uint32_t b0 = *(const uint32_t*) &s_wd[kk_i][cr][4 * t];
                    const uint32_t b1 = *(const uint32_t*) &s_wd[kk_i][cr][16 + 4 * t];
                    const float dw0 = s_dwd[kk_i][j * 8 + 2 * t], dw1 = s_dwd[kk_i][j * 8 + 2 * t + 1];
                    int d0, d1, d2, d3;
                    mma_s8_m16n8k32(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
                    f0[j] = fmaf(dxa0 * dw0, (float) d0, f0[j]);
                    f1[j] = fmaf(dxa0 * dw1, (float) d1, f1[j]);
                    f2[j] = fmaf(dxa1 * dw0, (float) d2, f2[j]);
                    f3[j] = fmaf(dxa1 * dw1, (float) d3, f3[j]);
                }
            }
        }
        __syncthreads();
    }
    if (kb0 < nkb) {
        const int lr = tid >> 1, lc = (tid & 1) * 16;
        if (lr < nr) {
            *(uint4*) &s_xq[lr][lc] = *(const uint4*) (hq + (size_t) (r0 + lr) * K + (size_t) kb0 * 32 + lc);
            if ((tid & 1) == 0) s_xd[lr][0] = hd[(size_t) (r0 + lr) * nkb + kb0];
        } else {
            *(uint4*) &s_xq[lr][lc] = make_uint4(0u, 0u, 0u, 0u);
            if ((tid & 1) == 0) s_xd[lr][0] = 0.0f;
        }
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int r = h * 32 + (tid >> 2), u = tid & 3;
            if (c0 + r < N) {
                const uint8_t* blk = wd + (size_t) (c0 + r) * rb + (size_t) kb0 * 18;
                if (u == 0) s_dwd[0][r] = __half2float(__ushort_as_half(*(const uint16_t*) blk));
                const uint16_t h0 = *(const uint16_t*) (blk + 2 + 4 * u);
                const uint16_t h1 = *(const uint16_t*) (blk + 4 + 4 * u);
                const uint32_t q = (uint32_t) h0 | ((uint32_t) h1 << 16);
                *(uint32_t*) &s_wd[0][r][4 * u] = __vsub4(q & 0x0f0f0f0fu, 0x08080808u);
                *(uint32_t*) &s_wd[0][r][16 + 4 * u] = __vsub4((q >> 4) & 0x0f0f0f0fu, 0x08080808u);
            } else {
                if (u == 0) s_dwd[0][r] = 0.0f;
                *(uint32_t*) &s_wd[0][r][4 * u] = 0u;
                *(uint32_t*) &s_wd[0][r][16 + 4 * u] = 0u;
            }
        }
        __syncthreads();
        if (warp_active) {
            const uint32_t a0 = *(const uint32_t*) &s_xq[row_a0][4 * t];
            const uint32_t a1 = *(const uint32_t*) &s_xq[row_a1][4 * t];
            const uint32_t a2 = *(const uint32_t*) &s_xq[row_a0][16 + 4 * t];
            const uint32_t a3 = *(const uint32_t*) &s_xq[row_a1][16 + 4 * t];
            const float dxa0 = s_xd[row_a0][0], dxa1 = s_xd[row_a1][0];
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int cr = j * 8 + g;
                const uint32_t b0 = *(const uint32_t*) &s_wd[0][cr][4 * t];
                const uint32_t b1 = *(const uint32_t*) &s_wd[0][cr][16 + 4 * t];
                const float dw0 = s_dwd[0][j * 8 + 2 * t], dw1 = s_dwd[0][j * 8 + 2 * t + 1];
                int d0, d1, d2, d3;
                mma_s8_m16n8k32(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
                f0[j] = fmaf(dxa0 * dw0, (float) d0, f0[j]);
                f1[j] = fmaf(dxa0 * dw1, (float) d1, f1[j]);
                f2[j] = fmaf(dxa1 * dw0, (float) d2, f2[j]);
                f3[j] = fmaf(dxa1 * dw1, (float) d3, f3[j]);
            }
        }
        __syncthreads();
    }
    if (!warp_active) return;
    if constexpr (ATOMIC_OUT) {
        if (row_a0 < nr) {
            const float w0 = s_rw[row_a0];
            float* dst = latout + (size_t) s_tok[row_a0] * N + c0;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int col0 = j * 8 + 2 * t;
                if (c0 + col0 + 1 < N) {
                    atomicAdd(&dst[col0], f0[j] * w0);
                    atomicAdd(&dst[col0 + 1], f1[j] * w0);
                }
            }
        }
        if (row_a1 < nr) {
            const float w1 = s_rw[row_a1];
            float* dst = latout + (size_t) s_tok[row_a1] * N + c0;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int col0 = j * 8 + 2 * t;
                if (c0 + col0 + 1 < N) {
                    atomicAdd(&dst[col0], f2[j] * w1);
                    atomicAdd(&dst[col0 + 1], f3[j] * w1);
                }
            }
        }
    } else {
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int col0 = c0 + j * 8 + 2 * t;
            if (col0 + 1 < N) {
                if (row_a0 < nr)
                    *(__half2*) &sy16[(size_t) (r0 + row_a0) * N + col0] = __floats2half2_rn(f0[j], f1[j]);
                if (row_a1 < nr)
                    *(__half2*) &sy16[(size_t) (r0 + row_a1) * N + col0] = __floats2half2_rn(f2[j], f3[j]);
            }
        }
    }
}
#endif

// ---------------------------------------------------------------- a draft's top token
__global__ void __launch_bounds__(1024) top1_kernel(const float* __restrict__ row, int n, float* __restrict__ out) {
    __shared__ float sv[32];
    __shared__ int si[32];
    float best = -INFINITY;
    int bi = 0x7fffffff;
    for (int i = threadIdx.x; i < n; i += blockDim.x)
        if (row[i] > best) best = row[i], bi = i;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        const float ob = __shfl_xor_sync(0xffffffffu, best, o);
        const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
        if (ob > best || (ob == best && oi < bi)) best = ob, bi = oi;
    }
    const int w = threadIdx.x >> 5, l = threadIdx.x & 31;
    if (l == 0) sv[w] = best, si[w] = bi;
    __syncthreads();
    if (w == 0) {
        best = l < (int) (blockDim.x >> 5) ? sv[l] : -INFINITY;
        bi = l < (int) (blockDim.x >> 5) ? si[l] : 0x7fffffff;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            const float ob = __shfl_xor_sync(0xffffffffu, best, o);
            const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
            if (ob > best || (ob == best && oi < bi)) best = ob, bi = oi;
        }
        if (l == 0) sv[0] = best, si[0] = bi;
    }
    __syncthreads();
    const float m = sv[0];
    float sum = 0.0f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) sum += expf(row[i] - m);
    sum = block_sum(sum);
    if (threadIdx.x == 0) {
        out[0] = __int_as_float(si[0]);
        out[1] = 1.0f / sum;
    }
}

// ... over several blocks: each its slice's top value (ties: the lower id) and sum of exp(v - its top), the last block to
// finish combining them in block order (one launch)
constexpr int kTop1Blocks = 64;
__device__ unsigned g_top1_done = 0;
__device__ float g_top1_part[kTop1Blocks * 3];
// (PART: a part of a row - its top value, that one's index and its sum of exp(v - top), for the whole row's to be made
//  of its parts': out[0..2])
template <bool PART>
__global__ void __launch_bounds__(256) top1_multi_kernel(const float* __restrict__ row, int n, float* __restrict__ out) {
    __shared__ float sv[8];
    __shared__ int si[8];
    __shared__ bool last;
    const int per = (n + gridDim.x - 1) / gridDim.x, a0 = blockIdx.x * per, a1 = min(n, a0 + per);
    float best = -INFINITY;
    int bi = 0x7fffffff;
    for (int i = a0 + threadIdx.x; i < a1; i += blockDim.x)
        if (row[i] > best) best = row[i], bi = i;
    const int w = threadIdx.x >> 5, l = threadIdx.x & 31;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        const float ob = __shfl_xor_sync(0xffffffffu, best, o);
        const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
        if (ob > best || (ob == best && oi < bi)) best = ob, bi = oi;
    }
    if (l == 0) sv[w] = best, si[w] = bi;
    __syncthreads();
    if (threadIdx.x == 0) {
        for (int k = 1; k < 8; ++k)
            if (sv[k] > sv[0] || (sv[k] == sv[0] && si[k] < si[0])) sv[0] = sv[k], si[0] = si[k];
    }
    __syncthreads();
    const float m = sv[0];
    float sum = 0.0f;
    for (int i = a0 + threadIdx.x; i < a1; i += blockDim.x) sum += expf(row[i] - m);
    sum = block_sum(sum);
    if (threadIdx.x == 0) {
        g_top1_part[blockIdx.x * 3 + 0] = m;
        g_top1_part[blockIdx.x * 3 + 1] = __int_as_float(si[0]);
        g_top1_part[blockIdx.x * 3 + 2] = sum;
        __threadfence();
        last = atomicAdd(&g_top1_done, 1u) == gridDim.x - 1;
    }
    __syncthreads();
    if (!last || threadIdx.x != 0) return;
    __threadfence();
    float M = -INFINITY;
    int I = 0x7fffffff;
    for (int b = 0; b < (int) gridDim.x; ++b) {
        const float v = ((volatile float*) g_top1_part)[b * 3];
        const int ix = __float_as_int(((volatile float*) g_top1_part)[b * 3 + 1]);
        if (v > M || (v == M && ix < I)) M = v, I = ix;
    }
    float S = 0.0f;
    for (int b = 0; b < (int) gridDim.x; ++b) {
        const float v = ((volatile float*) g_top1_part)[b * 3];
        if (v > -INFINITY) S += ((volatile float*) g_top1_part)[b * 3 + 2] * expf(v - M);
    }
    if constexpr (PART) {
        out[0] = M;
        out[1] = __int_as_float(I);
        out[2] = S;
        out[3] = 0.0f;
    } else {
        out[0] = __int_as_float(I);
        out[1] = 1.0f / S;
    }
    g_top1_done = 0;
}

// ---------------------------------------------------------------- Engram
__device__ __forceinline__ float f8e4m3(uint8_t x) {
    const int ax = x & 0x7f;
    if (ax == 0x7f) return __int_as_float(0x7fc00000);
    const int e = (ax >> 3) & 0xf, m = ax & 7;
    const float v = e == 0 ? ldexpf((float) m, -9) : ldexpf(1.0f + (float) m / 8.0f, e - 7);
    return (x & 0x80) ? -v : v;
}
// a block (dim threads, dim <= 1024) a (column, token)
__global__ void engram_rows_kernel(const uint8_t* __restrict__ rows, const float* __restrict__ valid, int T, int cols,
                                   int dim, const float* __restrict__ ln, float eps, float* __restrict__ r,
                                   const float* __restrict__ scale) {
    const int col = blockIdx.x, i = threadIdx.x;
    for (int t = (int) blockIdx.y; t < T; t += (int) gridDim.y) {
        float v = i < dim ? f8e4m3(rows[((size_t) t * cols + col) * dim + i]) : 0.0f;
        if (scale != nullptr) v *= scale[(size_t) t * cols + col];
        const float ss = block_sum(v * v);
        const float rr = 1.0f / sqrtf(ss / (float) dim + eps);
        if (i < dim) r[((size_t) t * cols + col) * dim + i] = v * rr * ln[(size_t) col * dim + i] * valid[t];
        if (t + (int) gridDim.y < T) __syncthreads();
    }
}
__global__ void engram_rows_bf16_kernel(const uint16_t* __restrict__ rows, const float* __restrict__ valid, int T,
                                        int cols, int dim, const float* __restrict__ ln, float eps,
                                        float* __restrict__ r) {
    const int col = blockIdx.x, i = threadIdx.x;
    for (int t = (int) blockIdx.y; t < T; t += (int) gridDim.y) {
        float v = i < dim ? __uint_as_float((uint32_t) rows[((size_t) t * cols + col) * dim + i] << 16) : 0.0f;
        const float ss = block_sum(v * v);
        const float rr = 1.0f / sqrtf(ss / (float) dim + eps);
        if (i < dim) r[((size_t) t * cols + col) * dim + i] = v * rr * ln[(size_t) col * dim + i] * valid[t];
        if (t + (int) gridDim.y < T) __syncthreads();
    }
}
// Parallel block-per-(token, stream) Engram mix: grid (T, hc) gives 32..64 blocks on multi-SM GPUs instead of T
// blocks, with identical full-block reductions over E and L2-cached value stream reads.
__global__ void __launch_bounds__(256) engram_mix_fast_kernel(float* __restrict__ x, const float* __restrict__ kv,
                                                              const float* __restrict__ kv_b, int hc, int E,
                                                              const float* __restrict__ egate,
                                                              const float* __restrict__ gamma,
                                                              const float* __restrict__ hcs,
                                                              const float* __restrict__ valid, float eps) {
    const int t = (int) blockIdx.x, s = (int) blockIdx.y;
    if (valid[t] == 0.0f) return;
    const float* kt = kv + (size_t) t * (hc + 1) * E;
    float* xts = x + ((size_t) t * hc + s) * E;
    const float* kts = kt + (size_t) s * E;
    const float* kbs = kv_b + (size_t) s * E;
    const float* egs = egate + (size_t) s * E;
    const float* ktv = kt + (size_t) hc * E;
    const float* kbv = kv_b + (size_t) hc * E;
    float sx = 0.0f, sk = 0.0f, sd = 0.0f, sv = 0.0f;
    for (int d = (int) threadIdx.x; d < E; d += 256) {
        const float xv = xts[d], kvv = kts[d] + kbs[d], vv = ktv[d] + kbv[d];
        sx += xv * xv;
        sk += kvv * kvv;
        sd += xv * kvv * egs[d];
        sv += vv * vv;
    }
    sx = block_sum(sx);
    sk = block_sum(sk);
    sd = block_sum(sd);
    sv = block_sum(sv);
    const float rx = 1.0f / sqrtf(sx / (float) E + eps);
    const float rk = 1.0f / sqrtf(sk / (float) E + eps);
    const float dot = sd * rx * rk / sqrtf((float) E);
    const float mag = sqrtf(fmaxf(fabsf(dot), 1e-6f));
    const float gate = sigmoidf_(dot < 0.0f ? -mag : mag);
    const float rv = 1.0f / sqrtf(sv / (float) E + eps);
    const float* hcss = hcs + (size_t) s * E;
    for (int d = (int) threadIdx.x; d < E; d += 256) {
        const float sig = (ktv[d] + kbv[d]) * rv * gamma[d];
        xts[d] += sig * (gate + hcss[d]);
    }
}
// Vectorized in-place BF16 residual engram_mix (eliminates 2x50 MB D2D + bf16<->f32 round-trip per Engram layer!)
__global__ void __launch_bounds__(256)
engram_mix_fast_bf16_kernel(uint16_t* __restrict__ x16, const float* __restrict__ kv, const float* __restrict__ kv_b,
                            int hc, int E, const float* __restrict__ egate, const float* __restrict__ gamma,
                            const float* __restrict__ hcs, const float* __restrict__ valid, float eps) {
    const int t = (int) blockIdx.x, s = (int) blockIdx.y;
    if (valid[t] == 0.0f) return;
    const int E4 = E >> 2;
    const float* kt = kv + (size_t) t * (hc + 1) * E;
    uint2* xts = (uint2*) (x16 + ((size_t) t * hc + s) * E);
    const float4* kts = (const float4*) (kt + (size_t) s * E);
    const float4* kbs = (const float4*) (kv_b + (size_t) s * E);
    const float4* egs = (const float4*) (egate + (size_t) s * E);
    const float4* ktv = (const float4*) (kt + (size_t) hc * E);
    const float4* kbv = (const float4*) (kv_b + (size_t) hc * E);
    float sx = 0.0f, sk = 0.0f, sd = 0.0f, sv = 0.0f;
    for (int d = (int) threadIdx.x; d < E4; d += 256) {
        const float4 xv = bf16x4_to_f32(xts[d]);
        const float4 ka = kts[d], kb = kbs[d], eg = egs[d], va = ktv[d], vb = kbv[d];
        const float4 kvv = make_float4(ka.x + kb.x, ka.y + kb.y, ka.z + kb.z, ka.w + kb.w);
        const float4 vv = make_float4(va.x + vb.x, va.y + vb.y, va.z + vb.z, va.w + vb.w);
        sx += xv.x * xv.x + xv.y * xv.y + xv.z * xv.z + xv.w * xv.w;
        sk += kvv.x * kvv.x + kvv.y * kvv.y + kvv.z * kvv.z + kvv.w * kvv.w;
        sd += xv.x * kvv.x * eg.x + xv.y * kvv.y * eg.y + xv.z * kvv.z * eg.z + xv.w * kvv.w * eg.w;
        sv += vv.x * vv.x + vv.y * vv.y + vv.z * vv.z + vv.w * vv.w;
    }
    sx = block_sum(sx);
    sk = block_sum(sk);
    sd = block_sum(sd);
    sv = block_sum(sv);
    const float rx = 1.0f / sqrtf(sx / (float) E + eps);
    const float rk = 1.0f / sqrtf(sk / (float) E + eps);
    const float dot = sd * rx * rk / sqrtf((float) E);
    const float mag = sqrtf(fmaxf(fabsf(dot), 1e-6f));
    const float gate = sigmoidf_(dot < 0.0f ? -mag : mag);
    const float rv = 1.0f / sqrtf(sv / (float) E + eps);
    const float4* hcss = (const float4*) (hcs + (size_t) s * E);
    const float4* gam = (const float4*) gamma;
    for (int d = (int) threadIdx.x; d < E4; d += 256) {
        float4 xv = bf16x4_to_f32(xts[d]);
        const float4 va = ktv[d], vb = kbv[d], gm = gam[d], hs = hcss[d];
        xv.x += (va.x + vb.x) * rv * gm.x * (gate + hs.x);
        xv.y += (va.y + vb.y) * rv * gm.y * (gate + hs.y);
        xv.z += (va.z + vb.z) * rv * gm.z * (gate + hs.z);
        xv.w += (va.w + vb.w) * rv * gm.w * (gate + hs.w);
        xts[d] = f32_to_bf16x4(xv);
    }
}
__global__ void engram_mix_kernel(float* __restrict__ x, const float* __restrict__ kv, const float* __restrict__ kv_b,
                                  int hc, int E, const float* __restrict__ egate, const float* __restrict__ gamma,
                                  const float* __restrict__ hcs, const float* __restrict__ valid, float eps) {
    __shared__ float s_gate[8];
    __shared__ float s_rv;
    const int t = blockIdx.x;
    if (valid[t] == 0.0f) return;   // (uniform: the whole block)
    const float* kt = kv + (size_t) t * (hc + 1) * E;
    float* xt = x + (size_t) t * hc * E;
    for (int s = 0; s < hc; ++s) {
        float sx = 0.0f, sk = 0.0f, sd = 0.0f;
        for (int d = threadIdx.x; d < E; d += blockDim.x) {
            const float xv = xt[(size_t) s * E + d], kvv = kt[(size_t) s * E + d] + kv_b[(size_t) s * E + d];
            sx += xv * xv;
            sk += kvv * kvv;
            sd += xv * kvv * egate[(size_t) s * E + d];
        }
        sx = block_sum(sx);
        sk = block_sum(sk);
        sd = block_sum(sd);
        if (threadIdx.x == 0) {
            const float rx = 1.0f / sqrtf(sx / (float) E + eps), rk = 1.0f / sqrtf(sk / (float) E + eps);
            const float dot = sd * rx * rk / sqrtf((float) E);
            const float mag = sqrtf(fmaxf(fabsf(dot), 1e-6f));
            s_gate[s] = sigmoidf_(dot < 0.0f ? -mag : mag);
        }
    }
    float sv = 0.0f;
    for (int d = threadIdx.x; d < E; d += blockDim.x) {
        const float v = kt[(size_t) hc * E + d] + kv_b[(size_t) hc * E + d];
        sv += v * v;
    }
    sv = block_sum(sv);
    if (threadIdx.x == 0) s_rv = 1.0f / sqrtf(sv / (float) E + eps);
    __syncthreads();
    for (int d = threadIdx.x; d < E; d += blockDim.x) {
        const float sig = (kt[(size_t) hc * E + d] + kv_b[(size_t) hc * E + d]) * s_rv * gamma[d];
        for (int s = 0; s < hc; ++s) xt[(size_t) s * E + d] += sig * (s_gate[s] + hcs[(size_t) s * E + d]);
    }
}

// ---------------------------------------------------------------- the indexer
// a block (dim threads) a new group
template <typename P, typename V>   // (the pooled keys' and the value | gate ring's types: float, or __half with --kv q8)
__global__ void ix_pool_kernel(const V* __restrict__ ivg, int ring, int g0, int kpool, int dim,
                               const float* __restrict__ ape, const float* __restrict__ w, float eps, int n_rot,
                               float base, P* __restrict__ pooled) {
    __shared__ float sv[1024];
    const int g = g0 + blockIdx.x, c = threadIdx.x;
    float lg[8], mx = -INFINITY;
    for (int k = 0; k < kpool; ++k) {
        const int p = g * kpool + k;
        lg[k] = (float) ivg[(size_t) (p % ring) * 2 * dim + dim + c] + ape[(size_t) k * dim + c];
        mx = fmaxf(mx, lg[k]);
    }
    float den = 0.0f, num = 0.0f;
    for (int k = 0; k < kpool; ++k) {
        const int p = g * kpool + k;
        const float e = expf(lg[k] - mx);
        den += e;
        num += e * (float) ivg[(size_t) (p % ring) * 2 * dim + c];
    }
    const float v = num / den;
    const float ss = block_sum(v * v);
    sv[c] = v / sqrtf(ss / (float) dim + eps) * w[c];
    __syncthreads();
    const int nope = dim - n_rot;
    if (c >= nope && ((c - nope) & 1) == 0) {
        float a = sv[c], b = sv[c + 1];
        rope_pair(a, b, (float) (g * kpool), (c - nope) / 2, n_rot, base);
        sv[c] = a;
        sv[c + 1] = b;
    }
    __syncthreads();
    pooled[(size_t) g * dim + c] = (P) sv[c];
}
template <typename P, typename V>
__global__ void ix_pool_dev_kernel(const V* __restrict__ ivg, int ring, const int* __restrict__ pos, int T, int kpool,
                                   int dim, const float* __restrict__ ape, const float* __restrict__ w, float eps,
                                   int n_rot, float base, P* __restrict__ pooled) {
    __shared__ float sv[1024];
    const int g0 = pos[0] / kpool, g1 = (pos[T - 1] + 1) / kpool;
    if ((int) blockIdx.x >= g1 - g0) return;
    const int g = g0 + (int) blockIdx.x, c = threadIdx.x;
    float lg[8], mx = -INFINITY;
    for (int k = 0; k < kpool; ++k) {
        const int p = g * kpool + k;
        lg[k] = (float) ivg[(size_t) (p % ring) * 2 * dim + dim + c] + ape[(size_t) k * dim + c];
        mx = fmaxf(mx, lg[k]);
    }
    float den = 0.0f, num = 0.0f;
    for (int k = 0; k < kpool; ++k) {
        const int p = g * kpool + k;
        const float e = expf(lg[k] - mx);
        den += e;
        num += e * (float) ivg[(size_t) (p % ring) * 2 * dim + c];
    }
    const float v = num / den;
    const float ss = block_sum(v * v);
    sv[c] = v / sqrtf(ss / (float) dim + eps) * w[c];
    __syncthreads();
    const int nope = dim - n_rot;
    if (c >= nope && ((c - nope) & 1) == 0) {
        float a = sv[c], b = sv[c + 1];
        rope_pair(a, b, (float) (g * kpool), (c - nope) / 2, n_rot, base);
        sv[c] = a;
        sv[c + 1] = b;
    }
    __syncthreads();
    pooled[(size_t) g * dim + c] = (P) sv[c];
}
template <typename P, typename V>
__global__ void ix_pool_dev_batch_kernel(BatchPtrs ivgs, int ring, const int* __restrict__ pos, int kpool,
                                         int dim, const float* __restrict__ ape, const float* __restrict__ w,
                                         float eps, int n_rot, float base, BatchPtrs pooleds) {
    __shared__ float sv[1024];
    const int t = (int) blockIdx.y;
    const int pt = pos[t];
    if ((pt + 1) % kpool != 0) return;
    const int g = pt / kpool, c = threadIdx.x;
    const V* ivg = (const V*) ivgs.p[t];
    P* pooled = (P*) pooleds.p[t];
    float lg[8], mx = -INFINITY;
    for (int k = 0; k < kpool; ++k) {
        const int p = g * kpool + k;
        lg[k] = (float) ivg[(size_t) (p % ring) * 2 * dim + dim + c] + ape[(size_t) k * dim + c];
        mx = fmaxf(mx, lg[k]);
    }
    float den = 0.0f, num = 0.0f;
    for (int k = 0; k < kpool; ++k) {
        const int p = g * kpool + k;
        const float e = expf(lg[k] - mx);
        den += e;
        num += e * (float) ivg[(size_t) (p % ring) * 2 * dim + c];
    }
    const float v = num / den;
    const float ss = block_sum(v * v);
    sv[c] = v / sqrtf(ss / (float) dim + eps) * w[c];
    __syncthreads();
    const int nope = dim - n_rot;
    if (c >= nope && ((c - nope) & 1) == 0) {
        float a = sv[c], b = sv[c + 1];
        rope_pair(a, b, (float) (g * kpool), (c - nope) / 2, n_rot, base);
        sv[c] = a;
        sv[c + 1] = b;
    }
    __syncthreads();
    pooled[(size_t) g * dim + c] = (P) sv[c];
}
__global__ void kv_copy_rows_kernel(const uint8_t* __restrict__ cache, uint8_t* __restrict__ dst,
                                    const int* __restrict__ pos, size_t rb) {
    const int t = (int) blockIdx.x;
    const uint8_t* src = cache + (size_t) pos[t] * rb;
    uint8_t* out = dst + (size_t) t * rb;
    if ((rb & 15u) == 0u && (((uintptr_t) src | (uintptr_t) out) & 15u) == 0u) {
        const size_t n16 = rb >> 4;
        const uint4* s4 = (const uint4*) src;
        uint4* d4 = (uint4*) out;
        for (size_t i = threadIdx.x; i < n16; i += blockDim.x) d4[i] = s4[i];
    } else {
        for (size_t i = threadIdx.x; i < rb; i += blockDim.x) out[i] = src[i];
    }
}
// grid (ceil(n_pool / 256), T): a thread a pool
__device__ __forceinline__ float4 pooled4(const float* p, int i) { return ((const float4*) p)[i]; }
__device__ __forceinline__ float4 pooled4(const __half* p, int i) {
    const uint2 u = ((const uint2*) p)[i];
    const float2 a = __half22float2(*(const __half2*) &u.x), b = __half22float2(*(const __half2*) &u.y);
    return make_float4(a.x, a.y, b.x, b.y);
}
// (groups i and i + 1 - 8 values - at once)
__device__ __forceinline__ void pooled8(const float* p, int i, float4& a, float4& b) {
    a = ((const float4*) p)[i];
    b = ((const float4*) p)[i + 1];
}
__device__ __forceinline__ void pooled8(const __half* p, int i, float4& a, float4& b) {
    const uint4 u = ((const uint4*) p)[i / 2];
    const float2 a0 = __half22float2(*(const __half2*) &u.x), a1 = __half22float2(*(const __half2*) &u.y);
    const float2 b0 = __half22float2(*(const __half2*) &u.z), b1 = __half22float2(*(const __half2*) &u.w);
    a = make_float4(a0.x, a0.y, a1.x, a1.y);
    b = make_float4(b0.x, b0.y, b1.x, b1.y);
}
template <typename P>
__global__ void __launch_bounds__(256) ix_score_kernel(const float* __restrict__ q, const float* __restrict__ wt,
                                                       int T, int heads, int dim, const P* __restrict__ pooled,
                                                       const int* __restrict__ pos, int kpool, int n_pool,
                                                       float* __restrict__ score, size_t ld) {
    extern __shared__ float sq[];   // [heads][dim], then wt[heads]
    const int g = blockIdx.x * blockDim.x + threadIdx.x;
    for (int t = (int) blockIdx.y; t < T; t += (int) gridDim.y) {
        for (int i = threadIdx.x; i < heads * dim; i += blockDim.x) sq[i] = q[(size_t) t * heads * dim + i];
        for (int i = threadIdx.x; i < heads; i += blockDim.x) sq[heads * dim + i] = wt[(size_t) t * heads + i];
        __syncthreads();
        if (g < n_pool || n_pool < 0) {
            const int np_lim = n_pool >= 0 ? n_pool : (pos[t] / kpool);
            const int nv = pos[t] / kpool;
            for (int gi = (int) blockIdx.x * blockDim.x + threadIdx.x; gi < np_lim; gi += (int) gridDim.x * blockDim.x) {
                float out = -INFINITY;
                if (gi < nv) {
                    float acc[16];
#pragma unroll
                    for (int h = 0; h < 16; ++h) acc[h] = 0.0f;
                    const P* pk = pooled + (size_t) gi * dim;
                    for (int i2 = 0; i2 < dim / 4; i2 += 2) {   // (two groups of 4 values a pass: F16 keys in one 16-byte load)
                        float4 k2[2];
                        pooled8(pk, i2, k2[0], k2[1]);
#pragma unroll
                        for (int u = 0; u < 2; ++u) {
                            const float4 kk = k2[u];
                            const int i = i2 + u;
#pragma unroll
                            for (int h = 0; h < 16; ++h)
                                if (h < heads) {
                                    const float* qh = sq + h * dim + 4 * i;
                                    acc[h] = fmaf(qh[0], kk.x, fmaf(qh[1], kk.y, fmaf(qh[2], kk.z, fmaf(qh[3], kk.w, acc[h]))));
                                }
                        }
                    }
                    out = 0.0f;
#pragma unroll
                    for (int h = 0; h < 16; ++h)
                        if (h < heads) out = fmaf(fmaxf(acc[h], 0.0f), sq[heads * dim + h], out);
                }
                score[(size_t) t * ld + gi] = out;
            }
        }
        if (t + (int) gridDim.y < T) __syncthreads();
    }
}
// Coalesced + multi-token tiled ix_score for Hy4-flash's indexer (16 heads x 128 dims): a block of 256 threads scores
// TB tokens x (256 / TB) pools, staging dim=128 in 4 tiles of 32 floats with coalesced 16-byte loads.  Every token's
// per-head FMA order matches ix_score_kernel bit-for-bit.
template <typename P, int TB>
__global__ void __launch_bounds__(256) ix_score_tiled_kernel(const float* __restrict__ q, const float* __restrict__ wt,
                                                             int T, const P* __restrict__ pooled,
                                                             const int* __restrict__ pos, int kpool, int n_pool,
                                                             float* __restrict__ score, size_t ld, int top = 0) {
    if (top > 0 && (pos[T - 1] / kpool) <= top) return;
    constexpr int GP = 256 / TB;
    __shared__ float sp[GP][33];
    __shared__ float sq[TB][16][32];
    __shared__ float sw[TB][16];
    const int tid = threadIdx.x;
    const int dt = tid / GP, dg = tid % GP;
    const int np_lim = n_pool >= 0 ? n_pool : (pos[T - 1] / kpool);
    if ((int) blockIdx.x * GP >= np_lim) return;
    for (int t0 = (int) blockIdx.y * TB; t0 < T; t0 += (int) gridDim.y * TB) {
        const int t = t0 + dt;
        if (tid < TB * 16) {
            const int tt = t0 + (tid >> 4), hh = tid & 15;
            sw[tid >> 4][hh] = tt < T ? wt[(size_t) tt * 16 + hh] : 0.0f;
        }
        const bool live_t = t < T;
        const int nv = live_t ? pos[t] / kpool : 0;
        for (int g0 = (int) blockIdx.x * GP; g0 < np_lim; g0 += (int) gridDim.x * GP) {
            const int g = g0 + dg;
            const bool live_g = g < np_lim;
            const bool active = live_t && live_g && g < nv;
            float acc[16];
#pragma unroll
            for (int h = 0; h < 16; ++h) acc[h] = 0.0f;
            for (int d0 = 0; d0 < 128; d0 += 32) {
                for (int it = tid; it < GP * 8; it += 256) {
                    const int r = it >> 3, c = it & 7;
                    if (g0 + r < np_lim) {
                        const float4 v = pooled4(pooled + (size_t) (g0 + r) * 128 + d0, c);
                        sp[r][4 * c + 0] = v.x;
                        sp[r][4 * c + 1] = v.y;
                        sp[r][4 * c + 2] = v.z;
                        sp[r][4 * c + 3] = v.w;
                    }
                }
                for (int it = tid; it < TB * 128; it += 256) {
                    const int tt_l = it >> 7, hh = (it >> 3) & 15, c = it & 7;
                    const int tt = t0 + tt_l;
                    if (tt < T) {
                        const float4 v = ((const float4*) (q + ((size_t) tt * 16 + hh) * 128 + d0))[c];
                        sq[tt_l][hh][4 * c + 0] = v.x;
                        sq[tt_l][hh][4 * c + 1] = v.y;
                        sq[tt_l][hh][4 * c + 2] = v.z;
                        sq[tt_l][hh][4 * c + 3] = v.w;
                    }
                }
                __syncthreads();
                if (active) {
                    const float* pk = sp[dg];
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        const float k0 = pk[4 * i + 0], k1 = pk[4 * i + 1], k2 = pk[4 * i + 2], k3 = pk[4 * i + 3];
#pragma unroll
                        for (int h = 0; h < 16; ++h) {
                            const float* qh = sq[dt][h] + 4 * i;
                            acc[h] = fmaf(qh[0], k0, fmaf(qh[1], k1, fmaf(qh[2], k2, fmaf(qh[3], k3, acc[h]))));
                        }
                    }
                }
                __syncthreads();
            }
            if (live_t && live_g) {
                float out = -INFINITY;
                if (g < nv) {
                    out = 0.0f;
#pragma unroll
                    for (int h = 0; h < 16; ++h) out = fmaf(fmaxf(acc[h], 0.0f), sw[dt][h], out);
                }
                score[(size_t) t * ld + g] = out;
            }
        }
        if (t0 + (int) gridDim.y * TB < T) __syncthreads();
    }
}
// The same scores on an RDNA GPU's matrix cores (16 heads of 128 dimensions): maya-ds4's WMMA indexer pattern on these
// pools - a warp a token, its 16 heads' query split into an F16 high and a low part held as A (8 k-steps); the pools
// in tiles of 64 staged into shared memory as F16 for the block's 8 tokens (the next tile's loads in flight under this
// one's products), B = 16 of them; a lane's 8 heads' products of its pool, relu, the head weights, the other half of
// the wave's 8 (lane ^ 16).  Grid (ceil(n_pool / kIxPB), ceil(T / 8)).  The pools rounded to F16 (an 8-bit cache's are
// F16 already), the sums in another order: past ix_gemm_from on the prompt path alone (as ix_gemm's GEMMs).
constexpr int kIxTile = 64, kIxPB = 512, kIxLD = 128 + 8;
template <typename P>
__global__ void __launch_bounds__(256) ix_score_wmma_kernel(const float* __restrict__ q, const float* __restrict__ wt,
                                                            int T, const P* __restrict__ pooled,
                                                            const int* __restrict__ pos, int kpool, int n_pool,
                                                            float* __restrict__ score, size_t ld) {
#if defined(MAYA_RDNA_WMMA)
    using namespace maya::kernels;
    __shared__ __align__(16) _Float16 ks[kIxTile * kIxLD];
    const int lane = threadIdx.x & 31, wp = threadIdx.x >> 5, m16 = lane & 15, hi = lane >> 4;
    const int t = blockIdx.y * 8 + wp, g0 = blockIdx.x * kIxPB, g1 = min(n_pool, g0 + kIxPB);
    const bool live = t < T;
    const int nv = live ? pos[t] / kpool : 0;
    HyFrag qa[8], qb[8];
    float w8[8];
    if (live) {
        const float* qh = q + ((size_t) t * 16 + m16) * 128;
#pragma unroll
        for (int kk = 0; kk < 8; ++kk)
#pragma unroll
            for (int e = 0; e < kFrag; ++e) {
                const float v = qh[kk * 16 + hy_offset() + e];
                const _Float16 h = (_Float16) v;
                qa[kk][e] = h;
                qb[kk][e] = (_Float16) (v - (float) h);
            }
#pragma unroll
        for (int i = 0; i < 8; ++i) w8[i] = wt[(size_t) t * 16 + wmma_row(i, hi)];
    }
    // the staging: a tile's 64 pools x 16 groups of 8 values - thread x's groups x, x + 256, x + 512, x + 768
    float4 nx[4][2];
    auto fetch = [&](int f0) {
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int i = (int) threadIdx.x + 256 * k, r = i >> 4, c = i & 15;
            if (f0 + r < g1) pooled8(pooled + (size_t) (f0 + r) * 128, 2 * c, nx[k][0], nx[k][1]);
            else nx[k][0] = nx[k][1] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
    };
    auto stage = [&]() {
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int i = (int) threadIdx.x + 256 * k, r = i >> 4, c = i & 15;
            const float v[8] = {nx[k][0].x, nx[k][0].y, nx[k][0].z, nx[k][0].w,
                                nx[k][1].x, nx[k][1].y, nx[k][1].z, nx[k][1].w};
            _Float16 o[8];
#pragma unroll
            for (int e = 0; e < 8; ++e) o[e] = (_Float16) v[e];
            *(uint4*) (ks + r * kIxLD + 8 * c) = *(const uint4*) o;
        }
    };
    fetch(g0);
    for (int f0 = g0; f0 < g1; f0 += kIxTile) {
        stage();
        lds_sync();
        if (f0 + kIxTile < g1) fetch(f0 + kIxTile);
        if (live) {
#pragma unroll
            for (int sub = 0; sub < kIxTile / 16; ++sub) {
                const int g = f0 + sub * 16 + m16;
                if (f0 + sub * 16 >= g1) break;
                wmma_f8 c = {};
#pragma unroll
                for (int kk = 0; kk < 8; ++kk) {   // B: pool g's dimensions kk * 16 .. + 15
                    const uint4* kr = (const uint4*) (ks + (sub * 16 + m16) * kIxLD + kk * 16);
                    const HyFrag kb = hy_load(kr);
                    c = hy_mma(qa[kk], kb, c);
                    c = hy_mma(qb[kk], kb, c);
                }
                float s = 0.0f;
#pragma unroll
                for (int i = 0; i < 8; ++i) s = fmaf(fmaxf(c[i], 0.0f), w8[i], s);
                s += __shfl_xor_sync(0xffffffffu, s, 16);
                if (hi == 0 && g < g1) score[(size_t) t * ld + g] = g < nv ? s : -INFINITY;
            }
        }
        lds_sync();
    }
#else
    (void) q, (void) wt, (void) T, (void) pooled, (void) pos, (void) kpool, (void) n_pool, (void) score, (void) ld;
#endif
}
// The scores from the heads' dot products a GEMM left in S (column (t, h), row g - g0; ldS apart): grid
// (ceil(n / 256), T), a thread a pool - the heads summed in ix_score_kernel's order
__global__ void ix_reduce_kernel(const float* __restrict__ S, size_t ldS, const float* __restrict__ wt, int T,
                                 int heads, const int* __restrict__ pos, int kpool, int g0, int n,
                                 float* __restrict__ score, size_t ld) {
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= n) return;
    const int g = g0 + j;
    for (int t = (int) blockIdx.y; t < T; t += (int) gridDim.y) {
        const int nv = pos[t] / kpool;
        float out = -INFINITY;
        if (g < nv) {
            out = 0.0f;
            for (int h = 0; h < heads; ++h)
                out = fmaf(fmaxf(S[(size_t) (t * heads + h) * ldS + j], 0.0f), wt[(size_t) t * heads + h], out);
        }
        score[(size_t) t * ld + g] = out;
    }
}
__device__ __forceinline__ uint32_t ord_key(float f) {
    const uint32_t u = __float_as_uint(f);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}
// a block (1024 threads) a token: the top `top` of its nv scores (radix select on the order-preserving keys, then the
// picks in index order - the ties at the threshold the lowest indices), their kpool positions each, then the tail
template <bool FAST = false>
__global__ void __launch_bounds__(1024) ix_select_kernel(const float* __restrict__ score, size_t ld,
                                                         const int* __restrict__ pos, int kpool, int top,
                                                         int* __restrict__ keys, int ldk, int* __restrict__ nk) {
    __shared__ int hist[256];
    __shared__ uint32_t s_prefix, s_mask;
    __shared__ int s_need, s_bin, s_nd;
    __shared__ int s_gt[32], s_eq[32];   // (the warps' totals, then their offsets)
    const int t = blockIdx.x, nth = blockDim.x, tid = threadIdx.x;
    const int p = pos[t], nv = p / kpool;
    const float* sc = score + (size_t) t * ld;
    int* kt = keys + (size_t) t * ldk;
    if (nv <= top) {
        for (int i = tid; i <= p; i += nth) kt[i] = i;
        if (tid == 0) nk[t] = p + 1;
        return;
    }
    if constexpr (FAST) {
        if (nv <= 4096) {
            // Bit-exact fast path for nv <= 4096: register-cached keys, warp-0 parallel exact bucket search.
            const int nsel = min(nv, top);
            uint32_t thr = 0;
            int take_eq = 0;
            uint32_t kk[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int g = tid + j * 1024;
                kk[j] = g < nv ? ord_key(sc[g]) : 0u;
            }
            if (tid == 0) { s_prefix = 0; s_mask = 0; s_need = top; }
            __syncthreads();
            for (int shift = 24; shift >= 0; shift -= 8) {
                for (int i = tid; i < 256; i += nth) hist[i] = 0;
                __syncthreads();
                const uint32_t pre = s_prefix, msk = s_mask;
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    if (tid + j * 1024 < nv && (kk[j] & msk) == pre) atomicAdd(&hist[(kk[j] >> shift) & 255u], 1);
                }
                __syncthreads();
                if (tid < 32) {
                    const int lane = tid;
                    int h[8];
#pragma unroll
                    for (int u = 0; u < 8; ++u) h[u] = hist[8 * lane + u];
                    int lsum = 0;
#pragma unroll
                    for (int u = 0; u < 8; ++u) lsum += h[u];
                    int ex = lsum;
#pragma unroll
                    for (int o = 1; o < 32; o <<= 1) {
                        const int pe = __shfl_up_sync(0xffffffffu, ex, o);
                        if (lane >= o) ex += pe;
                    }
                    const int excl = ex - lsum;   // sum of bins below this lane's group of 8
                    const int tot = __shfl_sync(0xffffffffu, ex, 31);
                    const int need0 = s_need;
                    int above = tot - (excl + lsum);   // count in bins strictly above 8*lane+7
                    int found_b = -1, found_nd = 0;
#pragma unroll
                    for (int u = 7; u >= 0; --u) {
                        const int b = 8 * lane + u;
                        if (above < need0 && need0 <= above + h[u]) {
                            found_b = b;
                            found_nd = need0 - above;
                        }
                        above += h[u];
                    }
                    if (found_b >= 0) { s_bin = found_b; s_nd = found_nd; }
                }
                __syncthreads();
                if (tid == 0) {
                    s_need = s_nd;
                    s_prefix = pre | ((uint32_t) s_bin << shift);
                    s_mask = msk | (255u << shift);
                }
                __syncthreads();
            }
            thr = s_prefix;
            take_eq = s_need;
            const int per = (nv + nth - 1) / nth, b0 = min(nv, tid * per), b1 = min(nv, b0 + per);
            uint32_t ckk[4];
            int cg = 0, ce = 0;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                ckk[j] = b0 + j < b1 ? ord_key(sc[b0 + j]) : 0u;
                if (b0 + j < b1) { cg += ckk[j] > thr; ce += ckk[j] == thr; }
            }
            const int lane = tid & 31, wp = tid >> 5;
            int ia = cg, ie = ce;
#pragma unroll
            for (int o = 1; o < 32; o <<= 1) {
                const int pa = __shfl_up_sync(0xffffffffu, ia, o), pe = __shfl_up_sync(0xffffffffu, ie, o);
                if (lane >= o) { ia += pa; ie += pe; }
            }
            if (lane == 31) { s_gt[wp] = ia; s_eq[wp] = ie; }
            __syncthreads();
            if (tid < 32) {
                const bool in = tid < (nth >> 5);
                const int ta = in ? s_gt[tid] : 0, te = in ? s_eq[tid] : 0;
                int wa = ta, we = te;
#pragma unroll
                for (int o = 1; o < 32; o <<= 1) {
                    const int pa = __shfl_up_sync(0xffffffffu, wa, o), pe = __shfl_up_sync(0xffffffffu, we, o);
                    if (lane >= o) { wa += pa; we += pe; }
                }
                if (in) { s_gt[tid] = wa - ta; s_eq[tid] = we - te; }
            }
            __syncthreads();
            int ng = s_gt[wp] + ia - cg, ne = s_eq[wp] + ie - ce;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int g = b0 + j;
                if (g >= b1) continue;
                const uint32_t k_ = ckk[j];
                int slot = -1;
                if (k_ > thr) { slot = ng + min(ne, take_eq); ++ng; }
                else if (k_ == thr) { if (ne < take_eq) slot = ng + ne; ++ne; }
                if (slot >= 0)
                    for (int k = 0; k < kpool; ++k) kt[slot * kpool + k] = g * kpool + k;
            }
            __syncthreads();
            const int ntail = p % kpool + 1;
            for (int k = tid; k < ntail; k += nth) kt[nsel * kpool + k] = nv * kpool + k;
            if (tid == 0) nk[t] = nsel * kpool + ntail;
            return;
        }
    }
    const int nsel = min(nv, top);
    uint32_t thr = 0;   // the threshold key: every key > thr picked, then ties at thr
    int take_eq = 0;    // ... how many of the ties
    if (nv > top) {
        if (tid == 0) {
            s_prefix = 0;
            s_mask = 0;
            s_need = top;
        }
        for (int shift = 24; shift >= 0; shift -= 8) {
            for (int i = tid; i < 256; i += nth) hist[i] = 0;
            __syncthreads();
            const uint32_t pre = s_prefix, msk = s_mask;
            for (int g = tid; g < nv; g += nth) {
                const uint32_t kk = ord_key(sc[g]);
                if ((kk & msk) == pre) atomicAdd(&hist[(kk >> shift) & 255u], 1);
            }
            __syncthreads();
            if (tid == 0) {
                int need = s_need, b = 255;
                for (; b > 0; --b) {
                    if (hist[b] >= need) break;
                    need -= hist[b];
                }
                s_need = need;
                s_prefix = pre | ((uint32_t) b << shift);
                s_mask = msk | (255u << shift);
            }
            __syncthreads();
        }
        thr = s_prefix;
        take_eq = s_need;   // (the picks among the keys equal to thr)
    }
    // the picks in index order: each thread a contiguous range, its counts, a block scan, then the writes
    const int per = (nv + nth - 1) / nth, b0 = min(nv, tid * per), b1 = min(nv, b0 + per);
    int cg = 0, ce = 0;
    if (nv > top)
        for (int g = b0; g < b1; ++g) {
            const uint32_t kk = ord_key(sc[g]);
            cg += kk > thr;
            ce += kk == thr;
        }
    else
        cg = b1 - b0;
    // the counts' exclusive scans (integers: the same numbers however they are added): each warp its own, the warps'
    // totals by the first warp - one thread walking 1024 entries was most of this kernel's time
    const int lane = tid & 31, wp = tid >> 5;
    int ia = cg, ie = ce;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const int pa = __shfl_up_sync(0xffffffffu, ia, o), pe = __shfl_up_sync(0xffffffffu, ie, o);
        if (lane >= o) {
            ia += pa;
            ie += pe;
        }
    }
    if (lane == 31) {
        s_gt[wp] = ia;
        s_eq[wp] = ie;
    }
    __syncthreads();
    if (tid < 32) {
        const bool in = tid < (nth >> 5);
        const int ta = in ? s_gt[tid] : 0, te = in ? s_eq[tid] : 0;
        int wa = ta, we = te;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const int pa = __shfl_up_sync(0xffffffffu, wa, o), pe = __shfl_up_sync(0xffffffffu, we, o);
            if (lane >= o) {
                wa += pa;
                we += pe;
            }
        }
        if (in) {
            s_gt[tid] = wa - ta;
            s_eq[tid] = we - te;
        }
    }
    __syncthreads();
    // a pick's slot: the picks before it in index order = the greater keys before it + the ties taken before it (the
    // first take_eq ties in index order)
    int ng = s_gt[wp] + ia - cg, ne = s_eq[wp] + ie - ce;
    for (int g = b0; g < b1; ++g) {
        int slot = -1;
        if (nv <= top) {
            slot = ng++;
        } else {
            const uint32_t kk = ord_key(sc[g]);
            if (kk > thr) {
                slot = ng + min(ne, take_eq);
                ++ng;
            } else if (kk == thr) {
                if (ne < take_eq) slot = ng + ne;
                ++ne;
            }
        }
        if (slot < 0) continue;
        for (int k = 0; k < kpool; ++k) kt[slot * kpool + k] = g * kpool + k;
    }
    __syncthreads();
    const int ntail = p % kpool + 1;
    for (int k = tid; k < ntail; k += nth) kt[nsel * kpool + k] = nv * kpool + k;
    if (tid == 0) nk[t] = nsel * kpool + ntail;
}
// a block a token: its picked pools (ix_select's keys, kpool positions a pool) as 16-bit numbers into the host's row
__global__ void ix_pack_kernel(const int* __restrict__ keys, int ldk, const int* __restrict__ pos, int kpool, int top,
                               uint16_t* wire, int ldw) {
    const int t = blockIdx.x, nsel = min(pos[t] / kpool, top);
    const int* kt = keys + (size_t) t * ldk;
    uint16_t* w = wire + (size_t) t * ldw;
    for (int j = threadIdx.x; j < nsel; j += blockDim.x) w[j] = (uint16_t) (kt[(size_t) j * kpool] / kpool);
    __threadfence_system();
}
// ... and back: the row's numbers in shared memory (16 bytes a load, past every cache), then ix_select's keys
__global__ void ix_unpack_kernel(const uint16_t* wire, int ldw, const int* __restrict__ pos, int kpool, int top,
                                 int* __restrict__ keys, int ldk, int* __restrict__ nk) {
    extern __shared__ float4 ix_row[];
    const int t = blockIdx.x, p = pos[t], nv = p / kpool, nsel = min(nv, top);
    const float4* src = (const float4*) (wire + (size_t) t * ldw);
    for (int i = threadIdx.x; i < (nsel + 7) / 8; i += blockDim.x) ix_row[i] = maya::kernels::ld_fresh_v(src + i);
    __syncthreads();
    const uint16_t* sp = (const uint16_t*) ix_row;
    int* kt = keys + (size_t) t * ldk;
    for (int i = threadIdx.x; i < nsel * kpool; i += blockDim.x) kt[i] = (int) sp[i / kpool] * kpool + i % kpool;
    const int ntail = p % kpool + 1;
    for (int k = threadIdx.x; k < ntail; k += blockDim.x) kt[nsel * kpool + k] = nv * kpool + k;
    if (threadIdx.x == 0) nk[t] = nsel * kpool + ntail;
}
struct IxP2PPtrs {
    const uint16_t* p[16];
};
__global__ void ix_unpack_p2p_kernel(IxP2PPtrs peers, int n_peers, int csb, int ksub, int ldw,
                                     const int* __restrict__ pos, int kpool, int top, int* __restrict__ keys, int ldk,
                                     int* __restrict__ nk) {
    extern __shared__ float4 ix_row[];
    const int t = blockIdx.x, p = pos[t], nv = p / kpool, nsel = min(nv, top);
    const int sb = t / ksub;
    const int grp = sb / csb;
    const int owner = (grp < n_peers) ? grp : (2 * n_peers - 1 - grp);
    const float4* src = (const float4*) (peers.p[owner] + (size_t) t * ldw);
    for (int i = threadIdx.x; i < (nsel + 7) / 8; i += blockDim.x) ix_row[i] = maya::kernels::ld_fresh_v(src + i);
    __syncthreads();
    const uint16_t* sp = (const uint16_t*) ix_row;
    int* kt = keys + (size_t) t * ldk;
    for (int i = threadIdx.x; i < nsel * kpool; i += blockDim.x) kt[i] = (int) sp[i / kpool] * kpool + i % kpool;
    const int ntail = p % kpool + 1;
    for (int k = threadIdx.x; k < ntail; k += blockDim.x) kt[nsel * kpool + k] = nv * kpool + k;
    if (threadIdx.x == 0) nk[t] = nsel * kpool + ntail;
}
// Helper: decode element i of a Q8_0 (type 8) or BF16 (type 30) embedding row on device.
__device__ __forceinline__ float dfly_decode_tok_elem(const uint8_t* row, int tok_type, int i) {
    if (tok_type == 8) {
        const uint8_t* blk = row + (size_t) (i >> 5) * 34;
        uint16_t dh = (uint16_t) blk[0] | ((uint16_t) blk[1] << 8);
        __half hh;
        memcpy(&hh, &dh, 2);
        return __half2float(hh) * (float) (int8_t) blk[2 + (i & 31)];
    }
    const uint16_t b = ((const uint16_t*) row)[i];
    const uint32_t u = (uint32_t) b << 16;
    return __uint_as_float(u);
}

__global__ void __launch_bounds__(256) dfly_embed_from_dev_kernel(const uint8_t* __restrict__ tok_d, int tok_type,
                                                                  size_t tok_ld, const int* __restrict__ id_ptr, int E,
                                                                  int n_vocab, float* __restrict__ out) {
    int id = id_ptr[0];
    if (id < 0 || id >= n_vocab) id = 0;
    const uint8_t* row = tok_d + (size_t) id * tok_ld;
    for (int i = (int) threadIdx.x; i < E; i += 256) out[i] = dfly_decode_tok_elem(row, tok_type, i);
}

__global__ void __launch_bounds__(256) dfly_prep_block_kernel(const int* __restrict__ ctl,
                                                              const uint8_t* __restrict__ tok_d, int tok_type,
                                                              size_t tok_ld, int mask_id, int E, int T, int n_vocab,
                                                              const float* __restrict__ hring, float* __restrict__ x,
                                                              float* __restrict__ e0, float* __restrict__ hl_out,
                                                              int* __restrict__ pos_out) {
    const int t = (int) blockIdx.x;
    const int tid = (int) threadIdx.x;
    int id = t == 0 ? ctl[0] : mask_id;
    if (id < 0 || id >= n_vocab) id = 0;
    const uint8_t* row = tok_d + (size_t) id * tok_ld;
    float* dst = x + (size_t) t * E;
    if (t == 0) {
        if (tid < T) pos_out[tid] = ctl[1] + tid;
        const float* hr = hring + (size_t) ctl[3] * E;
        for (int i = tid; i < E; i += 256) {
            const float v = dfly_decode_tok_elem(row, tok_type, i);
            dst[i] = v;
            e0[i] = v;
            hl_out[i] = hr[i];
        }
    } else {
        for (int i = tid; i < E; i += 256) dst[i] = dfly_decode_tok_elem(row, tok_type, i);
    }
}

__global__ void __launch_bounds__(256) add_argmax_p1_kernel(const float* __restrict__ a, const float* __restrict__ b,
                                                            int n, float* __restrict__ ws_val, int* __restrict__ ws_idx) {
    float best = -INFINITY;
    int bi = 0x7fffffff;
    int nan = 0;
    const int n4 = n >> 2;
    const float4* a4 = (const float4*) a;
    const float4* b4 = (const float4*) b;
    for (int i = (int) (blockIdx.x * blockDim.x + threadIdx.x); i < n4; i += (int) (gridDim.x * blockDim.x)) {
        const float4 va = a4[i], vb = b4[i];
        const float v0 = va.x + vb.x, v1 = va.y + vb.y, v2 = va.z + vb.z, v3 = va.w + vb.w;
        nan |= (v0 != v0) | (v1 != v1) | (v2 != v2) | (v3 != v3);
        const int base = i << 2;
        if (v0 > best) best = v0, bi = base;
        if (v1 > best) best = v1, bi = base + 1;
        if (v2 > best) best = v2, bi = base + 2;
        if (v3 > best) best = v3, bi = base + 3;
    }
    if (blockIdx.x == 0) {
        for (int i = (n4 << 2) + (int) threadIdx.x; i < n; i += (int) blockDim.x) {
            const float v = a[i] + b[i];
            nan |= (v != v);
            if (v > best) best = v, bi = i;
        }
    }
    nan = __syncthreads_or(nan);
    const int lane = (int) threadIdx.x & 31, warp = (int) threadIdx.x >> 5;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        const float ob = __shfl_xor_sync(0xffffffffu, best, o);
        const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
        if (ob > best || (ob == best && oi < bi)) best = ob, bi = oi;
    }
    __shared__ float sv[8];
    __shared__ int si[8];
    if (lane == 0) sv[warp] = best, si[warp] = bi;
    __syncthreads();
    if (threadIdx.x == 0) {
        for (int k = 1; k < 8; ++k)
            if (sv[k] > sv[0] || (sv[k] == sv[0] && si[k] < si[0])) sv[0] = sv[k], si[0] = si[k];
        ws_val[blockIdx.x] = sv[0];
        ws_idx[blockIdx.x] = nan ? -1 : si[0];
    }
}

__global__ void __launch_bounds__(256) add_argmax_p2_kernel(const float* __restrict__ ws_val,
                                                            const int* __restrict__ ws_idx, int nb,
                                                            int* __restrict__ out_id) {
    const int tid = (int) threadIdx.x;
    float best = tid < nb ? ws_val[tid] : -INFINITY;
    int bi = tid < nb ? ws_idx[tid] : 0x7fffffff;
    int nan = (tid < nb && bi < 0) ? 1 : 0;
    if (bi < 0) bi = 0x7fffffff;
    nan = __syncthreads_or(nan);
    const int lane = tid & 31, warp = tid >> 5;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        const float ob = __shfl_xor_sync(0xffffffffu, best, o);
        const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
        if (ob > best || (ob == best && oi < bi)) best = ob, bi = oi;
    }
    __shared__ float sv[8];
    __shared__ int si[8];
    if (lane == 0) sv[warp] = best, si[warp] = bi;
    __syncthreads();
    if (tid == 0) {
        for (int k = 1; k < 8; ++k)
            if (sv[k] > sv[0] || (sv[k] == sv[0] && si[k] < si[0])) sv[0] = sv[k], si[0] = si[k];
        out_id[0] = (nan || si[0] == 0x7fffffff) ? -1 : si[0];
    }
}

// Fused DFly2.1 LC prep: 2 blocks run concurrently - block 0 norms hrow into xq[0..E-1],
// block 1 embeds *id_ptr (or reads e0) and norms into xq[E..2E-1], directly in Q8_0.
__global__ void __launch_bounds__(256) dfly_lc_prep_q8_kernel(const float* __restrict__ hrow,
                                                              const float* __restrict__ hnorm,
                                                              const float* __restrict__ e0,
                                                              const uint8_t* __restrict__ tok_d, int tok_type,
                                                              size_t tok_ld, const int* __restrict__ id_ptr,
                                                              int n_vocab, const float* __restrict__ enorm, int E,
                                                              float eps, int8_t* __restrict__ xq,
                                                              float* __restrict__ xd) {
    const int b = (int) blockIdx.x, tid = (int) threadIdx.x;
    const float* w = b == 0 ? hnorm : enorm;
    int8_t* dst_q = xq + (size_t) b * E;
    float* dst_d = xd + (size_t) b * (E / 32);
    const uint8_t* trow = nullptr;
    const float* src = b == 0 ? hrow : e0;
    if (b == 1 && id_ptr != nullptr) {
        int id = id_ptr[0];
        if (id < 0 || id >= n_vocab) id = 0;
        trow = tok_d + (size_t) id * tok_ld;
    }
    float ss = 0.0f;
    for (int i = tid; i < E; i += 256) {
        const float v = trow != nullptr ? dfly_decode_tok_elem(trow, tok_type, i) : src[i];
        ss += v * v;
    }
    ss = block_sum(ss);
    const float r = 1.0f / sqrtf(ss / (float) E + eps);
    const int lane = tid & 31;
    for (int i = tid; i < E; i += 256) {
        const float v = (trow != nullptr ? dfly_decode_tok_elem(trow, tok_type, i) : src[i]) * r * w[i];
        float am = fabsf(v);
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, o));
        const float sc = am / 127.0f;
        dst_q[i] = (int8_t) (am > 0.0f ? __float2int_rn(v / sc) : 0);
        if (lane == 0) dst_d[i >> 5] = sc;
    }
}

// 1-block fused embed(*id_ptr or e0) + rmsnorm(enorm) -> Q8_0 (split-half batched LC path).
__global__ void __launch_bounds__(512) dfly_lc_enorm_q8_kernel(const float* __restrict__ e0,
                                                               const uint8_t* __restrict__ tok_d, int tok_type,
                                                               size_t tok_ld, const int* __restrict__ id_ptr,
                                                               int n_vocab, const float* __restrict__ enorm, int E,
                                                               float eps, int8_t* __restrict__ xq,
                                                               float* __restrict__ xd) {
    const int tid = (int) threadIdx.x, lane = tid & 31, wp = tid >> 5;
    const uint8_t* trow = nullptr;
    if (id_ptr != nullptr) {
        int id = id_ptr[0];
        if (id < 0 || id >= n_vocab) id = 0;
        trow = tok_d + (size_t) id * tok_ld;
    }
    float vals[8];
    float ss = 0.0f;
    if (E <= 512 * 8) {
#pragma unroll
        for (int q = 0; q < 8; ++q) {
            const int i = tid + q * 512;
            const float v = i < E ? (trow != nullptr ? dfly_decode_tok_elem(trow, tok_type, i) : e0[i]) : 0.0f;
            vals[q] = v;
            ss = fmaf(v, v, ss);
        }
    } else {
        for (int i = tid; i < E; i += 512) {
            const float v = trow != nullptr ? dfly_decode_tok_elem(trow, tok_type, i) : e0[i];
            ss = fmaf(v, v, ss);
        }
    }
    __shared__ float red[16];
    ss = warp_sum(ss);
    if (lane == 0) red[wp] = ss;
    __syncthreads();
    if (wp == 0) {
        float v = lane < 16 ? red[lane] : 0.0f;
        v = warp_sum(v);
        if (lane == 0) red[0] = rsqrtf(v / (float) E + eps);
    }
    __syncthreads();
    const float r = red[0];
    if (E <= 512 * 8) {
#pragma unroll
        for (int q = 0; q < 8; ++q) {
            const int i = tid + q * 512;
            if (i < E) {
                const float v = vals[q] * r * enorm[i];
                float am = fabsf(v);
#pragma unroll
                for (int o = 16; o > 0; o >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, o));
                const float sc = am / 127.0f;
                xq[i] = (int8_t) (am > 0.0f ? __float2int_rn(v / sc) : 0);
                if (lane == 0) xd[i >> 5] = sc;
            }
        }
    } else {
        for (int i = tid; i < E; i += 512) {
            const float v = (trow != nullptr ? dfly_decode_tok_elem(trow, tok_type, i) : e0[i]) * r * enorm[i];
            float am = fabsf(v);
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, o));
            const float sc = am / 127.0f;
            xq[i] = (int8_t) (am > 0.0f ? __float2int_rn(v / sc) : 0);
            if (lane == 0) xd[i >> 5] = sc;
        }
    }
}

// Fused DFly2/2.1 mid-layer transition: y_norm = rmsnorm(y, w_post), x += y_norm, out = rmsnorm(x, w_next) (+ optional q8).
// Uses exact 256-thread j*256 reduction order matching rms_a_kernel / rms_kernel for 100% bit-exact parity.
__global__ void __launch_bounds__(256) dfly_post_add_norm_q8_kernel(float* __restrict__ x, const float* __restrict__ y,
                                                                    int E, const float* __restrict__ w_post,
                                                                    const float* __restrict__ w_next, float eps,
                                                                    float* __restrict__ out, const Q8Out q8) {
    const int row = (int) blockIdx.x, tid = (int) threadIdx.x;
    float* xr = x + (size_t) row * E;
    const float* yr = y + (size_t) row * E;
    float* orow = out + (size_t) row * E;
    float yv[kRmsPer], xv[kRmsPer];
    float ssy = 0.0f;
#pragma unroll
    for (int j = 0; j < kRmsPer; ++j) {
        const int i = tid + j * 256;
        const float v = i < E ? yr[i] : 0.0f;
        yv[j] = v;
        if (i < E) ssy += v * v;
    }
    ssy = block_sum(ssy);
    const float ry = 1.0f / sqrtf(ssy / (float) E + eps);
    float ssx = 0.0f;
#pragma unroll
    for (int j = 0; j < kRmsPer; ++j) {
        const int i = tid + j * 256;
        if (i < E) {
            const float v = xr[i] + yv[j] * ry * (w_post ? w_post[i] : 1.0f);
            xv[j] = v;
            xr[i] = v;
            ssx += v * v;
        } else {
            xv[j] = 0.0f;
        }
    }
    ssx = block_sum(ssx);
    const float rx = 1.0f / sqrtf(ssx / (float) E + eps);
#pragma unroll
    for (int j = 0; j < kRmsPer; ++j) {
        const int i = tid + j * 256;
        if (i < E) {
            const float o = xv[j] * rx * (w_next ? w_next[i] : 1.0f);
            orow[i] = o;
            if (q8.q != nullptr) q8_put(o, (size_t) row * E + i, q8);
        }
    }
}

// Fused DFly2/2.1 end-of-layer transition: x += y, out = rmsnorm(x, w_next) (+ optional q8).
__global__ void __launch_bounds__(256) dfly_add_norm_q8_kernel(float* __restrict__ x, const float* __restrict__ y,
                                                               int E, const float* __restrict__ w_next, float eps,
                                                               float* __restrict__ out, const Q8Out q8) {
    const int row = (int) blockIdx.x, tid = (int) threadIdx.x;
    float* xr = x + (size_t) row * E;
    const float* yr = y + (size_t) row * E;
    float* orow = out + (size_t) row * E;
    float xv[kRmsPer];
    float ssx = 0.0f;
#pragma unroll
    for (int j = 0; j < kRmsPer; ++j) {
        const int i = tid + j * 256;
        if (i < E) {
            const float v = xr[i] + yr[i];
            xv[j] = v;
            xr[i] = v;
            ssx += v * v;
        } else {
            xv[j] = 0.0f;
        }
    }
    ssx = block_sum(ssx);
    const float rx = 1.0f / sqrtf(ssx / (float) E + eps);
#pragma unroll
    for (int j = 0; j < kRmsPer; ++j) {
        const int i = tid + j * 256;
        if (i < E) {
            const float o = xv[j] * rx * (w_next ? w_next[i] : 1.0f);
            orow[i] = o;
            if (q8.q != nullptr) q8_put(o, (size_t) row * E + i, q8);
        }
    }
}

// Fused DFly2.1 split-LC add + swiglu (+ optional q8): g = cg[i] + cgh[i], u = cg[ci+i] + cgh[ci+i], h[i] = silu(g)*u.
__global__ void __launch_bounds__(256) dfly_add_swiglu_q8_kernel(const float* __restrict__ cg,
                                                                 const float* __restrict__ cgh, int ci,
                                                                 float* __restrict__ h, const Q8Out q8) {
    const int i = (int) blockIdx.x * 256 + (int) threadIdx.x;
    if (i >= ci) return;
    const float gv = cg[i] + cgh[i];
    const float uv = cg[ci + i] + cgh[ci + i];
    const float o = gv / (1.0f + expf(-gv)) * uv;
    h[i] = o;
    if (q8.q != nullptr) q8_put(o, (size_t) i, q8);
}

__global__ void __launch_bounds__(256) probe_compute_kernel(const int* __restrict__ a, const int* __restrict__ b,
                                                            int* __restrict__ out, int iters) {
    const int tid = (int) (blockIdx.x * blockDim.x + threadIdx.x);
    int x = a[tid & 4095], y = b[tid & 4095], acc0 = 0, acc1 = 1, acc2 = 2, acc3 = 3;
    for (int i = 0; i < iters; ++i) {
#if !defined(MAYA_USE_HIP)
        acc0 = __dp4a(x, y, acc0);
        acc1 = __dp4a(y, x, acc1);
        acc2 = __dp4a(x ^ 0x55555555, y, acc2);
        acc3 = __dp4a(x, y ^ 0x33333333, acc3);
#else
        acc0 += x * y;
        acc1 += y * x;
        acc2 += (x ^ 0x55555555) * y;
        acc3 += x * (y ^ 0x33333333);
#endif
        x = (x << 1) | ((unsigned) x >> 31);
    }
    if (tid == 0) out[0] = acc0 + acc1 + acc2 + acc3;
}

// Fused DFly2.1 LC c_out (Q4_0, R<=256, R%32==0) + add_argmax(row_logits + delta) -> (ws_val, ws_idx).
// Quantizes lc_low[0..R-1] into Q8_0 in SMEM once per block and uses LPR = 4 (R<=128) or 8 (R<=256) lanes/row.
template <int LPR>
__global__ void __launch_bounds__(256) dfly_cout_argmax_q40_kernel(const uint8_t* __restrict__ w, size_t ld, int R,
                                                                   int n_vocab, const float* __restrict__ lc_low,
                                                                   const float* __restrict__ row_logits,
                                                                   float* __restrict__ ws_val,
                                                                   int* __restrict__ ws_idx) {
    __shared__ int4 sxq[16];     // up to 8 Q8_0 blocks (256 int8 = 16 int4)
    __shared__ float sxd[8];
    const int tid = (int) threadIdx.x;
    const int nsb = R >> 5;
    if (tid < R) {
        const float v = lc_low[tid];
        float am = fabsf(v);
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, o));
        const float sc = am / 127.0f;
        ((int8_t*) sxq)[tid] = (int8_t) (am > 0.0f ? __float2int_rn(v / sc) : 0);
        if ((tid & 31) == 0) sxd[tid >> 5] = sc;
    }
    __syncthreads();

    constexpr int RPW = 32 / LPR;
    constexpr int RPB = 8 * RPW;
    const int lane32 = tid & 31, warp = tid >> 5;
    const int lane = lane32 & (LPR - 1), r_in_w = lane32 / LPR;
    const int r_in_b = warp * RPW + r_in_w;
    float best = -INFINITY;
    int bi = 0x7fffffff;
    int nan = 0;

    for (int row0 = (int) blockIdx.x * RPB; row0 < n_vocab; row0 += (int) gridDim.x * RPB) {
        const int row = row0 + r_in_b;
        if (row < n_vocab) {
            const uint8_t* wr = w + (size_t) row * ld;
            float acc = 0.0f;
            if (lane < nsb) {
                const uint8_t* b = wr + (size_t) lane * 18;
                const float d = __half2float(__ushort_as_half(*(const uint16_t*) b));
                const uint8_t* qs = b + 2;
                uint32_t w0, w1, w2, w3;
                if (((uintptr_t) qs & 3u) == 0u) {
                    const uint32_t* p = (const uint32_t*) qs;
                    w0 = p[0]; w1 = p[1]; w2 = p[2]; w3 = p[3];
                } else {
                    const uint16_t* p = (const uint16_t*) qs;
                    w0 = (uint32_t) p[0] | ((uint32_t) p[1] << 16);
                    w1 = (uint32_t) p[2] | ((uint32_t) p[3] << 16);
                    w2 = (uint32_t) p[4] | ((uint32_t) p[5] << 16);
                    w3 = (uint32_t) p[6] | ((uint32_t) p[7] << 16);
                }
                constexpr uint32_t kMask = 0x0f0f0f0fu;
                const int4 xa = sxq[2 * lane], xb = sxq[2 * lane + 1];
                int a = __dp4a((int) (w0 & kMask) - 0x08080808, xa.x, 0);
                a = __dp4a((int) (w1 & kMask) - 0x08080808, xa.y, a);
                a = __dp4a((int) (w2 & kMask) - 0x08080808, xa.z, a);
                a = __dp4a((int) (w3 & kMask) - 0x08080808, xa.w, a);
                int bh = __dp4a((int) ((w0 >> 4) & kMask) - 0x08080808, xb.x, 0);
                bh = __dp4a((int) ((w1 >> 4) & kMask) - 0x08080808, xb.y, bh);
                bh = __dp4a((int) ((w2 >> 4) & kMask) - 0x08080808, xb.z, bh);
                bh = __dp4a((int) ((w3 >> 4) & kMask) - 0x08080808, xb.w, bh);
                acc = sxd[lane] * (d * (float) (a + bh));
            }
#pragma unroll
            for (int o = LPR >> 1; o > 0; o >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, o);
            if (lane == 0) {
                const float v = row_logits[row] + acc;
                nan |= (v != v);
                if (v > best) best = v, bi = row;
            }
        }
    }
    nan = __syncthreads_or(nan);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        const float ob = __shfl_xor_sync(0xffffffffu, best, o);
        const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
        if (ob > best || (ob == best && oi < bi)) best = ob, bi = oi;
    }
    __shared__ float sv[8];
    __shared__ int si[8];
    if (lane32 == 0) sv[warp] = best, si[warp] = bi;
    __syncthreads();
    if (tid == 0) {
        for (int k = 1; k < 8; ++k)
            if (sv[k] > sv[0] || (sv[k] == sv[0] && si[k] < si[0])) sv[0] = sv[k], si[0] = si[k];
        ws_val[blockIdx.x] = sv[0];
        ws_idx[blockIdx.x] = nan ? -1 : si[0];
    }
}

// Fused DFly2.1 LC c_out (Q8_0, R<=256, R%32==0) + add_argmax(row_logits + delta) -> (ws_val, ws_idx).
template <int LPR>
__global__ void __launch_bounds__(256) dfly_cout_argmax_q80_kernel(const uint8_t* __restrict__ w, size_t ld, int R,
                                                                   int n_vocab, const float* __restrict__ lc_low,
                                                                   const float* __restrict__ row_logits,
                                                                   float* __restrict__ ws_val,
                                                                   int* __restrict__ ws_idx) {
    __shared__ int4 sxq[16];     // up to 8 Q8_0 blocks (256 int8 = 16 int4)
    __shared__ float sxd[8];
    const int tid = (int) threadIdx.x;
    const int nsb = R >> 5;
    if (tid < R) {
        const float v = lc_low[tid];
        float am = fabsf(v);
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, o));
        const float sc = am / 127.0f;
        ((int8_t*) sxq)[tid] = (int8_t) (am > 0.0f ? __float2int_rn(v / sc) : 0);
        if ((tid & 31) == 0) sxd[tid >> 5] = sc;
    }
    __syncthreads();

    constexpr int RPW = 32 / LPR;
    constexpr int RPB = 8 * RPW;
    const int lane32 = tid & 31, warp = tid >> 5;
    const int lane = lane32 & (LPR - 1), r_in_w = lane32 / LPR;
    const int r_in_b = warp * RPW + r_in_w;
    float best = -INFINITY;
    int bi = 0x7fffffff;
    int nan = 0;

    for (int row0 = (int) blockIdx.x * RPB; row0 < n_vocab; row0 += (int) gridDim.x * RPB) {
        const int row = row0 + r_in_b;
        if (row < n_vocab) {
            const uint8_t* wr = w + (size_t) row * ld;
            float acc = 0.0f;
            if (lane < nsb) {
                const uint8_t* b = wr + (size_t) lane * 34;
                const float d = __half2float(__ushort_as_half(*(const uint16_t*) b));
                const uint8_t* qs = b + 2;
                uint32_t q[8];
                if (((uintptr_t) qs & 3u) == 0u) {
                    const uint32_t* p = (const uint32_t*) qs;
#pragma unroll
                    for (int i = 0; i < 8; ++i) q[i] = p[i];
                } else {
                    const uint16_t* p = (const uint16_t*) qs;
#pragma unroll
                    for (int i = 0; i < 8; ++i) q[i] = (uint32_t) p[2 * i] | ((uint32_t) p[2 * i + 1] << 16);
                }
                const int4 xa = sxq[2 * lane], xb = sxq[2 * lane + 1];
                int a = __dp4a((int) q[0], xa.x, 0);
                a = __dp4a((int) q[1], xa.y, a);
                a = __dp4a((int) q[2], xa.z, a);
                a = __dp4a((int) q[3], xa.w, a);
                a = __dp4a((int) q[4], xb.x, a);
                a = __dp4a((int) q[5], xb.y, a);
                a = __dp4a((int) q[6], xb.z, a);
                a = __dp4a((int) q[7], xb.w, a);
                acc = sxd[lane] * (d * (float) a);
            }
#pragma unroll
            for (int o = LPR >> 1; o > 0; o >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, o);
            if (lane == 0) {
                const float v = row_logits[row] + acc;
                nan |= (v != v);
                if (v > best) best = v, bi = row;
            }
        }
    }
    nan = __syncthreads_or(nan);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        const float ob = __shfl_xor_sync(0xffffffffu, best, o);
        const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
        if (ob > best || (ob == best && oi < bi)) best = ob, bi = oi;
    }
    __shared__ float sv[8];
    __shared__ int si[8];
    if (lane32 == 0) sv[warp] = best, si[warp] = bi;
    __syncthreads();
    if (tid == 0) {
        for (int k = 1; k < 8; ++k)
            if (sv[k] > sv[0] || (sv[k] == sv[0] && si[k] < si[0])) sv[0] = sv[k], si[0] = si[k];
        ws_val[blockIdx.x] = sv[0];
        ws_idx[blockIdx.x] = nan ? -1 : si[0];
    }
}

__global__ void __launch_bounds__(32) dfly_record_slot_kernel(const float* __restrict__ top, int* __restrict__ out_id,
                                                              float* __restrict__ out_conf) {
    if (threadIdx.x == 0) {
        int id;
        memcpy(&id, top, 4);
        out_id[0] = id;
        out_conf[0] = top[1];
    }
}

// DFly2.1 confidence head: 1 block (256 threads), out[0] = sigmoid(dot([h, lc], w) + b[0]).
__global__ void __launch_bounds__(256) dfly_conf_prob_kernel(const float* __restrict__ h, int E,
                                                             const float* __restrict__ lc, int R,
                                                             const float* __restrict__ w, const float* __restrict__ b,
                                                             float* __restrict__ out, const float* __restrict__ top,
                                                             int* __restrict__ out_id, float* __restrict__ out_conf) {
    float acc = 0.0f;
    for (int i = (int) threadIdx.x; i < E; i += 256) acc += h[i] * w[i];
    if (lc && R > 0)
        for (int i = (int) threadIdx.x; i < R; i += 256) acc += lc[i] * w[E + i];
    __shared__ float s_sum[8];
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, off);
    const int lane = (int) threadIdx.x & 31, warp = (int) threadIdx.x >> 5;
    if (lane == 0) s_sum[warp] = acc;
    __syncthreads();
    if (warp == 0) {
        float v = lane < 8 ? s_sum[lane] : 0.0f;
        for (int off = 4; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
        if (lane == 0) {
            const float z = v + b[0];
            const float p = 1.0f / (1.0f + expf(-z));
            if (out) out[0] = p;
            if (out_conf) out_conf[0] = p;
            if (top && out_id) {
                int id;
                memcpy(&id, top, 4);
                out_id[0] = id;
            }
        }
    }
}

__global__ void pos_plus1_kernel(const int* __restrict__ pos, int T, int* __restrict__ out) {
    const int t = threadIdx.x;
    if (t < T) out[t] = pos[t] + 1;
}

// DFly2 drafter's per-layer key lists built directly on the GPU (replaces D2H + CPU dfly_keys + H2D):
// 1 block (256 threads) per drafter layer; compacts snap[i][row][0..np) in [0, pos) into shared memory, then fills
// keys[i][j] = valid picks + [pos .. pos + j] and nk[i][j] = n + j + 1 for j < T.
// When ix_all_max > 0 && pos <= ix_all_max, all positions [0, pos) are deterministically selected without reading snap.
__global__ void __launch_bounds__(256) dfly_expand_keys_kernel(const int* __restrict__ snap,
                                                               const int* __restrict__ snap_nk, int W, int row,
                                                               int maxk, int pos, int T, int* __restrict__ keys,
                                                               int ldk, int* __restrict__ nk,
                                                               const int* __restrict__ ctl, int ix_all_max) {
    extern __shared__ int sh_picks[];
    __shared__ int s_warp[8];
    __shared__ int s_total;
    if (ctl) {
        pos = ctl[1];
        row = ctl[2];
    }
    const int i = blockIdx.x, tid = threadIdx.x, nth = blockDim.x;
    if (ix_all_max > 0 && pos <= ix_all_max) {
        const int n = min(pos, ldk - T);
        for (int j = 0; j < T; ++j) {
            int* dst = keys + ((size_t) i * W + (size_t) j) * ldk;
            for (int k = tid; k < n; k += nth) dst[k] = k;
            if (tid <= j) dst[n + tid] = pos + tid;
            if (tid == 0) nk[(size_t) i * W + j] = n + j + 1;
        }
        return;
    }
    const int lane = tid & 31, wp = tid >> 5;
    const int np = min(maxk, max(0, snap_nk[(size_t) i * W + row]));
    const int* src = snap + ((size_t) i * W + (size_t) row) * maxk;
    // Compact valid picks (0 <= p < pos) preserving order via block prefix sum
    const int per = (np + nth - 1) / nth;
    const int b0 = min(np, tid * per), b1 = min(np, b0 + per);
    int cnt = 0;
    for (int k = b0; k < b1; ++k) {
        const int v = src[k];
        cnt += (v >= 0 && v < pos);
    }
    int ia = cnt;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const int pa = __shfl_up_sync(0xffffffffu, ia, o);
        if (lane >= o) ia += pa;
    }
    if (lane == 31) s_warp[wp] = ia;
    __syncthreads();
    if (tid < 8) {
        int wa = s_warp[tid];
#pragma unroll
        for (int o = 1; o < 8; o <<= 1) {
            // lanes 0..7 only (the other lanes are outside the branch): the HIP compat layer takes full-wave masks
            // only (a partial one traps, #1384), so on AMD the plain 8-wide shuffle - every source lane is active
#if defined(MAYA_USE_HIP)
            const int pa = __shfl_up(wa, o, 8);
#else
            const int pa = __shfl_up_sync(0xffu, wa, o);
#endif
            if (tid >= o) wa += pa;
        }
        if (tid == 7) s_total = wa;
        s_warp[tid] = wa - s_warp[tid];
    }
    __syncthreads();
    int off = s_warp[wp] + ia - cnt;
    for (int k = b0; k < b1; ++k) {
        const int v = src[k];
        if (v >= 0 && v < pos) sh_picks[off++] = v;
    }
    __syncthreads();
    const int n = min(s_total, ldk - T);
    for (int j = 0; j < T; ++j) {
        int* dst = keys + ((size_t) i * W + (size_t) j) * ldk;
        for (int k = tid; k < n; k += nth) dst[k] = sh_picks[k];
        if (tid <= j) dst[n + tid] = pos + tid;
        if (tid == 0) nk[(size_t) i * W + j] = n + j + 1;
    }
}

}  // namespace

// ---------------------------------------------------------------- launches
void q8_rows(const float* x, size_t ldx, int rows, int k, int8_t* q, float* d, cudaStream_t s) {
    if (rows <= 0) return;
    q8_kernel<<<dim3((unsigned) ((k / 32 + 7) / 8), (unsigned) std::min(rows, 65535)), 256, 0, s>>>(
        x, ldx, rows, k, q, d);
    check("q8_rows");
}
void q8_heads(const float* x, size_t ldt, size_t ldh, int T, int H, int k, int8_t* q, float* d, cudaStream_t s) {
    if (T <= 0 || H <= 0) return;
    const int TH = T * H;
    q8_heads_kernel<<<dim3((unsigned) ((k / 32 + 7) / 8), (unsigned) std::min(TH, 65535)), 256, 0, s>>>(
        x, ldt, ldh, T, TH, k, q, d);
    check("q8_heads");
}
void copy_cols(const float* src, size_t lds, float* dst, size_t ldd, int rows, int n, cudaStream_t s) {
    const size_t total = (size_t) rows * n;
    if (total == 0) return;
    copy_cols_kernel<<<(unsigned) ((total + 255) / 256), 256, 0, s>>>(src, lds, dst, ldd, n, total);
    check("copy_cols");
}
void store_rows(const float* src, int T, int n, float* ring, int R, const int* pos, cudaStream_t s, bool f16,
                const BatchPtrs* rings) {
    if (T <= 0) return;
    const unsigned gy = (unsigned) std::min(T, 65535);
    if (rings && rings->p[0]) {
        if (f16)
            store_rows_kernel<__half, true, BatchPtrs><<<dim3((unsigned) ((n + 255) / 256), gy), 256, 0, s>>>(
                src, T, n, (__half*) ring, R, pos, *rings);
        else
            store_rows_kernel<float, true, BatchPtrs><<<dim3((unsigned) ((n + 255) / 256), gy), 256, 0, s>>>(
                src, T, n, ring, R, pos, *rings);
    } else if (f16) {
        store_rows_kernel<__half><<<dim3((unsigned) ((n + 255) / 256), gy), 256, 0, s>>>(src, T, n, (__half*) ring, R,
                                                                                          pos);
    } else {
        store_rows_kernel<float><<<dim3((unsigned) ((n + 255) / 256), gy), 256, 0, s>>>(src, T, n, ring, R, pos);
    }
    check("store_rows");
}
void gemv_f32w(const float* W, size_t ld, int k, int n, const float* x, size_t ldx, int ncol, float* y, size_t ldy,
               float alpha, cudaStream_t s) {
    gemv<float>(W, ld, k, n, x, ldx, ncol, y, ldy, alpha, s);
}
void gemv_bf16w(const uint16_t* W, size_t ld, int k, int n, const float* x, size_t ldx, int ncol, float* y, size_t ldy,
                float alpha, cudaStream_t s) {
    gemv<uint16_t>(W, ld, k, n, x, ldx, ncol, y, ldy, alpha, s);
}
// rms_a's warp sums (8 floats a row, up to 32 rows), a buffer a device, made once
float* rms_wsum_buf(cudaStream_t s = nullptr) {
    int dev = 0;
    cudaGetDevice(&dev);
    static std::mutex mu;
    static std::map<int, float*> bufs;
    std::lock_guard<std::mutex> lk(mu);
    auto it = bufs.find(dev);
    if (it != bufs.end()) return it->second;
    if (s != nullptr) {
        cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
        if (cudaStreamIsCapturing(s, &cap) == cudaSuccess && cap != cudaStreamCaptureStatusNone) {
            return nullptr;   // (never cudaMalloc during an active capture, and do not cache nullptr)
        }
    }
    float* p = nullptr;
    if (cudaMalloc(&p, sizeof(float) * 8 * 32) != cudaSuccess) {
        (void) cudaGetLastError();
        p = nullptr;   // (rms_kernel then, on this device)
    }
    bufs[dev] = p;
    return p;
}
void rms_reserve() { (void) rms_wsum_buf(nullptr); }
bool rmsnorm(const float* x, size_t ldx, int rows, int n, const float* w, float eps, float* y, size_t ldy, cudaStream_t s,
             Q8Out q8) {
    if (rows <= 0) return false;
    if (n % 32 != 0) q8 = Q8Out{};
    static const int ahead = !(std::getenv("HY4_RMS_AHEAD") && std::atoi(std::getenv("HY4_RMS_AHEAD")) == 0);   // (=0: as before)
    static const bool split = !(std::getenv("HY4_RMS_SPLIT") && std::getenv("HY4_RMS_SPLIT")[0] == '0');
    static const bool rms_jmax = [] {
        const char* e = std::getenv("HY4_RMSA_JMAX");
        if (e != nullptr && *e != '\0') return std::atoi(e) != 0;
        return cdna2_gpu();
    }();
    if (split && ahead && rows <= 32 && n <= kRmsPer * 256 && n >= 1024) {
        float* wsum = rms_wsum_buf(s);
        if (wsum != nullptr) {
            if (rms_jmax && n == 1024)
                rms_a_kernel<4><<<dim3(4, (unsigned) rows), 64, 0, s>>>(x, ldx, n, wsum);
            else if (rms_jmax && n == 3072)
                rms_a_kernel<12><<<dim3(4, (unsigned) rows), 64, 0, s>>>(x, ldx, n, wsum);
            else
                rms_a_kernel<kRmsPer><<<dim3(4, (unsigned) rows), 64, 0, s>>>(x, ldx, n, wsum);
            rms_b_kernel<<<dim3((unsigned) ((n + 255) / 256), (unsigned) rows), 256, 0, s>>>(x, ldx, n, w, eps, y, ldy,
                                                                                            wsum, q8);
            check("rmsnorm");
            return q8.q != nullptr;
        }
    }
    rms_kernel<<<rows, 256, 0, s>>>(x, ldx, n, w, eps, y, ldy, q8, ahead);
    check("rmsnorm");
    return q8.q != nullptr;
}
// hc_pre's and hc_head's buffers for launches of up to T rows on the current device, made now.  Grown inside a forward,
// the old buffer is freed under the buffers' lock, and the free waits for the GPU's queued work: in tensor parallel that
// work can wait for another member's sum, and that member for the lock.
void hc_reserve(int T) {
    (void) rms_wsum_buf(nullptr);
    (void) hc_part_buf(T);
    (void) hc_cnt_buf(T);
    (void) hc_wsum_buf(T);
}
bool hc_pre(const float* x, int T, int hc, int E, const float* fn, const float* scale, const float* base, float eps,
            float hc_eps, float mag, float* cur, float* post, cudaStream_t s, const float* norm_w, float norm_eps,
            bool fn_by_element, Q8Out q8, bool part_ready) {
    float* part = hc_part_buf(T);
    if (part == nullptr || 2 * hc > kMaxM || hc > 8 || E > 512 * 8) {
        std::fprintf(stderr, "maya-hy4 hc_pre: no room for its sums (%d streams)\n", hc);
        g_err.fetch_add(1);
        return false;
    }
    if (E % 32 != 0) q8 = Q8Out{};
    // Fast 1-block-per-token prompt path (T >= 32, hc == 4, E <= 4096): reads x ONCE into registers, zero part/cur DRAM round-trip
    if (T >= 32 && !part_ready && q8.q == nullptr && g_mix_out == nullptr && hc == 4 && (E & 3) == 0 && E <= 4096) {
        if (E <= 3072) {
            if (fn_by_element)
                hc_pre_prompt_kernel<true, 3, false><<<(unsigned) T, 256, 0, s>>>(x, E, fn, scale, base, eps, hc_eps,
                                                                                  mag, cur, post, norm_w, norm_eps);
            else
                hc_pre_prompt_kernel<false, 3, false><<<(unsigned) T, 256, 0, s>>>(x, E, fn, scale, base, eps, hc_eps,
                                                                                   mag, cur, post, norm_w, norm_eps);
        } else {
            if (fn_by_element)
                hc_pre_prompt_kernel<true, 4, false><<<(unsigned) T, 256, 0, s>>>(x, E, fn, scale, base, eps, hc_eps,
                                                                                  mag, cur, post, norm_w, norm_eps);
            else
                hc_pre_prompt_kernel<false, 4, false><<<(unsigned) T, 256, 0, s>>>(x, E, fn, scale, base, eps, hc_eps,
                                                                                   mag, cur, post, norm_w, norm_eps);
        }
        check("hc_pre_prompt");
        return false;
    }
    // (HY4_HC_ONE=1: one launch, the last block of a token finishing it - measured no faster: the launches queue ahead)
    static const bool two = std::getenv("HY4_HC_ONE") == nullptr;
    unsigned* cnt = (two || part_ready || fn_by_element || E > 256 * 12) ? nullptr : hc_cnt_buf(T);
    const unsigned gy = (unsigned) std::min(T, 65535);
    if (cnt) {
        hc_pre1_kernel<<<dim3(kHcBlocks, gy), 256, 0, s>>>(x, T, hc, E, fn, part, cnt, scale, base, eps, hc_eps,
                                                           mag, cur, post, g_mix_out, norm_w, norm_eps);
    } else {
        if (!part_ready) {
            if (fn_by_element) hc_part_kernel<true><<<dim3(kHcBlocks, gy), 256, 0, s>>>(x, T, hc * E, 2 * hc, fn, part);
            else hc_part_kernel<false><<<dim3(kHcBlocks, gy), 256, 0, s>>>(x, T, hc * E, 2 * hc, fn, part);
        }
        static const bool split = !(std::getenv("HY4_HC_SPLIT") && std::getenv("HY4_HC_SPLIT")[0] == '0');
        if (split && norm_w != nullptr && E <= 512 * 8 && E % 32 == 0 && T <= 4096) {
            float* wsum = hc_wsum_buf(T);
            if (wsum) {
                const int fsw = cdna2_gpu() ? 1 : 4;   // (mirrors the device-side kFinSplitW: 16 blocks/row on gfx90a)
                if (hc == 4) {
                    const dim3 g4(16 / fsw, (unsigned) T);
                    static const bool hc_fast = [] {
                        const char* e = std::getenv("HY4_HC_A4_FAST");
                        if (e != nullptr && *e != '\0') return std::atoi(e) != 0;
                        return cdna2_gpu();   // default on on gfx90a (the 64-thread full-wave a4 kernel)
                    }();
                    if (hc_fast) {
                        const dim3 gf(16, (unsigned) T);
                        switch ((E + 511) / 512) {
                            case 1: hc_fin_a4_fast_kernel<1><<<gf, 64, 0, s>>>(x, E, part, scale, base, eps, hc_eps, mag, cur, post, g_mix_out, wsum); break;
                            case 2: hc_fin_a4_fast_kernel<2><<<gf, 64, 0, s>>>(x, E, part, scale, base, eps, hc_eps, mag, cur, post, g_mix_out, wsum); break;
                            case 3: hc_fin_a4_fast_kernel<3><<<gf, 64, 0, s>>>(x, E, part, scale, base, eps, hc_eps, mag, cur, post, g_mix_out, wsum); break;
                            case 4: hc_fin_a4_fast_kernel<4><<<gf, 64, 0, s>>>(x, E, part, scale, base, eps, hc_eps, mag, cur, post, g_mix_out, wsum); break;
                            case 5: hc_fin_a4_fast_kernel<5><<<gf, 64, 0, s>>>(x, E, part, scale, base, eps, hc_eps, mag, cur, post, g_mix_out, wsum); break;
                            case 6: hc_fin_a4_fast_kernel<6><<<gf, 64, 0, s>>>(x, E, part, scale, base, eps, hc_eps, mag, cur, post, g_mix_out, wsum); break;
                            case 7: hc_fin_a4_fast_kernel<7><<<gf, 64, 0, s>>>(x, E, part, scale, base, eps, hc_eps, mag, cur, post, g_mix_out, wsum); break;
                            default: hc_fin_a4_fast_kernel<8><<<gf, 64, 0, s>>>(x, E, part, scale, base, eps, hc_eps, mag, cur, post, g_mix_out, wsum); break;
                        }
                        hc_fin_b_kernel<<<dim3((unsigned) ((E + 255) / 256), (unsigned) T), 256, 0, s>>>(cur, E, wsum, norm_w,
                                                                                                       norm_eps, q8);
                        check("hc_pre");
                        return q8.q != nullptr;
                    }
                    if (cdna2_gpu()) {   // (the hc_fin_a4 specializations were measured on gfx90a only)
                        const int nq = (E + 511) / 512;
                        switch (nq) {
                            case 1: hc_fin_a4_kernel<1><<<g4, 32 * fsw, 0, s>>>(x, E, part, scale, base, eps, hc_eps, mag, cur, post, g_mix_out, wsum); break;
                            case 2: hc_fin_a4_kernel<2><<<g4, 32 * fsw, 0, s>>>(x, E, part, scale, base, eps, hc_eps, mag, cur, post, g_mix_out, wsum); break;
                            case 3: hc_fin_a4_kernel<3><<<g4, 32 * fsw, 0, s>>>(x, E, part, scale, base, eps, hc_eps, mag, cur, post, g_mix_out, wsum); break;
                            case 4: hc_fin_a4_kernel<4><<<g4, 32 * fsw, 0, s>>>(x, E, part, scale, base, eps, hc_eps, mag, cur, post, g_mix_out, wsum); break;
                            case 5: hc_fin_a4_kernel<5><<<g4, 32 * fsw, 0, s>>>(x, E, part, scale, base, eps, hc_eps, mag, cur, post, g_mix_out, wsum); break;
                            case 6: hc_fin_a4_kernel<6><<<g4, 32 * fsw, 0, s>>>(x, E, part, scale, base, eps, hc_eps, mag, cur, post, g_mix_out, wsum); break;
                            case 7: hc_fin_a4_kernel<7><<<g4, 32 * fsw, 0, s>>>(x, E, part, scale, base, eps, hc_eps, mag, cur, post, g_mix_out, wsum); break;
                            default: hc_fin_a4_kernel<8><<<g4, 32 * fsw, 0, s>>>(x, E, part, scale, base, eps, hc_eps, mag, cur, post, g_mix_out, wsum); break;
                        }
                    } else
                        hc_fin_a_kernel<<<dim3(16 / fsw, (unsigned) T), 32 * fsw, 0, s>>>(
                            x, 4, E, part, scale, base, eps, hc_eps, mag, cur, post, g_mix_out, wsum);
                } else
                    hc_fin_a_kernel<<<dim3(16 / fsw, (unsigned) T), 32 * fsw, 0, s>>>(
                        x, hc, E, part, scale, base, eps, hc_eps, mag, cur, post, g_mix_out, wsum);
                hc_fin_b_kernel<<<dim3((unsigned) ((E + 255) / 256), (unsigned) T), 256, 0, s>>>(cur, E, wsum, norm_w,
                                                                                               norm_eps, q8);
                check("hc_pre");
                return q8.q != nullptr;
            }
        }
        hc_fin_kernel<false><<<T, 512, 0, s>>>(x, hc, E, part, scale, base, eps, hc_eps, mag, cur, post, g_mix_out,
                                               norm_w, norm_eps, q8);
        check("hc_pre");
        return q8.q != nullptr;
    }
    check("hc_pre");
    return false;   // (the one-launch form: no int8 rows)
}
void hc_head(const float* x, int T, int hc, int E, const float* fn, const float* scale, const float* base, float eps,
             float hc_eps, float* cur, cudaStream_t s, bool fn_by_element) {
    float* part = hc_part_buf(T);
    if (part == nullptr || hc > kMaxM) {
        std::fprintf(stderr, "maya-hy4 hc_head: no room for its sums\n");
        g_err.fetch_add(1);
        return;
    }
    const unsigned gy = (unsigned) std::min(T, 65535);
    if (fn_by_element) hc_part_kernel<true><<<dim3(kHcBlocks, gy), 256, 0, s>>>(x, T, hc * E, hc, fn, part);
    else hc_part_kernel<false><<<dim3(kHcBlocks, gy), 256, 0, s>>>(x, T, hc * E, hc, fn, part);
    hc_fin_kernel<true><<<T, 512, 0, s>>>(x, hc, E, part, scale, base, eps, hc_eps, 1.0f, cur, nullptr, nullptr, nullptr,
                                          0.0f, Q8Out{});
    check("hc_head");
}
void hc_post(float* x, int T, int hc, int E, const float* y, const float* post, cudaStream_t s) {
    const size_t n = (size_t) T * hc * E;
    hc_post_kernel<<<(unsigned) ((n + 255) / 256), 256, 0, s>>>(x, hc, E, y, post, n);
    check("hc_post");
}
void hc_post_norm(float* x, int T, int hc, int E, const float* y, const float* post, const float* w, float eps,
                  cudaStream_t s, float* yo) {
    if (hc > 8 || E % 4) {
        std::fprintf(stderr, "maya-hy4 hc_post_norm: %d streams of %d (8 / a multiple of 4)\n", hc, E);
        g_err.fetch_add(1);
        return;
    }
    if (T >= 32 && yo == nullptr && E <= 4096) {
        hc_post_norm_prompt_kernel<false><<<(unsigned) T, 256, 0, s>>>(x, hc, E, y, nullptr, post, w, eps);
        check("hc_post_norm_prompt");
        return;
    }
    hc_post_norm_kernel<<<dim3(kPostBlocks, (unsigned) std::min(T, 65535)), 256, 0, s>>>(
        x, T, hc, E, y, post, w, eps, yo);
    check("hc_post_norm");
}
bool hc_post_pre_prompt(float* x, int T, int hc, int E, const float* y, const float* post_prev, const float* w_post,
                        float eps, const float* fn, const float* scale, const float* base, float hc_eps, float mag,
                        float* cur, float* post_next, const float* norm_w, float norm_eps, bool fn_by_element,
                        cudaStream_t s, const float* y_add, uint16_t* cur_f16, int ldc16) {
    if (T < 32 || hc != 4 || (E & 3) != 0 || E > 4096 || g_mix_out != nullptr) return false;
    if (E <= 3072) {
        if (fn_by_element)
            hc_post_pre_prompt_kernel<true, 3, false><<<(unsigned) T, 256, 0, s>>>(
                x, E, y, y_add, post_prev, w_post, eps, fn, scale, base, hc_eps, mag, cur, post_next, norm_w, norm_eps,
                cur_f16, ldc16);
        else
            hc_post_pre_prompt_kernel<false, 3, false><<<(unsigned) T, 256, 0, s>>>(
                x, E, y, y_add, post_prev, w_post, eps, fn, scale, base, hc_eps, mag, cur, post_next, norm_w, norm_eps,
                cur_f16, ldc16);
    } else {
        if (fn_by_element)
            hc_post_pre_prompt_kernel<true, 4, false><<<(unsigned) T, 256, 0, s>>>(
                x, E, y, y_add, post_prev, w_post, eps, fn, scale, base, hc_eps, mag, cur, post_next, norm_w, norm_eps,
                cur_f16, ldc16);
        else
            hc_post_pre_prompt_kernel<false, 4, false><<<(unsigned) T, 256, 0, s>>>(
                x, E, y, y_add, post_prev, w_post, eps, fn, scale, base, hc_eps, mag, cur, post_next, norm_w, norm_eps,
                cur_f16, ldc16);
    }
    check("hc_post_pre_prompt");
    return true;
}
bool hc_post_pre_prompt_bf16(uint16_t* x16, int T, int hc, int E, const float* y, const float* post_prev,
                             const float* w_post, float eps, const float* fn, const float* scale, const float* base,
                             float hc_eps, float mag, float* cur, float* post_next, const float* norm_w, float norm_eps,
                             bool fn_by_element, cudaStream_t s, const float* y_add) {
    if (T < 32 || hc != 4 || (E & 3) != 0 || E > 4096 || g_mix_out != nullptr) return false;
    if (E <= 3072) {
        if (fn_by_element)
            hc_post_pre_prompt_kernel<true, 3, true><<<(unsigned) T, 256, 0, s>>>(
                x16, E, y, y_add, post_prev, w_post, eps, fn, scale, base, hc_eps, mag, cur, post_next, norm_w, norm_eps);
        else
            hc_post_pre_prompt_kernel<false, 3, true><<<(unsigned) T, 256, 0, s>>>(
                x16, E, y, y_add, post_prev, w_post, eps, fn, scale, base, hc_eps, mag, cur, post_next, norm_w, norm_eps);
    } else {
        if (fn_by_element)
            hc_post_pre_prompt_kernel<true, 4, true><<<(unsigned) T, 256, 0, s>>>(
                x16, E, y, y_add, post_prev, w_post, eps, fn, scale, base, hc_eps, mag, cur, post_next, norm_w, norm_eps);
        else
            hc_post_pre_prompt_kernel<false, 4, true><<<(unsigned) T, 256, 0, s>>>(
                x16, E, y, y_add, post_prev, w_post, eps, fn, scale, base, hc_eps, mag, cur, post_next, norm_w, norm_eps);
    }
    check("hc_post_pre_prompt_bf16");
    return true;
}
bool hc_post_pre_prompt_bf16_fn16(uint16_t* x16, int T, int hc, int E, const float* y, const float* post_prev,
                                  const float* w_post, float eps, const uint16_t* fn16, const float* scale,
                                  const float* base, float hc_eps, float mag, float* cur, float* post_next,
                                  const float* nw, float neps, cudaStream_t s, const float* y_add, float* amax_out,
                                  uint16_t* cur_bf16, bool cur_as_f16, bool y_bf16) {
    if (T <= 0 || hc != 4 || (E & 3) != 0 || E > 4096 || fn16 == nullptr) return false;
    if (amax_out) sm_zero_f32_scalar(amax_out, s);
    if (E <= 3072) {
        const size_t smem = 2u * 4u * 3u * 256u * sizeof(uint2);   // 49,152 B = 48 KB
#if !defined(MAYA_USE_HIP)
        static std::atomic<uint64_t> smem_set_mask{0};
        int dev = 0;
        if (cudaGetDevice(&dev) == cudaSuccess && dev >= 0 && dev < 64) {
            const uint64_t bit = 1ull << dev;
            if (!(smem_set_mask.load(std::memory_order_relaxed) & bit)) {
                cudaFuncSetAttribute(hc_post_pre_prompt_bf16_fn16_2tok_smem_kernel<3, false>,
                                     cudaFuncAttributeMaxDynamicSharedMemorySize, (int) smem);
                cudaFuncSetAttribute(hc_post_pre_prompt_bf16_fn16_2tok_smem_kernel<3, true>,
                                     cudaFuncAttributeMaxDynamicSharedMemorySize, (int) smem);
                smem_set_mask.fetch_or(bit, std::memory_order_relaxed);
            }
        }
#endif
        const unsigned nb = (unsigned) ((T + 1) / 2);
        if (y_bf16)
            hc_post_pre_prompt_bf16_fn16_2tok_smem_kernel<3, true><<<nb, 256, smem, s>>>(
                x16, T, E, y, y_add, post_prev, w_post, eps, fn16, scale, base, hc_eps, mag, cur, post_next, nw, neps,
                amax_out, cur_bf16, cur_as_f16);
        else
            hc_post_pre_prompt_bf16_fn16_2tok_smem_kernel<3, false><<<nb, 256, smem, s>>>(
                x16, T, E, y, y_add, post_prev, w_post, eps, fn16, scale, base, hc_eps, mag, cur, post_next, nw, neps,
                amax_out, cur_bf16, cur_as_f16);
    } else {
        if (y_bf16) return false;
        const unsigned nb = (unsigned) ((T + 3) / 4);
        hc_post_pre_prompt_bf16_fn16_4tok_kernel<4><<<nb, 256, 0, s>>>(
            x16, T, E, y, y_add, post_prev, w_post, eps, fn16, scale, base, hc_eps, mag, cur, post_next, nw, neps,
            amax_out);
        if (cur_bf16) {
            if (cur_as_f16) to_f16(cur, (size_t) E, T, E, cur_bf16, (size_t) E, s);
            else to_bf16(cur, (size_t) E, T, E, cur_bf16, (size_t) E, s);
        }
    }
    check("hc_post_pre_prompt_bf16_fn16");
    return true;
}
bool hc_pre_prompt_bf16(const uint16_t* x16, int T, int hc, int E, const float* fn, const float* scale,
                        const float* base, float eps, float hc_eps, float mag, float* cur, float* post,
                        const float* norm_w, float norm_eps, bool fn_by_element, cudaStream_t s) {
    if (T < 32 || hc != 4 || (E & 3) != 0 || E > 4096 || g_mix_out != nullptr) return false;
    if (E <= 3072) {
        if (fn_by_element)
            hc_pre_prompt_kernel<true, 3, true><<<(unsigned) T, 256, 0, s>>>(x16, E, fn, scale, base, eps, hc_eps, mag,
                                                                             cur, post, norm_w, norm_eps);
        else
            hc_pre_prompt_kernel<false, 3, true><<<(unsigned) T, 256, 0, s>>>(x16, E, fn, scale, base, eps, hc_eps, mag,
                                                                              cur, post, norm_w, norm_eps);
    } else {
        if (fn_by_element)
            hc_pre_prompt_kernel<true, 4, true><<<(unsigned) T, 256, 0, s>>>(x16, E, fn, scale, base, eps, hc_eps, mag,
                                                                             cur, post, norm_w, norm_eps);
        else
            hc_pre_prompt_kernel<false, 4, true><<<(unsigned) T, 256, 0, s>>>(x16, E, fn, scale, base, eps, hc_eps, mag,
                                                                              cur, post, norm_w, norm_eps);
    }
    check("hc_pre_prompt_bf16");
    return true;
}
void hc_post_norm_prompt_bf16(uint16_t* x16, int T, int hc, int E, const float* y, const float* post, const float* w,
                              float eps, cudaStream_t s, const float* y_add, bool y_bf16) {
    if (T <= 0) return;
    if (y_bf16) hc_post_norm_prompt_kernel<true, true><<<(unsigned) T, 256, 0, s>>>(x16, hc, E, y, y_add, post, w, eps);
    else hc_post_norm_prompt_kernel<true, false><<<(unsigned) T, 256, 0, s>>>(x16, hc, E, y, y_add, post, w, eps);
    check("hc_post_norm_prompt_bf16");
}
bool hc_post_norm_part(float* x, int T, int hc, int E, const float* y, const float* post, const float* w, float eps,
                       const float* next_fn, bool fn_by_element, cudaStream_t s) {
    static const bool fuse_on = !(std::getenv("HY4_HC_POST_FUSE") && std::atoi(std::getenv("HY4_HC_POST_FUSE")) == 0);
    if (!fuse_on || next_fn == nullptr || hc > 8 || 2 * hc > kMaxM || E % 4 || 2 * kPostBlocks < kHcBlocks) {
        hc_post_norm(x, T, hc, E, y, post, w, eps, s, nullptr);
        return false;
    }
    float* part = hc_part_buf(T);
    if (part == nullptr) {
        hc_post_norm(x, T, hc, E, y, post, w, eps, s, nullptr);
        return false;
    }
    const unsigned gy = (unsigned) std::min(T, 65535);
    if (hc == 4) {
        if (fn_by_element)
            hc_post_norm_part4_kernel<true><<<dim3(kPostBlocks, gy), 256, 0, s>>>(x, T, E, y, post, w, eps, next_fn, part);
        else
            hc_post_norm_part4_kernel<false><<<dim3(kPostBlocks, gy), 256, 0, s>>>(x, T, E, y, post, w, eps, next_fn, part);
    } else if (fn_by_element)
        hc_post_norm_part_kernel<true><<<dim3(kPostBlocks, gy), 256, 0, s>>>(x, T, hc, E, y, post, w, eps, next_fn, part);
    else
        hc_post_norm_part_kernel<false><<<dim3(kPostBlocks, gy), 256, 0, s>>>(x, T, hc, E, y, post, w, eps, next_fn, part);
    check("hc_post_norm_part");
    return true;
}
bool rope_q8_copy(float* q, int T, int H, int k, int nope, int n_rot, const int* pos, float base, float* qcat, size_t ldq,
                  int kl, Q8Out q8, cudaStream_t s) {
    if (T <= 0 || H <= 0 || q8.q == nullptr || k != 256 || nope + n_rot != k || nope % 32 != 0 || n_rot % 2 != 0)
        return false;   // (the caller's three launches instead)
    rope_q8_copy_kernel<<<dim3((unsigned) H, (unsigned) std::min(T, 65535)), 256, 0, s>>>(
        q, T, k, nope, n_rot, pos, base, qcat, ldq, kl, q8);
    check("rope_q8_copy");
    return true;
}
void rope(float* x, int T, int nh, size_t ld, size_t ldt, int off, int n_rot, const int* pos, float base, cudaStream_t s) {
    if (T <= 0) return;
    const int n = nh * n_rot / 2;
    rope_kernel<<<dim3((unsigned) ((n + 255) / 256), (unsigned) std::min(T, 65535)), 256, 0, s>>>(
        x, T, nh, ld, ldt, off, n_rot, pos, base);
    check("rope");
}
void rope_copy_f16(const float* q, int T, int nh, size_t ld, int off, int n_rot, const int* pos, float base,
                   uint16_t* qcat16, size_t ldq, int kl, cudaStream_t s) {
    if (T <= 0) return;
    const int n = nh * n_rot / 2;
    rope_copy_f16_kernel<<<dim3((unsigned) ((n + 255) / 256), (unsigned) std::min(T, 65535)), 256, 0, s>>>(
        q, T, nh, ld, off, n_rot, pos, base, qcat16, ldq, kl);
    check("rope_copy_f16");
}
size_t kv_q8_row_bytes(int kv_lora, int n_rot) {
    return ((size_t) kv_lora + (size_t) kv_lora / 16 + 2 * (size_t) n_rot + 15) / 16 * 16;
}
size_t kv_row_bytes(int fmt, int kv_lora, int n_rot) {
    return kv_quant::kv_row_bytes((kv_quant::KvFmt) fmt, kv_lora, n_rot);
}
// 4-bit: fmt = hy4::kv_quant::KvFmt (0 F16, 1 Q8, 2 NVFP4, 3 RQ4).  FMT 0/1 launches are unchanged.
void kv_store(const float* kv, int T, int kv_lora, int n_rot, const float* w, float eps, const int* pos, float base,
              uint16_t* cache, int ring, cudaStream_t s, int fmt, const KvHost& hs, const BatchPtrs* caches) {
    const int row = kv_lora + n_rot;
    if (fmt < 0 || fmt > 3 || (fmt >= 1 && (kv_lora % 32 || n_rot % 2 || row > 1024)) ||
        (fmt >= 2 && (kv_lora != 512 || n_rot != 64))) {
        std::fprintf(stderr, "maya-hy4 kv_store: unsupported row format %d for %d + %d values\n", fmt, kv_lora, n_rot);
        g_err.fetch_add(1);
        return;
    }
    if (caches && caches->p[0]) {
        const BatchPtrs bp = *caches;
        if (fmt == 1)
            kv_store_q8_kernel<true, BatchPtrs><<<T, 256, 0, s>>>(kv, kv_lora, n_rot, w, eps, pos, base, (uint8_t*) cache, ring,
                                                                  (int) kv_q8_row_bytes(kv_lora, n_rot), hs.tag, (uint32_t*) hs.rows,
                                                                  hs.htag, hs.hidx, hs.hres, bp);
        else if (fmt == 2)
            kv_store_4bit_kernel<2, true, BatchPtrs><<<T, 256, 0, s>>>(kv, kv_lora, n_rot, w, eps, pos, base, (uint8_t*) cache, ring,
                                                                       (int) kv_row_bytes(2, kv_lora, n_rot), hs.tag, (uint32_t*) hs.rows,
                                                                       hs.htag, hs.hidx, hs.hres, bp);
        else if (fmt == 3)
            kv_store_4bit_kernel<3, true, BatchPtrs><<<T, 256, 0, s>>>(kv, kv_lora, n_rot, w, eps, pos, base, (uint8_t*) cache, ring,
                                                                       (int) kv_row_bytes(3, kv_lora, n_rot), hs.tag, (uint32_t*) hs.rows,
                                                                       hs.htag, hs.hidx, hs.hres, bp);
        else
            kv_store_kernel<true, BatchPtrs><<<T, 256, 0, s>>>(kv, kv_lora, n_rot, w, eps, pos, base, (__half*) cache, ring, hs.tag,
                                                               (uint32_t*) hs.rows, hs.htag, hs.hidx, hs.hres, bp);
    } else if (fmt == 1) {
        kv_store_q8_kernel<<<T, 256, 0, s>>>(kv, kv_lora, n_rot, w, eps, pos, base, (uint8_t*) cache, ring,
                                             (int) kv_q8_row_bytes(kv_lora, n_rot), hs.tag, (uint32_t*) hs.rows,
                                             hs.htag, hs.hidx, hs.hres);
    } else if (fmt == 2) {
        kv_store_4bit_kernel<2><<<T, 256, 0, s>>>(kv, kv_lora, n_rot, w, eps, pos, base, (uint8_t*) cache, ring,
                                                  (int) kv_row_bytes(2, kv_lora, n_rot), hs.tag, (uint32_t*) hs.rows,
                                                  hs.htag, hs.hidx, hs.hres);
    } else if (fmt == 3) {
        kv_store_4bit_kernel<3><<<T, 256, 0, s>>>(kv, kv_lora, n_rot, w, eps, pos, base, (uint8_t*) cache, ring,
                                                  (int) kv_row_bytes(3, kv_lora, n_rot), hs.tag, (uint32_t*) hs.rows,
                                                  hs.htag, hs.hidx, hs.hres);
    } else {
        kv_store_kernel<<<T, 256, 0, s>>>(kv, kv_lora, n_rot, w, eps, pos, base, (__half*) cache, ring, hs.tag,
                                          (uint32_t*) hs.rows, hs.htag, hs.hidx, hs.hres);
    }
    check("kv_store");
}
size_t attn_ws_floats(int T, int H, int kv_lora, int max_keys) {
    // (the larger of the two chunkings: T tokens at kKC, or the few-token calls' kKCmin with +3 keys for multi-token SWA)
    return std::max((size_t) T * H * ((max_keys + kKC - 1) / kKC),
                    (size_t) kMaxWin * H * ((max_keys + 3 + kKCmin - 1) / kKCmin)) * (kv_lora + 2);
}
namespace {
// attn_kernel's heads a block: 8 on NVIDIA, 16 on CDNA wave64 (MI210), 32 on other AMD
// (HY4_ATTN_HB=8 / 16 / 32 overrides - the same sums).  16 heads/block measured slightly faster than 32 on MI210
// across decode and both prompt lengths (mean 98.8 vs 98.4, 1382.7 vs 1368.8, 1535.7 vs 1526.2 tok/s).
int attn_heads_a_block() {
#if defined(MAYA_USE_HIP)
    static const int hb = [] {
        const char* e = std::getenv("HY4_ATTN_HB");
        const int v = e && *e ? std::atoi(e) : (cdna2_gpu() ? 16 : 32);
        return v == 8 || v == 16 ? v : 32;
    }();
    return hb;
#else
    return 8;
#endif
}
// attn_tc_kernel for the token windows: NVIDIA from Volta on (HY4_ATTN_TC=0: attn2_kernel); its shared memory past
// the 48 KB a launch takes by default asked for once a device
bool attn_tc_on(int fmt, int T = 0) {
#if defined(MAYA_USE_HIP)
    (void) fmt;
    (void) T;
    return false;
#else
    // Default on for multi-token windows (T >= 4) on sm_80+, and all T >= 1 on Volta/Turing (major == 7) where TC
    // outperforms attn2_kernel even at T=1; HY4_ATTN_TC=1 forces on for all T, HY4_ATTN_TC=0 forces off.
    static const int mode = [] {
        const char* e = std::getenv("HY4_ATTN_TC");
        if (!e || !e[0]) return 2;
        return std::atoi(e) != 0 ? 1 : 0;
    }();
    static std::atomic<int> known[64][2];   // 0: not asked yet, 1: no, 2: yes (sm_80+), 3: yes (sm_7x)
    int dev = 0;
    if (mode == 0 || cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) return false;
    const int slot = fmt >= 2 ? 1 : 0;
    int v = known[dev][slot].load(std::memory_order_relaxed);
    if (v == 0) {
        int major = 0;
        const bool ok = cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
                        major >= 7 &&
                        (slot == 0
                             ? cudaFuncSetAttribute(attn_tc_kernel<0>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                                    (int) kTcSmemBase) == cudaSuccess &&
                                   cudaFuncSetAttribute(attn_tc_kernel<1>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                                        (int) kTcSmemBase) == cudaSuccess &&
                                   cudaFuncSetAttribute(attn_tc_kernel<0, true, BatchPtrs>,
                                                        cudaFuncAttributeMaxDynamicSharedMemorySize,
                                                        (int) kTcSmemBase) == cudaSuccess &&
                                   cudaFuncSetAttribute(attn_tc_kernel<1, true, BatchPtrs>,
                                                        cudaFuncAttributeMaxDynamicSharedMemorySize,
                                                        (int) kTcSmemBase) == cudaSuccess &&
                                   cudaFuncSetAttribute(attn_tc_mt_kernel<true, 8>,
                                                        cudaFuncAttributeMaxDynamicSharedMemorySize,
                                                        (int) kTcSmemBase) == cudaSuccess &&
                                   cudaFuncSetAttribute(attn_tc_mt_kernel<false, 8>,
                                                        cudaFuncAttributeMaxDynamicSharedMemorySize,
                                                        (int) kTcSmemBase) == cudaSuccess &&
                                   cudaFuncSetAttribute(attn_tc_mt_kernel<true, 4>,
                                                        cudaFuncAttributeMaxDynamicSharedMemorySize,
                                                        (int) kTcSmemBase) == cudaSuccess &&
                                   cudaFuncSetAttribute(attn_tc_mt_kernel<false, 4>,
                                                        cudaFuncAttributeMaxDynamicSharedMemorySize,
                                                        (int) kTcSmemBase) == cudaSuccess &&
                                   cudaFuncSetAttribute(attn_tc_ix4_kernel<true>,
                                                        cudaFuncAttributeMaxDynamicSharedMemorySize,
                                                        (int) kTcSmemBase) == cudaSuccess &&
                                   cudaFuncSetAttribute(attn_tc_ix4_kernel<false>,
                                                        cudaFuncAttributeMaxDynamicSharedMemorySize,
                                                        (int) kTcSmemBase) == cudaSuccess
                             : cudaFuncSetAttribute(attn_tc_kernel<2>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                                    (int) kTcSmem) == cudaSuccess &&
                                   cudaFuncSetAttribute(attn_tc_kernel<3>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                                        (int) kTcSmem) == cudaSuccess &&
                                   cudaFuncSetAttribute(attn_tc_kernel<2, true, BatchPtrs>,
                                                        cudaFuncAttributeMaxDynamicSharedMemorySize,
                                                        (int) kTcSmem) == cudaSuccess &&
                                   cudaFuncSetAttribute(attn_tc_kernel<3, true, BatchPtrs>,
                                                        cudaFuncAttributeMaxDynamicSharedMemorySize,
                                                        (int) kTcSmem) == cudaSuccess);
        if (!ok) (void) cudaGetLastError();
        v = ok ? (major == 7 ? 3 : 2) : 1;
        known[dev][slot].store(v, std::memory_order_relaxed);
    }
    if (v < 2) return false;
    if (mode == 2 && T < 4 && v != 3) return false;
    return true;
#endif
}
// 4-bit attention/dequant fast paths (warp-register dequant + Q/O H256 basis shift). Opt-in.
bool kv4_fast_on() {
    static const bool on = std::getenv("HY4_ATTN_4BIT_FAST") && std::atoi(std::getenv("HY4_ATTN_4BIT_FAST")) != 0;
    return on;
}
}  // namespace
// 4-bit: `fmt` is the KvFmt code (0 F16, 1 Q8, 2 NVFP4, 3 RQ4).  For 0/1 the launches below are the
// original ones (same kernel, same tile, same shared-memory size and row bytes).
void attention(const float* q, int T, int H, int kv_lora, int n_rot, const uint16_t* cache, int ring, const int* keys,
               int ldk, const int* lo, const int* nk, int max_keys, float scale, const float* sinks, float* ws,
               float* out, cudaStream_t s, int fmt, Q8Out q8o, const BatchPtrs* caches) {
    if (kv_lora != 512 || n_rot != 64 || fmt < 0 || fmt > 3) {
        std::fprintf(stderr, "maya-hy4 attention: kv_lora %d + rope %d fmt %d (512 + 64 only)\n", kv_lora, n_rot, fmt);
        g_err.fetch_add(1);
        return;
    }
    const BatchPtrs bp = caches ? *caches : BatchPtrs{};
    const bool multi_cache = bp.p[0] != nullptr;
    // (every window of the token path - a decode step, a draft's verify window - in chunks of kKCmin: a token's sums are
    // the same whichever window it is in, so drafting does not change a greedy answer)
    const int kc = T <= kMaxWin ? kKCmin : kKC;
    int nchunk = (max_keys + kc - 1) / kc;
    int mt_extra = 0;
    const int rb = fmt == 0 ? 0 : (fmt == 1 ? (int) kv_q8_row_bytes(kv_lora, n_rot)
                                            : (int) kv_row_bytes(fmt, kv_lora, n_rot));
    const int hb = attn_heads_a_block();
    // (8 heads a block - NVIDIA, or HY4_ATTN_HB=8 on AMD: attn2_kernel, attn_kernel's sums in fewer loads; HY4_ATTN_OLD:
    //  attn_kernel, as before.  16 / 32 - AMD: attn_kernel over that many heads.  The same bits every way)
    static const bool old = std::getenv("HY4_ATTN_OLD") != nullptr;
    const bool fast4 = fmt >= 2 && kv4_fast_on();
    const dim3 grid((unsigned) nchunk, (unsigned) ((H + hb - 1) / hb), (unsigned) T);
    if (fmt >= 2) {   // (one-time startup log: the format and the staged tile actually in use)
        static int logged[4] = {0, 0, 0, 0};
        if (!logged[fmt]) {
            logged[fmt] = 1;
            const size_t tc_smem =
#if !defined(MAYA_USE_HIP)
                kTcSmem;
#else
                0;
#endif
            std::fprintf(stderr, "maya-hy4 kv: %s rows (%d B), attn tile %d, tc smem %zu B, 4bit fast=%d\n",
                         kv_quant::fmt_name((kv_quant::KvFmt) fmt), rb,
                         hb == 32 || hb == 16 || old ? kTile : (kc == kKCmin ? kTile2 : kTile), tc_smem,
                         fast4 ? 1 : 0);
        }
    }
    if (hb == 32) {
        if (multi_cache) {
            if (fmt == 0) attn_kernel<0, 32, true, BatchPtrs><<<grid, 1024, 0, s>>>(q, H, cache, ring, keys, ldk, lo, nk, scale, nchunk, kc, ws, rb, fast4, bp);
            else if (fmt == 1) attn_kernel<1, 32, true, BatchPtrs><<<grid, 1024, 0, s>>>(q, H, cache, ring, keys, ldk, lo, nk, scale, nchunk, kc, ws, rb, fast4, bp);
            else if (fmt == 2) attn_kernel<2, 32, true, BatchPtrs><<<grid, 1024, 0, s>>>(q, H, cache, ring, keys, ldk, lo, nk, scale, nchunk, kc, ws, rb, fast4, bp);
            else attn_kernel<3, 32, true, BatchPtrs><<<grid, 1024, 0, s>>>(q, H, cache, ring, keys, ldk, lo, nk, scale, nchunk, kc, ws, rb, fast4, bp);
        } else {
            if (fmt == 0) attn_kernel<0, 32><<<grid, 1024, 0, s>>>(q, H, cache, ring, keys, ldk, lo, nk, scale, nchunk, kc, ws, rb, fast4);
            else if (fmt == 1) attn_kernel<1, 32><<<grid, 1024, 0, s>>>(q, H, cache, ring, keys, ldk, lo, nk, scale, nchunk, kc, ws, rb, fast4);
            else if (fmt == 2) attn_kernel<2, 32><<<grid, 1024, 0, s>>>(q, H, cache, ring, keys, ldk, lo, nk, scale, nchunk, kc, ws, rb, fast4);
            else attn_kernel<3, 32><<<grid, 1024, 0, s>>>(q, H, cache, ring, keys, ldk, lo, nk, scale, nchunk, kc, ws, rb, fast4);
        }
    } else if (hb == 16) {
        if (multi_cache) {
            if (fmt == 0) attn_kernel<0, 16, true, BatchPtrs><<<grid, 512, 0, s>>>(q, H, cache, ring, keys, ldk, lo, nk, scale, nchunk, kc, ws, rb, fast4, bp);
            else if (fmt == 1) attn_kernel<1, 16, true, BatchPtrs><<<grid, 512, 0, s>>>(q, H, cache, ring, keys, ldk, lo, nk, scale, nchunk, kc, ws, rb, fast4, bp);
            else if (fmt == 2) attn_kernel<2, 16, true, BatchPtrs><<<grid, 512, 0, s>>>(q, H, cache, ring, keys, ldk, lo, nk, scale, nchunk, kc, ws, rb, fast4, bp);
            else attn_kernel<3, 16, true, BatchPtrs><<<grid, 512, 0, s>>>(q, H, cache, ring, keys, ldk, lo, nk, scale, nchunk, kc, ws, rb, fast4, bp);
        } else {
            if (fmt == 0) attn_kernel<0, 16><<<grid, 512, 0, s>>>(q, H, cache, ring, keys, ldk, lo, nk, scale, nchunk, kc, ws, rb, fast4);
            else if (fmt == 1) attn_kernel<1, 16><<<grid, 512, 0, s>>>(q, H, cache, ring, keys, ldk, lo, nk, scale, nchunk, kc, ws, rb, fast4);
            else if (fmt == 2) attn_kernel<2, 16><<<grid, 512, 0, s>>>(q, H, cache, ring, keys, ldk, lo, nk, scale, nchunk, kc, ws, rb, fast4);
            else attn_kernel<3, 16><<<grid, 512, 0, s>>>(q, H, cache, ring, keys, ldk, lo, nk, scale, nchunk, kc, ws, rb, fast4);
        }
    } else if (old) {
        if (multi_cache) {
            if (fmt == 0) attn_kernel<0, 8, true, BatchPtrs><<<grid, 256, 0, s>>>(q, H, cache, ring, keys, ldk, lo, nk, scale, nchunk, kc, ws, rb, fast4, bp);
            else if (fmt == 1) attn_kernel<1, 8, true, BatchPtrs><<<grid, 256, 0, s>>>(q, H, cache, ring, keys, ldk, lo, nk, scale, nchunk, kc, ws, rb, fast4, bp);
            else if (fmt == 2) attn_kernel<2, 8, true, BatchPtrs><<<grid, 256, 0, s>>>(q, H, cache, ring, keys, ldk, lo, nk, scale, nchunk, kc, ws, rb, fast4, bp);
            else attn_kernel<3, 8, true, BatchPtrs><<<grid, 256, 0, s>>>(q, H, cache, ring, keys, ldk, lo, nk, scale, nchunk, kc, ws, rb, fast4, bp);
        } else {
            if (fmt == 0) attn_kernel<0><<<grid, 256, 0, s>>>(q, H, cache, ring, keys, ldk, lo, nk, scale, nchunk, kc, ws, rb, fast4);
            else if (fmt == 1) attn_kernel<1><<<grid, 256, 0, s>>>(q, H, cache, ring, keys, ldk, lo, nk, scale, nchunk, kc, ws, rb, fast4);
            else if (fmt == 2) attn_kernel<2><<<grid, 256, 0, s>>>(q, H, cache, ring, keys, ldk, lo, nk, scale, nchunk, kc, ws, rb, fast4);
            else attn_kernel<3><<<grid, 256, 0, s>>>(q, H, cache, ring, keys, ldk, lo, nk, scale, nchunk, kc, ws, rb, fast4);
        }
    } else if (kc == kKCmin && (H % 16 == 0 || H > 8) && attn_tc_on(fmt, T)) {
#if !defined(MAYA_USE_HIP)
        const dim3 g16((unsigned) nchunk, (unsigned) ((H + 15) / 16), (unsigned) T);
        const size_t sm = fmt >= 2 ? kTcSmem : kTcSmemBase;
        if (multi_cache) {
            if (fmt == 0) attn_tc_kernel<0, true, BatchPtrs><<<g16, 256, sm, s>>>(q, H, cache, ring, keys, ldk, lo, nk, scale, nchunk, ws, rb, bp);
            else if (fmt == 1) attn_tc_kernel<1, true, BatchPtrs><<<g16, 256, sm, s>>>(q, H, cache, ring, keys, ldk, lo, nk, scale, nchunk, ws, rb, bp);
            else if (fmt == 2) attn_tc_kernel<2, true, BatchPtrs><<<g16, 256, sm, s>>>(q, H, cache, ring, keys, ldk, lo, nk, scale, nchunk, ws, rb, bp);
            else attn_tc_kernel<3, true, BatchPtrs><<<g16, 256, sm, s>>>(q, H, cache, ring, keys, ldk, lo, nk, scale, nchunk, ws, rb, bp);
        } else {
            if (fmt == 0) attn_tc_kernel<0><<<g16, 256, sm, s>>>(q, H, cache, ring, keys, ldk, lo, nk, scale, nchunk, ws, rb);
            else if (fmt == 1) attn_tc_kernel<1><<<g16, 256, sm, s>>>(q, H, cache, ring, keys, ldk, lo, nk, scale, nchunk, ws, rb);
            else if (fmt == 2) attn_tc_kernel<2><<<g16, 256, sm, s>>>(q, H, cache, ring, keys, ldk, lo, nk, scale, nchunk, ws, rb);
            else attn_tc_kernel<3><<<g16, 256, sm, s>>>(q, H, cache, ring, keys, ldk, lo, nk, scale, nchunk, ws, rb);
        }
#endif
    } else if (!multi_cache && fmt < 2 && kc == kKCmin && keys == nullptr && (ring > 0 || lo == nullptr) && T >= 2 && (H == 8 || H == 4) &&
               attn_tc_on(fmt, std::max(T, 4))) {
#if !defined(MAYA_USE_HIP)
        const bool q8 = fmt == 1;
        const int mt = 16 / H;
        mt_extra = ring > 0 ? (mt - 1) : 0;
        nchunk = (max_keys + mt_extra + kc - 1) / kc;
        const dim3 gmt((unsigned) nchunk, (unsigned) ((T + mt - 1) / mt), 1);
        if (H == 8) {
            if (q8) attn_tc_mt_kernel<true, 8><<<gmt, 256, kTcSmemBase, s>>>(q, T, H, cache, ring, lo, nk, scale, nchunk, ws, rb);
            else attn_tc_mt_kernel<false, 8><<<gmt, 256, kTcSmemBase, s>>>(q, T, H, cache, ring, lo, nk, scale, nchunk, ws, 0);
        } else {
            if (q8) attn_tc_mt_kernel<true, 4><<<gmt, 256, kTcSmemBase, s>>>(q, T, H, cache, ring, lo, nk, scale, nchunk, ws, rb);
            else attn_tc_mt_kernel<false, 4><<<gmt, 256, kTcSmemBase, s>>>(q, T, H, cache, ring, lo, nk, scale, nchunk, ws, 0);
        }
#endif
    } else if (!multi_cache && fmt < 2 && kc == kKCmin && keys != nullptr && ring == 0 && T >= 2 && H == 4 &&
               attn_tc_on(fmt, std::max(T, 4))) {
#if !defined(MAYA_USE_HIP)
        const bool q8 = fmt == 1;
        const dim3 gix((unsigned) nchunk, (unsigned) ((T + 3) / 4), 1);
        if (q8) attn_tc_ix4_kernel<true><<<gix, 256, kTcSmemBase, s>>>(q, T, H, cache, keys, ldk, nk, scale, nchunk, ws, rb);
        else attn_tc_ix4_kernel<false><<<gix, 256, kTcSmemBase, s>>>(q, T, H, cache, keys, ldk, nk, scale, nchunk, ws, 0);
#endif
    } else {
        if (multi_cache) {
            if (fmt == 0) attn2_kernel<0, true, BatchPtrs><<<grid, 256, 0, s>>>(q, H, cache, ring, keys, ldk, lo, nk, scale, nchunk, kc, ws, rb, fast4, bp);
            else if (fmt == 1) attn2_kernel<1, true, BatchPtrs><<<grid, 256, 0, s>>>(q, H, cache, ring, keys, ldk, lo, nk, scale, nchunk, kc, ws, rb, fast4, bp);
            else if (fmt == 2) attn2_kernel<2, true, BatchPtrs><<<grid, 256, 0, s>>>(q, H, cache, ring, keys, ldk, lo, nk, scale, nchunk, kc, ws, rb, fast4, bp);
            else attn2_kernel<3, true, BatchPtrs><<<grid, 256, 0, s>>>(q, H, cache, ring, keys, ldk, lo, nk, scale, nchunk, kc, ws, rb, fast4, bp);
        } else {
            if (fmt == 0) attn2_kernel<0><<<grid, 256, 0, s>>>(q, H, cache, ring, keys, ldk, lo, nk, scale, nchunk, kc, ws, rb, fast4);
            else if (fmt == 1) attn2_kernel<1><<<grid, 256, 0, s>>>(q, H, cache, ring, keys, ldk, lo, nk, scale, nchunk, kc, ws, rb, fast4);
            else if (fmt == 2) attn2_kernel<2><<<grid, 256, 0, s>>>(q, H, cache, ring, keys, ldk, lo, nk, scale, nchunk, kc, ws, rb, fast4);
            else attn2_kernel<3><<<grid, 256, 0, s>>>(q, H, cache, ring, keys, ldk, lo, nk, scale, nchunk, kc, ws, rb, fast4);
        }
    }
    check("attention");
    attn_combine_kernel<<<dim3((unsigned) H, (unsigned) std::min(T, 65535)), 512, 0, s>>>(
        T, H, nchunk, kc, nk, sinks, ws, out, q8o, mt_extra);
    check("attn_combine");
}
bool attn_flash(const float* q, int T, int H, int kv_lora, int n_rot, const uint16_t* cache, int ring, const int* keys,
                int ldk, const int* nk, const int* pos, int window, float scale, const float* sinks, float* out,
                cudaStream_t s, int fmt) {
#if defined(MAYA_USE_HIP)
    (void) q, (void) T, (void) H, (void) kv_lora, (void) n_rot, (void) cache, (void) ring, (void) keys, (void) ldk;
    (void) nk, (void) pos, (void) window, (void) scale, (void) sinks, (void) out, (void) s, (void) fmt;
    return false;
#else
    static const int env = std::getenv("HY4_ATTN_FLASH") ? std::atoi(std::getenv("HY4_ATTN_FLASH")) : -1;
    if (env == 0 || T <= 0 || kv_lora != 512 || n_rot != 64 || fmt < 0 || fmt > 3) return false;
    const bool use_mt = (keys == nullptr && (fmt == 0 || fmt == 1) && H > 0 && H <= 32 && (32 % H) == 0);
    if (!use_mt && (H <= 0 || H % 32 != 0)) return false;
    static std::atomic<int> known[64];   // 0: not asked yet, 1: no, 2: yes (sm_70+), 3: yes (sm_80+)
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) return false;
    int v = known[dev].load(std::memory_order_relaxed);
    if (v == 0) {
        int major = 0;
        const bool ok = cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
                        major >= 7 &&
                        cudaFuncSetAttribute(attn_flash_kernel<0>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                             (int) kFlSmem) == cudaSuccess &&
                        cudaFuncSetAttribute(attn_flash_kernel<1>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                             (int) kFlSmem) == cudaSuccess &&
                        cudaFuncSetAttribute(attn_flash_kernel<2>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                             (int) kFlSmem) == cudaSuccess &&
                        cudaFuncSetAttribute(attn_flash_kernel<3>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                             (int) kFlSmem) == cudaSuccess &&
                        cudaFuncSetAttribute(attn_flash_mt_kernel<true>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                             (int) kFlSmem) == cudaSuccess &&
                        cudaFuncSetAttribute(attn_flash_mt_kernel<false>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                             (int) kFlSmem) == cudaSuccess;
        if (!ok) (void) cudaGetLastError();
        v = ok ? (major >= 8 ? 3 : 2) : 1;
        known[dev].store(v, std::memory_order_relaxed);
    }
    if (v < 2 || (env < 0 && v < 3)) return false;
    const int rb = fmt == 0 ? 0 : (fmt == 1 ? (int) kv_q8_row_bytes(kv_lora, n_rot)
                                            : (int) kv_row_bytes(fmt, kv_lora, n_rot));
    if (use_mt) {
        const int B = 32 / H;
        const dim3 grid(1u, (unsigned) ((T + B - 1) / B));
        if (fmt == 1) attn_flash_mt_kernel<true><<<grid, 256, kFlSmem, s>>>(q, T, H, cache, ring, rb, pos, window, scale, sinks, out);
        else attn_flash_mt_kernel<false><<<grid, 256, kFlSmem, s>>>(q, T, H, cache, ring, rb, pos, window, scale, sinks, out);
        check("attn_flash_mt");
        return true;
    }
    const dim3 grid((unsigned) (H / 32), (unsigned) T);
    const size_t sm = kFlSmem;
    if (fmt == 0) attn_flash_kernel<0><<<grid, 256, sm, s>>>(q, H, cache, ring, rb, keys, ldk, nk, pos, window, scale, sinks, out);
    else if (fmt == 1) attn_flash_kernel<1><<<grid, 256, sm, s>>>(q, H, cache, ring, rb, keys, ldk, nk, pos, window, scale, sinks, out);
    else if (fmt == 2) attn_flash_kernel<2><<<grid, 256, sm, s>>>(q, H, cache, ring, rb, keys, ldk, nk, pos, window, scale, sinks, out);
    else attn_flash_kernel<3><<<grid, 256, sm, s>>>(q, H, cache, ring, rb, keys, ldk, nk, pos, window, scale, sinks, out);
    check("attn_flash");
    return true;
#endif
}
bool attn_wmma_on() {
#if defined(MAYA_USE_HIP)
    // (the device's arch once a device: gfx11 - RDNA 3 / 3.5 - by default; gfx12 only with HY4_ATTN_WMMA=1, not
    //  measured there; HY4_ATTN_WMMA=0 off everywhere)
    static const int env = std::getenv("HY4_ATTN_WMMA") ? std::atoi(std::getenv("HY4_ATTN_WMMA")) : -1;
    static std::atomic<int> known[64];   // 0: not asked yet, 1: no, 2: yes
    int dev = 0;
    if (env == 0 || cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) return false;
    int v = known[dev].load(std::memory_order_relaxed);
    if (v == 0) {
        cudaDeviceProp p{};
        const bool ok = cudaGetDeviceProperties(&p, dev) == cudaSuccess;
        v = ok && (std::strncmp(p.gcnArchName, "gfx11", 5) == 0 ||
                   (env == 1 && std::strncmp(p.gcnArchName, "gfx12", 5) == 0)) ? 2 : 1;
        known[dev].store(v, std::memory_order_relaxed);
    }
    return v == 2;
#else
    return false;
#endif
}
bool attention_wmma(const float* q, int T, int H, int kv_lora, int n_rot, const uint16_t* cache, int ring,
                    const int* keys, int ldk, const int* nk, float scale, const float* sinks, float* out,
                    cudaStream_t s, int fmt) {
    // 4-bit: the RDNA WMMA path has no 4-bit tile staging; return false so the caller takes the
    // format-aware attention() kernel instead (never read a 400B row as a 1152B one).
    if (fmt < 0 || fmt > 1) return false;
    if (T <= 0 || kv_lora != 512 || n_rot != 64 || keys == nullptr || H % 16 != 0 || !attn_wmma_on()) return false;
    // G: the groups of 16 heads a block sharing a staged tile - 2 where the heads come in 32s (HY4_ATTN_WMMA_G=1: one)
    static const int g1 = std::getenv("HY4_ATTN_WMMA_G") ? std::atoi(std::getenv("HY4_ATTN_WMMA_G")) : 0;
    const int G = H % 32 == 0 && g1 != 1 ? 2 : 1;
    const int rb = fmt == 1 ? (int) kv_q8_row_bytes(kv_lora, n_rot) : 0;
    const dim3 grid((unsigned) (H / (16 * G)), (unsigned) T);
    if (G == 2) {
        if (fmt == 1) attn_wmma_kernel<true, 2><<<grid, 512, 0, s>>>(q, H, cache, ring, keys, ldk, nk, scale, sinks, out, rb, nullptr, 0, 1);
        else attn_wmma_kernel<false, 2><<<grid, 512, 0, s>>>(q, H, cache, ring, keys, ldk, nk, scale, sinks, out, rb, nullptr, 0, 1);
    } else {
        if (fmt == 1) attn_wmma_kernel<true, 1><<<grid, 256, 0, s>>>(q, H, cache, ring, keys, ldk, nk, scale, sinks, out, rb, nullptr, 0, 1);
        else attn_wmma_kernel<false, 1><<<grid, 256, 0, s>>>(q, H, cache, ring, keys, ldk, nk, scale, sinks, out, rb, nullptr, 0, 1);
    }
    check("attention_wmma");
    return true;
}
// HY4_ATTN_WIN_WMMA: a prompt chunk's sliding-window attention in one launch on RDNA's matrix cores - attn_wmma_kernel
// over each token's window (pos[t] - window + 1 .. pos[t]) in place of attn_prompt's GEMMs and softmax a sub-batch of
// kSub tokens at a time; the cache's rows (ring) must still hold every token's window (the caller's !wrapped()).
// Within rounding of attn_prompt's sums (F16 queries and probabilities there, ~22-bit split here).
// 4-bit: fmt >= 2 returns false so the format-aware attention path runs instead.
bool attention_wmma_window(const float* q, int T, int H, int kv_lora, int n_rot, const uint16_t* cache, int ring,
                           const int* pos, int window, float scale, const float* sinks, float* out, cudaStream_t s,
                           int fmt) {
    static const int env = std::getenv("HY4_ATTN_WIN_WMMA") ? std::atoi(std::getenv("HY4_ATTN_WIN_WMMA")) : 0;
    if (env == 0 || fmt < 0 || fmt > 1 || T <= 0 || kv_lora != 512 || n_rot != 64 || pos == nullptr || H % 16 != 0 ||
        !attn_wmma_on())
        return false;
    static const int g1 = std::getenv("HY4_ATTN_WMMA_G") ? std::atoi(std::getenv("HY4_ATTN_WMMA_G")) : 0;
    // (HY4_ATTN_WIN_F16=1: queries and probabilities as one F16 value - attn_prompt's precision, half the products)
    static const int split = std::getenv("HY4_ATTN_WIN_F16") && std::atoi(std::getenv("HY4_ATTN_WIN_F16")) != 0 ? 0 : 1;
    // (HY4_ATTN_WMMA_G=4 and 64 heads: one block a token - its window's tiles staged once for all of them)
    const int G = g1 == 4 && H % 64 == 0 ? 4 : H % 32 == 0 && g1 != 1 ? 2 : 1;
    const int rb = fmt == 1 ? (int) kv_q8_row_bytes(kv_lora, n_rot) : 0;
    const dim3 grid((unsigned) (H / (16 * G)), (unsigned) T);
    if (G == 4) {
        if (fmt == 1) attn_wmma_kernel<true, 4><<<grid, 1024, 0, s>>>(q, H, cache, ring, nullptr, 0, nullptr, scale, sinks, out, rb, pos, window, split);
        else attn_wmma_kernel<false, 4><<<grid, 1024, 0, s>>>(q, H, cache, ring, nullptr, 0, nullptr, scale, sinks, out, rb, pos, window, split);
    } else if (G == 2) {
        if (fmt == 1) attn_wmma_kernel<true, 2><<<grid, 512, 0, s>>>(q, H, cache, ring, nullptr, 0, nullptr, scale, sinks, out, rb, pos, window, split);
        else attn_wmma_kernel<false, 2><<<grid, 512, 0, s>>>(q, H, cache, ring, nullptr, 0, nullptr, scale, sinks, out, rb, pos, window, split);
    } else {
        if (fmt == 1) attn_wmma_kernel<true, 1><<<grid, 256, 0, s>>>(q, H, cache, ring, nullptr, 0, nullptr, scale, sinks, out, rb, pos, window, split);
        else attn_wmma_kernel<false, 1><<<grid, 256, 0, s>>>(q, H, cache, ring, nullptr, 0, nullptr, scale, sinks, out, rb, pos, window, split);
    }
    check("attention_wmma_window");
    return true;
}
bool sigmoid_mul(float* x, const float* g, size_t n, cudaStream_t s, Q8Out q8, float* amax_out) {
    if (n % 32 != 0) q8 = Q8Out{};
    if (q8.q == nullptr && (n & 3) == 0 && n >= 1024) {
        if (amax_out) sm_zero_f32_scalar(amax_out, s);
        const size_t n4 = n >> 2;
        const unsigned nb = (unsigned) std::min<size_t>(512, (n4 + 255) / 256);
        sigmoid_mul_vec4_kernel<<<nb, 256, 0, s>>>(x, g, n4, amax_out);
        check("sigmoid_mul_vec4");
        return false;
    }
    sigmoid_mul_kernel<<<(unsigned) ((n + 255) / 256), 256, 0, s>>>(x, g, n, q8);
    check("sigmoid_mul");
    return q8.q != nullptr;
}
void sigmoid_mul_f16_to_f32(const uint16_t* x16, const float* g, float* out, size_t n, float* amax_out,
                            cudaStream_t s) {
    if (n == 0) return;
    if (amax_out) sm_zero_f32_scalar(amax_out, s);
    const size_t n4 = n >> 2;
    const unsigned nb = (unsigned) std::min<size_t>(512, (n4 + 255) / 256);
    sigmoid_mul_f16_to_f32_vec4_kernel<<<nb, 256, 0, s>>>(x16, g, out, n4, amax_out);
    check("sigmoid_mul_f16_to_f32");
}
bool swiglu(const float* g, const float* u, size_t ldg, int rows, int n, float* h, size_t ldh, cudaStream_t s, Q8Out q8,
            float* amax_out) {
    const size_t total = (size_t) rows * n;
    if (n % 32 != 0) q8 = Q8Out{};
    if (q8.q == nullptr && ldg == (size_t) n && ldh == (size_t) n && (total & 3) == 0 && total >= 1024) {
        if (amax_out) sm_zero_f32_scalar(amax_out, s);
        const size_t n4 = total >> 2;
        const unsigned nb = (unsigned) std::min<size_t>(512, (n4 + 255) / 256);
        swiglu_vec4_kernel<<<nb, 256, 0, s>>>(g, u, h, n4, amax_out);
        check("swiglu_vec4");
        return false;
    }
    swiglu_kernel<<<(unsigned) ((total + 255) / 256), 256, 0, s>>>(g, u, ldg, n, h, ldh, total, q8);
    check("swiglu");
    return q8.q != nullptr;
}
bool swiglu_fast_q8(const float* g, const float* u, int rows, int n, float* h, cudaStream_t s, Q8Out q8) {
    const size_t total = (size_t) rows * n;
    if (total == 0) return false;
    if (n % 32 != 0) q8 = Q8Out{};
    if (q8.q != nullptr && total >= 1024 && (total & 3) == 0) {
        swiglu_fast_q8_kernel<<<(unsigned) ((total + 255) / 256), 256, 0, s>>>(g, u, h, total, q8);
        check("swiglu_fast_q8");
        return true;
    }
    return swiglu(g, u, (size_t) n, rows, n, h, (size_t) n, s, q8);
}
void add(float* y, const float* x, size_t n, cudaStream_t s) {
    if ((n & 3) == 0 && n >= 1024) {
        const size_t n4 = n >> 2;
        add_vec4_kernel<<<(unsigned) std::min<size_t>(512, (n4 + 255) / 256), 256, 0, s>>>(y, x, n4);
        check("add_vec4");
        return;
    }
    add_kernel<<<(unsigned) ((n + 255) / 256), 256, 0, s>>>(y, x, n);
    check("add");
}
namespace {
__global__ void __launch_bounds__(256) pack_lane_d2h_kernel(const int* __restrict__ ids, const float* __restrict__ w,
                                                            const float* __restrict__ lat, int n_id, int n_lat,
                                                            int* __restrict__ h_ids, float* __restrict__ h_w,
                                                            float* __restrict__ h_lat) {
    const int tid = (int) threadIdx.x;
    for (int i = tid; i < n_id; i += 256) {
        h_ids[i] = ids[i];
        h_w[i] = w[i];
    }
    const int n4 = n_lat >> 2;
    const float4* __restrict__ l4 = (const float4*) lat;
    float4* __restrict__ d4 = (float4*) h_lat;
    for (int i = tid; i < n4; i += 256) d4[i] = l4[i];
    for (int i = (n4 << 2) + tid; i < n_lat; i += 256) h_lat[i] = lat[i];
}
}  // namespace
void pack_lane_d2h(const int* ids, const float* w, const float* lat, int n_id, int n_lat, int* h_ids, float* h_w,
                   float* h_lat, cudaStream_t s) {
    pack_lane_d2h_kernel<<<1, 256, 0, s>>>(ids, w, lat, n_id, n_lat, h_ids, h_w, h_lat);
    check("pack_lane_d2h");
}
void addmul(float* y, const float* x, const float* w, size_t n, cudaStream_t s) {
    addmul_kernel<<<(unsigned) ((n + 255) / 256), 256, 0, s>>>(y, x, w, n);
    check("addmul");
}
void router(const float* logits, int T, int n_exp, const float* bias, int n_used, bool norm, float scale, int* ids,
            float* w, cudaStream_t s) {
    if (n_exp > 1024 || n_used > 16) {
        std::fprintf(stderr, "maya-hy4 router: %d experts, %d a token (1024 / 16 at most)\n", n_exp, n_used);
        g_err.fetch_add(1);
        return;
    }
    static const bool sort = std::getenv("HY4_ROUTER_SORT") != nullptr;   // (the block-wide sort: the earlier kernel)
    static const bool warp = std::getenv("HY4_ROUTER_WARP") != nullptr;   // (the one-warp picks)
    if (!sort && !warp && n_exp <= 512 && n_used <= 16)
        router_bitonic_kernel<<<(unsigned) T, 512, 0, s>>>(logits, n_exp, bias, n_used, norm ? 1 : 0, scale, ids, w);
    else if (!sort && n_exp <= 512 && n_used <= 32)
        router_warp_kernel<16><<<(unsigned) T, 32, 0, s>>>(logits, n_exp, bias, n_used, norm ? 1 : 0, scale, ids, w);
    else if (!sort && n_used <= 32)
        router_warp_kernel<32><<<(unsigned) T, 32, 0, s>>>(logits, n_exp, bias, n_used, norm ? 1 : 0, scale, ids, w);
    else
        router_kernel<<<(unsigned) T, 1024, 0, s>>>(logits, n_exp, bias, n_used, norm ? 1 : 0, scale, ids, w);
    check("router");
}
bool group_experts(const int* ids, int T, int n_used, int n_exp, const uint8_t* base, size_t stride,
                   unsigned long long* grp_ptr, int* grp_start, int* grp_ent, int* n_groups, cudaStream_t s,
                   const int* slot, float* w, const unsigned long long* eptr, const int* who, int cap,
                   const unsigned long long* lend, int n1) {
    static const bool serial = std::getenv("HY4_GROUP_SERIAL") != nullptr;   // (the earlier one-thread sort)
    static const bool par2 = !(std::getenv("HY4_GROUP_PAR2") && std::getenv("HY4_GROUP_PAR2")[0] == '0');   // (=0: group_par_kernel)
    // (HY4_GROUP_CAP=0: no group split - a window of more than 8 tokens by the 16-entry kernels, as before)
    static const bool cap_on = !(std::getenv("HY4_GROUP_CAP") && std::getenv("HY4_GROUP_CAP")[0] == '0');
    bool capped = false;
    if (!serial && par2 && n_exp <= 1024 && T * n_used <= 16 * 16) {
        const int cp = cap_on && cap > 0 && T > cap ? cap : 0;
        static const bool gp2_fast = [] {
            const char* e = std::getenv("HY4_GP2_FAST");
            if (e != nullptr && *e != '\0') return std::atoi(e) != 0;
            return cdna2_gpu();
        }();
        const bool gf = gp2_fast && n_exp <= 512 && T * n_used <= 512;
        group_par2_kernel<<<1, gf ? 512 : 1024, 0, s>>>(ids, T, n_used, n_exp, base, stride, grp_ptr, grp_start, grp_ent, n_groups,
                                                        slot, w, eptr, who, cp, gf ? 1 : 0);
        capped = cp > 0;
    } else if (!serial && n_exp <= 1024) {
        group_par_kernel<<<1, 1024, 0, s>>>(ids, T, n_used, n_exp, base, stride, grp_ptr, grp_start, grp_ent, n_groups,
                                            slot, w, eptr, who);
    } else {
        group_kernel<<<1, 256, 0, s>>>(ids, T, n_used, n_exp, base, stride, grp_ptr, grp_start, grp_ent, n_groups, slot, w,
                                       eptr, who);
    }
    // (HY4_LEND: the lent slots' groups through the lend table - the GPU fetch's eptr wins; no table: nothing more)
    if (lend != nullptr && eptr == nullptr)
        group_lend_kernel<<<1, 256, 0, s>>>(ids, n_used, base, stride, grp_ptr, grp_start, grp_ent, n_groups, slot, lend,
                                            n1);
    check("group_experts");
    return capped;
}
void plan_experts(const int* ids, int n_used, const uint8_t* base, size_t stride, unsigned long long* plan,
                  cudaStream_t s, const int* slot, float* w, const unsigned long long* eptr, const int* who,
                  const unsigned long long* lend, int n1) {
    plan_kernel<<<1, 32, 0, s>>>(ids, n_used, base, stride, plan, slot, w, eptr, who);
    if (lend != nullptr && eptr == nullptr) plan_lend_kernel<<<1, 32, 0, s>>>(ids, n_used, base, stride, plan, slot, lend, n1);
    check("plan_experts");
}
// One block of 1024 threads (n_exp <= 1024, T n_used <= 256): see fetch_resolve.  Every choice is a function of the
// window's picks and the layer's state alone (ranks by score with the expert's number breaking ties; the staging slot a
// miss lands in may vary from run to run, where it lies does not change what is computed)
__global__ void __launch_bounds__(1024) fetch_resolve_kernel(const int* __restrict__ ids, int T, int n_used,
                                                             FetchLayer fl, FetchScratch fs, int k_gpu, int cache,
                                                             float decay, int ahead) {
    __shared__ int ent[kMaxWin * 16];
    __shared__ int cnt[1024], miss_e[kMaxWin * 16], vict_e[kMaxWin * 16];
    __shared__ float sc[1024];
    __shared__ unsigned char gpu_e[1024], kind[1024];   // kind: 1 a miss, 2 a victim candidate
    __shared__ int n_miss, n_vict, n_fetch, n_stage, n_hit, n_lane, n_zc, n_adm;
    const int tid = threadIdx.x, n_ent = T * n_used, n_exp = fl.n_exp;
    if (tid == 0) n_miss = n_vict = n_fetch = n_stage = n_hit = n_lane = n_zc = n_adm = 0;
    for (int i = tid; i < n_ent; i += blockDim.x) ent[i] = ids[i];
    if (tid < n_exp) {
        cnt[tid] = 0;
        gpu_e[tid] = 0;
    }
    __syncthreads();
    if (tid < T) {   // (a token's entries in pick order: its VRAM ones, then its first k_gpu others, this GPU's)
        int g = 0, hit = 0, lane = 0;
        for (int j = 0; j < n_used; ++j) {
            const int i = tid * n_used + j, e = ent[i];
            // host-backed helper: an expert owned by another unit is skipped entirely (own==nullptr on every mainline
            // path: here is always true, byte-identical to the original).
            const bool here = fl.own == nullptr || fl.own[e] == fl.unit;
            const bool res = here && fl.slot[e] >= 0;
            const bool mine = here && (res || k_gpu < 0 || g < k_gpu);
            if (!res && mine) ++g;
            if (!ahead) fs.who[i] = mine ? 0 : 1;
            if (mine) gpu_e[e] = 1;
            hit += res;
            lane += here && !mine;
            if (here) atomicAdd(&cnt[e], 1);
        }
        atomicAdd(&n_hit, hit);
        atomicAdd(&n_lane, lane);
    }
    __syncthreads();
    if (tid < n_exp) {
        const int s = fl.slot[tid];
        float v = 0.0f;
        if (cache) {
            v = fl.score[tid] * powf(decay, (float) T) + (float) cnt[tid];
            if (!ahead) fl.score[tid] = v;   // (a guess weighs as the picks would, and is not counted)
        }
        sc[tid] = v;
        kind[tid] = gpu_e[tid] && s < 0 ? 1 : cache && s >= 0 && cnt[tid] == 0 ? 2 : 0;
    }
    __syncthreads();
    if (tid < n_exp && kind[tid] != 0) {   // ranks: the misses by score down, the victims by score up
        const float v = sc[tid];
        const bool m = kind[tid] == 1;
        int r = 0;
        for (int e = 0; e < n_exp; ++e)
            if (kind[e] == kind[tid] && (m ? (sc[e] > v || (sc[e] == v && e < tid)) : (sc[e] < v || (sc[e] == v && e < tid))))
                ++r;
        if (m) {
            miss_e[r] = tid;   // (r < n_ent: at most a miss an entry)
            atomicAdd(&n_miss, 1);
        } else {
            if (r < kMaxWin * 16) vict_e[r] = tid;
            atomicAdd(&n_vict, 1);
        }
    }
    __syncthreads();
    if (tid < n_miss) {   // miss r against victim r: the cache takes it when it scores higher (no admission past one
                          //  that does not - the misses' scores fall as the victims' rise)
        const int m = miss_e[tid];
        unsigned long long dst = 0ull;
        if (cache && tid < n_vict && tid < kMaxWin * 16 && sc[m] > sc[vict_e[tid]]) {
            const int v = vict_e[tid], sl = fl.slot[v];
            fl.slot[v] = -1;
            fl.slot[m] = sl;
            fl.owner[sl] = m;
            dst = (unsigned long long) (fl.vram + (size_t) sl * fl.blob);
            atomicAdd(&n_adm, 1);
        } else if (!ahead) {   // (a guess the cache does not take: not copied)
            const int k = atomicAdd(&n_stage, 1);
            if (k < fs.n_stage) dst = (unsigned long long) (fs.stage + (size_t) k * fl.blob);
        }
        if (dst != 0ull) {
            const int f = atomicAdd(&n_fetch, 1);
            fs.src[f] = fl.hptr[m];
            fs.dst[f] = dst;
            if (!ahead) fs.eptr[m] = dst;
        } else if (!ahead) {
            fs.eptr[m] = fl.hptr[m];   // (no slot left: the kernels read it where it lies)
            atomicAdd(&n_zc, 1);
        }
    }
    __syncthreads();
    if (!ahead && tid < n_exp && kind[tid] != 1) {
        const int s = fl.slot[tid];
        fs.eptr[tid] = gpu_e[tid] && s >= 0 ? (unsigned long long) (fl.vram + (size_t) s * fl.blob) : 0ull;
    }
    if (tid == 0) {
        *fs.nf = (unsigned) n_fetch;
        if (fs.stats) {
            atomicAdd(&fs.stats[0], (unsigned long long) n_ent);
            atomicAdd(&fs.stats[1], (unsigned long long) n_hit);
            atomicAdd(&fs.stats[2], (unsigned long long) n_fetch);
            atomicAdd(&fs.stats[3], (unsigned long long) n_zc);
            atomicAdd(&fs.stats[4], (unsigned long long) n_lane);
            atomicAdd(&fs.stats[5], (unsigned long long) n_adm);
        }
    }
}
// the listed copies one after another, each by the whole grid in 16-byte words (pinned RAM read over the bus)
__global__ void __launch_bounds__(256) fetch_copy_kernel(const unsigned long long* __restrict__ src,
                                                         const unsigned long long* __restrict__ dst,
                                                         const unsigned* __restrict__ nf, size_t n16) {
    const unsigned n = *nf;
    const size_t step = (size_t) gridDim.x * blockDim.x;
    for (unsigned f = 0; f < n; ++f) {
        const uint4* a = (const uint4*) src[f];
        uint4* b = (uint4*) dst[f];
        for (size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x; i < n16; i += step) b[i] = a[i];
    }
}
void fetch_resolve(const int* ids, int T, int n_used, const FetchLayer& fl, const FetchScratch& fs, int k_gpu,
                   bool cache, float decay, cudaStream_t s, bool ahead) {
    fetch_resolve_kernel<<<1, 1024, 0, s>>>(ids, T, n_used, fl, fs, k_gpu, cache ? 1 : 0, decay, ahead ? 1 : 0);
    check("fetch_resolve");
}
void fetch_copy(const FetchScratch& fs, size_t blob, int blocks, cudaStream_t s) {
    fetch_copy_kernel<<<(unsigned) std::max(1, blocks), 256, 0, s>>>(fs.src, fs.dst, fs.nf, (blob + 15) / 16);
    check("fetch_copy");
}
bool moe_sum(const float* part, int T, int n_used, int n, const float* w, float* out, cudaStream_t s, Q8Out q8) {
    if (T <= 0) return false;
    if (n % 32 != 0) q8 = Q8Out{};
    static const bool moe16 = [] {
        const char* e = std::getenv("HY4_MOE_SUM16");
        if (e != nullptr && *e != '\0') return std::atoi(e) != 0;
        return cdna2_gpu();
    }();
    if (n_used == 16 && moe16) {
        moe_sum_kernel<true><<<dim3((unsigned) ((n + 255) / 256), (unsigned) std::min(T, 65535)), 256, 0, s>>>(
            part, T, n_used, n, w, out, 16, q8);
        check("moe_sum");
        return q8.q != nullptr;
    }
    moe_sum_kernel<false><<<dim3((unsigned) ((n + 255) / 256), (unsigned) std::min(T, 65535)), 256, 0, s>>>(
        part, T, n_used, n, w, out, 16, q8);
    check("moe_sum");
    return q8.q != nullptr;
}
void q8_rows_dup(const float* x, size_t ldx, int rows, int k, int8_t* q2, float* d2, cudaStream_t s) {
    if (rows <= 0) return;
    q8_dup_kernel<<<dim3((unsigned) ((k / 32 + 7) / 8), (unsigned) std::min(rows, 65535)), 256, 0, s>>>(
        x, ldx, rows, k, q2, d2);
    check("q8_rows_dup");
}
void dup_rows_q8(const int8_t* q, const float* d, int rows, int k, int8_t* q2, float* d2, cudaStream_t s) {
    if (rows <= 0) return;
    dup_q8_kernel<<<dim3((unsigned) ((k + 255) / 256), (unsigned) std::min(rows, 65535)), 256, 0, s>>>(
        q, d, rows, k, q2, d2);
    check("dup_rows_q8");
}
void engram_rows(const uint8_t* rows, const float* valid, int T, int cols, int dim, const float* lookup_norm, float eps,
                 float* r, cudaStream_t s, const float* scale, bool bf16) {
    if (T <= 0 || cols <= 0) return;
    const int th = (dim + 31) / 32 * 32;
    const unsigned gy = (unsigned) std::min(T, 65535);
    if (bf16) {
        engram_rows_bf16_kernel<<<dim3((unsigned) cols, gy), th, 0, s>>>(
            (const uint16_t*) rows, valid, T, cols, dim, lookup_norm, eps, r);
    } else {
        engram_rows_kernel<<<dim3((unsigned) cols, gy), th, 0, s>>>(
            rows, valid, T, cols, dim, lookup_norm, eps, r, scale);
    }
    check("engram_rows");
}
void engram_mix(float* x, const float* kv, const float* kv_b, int T, int hc, int E, const float* egate,
                const float* gamma, const float* hc_scale, const float* valid, float eps, cudaStream_t s) {
    if (hc > 0 && hc <= 8)
        engram_mix_fast_kernel<<<dim3((unsigned) T, (unsigned) hc), 256, 0, s>>>(x, kv, kv_b, hc, E, egate, gamma,
                                                                                 hc_scale, valid, eps);
    else
        engram_mix_kernel<<<T, 512, 0, s>>>(x, kv, kv_b, hc, E, egate, gamma, hc_scale, valid, eps);
    check("engram_mix");
}
void engram_mix_bf16(uint16_t* x16, const float* kv, const float* kv_b, int T, int hc, int E, const float* egate,
                     const float* gamma, const float* hc_scale, const float* valid, float eps, cudaStream_t s) {
    if (T <= 0 || hc <= 0 || (E & 3) != 0) return;
    engram_mix_fast_bf16_kernel<<<dim3((unsigned) T, (unsigned) hc), 256, 0, s>>>(x16, kv, kv_b, hc, E, egate, gamma,
                                                                                  hc_scale, valid, eps);
    check("engram_mix_bf16");
}
void ix_pool(const float* ivg, int ring, int g0, int n, int kpool, int dim, const float* ape, const float* w, float eps,
             int n_rot, float base, float* pooled, cudaStream_t s, bool f16) {
    if (n <= 0) return;
    if (f16)
        ix_pool_kernel<__half, __half><<<n, dim, 0, s>>>((const __half*) ivg, ring, g0, kpool, dim, ape, w, eps, n_rot,
                                                         base, (__half*) pooled);
    else
        ix_pool_kernel<float, float><<<n, dim, 0, s>>>(ivg, ring, g0, kpool, dim, ape, w, eps, n_rot, base, pooled);
    check("ix_pool");
}
void ix_pool_dev(const float* ivg, int ring, const int* pos, int T, int kpool, int dim, const float* ape, const float* w,
                 float eps, int n_rot, float base, float* pooled, cudaStream_t s, bool f16) {
    if (T <= 0) return;
    const int max_g = (T + kpool - 1) / kpool + 1;
    if (f16)
        ix_pool_dev_kernel<__half, __half><<<max_g, dim, 0, s>>>((const __half*) ivg, ring, pos, T, kpool, dim, ape, w,
                                                                 eps, n_rot, base, (__half*) pooled);
    else
        ix_pool_dev_kernel<float, float><<<max_g, dim, 0, s>>>(ivg, ring, pos, T, kpool, dim, ape, w, eps, n_rot, base,
                                                               pooled);
    check("ix_pool_dev");
}
void ix_pool_dev_batch(const BatchPtrs& ivgs, int ring, const int* pos, int T, int kpool, int dim, const float* ape,
                       const float* w, float eps, int n_rot, float base, const BatchPtrs& pooleds, cudaStream_t s,
                       bool f16) {
    if (T <= 0 || kpool > 8 || dim > 1024) return;
    if (f16)
        ix_pool_dev_batch_kernel<__half, __half><<<dim3(1u, (unsigned) T), dim, 0, s>>>(
            ivgs, ring, pos, kpool, dim, ape, w, eps, n_rot, base, pooleds);
    else
        ix_pool_dev_batch_kernel<float, float><<<dim3(1u, (unsigned) T), dim, 0, s>>>(
            ivgs, ring, pos, kpool, dim, ape, w, eps, n_rot, base, pooleds);
    check("ix_pool_dev_batch");
}
void kv_copy_rows(const uint8_t* cache, uint8_t* dst, const int* pos, int T, size_t rb, cudaStream_t s) {
    if (T <= 0 || rb == 0) return;
    kv_copy_rows_kernel<<<(unsigned) T, 256, 0, s>>>(cache, dst, pos, rb);
    check("kv_copy_rows");
}
void ix_score(const float* q, const float* wt, int T, int heads, int dim, const float* pooled, const int* pos, int kpool,
              int n_pool, float* score, size_t ld, cudaStream_t s, bool f16, int top) {
    if (n_pool == 0 || T <= 0) return;
    if (dim % 8 || heads > 16) {
        std::fprintf(stderr, "maya-hy4 ix_score: %d heads of %d (16 at most, a multiple of 8)\n", heads, dim);
        g_err.fetch_add(1);
        return;
    }
    const unsigned gx_dyn = 32u;
    if (heads == 16 && dim == 128) {
        if (T >= 4) {
            constexpr int TB = 4, GP = 256 / TB;
            const dim3 grid(n_pool < 0 ? gx_dyn : (unsigned) ((n_pool + GP - 1) / GP),
                            (unsigned) std::min((T + TB - 1) / TB, 65535));
            if (f16) ix_score_tiled_kernel<__half, TB><<<grid, 256, 0, s>>>(q, wt, T, (const __half*) pooled, pos, kpool, n_pool, score, ld, top);
            else ix_score_tiled_kernel<float, TB><<<grid, 256, 0, s>>>(q, wt, T, pooled, pos, kpool, n_pool, score, ld, top);
        } else if (T >= 2) {
            constexpr int TB = 2, GP = 256 / TB;
            const dim3 grid(n_pool < 0 ? gx_dyn : (unsigned) ((n_pool + GP - 1) / GP),
                            (unsigned) std::min((T + TB - 1) / TB, 65535));
            if (f16) ix_score_tiled_kernel<__half, TB><<<grid, 256, 0, s>>>(q, wt, T, (const __half*) pooled, pos, kpool, n_pool, score, ld, top);
            else ix_score_tiled_kernel<float, TB><<<grid, 256, 0, s>>>(q, wt, T, pooled, pos, kpool, n_pool, score, ld, top);
        } else {
            constexpr int TB = 1, GP = 256 / TB;
            const dim3 grid(n_pool < 0 ? gx_dyn : (unsigned) ((n_pool + GP - 1) / GP), 1);
            if (f16) ix_score_tiled_kernel<__half, TB><<<grid, 256, 0, s>>>(q, wt, T, (const __half*) pooled, pos, kpool, n_pool, score, ld, top);
            else ix_score_tiled_kernel<float, TB><<<grid, 256, 0, s>>>(q, wt, T, pooled, pos, kpool, n_pool, score, ld, top);
        }
        check("ix_score");
        return;
    }
    const size_t sh = (size_t) (heads * dim + heads) * sizeof(float);
    const dim3 grid(n_pool < 0 ? gx_dyn : (unsigned) ((n_pool + 255) / 256), (unsigned) std::min(T, 65535));
    if (f16)
        ix_score_kernel<__half><<<grid, 256, sh, s>>>(q, wt, T, heads, dim, (const __half*) pooled, pos, kpool, n_pool,
                                                      score, ld);
    else
        ix_score_kernel<float><<<grid, 256, sh, s>>>(q, wt, T, heads, dim, pooled, pos, kpool, n_pool, score, ld);
    check("ix_score");
}
bool ix_score_wmma(const float* q, const float* wt, int T, int heads, int dim, const float* pooled, const int* pos,
                   int kpool, int n_pool, float* score, size_t ld, cudaStream_t s, bool f16) {
#if !defined(MAYA_RDNA_WMMA)
    (void) q, (void) wt, (void) T, (void) heads, (void) dim, (void) pooled, (void) pos, (void) kpool, (void) n_pool;
    (void) score, (void) ld, (void) s, (void) f16;
    return false;   // (the indexer's scores stay ix_score's kernel on wave64 for now)
#else
    // (HY4_IX_WMMA=0: ix_score's own kernel; the device as attention_wmma's)
    static const bool off = std::getenv("HY4_IX_WMMA") != nullptr && std::atoi(std::getenv("HY4_IX_WMMA")) == 0;
    if (off || T <= 0 || heads != 16 || dim != 128 || !attn_wmma_on()) return false;
    if (n_pool <= 0) return true;
    const dim3 grid((unsigned) ((n_pool + kIxPB - 1) / kIxPB), (unsigned) ((T + 7) / 8));
    if (f16)
        ix_score_wmma_kernel<__half><<<grid, 256, 0, s>>>(q, wt, T, (const __half*) pooled, pos, kpool, n_pool, score, ld);
    else
        ix_score_wmma_kernel<float><<<grid, 256, 0, s>>>(q, wt, T, pooled, pos, kpool, n_pool, score, ld);
    check("ix_score_wmma");
    return true;
#endif
}
void ix_reduce(const float* S, size_t ldS, const float* wt, int T, int heads, const int* pos, int kpool, int g0, int n,
               float* score, size_t ld, cudaStream_t s) {
    if (n <= 0 || T <= 0) return;
    ix_reduce_kernel<<<dim3((unsigned) ((n + 255) / 256), (unsigned) std::min(T, 65535)), 256, 0, s>>>(
        S, ldS, wt, T, heads, pos, kpool, g0, n, score, ld);
    check("ix_reduce");
}
void ix_select(const float* score, size_t ld, int T, const int* pos, int kpool, int top, int* keys, int ldk, int* nk,
               cudaStream_t s) {
    static const bool ixf = [] {
        const char* e = std::getenv("HY4_IXSEL_FAST");
        if (e != nullptr && *e != '\0') return std::atoi(e) != 0;
        return cdna2_gpu();   // default on on gfx90a: kernel A/B -63% on ix_select (bit-exact)
    }();
    if (ixf) ix_select_kernel<true><<<T, 1024, 0, s>>>(score, ld, pos, kpool, top, keys, ldk, nk);
    else ix_select_kernel<false><<<T, 1024, 0, s>>>(score, ld, pos, kpool, top, keys, ldk, nk);
    check("ix_select");
}
void ix_pack(const int* keys, int ldk, int T, const int* pos, int kpool, int top, uint16_t* wire, int ldw,
             cudaStream_t s) {
    if (T <= 0) return;
    ix_pack_kernel<<<T, 256, 0, s>>>(keys, ldk, pos, kpool, top, wire, ldw);
    check("ix_pack");
}
void ix_unpack(const uint16_t* wire, int ldw, int T, const int* pos, int kpool, int top, int* keys, int ldk, int* nk,
               cudaStream_t s) {
    if (T <= 0) return;
    ix_unpack_kernel<<<T, 256, (size_t) (top + 7) / 8 * 16, s>>>(wire, ldw, pos, kpool, top, keys, ldk, nk);
    check("ix_unpack");
}
void ix_unpack_p2p(const uint16_t* const* peer_wires, int n_peers, int csb, int ksub, int ldw, int T, const int* pos,
                   int kpool, int top, int* keys, int ldk, int* nk, cudaStream_t s) {
    if (T <= 0 || n_peers <= 0 || n_peers > 16) return;
    IxP2PPtrs pt{};
    for (int i = 0; i < n_peers; ++i) pt.p[i] = peer_wires[i];
    ix_unpack_p2p_kernel<<<T, 256, (size_t) (top + 7) / 8 * 16, s>>>(pt, n_peers, csb, ksub, ldw, pos, kpool, top, keys,
                                                                     ldk, nk);
    check("ix_unpack_p2p");
}
void pos_plus1(const int* pos, int T, int* out, cudaStream_t s) {
    if (T <= 0) return;
    pos_plus1_kernel<<<1, 32, 0, s>>>(pos, T, out);
    check("pos_plus1");
}
void dfly_expand_keys(const int* snap, const int* snap_nk, int n_layers, int W, int row, int maxk, int pos, int T,
                      int* keys, int ldk, int* nk, cudaStream_t s, const int* ctl, int ix_all_max) {
    if (n_layers <= 0 || T <= 0) return;
    dfly_expand_keys_kernel<<<n_layers, 256, (size_t) maxk * sizeof(int), s>>>(snap, snap_nk, W, row, maxk, pos, T,
                                                                               keys, ldk, nk, ctl, ix_all_max);
    check("dfly_expand_keys");
}
void dfly_conf_prob(const float* h, int E, const float* lc, int R, const float* w, const float* b, float* out,
                    cudaStream_t s, const float* top, int* out_id, float* out_conf) {
    dfly_conf_prob_kernel<<<1, 256, 0, s>>>(h, E, lc, R, w, b, out, top, out_id, out_conf);
    check("dfly_conf_prob");
}
void dfly_embed_from_dev(const uint8_t* tok_d, int tok_type, size_t tok_ld, const int* id_ptr, int E, int n_vocab,
                         float* out, cudaStream_t s) {
    dfly_embed_from_dev_kernel<<<1, 256, 0, s>>>(tok_d, tok_type, tok_ld, id_ptr, E, n_vocab, out);
    check("dfly_embed_from_dev");
}
void dfly_prep_block(const int* ctl, const uint8_t* tok_d, int tok_type, size_t tok_ld, int mask_id, int E, int T,
                     int n_vocab, const float* hring, float* x, float* e0, float* hl_out, int* pos_out, cudaStream_t s) {
    if (T <= 0) return;
    dfly_prep_block_kernel<<<T, 256, 0, s>>>(ctl, tok_d, tok_type, tok_ld, mask_id, E, T, n_vocab, hring, x, e0, hl_out,
                                             pos_out);
    check("dfly_prep_block");
}
void dfly_record_slot(const float* top, int* out_id, float* out_conf, cudaStream_t s) {
    dfly_record_slot_kernel<<<1, 32, 0, s>>>(top, out_id, out_conf);
    check("dfly_record_slot");
}
void add_argmax(const float* a, const float* b, int n, float* ws_val, int* ws_idx, int* out_id, cudaStream_t s) {
    if (n <= 0) return;
    const int nb = std::max(1, std::min(64, (n + 2047) / 2048));
    add_argmax_p1_kernel<<<nb, 256, 0, s>>>(a, b, n, ws_val, ws_idx);
    add_argmax_p2_kernel<<<1, 256, 0, s>>>(ws_val, ws_idx, nb, out_id);
    check("add_argmax");
}
void dfly_lc_prep_q8(const float* hrow, const float* hnorm, const float* e0, const uint8_t* tok_d, int tok_type,
                     size_t tok_ld, const int* id_ptr, int n_vocab, const float* enorm, int E, float eps,
                     int8_t* xq, float* xd, cudaStream_t s) {
    dfly_lc_prep_q8_kernel<<<2, 256, 0, s>>>(hrow, hnorm, e0, tok_d, tok_type, tok_ld, id_ptr, n_vocab, enorm, E, eps,
                                             xq, xd);
    check("dfly_lc_prep_q8");
}
void dfly_lc_enorm_q8(const float* e0, const uint8_t* tok_d, int tok_type, size_t tok_ld, const int* id_ptr,
                      int n_vocab, const float* enorm, int E, float eps, int8_t* xq, float* xd, cudaStream_t s) {
    dfly_lc_enorm_q8_kernel<<<1, 512, 0, s>>>(e0, tok_d, tok_type, tok_ld, id_ptr, n_vocab, enorm, E, eps, xq, xd);
    check("dfly_lc_enorm_q8");
}
bool dfly_post_add_norm_q8(float* x, const float* y, int T, int E, const float* w_post, const float* w_next, float eps,
                           float* out, cudaStream_t s, Q8Out q8) {
    if (T <= 0) return false;
    if (E % 32 != 0) q8 = Q8Out{};
    dfly_post_add_norm_q8_kernel<<<(unsigned) T, 256, 0, s>>>(x, y, E, w_post, w_next, eps, out, q8);
    check("dfly_post_add_norm_q8");
    return q8.q != nullptr;
}
bool dfly_add_norm_q8(float* x, const float* y, int T, int E, const float* w_next, float eps, float* out,
                      cudaStream_t s, Q8Out q8) {
    if (T <= 0) return false;
    if (E % 32 != 0) q8 = Q8Out{};
    dfly_add_norm_q8_kernel<<<(unsigned) T, 256, 0, s>>>(x, y, E, w_next, eps, out, q8);
    check("dfly_add_norm_q8");
    return q8.q != nullptr;
}
bool dfly_add_swiglu_q8(const float* cg, const float* cgh, int ci, float* h, cudaStream_t s, Q8Out q8) {
    if (ci <= 0) return false;
    if (ci % 32 != 0) q8 = Q8Out{};
    dfly_add_swiglu_q8_kernel<<<(unsigned) ((ci + 255) / 256), 256, 0, s>>>(cg, cgh, ci, h, q8);
    check("dfly_add_swiglu_q8");
    return q8.q != nullptr;
}
double probe_compute() {
    int dev = 0, sms = 0;
    if (cudaGetDevice(&dev) != cudaSuccess ||
        cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess || sms <= 0) {
        (void) cudaGetLastError();
        return 1.0;
    }
    int *a = nullptr, *b = nullptr, *o = nullptr;
    if (cudaMalloc(&a, 16384) != cudaSuccess || cudaMalloc(&b, 16384) != cudaSuccess || cudaMalloc(&o, 4) != cudaSuccess) {
        (void) cudaGetLastError();
        if (a) cudaFree(a);
        if (b) cudaFree(b);
        if (o) cudaFree(o);
        return 1.0;
    }
    (void) cudaMemset(a, 0x13, 16384);
    (void) cudaMemset(b, 0x27, 16384);
    const int blocks = sms * 4;
    // Sustained compute probe (~100-140ms across GPUs in parallel) to reflect true thermal/boost clocks
    constexpr int kIters = 16000, kWarm = 16, kReps = 48;
    for (int r = 0; r < kWarm; ++r) probe_compute_kernel<<<blocks, 256>>>(a, b, o, kIters);
    (void) cudaDeviceSynchronize();
    cudaEvent_t e0 = nullptr, e1 = nullptr;
    double res = 1.0;
    if (cudaEventCreate(&e0) == cudaSuccess && cudaEventCreate(&e1) == cudaSuccess) {
        (void) cudaEventRecord(e0);
        for (int r = 0; r < kReps; ++r) probe_compute_kernel<<<blocks, 256>>>(a, b, o, kIters);
        (void) cudaEventRecord(e1);
        float ms = 0.0f;
        if (cudaEventSynchronize(e1) == cudaSuccess && cudaEventElapsedTime(&ms, e0, e1) == cudaSuccess && ms > 1e-4f)
            res = (double) blocks * 256.0 * (double) kIters * 4.0 * (double) kReps / ((double) ms * 1e9);
    }
    if (e0) cudaEventDestroy(e0);
    if (e1) cudaEventDestroy(e1);
    cudaFree(a);
    cudaFree(b);
    cudaFree(o);
    return res > 0.0 ? res : 1.0;
}
void dfly_cout_argmax_q40(const uint8_t* w, size_t ld, int R, int n_vocab, const float* lc_low,
                          const float* row_logits, float* ws_val, int* ws_idx, int* out_id, cudaStream_t s) {
    constexpr int nb = 256;
    if (R <= 128)
        dfly_cout_argmax_q40_kernel<4><<<nb, 256, 0, s>>>(w, ld, R, n_vocab, lc_low, row_logits, ws_val, ws_idx);
    else
        dfly_cout_argmax_q40_kernel<8><<<nb, 256, 0, s>>>(w, ld, R, n_vocab, lc_low, row_logits, ws_val, ws_idx);
    add_argmax_p2_kernel<<<1, 256, 0, s>>>(ws_val, ws_idx, nb, out_id);
    check("dfly_cout_argmax_q40");
}
void dfly_cout_argmax_q80(const uint8_t* w, size_t ld, int R, int n_vocab, const float* lc_low,
                          const float* row_logits, float* ws_val, int* ws_idx, int* out_id, cudaStream_t s) {
    constexpr int nb = 256;
    if (R <= 128)
        dfly_cout_argmax_q80_kernel<4><<<nb, 256, 0, s>>>(w, ld, R, n_vocab, lc_low, row_logits, ws_val, ws_idx);
    else
        dfly_cout_argmax_q80_kernel<8><<<nb, 256, 0, s>>>(w, ld, R, n_vocab, lc_low, row_logits, ws_val, ws_idx);
    add_argmax_p2_kernel<<<1, 256, 0, s>>>(ws_val, ws_idx, nb, out_id);
    check("dfly_cout_argmax_q80");
}
void attn_softmax(const float* S, size_t ldS, int T, int H, int nkr, int k0, const int* pos, int window,
                  const float* mask, size_t ldm, float scale, const float* sinks, uint16_t* P, size_t ldP,
                  cudaStream_t s, int nv) {
    if (T <= 0) return;
    if (nv < 0) nv = nkr;
    static const bool warp_off = (std::getenv("HY4_SOFTMAX_WARP") && std::atoi(std::getenv("HY4_SOFTMAX_WARP")) == 0);
    static const bool blk_reg = [] {
        const char* e = std::getenv("HY4_SOFTMAX_BLK_REG");
        if (e != nullptr && *e != '\0') return std::atoi(e) != 0;
        return cdna2_gpu();   // CDNA2 (MI210): single-pass register-cached softmax is ~2.5% faster on 8K prompts
    }();
    const int R = T * H;
    const dim3 gw((unsigned) ((R + 7) / 8));
#define SW_(N) attn_softmax_warp_kernel<N><<<gw, 256, 0, s>>>(S, ldS, R, H, nkr, k0, pos, window, mask, ldm, scale, sinks, \
                                                             (__half*) P, ldP, nv)
    if (!warp_off && nkr <= 32 * 8) SW_(8);
    else if (!warp_off && nkr <= 32 * 20) SW_(20);
    else if (!warp_off && nkr <= 32 * 32) SW_(32);
    else if (blk_reg && nkr <= 8192)
        attn_softmax_reg_kernel<<<R, 256, 0, s>>>(S, ldS, H, nkr, k0, pos, window, mask, ldm, scale, sinks, (__half*) P,
                                                 ldP, nv);
    else
        attn_softmax_kernel<<<R, 256, 0, s>>>(S, ldS, H, nkr, k0, pos, window, mask, ldm, scale, sinks, (__half*) P,
                                             ldP, nv);
#undef SW_
    check("attn_softmax");
}
__device__ __forceinline__ uint16_t f2_to_fp8x2_s(float a, float b) {
#if !defined(MAYA_USE_HIP) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    uint16_t out;
    asm volatile("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(out) : "f"(a), "f"(b));
    return out;
#else
    (void) a, (void) b;
    return 0;
#endif
}
__device__ __forceinline__ uint8_t f1_to_fp8_s(float a) {
    return (uint8_t) (f2_to_fp8x2_s(a, 0.0f) & 0xffu);
}
// FP16 pre-scaled scores softmax (half DRAM traffic vs FP32 attn_softmax; OUT_FP8 writes scaled FP8 E4M3 P8!)
template <bool OUT_FP8>
__global__ void __launch_bounds__(256)
attn_softmax_f16_kernel(const __half* __restrict__ S, size_t ldS, int H, int nkr, int k0, const int* __restrict__ pos,
                        int window, const float* __restrict__ mask, size_t ldm, const float* __restrict__ sinks,
                        void* __restrict__ P_raw, size_t ldP, int nv, float p_prescale) {
    __shared__ float sh[32];
    const int r = blockIdx.x, t = r / H, h = r % H;
    const int p = pos[t];
    const __half* sr = S + (size_t) r * ldS;
    const int lo = window > 0 ? max(0, p - window + 1) : 0;
    auto seen = [&](int j) {
        if (j >= nv) return false;
        if (window < 0) return mask[(size_t) t * ldm + j] == 0.0f;
        const int q = k0 + j;
        if (q > p || q < lo) return false;
        return window > 0 || mask[(size_t) t * ldm + j] == 0.0f;
    };
    float m = sinks ? sinks[h] : -INFINITY;
    for (int j = threadIdx.x; j < nkr; j += blockDim.x)
        if (seen(j)) m = fmaxf(m, __half2float(sr[j]));
    m = warp_max(m);
    if ((threadIdx.x & 31) == 0) sh[threadIdx.x >> 5] = m;
    __syncthreads();
    if (threadIdx.x < 32) {
        float v = threadIdx.x < (blockDim.x >> 5) ? sh[threadIdx.x] : -INFINITY;
        v = warp_max(v);
        if (threadIdx.x == 0) sh[0] = v;
    }
    __syncthreads();
    m = sh[0];
    __syncthreads();
    float sum = 0.0f;
    for (int j = threadIdx.x; j < nkr; j += blockDim.x)
        if (seen(j)) sum += expf(__half2float(sr[j]) - m);
    sum = block_sum(sum) + (sinks ? expf(sinks[h] - m) : 0.0f);
    const float inv = sum > 0.0f ? (OUT_FP8 ? (p_prescale / sum) : (1.0f / sum)) : 0.0f;
    if constexpr (OUT_FP8) {
        uint8_t* pr = (uint8_t*) P_raw + (size_t) r * ldP;
        for (int j = threadIdx.x; j < nkr; j += blockDim.x)
            pr[j] = f1_to_fp8_s(seen(j) ? expf(__half2float(sr[j]) - m) * inv : 0.0f);
    } else {
        __half* pr = (__half*) P_raw + (size_t) r * ldP;
        for (int j = threadIdx.x; j < nkr; j += blockDim.x)
            pr[j] = __float2half_rn(seen(j) ? expf(__half2float(sr[j]) - m) * inv : 0.0f);
    }
}
template <int N, bool OUT_FP8>
__global__ void __launch_bounds__(256)
attn_softmax_f16_warp_kernel(const __half* __restrict__ S, size_t ldS, int R, int H, int nkr, int k0,
                             const int* __restrict__ pos, int window, const float* __restrict__ mask, size_t ldm,
                             const float* __restrict__ sinks, void* __restrict__ P_raw, size_t ldP, int nv,
                             float p_prescale) {
    const int r = blockIdx.x * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (r >= R) return;
    const int t = r / H, h = r % H;
    const int p = pos[t];
    const __half* sr = S + (size_t) r * ldS;
    const int lo = window > 0 ? max(0, p - window + 1) : 0;
    float v[N];
    float m = sinks ? sinks[h] : -INFINITY;
#pragma unroll
    for (int i = 0; i < N; ++i) {
        const int j = lane + 32 * i;
        bool ok = j < nv;
        if (ok) {
            if (window < 0) ok = mask[(size_t) t * ldm + j] == 0.0f;
            else {
                const int q = k0 + j;
                ok = q <= p && q >= lo && (window > 0 || mask[(size_t) t * ldm + j] == 0.0f);
            }
        }
        v[i] = ok ? __half2float(sr[j]) : -INFINITY;
        m = fmaxf(m, v[i]);
    }
    m = warp_max(m);
    float sum = 0.0f;
#pragma unroll
    for (int i = 0; i < N; ++i) {
        v[i] = v[i] == -INFINITY ? 0.0f : expf(v[i] - m);
        sum += v[i];
    }
    sum = warp_sum(sum) + (sinks ? expf(sinks[h] - m) : 0.0f);
    const float inv = sum > 0.0f ? (OUT_FP8 ? (p_prescale / sum) : (1.0f / sum)) : 0.0f;
    if constexpr (OUT_FP8) {
        uint8_t* pr = (uint8_t*) P_raw + (size_t) r * ldP;
#pragma unroll
        for (int i = 0; i < N; ++i) {
            const int j = lane + 32 * i;
            if (j < nkr) pr[j] = f1_to_fp8_s(v[i] * inv);
        }
    } else {
        __half* pr = (__half*) P_raw + (size_t) r * ldP;
#pragma unroll
        for (int i = 0; i < N; ++i) {
            const int j = lane + 32 * i;
            if (j < nkr) pr[j] = __float2half_rn(v[i] * inv);
        }
    }
}
// Vectorized 2-pass online FP16 softmax for wide rows (nkr > 1024): cuts DRAM reads 3->2 passes, vectorizes half2x2,
// and specializes masked vs unmasked (causal/SWA) paths with fast __expf!
template <bool HAS_MASK, bool OUT_FP8>
__global__ void __launch_bounds__(256)
attn_softmax_f16_wide_kernel(const __half* __restrict__ S, size_t ldS, int H, int nkr, int k0,
                             const int* __restrict__ pos, int window, const float* __restrict__ mask, size_t ldm,
                             const float* __restrict__ sinks, void* __restrict__ P_raw, size_t ldP, int nv,
                             float p_prescale) {
    __shared__ float sm_m[8], sm_s[8];
    const int r = blockIdx.x, t = r / H, h = r % H;
    const int tid = threadIdx.x, wp = tid >> 5, lane = tid & 31;
    const int p = pos[t];
    const __half* sr = S + (size_t) r * ldS;
    const float* mr = HAS_MASK ? (mask + (size_t) t * ldm) : nullptr;
    const int lo = window > 0 ? max(0, p - window + 1) : 0;
    // Valid index bounds when unmasked: q = k0 + j in [lo, p] and j < nv
    const int j_lo = (window >= 0) ? max(0, lo - k0) : 0;
    const int j_hi = (window >= 0) ? min(nv, p - k0 + 1) : nv;

    // Pass 1: online (m, sum) in a single vectorized sweep (4 halfs/iter)!
    float lm = -INFINITY, ls = 0.0f;
    const int j4_start = j_lo & ~3;
    const int j4_end = (j_hi + 3) & ~3;
    for (int j = j4_start + tid * 4; j < j4_end; j += blockDim.x * 4) {
        if (j + 4 <= nkr) {
            const uint2 raw = *(const uint2*) (sr + j);
            const __half2 h0 = *(const __half2*) &raw.x, h1 = *(const __half2*) &raw.y;
            float vals[4] = {__low2float(h0), __high2float(h0), __low2float(h1), __high2float(h1)};
            float4 mv = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if constexpr (HAS_MASK) mv = *(const float4*) (mr + j);
            const float m_arr[4] = {HAS_MASK ? mv.x : 0.0f, HAS_MASK ? mv.y : 0.0f, HAS_MASK ? mv.z : 0.0f,
                                    HAS_MASK ? mv.w : 0.0f};
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                const int jj = j + c;
                const bool ok = (jj >= j_lo && jj < j_hi) && (!HAS_MASK || m_arr[c] == 0.0f);
                if (ok) {
                    const float v = vals[c];
                    if (v > lm) {
                        ls = ls * __expf(lm - v) + 1.0f;
                        lm = v;
                    } else {
                        ls += __expf(v - lm);
                    }
                }
            }
        } else {
            for (int jj = j; jj < j_hi; ++jj) {
                if (jj >= j_lo && (!HAS_MASK || mr[jj] == 0.0f)) {
                    const float v = __half2float(sr[jj]);
                    if (v > lm) {
                        ls = ls * __expf(lm - v) + 1.0f;
                        lm = v;
                    } else {
                        ls += __expf(v - lm);
                    }
                }
            }
        }
    }
    // Warp online reduction of (lm, ls)
#pragma unroll
    for (int o = 16; o >= 1; o >>= 1) {
        const float om = __shfl_xor_sync(0xffffffffu, lm, o);
        const float os = __shfl_xor_sync(0xffffffffu, ls, o);
        const float nm = fmaxf(lm, om);
        if (nm > -INFINITY) ls = ls * __expf(lm - nm) + os * __expf(om - nm);
        lm = nm;
    }
    if (lane == 0) {
        sm_m[wp] = lm;
        sm_s[wp] = ls;
    }
    __syncthreads();
    if (tid == 0) {
        float bm = sinks ? sinks[h] : -INFINITY;
        float bs = sinks ? 1.0f : 0.0f;
#pragma unroll
        for (int w = 0; w < 8; ++w) {
            const float wm = sm_m[w], ws = sm_s[w];
            if (wm > -INFINITY) {
                const float nm = fmaxf(bm, wm);
                bs = (bm > -INFINITY ? bs * __expf(bm - nm) : 0.0f) + ws * __expf(wm - nm);
                bm = nm;
            }
        }
        sm_m[0] = bm;
        sm_s[0] = bs > 0.0f ? (OUT_FP8 ? (p_prescale / bs) : (1.0f / bs)) : 0.0f;
    }
    __syncthreads();
    const float m = sm_m[0], inv = sm_s[0];

    // Pass 2: vectorized 4-element write to P (FP16 uint2 or FP8 uint32_t = HALF DRAM traffic!)
    for (int j = tid * 4; j < nkr; j += blockDim.x * 4) {
        if (j + 4 <= nkr) {
            if (j + 4 <= j_lo || j >= j_hi) {
                if constexpr (OUT_FP8) *(uint32_t*) ((uint8_t*) P_raw + (size_t) r * ldP + j) = 0u;
                else *(uint2*) ((__half*) P_raw + (size_t) r * ldP + j) = make_uint2(0u, 0u);
                continue;
            }
            const uint2 raw = *(const uint2*) (sr + j);
            const __half2 h0 = *(const __half2*) &raw.x, h1 = *(const __half2*) &raw.y;
            float vals[4] = {__low2float(h0), __high2float(h0), __low2float(h1), __high2float(h1)};
            float4 mv = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if constexpr (HAS_MASK) mv = *(const float4*) (mr + j);
            const float m_arr[4] = {HAS_MASK ? mv.x : 0.0f, HAS_MASK ? mv.y : 0.0f, HAS_MASK ? mv.z : 0.0f,
                                    HAS_MASK ? mv.w : 0.0f};
            float out4[4];
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                const int jj = j + c;
                const bool ok = (jj >= j_lo && jj < j_hi) && (!HAS_MASK || m_arr[c] == 0.0f);
                out4[c] = ok ? (__expf(vals[c] - m) * inv) : 0.0f;
            }
            if constexpr (OUT_FP8) {
                const uint16_t p0 = f2_to_fp8x2_s(out4[0], out4[1]);
                const uint16_t p1 = f2_to_fp8x2_s(out4[2], out4[3]);
                *(uint32_t*) ((uint8_t*) P_raw + (size_t) r * ldP + j) = (uint32_t) p0 | ((uint32_t) p1 << 16);
            } else {
                const __half2 o0 = __floats2half2_rn(out4[0], out4[1]);
                const __half2 o1 = __floats2half2_rn(out4[2], out4[3]);
                uint2 o;
                o.x = *(const uint32_t*) &o0;
                o.y = *(const uint32_t*) &o1;
                *(uint2*) ((__half*) P_raw + (size_t) r * ldP + j) = o;
            }
        } else {
            for (int jj = j; jj < nkr; ++jj) {
                const bool ok = (jj >= j_lo && jj < j_hi) && (!HAS_MASK || mr[jj] == 0.0f);
                const float ov = ok ? (__expf(__half2float(sr[jj]) - m) * inv) : 0.0f;
                if constexpr (OUT_FP8) ((uint8_t*) P_raw + (size_t) r * ldP)[jj] = f1_to_fp8_s(ov);
                else ((__half*) P_raw + (size_t) r * ldP)[jj] = __float2half_rn(ov);
            }
        }
    }
}
void attn_softmax_f16(const uint16_t* S16, size_t ldS, int T, int H, int nkr, int k0, const int* pos, int window,
                      const float* mask, size_t ldm, const float* sinks, uint16_t* P, size_t ldP, cudaStream_t s,
                      int nv) {
    if (T <= 0) return;
    if (nv < 0) nv = nkr;
    const int R = T * H;
    const dim3 gw((unsigned) ((R + 7) / 8));
#define SW16_(N) attn_softmax_f16_warp_kernel<N, false><<<gw, 256, 0, s>>>((const __half*) S16, ldS, R, H, nkr, k0, pos, \
                                                                           window, mask, ldm, sinks, P, ldP, nv, 1.0f)
    if (nkr <= 32 * 8) SW16_(8);
    else if (nkr <= 32 * 20) SW16_(20);
    else if (nkr <= 32 * 32) SW16_(32);
    else if ((ldS & 3) == 0 && (ldP & 3) == 0 && (window > 0 || (mask != nullptr && (ldm & 3) == 0))) {
        if (window > 0)
            attn_softmax_f16_wide_kernel<false, false><<<R, 256, 0, s>>>((const __half*) S16, ldS, H, nkr, k0, pos,
                                                                         window, mask, ldm, sinks, P, ldP, nv, 1.0f);
        else
            attn_softmax_f16_wide_kernel<true, false><<<R, 256, 0, s>>>((const __half*) S16, ldS, H, nkr, k0, pos,
                                                                        window, mask, ldm, sinks, P, ldP, nv, 1.0f);
    } else
        attn_softmax_f16_kernel<false><<<R, 256, 0, s>>>((const __half*) S16, ldS, H, nkr, k0, pos, window, mask, ldm,
                                                         sinks, P, ldP, nv, 1.0f);
#undef SW16_
    check("attn_softmax_f16");
}
void attn_softmax_f16_to_fp8(const uint16_t* S16, size_t ldS, int T, int H, int nkr, int k0, const int* pos,
                             int window, const float* mask, size_t ldm, const float* sinks, uint8_t* P8, size_t ldP,
                             float p_prescale, cudaStream_t s, int nv) {
    if (T <= 0) return;
    if (nv < 0) nv = nkr;
    const int R = T * H;
    const dim3 gw((unsigned) ((R + 7) / 8));
#define SW8_(N) attn_softmax_f16_warp_kernel<N, true><<<gw, 256, 0, s>>>((const __half*) S16, ldS, R, H, nkr, k0, pos, \
                                                                         window, mask, ldm, sinks, P8, ldP, nv, p_prescale)
    if (nkr <= 32 * 8) SW8_(8);
    else if (nkr <= 32 * 20) SW8_(20);
    else if (nkr <= 32 * 32) SW8_(32);
    else if ((ldS & 3) == 0 && (ldP & 3) == 0 && (window > 0 || (mask != nullptr && (ldm & 3) == 0))) {
        if (window > 0)
            attn_softmax_f16_wide_kernel<false, true><<<R, 256, 0, s>>>((const __half*) S16, ldS, H, nkr, k0, pos,
                                                                        window, mask, ldm, sinks, P8, ldP, nv, p_prescale);
        else
            attn_softmax_f16_wide_kernel<true, true><<<R, 256, 0, s>>>((const __half*) S16, ldS, H, nkr, k0, pos,
                                                                       window, mask, ldm, sinks, P8, ldP, nv, p_prescale);
    } else
        attn_softmax_f16_kernel<true><<<R, 256, 0, s>>>((const __half*) S16, ldS, H, nkr, k0, pos, window, mask, ldm,
                                                        sinks, P8, ldP, nv, p_prescale);
#undef SW8_
    check("attn_softmax_f16_to_fp8");
}
void dsa_mask(const int* keys, int ldk, const int* nk, int T, int k0, int nkr, float* mask, size_t ldm, cudaStream_t s) {
    if (T <= 0) return;
    dsa_mask_kernel<<<T, 256, 0, s>>>(keys, ldk, nk, k0, nkr, mask, ldm);
    check("dsa_mask");
}
// 4-bit: default fmt=1 keeps every existing caller on the byte-identical Q8 kernel.  fmt=2/3 take
// the 4-bit dequant path (one block per row); the destination is always F16 rows of kv_lora+n_rot.
void kv_deq(const uint16_t* cache, int ring, int kv_lora, int n_rot, int k0, int n, uint16_t* dst, cudaStream_t s,
            const int* list, int kpool, int kend, const KvHost& hs, int fmt) {
    if (fmt < 1 || fmt > 3 || (fmt >= 2 && (kv_lora != 512 || n_rot != 64))) {
        std::fprintf(stderr, "maya-hy4 kv_deq: unsupported row format %d for %d + %d values\n", fmt, kv_lora, n_rot);
        g_err.fetch_add(1);
        return;
    }
    const size_t total = (size_t) n * ((kv_lora + n_rot) / 2);
    if (total == 0) return;
    if (fmt == 2 || fmt == 3) {
        const bool fast = kv4_fast_on() && kv_lora == 512 && n_rot == 64;
        if (fmt == 2) {
            if (fast)
                kv_deq_4bit_fast_kernel<2><<<(unsigned) ((n + 7) / 8), 256, 0, s>>>(
                    (const uint8_t*) cache, ring, kv_lora, n_rot, (int) kv_row_bytes(2, kv_lora, n_rot), k0, n,
                    (__half2*) dst, list, kpool, kend, hs.tag, (const uint8_t*) hs.rows, hs.hidx);
            else
                kv_deq_4bit_kernel<2><<<(unsigned) n, 256, 0, s>>>(
                    (const uint8_t*) cache, ring, kv_lora, n_rot, (int) kv_row_bytes(2, kv_lora, n_rot), k0, n,
                    (__half2*) dst, list, kpool, kend, hs.tag, (const uint8_t*) hs.rows, hs.hidx);
        } else {
            if (fast)
                kv_deq_4bit_fast_kernel<3><<<(unsigned) ((n + 7) / 8), 256, 0, s>>>(
                    (const uint8_t*) cache, ring, kv_lora, n_rot, (int) kv_row_bytes(3, kv_lora, n_rot), k0, n,
                    (__half2*) dst, list, kpool, kend, hs.tag, (const uint8_t*) hs.rows, hs.hidx);
            else
                kv_deq_4bit_kernel<3><<<(unsigned) n, 256, 0, s>>>(
                    (const uint8_t*) cache, ring, kv_lora, n_rot, (int) kv_row_bytes(3, kv_lora, n_rot), k0, n,
                    (__half2*) dst, list, kpool, kend, hs.tag, (const uint8_t*) hs.rows, hs.hidx);
        }
    } else {
        kv_deq_kernel<<<(unsigned) ((total + 255) / 256), 256, 0, s>>>(
            (const uint8_t*) cache, ring, kv_lora, n_rot, (int) kv_q8_row_bytes(kv_lora, n_rot), k0, n,
            (__half2*) dst, list, kpool, kend, hs.tag, (const uint8_t*) hs.rows, hs.hidx);
    }
    check("kv_deq");
}
void kv_gather(const uint16_t* cache, int ring, int row, int k0, int n, uint16_t* dst, cudaStream_t s, const int* list,
               int kpool, int kend, const KvHost& hs) {
    const int row16 = row * 2 / 16;   // (uint4s a row: 576 F16 = 72)
    const size_t total = (size_t) n * row16;
    if (total == 0) return;
    kv_gather_kernel<<<(unsigned) ((total + 255) / 256), 256, 0, s>>>((const uint4*) cache, ring, row16, k0, n,
                                                                    (uint4*) dst, list, kpool, kend, hs.tag,
                                                                    (const uint4*) hs.rows, hs.hidx);
    check("kv_gather");
}
void ix_union(const int* keys, int ldk, const int* nk, int T, int kpool, int n_pool, int* col, int* list, int* n,
              cudaStream_t s) {
    ix_union_kernel<<<1, 1024, 0, s>>>(keys, ldk, nk, T, kpool, n_pool, col, list, n);
    check("ix_union");
}
void dsa_mask_list(const int* keys, int ldk, const int* nk, int T, const int* col, int kpool, int ncol, float* mask,
                   size_t ldm, cudaStream_t s) {
    if (T <= 0) return;
    dsa_mask_list_kernel<<<T, 256, 0, s>>>(keys, ldk, nk, col, kpool, ncol, mask, ldm);
    check("dsa_mask_list");
}
namespace {
// a thread a key: the first to claim a position gives it the next row
__global__ void kv_union_claim_kernel(const int* __restrict__ keys, int ldk, const int* __restrict__ nk, int T, int* slot,
                                      int* count, int* __restrict__ list) {
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (size_t) T * ldk) return;
    if ((int) (i % ldk) >= nk[i / ldk]) return;
    const int p = keys[i];
    if (atomicCAS(slot + p, -1, -2) == -1) {
        const int idx = atomicAdd(count, 1);
        list[idx] = p;
        slot[p] = idx;
    }
}
__global__ void kv_union_fetch_kernel(const uint4* __restrict__ cache, int ring, int row16, const int* __restrict__ list,
                                      const int* __restrict__ count, uint4* __restrict__ dst,
                                      const int* __restrict__ tag, const uint4* __restrict__ host,
                                      const int* __restrict__ hidx) {
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int idx = (int) (i / row16), c = (int) (i % row16);
    if (idx >= *count) return;
    bool fh = false;
    const size_t r = kv_src(list[idx], ring, tag, hidx, fh);
    dst[i] = (fh ? host : cache)[r * row16 + c];
}
__global__ void kv_union_remap_kernel(const int* __restrict__ keys, int ldk, const int* __restrict__ nk, int T,
                                      const int* __restrict__ slot, int* __restrict__ keys2) {
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (size_t) T * ldk) return;
    if ((int) (i % ldk) >= nk[i / ldk]) return;
    keys2[i] = slot[keys[i]];
}
__global__ void kv_union_reset_kernel(const int* __restrict__ list, const int* __restrict__ count, int* __restrict__ slot) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < *count) slot[list[idx]] = -1;
}
}
void kv_pick_union(const uint16_t* cache, int ring, size_t row_bytes, const int* keys, int ldk, const int* nk, int T,
                   int* slot, int* count, int* list, int* keys2, uint16_t* dst, cudaStream_t s, const KvHost& hs) {
    const int row16 = (int) (row_bytes / 16);
    if (T <= 0 || ldk <= 0) return;
    if (row_bytes % 16) {
        std::fprintf(stderr, "maya-hy4 kv_pick_union: a row of %zu bytes (whole 16s only)\n", row_bytes);
        g_err.fetch_add(1);
        return;
    }
    const size_t n = (size_t) T * ldk;
    const unsigned nb = (unsigned) ((n + 255) / 256);
    cudaMemsetAsync(count, 0, sizeof(int), s);
    kv_union_claim_kernel<<<nb, 256, 0, s>>>(keys, ldk, nk, T, slot, count, list);
    kv_union_fetch_kernel<<<(unsigned) ((n * row16 + 255) / 256), 256, 0, s>>>((const uint4*) cache, ring, row16, list,
                                                                              count, (uint4*) dst, hs.tag,
                                                                              (const uint4*) hs.rows, hs.hidx);
    kv_union_remap_kernel<<<nb, 256, 0, s>>>(keys, ldk, nk, T, slot, keys2);
    kv_union_reset_kernel<<<nb, 256, 0, s>>>(list, count, slot);
    check("kv_pick_union");
}
void kv_pick(const uint16_t* cache, int ring, size_t row_bytes, const int* keys, int ldk, const int* nk, int T,
             uint16_t* dst, cudaStream_t s, const KvHost& hs) {
    const int row16 = (int) (row_bytes / 16);
    if (T <= 0 || ldk <= 0) return;
    if (row_bytes % 16) {
        std::fprintf(stderr, "maya-hy4 kv_pick: a row of %zu bytes (whole 16s only)\n", row_bytes);
        g_err.fetch_add(1);
        return;
    }
    const dim3 grid((unsigned) (((size_t) ldk * row16 + 255) / 256), (unsigned) std::min(T, 65535));
    kv_pick_kernel<<<grid, 256, 0, s>>>((const uint4*) cache, T, ring, row16, keys, ldk, nk, (uint4*) dst, hs.tag,
                                        (const uint4*) hs.rows, hs.hidx);
    check("kv_pick");
}
namespace {
__global__ void kv_need_kernel(const int* __restrict__ keys, int ldk, const int* __restrict__ nk, int T,
                               const int* __restrict__ list, int kpool, int kend, int k0, int n, int ring,
                               const int* __restrict__ tag, int* hidx, int hres, int* fgen, int gen, int* miss,
                               int* mcount, int cap) {
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    int p;
    if (keys) {
        if (i >= (size_t) T * ldk || (int) (i % ldk) >= nk[i / ldk]) return;
        p = keys[i];
    } else if (list) {
        if (i >= (size_t) n * kpool) return;
        p = list[i / kpool] * kpool + (int) (i % kpool);
        if (p >= kend) return;
    } else {
        if (i >= (size_t) n) return;
        p = k0 + (int) i;
    }
    if (p < 0) return;
    if (tag && tag[ring > 0 ? p % ring : p] == p) return;
    const int h = hidx[p];
    if (h >= hres) {
        fgen[h - hres] = gen;
        return;
    }
    if (h != -1) return;
    if (atomicCAS(hidx + p, -1, -2) == -1) {
        const int k = atomicAdd(mcount, 1);
        if (k < cap) miss[k] = p;
    }
}
__global__ void kv_hidx_kernel(const int* __restrict__ set, int n_set, const int* __restrict__ drop, int n_drop,
                               int* hidx) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n_drop) atomicCAS(hidx + drop[2 * i], drop[2 * i + 1], -1);
    if (i < n_set) hidx[set[2 * i]] = set[2 * i + 1];
}
}
void kv_need(const int* keys, int ldk, const int* nk, int T, const int* list, int kpool, int kend, int k0, int n,
             int ring, const KvHost& hs, int* fgen, int gen, int* miss, int* mcount, int cap, cudaStream_t s) {
    const size_t total = keys ? (size_t) T * ldk : list ? (size_t) n * kpool : (size_t) n;
    if (total == 0 || !hs.hidx) return;
    kv_need_kernel<<<(unsigned) ((total + 255) / 256), 256, 0, s>>>(keys, ldk, nk, T, list, kpool, kend, k0, n, ring,
                                                                   hs.tag, hs.hidx, hs.hres, fgen, gen, miss, mcount,
                                                                   cap);
    check("kv_need");
}
void kv_hidx(const int* set, int n_set, const int* drop, int n_drop, int* hidx, cudaStream_t s) {
    const int n = std::max(n_set, n_drop);
    if (n <= 0) return;
    kv_hidx_kernel<<<(unsigned) ((n + 255) / 256), 256, 0, s>>>(set, n_set, drop, n_drop, hidx);
    check("kv_hidx");
}
namespace {
__global__ void gather_f16_kernel(const float* __restrict__ x, size_t ldx, const int* __restrict__ idx, int k,
                                  __half* __restrict__ dst) {
    const int j = blockIdx.x;
    const float* r = x + (size_t) idx[j] * ldx;
    for (int c = threadIdx.x; c < k; c += blockDim.x) dst[(size_t) j * k + c] = __float2half_rn(r[c]);
}
__global__ void swiglu_gu16_kernel(const __half* __restrict__ gu, int ff, float limit, __half* __restrict__ h,
                                   size_t ldh) {
    const int j = blockIdx.x;
    for (int c = threadIdx.x; c < ff; c += blockDim.x) {
        float gv = __half2float(gu[(size_t) j * 2 * ff + c]), uv = __half2float(gu[(size_t) j * 2 * ff + ff + c]);
        if (limit > 0.0f) {
            gv = fminf(gv, limit);
            uv = fminf(fmaxf(uv, -limit), limit);
        }
        h[(size_t) j * ldh + c] = __float2half_rn(__fmul_rn(__fdiv_rn(gv, __fadd_rn(1.0f, expf(-gv))), uv));
    }
}
__global__ void bf16_f32_kernel(const uint16_t* __restrict__ src, float* __restrict__ dst, size_t n) {
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = bf16f(src[i]);
}
__global__ void f16_f32_kernel(const __half* __restrict__ src, float* __restrict__ dst, size_t n) {
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = __half2float(src[i]);
}
}  // namespace
void gather_f16(const float* x, size_t ldx, const int* idx, int n, int k, uint16_t* dst, cudaStream_t s) {
    if (n <= 0) return;
    gather_f16_kernel<<<n, 256, 0, s>>>(x, ldx, idx, k, (__half*) dst);
    check("gather_f16");
}
void swiglu_gu16(const uint16_t* gu, int n, int ff, float limit, uint16_t* h, size_t ldh, cudaStream_t s) {
    if (n <= 0) return;
    swiglu_gu16_kernel<<<n, 256, 0, s>>>((const __half*) gu, ff, limit, (__half*) h, ldh);
    check("swiglu_gu16");
}
namespace {
__global__ void gather_f16_batch_kernel(const float* __restrict__ x, const uint16_t* __restrict__ xh, size_t ldx,
                                        const int* __restrict__ idx, FatBatchMeta meta, int n_pad, int k,
                                        uint16_t* __restrict__ dst) {
    const int r = (int) blockIdx.x, b = (int) blockIdx.y;
    uint16_t* d = dst + ((size_t) b * (size_t) n_pad + (size_t) r) * (size_t) k;
    if (r >= meta.n[b]) {
        for (int c = (int) threadIdx.x; c < k; c += (int) blockDim.x) d[c] = 0;
        return;
    }
    const int src_row = idx[meta.r0[b] + r];
    if (xh != nullptr) {
        const uint16_t* s = xh + (size_t) src_row * ldx;
        for (int c = (int) threadIdx.x; c < k; c += (int) blockDim.x) d[c] = s[c];
    } else {
        const float* s = x + (size_t) src_row * ldx;
        for (int c = (int) threadIdx.x; c < k; c += (int) blockDim.x) d[c] = __half_as_ushort(__float2half_rn(s[c]));
    }
}
__global__ void swiglu_gu16_batch_kernel(const __half* __restrict__ gu, FatBatchMeta meta, int n_pad, int ff,
                                         float limit, __half* __restrict__ hd) {
    const int r = (int) blockIdx.x, b = (int) blockIdx.y;
    __half* d = hd + ((size_t) b * (size_t) n_pad + (size_t) r) * (size_t) ff;
    if (r >= meta.n[b]) {
        for (int c = (int) threadIdx.x; c < ff; c += (int) blockDim.x) d[c] = __float2half_rn(0.0f);
        return;
    }
    const __half* g = gu + ((size_t) b * (size_t) n_pad + (size_t) r) * (size_t) (2 * ff);
    for (int c = (int) threadIdx.x; c < ff; c += (int) blockDim.x) {
        float gv = __half2float(g[c]), uv = __half2float(g[ff + c]);
        if (limit > 0.0f) {
            gv = fminf(gv, limit);
            uv = fminf(fmaxf(uv, -limit), limit);
        }
        d[c] = __float2half_rn(__fmul_rn(__fdiv_rn(gv, __fadd_rn(1.0f, expf(-gv))), uv));
    }
}
__global__ void scatter_f32_batch_kernel(const float* __restrict__ src, FatBatchMeta meta, int n_pad, int lat,
                                         float* __restrict__ sy) {
    const int r = (int) blockIdx.x, b = (int) blockIdx.y;
    if (r >= meta.n[b]) return;
    const float* s = src + ((size_t) b * (size_t) n_pad + (size_t) r) * (size_t) lat;
    float* d = sy + (size_t) (meta.r0[b] + r) * (size_t) lat;
    for (int c = (int) threadIdx.x; c < lat; c += (int) blockDim.x) d[c] = s[c];
}
}  // namespace
void gather_f16_batch(const float* x, const uint16_t* xh, size_t ldx, const int* idx, FatBatchMeta meta, int count,
                      int n_pad, int k, uint16_t* dst, cudaStream_t s) {
    if (count <= 0 || n_pad <= 0) return;
    gather_f16_batch_kernel<<<dim3((unsigned) n_pad, (unsigned) count), 256, 0, s>>>(x, xh, ldx, idx, meta, n_pad, k,
                                                                                     dst);
    check("gather_f16_batch");
}
void swiglu_gu16_batch(const uint16_t* gu, FatBatchMeta meta, int count, int n_pad, int ff, float limit, uint16_t* hd,
                       cudaStream_t s) {
    if (count <= 0 || n_pad <= 0) return;
    swiglu_gu16_batch_kernel<<<dim3((unsigned) n_pad, (unsigned) count), 256, 0, s>>>((const __half*) gu, meta, n_pad,
                                                                                      ff, limit, (__half*) hd);
    check("swiglu_gu16_batch");
}
void scatter_f32_batch(const float* src, FatBatchMeta meta, int count, int n_pad, int lat, float* sy, cudaStream_t s) {
    if (count <= 0 || n_pad <= 0) return;
    scatter_f32_batch_kernel<<<dim3((unsigned) n_pad, (unsigned) count), 256, 0, s>>>(src, meta, n_pad, lat, sy);
    check("scatter_f32_batch");
}
__global__ void bf16_f32_vec4_kernel(const uint2* __restrict__ src, float4* __restrict__ dst, size_t n4) {
    for (size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x; i < n4; i += (size_t) gridDim.x * blockDim.x)
        dst[i] = bf16x4_to_f32(src[i]);
}
__global__ void to_f16_vec4_kernel(const float4* __restrict__ src, uint2* __restrict__ dst, size_t n4) {
    for (size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x; i < n4; i += (size_t) gridDim.x * blockDim.x) {
        const float4 v = src[i];
        const __half2 h0 = __floats2half2_rn(v.x, v.y);
        const __half2 h1 = __floats2half2_rn(v.z, v.w);
        uint2 o;
        o.x = *(const uint32_t*) &h0;
        o.y = *(const uint32_t*) &h1;
        dst[i] = o;
    }
}
void bf16_to_f32(const uint16_t* src, float* dst, size_t n, cudaStream_t s) {
    if (n == 0) return;
    if ((n & 3) == 0 && (((uintptr_t) src) & 7) == 0 && (((uintptr_t) dst) & 15) == 0) {
        const size_t n4 = n >> 2;
        bf16_f32_vec4_kernel<<<(unsigned) std::min<size_t>(4096, (n4 + 255) / 256), 256, 0, s>>>(
            (const uint2*) src, (float4*) dst, n4);
        check("bf16_to_f32");
        return;
    }
    bf16_f32_kernel<<<(unsigned) ((n + 255) / 256), 256, 0, s>>>(src, dst, n);
    check("bf16_to_f32");
}
void f16_to_f32(const uint16_t* src, float* dst, size_t n, cudaStream_t s) {
    if (n == 0) return;
    f16_f32_kernel<<<(unsigned) ((n + 255) / 256), 256, 0, s>>>((const __half*) src, dst, n);
    check("f16_to_f32");
}
void to_f16(const float* src, size_t lds, int rows, int n, uint16_t* dst, size_t ldd, cudaStream_t s) {
    const size_t total = (size_t) rows * n;
    if (total == 0) return;
    if (lds == (size_t) n && ldd == (size_t) n && (total & 3) == 0 && (((uintptr_t) src) & 15) == 0 &&
        (((uintptr_t) dst) & 7) == 0) {
        const size_t n4 = total >> 2;
        to_f16_vec4_kernel<<<(unsigned) std::min<size_t>(4096, (n4 + 255) / 256), 256, 0, s>>>(
            (const float4*) src, (uint2*) dst, n4);
        check("to_f16");
        return;
    }
    if ((((uintptr_t) src) & 15) == 0 && (((uintptr_t) dst) & 7) == 0 && (lds & 3) == 0 && (ldd & 3) == 0) {
        const int b = rows_threads(n);
        const dim3 g((unsigned) (((n + 3) / 4 + b - 1) / b), (unsigned) std::min(rows, 65535));
        to_f16_rows_kernel<<<g, b, 0, s>>>(src, lds, n, (__half*) dst, ldd, rows);
        check("to_f16");
        return;
    }
    to_f16_kernel<<<(unsigned) ((total + 255) / 256), 256, 0, s>>>(src, lds, n, (__half*) dst, ldd, total);
    check("to_f16");
}
__device__ __forceinline__ uint16_t f32_to_bf16_bits(float f) {
    uint32_t u = __float_as_uint(f);
    uint32_t lsb = (u >> 16) & 1u;
    u += 0x7fffu + lsb;
    return (uint16_t) (u >> 16);
}
__device__ __forceinline__ float bf16_bits_to_f32(uint16_t h) { return __uint_as_float((uint32_t) h << 16); }
__global__ void to_bf16_vec4_kernel(const float4* __restrict__ src, uint2* __restrict__ dst, size_t n4) {
    for (size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x; i < n4; i += (size_t) gridDim.x * blockDim.x)
        dst[i] = f32_to_bf16x4(src[i]);
}
__global__ void to_bf16_rows_kernel(const float* __restrict__ src, size_t lds, int n, uint16_t* __restrict__ dst,
                                    size_t ldd, int rows) {
    const int c = (int) (blockIdx.x * blockDim.x + threadIdx.x) * 4;
    if (c >= n) return;
    for (int r = (int) blockIdx.y; r < rows; r += (int) gridDim.y) {
        const float* sp = src + (size_t) r * lds + c;
        uint16_t* dp = dst + (size_t) r * ldd + c;
        if (c + 4 <= n) *(uint2*) dp = f32_to_bf16x4(*(const float4*) sp);
        else
            for (int j = 0; c + j < n; ++j) dp[j] = f32_to_bf16_bits(sp[j]);
    }
}
__global__ void to_bf16_kernel(const float* __restrict__ src, size_t lds, int n, uint16_t* __restrict__ dst, size_t ldd,
                               size_t total) {
    for (size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x; i < total; i += (size_t) gridDim.x * blockDim.x) {
        const size_t r = i / (size_t) n, c = i % (size_t) n;
        dst[r * ldd + c] = f32_to_bf16_bits(src[r * lds + c]);
    }
}
void to_bf16(const float* src, size_t lds, int rows, int n, uint16_t* dst, size_t ldd, cudaStream_t s) {
    const size_t total = (size_t) rows * n;
    if (total == 0) return;
    if (lds == (size_t) n && ldd == (size_t) n && (total & 3) == 0 && (((uintptr_t) src) & 15) == 0 &&
        (((uintptr_t) dst) & 7) == 0) {
        const size_t n4 = total >> 2;
        to_bf16_vec4_kernel<<<(unsigned) std::min<size_t>(4096, (n4 + 255) / 256), 256, 0, s>>>(
            (const float4*) src, (uint2*) dst, n4);
        check("to_bf16");
        return;
    }
    if ((((uintptr_t) src) & 15) == 0 && (((uintptr_t) dst) & 7) == 0 && (lds & 3) == 0 && (ldd & 3) == 0) {
        const int b = rows_threads(n);
        const dim3 g((unsigned) (((n + 3) / 4 + b - 1) / b), (unsigned) std::min(rows, 65535));
        to_bf16_rows_kernel<<<g, b, 0, s>>>(src, lds, n, dst, ldd, rows);
        check("to_bf16");
        return;
    }
    to_bf16_kernel<<<(unsigned) std::min<size_t>(4096, (total + 255) / 256), 256, 0, s>>>(src, lds, n, dst, ldd, total);
    check("to_bf16");
}
void moe_sort(const int* ids, int T, int n_used, int n_exp, int* bounds, int* tok, int* row_of, cudaStream_t s,
              const int* slot, float* w, int n_slots, const float* rw_in, float* rw_sorted) {
    if (n_exp > 1024) {
        std::fprintf(stderr, "maya-hy4 moe_sort: %d experts (1024 at most)\n", n_exp);
        g_err.fetch_add(1);
        return;
    }
    const int n_bins = slot ? n_slots : n_exp;
#if defined(MAYA_USE_HIP)
    const int fast = T <= 8192 ? 1 : 0;
    moe_sort_kernel<<<1, 1024, 0, s>>>(ids, T * n_used, n_bins, bounds, tok, row_of, n_used, slot, w, fast, rw_in,
                                       rw_sorted);
    if (fast && n_bins > 0) moe_sort_order_kernel<<<(unsigned) n_bins, 256, 0, s>>>(bounds, tok, row_of, n_used);
#elif defined(MAYA_USE_SYCL)
    ::maya::sycl_compat::hy4::moe_sort_sycl(ids, T * n_used, n_bins, bounds, tok, row_of, n_used, slot, w, s);
#else
    moe_sort_kernel<<<1, 1024, 0, s>>>(ids, T * n_used, n_bins, bounds, tok, row_of, n_used, slot, w, 0, rw_in,
                                       rw_sorted);
#endif
    check("moe_sort");
}
void moe_combine(const float* y, const int* row_of, const float* w, int T, int n_used, int n, float* out,
                 cudaStream_t s, bool accumulate) {
    if (T <= 0) return;
    if ((n & 3) == 0 && (((uintptr_t) y) & 15) == 0 && (((uintptr_t) out) & 15) == 0) {
        const int n4 = n >> 2;
        moe_combine_vec4_kernel<<<dim3((unsigned) ((n4 + 255) / 256), (unsigned) std::min(T, 65535)), 256, 0, s>>>(
            (const float4*) y, row_of, w, T, n_used, n4, (float4*) out, accumulate ? 1 : 0);
        check("moe_combine_vec4");
        return;
    }
    moe_combine_kernel<<<dim3((unsigned) ((n + 255) / 256), (unsigned) std::min(T, 65535)), 256, 0, s>>>(
        y, row_of, w, T, n_used, n, out, accumulate ? 1 : 0);
    check("moe_combine");
}
void moe_combine_f16(const uint16_t* y16, const int* row_of, const float* w, int T, int n_used, int n, float* out,
                     cudaStream_t s, bool accumulate) {
    if (T <= 0) return;
    const int n4 = n >> 2;
    moe_combine_f16_kernel<<<dim3((unsigned) ((n4 + 255) / 256), (unsigned) std::min(T, 65535)), 256, 0, s>>>(
        (const uint2*) y16, row_of, w, T, n_used, n4, (float4*) out, accumulate ? 1 : 0);
    check("moe_combine_f16");
}
void moe_build_tiles(const int* bounds, int n_exp, uint32_t* tiles, int* n_tiles, int max_tiles, cudaStream_t s,
                     int bm) {
    moe_build_tiles_kernel<<<1, 1024, 0, s>>>(bounds, n_exp, tiles, n_tiles, max_tiles, bm > 0 ? bm : 64);
    check("moe_build_tiles");
}
void moe_q40_gu_bk128(const uint8_t* wbase, size_t stride, size_t tr_g, size_t tr_u, int K, int N, float limit,
                      const int* bounds, const int* tok, const uint32_t* tiles, const int* d_ntiles, int max_grid_x,
                      const int8_t* xq, const float* xd, int8_t* hq, float* hd, cudaStream_t s) {
#if !defined(MAYA_USE_HIP)
    if (max_grid_x <= 0 || N <= 0) return;
    moe_q40_gu_bk128_kernel<<<dim3((unsigned) max_grid_x, (unsigned) ((N + 63) / 64)), 256, 0, s>>>(
        wbase, stride, tr_g, tr_u, K, N, limit, bounds, tok, tiles, d_ntiles, xq, xd, hq, hd);
    check("moe_q40_gu_bk128");
#else
    (void) wbase, (void) stride, (void) tr_g, (void) tr_u, (void) K, (void) N, (void) limit, (void) bounds, (void) tok,
        (void) tiles, (void) d_ntiles, (void) max_grid_x, (void) xq, (void) xd, (void) hq, (void) hd, (void) s;
#endif
}
void moe_q40_down_bm64_bn64(const uint8_t* wbase, size_t stride, size_t tr_d, int K, int N, const int* bounds,
                            const uint32_t* tiles, const int* d_ntiles, int max_grid_x, const int8_t* hq,
                            const float* hd, uint16_t* sy16, cudaStream_t s, const int* tok, const float* rw_sorted,
                            float* latout, int T, bool accumulate) {
#if !defined(MAYA_USE_HIP)
    if (latout && tok && rw_sorted) {
        if (T <= 0 || N <= 0) return;
        if (!accumulate) sm_zero_f32_buf(latout, (size_t) T * (size_t) N, s);
        if (max_grid_x <= 0) return;
        moe_q40_down_bm64_bn64_kernel<true><<<dim3((unsigned) max_grid_x, (unsigned) ((N + 63) / 64)), 128, 0, s>>>(
            wbase, stride, tr_d, K, N, bounds, tiles, d_ntiles, hq, hd, nullptr, tok, rw_sorted, latout);
        check("moe_q40_down_bm64_bn64_atomic");
        return;
    }
    if (max_grid_x <= 0 || N <= 0) return;
    moe_q40_down_bm64_bn64_kernel<false><<<dim3((unsigned) max_grid_x, (unsigned) ((N + 63) / 64)), 128, 0, s>>>(
        wbase, stride, tr_d, K, N, bounds, tiles, d_ntiles, hq, hd, (__half*) sy16, nullptr, nullptr, nullptr);
    check("moe_q40_down_bm64_bn64");
#else
    (void) wbase, (void) stride, (void) tr_d, (void) K, (void) N, (void) bounds, (void) tiles, (void) d_ntiles,
        (void) max_grid_x, (void) hq, (void) hd, (void) sy16, (void) s, (void) tok, (void) rw_sorted, (void) latout,
        (void) T, (void) accumulate;
#endif
}
#if !defined(MAYA_USE_HIP)
static __device__ __forceinline__ uint16_t f2_to_fp8x2_hw(float a, float b) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    uint16_t out;
    asm volatile("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(out) : "f"(a), "f"(b));
    return out;
#else
    uint8_t lo = __nv_fp8_e4m3(a).__x;
    uint8_t hi = __nv_fp8_e4m3(b).__x;
    return (uint16_t) lo | ((uint16_t) hi << 8);
#endif
}
namespace {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
__device__ __forceinline__ void mma_fp8_f16_m16n8k32(uint32_t& d0, uint32_t& d1, uint32_t a0, uint32_t a1,
                                                     uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.f16.e4m3.e4m3.f16 {%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};\n"
                 : "+r"(d0), "+r"(d1)
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void mma_fp8_f32_m16n8k32(float& d0, float& d1, float& d2, float& d3, uint32_t a0,
                                                     uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
#endif
static __device__ __forceinline__ float lop3_f32_q40(uint32_t a, uint32_t mask, uint32_t bias) {
    uint32_t r;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 500
    asm("lop3.b32 %0, %1, %2, %3, 0xea;" : "=r"(r) : "r"(a), "r"(mask), "r"(bias));
#else
    r = (a & mask) | bias;
#endif
    return __uint_as_float(r);
}
static __device__ __forceinline__ int swz128_fp8(int r, int col) { return col ^ ((r & 7) << 4); }
static __device__ __forceinline__ int swz64_fp8(int r, int col) { return col ^ ((r & 3) << 4); }
// Bit-exact, zero-I2F, aligned-32-bit Q4_0 -> 32x FP8 E4M3 dequant into 2x uint4 (for coalesced STS.128)
__device__ __forceinline__ void dequant_q40_lop3_u4(const uint8_t* __restrict__ blk, float w_prescale,
                                                    uint4& out_lo, uint4& out_hi) {
    const uintptr_t addr = (uintptr_t) blk;
    const uint32_t* p = (const uint32_t*) (addr & ~(uintptr_t) 3u);
    const bool off2 = (addr & 2u) != 0u;
    const uint32_t w0 = __ldg(p + 0);
    const uint32_t w1 = __ldg(p + 1);
    const uint32_t w2 = __ldg(p + 2);
    const uint32_t w3 = __ldg(p + 3);
    const uint32_t w4 = __ldg(p + 4);
    const uint16_t d_bits = off2 ? (uint16_t) (w0 >> 16) : (uint16_t) (w0 & 0xffffu);
    const float d = __half2float(__ushort_as_half(d_bits)) * w_prescale;
    uint32_t q[4];
    q[0] = off2 ? w1 : __funnelshift_r(w0, w1, 16);
    q[1] = off2 ? w2 : __funnelshift_r(w1, w2, 16);
    q[2] = off2 ? w3 : __funnelshift_r(w2, w3, 16);
    q[3] = off2 ? w4 : __funnelshift_r(w3, w4, 16);
    uint32_t lo32[4], hi32[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint32_t ql = q[i];
        const uint32_t qh = ql >> 16;
        const uint16_t l0 = f2_to_fp8x2_hw((lop3_f32_q40(ql, 0x000fu, 0x4b000000u) - 8388616.0f) * d,
                                           (lop3_f32_q40(ql, 0x0f00u, 0x47000000u) - 32776.0f) * d);
        const uint16_t l1 = f2_to_fp8x2_hw((lop3_f32_q40(qh, 0x000fu, 0x4b000000u) - 8388616.0f) * d,
                                           (lop3_f32_q40(qh, 0x0f00u, 0x47000000u) - 32776.0f) * d);
        const uint16_t h0 = f2_to_fp8x2_hw((lop3_f32_q40(ql, 0x00f0u, 0x49000000u) - 524296.0f) * d,
                                           (lop3_f32_q40(ql, 0xf000u, 0x45000000u) - 2056.0f) * d);
        const uint16_t h1 = f2_to_fp8x2_hw((lop3_f32_q40(qh, 0x00f0u, 0x49000000u) - 524296.0f) * d,
                                           (lop3_f32_q40(qh, 0xf000u, 0x45000000u) - 2056.0f) * d);
        lo32[i] = (uint32_t) l0 | ((uint32_t) l1 << 16);
        hi32[i] = (uint32_t) h0 | ((uint32_t) h1 << 16);
    }
    out_lo = make_uint4(lo32[0], lo32[1], lo32[2], lo32[3]);
    out_hi = make_uint4(hi32[0], hi32[1], hi32[2], hi32[3]);
}
__device__ __forceinline__ void stage_q40_64x128_fp8(const uint8_t* __restrict__ w, size_t rb, int c0, int N, int kb0,
                                                     int tid, uint8_t s_w[64][144], float w_prescale) {
    const int r = tid >> 2, kk = tid & 3;
    uint16_t* dst = (uint16_t*) (&s_w[r][kk * 32]);
    if (c0 + r < N) {
        const uint8_t* blk = w + (size_t) (c0 + r) * rb + (size_t) (kb0 + kk) * 18;
        const float d = __half2float(__ushort_as_half(*(const uint16_t*) blk)) * w_prescale;
        const uint16_t* hp = (const uint16_t*) (blk + 2);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint32_t q = (uint32_t) hp[2 * i] | ((uint32_t) hp[2 * i + 1] << 16);
            dst[2 * i + 0] =
                f2_to_fp8x2_hw((float) ((int) (q & 0xfu) - 8) * d, (float) ((int) ((q >> 8) & 0xfu) - 8) * d);
            dst[2 * i + 1] =
                f2_to_fp8x2_hw((float) ((int) ((q >> 16) & 0xfu) - 8) * d, (float) ((int) ((q >> 24) & 0xfu) - 8) * d);
            dst[8 + 2 * i + 0] =
                f2_to_fp8x2_hw((float) ((int) ((q >> 4) & 0xfu) - 8) * d, (float) ((int) ((q >> 12) & 0xfu) - 8) * d);
            dst[8 + 2 * i + 1] =
                f2_to_fp8x2_hw((float) ((int) ((q >> 20) & 0xfu) - 8) * d, (float) ((int) ((q >> 28) & 0xfu) - 8) * d);
        }
    } else {
        uint4* d4 = (uint4*) dst;
        d4[0] = make_uint4(0, 0, 0, 0);
        d4[1] = make_uint4(0, 0, 0, 0);
    }
}
template <bool F32_ACC>
__global__ void __launch_bounds__(256, 3)
moe_q40_gu_fp8_kernel(const uint8_t* __restrict__ wbase, size_t stride, size_t tr_g, size_t tr_u, int K, int N,
                      float limit, const int* __restrict__ bounds, const int* __restrict__ tok,
                      const uint32_t* __restrict__ tiles, const int* __restrict__ d_ntiles,
                      const uint8_t* __restrict__ x8, const float* __restrict__ xsc, uint8_t* __restrict__ h8,
                      float h_prescale) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    const int tile_idx = (int) blockIdx.y;
    if (tile_idx >= *d_ntiles) return;
    const int c0 = (int) blockIdx.x * 64;
    if (c0 >= N) return;

    __shared__ __align__(16) uint8_t s_x[64][128];
    __shared__ __align__(16) uint8_t s_wg[64][128];
    __shared__ __align__(16) uint8_t s_wu[64][128];
    __shared__ int s_tok[64];

    const uint32_t td = tiles[tile_idx];
    const int e = (int) (td >> 16), r_tile = (int) (td & 0xffffu);
    const int lo = bounds[e], hi = bounds[e + 1];
    const int r0 = lo + r_tile * 64, nr = min(64, hi - r0);
    const int tid = threadIdx.x, wp = tid >> 5, lane = tid & 31;
    const int wm = wp >> 1, wn = wp & 1;
    const int g = lane >> 2, t = lane & 3;

    if (tid < 64) s_tok[tid] = (tid < nr) ? tok[r0 + tid] : -1;
    __syncthreads();

    const int nkb = K / 32;
    const size_t rb = (size_t) nkb * 18;
    const uint8_t* wg = wbase + (size_t) e * stride + tr_g;
    const uint8_t* wu = wbase + (size_t) e * stride + tr_u;
    const float w_prescale = 8.0f, inv_w_prescale = 1.0f / 8.0f;

    uint32_t dg0[4] = {}, dg1[4] = {}, du0[4] = {}, du1[4] = {};
    float fg0[4] = {}, fg1[4] = {}, fg2[4] = {}, fg3[4] = {};
    float fu0[4] = {}, fu1[4] = {}, fu2[4] = {}, fu3[4] = {};
    const int row_a0 = wm * 16 + g, row_a1 = wm * 16 + g + 8;
    const bool warp_active = (wm * 16 < nr) && (c0 + wn * 32 < N);

    for (int kb0 = 0; kb0 < nkb; kb0 += 4) {
        const int lr_base = tid >> 3, lc = (tid & 7) * 16;
#pragma unroll
        for (int it = 0; it < 2; ++it) {
            const int lr = lr_base + it * 32;
            const int sr = s_tok[lr];
            *(uint4*) &s_x[lr][swz128_fp8(lr, lc)] =
                (sr >= 0) ? *(const uint4*) (x8 + (size_t) sr * K + (size_t) kb0 * 32 + lc)
                          : make_uint4(0u, 0u, 0u, 0u);
        }
        const int r = tid >> 2, kk = tid & 3;
        uint4 glo, ghi, ulo, uhi;
        if (c0 + r < N) {
            dequant_q40_lop3_u4(wg + (size_t) (c0 + r) * rb + (size_t) (kb0 + kk) * 18, w_prescale, glo, ghi);
            dequant_q40_lop3_u4(wu + (size_t) (c0 + r) * rb + (size_t) (kb0 + kk) * 18, w_prescale, ulo, uhi);
        } else {
            glo = ghi = ulo = uhi = make_uint4(0u, 0u, 0u, 0u);
        }
        *(uint4*) &s_wg[r][swz128_fp8(r, kk * 32 + 0)] = glo;
        *(uint4*) &s_wg[r][swz128_fp8(r, kk * 32 + 16)] = ghi;
        *(uint4*) &s_wu[r][swz128_fp8(r, kk * 32 + 0)] = ulo;
        *(uint4*) &s_wu[r][swz128_fp8(r, kk * 32 + 16)] = uhi;
        __syncthreads();

        if (warp_active) {
#pragma unroll
            for (int kk_i = 0; kk_i < 4; ++kk_i) {
                const int c_lo = swz128_fp8(row_a0, kk_i * 32) + 4 * t;
                const int c_hi = swz128_fp8(row_a0, kk_i * 32 + 16) + 4 * t;
                const uint32_t a0 = *(const uint32_t*) &s_x[row_a0][c_lo];
                const uint32_t a1 = *(const uint32_t*) &s_x[row_a1][c_lo];
                const uint32_t a2 = *(const uint32_t*) &s_x[row_a0][c_hi];
                const uint32_t a3 = *(const uint32_t*) &s_x[row_a1][c_hi];
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int cr = wn * 32 + j * 8 + g;
                    const uint32_t bg0 = *(const uint32_t*) &s_wg[cr][c_lo];
                    const uint32_t bg1 = *(const uint32_t*) &s_wg[cr][c_hi];
                    const uint32_t bu0 = *(const uint32_t*) &s_wu[cr][c_lo];
                    const uint32_t bu1 = *(const uint32_t*) &s_wu[cr][c_hi];
                    if constexpr (F32_ACC) {
                        mma_fp8_f32_m16n8k32(fg0[j], fg1[j], fg2[j], fg3[j], a0, a1, a2, a3, bg0, bg1);
                        mma_fp8_f32_m16n8k32(fu0[j], fu1[j], fu2[j], fu3[j], a0, a1, a2, a3, bu0, bu1);
                    } else {
                        mma_fp8_f16_m16n8k32(dg0[j], dg1[j], a0, a1, a2, a3, bg0, bg1);
                        mma_fp8_f16_m16n8k32(du0[j], du1[j], a0, a1, a2, a3, bu0, bu1);
                    }
                }
            }
        }
        __syncthreads();
    }
    if (!warp_active) return;
    auto swiglu_c = [&](float gv, float uv) -> float {
        if (limit > 0.0f) {
            gv = fminf(gv, limit);
            uv = fminf(fmaxf(uv, -limit), limit);
        }
        return (gv / (1.0f + __expf(-gv))) * uv;
    };
    if (row_a0 < nr) {
        const float sc_in = xsc[s_tok[row_a0]] * inv_w_prescale;
        uint16_t* dst = (uint16_t*) (h8 + (size_t) (r0 + row_a0) * N + c0 + wn * 32);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float g0, g1, u0, u1;
            if constexpr (F32_ACC) {
                g0 = fg0[j] * sc_in; g1 = fg1[j] * sc_in;
                u0 = fu0[j] * sc_in; u1 = fu1[j] * sc_in;
            } else {
                const __half2 hg = *(const __half2*) &dg0[j], hu = *(const __half2*) &du0[j];
                g0 = __low2float(hg) * sc_in; g1 = __high2float(hg) * sc_in;
                u0 = __low2float(hu) * sc_in; u1 = __high2float(hu) * sc_in;
            }
            dst[j * 4 + t] = f2_to_fp8x2_hw(swiglu_c(g0, u0) * h_prescale, swiglu_c(g1, u1) * h_prescale);
        }
    }
    if (row_a1 < nr) {
        const float sc_in = xsc[s_tok[row_a1]] * inv_w_prescale;
        uint16_t* dst = (uint16_t*) (h8 + (size_t) (r0 + row_a1) * N + c0 + wn * 32);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float g0, g1, u0, u1;
            if constexpr (F32_ACC) {
                g0 = fg2[j] * sc_in; g1 = fg3[j] * sc_in;
                u0 = fu2[j] * sc_in; u1 = fu3[j] * sc_in;
            } else {
                const __half2 hg = *(const __half2*) &dg1[j], hu = *(const __half2*) &du1[j];
                g0 = __low2float(hg) * sc_in; g1 = __high2float(hg) * sc_in;
                u0 = __low2float(hu) * sc_in; u1 = __high2float(hu) * sc_in;
            }
            dst[j * 4 + t] = f2_to_fp8x2_hw(swiglu_c(g0, u0) * h_prescale, swiglu_c(g1, u1) * h_prescale);
        }
    }
#endif
}
template <bool F32_ACC>
__global__ void __launch_bounds__(128)
moe_q40_down_fp8_atomic_kernel(const uint8_t* __restrict__ wbase, size_t stride, size_t tr_d, int K, int N,
                               const int* __restrict__ bounds, const int* __restrict__ tok, const float* __restrict__ rw,
                               const uint32_t* __restrict__ tiles, const int* __restrict__ d_ntiles,
                               const uint8_t* __restrict__ h8, float inv_hscale, float* __restrict__ latout) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    const int tile_idx = (int) blockIdx.y;
    if (tile_idx >= *d_ntiles) return;
    const int c0 = (int) blockIdx.x * 64;
    if (c0 >= N) return;
    __shared__ __align__(16) uint8_t s_x[64][64];
    __shared__ __align__(16) uint8_t s_wd[64][64];
    __shared__ int s_tok[64];
    __shared__ float s_rw[64];

    const uint32_t td = tiles[tile_idx];
    const int e = (int) (td >> 16), r_tile = (int) (td & 0xffffu);
    const int lo = bounds[e], hi = bounds[e + 1];
    const int r0 = lo + r_tile * 64, nr = min(64, hi - r0);
    const int tid = threadIdx.x, wp = tid >> 5, lane = tid & 31;
    const int g = lane >> 2, t = lane & 3;
    if (tid < 64) {
        s_tok[tid] = (tid < nr) ? tok[r0 + tid] : -1;
        s_rw[tid] = (tid < nr) ? rw[r0 + tid] : 0.0f;
    }
    __syncthreads();

    const int nkb = K / 32;
    const size_t rb = (size_t) nkb * 18;
    const uint8_t* wd = wbase + (size_t) e * stride + tr_d;
    const float w_prescale = 8.0f, inv_scale = inv_hscale / 8.0f;

    uint32_t d0[8] = {}, d1[8] = {};
    float f0[8] = {}, f1[8] = {}, f2[8] = {}, f3[8] = {};
    const int row_a0 = wp * 16 + g, row_a1 = wp * 16 + g + 8;
    const bool warp_active = (wp * 16 < nr);

    for (int kb0 = 0; kb0 < nkb; kb0 += 2) {
        const int lr_b = tid >> 2, lc = (tid & 3) * 16;
        const bool has2 = (kb0 + 1 < nkb);
#pragma unroll
        for (int it = 0; it < 2; ++it) {
            const int lr = lr_b + it * 32;
            const bool valid = (lr < nr) && (has2 || lc < 32);
            *(uint4*) &s_x[lr][swz64_fp8(lr, lc)] =
                valid ? *(const uint4*) (h8 + (size_t) (r0 + lr) * K + (size_t) kb0 * 32 + lc)
                      : make_uint4(0u, 0u, 0u, 0u);
        }
        const int r = tid >> 1, kk = tid & 1;
        uint4 olo, ohi;
        if (c0 + r < N && (kk == 0 || has2)) {
            dequant_q40_lop3_u4(wd + (size_t) (c0 + r) * rb + (size_t) (kb0 + kk) * 18, w_prescale, olo, ohi);
        } else {
            olo = ohi = make_uint4(0u, 0u, 0u, 0u);
        }
        *(uint4*) &s_wd[r][swz64_fp8(r, kk * 32 + 0)] = olo;
        *(uint4*) &s_wd[r][swz64_fp8(r, kk * 32 + 16)] = ohi;
        __syncthreads();
        if (warp_active) {
            const int nkk = has2 ? 2 : 1;
            for (int kk_i = 0; kk_i < nkk; ++kk_i) {
                const int c_lo = swz64_fp8(row_a0, kk_i * 32) + 4 * t;
                const int c_hi = swz64_fp8(row_a0, kk_i * 32 + 16) + 4 * t;
                const uint32_t a0 = *(const uint32_t*) &s_x[row_a0][c_lo];
                const uint32_t a1 = *(const uint32_t*) &s_x[row_a1][c_lo];
                const uint32_t a2 = *(const uint32_t*) &s_x[row_a0][c_hi];
                const uint32_t a3 = *(const uint32_t*) &s_x[row_a1][c_hi];
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const int cr = j * 8 + g;
                    const uint32_t b0 = *(const uint32_t*) &s_wd[cr][c_lo];
                    const uint32_t b1 = *(const uint32_t*) &s_wd[cr][c_hi];
                    if constexpr (F32_ACC) mma_fp8_f32_m16n8k32(f0[j], f1[j], f2[j], f3[j], a0, a1, a2, a3, b0, b1);
                    else mma_fp8_f16_m16n8k32(d0[j], d1[j], a0, a1, a2, a3, b0, b1);
                }
            }
        }
        __syncthreads();
    }
    if (!warp_active) return;
    if (row_a0 < nr) {
        const float w0 = s_rw[row_a0] * inv_scale;
        float* dst = latout + (size_t) s_tok[row_a0] * N + c0;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            if constexpr (F32_ACC) {
                atomicAdd(&dst[j * 8 + 2 * t], f0[j] * w0);
                atomicAdd(&dst[j * 8 + 2 * t + 1], f1[j] * w0);
            } else {
                const __half2 h = *(const __half2*) &d0[j];
                atomicAdd(&dst[j * 8 + 2 * t], __low2float(h) * w0);
                atomicAdd(&dst[j * 8 + 2 * t + 1], __high2float(h) * w0);
            }
        }
    }
    if (row_a1 < nr) {
        const float w1 = s_rw[row_a1] * inv_scale;
        float* dst = latout + (size_t) s_tok[row_a1] * N + c0;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            if constexpr (F32_ACC) {
                atomicAdd(&dst[j * 8 + 2 * t], f2[j] * w1);
                atomicAdd(&dst[j * 8 + 2 * t + 1], f3[j] * w1);
            } else {
                const __half2 h = *(const __half2*) &d1[j];
                atomicAdd(&dst[j * 8 + 2 * t], __low2float(h) * w1);
                atomicAdd(&dst[j * 8 + 2 * t + 1], __high2float(h) * w1);
            }
        }
    }
#endif
}
__device__ __forceinline__ void red_add_v2_f32(float* addr, float a, float b) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("red.relaxed.gpu.global.add.v2.f32 [%0], {%1, %2};" :: "l"(addr), "f"(a), "f"(b) : "memory");
#else
    atomicAdd(addr, a);
    atomicAdd(addr + 1, b);
#endif
}

// Multi-N (N_PER_CTA=4 -> 256 cols/CTA) FP8->FP16 MoE DOWN kernel:
// Loads s_x[nk64][64][64] ONCE for all 4 N-tiles (4x less h8 bandwidth) + hardware 64-bit red.v2.f32 on sm_90+ (~2.0x faster!)
template <int N_PER_CTA>
__global__ void __launch_bounds__(128)
moe_q40_down_fp8_atomic_multiN_kernel(const uint8_t* __restrict__ wbase, size_t stride, size_t tr_d, int K, int N,
                                      const int* __restrict__ bounds, const int* __restrict__ tok,
                                      const float* __restrict__ rw, const uint32_t* __restrict__ tiles,
                                      const int* __restrict__ d_ntiles, const uint8_t* __restrict__ h8,
                                      float inv_hscale, float* __restrict__ latout) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    const int tile_idx = (int) blockIdx.y;
    if (tile_idx >= *d_ntiles) return;
    const int c_base = (int) blockIdx.x * (64 * N_PER_CTA);
    if (c_base >= N) return;
    __shared__ __align__(16) uint8_t s_x[3][64][64];
    __shared__ __align__(16) uint8_t s_wd[64][64];
    __shared__ int s_tok[64];
    __shared__ float s_rw[64];

    const uint32_t td = tiles[tile_idx];
    const int e = (int) (td >> 16), r_tile = (int) (td & 0xffffu);
    const int lo = bounds[e], hi = bounds[e + 1];
    const int r0 = lo + r_tile * 64, nr = min(64, hi - r0);
    const int tid = (int) threadIdx.x, wp = tid >> 5, lane = tid & 31;
    const int g = lane >> 2, t = lane & 3;
    if (tid < 64) {
        s_tok[tid] = (tid < nr) ? tok[r0 + tid] : -1;
        s_rw[tid] = (tid < nr) ? rw[r0 + tid] : 0.0f;
    }
    const int nkb = K / 32;
    const int nk64 = (nkb + 1) >> 1;
    const int lr_b = tid >> 2, lc = (tid & 3) * 16;
    for (int k64 = 0; k64 < nk64; ++k64) {
        const int kb0 = k64 * 2;
        const bool has2 = (kb0 + 1 < nkb);
#pragma unroll
        for (int it = 0; it < 2; ++it) {
            const int lr = lr_b + it * 32;
            const bool valid = (lr < nr) && (has2 || lc < 32);
            *(uint4*) &s_x[k64][lr][swz64_fp8(lr, lc)] =
                valid ? *(const uint4*) (h8 + (size_t) (r0 + lr) * K + (size_t) kb0 * 32 + lc)
                      : make_uint4(0u, 0u, 0u, 0u);
        }
    }
    __syncthreads();

    const size_t rb = (size_t) nkb * 18;
    const uint8_t* wd = wbase + (size_t) e * stride + tr_d;
    const float w_prescale = 8.0f, inv_scale = inv_hscale / 8.0f;
    const int row_a0 = wp * 16 + g, row_a1 = wp * 16 + g + 8;
    const bool warp_active = (wp * 16 < nr);
    const int tok0 = (row_a0 < nr) ? s_tok[row_a0] : -1;
    const int tok1 = (row_a1 < nr) ? s_tok[row_a1] : -1;
    const float w0 = (row_a0 < nr) ? (s_rw[row_a0] * inv_scale) : 0.0f;
    const float w1 = (row_a1 < nr) ? (s_rw[row_a1] * inv_scale) : 0.0f;

    for (int ni = 0; ni < N_PER_CTA; ++ni) {
        const int c0 = c_base + ni * 64;
        if (c0 >= N) break;
        uint32_t d0[8] = {}, d1[8] = {};
        for (int k64 = 0; k64 < nk64; ++k64) {
            const int kb0 = k64 * 2;
            const bool has2 = (kb0 + 1 < nkb);
            const int r = tid >> 1, kk = tid & 1;
            uint4 olo, ohi;
            if (c0 + r < N && (kk == 0 || has2)) {
                dequant_q40_lop3_u4(wd + (size_t) (c0 + r) * rb + (size_t) (kb0 + kk) * 18, w_prescale, olo, ohi);
            } else {
                olo = ohi = make_uint4(0u, 0u, 0u, 0u);
            }
            *(uint4*) &s_wd[r][swz64_fp8(r, kk * 32 + 0)] = olo;
            *(uint4*) &s_wd[r][swz64_fp8(r, kk * 32 + 16)] = ohi;
            __syncthreads();
            if (warp_active) {
                const int nkk = has2 ? 2 : 1;
                for (int kk_i = 0; kk_i < nkk; ++kk_i) {
                    const int c_lo = swz64_fp8(row_a0, kk_i * 32) + 4 * t;
                    const int c_hi = swz64_fp8(row_a0, kk_i * 32 + 16) + 4 * t;
                    const uint32_t a0 = *(const uint32_t*) &s_x[k64][row_a0][c_lo];
                    const uint32_t a1 = *(const uint32_t*) &s_x[k64][row_a1][c_lo];
                    const uint32_t a2 = *(const uint32_t*) &s_x[k64][row_a0][c_hi];
                    const uint32_t a3 = *(const uint32_t*) &s_x[k64][row_a1][c_hi];
#pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        const int cr = j * 8 + g;
                        const uint32_t b0 = *(const uint32_t*) &s_wd[cr][c_lo];
                        const uint32_t b1 = *(const uint32_t*) &s_wd[cr][c_hi];
                        mma_fp8_f16_m16n8k32(d0[j], d1[j], a0, a1, a2, a3, b0, b1);
                    }
                }
            }
            __syncthreads();
        }
        if (warp_active) {
            if (tok0 >= 0) {
                float* dst = latout + (size_t) tok0 * N + c0;
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const __half2 h = *(const __half2*) &d0[j];
                    red_add_v2_f32(&dst[j * 8 + 2 * t], __low2float(h) * w0, __high2float(h) * w0);
                }
            }
            if (tok1 >= 0) {
                float* dst = latout + (size_t) tok1 * N + c0;
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const __half2 h = *(const __half2*) &d1[j];
                    red_add_v2_f32(&dst[j * 8 + 2 * t], __low2float(h) * w1, __high2float(h) * w1);
                }
            }
        }
    }
#endif
}
// BM=64 x BN=80 x BK=128 FP8->FP16 TC with LOP3 dequant + XOR-swizzled SMEM + swapXY (exact 2 tiles for N=160!)
__global__ void __launch_bounds__(256)
moe_q40_gu_fp8_bn80_kernel(const uint8_t* __restrict__ wbase, size_t stride, size_t tr_g, size_t tr_u, int K, int N,
                           float limit, const int* __restrict__ bounds, const int* __restrict__ tok,
                           const uint32_t* __restrict__ tiles, const int* __restrict__ d_ntiles,
                           const uint8_t* __restrict__ x8, const float* __restrict__ xsc, uint8_t* __restrict__ h8,
                           float h_prescale) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    const int tile_idx = (int) blockIdx.y;
    if (tile_idx >= *d_ntiles) return;
    const int c0 = (int) blockIdx.x * 80;
    if (c0 >= N) return;

    __shared__ __align__(16) uint8_t s_x[64][128];
    __shared__ __align__(16) uint8_t s_wg[80][128];
    __shared__ __align__(16) uint8_t s_wu[80][128];
    __shared__ int s_tok[64];

    const uint32_t td = tiles[tile_idx];
    const int e = (int) (td >> 16), r_tile = (int) (td & 0xffffu);
    const int lo = bounds[e], hi = bounds[e + 1];
    const int r0 = lo + r_tile * 64, nr = min(64, hi - r0);
    const int tid = (int) threadIdx.x, wp = tid >> 5, lane = tid & 31;
    const int wm = wp >> 1, wn = wp & 1;
    const int g = lane >> 2, t = lane & 3;

    if (tid < 64) s_tok[tid] = (tid < nr) ? tok[r0 + tid] : -1;
    __syncthreads();

    const int nkb = K / 32;
    const size_t rb = (size_t) nkb * 18;
    const uint8_t* wg = wbase + (size_t) e * stride + tr_g;
    const uint8_t* wu = wbase + (size_t) e * stride + tr_u;
    const float w_prescale = 8.0f, inv_w_prescale = 1.0f / 8.0f;

    uint32_t dg0[5] = {}, dg1[5] = {}, du0[5] = {}, du1[5] = {};
    const int row_a0 = wm * 16 + g, row_a1 = wm * 16 + g + 8;
    const bool warp_active = (wm * 16 < nr);

    for (int kb0 = 0; kb0 < nkb; kb0 += 4) {
        const int lr_base = tid >> 3, lc = (tid & 7) * 16;
#pragma unroll
        for (int it = 0; it < 2; ++it) {
            const int lr = lr_base + it * 32;
            const int sr = s_tok[lr];
            *(uint4*) &s_x[lr][swz128_fp8(lr, lc)] =
                (sr >= 0) ? *(const uint4*) (x8 + (size_t) sr * K + (size_t) kb0 * 32 + lc)
                          : make_uint4(0u, 0u, 0u, 0u);
        }
        {
            const int r = tid >> 2, kk = tid & 3;
            uint4 glo, ghi, ulo, uhi;
            dequant_q40_lop3_u4(wg + (size_t) (c0 + r) * rb + (size_t) (kb0 + kk) * 18, w_prescale, glo, ghi);
            dequant_q40_lop3_u4(wu + (size_t) (c0 + r) * rb + (size_t) (kb0 + kk) * 18, w_prescale, ulo, uhi);
            *(uint4*) &s_wg[r][swz128_fp8(r, kk * 32 + 0)] = glo;
            *(uint4*) &s_wg[r][swz128_fp8(r, kk * 32 + 16)] = ghi;
            *(uint4*) &s_wu[r][swz128_fp8(r, kk * 32 + 0)] = ulo;
            *(uint4*) &s_wu[r][swz128_fp8(r, kk * 32 + 16)] = uhi;
        }
        if (tid < 64) {
            const int r = 64 + (tid >> 2), kk = tid & 3;
            uint4 glo, ghi, ulo, uhi;
            dequant_q40_lop3_u4(wg + (size_t) (c0 + r) * rb + (size_t) (kb0 + kk) * 18, w_prescale, glo, ghi);
            dequant_q40_lop3_u4(wu + (size_t) (c0 + r) * rb + (size_t) (kb0 + kk) * 18, w_prescale, ulo, uhi);
            *(uint4*) &s_wg[r][swz128_fp8(r, kk * 32 + 0)] = glo;
            *(uint4*) &s_wg[r][swz128_fp8(r, kk * 32 + 16)] = ghi;
            *(uint4*) &s_wu[r][swz128_fp8(r, kk * 32 + 0)] = ulo;
            *(uint4*) &s_wu[r][swz128_fp8(r, kk * 32 + 16)] = uhi;
        }
        __syncthreads();

        if (warp_active) {
#pragma unroll
            for (int kk_i = 0; kk_i < 4; ++kk_i) {
                const int c_lo = swz128_fp8(row_a0, kk_i * 32) + 4 * t;
                const int c_hi = swz128_fp8(row_a0, kk_i * 32 + 16) + 4 * t;
                const uint32_t a0 = *(const uint32_t*) &s_x[row_a0][c_lo];
                const uint32_t a1 = *(const uint32_t*) &s_x[row_a1][c_lo];
                const uint32_t a2 = *(const uint32_t*) &s_x[row_a0][c_hi];
                const uint32_t a3 = *(const uint32_t*) &s_x[row_a1][c_hi];
#pragma unroll
                for (int j = 0; j < 5; ++j) {
                    const int cr = wn * 40 + j * 8 + g;
                    const uint32_t bg0 = *(const uint32_t*) &s_wg[cr][c_lo];
                    const uint32_t bg1 = *(const uint32_t*) &s_wg[cr][c_hi];
                    mma_fp8_f16_m16n8k32(dg0[j], dg1[j], a0, a1, a2, a3, bg0, bg1);
                    const uint32_t bu0 = *(const uint32_t*) &s_wu[cr][c_lo];
                    const uint32_t bu1 = *(const uint32_t*) &s_wu[cr][c_hi];
                    mma_fp8_f16_m16n8k32(du0[j], du1[j], a0, a1, a2, a3, bu0, bu1);
                }
            }
        }
        __syncthreads();
    }
    if (!warp_active) return;
    auto swiglu_c = [&](float gv, float uv) -> float {
        if (limit > 0.0f) {
            gv = fminf(gv, limit);
            uv = fminf(fmaxf(uv, -limit), limit);
        }
        return (gv / (1.0f + __expf(-gv))) * uv;
    };
    if (row_a0 < nr) {
        const float sc_in = xsc[s_tok[row_a0]] * inv_w_prescale;
        uint16_t* dst = (uint16_t*) (h8 + (size_t) (r0 + row_a0) * N + c0 + wn * 40);
#pragma unroll
        for (int j = 0; j < 5; ++j) {
            const __half2 hg = *(const __half2*) &dg0[j], hu = *(const __half2*) &du0[j];
            dst[j * 4 + t] = f2_to_fp8x2_hw(swiglu_c(__low2float(hg) * sc_in, __low2float(hu) * sc_in) * h_prescale,
                                            swiglu_c(__high2float(hg) * sc_in, __high2float(hu) * sc_in) * h_prescale);
        }
    }
    if (row_a1 < nr) {
        const float sc_in = xsc[s_tok[row_a1]] * inv_w_prescale;
        uint16_t* dst = (uint16_t*) (h8 + (size_t) (r0 + row_a1) * N + c0 + wn * 40);
#pragma unroll
        for (int j = 0; j < 5; ++j) {
            const __half2 hg = *(const __half2*) &dg1[j], hu = *(const __half2*) &du1[j];
            dst[j * 4 + t] = f2_to_fp8x2_hw(swiglu_c(__low2float(hg) * sc_in, __low2float(hu) * sc_in) * h_prescale,
                                            swiglu_c(__high2float(hg) * sc_in, __high2float(hu) * sc_in) * h_prescale);
        }
    }
#endif
}
// BM=128 x BN=64 x BK=64 FP8->FP16 TC MoE down + fused L2-atomic (15 KB SMEM -> 4 blocks/SM, 2x fewer weight reads!)
__global__ void __launch_bounds__(256)
moe_q40_down_fp8_atomic_bm128_kernel(const uint8_t* __restrict__ wbase, size_t stride, size_t tr_d, int K, int N,
                                     const int* __restrict__ bounds, const int* __restrict__ tok,
                                     const float* __restrict__ rw, const uint32_t* __restrict__ tiles,
                                     const int* __restrict__ d_ntiles, const uint8_t* __restrict__ h8,
                                     float inv_hscale, float* __restrict__ latout) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    const int tile_idx = (int) blockIdx.x;
    if (tile_idx >= *d_ntiles) return;
    const int c0 = (int) blockIdx.y * 64;
    if (c0 >= N) return;
    __shared__ uint8_t s_x[128][80];
    __shared__ uint8_t s_wd[64][80];
    __shared__ int s_tok[128];
    __shared__ float s_rw[128];

    const uint32_t td = tiles[tile_idx];
    const int e = (int) (td >> 16), r_tile = (int) (td & 0xffffu);
    const int lo = bounds[e], hi = bounds[e + 1];
    const int r0 = lo + r_tile * 128, nr = min(128, hi - r0);
    const int tid = threadIdx.x, wp = tid >> 5, lane = tid & 31;
    const int g = lane >> 2, t = lane & 3;
    if (tid < 128) {
        s_tok[tid] = (tid < nr) ? tok[r0 + tid] : -1;
        s_rw[tid] = (tid < nr) ? rw[r0 + tid] : 0.0f;
    }
    __syncthreads();

    const int nkb = K / 32;
    const size_t rb = (size_t) nkb * 18;
    const uint8_t* wd = wbase + (size_t) e * stride + tr_d;
    const float w_prescale = 8.0f, inv_scale = inv_hscale / 8.0f;

    uint32_t d0[8] = {}, d1[8] = {};
    const int row_a0 = wp * 16 + g, row_a1 = wp * 16 + g + 8;
    const bool warp_active = (wp * 16 < nr);

    for (int kb0 = 0; kb0 < nkb; kb0 += 2) {
        const int lr_b = tid >> 2, lc = (tid & 3) * 16;
        const bool has2 = (kb0 + 1 < nkb);
#pragma unroll
        for (int it = 0; it < 2; ++it) {
            const int lr = lr_b + it * 64;
            const bool valid = (lr < nr) && (has2 || lc < 32);
            *(uint4*) &s_x[lr][lc] = valid ? *(const uint4*) (h8 + (size_t) (r0 + lr) * K + (size_t) kb0 * 32 + lc)
                                           : make_uint4(0u, 0u, 0u, 0u);
        }
        const int r = tid >> 2, kk = (tid >> 1) & 1, hb = tid & 1;
        uint16_t* dst = (uint16_t*) (&s_wd[r][kk * 32]);
        if (c0 + r < N && (kk == 0 || has2)) {
            const uint8_t* blk = wd + (size_t) (c0 + r) * rb + (size_t) (kb0 + kk) * 18;
            const float d = __half2float(__ushort_as_half(*(const uint16_t*) blk)) * w_prescale;
            const uint16_t* hp = (const uint16_t*) (blk + 2 + hb * 8);
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                const uint32_t q = (uint32_t) hp[2 * i] | ((uint32_t) hp[2 * i + 1] << 16);
                dst[hb * 4 + 2 * i + 0] =
                    f2_to_fp8x2_hw((float) ((int) (q & 0xfu) - 8) * d, (float) ((int) ((q >> 8) & 0xfu) - 8) * d);
                dst[hb * 4 + 2 * i + 1] = f2_to_fp8x2_hw((float) ((int) ((q >> 16) & 0xfu) - 8) * d,
                                                         (float) ((int) ((q >> 24) & 0xfu) - 8) * d);
                dst[8 + hb * 4 + 2 * i + 0] = f2_to_fp8x2_hw((float) ((int) ((q >> 4) & 0xfu) - 8) * d,
                                                             (float) ((int) ((q >> 12) & 0xfu) - 8) * d);
                dst[8 + hb * 4 + 2 * i + 1] = f2_to_fp8x2_hw((float) ((int) ((q >> 20) & 0xfu) - 8) * d,
                                                             (float) ((int) ((q >> 28) & 0xfu) - 8) * d);
            }
        } else {
            ((uint4*) dst)[hb] = make_uint4(0, 0, 0, 0);
        }
        __syncthreads();
        if (warp_active) {
            const int nkk = has2 ? 2 : 1;
            for (int kk_i = 0; kk_i < nkk; ++kk_i) {
                const uint32_t a0 = *(const uint32_t*) &s_x[row_a0][kk_i * 32 + 4 * t];
                const uint32_t a1 = *(const uint32_t*) &s_x[row_a1][kk_i * 32 + 4 * t];
                const uint32_t a2 = *(const uint32_t*) &s_x[row_a0][kk_i * 32 + 16 + 4 * t];
                const uint32_t a3 = *(const uint32_t*) &s_x[row_a1][kk_i * 32 + 16 + 4 * t];
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const int cr = j * 8 + g;
                    const uint32_t b0 = *(const uint32_t*) &s_wd[cr][kk_i * 32 + 4 * t];
                    const uint32_t b1 = *(const uint32_t*) &s_wd[cr][kk_i * 32 + 16 + 4 * t];
                    mma_fp8_f16_m16n8k32(d0[j], d1[j], a0, a1, a2, a3, b0, b1);
                }
            }
        }
        __syncthreads();
    }
    if (!warp_active) return;
    if (row_a0 < nr) {
        const float w0 = s_rw[row_a0] * inv_scale;
        float* dst = latout + (size_t) s_tok[row_a0] * N + c0;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const __half2 h = *(const __half2*) &d0[j];
            atomicAdd(&dst[j * 8 + 2 * t], __low2float(h) * w0);
            atomicAdd(&dst[j * 8 + 2 * t + 1], __high2float(h) * w0);
        }
    }
    if (row_a1 < nr) {
        const float w1 = s_rw[row_a1] * inv_scale;
        float* dst = latout + (size_t) s_tok[row_a1] * N + c0;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const __half2 h = *(const __half2*) &d1[j];
            atomicAdd(&dst[j * 8 + 2 * t], __low2float(h) * w1);
            atomicAdd(&dst[j * 8 + 2 * t + 1], __high2float(h) * w1);
        }
    }
#endif
}
}   // namespace
#endif
void moe_q40_gu_fp8(const uint8_t* wbase, size_t stride, size_t tr_g, size_t tr_u, int K, int N, float limit,
                    const int* bounds, const int* tok, const uint32_t* tiles, const int* d_ntiles, int max_grid_x,
                    const uint8_t* x8, const float* xsc, uint8_t* h8, float h_prescale, bool f32_acc, cudaStream_t s) {
#if !defined(MAYA_USE_HIP)
    if (max_grid_x <= 0 || N <= 0) return;
    // Exact BN=80 tiling with LOP3 + XOR-swizzle + swapXY when N % 80 == 0 && N % 64 != 0 (e.g. N=160 -> 2 exact tiles!)
    static const bool bn80_on = !(std::getenv("HY4_MOE_BN80") && std::atoi(std::getenv("HY4_MOE_BN80")) == 0);
    if (bn80_on && !f32_acc && (N % 80) == 0 && (N % 64) != 0) {
        const dim3 grid((unsigned) (N / 80), (unsigned) max_grid_x);
        moe_q40_gu_fp8_bn80_kernel<<<grid, 256, 0, s>>>(wbase, stride, tr_g, tr_u, K, N, limit, bounds, tok, tiles,
                                                        d_ntiles, x8, xsc, h8, h_prescale);
    } else {
        const dim3 grid((unsigned) ((N + 63) / 64), (unsigned) max_grid_x);
        if (f32_acc)
            moe_q40_gu_fp8_kernel<true><<<grid, 256, 0, s>>>(wbase, stride, tr_g, tr_u, K, N, limit, bounds, tok, tiles,
                                                             d_ntiles, x8, xsc, h8, h_prescale);
        else
            moe_q40_gu_fp8_kernel<false><<<grid, 256, 0, s>>>(wbase, stride, tr_g, tr_u, K, N, limit, bounds, tok, tiles,
                                                              d_ntiles, x8, xsc, h8, h_prescale);
    }
    check("moe_q40_gu_fp8");
#else
    (void) wbase, (void) stride, (void) tr_g, (void) tr_u, (void) K, (void) N, (void) limit, (void) bounds, (void) tok,
        (void) tiles, (void) d_ntiles, (void) max_grid_x, (void) x8, (void) xsc, (void) h8, (void) h_prescale,
        (void) f32_acc, (void) s;
#endif
}
void moe_q40_down_fp8_atomic(const uint8_t* wbase, size_t stride, size_t tr_d, int K, int N, int T, const int* bounds,
                             const int* tok, const float* rw, const uint32_t* tiles, const int* d_ntiles,
                             int max_grid_x, const uint8_t* h8, float inv_hscale, float* latout, bool accumulate,
                             bool f32_acc, cudaStream_t s, bool use_bm128) {
#if !defined(MAYA_USE_HIP)
    if (T <= 0 || N <= 0) return;
    if (!accumulate) sm_zero_f32_buf(latout, (size_t) T * (size_t) N, s);
    if (max_grid_x <= 0) return;
    static const bool down_v2_on = !(std::getenv("HY4_MOE_DOWN_V2") && std::atoi(std::getenv("HY4_MOE_DOWN_V2")) == 0);
    const dim3 grid_xy((unsigned) ((N + 63) / 64), (unsigned) max_grid_x);
    const dim3 grid_bm128((unsigned) max_grid_x, (unsigned) ((N + 63) / 64));
    if (f32_acc)
        moe_q40_down_fp8_atomic_kernel<true><<<grid_xy, 128, 0, s>>>(wbase, stride, tr_d, K, N, bounds, tok, rw, tiles,
                                                                     d_ntiles, h8, inv_hscale, latout);
    else if (use_bm128)
        moe_q40_down_fp8_atomic_bm128_kernel<<<grid_bm128, 256, 0, s>>>(wbase, stride, tr_d, K, N, bounds, tok, rw,
                                                                        tiles, d_ntiles, h8, inv_hscale, latout);
    else if (down_v2_on && K > 0 && K <= 192 && (K & 31) == 0 && (N & 63) == 0) {
        const dim3 grid_n4((unsigned) ((N + 255) / 256), (unsigned) max_grid_x);
        moe_q40_down_fp8_atomic_multiN_kernel<4><<<grid_n4, 128, 0, s>>>(wbase, stride, tr_d, K, N, bounds, tok, rw,
                                                                         tiles, d_ntiles, h8, inv_hscale, latout);
    } else
        moe_q40_down_fp8_atomic_kernel<false><<<grid_xy, 128, 0, s>>>(wbase, stride, tr_d, K, N, bounds, tok, rw, tiles,
                                                                      d_ntiles, h8, inv_hscale, latout);
    check("moe_q40_down_fp8_atomic");
#else
    (void) wbase, (void) stride, (void) tr_d, (void) K, (void) N, (void) T, (void) bounds, (void) tok, (void) rw,
        (void) tiles, (void) d_ntiles, (void) max_grid_x, (void) h8, (void) inv_hscale, (void) latout,
        (void) accumulate, (void) f32_acc, (void) s, (void) use_bm128;
#endif
}
namespace {
constexpr unsigned long long kWaitLimitNs = 60ull * 1000000000ull;
__device__ unsigned g_wait_timeouts = 0;
// thread 0 of the block waits for *flag >= v (wrapping); every thread after it
__device__ __forceinline__ unsigned ld_flag_acq_sys(const unsigned* flag) {
#if !defined(MAYA_USE_HIP) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    unsigned val;
    asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(val) : "l"(flag) : "memory");
    return val;
#else
    return *(volatile const unsigned*) flag;
#endif
}
__device__ __forceinline__ void st_flag_rel_sys(unsigned* flag, unsigned tv) {
#if !defined(MAYA_USE_HIP) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    asm volatile("st.release.sys.global.u32 [%0], %1;" :: "l"(flag), "r"(tv) : "memory");
#else
    __threadfence_system();
    *(volatile unsigned*) flag = tv;
    __threadfence_system();
#endif
}
__device__ __forceinline__ void wait_for(const unsigned* flag, unsigned v) {
    if (threadIdx.x == 0) {
        const unsigned long long t0 = maya::kernels::clock_ns();
        unsigned spin = 0u;
        while ((int) (ld_flag_acq_sys(flag) - v) < 0) {
            __nanosleep(64);
            if ((++spin & 0xfffu) == 0u && maya::kernels::clock_ns() - t0 > kWaitLimitNs) {
                atomicAdd(&g_wait_timeouts, 1u);
                break;
            }
        }
    }
    __syncthreads();
#if defined(MAYA_USE_HIP) || !defined(__CUDA_ARCH__) || __CUDA_ARCH__ < 700
    __threadfence_system();
#endif
}
}  // namespace
__global__ void publish_kernel(const float4* __restrict__ src, float4* dst, size_t n4, unsigned* counter, unsigned* flag,
                               unsigned v, const float4* __restrict__ plus, const unsigned* v_base) {
    // (plus: src + plus goes out - add_kernel's sums, value by value, without their launch)
    for (size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x; i < n4; i += (size_t) gridDim.x * blockDim.x) {
        float4 a = src[i];
        if (plus != nullptr) {
            const float4 b = plus[i];
            a.x += b.x;
            a.y += b.y;
            a.z += b.z;
            a.w += b.w;
        }
        dst[i] = a;
    }
    __threadfence_system();
    __syncthreads();
    __shared__ bool last;
    if (threadIdx.x == 0) last = atomicAdd(counter, 1u) == gridDim.x - 1;
    __syncthreads();
    if (last && threadIdx.x == 0) {
        const unsigned tv = v_base ? (*v_base + v) : v;
        *counter = 0u;
        st_flag_rel_sys(flag, tv);
    }
}
__device__ __forceinline__ uint16_t f32_to_bf16_rn(float f) {
    uint32_t u = __float_as_uint(f);
    uint32_t lsb = (u >> 16) & 1u;
    u += 0x7fffu + lsb;
    return (uint16_t) (u >> 16);
}
__global__ void publish_bf16_kernel(const float4* __restrict__ src, uint4* dst, size_t n8, unsigned* counter,
                                    unsigned* flag, unsigned v, const float4* __restrict__ plus,
                                    const unsigned* v_base) {
    for (size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x; i < n8; i += (size_t) gridDim.x * blockDim.x) {
        float4 a0 = src[2 * i], a1 = src[2 * i + 1];
        if (plus != nullptr) {
            const float4 b0 = plus[2 * i], b1 = plus[2 * i + 1];
            a0.x += b0.x; a0.y += b0.y; a0.z += b0.z; a0.w += b0.w;
            a1.x += b1.x; a1.y += b1.y; a1.z += b1.z; a1.w += b1.w;
        }
        uint4 p;
        p.x = (uint32_t) f32_to_bf16_rn(a0.x) | ((uint32_t) f32_to_bf16_rn(a0.y) << 16);
        p.y = (uint32_t) f32_to_bf16_rn(a0.z) | ((uint32_t) f32_to_bf16_rn(a0.w) << 16);
        p.z = (uint32_t) f32_to_bf16_rn(a1.x) | ((uint32_t) f32_to_bf16_rn(a1.y) << 16);
        p.w = (uint32_t) f32_to_bf16_rn(a1.z) | ((uint32_t) f32_to_bf16_rn(a1.w) << 16);
        dst[i] = p;
    }
    __threadfence_system();
    __syncthreads();
    __shared__ bool last;
    if (threadIdx.x == 0) last = atomicAdd(counter, 1u) == gridDim.x - 1;
    __syncthreads();
    if (last && threadIdx.x == 0) {
        const unsigned tv = v_base ? (*v_base + v) : v;
        *counter = 0u;
        st_flag_rel_sys(flag, tv);
    }
}
__global__ void wait_pull_bf16_kernel(const unsigned* flag, unsigned v, float4* __restrict__ dst, const float4* src,
                                      size_t n8, const unsigned* v_base) {
    wait_for(flag, v_base ? (*v_base + v) : v);
    for (size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x; i < n8; i += (size_t) gridDim.x * blockDim.x) {
        const float4 raw = maya::kernels::ld_fresh_v(src + i);
        const uint32_t px = __float_as_uint(raw.x), py = __float_as_uint(raw.y);
        const uint32_t pz = __float_as_uint(raw.z), pw = __float_as_uint(raw.w);
        float4 a0, a1;
        a0.x = __uint_as_float((px & 0xffffu) << 16);
        a0.y = __uint_as_float(px & 0xffff0000u);
        a0.z = __uint_as_float((py & 0xffffu) << 16);
        a0.w = __uint_as_float(py & 0xffff0000u);
        a1.x = __uint_as_float((pz & 0xffffu) << 16);
        a1.y = __uint_as_float(pz & 0xffff0000u);
        a1.z = __uint_as_float((pw & 0xffffu) << 16);
        a1.w = __uint_as_float(pw & 0xffff0000u);
        dst[2 * i] = a0;
        dst[2 * i + 1] = a1;
    }
}
__global__ void wait_pull_kernel(const unsigned* flag, unsigned v, float4* __restrict__ dst, const float4* src,
                                 size_t n4, const unsigned* v_base) {
    wait_for(flag, v_base ? (*v_base + v) : v);
    for (size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x; i < n4; i += (size_t) gridDim.x * blockDim.x)
        dst[i] = maya::kernels::ld_fresh_v(src + i);
}
__global__ void wait_pull_bytes_kernel(const unsigned* flag, unsigned v, uint8_t* __restrict__ dst,
                                       const uint8_t* src, size_t bytes, const unsigned* v_base) {
    wait_for(flag, v_base ? (*v_base + v) : v);
    const size_t n16 = ((((uintptr_t) dst | (uintptr_t) src) & 15u) == 0u) ? (bytes >> 4) : 0;
    float4* d4 = (float4*) dst;
    const float4* s4 = (const float4*) src;
    for (size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x; i < n16; i += (size_t) gridDim.x * blockDim.x)
        d4[i] = maya::kernels::ld_fresh_v(s4 + i);
    for (size_t i = (n16 << 4) + (size_t) blockIdx.x * blockDim.x + threadIdx.x; i < bytes;
         i += (size_t) gridDim.x * blockDim.x)
        dst[i] = *(volatile const uint8_t*) (src + i);
}
__global__ void wait_flag_kernel(const unsigned* flag, unsigned v, const unsigned* v_base) {
    wait_for(flag, v_base ? (*v_base + v) : v);
}
// (the ranges' lines in turn, every thread a line a step: the first ranges' come first)
__global__ void __launch_bounds__(256) prefetch_kernel(const Prefetch j, unsigned* sink) {
    const uint32_t nt = gridDim.x * blockDim.x, total = j.pre[j.n];
    uint32_t acc = 0;
    int r = 0;
    for (uint32_t l = blockIdx.x * blockDim.x + threadIdx.x; l < total; l += nt) {
        while (l >= j.pre[r + 1]) ++r;
        acc ^= *(const uint32_t*) (j.p[r] + (size_t) (l - j.pre[r]) * 32);
    }
    if (acc == 0x9e3779b9u) *sink = acc;   // (the loads kept: a value no data is expected to make)
}
__global__ void set_flag_kernel(unsigned* flag, unsigned v, const unsigned* v_base) {
    const unsigned tv = v_base ? (*v_base + v) : v;
    __threadfence_system();
    *(volatile unsigned*) flag = tv;
    __threadfence_system();
}
void submit(cudaStream_t s) {
#if defined(_WIN32) && defined(MAYA_USE_HIP)
    static const bool on = [] {
        const char* v = std::getenv("HY4_WIN_SUBMIT");
        return v == nullptr || std::atoi(v) != 0;
    }();
    if (on) {
        (void) cudaStreamQuery(s);
        (void) cudaGetLastError();   // (cudaErrorNotReady: the work is queued, not an error)
    }
#else
    (void) s;
#endif
}
// (a few tokens' rows go through the kernels; a prompt chunk's through the copy engines, the flag after them.  Both
//  end with submit: the host's summing threads and the other GPUs spin on the flag - #303's hang on maya-ds4 was a
//  flag whose writer had never been submitted)
constexpr size_t kViaKernel = 64 * 1024;
// (the read-back kernel's blocks at most: 3 - 768 threads, a token's 768 loads of 16 bytes one each, a window of four's
//  four each.  More blocks read a window's sum more slowly: 8 blocks about 1% slower over four prompts on eight RTX
//  5060 Ti; fewer than a token's 3 read one token's sum 5% slower.  HY4_PULL_BLOCKS: another count)
static size_t pull_blocks() {
    static const size_t v = std::getenv("HY4_PULL_BLOCKS") ? (size_t) std::atoll(std::getenv("HY4_PULL_BLOCKS")) : 3;
    return std::max<size_t>(1, v);
}
void publish(const float* src, float* dst, size_t n, unsigned* counter, unsigned* flag, unsigned v, cudaStream_t s,
             const float* plus, const unsigned* v_base) {
    if (n % 4) {
        std::fprintf(stderr, "maya-hy4 publish: %zu values (a multiple of 4 expected)\n", n);
        g_err.fetch_add(1);
        return;
    }
    if (n > kViaKernel) {
        if (plus != nullptr)   // (the copy engine takes the buffer as it is: the addend added first)
            add_kernel<<<(unsigned) ((n + 255) / 256), 256, 0, s>>>(const_cast<float*>(src), plus, n);
        if (cudaMemcpyAsync(dst, src, n * sizeof(float), cudaMemcpyDeviceToHost, s) != cudaSuccess) {
            std::fprintf(stderr, "maya-hy4 publish: the copy failed\n");
            g_err.fetch_add(1);
            return;
        }
        set_flag_kernel<<<1, 1, 0, s>>>(flag, v, v_base);
        check("publish");
        submit(s);
        return;
    }
    const size_t n4 = n / 4;
    // (3 blocks at most, as the read-back's: a window's partial went out on up to 16 - measured equal or about 1%
    //  slower on eight RTX 5060 Ti.  HY4_PUB_BLOCKS: another count)
    static const size_t pub_blocks = std::getenv("HY4_PUB_BLOCKS") ? (size_t) std::atoll(std::getenv("HY4_PUB_BLOCKS")) : 3;
    const int blocks = (int) std::max<size_t>(1, std::min<size_t>(std::max<size_t>(1, pub_blocks), (n4 + 255) / 256));
    publish_kernel<<<blocks, 256, 0, s>>>((const float4*) src, (float4*) dst, n4, counter, flag, v, (const float4*) plus,
                                          v_base);
    check("publish");
    submit(s);
}
void publish_bf16(const float* src, uint16_t* dst, size_t n, unsigned* counter, unsigned* flag, unsigned v,
                  cudaStream_t s, const float* plus, const unsigned* v_base) {
    if (n % 8) {
        std::fprintf(stderr, "maya-hy4 publish_bf16: %zu values (a multiple of 8 expected)\n", n);
        g_err.fetch_add(1);
        return;
    }
    const size_t n8 = n / 8;
    static const size_t pub_blocks = std::getenv("HY4_PUB_BLOCKS") ? (size_t) std::atoll(std::getenv("HY4_PUB_BLOCKS")) : 3;
    const int blocks = (int) std::max<size_t>(1, std::min<size_t>(std::max<size_t>(1, pub_blocks), (n8 + 255) / 256));
    publish_bf16_kernel<<<blocks, 256, 0, s>>>((const float4*) src, (uint4*) dst, n8, counter, flag, v,
                                               (const float4*) plus, v_base);
    check("publish_bf16");
    submit(s);
}
void prefetch(const Prefetch& j, unsigned* sink, cudaStream_t s, int max_blocks, int lines) {
    if (j.n <= 0 || j.pre[j.n] == 0) return;
    // (a thread a few lines: 16 thousand threads and more read 5 MB at the memory's speed, 4 thousand at half of it;
    //  lines 1: a small job's - a thread a line where the blocks allow, each line a memory trip the thread waits for)
    const unsigned blocks = (unsigned) std::max<uint32_t>(
        lines > 1 ? 8 : 1, std::min<uint32_t>(max_blocks > 0 ? (uint32_t) max_blocks : 128u,
                                             (j.pre[j.n] + 256 * (uint32_t) lines - 1) / (256 * (uint32_t) lines)));
    prefetch_kernel<<<blocks, 256, 0, s>>>(j, sink);
    check("prefetch");
}
void wait_pull(const unsigned* flag, unsigned v, float* dst, const float* src, size_t n, cudaStream_t s,
               const unsigned* v_base) {
    if (n % 4) {
        std::fprintf(stderr, "maya-hy4 wait_pull: %zu values (a multiple of 4 expected)\n", n);
        g_err.fetch_add(1);
        return;
    }
    if (n > kViaKernel) {
        wait_flag_kernel<<<1, 32, 0, s>>>(flag, v, v_base);
        if (cudaMemcpyAsync(dst, src, n * sizeof(float), cudaMemcpyHostToDevice, s) != cudaSuccess) {
            std::fprintf(stderr, "maya-hy4 wait_pull: the copy failed\n");
            g_err.fetch_add(1);
        }
        check("wait_pull");
        return;
    }
    const size_t n4 = n / 4;
    const int blocks = (int) std::max<size_t>(1, std::min<size_t>(pull_blocks(), (n4 + 255) / 256));
    wait_pull_kernel<<<blocks, 256, 0, s>>>(flag, v, (float4*) dst, (const float4*) src, n4, v_base);
    check("wait_pull");
}
void wait_pull_bytes(const unsigned* flag, unsigned v, uint8_t* dst, const uint8_t* src, size_t bytes, cudaStream_t s,
                     const unsigned* v_base) {
    if (bytes == 0) {
        wait_flag_kernel<<<1, 32, 0, s>>>(flag, v, v_base);
        check("wait_pull_bytes");
        return;
    }
    const size_t n16 = (bytes + 15) >> 4;
    const int blocks = (int) std::max<size_t>(1, std::min<size_t>(pull_blocks(), (n16 + 255) / 256));
    wait_pull_bytes_kernel<<<blocks, 256, 0, s>>>(flag, v, dst, src, bytes, v_base);
    check("wait_pull_bytes");
}
void wait_pull_bf16(const unsigned* flag, unsigned v, float* dst, const uint16_t* src, size_t n, cudaStream_t s,
                    const unsigned* v_base) {
    if (n % 8) {
        std::fprintf(stderr, "maya-hy4 wait_pull_bf16: %zu values (a multiple of 8 expected)\n", n);
        g_err.fetch_add(1);
        return;
    }
    const size_t n8 = n / 8;
    const int blocks = (int) std::max<size_t>(1, std::min<size_t>(pull_blocks(), (n8 + 255) / 256));
    wait_pull_bf16_kernel<<<blocks, 256, 0, s>>>(flag, v, (float4*) dst, (const float4*) src, n8, v_base);
    check("wait_pull_bf16");
}
__device__ __forceinline__ void p2p_wait_spin(const unsigned* flag, unsigned tv, unsigned sleep_ns) {
    const unsigned long long t0 = maya::kernels::clock_ns();
    unsigned spin = 0u;
    while ((int) (ld_flag_acq_sys(flag) - tv) < 0) {
        if (sleep_ns > 0u) __nanosleep(sleep_ns);
        if ((++spin & 0xfffu) == 0u && maya::kernels::clock_ns() - t0 > kWaitLimitNs) {
            atomicAdd(&g_wait_timeouts, 1u);
            break;
        }
    }
}
template <int WPP>
__global__ void __launch_bounds__(WPP * 256)
p2p_rs_ag_bf16_kernel(int me, int n_peers, float* __restrict__ buf, int n, P2PArgs a, unsigned v,
                      const float* __restrict__ plus, const uint16_t* __restrict__ h_part, const unsigned* h_flag,
                      const unsigned* v_base) {
    const unsigned tv = v_base ? (*v_base + v) : v;
    const size_t slot_off = (size_t) (tv & 1u) * a.slot_elems;
    const int tid = threadIdx.x, wp = tid >> 5, lane = tid & 31;
    const int grp = (WPP == 1) ? wp : (wp / WPP);
    const int subw = (WPP == 1) ? 0 : (wp - grp * WPP);
    const int p = (WPP == 1) ? grp : ((me + grp) % n_peers);
    const int slice = n / n_peers;
    const int slice8 = slice >> 3;
    // Phase 1: Reduce-Scatter - rotated peer mapping (me + grp) % n_peers avoids N-to-1 PCIe receiver incast
    if (grp < n_peers) {
        const float4* s4 = (const float4*) (buf + (size_t) p * slice);
        const float4* pl4 = plus ? (const float4*) (plus + (size_t) p * slice) : nullptr;
        uint4* d4 = (uint4*) (a.rs_buf[p] + slot_off + (size_t) me * slice);
        for (int i = subw * 32 + lane; i < slice8; i += WPP * 32) {
            float4 v0 = s4[2 * i], v1 = s4[2 * i + 1];
            if (pl4 != nullptr) {
                const float4 b0 = pl4[2 * i], b1 = pl4[2 * i + 1];
                v0.x += b0.x; v0.y += b0.y; v0.z += b0.z; v0.w += b0.w;
                v1.x += b1.x; v1.y += b1.y; v1.z += b1.z; v1.w += b1.w;
            }
            uint4 pk;
            pk.x = (uint32_t) f32_to_bf16_rn(v0.x) | ((uint32_t) f32_to_bf16_rn(v0.y) << 16);
            pk.y = (uint32_t) f32_to_bf16_rn(v0.z) | ((uint32_t) f32_to_bf16_rn(v0.w) << 16);
            pk.z = (uint32_t) f32_to_bf16_rn(v1.x) | ((uint32_t) f32_to_bf16_rn(v1.y) << 16);
            pk.w = (uint32_t) f32_to_bf16_rn(v1.z) | ((uint32_t) f32_to_bf16_rn(v1.w) << 16);
            d4[i] = pk;
        }
    }
    if constexpr (WPP == 1) {
        if (grp < n_peers) {
            __threadfence_system();
            __syncwarp();
            if (lane == 0) st_flag_rel_sys(&a.rs_flg[p][me], tv);
        }
    } else {
        __threadfence_system();
        __syncthreads();
        if (tid < n_peers) st_flag_rel_sys(&a.rs_flg[(me + tid) % n_peers][me], tv);
    }
    if (tid < n_peers) {
        p2p_wait_spin(&a.rs_flg[me][tid], tv, 32u);
    } else if (tid == n_peers && h_flag != nullptr) {
        p2p_wait_spin(h_flag, tv, 64u);
    }
    __syncthreads();
    // Phase 2: Reduce my slice across all peers (+ optional pinned host Helper slice) into local ag_buf[me]
    const uint16_t* my_rs = a.rs_buf[me] + slot_off;
    uint4* my_ag = (uint4*) (a.ag_buf[me] + slot_off + (size_t) me * slice);
    const float4* h_sl4 = h_part ? (const float4*) (h_part + (size_t) me * slice) : nullptr;
    for (int i = tid; i < slice8; i += (int) blockDim.x) {
        float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
        float acc4 = 0.0f, acc5 = 0.0f, acc6 = 0.0f, acc7 = 0.0f;
        for (int q = 0; q < n_peers; ++q) {
            const uint4 pk = ((const uint4*) (my_rs + (size_t) q * slice))[i];
            acc0 += __uint_as_float((pk.x & 0xffffu) << 16);
            acc1 += __uint_as_float(pk.x & 0xffff0000u);
            acc2 += __uint_as_float((pk.y & 0xffffu) << 16);
            acc3 += __uint_as_float(pk.y & 0xffff0000u);
            acc4 += __uint_as_float((pk.z & 0xffffu) << 16);
            acc5 += __uint_as_float(pk.z & 0xffff0000u);
            acc6 += __uint_as_float((pk.w & 0xffffu) << 16);
            acc7 += __uint_as_float(pk.w & 0xffff0000u);
        }
        if (h_sl4 != nullptr) {
            const float4 raw = maya::kernels::ld_fresh_v(h_sl4 + i);
            const uint32_t px = __float_as_uint(raw.x), py = __float_as_uint(raw.y);
            const uint32_t pz = __float_as_uint(raw.z), pw = __float_as_uint(raw.w);
            acc0 += __uint_as_float((px & 0xffffu) << 16);
            acc1 += __uint_as_float(px & 0xffff0000u);
            acc2 += __uint_as_float((py & 0xffffu) << 16);
            acc3 += __uint_as_float(py & 0xffff0000u);
            acc4 += __uint_as_float((pz & 0xffffu) << 16);
            acc5 += __uint_as_float(pz & 0xffff0000u);
            acc6 += __uint_as_float((pw & 0xffffu) << 16);
            acc7 += __uint_as_float(pw & 0xffff0000u);
        }
        uint4 out;
        out.x = (uint32_t) f32_to_bf16_rn(acc0) | ((uint32_t) f32_to_bf16_rn(acc1) << 16);
        out.y = (uint32_t) f32_to_bf16_rn(acc2) | ((uint32_t) f32_to_bf16_rn(acc3) << 16);
        out.z = (uint32_t) f32_to_bf16_rn(acc4) | ((uint32_t) f32_to_bf16_rn(acc5) << 16);
        out.w = (uint32_t) f32_to_bf16_rn(acc6) | ((uint32_t) f32_to_bf16_rn(acc7) << 16);
        my_ag[i] = out;
    }
    __syncthreads();
    // Phase 3: All-Gather - rotated peer broadcast
    if (grp < n_peers && p != me) {
        uint4* d4 = (uint4*) (a.ag_buf[p] + slot_off + (size_t) me * slice);
        for (int i = subw * 32 + lane; i < slice8; i += WPP * 32) d4[i] = my_ag[i];
    }
    if constexpr (WPP == 1) {
        if (grp < n_peers) {
            if (p != me) __threadfence_system();
            __syncwarp();
            if (lane == 0) st_flag_rel_sys(&a.ag_flg[p][me], tv);
        }
    } else {
        __threadfence_system();
        __syncthreads();
        if (tid < n_peers) st_flag_rel_sys(&a.ag_flg[(me + tid) % n_peers][me], tv);
    }
    if (tid < n_peers) p2p_wait_spin(&a.ag_flg[me][tid], tv, 32u);
    __syncthreads();
    // Unpack full reduced vector from local ag_buf[me] into buf (in place)
    const uint4* ag4 = (const uint4*) (a.ag_buf[me] + slot_off);
    float4* dst4 = (float4*) buf;
    const int n8 = n >> 3;
    for (int i = tid; i < n8; i += (int) blockDim.x) {
        const uint4 pk = ag4[i];
        dst4[2 * i] = make_float4(__uint_as_float((pk.x & 0xffffu) << 16), __uint_as_float(pk.x & 0xffff0000u),
                                  __uint_as_float((pk.y & 0xffffu) << 16), __uint_as_float(pk.y & 0xffff0000u));
        dst4[2 * i + 1] = make_float4(__uint_as_float((pk.z & 0xffffu) << 16), __uint_as_float(pk.z & 0xffff0000u),
                                      __uint_as_float((pk.w & 0xffffu) << 16), __uint_as_float(pk.w & 0xffff0000u));
    }
}
// Single-hop Direct All-to-All P2P AllReduce in BF16 for small payloads (e.g. T=1 decode, n=3072 -> 6 KB/peer):
// Cuts 2 PCIe P2P barriers (RS + AG = 168 barriers/token) in half to 1 barrier (84 barriers/token) on PCIe-connected
// GPUs while keeping exact rank-order (0..n_peers-1) FP32 reduction across all ranks and only 1 BF16 rounding.
template <int MAX_N8>
__global__ void __launch_bounds__(256)
p2p_a2a_bf16_kernel(int me, int n_peers, float* __restrict__ buf, int n, P2PArgs a, unsigned v,
                    const float* __restrict__ plus, const uint16_t* __restrict__ h_part, const unsigned* h_flag,
                    const unsigned* v_base) {
    __shared__ uint4 local_pk[MAX_N8];   // 8 KB for n<=4096 (T=1), 32 KB for n<=16384 (T=2..4)
    const unsigned tv = v_base ? (*v_base + v) : v;
    const size_t slot_off = (size_t) (tv & 1u) * a.slot_elems;
    const int tid = (int) threadIdx.x, wp = tid >> 5, lane = tid & 31;
    const int n8 = n >> 3;
    // Stage own BF16 payload once into shared memory (zero self global-memory round-trip)
    const float4* s4 = (const float4*) buf;
    const float4* pl4 = (const float4*) plus;
    for (int i = tid; i < n8; i += 256) {
        float4 v0 = s4[2 * i], v1 = s4[2 * i + 1];
        if (pl4 != nullptr) {
            const float4 b0 = pl4[2 * i], b1 = pl4[2 * i + 1];
            v0.x += b0.x; v0.y += b0.y; v0.z += b0.z; v0.w += b0.w;
            v1.x += b1.x; v1.y += b1.y; v1.z += b1.z; v1.w += b1.w;
        }
        uint4 pk;
        pk.x = (uint32_t) f32_to_bf16_rn(v0.x) | ((uint32_t) f32_to_bf16_rn(v0.y) << 16);
        pk.y = (uint32_t) f32_to_bf16_rn(v0.z) | ((uint32_t) f32_to_bf16_rn(v0.w) << 16);
        pk.z = (uint32_t) f32_to_bf16_rn(v1.x) | ((uint32_t) f32_to_bf16_rn(v1.y) << 16);
        pk.w = (uint32_t) f32_to_bf16_rn(v1.z) | ((uint32_t) f32_to_bf16_rn(v1.w) << 16);
        local_pk[i] = pk;
    }
    __syncthreads();
    // Phase 1 (only P2P hop): broadcast full payload to all remote peers in parallel (rotated to avoid PCIe incast)
    const int n_rem = n_peers - 1;
    const int wpp = 8 / n_rem;   // n_peers=2: 8 warps, 3: 4 warps/peer, 4: 2 warps/peer
    const int grp = wp / wpp;
    const int subw = wp - grp * wpp;
    if (grp < n_rem) {
        const int p = (me + 1 + grp) % n_peers;
        uint4* d4 = (uint4*) (a.rs_buf[p] + slot_off + (size_t) me * n);
        for (int i = subw * 32 + lane; i < n8; i += wpp * 32) d4[i] = local_pk[i];
    }
    __threadfence_system();
    __syncthreads();
    if (tid < n_rem) {
        const int p = (me + 1 + tid) % n_peers;
        st_flag_rel_sys(&a.rs_flg[p][me], tv);
    }
    __syncthreads();
    if (tid < n_rem) {
        const int p = (me + 1 + tid) % n_peers;
        p2p_wait_spin(&a.rs_flg[me][p], tv, 8u);
    } else if (tid == n_rem && h_flag != nullptr) {
        p2p_wait_spin(h_flag, tv, 32u);
    }
    __syncthreads();
    // Phase 2: local FP32 reduction in fixed rank order 0..n_peers-1 (bit-identical across every rank)
    const uint16_t* my_rs = a.rs_buf[me] + slot_off;
    const float4* h_sl4 = (const float4*) h_part;
    float4* dst4 = (float4*) buf;
    for (int i = tid; i < n8; i += 256) {
        float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
        float acc4 = 0.0f, acc5 = 0.0f, acc6 = 0.0f, acc7 = 0.0f;
        for (int q = 0; q < n_peers; ++q) {
            const uint4 pk = (q == me) ? local_pk[i] : ((const uint4*) (my_rs + (size_t) q * n))[i];
            acc0 += __uint_as_float((pk.x & 0xffffu) << 16);
            acc1 += __uint_as_float(pk.x & 0xffff0000u);
            acc2 += __uint_as_float((pk.y & 0xffffu) << 16);
            acc3 += __uint_as_float(pk.y & 0xffff0000u);
            acc4 += __uint_as_float((pk.z & 0xffffu) << 16);
            acc5 += __uint_as_float(pk.z & 0xffff0000u);
            acc6 += __uint_as_float((pk.w & 0xffffu) << 16);
            acc7 += __uint_as_float(pk.w & 0xffff0000u);
        }
        if (h_sl4 != nullptr) {
            const float4 raw = maya::kernels::ld_fresh_v(h_sl4 + i);
            const uint32_t px = __float_as_uint(raw.x), py = __float_as_uint(raw.y);
            const uint32_t pz = __float_as_uint(raw.z), pw = __float_as_uint(raw.w);
            acc0 += __uint_as_float((px & 0xffffu) << 16);
            acc1 += __uint_as_float(px & 0xffff0000u);
            acc2 += __uint_as_float((py & 0xffffu) << 16);
            acc3 += __uint_as_float(py & 0xffff0000u);
            acc4 += __uint_as_float((pz & 0xffffu) << 16);
            acc5 += __uint_as_float(pz & 0xffff0000u);
            acc6 += __uint_as_float((pw & 0xffffu) << 16);
            acc7 += __uint_as_float(pw & 0xffff0000u);
        }
        dst4[2 * i] = make_float4(acc0, acc1, acc2, acc3);
        dst4[2 * i + 1] = make_float4(acc4, acc5, acc6, acc7);
    }
}
void p2p_rs_ag_bf16(int me, int n_peers, float* buf, size_t n, const P2PArgs& a, unsigned v, cudaStream_t s,
                    const float* plus, const uint16_t* h_part, const unsigned* h_flag, const unsigned* v_base) {
    if (n_peers < 2 || n_peers > 8 || (n % (size_t) (n_peers * 8)) != 0 || n > a.slot_elems) {
        std::fprintf(stderr, "maya-hy4 p2p_rs_ag_bf16: invalid shape n=%zu peers=%d slot=%zu\n", n, n_peers,
                     a.slot_elems);
        g_err.fetch_add(1);
        return;
    }
    static const bool a2a_on = !(std::getenv("HY4_TP_P2P_A2A") && std::atoi(std::getenv("HY4_TP_P2P_A2A")) == 0);
    if (a2a_on && n_peers <= 4 && n <= 16384 && n * (size_t) n_peers <= a.slot_elems) {
        if (n <= 4096)
            p2p_a2a_bf16_kernel<512><<<1, 256, 0, s>>>(me, n_peers, buf, (int) n, a, v, plus, h_part, h_flag, v_base);
        else
            p2p_a2a_bf16_kernel<2048><<<1, 256, 0, s>>>(me, n_peers, buf, (int) n, a, v, plus, h_part, h_flag, v_base);
        check("p2p_a2a_bf16");
        submit(s);
        return;
    }
    const size_t slice8 = (n / (size_t) n_peers) >> 3;
    if (slice8 >= 200) {
        p2p_rs_ag_bf16_kernel<4><<<1, (unsigned) (n_peers * 128), 0, s>>>(
            me, n_peers, buf, (int) n, a, v, plus, h_part, h_flag, v_base);
    } else {
        p2p_rs_ag_bf16_kernel<1><<<1, (unsigned) std::max(256, n_peers * 32), 0, s>>>(
            me, n_peers, buf, (int) n, a, v, plus, h_part, h_flag, v_base);
    }
    check("p2p_rs_ag_bf16");
    submit(s);
}
void wait_flag(const unsigned* flag, unsigned v, cudaStream_t s, const unsigned* v_base) {
    wait_flag_kernel<<<1, 32, 0, s>>>(flag, v, v_base);
    check("wait_flag");
}
void set_flag(unsigned* flag, unsigned v, cudaStream_t s, const unsigned* v_base) {
    set_flag_kernel<<<1, 1, 0, s>>>(flag, v, v_base);
    check("set_flag");
    submit(s);   // (the host's summing threads spin on it)
}
__global__ void pack3_kernel(const unsigned* a, size_t na, const unsigned* b, size_t nb, const unsigned* c, size_t nc,
                             unsigned* dst, int split) {
    const size_t n = na + nb + nc;
    for (size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t) gridDim.x * blockDim.x) {
        const unsigned* src = i < na ? a + i : i < na + nb ? b + (i - na) : c + (i - na - nb);
        if (!split) dst[i] = *src;
        else *(unsigned*) src = dst[i];
    }
}
void pack3(const void* a, size_t na, const void* b, size_t nb, const void* c, size_t nc, void* dst, cudaStream_t s) {
    const size_t n = na + nb + nc;
    pack3_kernel<<<(unsigned) std::max<size_t>(1, std::min<size_t>(1024, (n + 255) / 256)), 256, 0, s>>>(
        (const unsigned*) a, na, (const unsigned*) b, nb, (const unsigned*) c, nc, (unsigned*) dst, 0);
    check("pack3");
}
void split3(const void* src, void* a, size_t na, void* b, size_t nb, void* c, size_t nc, cudaStream_t s) {
    const size_t n = na + nb + nc;
    pack3_kernel<<<(unsigned) std::max<size_t>(1, std::min<size_t>(1024, (n + 255) / 256)), 256, 0, s>>>(
        (const unsigned*) a, na, (const unsigned*) b, nb, (const unsigned*) c, nc, (unsigned*) src, 1);
    check("split3");
}
__global__ void pack3_bf16_kernel(const float* __restrict__ a, size_t na2, const unsigned* __restrict__ b, size_t nb,
                                  const unsigned* __restrict__ c, size_t nc, unsigned* __restrict__ dst) {
    const size_t n = na2 + nb + nc;
    for (size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t) gridDim.x * blockDim.x) {
        if (i < na2) {
            const float v0 = a[2 * i], v1 = a[2 * i + 1];
            dst[i] = (unsigned) f32_to_bf16_rn(v0) | ((unsigned) f32_to_bf16_rn(v1) << 16);
        } else if (i < na2 + nb) {
            dst[i] = b[i - na2];
        } else {
            dst[i] = c[i - na2 - nb];
        }
    }
}
__global__ void split3_bf16_kernel(const unsigned* __restrict__ src, float* __restrict__ a, size_t na2,
                                   unsigned* __restrict__ b, size_t nb, unsigned* __restrict__ c, size_t nc) {
    const size_t n = na2 + nb + nc;
    for (size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t) gridDim.x * blockDim.x) {
        const unsigned w = src[i];
        if (i < na2) {
            a[2 * i] = __uint_as_float((w & 0xffffu) << 16);
            a[2 * i + 1] = __uint_as_float(w & 0xffff0000u);
        } else if (i < na2 + nb) {
            b[i - na2] = w;
        } else {
            c[i - na2 - nb] = w;
        }
    }
}
void pack3_bf16(const float* a, size_t na, const void* b, size_t nb, const void* c, size_t nc, void* dst, cudaStream_t s) {
    const size_t na2 = na / 2, n = na2 + nb + nc;
    pack3_bf16_kernel<<<(unsigned) std::max<size_t>(1, std::min<size_t>(1024, (n + 255) / 256)), 256, 0, s>>>(
        a, na2, (const unsigned*) b, nb, (const unsigned*) c, nc, (unsigned*) dst);
    check("pack3_bf16");
}
void split3_bf16(const void* src, float* a, size_t na, void* b, size_t nb, void* c, size_t nc, cudaStream_t s) {
    const size_t na2 = na / 2, n = na2 + nb + nc;
    split3_bf16_kernel<<<(unsigned) std::max<size_t>(1, std::min<size_t>(1024, (n + 255) / 256)), 256, 0, s>>>(
        (const unsigned*) src, a, na2, (unsigned*) b, nb, (unsigned*) c, nc);
    check("split3_bf16");
}
__global__ void pack4_u32_kernel(const unsigned* a, size_t na, const unsigned* b, size_t nb, const unsigned* c,
                                 size_t nc, const unsigned* d, size_t nd, unsigned* dst, int split) {
    const size_t n = na + nb + nc + nd;
    for (size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t) gridDim.x * blockDim.x) {
        const unsigned* src = i < na           ? a + i
                              : i < na + nb    ? b + (i - na)
                              : i < na + nb + nc ? c + (i - na - nb)
                                               : d + (i - na - nb - nc);
        if (!split) dst[i] = *src;
        else *(unsigned*) src = dst[i];
    }
}
void pack_route_q8(const int8_t* xq, const float* xd, const int* ids, const float* rw, int T, int lat, void* dst,
                   cudaStream_t s) {
    const size_t nq = (size_t) T * (size_t) lat / 4, nd = (size_t) T * (size_t) (lat / 32), ni = (size_t) T * 16;
    const size_t n = nq + nd + 2 * ni;
    pack4_u32_kernel<<<(unsigned) std::max<size_t>(1, std::min<size_t>(1024, (n + 255) / 256)), 256, 0, s>>>(
        (const unsigned*) xq, nq, (const unsigned*) xd, nd, (const unsigned*) ids, ni, (const unsigned*) rw, ni,
        (unsigned*) dst, 0);
    check("pack_route_q8");
}
void split_route_q8(const void* src, int8_t* xq, float* xd, int* ids, float* rw, int T, int lat, cudaStream_t s) {
    const size_t nq = (size_t) T * (size_t) lat / 4, nd = (size_t) T * (size_t) (lat / 32), ni = (size_t) T * 16;
    const size_t n = nq + nd + 2 * ni;
    pack4_u32_kernel<<<(unsigned) std::max<size_t>(1, std::min<size_t>(1024, (n + 255) / 256)), 256, 0, s>>>(
        (const unsigned*) xq, nq, (const unsigned*) xd, nd, (const unsigned*) ids, ni, (const unsigned*) rw, ni,
        (unsigned*) src, 1);
    check("split_route_q8");
}
__global__ void __launch_bounds__(256) pack16_kernel(const float* __restrict__ x, int E, uint16_t* __restrict__ h,
                                                     float* __restrict__ sc) {
    const int r = blockIdx.x;
    const float* xr = x + (size_t) r * E;
    float am = 0.0f;
    for (int i = threadIdx.x; i < E; i += blockDim.x) am = fmaxf(am, fabsf(xr[i]));
    __shared__ float s_am[8];
    am = warp_max(am);
    if ((threadIdx.x & 31) == 0) s_am[threadIdx.x >> 5] = am;
    __syncthreads();
    if (threadIdx.x == 0) {
        float a = s_am[0];
        for (int w = 1; w < (int) (blockDim.x >> 5); ++w) a = fmaxf(a, s_am[w]);
        float f = 1.0f;
        while (a / f > 32768.0f && f < 1e30f) f *= 2.0f;
        s_am[0] = f;
        sc[r] = f;
    }
    __syncthreads();
    const float inv = 1.0f / s_am[0];
    for (int i = threadIdx.x; i < E; i += blockDim.x) h[(size_t) r * E + i] = __half_as_ushort(__float2half_rn(xr[i] * inv));
}
__global__ void unpack16_kernel(const uint16_t* __restrict__ h, const float* __restrict__ sc, int E, size_t n,
                                float* __restrict__ y) {
    for (size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t) gridDim.x * blockDim.x)
        y[i] = __half2float(__ushort_as_half(h[i])) * sc[i / (size_t) E];
}
void pack16_rows(const float* x, int rows, int E, uint16_t* h, float* sc, cudaStream_t s) {
    if (rows <= 0) return;
    pack16_kernel<<<(unsigned) rows, 256, 0, s>>>(x, E, h, sc);
    check("pack16_rows");
}
void unpack16_rows(const uint16_t* h, const float* sc, int rows, int E, float* y, cudaStream_t s) {
    const size_t n = (size_t) rows * E;
    if (n == 0) return;
    unpack16_kernel<<<(unsigned) std::min<size_t>(4096, (n + 255) / 256), 256, 0, s>>>(h, sc, E, n, y);
    check("unpack16_rows");
}
// Per-64-element symmetric INT8 wire codec for P2P Ring prompt AllReduce (1.03125 B/elem, works on all GPU archs)
__global__ void __launch_bounds__(256) quant_q8_64_kernel(const float* __restrict__ in, int8_t* __restrict__ q,
                                                          __half* __restrict__ sc, size_t n) {
    __shared__ float s_max[8];
    const size_t blk = (size_t) blockIdx.x * 4 + (size_t) (threadIdx.x >> 6);
    const int lane = threadIdx.x & 63;
    const size_t idx = blk * 64 + (size_t) lane;
    const float v = idx < n ? in[idx] : 0.0f;
    float amax = fabsf(v);
    amax = warp_max(amax);
    const int wp = threadIdx.x >> 5;
    if ((threadIdx.x & 31) == 0) s_max[wp] = amax;
    __syncthreads();
    amax = fmaxf(s_max[wp & ~1], s_max[(wp & ~1) | 1]);
    if (idx < n) {
        const float s = amax > 0.0f ? (amax / 127.0f) : 1.0f;
        const float inv = amax > 0.0f ? (127.0f / amax) : 0.0f;
        const int qi = max(-127, min(127, __float2int_rn(v * inv)));
        q[idx] = (int8_t) qi;
        if (lane == 0) sc[blk] = __float2half_rn(s);
    }
}
__global__ void __launch_bounds__(256) dequant_q8_64_kernel(float* __restrict__ out, const int8_t* __restrict__ q,
                                                            const __half* __restrict__ sc, size_t n4) {
    for (size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x; i < n4; i += (size_t) gridDim.x * blockDim.x) {
        const char4 c = ((const char4*) q)[i];
        const float s = __half2float(sc[i >> 4]);
        ((float4*) out)[i] = make_float4((float) c.x * s, (float) c.y * s, (float) c.z * s, (float) c.w * s);
    }
}
__global__ void __launch_bounds__(256) dequant_add_q8_64_kernel(float* __restrict__ acc, const int8_t* __restrict__ q,
                                                                const __half* __restrict__ sc, size_t n4) {
    for (size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x; i < n4; i += (size_t) gridDim.x * blockDim.x) {
        const char4 c = ((const char4*) q)[i];
        const float s = __half2float(sc[i >> 4]);
        float4 a = ((const float4*) acc)[i];
        a.x += (float) c.x * s;
        a.y += (float) c.y * s;
        a.z += (float) c.z * s;
        a.w += (float) c.w * s;
        ((float4*) acc)[i] = a;
    }
}
__global__ void __launch_bounds__(256) quant_bf16_1d_kernel(const float* __restrict__ in, uint16_t* __restrict__ out,
                                                            size_t n4) {
    for (size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x; i < n4; i += (size_t) gridDim.x * blockDim.x) {
        const float4 v = ((const float4*) in)[i];
        uint2 o;
        o.x = (uint32_t) f32_to_bf16_bits(v.x) | ((uint32_t) f32_to_bf16_bits(v.y) << 16);
        o.y = (uint32_t) f32_to_bf16_bits(v.z) | ((uint32_t) f32_to_bf16_bits(v.w) << 16);
        ((uint2*) out)[i] = o;
    }
}
__global__ void __launch_bounds__(256) dequant_bf16_1d_kernel(float* __restrict__ out, const uint16_t* __restrict__ in,
                                                              size_t n4) {
    for (size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x; i < n4; i += (size_t) gridDim.x * blockDim.x) {
        const uint2 u = ((const uint2*) in)[i];
        ((float4*) out)[i] = make_float4(bf16_bits_to_f32((uint16_t) (u.x & 0xffffu)),
                                         bf16_bits_to_f32((uint16_t) (u.x >> 16)),
                                         bf16_bits_to_f32((uint16_t) (u.y & 0xffffu)),
                                         bf16_bits_to_f32((uint16_t) (u.y >> 16)));
    }
}
__global__ void __launch_bounds__(256) dequant_add_bf16_1d_kernel(float* __restrict__ acc,
                                                                  const uint16_t* __restrict__ in, size_t n4) {
    for (size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x; i < n4; i += (size_t) gridDim.x * blockDim.x) {
        const uint2 u = ((const uint2*) in)[i];
        float4 a = ((const float4*) acc)[i];
        a.x += bf16_bits_to_f32((uint16_t) (u.x & 0xffffu));
        a.y += bf16_bits_to_f32((uint16_t) (u.x >> 16));
        a.z += bf16_bits_to_f32((uint16_t) (u.y & 0xffffu));
        a.w += bf16_bits_to_f32((uint16_t) (u.y >> 16));
        ((float4*) acc)[i] = a;
    }
}
void quant_q8_64(const float* in, uint8_t* pkt, size_t n, cudaStream_t s) {
    if (n == 0) return;
    const size_t q_off = (n + 255) & ~255ull;
    quant_q8_64_kernel<<<(unsigned) ((n + 255) / 256), 256, 0, s>>>(in, (int8_t*) pkt, (__half*) (pkt + q_off), n);
    check("quant_q8_64");
}
void dequant_q8_64(float* out, const uint8_t* pkt, size_t n, cudaStream_t s) {
    if (n == 0) return;
    const size_t q_off = (n + 255) & ~255ull, n4 = n / 4;
    dequant_q8_64_kernel<<<(unsigned) std::min<size_t>(4096, (n4 + 255) / 256), 256, 0, s>>>(
        out, (const int8_t*) pkt, (const __half*) (pkt + q_off), n4);
    check("dequant_q8_64");
}
void dequant_add_q8_64(float* acc, const uint8_t* pkt, size_t n, cudaStream_t s) {
    if (n == 0) return;
    const size_t q_off = (n + 255) & ~255ull, n4 = n / 4;
    dequant_add_q8_64_kernel<<<(unsigned) std::min<size_t>(4096, (n4 + 255) / 256), 256, 0, s>>>(
        acc, (const int8_t*) pkt, (const __half*) (pkt + q_off), n4);
    check("dequant_add_q8_64");
}
void quant_bf16_1d(const float* in, uint16_t* out, size_t n, cudaStream_t s) {
    if (n == 0) return;
    const size_t n4 = n / 4;
    quant_bf16_1d_kernel<<<(unsigned) std::min<size_t>(4096, (n4 + 255) / 256), 256, 0, s>>>(in, out, n4);
    check("quant_bf16_1d");
}
void dequant_bf16_1d(float* out, const uint16_t* in, size_t n, cudaStream_t s) {
    if (n == 0) return;
    const size_t n4 = n / 4;
    dequant_bf16_1d_kernel<<<(unsigned) std::min<size_t>(4096, (n4 + 255) / 256), 256, 0, s>>>(out, in, n4);
    check("dequant_bf16_1d");
}
void dequant_add_bf16_1d(float* acc, const uint16_t* in, size_t n, cudaStream_t s) {
    if (n == 0) return;
    const size_t n4 = n / 4;
    dequant_add_bf16_1d_kernel<<<(unsigned) std::min<size_t>(4096, (n4 + 255) / 256), 256, 0, s>>>(acc, in, n4);
    check("dequant_add_bf16_1d");
}
#if !defined(MAYA_USE_HIP)
__device__ __forceinline__ void ring_wait_sys(const unsigned* flag, unsigned v) {
    const unsigned long long t0 = maya::kernels::clock_ns();
    unsigned spin = 0u;
    while ((int) (ld_flag_acq_sys(flag) - v) < 0) {
        __nanosleep(32);
        if ((++spin & 0xfffu) == 0u && maya::kernels::clock_ns() - t0 > kWaitLimitNs) {
            atomicAdd(&g_wait_timeouts, 1u);
            break;
        }
    }
}
__device__ __forceinline__ void ring_grid_barrier(unsigned* cnt, unsigned* gen_ptr, unsigned target) {
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0) {
        if (atomicAdd(cnt, 1u) == gridDim.x - 1u) {
            *cnt = 0u;
            __threadfence();
            *(volatile unsigned*) gen_ptr = target;
        } else {
            while (*(volatile unsigned*) gen_ptr < target) {}
        }
    }
    __syncthreads();
}
__device__ __forceinline__ uint32_t ld_cv_u32(const uint32_t* p) {
    uint32_t v;
    asm volatile("ld.global.cv.u32 %0, [%1];" : "=r"(v) : "l"(p));
    return v;
}
__device__ __forceinline__ uint16_t ld_cv_u16(const uint16_t* p) {
    uint16_t v;
    asm volatile("ld.global.cv.u16 %0, [%1];" : "=h"(v) : "l"(p));
    return v;
}
// 1-kernel uint4 P2P Push Ring AllReduce (Q8_64 wire, 1.03125 B/elem, handles any sl % 64 == 0).
// Supports overlapped Helper GPU fold-in between Phase 1 (RS) and Phase 2 (AG): each rank pulls only its 1/tp slice
// from mapped pinned host hbuf in parallel while RS already overlapped Helper compute!
__global__ void __launch_bounds__(256)
p2p_ring_q8_kernel(int r, int tp, float* __restrict__ buf, size_t sl, unsigned v, RingDev me, RingDev nxt,
                   RingDev prv, const uint8_t* __restrict__ hbuf, const unsigned* __restrict__ hflg_rdy,
                   unsigned* __restrict__ hflg_ack) {
    __shared__ __align__(16) uint32_t s_q[128];
    __shared__ __align__(16) uint16_t s_sc[8];
    const int tid = threadIdx.x, wp = tid >> 5, lane = tid & 31;
    const size_t nblk64 = sl / 64;
    const size_t ngrp8 = (nblk64 + 7) / 8;
    const size_t q_off = (sl + 255) & ~255ull;
    const size_t pkt_bytes = q_off + (((nblk64 * 2) + 255) & ~255ull);
    const unsigned vbase = v * 32u;
    unsigned gbar = *(volatile unsigned*) me.lgen;

    auto push_q8 = [&](float* src, uint8_t* dst_peer, bool write_back) {
        uint4* dq4 = (uint4*) dst_peer;
        uint4* dsc4 = (uint4*) (dst_peer + q_off);
        uint16_t* dsc16 = (uint16_t*) (dst_peer + q_off);
        for (size_t g8 = blockIdx.x; g8 < ngrp8; g8 += gridDim.x) {
            const size_t blk = g8 * 8 + (size_t) wp;
            if (blk < nblk64) {
                float2* s2 = (float2*) (src + blk * 64);
                const float2 v2 = s2[lane];
                float amax = warp_max(fmaxf(fabsf(v2.x), fabsf(v2.y)));
                const float inv = amax > 0.0f ? (127.0f / amax) : 0.0f;
                const __half hs = __float2half_rn(amax > 0.0f ? (amax / 127.0f) : 1.0f);
                const int q0 = max(-127, min(127, __float2int_rn(v2.x * inv)));
                const int q1 = max(-127, min(127, __float2int_rn(v2.y * inv)));
                if (write_back) {
                    const float sc = __half2float(hs);
                    s2[lane] = make_float2((float) q0 * sc, (float) q1 * sc);
                }
                const uint32_t pair = (uint32_t) (uint8_t) (int8_t) q0 | ((uint32_t) (uint8_t) (int8_t) q1 << 8);
                const uint32_t next_pair = __shfl_down_sync(0xffffffffu, pair, 1);
                if ((lane & 1) == 0) s_q[wp * 16 + (lane >> 1)] = pair | (next_pair << 16);
                if (lane == 0) s_sc[wp] = __half_as_ushort(hs);
            }
            __syncthreads();
            const int vg = (int) min((size_t) 8, nblk64 - g8 * 8);
            if (tid < vg * 4) dq4[g8 * 32 + tid] = ((const uint4*) s_q)[tid];
            if (vg == 8) {
                if (tid == 32) dsc4[g8] = *(const uint4*) s_sc;
            } else if (tid < vg) {
                dsc16[g8 * 8 + tid] = s_sc[tid];
            }
            __syncthreads();
        }
    };
    auto push_raw = [&](const uint8_t* src_local, uint8_t* dst_peer, size_t bytes) {
        const size_t n16 = bytes / 16;
        const uint4* s4 = (const uint4*) src_local;
        uint4* d4 = (uint4*) dst_peer;
        for (size_t i = (size_t) blockIdx.x * blockDim.x + tid; i < n16; i += (size_t) gridDim.x * blockDim.x)
            d4[i] = s4[i];
    };
    auto pull_add = [&](float* acc, const uint8_t* pkt) {
        const char4* sq = (const char4*) pkt;
        const __half* ssc = (const __half*) (pkt + q_off);
        const size_t n4 = sl / 4;
        for (size_t i = (size_t) blockIdx.x * blockDim.x + tid; i < n4; i += (size_t) gridDim.x * blockDim.x) {
            const char4 c = sq[i];
            const float s = __half2float(ssc[i >> 4]);
            float4 a = ((float4*) acc)[i];
            a.x += (float) c.x * s;
            a.y += (float) c.y * s;
            a.z += (float) c.z * s;
            a.w += (float) c.w * s;
            ((float4*) acc)[i] = a;
        }
    };
    auto pull_set = [&](float* out, const uint8_t* pkt) {
        const char4* sq = (const char4*) pkt;
        const __half* ssc = (const __half*) (pkt + q_off);
        const size_t n4 = sl / 4;
        for (size_t i = (size_t) blockIdx.x * blockDim.x + tid; i < n4; i += (size_t) gridDim.x * blockDim.x) {
            const char4 c = sq[i];
            const float s = __half2float(ssc[i >> 4]);
            ((float4*) out)[i] = make_float4((float) c.x * s, (float) c.y * s, (float) c.z * s, (float) c.w * s);
        }
    };

    unsigned last_v[2] = {0u, 0u};
    for (int step = 0; step < tp - 1; ++step) {
        const int slot = step & 1;
        const unsigned vstep = vbase + (unsigned) step + 1u;
        const int sidx = (r - step + tp) % tp;
        const int ridx = (r - step - 1 + tp) % tp;
        if (last_v[slot] != 0u) {
            if (blockIdx.x == 0 && tid == 0) ring_wait_sys(me.aflg[slot], last_v[slot]);
            ring_grid_barrier(me.lcnt, me.lgen, ++gbar);
        }
        push_q8(buf + (size_t) sidx * sl, nxt.recv[slot], false);
        ring_grid_barrier(me.lcnt, me.lgen, ++gbar);
        if (blockIdx.x == 0 && tid == 0) {
            __threadfence_system();
            st_flag_rel_sys(nxt.rflg[slot], vstep);
            ring_wait_sys(me.rflg[slot], vstep);
        }
        ring_grid_barrier(me.lcnt, me.lgen, ++gbar);
        pull_add(buf + (size_t) ridx * sl, me.recv[slot]);
        ring_grid_barrier(me.lcnt, me.lgen, ++gbar);
        if (blockIdx.x == 0 && tid == 0) st_flag_rel_sys(prv.aflg[slot], vstep);
        last_v[slot] = vstep;
    }

    const int own = (r + 1) % tp;
    if (hbuf != nullptr) {
        if (blockIdx.x == 0 && tid == 0) ring_wait_sys(hflg_rdy, v);
        ring_grid_barrier(me.lcnt, me.lgen, ++gbar);
        const size_t total_n = sl * (size_t) tp;
        const size_t h_q_off = (total_n + 255) & ~255ull;
        const uint32_t* hq4 = (const uint32_t*) (hbuf + (size_t) own * sl);
        const uint16_t* hsc = (const uint16_t*) (hbuf + h_q_off) + (size_t) own * nblk64;
        float4* acc4 = (float4*) (buf + (size_t) own * sl);
        const size_t n4 = sl / 4;
        for (size_t i = (size_t) blockIdx.x * blockDim.x + tid; i < n4; i += (size_t) gridDim.x * blockDim.x) {
            const uint32_t rq = ld_cv_u32(hq4 + i);
            const char4 c = *(const char4*) &rq;
            const float s = __half2float(__ushort_as_half(ld_cv_u16(hsc + (i >> 4))));
            float4 a = acc4[i];
            a.x += (float) c.x * s;
            a.y += (float) c.y * s;
            a.z += (float) c.z * s;
            a.w += (float) c.w * s;
            acc4[i] = a;
        }
        ring_grid_barrier(me.lcnt, me.lgen, ++gbar);
    }
    for (int step = 0; step < tp - 1; ++step) {
        const int slot = step & 1;
        const unsigned vstep = vbase + (unsigned) (tp - 1 + step) + 1u;
        const int ridx = (r - step + tp) % tp;
        if (last_v[slot] != 0u) {
            if (blockIdx.x == 0 && tid == 0) ring_wait_sys(me.aflg[slot], last_v[slot]);
            ring_grid_barrier(me.lcnt, me.lgen, ++gbar);
        }
        if (step == 0) push_q8(buf + (size_t) own * sl, nxt.recv[slot], true);
        else push_raw(me.recv[slot ^ 1], nxt.recv[slot], pkt_bytes);
        ring_grid_barrier(me.lcnt, me.lgen, ++gbar);
        if (blockIdx.x == 0 && tid == 0) {
            __threadfence_system();
            st_flag_rel_sys(nxt.rflg[slot], vstep);
            if (step > 0) st_flag_rel_sys(prv.aflg[slot ^ 1], vstep - 1u);
            ring_wait_sys(me.rflg[slot], vstep);
        }
        ring_grid_barrier(me.lcnt, me.lgen, ++gbar);
        pull_set(buf + (size_t) ridx * sl, me.recv[slot]);
        ring_grid_barrier(me.lcnt, me.lgen, ++gbar);
        if (step == tp - 2 && blockIdx.x == 0 && tid == 0) st_flag_rel_sys(prv.aflg[slot], vstep);
        last_v[slot] = vstep;
    }
    if (blockIdx.x == 0 && tid == 0) {
        for (int s = 0; s < 2; ++s)
            if (last_v[s] != 0u) ring_wait_sys(me.aflg[s], last_v[s]);
        if (hbuf != nullptr && r == 0) {
            __threadfence_system();
            st_flag_rel_sys(hflg_ack, v);
        }
    }
    ring_grid_barrier(me.lcnt, me.lgen, ++gbar);
}
// 1-kernel uint4 P2P Push Ring AllReduce (BF16 wire, 2 B/elem, handles any sl % 8 == 0).
__global__ void __launch_bounds__(256)
p2p_ring_bf16_kernel(int r, int tp, float* __restrict__ buf, size_t sl, unsigned v, RingDev me, RingDev nxt,
                     RingDev prv, const uint8_t* __restrict__ hbuf, const unsigned* __restrict__ hflg_rdy,
                     unsigned* __restrict__ hflg_ack) {
    const int tid = threadIdx.x;
    const size_t n8 = sl / 8;
    const unsigned vbase = v * 32u;
    unsigned gbar = *(volatile unsigned*) me.lgen;

    auto push_bf16 = [&](float* src, uint8_t* dst_peer, bool write_back) {
        float4* s4 = (float4*) src;
        uint4* d4 = (uint4*) dst_peer;
        for (size_t i = (size_t) blockIdx.x * blockDim.x + tid; i < n8; i += (size_t) gridDim.x * blockDim.x) {
            const float4 a = s4[2 * i], b = s4[2 * i + 1];
            const uint16_t h0 = f32_to_bf16_bits(a.x), h1 = f32_to_bf16_bits(a.y);
            const uint16_t h2 = f32_to_bf16_bits(a.z), h3 = f32_to_bf16_bits(a.w);
            const uint16_t h4 = f32_to_bf16_bits(b.x), h5 = f32_to_bf16_bits(b.y);
            const uint16_t h6 = f32_to_bf16_bits(b.z), h7 = f32_to_bf16_bits(b.w);
            d4[i] = make_uint4((uint32_t) h0 | ((uint32_t) h1 << 16), (uint32_t) h2 | ((uint32_t) h3 << 16),
                               (uint32_t) h4 | ((uint32_t) h5 << 16), (uint32_t) h6 | ((uint32_t) h7 << 16));
            if (write_back) {
                s4[2 * i] = make_float4(bf16_bits_to_f32(h0), bf16_bits_to_f32(h1), bf16_bits_to_f32(h2),
                                        bf16_bits_to_f32(h3));
                s4[2 * i + 1] = make_float4(bf16_bits_to_f32(h4), bf16_bits_to_f32(h5), bf16_bits_to_f32(h6),
                                            bf16_bits_to_f32(h7));
            }
        }
    };
    auto push_raw = [&](const uint8_t* src_local, uint8_t* dst_peer) {
        const uint4* s4 = (const uint4*) src_local;
        uint4* d4 = (uint4*) dst_peer;
        for (size_t i = (size_t) blockIdx.x * blockDim.x + tid; i < n8; i += (size_t) gridDim.x * blockDim.x)
            d4[i] = s4[i];
    };
    auto pull_add = [&](float* acc, const uint8_t* pkt) {
        const uint4* s4 = (const uint4*) pkt;
        float4* a4 = (float4*) acc;
        for (size_t i = (size_t) blockIdx.x * blockDim.x + tid; i < n8; i += (size_t) gridDim.x * blockDim.x) {
            const uint4 u = s4[i];
            float4 a = a4[2 * i], b = a4[2 * i + 1];
            a.x += bf16_bits_to_f32((uint16_t) (u.x & 0xffffu));
            a.y += bf16_bits_to_f32((uint16_t) (u.x >> 16));
            a.z += bf16_bits_to_f32((uint16_t) (u.y & 0xffffu));
            a.w += bf16_bits_to_f32((uint16_t) (u.y >> 16));
            b.x += bf16_bits_to_f32((uint16_t) (u.z & 0xffffu));
            b.y += bf16_bits_to_f32((uint16_t) (u.z >> 16));
            b.z += bf16_bits_to_f32((uint16_t) (u.w & 0xffffu));
            b.w += bf16_bits_to_f32((uint16_t) (u.w >> 16));
            a4[2 * i] = a;
            a4[2 * i + 1] = b;
        }
    };
    auto pull_set = [&](float* out, const uint8_t* pkt) {
        const uint4* s4 = (const uint4*) pkt;
        float4* o4 = (float4*) out;
        for (size_t i = (size_t) blockIdx.x * blockDim.x + tid; i < n8; i += (size_t) gridDim.x * blockDim.x) {
            const uint4 u = s4[i];
            o4[2 * i] = make_float4(bf16_bits_to_f32((uint16_t) (u.x & 0xffffu)), bf16_bits_to_f32((uint16_t) (u.x >> 16)),
                                    bf16_bits_to_f32((uint16_t) (u.y & 0xffffu)), bf16_bits_to_f32((uint16_t) (u.y >> 16)));
            o4[2 * i + 1] =
                make_float4(bf16_bits_to_f32((uint16_t) (u.z & 0xffffu)), bf16_bits_to_f32((uint16_t) (u.z >> 16)),
                            bf16_bits_to_f32((uint16_t) (u.w & 0xffffu)), bf16_bits_to_f32((uint16_t) (u.w >> 16)));
        }
    };

    unsigned last_v[2] = {0u, 0u};
    for (int step = 0; step < tp - 1; ++step) {
        const int slot = step & 1;
        const unsigned vstep = vbase + (unsigned) step + 1u;
        const int sidx = (r - step + tp) % tp;
        const int ridx = (r - step - 1 + tp) % tp;
        if (last_v[slot] != 0u) {
            if (blockIdx.x == 0 && tid == 0) ring_wait_sys(me.aflg[slot], last_v[slot]);
            ring_grid_barrier(me.lcnt, me.lgen, ++gbar);
        }
        push_bf16(buf + (size_t) sidx * sl, nxt.recv[slot], false);
        ring_grid_barrier(me.lcnt, me.lgen, ++gbar);
        if (blockIdx.x == 0 && tid == 0) {
            __threadfence_system();
            st_flag_rel_sys(nxt.rflg[slot], vstep);
            ring_wait_sys(me.rflg[slot], vstep);
        }
        ring_grid_barrier(me.lcnt, me.lgen, ++gbar);
        pull_add(buf + (size_t) ridx * sl, me.recv[slot]);
        ring_grid_barrier(me.lcnt, me.lgen, ++gbar);
        if (blockIdx.x == 0 && tid == 0) st_flag_rel_sys(prv.aflg[slot], vstep);
        last_v[slot] = vstep;
    }

    const int own = (r + 1) % tp;
    if (hbuf != nullptr) {
        if (blockIdx.x == 0 && tid == 0) ring_wait_sys(hflg_rdy, v);
        ring_grid_barrier(me.lcnt, me.lgen, ++gbar);
        const uint32_t* h2 = (const uint32_t*) (hbuf + (size_t) own * sl * 2);
        float4* acc4 = (float4*) (buf + (size_t) own * sl);
        const size_t n4 = sl / 4;
        for (size_t i = (size_t) blockIdx.x * blockDim.x + tid; i < n4; i += (size_t) gridDim.x * blockDim.x) {
            const uint32_t u0 = ld_cv_u32(h2 + 2 * i);
            const uint32_t u1 = ld_cv_u32(h2 + 2 * i + 1);
            float4 a = acc4[i];
            a.x += bf16_bits_to_f32((uint16_t) (u0 & 0xffffu));
            a.y += bf16_bits_to_f32((uint16_t) (u0 >> 16));
            a.z += bf16_bits_to_f32((uint16_t) (u1 & 0xffffu));
            a.w += bf16_bits_to_f32((uint16_t) (u1 >> 16));
            acc4[i] = a;
        }
        ring_grid_barrier(me.lcnt, me.lgen, ++gbar);
    }
    for (int step = 0; step < tp - 1; ++step) {
        const int slot = step & 1;
        const unsigned vstep = vbase + (unsigned) (tp - 1 + step) + 1u;
        const int ridx = (r - step + tp) % tp;
        if (last_v[slot] != 0u) {
            if (blockIdx.x == 0 && tid == 0) ring_wait_sys(me.aflg[slot], last_v[slot]);
            ring_grid_barrier(me.lcnt, me.lgen, ++gbar);
        }
        if (step == 0) push_bf16(buf + (size_t) own * sl, nxt.recv[slot], true);
        else push_raw(me.recv[slot ^ 1], nxt.recv[slot]);
        ring_grid_barrier(me.lcnt, me.lgen, ++gbar);
        if (blockIdx.x == 0 && tid == 0) {
            __threadfence_system();
            st_flag_rel_sys(nxt.rflg[slot], vstep);
            if (step > 0) st_flag_rel_sys(prv.aflg[slot ^ 1], vstep - 1u);
            ring_wait_sys(me.rflg[slot], vstep);
        }
        ring_grid_barrier(me.lcnt, me.lgen, ++gbar);
        pull_set(buf + (size_t) ridx * sl, me.recv[slot]);
        ring_grid_barrier(me.lcnt, me.lgen, ++gbar);
        if (step == tp - 2 && blockIdx.x == 0 && tid == 0) st_flag_rel_sys(prv.aflg[slot], vstep);
        last_v[slot] = vstep;
    }
    if (blockIdx.x == 0 && tid == 0) {
        for (int s = 0; s < 2; ++s)
            if (last_v[s] != 0u) ring_wait_sys(me.aflg[s], last_v[s]);
        if (hbuf != nullptr && r == 0) {
            __threadfence_system();
            st_flag_rel_sys(hflg_ack, v);
        }
    }
    ring_grid_barrier(me.lcnt, me.lgen, ++gbar);
}
// 1-kernel uint4 P2P Push Ring AllReduce (Q6_64 wire, 6-bit symmetric per-64 = 0.78125 B/elem, 25% less PCIe traffic!)
// Packing: 4 signed 6-bit values q0..q3 in [-31, 31] biased by +32 -> [1, 63] packed into 24 bits (3 bytes);
// 64 elements = 48 bytes = 3 uint4s; 8 groups (512 elems) = 384 bytes = 24 coalesced uint4 P2P stores + 1 uint4 scale store!
__global__ void __launch_bounds__(256)
p2p_ring_q6_kernel(int r, int tp, float* __restrict__ buf, size_t sl, unsigned v, RingDev me, RingDev nxt,
                   RingDev prv, const uint8_t* __restrict__ hbuf, const unsigned* __restrict__ hflg_rdy,
                   unsigned* __restrict__ hflg_ack) {
    __shared__ __align__(16) uint32_t s_q[96];   // 384 bytes = 8 groups * 48 bytes = 24 uint4!
    __shared__ __align__(16) uint16_t s_sc[8];   // 16 bytes = 8 half scales
    const int tid = threadIdx.x, wp = tid >> 5, lane = tid & 31;
    const size_t nblk64 = sl / 64;
    const size_t ngrp8 = (nblk64 + 7) / 8;
    const size_t q_off = (nblk64 * 48 + 255) & ~255ull;
    const size_t pkt_bytes = q_off + (((nblk64 * 2) + 255) & ~255ull);
    const unsigned vbase = v * 32u;
    unsigned gbar = *(volatile unsigned*) me.lgen;

    auto push_q6 = [&](float* src, uint8_t* dst_peer, bool write_back) {
        uint4* dq4 = (uint4*) dst_peer;
        uint4* dsc4 = (uint4*) (dst_peer + q_off);
        uint16_t* dsc16 = (uint16_t*) (dst_peer + q_off);
        for (size_t g8 = blockIdx.x; g8 < ngrp8; g8 += gridDim.x) {
            const size_t blk = g8 * 8 + (size_t) wp;
            if (blk < nblk64) {
                float2* s2 = (float2*) (src + blk * 64);
                const float2 v2 = s2[lane];
                float amax = warp_max(fmaxf(fabsf(v2.x), fabsf(v2.y)));
                const float inv = amax > 0.0f ? (31.0f / amax) : 0.0f;
                const __half hs = __float2half_rn(amax > 0.0f ? (amax / 31.0f) : 1.0f);
                const int q0 = max(-31, min(31, __float2int_rn(v2.x * inv)));
                const int q1 = max(-31, min(31, __float2int_rn(v2.y * inv)));
                if (write_back) {
                    const float sc = __half2float(hs);
                    s2[lane] = make_float2((float) q0 * sc, (float) q1 * sc);
                }
                // Pack 2 lanes (4 vals -> 24 bits) then 4 pairs (16 vals -> 3 uint32 = 12 bytes) per 8 lanes!
                // Even cleaner: 16 groups of 4 vals -> 4 groups of 16 vals -> 12 uint32 = 48 bytes per warp!
                // Lane l holds 2 vals: u0 = (q0+32) [6b], u1 = (q1+32) [6b] -> 12 bits per lane!
                const uint32_t b12 = ((uint32_t) (q0 + 32)) | (((uint32_t) (q1 + 32)) << 6);
                const uint32_t p1 = __shfl_down_sync(0xffffffffu, b12, 1);
                const uint32_t p2 = __shfl_down_sync(0xffffffffu, b12, 2);
                const uint32_t p3 = __shfl_down_sync(0xffffffffu, b12, 3);
                const uint32_t p4 = __shfl_down_sync(0xffffffffu, b12, 4);
                const uint32_t p5 = __shfl_down_sync(0xffffffffu, b12, 5);
                const uint32_t p6 = __shfl_down_sync(0xffffffffu, b12, 6);
                const uint32_t p7 = __shfl_down_sync(0xffffffffu, b12, 7);
                if ((lane & 7) == 0) {
                    // 8 lanes * 12 bits = 96 bits = 3 uint32s!
                    const int base = wp * 12 + (lane >> 3) * 3;
                    s_q[base + 0] = b12 | (p1 << 12) | ((p2 & 0xffu) << 24);
                    s_q[base + 1] = (p2 >> 8) | (p3 << 4) | (p4 << 16) | ((p5 & 0xfu) << 28);
                    s_q[base + 2] = (p5 >> 4) | (p6 << 8) | (p7 << 20);
                }
                if (lane == 0) s_sc[wp] = __half_as_ushort(hs);
            }
            __syncthreads();
            const int vg = (int) min((size_t) 8, nblk64 - g8 * 8);
            if (tid < vg * 3) dq4[g8 * 24 + tid] = ((const uint4*) s_q)[tid];
            if (vg == 8) {
                if (tid == 24) dsc4[g8] = *(const uint4*) s_sc;
            } else if (tid < vg) {
                dsc16[g8 * 8 + tid] = s_sc[tid];
            }
            __syncthreads();
        }
    };
    auto push_raw = [&](const uint8_t* src_local, uint8_t* dst_peer, size_t bytes) {
        const size_t n16 = bytes / 16;
        const uint4* s4 = (const uint4*) src_local;
        uint4* d4 = (uint4*) dst_peer;
        for (size_t i = (size_t) blockIdx.x * blockDim.x + tid; i < n16; i += (size_t) gridDim.x * blockDim.x)
            d4[i] = s4[i];
    };
    auto pull_q6 = [&](float* dst, const uint8_t* pkt, bool add) {
        const uint32_t* sq = (const uint32_t*) pkt;
        const __half* ssc = (const __half*) (pkt + q_off);
        const size_t n16 = sl / 16;   // each thread unpacks 16 floats (3 uint32 = 96 bits)!
        for (size_t i = (size_t) blockIdx.x * blockDim.x + tid; i < n16; i += (size_t) gridDim.x * blockDim.x) {
            const float s = __half2float(ssc[i >> 2]);
            const uint32_t w0 = sq[i * 3 + 0], w1 = sq[i * 3 + 1], w2 = sq[i * 3 + 2];
            uint32_t b12[8];
            b12[0] = w0 & 0xfffu;
            b12[1] = (w0 >> 12) & 0xfffu;
            b12[2] = (w0 >> 24) | ((w1 & 0xfu) << 8);
            b12[3] = (w1 >> 4) & 0xfffu;
            b12[4] = (w1 >> 16) & 0xfffu;
            b12[5] = (w1 >> 28) | ((w2 & 0xffu) << 4);
            b12[6] = (w2 >> 8) & 0xfffu;
            b12[7] = (w2 >> 20) & 0xfffu;
            float4* d4 = (float4*) (dst + i * 16);
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const uint32_t a = b12[2 * k], b = b12[2 * k + 1];
                const float f0 = (float) ((int) (a & 63u) - 32) * s;
                const float f1 = (float) ((int) ((a >> 6) & 63u) - 32) * s;
                const float f2 = (float) ((int) (b & 63u) - 32) * s;
                const float f3 = (float) ((int) ((b >> 6) & 63u) - 32) * s;
                if (add) {
                    float4 cur = d4[k];
                    cur.x += f0; cur.y += f1; cur.z += f2; cur.w += f3;
                    d4[k] = cur;
                } else {
                    d4[k] = make_float4(f0, f1, f2, f3);
                }
            }
        }
    };

    unsigned last_v[2] = {0u, 0u};
    for (int step = 0; step < tp - 1; ++step) {
        const int slot = step & 1;
        const unsigned vstep = vbase + (unsigned) step + 1u;
        const int sidx = (r - step + tp) % tp;
        const int ridx = (r - step - 1 + tp) % tp;
        if (last_v[slot] != 0u) {
            if (blockIdx.x == 0 && tid == 0) ring_wait_sys(me.aflg[slot], last_v[slot]);
            ring_grid_barrier(me.lcnt, me.lgen, ++gbar);
        }
        push_q6(buf + (size_t) sidx * sl, nxt.recv[slot], false);
        ring_grid_barrier(me.lcnt, me.lgen, ++gbar);
        if (blockIdx.x == 0 && tid == 0) {
            __threadfence_system();
            st_flag_rel_sys(nxt.rflg[slot], vstep);
            ring_wait_sys(me.rflg[slot], vstep);
        }
        ring_grid_barrier(me.lcnt, me.lgen, ++gbar);
        pull_q6(buf + (size_t) ridx * sl, me.recv[slot], true);
        ring_grid_barrier(me.lcnt, me.lgen, ++gbar);
        if (blockIdx.x == 0 && tid == 0) st_flag_rel_sys(prv.aflg[slot], vstep);
        last_v[slot] = vstep;
    }

    const int own = (r + 1) % tp;
    if (hbuf != nullptr) {
        if (blockIdx.x == 0 && tid == 0) ring_wait_sys(hflg_rdy, v);
        ring_grid_barrier(me.lcnt, me.lgen, ++gbar);
        // Helper always sends Q8_64 in hbuf (tiny 1.6 MB) -> fold own 1/tp slice!
        const size_t total_n = sl * (size_t) tp;
        const size_t h_q_off = (total_n + 255) & ~255ull;
        const uint32_t* hq4 = (const uint32_t*) (hbuf + (size_t) own * sl);
        const uint16_t* hsc = (const uint16_t*) (hbuf + h_q_off) + (size_t) own * nblk64;
        float4* acc4 = (float4*) (buf + (size_t) own * sl);
        const size_t n4 = sl / 4;
        for (size_t i = (size_t) blockIdx.x * blockDim.x + tid; i < n4; i += (size_t) gridDim.x * blockDim.x) {
            const uint32_t rq = ld_cv_u32(hq4 + i);
            const char4 c = *(const char4*) &rq;
            const float s = __half2float(__ushort_as_half(ld_cv_u16(hsc + (i >> 4))));
            float4 a = acc4[i];
            a.x += (float) c.x * s; a.y += (float) c.y * s; a.z += (float) c.z * s; a.w += (float) c.w * s;
            acc4[i] = a;
        }
        ring_grid_barrier(me.lcnt, me.lgen, ++gbar);
    }
    for (int step = 0; step < tp - 1; ++step) {
        const int slot = step & 1;
        const unsigned vstep = vbase + (unsigned) (tp - 1 + step) + 1u;
        const int ridx = (r - step + tp) % tp;
        if (last_v[slot] != 0u) {
            if (blockIdx.x == 0 && tid == 0) ring_wait_sys(me.aflg[slot], last_v[slot]);
            ring_grid_barrier(me.lcnt, me.lgen, ++gbar);
        }
        if (step == 0) push_q6(buf + (size_t) own * sl, nxt.recv[slot], true);
        else push_raw(me.recv[slot ^ 1], nxt.recv[slot], pkt_bytes);
        ring_grid_barrier(me.lcnt, me.lgen, ++gbar);
        if (blockIdx.x == 0 && tid == 0) {
            __threadfence_system();
            st_flag_rel_sys(nxt.rflg[slot], vstep);
            if (step > 0) st_flag_rel_sys(prv.aflg[slot ^ 1], vstep - 1u);
            ring_wait_sys(me.rflg[slot], vstep);
        }
        ring_grid_barrier(me.lcnt, me.lgen, ++gbar);
        pull_q6(buf + (size_t) ridx * sl, me.recv[slot], false);
        ring_grid_barrier(me.lcnt, me.lgen, ++gbar);
        if (step == tp - 2 && blockIdx.x == 0 && tid == 0) st_flag_rel_sys(prv.aflg[slot], vstep);
        last_v[slot] = vstep;
    }
    if (blockIdx.x == 0 && tid == 0) {
        for (int s = 0; s < 2; ++s)
            if (last_v[s] != 0u) ring_wait_sys(me.aflg[s], last_v[s]);
        if (hbuf != nullptr && r == 0) {
            __threadfence_system();
            st_flag_rel_sys(hflg_ack, v);
        }
    }
    ring_grid_barrier(me.lcnt, me.lgen, ++gbar);
}
#endif
void p2p_ring_q8(int r, int tp, float* buf, size_t sl, unsigned v, RingDev me, RingDev nxt, RingDev prv, int blocks,
                 cudaStream_t s, const uint8_t* hbuf, const unsigned* hflg_rdy, unsigned* hflg_ack) {
#if !defined(MAYA_USE_HIP)
    if (sl == 0) return;
    p2p_ring_q8_kernel<<<(unsigned) std::max(1, blocks), 256, 0, s>>>(r, tp, buf, sl, v, me, nxt, prv, hbuf, hflg_rdy,
                                                                      hflg_ack);
    check("p2p_ring_q8");
#else
    (void) r, (void) tp, (void) buf, (void) sl, (void) v, (void) me, (void) nxt, (void) prv, (void) blocks, (void) s,
        (void) hbuf, (void) hflg_rdy, (void) hflg_ack;
#endif
}
void p2p_ring_q6(int r, int tp, float* buf, size_t sl, unsigned v, RingDev me, RingDev nxt, RingDev prv, int blocks,
                 cudaStream_t s, const uint8_t* hbuf, const unsigned* hflg_rdy, unsigned* hflg_ack) {
#if !defined(MAYA_USE_HIP)
    if (sl == 0) return;
    p2p_ring_q6_kernel<<<(unsigned) std::max(1, blocks), 256, 0, s>>>(r, tp, buf, sl, v, me, nxt, prv, hbuf, hflg_rdy,
                                                                      hflg_ack);
    check("p2p_ring_q6");
#else
    (void) r, (void) tp, (void) buf, (void) sl, (void) v, (void) me, (void) nxt, (void) prv, (void) blocks, (void) s,
        (void) hbuf, (void) hflg_rdy, (void) hflg_ack;
#endif
}
void p2p_ring_bf16(int r, int tp, float* buf, size_t sl, unsigned v, RingDev me, RingDev nxt, RingDev prv, int blocks,
                   cudaStream_t s, const uint8_t* hbuf, const unsigned* hflg_rdy, unsigned* hflg_ack) {
#if !defined(MAYA_USE_HIP)
    if (sl == 0) return;
    p2p_ring_bf16_kernel<<<(unsigned) std::max(1, blocks), 256, 0, s>>>(r, tp, buf, sl, v, me, nxt, prv, hbuf, hflg_rdy,
                                                                        hflg_ack);
    check("p2p_ring_bf16");
#else
    (void) r, (void) tp, (void) buf, (void) sl, (void) v, (void) me, (void) nxt, (void) prv, (void) blocks, (void) s,
        (void) hbuf, (void) hflg_rdy, (void) hflg_ack;
#endif
}
#if !defined(MAYA_USE_HIP)
// Fused Copy-Engine Ring kernels (Q8_64 & Q6_64): zero SM spin-wait, 100% hardware DMA overlap via cudaMemcpyPeerAsync!
__global__ void __launch_bounds__(256)
ce_dequant_add_quant_q8_64_kernel(float* __restrict__ out, const uint8_t* __restrict__ rpkt,
                                  uint8_t* __restrict__ spkt, size_t n, size_t q_off, int wb) {
    __shared__ __align__(16) uint32_t s_q[128];
    __shared__ __align__(16) uint16_t s_sc[8];
    const int tid = threadIdx.x, wp = tid >> 5, lane = tid & 31;
    const size_t nblk = n / 64, ngrp = (nblk + 7) / 8;
    const char2* rq = (const char2*) rpkt;
    const __half* rsc = (const __half*) (rpkt + q_off);
    uint4* dq4 = (uint4*) spkt;
    uint16_t* dsc = (uint16_t*) (spkt + q_off);
    for (size_t g = blockIdx.x; g < ngrp; g += gridDim.x) {
        const size_t blk = g * 8 + (size_t) wp;
        if (blk < nblk) {
            const float rs = __half2float(rsc[blk]);
            const char2 rc = rq[blk * 32 + lane];
            float2* o2 = (float2*) (out + blk * 64);
            float2 v2 = o2[lane];
            v2.x += (float) rc.x * rs;
            v2.y += (float) rc.y * rs;
            if (spkt) {
                float amax = warp_max(fmaxf(fabsf(v2.x), fabsf(v2.y)));
                const float inv = amax > 0.0f ? (127.0f / amax) : 0.0f;
                const __half hs = __float2half_rn(amax > 0.0f ? (amax / 127.0f) : 1.0f);
                const int q0 = max(-127, min(127, __float2int_rn(v2.x * inv)));
                const int q1 = max(-127, min(127, __float2int_rn(v2.y * inv)));
                if (wb) {
                    const float sc = __half2float(hs);
                    o2[lane] = make_float2((float) q0 * sc, (float) q1 * sc);
                } else {
                    o2[lane] = v2;
                }
                const uint32_t pair = ((uint32_t) (uint8_t) (int8_t) q0) | (((uint32_t) (uint8_t) (int8_t) q1) << 8);
                const uint32_t np = __shfl_down_sync(0xffffffffu, pair, 1);
                if ((lane & 1) == 0) s_q[wp * 16 + (lane >> 1)] = pair | (np << 16);
                if (lane == 0) s_sc[wp] = __half_as_ushort(hs);
            } else {
                o2[lane] = v2;
            }
        }
        if (spkt) {
            __syncthreads();
            const int vg = (int) min((size_t) 8, nblk - g * 8);
            if (tid < vg * 4) dq4[g * 32 + tid] = ((const uint4*) s_q)[tid];
            if (tid < vg) dsc[g * 8 + tid] = s_sc[tid];
            __syncthreads();
        }
    }
}
__global__ void __launch_bounds__(256)
ce_fold_helper_quant_q8_64_kernel(float* __restrict__ out, const uint8_t* __restrict__ hbuf, size_t total_n,
                                  size_t elem_off, size_t n, uint8_t* __restrict__ spkt, size_t q_off, int wb) {
    __shared__ __align__(16) uint32_t s_q[128];
    __shared__ __align__(16) uint16_t s_sc[8];
    const int tid = threadIdx.x, wp = tid >> 5, lane = tid & 31;
    const size_t nblk = n / 64, ngrp = (nblk + 7) / 8;
    const size_t h_q_off = (total_n + 255) & ~255ull;
    const uint16_t* hq2 = (const uint16_t*) (hbuf + elem_off);
    const uint16_t* hsc = (const uint16_t*) (hbuf + h_q_off) + (elem_off / 64);
    uint4* dq4 = (uint4*) spkt;
    uint16_t* dsc = (uint16_t*) (spkt + q_off);
    for (size_t g = blockIdx.x; g < ngrp; g += gridDim.x) {
        const size_t blk = g * 8 + (size_t) wp;
        if (blk < nblk) {
            const float hs_in = __half2float(__ushort_as_half(ld_cv_u16(hsc + blk)));
            const uint16_t rq = ld_cv_u16(hq2 + blk * 32 + lane);
            const int8_t c0 = (int8_t) (rq & 0xffu), c1 = (int8_t) (rq >> 8);
            float2* o2 = (float2*) (out + blk * 64);
            float2 v2 = o2[lane];
            v2.x += (float) c0 * hs_in;
            v2.y += (float) c1 * hs_in;
            float amax = warp_max(fmaxf(fabsf(v2.x), fabsf(v2.y)));
            const float inv = amax > 0.0f ? (127.0f / amax) : 0.0f;
            const __half hs = __float2half_rn(amax > 0.0f ? (amax / 127.0f) : 1.0f);
            const int q0 = max(-127, min(127, __float2int_rn(v2.x * inv)));
            const int q1 = max(-127, min(127, __float2int_rn(v2.y * inv)));
            if (wb) {
                const float sc = __half2float(hs);
                o2[lane] = make_float2((float) q0 * sc, (float) q1 * sc);
            } else {
                o2[lane] = v2;
            }
            const uint32_t pair = ((uint32_t) (uint8_t) (int8_t) q0) | (((uint32_t) (uint8_t) (int8_t) q1) << 8);
            const uint32_t np = __shfl_down_sync(0xffffffffu, pair, 1);
            if ((lane & 1) == 0) s_q[wp * 16 + (lane >> 1)] = pair | (np << 16);
            if (lane == 0) s_sc[wp] = __half_as_ushort(hs);
        }
        __syncthreads();
        const int vg = (int) min((size_t) 8, nblk - g * 8);
        if (tid < vg * 4) dq4[g * 32 + tid] = ((const uint4*) s_q)[tid];
        if (tid < vg) dsc[g * 8 + tid] = s_sc[tid];
        __syncthreads();
    }
}
__global__ void __launch_bounds__(256)
ce_quant_q6_64_kernel(const float* __restrict__ src, uint8_t* __restrict__ spkt, size_t n, size_t q_off) {
    __shared__ __align__(16) uint32_t s_q[96];
    __shared__ __align__(16) uint16_t s_sc[8];
    const int tid = threadIdx.x, wp = tid >> 5, lane = tid & 31;
    const size_t nblk = n / 64, ngrp = (nblk + 7) / 8;
    uint4* dq4 = (uint4*) spkt;
    uint16_t* dsc = (uint16_t*) (spkt + q_off);
    for (size_t g = blockIdx.x; g < ngrp; g += gridDim.x) {
        const size_t blk = g * 8 + (size_t) wp;
        if (blk < nblk) {
            const float2 v2 = ((const float2*) (src + blk * 64))[lane];
            float amax = warp_max(fmaxf(fabsf(v2.x), fabsf(v2.y)));
            const float inv = amax > 0.0f ? (31.0f / amax) : 0.0f;
            const __half hs = __float2half_rn(amax > 0.0f ? (amax / 31.0f) : 1.0f);
            const int q0 = max(-31, min(31, __float2int_rn(v2.x * inv)));
            const int q1 = max(-31, min(31, __float2int_rn(v2.y * inv)));
            const uint32_t b12 = ((uint32_t) (q0 + 32)) | (((uint32_t) (q1 + 32)) << 6);
            const uint32_t p1 = __shfl_down_sync(0xffffffffu, b12, 1);
            const uint32_t p2 = __shfl_down_sync(0xffffffffu, b12, 2);
            const uint32_t p3 = __shfl_down_sync(0xffffffffu, b12, 3);
            const uint32_t p4 = __shfl_down_sync(0xffffffffu, b12, 4);
            const uint32_t p5 = __shfl_down_sync(0xffffffffu, b12, 5);
            const uint32_t p6 = __shfl_down_sync(0xffffffffu, b12, 6);
            const uint32_t p7 = __shfl_down_sync(0xffffffffu, b12, 7);
            if ((lane & 7) == 0) {
                const int base = wp * 12 + (lane >> 3) * 3;
                s_q[base + 0] = b12 | (p1 << 12) | ((p2 & 0xffu) << 24);
                s_q[base + 1] = (p2 >> 8) | (p3 << 4) | (p4 << 16) | ((p5 & 0xfu) << 28);
                s_q[base + 2] = (p5 >> 4) | (p6 << 8) | (p7 << 20);
            }
            if (lane == 0) s_sc[wp] = __half_as_ushort(hs);
        }
        __syncthreads();
        const int vg = (int) min((size_t) 8, nblk - g * 8);
        if (tid < vg * 3) dq4[g * 24 + tid] = ((const uint4*) s_q)[tid];
        if (tid < vg) dsc[g * 8 + tid] = s_sc[tid];
        __syncthreads();
    }
}
template <bool OUT_BF16>
__global__ void __launch_bounds__(256)
ce_dequant_add_quant_q6_64_kernel(float* __restrict__ out, const uint8_t* __restrict__ rpkt,
                                  uint8_t* __restrict__ spkt, size_t n, size_t q_off, int wb,
                                  uint16_t* __restrict__ out_bf16_ptr) {
    __shared__ __align__(16) uint32_t s_q[96];
    __shared__ __align__(16) uint16_t s_sc[8];
    const int tid = threadIdx.x, wp = tid >> 5, lane = tid & 31;
    const size_t nblk = n / 64, ngrp = (nblk + 7) / 8;
    const uint32_t* sq = (const uint32_t*) rpkt;
    const __half* rsc = (const __half*) (rpkt + q_off);
    uint4* dq4 = (uint4*) spkt;
    uint16_t* dsc = (uint16_t*) (spkt + q_off);
    for (size_t g = blockIdx.x; g < ngrp; g += gridDim.x) {
        const size_t blk = g * 8 + (size_t) wp;
        if (blk < nblk) {
            const float rs = __half2float(rsc[blk]);
            // lane l in [0..31]: group (lane>>3) has 3 uint32s = 8 lanes * 12 bits!
            const int grp = lane >> 3, sub = lane & 7;
            const size_t wbase = blk * 12 + (size_t) grp * 3;
            const uint32_t w0 = sq[wbase + 0], w1 = sq[wbase + 1], w2 = sq[wbase + 2];
            uint32_t b12 = 0u;
            if (sub == 0) b12 = w0 & 0xfffu;
            else if (sub == 1) b12 = (w0 >> 12) & 0xfffu;
            else if (sub == 2) b12 = (w0 >> 24) | ((w1 & 0xfu) << 8);
            else if (sub == 3) b12 = (w1 >> 4) & 0xfffu;
            else if (sub == 4) b12 = (w1 >> 16) & 0xfffu;
            else if (sub == 5) b12 = (w1 >> 28) | ((w2 & 0xffu) << 4);
            else if (sub == 6) b12 = (w2 >> 8) & 0xfffu;
            else b12 = (w2 >> 20) & 0xfffu;
            float2* o2 = (float2*) (out + blk * 64);
            float2 v2 = o2[lane];
            v2.x += (float) ((int) (b12 & 63u) - 32) * rs;
            v2.y += (float) ((int) ((b12 >> 6) & 63u) - 32) * rs;
            if (spkt) {
                float amax = warp_max(fmaxf(fabsf(v2.x), fabsf(v2.y)));
                const float inv = amax > 0.0f ? (31.0f / amax) : 0.0f;
                const __half hs = __float2half_rn(amax > 0.0f ? (amax / 31.0f) : 1.0f);
                const int q0 = max(-31, min(31, __float2int_rn(v2.x * inv)));
                const int q1 = max(-31, min(31, __float2int_rn(v2.y * inv)));
                if (wb) {
                    const float sc = __half2float(hs);
                    const float rx = (float) q0 * sc, ry = (float) q1 * sc;
                    if constexpr (OUT_BF16) {
                        const uint32_t b0 = f32_to_bf16_bits(rx), b1 = f32_to_bf16_bits(ry);
                        ((uint32_t*) (out_bf16_ptr + blk * 64))[lane] = b0 | (b1 << 16);
                    } else {
                        o2[lane] = make_float2(rx, ry);
                    }
                } else {
                    o2[lane] = v2;
                }
                const uint32_t ob12 = ((uint32_t) (q0 + 32)) | (((uint32_t) (q1 + 32)) << 6);
                const uint32_t p1 = __shfl_down_sync(0xffffffffu, ob12, 1);
                const uint32_t p2 = __shfl_down_sync(0xffffffffu, ob12, 2);
                const uint32_t p3 = __shfl_down_sync(0xffffffffu, ob12, 3);
                const uint32_t p4 = __shfl_down_sync(0xffffffffu, ob12, 4);
                const uint32_t p5 = __shfl_down_sync(0xffffffffu, ob12, 5);
                const uint32_t p6 = __shfl_down_sync(0xffffffffu, ob12, 6);
                const uint32_t p7 = __shfl_down_sync(0xffffffffu, ob12, 7);
                if (sub == 0) {
                    const int base = wp * 12 + grp * 3;
                    s_q[base + 0] = ob12 | (p1 << 12) | ((p2 & 0xffu) << 24);
                    s_q[base + 1] = (p2 >> 8) | (p3 << 4) | (p4 << 16) | ((p5 & 0xfu) << 28);
                    s_q[base + 2] = (p5 >> 4) | (p6 << 8) | (p7 << 20);
                }
                if (lane == 0) s_sc[wp] = __half_as_ushort(hs);
            } else {
                o2[lane] = v2;
            }
        }
        if (spkt) {
            __syncthreads();
            const int vg = (int) min((size_t) 8, nblk - g * 8);
            if (tid < vg * 3) dq4[g * 24 + tid] = ((const uint4*) s_q)[tid];
            if (tid < vg) dsc[g * 8 + tid] = s_sc[tid];
            __syncthreads();
        }
    }
}
__global__ void __launch_bounds__(256)
ce_dequant_q8_add_quant_q6_64_kernel(float* __restrict__ out, const uint8_t* __restrict__ rpkt_q8,
                                     uint8_t* __restrict__ spkt_q6, size_t n, size_t q8_off, size_t q6_off, int wb) {
    __shared__ __align__(16) uint32_t s_q[96];
    __shared__ __align__(16) uint16_t s_sc[8];
    const int tid = threadIdx.x, wp = tid >> 5, lane = tid & 31;
    const size_t nblk = n / 64, ngrp = (nblk + 7) / 8;
    const char2* rq = (const char2*) rpkt_q8;
    const __half* rsc = (const __half*) (rpkt_q8 + q8_off);
    uint4* dq4 = (uint4*) spkt_q6;
    uint16_t* dsc = (uint16_t*) (spkt_q6 + q6_off);
    for (size_t g = blockIdx.x; g < ngrp; g += gridDim.x) {
        const size_t blk = g * 8 + (size_t) wp;
        if (blk < nblk) {
            const float rs = __half2float(rsc[blk]);
            const char2 rc = rq[blk * 32 + lane];
            float2* o2 = (float2*) (out + blk * 64);
            float2 v2 = o2[lane];
            v2.x += (float) rc.x * rs;
            v2.y += (float) rc.y * rs;
            float amax = warp_max(fmaxf(fabsf(v2.x), fabsf(v2.y)));
            const float inv = amax > 0.0f ? (31.0f / amax) : 0.0f;
            const __half hs = __float2half_rn(amax > 0.0f ? (amax / 31.0f) : 1.0f);
            const int q0 = max(-31, min(31, __float2int_rn(v2.x * inv)));
            const int q1 = max(-31, min(31, __float2int_rn(v2.y * inv)));
            if (wb) {
                const float sc = __half2float(hs);
                o2[lane] = make_float2((float) q0 * sc, (float) q1 * sc);
            } else {
                o2[lane] = v2;
            }
            const uint32_t ob12 = ((uint32_t) (q0 + 32)) | (((uint32_t) (q1 + 32)) << 6);
            const uint32_t p1 = __shfl_down_sync(0xffffffffu, ob12, 1);
            const uint32_t p2 = __shfl_down_sync(0xffffffffu, ob12, 2);
            const uint32_t p3 = __shfl_down_sync(0xffffffffu, ob12, 3);
            const uint32_t p4 = __shfl_down_sync(0xffffffffu, ob12, 4);
            const uint32_t p5 = __shfl_down_sync(0xffffffffu, ob12, 5);
            const uint32_t p6 = __shfl_down_sync(0xffffffffu, ob12, 6);
            const uint32_t p7 = __shfl_down_sync(0xffffffffu, ob12, 7);
            if ((lane & 7) == 0) {
                const int base = wp * 12 + (lane >> 3) * 3;
                s_q[base + 0] = ob12 | (p1 << 12) | ((p2 & 0xffu) << 24);
                s_q[base + 1] = (p2 >> 8) | (p3 << 4) | (p4 << 16) | ((p5 & 0xfu) << 28);
                s_q[base + 2] = (p5 >> 4) | (p6 << 8) | (p7 << 20);
            }
            if (lane == 0) s_sc[wp] = __half_as_ushort(hs);
        }
        __syncthreads();
        const int vg = (int) min((size_t) 8, nblk - g * 8);
        if (tid < vg * 3) dq4[g * 24 + tid] = ((const uint4*) s_q)[tid];
        if (tid < vg) dsc[g * 8 + tid] = s_sc[tid];
        __syncthreads();
    }
}
template <bool OUT_BF16>
__global__ void __launch_bounds__(256)
ce_dequant_q6_64_kernel(void* __restrict__ dst_raw, const uint8_t* __restrict__ pkt, size_t n, size_t q_off) {
    const uint32_t* sq = (const uint32_t*) pkt;
    const __half* ssc = (const __half*) (pkt + q_off);
    const size_t n16 = n / 16;
    for (size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x; i < n16; i += (size_t) gridDim.x * blockDim.x) {
        const float s = __half2float(ssc[i >> 2]);
        const uint32_t w0 = sq[i * 3 + 0], w1 = sq[i * 3 + 1], w2 = sq[i * 3 + 2];
        uint32_t b12[8];
        b12[0] = w0 & 0xfffu;
        b12[1] = (w0 >> 12) & 0xfffu;
        b12[2] = (w0 >> 24) | ((w1 & 0xfu) << 8);
        b12[3] = (w1 >> 4) & 0xfffu;
        b12[4] = (w1 >> 16) & 0xfffu;
        b12[5] = (w1 >> 28) | ((w2 & 0xffu) << 4);
        b12[6] = (w2 >> 8) & 0xfffu;
        b12[7] = (w2 >> 20) & 0xfffu;
        if constexpr (OUT_BF16) {
            uint2* d2 = (uint2*) ((uint16_t*) dst_raw + i * 16);
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const uint32_t a = b12[2 * k], b = b12[2 * k + 1];
                const float4 fv = make_float4((float) ((int) (a & 63u) - 32) * s,
                                              (float) ((int) ((a >> 6) & 63u) - 32) * s,
                                              (float) ((int) (b & 63u) - 32) * s,
                                              (float) ((int) ((b >> 6) & 63u) - 32) * s);
                d2[k] = f32_to_bf16x4(fv);
            }
        } else {
            float4* d4 = (float4*) ((float*) dst_raw + i * 16);
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const uint32_t a = b12[2 * k], b = b12[2 * k + 1];
                d4[k] = make_float4((float) ((int) (a & 63u) - 32) * s, (float) ((int) ((a >> 6) & 63u) - 32) * s,
                                    (float) ((int) (b & 63u) - 32) * s, (float) ((int) ((b >> 6) & 63u) - 32) * s);
            }
        }
    }
}
#endif
void ce_dequant_add_quant_q8_64(float* out, const uint8_t* recv_pkt, uint8_t* send_pkt, size_t n, bool wb,
                                cudaStream_t s) {
#if !defined(MAYA_USE_HIP)
    if (n == 0) return;
    const size_t q_off = (n + 255) & ~255ull;
    const unsigned nb = (unsigned) std::min<size_t>(128, std::max<size_t>(1, ((n / 64) + 7) / 8));
    ce_dequant_add_quant_q8_64_kernel<<<nb, 256, 0, s>>>(out, recv_pkt, send_pkt, n, q_off, wb ? 1 : 0);
    check("ce_dequant_add_quant_q8_64");
#else
    (void) out, (void) recv_pkt, (void) send_pkt, (void) n, (void) wb, (void) s;
#endif
}
void ce_dequant_q8_add_quant_q6_64(float* out, const uint8_t* recv_q8_pkt, uint8_t* send_q6_pkt, size_t n, bool wb,
                                   cudaStream_t s) {
#if !defined(MAYA_USE_HIP)
    if (n == 0) return;
    const size_t q8_off = (n + 255) & ~255ull;
    const size_t q6_off = ((n / 64) * 48 + 255) & ~255ull;
    const unsigned nb = (unsigned) std::min<size_t>(128, std::max<size_t>(1, ((n / 64) + 7) / 8));
    ce_dequant_q8_add_quant_q6_64_kernel<<<nb, 256, 0, s>>>(out, recv_q8_pkt, send_q6_pkt, n, q8_off, q6_off,
                                                            wb ? 1 : 0);
    check("ce_dequant_q8_add_quant_q6_64");
#else
    (void) out, (void) recv_q8_pkt, (void) send_q6_pkt, (void) n, (void) wb, (void) s;
#endif
}
void ce_quant_q6_64(const float* in, uint8_t* pkt, size_t n, cudaStream_t s) {
#if !defined(MAYA_USE_HIP)
    if (n == 0) return;
    const size_t q_off = ((n / 64) * 48 + 255) & ~255ull;
    const unsigned nb = (unsigned) std::min<size_t>(128, std::max<size_t>(1, ((n / 64) + 7) / 8));
    ce_quant_q6_64_kernel<<<nb, 256, 0, s>>>(in, pkt, n, q_off);
    check("ce_quant_q6_64");
#else
    (void) in, (void) pkt, (void) n, (void) s;
#endif
}
void ce_dequant_add_quant_q6_64(float* out, const uint8_t* recv_pkt, uint8_t* send_pkt, size_t n, bool wb,
                                cudaStream_t s, uint16_t* out_bf16) {
#if !defined(MAYA_USE_HIP)
    if (n == 0) return;
    const size_t q_off = ((n / 64) * 48 + 255) & ~255ull;
    const unsigned nb = (unsigned) std::min<size_t>(128, std::max<size_t>(1, ((n / 64) + 7) / 8));
    if (out_bf16 != nullptr) {
        ce_dequant_add_quant_q6_64_kernel<true><<<nb, 256, 0, s>>>(out, recv_pkt, send_pkt, n, q_off, wb ? 1 : 0,
                                                                   out_bf16);
    } else {
        ce_dequant_add_quant_q6_64_kernel<false><<<nb, 256, 0, s>>>(out, recv_pkt, send_pkt, n, q_off, wb ? 1 : 0,
                                                                    nullptr);
    }
    check("ce_dequant_add_quant_q6_64");
#else
    (void) out, (void) recv_pkt, (void) send_pkt, (void) n, (void) wb, (void) s, (void) out_bf16;
#endif
}
void ce_dequant_q6_64(float* out, const uint8_t* pkt, size_t n, cudaStream_t s, bool out_bf16) {
#if !defined(MAYA_USE_HIP)
    if (n == 0) return;
    const size_t q_off = ((n / 64) * 48 + 255) & ~255ull;
    const unsigned nb = (unsigned) std::min<size_t>(128, std::max<size_t>(1, ((n / 16) + 255) / 256));
    if (out_bf16) ce_dequant_q6_64_kernel<true><<<nb, 256, 0, s>>>((void*) out, pkt, n, q_off);
    else ce_dequant_q6_64_kernel<false><<<nb, 256, 0, s>>>((void*) out, pkt, n, q_off);
    check("ce_dequant_q6_64");
#else
    (void) out, (void) pkt, (void) n, (void) s, (void) out_bf16;
#endif
}
// Fast dense prompt GEMM helpers: per-row INT8 quantization (for 143 TOPS cuBLAS 32I) & 2D F16->F32 (for 92 TFLOPS 16F)
__global__ void __launch_bounds__(256)
to_i8_row_kernel(const float* __restrict__ x, size_t ldx, int K, int8_t* __restrict__ xq, float* __restrict__ xsc) {
    __shared__ float sm[8];
    const int r = blockIdx.x, tid = threadIdx.x, wp = tid >> 5, lane = tid & 31;
    const float* xr = x + (size_t) r * ldx;
    int8_t* qr = xq + (size_t) r * K;
    float am = 0.0f;
    for (int d = tid * 4; d < K; d += blockDim.x * 4) {
        const float4 v = *(const float4*) (xr + d);
        am = fmaxf(am, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
    }
    am = warp_max(am);
    if (lane == 0) sm[wp] = am;
    __syncthreads();
    if (tid == 0) {
        float a = sm[0];
#pragma unroll
        for (int w = 1; w < 8; ++w) a = fmaxf(a, sm[w]);
        sm[0] = a;
        xsc[r] = a > 0.0f ? (a / 127.0f) : 1.0f;
    }
    __syncthreads();
    const float inv = sm[0] > 0.0f ? (127.0f / sm[0]) : 0.0f;
    for (int d = tid * 4; d < K; d += blockDim.x * 4) {
        const float4 v = *(const float4*) (xr + d);
        char4 c;
        c.x = (int8_t) max(-127, min(127, __float2int_rn(v.x * inv)));
        c.y = (int8_t) max(-127, min(127, __float2int_rn(v.y * inv)));
        c.z = (int8_t) max(-127, min(127, __float2int_rn(v.z * inv)));
        c.w = (int8_t) max(-127, min(127, __float2int_rn(v.w * inv)));
        *(char4*) (qr + d) = c;
    }
}
__global__ void __launch_bounds__(256)
q80_to_i8_row_kernel(const uint8_t* __restrict__ w, size_t w_ld, int K, int8_t* __restrict__ wq,
                     float* __restrict__ wsc) {
    extern __shared__ uint8_t smem_raw[];
    const int nkb = K / 32;
    float* s_d = (float*) smem_raw;                                        // [nkb]
    int8_t* s_q = (int8_t*) (smem_raw + (((size_t) nkb * 4 + 15) & ~15ull));   // [K]
    __shared__ float sm[8];
    const int r = blockIdx.x, tid = threadIdx.x, wp = tid >> 5, lane = tid & 31;
    const uint8_t* wr = w + (size_t) r * w_ld;
    int8_t* qr = wq + (size_t) r * K;
    float am = 0.0f;
    // Each thread loads whole Q8_0 blocks (strided by 256 threads, or 8 threads/block for coalescing)
    for (int b = tid; b < nkb; b += blockDim.x) {
        const uint8_t* blk = wr + (size_t) b * 34;
        const float d = __half2float(__ushort_as_half(*(const uint16_t*) blk));
        s_d[b] = d;
        const float ad = fabsf(d);
        int qmax = 0;
        const uint16_t* hp = (const uint16_t*) (blk + 2);
#pragma unroll
        for (int u = 0; u < 8; ++u) {
            const uint32_t q = (uint32_t) hp[2 * u] | ((uint32_t) hp[2 * u + 1] << 16);
            *(uint32_t*) (s_q + b * 32 + 4 * u) = q;
            const char4 c = *(const char4*) &q;
            qmax = max(qmax, max(max(abs((int) c.x), abs((int) c.y)), max(abs((int) c.z), abs((int) c.w))));
        }
        am = fmaxf(am, ad * (float) qmax);
    }
    am = warp_max(am);
    if (lane == 0) sm[wp] = am;
    __syncthreads();
    if (tid == 0) {
        float a = sm[0];
#pragma unroll
        for (int w = 1; w < 8; ++w) a = fmaxf(a, sm[w]);
        sm[0] = a;
        wsc[r] = a > 0.0f ? (a / 127.0f) : 1.0f;
    }
    __syncthreads();
    const float inv = sm[0] > 0.0f ? (127.0f / sm[0]) : 0.0f;
    for (int d = tid * 4; d < K; d += blockDim.x * 4) {
        const float mul = s_d[d >> 5] * inv;
        const char4 sq = *(const char4*) (s_q + d);
        char4 c;
        c.x = (int8_t) max(-127, min(127, __float2int_rn((float) sq.x * mul)));
        c.y = (int8_t) max(-127, min(127, __float2int_rn((float) sq.y * mul)));
        c.z = (int8_t) max(-127, min(127, __float2int_rn((float) sq.z * mul)));
        c.w = (int8_t) max(-127, min(127, __float2int_rn((float) sq.w * mul)));
        *(char4*) (qr + d) = c;
    }
}
__global__ void __launch_bounds__(256)
i32_scale_to_f32_kernel(float* __restrict__ y, size_t ldy4, int T, int N4, const float* __restrict__ xsc,
                        const float* __restrict__ wsc, float alpha) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N4) return;
    const float4 ws = ((const float4*) wsc)[i];
    for (int t = (int) blockIdx.y; t < T; t += (int) gridDim.y) {
        const size_t off = (size_t) t * ldy4 + i;
        const int4 iv = ((const int4*) y)[off];
        const float xs = xsc[t] * alpha;
        ((float4*) y)[off] = make_float4((float) iv.x * xs * ws.x, (float) iv.y * xs * ws.y, (float) iv.z * xs * ws.z,
                                         (float) iv.w * xs * ws.w);
    }
}
__global__ void __launch_bounds__(256)
f16_to_f32_2d_kernel(const __half2* __restrict__ src, float2* __restrict__ dst, size_t ldy2, int T, int N2) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N2) return;
    for (int t = (int) blockIdx.y; t < T; t += (int) gridDim.y)
        dst[(size_t) t * ldy2 + i] = __half22float2(src[(size_t) t * N2 + i]);
}
void to_i8_row(const float* x, size_t ldx, int T, int K, int8_t* xq, float* xsc, cudaStream_t s) {
    if (T <= 0 || K <= 0) return;
    to_i8_row_kernel<<<(unsigned) T, 256, 0, s>>>(x, ldx, K, xq, xsc);
    check("to_i8_row");
}
void q80_to_i8_row(const uint8_t* w, size_t w_ld, int N, int K, int8_t* wq, float* wsc, cudaStream_t s) {
    if (N <= 0 || K <= 0) return;
    const size_t smem = (((size_t) (K / 32) * 4 + 15) & ~15ull) + (size_t) K;
    q80_to_i8_row_kernel<<<(unsigned) N, 256, smem, s>>>(w, w_ld, K, wq, wsc);
    check("q80_to_i8_row");
}
void i32_scale_to_f32(float* y, size_t ldy, int T, int N, const float* xsc, const float* wsc, float alpha,
                      cudaStream_t s) {
    if (T <= 0 || N <= 0) return;
    const int N4 = N >> 2;
    i32_scale_to_f32_kernel<<<dim3((unsigned) ((N4 + 255) / 256), (unsigned) std::min(T, 65535)), 256, 0, s>>>(
        y, ldy >> 2, T, N4, xsc, wsc, alpha);
    check("i32_scale_to_f32");
}
void f16_to_f32_2d(const uint16_t* src, float* dst, size_t ldy, int T, int N, cudaStream_t s) {
    if (T <= 0 || N <= 0) return;
    const int N2 = N >> 1;
    f16_to_f32_2d_kernel<<<dim3((unsigned) ((N2 + 255) / 256), (unsigned) std::min(T, 65535)), 256, 0, s>>>(
        (const __half2*) src, (float2*) dst, ldy >> 1, T, N2);
    check("f16_to_f32_2d");
}
#if !defined(MAYA_USE_HIP)
__global__ void __launch_bounds__(256)
fp8_amax_kernel(const float* __restrict__ x, size_t ldx, int T, int K, float* __restrict__ amax_out) {
    __shared__ float sm[8];
    const int tid = threadIdx.x, wp = tid >> 5, lane = tid & 31;
    const size_t n4 = (size_t) T * (size_t) (K >> 2);
    const int K4 = K >> 2;
    const bool packed = (ldx == (size_t) K);
    float am = 0.0f;
    for (size_t i = (size_t) blockIdx.x * blockDim.x + tid; i < n4; i += (size_t) gridDim.x * blockDim.x) {
        const float4 v = packed ? ((const float4*) x)[i]
                                : *(const float4*) (x + (i / (size_t) K4) * ldx + (i % (size_t) K4) * 4);
        am = fmaxf(am, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
    }
    am = warp_max(am);
    if (lane == 0) sm[wp] = am;
    __syncthreads();
    if (tid == 0) {
        float a = sm[0];
#pragma unroll
        for (int w = 1; w < 8; ++w) a = fmaxf(a, sm[w]);
        atomicMax((int*) amax_out, __float_as_int(a));
    }
}
__global__ void __launch_bounds__(256)
to_fp8_e4m3_cast_kernel(const float* __restrict__ x, size_t ldx, int T, int K, uint8_t* __restrict__ x8,
                        const float* __restrict__ amax_in, float* __restrict__ scale_out) {
    const float am = *amax_in;
    const float sc = fmaxf(am / 240.0f, 1e-6f);
    const float inv = 1.0f / sc;
    if (blockIdx.x == 0 && threadIdx.x == 0) *scale_out = sc;
    const size_t n4 = (size_t) T * (size_t) (K >> 2);
    const int K4 = K >> 2;
    const bool packed = (ldx == (size_t) K);
    uint32_t* d4 = (uint32_t*) x8;
    for (size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x; i < n4; i += (size_t) gridDim.x * blockDim.x) {
        const float4 v = packed ? ((const float4*) x)[i]
                                : *(const float4*) (x + (i / (size_t) K4) * ldx + (i % (size_t) K4) * 4);
        const uint16_t lo = f2_to_fp8x2_hw(v.x * inv, v.y * inv);
        const uint16_t hi = f2_to_fp8x2_hw(v.z * inv, v.w * inv);
        d4[i] = (uint32_t) lo | ((uint32_t) hi << 16);
    }
}
__global__ void __launch_bounds__(256)
to_fp8_e4m3_rows_kernel(const float* __restrict__ x, int K, uint8_t* __restrict__ x8, float* __restrict__ xsc) {
    __shared__ float sm[8];
    __shared__ float s_inv;
    const int t = (int) blockIdx.x, tid = threadIdx.x, wp = tid >> 5, lane = tid & 31;
    const int K4 = K >> 2;
    const float4* xr = (const float4*) (x + (size_t) t * K);
    float am = 0.0f;
    for (int i = tid; i < K4; i += 256) {
        const float4 v = xr[i];
        am = fmaxf(am, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
    }
    am = warp_max(am);
    if (lane == 0) sm[wp] = am;
    __syncthreads();
    if (tid == 0) {
        float a = sm[0];
#pragma unroll
        for (int w = 1; w < 8; ++w) a = fmaxf(a, sm[w]);
        const float d = fmaxf(a / 32.0f, 1e-6f);
        xsc[t] = d;
        s_inv = 1.0f / d;
    }
    __syncthreads();
    const float inv = s_inv;
    uint32_t* dr = (uint32_t*) (x8 + (size_t) t * K);
    for (int i = tid; i < K4; i += 256) {
        const float4 v = xr[i];
        const uint16_t lo = f2_to_fp8x2_hw(v.x * inv, v.y * inv);
        const uint16_t hi = f2_to_fp8x2_hw(v.z * inv, v.w * inv);
        dr[i] = (uint32_t) lo | ((uint32_t) hi << 16);
    }
}
// Vectorized 8 threads per Q8_0 block (4 weights/thread -> coalesced uint32_t stores, 2x faster!)
__global__ void __launch_bounds__(256)
q80_to_fp8_e4m3_kernel(const uint8_t* __restrict__ w, size_t w_ld, int N, int nkb, uint8_t* __restrict__ w8,
                       float prescale, const float* __restrict__ amax_in, float* __restrict__ scale_out) {
    float ps = prescale;
    if (amax_in != nullptr) {
        const float am = *amax_in;
        const float sc = fmaxf(am / 240.0f, 1e-6f);
        ps = 1.0f / sc;
        if (blockIdx.x == 0 && threadIdx.x == 0) *scale_out = sc;
    }
    const int grp = threadIdx.x >> 3, u = threadIdx.x & 7;   // 32 Q8_0 blocks per 256-thread block
    const size_t total_blk = (size_t) N * (size_t) nkb;
    const size_t bi = (size_t) blockIdx.x * 32 + (size_t) grp;
    if (bi >= total_blk) return;
    const int r = (int) (bi / (size_t) nkb);
    const int b = (int) (bi % (size_t) nkb);
    const uint8_t* blk = w + (size_t) r * w_ld + (size_t) b * 34;
    const float d = __half2float(__ushort_as_half(*(const uint16_t*) blk)) * ps;
    const uint16_t h0 = *(const uint16_t*) (blk + 2 + 4 * u);
    const uint16_t h1 = *(const uint16_t*) (blk + 4 + 4 * u);
    const uint32_t q = (uint32_t) h0 | ((uint32_t) h1 << 16);
    const char4 c = *(const char4*) &q;
    const uint16_t lo = f2_to_fp8x2_hw((float) c.x * d, (float) c.y * d);
    const uint16_t hi = f2_to_fp8x2_hw((float) c.z * d, (float) c.w * d);
    *(uint32_t*) (w8 + (size_t) r * (size_t) nkb * 32 + (size_t) b * 32 + 4 * u) =
        (uint32_t) lo | ((uint32_t) hi << 16);
}
__global__ void __launch_bounds__(256)
q80_amax_kernel(const uint8_t* __restrict__ w, size_t w_ld, int N, int nkb, float* __restrict__ amax_out) {
    __shared__ float sm[8];
    const int tid = threadIdx.x, wp = tid >> 5, lane = tid & 31;
    const size_t total_blk = (size_t) N * (size_t) nkb;
    float am = 0.0f;
    for (size_t bi = (size_t) blockIdx.x * blockDim.x + tid; bi < total_blk; bi += (size_t) gridDim.x * blockDim.x) {
        const int r = (int) (bi / (size_t) nkb), b = (int) (bi % (size_t) nkb);
        const uint8_t* blk = w + (size_t) r * w_ld + (size_t) b * 34;
        const float ad = fabsf(__half2float(__ushort_as_half(*(const uint16_t*) blk)));
        // Exact max of |q| in block is <= 127; scan 8 uint32 words for tight per-matrix amax
        int qm = 0;
        const uint16_t* hp = (const uint16_t*) (blk + 2);
#pragma unroll
        for (int u = 0; u < 8; ++u) {
            const uint32_t q = (uint32_t) hp[2 * u] | ((uint32_t) hp[2 * u + 1] << 16);
            const char4 c = *(const char4*) &q;
            qm = max(qm, max(max(abs((int) c.x), abs((int) c.y)), max(abs((int) c.z), abs((int) c.w))));
        }
        am = fmaxf(am, ad * (float) qm);
    }
    am = warp_max(am);
    if (lane == 0) sm[wp] = am;
    __syncthreads();
    if (tid == 0) {
        float a = sm[0];
#pragma unroll
        for (int w2 = 1; w2 < 8; ++w2) a = fmaxf(a, sm[w2]);
        atomicMax((int*) amax_out, __float_as_int(a));
    }
}
#endif
#if !defined(MAYA_USE_HIP)
template <bool IS_BF16>
__global__ void __launch_bounds__(256)
to_fp8_e4m3_cast_16_kernel(const uint16_t* __restrict__ x16, size_t n4, uint8_t* __restrict__ x8,
                           const float* __restrict__ amax_in, float* __restrict__ scale_out) {
    const float am = *amax_in;
    const float sc = fmaxf(am / 240.0f, 1e-6f);
    const float inv = 1.0f / sc;
    if (blockIdx.x == 0 && threadIdx.x == 0) *scale_out = sc;
    const uint2* p4 = (const uint2*) x16;
    uint32_t* d4 = (uint32_t*) x8;
    for (size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x; i < n4; i += (size_t) gridDim.x * blockDim.x) {
        const uint2 raw = p4[i];
        float4 v;
        if constexpr (IS_BF16) {
            v = bf16x4_to_f32(raw);
        } else {
            const __half2 h0 = *(const __half2*) &raw.x, h1 = *(const __half2*) &raw.y;
            v = make_float4(__low2float(h0), __high2float(h0), __low2float(h1), __high2float(h1));
        }
        const uint16_t lo = f2_to_fp8x2_hw(v.x * inv, v.y * inv);
        const uint16_t hi = f2_to_fp8x2_hw(v.z * inv, v.w * inv);
        d4[i] = (uint32_t) lo | ((uint32_t) hi << 16);
    }
}
#endif
void to_fp8_e4m3_tensor(const float* x, size_t ldx, int T, int K, uint8_t* x8, float* amax_tmp, float* scale_out,
                        cudaStream_t s, bool amax_precomputed) {
#if !defined(MAYA_USE_HIP)
    if (T <= 0 || K <= 0) return;
    const size_t n4 = (size_t) T * (size_t) (K >> 2);
    if (!amax_precomputed) {
        sm_zero_f32_scalar(amax_tmp, s);
        const unsigned b1 = (unsigned) std::max<size_t>(1, std::min<size_t>(256, (n4 + 255) / 256));
        fp8_amax_kernel<<<b1, 256, 0, s>>>(x, ldx, T, K, amax_tmp);
    }
    const unsigned b2 = (unsigned) std::max<size_t>(1, std::min<size_t>(512, (n4 + 255) / 256));
    to_fp8_e4m3_cast_kernel<<<b2, 256, 0, s>>>(x, ldx, T, K, x8, amax_tmp, scale_out);
    check("to_fp8_e4m3_tensor");
#else
    (void) x, (void) ldx, (void) T, (void) K, (void) x8, (void) amax_tmp, (void) scale_out, (void) s,
        (void) amax_precomputed;
#endif
}
void to_fp8_e4m3_tensor_f16(const uint16_t* x16, int T, int K, uint8_t* x8, const float* amax_in, float* scale_out,
                            cudaStream_t s) {
#if !defined(MAYA_USE_HIP)
    if (T <= 0 || K <= 0) return;
    const size_t n4 = (size_t) T * (size_t) (K >> 2);
    const unsigned b2 = (unsigned) std::max<size_t>(1, std::min<size_t>(512, (n4 + 255) / 256));
    to_fp8_e4m3_cast_16_kernel<false><<<b2, 256, 0, s>>>(x16, n4, x8, amax_in, scale_out);
    check("to_fp8_e4m3_tensor_f16");
#else
    (void) x16, (void) T, (void) K, (void) x8, (void) amax_in, (void) scale_out, (void) s;
#endif
}
void to_fp8_e4m3_tensor_bf16(const uint16_t* x16, int T, int K, uint8_t* x8, const float* amax_in, float* scale_out,
                             cudaStream_t s) {
#if !defined(MAYA_USE_HIP)
    if (T <= 0 || K <= 0) return;
    const size_t n4 = (size_t) T * (size_t) (K >> 2);
    const unsigned b2 = (unsigned) std::max<size_t>(1, std::min<size_t>(512, (n4 + 255) / 256));
    to_fp8_e4m3_cast_16_kernel<true><<<b2, 256, 0, s>>>(x16, n4, x8, amax_in, scale_out);
    check("to_fp8_e4m3_tensor_bf16");
#else
    (void) x16, (void) T, (void) K, (void) x8, (void) amax_in, (void) scale_out, (void) s;
#endif
}
void to_fp8_e4m3_rows(const float* x, int T, int K, uint8_t* x8, float* xsc, cudaStream_t s) {
#if !defined(MAYA_USE_HIP)
    if (T <= 0 || K <= 0) return;
    to_fp8_e4m3_rows_kernel<<<(unsigned) T, 256, 0, s>>>(x, K, x8, xsc);
    check("to_fp8_e4m3_rows");
#else
    (void) x, (void) T, (void) K, (void) x8, (void) xsc, (void) s;
#endif
}
#if !defined(MAYA_USE_HIP)
__global__ void __launch_bounds__(256)
bf16_to_fp8_e4m3_kernel(const uint8_t* __restrict__ w, size_t w_ld_bytes, int N, int K4, uint8_t* __restrict__ w8,
                        float prescale) {
    const size_t tot = (size_t) N * (size_t) K4;
    for (size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x; i < tot; i += (size_t) gridDim.x * blockDim.x) {
        const size_t r = i / (size_t) K4, c4 = i % (size_t) K4;
        const uint2 raw = *(const uint2*) (w + r * w_ld_bytes + c4 * 8);
        const float4 v = bf16x4_to_f32(raw);
        uint32_t out;
        uint16_t lo = f2_to_fp8x2_hw(v.x * prescale, v.y * prescale);
        uint16_t hi = f2_to_fp8x2_hw(v.z * prescale, v.w * prescale);
        out = (uint32_t) lo | ((uint32_t) hi << 16);
        ((uint32_t*) w8)[i] = out;
    }
}
#endif
void bf16_to_fp8_e4m3(const uint16_t* w, size_t w_ld_bytes, int N, int K, uint8_t* w8, float prescale, cudaStream_t s) {
#if !defined(MAYA_USE_HIP)
    if (N <= 0 || K <= 0) return;
    const int K4 = K >> 2;
    const size_t tot = (size_t) N * (size_t) K4;
    bf16_to_fp8_e4m3_kernel<<<(unsigned) std::min<size_t>(4096, (tot + 255) / 256), 256, 0, s>>>(
        (const uint8_t*) w, w_ld_bytes, N, K4, w8, prescale);
    check("bf16_to_fp8_e4m3");
#else
    (void) w, (void) w_ld_bytes, (void) N, (void) K, (void) w8, (void) prescale, (void) s;
#endif
}
__global__ void __launch_bounds__(256)
bf16_to_f16_kernel(const uint8_t* __restrict__ w, size_t w_ld_bytes, int N, int K4, uint16_t* __restrict__ w16,
                   size_t ldd4) {
    const size_t tot = (size_t) N * (size_t) K4;
    for (size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x; i < tot; i += (size_t) gridDim.x * blockDim.x) {
        const size_t r = i / (size_t) K4, c4 = i % (size_t) K4;
        const uint2 raw = *(const uint2*) (w + r * w_ld_bytes + c4 * 8);
        const float4 v = bf16x4_to_f32(raw);
        const __half2 h0 = __floats2half2_rn(v.x, v.y), h1 = __floats2half2_rn(v.z, v.w);
        ((uint2*) w16)[r * ldd4 + c4] = make_uint2(*(const uint32_t*) &h0, *(const uint32_t*) &h1);
    }
}
void bf16_to_f16(const uint16_t* w, size_t w_ld_bytes, int N, int K, uint16_t* w16, cudaStream_t s, size_t ldd) {
    if (N <= 0 || K <= 0) return;
    const int K4 = K >> 2;
    const size_t ldd4 = (ldd > 0 ? ldd : (size_t) K) >> 2;
    const size_t tot = (size_t) N * (size_t) K4;
    bf16_to_f16_kernel<<<(unsigned) std::min<size_t>(4096, (tot + 255) / 256), 256, 0, s>>>(
        (const uint8_t*) w, w_ld_bytes, N, K4, w16, ldd4);
    check("bf16_to_f16");
}
#if !defined(MAYA_USE_HIP)
__global__ void __launch_bounds__(256)
f16_amax_kernel(const __half* __restrict__ x16, size_t n4, float* __restrict__ amax_out) {
    __shared__ float sm[8];
    const int tid = threadIdx.x, wp = tid >> 5, lane = tid & 31;
    float am = 0.0f;
    const uint2* p4 = (const uint2*) x16;
    for (size_t i = (size_t) blockIdx.x * blockDim.x + tid; i < n4; i += (size_t) gridDim.x * blockDim.x) {
        const uint2 u = p4[i];
        const __half2 h0 = *(const __half2*) &u.x, h1 = *(const __half2*) &u.y;
        am = fmaxf(am, fmaxf(fmaxf(fabsf(__low2float(h0)), fabsf(__high2float(h0))),
                             fmaxf(fabsf(__low2float(h1)), fabsf(__high2float(h1)))));
    }
    am = warp_max(am);
    if (lane == 0) sm[wp] = am;
    __syncthreads();
    if (tid == 0) {
        float a = sm[0];
#pragma unroll
        for (int w = 1; w < 8; ++w) a = fmaxf(a, sm[w]);
        atomicMax((int*) amax_out, __float_as_int(a));
    }
}
__global__ void __launch_bounds__(256)
f16_to_fp8_e4m3_cast_kernel(const __half* __restrict__ x16, size_t n4, uint8_t* __restrict__ x8,
                            const float* __restrict__ amax_in, float* __restrict__ scale_out) {
    const float am = *amax_in;
    const float sc = (am > 1e-12f) ? (am / 448.0f) : 1.0f;
    const float inv = (am > 1e-12f) ? (448.0f / am) : 1.0f;
    if (blockIdx.x == 0 && threadIdx.x == 0 && scale_out) *scale_out = sc;
    const uint2* p4 = (const uint2*) x16;
    uint32_t* o4 = (uint32_t*) x8;
    for (size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x; i < n4; i += (size_t) gridDim.x * blockDim.x) {
        const uint2 u = p4[i];
        const __half2 h0 = *(const __half2*) &u.x, h1 = *(const __half2*) &u.y;
        const uint16_t lo = f2_to_fp8x2_s(__low2float(h0) * inv, __high2float(h0) * inv);
        const uint16_t hi = f2_to_fp8x2_s(__low2float(h1) * inv, __high2float(h1) * inv);
        o4[i] = (uint32_t) lo | ((uint32_t) hi << 16);
    }
}
// Fused Q8 KV cache -> FP8 E4M3 K8 [row][KR] + transposed VT8 [KL][vt_stride] in one coalesced 32x32 SMEM tile pass!
__global__ void __launch_bounds__(256)
kv_deq_fp8_k_vt_kernel(const uint8_t* __restrict__ cache, int ring, int kv_lora, int n_rot, int rb, int k0, int n,
                       int n_pad, int dst_off, int vt_stride, uint8_t* __restrict__ K8, uint8_t* __restrict__ VT8,
                       float prescale) {
    __shared__ uint8_t sm[32][33];
    const int KR = kv_lora + n_rot;
    const int j0 = (int) blockIdx.x * 32;
    const int c0 = (int) blockIdx.y * 32;
    const int tx = threadIdx.x, ty = threadIdx.y;   // 32 x 8 = 256 threads
    const int c = c0 + tx;
    const bool is_lat = (c < kv_lora);
#pragma unroll
    for (int r = ty; r < 32; r += 8) {
        const int j = j0 + r;
        uint8_t fp8v = 0;
        if (j < n && c < KR) {
            const size_t src_r = (ring > 0) ? (size_t) ((k0 + j) % ring) : (size_t) (k0 + j);
            const uint8_t* rp = cache + src_r * (size_t) rb;
            float val;
            if (is_lat) {
                const int8_t qv = (int8_t) rp[c];
                const float d = __half2float(*(const __half*) (rp + kv_lora + 2 * (c >> 5)));
                val = d * (float) qv;
            } else {
                val = __half2float(*(const __half*) (rp + kv_lora + kv_lora / 16 + 2 * (c - kv_lora)));
            }
            fp8v = f1_to_fp8_s(val * prescale);
        }
        if (j < n_pad && c < KR) K8[(size_t) (dst_off + j) * (size_t) KR + c] = fp8v;
        if (c0 < kv_lora) sm[r][tx] = fp8v;
    }
    if (c0 < kv_lora) {
        __syncthreads();
        const int j_out = j0 + tx;
        if (j_out < n_pad) {
#pragma unroll
            for (int r = ty; r < 32; r += 8) {
                const int c_out = c0 + r;
                if (c_out < kv_lora) VT8[(size_t) c_out * (size_t) vt_stride + (size_t) (dst_off + j_out)] = sm[tx][r];
            }
        }
    }
}
#endif
void f16_to_fp8_e4m3_tensor(const uint16_t* x16, int T, int K, uint8_t* x8, float* amax_tmp, float* scale_out,
                            cudaStream_t s) {
#if !defined(MAYA_USE_HIP)
    if (T <= 0 || K <= 0) return;
    const size_t n4 = (size_t) T * (size_t) (K >> 2);
    sm_zero_f32_scalar(amax_tmp, s);
    const unsigned b1 = (unsigned) std::max<size_t>(1, std::min<size_t>(256, (n4 + 255) / 256));
    f16_amax_kernel<<<b1, 256, 0, s>>>((const __half*) x16, n4, amax_tmp);
    const unsigned b2 = (unsigned) std::max<size_t>(1, std::min<size_t>(512, (n4 + 255) / 256));
    f16_to_fp8_e4m3_cast_kernel<<<b2, 256, 0, s>>>((const __half*) x16, n4, x8, amax_tmp, scale_out);
    check("f16_to_fp8_e4m3_tensor");
#else
    (void) x16, (void) T, (void) K, (void) x8, (void) amax_tmp, (void) scale_out, (void) s;
#endif
}
void kv_deq_fp8_k_vt(const uint16_t* cache, int ring, int kv_lora, int n_rot, int k0, int n, int n_pad, int dst_off,
                     int vt_stride, uint8_t* K8, uint8_t* VT8, float prescale, cudaStream_t s) {
#if !defined(MAYA_USE_HIP)
    if (n_pad <= 0) return;
    const int KR = kv_lora + n_rot;
    const dim3 grid((unsigned) ((n_pad + 31) / 32), (unsigned) ((KR + 31) / 32));
    const dim3 block(32, 8);
    kv_deq_fp8_k_vt_kernel<<<grid, block, 0, s>>>((const uint8_t*) cache, ring, kv_lora, n_rot,
                                                  (int) kv_q8_row_bytes(kv_lora, n_rot), k0, n, n_pad, dst_off,
                                                  vt_stride, K8, VT8, prescale);
    check("kv_deq_fp8_k_vt");
#else
    (void) cache, (void) ring, (void) kv_lora, (void) n_rot, (void) k0, (void) n, (void) n_pad, (void) dst_off,
        (void) vt_stride, (void) K8, (void) VT8, (void) prescale, (void) s;
#endif
}
void q80_to_fp8_e4m3(const uint8_t* w, size_t w_ld, int N, int K, uint8_t* w8, float prescale, cudaStream_t s) {
#if !defined(MAYA_USE_HIP)
    if (N <= 0 || K <= 0) return;
    const int nkb = K / 32;
    const size_t total_blk = (size_t) N * (size_t) nkb;
    q80_to_fp8_e4m3_kernel<<<(unsigned) ((total_blk + 31) / 32), 256, 0, s>>>(w, w_ld, N, nkb, w8, prescale, nullptr,
                                                                              nullptr);
    check("q80_to_fp8_e4m3");
#else
    (void) w, (void) w_ld, (void) N, (void) K, (void) w8, (void) prescale, (void) s;
#endif
}
void q80_to_fp8_e4m3_dyn(const uint8_t* w, size_t w_ld, int N, int K, uint8_t* w8, float* amax_tmp, float* scale_out,
                         cudaStream_t s) {
#if !defined(MAYA_USE_HIP)
    if (N <= 0 || K <= 0) return;
    const int nkb = K / 32;
    const size_t total_blk = (size_t) N * (size_t) nkb;
    cudaMemsetAsync(amax_tmp, 0, sizeof(float), s);
    q80_amax_kernel<<<(unsigned) std::max<size_t>(1, std::min<size_t>(256, (total_blk + 255) / 256)), 256, 0, s>>>(
        w, w_ld, N, nkb, amax_tmp);
    q80_to_fp8_e4m3_kernel<<<(unsigned) ((total_blk + 31) / 32), 256, 0, s>>>(w, w_ld, N, nkb, w8, 1.0f, amax_tmp,
                                                                              scale_out);
    check("q80_to_fp8_e4m3_dyn");
#else
    (void) w, (void) w_ld, (void) N, (void) K, (void) w8, (void) amax_tmp, (void) scale_out, (void) s;
#endif
}
__global__ void __launch_bounds__(256)
expand_bf16_kernel(const float* __restrict__ e, int hc, int E, size_t n4, uint16_t* __restrict__ x16) {
    const int E4 = E >> 2, hcE4 = hc * E4;
    for (size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x; i < n4; i += (size_t) gridDim.x * blockDim.x) {
        const size_t t = i / (size_t) hcE4, d4 = i % (size_t) E4;
        const float4 v = *(const float4*) (e + t * (size_t) E + d4 * 4);
        ((uint2*) x16)[i] = f32_to_bf16x4(v);
    }
}
__global__ void __launch_bounds__(256)
expand_bf16_from_bf16_kernel(const uint16_t* __restrict__ e16, int hc, int E, size_t n4, uint16_t* __restrict__ x16) {
    const int E4 = E >> 2, hcE4 = hc * E4;
    for (size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x; i < n4; i += (size_t) gridDim.x * blockDim.x) {
        const size_t t = i / (size_t) hcE4, d4 = i % (size_t) E4;
        ((uint2*) x16)[i] = ((const uint2*) e16)[t * (size_t) E4 + d4];
    }
}
void expand_streams_bf16_from_bf16(const uint16_t* e16, int T, int hc, int E, uint16_t* x16, cudaStream_t s) {
    const size_t n4 = (size_t) T * (size_t) hc * (size_t) (E >> 2);
    if (n4 == 0) return;
    expand_bf16_from_bf16_kernel<<<(unsigned) std::min<size_t>(4096, (n4 + 255) / 256), 256, 0, s>>>(e16, hc, E, n4,
                                                                                                      x16);
    check("expand_streams_bf16_from_bf16");
}
void expand_streams_bf16(const float* e, int T, int hc, int E, uint16_t* x16, cudaStream_t s) {
    const size_t n4 = (size_t) T * (size_t) hc * (size_t) (E >> 2);
    if (n4 == 0) return;
    expand_bf16_kernel<<<(unsigned) std::min<size_t>(4096, (n4 + 255) / 256), 256, 0, s>>>(e, hc, E, n4, x16);
    check("expand_streams_bf16");
}
__global__ void expand_kernel(const float* __restrict__ e, int hc, int E, size_t n, float* __restrict__ x) {
    for (size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t) gridDim.x * blockDim.x) {
        const size_t t = i / ((size_t) hc * E), d = i % (size_t) E;
        x[i] = e[t * (size_t) E + d];
    }
}
void expand_streams(const float* e, int T, int hc, int E, float* x, cudaStream_t s) {
    const size_t n = (size_t) T * hc * E;
    if (n == 0) return;
    expand_kernel<<<(unsigned) std::min<size_t>(4096, (n + 255) / 256), 256, 0, s>>>(e, hc, E, n, x);
    check("expand_streams");
}
unsigned wait_timeouts() {
    unsigned n = 0;
    if (cudaMemcpyFromSymbol(&n, g_wait_timeouts, sizeof n) != cudaSuccess) {
        cudaGetLastError();
        return 0;
    }
    return n;
}

void top1(const float* row, int n, float* out, cudaStream_t s) {
    static const bool one = std::getenv("HY4_TOP1_ONE") != nullptr;   // (the earlier one-block kernel)
    if (one) {
        top1_kernel<<<1, 1024, 0, s>>>(row, n, out);
    } else {
        const int blocks = std::max(1, std::min(kTop1Blocks, (n + 4095) / 4096));
        top1_multi_kernel<false><<<blocks, 256, 0, s>>>(row, n, out);
    }
    check("top1");
}
void top1_part(const float* row, int n, float* out, cudaStream_t s) {
    const int blocks = std::max(1, std::min(kTop1Blocks, (n + 4095) / 4096));
    top1_multi_kernel<true><<<blocks, 256, 0, s>>>(row, n, out);
    check("top1_part");
}
// a block a row (256 threads): each thread's first largest of its stride, then the warps' and the block's - of equal
// values the lower index
__global__ void __launch_bounds__(256) row_top_kernel(const float* __restrict__ x, int n, size_t ld, int i0,
                                                      float* __restrict__ out) {
    __shared__ float sv[8];
    __shared__ int si[8];
    const float* row = x + (size_t) blockIdx.x * ld;
    float best = -INFINITY;
    int bi = 0x7fffffff;
    int nan = 0;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        const float v = row[i];
        nan |= v != v;
        if (v > best) best = v, bi = i;
    }
    nan = __syncthreads_or(nan);
    const int w = threadIdx.x >> 5, l = threadIdx.x & 31;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        const float ob = __shfl_xor_sync(0xffffffffu, best, o);
        const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
        if (ob > best || (ob == best && oi < bi)) best = ob, bi = oi;
    }
    if (l == 0) sv[w] = best, si[w] = bi;
    __syncthreads();
    if (threadIdx.x == 0) {
        for (int k = 1; k < (int) (blockDim.x >> 5); ++k)
            if (sv[k] > sv[0] || (sv[k] == sv[0] && si[k] < si[0])) sv[0] = sv[k], si[0] = si[k];
        const bool none = nan || si[0] == 0x7fffffff;
        out[2 * blockIdx.x] = __int_as_float(none ? -1 : i0 + si[0]);
        out[2 * blockIdx.x + 1] = sv[0];
    }
}
// Multi-block parallel argmax for wide vocabularies (e.g. 120,832) when rows <= 16:
// eliminates single-CU bottleneck in row_top_kernel (~155 us -> ~6 us on 40-CU RDNA3.5) with bit-exact NaN and tie-breaking.
static constexpr int kRowTopBlocks = 64;
static constexpr int kRowTopMaxRows = 16;

struct RowTopPart {
    float val;
    int idx;
    int nan;
};

__global__ void __launch_bounds__(256) row_top_part_kernel(const float* __restrict__ x, int n, size_t ld,
                                                           RowTopPart* __restrict__ parts) {
    __shared__ float sv[8];
    __shared__ int si[8];
    const int row_i = (int) blockIdx.y;
    const int blk = (int) blockIdx.x;
    const float* row = x + (size_t) row_i * ld;
    const int stride = kRowTopBlocks * 256;
    float best = -INFINITY;
    int bi = 0x7fffffff;
    int nan = 0;
    for (int i = blk * 256 + (int) threadIdx.x; i < n; i += stride) {
        const float v = row[i];
        nan |= v != v;
        if (v > best) best = v, bi = i;
    }
    nan = __syncthreads_or(nan);
    const int w = threadIdx.x >> 5, l = threadIdx.x & 31;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        const float ob = __shfl_xor_sync(0xffffffffu, best, o);
        const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
        if (ob > best || (ob == best && oi < bi)) best = ob, bi = oi;
    }
    if (l == 0) sv[w] = best, si[w] = bi;
    __syncthreads();
    if (threadIdx.x == 0) {
        for (int k = 1; k < 8; ++k)
            if (sv[k] > sv[0] || (sv[k] == sv[0] && si[k] < si[0])) sv[0] = sv[k], si[0] = si[k];
        parts[row_i * kRowTopBlocks + blk] = {sv[0], si[0], nan};
    }
}

__global__ void __launch_bounds__(64) row_top_merge_kernel(const RowTopPart* __restrict__ parts, int i0,
                                                           float* __restrict__ out) {
    __shared__ float sv[2];
    __shared__ int si[2];
    const int row_i = (int) blockIdx.x;
    const int tid = (int) threadIdx.x;
    const RowTopPart p = parts[row_i * kRowTopBlocks + tid];
    float best = p.val;
    int bi = p.idx;
    const int nan = __syncthreads_or(p.nan);
    const int w = tid >> 5, l = tid & 31;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        const float ob = __shfl_xor_sync(0xffffffffu, best, o);
        const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
        if (ob > best || (ob == best && oi < bi)) best = ob, bi = oi;
    }
    if (l == 0) sv[w] = best, si[w] = bi;
    __syncthreads();
    if (tid == 0) {
        if (sv[1] > sv[0] || (sv[1] == sv[0] && si[1] < si[0])) sv[0] = sv[1], si[0] = si[1];
        const bool none = nan || si[0] == 0x7fffffff;
        out[2 * row_i] = __int_as_float(none ? -1 : i0 + si[0]);
        out[2 * row_i + 1] = sv[0];
    }
}

static RowTopPart* row_top_scratch(cudaStream_t s, bool allow_alloc) {
    static std::mutex mu;
    static RowTopPart* bufs[64] = {};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) {
        (void) cudaGetLastError();
        return nullptr;
    }
    if (bufs[dev] != nullptr) return bufs[dev];
    if (!allow_alloc) return nullptr;
#if !defined(MAYA_USE_SYCL)
    if (s != nullptr) {
        cudaStreamCaptureStatus cs = cudaStreamCaptureStatusNone;
        if (cudaStreamIsCapturing(s, &cs) != cudaSuccess || cs != cudaStreamCaptureStatusNone) {
            (void) cudaGetLastError();
            return nullptr;
        }
    }
#endif
    std::lock_guard<std::mutex> lk(mu);
    if (bufs[dev] != nullptr) return bufs[dev];
    RowTopPart* p = nullptr;
    if (cudaMalloc(&p, sizeof(RowTopPart) * (size_t) kRowTopMaxRows * kRowTopBlocks) == cudaSuccess) {
        bufs[dev] = p;
    } else {
        (void) cudaGetLastError();
    }
    return bufs[dev];
}

void row_top_reserve() { (void) row_top_scratch(nullptr, true); }

void row_top(const float* x, int rows, int n, size_t ld, int i0, float* out, cudaStream_t s) {
    if (rows <= 0) return;
    if (rows <= kRowTopMaxRows && n >= 16384) {
        if (RowTopPart* parts = row_top_scratch(s, true)) {
            row_top_part_kernel<<<dim3(kRowTopBlocks, (unsigned) rows), 256, 0, s>>>(x, n, ld, parts);
            row_top_merge_kernel<<<(unsigned) rows, 64, 0, s>>>(parts, i0, out);
            check("row_top_par");
            return;
        }
    }
    row_top_kernel<<<rows, 256, 0, s>>>(x, n, ld, i0, out);
    check("row_top");
}
__device__ __forceinline__ void top2_push(float& v1, int& i1, float& v2, int& i2, float v, int id) {
    if (v > v1 || (v == v1 && id < i1)) {
        v2 = v1;
        i2 = i1;
        v1 = v;
        i1 = id;
    } else if (v > v2 || (v == v2 && id < i2)) {
        v2 = v;
        i2 = id;
    }
}
__global__ void __launch_bounds__(256) row_sample_part_kernel(const float* __restrict__ x, int n, size_t ld, int i0,
                                                              float temp, uint64_t seed, DraftIds drafts,
                                                              float* __restrict__ out) {
    __shared__ float sm_max[8], sm_z[8], sm_g1[8], sm_g2[8];
    __shared__ int sm_ai[8], sm_i1[8], sm_i2[8];
    __shared__ float row_max;
    const int r = (int) blockIdx.x;
    const float* row = x + (size_t) r * ld;
    const int w = threadIdx.x >> 5, l = threadIdx.x & 31;
    // Pass 1: fast local max + NaN check (identical cost to row_top_kernel, ~6 us)
    float best = -INFINITY;
    int bi = 0x7fffffff;
    int nan = 0;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        const float v = row[i];
        nan |= v != v;
        if (v > best) best = v, bi = i;
    }
    nan = __syncthreads_or(nan);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        const float ob = __shfl_xor_sync(0xffffffffu, best, o);
        const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
        if (ob > best || (ob == best && oi < bi)) best = ob, bi = oi;
    }
    if (l == 0) sm_max[w] = best, sm_ai[w] = bi;
    __syncthreads();
    if (threadIdx.x == 0) {
        for (int k = 1; k < 8; ++k)
            if (sm_max[k] > sm_max[0] || (sm_max[k] == sm_max[0] && sm_ai[k] < sm_ai[0]))
                sm_max[0] = sm_max[k], sm_ai[0] = sm_ai[k];
        row_max = sm_max[0];
    }
    __syncthreads();
    // Pass 2: only evaluate exp & Gumbel-Max on tokens within 28*T of m_p (<0.5% of vocab; exp(-28)=6.9e-13)
    const float mp = row_max;
    const float inv_t = 1.0f / temp;
    const float cut = mp - 28.0f * temp;
    const uint64_t rseed = seed ^ ((uint64_t) (uint32_t) r * 0x9e3779b97f4a7c15ull);
    float zs = 0.0f, g1 = -INFINITY, g2 = -INFINITY;
    int i1 = 0x7fffffff, i2 = 0x7fffffff;
    if (!nan && mp > -INFINITY) {
        for (int i = threadIdx.x; i < n; i += blockDim.x) {
            const float v = row[i];
            if (v < cut) continue;
            zs += __expf((v - mp) * inv_t);
            const int gid = i0 + i;
            uint64_t h = rseed ^ (uint64_t) (uint32_t) gid;
            h = (h ^ (h >> 30)) * 0xbf58476d1ce4e5b9ull;
            h = (h ^ (h >> 27)) * 0x94d049bb133111ebull;
            h ^= (h >> 31);
            const uint32_t u31 = (uint32_t) (h >> 33);
            const float e = fminf(((float) u31 + 0.5f) * 4.6566128730773926e-10f, 0.99999994f);
            const float g = -__logf(-log1pf(-e));
            top2_push(g1, i1, g2, i2, v * inv_t + g, gid);
        }
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        zs += __shfl_xor_sync(0xffffffffu, zs, o);
        const float og1 = __shfl_xor_sync(0xffffffffu, g1, o);
        const int oi1 = __shfl_xor_sync(0xffffffffu, i1, o);
        const float og2 = __shfl_xor_sync(0xffffffffu, g2, o);
        const int oi2 = __shfl_xor_sync(0xffffffffu, i2, o);
        if (oi1 != i1 && oi1 != i2) top2_push(g1, i1, g2, i2, og1, oi1);
        if (oi2 != i1 && oi2 != i2) top2_push(g1, i1, g2, i2, og2, oi2);
    }
    if (l == 0) {
        sm_z[w] = zs;
        sm_g1[w] = g1;
        sm_i1[w] = i1;
        sm_g2[w] = g2;
        sm_i2[w] = i2;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        float ztot = sm_z[0];
        for (int k = 1; k < 8; ++k) {
            ztot += sm_z[k];
            if (sm_i1[k] != sm_i1[0] && sm_i1[k] != sm_i2[0])
                top2_push(sm_g1[0], sm_i1[0], sm_g2[0], sm_i2[0], sm_g1[k], sm_i1[k]);
            if (sm_i2[k] != sm_i1[0] && sm_i2[k] != sm_i2[0])
                top2_push(sm_g1[0], sm_i1[0], sm_g2[0], sm_i2[0], sm_g2[k], sm_i2[k]);
        }
        const int did = drafts.id[r];
        const float dlog = (did >= i0 && did < i0 + n) ? row[did - i0] : -INFINITY;
        const bool none = nan || sm_ai[0] == 0x7fffffff;
        float* o = out + (size_t) r * 8;
        o[0] = mp;
        o[1] = ztot;
        o[2] = dlog;
        o[3] = sm_g1[0];
        o[4] = __int_as_float(sm_i1[0] == 0x7fffffff ? -1 : sm_i1[0]);
        o[5] = sm_g2[0];
        o[6] = __int_as_float(sm_i2[0] == 0x7fffffff ? -1 : sm_i2[0]);
        o[7] = __int_as_float(none ? -1 : i0 + sm_ai[0]);
    }
}
void row_sample_part(const float* x, int rows, int n, size_t ld, int i0, float temperature, uint64_t seed,
                     DraftIds drafts, float* out, cudaStream_t s) {
    if (rows <= 0) return;
    row_sample_part_kernel<<<rows, 256, 0, s>>>(x, n, ld, i0, temperature, seed, drafts, out);
    check("row_sample_part");
}
// Exact per-GPU top-K extraction (1 <= top_k <= 64) using a 128-bin histogram (0.25 logit width) below m_p.
// Writes 130 floats per row: pair 0 = (bits(count), m_p), pairs 1..count = (bits(id), logit).
__global__ void __launch_bounds__(256) row_topk_part_kernel(const float* __restrict__ x, int n, size_t ld, int i0,
                                                            int top_k, float* __restrict__ out) {
    __shared__ float sm_max[8];
    __shared__ int hist[128];
    __shared__ float bv[512];
    __shared__ int bi[512];
    __shared__ int b_cut, eq_cnt, out_cnt, s_nan;
    __shared__ float s_mp;
    const int r = (int) blockIdx.x;
    const float* row = x + (size_t) r * ld;
    const int tid = (int) threadIdx.x, w = tid >> 5, l = tid & 31;
    const int K = top_k < n ? top_k : n;
    float best = -INFINITY;
    int nan = 0;
    for (int i = tid; i < n; i += 256) {
        const float v = row[i];
        nan |= v != v;
        if (v > best) best = v;
    }
    nan = __syncthreads_or(nan);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) best = fmaxf(best, __shfl_xor_sync(0xffffffffu, best, o));
    if (l == 0) sm_max[w] = best;
    if (tid < 128) hist[tid] = 0;
    __syncthreads();
    if (tid == 0) {
        float mp = sm_max[0];
        for (int k = 1; k < 8; ++k) mp = fmaxf(mp, sm_max[k]);
        s_mp = mp;
        s_nan = nan || !(mp > -INFINITY);
        out_cnt = 0;
        eq_cnt = 0;
    }
    __syncthreads();
    float* o = out + (size_t) r * 130;
    if (s_nan) {
        if (tid == 0) o[0] = __int_as_float(-1), o[1] = -INFINITY;
        return;
    }
    const float mp = s_mp;
    // Pass 2: 128-bin histogram in [mp - 31.75, mp] (bin width 0.25; skip bin >= 127 to avoid atomic contention!)
    for (int i = tid; i < n; i += 256) {
        const float d = mp - row[i];
        if (d < 31.75f) {
            int b = (int) (d * 4.0f);
            if (b < 0) b = 0;
            if (b < 127) atomicAdd(&hist[b], 1);
        }
    }
    __syncthreads();
    if (tid == 0) {
        int acc = 0, bc = 127;
        for (int b = 0; b < 127; ++b) {
            if (acc + hist[b] >= K) {
                bc = b;
                break;
            }
            acc += hist[b];
        }
        b_cut = bc;
    }
    __syncthreads();
    const int bc = b_cut;
    const float hi_d = (float) bc * 0.25f;
    const float lo_d = (bc < 127) ? (float) (bc + 1) * 0.25f : 31.75f;
    // Pass 3: elements strictly above boundary bin go straight to output; boundary bin goes to shared mem bv/bi
    for (int i = tid; i < n; i += 256) {
        const float v = row[i];
        const float d = mp - v;
        if (d < hi_d) {
            const int slot = atomicAdd(&out_cnt, 1);
            if (slot < 64) {
                o[2 * (slot + 1)] = __int_as_float(i0 + i);
                o[2 * (slot + 1) + 1] = v;
            }
        } else if (bc < 127 && d < lo_d) {
            const int slot = atomicAdd(&eq_cnt, 1);
            if (slot < 512) {
                bv[slot] = v;
                bi[slot] = i0 + i;
            }
        }
    }
    __syncthreads();
    // Select the remaining `need = K - out_cnt` largest elements from the single boundary bin bv[0..ec-1]
    const int oc0 = out_cnt < 64 ? out_cnt : 64;
    const int ec = eq_cnt < 512 ? eq_cnt : 512;
    const int need = (bc < 127 && K > oc0) ? (K - oc0) : 0;
    const int take = need < ec ? need : ec;
    __shared__ float sw_v[8];
    __shared__ int sw_i[8], sw_p[8];
    for (int s = 0; s < take; ++s) {
        float lv = -INFINITY;
        int li = 0x7fffffff, lp = -1;
        for (int p = tid; p < ec; p += 256) {
            const float v = bv[p];
            const int id = bi[p];
            if (v > lv || (v == lv && id < li)) lv = v, li = id, lp = p;
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, lv, off);
            const int oi = __shfl_xor_sync(0xffffffffu, li, off);
            const int op = __shfl_xor_sync(0xffffffffu, lp, off);
            if (ov > lv || (ov == lv && oi < li)) lv = ov, li = oi, lp = op;
        }
        if (l == 0) sw_v[w] = lv, sw_i[w] = li, sw_p[w] = lp;
        __syncthreads();
        if (tid == 0) {
            float mv = sw_v[0];
            int mi = sw_i[0], mp2 = sw_p[0];
            for (int k = 1; k < 8; ++k)
                if (sw_v[k] > mv || (sw_v[k] == mv && sw_i[k] < mi)) mv = sw_v[k], mi = sw_i[k], mp2 = sw_p[k];
            if (mp2 >= 0) {
                const int slot = oc0 + s;
                o[2 * (slot + 1)] = __int_as_float(mi);
                o[2 * (slot + 1) + 1] = mv;
                bv[mp2] = -INFINITY;
            }
        }
        __syncthreads();
    }
    if (tid == 0) {
        o[0] = __int_as_float(oc0 + take);
        o[1] = mp;
    }
}
void row_topk_part(const float* x, int rows, int n, size_t ld, int i0, int top_k, float* out, cudaStream_t s) {
    if (rows <= 0) return;
    row_topk_part_kernel<<<rows, 256, 0, s>>>(x, n, ld, i0, top_k, out);
    check("row_topk_part");
}
int errors() { return g_err.exchange(0); }
std::string first_fault() {
    std::lock_guard<std::mutex> lk(g_fault_mu);
    return g_fault;
}
void set_mix_out(float* p) { g_mix_out = p; }

namespace {

__global__ void __launch_bounds__(256)
publish_req_kernel(const float4* __restrict__ lat4, size_t n_lat4,
                   const float4* __restrict__ ids4, size_t n_ids4,
                   const float4* __restrict__ rw4, size_t n_rw4,
                   float4* __restrict__ dst4, unsigned* flag, unsigned v) {
    const size_t tot = n_lat4 + n_ids4 + n_rw4;
    for (size_t i = threadIdx.x; i < tot; i += blockDim.x) {
        const float4 val = i < n_lat4 ? lat4[i] : (i < n_lat4 + n_ids4 ? ids4[i - n_lat4] : rw4[i - n_lat4 - n_ids4]);
        dst4[i] = val;
    }
    __threadfence_system();
    __syncthreads();
    if (threadIdx.x == 0) {
        *(volatile unsigned*) flag = v;
        __threadfence_system();
    }
}

__global__ void __launch_bounds__(256)
wait_pull_req_kernel(const unsigned* flag, unsigned v, const float4* __restrict__ src4,
                     float4* __restrict__ lat4, size_t n_lat4,
                     float4* __restrict__ ids4, size_t n_ids4,
                     float4* __restrict__ rw4, size_t n_rw4) {
    wait_for(flag, v);
    const size_t tot = n_lat4 + n_ids4 + n_rw4;
    for (size_t i = threadIdx.x; i < tot; i += blockDim.x) {
        const float4 val = maya::kernels::ld_fresh_v(src4 + i);
        if (i < n_lat4) lat4[i] = val;
        else if (i < n_lat4 + n_ids4) ids4[i - n_lat4] = val;
        else rw4[i - n_lat4 - n_ids4] = val;
    }
}

__global__ void __launch_bounds__(256)
publish_req_q8_kernel(const float* __restrict__ lat, const float4* __restrict__ ids4, size_t n_ids4,
                      const float4* __restrict__ rw4, size_t n_rw4,
                      int T, int lat_dim, float4* __restrict__ dst4,
                      unsigned* flag, unsigned v, int8_t* __restrict__ q_out, float* __restrict__ d_out, int dup,
                      const unsigned* v_base) {
    const int tid = threadIdx.x, wp = tid >> 5, lane = tid & 31;
    const int nb_row = lat_dim >> 5;
    const int nb_tot = T * nb_row;
    const size_t n_q4 = ((size_t) T * (size_t) lat_dim) >> 4;
    const size_t n_d4 = ((size_t) nb_tot) >> 2;
    float* dst_d = (float*) (dst4 + n_q4);
    float4* dst_ids4 = dst4 + n_q4 + n_d4;
    float4* dst_rw4 = dst_ids4 + n_ids4;

    for (int b = wp; b < nb_tot; b += 8) {
        const int t = b / nb_row, br = b % nb_row;
        const float val = lat[(size_t) t * (size_t) lat_dim + (size_t) br * 32 + lane];
        const float am = warp_max(fabsf(val));
        const float sc = am / 127.0f;
        const int8_t c = (int8_t) (am > 0.0f ? __float2int_rn(val / sc) : 0);
        if (q_out != nullptr) {
            if (!dup) {
                q_out[(size_t) b * 32 + lane] = c;
                if (lane == 0) d_out[b] = sc;
            } else {
                const size_t r0 = (size_t) (2 * t) * (size_t) lat_dim + (size_t) br * 32 + lane;
                q_out[r0] = c;
                q_out[r0 + (size_t) lat_dim] = c;
                if (lane == 0) {
                    const size_t dr = (size_t) (2 * t) * (size_t) nb_row + (size_t) br;
                    d_out[dr] = sc;
                    d_out[dr + (size_t) nb_row] = sc;
                }
            }
        }
        const uint32_t u0 = (uint32_t) (uint8_t) c;
        const uint32_t u1 = __shfl_down_sync(0xffffffffu, u0, 1);
        const uint32_t u2 = __shfl_down_sync(0xffffffffu, u0, 2);
        const uint32_t u3 = __shfl_down_sync(0xffffffffu, u0, 3);
        const uint32_t p32 = u0 | (u1 << 8) | (u2 << 16) | (u3 << 24);
        const uint32_t w1 = __shfl_down_sync(0xffffffffu, p32, 4);
        const uint32_t w2 = __shfl_down_sync(0xffffffffu, p32, 8);
        const uint32_t w3 = __shfl_down_sync(0xffffffffu, p32, 12);
        if (lane == 0 || lane == 16)
            ((uint4*) dst4)[(size_t) b * 2 + (lane >> 4)] = make_uint4(p32, w1, w2, w3);
        if (lane == 0) dst_d[b] = sc;
    }
    for (size_t i = tid; i < n_ids4; i += blockDim.x) dst_ids4[i] = ids4[i];
    for (size_t i = tid; i < n_rw4; i += blockDim.x) dst_rw4[i] = rw4[i];
    __threadfence_system();
    __syncthreads();
    if (tid == 0) {
        const unsigned tv = v_base ? (*v_base + v) : v;
        st_flag_rel_sys(flag, tv);
    }
}

__global__ void __launch_bounds__(256)
publish_route_q8_kernel(const float4* __restrict__ q_in4, const float4* __restrict__ d_in4, int dup_in,
                        const float4* __restrict__ ids4, size_t n_ids4,
                        const float4* __restrict__ rw4, size_t n_rw4,
                        int T, int lat_dim, float4* __restrict__ dst4,
                        unsigned* flag, unsigned v, const unsigned* v_base) {
    const int tid = threadIdx.x;
    const size_t row_q4 = (size_t) lat_dim >> 4;
    const size_t row_d4 = (size_t) lat_dim >> 7;
    const size_t n_q4 = (size_t) T * row_q4;
    const size_t n_d4 = (size_t) T * row_d4;
    float4* dst_d4 = dst4 + n_q4;
    float4* dst_ids4 = dst_d4 + n_d4;
    float4* dst_rw4 = dst_ids4 + n_ids4;
    for (size_t i = tid; i < n_q4; i += blockDim.x) {
        const size_t si = dup_in ? ((i / row_q4) * 2 * row_q4 + (i % row_q4)) : i;
        dst4[i] = q_in4[si];
    }
    for (size_t i = tid; i < n_d4; i += blockDim.x) {
        const size_t si = dup_in ? ((i / row_d4) * 2 * row_d4 + (i % row_d4)) : i;
        dst_d4[i] = d_in4[si];
    }
    for (size_t i = tid; i < n_ids4; i += blockDim.x) dst_ids4[i] = ids4[i];
    for (size_t i = tid; i < n_rw4; i += blockDim.x) dst_rw4[i] = rw4[i];
    __threadfence_system();
    __syncthreads();
    if (tid == 0) {
        const unsigned tv = v_base ? (*v_base + v) : v;
        st_flag_rel_sys(flag, tv);
    }
}

__global__ void __launch_bounds__(256)
wait_pull_req_q8_kernel(const unsigned* flag, unsigned v, const float4* __restrict__ src4,
                        float4* __restrict__ q_out4, float4* __restrict__ d_out4, int dup,
                        float4* __restrict__ ids4, size_t n_ids4,
                        float4* __restrict__ rw4, size_t n_rw4, int T, int lat_dim, const unsigned* v_base) {
    wait_for(flag, v_base ? (*v_base + v) : v);
    const size_t row_q4 = (size_t) lat_dim >> 4;
    const size_t row_d4 = (size_t) lat_dim >> 7;
    const size_t n_q4 = (size_t) T * row_q4;
    const size_t n_d4 = (size_t) T * row_d4;
    const float4* src_d4 = src4 + n_q4;
    const float4* src_ids4 = src_d4 + n_d4;
    const float4* src_rw4 = src_ids4 + n_ids4;
    for (size_t i = threadIdx.x; i < n_q4; i += blockDim.x) {
        const float4 val = maya::kernels::ld_fresh_v(src4 + i);
        if (!dup) {
            q_out4[i] = val;
        } else {
            const size_t t = i / row_q4, col = i % row_q4;
            q_out4[(size_t) (2 * t) * row_q4 + col] = val;
            q_out4[(size_t) (2 * t + 1) * row_q4 + col] = val;
        }
    }
    for (size_t i = threadIdx.x; i < n_d4; i += blockDim.x) {
        const float4 val = maya::kernels::ld_fresh_v(src_d4 + i);
        if (!dup) {
            d_out4[i] = val;
        } else {
            const size_t t = i / row_d4, col = i % row_d4;
            d_out4[(size_t) (2 * t) * row_d4 + col] = val;
            d_out4[(size_t) (2 * t + 1) * row_d4 + col] = val;
        }
    }
    for (size_t i = threadIdx.x; i < n_ids4; i += blockDim.x) ids4[i] = maya::kernels::ld_fresh_v(src_ids4 + i);
    for (size_t i = threadIdx.x; i < n_rw4; i += blockDim.x) rw4[i] = maya::kernels::ld_fresh_v(src_rw4 + i);
}

__global__ void __launch_bounds__(256)
publish_1blk_kernel(const float4* __restrict__ src4, float4* __restrict__ dst4, size_t n4, unsigned* flag, unsigned v) {
    for (size_t i = threadIdx.x; i < n4; i += blockDim.x) dst4[i] = src4[i];
    __threadfence_system();
    __syncthreads();
    if (threadIdx.x == 0) {
        *(volatile unsigned*) flag = v;
        __threadfence_system();
    }
}

__global__ void __launch_bounds__(256)
wait_pull_add_kernel(const unsigned* flag, unsigned v, const float4* __restrict__ src4, float4* __restrict__ dst4,
                     size_t n4) {
    wait_for(flag, v);
    for (size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x; i < n4; i += (size_t) gridDim.x * blockDim.x) {
        const float4 a = maya::kernels::ld_fresh_v(src4 + i);
        float4 b = dst4[i];
        b.x += a.x;
        b.y += a.y;
        b.z += a.z;
        b.w += a.w;
        dst4[i] = b;
    }
}

__global__ void __launch_bounds__(256)
wait_pull_add_q8_kernel(const unsigned* flag, unsigned v, const float4* __restrict__ src4, float* __restrict__ dst,
                        size_t n, Q8Out q8) {
    wait_for(flag, v);
    __shared__ __align__(16) float sh_a[256];
    const size_t base = (size_t) blockIdx.x * 256;
    const size_t n4 = n >> 2;
    const size_t base4 = base >> 2;
    if (threadIdx.x < 64 && base4 + threadIdx.x < n4)
        ((float4*) sh_a)[threadIdx.x] = maya::kernels::ld_fresh_v(src4 + base4 + threadIdx.x);
    __syncthreads();
    const size_t idx = base + threadIdx.x;
    if (idx < n) {
        const float sum = dst[idx] + sh_a[threadIdx.x];
        dst[idx] = sum;
        q8_put(sum, idx, q8);
    }
}

}  // namespace

void publish_req(const float* lat, const int* ids, const float* rw, int T, int lat_dim, int nu, float* dst,
                 unsigned* flag, unsigned v, cudaStream_t s) {
    const size_t nl = (size_t) T * (size_t) lat_dim, ni = (size_t) T * (size_t) nu;
    if ((nl & 3) || (ni & 3)) {
        std::fprintf(stderr, "maya-hy4 publish_req: unaligned sizes (%zu, %zu)\n", nl, ni);
        g_err.fetch_add(1);
        return;
    }
    publish_req_kernel<<<1, 256, 0, s>>>((const float4*) lat, nl / 4, (const float4*) ids, ni / 4,
                                         (const float4*) rw, ni / 4, (float4*) dst, flag, v);
    check("publish_req");
    submit(s);
}

void wait_pull_req(const unsigned* flag, unsigned v, const float* src, float* lat, int* ids, float* rw, int T,
                   int lat_dim, int nu, cudaStream_t s) {
    const size_t nl = (size_t) T * (size_t) lat_dim, ni = (size_t) T * (size_t) nu;
    if ((nl & 3) || (ni & 3)) {
        std::fprintf(stderr, "maya-hy4 wait_pull_req: unaligned sizes (%zu, %zu)\n", nl, ni);
        g_err.fetch_add(1);
        return;
    }
    wait_pull_req_kernel<<<1, 256, 0, s>>>(flag, v, (const float4*) src, (float4*) lat, nl / 4, (float4*) ids, ni / 4,
                                           (float4*) rw, ni / 4);
    check("wait_pull_req");
}

void publish_req_q8(const float* lat, const int* ids, const float* rw, int T, int lat_dim, int nu, float* dst,
                    unsigned* flag, unsigned v, int8_t* q_out, float* d_out, bool dup, cudaStream_t s,
                    const unsigned* v_base) {
    const size_t ni = (size_t) T * (size_t) nu;
    if ((lat_dim & 127) || (ni & 3)) {
        std::fprintf(stderr, "maya-hy4 publish_req_q8: unaligned sizes (%d, %zu)\n", lat_dim, ni);
        g_err.fetch_add(1);
        return;
    }
    publish_req_q8_kernel<<<1, 256, 0, s>>>(lat, (const float4*) ids, ni / 4, (const float4*) rw, ni / 4, T, lat_dim,
                                            (float4*) dst, flag, v, q_out, d_out, dup ? 1 : 0, v_base);
    check("publish_req_q8");
    submit(s);
}

void publish_route_q8(const int8_t* q_in, const float* d_in, bool dup_in, const int* ids, const float* rw, int T,
                      int lat_dim, int nu, float* dst, unsigned* flag, unsigned v, cudaStream_t s,
                      const unsigned* v_base) {
    const size_t ni = (size_t) T * (size_t) nu;
    if ((lat_dim & 127) || (ni & 3)) {
        std::fprintf(stderr, "maya-hy4 publish_route_q8: unaligned sizes (%d, %zu)\n", lat_dim, ni);
        g_err.fetch_add(1);
        return;
    }
    publish_route_q8_kernel<<<1, 256, 0, s>>>((const float4*) q_in, (const float4*) d_in, dup_in ? 1 : 0,
                                              (const float4*) ids, ni / 4, (const float4*) rw, ni / 4, T, lat_dim,
                                              (float4*) dst, flag, v, v_base);
    check("publish_route_q8");
    submit(s);
}

void wait_pull_req_q8(const unsigned* flag, unsigned v, const float* src, int8_t* q_out, float* d_out, bool dup,
                      int* ids, float* rw, int T, int lat_dim, int nu, cudaStream_t s, const unsigned* v_base) {
    const size_t ni = (size_t) T * (size_t) nu;
    if ((lat_dim & 127) || (ni & 3)) {
        std::fprintf(stderr, "maya-hy4 wait_pull_req_q8: unaligned sizes (%d, %zu)\n", lat_dim, ni);
        g_err.fetch_add(1);
        return;
    }
    wait_pull_req_q8_kernel<<<1, 256, 0, s>>>(flag, v, (const float4*) src, (float4*) q_out, (float4*) d_out,
                                              dup ? 1 : 0, (float4*) ids, ni / 4, (float4*) rw, ni / 4, T, lat_dim,
                                              v_base);
    check("wait_pull_req_q8");
}

void publish_1blk(const float* src, float* dst, size_t n, unsigned* flag, unsigned v, cudaStream_t s) {
    if (n & 3) {
        std::fprintf(stderr, "maya-hy4 publish_1blk: unaligned size %zu\n", n);
        g_err.fetch_add(1);
        return;
    }
    publish_1blk_kernel<<<1, 256, 0, s>>>((const float4*) src, (float4*) dst, n / 4, flag, v);
    check("publish_1blk");
    submit(s);
}

bool wait_pull_add(const unsigned* flag, unsigned v, const float* src, float* dst_add, size_t n, cudaStream_t s,
                   Q8Out q8) {
    if (n & 3) {
        std::fprintf(stderr, "maya-hy4 wait_pull_add: unaligned size %zu\n", n);
        g_err.fetch_add(1);
        return false;
    }
    if (q8.q != nullptr && (n & 31) == 0) {
        const int blocks = (int) ((n + 255) / 256);
        wait_pull_add_q8_kernel<<<blocks, 256, 0, s>>>(flag, v, (const float4*) src, dst_add, n, q8);
        check("wait_pull_add_q8");
        return true;
    }
    const size_t n4 = n / 4;
    const int blocks = (int) std::max<size_t>(1, std::min<size_t>(pull_blocks(), (n4 + 255) / 256));
    wait_pull_add_kernel<<<blocks, 256, 0, s>>>(flag, v, (const float4*) src, (float4*) dst_add, n4);
    check("wait_pull_add");
    return false;
}

#if defined(MAYA_USE_HIP)
#include "hy4_rdna.inc"
#endif

namespace {
constexpr int kAblateThreads = 256;

__global__ void __launch_bounds__(kAblateThreads) project_out_kernel(float* __restrict__ y, const float* __restrict__ r,
                                                                     float scale, int dim) {
    __shared__ float red[kAblateThreads];
    y += (size_t) blockIdx.x * (size_t) dim;
    float d = 0.0f;
    for (int e = (int) threadIdx.x; e < dim; e += kAblateThreads) d += r[e] * y[e];
    red[threadIdx.x] = d;
    __syncthreads();
    for (int o = kAblateThreads / 2; o > 0; o >>= 1) {
        if ((int) threadIdx.x < o) red[threadIdx.x] += red[threadIdx.x + o];
        __syncthreads();
    }
    const float a = scale * red[0];
    for (int e = (int) threadIdx.x; e < dim; e += kAblateThreads) y[e] -= a * r[e];
}
}  // namespace

void project_out(float* y, const float* r, float scale, int dim, int T, cudaStream_t s) {
    if (T <= 0 || dim <= 0 || y == nullptr || r == nullptr) return;
    project_out_kernel<<<(unsigned) T, kAblateThreads, 0, s>>>(y, r, scale, dim);
    check("project_out");
}

}  // namespace hy4::k
