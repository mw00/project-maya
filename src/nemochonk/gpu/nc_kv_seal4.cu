// Project Maya - nemochonk
//
// Seal4 Block-16 4-bit KV codec & fused MQA/GQA sparse attention (sm_70-safe, CUDA/HIP).
#include "nc_kv_seal4.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <stdexcept>
#include <type_traits>

#if defined(MAYA_USE_HIP)
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#else
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#endif

namespace nc {
namespace {

__device__ __constant__ float c_seal_lloyd4[16] = {
    -2.7326f, -2.0690f, -1.6180f, -1.2562f, -0.9423f, -0.6568f, -0.3880f, -0.1284f,
     0.1284f,  0.3880f,  0.6568f,  0.9423f,  1.2562f,  1.6180f,  2.0690f,  2.7326f
};
__device__ __constant__ float c_seal_mid4[15] = {
    -2.4008f, -1.8435f, -1.4371f, -1.09925f, -0.79955f, -0.5224f, -0.2582f,
     0.0f,
     0.2582f,  0.5224f,  0.79955f,  1.09925f,  1.4371f,  1.8435f,  2.4008f
};

__device__ __forceinline__ float seal_sign(int d) {
    return (((static_cast<uint32_t>(d) * 0x9E3779B1u) >> 7) & 1u) ? -1.0f : 1.0f;
}

__device__ __forceinline__ uint16_t f32_to_f16_bits(float x) {
    return __half_as_ushort(__float2half_rn(x));
}

__device__ __forceinline__ float f16_bits_to_f32(uint16_t h) {
    return __half2float(__ushort_as_half(h));
}

// Warp-register normalized FWHT-128: 32 lanes, lane l holds 4*l + {0,1,2,3}. Exact involution.
__device__ __forceinline__ void warp_fwht128(float v[4], int lane) {
    { const float a = v[0], b = v[1]; v[0] = a + b; v[1] = a - b; }
    { const float a = v[2], b = v[3]; v[2] = a + b; v[3] = a - b; }
    { const float a = v[0], b = v[2]; v[0] = a + b; v[2] = a - b; }
    { const float a = v[1], b = v[3]; v[1] = a + b; v[3] = a - b; }
#pragma unroll
    for (int mask = 1; mask <= 16; mask <<= 1) {
        const bool hi = (lane & mask) != 0;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const float o = __shfl_xor_sync(0xffffffffu, v[k], mask);
            v[k] = hi ? (o - v[k]) : (v[k] + o);
        }
    }
    constexpr float kNorm = 0.08838834764831845f;  // 1 / sqrt(128)
#pragma unroll
    for (int k = 0; k < 4; ++k) { v[k] *= kNorm; }
}

__device__ __forceinline__ uint32_t quant_lloyd4(float z) {
    int lo = 0;
    if (z >= c_seal_mid4[lo + 7]) { lo += 8; }
    if (z >= c_seal_mid4[lo + 3]) { lo += 4; }
    if (z >= c_seal_mid4[lo + 1]) { lo += 2; }
    if (z >= c_seal_mid4[lo])     { lo += 1; }
    return static_cast<uint32_t>(lo);
}

// Where a sequence of end_pos tokens is sealed up to.
__device__ __forceinline__ int64_t seal_target(int64_t end_pos) {
    return (end_pos - kSealLagToks < kSealSinkToks) ? int64_t(kSealSinkToks)
                                                    : ((end_pos - kSealLagToks) & ~int64_t(kSealBlockToks - 1));
}

__device__ __forceinline__ int64_t seal_ring_lo_blk(int64_t n_stored_pos, int64_t ring_blocks) {
    if (ring_blocks <= 0) { return 0; }
    const int64_t stored_blks = (n_stored_pos + kSealBlockToks - 1) / kSealBlockToks;
    return (stored_blks > ring_blocks) ? (stored_blks - ring_blocks) : 0;
}

__device__ __forceinline__ void seal_write_dests(
    uint8_t * vram_pool, uint8_t * host_pool, int64_t ring_blocks, int64_t ring_lo,
    int64_t blk, int nkv, int nhalf, int kvh, int hf,
    SealBlock4 *& dst_vram, SealBlock4 *& dst_host) {
    const size_t sub_off = (static_cast<size_t>(kvh) * static_cast<size_t>(nhalf)) + static_cast<size_t>(hf);
    const size_t stride  = static_cast<size_t>(nkv) * static_cast<size_t>(nhalf);
    if (ring_blocks > 0) {
        dst_host = host_pool ? (reinterpret_cast<SealBlock4 *>(host_pool) + static_cast<size_t>(blk) * stride + sub_off) : nullptr;
        dst_vram = (vram_pool && blk >= ring_lo)
                       ? (reinterpret_cast<SealBlock4 *>(vram_pool) + static_cast<size_t>(blk % ring_blocks) * stride + sub_off)
                       : nullptr;
    } else {
        dst_vram = vram_pool ? (reinterpret_cast<SealBlock4 *>(vram_pool) + static_cast<size_t>(blk) * stride + sub_off) : nullptr;
        dst_host = nullptr;
    }
}

__device__ __forceinline__ const SealBlock4 * seal_read_ptr(
    const uint8_t * vram_pool, const uint8_t * host_pool, int64_t ring_blocks, int64_t ring_lo,
    int64_t blk, int nkv, int nhalf, int kvh, int hf) {
    const size_t stride  = static_cast<size_t>(nkv) * static_cast<size_t>(nhalf);
    const size_t sub_off = static_cast<size_t>(kvh) * static_cast<size_t>(nhalf) + static_cast<size_t>(hf);
    if (ring_blocks > 0) {
        if (blk >= ring_lo && vram_pool != nullptr) {
            return reinterpret_cast<const SealBlock4 *>(vram_pool) + static_cast<size_t>(blk % ring_blocks) * stride + sub_off;
        }
        if (host_pool != nullptr) {
            return reinterpret_cast<const SealBlock4 *>(host_pool) + static_cast<size_t>(blk) * stride + sub_off;
        }
        return nullptr;
    }
    return vram_pool ? (reinterpret_cast<const SealBlock4 *>(vram_pool) + static_cast<size_t>(blk) * stride + sub_off) : nullptr;
}

__device__ __forceinline__ void seal_put_scale(SealBlock4 * d, uint16_t ms_h) {
    if (d) { d->mean_scale_f16 = ms_h; d->pad0 = 0; }
}
__device__ __forceinline__ void seal_put_mean(SealBlock4 * d, int idx, uint8_t v) {
    if (d) { d->mean_q4[idx] = v; }
}
__device__ __forceinline__ void seal_put_std(SealBlock4 * d, int idx, uint16_t v) {
    if (d) { d->tok_std_f16[idx] = v; }
}
__device__ __forceinline__ void seal_put_code(SealBlock4 * d, int idx, uint8_t v) {
    if (d) { d->codes[idx] = v; }
}

__device__ __forceinline__ void decode_seal4_lane4_lut(const SealBlock4 * blk, int sub, int lane, float lut_r, float out[4]) {
#if defined(MAYA_USE_HIP)
    const float ms  = f16_bits_to_f32(blk->mean_scale_f16);
    const float st  = f16_bits_to_f32(blk->tok_std_f16[sub]);
    const uint16_t m0123 = reinterpret_cast<const uint16_t *>(blk->mean_q4)[lane];
    const uint16_t b0123 = reinterpret_cast<const uint16_t *>(blk->codes + sub * 64)[lane];
#else
    const float ms  = f16_bits_to_f32(__ldg(&blk->mean_scale_f16));
    const float st  = f16_bits_to_f32(__ldg(&blk->tok_std_f16[sub]));
    const uint16_t m0123 = __ldg(reinterpret_cast<const uint16_t *>(blk->mean_q4) + lane);
    const uint16_t b0123 = __ldg(reinterpret_cast<const uint16_t *>(blk->codes + sub * 64) + lane);
#endif
    const uint32_t m01 = m0123 & 0xFFu;
    const uint32_t m23 = m0123 >> 8;
    const float mu0 = (static_cast<float>(m01 & 0x0Fu) - 7.5f) * ms;
    const float mu1 = (static_cast<float>(m01 >> 4) - 7.5f) * ms;
    const float mu2 = (static_cast<float>(m23 & 0x0Fu) - 7.5f) * ms;
    const float mu3 = (static_cast<float>(m23 >> 4) - 7.5f) * ms;
    const uint32_t b01 = b0123 & 0xFFu;
    const uint32_t b23 = b0123 >> 8;
#if defined(MAYA_USE_HIP)
    (void) lut_r;
    out[0] = fmaf(st, c_seal_lloyd4[b01 & 0x0Fu], mu0);
    out[1] = fmaf(st, c_seal_lloyd4[b01 >> 4],    mu1);
    out[2] = fmaf(st, c_seal_lloyd4[b23 & 0x0Fu], mu2);
    out[3] = fmaf(st, c_seal_lloyd4[b23 >> 4],    mu3);
#else
    out[0] = fmaf(st, __shfl_sync(0xffffffffu, lut_r, static_cast<int>(b01 & 0x0Fu)), mu0);
    out[1] = fmaf(st, __shfl_sync(0xffffffffu, lut_r, static_cast<int>(b01 >> 4)),    mu1);
    out[2] = fmaf(st, __shfl_sync(0xffffffffu, lut_r, static_cast<int>(b23 & 0x0Fu)), mu2);
    out[3] = fmaf(st, __shfl_sync(0xffffffffu, lut_r, static_cast<int>(b23 >> 4)),    mu3);
#endif
}

__device__ __forceinline__ void decode_seal4_lane4(const SealBlock4 * blk, int sub, int lane, float out[4]) {
    const float lut_r = (lane < 16) ? c_seal_lloyd4[lane] : 0.0f;
    decode_seal4_lane4_lut(blk, sub, lane, lut_r, out);
}

__device__ __forceinline__ void load_f16x4_as_f32(const uint16_t * p, float out[4]) {
#if defined(MAYA_USE_HIP)
    out[0] = f16_bits_to_f32(p[0]);
    out[1] = f16_bits_to_f32(p[1]);
    out[2] = f16_bits_to_f32(p[2]);
    out[3] = f16_bits_to_f32(p[3]);
#else
    const uint2 u = *reinterpret_cast<const uint2 *>(p);
    const float2 a = __half22float2(*reinterpret_cast<const __half2 *>(&u.x));
    const float2 b = __half22float2(*reinterpret_cast<const __half2 *>(&u.y));
    out[0] = a.x; out[1] = a.y; out[2] = b.x; out[3] = b.y;
#endif
}

__global__ void k_nc_seal4_reset(int32_t * sealed_until) {
    if (threadIdx.x == 0 && blockIdx.x == 0) { *sealed_until = kSealSinkToks; }
}

__global__ void k_nc_seal4_set_until(int32_t * sealed_until, int32_t value) {
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        const int32_t v = (value < kSealSinkToks) ? kSealSinkToks : (value & ~(kSealBlockToks - 1));
        *sealed_until = v;
    }
}

__global__ void k_nc_seal4_rewind(int32_t * sealed_until, int64_t pos0) {
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        const int32_t r = (pos0 < kSealSinkToks) ? kSealSinkToks
                                                 : static_cast<int32_t>(pos0 & ~int64_t(kSealBlockToks - 1));
        if (r < *sealed_until) { *sealed_until = r; }
    }
}

__global__ void k_nc_seal4_write_sink_host(uint16_t * __restrict__ k_sink, uint16_t * __restrict__ v_sink,
                                           const float * __restrict__ k, const float * __restrict__ v,
                                           int N, int64_t pos0, int nkv, int hd) {
    const int64_t n_sink64 = static_cast<int64_t>(kSealSinkToks) - pos0;
    const int n_sink = (n_sink64 <= 0) ? 0 : (n_sink64 < N ? static_cast<int>(n_sink64) : N);
    if (n_sink <= 0) { return; }
    const size_t w = static_cast<size_t>(nkv) * static_cast<size_t>(hd);
    const size_t total = static_cast<size_t>(n_sink) * w;
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= total) { return; }
    const size_t t = i / w;
    const size_t r = i - t * w;
    const size_t dst = static_cast<size_t>(pos0 + static_cast<int64_t>(t)) * w + r;
    k_sink[dst] = f32_to_f16_bits(k[i]);
    v_sink[dst] = f32_to_f16_bits(v[i]);
}

__global__ void k_nc_seal4_write_ring_host(uint16_t * __restrict__ k_ring, uint16_t * __restrict__ v_ring,
                                           const float * __restrict__ k, const float * __restrict__ v,
                                           int N, int64_t pos0, int start_t, int nkv, int hd) {
    const int cnt = N - start_t;
    if (cnt <= 0) { return; }
    const size_t w = static_cast<size_t>(nkv) * static_cast<size_t>(hd);
    const size_t total = static_cast<size_t>(cnt) * w;
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= total) { return; }
    const size_t dt = i / w;
    const size_t r = i - dt * w;
    const int t = start_t + static_cast<int>(dt);
    const int64_t c = pos0 + static_cast<int64_t>(t);
    const size_t dst = static_cast<size_t>(c & int64_t(kSealRingToks - 1)) * w + r;
    const size_t src = static_cast<size_t>(t) * w + r;
    k_ring[dst] = f32_to_f16_bits(k[src]);
    v_ring[dst] = f32_to_f16_bits(v[src]);
}

__device__ __forceinline__ void seal4_encode_block(
    uint8_t * vram_pool, uint8_t * host_pool, int64_t ring_blocks, int64_t ring_lo,
    int64_t blk, int nkv, int nhalf, int kvh, int hf,
    const float v_in[4], int warp, int lane, int tid) {
    float v[4] = {v_in[0], v_in[1], v_in[2], v_in[3]};
#pragma unroll
    for (int k = 0; k < 4; ++k) { v[k] *= seal_sign(lane * 4 + k); }
    warp_fwht128(v, lane);

    __shared__ float sm_rot[16][128];
    __shared__ float sm_mu[128];
    __shared__ float sm_max[4];
    __shared__ float sm_mean_scale;
    __shared__ SealBlock4 sm_host_blk;

    sm_rot[warp][lane * 4 + 0] = v[0];
    sm_rot[warp][lane * 4 + 1] = v[1];
    sm_rot[warp][lane * 4 + 2] = v[2];
    sm_rot[warp][lane * 4 + 3] = v[3];
    __syncthreads();

    if (tid < 128) {
        float mu_d = 0.0f;
#pragma unroll
        for (int t = 0; t < 16; ++t) { mu_d += sm_rot[t][tid]; }
        mu_d *= (1.0f / 16.0f);
        sm_mu[tid] = mu_d;
        float am = fabsf(mu_d);
#pragma unroll
        for (int off = 16; off >= 1; off >>= 1) {
            am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, off));
        }
        if ((tid & 31) == 0) { sm_max[tid >> 5] = am; }
    }
    __syncthreads();

    SealBlock4 * dst_vram = nullptr;
    SealBlock4 * dst_host = nullptr;
    seal_write_dests(vram_pool, host_pool, ring_blocks, ring_lo, blk, nkv, nhalf, kvh, hf, dst_vram, dst_host);

    if (tid == 0) {
        const float max_abs = fmaxf(fmaxf(sm_max[0], sm_max[1]), fmaxf(sm_max[2], sm_max[3]));
        const float ms = (max_abs > 0.0f) ? (max_abs / 7.5f) : 0.0f;
        const uint16_t ms_h = f32_to_f16_bits(ms);
        seal_put_scale(dst_vram, ms_h);
        if (dst_host) { sm_host_blk.mean_scale_f16 = ms_h; sm_host_blk.pad0 = 0; }
        sm_mean_scale = f16_bits_to_f32(ms_h);
    }
    __syncthreads();

    if (tid < 64) {
        const float ms = sm_mean_scale;
        const float inv_ms = (ms > 0.0f) ? (1.0f / ms) : 0.0f;
        const int q0 = max(0, min(15, static_cast<int>(rintf(sm_mu[tid * 2 + 0] * inv_ms + 7.5f))));
        const int q1 = max(0, min(15, static_cast<int>(rintf(sm_mu[tid * 2 + 1] * inv_ms + 7.5f))));
        const uint8_t packed = static_cast<uint8_t>(q0 | (q1 << 4));
        seal_put_mean(dst_vram, tid, packed);
        if (dst_host) { sm_host_blk.mean_q4[tid] = packed; }
        sm_mu[tid * 2 + 0] = (static_cast<float>(q0) - 7.5f) * ms;
        sm_mu[tid * 2 + 1] = (static_cast<float>(q1) - 7.5f) * ms;
    }
    __syncthreads();

    float res[4];
    float var = 0.0f;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        res[k] = v[k] - sm_mu[lane * 4 + k];
        var += res[k] * res[k];
    }
#pragma unroll
    for (int off = 16; off >= 1; off >>= 1) {
        var += __shfl_xor_sync(0xffffffffu, var, off);
    }
    const float std_v = sqrtf(var * (1.0f / 128.0f));
    const uint16_t std_h = f32_to_f16_bits(std_v);
    if (lane == 0) {
        seal_put_std(dst_vram, warp, std_h);
        if (dst_host) { sm_host_blk.tok_std_f16[warp] = std_h; }
    }
    const float std_q = f16_bits_to_f32(std_h);
    const float inv_std = (std_q > 1e-12f) ? (1.0f / std_q) : 0.0f;
    const uint32_t q0 = quant_lloyd4(res[0] * inv_std);
    const uint32_t q1 = quant_lloyd4(res[1] * inv_std);
    const uint32_t q2 = quant_lloyd4(res[2] * inv_std);
    const uint32_t q3 = quant_lloyd4(res[3] * inv_std);
    const uint8_t p01 = static_cast<uint8_t>(q0 | (q1 << 4));
    const uint8_t p23 = static_cast<uint8_t>(q2 | (q3 << 4));
    seal_put_code(dst_vram, warp * 64 + lane * 2 + 0, p01);
    seal_put_code(dst_vram, warp * 64 + lane * 2 + 1, p23);
    if (dst_host) {
        sm_host_blk.codes[warp * 64 + lane * 2 + 0] = p01;
        sm_host_blk.codes[warp * 64 + lane * 2 + 1] = p23;
        if (tid < 12) { sm_host_blk.pad1[tid] = 0; }
    }
    __syncthreads();
    if (dst_host) {
        // Flush entire 1136-byte SealBlock4 to pinned host memory in 71 coalesced 16-byte uint4 PCIe writes
        // instead of 1,105 separate 1-2 byte writes.
        static_assert(sizeof(SealBlock4) % sizeof(uint4) == 0, "SealBlock4 must be uint4-aligned");
        constexpr int kVecs = static_cast<int>(sizeof(SealBlock4) / sizeof(uint4));
        if (tid < kVecs) {
            const uint4 * src4 = reinterpret_cast<const uint4 *>(&sm_host_blk);
            uint4 *       dst4 = reinterpret_cast<uint4 *>(dst_host);
            dst4[tid] = src4[tid];
        }
    }
}

__global__ void __launch_bounds__(512)
k_nc_seal4_encode_host(uint8_t * __restrict__ k_seal, uint8_t * __restrict__ v_seal,
                       uint8_t * __restrict__ host_k_seal, uint8_t * __restrict__ host_v_seal,
                       int64_t ring_blocks,
                       const uint16_t * __restrict__ k_ring, const uint16_t * __restrict__ v_ring,
                       const float * __restrict__ k_in, const float * __restrict__ v_in,
                       const int32_t * __restrict__ sealed_until,
                       int64_t blk_begin, int64_t pos0, int N, int nkv, int hd) {
    const int64_t blk = blk_begin + static_cast<int64_t>(blockIdx.x);
    if (sealed_until && (blk << 4) < static_cast<int64_t>(*sealed_until)) { return; }
    const int nhalf = hd / 128;
    const int y = static_cast<int>(blockIdx.y);
    const int is_v = y / (nkv * nhalf);
    const int rem  = y - is_v * (nkv * nhalf);
    const int kvh  = rem / nhalf;
    const int hf   = rem - kvh * nhalf;
    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int64_t c = blk * kSealBlockToks + warp;
    const size_t w = static_cast<size_t>(nkv) * static_cast<size_t>(hd);

    float v[4];
    const float * in_ptr = is_v ? v_in : k_in;
    const uint16_t * ring_ptr = is_v ? v_ring : k_ring;
    if (c >= pos0 && c < pos0 + N) {
        const float * src = in_ptr + static_cast<size_t>(c - pos0) * w + static_cast<size_t>(kvh * hd + hf * 128 + lane * 4);
        const float4 f4 = *reinterpret_cast<const float4 *>(src);
        v[0] = f4.x; v[1] = f4.y; v[2] = f4.z; v[3] = f4.w;
    } else {
        const uint16_t * src = ring_ptr + static_cast<size_t>(c & int64_t(kSealRingToks - 1)) * w +
                               static_cast<size_t>(kvh * hd + hf * 128 + lane * 4);
        v[0] = f16_bits_to_f32(src[0]);
        v[1] = f16_bits_to_f32(src[1]);
        v[2] = f16_bits_to_f32(src[2]);
        v[3] = f16_bits_to_f32(src[3]);
    }
    const int64_t ring_lo = seal_ring_lo_blk(pos0 + N, ring_blocks);
    seal4_encode_block(is_v ? v_seal : k_seal, is_v ? host_v_seal : host_k_seal,
                       ring_blocks, ring_lo, blk, nkv, nhalf, kvh, hf, v, warp, lane, tid);
}

__global__ void k_nc_seal4_advance_host(int32_t * sealed_until, int32_t target) {
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        if (target > *sealed_until) { *sealed_until = target; }
    }
}

__device__ __forceinline__ void seal4_dev_write_body(
    uint16_t * k_sink, uint16_t * v_sink, uint16_t * k_ring, uint16_t * v_ring,
    const float * k, const float * v, int n, int64_t pos0, int nkv, int hd, int32_t * sealed_until) {
    if (sealed_until && threadIdx.x == 0 && blockIdx.x == 0) {
        const int32_t reset = (pos0 < kSealSinkToks) ? kSealSinkToks
                                                     : static_cast<int32_t>(pos0 & ~int64_t(kSealBlockToks - 1));
        if (reset < *sealed_until) { *sealed_until = reset; }
    }
    const size_t w = static_cast<size_t>(nkv) * static_cast<size_t>(hd);
    const size_t total = static_cast<size_t>(n) * w;
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= total) { return; }
    const int t = static_cast<int>(i / w);
    const size_t r = i - static_cast<size_t>(t) * w;
    const int64_t c = pos0 + t;
    if (c < 0) { return; }
    const uint16_t kh = f32_to_f16_bits(k[i]);
    const uint16_t vh = f32_to_f16_bits(v[i]);
    if (c < kSealSinkToks) {
        k_sink[static_cast<size_t>(c) * w + r] = kh;
        v_sink[static_cast<size_t>(c) * w + r] = vh;
    }
    const size_t ridx = static_cast<size_t>(c & int64_t(kSealRingToks - 1)) * w + r;
    k_ring[ridx] = kh;
    v_ring[ridx] = vh;
}

__device__ __forceinline__ void seal4_dev_encode_body(
    uint8_t * k_seal, uint8_t * v_seal, uint8_t * host_k_seal, uint8_t * host_v_seal,
    int64_t ring_blocks, const uint16_t * k_ring, const uint16_t * v_ring,
    const int32_t * sealed_until, int64_t pos0, int n, int nkv, int hd) {
    const int64_t end_pos = pos0 + n;
    const int64_t target = (end_pos - kSealLagToks < kSealSinkToks)
                               ? int64_t(kSealSinkToks)
                               : ((end_pos - kSealLagToks) & ~int64_t(kSealBlockToks - 1));
    const int64_t cur = static_cast<int64_t>(*sealed_until);
    const int64_t blk = (cur >> 4) + static_cast<int64_t>(blockIdx.x);
    if ((blk + 1) * kSealBlockToks > target) { return; }
    const int nhalf = hd / 128;
    const int y = static_cast<int>(blockIdx.y);
    const int is_v = y / (nkv * nhalf);
    const int rem  = y - is_v * (nkv * nhalf);
    const int kvh  = rem / nhalf;
    const int hf   = rem - kvh * nhalf;
    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int64_t c = blk * kSealBlockToks + warp;
    const size_t w = static_cast<size_t>(nkv) * static_cast<size_t>(hd);
    const uint16_t * ring_ptr = is_v ? v_ring : k_ring;
    const uint16_t * src = ring_ptr + static_cast<size_t>(c & int64_t(kSealRingToks - 1)) * w +
                           static_cast<size_t>(kvh * hd + hf * 128 + lane * 4);
    float v[4] = {
        f16_bits_to_f32(src[0]), f16_bits_to_f32(src[1]),
        f16_bits_to_f32(src[2]), f16_bits_to_f32(src[3])
    };
    const int64_t ring_lo = seal_ring_lo_blk(end_pos, ring_blocks);
    seal4_encode_block(is_v ? v_seal : k_seal, is_v ? host_v_seal : host_k_seal,
                       ring_blocks, ring_lo, blk, nkv, nhalf, kvh, hf, v, warp, lane, tid);
}

__global__ void k_nc_seal4_dev_write(uint16_t * k_sink, uint16_t * v_sink, uint16_t * k_ring, uint16_t * v_ring,
                                     const float * k, const float * v, int n,
                                     int64_t pos0_imm, const int64_t * d_pos0, int nkv, int hd, int32_t * sealed_until) {
    const int64_t pos0 = d_pos0 ? *d_pos0 : pos0_imm;
    seal4_dev_write_body(k_sink, v_sink, k_ring, v_ring, k, v, n, pos0, nkv, hd, sealed_until);
}

__global__ void __launch_bounds__(512)
k_nc_seal4_dev_encode(uint8_t * k_seal, uint8_t * v_seal, uint8_t * host_k_seal, uint8_t * host_v_seal,
                      int64_t ring_blocks, const uint16_t * k_ring, const uint16_t * v_ring,
                      const int32_t * sealed_until, int64_t pos0_imm, const int64_t * d_pos0, int n, int nkv, int hd) {
    const int64_t pos0 = d_pos0 ? *d_pos0 : pos0_imm;
    seal4_dev_encode_body(k_seal, v_seal, host_k_seal, host_v_seal, ring_blocks, k_ring, v_ring,
                          sealed_until, pos0, n, nkv, hd);
}

__global__ void k_nc_seal4_dev_advance(int32_t * sealed_until, int64_t pos0_imm, const int64_t * d_pos0, int n) {
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        const int64_t pos0 = d_pos0 ? *d_pos0 : pos0_imm;
        const int64_t end_pos = pos0 + n;
        const int64_t target = (end_pos - kSealLagToks < kSealSinkToks)
                                   ? int64_t(kSealSinkToks)
                                   : ((end_pos - kSealLagToks) & ~int64_t(kSealBlockToks - 1));
        const int64_t cur = static_cast<int64_t>(*sealed_until);
        const int64_t next = (target < cur + 2 * kSealBlockToks) ? target : (cur + 2 * kSealBlockToks);
        if (next > cur) { *sealed_until = static_cast<int32_t>(next); }
    }
}

__global__ void k_nc_seal4_slots_write(const Seal4SlotTab tab, const float * k, const float * v, int nkv, int hd) {
    const int s = static_cast<int>(blockIdx.y);
    const size_t w = static_cast<size_t>(nkv) * static_cast<size_t>(hd);
    seal4_dev_write_body(tab.k_sink[s], tab.v_sink[s], tab.k_ring[s], tab.v_ring[s],
                         k + static_cast<size_t>(s) * w, v + static_cast<size_t>(s) * w,
                         1, tab.pos[s], nkv, hd, tab.sealed_until[s]);
}

__global__ void __launch_bounds__(512)
k_nc_seal4_slots_encode(const Seal4SlotTab tab, int nkv, int hd) {
    const int s = static_cast<int>(blockIdx.z);
    seal4_dev_encode_body(tab.k_seal[s], tab.v_seal[s], tab.host_k_seal[s], tab.host_v_seal[s],
                          tab.ring_blocks[s], tab.k_ring[s], tab.v_ring[s],
                          tab.sealed_until[s], tab.pos[s], 1, nkv, hd);
}

__global__ void k_nc_seal4_slots_advance(const Seal4SlotTab tab) {
    const int s = static_cast<int>(threadIdx.x);
    if (s >= tab.n_slots) { return; }
    const int64_t end_pos = tab.pos[s] + 1;
    const int64_t target = (end_pos - kSealLagToks < kSealSinkToks)
                               ? int64_t(kSealSinkToks)
                               : ((end_pos - kSealLagToks) & ~int64_t(kSealBlockToks - 1));
    const int64_t cur = static_cast<int64_t>(*tab.sealed_until[s]);
    const int64_t next = (target < cur + 2 * kSealBlockToks) ? target : (cur + 2 * kSealBlockToks);
    if (next > cur) { *tab.sealed_until[s] = static_cast<int32_t>(next); }
}

__global__ void k_nc_seal4_slots_write_dev(const Seal4SlotTab * tab_d, const float * k, const float * v, int nkv, int hd) {
    const Seal4SlotTab & tab = *tab_d;
    const int s = static_cast<int>(blockIdx.y);
    const size_t w = static_cast<size_t>(nkv) * static_cast<size_t>(hd);
    seal4_dev_write_body(tab.k_sink[s], tab.v_sink[s], tab.k_ring[s], tab.v_ring[s],
                         k + static_cast<size_t>(s) * w, v + static_cast<size_t>(s) * w,
                         1, tab.pos[s], nkv, hd, tab.sealed_until[s]);
}

__global__ void __launch_bounds__(512)
k_nc_seal4_slots_encode_dev(const Seal4SlotTab * tab_d, int nkv, int hd) {
    const Seal4SlotTab & tab = *tab_d;
    const int s = static_cast<int>(blockIdx.z);
    if (tab.more[s] > 0) { return; }  // the sequence's last row seals for all of them
    seal4_dev_encode_body(tab.k_seal[s], tab.v_seal[s], tab.host_k_seal[s], tab.host_v_seal[s],
                          tab.ring_blocks[s], tab.k_ring[s], tab.v_ring[s],
                          tab.sealed_until[s], tab.pos[s], 1, nkv, hd);
}

__global__ void k_nc_seal4_slots_advance_dev(Seal4SlotTab * tab_d) {
    Seal4SlotTab & tab = *tab_d;
    const int s = static_cast<int>(threadIdx.x);
    const int64_t cur = s < tab.n_slots ? static_cast<int64_t>(*tab.sealed_until[s]) : 0;
    if (s < tab.n_slots) { tab.sealed_prev[s] = static_cast<int32_t>(cur); }
    __syncthreads();
    if (s < tab.n_slots && tab.more[s] <= 0) {
        const int64_t target = seal_target(tab.pos[s] + 1);
        const int64_t next = (target < cur + 2 * kSealBlockToks) ? target : (cur + 2 * kSealBlockToks);
        if (next > cur) { *tab.sealed_until[s] = static_cast<int32_t>(next); }
    }
}

__global__ void k_nc_seal4_slots_cut(const Seal4SlotTab * tabs, int n_layers, int row, int keep) {
    const int il = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (il >= n_layers) { return; }
    const Seal4SlotTab & tab = tabs[il];
    const int64_t own = seal_target(tab.pos[row] + keep);
    const int64_t lim = own > tab.sealed_prev[row] ? own : static_cast<int64_t>(tab.sealed_prev[row]);
    if (lim < *tab.sealed_until[row]) { *tab.sealed_until[row] = static_cast<int32_t>(lim); }
}

// GQA/MQA-grouped Seal4 FlashDecoding attention kernel for hd == 256.
// One CTA handles G query heads sharing one KV head so each SealBlock4 is decoded ONCE per G heads.
// Single-space accumulation: unsealed (sink/ring) V is FWHT-rotated into the sealed basis on the fly.
template <bool SPLIT, int G>
__global__ void __launch_bounds__(128, (G <= 4) ? 4 : 2)
k_nc_seal4_attn_256(const Seal4SlotTab tab, const float * __restrict__ q_all, const int32_t * __restrict__ sel_ids,
                    int nh, int nkv, int topk, float attn_scale,
                    int64_t pos0_imm, const int64_t * __restrict__ d_pos0, int pos_offset,
                    bool do_sel, bool multi_slot, int n_splits, size_t scratch_row,
                    float * __restrict__ scratch, float * __restrict__ out,
                    const Seal4SlotTab * tab_d = nullptr) {
    constexpr int HD = 256;
    __shared__ float sm_m[G][4];
    __shared__ float sm_l[G][4];
    __shared__ union {
        float q[G][HD];
        float acc[G][4][HD];
    } sm;
    const int t = static_cast<int>(blockIdx.y);
    const int s = multi_slot ? t : 0;
    const Seal4SlotTab & tb = tab_d ? *tab_d : tab;

    const uint8_t *  k_seal       = tb.k_seal[s];
    const uint8_t *  v_seal       = tb.v_seal[s];
    const uint8_t *  host_k_seal  = tb.host_k_seal[s];
    const uint8_t *  host_v_seal  = tb.host_v_seal[s];
    const uint16_t * k_sink       = tb.k_sink[s];
    const uint16_t * v_sink       = tb.v_sink[s];
    const uint16_t * k_ring       = tb.k_ring[s];
    const uint16_t * v_ring       = tb.v_ring[s];
    const int32_t *  sealed_until = tb.sealed_until[s];
    const int64_t    ring_blocks  = tb.ring_blocks[s];

    const int64_t n_kv = multi_slot
                             ? (tb.pos[s] + 1)
                             : ((d_pos0 ? *d_pos0 : pos0_imm) + static_cast<int64_t>(pos_offset + t + 1));
    // Of several rows of one sequence, each reads what it would alone: the block ring is where the last row put it, and
    // a block that row sealed too early for this one is still in the FP16 ring.
    const int64_t ring_lo = seal_ring_lo_blk(n_kv + (tab_d ? tb.more[s] : 0), ring_blocks);
    int su = *sealed_until;
    if (tab_d && tb.more[s] > 0) {
        const int64_t own = seal_target(n_kv);
        const int64_t lim = own > tb.sealed_prev[s] ? own : static_cast<int64_t>(tb.sealed_prev[s]);
        if (lim < su) { su = static_cast<int>(lim); }
    }

    const bool use_sel_row = (sel_ids != nullptr) && (multi_slot ? (n_kv > topk) : do_sel);
    const int width = use_sel_row ? topk : static_cast<int>(n_kv);
    const int32_t * ids = use_sel_row ? (sel_ids + static_cast<size_t>(t) * static_cast<size_t>(topk)) : nullptr;

    const int hs = static_cast<int>(blockIdx.x);
    const int group = nh / nkv;
    const int subg  = group / G;
    int tmp = hs;
    const int sp = SPLIT ? (tmp % n_splits) : 0;
    if (SPLIT) { tmp /= n_splits; }
    const int sg  = tmp % subg;
    const int kvh = tmp / subg;
    const int h0  = kvh * group + sg * G;

    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    // Warp 0 transforms and stages the rotated query into shared memory (aliased with sm.acc)
    // so all 4 warps share it via broadcast loads, cutting ~32 registers/thread for 2x occupancy.
    if (warp == 0) {
#pragma unroll
        for (int gi = 0; gi < G; ++gi) {
            const float * q_ptr = q_all + (static_cast<size_t>(t) * static_cast<size_t>(nh) + static_cast<size_t>(h0 + gi)) * HD;
#pragma unroll
            for (int hf = 0; hf < 2; ++hf) {
                const float4 f4 = *reinterpret_cast<const float4 *>(q_ptr + hf * 128 + lane * 4);
                float qq[4] = {
                    f4.x * seal_sign(lane * 4 + 0),
                    f4.y * seal_sign(lane * 4 + 1),
                    f4.z * seal_sign(lane * 4 + 2),
                    f4.w * seal_sign(lane * 4 + 3),
                };
                warp_fwht128(qq, lane);
                *reinterpret_cast<float4 *>(sm.q[gi] + hf * 128 + lane * 4) =
                    make_float4(qq[0], qq[1], qq[2], qq[3]);
            }
        }
    }
    __syncthreads();

    float acc[G][2][4] = {};
    float m[G];
    float l[G];
#pragma unroll
    for (int gi = 0; gi < G; ++gi) { m[gi] = -1e30f; l[gi] = 0.0f; }

    const size_t kv_stride = static_cast<size_t>(nkv) * HD;
    const int total_warps = (SPLIT ? n_splits : 1) * 4;
    const int global_warp = sp * 4 + warp;
    const float lut_r = (lane < 16) ? c_seal_lloyd4[lane] : 0.0f;

    for (int idx = global_warp; idx < width; idx += total_warps) {
        const int64_t c = ids ? static_cast<int64_t>(__ldg(&ids[idx])) : static_cast<int64_t>(idx);
        if (c < 0 || c >= n_kv) { continue; }

        const bool is_sink   = (c < kSealSinkToks);
        const bool is_sealed = (!is_sink && c < static_cast<int64_t>(su));
        const int64_t blk16  = c >> 4;
        const int sub        = static_cast<int>(c & 15);

        float dot_g[G] = {};
        if (is_sealed) {
#pragma unroll
            for (int hf = 0; hf < 2; ++hf) {
                float kr[4] = {};
                const SealBlock4 * kb = seal_read_ptr(k_seal, host_k_seal, ring_blocks, ring_lo, blk16, nkv, 2, kvh, hf);
                if (kb) { decode_seal4_lane4_lut(kb, sub, lane, lut_r, kr); }
#pragma unroll
                for (int gi = 0; gi < G; ++gi) {
                    const float4 qf = *reinterpret_cast<const float4 *>(sm.q[gi] + hf * 128 + lane * 4);
                    dot_g[gi] = fmaf(qf.x, kr[0], dot_g[gi]);
                    dot_g[gi] = fmaf(qf.y, kr[1], dot_g[gi]);
                    dot_g[gi] = fmaf(qf.z, kr[2], dot_g[gi]);
                    dot_g[gi] = fmaf(qf.w, kr[3], dot_g[gi]);
                }
            }
        } else {
            const uint16_t * ksrc = (is_sink ? k_sink : k_ring) +
                                    static_cast<size_t>(is_sink ? c : (c & int64_t(kSealRingToks - 1))) * kv_stride +
                                    static_cast<size_t>(kvh * HD);
#pragma unroll
            for (int hf = 0; hf < 2; ++hf) {
                float kr[4] = {};
                load_f16x4_as_f32(ksrc + hf * 128 + lane * 4, kr);
#pragma unroll
                for (int gi = 0; gi < G; ++gi) {
                    const float * q_ptr = q_all + (static_cast<size_t>(t) * static_cast<size_t>(nh) + static_cast<size_t>(h0 + gi)) * HD;
                    const float4 f4 = __ldg(reinterpret_cast<const float4 *>(q_ptr + hf * 128 + lane * 4));
                    dot_g[gi] = fmaf(f4.x, kr[0], dot_g[gi]);
                    dot_g[gi] = fmaf(f4.y, kr[1], dot_g[gi]);
                    dot_g[gi] = fmaf(f4.z, kr[2], dot_g[gi]);
                    dot_g[gi] = fmaf(f4.w, kr[3], dot_g[gi]);
                }
            }
        }

        float pv[G];
#pragma unroll
        for (int gi = 0; gi < G; ++gi) {
            float dot = dot_g[gi];
#pragma unroll
            for (int off = 16; off >= 1; off >>= 1) {
                dot += __shfl_xor_sync(0xffffffffu, dot, off);
            }
            dot *= attn_scale;

            const float m_new = fmaxf(m[gi], dot);
            const float alpha = (l[gi] > 0.0f) ? __expf(m[gi] - m_new) : 0.0f;
            pv[gi] = __expf(dot - m_new);
            l[gi] = l[gi] * alpha + pv[gi];
            m[gi] = m_new;
            if (alpha != 1.0f) {
#pragma unroll
                for (int hf = 0; hf < 2; ++hf) {
#pragma unroll
                    for (int k = 0; k < 4; ++k) { acc[gi][hf][k] *= alpha; }
                }
            }
        }

        if (is_sealed) {
#pragma unroll
            for (int hf = 0; hf < 2; ++hf) {
                float vr[4] = {};
                const SealBlock4 * vb = seal_read_ptr(v_seal, host_v_seal, ring_blocks, ring_lo, blk16, nkv, 2, kvh, hf);
                if (vb) { decode_seal4_lane4_lut(vb, sub, lane, lut_r, vr); }
#pragma unroll
                for (int gi = 0; gi < G; ++gi) {
#pragma unroll
                    for (int k = 0; k < 4; ++k) { acc[gi][hf][k] = fmaf(pv[gi], vr[k], acc[gi][hf][k]); }
                }
            }
        } else {
            const uint16_t * vsrc = (is_sink ? v_sink : v_ring) +
                                    static_cast<size_t>(is_sink ? c : (c & int64_t(kSealRingToks - 1))) * kv_stride +
                                    static_cast<size_t>(kvh * HD);
#pragma unroll
            for (int hf = 0; hf < 2; ++hf) {
                float vr[4] = {};
                load_f16x4_as_f32(vsrc + hf * 128 + lane * 4, vr);
#pragma unroll
                for (int k = 0; k < 4; ++k) { vr[k] *= seal_sign(lane * 4 + k); }
                warp_fwht128(vr, lane);
#pragma unroll
                for (int gi = 0; gi < G; ++gi) {
#pragma unroll
                    for (int k = 0; k < 4; ++k) { acc[gi][hf][k] = fmaf(pv[gi], vr[k], acc[gi][hf][k]); }
                }
            }
        }
    }

    __syncthreads();  // all warps finished reading sm.q before aliasing into sm.acc

#pragma unroll
    for (int gi = 0; gi < G; ++gi) {
#pragma unroll
        for (int hf = 0; hf < 2; ++hf) {
            warp_fwht128(acc[gi][hf], lane);
#pragma unroll
            for (int k = 0; k < 4; ++k) { acc[gi][hf][k] *= seal_sign(lane * 4 + k); }
        }
        if (lane == 0) { sm_m[gi][warp] = m[gi]; sm_l[gi][warp] = l[gi]; }
#pragma unroll
        for (int hf = 0; hf < 2; ++hf) {
#pragma unroll
            for (int k = 0; k < 4; ++k) { sm.acc[gi][warp][hf * 128 + lane * 4 + k] = acc[gi][hf][k]; }
        }
    }
    __syncthreads();

#pragma unroll
    for (int gi = 0; gi < G; ++gi) {
        const float m0 = sm_m[gi][0], m1 = sm_m[gi][1], m2 = sm_m[gi][2], m3 = sm_m[gi][3];
        const float l0 = sm_l[gi][0], l1 = sm_l[gi][1], l2 = sm_l[gi][2], l3 = sm_l[gi][3];
        const float gm = fmaxf(fmaxf(m0, m1), fmaxf(m2, m3));
        const float w0 = (l0 > 0.0f) ? __expf(m0 - gm) : 0.0f;
        const float w1 = (l1 > 0.0f) ? __expf(m1 - gm) : 0.0f;
        const float w2 = (l2 > 0.0f) ? __expf(m2 - gm) : 0.0f;
        const float w3 = (l3 > 0.0f) ? __expf(m3 - gm) : 0.0f;
        const float gl = l0 * w0 + l1 * w1 + l2 * w2 + l3 * w3;
        const int h = h0 + gi;
        if constexpr (!SPLIT) {
            const float inv_l = (gl > 0.0f) ? (1.0f / gl) : 0.0f;
            float * o = out + (static_cast<size_t>(t) * static_cast<size_t>(nh) + static_cast<size_t>(h)) * HD;
            for (int d = tid; d < HD; d += 128) {
                const float val = sm.acc[gi][0][d] * w0 + sm.acc[gi][1][d] * w1 +
                                  sm.acc[gi][2][d] * w2 + sm.acc[gi][3][d] * w3;
                o[d] = val * inv_l;
            }
        } else {
            float * dst = scratch + static_cast<size_t>(t) * scratch_row +
                          (static_cast<size_t>(h) * static_cast<size_t>(n_splits) + static_cast<size_t>(sp)) * (HD + 2);
            if (tid == 0) {
                dst[0] = gm;
                dst[1] = gl;
            }
            for (int d = tid; d < HD; d += 128) {
                dst[2 + d] = sm.acc[gi][0][d] * w0 + sm.acc[gi][1][d] * w1 +
                             sm.acc[gi][2][d] * w2 + sm.acc[gi][3][d] * w3;
            }
        }
    }
}

__global__ void __launch_bounds__(256)
k_nc_seal4_merge_256(const float * __restrict__ scratch, int nh, int n_splits, size_t scratch_row,
                     float * __restrict__ out) {
    constexpr int HD = 256;
    const int h = static_cast<int>(blockIdx.x);
    const int t = static_cast<int>(blockIdx.y);
    const int d = static_cast<int>(threadIdx.x);
    const float * base = scratch + static_cast<size_t>(t) * scratch_row +
                         static_cast<size_t>(h) * static_cast<size_t>(n_splits) * (HD + 2);
    float gm = -1e30f;
    for (int s = 0; s < n_splits; ++s) {
        if (base[s * (HD + 2) + 1] > 0.0f) { gm = fmaxf(gm, base[s * (HD + 2) + 0]); }
    }
    float gl = 0.0f;
    float acc = 0.0f;
    for (int s = 0; s < n_splits; ++s) {
        const float sl = base[s * (HD + 2) + 1];
        if (sl <= 0.0f) { continue; }
        const float w = __expf(base[s * (HD + 2) + 0] - gm);
        gl += sl * w;
        acc += base[s * (HD + 2) + 2 + d] * w;
    }
    out[(static_cast<size_t>(t) * static_cast<size_t>(nh) + static_cast<size_t>(h)) * HD + d] =
        (gl > 0.0f) ? (acc / gl) : 0.0f;
}

__global__ void __launch_bounds__(128)
k_nc_seal4_dequant_rows(const uint8_t * __restrict__ k_seal, const uint8_t * __restrict__ v_seal,
                        const uint8_t * __restrict__ host_k_seal, const uint8_t * __restrict__ host_v_seal,
                        int64_t ring_blocks, int64_t ring_lo,
                        const uint16_t * __restrict__ k_sink, const uint16_t * __restrict__ v_sink,
                        const uint16_t * __restrict__ k_ring, const uint16_t * __restrict__ v_ring,
                        const int32_t * __restrict__ sealed_until,
                        int64_t pos0, int nkv, int hd, float * __restrict__ k_out, float * __restrict__ v_out) {
    const int64_t row_off = static_cast<int64_t>(blockIdx.x);
    const int64_t c = pos0 + row_off;
    const int y = static_cast<int>(blockIdx.y);
    const int nhalf = hd / 128;
    const int kvh = y / nhalf;
    const int hf  = y - kvh * nhalf;
    const int lane = static_cast<int>(threadIdx.x & 31);
    if (threadIdx.x >= 32) { return; }
    const int su = *sealed_until;
    const size_t w = static_cast<size_t>(nkv) * static_cast<size_t>(hd);
    const size_t out_off = static_cast<size_t>(row_off) * w + static_cast<size_t>(kvh * hd + hf * 128 + lane * 4);

    if (c < kSealSinkToks || c >= static_cast<int64_t>(su)) {
        const bool is_sink = (c < kSealSinkToks);
        const size_t src_off = static_cast<size_t>(is_sink ? c : (c & int64_t(kSealRingToks - 1))) * w +
                               static_cast<size_t>(kvh * hd + hf * 128 + lane * 4);
        const uint16_t * kp = (is_sink ? k_sink : k_ring) + src_off;
        const uint16_t * vp = (is_sink ? v_sink : v_ring) + src_off;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            k_out[out_off + k] = f16_bits_to_f32(kp[k]);
            v_out[out_off + k] = f16_bits_to_f32(vp[k]);
        }
        return;
    }
    const int64_t blk = c >> 4;
    const int sub = static_cast<int>(c & 15);
    float kr[4] = {};
    float vr[4] = {};
    const SealBlock4 * kb = seal_read_ptr(k_seal, host_k_seal, ring_blocks, ring_lo, blk, nkv, nhalf, kvh, hf);
    const SealBlock4 * vb = seal_read_ptr(v_seal, host_v_seal, ring_blocks, ring_lo, blk, nkv, nhalf, kvh, hf);
    if (kb) { decode_seal4_lane4(kb, sub, lane, kr); }
    if (vb) { decode_seal4_lane4(vb, sub, lane, vr); }
    warp_fwht128(kr, lane);
    warp_fwht128(vr, lane);
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const float s = seal_sign(lane * 4 + k);
        k_out[out_off + k] = kr[k] * s;
        v_out[out_off + k] = vr[k] * s;
    }
}

Seal4SlotTab make_one_tab(const Seal4State & st) {
    Seal4SlotTab tab{};
    tab.n_slots        = 1;
    tab.k_seal[0]      = st.k_seal;
    tab.v_seal[0]      = st.v_seal;
    tab.host_k_seal[0] = st.host_k_seal;
    tab.host_v_seal[0] = st.host_v_seal;
    tab.k_sink[0]      = st.k_sink;
    tab.v_sink[0]      = st.v_sink;
    tab.k_ring[0]      = st.k_ring;
    tab.v_ring[0]      = st.v_ring;
    tab.sealed_until[0] = st.sealed_until;
    tab.ring_blocks[0] = st.ring_blocks;
    tab.pos[0]         = 0;
    return tab;
}

template <int G>
void launch_attn_256(const Seal4SlotTab & tab, const float * q_all, const int32_t * sel_ids,
                     int T, int nh, int nkv, int topk, float attn_scale,
                     int64_t pos0_imm, const int64_t * d_pos0, int pos_offset,
                     bool do_sel, bool multi_slot, int n_splits, float * scratch, float * out, cudaStream_t cs,
                     const Seal4SlotTab * tab_d = nullptr) {
    const int group = nh / nkv;
    const int subg  = group / G;
    const size_t scratch_row = static_cast<size_t>(nh) * static_cast<size_t>(n_splits) * 258u;
    if (n_splits <= 1) {
        const dim3 grid(static_cast<unsigned>(nkv * subg), static_cast<unsigned>(T), 1u);
        k_nc_seal4_attn_256<false, G><<<grid, 128, 0, cs>>>(
            tab, q_all, sel_ids, nh, nkv, topk, attn_scale, pos0_imm, d_pos0, pos_offset,
            do_sel, multi_slot, 1, scratch_row, scratch, out, tab_d);
    } else {
        const dim3 grid(static_cast<unsigned>(nkv * subg * n_splits), static_cast<unsigned>(T), 1u);
        k_nc_seal4_attn_256<true, G><<<grid, 128, 0, cs>>>(
            tab, q_all, sel_ids, nh, nkv, topk, attn_scale, pos0_imm, d_pos0, pos_offset,
            do_sel, multi_slot, n_splits, scratch_row, scratch, out, tab_d);
        k_nc_seal4_merge_256<<<dim3(static_cast<unsigned>(nh), static_cast<unsigned>(T), 1u), 256, 0, cs>>>(
            scratch, nh, n_splits, scratch_row, out);
    }
}

}  // namespace

void seal4_assign_aux(Seal4State & out, uint8_t * k_pool, uint8_t * v_pool,
                      uint8_t * host_k_pool, uint8_t * host_v_pool,
                      void * aux_base, int nkv, int hd, int64_t ring_blocks) {
    out = Seal4State{};
    out.k_seal      = k_pool;
    out.v_seal      = v_pool;
    out.host_k_seal = host_k_pool;
    out.host_v_seal = host_v_pool;
    out.ring_blocks = ring_blocks;
    uint8_t * p = reinterpret_cast<uint8_t *>(aux_base);
    const size_t sink_one = ((size_t) kSealSinkToks * (size_t) nkv * (size_t) hd * 2u + 15u) & ~size_t(15u);
    const size_t ring_one = ((size_t) kSealRingToks * (size_t) nkv * (size_t) hd * 2u + 15u) & ~size_t(15u);
    out.k_sink = reinterpret_cast<uint16_t *>(p); p += sink_one;
    out.v_sink = reinterpret_cast<uint16_t *>(p); p += sink_one;
    out.k_ring = reinterpret_cast<uint16_t *>(p); p += ring_one;
    out.v_ring = reinterpret_cast<uint16_t *>(p); p += ring_one;
    out.sealed_until = reinterpret_cast<int32_t *>(p);
}

void seal4_reset(const Seal4State & st, void * stream) {
    k_nc_seal4_reset<<<1, 1, 0, static_cast<cudaStream_t>(stream)>>>(st.sealed_until);
}

void seal4_set_sealed_until(const Seal4State & st, int32_t value, void * stream) {
    k_nc_seal4_set_until<<<1, 1, 0, static_cast<cudaStream_t>(stream)>>>(st.sealed_until, value);
}

void seal4_rewind_host(const Seal4State & st, int64_t pos, void * stream) {
    k_nc_seal4_rewind<<<1, 1, 0, static_cast<cudaStream_t>(stream)>>>(st.sealed_until, pos);
}

int32_t seal4_sealed_until_sync(const Seal4State & st) {
    int32_t v = kSealSinkToks;
    cudaMemcpy(&v, st.sealed_until, sizeof(int32_t), cudaMemcpyDeviceToHost);
    return v;
}

void seal4_append_host(const Seal4State & st, const float * k, const float * v,
                       int N, int64_t pos0, int nkv, int hd, void * stream) {
    if (N <= 0) { return; }
    cudaStream_t cs = static_cast<cudaStream_t>(stream);
    k_nc_seal4_rewind<<<1, 1, 0, cs>>>(st.sealed_until, pos0);
    const size_t w = static_cast<size_t>(nkv) * static_cast<size_t>(hd);
    if (pos0 < kSealSinkToks) {
        const int64_t n_sink = std::min<int64_t>(N, kSealSinkToks - pos0);
        const size_t total = static_cast<size_t>(n_sink) * w;
        k_nc_seal4_write_sink_host<<<static_cast<unsigned>((total + 255u) / 256u), 256, 0, cs>>>(
            st.k_sink, st.v_sink, k, v, N, pos0, nkv, hd);
    }
    const int64_t end_pos = pos0 + N;
    const int64_t target_end = std::max<int64_t>(kSealSinkToks, (end_pos - kSealLagToks) & ~int64_t(kSealBlockToks - 1));
    // The last call left its newest kSealLagToks (up to 47) tokens unsealed: start at those blocks, not at pos0's (the
    // kernel skips what is sealed already). They are still in the FP16 ring, which is written after this.
    const int64_t blk_begin = std::max<int64_t>(kSealSinkToks / kSealBlockToks, (pos0 - kSealLagToks) >> 4);
    const int64_t blk_end   = target_end >> 4;
    if (blk_end > blk_begin) {
        const int nhalf = hd / 128;
        const dim3 grid(static_cast<unsigned>(blk_end - blk_begin), static_cast<unsigned>(nkv * nhalf * 2), 1u);
        k_nc_seal4_encode_host<<<grid, 512, 0, cs>>>(
            st.k_seal, st.v_seal, st.host_k_seal, st.host_v_seal, st.ring_blocks,
            st.k_ring, st.v_ring, k, v, st.sealed_until, blk_begin, pos0, N, nkv, hd);
        k_nc_seal4_advance_host<<<1, 1, 0, cs>>>(st.sealed_until, static_cast<int32_t>(target_end));
    }
    const int start_t = std::max<int>(0, N - kSealRingToks);
    const size_t rtotal = static_cast<size_t>(N - start_t) * w;
    if (rtotal > 0) {
        k_nc_seal4_write_ring_host<<<static_cast<unsigned>((rtotal + 255u) / 256u), 256, 0, cs>>>(
            st.k_ring, st.v_ring, k, v, N, pos0, start_t, nkv, hd);
    }
}

void seal4_append_dev(const Seal4State & st, const float * k, const float * v,
                      int N, int64_t pos0_imm, const int64_t * d_pos0, int nkv, int hd, void * stream) {
    if (N <= 0) { return; }
    cudaStream_t cs = static_cast<cudaStream_t>(stream);
    const size_t w = static_cast<size_t>(nkv) * static_cast<size_t>(hd);
    const size_t total = static_cast<size_t>(N) * w;
    k_nc_seal4_dev_write<<<static_cast<unsigned>((total + 255u) / 256u), 256, 0, cs>>>(
        st.k_sink, st.v_sink, st.k_ring, st.v_ring, k, v, N, pos0_imm, d_pos0, nkv, hd, st.sealed_until);
    const int nhalf = hd / 128;
    const dim3 grid(2u, static_cast<unsigned>(nkv * nhalf * 2), 1u);
    k_nc_seal4_dev_encode<<<grid, 512, 0, cs>>>(
        st.k_seal, st.v_seal, st.host_k_seal, st.host_v_seal, st.ring_blocks,
        st.k_ring, st.v_ring, st.sealed_until, pos0_imm, d_pos0, N, nkv, hd);
    k_nc_seal4_dev_advance<<<1, 1, 0, cs>>>(st.sealed_until, pos0_imm, d_pos0, N);
}

void seal4_append_slots(const Seal4SlotTab & tab, const float * k, const float * v,
                        int nkv, int hd, void * stream) {
    if (tab.n_slots <= 0) { return; }
    cudaStream_t cs = static_cast<cudaStream_t>(stream);
    const size_t w = static_cast<size_t>(nkv) * static_cast<size_t>(hd);
    const dim3 wgrid(static_cast<unsigned>((w + 255u) / 256u), static_cast<unsigned>(tab.n_slots), 1u);
    k_nc_seal4_slots_write<<<wgrid, 256, 0, cs>>>(tab, k, v, nkv, hd);
    const int nhalf = hd / 128;
    const dim3 egrid(2u, static_cast<unsigned>(nkv * nhalf * 2), static_cast<unsigned>(tab.n_slots));
    k_nc_seal4_slots_encode<<<egrid, 512, 0, cs>>>(tab, nkv, hd);
    k_nc_seal4_slots_advance<<<1, static_cast<unsigned>(std::max(32, tab.n_slots)), 0, cs>>>(tab);
}

void seal4_append_slots_dev(Seal4SlotTab * tab_d, int n_slots, const float * k, const float * v,
                            int nkv, int hd, void * stream) {
    if (n_slots <= 0 || !tab_d) { return; }
    cudaStream_t cs = static_cast<cudaStream_t>(stream);
    const size_t w = static_cast<size_t>(nkv) * static_cast<size_t>(hd);
    const dim3 wgrid(static_cast<unsigned>((w + 255u) / 256u), static_cast<unsigned>(n_slots), 1u);
    k_nc_seal4_slots_write_dev<<<wgrid, 256, 0, cs>>>(tab_d, k, v, nkv, hd);
    const int nhalf = hd / 128;
    const dim3 egrid(2u, static_cast<unsigned>(nkv * nhalf * 2), static_cast<unsigned>(n_slots));
    k_nc_seal4_slots_encode_dev<<<egrid, 512, 0, cs>>>(tab_d, nkv, hd);
    k_nc_seal4_slots_advance_dev<<<1, static_cast<unsigned>(std::max(32, n_slots)), 0, cs>>>(tab_d);
}

void seal4_cut_slots_dev(const Seal4SlotTab * tabs, int n_layers, int row, int keep, void * stream) {
    if (n_layers <= 0 || !tabs) { return; }
    k_nc_seal4_slots_cut<<<static_cast<unsigned>((n_layers + 31) / 32), 32, 0, static_cast<cudaStream_t>(stream)>>>(
        tabs, n_layers, row, keep);
}

int seal4_splits(int rows, int nh, size_t part_floats) {
    static const int cfg = []() {
        const char * e = std::getenv("MAYA_NC_SEAL4_SPLITS");
        const int v = e != nullptr ? std::atoi(e) : 0;
        return v >= 1 && v <= kSealStepSplits ? v : 0;
    }();
    int n = cfg > 0 ? cfg : (rows <= kSealStepRows ? kSealStepSplits : 8);
    while (n > 1 && static_cast<size_t>(rows) * static_cast<size_t>(nh) * static_cast<size_t>(n) * kSealPartFloats > part_floats) { n >>= 1; }
    return n;
}

void seal4_attn_256(const Seal4State & st, const float * q_all, const int32_t * sel_ids,
                    int T, int nh, int nkv, int topk, float attn_scale,
                    int64_t pos0_imm, const int64_t * d_pos0, int pos_offset,
                    bool do_sel, int n_splits, float * scratch, float * out, void * stream) {
    if (T <= 0) { return; }
    const Seal4SlotTab tab = make_one_tab(st);
    cudaStream_t cs = static_cast<cudaStream_t>(stream);
    const int group = nh / nkv;
    const int ns = (scratch != nullptr && n_splits > 1) ? n_splits : 1;
    if (group >= 8 && (group % 8) == 0) {
        launch_attn_256<8>(tab, q_all, sel_ids, T, nh, nkv, topk, attn_scale, pos0_imm, d_pos0, pos_offset,
                           do_sel, false, ns, scratch, out, cs);
    } else if (group >= 4 && (group % 4) == 0) {
        launch_attn_256<4>(tab, q_all, sel_ids, T, nh, nkv, topk, attn_scale, pos0_imm, d_pos0, pos_offset,
                           do_sel, false, ns, scratch, out, cs);
    } else {
        launch_attn_256<1>(tab, q_all, sel_ids, T, nh, nkv, topk, attn_scale, pos0_imm, d_pos0, pos_offset,
                           do_sel, false, ns, scratch, out, cs);
    }
}

void seal4_attn_256_slots(const Seal4SlotTab & tab, const float * q_all, const int32_t * sel_ids,
                          int nh, int nkv, int topk, float attn_scale,
                          int n_splits, float * scratch, float * out, void * stream) {
    if (tab.n_slots <= 0) { return; }
    cudaStream_t cs = static_cast<cudaStream_t>(stream);
    const int group = nh / nkv;
    const int ns = (scratch != nullptr && n_splits > 1) ? n_splits : 1;
    if (group >= 8 && (group % 8) == 0) {
        launch_attn_256<8>(tab, q_all, sel_ids, tab.n_slots, nh, nkv, topk, attn_scale, 0, nullptr, 0,
                           false, true, ns, scratch, out, cs);
    } else if (group >= 4 && (group % 4) == 0) {
        launch_attn_256<4>(tab, q_all, sel_ids, tab.n_slots, nh, nkv, topk, attn_scale, 0, nullptr, 0,
                           false, true, ns, scratch, out, cs);
    } else {
        launch_attn_256<1>(tab, q_all, sel_ids, tab.n_slots, nh, nkv, topk, attn_scale, 0, nullptr, 0,
                           false, true, ns, scratch, out, cs);
    }
}

void seal4_attn_256_slots_dev(const Seal4SlotTab * tab_d, int n_slots, const float * q_all, const int32_t * sel_ids,
                              int nh, int nkv, int topk, float attn_scale,
                              int n_splits, float * scratch, float * out, void * stream) {
    if (n_slots <= 0 || !tab_d) { return; }
    const Seal4SlotTab dummy{};
    cudaStream_t cs = static_cast<cudaStream_t>(stream);
    const int group = nh / nkv;
    const int ns = (scratch != nullptr && n_splits > 1) ? n_splits : 1;
    if (group >= 8 && (group % 8) == 0) {
        launch_attn_256<8>(dummy, q_all, sel_ids, n_slots, nh, nkv, topk, attn_scale, 0, nullptr, 0,
                           false, true, ns, scratch, out, cs, tab_d);
    } else if (group >= 4 && (group % 4) == 0) {
        launch_attn_256<4>(dummy, q_all, sel_ids, n_slots, nh, nkv, topk, attn_scale, 0, nullptr, 0,
                           false, true, ns, scratch, out, cs, tab_d);
    } else {
        launch_attn_256<1>(dummy, q_all, sel_ids, n_slots, nh, nkv, topk, attn_scale, 0, nullptr, 0,
                           false, true, ns, scratch, out, cs, tab_d);
    }
}

void seal4_dequant_rows(const Seal4State & st, int64_t pos0, int64_t n_rows,
                        int nkv, int hd, float * k_out, float * v_out, void * stream) {
    if (n_rows <= 0) { return; }
    const int nhalf = hd / 128;
    const int64_t ring_lo = (st.ring_blocks > 0)
                                ? std::max<int64_t>(0, seal4_blocks_for(pos0 + n_rows) - st.ring_blocks)
                                : 0;
    const dim3 grid(static_cast<unsigned>(n_rows), static_cast<unsigned>(nkv * nhalf), 1u);
    k_nc_seal4_dequant_rows<<<grid, 32, 0, static_cast<cudaStream_t>(stream)>>>(
        st.k_seal, st.v_seal, st.host_k_seal, st.host_v_seal, st.ring_blocks, ring_lo,
        st.k_sink, st.v_sink, st.k_ring, st.v_ring, st.sealed_until, pos0, nkv, hd, k_out, v_out);
}

}  // namespace nc
