// src/nb43/nb43_kernels.cu - Fused Blackwell (sm_120a) CUDA kernels for Nanbeige4.3-3B Looped Transformer.
#include "nb43_kernels.cuh"

#if !defined(MAYA_USE_HIP)
#include <cuda_bf16.h>
#endif
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>

namespace maya::nb43 {
namespace {

// Minimal ggml block layouts (verified identical to third_party/ggml/ggml-common.h)
struct BlkQ8_0 {
    __half d;
    int8_t qs[32];
};
struct BlkQ8_1 {
    __half2 ds;
    int8_t qs[32];
};
struct BlkQ4_K {
    __half2 dm;
    uint8_t scales[12];
    uint8_t qs[128];
};
struct BlkQ5_K {
    __half2 dm;
    uint8_t scales[12];
    uint8_t qh[32];
    uint8_t qs[128];
};
struct BlkQ6_K {
    uint8_t ql[128];
    uint8_t qh[64];
    int8_t scales[16];
    __half d;
};
static_assert(sizeof(BlkQ8_0) == 34 && sizeof(BlkQ8_1) == 36 && sizeof(BlkQ4_K) == 144 &&
              sizeof(BlkQ5_K) == 176 && sizeof(BlkQ6_K) == 210, "ggml block sizes");

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

__device__ __forceinline__ float warp_max(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}

__device__ __forceinline__ float block_sum_256(float v, float* red) {
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
    v = warp_sum(v);
    if (lane == 0) red[w] = v;
    __syncthreads();
    float s = 0.0f;
    if (w == 0) {
        s = lane < 8 ? red[lane] : 0.0f;
        s = warp_sum(s);
        if (lane == 0) red[0] = s;
    }
    __syncthreads();
    return red[0];
}

__device__ __forceinline__ float block_sum_1024(float v, float* red) {
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
    v = warp_sum(v);
    if (lane == 0) red[w] = v;
    __syncthreads();
    if (w == 0) {
        const float s = warp_sum(red[lane]);
        if (lane == 0) red[0] = s;
    }
    __syncthreads();
    return red[0];
}

__device__ __forceinline__ void q8_1_store_warp(float v, BlkQ8_1* dst, int lane) {
    const float amax = warp_max(fabsf(v));
    const float sum = warp_sum(v);
    const float d = fminf(amax / 127.0f, 65504.0f);
    const int8_t q = amax == 0.0f ? 0 : (int8_t) fmaxf(-127.0f, fminf(127.0f, rintf(v / d)));
    dst->qs[lane] = q;
    if (lane == 0) dst->ds = make_half2(d, fmaxf(-65504.0f, fminf(65504.0f, sum)));
}

__device__ __forceinline__ void q8_0_store_warp(float v, BlkQ8_0* dst, int lane) {
    const float amax = warp_max(fabsf(v));
    const float d = fminf(amax / 127.0f, 65504.0f);
    const int8_t q = amax == 0.0f ? 0 : (int8_t) fmaxf(-127.0f, fminf(127.0f, rintf(v / d)));
    dst->qs[lane] = q;
    if (lane == 0) dst->d = __float2half(d);
}

__device__ __forceinline__ float dequant_elem(const uint8_t* tab, int type, int cols, int row, int e) {
    switch (type) {
        case 0: return ((const float*) tab)[(size_t) row * cols + e];
        case 1: return __half2float(((const __half*) tab)[(size_t) row * cols + e]);
        case 30: {
            const uint16_t b = ((const uint16_t*) tab)[(size_t) row * cols + e];
            return __uint_as_float((uint32_t) b << 16);
        }
        case 8: {  // Q8_0
            const BlkQ8_0* q = (const BlkQ8_0*) tab + (size_t) row * (cols / 32) + e / 32;
            return __half2float(q->d) * (float) q->qs[e & 31];
        }
        case 12: {  // Q4_K
            const BlkQ4_K* q = (const BlkQ4_K*) tab + (size_t) row * (cols / 256) + e / 256;
            const int r = e & 255, j = r >> 6, l = r & 31, hi = (r & 63) >= 32, is = 2 * j + hi;
            uint8_t sc, mn;
            if (is < 4) {
                sc = q->scales[is] & 63;
                mn = q->scales[is + 4] & 63;
            } else {
                sc = (q->scales[is + 4] & 0xF) | ((q->scales[is - 4] >> 6) << 4);
                mn = (q->scales[is + 4] >> 4) | ((q->scales[is] >> 6) << 4);
            }
            const uint8_t b = q->qs[32 * j + l];
            const int v = hi ? (b >> 4) : (b & 0xF);
            return __low2float(q->dm) * (float) sc * (float) v - __high2float(q->dm) * (float) mn;
        }
        case 13: {  // Q5_K
            const BlkQ5_K* q = (const BlkQ5_K*) tab + (size_t) row * (cols / 256) + e / 256;
            const int r = e & 255, j = r >> 6, l = r & 31, hi = (r & 63) >= 32, is = 2 * j + hi;
            uint8_t sc, mn;
            if (is < 4) {
                sc = q->scales[is] & 63;
                mn = q->scales[is + 4] & 63;
            } else {
                sc = (q->scales[is + 4] & 0xF) | ((q->scales[is - 4] >> 6) << 4);
                mn = (q->scales[is + 4] >> 4) | ((q->scales[is] >> 6) << 4);
            }
            const uint8_t b = q->qs[32 * j + l];
            const int lo4 = hi ? (b >> 4) : (b & 0xF);
            const int hb = ((q->qh[l] >> is) & 1) << 4;
            return __low2float(q->dm) * (float) sc * (float) (lo4 | hb) - __high2float(q->dm) * (float) mn;
        }
        case 14: {  // Q6_K
            const BlkQ6_K* q = (const BlkQ6_K*) tab + (size_t) row * (cols / 256) + e / 256;
            const int r = e & 255, h = r >> 7, rr = r & 127, qt = rr >> 5, l = rr & 31, is = l >> 4;
            const uint8_t* ql = q->ql + 64 * h;
            const uint8_t* qh = q->qh + 32 * h;
            const int8_t* sc = q->scales + 8 * h;
            const int lo = (qt & 1) ? ql[l + 32] : ql[l];
            const int v = (qt < 2 ? (lo & 0xF) : (lo >> 4)) | (((qh[l] >> (2 * qt)) & 3) << 4);
            return __half2float(q->d) * (float) sc[is + 2 * qt] * (float) (v - 32);
        }
        default: return 0.0f;
    }
}

// ---------------------------------------------------------------- Embed Lookup
__global__ void embed_lookup_kernel(const uint8_t* __restrict__ table, int type, int n_vocab,
                                    const int* __restrict__ tok_ids, const StepDyn* __restrict__ dyn,
                                    int E, float* __restrict__ out) {
    const int b = blockIdx.x;
    const int tok = dyn != nullptr ? dyn->tokens[b] : tok_ids[b];
    const int safe_tok = (tok >= 0 && tok < n_vocab) ? tok : 0;
    float* dst = out + (size_t) b * E;
    for (int e = threadIdx.x; e < E; e += blockDim.x) {
        dst[e] = dequant_elem(table, type, E, safe_tok, e);
    }
}

// ---------------------------------------------------------------- Fused Resid + Tap + RMSNorm + Q8_1
// 1024 threads = 32 warps; for E=3072 (96 Q8_1 blocks), each warp executes only 3 iterations (4x faster on B=1,
// bit-identical reduction tree across B=1..8).
__global__ void __launch_bounds__(1024) resid_rms_q8_1_kernel(
    float* __restrict__ h, const float* __restrict__ add, const float* __restrict__ norm_w,
    float eps, int E, float* __restrict__ x_out, BlkQ8_1* __restrict__ xq_out,
    float* __restrict__ tap_stage, int tap_ring, int tap_K, int tap_k,
    int pos0, const StepDyn* __restrict__ dyn) {
    __shared__ float red[32];
    const int b = blockIdx.x;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int nb = E >> 5;  // E / 32 (96 for E=3072 -> 3 iterations per warp)
    float* hr = h + (size_t) b * E;
    const float* ar = add != nullptr ? add + (size_t) b * E : nullptr;
    float* tr = nullptr;
    if (tap_stage != nullptr) {
        const int p = (dyn != nullptr ? dyn->pos0 : pos0) + b;
        tr = tap_stage + ((size_t) (p % tap_ring) * tap_K + tap_k) * E;
    }
    float vals[8];  // up to 8 * 1024 = 8192 (E=3072 uses 3)
    float ss = 0.0f;
    int idx = 0;
    for (int blk = warp; blk < nb; blk += 32) {
        const int e = (blk << 5) + lane;
        float v = hr[e];
        if (ar != nullptr) {
            v += ar[e];
            hr[e] = v;
        }
        if (tr != nullptr) tr[e] = v;
        vals[idx++] = v;
        ss += v * v;
    }
    const float inv = rsqrtf(block_sum_1024(ss, red) / (float) E + eps);
    float* xr = x_out != nullptr ? x_out + (size_t) b * E : nullptr;
    BlkQ8_1* xqr = xq_out + (size_t) b * nb;
    idx = 0;
    for (int blk = warp; blk < nb; blk += 32) {
        const int e = (blk << 5) + lane;
        const float xv = vals[idx++] * inv * norm_w[e];
        if (xr != nullptr) xr[e] = xv;
        q8_1_store_warp(xv, xqr + blk, lane);
    }
}

// ---------------------------------------------------------------- Fused Loop 0 -> Loop 1 Boundary
// h += add; h = rms(h, loop_norm_w); [tap h]; x = rms(h, next_attn_norm_w); xq = q8_1(x).
__global__ void __launch_bounds__(1024) interloop_norm_q8_1_kernel(
    float* __restrict__ h, const float* __restrict__ add,
    const float* __restrict__ loop_norm_w, const float* __restrict__ next_attn_norm_w,
    float eps, int E, float* __restrict__ x_out, BlkQ8_1* __restrict__ xq_out,
    float* __restrict__ tap_stage, int tap_ring, int tap_K, int tap_k,
    int pos0, const StepDyn* __restrict__ dyn) {
    __shared__ float red[32];
    const int b = blockIdx.x;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int nb = E >> 5;
    float* hr = h + (size_t) b * E;
    const float* ar = add != nullptr ? add + (size_t) b * E : nullptr;
    float* tr = nullptr;
    if (tap_stage != nullptr) {
        const int p = (dyn != nullptr ? dyn->pos0 : pos0) + b;
        tr = tap_stage + ((size_t) (p % tap_ring) * tap_K + tap_k) * E;
    }
    float vals[8];
    float ss1 = 0.0f;
    int idx = 0;
    for (int blk = warp; blk < nb; blk += 32) {
        const int e = (blk << 5) + lane;
        float v = hr[e] + (ar != nullptr ? ar[e] : 0.0f);
        vals[idx++] = v;
        ss1 += v * v;
    }
    const float inv1 = rsqrtf(block_sum_1024(ss1, red) / (float) E + eps);
    float ss2 = 0.0f;
    idx = 0;
    for (int blk = warp; blk < nb; blk += 32) {
        const int e = (blk << 5) + lane;
        const float hv = vals[idx] * inv1 * loop_norm_w[e];
        hr[e] = hv;
        if (tr != nullptr) tr[e] = hv;
        vals[idx++] = hv;
        ss2 += hv * hv;
    }
    const float inv2 = rsqrtf(block_sum_1024(ss2, red) / (float) E + eps);
    float* xr = x_out != nullptr ? x_out + (size_t) b * E : nullptr;
    BlkQ8_1* xqr = xq_out + (size_t) b * nb;
    idx = 0;
    for (int blk = warp; blk < nb; blk += 32) {
        const int e = (blk << 5) + lane;
        const float xv = vals[idx++] * inv2 * next_attn_norm_w[e];
        if (xr != nullptr) xr[e] = xv;
        q8_1_store_warp(xv, xqr + blk, lane);
    }
}

// ---------------------------------------------------------------- Fused LLAMA_ROPE_TYPE_NORM + KV Cache Store
// Grid: dim3(n_kv, B), 64 threads (kHeadDim / 2).
// Computes exp2f + sincosf ONCE per (kvh, b) and applies to all G=n_head/n_kv query heads + K using float2 / half2!
template<int KV_MODE>
__global__ void __launch_bounds__(64) rope_norm_kv_store_kernel(
    float* __restrict__ Q, float* __restrict__ K, const float* __restrict__ V,
    void* __restrict__ kv_k, void* __restrict__ kv_v,
    int n_head, int n_kv, float neg_2_log2_theta_over_d, int pos0, const StepDyn* __restrict__ dyn) {
    const int kvh = blockIdx.x;
    const int b = blockIdx.y;
    const int pos = (dyn != nullptr ? dyn->pos0 : pos0) + b;
    const int j = threadIdx.x;  // 0..63
    const float freq = exp2f((float) j * neg_2_log2_theta_over_d);
    const float angle = (float) pos * freq;
    float sn, cs;
    sincosf(angle, &sn, &cs);

    // 1. Rotate all G query heads sharing this KV head (vectorized float2 loads/stores)
    const int G = n_head / n_kv;
    const int h0 = kvh * G;
    for (int g = 0; g < G; ++g) {
        float2* q2 = reinterpret_cast<float2*>(Q + ((size_t) b * n_head + (h0 + g)) * kHeadDim) + j;
        const float2 x = *q2;
        *q2 = make_float2(x.x * cs - x.y * sn, x.x * sn + x.y * cs);
    }

    // 2. Rotate K and store K, V into logical layer's KV cache
    float2* k2 = reinterpret_cast<float2*>(K + ((size_t) b * n_kv + kvh) * kHeadDim) + j;
    const float2* v2 = reinterpret_cast<const float2*>(V + ((size_t) b * n_kv + kvh) * kHeadDim) + j;
    const float2 kx = *k2;
    const float k0 = kx.x * cs - kx.y * sn;
    const float k1 = kx.x * sn + kx.y * cs;
    *k2 = make_float2(k0, k1);
    const float2 vx = *v2;

    if constexpr (KV_MODE == 0) {
        const size_t off2 = ((size_t) pos * n_kv + kvh) * (kHeadDim / 2) + j;
        reinterpret_cast<__half2*>(kv_k)[off2] = __floats2half2_rn(k0, k1);
        reinterpret_cast<__half2*>(kv_v)[off2] = __floats2half2_rn(vx.x, vx.y);
    } else {
        __shared__ float sk[kHeadDim];
        __shared__ float sv[kHeadDim];
        sk[2 * j]     = k0;
        sk[2 * j + 1] = k1;
        sv[2 * j]     = vx.x;
        sv[2 * j + 1] = vx.y;
        __syncthreads();
        const int w = j >> 5, lane = j & 31;
        const size_t blk_base = ((size_t) pos * n_kv + kvh) * (kHeadDim / 32);
        BlkQ8_0* dk = (BlkQ8_0*) kv_k + blk_base;
        BlkQ8_0* dv = (BlkQ8_0*) kv_v + blk_base;
        q8_0_store_warp(sk[(w * 2 + 0) * 32 + lane], dk + w * 2 + 0, lane);
        q8_0_store_warp(sk[(w * 2 + 1) * 32 + lane], dk + w * 2 + 1, lane);
        q8_0_store_warp(sv[(w * 2 + 0) * 32 + lane], dv + w * 2 + 0, lane);
        q8_0_store_warp(sv[(w * 2 + 1) * 32 + lane], dv + w * 2 + 1, lane);
    }
}

// ---------------------------------------------------------------- Split-K FlashDecoding Causal GQA (B = 1..8)
// Zero-barrier warp-level vectorized kernels for head_dim = 128:
//   - 1 warp (32 lanes) owns all 128 elements (4 elements/lane -> 64-bit uint2 loads = 256B = 2 cache lines/warp).
//   - ZERO __syncthreads(), ZERO shared memory, 6x KV register reuse across G=6 GQA query heads!
//   - B == 1: 4 warps/block -> each warp runs 1 split (sp = blockIdx.y * 4 + warp).
//   - B > 1:  4 warps/block -> each warp runs 1 batch row b = blockIdx.z * 4 + warp (4x L1 K/V sharing * 6x reg reuse = 24x).

constexpr float kNegInf = -3.402823466e+38f;

template<int KV_MODE, int G_MAX>
__global__ void __launch_bounds__(128) gqa_decode_b1_kernel(
    const float* __restrict__ Q, const void* __restrict__ kv_k, const void* __restrict__ kv_v,
    int n_head, int n_kv, float scale, int pos0, int splits, int per_split,
    const StepDyn* __restrict__ dyn, float* __restrict__ part) {
    const int ns = dyn != nullptr ? dyn->splits : splits;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int sp = blockIdx.y * 4 + warp;
    if (sp >= ns) return;

    const int kvh = blockIdx.x;
    const int G = n_head / n_kv;
    const int kv_len = dyn != nullptr ? dyn->kv_len : (pos0 + 1);
    const int ps = dyn != nullptr ? dyn->per_split : per_split;
    const int k0 = sp * ps;
    const int k1 = min(kv_len, k0 + ps);

    float q0[G_MAX], q1[G_MAX], q2[G_MAX], q3[G_MAX];
    float a0[G_MAX], a1[G_MAX], a2[G_MAX], a3[G_MAX];
    float mrun[G_MAX], lrun[G_MAX];

#pragma unroll
    for (int g = 0; g < G_MAX; ++g) {
        if (g < G) {
            const float* qh = Q + (size_t) (kvh * G + g) * kHeadDim;
            if constexpr (KV_MODE == 0) {
                const float4 qv = *reinterpret_cast<const float4*>(qh + 4 * lane);
                q0[g] = qv.x * scale; q1[g] = qv.y * scale;
                q2[g] = qv.z * scale; q3[g] = qv.w * scale;
            } else {
                q0[g] = qh[0  + lane] * scale;
                q1[g] = qh[32 + lane] * scale;
                q2[g] = qh[64 + lane] * scale;
                q3[g] = qh[96 + lane] * scale;
            }
        } else {
            q0[g] = q1[g] = q2[g] = q3[g] = 0.0f;
        }
        a0[g] = a1[g] = a2[g] = a3[g] = 0.0f;
        mrun[g] = kNegInf;
        lrun[g] = 0.0f;
    }

    for (int kp = k0; kp < k1; ++kp) {
        float k0v, k1v, k2v, k3v;
        float v0v, v1v, v2v, v3v;
        if constexpr (KV_MODE == 0) {
            const size_t off = ((size_t) kp * n_kv + kvh) * kHeadDim + 4 * lane;
            const uint2 kr = __ldg(reinterpret_cast<const uint2*>((const __half*) kv_k + off));
            const uint2 vr = __ldg(reinterpret_cast<const uint2*>((const __half*) kv_v + off));
            const float2 kf0 = __half22float2(*reinterpret_cast<const __half2*>(&kr.x));
            const float2 kf1 = __half22float2(*reinterpret_cast<const __half2*>(&kr.y));
            const float2 vf0 = __half22float2(*reinterpret_cast<const __half2*>(&vr.x));
            const float2 vf1 = __half22float2(*reinterpret_cast<const __half2*>(&vr.y));
            k0v = kf0.x; k1v = kf0.y; k2v = kf1.x; k3v = kf1.y;
            v0v = vf0.x; v1v = vf0.y; v2v = vf1.x; v3v = vf1.y;
        } else {
            const size_t blk = ((size_t) kp * n_kv + kvh) * 4;
            const BlkQ8_0* kb = (const BlkQ8_0*) kv_k + blk;
            const BlkQ8_0* vb = (const BlkQ8_0*) kv_v + blk;
            k0v = __half2float(kb[0].d) * (float) kb[0].qs[lane];
            k1v = __half2float(kb[1].d) * (float) kb[1].qs[lane];
            k2v = __half2float(kb[2].d) * (float) kb[2].qs[lane];
            k3v = __half2float(kb[3].d) * (float) kb[3].qs[lane];
            v0v = __half2float(vb[0].d) * (float) vb[0].qs[lane];
            v1v = __half2float(vb[1].d) * (float) vb[1].qs[lane];
            v2v = __half2float(vb[2].d) * (float) vb[2].qs[lane];
            v3v = __half2float(vb[3].d) * (float) vb[3].qs[lane];
        }

#pragma unroll
        for (int g = 0; g < G_MAX; ++g) {
            if (g >= G) break;
            const float score = warp_sum(q0[g] * k0v + q1[g] * k1v + q2[g] * k2v + q3[g] * k3v);
            const float mo = mrun[g];
            const float mn = fmaxf(mo, score);
            const float cf = (mo <= kNegInf) ? 0.0f : __expf(mo - mn);
            const float pw = __expf(score - mn);
            mrun[g] = mn;
            lrun[g] = lrun[g] * cf + pw;
            a0[g] = a0[g] * cf + pw * v0v;
            a1[g] = a1[g] * cf + pw * v1v;
            a2[g] = a2[g] * cf + pw * v2v;
            a3[g] = a3[g] * cf + pw * v3v;
        }
    }

#pragma unroll
    for (int g = 0; g < G_MAX; ++g) {
        if (g >= G) break;
        const int h = kvh * G + g;
        float* P = part + ((size_t) sp * n_head + h) * kAttnPartStride;
        if (lane == 0) {
            P[0] = mrun[g];
            P[1] = lrun[g];
        }
        if constexpr (KV_MODE == 0) {
            P[2 + 4 * lane + 0] = a0[g];
            P[2 + 4 * lane + 1] = a1[g];
            P[2 + 4 * lane + 2] = a2[g];
            P[2 + 4 * lane + 3] = a3[g];
        } else {
            P[2 + 0  + lane] = a0[g];
            P[2 + 32 + lane] = a1[g];
            P[2 + 64 + lane] = a2[g];
            P[2 + 96 + lane] = a3[g];
        }
    }
}

template<int KV_MODE, int G_MAX>
__global__ void __launch_bounds__(128) gqa_decode_bn_kernel(
    const float* __restrict__ Q, const void* __restrict__ kv_k, const void* __restrict__ kv_v,
    int B, int n_head, int n_kv, float scale, int pos0, int splits, int per_split,
    const StepDyn* __restrict__ dyn, float* __restrict__ part) {
    const int ns = dyn != nullptr ? dyn->splits : splits;
    const int sp = blockIdx.y;
    if (sp >= ns) return;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int b = blockIdx.z * 4 + warp;
    if (b >= B) return;

    const int kvh = blockIdx.x;
    const int G = n_head / n_kv;
    const int p0 = dyn != nullptr ? dyn->pos0 : pos0;
    const int kv_len = dyn != nullptr ? dyn->kv_len : (p0 + B);
    const int ps = dyn != nullptr ? dyn->per_split : per_split;
    const int k0 = sp * ps;
    const int k1 = min(min(kv_len, k0 + ps), p0 + b + 1);

    float q0[G_MAX], q1[G_MAX], q2[G_MAX], q3[G_MAX];
    float a0[G_MAX], a1[G_MAX], a2[G_MAX], a3[G_MAX];
    float mrun[G_MAX], lrun[G_MAX];

#pragma unroll
    for (int g = 0; g < G_MAX; ++g) {
        if (g < G) {
            const float* qh = Q + ((size_t) b * n_head + (kvh * G + g)) * kHeadDim;
            if constexpr (KV_MODE == 0) {
                const float4 qv = *reinterpret_cast<const float4*>(qh + 4 * lane);
                q0[g] = qv.x * scale; q1[g] = qv.y * scale;
                q2[g] = qv.z * scale; q3[g] = qv.w * scale;
            } else {
                q0[g] = qh[0  + lane] * scale;
                q1[g] = qh[32 + lane] * scale;
                q2[g] = qh[64 + lane] * scale;
                q3[g] = qh[96 + lane] * scale;
            }
        } else {
            q0[g] = q1[g] = q2[g] = q3[g] = 0.0f;
        }
        a0[g] = a1[g] = a2[g] = a3[g] = 0.0f;
        mrun[g] = kNegInf;
        lrun[g] = 0.0f;
    }

    for (int kp = k0; kp < k1; ++kp) {
        float k0v, k1v, k2v, k3v;
        float v0v, v1v, v2v, v3v;
        if constexpr (KV_MODE == 0) {
            const size_t off = ((size_t) kp * n_kv + kvh) * kHeadDim + 4 * lane;
            const uint2 kr = __ldg(reinterpret_cast<const uint2*>((const __half*) kv_k + off));
            const uint2 vr = __ldg(reinterpret_cast<const uint2*>((const __half*) kv_v + off));
            const float2 kf0 = __half22float2(*reinterpret_cast<const __half2*>(&kr.x));
            const float2 kf1 = __half22float2(*reinterpret_cast<const __half2*>(&kr.y));
            const float2 vf0 = __half22float2(*reinterpret_cast<const __half2*>(&vr.x));
            const float2 vf1 = __half22float2(*reinterpret_cast<const __half2*>(&vr.y));
            k0v = kf0.x; k1v = kf0.y; k2v = kf1.x; k3v = kf1.y;
            v0v = vf0.x; v1v = vf0.y; v2v = vf1.x; v3v = vf1.y;
        } else {
            const size_t blk = ((size_t) kp * n_kv + kvh) * 4;
            const BlkQ8_0* kb = (const BlkQ8_0*) kv_k + blk;
            const BlkQ8_0* vb = (const BlkQ8_0*) kv_v + blk;
            k0v = __half2float(kb[0].d) * (float) kb[0].qs[lane];
            k1v = __half2float(kb[1].d) * (float) kb[1].qs[lane];
            k2v = __half2float(kb[2].d) * (float) kb[2].qs[lane];
            k3v = __half2float(kb[3].d) * (float) kb[3].qs[lane];
            v0v = __half2float(vb[0].d) * (float) vb[0].qs[lane];
            v1v = __half2float(vb[1].d) * (float) vb[1].qs[lane];
            v2v = __half2float(vb[2].d) * (float) vb[2].qs[lane];
            v3v = __half2float(vb[3].d) * (float) vb[3].qs[lane];
        }

#pragma unroll
        for (int g = 0; g < G_MAX; ++g) {
            if (g >= G) break;
            const float score = warp_sum(q0[g] * k0v + q1[g] * k1v + q2[g] * k2v + q3[g] * k3v);
            const float mo = mrun[g];
            const float mn = fmaxf(mo, score);
            const float cf = (mo <= kNegInf) ? 0.0f : __expf(mo - mn);
            const float pw = __expf(score - mn);
            mrun[g] = mn;
            lrun[g] = lrun[g] * cf + pw;
            a0[g] = a0[g] * cf + pw * v0v;
            a1[g] = a1[g] * cf + pw * v1v;
            a2[g] = a2[g] * cf + pw * v2v;
            a3[g] = a3[g] * cf + pw * v3v;
        }
    }

#pragma unroll
    for (int g = 0; g < G_MAX; ++g) {
        if (g >= G) break;
        const int h = kvh * G + g;
        float* P = part + (((size_t) sp * B + b) * n_head + h) * kAttnPartStride;
        if (lane == 0) {
            P[0] = mrun[g];
            P[1] = lrun[g];
        }
        if constexpr (KV_MODE == 0) {
            P[2 + 4 * lane + 0] = a0[g];
            P[2 + 4 * lane + 1] = a1[g];
            P[2 + 4 * lane + 2] = a2[g];
            P[2 + 4 * lane + 3] = a3[g];
        } else {
            P[2 + 0  + lane] = a0[g];
            P[2 + 32 + lane] = a1[g];
            P[2 + 64 + lane] = a2[g];
            P[2 + 96 + lane] = a3[g];
        }
    }
}

// Merge split-K partials -> optional FP32 out + fused Q8_1 quantization
// Grid: dim3(n_head, B), 128 threads (= kHeadDim = 4 warps = 4 Q8_1 blocks per head).
__global__ void __launch_bounds__(128) gqa_decode_merge_q8_1_kernel(
    const float* __restrict__ part, int B, int n_head, int splits, const StepDyn* __restrict__ dyn,
    float* __restrict__ out_f32, BlkQ8_1* __restrict__ out_q8_1) {
    const int h = blockIdx.x, b = blockIdx.y, d = threadIdx.x;
    const int ns = dyn != nullptr ? dyn->splits : splits;
    float v = 0.0f;
    if (ns == 1) {
        const float* P = part + ((size_t) b * n_head + h) * kAttnPartStride;
        const float L = P[1];
        v = L > 0.0f ? P[2 + d] / L : 0.0f;
    } else {
        float M = kNegInf;
        for (int s = 0; s < ns; ++s) {
            const float ms = part[(((size_t) s * B + b) * n_head + h) * kAttnPartStride];
            M = fmaxf(M, ms);
        }
        float L = 0.0f, a = 0.0f;
        if (M > kNegInf) {
            for (int s = 0; s < ns; ++s) {
                const float* P = part + (((size_t) s * B + b) * n_head + h) * kAttnPartStride;
                if (P[0] <= kNegInf) continue;
                const float f = __expf(P[0] - M);
                L += f * P[1];
                a += f * P[2 + d];
            }
        }
        v = L > 0.0f ? a / L : 0.0f;
    }
    if (out_f32 != nullptr) out_f32[((size_t) b * n_head + h) * kHeadDim + d] = v;
    if (out_q8_1 != nullptr) {
        q8_1_store_warp(v, out_q8_1 + ((size_t) b * n_head + h) * (kHeadDim / 32) + (d >> 5), d & 31);
    }
}

// Single-pass 8-warp fused causal GQA + Q8_1 quantization (grid: dim3(n_head, B), 256 threads = 8 warps/block).
// Splits KV across 8 warps in 4 KB shared memory -> fits 1 wave at B=8 (384 blocks x 8 warps across 60 SMs),
// ZERO attn_part_ global DRAM traffic, ZERO merge launch, and 100% bit-identical across B=1 and B=2..8!
template<int KV_MODE>
__global__ void __launch_bounds__(256) gqa_decode_direct_q8_1_kernel(
    const float* __restrict__ Q, const void* __restrict__ kv_k, const void* __restrict__ kv_v,
    int B, int n_head, int n_kv, float scale, int pos0, const StepDyn* __restrict__ dyn,
    float* __restrict__ out_f32, BlkQ8_1* __restrict__ out_q8_1) {
    constexpr int NW = 8;
    __shared__ float sm[NW];
    __shared__ float sl[NW];
    __shared__ __align__(16) float sa[NW][kHeadDim];

    const int h = blockIdx.x;
    const int b = blockIdx.y;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int G = n_head / n_kv;
    const int kvh = h / G;
    const int p0 = dyn != nullptr ? dyn->pos0 : pos0;
    const int kv_tot = dyn != nullptr ? dyn->kv_len : (p0 + B);
    const int kv_len = min(kv_tot, p0 + b + 1);

    const float* qh = Q + ((size_t) b * n_head + h) * kHeadDim;
    float q0, q1, q2, q3;
    if constexpr (KV_MODE == 0) {
        const float4 qv = *reinterpret_cast<const float4*>(qh + 4 * lane);
        q0 = qv.x * scale; q1 = qv.y * scale; q2 = qv.z * scale; q3 = qv.w * scale;
    } else {
        q0 = qh[0  + lane] * scale;
        q1 = qh[32 + lane] * scale;
        q2 = qh[64 + lane] * scale;
        q3 = qh[96 + lane] * scale;
    }
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    float mrun = kNegInf, lrun = 0.0f;

    for (int kp = warp; kp < kv_len; kp += NW) {
        float k0v, k1v, k2v, k3v, v0v, v1v, v2v, v3v;
        if constexpr (KV_MODE == 0) {
            const size_t off = ((size_t) kp * n_kv + kvh) * kHeadDim + 4 * lane;
            const uint2 kr = __ldg(reinterpret_cast<const uint2*>((const __half*) kv_k + off));
            const uint2 vr = __ldg(reinterpret_cast<const uint2*>((const __half*) kv_v + off));
            const float2 kf0 = __half22float2(*reinterpret_cast<const __half2*>(&kr.x));
            const float2 kf1 = __half22float2(*reinterpret_cast<const __half2*>(&kr.y));
            const float2 vf0 = __half22float2(*reinterpret_cast<const __half2*>(&vr.x));
            const float2 vf1 = __half22float2(*reinterpret_cast<const __half2*>(&vr.y));
            k0v = kf0.x; k1v = kf0.y; k2v = kf1.x; k3v = kf1.y;
            v0v = vf0.x; v1v = vf0.y; v2v = vf1.x; v3v = vf1.y;
        } else {
            const size_t blk = ((size_t) kp * n_kv + kvh) * 4;
            const BlkQ8_0* kb = (const BlkQ8_0*) kv_k + blk;
            const BlkQ8_0* vb = (const BlkQ8_0*) kv_v + blk;
            k0v = __half2float(kb[0].d) * (float) kb[0].qs[lane];
            k1v = __half2float(kb[1].d) * (float) kb[1].qs[lane];
            k2v = __half2float(kb[2].d) * (float) kb[2].qs[lane];
            k3v = __half2float(kb[3].d) * (float) kb[3].qs[lane];
            v0v = __half2float(vb[0].d) * (float) vb[0].qs[lane];
            v1v = __half2float(vb[1].d) * (float) vb[1].qs[lane];
            v2v = __half2float(vb[2].d) * (float) vb[2].qs[lane];
            v3v = __half2float(vb[3].d) * (float) vb[3].qs[lane];
        }
        const float score = warp_sum(q0 * k0v + q1 * k1v + q2 * k2v + q3 * k3v);
        const float mn = fmaxf(mrun, score);
        const float cf = (mrun <= kNegInf) ? 0.0f : __expf(mrun - mn);
        const float pw = __expf(score - mn);
        mrun = mn;
        lrun = lrun * cf + pw;
        a0 = a0 * cf + pw * v0v;
        a1 = a1 * cf + pw * v1v;
        a2 = a2 * cf + pw * v2v;
        a3 = a3 * cf + pw * v3v;
    }

    if (lane == 0) {
        sm[warp] = mrun;
        sl[warp] = lrun;
    }
    if constexpr (KV_MODE == 0) {
        *reinterpret_cast<float4*>(&sa[warp][4 * lane]) = make_float4(a0, a1, a2, a3);
    } else {
        sa[warp][0  + lane] = a0;
        sa[warp][32 + lane] = a1;
        sa[warp][64 + lane] = a2;
        sa[warp][96 + lane] = a3;
    }
    __syncthreads();

    // First 128 threads (4 warps = 128 dims = 4 Q8_1 blocks) merge all 16 warps + quantize directly
    if (threadIdx.x < kHeadDim) {
        const int d = threadIdx.x;
        float M = kNegInf;
#pragma unroll
        for (int w = 0; w < NW; ++w) M = fmaxf(M, sm[w]);
        float L = 0.0f, acc = 0.0f;
        if (M > kNegInf) {
#pragma unroll
            for (int w = 0; w < NW; ++w) {
                if (sm[w] <= kNegInf) continue;
                const float f = __expf(sm[w] - M);
                L += f * sl[w];
                acc += f * sa[w][d];
            }
        }
        const float v = L > 0.0f ? (acc / L) : 0.0f;
        if (out_f32 != nullptr) out_f32[((size_t) b * n_head + h) * kHeadDim + d] = v;
        if (out_q8_1 != nullptr) {
            q8_1_store_warp(v, out_q8_1 + ((size_t) b * n_head + h) * 4 + (d >> 5), d & 31);
        }
    }
}

// ---------------------------------------------------------------- Causal Prefill GQA Attention (Zero-Barrier 6x-Reuse)
// Grid: dim3(n_kv, (T + 3) / 4), 128 threads (4 warps; each warp handles 1 query token across all G query heads).
template<int KV_MODE, int G_MAX>
__global__ void __launch_bounds__(128) gqa_prefill_attn_kernel(
    const float* __restrict__ Q, const void* __restrict__ kv_k, const void* __restrict__ kv_v,
    int T, int pos0, int n_head, int n_kv, float scale, float* __restrict__ out) {
    const int kvh = blockIdx.x;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int t = blockIdx.y * 4 + warp;
    if (t >= T) return;

    const int G = n_head / n_kv;
    const int kv_len = pos0 + t + 1;

    float q0[G_MAX], q1[G_MAX], q2[G_MAX], q3[G_MAX];
    float a0[G_MAX], a1[G_MAX], a2[G_MAX], a3[G_MAX];
    float mrun[G_MAX], lrun[G_MAX];

#pragma unroll
    for (int g = 0; g < G_MAX; ++g) {
        if (g < G) {
            const float* qh = Q + ((size_t) t * n_head + (kvh * G + g)) * kHeadDim;
            if constexpr (KV_MODE == 0) {
                const float4 qv = *reinterpret_cast<const float4*>(qh + 4 * lane);
                q0[g] = qv.x * scale; q1[g] = qv.y * scale;
                q2[g] = qv.z * scale; q3[g] = qv.w * scale;
            } else {
                q0[g] = qh[0  + lane] * scale;
                q1[g] = qh[32 + lane] * scale;
                q2[g] = qh[64 + lane] * scale;
                q3[g] = qh[96 + lane] * scale;
            }
        } else {
            q0[g] = q1[g] = q2[g] = q3[g] = 0.0f;
        }
        a0[g] = a1[g] = a2[g] = a3[g] = 0.0f;
        mrun[g] = kNegInf;
        lrun[g] = 0.0f;
    }

    for (int kp = 0; kp < kv_len; ++kp) {
        float k0v, k1v, k2v, k3v;
        float v0v, v1v, v2v, v3v;
        if constexpr (KV_MODE == 0) {
            const size_t off = ((size_t) kp * n_kv + kvh) * kHeadDim + 4 * lane;
            const uint2 kr = __ldg(reinterpret_cast<const uint2*>((const __half*) kv_k + off));
            const uint2 vr = __ldg(reinterpret_cast<const uint2*>((const __half*) kv_v + off));
            const float2 kf0 = __half22float2(*reinterpret_cast<const __half2*>(&kr.x));
            const float2 kf1 = __half22float2(*reinterpret_cast<const __half2*>(&kr.y));
            const float2 vf0 = __half22float2(*reinterpret_cast<const __half2*>(&vr.x));
            const float2 vf1 = __half22float2(*reinterpret_cast<const __half2*>(&vr.y));
            k0v = kf0.x; k1v = kf0.y; k2v = kf1.x; k3v = kf1.y;
            v0v = vf0.x; v1v = vf0.y; v2v = vf1.x; v3v = vf1.y;
        } else {
            const size_t blk = ((size_t) kp * n_kv + kvh) * 4;
            const BlkQ8_0* kb = (const BlkQ8_0*) kv_k + blk;
            const BlkQ8_0* vb = (const BlkQ8_0*) kv_v + blk;
            k0v = __half2float(kb[0].d) * (float) kb[0].qs[lane];
            k1v = __half2float(kb[1].d) * (float) kb[1].qs[lane];
            k2v = __half2float(kb[2].d) * (float) kb[2].qs[lane];
            k3v = __half2float(kb[3].d) * (float) kb[3].qs[lane];
            v0v = __half2float(vb[0].d) * (float) vb[0].qs[lane];
            v1v = __half2float(vb[1].d) * (float) vb[1].qs[lane];
            v2v = __half2float(vb[2].d) * (float) vb[2].qs[lane];
            v3v = __half2float(vb[3].d) * (float) vb[3].qs[lane];
        }

#pragma unroll
        for (int g = 0; g < G_MAX; ++g) {
            if (g >= G) break;
            const float score = warp_sum(q0[g] * k0v + q1[g] * k1v + q2[g] * k2v + q3[g] * k3v);
            const float mo = mrun[g];
            const float mn = fmaxf(mo, score);
            const float cf = (mo <= kNegInf) ? 0.0f : __expf(mo - mn);
            const float pw = __expf(score - mn);
            mrun[g] = mn;
            lrun[g] = lrun[g] * cf + pw;
            a0[g] = a0[g] * cf + pw * v0v;
            a1[g] = a1[g] * cf + pw * v1v;
            a2[g] = a2[g] * cf + pw * v2v;
            a3[g] = a3[g] * cf + pw * v3v;
        }
    }

#pragma unroll
    for (int g = 0; g < G_MAX; ++g) {
        if (g >= G) break;
        const float inv = lrun[g] > 0.0f ? 1.0f / lrun[g] : 0.0f;
        float* oh = out + ((size_t) t * n_head + (kvh * G + g)) * kHeadDim;
        if constexpr (KV_MODE == 0) {
            *reinterpret_cast<float4*>(oh + 4 * lane) = make_float4(a0[g] * inv, a1[g] * inv, a2[g] * inv, a3[g] * inv);
        } else {
            oh[0  + lane] = a0[g] * inv;
            oh[32 + lane] = a1[g] * inv;
            oh[64 + lane] = a2[g] * inv;
            oh[96 + lane] = a3[g] * inv;
        }
    }
}

// ---------------------------------------------------------------- Fused SwiGLU + Q8_1
__global__ void __launch_bounds__(256) swiglu_q8_1_kernel(
    const float* __restrict__ gate, const float* __restrict__ up,
    float* __restrict__ out_f32, BlkQ8_1* __restrict__ out_q8_1) {
    const int i = blockIdx.x * 256 + threadIdx.x;
    const float g = gate[i];
    const float v = (g / (1.0f + __expf(-g))) * up[i];
    if (out_f32 != nullptr) out_f32[i] = v;
    q8_1_store_warp(v, out_q8_1 + (i >> 5), threadIdx.x & 31);
}

// ---------------------------------------------------------------- Argmax Rows (1024 threads)
__global__ void __launch_bounds__(1024) argmax_rows_kernel(
    const float* __restrict__ logits, int V, int* __restrict__ out_ids) {
    __shared__ float bv[32];
    __shared__ int bi[32];
    const int row = blockIdx.x;
    const float* x = logits + (size_t) row * V;
    float v = kNegInf;
    int idx = 0;
    for (int i = threadIdx.x; i < V; i += 1024) {
        const float y = x[i];
        if (y > v) {
            v = y;
            idx = i;
        }
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, v, o);
        const int oi = __shfl_xor_sync(0xffffffffu, idx, o);
        if (ov > v || (ov == v && oi < idx)) {
            v = ov;
            idx = oi;
        }
    }
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
    if (lane == 0) {
        bv[w] = v;
        bi[w] = idx;
    }
    __syncthreads();
    if (w == 0) {
        v = bv[lane];
        idx = bi[lane];
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, v, o);
            const int oi = __shfl_xor_sync(0xffffffffu, idx, o);
            if (ov > v || (ov == v && oi < idx)) {
                v = ov;
                idx = oi;
            }
        }
        if (lane == 0) out_ids[row] = idx;
    }
}

// ---------------------------------------------------------------- Fast Warp-Coalesced Dequantize -> FP16 (cuBLAS prefill)
__global__ void __launch_bounds__(128) dequant_q4k_f16_kernel(
    const BlkQ4_K* __restrict__ w, int64_t n_blocks, __half* __restrict__ dst) {
    const int64_t b = (int64_t) blockIdx.x * 4 + (threadIdx.x >> 5);
    if (b >= n_blocks) return;
    const int l = threadIdx.x & 31;
    const BlkQ4_K* q = w + b;
    const float d = __low2float(q->dm), dmin = __high2float(q->dm);
    uint8_t sc[8], mn[8];
#pragma unroll
    for (int is = 0; is < 4; ++is) {
        sc[is] = q->scales[is] & 63;
        mn[is] = q->scales[is + 4] & 63;
    }
#pragma unroll
    for (int is = 4; is < 8; ++is) {
        sc[is] = (q->scales[is + 4] & 0xF) | ((q->scales[is - 4] >> 6) << 4);
        mn[is] = (q->scales[is + 4] >> 4) | ((q->scales[is] >> 6) << 4);
    }
    __half* out = dst + b * 256;
#pragma unroll
    for (int p = 0; p < 4; ++p) {
        const uint8_t v = q->qs[32 * p + l];
        out[64 * p + l]      = __float2half(d * (float) sc[2 * p]     * (float) (v & 0xF) - dmin * (float) mn[2 * p]);
        out[64 * p + 32 + l] = __float2half(d * (float) sc[2 * p + 1] * (float) (v >> 4)  - dmin * (float) mn[2 * p + 1]);
    }
}

__global__ void __launch_bounds__(128) dequant_q5k_f16_kernel(
    const BlkQ5_K* __restrict__ w, int64_t n_blocks, __half* __restrict__ dst) {
    const int64_t b = (int64_t) blockIdx.x * 4 + (threadIdx.x >> 5);
    if (b >= n_blocks) return;
    const int l = threadIdx.x & 31;
    const BlkQ5_K* q = w + b;
    const float d = __low2float(q->dm), dmin = __high2float(q->dm);
    uint8_t sc[8], mn[8];
#pragma unroll
    for (int is = 0; is < 4; ++is) {
        sc[is] = q->scales[is] & 63;
        mn[is] = q->scales[is + 4] & 63;
    }
#pragma unroll
    for (int is = 4; is < 8; ++is) {
        sc[is] = (q->scales[is + 4] & 0xF) | ((q->scales[is - 4] >> 6) << 4);
        mn[is] = (q->scales[is + 4] >> 4) | ((q->scales[is] >> 6) << 4);
    }
    const uint8_t hb = q->qh[l];
    __half* out = dst + b * 256;
#pragma unroll
    for (int p = 0; p < 4; ++p) {
        const uint8_t v = q->qs[32 * p + l];
        const int v0 = (v & 0xF) | (((hb >> (2 * p)) & 1) << 4);
        const int v1 = (v >> 4)  | (((hb >> (2 * p + 1)) & 1) << 4);
        out[64 * p + l]      = __float2half(d * (float) sc[2 * p]     * (float) v0 - dmin * (float) mn[2 * p]);
        out[64 * p + 32 + l] = __float2half(d * (float) sc[2 * p + 1] * (float) v1 - dmin * (float) mn[2 * p + 1]);
    }
}

__global__ void __launch_bounds__(128) dequant_q6k_f16_kernel(
    const BlkQ6_K* __restrict__ w, int64_t n_blocks, __half* __restrict__ dst) {
    const int64_t b = (int64_t) blockIdx.x * 4 + (threadIdx.x >> 5);
    if (b >= n_blocks) return;
    const int l = threadIdx.x & 31;
    const int is = l >> 4;
    const BlkQ6_K* q = w + b;
    const float d = __half2float(q->d);
    __half* out = dst + b * 256;
#pragma unroll
    for (int h = 0; h < 2; ++h) {
        const uint8_t* ql = q->ql + 64 * h;
        const uint8_t* qh = q->qh + 32 * h;
        const int8_t* sc = q->scales + 8 * h;
        const uint8_t ql0 = ql[l], ql1 = ql[l + 32], qh0 = qh[l];
        const int q0 = ((ql0 & 0xF) | (((qh0 >> 0) & 3) << 4)) - 32;
        const int q1 = ((ql1 & 0xF) | (((qh0 >> 2) & 3) << 4)) - 32;
        const int q2 = ((ql0 >> 4)  | (((qh0 >> 4) & 3) << 4)) - 32;
        const int q3 = ((ql1 >> 4)  | (((qh0 >> 6) & 3) << 4)) - 32;
        out[128 * h + 0  + l] = __float2half(d * (float) sc[is + 0] * (float) q0);
        out[128 * h + 32 + l] = __float2half(d * (float) sc[is + 2] * (float) q1);
        out[128 * h + 64 + l] = __float2half(d * (float) sc[is + 4] * (float) q2);
        out[128 * h + 96 + l] = __float2half(d * (float) sc[is + 6] * (float) q3);
    }
}

__global__ void __launch_bounds__(128) dequant_q8_0_f16_kernel(
    const BlkQ8_0* __restrict__ w, int64_t n_blocks, __half* __restrict__ dst) {
    const int64_t b = (int64_t) blockIdx.x * 4 + (threadIdx.x >> 5);
    if (b >= n_blocks) return;
    const int l = threadIdx.x & 31;
    const BlkQ8_0* q = w + b;
    dst[b * 32 + l] = __float2half(__half2float(q->d) * (float) q->qs[l]);
}

__global__ void __launch_bounds__(256) dequant_to_f16_kernel(
    const uint8_t* __restrict__ w, int type, int n_in, int n_out, __half* __restrict__ dst) {
    const int row = blockIdx.y;
    if (row >= n_out) return;
    const int col = blockIdx.x * 256 + threadIdx.x;
    if (col >= n_in) return;
    dst[(size_t) row * n_in + col] = __float2half(dequant_elem(w, type, n_in, row, col));
}

__global__ void f32_to_f16_kernel(const float* __restrict__ src, __half* __restrict__ dst, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = __float2half(src[i]);
}

__device__ __forceinline__ uint16_t f32_to_bf16_rn(float f) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800 && !defined(MAYA_USE_HIP)
    const __nv_bfloat16 b = __float2bfloat16(f);
    return *reinterpret_cast<const uint16_t*>(&b);
#else
    uint32_t u = __float_as_uint(f);
    if ((u & 0x7f800000u) == 0x7f800000u && (u & 0x007fffffu) != 0u) return (uint16_t) ((u >> 16) | 0x0040u);
    u += 0x7fffu + ((u >> 16) & 1u);
    return (uint16_t) (u >> 16);
#endif
}

__global__ void f32_to_bf16_kernel(const float* __restrict__ src, uint16_t* __restrict__ dst, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = f32_to_bf16_rn(src[i]);
}

__global__ void f16_to_f32_kernel(const __half* __restrict__ src, float* __restrict__ dst, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = __half2float(src[i]);
}

__global__ void tap_copy_rows_kernel(const float* __restrict__ h, int E, float* __restrict__ tap_stage,
                                     int tap_ring, int tap_K, int tap_k, int pos0) {
    const int t = blockIdx.x;
    const int p = pos0 + t;
    const float* src = h + (size_t) t * E;
    float* dst = tap_stage + ((size_t) (p % tap_ring) * tap_K + tap_k) * E;
    for (int e = threadIdx.x; e < E; e += blockDim.x) dst[e] = src[e];
}

__global__ void swiglu_f32_kernel(const float* __restrict__ gate, const float* __restrict__ up,
                                  float* __restrict__ out, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        const float g = gate[i];
        out[i] = (g / (1.0f + __expf(-g))) * up[i];
    }
}

__global__ void swiglu_f16_kernel(const float* __restrict__ gate, const float* __restrict__ up,
                                  __half* __restrict__ out_f16, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        const float g = gate[i];
        out_f16[i] = __float2half((g / (1.0f + __expf(-g))) * up[i]);
    }
}

__global__ void swiglu_bf16_kernel(const float* __restrict__ gate, const float* __restrict__ up,
                                   uint16_t* __restrict__ out_bf16, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        const float g = gate[i];
        out_bf16[i] = f32_to_bf16_rn((g / (1.0f + __expf(-g))) * up[i]);
    }
}

__global__ void resid_add_kernel(float* __restrict__ h, const float* __restrict__ add, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) h[i] += add[i];
}

__global__ void __launch_bounds__(256) rms_norm_f32_kernel(
    const float* __restrict__ h, const float* __restrict__ w, float eps, int E, float* __restrict__ out) {
    __shared__ float red[8];
    const int b = blockIdx.x;
    const float* hr = h + (size_t) b * E;
    float* xr = out + (size_t) b * E;
    float ss = 0.0f;
    for (int e = threadIdx.x; e < E; e += blockDim.x) {
        const float v = hr[e];
        ss += v * v;
    }
    const float inv = rsqrtf(block_sum_256(ss, red) / (float) E + eps);
    for (int e = threadIdx.x; e < E; e += blockDim.x) xr[e] = hr[e] * inv * w[e];
}

__global__ void __launch_bounds__(256) resid_rms_f16_kernel(
    float* __restrict__ h, const float* __restrict__ add, const float* __restrict__ w,
    float eps, int E, __half* __restrict__ out_f16) {
    __shared__ float red[8];
    const int b = blockIdx.x;
    float* hr = h + (size_t) b * E;
    const float* ar = add != nullptr ? add + (size_t) b * E : nullptr;
    __half* xr = out_f16 + (size_t) b * E;
    float ss = 0.0f;
    for (int e = threadIdx.x; e < E; e += blockDim.x) {
        float v = hr[e];
        if (ar != nullptr) {
            v += ar[e];
            hr[e] = v;
        }
        ss += v * v;
    }
    const float inv = rsqrtf(block_sum_256(ss, red) / (float) E + eps);
    for (int e = threadIdx.x; e < E; e += blockDim.x) xr[e] = __float2half(hr[e] * inv * w[e]);
}

__global__ void __launch_bounds__(256) resid_rms_bf16_kernel(
    float* __restrict__ h, const float* __restrict__ add, const float* __restrict__ w,
    float eps, int E, uint16_t* __restrict__ out_bf16) {
    __shared__ float red[8];
    const int b = blockIdx.x;
    float* hr = h + (size_t) b * E;
    const float* ar = add != nullptr ? add + (size_t) b * E : nullptr;
    uint16_t* xr = out_bf16 + (size_t) b * E;
    float ss = 0.0f;
    for (int e = threadIdx.x; e < E; e += blockDim.x) {
        float v = hr[e];
        if (ar != nullptr) {
            v += ar[e];
            hr[e] = v;
        }
        ss += v * v;
    }
    const float inv = rsqrtf(block_sum_256(ss, red) / (float) E + eps);
    for (int e = threadIdx.x; e < E; e += blockDim.x) xr[e] = f32_to_bf16_rn(hr[e] * inv * w[e]);
}

}  // namespace

void launch_embed_lookup(const void* table, int type, int n_vocab, const int* tok_ids, const StepDyn* dyn,
                         int B, int E, float* out, cudaStream_t s) {
    embed_lookup_kernel<<<B, 256, 0, s>>>((const uint8_t*) table, type, n_vocab, tok_ids, dyn, E, out);
}

void launch_resid_rms_q8_1(float* h, const float* add, const float* norm_w, float eps, int B, int E,
                           float* x_out, void* xq_out,
                           float* tap_stage, int tap_ring, int tap_K, int tap_k,
                           int pos0, const StepDyn* dyn, cudaStream_t s) {
    resid_rms_q8_1_kernel<<<B, 1024, 0, s>>>(h, add, norm_w, eps, E, x_out, (BlkQ8_1*) xq_out,
                                             tap_stage, tap_ring, tap_K, tap_k, pos0, dyn);
}

void launch_interloop_norm_q8_1(float* h, const float* add, const float* loop_norm_w, const float* next_attn_norm_w,
                                float eps, int B, int E, float* x_out, void* xq_out,
                                float* tap_stage, int tap_ring, int tap_K, int tap_k,
                                int pos0, const StepDyn* dyn, cudaStream_t s) {
    interloop_norm_q8_1_kernel<<<B, 1024, 0, s>>>(h, add, loop_norm_w, next_attn_norm_w, eps, E,
                                                  x_out, (BlkQ8_1*) xq_out,
                                                  tap_stage, tap_ring, tap_K, tap_k, pos0, dyn);
}

void launch_rope_norm_kv_store(float* Q, float* K, const float* V,
                               void* kv_k, void* kv_v, KvMode kv_mode,
                               int B, int n_head, int n_kv, float rope_theta,
                               int pos0, const StepDyn* dyn, cudaStream_t s) {
    const float neg_2_log2_theta_over_d = -2.0f * std::log2(rope_theta) / (float) kHeadDim;
    dim3 grid(n_kv, B);
    if (kv_mode == KvMode::F16) {
        rope_norm_kv_store_kernel<0><<<grid, kHeadDim / 2, 0, s>>>(Q, K, V, kv_k, kv_v, n_head, n_kv, neg_2_log2_theta_over_d, pos0, dyn);
    } else {
        rope_norm_kv_store_kernel<1><<<grid, kHeadDim / 2, 0, s>>>(Q, K, V, kv_k, kv_v, n_head, n_kv, neg_2_log2_theta_over_d, pos0, dyn);
    }
}

void launch_gqa_decode_split(const float* Q, const void* kv_k, const void* kv_v, KvMode kv_mode,
                             int B, int n_head, int n_kv, float scale,
                             int pos0, int splits, int per_split, const StepDyn* dyn,
                             float* part, cudaStream_t s) {
    const int grid_splits = dyn != nullptr ? kMaxSplits : splits;
    const int G = n_head / n_kv;
    if (B == 1) {
        dim3 grid(n_kv, (grid_splits + 3) / 4);
        if (kv_mode == KvMode::F16) {
            if (G <= 6) gqa_decode_b1_kernel<0, 6><<<grid, 128, 0, s>>>(Q, kv_k, kv_v, n_head, n_kv, scale, pos0, splits, per_split, dyn, part);
            else        gqa_decode_b1_kernel<0, 8><<<grid, 128, 0, s>>>(Q, kv_k, kv_v, n_head, n_kv, scale, pos0, splits, per_split, dyn, part);
        } else {
            if (G <= 6) gqa_decode_b1_kernel<1, 6><<<grid, 128, 0, s>>>(Q, kv_k, kv_v, n_head, n_kv, scale, pos0, splits, per_split, dyn, part);
            else        gqa_decode_b1_kernel<1, 8><<<grid, 128, 0, s>>>(Q, kv_k, kv_v, n_head, n_kv, scale, pos0, splits, per_split, dyn, part);
        }
    } else {
        const int b_tiles = (B + 3) / 4;
        dim3 grid(n_kv, grid_splits, b_tiles);
        if (kv_mode == KvMode::F16) {
            if (G <= 6) gqa_decode_bn_kernel<0, 6><<<grid, 128, 0, s>>>(Q, kv_k, kv_v, B, n_head, n_kv, scale, pos0, splits, per_split, dyn, part);
            else        gqa_decode_bn_kernel<0, 8><<<grid, 128, 0, s>>>(Q, kv_k, kv_v, B, n_head, n_kv, scale, pos0, splits, per_split, dyn, part);
        } else {
            if (G <= 6) gqa_decode_bn_kernel<1, 6><<<grid, 128, 0, s>>>(Q, kv_k, kv_v, B, n_head, n_kv, scale, pos0, splits, per_split, dyn, part);
            else        gqa_decode_bn_kernel<1, 8><<<grid, 128, 0, s>>>(Q, kv_k, kv_v, B, n_head, n_kv, scale, pos0, splits, per_split, dyn, part);
        }
    }
}

void launch_gqa_decode_merge_q8_1(const float* part, int B, int n_head,
                                  int splits, const StepDyn* dyn,
                                  float* out_f32, void* out_q8_1, cudaStream_t s) {
    gqa_decode_merge_q8_1_kernel<<<dim3(n_head, B), kHeadDim, 0, s>>>(
        part, B, n_head, splits, dyn, out_f32, (BlkQ8_1*) out_q8_1);
}

void launch_gqa_decode_direct_q8_1(const float* Q, const void* kv_k, const void* kv_v, KvMode kv_mode,
                                   int B, int n_head, int n_kv, float scale, int pos0, const StepDyn* dyn,
                                   float* out_f32, void* out_q8_1, cudaStream_t s) {
    dim3 grid(n_head, B);
    if (kv_mode == KvMode::F16) {
        gqa_decode_direct_q8_1_kernel<0><<<grid, 256, 0, s>>>(
            Q, kv_k, kv_v, B, n_head, n_kv, scale, pos0, dyn, out_f32, (BlkQ8_1*) out_q8_1);
    } else {
        gqa_decode_direct_q8_1_kernel<1><<<grid, 256, 0, s>>>(
            Q, kv_k, kv_v, B, n_head, n_kv, scale, pos0, dyn, out_f32, (BlkQ8_1*) out_q8_1);
    }
}

void launch_swiglu_q8_1(const float* gate, const float* up, int B, int n_ff,
                        float* out_f32, void* out_q8_1, cudaStream_t s) {
    swiglu_q8_1_kernel<<<(B * n_ff) / 256, 256, 0, s>>>(gate, up, out_f32, (BlkQ8_1*) out_q8_1);
}

void launch_gqa_prefill_attn(const float* Q, const void* kv_k, const void* kv_v, KvMode kv_mode,
                             int T, int pos0, int n_head, int n_kv, float scale,
                             float* out_f32, cudaStream_t s) {
    const int G = n_head / n_kv;
    dim3 grid(n_kv, (T + 3) / 4);
    if (kv_mode == KvMode::F16) {
        if (G <= 6) gqa_prefill_attn_kernel<0, 6><<<grid, 128, 0, s>>>(Q, kv_k, kv_v, T, pos0, n_head, n_kv, scale, out_f32);
        else        gqa_prefill_attn_kernel<0, 8><<<grid, 128, 0, s>>>(Q, kv_k, kv_v, T, pos0, n_head, n_kv, scale, out_f32);
    } else {
        if (G <= 6) gqa_prefill_attn_kernel<1, 6><<<grid, 128, 0, s>>>(Q, kv_k, kv_v, T, pos0, n_head, n_kv, scale, out_f32);
        else        gqa_prefill_attn_kernel<1, 8><<<grid, 128, 0, s>>>(Q, kv_k, kv_v, T, pos0, n_head, n_kv, scale, out_f32);
    }
}

void launch_argmax_rows(const float* logits, int B, int V, int* out_ids, cudaStream_t s) {
    argmax_rows_kernel<<<B, 1024, 0, s>>>(logits, V, out_ids);
}

bool launch_dequant_to_f16(const void* w, int type, int n_in, int n_out, __half* dst, cudaStream_t s) {
    const int64_t total = (int64_t) n_in * (int64_t) n_out;
    if (type == 12 && (n_in % 256) == 0) {
        const int64_t nb = total / 256;
        dequant_q4k_f16_kernel<<<(int) ((nb + 3) / 4), 128, 0, s>>>((const BlkQ4_K*) w, nb, dst);
        return true;
    }
    if (type == 13 && (n_in % 256) == 0) {
        const int64_t nb = total / 256;
        dequant_q5k_f16_kernel<<<(int) ((nb + 3) / 4), 128, 0, s>>>((const BlkQ5_K*) w, nb, dst);
        return true;
    }
    if (type == 14 && (n_in % 256) == 0) {
        const int64_t nb = total / 256;
        dequant_q6k_f16_kernel<<<(int) ((nb + 3) / 4), 128, 0, s>>>((const BlkQ6_K*) w, nb, dst);
        return true;
    }
    if (type == 8 && (n_in % 32) == 0) {
        const int64_t nb = total / 32;
        dequant_q8_0_f16_kernel<<<(int) ((nb + 3) / 4), 128, 0, s>>>((const BlkQ8_0*) w, nb, dst);
        return true;
    }
    if (type != 0 && type != 1 && type != 30 && type != 8 && type != 12 && type != 13 && type != 14) return false;
    dim3 grid((n_in + 255) / 256, n_out);
    dequant_to_f16_kernel<<<grid, 256, 0, s>>>((const uint8_t*) w, type, n_in, n_out, dst);
    return true;
}

void launch_f32_to_f16(const float* src, __half* dst, int64_t n, cudaStream_t s) {
    f32_to_f16_kernel<<<(int) ((n + 255) / 256), 256, 0, s>>>(src, dst, n);
}

void launch_f32_to_bf16(const float* src, uint16_t* dst, int64_t n, cudaStream_t s) {
    f32_to_bf16_kernel<<<(int) ((n + 255) / 256), 256, 0, s>>>(src, dst, n);
}

void launch_f16_to_f32(const __half* src, float* dst, int64_t n, cudaStream_t s) {
    f16_to_f32_kernel<<<(int) ((n + 255) / 256), 256, 0, s>>>(src, dst, n);
}

void launch_tap_copy_rows(const float* h, int T, int E, float* tap_stage, int tap_ring, int tap_K, int tap_k,
                          int pos0, cudaStream_t s) {
    tap_copy_rows_kernel<<<T, 256, 0, s>>>(h, E, tap_stage, tap_ring, tap_K, tap_k, pos0);
}

void launch_swiglu_f32(const float* gate, const float* up, float* out, int64_t n, cudaStream_t s) {
    swiglu_f32_kernel<<<(int) ((n + 255) / 256), 256, 0, s>>>(gate, up, out, n);
}

void launch_swiglu_f16(const float* gate, const float* up, __half* out_f16, int64_t n, cudaStream_t s) {
    swiglu_f16_kernel<<<(int) ((n + 255) / 256), 256, 0, s>>>(gate, up, out_f16, n);
}

void launch_swiglu_bf16(const float* gate, const float* up, uint16_t* out_bf16, int64_t n, cudaStream_t s) {
    swiglu_bf16_kernel<<<(int) ((n + 255) / 256), 256, 0, s>>>(gate, up, out_bf16, n);
}

void launch_resid_add(float* h, const float* add, int64_t n, cudaStream_t s) {
    resid_add_kernel<<<(int) ((n + 255) / 256), 256, 0, s>>>(h, add, n);
}

void launch_rms_norm_f32(const float* h, const float* w, float eps, int B, int E, float* out, cudaStream_t s) {
    rms_norm_f32_kernel<<<B, 256, 0, s>>>(h, w, eps, E, out);
}

void launch_resid_rms_f16(float* h, const float* add, const float* w, float eps, int B, int E,
                          __half* out_f16, cudaStream_t s) {
    resid_rms_f16_kernel<<<B, 256, 0, s>>>(h, add, w, eps, E, out_f16);
}

void launch_resid_rms_bf16(float* h, const float* add, const float* w, float eps, int B, int E,
                           uint16_t* out_bf16, cudaStream_t s) {
    resid_rms_bf16_kernel<<<B, 256, 0, s>>>(h, add, w, eps, E, out_bf16);
}

}  // namespace maya::nb43
