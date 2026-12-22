#pragma once
#include <mma.h>
// engine/src/glimmer/glimmer_kernels.cuh - CUDA kernels for Muse-Glimmer 1.5 GGUF + DFlash-2

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace strata::glimmer::kernels {

__global__ void k_rmsnorm(const float* __restrict__ x, const float* __restrict__ w,
                          float* __restrict__ y, int n_embd, float eps) {
    const int row = blockIdx.x;
    const float* xr = x + static_cast<size_t>(row) * n_embd;
    float* yr = y + static_cast<size_t>(row) * n_embd;

    float sum = 0.0f;
    for (int i = threadIdx.x; i < n_embd; i += blockDim.x) {
        const float v = xr[i];
        sum += v * v;
    }
    __shared__ float warp_sum[32];
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    for (int d = 16; d > 0; d >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, d);
    if (lane == 0) warp_sum[warp] = sum;
    __syncthreads();
    if (warp == 0) {
        const int nw = (blockDim.x + 31) >> 5;
        float tot = (lane < nw) ? warp_sum[lane] : 0.0f;
        for (int d = 16; d > 0; d >>= 1) tot += __shfl_xor_sync(0xffffffffu, tot, d);
        if (lane == 0) warp_sum[0] = rsqrtf(tot / static_cast<float>(n_embd) + eps);
    }
    __syncthreads();
    const float inv = warp_sum[0];
    for (int i = threadIdx.x; i < n_embd; i += blockDim.x) {
        yr[i] = xr[i] * inv * w[i];
    }
}

// Four consecutive elements as fp16 in the order 0, 2, 1, 3 (the tile kernels' k order).
__device__ __forceinline__ void store_f16_perm(__half* dst, const float4& v) {
    const __half2 o[2] = {__floats2half2_rn(v.x, v.z), __floats2half2_rn(v.y, v.w)};
    *reinterpret_cast<int2*>(dst) = *reinterpret_cast<const int2*>(o);
}

__global__ void k_residual_rmsnorm(float* __restrict__ res, const float* __restrict__ branch,
                                   const float* __restrict__ post_w, const float* __restrict__ next_w,
                                   float* __restrict__ out_norm, int n_embd, float eps, __half* __restrict__ out_f16 = nullptr) {
    // out_f16: the output once more as fp16 in the tile kernels' k order (v70::to_f16_perm).
    // Optimized: float4 loads, register-cached branch/residual values (no re-reads),
    // two block reductions (1024 threads). Numerics mirror the scalar version's op order.
    const int row = blockIdx.x;
    float*       rr  = res + static_cast<size_t>(row) * n_embd;
    const float* br  = branch + static_cast<size_t>(row) * n_embd;
    float*       yr  = out_norm + static_cast<size_t>(row) * n_embd;
    const int tid = threadIdx.x;
    const int n4 = n_embd >> 2;
    const float4* br4 = (const float4*) br;
    float4* rr4 = (float4*) rr;
    const float4* pw4 = (const float4*) post_w;
    const float4* nw4 = (const float4*) next_w;
    __shared__ float sred[32];
    __shared__ float sscale;

    float4 b0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 b1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float tmp = 0.0f;
    if (tid < n4) { b0 = br4[tid]; tmp += b0.x*b0.x + b0.y*b0.y + b0.z*b0.z + b0.w*b0.w; }
    if (tid + 1024 < n4) { b1 = br4[tid + 1024]; tmp += b1.x*b1.x + b1.y*b1.y + b1.z*b1.z + b1.w*b1.w; }

    for (int d = 16; d > 0; d >>= 1) tmp += __shfl_xor_sync(0xffffffffu, tmp, d);
    if ((tid & 31) == 0) sred[tid >> 5] = tmp;
    __syncthreads();
    if (tid < 32) {
        float v = sred[tid];
        for (int d = 16; d > 0; d >>= 1) v += __shfl_xor_sync(0xffffffffu, v, d);
        if (tid == 0) sscale = rsqrtf(v / static_cast<float>(n_embd) + eps);
    }
    __syncthreads();
    const float binv = sscale;

    float4 u0, u1;
    float rsum = 0.0f;
    {
        const float4 r0 = (tid < n4) ? rr4[tid] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        const float4 p0 = (tid < n4) ? pw4[tid] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        u0 = make_float4(r0.x + b0.x*binv*p0.x, r0.y + b0.y*binv*p0.y,
                         r0.z + b0.z*binv*p0.z, r0.w + b0.w*binv*p0.w);
        if (tid < n4) rr4[tid] = u0;
        rsum += u0.x*u0.x + u0.y*u0.y + u0.z*u0.z + u0.w*u0.w;
    }
    {
        const int i1 = tid + 1024;
        const float4 r1 = (i1 < n4) ? rr4[i1] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        const float4 p1 = (i1 < n4) ? pw4[i1] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        u1 = make_float4(r1.x + b1.x*binv*p1.x, r1.y + b1.y*binv*p1.y,
                         r1.z + b1.z*binv*p1.z, r1.w + b1.w*binv*p1.w);
        if (i1 < n4) rr4[i1] = u1;
        rsum += u1.x*u1.x + u1.y*u1.y + u1.z*u1.z + u1.w*u1.w;
    }

    for (int d = 16; d > 0; d >>= 1) rsum += __shfl_xor_sync(0xffffffffu, rsum, d);
    if ((tid & 31) == 0) sred[tid >> 5] = rsum;
    __syncthreads();
    if (tid < 32) {
        float v = sred[tid];
        for (int d = 16; d > 0; d >>= 1) v += __shfl_xor_sync(0xffffffffu, v, d);
        if (tid == 0) sscale = rsqrtf(v / static_cast<float>(n_embd) + eps);
    }
    __syncthreads();
    const float rinv = sscale;

    float4* yr4 = (float4*) yr;
    if (tid < n4) {
        const float4 nw0 = nw4[tid];
        const float4 y0 = make_float4(u0.x*rinv*nw0.x, u0.y*rinv*nw0.y, u0.z*rinv*nw0.z, u0.w*rinv*nw0.w);
        yr4[tid] = y0;
        if (out_f16) store_f16_perm(out_f16 + static_cast<size_t>(row) * n_embd + tid * 4, y0);
    }
    if (tid + 1024 < n4) {
        const int i1 = tid + 1024;
        const float4 nw1 = nw4[i1];
        const float4 y1 = make_float4(u1.x*rinv*nw1.x, u1.y*rinv*nw1.y, u1.z*rinv*nw1.z, u1.w*rinv*nw1.w);
        yr4[i1] = y1;
        if (out_f16) store_f16_perm(out_f16 + static_cast<size_t>(row) * n_embd + i1 * 4, y1);
    }
}

__global__ void k_set_int(int* dst, int val) { *dst = val; }

// Per-head RMSNorm on Q and K + interleaved (NORM) RoPE on sliding layers, plus append K/V to FP16 cache.
// Grid: (n_head + n_kv, T), Block: 64 threads (each thread handles 2 elements: pair (2*tid, 2*tid+1) for head_dim=128)
// Sliding-window K/V caches are rings of (window + kSwaRingSlack) rows, not of the window itself: a pass of T
// rows (a prompt chunk, a draft or verify block) writes its T keys before attending, and in a ring of exactly the
// window those writes replaced the oldest keys that the pass's own first rows still need. T <= kSwaRingSlack.
constexpr int kSwaRingSlack = 2048;
__host__ __device__ __forceinline__ int swa_ring(int sw_win) { return sw_win + kSwaRingSlack; }
__host__ __device__ __forceinline__ int swa_slot(int t, int sw_win) { return sw_win > 0 ? t % swa_ring(sw_win) : t; }

__global__ void k_qk_norm_rope_kv(float* __restrict__ q, const float* __restrict__ k, const float* __restrict__ v,
                                  const float* __restrict__ q_norm, const float* __restrict__ k_norm,
                                  __half* __restrict__ cache_k, __half* __restrict__ cache_v,
                                  const int* __restrict__ d_pos, int max_seq, int n_head, int n_kv, int head_dim,
                                  float eps, float rope_base, bool use_rope, int sw_win,
                                  bool interleaved_rope = true, const int* __restrict__ row_depth = nullptr) {
    const int pos0 = *d_pos;
    const int h = blockIdx.x;
    const int row = blockIdx.y;
    const int tid = threadIdx.x; // 0..63 for head_dim=128
    const bool is_q = (q != nullptr && h < n_head);
    const int kv_h = (q != nullptr) ? (h - n_head) : h;
    const int half_d = head_dim >> 1;
    const int i0 = interleaved_rope ? (2 * tid) : tid;
    const int i1 = interleaved_rope ? (2 * tid + 1) : (tid + half_d);

    float x0, x1;
    if (is_q) {
        float* qr = q + (static_cast<size_t>(row) * n_head + h) * head_dim;
        x0 = qr[i0];
        x1 = qr[i1];
    } else {
        const float* kr = k + (static_cast<size_t>(row) * n_kv + kv_h) * head_dim;
        x0 = kr[i0];
        x1 = kr[i1];
    }

    float sq = x0 * x0 + x1 * x1;
    __shared__ float warp_sq[2];
    const int lane = tid & 31;
    const int warp = tid >> 5;
    for (int d = 16; d > 0; d >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, d);
    if (lane == 0) warp_sq[warp] = sq;
    __syncthreads();
    if (tid == 0) warp_sq[0] = rsqrtf((warp_sq[0] + warp_sq[1]) / static_cast<float>(head_dim) + eps);
    __syncthreads();
    const float inv = warp_sq[0];

    const float* nw = is_q ? q_norm : k_norm;
    x0 = x0 * inv * nw[i0];
    x1 = x1 * inv * nw[i1];

    if (use_rope) {
        const float pos = static_cast<float>(pos0 + (row_depth ? row_depth[row] : row));   // a draft tree: rows of one depth share a position
        const float freq = 1.0f / powf(rope_base, static_cast<float>(2 * tid) / static_cast<float>(head_dim));
        const float angle = pos * freq;
        float sn, cs;
        sincosf(angle, &sn, &cs);
        const float rx0 = x0 * cs - x1 * sn;
        const float rx1 = x0 * sn + x1 * cs;
        x0 = rx0;
        x1 = rx1;
    }

    if (is_q) {
        float* qr = q + (static_cast<size_t>(row) * n_head + h) * head_dim;
        qr[i0] = x0;
        qr[i1] = x1;
    } else {
        const int abs_pos = pos0 + row;
        const int slot = swa_slot(abs_pos, sw_win);
        const size_t dst_off = (static_cast<size_t>(slot) * n_kv + kv_h) * head_dim;
        cache_k[dst_off + i0] = __float2half_rn(x0);
        cache_k[dst_off + i1] = __float2half_rn(x1);
        const float* vr = v + (static_cast<size_t>(row) * n_kv + kv_h) * head_dim;
        cache_v[dst_off + i0] = __float2half_rn(vr[i0]);
        cache_v[dst_off + i1] = __float2half_rn(vr[i1]);
    }
}

// Causal (or non-causal) GQA attention: 1 warp (32 threads) per (head, row), 4 dims per thread (head_dim=128)
// Grid: (n_head, T), Block: 32
__global__ void k_gqa_attention(const float* __restrict__ q,
                                const __half* __restrict__ cache_k, const __half* __restrict__ cache_v,
                                float* __restrict__ out,
                                const int* __restrict__ d_pos, int n_head, int n_kv, int head_dim,
                                int sw_win, bool causal, float scale) {
    const int pos0 = *d_pos;
    const int h = blockIdx.x;
    const int row = blockIdx.y;
    const int lane = threadIdx.x; // 0..31
    const int kv_h = h / (n_head / n_kv);

    const float* qr = q + (static_cast<size_t>(row) * n_head + h) * head_dim;
    const float q0 = qr[lane];
    const float q1 = qr[lane + 32];
    const float q2 = qr[lane + 64];
    const float q3 = qr[lane + 96];

    const int q_pos = pos0 + row;
    const int k_end = causal ? (q_pos + 1) : pos0; // for non-causal draft, pos0 holds total ctx+block len
    const int k_beg = (sw_win > 0 && k_end > sw_win) ? (k_end - sw_win) : 0;

    float m_max = -1e30f;
    float l_sum = 0.0f;
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;

    for (int t = k_beg; t < k_end; ++t) {
        const int slot = swa_slot(t, sw_win);
        const size_t kv_off = (static_cast<size_t>(slot) * n_kv + kv_h) * head_dim;
        const float k0 = __half2float(cache_k[kv_off + lane]);
        const float k1 = __half2float(cache_k[kv_off + lane + 32]);
        const float k2 = __half2float(cache_k[kv_off + lane + 64]);
        const float k3 = __half2float(cache_k[kv_off + lane + 96]);

        float dot = q0 * k0 + q1 * k1 + q2 * k2 + q3 * k3;
        for (int d = 16; d > 0; d >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, d);
        const float s = dot * scale;

        const float m_new = fmaxf(m_max, s);
        const float alpha = expf(m_max - m_new);
        const float p = expf(s - m_new);
        l_sum = l_sum * alpha + p;
        m_max = m_new;

        const float v0 = __half2float(cache_v[kv_off + lane]);
        const float v1 = __half2float(cache_v[kv_off + lane + 32]);
        const float v2 = __half2float(cache_v[kv_off + lane + 64]);
        const float v3 = __half2float(cache_v[kv_off + lane + 96]);

        o0 = o0 * alpha + p * v0;
        o1 = o1 * alpha + p * v1;
        o2 = o2 * alpha + p * v2;
        o3 = o3 * alpha + p * v3;
    }

    const float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    float* orow = out + (static_cast<size_t>(row) * n_head + h) * head_dim;
    orow[lane]      = o0 * inv_l;
    orow[lane + 32] = o1 * inv_l;
    orow[lane + 64] = o2 * inv_l;
    orow[lane + 96] = o3 * inv_l;
}

// GQA-tiled causal FlashAttention prefill for head_dim=128, n_head=32, n_kv=2 (group=16).
// Grid: ((T + 3) / 4, 2 * n_kv), Block: 256 (8 warps).
// Stages 32 KV tokens into shared memory once and reuses across 4 rows x 8 heads = 32 Q vectors.
__global__ void __launch_bounds__(256) k_gqa_flash_prefill(
    const float* __restrict__ q,
    const __half* __restrict__ cache_k, const __half* __restrict__ cache_v,
    float* __restrict__ out,
    const int* __restrict__ d_pos, int T, int n_head, int n_kv, int head_dim,
    int sw_win, float scale) {
    const int pos0 = *d_pos;
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const int row_base = static_cast<int>(blockIdx.x) * 4;
    const int kv_half = static_cast<int>(blockIdx.y);
    const int kv_h = kv_half >> 1;
    const int h_half = (kv_half & 1) * 8;
    const int group = n_head / n_kv; // 16
    const int h_base = kv_h * group + h_half;

    const int row = row_base + (warp >> 1);
    const int h_sub = (warp & 1) * 4;
    const bool row_ok = (row < T);

    float q0[4], q1[4], q2[4], q3[4];
    float o0[4] = {0.f, 0.f, 0.f, 0.f};
    float o1[4] = {0.f, 0.f, 0.f, 0.f};
    float o2[4] = {0.f, 0.f, 0.f, 0.f};
    float o3[4] = {0.f, 0.f, 0.f, 0.f};
    float m_max[4] = {-1e30f, -1e30f, -1e30f, -1e30f};
    float l_sum[4] = {0.f, 0.f, 0.f, 0.f};

    if (row_ok) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float* qr = q + (static_cast<size_t>(row) * n_head + (h_base + h_sub + j)) * head_dim;
            q0[j] = qr[lane];
            q1[j] = qr[lane + 32];
            q2[j] = qr[lane + 64];
            q3[j] = qr[lane + 96];
        }
    }

    const int q_pos = pos0 + row;
    const int my_k_end = q_pos + 1;
    const int my_k_beg = (sw_win > 0 && my_k_end > sw_win) ? (my_k_end - sw_win) : 0;

    const int tile_k_end = pos0 + min(T - 1, row_base + 3) + 1;
    const int min_q_pos = pos0 + row_base + 1;
    const int tile_k_beg = (sw_win > 0 && min_q_pos > sw_win) ? (min_q_pos - sw_win) : 0;

    __shared__ __half s_k[32][128];
    __shared__ __half s_v[32][128];

    for (int kt0 = tile_k_beg; kt0 < tile_k_end; kt0 += 32) {
        const int kt_len = min(32, tile_k_end - kt0);
        for (int idx = tid; idx < kt_len * 32; idx += 256) {
            const int lt = idx >> 5;
            const int lc = idx & 31;
            const int t_abs = kt0 + lt;
            const int slot = swa_slot(t_abs, sw_win);
            const size_t kv_off = (static_cast<size_t>(slot) * n_kv + kv_h) * head_dim + lc * 4;
            *reinterpret_cast<uint2*>(&s_k[lt][lc * 4]) = *reinterpret_cast<const uint2*>(cache_k + kv_off);
            *reinterpret_cast<uint2*>(&s_v[lt][lc * 4]) = *reinterpret_cast<const uint2*>(cache_v + kv_off);
        }
        __syncthreads();

        if (row_ok) {
            for (int lt = 0; lt < kt_len; ++lt) {
                const int t_abs = kt0 + lt;
                if (t_abs < my_k_beg || t_abs >= my_k_end) continue;
                const float k0 = __half2float(s_k[lt][lane]);
                const float k1 = __half2float(s_k[lt][lane + 32]);
                const float k2 = __half2float(s_k[lt][lane + 64]);
                const float k3 = __half2float(s_k[lt][lane + 96]);
                const float v0 = __half2float(s_v[lt][lane]);
                const float v1 = __half2float(s_v[lt][lane + 32]);
                const float v2 = __half2float(s_v[lt][lane + 64]);
                const float v3 = __half2float(s_v[lt][lane + 96]);

#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float dot = q0[j] * k0 + q1[j] * k1 + q2[j] * k2 + q3[j] * k3;
                    for (int d = 16; d > 0; d >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, d);
                    const float s = dot * scale;
                    const float m_new = fmaxf(m_max[j], s);
                    const float alpha = expf(m_max[j] - m_new);
                    const float p = expf(s - m_new);
                    l_sum[j] = l_sum[j] * alpha + p;
                    m_max[j] = m_new;
                    o0[j] = o0[j] * alpha + p * v0;
                    o1[j] = o1[j] * alpha + p * v1;
                    o2[j] = o2[j] * alpha + p * v2;
                    o3[j] = o3[j] * alpha + p * v3;
                }
            }
        }
        __syncthreads();
    }

    if (row_ok) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float inv_l = (l_sum[j] > 0.0f) ? (1.0f / l_sum[j]) : 0.0f;
            float* out_r = out + (static_cast<size_t>(row) * n_head + (h_base + h_sub + j)) * head_dim;
            out_r[lane]      = o0[j] * inv_l;
            out_r[lane + 32] = o1[j] * inv_l;
            out_r[lane + 64] = o2[j] * inv_l;
            out_r[lane + 96] = o3[j] * inv_l;
        }
    }
}

__device__ __forceinline__ void mma_f16_m16n8k16(
    float d[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};"
        : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1),
          "f"(d[0]), "f"(d[1]), "f"(d[2]), "f"(d[3]));
#else
    d[0] = d[1] = d[2] = d[3] = 0.0f;
#endif
}

__device__ __forceinline__ uint32_t pack_h2(float a, float b) {
    __half2 h2 = __floats2half2_rn(a, b);
    uint32_t u;
    memcpy(&u, &h2, sizeof(u));
    return u;
}

__device__ __forceinline__ uint32_t pack_h2_raw(__half a, __half b) {
    __half2 h2 = __halves2half2(a, b);
    uint32_t u;
    memcpy(&u, &h2, sizeof(u));
    return u;
}

// ---- Q8 KV cache (--kv q8): int8 values with one fp16 scale per 32 elements.
// Cell layout: q[n_kv * head_dim] followed by half scales[n_kv * head_dim / 32].
// 272 bytes/token at n_kv=2, head_dim=128 (vs 512 bytes for FP16).
__host__ __device__ __forceinline__ int kv8_stride(int n_kv, int head_dim) {
    return n_kv * head_dim + (n_kv * head_dim / 32) * 2;
}

__device__ __forceinline__ float lane_sum(float v) {
#pragma unroll
    for (int o = 16; o; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o);
    return __shfl_sync(0xffffffffu, v, 0);
}

// Per-head RMSNorm on Q and K + interleaved/split RoPE on sliding layers, plus append K/V to Q8 cache.
// Grid: ((q ? n_head : 0) + n_kv, T), Block: 64 threads (pair (i0, i1) for head_dim=128).
__global__ void k_qk_norm_rope_kv8(
    float* __restrict__ q, const float* __restrict__ k, const float* __restrict__ v,
    const float* __restrict__ q_norm, const float* __restrict__ k_norm,
    int8_t* __restrict__ cache_k8, int8_t* __restrict__ cache_v8,
    const int* __restrict__ d_pos, int n_head, int n_kv, int head_dim,
    float eps, float rope_base, bool use_rope, int sw_win,
    bool interleaved_rope = true, const int* __restrict__ row_depth = nullptr) {
    const int pos0 = *d_pos;
    const int h = blockIdx.x;
    const int row = blockIdx.y;
    const int tid = threadIdx.x; // 0..63 for head_dim=128
    const bool is_q = (q != nullptr && h < n_head);
    const int kv_h = (q != nullptr) ? (h - n_head) : h;
    const int half_d = head_dim >> 1;
    const int i0 = interleaved_rope ? (2 * tid) : tid;
    const int i1 = interleaved_rope ? (2 * tid + 1) : (tid + half_d);

    float x0, x1;
    if (is_q) {
        float* qr = q + (static_cast<size_t>(row) * n_head + h) * head_dim;
        x0 = qr[i0];
        x1 = qr[i1];
    } else {
        const float* kr = k + (static_cast<size_t>(row) * n_kv + kv_h) * head_dim;
        x0 = kr[i0];
        x1 = kr[i1];
    }

    float sq = x0 * x0 + x1 * x1;
    __shared__ float warp_sq[2];
    const int lane = tid & 31;
    const int warp = tid >> 5;
    for (int d = 16; d > 0; d >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, d);
    if (lane == 0) warp_sq[warp] = sq;
    __syncthreads();
    if (tid == 0) warp_sq[0] = rsqrtf((warp_sq[0] + warp_sq[1]) / static_cast<float>(head_dim) + eps);
    __syncthreads();
    const float inv = warp_sq[0];

    const float* nw = is_q ? q_norm : k_norm;
    x0 = x0 * inv * nw[i0];
    x1 = x1 * inv * nw[i1];

    if (use_rope) {
        const float pos = static_cast<float>(pos0 + (row_depth ? row_depth[row] : row));   // a draft tree: rows of one depth share a position
        const float freq = 1.0f / powf(rope_base, static_cast<float>(2 * tid) / static_cast<float>(head_dim));
        const float angle = pos * freq;
        float sn, cs;
        sincosf(angle, &sn, &cs);
        const float rx0 = x0 * cs - x1 * sn;
        const float rx1 = x0 * sn + x1 * cs;
        x0 = rx0;
        x1 = rx1;
    }

    if (is_q) {
        float* qr = q + (static_cast<size_t>(row) * n_head + h) * head_dim;
        qr[i0] = x0;
        qr[i1] = x1;
    } else {
        // Store quantized K/V into Q8 cell (32-element groups -> 16 threads per group).
        // Compute max abs over each 32-element group using shared memory for both interleaved and split layouts.
        __shared__ float s_kbuf[128];
        __shared__ float s_vbuf[128];
        const float* vr = v + (static_cast<size_t>(row) * n_kv + kv_h) * head_dim;
        s_kbuf[i0] = x0;
        s_kbuf[i1] = x1;
        s_vbuf[i0] = vr[i0];
        s_vbuf[i1] = vr[i1];
        __syncthreads();

        const int abs_pos = pos0 + row;
        const int slot = swa_slot(abs_pos, sw_win);
        const int nv = n_kv * head_dim;
        const int stride = kv8_stride(n_kv, head_dim);
        int8_t* kcell = cache_k8 + static_cast<size_t>(slot) * stride;
        int8_t* vcell = cache_v8 + static_cast<size_t>(slot) * stride;
        const int base = kv_h * head_dim;
        // 64 threads handle 4 groups of 32 elements: 16 threads/group * 2 elements/thread = 32 elements/group.
        const int grp = tid >> 4;        // 0..3 within head_dim=128
        const int gl = tid & 15;         // 0..15
        const int k0 = grp * 32 + gl * 2;
        const int k1 = k0 + 1;
        const float kx0 = s_kbuf[k0], kx1 = s_kbuf[k1];
        const float vx0 = s_vbuf[k0], vx1 = s_vbuf[k1];
        float ak = fmaxf(fabsf(kx0), fabsf(kx1));
        float av = fmaxf(fabsf(vx0), fabsf(vx1));
#pragma unroll
        for (int o = 8; o > 0; o >>= 1) {
            ak = fmaxf(ak, __shfl_xor_sync(0xffffffffu, ak, o));
            av = fmaxf(av, __shfl_xor_sync(0xffffffffu, av, o));
        }
        const float dk = fmaxf(ak, 1e-8f) / 127.0f;
        const float dv = fmaxf(av, 1e-8f) / 127.0f;
        const float idk = 1.0f / dk;
        const float idv = 1.0f / dv;
        kcell[base + k0] = static_cast<int8_t>(lrintf(kx0 * idk));
        kcell[base + k1] = static_cast<int8_t>(lrintf(kx1 * idk));
        vcell[base + k0] = static_cast<int8_t>(lrintf(vx0 * idv));
        vcell[base + k1] = static_cast<int8_t>(lrintf(vx1 * idv));
        if (gl == 0) {
            const int g_abs = (base >> 5) + grp;
            reinterpret_cast<__half*>(kcell + nv)[g_abs] = __float2half_rn(dk);
            reinterpret_cast<__half*>(vcell + nv)[g_abs] = __float2half_rn(dv);
        }
    }
}

// Warp-parallel Q8 GQA attention (ported from muse_impl.cuh k_attn8_w).
// Grid: (n_head, T), Block: 256 (8 warps). head_dim=128 (32 lanes x 4 values).
// Applies per-32 Q8 scale BEFORE cross-lane reduction. Outputs raw attn_out (gated later by k_attn_gate).
__global__ void k_gqa_attention_q8_w(
    const float* __restrict__ q,
    const int8_t* __restrict__ cache_k8, const int8_t* __restrict__ cache_v8,
    float* __restrict__ out,
    const int* __restrict__ d_pos, int n_head, int n_kv, int head_dim,
    int sw_win, bool causal, float scale) {
    constexpr int kWarps = 8, kWidth = 128;
    const int pos0 = *d_pos;
    const int h = blockIdx.x;
    const int row = blockIdx.y;
    const int kvh = h / (n_head / n_kv);
    const int nv = n_kv * head_dim;
    const int stride = kv8_stride(n_kv, head_dim);
    const int pos = pos0 + row;
    const int end_p = causal ? (pos + 1) : pos0;
    const int p0 = (sw_win > 0 && end_p > sw_win) ? (end_p - sw_win) : 0;
    const int n_pos = end_p - p0;
    const size_t qoff = (static_cast<size_t>(row) * n_head + h) * head_dim;
    const float* qh = q + qoff;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;

    float qv[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) qv[j] = qh[4 * lane + j];

    float l = 0.0f, m = -INFINITY, a[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const int g = (kvh * head_dim + 4 * lane) >> 5;
    for (int p = warp; p < n_pos; p += kWarps) {
        const int c = swa_slot(p0 + p, sw_win);
        const int8_t* kcell = cache_k8 + static_cast<size_t>(c) * stride;
        const int8_t* kp = kcell + kvh * head_dim;
        float d = 0.0f;
#pragma unroll
        for (int j = 0; j < 4; ++j) d += qv[j] * static_cast<float>(kp[4 * lane + j]);
        const float ks = __half2float(reinterpret_cast<const __half*>(kcell + nv)[g]);
        const float s = lane_sum(d * ks) * scale;
        const float nm = fmaxf(m, s), corr = expf(m - nm), e = expf(s - nm);
        l = l * corr + e;
        m = nm;
        const int8_t* vcell = cache_v8 + static_cast<size_t>(c) * stride;
        const int8_t* vp = vcell + kvh * head_dim;
        const float vs = __half2float(reinterpret_cast<const __half*>(vcell + nv)[g]);
#pragma unroll
        for (int j = 0; j < 4; ++j) a[j] = a[j] * corr + e * static_cast<float>(vp[4 * lane + j]) * vs;
    }

    __shared__ float sh[kWarps][kWidth], sm[kWarps], sl[kWarps], sw[kWarps];
#pragma unroll
    for (int j = 0; j < 4; ++j) sh[warp][4 * lane + j] = a[j];
    if (lane == 0) {
        sm[warp] = m;
        sl[warp] = l;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        float mx = sm[0], denom = 0.0f;
#pragma unroll
        for (int w = 1; w < kWarps; ++w) mx = fmaxf(mx, sm[w]);
#pragma unroll
        for (int w = 0; w < kWarps; ++w) {
            sw[w] = (sm[w] > -INFINITY) ? expf(sm[w] - mx) : 0.0f;
            denom += sl[w] * sw[w];
        }
        sl[0] = (denom > 0.0f) ? (1.0f / denom) : 0.0f;
    }
    __syncthreads();
    if (threadIdx.x < kWidth) {
        const int d = threadIdx.x;
        float v = 0.0f;
#pragma unroll
        for (int w = 0; w < kWarps; ++w) v += sh[w][d] * sw[w];
        out[qoff + d] = v * sl[0];
    }
}

// Tensor Core (mma.m16n8k16) GQA-16:1 FlashAttention-2 prefill for head_dim=128, n_head=32, n_kv=2.
// Q8 variant loads int8 KV + fp16 per-32 scale and dequantizes into SMEM halfs.
__global__ void __launch_bounds__(128) k_gqa_flash_tc_prefill_q8(
    const float* __restrict__ q,
    const int8_t* __restrict__ cache_k8, const int8_t* __restrict__ cache_v8,
    float* __restrict__ out,
    const int* __restrict__ d_pos, int T, int n_head, int n_kv, int head_dim,
    int sw_win, float scale) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    const int pos0 = *d_pos;
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int tig = lane & 3;

    const int row_base = static_cast<int>(blockIdx.x) * 4;
    const int row = row_base + warp;
    const int kv_h = static_cast<int>(blockIdx.y);
    const int h_base = kv_h * 16;
    const bool row_ok = (row < T);
    const int nv = n_kv * head_dim;
    const int stride = kv8_stride(n_kv, head_dim);

    uint32_t qa[8][4] = {};
    if (row_ok) {
        const float* q0_ptr = q + (static_cast<size_t>(row) * n_head + (h_base + g)) * head_dim;
        const float* q1_ptr = q + (static_cast<size_t>(row) * n_head + (h_base + g + 8)) * head_dim;
#pragma unroll
        for (int kc = 0; kc < 8; ++kc) {
            const int d0 = kc * 16 + tig * 2;
            const int d1 = d0 + 8;
            qa[kc][0] = pack_h2(q0_ptr[d0], q0_ptr[d0 + 1]);
            qa[kc][1] = pack_h2(q1_ptr[d0], q1_ptr[d0 + 1]);
            qa[kc][2] = pack_h2(q0_ptr[d1], q0_ptr[d1 + 1]);
            qa[kc][3] = pack_h2(q1_ptr[d1], q1_ptr[d1 + 1]);
        }
    }

    float o_acc[16][4];
#pragma unroll
    for (int dt = 0; dt < 16; ++dt) {
        o_acc[dt][0] = o_acc[dt][1] = o_acc[dt][2] = o_acc[dt][3] = 0.0f;
    }
    float m0 = -1e30f, m1 = -1e30f;
    float l0 = 0.0f, l1 = 0.0f;

    const int q_pos = pos0 + row;
    const int my_k_end = q_pos + 1;
    const int my_k_beg = (sw_win > 0 && my_k_end > sw_win) ? (my_k_end - sw_win) : 0;

    const int tile_k_end = pos0 + min(T - 1, row_base + 3) + 1;
    const int min_q_pos = pos0 + row_base + 1;
    const int tile_k_beg = (sw_win > 0 && min_q_pos > sw_win) ? (min_q_pos - sw_win) : 0;

    __shared__ __half s_k[32][136];
    __shared__ __half s_v[32][136];

    for (int kt0 = tile_k_beg; kt0 < tile_k_end; kt0 += 32) {
        const int kt_len = min(32, tile_k_end - kt0);
        for (int idx = tid; idx < kt_len * 16; idx += 128) {
            const int lt = idx >> 4;
            const int lc = idx & 15;
            const int t_abs = kt0 + lt;
            const int slot = swa_slot(t_abs, sw_win);
            const int8_t* kcell = cache_k8 + static_cast<size_t>(slot) * stride;
            const int8_t* vcell = cache_v8 + static_cast<size_t>(slot) * stride;
            const int elem0 = kv_h * head_dim + lc * 8;
            const int grp = elem0 >> 5;
            const float ks = __half2float(reinterpret_cast<const __half*>(kcell + nv)[grp]);
            const float vs = __half2float(reinterpret_cast<const __half*>(vcell + nv)[grp]);
            const int8_t* kp = kcell + elem0;
            const int8_t* vp = vcell + elem0;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                s_k[lt][lc * 8 + j] = __float2half_rn(static_cast<float>(kp[j]) * ks);
                s_v[lt][lc * 8 + j] = __float2half_rn(static_cast<float>(vp[j]) * vs);
            }
        }
        __syncthreads();

        if (row_ok) {
            float s_tile[4][4];
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                s_tile[nt][0] = s_tile[nt][1] = s_tile[nt][2] = s_tile[nt][3] = 0.0f;
                const int kt_tok = nt * 8 + g;
                const bool kt_valid = (kt_tok < kt_len);
#pragma unroll
                for (int kc = 0; kc < 8; ++kc) {
                    const int d0 = kc * 16 + tig * 2;
                    const int d1 = d0 + 8;
                    const uint32_t b0 = kt_valid ? *reinterpret_cast<const uint32_t*>(&s_k[kt_tok][d0]) : 0u;
                    const uint32_t b1 = kt_valid ? *reinterpret_cast<const uint32_t*>(&s_k[kt_tok][d1]) : 0u;
                    mma_f16_m16n8k16(s_tile[nt], qa[kc][0], qa[kc][1], qa[kc][2], qa[kc][3], b0, b1);
                }
            }

            float tile_m0 = -1e30f, tile_m1 = -1e30f;
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const int t0_abs = kt0 + nt * 8 + tig * 2;
                const int t1_abs = t0_abs + 1;
                const bool ok0 = (nt * 8 + tig * 2 < kt_len) && (t0_abs >= my_k_beg) && (t0_abs < my_k_end);
                const bool ok1 = (nt * 8 + tig * 2 + 1 < kt_len) && (t1_abs >= my_k_beg) && (t1_abs < my_k_end);
                s_tile[nt][0] = ok0 ? (s_tile[nt][0] * scale) : -1e30f;
                s_tile[nt][1] = ok1 ? (s_tile[nt][1] * scale) : -1e30f;
                s_tile[nt][2] = ok0 ? (s_tile[nt][2] * scale) : -1e30f;
                s_tile[nt][3] = ok1 ? (s_tile[nt][3] * scale) : -1e30f;
                tile_m0 = fmaxf(tile_m0, fmaxf(s_tile[nt][0], s_tile[nt][1]));
                tile_m1 = fmaxf(tile_m1, fmaxf(s_tile[nt][2], s_tile[nt][3]));
            }
            tile_m0 = fmaxf(tile_m0, __shfl_xor_sync(0xffffffffu, tile_m0, 1));
            tile_m0 = fmaxf(tile_m0, __shfl_xor_sync(0xffffffffu, tile_m0, 2));
            tile_m1 = fmaxf(tile_m1, __shfl_xor_sync(0xffffffffu, tile_m1, 1));
            tile_m1 = fmaxf(tile_m1, __shfl_xor_sync(0xffffffffu, tile_m1, 2));

            const float m0_new = fmaxf(m0, tile_m0);
            const float m1_new = fmaxf(m1, tile_m1);
            const float alpha0 = (m0_new > -1e20f) ? expf(m0 - m0_new) : 0.0f;
            const float alpha1 = (m1_new > -1e20f) ? expf(m1 - m1_new) : 0.0f;

            float tile_l0 = 0.0f, tile_l1 = 0.0f;
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                s_tile[nt][0] = (s_tile[nt][0] > -1e20f) ? expf(s_tile[nt][0] - m0_new) : 0.0f;
                s_tile[nt][1] = (s_tile[nt][1] > -1e20f) ? expf(s_tile[nt][1] - m0_new) : 0.0f;
                s_tile[nt][2] = (s_tile[nt][2] > -1e20f) ? expf(s_tile[nt][2] - m1_new) : 0.0f;
                s_tile[nt][3] = (s_tile[nt][3] > -1e20f) ? expf(s_tile[nt][3] - m1_new) : 0.0f;
                tile_l0 += s_tile[nt][0] + s_tile[nt][1];
                tile_l1 += s_tile[nt][2] + s_tile[nt][3];
            }
            tile_l0 += __shfl_xor_sync(0xffffffffu, tile_l0, 1);
            tile_l0 += __shfl_xor_sync(0xffffffffu, tile_l0, 2);
            tile_l1 += __shfl_xor_sync(0xffffffffu, tile_l1, 1);
            tile_l1 += __shfl_xor_sync(0xffffffffu, tile_l1, 2);

            l0 = l0 * alpha0 + tile_l0;
            l1 = l1 * alpha1 + tile_l1;
            m0 = m0_new;
            m1 = m1_new;

#pragma unroll
            for (int dt = 0; dt < 16; ++dt) {
                o_acc[dt][0] *= alpha0;
                o_acc[dt][1] *= alpha0;
                o_acc[dt][2] *= alpha1;
                o_acc[dt][3] *= alpha1;
            }

#pragma unroll
            for (int kc = 0; kc < 2; ++kc) {
                const int k_base = kc * 16;
                if (k_base >= kt_len) break;
                const uint32_t pa0 = pack_h2(s_tile[kc * 2 + 0][0], s_tile[kc * 2 + 0][1]);
                const uint32_t pa1 = pack_h2(s_tile[kc * 2 + 0][2], s_tile[kc * 2 + 0][3]);
                const uint32_t pa2 = pack_h2(s_tile[kc * 2 + 1][0], s_tile[kc * 2 + 1][1]);
                const uint32_t pa3 = pack_h2(s_tile[kc * 2 + 1][2], s_tile[kc * 2 + 1][3]);
                const int kv0 = k_base + tig * 2;
                const int kv1 = kv0 + 8;
                const bool ok_kv0 = (kv0 + 1 < kt_len);
                const bool ok_kv0_single = (kv0 < kt_len);
                const bool ok_kv1 = (kv1 + 1 < kt_len);
                const bool ok_kv1_single = (kv1 < kt_len);
                const __half zero_h = __float2half(0.0f);
#pragma unroll
                for (int dt = 0; dt < 16; ++dt) {
                    const int d_col = dt * 8 + g;
                    const uint32_t b0 = ok_kv0 ? pack_h2_raw(s_v[kv0][d_col], s_v[kv0 + 1][d_col])
                                               : (ok_kv0_single ? pack_h2_raw(s_v[kv0][d_col], zero_h) : 0u);
                    const uint32_t b1 = ok_kv1 ? pack_h2_raw(s_v[kv1][d_col], s_v[kv1 + 1][d_col])
                                               : (ok_kv1_single ? pack_h2_raw(s_v[kv1][d_col], zero_h) : 0u);
                    mma_f16_m16n8k16(o_acc[dt], pa0, pa1, pa2, pa3, b0, b1);
                }
            }
        }
        __syncthreads();
    }

    if (row_ok) {
        const float inv0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
        const float inv1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
        float* out0 = out + (static_cast<size_t>(row) * n_head + (h_base + g)) * head_dim;
        float* out1 = out + (static_cast<size_t>(row) * n_head + (h_base + g + 8)) * head_dim;
#pragma unroll
        for (int dt = 0; dt < 16; ++dt) {
            const int d_col = dt * 8 + tig * 2;
            out0[d_col]     = o_acc[dt][0] * inv0;
            out0[d_col + 1] = o_acc[dt][1] * inv0;
            out1[d_col]     = o_acc[dt][2] * inv1;
            out1[d_col + 1] = o_acc[dt][3] * inv1;
        }
    }
#else
    (void)q; (void)cache_k8; (void)cache_v8; (void)out; (void)d_pos;
    (void)T; (void)n_head; (void)n_kv; (void)head_dim; (void)sw_win; (void)scale;
#endif
}

// ---- Volta (sm_70) tensor-core GQA-16:1 flash prefill: head_dim 128, 16 query heads per KV head.
// The sm_80 kernels above use mma.m16n8k16, which Volta does not have; this one uses the wmma 16x16x16 fp16
// shapes (HMMA, FP32 accumulate). A warp owns one query token: its 16 heads sharing KV head blockIdx.y are the
// 16 rows of every tile, so the causal / sliding-window mask is a per-column mask, the same for all 16 rows.
// A block takes 8 consecutive tokens and walks the union of their key ranges in tiles of 64 keys, dequantized
// once into shared memory for all 8 warps. Online softmax runs on the S tile in shared memory (2 lanes a row);
// O stays in accumulator fragments and is rescaled by an accumulator fragment loaded from a 16x16 matrix whose
// row r holds row r's factor (fragments of one type share their element layout, so the product is per element).
namespace wmma70 {
constexpr int kWarps = 8;            // query tokens per block
constexpr int kKT = 64;              // keys per tile
constexpr int kLdKV = 136;           // halves per K / V row in shared memory (128 + 8)
constexpr int kLdS = kKT + 4;        // floats per S row
constexpr int kLdP = kKT + 8;        // halves per P row
constexpr int kKVBytes = kKT * kLdKV * 2;              // 17408
constexpr int kSBytes = 16 * kLdS * 4;                 // 4352 (also holds the 16 x 136 half Q staging)
constexpr int kPBytes = 16 * kLdP * 2;                 // 2304
constexpr int kABytes = 16 * 16 * 4;                   // 1024
constexpr int kWarpBytes = kSBytes + kPBytes + kABytes;
constexpr int kSmemBytes = 2 * kKVBytes + kWarps * kWarpBytes;   // 96256 (opt-in above 48 KB)
}  // namespace wmma70

template <bool kQ8>
__global__ void __launch_bounds__(wmma70::kWarps * 32, 1) k_gqa_flash_wmma70_prefill(
    const float* __restrict__ q, const void* __restrict__ cache_k, const void* __restrict__ cache_v,
    float* __restrict__ out, const int* __restrict__ d_pos, int T, int n_head, int n_kv, int head_dim,
    int sw_win, float scale) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
    using namespace nvcuda;
    using namespace wmma70;
    extern __shared__ __align__(128) unsigned char smem[];
    __half* s_k = reinterpret_cast<__half*>(smem);
    __half* s_v = reinterpret_cast<__half*>(smem + kKVBytes);
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5, lane = tid & 31;
    unsigned char* wbase = smem + 2 * kKVBytes + warp * kWarpBytes;
    float* s_s = reinterpret_cast<float*>(wbase);
    __half* s_q = reinterpret_cast<__half*>(wbase);              // staging only, before the first S tile
    __half* s_p = reinterpret_cast<__half*>(wbase + kSBytes);
    float* s_a = reinterpret_cast<float*>(wbase + kSBytes + kPBytes);

    const int pos0 = *d_pos;
    const int row_base = static_cast<int>(blockIdx.x) * kWarps;
    const int row = row_base + warp;
    const bool row_ok = row < T;
    const int kv_h = static_cast<int>(blockIdx.y);
    const int h_base = kv_h * 16;
    const int nv = n_kv * head_dim;

    // This token's keys: [k_beg, k_end).
    const int q_pos = pos0 + row;
    const int k_end = q_pos + 1;
    const int k_beg = (sw_win > 0 && k_end > sw_win) ? (k_end - sw_win) : 0;
    // The block's keys: the union over its tokens.
    const int last_row = min(T - 1, row_base + kWarps - 1);
    const int blk_end = pos0 + last_row + 1;
    const int blk_beg = (sw_win > 0 && pos0 + row_base + 1 > sw_win) ? (pos0 + row_base + 1 - sw_win) : 0;

    wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> qa[8];
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> o[8];
#pragma unroll
    for (int dt = 0; dt < 8; ++dt) wmma::fill_fragment(o[dt], 0.0f);
    if (row_ok) {
        const float* qp = q + (static_cast<size_t>(row) * n_head + h_base) * head_dim;
        for (int i = lane; i < 16 * 32; i += 32) {          // 16 heads x 128 dims, 4 floats a step
            const int r = i >> 5, c = (i & 31) * 4;
            const float4 v = *reinterpret_cast<const float4*>(qp + r * head_dim + c);
            __half2* dst = reinterpret_cast<__half2*>(s_q + r * kLdKV + c);
            dst[0] = __floats2half2_rn(v.x, v.y);
            dst[1] = __floats2half2_rn(v.z, v.w);
        }
        __syncwarp();
#pragma unroll
        for (int kc = 0; kc < 8; ++kc) wmma::load_matrix_sync(qa[kc], s_q + kc * 16, kLdKV);
        __syncwarp();
    }
    // Softmax state: lane pair (2r, 2r+1) owns row r; each lane takes 32 of the tile's 64 columns.
    const int sr = lane >> 1, sc0 = (lane & 1) * (kKT / 2);
    float m = -1e30f, l = 0.0f;

    for (int kt0 = blk_beg; kt0 < blk_end; kt0 += kKT) {
        const int kt_len = min(kKT, blk_end - kt0);
        // Dequantize the tile: kt_len keys x 128 dims of K and of V, 8 elements a thread a step.
        for (int idx = tid; idx < kt_len * 16; idx += kWarps * 32) {
            const int lt = idx >> 4, lc = (idx & 15) * 8;
            const int slot = swa_slot(kt0 + lt, sw_win);
            __half hk[8], hv[8];
            if constexpr (kQ8) {
                const int stride = kv8_stride(n_kv, head_dim);
                const int8_t* kc8 = static_cast<const int8_t*>(cache_k) + static_cast<size_t>(slot) * stride;
                const int8_t* vc8 = static_cast<const int8_t*>(cache_v) + static_cast<size_t>(slot) * stride;
                const int e0 = kv_h * head_dim + lc;
                const float ks = __half2float(reinterpret_cast<const __half*>(kc8 + nv)[e0 >> 5]);
                const float vs = __half2float(reinterpret_cast<const __half*>(vc8 + nv)[e0 >> 5]);
                const int2 kq = *reinterpret_cast<const int2*>(kc8 + e0);
                const int2 vq = *reinterpret_cast<const int2*>(vc8 + e0);
                const int8_t* kb = reinterpret_cast<const int8_t*>(&kq);
                const int8_t* vb = reinterpret_cast<const int8_t*>(&vq);
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    hk[j] = __float2half_rn(static_cast<float>(kb[j]) * ks);
                    hv[j] = __float2half_rn(static_cast<float>(vb[j]) * vs);
                }
            } else {
                const __half* kc16 = static_cast<const __half*>(cache_k) + static_cast<size_t>(slot) * nv + kv_h * head_dim + lc;
                const __half* vc16 = static_cast<const __half*>(cache_v) + static_cast<size_t>(slot) * nv + kv_h * head_dim + lc;
                *reinterpret_cast<int4*>(hk) = *reinterpret_cast<const int4*>(kc16);
                *reinterpret_cast<int4*>(hv) = *reinterpret_cast<const int4*>(vc16);
            }
            *reinterpret_cast<int4*>(s_k + lt * kLdKV + lc) = *reinterpret_cast<const int4*>(hk);
            *reinterpret_cast<int4*>(s_v + lt * kLdKV + lc) = *reinterpret_cast<const int4*>(hv);
        }
        // Rows past kt_len: zero, so the last tile's unused keys add nothing to S or to P V.
        for (int idx = kt_len * 16 + tid; idx < kKT * 16; idx += kWarps * 32) {
            const int lt = idx >> 4, lc = (idx & 15) * 8;
            *reinterpret_cast<int4*>(s_k + lt * kLdKV + lc) = make_int4(0, 0, 0, 0);
            *reinterpret_cast<int4*>(s_v + lt * kLdKV + lc) = make_int4(0, 0, 0, 0);
        }
        __syncthreads();

        if (row_ok && kt0 < k_end && kt0 + kt_len > k_beg) {
            // S = Q K^T: 16 heads x 64 keys.
#pragma unroll
            for (int nt = 0; nt < kKT / 16; ++nt) {
                wmma::fragment<wmma::accumulator, 16, 16, 16, float> sf;
                wmma::fill_fragment(sf, 0.0f);
#pragma unroll
                for (int kc = 0; kc < 8; ++kc) {
                    wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> kb;
                    wmma::load_matrix_sync(kb, s_k + nt * 16 * kLdKV + kc * 16, kLdKV);
                    wmma::mma_sync(sf, qa[kc], kb, sf);
                }
                wmma::store_matrix_sync(s_s + nt * 16, sf, kLdS, wmma::mem_row_major);
            }
            __syncwarp();
            // Online softmax over this tile's columns for row sr.
            float tmax = -1e30f;
            for (int j = 0; j < kKT / 2; ++j) {
                const int c = sc0 + j, t = kt0 + c;
                const bool ok = c < kt_len && t >= k_beg && t < k_end;
                const float x = ok ? s_s[sr * kLdS + c] * scale : -1e30f;
                s_s[sr * kLdS + c] = x;
                tmax = fmaxf(tmax, x);
            }
            tmax = fmaxf(tmax, __shfl_xor_sync(0xffffffffu, tmax, 1));
            const float m_new = fmaxf(m, tmax);
            const float alpha = expf(m - m_new);
            float sum = 0.0f;
            for (int j = 0; j < kKT / 2; ++j) {
                const int c = sc0 + j;
                const float x = s_s[sr * kLdS + c];
                const float p = (x > -1e29f) ? expf(x - m_new) : 0.0f;
                sum += p;
                s_p[sr * kLdP + c] = __float2half_rn(p);
            }
            sum += __shfl_xor_sync(0xffffffffu, sum, 1);
            l = l * alpha + sum;
            m = m_new;
#pragma unroll
            for (int j = 0; j < 8; ++j) s_a[sr * 16 + (lane & 1) * 8 + j] = alpha;
            __syncwarp();
            // O = O * alpha (per row), then O += P V.
            wmma::fragment<wmma::accumulator, 16, 16, 16, float> af;
            wmma::load_matrix_sync(af, s_a, 16, wmma::mem_row_major);
#pragma unroll
            for (int dt = 0; dt < 8; ++dt) {
#pragma unroll
                for (int e = 0; e < af.num_elements; ++e) o[dt].x[e] *= af.x[e];
            }
#pragma unroll
            for (int kk = 0; kk < kKT / 16; ++kk) {
                wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> pa;
                wmma::load_matrix_sync(pa, s_p + kk * 16, kLdP);
#pragma unroll
                for (int dt = 0; dt < 8; ++dt) {
                    wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> vb;
                    wmma::load_matrix_sync(vb, s_v + kk * 16 * kLdKV + dt * 16, kLdKV);
                    wmma::mma_sync(o[dt], pa, vb, o[dt]);
                }
            }
            __syncwarp();
        }
        __syncthreads();
    }

    if (row_ok) {
        const float inv = (l > 0.0f) ? (1.0f / l) : 0.0f;
#pragma unroll
        for (int j = 0; j < 8; ++j) s_a[sr * 16 + (lane & 1) * 8 + j] = inv;
        __syncwarp();
        wmma::fragment<wmma::accumulator, 16, 16, 16, float> af;
        wmma::load_matrix_sync(af, s_a, 16, wmma::mem_row_major);
        float* op = out + (static_cast<size_t>(row) * n_head + h_base) * head_dim;
#pragma unroll
        for (int dt = 0; dt < 8; ++dt) {
#pragma unroll
            for (int e = 0; e < af.num_elements; ++e) o[dt].x[e] *= af.x[e];
            wmma::store_matrix_sync(op + dt * 16, o[dt], head_dim, wmma::mem_row_major);
        }
    }
#else
    (void)q; (void)cache_k; (void)cache_v; (void)out; (void)d_pos;
    (void)T; (void)n_head; (void)n_kv; (void)head_dim; (void)sw_win; (void)scale;
#endif
}

// ---- Split-K flash decode for q8_0 K/V (decode and draft-verify rows, T <= 16), 16 query heads per KV head.
// k_gqa_attention_q8_w gives each head one block whose warps walk the keys one at a time (a warp reduction and two
// expf a key): at 2048 keys that is ~280 us a layer. Here a block takes one KV head, one row and one of kSplits key
// ranges; it dequantizes 32-key K/V tiles into shared memory once for all 16 heads that read them, keeps an online
// softmax per head and writes unnormalized partials (o, m, l). k_flash_decode_combine merges the splits. The split
// size comes from *d_pos inside the kernel, so the grid is fixed and CUDA-graph replays stay valid at any length.
namespace fdec {
constexpr int kSplits = 64;
constexpr int kTile = 32;
constexpr int kHeads = 16;   // query heads per KV head
constexpr int kDim = 128;
}  // namespace fdec

__global__ void __launch_bounds__(256) k_flash_decode_q8_part(
    const float* __restrict__ q, const int8_t* __restrict__ cache_k8, const int8_t* __restrict__ cache_v8,
    float* __restrict__ part_o, float2* __restrict__ part_ml, const int* __restrict__ d_pos,
    int n_head, int n_kv, int sw_win, float scale, int splits) {
    using namespace fdec;
    __shared__ float sq[kHeads][kDim + 1];
    __shared__ float sk[kTile][kDim + 1];
    __shared__ float sv[kTile][kDim];
    __shared__ float sp[kHeads][kTile + 1];
    __shared__ float s_m[kHeads], s_l[kHeads], s_a[kHeads];

    const int kvh = blockIdx.x, split = blockIdx.y, row = blockIdx.z;
    const int t = threadIdx.x, warp = t >> 5, lane = t & 31;
    const int nv = n_kv * kDim;
    const int stride = kv8_stride(n_kv, kDim);
    const int end_p = *d_pos + row + 1;
    const int p0 = (sw_win > 0 && end_p > sw_win) ? (end_p - sw_win) : 0;
    const int n_pos = end_p - p0;
    const int per = (n_pos + splits - 1) / splits;
    const int kb = split * per;
    const int ke = min(n_pos, kb + per);
    const int h0 = kvh * kHeads;

    for (int i = t; i < kHeads * kDim; i += 256) {
        const int hh = i >> 7, d = i & (kDim - 1);
        sq[hh][d] = q[(static_cast<size_t>(row) * n_head + h0 + hh) * kDim + d];
    }
    if (t < kHeads) { s_m[t] = -INFINITY; s_l[t] = 0.0f; }
    // Output mapping: thread -> head (t >> 4), dims (t & 15) + 16 j.
    const int oh = t >> 4, od = t & 15;
    float o[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) o[j] = 0.0f;
    __syncthreads();

    for (int kt = kb; kt < ke; kt += kTile) {
        const int n = min(kTile, ke - kt);
        // K / V tile: 32 keys x 128 dims as char4 (4 per thread each).
        for (int i = t; i < kTile * (kDim / 4); i += 256) {
            const int key = i >> 5, d4 = (i & 31) * 4;
            if (key < n) {
                const int slot = swa_slot(p0 + kt + key, sw_win);
                const int8_t* kc = cache_k8 + static_cast<size_t>(slot) * stride;
                const int8_t* vc = cache_v8 + static_cast<size_t>(slot) * stride;
                const int e0 = kvh * kDim + d4;
                const float ks = __half2float(reinterpret_cast<const __half*>(kc + nv)[e0 >> 5]);
                const float vs = __half2float(reinterpret_cast<const __half*>(vc + nv)[e0 >> 5]);
                const char4 k4 = *reinterpret_cast<const char4*>(kc + e0);
                const char4 v4 = *reinterpret_cast<const char4*>(vc + e0);
                sk[key][d4 + 0] = k4.x * ks; sk[key][d4 + 1] = k4.y * ks;
                sk[key][d4 + 2] = k4.z * ks; sk[key][d4 + 3] = k4.w * ks;
                sv[key][d4 + 0] = v4.x * vs; sv[key][d4 + 1] = v4.y * vs;
                sv[key][d4 + 2] = v4.z * vs; sv[key][d4 + 3] = v4.w * vs;
            } else {
#pragma unroll
                for (int j = 0; j < 4; ++j) { sk[key][d4 + j] = 0.0f; sv[key][d4 + j] = 0.0f; }
            }
        }
        __syncthreads();
        // Scores: 16 heads x 32 keys, 2 a thread; a warp shares the head (broadcast) and lanes take keys.
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int pair = t + 256 * i;
            const int hh = pair >> 5, key = pair & 31;
            float d = 0.0f;
#pragma unroll 16
            for (int k = 0; k < kDim; ++k) d += sq[hh][k] * sk[key][k];
            sp[hh][key] = (key < n) ? d * scale : -INFINITY;
        }
        __syncthreads();
        // Online softmax: warp w updates heads 2w and 2w+1, lane = key.
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int hh = 2 * warp + i;
            const float s = sp[hh][lane];
            float tmax = s;
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) tmax = fmaxf(tmax, __shfl_xor_sync(0xffffffffu, tmax, off));
            const float m_old = s_m[hh];
            const float m_new = fmaxf(m_old, tmax);
            const float p = (s == -INFINITY) ? 0.0f : expf(s - m_new);
            float sum = p;
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, off);
            sp[hh][lane] = p;
            __syncwarp();
            if (lane == 0) {
                const float a = (m_old == -INFINITY) ? 0.0f : expf(m_old - m_new);
                s_a[hh] = a;
                s_l[hh] = s_l[hh] * a + sum;
                s_m[hh] = m_new;
            }
        }
        __syncthreads();
        const float a = s_a[oh];
#pragma unroll
        for (int j = 0; j < 8; ++j) o[j] *= a;
        for (int key = 0; key < n; ++key) {
            const float p = sp[oh][key];
#pragma unroll
            for (int j = 0; j < 8; ++j) o[j] += p * sv[key][od + 16 * j];
        }
        __syncthreads();
    }

    const size_t pi = (static_cast<size_t>(row) * n_head + h0 + oh) * splits + split;
#pragma unroll
    for (int j = 0; j < 8; ++j) part_o[pi * kDim + od + 16 * j] = o[j];
    if (od == 0) part_ml[pi] = make_float2(s_m[oh], s_l[oh]);
}

// Merge the kSplits partials of each (row, head): grid (n_head, T), 128 threads (one a dim).
__global__ void __launch_bounds__(128) k_flash_decode_combine(const float* __restrict__ part_o,
                                                              const float2* __restrict__ part_ml,
                                                              float* __restrict__ out, int n_head, int splits,
                                                              const float* __restrict__ gate = nullptr,
                                                              __half* __restrict__ out_f16 = nullptr) {
    // With gate: out = attention * sigmoid(gate) (k_attn_gate); with out_f16 it goes there instead, in the tile kernels' order.
    using namespace fdec;
    const int h = blockIdx.x, row = blockIdx.y, d = threadIdx.x;
    const size_t base = (static_cast<size_t>(row) * n_head + h) * splits;
    float M = -INFINITY;
    for (int s = 0; s < splits; ++s) M = fmaxf(M, part_ml[base + s].x);
    float acc = 0.0f, L = 0.0f;
    for (int s = 0; s < splits; ++s) {
        const float2 ml = part_ml[base + s];
        if (ml.x == -INFINITY) continue;
        const float w = expf(ml.x - M);
        L += w * ml.y;
        acc += w * part_o[(base + s) * kDim + d];
    }
    const size_t o0 = (static_cast<size_t>(row) * n_head + h) * kDim;
    float v = (L > 0.0f) ? acc / L : 0.0f;
    if (gate) v *= 1.0f / (1.0f + expf(-gate[o0 + d]));
    if (out_f16) out_f16[o0 + ((d & ~3) | ((d & 1) << 1) | ((d >> 1) & 1))] = __float2half_rn(v);
    else out[o0 + d] = v;
}

// ---- Block-32 Q5_0 (22 B/blk, 176 B/tok) & Q4_0 (18 B/blk, 144 B/tok) KV cache (ISO nemochonk/ggml).
__host__ __device__ __forceinline__ int kvq_stride(int n_kv, int head_dim, bool is_q5) {
    return (n_kv * head_dim / 32) * (is_q5 ? 22 : 18);
}

__device__ __forceinline__ float kvq_ld_elem(const uint8_t* blk, int j, bool is_q5) {
    const float d = __half2float(__ushort_as_half(
        static_cast<uint16_t>(blk[0]) | (static_cast<uint16_t>(blk[1]) << 8)));
    if (is_q5) {
        const uint32_t qh = static_cast<uint32_t>(blk[2]) |
                            (static_cast<uint32_t>(blk[3]) << 8) |
                            (static_cast<uint32_t>(blk[4]) << 16) |
                            (static_cast<uint32_t>(blk[5]) << 24);
        const uint8_t qb = blk[6 + (j & 15)];
        const int nib = (j < 16) ? (qb & 0xF) : (qb >> 4);
        const int hi = static_cast<int>((qh >> j) & 1u) << 4;
        return static_cast<float>((nib | hi) - 16) * d;
    } else {
        const uint8_t qb = blk[2 + (j & 15)];
        const int nib = (j < 16) ? (qb & 0xF) : (qb >> 4);
        return static_cast<float>(nib - 8) * d;
    }
}

template <bool IS_Q5>
__global__ void k_qk_norm_rope_kvq(
    float* __restrict__ q, const float* __restrict__ k, const float* __restrict__ v,
    const float* __restrict__ q_norm, const float* __restrict__ k_norm,
    uint8_t* __restrict__ cache_k, uint8_t* __restrict__ cache_v,
    const int* __restrict__ d_pos, int n_head, int n_kv, int head_dim,
    float eps, float rope_base, bool use_rope, int sw_win,
    bool interleaved_rope = true, const int* __restrict__ row_depth = nullptr) {
    const int pos0 = *d_pos;
    const int h = blockIdx.x;
    const int row = blockIdx.y;
    const int tid = threadIdx.x; // 0..63 for head_dim=128
    const bool is_q = (q != nullptr && h < n_head);
    const int kv_h = (q != nullptr) ? (h - n_head) : h;
    const int half_d = head_dim >> 1;
    const int i0 = interleaved_rope ? (2 * tid) : tid;
    const int i1 = interleaved_rope ? (2 * tid + 1) : (tid + half_d);

    float x0, x1;
    if (is_q) {
        float* qr = q + (static_cast<size_t>(row) * n_head + h) * head_dim;
        x0 = qr[i0]; x1 = qr[i1];
    } else {
        const float* kr = k + (static_cast<size_t>(row) * n_kv + kv_h) * head_dim;
        x0 = kr[i0]; x1 = kr[i1];
    }

    float sq = x0 * x0 + x1 * x1;
    __shared__ float warp_sq[2];
    const int lane = tid & 31;
    const int warp = tid >> 5;
    for (int d = 16; d > 0; d >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, d);
    if (lane == 0) warp_sq[warp] = sq;
    __syncthreads();
    if (tid == 0) warp_sq[0] = rsqrtf((warp_sq[0] + warp_sq[1]) / static_cast<float>(head_dim) + eps);
    __syncthreads();
    const float inv = warp_sq[0];

    const float* nw = is_q ? q_norm : k_norm;
    x0 = x0 * inv * nw[i0];
    x1 = x1 * inv * nw[i1];

    if (use_rope) {
        const float pos = static_cast<float>(pos0 + (row_depth ? row_depth[row] : row));   // a draft tree: rows of one depth share a position
        const float freq = 1.0f / powf(rope_base, static_cast<float>(2 * tid) / static_cast<float>(head_dim));
        const float angle = pos * freq;
        float sn, cs;
        sincosf(angle, &sn, &cs);
        const float rx0 = x0 * cs - x1 * sn;
        const float rx1 = x0 * sn + x1 * cs;
        x0 = rx0; x1 = rx1;
    }

    if (is_q) {
        float* qr = q + (static_cast<size_t>(row) * n_head + h) * head_dim;
        qr[i0] = x0; qr[i1] = x1;
    } else {
        __shared__ float s_kbuf[128];
        __shared__ float s_vbuf[128];
        const float* vr = v + (static_cast<size_t>(row) * n_kv + kv_h) * head_dim;
        s_kbuf[i0] = x0; s_kbuf[i1] = x1;
        s_vbuf[i0] = vr[i0]; s_vbuf[i1] = vr[i1];
        __syncthreads();

        const int abs_pos = pos0 + row;
        const int slot = swa_slot(abs_pos, sw_win);
        constexpr int BLK_BYTES = IS_Q5 ? 22 : 18;
        const int stride = kvq_stride(n_kv, head_dim, IS_Q5);
        const int b_base = kv_h * (head_dim >> 5);
        uint8_t* kcell = cache_k + static_cast<size_t>(slot) * stride;
        uint8_t* vcell = cache_v + static_cast<size_t>(slot) * stride;

        // 2 warps (64 threads) encode 4 blocks of 32 elements (2 blocks per warp, sequential)
        for (int pass = 0; pass < 2; ++pass) {
            const int grp = warp * 2 + pass; // 0..3 within head_dim=128
            const int j = lane;              // 0..31
            auto quant_blk = [&](const float* sbuf, uint8_t* cell) {
                const float xf = sbuf[grp * 32 + j];
                float vmax = xf;
                int vidx = j;
#pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    const float o = __shfl_xor_sync(0xffffffffu, vmax, off);
                    const int oi = __shfl_xor_sync(0xffffffffu, vidx, off);
                    if (IS_Q5) {
                        if (fabsf(o) > fabsf(vmax) || (fabsf(o) == fabsf(vmax) && oi < vidx)) { vmax = o; vidx = oi; }
                    } else {
                        if (fabsf(o) > fabsf(vmax) || (fabsf(o) == fabsf(vmax) && o > vmax)) { vmax = o; vidx = oi; }
                    }
                }
                const float d = IS_Q5 ? (vmax / -16.0f) : (vmax * -0.125f);
                const float id = (d != 0.0f) ? __frcp_rn(d) : 0.0f;
                int xi;
                if (IS_Q5) {
                    xi = min(31, max(0, static_cast<int>(__fadd_rn(__fmul_rn(xf, id), 16.5f))));
                } else {
                    xi = min(15, max(0, __float2int_rn(xf * id + 8.0f)));
                }
                const int xi_hi = __shfl_down_sync(0xffffffffu, xi, 16);
                uint8_t* dst = cell + (b_base + grp) * BLK_BYTES;
                if (j == 0) {
                    const uint16_t dh = __half_as_ushort(__float2half_rn(d));
                    dst[0] = static_cast<uint8_t>(dh & 0xFFu);
                    dst[1] = static_cast<uint8_t>(dh >> 8);
                }
                if (IS_Q5) {
                    uint32_t qh = (static_cast<uint32_t>(xi >> 4) & 1u) << j;
#pragma unroll
                    for (int off = 16; off > 0; off >>= 1) qh |= __shfl_xor_sync(0xffffffffu, qh, off);
                    if (j < 4) dst[2 + j] = static_cast<uint8_t>(qh >> (8 * j));
                    if (j < 16) dst[6 + j] = static_cast<uint8_t>((xi & 0xF) | ((xi_hi & 0xF) << 4));
                } else {
                    if (j < 16) dst[2 + j] = static_cast<uint8_t>((xi & 0xF) | ((xi_hi & 0xF) << 4));
                }
            };
            quant_blk(s_kbuf, kcell);
            quant_blk(s_vbuf, vcell);
        }
    }
}

template <bool IS_Q5>
__global__ void k_gqa_attention_kvq_w(
    const float* __restrict__ q,
    const uint8_t* __restrict__ cache_k, const uint8_t* __restrict__ cache_v,
    float* __restrict__ out,
    const int* __restrict__ d_pos, int n_head, int n_kv, int head_dim,
    int sw_win, bool causal, float scale) {
    constexpr int kWarps = 8, kWidth = 128;
    constexpr int BLK_BYTES = IS_Q5 ? 22 : 18;
    const int pos0 = *d_pos;
    const int h = blockIdx.x;
    const int row = blockIdx.y;
    const int kvh = h / (n_head / n_kv);
    const int stride = kvq_stride(n_kv, head_dim, IS_Q5);
    const int b_base = kvh * (head_dim >> 5);
    const int pos = pos0 + row;
    const int end_p = causal ? (pos + 1) : pos0;
    const int p0 = (sw_win > 0 && end_p > sw_win) ? (end_p - sw_win) : 0;
    const int n_pos = end_p - p0;
    const size_t qoff = (static_cast<size_t>(row) * n_head + h) * head_dim;
    const float* qh = q + qoff;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;

    float qv[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) qv[j] = qh[4 * lane + j];

    float l = 0.0f, m = -INFINITY, a[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const int blk_idx = b_base + ((4 * lane) >> 5);
    const int j0 = (4 * lane) & 31;
    for (int p = warp; p < n_pos; p += kWarps) {
        const int c = swa_slot(p0 + p, sw_win);
        const uint8_t* kblk = cache_k + static_cast<size_t>(c) * stride + blk_idx * BLK_BYTES;
        float d = 0.0f;
#pragma unroll
        for (int j = 0; j < 4; ++j) d += qv[j] * kvq_ld_elem(kblk, j0 + j, IS_Q5);
        const float s = lane_sum(d) * scale;
        const float nm = fmaxf(m, s), corr = expf(m - nm), e = expf(s - nm);
        l = l * corr + e;
        m = nm;
        const uint8_t* vblk = cache_v + static_cast<size_t>(c) * stride + blk_idx * BLK_BYTES;
#pragma unroll
        for (int j = 0; j < 4; ++j) a[j] = a[j] * corr + e * kvq_ld_elem(vblk, j0 + j, IS_Q5);
    }

    __shared__ float sh[kWarps][kWidth], sm[kWarps], sl[kWarps], sw[kWarps];
#pragma unroll
    for (int j = 0; j < 4; ++j) sh[warp][4 * lane + j] = a[j];
    if (lane == 0) { sm[warp] = m; sl[warp] = l; }
    __syncthreads();
    if (threadIdx.x == 0) {
        float mx = sm[0], denom = 0.0f;
#pragma unroll
        for (int w = 1; w < kWarps; ++w) mx = fmaxf(mx, sm[w]);
#pragma unroll
        for (int w = 0; w < kWarps; ++w) {
            sw[w] = (sm[w] > -INFINITY) ? expf(sm[w] - mx) : 0.0f;
            denom += sl[w] * sw[w];
        }
        sl[0] = (denom > 0.0f) ? (1.0f / denom) : 0.0f;
    }
    __syncthreads();
    if (threadIdx.x < kWidth) {
        const int d = threadIdx.x;
        float v = 0.0f;
#pragma unroll
        for (int w = 0; w < kWarps; ++w) v += sh[w][d] * sw[w];
        out[qoff + d] = v * sl[0];
    }
}

template <bool IS_Q5>
__global__ void __launch_bounds__(128) k_gqa_flash_tc_prefill_kvq(
    const float* __restrict__ q,
    const uint8_t* __restrict__ cache_k, const uint8_t* __restrict__ cache_v,
    float* __restrict__ out,
    const int* __restrict__ d_pos, int T, int n_head, int n_kv, int head_dim,
    int sw_win, float scale) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    constexpr int BLK_BYTES = IS_Q5 ? 22 : 18;
    const int pos0 = *d_pos;
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int tig = lane & 3;

    const int row_base = static_cast<int>(blockIdx.x) * 4;
    const int row = row_base + warp;
    const int kv_h = static_cast<int>(blockIdx.y);
    const int h_base = kv_h * 16;
    const bool row_ok = (row < T);
    const int stride = kvq_stride(n_kv, head_dim, IS_Q5);
    const int b_base = kv_h * (head_dim >> 5);

    uint32_t qa[8][4] = {};
    if (row_ok) {
        const float* q0_ptr = q + (static_cast<size_t>(row) * n_head + (h_base + g)) * head_dim;
        const float* q1_ptr = q + (static_cast<size_t>(row) * n_head + (h_base + g + 8)) * head_dim;
#pragma unroll
        for (int kc = 0; kc < 8; ++kc) {
            const int d0 = kc * 16 + tig * 2;
            const int d1 = d0 + 8;
            qa[kc][0] = pack_h2(q0_ptr[d0], q0_ptr[d0 + 1]);
            qa[kc][1] = pack_h2(q1_ptr[d0], q1_ptr[d0 + 1]);
            qa[kc][2] = pack_h2(q0_ptr[d1], q0_ptr[d1 + 1]);
            qa[kc][3] = pack_h2(q1_ptr[d1], q1_ptr[d1 + 1]);
        }
    }

    float o_acc[16][4];
#pragma unroll
    for (int dt = 0; dt < 16; ++dt) {
        o_acc[dt][0] = o_acc[dt][1] = o_acc[dt][2] = o_acc[dt][3] = 0.0f;
    }
    float m0 = -1e30f, m1 = -1e30f;
    float l0 = 0.0f, l1 = 0.0f;

    const int q_pos = pos0 + row;
    const int my_k_end = q_pos + 1;
    const int my_k_beg = (sw_win > 0 && my_k_end > sw_win) ? (my_k_end - sw_win) : 0;

    const int tile_k_end = pos0 + min(T - 1, row_base + 3) + 1;
    const int min_q_pos = pos0 + row_base + 1;
    const int tile_k_beg = (sw_win > 0 && min_q_pos > sw_win) ? (min_q_pos - sw_win) : 0;

    __shared__ __half s_k[32][136];
    __shared__ __half s_v[32][136];

    for (int kt0 = tile_k_beg; kt0 < tile_k_end; kt0 += 32) {
        const int kt_len = min(32, tile_k_end - kt0);
        for (int idx = tid; idx < kt_len * 16; idx += 128) {
            const int lt = idx >> 4;
            const int lc = idx & 15;
            const int t_abs = kt0 + lt;
            const int slot = swa_slot(t_abs, sw_win);
            const int elem0 = lc * 8;
            const int blk_idx = b_base + (elem0 >> 5);
            const int j0 = elem0 & 31;
            const uint8_t* kblk = cache_k + static_cast<size_t>(slot) * stride + blk_idx * BLK_BYTES;
            const uint8_t* vblk = cache_v + static_cast<size_t>(slot) * stride + blk_idx * BLK_BYTES;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                s_k[lt][elem0 + j] = __float2half_rn(kvq_ld_elem(kblk, j0 + j, IS_Q5));
                s_v[lt][elem0 + j] = __float2half_rn(kvq_ld_elem(vblk, j0 + j, IS_Q5));
            }
        }
        __syncthreads();

        if (row_ok) {
            float s_tile[4][4];
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                s_tile[nt][0] = s_tile[nt][1] = s_tile[nt][2] = s_tile[nt][3] = 0.0f;
                const int kt_tok = nt * 8 + g;
                const bool kt_valid = (kt_tok < kt_len);
#pragma unroll
                for (int kc = 0; kc < 8; ++kc) {
                    const int d0 = kc * 16 + tig * 2;
                    const int d1 = d0 + 8;
                    const uint32_t b0 = kt_valid ? *reinterpret_cast<const uint32_t*>(&s_k[kt_tok][d0]) : 0u;
                    const uint32_t b1 = kt_valid ? *reinterpret_cast<const uint32_t*>(&s_k[kt_tok][d1]) : 0u;
                    mma_f16_m16n8k16(s_tile[nt], qa[kc][0], qa[kc][1], qa[kc][2], qa[kc][3], b0, b1);
                }
            }

            float tile_m0 = -1e30f, tile_m1 = -1e30f;
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const int t0_abs = kt0 + nt * 8 + tig * 2;
                const int t1_abs = t0_abs + 1;
                const bool ok0 = (nt * 8 + tig * 2 < kt_len) && (t0_abs >= my_k_beg) && (t0_abs < my_k_end);
                const bool ok1 = (nt * 8 + tig * 2 + 1 < kt_len) && (t1_abs >= my_k_beg) && (t1_abs < my_k_end);
                s_tile[nt][0] = ok0 ? (s_tile[nt][0] * scale) : -1e30f;
                s_tile[nt][1] = ok1 ? (s_tile[nt][1] * scale) : -1e30f;
                s_tile[nt][2] = ok0 ? (s_tile[nt][2] * scale) : -1e30f;
                s_tile[nt][3] = ok1 ? (s_tile[nt][3] * scale) : -1e30f;
                tile_m0 = fmaxf(tile_m0, fmaxf(s_tile[nt][0], s_tile[nt][1]));
                tile_m1 = fmaxf(tile_m1, fmaxf(s_tile[nt][2], s_tile[nt][3]));
            }
            tile_m0 = fmaxf(tile_m0, __shfl_xor_sync(0xffffffffu, tile_m0, 1));
            tile_m0 = fmaxf(tile_m0, __shfl_xor_sync(0xffffffffu, tile_m0, 2));
            tile_m1 = fmaxf(tile_m1, __shfl_xor_sync(0xffffffffu, tile_m1, 1));
            tile_m1 = fmaxf(tile_m1, __shfl_xor_sync(0xffffffffu, tile_m1, 2));

            const float m0_new = fmaxf(m0, tile_m0);
            const float m1_new = fmaxf(m1, tile_m1);
            const float alpha0 = (m0_new > -1e20f) ? expf(m0 - m0_new) : 0.0f;
            const float alpha1 = (m1_new > -1e20f) ? expf(m1 - m1_new) : 0.0f;

            float tile_l0 = 0.0f, tile_l1 = 0.0f;
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                s_tile[nt][0] = (s_tile[nt][0] > -1e20f) ? expf(s_tile[nt][0] - m0_new) : 0.0f;
                s_tile[nt][1] = (s_tile[nt][1] > -1e20f) ? expf(s_tile[nt][1] - m0_new) : 0.0f;
                s_tile[nt][2] = (s_tile[nt][2] > -1e20f) ? expf(s_tile[nt][2] - m1_new) : 0.0f;
                s_tile[nt][3] = (s_tile[nt][3] > -1e20f) ? expf(s_tile[nt][3] - m1_new) : 0.0f;
                tile_l0 += s_tile[nt][0] + s_tile[nt][1];
                tile_l1 += s_tile[nt][2] + s_tile[nt][3];
            }
            tile_l0 += __shfl_xor_sync(0xffffffffu, tile_l0, 1);
            tile_l0 += __shfl_xor_sync(0xffffffffu, tile_l0, 2);
            tile_l1 += __shfl_xor_sync(0xffffffffu, tile_l1, 1);
            tile_l1 += __shfl_xor_sync(0xffffffffu, tile_l1, 2);

            l0 = l0 * alpha0 + tile_l0;
            l1 = l1 * alpha1 + tile_l1;
            m0 = m0_new;
            m1 = m1_new;

#pragma unroll
            for (int dt = 0; dt < 16; ++dt) {
                o_acc[dt][0] *= alpha0;
                o_acc[dt][1] *= alpha0;
                o_acc[dt][2] *= alpha1;
                o_acc[dt][3] *= alpha1;
            }

#pragma unroll
            for (int kc = 0; kc < 2; ++kc) {
                const int k_base = kc * 16;
                if (k_base >= kt_len) break;
                const uint32_t pa0 = pack_h2(s_tile[kc * 2 + 0][0], s_tile[kc * 2 + 0][1]);
                const uint32_t pa1 = pack_h2(s_tile[kc * 2 + 0][2], s_tile[kc * 2 + 0][3]);
                const uint32_t pa2 = pack_h2(s_tile[kc * 2 + 1][0], s_tile[kc * 2 + 1][1]);
                const uint32_t pa3 = pack_h2(s_tile[kc * 2 + 1][2], s_tile[kc * 2 + 1][3]);
                const int kv0 = k_base + tig * 2;
                const int kv1 = kv0 + 8;
                const bool ok_kv0 = (kv0 + 1 < kt_len);
                const bool ok_kv0_single = (kv0 < kt_len);
                const bool ok_kv1 = (kv1 + 1 < kt_len);
                const bool ok_kv1_single = (kv1 < kt_len);
                const __half zero_h = __float2half(0.0f);
#pragma unroll
                for (int dt = 0; dt < 16; ++dt) {
                    const int d_col = dt * 8 + g;
                    const uint32_t b0 = ok_kv0 ? pack_h2_raw(s_v[kv0][d_col], s_v[kv0 + 1][d_col])
                                               : (ok_kv0_single ? pack_h2_raw(s_v[kv0][d_col], zero_h) : 0u);
                    const uint32_t b1 = ok_kv1 ? pack_h2_raw(s_v[kv1][d_col], s_v[kv1 + 1][d_col])
                                               : (ok_kv1_single ? pack_h2_raw(s_v[kv1][d_col], zero_h) : 0u);
                    mma_f16_m16n8k16(o_acc[dt], pa0, pa1, pa2, pa3, b0, b1);
                }
            }
        }
        __syncthreads();
    }

    if (row_ok) {
        const float inv0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
        const float inv1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
        float* out0 = out + (static_cast<size_t>(row) * n_head + (h_base + g)) * head_dim;
        float* out1 = out + (static_cast<size_t>(row) * n_head + (h_base + g + 8)) * head_dim;
#pragma unroll
        for (int dt = 0; dt < 16; ++dt) {
            const int d_col = dt * 8 + tig * 2;
            out0[d_col]     = o_acc[dt][0] * inv0;
            out0[d_col + 1] = o_acc[dt][1] * inv0;
            out1[d_col]     = o_acc[dt][2] * inv1;
            out1[d_col + 1] = o_acc[dt][3] * inv1;
        }
    }
#else
    (void)q; (void)cache_k; (void)cache_v; (void)out; (void)d_pos;
    (void)T; (void)n_head; (void)n_kv; (void)head_dim; (void)sw_win; (void)scale;
#endif
}

// Tensor Core (mma.m16n8k16) GQA-16:1 FlashAttention-2 prefill for head_dim=128, n_head=32, n_kv=2.
// Each warp handles 1 query token across all 16 query heads (M=16) simultaneously, keeping Q and P in registers.
// Grid: ((T + 3) / 4, n_kv), Block: 128 (4 warps).
__global__ void __launch_bounds__(128) k_gqa_flash_tc_prefill(
    const float* __restrict__ q,
    const __half* __restrict__ cache_k, const __half* __restrict__ cache_v,
    float* __restrict__ out,
    const int* __restrict__ d_pos, int T, int n_head, int n_kv, int head_dim,
    int sw_win, float scale) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    const int pos0 = *d_pos;
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;   // 0..7
    const int tig = lane & 3;  // 0..3

    const int row_base = static_cast<int>(blockIdx.x) * 4;
    const int kv_h = static_cast<int>(blockIdx.y);
    const int h_base = kv_h * 16;
    const int row = row_base + warp;
    const bool row_ok = (row < T);

    // Load Q[16 heads, 128 dims] into packed half2 registers: 8 K-chunks of 16, 4 regs/chunk
    uint32_t qa[8][4] = {};
    if (row_ok) {
        const float* q0_ptr = q + (static_cast<size_t>(row) * n_head + (h_base + g)) * head_dim;
        const float* q1_ptr = q + (static_cast<size_t>(row) * n_head + (h_base + g + 8)) * head_dim;
#pragma unroll
        for (int kc = 0; kc < 8; ++kc) {
            const int d0 = kc * 16 + tig * 2;
            const int d1 = d0 + 8;
            qa[kc][0] = pack_h2(q0_ptr[d0], q0_ptr[d0 + 1]);
            qa[kc][1] = pack_h2(q1_ptr[d0], q1_ptr[d0 + 1]);
            qa[kc][2] = pack_h2(q0_ptr[d1], q0_ptr[d1 + 1]);
            qa[kc][3] = pack_h2(q1_ptr[d1], q1_ptr[d1 + 1]);
        }
    }

    float o_acc[16][4];
#pragma unroll
    for (int dt = 0; dt < 16; ++dt) {
        o_acc[dt][0] = o_acc[dt][1] = o_acc[dt][2] = o_acc[dt][3] = 0.0f;
    }
    float m0 = -1e30f, m1 = -1e30f; // m0 for head g, m1 for head g+8
    float l0 = 0.0f, l1 = 0.0f;

    const int q_pos = pos0 + row;
    const int my_k_end = q_pos + 1;
    const int my_k_beg = (sw_win > 0 && my_k_end > sw_win) ? (my_k_end - sw_win) : 0;

    const int tile_k_end = pos0 + min(T - 1, row_base + 3) + 1;
    const int min_q_pos = pos0 + row_base + 1;
    const int tile_k_beg = (sw_win > 0 && min_q_pos > sw_win) ? (min_q_pos - sw_win) : 0;

    __shared__ __half s_k[32][136];
    __shared__ __half s_v[32][136];

    for (int kt0 = tile_k_beg; kt0 < tile_k_end; kt0 += 32) {
        const int kt_len = min(32, tile_k_end - kt0);
        for (int idx = tid; idx < kt_len * 16; idx += 128) {
            const int lt = idx >> 4;   // 0..31
            const int lc = idx & 15;   // 0..15 -> 8 halfs each = 128
            const int t_abs = kt0 + lt;
            const int slot = swa_slot(t_abs, sw_win);
            const size_t kv_off = (static_cast<size_t>(slot) * n_kv + kv_h) * head_dim + lc * 8;
            *reinterpret_cast<uint4*>(&s_k[lt][lc * 8]) = *reinterpret_cast<const uint4*>(cache_k + kv_off);
            *reinterpret_cast<uint4*>(&s_v[lt][lc * 8]) = *reinterpret_cast<const uint4*>(cache_v + kv_off);
        }
        __syncthreads();

        if (row_ok) {
            // Compute S = Q * K^T for up to 32 KV tokens (4 N-tiles of 8)
            float s_tile[4][4];
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                s_tile[nt][0] = s_tile[nt][1] = s_tile[nt][2] = s_tile[nt][3] = 0.0f;
                const int kt_tok = nt * 8 + g;
                const bool kt_valid = (kt_tok < kt_len);
#pragma unroll
                for (int kc = 0; kc < 8; ++kc) {
                    const int d0 = kc * 16 + tig * 2;
                    const int d1 = d0 + 8;
                    const uint32_t b0 = kt_valid ? *reinterpret_cast<const uint32_t*>(&s_k[kt_tok][d0]) : 0u;
                    const uint32_t b1 = kt_valid ? *reinterpret_cast<const uint32_t*>(&s_k[kt_tok][d1]) : 0u;
                    mma_f16_m16n8k16(s_tile[nt], qa[kc][0], qa[kc][1], qa[kc][2], qa[kc][3], b0, b1);
                }
            }

            // Apply scale + causal/sliding mask and find row-wise max across all 32 tokens
            float tile_m0 = -1e30f, tile_m1 = -1e30f;
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const int t0_abs = kt0 + nt * 8 + tig * 2;
                const int t1_abs = t0_abs + 1;
                const bool ok0 = (nt * 8 + tig * 2 < kt_len) && (t0_abs >= my_k_beg) && (t0_abs < my_k_end);
                const bool ok1 = (nt * 8 + tig * 2 + 1 < kt_len) && (t1_abs >= my_k_beg) && (t1_abs < my_k_end);
                s_tile[nt][0] = ok0 ? (s_tile[nt][0] * scale) : -1e30f;
                s_tile[nt][1] = ok1 ? (s_tile[nt][1] * scale) : -1e30f;
                s_tile[nt][2] = ok0 ? (s_tile[nt][2] * scale) : -1e30f;
                s_tile[nt][3] = ok1 ? (s_tile[nt][3] * scale) : -1e30f;
                tile_m0 = fmaxf(tile_m0, fmaxf(s_tile[nt][0], s_tile[nt][1]));
                tile_m1 = fmaxf(tile_m1, fmaxf(s_tile[nt][2], s_tile[nt][3]));
            }
            tile_m0 = fmaxf(tile_m0, __shfl_xor_sync(0xffffffffu, tile_m0, 1));
            tile_m0 = fmaxf(tile_m0, __shfl_xor_sync(0xffffffffu, tile_m0, 2));
            tile_m1 = fmaxf(tile_m1, __shfl_xor_sync(0xffffffffu, tile_m1, 1));
            tile_m1 = fmaxf(tile_m1, __shfl_xor_sync(0xffffffffu, tile_m1, 2));

            const float m0_new = fmaxf(m0, tile_m0);
            const float m1_new = fmaxf(m1, tile_m1);
            const float alpha0 = (m0_new > -1e20f) ? expf(m0 - m0_new) : 0.0f;
            const float alpha1 = (m1_new > -1e20f) ? expf(m1 - m1_new) : 0.0f;

            float tile_l0 = 0.0f, tile_l1 = 0.0f;
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                s_tile[nt][0] = (s_tile[nt][0] > -1e20f) ? expf(s_tile[nt][0] - m0_new) : 0.0f;
                s_tile[nt][1] = (s_tile[nt][1] > -1e20f) ? expf(s_tile[nt][1] - m0_new) : 0.0f;
                s_tile[nt][2] = (s_tile[nt][2] > -1e20f) ? expf(s_tile[nt][2] - m1_new) : 0.0f;
                s_tile[nt][3] = (s_tile[nt][3] > -1e20f) ? expf(s_tile[nt][3] - m1_new) : 0.0f;
                tile_l0 += s_tile[nt][0] + s_tile[nt][1];
                tile_l1 += s_tile[nt][2] + s_tile[nt][3];
            }
            tile_l0 += __shfl_xor_sync(0xffffffffu, tile_l0, 1);
            tile_l0 += __shfl_xor_sync(0xffffffffu, tile_l0, 2);
            tile_l1 += __shfl_xor_sync(0xffffffffu, tile_l1, 1);
            tile_l1 += __shfl_xor_sync(0xffffffffu, tile_l1, 2);

            l0 = l0 * alpha0 + tile_l0;
            l1 = l1 * alpha1 + tile_l1;
            m0 = m0_new;
            m1 = m1_new;

            // Rescale O accumulators
#pragma unroll
            for (int dt = 0; dt < 16; ++dt) {
                o_acc[dt][0] *= alpha0;
                o_acc[dt][1] *= alpha0;
                o_acc[dt][2] *= alpha1;
                o_acc[dt][3] *= alpha1;
            }

            // Compute O += P * V for 2 K-chunks of 16 KV tokens (kt=0..15, kt=16..31)
#pragma unroll
            for (int kc = 0; kc < 2; ++kc) {
                const int k_base = kc * 16;
                if (k_base >= kt_len) break;
                const uint32_t pa0 = pack_h2(s_tile[kc * 2 + 0][0], s_tile[kc * 2 + 0][1]);
                const uint32_t pa1 = pack_h2(s_tile[kc * 2 + 0][2], s_tile[kc * 2 + 0][3]);
                const uint32_t pa2 = pack_h2(s_tile[kc * 2 + 1][0], s_tile[kc * 2 + 1][1]);
                const uint32_t pa3 = pack_h2(s_tile[kc * 2 + 1][2], s_tile[kc * 2 + 1][3]);
                const int kv0 = k_base + tig * 2;
                const int kv1 = kv0 + 8;
                const bool ok_kv0 = (kv0 + 1 < kt_len);
                const bool ok_kv0_single = (kv0 < kt_len);
                const bool ok_kv1 = (kv1 + 1 < kt_len);
                const bool ok_kv1_single = (kv1 < kt_len);
                const __half zero_h = __float2half(0.0f);
#pragma unroll
                for (int dt = 0; dt < 16; ++dt) {
                    const int d_col = dt * 8 + g;
                    const uint32_t b0 = ok_kv0 ? pack_h2_raw(s_v[kv0][d_col], s_v[kv0 + 1][d_col])
                                               : (ok_kv0_single ? pack_h2_raw(s_v[kv0][d_col], zero_h) : 0u);
                    const uint32_t b1 = ok_kv1 ? pack_h2_raw(s_v[kv1][d_col], s_v[kv1 + 1][d_col])
                                               : (ok_kv1_single ? pack_h2_raw(s_v[kv1][d_col], zero_h) : 0u);
                    mma_f16_m16n8k16(o_acc[dt], pa0, pa1, pa2, pa3, b0, b1);
                }
            }
        }
        __syncthreads();
    }

    if (row_ok) {
        const float inv0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
        const float inv1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
        float* out0 = out + (static_cast<size_t>(row) * n_head + (h_base + g)) * head_dim;
        float* out1 = out + (static_cast<size_t>(row) * n_head + (h_base + g + 8)) * head_dim;
#pragma unroll
        for (int dt = 0; dt < 16; ++dt) {
            const int d_col = dt * 8 + tig * 2;
            out0[d_col]     = o_acc[dt][0] * inv0;
            out0[d_col + 1] = o_acc[dt][1] * inv0;
            out1[d_col]     = o_acc[dt][2] * inv1;
            out1[d_col + 1] = o_acc[dt][3] * inv1;
        }
    }
#else
    (void)q; (void)cache_k; (void)cache_v; (void)out; (void)d_pos;
    (void)T; (void)n_head; (void)n_kv; (void)head_dim; (void)sw_win; (void)scale;
#endif
}

__global__ void k_attn_gate(float* __restrict__ attn_out, const float* __restrict__ gate, int total) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < total) {
        const float g = gate[i];
        attn_out[i] *= 1.0f / (1.0f + expf(-g));
    }
}

__global__ void k_swiglu(const float* __restrict__ gate, const float* __restrict__ up,
                         float* __restrict__ out, int total) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < total) {
        const float g = gate[i];
        out[i] = (g / (1.0f + expf(-g))) * up[i];
    }
}

// k_swiglu straight into the tile kernels' fp16 input order.
__global__ void k_swiglu_f16_perm(const float* __restrict__ gate, const float* __restrict__ up, __half* __restrict__ dst, int total) {
    const int i = (blockIdx.x * blockDim.x + threadIdx.x) * 4;
    if (i >= total) return;
    const float4 g = *reinterpret_cast<const float4*>(gate + i), u = *reinterpret_cast<const float4*>(up + i);
    store_f16_perm(dst + i, make_float4(g.x / (1.0f + expf(-g.x)) * u.x, g.y / (1.0f + expf(-g.y)) * u.y,
                                        g.z / (1.0f + expf(-g.z)) * u.z, g.w / (1.0f + expf(-g.w)) * u.w));
}

// A draft tree's accepted path: row path[i] of the block at *d_pos becomes row i, in every layer's K and V. path rises and
// path[i] >= i, so copying in order overwrites nothing that is still needed. Grid: (layers), one thread per 4 bytes of a row.
__global__ void k_compact_kv(void* const* __restrict__ ck, void* const* __restrict__ cv, const int* __restrict__ win,
                             const int* __restrict__ d_pos, const int* __restrict__ path, int n, int stride) {
    const int l = blockIdx.x, off = threadIdx.x * 4, pos0 = *d_pos;
    if (off >= stride) return;
    for (int i = 1; i < n; ++i) {
        if (path[i] == i) continue;
        const size_t s = static_cast<size_t>(swa_slot(pos0 + path[i], win[l])) * stride + off;
        const size_t d = static_cast<size_t>(swa_slot(pos0 + i, win[l])) * stride + off;
        *reinterpret_cast<int*>(static_cast<char*>(ck[l]) + d) = *reinterpret_cast<const int*>(static_cast<const char*>(ck[l]) + s);
        *reinterpret_cast<int*>(static_cast<char*>(cv[l]) + d) = *reinterpret_cast<const int*>(static_cast<const char*>(cv[l]) + s);
    }
}
__global__ void k_compact_rows(float4* __restrict__ x, const int* __restrict__ path, int n, int row4) {
    const int e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= row4) return;
    for (int i = 1; i < n; ++i)
        if (path[i] != i) x[static_cast<size_t>(i) * row4 + e] = x[static_cast<size_t>(path[i]) * row4 + e];
}

__global__ void k_f32_to_f16(const float* __restrict__ src, __half* __restrict__ dst, int total) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < total) dst[i] = __float2half_rn(src[i]);
}

__global__ void k_f32_to_bf16(const float* __restrict__ src, __nv_bfloat16* __restrict__ dst, int total) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < total) dst[i] = __float2bfloat16_rn(src[i]);
}

__global__ void k_softcap_scale(float* __restrict__ logits, int total, float scale, float softcap) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < total) {
        float v = logits[i] * scale;
        if (softcap > 0.0f) v = softcap * tanhf(v / softcap);
        logits[i] = v;
    }
}

// Greedy argmax over vocab for T rows. Grid: (T), Block: 256
__global__ void k_argmax(const float* __restrict__ logits, int32_t* __restrict__ out_ids, int vocab) {
    const int row = blockIdx.x;
    const float* lr = logits + static_cast<size_t>(row) * vocab;
    float best_v = -1e30f;
    int best_i = 0;
    for (int i = threadIdx.x; i < vocab; i += blockDim.x) {
        const float v = lr[i];
        if (v > best_v) {
            best_v = v;
            best_i = i;
        }
    }
    __shared__ float s_val[8];
    __shared__ int s_idx[8];
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    for (int d = 16; d > 0; d >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, best_v, d);
        const int oi = __shfl_xor_sync(0xffffffffu, best_i, d);
        if (ov > best_v || (ov == best_v && oi < best_i)) {
            best_v = ov;
            best_i = oi;
        }
    }
    if (lane == 0) { s_val[warp] = best_v; s_idx[warp] = best_i; }
    __syncthreads();
    if (threadIdx.x == 0) {
        float fv = s_val[0];
        int fi = s_idx[0];
        for (int w = 1; w < 8; ++w) {
            if (s_val[w] > fv || (s_val[w] == fv && s_idx[w] < fi)) {
                fv = s_val[w];
                fi = s_idx[w];
            }
        }
        out_ids[row] = fi;
    }
}

__global__ void k_dflash_conv(const float* __restrict__ x, const float* __restrict__ delta,
                              const float* __restrict__ base, float* __restrict__ y,
                              int rows, int H, int side) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= rows * H) return;
    const int b = i / H;
    const int c = i % H;
    const float* d = delta + static_cast<size_t>(b) * 1664 + side * 832 + (c >> 4);
    const float* bk = base + side * 2 * H + c;
    const float a = (bk[0] + d[0]) * x[i];
    const float p = (b == 0) ? 0.0f : ((bk[H] + d[416]) * x[i - H]);
    y[i] = a + p;
}

// Parallel GPU temperature sampling per row (eliminates 13 MB D2H copy + CPU sort in DFlash-2 verify).
// Grid: (count), Block: 256
__global__ void k_sample_logits(const float* __restrict__ logits, int32_t* __restrict__ out_ids,
                                int vocab, float inv_temp, float min_p, uint64_t seed) {
    const int row = blockIdx.x;
    const float* lr = logits + static_cast<size_t>(row) * vocab;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    __shared__ float s_buf[8];

    // 1) Exact row max
    float mx = -1e30f;
    for (int i = tid; i < vocab; i += blockDim.x) mx = fmaxf(mx, lr[i]);
    for (int d = 16; d > 0; d >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, d));
    if (lane == 0) s_buf[warp] = mx;
    __syncthreads();
    if (tid == 0) {
        float fm = s_buf[0];
        for (int w = 1; w < 8; ++w) fm = fmaxf(fm, s_buf[w]);
        s_buf[0] = fm;
    }
    __syncthreads();
    const float row_max = s_buf[0];
    const float min_logit = (min_p > 0.0f) ? (row_max + logf(min_p) / inv_temp) : -1e30f;

    // 2) Exact sum of exp((v - max) * inv_temp)
    float sum = 0.0f;
    for (int i = tid; i < vocab; i += blockDim.x) {
        const float v = lr[i];
        if (v >= min_logit) sum += expf((v - row_max) * inv_temp);
    }
    for (int d = 16; d > 0; d >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, d);
    if (lane == 0) s_buf[warp] = sum;
    __syncthreads();
    if (tid == 0) {
        float fs = 0.0f;
        for (int w = 0; w < 8; ++w) fs += s_buf[w];
        s_buf[0] = fs;
    }
    __syncthreads();
    const float total_sum = s_buf[0];

    // 3) Deterministic SplitMix64 uniform draw in [0, total_sum)
    if (tid == 0) {
        uint64_t z = seed + static_cast<uint64_t>(row) * 0x9e3779b97f4a7c15ULL;
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        z = z ^ (z >> 31);
        const float u = static_cast<float>(z >> 40) * (1.0f / 16777216.0f);
        s_buf[1] = u * total_sum;
        s_buf[2] = 0.0f; // running prefix
    }
    __syncthreads();
    const float target = s_buf[1];

    // 4) Block-level chunked CDF scan (256 elements per step)
    __shared__ float s_chunk[256];
    __shared__ int s_done;
    if (tid == 0) s_done = 0;
    __syncthreads();

    for (int base = 0; base < vocab; base += 256) {
        const int i = base + tid;
        float w = 0.0f;
        if (i < vocab) {
            const float v = lr[i];
            if (v >= min_logit) w = expf((v - row_max) * inv_temp);
        }
        s_chunk[tid] = w;
        __syncthreads();
        if (tid == 0) {
            float acc = s_buf[2];
            for (int k = 0; k < 256; ++k) {
                acc += s_chunk[k];
                if (acc >= target && (base + k) < vocab) {
                    out_ids[row] = base + k;
                    s_done = 1;
                    break;
                }
            }
            s_buf[2] = acc;
        }
        __syncthreads();
        if (s_done) return;
    }
    if (tid == 0) out_ids[row] = 0;
}

__global__ void k_add(float* __restrict__ x, const float* __restrict__ y, int total) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < total) x[i] += y[i];
}

struct DraftCand {
    float score;
    int32_t id;
};

// Single-pass exact Top-16 per row over vocab for 15 draft rows (rows 0..14 of logits[15, vocab]).
// Uses warp-ballot threshold gating: 99.98%+ of logits skip insertion, collapsing 16 scans into 1.
// Grid: (15), Block: 256
__global__ void k_topk16(const float* __restrict__ logits, DraftCand* __restrict__ out, int vocab) {
    const int row = blockIdx.x;
    const float* lr = logits + static_cast<size_t>(row) * vocab;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;

    __shared__ DraftCand w_cand[8][16];
    if (lane < 16) w_cand[warp][lane] = {-1e30f, 0};
    __syncwarp();

    float thresh = -1e30f;
    for (int base = 0; base < vocab; base += blockDim.x) {
        const int i = base + tid;
        const float v = (i < vocab) ? lr[i] : -1e30f;
        unsigned int mask = __ballot_sync(0xffffffffu, v > thresh);
        if (mask) {
            // Drain all lanes above current warp threshold in deterministic lane order
            while (mask) {
                const int src = __ffs(mask) - 1;
                mask &= mask - 1u;
                const float cv = __shfl_sync(0xffffffffu, v, src);
                const int ci = base + warp * 32 + src;
                if (cv > thresh && lane == 0) {
                    DraftCand* wc = w_cand[warp];
                    int pos = 16;
                    while (pos > 0 && (cv > wc[pos - 1].score || (cv == wc[pos - 1].score && ci < wc[pos - 1].id))) {
                        if (pos < 16) wc[pos] = wc[pos - 1];
                        --pos;
                    }
                    if (pos < 16) wc[pos] = {cv, ci};
                }
                __syncwarp();
                thresh = __shfl_sync(0xffffffffu, w_cand[warp][15].score, 0);
            }
        }
    }
    __syncthreads();

    // Merge 8 warp-local sorted top-16 lists (128 candidates) into final top-16 using warp 0
    if (warp == 0) {
        int ptr[8];
        if (lane == 0) {
            for (int w = 0; w < 8; ++w) ptr[w] = 0;
            for (int k = 0; k < 16; ++k) {
                int bw = 0;
                DraftCand best = w_cand[0][ptr[0]];
                for (int w = 1; w < 8; ++w) {
                    const DraftCand c = w_cand[w][ptr[w]];
                    if (c.score > best.score || (c.score == best.score && c.id < best.id)) {
                        best = c;
                        bw = w;
                    }
                }
                out[row * 16 + k] = best;
                ++ptr[bw];
            }
        }
    }
}

// Top kTopN logits of each row, sorted (logit descending, then id), for host-side top-k / top-p / min-p sampling.
// out_z (with want_z): the row's sum of exp((v - max) * inv_temp) over the whole vocabulary. Grid: (rows), Block: 256.
constexpr int kTopN = 64;
__global__ void k_topn(const float* __restrict__ logits, DraftCand* __restrict__ out, float* __restrict__ out_z,
                       int vocab, float inv_temp, bool want_z) {
    const int row = blockIdx.x;
    const float* lr = logits + static_cast<size_t>(row) * vocab;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    __shared__ DraftCand w_cand[8][kTopN];
    __shared__ float s_z[8];
    __shared__ float s_max;
    for (int i = lane; i < kTopN; i += 32) w_cand[warp][i] = {-INFINITY, 0x7fffffff};
    __syncwarp();
    float thresh = -INFINITY;
    for (int base = 0; base < vocab; base += 256) {
        const int i = base + tid;
        const float v = (i < vocab) ? lr[i] : -INFINITY;
        unsigned int mask = __ballot_sync(0xffffffffu, v > thresh);
        while (mask) {
            const int src = __ffs(mask) - 1;
            mask &= mask - 1u;
            const float cv = __shfl_sync(0xffffffffu, v, src);
            const int ci = base + warp * 32 + src;
            if (lane == 0 && cv > thresh) {
                DraftCand* wc = w_cand[warp];
                int p = kTopN - 1;   // ids rise, so an equal logit stays behind the earlier one
                while (p > 0 && cv > wc[p - 1].score) { wc[p] = wc[p - 1]; --p; }
                wc[p] = {cv, ci};
            }
            __syncwarp();
            thresh = w_cand[warp][kTopN - 1].score;
        }
    }
    __syncthreads();
    if (tid == 0) {
        int ptr[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        for (int k = 0; k < kTopN; ++k) {
            int bw = -1;
            DraftCand best = {-INFINITY, 0x7fffffff};
            for (int w = 0; w < 8; ++w) {
                if (ptr[w] >= kTopN) continue;
                const DraftCand c = w_cand[w][ptr[w]];
                if (bw < 0 || c.score > best.score || (c.score == best.score && c.id < best.id)) { best = c; bw = w; }
            }
            out[static_cast<size_t>(row) * kTopN + k] = best;
            if (k == 0) s_max = best.score;
            ++ptr[bw];
        }
    }
    if (!want_z) return;
    __syncthreads();
    const float mx = s_max;
    float z = 0.0f;
    for (int i = tid; i < vocab; i += 256) z += expf((lr[i] - mx) * inv_temp);
    for (int d = 16; d > 0; d >>= 1) z += __shfl_xor_sync(0xffffffffu, z, d);
    if (lane == 0) s_z[warp] = z;
    __syncthreads();
    if (tid == 0) {
        for (int w = 1; w < 8; ++w) z += s_z[w];
        out_z[row] = z;
    }
}

// Bilinear selector scoring: Grid: (32, 15), Block: 256 (8 warps per block, 256 pairs per row)
__global__ void k_dflash_pairs(const __nv_bfloat16* __restrict__ pred_cb,
                               const __nv_bfloat16* __restrict__ succ_cb,
                               const DraftCand* __restrict__ cand,
                               const float* __restrict__ gate,
                               float* __restrict__ scores,
                               int anchor_id, int rank) {
    const int row = blockIdx.y;
    const int j = blockIdx.x * 8 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    const int pred_id = row ? cand[(row - 1) * 16 + (j >> 4)].id : anchor_id;
    const DraftCand succ = cand[row * 16 + (j & 15)];

    float v = 0.0f;
    for (int k = lane; k < rank; k += 32) {
        const float a = __bfloat162float(pred_cb[static_cast<size_t>(pred_id) * rank + k]) * gate[row * rank + k];
        v += a * __bfloat162float(succ_cb[static_cast<size_t>(succ.id) * rank + k]);
    }
    for (int d = 16; d > 0; d >>= 1) v += __shfl_xor_sync(0xffffffffu, v, d);
    if (lane == 0) scores[row * 256 + j] = succ.score + v;
}

// Parallel 16-lane argmax across each of the 15 draft rows (launch with <<<1, 32>>>).
__global__ void k_dflash_choose(const DraftCand* __restrict__ cand, const float* __restrict__ scores,
                                int32_t* __restrict__ out_ids, int anchor_id) {
    const int lane = threadIdx.x & 31;
    int last = 0;
    if (lane == 0) out_ids[0] = anchor_id;
    for (int r = 0; r < 15; ++r) {
        const float* a = scores + 256 * r + 16 * last;
        const DraftCand* c = cand + 16 * r;
        float bv = (lane < 16) ? a[lane] : -1e30f;
        int bi = (lane < 16) ? lane : 0;
        int bid = (lane < 16) ? c[lane].id : 0x7fffffff;
#pragma unroll
        for (int off = 8; off > 0; off >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, bv, off);
            const int oi = __shfl_xor_sync(0xffffffffu, bi, off);
            const int oid = __shfl_xor_sync(0xffffffffu, bid, off);
            if (ov > bv || (ov == bv && oid < bid)) {
                bv = ov; bi = oi; bid = oid;
            }
        }
        if (lane == 0) out_ids[r + 1] = bid;
        last = __shfl_sync(0xffffffffu, bi, 0);
    }
}

} // namespace strata::glimmer::kernels
