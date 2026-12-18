// src/kernels/cuda/glm_hip_hc.cu - HIP-only 2-pass barrier-free mHC kernels (100% HIP-graph capturable).
// Matches hc3_block's 32x128 summation order without hipLaunchCooperativeKernel or global spin barriers.
#if defined(MAYA_USE_HIP)

#include "maya/kernels/glm_hip_hc.hpp"

#include <cuda_fp16.h>
#include <cstdlib>

namespace maya::kernels::glm_hip_hc {
namespace {

constexpr int kHc = 4;
constexpr int kMix = 24;
constexpr int kEb = 128;      // 4096 / 32
constexpr int kBlocks = 32;   // 32 blocks per row

struct block_q8_1_hc {
    __half2 ds;
    int8_t qs[32];
};
static_assert(sizeof(block_q8_1_hc) == 36, "block_q8_1 size");

struct HcBatchHip {
    glmf::HcArgs a[glmf::kMaxMvNt];
};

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

__device__ __forceinline__ float block_sum_256(float v, float* sred) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    v = warp_sum(v);
    if (lane == 0) sred[warp] = v;
    __syncthreads();
    v = warp == 0 ? (lane < 8 ? sred[lane] : 0.0f) : 0.0f;
    if (warp == 0) v = warp_sum(v);
    return v;
}

__device__ __forceinline__ float dsigmoid(float x) { return 1.0f / (1.0f + __expf(-x)); }

__device__ __forceinline__ void q8_1_store_warp(float v, block_q8_1_hc* dst, int lane) {
    const float amax = warp_max(fabsf(v));
    const float sum = warp_sum(v);
    const float d = fminf(amax / 127.0f, 65504.0f);
    const int8_t q = amax == 0.0f ? 0 : (int8_t) fmaxf(-127.0f, fminf(127.0f, roundf(v / d)));
    dst->qs[lane] = q;
    if (lane == 0) dst->ds = make_half2(d, fmaxf(-65504.0f, fminf(65504.0f, sum)));
}

// Pass 1: dim3(32, n), 256 threads. Writes R_new (if block_out != nullptr) and 25x32 partials in a.part.
__global__ void __launch_bounds__(256) hc_hip_p1_kernel(const HcBatchHip batch) {
    const glmf::HcArgs& a = batch.a[blockIdx.y];
    const int n_embd = a.n_embd;
    const int b = blockIdx.x, e0 = b * kEb;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    __shared__ float sR[kHc][kEb];
    __shared__ float sred[8];

    uint2 wv[3][4];
#pragma unroll
    for (int r = 0; r < 3; ++r) {
        const int m = warp + 8 * r;
        const uint16_t* wr = a.w_fn + (size_t) m * ((size_t) kHc * n_embd) + e0 + 4 * lane;
#pragma unroll
        for (int d = 0; d < 4; ++d) wv[r][d] = *(const uint2*) (wr + (size_t) d * n_embd);
    }

    float ss = 0.0f;
    for (int i = tid; i < kHc * kEb; i += 256) {
        const int d = i / kEb, j = i - d * kEb, e = e0 + j;
        float r;
        if (a.block_out != nullptr) {
            r = a.block_out[e] * a.post_in[d];
#pragma unroll
            for (int s = 0; s < kHc; ++s) r += a.comb_in[d * kHc + s] * a.R_old[(size_t) s * n_embd + e];
            a.R_new[(size_t) d * n_embd + e] = r;
        } else {
            r = a.R_old[(size_t) d * n_embd + e];
        }
        sR[d][j] = r;
        ss += r * r;
    }
    __syncthreads();

    float* part = a.part;
#pragma unroll
    for (int r = 0; r < 3; ++r) {
        const int m = warp + 8 * r;
        float acc = 0.0f;
#pragma unroll
        for (int d = 0; d < 4; ++d) {
            const uint2 w = wv[r][d];
            const float* x = &sR[d][4 * lane];
            acc += __uint_as_float(w.x << 16) * x[0] + __uint_as_float(w.x & 0xffff0000u) * x[1] +
                   __uint_as_float(w.y << 16) * x[2] + __uint_as_float(w.y & 0xffff0000u) * x[3];
        }
        acc = warp_sum(acc);
        if (lane == 0) part[(size_t) m * kBlocks + b] = acc;
    }
    ss = block_sum_256(ss, sred);
    if (tid == 0) part[(size_t) kMix * kBlocks + b] = ss;
}

// Pass 2: dim3(1, n), 1024 threads (32 warps). Reduces partials, computes pre/post/comb, mixes R, norms & quantizes.
__global__ void __launch_bounds__(1024) hc_hip_p2_kernel(const HcBatchHip batch) {
    const glmf::HcArgs& a = batch.a[blockIdx.y];
    const int n_embd = a.n_embd;   // 4096
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    __shared__ float smix[kMix + 1];
    __shared__ float s_pre[kHc];
    __shared__ float sred[32];
    __shared__ float s_inv2;

    if (warp <= kMix) {
        const float v = warp_sum(a.part[(size_t) warp * kBlocks + lane]);
        if (lane == 0) smix[warp] = v;
    }
    __syncthreads();

    if (warp == 0 && lane < kHc) {
        const float inv = rsqrtf(smix[kMix] / (float) (kHc * n_embd) + a.norm_eps);
        const float pre_v = dsigmoid(smix[lane] * inv * a.w_scale[0] + a.w_base[lane]) + a.hc_eps;
        s_pre[lane] = pre_v;
        a.pre[lane] = pre_v;
    } else if (warp == 1) {
        const float inv = rsqrtf(smix[kMix] / (float) (kHc * n_embd) + a.norm_eps);
        if (lane < kHc)
            a.post[lane] = 2.0f * dsigmoid(smix[kHc + lane] * inv * a.w_scale[1] + a.w_base[kHc + lane]);
        const int l = lane & 15, d = l >> 2, s = l & 3;
        float c = smix[2 * kHc + d + kHc * s] * inv * a.w_scale[2] + a.w_base[2 * kHc + d + kHc * s];
        float mx = fmaxf(c, __shfl_xor_sync(0xffffffffu, c, 4));
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 8));
        const float ex = __expf(c - mx);
        float den = ex + __shfl_xor_sync(0xffffffffu, ex, 4);
        den += __shfl_xor_sync(0xffffffffu, den, 8);
        c = ex / den + a.hc_eps;
        {
            float sm = c + __shfl_xor_sync(0xffffffffu, c, 1);
            sm += __shfl_xor_sync(0xffffffffu, sm, 2);
            c = c / (a.hc_eps + sm);
        }
        for (int it = 1; it < a.iters; ++it) {
            float sm = c + __shfl_xor_sync(0xffffffffu, c, 4);
            sm += __shfl_xor_sync(0xffffffffu, sm, 8);
            c = c / (a.hc_eps + sm);
            sm = c + __shfl_xor_sync(0xffffffffu, c, 1);
            sm += __shfl_xor_sync(0xffffffffu, sm, 2);
            c = c / (a.hc_eps + sm);
        }
        if (lane < 16) a.comb[d * kHc + s] = c;
    }
    __syncthreads();

    const float p0 = s_pre[0], p1 = s_pre[1], p2 = s_pre[2], p3 = s_pre[3];
    const float* Rsrc = a.block_out != nullptr ? a.R_new : a.R_old;
    float mv[4];
    float sg[4];
#pragma unroll
    for (int g = 0; g < 4; ++g) {
        const int e = warp * kEb + g * 32 + lane;
        const float acc = p0 * Rsrc[e] + p1 * Rsrc[(size_t) n_embd + e] +
                          p2 * Rsrc[(size_t) 2 * n_embd + e] + p3 * Rsrc[(size_t) 3 * n_embd + e];
        mv[g] = acc;
        sg[g] = warp_sum(acc * acc);
    }
    if (lane == 0) sred[warp] = (sg[0] + sg[2]) + (sg[1] + sg[3]);
    __syncthreads();
    if (warp == 0) {
        const float tot = warp_sum(sred[lane]);
        if (lane == 0) s_inv2 = rsqrtf(tot / (float) n_embd + a.norm_eps);
    }
    __syncthreads();

    const float inv2 = s_inv2;
    auto* xq = (block_q8_1_hc*) a.xq;
#pragma unroll
    for (int g = 0; g < 4; ++g) {
        const int e = warp * kEb + g * 32 + lane;
        const float xv = mv[g] * inv2 * a.norm_w[e];
        a.x[e] = xv;
        q8_1_store_warp(xv, xq + (e >> 5), lane);
    }
}

} // namespace

bool enabled() {
    static const bool on = [] {
        const char* v = std::getenv("MAYA_GLM_HIP_HC2P");
        return v == nullptr || std::atoi(v) != 0;
    }();
    return on;
}

bool hc_rows(const glmf::HcArgs* a, int n, cudaStream_t s) {
    if (!enabled() || n <= 0 || n > glmf::kMaxMvNt || a[0].n_embd != 4096) return false;
    HcBatchHip b;
    for (int i = 0; i < n; ++i) b.a[i] = a[i];
    hc_hip_p1_kernel<<<dim3(kBlocks, (unsigned) n), 256, 0, s>>>(b);
    hc_hip_p2_kernel<<<dim3(1, (unsigned) n), 1024, 0, s>>>(b);
    return true;
}

bool hc(const glmf::HcArgs& a, cudaStream_t s) {
    return glm_hip_hc::hc_rows(&a, 1, s);
}

} // namespace maya::kernels::glm_hip_hc

#endif // MAYA_USE_HIP
