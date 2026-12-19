// src/platform/sycl_glm_hc_wide.cpp - Intel GPUs: hc()'s hyper-connections in three wide launches, the SAME sums.
//
// hc_kernel - the mHC read: the gates and the Sinkhorn, the mixed stream, its norm and its q8_1 - is written to need
// no grid barrier: thirty-two blocks make the partial sums, then the last one to arrive finishes the rest alone.  That
// tail is one block's: a thread mixes the elements e = t, t + 256, .. in sixteen rounds of four uncached loads, a block
// reduction, and sixteen more rounds for x and its q8_1.  The engine's quick forms (hc2, hc3) spread that tail over the
// blocks behind two grid barriers; they need a cooperative launch, which this route has none of (hc_mode answers 1), so
// hc_kernel runs every time.
//
// Here the two barriers are launch boundaries and every sum is hc_kernel's own; what is not its own is only when a load
// is issued - a lane's loads of a loop go out together, and the adds keep their order:
//   hcw_part    hc_kernel's first part: a block a chunk of 512 of the flattened streams - the new residual, the 24
//               partial dots, the sum of squares - into a.part[b * 25 + .]; a lane loads its sixteen weights of a row
//               before it adds them.
//   hcw_gates   eight blocks, one for a warp of the tail's threads.  Each sums a.part's columns as the tail does (25
//               sums in order, the same in every block) and takes pre in its first warp (the first block leaves it in
//               the scratch); then its 256 threads mix its warp of threads' elements (two a thread, the four values
//               loaded first); lane j of that warp adds its thread's squares in order, and the butterfly (16, 8, 4,
//               2, 1) gives what block_sum's first stage gives for that warp.  Eight words, and pre, in a scratch a card.
//   hcw_x       thirty-two blocks of 128 elements: each adds the eight warp sums in order (block_sum's second stage),
//               takes the norm, mixes its elements again (pre from the scratch), and writes x and its q8_1; the first
//               block takes the gates again, post and the Sinkhorn included, and writes pre, post and comb.
// tests/sycl_hc_wide_parity.cpp holds the bits: hc_kernel and the three launches from the same inputs.
//
// Alone on an Arc Pro B60, launches back to back behind a kernel that spins, thirty calls a batch, the least of five:
//   n_embd 4096: hc_kernel 36.4 us on the x8 card and 36.8 on the x4 one, the three launches 12.7 and 12.6
//   n_embd 2048: hc_kernel 25.8 us on the x4 card, the three launches 12.0
// (three empty launches back to back: 1.9 us).  The first form, the kernel's first part unchanged: 28.1 and 28.4 -
// a lane's loads of a row went out one after another on a card that executes in order.
//
// MAYA_GLM_INTEL_HC_WIDE=1 asks for it.  Off by default.  The door (hc_wide) is asked in the engine's hc() in front of
// the launcher's kernel (tools/intel_src_pass.py, LINE_PATCH) and takes n_embd a multiple of 256 up to 4096 (the
// tail's: 256 threads, 16 elements a thread at most); any other stays with hc_kernel.  A launch that is refused hands
// the call to hc_kernel: post and comb may be post_in and comb_in, which hc_kernel reads, so they are written by the
// third launch only.  hc_wide_forced() is the door without the setting, for the test.  Compiled only by the Intel
// targets (CMakeLists.txt, MAYA_ENABLE_SYCL).
#include <sycl/sycl.hpp>

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include "maya/kernels/glm_fast.hpp"

#define GGML_COMMON_DECL_CUDA
#define GGML_COMMON_IMPL_CUDA
#include "ggml-common.h"

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace maya::sycl_compat::glm {
namespace {

using maya::kernels::glmf::HcArgs;

constexpr int kHc = 4, kChunk = 512, kThreads = 256, kMix = 24, kEmb = 128, kMaxEmb = 4096;
constexpr int kWarps = kThreads / 32, kRows = kMix / kWarps, kSteps = kChunk / 32, kChunks = kHc * kMaxEmb / kChunk;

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

__device__ __forceinline__ float block_sum(float v, float* sh) {
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5, nw = blockDim.x >> 5;
    v = warp_sum(v);
    __syncthreads();
    if (lane == 0) sh[w] = v;
    __syncthreads();
    float t = 0.0f;
    for (int i = 0; i < nw; ++i) t += sh[i];
    return t;
}

__device__ __forceinline__ void q8_1_store_warp(float v, block_q8_1* dst, int lane) {
    const float amax = warp_max(fabsf(v));
    const float sum = warp_sum(v);
    const float d = fminf(amax / 127.0f, 65504.0f);
    const int8_t q = amax == 0.0f ? 0 : (int8_t) fmaxf(-127.0f, fminf(127.0f, roundf(v / d)));
    dst->qs[lane] = q;
    if (lane == 0) dst->ds = make_half2(d, fmaxf(-65504.0f, fminf(65504.0f, sum)));
}

__device__ __forceinline__ float dsigmoid(float x) { return 1.0f / (1.0f + __expf(-x)); }
__device__ __forceinline__ float bf(uint16_t v) { return __uint_as_float((uint32_t) v << 16); }

// hc_kernel's tail up to its gates, for every block alike: the 25 totals of a.part (25 sums in order, their values
// loaded first), then in the first warp pre - and, where Comb, post and the Sinkhorn over comb's columns and rows;
// pre lands in s_pre, and where !Comb the first block leaves it in ws past the warp sums (nothing of hc_kernel's own
// buffers is written before the third launch); with Comb the three gates are written
template <bool Comb>
__device__ __forceinline__ void gates(const HcArgs& a, float* ws, float* smix, float* s_pre) {
    const int hc = 4;
    const int hc_dim = hc * a.n_embd;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    if (tid < kMix + 1) {
        const int nb = hc_dim / kChunk;
        float p[kChunks];
#pragma unroll
        for (int k = 0; k < kChunks; ++k)
            if (k < nb) p[k] = __ldcg(&a.part[(size_t) k * 25 + tid]);
        float acc = 0.0f;
#pragma unroll
        for (int k = 0; k < kChunks; ++k)
            if (k < nb) acc += p[k];
        smix[tid] = acc;
    }
    __syncthreads();
    const float inv = rsqrtf(smix[24] / (float) hc_dim + a.norm_eps);
    if (warp == 0) {
        if (lane < hc) {
            const float pre_v = dsigmoid(smix[lane] * inv * a.w_scale[0] + a.w_base[lane]) + a.hc_eps;
            s_pre[lane] = pre_v;
            if (!Comb) {
                if (blockIdx.x == 0) ws[kWarps + lane] = pre_v;
            } else {
                const float post_v = 2.0f * dsigmoid(smix[hc + lane] * inv * a.w_scale[1] + a.w_base[hc + lane]);
                a.pre[lane] = pre_v;
                a.post[lane] = post_v;
            }
        }
        if (Comb) {
            // comb[d][s] on lane d*4 + s (lanes 0..15); lanes 16..31 shadow harmlessly
            const int l = lane & 15, d = l >> 2, s = l & 3;
            float c = smix[2 * hc + d + hc * s] * inv * a.w_scale[2] + a.w_base[2 * hc + d + hc * s];
            // softmax over dst (d) per column s: lanes sharing s differ in bits 2..3
            float mx = fmaxf(c, __shfl_xor_sync(0xffffffffu, c, 4));
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 8));
            const float ex = __expf(c - mx);
            float den = ex + __shfl_xor_sync(0xffffffffu, ex, 4);
            den += __shfl_xor_sync(0xffffffffu, den, 8);
            c = ex / den + a.hc_eps;
            // dst-normalise: sum over s (bits 0..1); src-normalise: sum over d (bits 2..3)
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
            if (lane < 16) a.comb[d * hc + s] = c;
        }
    }
    __syncthreads();
}

__global__ void hcw_part(const HcArgs a) {
    const int hc = 4;
    const int n_embd = a.n_embd;
    const int hc_dim = hc * n_embd;
    const int b = blockIdx.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    MAYA_SHARED(float, sR, kChunk);
    MAYA_SHARED(float, sred, 32);
    MAYA_SHARED(float, spart, kMix);
    float ss = 0.0f;
#pragma unroll
    for (int t = 0; t < kChunk / kThreads; ++t) {
        const int i = tid + kThreads * t;
        const int idx = b * kChunk + i;
        float r;
        if (a.block_out != nullptr) {
            const int d = idx / n_embd, e = idx - d * n_embd;
            r = a.block_out[e] * a.post_in[d];
#pragma unroll
            for (int s = 0; s < hc; ++s) r += a.comb_in[d * hc + s] * a.R_old[s * n_embd + e];
            a.R_new[idx] = r;
        } else {
            r = a.R_old[idx];
        }
        sR[i] = r;
        ss += r * r;
    }
    __syncthreads();
#pragma unroll
    for (int row = 0; row < kRows; ++row) {   // the warp's rows: m = warp, warp + 8, warp + 16
        const int m = warp + kWarps * row;
        const uint16_t* wr = a.w_fn + (size_t) m * hc_dim + (size_t) b * kChunk;
        float w[kSteps], v[kSteps];
#pragma unroll
        for (int k = 0; k < kSteps; ++k) {
            const int i = lane + 32 * k;
            w[k] = bf(wr[i]);
            v[k] = sR[i];
        }
        float acc = 0.0f;
#pragma unroll
        for (int k = 0; k < kSteps; ++k) acc += v[k] * w[k];
        acc = warp_sum(acc);
        if (lane == 0) spart[m] = acc;
    }
    ss = block_sum(ss, sred);
    if (tid < kMix) a.part[(size_t) b * 25 + tid] = spart[tid];
    if (tid == 0) a.part[(size_t) b * 25 + 24] = ss;
}

// block b = warp b of the tail's threads: thread (lane, warp) takes their elements e = 32 b + lane + 256 (warp + 8 i)
__global__ void hcw_gates(const HcArgs a, float* ws) {
    const int hc = 4;
    const int n_embd = a.n_embd;
    const int b = blockIdx.x, lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    MAYA_SHARED(float, smix, kMix + 1);
    MAYA_SHARED(float, s_pre, 4);
    MAYA_SHARED(float, sq, 32 * 16);
    gates<false>(a, ws, smix, s_pre);
    const float* Rn = a.block_out != nullptr ? a.R_new : a.R_old;
    const int nk = n_embd / kThreads;
    for (int k = warp; k < nk; k += kWarps) {
        const int e = 32 * b + lane + kThreads * k;
        float r[4];
#pragma unroll
        for (int s = 0; s < hc; ++s) r[s] = __ldcg(&Rn[s * n_embd + e]);
        float acc = 0.0f;
#pragma unroll
        for (int s = 0; s < hc; ++s) acc += s_pre[s] * r[s];
        sq[lane * 16 + k] = acc * acc;
    }
    __syncthreads();
    if (warp == 0) {
        float p = 0.0f;
        for (int k = 0; k < nk; ++k) p += sq[lane * 16 + k];
        p = warp_sum(p);
        if (lane == 0) ws[b] = p;
    }
}

// block b: the elements [128 b, 128 b + 128) by its first four warps, 32 consecutive each
__global__ void hcw_x(const HcArgs a, float* ws) {
    const int hc = 4;
    const int n_embd = a.n_embd;
    const int b = blockIdx.x, tid = threadIdx.x, lane = tid & 31;
    if (b == 0) {
        MAYA_SHARED(float, smix, kMix + 1);
        MAYA_SHARED(float, s_pre, 4);
        gates<true>(a, ws, smix, s_pre);
    }
    float ss2 = 0.0f;
    for (int w = 0; w < kWarps; ++w) ss2 += ws[w];
    const float inv2 = rsqrtf(ss2 / (float) n_embd + a.norm_eps);
    if (tid < kEmb) {
        const float* Rn = a.block_out != nullptr ? a.R_new : a.R_old;
        const int e = b * kEmb + tid;
        float r[4], g[4];
#pragma unroll
        for (int s = 0; s < hc; ++s) {
            r[s] = __ldcg(&Rn[s * n_embd + e]);
            g[s] = ws[kWarps + s];
        }
        float acc = 0.0f;
#pragma unroll
        for (int s = 0; s < hc; ++s) acc += g[s] * r[s];
        const float xv = acc * inv2 * a.norm_w[e];
        a.x[e] = xv;
        q8_1_store_warp(xv, (block_q8_1*) a.xq + e / 32, lane);
    }
}

struct Scratch {
    float* ws = nullptr;
    cudaStream_t last = nullptr;
};
// the eight warp sums and pre, in the current card's memory (a card's stream reaches no other card's); one scratch a
// card - a launch on another stream waits for the stream that used it last
Scratch& scratch() {
    static Scratch tab[8];
    int d = 0;
    cudaGetDevice(&d);
    return tab[d >= 0 && d < 8 ? d : 0];
}

int mode() {   // MAYA_GLM_INTEL_HC_WIDE: 0 off (default), 1 the three launches
    static const int m = [] {
        const char* e = std::getenv("MAYA_GLM_INTEL_HC_WIDE");
        return e != nullptr && std::atoi(e) != 0 ? 1 : 0;
    }();
    return m;
}

bool takes(const HcArgs& a) { return a.n_embd > 0 && a.n_embd <= kMaxEmb && a.n_embd % kThreads == 0; }

bool run(const HcArgs* ap, cudaStream_t s) {
    if (!takes(*ap)) return false;
    const HcArgs a = *ap;
    Scratch& sc = scratch();
    if (sc.last != nullptr && sc.last != s) cudaStreamSynchronize(sc.last);
    if (sc.ws == nullptr) {
        float* p = nullptr;
        if (cudaMalloc((void**) &p, (kWarps + kHc) * sizeof(float)) != cudaSuccess) {
            cudaGetLastError();
            static std::atomic<bool> said{false};
            if (!said.exchange(true))
                std::fprintf(stderr, "maya (Intel): no memory on the card for the hyper-connections' warp sums - hc()'s "
                                     "own kernel runs\n");
            return false;
        }
        sc.ws = p;
    }
    sc.last = s;
    const int nb = kHc * a.n_embd / kChunk;
    try {
        MAYA_LAUNCH(dim3(nb), dim3(kThreads), s, hcw_part)(a);
        MAYA_LAUNCH(dim3(kThreads / 32), dim3(kThreads), s, hcw_gates)(a, sc.ws);
        MAYA_LAUNCH(dim3(nb), dim3(kThreads), s, hcw_x)(a, sc.ws);
    } catch (const sycl::exception& x) {
        std::fprintf(stderr, "maya (Intel): a launch of the hyper-connections failed (%s) - hc()'s own kernel runs\n",
                     x.what());
        return false;
    }
    return true;
}

}  // namespace

// hc()'s call through the three launches; false: not taken - the caller launches hc_kernel (tools/intel_src_pass.py,
// LINE_PATCH).  MAYA_GLM_INTEL_HC_WIDE, read once.
bool hc_wide(const HcArgs* a, cudaStream_t s) {
    return mode() != 0 && run(a, s);
}

// the door without its setting, for tests/sycl_hc_wide_parity.cpp
bool hc_wide_forced(const HcArgs* a, cudaStream_t s) {
    return run(a, s);
}

}  // namespace maya::sycl_compat::glm
