// src/ds4/ds4_exl3_stream.cuh - opt-in PP EXL3 decode streaming (DS4_EXL3_STREAM=1|2):
// The owning GPU pulls a share of its layer's missed EXL3 experts from the already-pinned
// host-RAM blob (l.hh[e][0], NH=1 contiguous layout matching l.lay) into a small VRAM staging
// buffer via SM uint4 loads (no CUDA API calls from the CPU service thread, zero deadlock risk),
// writes their device addresses into the window plan before moe_win_group, and runs them with
// the resident VRAM experts while the CPU lane computes the remaining misses in parallel.
#pragma once

#include <cstddef>
#include <cstdint>
#include <cuda_runtime.h>

#include "ds4_pdl.cuh"

namespace maya::ds4::x3s {

constexpr int kEnt = 16 * 8;   // kWin x kPicks
constexpr int kSlots = 8;      // max streamed experts per layer window
constexpr int kFlagCnt = 1;    // df[0]: broadcast pull seq; df[1]: done block counter
constexpr int kFlagTot = 2;
constexpr unsigned long long kWaitNs = 5000000000ull;

struct Pull {
    unsigned seq;
    unsigned done;
    unsigned n;
    unsigned copy;   // 1: copy into vram staging slots; 0: write host-mapped ptr in place
    unsigned long long src[kSlots];
    unsigned bytes[kSlots];
    unsigned pad[kSlots];
    signed char ent[kEnt];
    unsigned long long t_beg;
    unsigned long long t_end;
};

__device__ __forceinline__ unsigned long long clk_ns() {
#if !defined(MAYA_USE_HIP)
    unsigned long long t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    return t;
#elif defined(__GFX11__) || defined(__GFX12__)
    return (unsigned long long) wall_clock64() * 10ull;
#else
    return 0ull;
#endif
}

__device__ __forceinline__ void nap() {
#if defined(MAYA_USE_HIP)
    __builtin_amdgcn_s_sleep(4);
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    __nanosleep(256);
#endif
}

__global__ void __launch_bounds__(256) fetch_win_kernel(Pull* ring, int ring_n, unsigned seq,
                                                        unsigned* dflag, uint8_t* vram,
                                                        size_t stride, unsigned long long* wplan,
                                                        int went, unsigned* bad,
                                                        unsigned long long wait_ns) {
    __shared__ unsigned long long s_src[kSlots];
    __shared__ unsigned s_bytes[kSlots];
    __shared__ unsigned s_n;
    __shared__ unsigned s_copy;
    __shared__ int s_ok;

    const int tid = threadIdx.x;
    Pull* p = ring + (seq % (unsigned) ring_n);
    volatile Pull* vp = (volatile Pull*) p;
    volatile unsigned* df = dflag;

    if (tid == 0) {
        s_ok = 1;
        if (blockIdx.x == 0) {
            const unsigned long long t0 = clk_ns();
            const unsigned long long max_polls = wait_ns / 256ull + 1ull;
            for (unsigned long long it = 0; vp->seq != seq; ++it) {
                const unsigned long long t = clk_ns();
                if ((t0 != 0ull || t != 0ull) ? (t - t0 > wait_ns) : (it > max_polls)) {
                    s_ok = 0;
                    if (*bad == 0u)
                        printf("ds4: fetch_win TIMEOUT expect=%u got=%u rslot=%u n=%u df0=%u\n",
                               seq, vp->seq, seq % (unsigned) ring_n, vp->n, df[0]);
                    *(volatile unsigned*) bad = 1u;
                    __threadfence_system();
                    df[0] = ~seq;
                    __threadfence();
                    break;
                }
                nap();
            }
            if (s_ok) {
                __threadfence_system();
                vp->t_beg = clk_ns();
                df[0] = seq;
                __threadfence();
            }
        } else {
            while (df[0] != seq && df[0] != ~seq) nap();
            __threadfence();
            if (df[0] != seq) s_ok = 0;
        }
    }
    __syncthreads();
    if (!s_ok) return;

    if (tid == 0) {
        s_n = vp->n;
        s_copy = vp->copy;
    }
    if (tid < kSlots) {
        s_src[tid] = vp->src[tid];
        s_bytes[tid] = vp->bytes[tid];
    }
    __syncthreads();

    const unsigned n = s_n <= (unsigned) kSlots ? s_n : (unsigned) kSlots;
    if (s_copy != 0u) {
        for (unsigned i = 0; i < n; ++i) {
            if (s_src[i] == 0ull || s_bytes[i] == 0u) continue;
            const uint4* src = (const uint4*) s_src[i];
            uint4* dst = (uint4*) (vram + (size_t) i * stride);
            const size_t n16 = ((size_t) s_bytes[i] + 15u) >> 4;
            for (size_t j = (size_t) blockIdx.x * blockDim.x + tid; j < n16;
                 j += (size_t) gridDim.x * blockDim.x) {
                dst[j] = src[j];
            }
        }
    }
    __syncthreads();

    if (tid == 0) {
        __threadfence();
        if (atomicAdd(&dflag[kFlagCnt], 1u) == gridDim.x - 1) {
            dflag[kFlagCnt] = 0u;
            vp->t_end = clk_ns();
            __threadfence_system();
            vp->done = seq;
            __threadfence_system();
        }
    }
    if (blockIdx.x == 0 && n > 0u) {
        for (int e = tid; e < went; e += blockDim.x) {
            const int sl = (int) vp->ent[e];
            if (sl >= 0 && sl < (int) n && s_src[sl] != 0ull) {
                wplan[e] = s_copy != 0u
                               ? (unsigned long long) (vram + (size_t) sl * stride)
                               : s_src[sl];
            }
        }
    }
}

inline void fetch_win(Pull* ring, int ring_n, unsigned seq, unsigned* dflag, uint8_t* vram,
                      size_t stride, unsigned long long* wplan, int T, int blocks,
                      unsigned* bad, cudaStream_t s, unsigned long long wait_ns = kWaitNs) {
    graphs::Dyn dyn;
    raw_launch(fetch_win_kernel, blocks, 256, 0, s, ring, ring_n, seq, dflag, vram, stride,
               wplan, T * 8, bad, wait_ns);
}

// Lock-free enqueue-stream peer protocol for DS4_EXL3_STREAM=2:
// forward_layer enqueues peer_pull_ring -> moe_win_group -> win_experts -> peer_push_ring on each
// idle peer GPU's non-blocking stream (single-threaded CUDA API submission, zero deadlocks).
// serve_lane fills PeerPull[seq % kRing] (pure host memory writes + release fence) BEFORE running
// cpu_experts, and waits on *hdone == seq after cpu_experts finishes.
struct PeerPull {
    unsigned seq;
    unsigned n_ex;
    unsigned bytes;
    unsigned T;
    unsigned long long src[2];
    unsigned long long plan_h[kEnt];
    float rw_h[kEnt];
    const float* x_host;
    unsigned long long t_beg;
    unsigned long long t_end;
};

__global__ void __launch_bounds__(256) peer_pull_ring_kernel(PeerPull* ring, int ring_n, unsigned seq,
                                                             unsigned* dflag, uint8_t* pvram,
                                                             size_t stride, float* x_dev,
                                                             int D, int max_dim,
                                                             unsigned long long* plan_dev,
                                                             float* rw_dev, unsigned* bad,
                                                             unsigned long long wait_ns) {
    __shared__ unsigned long long s_src[2];
    __shared__ unsigned s_n, s_bytes, s_T;
    __shared__ const float* s_x;
    __shared__ int s_ok;

    const int tid = threadIdx.x;
    PeerPull* p = ring + (seq % (unsigned) ring_n);
    volatile PeerPull* vp = (volatile PeerPull*) p;
    volatile unsigned* df = dflag;

    if (tid == 0) {
        s_ok = 1;
        if (blockIdx.x == 0) {
            const unsigned long long t0 = clk_ns();
            const unsigned long long max_polls = wait_ns / 256ull + 1ull;
            for (unsigned long long it = 0; vp->seq != seq; ++it) {
                const unsigned long long t = clk_ns();
                if ((t0 != 0ull || t != 0ull) ? (t - t0 > wait_ns) : (it > max_polls)) {
                    s_ok = 0;
                    if (*bad == 0u)
                        *(volatile unsigned*) bad = (seq << 16) | (vp->seq & 0xFFFFu) | 0x80000000u;
                    __threadfence_system();
                    df[0] = ~seq;
                    __threadfence();
                    break;
                }
                nap();
            }
            if (s_ok) {
                __threadfence_system();
                vp->t_beg = clk_ns();
                df[0] = seq;
                __threadfence();
            }
        } else {
            while (df[0] != seq && df[0] != ~seq) nap();
            __threadfence();
            if (df[0] != seq) s_ok = 0;
        }
    }
    __syncthreads();
    if (!s_ok) return;

    if (tid == 0) {
        s_n = vp->n_ex;
        s_bytes = vp->bytes;
        s_T = vp->T;
        s_src[0] = vp->src[0];
        s_src[1] = vp->src[1];
        s_x = (const float*) vp->x_host;
    }
    __syncthreads();

    const size_t gid = (size_t) blockIdx.x * blockDim.x + tid;
    const size_t gstr = (size_t) gridDim.x * blockDim.x;
    const size_t ne = (size_t) s_T * 8u;
    if (s_n == 0u) {
        for (size_t j = gid; j < ne; j += gstr) plan_dev[j] = 0ull;
        return;
    }
    for (unsigned i = 0; i < s_n && i < 2u; ++i) {
        if (s_src[i] == 0ull || s_bytes == 0u) continue;
        const uint4* s4 = (const uint4*) s_src[i];
        uint4* d4 = (uint4*) (pvram + (size_t) i * stride);
        const size_t n16 = ((size_t) s_bytes + 15u) >> 4;
        for (size_t j = gid; j < n16; j += gstr) d4[j] = s4[j];
    }
    if (s_x != nullptr) {
        const size_t d4n = (size_t) D >> 2;
        for (unsigned t = 0; t < s_T; ++t) {
            const float4* sx = (const float4*) (s_x + (size_t) t * (size_t) max_dim);
            float4* dx = (float4*) (x_dev + (size_t) t * (size_t) D);
            for (size_t j = gid; j < d4n; j += gstr) dx[j] = sx[j];
        }
    }
    for (size_t j = gid; j < ne; j += gstr) {
        plan_dev[j] = vp->plan_h[j];
        rw_dev[j] = vp->rw_h[j];
    }
}

__global__ void __launch_bounds__(256) peer_push_ring_kernel(PeerPull* ring, int ring_n, unsigned seq,
                                                             const float* out_dev, float* out_pin,
                                                             int D, unsigned* hdone, unsigned* cnt) {
    const int tid = threadIdx.x;
    PeerPull* p = ring + (seq % (unsigned) ring_n);
    volatile PeerPull* vp = (volatile PeerPull*) p;
    const unsigned n_ex = vp->n_ex;
    const unsigned T = vp->T;
    if (n_ex > 0u) {
        const size_t n4 = ((size_t) T * (size_t) D) >> 2;
        const float4* s4 = (const float4*) out_dev;
        float4* d4 = (float4*) out_pin;
        for (size_t j = (size_t) blockIdx.x * blockDim.x + tid; j < n4;
             j += (size_t) gridDim.x * blockDim.x) {
            d4[j] = s4[j];
        }
    }
    __syncthreads();
    if (tid == 0) {
        __threadfence_system();
        if (atomicAdd(cnt, 1u) == gridDim.x - 1) {
            *cnt = 0u;
            vp->t_end = clk_ns();
            __threadfence_system();
            *(volatile unsigned*) hdone = seq;
            __threadfence_system();
        }
    }
}

}  // namespace maya::ds4::x3s
