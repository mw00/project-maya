// src/ds4/ds4_tps.cuh - MAYA_DS4_TPS: a tensor-parallel pair's GPUs take part of the CPU lane's routed experts in decode.
// A layer's expert that VRAM does not hold sits in pinned host memory as each member's GPU-ready part
// (DS4_EXL3_PACKED_HOST's slots: member m's at hh[e][0] + m hblob); the service thread hands some of a request's
// CPU-lane experts to the pair (its split, before the CPU lane starts on the rest) and publishes, a member each, where
// every streamed pick's part lies.  Each member's take (below) waits for its publication and puts those addresses into
// its plan; the window's expert kernels then read the parts in place over the member's own link, as they would read a
// VRAM expert, and the pair's all-reduce sums the two halves.  The host only writes flags and addresses (no GPU call
// while the devices wait on it).  Included by ds4_model.cu alone (its one translation unit), and the tests.
#pragma once

#include <cstdint>
#include <cuda_runtime.h>

namespace maya::ds4::tps {

constexpr int kEnt = 16 * 8;   // a window's plan entries (kWin x kPicks): entry t * 8 + i
/// A member's publication for one request (host-mapped, a ring by seq): src[e] = where entry e's part lies when that
/// pick streams (0: it does not - VRAM's, the CPU lane's, or no pick); seq written last, after a release fence.
struct Pull {
    unsigned seq;
    unsigned pad[3];
    unsigned long long src[kEnt];
};
/// how long a take waits for its publication before it gives up (the window then goes without the streamed picks -
/// wrong sums, so the host stops streaming once it sees the flag move)
constexpr unsigned long long kWaitNs = 5000000000ull;

// the device's clock in ns (NVIDIA's globaltimer; HIP's wall clock, 100 MHz on gfx11/gfx12); 0 elsewhere - the wait
// then counts its polls instead (one a ~256 ns nap)
__device__ __forceinline__ unsigned long long take_clock() {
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

// (AMD's __nanosleep is hip_compat's s_sleep; the Intel copy's, a no-op)
__device__ __forceinline__ void take_nap() {
#if defined(MAYA_USE_HIP) || (defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700)
    __nanosleep(256);
#endif
}

// one block of kEnt threads, a thread an entry.  No entry of the plan's T x k left to the host (every pick in VRAM):
// nothing streams, no wait (the host publishes all the same, unread).  Else thread 0 waits for the publication (at
// most wait_ns: then *bad is raised and the plan left as it is), then each such entry takes its address when it streams
__global__ void __launch_bounds__(kEnt) take_kernel(const Pull* ring, int ring_n, unsigned seq,
                                                     unsigned long long* plan, int T, int k, unsigned* bad,
                                                     unsigned long long wait_ns) {
    __shared__ int any, ok;
    const int e = threadIdx.x;
    if (e == 0) any = 0, ok = 1;
    __syncthreads();
    const bool host = e < T * 8 && (e & 7) < k && plan[e] == 0ull;
    if (host) any = 1;
    __syncthreads();
    if (!any) return;
    const Pull* p = ring + (seq % (unsigned) ring_n);
    if (e == 0) {
        const unsigned long long t0 = take_clock();
        const unsigned long long max_polls = wait_ns / 256ull + 1ull;
        for (unsigned long long n = 0; *(volatile const unsigned*) &p->seq != seq; ++n) {
            const unsigned long long t = take_clock();
            if ((t0 != 0ull || t != 0ull) ? t - t0 > wait_ns : n > max_polls) {
                ok = 0;   // (a flag, not a count: no atomics on host memory over the link)
                *(volatile unsigned*) bad = *(volatile unsigned*) bad + 1u;
                __threadfence_system();
                break;
            }
            take_nap();
        }
        __threadfence_system();
    }
    __syncthreads();
    if (!ok || !host) return;
    const unsigned long long a = ((volatile const unsigned long long*) p->src)[e];
    if (a != 0ull) plan[e] = a;
}

inline void take(const Pull* ring, int ring_n, unsigned seq, unsigned long long* plan, int T, int k, unsigned* bad,
                 cudaStream_t s, unsigned long long wait_ns = kWaitNs) {
    take_kernel<<<1, kEnt, 0, s>>>(ring, ring_n, seq, plan, T, k, bad, wait_ns);
}

}  // namespace maya::ds4::tps
