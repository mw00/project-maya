// src/ds4/ds4_tps.cuh - MAYA_DS4_TPS: a tensor-parallel pair's GPUs take part of the CPU lane's routed experts in decode.
// A layer's expert that VRAM does not hold sits in pinned host memory as each member's GPU-ready part
// (DS4_EXL3_PACKED_HOST's slots: member m's at hh[e][0] + m hblob); the service thread hands some of a request's
// CPU-lane experts to the pair (its split, before the CPU lane starts on the rest) and publishes, a member each, where
// every streamed pick's part lies.  Each member's take (below) waits for its publication and puts those addresses into
// its plan; the window's expert kernels then read the parts in place over the member's own link, as they would read a
// VRAM expert, and the pair's all-reduce sums the two halves.  The host only writes flags and addresses (no GPU call
// while the devices wait on it).  Included by ds4_model.cu alone (its one translation unit), and the tests.
// A GGUF's experts have no such parts: a copy in RAM is the whole expert as the file holds it, and a member's part of it
// is a run of the gate's and the up's rows and a few blocks of every row of the down.  There the take also hands the
// device the streamed experts' copies, and part_fetch (below) gathers the member's part of each into a staging slot, laid
// out as the member's VRAM slots - the addresses the plan took - so the window's kernels read them as VRAM experts.
#pragma once

#include <cstdint>
#include <cuda_runtime.h>

namespace maya::ds4::tps {

constexpr int kEnt = 16 * 8;   // a window's plan entries (kWin x kPicks): entry t * 8 + i
/// A member's publication for one request (host-mapped, a ring by seq): src[e] = where entry e's part lies when that
/// pick streams (0: it does not - VRAM's, the CPU lane's, or no pick); seq written last, after a release fence.
constexpr int kStage = 32;     // a GGUF window's streamed experts at most (the staging slots: MAYA_DS4_TPS_SLOTS)
struct Pull {
    unsigned seq;
    unsigned n_stage;   // (a GGUF) the request's streamed experts: their parts go to staging slots 0 .. n_stage - 1
    unsigned pad[2];
    unsigned long long src[kEnt];
    unsigned long long stage[kStage];   // (a GGUF) streamed expert i's copy in pinned RAM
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
                                                     unsigned long long wait_ns, unsigned long long* dstage) {
    __shared__ int any, ok;
    const int e = threadIdx.x;
    if (e == 0) any = 0, ok = 1;
    if (e == 0 && dstage != nullptr) dstage[0] = 0ull;   // (nothing to fetch until the publication says so)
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
    if (ok && dstage != nullptr) {   // (a GGUF: what part_fetch gathers, in device memory for its blocks)
        const int n = (int) ((volatile const Pull*) p)->n_stage;
        if (e < n && e < kStage) dstage[1 + e] = ((volatile const unsigned long long*) p->stage)[e];
        __syncthreads();
        if (e == 0) dstage[0] = (unsigned long long) (n < kStage ? n : kStage);
    }
    if (!ok || !host) return;
    const unsigned long long a = ((volatile const unsigned long long*) p->src)[e];
    if (a != 0ull) plan[e] = a;
}

inline void take(const Pull* ring, int ring_n, unsigned seq, unsigned long long* plan, int T, int k, unsigned* bad,
                 cudaStream_t s, unsigned long long wait_ns = kWaitNs, unsigned long long* dstage = nullptr) {
    take_kernel<<<1, kEnt, 0, s>>>(ring, ring_n, seq, plan, T, k, bad, wait_ns, dstage);
}

/// A member's part of a GGUF expert: where it lies in the expert's copy (src) and in a slot (dst).  Gate and up: `run`
/// bytes in one piece each (whole rows, a multiple of 16).  Down: `dh` bytes of each of `rows` rows, `dr` apart in the
/// copy, packed in the slot.
struct PartMats {
    size_t src[3] = {0, 0, 0}, dst[3] = {0, 0, 0};
    size_t run[2] = {0, 0};
    size_t dr = 0, dh = 0;
    int rows = 0;
    int unit = 1;   // the down's writes: the widest of 8, 4, 2, 1 bytes every row's start and length is a multiple of
};
constexpr int kRowWords = 96;                             // a down row's span in aligned 16-byte words at most
constexpr size_t kRowMax = (size_t) kRowWords * 16 - 15;   // ... so its part's bytes
inline int part_unit(const PartMats& m) {
    const size_t v = m.src[2] | m.dst[2] | m.dr | m.dh;
    return (v & 7) == 0 ? 8 : (v & 3) == 0 ? 4 : (v & 1) == 0 ? 2 : 1;
}

template <class W>
__device__ __forceinline__ void put_row(uint8_t* dst, const uint8_t* row, int bytes, int lane) {
    for (int at = lane * (int) sizeof(W); at < bytes; at += 32 * (int) sizeof(W)) *(W*) (dst + at) = *(const W*) (row + at);
}

// grid: a block a multiprocessor.  dstage (tps::take's): the experts to gather, [0] how many, then each one's copy in
// pinned memory; the i-th into vram + i stride.  Every byte crosses the link once: gate and up 16 bytes a thread; a down
// row by one warp, the aligned words its part spans into shared memory, then out to its packed place
__global__ void __launch_bounds__(256) part_fetch_kernel(const unsigned long long* dstage, uint8_t* vram, size_t stride,
                                                         PartMats m) {
    __shared__ uint4 s_row[8][kRowWords];
    const int tid = threadIdx.x, lane = tid & 31, wp = tid >> 5;
    const int n = (int) dstage[0];
    for (int i = 0; i < n; ++i) {
        const uint8_t* src = (const uint8_t*) dstage[1 + i];
        uint8_t* dst = vram + (size_t) i * stride;
        for (int r = 0; r < 2; ++r) {
            const uint4* a = (const uint4*) (src + m.src[r]);
            uint4* b = (uint4*) (dst + m.dst[r]);
            const size_t n16 = m.run[r] / 16;
            for (size_t j = (size_t) blockIdx.x * 256 + tid; j < n16; j += (size_t) gridDim.x * 256) b[j] = a[j];
        }
        const uint8_t* dn = src + m.src[2];
        for (int row = (int) blockIdx.x * 8 + wp; row < m.rows; row += (int) gridDim.x * 8) {
            const uint8_t* a = dn + (size_t) row * m.dr;
            const int off = (int) ((uintptr_t) a & 15);
            const uint4* w = (const uint4*) (a - off);
            const int nw = (off + (int) m.dh + 15) / 16;
            for (int j = lane; j < nw; j += 32) s_row[wp][j] = w[j];
            __syncwarp();
            const uint8_t* sr = (const uint8_t*) s_row[wp] + off;
            uint8_t* o = dst + m.dst[2] + (size_t) row * m.dh;
            if (m.unit == 8) put_row<unsigned long long>(o, sr, (int) m.dh, lane);
            else if (m.unit == 4) put_row<unsigned>(o, sr, (int) m.dh, lane);
            else if (m.unit == 2) put_row<unsigned short>(o, sr, (int) m.dh, lane);
            else put_row<uint8_t>(o, sr, (int) m.dh, lane);
            __syncwarp();
        }
    }
}

inline void part_fetch(const unsigned long long* dstage, uint8_t* vram, size_t stride, const PartMats& m, int blocks,
                       cudaStream_t s) {
    part_fetch_kernel<<<blocks, 256, 0, s>>>(dstage, vram, stride, m);
}

}  // namespace maya::ds4::tps
