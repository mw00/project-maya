// src/ds4/ds4_smcopy.cuh - DS4_SMCOPY_IN=1: a decode pass's small boundary inputs (pinned host -> device) as an SM
// copy on their own stream instead of the runtime's copy.  Between passes the expert cache's recent-slot fills (a
// 6.67 MB member part each for DeepSeek-V4.1-Flash EXL3 2.9 bpw at --tp 2, ~27 a pass a GPU, issued the moment a GPU
// goes idle) hold the copy engine, and a small input enqueued behind them waits for them all (a trace of a TP2
// pair: the drafter's seed taps, block hand-off and embedding rows ~7 ms a pass on a GPU).  This kernel reads the
// pinned host memory in place over the link (UVA: a cudaHostAlloc pointer is every device's pointer too) and writes
// the same bytes to the same place, in the same stream order: only the engine that moves them differs.  A few
// blocks (at most kMaxBlocks of kThreads), each thread kUnroll loads in flight before its stores.  Included by
// ds4_model.cu and tests/ds4_smcopy_test.cu.  host_reachable is CUDA's only (the engine refuses DS4_SMCOPY_IN on
// HIP: not tried there).
#pragma once

#include <cstddef>
#include <cstdint>
#include <cuda_runtime.h>

namespace maya::ds4::smcopy {

constexpr int kThreads = 256;
constexpr int kMaxBlocks = 16;   // (the engine's default; DS4_SMCOPY_BLOCKS)
constexpr int kUnroll = 4;

template <int VW>
struct Word;
template <>
struct Word<16> {
    using T = uint4;
};
template <>
struct Word<8> {
    using T = uint2;
};
template <>
struct Word<4> {
    using T = unsigned;
};
template <>
struct Word<2> {
    using T = unsigned short;
};
template <>
struct Word<1> {
    using T = unsigned char;
};

// rows x width bytes: row r from src + r * spitch to dst + r * dpitch.  src, dst (and, rows > 1, both pitches) are
// VW-aligned; each row's width / VW words first, then its last width % VW bytes one at a time.  Grid-stride loops.
template <int VW>
__global__ void __launch_bounds__(kThreads)
    copy_kernel(const unsigned char* __restrict__ src, unsigned char* __restrict__ dst, size_t width, size_t rows,
                size_t spitch, size_t dpitch) {
    using W = typename Word<VW>::T;
    const size_t nw = width / VW, nb = width - nw * VW;
    const size_t stride = (size_t) gridDim.x * kThreads;
    const size_t t0 = (size_t) blockIdx.x * kThreads + threadIdx.x;
    const size_t tw = nw * rows;
    for (size_t u0 = t0; u0 < tw; u0 += stride * kUnroll) {
        W v[kUnroll];
#pragma unroll
        for (int k = 0; k < kUnroll; ++k) {
            const size_t u = u0 + (size_t) k * stride;
            if (u < tw) {
                const size_t r = rows == 1 ? 0 : u / nw, j = u - r * nw;
                v[k] = reinterpret_cast<const W*>(src + r * spitch)[j];
            }
        }
#pragma unroll
        for (int k = 0; k < kUnroll; ++k) {
            const size_t u = u0 + (size_t) k * stride;
            if (u < tw) {
                const size_t r = rows == 1 ? 0 : u / nw, j = u - r * nw;
                reinterpret_cast<W*>(dst + r * dpitch)[j] = v[k];
            }
        }
    }
    const size_t tb = nb * rows;   // (the rows' tails)
    for (size_t u = t0; u < tb; u += stride) {
        const size_t r = u / nb, j = nw * VW + (u - r * nb);
        dst[r * dpitch + j] = src[r * spitch + j];
    }
}

/// the widest word src, dst (and, rows > 1, the pitches) are all aligned to
inline int word_bytes(const void* dst, size_t dpitch, const void* src, size_t spitch, size_t rows) {
    uintptr_t a = (uintptr_t) dst | (uintptr_t) src;
    if (rows > 1) a |= (uintptr_t) dpitch | (uintptr_t) spitch;
    return (a & 15) == 0 ? 16 : (a & 7) == 0 ? 8 : (a & 3) == 0 ? 4 : (a & 1) == 0 ? 2 : 1;
}

/// cudaMemcpy2DAsync's copy (pitches in bytes) by an SM kernel on stream s: src pinned host memory the device reaches
/// at that address (or device memory), dst device memory.  The launch's error (cudaGetLastError)
inline cudaError_t copy2d(void* dst, size_t dpitch, const void* src, size_t spitch, size_t width, size_t rows,
                          cudaStream_t s, int max_blocks = kMaxBlocks) {
    if (width == 0 || rows == 0) return cudaSuccess;
    const int vw = word_bytes(dst, dpitch, src, spitch, rows);
    const size_t words = (width / (size_t) vw) * rows;
    size_t nb = (words + (size_t) kThreads * kUnroll - 1) / ((size_t) kThreads * kUnroll);
    if (nb < 1) nb = 1;
    if (nb > (size_t) (max_blocks < 1 ? 1 : max_blocks)) nb = (size_t) (max_blocks < 1 ? 1 : max_blocks);
    const unsigned char* sp = static_cast<const unsigned char*>(src);
    unsigned char* dp = static_cast<unsigned char*>(dst);
    switch (vw) {
        case 16: copy_kernel<16><<<(unsigned) nb, kThreads, 0, s>>>(sp, dp, width, rows, spitch, dpitch); break;
        case 8: copy_kernel<8><<<(unsigned) nb, kThreads, 0, s>>>(sp, dp, width, rows, spitch, dpitch); break;
        case 4: copy_kernel<4><<<(unsigned) nb, kThreads, 0, s>>>(sp, dp, width, rows, spitch, dpitch); break;
        case 2: copy_kernel<2><<<(unsigned) nb, kThreads, 0, s>>>(sp, dp, width, rows, spitch, dpitch); break;
        default: copy_kernel<1><<<(unsigned) nb, kThreads, 0, s>>>(sp, dp, width, rows, spitch, dpitch); break;
    }
    return cudaGetLastError();
}

/// cudaMemcpyAsync's copy of n bytes, as copy2d (one row)
inline cudaError_t copy(void* dst, const void* src, size_t n, cudaStream_t s, int max_blocks = kMaxBlocks) {
    return copy2d(dst, n, src, n, n, 1, s, max_blocks);
}

#if !defined(MAYA_USE_HIP)
/// whether the device `dev` reaches pinned host memory p at p itself (UVA; host-type memory: pageable memory, whose
/// runtime copies are staged at the call, is not); restores the current device
inline bool host_reachable(const void* p, int dev) {
    if (p == nullptr) return false;
    int cur = -1;
    if (cudaGetDevice(&cur) != cudaSuccess) return false;
    bool ok = cudaSetDevice(dev) == cudaSuccess;
    int ua = 0;
    ok = ok && cudaDeviceGetAttribute(&ua, cudaDevAttrUnifiedAddressing, dev) == cudaSuccess && ua == 1;
    cudaPointerAttributes a{};
    ok = ok && cudaPointerGetAttributes(&a, p) == cudaSuccess && a.type == cudaMemoryTypeHost && a.devicePointer == p;
    cudaGetLastError();   // (a failed query leaves no error behind)
    cudaSetDevice(cur);
    return ok;
}
#endif  // !MAYA_USE_HIP

}  // namespace maya::ds4::smcopy
