// SPDX-License-Identifier: LicenseRef-Maya-Attribution-1.0
// Project Maya - nemochonk
//
// A CUDA device, emulated on the host, for test_exl3_dense_host: just enough of the runtime and the device intrinsics
// for src/nemochonk/gpu/nc_exl3_gpu.cu's portable path (no __CUDA_ARCH__, no HIP) to compile as C++ and run.  A launch
// runs its blocks one after another, a block's threads as real threads: __syncthreads and __syncwarp are barriers of
// the block / the warp, __shfl_sync an exchange through the warp's slots between two of its barriers.  __shared__
// memory is a static (one block at a time).  The kernels' launches reach nc_host::launch through the source rewrite
// tests/nemochonk/cuda_host/rewrite.py makes of `kernel<<<grid, threads, 0, stream>>>(args)`.
//
// The arithmetic follows the device's: FP16 round-to-nearest-even conversions (_Float16), fused multiply-adds where the
// source asks for them and nowhere else (build with -ffp-contract=off).
#pragma once

#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <functional>
#include <mutex>
#include <thread>
#include <vector>

#define __device__
#define __global__
#define __forceinline__ inline
#define __shared__ static
#define __align__(n) __attribute__((aligned(n)))
#define __launch_bounds__(...)

// ---- types
struct float2 { float x, y; };
struct float4 { float x, y, z, w; };
struct uint2 { unsigned x, y; };
struct uint4 { unsigned x, y, z, w; };
struct int4 { int x, y, z, w; };
struct dim3 {
    unsigned x, y, z;
    dim3(unsigned x_ = 1, unsigned y_ = 1, unsigned z_ = 1) : x(x_), y(y_), z(z_) {}
};
struct __half { uint16_t v; };
struct __half2 { __half x, y; };

typedef void * cudaStream_t;
enum cudaError_t { cudaSuccess = 0 };
inline cudaError_t cudaGetLastError() { return cudaSuccess; }
inline const char * cudaGetErrorString(cudaError_t) { return "no error"; }

// ---- the block being run
namespace nc_host {

struct barrier {
    std::mutex              m;
    std::condition_variable cv;
    int                     n = 0, waiting = 0;
    uint64_t                gen = 0;
    void wait() {
        std::unique_lock<std::mutex> l(m);
        if (++waiting == n) {
            waiting = 0;
            ++gen;
            cv.notify_all();
        } else {
            const uint64_t g = gen;
            cv.wait(l, [&] { return gen != g; });
        }
    }
    void drop() {   // a thread that returned: the others no longer wait for it
        std::lock_guard<std::mutex> l(m);
        --n;
        if (n > 0 && waiting == n) {
            waiting = 0;
            ++gen;
            cv.notify_all();
        }
    }
};
struct block {
    barrier  all;
    barrier  warp[32];
    uint64_t slot[32][32];
};
struct idx3 { unsigned x = 0, y = 0, z = 0; };
inline thread_local block * t_block = nullptr;

inline void launch(dim3 grid, int threads, const std::function<void()> & body);

}  // namespace nc_host

inline thread_local nc_host::idx3 threadIdx, blockIdx;

namespace nc_host {
inline void launch(dim3 grid, int threads, const std::function<void()> & body) {
    for (unsigned z = 0; z < grid.z; ++z) {
        for (unsigned y = 0; y < grid.y; ++y) {
            for (unsigned x = 0; x < grid.x; ++x) {
                block b;
                b.all.n = threads;
                for (int w = 0; w < (threads + 31) / 32; ++w) { b.warp[w].n = std::min(32, threads - 32 * w); }
                std::vector<std::thread> ts;
                ts.reserve((size_t) threads);
                for (int t = 0; t < threads; ++t) {
                    ts.emplace_back([&, t] {
                        t_block = &b;
                        threadIdx.x = (unsigned) t;
                        blockIdx.x = x;
                        blockIdx.y = y;
                        blockIdx.z = z;
                        body();
                        b.warp[t >> 5].drop();
                        b.all.drop();
                    });
                }
                for (std::thread & t : ts) { t.join(); }
            }
        }
    }
}
}  // namespace nc_host

inline void __syncthreads() { nc_host::t_block->all.wait(); }
inline void __syncwarp() { nc_host::t_block->warp[threadIdx.x >> 5].wait(); }
template <class T>
inline T __shfl_sync(unsigned, T v, int src) {
    nc_host::block & b = *nc_host::t_block;
    const int w = (int) (threadIdx.x >> 5), lane = (int) (threadIdx.x & 31);
    uint64_t bits = 0;
    std::memcpy(&bits, &v, sizeof(T));
    b.slot[w][lane] = bits;
    b.warp[w].wait();
    const uint64_t got = b.slot[w][src & 31];
    b.warp[w].wait();   // (every lane has read before any writes again)
    T r;
    std::memcpy(&r, &got, sizeof(T));
    return r;
}
template <class T>
inline T __shfl_xor_sync(unsigned m, T v, int x) { return __shfl_sync(m, v, (int) (threadIdx.x & 31) ^ x); }

// ---- FP16
inline __half __ushort_as_half(unsigned short u) { return __half{u}; }
inline unsigned short __half_as_ushort(__half h) { return h.v; }
inline float __half2float(__half h) {
    _Float16 f;
    std::memcpy(&f, &h.v, 2);
    return (float) f;
}
inline __half __float2half_rn(float f) {
    const _Float16 h = (_Float16) f;
    __half r;
    std::memcpy(&r.v, &h, 2);
    return r;
}
inline __half __double2half_host(double d) {
    const _Float16 h = (_Float16) d;
    __half r;
    std::memcpy(&r.v, &h, 2);
    return r;
}
inline __half __low2half(__half2 h) { return h.x; }
inline __half __high2half(__half2 h) { return h.y; }
inline __half2 __halves2half2(__half a, __half b) { return __half2{a, b}; }
inline __half2 __half2half2(__half a) { return __half2{a, a}; }
inline __half2 __floats2half2_rn(float a, float b) { return __half2{__float2half_rn(a), __float2half_rn(b)}; }
inline float2 __half22float2(__half2 h) { return float2{__half2float(h.x), __half2float(h.y)}; }
inline float __low2float(__half2 h) { return __half2float(h.x); }
// a * b + c and a + b in FP16, rounded once (the double holds the exact product and sum of halves)
inline __half2 __hfma2(__half2 a, __half2 b, __half2 c) {
    return __half2{
        __double2half_host((double) __half2float(a.x) * (double) __half2float(b.x) + (double) __half2float(c.x)),
        __double2half_host((double) __half2float(a.y) * (double) __half2float(b.y) + (double) __half2float(c.y))};
}
inline __half2 __hadd2(__half2 a, __half2 b) {
    return __half2{__double2half_host((double) __half2float(a.x) + (double) __half2float(b.x)),
                   __double2half_host((double) __half2float(a.y) + (double) __half2float(b.y))};
}

// ---- F32 and integers
inline float __fmul_rn(float a, float b) { return a * b; }
inline float __fadd_rn(float a, float b) { return a + b; }
inline float __fmaf_rn(float a, float b, float c) { return std::fma(a, b, c); }
inline unsigned __float_as_uint(float f) {
    unsigned u;
    std::memcpy(&u, &f, 4);
    return u;
}
inline unsigned __dp4a(unsigned a, unsigned b, unsigned c) {
    for (int i = 0; i < 4; ++i) { c += ((a >> (8 * i)) & 0xffu) * ((b >> (8 * i)) & 0xffu); }
    return c;
}
template <class T> inline T __ldg(const T * p) { return *p; }
template <class T> inline T __ldcs(const T * p) { return *p; }
#if !defined(__clang__)
template <class T> inline T __builtin_nontemporal_load(const T * p) { return *p; }
#endif
