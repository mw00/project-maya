// What maya-hy4 (src/hy4, and src/ds4's ds4_iq / ds4_lt it runs on) needs on Intel beyond the compat layer and the
// GLM engine's Intel header (include/maya/sycl_compat/glm/maya_glm_sycl.h, taken whole: the same CUDA spellings).
// Put in front of every maya-hy4 GPU source by the Intel build alone (CMakeLists.txt, MAYA_ENABLE_SYCL); the NVIDIA
// and AMD builds never read it.
#pragma once

#include "maya_glm_sycl.h"

#include <sycl/sycl.hpp>

// ---- value types
struct alignas(2) char2 {
    signed char x, y;
};

// ---- a block's "any thread's predicate" and AMD's spelling of a shuffle within groups of `width` lanes
namespace maya::sycl_compat::hy4 {
__forceinline__ int syncthreads_or(int pred) { return sycl::any_of_group(item().get_group(), pred != 0) ? 1 : 0; }
}  // namespace maya::sycl_compat::hy4
#define __syncthreads_or(pred) ::maya::sycl_compat::hy4::syncthreads_or((pred))
#define __shfl_up(v, d, w) ::maya::sycl_compat::shfl_up_w((v), (unsigned) (d), (unsigned) (w))

// ---- a kernel's own variables in device memory (CUDA's `__device__ T name;` at namespace scope).  SYCL kernels take
// no non-const globals; a device_global is the form they take.  The Intel copy of the source names each through a
// #define on the declaration's line (tools/intel_src_pass.py, LINE_PATCH), so every use reads as before.
namespace maya::sycl_compat::hy4 {
namespace dg = sycl::ext::oneapi::experimental;
// hy4_kernels.cu, the token's top over several blocks: the parts and the blocks done
inline constexpr int kTop1Parts = 64 * 3;
static dg::device_global<unsigned> top1_done;
static dg::device_global<float[kTop1Parts]> top1_part;
// hy4_kernels.cu, the cross-device flag waits (tensor parallel only - not on one Intel GPU): their give-ups
static dg::device_global<unsigned> wait_timeouts;
}  // namespace maya::sycl_compat::hy4

// ---- host: whether the CPU has F16C and AVX2 (hy4_tp.cpp's __builtin_cpu_supports: on Windows that builtin needs
// compiler-rt's runtime library, which the Intel build does not link - the CPU's own answer, cpuid)
#if defined(_WIN32)
#include <intrin.h>
#include <immintrin.h>
#endif
namespace maya::sycl_compat::hy4 {
inline bool cpu_f16c_avx2() {
#if defined(_WIN32)
    int r[4];
    __cpuid(r, 1);
    const bool f16c = (r[2] >> 29) & 1, osx = (r[2] >> 27) & 1, avx = (r[2] >> 28) & 1;
    if (!f16c || !osx || !avx || (_xgetbv(0) & 6) != 6) return false;
    __cpuidex(r, 7, 0);
    return (r[1] >> 5) & 1;
#else
    return __builtin_cpu_supports("f16c") && __builtin_cpu_supports("avx2");
#endif
}
// ---- host: the prompt route's measuring (hy4_model.cu route_add, the Intel copy).  Two windows settle when their
// break-evens agree within 8 % - or, here, when both put this PC's prompt chunks clearly on one side: the window's
// typical lane entries a MB of unique experts (its lane turns' entries a call over its streamed turns' MB a call -
// the same layers' chunks, in turns) at least twice both break-evens, or at most half of both.  On an Arc card the
// two routes differ several times over (streamed 2.6x the lane's speed on a B580 PC), and the timings of the turns
// themselves move by more than 8 % from window to window - the route would take both until the windows ran out.
inline bool route_clear(double lane_entries, double lane_calls, double stream_mb, double stream_calls, double be,
                        double prev_be) {
    if (lane_calls <= 0 || stream_calls <= 0 || stream_mb <= 0 || be <= 0 || prev_be <= 0) return false;
    const double per_mb = (lane_entries / lane_calls) / (stream_mb / stream_calls);
    return (per_mb >= 2.0 * be && per_mb >= 2.0 * prev_be) || (per_mb <= 0.5 * be && per_mb <= 0.5 * prev_be);
}

// Single-launch D2H pack directly into USM host memory (replaces 3 separate Level-Zero cudaMemcpyAsync calls per layer)
inline void copy_lane_d2h(int* h_ids, const int* d_ids, float* h_w, const float* d_w, float* h_lat, const float* d_lat,
                          int n_id, int n_lat, cudaStream_t s) {
    sycl::queue& q = ::maya::sycl_compat::queue_of(s);
    const size_t total = (size_t) n_lat + 2 * (size_t) n_id;
    const size_t wg = 256;
    const size_t g = ((total + wg - 1) / wg) * wg;
    auto& P = ::maya::sycl_compat::prof();
    const double t0 = P.mode ? P.now() : 0;
    q.parallel_for(sycl::nd_range<1>(g, wg), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
        const size_t i = it.get_global_id(0);
        if (i < (size_t) n_lat) {
            h_lat[i] = d_lat[i];
        } else if (i < (size_t) n_lat + (size_t) n_id) {
            const size_t k = i - (size_t) n_lat;
            h_ids[k] = d_ids[k];
        } else if (i < total) {
            const size_t k = i - (size_t) n_lat - (size_t) n_id;
            h_w[k] = d_w[k];
        }
    });
    if (P.mode) {
        const double t1 = P.now();
        if (P.mode >= 2) q.wait();
        P.add("copy_lane_d2h_sycl", t1 - t0, P.now() - t1, total * 4);
    }
}

// Fast 256-thread SYCL moe_sort using work-group local atomics and parallel subgroup prefix scan
inline void moe_sort_sycl(const int* ids, int n_ent, int n_exp, int* bounds, int* tok, int* row_of, int n_used,
                          const int* slot, float* w, cudaStream_t s) {
    sycl::queue& q = ::maya::sycl_compat::queue_of(s);
    auto& P = ::maya::sycl_compat::prof();
    const double t0 = P.mode ? P.now() : 0;
    q.parallel_for(sycl::nd_range<1>(256, 256), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
        auto grp = it.get_group();
        auto sg = it.get_sub_group();
        const int tid = (int) it.get_local_id(0);
        const int sg_id = tid >> 4;
        const int sg_lane = tid & 15;
        auto& cnt = *sycl::ext::oneapi::group_local_memory_for_overwrite<int[1024]>(grp);
        auto& sg_sums = *sycl::ext::oneapi::group_local_memory_for_overwrite<int[16]>(grp);
        for (int e = tid; e < 1024; e += 256) cnt[e] = 0;
        sycl::group_barrier(grp);
        for (int i = tid; i < n_ent; i += 256) {
            const int s0 = slot ? slot[ids[i]] : ids[i];
            if (s0 >= 0) {
                sycl::atomic_ref<int, sycl::memory_order::relaxed, sycl::memory_scope::work_group,
                                 sycl::access::address_space::local_space>(cnt[s0]).fetch_add(1);
            }
        }
        sycl::group_barrier(grp);
        // Parallel exclusive prefix sum over cnt[0..1023]: each thread owns 4 consecutive bins
        const int e0 = tid * 4;
        const int c0 = e0 < n_exp ? cnt[e0] : 0;
        const int c1 = e0 + 1 < n_exp ? cnt[e0 + 1] : 0;
        const int c2 = e0 + 2 < n_exp ? cnt[e0 + 2] : 0;
        const int c3 = e0 + 3 < n_exp ? cnt[e0 + 3] : 0;
        const int s4 = c0 + c1 + c2 + c3;
        const int sg_ex = sycl::exclusive_scan_over_group(sg, s4, sycl::plus<int>());
        if (sg_lane == 15) sg_sums[sg_id] = sg_ex + s4;
        sycl::group_barrier(grp);
        if (sg_id == 0) {
            const int v = sg_sums[sg_lane];
            sg_sums[sg_lane] = sycl::exclusive_scan_over_group(sg, v, sycl::plus<int>());
        }
        sycl::group_barrier(grp);
        const int base = sg_sums[sg_id] + sg_ex;
        if (e0 < n_exp) { bounds[e0] = base; cnt[e0] = base; }
        if (e0 + 1 < n_exp) { bounds[e0 + 1] = base + c0; cnt[e0 + 1] = base + c0; }
        if (e0 + 2 < n_exp) { bounds[e0 + 2] = base + c0 + c1; cnt[e0 + 2] = base + c0 + c1; }
        if (e0 + 3 < n_exp) { bounds[e0 + 3] = base + c0 + c1 + c2; cnt[e0 + 3] = base + c0 + c1 + c2; }
        if (tid == 255) bounds[n_exp] = base + s4;
        sycl::group_barrier(grp);
        for (int i = tid; i < n_ent; i += 256) {
            const int s0 = slot ? slot[ids[i]] : ids[i];
            if (s0 < 0) {
                row_of[i] = -1;
                if (w) w[i] = 0.0f;
                continue;
            }
            const int r = sycl::atomic_ref<int, sycl::memory_order::relaxed, sycl::memory_scope::work_group,
                                           sycl::access::address_space::local_space>(cnt[s0]).fetch_add(1);
            tok[r] = i / n_used;
            row_of[i] = r;
        }
    });
    if (P.mode) {
        const double t1 = P.now();
        if (P.mode >= 2) q.wait();
        P.add("moe_sort_sycl", t1 - t0, P.now() - t1);
    }
}
}  // namespace maya::sycl_compat::hy4
// Windows' old pointer words (minwindef.h: `far`, `near` as empty macros) - the sources use them as names
#if defined(_WIN32)
#undef far
#undef near
#endif

// ---- the kernel tests' streams (MAYA_HY4_SYCL_LEGACY_SYNC: set for the two test targets alone, never for maya-hy4)
// CUDA's legacy default stream: a stream made by cudaStreamCreate (a "blocking" one) is waited for by cudaMemcpy,
// cudaMemset and cudaDeviceSynchronize.  The tests rely on it (a result copied back right after the kernels on their
// stream); the compat layer's calls wait for its default queue alone.  The engine makes only non-blocking streams and
// waits explicitly - it never reads this.
#if defined(MAYA_HY4_SYCL_LEGACY_SYNC)
#include <algorithm>
#include <vector>
namespace maya::sycl_compat::hy4 {
inline std::vector<sycl::queue*>& blocking_streams() {
    static std::vector<sycl::queue*> v;
    return v;
}
inline void wait_blocking() {
    for (sycl::queue* q : blocking_streams()) q->wait_and_throw();
}
inline cudaError_t legacy_stream_create(cudaStream_t* s) {
    const cudaError_t e = ::cudaStreamCreate(s);
    blocking_streams().push_back(*s);
    return e;
}
inline cudaError_t legacy_stream_destroy(cudaStream_t s) {
    auto& v = blocking_streams();
    v.erase(std::remove(v.begin(), v.end(), s), v.end());
    return ::cudaStreamDestroy(s);
}
inline cudaError_t legacy_memcpy(void* d, const void* s, size_t b, cudaMemcpyKind k) {
    wait_blocking();
    return ::cudaMemcpy(d, s, b, k);
}
inline cudaError_t legacy_memset(void* d, int v, size_t b) {
    wait_blocking();
    return ::cudaMemset(d, v, b);
}
inline cudaError_t legacy_device_sync() {
    wait_blocking();
    return ::cudaDeviceSynchronize();
}
}  // namespace maya::sycl_compat::hy4
#define cudaStreamCreate maya::sycl_compat::hy4::legacy_stream_create
#define cudaStreamDestroy maya::sycl_compat::hy4::legacy_stream_destroy
#define cudaMemcpy maya::sycl_compat::hy4::legacy_memcpy
#define cudaMemset maya::sycl_compat::hy4::legacy_memset
#define cudaDeviceSynchronize maya::sycl_compat::hy4::legacy_device_sync
#endif
