// SPDX-License-Identifier: Apache-2.0
// Spec: docs/maya-core/spec/blobs.md
#pragma once

// Fixed-width words keep the record identical under LLP64, LP64 and SPIR64.
#if defined(__OPENCL_C_VERSION__)
typedef uint maya_u32;
typedef ulong maya_u64;
#define MAYA_GLOBAL(T, addr) ((__global T *)(addr))
#define MAYA_LOCAL(T) ((__local T *)maya_scratch)
#define MAYA_LANE ((maya_u32)get_local_id(0))
#define MAYA_GROUP ((maya_u32)get_group_id(0))
#define MAYA_WIDTH ((maya_u32)get_local_size(0))
#define MAYA_BARRIER() barrier(CLK_LOCAL_MEM_FENCE)
#define MAYA_RETURN() return
#define MAYA_BLOB_ENTRY(name, Pod) __kernel void name(Pod args, __local ulong *maya_scratch)
#else
#include <stdint.h>
#include <type_traits>
using maya_u32 = uint32_t;
using maya_u64 = uint64_t;
#define MAYA_GLOBAL(T, addr) reinterpret_cast<T *>(addr)
#define MAYA_LOCAL(T) reinterpret_cast<T *>(maya_scratch)
#define MAYA_CHECK_POD(Pod) static_assert(std::is_trivial_v<Pod> && std::is_standard_layout_v<Pod>)

#if defined(MAYA_BLOB_HOST)
// Only record declarations are needed by the host launcher.
#elif defined(__CUDACC__) || defined(__HIPCC__)
#if defined(__HIPCC__)
#include <hip/hip_runtime.h>
#endif
#define MAYA_LANE threadIdx.x
#define MAYA_GROUP blockIdx.x
#define MAYA_WIDTH blockDim.x
#define MAYA_BARRIER() __syncthreads()
#define MAYA_RETURN() return
#define MAYA_BLOB_ENTRY(name, Pod)                                                     \
    MAYA_CHECK_POD(Pod);                                                               \
    static __device__ inline void name##_body(Pod, maya_u64 *);                       \
    extern "C" __global__ void name(Pod args) {                                        \
        extern __shared__ maya_u64 storage[];                                         \
        name##_body(args, storage);                                                    \
    }                                                                                  \
    static __device__ inline void name##_body(Pod args, maya_u64 *maya_scratch)
#else
#include <algorithm>
#include <coroutine>
#include <stdexcept>
#include <vector>

namespace maya::gpu {
struct lane {
    struct promise_type {
        lane get_return_object() { return lane{handle::from_promise(*this)}; }
        std::suspend_always initial_suspend() noexcept { return {}; }
        std::suspend_always final_suspend() noexcept { return {}; }
        void return_void() {}
        void unhandled_exception() { throw; }
    };
    using handle = std::coroutine_handle<promise_type>;
    handle task;
    explicit lane(handle h) : task(h) {}
    lane(lane &&other) noexcept : task(other.task) { other.task = {}; }
    ~lane() { if (task) task.destroy(); }
};

struct position {
    maya_u32 group, index, width;
};

template<class Pod>
void emulate(lane (*entry)(Pod, maya_u64 *, position), maya_u32 grid, maya_u32 width,
             Pod args, maya_u32 local_bytes) {
    if (!grid || !width) throw std::invalid_argument("empty blob launch");
    constexpr maya_u64 guard = 0xb92357efa2039cd1ULL;
    std::vector<maya_u64> storage(2 + (size_t(local_bytes) + 7) / 8);
    std::vector<lane> lanes;
    lanes.reserve(width);
    for (maya_u32 group = 0; group < grid; ++group) {
        std::fill(storage.begin(), storage.end(), guard);
        auto *scratch = storage.data() + 1;
        for (maya_u32 i = 0; i < width; ++i)
            lanes.push_back(entry(args, scratch, {group, i, width}));
        for (;;) {
            size_t done = 0;
            for (auto &l : lanes) {
                l.task.resume();
                done += l.task.done();
            }
            if (done == width) break;
            if (done) throw std::runtime_error("divergent blob barrier");
        }
        lanes.clear();
        auto *bytes = reinterpret_cast<unsigned char *>(scratch);
        auto *pattern = reinterpret_cast<const unsigned char *>(&guard);
        for (size_t i = local_bytes; i < (storage.size() - 1) * 8; ++i)
            if (bytes[i] != pattern[i % 8]) throw std::runtime_error("blob local overflow");
        if (storage.front() != guard) throw std::runtime_error("blob local underflow");
    }
}
} // namespace maya::gpu
#define MAYA_LANE maya_pos.index
#define MAYA_GROUP maya_pos.group
#define MAYA_WIDTH maya_pos.width
#define MAYA_BARRIER() co_await std::suspend_always{}
#define MAYA_RETURN() co_return
#define MAYA_BLOB_ENTRY(name, Pod)                                                     \
    MAYA_CHECK_POD(Pod);                                                               \
    inline maya::gpu::lane name(Pod args, maya_u64 *maya_scratch, maya::gpu::position maya_pos)
#endif
#endif
