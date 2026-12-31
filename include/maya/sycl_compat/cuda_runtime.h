#pragma once
// Included only by MAYA_ENABLE_SYCL builds (Intel GPUs: oneAPI DPC++ on Level Zero).  It gives the CUDA-shaped
// kernel sources what include/maya/hip_compat gives them on AMD: CUDA's names, on SYCL.
//
// What maps and how:
//   threadIdx / blockIdx / blockDim / gridDim   the running work item, asked for where it is used (so __device__
//                                               helpers that read them compile as written)
//   CUDA x, y, z                                SYCL dimensions 2, 1, 0: x varies fastest, as in CUDA, so a block's
//                                               linear thread id is CUDA's
//   a warp                                      a SYCL sub-group of 32, required on every launch
//   __shared__ / the launch                     MAYA_SHARED / MAYA_LAUNCH (include/maya/gpu_kernel.h)
//   cudaStream_t                                an in-order sycl::queue
//
//   device memory                               USM device memory of the one context; mapped host memory: USM host
//   cudaEvent_t                                 the stream's work so far, waited for, and the host's clock there; on the
//                                               prompt's copy stream not waited for (include/maya/sycl_compat/copy_stream.hpp)
#include <sycl/sycl.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <map>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>
#include <type_traits>
#include <vector>

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <utility>

#define MAYA_USE_SYCL 1

#define __device__
#define __host__
#define __forceinline__ inline __attribute__((always_inline))
// (always inlined into the launch's lambda: work-group local memory has to be claimed in the kernel itself)
#define __global__ inline __attribute__((always_inline))
#define __grid_constant__
#define __restrict__ __restrict

namespace maya::sycl_compat {

constexpr unsigned kWarp = 32;

struct uint3 {
    unsigned x, y, z;
};

__forceinline__ sycl::nd_item<3> item() { return sycl::ext::oneapi::this_work_item::get_nd_item<3>(); }
__forceinline__ uint3 thread_idx() {
    const auto it = item();
    return {(unsigned) it.get_local_id(2), (unsigned) it.get_local_id(1), (unsigned) it.get_local_id(0)};
}
__forceinline__ uint3 block_idx() {
    const auto g = item().get_group();
    return {(unsigned) g.get_group_id(2), (unsigned) g.get_group_id(1), (unsigned) g.get_group_id(0)};
}
__forceinline__ uint3 block_dim() {
    const auto it = item();
    return {(unsigned) it.get_local_range(2), (unsigned) it.get_local_range(1), (unsigned) it.get_local_range(0)};
}
__forceinline__ uint3 grid_dim() {
    const auto it = item();
    return {(unsigned) it.get_group_range(2), (unsigned) it.get_group_range(1), (unsigned) it.get_group_range(0)};
}
// (the lane of this thread in its warp: CUDA's threadIdx-linear % 32)
__forceinline__ unsigned lane() { return (unsigned) item().get_sub_group().get_local_linear_id(); }

// CUDA's shuffles: a lane whose source is outside the warp keeps its own value.
template <class T>
__forceinline__ T shfl_xor(T v, unsigned mask) {
    return sycl::permute_group_by_xor(item().get_sub_group(), v, mask);
}
template <class T>
__forceinline__ T shfl_down(T v, unsigned delta) {
    const auto sg = item().get_sub_group();
    const T r = sycl::shift_group_left(sg, v, delta);
    return (unsigned) sg.get_local_linear_id() + delta < kWarp ? r : v;
}
template <class T>
__forceinline__ T shfl_up(T v, unsigned delta) {
    const auto sg = item().get_sub_group();
    const T r = sycl::shift_group_right(sg, v, delta);
    return (unsigned) sg.get_local_linear_id() >= delta ? r : v;
}
template <class T>
__forceinline__ T shfl(T v, unsigned src) {
    return sycl::select_from_group(item().get_sub_group(), v, sycl::id<1>(src & (kWarp - 1)));
}

// ---- devices.  Three ways this layer runs:
//   - one GPU, nothing set: the queue the runtime picks (a gpu_selector_v queue), as every Intel engine ran before,
//     so its single-GPU run is unchanged;
//   - MAYA_SYCL_MULTI_DEVICE=1 (maya-nemochonk on an Intel PC's Arc cards; its setup writes it into the config's env):
//     every Arc card of the platform in the order SYCL enumerates them (the ordinals --gpus names), in one context,
//     peer access on where the driver offers it - elsewhere the runtime stages the copy;
//   - MAYA_GLM_INTEL_DEVICES=<i[,j..]> (the GLM engine's layer split on Intel cards): the runtime's GPUs by its own
//     index (ONEAPI_DEVICE_SELECTOR's numbering), in the engine's order, in the one context - so a stream of one can
//     wait for an event another recorded and a copy between two is a copy - with peer access only where the engine
//     asks for it, and a copy between two cards that cannot reach each other's memory staged through pinned host
//     memory.
// The two variables are never set together; MAYA_SYCL_MULTI_DEVICE is the one read then.  With several devices which
// one is current is each thread's own (cudaSetDevice).
inline bool multi_device() {
    static const bool v = [] {
        const char* e = std::getenv("MAYA_SYCL_MULTI_DEVICE");
        return e != nullptr && *e != '\0' && std::atoi(e) != 0;
    }();
    return v;
}

// The GPU devices of the Level Zero platform (as maya-qwen4moe's own context chooses them), else of the first
// platform with a GPU: in the order SYCL enumerates them - the ordinals --gpus names.
inline const std::vector<sycl::device>& device_list() {
    static const std::vector<sycl::device> v = [] {
        std::vector<sycl::device> out;
        try {
            for (const sycl::platform& p : sycl::platform::get_platforms()) {
                if (p.get_backend() != sycl::backend::ext_oneapi_level_zero) continue;
                out = p.get_devices(sycl::info::device_type::gpu);
                if (!out.empty()) break;
            }
            if (out.empty()) out = sycl::device::get_devices(sycl::info::device_type::gpu);
            if (out.empty()) out.push_back(sycl::device{sycl::gpu_selector_v});
        } catch (const sycl::exception&) {
        }
        return out;
    }();
    return v;
}

inline bool glm_devices() {
    static const bool v = [] {
        const char* e = std::getenv("MAYA_GLM_INTEL_DEVICES");
        return e != nullptr && *e != '\0' && !multi_device();
    }();
    return v;
}

// The devices MAYA_GLM_INTEL_DEVICES names: the runtime's GPUs by its own index, in the engine's order, each once;
// none named well: the one GPU the runtime picks.
inline std::vector<sycl::device>& sycl_devices() {
    static std::vector<sycl::device> v = [] {
        std::vector<sycl::device> v, keep;
        if (const char* e = std::getenv("MAYA_GLM_INTEL_DEVICES"); e && *e) {
            v = sycl::device::get_devices(sycl::info::device_type::gpu);
            for (const char* p = e; *p;) {
                char* end = nullptr;
                const long i = std::strtol(p, &end, 10);
                if (end == p) break;
                if (i >= 0 && (size_t) i < v.size() && std::find(keep.begin(), keep.end(), v[(size_t) i]) == keep.end())
                    keep.push_back(v[(size_t) i]);
                p = *end == ',' ? end + 1 : end;
            }
        }
        if (keep.empty()) keep.push_back(sycl::device{sycl::gpu_selector_v});
        return keep;
    }();
    return v;
}

inline int device_count() {
    if (multi_device()) return (int) device_list().size();
    if (glm_devices()) return (int) sycl_devices().size();
    return 1;
}

// the running thread's device (cudaSetDevice), as CUDA's current device
inline int& current_device() {
    thread_local int d = 0;
    return d;
}

// One context over every card (USM memory of it is reachable from each), a queue a card - peer access on where the
// driver offers it; elsewhere the runtime stages the copy.
struct MultiDeviceRuntime {
    sycl::context ctx;
    std::vector<sycl::queue> queues;
};
inline MultiDeviceRuntime& multi_runtime() {
    static MultiDeviceRuntime r = [] {
        const std::vector<sycl::device>& ds = device_list();
        MultiDeviceRuntime r{sycl::context(ds), {}};
        for (const sycl::device& d : ds) r.queues.emplace_back(r.ctx, d, sycl::property::queue::in_order{});
#if defined(SYCL_EXT_ONEAPI_PEER_ACCESS)
        for (size_t i = 0; i < ds.size(); ++i) {
            for (size_t j = 0; j < ds.size(); ++j) {
                if (i == j) continue;
                sycl::device a = ds[i];   // (ext_oneapi_can_access_peer is not a const member)
                const sycl::device& b = ds[j];
                if (a.get_backend() != sycl::backend::ext_oneapi_level_zero ||
                    b.get_backend() != sycl::backend::ext_oneapi_level_zero) continue;
                try {
                    if (a.ext_oneapi_can_access_peer(b, sycl::ext::oneapi::peer_access::access_supported)) {
                        a.ext_oneapi_enable_peer_access(b);
                    }
                } catch (const sycl::exception&) {
                    // (refused, or already on through another context: the runtime stages the copy)
                }
            }
        }
#endif
        return r;
    }();
    return r;
}

inline sycl::context& sycl_context() {
    static sycl::context c = sycl::context{sycl_devices()};
    return c;
}
inline std::vector<sycl::queue>& sycl_device_queues() {
    static std::vector<sycl::queue> v = [] {
        std::vector<sycl::queue> v;
        for (const sycl::device& d : sycl_devices())
            v.emplace_back(sycl_context(), d, sycl::property::queue::in_order{});
        return v;
    }();
    return v;
}

inline sycl::queue& default_queue();

// The device a CUDA device ordinal names: the card itself with several, the one card otherwise.
inline sycl::device device_at(int dev) {
    if (multi_device() || glm_devices()) {
        const std::vector<sycl::device>& ds = multi_device() ? device_list() : sycl_devices();
        return ds[(size_t) ((dev >= 0 && dev < (int) ds.size()) ? dev : 0)];
    }
    return default_queue().get_device();
}

// The device and its default stream (CUDA's stream 0): the current card's own with several, the one the runtime
// picks otherwise.
inline sycl::queue& default_queue() {
    if (multi_device()) return multi_runtime().queues[(size_t) current_device()];
    if (glm_devices()) return sycl_device_queues()[(size_t) current_device()];
    static sycl::queue q{sycl::gpu_selector_v, sycl::property::queue::in_order{}};
    return q;
}

// The ordinal of a device among the cards the engine was given: those MAYA_GLM_INTEL_DEVICES names, or - under
// MAYA_SYCL_MULTI_DEVICE - the platform's GPUs in their order, which are --gpus' ordinals (-1: one card, the one the
// runtime picks).  It is what tells cudaStreamWaitEvent that an event is another card's, whose wait the host does: a
// command list made to wait for it is a fault the card's driver aborts on - its own words on two Arc Pro B60 with
// compute-runtime 26.44: "Abort was called ... cmdlist_hw.inl" - at DeepSeek's first hand-off of decode
// (Model::Impl::replicate), and at this layer's tests/sycl_two_devices.cpp under MAYA_SYCL_MULTI_DEVICE.
inline int sycl_device_index(const sycl::device& d) {
    const std::vector<sycl::device>* named = glm_devices() ? &sycl_devices() : multi_device() ? &device_list() : nullptr;
    if (named == nullptr) return -1;
    for (int i = 0; i < (int) named->size(); ++i)
        if ((*named)[(size_t) i] == d) return i;
    return -1;
}

// MAYA_SYCL_MAX_ALLOC_MB=N (tests): a driver that gives at most N MiB in one device allocation - cudaMalloc refuses
// anything larger, as such a driver does (an Arc A-series card on native Linux: 4 GiB).  0: none set.
inline size_t forced_max_alloc() {
    static const size_t v = [] {
        const char* e = std::getenv("MAYA_SYCL_MAX_ALLOC_MB");
        return e && *e ? (size_t) std::atoll(e) << 20 : (size_t) 0;
    }();
    return v;
}
// The most one device allocation may hold, a device: its max_mem_alloc_size (or the test's limit when lower).  Only a
// refused allocation is split by it - some drivers report less than they give (WSL2: 1 GiB, and more is given).
inline size_t max_alloc() {
    static const std::vector<size_t> v = [] {
        std::vector<size_t> v;
        for (int i = 0; i < device_count(); ++i) {
            size_t m = device_at(i).get_info<sycl::info::device::max_mem_alloc_size>();
            if (forced_max_alloc() && forced_max_alloc() < m) m = forced_max_alloc();
            v.push_back(m);
        }
        return v;
    }();
    const int d = current_device();
    return v[(size_t) ((d >= 0 && d < (int) v.size()) ? d : 0)];
}
// The GPU's PCI device id (-1: the driver does not say)
inline int pci_device_id() {
    const sycl::device d = default_queue().get_device();
    return d.has(sycl::aspect::ext_intel_device_id) ? (int) d.get_info<sycl::ext::intel::info::device::device_id>() : -1;
}

}  // namespace maya::sycl_compat

#define threadIdx (::maya::sycl_compat::thread_idx())
#define blockIdx (::maya::sycl_compat::block_idx())
#define blockDim (::maya::sycl_compat::block_dim())
#define gridDim (::maya::sycl_compat::grid_dim())

#define __syncthreads() ::sycl::group_barrier(::maya::sycl_compat::item().get_group())
#define __shfl_xor_sync(mask, v, m) ::maya::sycl_compat::shfl_xor((v), (unsigned) (m))
#define __shfl_down_sync(mask, v, d) ::maya::sycl_compat::shfl_down((v), (unsigned) (d))
#define __shfl_up_sync(mask, v, d) ::maya::sycl_compat::shfl_up((v), (unsigned) (d))
#define __shfl_sync(mask, v, l) ::maya::sycl_compat::shfl((v), (unsigned) (l))
#define __ldg(p) (*(p))

#include "intrinsics.hpp"

// A block's shared arrays: work-group local memory, not initialised (as CUDA's).  One dimension or several, a single
// value, and CUDA's run-time sized array (extern __shared__ v[], its bytes the launch's third argument): local memory
// is sized when the kernel is compiled here, so that one is a fixed MAYA_SYCL_DYN_SHARED_BYTES and the launch refuses
// a larger ask.
#define __align__(n)
#ifndef MAYA_SYCL_DYN_SHARED_BYTES
#define MAYA_SYCL_DYN_SHARED_BYTES 32768
#endif
namespace maya::sycl_compat {
struct DynShared {
    alignas(16) unsigned char b[MAYA_SYCL_DYN_SHARED_BYTES];
};
}  // namespace maya::sycl_compat
#define MAYA_SHARED_AS_(decl, ...)                                                                                    \
    decl = *::sycl::ext::oneapi::group_local_memory_for_overwrite<__VA_ARGS__>(::maya::sycl_compat::item().get_group())
#define MAYA_SHARED(type, name, count) MAYA_SHARED_AS_(auto& name, type[count])
#define MAYA_SHARED2(type, name, a, b) MAYA_SHARED_AS_(auto& name, type[a][b])
#define MAYA_SHARED3(type, name, a, b, c) MAYA_SHARED_AS_(auto& name, type[a][b][c])
#define MAYA_SHARED4(type, name, a, b, c, d) MAYA_SHARED_AS_(auto& name, type[a][b][c][d])
#define MAYA_SHARED_VAR(type, name) MAYA_SHARED_AS_(type& name, type)
#define MAYA_SHARED_DYN(type, name)                                                                                   \
    MAYA_SHARED_AS_(auto& name##_maya_dyn, ::maya::sycl_compat::DynShared);                                           \
    type* const name = (type*) &name##_maya_dyn.b[0]

struct dim3 {
    unsigned x, y, z;
    constexpr dim3(unsigned x_ = 1, unsigned y_ = 1, unsigned z_ = 1) : x(x_), y(y_), z(z_) {}
};

using cudaStream_t = sycl::queue*;
using cudaError_t = int;
constexpr cudaError_t cudaSuccess = 0;
constexpr cudaError_t cudaErrorInvalidValue = 1;
constexpr cudaError_t cudaErrorMemoryAllocation = 2;
constexpr cudaError_t cudaErrorInvalidDevice = 10;
constexpr cudaError_t cudaErrorUnknown = 999;
enum cudaMemcpyKind { cudaMemcpyHostToHost, cudaMemcpyHostToDevice, cudaMemcpyDeviceToHost, cudaMemcpyDeviceToDevice };

namespace maya::sycl_compat {

inline sycl::queue& queue_of(cudaStream_t s) { return s ? *s : default_queue(); }

// MAYA_SYCL_PROF (a developer's tool of the Intel build): where a run's time goes, by kernel and by host call, a line
// each on stderr at the end.  1: launches, copies and waits counted, with the host's time inside each call (a
// launch's is its submission).  2: every launch waited for as well - a kernel's own time, the run slower for it.
struct Prof {
    struct Row {
        unsigned long long n = 0, bytes = 0;
        double call = 0, wait = 0;
    };
    int mode = 0;
    std::mutex m;
    std::map<std::string, Row> rows;
    Prof() {
        const char* e = std::getenv("MAYA_SYCL_PROF");
        mode = e ? std::atoi(e) : 0;
    }
    static double now() {
        return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
    }
    void add(const char* name, double call, double wait, unsigned long long bytes = 0) {
        std::lock_guard<std::mutex> lk(m);
        Row& r = rows[name];
        ++r.n, r.call += call, r.wait += wait, r.bytes += bytes;
    }
    ~Prof() {
        if (!mode) return;
        for (const auto& [name, r] : rows)
            std::fprintf(stderr, "syclprof\t%llu\t%.6f\t%.6f\t%llu\t%s\n", r.n, r.call, r.wait, r.bytes, name.c_str());
    }
};
inline Prof& prof() {
    static Prof p;
    return p;
}
// a stream waited for: the host stops till its work is done
inline void sync(sycl::queue& q, const char* why) {
    Prof& P = prof();
    if (!P.mode) {
        q.wait_and_throw();
        return;
    }
    const double t0 = Prof::now();
    q.wait_and_throw();
    P.add(why, 0, Prof::now() - t0);
}

// One launch: the grid of blocks as an nd_range, every block cut into warps of 32.
template <class K>
struct Launch {
    sycl::queue& q;
    dim3 grid, block;
    K kernel;
    const char* name;
    template <class... A>
    void operator()(A... a) const {
        Prof& P = prof();
        if (!P.mode) {
            submit(a...);
            return;
        }
        const double t0 = Prof::now();
        submit(a...);
        const double t1 = Prof::now();
        if (P.mode >= 2) q.wait();
        P.add(name, t1 - t0, Prof::now() - t1);
    }
    template <class... A>
    void submit(A... a) const {
        const K k = kernel;
        q.parallel_for(sycl::nd_range<3>({(size_t) grid.z * block.z, (size_t) grid.y * block.y,
                                          (size_t) grid.x * block.x},
                                         {block.z, block.y, block.x}),
                       [=](sycl::nd_item<3>) [[sycl::reqd_sub_group_size(32)]] { k(a...); });
    }
};
template <class K>
Launch<K> launch(const char* name, cudaStream_t s, dim3 grid, dim3 block, K k, size_t dyn_shared_bytes = 0) {
    if (dyn_shared_bytes > MAYA_SYCL_DYN_SHARED_BYTES) {
        std::fprintf(stderr, "maya (Intel): a launch asked for %zu bytes of run-time shared memory, the build has %d\n",
                     dyn_shared_bytes, (int) MAYA_SYCL_DYN_SHARED_BYTES);
        std::abort();
    }
    return Launch<K>{queue_of(s), grid, block, k, name};
}

template <class KT, class KF>
struct LaunchSel {
    bool last;
    Launch<KT> t;
    Launch<KF> f;
    template <class... A>
    void operator()(A... a) const {
        if (last) t(a...);
        else f(a...);
    }
};
template <class KT, class KF>
LaunchSel<KT, KF> launch_sel(const char* name, bool last, cudaStream_t s, dim3 grid, dim3 block, KT kt, KF kf,
                             size_t dyn_shared_bytes) {
    return LaunchSel<KT, KF>{last, launch(name, s, grid, block, kt, dyn_shared_bytes),
                             launch(name, s, grid, block, kf)};
}

}  // namespace maya::sycl_compat

#define MAYA_LAUNCH(grid, block, stream, ...)                                                                         \
    ::maya::sycl_compat::launch(#__VA_ARGS__, (stream), (grid), (block),                                              \
                                [](auto... maya_a) __attribute__((always_inline)) { __VA_ARGS__(maya_a...); })
#define MAYA_LAUNCH_DYN(grid, block, shared_bytes, stream, ...)                                                       \
    ::maya::sycl_compat::launch(#__VA_ARGS__, (stream), (grid), (block),                                              \
                                [](auto... maya_a) __attribute__((always_inline)) { __VA_ARGS__(maya_a...); },        \
                                (size_t) (shared_bytes))
// (a kernel picked by a bool on the host - its last template argument: one launch or the other, never a pointer)
#define MAYA_LAUNCH_DYN_SEL(grid, block, shared_bytes, stream, last, ...)                                             \
    ::maya::sycl_compat::launch_sel(                                                                                  \
        #__VA_ARGS__, (last), (stream), (grid), (block),                                                              \
        [](auto... maya_a) __attribute__((always_inline)) { __VA_ARGS__, true > (maya_a...); },                       \
        [](auto... maya_a) __attribute__((always_inline)) { __VA_ARGS__, false > (maya_a...); },                      \
        (size_t) (shared_bytes))
#define MAYA_LAUNCH0(grid, block, ...)                                                                                \
    ::maya::sycl_compat::launch(#__VA_ARGS__, nullptr, (grid), (block),                                               \
                                [](auto... maya_a) __attribute__((always_inline)) { __VA_ARGS__(maya_a...); })

namespace maya::sycl_compat {
// the device memory this process holds (cudaMemGetInfo's figure where the driver gives no free-memory reading)
struct DeviceBytes {
    std::mutex m;
    std::unordered_map<void*, std::pair<size_t, int>> of;   // an allocation: its bytes and its device
    std::vector<size_t> held;   // a device's own: one card's allocations are not the others' free memory
    void add(void* p, size_t bytes, int dev) {
        std::lock_guard<std::mutex> lk(m);
        of[p] = {bytes, dev};
        if (held.size() <= (size_t) dev) held.resize((size_t) dev + 1);
        held[(size_t) dev] += bytes;
    }
    void sub(void* p) {
        std::lock_guard<std::mutex> lk(m);
        if (const auto it = of.find(p); it != of.end()) {
            size_t& h = held[(size_t) it->second.second];
            h = h > it->second.first ? h - it->second.first : 0;
            of.erase(it);
        }
    }
    size_t held_on(int dev) {
        std::lock_guard<std::mutex> lk(m);
        return dev >= 0 && (size_t) dev < held.size() ? held[(size_t) dev] : 0;
    }
};
inline DeviceBytes& device_bytes() {
    static DeviceBytes d;
    return d;
}
// whether two of the devices MAYA_GLM_INTEL_DEVICES names reach each other's memory (asked of the runtime once a
// process; fewer than two, or not that way of running: yes)
inline bool cards_reach() {
    static const bool v = [] {
        if (!glm_devices() || sycl_devices().size() < 2) return true;
        int a = 0, b = 0;
#if defined(SYCL_EXT_ONEAPI_PEER_ACCESS)
        try {
            a = sycl_devices()[0].ext_oneapi_can_access_peer(sycl_devices()[1]) ? 1 : 0;
            b = sycl_devices()[1].ext_oneapi_can_access_peer(sycl_devices()[0]) ? 1 : 0;
        } catch (const sycl::exception&) {
        }
#endif
        return a != 0 && b != 0;
    }();
    return v;
}
// pinned host memory a copy between cards that cannot reach each other goes through: a stream its own, the largest of
// its buffers reused, none freed (one may still be under a copy on its stream): kept for the process.  A stream's
// copies are in order, so one copy uses a buffer at a time.
inline void* peer_stage(sycl::queue& q, size_t bytes) {
    struct Stage {
        std::mutex m;
        std::unordered_map<sycl::queue*, std::vector<std::pair<void*, size_t>>> of;
    };
    static Stage st;
    std::lock_guard<std::mutex> lk(st.m);
    auto& v = st.of[&q];
    for (const auto& b : v)
        if (b.second >= bytes) return b.first;
    if (void* p = sycl::malloc_host(bytes, q)) {
        v.push_back({p, bytes});
        return p;
    }
    return nullptr;
}
}  // namespace maya::sycl_compat
inline cudaError_t cudaMalloc(void** p, size_t bytes) {
    if (maya::sycl_compat::forced_max_alloc() && bytes > maya::sycl_compat::forced_max_alloc()) {
        *p = nullptr;
        return cudaErrorMemoryAllocation;
    }
    try {
        *p = sycl::malloc_device(bytes ? bytes : 1, maya::sycl_compat::default_queue());
    } catch (const sycl::exception&) {
        *p = nullptr;
    }
    if (*p) maya::sycl_compat::device_bytes().add(*p, bytes, maya::sycl_compat::current_device());
    return *p ? cudaSuccess : cudaErrorMemoryAllocation;
}
template <class T>
inline cudaError_t cudaMalloc(T** p, size_t bytes) {
    return cudaMalloc((void**) p, bytes);
}
inline cudaError_t cudaFree(void* p) {
    if (p) maya::sycl_compat::device_bytes().sub(p);
    if (p)sycl::free(p, maya::sycl_compat::default_queue());
    return cudaSuccess;
}
inline cudaError_t cudaMemcpy(void* dst, const void* src, size_t bytes, cudaMemcpyKind kind) {
    if (kind == cudaMemcpyHostToHost) std::memcpy(dst, src, bytes);
    else if (bytes) {
        auto& P = maya::sycl_compat::prof();
        const double t0 = P.mode ? P.now() : 0;
        maya::sycl_compat::default_queue().memcpy(dst, src, bytes).wait();
        if (P.mode) P.add("(copy) cudaMemcpy", 0, P.now() - t0, bytes);
    }
    return cudaSuccess;
}
inline cudaError_t cudaMemset(void* dst, int v, size_t bytes) {
    if (bytes) maya::sycl_compat::default_queue().memset(dst, v, bytes).wait();
    return cudaSuccess;
}
inline cudaError_t cudaStreamSynchronize(cudaStream_t s) {
    maya::sycl_compat::sync(maya::sycl_compat::queue_of(s), "(wait) cudaStreamSynchronize");
    return cudaSuccess;
}
inline cudaError_t cudaDeviceSynchronize() {
    maya::sycl_compat::sync(maya::sycl_compat::default_queue(), "(wait) cudaDeviceSynchronize");
    return cudaSuccess;
}

// ---- the host calls of the kernel tests and the engines' launch code
inline cudaError_t cudaGetLastError() { return cudaSuccess; }   // (a failed launch throws: wait_and_throw reports it)
inline cudaError_t cudaPeekAtLastError() { return cudaSuccess; }
inline const char* cudaGetErrorName(cudaError_t e) {
    return e == cudaSuccess ? "cudaSuccess" :
           e == cudaErrorInvalidValue ? "cudaErrorInvalidValue" :
           e == cudaErrorMemoryAllocation ? "cudaErrorMemoryAllocation" :
           e == cudaErrorInvalidDevice ? "cudaErrorInvalidDevice" : "cudaErrorUnknown";
}
inline const char* cudaGetErrorString(cudaError_t e) {
    return e == cudaSuccess ? "no error" :
           e == cudaErrorInvalidValue ? "invalid argument" :
           e == cudaErrorMemoryAllocation ? "out of memory" :
           e == cudaErrorInvalidDevice ? "invalid device ordinal" : "error";
}
inline cudaError_t cudaGetDevice(int* d) {
    *d = maya::sycl_compat::current_device();
    return cudaSuccess;
}
inline cudaError_t cudaSetDevice(int dev) {
    if (dev < 0 || dev >= maya::sycl_compat::device_count()) return cudaErrorInvalidDevice;
    if (maya::sycl_compat::device_count() == 1) return cudaSuccess;   // (one device: nothing to switch)
    maya::sycl_compat::current_device() = dev;
    return cudaSuccess;
}
inline cudaError_t cudaGetDeviceCount(int* n) {
    *n = maya::sycl_compat::device_count();
    return cudaSuccess;
}
struct cudaDeviceProp {
    char name[256];
    size_t totalGlobalMem;
    int major, minor, multiProcessorCount, integrated;
    size_t sharedMemPerBlock, sharedMemPerBlockOptin;
    char luid[8];   // (CUDA's adapter id on Windows: not known here, zero - the engines' NVIDIA-only DXGI lookups find nothing)
};
enum cudaDeviceAttr {
    cudaDevAttrComputeCapabilityMajor,
    cudaDevAttrComputeCapabilityMinor,
    cudaDevAttrMultiProcessorCount,
    cudaDevAttrMaxSharedMemoryPerBlockOptin,
    cudaDevAttrIntegrated,
    cudaDevAttrCanUseHostPointerForRegisteredMem,
    cudaDevAttrCooperativeLaunch = 8   // (6, 7 reserved in glm/maya_glm_sycl.h)
};
namespace maya::sycl_compat {
// Maximum dynamic (extern __shared__) shared memory a block can request on this device and build:
// bounded by both the device's hardware SLM (e.g. 64 KiB on Alchemist, 128 KiB on Battlemage) and
// the compile-time DynShared buffer (MAYA_SYCL_DYN_SHARED_BYTES).
inline size_t max_dyn_shared_bytes(const sycl::device& d) {
    const size_t hw = d.get_info<sycl::info::device::local_mem_size>();
    return hw < (size_t) MAYA_SYCL_DYN_SHARED_BYTES ? hw : (size_t) MAYA_SYCL_DYN_SHARED_BYTES;
}
}  // namespace maya::sycl_compat
// (the engines' kernel classes go by NVIDIA's numbers: an Intel GPU takes the newest plain C++ class, 8.0; a
//  "multiprocessor" - what the split counts are sized by - is taken as 8 execution units)
inline cudaError_t cudaDeviceGetAttribute(int* v, cudaDeviceAttr a, int dev) {
    const sycl::device d = maya::sycl_compat::device_at(dev);
    switch (a) {
        case cudaDevAttrComputeCapabilityMajor: *v = 8; break;
        case cudaDevAttrComputeCapabilityMinor: *v = 0; break;
        case cudaDevAttrMultiProcessorCount: {
            const unsigned u = d.get_info<sycl::info::device::max_compute_units>() / 8;
            *v = u ? (int) u : 1;
            break;
        }
        case cudaDevAttrMaxSharedMemoryPerBlockOptin: *v = (int) maya::sycl_compat::max_dyn_shared_bytes(d); break;
        case cudaDevAttrIntegrated: *v = d.get_info<sycl::info::device::host_unified_memory>() ? 1 : 0; break;
        case cudaDevAttrCanUseHostPointerForRegisteredMem: *v = 0; break;   // (nothing is registered: cudaHostRegister)
        case cudaDevAttrCooperativeLaunch: *v = 0; break;                   // (no grid-wide cooperative launch on SYCL)
    }
    return cudaSuccess;
}
inline cudaError_t cudaGetDeviceProperties(cudaDeviceProp* p, int dev) {
    const sycl::device d = maya::sycl_compat::device_at(dev);
    std::snprintf(p->name, sizeof(p->name), "%s", d.get_info<sycl::info::device::name>().c_str());
    p->totalGlobalMem = d.get_info<sycl::info::device::global_mem_size>();
    cudaDeviceGetAttribute(&p->major, cudaDevAttrComputeCapabilityMajor, dev);
    cudaDeviceGetAttribute(&p->minor, cudaDevAttrComputeCapabilityMinor, dev);
    cudaDeviceGetAttribute(&p->multiProcessorCount, cudaDevAttrMultiProcessorCount, dev);
    p->sharedMemPerBlock = d.get_info<sycl::info::device::local_mem_size>();
    p->sharedMemPerBlockOptin = maya::sycl_compat::max_dyn_shared_bytes(d);
    cudaDeviceGetAttribute(&p->integrated, cudaDevAttrIntegrated, dev);
    return cudaSuccess;
}
enum cudaFuncAttribute { cudaFuncAttributeMaxDynamicSharedMemorySize };
template <class K>
inline cudaError_t cudaFuncSetAttribute(K, cudaFuncAttribute a, int v) {
    if (a == cudaFuncAttributeMaxDynamicSharedMemorySize) {
        const size_t lim = maya::sycl_compat::max_dyn_shared_bytes(
            maya::sycl_compat::device_at(maya::sycl_compat::current_device()));
        if (v < 0 || (size_t) v > lim) return cudaErrorInvalidValue;
    }
    return cudaSuccess;
}
template <class K>
inline cudaError_t cudaOccupancyMaxActiveBlocksPerMultiprocessor(int* n, K, int, size_t dyn_shared_bytes) {
    const size_t lim = maya::sycl_compat::max_dyn_shared_bytes(
        maya::sycl_compat::device_at(maya::sycl_compat::current_device()));
    *n = dyn_shared_bytes <= lim ? 1 : 0;
    return cudaSuccess;
}

// streams: in-order queues of the default one's context (device memory is the context's)
constexpr unsigned cudaStreamNonBlocking = 1;
inline cudaError_t cudaStreamCreate(cudaStream_t* s) {
    auto& q = maya::sycl_compat::default_queue();
    *s = new sycl::queue(q.get_context(), q.get_device(), sycl::property::queue::in_order{});
    return cudaSuccess;
}
inline cudaError_t cudaStreamCreateWithFlags(cudaStream_t* s, unsigned) { return cudaStreamCreate(s); }
namespace maya::sycl_compat {
inline void copy_stream_detach(cudaStream_t s);   // (copy_stream.hpp, below: the prompt's copy stream is let go)
}
inline cudaError_t cudaStreamDestroy(cudaStream_t s) {
    if (s) s->wait_and_throw();
    maya::sycl_compat::copy_stream_detach(s);
    delete s;
    return cudaSuccess;
}
inline cudaError_t cudaMemcpyAsync(void* dst, const void* src, size_t bytes, cudaMemcpyKind kind,
                                   cudaStream_t s = nullptr) {
    if (kind == cudaMemcpyHostToHost) std::memcpy(dst, src, bytes);
    else if (bytes) {
        auto& P = maya::sycl_compat::prof();
        const double t0 = P.mode ? P.now() : 0;
        maya::sycl_compat::queue_of(s).memcpy(dst, src, bytes);
        if (P.mode) P.add("(copy) cudaMemcpyAsync", P.now() - t0, 0, bytes);
    }
    return cudaSuccess;
}
inline cudaError_t cudaMemsetAsync(void* dst, int v, size_t bytes, cudaStream_t s = nullptr) {
    if (bytes) maya::sycl_compat::queue_of(s).memset(dst, v, bytes);
    return cudaSuccess;
}

// events: where a stream has got to, and the host's clock at that point.  An event made for timing (cudaEventCreate)
// is recorded by waiting for its stream.  An event made to order streams (cudaEventDisableTiming) is the stream's
// work up to the record, not waited for: the host goes on submitting, another stream waits for it with
// cudaStreamWaitEvent - an expert's upload then runs beside the products before it instead of stopping the host
// twice an expert, and the card is not left idle between them.  MAYA_SYCL_EVENTS=wait: every event recorded by
// waiting (the form before); under MAYA_SYCL_PROF=2 and more too (a kernel's own time).
constexpr cudaError_t cudaErrorNotReady = 600;
constexpr unsigned cudaEventDefault = 0, cudaEventBlockingSync = 1, cudaEventDisableTiming = 2;
struct MayaSyclEvent {
    std::chrono::steady_clock::time_point t;
    sycl::event ev;       // (deferred: the stream's work up to the record; else an event that has happened)
    int dev = -1;         // (the card whose stream recorded it, among those offered: none until a record; a stream of
                          //  another card never polls it)
    bool timed = true;
    bool watched = false, open = false;   // (a record of the prompt's copy stream: its time is the watcher's - copy_stream.hpp)
};
using cudaEvent_t = MayaSyclEvent*;
namespace maya::sycl_compat {
inline bool events_deferred() {
    static const bool d = [] {
        const char* e = std::getenv("MAYA_SYCL_EVENTS");
        return !(e && std::strcmp(e, "wait") == 0) && prof().mode < 2;
    }();
    return d;
}
inline bool event_done(const sycl::event& e) {
    return e.get_info<sycl::info::event::command_execution_status>() == sycl::info::event_command_status::complete;
}
}  // namespace maya::sycl_compat

#include "copy_stream.hpp"

inline cudaError_t cudaEventCreate(cudaEvent_t* e) {
    *e = new MayaSyclEvent{};
    return cudaSuccess;
}
inline cudaError_t cudaEventCreateWithFlags(cudaEvent_t* e, unsigned flags) {
    *e = new MayaSyclEvent{};
    (*e)->timed = !(flags & cudaEventDisableTiming);
    return cudaSuccess;
}
inline cudaError_t cudaEventDestroy(cudaEvent_t e) {
    if (e) {
        maya::sycl_compat::copy_stream_forget(e);
        e->ev.wait();
    }
    delete e;
    return cudaSuccess;
}
inline cudaError_t cudaEventRecord(cudaEvent_t e, cudaStream_t s = nullptr) {
    // (a timed record on the prompt's copy stream does not stop the thread: the event is the stream's work up to it as
    //  before, and its time is the watcher's - copy_stream.hpp)
    const bool now = e->timed && maya::sycl_compat::copy_stream_is(s) && maya::sycl_compat::copy_records_now();
    if (e->timed ? !now : !maya::sycl_compat::events_deferred()) {
        maya::sycl_compat::sync(maya::sycl_compat::queue_of(s), "(wait) cudaEventRecord");
        e->ev = sycl::event{};
    } else {
        auto& P = maya::sycl_compat::prof();
        const double t0 = P.mode ? P.now() : 0;
        e->ev = maya::sycl_compat::queue_of(s).ext_oneapi_submit_barrier();
        if (P.mode) P.add("(event) cudaEventRecord", P.now() - t0, 0);
        if (now) maya::sycl_compat::copy_stream_note(e);
    }
    e->dev = maya::sycl_compat::sycl_device_index(maya::sycl_compat::queue_of(s).get_device());
    e->t = std::chrono::steady_clock::now();
    return cudaSuccess;
}
inline cudaError_t cudaEventSynchronize(cudaEvent_t e) {
    auto& P = maya::sycl_compat::prof();
    const double t0 = P.mode ? P.now() : 0;
    e->ev.wait_and_throw();
    if (P.mode) P.add("(wait) cudaEventSynchronize", 0, P.now() - t0);
    return cudaSuccess;
}
inline cudaError_t cudaEventQuery(cudaEvent_t e) {
    return maya::sycl_compat::event_done(e->ev) ? cudaSuccess : cudaErrorNotReady;
}
// a stream's next work waits for the event (nothing to do when it has happened)
inline cudaError_t cudaStreamWaitEvent(cudaStream_t s, cudaEvent_t e, unsigned = 0) {
    if (maya::sycl_compat::event_done(e->ev)) return cudaSuccess;
    // (recorded on another card's stream: the host waits for it, and what goes into this stream after is behind it by
    //  construction - a Level Zero event belongs to the context that recorded it, and a stream of another card made to
    //  poll it is a fault: the port's two-card prompt, 2026-11-30)
    if (e->dev >= 0 && e->dev != maya::sycl_compat::sycl_device_index(maya::sycl_compat::queue_of(s).get_device())) {
        auto& P = maya::sycl_compat::prof();
        const double t0 = P.mode ? P.now() : 0;
        e->ev.wait_and_throw();
        if (P.mode) P.add("(wait) cudaStreamWaitEvent, an event another card recorded", P.now() - t0, 0);
        return cudaSuccess;
    }
    auto& P = maya::sycl_compat::prof();
    const double t0 = P.mode ? P.now() : 0;
    maya::sycl_compat::queue_of(s).ext_oneapi_submit_barrier({e->ev});
    if (P.mode) P.add("(event) cudaStreamWaitEvent", P.now() - t0, 0);
    return cudaSuccess;
}
inline cudaError_t cudaEventElapsedTime(float* ms, cudaEvent_t a, cudaEvent_t b) {
    *ms = std::chrono::duration<float, std::milli>(maya::sycl_compat::copy_stream_time(b) -
                                                   maya::sycl_compat::copy_stream_time(a))
              .count();
    return cudaSuccess;
}

// host memory the device reads and writes too (CUDA's mapped / pinned allocations): USM host memory
constexpr unsigned cudaHostAllocDefault = 0, cudaHostAllocPortable = 1, cudaHostAllocMapped = 2;
inline cudaError_t cudaHostAlloc(void** p, size_t bytes, unsigned) {
    *p = sycl::malloc_host(bytes ? bytes : 1, maya::sycl_compat::default_queue());
    return *p ? cudaSuccess : cudaErrorMemoryAllocation;
}
template <class T>
inline cudaError_t cudaHostAlloc(T** p, size_t bytes, unsigned flags) {
    return cudaHostAlloc((void**) p, bytes, flags);
}
template <class T>
inline cudaError_t cudaMallocHost(T** p, size_t bytes) {
    return cudaHostAlloc((void**) p, bytes, 0);
}
inline cudaError_t cudaFreeHost(void* p) { return cudaFree(p); }
template <class T>
inline cudaError_t cudaHostGetDevicePointer(T** dev, void* host, unsigned) {
    *dev = (T*) host;
    return cudaSuccess;
}

// ---- the rest of the engines' host calls (maya-ik2's device layer): the devices MAYA_GLM_INTEL_DEVICES offers, no graphs
constexpr cudaError_t cudaErrorNotSupported = 801;
constexpr cudaError_t cudaErrorPeerAccessAlreadyEnabled = 704;
constexpr cudaMemcpyKind cudaMemcpyDefault = cudaMemcpyDeviceToDevice;   // (USM: the pointers say where they are)
inline cudaError_t cudaStreamQuery(cudaStream_t s) {   // (done or not: answered by waiting - never "not ready")
    maya::sycl_compat::sync(maya::sycl_compat::queue_of(s), "(wait) cudaStreamQuery");
    return cudaSuccess;
}
inline cudaError_t cudaMemcpy2DAsync(void* dst, size_t dpitch, const void* src, size_t spitch, size_t width,
                                     size_t height, cudaMemcpyKind kind, cudaStream_t s = nullptr) {
    if (dpitch == width && spitch == width) return cudaMemcpyAsync(dst, src, width * height, kind, s);
    for (size_t r = 0; r < height; ++r)
        cudaMemcpyAsync((char*) dst + r * dpitch, (const char*) src + r * spitch, width, kind, s);
    return cudaSuccess;
}
// Peer access between the cards where the driver offers it.  MAYA_SYCL_MULTI_DEVICE: multi_runtime enables it at its
// start between every pair, and cudaDeviceEnablePeerAccess asks again for one (a refusal there is the runtime's).
// MAYA_GLM_INTEL_DEVICES: the devices named are in the one context, so a copy from one to another is a copy, and a
// card reads another's memory directly only where the runtime says it may (cudaDeviceCanAccessPeer) and the engine
// has asked for it (cudaDeviceEnablePeerAccess): asked where it is refused, that is answered cudaErrorNotSupported.
inline cudaError_t cudaDeviceCanAccessPeer(int* can, int dev, int peer) {
    *can = 0;
    const int n = maya::sycl_compat::device_count();
    if (n < 2 || dev < 0 || dev >= n || peer < 0 || peer >= n) return cudaSuccess;   // (no peers: as before on Intel)
#if defined(SYCL_EXT_ONEAPI_PEER_ACCESS)
    try {
        sycl::device a = maya::sycl_compat::device_at(dev);   // (ext_oneapi_can_access_peer is not a const member)
        const sycl::device b = maya::sycl_compat::device_at(peer);
        if (a != b && a.get_backend() == sycl::backend::ext_oneapi_level_zero &&
            b.get_backend() == sycl::backend::ext_oneapi_level_zero)
            *can = a.ext_oneapi_can_access_peer(b, sycl::ext::oneapi::peer_access::access_supported) ? 1 : 0;
    } catch (const sycl::exception&) {
    }
#else
    (void) dev, (void) peer;
#endif
    return cudaSuccess;
}
inline cudaError_t cudaDeviceEnablePeerAccess(int peer, unsigned) {
    const int n = maya::sycl_compat::device_count();
    const bool asked = maya::sycl_compat::glm_devices();
    if (asked && (peer < 0 || peer >= n)) return cudaErrorInvalidDevice;
    if (!asked && n < 2) return cudaErrorNotSupported;
    if (asked) {
        int can = 0;
        cudaDeviceCanAccessPeer(&can, maya::sycl_compat::current_device(), peer);
        if (!can) return cudaErrorNotSupported;
    }
#if defined(SYCL_EXT_ONEAPI_PEER_ACCESS)
    try {
        sycl::device a = maya::sycl_compat::device_at(maya::sycl_compat::current_device());
        const sycl::device b = maya::sycl_compat::device_at(peer);
        if (a != b) a.ext_oneapi_enable_peer_access(b);
        return cudaSuccess;
    } catch (const sycl::exception&) {
    }
#else
    (void) peer;
#endif
    return cudaErrorNotSupported;
}
// (the GLM engine turns it off where it asked for it; otherwise there is nothing to turn off, as before on Intel)
inline cudaError_t cudaDeviceDisablePeerAccess(int peer) {
    const int n = maya::sycl_compat::device_count();
    if (!maya::sycl_compat::glm_devices()) return cudaSuccess;
    if (peer < 0 || peer >= n) return cudaErrorInvalidDevice;
#if defined(SYCL_EXT_ONEAPI_PEER_ACCESS)
    try {
        sycl::device a = maya::sycl_compat::device_at(maya::sycl_compat::current_device());
        const sycl::device b = maya::sycl_compat::device_at(peer);
        if (a != b) a.ext_oneapi_disable_peer_access(b);
    } catch (const sycl::exception&) {
    }
#endif
    return cudaSuccess;
}
inline cudaError_t cudaMemcpyPeerAsync(void* dst, int dstDev, const void* src, int srcDev, size_t bytes, cudaStream_t s = nullptr) {
    sycl::queue& q = maya::sycl_compat::queue_of(s);
    if (dstDev == srcDev || maya::sycl_compat::cards_reach())
        return cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDeviceToDevice, s);
    // (cards that cannot reach each other's memory: the copy goes through pinned host memory, each leg on the stream of
    //  the card whose memory it moves - only that card can.  The calling thread waits for the stream given (the source
    //  must be final) and for the copy down; the copy up stays on the stream given when that is the destination's, else
    //  it runs on the destination's own stream and is waited for too: what follows on the stream given is behind it)
    void* stage = maya::sycl_compat::peer_stage(q, bytes);
    if (!stage) return cudaErrorMemoryAllocation;
    maya::sycl_compat::sync(q, "(wait) cudaMemcpyPeerAsync: the stream so far");
    const int n = (int) maya::sycl_compat::sycl_devices().size();
    sycl::queue& from = maya::sycl_compat::sycl_device_queues()[(size_t) (srcDev >= 0 && srcDev < n ? srcDev : 0)];
    sycl::queue& to = maya::sycl_compat::sycl_device_queues()[(size_t) (dstDev >= 0 && dstDev < n ? dstDev : 0)];
    from.memcpy(stage, src, bytes);
    maya::sycl_compat::sync(from, "(wait) cudaMemcpyPeerAsync: the copy down");
    if (q.get_device() == to.get_device()) return cudaMemcpyAsync(dst, stage, bytes, cudaMemcpyHostToDevice, s);
    to.memcpy(dst, stage, bytes);
    maya::sycl_compat::sync(to, "(wait) cudaMemcpyPeerAsync: the copy up");
    return cudaSuccess;
}
inline cudaError_t cudaMemcpyPeer(void* dst, int dstDev, const void* src, int srcDev, size_t bytes) {
    const cudaError_t r = cudaMemcpyPeerAsync(dst, dstDev, src, srcDev, bytes, nullptr);
    if (r == cudaSuccess) maya::sycl_compat::sync(maya::sycl_compat::default_queue(), "(wait) cudaMemcpyPeer");
    return r;
}
// Host memory that exists already cannot be handed to the device in SYCL (only USM host memory is the device's too):
// a registration is refused, and the engines take their paths for memory that is not pinned.
constexpr unsigned cudaHostRegisterDefault = 0, cudaHostRegisterPortable = 1, cudaHostRegisterMapped = 2;
inline cudaError_t cudaHostRegister(void*, size_t, unsigned) { return cudaErrorNotSupported; }
inline cudaError_t cudaHostUnregister(void*) { return cudaSuccess; }
// Free and total device memory.  Total: the device's.  Free: the driver's reading where it gives one (Level Zero's
// sysman), never more than the total less what this process holds - the figure alone where there is no reading.
inline cudaError_t cudaMemGetInfo(size_t* fr, size_t* tot) {
    const sycl::device d = maya::sycl_compat::default_queue().get_device();
    *tot = d.get_info<sycl::info::device::global_mem_size>();
    const size_t held = maya::sycl_compat::device_bytes().held_on(maya::sycl_compat::current_device());
    *fr = *tot > held ? *tot - held : 0;
    if (d.has(sycl::aspect::ext_intel_free_memory)) {
        try {
            const size_t f = d.get_info<sycl::ext::intel::info::device::free_memory>();
            if (f && f < *fr) *fr = f;
        } catch (const sycl::exception&) {
        }
    }
    return cudaSuccess;
}
// graphs: none (a capture is refused; the engines launch one by one where they have no graph)
using cudaGraph_t = void*;
using cudaGraphExec_t = void*;
enum cudaStreamCaptureMode { cudaStreamCaptureModeGlobal, cudaStreamCaptureModeThreadLocal, cudaStreamCaptureModeRelaxed };
enum cudaStreamCaptureStatus { cudaStreamCaptureStatusNone, cudaStreamCaptureStatusActive, cudaStreamCaptureStatusInvalidated };
inline cudaError_t cudaStreamIsCapturing(cudaStream_t, cudaStreamCaptureStatus* s) {
    *s = cudaStreamCaptureStatusNone;
    return cudaSuccess;
}
inline cudaError_t cudaStreamBeginCapture(cudaStream_t, cudaStreamCaptureMode) { return cudaErrorNotSupported; }
inline cudaError_t cudaStreamEndCapture(cudaStream_t, cudaGraph_t* g) {
    *g = nullptr;
    return cudaErrorNotSupported;
}
inline cudaError_t cudaGraphInstantiate(cudaGraphExec_t* e, cudaGraph_t, unsigned long long = 0) {
    *e = nullptr;
    return cudaErrorNotSupported;
}
inline cudaError_t cudaGraphLaunch(cudaGraphExec_t, cudaStream_t) { return cudaErrorNotSupported; }
inline cudaError_t cudaGraphDestroy(cudaGraph_t) { return cudaSuccess; }
inline cudaError_t cudaGraphExecDestroy(cudaGraphExec_t) { return cudaSuccess; }
struct cudaFuncAttributes {
    size_t sharedSizeBytes, constSizeBytes, localSizeBytes;
    int maxThreadsPerBlock, numRegs;
};
template <class K>
inline cudaError_t cudaFuncGetAttributes(cudaFuncAttributes* a, K) {   // (every kernel is in the build: one device code)
    *a = cudaFuncAttributes{};
    return cudaSuccess;
}
inline cudaError_t cudaDriverGetVersion(int* v) {
    *v = 0;
    return cudaSuccess;
}
inline cudaError_t cudaDeviceGetPCIBusId(char* bus, int len, int) {
    if (len > 0) bus[0] = 0;
    return cudaErrorNotSupported;
}
inline cudaError_t cudaLaunchCooperativeKernel(const void*, dim3, dim3, void**, size_t = 0, cudaStream_t = nullptr) {
    return cudaErrorNotSupported;
}
