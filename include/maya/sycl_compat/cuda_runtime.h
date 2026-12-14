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
//   cudaEvent_t                                 the stream's work so far, waited for, and the host's clock there
#include <sycl/sycl.hpp>
#include <sycl/ext/oneapi/experimental/enqueue_functions.hpp>
#include <sycl/ext/oneapi/backend/level_zero.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <map>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>
#include <type_traits>

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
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

// IGC 2.42 (the GPU driver's compiler): its BranchToSelect pass segfaults on experts_gate_up_swiglu_g_kernel at the
// first launch.  The pass is a CFG transform (branches to selects), no arithmetic: off for this process, before the
// driver loads IGC, unless the environment names it.
inline const bool igc_branch_to_select_off = setenv("IGC_EnableBranchToSelect", "0", 0) == 0;

// MAYA_SYCL_MAX_ALLOC_MB=N (tests): a driver that gives at most N MiB in one device allocation - cudaMalloc refuses
// anything larger, as such a driver does (an Arc A-series card on native Linux: 4 GiB).  0: none set.
inline size_t forced_max_alloc() {
    static const size_t v = [] {
        const char* e = std::getenv("MAYA_SYCL_MAX_ALLOC_MB");
        return e && *e ? (size_t) std::atoll(e) << 20 : (size_t) 0;
    }();
    return v;
}

// The devices: CUDA's device numbers.  Every Level Zero GPU the process sees, numbered by ascending PCI address (with
// cards 03 and 43 visible, 0 is 03 and 1 is 43); where the process sees none (ONEAPI_DEVICE_SELECTOR=opencl:cpu: the
// kernel tests on the CPU's OpenCL runtime), the one device the default selector picks.
// One context holds them all (the platform's default context, as one device's queue had before): host memory from
// cudaHostAlloc / cudaMallocHost is a copy's source and destination and a kernel's flag on every card, whatever device
// was current when it was made (USM host memory belongs to a context).  The cost, measured: four threads
// launching at once take 8.93 us a launch in one context against 5.07 in a context each.
// The current device is the calling thread's (cudaSetDevice); a new thread starts on device 0.
// (device enumeration and the thread-local current device as in Intel's SYCLcompat, sycl/include/syclcompat/device.hpp
//  of intel/llvm, Apache-2.0 with LLVM exception: dev_mgr's device list and its per-thread current device id - written
//  again here with the PCI order and the one context)
struct Device {
    sycl::device dev;
    sycl::queue q;             // CUDA's default stream of this device
    std::string pci;           // "0000:03:00.0" (empty: the driver does not say)
    size_t max_alloc = 0;      // the most one allocation may hold: max_mem_alloc_size, or the test's limit when lower
    std::mutex m;              // (held, of)
    std::unordered_map<void*, size_t> of;   // the device memory this process holds here, by allocation
    size_t held = 0;
    std::once_flag side_once;  // a queue beside the default one (glm::host_gate_pf's reads), made at first use
    sycl::queue* side = nullptr;
    sycl::queue* relay = nullptr;   // (MAYA_SYCL_PROF=e) an in-order queue without profiling: cudaEventRecord's relay
};
// An "e" in MAYA_SYCL_PROF: every queue made with profiling on, for the device timestamps of each launch, barrier and
// async copy (the table where Prof is).
inline bool prof_events() {
    static const bool v = [] {
        const char* e = std::getenv("MAYA_SYCL_PROF");
        return e && std::strchr(e, 'e');
    }();
    return v;
}
inline sycl::property_list queue_props() {
    if (prof_events()) return {sycl::property::queue::in_order{}, sycl::property::queue::enable_profiling{}};
    return {sycl::property::queue::in_order{}};
}
struct Devices {
    sycl::context ctx;
    std::vector<Device*> at;   // (never freed: queues outlive every static that may still wait on them)
};
inline Devices& devices() {
    static Devices* D = [] {
        std::vector<sycl::device> gpus;
        for (const sycl::platform& p : sycl::platform::get_platforms())
            if (p.get_backend() == sycl::backend::ext_oneapi_level_zero)
                for (const sycl::device& d : p.get_devices(sycl::info::device_type::gpu)) gpus.push_back(d);
        const auto pci_of = [](const sycl::device& d) {
            return d.has(sycl::aspect::ext_intel_pci_address)
                       ? d.get_info<sycl::ext::intel::info::device::pci_address>()
                       : std::string();
        };
        if (gpus.empty()) gpus.push_back(sycl::device(sycl::default_selector_v));
        std::stable_sort(gpus.begin(), gpus.end(),
                         [&](const sycl::device& a, const sycl::device& b) { return pci_of(a) < pci_of(b); });
        auto* r = new Devices{gpus[0].get_platform().ext_oneapi_get_default_context(), {}};
        // MAYA_SYCL_CTX_PER_CARD=1: each card's queues in a SYCL context of their own, made on the one Level Zero
        // context under the shared SYCL context (make_context, ownership keep).  Memory stays the shared context's
        // (cudaMalloc, cudaHostAlloc), so every card's kernels and copies reach it as before; four threads launching
        // at once then do not meet in one SYCL context (8.3-8.7 us a launch shared against 4.0-4.1 a context
        // each in a launch probe).  On by default: with one shared context the host's memory grows
        // while a pipeline serves, about 11 KiB a generated token, and with a context per card it does not
        // (measured while serving).  MAYA_SYCL_CTX_PER_CARD=0: the one shared context, as before.
        const char* pc = std::getenv("MAYA_SYCL_CTX_PER_CARD");
        const bool per_card = !(pc && std::strcmp(pc, "0") == 0) && gpus.size() > 1 &&
                              gpus[0].get_backend() == sycl::backend::ext_oneapi_level_zero;
        for (const sycl::device& d : gpus) {
            sycl::context c = r->ctx;
            if (per_card)
                c = sycl::make_context<sycl::backend::ext_oneapi_level_zero>(
                    {sycl::get_native<sycl::backend::ext_oneapi_level_zero>(r->ctx), {d},
                     sycl::ext::oneapi::level_zero::ownership::keep});
            Device* x = new Device{d, sycl::queue(c, d, queue_props()), pci_of(d)};
            if (prof_events()) x->relay = new sycl::queue(c, d, sycl::property::queue::in_order{});
            x->max_alloc = d.get_info<sycl::info::device::max_mem_alloc_size>();
            if (forced_max_alloc() && forced_max_alloc() < x->max_alloc) x->max_alloc = forced_max_alloc();
            r->at.push_back(x);
        }
        return r;
    }();
    return *D;
}
inline int device_count() { return (int) devices().at.size(); }
inline int& current_device() {
    static thread_local int d = 0;
    return d;
}
inline Device& device(int d) { return *devices().at[(size_t) d]; }
inline Device& current() { return device(current_device()); }
// the device a queue runs on (-1: none of ours)
inline int device_of(const sycl::queue& q) {
    const Devices& D = devices();
    if (D.at.size() == 1) return 0;
    const sycl::device d = q.get_device();
    for (size_t i = 0; i < D.at.size(); ++i)
        if (D.at[i]->dev == d) return (int) i;
    return -1;
}
// the device whose memory a pointer is (-1: host memory, USM host or not USM at all)
inline int device_of(const void* p) {
    const Devices& D = devices();
    if (D.at.size() == 1) return sycl::get_pointer_type(p, D.ctx) == sycl::usm::alloc::device ? 0 : -1;
    if (sycl::get_pointer_type(p, D.ctx) != sycl::usm::alloc::device) return -1;
    const sycl::device d = sycl::get_pointer_device(p, D.ctx);
    for (size_t i = 0; i < D.at.size(); ++i)
        if (D.at[i]->dev == d) return (int) i;
    return -1;
}

// The current device's default stream (CUDA's stream 0)
inline sycl::queue& default_queue() { return current().q; }
inline size_t max_alloc() { return current().max_alloc; }
// The current GPU's PCI device id (-1: the driver does not say)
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
// the most run-time shared memory a launch gets on d: the build's fixed size, or the device's local memory if smaller
// (the shared-memory attributes answer this, so a kernel sized from them asks what launch() gives)
inline size_t dyn_shared_bytes(const sycl::device& d) {
    const size_t l = d.get_info<sycl::info::device::local_mem_size>();
    return l < (size_t) MAYA_SYCL_DYN_SHARED_BYTES ? l : (size_t) MAYA_SYCL_DYN_SHARED_BYTES;
}
// Every shared array is allocated at least 16-byte aligned, as CUDA's are in practice: the source pass drops a shared
// array's __align__(n), and kernels write narrow arrays as uint4 / float4 (a 2-byte-aligned base faults on the CPU
// device's aligned vector moves).  alignas(T) keeps a stricter alignment the type already has.
template <class T>
struct alignas(T) alignas(16) SharedBox {
    T v;
};
}  // namespace maya::sycl_compat
#define MAYA_SHARED_AS_(decl, ...)                                                                                    \
    decl = ::sycl::ext::oneapi::group_local_memory_for_overwrite<::maya::sycl_compat::SharedBox<__VA_ARGS__>>(        \
               ::maya::sycl_compat::item().get_group())                                                               \
               ->v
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
constexpr cudaError_t cudaErrorMemoryAllocation = 2;
constexpr cudaError_t cudaErrorUnknown = 999;
enum cudaMemcpyKind { cudaMemcpyHostToHost, cudaMemcpyHostToDevice, cudaMemcpyDeviceToHost, cudaMemcpyDeviceToDevice };

namespace maya::sycl_compat {

inline sycl::queue& queue_of(cudaStream_t s) { return s ? *s : default_queue(); }

// CUDA's legacy default stream, a device's: cudaMemcpy and cudaMemset first wait for the work in every blocking stream
// of the device they run on (cudaStreamCreate's, or WithFlags / WithPriority without cudaStreamNonBlocking), cudaFree
// for every stream's and the default queue's of the memory's device.  The streams made, by kind and device; a wait
// takes copies of the queues (sycl::queue is a counted handle), so another thread may destroy a stream meanwhile.  A
// stream belongs to the device current when it was made.
struct Streams {
    struct Of {
        bool blocking;
        int dev;
    };
    std::mutex m;
    std::unordered_map<sycl::queue*, Of> of;
};
inline Streams& streams() {
    static Streams st;
    return st;
}
inline sycl::queue* make_stream(bool blocking) {
    const int dev = current_device();
    auto& d = device(dev).q;
    auto* q = new sycl::queue(d.get_context(), d.get_device(), queue_props());
    std::lock_guard<std::mutex> lk(streams().m);
    streams().of[q] = {blocking, dev};
    return q;
}
// the device a stream belongs to (nullptr: the current one)
inline int stream_device(sycl::queue* q) {
    if (!q || device_count() == 1) return current_device();
    std::lock_guard<std::mutex> lk(streams().m);
    const auto it = streams().of.find(q);
    return it != streams().of.end() ? it->second.dev : device_of(*q);
}
inline void drop_stream(sycl::queue* q) {
    std::lock_guard<std::mutex> lk(streams().m);
    streams().of.erase(q);
}
// A copy or a fill on the card's copy engine is cut into pieces of at most 1 GiB: one copy above about 8 GiB hangs the
// B70's copy engine (compute-runtime #948).  The queues are in order, so the pieces run in order; the last one's event
// stands for the whole.
constexpr size_t kCopySlice = size_t(1) << 30;
inline sycl::event copy_sliced(sycl::queue& q, void* dst, const void* src, size_t bytes) {
    sycl::event e;
    for (size_t at = 0; at < bytes; at += kCopySlice)
        e = q.memcpy((char*) dst + at, (const char*) src + at, std::min(kCopySlice, bytes - at));
    return e;
}
inline sycl::event fill_sliced(sycl::queue& q, void* dst, int v, size_t bytes) {
    sycl::event e;
    for (size_t at = 0; at < bytes; at += kCopySlice) e = q.memset((char*) dst + at, v, std::min(kCopySlice, bytes - at));
    return e;
}
// the streams of device `dev` (-1: of every device) waited for: all of them, or the blocking ones
inline void wait_streams(int dev, bool all) {
    std::vector<sycl::queue> qs;
    {
        std::lock_guard<std::mutex> lk(streams().m);
        for (const auto& [q, of] : streams().of)
            if ((all || of.blocking) && (dev < 0 || of.dev == dev)) qs.push_back(*q);
    }
    for (auto& q : qs) q.wait();
}

// MAYA_SYCL_PROF (a developer's tool of the Intel build): where a run's time goes, by kernel and by host call, a line
// each on stderr at the end.  1: launches, copies and waits counted, with the host's time inside each call (a
// launch's is its submission).  2: every launch waited for as well - a kernel's own time, the run slower for it.
// 3: as 2, and each launch's queue and kernel printed before it is submitted (the last one printed is the one a stuck
// stream is in).  4: printed as 3, not waited for.
// A "t" in the value (MAYA_SYCL_PROF=t, or 1t): the host's time by thread as well, kept by each thread with no lock and
// no wait, so the run's timing is not changed by more than a clock read each call: per host thread, its launches by
// card (calls, seconds inside submission, a histogram of a submission's microseconds), its waits, copies and event
// calls by kind, and the span from its first such call to its last.  A "syclthr" line each at the end.  "t" alone
// leaves the numbered modes off.
// An "e" in the value (MAYA_SYCL_PROF=e): the device's own times, no wait added.  Every queue has profiling on; each
// launch (with its event: queue::parallel_for), event-record barrier, stream-wait barrier and async copy keeps its event
// on its thread; when a thread's host wait (stream or device sync) returns with 16384 or more kept, the finished ones
// are written out - one line each to MAYA_SYCL_PROF_EVFILE (default syclev.txt in the working directory):
//   E <thread> <dev> <host ns before submit> <host ns after> <device submit ns> <device start ns> <device end ns> <what>
// and each host wait W <thread> <dev> <host ns start> <host ns end> <kind>, each writing-out F <thread> <host ns start>
// <host ns end> <n written> <n kept> (the host is off its path then: drop the tokens beside an F).  Host ns are
// steady_clock; device ns are each card's own clock (the host-before / device-submit pairs place them).  What is kept
// when the process ends is not written.
enum ThKind {
    kThWait,         // cudaStreamSynchronize, cudaDeviceSynchronize: the host waits for a stream
    kThWaitRecord,   // cudaEventRecord of a timing event: the host waits for the stream
    kThWaitEvent,    // cudaEventSynchronize, and cudaStreamWaitEvent waited on the host (MAYA_SYCL_XWAIT=host)
    kThWaitQuery,    // cudaStreamQuery: answered by waiting
    kThQuery,        // cudaEventQuery
    kThCopy,         // cudaMemcpy / cudaMemset: the host waits for the device's blocking streams, then the copy
    kThCopyAsync,    // cudaMemcpyAsync / cudaMemsetAsync: submission
    kThRecord,       // cudaEventRecord of an ordering event: a barrier submitted
    kThStreamWait,   // cudaStreamWaitEvent: a barrier on another event submitted
    kThFree,         // cudaFree: waits for the memory's device
    kThKinds
};
inline const char* th_kind_name(int k) {
    static const char* n[kThKinds] = {"wait stream",  "wait event record", "wait event",        "wait stream query",
                                      "event query",  "copy (blocking)",   "copy (async)",      "event record",
                                      "stream wait event", "free"};
    return n[k];
}
struct ThTab {
    static constexpr int kDev = 16, kHist = 64;   // (histogram: 1 us bins, the last everything above)
    int id = 0;
    double first = 0, last = 0;
    double s[kThKinds] = {};
    unsigned long long n[kThKinds] = {};
    double ls[kDev] = {};
    unsigned long long ln[kDev] = {}, hist[kHist] = {};
    const void* lq = nullptr;   // the last launch's queue and its device
    int ld = 0;
    struct Ev {
        sycl::event e;
        const char* what;
        int dev;
        long long h0, h1;
    };
    std::vector<Ev> pend;       // (MAYA_SYCL_PROF=e) the events not yet written out
};
struct Prof {
    struct Row {
        unsigned long long n = 0, bytes = 0;
        double call = 0, wait = 0;
    };
    int mode = 0;
    bool th = false;   // the table by thread
    bool ev = false;   // the device times (prof_events)
    FILE* evf = nullptr;
    std::mutex m;
    std::map<std::string, Row> rows;
    std::vector<ThTab*> ths;   // (under m; never freed: a thread may outlive the print)
    Prof() {
        const char* e = std::getenv("MAYA_SYCL_PROF");
        mode = e ? std::atoi(e) : 0;
        th = e && std::strchr(e, 't');
        ev = prof_events();
        if (ev) {
            const char* f = std::getenv("MAYA_SYCL_PROF_EVFILE");
            evf = std::fopen(f && *f ? f : "syclev.txt", "w");
            if (!evf) std::fprintf(stderr, "maya (Intel): MAYA_SYCL_PROF=e: cannot write %s\n", f && *f ? f : "syclev.txt");
            ev = evf != nullptr;
        }
    }
    static double now() {
        return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
    }
    static long long now_ns() {
        return std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch())
            .count();
    }
    // (e) one command's event kept on this thread
    void ev_keep(sycl::event e, const char* what, int dev, long long h0, long long h1) {
        tab().pend.push_back({std::move(e), what, dev, h0, h1});
    }
    // (e) a host wait done: its line, and the finished events written out when 16384 or more are kept
    void ev_wait(int dev, long long h0, long long h1, int kind) {
        ThTab& t = tab();
        std::fprintf(evf, "W %d %d %lld %lld %s\n", t.id, dev, h0, h1, th_kind_name(kind));
        if (t.pend.size() < 16384) return;
        const long long f0 = now_ns();
        size_t keep = 0, n = 0;
        for (ThTab::Ev& x : t.pend) {
            bool done = false;
            unsigned long long s = 0, a = 0, b = 0;
            try {
                done = x.e.get_info<sycl::info::event::command_execution_status>() ==
                       sycl::info::event_command_status::complete;
                if (done) {
                    s = x.e.get_profiling_info<sycl::info::event_profiling::command_submit>();
                    a = x.e.get_profiling_info<sycl::info::event_profiling::command_start>();
                    b = x.e.get_profiling_info<sycl::info::event_profiling::command_end>();
                }
            } catch (const sycl::exception& ex) {
                std::fprintf(evf, "X %d %d %s %s\n", t.id, x.dev, x.what, ex.what());
                done = true;
                s = a = b = 0;
            }
            if (!done) {
                if (&t.pend[keep] != &x) t.pend[keep] = std::move(x);
                ++keep;
                continue;
            }
            if (a || b)
                std::fprintf(evf, "E %d %d %lld %lld %llu %llu %llu %s\n", t.id, x.dev, x.h0, x.h1, s, a, b, x.what);
            ++n;
        }
        t.pend.resize(keep);
        std::fprintf(evf, "F %d %lld %lld %zu %zu\n", t.id, f0, now_ns(), n, keep);
        std::fflush(evf);
    }
    void add(const char* name, double call, double wait, unsigned long long bytes = 0) {
        std::lock_guard<std::mutex> lk(m);
        Row& r = rows[name];
        ++r.n, r.call += call, r.wait += wait, r.bytes += bytes;
    }
    ThTab& tab() {
        static thread_local ThTab* t = nullptr;
        if (!t) {
            t = new ThTab;
            std::lock_guard<std::mutex> lk(m);
            t->id = (int) ths.size();
            ths.push_back(t);
        }
        return *t;
    }
    // one call of a kind, from t0 to now
    void th_add(int kind, double t0) {
        const double t1 = now();
        ThTab& t = tab();
        if (!t.first) t.first = t0;
        t.last = t1, t.s[kind] += t1 - t0, ++t.n[kind];
    }
    void th_launch(const void* q, int dev, double t0) {
        const double t1 = now();
        ThTab& t = tab();
        if (!t.first) t.first = t0;
        t.last = t1;
        const int d = dev < 0 ? ThTab::kDev - 1 : std::min(dev, ThTab::kDev - 1);
        t.ls[d] += t1 - t0, ++t.ln[d];
        ++t.hist[std::min((int) ((t1 - t0) * 1e6), ThTab::kHist - 1)];
    }
    ~Prof() {
        if (mode)
            for (const auto& [name, r] : rows)
                std::fprintf(stderr, "syclprof\t%llu\t%.6f\t%.6f\t%llu\t%s\n", r.n, r.call, r.wait, r.bytes,
                             name.c_str());
        if (!th) return;
        std::lock_guard<std::mutex> lk(m);
        // syclthr <thread> span <s>; launch <dev> <n> <s>; <kind> <n> <s>; hist <us>:<n> ...
        for (const ThTab* t : ths) {
            std::fprintf(stderr, "syclthr\t%d\tspan\t%.6f\n", t->id, t->last - t->first);
            for (int d = 0; d < ThTab::kDev; ++d)
                if (t->ln[d]) std::fprintf(stderr, "syclthr\t%d\tlaunch dev %d\t%llu\t%.6f\n", t->id, d, t->ln[d], t->ls[d]);
            for (int k = 0; k < kThKinds; ++k)
                if (t->n[k]) std::fprintf(stderr, "syclthr\t%d\t%s\t%llu\t%.6f\n", t->id, th_kind_name(k), t->n[k], t->s[k]);
            std::string h;
            for (int b = 0; b < ThTab::kHist; ++b)
                if (t->hist[b]) h += " " + std::to_string(b) + ":" + std::to_string(t->hist[b]);
            if (!h.empty()) std::fprintf(stderr, "syclthr\t%d\thist us\t%s\n", t->id, h.c_str());
        }
    }
};
inline Prof& prof() {
    static Prof p;
    return p;
}
// the thread table's timer for one host call of a kind: a no-op unless MAYA_SYCL_PROF has "t"
struct ThTime {
    int kind;
    double t0;
    explicit ThTime(int k) : kind(k), t0(prof().th ? Prof::now() : 0) {}
    ~ThTime() {
        if (t0) prof().th_add(kind, t0);
    }
};
// a stream waited for: the host stops till its work is done
inline void sync(sycl::queue& q, const char* why, int kind = kThWait) {
    ThTime tt(kind);
    Prof& P = prof();
    if (P.ev) {
        const long long h0 = Prof::now_ns();
        q.wait_and_throw();
        P.ev_wait(device_of(q), h0, Prof::now_ns(), kind);
        if (!P.mode) return;
    }
    if (!P.mode) {
        q.wait_and_throw();
        return;
    }
    const double t0 = Prof::now();
    q.wait_and_throw();
    P.add(why, 0, Prof::now() - t0);
}

// A launch asks the runtime for no event (sycl_ext_oneapi_enqueue_functions' nd_launch on the queue): nothing waits
// on a launch's own event here (a stream's order is its in-order queue; cudaEventRecord and cudaStreamWaitEvent put a
// barrier on the queue), so the runtime need not make and keep one a kernel.  MAYA_SYCL_EVENTLESS=0: the launch with
// its event (queue::parallel_for), as before.
inline bool eventless_launch() {
    static const bool v = [] {
        const char* e = std::getenv("MAYA_SYCL_EVENTLESS");
        return !(e && std::strcmp(e, "0") == 0);
    }();
    return v;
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
        if (P.ev) {   // (e: the launch with its event, kept; the other modes off for it)
            const long long h0 = Prof::now_ns();
            sycl::event e = q.parallel_for(range(), body(a...));
            const long long h1 = Prof::now_ns();
            ThTab& t = P.tab();
            if (t.lq != (const void*) &q) t.lq = &q, t.ld = device_of(q);
            P.ev_keep(std::move(e), name, t.ld, h0, h1);
            return;
        }
        if (!P.mode && !P.th) {
            submit(a...);
            return;
        }
        const double t0 = Prof::now();
        if (P.mode >= 3) std::fprintf(stderr, "syclrun\t%p\tdev %d\t%s\n", (void*) &q, device_of(q), name);
        submit(a...);
        const double t1 = Prof::now();
        if (P.th) {
            ThTab& t = P.tab();
            if (t.lq != (const void*) &q) t.lq = &q, t.ld = device_of(q);
            P.th_launch(&q, t.ld, t0);
        }
        if (!P.mode) return;
        if (P.mode == 2 || P.mode == 3) q.wait();
        P.add(name, t1 - t0, Prof::now() - t1);
    }
    sycl::nd_range<3> range() const {
        return sycl::nd_range<3>({(size_t) grid.z * block.z, (size_t) grid.y * block.y, (size_t) grid.x * block.x},
                                 {block.z, block.y, block.x});
    }
    template <class... A>
    auto body(A... a) const {
        const K k = kernel;
        return [=](sycl::nd_item<3>) [[sycl::reqd_sub_group_size(32)]] { k(a...); };
    }
    template <class... A>
    void submit(A... a) const {
        if (eventless_launch()) sycl::ext::oneapi::experimental::nd_launch(q, range(), body(a...));
        else q.parallel_for(range(), body(a...));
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
// The device a copy or a fill with no stream runs on: the device memory's (the destination's first), else the current
// device's.  A copy between two cards' memory runs on the destination's default queue: the one context lets a card's
// copy engine reach its peer (measured in tests/sycl_compat_multi_test.cpp).
inline int copy_device(const void* dst, const void* src) {
    if (device_count() == 1) return current_device();
    int d = device_of(dst);
    if (d < 0 && src) d = device_of(src);
    return d < 0 ? current_device() : d;
}
// an async copy's queue: its stream's; with no stream, the default queue of copy_device's device
inline sycl::queue& queue_of_copy(cudaStream_t s, const void* dst, const void* src) {
    return s ? *s : device(copy_device(dst, src)).q;
}
}  // namespace maya::sycl_compat
inline cudaError_t cudaMalloc(void** p, size_t bytes) {
    if (maya::sycl_compat::forced_max_alloc() && bytes > maya::sycl_compat::forced_max_alloc()) {
        *p = nullptr;
        return cudaErrorMemoryAllocation;
    }
    auto& d = maya::sycl_compat::current();
    try {
        *p = sycl::malloc_device(bytes ? bytes : 1, d.dev, maya::sycl_compat::devices().ctx);
    } catch (const sycl::exception&) {
        *p = nullptr;
    }
    if (*p) {
        std::lock_guard<std::mutex> lk(d.m);
        d.of[*p] = bytes, d.held += bytes;
    }
    return *p ? cudaSuccess : cudaErrorMemoryAllocation;
}
template <class T>
inline cudaError_t cudaMalloc(T** p, size_t bytes) {
    return cudaMalloc((void**) p, bytes);
}
// (whatever device is current: the memory's device is the one cudaMalloc counted it on; memory none counted - host
//  memory from cudaHostAlloc - waits for every device's streams)
inline cudaError_t cudaFree(void* p) {
    if (!p) return cudaSuccess;
    namespace sc = maya::sycl_compat;
    sc::ThTime tt(sc::kThFree);
    int dev = -1;
    for (int i = 0; i < sc::device_count() && dev < 0; ++i) {
        auto& d = sc::device(i);
        std::lock_guard<std::mutex> lk(d.m);
        if (const auto it = d.of.find(p); it != d.of.end()) d.held -= it->second, d.of.erase(it), dev = i;
    }
    sc::wait_streams(dev, true);
    if (dev >= 0) sc::device(dev).q.wait();
    else
        for (int i = 0; i < sc::device_count(); ++i) sc::device(i).q.wait();
    sycl::free(p, sc::devices().ctx);
    return cudaSuccess;
}
inline cudaError_t cudaMemcpy(void* dst, const void* src, size_t bytes, cudaMemcpyKind kind) {
    if (kind == cudaMemcpyHostToHost) std::memcpy(dst, src, bytes);
    else if (bytes) {
        namespace sc = maya::sycl_compat;
        sc::ThTime tt(sc::kThCopy);
        auto& P = sc::prof();
        const double t0 = P.mode ? P.now() : 0;
        const int dev = sc::copy_device(dst, src);
        sc::wait_streams(dev, false);
        sc::copy_sliced(sc::device(dev).q, dst, src, bytes).wait();
        if (P.mode) P.add("(copy) cudaMemcpy", 0, P.now() - t0, bytes);
    }
    return cudaSuccess;
}
inline cudaError_t cudaMemset(void* dst, int v, size_t bytes) {
    if (bytes) {
        namespace sc = maya::sycl_compat;
        sc::ThTime tt(sc::kThCopy);
        const int dev = sc::copy_device(dst, nullptr);
        sc::wait_streams(dev, false);
        sc::fill_sliced(sc::device(dev).q, dst, v, bytes).wait();
    }
    return cudaSuccess;
}
inline cudaError_t cudaStreamSynchronize(cudaStream_t s) {
    maya::sycl_compat::sync(maya::sycl_compat::queue_of(s), "(wait) cudaStreamSynchronize");
    return cudaSuccess;
}
inline cudaError_t cudaDeviceSynchronize() {   // (the current device's streams' work, then its default queue's: CUDA's)
    maya::sycl_compat::wait_streams(maya::sycl_compat::current_device(), true);
    maya::sycl_compat::sync(maya::sycl_compat::default_queue(), "(wait) cudaDeviceSynchronize");
    return cudaSuccess;
}

// ---- the host calls of the kernel tests and the engines' launch code
inline cudaError_t cudaGetLastError() { return cudaSuccess; }   // (a failed launch throws: wait_and_throw reports it)
inline cudaError_t cudaPeekAtLastError() { return cudaSuccess; }
inline const char* cudaGetErrorString(cudaError_t e) {
    return e == cudaSuccess ? "no error" : e == cudaErrorMemoryAllocation ? "out of memory" : "error";
}
constexpr cudaError_t cudaErrorInvalidDevice = 101;
inline cudaError_t cudaGetDevice(int* d) {
    *d = maya::sycl_compat::current_device();
    return cudaSuccess;
}
inline cudaError_t cudaSetDevice(int d) {
    if (d < 0 || d >= maya::sycl_compat::device_count()) return cudaErrorInvalidDevice;
    maya::sycl_compat::current_device() = d;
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
    char gcnArchName[256];   // (HIP's AMD architecture, read where Intel compiles the HIP side of a "not NVIDIA"
                             //  condition: empty - no AMD architecture, so no gfx-only path is taken)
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
// (the engines' kernel classes go by NVIDIA's numbers: an Intel GPU takes the newest plain C++ class, 8.0; a
//  "multiprocessor" - what the split counts are sized by - is taken as 8 execution units)
inline cudaError_t cudaDeviceGetAttribute(int* v, cudaDeviceAttr a, int dev) {
    if (dev < 0 || dev >= maya::sycl_compat::device_count()) return cudaErrorInvalidDevice;
    const sycl::device d = maya::sycl_compat::device(dev).dev;
    switch (a) {
        case cudaDevAttrComputeCapabilityMajor: *v = 8; break;
        case cudaDevAttrComputeCapabilityMinor: *v = 0; break;
        case cudaDevAttrMultiProcessorCount: {
            const unsigned u = d.get_info<sycl::info::device::max_compute_units>() / 8;
            *v = u ? (int) u : 1;
            break;
        }
        // (what a launch's run-time shared array can hold: the build's MAYA_SYCL_DYN_SHARED_BYTES, launch() refuses
        //  more - not the device's local memory, which a kernel sized from it would ask for and abort)
        case cudaDevAttrMaxSharedMemoryPerBlockOptin: *v = (int) maya::sycl_compat::dyn_shared_bytes(d); break;
        case cudaDevAttrIntegrated: *v = d.get_info<sycl::info::device::host_unified_memory>() ? 1 : 0; break;
        case cudaDevAttrCanUseHostPointerForRegisteredMem: *v = 0; break;   // (nothing is registered: cudaHostRegister)
        case cudaDevAttrCooperativeLaunch: *v = 0; break;                   // (no grid-wide cooperative launch on SYCL)
    }
    return cudaSuccess;
}
inline cudaError_t cudaGetDeviceProperties(cudaDeviceProp* p, int dev) {
    if (dev < 0 || dev >= maya::sycl_compat::device_count()) return cudaErrorInvalidDevice;
    const sycl::device d = maya::sycl_compat::device(dev).dev;
    std::snprintf(p->name, sizeof(p->name), "%s", d.get_info<sycl::info::device::name>().c_str());
    p->gcnArchName[0] = 0;
    p->totalGlobalMem = d.get_info<sycl::info::device::global_mem_size>();
    cudaDeviceGetAttribute(&p->major, cudaDevAttrComputeCapabilityMajor, dev);
    cudaDeviceGetAttribute(&p->minor, cudaDevAttrComputeCapabilityMinor, dev);
    cudaDeviceGetAttribute(&p->multiProcessorCount, cudaDevAttrMultiProcessorCount, dev);
    p->sharedMemPerBlock = p->sharedMemPerBlockOptin = maya::sycl_compat::dyn_shared_bytes(d);
    cudaDeviceGetAttribute(&p->integrated, cudaDevAttrIntegrated, dev);
    return cudaSuccess;
}
enum cudaFuncAttribute { cudaFuncAttributeMaxDynamicSharedMemorySize };
template <class K>
inline cudaError_t cudaFuncSetAttribute(K, cudaFuncAttribute, int) {
    return cudaSuccess;
}
template <class K>
inline cudaError_t cudaOccupancyMaxActiveBlocksPerMultiprocessor(int* n, K, int, size_t) {
    *n = 1;
    return cudaSuccess;
}

// streams: in-order queues of the current device, in the one context
constexpr unsigned cudaStreamNonBlocking = 1;
inline cudaError_t cudaStreamCreateWithFlags(cudaStream_t* s, unsigned f) {
    *s = maya::sycl_compat::make_stream(!(f & cudaStreamNonBlocking));
    return cudaSuccess;
}
inline cudaError_t cudaStreamCreate(cudaStream_t* s) { return cudaStreamCreateWithFlags(s, 0); }
// (no priorities: the flags as WithFlags')
inline cudaError_t cudaStreamCreateWithPriority(cudaStream_t* s, unsigned f, int) { return cudaStreamCreateWithFlags(s, f); }
inline cudaError_t cudaStreamDestroy(cudaStream_t s) {
    if (s) s->wait_and_throw(), maya::sycl_compat::drop_stream(s);
    delete s;
    return cudaSuccess;
}
inline cudaError_t cudaMemcpyAsync(void* dst, const void* src, size_t bytes, cudaMemcpyKind kind,
                                   cudaStream_t s = nullptr) {
    if (kind == cudaMemcpyHostToHost) std::memcpy(dst, src, bytes);
    else if (bytes) {
        maya::sycl_compat::ThTime tt(maya::sycl_compat::kThCopyAsync);
        auto& P = maya::sycl_compat::prof();
        const double t0 = P.mode ? P.now() : 0;
        const long long h0 = P.ev ? P.now_ns() : 0;
        auto& q = maya::sycl_compat::queue_of_copy(s, dst, src);
        sycl::event c = maya::sycl_compat::copy_sliced(q, dst, src, bytes);
        if (P.ev) P.ev_keep(std::move(c), "(copy async)", s ? maya::sycl_compat::stream_device(s) : maya::sycl_compat::device_of(q), h0, P.now_ns());
        if (P.mode) P.add("(copy) cudaMemcpyAsync", P.now() - t0, 0, bytes);
    }
    return cudaSuccess;
}
inline cudaError_t cudaMemsetAsync(void* dst, int v, size_t bytes, cudaStream_t s = nullptr) {
    if (bytes) {
        maya::sycl_compat::ThTime tt(maya::sycl_compat::kThCopyAsync);
        auto& P = maya::sycl_compat::prof();
        const long long h0 = P.ev ? P.now_ns() : 0;
        auto& q = maya::sycl_compat::queue_of_copy(s, dst, nullptr);
        sycl::event c = maya::sycl_compat::fill_sliced(q, dst, v, bytes);
        if (P.ev) P.ev_keep(std::move(c), "(fill async)", s ? maya::sycl_compat::stream_device(s) : maya::sycl_compat::device_of(q), h0, P.now_ns());
    }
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
    bool timed = true;
    int dev = 0;          // the device of the stream it was recorded on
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
    if (e) e->ev.wait();
    delete e;
    return cudaSuccess;
}
inline cudaError_t cudaEventRecord(cudaEvent_t e, cudaStream_t s = nullptr) {
    e->dev = maya::sycl_compat::stream_device(s);
    if (e->timed || !maya::sycl_compat::events_deferred()) {
        maya::sycl_compat::sync(maya::sycl_compat::queue_of(s), "(wait) cudaEventRecord", maya::sycl_compat::kThWaitRecord);
        e->ev = sycl::event{};
    } else {
        maya::sycl_compat::ThTime tt(maya::sycl_compat::kThRecord);
        auto& P = maya::sycl_compat::prof();
        const double t0 = P.mode ? P.now() : 0;
        const long long h0 = P.ev ? P.now_ns() : 0;
        e->ev = maya::sycl_compat::queue_of(s).ext_oneapi_submit_barrier();
        if (P.ev) {
            // (the event others wait on is a barrier on the card's relay queue, which has no profiling, waiting on the
            //  record: on the V2 adapter a card that waits on another card's profiling event faults)
            P.ev_keep(e->ev, "(event record)", e->dev, h0, P.now_ns());
            e->ev = maya::sycl_compat::device(e->dev).relay->ext_oneapi_submit_barrier({e->ev});
        }
        if (P.mode) P.add("(event) cudaEventRecord", P.now() - t0, 0);
    }
    e->t = std::chrono::steady_clock::now();
    return cudaSuccess;
}
inline cudaError_t cudaEventSynchronize(cudaEvent_t e) {
    maya::sycl_compat::ThTime tt(maya::sycl_compat::kThWaitEvent);
    auto& P = maya::sycl_compat::prof();
    const double t0 = P.mode ? P.now() : 0;
    e->ev.wait_and_throw();
    if (P.mode) P.add("(wait) cudaEventSynchronize", 0, P.now() - t0);
    return cudaSuccess;
}
inline cudaError_t cudaEventQuery(cudaEvent_t e) {
    maya::sycl_compat::ThTime tt(maya::sycl_compat::kThQuery);
    return maya::sycl_compat::event_done(e->ev) ? cudaSuccess : cudaErrorNotReady;
}
namespace maya::sycl_compat {
// MAYA_SYCL_XWAIT=host: a stream that waits for another card's event has the host wait for it (the Windows port's
// answer to a cross-card wait that fails there); else (the default) the stream waits on the card, as for an event of its own card.
inline bool cross_wait_on_host() {
    static const bool h = [] {
        const char* e = std::getenv("MAYA_SYCL_XWAIT");
        return e && std::strcmp(e, "host") == 0;
    }();
    return h;
}
}  // namespace maya::sycl_compat
// a stream's next work waits for the event (nothing to do when it has happened), the event's card's or another's
inline cudaError_t cudaStreamWaitEvent(cudaStream_t s, cudaEvent_t e, unsigned = 0) {
    namespace sc = maya::sycl_compat;
    sc::ThTime tt(sc::kThStreamWait);
    if (sc::event_done(e->ev)) return cudaSuccess;
    auto& P = sc::prof();
    const double t0 = P.mode ? P.now() : 0;
    if (sc::device_count() > 1 && sc::cross_wait_on_host() && sc::stream_device(s) != e->dev) {
        tt.kind = sc::kThWaitEvent;
        e->ev.wait_and_throw();
        if (P.mode) P.add("(wait) cudaStreamWaitEvent, another card's, on the host", 0, P.now() - t0);
        return cudaSuccess;
    }
    const long long h0 = P.ev ? P.now_ns() : 0;
    sycl::event b = sc::queue_of(s).ext_oneapi_submit_barrier({e->ev});
    if (P.ev) P.ev_keep(std::move(b), e->dev != sc::stream_device(s) ? "(stream wait, other card)" : "(stream wait)",
                        sc::stream_device(s), h0, P.now_ns());
    if (P.mode) P.add("(event) cudaStreamWaitEvent", P.now() - t0, 0);
    return cudaSuccess;
}
inline cudaError_t cudaEventElapsedTime(float* ms, cudaEvent_t a, cudaEvent_t b) {
    *ms = std::chrono::duration<float, std::milli>(b->t - a->t).count();
    return cudaSuccess;
}

// host memory the device reads and writes too (CUDA's mapped / pinned allocations): USM host memory
constexpr unsigned cudaHostAllocDefault = 0, cudaHostAllocPortable = 1, cudaHostAllocMapped = 2;
inline cudaError_t cudaHostAlloc(void** p, size_t bytes, unsigned) {
    *p = sycl::malloc_host(bytes ? bytes : 1, maya::sycl_compat::devices().ctx);   // (every card's: the one context)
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

// ---- the rest of the engines' host calls (maya-ik2's device layer): one GPU, no graphs
constexpr cudaError_t cudaErrorNotSupported = 801;
constexpr cudaError_t cudaErrorPeerAccessAlreadyEnabled = 704;
constexpr cudaMemcpyKind cudaMemcpyDefault = cudaMemcpyDeviceToDevice;   // (USM: the pointers say where they are)
inline cudaError_t cudaStreamQuery(cudaStream_t s) {   // (done or not: answered by waiting - never "not ready")
    maya::sycl_compat::sync(maya::sycl_compat::queue_of(s), "(wait) cudaStreamQuery", maya::sycl_compat::kThWaitQuery);
    return cudaSuccess;
}
inline cudaError_t cudaMemcpy2DAsync(void* dst, size_t dpitch, const void* src, size_t spitch, size_t width,
                                     size_t height, cudaMemcpyKind kind, cudaStream_t s = nullptr) {
    if (dpitch == width && spitch == width) return cudaMemcpyAsync(dst, src, width * height, kind, s);
    for (size_t r = 0; r < height; ++r)
        cudaMemcpyAsync((char*) dst + r * dpitch, (const char*) src + r * spitch, width, kind, s);
    return cudaSuccess;
}
// no peers (the engines' peer paths are not offered on Intel yet: a layer pipeline needs none)
inline cudaError_t cudaDeviceCanAccessPeer(int* can, int, int) {
    *can = 0;
    return cudaSuccess;
}
inline cudaError_t cudaDeviceEnablePeerAccess(int, unsigned) { return cudaErrorNotSupported; }
inline cudaError_t cudaDeviceDisablePeerAccess(int) { return cudaSuccess; }
inline cudaError_t cudaMemcpyPeer(void* dst, int, const void* src, int, size_t bytes) {
    return cudaMemcpy(dst, src, bytes, cudaMemcpyDeviceToDevice);
}
inline cudaError_t cudaMemcpyPeerAsync(void* dst, int, const void* src, int, size_t bytes, cudaStream_t s = nullptr) {
    return cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDeviceToDevice, s);
}
// Host memory that exists already cannot be handed to the device in SYCL (only USM host memory is the device's too):
// a registration is refused, and the engines take their paths for memory that is not pinned.
constexpr unsigned cudaHostRegisterDefault = 0, cudaHostRegisterPortable = 1, cudaHostRegisterMapped = 2;
inline cudaError_t cudaHostRegister(void*, size_t, unsigned) { return cudaErrorNotSupported; }
inline cudaError_t cudaHostUnregister(void*) { return cudaSuccess; }
// Free and total device memory.  Total: the device's.  Free: the driver's reading where it gives one (Level Zero's
// sysman), never more than the total less what this process holds - the figure alone where there is no reading.
inline cudaError_t cudaMemGetInfo(size_t* fr, size_t* tot) {   // (the current device's)
    auto& cur = maya::sycl_compat::current();
    const sycl::device d = cur.dev;
    *tot = d.get_info<sycl::info::device::global_mem_size>();
    size_t held = 0;
    {
        std::lock_guard<std::mutex> lk(cur.m);
        held = cur.held;
    }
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
// the device's PCI address, "0000:03:00.0" (refused where the driver does not say)
inline cudaError_t cudaDeviceGetPCIBusId(char* bus, int len, int dev) {
    if (len > 0) bus[0] = 0;
    if (dev < 0 || dev >= maya::sycl_compat::device_count()) return cudaErrorInvalidDevice;
    const std::string& pci = maya::sycl_compat::device(dev).pci;
    if (pci.empty()) return cudaErrorNotSupported;
    if (len > 0) std::snprintf(bus, (size_t) len, "%s", pci.c_str());
    return cudaSuccess;
}
inline cudaError_t cudaLaunchCooperativeKernel(const void*, dim3, dim3, void**, size_t = 0, cudaStream_t = nullptr) {
    return cudaErrorNotSupported;
}
// a launch through a kernel's address (maya-ds4's graphs journal, src/ds4/ds4_pdl.cuh): not offered - a SYCL kernel is
// named at its launch (tools/intel_src_pass.py pdl_calls makes every pdl_launch / raw_launch call a plain launch, and
// the GLM launch hook is not installed on Intel), so nothing reaches this
inline cudaError_t cudaLaunchKernel(const void*, dim3, dim3, void**, size_t = 0, cudaStream_t = nullptr) {
    return cudaErrorNotSupported;
}
