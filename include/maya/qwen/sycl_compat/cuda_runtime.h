// strata/sycl_compat/cuda_runtime.h - the subset of the CUDA runtime API that the Ling-3.2-Air host code uses (engine, model loader, tier store, spec driver, main, tests),
// implemented on SYCL / Level Zero.  It plays the role that include/strata/hip_compat/cuda_runtime.h plays for AMD: the shared host files compile unchanged
// (`#include <cuda_runtime.h>` finds this header first, STRATA_USE_SYCL=1), and only the kernels have SYCL versions (src/ling32/sycl/).
//
// Mapping
//   cudaStream_t        in-order sycl::queue (strata::sy::Stream); the null stream is the device's default stream (also in-order)
//   cudaEvent_t         the sycl::event of a barrier submitted at cudaEventRecord
//   cudaMalloc          sycl::malloc_device;  cudaHostAlloc / cudaMallocHost: sycl::malloc_host (pinned, device-visible, same pointer on the GPU: cudaHostGetDevicePointer returns it)
//   cudaHostRegister    NOT supported on Level Zero (cudaErrorNotSupported): callers fall back to cudaHostAlloc / pageable paths
//   cudaGraph*          NOT supported yet (cudaStreamBeginCapture returns cudaErrorNotSupported); the engine only captures when opt.cuda_graph is set
// A kernel launcher gets the SYCL queue of a stream with strata::sy::queue_of(stream).
#pragma once

#include <sycl/sycl.hpp>

#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

// profiling build (-DSTRATA_SY_PROFILE, see sycl/ling32_sy.hpp sy::launch): the queues record kernel times; the normal build is unchanged
#ifdef MAYA_QWEN_SY_PROFILE
#define MAYA_QWEN_SY_QUEUE_PROPS sycl::property_list{sycl::property::queue::in_order(), sycl::property::queue::enable_profiling()}
#else
#define MAYA_QWEN_SY_QUEUE_PROPS sycl::property_list{sycl::property::queue::in_order()}
#endif

#ifndef MAYA_QWEN_USE_SYCL
#define MAYA_QWEN_USE_SYCL 1
#endif

namespace maya::qwen::sy {

struct Stream {
    sycl::queue q;
    int dev = 0;
};
struct Event {
    sycl::event ev;
    bool recorded = false;
    double host_t = 0;   // steady-clock seconds when the record call returned (cudaEventElapsedTime falls back to it)
};

inline double host_now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

struct DevState {
    sycl::device dev;
    sycl::context ctx;
    Stream* def = nullptr;           // the null stream
    std::atomic<uint64_t> allocated{0};   // bytes of cudaMalloc not yet freed (cudaMemGetInfo fallback when the driver gives no free-memory query)
    std::mutex amu;
    std::unordered_map<void*, size_t> asz;   // size of every live cudaMalloc block: a cudaFree (the tier store's lazy-KV give-back) lowers `allocated` again
    explicit DevState(const sycl::device& d) : dev(d), ctx(d) {}
};

struct Runtime {
    std::vector<DevState*> devs;
    std::mutex mu;
    std::vector<Stream*> streams;    // every stream ever created (cudaDeviceSynchronize)
    int err_last = 0;
    Runtime() {
        // STRATA_SY_RELAXED_LIMITS=1: allocations above the 4 GiB per-allocation limit of Alchemist (Level Zero maxMemAllocSize); must be set before the first SYCL call creates the Level Zero adapter
        if (const char* r = std::getenv("MAYA_SY_RELAXED_LIMITS")) if (r[0] == '1') {
#ifdef _WIN32
            _putenv_s("UR_L0_ENABLE_RELAXED_ALLOCATION_LIMITS", "1");
#else
            setenv("UR_L0_ENABLE_RELAXED_ALLOCATION_LIMITS", "1", 1);
#endif
        }
        // Level Zero GPUs first (ONEAPI_DEVICE_SELECTOR=level_zero:gpu narrows the list already); other backends only when there is no Level Zero GPU
        for (int pass = 0; pass < 2 && devs.empty(); ++pass)
            for (auto& d : sycl::device::get_devices(sycl::info::device_type::gpu))
                if (pass == 1 || d.get_backend() == sycl::backend::ext_oneapi_level_zero) devs.push_back(new DevState(d));
        for (size_t i = 0; i < devs.size(); ++i) {
            auto* s = new Stream{sycl::queue(devs[i]->ctx, devs[i]->dev, MAYA_QWEN_SY_QUEUE_PROPS), static_cast<int>(i)};
            devs[i]->def = s;
            streams.push_back(s);
        }
    }
};
inline Runtime& rt() {
    static Runtime r;
    return r;
}
inline int& cur_dev() {
    static thread_local int d = 0;
    return d;
}
inline DevState& dev_state(int i = -1) {
    auto& r = rt();
    if (i < 0) i = cur_dev();
    if (r.devs.empty()) { std::fprintf(stderr, "strata sycl: no GPU device found (set ONEAPI_DEVICE_SELECTOR=level_zero:gpu)\n"); std::abort(); }
    return *r.devs[static_cast<size_t>(i) < r.devs.size() ? i : 0];
}
// the queue of a stream (nullptr: the default stream of the current device)
inline sycl::queue& queue_of(Stream* s) { return s ? s->q : dev_state().def->q; }

}  // namespace strata::sy

typedef maya::qwen::sy::Stream* cudaStream_t;
typedef maya::qwen::sy::Event* cudaEvent_t;
typedef int cudaError_t;
struct dim3 {
    unsigned x = 1, y = 1, z = 1;
    dim3() = default;
    dim3(unsigned a, unsigned b = 1, unsigned c = 1) : x(a), y(b), z(c) {}
};

enum : int {
    cudaSuccess = 0,
    cudaErrorMemoryAllocation = 2,
    cudaErrorNotReady = 600,
    cudaErrorNotSupported = 801,
    cudaErrorInvalidValue = 1,
    cudaErrorUnknown = 999,
};
enum cudaMemcpyKind { cudaMemcpyHostToHost = 0, cudaMemcpyHostToDevice = 1, cudaMemcpyDeviceToHost = 2, cudaMemcpyDeviceToDevice = 3, cudaMemcpyDefault = 4 };
enum : unsigned {
    cudaHostAllocDefault = 0, cudaHostAllocPortable = 1, cudaHostAllocMapped = 2, cudaHostAllocWriteCombined = 4,
    cudaHostRegisterDefault = 0, cudaHostRegisterPortable = 1, cudaHostRegisterMapped = 2,
    cudaStreamDefault = 0, cudaStreamNonBlocking = 1,
    cudaEventDefault = 0, cudaEventDisableTiming = 2,
};
enum cudaDeviceAttr { cudaDevAttrComputeCapabilityMajor = 75, cudaDevAttrComputeCapabilityMinor = 76, cudaDevAttrMultiProcessorCount = 16, cudaDevAttrMaxSharedMemoryPerBlockOptin = 97 };

struct cudaDeviceProp {
    char name[256];
    size_t totalGlobalMem;
    size_t sharedMemPerBlock;
    int major, minor;
    int multiProcessorCount;
    int maxThreadsPerBlock;
    int warpSize;
    int integrated;
    int unifiedAddressing;
    int pageableMemoryAccess;
    int concurrentManagedAccess;
    int canMapHostMemory;
};

inline const char* cudaGetErrorString(cudaError_t e) {
    switch (e) {
        case cudaSuccess: return "no error";
        case cudaErrorMemoryAllocation: return "out of memory";
        case cudaErrorNotReady: return "not ready";
        case cudaErrorNotSupported: return "not supported on SYCL / Level Zero";
        case cudaErrorInvalidValue: return "invalid value";
        default: return "SYCL runtime error";
    }
}
inline cudaError_t cudaGetLastError() { auto& r = maya::qwen::sy::rt(); int e = r.err_last; r.err_last = 0; return e; }
inline cudaError_t cudaPeekAtLastError() { return maya::qwen::sy::rt().err_last; }
namespace maya::qwen::sy {
inline cudaError_t fail(cudaError_t e) { rt().err_last = e; return e; }
template <class F>
inline cudaError_t guard(F&& f, cudaError_t on_exc = cudaErrorUnknown) {
    try { f(); return cudaSuccess; }
    catch (const sycl::exception& ex) {
        if (std::getenv("MAYA_SY_VERBOSE")) std::fprintf(stderr, "strata sycl: %s\n", ex.what());
        return fail(on_exc);
    }
}
}  // namespace strata::sy

// ---- devices
inline cudaError_t cudaGetDeviceCount(int* n) { *n = static_cast<int>(maya::qwen::sy::rt().devs.size()); return cudaSuccess; }
inline cudaError_t cudaGetDevice(int* d) { *d = maya::qwen::sy::cur_dev(); return cudaSuccess; }
inline cudaError_t cudaSetDevice(int d) {
    if (d < 0 || static_cast<size_t>(d) >= maya::qwen::sy::rt().devs.size()) return maya::qwen::sy::fail(cudaErrorInvalidValue);
    maya::qwen::sy::cur_dev() = d;
    return cudaSuccess;
}
inline cudaError_t cudaGetDeviceProperties(cudaDeviceProp* p, int d) {
    return maya::qwen::sy::guard([&] {
        auto& ds = maya::qwen::sy::dev_state(d);
        std::memset(p, 0, sizeof *p);
        const std::string n = ds.dev.get_info<sycl::info::device::name>();
        std::strncpy(p->name, n.c_str(), sizeof p->name - 1);
        p->totalGlobalMem = ds.dev.get_info<sycl::info::device::global_mem_size>();
        p->sharedMemPerBlock = ds.dev.get_info<sycl::info::device::local_mem_size>();
        p->multiProcessorCount = static_cast<int>(ds.dev.get_info<sycl::info::device::max_compute_units>());
        p->maxThreadsPerBlock = static_cast<int>(ds.dev.get_info<sycl::info::device::max_work_group_size>());
        p->warpSize = 32;
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
        p->integrated = ds.dev.get_info<sycl::info::device::host_unified_memory>() ? 1 : 0;
#pragma clang diagnostic pop
        p->unifiedAddressing = 1;       // USM: a pinned (malloc_host) pointer is valid on the device
        p->pageableMemoryAccess = 0;
        p->canMapHostMemory = 1;
        p->major = 0;                   // no CUDA compute capability: the engine takes its non-tensor-core branches
        p->minor = 0;
    });
}
inline cudaError_t cudaDeviceGetAttribute(int* v, cudaDeviceAttr a, int d) {
    cudaDeviceProp p;
    cudaError_t e = cudaGetDeviceProperties(&p, d);
    if (e != cudaSuccess) return e;
    switch (a) {
        case cudaDevAttrComputeCapabilityMajor: *v = 0; break;
        case cudaDevAttrComputeCapabilityMinor: *v = 0; break;
        case cudaDevAttrMultiProcessorCount: *v = p.multiProcessorCount; break;
        case cudaDevAttrMaxSharedMemoryPerBlockOptin: *v = static_cast<int>(p.sharedMemPerBlock); break;
    }
    return cudaSuccess;
}
inline cudaError_t cudaMemGetInfo(size_t* free_b, size_t* total_b) {
    return maya::qwen::sy::guard([&] {
        auto& ds = maya::qwen::sy::dev_state();
        const size_t total = ds.dev.get_info<sycl::info::device::global_mem_size>();
        size_t fr = 0;
        bool ok = false;
        if (ds.dev.has(sycl::aspect::ext_intel_free_memory)) {
            try { fr = ds.dev.get_info<sycl::ext::intel::info::device::free_memory>(); ok = fr > 0; } catch (...) {}
        }
        if (!ok) { const size_t used = ds.allocated.load(); fr = total > used ? total - used : 0; }   // no driver query (Windows without sysman): our own allocations only
        if (free_b) *free_b = fr;
        if (total_b) *total_b = total;
    });
}
inline cudaError_t cudaDeviceSynchronize() {
    return maya::qwen::sy::guard([&] {
        auto& r = maya::qwen::sy::rt();
        std::vector<maya::qwen::sy::Stream*> ss;
        { std::lock_guard<std::mutex> g(r.mu); ss = r.streams; }
        for (auto* s : ss) s->q.wait_and_throw();
    });
}

// ---- memory
inline cudaError_t cudaMalloc(void** p, size_t n) {
    *p = nullptr;
    auto& ds = maya::qwen::sy::dev_state();
    cudaError_t e = maya::qwen::sy::guard([&] { *p = sycl::malloc_device(n ? n : 1, ds.dev, ds.ctx); }, cudaErrorMemoryAllocation);
    if (e == cudaSuccess && !*p) return maya::qwen::sy::fail(cudaErrorMemoryAllocation);
    if (e == cudaSuccess) { ds.allocated += n; std::lock_guard<std::mutex> g(ds.amu); ds.asz[*p] = n; }
    return e;
}
template <class T>
inline cudaError_t cudaMalloc(T** p, size_t n) { return cudaMalloc(reinterpret_cast<void**>(p), n); }
inline cudaError_t cudaFree(void* p) {
    if (!p) return cudaSuccess;
    auto& ds = maya::qwen::sy::dev_state();
    {
        std::lock_guard<std::mutex> g(ds.amu);
        auto it = ds.asz.find(p);
        if (it != ds.asz.end()) { ds.allocated -= it->second; ds.asz.erase(it); }
    }
    return maya::qwen::sy::guard([&] { sycl::free(p, ds.ctx); });
}
inline cudaError_t cudaHostAlloc(void** p, size_t n, unsigned = 0) {
    *p = nullptr;
    auto& ds = maya::qwen::sy::dev_state();
    // 64 KiB aligned: O_DIRECT / FILE_FLAG_NO_BUFFERING reads (DirectFile) land in these blocks and need 4 KiB aligned buffers
    cudaError_t e = maya::qwen::sy::guard([&] { *p = sycl::aligned_alloc_host(65536, n ? n : 1, ds.ctx); }, cudaErrorMemoryAllocation);
    if (e == cudaSuccess && !*p) return maya::qwen::sy::fail(cudaErrorMemoryAllocation);
    return e;
}
inline cudaError_t cudaMallocHost(void** p, size_t n) { return cudaHostAlloc(p, n, 0); }
template <class T>
inline cudaError_t cudaMallocHost(T** p, size_t n) { return cudaHostAlloc(reinterpret_cast<void**>(p), n, 0); }
inline cudaError_t cudaFreeHost(void* p) {
    if (!p) return cudaSuccess;
    auto& ds = maya::qwen::sy::dev_state();
    return maya::qwen::sy::guard([&] { sycl::free(p, ds.ctx); });
}
inline cudaError_t cudaHostRegister(void*, size_t, unsigned) { return maya::qwen::sy::fail(cudaErrorNotSupported); }
inline cudaError_t cudaHostUnregister(void*) { return cudaSuccess; }
inline cudaError_t cudaHostGetDevicePointer(void** dp, void* hp, unsigned) {
    auto& ds = maya::qwen::sy::dev_state();
    if (sycl::get_pointer_type(hp, ds.ctx) != sycl::usm::alloc::host) return maya::qwen::sy::fail(cudaErrorInvalidValue);   // only malloc_host memory is visible to the device
    *dp = hp;
    return cudaSuccess;
}
inline cudaError_t cudaMemcpy(void* dst, const void* src, size_t n, cudaMemcpyKind = cudaMemcpyDefault) {
    if (!n) return cudaSuccess;
    return maya::qwen::sy::guard([&] { maya::qwen::sy::queue_of(nullptr).memcpy(dst, src, n).wait_and_throw(); });
}
// A copy from ordinary (pageable) host memory: CUDA has read the source by the time cudaMemcpyAsync returns (it stages it), so callers reuse or free the buffer at once (a stack variable, a std::vector).
// Level Zero reads a pageable source when the copy RUNS.  Small pageable sources are therefore copied at enqueue time into a pinned staging block that goes back to the pool when the copy has finished;
// big ones (a copy from an unpinned warm tier) are waited for (the stream is in order, so the wait also drains the work before it).  A pageable destination is waited for as well (CUDA does the same).
// Sources / destinations that are USM (malloc_host, malloc_device) are never touched by this.
namespace maya::qwen::sy {
constexpr size_t kStageBlock = 256 * 1024;
struct StagePool {
    struct Slot { void* p = nullptr; sycl::event ev; bool busy = false; };
    std::mutex mu;
    std::vector<Slot> slots;
    bool reclaim(Slot& s) {
        if (!s.busy) return true;
        try { if (s.ev.get_info<sycl::info::event::command_execution_status>() == sycl::info::event_command_status::complete) { s.busy = false; return true; } } catch (...) { s.busy = false; return true; }
        return false;
    }
    // a free block (waits for the oldest copy when 64 are in flight)
    Slot* acquire() {
        for (auto& s : slots) if (s.p && reclaim(s)) return &s;
        if (slots.size() < 64) {
            auto& ds = dev_state();
            slots.emplace_back();
            slots.back().p = sycl::aligned_alloc_host(4096, kStageBlock, ds.ctx);
            if (!slots.back().p) { slots.pop_back(); return nullptr; }
            return &slots.back();
        }
        slots.front().ev.wait();
        slots.front().busy = false;
        return &slots.front();
    }
};
inline StagePool& stage_pool() { static StagePool* p = new StagePool; return *p; }
inline bool is_usm(const void* p) { return sycl::get_pointer_type(p, dev_state().ctx) != sycl::usm::alloc::unknown; }
}  // namespace strata::sy
inline cudaError_t cudaMemcpyAsync(void* dst, const void* src, size_t n, cudaMemcpyKind = cudaMemcpyDefault, cudaStream_t s = nullptr) {
    if (!n) return cudaSuccess;
    return maya::qwen::sy::guard([&] {
        sycl::queue& q = maya::qwen::sy::queue_of(s);
        const bool src_page = !maya::qwen::sy::is_usm(src), dst_page = !maya::qwen::sy::is_usm(dst);
        if (src_page && !dst_page && n <= maya::qwen::sy::kStageBlock) {
            auto& sp = maya::qwen::sy::stage_pool();
            std::lock_guard<std::mutex> g(sp.mu);
            auto* slot = sp.acquire();
            if (slot) {
                std::memcpy(slot->p, src, n);
                slot->ev = q.memcpy(dst, slot->p, n);
                slot->busy = true;
                return;
            }
        }
        sycl::event ev = q.memcpy(dst, src, n);
        if (src_page || dst_page) ev.wait_and_throw();
    });
}
inline cudaError_t cudaMemset(void* p, int v, size_t n) {
    if (!n) return cudaSuccess;
    return maya::qwen::sy::guard([&] { maya::qwen::sy::queue_of(nullptr).memset(p, v, n).wait_and_throw(); });
}
inline cudaError_t cudaMemsetAsync(void* p, int v, size_t n, cudaStream_t s = nullptr) {
    if (!n) return cudaSuccess;
    return maya::qwen::sy::guard([&] { maya::qwen::sy::queue_of(s).memset(p, v, n); });
}

// ---- streams
inline cudaError_t cudaStreamCreate(cudaStream_t* s) {
    return maya::qwen::sy::guard([&] {
        auto& ds = maya::qwen::sy::dev_state();
        auto* st = new maya::qwen::sy::Stream{sycl::queue(ds.ctx, ds.dev, MAYA_QWEN_SY_QUEUE_PROPS), maya::qwen::sy::cur_dev()};
        { std::lock_guard<std::mutex> g(maya::qwen::sy::rt().mu); maya::qwen::sy::rt().streams.push_back(st); }
        *s = st;
    });
}
inline cudaError_t cudaStreamCreateWithFlags(cudaStream_t* s, unsigned) { return cudaStreamCreate(s); }
inline cudaError_t cudaStreamDestroy(cudaStream_t s) {
    if (!s) return cudaSuccess;
    return maya::qwen::sy::guard([&] {
        s->q.wait_and_throw();
        auto& r = maya::qwen::sy::rt();
        std::lock_guard<std::mutex> g(r.mu);
        for (size_t i = 0; i < r.streams.size(); ++i) if (r.streams[i] == s) { r.streams.erase(r.streams.begin() + i); break; }
        delete s;
    });
}
inline cudaError_t cudaStreamSynchronize(cudaStream_t s) { return maya::qwen::sy::guard([&] { maya::qwen::sy::queue_of(s).wait_and_throw(); }); }

// ---- events
inline cudaError_t cudaEventCreate(cudaEvent_t* e) { *e = new maya::qwen::sy::Event; return cudaSuccess; }
inline cudaError_t cudaEventCreateWithFlags(cudaEvent_t* e, unsigned) { return cudaEventCreate(e); }
inline cudaError_t cudaEventDestroy(cudaEvent_t e) { delete e; return cudaSuccess; }
inline cudaError_t cudaEventRecord(cudaEvent_t e, cudaStream_t s = nullptr) {
    return maya::qwen::sy::guard([&] {
        e->ev = maya::qwen::sy::queue_of(s).ext_oneapi_submit_barrier();
        e->recorded = true;
        e->host_t = maya::qwen::sy::host_now();
    });
}
inline cudaError_t cudaStreamWaitEvent(cudaStream_t s, cudaEvent_t e, unsigned = 0) {
    if (!e->recorded) return cudaSuccess;
    return maya::qwen::sy::guard([&] { maya::qwen::sy::queue_of(s).ext_oneapi_submit_barrier(std::vector<sycl::event>{e->ev}); });
}
inline cudaError_t cudaEventSynchronize(cudaEvent_t e) {
    if (!e->recorded) return cudaSuccess;
    return maya::qwen::sy::guard([&] { e->ev.wait_and_throw(); e->host_t = maya::qwen::sy::host_now(); });
}
inline cudaError_t cudaEventQuery(cudaEvent_t e) {
    if (!e->recorded) return cudaSuccess;
    try {
        return e->ev.get_info<sycl::info::event::command_execution_status>() == sycl::info::event_command_status::complete ? cudaSuccess : cudaErrorNotReady;
    } catch (...) { return maya::qwen::sy::fail(cudaErrorUnknown); }
}
// milliseconds between two recorded events: host clock at the (synchronized) completion; only meaningful after both events were synchronized
inline cudaError_t cudaEventElapsedTime(float* ms, cudaEvent_t a, cudaEvent_t b) {
    *ms = static_cast<float>((b->host_t - a->host_t) * 1e3);
    return cudaSuccess;
}

#ifndef CUDART_CB
#define CUDART_CB
#endif
// ---- host functions in a stream
inline cudaError_t cudaLaunchHostFunc(cudaStream_t s, void (*fn)(void*), void* ud) {
    return maya::qwen::sy::guard([&] { maya::qwen::sy::queue_of(s).submit([=](sycl::handler& h) { h.host_task([=] { fn(ud); }); }); });
}

// ---- CUDA-only kernel attributes (never reached on SYCL; present so that the shared templates in ling32_kernels.hpp compile)
enum cudaFuncAttribute { cudaFuncAttributeMaxDynamicSharedMemorySize = 8 };
template <class F> inline cudaError_t cudaFuncSetAttribute(F, cudaFuncAttribute, int) { return cudaSuccess; }
template <class F> inline cudaError_t cudaOccupancyMaxActiveBlocksPerMultiprocessor(int* n, F, int, size_t) { *n = 1; return cudaSuccess; }

// ---- graphs: not available yet
typedef void* cudaGraph_t;
typedef void* cudaGraphExec_t;
enum cudaStreamCaptureMode { cudaStreamCaptureModeGlobal = 0, cudaStreamCaptureModeThreadLocal = 1, cudaStreamCaptureModeRelaxed = 2 };
inline cudaError_t cudaStreamBeginCapture(cudaStream_t, cudaStreamCaptureMode = cudaStreamCaptureModeGlobal) { return maya::qwen::sy::fail(cudaErrorNotSupported); }
inline cudaError_t cudaStreamEndCapture(cudaStream_t, cudaGraph_t*) { return maya::qwen::sy::fail(cudaErrorNotSupported); }
inline cudaError_t cudaGraphInstantiate(cudaGraphExec_t*, cudaGraph_t, unsigned long long = 0) { return maya::qwen::sy::fail(cudaErrorNotSupported); }
inline cudaError_t cudaGraphLaunch(cudaGraphExec_t, cudaStream_t) { return maya::qwen::sy::fail(cudaErrorNotSupported); }
inline cudaError_t cudaGraphDestroy(cudaGraph_t) { return cudaSuccess; }
inline cudaError_t cudaGraphExecDestroy(cudaGraphExec_t) { return cudaSuccess; }
