#pragma once
// The GLM engine (`maya`) on Intel GPUs: what its CUDA-shaped sources use beyond what the Inkling engine needed.
// Put in front of every source of the GLM engine's Intel targets by the build (CMakeLists.txt, MAYA_ENABLE_SYCL) and
// of nothing else: the compat layer's own headers are untouched, so maya-ik2's Intel build reads what it read before.
#include <cuda_runtime.h>
#ifndef MAYA_GPU_PORTABLE
#define MAYA_GPU_PORTABLE 1   // (as include/maya/gpu_kernel.h: the plain C++ forms of the kernels)
#endif
#include <cuda_fp16.h>
#include <cublas_v2.h>
#ifdef small
#undef small   // (a Windows header's name for char, met through the products' header; the engine has variables of that name)
#endif
#if !defined(_WIN32)
#include <cmath>
using std::isfinite;   // (the kernels name these two without std::, as CUDA's and Windows' headers let them;
using std::isnan;      //  Linux' C++ library has them in std only - WSL2 / Linux build)
#endif

#include <cfloat>
#include <cmath>
#include <cstdint>

// ---- value types
#define __constant__ static const   // (a table with its values in the source; one filled at run time has no Intel form)
#undef __align__
#define __align__(n) alignas(n)   // (the compat layer drops it: there it is only met on shared arrays)
using half = __half;
using half2 = __half2;
struct char4 {
    signed char x, y, z, w;
};
struct ushort4 {
    unsigned short x, y, z, w;
};
inline float __low2float(__half2 h) { return (float) h.x.v; }
inline float __high2float(__half2 h) { return (float) h.y.v; }
inline __half2 __floats2half2_rn(float a, float b) { return __half2{__float2half_rn(a), __float2half_rn(b)}; }
inline __half2 __half2half2(__half h) { return __half2{h, h}; }
inline __half2 make_half2(__half a, __half b) { return __half2{a, b}; }
inline __half2 __hmul2(__half2 a, __half2 b) { return __half2{a.x * b.x, a.y * b.y}; }
inline __half2 __hsub2(__half2 a, __half2 b) {
    return __half2{a.x - b.x, a.y - b.y};
}

// ---- arithmetic with a named rounding: the build keeps IEEE rules and no contraction, so the plain operation is it
inline int __float2int_rn(float x) { return (int) ::sycl::rint(x); }
inline int __float2int_rz(float x) { return (int) x; }
inline float __fdividef(float a, float b) { return a / b; }
inline float __fdiv_rn(float a, float b) { return a / b; }
inline float __fsub_rn(float a, float b) { return a - b; }
inline double __dmul_rn(double a, double b) { return a * b; }
inline double __dadd_rn(double a, double b) { return a + b; }
inline double __dsqrt_rn(double a) { return ::sycl::sqrt(a); }
// (rounded up / down: the next float above / below the nearest - a bound that is never on the wrong side)
inline float __fadd_ru(float a, float b) { return ::sycl::nextafter(a + b, FLT_MAX); }
inline float __fsub_rd(float a, float b) { return ::sycl::nextafter(a - b, -FLT_MAX); }
inline float __fmaf_ru(float a, float b, float c) { return ::sycl::nextafter(::sycl::fma(a, b, c), FLT_MAX); }
inline double __ddiv_rn(double a, double b) { return a / b; }
inline unsigned long long wall_clock64() { return 0; }   // (as clock64)
inline unsigned __umulhi(unsigned a, unsigned b) { return (unsigned) (((unsigned long long) a * b) >> 32); }
inline int __isnanf(float x) { return x != x; }
inline long long clock64() { return 0; }   // (a kernel's own clock: none; the callers only time themselves with it)

// ---- a warp's shuffles with CUDA's width argument (a warp cut into groups of `width` lanes)
namespace maya::sycl_compat {
template <class T>
__forceinline__ T shfl_down_w(T v, unsigned delta, unsigned width) {
    const auto sg = item().get_sub_group();
    const T r = sycl::shift_group_left(sg, v, delta);
    return ((unsigned) sg.get_local_linear_id() % width) + delta < width ? r : v;
}
template <class T>
__forceinline__ T shfl_up_w(T v, unsigned delta, unsigned width) {
    const auto sg = item().get_sub_group();
    const T r = sycl::shift_group_right(sg, v, delta);
    return ((unsigned) sg.get_local_linear_id() % width) >= delta ? r : v;
}
template <class T>
__forceinline__ T shfl_w(T v, unsigned src, unsigned width) {
    const auto sg = item().get_sub_group();
    const unsigned lane = (unsigned) sg.get_local_linear_id();
    return sycl::select_from_group(sg, v, sycl::id<1>((lane / width) * width + (src % width)));
}
template <class T, class V>
__forceinline__ T atomic_or(T* p, V v) {
    return sycl::atomic_ref<T, sycl::memory_order::relaxed, sycl::memory_scope::device>(*p).fetch_or((T) v);
}
template <class T, class V>
__forceinline__ T atomic_max(T* p, V v) {
    return sycl::atomic_ref<T, sycl::memory_order::relaxed, sycl::memory_scope::device>(*p).fetch_max((T) v);
}
template <class T, class V>
__forceinline__ T atomic_min(T* p, V v) {
    return sycl::atomic_ref<T, sycl::memory_order::relaxed, sycl::memory_scope::device>(*p).fetch_min((T) v);
}
template <class T, class V>
__forceinline__ T atomic_exch(T* p, V v) {
    return sycl::atomic_ref<T, sycl::memory_order::relaxed, sycl::memory_scope::device>(*p).exchange((T) v);
}
template <class T, class C, class V>
__forceinline__ T atomic_cas(T* p, C cmp, V v) {   // (CUDA's: the value found, exchanged when it was `cmp`)
    T expected = (T) cmp;
    sycl::atomic_ref<T, sycl::memory_order::relaxed, sycl::memory_scope::device>(*p).compare_exchange_strong(expected,
                                                                                                         (T) v);
    return expected;
}
template <class T>
__forceinline__ T reduce_add(T v) { return sycl::reduce_over_group(item().get_sub_group(), v, sycl::plus<T>()); }
__forceinline__ int syncthreads_count(int pred) {
    return sycl::reduce_over_group(item().get_group(), pred != 0 ? 1 : 0, sycl::plus<int>());
}
// (xor: a mask under the width keeps a lane in its group, so the warp's own shuffle is the answer)
#define MAYA_SYCL_SHFL3_(a, b, c, pick, ...) pick
}  // namespace maya::sycl_compat
#undef __shfl_xor_sync
#undef __shfl_down_sync
#undef __shfl_up_sync
#undef __shfl_sync
#define __shfl_xor_sync(mask, v, m, ...) ::maya::sycl_compat::shfl_xor((v), (unsigned) (m))
#define MAYA_SYCL_SHFL_DOWN3_(v, d) ::maya::sycl_compat::shfl_down((v), (unsigned) (d))
#define MAYA_SYCL_SHFL_DOWN4_(v, d, w) ::maya::sycl_compat::shfl_down_w((v), (unsigned) (d), (unsigned) (w))
#define MAYA_SYCL_SHFL_UP3_(v, d) ::maya::sycl_compat::shfl_up((v), (unsigned) (d))
#define MAYA_SYCL_SHFL_UP4_(v, d, w) ::maya::sycl_compat::shfl_up_w((v), (unsigned) (d), (unsigned) (w))
#define MAYA_SYCL_SHFL3_F(v, l) ::maya::sycl_compat::shfl((v), (unsigned) (l))
#define MAYA_SYCL_SHFL4_F(v, l, w) ::maya::sycl_compat::shfl_w((v), (unsigned) (l), (unsigned) (w))
#define __shfl_down_sync(mask, ...) MAYA_SYCL_SHFL3_(__VA_ARGS__, MAYA_SYCL_SHFL_DOWN4_, MAYA_SYCL_SHFL_DOWN3_)(__VA_ARGS__)
#define __shfl_up_sync(mask, ...) MAYA_SYCL_SHFL3_(__VA_ARGS__, MAYA_SYCL_SHFL_UP4_, MAYA_SYCL_SHFL_UP3_)(__VA_ARGS__)
#define __shfl_sync(mask, ...) MAYA_SYCL_SHFL3_(__VA_ARGS__, MAYA_SYCL_SHFL4_F, MAYA_SYCL_SHFL3_F)(__VA_ARGS__)
#define __reduce_add_sync(mask, v) ::maya::sycl_compat::reduce_add((v))
#define __syncthreads_count(pred) ::maya::sycl_compat::syncthreads_count((pred))
// (a load that another block's write, published with a fence, is seen by: every load is that here)
template <class T>
__forceinline__ T __ldcg(const T* p) { return *(const volatile T*) p; }
#define __threadfence_block() ::sycl::atomic_fence(::sycl::memory_order::seq_cst, ::sycl::memory_scope::work_group)
#define atomicOr(p, v) (::maya::sycl_compat::atomic_or((p), (v)))
#define atomicMax(p, v) (::maya::sycl_compat::atomic_max((p), (v)))
#define atomicMin(p, v) (::maya::sycl_compat::atomic_min((p), (v)))
#define atomicExch(p, v) (::maya::sycl_compat::atomic_exch((p), (v)))
#define atomicCAS(p, c, v) (::maya::sycl_compat::atomic_cas((p), (c), (v)))

// ---- host calls
constexpr cudaError_t cudaErrorInvalidConfiguration = 9;
constexpr cudaStream_t cudaStreamLegacy = nullptr;   // (the default stream)
constexpr unsigned cudaDeviceScheduleSpin = 1, cudaDeviceMapHost = 8;
constexpr cudaDeviceAttr cudaDevAttrClockRate = (cudaDeviceAttr) 6;             // (no answer either: the caller's default)
constexpr cudaDeviceAttr cudaDevAttrMemoryClockRate = (cudaDeviceAttr) 6;       // (not among the compat layer's:
constexpr cudaDeviceAttr cudaDevAttrGlobalMemoryBusWidth = (cudaDeviceAttr) 7;  //  its cudaDeviceGetAttribute's default)
inline cudaError_t cudaInitDevice(int, unsigned, unsigned) { return cudaSuccess; }
inline cudaError_t cudaRuntimeGetVersion(int* v) {
    *v = 0;
    return cudaSuccess;
}
inline cudaError_t cudaStreamCreateWithPriority(cudaStream_t* s, unsigned, int) { return cudaStreamCreate(s); }
inline cudaError_t cudaDeviceGetStreamPriorityRange(int* least, int* greatest) {
    if (least) *least = 0;
    if (greatest) *greatest = 0;
    return cudaSuccess;
}
// A host function in a stream's order.  First form: the stream's work so far is waited for and the function runs in
// the caller's thread - the order CUDA gives, without its overlap.
typedef void (*cudaHostFn_t)(void*);
inline cudaError_t cudaLaunchHostFunc(cudaStream_t s, cudaHostFn_t fn, void* data) {
    maya::sycl_compat::sync(maya::sycl_compat::queue_of(s), "(wait) cudaLaunchHostFunc");
    fn(data);
    return cudaSuccess;
}
// rows of `width` bytes between two pitches
inline cudaError_t cudaMemcpy2D(void* dst, size_t dpitch, const void* src, size_t spitch, size_t width, size_t height,
                                cudaMemcpyKind kind) {
    for (size_t r = 0; r < height; ++r) {
        const cudaError_t e = cudaMemcpy((char*) dst + r * dpitch, (const char*) src + r * spitch, width, kind);
        if (e != cudaSuccess) return e;
    }
    return cudaSuccess;
}
// graphs: none on Intel (a capture is refused, cuda_runtime.h) - the names the engine's graph code is written with
using cudaGraphNode_t = void*;
enum cudaGraphNodeType { cudaGraphNodeTypeKernel, cudaGraphNodeTypeMemcpy, cudaGraphNodeTypeMemset };
struct cudaKernelNodeParams {
    void* func;
    dim3 grid, block;   // (CUDA's gridDim, blockDim: the engine reads the function alone)
    unsigned sharedMemBytes;
    void** kernelParams;
    void** extra;
};
inline cudaError_t cudaGraphGetNodes(cudaGraph_t, cudaGraphNode_t*, size_t* n) {
    if (n) *n = 0;
    return cudaErrorNotSupported;
}
inline cudaError_t cudaGraphNodeGetType(cudaGraphNode_t, cudaGraphNodeType*) { return cudaErrorNotSupported; }
inline cudaError_t cudaGraphKernelNodeGetParams(cudaGraphNode_t, cudaKernelNodeParams*) { return cudaErrorNotSupported; }
inline cudaError_t cudaGraphInstantiate(cudaGraphExec_t* e, cudaGraph_t, cudaGraphNode_t*, char*, size_t) {
    *e = nullptr;
    return cudaErrorNotSupported;
}
inline cudaError_t cudaFuncGetName(const char** name, const void*) {
    *name = nullptr;
    return cudaErrorNotSupported;
}
inline cudaError_t cudaGraphUpload(cudaGraphExec_t, cudaStream_t) { return cudaErrorNotSupported; }

// ---- BLAS
#define CUBLAS_GEMM_DEFAULT_TENSOR_OP CUBLAS_GEMM_DEFAULT
inline cublasStatus_t cublasSetWorkspace(cublasHandle_t, void*, size_t) { return CUBLAS_STATUS_SUCCESS; }
inline cublasStatus_t cublasSgemmStridedBatched(cublasHandle_t h, cublasOperation_t ta, cublasOperation_t tb, int m,
                                                int n, int k, const float* alpha, const float* A, int lda,
                                                long long a_stride, const float* B, int ldb, long long b_stride,
                                                const float* beta, float* C, int ldc, long long c_stride, int batch) {
    return maya::sycl_compat::gemm(h, ta, tb, m, n, k, *alpha, A, CUDA_R_32F, lda, a_stride, B, CUDA_R_32F, ldb,
                                   b_stride, *beta, C, CUDA_R_32F, ldc, c_stride, batch);
}

// ---- a failure the runtime throws (a kernel the driver's compiler refuses, a launch it cannot place, memory it
// cannot give) and nothing catches: its message before the program stops, where CUDA would have returned an error
#include <cstdio>
#include <cstdlib>
#include <exception>
namespace maya::sycl_compat::glm {
struct UncaughtNote {
    UncaughtNote() {
        std::set_terminate([] {
            if (std::exception_ptr e = std::current_exception()) {
                try {
                    std::rethrow_exception(e);
                } catch (const std::exception& x) {
                    std::fprintf(stderr, "maya (Intel): stopped on an uncaught error: %s\n", x.what());
                } catch (...) {
                    std::fprintf(stderr, "maya (Intel): stopped on an uncaught error of an unknown kind\n");
                }
            }
            std::fflush(stderr);
            std::abort();
        });
    }
};
inline const UncaughtNote uncaught_note{};
}  // namespace maya::sycl_compat::glm

// ---- Windows: the RAM tier's "pinned" memory is USM host memory, which the driver makes resident for the card at
// every launch - Windows bounds it by the process's system-memory budget for that adapter (a launch past it fails
// with "out of device memory", long after the allocation was given).  The engine already sizes the tier under that
// budget where it can read it (DXGI, the adapter found by its LUID); these device properties carry no LUID, so the
// Intel copy finds the adapter by its name (tools/intel_src_pass.py, LINE_PATCH).
#include <cstring>
namespace maya::sycl_compat::glm {
template <class Desc, class Prop>
inline bool same_adapter(const Desc& d, const Prop& p) {
    char n[sizeof d.Description / sizeof d.Description[0]];
    size_t i = 0;
    for (; i + 1 < sizeof n && d.Description[i] != 0; ++i) n[i] = (char) d.Description[i];
    n[i] = 0;
    return std::strcmp(n, p.name) == 0;
}

// ---- one plain line at the start: where the model is held (the engine's own tiers, as it sized them)
template <class Model>
inline void held_line(const Model& m) {
    const auto st = m.fast_stats();
    double dense = 0.0;
    for (const auto& r : m.vram_report()) dense += (double) r.weights / 1073741824.0;
    std::fprintf(stderr, "maya (Intel): the model is held: %.1f GiB in VRAM (dense weights %.1f, experts %.1f), %.1f GiB "
                         "of experts in RAM, %.1f GiB of experts at the helper's, %.1f GiB of experts read from the drive "
                         "when a token needs them\n",
                 dense + st.pool_gb, dense, st.pool_gb, st.ram_gb, st.helper_gb, st.unheld_gb);
}
}  // namespace maya::sycl_compat::glm

// ---- a kernel's reads of what the host writes while the kernel runs, and its stores that the host reads while it
// runs.  A volatile read is answered from the card's cache on an Intel GPU: a spin on it keeps its first value (this
// route's authors measured it on an Arc B580, the port on an Arc Pro B60, a system-scope atomic load as well).  The
// compiler's uncached hint, L1 and L3, goes to memory every time (tests/sycl_host_doorbell.cpp).  host_written is a
// spin's read: fenced, so that the load stays in the loop.  host_read is one read after such a spin: the answer's
// payload.  host_publish is a kernel's store that a host thread waits for: on two Arc Pro B60s a plain store is seen
// while the kernel runs, and the port measured an A770 on which it was seen when the kernel ended.  Without the
// compiler's header, and on the host: the plain forms.
#if defined(__has_include)
#if __has_include(<sycl/ext/intel/experimental/cache_control_properties.hpp>)
#include <sycl/ext/intel/experimental/cache_control_properties.hpp>
#define MAYA_SYCL_UNCACHED 1
#endif
#endif
#include <type_traits>
namespace maya::sycl_compat::glm {
#if defined(MAYA_SYCL_UNCACHED) && defined(__SYCL_DEVICE_ONLY__)
using UncachedRead = decltype(sycl::ext::oneapi::experimental::properties(
    sycl::ext::intel::experimental::read_hint<sycl::ext::intel::experimental::cache_control<
        sycl::ext::intel::experimental::cache_mode::uncached, sycl::ext::oneapi::experimental::cache_level::L1,
        sycl::ext::oneapi::experimental::cache_level::L3>>));
using UncachedWrite = decltype(sycl::ext::oneapi::experimental::properties(
    sycl::ext::intel::experimental::write_hint<sycl::ext::intel::experimental::cache_control<
        sycl::ext::intel::experimental::cache_mode::uncached, sycl::ext::oneapi::experimental::cache_level::L1,
        sycl::ext::oneapi::experimental::cache_level::L3>>));
#endif
// a value the host writes while the kernel polls it: read from memory at every poll (the kernels' polls sit beside a
// clock read on CUDA; without one the read may be taken out of the loop) - tools/intel_src_pass.py, LINE_PATCH
template <class T>
__forceinline__ T host_written(const T& x) {
#if defined(MAYA_SYCL_UNCACHED) && defined(__SYCL_DEVICE_ONLY__)
    using V = std::remove_cv_t<T>;
    sycl::atomic_fence(sycl::memory_order::acquire, sycl::memory_scope::system);
    sycl::ext::oneapi::experimental::annotated_ptr<V, UncachedRead> u(const_cast<V*>(&x));
    return u[0];
#else
    return *(const volatile T*) &x;
#endif
}
template <class T>
__forceinline__ T host_read(const T& x) {
#if defined(MAYA_SYCL_UNCACHED) && defined(__SYCL_DEVICE_ONLY__)
    using V = std::remove_cv_t<T>;
    sycl::ext::oneapi::experimental::annotated_ptr<V, UncachedRead> u(const_cast<V*>(&x));
    return u[0];
#else
    return *(const volatile T*) &x;
#endif
}
template <class T>
__forceinline__ void host_publish(T& x, const T& v) {
#if defined(MAYA_SYCL_UNCACHED) && defined(__SYCL_DEVICE_ONLY__)
    using V = std::remove_cv_t<T>;
    sycl::ext::oneapi::experimental::annotated_ptr<V, UncachedWrite> u(&x);
    u[0] = v;
    sycl::atomic_fence(sycl::memory_order::release, sycl::memory_scope::system);
#else
    *(volatile T*) &x = v;
#endif
}
// a kernel's poll of what other work-items write while it runs (the combined wait-and-fetch kernel's other blocks
// wait for its first): an atomic load, which is served where the store landed - a volatile load of it can be answered
// from a cache (the port's barrier: a volatile poll hung in 6 of 6 staggered runs on an Arc Pro B60)
template <class T>
__forceinline__ T device_written(const T& x) {
#if defined(__SYCL_DEVICE_ONLY__)
    using V = std::remove_cv_t<T>;
    return sycl::atomic_ref<V, sycl::memory_order::relaxed, sycl::memory_scope::device,
                            sycl::access::address_space::generic_space>(*const_cast<V*>(&x)).load();
#else
    return *(const volatile T*) &x;
#endif
}
// a kernel's own wait for the host's answer is bounded in reads: 1.5 to 1.7 us a read on an Arc Pro B60
// (tests/sycl_host_doorbell.cpp), so these are about 3 s there, and under the xe driver's job timeout of 5 s while a
// read stays under 2.5 us. A kernel's clock reads 0 on this route, and a spin that never ends is a job the driver
// resets (it ends a job that runs or waits past 5 s, and everything queued behind it is lost); past the bound the wait
// gives up as the engine's own does, with the stall written to its record.
inline constexpr unsigned long long wait_reads() { return 2000000ull; }
}  // namespace maya::sycl_compat::glm

// ---- the decode's hand-offs between the card and the host
// "is this stream's work done?" asked without waiting: the compat layer answers by waiting, and the GLM engine asks
// while a kernel of that stream waits for the asking thread's own answer
namespace maya::sycl_compat::glm {
inline cudaError_t stream_query(cudaStream_t s) {
    return event_done(queue_of(s).ext_oneapi_submit_barrier()) ? cudaSuccess : cudaErrorNotReady;
}
}  // namespace maya::sycl_compat::glm
#define cudaStreamQuery(s) (::maya::sycl_compat::glm::stream_query((s)))

// ---- a kernel that waits for the host's answer.  On CUDA the decode's wait kernels poll host-mapped memory until
// the service thread has written its answer.  On an Intel card a running kernel does not see what the host writes
// meanwhile (measured on an Arc B580: the kernel polled forever with the answer in place) - what is there when the
// kernel starts is what it reads.  So on Intel the launching thread does the waiting: the stream's work so far is
// awaited, the sequence number the route asked an answer for is read back, and the wait kernel is launched once the
// host's answer carries it (tools/intel_src_pass.py, LINE_PATCH: in front of each wait kernel's launch).
#include <chrono>
#include <thread>
namespace maya::sycl_compat::glm {
// ---- MAYA_GLM_INTEL_KERNEL_WAITS=1: the waits are the kernels' own again.  Their polls and their reads of the answer
// go to memory (host_written, host_read), so a kernel sees the host's answer while it runs, and the launching thread
// runs ahead as it does on CUDA: no gate stands in front of a wait kernel.  No thread then waits for the stream to read
// a plan back, so the tier is the engine's pinned one and the fetch is the fetch kernel's (host_fetch_on is false).
// Off, or 0: the gates of today.  The streamed fetch (MAYA_GLM_STREAM_FETCH=1) and the batched rows' wait are not for
// it: their waits keep no bound in reads.
inline bool kernel_waits_on() {
    static const bool on = [] {
        const char* e = std::getenv("MAYA_GLM_INTEL_KERNEL_WAITS");
        return e != nullptr && std::atoi(e) != 0;
    }();
    return on;
}
inline void host_gate(cudaStream_t s, const unsigned int* need_dev, const volatile unsigned int* answer_host) {
    if (need_dev == nullptr || answer_host == nullptr || kernel_waits_on()) return;
    unsigned int need = 0;
    Prof& P = prof();
    const double p0 = P.mode ? Prof::now() : 0.0;
    queue_of(s).memcpy(&need, need_dev, sizeof need).wait();
    const double p1 = P.mode ? Prof::now() : 0.0;
    if (P.mode) P.add("(gate) the stream awaited, the asked number read back", 0, p1 - p0);
    if (need == 0u) return;
    struct Spun {   // (MAYA_SYCL_PROF: the host's own answer awaited after the stream was done)
        Prof& P;
        double t;
        ~Spun() {
            if (P.mode) P.add("(gate) the host's answer awaited", 0, Prof::now() - t);
        }
    } spun{P, p1};
    const auto t0 = std::chrono::steady_clock::now();
    for (unsigned n = 0; *answer_host != need; ++n) {
        if ((n & 1023u) == 1023u) {
            std::this_thread::yield();
            if (std::chrono::steady_clock::now() - t0 > std::chrono::seconds(120)) {
                std::fprintf(stderr, "maya (Intel): the host's answer %u did not come in 120 s (it holds %u)\n", need,
                             (unsigned) *answer_host);
                std::fflush(stderr);
                std::abort();
            }
        }
    }
}

// ---- the predicted experts' copies (MAYA_GLM_PREFETCH_N with MAYA_GLM_PF_CE).  The service thread issues the next
// layer's predicted experts as copies on a stream of its own and then copies the route's number into a flag in device
// memory; CUDA's moe_pf_wait kernel polls that flag.  A kernel that polls for what another queue's copy writes is the
// wait kernels' case again, so the launching thread reads the two numbers itself - on a queue of its own, so none of
// the stream's work stands in front of the reads - until the flag carries the asked number (written one layer ago,
// before this layer's gate).  true: the wait is done here, no kernel.  MAYA_GLM_INTEL_PF_GATE=0: the kernel.
inline bool host_gate_pf(cudaStream_t s, const unsigned int* need_dev, const unsigned int* flag_dev) {
    static const bool on = [] {
        const char* e = std::getenv("MAYA_GLM_INTEL_PF_GATE");
        return e == nullptr || std::atoi(e) != 0;
    }();
    if (!on || need_dev == nullptr || flag_dev == nullptr || kernel_waits_on()) return false;
    static sycl::queue side(queue_of(s).get_context(), queue_of(s).get_device());
    Prof& P = prof();
    const double p0 = P.mode ? Prof::now() : 0.0;
    unsigned int need = 0, flag = 0;
    side.memcpy(&need, need_dev, sizeof need).wait();
    if (need != 0u) {
        const auto t0 = std::chrono::steady_clock::now();
        for (;;) {
            side.memcpy(&flag, flag_dev, sizeof flag).wait();
            if ((int) (flag - need) >= 0) break;
            if (std::chrono::steady_clock::now() - t0 > std::chrono::seconds(20)) {   // (as the kernel: give up, go on)
                static bool said = false;
                if (!said) std::fprintf(stderr, "maya (Intel): predicted copies %u not seen in 20 s (flag %u)\n", need,
                                        flag);
                said = true;
                break;
            }
            std::this_thread::yield();
        }
    }
    if (P.mode) P.add("(gate) the predicted experts' copies awaited", 0, Prof::now() - p0);
    return true;
}

// ---- a decoded token's fetch by the host.  After a layer's route the experts that are not in VRAM are copied into
// their planned slots: the RAM tier's by their host address (the route wrote it to fetch_src), the drive's from where
// the host's answer says it read them.  The engine's fetch kernel reads host memory from inside a kernel - on an Arc
// B580 7.9 GiB/s, with the card doing nothing else, and only after the drive's answer.  Here the launching thread,
// which already waits for the stream at the gate, reads the plan back with the asked number and issues the copies
// itself as queue copies (12 - 13 GiB/s): the RAM tier's at once - they run while the host waits for the drive -,
// the drive's as soon as the answer is there.  The same bytes land in the same slots before the experts' kernels
// run (the stream is in order), so the tokens are the fetch kernel's.  The caller names the plan and the size of an
// expert first (host_fetch_hint, the token path's layer step); a wait without a hint is the plain gate and the
// fetch kernel.  MAYA_GLM_INTEL_HFETCH=0: the fetch kernel everywhere.  (tools/intel_src_pass.py, LINE_PATCH.)
struct HostFetch {
    const void* key = nullptr;   // the plan the hint and the done mark belong to (its fetch_src)
    int k = 0;
    size_t bytes = 0;
    bool done = false;
};
inline HostFetch& host_fetch_state() {
    static thread_local HostFetch h;
    return h;
}
inline bool host_fetch_on() {
    static const bool on = [] {
        const char* e = std::getenv("MAYA_GLM_INTEL_HFETCH");
        const char* sf = std::getenv("MAYA_GLM_STREAM_FETCH");   // (chunks sent on as they land: the kernel's own way)
        return (e == nullptr || std::atoi(e) != 0) && (sf == nullptr || std::atoi(sf) == 0) && !kernel_waits_on();
    }();
    return on;
}
inline void host_fetch_hint(const void* key, int k, size_t blob_bytes) {
    HostFetch& h = host_fetch_state();
    h.key = key, h.k = k < 8 ? k : 8, h.bytes = (blob_bytes + 15) / 16 * 16, h.done = false;
}
// the fetch kernel's launch asks: did the gate copy this plan's experts already?
inline bool host_fetch_done(const void* key) {
    HostFetch& h = host_fetch_state();
    const bool done = h.done && h.key == key;
    h.key = nullptr, h.done = false;
    return done;
}
// ---- the RAM tier in ordinary memory.  The engine pins its RAM tier (cudaHostAlloc); here that is memory the card's
// kernels can read, which the driver keeps resident for the card - and Windows bounds it by the process's budget for
// the adapter (46.97 GB on a 64 GB PC: 10 GiB of experts stayed on the drive with the RAM for them free).  With the
// fetch by the host nothing on the card reads the tier any more: a queue copy takes its source from any memory.  So
// the tier's blocks are ordinary committed memory, the pinning budget does not size it (the engine's own rule does:
// the free RAM less its headroom), and what is short still comes from the drive.  Where a kernel would read the tier
// the host copies instead (host_fetch_all, host_prefetch); a setting whose kernel polls the tier (MAYA_GLM_STREAM_FETCH)
// or MAYA_GLM_INTEL_HFETCH=0 keeps the tier as it was, and so does MAYA_GLM_INTEL_PLAIN_RAM=0.
// This is Windows' tier, and Linux's where the pages cannot be held.  On Linux the tier is the engine's pinned one, its
// pages held (maya_glm_held.h), wherever they can be: a copy out of ordinary memory goes through a holding buffer, and
// the card's fetch is the slower for it - an Arc Pro B60, GLM Maya-XS, one card on PCIe x8 reads a 2K prompt 177 -> 182
// tok/s, an 8K prompt 443 -> 469 and decodes at 9.9 -> 11.0 tokens/s; one on PCIe x4 80 -> 83, 280 -> 283 and 7.2 -> 7.7
// (2026-12-18).  MAYA_GLM_INTEL_PLAIN_RAM=1 asks for the ordinary tier on Linux as well.
// (tools/intel_src_pass.py, LINE_PATCH: pin_alloc / pin_free, the tier's piece and its release, glm_pin_budget.)
}  // namespace maya::sycl_compat::glm
#include <cstdlib>
#include <mutex>
#include <unordered_map>
#if defined(_WIN32)
#include <malloc.h>
#endif
#include "maya_glm_held.h"
namespace maya::sycl_compat::glm {
inline bool plain_tier_on() {
    static const bool on = [] {
        const char* e = std::getenv("MAYA_GLM_INTEL_PLAIN_RAM");
        if (!host_fetch_on()) return false;
#if defined(_WIN32)
        return e == nullptr || std::atoi(e) != 0;
#else
        return e != nullptr ? std::atoi(e) != 0 : !held_on();
#endif
    }();
    return on;
}
struct PlainBlocks {
    std::mutex mu;
    std::unordered_map<void*, size_t> held;
};
inline PlainBlocks& plain_blocks() {
    static PlainBlocks b;
    return b;
}
inline cudaError_t tier_alloc(void** p, size_t bytes, unsigned flags) {
    if (!plain_tier_on()) return held_alloc(p, bytes);
    const size_t n = bytes ? bytes : 1;
#if defined(_WIN32)
    void* q = _aligned_malloc((n + 4095) / 4096 * 4096, 4096);
#else
    void* q = std::aligned_alloc(4096, (n + 4095) / 4096 * 4096);
#endif
    if (q == nullptr) return cudaErrorMemoryAllocation;
    PlainBlocks& b = plain_blocks();
    std::lock_guard<std::mutex> lk(b.mu);
    b.held.emplace(q, n);
    *p = q;
    return cudaSuccess;
}
inline void tier_free(void* p) {
    if (p == nullptr) return;
    {
        PlainBlocks& b = plain_blocks();
        std::lock_guard<std::mutex> lk(b.mu);
        const auto it = b.held.find(p);
        if (it == b.held.end()) {
            held_free(p);
            return;
        }
        b.held.erase(it);
    }
#if defined(_WIN32)
    _aligned_free(p);
#else
    std::free(p);
#endif
}
// the fetch where no plan was named (a batched row, a window): the stream awaited, the sources and slots read back,
// the copies issued by the host - what the fetch kernel does, from memory a kernel cannot read
template <class D>
void host_fetch_all(cudaStream_t s, const D& d, int k, size_t blob_bytes) {
    if (k <= 0 || d.fetch_src == nullptr || d.plan_ptr == nullptr) return;
    sycl::queue& q = queue_of(s);
    unsigned long long src[8] = {}, dst[8] = {};
    const int n = k < 8 ? k : 8;
    const size_t bytes = (blob_bytes + 15) / 16 * 16;
    q.memcpy(src, d.fetch_src, (size_t) n * sizeof src[0]);
    q.memcpy(dst, d.plan_ptr, (size_t) n * sizeof dst[0]).wait();
    for (int i = 0; i < n; ++i)
        if (src[i] != 0ull) q.memcpy((void*) (uintptr_t) dst[i], (const void*) (uintptr_t) src[i], bytes);
}
// the predicted experts of the next layer (MAYA_GLM_PREFETCH_N, a request's prefetch_n): the same by the host
template <class D>
void host_prefetch(cudaStream_t s, const D& d, size_t blob_bytes) {
    if (d.pf_n == nullptr || d.pf_src == nullptr || d.pf_dst == nullptr) return;
    sycl::queue& q = queue_of(s);
    int n = 0;
    unsigned long long src[8] = {}, dst[8] = {};
    q.memcpy(&n, d.pf_n, sizeof n);
    q.memcpy(src, d.pf_src, sizeof src);
    q.memcpy(dst, d.pf_dst, sizeof dst).wait();
    const size_t bytes = (blob_bytes + 15) / 16 * 16;
    for (int i = 0; i < n && i < 8; ++i)
        if (src[i] != 0ull && dst[i] != 0ull) q.memcpy((void*) (uintptr_t) dst[i], (const void*) (uintptr_t) src[i], bytes);
}

template <class D, class R>
void host_gate_fetch(cudaStream_t s, const D& d, const R* resp) {
    HostFetch& h = host_fetch_state();
    if (!host_fetch_on() || h.key != (const void*) d.fetch_src || h.bytes == 0 || h.k <= 0 || d.wait_seq == nullptr ||
        d.plan_ptr == nullptr || resp == nullptr) {
        h.key = nullptr, h.done = false;
        host_gate(s, d.wait_seq, resp ? &resp->seq : nullptr);
        return;
    }
    sycl::queue& q = queue_of(s);
    Prof& P = prof();
    unsigned int need = 0;
    unsigned long long src[8] = {}, dst[8] = {};
    const double p0 = P.mode ? Prof::now() : 0.0;
    q.memcpy(&need, d.wait_seq, sizeof need);
    q.memcpy(src, d.fetch_src, (size_t) h.k * sizeof src[0]);
    q.memcpy(dst, d.plan_ptr, (size_t) h.k * sizeof dst[0]).wait();
    const double p1 = P.mode ? Prof::now() : 0.0;
    if (P.mode) P.add("(gate) the stream awaited, the asked number and the plan read back", 0, p1 - p0);
    const auto copy = [&](unsigned long long from, unsigned long long to) {
        const double c0 = P.mode ? Prof::now() : 0.0;
        q.memcpy((void*) (uintptr_t) to, (const void*) (uintptr_t) from, h.bytes);
        if (P.mode) P.add("(copy) a decoded token's fetch by the host", Prof::now() - c0, 0, h.bytes);
    };
    for (int i = 0; i < h.k; ++i)
        if (src[i] != 0ull) copy(src[i], dst[i]);
    if (need != 0u) {
        const volatile R* r = resp;
        const auto t0 = std::chrono::steady_clock::now();
        for (unsigned n = 0; r->seq != need; ++n) {
            if ((n & 1023u) == 1023u) {
                std::this_thread::yield();
                if (std::chrono::steady_clock::now() - t0 > std::chrono::seconds(120)) {
                    std::fprintf(stderr, "maya (Intel): the host's answer %u did not come in 120 s (it holds %u)\n",
                                 need, (unsigned) r->seq);
                    std::fflush(stderr);
                    std::abort();
                }
            }
        }
        if (P.mode) P.add("(gate) the host's answer awaited", 0, Prof::now() - p1);
        // (the drive's experts: the answer's sources - the wait kernel writes the same into fetch_src)
        const unsigned int pm = r->ptr_mask;
        for (int i = 0; i < h.k; ++i)
            if ((pm >> i) & 1u) {
                const unsigned long long from = r->ptr[i];
                if (from != 0ull) copy(from, dst[i]);
            }
    }
    h.done = true;
}
}  // namespace maya::sycl_compat::glm

// ---- the drive's look-ahead reads (MAYA_GLM_AHEAD, the engine's own; off by default elsewhere): every route also
// names the likely experts of the next layers, and those the drive holds are read before their layer asks.  On an
// Arc PC part of the experts always comes from the drive (the card is small beside the model), and two layers ahead
// measured +11% decode with the CPU lane and the same tokens without it - so two layers unless the setting says
// otherwise (MAYA_GLM_AHEAD=0: off).  (tools/intel_src_pass.py, LINE_PATCH.)
namespace maya::sycl_compat::glm {
inline const char* ahead_default(const char* set) { return set != nullptr ? set : "2"; }
// --prefill auto on Intel: the largest chunk the expert pool lends while it keeps the minimum prestage slots (16),
// the rule glm-dsa has on one GPU, rather than the largest beside a whole ring of 160 - a chunk costs a fixed ~8 s on
// this card (the whole expert set once), so fewer chunks win.  MAYA_GLM_INTEL_BIG_CHUNK=0: the rule before.
inline bool big_chunk() {
    static const bool on = [] {
        const char* v = std::getenv("MAYA_GLM_INTEL_BIG_CHUNK");
        return v == nullptr || std::atoi(v) != 0;
    }();
    return on;
}
// MAYA_GLM_PREFILL_CPU (the prompt path's CPU lane: the least routed RAM-tier experts computed on the CPU) on Linux:
// off unless set.  Under WSL2 a host -> card copy runs 1.4 - 2.4 GB/s (Windows: 12 - 13 GiB/s), so the start-up
// timing hands the CPU prompt experts - and there it costs twice what it saves (Arc B580, 2K prompt: 53 -> 107 tok/s
// with 31 GB for WSL, 69 -> 140 with 55 GB; the decode's CPU lane stays).  Windows: as before (on; its copies are
// fast enough that the timing's gate keeps the lane out of prompts there anyway).  (tools/intel_src_pass.py, LINE_PATCH.)
inline bool prefill_cpu_on(const char* v) {
#if defined(_WIN32)
    return v == nullptr || std::atoi(v) != 0;
#else
    return v != nullptr && std::atoi(v) != 0;
#endif
}
}  // namespace maya::sycl_compat::glm

// ---- the batched prompt path's attention over the selected cells in an Intel shape, the same sums
// (src/platform/sycl_glm_prompt_attn.cpp; tools/intel_src_pass.py, LINE_PATCH: asked in front of the engine's launch)
namespace maya::sycl_compat::glm {
bool prompt_attn(const float* q_abs, const uint16_t* lat, const int* cells, const int* n_sel, int n_sel_max, int n_head,
                 float scale, int T, float* ctx, cudaStream_t s, bool lat_q8);
// the same attention on the matrix units (src/platform/sycl_glm_prompt_attn_xmx.cpp), asked by prompt_attn first
bool prompt_attn_xmx(const float* q_abs, const uint16_t* lat, const int* cells, const int* n_sel, int n_sel_max,
                     int n_head, float scale, int T, float* ctx, cudaStream_t s, bool lat_q8);
}  // namespace maya::sycl_compat::glm

// ---- mv()'s one-column Q4_K product in the vector API, the same sums bit for bit (src/platform/sycl_glm_mv_q4k.cpp;
// tools/intel_src_pass.py, LINE_PATCH: asked in mv() in front of the launcher's kernel for the type)
namespace maya::kernels::glmf {
struct MvJob;
}
namespace maya::sycl_compat::glm {
bool mv_q4k(const maya::kernels::glmf::MvJob* jobs, int n, const int* skip, cudaStream_t s);
// the door without its setting (MAYA_GLM_INTEL_MV_Q4K), for the test
bool mv_q4k_forced(const maya::kernels::glmf::MvJob* jobs, int n, const int* skip, cudaStream_t s);
}  // namespace maya::sycl_compat::glm

// ---- mv()'s one-column Q6_K product in the vector API, the same sums bit for bit (src/platform/sycl_glm_mv_q6k.cpp;
// tools/intel_src_pass.py, LINE_PATCH: asked in mv() in front of the launcher's kernel for the type)
namespace maya::kernels::glmf {
struct MvJob;
}
namespace maya::sycl_compat::glm {
// the least weights a job of the Q6_K door has, in bytes: under it mv()'s own kernel is the faster way on the whole
constexpr int64_t kMvQ6kMinBytes = 10'000'000;
bool mv_q6k(const maya::kernels::glmf::MvJob* jobs, int n, const int* skip, cudaStream_t s);
// the door without its setting (MAYA_GLM_INTEL_MV_Q6K), for the test
bool mv_q6k_forced(const maya::kernels::glmf::MvJob* jobs, int n, const int* skip, cudaStream_t s);
}  // namespace maya::sycl_compat::glm

// ---- hc()'s hyper-connections in three wide launches, the same sums bit for bit (src/platform/sycl_glm_hc_wide.cpp;
// tools/intel_src_pass.py, LINE_PATCH: asked in hc() in front of the launcher's kernel)
namespace maya::kernels::glmf {
struct HcArgs;
}
namespace maya::sycl_compat::glm {
bool hc_wide(const maya::kernels::glmf::HcArgs* a, cudaStream_t s);
// the door without its setting (MAYA_GLM_INTEL_HC_WIDE), for the test
bool hc_wide_forced(const maya::kernels::glmf::HcArgs* a, cudaStream_t s);
}  // namespace maya::sycl_compat::glm

// ---- the expert helper link (MAYA_GLM_EXPERT_HELPER=link: the HIP build's helper program, started by the lead).
// maya takes the link's RAM tier as one block of shared memory and registers it for its card, and its loader lets
// the link stand beside one trunk GPU only.  (tools/intel_src_pass.py, LINE_PATCH: glm_helper_link.cpp's block,
// glm_fast_path.cu's tier, glm_model.cu's loader, remote_experts.cpp's start of a program.)
#include "maya/core/glm_helper_link.hpp"
namespace maya::sycl_compat::glm {
// The link's RAM tier as the loop above it takes a pinned one: a piece at a time, a held block each with the
// descriptor the helper program inherits (maya_glm_held.h, held_shared_malloc - Level Zero cannot register a memory
// file's pages for the card, and one held block is one import, no larger than the card's largest allocation).  The
// helper's regions are the pieces: the function that gathers them finds them in the parts.  A piece that is refused
// ends the start, as maya's refused block does.  The flag `registered` stays unset: it means one mapping of
// numa_pinned's, and the teardown would release the first piece as the whole tier.
template <class RamClass>
inline void* link_tier(RamClass& R, int64_t n) {
    R.parts.clear();
    const int64_t per = R.per_part > 0 ? R.per_part : n;
    for (int64_t s = 0; s < n; s += per) {
        void* const q = maya::core::hlink::shared_alloc((size_t) std::min<int64_t>(per, n - s) * R.stride);
        if (q == nullptr) return nullptr;
        R.parts.push_back((uint8_t*) q);
    }
    return R.parts.empty() ? nullptr : R.parts[0];
}
// MAYA_GLM_LINK_SPLIT=1 (off): the expert helper link beside a layer split.  maya's loader stops there - "one trunk
// GPU only" - while the link is written to be a helper object a part (fast_helper_setup opens one for each part over
// that part's own RAM tier, and each starts a helper program of its own).  On then: no helper device is named, and
// what follows the loader's branch is maya's own - the trunk devices, the bounds, load_pack_split.
inline bool link_beside_split() {
    const char* v = std::getenv("MAYA_GLM_LINK_SPLIT");
    return v != nullptr && std::atoi(v) != 0;
}
}  // namespace maya::sycl_compat::glm
