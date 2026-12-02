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
