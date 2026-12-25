// What maya-ds4 (src/ds4, and the EXL3 kernels it runs: src/kernels/cuda/exl3*.cu) needs on Intel beyond the compat
// layer and the GLM engine's Intel header (include/maya/sycl_compat/glm/maya_glm_sycl.h, taken whole: the same CUDA
// spellings).  Put in front of every maya-ds4 GPU source by the Intel build alone (CMakeLists.txt, MAYA_ENABLE_SYCL);
// the NVIDIA and AMD builds never read it.
#pragma once

#include "maya_glm_sycl.h"

#include <sycl/sycl.hpp>

// ---- the GPU's waits for the host's answers.  On CUDA a small kernel polls host-mapped memory until the CPU lane
// (or the helper) has written the answer's sequence number: wait_seq / wait_seq_pf (ds4_kernels.cu), the GGUF
// window's mx_wait (ds4_gguf.cu), the EXL3 window's win_wait (exl3.cu).  On an Intel card a running kernel does not
// see what the host writes meanwhile (the GLM port measured it on an Arc B580: the poll never ended with the answer
// in place), so here the launching thread waits instead: the answer's number read on the host, the stream's work
// so far handed to the card first when it is not there yet (the CPU lane's inputs are what that work publishes).
// The kernels after it are launched once the answer is in, so they read it as CUDA's do after their wait kernel.
// (tools/intel_src_pass.py, LINE_PATCH: each wait kernel's launch.)
#include <chrono>
#include <cstdio>
#include <thread>
namespace maya::sycl_compat::ds4 {
inline void host_wait(cudaStream_t s, const unsigned* seq_ptr, unsigned seq) {
    const volatile unsigned* p = seq_ptr;
    if (p == nullptr || *p == seq) return;
    Prof& P = prof();
    const double p0 = P.mode ? Prof::now() : 0.0;
    queue_of(s).wait_and_throw();   // (Level Zero may hold a queue's commands until it is asked for them; rethrow DEVICE_LOST)
    const auto t0 = std::chrono::steady_clock::now();
    bool said = false;
    for (unsigned n = 0; *p != seq; ++n) {
        if ((n & 1023u) == 1023u) {
            std::this_thread::yield();
            if (!said && std::chrono::steady_clock::now() - t0 > std::chrono::seconds(120)) {
                std::fprintf(stderr, "maya-ds4 (Intel): the host's answer %u has not come in 120 s (it holds %u)\n", seq,
                             (unsigned) *p);
                std::fflush(stderr);
                said = true;
            }
        }
    }
    if (P.mode) P.add("(gate) the host's answer awaited", 0, Prof::now() - p0);
}
}  // namespace maya::sycl_compat::ds4

// ---- FP16 pairs and double conversions the kernels use (CUDA's: one rounding each - a fused multiply-add of two
// halves rounds once, as sycl::fma on _Float16; an add of two halves rounds once in FP16 either way)
inline __half2 __hfma2(__half2 a, __half2 b, __half2 c) {
    using H = ::sycl::half;
    return __half2{__half((_Float16) ::sycl::fma(H(a.x.v), H(b.x.v), H(c.x.v))),
                   __half((_Float16) ::sycl::fma(H(a.y.v), H(b.y.v), H(c.y.v)))};
}
inline __half2 __hadd2(__half2 a, __half2 b) {
    return __half2{__half((_Float16) (a.x.v + b.x.v)), __half((_Float16) (a.y.v + b.y.v))};
}
inline long long __double2ll_rn(double x) { return (long long) ::sycl::rint(x); }
inline float __double2float_rn(double x) { return (float) x; }

// ---- a launch by a kernel's address (cudaLaunchKernel): the CUDA graphs' journal and the GLM window grouping's hook
// launch through it.  Neither runs on Intel (no graphs; the hook is not installed - tools/intel_src_pass.py), so the
// call answers "not supported" and launches nothing.
inline cudaError_t cudaLaunchKernel(const void*, dim3, dim3, void**, size_t, cudaStream_t) { return cudaErrorNotSupported; }

// ---- AMD's device name test (cudaDeviceProp::gcnArchName "gfx1100", ...).  The Intel copy takes AMD's portable side
// of most "not NVIDIA" conditions (tools/intel_src_pass.py); where that side asks which AMD chip this is - for a
// chip's own kernel or a chip's measured setting - an Intel card is none of them: its device name ("Intel(R) Arc(TM)
// B580 Graphics") never starts with "gfx", so every such test reads no and the portable path runs.
#define gcnArchName name

// ---- tests/ds4_multi_attn_test.cu names a scratch scr7: on Windows <dlgs.h> (through <windows.h>) defines scr1..scr8
// as dialog control ids.  Its Intel build (alone: MAYA_DS4_SYCL_UNDEF_DLGS) takes Windows' header first and the names
// back after it.
#if defined(_WIN32) && defined(MAYA_DS4_SYCL_UNDEF_DLGS)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#undef scr1
#undef scr2
#undef scr3
#undef scr4
#undef scr5
#undef scr6
#undef scr7
#undef scr8
#endif

// ---- a kernel's arguments over the Arc's limit.  A SYCL kernel's arguments on an Intel GPU may be 2,048 bytes in
// all (the driver's compiler refuses the program otherwise - and with it every kernel of that source file); CUDA takes
// 4 KB and more.  Several maya-ds4 kernels take a job table by value (comp_restore_batch's CompBatch: 2,840 bytes).
// Here a launch whose arguments are larger than kArgBytes copies them into device memory of its queue first - by
// small kernels that carry the bytes as their own arguments, so nothing on the host has to outlive the call - and the
// kernel reads them from there: the same values, the same kernel.  The launches are the compat layer's otherwise (its
// macros taken over for maya-ds4's sources alone).  One block of memory a queue, its writes and the kernel submitted
// under the queue's lock: the queue is in order, so the next launch's writes wait for this kernel.
#include <cstring>
#include <memory>
#include <mutex>
#include <tuple>
#include <unordered_map>
namespace maya::sycl_compat::ds4 {
inline constexpr size_t kArgBytes = 1792;   // (2,048 less room for what the runtime adds to a kernel's arguments)
inline constexpr size_t kArgChunk = 1024;
template <size_t N>
struct ArgChunk {
    unsigned char b[N];
};
struct ArgSlot {
    std::mutex mu;
    void* dev = nullptr;
    size_t bytes = 0;
};
inline ArgSlot& arg_slot(sycl::queue& q) {
    static std::mutex mu;
    static std::unordered_map<const void*, std::unique_ptr<ArgSlot>> slots;
    std::lock_guard<std::mutex> lk(mu);
    auto& p = slots[&q];
    if (!p) p.reset(new ArgSlot());
    return *p;
}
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
        const sycl::nd_range<3> r({(size_t) grid.z * block.z, (size_t) grid.y * block.y, (size_t) grid.x * block.x},
                                  {block.z, block.y, block.x});
        if constexpr ((sizeof(A) + ... + (size_t) 0) <= kArgBytes) {
            q.parallel_for(r, [=](sycl::nd_item<3>) [[sycl::reqd_sub_group_size(32)]] { k(a...); });
        } else {
            using Pack = std::tuple<A...>;
            const Pack pk{a...};
            ArgSlot& sl = arg_slot(q);
            std::lock_guard<std::mutex> lk(sl.mu);
            if (sl.bytes < sizeof(Pack)) {
                if (sl.dev != nullptr) {
                    q.wait();
                    sycl::free(sl.dev, q);
                }
                sl.bytes = (sizeof(Pack) + 4095) & ~(size_t) 4095;
                sl.dev = sycl::malloc_device(sl.bytes, q);
                if (sl.dev == nullptr) {
                    std::fprintf(stderr, "maya-ds4 (Intel): no device memory for a launch's %zu bytes of arguments\n",
                                 sizeof(Pack));
                    std::abort();
                }
            }
            unsigned char* dst = (unsigned char*) sl.dev;
            const unsigned char* src = (const unsigned char*) &pk;
            for (size_t off = 0; off < sizeof(Pack); off += kArgChunk) {
                ArgChunk<kArgChunk> c;
                const size_t n = std::min(kArgChunk, sizeof(Pack) - off);
                std::memcpy(c.b, src + off, n);
                unsigned char* d = dst + off;
                q.parallel_for(sycl::range<1>(n), [=](sycl::id<1> i) { d[i] = c.b[i]; });
            }
            const Pack* dp = (const Pack*) sl.dev;
            q.parallel_for(r, [=](sycl::nd_item<3>) [[sycl::reqd_sub_group_size(32)]] {
                std::apply([&](const A&... x) { k(x...); }, *dp);
            });
        }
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
    return LaunchSel<KT, KF>{last, launch(name, s, grid, block, kt, dyn_shared_bytes), launch(name, s, grid, block, kf)};
}
}  // namespace maya::sycl_compat::ds4
#undef MAYA_LAUNCH
#undef MAYA_LAUNCH_DYN
#undef MAYA_LAUNCH_DYN_SEL
#undef MAYA_LAUNCH0
#define MAYA_LAUNCH(grid, block, stream, ...)                                                                         \
    ::maya::sycl_compat::ds4::launch(#__VA_ARGS__, (stream), (grid), (block),                                         \
                                     [](auto... maya_a) __attribute__((always_inline)) { __VA_ARGS__(maya_a...); })
#define MAYA_LAUNCH_DYN(grid, block, shared_bytes, stream, ...)                                                       \
    ::maya::sycl_compat::ds4::launch(#__VA_ARGS__, (stream), (grid), (block),                                         \
                                     [](auto... maya_a) __attribute__((always_inline)) { __VA_ARGS__(maya_a...); },   \
                                     (size_t) (shared_bytes))
#define MAYA_LAUNCH_DYN_SEL(grid, block, shared_bytes, stream, last, ...)                                             \
    ::maya::sycl_compat::ds4::launch_sel(                                                                             \
        #__VA_ARGS__, (last), (stream), (grid), (block),                                                              \
        [](auto... maya_a) __attribute__((always_inline)) { __VA_ARGS__, true > (maya_a...); },                       \
        [](auto... maya_a) __attribute__((always_inline)) { __VA_ARGS__, false > (maya_a...); },                      \
        (size_t) (shared_bytes))
#define MAYA_LAUNCH0(grid, block, ...)                                                                                \
    ::maya::sycl_compat::ds4::launch(#__VA_ARGS__, nullptr, (grid), (block),                                          \
                                     [](auto... maya_a) __attribute__((always_inline)) { __VA_ARGS__(maya_a...); })

// ---- the device: a discrete Arc card only.  A processor's own Intel GPU shares the PC's RAM with the CPU lane and has
// no VRAM of its own to hold the model's dense weights: refused in words at the start (tools/intel_src_pass.py,
// LINE_PATCH: the device count's check in the model's load).
#include <string>
namespace maya::sycl_compat::ds4 {
inline bool discrete_ok(std::string& err) {
    cudaDeviceProp p{};
    if (cudaGetDeviceProperties(&p, 0) != cudaSuccess) return true;
    if (p.integrated == 0) return true;
    err = std::string("the Intel GPU found (") + p.name + ") is the processor's integrated GPU: not supported - "
          "maya-ds4 on Intel needs a discrete Arc card (A-series or B-series)";
    return false;
}
}  // namespace maya::sycl_compat::ds4

// ---- CUDA's __dp4a on unsigned words: four unsigned byte products added to an unsigned (the EXL3 codebook's byte sums,
// exl3.cu bytesum_plus: x . 0x01010101 + acc).  The compat layer's __dp4a is the signed form alone; this overload is
// taken where all three are unsigned, as CUDA's unsigned __dp4a is.
namespace maya::sycl_compat {
__forceinline__ unsigned dp4a(unsigned a, unsigned b, unsigned c) {
    unsigned sum = c;
    for (int l = 0; l < 4; ++l) sum += ((a >> (8 * l)) & 0xffu) * ((b >> (8 * l)) & 0xffu);
    return sum;
}
}  // namespace maya::sycl_compat

// ---- the kernel tests' streams (MAYA_DS4_SYCL_LEGACY_SYNC: set for the test targets alone, never for maya-ds4) - as
// include/maya/sycl_compat/hy4/maya_hy4_sycl.h: CUDA's cudaMemcpy / cudaMemset / cudaDeviceSynchronize wait for every
// "blocking" stream (cudaStreamCreate's), the compat layer's for its default queue alone.  The tests copy results back
// right after kernels on their own stream; the engine makes only non-blocking streams and waits explicitly.
#if defined(MAYA_DS4_SYCL_LEGACY_SYNC)
#include <algorithm>
#include <vector>
namespace maya::sycl_compat::ds4 {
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
}  // namespace maya::sycl_compat::ds4
#define cudaStreamCreate maya::sycl_compat::ds4::legacy_stream_create
#define cudaStreamDestroy maya::sycl_compat::ds4::legacy_stream_destroy
#define cudaMemcpy maya::sycl_compat::ds4::legacy_memcpy
#define cudaMemset maya::sycl_compat::ds4::legacy_memset
#define cudaDeviceSynchronize maya::sycl_compat::ds4::legacy_device_sync
#endif

// ---- iq::mv()'s one-column Q6_K product in the vector API, the same sums bit for bit (src/platform/sycl_ds4_mv_q6k.cpp;
// asked in iq::mv() under the Intel build's guard, in front of the launcher's own kernels)
namespace maya::ds4::gguf::iq {
struct MvJob;
}
namespace maya::sycl_compat::ds4 {
// takes the jobs it serves among the n, eight a launch, and marks each in taken; the others stay with the caller
void mv_q6k(const maya::ds4::gguf::iq::MvJob* jobs, int n, bool* taken, cudaStream_t s);
// (tests) the launches the door made so far
long mv_q6k_launches();
}  // namespace maya::sycl_compat::ds4

// ---- cuBLAS GEMMs with an FP16 / BF16 result (the vision tower's: ds4_vision.cu).  The compat layer's products write
// F32 only; here such a product (beta 0, as every caller has it) is computed into an F32 scratch of the queue and then
// rounded to the asked type, to nearest even - cuBLAS's own rounding of its F32 sums at the end.
#include <cublas_v2.h>
namespace maya::sycl_compat::ds4 {
struct GemmScratch {
    std::mutex mu;
    float* p = nullptr;
    size_t n = 0;
};
inline GemmScratch& gemm_scratch(sycl::queue& q) {
    static std::mutex mu;
    static std::unordered_map<const void*, std::unique_ptr<GemmScratch>> m;
    std::lock_guard<std::mutex> lk(mu);
    auto& p = m[&q];
    if (!p) p.reset(new GemmScratch());
    return *p;
}
inline cublasStatus_t gemm_ex(cublasHandle_t h, cublasOperation_t ta, cublasOperation_t tb, int m, int n, int k,
                              const void* alpha, const void* A, cudaDataType a_type, int lda, const void* B,
                              cudaDataType b_type, int ldb, const void* beta, void* C, cudaDataType c_type, int ldc,
                              cublasComputeType_t ct, cublasGemmAlgo_t algo) {
    if (c_type == CUDA_R_32F)
        return ::cublasGemmEx(h, ta, tb, m, n, k, alpha, A, a_type, lda, B, b_type, ldb, beta, C, c_type, ldc, ct, algo);
    if ((c_type != CUDA_R_16BF && c_type != CUDA_R_16F) || *(const float*) beta != 0.0f) return CUBLAS_STATUS_NOT_SUPPORTED;
    if (m <= 0 || n <= 0) return CUBLAS_STATUS_SUCCESS;
    sycl::queue& q = queue_of(h->s);
    GemmScratch& sc = gemm_scratch(q);
    std::lock_guard<std::mutex> lk(sc.mu);
    const size_t need = (size_t) m * (size_t) n;
    if (sc.n < need) {
        if (sc.p != nullptr) {
            q.wait();
            sycl::free(sc.p, q);
        }
        sc.n = need;
        sc.p = sycl::malloc_device<float>(need, q);
        if (sc.p == nullptr) {
            sc.n = 0;
            return CUBLAS_STATUS_NOT_SUPPORTED;   // (no device memory for the F32 scratch)
        }
    }
    const cublasStatus_t st = ::cublasGemmEx(h, ta, tb, m, n, k, alpha, A, a_type, lda, B, b_type, ldb, beta, sc.p,
                                             CUDA_R_32F, m, ct, algo);
    if (st != CUBLAS_STATUS_SUCCESS) return st;
    float* src = sc.p;
    uint16_t* dst = (uint16_t*) C;
    const size_t M = (size_t) m, L = (size_t) ldc;
    const bool bf = c_type == CUDA_R_16BF;
    q.parallel_for(sycl::range<2>((size_t) n, M), [=](sycl::id<2> id) {
        const size_t j = id[0], i = id[1];
        const float v = src[j * M + i];
        uint16_t r;
        if (bf) {
            const uint32_t u = sycl::bit_cast<uint32_t>(v);
            r = (u & 0x7fffffffu) > 0x7f800000u ? (uint16_t) ((u >> 16) | 0x40u)
                                                : (uint16_t) ((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
        } else {
            r = maya_sycl_f2h_bits(v);
        }
        dst[j * L + i] = r;
    });
    return CUBLAS_STATUS_SUCCESS;
}
}  // namespace maya::sycl_compat::ds4
#define cublasGemmEx ::maya::sycl_compat::ds4::gemm_ex
