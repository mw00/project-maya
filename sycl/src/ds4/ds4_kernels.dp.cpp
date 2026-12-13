#define DPCT_COMPAT_RT_VERSION 12080
// src/ds4/ds4_kernels.cu - DeepSeek-V4.1's device kernels (see
// ds4_kernels.cuh).  No fast math here: the rotary angles, the softmaxes and
// the roundings follow the reference's F32 arithmetic.  A window's token is
// blockIdx.y.
#define DPCT_PROFILING_ENABLED
#include <sycl/sycl.hpp>
#include <dpct/dpct.hpp>
#include "maya/sycl_math.hpp"
#include "maya/sycl_doorbell.hpp"
#include "maya/sycl_queue.hpp"
#include "ds4_kernels.dp.hpp"
#include "ds4_peer_cuda_compat.dp.hpp" // (the HIP names the peer all-reduce uses, on CUDA)
#include "ds4_pdl.dp.hpp"
#include "ds4_numerics.dp.hpp"
#include "ds4_q6k.dp.hpp"
#include "ds4_pool.hpp"

#if !defined(MAYA_USE_HIP)
   // (cuStreamWaitValue32's types: the function itself from the driver at run
   // time, ar_wait_fn)
#endif
#if !defined(MAYA_USE_HIP)
   // (sparse_attn_v7_kernel: Volta / Turing's FP16 tensor cores)
#endif

#include <algorithm>
#include <atomic>
#include <cfloat>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <cstring>
#include <cctype>
#include <vector>
#include <chrono>
#include <memory>
#include <thread>
#include <mutex>
#include <deque>
#include <condition_variable>
#if !defined(_WIN32)   // (the host all-reduce's rows on a NUMA node)
#include <sys/mman.h>
#include <sys/syscall.h>
#include <unistd.h>
#include <time.h>

#include <cmath>

#endif

namespace maya::ds4 {

// ---------------------------------------------------------------- MAYA_DS4_GRAPHS: the launch journal
// (ds4_pdl.cuh tells the story; this is the hooks' storage - the entries and journals the model reads are declared
// there, next to the hooks.  These are the limits a journal holds, past which the capture disarms rather than feed a
// graph it cannot verify)
namespace graphs {

constexpr size_t kMaxEntries = 8192;      // a window's launches, with room (a T=1 window: ~1,300)
constexpr size_t kMaxArena = 8 << 20;     // a window's parameter bytes, with room (a T=1 window: ~300 KB)

bool note(void (*kernel)(), dpct::dim3 grid, dpct::dim3 block, size_t smem,
          int n, const unsigned short *sizes, void *const *vals) {
    Journal* j = (Journal*) t_journal;
    if (j == nullptr || j->bad) return t_mode == Mode::kFill;   // nothing around to journal: a fill still suppresses
    size_t bytes = 0;
    for (int i = 0; i < n; ++i) bytes += sizes[i];
    if (n > kMaxArgs || j->e.size() >= kMaxEntries || j->a.size() + bytes > kMaxArena) {
        j->bad = true;
        return t_mode == Mode::kFill;
    }
    Entry en;
    en.k = kernel;
    en.grid = grid;
    en.block = block;
    en.smem = smem;
    en.n = n;
    en.dyn = t_dyn;
    en.at = (uint32_t) j->a.size();
    const size_t a0 = j->a.size();
    j->a.resize(a0 + bytes);
    size_t off = a0;
    for (int i = 0; i < n; ++i) {
        if (vals[i] != nullptr) std::memcpy(j->a.data() + off, vals[i], sizes[i]);
        else std::memset(j->a.data() + off, 0, sizes[i]);
        en.sz[i] = sizes[i];
        off += sizes[i];
    }
    j->e.push_back(en);
    // a capture journals and lets the launch through into the stream capture; a fill suppresses it (the graph
    // replays it)
    return t_mode == Mode::kFill;
}

}  // namespace graphs

// (glm_fast's moe_win_group - shared GLM kernels, no launch site of ds4's own - reaches the graphs' journal through
//  this weak hook; a null without ds4's kernels, and the GLM engines launch as they always did.  The eager path
//  launches through here too, cudaLaunchKernel with the same bytes - the same launch, whichever engine)
namespace {
// (glm_fast's moe_win_group - shared GLM kernels, no launch site of ds4's own - reaches the graphs' journal through
// the weak launch-hook variable glm_fast.cu declares; a null without ds4's kernels, and the GLM engines launch as
// they always did.  The eager path launches through it too, cudaLaunchKernel with the same bytes - the same launch,
// whichever engine)
void glmf_hook(const void *kernel, dpct::dim3 grid, dpct::dim3 block,
               size_t smem, dpct::queue_ptr s, const void *arg, int bytes) {
    void (*k)() = nullptr;
    std::memcpy(&k, &kernel, sizeof k);
    void* vp[1] = {const_cast<void*>(arg)};
    const unsigned short sz[1] = {(unsigned short) bytes};
    if (!graphs::note(k, grid, block, smem, 1, sz, vp))
        (void)DPCT_CHECK_ERROR(dpct::kernel_launcher::launch(
            kernel, grid, block, (void **)vp, smem, s));
}
}  // namespace
// (glm_fast.cu holds the launch-hook pointer and offers this setter; point it at our journaling launch before any
//  moe_win_group runs.  A namespace-scope initializer, not a weak variable: MSVC has no weak symbols, and this TU is
//  linked whole (ds4_model.cu references its symbols), so the initializer runs before main)
extern "C" void
glmf_install_launch_hook(void (*h)(const void *, dpct::dim3, dpct::dim3, size_t,
                                   dpct::queue_ptr, const void *, int));
namespace {
struct Glmf_Hook_Install {
    Glmf_Hook_Install() { glmf_install_launch_hook(&glmf_hook); }
} glmf_hook_install_;
}  // namespace

namespace {

constexpr int kThreads = 256;

__dpct_inline__ float bf16f(uint16_t b) {
    return sycl::bit_cast<float>((uint32_t)b << 16);
}

__dpct_inline__ uint16_t
f2bf16(float f) { // round to nearest even (the values here are exact anyway)
    uint32_t u = sycl::bit_cast<unsigned int>(f);
    if ((u & 0x7f800000u) == 0x7f800000u) return (uint16_t) (u >> 16);
    u += 0x7fffu + ((u >> 16) & 1u);
    return (uint16_t) (u >> 16);
}

#if defined(MAYA_USE_HIP) && defined(__gfx906__)
template<int Mask> __device__ __forceinline__ float ds4_lane_swizzle(float v) {
    return __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(int, v), Mask));
}
template<int Ctrl> __device__ __forceinline__ float ds4_lane_dpp(float v) {
    return __builtin_bit_cast(float, __builtin_amdgcn_update_dpp(0, __builtin_bit_cast(int, v), Ctrl, 0xf, 0xf, false));
}
#endif

__dpct_inline__ float warp_sum(float v) {
#if defined(MAYA_USE_HIP) && defined(__gfx906__)
    v += ds4_lane_swizzle<0x401f>(v);
    v += ds4_lane_swizzle<0x201f>(v);
    v += ds4_lane_swizzle<0x101f>(v);
    v += ds4_lane_dpp<0x4e>(v);
    v += ds4_lane_dpp<0xb1>(v);
    return v;
#else
    /* DPCT1108: '__shfl_xor_sync' was migrated with the experimental feature masked sub_group function which may not be supported by all compilers or runtimes. You may need to adjust the code. */
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v +=
        dpct::experimental::permute_sub_group_by_xor(
            0xffffffffu, sycl::ext::oneapi::this_work_item::get_sub_group(), v,
            o);
    return v;
#endif
}
__dpct_inline__ float warp_max(float v) {
#if defined(MAYA_USE_HIP) && defined(__gfx906__)
    v = fmaxf(v, ds4_lane_swizzle<0x401f>(v));
    v = fmaxf(v, ds4_lane_swizzle<0x201f>(v));
    v = fmaxf(v, ds4_lane_swizzle<0x101f>(v));
    v = fmaxf(v, ds4_lane_dpp<0x4e>(v));
    v = fmaxf(v, ds4_lane_dpp<0xb1>(v));
    return v;
#else
    /* DPCT1108: '__shfl_xor_sync' was migrated with the experimental feature masked sub_group function which may not be supported by all compilers or runtimes. You may need to adjust the code. */
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = sycl::fmax(
        v, dpct::experimental::permute_sub_group_by_xor(
               0xffffffffu, sycl::ext::oneapi::this_work_item::get_sub_group(),
               v, o));
    return v;
#endif
}

// block-wide sum for blockDim.x <= 1024 (a multiple of 32); every thread gets the result
inline float block_sum(float v) {
    /* DPCT1115: The sycl::ext::oneapi::group_local_memory_for_overwrite is used to allocate group-local memory at the none kernel functor scope of a work-group data parallel kernel. You may need to adjust the code. */
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
auto &red = *sycl::ext::oneapi::group_local_memory_for_overwrite<float[32]>(
    sycl::ext::oneapi::this_work_item::get_work_group<3>());
    /* DPCT1115: The sycl::ext::oneapi::group_local_memory_for_overwrite is used to allocate group-local memory at the none kernel functor scope of a work-group data parallel kernel. You may need to adjust the code. */
    auto &total = *sycl::ext::oneapi::group_local_memory_for_overwrite<float>(
        sycl::ext::oneapi::this_work_item::get_work_group<3>());
    const int lane = item_ct1.get_local_id(2) & 31,
              w = item_ct1.get_local_id(2) >> 5;
    v = warp_sum(v);
    if (lane == 0) red[w] = v;
    /* DPCT1065: Consider replacing sycl::nd_item::barrier() with sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better performance if there is no access to global memory. */
    item_ct1.barrier();
    if (w == 0) {
        float t =
            lane < (int)(item_ct1.get_local_range(2) >> 5) ? red[lane] : 0.0f;
        t = warp_sum(t);
        if (lane == 0) total = t;
    }
    /* DPCT1065: Consider replacing sycl::nd_item::barrier() with sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better performance if there is no access to global memory. */
    item_ct1.barrier();
    const float r = total;
    /* DPCT1065: Consider replacing sycl::nd_item::barrier() with sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better performance if there is no access to global memory. */
    item_ct1.barrier();
    return r;
}

// 2^ceil(log2(x)) for a positive normal x (the reference's fast_round_scale)
__dpct_inline__ float pow2_ceil(float x) {
    const uint32_t b = sycl::bit_cast<unsigned int>(x);
    const int e = (int) ((b >> 23) & 0xffu) - 127 + ((b & 0x7fffffu) != 0u ? 1 : 0);
    return sycl::bit_cast<float>((uint32_t)(e + 127) << 23);
}

// a load of memory another device or the host writes, never from a stale cache line (CUDA's __ldcv; HIP: volatile
// 32-bit loads)
template <class T> __dpct_inline__ T ld_fresh(const T *p) {
#if defined(MAYA_USE_HIP)
    T v;
    const volatile uint32_t* s = (const volatile uint32_t*) p;
    uint32_t* d = (uint32_t*) &v;
#pragma unroll
    for (int i = 0; i < (int) (sizeof(T) / 4); ++i) d[i] = s[i];
    return v;
#else
    /* DPCT1098: The '*' expression is used instead of the __ldcv call. These two expressions do not provide the exact same functionality. Check the generated code for potential precision and/or performance issues. */
    return *p;
#endif
}
// (a byte: HIP's volatile load of it)
__dpct_inline__ unsigned char ld_fresh_byte(const unsigned char *p) {
#if defined(MAYA_USE_HIP)
    return *(const volatile unsigned char*) p;
#else
    /* DPCT1098: The '*' expression is used instead of the __ldcv call. These two expressions do not provide the exact same functionality. Check the generated code for potential precision and/or performance issues. */
    return *p;
#endif
}

// ld_fresh in one 16- or 8-byte load a lane (HIP: a volatile vector load - the same cache bypass as ld_fresh's 32-bit
// loads, which cut a lane's float4 into four reads over PCIe)
#if defined(MAYA_USE_HIP)
typedef unsigned int u32x4_v __attribute__((ext_vector_type(4)));
typedef unsigned int u32x2_v __attribute__((ext_vector_type(2)));
#endif
__dpct_inline__ sycl::float4 ld_fresh_v(const sycl::float4 *p) {
#if defined(MAYA_USE_HIP)
    const u32x4_v v = *(const volatile u32x4_v*) p;
    return make_float4(__uint_as_float(v.x), __uint_as_float(v.y), __uint_as_float(v.z), __uint_as_float(v.w));
#else
    /* DPCT1098: The '*' expression is used instead of the __ldcv call. These two expressions do not provide the exact same functionality. Check the generated code for potential precision and/or performance issues. */
    return *p;
#endif
}
__dpct_inline__ sycl::uint2 ld_fresh_v(const sycl::uint2 *p) {
#if defined(MAYA_USE_HIP)
    const u32x2_v v = *(const volatile u32x2_v*) p;
    return make_uint2(v.x, v.y);
#else
    /* DPCT1098: The '*' expression is used instead of the __ldcv call. These two expressions do not provide the exact same functionality. Check the generated code for potential precision and/or performance issues. */
    return *p;
#endif
}

__dpct_inline__ float fp8_rt(float v) {
    return e4m3_round(v);
} // E4M3, nearest even (input clamped)

__dpct_inline__ float
e2m1_rt(float v) { // E2M1 magnitudes 0 .5 1 1.5 2 3 4 6, nearest, ties to even
    const float a = sycl::fabs(v);
    float r;
    if (a <= 0.25f) r = 0.0f;
    else if (a < 0.75f) r = 0.5f;
    else if (a <= 1.25f) r = 1.0f;
    else if (a < 1.75f) r = 1.5f;
    else if (a <= 2.5f) r = 2.0f;
    else if (a < 3.5f) r = 3.0f;
    else if (a <= 5.0f) r = 4.0f;
    else r = 6.0f;
    return sycl::copysign(r, v);
}

// ---------------------------------------------------------------- the caches' packed rows (kv_row_bytes)
// the E2M1 code of a value e2m1_rt returned (bit 3 the sign, -0 kept; magnitudes 0 .5 1 1.5 2 3 4 6 as 0 .. 7)
__dpct_inline__ uint32_t e2m1_code(float q) {
    const float a = sycl::fabs(q);
    const uint32_t m = a <= 1.5f ? (uint32_t) (a * 2.0f) : a <= 2.0f ? 4u : a <= 3.0f ? 5u : a <= 4.0f ? 6u : 7u;
    return m | ((sycl::bit_cast<unsigned int>(q) >> 31) << 3);
}
// the E4M3 code of v / 2^k for a v whose quotient is an E4M3 value (|v / 2^k| <= 448, at most 4 significant bits, a
// multiple of 2^-9; v 0 or a normal F32): integer arithmetic, exact, -0 kept
__dpct_inline__ uint32_t e4m3_code(float v, int k = 0) {
    const uint32_t b = sycl::bit_cast<unsigned int>(v), sg = (b >> 24) & 0x80u,
                   a = b & 0x7fffffffu;
    if (a == 0u) return sg;
    const int e = (int) (a >> 23) - 127 - k;   // the quotient's binade
    if (e >= -6) return sg | ((uint32_t) (e + 7) << 3) | ((a >> 20) & 7u);
    return sg | (((a & 0x7fffffu) | 0x800000u) >> (14 - e));   // a subnormal: m 2^-9
}
// an E2M1 code's value times 2^-14, by the conversion of an FP16 (the code's sign, exponent and mantissa bit are an
// FP16's at bits 15 and 11..9: exact, subnormals too) - the readers' decode: (value 2^-14) (scale 2^14) is value * scale
// exactly, both products exact
__dpct_inline__ float e2m1_val14(uint32_t c) {
    return sycl::vec<sycl::half, 1>(
               sycl::bit_cast<sycl::half, unsigned short>(
                   (unsigned short)(((c & 8u) << 12) | ((c & 7u) << 9))))
        .convert<float, sycl::rounding_mode::automatic>()[0];
}
// a UE8M0 scale byte's value (the byte the F32 exponent: 2^(b - 127); 0 -> 0, an unwritten row's)
__dpct_inline__ float ue8m0_val(uint32_t b) {
    return sycl::bit_cast<float>(b << 23);
}

// ---------------------------------------------------------------- embed
void embed_kernel(const uint16_t* __restrict__ rows, float* __restrict__ h, int dim, int hc) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    pdl_wait();
    pdl_trigger();
    const int e = item_ct1.get_group(2) * item_ct1.get_local_range(2) +
                  item_ct1.get_local_id(2),
              t = item_ct1.get_group(1);
    if (e >= dim) return;
    const float v = bf16f(rows[(size_t) t * dim + e]);
#pragma unroll
    for (int s = 0; s < hc; ++s) h[((size_t)t * hc + s) * dim + e] = v;
}

// Auto generated SYCL kernel wrapper used to migration kernel function pointer.
void embed_kernel_wrapper(const uint16_t *__restrict rows, float *__restrict h,
                          int dim, int hc) {
    sycl::queue queue = *dpct::kernel_launcher::_que;
    unsigned int localMemSize = dpct::kernel_launcher::_local_mem_size;
    sycl::nd_range<3> nr = dpct::kernel_launcher::_nr;

    auto exp_props = sycl::ext::oneapi::experimental::properties{
        sycl::ext::oneapi::experimental::use_root_sync};

    queue.parallel_for<dpct_kernel_name<class embed_kernel_>>(
        nr, exp_props, [=](sycl::nd_item<3> item_ct1) {
            embed_kernel(rows, h, dim, hc);
        });
}

// ---------------------------------------------------------------- finish
constexpr int kFinMax = 32;   // values a thread holds: len <= 32 * 256

// one vector of a finish: v its values, pos its rope position, d its BF16 row (or null), vi its index (its packed
// row's, its int8 row's).  kPack: the rounded rows packed to f.pdst (f.quant's cache format) instead of written to x
// or f.dst
template <bool kPack>
/* DPCT1110: The total declared local variable size in device function finish_vec exceeds 128 bytes and may cause high register pressure. Consult with your hardware vendor to find the total register size available and adjust the code, or use smaller sub-group size to avoid high register pressure. */
__dpct_inline__ void finish_vec(float *v, int len, const Finish &f, int pos,
                                uint16_t *d, long long vi) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    float r[kFinMax];
    const int nj = (len + kThreads - 1) / kThreads;
    float ss = 0.0f;
#pragma unroll
    for (int j = 0; j < kFinMax; ++j) {
        if (j >= nj) break;
        const int e = item_ct1.get_local_id(2) + j * kThreads;
        r[j] = e < len ? v[e] : 0.0f;
        ss += r[j] * r[j];
    }
    if (f.w != nullptr) {
        const float tot = block_sum(ss);
        const float inv = sycl::rsqrt(tot / (float)len + f.eps);
#pragma unroll
        for (int j = 0; j < kFinMax; ++j) {
            if (j >= nj) break;
            const int e = item_ct1.get_local_id(2) + j * kThreads;
            if (e < len) r[j] = r[j] * inv * f.w[e];
        }
    }
    if (f.rd > 0) {
        const int r0 = len - f.rd;
#pragma unroll
        for (int j = 0; j < kFinMax; ++j) {
            if (j >= nj) break;
            const int e = item_ct1.get_local_id(2) + j * kThreads;
            /* DPCT1108: '__shfl_xor_sync' was migrated with the experimental feature masked sub_group function which may not be supported by all compilers or runtimes. You may need to adjust the code. */
            const float other = dpct::experimental::permute_sub_group_by_xor(
                0xffffffffu, sycl::ext::oneapi::this_work_item::get_sub_group(),
                r[j], 1);
            if (e >= r0 && e < len) {
                const int i = (e - r0) >> 1;
                const float ang = (float) pos * f.freqs[i];
                const float c = sycl::cos((float)ang);
                const float sn =
                    f.inverse ? -sycl::sin((float)ang) : sycl::sin((float)ang);
                if (((e - r0) & 1) == 0) r[j] = r[j] * c - other * sn;   // re = a c - b s
                else r[j] = other * sn + r[j] * c;                          // im = a s + b c
            }
        }
    }
    if (f.quant != 0 && !kPack) {
        const int g = f.quant == 2 ? 16 : 32;
#pragma unroll
        for (int j = 0; j < kFinMax; ++j) {
            if (j >= nj) break;
            const int e = item_ct1.get_local_id(2) + j * kThreads;
            float a = e < len ? sycl::fabs(r[j]) : 0.0f;
            /* DPCT1108: '__shfl_xor_sync' was migrated with the experimental feature masked sub_group function which may not be supported by all compilers or runtimes. You may need to adjust the code. */
#pragma unroll
            for (int o = g / 2; o > 0; o >>= 1) a = sycl::fmax(
                a,
                dpct::experimental::permute_sub_group_by_xor(
                    0xffffffffu,
                    sycl::ext::oneapi::this_work_item::get_sub_group(), a, o));
            if (e >= len) continue;
            if (f.quant == 1) {
                const float s =
                    pow2_ceil(sycl::fmax(a, 1e-4f) * (1.0f / 448.0f));
                r[j] =
                    fp8_rt(sycl::fmin(sycl::fmax(r[j] / s, -448.0f), 448.0f)) *
                    s;
            } else if (f.quant == 2) {
                const float s =
                    fp8_rt(sycl::fmax(a, 6.0f * 0.001953125f) / 6.0f);
                r[j] =
                    e2m1_rt(sycl::fmin(sycl::fmax(r[j] / s, -6.0f), 6.0f)) * s;
            } else {
                const float s =
                    pow2_ceil(sycl::fmax(a, 6.0f * 1.1754943508222875e-38f) *
                              (1.0f / 6.0f));
                r[j] =
                    e2m1_rt(sycl::fmin(sycl::fmax(r[j] / s, -6.0f), 6.0f)) * s;
            }
        }
    }
    if (kPack) {   // the same roundings, written as their codes and each group's scale (the readers' q * s: r exactly)
        const int g = f.quant == 2 ? 16 : 32;
        uint8_t* pr = f.pdst + vi * f.pdst_stride;
#pragma unroll
        for (int j = 0; j < kFinMax; ++j) {
            if (j >= nj) break;
            const int e = item_ct1.get_local_id(2) + j * kThreads;
            float a = e < len ? sycl::fabs(r[j]) : 0.0f;
            /* DPCT1108: '__shfl_xor_sync' was migrated with the experimental feature masked sub_group function which may not be supported by all compilers or runtimes. You may need to adjust the code. */
#pragma unroll
            for (int o = g / 2; o > 0; o >>= 1) a = sycl::fmax(
                a,
                dpct::experimental::permute_sub_group_by_xor(
                    0xffffffffu,
                    sycl::ext::oneapi::this_work_item::get_sub_group(), a, o));
            float q = 0.0f, s = 1.0f;
            if (e < len) {
                if (f.quant == 1) {
                    s = pow2_ceil(sycl::fmax(a, 1e-4f) * (1.0f / 448.0f));
                    q = fp8_rt(
                        sycl::fmin(sycl::fmax(r[j] / s, -448.0f), 448.0f));
                } else if (f.quant == 2) {
                    s = fp8_rt(sycl::fmax(a, 6.0f * 0.001953125f) / 6.0f);
                    q = e2m1_rt(sycl::fmin(sycl::fmax(r[j] / s, -6.0f), 6.0f));
                } else {
                    s = pow2_ceil(
                        sycl::fmax(a, 6.0f * 1.1754943508222875e-38f) *
                        (1.0f / 6.0f));
                    q = e2m1_rt(sycl::fmin(sycl::fmax(r[j] / s, -6.0f), 6.0f));
                }
                r[j] = q * s;
            }
            if (f.quant == 1) {
                if (e < len) pr[e] = (uint8_t) e4m3_code(q);
            } else {
                const uint32_t c = e2m1_code(q);
                /* DPCT1108: '__shfl_down_sync' was migrated with the experimental feature masked sub_group function which may not be supported by all compilers or runtimes. You may need to adjust the code. */
                const uint32_t hi = dpct::experimental::shift_sub_group_left(
                    0xffffffffu,
                    sycl::ext::oneapi::this_work_item::get_sub_group(), c,
                    1); // (value e + 1: the next lane's)
                if (e < len && (e & 1) == 0) pr[e >> 1] = (uint8_t) (c | (hi << 4));
            }
            if (e < len && e % g == 0)
                pr[(f.quant == 1 ? len : len / 2) + e / g] =
                    (uint8_t)(f.quant == 2
                                  ? e4m3_code(s)
                                  : sycl::bit_cast<unsigned int>(s) >> 23);
        }
    }
#pragma unroll
    for (int j = 0; j < kFinMax; ++j) {
        if (j >= nj) break;
        const int e = item_ct1.get_local_id(2) + j * kThreads;
        if (e >= len) continue;
        if (d != nullptr) d[e] =
            f.dst_f16
                ? sycl::bit_cast<unsigned short, sycl::half>(
                      sycl::vec<float, 1>(r[j])
                          .convert<sycl::half, sycl::rounding_mode::rte>()[0])
                : f2bf16(r[j]);
        else if (!kPack) v[e] = r[j];
    }
    if (!kPack && f.q8 != nullptr) {   // (DS4_DECODE_TRIM 2) the stored values' int8 rounding: q8_quant_block's ops
        int8_t* q = f.q8 + vi * len;   // (a warp's lanes are a 32-block: e = lane + 32 w + 256 j)
        float* qd = f.q8d + vi * (len / 32);
#pragma unroll
        for (int j = 0; j < kFinMax; ++j) {
            if (j >= nj) break;
            const int e = item_ct1.get_local_id(2) + j * kThreads;
            float am =
                e < len
                    ? sycl::fabs(r[j])
                    : 0.0f; // (len % 32 == 0: a warp all in or all past len)
#pragma unroll
            /* DPCT1108: '__shfl_xor_sync' was migrated with the experimental feature masked sub_group function which may not be supported by all compilers or runtimes. You may need to adjust the code. */
            for (int o = 16; o > 0; o >>= 1) am = sycl::fmax(
                am,
                dpct::experimental::permute_sub_group_by_xor(
                    0xffffffffu,
                    sycl::ext::oneapi::this_work_item::get_sub_group(), am, o));
            if (e >= len) continue;
            const float sc = am / 127.0f;
            q[e] =
                (int8_t)(am > 0.0f
                             ? sycl::vec<float, 1>{(r[j] / sc)}
                                   .convert<int, sycl::rounding_mode::rte>()[0]
                             : 0);
            if ((item_ct1.get_local_id(2) & 31) == 0) qd[e / 32] = sc;
        }
    }
}
template <bool kPack>
void finish_kernel(float* x, int len, long long stride, Finish f) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    pdl_wait();
    pdl_trigger();
    const long long v = item_ct1.get_group(2);
    finish_vec<kPack>(x + v * stride, len, f,
                      f.rd > 0 ? f.pos + (int)(item_ct1.get_group(2) / f.vpp) *
                                             f.pos_step
                               : 0,
                      f.dst != nullptr ? f.dst + v * f.dst_stride : nullptr, v);
}

// Auto generated SYCL kernel wrapper used to migration kernel function pointer.
template <bool kPack>
void finish_kernel_wrapper(float *x, int len, long long stride, Finish f) {
    sycl::queue queue = *dpct::kernel_launcher::_que;
    unsigned int localMemSize = dpct::kernel_launcher::_local_mem_size;
    sycl::nd_range<3> nr = dpct::kernel_launcher::_nr;

    auto exp_props = sycl::ext::oneapi::experimental::properties{
        sycl::ext::oneapi::experimental::use_root_sync};
    dpct::has_capability_or_fail(queue.get_device(), {sycl::aspect::fp16});

    queue.parallel_for<dpct_kernel_name<class finish_kernel_, dpct_kernel_scalar<kPack>>>(
        nr, exp_props,
        [=](sycl::nd_item<3> item_ct1) [[sycl::reqd_sub_group_size(32)]] {
            finish_kernel<kPack>(x, len, stride, f);
        });
}

// (DS4_MULTI_ATTN) vector v is row v / vpp's: that row's position, its dst row (finish_rows)
void finish_rows_kernel(float* x, int len, long long stride, Finish f,
                                                               FinishRows fr) {
    pdl_wait();
    pdl_trigger();
    const int v = (int)sycl::ext::oneapi::this_work_item::get_nd_item<3>()
                      .get_group(2),
              row = v / f.vpp;
    finish_vec<false>(x + (long long) v * stride, len, f, fr.pos[row],
                      f.dst != nullptr ? f.dst + ((long long) fr.dst[row] * f.vpp + v % f.vpp) * f.dst_stride : nullptr, v);
}

// Auto generated SYCL kernel wrapper used to migration kernel function pointer.
void finish_rows_kernel_wrapper(float *x, int len, long long stride, Finish f,
                                FinishRows fr) {
    sycl::queue queue = *dpct::kernel_launcher::_que;
    unsigned int localMemSize = dpct::kernel_launcher::_local_mem_size;
    sycl::nd_range<3> nr = dpct::kernel_launcher::_nr;

    auto exp_props = sycl::ext::oneapi::experimental::properties{
        sycl::ext::oneapi::experimental::use_root_sync};
    dpct::has_capability_or_fail(queue.get_device(), {sycl::aspect::fp16});

    queue.parallel_for<dpct_kernel_name<class finish_rows_kernel_>>(
        nr, exp_props,
        [=](sycl::nd_item<3> item_ct1) [[sycl::reqd_sub_group_size(32)]] {
            finish_rows_kernel(x, len, stride, f, fr);
        });
}

// ---------------------------------------------------------------- hyper-connections
// mix m of token t (a block of kThreads; every thread gets it): h_t . fn[m] times rsqrt(mean(h_t^2) + eps) -
// hc_mix_kernel's and hc_mix_split_kernel's code
__dpct_inline__ float hc_mix_value(const float *__restrict__ h,
                                   const float *__restrict__ fn, int hcdim,
                                   float eps, int m, int t) {
    const float* w = fn + (size_t) m * hcdim;
    const float* x = h + (size_t) t * hcdim;
    float acc = 0.0f, ss = 0.0f;
    for (int k =
             sycl::ext::oneapi::this_work_item::get_nd_item<3>().get_local_id(
                 2) *
             4;
         k < hcdim; k += kThreads * 4) {
        const sycl::float4 hv = *(const sycl::float4 *)(x + k);
        const sycl::float4 wv = *(const sycl::float4 *)(w + k);
        acc += hv.x() * wv.x() + hv.y() * wv.y() + hv.z() * wv.z() +
               hv.w() * wv.w();
        ss += hv.x() * hv.x() + hv.y() * hv.y() + hv.z() * hv.z() +
              hv.w() * hv.w();
    }
    acc = block_sum(acc);
    ss = block_sum(ss);
    return acc * sycl::rsqrt(ss / (float)hcdim + eps);
}
void hc_mix_kernel(const float* __restrict__ h, const float* __restrict__ fn,
                                                          int hcdim, float eps, float* __restrict__ mixes) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    pdl_wait();
    pdl_trigger();
    const int m = item_ct1.get_group(2), t = item_ct1.get_group(1);
    const float v = hc_mix_value(h, fn, hcdim, eps, m, t);
    if (item_ct1.get_local_id(2) == 0) mixes[(size_t)t * 32 + m] = v;
}

// Auto generated SYCL kernel wrapper used to migration kernel function pointer.
void hc_mix_kernel_wrapper(const float *__restrict h,
                           const float *__restrict fn, int hcdim, float eps,
                           float *__restrict mixes) {
    sycl::queue queue = *dpct::kernel_launcher::_que;
    unsigned int localMemSize = dpct::kernel_launcher::_local_mem_size;
    sycl::nd_range<3> nr = dpct::kernel_launcher::_nr;

    auto exp_props = sycl::ext::oneapi::experimental::properties{
        sycl::ext::oneapi::experimental::use_root_sync};

    queue.parallel_for<dpct_kernel_name<class hc_mix_kernel_>>(
        nr, exp_props,
        [=](sycl::nd_item<3> item_ct1) [[sycl::reqd_sub_group_size(32)]] {
            hc_mix_kernel(h, fn, hcdim, eps, mixes);
        });
}

// a warp a token: lane j * hc + k holds comb[j][k] (hc <= 4: lanes 0..15; wider streams fall back to lane 0 alone) -
// hc_split_kernel's and hc_mix_split_kernel's code: mx the token's mixes, pre / post / comb its rows
/* DPCT1110: The total declared local variable size in device function hc_split_row exceeds 128 bytes and may cause high register pressure. Consult with your hardware vendor to find the total register size available and adjust the code, or use smaller sub-group size to avoid high register pressure. */
__dpct_inline__ void hc_split_row(const float *mx,
                                  const float *__restrict__ scale,
                                  const float *__restrict__ base, int hc,
                                  int iters, float eps, float *pre, float *post,
                                  float *comb, int lane) {
    if (lane < hc) {
        pre[lane] = 1.0f / (1.0f + sycl::native::exp(
                                       -(mx[lane] * scale[0] + base[lane]))) +
                    eps;
        post[lane] =
            2.0f / (1.0f + sycl::native::exp(
                               -(mx[hc + lane] * scale[1] + base[hc + lane])));
    }
    if (hc == 4) {
        // rows are the 4-lane groups (j = lane / 4), columns the lanes 4 apart (k = lane % 4)
        const bool on = lane < 16;
        float c = on ? mx[8 + lane] * scale[2] + base[8 + lane] : -FLT_MAX;
        auto row_sum = [&](float v) {
            /* DPCT1108: '__shfl_xor_sync' was migrated with the experimental feature masked sub_group function which may not be supported by all compilers or runtimes. You may need to adjust the code. */
            v += dpct::experimental::permute_sub_group_by_xor(
                0xffffffffu, sycl::ext::oneapi::this_work_item::get_sub_group(),
                v, 1);
            /* DPCT1108: '__shfl_xor_sync' was migrated with the experimental feature masked sub_group function which may not be supported by all compilers or runtimes. You may need to adjust the code. */
            return v + dpct::experimental::permute_sub_group_by_xor(
                           0xffffffffu,
                           sycl::ext::oneapi::this_work_item::get_sub_group(),
                           v, 2);
        };
        auto col_sum = [&](float v) {
            /* DPCT1108: '__shfl_xor_sync' was migrated with the experimental feature masked sub_group function which may not be supported by all compilers or runtimes. You may need to adjust the code. */
            v += dpct::experimental::permute_sub_group_by_xor(
                0xffffffffu, sycl::ext::oneapi::this_work_item::get_sub_group(),
                v, 4);
            /* DPCT1108: '__shfl_xor_sync' was migrated with the experimental feature masked sub_group function which may not be supported by all compilers or runtimes. You may need to adjust the code. */
            return v + dpct::experimental::permute_sub_group_by_xor(
                           0xffffffffu,
                           sycl::ext::oneapi::this_work_item::get_sub_group(),
                           v, 8);
        };
        /* DPCT1108: '__shfl_xor_sync' was migrated with the experimental feature masked sub_group function which may not be supported by all compilers or runtimes. You may need to adjust the code. */
        float m = sycl::fmax(
            c, dpct::experimental::permute_sub_group_by_xor(
                   0xffffffffu,
                   sycl::ext::oneapi::this_work_item::get_sub_group(), c, 1));
        /* DPCT1108: '__shfl_xor_sync' was migrated with the experimental feature masked sub_group function which may not be supported by all compilers or runtimes. You may need to adjust the code. */
        m = sycl::fmax(
            m, dpct::experimental::permute_sub_group_by_xor(
                   0xffffffffu,
                   sycl::ext::oneapi::this_work_item::get_sub_group(), m, 2));
        c = on ? sycl::native::exp(c - m) : 0.0f;
        c = c / row_sum(c) + eps;                       // softmax over each row, + eps
        c = on ? c : 0.0f;
        c = c / (col_sum(c) + eps);                     // each destination column over its sources
#pragma unroll
        for (int it = 1; it < iters; ++it) {
            c = c / (row_sum(c) + eps);
            c = c / (col_sum(c) + eps);
        }
        if (on) comb[lane] = c;
        return;
    }
    if (lane != 0) return;
    float c[8][8];
    for (int j = 0; j < hc; ++j) {
        float m = -FLT_MAX;
#pragma unroll
        for (int k = 0; k < hc; ++k) {
            c[j][k] = mx[2 * hc + j * hc + k] * scale[2] + base[2 * hc + j * hc + k];
            m = sycl::fmax(m, c[j][k]);
        }
        float s = 0.0f;
#pragma unroll
        for (int k = 0; k < hc; ++k) {
            c[j][k] = sycl::native::exp(c[j][k] - m);
            s += c[j][k];
        }
#pragma unroll
        for (int k = 0; k < hc; ++k) c[j][k] = c[j][k] / s + eps;
    }
    for (int k = 0; k < hc; ++k) {
        float s = 0.0f;
#pragma unroll
        for (int j = 0; j < hc; ++j) s += c[j][k];
#pragma unroll
        for (int j = 0; j < hc; ++j) c[j][k] /= s + eps;
    }
    for (int it = 1; it < iters; ++it) {
        for (int j = 0; j < hc; ++j) {
            float s = 0.0f;
#pragma unroll
            for (int k = 0; k < hc; ++k) s += c[j][k];
#pragma unroll
            for (int k = 0; k < hc; ++k) c[j][k] /= s + eps;
        }
        for (int k = 0; k < hc; ++k) {
            float s = 0.0f;
#pragma unroll
            for (int j = 0; j < hc; ++j) s += c[j][k];
#pragma unroll
            for (int j = 0; j < hc; ++j) c[j][k] /= s + eps;
        }
    }
#pragma unroll
    for (int j = 0; j < hc; ++j)
#pragma unroll
        for (int k = 0; k < hc; ++k) comb[j * hc + k] = c[j][k];
}
void hc_split_kernel(const float* __restrict__ mixes, const float* __restrict__ scale,
                                const float* __restrict__ base, int hc, int iters, float eps, float* pre, float* post,
                                float* comb) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    pdl_wait();
    pdl_trigger();
    const size_t t = item_ct1.get_group(2);
    hc_split_row(mixes + t * 32, scale, base, hc, iters, eps, pre + t * 8,
                 post + t * 8, comb + t * 64, item_ct1.get_local_id(2));
}

// Auto generated SYCL kernel wrapper used to migration kernel function pointer.
void hc_split_kernel_wrapper(const float *__restrict mixes,
                             const float *__restrict scale,
                             const float *__restrict base, int hc, int iters,
                             float eps, float *pre, float *post, float *comb) {
    sycl::queue queue = *dpct::kernel_launcher::_que;
    unsigned int localMemSize = dpct::kernel_launcher::_local_mem_size;
    sycl::nd_range<3> nr = dpct::kernel_launcher::_nr;

    auto exp_props = sycl::ext::oneapi::experimental::properties{
        sycl::ext::oneapi::experimental::use_root_sync};

    queue.parallel_for<dpct_kernel_name<class hc_split_kernel_>>(
        nr, exp_props,
        [=](sycl::nd_item<3> item_ct1) [[sycl::reqd_sub_group_size(32)]] {
            hc_split_kernel(mixes, scale, base, hc, iters, eps, pre, post,
                            comb);
        });
}

// (DS4_HC_MIX_SPLIT) hc_mix_kernel and hc_split_kernel in one launch: each block is hc_mix_kernel's (mix m of token
// t, the same code); the token's block that finishes last (a count per token, set back to 0 by that block) then runs
// hc_split_kernel's warp on the token's mixes as the blocks stored them - read past the L1 after a fence - so the same
// values as the two launches, without the second launch and its gap
void hc_mix_split_kernel(const float* __restrict__ h,
                                                                const float* __restrict__ fn, int hcdim, float eps,
                                                                float* mixes, unsigned* cnt,
                                                                const float* __restrict__ scale,
                                                                const float* __restrict__ base, int hc, int iters,
                                                                float hc_eps, float* pre, float* post, float* comb) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    pdl_wait();
    pdl_trigger();
    auto &last = *sycl::ext::oneapi::group_local_memory_for_overwrite<unsigned>(
        sycl::ext::oneapi::this_work_item::get_work_group<3>());
    auto &mx = *sycl::ext::oneapi::group_local_memory_for_overwrite<float[32]>(
        sycl::ext::oneapi::this_work_item::get_work_group<3>());
    const int m = item_ct1.get_group(2), t = item_ct1.get_group(1);
    const float v = hc_mix_value(h, fn, hcdim, eps, m, t);
    if (item_ct1.get_local_id(2) == 0) {
        mixes[(size_t) t * 32 + m] = v;
        /* DPCT1078: Consider replacing memory_order::acq_rel with memory_order::seq_cst for correctness if strong memory order restrictions are needed. */
        sycl::atomic_fence(
            sycl::memory_order::acq_rel,
            sycl::memory_scope::device); // (the mix stored before the count
                                         // says so)
        last =
            dpct::atomic_fetch_add<sycl::access::address_space::generic_space>(
                cnt + t, 1u) == item_ct1.get_group_range(2) - 1
                ? 1u
                : 0u;
    }
    item_ct1.barrier(sycl::access::fence_space::local_space);
    if (last == 0u || item_ct1.get_local_id(2) >= 32) return;
    /* DPCT1078: Consider replacing memory_order::acq_rel with memory_order::seq_cst for correctness if strong memory order restrictions are needed. */
    sycl::atomic_fence(sycl::memory_order::acq_rel, sycl::memory_scope::device);
    const int lane = item_ct1.get_local_id(2);
    mx[lane] = lane < (int)item_ct1.get_group_range(2)
                   ? ld_fresh(mixes + (size_t)t * 32 + lane)
                   : 0.0f;
    sycl::group_barrier(sycl::ext::oneapi::this_work_item::get_sub_group());
    if (lane == 0) cnt[t] = 0u;   // (every block of the token has counted: the next launch finds 0)
    hc_split_row(mx, scale, base, hc, iters, hc_eps, pre + (size_t) t * 8, post + (size_t) t * 8,
                 comb + (size_t) t * 64, lane);
}

// Auto generated SYCL kernel wrapper used to migration kernel function pointer.
void hc_mix_split_kernel_wrapper(const float *__restrict h,
                                 const float *__restrict fn, int hcdim,
                                 float eps, float *mixes, unsigned int *cnt,
                                 const float *__restrict scale,
                                 const float *__restrict base, int hc,
                                 int iters, float hc_eps, float *pre,
                                 float *post, float *comb) {
    sycl::queue queue = *dpct::kernel_launcher::_que;
    unsigned int localMemSize = dpct::kernel_launcher::_local_mem_size;
    sycl::nd_range<3> nr = dpct::kernel_launcher::_nr;

    auto exp_props = sycl::ext::oneapi::experimental::properties{
        sycl::ext::oneapi::experimental::use_root_sync};

    queue.parallel_for<dpct_kernel_name<class hc_mix_split_kernel_>>(
        nr, exp_props,
        [=](sycl::nd_item<3> item_ct1) [[sycl::reqd_sub_group_size(32)]] {
            hc_mix_split_kernel(h, fn, hcdim, eps, mixes, cnt, scale, base, hc,
                                iters, hc_eps, pre, post, comb);
        });
}

void hc_pre_norm_kernel(const float* __restrict__ h, const float* __restrict__ mix,
                                                           const float* __restrict__ w, int dim, int hc, float eps,
                                                           float* __restrict__ x) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    pdl_wait();
    pdl_trigger();
    const int t = item_ct1.get_group(2);
    h += (size_t) t * hc * dim;
    mix += (size_t) t * 8;
    x += (size_t) t * dim;
    float r[8];
    float ss = 0.0f;
    int n = 0;
    for (int e = item_ct1.get_local_id(2); e < dim;
         e += item_ct1.get_local_range(2), ++n) {
        float a = 0.0f;
#pragma unroll
        for (int s = 0; s < hc; ++s) a += mix[s] * h[(size_t)s * dim + e];
        r[n] = a;
        ss += a * a;
    }
    const float inv = sycl::rsqrt(block_sum(ss) / (float)dim + eps);
    n = 0;
#pragma unroll
    for (int e = item_ct1.get_local_id(2); e < dim;
         e += item_ct1.get_local_range(2), ++n)
        x[e] = w != nullptr ? r[n] * inv * w[e] : r[n];
}

// Auto generated SYCL kernel wrapper used to migration kernel function pointer.
void hc_pre_norm_kernel_wrapper(const float *__restrict h,
                                const float *__restrict mix,
                                const float *__restrict w, int dim, int hc,
                                float eps, float *__restrict x) {
    sycl::queue queue = *dpct::kernel_launcher::_que;
    unsigned int localMemSize = dpct::kernel_launcher::_local_mem_size;
    sycl::nd_range<3> nr = dpct::kernel_launcher::_nr;

    auto exp_props = sycl::ext::oneapi::experimental::properties{
        sycl::ext::oneapi::experimental::use_root_sync};

    queue.parallel_for<dpct_kernel_name<class hc_pre_norm_kernel_>>(
        nr, exp_props,
        [=](sycl::nd_item<3> item_ct1) [[sycl::reqd_sub_group_size(32)]] {
            hc_pre_norm_kernel(h, mix, w, dim, hc, eps, x);
        });
}

// abliteration (ds4_ablate.hpp): row t of y loses its component along r, y -= scale * r (r . y); a block a row
void project_out_kernel(float* __restrict__ y, const float* __restrict__ r,
                                                           float scale, int dim) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    y += (size_t)item_ct1.get_group(2) * dim;
    float dot = 0.0f;
#pragma unroll
    for (int e = item_ct1.get_local_id(2); e < dim;
         e += item_ct1.get_local_range(2)) dot += r[e] * y[e];
    const float a = scale * block_sum(dot);
#pragma unroll
    for (int e = item_ct1.get_local_id(2); e < dim;
         e += item_ct1.get_local_range(2)) y[e] -= a * r[e];
}

// Auto generated SYCL kernel wrapper used to migration kernel function pointer.
void project_out_kernel_wrapper(float *__restrict y, const float *__restrict r,
                                float scale, int dim) {
    sycl::queue queue = *dpct::kernel_launcher::_que;
    unsigned int localMemSize = dpct::kernel_launcher::_local_mem_size;
    sycl::nd_range<3> nr = dpct::kernel_launcher::_nr;

    auto exp_props = sycl::ext::oneapi::experimental::properties{
        sycl::ext::oneapi::experimental::use_root_sync};

    queue.parallel_for<dpct_kernel_name<class project_out_kernel_>>(
        nr, exp_props,
        [=](sycl::nd_item<3> item_ct1) [[sycl::reqd_sub_group_size(32)]] {
            project_out_kernel(y, r, scale, dim);
        });
}

void hc_post_kernel(const float* __restrict__ y, const float* __restrict__ res,
                               const float* __restrict__ post, const float* __restrict__ comb, int dim, int hc,
                               float* __restrict__ out) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    pdl_wait();
    pdl_trigger();
    const int i = item_ct1.get_group(2) * item_ct1.get_local_range(2) +
                  item_ct1.get_local_id(2),
              t = item_ct1.get_group(1);
    if (i >= dim * hc) return;
    const int k = i / dim, e = i - k * dim;
    const float* r = res + (size_t) t * hc * dim;
    float a = post[(size_t) t * 8 + k] * y[(size_t) t * dim + e];
#pragma unroll
    for (int j = 0; j < hc; ++j) a +=
        comb[(size_t)t * 64 + j * hc + k] * r[(size_t)j * dim + e];
    out[(size_t) t * hc * dim + i] = a;
}

// Auto generated SYCL kernel wrapper used to migration kernel function pointer.
void hc_post_kernel_wrapper(const float *__restrict y,
                            const float *__restrict res,
                            const float *__restrict post,
                            const float *__restrict comb, int dim, int hc,
                            float *__restrict out) {
    sycl::queue queue = *dpct::kernel_launcher::_que;
    unsigned int localMemSize = dpct::kernel_launcher::_local_mem_size;
    sycl::nd_range<3> nr = dpct::kernel_launcher::_nr;

    auto exp_props = sycl::ext::oneapi::experimental::properties{
        sycl::ext::oneapi::experimental::use_root_sync};

    queue.parallel_for<dpct_kernel_name<class hc_post_kernel_>>(
        nr, exp_props, [=](sycl::nd_item<3> item_ct1) {
            hc_post_kernel(y, res, post, comb, dim, hc, out);
        });
}

// (DS4_HC_FUSE) hc_split_pre_norm: block 0 is hc_pre_norm_kernel's block 0, its code and its 1024 threads as they
// are, then (q set) each warp rounds the 32-blocks of x it stored as gguf's q8_quant_block does (warp w holds x[1024 n
// + 32 w + lane]: whole blocks, every lane of a warp in or past dim together); block 1 is hc_split_kernel's warp for
// hc 4, its other warps returning at once (no barrier there).  The old kernels stay as they are: hc_fuse_check
// (ds4_model.cu) compares the two paths byte for byte
/* DPCT1110: The total declared local variable size in device function hc_split_pre_norm_kernel exceeds 128 bytes and may cause high register pressure. Consult with your hardware vendor to find the total register size available and adjust the code, or use smaller sub-group size to avoid high register pressure. */
void hc_split_pre_norm_kernel(const HcFuse a) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    const size_t t = item_ct1.get_group(
        1); // (a window's row t: the old kernels' strides; row 0 as before)
    if (item_ct1.get_group(2) == 0) {
        const int dim = a.dim, hc = a.hc;
        const float* mix = a.mix + 8 * t;
        const float* h = a.h + t * (size_t) hc * dim;
        float* x = a.x + t * (size_t) dim;
        int8_t* q = a.q != nullptr ? a.q + t * (size_t) dim : nullptr;
        float* qd = a.qd != nullptr ? a.qd + t * (size_t) (dim / 32) : nullptr;
        float r[8];
        float ss = 0.0f;
        int n = 0;
        for (int e = item_ct1.get_local_id(2); e < dim;
             e += item_ct1.get_local_range(2), ++n) {
            float v = 0.0f;
#pragma unroll
            for (int s = 0; s < hc; ++s) v += mix[s] * h[(size_t)s * dim + e];
            r[n] = v;
            ss += v * v;
        }
        const float inv = sycl::rsqrt(block_sum(ss) / (float)dim + a.eps);
        n = 0;
        for (int e = item_ct1.get_local_id(2); e < dim;
             e += item_ct1.get_local_range(2), ++n) {
            const float v = a.w != nullptr ? r[n] * inv * a.w[e] : r[n];
            x[e] = v;
            if (q == nullptr) continue;
            float am = sycl::fabs(v); // (q8_quant_block's ops on the value
                                      // stored, from the warp's own registers)
#pragma unroll
            /* DPCT1108: '__shfl_xor_sync' was migrated with the experimental feature masked sub_group function which may not be supported by all compilers or runtimes. You may need to adjust the code. */
            for (int o = 16; o > 0; o >>= 1) am = sycl::fmax(
                am,
                dpct::experimental::permute_sub_group_by_xor(
                    0xffffffffu,
                    sycl::ext::oneapi::this_work_item::get_sub_group(), am, o));
            const float sc = am / 127.0f;
            q[e] =
                (int8_t)(am > 0.0f
                             ? sycl::vec<float, 1>{(v / sc)}
                                   .convert<int, sycl::rounding_mode::rte>()[0]
                             : 0);
            if ((item_ct1.get_local_id(2) & 31) == 0) qd[e / 32] = sc;
        }
        return;
    }
    if (item_ct1.get_local_id(2) >= 32) return;
    const int lane = item_ct1.get_local_id(2), hc = a.hc;
    const float* mx = a.mixes + 32 * t;
    float* pre = a.pre + 8 * t;
    float* post = a.post + 8 * t;
    float* comb = a.comb + 64 * t;
    float* pre_copy = a.pre_copy != nullptr ? a.pre_copy + 8 * t : nullptr;
    const float eps = a.hc_eps;
    float pv = 0.0f;
    if (lane < hc) {
        pv = 1.0f / (1.0f + sycl::native::exp(
                                -(mx[lane] * a.scale[0] + a.base[lane]))) +
             eps;
        pre[lane] = pv;
        post[lane] =
            2.0f / (1.0f + sycl::native::exp(-(mx[hc + lane] * a.scale[1] +
                                               a.base[hc + lane])));
    }
    if (pre_copy != nullptr && lane < 8) {   // (the layer's copy of the 8 slots: the rest are pre's own bits)
        if (lane < hc) pre_copy[lane] = pv;
        else ((uint32_t*) pre_copy)[lane] = ((const uint32_t*) pre)[lane];
    }
    // rows are the 4-lane groups (j = lane / 4), columns the lanes 4 apart (k = lane % 4)
    const bool on = lane < 16;
    float c = on ? mx[8 + lane] * a.scale[2] + a.base[8 + lane] : -FLT_MAX;
    auto row_sum = [&](float v) {
        /* DPCT1108: '__shfl_xor_sync' was migrated with the experimental feature masked sub_group function which may not be supported by all compilers or runtimes. You may need to adjust the code. */
        v += dpct::experimental::permute_sub_group_by_xor(
            0xffffffffu, sycl::ext::oneapi::this_work_item::get_sub_group(), v,
            1);
        /* DPCT1108: '__shfl_xor_sync' was migrated with the experimental feature masked sub_group function which may not be supported by all compilers or runtimes. You may need to adjust the code. */
        return v + dpct::experimental::permute_sub_group_by_xor(
                       0xffffffffu,
                       sycl::ext::oneapi::this_work_item::get_sub_group(), v,
                       2);
    };
    auto col_sum = [&](float v) {
        /* DPCT1108: '__shfl_xor_sync' was migrated with the experimental feature masked sub_group function which may not be supported by all compilers or runtimes. You may need to adjust the code. */
        v += dpct::experimental::permute_sub_group_by_xor(
            0xffffffffu, sycl::ext::oneapi::this_work_item::get_sub_group(), v,
            4);
        /* DPCT1108: '__shfl_xor_sync' was migrated with the experimental feature masked sub_group function which may not be supported by all compilers or runtimes. You may need to adjust the code. */
        return v + dpct::experimental::permute_sub_group_by_xor(
                       0xffffffffu,
                       sycl::ext::oneapi::this_work_item::get_sub_group(), v,
                       8);
    };
    /* DPCT1108: '__shfl_xor_sync' was migrated with the experimental feature masked sub_group function which may not be supported by all compilers or runtimes. You may need to adjust the code. */
    float m = sycl::fmax(
        c, dpct::experimental::permute_sub_group_by_xor(
               0xffffffffu, sycl::ext::oneapi::this_work_item::get_sub_group(),
               c, 1));
    /* DPCT1108: '__shfl_xor_sync' was migrated with the experimental feature masked sub_group function which may not be supported by all compilers or runtimes. You may need to adjust the code. */
    m = sycl::fmax(m, dpct::experimental::permute_sub_group_by_xor(
                          0xffffffffu,
                          sycl::ext::oneapi::this_work_item::get_sub_group(), m,
                          2));
    c = on ? sycl::native::exp(c - m) : 0.0f;
    c = c / row_sum(c) + eps;                       // softmax over each row, + eps
    c = on ? c : 0.0f;
    c = c / (col_sum(c) + eps);                     // each destination column over its sources
#pragma unroll
    for (int it = 1; it < a.iters; ++it) {
        c = c / (row_sum(c) + eps);
        c = c / (col_sum(c) + eps);
    }
    if (on) comb[lane] = c;
}

// Auto generated SYCL kernel wrapper used to migration kernel function pointer.
void hc_split_pre_norm_kernel_wrapper(const HcFuse a) {
    sycl::queue queue = *dpct::kernel_launcher::_que;
    unsigned int localMemSize = dpct::kernel_launcher::_local_mem_size;
    sycl::nd_range<3> nr = dpct::kernel_launcher::_nr;

    auto exp_props = sycl::ext::oneapi::experimental::properties{
        sycl::ext::oneapi::experimental::use_root_sync};

    queue.parallel_for<dpct_kernel_name<class hc_split_pre_norm_kernel_>>(
        nr, exp_props,
        [=](sycl::nd_item<3> item_ct1) [[sycl::reqd_sub_group_size(32)]] {
            hc_split_pre_norm_kernel(a);
        });
}

// (DS4_HC_MSN) hc_mix + hc_split_pre_norm in one launch (ds4_kernels.cuh); grid (nmb + 1, T) of 1024 threads, nmb =
// ceil(n_mix / 4); hc_msn_check (ds4_model.cu) compares it with the two launches byte for byte at load
/* DPCT1110: The total declared local variable size in device function hc_msn_kernel exceeds 128 bytes and may cause high register pressure. Consult with your hardware vendor to find the total register size available and adjust the code, or use smaller sub-group size to avoid high register pressure. */
void hc_msn_kernel(const HcMsn a) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    pdl_wait();
    pdl_trigger();
    const size_t t = item_ct1.get_group(1);
    const HcFuse& f = a.f;
    const int dim = f.dim, hc = f.hc, hcdim = hc * dim;
    const int nmb = (a.n_mix + 3) / 4;
    if ((int)item_ct1.get_group(2) ==
        nmb) { // hc_split_pre_norm's norm block, its code and its 1024 threads
               // as they are
        const float* mix = f.mix + 8 * t;
        const float* h = f.h + t * (size_t) hcdim;
        float* x = f.x + t * (size_t) dim;
        int8_t* q = f.q != nullptr ? f.q + t * (size_t) dim : nullptr;
        float* qd = f.qd != nullptr ? f.qd + t * (size_t) (dim / 32) : nullptr;
        float r[8];
        float ss = 0.0f;
        int n = 0;
        // (2 Dec) hc 4 and dim <= 8 * 1024: a thread's 4 x 8 h values and its norm weights loaded before any sum - one
        // round trip to memory instead of one a value, the sums the loop's below in its order (hc_msn_check)
        const bool four =
            hc == 4 && dim <= 8 * (int)item_ct1.get_local_range(2);
        float wn[8];
        if (four) {
            float hv[8][4];
#pragma unroll
            for (int u = 0; u < 8; ++u) {
                const int e = (int)item_ct1.get_local_id(2) +
                              u * (int)item_ct1.get_local_range(2);
                if (e < dim) {
#pragma unroll
                    for (int s = 0; s < 4; ++s) hv[u][s] = h[(size_t) s * dim + e];
                    wn[u] = f.w != nullptr ? f.w[e] : 0.0f;
                }
            }
#pragma unroll
            for (int u = 0; u < 8; ++u)
                if ((int)item_ct1.get_local_id(2) +
                        u * (int)item_ct1.get_local_range(2) <
                    dim) {
                    float v = 0.0f;
#pragma unroll
                    for (int s = 0; s < 4; ++s) v += mix[s] * hv[u][s];
                    r[u] = v;
                    ss += v * v;
                }
        } else
            for (int e = item_ct1.get_local_id(2); e < dim;
                 e += item_ct1.get_local_range(2), ++n) {
                float v = 0.0f;
#pragma unroll
                for (int s = 0; s < hc; ++s) v +=
                    mix[s] * h[(size_t)s * dim + e];
                r[n] = v;
                ss += v * v;
            }
        const float inv = sycl::rsqrt(block_sum(ss) / (float)dim + f.eps);
        if (four && q == nullptr) {
#pragma unroll
            for (int u = 0; u < 8; ++u) {
                const int e = (int)item_ct1.get_local_id(2) +
                              u * (int)item_ct1.get_local_range(2);
                if (e < dim) x[e] = f.w != nullptr ? r[u] * inv * wn[u] : r[u];
            }
            return;
        }
        n = 0;
        for (int e = item_ct1.get_local_id(2); e < dim;
             e += item_ct1.get_local_range(2), ++n) {
            const float v = f.w != nullptr ? r[n] * inv * f.w[e] : r[n];
            x[e] = v;
            if (q == nullptr) continue;
            float am = sycl::fabs(v);
#pragma unroll
            /* DPCT1108: '__shfl_xor_sync' was migrated with the experimental feature masked sub_group function which may not be supported by all compilers or runtimes. You may need to adjust the code. */
            for (int o = 16; o > 0; o >>= 1) am = sycl::fmax(
                am,
                dpct::experimental::permute_sub_group_by_xor(
                    0xffffffffu,
                    sycl::ext::oneapi::this_work_item::get_sub_group(), am, o));
            const float sc = am / 127.0f;
            q[e] =
                (int8_t)(am > 0.0f
                             ? sycl::vec<float, 1>{(v / sc)}
                                   .convert<int, sycl::rounding_mode::rte>()[0]
                             : 0);
            if ((item_ct1.get_local_id(2) & 31) == 0) qd[e / 32] = sc;
        }
        return;
    }
    // four hc_mix blocks in one: group gq (256 threads) is hc_mix_kernel's block m = 4 blockIdx.x + gq - hc_mix_value's
    // loop on its own thread index, then block_sum's order on its own 8 warps (each warp's butterfly, then the 8 sums
    // in one warp, 24 zeros beside them)
    auto &red =
        *sycl::ext::oneapi::group_local_memory_for_overwrite<float[4][2][8]>(
            sycl::ext::oneapi::this_work_item::get_work_group<3>());
    auto &tot =
        *sycl::ext::oneapi::group_local_memory_for_overwrite<float[4][2]>(
            sycl::ext::oneapi::this_work_item::get_work_group<3>());
    auto &last =
        *sycl::ext::oneapi::group_local_memory_for_overwrite<unsigned[4]>(
            sycl::ext::oneapi::this_work_item::get_work_group<3>());
    auto &mx = *sycl::ext::oneapi::group_local_memory_for_overwrite<float[32]>(
        sycl::ext::oneapi::this_work_item::get_work_group<3>());
    const int gq = item_ct1.get_local_id(2) >> 8,
              st = item_ct1.get_local_id(2) & 255,
              lane = item_ct1.get_local_id(2) & 31, wg = st >> 5;
    const int m = 4 * (int)item_ct1.get_group(2) + gq;
    float acc = 0.0f, sq = 0.0f;
    if (m < a.n_mix) {
        const float* w = a.fn + (size_t) m * hcdim;
        const float* xh = f.h + t * (size_t) hcdim;
        // (2 Dec) kB steps' loads out together, then their sums in the loop's order: hcdim 20480 takes a thread 2
        // round trips to memory, not 20 (the loop alone waited for each step's two loads before its sums)
        constexpr int kB = 10, kStep = kThreads * 4;
        int k = st * 4;
        for (; k + (kB - 1) * kStep < hcdim; k += kB * kStep) {
            sycl::float4 hv[kB], wv[kB];
#pragma unroll
            for (int b = 0; b < kB; ++b) {
                hv[b] = *(const sycl::float4 *)(xh + k + b * kStep);
                wv[b] = *(const sycl::float4 *)(w + k + b * kStep);
            }
#pragma unroll
            for (int b = 0; b < kB; ++b) {
                acc += hv[b].x() * wv[b].x() + hv[b].y() * wv[b].y() +
                       hv[b].z() * wv[b].z() + hv[b].w() * wv[b].w();
                sq += hv[b].x() * hv[b].x() + hv[b].y() * hv[b].y() +
                      hv[b].z() * hv[b].z() + hv[b].w() * hv[b].w();
            }
        }
        for (; k < hcdim; k += kStep) {
            const sycl::float4 hv = *(const sycl::float4 *)(xh + k);
            const sycl::float4 wv = *(const sycl::float4 *)(w + k);
            acc += hv.x() * wv.x() + hv.y() * wv.y() + hv.z() * wv.z() +
                   hv.w() * wv.w();
            sq += hv.x() * hv.x() + hv.y() * hv.y() + hv.z() * hv.z() +
                  hv.w() * hv.w();
        }
    }
    acc = warp_sum(acc);
    sq = warp_sum(sq);
    if (lane == 0) {
        red[gq][0][wg] = acc;
        red[gq][1][wg] = sq;
    }
    /* DPCT1065: Consider replacing sycl::nd_item::barrier() with sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better performance if there is no access to global memory. */
    item_ct1.barrier();
    if (wg == 0) {
        const float ua = warp_sum(lane < 8 ? red[gq][0][lane] : 0.0f);
        const float us = warp_sum(lane < 8 ? red[gq][1][lane] : 0.0f);
        if (lane == 0) {
            tot[gq][0] = ua;
            tot[gq][1] = us;
        }
    }
    /* DPCT1065: Consider replacing sycl::nd_item::barrier() with sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better performance if there is no access to global memory. */
    item_ct1.barrier();
    float* mixes = (float*) f.mixes;
    if (st == 0) {
        last[gq] = 0u;
        if (m < a.n_mix) {
            mixes[t * 32 + m] =
                tot[gq][0] * sycl::rsqrt(tot[gq][1] / (float)hcdim + a.mix_eps);
            /* DPCT1078: Consider replacing memory_order::acq_rel with memory_order::seq_cst for correctness if strong memory order restrictions are needed. */
            sycl::atomic_fence(
                sycl::memory_order::acq_rel,
                sycl::memory_scope::device); // (the mix stored before the count
                                             // says so)
            last[gq] = dpct::atomic_fetch_add<
                           sycl::access::address_space::generic_space>(
                           a.cnt + t, 1u) == (unsigned)a.n_mix - 1
                           ? 1u
                           : 0u;
        }
    }
    /* DPCT1065: Consider replacing sycl::nd_item::barrier() with sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better performance if there is no access to global memory. */
    item_ct1.barrier();
    if (last[gq] == 0u || wg != 0) return;   // (the row's last group: its first warp runs the split)
    /* DPCT1078: Consider replacing memory_order::acq_rel with memory_order::seq_cst for correctness if strong memory order restrictions are needed. */
    sycl::atomic_fence(sycl::memory_order::acq_rel, sycl::memory_scope::device);
    mx[lane] = lane < a.n_mix ? ld_fresh(mixes + t * 32 + lane) : 0.0f;
    sycl::group_barrier(sycl::ext::oneapi::this_work_item::get_sub_group());
    if (lane == 0) a.cnt[t] = 0u;   // (every mix block of the row has counted: the next launch finds 0)
    float* pre = f.pre + 8 * t;
    float* post = f.post + 8 * t;
    float* comb = f.comb + 64 * t;
    float* pre_copy = f.pre_copy != nullptr ? f.pre_copy + 8 * t : nullptr;
    const float eps = f.hc_eps;
    float pv = 0.0f;
    if (lane < hc) {
        pv = 1.0f / (1.0f + sycl::native::exp(
                                -(mx[lane] * f.scale[0] + f.base[lane]))) +
             eps;
        pre[lane] = pv;
        post[lane] =
            2.0f / (1.0f + sycl::native::exp(-(mx[hc + lane] * f.scale[1] +
                                               f.base[hc + lane])));
    }
    if (pre_copy != nullptr && lane < 8) {
        if (lane < hc) pre_copy[lane] = pv;
        else ((uint32_t*) pre_copy)[lane] = ((const uint32_t*) pre)[lane];
    }
    const bool on = lane < 16;
    float c = on ? mx[8 + lane] * f.scale[2] + f.base[8 + lane] : -FLT_MAX;
    auto row_sum = [&](float u) {
        /* DPCT1108: '__shfl_xor_sync' was migrated with the experimental feature masked sub_group function which may not be supported by all compilers or runtimes. You may need to adjust the code. */
        u += dpct::experimental::permute_sub_group_by_xor(
            0xffffffffu, sycl::ext::oneapi::this_work_item::get_sub_group(), u,
            1);
        /* DPCT1108: '__shfl_xor_sync' was migrated with the experimental feature masked sub_group function which may not be supported by all compilers or runtimes. You may need to adjust the code. */
        return u + dpct::experimental::permute_sub_group_by_xor(
                       0xffffffffu,
                       sycl::ext::oneapi::this_work_item::get_sub_group(), u,
                       2);
    };
    auto col_sum = [&](float u) {
        /* DPCT1108: '__shfl_xor_sync' was migrated with the experimental feature masked sub_group function which may not be supported by all compilers or runtimes. You may need to adjust the code. */
        u += dpct::experimental::permute_sub_group_by_xor(
            0xffffffffu, sycl::ext::oneapi::this_work_item::get_sub_group(), u,
            4);
        /* DPCT1108: '__shfl_xor_sync' was migrated with the experimental feature masked sub_group function which may not be supported by all compilers or runtimes. You may need to adjust the code. */
        return u + dpct::experimental::permute_sub_group_by_xor(
                       0xffffffffu,
                       sycl::ext::oneapi::this_work_item::get_sub_group(), u,
                       8);
    };
    /* DPCT1108: '__shfl_xor_sync' was migrated with the experimental feature masked sub_group function which may not be supported by all compilers or runtimes. You may need to adjust the code. */
    float mm = sycl::fmax(
        c, dpct::experimental::permute_sub_group_by_xor(
               0xffffffffu, sycl::ext::oneapi::this_work_item::get_sub_group(),
               c, 1));
    /* DPCT1108: '__shfl_xor_sync' was migrated with the experimental feature masked sub_group function which may not be supported by all compilers or runtimes. You may need to adjust the code. */
    mm = sycl::fmax(mm, dpct::experimental::permute_sub_group_by_xor(
                            0xffffffffu,
                            sycl::ext::oneapi::this_work_item::get_sub_group(),
                            mm, 2));
    c = on ? sycl::native::exp(c - mm) : 0.0f;
    c = c / row_sum(c) + eps;
    c = on ? c : 0.0f;
    c = c / (col_sum(c) + eps);
#pragma unroll
    for (int it = 1; it < f.iters; ++it) {
        c = c / (row_sum(c) + eps);
        c = c / (col_sum(c) + eps);
    }
    if (on) comb[lane] = c;
}

// Auto generated SYCL kernel wrapper used to migration kernel function pointer.
void hc_msn_kernel_wrapper(const HcMsn a) {
    sycl::queue queue = *dpct::kernel_launcher::_que;
    unsigned int localMemSize = dpct::kernel_launcher::_local_mem_size;
    sycl::nd_range<3> nr = dpct::kernel_launcher::_nr;

    auto exp_props = sycl::ext::oneapi::experimental::properties{
        sycl::ext::oneapi::experimental::use_root_sync};

    queue.parallel_for<dpct_kernel_name<class hc_msn_kernel_>>(
        nr, exp_props,
        [=](sycl::nd_item<3> item_ct1) [[sycl::reqd_sub_group_size(32)]] {
            hc_msn_kernel(a);
        });
}

// ---------------------------------------------------------------- gemv over F16 weights, a warp a row
void gemv_f16_kernel(const uint16_t* __restrict__ W, const float* __restrict__ x,
                                                            int n, int k, float alpha, float* __restrict__ y) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    pdl_wait();
    pdl_trigger();
    const int row = item_ct1.get_group(2) * (kThreads / 32) +
                    (item_ct1.get_local_id(2) >> 5);
    const int lane = item_ct1.get_local_id(2) & 31, t = item_ct1.get_group(1);
    if (row >= n) return;
    const uint16_t* w = W + (size_t) row * k;
    const float* xv = x + (size_t) t * k;
    float acc = 0.0f;
    for (int c = lane * 8; c < k; c += 32 * 8) {
        const sycl::uint4 q = *(const sycl::uint4 *)(w + c);
        const sycl::half2 *hp = (const sycl::half2 *)&q;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const sycl::float2 f =
                hp[i].template convert<float, sycl::rounding_mode::automatic>();
            acc += f.x() * xv[c + 2 * i] + f.y() * xv[c + 2 * i + 1];
        }
    }
    acc = warp_sum(acc);
    if (lane == 0) y[(size_t) t * n + row] = alpha * acc;
}

// Auto generated SYCL kernel wrapper used to migration kernel function pointer.
void gemv_f16_kernel_wrapper(const uint16_t *__restrict W,
                             const float *__restrict x, int n, int k,
                             float alpha, float *__restrict y) {
    sycl::queue queue = *dpct::kernel_launcher::_que;
    unsigned int localMemSize = dpct::kernel_launcher::_local_mem_size;
    sycl::nd_range<3> nr = dpct::kernel_launcher::_nr;

    auto exp_props = sycl::ext::oneapi::experimental::properties{
        sycl::ext::oneapi::experimental::use_root_sync};
    dpct::has_capability_or_fail(queue.get_device(), {sycl::aspect::fp16});

    queue.parallel_for<dpct_kernel_name<class gemv_f16_kernel_>>(
        nr, exp_props,
        [=](sycl::nd_item<3> item_ct1) [[sycl::reqd_sub_group_size(32)]] {
            gemv_f16_kernel(W, x, n, k, alpha, y);
        });
}

// ... for T activations (rows ldx apart, 16-byte aligned; outputs ldy apart), kRowsT of them a block (grid y): each
// weight row read once for the block's activations, theirs in float4s - each activation's sum gemv_f16_kernel's (the
// same products in the same order), so its bits too.  (A block for all of them, 16 at most, was slower than a launch
// a token: its accumulators and guards kept the loop from unrolling - 66 against 29 us at 5 tokens on an RTX 5060 Ti,
// this 9)
constexpr int kRowsT = 2;
/* DPCT1110: The total declared local variable size in device function gemv_f16_rows_kernel exceeds 128 bytes and may cause high register pressure. Consult with your hardware vendor to find the total register size available and adjust the code, or use smaller sub-group size to avoid high register pressure. */
void gemv_f16_rows_kernel(const uint16_t *__restrict__ W,
                          const float *__restrict__ x, size_t ldx, int n, int k,
                          int T, float alpha, float *__restrict__ y,
                          size_t ldy) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    pdl_wait();
    pdl_trigger();
    const int row = item_ct1.get_group(2) * (kThreads / 32) +
                    (item_ct1.get_local_id(2) >> 5);
    const int lane = item_ct1.get_local_id(2) & 31;
    const int t0 = item_ct1.get_group(1) * kRowsT,
              nt = sycl::min(kRowsT, T - t0);
    if (row >= n) return;
    const uint16_t* w = W + (size_t) row * k;
    float acc[kRowsT];
#pragma unroll
    for (int t = 0; t < kRowsT; ++t) acc[t] = 0.0f;
    for (int c = lane * 8; c < k; c += 32 * 8) {
        const sycl::uint4 q = *(const sycl::uint4 *)(w + c);
        const sycl::half2 *hp = (const sycl::half2 *)&q;
        float xv[kRowsT][8];
#pragma unroll
        for (int t = 0; t < kRowsT; ++t)
            if (t < nt) {
                const float* xp = x + (size_t) (t0 + t) * ldx + c;
                const sycl::float4 a = *(const sycl::float4 *)xp,
                                   b = *(const sycl::float4 *)(xp + 4);
                xv[t][0] = a.x(), xv[t][1] = a.y(), xv[t][2] = a.z(),
                xv[t][3] = a.w();
                xv[t][4] = b.x(), xv[t][5] = b.y(), xv[t][6] = b.z(),
                xv[t][7] = b.w();
            }
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const sycl::float2 f =
                hp[i].template convert<float, sycl::rounding_mode::automatic>();
#pragma unroll
            for (int t = 0; t < kRowsT; ++t)
                if (t < nt) acc[t] +=
                    f.x() * xv[t][2 * i] + f.y() * xv[t][2 * i + 1];
        }
    }
#pragma unroll
    for (int t = 0; t < kRowsT; ++t)
        if (t < nt) {
            const float a = warp_sum(acc[t]);
            if (lane == 0) y[(size_t) (t0 + t) * ldy + row] = alpha * a;
        }
}

// Auto generated SYCL kernel wrapper used to migration kernel function pointer.
void gemv_f16_rows_kernel_wrapper(const uint16_t *__restrict W,
                                  const float *__restrict x, size_t ldx, int n,
                                  int k, int T, float alpha,
                                  float *__restrict y, size_t ldy) {
    sycl::queue queue = *dpct::kernel_launcher::_que;
    unsigned int localMemSize = dpct::kernel_launcher::_local_mem_size;
    sycl::nd_range<3> nr = dpct::kernel_launcher::_nr;

    auto exp_props = sycl::ext::oneapi::experimental::properties{
        sycl::ext::oneapi::experimental::use_root_sync};
    dpct::has_capability_or_fail(queue.get_device(), {sycl::aspect::fp16});

    queue.parallel_for<dpct_kernel_name<class gemv_f16_rows_kernel_>>(
        nr, exp_props,
        [=](sycl::nd_item<3> item_ct1) [[sycl::reqd_sub_group_size(32)]] {
            gemv_f16_rows_kernel(W, x, ldx, n, k, T, alpha, y, ldy);
        });
}

// ---------------------------------------------------------------- gemv over F32 weights, a warp a row (the router)
// float4 c of a router row: F32 weights as they are, or the pack's BF16 widened (exactly: the same four values) - the
// kernels below sum the same F32 products in the same order either way, so a BF16 router keeps the F32 copy's bits
// with half its bytes read (DeepSeek-V4.1's router is BF16 in its GGUFs: 3.9 MB a layer instead of 7.9)
__dpct_inline__ sycl::float4 gate_ld(const float *__restrict__ w, int c) {
    return ((const sycl::float4 *)w)[c];
}
__dpct_inline__ sycl::float4 gate_ld(const uint16_t *__restrict__ w, int c) {
    const sycl::uint2 a = ((const sycl::uint2 *)w)[c];
    return sycl::float4(bf16f((uint16_t)a.x()), bf16f((uint16_t)(a.x() >> 16)),
                        bf16f((uint16_t)a.y()), bf16f((uint16_t)(a.y() >> 16)));
}
// a decoded token's router row is 5120 values a warp: kGateLd of a lane's float4s are loaded before any is summed
// (the loads in flight, not one at a time), then summed in the order c = lane + 32 j as before - the same bits.  On
// AMD 4 (gfx1151: the router 52 -> 21 us with BF16 weights); NVIDIA keeps one at a time, the loop as it was
#if defined(MAYA_USE_HIP)
constexpr int kGateLd = 4;
#else
constexpr int kGateLd = 1;
#endif
template <typename TW>
__dpct_inline__ float gate_row(const TW *__restrict__ w,
                               const sycl::float4 *__restrict__ xv, int k4,
                               int lane) {
    float acc = 0.0f;
    int c = lane;
    for (; c + 32 * (kGateLd - 1) < k4; c += 32 * kGateLd) {
        sycl::float4 a[kGateLd];
#pragma unroll
        for (int u = 0; u < kGateLd; ++u) a[u] = gate_ld(w, c + 32 * u);
#pragma unroll
        for (int u = 0; u < kGateLd; ++u) {
            const sycl::float4 b = xv[c + 32 * u];
            acc = sycl::fma(a[u].x(), (float)(b.x()), acc);
            acc = sycl::fma(a[u].y(), (float)(b.y()), acc);
            acc = sycl::fma(a[u].z(), (float)(b.z()), acc);
            acc = sycl::fma(a[u].w(), (float)(b.w()), acc);
        }
    }
    for (; c < k4; c += 32) {
        const sycl::float4 a = gate_ld(w, c), b = xv[c];
        acc = sycl::fma((float)(a.x()), (float)(b.x()), acc);
        acc = sycl::fma((float)(a.y()), (float)(b.y()), acc);
        acc = sycl::fma((float)(a.z()), (float)(b.z()), acc);
        acc = sycl::fma((float)(a.w()), (float)(b.w()), acc);
    }
    return warp_sum(acc);
}
template <typename TW>
void gemv_f32_kernel(const TW* __restrict__ W, const float* __restrict__ x,
                                                            int n, int k, float* __restrict__ y, int ldy) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    pdl_wait();
    pdl_trigger();
    const int row = item_ct1.get_group(2) * (kThreads / 32) +
                    (item_ct1.get_local_id(2) >> 5);
    const int lane = item_ct1.get_local_id(2) & 31, t = item_ct1.get_group(1);
    if (row >= n) return;
    const float acc =
        gate_row(W + (size_t)row * k, (const sycl::float4 *)(x + (size_t)t * k),
                 k / 4, lane);
    if (lane == 0) y[(size_t) t * ldy + row] = acc;
}

// Auto generated SYCL kernel wrapper used to migration kernel function pointer.
template <typename TW>
void gemv_f32_kernel_wrapper(const TW *__restrict W, const float *__restrict x,
                             int n, int k, float *__restrict y, int ldy) {
    sycl::queue queue = *dpct::kernel_launcher::_que;
    unsigned int localMemSize = dpct::kernel_launcher::_local_mem_size;
    sycl::nd_range<3> nr = dpct::kernel_launcher::_nr;

    auto exp_props = sycl::ext::oneapi::experimental::properties{
        sycl::ext::oneapi::experimental::use_root_sync};

    queue.parallel_for<dpct_kernel_name<class gemv_f32_kernel_, TW>>(
        nr, exp_props,
        [=](sycl::nd_item<3> item_ct1) [[sycl::reqd_sub_group_size(32)]] {
            gemv_f32_kernel<TW>(W, x, n, k, y, ldy);
        });
}

// (DS4_ROUTE_FUSE, a decoded token: T 1) two gemv_f32_kernel launches in one grid - its first cdiv(n0, 8) blocks are
// W0's rows into y0, the rest W1's into y1 - each row gemv_f32_kernel's code (a warp a row, a lane's float4s c = lane +
// 32 j in order, fmaf, the warp's sum), so each row's bits.  The old kernel stays as it is: route_fuse_check
// (ds4_model.cu) compares the two
// (DS4_X_EARLY) a block past the dots' copies kThreads float4s of x's row t into the request (host memory): the copy
// beside the router's dots in the same launch, so route_pair no longer stores x after its routing (the same bytes)
__dpct_inline__ void x_copy_block(const float *__restrict__ x, int k, int t,
                                  float *xdst, size_t xpitch, int chunk) {
    const int i =
        chunk * kThreads +
        (int)sycl::ext::oneapi::this_work_item::get_nd_item<3>().get_local_id(
            2);
    if (i < k / 4)((sycl::float4 *)(xdst + (size_t)t * xpitch))[i] =
        ((const sycl::float4 *)(x + (size_t)t * k))[i];
}
template <typename TW>
void gemv_f32_pair_kernel(const TW* __restrict__ W0, int n0,
                                                                 float* __restrict__ y0, const TW* __restrict__ W1,
                                                                 int n1, float* __restrict__ y1,
                                                                 const float* __restrict__ x, int k,
                                                                 float* xdst = nullptr, size_t xpitch = 0) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    const int b0 = (n0 + kThreads / 32 - 1) / (kThreads / 32);
    if (xdst != nullptr &&
        (int)item_ct1.get_group(2) >=
            b0 + (n1 + kThreads / 32 - 1) / (kThreads / 32)) {
        x_copy_block(x, k, 0, xdst, xpitch,
                     (int)item_ct1.get_group(2) - b0 -
                         (n1 + kThreads / 32 - 1) / (kThreads / 32));
        return;
    }
    const bool second = (int)item_ct1.get_group(2) >= b0;
    const TW* W = second ? W1 : W0;
    const int n = second ? n1 : n0;
    float* y = second ? y1 : y0;
    const int row =
        ((int)item_ct1.get_group(2) - (second ? b0 : 0)) * (kThreads / 32) +
        (item_ct1.get_local_id(2) >> 5);
    const int lane = item_ct1.get_local_id(2) & 31;
    if (row >= n) return;
    const float acc =
        gate_row(W + (size_t)row * k, (const sycl::float4 *)x, k / 4, lane);
    if (lane == 0) y[row] = acc;
}

// Auto generated SYCL kernel wrapper used to migration kernel function pointer.
template <typename TW>
void gemv_f32_pair_kernel_wrapper(const TW *__restrict W0, int n0,
                                  float *__restrict y0, const TW *__restrict W1,
                                  int n1, float *__restrict y1,
                                  const float *__restrict x, int k,
                                  float *xdst = nullptr, size_t xpitch = 0) {
    sycl::queue queue = *dpct::kernel_launcher::_que;
    unsigned int localMemSize = dpct::kernel_launcher::_local_mem_size;
    sycl::nd_range<3> nr = dpct::kernel_launcher::_nr;

    auto exp_props = sycl::ext::oneapi::experimental::properties{
        sycl::ext::oneapi::experimental::use_root_sync};

    queue.parallel_for<dpct_kernel_name<class gemv_f32_pair_kernel_, TW>>(
        nr, exp_props,
        [=](sycl::nd_item<3> item_ct1) [[sycl::reqd_sub_group_size(32)]] {
            gemv_f32_pair_kernel<TW>(W0, n0, y0, W1, n1, y1, x, k, xdst,
                                     xpitch);
        });
}

// (DS4_ROUTER_ROWS=2 with DS4_ROUTE_FUSE: a decode window, T 2 .. kWin) gemv_f32_pair_kernel on a grid of T rows of
// blocks, blockIdx.y the token - each (token, row) the one-token kernel's code (gate_row: a lane's float4s c = lane +
// 32 j in order, fmaf, the warp's sum), so the rows kernel's bits too, as upstream's DS4_ROUTER_ROWS=2 for one router
template <typename TW>
void gemv_f32_pair_tok_kernel(const TW* __restrict__ W0, int n0,
                                                                     float* __restrict__ y0, const TW* __restrict__ W1,
                                                                     int n1, float* __restrict__ y1,
                                                                     const float* __restrict__ x, int k, int ldy,
                                                                     float* xdst = nullptr, size_t xpitch = 0) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    const int b0 = (n0 + kThreads / 32 - 1) / (kThreads / 32);
    if (xdst != nullptr &&
        (int)item_ct1.get_group(2) >=
            b0 + (n1 + kThreads / 32 - 1) / (kThreads / 32)) {
        x_copy_block(x, k, (int)item_ct1.get_group(1), xdst, xpitch,
                     (int)item_ct1.get_group(2) - b0 -
                         (n1 + kThreads / 32 - 1) / (kThreads / 32));
        return;
    }
    const bool second = (int)item_ct1.get_group(2) >= b0;
    const TW* W = second ? W1 : W0;
    const int n = second ? n1 : n0;
    float* y = second ? y1 : y0;
    const int row =
        ((int)item_ct1.get_group(2) - (second ? b0 : 0)) * (kThreads / 32) +
        (item_ct1.get_local_id(2) >> 5);
    const int lane = item_ct1.get_local_id(2) & 31, t = item_ct1.get_group(1);
    if (row >= n) return;
    const float acc =
        gate_row(W + (size_t)row * k, (const sycl::float4 *)(x + (size_t)t * k),
                 k / 4, lane);
    if (lane == 0) y[(size_t) t * ldy + row] = acc;
}

// Auto generated SYCL kernel wrapper used to migration kernel function pointer.
template <typename TW>
void gemv_f32_pair_tok_kernel_wrapper(const TW *__restrict W0, int n0,
                                      float *__restrict y0,
                                      const TW *__restrict W1, int n1,
                                      float *__restrict y1,
                                      const float *__restrict x, int k, int ldy,
                                      float *xdst = nullptr,
                                      size_t xpitch = 0) {
    sycl::queue queue = *dpct::kernel_launcher::_que;
    unsigned int localMemSize = dpct::kernel_launcher::_local_mem_size;
    sycl::nd_range<3> nr = dpct::kernel_launcher::_nr;

    auto exp_props = sycl::ext::oneapi::experimental::properties{
        sycl::ext::oneapi::experimental::use_root_sync};

    queue.parallel_for<dpct_kernel_name<class gemv_f32_pair_tok_kernel_, TW>>(
        nr, exp_props,
        [=](sycl::nd_item<3> item_ct1) [[sycl::reqd_sub_group_size(32)]] {
            gemv_f32_pair_tok_kernel<TW>(W0, n0, y0, W1, n1, y1, x, k, ldy,
                                         xdst, xpitch);
        });
}

// ... a prompt's rows: a block 8 rows of W for kGemvT tokens, their inputs kGemvK float4s at a time in shared memory.
// Each (token, row) sums as the one-token kernel does (a lane's float4s c = lane + 32 j in order, then the warp's sum),
// so the prompt's router logits keep the token path's bits - with W read once per kGemvT tokens, not once a token (a 4K
// prompt read DeepSeek-V4.1's 7.9 MB router 4096 times a layer)
constexpr int kGemvT = 8, kGemvK = 128;
static_assert(kGemvK % 32 == 0, "a lane's float4s in the one-token kernel's order");
template <typename TW>
/* DPCT1110: The total declared local variable size in device function gemv_f32_rows_kernel exceeds 128 bytes and may cause high register pressure. Consult with your hardware vendor to find the total register size available and adjust the code, or use smaller sub-group size to avoid high register pressure. */
void gemv_f32_rows_kernel(const TW *__restrict__ W, const float *__restrict__ x,
                          int n, int k, int T, float *__restrict__ y, int ldy) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    pdl_wait();
    pdl_trigger();
    auto &xs = *sycl::ext::oneapi::group_local_memory_for_overwrite<
        sycl::float4[kGemvT][kGemvK]>(
        sycl::ext::oneapi::this_work_item::get_work_group<3>());
    const int row = item_ct1.get_group(2) * (kThreads / 32) +
                    (item_ct1.get_local_id(2) >> 5);
    const int lane = item_ct1.get_local_id(2) & 31,
              t0 = item_ct1.get_group(1) * kGemvT,
              nt = sycl::min(kGemvT, T - t0), k4 = k / 4;
    const TW *w = W + (size_t)sycl::min(row, n - 1) * k;
    float acc[kGemvT];
#pragma unroll
    for (int t = 0; t < kGemvT; ++t) acc[t] = 0.0f;
    for (int c0 = 0; c0 < k4; c0 += kGemvK) {
        const int nc = sycl::min(kGemvK, k4 - c0);
        /* DPCT1118: SYCL group functions and algorithms must be encountered in converged control flow. You may need to adjust the code. */
        item_ct1.barrier(sycl::access::fence_space::local_space);
        for (int i = (int)item_ct1.get_local_id(2); i < kGemvT * kGemvK;
             i += kThreads) {
            const int t = i / kGemvK, c = i % kGemvK;
            if (t < nt && c < nc) xs[t][c] =
                ((const sycl::float4 *)(x + (size_t)(t0 + t) * k))[c0 + c];
        }
        /* DPCT1118: SYCL group functions and algorithms must be encountered in converged control flow. You may need to adjust the code. */
        item_ct1.barrier(sycl::access::fence_space::local_space);
        for (int c = lane; c < nc; c += 32) {
            const sycl::float4 a = gate_ld(w, c0 + c);
#pragma unroll
            for (int t = 0; t < kGemvT; ++t) {
                const sycl::float4 b = xs[t][c];
                acc[t] = sycl::fma((float)(a.x()), (float)(b.x()), acc[t]);
                acc[t] = sycl::fma((float)(a.y()), (float)(b.y()), acc[t]);
                acc[t] = sycl::fma((float)(a.z()), (float)(b.z()), acc[t]);
                acc[t] = sycl::fma((float)(a.w()), (float)(b.w()), acc[t]);
            }
        }
    }
    if (row >= n) return;
#pragma unroll
    for (int t = 0; t < kGemvT; ++t)
        if (t < nt) {
            const float s = warp_sum(acc[t]);
            if (lane == 0) y[(size_t) (t0 + t) * ldy + row] = s;
        }
}

// Auto generated SYCL kernel wrapper used to migration kernel function pointer.
template <typename TW>
void gemv_f32_rows_kernel_wrapper(const TW *__restrict W,
                                  const float *__restrict x, int n, int k,
                                  int T, float *__restrict y, int ldy) {
    sycl::queue queue = *dpct::kernel_launcher::_que;
    unsigned int localMemSize = dpct::kernel_launcher::_local_mem_size;
    sycl::nd_range<3> nr = dpct::kernel_launcher::_nr;

    auto exp_props = sycl::ext::oneapi::experimental::properties{
        sycl::ext::oneapi::experimental::use_root_sync};

    queue.parallel_for<dpct_kernel_name<class gemv_f32_rows_kernel_, TW>>(
        nr, exp_props,
        [=](sycl::nd_item<3> item_ct1) [[sycl::reqd_sub_group_size(32)]] {
            gemv_f32_rows_kernel<TW>(W, x, n, k, T, y, ldy);
        });
}

// (DS4_ROUTE_FUSE=2, a decode window: T 2 .. kWin) two gemv_f32_rows_kernel launches in one grid - its first
// cdiv(n0, 8) blocks are W0's rows into y0, the rest W1's into y1, each block gemv_f32_rows_kernel's code for its
// kGemvT tokens (blockIdx.y) - so each (token, row) the rows kernel's bits, the one-token kernel's.  The old kernel
// stays as it is: route_fuse_check (ds4_model.cu) compares the two
template <typename TW>
/* DPCT1110: The total declared local variable size in device function gemv_f32_pair_rows_kernel exceeds 128 bytes and may cause high register pressure. Consult with your hardware vendor to find the total register size available and adjust the code, or use smaller sub-group size to avoid high register pressure. */
void gemv_f32_pair_rows_kernel(const TW *__restrict__ W0, int n0,
                               float *__restrict__ y0,
                               const TW *__restrict__ W1, int n1,
                               float *__restrict__ y1,
                               const float *__restrict__ x, int k, int T,
                               int ldy) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
auto &xs = *sycl::ext::oneapi::group_local_memory_for_overwrite<
    sycl::float4[kGemvT][kGemvK]>(
    sycl::ext::oneapi::this_work_item::get_work_group<3>());
    const int b0 = (n0 + kThreads / 32 - 1) / (kThreads / 32);
    const bool second = (int)item_ct1.get_group(2) >= b0;
    const TW* W = second ? W1 : W0;
    const int n = second ? n1 : n0;
    float* y = second ? y1 : y0;
    const int row =
        ((int)item_ct1.get_group(2) - (second ? b0 : 0)) * (kThreads / 32) +
        (item_ct1.get_local_id(2) >> 5);
    const int lane = item_ct1.get_local_id(2) & 31,
              t0 = item_ct1.get_group(1) * kGemvT,
              nt = sycl::min(kGemvT, T - t0), k4 = k / 4;
    const TW *w = W + (size_t)sycl::min(row, n - 1) * k;
    float acc[kGemvT];
#pragma unroll
    for (int t = 0; t < kGemvT; ++t) acc[t] = 0.0f;
    for (int c0 = 0; c0 < k4; c0 += kGemvK) {
        const int nc = sycl::min(kGemvK, k4 - c0);
        /* DPCT1118: SYCL group functions and algorithms must be encountered in converged control flow. You may need to adjust the code. */
        item_ct1.barrier(sycl::access::fence_space::local_space);
        for (int i = (int)item_ct1.get_local_id(2); i < kGemvT * kGemvK;
             i += kThreads) {
            const int t = i / kGemvK, c = i % kGemvK;
            if (t < nt && c < nc) xs[t][c] =
                ((const sycl::float4 *)(x + (size_t)(t0 + t) * k))[c0 + c];
        }
        /* DPCT1118: SYCL group functions and algorithms must be encountered in converged control flow. You may need to adjust the code. */
        item_ct1.barrier(sycl::access::fence_space::local_space);
        for (int c = lane; c < nc; c += 32) {
            const sycl::float4 a = gate_ld(w, c0 + c);
#pragma unroll
            for (int t = 0; t < kGemvT; ++t) {
                const sycl::float4 b = xs[t][c];
                acc[t] = sycl::fma((float)(a.x()), (float)(b.x()), acc[t]);
                acc[t] = sycl::fma((float)(a.y()), (float)(b.y()), acc[t]);
                acc[t] = sycl::fma((float)(a.z()), (float)(b.z()), acc[t]);
                acc[t] = sycl::fma((float)(a.w()), (float)(b.w()), acc[t]);
            }
        }
    }
    if (row >= n) return;
#pragma unroll
    for (int t = 0; t < kGemvT; ++t)
        if (t < nt) {
            const float s = warp_sum(acc[t]);
            if (lane == 0) y[(size_t) (t0 + t) * ldy + row] = s;
        }
}

// Auto generated SYCL kernel wrapper used to migration kernel function pointer.
template <typename TW>
void gemv_f32_pair_rows_kernel_wrapper(const TW *__restrict W0, int n0,
                                       float *__restrict y0,
                                       const TW *__restrict W1, int n1,
                                       float *__restrict y1,
                                       const float *__restrict x, int k, int T,
                                       int ldy) {
    sycl::queue queue = *dpct::kernel_launcher::_que;
    unsigned int localMemSize = dpct::kernel_launcher::_local_mem_size;
    sycl::nd_range<3> nr = dpct::kernel_launcher::_nr;

    auto exp_props = sycl::ext::oneapi::experimental::properties{
        sycl::ext::oneapi::experimental::use_root_sync};

    queue.parallel_for<dpct_kernel_name<class gemv_f32_pair_rows_kernel_, TW>>(
        nr, exp_props,
        [=](sycl::nd_item<3> item_ct1) [[sycl::reqd_sub_group_size(32)]] {
            gemv_f32_pair_rows_kernel<TW>(W0, n0, y0, W1, n1, y1, x, k, T, ldy);
        });
}

// ---------------------------------------------------------------- the router
void route_kernel(const float* __restrict__ logits, const float* __restrict__ bias,
                                                    int n, int k, float route_scale, int* idx, float* w,
                                                    const float* __restrict__ bias_vl, const VlBits vl) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    pdl_wait();
    pdl_trigger();
    auto &sc =
        *sycl::ext::oneapi::group_local_memory_for_overwrite<float[1024]>(
            sycl::ext::oneapi::this_work_item::get_work_group<3>());
    auto &bs =
        *sycl::ext::oneapi::group_local_memory_for_overwrite<float[1024]>(
            sycl::ext::oneapi::this_work_item::get_work_group<3>());
    auto &bv = *sycl::ext::oneapi::group_local_memory_for_overwrite<float[32]>(
        sycl::ext::oneapi::this_work_item::get_work_group<3>());
    auto &bi = *sycl::ext::oneapi::group_local_memory_for_overwrite<int[32]>(
        sycl::ext::oneapi::this_work_item::get_work_group<3>());
    auto &pick = *sycl::ext::oneapi::group_local_memory_for_overwrite<int[16]>(
        sycl::ext::oneapi::this_work_item::get_work_group<3>());
    const int t = item_ct1.get_group(2);
    logits += (size_t) t * 1024;
    if (bias_vl != nullptr && ((vl.w[t >> 5] >> (t & 31)) & 1u)) bias = bias_vl;
    for (int i = item_ct1.get_local_id(2); i < n;
         i += item_ct1.get_local_range(2)) {
        const float l = logits[i];
        const float sp = l > 20.0f ? l : sycl::log1p(sycl::native::exp(l));
        sc[i] = sycl::sqrt((float)sp);
        bs[i] = sc[i] + bias[i];
    }
    /* DPCT1065: Consider replacing sycl::nd_item::barrier() with sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better performance if there is no access to global memory. */
    item_ct1.barrier();
    const int lane = item_ct1.get_local_id(2) & 31,
              wp = item_ct1.get_local_id(2) >> 5;
    unsigned nf = 0u;   // (thread 0's: the picks that found no finite score)
    for (int r = 0; r < k; ++r) {
        float best = -FLT_MAX;
        int bix = 0x7fffffff;
#pragma unroll
        for (int i = item_ct1.get_local_id(2); i < n;
             i += item_ct1.get_local_range(2))
            if (bs[i] > best || (bs[i] == best && i < bix)) best = bs[i], bix = i;
        for (int o = 16; o > 0; o >>= 1) {
            /* DPCT1108: '__shfl_xor_sync' was migrated with the experimental feature masked sub_group function which may not be supported by all compilers or runtimes. You may need to adjust the code. */
            const float ov = dpct::experimental::permute_sub_group_by_xor(
                0xffffffffu, sycl::ext::oneapi::this_work_item::get_sub_group(),
                best, o);
            /* DPCT1108: '__shfl_xor_sync' was migrated with the experimental feature masked sub_group function which may not be supported by all compilers or runtimes. You may need to adjust the code. */
            const int oi = dpct::experimental::permute_sub_group_by_xor(
                0xffffffffu, sycl::ext::oneapi::this_work_item::get_sub_group(),
                bix, o);
            if (ov > best || (ov == best && oi < bix)) best = ov, bix = oi;
        }
        if (lane == 0) bv[wp] = best, bi[wp] = bix;
        /* DPCT1118: SYCL group functions and algorithms must be encountered in converged control flow. You may need to adjust the code. */
        /* DPCT1065: Consider replacing sycl::nd_item::barrier() with sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better performance if there is no access to global memory. */
        item_ct1.barrier();
        if (item_ct1.get_local_id(2) == 0) {
            float b = -FLT_MAX;
            int ix = 0x7fffffff;
#pragma unroll
            for (int q = 0; q < (int)(item_ct1.get_local_range(2) >> 5); ++q)
                if (bv[q] > b || (bv[q] == b && bi[q] < ix)) b = bv[q], ix = bi[q];
            if (ix >= n) ix = 0, nf |= 1u << r;   // (no finite score left in the row: a pick in bounds, no weight)
            pick[r] = ix;
            bs[ix] = -FLT_MAX;
        }
        /* DPCT1118: SYCL group functions and algorithms must be encountered in converged control flow. You may need to adjust the code. */
        /* DPCT1065: Consider replacing sycl::nd_item::barrier() with sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better performance if there is no access to global memory. */
        item_ct1.barrier();
    }
    if (item_ct1.get_local_id(2) == 0) {
        float s = 0.0f;
#pragma unroll
        for (int r = 0; r < k; ++r) s += ((nf >> r) & 1u) ? 0.0f : sc[pick[r]];
#pragma unroll
        for (int r = 0; r < k; ++r) {
            idx[(size_t) t * kPicks + r] = pick[r];
            w[(size_t) t * kPicks + r] = ((nf >> r) & 1u) ? 0.0f : sc[pick[r]] / (s + 1e-20f) * route_scale;
        }
    }
}

// Auto generated SYCL kernel wrapper used to migration kernel function pointer.
void route_kernel_wrapper(const float *__restrict logits,
                          const float *__restrict bias, int n, int k,
                          float route_scale, int *idx, float *w,
                          const float *__restrict bias_vl, const VlBits vl) {
    sycl::queue queue = *dpct::kernel_launcher::_que;
    unsigned int localMemSize = dpct::kernel_launcher::_local_mem_size;
    sycl::nd_range<3> nr = dpct::kernel_launcher::_nr;

    auto exp_props = sycl::ext::oneapi::experimental::properties{
        sycl::ext::oneapi::experimental::use_root_sync};

    queue.parallel_for<dpct_kernel_name<class route_kernel_>>(
        nr, exp_props,
        [=](sycl::nd_item<3> item_ct1) [[sycl::reqd_sub_group_size(32)]] {
            route_kernel(logits, bias, n, k, route_scale, idx, w, bias_vl, vl);
        });
}

void swiglu_kernel(const float* __restrict__ g, const float* __restrict__ u, int n, float lim,
                              float* __restrict__ h) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    pdl_wait();
    pdl_trigger();
    const int i = item_ct1.get_group(2) * item_ct1.get_local_range(2) +
                  item_ct1.get_local_id(2);
    if (i >= n) return;
    float gv = g[i], uv = u[i];
    if (lim > 0.0f) {
        gv = sycl::fmin(gv, lim);
        uv = sycl::fmin(sycl::fmax(uv, -lim), lim);
    }
    h[i] = gv / (1.0f + sycl::native::exp(-gv)) * uv;
}

// Auto generated SYCL kernel wrapper used to migration kernel function pointer.
void swiglu_kernel_wrapper(const float *__restrict g, const float *__restrict u,
                           int n, float lim, float *__restrict h) {
    sycl::queue queue = *dpct::kernel_launcher::_que;
    unsigned int localMemSize = dpct::kernel_launcher::_local_mem_size;
    sycl::nd_range<3> nr = dpct::kernel_launcher::_nr;

    auto exp_props = sycl::ext::oneapi::experimental::properties{
        sycl::ext::oneapi::experimental::use_root_sync};

    queue.parallel_for<dpct_kernel_name<class swiglu_kernel_>>(
        nr, exp_props, [=](sycl::nd_item<3> item_ct1) {
            swiglu_kernel(g, u, n, lim, h);
        });
}

// (DS4_DECODE_TRIM 1) swiglu_kernel's value, then q8_quant_block's ops on it: a warp's lanes are a 32-block of the flat
// array (blocks of kThreads from 0, n % 32 == 0: a warp all in or all past n).  The old kernel stays as it is:
// decode_trim_check (ds4_model.cu) compares the two
void swiglu_q8_kernel(const float* __restrict__ g, const float* __restrict__ u, int n, float lim,
                                 float* __restrict__ h, int8_t* __restrict__ q, float* __restrict__ qd) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    const int i = item_ct1.get_group(2) * item_ct1.get_local_range(2) +
                  item_ct1.get_local_id(2);
    if (i >= n) return;
    float gv = g[i], uv = u[i];
    if (lim > 0.0f) {
        gv = sycl::fmin(gv, lim);
        uv = sycl::fmin(sycl::fmax(uv, -lim), lim);
    }
    const float v = gv / (1.0f + sycl::native::exp(-gv)) * uv;
    h[i] = v;
    float am = sycl::fabs(v);
#pragma unroll
    /* DPCT1108: '__shfl_xor_sync' was migrated with the experimental feature masked sub_group function which may not be supported by all compilers or runtimes. You may need to adjust the code. */
    for (int o = 16; o > 0; o >>= 1) am = sycl::fmax(
        am, dpct::experimental::permute_sub_group_by_xor(
                0xffffffffu, sycl::ext::oneapi::this_work_item::get_sub_group(),
                am, o));
    const float sc = am / 127.0f;
    q[i] = (int8_t)(am > 0.0f ? sycl::vec<float, 1>{(v / sc)}
                                    .convert<int, sycl::rounding_mode::rte>()[0]
                              : 0);
    if ((item_ct1.get_local_id(2) & 31) == 0) qd[i / 32] = sc;
}

// Auto generated SYCL kernel wrapper used to migration kernel function pointer.
void swiglu_q8_kernel_wrapper(const float *__restrict g,
                              const float *__restrict u, int n, float lim,
                              float *__restrict h, int8_t *__restrict q,
                              float *__restrict qd) {
    sycl::queue queue = *dpct::kernel_launcher::_que;
    unsigned int localMemSize = dpct::kernel_launcher::_local_mem_size;
    sycl::nd_range<3> nr = dpct::kernel_launcher::_nr;

    auto exp_props = sycl::ext::oneapi::experimental::properties{
        sycl::ext::oneapi::experimental::use_root_sync};

    queue.parallel_for<dpct_kernel_name<class swiglu_q8_kernel_>>(
        nr, exp_props,
        [=](sycl::nd_item<3> item_ct1) [[sycl::reqd_sub_group_size(32)]] {
            swiglu_q8_kernel(g, u, n, lim, h, q, qd);
        });
}

// (DS4_DECODE_TRIM 4) region blockIdx.y's 4-byte words, the grid's x blocks striding over them
void copy_regions_kernel(const CopyRegions r) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    const int k = item_ct1.get_group(1);
    uint32_t* d = (uint32_t*) r.dst[k];
    const uint32_t* sr = (const uint32_t*) r.src[k];
    const size_t n = r.bytes[k] / 4;
#pragma unroll
    for (size_t i =
             (size_t)item_ct1.get_group(2) * item_ct1.get_local_range(2) +
             item_ct1.get_local_id(2);
         i < n;
         i += (size_t)item_ct1.get_group_range(2) * item_ct1.get_local_range(2))
        d[i] = sr[i];
}

// Auto generated SYCL kernel wrapper used to migration kernel function pointer.
void copy_regions_kernel_wrapper(const CopyRegions r) {
    sycl::queue queue = *dpct::kernel_launcher::_que;
    unsigned int localMemSize = dpct::kernel_launcher::_local_mem_size;
    sycl::nd_range<3> nr = dpct::kernel_launcher::_nr;

    auto exp_props = sycl::ext::oneapi::experimental::properties{
        sycl::ext::oneapi::experimental::use_root_sync};

    queue.parallel_for<dpct_kernel_name<class copy_regions_kernel_>>(
        nr, exp_props, [=](sycl::nd_item<3> item_ct1) {
            copy_regions_kernel(r);
        });
}

// ---------------------------------------------------------------- the compressor (ratio > 1), a window in order
void compress_kernel(const float* __restrict__ kv, const float* __restrict__ score,
                                                       float* kv_state, float* score_state, int ratio, int p0, int T,
                                                       int d, const float* __restrict__ w, float eps,
                                                       float* __restrict__ latent) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    pdl_wait();
    pdl_trigger();
    int g = 0;
    for (int t = 0; t < T; ++t) {
        const int slot = (p0 + t) % ratio;
        const bool pool = (p0 + t + 1) % ratio == 0;
#pragma unroll
        for (int e = item_ct1.get_local_id(2); e < d;
             e += item_ct1.get_local_range(2)) {
            kv_state[(size_t) slot * d + e] = kv[(size_t) t * d + e];
            score_state[(size_t) slot * d + e] = score[(size_t) t * d + e];
        }
        /* DPCT1118: SYCL group functions and algorithms must be encountered in converged control flow. You may need to adjust the code. */
        /* DPCT1065: Consider replacing sycl::nd_item::barrier() with sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better performance if there is no access to global memory. */
        item_ct1.barrier();
        if (!pool) continue;
        // (kv * softmax(score, over the slots)).sum: each slot's probability first, then the sum, as torch does
        float val[2] = {0.0f, 0.0f};   // d <= 2 * blockDim
        float ss = 0.0f;
        int n = 0;
        for (int e = item_ct1.get_local_id(2); e < d;
             e += item_ct1.get_local_range(2), ++n) {
            float m = -FLT_MAX;
#pragma unroll
            for (int s = 0; s < ratio; ++s)
                m = sycl::fmax(m, score_state[(size_t)s * d + e]);
            float den = 0.0f;
#pragma unroll
            for (int s = 0; s < ratio; ++s) den +=
                sycl::native::exp(score_state[(size_t)s * d + e] - m);
            float acc = 0.0f;
#pragma unroll
            for (int s = 0; s < ratio; ++s)
                acc += kv_state[(size_t)s * d + e] *
                       (sycl::native::exp(score_state[(size_t)s * d + e] - m) /
                        den);
            val[n] = acc;
            ss += acc * acc;
        }
        const float inv = sycl::rsqrt(block_sum(ss) / (float)d + eps);
        n = 0;
#pragma unroll
        for (int e = item_ct1.get_local_id(2); e < d;
             e += item_ct1.get_local_range(2), ++n)
            latent[(size_t)g * d + e] = val[n] * inv * w[e];
        ++g;
        /* DPCT1118: SYCL group functions and algorithms must be encountered in converged control flow. You may need to adjust the code. */
        /* DPCT1065: Consider replacing sycl::nd_item::barrier() with sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better performance if there is no access to global memory. */
        item_ct1.barrier();
    }
}

// Auto generated SYCL kernel wrapper used to migration kernel function pointer.
void compress_kernel_wrapper(const float *__restrict kv,
                             const float *__restrict score, float *kv_state,
                             float *score_state, int ratio, int p0, int T,
                             int d, const float *__restrict w, float eps,
                             float *__restrict latent) {
    sycl::queue queue = *dpct::kernel_launcher::_que;
    unsigned int localMemSize = dpct::kernel_launcher::_local_mem_size;
    sycl::nd_range<3> nr = dpct::kernel_launcher::_nr;

    auto exp_props = sycl::ext::oneapi::experimental::properties{
        sycl::ext::oneapi::experimental::use_root_sync};

    queue.parallel_for<dpct_kernel_name<class compress_kernel_>>(
        nr, exp_props,
        [=](sycl::nd_item<3> item_ct1) [[sycl::reqd_sub_group_size(32)]] {
            compress_kernel(kv, score, kv_state, score_state, ratio, p0, T, d,
                            w, eps, latent);
        });
}

// ---------------------------------------------------------------- per-query sizes
__dpct_inline__ void rows_at(const Rows &r, int t, int &n, int &k) {
    if (r.gen == 0) {
        n = r.n[t];
        k = r.k[t];
        return;
    }
    const int nn = (int) ((r.p0 + t + 1) / r.R);
    const int cb = sycl::min(r.ccap, (nn + r.blk - 1) / r.blk);
    switch (r.gen) {
    case 1: n = nn, k = sycl::min(r.kcap, nn); break;
    case 2: n = nn, k = cb; break;
    case 3: n = cb * r.blk, k = sycl::min(r.kcap, nn); break;
    default: n = (nn + r.blk - 1) / r.blk, k = r.kcap; break;
    }
}

// ---------------------------------------------------------------- the indexer
// the same scores on the tensor cores (packed FP4 keys, hd 128, at most 32 heads), in integers: a key's 32 values are
// E2M1 codes times a power of two, and so are a query head's (quant 3) - twice each code an integer of at most 12, so a
// 32-value block's dot is an exact integer (mma.sync m16n8k32, int8 in, int32 out) times the two powers of two; the
// four blocks' sums in FP32 (index_score_kernel's FP32 sum of 128 products rounds more than this).  A tile of 128 key
// slots at a time, QT queries' 32 heads each (the shared rows: 1-6 queries a block; with candidates 1, each query its
// own rows), relu and the head weights' sum by lanes; a block loops over tiles (the queries converted once)
// RDNA 3 (gfx11, wave32): the same integers through v_wmma_i32_16x16x16_iu8, a block's 32 values two WMMAs; the heads
// are A (lane m and m + 16 head m's 16 values), the keys B (lane n and n + 16 key n's), so D's element i is head
// 2i + lane / 16 of key lane % 16 - a warp 16 keys, a lane's 8 heads summed in place and the other 8 a shuffle away.
// The powers of two as floats (sq: the query blocks', in D's head order; ek: the keys' - ue8m0_val's, a scale byte 0
// a zero block), their product exact.
#if defined(MAYA_USE_HIP) && (defined(__GFX11__) || defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || \
                                defined(__gfx1103__) || defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1152__) || \
                                defined(__GFX12__) || defined(__gfx1200__) || defined(__gfx1201__))   // (gfx12: RDNA 4 - its iu8 WMMA is a _gfx12 intrinsic with another lane layout; local trial)
#define DS4_INDEX_WMMA 1
typedef int ds4_i4 __attribute__((ext_vector_type(4)));
typedef int ds4_i8 __attribute__((ext_vector_type(8)));
typedef int ds4_i2 __attribute__((ext_vector_type(2)));   // (gfx12: a lane holds 8 values = 2 dwords of its row)
#endif
template <int QT>
/* DPCT1110: The total declared local variable size in device function index_score_tc_kernel exceeds 128 bytes and may cause high register pressure. Consult with your hardware vendor to find the total register size available and adjust the code, or use smaller sub-group size to avoid high register pressure. */
void index_score_tc_kernel(const float *__restrict__ q,
                           const float *__restrict__ w,
                           const uint8_t *__restrict__ kp, int heads, int n,
                           int T, const int *__restrict__ cand, int cand_stride,
                           int blk, Rows lim, float *__restrict__ out,
                           long long out_stride, int ntiles,
                           uint8_t *dpct_local) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    pdl_wait();
    pdl_trigger();
#if (!defined(MAYA_USE_HIP) &&                                                 \
     (!defined(DPCT_COMPATIBILITY_TEMP) || DPCT_COMPATIBILITY_TEMP >= 800)) || \
    defined(DS4_INDEX_WMMA) // (int8 MMAs)
    constexpr int HD = 128, KT = 128, LD = HD + 16, NQ = QT * 32, NB = HD / 32;
    constexpr size_t RB = kv_row_bytes(kKvFp4p, HD);   // (a packed key row: its codes, its scales, padded to 16)
    auto tc_smem = (int8_t *)
        dpct_local; // Ks [KT][LD], Qs [NQ][LD] (int8), ek [KT][NB], eq [NQ][NB]
    int8_t* Ks = tc_smem;
    int8_t* Qs = Ks + KT * LD;
    int* ek = (int*) (Qs + NQ * LD);
    int* eq = ek + KT * NB;
    auto &ws = *sycl::ext::oneapi::group_local_memory_for_overwrite<float[NQ]>(
        sycl::ext::oneapi::this_work_item::get_work_group<3>());
    auto &ln_s = *sycl::ext::oneapi::group_local_memory_for_overwrite<int[QT]>(
        sycl::ext::oneapi::this_work_item::get_work_group<3>());
    auto &lk_s = *sycl::ext::oneapi::group_local_memory_for_overwrite<int[QT]>(
        sycl::ext::oneapi::this_work_item::get_work_group<3>());
    const int t0 = item_ct1.get_group(1) * QT;
    const int warp = item_ct1.get_local_id(2) >> 5,
              lane = item_ct1.get_local_id(2) & 31, g = lane >> 2,
              tg = lane & 3;
    // the queries to integers: a warp 4 heads of a query at a time, a lane 4 values of each (its loads all at once),
    // a block's 32 values on 8 lanes (their largest by shuffles: a = m 2^e, m in [0.5, 1) - the block's values times
    // 2^(4 - e) are integers of at most 12)
    for (int r0 = warp * 4; r0 < NQ;
         r0 += (item_ct1.get_local_range(2) >> 5) * 4) {
        sycl::float4 v[4];
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            const int r = r0 + u, t = t0 + r / 32, h = r % 32;
            v[u] =
                t < T && h < heads
                    ? *(const sycl::float4 *)(q + ((size_t)t * heads + h) * HD +
                                              lane * 4)
                    : sycl::float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            float a = sycl::fmax(
                sycl::fmax(sycl::fabs(v[u].x()), sycl::fabs(v[u].y())),
                sycl::fmax(sycl::fabs(v[u].z()), sycl::fabs(v[u].w())));
            /* DPCT1108: '__shfl_xor_sync' was migrated with the experimental feature masked sub_group function which may not be supported by all compilers or runtimes. You may need to adjust the code. */
#pragma unroll
            for (int o = 4; o > 0; o >>= 1) a = sycl::fmax(
                a,
                dpct::experimental::permute_sub_group_by_xor(
                    0xffffffffu,
                    sycl::ext::oneapi::this_work_item::get_sub_group(), a, o));
            // (a = m 2^e, m in [0.5, 1): e from its exponent bits; 0 for none - and its powers of two exactly)
            const int e =
                a > 0.0f
                    ? (int)((sycl::bit_cast<unsigned int>(a) >> 23) & 0xffu) -
                          126
                    : 0;
            const float sc = sycl::bit_cast<float>((127 + 4 - e) << 23);
            const uint32_t
                b0 = (uint8_t)(int8_t)sycl::vec<float, 1>{(v[u].x() * sc)}
                         .convert<int, sycl::rounding_mode::rte>()[0],
                b1 = (uint8_t)(int8_t)sycl::vec<float, 1>{(v[u].y() * sc)}
                         .convert<int, sycl::rounding_mode::rte>()[0],
                b2 = (uint8_t)(int8_t)sycl::vec<float, 1>{(v[u].z() * sc)}
                         .convert<int, sycl::rounding_mode::rte>()[0],
                b3 = (uint8_t)(int8_t)sycl::vec<float, 1>{(v[u].w() * sc)}
                         .convert<int, sycl::rounding_mode::rte>()[0];
            *(uint32_t*) (Qs + (r0 + u) * LD + lane * 4) = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
#if defined(DS4_INDEX_WMMA)   // (2^(e - 4): gfx11 at [..][tile][head % 2][head % 16 / 2] = D's order; gfx12's D element i is head 8 * hi + i - plain head order)
            const int r = r0 + u;
            if ((lane & 7) == 0)
#if defined(__GFX12__)
                ((float*) eq)[lane / 8 * NQ + (r & ~15) + (r & 15)] = ldexpf(1.0f, e - 4);
#else
                ((float*) eq)[lane / 8 * NQ + (r & ~15) + (r & 1) * 8 + (r & 15) / 2] = ldexpf(1.0f, e - 4);
#endif
#else
            if ((lane & 7) == 0) eq[(r0 + u) * NB + lane / 8] = e - 4;
#endif
        }
    }
    for (int i = item_ct1.get_local_id(2); i < NQ;
         i += item_ct1.get_local_range(2)) {
        const int t = t0 + i / 32, h = i % 32;
        ws[i] = t < T && h < heads ? w[(size_t) t * 64 + h] : 0.0f;
    }
    if ((int)item_ct1.get_local_id(2) < QT) {
        int a = 0, b = 0;
        if (t0 + (int)item_ct1.get_local_id(2) < T)
            rows_at(lim, t0 + (int)item_ct1.get_local_id(2), a, b);
        ln_s[item_ct1.get_local_id(2)] = a, lk_s[item_ct1.get_local_id(2)] = b;
    }
    item_ct1.barrier(sycl::access::fence_space::local_space);
    const int* cd = cand != nullptr ? cand + (size_t) t0 * cand_stride : nullptr;   // (QT 1 with candidates)
    // slot i's key position for query tq, or -1 (none: -inf)
    auto pos_of = [&](int i, int tq) -> int {
        if (i >= n) return -1;
        int p = i;
        if (cd != nullptr) {
            if (i >= lk_s[tq] * blk) return -1;
            p = cd[i / blk] * blk + i % blk;
        }
        return p < ln_s[tq] ? p : -1;
    };
    // a tile's rows: a thread 8 words of 8 codes (and their blocks' scale bytes) - fetched a tile ahead, into registers
    // while the tile before computes, then made integers in Ks (twice the E2M1 values: 0 1 2 3 4 6 8 12, signed)
    constexpr int NW = KT * (HD / 8) / 256;
    uint32_t rw[NW], sb[NW];
    auto fetch = [&](int tile) {
#pragma unroll
        for (int u = 0; u < NW; ++u) {
            const int x = sycl::ext::oneapi::this_work_item::get_nd_item<3>()
                              .get_local_id(2) +
                          u * 256,
                      j = x / (HD / 8), c = (x % (HD / 8)) * 8,
                      i = tile * KT + j;
            const int p = cd != nullptr ? pos_of(i, 0) : i < n ? i : -1;   // (shared rows: every slot below n)
            if (p >= 0) {
                const uint8_t* kr = kp + (size_t) p * RB;
                rw[u] = *(const uint32_t*) (kr + c / 2);
                sb[u] = (c & 31) == 0 ? kr[HD / 2 + c / 32] : 0u;
            } else
                rw[u] = 0u, sb[u] = 128u;   // (no row: zeros, its blocks' scale 2^0)
        }
    };
    auto stage = [&]() {
#pragma unroll
        for (int u = 0; u < NW; ++u) {
            const int x = sycl::ext::oneapi::this_work_item::get_nd_item<3>()
                              .get_local_id(2) +
                          u * 256,
                      j = x / (HD / 8), c = (x % (HD / 8)) * 8;
            uint32_t lo = 0u, hi = 0u;
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const uint32_t cc = (rw[u] >> (4 * e)) & 15u;
                const uint32_t v = (uint32_t) (0x0C08060403020100ull >> (8 * (cc & 7u))) & 0xffu;
                const uint32_t byte = (cc & 8u ? 0u - v : v) & 0xffu;
                if (e < 4) lo |= byte << (8 * e);
                else hi |= byte << (8 * (e - 4));
            }
            *(sycl::uint2 *)(Ks + j * LD + c) = sycl::uint2(lo, hi);
#if defined(DS4_INDEX_WMMA)   // (2^(sb - 128): ue8m0_val(sb) / 2 - 0 for a byte 0, subnormal for 1)
            if ((c & 31) == 0) ek[j * NB + c / 32] = __float_as_int(sb[u] != 0u ? ldexpf(1.0f, (int) sb[u] - 128) : 0.0f);
#else
            if ((c & 31) == 0) ek[j * NB + c / 32] = (int) sb[u] - 128;
#endif
        }
    };
    if (item_ct1.get_group(2) < ntiles) fetch(item_ct1.get_group(2));
    for (int tile = item_ct1.get_group(2); tile < ntiles;
         tile += item_ct1.get_group_range(2)) {
        const int i0 = tile * KT;
        stage();
        /* DPCT1118: SYCL group functions and algorithms must be encountered in converged control flow. You may need to adjust the code. */
        /* DPCT1065: Consider replacing sycl::nd_item::barrier() with sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better performance if there is no access to global memory. */
        item_ct1.barrier();
        if (tile + (int)item_ct1.get_group_range(2) < ntiles)
            fetch(tile + item_ct1.get_group_range(
                             2)); // (in flight beside the MMAs below)
#if defined(DS4_INDEX_WMMA)
#if defined(__GFX12__)
        // RDNA 4 (gfx12, wave32): the same integers through the _gfx12 iu8 WMMA, but a lane holds only 8 values of its
        // row (no duplication): lane m head m's values [8 * hi .. +8) of each 16-value half, and D's element i is
        // head 8 * hi + i (key lane % 16) - the head order plain, the products the same (sparse_attn_wmma's layout).
        const int kc = warp * 16 + (lane & 15), hi = lane >> 4;
        (void) g, (void) tg;
        float acc[QT * 2][8];
#pragma unroll
        for (int ht = 0; ht < QT * 2; ++ht)
#pragma unroll
            for (int i = 0; i < 8; ++i) acc[ht][i] = 0.0f;
#pragma unroll
        for (int b = 0; b < NB; ++b) {
            const int8_t* kr = Ks + kc * LD + b * 32;
            const uint2 kk0 = *(const uint2*) (kr + 8 * hi), kk1 = *(const uint2*) (kr + 16 + 8 * hi);
            const ds4_i2 bk0 = {(int) kk0.x, (int) kk0.y}, bk1 = {(int) kk1.x, (int) kk1.y};
            const float sk = __int_as_float(ek[kc * NB + b]);
            const float* sq = (const float*) eq + b * NQ + 8 * hi;
#pragma unroll
            for (int ht = 0; ht < QT * 2; ++ht) {
                const int8_t* qr = Qs + (ht * 16 + (lane & 15)) * LD + b * 32;
                const uint2 q0 = *(const uint2*) (qr + 8 * hi), q1 = *(const uint2*) (qr + 16 + 8 * hi);
                const ds4_i2 a0 = {(int) q0.x, (int) q0.y}, a1 = {(int) q1.x, (int) q1.y};
                ds4_i8 c = {0, 0, 0, 0, 0, 0, 0, 0};
                c = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a0, true, bk0, c, false);
                c = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a1, true, bk1, c, false);
                const float4 s0 = *(const float4*) (sq + ht * 16), s1 = *(const float4*) (sq + ht * 16 + 4);
                const float sv[8] = {s0.x, s0.y, s0.z, s0.w, s1.x, s1.y, s1.z, s1.w};
#pragma unroll
                for (int i = 0; i < 8; ++i) acc[ht][i] = fmaf((float) c[i] * sv[i], sk, acc[ht][i]);   // (c sv exact)
            }
        }
        // relu, the head weights: acc[tile][i] is head tile * 16 + 8 * hi + i here; a lane's 8 heads of each tile,
        // then the other half-warp's 8 (lane ^ 16)
#pragma unroll
        for (int tq = 0; tq < QT; ++tq) {
            float s = 0.0f;
#pragma unroll
            for (int u = 0; u < 2; ++u)
#pragma unroll
                for (int i = 0; i < 8; ++i) s += fmaxf(acc[tq * 2 + u][i], 0.0f) * ws[tq * 32 + u * 16 + 8 * hi + i];
            s += __shfl_xor_sync(0xffffffffu, s, 16);
            const int t = t0 + tq, ia = i0 + kc;
            if (hi == 0 && t < T && ia < n) out[(long long) t * out_stride + ia] = pos_of(ia, tq) >= 0 ? s : -INFINITY;
        }
#else
        // warp: keys warp*16 .. + 15 (B), lane's key kc; QT x 2 tiles of 16 heads (A); acc[tile][i]: head 2i + hi
        const int kc = warp * 16 + (lane & 15), hi = lane >> 4;
        (void) g, (void) tg;
        float acc[QT * 2][8];
#pragma unroll
        for (int ht = 0; ht < QT * 2; ++ht)
#pragma unroll
            for (int i = 0; i < 8; ++i) acc[ht][i] = 0.0f;
#pragma unroll
        for (int b = 0; b < NB; ++b) {
            const uint4 k0 = *(const uint4*) (Ks + kc * LD + b * 32), k1 = *(const uint4*) (Ks + kc * LD + b * 32 + 16);
            const ds4_i4 bk0 = {(int) k0.x, (int) k0.y, (int) k0.z, (int) k0.w}, bk1 = {(int) k1.x, (int) k1.y, (int) k1.z, (int) k1.w};
            const float sk = __int_as_float(ek[kc * NB + b]);
            const float* sq = (const float*) eq + b * NQ + hi * 8;
#pragma unroll
            for (int ht = 0; ht < QT * 2; ++ht) {
                const int8_t* qr = Qs + (ht * 16 + (lane & 15)) * LD + b * 32;
                const uint4 q0 = *(const uint4*) qr, q1 = *(const uint4*) (qr + 16);
                const ds4_i4 a0 = {(int) q0.x, (int) q0.y, (int) q0.z, (int) q0.w}, a1 = {(int) q1.x, (int) q1.y, (int) q1.z, (int) q1.w};
                ds4_i8 c = {0, 0, 0, 0, 0, 0, 0, 0};
                c = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a0, true, bk0, c, false);
                c = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a1, true, bk1, c, false);
                const float4 s0 = *(const float4*) (sq + ht * 16), s1 = *(const float4*) (sq + ht * 16 + 4);
                const float sv[8] = {s0.x, s0.y, s0.z, s0.w, s1.x, s1.y, s1.z, s1.w};
#pragma unroll
                for (int i = 0; i < 8; ++i) acc[ht][i] = fmaf((float) c[i] * sv[i], sk, acc[ht][i]);   // (c sv exact)
            }
        }
        // relu, the head weights: a lane's 8 heads of each tile, then the other half-warp's 8 (lane ^ 16)
#pragma unroll
        for (int tq = 0; tq < QT; ++tq) {
            float s = 0.0f;
#pragma unroll
            for (int u = 0; u < 2; ++u)
#pragma unroll
                for (int i = 0; i < 8; ++i) s += fmaxf(acc[tq * 2 + u][i], 0.0f) * ws[tq * 32 + u * 16 + 2 * i + hi];
            s += __shfl_xor_sync(0xffffffffu, s, 16);
            const int t = t0 + tq, ia = i0 + kc;
            if (hi == 0 && t < T && ia < n) out[(long long) t * out_stride + ia] = pos_of(ia, tq) >= 0 ? s : -INFINITY;
        }
#endif
#else
        float acc[QT * 4][4];
#pragma unroll
        for (int nt = 0; nt < QT * 4; ++nt) acc[nt][0] = acc[nt][1] = acc[nt][2] = acc[nt][3] = 0.0f;
        const int ra = warp * 16 + g;   // (this thread's rows: ra and ra + 8)
#pragma unroll
        for (int b = 0; b < NB; ++b) {
            const int8_t* kr0 = Ks + ra * LD + b * 32 + tg * 4;
            const uint32_t a0 = *(const uint32_t*) kr0, a1 = *(const uint32_t*) (kr0 + 8 * LD),
                           a2 = *(const uint32_t*) (kr0 + 16), a3 = *(const uint32_t*) (kr0 + 8 * LD + 16);
            const int ea = ek[ra * NB + b], eb = ek[(ra + 8) * NB + b];
#pragma unroll
            for (int nt = 0; nt < QT * 4; ++nt) {
                const int col = nt * 8 + tg * 2;
                const int8_t* qr = Qs + (nt * 8 + g) * LD + b * 32 + tg * 4;
                const uint32_t b0 = *(const uint32_t*) qr, b1 = *(const uint32_t*) (qr + 16);
                int c0 = 0, c1 = 0, c2 = 0, c3 = 0;
#if defined(__SYCL_DEVICE_ONLY__) && defined(__NVPTX__)
                asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                             "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                             "{%0,%1,%2,%3};\n"
                             : "+r"(c0), "+r"(c1), "+r"(c2), "+r"(c3)
                             : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0),
                               "r"(b1));
#else
                {
                    volatile void *d_mat_frag_ct1[4] = {&c0, &c1, &c2, &c3};
                    sycl::vec<uint32_t, 4> a_mat_frag_ct1(a0, a1, a2, a3);
                    sycl::vec<uint32_t, 2> b_mat_frag_ct1(b0, b1);
                    sycl::vec<int32_t, 4> c_mat_frag_ct1(c0, c1, c2, c3);
                    dpct::experimental::matrix::mma<16, 8, 32, int8_t, int32_t>(
                        reinterpret_cast<volatile void **>(d_mat_frag_ct1),
                        &a_mat_frag_ct1, &b_mat_frag_ct1, &c_mat_frag_ct1);
                }
#endif
                const int q0 = eq[col * NB + b], q1 = eq[(col + 1) * NB + b];
                acc[nt][0] +=
                    (float)c0 * sycl::bit_cast<float>((127 + ea + q0) << 23);
                acc[nt][1] +=
                    (float)c1 * sycl::bit_cast<float>((127 + ea + q1) << 23);
                acc[nt][2] +=
                    (float)c2 * sycl::bit_cast<float>((127 + eb + q0) << 23);
                acc[nt][3] +=
                    (float)c3 * sycl::bit_cast<float>((127 + eb + q1) << 23);
            }
        }
        // rows ra (c0, c1) and ra + 8 (c2, c3); columns nt*8 + tg*2 + {0, 1}: query nt / 4, head (nt % 4)*8 + ..
#pragma unroll
        for (int tq = 0; tq < QT; ++tq) {
            float s0 = 0.0f, s1 = 0.0f;
#pragma unroll
            for (int u = 0; u < 4; ++u) {
                const float* wh = ws + tq * 32 + u * 8 + tg * 2;
                const float* av = acc[tq * 4 + u];
                s0 += sycl::fmax(av[0], 0.0f) * wh[0] +
                      sycl::fmax(av[1], 0.0f) * wh[1];
                s1 += sycl::fmax(av[2], 0.0f) * wh[0] +
                      sycl::fmax(av[3], 0.0f) * wh[1];
            }
            /* DPCT1108: '__shfl_xor_sync' was migrated with the experimental feature masked sub_group function which may not be supported by all compilers or runtimes. You may need to adjust the code. */
            s0 += dpct::experimental::permute_sub_group_by_xor(
                0xffffffffu, sycl::ext::oneapi::this_work_item::get_sub_group(),
                s0, 1);
            /* DPCT1108: '__shfl_xor_sync' was migrated with the experimental feature masked sub_group function which may not be supported by all compilers or runtimes. You may need to adjust the code. */
            s0 += dpct::experimental::permute_sub_group_by_xor(
                0xffffffffu, sycl::ext::oneapi::this_work_item::get_sub_group(),
                s0, 2);
            /* DPCT1108: '__shfl_xor_sync' was migrated with the experimental feature masked sub_group function which may not be supported by all compilers or runtimes. You may need to adjust the code. */
            s1 += dpct::experimental::permute_sub_group_by_xor(
                0xffffffffu, sycl::ext::oneapi::this_work_item::get_sub_group(),
                s1, 1);
            /* DPCT1108: '__shfl_xor_sync' was migrated with the experimental feature masked sub_group function which may not be supported by all compilers or runtimes. You may need to adjust the code. */
            s1 += dpct::experimental::permute_sub_group_by_xor(
                0xffffffffu, sycl::ext::oneapi::this_work_item::get_sub_group(),
                s1, 2);
            const int t = t0 + tq;
            if (tg == 0 && t < T) {
                float* o = out + (long long) t * out_stride;
                const int ia = i0 + ra, ib = ia + 8;
                if (ia < n) o[ia] = pos_of(ia, tq) >= 0 ? s0 : -INFINITY;
                if (ib < n) o[ib] = pos_of(ib, tq) >= 0 ? s1 : -INFINITY;
            }
        }
#endif
        /* DPCT1118: SYCL group functions and algorithms must be encountered in converged control flow. You may need to adjust the code. */
        /* DPCT1065: Consider replacing sycl::nd_item::barrier() with sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better performance if there is no access to global memory. */
        item_ct1.barrier(); // (the next tile's rows over these)
    }
#elif defined(MAYA_USE_HIP)
    __builtin_trap();   // (index_score takes it on CUDA devices of compute capability 8.0 and up, and RDNA 3, alone)
#else
    /* unreachable on SYCL: the launcher refuses this device */
#endif
}

// Auto generated SYCL kernel wrapper used to migration kernel function pointer.
template <int QT>
void index_score_tc_kernel_wrapper(const float *__restrict q,
                                   const float *__restrict w,
                                   const uint8_t *__restrict kp, int heads,
                                   int n, int T, const int *__restrict cand,
                                   int cand_stride, int blk, Rows lim,
                                   float *__restrict out, long long out_stride,
                                   int ntiles) {
    sycl::queue queue = *dpct::kernel_launcher::_que;
    unsigned int localMemSize = dpct::kernel_launcher::_local_mem_size;
    sycl::nd_range<3> nr = dpct::kernel_launcher::_nr;

    auto exp_props = sycl::ext::oneapi::experimental::properties{
        sycl::ext::oneapi::experimental::use_root_sync};

    queue.submit([&](sycl::handler &cgh) {
        sycl::local_accessor<uint8_t, 1> dpct_local_acc_ct1(
            sycl::range(localMemSize), cgh);

        cgh.parallel_for<dpct_kernel_name<class index_score_tc_kernel_, dpct_kernel_scalar<QT>>>(
            nr, exp_props,
            [=](sycl::nd_item<3> item_ct1) [[sycl::reqd_sub_group_size(32)]] {
                index_score_tc_kernel<QT>(
                    q, w, kp, heads, n, T, cand, cand_stride, blk, lim, out,
                    out_stride, ntiles,
                    dpct_local_acc_ct1
                        .get_multi_ptr<sycl::access::decorated::no>()
                        .get());
            });
    });
}

template <int QT>
constexpr size_t index_tc_smem() { return (size_t) (128 + QT * 32) * (128 + 16) + (size_t) (128 + QT * 32) * 4 * 4; }
template <int QT>
void index_tc_launch(int gx, int gy, dpct::queue_ptr s, const float *q,
                     const float *w, const uint8_t *kp, int heads, int n, int T,
                     const int *cand, int cand_stride, int blk, const Rows &lim,
                     float *out, long long out_stride, int ntiles) {
    pdl_launch(
        index_score_tc_kernel_wrapper<QT>,
        dpct::dim3(gx, gy), 256, index_tc_smem<QT>(), s, q, w, kp, heads, n, T,
        cand, cand_stride, blk, lim, out, out_stride, ntiles);
}

// a thread a position: its key row (KF: kKvFp4p packed, or BF16) against every head's query (shared memory), relu,
// weighted sum
template <int HD, int KF>
/* DPCT1110: The total declared local variable size in device function index_score_kernel exceeds 128 bytes and may cause high register pressure. Consult with your hardware vendor to find the total register size available and adjust the code, or use smaller sub-group size to avoid high register pressure. */
void index_score_kernel(const float *__restrict__ q,
                        const float *__restrict__ w,
                        const uint8_t *__restrict__ kc,
                        const uint8_t *const *__restrict__ k_row, int heads,
                        int n, const int *__restrict__ cand, int cand_stride,
                        int blk, Rows lim, float *__restrict__ out,
                        long long out_stride, uint8_t *dpct_local) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    pdl_wait();
    pdl_trigger();
    auto qs = (float *)dpct_local; // heads * HD, then heads weights
    const int t = item_ct1.get_group(1);
    const uint8_t* const kb = k_row != nullptr ? k_row[t] : kc;   // (a multi window's rows: a conversation's own)
#pragma unroll
    for (int i = item_ct1.get_local_id(2); i < heads * HD;
         i += item_ct1.get_local_range(2))
        qs[i] = q[(size_t)t * heads * HD + i];
#pragma unroll
    for (int i = item_ct1.get_local_id(2); i < heads;
         i += item_ct1.get_local_range(2))
        qs[heads * HD + i] = w[(size_t)t * 64 + i];
    /* DPCT1065: Consider replacing sycl::nd_item::barrier() with sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better performance if there is no access to global memory. */
    item_ct1.barrier();
    const int i = item_ct1.get_group(2) * item_ct1.get_local_range(2) +
                  item_ct1.get_local_id(2);
    if (i >= n) return;
    float* o = out + (long long) t * out_stride;
    int ln, lk;
    rows_at(lim, t, ln, lk);
    int p = i;
    if (cand != nullptr) {
        if (i >= lk * blk) {
            o[i] = -INFINITY;
            return;
        }
        p = cand[(size_t) t * cand_stride + i / blk] * blk + i % blk;
    }
    if (p >= ln) {
        o[i] = -INFINITY;
        return;
    }
    const uint8_t* kr = kb + (size_t) p * kv_row_bytes(KF, HD);
    float acc[32];
#pragma unroll
    for (int h = 0; h < 32; ++h) acc[h] = 0.0f;
#pragma unroll 2
    for (int c = 0; c < HD; c += 8) {
        float kv[8];
        if (KF == kKvFp4p) {   // 8 codes in 4 bytes, the group's power-of-two scale: the values the finish rounded to
            const uint32_t cw = *(const uint32_t*) (kr + c / 2);
            const float ks = ue8m0_val(kr[HD / 2 + c / 32]);
#pragma unroll
            for (int x = 0; x < 8; ++x) kv[x] = e2m1_val14(cw >> (4 * x)) * 16384.0f * ks;   // (any 2^k: exact)
        } else {
            const sycl::uint4 raw = *(const sycl::uint4 *)(kr + c * 2);
            const uint16_t* b = (const uint16_t*) &raw;
#pragma unroll
            for (int x = 0; x < 8; ++x) kv[x] = bf16f(b[x]);
        }
#pragma unroll
        for (int h = 0; h < 32; ++h) {
            if (h >= heads) break;
            const float* qh = qs + h * HD + c;
#pragma unroll
            for (int x = 0; x < 8; ++x) acc[h] += qh[x] * kv[x];
        }
    }
    float s = 0.0f;
#pragma unroll
    for (int h = 0; h < 32; ++h) {
        if (h >= heads) break;
        s += sycl::fmax(acc[h], 0.0f) * qs[heads * HD + h];
    }
    o[i] = s;
}

// Auto generated SYCL kernel wrapper used to migration kernel function pointer.
template <int HD, int KF>
void index_score_kernel_wrapper(const float *__restrict q,
                                const float *__restrict w,
                                const uint8_t *__restrict kc,
                                const uint8_t *const *__restrict k_row,
                                int heads, int n, const int *__restrict cand,
                                int cand_stride, int blk, Rows lim,
                                float *__restrict out, long long out_stride) {
    sycl::queue queue = *dpct::kernel_launcher::_que;
    unsigned int localMemSize = dpct::kernel_launcher::_local_mem_size;
    sycl::nd_range<3> nr = dpct::kernel_launcher::_nr;

    auto exp_props = sycl::ext::oneapi::experimental::properties{
        sycl::ext::oneapi::experimental::use_root_sync};

    queue.submit([&](sycl::handler &cgh) {
        sycl::local_accessor<uint8_t, 1> dpct_local_acc_ct1(
            sycl::range(localMemSize), cgh);

        cgh.parallel_for<dpct_kernel_name<class index_score_kernel_, dpct_kernel_scalar<HD>, dpct_kernel_scalar<KF>>>(
            nr, exp_props, [=](sycl::nd_item<3> item_ct1) {
                index_score_kernel<HD, KF>(
                    q, w, kc, k_row, heads, n, cand, cand_stride, blk, lim, out,
                    out_stride,
                    dpct_local_acc_ct1
                        .get_multi_ptr<sycl::access::decorated::no>()
                        .get());
            });
    });
}

#if defined(MAYA_USE_HIP)
template <int HD>
__global__ void __launch_bounds__(kThreads) index_score_sdot4_kernel(
    const float* __restrict__ q, const float* __restrict__ w, const uint8_t* __restrict__ kc, int heads, int n,
    const int* __restrict__ cand, int cand_stride, int blk, Rows lim, float* __restrict__ out, long long out_stride) {
    pdl_wait();
    pdl_trigger();
    constexpr int NB = HD / 32;
    extern __shared__ int32_t sdot_smem[];   // qs_i32[heads * NB * 8], q_sc[heads * NB], ws[heads]
    int32_t* qs_i32 = sdot_smem;
    float* q_sc = (float*) (qs_i32 + heads * NB * 8);
    float* ws = q_sc + heads * NB;
    const int t = blockIdx.y;
    const int g8 = threadIdx.x >> 3, lane8 = threadIdx.x & 7;
    for (int blk_id = g8; blk_id < heads * NB; blk_id += (kThreads >> 3)) {
        const int h = blk_id / NB, b = blk_id % NB;
        const float4 v = *(const float4*) (q + ((size_t) t * heads + h) * HD + b * 32 + lane8 * 4);
        float a = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
        for (int o = 4; o > 0; o >>= 1) a = fmaxf(a, __shfl_xor(a, o));
        const bool nz = a >= 1.17549435e-38f;
        const int e = nz ? (int) ((__float_as_uint(a) >> 23) & 0xffu) - 126 : 0;
        const float sc = __int_as_float((127 + 4 - e) << 23);
        const uint32_t b0 = (uint8_t) (int8_t) __float2int_rn(v.x * sc);
        const uint32_t b1 = (uint8_t) (int8_t) __float2int_rn(v.y * sc);
        const uint32_t b2 = (uint8_t) (int8_t) __float2int_rn(v.z * sc);
        const uint32_t b3 = (uint8_t) (int8_t) __float2int_rn(v.w * sc);
        qs_i32[blk_id * 8 + lane8] = (int32_t) (b0 | (b1 << 8) | (b2 << 16) | (b3 << 24));
        if (lane8 == 0) q_sc[blk_id] = nz ? __int_as_float((127 + e - 4) << 23) : 0.0f;
    }
    if (threadIdx.x < heads) ws[threadIdx.x] = w[(size_t) t * 64 + threadIdx.x];
    __syncthreads();
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float* o = out + (long long) t * out_stride;
    int ln, lk;
    rows_at(lim, t, ln, lk);
    int p = i;
    if (cand != nullptr) {
        if (i >= lk * blk) {
            o[i] = -INFINITY;
            return;
        }
        p = cand[(size_t) t * cand_stride + i / blk] * blk + i % blk;
    }
    if (p >= ln) {
        o[i] = -INFINITY;
        return;
    }
    const uint8_t* kr = kc + (size_t) p * kv_row_bytes(kKvFp4p, HD);
    float acc[32];
#pragma unroll
    for (int h = 0; h < 32; ++h) acc[h] = 0.0f;
    static constexpr int8_t e2m1_lut[16] = {0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12};
#pragma unroll
    for (int b = 0; b < NB; ++b) {
        const uint4 kw = *(const uint4*) (kr + b * 16);
        const uint32_t words[4] = {kw.x, kw.y, kw.z, kw.w};
        int32_t k_i32[8];
#pragma unroll
        for (int w_idx = 0; w_idx < 4; ++w_idx) {
            const uint32_t cw = words[w_idx];
            k_i32[w_idx * 2 + 0] = (int32_t) (
                ((uint32_t) (uint8_t) e2m1_lut[cw & 15u]) |
                (((uint32_t) (uint8_t) e2m1_lut[(cw >> 4) & 15u]) << 8) |
                (((uint32_t) (uint8_t) e2m1_lut[(cw >> 8) & 15u]) << 16) |
                (((uint32_t) (uint8_t) e2m1_lut[(cw >> 12) & 15u]) << 24));
            k_i32[w_idx * 2 + 1] = (int32_t) (
                ((uint32_t) (uint8_t) e2m1_lut[(cw >> 16) & 15u]) |
                (((uint32_t) (uint8_t) e2m1_lut[(cw >> 20) & 15u]) << 8) |
                (((uint32_t) (uint8_t) e2m1_lut[(cw >> 24) & 15u]) << 16) |
                (((uint32_t) (uint8_t) e2m1_lut[(cw >> 28) & 15u]) << 24));
        }
        const float ks = ue8m0_val(kr[HD / 2 + b]) * 0.5f;
#pragma unroll
        for (int h = 0; h < 32; ++h) {
            if (h >= heads) break;
            const int32_t* qp = qs_i32 + (h * NB + b) * 8;
            int32_t dot = 0;
#pragma unroll
            for (int u = 0; u < 8; ++u) {
#if defined(__gfx906__)
                dot = __builtin_amdgcn_sdot4(qp[u], k_i32[u], dot, false);
#else
                const int32_t qa = qp[u], kb = k_i32[u];
                dot += (int32_t) (int8_t) (qa) * (int32_t) (int8_t) (kb) +
                       (int32_t) (int8_t) (qa >> 8) * (int32_t) (int8_t) (kb >> 8) +
                       (int32_t) (int8_t) (qa >> 16) * (int32_t) (int8_t) (kb >> 16) +
                       (int32_t) (int8_t) (qa >> 24) * (int32_t) (int8_t) (kb >> 24);
#endif
            }
            acc[h] += (float) dot * (q_sc[h * NB + b] * ks);
        }
    }
    float s = 0.0f;
#pragma unroll
    for (int h = 0; h < 32; ++h) {
        if (h >= heads) break;
        s += fmaxf(acc[h], 0.0f) * ws[h];
    }
    o[i] = s;
}
#endif

__dpct_inline__ uint32_t ord_key(float f) {
    const uint32_t b = sycl::bit_cast<unsigned int>(f);
    return (b & 0x80000000u) ? ~b : (b | 0x80000000u);
}

// a block's selection over a sequence of n keys (key(i)): the k-th largest by four 8-bit radix passes, then everything
// above it and the first of its ties - placed by a block-wide scan in sequence order (not by atomics: the same rows, in
// the same order, run after run - the sparse attention sums them in that order).  emit(slot, i) takes pick i to its
// slot: LAYOUT 0 (the indexer's) the ones above the k-th in order, then its ties in order; LAYOUT 1 the picks as one run
// in sequence order (a row segment's candidates for topk_merge).  k < n; returns the k-th key
template <int LAYOUT, class Key, class Emit>
/* DPCT1110: The total declared local variable size in device function topk_block exceeds 128 bytes and may cause high register pressure. Consult with your hardware vendor to find the total register size available and adjust the code, or use smaller sub-group size to avoid high register pressure. */
__dpct_inline__ uint32_t topk_block(int n, int k, Key key, Emit emit) {
    /* DPCT1115: The sycl::ext::oneapi::group_local_memory_for_overwrite is used to allocate group-local memory at the none kernel functor scope of a work-group data parallel kernel. You may need to adjust the code. */
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
auto &hist =
    *sycl::ext::oneapi::group_local_memory_for_overwrite<unsigned[256]>(
        sycl::ext::oneapi::this_work_item::get_work_group<3>());
    /* DPCT1115: The sycl::ext::oneapi::group_local_memory_for_overwrite is used to allocate group-local memory at the none kernel functor scope of a work-group data parallel kernel. You may need to adjust the code. */
    auto &prefix_s =
        *sycl::ext::oneapi::group_local_memory_for_overwrite<uint32_t>(
            sycl::ext::oneapi::this_work_item::get_work_group<3>());
    auto &mask_s =
        *sycl::ext::oneapi::group_local_memory_for_overwrite<uint32_t>(
            sycl::ext::oneapi::this_work_item::get_work_group<3>());
    /* DPCT1115: The sycl::ext::oneapi::group_local_memory_for_overwrite is used to allocate group-local memory at the none kernel functor scope of a work-group data parallel kernel. You may need to adjust the code. */
    auto &remaining_s =
        *sycl::ext::oneapi::group_local_memory_for_overwrite<int>(
            sycl::ext::oneapi::this_work_item::get_work_group<3>());
    /* DPCT1115: The sycl::ext::oneapi::group_local_memory_for_overwrite is used to allocate group-local memory at the none kernel functor scope of a work-group data parallel kernel. You may need to adjust the code. */
    auto &warp_gt =
        *sycl::ext::oneapi::group_local_memory_for_overwrite<int[32]>(
            sycl::ext::oneapi::this_work_item::get_work_group<3>());
    auto &warp_eq =
        *sycl::ext::oneapi::group_local_memory_for_overwrite<int[32]>(
            sycl::ext::oneapi::this_work_item::get_work_group<3>());
    auto &warp_sel =
        *sycl::ext::oneapi::group_local_memory_for_overwrite<int[32]>(
            sycl::ext::oneapi::this_work_item::get_work_group<3>());
    /* DPCT1115: The sycl::ext::oneapi::group_local_memory_for_overwrite is used to allocate group-local memory at the none kernel functor scope of a work-group data parallel kernel. You may need to adjust the code. */
    auto &base_gt = *sycl::ext::oneapi::group_local_memory_for_overwrite<int>(
        sycl::ext::oneapi::this_work_item::get_work_group<3>());
    auto &base_eq = *sycl::ext::oneapi::group_local_memory_for_overwrite<int>(
        sycl::ext::oneapi::this_work_item::get_work_group<3>());
    auto &base_sel = *sycl::ext::oneapi::group_local_memory_for_overwrite<int>(
        sycl::ext::oneapi::this_work_item::get_work_group<3>());
    if (item_ct1.get_local_id(2) == 0) {
        prefix_s = 0u;
        mask_s = 0u;
        remaining_s = k;
        base_gt = 0;
        base_eq = 0;
        base_sel = 0;
    }
    /* DPCT1065: Consider replacing sycl::nd_item::barrier() with sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better performance if there is no access to global memory. */
    item_ct1.barrier();
    for (int shift = 24; shift >= 0; shift -= 8) {
#pragma unroll
        for (int i = item_ct1.get_local_id(2); i < 256;
             i += item_ct1.get_local_range(2)) hist[i] = 0u;
        /* DPCT1118: SYCL group functions and algorithms must be encountered in converged control flow. You may need to adjust the code. */
        /* DPCT1065: Consider replacing sycl::nd_item::barrier() with sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better performance if there is no access to global memory. */
        item_ct1.barrier();
        const uint32_t prefix = prefix_s, mask = mask_s;
        for (int i = item_ct1.get_local_id(2); i < n;
             i += item_ct1.get_local_range(2)) {
            const uint32_t u = key(i);
            if ((u & mask) == prefix) dpct::atomic_fetch_add<
                sycl::access::address_space::generic_space>(
                &hist[(u >> shift) & 0xffu], 1u);
        }
        /* DPCT1118: SYCL group functions and algorithms must be encountered in converged control flow. You may need to adjust the code. */
        /* DPCT1065: Consider replacing sycl::nd_item::barrier() with sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better performance if there is no access to global memory. */
        item_ct1.barrier();
        if (item_ct1.get_local_id(2) == 0) {
            const int rem = remaining_s;
            int cum = 0;
            for (int d = 255; d >= 0; --d) {
                const int h = (int) hist[d];
                if (cum + h >= rem) {
                    prefix_s = prefix | ((uint32_t) d << shift);
                    mask_s = mask | (0xffu << shift);
                    remaining_s = rem - cum;
                    break;
                }
                cum += h;
            }
        }
        /* DPCT1118: SYCL group functions and algorithms must be encountered in converged control flow. You may need to adjust the code. */
        /* DPCT1065: Consider replacing sycl::nd_item::barrier() with sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better performance if there is no access to global memory. */
        item_ct1.barrier();
    }
    const uint32_t thr = prefix_s;
    const int remaining = remaining_s;
    const int n_gt = k - remaining;
    const int lane = item_ct1.get_local_id(2) & 31,
              wp = item_ct1.get_local_id(2) >> 5,
              nw = (int)item_ct1.get_local_range(2) >> 5;
    for (int i0 = 0; i0 < n; i0 += item_ct1.get_local_range(2)) {
        const int i = i0 + item_ct1.get_local_id(2);
        const uint32_t u = i < n ? key(i) : 0u;
        const bool gt = i < n && u > thr, eq = i < n && u == thr;
        const unsigned
            mg = sycl::reduce_over_group(
                sycl::ext::oneapi::this_work_item::get_sub_group(),
                (0xffffffffu &
                 (0x1 << sycl::ext::oneapi::this_work_item::get_sub_group()
                             .get_local_linear_id())) &&
                        gt
                    ? (0x1 << sycl::ext::oneapi::this_work_item::get_sub_group()
                                  .get_local_linear_id())
                    : 0,
                sycl::ext::oneapi::plus<>()),
            me = sycl::reduce_over_group(
                sycl::ext::oneapi::this_work_item::get_sub_group(),
                (0xffffffffu &
                 (0x1 << sycl::ext::oneapi::this_work_item::get_sub_group()
                             .get_local_linear_id())) &&
                        eq
                    ? (0x1 << sycl::ext::oneapi::this_work_item::get_sub_group()
                                  .get_local_linear_id())
                    : 0,
                sycl::ext::oneapi::plus<>());
        if (lane == 0) {
            warp_gt[wp] = sycl::popcount(mg);
            warp_eq[wp] = sycl::popcount(me);
        }
        /* DPCT1118: SYCL group functions and algorithms must be encountered in converged control flow. You may need to adjust the code. */
        /* DPCT1065: Consider replacing sycl::nd_item::barrier() with sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better performance if there is no access to global memory. */
        item_ct1.barrier();
        int bg = base_gt, be = base_eq, tg = 0, te = 0;
#pragma unroll
        for (int w = 0; w < nw; ++w) {
            if (w < wp) {
                bg += warp_gt[w];
                be += warp_eq[w];
            }
            tg += warp_gt[w];
            te += warp_eq[w];
        }
        const unsigned below = (1u << lane) - 1u;
        const int e = be + sycl::popcount(
                               me & below); // (this one's place among the ties)
        if constexpr (LAYOUT == 0) {
            int slot = -1;
            if (gt) slot = bg + sycl::popcount(mg & below);
            else if (eq && e < remaining) slot = n_gt + e;
            if (slot >= 0) emit(slot, i);
            /* DPCT1118: SYCL group functions and algorithms must be encountered in converged control flow. You may need to adjust the code. */
            /* DPCT1065: Consider replacing sycl::nd_item::barrier() with sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better performance if there is no access to global memory. */
            item_ct1.barrier();
        } else {
            const bool sel = gt || (eq && e < remaining);
            const unsigned ms = sycl::reduce_over_group(
                sycl::ext::oneapi::this_work_item::get_sub_group(),
                (0xffffffffu &
                 (0x1 << sycl::ext::oneapi::this_work_item::get_sub_group()
                             .get_local_linear_id())) &&
                        sel
                    ? (0x1 << sycl::ext::oneapi::this_work_item::get_sub_group()
                                  .get_local_linear_id())
                    : 0,
                sycl::ext::oneapi::plus<>());
            if (lane == 0) warp_sel[wp] = sycl::popcount(ms);
            /* DPCT1118: SYCL group functions and algorithms must be encountered in converged control flow. You may need to adjust the code. */
            /* DPCT1065: Consider replacing sycl::nd_item::barrier() with sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better performance if there is no access to global memory. */
            item_ct1.barrier();
            int bs = base_sel, ts = 0;
#pragma unroll
            for (int w = 0; w < nw; ++w) {
                if (w < wp) bs += warp_sel[w];
                ts += warp_sel[w];
            }
            if (sel) emit(bs + sycl::popcount(ms & below), i);
            /* DPCT1118: SYCL group functions and algorithms must be encountered in converged control flow. You may need to adjust the code. */
            /* DPCT1065: Consider replacing sycl::nd_item::barrier() with sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better performance if there is no access to global memory. */
            item_ct1.barrier();
            if (item_ct1.get_local_id(2) == 0) base_sel += ts;
        }
        if (item_ct1.get_local_id(2) == 0) {
            base_gt += tg;
            base_eq += te;
        }
        /* DPCT1118: SYCL group functions and algorithms must be encountered in converged control flow. You may need to adjust the code. */
        /* DPCT1065: Consider replacing sycl::nd_item::barrier() with sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better performance if there is no access to global memory. */
        item_ct1.barrier();
    }
    return thr;
}

// a block a row: the k-th largest key by four 8-bit radix passes, then everything above it and enough of its ties
/* DPCT1110: The total declared local variable size in device function topk_kernel exceeds 128 bytes and may cause high register pressure. Consult with your hardware vendor to find the total register size available and adjust the code, or use smaller sub-group size to avoid high register pressure. */
void topk_kernel(const float *__restrict__ vals, long long stride, Rows r,
                 const int *__restrict__ cand, int cand_stride, int blk,
                 int *__restrict__ out, int out_stride) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    pdl_wait();
    pdl_trigger();
    auto &hist =
        *sycl::ext::oneapi::group_local_memory_for_overwrite<unsigned[256]>(
            sycl::ext::oneapi::this_work_item::get_work_group<3>());
    auto &prefix_s =
        *sycl::ext::oneapi::group_local_memory_for_overwrite<uint32_t>(
            sycl::ext::oneapi::this_work_item::get_work_group<3>());
    auto &mask_s =
        *sycl::ext::oneapi::group_local_memory_for_overwrite<uint32_t>(
            sycl::ext::oneapi::this_work_item::get_work_group<3>());
    auto &remaining_s =
        *sycl::ext::oneapi::group_local_memory_for_overwrite<int>(
            sycl::ext::oneapi::this_work_item::get_work_group<3>());
    auto &cnt_gt = *sycl::ext::oneapi::group_local_memory_for_overwrite<int>(
        sycl::ext::oneapi::this_work_item::get_work_group<3>());
    auto &cnt_eq = *sycl::ext::oneapi::group_local_memory_for_overwrite<int>(
        sycl::ext::oneapi::this_work_item::get_work_group<3>());
    const int t = item_ct1.get_group(2);
    int n, k;
    rows_at(r, t, n, k);
    vals += (long long) t * stride;
    out += (size_t) t * out_stride;
    const int* cd = cand != nullptr ? cand + (size_t) t * cand_stride : nullptr;
    if (n <= 0) return;
    if (k >= n) {
#pragma unroll
        for (int i = item_ct1.get_local_id(2); i < n;
             i += item_ct1.get_local_range(2))
            out[i] = cd != nullptr ? cd[i / blk] * blk + i % blk : i;
        return;
    }
    if (item_ct1.get_local_id(2) == 0) {
        prefix_s = 0u;
        mask_s = 0u;
        remaining_s = k;
        cnt_gt = 0;
        cnt_eq = 0;
    }
    /* DPCT1065: Consider replacing sycl::nd_item::barrier() with sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better performance if there is no access to global memory. */
    item_ct1.barrier();
    for (int shift = 24; shift >= 0; shift -= 8) {
#pragma unroll
        for (int i = item_ct1.get_local_id(2); i < 256;
             i += item_ct1.get_local_range(2)) hist[i] = 0u;
        /* DPCT1118: SYCL group functions and algorithms must be encountered in converged control flow. You may need to adjust the code. */
        /* DPCT1065: Consider replacing sycl::nd_item::barrier() with sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better performance if there is no access to global memory. */
        item_ct1.barrier();
        const uint32_t prefix = prefix_s, mask = mask_s;
        for (int i = item_ct1.get_local_id(2); i < n;
             i += item_ct1.get_local_range(2)) {
            const uint32_t u = ord_key(vals[i]);
            if ((u & mask) == prefix) dpct::atomic_fetch_add<
                sycl::access::address_space::generic_space>(
                &hist[(u >> shift) & 0xffu], 1u);
        }
        /* DPCT1118: SYCL group functions and algorithms must be encountered in converged control flow. You may need to adjust the code. */
        /* DPCT1065: Consider replacing sycl::nd_item::barrier() with sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better performance if there is no access to global memory. */
        item_ct1.barrier();
        if (item_ct1.get_local_id(2) == 0) {
            const int rem = remaining_s;
            int cum = 0;
            for (int d = 255; d >= 0; --d) {
                const int h = (int) hist[d];
                if (cum + h >= rem) {
                    prefix_s = prefix | ((uint32_t) d << shift);
                    mask_s = mask | (0xffu << shift);
                    remaining_s = rem - cum;
                    break;
                }
                cum += h;
            }
        }
        /* DPCT1118: SYCL group functions and algorithms must be encountered in converged control flow. You may need to adjust the code. */
        /* DPCT1065: Consider replacing sycl::nd_item::barrier() with sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better performance if there is no access to global memory. */
        item_ct1.barrier();
    }
    const uint32_t thr = prefix_s;
    const int remaining = remaining_s;
    const int n_gt = k - remaining;
    // the picks in index order (a scan a pass of 1024 values), so the attention sums them in the same order every run
    // and the ties kept are the lowest positions
    auto &wgt = *sycl::ext::oneapi::group_local_memory_for_overwrite<int[32]>(
        sycl::ext::oneapi::this_work_item::get_work_group<3>());
    auto &weq = *sycl::ext::oneapi::group_local_memory_for_overwrite<int[32]>(
        sycl::ext::oneapi::this_work_item::get_work_group<3>());
    const int lane = item_ct1.get_local_id(2) & 31,
              wid = item_ct1.get_local_id(2) >> 5,
              nw = item_ct1.get_local_range(2) >> 5;
    const unsigned below = (1u << lane) - 1u;
    for (int i0 = 0; i0 < n; i0 += item_ct1.get_local_range(2)) {
        const int i = i0 + item_ct1.get_local_id(2);
        const uint32_t u = i < n ? ord_key(vals[i]) : 0u;
        const bool gt = i < n && u > thr, eq = i < n && u == thr;
        const unsigned
            bg = sycl::reduce_over_group(
                sycl::ext::oneapi::this_work_item::get_sub_group(),
                (0xffffffffu &
                 (0x1 << sycl::ext::oneapi::this_work_item::get_sub_group()
                             .get_local_linear_id())) &&
                        gt
                    ? (0x1 << sycl::ext::oneapi::this_work_item::get_sub_group()
                                  .get_local_linear_id())
                    : 0,
                sycl::ext::oneapi::plus<>()),
            be = sycl::reduce_over_group(
                sycl::ext::oneapi::this_work_item::get_sub_group(),
                (0xffffffffu &
                 (0x1 << sycl::ext::oneapi::this_work_item::get_sub_group()
                             .get_local_linear_id())) &&
                        eq
                    ? (0x1 << sycl::ext::oneapi::this_work_item::get_sub_group()
                                  .get_local_linear_id())
                    : 0,
                sycl::ext::oneapi::plus<>());
        if (lane == 0) {
            wgt[wid] = sycl::popcount(bg);
            weq[wid] = sycl::popcount(be);
        }
        /* DPCT1118: SYCL group functions and algorithms must be encountered in converged control flow. You may need to adjust the code. */
        /* DPCT1065: Consider replacing sycl::nd_item::barrier() with sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better performance if there is no access to global memory. */
        item_ct1.barrier();
        if (wid == 0) {
            const int g0 = lane < nw ? wgt[lane] : 0, e0 = lane < nw ? weq[lane] : 0;
            int gs = g0, es = e0;
            for (int o = 1; o < 32; o <<= 1) {
                /* DPCT1108: '__shfl_up_sync' was migrated with the experimental feature masked sub_group function which may not be supported by all compilers or runtimes. You may need to adjust the code. */
                const int
                    a = dpct::experimental::shift_sub_group_right(
                        0xffffffffu,
                        sycl::ext::oneapi::this_work_item::get_sub_group(), gs,
                        o),
                    b = dpct::experimental::shift_sub_group_right(
                        0xffffffffu,
                        sycl::ext::oneapi::this_work_item::get_sub_group(), es,
                        o);
                if (lane >= o) {
                    gs += a;
                    es += b;
                }
            }
            if (lane < nw) {
                wgt[lane] = cnt_gt + gs - g0;
                weq[lane] = cnt_eq + es - e0;
            }
            sycl::group_barrier(
                sycl::ext::oneapi::this_work_item::get_sub_group());
            if (lane == 31) {
                cnt_gt += gs;
                cnt_eq += es;
            }
        }
        /* DPCT1118: SYCL group functions and algorithms must be encountered in converged control flow. You may need to adjust the code. */
        /* DPCT1065: Consider replacing sycl::nd_item::barrier() with sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better performance if there is no access to global memory. */
        item_ct1.barrier();
        int slot = -1;
        if (gt) slot = wgt[wid] + sycl::popcount(bg & below);
        else if (eq) {
            const int e = weq[wid] + sycl::popcount(be & below);
            if (e < remaining) slot = n_gt + e;
        }
        if (slot >= 0) out[slot] = cd != nullptr ? cd[i / blk] * blk + i % blk : i;
        /* DPCT1118: SYCL group functions and algorithms must be encountered in converged control flow. You may need to adjust the code. */
        /* DPCT1065: Consider replacing sycl::nd_item::barrier() with sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better performance if there is no access to global memory. */
        item_ct1.barrier();
    }
}

// Auto generated SYCL kernel wrapper used to migration kernel function pointer.
void topk_kernel_wrapper(const float *__restrict vals, long long stride, Rows r,
                         const int *__restrict cand, int cand_stride, int blk,
                         int *__restrict out, int out_stride) {
    sycl::queue queue = *dpct::kernel_launcher::_que;
    unsigned int localMemSize = dpct::kernel_launcher::_local_mem_size;
    sycl::nd_range<3> nr = dpct::kernel_launcher::_nr;

    auto exp_props = sycl::ext::oneapi::experimental::properties{
        sycl::ext::oneapi::experimental::use_root_sync};

    queue.parallel_for<dpct_kernel_name<class topk_kernel_>>(
        nr, exp_props,
        [=](sycl::nd_item<3> item_ct1) [[sycl::reqd_sub_group_size(32)]] {
            topk_kernel(vals, stride, r, cand, cand_stride, blk, out,
                        out_stride);
        });
}

// a few rows of many positions (a decode window's): each row in P segments, a block each - its own top k, in position
// order (every one of the row's picks in it is among them: fewer than k of the row's lie above the row's k-th value,
// and its ties there are the segment's first) - then a block a row over the segments' runs, in position order too: the
// picks and the order topk_kernel gives, a row's passes spread over P blocks instead of one
void topk_seg_kernel(const float* __restrict__ vals, long long stride, Rows r, int P,
                                                        int K, float* __restrict__ sv, int* __restrict__ si,
                                                        int* __restrict__ sn, uint32_t* __restrict__ sk) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    pdl_wait();
    pdl_trigger();
    const int p = item_ct1.get_group(2), t = item_ct1.get_group(1);
    int n, k;
    rows_at(r, t, n, k);
    if (n <= 0 || k >= n) return;   // (the merge takes the whole row)
    vals += (long long) t * stride;
    const int S = (n + P - 1) / P, lo = p * S,
              ns = sycl::max(0, sycl::min(n, lo + S) - lo);
    float* cv = sv + ((size_t) t * P + p) * K;
    int* ci = si + ((size_t) t * P + p) * K;
    if (ns <= k) {   // (all of it: no floor)
#pragma unroll
        for (int i = item_ct1.get_local_id(2); i < ns;
             i += item_ct1.get_local_range(2)) cv[i] = vals[lo + i],
                                               ci[i] = lo + i;
        if (item_ct1.get_local_id(2) == 0) sn[t * P + p] = ns,
                                                      sk[t * P + p] = 0u;
        return;
    }
    const uint32_t kth = topk_block<1>(ns, k, [&](int i) { return ord_key(vals[lo + i]); },
                                       [&](int slot, int i) { cv[slot] = vals[lo + i], ci[slot] = lo + i; });
    if (item_ct1.get_local_id(2) == 0)
        sn[t * P + p] = k,
                   sk[t * P + p] =
                       kth; // (the row's k-th is at least the segment's)
}

// Auto generated SYCL kernel wrapper used to migration kernel function pointer.
void topk_seg_kernel_wrapper(const float *__restrict vals, long long stride,
                             Rows r, int P, int K, float *__restrict sv,
                             int *__restrict si, int *__restrict sn,
                             uint32_t *__restrict sk) {
    sycl::queue queue = *dpct::kernel_launcher::_que;
    unsigned int localMemSize = dpct::kernel_launcher::_local_mem_size;
    sycl::nd_range<3> nr = dpct::kernel_launcher::_nr;

    auto exp_props = sycl::ext::oneapi::experimental::properties{
        sycl::ext::oneapi::experimental::use_root_sync};

    queue.parallel_for<dpct_kernel_name<class topk_seg_kernel_>>(
        nr, exp_props,
        [=](sycl::nd_item<3> item_ct1) [[sycl::reqd_sub_group_size(32)]] {
            topk_seg_kernel(vals, stride, r, P, K, sv, si, sn, sk);
        });
}

// the merge: only the segments' picks at or above the largest segment's k-th (the row's k-th is at least that) - into
// shared memory in position order, then topk_block over them (all of the candidates when more than kMergeCap pass: with
// 16K-position segments ~3% of a row pass, 8192 of them past 256K positions).  The cap a device takes leaves 4 KB of
// its shared memory a block for the kernel's own (~2 KB: its offsets, topk_block's histogram): 64 KB a block (AMD,
// Turing) gives 7680, 96 KB+ the full 8192 - 8192 x 8 bytes on a 64 KB device failed the launch ("invalid argument"
// from 32,768 positions on, the first rows long enough for the segments).  A smaller cap only sends rows with more
// candidates to the all-candidates way: the same picks.
constexpr int kMergeCap = 8192;
/* DPCT1110: The total declared local variable size in device function topk_merge_kernel exceeds 128 bytes and may cause high register pressure. Consult with your hardware vendor to find the total register size available and adjust the code, or use smaller sub-group size to avoid high register pressure. */
void topk_merge_kernel(Rows r, int P, int K, const float *__restrict__ sv,
                       const int *__restrict__ si, const int *__restrict__ sn,
                       const uint32_t *__restrict__ sk,
                       const int *__restrict__ cand, int cand_stride, int blk,
                       int *__restrict__ out, int out_stride, int cap,
                       uint8_t *dpct_local) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    pdl_wait();
    pdl_trigger();
    auto &off = *sycl::ext::oneapi::group_local_memory_for_overwrite<
        int[kTopkSegMax + 1]>(
        sycl::ext::oneapi::this_work_item::get_work_group<3>());
    auto &floor_s =
        *sycl::ext::oneapi::group_local_memory_for_overwrite<uint32_t>(
            sycl::ext::oneapi::this_work_item::get_work_group<3>());
    auto merge_smem =
        (uint8_t *)dpct_local; // [cap] values, then [cap] positions
    float* mv = (float*) merge_smem;
    int* mi = (int*) (merge_smem + (size_t) cap * 4);
    auto &warp_n =
        *sycl::ext::oneapi::group_local_memory_for_overwrite<int[32]>(
            sycl::ext::oneapi::this_work_item::get_work_group<3>());
    auto &base_n = *sycl::ext::oneapi::group_local_memory_for_overwrite<int>(
        sycl::ext::oneapi::this_work_item::get_work_group<3>());
    const int t = item_ct1.get_group(2);
    int n, k;
    rows_at(r, t, n, k);
    out += (size_t) t * out_stride;
    const int* cd = cand != nullptr ? cand + (size_t) t * cand_stride : nullptr;
    if (n <= 0) return;
    if (k >= n) {
#pragma unroll
        for (int i = item_ct1.get_local_id(2); i < n;
             i += item_ct1.get_local_range(2))
            out[i] = cd != nullptr ? cd[i / blk] * blk + i % blk : i;
        return;
    }
    if (item_ct1.get_local_id(2) == 0) {
        off[0] = 0;
        uint32_t f = 0u;
#pragma unroll
        for (int p = 0; p < P; ++p) {
            off[p + 1] = off[p] + sn[t * P + p];
            f = sycl::max(f, sk[t * P + p]);
        }
        floor_s = f;
        base_n = 0;
    }
    /* DPCT1065: Consider replacing sycl::nd_item::barrier() with sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better performance if there is no access to global memory. */
    item_ct1.barrier();
    const float* cv = sv + (size_t) t * P * K;
    const int* ci = si + (size_t) t * P * K;
    const uint32_t fl = floor_s;
    const int lane = item_ct1.get_local_id(2) & 31,
              wp = item_ct1.get_local_id(2) >> 5,
              nw = (int)item_ct1.get_local_range(2) >> 5;
    bool fits = true;
    for (int p = 0; p < P && fits; ++p) {   // (each segment's run in order, the passing ones packed in order)
        const int c = off[p + 1] - off[p];
        for (int j0 = 0; j0 < c; j0 += item_ct1.get_local_range(2)) {
            const int j = j0 + item_ct1.get_local_id(2);
            const float x = j < c ? cv[(size_t) p * K + j] : 0.0f;
            const bool keep = j < c && ord_key(x) >= fl;
            const unsigned m = sycl::reduce_over_group(
                sycl::ext::oneapi::this_work_item::get_sub_group(),
                (0xffffffffu &
                 (0x1 << sycl::ext::oneapi::this_work_item::get_sub_group()
                             .get_local_linear_id())) &&
                        keep
                    ? (0x1 << sycl::ext::oneapi::this_work_item::get_sub_group()
                                  .get_local_linear_id())
                    : 0,
                sycl::ext::oneapi::plus<>());
            if (lane == 0) warp_n[wp] = sycl::popcount(m);
            /* DPCT1118: SYCL group functions and algorithms must be encountered in converged control flow. You may need to adjust the code. */
            /* DPCT1065: Consider replacing sycl::nd_item::barrier() with sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better performance if there is no access to global memory. */
            item_ct1.barrier();
            int b = base_n, tot = 0;
#pragma unroll
            for (int w = 0; w < nw; ++w) {
                if (w < wp) b += warp_n[w];
                tot += warp_n[w];
            }
            const int at = b + sycl::popcount(m & ((1u << lane) - 1u));
            if (keep && at < cap) mv[at] = x, mi[at] = ci[(size_t) p * K + j];
            /* DPCT1118: SYCL group functions and algorithms must be encountered in converged control flow. You may need to adjust the code. */
            /* DPCT1065: Consider replacing sycl::nd_item::barrier() with sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better performance if there is no access to global memory. */
            item_ct1.barrier();
            if (item_ct1.get_local_id(2) == 0) base_n += tot;
            /* DPCT1118: SYCL group functions and algorithms must be encountered in converged control flow. You may need to adjust the code. */
            /* DPCT1065: Consider replacing sycl::nd_item::barrier() with sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better performance if there is no access to global memory. */
            item_ct1.barrier();
            if (base_n > cap) {
                fits = false;
                break;
            }
        }
    }
    if (fits) {
        topk_block<0>(base_n, k, [&](int i) { return ord_key(mv[i]); }, [&](int slot, int i) {
            const int x = mi[i];
            out[slot] = cd != nullptr ? cd[x / blk] * blk + x % blk : x;
        });
        return;
    }
    auto at = [&](int i) {   // (all of them: candidate i in segment p's run, from off[p])
        int lo = 0, hi = P;
        while (hi - lo > 1) {
            const int mid = (lo + hi) >> 1;
            if (off[mid] <= i) lo = mid;
            else hi = mid;
        }
        return (size_t) lo * K + (i - off[lo]);
    };
    topk_block<0>(off[P], k, [&](int i) { return ord_key(cv[at(i)]); }, [&](int slot, int i) {
        const int x = ci[at(i)];
        out[slot] = cd != nullptr ? cd[x / blk] * blk + x % blk : x;
    });
}

// Auto generated SYCL kernel wrapper used to migration kernel function pointer.
void topk_merge_kernel_wrapper(Rows r, int P, int K, const float *__restrict sv,
                               const int *__restrict si,
                               const int *__restrict sn,
                               const uint32_t *__restrict sk,
                               const int *__restrict cand, int cand_stride,
                               int blk, int *__restrict out, int out_stride,
                               int cap) {
    sycl::queue queue = *dpct::kernel_launcher::_que;
    unsigned int localMemSize = dpct::kernel_launcher::_local_mem_size;
    sycl::nd_range<3> nr = dpct::kernel_launcher::_nr;

    auto exp_props = sycl::ext::oneapi::experimental::properties{
        sycl::ext::oneapi::experimental::use_root_sync};

    queue.submit([&](sycl::handler &cgh) {
        sycl::local_accessor<uint8_t, 1> dpct_local_acc_ct1(
            sycl::range(localMemSize), cgh);

        cgh.parallel_for<dpct_kernel_name<class topk_merge_kernel_>>(
            nr, exp_props,
            [=](sycl::nd_item<3> item_ct1) [[sycl::reqd_sub_group_size(32)]] {
                topk_merge_kernel(
                    r, P, K, sv, si, sn, sk, cand, cand_stride, blk, out,
                    out_stride, cap,
                    dpct_local_acc_ct1
                        .get_multi_ptr<sycl::access::decorated::no>()
                        .get());
            });
    });
}

void block_max_kernel(const float* __restrict__ score, long long stride, Rows r, int blk,
                                 float* __restrict__ bm, long long bm_stride) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    pdl_wait();
    pdl_trigger();
    const int b = item_ct1.get_group(2) * item_ct1.get_local_range(2) +
                  item_ct1.get_local_id(2),
              t = item_ct1.get_group(1);
    int n, k_;
    rows_at(r, t, n, k_);
    const int nb = (n + blk - 1) / blk;
    if (b >= nb) return;
    float m = -INFINITY;
    for (int j = 0; j < blk; ++j) {
        const int p = b * blk + j;
        if (p < n) m = sycl::fmax(m, score[(long long)t * stride + p]);
    }
    if (b == (n - 1) / blk) m = INFINITY;   // the newest position's block is pinned in
    bm[(long long) t * bm_stride + b] = m;
}

// Auto generated SYCL kernel wrapper used to migration kernel function pointer.
void block_max_kernel_wrapper(const float *__restrict score, long long stride,
                              Rows r, int blk, float *__restrict bm,
                              long long bm_stride) {
    sycl::queue queue = *dpct::kernel_launcher::_que;
    unsigned int localMemSize = dpct::kernel_launcher::_local_mem_size;
    sycl::nd_range<3> nr = dpct::kernel_launcher::_nr;

    auto exp_props = sycl::ext::oneapi::experimental::properties{
        sycl::ext::oneapi::experimental::use_root_sync};

    queue.parallel_for<dpct_kernel_name<class block_max_kernel_>>(
        nr, exp_props, [=](sycl::nd_item<3> item_ct1) {
            block_max_kernel(score, stride, r, blk, bm, bm_stride);
        });
}

// ---------------------------------------------------------------- sparse attention, a block a (head, query)
constexpr int kAttTile = 64;

// kContig: query t's selected rows are ckv's rows t * sel_stride .. (the scratch of rows decoded once a query) - read
// without sel, a warp's rows of a tile loaded kPre at a time before their dots (0: as the BF16 kernel); the
// arithmetic the same.  kFin (DS4_FIN_FOLD): the block then applies finish_kernel<false>'s code to its own output
// vector (fin)
template <bool kContig, int kPre = 0, bool kFin = false>
/* DPCT1110: The total declared local variable size in device function sparse_attn_kernel exceeds 128 bytes and may cause high register pressure. Consult with your hardware vendor to find the total register size available and adjust the code, or use smaller sub-group size to avoid high register pressure. */
void sparse_attn_kernel(const float *__restrict__ q,
                        const uint16_t *__restrict__ win,
                        const uint16_t *__restrict__ ckv,
                        const int *__restrict__ sel, int sel_stride,
                        AttnRows ar, const float *__restrict__ sink, int heads,
                        int d, float scale, float *__restrict__ out,
                        Finish fin = Finish()) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    pdl_wait();
    pdl_trigger();
    // d == 512: a thread owns 2 output values, a lane 16 of a row's dot
    const int h = item_ct1.get_group(2), t = item_ct1.get_group(1);
    int n_win, n_sel, w0;
    if (ar.gen) {
        const long long ta = ar.t0 + t, pa = ar.p0 + ta;
        const long long first =
            sycl::max((long long)ar.win - ar.p0,
                      ta + 1); // the window buffer row of max(0, pa - win + 1)
        w0 = (int) first;
        n_win = (int) (ar.win + ta - first + 1);
        n_sel =
            ar.R > 0 ? (int)sycl::min((long long)ar.kcap, (pa + 1) / ar.R) : 0;
    } else {
        n_win = ar.nwin[t], n_sel = ar.nsel[t], w0 = ar.win0[t];
    }
    const uint16_t* wbase = win + (size_t) w0 * d;
    const int* sl = sel + (size_t) t * sel_stride;
    auto &qs = *sycl::ext::oneapi::group_local_memory_for_overwrite<float[512]>(
        sycl::ext::oneapi::this_work_item::get_work_group<3>());
    auto &sc =
        *sycl::ext::oneapi::group_local_memory_for_overwrite<float[kAttTile]>(
            sycl::ext::oneapi::this_work_item::get_work_group<3>());
    auto &rows = *sycl::ext::oneapi::group_local_memory_for_overwrite<
        const uint16_t *[kAttTile]>(
        sycl::ext::oneapi::this_work_item::get_work_group<3>());
    auto &m_run_s = *sycl::ext::oneapi::group_local_memory_for_overwrite<float>(
        sycl::ext::oneapi::this_work_item::get_work_group<3>());
    auto &tile_scale_s =
        *sycl::ext::oneapi::group_local_memory_for_overwrite<float>(
            sycl::ext::oneapi::this_work_item::get_work_group<3>());
    auto &den_s = *sycl::ext::oneapi::group_local_memory_for_overwrite<float>(
        sycl::ext::oneapi::this_work_item::get_work_group<3>());
#pragma unroll
    for (int i = item_ct1.get_local_id(2); i < d;
         i += item_ct1.get_local_range(2))
        qs[i] = q[((size_t)t * heads + h) * d + i];
    if (item_ct1.get_local_id(2) == 0) {
        m_run_s = -1e30f;
        den_s = 0.0f;
    }
    /* DPCT1065: Consider replacing sycl::nd_item::barrier() with sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better performance if there is no access to global memory. */
    item_ct1.barrier();
    const int lane = item_ct1.get_local_id(2) & 31,
              wp = item_ct1.get_local_id(2) >> 5;
    float o0 = 0.0f, o1 = 0.0f;
    const int total = n_win + n_sel;
    for (int t0 = 0; t0 < total; t0 += kAttTile) {
        const int nt = sycl::min(kAttTile, total - t0);
        if (item_ct1.get_local_id(2) < nt) {
            const int j = t0 + item_ct1.get_local_id(2);
            rows[item_ct1.get_local_id(2)] =
                j < n_win
                    ? wbase + (size_t)j * d
                    : ckv + (kContig ? (size_t)t * sel_stride + (j - n_win)
                                     : (size_t)sl[j - n_win]) *
                                d;
        }
        /* DPCT1118: SYCL group functions and algorithms must be encountered in converged control flow. You may need to adjust the code. */
        /* DPCT1065: Consider replacing sycl::nd_item::barrier() with sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better performance if there is no access to global memory. */
        item_ct1.barrier();
        if (kContig && kPre > 0) {   // the warp's rows of the tile (wp, wp + 8, ..), kPre loads at a time, then dots
#pragma unroll
            for (int k0 = 0; k0 < kAttTile / 8; k0 += (kPre > 0 ? kPre : 1)) {
                sycl::uint4 ra[kPre > 0 ? kPre : 1], rb[kPre > 0 ? kPre : 1];
#pragma unroll
                for (int k = 0; k < kPre; ++k) {
                    const int jj = wp + 8 * (k0 + k);
                    if (jj < nt) {
                        ra[k] = *(const sycl::uint4 *)(rows[jj] + lane * 16);
                        rb[k] =
                            *(const sycl::uint4 *)(rows[jj] + lane * 16 + 8);
                    }
                }
#pragma unroll
                for (int k = 0; k < kPre; ++k) {
                    const int jj = wp + 8 * (k0 + k);
                    if (jj < nt) {
                        const uint16_t* pa = (const uint16_t*) &ra[k];
                        const uint16_t* pb = (const uint16_t*) &rb[k];
                        float s = 0.0f;
#pragma unroll
                        for (int x = 0; x < 8; ++x) s += qs[lane * 16 + x] * bf16f(pa[x]);
#pragma unroll
                        for (int x = 0; x < 8; ++x) s += qs[lane * 16 + 8 + x] * bf16f(pb[x]);
                        s = warp_sum(s);
                        if (lane == 0) sc[jj] = s * scale;
                    }
                }
            }
        } else
            for (int jj = wp; jj < nt; jj += kThreads / 32) {
                const uint16_t* rr = rows[jj];
                const sycl::uint4 a = *(const sycl::uint4 *)(rr + lane * 16);
                const sycl::uint4 b =
                    *(const sycl::uint4 *)(rr + lane * 16 + 8);
                const uint16_t* pa = (const uint16_t*) &a;
                const uint16_t* pb = (const uint16_t*) &b;
                float s = 0.0f;
#pragma unroll
                for (int x = 0; x < 8; ++x) s += qs[lane * 16 + x] * bf16f(pa[x]);
#pragma unroll
                for (int x = 0; x < 8; ++x) s += qs[lane * 16 + 8 + x] * bf16f(pb[x]);
                s = warp_sum(s);
                if (lane == 0) sc[jj] = s * scale;
            }
        /* DPCT1118: SYCL group functions and algorithms must be encountered in converged control flow. You may need to adjust the code. */
        /* DPCT1065: Consider replacing sycl::nd_item::barrier() with sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better performance if there is no access to global memory. */
        item_ct1.barrier();
        if (wp == 0) {
            float m = -INFINITY;
#pragma unroll
            for (int j = lane; j < nt; j += 32) m = sycl::fmax(m, sc[j]);
            m = warp_max(m);
            const float m_old = m_run_s;
            const float m_new = sycl::fmax(m_old, m);
            float s = 0.0f;
            for (int j = lane; j < nt; j += 32) {
                const float p = sycl::native::exp(sc[j] - m_new);
                sc[j] = p;
                s += p;
            }
            s = warp_sum(s);
            sycl::group_barrier(
                sycl::ext::oneapi::this_work_item::get_sub_group());
            if (lane == 0) {
                tile_scale_s = sycl::native::exp(m_old - m_new);
                den_s = den_s * tile_scale_s + s;
                m_run_s = m_new;
            }
        }
        /* DPCT1118: SYCL group functions and algorithms must be encountered in converged control flow. You may need to adjust the code. */
        /* DPCT1065: Consider replacing sycl::nd_item::barrier() with sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better performance if there is no access to global memory. */
        item_ct1.barrier();
        const float cs = tile_scale_s;
        o0 *= cs;
        o1 *= cs;
        const int c = item_ct1.get_local_id(2) * 2;
        if (kContig && kPre > 0) {   // (eight rows' loads at once)
#pragma unroll 8
            for (int j = 0; j < nt; ++j) {
                const uint32_t pr = *(const uint32_t*) (rows[j] + c);
                o0 += sc[j] * bf16f((uint16_t) (pr & 0xffffu));
                o1 += sc[j] * bf16f((uint16_t) (pr >> 16));
            }
        } else
            for (int j = 0; j < nt; ++j) {
                const uint32_t pr = *(const uint32_t*) (rows[j] + c);
                o0 += sc[j] * bf16f((uint16_t) (pr & 0xffffu));
                o1 += sc[j] * bf16f((uint16_t) (pr >> 16));
            }
        /* DPCT1118: SYCL group functions and algorithms must be encountered in converged control flow. You may need to adjust the code. */
        /* DPCT1065: Consider replacing sycl::nd_item::barrier() with sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better performance if there is no access to global memory. */
        item_ct1.barrier();
    }
    const float den = den_s + sycl::native::exp(sink[h] - m_run_s);
    const int c = item_ct1.get_local_id(2) * 2;
    float* ov = out + ((size_t) t * heads + h) * d;
    ov[c] = o0 / den;
    ov[c + 1] = o1 / den;
    if (kFin) {   // (DS4_FIN_FOLD) the output vector's finish here: finish_kernel<false>'s vector v = t heads + h
        /* DPCT1118: SYCL group functions and algorithms must be encountered in converged control flow. You may need to adjust the code. */
        /* DPCT1065: Consider replacing sycl::nd_item::barrier() with sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better performance if there is no access to global memory. */
        item_ct1.barrier();
        const long long v = (long long) t * heads + h;
        finish_vec<false>(ov, d, fin, fin.rd > 0 ? fin.pos + (int) (v / fin.vpp) * fin.pos_step : 0,
                          fin.dst != nullptr ? fin.dst + v * fin.dst_stride : nullptr, v);
    }
}

// Auto generated SYCL kernel wrapper used to migration kernel function pointer.
template <bool kContig, int kPre = 0, bool kFin = false>
void sparse_attn_kernel_wrapper(const float *__restrict q,
                                const uint16_t *__restrict win,
                                const uint16_t *__restrict ckv,
                                const int *__restrict sel, int sel_stride,
                                AttnRows ar, const float *__restrict sink,
                                int heads, int d, float scale,
                                float *__restrict out, Finish fin = Finish()) {
    sycl::queue queue = *dpct::kernel_launcher::_que;
    unsigned int localMemSize = dpct::kernel_launcher::_local_mem_size;
    sycl::nd_range<3> nr = dpct::kernel_launcher::_nr;

    auto exp_props = sycl::ext::oneapi::experimental::properties{
        sycl::ext::oneapi::experimental::use_root_sync};
    dpct::has_capability_or_fail(queue.get_device(), {sycl::aspect::fp16});

    queue.parallel_for<dpct_kernel_name<class sparse_attn_kernel_, dpct_kernel_scalar<kContig>, dpct_kernel_scalar<kPre>, dpct_kernel_scalar<kFin>>>(
        nr, exp_props,
        [=](sycl::nd_item<3> item_ct1) [[sycl::reqd_sub_group_size(32)]] {
            sparse_attn_kernel<kContig, kPre, kFin>(q, win, ckv, sel,
                                                    sel_stride, ar, sink, heads,
                                                    d, scale, out, fin);
        });
}

// ---------------------------------------------------------------- sparse attention over the packed compressed rows
// G heads of one query a block (8 / G warps a head): each pass stages 16 of a tile's rows in shared memory as BF16
// (the window's rows as they are; the packed rows decoded - exact in BF16), once for all G heads, through one 16-byte
// load a thread.  Each head's arithmetic is sparse_attn_kernel's, operation for operation: its tiles of 64 rows, its
// dots by a warp's lanes (16 values each, in order) and the same butterfly, its softmax by one warp the same way, each
// output value's weighted sum by the same thread in row order - the same bits for any G.
constexpr int kStage = 16;   // rows a pass stages (a thread: 32 values of one)

// values part * 32 .. + 32 of a packed compressed row (kKvFp4, 512 values) as BF16 into dst[0 .. 4) (exact: the
// values are E2M1 times an E4M3 scale)
__dpct_inline__ void unpack32(const uint8_t *rr, int part, sycl::uint4 *dst) {
    const sycl::uint4 cw =
        *(const sycl::uint4 *)(rr + part * 16); // 32 codes, two scale groups
    const float k0 = e4m3_value(rr[256 + part * 2]) * 16384.0f, k1 = e4m3_value(rr[256 + part * 2 + 1]) * 16384.0f;
    const uint32_t wv[4] = {cw.x(), cw.y(), cw.z(), cw.w()};
    uint32_t o[16];
#pragma unroll
    for (int i = 0; i < 16; ++i) {   // values 2i, 2i + 1 (the low and the high nibble of byte i)
        const uint32_t b = wv[i >> 2] >> (8 * (i & 3));
        const float ks = i < 8 ? k0 : k1;
        const float lo = e2m1_val14(b) * ks, hi = e2m1_val14(b >> 4) * ks;   // (exact: their BF16 bits)
        o[i] = (sycl::bit_cast<unsigned int>(lo) >> 16) |
               (sycl::bit_cast<unsigned int>(hi) & 0xffff0000u);
    }
    dst[0] = sycl::uint4(o[0], o[1], o[2], o[3]);
    dst[1] = sycl::uint4(o[4], o[5], o[6], o[7]);
    dst[2] = sycl::uint4(o[8], o[9], o[10], o[11]);
    dst[3] = sycl::uint4(o[12], o[13], o[14], o[15]);
}
// unpack32's dst[k] alone (values part * 32 + k * 8 .. + 8) from its 4 code bytes cw = rr[part * 16 + k * 4 ..] and
// its scale byte sb = rr[256 + part * 2 + k / 2]: the same values, bit for bit
__dpct_inline__ sycl::uint4 unpack8(uint32_t cw, uint32_t sb) {
    const float ks = e4m3_value((uint8_t) sb) * 16384.0f;
    uint32_t o[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint32_t b = cw >> (8 * i);
        const float lo = e2m1_val14(b) * ks, hi = e2m1_val14(b >> 4) * ks;
        o[i] = (sycl::bit_cast<unsigned int>(lo) >> 16) |
               (sycl::bit_cast<unsigned int>(hi) & 0xffff0000u);
    }
    return sycl::uint4(o[0], o[1], o[2], o[3]);
}

// a few queries' attention (a decode step, a short window): the rows each query selects decoded once to BF16 rows -
// out[t * cap + i] = ckv[sel[t][i]] for i < the query's n_sel - for the BF16 kernel reading them in place (once a
// query, not once a head)
void unpack_sel_kernel(const uint8_t* __restrict__ ckv,
                                                              const int* __restrict__ sel, int sel_stride, AttnRows ar,
                                                              int cap, uint16_t* __restrict__ out) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    pdl_wait();
    pdl_trigger();
    const int t = item_ct1.get_group(1),
              i = item_ct1.get_group(2) * kStage +
                  (int)(item_ct1.get_local_id(2) >> 4),
              part = item_ct1.get_local_id(2) & 15;
    int n_sel;
    if (ar.gen) {
        const long long pa = ar.p0 + ar.t0 + t;
        n_sel =
            ar.R > 0 ? (int)sycl::min((long long)ar.kcap, (pa + 1) / ar.R) : 0;
    } else {
        n_sel = ar.nsel[t];
    }
    if (i >= n_sel) return;
    const size_t r = (size_t) t * cap + i;
    unpack32(ckv + (size_t)sel[(size_t)t * sel_stride + i] *
                       kv_row_bytes(kKvFp4, 512),
             part, (sycl::uint4 *)(out + r * 512 + part * 32));
}

// Auto generated SYCL kernel wrapper used to migration kernel function pointer.
void unpack_sel_kernel_wrapper(const uint8_t *__restrict ckv,
                               const int *__restrict sel, int sel_stride,
                               AttnRows ar, int cap, uint16_t *__restrict out) {
    sycl::queue queue = *dpct::kernel_launcher::_que;
    unsigned int localMemSize = dpct::kernel_launcher::_local_mem_size;
    sycl::nd_range<3> nr = dpct::kernel_launcher::_nr;

    auto exp_props = sycl::ext::oneapi::experimental::properties{
        sycl::ext::oneapi::experimental::use_root_sync};
    dpct::has_capability_or_fail(queue.get_device(), {sycl::aspect::fp16});

    queue.parallel_for<dpct_kernel_name<class unpack_sel_kernel_>>(
        nr, exp_props, [=](sycl::nd_item<3> item_ct1) {
            unpack_sel_kernel(ckv, sel, sel_stride, ar, cap, out);
        });
}

// (DS4_MULTI_ATTN) the same for rows of several conversations: row t's selection from its own cache c.ckv[t]
void unpack_sel_rows_kernel(const AttnCkv c, const int* __restrict__ sel,
                                                                   int sel_stride, AttnRows ar, int cap,
                                                                   uint16_t* __restrict__ out) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    pdl_wait();
    pdl_trigger();
    const int t = item_ct1.get_group(1),
              i = item_ct1.get_group(2) * kStage +
                  (int)(item_ct1.get_local_id(2) >> 4),
              part = item_ct1.get_local_id(2) & 15;
    if (i >= ar.nsel[t]) return;
    const size_t r = (size_t) t * cap + i;
    unpack32((const uint8_t *)c.ckv[t] +
                 (size_t)sel[(size_t)t * sel_stride + i] *
                     kv_row_bytes(kKvFp4, 512),
             part, (sycl::uint4 *)(out + r * 512 + part * 32));
}

// Auto generated SYCL kernel wrapper used to migration kernel function pointer.
void unpack_sel_rows_kernel_wrapper(const AttnCkv c, const int *__restrict sel,
                                    int sel_stride, AttnRows ar, int cap,
                                    uint16_t *__restrict out) {
    sycl::queue queue = *dpct::kernel_launcher::_que;
    unsigned int localMemSize = dpct::kernel_launcher::_local_mem_size;
    sycl::nd_range<3> nr = dpct::kernel_launcher::_nr;

    auto exp_props = sycl::ext::oneapi::experimental::properties{
        sycl::ext::oneapi::experimental::use_root_sync};
    dpct::has_capability_or_fail(queue.get_device(), {sycl::aspect::fp16});

    queue.parallel_for<dpct_kernel_name<class unpack_sel_rows_kernel_>>(
        nr, exp_props, [=](sycl::nd_item<3> item_ct1) {
            unpack_sel_rows_kernel(c, sel, sel_stride, ar, cap, out);
        });
}

// Permute 16-byte vectors within each row. Both staging and consuming accesses
// use this bijection; values, reduction order and the LDS footprint are unchanged.
template <bool Swizzle> __dpct_inline__ int attn_tile_offset(int row, int col) {
    if constexpr (Swizzle) {
        const int v = col >> 3;
        const int p = ((v >> 2) | ((v & 3) << 4)) ^ ((v & 3) << 1);
        return row * 512 + p * 8 + (col & 7);
    }
    return row * 512 + col;
}

template <int G, bool Swizzle = false>
/* DPCT1110: The total declared local variable size in device function sparse_attn_packed_kernel exceeds 128 bytes and may cause high register pressure. Consult with your hardware vendor to find the total register size available and adjust the code, or use smaller sub-group size to avoid high register pressure. */
void sparse_attn_packed_kernel(const float *__restrict__ q,
                               const uint16_t *__restrict__ win,
                               const uint8_t *__restrict__ ckv,
                               const int *__restrict__ sel, int sel_stride,
                               AttnRows ar, const float *__restrict__ sink,
                               int heads, float scale,
                               float *__restrict__ out) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    pdl_wait();
    pdl_trigger();
    constexpr int d = 512, W = 8 / G;   // (kThreads / 32 warps)
    const int hb = item_ct1.get_group(2) * G, t = item_ct1.get_group(1);
    int n_win, n_sel, w0;
    if (ar.gen) {
        const long long ta = ar.t0 + t, pa = ar.p0 + ta;
        const long long first = sycl::max((long long)ar.win - ar.p0, ta + 1);
        w0 = (int) first;
        n_win = (int) (ar.win + ta - first + 1);
        n_sel =
            ar.R > 0 ? (int)sycl::min((long long)ar.kcap, (pa + 1) / ar.R) : 0;
    } else {
        n_win = ar.nwin[t], n_sel = ar.nsel[t], w0 = ar.win0[t];
    }
    const uint16_t* wbase = win + (size_t) w0 * d;
    const int* sl = sel + (size_t) t * sel_stride;
    const size_t crow = kv_row_bytes(kKvFp4, d);
    auto &tile = *sycl::ext::oneapi::group_local_memory_for_overwrite<
        uint16_t[kStage * d]>(
        sycl::ext::oneapi::this_work_item::get_work_group<3>());
    auto &sc = *sycl::ext::oneapi::group_local_memory_for_overwrite<
        float[G][kAttTile]>(
        sycl::ext::oneapi::this_work_item::get_work_group<3>());
    auto &rows = *sycl::ext::oneapi::group_local_memory_for_overwrite<
        const uint8_t *[kAttTile]>(
        sycl::ext::oneapi::this_work_item::get_work_group<3>());
    auto &m_run_s =
        *sycl::ext::oneapi::group_local_memory_for_overwrite<float[G]>(
            sycl::ext::oneapi::this_work_item::get_work_group<3>());
    auto &tile_scale_s =
        *sycl::ext::oneapi::group_local_memory_for_overwrite<float[G]>(
            sycl::ext::oneapi::this_work_item::get_work_group<3>());
    auto &den_s =
        *sycl::ext::oneapi::group_local_memory_for_overwrite<float[G]>(
            sycl::ext::oneapi::this_work_item::get_work_group<3>());
    const int lane = item_ct1.get_local_id(2) & 31,
              wp = item_ct1.get_local_id(2) >> 5, gw = wp / W, wr = wp % W;
    float qr[16];   // this lane's 16 values of its warp's head
#pragma unroll
    for (int x = 0; x < 16; ++x) qr[x] = q[((size_t) t * heads + hb + gw) * d + lane * 16 + x];
    if (item_ct1.get_local_id(2) < G) {
        m_run_s[item_ct1.get_local_id(2)] = -1e30f;
        den_s[item_ct1.get_local_id(2)] = 0.0f;
    }
    /* DPCT1065: Consider replacing sycl::nd_item::barrier() with sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better performance if there is no access to global memory. */
    item_ct1.barrier(); // a token with no rows skips every barrier of the loop
                        // and reads both in the last line
    float o0[G], o1[G];
#pragma unroll
    for (int g = 0; g < G; ++g) o0[g] = o1[g] = 0.0f;
    const int c = item_ct1.get_local_id(2) * 2;
    const int sr = item_ct1.get_local_id(2) >> 4,
              part = item_ct1.get_local_id(2) &
                     15; // the staging: a thread's row and 32 values
    // rows [s0, s0 + n) of the tile at t0 into tile[] as BF16
    auto stage = [&](int t0, int s0, int n) {
        if (sr >= n) return;
        const int j = s0 + sr;
        if constexpr (Swizzle) {
            sycl::uint4 decoded[4];
            if (t0 + j < n_win) {
                const sycl::uint4 *src =
                    (const sycl::uint4 *)(rows[j] + part * 64);
#pragma unroll
                for (int i = 0; i < 4; ++i) decoded[i] = src[i];
            } else {
                unpack32(rows[j], part, decoded);
            }
#pragma unroll
            for (int i = 0; i < 4; ++i)
                *(sycl::uint4 *)(tile + attn_tile_offset<true>(sr, part * 32 +
                                                                       i * 8)) =
                    decoded[i];
            return;
        }
        sycl::uint4 *dst = (sycl::uint4 *)(tile + sr * d + part * 32);
        if (t0 + j < n_win) {   // a window row: BF16 already
            const sycl::uint4 *src = (const sycl::uint4 *)(rows[j] + part * 64);
            dst[0] = src[0];
            dst[1] = src[1];
            dst[2] = src[2];
            dst[3] = src[3];
            return;
        }
        unpack32(rows[j], part, dst);
    };
    const int total = n_win + n_sel;
    for (int t0 = 0; t0 < total; t0 += kAttTile) {
        const int nt = sycl::min(kAttTile, total - t0);
        if (item_ct1.get_local_id(2) < nt) {
            const int j = t0 + item_ct1.get_local_id(2);
            rows[item_ct1.get_local_id(2)] =
                j < n_win ? (const uint8_t *)(wbase + (size_t)j * d)
                          : ckv + (size_t)sl[j - n_win] * crow;
        }
        /* DPCT1118: SYCL group functions and algorithms must be encountered in converged control flow. You may need to adjust the code. */
        /* DPCT1065: Consider replacing sycl::nd_item::barrier() with sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better performance if there is no access to global memory. */
        item_ct1.barrier();
        for (int s0 = 0; s0 < nt; s0 += kStage) {   // the dots
            const int n = sycl::min(kStage, nt - s0);
            stage(t0, s0, n);
            /* DPCT1118: SYCL group functions and algorithms must be encountered in converged control flow. You may need to adjust the code. */
            /* DPCT1065: Consider replacing sycl::nd_item::barrier() with sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better performance if there is no access to global memory. */
            item_ct1.barrier();
#if !defined(MAYA_USE_HIP)   // (HIP leaves a loop with shuffles and a remainder rolled anyway)
#pragma unroll 2
#endif
            for (int r = wr; r < n; r += W) {   // (two rows' chains at once)
                const uint16_t* vr = tile + attn_tile_offset<Swizzle>(r, lane * 16);
                const sycl::uint4 a = *(const sycl::uint4 *)vr;
                const sycl::uint4 b =
                    *(const sycl::uint4 *)(tile + attn_tile_offset<Swizzle>(
                                                      r, lane * 16 + 8));
                const uint16_t* pa = (const uint16_t*) &a;
                const uint16_t* pb = (const uint16_t*) &b;
                float s = 0.0f;
#pragma unroll
                for (int x = 0; x < 8; ++x) s += qr[x] * bf16f(pa[x]);
#pragma unroll
                for (int x = 0; x < 8; ++x) s += qr[8 + x] * bf16f(pb[x]);
                s = warp_sum(s);
                if (lane == 0) sc[gw][s0 + r] = s * scale;
            }
            /* DPCT1118: SYCL group functions and algorithms must be encountered in converged control flow. You may need to adjust the code. */
            /* DPCT1065: Consider replacing sycl::nd_item::barrier() with sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better performance if there is no access to global memory. */
            item_ct1.barrier();
        }
        if (wp < G) {   // head wp's softmax over the tile
            float* scg = sc[wp];
            float m = -INFINITY;
#pragma unroll
            for (int j = lane; j < nt; j += 32) m = sycl::fmax(m, scg[j]);
            m = warp_max(m);
            const float m_old = m_run_s[wp];
            const float m_new = sycl::fmax(m_old, m);
            float s = 0.0f;
            for (int j = lane; j < nt; j += 32) {
                const float p = sycl::native::exp(scg[j] - m_new);
                scg[j] = p;
                s += p;
            }
            s = warp_sum(s);
            sycl::group_barrier(
                sycl::ext::oneapi::this_work_item::get_sub_group());
            if (lane == 0) {
                tile_scale_s[wp] = sycl::native::exp(m_old - m_new);
                den_s[wp] = den_s[wp] * tile_scale_s[wp] + s;
                m_run_s[wp] = m_new;
            }
        }
        /* DPCT1118: SYCL group functions and algorithms must be encountered in converged control flow. You may need to adjust the code. */
        /* DPCT1065: Consider replacing sycl::nd_item::barrier() with sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better performance if there is no access to global memory. */
        item_ct1.barrier();
#pragma unroll
        for (int g = 0; g < G; ++g) {
            const float cs = tile_scale_s[g];
            o0[g] *= cs;
            o1[g] *= cs;
        }
        for (int s0 = 0; s0 < nt; s0 += kStage) {   // the weighted sums
            const int n = sycl::min(kStage, nt - s0);
            stage(t0, s0, n);
            /* DPCT1118: SYCL group functions and algorithms must be encountered in converged control flow. You may need to adjust the code. */
            /* DPCT1065: Consider replacing sycl::nd_item::barrier() with sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better performance if there is no access to global memory. */
            item_ct1.barrier();
            for (int r = 0; r < n; ++r) {
                const uint32_t pr = *(const uint32_t*) (tile + attn_tile_offset<Swizzle>(r, c));
                const float v0 = bf16f((uint16_t) (pr & 0xffffu)), v1 = bf16f((uint16_t) (pr >> 16));
#pragma unroll
                for (int g = 0; g < G; ++g) {
                    o0[g] += sc[g][s0 + r] * v0;
                    o1[g] += sc[g][s0 + r] * v1;
                }
            }
            /* DPCT1118: SYCL group functions and algorithms must be encountered in converged control flow. You may need to adjust the code. */
            /* DPCT1065: Consider replacing sycl::nd_item::barrier() with sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better performance if there is no access to global memory. */
            item_ct1.barrier();
        }
    }
#pragma unroll
    for (int g = 0; g < G; ++g) {
        const float den =
            den_s[g] + sycl::native::exp(sink[hb + g] - m_run_s[g]);
        float* ov = out + ((size_t) t * heads + hb + g) * d;
        ov[c] = o0[g] / den;
        ov[c + 1] = o1[g] / den;
    }
}

// Auto generated SYCL kernel wrapper used to migration kernel function pointer.
template <int G, bool Swizzle = false>
void sparse_attn_packed_kernel_wrapper(const float *__restrict q,
                                       const uint16_t *__restrict win,
                                       const uint8_t *__restrict ckv,
                                       const int *__restrict sel,
                                       int sel_stride, AttnRows ar,
                                       const float *__restrict sink, int heads,
                                       float scale, float *__restrict out) {
    sycl::queue queue = *dpct::kernel_launcher::_que;
    unsigned int localMemSize = dpct::kernel_launcher::_local_mem_size;
    sycl::nd_range<3> nr = dpct::kernel_launcher::_nr;

    auto exp_props = sycl::ext::oneapi::experimental::properties{
        sycl::ext::oneapi::experimental::use_root_sync};
    dpct::has_capability_or_fail(queue.get_device(), {sycl::aspect::fp16});

    queue.parallel_for<dpct_kernel_name<class sparse_attn_packed_kernel_, dpct_kernel_scalar<G>, dpct_kernel_scalar<Swizzle>>>(
        nr, exp_props,
        [=](sycl::nd_item<3> item_ct1) [[sycl::reqd_sub_group_size(32)]] {
            sparse_attn_packed_kernel<G, Swizzle>(q, win, ckv, sel, sel_stride,
                                                  ar, sink, heads, scale, out);
        });
}

// ---------------------------------------------------------------- sparse attention on RDNA 3 / 4's matrix cores
// kAttnWmma: 16 heads of one query a block; each tile of 16 selected rows staged once as BF16 (as the packed kernel),
// the dots and the weighted sums as v_wmma_f32_16x16x16_bf16 with the query and the probabilities each a BF16 high
// and low part (two products: ~16 bits of mantissa), the rows exact.  Warp w: the dots over dimensions w * 64 .. + 64
// (the warps' parts summed in shared memory, in warp order), the online softmax a thread a (head, row), then output
// dimensions w * 64 .. + 64 (A: lane m and m + 16 hold head m's 16 values; B: lane n and n + 16 column n's; D's
// element i: head 2i + lane / 16 on gfx11, 8 * (lane / 16) + i on gfx12; column lane % 16). gfx12 takes only
// dimensions 8 * (lane / 16) .. + 7 of each operand, rather than gfx11's duplicated 16-value operands.
#if defined(MAYA_USE_HIP) && (defined(__GFX11__) || defined(__GFX12__))
#define DS4_ATTN_WMMA 1
typedef short ds4_s16 __attribute__((ext_vector_type(16)));
typedef float ds4_f8 __attribute__((ext_vector_type(8)));
__device__ __forceinline__ ds4_f8 attn_wmma(ds4_s16 a, ds4_s16 b, ds4_f8 c) {
#if defined(__GFX12__)
    using s8 = short __attribute__((ext_vector_type(8)));
    const int k0 = (threadIdx.x & 31) / 16 * 8;
    s8 aa, bb;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        aa[i] = a[k0 + i];
        bb[i] = b[k0 + i];
    }
    return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(aa, bb, c);
#else
    return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a, b, c);
#endif
}
__device__ __forceinline__ int attn_wmma_row(int i, int hi) {
#if defined(__GFX12__)
    return 8 * hi + i;
#else
    return 2 * i + hi;
#endif
}
// a block's barrier for its shared memory alone (the kernel's global loads are each thread's own: they need not land
// at it - the next tile's stay in flight under this tile's sums)
__device__ __forceinline__ void lds_sync() {
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
    __builtin_amdgcn_s_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
}
#endif
__dpct_inline__ uint16_t
f2bf_rn(float x) { // (round to nearest even; no NaN in these values)
    uint32_t u = sycl::bit_cast<unsigned int>(x);
    u += 0x7fffu + ((u >> 16) & 1u);
    return (uint16_t) (u >> 16);
}
// G > 1 (a prompt chunk on gfx11): G of those groups of 16 heads a block (kThreads a group), each tile of rows
// staged once for all G (a thread a quarter or half of a row part's 32 values, its bytes loaded a tile ahead) - every
// group's arithmetic the G = 1 kernel's, operation for operation, on the same tile (the same bits).  PAD (gfx11): the
// tile's rows PAD values apart beyond 512 and the probabilities' rows 4 apart beyond 16, so the dots' 16-byte reads
// and the weighted sums' reads of 16 heads' probabilities fall on distinct banks (the same values: the same bits)
template <int G, int PAD = 0>
void sparse_attn_wmma_kernel(const float* __restrict__ q,
                                                                        const uint16_t* __restrict__ win,
                                                                        const uint8_t* __restrict__ ckv,
                                                                        const int* __restrict__ sel, int sel_stride,
                                                                        AttnRows ar, const float* __restrict__ sink,
                                                                        int heads, float scale, float* __restrict__ out) {
    pdl_wait();
    pdl_trigger();
#if defined(DS4_ATTN_WMMA)
    static_assert(G == 1 || G == 2 || G == 4, "a row part's 4 x 8 values split over the G groups");
    constexpr int d = 512, R = 16, DS = d + PAD, PS = PAD ? R + 4 : R;   // (DS, PS: the row strides)
    const int g = G == 1 ? 0 : (int) (threadIdx.x / kThreads), lt = G == 1 ? (int) threadIdx.x : (int) (threadIdx.x % kThreads);
    const int hb = (blockIdx.x * G + g) * R, t = blockIdx.y;
    int n_win, n_sel, w0;
    if (ar.gen) {
        const long long ta = ar.t0 + t, pa = ar.p0 + ta;
        const long long first = max((long long) ar.win - ar.p0, ta + 1);
        w0 = (int) first;
        n_win = (int) (ar.win + ta - first + 1);
        n_sel = ar.R > 0 ? (int) min((long long) ar.kcap, (pa + 1) / ar.R) : 0;
    } else {
        n_win = ar.nwin[t], n_sel = ar.nsel[t], w0 = ar.win0[t];
    }
    const uint16_t* wbase = win + (size_t) w0 * d;
    const int* sl = sel + (size_t) t * sel_stride;
    const size_t crow = kv_row_bytes(kKvFp4, d);
    __shared__ __align__(16) uint16_t tile[R * DS];
    __shared__ float sp_[G][kThreads / 32][R * R];
    __shared__ float pr_[G][R * PS];
    __shared__ const uint8_t* rows[R];
    __shared__ float m_run_[G][R], den_[G][R], tsc_[G][R];
    float(*sp)[R * R] = sp_[g];
    float* pr = pr_[g];
    float *m_run = m_run_[g], *den = den_[g], *tsc = tsc_[g];
    const int lane = lt & 31, wp = lt >> 5, m16 = lane & 15, hi = lane >> 4;
    ds4_s16 qa[4], qb[4];   // A of the dots: head hb + m16, dimensions wp * 64 + kk * 16 .. + 15
    {
        const float* qh = q + ((size_t) t * heads + hb + m16) * d + wp * 64;
#pragma unroll
        for (int kk = 0; kk < 4; ++kk)
#pragma unroll
            for (int e = 0; e < 16; ++e) {
                const float v = qh[kk * 16 + e];
                const uint16_t h = f2bf_rn(v);
                qa[kk][e] = (short) h;
                qb[kk][e] = (short) f2bf_rn(v - bf16f(h));
            }
    }
    if (lt < R) {
        m_run[lt] = -1e30f;
        den[lt] = 0.0f;
    }
    ds4_f8 acc[4];
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) acc[nt] = ds4_f8{};
    const int sr = lt >> 4, part = lt & 15;   // the staging: a thread's row and 32 values (G > 1: 32 / G of them)
    const int total = n_win + n_sel;
    // G > 1: a thread's uint4s k = g * KQ .. + KQ of its row part, their bytes loaded a tile ahead (a window row's
    // values, or a packed row's code bytes in .x and scale byte in .y; nk: 0 past the rows - zeros -, 1 window, 2 packed)
    constexpr int KQ = 4 / G;
    uint4 nx[KQ];
    int nk = 0;
    auto fetch = [&](int f0) {
        const int j = f0 + sr;
        nk = j >= total ? 0 : j < n_win ? 1 : 2;
        if (nk == 1) {
            const uint4* src = (const uint4*) ((const uint8_t*) (wbase + (size_t) j * d) + part * 64);
#pragma unroll
            for (int kq = 0; kq < KQ; ++kq) nx[kq] = src[g * KQ + kq];
        } else if (nk == 2) {
            const uint8_t* rr = ckv + (size_t) sl[j - n_win] * crow;
#pragma unroll
            for (int kq = 0; kq < KQ; ++kq) {
                const int k = g * KQ + kq;
                nx[kq].x = *(const uint32_t*) (rr + part * 16 + k * 4);
                nx[kq].y = rr[256 + part * 2 + (k >> 1)];
            }
        }
    };
    auto sync = [] {   // (G > 1: shared memory's barrier alone - the next tile's loads stay in flight)
        if constexpr (G > 1) lds_sync();
        else __syncthreads();
    };
    if constexpr (G > 1) fetch(0);
    sync();   // a token with no rows skips every barrier of the loop and reads both in the last line
    for (int t0 = 0; t0 < total; t0 += R) {
        const int n = min(R, total - t0);
        if constexpr (G > 1) {   // this tile from the registers (its readers before: done at the loop's last barrier)
            uint4* dst = (uint4*) (tile + sr * DS + part * 32);
#pragma unroll
            for (int kq = 0; kq < KQ; ++kq)
                dst[g * KQ + kq] = nk == 0 ? make_uint4(0u, 0u, 0u, 0u) : nk == 1 ? nx[kq] : unpack8(nx[kq].x, nx[kq].y);
            sync();
            if (t0 + R < total) fetch(t0 + R);   // (the next tile's loads in flight under this one's sums)
        } else {
            if (threadIdx.x < n) {
                const int j = t0 + threadIdx.x;
                rows[threadIdx.x] = j < n_win ? (const uint8_t*) (wbase + (size_t) j * d) : ckv + (size_t) sl[j - n_win] * crow;
            }
            __syncthreads();
            uint4* dst = (uint4*) (tile + sr * DS + part * 32);
            if (sr >= n) {
                dst[0] = dst[1] = dst[2] = dst[3] = make_uint4(0u, 0u, 0u, 0u);
            } else if (t0 + sr < n_win) {
                const uint4* src = (const uint4*) (rows[sr] + part * 64);
                dst[0] = src[0];
                dst[1] = src[1];
                dst[2] = src[2];
                dst[3] = src[3];
            } else {
                unpack32(rows[sr], part, dst);
            }
            __syncthreads();
        }
        ds4_f8 s = {};
#pragma unroll
        for (int kk = 0; kk < 4; ++kk) {   // B: row m16, dimensions wp * 64 + kk * 16 .. + 15
            const uint4* kr = (const uint4*) (tile + m16 * DS + wp * 64 + kk * 16);
            const uint4 x0 = kr[0], x1 = kr[1];
            const uint32_t w[8] = {x0.x, x0.y, x0.z, x0.w, x1.x, x1.y, x1.z, x1.w};
            ds4_s16 kb;
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                kb[2 * e] = (short) (w[e] & 0xffffu);
                kb[2 * e + 1] = (short) (w[e] >> 16);
            }
            s = attn_wmma(qa[kk], kb, s);
            s = attn_wmma(qb[kk], kb, s);
        }
#pragma unroll
        for (int i = 0; i < 8; ++i) sp[wp][attn_wmma_row(i, hi) * R + m16] = s[i];
        sync();
        {   // thread (head e / 16, row e % 16): the tile's score, the head's running max and denominator
            const int e = lt, h = e >> 4, r = e & 15;
            float v = 0.0f;
#pragma unroll
            for (int w = 0; w < kThreads / 32; ++w) v += sp[w][e];
            v = r < n ? v * scale : -INFINITY;
            float mx = v;
#pragma unroll
            for (int k = 8; k >= 1; k >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, k));
            const float m_old = m_run[h], m_new = fmaxf(m_old, mx);
            const float p = r < n ? expf(v - m_new) : 0.0f;
            float sum = p;
#pragma unroll
            for (int k = 8; k >= 1; k >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, k);
            pr[h * PS + r] = p;
            if (r == 0) {   // (the head's 16 lanes read m_run above, in this same instruction stream)
                const float ts = expf(m_old - m_new);
                tsc[h] = ts;
                den[h] = den[h] * ts + sum;
                m_run[h] = m_new;
            }
        }
        sync();
        ds4_s16 pa, pb;   // A of the weighted sums: head m16's probabilities of the tile's rows
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const float p = pr[m16 * PS + r];
            const uint16_t h = f2bf_rn(p);
            pa[r] = (short) h;
            pb[r] = (short) f2bf_rn(p - bf16f(h));
        }
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {   // B: output dimension wp * 64 + nt * 16 + m16 of the tile's rows
#pragma unroll
            for (int i = 0; i < 8; ++i) acc[nt][i] *= tsc[attn_wmma_row(i, hi)];
            const uint16_t* vc = tile + wp * 64 + nt * 16 + m16;
            ds4_s16 vb;
#pragma unroll
            for (int r = 0; r < R; ++r) vb[r] = (short) vc[r * DS];
            acc[nt] = attn_wmma(pa, vb, acc[nt]);
            acc[nt] = attn_wmma(pb, vb, acc[nt]);
        }
        sync();
    }
#pragma unroll
    for (int nt = 0; nt < 4; ++nt)
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int h = attn_wmma_row(i, hi);
            const float dn = den[h] + expf(sink[hb + h] - m_run[h]);
            out[((size_t) t * heads + hb + h) * d + wp * 64 + nt * 16 + m16] = acc[nt][i] / dn;
        }
#endif
}

// Auto generated SYCL kernel wrapper used to migration kernel function pointer.
template <int G, int PAD = 0>
void sparse_attn_wmma_kernel_wrapper(const float *__restrict q,
                                     const uint16_t *__restrict win,
                                     const uint8_t *__restrict ckv,
                                     const int *__restrict sel, int sel_stride,
                                     AttnRows ar, const float *__restrict sink,
                                     int heads, float scale,
                                     float *__restrict out) {
    sycl::queue queue = *dpct::kernel_launcher::_que;
    unsigned int localMemSize = dpct::kernel_launcher::_local_mem_size;
    sycl::nd_range<3> nr = dpct::kernel_launcher::_nr;

    auto exp_props = sycl::ext::oneapi::experimental::properties{
        sycl::ext::oneapi::experimental::use_root_sync};

    queue.parallel_for<dpct_kernel_name<class sparse_attn_wmma_kernel_, dpct_kernel_scalar<G>, dpct_kernel_scalar<PAD>>>(
        nr, exp_props, [=](sycl::nd_item<3> item_ct1) {
            sparse_attn_wmma_kernel<G, PAD>(q, win, ckv, sel, sel_stride, ar,
                                            sink, heads, scale, out);
        });
}

// ---------------------------------------------------------------- sparse attention on Ampere's tensor cores
// The RDNA 3 kernel's twin for sm_80 and newer (mma.sync m16n8k16: BF16 in, F32 out).  The same tiles of 16 rows
// staged once as BF16 (the row stride padded to 520 values: ldmatrix's eight rows on distinct banks), the same split
// of the query and the probabilities into a BF16 high and a low part (two products: ~16 bits of mantissa, the rows
// exact), warp w's dots over dimensions w * 64 .. + 64 summed in shared memory in warp order, the online softmax a
// thread a (head, row), then warp w's output dimensions w * 64 .. + 64.  Fragments (g = lane / 4, c = lane % 4):
// A rows are heads g and g + 8, columns 2c, 2c + 1 (+ 8, + 9); B by ldmatrix from the tile - as it lies for the
// dots' K (a tile row is a column of B), transposed for the weighted sums' V; D's four values: heads g and g + 8 at
// columns 2c, 2c + 1.  Within rounding of the FP32 kernels and of the RDNA 3 kernel (the same arithmetic, the
// products and sums in a different order).
#if !defined(MAYA_USE_HIP)
__dpct_inline__ void mma_ldsm_x4(uint32_t &r0, uint32_t &r1, uint32_t &r2,
                                 uint32_t &r3, const void *p) {
#if defined(DPCT_COMPATIBILITY_TEMP) && DPCT_COMPATIBILITY_TEMP >= 800
    auto a = p;
#if defined(__SYCL_DEVICE_ONLY__) && defined(__NVPTX__)
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
        : "r"(a));
#else
    dpct::experimental::matrix::ldmatrix((uintptr_t)a, &r0, &r1, &r2, &r3);
#endif
#else
    (void) p;
    r0 = r1 = r2 = r3 = 0u;
#endif
}
__dpct_inline__ void mma_ldsm_x4_t(uint32_t &r0, uint32_t &r1, uint32_t &r2,
                                   uint32_t &r3, const void *p) {
#if defined(DPCT_COMPATIBILITY_TEMP) && DPCT_COMPATIBILITY_TEMP >= 800
    auto a = p;
#if defined(__SYCL_DEVICE_ONLY__) && defined(__NVPTX__)
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
        : "r"(a));
#else
    dpct::experimental::matrix::ldmatrix((uintptr_t)a, &r0, &r1, &r2, &r3,
                                         true);
#endif
#else
    (void) p;
    r0 = r1 = r2 = r3 = 0u;
#endif
}
// d += A (16 x 16 BF16, row) * B (16 x 8 BF16, col), F32 accumulation
__dpct_inline__ void mma_bf16(float *d, const uint32_t *a, uint32_t b0,
                              uint32_t b1) {
#if defined(DPCT_COMPATIBILITY_TEMP) && DPCT_COMPATIBILITY_TEMP >= 800
    /* DPCT1053: Migration of device assembly code is not supported. */
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                 "{%0,%1,%2,%3};\n"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0),
                   "r"(b1));
#else
    (void) d;
    (void) a;
    (void) b0;
    (void) b1;
#endif
}
// two F32 values as a BF16 pair's high parts and low parts (the lower-indexed value in the low half)
__dpct_inline__ void split_bf16x2(sycl::float2 v, uint32_t &hi, uint32_t &lo) {
    const uint16_t h0 = f2bf_rn(v.x()), h1 = f2bf_rn(v.y());
    hi = (uint32_t) h0 | ((uint32_t) h1 << 16);
    lo = (uint32_t)f2bf_rn(v.x() - bf16f(h0)) |
         ((uint32_t)f2bf_rn(v.y() - bf16f(h1)) << 16);
}
/* DPCT1110: The total declared local variable size in device function sparse_attn_mma_kernel exceeds 128 bytes and may cause high register pressure. Consult with your hardware vendor to find the total register size available and adjust the code, or use smaller sub-group size to avoid high register pressure. */
void sparse_attn_mma_kernel(const float *__restrict__ q,
                            const uint16_t *__restrict__ win,
                            const uint8_t *__restrict__ ckv,
                            const int *__restrict__ sel, int sel_stride,
                            AttnRows ar, const float *__restrict__ sink,
                            int heads, float scale, float *__restrict__ out) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    pdl_wait();
    pdl_trigger();
#if defined(DPCT_COMPATIBILITY_TEMP) && DPCT_COMPATIBILITY_TEMP >= 800
    constexpr int d = 512, R = 16, dp = d + 8;   // (the tile's row stride: 1040 bytes)
    const int hb = item_ct1.get_group(2) * R, t = item_ct1.get_group(1);
    int n_win, n_sel, w0;
    if (ar.gen) {
        const long long ta = ar.t0 + t, pa = ar.p0 + ta;
        const long long first = sycl::max((long long)ar.win - ar.p0, ta + 1);
        w0 = (int) first;
        n_win = (int) (ar.win + ta - first + 1);
        n_sel =
            ar.R > 0 ? (int)sycl::min((long long)ar.kcap, (pa + 1) / ar.R) : 0;
    } else {
        n_win = ar.nwin[t], n_sel = ar.nsel[t], w0 = ar.win0[t];
    }
    const uint16_t* wbase = win + (size_t) w0 * d;
    const int* sl = sel + (size_t) t * sel_stride;
    const size_t crow = kv_row_bytes(kKvFp4, d);
    auto &tile =
        *sycl::ext::oneapi::group_local_memory_for_overwrite<uint16_t[R * dp]>(
            sycl::ext::oneapi::this_work_item::get_work_group<3>());
    auto &sp = *sycl::ext::oneapi::group_local_memory_for_overwrite<
        float[kThreads / 32][R * R]>(
        sycl::ext::oneapi::this_work_item::get_work_group<3>());
    auto &pr =
        *sycl::ext::oneapi::group_local_memory_for_overwrite<float[R * R]>(
            sycl::ext::oneapi::this_work_item::get_work_group<3>());
    auto &rows = *sycl::ext::oneapi::group_local_memory_for_overwrite<
        const uint8_t *[R]>(
        sycl::ext::oneapi::this_work_item::get_work_group<3>());
    auto &m_run =
        *sycl::ext::oneapi::group_local_memory_for_overwrite<float[R]>(
            sycl::ext::oneapi::this_work_item::get_work_group<3>());
    auto &den = *sycl::ext::oneapi::group_local_memory_for_overwrite<float[R]>(
        sycl::ext::oneapi::this_work_item::get_work_group<3>());
    auto &tsc = *sycl::ext::oneapi::group_local_memory_for_overwrite<float[R]>(
        sycl::ext::oneapi::this_work_item::get_work_group<3>());
    const int lane = item_ct1.get_local_id(2) & 31,
              wp = item_ct1.get_local_id(2) >> 5, g = lane >> 2,
              c2 = (lane & 3) * 2;
    uint32_t qa[4][4], qb[4][4];   // A of the dots, k-step kk: heads hb + g, + 8; dimensions wp * 64 + kk * 16 + c2 ..
    {
        const float* q0 = q + ((size_t) t * heads + hb + g) * d + wp * 64 + c2;
        const float* q1 = q0 + (size_t) 8 * d;
#pragma unroll
        for (int kk = 0; kk < 4; ++kk) {
            split_bf16x2(*(const sycl::float2 *)(q0 + kk * 16), qa[kk][0],
                         qb[kk][0]);
            split_bf16x2(*(const sycl::float2 *)(q1 + kk * 16), qa[kk][1],
                         qb[kk][1]);
            split_bf16x2(*(const sycl::float2 *)(q0 + kk * 16 + 8), qa[kk][2],
                         qb[kk][2]);
            split_bf16x2(*(const sycl::float2 *)(q1 + kk * 16 + 8), qa[kk][3],
                         qb[kk][3]);
        }
    }
    if (item_ct1.get_local_id(2) < R) {
        m_run[item_ct1.get_local_id(2)] = -1e30f;
        den[item_ct1.get_local_id(2)] = 0.0f;
    }
    /* DPCT1065: Consider replacing sycl::nd_item::barrier() with sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better performance if there is no access to global memory. */
    item_ct1.barrier();
    float acc[8][4];   // the weighted sums: n-tile nt = dimensions wp * 64 + nt * 8 + c2, + 1 of heads hb + g, + 8
#pragma unroll
    for (int nt = 0; nt < 8; ++nt) acc[nt][0] = acc[nt][1] = acc[nt][2] = acc[nt][3] = 0.0f;
    const int sr = item_ct1.get_local_id(2) >> 4,
              part = item_ct1.get_local_id(2) &
                     15; // the staging: a thread's row and 32 values
    // ldmatrix row addresses: the dots' K - matrices (rows 0-7, dims + 0), (rows 0-7, + 8), (rows 8-15, + 0),
    // (rows 8-15, + 8) of a k-step; the sums' V (transposed) - (rows 0-7, dims + 0), (rows 8-15, + 0),
    // (rows 0-7, + 8), (rows 8-15, + 8) of a pair of n-tiles
    const uint16_t* kb = tile + ((lane & 7) + ((lane >> 4) << 3)) * dp + wp * 64 + ((lane >> 3) & 1) * 8;
    const uint16_t* vb = tile + (lane & 15) * dp + wp * 64 + (lane >> 4) * 8;
    const int total = n_win + n_sel;
    for (int t0 = 0; t0 < total; t0 += R) {
        const int n = sycl::min(R, total - t0);
        if (item_ct1.get_local_id(2) < n) {
            const int j = t0 + item_ct1.get_local_id(2);
            rows[item_ct1.get_local_id(2)] =
                j < n_win ? (const uint8_t *)(wbase + (size_t)j * d)
                          : ckv + (size_t)sl[j - n_win] * crow;
        }
        /* DPCT1118: SYCL group functions and algorithms must be encountered in converged control flow. You may need to adjust the code. */
        /* DPCT1065: Consider replacing sycl::nd_item::barrier() with sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better performance if there is no access to global memory. */
        item_ct1.barrier();
        {
            sycl::uint4 *dst = (sycl::uint4 *)(tile + sr * dp + part * 32);
            if (sr >= n) {
                dst[0] = dst[1] = dst[2] = dst[3] = sycl::uint4(0u, 0u, 0u, 0u);
            } else if (t0 + sr < n_win) {
                const sycl::uint4 *src =
                    (const sycl::uint4 *)(rows[sr] + part * 64);
                dst[0] = src[0];
                dst[1] = src[1];
                dst[2] = src[2];
                dst[3] = src[3];
            } else {
                unpack32(rows[sr], part, dst);
            }
        }
        /* DPCT1118: SYCL group functions and algorithms must be encountered in converged control flow. You may need to adjust the code. */
        /* DPCT1065: Consider replacing sycl::nd_item::barrier() with sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better performance if there is no access to global memory. */
        item_ct1.barrier();
        float s[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};   // n-tile (rows 0-7, 8-15)
#pragma unroll
        for (int kk = 0; kk < 4; ++kk) {
            uint32_t b0, b1, b2, b3;
            mma_ldsm_x4(b0, b1, b2, b3, kb + kk * 16);
            mma_bf16(s[0], qa[kk], b0, b1);
            mma_bf16(s[0], qb[kk], b0, b1);
            mma_bf16(s[1], qa[kk], b2, b3);
            mma_bf16(s[1], qb[kk], b2, b3);
        }
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            const int r0 = nt * 8 + c2;
            sp[wp][g * R + r0] = s[nt][0];
            sp[wp][g * R + r0 + 1] = s[nt][1];
            sp[wp][(g + 8) * R + r0] = s[nt][2];
            sp[wp][(g + 8) * R + r0 + 1] = s[nt][3];
        }
        /* DPCT1118: SYCL group functions and algorithms must be encountered in converged control flow. You may need to adjust the code. */
        /* DPCT1065: Consider replacing sycl::nd_item::barrier() with sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better performance if there is no access to global memory. */
        item_ct1.barrier();
        {   // thread (head e / 16, row e % 16): the tile's score, the head's running max and denominator
            const int e = item_ct1.get_local_id(2), h = e >> 4, r = e & 15;
            float v = 0.0f;
#pragma unroll
            for (int w = 0; w < kThreads / 32; ++w) v += sp[w][e];
            v = r < n ? v * scale : -INFINITY;
            float mx = v;
#pragma unroll
            /* DPCT1108: '__shfl_xor_sync' was migrated with the experimental feature masked sub_group function which may not be supported by all compilers or runtimes. You may need to adjust the code. */
            for (int k = 8; k >= 1; k >>= 1) mx = sycl::fmax(
                mx,
                dpct::experimental::permute_sub_group_by_xor(
                    0xffffffffu,
                    sycl::ext::oneapi::this_work_item::get_sub_group(), mx, k));
            const float m_old = m_run[h], m_new = sycl::fmax(m_old, mx);
            const float p = r < n ? sycl::native::exp(v - m_new) : 0.0f;
            float sum = p;
#pragma unroll
            /* DPCT1108: '__shfl_xor_sync' was migrated with the experimental feature masked sub_group function which may not be supported by all compilers or runtimes. You may need to adjust the code. */
            for (int k = 8; k >= 1; k >>= 1) sum +=
                dpct::experimental::permute_sub_group_by_xor(
                    0xffffffffu,
                    sycl::ext::oneapi::this_work_item::get_sub_group(), sum, k);
            pr[e] = p;
            if (r == 0) {   // (the head's 16 lanes read m_run above, in this same instruction stream)
                const float ts = sycl::native::exp(m_old - m_new);
                tsc[h] = ts;
                den[h] = den[h] * ts + sum;
                m_run[h] = m_new;
            }
        }
        /* DPCT1118: SYCL group functions and algorithms must be encountered in converged control flow. You may need to adjust the code. */
        /* DPCT1065: Consider replacing sycl::nd_item::barrier() with sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better performance if there is no access to global memory. */
        item_ct1.barrier();
        uint32_t pa[4], pb[4];   // A of the weighted sums: heads g, g + 8's probabilities of rows c2, + 1, + 8, + 9
        split_bf16x2(*(const sycl::float2 *)(pr + g * R + c2), pa[0], pb[0]);
        split_bf16x2(*(const sycl::float2 *)(pr + (g + 8) * R + c2), pa[1],
                     pb[1]);
        split_bf16x2(*(const sycl::float2 *)(pr + g * R + c2 + 8), pa[2],
                     pb[2]);
        split_bf16x2(*(const sycl::float2 *)(pr + (g + 8) * R + c2 + 8), pa[3],
                     pb[3]);
        const float ts0 = tsc[g], ts1 = tsc[g + 8];
#pragma unroll
        for (int np = 0; np < 4; ++np) {   // n-tiles 2 np, 2 np + 1
            uint32_t b0, b1, b2, b3;
            mma_ldsm_x4_t(b0, b1, b2, b3, vb + np * 16);
            float* a0 = acc[2 * np];
            float* a1 = acc[2 * np + 1];
            a0[0] *= ts0, a0[1] *= ts0, a0[2] *= ts1, a0[3] *= ts1;
            a1[0] *= ts0, a1[1] *= ts0, a1[2] *= ts1, a1[3] *= ts1;
            mma_bf16(a0, pa, b0, b1);
            mma_bf16(a0, pb, b0, b1);
            mma_bf16(a1, pa, b2, b3);
            mma_bf16(a1, pb, b2, b3);
        }
        /* DPCT1118: SYCL group functions and algorithms must be encountered in converged control flow. You may need to adjust the code. */
        /* DPCT1065: Consider replacing sycl::nd_item::barrier() with sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better performance if there is no access to global memory. */
        item_ct1.barrier();
    }
    const float dn0 = den[g] + sycl::native::exp(sink[hb + g] - m_run[g]);
    const float dn1 =
        den[g + 8] + sycl::native::exp(sink[hb + g + 8] - m_run[g + 8]);
    float* o0 = out + ((size_t) t * heads + hb + g) * d + wp * 64 + c2;
    float* o1 = o0 + (size_t) 8 * d;
#pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
        *(sycl::float2 *)(o0 + nt * 8) =
            sycl::float2(acc[nt][0] / dn0, acc[nt][1] / dn0);
        *(sycl::float2 *)(o1 + nt * 8) =
            sycl::float2(acc[nt][2] / dn1, acc[nt][3] / dn1);
    }
#else
    (void) q, (void) win, (void) ckv, (void) sel, (void) sel_stride, (void) ar, (void) sink, (void) heads, (void) scale, (void) out;
#endif
}

// Auto generated SYCL kernel wrapper used to migration kernel function pointer.
void sparse_attn_mma_kernel_wrapper(const float *__restrict q,
                                    const uint16_t *__restrict win,
                                    const uint8_t *__restrict ckv,
                                    const int *__restrict sel, int sel_stride,
                                    AttnRows ar, const float *__restrict sink,
                                    int heads, float scale,
                                    float *__restrict out) {
    sycl::queue queue = *dpct::kernel_launcher::_que;
    unsigned int localMemSize = dpct::kernel_launcher::_local_mem_size;
    sycl::nd_range<3> nr = dpct::kernel_launcher::_nr;

    auto exp_props = sycl::ext::oneapi::experimental::properties{
        sycl::ext::oneapi::experimental::use_root_sync};
    dpct::has_capability_or_fail(queue.get_device(), {sycl::aspect::fp16});

    queue.parallel_for<dpct_kernel_name<class sparse_attn_mma_kernel_>>(
        nr, exp_props,
        [=](sycl::nd_item<3> item_ct1) [[sycl::reqd_sub_group_size(32)]] {
            sparse_attn_mma_kernel(q, win, ckv, sel, sel_stride, ar, sink,
                                   heads, scale, out);
        });
}

#endif   // !MAYA_USE_HIP

// the ring's rows are kKvFp8: E4M3 codes, a UE8M0 scale per 32 (decoded: exactly the BF16 values they were made from)
// a window buffer's row (dst) of position p: the ring's row decoded, zeros before position 0
__dpct_inline__ void ring_row_to_ext(const uint8_t *__restrict__ ring,
                                     uint16_t *__restrict__ dst, long long p,
                                     int n, int d) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    const uint8_t *row =
        ring + (size_t)(p >= 0 ? p % n : 0) * kv_row_bytes(kKvFp8, d);
#pragma unroll
    for (int e = item_ct1.get_local_id(2); e < d;
         e += item_ct1.get_local_range(2))
        dst[e] = p >= 0 ? f2bf16(e4m3_value(row[e]) * ue8m0_val(row[d + e / 32])) : (uint16_t) 0;
}
void ring_to_ext_kernel(const uint8_t* __restrict__ ring, uint16_t* __restrict__ ext, long long p0, int n,
                                   int d) {
    pdl_wait();
    pdl_trigger();
    const int r =
        sycl::ext::oneapi::this_work_item::get_nd_item<3>().get_group(2);
    ring_row_to_ext(ring, ext + (size_t) r * d, p0 - n + r, n, d);
}

// Auto generated SYCL kernel wrapper used to migration kernel function pointer.
void ring_to_ext_kernel_wrapper(const uint8_t *__restrict ring,
                                uint16_t *__restrict ext, long long p0, int n,
                                int d) {
    sycl::queue queue = *dpct::kernel_launcher::_que;
    unsigned int localMemSize = dpct::kernel_launcher::_local_mem_size;
    sycl::nd_range<3> nr = dpct::kernel_launcher::_nr;

    auto exp_props = sycl::ext::oneapi::experimental::properties{
        sycl::ext::oneapi::experimental::use_root_sync};
    dpct::has_capability_or_fail(queue.get_device(), {sycl::aspect::fp16});

    queue.parallel_for<dpct_kernel_name<class ring_to_ext_kernel_>>(
        nr, exp_props, [=](sycl::nd_item<3> item_ct1) {
            ring_to_ext_kernel(ring, ext, p0, n, d);
        });
}

// (DS4_MULTI_ATTN) block (r, k): run k's row r, into its block of the shared buffer
void ring_to_ext_runs_kernel(const RingRuns rr, uint16_t* __restrict__ ext, int n, int d) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    pdl_wait();
    pdl_trigger();
    const int r = item_ct1.get_group(2), k = item_ct1.get_group(1);
    ring_row_to_ext(rr.ring[k], ext + ((size_t) rr.e0[k] + r) * d, rr.p0[k] - n + r, n, d);
}

// Auto generated SYCL kernel wrapper used to migration kernel function pointer.
void ring_to_ext_runs_kernel_wrapper(const RingRuns rr,
                                     uint16_t *__restrict ext, int n, int d) {
    sycl::queue queue = *dpct::kernel_launcher::_que;
    unsigned int localMemSize = dpct::kernel_launcher::_local_mem_size;
    sycl::nd_range<3> nr = dpct::kernel_launcher::_nr;

    auto exp_props = sycl::ext::oneapi::experimental::properties{
        sycl::ext::oneapi::experimental::use_root_sync};
    dpct::has_capability_or_fail(queue.get_device(), {sycl::aspect::fp16});

    queue.parallel_for<dpct_kernel_name<class ring_to_ext_runs_kernel_>>(
        nr, exp_props, [=](sycl::nd_item<3> item_ct1) {
            ring_to_ext_runs_kernel(rr, ext, n, d);
        });
}

// a window row's BF16 values (FP8 roundings: each an E4M3 value times its group's power of two) as E4M3 codes at the
// smallest power-of-two scale 2^k their group fits under (max |v| <= 448 * 2^k = 1.75 * 2^(8 + k)): never above the
// rounding's own scale, so each v / 2^k is that E4M3 value times a power of two >= 1, at most 448 - an E4M3 value again.
// Row t of a window of T (src: its window buffer row), the ring's row it replaces to backup's row t first
__dpct_inline__ void ext_row_to_ring(const uint16_t *__restrict__ src,
                                     uint8_t *__restrict__ ring, long long p0,
                                     int n, int T, int t, int d,
                                     uint8_t *__restrict__ backup) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    if (T - t > n) return; // overwritten by a later row of the window anyway
    const size_t rb = kv_row_bytes(kKvFp8, d);
    uint8_t* row = ring + (size_t) ((p0 + t) % n) * rb;
    if (backup != nullptr) {
#pragma unroll
        for (size_t i = item_ct1.get_local_id(2); i < rb;
             i += item_ct1.get_local_range(2))
            backup[(size_t)t * rb + i] = row[i];
        /* DPCT1118: SYCL group functions and algorithms must be encountered in converged control flow. You may need to adjust the code. */
        /* DPCT1065: Consider replacing sycl::nd_item::barrier() with sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better performance if there is no access to global memory. */
        item_ct1.barrier();
    }
    for (int e0 = 0; e0 < d;
         e0 += item_ct1.get_local_range(
             2)) { // (d a multiple of 32: a warp's 32 values one group)
        const int e = e0 + (int)item_ct1.get_local_id(2);
        const float v = e < d ? bf16f(src[e]) : 0.0f;
        uint32_t a = sycl::bit_cast<unsigned int>(v) &
                     0x7fffffffu; // (the magnitudes' order as bits)
        /* DPCT1108: '__shfl_xor_sync' was migrated with the experimental feature masked sub_group function which may not be supported by all compilers or runtimes. You may need to adjust the code. */
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) a = sycl::max(
            a, (unsigned int)((uint32_t)
                                  dpct::experimental::permute_sub_group_by_xor(
                                      0xffffffffu,
                                      sycl::ext::oneapi::this_work_item::
                                          get_sub_group(),
                                      a, o)));
        const int k = a == 0u ? 0 : (int) (a >> 23) - 135 + ((a & 0x7fffffu) > 0x600000u ? 1 : 0);
        if (e >= d) continue;
        row[e] = (uint8_t) e4m3_code(v, k);
        if ((e & 31) == 0) row[d + e / 32] = (uint8_t) (k + 127);
    }
}
void ext_to_ring_kernel(const uint16_t* __restrict__ ext,
                                                               uint8_t* __restrict__ ring, long long p0, int n, int T,
                                                               int d, uint8_t* __restrict__ backup) {
    pdl_wait();
    pdl_trigger();
    const int t =
        sycl::ext::oneapi::this_work_item::get_nd_item<3>().get_group(2);
    ext_row_to_ring(ext + (size_t) (n + t) * d, ring, p0, n, T, t, d, backup);
}

// Auto generated SYCL kernel wrapper used to migration kernel function pointer.
void ext_to_ring_kernel_wrapper(const uint16_t *__restrict ext,
                                uint8_t *__restrict ring, long long p0, int n,
                                int T, int d, uint8_t *__restrict backup) {
    sycl::queue queue = *dpct::kernel_launcher::_que;
    unsigned int localMemSize = dpct::kernel_launcher::_local_mem_size;
    sycl::nd_range<3> nr = dpct::kernel_launcher::_nr;

    auto exp_props = sycl::ext::oneapi::experimental::properties{
        sycl::ext::oneapi::experimental::use_root_sync};

    queue.parallel_for<dpct_kernel_name<class ext_to_ring_kernel_>>(
        nr, exp_props,
        [=](sycl::nd_item<3> item_ct1) [[sycl::reqd_sub_group_size(32)]] {
            ext_to_ring_kernel(ext, ring, p0, n, T, d, backup);
        });
}

// (DS4_KV_ONE) attn_core's ring_to_ext, the window's KV rows' finish and ext_to_ring in one launch of n blocks: block r
// reads the ring's row r into ext (ring_to_ext_kernel's), and a block r < T then finishes KV row r into ext row n + r
// (finish_kernel<false>'s, f.dst) and writes that row into the ring at p0 + r (ext_to_ring_kernel's) - the slot it read
// first, so a barrier between each step; the three kernels' functions on the same rows: the same bits, two launches
// fewer
void kv_rows_kernel(uint8_t* ring, uint16_t* __restrict__ ext, long long p0, int n,
                                                           int d, float* x, int len, long long stride, Finish f, int T,
                                                           uint8_t* __restrict__ backup, float* qx = nullptr,
                                                           long long qstride = 0, Finish fq = Finish()) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    pdl_wait();
    pdl_trigger();
    const int r = item_ct1.get_group(2);
    if (r >= n) {   // (DS4_FIN_FOLD) a block past the window's: q's vector r - n, finish_kernel<false>'s code
        const long long v = r - n;
        finish_vec<false>(qx + v * qstride, len, fq, fq.rd > 0 ? fq.pos + (int) (v / fq.vpp) * fq.pos_step : 0,
                          fq.dst != nullptr ? fq.dst + v * fq.dst_stride : nullptr, v);
        return;
    }
    ring_row_to_ext(ring, ext + (size_t) r * d, p0 - n + r, n, d);
    if (r >= T) return;
    /* DPCT1065: Consider replacing sycl::nd_item::barrier() with sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better performance if there is no access to global memory. */
    item_ct1.barrier(); // (the ring's row r read before it is replaced)
    finish_vec<false>(x + (long long) r * stride, len, f, f.rd > 0 ? f.pos + (r / f.vpp) * f.pos_step : 0,
                      f.dst != nullptr ? f.dst + (long long) r * f.dst_stride : nullptr, r);
    /* DPCT1065: Consider replacing sycl::nd_item::barrier() with sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better performance if there is no access to global memory. */
    item_ct1.barrier(); // (ext row n + r written before it is read)
    ext_row_to_ring(ext + (size_t) (n + r) * d, ring, p0, n, T, r, d, backup);
}

// Auto generated SYCL kernel wrapper used to migration kernel function pointer.
void kv_rows_kernel_wrapper(uint8_t *ring, uint16_t *__restrict ext,
                            long long p0, int n, int d, float *x, int len,
                            long long stride, Finish f, int T,
                            uint8_t *__restrict backup, float *qx = nullptr,
                            long long qstride = 0, Finish fq = Finish()) {
    sycl::queue queue = *dpct::kernel_launcher::_que;
    unsigned int localMemSize = dpct::kernel_launcher::_local_mem_size;
    sycl::nd_range<3> nr = dpct::kernel_launcher::_nr;

    auto exp_props = sycl::ext::oneapi::experimental::properties{
        sycl::ext::oneapi::experimental::use_root_sync};
    dpct::has_capability_or_fail(queue.get_device(), {sycl::aspect::fp16});

    queue.parallel_for<dpct_kernel_name<class kv_rows_kernel_>>(
        nr, exp_props,
        [=](sycl::nd_item<3> item_ct1) [[sycl::reqd_sub_group_size(32)]] {
            kv_rows_kernel(ring, ext, p0, n, d, x, len, stride, f, T, backup,
                           qx, qstride, fq);
        });
}

// (DS4_MULTI_ATTN) block (t, k): run k's row t (past its rows: nothing)
void ext_to_ring_runs_kernel(const RingRuns rr, const uint16_t* __restrict__ ext,
                                                                    int n, int d) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    pdl_wait();
    pdl_trigger();
    const int t = item_ct1.get_group(2), k = item_ct1.get_group(1);
    if (t >= rr.T[k]) return;
    ext_row_to_ring(ext + ((size_t) rr.e0[k] + n + t) * d, rr.ring[k], rr.p0[k], n, rr.T[k], t, d, rr.bak[k]);
}

// Auto generated SYCL kernel wrapper used to migration kernel function pointer.
void ext_to_ring_runs_kernel_wrapper(const RingRuns rr,
                                     const uint16_t *__restrict ext, int n,
                                     int d) {
    sycl::queue queue = *dpct::kernel_launcher::_que;
    unsigned int localMemSize = dpct::kernel_launcher::_local_mem_size;
    sycl::nd_range<3> nr = dpct::kernel_launcher::_nr;

    auto exp_props = sycl::ext::oneapi::experimental::properties{
        sycl::ext::oneapi::experimental::use_root_sync};

    queue.parallel_for<dpct_kernel_name<class ext_to_ring_runs_kernel_>>(
        nr, exp_props,
        [=](sycl::nd_item<3> item_ct1) [[sycl::reqd_sub_group_size(32)]] {
            ext_to_ring_runs_kernel(rr, ext, n, d);
        });
}

void ring_restore_kernel(uint8_t* __restrict__ ring, const uint8_t* __restrict__ backup, long long p0, int n,
                                    int keep, size_t rb) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    pdl_wait();
    pdl_trigger();
    const int t = keep + item_ct1.get_group(2);
    uint8_t* row = ring + (size_t) ((p0 + t) % n) * rb;
#pragma unroll
    for (size_t i = item_ct1.get_local_id(2); i < rb;
         i += item_ct1.get_local_range(2)) row[i] = backup[(size_t)t * rb + i];
}

// Auto generated SYCL kernel wrapper used to migration kernel function pointer.
void ring_restore_kernel_wrapper(uint8_t *__restrict ring,
                                 const uint8_t *__restrict backup, long long p0,
                                 int n, int keep, size_t rb) {
    sycl::queue queue = *dpct::kernel_launcher::_que;
    unsigned int localMemSize = dpct::kernel_launcher::_local_mem_size;
    sycl::nd_range<3> nr = dpct::kernel_launcher::_nr;

    auto exp_props = sycl::ext::oneapi::experimental::properties{
        sycl::ext::oneapi::experimental::use_root_sync};

    queue.parallel_for<dpct_kernel_name<class ring_restore_kernel_>>(
        nr, exp_props, [=](sycl::nd_item<3> item_ct1) {
            ring_restore_kernel(ring, backup, p0, n, keep, rb);
        });
}

void ring_restore_batch_kernel(const RingBatch b, long long p0, int n, int keep, size_t rb) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    pdl_wait();
    pdl_trigger();
    const int t = keep + item_ct1.get_group(2), li = item_ct1.get_group(1);
    uint8_t* row = b.ring[li] + (size_t) ((p0 + t) % n) * rb;
    const uint8_t* src = b.bak[li] + (size_t) t * rb;
#pragma unroll
    for (size_t i = item_ct1.get_local_id(2); i < rb;
         i += item_ct1.get_local_range(2)) row[i] = src[i];
}

// Auto generated SYCL kernel wrapper used to migration kernel function pointer.
void ring_restore_batch_kernel_wrapper(const RingBatch b, long long p0, int n,
                                       int keep, size_t rb) {
    sycl::queue queue = *dpct::kernel_launcher::_que;
    unsigned int localMemSize = dpct::kernel_launcher::_local_mem_size;
    sycl::nd_range<3> nr = dpct::kernel_launcher::_nr;

    auto exp_props = sycl::ext::oneapi::experimental::properties{
        sycl::ext::oneapi::experimental::use_root_sync};

    queue.parallel_for<dpct_kernel_name<class ring_restore_batch_kernel_>>(
        nr, exp_props, [=](sycl::nd_item<3> item_ct1) {
            ring_restore_batch_kernel(b, p0, n, keep, rb);
        });
}

void comp_restore_batch_kernel(float* kv_state, float* score_state, const float* snap, const float* kv_in,
                               const float* score_in, int ratio, long long p0, int keep, int d) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    pdl_wait();
    pdl_trigger();
    const int R = ratio;
    for (int i = item_ct1.get_local_id(2); i < R * d;
         i += item_ct1.get_local_range(2)) {
        const int slot = i / d, e = i % d;
        float kv = snap[i], sc = snap[(size_t) R * d + i];   // (the last kept row at the slot, else the snapshot)
#pragma unroll
        for (int t = 0; t < keep; ++t)
            if ((int) ((p0 + t) % R) == slot) {
                kv = kv_in[(size_t) t * d + e];
                sc = score_in[(size_t) t * d + e];
            }
        kv_state[i] = kv;
        score_state[i] = sc;
    }
}

// Auto generated SYCL kernel wrapper used to migration kernel function pointer.
void comp_restore_batch_kernel_wrapper(const CompBatch b, long long p0,
                                       int keep, int d) {
    sycl::queue queue = *dpct::kernel_launcher::_que;
    sycl::nd_range<3> nr = dpct::kernel_launcher::_nr;

    auto exp_props = sycl::ext::oneapi::experimental::properties{
        sycl::ext::oneapi::experimental::use_root_sync};

    // the batch (2840 bytes) is past what a kernel may take as its arguments on this card (2048), and a block reads
    // only its own element of it: one launch an element, the same work in the same order (the lambda captures the
    // element's six values and not the batch: what a lambda captures is what the kernel takes)
    const sycl::range<3> one(nr.get_local_range());
    for (int li = 0; li < b.n; ++li) {
        float* const kv_state = b.kv_state[li];
        float* const score_state = b.score_state[li];
        const float* const snap = b.snap[li], * const kv_in = b.kv[li], * const score_in = b.score[li];
        const int ratio = b.ratio[li];
        queue.parallel_for<dpct_kernel_name<class comp_restore_batch_kernel_>>(
            sycl::nd_range<3>(one, one), exp_props,
            [=](sycl::nd_item<3> item_ct1) {
                comp_restore_batch_kernel(kv_state, score_state, snap, kv_in, score_in, ratio, p0, keep, d);
            });
    }
}

void hc_mean_kernel(const float* __restrict__ h, int hc, int dim, float* __restrict__ out,
                               long long out_stride) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    pdl_wait();
    pdl_trigger();
    const int e = item_ct1.get_group(2) * item_ct1.get_local_range(2) +
                  item_ct1.get_local_id(2),
              t = item_ct1.get_group(1);
    if (e >= dim) return;
    float a = 0.0f;
#pragma unroll
    for (int s = 0; s < hc; ++s) a += h[((size_t)t * hc + s) * dim + e];
    out[(long long) t * out_stride + e] = a / (float) hc;
}

// Auto generated SYCL kernel wrapper used to migration kernel function pointer.
void hc_mean_kernel_wrapper(const float *__restrict h, int hc, int dim,
                            float *__restrict out, long long out_stride) {
    sycl::queue queue = *dpct::kernel_launcher::_que;
    unsigned int localMemSize = dpct::kernel_launcher::_local_mem_size;
    sycl::nd_range<3> nr = dpct::kernel_launcher::_nr;

    auto exp_props = sycl::ext::oneapi::experimental::properties{
        sycl::ext::oneapi::experimental::use_root_sync};

    queue.parallel_for<dpct_kernel_name<class hc_mean_kernel_>>(
        nr, exp_props, [=](sycl::nd_item<3> item_ct1) {
            hc_mean_kernel(h, hc, dim, out, out_stride);
        });
}

void iota_rows_kernel(int* out, int n, int stride) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    pdl_wait();
    pdl_trigger();
    const int t = item_ct1.get_group(2);
#pragma unroll
    for (int i = item_ct1.get_local_id(2); i < n;
         i += item_ct1.get_local_range(2)) out[(size_t)t * stride + i] = i;
}

// Auto generated SYCL kernel wrapper used to migration kernel function pointer.
void iota_rows_kernel_wrapper(int *out, int n, int stride) {
    sycl::queue queue = *dpct::kernel_launcher::_que;
    unsigned int localMemSize = dpct::kernel_launcher::_local_mem_size;
    sycl::nd_range<3> nr = dpct::kernel_launcher::_nr;

    auto exp_props = sycl::ext::oneapi::experimental::properties{
        sycl::ext::oneapi::experimental::use_root_sync};

    queue.parallel_for<dpct_kernel_name<class iota_rows_kernel_>>(
        nr, exp_props, [=](sycl::nd_item<3> item_ct1) {
            iota_rows_kernel(out, n, stride);
        });
}

void iota_rows_at_kernel(int* out, IotaRows r, int stride) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    pdl_wait();
    pdl_trigger();
    const int t = item_ct1.get_group(2);
#pragma unroll
    for (int i = item_ct1.get_local_id(2); i < r.n[t];
         i += item_ct1.get_local_range(2))
        out[(size_t)t * stride + i] = r.base[t] + i;
}

// Auto generated SYCL kernel wrapper used to migration kernel function pointer.
void iota_rows_at_kernel_wrapper(int *out, IotaRows r, int stride) {
    sycl::queue queue = *dpct::kernel_launcher::_que;
    unsigned int localMemSize = dpct::kernel_launcher::_local_mem_size;
    sycl::nd_range<3> nr = dpct::kernel_launcher::_nr;

    auto exp_props = sycl::ext::oneapi::experimental::properties{
        sycl::ext::oneapi::experimental::use_root_sync};

    queue.parallel_for<dpct_kernel_name<class iota_rows_at_kernel_>>(
        nr, exp_props, [=](sycl::nd_item<3> item_ct1) {
            iota_rows_at_kernel(out, r, stride);
        });
}

// a warp a vocabulary row: E[*tok] (shared memory) . H[v]
void markov_kernel(float* __restrict__ logits, const uint16_t* __restrict__ E,
                                                          const uint16_t* __restrict__ H, const int* __restrict__ tok,
                                                          int V, int R,
                                                          uint8_t *dpct_local) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    pdl_wait();
    pdl_trigger();
    auto er = (float *)dpct_local;
    const uint16_t* erow = E + (size_t) (*tok) * R;
#pragma unroll
    for (int i = item_ct1.get_local_id(2); i < R;
         i += item_ct1.get_local_range(2)) er[i] = bf16f(erow[i]);
    /* DPCT1065: Consider replacing sycl::nd_item::barrier() with sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better performance if there is no access to global memory. */
    item_ct1.barrier();
    const int lane = item_ct1.get_local_id(2) & 31;
    const int v = item_ct1.get_group(2) * (kThreads / 32) +
                  (item_ct1.get_local_id(2) >> 5);
    if (v >= V) return;
    const uint16_t* hr = H + (size_t) v * R;
    float a = 0.0f;
    for (int c = lane * 8; c < R; c += 32 * 8) {
        const sycl::uint4 q = *(const sycl::uint4 *)(hr + c);
        const sycl::half2 *hp = (const sycl::half2 *)&q;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const sycl::float2 f =
                hp[i].template convert<float, sycl::rounding_mode::automatic>();
            a += f.x() * er[c + 2 * i] + f.y() * er[c + 2 * i + 1];
        }
    }
    a = warp_sum(a);
    if (lane == 0) logits[v] += a;
}

// Auto generated SYCL kernel wrapper used to migration kernel function pointer.
void markov_kernel_wrapper(float *__restrict logits,
                           const uint16_t *__restrict E,
                           const uint16_t *__restrict H,
                           const int *__restrict tok, int V, int R) {
    sycl::queue queue = *dpct::kernel_launcher::_que;
    unsigned int localMemSize = dpct::kernel_launcher::_local_mem_size;
    sycl::nd_range<3> nr = dpct::kernel_launcher::_nr;

    auto exp_props = sycl::ext::oneapi::experimental::properties{
        sycl::ext::oneapi::experimental::use_root_sync};
    dpct::has_capability_or_fail(queue.get_device(), {sycl::aspect::fp16});

    queue.submit([&](sycl::handler &cgh) {
        sycl::local_accessor<uint8_t, 1> dpct_local_acc_ct1(
            sycl::range(localMemSize), cgh);

        cgh.parallel_for<dpct_kernel_name<class markov_kernel_>>(
            nr, exp_props,
            [=](sycl::nd_item<3> item_ct1) [[sycl::reqd_sub_group_size(32)]] {
                markov_kernel(logits, E, H, tok, V, R,
                              dpct_local_acc_ct1
                                  .get_multi_ptr<sycl::access::decorated::no>()
                                  .get());
            });
    });
}

// (DS4_MARKOV_Q8) the same bias from the markov head as Q8_0 blocks (ds4_markov_q8.hpp: 34 bytes, an F16 scale and 32
// int8; a row R / 32 blocks, only 2-byte aligned): lane l takes values 8 l .. 8 l + 7 of each 256, a quarter of one
// block - its 8 codes against E's row in F32, then times the block's scale.  Half the bytes markov_kernel reads; the
// sums differ from the F16 head's by the quantisation (the drafts may change, the verified tokens do not).  One row's
// code for markov_q8_kernel and markov_share_q8_kernel, so a head group's shares give the whole rows' bits
__dpct_inline__ float markov_row_q8(const uint8_t *__restrict__ hr,
                                    const float *er, int R, int lane) {
    float a = 0.0f;
    for (int c = lane * 8; c < R; c += 32 * 8) {
        const uint8_t* blk = hr + (size_t) (c >> 5) * 34;
        const float d =
            sycl::vec<sycl::half, 1>(sycl::bit_cast<sycl::half, unsigned short>(
                                         *(const uint16_t *)blk))
                .convert<float, sycl::rounding_mode::automatic>()[0];
        const uint16_t* q = (const uint16_t*) (blk + 2 + (c & 31));
        float t = 0.0f;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint16_t v = q[i];
            t = sycl::fma((float)(int8_t)(v & 0xffu), (float)(er[c + 2 * i]),
                          t);
            t = sycl::fma((float)(int8_t)(v >> 8), (float)(er[c + 2 * i + 1]),
                          t);
        }
        a = sycl::fma((float)d, t, a);
    }
    return warp_sum(a);
}
void markov_q8_kernel(float* __restrict__ logits, const uint16_t* __restrict__ E,
                                                             const uint8_t* __restrict__ Hq,
                                                             const int* __restrict__ tok, int V, int R,
                                                             uint8_t *dpct_local) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    pdl_wait();
    pdl_trigger();
    auto er = (float *)dpct_local;
    const uint16_t* erow = E + (size_t) (*tok) * R;
#pragma unroll
    for (int i = item_ct1.get_local_id(2); i < R;
         i += item_ct1.get_local_range(2)) er[i] = bf16f(erow[i]);
    /* DPCT1065: Consider replacing sycl::nd_item::barrier() with sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better performance if there is no access to global memory. */
    item_ct1.barrier();
    const int lane = item_ct1.get_local_id(2) & 31;
    const int v = item_ct1.get_group(2) * (kThreads / 32) +
                  (item_ct1.get_local_id(2) >> 5);
    if (v >= V) return;
    const float a = markov_row_q8(Hq + (size_t) v * (size_t) (R / 32) * 34, er, R, lane);
    if (lane == 0) logits[v] += a;
}

// Auto generated SYCL kernel wrapper used to migration kernel function pointer.
void markov_q8_kernel_wrapper(float *__restrict logits,
                              const uint16_t *__restrict E,
                              const uint8_t *__restrict Hq,
                              const int *__restrict tok, int V, int R) {
    sycl::queue queue = *dpct::kernel_launcher::_que;
    unsigned int localMemSize = dpct::kernel_launcher::_local_mem_size;
    sycl::nd_range<3> nr = dpct::kernel_launcher::_nr;

    auto exp_props = sycl::ext::oneapi::experimental::properties{
        sycl::ext::oneapi::experimental::use_root_sync};

    queue.submit([&](sycl::handler &cgh) {
        sycl::local_accessor<uint8_t, 1> dpct_local_acc_ct1(
            sycl::range(localMemSize), cgh);

        cgh.parallel_for<dpct_kernel_name<class markov_q8_kernel_>>(
            nr, exp_props,
            [=](sycl::nd_item<3> item_ct1) [[sycl::reqd_sub_group_size(32)]] {
                markov_q8_kernel(
                    logits, E, Hq, tok, V, R,
                    dpct_local_acc_ct1
                        .get_multi_ptr<sycl::access::decorated::no>()
                        .get());
            });
    });
}

// ---------------------------------------------------------------- the markov bias over a head group (markov_share)
// a member's rows [v0, v0 + vn) of the bias (markov_kernel's sums, the prev token's E row already on the device, BF16)
void markov_share_kernel(float* __restrict__ logits,
                                                                const uint16_t* __restrict__ H,
                                                                const uint16_t* __restrict__ erow, int vn, int R,
                                                                uint8_t *dpct_local) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    pdl_wait();
    pdl_trigger();
    auto er = (float *)dpct_local;
#pragma unroll
    for (int i = item_ct1.get_local_id(2); i < R;
         i += item_ct1.get_local_range(2)) er[i] = bf16f(erow[i]);
    /* DPCT1065: Consider replacing sycl::nd_item::barrier() with sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better performance if there is no access to global memory. */
    item_ct1.barrier();
    const int lane = item_ct1.get_local_id(2) & 31;
    const int v = item_ct1.get_group(2) * (kThreads / 32) +
                  (item_ct1.get_local_id(2) >> 5);
    if (v >= vn) return;
    const uint16_t* hr = H + (size_t) v * R;
    float a = 0.0f;
    for (int c = lane * 8; c < R; c += 32 * 8) {
        const sycl::uint4 q = *(const sycl::uint4 *)(hr + c);
        const sycl::half2 *hp = (const sycl::half2 *)&q;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const sycl::float2 f =
                hp[i].template convert<float, sycl::rounding_mode::automatic>();
            a += f.x() * er[c + 2 * i] + f.y() * er[c + 2 * i + 1];
        }
    }
    a = warp_sum(a);
    if (lane == 0) logits[v] += a;
}

// Auto generated SYCL kernel wrapper used to migration kernel function pointer.
void markov_share_kernel_wrapper(float *__restrict logits,
                                 const uint16_t *__restrict H,
                                 const uint16_t *__restrict erow, int vn,
                                 int R) {
    sycl::queue queue = *dpct::kernel_launcher::_que;
    unsigned int localMemSize = dpct::kernel_launcher::_local_mem_size;
    sycl::nd_range<3> nr = dpct::kernel_launcher::_nr;

    auto exp_props = sycl::ext::oneapi::experimental::properties{
        sycl::ext::oneapi::experimental::use_root_sync};
    dpct::has_capability_or_fail(queue.get_device(), {sycl::aspect::fp16});

    queue.submit([&](sycl::handler &cgh) {
        sycl::local_accessor<uint8_t, 1> dpct_local_acc_ct1(
            sycl::range(localMemSize), cgh);

        cgh.parallel_for<dpct_kernel_name<class markov_share_kernel_>>(
            nr, exp_props,
            [=](sycl::nd_item<3> item_ct1) [[sycl::reqd_sub_group_size(32)]] {
                markov_share_kernel(
                    logits, H, erow, vn, R,
                    dpct_local_acc_ct1
                        .get_multi_ptr<sycl::access::decorated::no>()
                        .get());
            });
    });
}

// (DS4_MARKOV_Q8) a member's rows of the bias from its rows of the Q8_0 head (markov_q8_kernel's sums)
void markov_share_q8_kernel(float* __restrict__ logits,
                                                                   const uint8_t* __restrict__ Hq,
                                                                   const uint16_t* __restrict__ erow, int vn, int R,
                                                                   uint8_t *dpct_local) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    pdl_wait();
    pdl_trigger();
    auto er = (float *)dpct_local;
#pragma unroll
    for (int i = item_ct1.get_local_id(2); i < R;
         i += item_ct1.get_local_range(2)) er[i] = bf16f(erow[i]);
    /* DPCT1065: Consider replacing sycl::nd_item::barrier() with sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better performance if there is no access to global memory. */
    item_ct1.barrier();
    const int lane = item_ct1.get_local_id(2) & 31;
    const int v = item_ct1.get_group(2) * (kThreads / 32) +
                  (item_ct1.get_local_id(2) >> 5);
    if (v >= vn) return;
    const float a = markov_row_q8(Hq + (size_t) v * (size_t) (R / 32) * 34, er, R, lane);
    if (lane == 0) logits[v] += a;
}

// Auto generated SYCL kernel wrapper used to migration kernel function pointer.
void markov_share_q8_kernel_wrapper(float *__restrict logits,
                                    const uint8_t *__restrict Hq,
                                    const uint16_t *__restrict erow, int vn,
                                    int R) {
    sycl::queue queue = *dpct::kernel_launcher::_que;
    unsigned int localMemSize = dpct::kernel_launcher::_local_mem_size;
    sycl::nd_range<3> nr = dpct::kernel_launcher::_nr;

    auto exp_props = sycl::ext::oneapi::experimental::properties{
        sycl::ext::oneapi::experimental::use_root_sync};

    queue.submit([&](sycl::handler &cgh) {
        sycl::local_accessor<uint8_t, 1> dpct_local_acc_ct1(
            sycl::range(localMemSize), cgh);

        cgh.parallel_for<dpct_kernel_name<class markov_share_q8_kernel_>>(
            nr, exp_props,
            [=](sycl::nd_item<3> item_ct1) [[sycl::reqd_sub_group_size(32)]] {
                markov_share_q8_kernel(
                    logits, Hq, erow, vn, R,
                    dpct_local_acc_ct1
                        .get_multi_ptr<sycl::access::decorated::no>()
                        .get());
            });
    });
}

// the share's argmax (the greedy sampler's rule: the larger value, on a tie the lower index) -> slot {value, v0 + i,
// seq}, the seq last
void argmax_share_kernel(const float* __restrict__ row, int vn, int v0,
                                                           unsigned* slot, unsigned seq) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    pdl_wait();
    pdl_trigger();
    auto &sv = *sycl::ext::oneapi::group_local_memory_for_overwrite<float[32]>(
        sycl::ext::oneapi::this_work_item::get_work_group<3>());
    auto &si = *sycl::ext::oneapi::group_local_memory_for_overwrite<int[32]>(
        sycl::ext::oneapi::this_work_item::get_work_group<3>());
    float bv = sycl::bit_cast<float, int>(0xff800000);
    int bi = 0x7fffffff;
    for (int i = item_ct1.get_local_id(2); i < vn;
         i += item_ct1.get_local_range(2)) {
        const float x = row[i];
        if (x > bv) bv = x, bi = i;   // (ascending: the lowest index of a tie stays)
    }
    for (int o = 16; o > 0; o >>= 1) {
        /* DPCT1108: '__shfl_xor_sync' was migrated with the experimental feature masked sub_group function which may not be supported by all compilers or runtimes. You may need to adjust the code. */
        const float ov = dpct::experimental::permute_sub_group_by_xor(
            0xffffffffu, sycl::ext::oneapi::this_work_item::get_sub_group(), bv,
            o);
        /* DPCT1108: '__shfl_xor_sync' was migrated with the experimental feature masked sub_group function which may not be supported by all compilers or runtimes. You may need to adjust the code. */
        const int oi = dpct::experimental::permute_sub_group_by_xor(
            0xffffffffu, sycl::ext::oneapi::this_work_item::get_sub_group(), bi,
            o);
        if (ov > bv || (ov == bv && oi < bi)) bv = ov, bi = oi;
    }
    if ((item_ct1.get_local_id(2) & 31) == 0)
        sv[item_ct1.get_local_id(2) >> 5] = bv,
                                       si[item_ct1.get_local_id(2) >> 5] = bi;
    item_ct1.barrier(sycl::access::fence_space::local_space);
    if (item_ct1.get_local_id(2) == 0) {
#pragma unroll
        for (int w = 1; w < (int)(item_ct1.get_local_range(2) >> 5); ++w)
            if (sv[w] > bv || (sv[w] == bv && si[w] < bi)) bv = sv[w], bi = si[w];
        slot[0] = sycl::bit_cast<unsigned int>(bv);
        slot[1] = (unsigned) (v0 + (bi == 0x7fffffff ? 0 : bi));
        /* DPCT1078: Consider replacing memory_order::acq_rel with memory_order::seq_cst for correctness if strong memory order restrictions are needed. */
        sycl::atomic_fence(sycl::memory_order::acq_rel,
                           sycl::memory_scope::system);
        maya::gpuport::dev_store((unsigned *)(slot + 2), seq);
    }
}

// Auto generated SYCL kernel wrapper used to migration kernel function pointer.
void argmax_share_kernel_wrapper(const float *__restrict row, int vn, int v0,
                                 unsigned int *slot, unsigned int seq) {
    sycl::queue queue = *dpct::kernel_launcher::_que;
    unsigned int localMemSize = dpct::kernel_launcher::_local_mem_size;
    sycl::nd_range<3> nr = dpct::kernel_launcher::_nr;

    auto exp_props = sycl::ext::oneapi::experimental::properties{
        sycl::ext::oneapi::experimental::use_root_sync};

    queue.parallel_for<dpct_kernel_name<class argmax_share_kernel_>>(
        nr, exp_props,
        [=](sycl::nd_item<3> item_ct1) [[sycl::reqd_sub_group_size(32)]] {
            argmax_share_kernel(row, vn, v0, slot, seq);
        });
}

// every member's share argmax of this step (slots nm apart) -> the global one into *tok, and its E row (host-mapped
// BF16 [V][R]) into erow for the next step's bias
void markov_pick_kernel(const unsigned* slots, int nm, unsigned seq, int* tok, const uint16_t* E,
                                   uint16_t* erow, int R) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    pdl_wait();
    auto &pick = *sycl::ext::oneapi::group_local_memory_for_overwrite<int>(
        sycl::ext::oneapi::this_work_item::get_work_group<3>());
    auto &sv = *sycl::ext::oneapi::group_local_memory_for_overwrite<float[256]>(
        sycl::ext::oneapi::this_work_item::get_work_group<3>());
    auto &si = *sycl::ext::oneapi::group_local_memory_for_overwrite<int[256]>(
        sycl::ext::oneapi::this_work_item::get_work_group<3>());
    if ((int)item_ct1.get_local_id(2) <
        nm) { // (each member's slot read by a thread of its own: host memory, a
              // PCIe round trip each)
        while (
            (int)(maya::gpuport::dev_load((const unsigned *)(slots + (size_t)item_ct1.get_local_id(2) * 4 + 2)) -
                  seq) < 0) {
#if defined(DPCT_COMPATIBILITY_TEMP) && DPCT_COMPATIBILITY_TEMP >= 700
            /* DPCT1008: __nanosleep function is not defined in SYCL. This is a hardware-specific feature. Consult with your hardware vendor to find a replacement. */
            __nanosleep(32);
#endif
        }
        sv[item_ct1.get_local_id(2)] = sycl::bit_cast<float>(
            maya::gpuport::dev_load((const unsigned *)(slots +
                                         (size_t)item_ct1.get_local_id(2) * 4)));
        si[item_ct1.get_local_id(2)] = (int)maya::gpuport::dev_load((const unsigned *)(slots +
                                       (size_t)item_ct1.get_local_id(2) * 4 +
                                       1));
    }
    item_ct1.barrier(sycl::access::fence_space::local_space);
    pdl_trigger();   // (after the spin, as wait_seq_kernel's)
    if (item_ct1.get_local_id(2) == 0) {
        float bv = sycl::bit_cast<float, int>(0xff800000);
        int bi = 0x7fffffff;
        for (int m = 0; m < nm; ++m) {   // (members in vocabulary order: a tie keeps the lower index)
            const float v = sv[m];
            const int i = si[m];
            if (v > bv || (v == bv && i < bi)) bv = v, bi = i;
        }
        pick = bi;
        *tok = bi;
    }
    item_ct1.barrier(sycl::access::fence_space::local_space);
#if defined(MAYA_USE_HIP)   // (E is fixed once loaded: a plain load is as fresh)
    for (int i = threadIdx.x; i < R; i += blockDim.x) erow[i] = E[(size_t) pick * R + i];
#else
    /* DPCT1098: The '*' expression is used instead of the __ldcv call. These two expressions do not provide the exact same functionality. Check the generated code for potential precision and/or performance issues. */
#pragma unroll
    for (int i = item_ct1.get_local_id(2); i < R;
         i += item_ct1.get_local_range(2))
        erow[i] = *(E + (size_t)pick * R + i);
#endif
}

// Auto generated SYCL kernel wrapper used to migration kernel function pointer.
void markov_pick_kernel_wrapper(const unsigned int *slots, int nm,
                                unsigned int seq, int *tok, const uint16_t *E,
                                uint16_t *erow, int R) {
    sycl::queue queue = *dpct::kernel_launcher::_que;
    unsigned int localMemSize = dpct::kernel_launcher::_local_mem_size;
    sycl::nd_range<3> nr = dpct::kernel_launcher::_nr;

    auto exp_props = sycl::ext::oneapi::experimental::properties{
        sycl::ext::oneapi::experimental::use_root_sync};

    queue.parallel_for<dpct_kernel_name<class markov_pick_kernel_>>(
        nr, exp_props, [=](sycl::nd_item<3> item_ct1) {
            markov_pick_kernel(slots, nm, seq, tok, E, erow, R);
        });
}

void confidence_kernel(const float* __restrict__ x, const uint16_t* __restrict__ E,
                                                          const int* __restrict__ tok, const float* __restrict__ w,
                                                          int dim, int R, float* __restrict__ out) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    pdl_wait();
    pdl_trigger();
    const int t = item_ct1.get_group(2);
    const float* xt = x + (size_t) t * dim;
    const uint16_t* er = E + (size_t) tok[t] * R;
    float a = 0.0f;
#pragma unroll
    for (int i = item_ct1.get_local_id(2); i < dim + R;
         i += item_ct1.get_local_range(2)) a +=
        w[i] * (i < dim ? xt[i] : bf16f(er[i - dim]));
    a = block_sum(a);
    if (item_ct1.get_local_id(2) == 0) out[t] =
        1.0f / (1.0f + sycl::native::exp(-a));
}

// Auto generated SYCL kernel wrapper used to migration kernel function pointer.
void confidence_kernel_wrapper(const float *__restrict x,
                               const uint16_t *__restrict E,
                               const int *__restrict tok,
                               const float *__restrict w, int dim, int R,
                               float *__restrict out) {
    sycl::queue queue = *dpct::kernel_launcher::_que;
    unsigned int localMemSize = dpct::kernel_launcher::_local_mem_size;
    sycl::nd_range<3> nr = dpct::kernel_launcher::_nr;

    auto exp_props = sycl::ext::oneapi::experimental::properties{
        sycl::ext::oneapi::experimental::use_root_sync};

    queue.parallel_for<dpct_kernel_name<class confidence_kernel_>>(
        nr, exp_props,
        [=](sycl::nd_item<3> item_ct1) [[sycl::reqd_sub_group_size(32)]] {
            confidence_kernel(x, E, tok, w, dim, R, out);
        });
}

// ---------------------------------------------------------------- engram
void engram_dequant_kernel(const uint8_t* __restrict__ rows, const uint8_t* __restrict__ scales, int hd,
                                      float* __restrict__ out, int fmt) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    pdl_wait();
    pdl_trigger();
    const int r = item_ct1.get_group(2);
    if (fmt != 0) {   // (ggml Q6_K / IQ4_NL / Q5_K blocks at the row's start: eg_block_value)
#pragma unroll
        for (int e = item_ct1.get_local_id(2); e < hd;
             e += item_ct1.get_local_range(2))
            out[(size_t) r * hd + e] = eg_block_value(rows + (size_t) r * hd, e, fmt);
        return;
    }
    for (int e = item_ct1.get_local_id(2); e < hd;
         e += item_ct1.get_local_range(2)) {
        const float hv = e4m3_value(rows[(size_t) r * hd + e]);
        const uint8_t sb = scales[(size_t) r * (hd / 32) + e / 32];
        const float s =
            sb == 0xffu ? sycl::bit_cast<float>(0x7fc00000)
                        : (sb == 0 ? 5.877471754111438e-39f
                                   : sycl::bit_cast<float>((uint32_t)sb << 23));
        out[(size_t) r * hd + e] = hv * s;
    }
}

// Auto generated SYCL kernel wrapper used to migration kernel function pointer.
void engram_dequant_kernel_wrapper(const uint8_t *__restrict rows,
                                   const uint8_t *__restrict scales, int hd,
                                   float *__restrict out, int fmt) {
    sycl::queue queue = *dpct::kernel_launcher::_que;
    unsigned int localMemSize = dpct::kernel_launcher::_local_mem_size;
    sycl::nd_range<3> nr = dpct::kernel_launcher::_nr;

    auto exp_props = sycl::ext::oneapi::experimental::properties{
        sycl::ext::oneapi::experimental::use_root_sync};
    dpct::has_capability_or_fail(queue.get_device(), {sycl::aspect::fp16});

    queue.parallel_for<dpct_kernel_name<class engram_dequant_kernel_>>(
        nr, exp_props, [=](sycl::nd_item<3> item_ct1) {
            engram_dequant_kernel(rows, scales, hd, out, fmt);
        });
}

void engram_gate_kernel(float* __restrict__ h, const float* __restrict__ kv,
                                                           const float* __restrict__ w, int hc, int dim, float eps) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    pdl_wait();
    pdl_trigger();
    const int k = item_ct1.get_group(2), t = item_ct1.get_group(1);
    float* hk = h + ((size_t) t * hc + k) * dim;
    const float* kvt = kv + (size_t) t * (hc + 1) * dim;
    const float* key = kvt + (size_t) k * dim;
    const float* val = kvt + (size_t) hc * dim;
    const float* wk = w + (size_t) k * dim;
    float sh = 0.0f, sk = 0.0f, sd = 0.0f;
    for (int e = item_ct1.get_local_id(2); e < dim;
         e += item_ct1.get_local_range(2)) {
        const float hv = hk[e], kv_ = key[e];
        sh += hv * hv;
        sk += kv_ * kv_;
        sd += hv * wk[e] * kv_;
    }
    sh = block_sum(sh);
    sk = block_sum(sk);
    sd = block_sum(sd);
    const float rstd =
        sycl::rsqrt(sh / (float)dim + eps) * sycl::rsqrt(sk / (float)dim + eps);
    const float dot = sd * rstd * sycl::rsqrt((float)dim);
    const float sq = sycl::copysign(
        sycl::sqrt(sycl::fmax(sycl::fabs(dot), 1e-6f)), (float)dot);
    const float gate = 1.0f / (1.0f + sycl::native::exp(-sq));
#pragma unroll
    for (int e = item_ct1.get_local_id(2); e < dim;
         e += item_ct1.get_local_range(2)) hk[e] = hk[e] + gate * val[e];
}

// Auto generated SYCL kernel wrapper used to migration kernel function pointer.
void engram_gate_kernel_wrapper(float *__restrict h, const float *__restrict kv,
                                const float *__restrict w, int hc, int dim,
                                float eps) {
    sycl::queue queue = *dpct::kernel_launcher::_que;
    unsigned int localMemSize = dpct::kernel_launcher::_local_mem_size;
    sycl::nd_range<3> nr = dpct::kernel_launcher::_nr;

    auto exp_props = sycl::ext::oneapi::experimental::properties{
        sycl::ext::oneapi::experimental::use_root_sync};

    queue.parallel_for<dpct_kernel_name<class engram_gate_kernel_>>(
        nr, exp_props,
        [=](sycl::nd_item<3> item_ct1) [[sycl::reqd_sub_group_size(32)]] {
            engram_gate_kernel(h, kv, w, hc, dim, eps);
        });
}

void gather_kernel(const float* __restrict__ x, Gather g, int cols, float* __restrict__ out) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    pdl_wait();
    pdl_trigger();
    const int r = item_ct1.get_group(1);
    const int c = item_ct1.get_group(2) * item_ct1.get_local_range(2) +
                  item_ct1.get_local_id(2);
    if (c < cols) out[(size_t) r * cols + c] = x[(size_t) g.src[r] * cols + c];
}

// Auto generated SYCL kernel wrapper used to migration kernel function pointer.
void gather_kernel_wrapper(const float *__restrict x, Gather g, int cols,
                           float *__restrict out) {
    sycl::queue queue = *dpct::kernel_launcher::_que;
    unsigned int localMemSize = dpct::kernel_launcher::_local_mem_size;
    sycl::nd_range<3> nr = dpct::kernel_launcher::_nr;

    auto exp_props = sycl::ext::oneapi::experimental::properties{
        sycl::ext::oneapi::experimental::use_root_sync};

    queue.parallel_for<dpct_kernel_name<class gather_kernel_>>(
        nr, exp_props, [=](sycl::nd_item<3> item_ct1) {
            gather_kernel(x, g, cols, out);
        });
}

// bytes [col0, col0 + width) of each row of a matrix `pitch` bytes a row, side by side into out (`width` bytes a row) -
// a byte at a time: any alignment (a GGUF type's blocks of 110 or 98 bytes)
void gather_cols_kernel(const uint8_t* __restrict__ src, size_t pitch, size_t col0, size_t width,
                                   uint8_t* __restrict__ out) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    pdl_wait();
    pdl_trigger();
    const size_t r = item_ct1.get_group(1);
#pragma unroll
    for (size_t i =
             (size_t)item_ct1.get_group(2) * item_ct1.get_local_range(2) +
             item_ct1.get_local_id(2);
         i < width;
         i += (size_t)item_ct1.get_group_range(2) * item_ct1.get_local_range(2))
        out[r * width + i] = src[r * pitch + col0 + i];
}

// Auto generated SYCL kernel wrapper used to migration kernel function pointer.
void gather_cols_kernel_wrapper(const uint8_t *__restrict src, size_t pitch,
                                size_t col0, size_t width,
                                uint8_t *__restrict out) {
    sycl::queue queue = *dpct::kernel_launcher::_que;
    unsigned int localMemSize = dpct::kernel_launcher::_local_mem_size;
    sycl::nd_range<3> nr = dpct::kernel_launcher::_nr;

    auto exp_props = sycl::ext::oneapi::experimental::properties{
        sycl::ext::oneapi::experimental::use_root_sync};

    queue.parallel_for<dpct_kernel_name<class gather_cols_kernel_>>(
        nr, exp_props, [=](sycl::nd_item<3> item_ct1) {
            gather_cols_kernel(src, pitch, col0, width, out);
        });
}

void combine_kernel(const float* __restrict__ ed, const float* __restrict__ cpu,
                               const float* __restrict__ sh, Combine cm, int dim, float* __restrict__ out) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    pdl_wait();
    pdl_trigger();
    const int e = item_ct1.get_group(2) * item_ct1.get_local_range(2) +
                  item_ct1.get_local_id(2),
              t = item_ct1.get_group(1);
    if (e >= dim) return;
    float a = 0.0f;
#pragma unroll
    for (int j = 0; j < cm.n[t]; ++j) a +=
        cm.w[t][j] * ed[(size_t)cm.row[t][j] * dim + e];
    if (cpu != nullptr && cm.cpu[t]) a += cpu[(size_t) t * dim + e];
    if (sh != nullptr) a += sh[(size_t) t * dim + e];
    out[(size_t) t * dim + e] = a;
}

// Auto generated SYCL kernel wrapper used to migration kernel function pointer.
void combine_kernel_wrapper(const float *__restrict ed,
                            const float *__restrict cpu,
                            const float *__restrict sh, Combine cm, int dim,
                            float *__restrict out) {
    sycl::queue queue = *dpct::kernel_launcher::_que;
    unsigned int localMemSize = dpct::kernel_launcher::_local_mem_size;
    sycl::nd_range<3> nr = dpct::kernel_launcher::_nr;

    auto exp_props = sycl::ext::oneapi::experimental::properties{
        sycl::ext::oneapi::experimental::use_root_sync};

    queue.parallel_for<dpct_kernel_name<class combine_kernel_>>(
        nr, exp_props, [=](sycl::nd_item<3> item_ct1) {
            combine_kernel(ed, cpu, sh, cm, dim, out);
        });
}

// MAYA_DS4_RESIDENT_SKIP_W / _TOPK (CHANGES THE ANSWERS - Turbo; 0 = off): which of a token's k routed experts the
// decode keeps, wherever they live (VRAM too).  Rank = the weight order (sc, ties by pick order).  Dropped: a pick whose
// share of the route's weights is below rs_w, or whose rank is >= rs_k (rs_k > 0); the top-1 is always kept.  The kept
// weights are renormalised (DeepSeek's route weights sum to route_scale).  keep: the bit of each kept pick.
__dpct_inline__ unsigned route_keep(const float *sc, const int *pick, int k,
                                    float s, float rs_w, int rs_k,
                                    float &s_keep) {
    unsigned m = (k >= 32) ? 0xffffffffu : ((1u << k) - 1u);
    s_keep = s;
    if ((rs_w <= 0.0f && rs_k <= 0) || k < 2) return m;
    m = 0u;
    float sk = 0.0f;
    for (int r = 0; r < k; ++r) {
        const float v = sc[pick[r]];
        int rank = 0;
        for (int q = 0; q < k; ++q) {
            const float u = sc[pick[q]];
            rank += (q != r) && (u > v || (u == v && q < r));
        }
        const bool keep = rank == 0 || ((rs_k <= 0 || rank < rs_k) && !(rs_w > 0.0f && v < rs_w * s));
        if (keep) m |= 1u << r, sk += v;
    }
    s_keep = sk;
    return m;
}

// DS4_ROUTE_PRIOR (CHANGES THE ANSWERS; 0 = off, the kernel as it was): an expert vram[] holds (this GPU's VRAM table,
// the one plan_ptr is made from) gains `prior` on the biased score its pick is taken from - sqrt(softplus(logit)) +
// bias - so a near tie goes to the resident expert and fewer picks reach the CPU lane.  The weights stay the router's:
// sc of the picked experts, normalised over them to route_scale as before
void route_publish_kernel(const float* __restrict__ logits,
                                                            const float* __restrict__ bias, int n, int k,
                                                            float route_scale, const unsigned long long* __restrict__ vram,
                                                            const float* __restrict__ x, int dim, int* idx, float* w,
                                                            unsigned long long* plan_ptr, Req* req,
                                                            const float* __restrict__ bias_vl, unsigned vl,
                                                            int* cpu_any, float rs_w, int rs_k,
                                                            unsigned* count, float prior) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    pdl_wait();
    pdl_trigger();
    auto &sc =
        *sycl::ext::oneapi::group_local_memory_for_overwrite<float[1024]>(
            sycl::ext::oneapi::this_work_item::get_work_group<3>());
    auto &bs =
        *sycl::ext::oneapi::group_local_memory_for_overwrite<float[1024]>(
            sycl::ext::oneapi::this_work_item::get_work_group<3>());
    auto &bv = *sycl::ext::oneapi::group_local_memory_for_overwrite<float[32]>(
        sycl::ext::oneapi::this_work_item::get_work_group<3>());
    auto &bi = *sycl::ext::oneapi::group_local_memory_for_overwrite<int[32]>(
        sycl::ext::oneapi::this_work_item::get_work_group<3>());
    auto &pick = *sycl::ext::oneapi::group_local_memory_for_overwrite<int[16]>(
        sycl::ext::oneapi::this_work_item::get_work_group<3>());
    auto &on_cpu = *sycl::ext::oneapi::group_local_memory_for_overwrite<int>(
        sycl::ext::oneapi::this_work_item::get_work_group<3>());
    const int t = item_ct1.get_group(2);
    logits += (size_t) t * 1024;
    if (bias_vl != nullptr && ((vl >> t) & 1u)) bias = bias_vl;
    for (int i = item_ct1.get_local_id(2); i < n;
         i += item_ct1.get_local_range(2)) {
        const float l = logits[i];
        const float sp = l > 20.0f ? l : sycl::log1p(sycl::native::exp(l));
        sc[i] = sycl::sqrt((float)sp);
        bs[i] = sc[i] + bias[i];
        if (prior > 0.0f && vram[i] != 0ull) bs[i] += prior;   // (DS4_ROUTE_PRIOR: the selection only, sc stays)
    }
    /* DPCT1065: Consider replacing sycl::nd_item::barrier() with sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better performance if there is no access to global memory. */
    item_ct1.barrier();
    const int lane = item_ct1.get_local_id(2) & 31,
              wp = item_ct1.get_local_id(2) >> 5;
    unsigned nf = 0u;   // (thread 0's: the picks that found no finite score)
    for (int r = 0; r < k; ++r) {
        float best = -FLT_MAX;
        int bix = 0x7fffffff;
#pragma unroll
        for (int i = item_ct1.get_local_id(2); i < n;
             i += item_ct1.get_local_range(2))
            if (bs[i] > best || (bs[i] == best && i < bix)) best = bs[i], bix = i;
        for (int o = 16; o > 0; o >>= 1) {
            /* DPCT1108: '__shfl_xor_sync' was migrated with the experimental feature masked sub_group function which may not be supported by all compilers or runtimes. You may need to adjust the code. */
            const float ov = dpct::experimental::permute_sub_group_by_xor(
                0xffffffffu, sycl::ext::oneapi::this_work_item::get_sub_group(),
                best, o);
            /* DPCT1108: '__shfl_xor_sync' was migrated with the experimental feature masked sub_group function which may not be supported by all compilers or runtimes. You may need to adjust the code. */
            const int oi = dpct::experimental::permute_sub_group_by_xor(
                0xffffffffu, sycl::ext::oneapi::this_work_item::get_sub_group(),
                bix, o);
            if (ov > best || (ov == best && oi < bix)) best = ov, bix = oi;
        }
        if (lane == 0) bv[wp] = best, bi[wp] = bix;
        /* DPCT1118: SYCL group functions and algorithms must be encountered in converged control flow. You may need to adjust the code. */
        /* DPCT1065: Consider replacing sycl::nd_item::barrier() with sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better performance if there is no access to global memory. */
        item_ct1.barrier();
        if (item_ct1.get_local_id(2) == 0) {
            float b = -FLT_MAX;
            int ix = 0x7fffffff;
#pragma unroll
            for (int q = 0; q < (int)(item_ct1.get_local_range(2) >> 5); ++q)
                if (bv[q] > b || (bv[q] == b && bi[q] < ix)) b = bv[q], ix = bi[q];
            if (ix >= n) ix = 0, nf |= 1u << r;   // (no finite score left in the row: a pick in bounds, no weight)
            pick[r] = ix;
            bs[ix] = -FLT_MAX;
        }
        /* DPCT1118: SYCL group functions and algorithms must be encountered in converged control flow. You may need to adjust the code. */
        /* DPCT1065: Consider replacing sycl::nd_item::barrier() with sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better performance if there is no access to global memory. */
        item_ct1.barrier();
    }
    if (item_ct1.get_local_id(2) == 0) {
        float s = 0.0f;
#pragma unroll
        for (int r = 0; r < k; ++r) s += ((nf >> r) & 1u) ? 0.0f : sc[pick[r]];
        int cpu = 0;
        float sk;
        const unsigned keep = route_keep(sc, pick, k, s, rs_w, rs_k, sk) & ~nf;   // (a pick with no score: dropped)
        for (int r = 0; r < k; ++r) {
            const bool kept = (keep >> r) & 1u;   // (a dropped pick: no weight, off the device, not on the CPU lane)
            const float wv = kept ? sc[pick[r]] / (sk + 1e-20f) * route_scale : 0.0f;
            idx[(size_t) t * kPicks + r] = pick[r];
            w[(size_t) t * kPicks + r] = wv;
            plan_ptr[(size_t) t * kPicks + r] = kept ? vram[pick[r]] : 0ull;
            cpu |= kept && vram[pick[r]] == 0ull;
            if (count != nullptr && kept) dpct::atomic_fetch_add<
                sycl::access::address_space::generic_space>(
                count + pick[r], 1u); // (the profile's routes: the lane's rule)
            if (req != nullptr) {
                req->ids[t][r] = kept ? pick[r] : -1;
                req->w[t][r] = wv;
            }
        }
        on_cpu = cpu;
        if (cpu && cpu_any != nullptr)
            dpct::atomic_fetch_or<sycl::access::address_space::generic_space>(
                cpu_any, 1);
    }
    // the token's FFN input to the host only where the CPU lane reads it (a pick of its on the CPU lane): each row
    // 20 KB over PCIe, where most windows have none
    /* DPCT1065: Consider replacing sycl::nd_item::barrier() with sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better performance if there is no access to global memory. */
    item_ct1.barrier();
    if (req != nullptr && on_cpu)
#pragma unroll
        for (int i = item_ct1.get_local_id(2); i < dim;
             i += item_ct1.get_local_range(2))
            req->x[t][i] = x[(size_t)t * dim + i];
}

// Auto generated SYCL kernel wrapper used to migration kernel function pointer.
void route_publish_kernel_wrapper(const float *__restrict logits,
                                  const float *__restrict bias, int n, int k,
                                  float route_scale,
                                  const unsigned long long *__restrict vram,
                                  const float *__restrict x, int dim, int *idx,
                                  float *w, unsigned long long *plan_ptr,
                                  Req *req, const float *__restrict bias_vl,
                                  unsigned int vl, int *cpu_any, float rs_w,
                                  int rs_k, unsigned int *count, float prior) {
    sycl::queue queue = *dpct::kernel_launcher::_que;
    unsigned int localMemSize = dpct::kernel_launcher::_local_mem_size;
    sycl::nd_range<3> nr = dpct::kernel_launcher::_nr;

    auto exp_props = sycl::ext::oneapi::experimental::properties{
        sycl::ext::oneapi::experimental::use_root_sync};

    queue.parallel_for<dpct_kernel_name<class route_publish_kernel_>>(
        nr, exp_props,
        [=](sycl::nd_item<3> item_ct1) [[sycl::reqd_sub_group_size(32)]] {
            route_publish_kernel(logits, bias, n, k, route_scale, vram, x, dim,
                                 idx, w, plan_ptr, req, bias_vl, vl, cpu_any,
                                 rs_w, rs_k, count, prior);
        });
}

// a later layer's m likely picks (route_kernel's choice from its logits) into req->ahead[t][off ..)
void route_ahead_kernel(const float* __restrict__ logits,
                                                          const float* __restrict__ bias, int n, int m, Req* req,
                                                          int off) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    pdl_wait();
    pdl_trigger();
    auto &bs =
        *sycl::ext::oneapi::group_local_memory_for_overwrite<float[1024]>(
            sycl::ext::oneapi::this_work_item::get_work_group<3>());
    auto &bv = *sycl::ext::oneapi::group_local_memory_for_overwrite<float[32]>(
        sycl::ext::oneapi::this_work_item::get_work_group<3>());
    auto &bi = *sycl::ext::oneapi::group_local_memory_for_overwrite<int[32]>(
        sycl::ext::oneapi::this_work_item::get_work_group<3>());
    const int t = item_ct1.get_group(2);
    logits += (size_t) t * 1024;
    for (int i = item_ct1.get_local_id(2); i < n;
         i += item_ct1.get_local_range(2)) {
        const float l = logits[i];
        const float sp = l > 20.0f ? l : sycl::log1p(sycl::native::exp(l));
        bs[i] = sycl::sqrt((float)sp) + bias[i];
    }
    /* DPCT1065: Consider replacing sycl::nd_item::barrier() with sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better performance if there is no access to global memory. */
    item_ct1.barrier();
    const int lane = item_ct1.get_local_id(2) & 31,
              wp = item_ct1.get_local_id(2) >> 5;
    for (int r = 0; r < m; ++r) {
        float best = -FLT_MAX;
        int bix = 0x7fffffff;
#pragma unroll
        for (int i = item_ct1.get_local_id(2); i < n;
             i += item_ct1.get_local_range(2))
            if (bs[i] > best || (bs[i] == best && i < bix)) best = bs[i], bix = i;
        for (int o = 16; o > 0; o >>= 1) {
            /* DPCT1108: '__shfl_xor_sync' was migrated with the experimental feature masked sub_group function which may not be supported by all compilers or runtimes. You may need to adjust the code. */
            const float ov = dpct::experimental::permute_sub_group_by_xor(
                0xffffffffu, sycl::ext::oneapi::this_work_item::get_sub_group(),
                best, o);
            /* DPCT1108: '__shfl_xor_sync' was migrated with the experimental feature masked sub_group function which may not be supported by all compilers or runtimes. You may need to adjust the code. */
            const int oi = dpct::experimental::permute_sub_group_by_xor(
                0xffffffffu, sycl::ext::oneapi::this_work_item::get_sub_group(),
                bix, o);
            if (ov > best || (ov == best && oi < bix)) best = ov, bix = oi;
        }
        if (lane == 0) bv[wp] = best, bi[wp] = bix;
        /* DPCT1118: SYCL group functions and algorithms must be encountered in converged control flow. You may need to adjust the code. */
        /* DPCT1065: Consider replacing sycl::nd_item::barrier() with sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better performance if there is no access to global memory. */
        item_ct1.barrier();
        if (item_ct1.get_local_id(2) == 0) {
            float b = -FLT_MAX;
            int ix = 0x7fffffff;
#pragma unroll
            for (int q = 0; q < (int)(item_ct1.get_local_range(2) >> 5); ++q)
                if (bv[q] > b || (bv[q] == b && bi[q] < ix)) b = bv[q], ix = bi[q];
            req->ahead[t][off + r] = ix < n ? ix : -1;
            if (ix < n) bs[ix] = -FLT_MAX;
        }
        /* DPCT1118: SYCL group functions and algorithms must be encountered in converged control flow. You may need to adjust the code. */
        /* DPCT1065: Consider replacing sycl::nd_item::barrier() with sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better performance if there is no access to global memory. */
        item_ct1.barrier();
    }
}

// Auto generated SYCL kernel wrapper used to migration kernel function pointer.
void route_ahead_kernel_wrapper(const float *__restrict logits,
                                const float *__restrict bias, int n, int m,
                                Req *req, int off) {
    sycl::queue queue = *dpct::kernel_launcher::_que;
    unsigned int localMemSize = dpct::kernel_launcher::_local_mem_size;
    sycl::nd_range<3> nr = dpct::kernel_launcher::_nr;

    auto exp_props = sycl::ext::oneapi::experimental::properties{
        sycl::ext::oneapi::experimental::use_root_sync};

    queue.parallel_for<dpct_kernel_name<class route_ahead_kernel_>>(
        nr, exp_props,
        [=](sycl::nd_item<3> item_ct1) [[sycl::reqd_sub_group_size(32)]] {
            route_ahead_kernel(logits, bias, n, m, req, off);
        });
}

// (DS4_ROUTE_FUSE, a decoded token: T 1) route_publish_kernel and route_ahead_kernel as the two blocks of one launch -
// block 0 the first's code for token 0 (ids / w / x of the request, idx / w / plan_ptr), block 1 the second's
// (ahead[0][off ..)): disjoint writes, read the same way; publish_kernel follows in a launch of its own, as
// route_publish launches it.  (=2, a window's T rows: the pair a row, t = blockIdx.y, both logits rows 1024 apart as
// the old kernels read them.)  The old kernels stay as they are: route_fuse_check (ds4_model.cu) compares the two
// (DS4_PUB_FOLD) a route_pair block's end: every thread's stores ordered system-wide, then the block counts itself; the
// launch's last block (2 T of them) publishes as publish_kernel does - na, T, a system fence, then seq - and zeroes the
// count for the next launch
__dpct_inline__ void route_pair_arrive(const RoutePair &a) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    if (a.pub_cnt == nullptr) return;
    /* DPCT1078: Consider replacing memory_order::acq_rel with memory_order::seq_cst for correctness if strong memory order restrictions are needed. */
    sycl::atomic_fence(sycl::memory_order::acq_rel, sycl::memory_scope::system);
    /* DPCT1065: Consider replacing sycl::nd_item::barrier() with sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better performance if there is no access to global memory. */
    item_ct1.barrier();
    if (item_ct1.get_local_id(2) != 0) return;
    const unsigned total = 2u * item_ct1.get_group_range(1);
    if (dpct::atomic_fetch_add<sycl::access::address_space::generic_space>(
            a.pub_cnt, 1u) != total - 1u) return;
    /* DPCT1078: Consider replacing memory_order::acq_rel with memory_order::seq_cst for correctness if strong memory order restrictions are needed. */
    sycl::atomic_fence(sycl::memory_order::acq_rel, sycl::memory_scope::system);
    a.req->na[0] = a.na0;
    a.req->na[1] = a.na1;
    a.req->T = a.T;
    /* DPCT1078: Consider replacing memory_order::acq_rel with memory_order::seq_cst for correctness if strong memory order restrictions are needed. */
    sycl::atomic_fence(sycl::memory_order::acq_rel, sycl::memory_scope::system);
    maya::gpuport::dev_store((unsigned *)&a.req->seq, a.seq);
    maya::gpuport::dev_store((unsigned *)a.pub_cnt, 0u);
}
/* DPCT1110: The total declared local variable size in device function route_pair_kernel exceeds 128 bytes and may cause high register pressure. Consult with your hardware vendor to find the total register size available and adjust the code, or use smaller sub-group size to avoid high register pressure. */
void route_pair_kernel(const RoutePair a) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    if (item_ct1.get_group(2) == 0) {
        auto &sc =
            *sycl::ext::oneapi::group_local_memory_for_overwrite<float[1024]>(
                sycl::ext::oneapi::this_work_item::get_work_group<3>());
        auto &bs =
            *sycl::ext::oneapi::group_local_memory_for_overwrite<float[1024]>(
                sycl::ext::oneapi::this_work_item::get_work_group<3>());
        auto &bv =
            *sycl::ext::oneapi::group_local_memory_for_overwrite<float[32]>(
                sycl::ext::oneapi::this_work_item::get_work_group<3>());
        auto &bi =
            *sycl::ext::oneapi::group_local_memory_for_overwrite<int[32]>(
                sycl::ext::oneapi::this_work_item::get_work_group<3>());
        auto &pick =
            *sycl::ext::oneapi::group_local_memory_for_overwrite<int[16]>(
                sycl::ext::oneapi::this_work_item::get_work_group<3>());
        auto &on_cpu =
            *sycl::ext::oneapi::group_local_memory_for_overwrite<int>(
                sycl::ext::oneapi::this_work_item::get_work_group<3>());
        const int t = item_ct1.get_group(1), n = a.n, k = a.k;
        const float* logits = a.logits + (size_t) t * 1024;
        const float* bias = a.bias;
        if (a.bias_vl != nullptr && ((a.vl >> t) & 1u)) bias = a.bias_vl;
        for (int i = item_ct1.get_local_id(2); i < n;
             i += item_ct1.get_local_range(2)) {
            const float l = logits[i];
            const float sp = l > 20.0f ? l : sycl::log1p(sycl::native::exp(l));
            sc[i] = sycl::sqrt((float)sp);
            bs[i] = sc[i] + bias[i];
            if (a.prior > 0.0f && a.vram[i] != 0ull) bs[i] += a.prior;   // (route_publish_kernel's prior)
        }
        /* DPCT1118: SYCL group functions and algorithms must be encountered in converged control flow. You may need to adjust the code. */
        /* DPCT1065: Consider replacing sycl::nd_item::barrier() with sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better performance if there is no access to global memory. */
        item_ct1.barrier();
        const int lane = item_ct1.get_local_id(2) & 31,
                  wp = item_ct1.get_local_id(2) >> 5;
        unsigned nf = 0u;   // (thread 0's: the picks that found no finite score)
        if (a.warp_topk) {   // (DS4_ROUTE_WARP: warp 0 alone, the same rule - the largest score, then the lowest index)
            if (wp == 0)
                for (int r = 0; r < k; ++r) {
                    float best = -FLT_MAX;
                    int bix = 0x7fffffff;
#pragma unroll
                    for (int i = lane; i < n; i += 32)
                        if (bs[i] > best || (bs[i] == best && i < bix)) best = bs[i], bix = i;
                    for (int o = 16; o > 0; o >>= 1) {
                        /* DPCT1108: '__shfl_xor_sync' was migrated with the experimental feature masked sub_group function which may not be supported by all compilers or runtimes. You may need to adjust the code. */
                        const float ov =
                            dpct::experimental::permute_sub_group_by_xor(
                                0xffffffffu,
                                sycl::ext::oneapi::this_work_item::
                                    get_sub_group(),
                                best, o);
                        /* DPCT1108: '__shfl_xor_sync' was migrated with the experimental feature masked sub_group function which may not be supported by all compilers or runtimes. You may need to adjust the code. */
                        const int oi =
                            dpct::experimental::permute_sub_group_by_xor(
                                0xffffffffu,
                                sycl::ext::oneapi::this_work_item::
                                    get_sub_group(),
                                bix, o);
                        if (ov > best || (ov == best && oi < bix)) best = ov, bix = oi;
                    }
                    if (lane == 0) {
                        int ix = bix;
                        if (ix >= n) ix = 0, nf |= 1u << r;
                        pick[r] = ix;
                        bs[ix] = -FLT_MAX;
                    }
                    sycl::group_barrier(
                        sycl::ext::oneapi::this_work_item::get_sub_group());
                }
            /* DPCT1118: SYCL group functions and algorithms must be encountered in converged control flow. You may need to adjust the code. */
            /* DPCT1065: Consider replacing sycl::nd_item::barrier() with sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better performance if there is no access to global memory. */
            item_ct1.barrier();
        } else
        for (int r = 0; r < k; ++r) {
            float best = -FLT_MAX;
            int bix = 0x7fffffff;
#pragma unroll
            for (int i = item_ct1.get_local_id(2); i < n;
                 i += item_ct1.get_local_range(2))
                if (bs[i] > best || (bs[i] == best && i < bix)) best = bs[i], bix = i;
            for (int o = 16; o > 0; o >>= 1) {
                /* DPCT1108: '__shfl_xor_sync' was migrated with the experimental feature masked sub_group function which may not be supported by all compilers or runtimes. You may need to adjust the code. */
                const float ov = dpct::experimental::permute_sub_group_by_xor(
                    0xffffffffu,
                    sycl::ext::oneapi::this_work_item::get_sub_group(), best,
                    o);
                /* DPCT1108: '__shfl_xor_sync' was migrated with the experimental feature masked sub_group function which may not be supported by all compilers or runtimes. You may need to adjust the code. */
                const int oi = dpct::experimental::permute_sub_group_by_xor(
                    0xffffffffu,
                    sycl::ext::oneapi::this_work_item::get_sub_group(), bix, o);
                if (ov > best || (ov == best && oi < bix)) best = ov, bix = oi;
            }
            if (lane == 0) bv[wp] = best, bi[wp] = bix;
            /* DPCT1118: SYCL group functions and algorithms must be encountered in converged control flow. You may need to adjust the code. */
            /* DPCT1065: Consider replacing sycl::nd_item::barrier() with sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better performance if there is no access to global memory. */
            item_ct1.barrier();
            if (item_ct1.get_local_id(2) == 0) {
                float b = -FLT_MAX;
                int ix = 0x7fffffff;
#pragma unroll
                for (int q = 0; q < (int)(item_ct1.get_local_range(2) >> 5);
                     ++q)
                    if (bv[q] > b || (bv[q] == b && bi[q] < ix)) b = bv[q], ix = bi[q];
                if (ix >= n) ix = 0, nf |= 1u << r;   // (no finite score left in the row: a pick in bounds, no weight)
                pick[r] = ix;
                bs[ix] = -FLT_MAX;
            }
            /* DPCT1118: SYCL group functions and algorithms must be encountered in converged control flow. You may need to adjust the code. */
            /* DPCT1065: Consider replacing sycl::nd_item::barrier() with sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better performance if there is no access to global memory. */
            item_ct1.barrier();
        }
        if (item_ct1.get_local_id(2) == 0) {
            float s = 0.0f;
#pragma unroll
            for (int r = 0; r < k; ++r) s +=
                ((nf >> r) & 1u) ? 0.0f : sc[pick[r]];
            int cpu = 0;
            float sk;
            const unsigned keep = route_keep(sc, pick, k, s, a.rs_w, a.rs_k, sk) & ~nf;   // (a pick with no score: dropped)
            for (int r = 0; r < k; ++r) {
                const bool kept = (keep >> r) & 1u;
                const float wv = kept ? sc[pick[r]] / (sk + 1e-20f) * a.route_scale : 0.0f;
                a.idx[(size_t) t * kPicks + r] = pick[r];
                a.w[(size_t) t * kPicks + r] = wv;
                a.plan_ptr[(size_t) t * kPicks + r] = kept ? a.vram[pick[r]] : 0ull;
                cpu |= kept && a.vram[pick[r]] == 0ull;
                if (a.req != nullptr) {
                    a.req->ids[t][r] = kept ? pick[r] : -1;
                    a.req->w[t][r] = wv;
                }
            }
            on_cpu = cpu;
        }
        /* DPCT1118: SYCL group functions and algorithms must be encountered in converged control flow. You may need to adjust the code. */
        /* DPCT1065: Consider replacing sycl::nd_item::barrier() with sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better performance if there is no access to global memory. */
        item_ct1.barrier();
        if (a.req != nullptr && on_cpu && a.x_sent == 0)
#pragma unroll
            for (int i = item_ct1.get_local_id(2); i < a.dim;
                 i += item_ct1.get_local_range(2))
                a.req->x[t][i] = a.x[(size_t)t * a.dim + i];
        route_pair_arrive(a);
        return;
    }
    auto &bs =
        *sycl::ext::oneapi::group_local_memory_for_overwrite<float[1024]>(
            sycl::ext::oneapi::this_work_item::get_work_group<3>());
    auto &bv = *sycl::ext::oneapi::group_local_memory_for_overwrite<float[32]>(
        sycl::ext::oneapi::this_work_item::get_work_group<3>());
    auto &bi = *sycl::ext::oneapi::group_local_memory_for_overwrite<int[32]>(
        sycl::ext::oneapi::this_work_item::get_work_group<3>());
    const int t = item_ct1.get_group(1), n = a.a_n, m = a.m, off = a.off;
    const float* logits = a.a_logits + (size_t) t * 1024;
    const float* bias = a.a_bias;
    Req* req = a.req;
    for (int i = item_ct1.get_local_id(2); i < n;
         i += item_ct1.get_local_range(2)) {
        const float l = logits[i];
        const float sp = l > 20.0f ? l : sycl::log1p(sycl::native::exp(l));
        bs[i] = sycl::sqrt((float)sp) + bias[i];
    }
    /* DPCT1065: Consider replacing sycl::nd_item::barrier() with sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better performance if there is no access to global memory. */
    item_ct1.barrier();
    const int lane = item_ct1.get_local_id(2) & 31,
              wp = item_ct1.get_local_id(2) >> 5;
    if (a.warp_topk) {   // (DS4_ROUTE_WARP: as block 0's)
        if (wp == 0)
            for (int r = 0; r < m; ++r) {
                float best = -FLT_MAX;
                int bix = 0x7fffffff;
#pragma unroll
                for (int i = lane; i < n; i += 32)
                    if (bs[i] > best || (bs[i] == best && i < bix)) best = bs[i], bix = i;
                for (int o = 16; o > 0; o >>= 1) {
                    /* DPCT1108: '__shfl_xor_sync' was migrated with the experimental feature masked sub_group function which may not be supported by all compilers or runtimes. You may need to adjust the code. */
                    const float ov =
                        dpct::experimental::permute_sub_group_by_xor(
                            0xffffffffu,
                            sycl::ext::oneapi::this_work_item::get_sub_group(),
                            best, o);
                    /* DPCT1108: '__shfl_xor_sync' was migrated with the experimental feature masked sub_group function which may not be supported by all compilers or runtimes. You may need to adjust the code. */
                    const int oi = dpct::experimental::permute_sub_group_by_xor(
                        0xffffffffu,
                        sycl::ext::oneapi::this_work_item::get_sub_group(), bix,
                        o);
                    if (ov > best || (ov == best && oi < bix)) best = ov, bix = oi;
                }
                if (lane == 0) {
                    req->ahead[t][off + r] = bix < n ? bix : -1;
                    if (bix < n) bs[bix] = -FLT_MAX;
                }
                sycl::group_barrier(
                    sycl::ext::oneapi::this_work_item::get_sub_group());
            }
        route_pair_arrive(a);
        return;
    }
    for (int r = 0; r < m; ++r) {
        float best = -FLT_MAX;
        int bix = 0x7fffffff;
#pragma unroll
        for (int i = item_ct1.get_local_id(2); i < n;
             i += item_ct1.get_local_range(2))
            if (bs[i] > best || (bs[i] == best && i < bix)) best = bs[i], bix = i;
        for (int o = 16; o > 0; o >>= 1) {
            /* DPCT1108: '__shfl_xor_sync' was migrated with the experimental feature masked sub_group function which may not be supported by all compilers or runtimes. You may need to adjust the code. */
            const float ov = dpct::experimental::permute_sub_group_by_xor(
                0xffffffffu, sycl::ext::oneapi::this_work_item::get_sub_group(),
                best, o);
            /* DPCT1108: '__shfl_xor_sync' was migrated with the experimental feature masked sub_group function which may not be supported by all compilers or runtimes. You may need to adjust the code. */
            const int oi = dpct::experimental::permute_sub_group_by_xor(
                0xffffffffu, sycl::ext::oneapi::this_work_item::get_sub_group(),
                bix, o);
            if (ov > best || (ov == best && oi < bix)) best = ov, bix = oi;
        }
        if (lane == 0) bv[wp] = best, bi[wp] = bix;
        /* DPCT1118: SYCL group functions and algorithms must be encountered in converged control flow. You may need to adjust the code. */
        /* DPCT1065: Consider replacing sycl::nd_item::barrier() with sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better performance if there is no access to global memory. */
        item_ct1.barrier();
        if (item_ct1.get_local_id(2) == 0) {
            float b = -FLT_MAX;
            int ix = 0x7fffffff;
#pragma unroll
            for (int q = 0; q < (int)(item_ct1.get_local_range(2) >> 5); ++q)
                if (bv[q] > b || (bv[q] == b && bi[q] < ix)) b = bv[q], ix = bi[q];
            req->ahead[t][off + r] = ix < n ? ix : -1;
            if (ix < n) bs[ix] = -FLT_MAX;
        }
        /* DPCT1118: SYCL group functions and algorithms must be encountered in converged control flow. You may need to adjust the code. */
        /* DPCT1065: Consider replacing sycl::nd_item::barrier() with sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better performance if there is no access to global memory. */
        item_ct1.barrier();
    }
    route_pair_arrive(a);
}

// Auto generated SYCL kernel wrapper used to migration kernel function pointer.
void route_pair_kernel_wrapper(const RoutePair a) {
    sycl::queue queue = *dpct::kernel_launcher::_que;
    unsigned int localMemSize = dpct::kernel_launcher::_local_mem_size;
    sycl::nd_range<3> nr = dpct::kernel_launcher::_nr;

    auto exp_props = sycl::ext::oneapi::experimental::properties{
        sycl::ext::oneapi::experimental::use_root_sync};

    queue.parallel_for<dpct_kernel_name<class route_pair_kernel_>>(
        nr, exp_props,
        [=](sycl::nd_item<3> item_ct1) [[sycl::reqd_sub_group_size(32)]] {
            route_pair_kernel(a);
        });
}

void publish_kernel(Req* req, int T, unsigned seq, int na0, int na1, Resp* resp, int* cpu_any,
                               const unsigned* host_done) {
    pdl_wait();
    pdl_trigger();
    /* DPCT1078: Consider replacing memory_order::acq_rel with memory_order::seq_cst for correctness if strong memory order restrictions are needed. */
    sycl::atomic_fence(sycl::memory_order::acq_rel, sycl::memory_scope::system);
    req->na[0] = na0;
    req->na[1] = na1;
    req->T = T;
    /* DPCT1078: Consider replacing memory_order::acq_rel with memory_order::seq_cst for correctness if strong memory order restrictions are needed. */
    sycl::atomic_fence(sycl::memory_order::acq_rel, sycl::memory_scope::system);
    maya::gpuport::sys_store_mapped((unsigned *)&req->seq, seq);
    if (resp == nullptr || cpu_any == nullptr) return;
    const int any = maya::gpuport::dev_load((const int *)cpu_any);
    *cpu_any = 0;
    if (any || (int) (seq - maya::gpuport::sys_load_mapped((const unsigned *)host_done)) >= kRing / 2) return;
#pragma unroll
    for (int t = 0; t < T; ++t) resp->cpu[t] = 0, resp->pmask[t] = 0;
    /* DPCT1078: Consider replacing memory_order::acq_rel with memory_order::seq_cst for correctness if strong memory order restrictions are needed. */
    sycl::atomic_fence(sycl::memory_order::acq_rel, sycl::memory_scope::system);
    maya::gpuport::sys_store_mapped((unsigned *)&resp->seq, seq);
}

// Auto generated SYCL kernel wrapper used to migration kernel function pointer.
void publish_kernel_wrapper(Req *req, int T, unsigned int seq, int na0, int na1,
                            Resp *resp, int *cpu_any,
                            const unsigned int *host_done) {
    sycl::queue queue = *dpct::kernel_launcher::_que;
    unsigned int localMemSize = dpct::kernel_launcher::_local_mem_size;
    sycl::nd_range<3> nr = dpct::kernel_launcher::_nr;

    auto exp_props = sycl::ext::oneapi::experimental::properties{
        sycl::ext::oneapi::experimental::use_root_sync};

    queue.parallel_for<dpct_kernel_name<class publish_kernel_>>(
        nr, exp_props, [=](sycl::nd_item<3> item_ct1) {
            publish_kernel(req, T, seq, na0, na1, resp, cpu_any, host_done);
        });
}

void wait_seq_kernel(const unsigned* seq_ptr, unsigned seq) {
    pdl_wait();
    if (sycl::ext::oneapi::this_work_item::get_nd_item<3>().get_local_id(2) !=
        0) return;
    while (maya::gpuport::sys_load((const unsigned *)seq_ptr) != seq) {
#if defined(DPCT_COMPATIBILITY_TEMP) && DPCT_COMPATIBILITY_TEMP >= 700
        /* DPCT1008: __nanosleep function is not defined in SYCL. This is a hardware-specific feature. Consult with your hardware vendor to find a replacement. */
        __nanosleep(200);
#endif
    }
    /* DPCT1078: Consider replacing memory_order::acq_rel with memory_order::seq_cst for correctness if strong memory order restrictions are needed. */
    sycl::atomic_fence(sycl::memory_order::acq_rel, sycl::memory_scope::system);
    pdl_trigger();   // (only now: a kernel waiting behind a spin could hold the multiprocessors its flag's writer needs)
}

// Auto generated SYCL kernel wrapper used to migration kernel function pointer.
void wait_seq_kernel_wrapper(const unsigned int *seq_ptr, unsigned int seq) {
    sycl::queue queue = *dpct::kernel_launcher::_que;
    unsigned int localMemSize = dpct::kernel_launcher::_local_mem_size;
    sycl::nd_range<3> nr = dpct::kernel_launcher::_nr;

    auto exp_props = sycl::ext::oneapi::experimental::properties{
        sycl::ext::oneapi::experimental::use_root_sync};

    queue.parallel_for<dpct_kernel_name<class wait_seq_kernel_>>(
        nr, exp_props, [=](sycl::nd_item<3> item_ct1) {
            wait_seq_kernel(seq_ptr, seq);
        });
}

// (DS4_ATTN_PF) wait_seq_pf: wait_seq_kernel's wait in block 0, a read ahead in the others (ds4_kernels.cuh).  stop
// is read with each step's loads (issued after them, waited for with them) so the step does not wait for it alone;
// stop[1] is the sink
/* DPCT1110: The total declared local variable size in device function wait_seq_pf_kernel exceeds 128 bytes and may cause high register pressure. Consult with your hardware vendor to find the total register size available and adjust the code, or use smaller sub-group size to avoid high register pressure. */
void wait_seq_pf_kernel(const unsigned *seq_ptr, unsigned seq, const PfSet pf,
                        unsigned *stop, unsigned tok) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    pdl_wait();
    if (item_ct1.get_group(2) == 0) {
        if (item_ct1.get_local_id(2) != 0) return;
        while (maya::gpuport::dev_load((const unsigned *)seq_ptr) != seq) {
#if defined(DPCT_COMPATIBILITY_TEMP) && DPCT_COMPATIBILITY_TEMP >= 700
            /* DPCT1008: __nanosleep function is not defined in SYCL. This is a hardware-specific feature. Consult with your hardware vendor to find a replacement. */
            __nanosleep(200);
#endif
        }
        /* DPCT1078: Consider replacing memory_order::acq_rel with memory_order::seq_cst for correctness if strong memory order restrictions are needed. */
        sycl::atomic_fence(sycl::memory_order::acq_rel,
                           sycl::memory_scope::system);
        maya::gpuport::dev_store((unsigned *)stop, tok);
        pdl_trigger();   // (as wait_seq_kernel's)
        return;
    }
    constexpr int U = 8;
    const size_t st = (size_t)(item_ct1.get_group_range(2) - 1) *
                      item_ct1.get_local_range(2),
                 t0 = (size_t)(item_ct1.get_group(2) - 1) *
                          item_ct1.get_local_range(2) +
                      item_ct1.get_local_id(2);
    uint32_t acc = 0u;
    if (maya::gpuport::dev_load((const unsigned *)stop) == tok) return;   // (the answer was in before this block started)
    for (int k = 0; k < pf.nr; ++k) {
        const sycl::uint4 *p = pf.p[k];
        const size_t n = pf.n[k];
        for (size_t i = t0; i < n; i += U * st) {
            sycl::uint4 v[U];
#pragma unroll
            for (int u = 0; u < U; ++u) v[u] =
                i + u * st < n ? p[i + u * st] : sycl::uint4(0u, 0u, 0u, 0u);
            const unsigned sv = maya::gpuport::dev_load((const unsigned *)stop);
#pragma unroll
            for (int u = 0; u < U; ++u) acc ^=
                v[u].x() ^ v[u].y() ^ v[u].z() ^ v[u].w();
            if (sv == tok) goto done;
        }
    }
done:
    if (acc == 0x9e3779b9u)
        dpct::atomic_fetch_add<sycl::access::address_space::generic_space>(
            stop + 1, 1u);
}

// Auto generated SYCL kernel wrapper used to migration kernel function pointer.
void wait_seq_pf_kernel_wrapper(const unsigned int *seq_ptr, unsigned int seq,
                                const PfSet pf, unsigned int *stop,
                                unsigned int tok) {
    sycl::queue queue = *dpct::kernel_launcher::_que;
    unsigned int localMemSize = dpct::kernel_launcher::_local_mem_size;
    sycl::nd_range<3> nr = dpct::kernel_launcher::_nr;

    auto exp_props = sycl::ext::oneapi::experimental::properties{
        sycl::ext::oneapi::experimental::use_root_sync};

    queue.parallel_for<dpct_kernel_name<class wait_seq_pf_kernel_>>(
        nr, exp_props, [=](sycl::nd_item<3> item_ct1) {
            wait_seq_pf_kernel(seq_ptr, seq, pf, stop, tok);
        });
}

__dpct_inline__ void
helper_take_kernel(const Req *req, unsigned seq, int k, int dim,
                   const unsigned long long *__restrict__ tab, int n,
                   unsigned long long *plan, float *w, float *x, unsigned *ack,
                   const unsigned *quit) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
auto &live = *sycl::ext::oneapi::group_local_memory_for_overwrite<int>(
    sycl::ext::oneapi::this_work_item::get_work_group<3>());
    if (item_ct1.get_local_id(2) ==
        0) { // (the request in host-mapped memory: read as the host's answers
             // are, volatile)
        unsigned v;
        while ((int) ((v = maya::gpuport::sys_load((const unsigned *)&req->seq)) - seq) < 0 && maya::gpuport::sys_load((const unsigned *)quit) == 0u) {
#if defined(DPCT_COMPATIBILITY_TEMP) && DPCT_COMPATIBILITY_TEMP >= 700
            /* DPCT1008: __nanosleep function is not defined in SYCL. This is a hardware-specific feature. Consult with your hardware vendor to find a replacement. */
            __nanosleep(200);
#endif
        }
        /* DPCT1078: Consider replacing memory_order::acq_rel with memory_order::seq_cst for correctness if strong memory order restrictions are needed. */
        sycl::atomic_fence(sycl::memory_order::acq_rel,
                           sycl::memory_scope::system);
        live = v == seq;
    }
    /* DPCT1065: Consider replacing sycl::nd_item::barrier() with sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better performance if there is no access to global memory. */
    item_ct1.barrier();
    const volatile Req* r = req;
    const int T = live ? sycl::min(sycl::max(maya::gpuport::sys_load_mapped(&r->T), 1), kWin) : 0;
    for (int j = item_ct1.get_local_id(2); j < kWin * kPicks;
         j += item_ct1.get_local_range(2)) {
        const int t = j / kPicks, i = j % kPicks;
        unsigned long long p = 0ull;
        if (t < T && i < k) {
            const int e = maya::gpuport::sys_load_mapped(&r->ids[t][i]);
            if (e >= 0 && e < n) p = tab[e];
        }
        plan[j] = p;
        w[j] = p != 0ull ? maya::gpuport::sys_load_mapped(&r->w[t][i]) : 0.0f;
    }
#pragma unroll
    for (int j = item_ct1.get_local_id(2); j < T * dim;
         j += item_ct1.get_local_range(2)) x[j] = maya::gpuport::sys_load_mapped(&r->x[j/dim][j%dim]);
    /* DPCT1065: Consider replacing sycl::nd_item::barrier() with sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better performance if there is no access to global memory. */
    item_ct1.barrier();
    if (item_ct1.get_local_id(2) == 0 && live) {
        /* DPCT1078: Consider replacing memory_order::acq_rel with memory_order::seq_cst for correctness if strong memory order restrictions are needed. */
        sycl::atomic_fence(sycl::memory_order::acq_rel,
                           sycl::memory_scope::system);
        maya::gpuport::sys_store_mapped((unsigned *)ack, seq);
    }
}

__dpct_inline__ void signal_seq_kernel(unsigned *flag, unsigned seq) {
    /* DPCT1078: Consider replacing memory_order::acq_rel with memory_order::seq_cst for correctness if strong memory order restrictions are needed. */
    sycl::atomic_fence(sycl::memory_order::acq_rel, sycl::memory_scope::system);
    maya::gpuport::sys_store_mapped((unsigned *)flag, seq);
}

void init_pre_kernel(float* pre, int T) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    pdl_wait();
    pdl_trigger();
    const int i = item_ct1.get_group(2) * item_ct1.get_local_range(2) +
                  item_ct1.get_local_id(2);
    if (i < T * 8) pre[i] = (i % 8) == 0 ? 1.0f : 0.0f;
}

// Auto generated SYCL kernel wrapper used to migration kernel function pointer.
void init_pre_kernel_wrapper(float *pre, int T) {
    sycl::queue queue = *dpct::kernel_launcher::_que;
    unsigned int localMemSize = dpct::kernel_launcher::_local_mem_size;
    sycl::nd_range<3> nr = dpct::kernel_launcher::_nr;

    auto exp_props = sycl::ext::oneapi::experimental::properties{
        sycl::ext::oneapi::experimental::use_root_sync};

    queue.parallel_for<dpct_kernel_name<class init_pre_kernel_>>(
        nr, exp_props, [=](sycl::nd_item<3> item_ct1) {
            init_pre_kernel(pre, T);
        });
}

// a segment's copy unit: 16 bytes where its ends and its size allow, else 4, else 1 (the packed FP4 index keys' rows
// are 68 bytes: a window's rows start and end off the 16)
__dpct_inline__ size_t xfer_unit(const Xfer &x, int i) {
    const size_t a = (size_t) x.src[i] | (size_t) x.dst[i] | x.bytes[i];
    return (a & 15) == 0 ? 16 : (a & 3) == 0 ? 4 : 1;
}
__dpct_inline__ size_t xfer_units(const Xfer &x) {
    size_t total = 0;
#pragma unroll
    for (int i = 0; i < x.n; ++i) total += x.bytes[i] / xfer_unit(x, i);
    return total;
}

// the hand-offs through host-mapped memory: a grid-stride copy of the segments (a unit a thread), then (put, flag
// given) the last block to finish sets the flag after a system fence; a get first waits for the flag
__dpct_inline__ void xfer_copy(const Xfer &x, bool from_host) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    const size_t total = xfer_units(x);
    for (size_t q =
             (size_t)item_ct1.get_group(2) * item_ct1.get_local_range(2) +
             item_ct1.get_local_id(2);
         q < total; q += (size_t)item_ct1.get_group_range(2) *
                         item_ct1.get_local_range(2)) {
        size_t r = q;
        int i = 0;
        while (r >= x.bytes[i] / xfer_unit(x, i)) r -= x.bytes[i] / xfer_unit(x, i), ++i;
        const size_t u = xfer_unit(x, i);
        if (u == 16) {
            const sycl::uint4 *src = (const sycl::uint4 *)x.src[i] + r;
            ((sycl::uint4 *)x.dst[i])[r] = from_host ? maya::gpuport::sys_load_mapped(src) : *src;
        } else if (u == 4) {
            const unsigned* src = (const unsigned*) x.src[i] + r;
            ((unsigned*) x.dst[i])[r] = from_host ? maya::gpuport::sys_load_mapped(src) : *src;
        } else {
            const unsigned char* src = (const unsigned char*) x.src[i] + r;
            ((unsigned char*) x.dst[i])[r] = from_host ? maya::gpuport::sys_load_mapped(src) : *src;
        }
    }
}

void xfer_put_kernel(const Xfer x, unsigned* flag, unsigned seq, unsigned* cnt) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    pdl_wait();
    pdl_trigger();
    xfer_copy(x, false);
    if (flag == nullptr) return;
    /* DPCT1078: Consider replacing memory_order::acq_rel with memory_order::seq_cst for correctness if strong memory order restrictions are needed. */
    sycl::atomic_fence(sycl::memory_order::acq_rel, sycl::memory_scope::system);
    /* DPCT1065: Consider replacing sycl::nd_item::barrier() with sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better performance if there is no access to global memory. */
    item_ct1.barrier();
    if (item_ct1.get_local_id(2) == 0 &&
        dpct::atomic_fetch_add<sycl::access::address_space::generic_space>(
            cnt, 1u) == item_ct1.get_group_range(2) - 1) {
        *cnt = 0u;
        /* DPCT1078: Consider replacing memory_order::acq_rel with memory_order::seq_cst for correctness if strong memory order restrictions are needed. */
        sycl::atomic_fence(sycl::memory_order::acq_rel,
                           sycl::memory_scope::system);
        maya::gpuport::dev_store((unsigned *)flag, seq);
    }
}

// Auto generated SYCL kernel wrapper used to migration kernel function pointer.
void xfer_put_kernel_wrapper(const Xfer x, unsigned int *flag, unsigned int seq,
                             unsigned int *cnt) {
    sycl::queue queue = *dpct::kernel_launcher::_que;
    unsigned int localMemSize = dpct::kernel_launcher::_local_mem_size;
    sycl::nd_range<3> nr = dpct::kernel_launcher::_nr;

    auto exp_props = sycl::ext::oneapi::experimental::properties{
        sycl::ext::oneapi::experimental::use_root_sync};

    queue.parallel_for<dpct_kernel_name<class xfer_put_kernel_>>(
        nr, exp_props, [=](sycl::nd_item<3> item_ct1) {
            xfer_put_kernel(x, flag, seq, cnt);
        });
}

__dpct_inline__ void wait_at_least(const unsigned *flag, unsigned seq) {
    while ((int) (maya::gpuport::dev_load((const unsigned *)flag) - seq) < 0) {
#if defined(DPCT_COMPATIBILITY_TEMP) && DPCT_COMPATIBILITY_TEMP >= 700
        /* DPCT1008: __nanosleep function is not defined in SYCL. This is a hardware-specific feature. Consult with your hardware vendor to find a replacement. */
        __nanosleep(100);
#endif
    }
}

void xfer_get_kernel(const Xfer x, const unsigned* flag, unsigned seq) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    pdl_wait();
    if (item_ct1.get_local_id(2) == 0) wait_at_least(flag, seq);
    /* DPCT1065: Consider replacing sycl::nd_item::barrier() with sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better performance if there is no access to global memory. */
    item_ct1.barrier();
    pdl_trigger();   // (after the wait, as wait_seq_kernel's)
    xfer_copy(x, true);
}

// Auto generated SYCL kernel wrapper used to migration kernel function pointer.
void xfer_get_kernel_wrapper(const Xfer x, const unsigned int *flag,
                             unsigned int seq) {
    sycl::queue queue = *dpct::kernel_launcher::_que;
    unsigned int localMemSize = dpct::kernel_launcher::_local_mem_size;
    sycl::nd_range<3> nr = dpct::kernel_launcher::_nr;

    auto exp_props = sycl::ext::oneapi::experimental::properties{
        sycl::ext::oneapi::experimental::use_root_sync};

    queue.parallel_for<dpct_kernel_name<class xfer_get_kernel_>>(
        nr, exp_props, [=](sycl::nd_item<3> item_ct1) {
            xfer_get_kernel(x, flag, seq);
        });
}

void wait_flags_kernel(const unsigned* flags, int n, int stride, unsigned seq) {
    pdl_wait();
    if (sycl::ext::oneapi::this_work_item::get_nd_item<3>().get_local_id(2) !=
        0) return;
#pragma unroll
    for (int i = 0; i < n; ++i) wait_at_least(flags + (size_t)i * stride, seq);
    /* DPCT1078: Consider replacing memory_order::acq_rel with memory_order::seq_cst for correctness if strong memory order restrictions are needed. */
    sycl::atomic_fence(sycl::memory_order::acq_rel, sycl::memory_scope::system);
    pdl_trigger();   // (after the wait, as wait_seq_kernel's)
}

// Auto generated SYCL kernel wrapper used to migration kernel function pointer.
void wait_flags_kernel_wrapper(const unsigned int *flags, int n, int stride,
                               unsigned int seq) {
    sycl::queue queue = *dpct::kernel_launcher::_que;
    unsigned int localMemSize = dpct::kernel_launcher::_local_mem_size;
    sycl::nd_range<3> nr = dpct::kernel_launcher::_nr;

    auto exp_props = sycl::ext::oneapi::experimental::properties{
        sycl::ext::oneapi::experimental::use_root_sync};

    queue.parallel_for<dpct_kernel_name<class wait_flags_kernel_>>(
        nr, exp_props, [=](sycl::nd_item<3> item_ct1) {
            wait_flags_kernel(flags, n, stride, seq);
        });
}

// a batch of table entries: *pairs[2i] = pairs[2i + 1] (the expert cache's recent slots, between windows)
void tab_set_kernel(const unsigned long long* __restrict__ pairs, int n) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    pdl_wait();
    pdl_trigger();
    const int i = item_ct1.get_group(2) * item_ct1.get_local_range(2) +
                  item_ct1.get_local_id(2);
    if (i < n) *(unsigned long long*) pairs[2 * i] = pairs[2 * i + 1];
}

// Auto generated SYCL kernel wrapper used to migration kernel function pointer.
void tab_set_kernel_wrapper(const unsigned long long *__restrict pairs, int n) {
    sycl::queue queue = *dpct::kernel_launcher::_que;
    unsigned int localMemSize = dpct::kernel_launcher::_local_mem_size;
    sycl::nd_range<3> nr = dpct::kernel_launcher::_nr;

    auto exp_props = sycl::ext::oneapi::experimental::properties{
        sycl::ext::oneapi::experimental::use_root_sync};

    queue.parallel_for<dpct_kernel_name<class tab_set_kernel_>>(
        nr, exp_props, [=](sycl::nd_item<3> item_ct1) {
            tab_set_kernel(pairs, n);
        });
}

void set_flag_kernel(unsigned* flag, unsigned v) {
    pdl_wait();
    pdl_trigger();
    /* DPCT1078: Consider replacing memory_order::acq_rel with memory_order::seq_cst for correctness if strong memory order restrictions are needed. */
    sycl::atomic_fence(sycl::memory_order::acq_rel, sycl::memory_scope::system);
    maya::gpuport::sys_store_mapped((unsigned *)flag, v);
}

// Auto generated SYCL kernel wrapper used to migration kernel function pointer.
void set_flag_kernel_wrapper(unsigned int *flag, unsigned int v) {
    sycl::queue queue = *dpct::kernel_launcher::_que;
    unsigned int localMemSize = dpct::kernel_launcher::_local_mem_size;
    sycl::nd_range<3> nr = dpct::kernel_launcher::_nr;

    auto exp_props = sycl::ext::oneapi::experimental::properties{
        sycl::ext::oneapi::experimental::use_root_sync};

    queue.parallel_for<dpct_kernel_name<class set_flag_kernel_>>(
        nr, exp_props, [=](sycl::nd_item<3> item_ct1) {
            set_flag_kernel(flag, v);
        });
}

// three members or more: a reduce-scatter and an all-gather in one launch, a block a contiguous range of the row cut
// in nm chunks.  The block puts its range of this member's partial out and flags it; once every member's flag of the
// range is up it sums chunk mi of the range in member order (ar_sum_kernel's sums, bit for bit), puts that out and
// flags it; once every member's sum flag is up it reads the other chunks' sums.  Each member reads about two rows over
// PCIe whatever nm is, where every member reading every other row grows with nm
/* DPCT1110: The total declared local variable size in device function ar_rs_kernel exceeds 128 bytes and may cause high register pressure. Consult with your hardware vendor to find the total register size available and adjust the code, or use smaller sub-group size to avoid high register pressure. */
void ar_rs_kernel(float *x, int n4, float *rows, float *sums, size_t stride,
                  unsigned *bflags, int nm, int mi, int slot, int slots,
                  unsigned seq) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    pdl_wait(); // (no pdl_trigger: it waits for the other members mid-kernel -
                // wait_seq_kernel's rule)
    sycl::float4 *x4 = (sycl::float4 *)x;
    const int per = (n4 + (int)item_ct1.get_group_range(2) - 1) /
                    (int)item_ct1.get_group_range(2);
    const int lo = item_ct1.get_group(2) * per, hi = sycl::min(n4, lo + per),
              cs = (hi - lo + nm - 1) / nm;
    auto rflag = [&](int m) {
                              return bflags +
                                     (((size_t)m * slots + slot) * kArBlocks +
                                      sycl::ext::oneapi::this_work_item::
                                          get_nd_item<3>()
                                              .get_group(2)) *
                                         8; };
    auto sflag = [&](int m) {
        return bflags +
               ((((size_t)nm + m) * slots + slot) * kArBlocks +
                sycl::ext::oneapi::this_work_item::get_nd_item<3>().get_group(
                    2)) *
                   8;
    };
    auto row = [&](int m) {
                            return (sycl::float4 *)(rows + ((size_t)m * slots + slot) * stride); };
    sycl::float4 *sum = (sycl::float4 *)(sums + (size_t)slot * stride);
    if (lo < hi) {
        sycl::float4 *mine = row(mi);
#pragma unroll
        for (int q = lo + item_ct1.get_local_id(2); q < hi;
             q += item_ct1.get_local_range(2)) mine[q] = x4[q];
    }
    /* DPCT1078: Consider replacing memory_order::acq_rel with memory_order::seq_cst for correctness if strong memory order restrictions are needed. */
    sycl::atomic_fence(sycl::memory_order::acq_rel, sycl::memory_scope::system);
    /* DPCT1065: Consider replacing sycl::nd_item::barrier() with sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better performance if there is no access to global memory. */
    item_ct1.barrier();
    if (item_ct1.get_local_id(2) == 0) maya::gpuport::dev_store((unsigned *)rflag(mi), seq);
    if ((int)item_ct1.get_local_id(2) < nm &&
        (int)item_ct1.get_local_id(2) != mi)
        wait_at_least(rflag(item_ct1.get_local_id(2)), seq);
    /* DPCT1065: Consider replacing sycl::nd_item::barrier() with sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better performance if there is no access to global memory. */
    item_ct1.barrier();
    const int c0 = sycl::min(hi, lo + mi * cs), c1 = sycl::min(hi, c0 + cs);
    for (int q = c0 + item_ct1.get_local_id(2); q < c1;
         q += item_ct1.get_local_range(2)) {
        sycl::float4 v = sycl::float4(0.0f, 0.0f, 0.0f, 0.0f);
        for (int m = 0; m < nm; ++m) {
            const sycl::float4 p = m == mi ? x4[q] : ld_fresh(row(m) + q);
            if (m == 0) v = p;
            else {
                v.x() = maya::gpuport::fadd_rn(v.x(), p.x());
                v.y() = maya::gpuport::fadd_rn(v.y(), p.y());
                v.z() = maya::gpuport::fadd_rn(v.z(), p.z());
                v.w() = maya::gpuport::fadd_rn(v.w(), p.w());
            }
        }
        sum[q] = v;
        x4[q] = v;
    }
    /* DPCT1078: Consider replacing memory_order::acq_rel with memory_order::seq_cst for correctness if strong memory order restrictions are needed. */
    sycl::atomic_fence(sycl::memory_order::acq_rel, sycl::memory_scope::system);
    /* DPCT1065: Consider replacing sycl::nd_item::barrier() with sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better performance if there is no access to global memory. */
    item_ct1.barrier();
    if (item_ct1.get_local_id(2) == 0) maya::gpuport::dev_store((unsigned *)sflag(mi), seq);
    if ((int)item_ct1.get_local_id(2) < nm &&
        (int)item_ct1.get_local_id(2) != mi)
        wait_at_least(sflag(item_ct1.get_local_id(2)), seq);
    /* DPCT1065: Consider replacing sycl::nd_item::barrier() with sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better performance if there is no access to global memory. */
    item_ct1.barrier();
#pragma unroll
    for (int q = lo + item_ct1.get_local_id(2); q < hi;
         q += item_ct1.get_local_range(2))
        if (q < c0 || q >= c1) x4[q] = ld_fresh(sum + q);
}

// Auto generated SYCL kernel wrapper used to migration kernel function pointer.
void ar_rs_kernel_wrapper(float *x, int n4, float *rows, float *sums,
                          size_t stride, unsigned int *bflags, int nm, int mi,
                          int slot, int slots, unsigned int seq) {
    sycl::queue queue = *dpct::kernel_launcher::_que;
    unsigned int localMemSize = dpct::kernel_launcher::_local_mem_size;
    sycl::nd_range<3> nr = dpct::kernel_launcher::_nr;

    auto exp_props = sycl::ext::oneapi::experimental::properties{
        sycl::ext::oneapi::experimental::use_root_sync};

    queue.parallel_for<dpct_kernel_name<class ar_rs_kernel_>>(
        nr, exp_props, [=](sycl::nd_item<3> item_ct1) {
            ar_rs_kernel(x, n4, rows, sums, stride, bflags, nm, mi, slot, slots,
                         seq);
        });
}

// ar_rs_kernel with the rows and the sums in FP16 (DS4_AR_F16): half the bytes over PCIe.  Every member's partial is
// rounded to FP16 (the owner's too), summed in F32 in member order, the sum rounded to FP16 - and every member, the
// owner too, takes that rounded sum, so the members' copies of the stream stay the same
__dpct_inline__ sycl::uint2 to_h4(sycl::float4 v) {
    const sycl::half2 a = sycl::float2(v.x(), v.y())
                              .convert<sycl::half, sycl::rounding_mode::rte>(),
                      b = sycl::float2(v.z(), v.w())
                              .convert<sycl::half, sycl::rounding_mode::rte>();
    return sycl::uint2(*(const unsigned *)&a, *(const unsigned *)&b);
}
__dpct_inline__ sycl::float4 from_h4(sycl::uint2 u) {
    const sycl::float2
        a = (*(const sycl::half2 *)&u.x())
                .template convert<float, sycl::rounding_mode::automatic>(),
        b = (*(const sycl::half2 *)&u.y())
                .template convert<float, sycl::rounding_mode::automatic>();
    return sycl::float4(a.x(), a.y(), b.x(), b.y());
}
__dpct_inline__ sycl::float4
sat4(sycl::float4
         v) { // (FP16's range: a partial past it saturates instead of inf)
    const float m = 65504.0f;
    return sycl::float4(sycl::fmin(sycl::fmax(v.x(), -m), m),
                        sycl::fmin(sycl::fmax(v.y(), -m), m),
                        sycl::fmin(sycl::fmax(v.z(), -m), m),
                        sycl::fmin(sycl::fmax(v.w(), -m), m));
}
/* DPCT1110: The total declared local variable size in device function ar_rs16_kernel exceeds 128 bytes and may cause high register pressure. Consult with your hardware vendor to find the total register size available and adjust the code, or use smaller sub-group size to avoid high register pressure. */
void ar_rs16_kernel(float *x, int n4, float *rows, float *sums, size_t stride,
                    unsigned *bflags, int nm, int mi, int slot, int slots,
                    unsigned seq) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    pdl_wait(); // (no pdl_trigger: it waits for the other members mid-kernel -
                // wait_seq_kernel's rule)
    sycl::float4 *x4 = (sycl::float4 *)x;
    const int per = (n4 + (int)item_ct1.get_group_range(2) - 1) /
                    (int)item_ct1.get_group_range(2);
    const int lo = item_ct1.get_group(2) * per, hi = sycl::min(n4, lo + per),
              cs = (hi - lo + nm - 1) / nm;
    auto rflag = [&](int m) {
                              return bflags +
                                     (((size_t)m * slots + slot) * kArBlocks +
                                      sycl::ext::oneapi::this_work_item::
                                          get_nd_item<3>()
                                              .get_group(2)) *
                                         8; };
    auto sflag = [&](int m) {
        return bflags +
               ((((size_t)nm + m) * slots + slot) * kArBlocks +
                sycl::ext::oneapi::this_work_item::get_nd_item<3>().get_group(
                    2)) *
                   8;
    };
    auto row = [&](int m) {
                            return (sycl::uint2 *)(rows + ((size_t)m * slots + slot) * stride); };   // (FP16: half a row)
    sycl::uint2 *sum = (sycl::uint2 *)(sums + (size_t)slot * stride);
    if (lo < hi) {
        sycl::uint2 *mine = row(mi);
#pragma unroll
        for (int q = lo + item_ct1.get_local_id(2); q < hi;
             q += item_ct1.get_local_range(2)) mine[q] = to_h4(sat4(x4[q]));
    }
    /* DPCT1078: Consider replacing memory_order::acq_rel with memory_order::seq_cst for correctness if strong memory order restrictions are needed. */
    sycl::atomic_fence(sycl::memory_order::acq_rel, sycl::memory_scope::system);
    /* DPCT1065: Consider replacing sycl::nd_item::barrier() with sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better performance if there is no access to global memory. */
    item_ct1.barrier();
    if (item_ct1.get_local_id(2) == 0) maya::gpuport::dev_store((unsigned *)rflag(mi), seq);
    if ((int)item_ct1.get_local_id(2) < nm &&
        (int)item_ct1.get_local_id(2) != mi)
        wait_at_least(rflag(item_ct1.get_local_id(2)), seq);
    /* DPCT1065: Consider replacing sycl::nd_item::barrier() with sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better performance if there is no access to global memory. */
    item_ct1.barrier();
    const int c0 = sycl::min(hi, lo + mi * cs), c1 = sycl::min(hi, c0 + cs);
    for (int q = c0 + item_ct1.get_local_id(2); q < c1;
         q += item_ct1.get_local_range(2)) {
        sycl::float4 v = sycl::float4(0.0f, 0.0f, 0.0f, 0.0f);
        for (int m = 0; m < nm; ++m) {
            const sycl::uint2 u =
                m == mi ? to_h4(sat4(x4[q])) : ld_fresh(row(m) + q);
            const sycl::float4 p = from_h4(u);
            if (m == 0) v = p;
            else {
                v.x() = maya::gpuport::fadd_rn(v.x(), p.x());
                v.y() = maya::gpuport::fadd_rn(v.y(), p.y());
                v.z() = maya::gpuport::fadd_rn(v.z(), p.z());
                v.w() = maya::gpuport::fadd_rn(v.w(), p.w());
            }
        }
        const sycl::uint2 s16 = to_h4(sat4(v));
        sum[q] = s16;
        x4[q] = from_h4(s16);
    }
    /* DPCT1078: Consider replacing memory_order::acq_rel with memory_order::seq_cst for correctness if strong memory order restrictions are needed. */
    sycl::atomic_fence(sycl::memory_order::acq_rel, sycl::memory_scope::system);
    /* DPCT1065: Consider replacing sycl::nd_item::barrier() with sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better performance if there is no access to global memory. */
    item_ct1.barrier();
    if (item_ct1.get_local_id(2) == 0) maya::gpuport::dev_store((unsigned *)sflag(mi), seq);
    if ((int)item_ct1.get_local_id(2) < nm &&
        (int)item_ct1.get_local_id(2) != mi)
        wait_at_least(sflag(item_ct1.get_local_id(2)), seq);
    /* DPCT1065: Consider replacing sycl::nd_item::barrier() with sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better performance if there is no access to global memory. */
    item_ct1.barrier();
#pragma unroll
    for (int q = lo + item_ct1.get_local_id(2); q < hi;
         q += item_ct1.get_local_range(2))
        if (q < c0 || q >= c1) x4[q] = from_h4(ld_fresh(sum + q));
}

// Auto generated SYCL kernel wrapper used to migration kernel function pointer.
void ar_rs16_kernel_wrapper(float *x, int n4, float *rows, float *sums,
                            size_t stride, unsigned int *bflags, int nm, int mi,
                            int slot, int slots, unsigned int seq) {
    sycl::queue queue = *dpct::kernel_launcher::_que;
    unsigned int localMemSize = dpct::kernel_launcher::_local_mem_size;
    sycl::nd_range<3> nr = dpct::kernel_launcher::_nr;

    auto exp_props = sycl::ext::oneapi::experimental::properties{
        sycl::ext::oneapi::experimental::use_root_sync};
    dpct::has_capability_or_fail(queue.get_device(), {sycl::aspect::fp16});

    queue.parallel_for<dpct_kernel_name<class ar_rs16_kernel_>>(
        nr, exp_props, [=](sycl::nd_item<3> item_ct1) {
            ar_rs16_kernel(x, n4, rows, sums, stride, bflags, nm, mi, slot,
                           slots, seq);
        });
}

// allreduce_dma's pieces: this member's partial as FP16 (ar_rs16's rounding), its slice's sum from the members' FP16
// partials in member order, and the other slices' sums back to F32
void ar_to16_kernel(const sycl::float4 *__restrict__ x, int n4,
                    sycl::uint2 *__restrict__ h) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    pdl_wait();
    pdl_trigger();
#pragma unroll
    for (int q = item_ct1.get_group(2) * item_ct1.get_local_range(2) +
                 item_ct1.get_local_id(2);
         q < n4; q += item_ct1.get_group_range(2) * item_ct1.get_local_range(2))
        h[q] = to_h4(sat4(x[q]));
}

// Auto generated SYCL kernel wrapper used to migration kernel function pointer.
void ar_to16_kernel_wrapper(const sycl::float4 *__restrict x, int n4,
                            sycl::uint2 *__restrict h) {
    sycl::queue queue = *dpct::kernel_launcher::_que;
    unsigned int localMemSize = dpct::kernel_launcher::_local_mem_size;
    sycl::nd_range<3> nr = dpct::kernel_launcher::_nr;

    auto exp_props = sycl::ext::oneapi::experimental::properties{
        sycl::ext::oneapi::experimental::use_root_sync};
    dpct::has_capability_or_fail(queue.get_device(), {sycl::aspect::fp16});

    queue.parallel_for<dpct_kernel_name<class ar_to16_kernel_>>(
        nr, exp_props, [=](sycl::nd_item<3> item_ct1) {
            ar_to16_kernel(x, n4, h);
        });
}

void ar_sum16_kernel(sycl::float4 *x, sycl::uint2 *own,
                     const sycl::uint2 *__restrict__ peers, size_t pstride,
                     int nm, int mi, int q0, int q1) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    pdl_wait();
    pdl_trigger();
    for (int q = q0 + item_ct1.get_group(2) * item_ct1.get_local_range(2) +
                 item_ct1.get_local_id(2);
         q < q1;
         q += item_ct1.get_group_range(2) * item_ct1.get_local_range(2)) {
        sycl::float4 v = sycl::float4(0.0f, 0.0f, 0.0f, 0.0f);
        for (int m = 0; m < nm; ++m) {
            const sycl::float4 p = from_h4(
                m == mi ? own[q] : peers[(size_t)m * pstride + (q - q0)]);
            if (m == 0) v = p;
            else {
                v.x() = maya::gpuport::fadd_rn(v.x(), p.x());
                v.y() = maya::gpuport::fadd_rn(v.y(), p.y());
                v.z() = maya::gpuport::fadd_rn(v.z(), p.z());
                v.w() = maya::gpuport::fadd_rn(v.w(), p.w());
            }
        }
        const sycl::uint2 s16 = to_h4(sat4(v));
        own[q] = s16;
        x[q] = from_h4(s16);
    }
}

// Auto generated SYCL kernel wrapper used to migration kernel function pointer.
void ar_sum16_kernel_wrapper(sycl::float4 *x, sycl::uint2 *own,
                             const sycl::uint2 *__restrict peers,
                             size_t pstride, int nm, int mi, int q0, int q1) {
    sycl::queue queue = *dpct::kernel_launcher::_que;
    unsigned int localMemSize = dpct::kernel_launcher::_local_mem_size;
    sycl::nd_range<3> nr = dpct::kernel_launcher::_nr;

    auto exp_props = sycl::ext::oneapi::experimental::properties{
        sycl::ext::oneapi::experimental::use_root_sync};
    dpct::has_capability_or_fail(queue.get_device(), {sycl::aspect::fp16});

    queue.parallel_for<dpct_kernel_name<class ar_sum16_kernel_>>(
        nr, exp_props, [=](sycl::nd_item<3> item_ct1) {
            ar_sum16_kernel(x, own, peers, pstride, nm, mi, q0, q1);
        });
}

// (the H2D side by the SMs' loads from host memory, the copy engine left to the experts' streaming: a set's sums do
// not queue behind its batches) - the others' partials of slice [q0, q1) read in place, every member's at once
void ar_sum16_zc_kernel(sycl::float4 *x, sycl::uint2 *own,
                        const sycl::uint2 *rows, size_t rstride, int nm, int mi,
                        int q0, int q1) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    pdl_wait();
    pdl_trigger();
    for (int q = q0 + item_ct1.get_group(2) * item_ct1.get_local_range(2) +
                 item_ct1.get_local_id(2);
         q < q1;
         q += item_ct1.get_group_range(2) * item_ct1.get_local_range(2)) {
        sycl::uint2 u[8];
#pragma unroll
        for (int m = 0; m < 8; ++m)
            if (m < nm) u[m] = m == mi ? own[q] : ld_fresh(rows + (size_t) m * rstride + q);
        sycl::float4 v = sycl::float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll
        for (int m = 0; m < 8; ++m) {
            if (m >= nm) break;
            const sycl::float4 p = from_h4(u[m]);
            if (m == 0) v = p;
            else {
                v.x() = maya::gpuport::fadd_rn(v.x(), p.x());
                v.y() = maya::gpuport::fadd_rn(v.y(), p.y());
                v.z() = maya::gpuport::fadd_rn(v.z(), p.z());
                v.w() = maya::gpuport::fadd_rn(v.w(), p.w());
            }
        }
        const sycl::uint2 s16 = to_h4(sat4(v));
        own[q] = s16;
        x[q] = from_h4(s16);
    }
}

// Auto generated SYCL kernel wrapper used to migration kernel function pointer.
void ar_sum16_zc_kernel_wrapper(sycl::float4 *x, sycl::uint2 *own,
                                const sycl::uint2 *rows, size_t rstride, int nm,
                                int mi, int q0, int q1) {
    sycl::queue queue = *dpct::kernel_launcher::_que;
    unsigned int localMemSize = dpct::kernel_launcher::_local_mem_size;
    sycl::nd_range<3> nr = dpct::kernel_launcher::_nr;

    auto exp_props = sycl::ext::oneapi::experimental::properties{
        sycl::ext::oneapi::experimental::use_root_sync};
    dpct::has_capability_or_fail(queue.get_device(), {sycl::aspect::fp16});

    queue.parallel_for<dpct_kernel_name<class ar_sum16_zc_kernel_>>(
        nr, exp_props, [=](sycl::nd_item<3> item_ct1) {
            ar_sum16_zc_kernel(x, own, rows, rstride, nm, mi, q0, q1);
        });
}

void ar_from16_zc_kernel(sycl::float4 *x, const sycl::uint2 *hsum, int n4,
                         int q0, int q1, int r0 = 0) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    pdl_wait();
    pdl_trigger();
#pragma unroll
    for (int q = r0 + item_ct1.get_group(2) * item_ct1.get_local_range(2) +
                 item_ct1.get_local_id(2);
         q < n4; q += item_ct1.get_group_range(2) * item_ct1.get_local_range(2))
        if (q < q0 || q >= q1) x[q] = from_h4(ld_fresh(hsum + q));
}

// Auto generated SYCL kernel wrapper used to migration kernel function pointer.
void ar_from16_zc_kernel_wrapper(sycl::float4 *x, const sycl::uint2 *hsum,
                                 int n4, int q0, int q1, int r0 = 0) {
    sycl::queue queue = *dpct::kernel_launcher::_que;
    unsigned int localMemSize = dpct::kernel_launcher::_local_mem_size;
    sycl::nd_range<3> nr = dpct::kernel_launcher::_nr;

    auto exp_props = sycl::ext::oneapi::experimental::properties{
        sycl::ext::oneapi::experimental::use_root_sync};
    dpct::has_capability_or_fail(queue.get_device(), {sycl::aspect::fp16});

    queue.parallel_for<dpct_kernel_name<class ar_from16_zc_kernel_>>(
        nr, exp_props, [=](sycl::nd_item<3> item_ct1) {
            ar_from16_zc_kernel(x, hsum, n4, q0, q1, r0);
        });
}

// allreduce_dma's FP32 wire (DS4_AR_F16=0): ar_sum16_zc_kernel and ar_from16_zc_kernel with the partials as they are,
// summed in member order (ar_rs_kernel's arithmetic) - this member's from x, the others' read in place from host memory
/* DPCT1110: The total declared local variable size in device function ar_sum_zc_kernel exceeds 128 bytes and may cause high register pressure. Consult with your hardware vendor to find the total register size available and adjust the code, or use smaller sub-group size to avoid high register pressure. */
void ar_sum_zc_kernel(sycl::float4 *x, const sycl::float4 *rows, size_t rstride,
                      int nm, int mi, int q0, int q1) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    pdl_wait();
    pdl_trigger();
    for (int q = q0 + item_ct1.get_group(2) * item_ct1.get_local_range(2) +
                 item_ct1.get_local_id(2);
         q < q1;
         q += item_ct1.get_group_range(2) * item_ct1.get_local_range(2)) {
        sycl::float4 u[8];
#pragma unroll
        for (int m = 0; m < 8; ++m)
            if (m < nm) u[m] = m == mi ? x[q] : ld_fresh(rows + (size_t) m * rstride + q);
        sycl::float4 v = u[0];
#pragma unroll
        for (int m = 1; m < 8; ++m) {
            if (m >= nm) break;
            v.x() = maya::gpuport::fadd_rn(v.x(), u[m].x());
            v.y() = maya::gpuport::fadd_rn(v.y(), u[m].y());
            v.z() = maya::gpuport::fadd_rn(v.z(), u[m].z());
            v.w() = maya::gpuport::fadd_rn(v.w(), u[m].w());
        }
        x[q] = v;
    }
}

// Auto generated SYCL kernel wrapper used to migration kernel function pointer.
void ar_sum_zc_kernel_wrapper(sycl::float4 *x, const sycl::float4 *rows,
                              size_t rstride, int nm, int mi, int q0, int q1) {
    sycl::queue queue = *dpct::kernel_launcher::_que;
    unsigned int localMemSize = dpct::kernel_launcher::_local_mem_size;
    sycl::nd_range<3> nr = dpct::kernel_launcher::_nr;

    auto exp_props = sycl::ext::oneapi::experimental::properties{
        sycl::ext::oneapi::experimental::use_root_sync};

    queue.parallel_for<dpct_kernel_name<class ar_sum_zc_kernel_>>(
        nr, exp_props, [=](sycl::nd_item<3> item_ct1) {
            ar_sum_zc_kernel(x, rows, rstride, nm, mi, q0, q1);
        });
}

void ar_from_zc_kernel(sycl::float4 *x, const sycl::float4 *hsum, int n4,
                       int q0, int q1, int r0) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    pdl_wait();
    pdl_trigger();
#pragma unroll
    for (int q = r0 + item_ct1.get_group(2) * item_ct1.get_local_range(2) +
                 item_ct1.get_local_id(2);
         q < n4; q += item_ct1.get_group_range(2) * item_ct1.get_local_range(2))
        if (q < q0 || q >= q1) x[q] = ld_fresh(hsum + q);
}

// Auto generated SYCL kernel wrapper used to migration kernel function pointer.
void ar_from_zc_kernel_wrapper(sycl::float4 *x, const sycl::float4 *hsum,
                               int n4, int q0, int q1, int r0) {
    sycl::queue queue = *dpct::kernel_launcher::_que;
    unsigned int localMemSize = dpct::kernel_launcher::_local_mem_size;
    sycl::nd_range<3> nr = dpct::kernel_launcher::_nr;

    auto exp_props = sycl::ext::oneapi::experimental::properties{
        sycl::ext::oneapi::experimental::use_root_sync};

    queue.parallel_for<dpct_kernel_name<class ar_from_zc_kernel_>>(
        nr, exp_props, [=](sycl::nd_item<3> item_ct1) {
            ar_from_zc_kernel(x, hsum, n4, q0, q1, r0);
        });
}

void ar_from16_kernel(sycl::float4 *x, const sycl::uint2 *__restrict__ h,
                      int n4, int q0, int q1) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    pdl_wait();
    pdl_trigger();
#pragma unroll
    for (int q = item_ct1.get_group(2) * item_ct1.get_local_range(2) +
                 item_ct1.get_local_id(2);
         q < n4; q += item_ct1.get_group_range(2) * item_ct1.get_local_range(2))
        if (q < q0 || q >= q1) x[q] = from_h4(h[q]);
}

// Auto generated SYCL kernel wrapper used to migration kernel function pointer.
void ar_from16_kernel_wrapper(sycl::float4 *x, const sycl::uint2 *__restrict h,
                              int n4, int q0, int q1) {
    sycl::queue queue = *dpct::kernel_launcher::_que;
    unsigned int localMemSize = dpct::kernel_launcher::_local_mem_size;
    sycl::nd_range<3> nr = dpct::kernel_launcher::_nr;

    auto exp_props = sycl::ext::oneapi::experimental::properties{
        sycl::ext::oneapi::experimental::use_root_sync};
    dpct::has_capability_or_fail(queue.get_device(), {sycl::aspect::fp16});

    queue.parallel_for<dpct_kernel_name<class ar_from16_kernel_>>(
        nr, exp_props, [=](sycl::nd_item<3> item_ct1) {
            ar_from16_kernel(x, h, n4, q0, q1);
        });
}

// x[i] = the members' partials summed in member order (this member's from x, the others' from their host rows)
void ar_sum_kernel(float* x, int n4, const float* peers, size_t stride,
                                                         const unsigned* flags, int nm, int mi, int slot, int slots,
                                                         unsigned seq) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    pdl_wait(); // (no pdl_trigger: it waits for the other members mid-kernel -
                // wait_seq_kernel's rule)
    if (item_ct1.get_local_id(2) == 0)
#pragma unroll
        for (int m = 0; m < nm; ++m)
            if (m != mi) wait_at_least(flags + ((size_t) m * slots + slot) * 32, seq);
    /* DPCT1065: Consider replacing sycl::nd_item::barrier() with sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better performance if there is no access to global memory. */
    item_ct1.barrier();
    for (int q = item_ct1.get_group(2) * item_ct1.get_local_range(2) +
                 item_ct1.get_local_id(2);
         q < n4;
         q += item_ct1.get_group_range(2) * item_ct1.get_local_range(2)) {
        sycl::float4 v = sycl::float4(0.0f, 0.0f, 0.0f, 0.0f);
        for (int m = 0; m < nm; ++m) {
            const sycl::float4 p =
                m == mi
                    ? ((const sycl::float4 *)x)[q]
                    : ld_fresh(
                          (const sycl::float4 *)(peers +
                                                 ((size_t)m * slots + slot) *
                                                     stride) +
                          q);
            if (m == 0) v = p;
            else {
                v.x() = maya::gpuport::fadd_rn(v.x(), p.x());
                v.y() = maya::gpuport::fadd_rn(v.y(), p.y());
                v.z() = maya::gpuport::fadd_rn(v.z(), p.z());
                v.w() = maya::gpuport::fadd_rn(v.w(), p.w());
            }
        }
        ((sycl::float4 *)x)[q] = v;
    }
}

// Auto generated SYCL kernel wrapper used to migration kernel function pointer.
void ar_sum_kernel_wrapper(float *x, int n4, const float *peers, size_t stride,
                           const unsigned int *flags, int nm, int mi, int slot,
                           int slots, unsigned int seq) {
    sycl::queue queue = *dpct::kernel_launcher::_que;
    unsigned int localMemSize = dpct::kernel_launcher::_local_mem_size;
    sycl::nd_range<3> nr = dpct::kernel_launcher::_nr;

    auto exp_props = sycl::ext::oneapi::experimental::properties{
        sycl::ext::oneapi::experimental::use_root_sync};

    queue.parallel_for<dpct_kernel_name<class ar_sum_kernel_>>(
        nr, exp_props, [=](sycl::nd_item<3> item_ct1) {
            ar_sum_kernel(x, n4, peers, stride, flags, nm, mi, slot, slots,
                          seq);
        });
}

#if defined(MAYA_USE_HIP) || defined(DS4_CUDA_PEER_AR)
__global__ void __launch_bounds__(kThreads) ar_peer_kernel(float* x, int n4, PeerAr a, int mi, unsigned seq) {
    __shared__ int ready;
    if (threadIdx.x == 0) ready = (*reinterpret_cast<volatile unsigned*>(a.error) & 1u) == 0;
    __syncthreads();
    if (!ready) return; // a previous timed-out call poisons all subsequently queued calls
    const int slot = int(seq & 1u);
    float4* peer = reinterpret_cast<float4*>(a.peer_recv + size_t(slot) * a.stride);
    const float4* received = reinterpret_cast<const float4*>(a.recv + size_t(slot) * a.stride);
    for (int q = blockIdx.x * blockDim.x + threadIdx.x; q < n4; q += gridDim.x * blockDim.x)
        peer[q] = reinterpret_cast<const float4*>(x)[q];
    // Every producer's stores must reach the peer before this block publishes completion.
    __threadfence_system();
    __syncthreads();
    const size_t fi = (size_t(slot) * kPeerArBlocks + blockIdx.x) * kPeerArFlagStride;
    if (threadIdx.x == 0) {
        *reinterpret_cast<volatile unsigned*>(a.peer_flags + fi) = seq;
        __threadfence_system();
        // Core cycle counters may move backwards on this hardware; use the steady clock.
        const uint64_t begin = uint64_t(wall_clock64());
        ready = 1;
        unsigned observed;
        while (int((observed = *reinterpret_cast<const volatile unsigned*>(a.flags + fi)) - seq) < 0) {
            const uint64_t elapsed = uint64_t(wall_clock64()) - begin;
            if (elapsed >= a.timeout_ticks) {
                if ((atomicOr(a.error, 1u) & 1u) == 0 && a.failure != nullptr) {
                    a.failure->sequence = seq;
                    a.failure->observed = observed;
                    a.failure->block = blockIdx.x;
                    a.failure->n4 = unsigned(n4);
                    a.failure->rank = unsigned(mi);
                    a.failure->elapsed_ticks = elapsed;
                    a.failure->timeout_ticks = a.timeout_ticks;
                    a.failure->captured = 1;
                }
                ready = 0;
                break;
            }
        }
        __threadfence_system();
    }
    __syncthreads();
    if (!ready) return;
    for (int q = blockIdx.x * blockDim.x + threadIdx.x; q < n4; q += gridDim.x * blockDim.x) {
        const float4 local = reinterpret_cast<const float4*>(x)[q];
        const float4 remote = ld_fresh(received + q);
        const float4 left = mi == 0 ? local : remote;
        const float4 right = mi == 0 ? remote : local;
        reinterpret_cast<float4*>(x)[q] = make_float4(__fadd_rn(left.x, right.x), __fadd_rn(left.y, right.y),
                                                    __fadd_rn(left.z, right.z), __fadd_rn(left.w, right.w));
    }
}
#endif

// two members (DS4_AR2, a chunk's all-reduces): the put and the sums pipelined.  Each block cuts its contiguous range
// of the row in pieces of kAr2Piece float4s, puts piece k out, flags it (its progress word: seq << 12 | k + 1, after a
// system fence) and then sums piece k - 1 - so a member's link carries its rows out while it reads the other's in,
// where xfer_put sent the whole row out before ar_sum_kernel read any in.  The other's rows come in 16 bytes a lane
// (ld_fresh_v).  The sums are ar_sum_kernel's: member 0's partial plus member 1's (__fadd_rn), bit for bit.  F16
// (DS4_AR2=2): both partials rounded to FP16 (saturating) on the wire - this member's own too - and summed in F32 in
// member order, so both members' copies stay the same; half the bytes.  A slot is written again two seqs on, after the
// other member read it: its kernel for that seq ended before it put the next one, which this member's next waited for
// (allreduce's argument).  np < 4096 (n4 < 2^31 over 64 blocks of kAr2Piece), so progress words never reach the next
// seq
// (DS4_AR_POST / DS4_LATE_POST) hc_post_kernel's expression for the four values v of row t at e0 .. e0 + 3 (e0 a multiple
// of 4).  With hc 4 a thread's residuals are four 16-byte loads and its outputs four 16-byte stores, the loops unrolled -
// the fused kernels run a block per 1024 values of a row, so the scalar form (64 dependent loads a thread) was a
// latency chain on a few multiprocessors.  Each value is hc_post_kernel's as gfx1100 runs it (its ISA: v_mul post y,
// then v_fmac comb res in j order), written out - the product rounded alone (__fmul_rn), then an fma a term
// (__fmaf_rn): unrolled, the plain expression let the compiler round comb_0 res_0 first and fold post y into it,
// other bits (2 Dec: the --bench first answer's drafts changed)
/* DPCT1110: The total declared local variable size in device function hc_post4 exceeds 128 bytes and may cause high register pressure. Consult with your hardware vendor to find the total register size available and adjust the code, or use smaller sub-group size to avoid high register pressure. */
__dpct_inline__ void hc_post4(const sycl::float4 v, int t, int e0,
                              const HcPost &hp) {
    const float* rr = hp.res + (size_t) t * hp.hc * hp.dim + e0;
    float* oo = hp.out + (size_t) t * hp.hc * hp.dim + e0;
    const float* pp = hp.post + (size_t) t * 8;
    const float* cc = hp.comb + (size_t) t * 64;
    if (hp.hc == 4) {
        sycl::float4 r[4];
#pragma unroll
        for (int j = 0; j < 4; ++j)
            r[j] = *(const sycl::float4 *)(rr + (size_t)j * hp.dim);
#pragma unroll
        for (int kk = 0; kk < 4; ++kk) {
            const float pk = pp[kk];
            sycl::float4 a =
                sycl::float4(maya::gpuport::fmul_rn(pk, v.x()), maya::gpuport::fmul_rn(pk, v.y()),
                             maya::gpuport::fmul_rn(pk, v.z()), maya::gpuport::fmul_rn(pk, v.w()));
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float c = cc[j * 4 + kk];
                a.x() = maya::gpuport::fmaf_rn(c, r[j].x(), a.x());
                a.y() = maya::gpuport::fmaf_rn(c, r[j].y(), a.y());
                a.z() = maya::gpuport::fmaf_rn(c, r[j].z(), a.z());
                a.w() = maya::gpuport::fmaf_rn(c, r[j].w(), a.w());
            }
            *(sycl::float4 *)(oo + (size_t)kk * hp.dim) = a;
        }
        return;
    }
    const float vv[4] = {v.x(), v.y(), v.z(), v.w()};
#pragma unroll
    for (int u = 0; u < 4; ++u)
        for (int kk = 0; kk < hp.hc; ++kk) {
            float acc = maya::gpuport::fmul_rn(pp[kk], vv[u]);
#pragma unroll
            for (int j = 0; j < hp.hc; ++j) acc =
                maya::gpuport::fmaf_rn(cc[j * hp.hc + kk], rr[(size_t)j * hp.dim + u], acc);
            oo[(size_t) kk * hp.dim + u] = acc;
        }
}
template <bool F16, bool kPost = false>
/* DPCT1110: The total declared local variable size in device function ar2_kernel exceeds 128 bytes and may cause high register pressure. Consult with your hardware vendor to find the total register size available and adjust the code, or use smaller sub-group size to avoid high register pressure. */
void ar2_kernel(float *x, int n4, float *rows, size_t stride, unsigned *pflags,
                int mi, int slot, int slots, unsigned seq,
                HcPost hp = HcPost()) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    sycl::float4 *x4 = (sycl::float4 *)x;
    const int per = (n4 + (int)item_ct1.get_group_range(2) - 1) /
                    (int)item_ct1.get_group_range(2);
    /* DPCT1064: Migrated min call is used in a macro/template definition and may not be valid for all macro/template uses. Adjust the code. */
    const int lo = sycl::min(n4, (int)((int)item_ct1.get_group(2) * per)),
              hi = sycl::min(n4, lo + per);
    const int np = (hi - lo + kAr2Piece - 1) / kAr2Piece;
    auto flag = [&](int m) {
                             return pflags +
                                    (((size_t)m * slots + slot) * kAr2Blocks +
                                     sycl::ext::oneapi::this_work_item::
                                         get_nd_item<3>()
                                             .get_group(2)) *
                                        16; };
    float* mine = rows + ((size_t) mi * slots + slot) * stride;
    const float* other = rows + ((size_t) (1 - mi) * slots + slot) * stride;
    const unsigned base = seq << 12;
    for (int k = 0; k <= np; ++k) {
        if (k < np) {   // put piece k
            const int q1 = sycl::min(hi, lo + (k + 1) * kAr2Piece);
#pragma unroll
            for (int q = lo + k * kAr2Piece + (int)item_ct1.get_local_id(2);
                 q < q1; q += item_ct1.get_local_range(2)) {
                if (F16)((sycl::uint2 *)mine)[q] = to_h4(sat4(x4[q]));
                else((sycl::float4 *)mine)[q] = x4[q];
            }
            /* DPCT1078: Consider replacing memory_order::acq_rel with memory_order::seq_cst for correctness if strong memory order restrictions are needed. */
            sycl::atomic_fence(sycl::memory_order::acq_rel,
                               sycl::memory_scope::system);
            /* DPCT1118: SYCL group functions and algorithms must be encountered in converged control flow. You may need to adjust the code. */
            /* DPCT1065: Consider replacing sycl::nd_item::barrier() with sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better performance if there is no access to global memory. */
            item_ct1.barrier();
            if (item_ct1.get_local_id(2) == 0) maya::gpuport::dev_store((unsigned *)flag(mi), base + (unsigned)k + 1u);
        }
        if (k > 0) {   // sum piece k - 1, once the other member flagged it
            if (item_ct1.get_local_id(2) == 0)
                wait_at_least(flag(1 - mi), base + (unsigned)k);
            /* DPCT1118: SYCL group functions and algorithms must be encountered in converged control flow. You may need to adjust the code. */
            /* DPCT1065: Consider replacing sycl::nd_item::barrier() with sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better performance if there is no access to global memory. */
            item_ct1.barrier();
            const int q1 = sycl::min(hi, lo + k * kAr2Piece);
            for (int q =
                     lo + (k - 1) * kAr2Piece + (int)item_ct1.get_local_id(2);
                 q < q1; q += item_ct1.get_local_range(2)) {
                const sycl::float4 a =
                    F16 ? from_h4(to_h4(sat4(x4[q]))) : x4[q];
                const sycl::float4 b =
                    F16 ? from_h4(ld_fresh_v((const sycl::uint2 *)other + q))
                        : ld_fresh_v((const sycl::float4 *)other + q);
                const sycl::float4 p = mi == 0 ? a : b, r = mi == 0 ? b : a;
                const sycl::float4 v = sycl::float4(
                    maya::gpuport::fadd_rn(p.x(), r.x()), maya::gpuport::fadd_rn(p.y(), r.y()),
                    maya::gpuport::fadd_rn(p.z(), r.z()), maya::gpuport::fadd_rn(p.w(), r.w()));
                x4[q] = v;
                if (kPost) {   // (DS4_AR_POST) hc_post_kernel's expression on each of the four sums (dim % 4 == 0)
                    const int t = (4 * q) / hp.dim;
                    hc_post4(v, t, 4 * q - t * hp.dim, hp);
                }
            }
        }
    }
}

// Auto generated SYCL kernel wrapper used to migration kernel function pointer.
template <bool F16, bool kPost = false>
void ar2_kernel_wrapper(float *x, int n4, float *rows, size_t stride,
                        unsigned int *pflags, int mi, int slot, int slots,
                        unsigned int seq, HcPost hp = HcPost()) {
    sycl::queue queue = *dpct::kernel_launcher::_que;
    unsigned int localMemSize = dpct::kernel_launcher::_local_mem_size;
    sycl::nd_range<3> nr = dpct::kernel_launcher::_nr;

    auto exp_props = sycl::ext::oneapi::experimental::properties{
        sycl::ext::oneapi::experimental::use_root_sync};
    dpct::has_capability_or_fail(queue.get_device(), {sycl::aspect::fp16});

    queue.parallel_for<dpct_kernel_name<class ar2_kernel_, dpct_kernel_scalar<F16>, dpct_kernel_scalar<kPost>>>(
        nr, exp_props, [=](sycl::nd_item<3> item_ct1) {
            ar2_kernel<F16, kPost>(x, n4, rows, stride, pflags, mi, slot, slots,
                                   seq, hp);
        });
}

// a thread a (token, value): every stream's value read before any is written
void hc_post_inplace_kernel(const float* __restrict__ y, float* h, const float* __restrict__ post,
                                       const float* __restrict__ comb, int dim, int hc) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    pdl_wait();
    pdl_trigger();
    const int e = item_ct1.get_group(2) * item_ct1.get_local_range(2) +
                  item_ct1.get_local_id(2),
              t = item_ct1.get_group(1);
    if (e >= dim) return;
    float* r = h + (size_t) t * hc * dim;
    float rv[8];
#pragma unroll
    for (int j = 0; j < hc; ++j) rv[j] = r[(size_t)j * dim + e];
    const float yv = y[(size_t) t * dim + e];
    for (int k = 0; k < hc; ++k) {
        float a = post[(size_t) t * 8 + k] * yv;
#pragma unroll
        for (int j = 0; j < hc; ++j) a +=
            comb[(size_t)t * 64 + j * hc + k] * rv[j];
        r[(size_t) k * dim + e] = a;
    }
}

// Auto generated SYCL kernel wrapper used to migration kernel function pointer.
void hc_post_inplace_kernel_wrapper(const float *__restrict y, float *h,
                                    const float *__restrict post,
                                    const float *__restrict comb, int dim,
                                    int hc) {
    sycl::queue queue = *dpct::kernel_launcher::_que;
    unsigned int localMemSize = dpct::kernel_launcher::_local_mem_size;
    sycl::nd_range<3> nr = dpct::kernel_launcher::_nr;

    auto exp_props = sycl::ext::oneapi::experimental::properties{
        sycl::ext::oneapi::experimental::use_root_sync};

    queue.parallel_for<dpct_kernel_name<class hc_post_inplace_kernel_>>(
        nr, exp_props, [=](sycl::nd_item<3> item_ct1) {
            hc_post_inplace_kernel(y, h, post, comb, dim, hc);
        });
}

void hc_mix_scale_kernel(const float* __restrict__ h, int hcdim, int n_mix,
                                                                float eps, float* mixes) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    pdl_wait();
    pdl_trigger();
    const int t = item_ct1.get_group(2);
    const float* x = h + (size_t) t * hcdim;
    float ss = 0.0f;
    for (int k = item_ct1.get_local_id(2) * 4; k < hcdim; k += kThreads * 4) {
        const sycl::float4 hv = *(const sycl::float4 *)(x + k);
        ss += hv.x() * hv.x() + hv.y() * hv.y() + hv.z() * hv.z() +
              hv.w() * hv.w();
    }
    ss = block_sum(ss);
    const float inv = sycl::rsqrt(ss / (float)hcdim + eps);
    if (item_ct1.get_local_id(2) < n_mix)
        mixes[(size_t)t * 32 + item_ct1.get_local_id(2)] *= inv;
}

// Auto generated SYCL kernel wrapper used to migration kernel function pointer.
void hc_mix_scale_kernel_wrapper(const float *__restrict h, int hcdim,
                                 int n_mix, float eps, float *mixes) {
    sycl::queue queue = *dpct::kernel_launcher::_que;
    unsigned int localMemSize = dpct::kernel_launcher::_local_mem_size;
    sycl::nd_range<3> nr = dpct::kernel_launcher::_nr;

    auto exp_props = sycl::ext::oneapi::experimental::properties{
        sycl::ext::oneapi::experimental::use_root_sync};

    queue.parallel_for<dpct_kernel_name<class hc_mix_scale_kernel_>>(
        nr, exp_props,
        [=](sycl::nd_item<3> item_ct1) [[sycl::reqd_sub_group_size(32)]] {
            hc_mix_scale_kernel(h, hcdim, n_mix, eps, mixes);
        });
}

void engram_dequant_tok_kernel(const uint8_t* __restrict__ src, size_t per, int cols, int hd,
                                          float* __restrict__ out, int fmt) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    pdl_wait();
    pdl_trigger();
    const int r = item_ct1.get_group(2), t = r / cols, c = r - t * cols;
    const uint8_t* rows = src + (size_t) t * per + (size_t) c * hd;
    const uint8_t* scales = src + (size_t) t * per + (size_t) cols * hd + (size_t) c * (hd / 32);
    if (fmt != 0) {   // (ggml Q6_K / IQ4_NL / Q5_K blocks at the row's start: eg_block_value)
#pragma unroll
        for (int e = item_ct1.get_local_id(2); e < hd;
             e += item_ct1.get_local_range(2))
            out[(size_t) r * hd + e] = eg_block_value(rows, e, fmt);
        return;
    }
    for (int e = item_ct1.get_local_id(2); e < hd;
         e += item_ct1.get_local_range(2)) {
        const float hv = e4m3_value(rows[e]);
        const uint8_t sb = scales[e / 32];
        const float s =
            sb == 0xffu ? sycl::bit_cast<float>(0x7fc00000)
                        : (sb == 0 ? 5.877471754111438e-39f
                                   : sycl::bit_cast<float>((uint32_t)sb << 23));
        out[(size_t) r * hd + e] = hv * s;
    }
}

// Auto generated SYCL kernel wrapper used to migration kernel function pointer.
void engram_dequant_tok_kernel_wrapper(const uint8_t *__restrict src,
                                       size_t per, int cols, int hd,
                                       float *__restrict out, int fmt) {
    sycl::queue queue = *dpct::kernel_launcher::_que;
    unsigned int localMemSize = dpct::kernel_launcher::_local_mem_size;
    sycl::nd_range<3> nr = dpct::kernel_launcher::_nr;

    auto exp_props = sycl::ext::oneapi::experimental::properties{
        sycl::ext::oneapi::experimental::use_root_sync};
    dpct::has_capability_or_fail(queue.get_device(), {sycl::aspect::fp16});

    queue.parallel_for<dpct_kernel_name<class engram_dequant_tok_kernel_>>(
        nr, exp_props, [=](sycl::nd_item<3> item_ct1) {
            engram_dequant_tok_kernel(src, per, cols, hd, out, fmt);
        });
}

// a block a virtual slot: its picks counted (sort pass 1), or (fill) placed in token order by a block-wide scan
template <bool FILL>
void moe_sort_kernel(const int* __restrict__ idx, int T, int k,
                                                            const int* __restrict__ vs, int* bounds, int* row_tok,
                                                            int* pos) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    pdl_wait();
    pdl_trigger();
    const int slot = item_ct1.get_group(2);
    auto &warp_n = *sycl::ext::oneapi::group_local_memory_for_overwrite<
        int[kThreads / 32]>(
        sycl::ext::oneapi::this_work_item::get_work_group<3>());
    auto &base_s = *sycl::ext::oneapi::group_local_memory_for_overwrite<int>(
        sycl::ext::oneapi::this_work_item::get_work_group<3>());
    if (item_ct1.get_local_id(2) == 0) base_s = FILL ? bounds[slot] : 0;
    /* DPCT1065: Consider replacing sycl::nd_item::barrier() with sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better performance if there is no access to global memory. */
    item_ct1.barrier();
    const int lane = item_ct1.get_local_id(2) & 31,
              wp = item_ct1.get_local_id(2) >> 5;
    const int n = T * k;
    for (int q0 = 0; q0 < n; q0 += kThreads) {
        const int q = q0 + item_ct1.get_local_id(2);
        const int t = q / k, i = q - t * k;
        const bool hit = q < n && vs[idx[(size_t) t * kPicks + i]] == slot;
        const unsigned m = sycl::reduce_over_group(
            sycl::ext::oneapi::this_work_item::get_sub_group(),
            (0xffffffffu &
             (0x1 << sycl::ext::oneapi::this_work_item::get_sub_group()
                         .get_local_linear_id())) &&
                    hit
                ? (0x1 << sycl::ext::oneapi::this_work_item::get_sub_group()
                              .get_local_linear_id())
                : 0,
            sycl::ext::oneapi::plus<>());
        if (lane == 0) warp_n[wp] = sycl::popcount(m);
        /* DPCT1118: SYCL group functions and algorithms must be encountered in converged control flow. You may need to adjust the code. */
        /* DPCT1065: Consider replacing sycl::nd_item::barrier() with sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better performance if there is no access to global memory. */
        item_ct1.barrier();
        int before = 0, total = 0;
#pragma unroll
        for (int w = 0; w < kThreads / 32; ++w) {
            if (w < wp) before += warp_n[w];
            total += warp_n[w];
        }
        if (FILL && hit) {
            const int r =
                base_s + before + sycl::popcount(m & ((1u << lane) - 1u));
            row_tok[r] = t;
            pos[(size_t) t * kPicks + i] = r;
        }
        /* DPCT1118: SYCL group functions and algorithms must be encountered in converged control flow. You may need to adjust the code. */
        /* DPCT1065: Consider replacing sycl::nd_item::barrier() with sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better performance if there is no access to global memory. */
        item_ct1.barrier();
        if (item_ct1.get_local_id(2) == 0) base_s += total;
        /* DPCT1118: SYCL group functions and algorithms must be encountered in converged control flow. You may need to adjust the code. */
        /* DPCT1065: Consider replacing sycl::nd_item::barrier() with sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better performance if there is no access to global memory. */
        item_ct1.barrier();
    }
    if (!FILL && item_ct1.get_local_id(2) == 0) bounds[slot + 1] =
        base_s; // (the counts; the scan makes them bounds)
}

// Auto generated SYCL kernel wrapper used to migration kernel function pointer.
template <bool FILL>
void moe_sort_kernel_wrapper(const int *__restrict idx, int T, int k,
                             const int *__restrict vs, int *bounds,
                             int *row_tok, int *pos) {
    sycl::queue queue = *dpct::kernel_launcher::_que;
    unsigned int localMemSize = dpct::kernel_launcher::_local_mem_size;
    sycl::nd_range<3> nr = dpct::kernel_launcher::_nr;

    auto exp_props = sycl::ext::oneapi::experimental::properties{
        sycl::ext::oneapi::experimental::use_root_sync};

    queue.parallel_for<dpct_kernel_name<class moe_sort_kernel_, dpct_kernel_scalar<FILL>>>(
        nr, exp_props,
        [=](sycl::nd_item<3> item_ct1) [[sycl::reqd_sub_group_size(32)]] {
            moe_sort_kernel<FILL>(idx, T, k, vs, bounds, row_tok, pos);
        });
}

void bounds_scan_kernel(int* bounds, int n_vs) {   // one thread: bounds[0] = 0, bounds[s + 1] += bounds[s]
    pdl_wait();
    pdl_trigger();
    if (sycl::ext::oneapi::this_work_item::get_nd_item<3>().get_local_id(2) !=
        0) return;
    bounds[0] = 0;
#pragma unroll
    for (int s = 0; s < n_vs; ++s) bounds[s + 1] += bounds[s];
}

// Auto generated SYCL kernel wrapper used to migration kernel function pointer.
void bounds_scan_kernel_wrapper(int *bounds, int n_vs) {
    sycl::queue queue = *dpct::kernel_launcher::_que;
    unsigned int localMemSize = dpct::kernel_launcher::_local_mem_size;
    sycl::nd_range<3> nr = dpct::kernel_launcher::_nr;

    auto exp_props = sycl::ext::oneapi::experimental::properties{
        sycl::ext::oneapi::experimental::use_root_sync};

    queue.parallel_for<dpct_kernel_name<class bounds_scan_kernel_>>(
        nr, exp_props, [=](sycl::nd_item<3> item_ct1) {
            bounds_scan_kernel(bounds, n_vs);
        });
}

void moe_combine_kernel(float* acc, const float* __restrict__ y, const int* __restrict__ pos,
                                   const float* __restrict__ w, int k, int r0, int r1, int dim) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    pdl_wait();
    pdl_trigger();
    const int e = item_ct1.get_group(2) * item_ct1.get_local_range(2) +
                  item_ct1.get_local_id(2),
              t = item_ct1.get_group(1);
    if (e >= dim) return;
    bool any = false;   // (a token without rows here leaves acc unread: a chunk's set covers a few of its tokens)
    for (int i = 0; i < k; ++i) {
        const int r = pos[(size_t) t * kPicks + i];
        any = any || (r >= r0 && r < r1);
    }
    if (!any) return;
    float a = acc[(size_t) t * dim + e];
    for (int i = 0; i < k; ++i) {
        const int r = pos[(size_t) t * kPicks + i];
        if (r < r0 || r >= r1) continue;
        a = maya::gpuport::fmaf_rn(w[(size_t) t * kPicks + i], y[(size_t) (r - r0) * dim + e], a);
    }
    acc[(size_t) t * dim + e] = a;
}

// Auto generated SYCL kernel wrapper used to migration kernel function pointer.
void moe_combine_kernel_wrapper(float *acc, const float *__restrict y,
                                const int *__restrict pos,
                                const float *__restrict w, int k, int r0,
                                int r1, int dim) {
    sycl::queue queue = *dpct::kernel_launcher::_que;
    unsigned int localMemSize = dpct::kernel_launcher::_local_mem_size;
    sycl::nd_range<3> nr = dpct::kernel_launcher::_nr;

    auto exp_props = sycl::ext::oneapi::experimental::properties{
        sycl::ext::oneapi::experimental::use_root_sync};

    queue.parallel_for<dpct_kernel_name<class moe_combine_kernel_>>(
        nr, exp_props, [=](sycl::nd_item<3> item_ct1) {
            moe_combine_kernel(acc, y, pos, w, k, r0, r1, dim);
        });
}

// logprob_rows: one block a row.  A value is the row's logit after the penalties (the window's ids marked in a shared
// bitmap, as the sampler marks them; only a marked id counts its window).  Each thread keeps its stride's running
// log-sum-exp and its k best in order (LpStride, ds4_logprobs.hpp); the block merges the sums, then takes the k best of
// the threads' lists a round at a time (each round's winner is the head of its own thread's list, which moves on)
constexpr int kLpThreads = 256;

/* DPCT1110: The total declared local variable size in device function logprob_rows_kernel exceeds 128 bytes and may cause high register pressure. Consult with your hardware vendor to find the total register size available and adjust the code, or use smaller sub-group size to avoid high register pressure. */
__dpct_inline__ void
logprob_rows_kernel(const float *__restrict__ logits, int V,
                    const int *__restrict__ hist, int h, float repeat,
                    float freq, float present, const int *__restrict__ ids,
                    int k, LogprobRow *__restrict__ out, uint8_t *dpct_local) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    auto lp_bits = (unsigned *)dpct_local;
    auto &sm = *sycl::ext::oneapi::group_local_memory_for_overwrite<float[32]>(
        sycl::ext::oneapi::this_work_item::get_work_group<3>());
    auto &ss = *sycl::ext::oneapi::group_local_memory_for_overwrite<float[32]>(
        sycl::ext::oneapi::this_work_item::get_work_group<3>());
    auto &si = *sycl::ext::oneapi::group_local_memory_for_overwrite<int[32]>(
        sycl::ext::oneapi::this_work_item::get_work_group<3>());
    auto &lse_sh = *sycl::ext::oneapi::group_local_memory_for_overwrite<float>(
        sycl::ext::oneapi::this_work_item::get_work_group<3>());
    auto &wv_sh = *sycl::ext::oneapi::group_local_memory_for_overwrite<float>(
        sycl::ext::oneapi::this_work_item::get_work_group<3>());
    auto &wi_sh = *sycl::ext::oneapi::group_local_memory_for_overwrite<int>(
        sycl::ext::oneapi::this_work_item::get_work_group<3>());
    const int t = item_ct1.get_group(2), tid = item_ct1.get_local_id(2),
              nt = item_ct1.get_local_range(2), lane = tid & 31, w = tid >> 5,
              nw = nt >> 5;
    const float* l = logits + (size_t) t * V;
    const int* hr = hist != nullptr && h > 0 ? hist + (size_t) t * h : nullptr;
    if (hr != nullptr) {
#pragma unroll
        for (int i = tid; i < (V + 31) >> 5; i += nt) lp_bits[i] = 0u;
        /* DPCT1118: SYCL group functions and algorithms must be encountered in converged control flow. You may need to adjust the code. */
        /* DPCT1065: Consider replacing sycl::nd_item::barrier() with sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better performance if there is no access to global memory. */
        item_ct1.barrier();
#pragma unroll
        for (int i = tid; i < h; i += nt)
            if (hr[i] >= 0 && hr[i] < V) dpct::atomic_fetch_or<
                sycl::access::address_space::generic_space>(
                &lp_bits[hr[i] >> 5], 1u << (hr[i] & 31));
        /* DPCT1118: SYCL group functions and algorithms must be encountered in converged control flow. You may need to adjust the code. */
        /* DPCT1065: Consider replacing sycl::nd_item::barrier() with sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better performance if there is no access to global memory. */
        item_ct1.barrier();
    }
    const auto val = [&](int v, uint8_t *dpct_local) {
        float x = l[v];
        if (hr != nullptr && ((lp_bits[v >> 5] >> (v & 31)) & 1u)) {
            int c = 0;
#pragma unroll
            for (int i = 0; i < h; ++i) c += hr[i] == v;
            x = lp_penalized(x, c, repeat, freq, present);
        }
        return x;
    };
    LpStride st;
#pragma unroll
    for (int v = tid; v < V; v += nt) st.push(val(v, dpct_local), v, k);
    float m = st.m, s = st.s;
    /* DPCT1108: '__shfl_xor_sync' was migrated with the experimental feature masked sub_group function which may not be supported by all compilers or runtimes. You may need to adjust the code. */
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) lse_merge(
        m, s,
        dpct::experimental::permute_sub_group_by_xor(
            0xffffffffu, sycl::ext::oneapi::this_work_item::get_sub_group(), m,
            o),
        dpct::experimental::permute_sub_group_by_xor(
            0xffffffffu, sycl::ext::oneapi::this_work_item::get_sub_group(), s,
            o));
    if (lane == 0) sm[w] = m, ss[w] = s;
    /* DPCT1065: Consider replacing sycl::nd_item::barrier() with sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better performance if there is no access to global memory. */
    item_ct1.barrier();
    if (tid == 0) {
#pragma unroll
        for (int i = 1; i < nw; ++i) lse_merge(m, s, sm[i], ss[i]);
        lse_sh = m == -INFINITY ? -INFINITY : m + sycl::log(s);
    }
    /* DPCT1065: Consider replacing sycl::nd_item::barrier() with sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better performance if there is no access to global memory. */
    item_ct1.barrier();
    const float lse = lse_sh;
    LogprobRow& o = out[t];
    if (tid == 0) {
        const int id = ids[t];
        o.id = id;
        o.lp = id >= 0 && id < V ? val(id, dpct_local) - lse
                                 : sycl::bit_cast<float>(0x7fc00000);
    }
    int n = 0, hp = 0;
    for (; n < k; ++n) {
        float bv = hp < st.tn ? st.tv[hp] : -INFINITY;
        int bi = hp < st.tn ? st.ti[hp] : 0x7fffffff;
        for (int q = 16; q > 0; q >>= 1) {
            /* DPCT1108: '__shfl_xor_sync' was migrated with the experimental feature masked sub_group function which may not be supported by all compilers or runtimes. You may need to adjust the code. */
            const float ov = dpct::experimental::permute_sub_group_by_xor(
                0xffffffffu, sycl::ext::oneapi::this_work_item::get_sub_group(),
                bv, q);
            /* DPCT1108: '__shfl_xor_sync' was migrated with the experimental feature masked sub_group function which may not be supported by all compilers or runtimes. You may need to adjust the code. */
            const int oi = dpct::experimental::permute_sub_group_by_xor(
                0xffffffffu, sycl::ext::oneapi::this_work_item::get_sub_group(),
                bi, q);
            if (lp_before(ov, oi, bv, bi)) bv = ov, bi = oi;
        }
        if (lane == 0) sm[w] = bv, si[w] = bi;
        /* DPCT1118: SYCL group functions and algorithms must be encountered in converged control flow. You may need to adjust the code. */
        /* DPCT1065: Consider replacing sycl::nd_item::barrier() with sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better performance if there is no access to global memory. */
        item_ct1.barrier();
        if (tid == 0) {
#pragma unroll
            for (int i = 1; i < nw; ++i)
                if (lp_before(sm[i], si[i], bv, bi)) bv = sm[i], bi = si[i];
            wv_sh = bv, wi_sh = bi;
        }
        /* DPCT1118: SYCL group functions and algorithms must be encountered in converged control flow. You may need to adjust the code. */
        /* DPCT1065: Consider replacing sycl::nd_item::barrier() with sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better performance if there is no access to global memory. */
        item_ct1.barrier();
        bv = wv_sh, bi = wi_sh;
        if (bi == 0x7fffffff) break;   // (every finite value listed)
        if (tid == 0) o.top[n] = bi, o.top_lp[n] = bv - lse;
        if (hp < st.tn && st.ti[hp] == bi) ++hp;   // (an id is in one thread's stride only)
    }
    if (tid == 0) o.n = n;
}

int cdiv(int a, int b) { return (a + b - 1) / b; }

}  // namespace

bool pdl_on() { return false; }

// MAYA_DS4_RESIDENT_SKIP_W / MAYA_DS4_RESIDENT_TOPK (MAYA_ names alias them), read once; 0 = off
namespace {
struct ResidentSkip {
    float w;
    int k;
};
ResidentSkip resident_skip() {
    static const ResidentSkip rs = [] {
        ResidentSkip r{0.0f, 0};
        if (const char* v = std::getenv("MAYA_DS4_RESIDENT_SKIP_W")) r.w = std::max(0.0f, std::min(0.9f, (float) std::atof(v)));
        if (const char* v = std::getenv("MAYA_DS4_RESIDENT_TOPK")) r.k = std::max(0, std::min(kPicks, std::atoi(v)));
        return r;
    }();
    return rs;
}
}  // namespace

void route_publish(const float *logits, const float *bias, int n, int k, int T,
                   float route_scale, const unsigned long long *vram,
                   const float *x, int dim, int *idx, float *w,
                   unsigned long long *plan_ptr, Req *req, unsigned seq,
                   dpct::queue_ptr s, const float *bias_vl, unsigned vl,
                   int na0, int na1, Resp *resp, int *cpu_any,
                   const unsigned *host_done, unsigned *count, float prior) {
    graphs::Dyn dyn;   // (MAYA_DS4_GRAPHS: req - the mailbox's ring slot - and the request's sequence)
    if (req == nullptr || host_done == nullptr) resp = nullptr;
    if (resp == nullptr) cpu_any = nullptr;
    const ResidentSkip rs = resident_skip();
    pdl_launch(dpct::wrapper_register(route_publish_kernel_wrapper).get(), T,
               512, 0, s, logits, bias, n, k, route_scale, vram, x, dim, idx, w,
               plan_ptr, req, vl != 0 ? bias_vl : nullptr, vl, cpu_any, rs.w,
               rs.k, count, prior > 0.0f ? prior : 0.0f);
    if (req != nullptr)
        pdl_launch(dpct::wrapper_register(publish_kernel_wrapper).get(), 1, 1,
                   0, s, req, T, seq, na0, na1, resp, cpu_any, host_done);
}
void route_ahead(const float *logits, const float *bias, int n, int m, int T,
                 Req *req, int off, dpct::queue_ptr s) {
    graphs::Dyn dyn;   // (MAYA_DS4_GRAPHS: req - the mailbox's ring slot)
    if (req != nullptr && m > 0 && T > 0 && n <= 1024 && off + m <= kAhead)
        pdl_launch(dpct::wrapper_register(route_ahead_kernel_wrapper).get(), T,
                   512, 0, s, logits, bias, n, m, req, off);
}
bool route_pair(const RoutePair &a, dpct::queue_ptr s) {
    graphs::Dyn dyn;   // (MAYA_DS4_GRAPHS: the mailbox's ring slot and the request's sequence, both inside)
    if (a.req == nullptr || a.n < 1 || a.n > 1024 || a.k < 1 || a.k > kPicks || a.a_n < 1 || a.a_n > 1024 || a.m < 1 ||
        a.off < 0 || a.off + a.m > kAhead || a.dim < 1 || a.dim > kMaxDim || a.T < 1 || a.T > kWin)
        return false;
    RoutePair b = a;
    const ResidentSkip rs = resident_skip();
    b.rs_w = rs.w, b.rs_k = rs.k;
    static const int warp_env = [] {   // DS4_ROUTE_WARP=1 (opt-in): each block's top k by one warp, the same picks
        const char* e = std::getenv("DS4_ROUTE_WARP");
        return e != nullptr && std::atoi(e) == 1 ? 1 : 0;
    }();
    b.warp_topk = warp_env;
    static const int pub_env = [] {   // DS4_PUB_FOLD=1 (opt-in): route_pair's last block publishes, no publish launch
        const char* e = std::getenv("DS4_PUB_FOLD");
        return e != nullptr && std::atoi(e) == 1 ? 1 : 0;
    }();
    if (!pub_env) b.pub_cnt = nullptr;
    raw_launch(dpct::wrapper_register(route_pair_kernel_wrapper).get(),
               dpct::dim3(2, (unsigned)b.T), 512, 0, s, b);
    /* DPCT1010: SYCL uses exceptions to report errors and does not use the error codes. The cudaGetLastError function call was replaced with 0. You need to rewrite this code. */
    if (0 !=
        0) return false; // (a routing that did not go in is never published)
    if (b.pub_cnt != nullptr) return true;   // (DS4_PUB_FOLD: published by the launch's last block)
    raw_launch(dpct::wrapper_register(publish_kernel_wrapper).get(), 1, 1, 0, s,
               a.req, a.T, a.seq, a.na0, a.na1, (Resp *)nullptr, (int *)nullptr,
               (const unsigned *)nullptr);
    /* DPCT1010: SYCL uses exceptions to report errors and does not use the error codes. The cudaGetLastError function call was replaced with 0. You need to rewrite this code. */
    return 0 == 0;
}
void wait_seq(const unsigned *seq_ptr, unsigned seq, dpct::queue_ptr s) {
    graphs::Dyn dyn;   // (MAYA_DS4_GRAPHS: the answer's ring slot and the sequence it must reach)
    pdl_launch(dpct::wrapper_register(wait_seq_kernel_wrapper).get(), 1, 32, 0,
               s, seq_ptr, seq);
}
void wait_seq_pf(const unsigned *seq_ptr, unsigned seq, const PfSet &pf,
                 unsigned *stop, unsigned tok, int blocks, dpct::queue_ptr s) {
    graphs::Dyn dyn;   // (MAYA_DS4_GRAPHS: the answer's ring slot and the sequence it must reach)
    pdl_launch(dpct::wrapper_register(wait_seq_pf_kernel_wrapper).get(),
               1 + std::max(1, blocks), 256, 0, s, seq_ptr, seq, pf, stop, tok);
}
// DS4_MOE_LATE_PART: a row's host answer (the CPU lane's / helper's weighted sum) added after the group's all-reduce,
// where the combine added it to the lead's partial before it - out[t] += part[t] for every row the answer flags, one
// F32 add, so every member that runs it on the same sums keeps the same bits
// (the answer is read as the combine kernels read it after their wait: plain loads - wait_seq_kernel's system fence
//  came first - 16 bytes a lane, the row's flag once a block: the reads cross the link, so their count is what costs)
void add_part_rows_kernel(float* out, int n4, const float* part, size_t stride, const int* flag) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    pdl_wait();
    pdl_trigger();
    const int t = item_ct1.get_group(1);
    auto &on = *sycl::ext::oneapi::group_local_memory_for_overwrite<int>(
        sycl::ext::oneapi::this_work_item::get_work_group<3>());
    if (item_ct1.get_local_id(2) == 0) on = flag[t];
    /* DPCT1065: Consider replacing sycl::nd_item::barrier() with sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better performance if there is no access to global memory. */
    item_ct1.barrier();
    if (on == 0) return;
    sycl::float4 *o = reinterpret_cast<sycl::float4 *>(out) + (size_t)t * n4;
    const sycl::float4 *p =
        reinterpret_cast<const sycl::float4 *>(part + (size_t)t * stride);
    for (int q = item_ct1.get_group(2) * item_ct1.get_local_range(2) +
                 item_ct1.get_local_id(2);
         q < n4;
         q += item_ct1.get_group_range(2) * item_ct1.get_local_range(2)) {
        const sycl::float4 a = o[q], b = p[q];
        o[q] = sycl::float4(maya::gpuport::fadd_rn(a.x(), b.x()), maya::gpuport::fadd_rn(a.y(), b.y()),
                            maya::gpuport::fadd_rn(a.z(), b.z()), maya::gpuport::fadd_rn(a.w(), b.w()));
    }
}

// Auto generated SYCL kernel wrapper used to migration kernel function pointer.
void add_part_rows_kernel_wrapper(float *out, int n4, const float *part,
                                  size_t stride, const int *flag) {
    sycl::queue queue = *dpct::kernel_launcher::_que;
    unsigned int localMemSize = dpct::kernel_launcher::_local_mem_size;
    sycl::nd_range<3> nr = dpct::kernel_launcher::_nr;

    auto exp_props = sycl::ext::oneapi::experimental::properties{
        sycl::ext::oneapi::experimental::use_root_sync};

    queue.parallel_for<dpct_kernel_name<class add_part_rows_kernel_>>(
        nr, exp_props, [=](sycl::nd_item<3> item_ct1) {
            add_part_rows_kernel(out, n4, part, stride, flag);
        });
}

// (DS4_LATE_POST) add_part_rows_kernel's threads and loads - a float4 of row t a thread, 16-byte reads of the answer -
// then hc_post_kernel's expression on each of the four sums (or the row's own values where the answer has none) into
// hp.out, and the sums into out as before: the same bits, hc_post's launch gone.  (333's DS4_PART_POST read the
// answer 4 bytes a thread and lost its launch to the slower reads)
void late_post_kernel(float* out, int n4, const float* part, size_t stride, const int* flag, HcPost hp) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    pdl_wait();
    pdl_trigger();
    const int t = item_ct1.get_group(1);
    auto &on = *sycl::ext::oneapi::group_local_memory_for_overwrite<int>(
        sycl::ext::oneapi::this_work_item::get_work_group<3>());
    if (item_ct1.get_local_id(2) == 0) on = flag[t];
    /* DPCT1065: Consider replacing sycl::nd_item::barrier() with sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better performance if there is no access to global memory. */
    item_ct1.barrier();
    sycl::float4 *o = reinterpret_cast<sycl::float4 *>(out) + (size_t)t * n4;
    const sycl::float4 *p =
        reinterpret_cast<const sycl::float4 *>(part + (size_t)t * stride);
    for (int q = item_ct1.get_group(2) * item_ct1.get_local_range(2) +
                 item_ct1.get_local_id(2);
         q < n4;
         q += item_ct1.get_group_range(2) * item_ct1.get_local_range(2)) {
        sycl::float4 v = o[q];
        if (on != 0) {
            const sycl::float4 b = p[q];
            v = sycl::float4(maya::gpuport::fadd_rn(v.x(), b.x()), maya::gpuport::fadd_rn(v.y(), b.y()),
                             maya::gpuport::fadd_rn(v.z(), b.z()), maya::gpuport::fadd_rn(v.w(), b.w()));
            o[q] = v;
        }
        hc_post4(v, t, 4 * q, hp);
    }
}

// Auto generated SYCL kernel wrapper used to migration kernel function pointer.
void late_post_kernel_wrapper(float *out, int n4, const float *part,
                              size_t stride, const int *flag, HcPost hp) {
    sycl::queue queue = *dpct::kernel_launcher::_que;
    unsigned int localMemSize = dpct::kernel_launcher::_local_mem_size;
    sycl::nd_range<3> nr = dpct::kernel_launcher::_nr;

    auto exp_props = sycl::ext::oneapi::experimental::properties{
        sycl::ext::oneapi::experimental::use_root_sync};

    queue.parallel_for<dpct_kernel_name<class late_post_kernel_>>(
        nr, exp_props, [=](sycl::nd_item<3> item_ct1) {
            late_post_kernel(out, n4, part, stride, flag, hp);
        });
}

bool late_post(float *out, int T, int dim, const float *part, size_t stride,
               const int *flag, const HcPost &hp, dpct::queue_ptr s) {
    if (T < 1 || dim % 4 != 0 || hp.dim != dim || hp.hc < 1 || hp.hc > 8 || hp.res == nullptr || hp.out == nullptr)
        return false;
    // (MAYA_DS4_GRAPHS: part and flag are the answer's ring slot - resps[slot], a slot a window - the late path's
    //  site moves with it and the replay re-feeds it; the static contract baked the first window's slot and every
    //  replay after read a stale one's answer - the DEBUG probe's find, a GSM8K flip now and then and a production
    //  serve's ring turning fast)
    graphs::Dyn dyn;
    pdl_launch(dpct::wrapper_register(late_post_kernel_wrapper).get(),
               dpct::dim3(std::max(1, cdiv(dim / 4, kThreads)), T), kThreads, 0,
               s, out, dim / 4, part, stride, flag, hp);
    return true;
}
void add_part_rows(float *out, int T, int dim, const float *part, size_t stride,
                   const int *flag, dpct::queue_ptr s) {
    // (dim and stride multiples of 4, out and part 16-byte aligned: a decode row's [D] floats, Resp's part rows)
    // (as late_post's: part / flag are the answer's ring slot, a slot a window under graphs)
    if (T > 0) {
        graphs::Dyn dyn;
        pdl_launch(dpct::wrapper_register(add_part_rows_kernel_wrapper).get(),
                   dpct::dim3(std::max(1, cdiv(dim / 4, kThreads)), T),
                   kThreads, 0, s, out, dim / 4, part, stride, flag);
    }
}
void helper_take(const Req *req, unsigned seq, int k, int dim,
                 const unsigned long long *tab, int n, unsigned long long *plan,
                 float *w, float *x, unsigned *ack, const unsigned *quit,
                 dpct::queue_ptr s) {
    auto exp_props = sycl::ext::oneapi::experimental::properties{
        sycl::ext::oneapi::experimental::use_root_sync};

    s->parallel_for<dpct_kernel_name<class helper_take_kernel_1f369a>>(
        sycl::nd_range<3>(sycl::range(1, 1, 256), sycl::range(1, 1, 256)),
        exp_props, [=](sycl::nd_item<3> item_ct1) {
            helper_take_kernel(req, seq, k, dim, tab, n, plan, w, x, ack, quit);
        });
}
void signal_seq(unsigned *flag, unsigned seq, dpct::queue_ptr s) {
    graphs::Dyn dyn;   // (MAYA_DS4_GRAPHS: the flag's sequence; the helper path never runs under graphs, the mark
    {
        auto exp_props = sycl::ext::oneapi::experimental::properties{
            sycl::ext::oneapi::experimental::use_root_sync};

        s->parallel_for<dpct_kernel_name<class signal_seq_kernel_43905e>>(
            sycl::nd_range<3>(sycl::range(1, 1, 1), sycl::range(1, 1, 1)),
            exp_props, [=](sycl::nd_item<3> item_ct1) {
                signal_seq_kernel(flag, seq);
            });
    } //  costs nothing and keeps the story straight)
}
void init_pre(float *pre, int T, dpct::queue_ptr s) {
    pdl_launch(dpct::wrapper_register(init_pre_kernel_wrapper).get(),
               cdiv(T * 8, 128), 128, 0, s, pre, T);
}

void embed(const uint16_t *rows, int T, float *h, int dim, int hc,
           dpct::queue_ptr s) {
    pdl_launch(dpct::wrapper_register(embed_kernel_wrapper).get(),
               dpct::dim3(cdiv(dim, kThreads), T), kThreads, 0, s, rows, h, dim,
               hc);
}

void finish(float *x, int n_vec, int len, long long stride, const Finish &f,
            dpct::queue_ptr s) {
    graphs::Dyn dyn;   // (MAYA_DS4_GRAPHS: f.pos - the window's RoPE position - and its packed-row destinations)
    if (len > kFinMax * kThreads) {
        std::fprintf(stderr, "ds4 finish: a vector of %d values is more than %d\n", len, kFinMax * kThreads);
        return;
    }
    if (n_vec <= 0) return;
    if (f.q8 != nullptr &&
        (f.q8d == nullptr || len % 32 != 0 || stride != len || f.dst != nullptr || f.pdst != nullptr)) {
        std::fprintf(stderr, "ds4 finish: int8 rows of %d values (stride %lld) not covered\n", len, stride);
        return;
    }
    if (f.pdst != nullptr) {
        if (f.quant < kKvFp8 || f.quant > kKvFp4p || len % 32 != 0) {
            std::fprintf(stderr, "ds4 finish: packed rows of quant %d, %d values not covered\n", f.quant, len);
            return;
        }
        pdl_launch(
            finish_kernel_wrapper<true>,
            n_vec, kThreads, 0, s, x, len, stride, f);
    } else
        pdl_launch(
            finish_kernel_wrapper<false>,
            n_vec, kThreads, 0, s, x, len, stride, f);
}
bool finish_rows(float *x, int n_vec, int len, long long stride,
                 const Finish &f, const FinishRows &r, dpct::queue_ptr s) {
    graphs::Dyn dyn;   // (MAYA_DS4_GRAPHS: every row's own position)
    if (len > kFinMax * kThreads || f.pdst != nullptr || f.q8 != nullptr || f.vpp < 1 || n_vec > kWin * f.vpp) {
        std::fprintf(stderr, "ds4 finish_rows: %d vectors of %d values (%d a row) not covered\n", n_vec, len, f.vpp);
        return false;
    }
    if (n_vec > 0)
        pdl_launch(dpct::wrapper_register(finish_rows_kernel_wrapper).get(),
                   n_vec, kThreads, 0, s, x, len, stride, f, r);
    return true;
}

void hc_mix(const float *h, const float *fn, int hcdim, int n_mix, int T,
            float eps, float *mixes, dpct::queue_ptr s) {
    pdl_launch(dpct::wrapper_register(hc_mix_kernel_wrapper).get(),
               dpct::dim3(n_mix, T), kThreads, 0, s, h, fn, hcdim, eps, mixes);
}
void hc_split(const float *mixes, const float *scale, const float *base, int hc,
              int iters, float hc_eps, int T, float *pre, float *post,
              float *comb, dpct::queue_ptr s) {
    pdl_launch(dpct::wrapper_register(hc_split_kernel_wrapper).get(), T, 32, 0,
               s, mixes, scale, base, hc, iters, hc_eps, pre, post, comb);
}
void hc_mix_split(const float *h, const float *fn, int hcdim, int n_mix, int T,
                  float eps, float *mixes, unsigned *cnt, const float *scale,
                  const float *base, int hc, int iters, float hc_eps,
                  float *pre, float *post, float *comb, dpct::queue_ptr s) {
    pdl_launch(dpct::wrapper_register(hc_mix_split_kernel_wrapper).get(),
               dpct::dim3(n_mix, T), kThreads, 0, s, h, fn, hcdim, eps, mixes,
               cnt, scale, base, hc, iters, hc_eps, pre, post, comb);
}
void hc_pre_norm(const float *h, const float *mix, const float *w, int dim,
                 int hc, int T, float eps, float *x, dpct::queue_ptr s) {
    pdl_launch(dpct::wrapper_register(hc_pre_norm_kernel_wrapper).get(), T,
               1024, 0, s, h, mix, w, dim, hc, eps, x);
}
void hc_post(const float *y, const float *res, const float *post,
             const float *comb, int dim, int hc, int T, float *out,
             dpct::queue_ptr s) {
    pdl_launch(dpct::wrapper_register(hc_post_kernel_wrapper).get(),
               dpct::dim3(cdiv(dim * hc, kThreads), T), kThreads, 0, s, y, res,
               post, comb, dim, hc, out);
}

void hc_post_inplace(const float *y, float *h, const float *post,
                     const float *comb, int dim, int hc, int T,
                     dpct::queue_ptr s) {
    pdl_launch(dpct::wrapper_register(hc_post_inplace_kernel_wrapper).get(),
               dpct::dim3(cdiv(dim, kThreads), T), kThreads, 0, s, y, h, post,
               comb, dim, hc);
}
void project_out(float *y, const float *r, float scale, int dim, int T,
                 dpct::queue_ptr s) {
    if (T > 0)
        raw_launch(dpct::wrapper_register(project_out_kernel_wrapper).get(), T,
                   1024, 0, s, y, r, scale, dim);
}
void hc_mix_scale(const float *h, int hcdim, int n_mix, int T, float eps,
                  float *mixes, dpct::queue_ptr s) {
    pdl_launch(dpct::wrapper_register(hc_mix_scale_kernel_wrapper).get(), T,
               kThreads, 0, s, h, hcdim, n_mix, eps, mixes);
}
void hc_split_pre_norm(const HcFuse &a, dpct::queue_ptr s, int T) {
    raw_launch(dpct::wrapper_register(hc_split_pre_norm_kernel_wrapper).get(),
               dpct::dim3(2, (unsigned)std::max(1, T)), 1024, 0, s, a);
}
void hc_msn(const HcMsn &a, dpct::queue_ptr s, int T) {
    if (T > 0) pdl_launch(dpct::wrapper_register(hc_msn_kernel_wrapper).get(),
                          dpct::dim3((a.n_mix + 3) / 4 + 1, T), 1024, 0, s, a);
}
void engram_dequant_tok(const uint8_t *src, size_t per, int cols, int T, int hd,
                        float *out, dpct::queue_ptr s, int fmt) {
    if (T > 0) pdl_launch(
        dpct::wrapper_register(engram_dequant_tok_kernel_wrapper).get(),
        T * cols, kThreads, 0, s, src, per, cols, hd, out, fmt);
}
void moe_sort(const int *idx, int T, int k, const int *vs, int n_vs,
              int *bounds, int *row_tok, int *pos, dpct::queue_ptr s) {
    pdl_launch(
        moe_sort_kernel_wrapper<false>,
        n_vs, kThreads, 0, s, idx, T, k, vs, bounds, row_tok, pos);
    pdl_launch(dpct::wrapper_register(bounds_scan_kernel_wrapper).get(), 1, 32,
               0, s, bounds, n_vs);
    pdl_launch(
        moe_sort_kernel_wrapper<true>,
        n_vs, kThreads, 0, s, idx, T, k, vs, bounds, row_tok, pos);
}
// (DS4_LANE_PARITY) the prompt path's expert sum in exact fixed point: each pick's w y (exact in F64) times 2^32,
// rounded to an integer once, summed in int64 - an exact, order-free sum, so the sets' order (VRAM slots first, then
// the streamed ones as they land: the placement's) no longer changes a bit of it; moe_x_finish adds it to acc after the
// layer's last set
void moe_combine_x_kernel(long long* acc, const float* __restrict__ y, const int* __restrict__ pos,
                                     const float* __restrict__ w, int k, int r0, int r1, int dim) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    pdl_wait();
    pdl_trigger();
    const int e = item_ct1.get_group(2) * item_ct1.get_local_range(2) +
                  item_ct1.get_local_id(2),
              t = item_ct1.get_group(1);
    if (e >= dim) return;
    long long a = 0;
    bool any = false;
    for (int i = 0; i < k; ++i) {
        const int r = pos[(size_t) t * kPicks + i];
        if (r < r0 || r >= r1) continue;
        const double p = (double) w[(size_t) t * kPicks + i] * (double) y[(size_t) (r - r0) * dim + e];
        a += sycl::vec<double, 1>{(p * 4294967296.0)}
                 .convert<long long, sycl::rounding_mode::rte>()[0];
        any = true;
    }
    if (any) acc[(size_t) t * dim + e] += a;
}

// Auto generated SYCL kernel wrapper used to migration kernel function pointer.
void moe_combine_x_kernel_wrapper(long long *acc, const float *__restrict y,
                                  const int *__restrict pos,
                                  const float *__restrict w, int k, int r0,
                                  int r1, int dim) {
    sycl::queue queue = *dpct::kernel_launcher::_que;
    unsigned int localMemSize = dpct::kernel_launcher::_local_mem_size;
    sycl::nd_range<3> nr = dpct::kernel_launcher::_nr;

    auto exp_props = sycl::ext::oneapi::experimental::properties{
        sycl::ext::oneapi::experimental::use_root_sync};
    dpct::has_capability_or_fail(queue.get_device(), {sycl::aspect::fp64});

    queue.parallel_for<dpct_kernel_name<class moe_combine_x_kernel_>>(
        nr, exp_props, [=](sycl::nd_item<3> item_ct1) {
            moe_combine_x_kernel(acc, y, pos, w, k, r0, r1, dim);
        });
}

void moe_x_finish_kernel(float* acc, const long long* __restrict__ acc64, size_t n) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    pdl_wait();
    pdl_trigger();
    const size_t i =
        (size_t)item_ct1.get_group(2) * item_ct1.get_local_range(2) +
        item_ct1.get_local_id(2);
    if (i >= n) return;
    acc[i] = maya::gpuport::fadd_rn(acc[i], sycl::vec<double, 1>{((double)acc64[i] * 2.3283064365386962890625e-10)}
            .convert<float, sycl::rounding_mode::rte>()[0]);
}

// Auto generated SYCL kernel wrapper used to migration kernel function pointer.
void moe_x_finish_kernel_wrapper(float *acc, const long long *__restrict acc64,
                                 size_t n) {
    sycl::queue queue = *dpct::kernel_launcher::_que;
    unsigned int localMemSize = dpct::kernel_launcher::_local_mem_size;
    sycl::nd_range<3> nr = dpct::kernel_launcher::_nr;

    auto exp_props = sycl::ext::oneapi::experimental::properties{
        sycl::ext::oneapi::experimental::use_root_sync};
    dpct::has_capability_or_fail(queue.get_device(), {sycl::aspect::fp64});

    queue.parallel_for<dpct_kernel_name<class moe_x_finish_kernel_>>(
        nr, exp_props, [=](sycl::nd_item<3> item_ct1) {
            moe_x_finish_kernel(acc, acc64, n);
        });
}

void moe_combine_x(long long *acc, const float *y, const int *pos,
                   const float *w, int T, int k, int r0, int r1, int dim,
                   dpct::queue_ptr s) {
    if (r1 > r0 && T > 0)
        pdl_launch(dpct::wrapper_register(moe_combine_x_kernel_wrapper).get(),
                   dpct::dim3(cdiv(dim, kThreads), T), kThreads, 0, s, acc, y,
                   pos, w, k, r0, r1, dim);
}
void moe_x_finish(float *acc, const long long *acc64, size_t n,
                  dpct::queue_ptr s) {
    if (n > 0)
        pdl_launch(dpct::wrapper_register(moe_x_finish_kernel_wrapper).get(),
                   (unsigned)((n + kThreads - 1) / kThreads), kThreads, 0, s,
                   acc, acc64, n);
}
void moe_combine(float *acc, const float *y, const int *pos, const float *w,
                 int T, int k, int r0, int r1, int dim, dpct::queue_ptr s) {
    if (r1 > r0 && T > 0)
        pdl_launch(dpct::wrapper_register(moe_combine_kernel_wrapper).get(),
                   dpct::dim3(cdiv(dim, kThreads), T), kThreads, 0, s, acc, y,
                   pos, w, k, r0, r1, dim);
}

void gemv_f16(const uint16_t *W, const float *x, int n, int k, int T,
              float alpha, float *y, dpct::queue_ptr s) {
    pdl_launch(dpct::wrapper_register(gemv_f16_kernel_wrapper).get(),
               dpct::dim3(cdiv(n, kThreads / 32), T), kThreads, 0, s, W, x, n,
               k, alpha, y);
}
#if defined(MAYA_USE_HIP)
// DS4_PROMPT_F16 (ds4_model.cu's prompt_f16): float c overwrites halves 2c and 2c + 1, so
// a row is walked from its end in blocks of 256 values: a block's halves read into registers, the block synced, then its
// floats written - they only cover halves of blocks already read
__device__ unsigned long long g_widen_bad = 0;
__global__ void __launch_bounds__(kThreads) widen_rows_f16_kernel(float* y0, int n, size_t ldy, int count_bad) {
    float* y = y0 + (size_t) blockIdx.x * ldy;
    const uint16_t* h = (const uint16_t*) y;
    const int nb = (n + kThreads - 1) / kThreads;
    for (int b = nb - 1; b >= 0; --b) {
        const int c = b * kThreads + (int) threadIdx.x;
        const float v = c < n ? __half2float(__ushort_as_half(h[c])) : 0.0f;
        if (count_bad && c < n && !isfinite(v)) atomicAdd(&g_widen_bad, 1ull);
        __syncthreads();
        if (c < n) y[c] = v;
        __syncthreads();
    }
}
void widen_rows_f16(float* y, int n, size_t ldy, int rows, cudaStream_t s, int count_bad) {
    if (rows > 0) pdl_launch(widen_rows_f16_kernel, dim3((unsigned) rows), kThreads, 0, s, y, n, ldy, count_bad);
}
unsigned long long widen_bad_take() {
    unsigned long long bad = 0;
    const unsigned long long zero = 0;
    if (hipMemcpyFromSymbol(&bad, HIP_SYMBOL(g_widen_bad), sizeof bad) != hipSuccess) return 0;
    if (bad != 0) (void) hipMemcpyToSymbol(HIP_SYMBOL(g_widen_bad), &zero, sizeof zero);
    return bad;
}
#endif
void gemv_f16_rows(const uint16_t *W, const float *x, size_t ldx, int n, int k,
                   int T, float alpha, float *y, size_t ldy,
                   dpct::queue_ptr s) {
    if (T > 0)
        pdl_launch(dpct::wrapper_register(gemv_f16_rows_kernel_wrapper).get(),
                   dpct::dim3(cdiv(n, kThreads / 32), cdiv(T, kRowsT)),
                   kThreads, 0, s, W, x, ldx, n, k, T, alpha, y, ldy);
}

// DS4_ROUTER_ROWS (upstream #1140): 1 (unset) the rows kernel for every T > 1, 2 a decode window's rows (T <= kWin) on
// the one-token kernel, 0 the one-token kernel for every T - read once for gemv_f32_t and gemv_f32_pair_t
static int router_rows_env() {
    static const int v = [] {
        const char* e = std::getenv("DS4_ROUTER_ROWS");
        return e != nullptr ? std::atoi(e) : 1;
    }();
    return v;
}
template <typename TW>
static bool gemv_f32_pair_t(const TW *W0, int n0, float *y0, const TW *W1,
                            int n1, float *y1, const float *x, int k,
                            dpct::queue_ptr s, int T, int ldy,
                            float *xdst = nullptr, size_t xpitch = 0,
                            bool *x_copied = nullptr) {
    if (x_copied != nullptr) *x_copied = false;
    if (n0 < 1 || n1 < 1 || k < 4 || k % 4 != 0 || T < 1 || T > kWin || (T > 1 && ldy < std::max(n0, n1)))
        return false;
    const int b0 = (int) cdiv(n0, kThreads / 32), b1 = (int) cdiv(n1, kThreads / 32);
    // (DS4_X_EARLY: x's rows into xdst by extra blocks; 16-byte rows only)
    const bool xc = xdst != nullptr && ((uintptr_t) xdst & 15u) == 0 && xpitch % 4 == 0 && ((uintptr_t) x & 15u) == 0 &&
                    (T == 1 || router_rows_env() == 0 || router_rows_env() == 2);
    const int bx = xc ? (int) cdiv(k / 4, kThreads) : 0;
    if (x_copied != nullptr) *x_copied = xc;
    if (T == 1)
        raw_launch(gemv_f32_pair_kernel_wrapper<TW>,
                   b0 + b1 + bx, kThreads, 0, s, W0, n0, y0, W1, n1, y1, x, k,
                   xc ? xdst : nullptr, xpitch);
    else if (router_rows_env() == 0 || router_rows_env() == 2)   // (DS4_ROUTER_ROWS 2 / 0: T <= kWin here)
        raw_launch(gemv_f32_pair_tok_kernel_wrapper<TW>,
                   dpct::dim3(b0 + b1 + bx, T), kThreads, 0, s, W0, n0, y0, W1,
                   n1, y1, x, k, ldy, xc ? xdst : nullptr, xpitch);
    else   // (=2, a window's rows)
        raw_launch(gemv_f32_pair_rows_kernel_wrapper<TW>,
                   dpct::dim3(b0 + b1, cdiv(T, kGemvT)), kThreads, 0, s, W0, n0,
                   y0, W1, n1, y1, x, k, T, ldy);
    /* DPCT1010: SYCL uses exceptions to report errors and does not use the error codes. The cudaGetLastError function call was replaced with 0. You need to rewrite this code. */
    return 0 == 0;
}
template <typename TW>
static void gemv_f32_t(const TW *W, const float *x, int n, int k, int T,
                       float *y, int ldy, dpct::queue_ptr s) {
    // DS4_ROUTER_ROWS=2: a decode window's rows (T <= kWin) take the one-token kernel on a grid of T rows of blocks.
    // The rows kernel stages x through shared memory (two barriers a 128-float4 chunk) and runs all kGemvT token
    // chains whatever T, which is latency, not bandwidth, on a router of a few MB; a prompt chunk keeps it (W read
    // once per kGemvT tokens).  The same bits either way.  Unset or 1: the rows kernel for every T > 1; 0: the
    // one-token kernel for every T
    const int rows_env = router_rows_env();
    if (T == 1 || (T > 0 && (rows_env == 0 || (rows_env == 2 && T <= kWin))))
        pdl_launch(
            gemv_f32_kernel_wrapper<TW>,
            dpct::dim3(cdiv(n, kThreads / 32), T), kThreads, 0, s, W, x, n, k,
            y, ldy);
    else if (T > 1)
        pdl_launch(gemv_f32_rows_kernel_wrapper<TW>,
                   dpct::dim3(cdiv(n, kThreads / 32), cdiv(T, kGemvT)),
                   kThreads, 0, s, W, x, n, k, T, y, ldy);
}
bool gemv_f32_pair(const float *W0, int n0, float *y0, const float *W1, int n1,
                   float *y1, const float *x, int k, dpct::queue_ptr s, int T,
                   int ldy, float *xdst, size_t xpitch, bool *x_copied) {
    return gemv_f32_pair_t(W0, n0, y0, W1, n1, y1, x, k, s, T, ldy, xdst, xpitch, x_copied);
}
void gemv_f32(const float *W, const float *x, int n, int k, int T, float *y,
              int ldy, dpct::queue_ptr s) {
    gemv_f32_t(W, x, n, k, T, y, ldy, s);
}
void gemv_f32(GateW W, const float *x, int n, int k, int T, float *y, int ldy,
              dpct::queue_ptr s) {
    if (W.h != nullptr) gemv_f32_t(W.h, x, n, k, T, y, ldy, s);
    else gemv_f32_t(W.f, x, n, k, T, y, ldy, s);
}
bool gemv_f32_pair(GateW W0, int n0, float *y0, GateW W1, int n1, float *y1,
                   const float *x, int k, dpct::queue_ptr s, int T, int ldy,
                   float *xdst, size_t xpitch, bool *x_copied) {
    if (x_copied != nullptr) *x_copied = false;
    if ((W0.h != nullptr) == (W1.h != nullptr))
        return W0.h != nullptr ? gemv_f32_pair_t(W0.h, n0, y0, W1.h, n1, y1, x, k, s, T, ldy, xdst, xpitch, x_copied)
                               : gemv_f32_pair_t(W0.f, n0, y0, W1.f, n1, y1, x, k, s, T, ldy, xdst, xpitch, x_copied);
    // (one router BF16, the other F32: each its own launch - a row's code and so its bits are the pair's)
    if (n0 < 1 || n1 < 1 || k < 4 || k % 4 != 0 || T < 1 || T > kWin || (T > 1 && ldy < std::max(n0, n1)))
        return false;
    gemv_f32(W0, x, n0, k, T, y0, T > 1 ? ldy : n0, s);
    gemv_f32(W1, x, n1, k, T, y1, T > 1 ? ldy : n1, s);
    /* DPCT1010: SYCL uses exceptions to report errors and does not use the error codes. The cudaGetLastError function call was replaced with 0. You need to rewrite this code. */
    return 0 == 0;
}

void route(const float *logits, const float *bias, int n, int k, int T,
           float route_scale, int *idx, float *w, dpct::queue_ptr s,
           const float *bias_vl, const VlBits *vl) {
    graphs::Dyn dyn;   // (MAYA_DS4_GRAPHS: the host-routed path's, too - it never runs under graphs, the mark costs nothing)
    static const VlBits none = {};
    pdl_launch(dpct::wrapper_register(route_kernel_wrapper).get(), T, 512, 0, s,
               logits, bias, n, k, route_scale, idx, w,
               vl != nullptr ? bias_vl : nullptr, vl != nullptr ? *vl : none);
}

void swiglu(const float *g, const float *u, int n, float lim, float *h,
            dpct::queue_ptr s) {
    if (n > 0) pdl_launch(dpct::wrapper_register(swiglu_kernel_wrapper).get(),
                          cdiv(n, kThreads), kThreads, 0, s, g, u, n, lim, h);
}
bool swiglu_q8(const float *g, const float *u, int n, float lim, float *h,
               int8_t *q, float *qd, dpct::queue_ptr s) {
    if (n % 32 != 0 || q == nullptr || qd == nullptr) return false;
    if (n > 0)
        raw_launch(dpct::wrapper_register(swiglu_q8_kernel_wrapper).get(),
                   cdiv(n, kThreads), kThreads, 0, s, g, u, n, lim, h, q, qd);
    return true;
}
bool copy_regions(const CopyRegions &r, dpct::queue_ptr s) {
    if (r.n < 1 || r.n > 4) return false;
    size_t most = 0;
    for (int k = 0; k < r.n; ++k) {
        if (r.bytes[k] % 4 != 0 || (uintptr_t) r.dst[k] % 4 != 0 || (uintptr_t) r.src[k] % 4 != 0) return false;
        most = std::max(most, r.bytes[k] / 4);
    }
    const unsigned bx = (unsigned) std::max<size_t>(1, std::min<size_t>(64, (most + kThreads - 1) / kThreads));
    raw_launch(dpct::wrapper_register(copy_regions_kernel_wrapper).get(),
               dpct::dim3(bx, (unsigned)r.n), kThreads, 0, s, r);
    return true;
}

void compress_win(const float *kv, const float *score, float *kv_state,
                  float *score_state, int ratio, int p0, int T, int d,
                  const float *w, float eps, float *latent, dpct::queue_ptr s) {
    graphs::Dyn dyn;   // (MAYA_DS4_GRAPHS: p0 - the compressor's window position)
    pdl_launch(dpct::wrapper_register(compress_kernel_wrapper).get(), 1, 512, 0,
               s, kv, score, kv_state, score_state, ratio, p0, T, d, w, eps,
               latent);
}

void index_score(const float *q, const float *w, const void *k, int heads,
                 int hd, int T, int n, const int *cand, int cand_stride,
                 int blk, const Rows &lim, float *out, long long out_stride,
                 dpct::queue_ptr s, int kfmt, bool tc) {
    graphs::Dyn dyn;   // (MAYA_DS4_GRAPHS: lim - the rows the query sees - and the grid its length sets)
    if (hd != 128 || heads > 32 || (kfmt != kKvFp4p && kfmt != kKvBf16)) {
        std::fprintf(stderr, "ds4 index_score: %d heads of %d (keys %d) not covered\n", heads, hd, kfmt);
        return;
    }
    if (n <= 0) return;
    // The tensor cores' kernel (RDNA 3 / 3.5: its WMMAs) sums the same exact products in another order than the CUDA
    // cores' one: the last bits differ and a long greedy run's tokens part after a while, the quality is the same
    // (perplexity 7.5366 both on 4 x 1024 tokens; a Gorgon Halo, DeepSeek EXL3 2.25: KL to the full-precision model 0.1649
    // against 0.1661, the same top token 91.08 / 91.07%) and long prompts read faster (+3 / +6 / +10% at 8K / 32K / 64K).
    // HIP: on by default on gfx11 (RDNA 3; gfx12 / RDNA 4 opt-in with DS4_INDEX_TC_GFX12=1; other archs keep the CUDA
    // cores' kernel), DS4_INDEX_TC=0 turns it off.
    // CUDA: opt-in, DS4_INDEX_TC=1 (compute capability 8.0+).
    static const int tc_env = [] {
        const char* e = std::getenv("DS4_INDEX_TC");
        return e == nullptr ? -1 : std::atoi(e) != 0 ? 1 : 0;
    }();
#if defined(MAYA_USE_HIP)
    static const bool tc_ok = tc_env != 0;
    if (tc_env == 0 && tc && kfmt == kKvFp4p) {
        static std::atomic<bool> said{false};
        if (!said.exchange(true)) std::fprintf(stderr, "ds4: the indexer's scores on the CUDA cores' kernel (DS4_INDEX_TC=0)\n");
    }
#else
    static const bool tc_ok = tc_env == 1;
#endif
    if (tc && tc_ok && kfmt == kKvFp4p) {   // (the tensor cores: a block a tile, looping, ~2 blocks an SM)
        static std::atomic<uint64_t> opted{0}, capable{0};   // (capable: compute capability 8.0+, CUDA - mma's int8; gfx11)
        static int sms[64] = {};
        int dev = 0;
        dev = dpct::get_current_device_id();
        if (!(opted.load(std::memory_order_relaxed) >> dev & 1u)) {
            int major = 0;
            major = dpct::get_device(dev).get_major_version();
#if !defined(MAYA_USE_HIP)
            if (major >= 8) {
                /* DPCT1026: The call to cudaFuncSetAttribute was removed because SYCL currently does not support corresponding setting. */
                /* DPCT1026: The call to cudaFuncSetAttribute was removed because SYCL currently does not support corresponding setting. */
                /* DPCT1026: The call to cudaFuncSetAttribute was removed because SYCL currently does not support corresponding setting. */
                /* DPCT1026: The call to cudaFuncSetAttribute was removed because SYCL currently does not support corresponding setting. */
                /* DPCT1026: The call to cudaFuncSetAttribute was removed because SYCL currently does not support corresponding setting. */
                /* DPCT1026: The call to cudaFuncSetAttribute was removed because SYCL currently does not support corresponding setting. */
                capable.fetch_or(1ull << dev);
                std::fprintf(stderr, "ds4: CUDA%d indexer scores on int8 tensor cores (DS4_INDEX_TC=1)\n", dev);
            } else {
                std::fprintf(stderr, "ds4: CUDA%d indexer scores on CUDA cores (DS4_INDEX_TC=1 needs compute capability 8.0+)\n", dev);
            }
#else
            (void) major;
            cudaDeviceProp p{};   // (RDNA 3/4: the same kernel on its WMMAs - its shared memory below 64 KB, no attribute)
            // (RDNA 4 / gfx12: opt-in, DS4_INDEX_TC_GFX12=1 - its own _gfx12 WMMA path; off it keeps the portable kernel)
            const char* g12 = std::getenv("DS4_INDEX_TC_GFX12");
            const bool gfx12_on = g12 && std::atoi(g12) == 1;
            if (cudaGetDeviceProperties(&p, dev) == cudaSuccess &&
                (std::strncmp(p.gcnArchName, "gfx11", 5) == 0 || (gfx12_on && std::strncmp(p.gcnArchName, "gfx12", 5) == 0))) {
                capable.fetch_or(1ull << dev);
                std::fprintf(stderr, "ds4: GPU%d (%s) the indexer's scores on the WMMAs (%s; DS4_INDEX_TC=0: off)\n", dev,
                             p.gcnArchName, std::strncmp(p.gcnArchName, "gfx12", 5) == 0 ? "DS4_INDEX_TC_GFX12=1"
                             : tc_env == 1 ? "DS4_INDEX_TC=1" : "the default on RDNA 3");
            }
#endif
            sms[dev & 63] = dpct::get_device(dev).get_max_compute_units();
            opted.fetch_or(1ull << dev);
        }
        // queries a block: 1 with candidates (each its own rows); else a decode window's all (up to 6), a slab's 4
#if defined(MAYA_USE_HIP)
        // (RDNA 3: a window of 5 or 6 queries in one block - 10 or 12 head tiles' accumulators a lane - ties or loses to
        //  the CUDA cores' kernel, measured on an RX 7900 XTX; it goes as two blocks of up to 3 queries instead)
        const int qt = cand != nullptr ? 1 : T <= 4 ? T : T <= 6 ? 3 : 4;
#else
        const int qt = cand != nullptr ? 1 : T <= 6 ? T : 4;
#endif
        if (capable.load(std::memory_order_relaxed) >> dev & 1u) {   // (else the CUDA cores' kernel below)
            const int qg = (T + qt - 1) / qt, ntiles = (n + 127) / 128;
            const int gx = std::max(1, std::min(ntiles, 2 * sms[dev & 63] / qg));
            const uint8_t* kp = (const uint8_t*) k;
            switch (qt) {
            case 1: index_tc_launch<1>(gx, qg, s, q, w, kp, heads, n, T, cand, cand_stride, blk, lim, out, out_stride, ntiles); break;
            case 2: index_tc_launch<2>(gx, qg, s, q, w, kp, heads, n, T, cand, cand_stride, blk, lim, out, out_stride, ntiles); break;
            case 3: index_tc_launch<3>(gx, qg, s, q, w, kp, heads, n, T, cand, cand_stride, blk, lim, out, out_stride, ntiles); break;
            case 5: index_tc_launch<5>(gx, qg, s, q, w, kp, heads, n, T, cand, cand_stride, blk, lim, out, out_stride, ntiles); break;
            case 6: index_tc_launch<6>(gx, qg, s, q, w, kp, heads, n, T, cand, cand_stride, blk, lim, out, out_stride, ntiles); break;
            default: index_tc_launch<4>(gx, qg, s, q, w, kp, heads, n, T, cand, cand_stride, blk, lim, out, out_stride, ntiles); break;
            }
            return;
        }
    }
    const dpct::dim3 grid(cdiv(n, kThreads), T);
#if defined(MAYA_USE_HIP)
    if (kfmt == kKvFp4p && hd == 128 && heads > 0 && heads <= 32) {
        static const bool sdot4_env = [] {
            const char* e = std::getenv("DS4_INDEX_SDOT4");
            return e != nullptr && std::atoi(e) != 0;
        }();
        if (sdot4_env) {
            static std::atomic<uint64_t> sdot4_checked{0}, sdot4_cap{0};
            int dev = 0;
            cudaGetDevice(&dev);
            if (!(sdot4_checked.load(std::memory_order_relaxed) >> dev & 1u)) {
                cudaDeviceProp p{};
                if (cudaGetDeviceProperties(&p, dev) == cudaSuccess && std::strncmp(p.gcnArchName, "gfx906", 6) == 0) {
                    sdot4_cap.fetch_or(1ull << dev);
                    std::fprintf(stderr, "ds4: GPU%d (%s) the indexer's scores on sdot4 int8 (DS4_INDEX_SDOT4=1)\n", dev,
                                 p.gcnArchName);
                }
                sdot4_checked.fetch_or(1ull << dev);
            }
            if (sdot4_cap.load(std::memory_order_relaxed) >> dev & 1u) {
                const size_t sdot_smem = (size_t) (heads * (hd / 4 + hd / 32) + heads) * sizeof(float);
                pdl_launch(index_score_sdot4_kernel<128>, grid, kThreads, sdot_smem, s, q, w, (const uint8_t*) k, heads,
                           n, cand, cand_stride, blk, lim, out, out_stride);
                return;
            }
        }
    }
#endif
    const size_t smem = (size_t) (heads * hd + heads) * sizeof(float);
    if (kfmt == kKvFp4p)
        pdl_launch(index_score_kernel_wrapper<128, kKvFp4p>,
                   grid, kThreads, smem, s, q, w, (const uint8_t *)k, nullptr,
                   heads, n, cand, cand_stride, blk, lim, out, out_stride);
    else
        pdl_launch(index_score_kernel_wrapper<128, kKvBf16>,
                   grid, kThreads, smem, s, q, w, (const uint8_t *)k, nullptr,
                   heads, n, cand, cand_stride, blk, lim, out, out_stride);
}

// whether the tensor cores' index_score kernel is on here (its one base the rows variant does not take)
bool index_rows_ok() {
    static const int tc_env = [] {
        const char* e = std::getenv("DS4_INDEX_TC");
        return e == nullptr ? -1 : std::atoi(e) != 0 ? 1 : 0;
    }();
#if defined(MAYA_USE_HIP)
    static const bool tc_ok = tc_env != 0;
#else
    static const bool tc_ok = tc_env == 1;
#endif
    return !tc_ok;
}

// index_score over the rows of several conversations (k_row[t] that row's conversation's keys, null: k's) - the
// portable kernel only, the same launches index_score's, each row's picks its per-run call's.  false: the tensor
// cores' kernel on (its one base), or the shapes not covered - the caller its per-run calls
bool index_score_rows(const float *q, const float *w, const void *const *k_row,
                      int heads, int hd, int T, int n, const int *cand,
                      int cand_stride, int blk, const Rows &lim, float *out,
                      long long out_stride, dpct::queue_ptr s, int kfmt) {
    if (hd != 128 || heads > 32 || (kfmt != kKvFp4p && kfmt != kKvBf16) || k_row == nullptr) {
        std::fprintf(stderr, "ds4 index_score_rows: %d heads of %d (keys %d, rows %p) not covered\n", heads, hd, kfmt,
                     (const void*) k_row);
        return false;
    }
    if (n <= 0 || T < 1 || T > kWin) return false;
    if (!index_rows_ok()) return false;   // (the tensor cores' kernel one base only)
    const size_t smem = (size_t) (heads * hd + heads) * sizeof(float);
    const dpct::dim3 grid(cdiv(n, kThreads), T);
    if (kfmt == kKvFp4p)
        pdl_launch(index_score_kernel_wrapper<128, kKvFp4p>,
                   grid, kThreads, smem, s, q, w, nullptr,
                   (const uint8_t *const *)k_row, heads, n, cand, cand_stride,
                   blk, lim, out, out_stride);
    else
        pdl_launch(index_score_kernel_wrapper<128, kKvBf16>,
                   grid, kThreads, smem, s, q, w, nullptr,
                   (const uint8_t *const *)k_row, heads, n, cand, cand_stride,
                   blk, lim, out, out_stride);
    return true;
}

void topk(const float *vals, long long stride, int T, const Rows &r,
          const int *cand, int cand_stride, int blk, int *out, int out_stride,
          dpct::queue_ptr s, const TopkScratch *sc) {
    graphs::Dyn dyn;   // (MAYA_DS4_GRAPHS: r - the rows the query sees - and the grid its length sets)
    if (sc != nullptr && T <= sc->T) {   // (a few long rows: spread over segments)
        int nmax = 0, kmax = 0;
        for (int t = 0; t < T; ++t) {
            int n = 0, k = 0;
            if (r.gen == 0) n = r.n[t], k = r.k[t];
            else {
                const int nn = (int) ((r.p0 + t + 1) / r.R), cb = std::min(r.ccap, (nn + r.blk - 1) / r.blk);
                switch (r.gen) {
                case 1: n = nn, k = std::min(r.kcap, nn); break;
                case 2: n = nn, k = cb; break;
                case 3: n = cb * r.blk, k = std::min(r.kcap, nn); break;
                default: n = (nn + r.blk - 1) / r.blk, k = r.kcap; break;
                }
            }
            nmax = std::max(nmax, n), kmax = std::max(kmax, k);
        }
        if (nmax >= kTopkSegMin && kmax <= sc->K) {
            const int P = std::min(sc->P, std::max(2, (nmax + kTopkSeg - 1) / kTopkSeg));
            pdl_launch(dpct::wrapper_register(topk_seg_kernel_wrapper).get(),
                       dpct::dim3(P, T), 1024, 0, s, vals, stride, r, P, sc->K,
                       sc->val, sc->idx, sc->cnt, sc->kth);
            static std::atomic<int> merge_cap[64];   // (each device's cap, its shared memory opted in; 0: not yet)
            int dev = 0;
            dev = dpct::get_current_device_id();
            int cap = merge_cap[dev & 63].load(std::memory_order_relaxed);
            if (cap == 0) {
                int optin = 0;
                /* DPCT1019: local_mem_size in SYCL is not a complete equivalent of cudaDevAttrMaxSharedMemoryPerBlockOptin in CUDA. You may need to adjust the code. */
                optin = dpct::get_device(dev).get_local_mem_size();
                cap = std::max(1024, std::min(kMergeCap, (optin - 4096) / 8)) & ~31;
                /* DPCT1026: The call to cudaFuncSetAttribute was removed because SYCL currently does not support corresponding setting. */
                merge_cap[dev & 63].store(cap, std::memory_order_relaxed);
            }
            pdl_launch(dpct::wrapper_register(topk_merge_kernel_wrapper).get(),
                       T, 1024, (size_t)cap * 8, s, r, P, sc->K, sc->val,
                       sc->idx, sc->cnt, sc->kth, cand, cand_stride, blk, out,
                       out_stride, cap);
            return;
        }
    }
    pdl_launch(dpct::wrapper_register(topk_kernel_wrapper).get(), T, 1024, 0, s,
               vals, stride, r, cand, cand_stride, blk, out, out_stride);
}

void cand_blocks(const float *score, long long stride, int T, const Rows &r,
                 int blk, float *bm, long long bm_stride, int *out,
                 int out_stride, dpct::queue_ptr s) {
    graphs::Dyn dyn;   // (MAYA_DS4_GRAPHS: r - the blocks the query sees)
    int nb_max = 1;
    Rows rb = r;
    if (r.gen != 0) {   // (a chunk: the widest query's blocks, made on the device per query)
        rb.gen = 4;
        rb.blk = blk;
        nb_max = cdiv((int) ((r.p0 + T) / r.R), blk);
    } else
        for (int t = 0; t < T; ++t) {
            rb.n[t] = cdiv(r.n[t], blk);
            rb.k[t] = r.k[t];
            nb_max = rb.n[t] > nb_max ? rb.n[t] : nb_max;
        }
    pdl_launch(dpct::wrapper_register(block_max_kernel_wrapper).get(),
               dpct::dim3(cdiv(nb_max, kThreads), T), kThreads, 0, s, score,
               stride, r, blk, bm, bm_stride);
    topk(bm, bm_stride, T, rb, nullptr, 0, 1, out, out_stride, s);
}

// the multiprocessors of the current device (cached a device)
static int sm_count() try {
    static std::atomic<int> cached[64];
    int dev = 0;
    if (DPCT_CHECK_ERROR(dev = dpct::get_current_device_id()) != 0 || dev < 0 ||
        dev >= 64) dev = 0;
    int v = cached[dev].load(std::memory_order_relaxed);
    if (v <= 0) {
        if (DPCT_CHECK_ERROR(
                v = dpct::get_device(dev).get_max_compute_units()) != 0 ||
            v <= 0) v = 1;
        cached[dev].store(v, std::memory_order_relaxed);
    }
    return v;
}
catch (sycl::exception const &exc) {
  std::cerr << exc.what() << "Exception caught at file:" << __FILE__
            << ", line:" << __LINE__ << std::endl;
  std::exit(1);
}

// sparse_attn_wmma_kernel's device: an RDNA 3 / 4 GPU (gfx11 / gfx12), unless DS4_ATTN_WMMA=0 (cached a device)
// ---------------------------------------------------------------- sparse attention on Volta / Turing's tensor cores
// A prompt chunk on a V100 (sm_70) or an RTX 20 (sm_75), whose tensor cores take FP16 only (no BF16, no int8 on sm_70):
// a block 16 heads of one query, its rows (window + selected, at most kV7Max) through wmma 16x16x16 in three phases -
// 1. every row's scores (S = Q K^T) into shared memory, 2. the softmax exactly in FP32 (no running rescale: all the
// scores are there), 3. O = P V.  FP16's range is made to fit by powers of two (exact): the key / value rows times 2^-4
// (the compressed rows reach ~2e5; FP16 stops at 65504), each head's query to a largest value of ~2^12, the
// probabilities times 2^14; the query and the probabilities as FP16 high + low parts (22 bits each, against the FP32 of
// the packed kernel and the BF16 high + low of the Ampere one), the rows exact (BF16 / FP4 x E4M3 values: within FP16's
// 11 bits).  The packed kernel's FP32 per row; here the tensor cores' sums.
constexpr int kV7Threads = 512;   // 16 warps: one block fills a V100's shared memory, so the warps come from the block
constexpr int kV7Max = 640, kV7LdQ = 520, kV7LdK = 40, kV7LdS = kV7Max + 8, kV7Rows1 = 256, kV7RowsV = 32;
constexpr float kV7RowScale = 0.0625f, kV7PScale = 16384.0f;
constexpr size_t kV7RegA = (size_t) 2 * 16 * kV7LdQ * 2;           // Q high / low; later the V rows, then O (floats)
constexpr size_t kV7RegB = (size_t) kV7Rows1 * kV7LdK * 2;         // phase 1's key rows, 32 values a pass
constexpr size_t kV7RegC = (size_t) 16 * kV7LdS * 4;               // S (floats); later P high / low (halves)
constexpr size_t kV7Smem = kV7RegA + kV7RegB + kV7RegC;
static_assert(kV7RegA >= (size_t) kV7RowsV * kV7LdQ * 2 && kV7RegA >= (size_t) 16 * 512 * 4, "region A");
static_assert(kV7RegC >= (size_t) 2 * 16 * kV7LdS * 2, "region C");
static_assert(kV7Smem <= 96 * 1024, "a V100's shared memory");
/* DPCT1110: The total declared local variable size in device function sparse_attn_v7_kernel exceeds 128 bytes and may cause high register pressure. Consult with your hardware vendor to find the total register size available and adjust the code, or use smaller sub-group size to avoid high register pressure. */
void sparse_attn_v7_kernel(const float *__restrict__ q,
                           const uint16_t *__restrict__ win,
                           const uint8_t *__restrict__ ckv,
                           const int *__restrict__ sel, int sel_stride,
                           AttnRows ar, const float *__restrict__ sink,
                           int heads, float scale, float *__restrict__ out,
                           uint8_t *dpct_local) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    pdl_wait();
    pdl_trigger();
#if !defined(MAYA_USE_HIP) &&                                                  \
    (!defined(DPCT_COMPATIBILITY_TEMP) || DPCT_COMPATIBILITY_TEMP >= 700)

    constexpr int d = 512, NW = kV7Threads / 32;
    auto v7_smem = (unsigned char *)dpct_local;
    sycl::half *Qh = (sycl::half *)v7_smem;
    sycl::half *Ql = Qh + 16 * kV7LdQ;
    sycl::half *Vs = (sycl::half *)v7_smem; // (phase 3: region A)
    float* Os = (float*) v7_smem;                          // (the end: region A)
    sycl::half *Ks = (sycl::half *)(v7_smem + kV7RegA);
    float* S = (float*) (v7_smem + kV7RegA + kV7RegB);
    sycl::half *Ph = (sycl::half *)(v7_smem + kV7RegA +
                                    kV7RegB); // (after the softmax: region C)
    sycl::half *Pl = Ph + 16 * kV7LdS;
    auto &qf = *sycl::ext::oneapi::group_local_memory_for_overwrite<float[16]>(
        sycl::ext::oneapi::this_work_item::get_work_group<3>());
    auto &den_s =
        *sycl::ext::oneapi::group_local_memory_for_overwrite<float[16]>(
            sycl::ext::oneapi::this_work_item::get_work_group<3>());
    const int hb = item_ct1.get_group(2) * 16, t = item_ct1.get_group(1);
    const int tid = (int)item_ct1.get_local_id(2), lane = tid & 31,
              warp = tid >> 5;
    int n_win, n_sel, w0;
    if (ar.gen) {
        const long long ta = ar.t0 + t, pa = ar.p0 + ta;
        const long long first = sycl::max((long long)ar.win - ar.p0, ta + 1);
        w0 = (int) first;
        n_win = (int) (ar.win + ta - first + 1);
        n_sel =
            ar.R > 0 ? (int)sycl::min((long long)ar.kcap, (pa + 1) / ar.R) : 0;
    } else {
        n_win = ar.nwin[t], n_sel = ar.nsel[t], w0 = ar.win0[t];
    }
    const int total = n_win + n_sel;   // (<= kV7Max: the caller's check)
    const uint16_t* wbase = win + (size_t) w0 * d;
    const int* sl = sel + (size_t) t * sel_stride;
    const size_t crow = kv_row_bytes(kKvFp4, d);
    {   // head `warp`'s query: to a largest value of ~2^12, as FP16 high + low
        const float* qr = q + ((size_t) t * heads + hb + warp) * d;
        float a = 0.0f;
#pragma unroll
        for (int c = lane; c < d; c += 32) a = sycl::fmax(a, sycl::fabs(qr[c]));
        /* DPCT1108: '__shfl_xor_sync' was migrated with the experimental feature masked sub_group function which may not be supported by all compilers or runtimes. You may need to adjust the code. */
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) a = sycl::fmax(
            a, dpct::experimental::permute_sub_group_by_xor(
                   0xffffffffu,
                   sycl::ext::oneapi::this_work_item::get_sub_group(), a, o));
        const int e =
            a > 0.0f
                ? (int)((sycl::bit_cast<unsigned int>(a) >> 23) & 0xffu) - 127
                : 0;
        const float up = sycl::ldexp(1.0f, 12 - e);
        for (int c = lane; c < d; c += 32) {
            const float v = qr[c] * up;
            const sycl::half hi =
                sycl::vec<float, 1>(v)
                    .convert<sycl::half, sycl::rounding_mode::rte>()[0];
            Qh[warp * kV7LdQ + c] = hi;
            Ql[warp * kV7LdQ + c] =
                sycl::vec<float, 1>(
                    v -
                    sycl::vec<sycl::half, 1>(hi)
                        .convert<float, sycl::rounding_mode::automatic>()[0])
                    .convert<sycl::half, sycl::rounding_mode::rte>()[0];
        }
        if (lane == 0) qf[warp] = scale / (up * kV7RowScale);   // (S as computed -> the scaled score)
    }
    // row j's values [v0, v0 + N): fetched into registers (in flight while the tensor cores work), then as FP16 times
    // 2^-4 into shared memory; zeros past the rows.  N 16 (phase 1) or 32 (phase 3)
    struct Raw {
        sycl::uint4 a[4];
        uint32_t sc;
        int kind;   // 0 none, 1 a window row (BF16), 2 a compressed row (FP4 codes, E4M3 scales a 16 values)
    };
    auto fetch = [&](int j, int v0, int N, Raw& r) {
        if (j >= total) {
            r.kind = 0;
        } else if (j < n_win) {
            const sycl::uint4 *src =
                (const sycl::uint4 *)(wbase + (size_t)j * d + v0);
            r.kind = 1;
#pragma unroll
            for (int i = 0; i < N / 8; ++i) r.a[i] = src[i];
        } else {
            const uint8_t* rr = ckv + (size_t) sl[j - n_win] * crow;
            r.kind = 2;
            if (N == 32) {
                r.a[0] = *(const sycl::uint4 *)(rr + v0 / 2);
                r.sc = (uint32_t) rr[256 + v0 / 16] | ((uint32_t) rr[256 + v0 / 16 + 1] << 8);
            } else {
                const sycl::uint2 c = *(const sycl::uint2 *)(rr + v0 / 2);
                r.a[0] = sycl::uint4(c.x(), c.y(), 0u, 0u);
                r.sc = rr[256 + v0 / 16];
            }
        }
    };
    auto put = [&](const Raw &r, int N,
                   sycl::half *dst) { // (8 values a 16-byte store: fewer and
                                      // wider stores)
        union H8 {
            sycl::uint4 v{};
            sycl::half2 h[4];
        };
        if (r.kind == 1) {
            const uint16_t* bv = (const uint16_t*) r.a;
            for (int g = 0; g < N; g += 8) {
                H8 u;
#pragma unroll
                for (int i = 0; i < 4; ++i)
                    u.h[i] =
                        sycl::float2(bf16f(bv[g + 2 * i]) * kV7RowScale,
                                     bf16f(bv[g + 2 * i + 1]) * kV7RowScale)
                            .convert<sycl::half, sycl::rounding_mode::rte>();
                *(sycl::uint4 *)(dst + g) = u.v;
            }
        } else if (r.kind == 2) {   // (unpack32's values: exact in BF16 and in FP16)
            const float k0 = e4m3_value((uint8_t) (r.sc & 0xffu)) * (16384.0f * kV7RowScale),
                        k1 = e4m3_value((uint8_t) (r.sc >> 8)) * (16384.0f * kV7RowScale);
            const uint32_t wv[4] = {r.a[0].x(), r.a[0].y(), r.a[0].z(),
                                    r.a[0].w()};
            for (int g = 0; g < N / 8; ++g) {   // (a word: 8 codes, 8 values)
                const float ks = g < 2 ? k0 : k1;
                H8 u;
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const uint32_t b = wv[g] >> (8 * i);
                    u.h[i] =
                        sycl::float2(e2m1_val14(b) * ks,
                                     e2m1_val14(b >> 4) * ks)
                            .convert<sycl::half, sycl::rounding_mode::rte>();
                }
                *(sycl::uint4 *)(dst + 8 * g) = u.v;
            }
        } else {
#pragma unroll
            for (int i = 0; i < N; i += 8) * (sycl::uint4 *)(dst + i) =
                sycl::uint4(0u, 0u, 0u, 0u);
        }
    };
    // 1. the scores: a round of 256 rows, a warp 16 of them, the 512 values in passes of 32 (a step: a pass of a
    // round; its rows fetched during the step before)
    {
        constexpr int P1 = d / 32;
        const int steps = (total + kV7Rows1 - 1) / kV7Rows1 * P1;
        Raw rw;
        if (steps > 0) fetch(tid >> 1, (tid & 1) * 16, 16, rw);
        /* DPCT1135: Please check if joint_matrix implementations support the combination of data type and matrix shape type in the target hardware. */
        dpct::experimental::matrix::joint_matrix<
            dpct::experimental::matrix::accumulator, 16, 16, 16, float>
            acc, accl; // (the low parts' own chain)
        sycl::ext::oneapi::experimental::matrix::joint_matrix_fill(
            sycl::ext::oneapi::this_work_item::get_sub_group(), acc.get(),
            0.0f);
        sycl::ext::oneapi::experimental::matrix::joint_matrix_fill(
            sycl::ext::oneapi::this_work_item::get_sub_group(), accl.get(),
            0.0f);
        for (int st = 0; st < steps; ++st) {
            const int r0 = st / P1 * kV7Rows1, kc = st % P1 * 32;
            /* DPCT1118: SYCL group functions and algorithms must be encountered in converged control flow. You may need to adjust the code. */
            /* DPCT1065: Consider replacing sycl::nd_item::barrier() with sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better performance if there is no access to global memory. */
            item_ct1.barrier(); // (the step before's MMAs done with Ks)
            put(rw, 16, Ks + (tid >> 1) * kV7LdK + (tid & 1) * 16);
            /* DPCT1118: SYCL group functions and algorithms must be encountered in converged control flow. You may need to adjust the code. */
            /* DPCT1065: Consider replacing sycl::nd_item::barrier() with sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better performance if there is no access to global memory. */
            item_ct1.barrier();
            if (st + 1 < steps) fetch((st + 1) / P1 * kV7Rows1 + (tid >> 1), (st + 1) % P1 * 32 + (tid & 1) * 16, 16, rw);
            if (r0 + warp * 16 < total) {
#pragma unroll
                for (int kk = 0; kk < 32; kk += 16) {
                    /* DPCT1135: Please check if joint_matrix implementations support the combination of data type and matrix shape type in the target hardware. */
                    dpct::experimental::matrix::joint_matrix<
                        dpct::experimental::matrix::a, 16, 16, 16, sycl::half,
                        dpct::experimental::matrix::row_major>
                        ah, al;
                    /* DPCT1135: Please check if joint_matrix implementations support the combination of data type and matrix shape type in the target hardware. */
                    dpct::experimental::matrix::joint_matrix<
                        dpct::experimental::matrix::b, 16, 16, 16, sycl::half,
                        dpct::experimental::matrix::col_major>
                        b;
                    sycl::ext::oneapi::experimental::matrix::joint_matrix_load(
                        sycl::ext::oneapi::this_work_item::get_sub_group(),
                        ah.get(),
                        sycl::address_space_cast<
                            sycl::access::address_space::generic_space,
                            sycl::access::decorated::no, const sycl::half>(
                            Qh + kc + kk),
                        kV7LdQ);
                    sycl::ext::oneapi::experimental::matrix::joint_matrix_load(
                        sycl::ext::oneapi::this_work_item::get_sub_group(),
                        al.get(),
                        sycl::address_space_cast<
                            sycl::access::address_space::generic_space,
                            sycl::access::decorated::no, const sycl::half>(
                            Ql + kc + kk),
                        kV7LdQ);
                    sycl::ext::oneapi::experimental::matrix::joint_matrix_load(
                        sycl::ext::oneapi::this_work_item::get_sub_group(),
                        b.get(),
                        sycl::address_space_cast<
                            sycl::access::address_space::generic_space,
                            sycl::access::decorated::no, const sycl::half>(
                            Ks + warp * 16 * kV7LdK + kk),
                        kV7LdK);
                    sycl::ext::oneapi::experimental::matrix::joint_matrix_mad(
                        sycl::ext::oneapi::this_work_item::get_sub_group(),
                        acc.get(), ah.get(), b.get(), acc.get());
                    sycl::ext::oneapi::experimental::matrix::joint_matrix_mad(
                        sycl::ext::oneapi::this_work_item::get_sub_group(),
                        accl.get(), al.get(), b.get(), accl.get());
                }
            }
            if (kc == d - 32) {
                if (r0 + warp * 16 < total) {
#pragma unroll
                    for (int i = 0; i < acc.num_elements; ++i) acc.x[i] += accl.x[i];
                    sycl::ext::oneapi::experimental::matrix::joint_matrix_store(
                        sycl::ext::oneapi::this_work_item::get_sub_group(),
                        acc.get(),
                        sycl::address_space_cast<
                            sycl::access::address_space::generic_space,
                            sycl::access::decorated::no, float>(S + r0 +
                                                                warp * 16),
                        kV7LdS,
                        sycl::ext::oneapi::experimental::matrix::layout::
                            row_major);
                }
                sycl::ext::oneapi::experimental::matrix::joint_matrix_fill(
                    sycl::ext::oneapi::this_work_item::get_sub_group(),
                    acc.get(), 0.0f);
                sycl::ext::oneapi::experimental::matrix::joint_matrix_fill(
                    sycl::ext::oneapi::this_work_item::get_sub_group(),
                    accl.get(), 0.0f);
            }
        }
    }
    /* DPCT1065: Consider replacing sycl::nd_item::barrier() with sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better performance if there is no access to global memory. */
    item_ct1.barrier();
    // 2. the softmax of head `warp`, FP32: a lane its 20 columns in registers (S's room becomes P's)
    constexpr int PL = kV7Max / 32;
    float pv[PL];
    {
        float m = -INFINITY;
#pragma unroll
        for (int i = 0; i < PL; ++i) {
            const int j = lane + 32 * i;
            pv[i] = j < total ? S[warp * kV7LdS + j] * qf[warp] : -INFINITY;
            m = sycl::fmax(m, pv[i]);
        }
        /* DPCT1108: '__shfl_xor_sync' was migrated with the experimental feature masked sub_group function which may not be supported by all compilers or runtimes. You may need to adjust the code. */
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) m = sycl::fmax(
            m, dpct::experimental::permute_sub_group_by_xor(
                   0xffffffffu,
                   sycl::ext::oneapi::this_work_item::get_sub_group(), m, o));
        float s = 0.0f;
#pragma unroll
        for (int i = 0; i < PL; ++i) {
            pv[i] = lane + 32 * i < total ? sycl::native::exp(pv[i] - m) : 0.0f;
            s += pv[i];
        }
        /* DPCT1108: '__shfl_xor_sync' was migrated with the experimental feature masked sub_group function which may not be supported by all compilers or runtimes. You may need to adjust the code. */
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) s +=
            dpct::experimental::permute_sub_group_by_xor(
                0xffffffffu, sycl::ext::oneapi::this_work_item::get_sub_group(),
                s, o);
        if (lane == 0) den_s[warp] = s + sycl::native::exp(sink[hb + warp] - m);
    }
    /* DPCT1065: Consider replacing sycl::nd_item::barrier() with sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better performance if there is no access to global memory. */
    item_ct1.barrier();
#pragma unroll
    for (int i = 0; i < PL; ++i) {
        const int j = lane + 32 * i;
        const float v = pv[i] * kV7PScale;
        const sycl::half hi =
            sycl::vec<float, 1>(v)
                .convert<sycl::half, sycl::rounding_mode::rte>()[0];
        Ph[warp * kV7LdS + j] = hi;
        Pl[warp * kV7LdS + j] =
            sycl::vec<float, 1>(
                v - sycl::vec<sycl::half, 1>(hi)
                        .convert<float, sycl::rounding_mode::automatic>()[0])
                .convert<sycl::half, sycl::rounding_mode::rte>()[0];
    }
    if (lane < kV7LdS - kV7Max) Ph[warp * kV7LdS + kV7Max + lane] =
        Pl[warp * kV7LdS + kV7Max + lane] =
            sycl::vec<float, 1>(0.0f)
                .convert<sycl::half, sycl::rounding_mode::rte>()[0];
    // 3. O = P V: a round of 32 rows; a warp its 32 of the 512 columns (2 accumulators, and 2 for the low parts)
    /* DPCT1135: Please check if joint_matrix implementations support the combination of data type and matrix shape type in the target hardware. */
    dpct::experimental::matrix::joint_matrix<
        dpct::experimental::matrix::accumulator, 16, 16, 16, float>
        o[2], ol[2];
#pragma unroll
    for (int f = 0; f < 2; ++f) {
        sycl::ext::oneapi::experimental::matrix::joint_matrix_fill(
            sycl::ext::oneapi::this_work_item::get_sub_group(), o[f].get(),
            0.0f);
        sycl::ext::oneapi::experimental::matrix::joint_matrix_fill(
            sycl::ext::oneapi::this_work_item::get_sub_group(), ol[f].get(),
            0.0f);
    }
    {
        const int r = tid >> 4, v0 = (tid & 15) * 32;
        Raw rv;
        if (total > 0) fetch(r, v0, 32, rv);
        for (int r0 = 0; r0 < total; r0 += kV7RowsV) {
            /* DPCT1118: SYCL group functions and algorithms must be encountered in converged control flow. You may need to adjust the code. */
            /* DPCT1065: Consider replacing sycl::nd_item::barrier() with sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better performance if there is no access to global memory. */
            item_ct1.barrier(); // (the V rows' room free: the last round's MMAs
                                // / phase 2's writes done)
            put(rv, 32, Vs + r * kV7LdQ + v0);
            /* DPCT1118: SYCL group functions and algorithms must be encountered in converged control flow. You may need to adjust the code. */
            /* DPCT1065: Consider replacing sycl::nd_item::barrier() with sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better performance if there is no access to global memory. */
            item_ct1.barrier();
            if (r0 + kV7RowsV < total) fetch(r0 + kV7RowsV + r, v0, 32, rv);
#pragma unroll
            for (int rt = 0; rt < kV7RowsV; rt += 16) {
                if (r0 + rt >= total) break;
                /* DPCT1135: Please check if joint_matrix implementations support the combination of data type and matrix shape type in the target hardware. */
                dpct::experimental::matrix::joint_matrix<
                    dpct::experimental::matrix::a, 16, 16, 16, sycl::half,
                    dpct::experimental::matrix::row_major>
                    ah, al;
                sycl::ext::oneapi::experimental::matrix::joint_matrix_load(
                    sycl::ext::oneapi::this_work_item::get_sub_group(),
                    ah.get(),
                    sycl::address_space_cast<
                        sycl::access::address_space::generic_space,
                        sycl::access::decorated::no, const sycl::half>(Ph + r0 +
                                                                       rt),
                    kV7LdS);
                sycl::ext::oneapi::experimental::matrix::joint_matrix_load(
                    sycl::ext::oneapi::this_work_item::get_sub_group(),
                    al.get(),
                    sycl::address_space_cast<
                        sycl::access::address_space::generic_space,
                        sycl::access::decorated::no, const sycl::half>(Pl + r0 +
                                                                       rt),
                    kV7LdS);
#pragma unroll
                for (int f = 0; f < 2; ++f) {
                    /* DPCT1135: Please check if joint_matrix implementations support the combination of data type and matrix shape type in the target hardware. */
                    dpct::experimental::matrix::joint_matrix<
                        dpct::experimental::matrix::b, 16, 16, 16, sycl::half,
                        dpct::experimental::matrix::row_major>
                        b;
                    sycl::ext::oneapi::experimental::matrix::joint_matrix_load(
                        sycl::ext::oneapi::this_work_item::get_sub_group(),
                        b.get(),
                        sycl::address_space_cast<
                            sycl::access::address_space::generic_space,
                            sycl::access::decorated::no, const sycl::half>(
                            Vs + rt * kV7LdQ + warp * 32 + f * 16),
                        kV7LdQ);
                    sycl::ext::oneapi::experimental::matrix::joint_matrix_mad(
                        sycl::ext::oneapi::this_work_item::get_sub_group(),
                        o[f].get(), ah.get(), b.get(), o[f].get());
                    sycl::ext::oneapi::experimental::matrix::joint_matrix_mad(
                        sycl::ext::oneapi::this_work_item::get_sub_group(),
                        ol[f].get(), al.get(), b.get(), ol[f].get());
                }
            }
        }
    }
    /* DPCT1065: Consider replacing sycl::nd_item::barrier() with sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better performance if there is no access to global memory. */
    item_ct1.barrier();
#pragma unroll
    for (int f = 0; f < 2; ++f) {
#pragma unroll
        for (int i = 0; i < o[f].num_elements; ++i) o[f].x[i] += ol[f].x[i];
        sycl::ext::oneapi::experimental::matrix::joint_matrix_store(
            sycl::ext::oneapi::this_work_item::get_sub_group(), o[f].get(),
            sycl::address_space_cast<sycl::access::address_space::generic_space,
                                     sycl::access::decorated::no, float>(
                Os + warp * 32 + f * 16),
            512, sycl::ext::oneapi::experimental::matrix::layout::row_major);
    }
    /* DPCT1065: Consider replacing sycl::nd_item::barrier() with sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better performance if there is no access to global memory. */
    item_ct1.barrier();
    for (int i = tid; i < 16 * d; i += kV7Threads) {
        const int h = i / d, c = i % d;
        out[((size_t) t * heads + hb + h) * d + c] = Os[i] / (kV7RowScale * kV7PScale) / den_s[h];
    }
#else
    /* unreachable on SYCL: the launcher refuses this device */
#endif
}

// Auto generated SYCL kernel wrapper used to migration kernel function pointer.
void sparse_attn_v7_kernel_wrapper(const float *__restrict q,
                                   const uint16_t *__restrict win,
                                   const uint8_t *__restrict ckv,
                                   const int *__restrict sel, int sel_stride,
                                   AttnRows ar, const float *__restrict sink,
                                   int heads, float scale,
                                   float *__restrict out) {
    sycl::queue queue = *dpct::kernel_launcher::_que;
    unsigned int localMemSize = dpct::kernel_launcher::_local_mem_size;
    sycl::nd_range<3> nr = dpct::kernel_launcher::_nr;

    auto exp_props = sycl::ext::oneapi::experimental::properties{
        sycl::ext::oneapi::experimental::use_root_sync};
    dpct::has_capability_or_fail(queue.get_device(), {sycl::aspect::fp16});

    queue.submit([&](sycl::handler &cgh) {
        sycl::local_accessor<uint8_t, 1> dpct_local_acc_ct1(
            sycl::range(localMemSize), cgh);

        cgh.parallel_for<dpct_kernel_name<class sparse_attn_v7_kernel_>>(
            nr, exp_props,
            [=](sycl::nd_item<3> item_ct1) [[sycl::reqd_sub_group_size(32)]] {
                sparse_attn_v7_kernel(
                    q, win, ckv, sel, sel_stride, ar, sink, heads, scale, out,
                    dpct_local_acc_ct1
                        .get_multi_ptr<sycl::access::decorated::no>()
                        .get());
            });
    });
}

// sparse_attn_v7_kernel's device: compute capability 7.x (V100, RTX 20) on CUDA, unless DS4_ATTN_V7=0
static bool attn_v7_now() try {
#if !defined(MAYA_USE_HIP)
    static const bool off = std::getenv("DS4_ATTN_V7") != nullptr && std::atoi(std::getenv("DS4_ATTN_V7")) == 0;
    static std::atomic<int> known[64];
    int dev = 0;
    if (off || DPCT_CHECK_ERROR(dev = dpct::get_current_device_id()) != 0 ||
        dev < 0 || dev >= 64) return false;
    int v = known[dev].load(std::memory_order_relaxed);
    if (v == 0) {
        dpct::device_info p{};
        /* DPCT1005: The SYCL device version is different from CUDA Compute Compatibility. You may need to rewrite this code. */
        v = DPCT_CHECK_ERROR(dpct::get_device(dev).get_device_info(p)) == 0 &&
                    p.get_major_version() == 7 &&
                    /* DPCT1027: The call to cudaFuncSetAttribute was replaced with 0 because SYCL currently does not support corresponding setting. */
                    0 == 0
                ? 2
                : 1;
        /* DPCT1026: The call to cudaGetLastError was removed because this functionality is redundant in SYCL. */
        /* DPCT1005: The SYCL device version is different from CUDA Compute Compatibility. You may need to rewrite this code. */
        if (v == 2)
            std::fprintf(stderr,
                         "ds4: CUDA%d prompt attention on the tensor cores "
                         "(sm_%d%d, FP16)\n",
                         dev, p.get_major_version(), p.get_minor_version());
        known[dev].store(v, std::memory_order_relaxed);
    }
    return v == 2;
#else
    return false;
#endif
}
catch (sycl::exception const &exc) {
  std::cerr << exc.what() << "Exception caught at file:" << __FILE__
            << ", line:" << __LINE__ << std::endl;
  std::exit(1);
}

static bool attn_wmma_now() {
#if defined(MAYA_USE_HIP)
    static const bool off = std::getenv("DS4_ATTN_WMMA") != nullptr && std::atoi(std::getenv("DS4_ATTN_WMMA")) == 0;
    static std::atomic<int> known[64];   // 0: not asked yet, 1: no, 2: yes
    int dev = 0;
    if (off || cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) return false;
    int v = known[dev].load(std::memory_order_relaxed);
    if (v == 0) {
        cudaDeviceProp p{};
        v = cudaGetDeviceProperties(&p, dev) == cudaSuccess &&
                    (std::strncmp(p.gcnArchName, "gfx11", 5) == 0 || std::strncmp(p.gcnArchName, "gfx12", 5) == 0)
                ? 2 : 1;
        known[dev].store(v, std::memory_order_relaxed);
    }
    return v == 2;
#else
    return false;
#endif
}
// sparse_attn_wmma_kernel's form: 0 the plain one (16 heads a block), 1 its padded rows, 4 the padded rows with 4 groups
// of 16 heads a block (one staged tile for all 64).  gfx11: 4 from kAttnShareT queries (64 heads), else 1 (Radeon 8065S,
// Maya-XS at 32K: the kernel's time -41 % with 4, -35 % with 1; the same bits); gfx12: 0 (not measured).
// DS4_ATTN_SHARE=0|1|4 forces one (the device's arch cached a device)
constexpr int kAttnShareT = 64;   // (fewer queries: a quarter of the blocks would leave the GPU idle)
static int attn_wmma_mode(int heads, int T) {
#if defined(MAYA_USE_HIP)
    static const int forced = std::getenv("DS4_ATTN_SHARE") != nullptr ? std::atoi(std::getenv("DS4_ATTN_SHARE")) : -1;
    static std::atomic<int> known[64];   // 0: not asked yet, 1: not gfx11, 2: gfx11
    int mode = 0, dev = 0;
    if (forced >= 0) {
        mode = forced >= 2 ? 4 : forced;
    } else {
        if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) return 0;
        int v = known[dev].load(std::memory_order_relaxed);
        if (v == 0) {
            cudaDeviceProp p{};
            v = cudaGetDeviceProperties(&p, dev) == cudaSuccess && std::strncmp(p.gcnArchName, "gfx11", 5) == 0 ? 2 : 1;
            known[dev].store(v, std::memory_order_relaxed);
        }
        mode = v == 2 ? (T >= kAttnShareT ? 4 : 1) : 0;
    }
    return mode == 4 && heads % 64 != 0 ? 1 : mode;
#else
    (void) heads, (void) T;
    return 0;
#endif
}


// sparse_attn_mma_kernel's device: an Ampere or newer GPU (sm_80+), unless DS4_ATTN_MMA=0 (cached a device; the
// first yes a line on stderr)
static bool attn_mma_now() try {
#if !defined(MAYA_USE_HIP)
    static const bool off = std::getenv("DS4_ATTN_MMA") != nullptr && std::atoi(std::getenv("DS4_ATTN_MMA")) == 0;
    static std::atomic<int> known[64];   // 0: not asked yet, 1: no, 2: yes
    int dev = 0;
    if (off || DPCT_CHECK_ERROR(dev = dpct::get_current_device_id()) != 0 ||
        dev < 0 || dev >= 64) return false;
    int v = known[dev].load(std::memory_order_relaxed);
    if (v == 0) {
        dpct::device_info p{};
        /* DPCT1005: The SYCL device version is different from CUDA Compute Compatibility. You may need to rewrite this code. */
        v = DPCT_CHECK_ERROR(dpct::get_device(dev).get_device_info(p)) == 0 &&
                    p.get_major_version() >= 8
                ? 2
                : 1;
        /* DPCT1005: The SYCL device version is different from CUDA Compute Compatibility. You may need to rewrite this code. */
        if (v == 2) std::fprintf(
            stderr,
            "ds4: CUDA%d prompt attention on the tensor cores (sm_%d%d)\n", dev,
            p.get_major_version(), p.get_minor_version());
        known[dev].store(v, std::memory_order_relaxed);
    }
    return v == 2;
#else
    return false;
#endif
}
catch (sycl::exception const &exc) {
  std::cerr << exc.what() << "Exception caught at file:" << __FILE__
            << ", line:" << __LINE__ << std::endl;
  std::exit(1);
}

// the few-queries path's scratch takes T queries of sel_stride rows
static bool attn_scr_fits(int T, int sel_stride, const AttnScratch* scr) {
    return scr != nullptr && scr->rows != nullptr && T <= scr->max_t && sel_stride <= scr->cap;
}
bool attn_few(int T, int sel_stride, const AttnScratch* scr) {
    return T <= kAttnScratchT && attn_scr_fits(T, sel_stride, scr);
}

void sparse_attn(const float *q, const uint16_t *win, const void *ckv,
                 const int *sel, int sel_stride, const AttnRows &a,
                 const float *sink, int heads, int d, int T, float scale,
                 float *out, dpct::queue_ptr s, int ckv_fmt,
                 int heads_per_block, const AttnScratch *scr, const Finish *fin,
                 bool *fin_done) {
    graphs::Dyn dyn;   // (MAYA_DS4_GRAPHS: a - the window's rows, its first window row and its selection's count)
    if (fin_done != nullptr) *fin_done = false;
    if (d != 512 || (ckv_fmt != kKvFp4 && ckv_fmt != kKvBf16)) {
        std::fprintf(stderr, "ds4 sparse_attn: head dim %d (rows %d) not covered\n", d, ckv_fmt);
        return;
    }
    if (ckv_fmt == kKvBf16) {
        pdl_launch(sparse_attn_kernel_wrapper<false>,
                   dpct::dim3(heads, T), kThreads, 0, s, q, win,
                   (const uint16_t *)ckv, sel, sel_stride, a, sink, heads, d,
                   scale, out, Finish());
        return;
    }
    if (heads_per_block == kAttnWmma) {   // (a prompt chunk: the matrix cores where there are, else as 0)
        static_assert(kThreads == 256, "the WMMA kernel's softmax: a thread a (head, row) of 16 x 16");
        if (attn_wmma_now() && heads % 16 == 0) {
            const int mode = attn_wmma_mode(heads, T);
            auto go = [&](auto kern, int g) {
                pdl_launch(kern, dpct::dim3(heads / (16 * g), T), kThreads * g,
                           0, s, q, win, (const uint8_t *)ckv, sel, sel_stride,
                           a, sink, heads, scale, out);
            };
            if (mode == 4)
                go(sparse_attn_wmma_kernel_wrapper<4, 8>,
                   4);
            else if (mode == 1)
                go(sparse_attn_wmma_kernel_wrapper<1, 8>,
                   1);
            else go(sparse_attn_wmma_kernel_wrapper<1, 0>,
                    1);
            return;
        }
#if !defined(MAYA_USE_HIP)
        if (a.gen && a.kcap + a.win <= kV7Max && heads % 16 == 0 && attn_v7_now()) {
            pdl_launch(
                dpct::wrapper_register(sparse_attn_v7_kernel_wrapper).get(),
                dpct::dim3(heads / 16, T), kV7Threads, kV7Smem, s, q, win,
                (const uint8_t *)ckv, sel, sel_stride, a, sink, heads, scale,
                out);
            return;
        }
        if (attn_mma_now() && heads % 16 == 0) {
            pdl_launch(
                dpct::wrapper_register(sparse_attn_mma_kernel_wrapper).get(),
                dpct::dim3(heads / 16, T), kThreads, 0, s, q, win,
                (const uint8_t *)ckv, sel, sel_stride, a, sink, heads, scale,
                out);
            return;
        }
#endif
        heads_per_block = 0;
    }
    // a few queries (a decode step, a short window): their selected rows decoded once a query into the scratch, then
    // the BF16 rows' kernel itself (heads_per_block -1: this way at any T)
    const bool few = heads_per_block == -1 || (heads_per_block == 0 && T <= kAttnScratchT);   // (0: attn_few)
    if (few && attn_scr_fits(T, sel_stride, scr)) {
        pdl_launch(dpct::wrapper_register(unpack_sel_kernel_wrapper).get(),
                   dpct::dim3(cdiv(sel_stride, kStage), T), kThreads, 0, s,
                   (const uint8_t *)ckv, sel, sel_stride, a, scr->cap,
                   scr->rows);
#if !defined(MAYA_USE_HIP)
        if (T == 1)   // (V100: the loads ahead pay for the decode's kernel at one query, not at more)
            pdl_launch(sparse_attn_kernel_wrapper<true, 8>,
                       dpct::dim3(heads, T), kThreads, 0, s, q, win, scr->rows,
                       nullptr, scr->cap, a, sink, heads, d, scale, out,
                       Finish());
        else
#endif
        if (fin != nullptr && fin->pdst == nullptr && fin->q8 == nullptr && fin->vpp >= 1 && d <= kFinMax * kThreads) {
            pdl_launch(sparse_attn_kernel_wrapper<true, 0, true>,
                       dpct::dim3(heads, T), kThreads, 0, s, q, win, scr->rows,
                       nullptr, scr->cap, a, sink, heads, d, scale, out,
                       *fin); // (DS4_FIN_FOLD: the output's finish in it)
            if (fin_done != nullptr) *fin_done = true;
        } else
            pdl_launch(sparse_attn_kernel_wrapper<true, 0>,
                       dpct::dim3(heads, T), kThreads, 0, s, q, win, scr->rows,
                       nullptr, scr->cap, a, sink, heads, d, scale, out,
                       Finish());
        return;
    }
    // packed rows: as many heads a block as still leaves two blocks a multiprocessor (a decoded row serves them all)
    int G = heads_per_block;
    if (G != 1 && G != 2 && G != 4 && G != 8) {
        G = 8;
        while (G > 1 && (heads % G != 0 || (heads / G) * T < 2 * sm_count())) G /= 2;
    }
    if (heads % G != 0) G = 1;
    const dpct::dim3 grid(heads / G, T);
    const uint8_t* c = (const uint8_t*) ckv;
#if defined(MAYA_USE_HIP)
    const char* swizzle = std::getenv("DS4_HIP_ATTN_SWIZZLE");
    if (swizzle && std::atoi(swizzle) == 1) {
        if (G == 8) pdl_launch(sparse_attn_packed_kernel<8, true>, grid, kThreads, 0, s, q, win, c, sel, sel_stride, a, sink, heads, scale, out);
        else if (G == 4) pdl_launch(sparse_attn_packed_kernel<4, true>, grid, kThreads, 0, s, q, win, c, sel, sel_stride, a, sink, heads, scale, out);
        else if (G == 2) pdl_launch(sparse_attn_packed_kernel<2, true>, grid, kThreads, 0, s, q, win, c, sel, sel_stride, a, sink, heads, scale, out);
        else pdl_launch(sparse_attn_packed_kernel<1, true>, grid, kThreads, 0, s, q, win, c, sel, sel_stride, a, sink, heads, scale, out);
        return;
    }
#endif
    if (G == 8) pdl_launch(
        sparse_attn_packed_kernel_wrapper<8>,
        grid, kThreads, 0, s, q, win, c, sel, sel_stride, a, sink, heads, scale,
        out);
    else if (G == 4) pdl_launch(
        sparse_attn_packed_kernel_wrapper<4>,
        grid, kThreads, 0, s, q, win, c, sel, sel_stride, a, sink, heads, scale,
        out);
    else if (G == 2) pdl_launch(
        sparse_attn_packed_kernel_wrapper<2>,
        grid, kThreads, 0, s, q, win, c, sel, sel_stride, a, sink, heads, scale,
        out);
    else pdl_launch(
        sparse_attn_packed_kernel_wrapper<1>,
        grid, kThreads, 0, s, q, win, c, sel, sel_stride, a, sink, heads, scale,
        out);
}

// (DS4_MULTI_ATTN) sparse_attn's few-queries launches for rows of several conversations: the unpack with each row's own
// cache, then the kernel sparse_attn takes for a run of one query or of a few - each block (head, row) as there
bool sparse_attn_rows(const float *q, const uint16_t *win, const AttnCkv &c,
                      const int *sel, int sel_stride, const AttnRows &a,
                      const float *sink, int heads, int d, int T, float scale,
                      float *out, dpct::queue_ptr s, bool one,
                      const AttnScratch *scr) {
    if (d != 512 || a.gen != 0 || T < 1 || T > kWin || !attn_scr_fits(T, sel_stride, scr)) return false;
    pdl_launch(dpct::wrapper_register(unpack_sel_rows_kernel_wrapper).get(),
               dpct::dim3(cdiv(sel_stride, kStage), T), kThreads, 0, s, c, sel,
               sel_stride, a, scr->cap, scr->rows);
#if !defined(MAYA_USE_HIP)
    if (one)
        pdl_launch(sparse_attn_kernel_wrapper<true, 8>,
                   dpct::dim3(heads, T), kThreads, 0, s, q, win, scr->rows,
                   nullptr, scr->cap, a, sink, heads, d, scale, out, Finish());
    else
#else
    (void) one;
#endif
        pdl_launch(sparse_attn_kernel_wrapper<true, 0>,
                   dpct::dim3(heads, T), kThreads, 0, s, q, win, scr->rows,
                   nullptr, scr->cap, a, sink, heads, d, scale, out, Finish());
    return true;
}

void ring_to_ext(const uint8_t *ring, uint16_t *ext, int64_t p0, int n, int d,
                 dpct::queue_ptr s) {
    graphs::Dyn dyn;   // (MAYA_DS4_GRAPHS: p0 - the ring row the window starts at)
    pdl_launch(dpct::wrapper_register(ring_to_ext_kernel_wrapper).get(), n,
               kThreads, 0, s, ring, ext, (long long)p0, n, d);
}
void ring_to_ext_runs(const RingRuns &r, uint16_t *ext, int n, int d,
                      dpct::queue_ptr s) {
    if (r.runs > 0) pdl_launch(
        dpct::wrapper_register(ring_to_ext_runs_kernel_wrapper).get(),
        dpct::dim3(n, r.runs), kThreads, 0, s, r, ext, n, d);
}
void ext_to_ring_runs(const RingRuns &r, const uint16_t *ext, int n, int d,
                      dpct::queue_ptr s) {
    if (d % 32 != 0) {
        std::fprintf(stderr, "ds4 ext_to_ring_runs: row of %d not covered\n", d);
        return;
    }
    int tmax = 0;
    for (int k = 0; k < r.runs; ++k) tmax = std::max(tmax, r.T[k]);
    if (tmax > 0) pdl_launch(
        dpct::wrapper_register(ext_to_ring_runs_kernel_wrapper).get(),
        dpct::dim3(tmax, r.runs), kThreads, 0, s, r, ext, n, d);
}
bool kv_rows(uint8_t *ring, uint16_t *ext, int64_t p0, int n, int d, float *x,
             int T, int len, long long stride, const Finish &f, uint8_t *backup,
             dpct::queue_ptr s, float *qx, int nq, long long qstride,
             const Finish *fq) {
    graphs::Dyn dyn;   // (MAYA_DS4_GRAPHS: p0 - the window's position - f.pos and the q rotation it folds)
    if (d % 32 != 0 || T < 1 || T > n || len > kFinMax * kThreads || f.pdst != nullptr || f.q8 != nullptr || f.vpp < 1)
        return false;
    if (qx != nullptr && (fq == nullptr || nq < 1 || fq->pdst != nullptr || fq->q8 != nullptr || fq->vpp < 1)) return false;
    pdl_launch(dpct::wrapper_register(kv_rows_kernel_wrapper).get(),
               n + (qx != nullptr ? nq : 0), kThreads, 0, s, ring, ext,
               (long long)p0, n, d, x, len, stride, f, T, backup, qx, qstride,
               qx != nullptr ? *fq : Finish());
    return true;
}
void ext_to_ring(const uint16_t *ext, uint8_t *ring, int64_t p0, int n, int T,
                 int d, dpct::queue_ptr s, uint8_t *backup) {
    graphs::Dyn dyn;   // (MAYA_DS4_GRAPHS: p0 - the ring rows the window writes)
    if (d % 32 != 0) {
        std::fprintf(stderr, "ds4 ext_to_ring: row of %d not covered\n", d);
        return;
    }
    pdl_launch(dpct::wrapper_register(ext_to_ring_kernel_wrapper).get(), T,
               kThreads, 0, s, ext, ring, (long long)p0, n, T, d, backup);
}
void ring_restore(uint8_t *ring, const uint8_t *backup, int64_t p0, int n,
                  int keep, int T, int d, dpct::queue_ptr s) {
    if (T > keep)
        pdl_launch(dpct::wrapper_register(ring_restore_kernel_wrapper).get(),
                   T - keep, kThreads, 0, s, ring, backup, (long long)p0, n,
                   keep, kv_row_bytes(kKvFp8, d));
}
void ring_restore_batch(const RingBatch &b, int64_t p0, int n, int keep, int T,
                        int d, dpct::queue_ptr s) {
    if (T > keep && b.n > 0)
        pdl_launch(
            dpct::wrapper_register(ring_restore_batch_kernel_wrapper).get(),
            dpct::dim3(T - keep, b.n), kThreads, 0, s, b, (long long)p0, n,
            keep, kv_row_bytes(kKvFp8, d));
}
void comp_restore_batch(const CompBatch &b, int64_t p0, int keep, int d,
                        dpct::queue_ptr s) {
    if (b.n > 0) pdl_launch(
        dpct::wrapper_register(comp_restore_batch_kernel_wrapper).get(), b.n,
        kThreads, 0, s, b, (long long)p0, keep, d);
}
void hc_mean(const float *h, int T, int hc, int dim, float *out,
             long long out_stride, dpct::queue_ptr s) {
    pdl_launch(dpct::wrapper_register(hc_mean_kernel_wrapper).get(),
               dpct::dim3(cdiv(dim, kThreads), T), kThreads, 0, s, h, hc, dim,
               out, out_stride);
}
void iota_rows(int *out, int T, int n, int stride, dpct::queue_ptr s) {
    pdl_launch(dpct::wrapper_register(iota_rows_kernel_wrapper).get(), T, 64, 0,
               s, out, n, stride);
}
void iota_rows_at(int *out, int T, const IotaRows &r, int stride,
                  dpct::queue_ptr s) {
    if (T > 0)
        pdl_launch(dpct::wrapper_register(iota_rows_at_kernel_wrapper).get(), T,
                   64, 0, s, out, r, stride);
}
void markov_add(float *logits, const uint16_t *E, const uint16_t *H,
                const int *tok, int V, int R, dpct::queue_ptr s) {
    pdl_launch(dpct::wrapper_register(markov_kernel_wrapper).get(),
               cdiv(V, kThreads / 32), kThreads, (size_t)R * sizeof(float), s,
               logits, E, H, tok, V, R);
}
void markov_share(float *logits, const uint16_t *H, const uint16_t *erow,
                  int vn, int R, dpct::queue_ptr s) {
    pdl_launch(dpct::wrapper_register(markov_share_kernel_wrapper).get(),
               cdiv(vn, kThreads / 32), kThreads, (size_t)R * sizeof(float), s,
               logits, H, erow, vn, R);
}
void markov_add_q8(float *logits, const uint16_t *E, const uint8_t *Hq,
                   const int *tok, int V, int R, dpct::queue_ptr s) {
    pdl_launch(dpct::wrapper_register(markov_q8_kernel_wrapper).get(),
               cdiv(V, kThreads / 32), kThreads, (size_t)R * sizeof(float), s,
               logits, E, Hq, tok, V, R);
}
void markov_share_q8(float *logits, const uint8_t *Hq, const uint16_t *erow,
                     int vn, int R, dpct::queue_ptr s) {
    pdl_launch(dpct::wrapper_register(markov_share_q8_kernel_wrapper).get(),
               cdiv(vn, kThreads / 32), kThreads, (size_t)R * sizeof(float), s,
               logits, Hq, erow, vn, R);
}
void argmax_share(const float *row, int vn, int v0, unsigned *slot,
                  unsigned seq, dpct::queue_ptr s) {
    pdl_launch(dpct::wrapper_register(argmax_share_kernel_wrapper).get(), 1,
               1024, 0, s, row, vn, v0, slot, seq);
}
void markov_pick(const unsigned *slots, int nm, unsigned seq, int *tok,
                 const uint16_t *E, uint16_t *erow, int R, dpct::queue_ptr s) {
    pdl_launch(dpct::wrapper_register(markov_pick_kernel_wrapper).get(), 1, 256,
               0, s, slots, nm, seq, tok, E, erow, R);
}
void confidence(const float *x, const uint16_t *E, const int *tok,
                const float *w, int T, int dim, int R, float *out,
                dpct::queue_ptr s) {
    pdl_launch(dpct::wrapper_register(confidence_kernel_wrapper).get(), T, 1024,
               0, s, x, E, tok, w, dim, R, out);
}
void logprob_rows(const float *logits, int V, int T, const int *hist, int h,
                  float repeat, float freq, float present, const int *ids,
                  int k, LogprobRow *out, dpct::queue_ptr s) {
    if (T < 1) return;
    /* DPCT1083: The size of local memory in the migrated code may be different from the original code. Check that the allocated memory size in the migrated code is correct. */
    const size_t bits = hist != nullptr && h > 0
                            ? (size_t)((V + 31) / 32) * sizeof(unsigned)
                            : 0;
    {
        auto exp_props = sycl::ext::oneapi::experimental::properties{
            sycl::ext::oneapi::experimental::use_root_sync};

        s->submit([&](sycl::handler &cgh) {
            sycl::local_accessor<uint8_t, 1> dpct_local_acc_ct1(
                sycl::range(bits), cgh);

            auto std_max_std_min_k_kTopLogprobs_ct8 =
                std::max(0, std::min(k, kTopLogprobs));

            cgh.parallel_for<
                dpct_kernel_name<class logprob_rows_kernel_9f1f79>>(
                sycl::nd_range<3>(sycl::range(1, 1, T) *
                                      sycl::range(1, 1, kLpThreads),
                                  sycl::range(1, 1, kLpThreads)),
                exp_props,
                [=](sycl::nd_item<3> item_ct1)
                    [[sycl::reqd_sub_group_size(32)]] {
                        logprob_rows_kernel(
                            logits, V, hist, h, repeat, freq, present, ids,
                            std_max_std_min_k_kTopLogprobs_ct8, out,
                            dpct_local_acc_ct1
                                .get_multi_ptr<sycl::access::decorated::no>()
                                .get());
                    });
        });
    }
}

void engram_dequant(const uint8_t *rows, const uint8_t *scales, int n, int hd,
                    float *out, dpct::queue_ptr s, int fmt) {
    pdl_launch(dpct::wrapper_register(engram_dequant_kernel_wrapper).get(), n,
               kThreads, 0, s, rows, scales, hd, out, fmt);
}

void engram_gate(float *h, const float *kv, const float *w, int hc, int dim,
                 int T, float eps, dpct::queue_ptr s) {
    pdl_launch(dpct::wrapper_register(engram_gate_kernel_wrapper).get(),
               dpct::dim3(hc, T), 1024, 0, s, h, kv, w, hc, dim, eps);
}

void gather_rows(const float *x, const Gather &g, int n, int cols, float *out,
                 dpct::queue_ptr s) {
    if (n > 0) pdl_launch(dpct::wrapper_register(gather_kernel_wrapper).get(),
                          dpct::dim3(cdiv(cols, kThreads), n), kThreads, 0, s,
                          x, g, cols, out);
}
void gather_cols(const uint8_t *src, size_t pitch, size_t col0, size_t width,
                 int rows, uint8_t *out, dpct::queue_ptr s) {
    if (rows <= 0 || width == 0) return;
    const unsigned bx = (unsigned) std::min(4, cdiv((int) width, kThreads));
    pdl_launch(dpct::wrapper_register(gather_cols_kernel_wrapper).get(),
               dpct::dim3(bx, (unsigned)rows), kThreads, 0, s, src, pitch, col0,
               width, out);
}

void combine(const float *ed, const float *cpu, const float *sh,
             const Combine &c, int T, int dim, float *out, dpct::queue_ptr s) {
    pdl_launch(dpct::wrapper_register(combine_kernel_wrapper).get(),
               dpct::dim3(cdiv(dim, kThreads), T), kThreads, 0, s, ed, cpu, sh,
               c, dim, out);
}

void xfer_put(const Xfer &x, unsigned *flag, unsigned seq, unsigned *cnt,
              dpct::queue_ptr s) {
    graphs::Dyn dyn;   // (MAYA_DS4_GRAPHS: the hand-off's sequence and its arrival count)
    const size_t total = xfer_units(x);
    const int blocks = (int) std::max<size_t>(1, std::min<size_t>(64, (total + kThreads - 1) / kThreads));
    pdl_launch(dpct::wrapper_register(xfer_put_kernel_wrapper).get(), blocks,
               kThreads, 0, s, x, flag, seq, cnt);
    // (another GPU, or the host, waits for this flag: on Windows the put must not sit in the queue - #303: two RTX 3080s
    //  hung at the first hand-off, the receiver spinning on a flag whose writer had never been submitted)
    win_submit(s);
}
void win_submit(dpct::queue_ptr s) {
#if defined(_WIN32)
    static const bool on = [] {
        const char* v = std::getenv("DS4_WIN_SUBMIT");
        return v == nullptr || std::atoi(v) != 0;
    }();
    if (on) {
        (void) cudaStreamQuery(s);
        (void) (void)0;
    }
#else
    (void) s;
#endif
}
void xfer_get(const Xfer &x, const unsigned *flag, unsigned seq,
              dpct::queue_ptr s) {
    graphs::Dyn dyn;   // (MAYA_DS4_GRAPHS: the hand-off's sequence)
    const size_t total = xfer_units(x);
    const int blocks = (int) std::max<size_t>(1, std::min<size_t>(64, (total + kThreads - 1) / kThreads));
    pdl_launch(dpct::wrapper_register(xfer_get_kernel_wrapper).get(), blocks,
               kThreads, 0, s, x, flag, seq);
}
void wait_flags(const unsigned *flags, int n, int stride, unsigned seq,
                dpct::queue_ptr s) {
    graphs::Dyn dyn;   // (MAYA_DS4_GRAPHS: the flags' sequences)
    if (n > 0)
        pdl_launch(dpct::wrapper_register(wait_flags_kernel_wrapper).get(), 1,
                   32, 0, s, flags, n, stride, seq);
}
void set_flag(unsigned *flag, unsigned v, dpct::queue_ptr s) {
    graphs::Dyn dyn;   // (MAYA_DS4_GRAPHS: the flag's value)
    pdl_launch(dpct::wrapper_register(set_flag_kernel_wrapper).get(), 1, 1, 0,
               s, flag, v);
    win_submit(s);   // (the writer on another GPU waits for this acknowledgement before its next put - #384)
}
void tab_set(const unsigned long long *pairs, int n, dpct::queue_ptr s) {
    if (n > 0) pdl_launch(dpct::wrapper_register(tab_set_kernel_wrapper).get(),
                          cdiv(n, 128), 128, 0, s, pairs, n);
}
bool allreduce_post(float *x, int n, const ArGroup &a, int mi, unsigned seq,
                    unsigned *cnt, dpct::queue_ptr s, const HcPost &hp) {
    graphs::Dyn dyn;   // (MAYA_DS4_GRAPHS: the collective's sequence and its slot)
    if (a.nm == 2 && a.ar2 > 0 && a.pflags != nullptr && hp.res != nullptr && hp.out != nullptr && hp.dim > 0 &&
        hp.dim % 4 == 0 && hp.hc >= 1 && hp.hc <= 8 && n % hp.dim == 0) {
        const int slot = (int) (seq % (unsigned) a.slots);
        const int n4 = n / 4;
        const int blocks = std::max(1, std::min(kAr2Blocks, cdiv(n4, kThreads)));
        if (a.ar2 == 2)
            raw_launch(ar2_kernel_wrapper<true, true>,
                       blocks, kThreads, 0, s, x, n4, a.data, a.stride,
                       a.pflags, mi, slot, a.slots, seq, hp);
        else
            raw_launch(ar2_kernel_wrapper<false, true>,
                       blocks, kThreads, 0, s, x, n4, a.data, a.stride,
                       a.pflags, mi, slot, a.slots, seq, hp);
        return true;
    }
    allreduce(x, n, a, mi, seq, cnt, s);
    return false;
}
void allreduce(float *x, int n, const ArGroup &a, int mi, unsigned seq,
               unsigned *cnt, dpct::queue_ptr s) {
    graphs::Dyn dyn;   // (MAYA_DS4_GRAPHS: the collective's sequence and its slot)
    const int slot = (int) (seq % (unsigned) a.slots);
    if (a.nm == 2 && a.ar2 > 0 && a.pflags != nullptr) {   // (DS4_AR2: the put and the sums in one pipelined launch)
        const int n4 = n / 4;
        const int blocks = std::max(1, std::min(kAr2Blocks, cdiv(n4, kThreads)));
        if (a.ar2 == 2)
            raw_launch(
                ar2_kernel_wrapper<true>,
                blocks, kThreads, 0, s, x, n4, a.data, a.stride, a.pflags, mi,
                slot, a.slots, seq,
                HcPost()); // (the kernel's defaulted tail, spelled out: a
                           // function pointer
        else   //  carries no defaults, and the hook needs the count the kernel itself takes)
            raw_launch(
                ar2_kernel_wrapper<false>,
                blocks, kThreads, 0, s, x, n4, a.data, a.stride, a.pflags, mi,
                slot, a.slots, seq, HcPost());
        return;
    }
    if (a.nm > 2 && a.sums != nullptr && a.bflags != nullptr) {   // (the reduce-scatter: ar_rs_kernel)
        static const bool f16 = [] {
            const char* e = std::getenv("DS4_AR_F16");
            return e == nullptr || std::atoi(e) != 0;   // (on unless DS4_AR_F16=0)
        }();
        const int n4 = n / 4;
        const int blocks = std::max(1, std::min(kArBlocks, cdiv(n4, kThreads)));
        if (f16)
            pdl_launch(dpct::wrapper_register(ar_rs16_kernel_wrapper).get(),
                       blocks, kThreads, 0, s, x, n4, a.data, a.sums, a.stride,
                       a.bflags, a.nm, mi, slot, a.slots, seq);
        else
            pdl_launch(dpct::wrapper_register(ar_rs_kernel_wrapper).get(),
                       blocks, kThreads, 0, s, x, n4, a.data, a.sums, a.stride,
                       a.bflags, a.nm, mi, slot, a.slots, seq);
        return;
    }
    Xfer xp;
    xp.n = 1;
    xp.src[0] = x;
    xp.dst[0] = a.data + ((size_t) mi * a.slots + slot) * a.stride;
    xp.bytes[0] = (size_t) n * 4;
    xfer_put(xp, a.flags + ((size_t) mi * a.slots + slot) * 32, seq, cnt, s);
    const int n4 = n / 4;
    const int blocks = std::max(1, std::min(64, cdiv(n4, kThreads)));
    pdl_launch(dpct::wrapper_register(ar_sum_kernel_wrapper).get(), blocks,
               kThreads, 0, s, x, n4, a.data, a.stride, a.flags, a.nm, mi, slot,
               a.slots, seq);
}

#if defined(MAYA_USE_HIP) || defined(DS4_CUDA_PEER_AR)
bool allreduce_peer(float* x, int n, const PeerAr& a, int mi, unsigned seq, cudaStream_t s) {
    if (!x || (reinterpret_cast<uintptr_t>(x) & 15u) || n <= 0 || n % 4 || mi < 0 || mi > 1 || !a.recv || !a.peer_recv ||
        (reinterpret_cast<uintptr_t>(a.recv) & 15u) || (reinterpret_cast<uintptr_t>(a.peer_recv) & 15u) || !a.flags ||
        !a.peer_flags || !a.error || !a.timeout_ticks || a.stride < size_t(n) || a.stride % 4) return false;
    const int blocks = std::max(1, std::min(kPeerArBlocks, cdiv(n / 4, kThreads)));
    ar_peer_kernel<<<blocks, kThreads, 0, s>>>(x, n / 4, a, mi, seq);
    return cudaPeekAtLastError() == cudaSuccess;
}
// CUDA loads a kernel on a device at its first launch there (lazy loading, the default since CUDA 12.2), and with
// peer access on that load can wait for the device's or its peer's running work. The transports' kernels spin for
// their partner, so a first launch beside a spinning partner never returns: calibrate_peer submits both ranks from
// one thread and hung for good on 8x RTX 3090 (NVLink pairs). Load them up front on the current device.
void peer_ar_preload() {
#if !defined(MAYA_USE_HIP)
    cudaFuncAttributes fa{};
    (void) cudaFuncGetAttributes(&fa, ar_peer_kernel);
    (void) cudaFuncGetAttributes(&fa, ar_sum_kernel);
    (void) cudaFuncGetAttributes(&fa, xfer_put_kernel);
    (void) cudaFuncGetAttributes(&fa, xfer_get_kernel);
    (void) cudaFuncGetAttributes(&fa, ar2_kernel<true>);
    (void) cudaFuncGetAttributes(&fa, ar2_kernel<false>);
    (void) (void)0;
#endif
}
#endif

// allreduce_dma with DS4_AR_F16=0: its pieces' schedule with the FP32 partials (x's own rows out, no FP16 copy) - the
// copies out on aux's s2 (the D2H engine), the sums (ar_sum_zc_kernel) and the gather (ar_from_zc_kernel) by the SMs
// from host memory; past DS4_AR_ZC's members or without aux, ar_rs_kernel.  The rows and the sums are F32-sized
// already (G.arb.data, G.arb.sums).  x's slice [q0, q1) of a piece takes its sums in place and goes out from there;
// the gather writes the rest of the piece only past this member's own flags, so past every copy out of x
// DS4_AR_ZC_BLOCKS (1024 unless set): the zero-copy all-reduce kernels' grid at most - they spend their time waiting
// on PCIe loads, so a full grid holds every SM through them; a few dozen blocks keep the link as busy and leave the
// rest of the device to work beside them (a paired prompt run, the slabs' sums).  Each sum is its element's alone:
// the same bits at any grid
static int ar_zc_blocks() {
    static const int n = [] {
        const char* e = std::getenv("DS4_AR_ZC_BLOCKS");
        return e != nullptr && std::atoi(e) > 0 ? std::atoi(e) : 1024;
    }();
    return n;
}
static void allreduce_dma_f32(float *x, int n, const ArGroup &a, int mi,
                              unsigned seq, dpct::queue_ptr s, const ArAux *aux,
                              int zc_max) {
    const int slot = (int) (seq % (unsigned) a.slots), nm = a.nm, n4 = n / 4;
    if (nm > std::min(8, zc_max) || aux == nullptr ||
        aux->s2 == &dpct::get_in_order_queue()) {
        allreduce(x, n, a, mi, seq, nullptr, s);   // (three members or more, sums and bflags: ar_rs_kernel)
        return;
    }
    sycl::float4 *x4 = (sycl::float4 *)x;
    auto hrow = [&](int m) {
                             return (sycl::float4 *)(a.data + ((size_t)m * a.slots + slot) * a.stride); };
    sycl::float4 *hsum = (sycl::float4 *)(a.sums + (size_t)slot * a.stride);
    const int fs = a.slots * kArBlocks * 8;
    const int P4 = cdiv(n4, kArPieces);
    auto piece = [&](int p, int& p0, int& p1, int& q0, int& q1) {
        p0 = std::min(n4, p * P4), p1 = std::min(n4, p0 + P4);
        const int cqp = cdiv(std::max(1, p1 - p0), nm);
        q0 = std::min(p1, p0 + mi * cqp), q1 = std::min(p1, q0 + cqp);
    };
    auto rfp = [&](int p) { return a.bflags + ((size_t) slot * kArBlocks + p) * 8; };
    auto sfp = [&](int p) { return a.bflags + (((size_t) nm * a.slots + slot) * kArBlocks + p) * 8; };
    dpct::sync_barrier(aux->ev[0], s);
    maya::gpuport::stream_wait_event(aux->s2, aux->ev[0]);
    for (int p = 0; p < kArPieces; ++p) {
        int p0, p1, q0, q1;
        piece(p, p0, p1, q0, q1);
        /* DPCT1124: cudaMemcpyAsync is migrated to asynchronous memcpy API. While the origin API might be synchronous, it depends on the type of operand memory, so you may need to call wait() on event return by memcpy API to ensure synchronization behavior. */
        if (q0 > p0)
            aux->s2->memcpy(hrow(mi) + p0, x4 + p0, (size_t)(q0 - p0) * 16);
        /* DPCT1124: cudaMemcpyAsync is migrated to asynchronous memcpy API. While the origin API might be synchronous, it depends on the type of operand memory, so you may need to call wait() on event return by memcpy API to ensure synchronization behavior. */
        if (p1 > q1)
            aux->s2->memcpy(hrow(mi) + q1, x4 + q1, (size_t)(p1 - q1) * 16);
        pdl_launch(dpct::wrapper_register(set_flag_kernel_wrapper).get(), 1, 1,
                   0, aux->s2, rfp(p) + (size_t)mi * fs, seq);
    }
    for (int p = 0; p < kArPieces; ++p) {
        int p0, p1, q0, q1;
        piece(p, p0, p1, q0, q1);
        pdl_launch(dpct::wrapper_register(wait_flags_kernel_wrapper).get(), 1,
                   32, 0, s, rfp(p), nm, fs, seq);
        if (q1 > q0)
            pdl_launch(
                dpct::wrapper_register(ar_sum_zc_kernel_wrapper).get(),
                std::max(1, std::min(ar_zc_blocks(), cdiv(q1 - q0, kThreads))),
                kThreads, 0, s, x4, (const sycl::float4 *)hrow(0),
                a.slots * a.stride / 4, nm, mi, q0, q1);
        dpct::sync_barrier(aux->ev[1 + p], s);
    }
    for (int p = 0; p < kArPieces; ++p) {
        int p0, p1, q0, q1;
        piece(p, p0, p1, q0, q1);
        maya::gpuport::stream_wait_event(aux->s2, aux->ev[1 + p]);
        /* DPCT1124: cudaMemcpyAsync is migrated to asynchronous memcpy API. While the origin API might be synchronous, it depends on the type of operand memory, so you may need to call wait() on event return by memcpy API to ensure synchronization behavior. */
        if (q1 > q0)
            aux->s2->memcpy(hsum + q0, x4 + q0, (size_t)(q1 - q0) * 16);
        pdl_launch(dpct::wrapper_register(set_flag_kernel_wrapper).get(), 1, 1,
                   0, aux->s2, sfp(p) + (size_t)mi * fs, seq);
    }
    for (int p = 0; p < kArPieces; ++p) {
        int p0, p1, q0, q1;
        piece(p, p0, p1, q0, q1);
        pdl_launch(dpct::wrapper_register(wait_flags_kernel_wrapper).get(), 1,
                   32, 0, s, sfp(p), nm, fs, seq);
        if (p1 > p0)
            pdl_launch(
                dpct::wrapper_register(ar_from_zc_kernel_wrapper).get(),
                std::max(1, std::min(ar_zc_blocks(), cdiv(p1 - p0, kThreads))),
                kThreads, 0, s, x4, (const sycl::float4 *)hsum, p1, q0, q1, p0);
    }
}

void allreduce_dma(float *x, int n, const ArGroup &a, int mi, unsigned seq,
                   void *scratch, dpct::queue_ptr s, const ArAux *aux) {
    const int slot = (int) (seq % (unsigned) a.slots), nm = a.nm;
    const int n4 = n / 4, cq = (n4 + nm - 1) / nm;
    const int c0 = std::min(n4, mi * cq), c1 = std::min(n4, (mi + 1) * cq);
    sycl::uint2 *own = (sycl::uint2 *)
        scratch; // this member's FP16 partial (a uint2 a float4), then the sums
    sycl::uint2 *peers =
        own + n4; // [nm][cq]: the members' partials of slice mi
    auto hrow = [&](int m) {
                             return (sycl::uint2 *)(a.data + ((size_t)m * a.slots + slot) * a.stride); };
    sycl::uint2 *hsum = (sycl::uint2 *)(a.sums + (size_t)slot * a.stride);
    // (ar_rs16_kernel's first block's flags: member m's partial out at rf + m * fs, its sums at sf + m * fs)
    unsigned* rf = a.bflags + (size_t) slot * kArBlocks * 8;
    unsigned* sf = a.bflags + ((size_t) nm * a.slots + slot) * kArBlocks * 8;
    const int fs = a.slots * kArBlocks * 8;
    const int blocks = std::max(1, std::min(1024, cdiv(n4, kThreads)));
    // the H2D side by the SMs up to 4 members (16K-token prompt on 9 GPUs, --tp 4: 743 -> 785 tok/s), the copy
    // engine past that (--tp 8: 719 by the copy engine, 676 by the SMs); DS4_AR_ZC=0 / 1 / 2.. sets the most members
    static const int zc_max = [] {
        const char* e = std::getenv("DS4_AR_ZC");
        return e != nullptr ? std::atoi(e) : 4;
    }();
    // DS4_AR_F16=0: the FP32 partials (allreduce_dma_f32), as the decode's ar_rs_kernel then; else FP16 on the wire
    static const bool f32 = [] {
        const char* e = std::getenv("DS4_AR_F16");
        return e != nullptr && std::atoi(e) == 0;
    }();
    if (f32) {
        allreduce_dma_f32(x, n, a, mi, seq, s, aux, zc_max);
        return;
    }
    pdl_launch(dpct::wrapper_register(ar_to16_kernel_wrapper).get(), blocks,
               kThreads, 0, s, (const sycl::float4 *)x, n4, own);
    if (nm <= std::min(8, zc_max) && aux != nullptr &&
        aux->s2 != &dpct::get_in_order_queue()) {
        // in kArPieces pieces, each cut in nm slices: the copies out on s2 (the D2H engine) beside the sums' and the
        // gather's reads on s (the SMs, H2D) - piece p + 1 goes out while piece p is summed; ar_rs16's flags, a
        // block's slot a piece.  (The first flags wait for every member's partial of the piece; s's last gather waits
        // for this member's own copies too, so c.y is free again past it.)
        const int P4 = cdiv(n4, kArPieces);
        auto piece = [&](int p, int& p0, int& p1, int& q0, int& q1) {
            p0 = std::min(n4, p * P4), p1 = std::min(n4, p0 + P4);
            const int cqp = cdiv(std::max(1, p1 - p0), nm);
            q0 = std::min(p1, p0 + mi * cqp), q1 = std::min(p1, q0 + cqp);
        };
        auto rfp = [&](int p) { return a.bflags + ((size_t) slot * kArBlocks + p) * 8; };
        auto sfp = [&](int p) { return a.bflags + (((size_t) nm * a.slots + slot) * kArBlocks + p) * 8; };
        dpct::sync_barrier(aux->ev[0], s);
        maya::gpuport::stream_wait_event(aux->s2, aux->ev[0]);
        for (int p = 0; p < kArPieces; ++p) {
            int p0, p1, q0, q1;
            piece(p, p0, p1, q0, q1);
            /* DPCT1124: cudaMemcpyAsync is migrated to asynchronous memcpy API. While the origin API might be synchronous, it depends on the type of operand memory, so you may need to call wait() on event return by memcpy API to ensure synchronization behavior. */
            if (q0 > p0)
                aux->s2->memcpy(hrow(mi) + p0, own + p0, (size_t)(q0 - p0) * 8);
            /* DPCT1124: cudaMemcpyAsync is migrated to asynchronous memcpy API. While the origin API might be synchronous, it depends on the type of operand memory, so you may need to call wait() on event return by memcpy API to ensure synchronization behavior. */
            if (p1 > q1)
                aux->s2->memcpy(hrow(mi) + q1, own + q1, (size_t)(p1 - q1) * 8);
            pdl_launch(dpct::wrapper_register(set_flag_kernel_wrapper).get(), 1,
                       1, 0, aux->s2, rfp(p) + (size_t)mi * fs, seq);
        }
        for (int p = 0; p < kArPieces; ++p) {
            int p0, p1, q0, q1;
            piece(p, p0, p1, q0, q1);
            pdl_launch(dpct::wrapper_register(wait_flags_kernel_wrapper).get(),
                       1, 32, 0, s, rfp(p), nm, fs, seq);
            if (q1 > q0)
                pdl_launch(
                    dpct::wrapper_register(ar_sum16_zc_kernel_wrapper).get(),
                    std::max(1,
                             std::min(ar_zc_blocks(), cdiv(q1 - q0, kThreads))),
                    kThreads, 0, s, (sycl::float4 *)x, own, hrow(0),
                    a.slots * a.stride / 2, nm, mi, q0, q1);
            dpct::sync_barrier(aux->ev[1 + p], s);
        }
        for (int p = 0; p < kArPieces; ++p) {
            int p0, p1, q0, q1;
            piece(p, p0, p1, q0, q1);
            maya::gpuport::stream_wait_event(aux->s2, aux->ev[1 + p]);
            /* DPCT1124: cudaMemcpyAsync is migrated to asynchronous memcpy API. While the origin API might be synchronous, it depends on the type of operand memory, so you may need to call wait() on event return by memcpy API to ensure synchronization behavior. */
            if (q1 > q0)
                aux->s2->memcpy(hsum + q0, own + q0, (size_t)(q1 - q0) * 8);
            pdl_launch(dpct::wrapper_register(set_flag_kernel_wrapper).get(), 1,
                       1, 0, aux->s2, sfp(p) + (size_t)mi * fs, seq);
        }
        for (int p = 0; p < kArPieces; ++p) {
            int p0, p1, q0, q1;
            piece(p, p0, p1, q0, q1);
            pdl_launch(dpct::wrapper_register(wait_flags_kernel_wrapper).get(),
                       1, 32, 0, s, sfp(p), nm, fs, seq);
            if (p1 > p0)
                pdl_launch(
                    dpct::wrapper_register(ar_from16_zc_kernel_wrapper).get(),
                    std::max(1,
                             std::min(ar_zc_blocks(), cdiv(p1 - p0, kThreads))),
                    kThreads, 0, s, (sycl::float4 *)x, hsum, p1, q0, q1, p0);
        }
        return;
    }
    /* DPCT1124: cudaMemcpyAsync is migrated to asynchronous memcpy API. While the origin API might be synchronous, it depends on the type of operand memory, so you may need to call wait() on event return by memcpy API to ensure synchronization behavior. */
    if (c0 > 0)
        s->memcpy(hrow(mi), own, (size_t)c0 * 8); // (the others' slices)
    /* DPCT1124: cudaMemcpyAsync is migrated to asynchronous memcpy API. While the origin API might be synchronous, it depends on the type of operand memory, so you may need to call wait() on event return by memcpy API to ensure synchronization behavior. */
    if (c1 < n4) s->memcpy(hrow(mi) + c1, own + c1, (size_t)(n4 - c1) * 8);
    pdl_launch(dpct::wrapper_register(set_flag_kernel_wrapper).get(), 1, 1, 0,
               s, rf + (size_t)mi * fs, seq);
    pdl_launch(dpct::wrapper_register(wait_flags_kernel_wrapper).get(), 1, 32,
               0, s, rf, nm, fs, seq);
    if (nm <= std::min(8, zc_max)) {
        const int nb = std::max(1, std::min(ar_zc_blocks(), cdiv(c1 - c0, kThreads)));
        if (c1 > c0) {
            pdl_launch(dpct::wrapper_register(ar_sum16_zc_kernel_wrapper).get(),
                       nb, kThreads, 0, s, (sycl::float4 *)x, own, hrow(0),
                       a.slots * a.stride / 2, nm, mi, c0, c1);
            /* DPCT1124: cudaMemcpyAsync is migrated to asynchronous memcpy API. While the origin API might be synchronous, it depends on the type of operand memory, so you may need to call wait() on event return by memcpy API to ensure synchronization behavior. */
            s->memcpy(hsum + c0, own + c0, (size_t)(c1 - c0) * 8);
        }
        pdl_launch(dpct::wrapper_register(set_flag_kernel_wrapper).get(), 1, 1,
                   0, s, sf + (size_t)mi * fs, seq);
        pdl_launch(dpct::wrapper_register(wait_flags_kernel_wrapper).get(), 1,
                   32, 0, s, sf, nm, fs, seq);
        pdl_launch(dpct::wrapper_register(ar_from16_zc_kernel_wrapper).get(),
                   std::min(blocks, ar_zc_blocks()), kThreads, 0, s,
                   (sycl::float4 *)x, hsum, n4, c0, c1, 0);
        return;
    }
    if (c1 > c0) {
        for (int m = 0; m < nm; ++m)
            if (m != mi)
                /* DPCT1124: cudaMemcpyAsync is migrated to asynchronous memcpy API. While the origin API might be synchronous, it depends on the type of operand memory, so you may need to call wait() on event return by memcpy API to ensure synchronization behavior. */
                s->memcpy(peers + (size_t)m * cq, hrow(m) + c0,
                          (size_t)(c1 - c0) * 8);
        pdl_launch(dpct::wrapper_register(ar_sum16_kernel_wrapper).get(),
                   std::max(1, std::min(1024, cdiv(c1 - c0, kThreads))),
                   kThreads, 0, s, (sycl::float4 *)x, own, peers, (size_t)cq,
                   nm, mi, c0, c1);
        /* DPCT1124: cudaMemcpyAsync is migrated to asynchronous memcpy API. While the origin API might be synchronous, it depends on the type of operand memory, so you may need to call wait() on event return by memcpy API to ensure synchronization behavior. */
        s->memcpy(hsum + c0, own + c0, (size_t)(c1 - c0) * 8);
    }
    pdl_launch(dpct::wrapper_register(set_flag_kernel_wrapper).get(), 1, 1, 0,
               s, sf + (size_t)mi * fs, seq);
    pdl_launch(dpct::wrapper_register(wait_flags_kernel_wrapper).get(), 1, 32,
               0, s, sf, nm, fs, seq);
    /* DPCT1124: cudaMemcpyAsync is migrated to asynchronous memcpy API. While the origin API might be synchronous, it depends on the type of operand memory, so you may need to call wait() on event return by memcpy API to ensure synchronization behavior. */
    if (c0 > 0) s->memcpy(own, hsum, (size_t)c0 * 8);
    /* DPCT1124: cudaMemcpyAsync is migrated to asynchronous memcpy API. While the origin API might be synchronous, it depends on the type of operand memory, so you may need to call wait() on event return by memcpy API to ensure synchronization behavior. */
    if (c1 < n4) s->memcpy(own + c1, hsum + c1, (size_t)(n4 - c1) * 8);
    pdl_launch(dpct::wrapper_register(ar_from16_kernel_wrapper).get(), blocks,
               kThreads, 0, s, (sycl::float4 *)x, own, n4, c0, c1);
}

// ---------------------------------------------------------------- the host-summed all-reduce
int ar_host_pieces() {
    static const int n = [] {
        const char* e = std::getenv("DS4_AR_HOST_PIECES");
        return std::max(1, std::min(kArBlocks, e != nullptr ? std::atoi(e) : 4));
    }();
    return n;
}
namespace {
int cuda_numa_node(int dev) try { // (-1: unknown)
    char bus[32] = {};
    /* DPCT1007: Migration of cudaDeviceGetPCIBusId is not supported. */
    if (maya::gpuport::pci_bus_id(bus, sizeof bus, dev) != 0) return -1;
    std::string id(bus);
    for (char& c : id) c = (char) std::tolower((unsigned char) c);
    std::FILE* f = std::fopen(("/sys/bus/pci/devices/" + id + "/numa_node").c_str(), "r");
    if (f == nullptr) return -1;
    int node = -1;
    if (std::fscanf(f, "%d", &node) != 1) node = -1;
    std::fclose(f);
    return node;
}
catch (sycl::exception const &exc) {
  std::cerr << exc.what() << "Exception caught at file:" << __FILE__
            << ", line:" << __LINE__ << std::endl;
  std::exit(1);
}
// pinned host memory on NUMA node `node` (-1: anywhere; preferred, as os::anon_alloc: a full node lends the rest from
// the others, #507), mapped for every device (Windows: anywhere)
void *numa_pinned(size_t bytes, int node) try {
#if defined(_WIN32)
    (void) node;
    void* p = nullptr;
    if (cudaHostAlloc(&p, bytes, cudaHostAllocPortable | cudaHostAllocMapped) != cudaSuccess) return nullptr;
    std::memset(p, 0, bytes);
    return p;
#else
    void* p = mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (p == MAP_FAILED) return nullptr;
    if (node >= 0) {
        unsigned long mask[4] = {0, 0, 0, 0};
        mask[node / 64] = 1ul << (node % 64);
        syscall(SYS_mbind, p, bytes, 1 /* MPOL_PREFERRED */, mask, 256, 0);
    }
    std::memset(p, 0, bytes);
    /* DPCT1027: The call to cudaHostRegister was replaced with 0 because SYCL currently does not support registering of existing host memory for use by device. Use USM to allocate memory for use by host and device. */
    if ((dpct::err0)1 != 0) {
        munmap(p, bytes);
        return nullptr;
    }
    return p;
#endif
}
catch (sycl::exception const &exc) {
  std::cerr << exc.what() << "Exception caught at file:" << __FILE__
            << ", line:" << __LINE__ << std::endl;
  std::exit(1);
}
void numa_free(void* p, size_t bytes) {
#if defined(_WIN32)
    (void) bytes;
    cudaFreeHost(p);
#else
    /* DPCT1026: The call to cudaHostUnregister was removed because SYCL currently does not support registering of existing host memory for use by device. Use USM to allocate memory for use by host and device. */
    munmap(p, bytes);
#endif
}
}  // namespace

struct HostReducer::Impl {
    ArGroup a;
    size_t max_n = 0, bytes = 0;
    std::vector<uint16_t*> rows;   // [member]: slots x max_n
    uint16_t* sums = nullptr;      // slots x max_n
    std::unique_ptr<Pool> pool;
    std::mutex mu;
    std::condition_variable cv;
    std::deque<std::pair<unsigned, int>> q;
    bool quit = false;
    std::thread th;
    double t_wait = 0, t_sum = 0;   // (DS4_AR_HOST_STATS: printed at the end)
    long n_sums = 0;
    void loop() {
        for (;;) {
            std::pair<unsigned, int> job;
            {
                std::unique_lock<std::mutex> lk(mu);
                cv.wait(lk, [&] { return quit || !q.empty(); });
                if (q.empty()) return;
                job = q.front();
                q.pop_front();
            }
            const unsigned seq = job.first;
            const int slot = (int) (seq % (unsigned) a.slots), nm = a.nm, n4 = job.second / 4;
            const int NP = ar_host_pieces(), P4 = (n4 + NP - 1) / NP, fs = a.slots * kArBlocks * 8;
            const uint16_t* rp[16];
            for (int m = 0; m < nm && m < 16; ++m) rp[m] = rows[(size_t) m] + (size_t) slot * max_n;
            uint16_t* out = sums + (size_t) slot * max_n;
            for (int p = 0; p < NP; ++p) {
                const size_t h0 = (size_t) std::min(n4, p * P4) * 4, h1 = (size_t) std::min(n4, (p + 1) * P4) * 4;
                const unsigned* rf = a.bflags + ((size_t) slot * kArBlocks + p) * 8;
                const auto tw = std::chrono::steady_clock::now();
                for (int m = 0; m < nm; ++m) {   // (every member's piece out: its flag, after its copy)
                    int spins = 0;
                    while ((int) (*(volatile const unsigned*) (rf + (size_t) m * fs) - seq) < 0) {
                        if (++spins > 2000) std::this_thread::sleep_for(std::chrono::microseconds(20));
                        else cpu_relax();
                    }
                }
                std::atomic_thread_fence(std::memory_order_acquire);
                const auto ts = std::chrono::steady_clock::now();
                t_wait += std::chrono::duration<double, std::milli>(ts - tw).count();
                const int T = pool->size();
                pool->run(T, [&](int t) {
                    const size_t a0 = h0 + (h1 - h0) * (size_t) t / (size_t) T / 8 * 8,
                                 a1 = t + 1 == T ? h1 : h0 + (h1 - h0) * (size_t) (t + 1) / (size_t) T / 8 * 8;
                    if (a1 > a0) ar_host_sum(rp, nm, out, a0, a1);
                });
                std::atomic_thread_fence(std::memory_order_seq_cst);
                *(volatile unsigned*) (a.bflags + (((size_t) nm * a.slots + slot) * kArBlocks + p) * 8) = seq;
                t_sum += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ts).count();
                ++n_sums;
            }
        }
    }
};
HostReducer::HostReducer(const ArGroup& a, const std::vector<int>& devs, size_t max_n, int threads) : p_(new Impl) {
    p_->a = a;
    p_->max_n = (max_n + 63) / 64 * 64;
    p_->bytes = (size_t) a.slots * p_->max_n * 2;
    std::vector<int> nodes;
    for (int dv : devs) nodes.push_back(cuda_numa_node(dv));
    int sum_node = -1, best = 0;
    for (int nd : nodes) {
        const int c = (int) std::count(nodes.begin(), nodes.end(), nd);
        if (nd >= 0 && c > best) best = c, sum_node = nd;
    }
    for (size_t m = 0; m < devs.size(); ++m) p_->rows.push_back((uint16_t*) numa_pinned(p_->bytes, nodes[m]));
    p_->sums = (uint16_t*) numa_pinned(p_->bytes, sum_node);
    std::vector<int> cpus;   // (DS4_AR_HOST_PIN=1: pinned to the physical cores, both nodes interleaved)
    if (const char* pe = std::getenv("DS4_AR_HOST_PIN"); pe != nullptr && std::atoi(pe) != 0)
        for (int c = 0; c < (int) std::thread::hardware_concurrency() / 2; ++c) cpus.push_back(c);
    p_->pool = std::make_unique<Pool>(std::max(0, threads - 1), cpus, 2000);
    p_->th = std::thread([this] { p_->loop(); });
}
bool HostReducer::ok() const {
    if (p_->sums == nullptr) return false;
    for (uint16_t* r : p_->rows)
        if (r == nullptr) return false;
    return true;
}
uint16_t* HostReducer::row(int m, int slot) const { return p_->rows[(size_t) m] + (size_t) slot * p_->max_n; }
uint16_t* HostReducer::sum(int slot) const { return p_->sums + (size_t) slot * p_->max_n; }
HostReducer::~HostReducer() {
    {
        std::lock_guard<std::mutex> lk(p_->mu);
        p_->quit = true;
    }
    p_->cv.notify_all();
    if (p_->th.joinable()) p_->th.join();
    if (std::getenv("DS4_AR_HOST_STATS") != nullptr)
        std::fprintf(stderr, "host all-reduce: %ld pieces summed, waiting %.1f ms, summing %.1f ms\n", p_->n_sums,
                     p_->t_wait, p_->t_sum);
    for (uint16_t* r : p_->rows)
        if (r != nullptr) numa_free(r, p_->bytes);
    if (p_->sums != nullptr) numa_free(p_->sums, p_->bytes);
    delete p_;
}
void HostReducer::submit(unsigned seq, int n) {
    {
        std::lock_guard<std::mutex> lk(p_->mu);
        p_->q.push_back({seq, n});
    }
    p_->cv.notify_one();
}

#if !defined(MAYA_USE_HIP)
namespace {
// cuStreamWaitValue32 from the driver (no link to libcuda): nullptr where the driver or the runtime has none
using WaitValue32 = int (*)(dpct::queue_ptr, dpct::device_ptr, unsigned int,
                            unsigned int);
WaitValue32 ar_wait_fn() try {
    static const WaitValue32 f = nullptr;
    return f;
}
catch (sycl::exception const &exc) {
  std::cerr << exc.what() << "Exception caught at file:" << __FILE__
            << ", line:" << __LINE__ << std::endl;
  std::exit(1);
}
}  // namespace
#endif

// a chunk's sum read back (DS4_AR_BACK_DMA=1, where the driver has stream waits): the stream itself waits for each
// piece's flag and the piece is DMA'd into this member's own FP16 rows (out by then: the host sums a piece only once
// every member's is in), then converted - where the zero-copy kernel read it at half the link's speed beside the expert
// ring's copies (76 MB: 20.5 ms against 11.5, an RTX 5060 Ti on PCIe 3.0 x8) and spun on the flag on the GPU
void allreduce_host(float *x, int n, const ArGroup &a, const HostReducer &hr,
                    int mi, unsigned seq, void *scratch, dpct::queue_ptr s,
                    const ArAux &aux) {
    const int slot = (int) (seq % (unsigned) a.slots), nm = a.nm, n4 = n / 4, NP = ar_host_pieces(), P4 = cdiv(n4, NP);
    const int fs = a.slots * kArBlocks * 8;
    sycl::uint2 *own = (sycl::uint2 *)scratch;
    sycl::uint2 *hrow = (sycl::uint2 *)hr.row(mi, slot);
    const sycl::uint2 *hsum = (const sycl::uint2 *)hr.sum(slot);
    pdl_launch(dpct::wrapper_register(ar_to16_kernel_wrapper).get(),
               std::max(1, std::min(1024, cdiv(n4, kThreads))), kThreads, 0, s,
               (const sycl::float4 *)x, n4, own);
    dpct::sync_barrier(aux.ev[0], s);
    maya::gpuport::stream_wait_event(aux.s2, aux.ev[0]);
    for (int p = 0; p < NP; ++p) {
        const int p0 = std::min(n4, p * P4), p1 = std::min(n4, p0 + P4);
        /* DPCT1124: cudaMemcpyAsync is migrated to asynchronous memcpy API. While the origin API might be synchronous, it depends on the type of operand memory, so you may need to call wait() on event return by memcpy API to ensure synchronization behavior. */
        if (p1 > p0) aux.s2->memcpy(hrow + p0, own + p0, (size_t)(p1 - p0) * 8);
        pdl_launch(dpct::wrapper_register(set_flag_kernel_wrapper).get(), 1, 1,
                   0, aux.s2,
                   a.bflags + ((size_t)slot * kArBlocks + p) * 8 +
                       (size_t)mi * fs,
                   seq);
    }
#if !defined(MAYA_USE_HIP)
    if (const WaitValue32 wait = ar_wait_fn()) {
        bool ok = true;
        for (int p = 0; p < NP && ok; ++p) {
            const int p0 = std::min(n4, p * P4), p1 = std::min(n4, p0 + P4);
            const unsigned* f = a.bflags + (((size_t) nm * a.slots + slot) * kArBlocks + p) * 8;
            ok = wait(maya::gpuport::q_of(s), (dpct::device_ptr)f, seq,
                      0u) == 0;
            if (ok && p1 > p0) {
                /* DPCT1124: cudaMemcpyAsync is migrated to asynchronous memcpy API. While the origin API might be synchronous, it depends on the type of operand memory, so you may need to call wait() on event return by memcpy API to ensure synchronization behavior. */
                s->memcpy(own + p0, hsum + p0, (size_t)(p1 - p0) * 8);
                pdl_launch(
                    dpct::wrapper_register(ar_from16_kernel_wrapper).get(),
                    std::max(1, std::min(1024, cdiv(p1 - p0, kThreads))),
                    kThreads, 0, s, (sycl::float4 *)x + p0,
                    (const sycl::uint2 *)own + p0, p1 - p0, 0, 0);
            }
            if (!ok) {   // (the driver refused the wait: this piece on, as the kernels read them)
                for (int q = p; q < NP; ++q) {
                    const int q0 = std::min(n4, q * P4), q1 = std::min(n4, q0 + P4);
                    pdl_launch(
                        dpct::wrapper_register(wait_flags_kernel_wrapper).get(),
                        1, 32, 0, s,
                        a.bflags +
                            (((size_t)nm * a.slots + slot) * kArBlocks + q) * 8,
                        1, 0, seq);
                    if (q1 > q0)
                        pdl_launch(
                            dpct::wrapper_register(ar_from16_zc_kernel_wrapper)
                                .get(),
                            std::max(1, std::min(ar_zc_blocks(),
                                                 cdiv(q1 - q0, kThreads))),
                            kThreads, 0, s, (sycl::float4 *)x, hsum, q1, q1, q1,
                            q0);
                }
            }
        }
        return;
    }
#endif
    for (int p = 0; p < NP; ++p) {
        const int p0 = std::min(n4, p * P4), p1 = std::min(n4, p0 + P4);
        pdl_launch(
            dpct::wrapper_register(wait_flags_kernel_wrapper).get(), 1, 32, 0,
            s, a.bflags + (((size_t)nm * a.slots + slot) * kArBlocks + p) * 8,
            1, 0, seq);
        if (p1 > p0)
            pdl_launch(
                dpct::wrapper_register(ar_from16_zc_kernel_wrapper).get(),
                std::max(1, std::min(ar_zc_blocks(), cdiv(p1 - p0, kThreads))),
                kThreads, 0, s, (sycl::float4 *)x, hsum, p1, p1, p1, p0);
    }
}

}  // namespace maya::ds4

