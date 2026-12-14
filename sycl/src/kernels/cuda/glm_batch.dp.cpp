// src/kernels/cuda/glm_batch.cu - see include/maya/kernels/glm_batch.hpp.
//
// Every kernel here is the batched twin of a one-token kernel in glm_fast.cu with the same per-token arithmetic
// (same operation order where the order is observable), so a prompt read in chunks leaves the state the token path
// would have left up to float rounding - the projections around them (FP16 tensor-core GEMMs instead of q8_1 dot
// products) are where the two paths really differ, as llama.cpp's batched and one-token paths do.
#if defined(MAYA_USE_HIP)
// rocWMMA (the f16q prompt attention) knows gfx11 and gfx12 only: its config.hpp stops a device pass for any other
// architecture (RDNA 2, gfx1030) with a static_assert, so that pass leaves it out and compiles the f16q kernel empty -
// a GPU without WMMA never takes f16q (glm_prefill.cu's mla_attn_path).  The host pass reads it only when the build
// targets WMMA-capable archs (hip_backend.cmake's MAYA_HAS_WMMA) - an RDNA 2-only build skips the include entirely,
// so it links without the rocWMMA headers (ROCm 7 no longer ships them).
#if (!(defined(__HIP_DEVICE_COMPILE__) && __HIP_DEVICE_COMPILE__) && MAYA_HAS_WMMA) || \
    ((defined(__HIP_DEVICE_COMPILE__) && __HIP_DEVICE_COMPILE__) && (defined(__gfx1100__) || defined(__gfx1101__) || \
    defined(__gfx1102__) || defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1200__) || defined(__gfx1201__)))
#define MAYA_ROCWMMA 1
#else
#define MAYA_ROCWMMA 0
#endif
#if MAYA_ROCWMMA
// The HIP bf16/fp8 headers rocWMMA pulls in define the __shfl_*_sync names that the force-included hip_compat macros
// remap; hide the macros while they are read.
#pragma push_macro("__shfl_xor_sync")
#undef __shfl_xor_sync
#pragma push_macro("__shfl_down_sync")
#undef __shfl_down_sync
#pragma push_macro("__shfl_up_sync")
#undef __shfl_up_sync
#pragma push_macro("__shfl_sync")
#undef __shfl_sync
#include <rocwmma/rocwmma.hpp>
#pragma pop_macro("__shfl_xor_sync")
#pragma pop_macro("__shfl_down_sync")
#pragma pop_macro("__shfl_up_sync")
#pragma pop_macro("__shfl_sync")
#endif
#endif
#define DPCT_PROFILING_ENABLED
#include <sycl/sycl.hpp>
#include <dpct/dpct.hpp>
#include "maya/sycl_queue.hpp"
#include "maya/sycl_attn.hpp"
#include "maya/sycl_kda_chunk.hpp"
#include "maya/kernels/glm_batch.hpp"
#include "dsa_topk.dp.hpp"
#include "glm_lat8.dp.hpp"

#if !defined(MAYA_USE_HIP)
#endif

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#if !defined(MAYA_USE_HIP)
#include "maya/core/glm_ampere_safety.hpp"
#include "glm_prompt_dsa.dp.hpp" // dsa_indexer below
#endif

namespace maya::kernels::glmb {
namespace {

__dpct_inline__ float warp_sum(float v) {
#if defined(MAYA_USE_HIP) && defined(__gfx906__)
    v += __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(int, v), 0x401f));
    v += __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(int, v), 0x201f));
    v += __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(int, v), 0x101f));
    v += __builtin_bit_cast(float, __builtin_amdgcn_update_dpp(0, __builtin_bit_cast(int, v), 0x4e, 0xf, 0xf, false));
    v += __builtin_bit_cast(float, __builtin_amdgcn_update_dpp(0, __builtin_bit_cast(int, v), 0xb1, 0xf, 0xf, false));
    return v;
#else
#pragma unroll
    /* DPCT1108: '__shfl_xor_sync' was migrated with the experimental feature masked sub_group function which may not be supported by all compilers or runtimes. You may need to adjust the code. */
    for (int o = 16; o > 0; o >>= 1) v +=
        dpct::experimental::permute_sub_group_by_xor(
            0xffffffffu, sycl::ext::oneapi::this_work_item::get_sub_group(), v,
            o);
    return v;
#endif
}
__dpct_inline__ float warp_max(float v) {
#if defined(MAYA_USE_HIP) && defined(__gfx906__)
    v = fmaxf(v, __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(int, v), 0x401f)));
    v = fmaxf(v, __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(int, v), 0x201f)));
    v = fmaxf(v, __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(int, v), 0x101f)));
    v = fmaxf(v, __builtin_bit_cast(float, __builtin_amdgcn_update_dpp(0, __builtin_bit_cast(int, v), 0x4e, 0xf, 0xf, false)));
    v = fmaxf(v, __builtin_bit_cast(float, __builtin_amdgcn_update_dpp(0, __builtin_bit_cast(int, v), 0xb1, 0xf, 0xf, false)));
    return v;
#else
#pragma unroll
    /* DPCT1108: '__shfl_xor_sync' was migrated with the experimental feature masked sub_group function which may not be supported by all compilers or runtimes. You may need to adjust the code. */
    for (int o = 16; o > 0; o >>= 1) v = sycl::fmax(
        v, dpct::experimental::permute_sub_group_by_xor(
               0xffffffffu, sycl::ext::oneapi::this_work_item::get_sub_group(),
               v, o));
    return v;
#endif
}
// block-wide sum; every thread gets the total.  sh: >= 32 floats.  blockDim % 32 == 0.
__dpct_inline__ float block_sum(float v, float *sh) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    const int lane = item_ct1.get_local_id(2) & 31,
              w = item_ct1.get_local_id(2) >> 5,
              nw = item_ct1.get_local_range(2) >> 5;
    v = warp_sum(v);
    /* DPCT1065: Consider replacing sycl::nd_item::barrier() with sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better performance if there is no access to global memory. */
    item_ct1.barrier();
    if (lane == 0) sh[w] = v;
    /* DPCT1065: Consider replacing sycl::nd_item::barrier() with sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better performance if there is no access to global memory. */
    item_ct1.barrier();
    float t = 0.0f;
#pragma unroll
    for (int i = 0; i < nw; ++i) t += sh[i];
    return t;
}
// the DSA latent cache is FP16 (uint16_t bits): read / written in F32
__dpct_inline__ float lat_f(uint16_t v) {
    return sycl::vec<sycl::half, 1>(
               sycl::bit_cast<sycl::half, unsigned short>(v))
        .convert<float, sycl::rounding_mode::automatic>()[0];
}
__dpct_inline__ uint16_t lat_h(float v) {
    return sycl::bit_cast<unsigned short, sycl::half>(
               sycl::vec<float, 1>(v)
                   .convert<sycl::half, sycl::rounding_mode::automatic>()[0]);
}
// the INT8 latent records as FP16: lat8_rec, lat8_h4, lat8_h8 (glm_lat8.cuh)
__dpct_inline__ float dsigmoid(float x) {
    return 1.0f / (1.0f + sycl::native::exp(-x));
}

std::atomic<int> g_errors{0};
void check(const char* what) {
    /* DPCT1010: SYCL uses exceptions to report errors and does not use the error codes. The cudaGetLastError function call was replaced with 0. You need to rewrite this code. */
    const dpct::err0 e = 0;
    /* DPCT1000: Error handling if-stmt was detected but could not be rewritten. */
    if (e != 0) {
        /* DPCT1009: SYCL reports errors using exceptions and does not use error codes. Please replace the "get_error_string_dummy(...)" with a real error-handling function. */
        std::fprintf(stderr, "glm_batch %s: %s\n", what,
                     maya::gpuport::error_name(e));
        /* DPCT1001: The statement could not be removed. */
        g_errors.fetch_add(1, std::memory_order_relaxed);
    }
}
// a shape a kernel cannot take: refused before the launch and counted like a failed launch (B2.2)
void refused(const char* what, int n) {
    std::fprintf(stderr, "glm_batch %s: shape %d unsupported (refused)\n", what, n);
    g_errors.fetch_add(1, std::memory_order_relaxed);
}
unsigned nblk(int64_t n, int b = 256) { return (unsigned) ((n + b - 1) / b); }

// ---------------------------------------------------------------- conversions
__dpct_inline__ void bf16_to_f32_kernel(const uint16_t *__restrict__ src,
                                        float *__restrict__ dst, int64_t n) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    const int64_t i =
        (int64_t)item_ct1.get_group(2) * item_ct1.get_local_range(2) +
        item_ct1.get_local_id(2);
    if (i < n) dst[i] = sycl::bit_cast<float>((uint32_t)src[i] << 16);
}
__dpct_inline__ void f32_to_f16_kernel(const float *__restrict__ src,
                                       sycl::half *__restrict__ dst,
                                       int64_t n) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    const int64_t i =
        (int64_t)item_ct1.get_group(2) * item_ct1.get_local_range(2) +
        item_ct1.get_local_id(2);
    if (i < n) dst[i] =
        sycl::vec<float, 1>(src[i])
            .convert<sycl::half, sycl::rounding_mode::automatic>()[0];
}
__dpct_inline__ void bf16_to_f16_kernel(const uint16_t *__restrict__ src,
                                        sycl::half *__restrict__ dst,
                                        int64_t n) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    const int64_t i =
        (int64_t)item_ct1.get_group(2) * item_ct1.get_local_range(2) +
        item_ct1.get_local_id(2);
    if (i < n) dst[i] =
        sycl::vec<float, 1>(sycl::bit_cast<float>((uint32_t)src[i] << 16))
            .convert<sycl::half, sycl::rounding_mode::automatic>()[0];
}
__dpct_inline__ void embed_rows_kernel(const float *__restrict__ emb,
                                       float *__restrict__ R, int T, int E) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    const int64_t i =
        (int64_t)item_ct1.get_group(2) * item_ct1.get_local_range(2) +
        item_ct1.get_local_id(2);
    if (i >= (int64_t) T * 4 * E) return;
    const int64_t t = i / (4 * (int64_t) E);
    const int e = (int) (i % E);
    R[i] = emb[t * E + e];
}

// ---------------------------------------------------------------- mHC
__dpct_inline__ void hc_update_kernel(const float *__restrict__ block_out,
                                      float *__restrict__ R,
                                      const float *__restrict__ post,
                                      const float *__restrict__ comb,
                                      float *__restrict__ ss, int E) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    const int t = item_ct1.get_group(2);
    float* Rt = R + (size_t) t * 4 * E;
    auto &sred =
        *sycl::ext::oneapi::group_local_memory_for_overwrite<float[32]>(
            sycl::ext::oneapi::this_work_item::get_work_group<3>());
    auto &sp = *sycl::ext::oneapi::group_local_memory_for_overwrite<float[4]>(
        sycl::ext::oneapi::this_work_item::get_work_group<3>());
    auto &sc = *sycl::ext::oneapi::group_local_memory_for_overwrite<float[16]>(
        sycl::ext::oneapi::this_work_item::get_work_group<3>());
    if (block_out != nullptr) {
        if (item_ct1.get_local_id(2) < 4) sp[item_ct1.get_local_id(2)] =
            post[t * 4 + item_ct1.get_local_id(2)];
        if (item_ct1.get_local_id(2) < 16) sc[item_ct1.get_local_id(2)] =
            comb[t * 16 + item_ct1.get_local_id(2)];
    }
    /* DPCT1065: Consider replacing sycl::nd_item::barrier() with sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better performance if there is no access to global memory. */
    item_ct1.barrier();
    float acc = 0.0f;
    for (int e = item_ct1.get_local_id(2); e < E;
         e += item_ct1.get_local_range(2)) {
        float r[4] = {Rt[e], Rt[E + e], Rt[2 * E + e], Rt[3 * E + e]};
        if (block_out != nullptr) {
            const float b = block_out[(size_t) t * E + e];
            float n[4];
#pragma unroll
            for (int d = 0; d < 4; ++d) {
                float v = b * sp[d];
#pragma unroll
                for (int s = 0; s < 4; ++s) v += sc[d * 4 + s] * r[s];
                n[d] = v;
            }
#pragma unroll
            for (int d = 0; d < 4; ++d) {
                r[d] = n[d];
                Rt[d * E + e] = n[d];
            }
        }
        acc += r[0] * r[0] + r[1] * r[1] + r[2] * r[2] + r[3] * r[3];
    }
    if (ss == nullptr) return;
    acc = block_sum(acc, sred);
    if (item_ct1.get_local_id(2) == 0) ss[t] = acc;
}

/* DPCT1110: The total declared local variable size in device function hc_finish_kernel exceeds 128 bytes and may cause high register pressure. Consult with your hardware vendor to find the total register size available and adjust the code, or use smaller sub-group size to avoid high register pressure. */
__dpct_inline__ void hc_finish_kernel(const HcFinishArgs a) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    const int hc = 4;
    const int t = item_ct1.get_group(2), tid = item_ct1.get_local_id(2),
              lane = tid & 31, warp = tid >> 5;
    const int E = a.n_embd, hc_dim = hc * E;
    auto &smix =
        *sycl::ext::oneapi::group_local_memory_for_overwrite<float[25]>(
            sycl::ext::oneapi::this_work_item::get_work_group<3>());
    auto &s_pre =
        *sycl::ext::oneapi::group_local_memory_for_overwrite<float[4]>(
            sycl::ext::oneapi::this_work_item::get_work_group<3>());
    auto &sred =
        *sycl::ext::oneapi::group_local_memory_for_overwrite<float[32]>(
            sycl::ext::oneapi::this_work_item::get_work_group<3>());
    if (tid < 24) smix[tid] = a.mix[(size_t) t * 24 + tid];
    if (tid == 24) smix[24] = a.ss[t];
    /* DPCT1065: Consider replacing sycl::nd_item::barrier() with sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better performance if there is no access to global memory. */
    item_ct1.barrier();
    const float inv = sycl::rsqrt(smix[24] / (float)hc_dim + a.norm_eps);
    if (warp == 0) {
        if (lane < hc) {
            const float pre_v = dsigmoid(smix[lane] * inv * a.w_scale[0] + a.w_base[lane]) + a.hc_eps;
            s_pre[lane] = pre_v;
            a.pre[t * 4 + lane] = pre_v;
            a.post[t * 4 + lane] = 2.0f * dsigmoid(smix[hc + lane] * inv * a.w_scale[1] + a.w_base[hc + lane]);
        }
        const int l = lane & 15, d = l >> 2, s = l & 3;
        float c = smix[2 * hc + d + hc * s] * inv * a.w_scale[2] + a.w_base[2 * hc + d + hc * s];
        /* DPCT1108: '__shfl_xor_sync' was migrated with the experimental feature masked sub_group function which may not be supported by all compilers or runtimes. You may need to adjust the code. */
        float mx = sycl::fmax(
            c, dpct::experimental::permute_sub_group_by_xor(
                   0xffffffffu,
                   sycl::ext::oneapi::this_work_item::get_sub_group(), c, 4));
        /* DPCT1108: '__shfl_xor_sync' was migrated with the experimental feature masked sub_group function which may not be supported by all compilers or runtimes. You may need to adjust the code. */
        mx = sycl::fmax(
            mx, dpct::experimental::permute_sub_group_by_xor(
                    0xffffffffu,
                    sycl::ext::oneapi::this_work_item::get_sub_group(), mx, 8));
        const float ex = sycl::native::exp(c - mx);
        /* DPCT1108: '__shfl_xor_sync' was migrated with the experimental feature masked sub_group function which may not be supported by all compilers or runtimes. You may need to adjust the code. */
        float den =
            ex + dpct::experimental::permute_sub_group_by_xor(
                     0xffffffffu,
                     sycl::ext::oneapi::this_work_item::get_sub_group(), ex, 4);
        /* DPCT1108: '__shfl_xor_sync' was migrated with the experimental feature masked sub_group function which may not be supported by all compilers or runtimes. You may need to adjust the code. */
        den += dpct::experimental::permute_sub_group_by_xor(
            0xffffffffu, sycl::ext::oneapi::this_work_item::get_sub_group(),
            den, 8);
        c = ex / den + a.hc_eps;
        {
            /* DPCT1108: '__shfl_xor_sync' was migrated with the experimental feature masked sub_group function which may not be supported by all compilers or runtimes. You may need to adjust the code. */
            float sm =
                c + dpct::experimental::permute_sub_group_by_xor(
                        0xffffffffu,
                        sycl::ext::oneapi::this_work_item::get_sub_group(), c,
                        1);
            /* DPCT1108: '__shfl_xor_sync' was migrated with the experimental feature masked sub_group function which may not be supported by all compilers or runtimes. You may need to adjust the code. */
            sm += dpct::experimental::permute_sub_group_by_xor(
                0xffffffffu, sycl::ext::oneapi::this_work_item::get_sub_group(),
                sm, 2);
            c = c / (a.hc_eps + sm);
        }
        for (int it = 1; it < a.iters; ++it) {
            /* DPCT1108: '__shfl_xor_sync' was migrated with the experimental feature masked sub_group function which may not be supported by all compilers or runtimes. You may need to adjust the code. */
            float sm =
                c + dpct::experimental::permute_sub_group_by_xor(
                        0xffffffffu,
                        sycl::ext::oneapi::this_work_item::get_sub_group(), c,
                        4);
            /* DPCT1108: '__shfl_xor_sync' was migrated with the experimental feature masked sub_group function which may not be supported by all compilers or runtimes. You may need to adjust the code. */
            sm += dpct::experimental::permute_sub_group_by_xor(
                0xffffffffu, sycl::ext::oneapi::this_work_item::get_sub_group(),
                sm, 8);
            c = c / (a.hc_eps + sm);
            /* DPCT1108: '__shfl_xor_sync' was migrated with the experimental feature masked sub_group function which may not be supported by all compilers or runtimes. You may need to adjust the code. */
            sm = c + dpct::experimental::permute_sub_group_by_xor(
                         0xffffffffu,
                         sycl::ext::oneapi::this_work_item::get_sub_group(), c,
                         1);
            /* DPCT1108: '__shfl_xor_sync' was migrated with the experimental feature masked sub_group function which may not be supported by all compilers or runtimes. You may need to adjust the code. */
            sm += dpct::experimental::permute_sub_group_by_xor(
                0xffffffffu, sycl::ext::oneapi::this_work_item::get_sub_group(),
                sm, 2);
            c = c / (a.hc_eps + sm);
        }
        if (lane < 16) a.comb[t * 16 + d * hc + s] = c;
    }
    /* DPCT1065: Consider replacing sycl::nd_item::barrier() with sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better performance if there is no access to global memory. */
    item_ct1.barrier();
    const float* Rt = a.R + (size_t) t * hc * E;
    float mixed[16];   // E <= 16 * blockDim.x
    float ss2 = 0.0f;
    const int per = E / (int)item_ct1.get_local_range(2);
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        if (i >= per) break;
        const int e = tid + i * (int)item_ct1.get_local_range(2);
        float acc = 0.0f;
#pragma unroll
        for (int s = 0; s < hc; ++s) acc += s_pre[s] * Rt[s * E + e];
        mixed[i] = acc;
        ss2 += acc * acc;
    }
    ss2 = block_sum(ss2, sred);
    const float inv2 = sycl::rsqrt(ss2 / (float)E + a.norm_eps);
    sycl::half *x16 = (sycl::half *)a.x16;
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        if (i >= per) break;
        const int e = tid + i * (int)item_ct1.get_local_range(2);
        const float xv = mixed[i] * inv2 * a.norm_w[e];
        a.x[(size_t) t * E + e] = xv;
        x16[(size_t)t * E + e] =
            sycl::vec<float, 1>(xv)
                .convert<sycl::half, sycl::rounding_mode::automatic>()[0];
    }
}

// ---------------------------------------------------------------- KDA
struct Ptr3 {
    const float* p[3];
};
struct WPtr3 {
    float* p[3];
};

// one thread a channel and a run of kConvRun tokens, the window sliding in registers: each input is read once (one
// thread an output read it dconv times and split a 64-bit index twice - 6.6 ms for a 4096-token sub-batch of a
// 3090, ~7x its traffic; now ~1 ms).  The same taps in the same order: bitwise the same outputs.
constexpr int kConvRun = 16;
template <int HIST>
/* DPCT1110: The total declared local variable size in device function kda_conv_kernel exceeds 128 bytes and may cause high register pressure. Consult with your hardware vendor to find the total register size available and adjust the code, or use smaller sub-group size to avoid high register pressure. */
__dpct_inline__ void kda_conv_kernel(Ptr3 proj, Ptr3 w,
                                     const float *__restrict__ conv_state,
                                     WPtr3 out, int T, int DI) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    const int c = item_ct1.get_group(2) * item_ct1.get_local_range(2) +
                  item_ct1.get_local_id(2);
    if (c >= DI) return;
    const int role = item_ct1.get_group(0),
              t0 = item_ct1.get_group(1) * kConvRun,
              t1 = sycl::min(T, t0 + kConvRun);
    const float* in = proj.p[role];
    const float* st = conv_state + (size_t) role * DI * HIST + (size_t) HIST * c;
    const float* wc = w.p[role] + (size_t) (HIST + 1) * c;
    float wr[HIST + 1], win[HIST > 0 ? HIST : 1];
#pragma unroll
    for (int j = 0; j <= HIST; ++j) wr[j] = wc[j];
#pragma unroll
    for (int j = 0; j < HIST; ++j) {
        const int tt = t0 - HIST + j;
        win[j] = tt >= 0 ? in[(size_t) tt * DI + c] : st[HIST + tt];
    }
    float* o = out.p[role];
    for (int t = t0; t < t1; ++t) {
        const float cur = in[(size_t) t * DI + c];
        float acc = 0.0f;
#pragma unroll
        for (int tap = 0; tap < HIST; ++tap) acc += wr[tap] * win[tap];
        acc += wr[HIST] * cur;
        o[(size_t)t * DI + c] = acc / (1.0f + sycl::native::exp(-acc));
#pragma unroll
        for (int j = 0; j + 1 < HIST; ++j) win[j] = win[j + 1];
        if (HIST > 0) win[HIST > 0 ? HIST - 1 : 0] = cur;
    }
}

__dpct_inline__ void kda_conv_state_kernel(Ptr3 proj,
                                           float *__restrict__ conv_state,
                                           int T, int DI, int dconv) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    const int i = item_ct1.get_group(2) * item_ct1.get_local_range(2) +
                  item_ct1.get_local_id(2);
    if (i >= 3 * DI) return;
    const int role = i / DI, c = i - role * DI;
    const int hist = dconv - 1;
    float* st = conv_state + (size_t) role * DI * hist + (size_t) hist * c;
    float old[8];
#pragma unroll
    for (int j = 0; j < hist && j < 8; ++j) old[j] = st[j];
    for (int j = 0; j < hist && j < 8; ++j) {
        const int tt = T - hist + j;
        st[j] = tt >= 0 ? proj.p[role][(size_t) tt * DI + c] : old[hist + tt];
    }
}

/* DPCT1110: The total declared local variable size in device function kda_rec_kernel exceeds 128 bytes and may cause high register pressure. Consult with your hardware vendor to find the total register size available and adjust the code, or use smaller sub-group size to avoid high register pressure. */
__dpct_inline__ void kda_rec_kernel(
    const float *__restrict__ q, const float *__restrict__ k,
    const float *__restrict__ v, const float *__restrict__ g1_raw,
    const float *__restrict__ dt_bias, const float *__restrict__ ssm_a,
    float lb, const float *__restrict__ beta_raw, float *__restrict__ state,
    const float *__restrict__ g2_raw, const float *__restrict__ norm_w,
    float eps, int n_head, int T, sycl::half *__restrict__ out) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    constexpr int HD = 128;
    const int h = item_ct1.get_group(2), t = item_ct1.get_local_id(2),
              j = t & (HD - 1), half = t >> 7;
    const int DI = n_head * HD;
    auto &sq = *sycl::ext::oneapi::group_local_memory_for_overwrite<float[HD]>(
        sycl::ext::oneapi::this_work_item::get_work_group<3>());
    auto &sk = *sycl::ext::oneapi::group_local_memory_for_overwrite<float[HD]>(
        sycl::ext::oneapi::this_work_item::get_work_group<3>());
    auto &sdec =
        *sycl::ext::oneapi::group_local_memory_for_overwrite<float[HD]>(
            sycl::ext::oneapi::this_work_item::get_work_group<3>());
    auto &sdel =
        *sycl::ext::oneapi::group_local_memory_for_overwrite<float[HD]>(
            sycl::ext::oneapi::this_work_item::get_work_group<3>());
    auto &sacc =
        *sycl::ext::oneapi::group_local_memory_for_overwrite<float[2][HD]>(
            sycl::ext::oneapi::this_work_item::get_work_group<3>());
    auto &sred =
        *sycl::ext::oneapi::group_local_memory_for_overwrite<float[32]>(
            sycl::ext::oneapi::this_work_item::get_work_group<3>());
    float* Sh = state + (size_t) h * HD * HD;
    float reg[64];
#pragma unroll
    for (int ii = 0; ii < 64; ++ii) reg[ii] = Sh[(half * 64 + ii) * HD + j];
    const float a_h = ssm_a[h];
    const float nw = norm_w[j];
    const float dtb = t < HD ? dt_bias[h * HD + t] : 0.0f;
    for (int tok = 0; tok < T; ++tok) {
        const size_t base = (size_t) tok * DI + (size_t) h * HD;
        float qv = 0.0f, kv = 0.0f, gr = 0.0f;
        if (t < HD) {
            qv = q[base + t];
            kv = k[base + t];
            gr = g1_raw[base + t];
        }
        const float b =
            1.0f /
            (1.0f + sycl::native::exp(-beta_raw[(size_t)tok * n_head + h]));
        const float vj = half == 0 ? v[base + j] : 0.0f;
        const float g2 = half == 0 ? g2_raw[base + j] : 0.0f;
        const float ssq = block_sum(qv * qv, sred);
        const float ssk = block_sum(kv * kv, sred);
        if (t < HD) {
            sq[t] = qv * sycl::rsqrt(ssq + 1e-6f);
            sk[t] = kv * sycl::rsqrt(ssk + 1e-6f);
            sdec[t] = sycl::native::exp(lb * dsigmoid(-(gr + dtb) * a_h));
        }
        /* DPCT1118: SYCL group functions and algorithms must be encountered in converged control flow. You may need to adjust the code. */
        /* DPCT1065: Consider replacing sycl::nd_item::barrier() with sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better performance if there is no access to global memory. */
        item_ct1.barrier();
        float A = 0.0f;
#pragma unroll
        for (int ii = 0; ii < 64; ++ii) {
            const int i = half * 64 + ii;
            const float s = reg[ii] * sdec[i];
            reg[ii] = s;
            A += s * sk[i];
        }
        sacc[half][j] = A;
        /* DPCT1118: SYCL group functions and algorithms must be encountered in converged control flow. You may need to adjust the code. */
        /* DPCT1065: Consider replacing sycl::nd_item::barrier() with sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better performance if there is no access to global memory. */
        item_ct1.barrier();
        if (half == 0) sdel[j] = b * (vj - (sacc[0][j] + sacc[1][j]));
        /* DPCT1118: SYCL group functions and algorithms must be encountered in converged control flow. You may need to adjust the code. */
        /* DPCT1065: Consider replacing sycl::nd_item::barrier() with sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better performance if there is no access to global memory. */
        item_ct1.barrier();
        const float dl = sdel[j];
        float O = 0.0f;
#pragma unroll
        for (int ii = 0; ii < 64; ++ii) {
            const int i = half * 64 + ii;
            const float s2 = reg[ii] + sk[i] * dl;
            reg[ii] = s2;
            O += s2 * sq[i];
        }
        /* DPCT1118: SYCL group functions and algorithms must be encountered in converged control flow. You may need to adjust the code. */
        /* DPCT1065: Consider replacing sycl::nd_item::barrier() with sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better performance if there is no access to global memory. */
        item_ct1.barrier();
        sacc[half][j] = O;
        /* DPCT1118: SYCL group functions and algorithms must be encountered in converged control flow. You may need to adjust the code. */
        /* DPCT1065: Consider replacing sycl::nd_item::barrier() with sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better performance if there is no access to global memory. */
        item_ct1.barrier();
        const float o = (sacc[0][j] + sacc[1][j]) * sycl::rsqrt((float)HD);
        float ss = half == 0 ? o * o : 0.0f;
        ss = block_sum(ss, sred);
        const float inv = sycl::rsqrt(ss / (float)HD + eps);
        if (half == 0) out[base + j] =
            sycl::vec<float, 1>(o * inv * nw * dsigmoid(g2))
                .convert<sycl::half, sycl::rounding_mode::automatic>()[0];
    }
#pragma unroll
    for (int ii = 0; ii < 64; ++ii) Sh[(half * 64 + ii) * HD + j] = reg[ii];
}

// ---- kda_rec in three parts (kda_rec_split): the prologue and the output gate as parallel kernels, the
//      recurrence with KJ value columns a block - each head over 128 / KJ blocks, 3 barriers a token, the next
//      token's key-dim values loaded while this one computes
#if defined(MAYA_USE_HIP)
// HIP-only 1-wave-per-head float4 vectorized KDA prep/out (4 heads/block, zero __syncthreads(), pure warp_sum).
__global__ void __launch_bounds__(128)
kda_prep_hip_kernel(float* __restrict__ q, float* __restrict__ k, float* __restrict__ g1,
                    const float* __restrict__ dt_bias, const float* __restrict__ ssm_a,
                    float lb, int n_head, int T) {
    const int tid = (int) threadIdx.x;
    const int lane = tid & 31, warp = tid >> 5;
    const int th = (int) blockIdx.x * 4 + warp;
    if (th >= T * n_head) return;
    const int h = th % n_head;
    const size_t base4 = (size_t) th * 32 + lane;
    float4* q4 = (float4*) q;
    float4* k4 = (float4*) k;
    float4* g4 = (float4*) g1;
    const float4* db4 = (const float4*) (dt_bias + (size_t) h * 128);
    const float4 qv = q4[base4];
    const float4 kv = k4[base4];
    const float4 gv = g4[base4];
    const float4 db = db4[lane];
    float ssq = qv.x * qv.x + qv.y * qv.y + qv.z * qv.z + qv.w * qv.w;
    float ssk = kv.x * kv.x + kv.y * kv.y + kv.z * kv.z + kv.w * kv.w;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        ssq += __shfl_xor_sync(0xffffffffu, ssq, o);
        ssk += __shfl_xor_sync(0xffffffffu, ssk, o);
    }
    const float rq = rsqrtf(ssq + 1e-6f);
    const float rk = rsqrtf(ssk + 1e-6f);
    const float neg_a = -ssm_a[h];
    q4[base4] = make_float4(qv.x * rq, qv.y * rq, qv.z * rq, qv.w * rq);
    k4[base4] = make_float4(kv.x * rk, kv.y * rk, kv.z * rk, kv.w * rk);
    g4[base4] = make_float4(
        __expf(lb * dsigmoid((gv.x + db.x) * neg_a)),
        __expf(lb * dsigmoid((gv.y + db.y) * neg_a)),
        __expf(lb * dsigmoid((gv.z + db.z) * neg_a)),
        __expf(lb * dsigmoid((gv.w + db.w) * neg_a)));
}

__global__ void __launch_bounds__(128)
kda_out_hip_kernel(const float* __restrict__ o_raw, const float* __restrict__ g2_raw,
                   const float* __restrict__ norm_w, float eps, int n_head, int T,
                   __half* __restrict__ out) {
    const int tid = (int) threadIdx.x;
    const int lane = tid & 31, warp = tid >> 5;
    const int th = (int) blockIdx.x * 4 + warp;
    if (th >= T * n_head) return;
    const size_t base4 = (size_t) th * 32 + lane;
    const float4 ov = ((const float4*) o_raw)[base4];
    const float4 gv = ((const float4*) g2_raw)[base4];
    const float4 nw = ((const float4*) norm_w)[lane];
    const float sc = rsqrtf(128.0f);
    const float o0 = ov.x * sc, o1 = ov.y * sc, o2 = ov.z * sc, o3 = ov.w * sc;
    float ss = o0 * o0 + o1 * o1 + o2 * o2 + o3 * o3;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
    const float inv = rsqrtf(ss / 128.0f + eps);
    const __half2 h01 = __floats2half2_rn(o0 * inv * nw.x * dsigmoid(gv.x), o1 * inv * nw.y * dsigmoid(gv.y));
    const __half2 h23 = __floats2half2_rn(o2 * inv * nw.z * dsigmoid(gv.z), o3 * inv * nw.w * dsigmoid(gv.w));
    uint2 u;
    __builtin_memcpy(&u.x, &h01, 4);
    __builtin_memcpy(&u.y, &h23, 4);
    ((uint2*) out)[base4] = u;
}
#endif

__dpct_inline__ void
kda_prep_kernel(float *__restrict__ q, float *__restrict__ k,
                float *__restrict__ g1, const float *__restrict__ dt_bias,
                const float *__restrict__ ssm_a, float lb, int n_head) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
auto &sred = *sycl::ext::oneapi::group_local_memory_for_overwrite<float[32]>(
    sycl::ext::oneapi::this_work_item::get_work_group<3>());
    const int h = item_ct1.get_group(1), i = item_ct1.get_local_id(2);
    const size_t base = ((size_t)item_ct1.get_group(2) * n_head + h) * 128 + i;
    const float qv = q[base], kv = k[base];
    const float ssq = block_sum(qv * qv, sred);
    const float ssk = block_sum(kv * kv, sred);
    q[base] = qv * sycl::rsqrt(ssq + 1e-6f);
    k[base] = kv * sycl::rsqrt(ssk + 1e-6f);
    g1[base] = sycl::native::exp(
        lb * dsigmoid(-(g1[base] + dt_bias[h * 128 + i]) * ssm_a[h]));
}

template <int KJ>
/* DPCT1110: The total declared local variable size in device function kda_rec_split_kernel exceeds 128 bytes and may cause high register pressure. Consult with your hardware vendor to find the total register size available and adjust the code, or use smaller sub-group size to avoid high register pressure. */
__dpct_inline__ void
kda_rec_split_kernel(const float *__restrict__ qn, const float *__restrict__ kn,
                     float *v, const float *__restrict__ dec,
                     const float *__restrict__ beta_raw,
                     float *__restrict__ state, int n_head, int T) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    constexpr int
        HD = 128,
        NG = 256 / KJ,
        IPT = HD / NG; // NG groups of IPT key dims, a thread a column of each
    const int h = item_ct1.get_group(2), t = item_ct1.get_local_id(2),
              jj = t % KJ, gi = t / KJ;
    const int j = item_ct1.get_group(1) * KJ + jj;
    const int DI = n_head * HD;
    auto &sq = *sycl::ext::oneapi::group_local_memory_for_overwrite<float[HD]>(
        sycl::ext::oneapi::this_work_item::get_work_group<3>());
    auto &sk = *sycl::ext::oneapi::group_local_memory_for_overwrite<float[HD]>(
        sycl::ext::oneapi::this_work_item::get_work_group<3>());
    auto &sd = *sycl::ext::oneapi::group_local_memory_for_overwrite<float[HD]>(
        sycl::ext::oneapi::this_work_item::get_work_group<3>());
    auto &sA =
        *sycl::ext::oneapi::group_local_memory_for_overwrite<float[NG][KJ]>(
            sycl::ext::oneapi::this_work_item::get_work_group<3>());
    auto &sO =
        *sycl::ext::oneapi::group_local_memory_for_overwrite<float[NG][KJ]>(
            sycl::ext::oneapi::this_work_item::get_work_group<3>());
    float* Sh = state + (size_t) h * HD * HD;
    float reg[IPT];
#pragma unroll
    for (int ii = 0; ii < IPT; ++ii) reg[ii] = Sh[(gi * IPT + ii) * HD + j];
    float pq = 0.0f, pk = 0.0f, pd = 0.0f;
    if (t < HD && T > 0) {
        pq = qn[(size_t) h * HD + t];
        pk = kn[(size_t) h * HD + t];
        pd = dec[(size_t) h * HD + t];
    }
    for (int tok = 0; tok < T; ++tok) {
        const size_t base = (size_t) tok * DI + (size_t) h * HD;
        // (every read of sq/sk/sd for the token before ended before its third barrier)
        if (t < HD) {
            sq[t] = pq;
            sk[t] = pk;
            sd[t] = pd;
            if (tok + 1 < T) {
                pq = qn[base + DI + t];
                pk = kn[base + DI + t];
                pd = dec[base + DI + t];
            }
        }
        const float vj = v[base + j];
        const float b =
            1.0f /
            (1.0f + sycl::native::exp(-beta_raw[(size_t)tok * n_head + h]));
        /* DPCT1118: SYCL group functions and algorithms must be encountered in converged control flow. You may need to adjust the code. */
        /* DPCT1065: Consider replacing sycl::nd_item::barrier() with sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better performance if there is no access to global memory. */
        item_ct1.barrier();
        float A = 0.0f;
#pragma unroll
        for (int ii = 0; ii < IPT; ++ii) {
            const int i = gi * IPT + ii;
            const float s = reg[ii] * sd[i];
            reg[ii] = s;
            A += s * sk[i];
        }
        sA[gi][jj] = A;
        /* DPCT1118: SYCL group functions and algorithms must be encountered in converged control flow. You may need to adjust the code. */
        /* DPCT1065: Consider replacing sycl::nd_item::barrier() with sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better performance if there is no access to global memory. */
        item_ct1.barrier();
        float At = 0.0f;
#pragma unroll
        for (int g = 0; g < NG; ++g) At += sA[g][jj];
        const float dl = b * (vj - At);
        float O = 0.0f;
#pragma unroll
        for (int ii = 0; ii < IPT; ++ii) {
            const int i = gi * IPT + ii;
            const float s2 = reg[ii] + sk[i] * dl;
            reg[ii] = s2;
            O += s2 * sq[i];
        }
        sO[gi][jj] = O;
        /* DPCT1118: SYCL group functions and algorithms must be encountered in converged control flow. You may need to adjust the code. */
        /* DPCT1065: Consider replacing sycl::nd_item::barrier() with sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better performance if there is no access to global memory. */
        item_ct1.barrier();
        if (gi == 0) {   // the raw output over v: only this column's threads read v[base + j], before the barriers
            float Ot = 0.0f;
#pragma unroll
            for (int g = 0; g < NG; ++g) Ot += sO[g][jj];
            v[base + j] = Ot;
        }
    }
#pragma unroll
    for (int ii = 0; ii < IPT; ++ii) Sh[(gi * IPT + ii) * HD + j] = reg[ii];
}

__dpct_inline__ void kda_out_kernel(const float *__restrict__ o_raw,
                                    const float *__restrict__ g2_raw,
                                    const float *__restrict__ norm_w, float eps,
                                    int n_head, sycl::half *__restrict__ out) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
auto &sred = *sycl::ext::oneapi::group_local_memory_for_overwrite<float[32]>(
    sycl::ext::oneapi::this_work_item::get_work_group<3>());
    const int j = item_ct1.get_local_id(2);
    const size_t base =
        ((size_t)item_ct1.get_group(2) * n_head + item_ct1.get_group(1)) * 128 +
        j;
    const float o = o_raw[base] * sycl::rsqrt(128.0f);
    const float ss = block_sum(o * o, sred);
    const float inv = sycl::rsqrt(ss / 128.0f + eps);
    out[base] =
        sycl::vec<float, 1>(o * inv * norm_w[j] * dsigmoid(g2_raw[base]))
            .convert<sycl::half, sycl::rounding_mode::automatic>()[0];
}

// ---------------------------------------------------------------- DSA
// value c of a latent row y into row `row` of a cache (FP16 rows, or INT8 records written by whole warps)
__dpct_inline__ void lat_put(uint16_t *lat, int row, float y, bool q8,
                             int kv_lora, int c) {
    if (q8) {
        uint8_t* rec = (uint8_t*) lat8_rec(lat, kv_lora, row);
        float amax = sycl::fabs(y);
        /* DPCT1108: '__shfl_xor_sync' was migrated with the experimental feature masked sub_group function which may not be supported by all compilers or runtimes. You may need to adjust the code. */
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) amax = sycl::fmax(
            amax,
            dpct::experimental::permute_sub_group_by_xor(
                0xffffffffu, sycl::ext::oneapi::this_work_item::get_sub_group(),
                amax, o));
        const sycl::half d16 =
            sycl::vec<float, 1>(amax / 127.0f)
                .convert<sycl::half, sycl::rounding_mode::automatic>()[0];
        const float d =
            sycl::vec<sycl::half, 1>(d16)
                .convert<float, sycl::rounding_mode::automatic>()[0];
        ((int8_t *)rec)[c] =
            (int8_t)(d > 0.0f
                         ? sycl::max(
                               -127,
                               sycl::min(
                                   127,
                                   sycl::vec<float, 1>{(y / d)}
                                       .convert<int,
                                                sycl::rounding_mode::rte>()[0]))
                         : 0);
        if ((c & 31) == 0)((sycl::half *)(rec + kv_lora))[c >> 5] = d16;
    } else {
        lat[(size_t) kv_lora * row + c] = lat_h(y);
    }
}
__dpct_inline__ void dsa_prep_kernel(const DsaPrepArgs a) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
auto &sred = *sycl::ext::oneapi::group_local_memory_for_overwrite<float[32]>(
    sycl::ext::oneapi::this_work_item::get_work_group<3>());
    const int t = item_ct1.get_group(2), role = item_ct1.get_group(1),
              tid = item_ct1.get_local_id(2);
    const int p = a.p0 + t;
    if (role == 0) {
        if (a.qr_raw == nullptr) return;   // the NextN block's cache fill needs no queries
        float vals[4];
        float ss = 0.0f;
        int n = 0;
#pragma unroll
        for (int e = tid; e < a.q_lora && n < 4; e += 512, ++n) {
            vals[n] = a.qr_raw[(size_t) t * a.q_lora + e];
            ss += vals[n] * vals[n];
        }
        ss = block_sum(ss, sred);
        const float inv = sycl::rsqrt(ss / (float)a.q_lora + a.eps);
        n = 0;
        sycl::half *q16 = (sycl::half *)a.qr16;
        for (int e = tid; e < a.q_lora && n < 4; e += 512, ++n) {
            const float y = vals[n] * inv * a.q_a_norm[e];
            a.qr[(size_t) t * a.q_lora + e] = y;
            q16[(size_t)t * a.q_lora + e] =
                sycl::vec<float, 1>(y)
                    .convert<sycl::half, sycl::rounding_mode::automatic>()[0];
        }
        return;
    }
    if (role == 1) {
        const float v = tid < a.kv_lora ? a.kv_raw[(size_t) t * a.kv_lora + tid] : 0.0f;
        const float ss = block_sum(v * v, sred);
        const float inv = sycl::rsqrt(ss / (float)a.kv_lora + a.eps);
        if (tid < a.kv_lora) {   // (kv_lora % 32 == 0: whole warps)
            const float y = v * inv * a.kv_norm[tid];
            if (a.lat != nullptr) lat_put(a.lat, p, y, a.lat_q8, a.kv_lora, tid);
            if (a.lat_host != nullptr) {   // KV streaming: the host copy, and the block's VRAM slot when it is resident
                lat_put(a.lat_host, p, y, a.lat_q8, a.kv_lora, tid);
                const int sl = a.lat_table[p / a.lat_page];
                if (sl >= 0) lat_put(a.lat_slots, sl * a.lat_page + p % a.lat_page, y, a.lat_q8, a.kv_lora, tid);
            }
        }
        return;
    }
    const int K = a.idx_key;
    const float v = tid < K ? a.ik_raw[(size_t) t * K + tid] : 0.0f;
    const float s1 = block_sum(v, sred);
    const float s2 = block_sum(v * v, sred);
    const float mu = s1 / (float) K;
    const float inv = sycl::rsqrt(s2 / (float)K - mu * mu + a.eps);
    if (tid < K) {
        a.ik_cache[(size_t) K * (p % a.ring) + tid] = (v - mu) * inv * a.k_norm_w[tid] + a.k_norm_b[tid];
        a.ig_cache[(size_t) K * (p % a.ring) + tid] = a.ig_raw[(size_t) t * K + tid];
    }
}

__dpct_inline__ void dsa_pool_kernel(const float *__restrict__ ik,
                                     const float *__restrict__ ig,
                                     const float *__restrict__ ape,
                                     float *__restrict__ pooled, int K,
                                     int kpool, int pool0, int ring) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    const int pi = pool0 + item_ct1.get_group(2),
              tid = item_ct1.get_local_id(2);
    if (tid >= K) return;
    float lg[16];
    float mx = -INFINITY;
#pragma unroll
    for (int m = 0; m < kpool && m < 16; ++m) {
        lg[m] = ig[(size_t) tid + (size_t) K * ((pi * kpool + m) % ring)] + ape[tid + K * m];
        mx = sycl::fmax(mx, lg[m]);
    }
    float den = 0.0f;
#pragma unroll
    for (int m = 0; m < kpool && m < 16; ++m) {
        lg[m] = sycl::native::exp(lg[m] - mx);
        den += lg[m];
    }
    float acc = 0.0f;
#pragma unroll
    for (int m = 0; m < kpool && m < 16; ++m) acc +=
        (lg[m] / den) * ik[(size_t)tid + (size_t)K * ((pi * kpool + m) % ring)];
    pooled[(size_t) tid + (size_t) K * pi] = acc;
}

constexpr int SCORE_POOLS = 64;   // pools per block (8 warps x 8)
__dpct_inline__ void dsa_score_kernel(const float *__restrict__ iq,
                                      const float *__restrict__ pooled,
                                      const float *__restrict__ iw, int key_dim,
                                      int idx_heads, int p0, int kpool,
                                      float *__restrict__ score, int score_ld,
                                      uint8_t *dpct_local) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    auto s_iq =
        (float *)dpct_local; // idx_heads * key_dim, then idx_heads weights
    const int t = item_ct1.get_group(1);
    const int n_vis = (p0 + t + 1) / kpool;
    const int pbeg = item_ct1.get_group(2) * SCORE_POOLS;
    if (pbeg >= n_vis) return;
    float* s_iw = s_iq + idx_heads * key_dim;
#pragma unroll
    for (int i = item_ct1.get_local_id(2); i < idx_heads * key_dim;
         i += item_ct1.get_local_range(2))
        s_iq[i] = iq[(size_t)t * idx_heads * key_dim + i];
#pragma unroll
    for (int i = item_ct1.get_local_id(2); i < idx_heads;
         i += item_ct1.get_local_range(2))
        s_iw[i] = iw[(size_t)t * idx_heads + i];
    item_ct1.barrier(sycl::access::fence_space::local_space);
    const int lane = item_ct1.get_local_id(2) & 31,
              warp = item_ct1.get_local_id(2) >> 5;
    const int pend = sycl::min(n_vis, pbeg + SCORE_POOLS);
    for (int p = pbeg + warp; p < pend; p += 8) {
        const float* pk = pooled + (size_t) key_dim * p;
        float acc = 0.0f;
        for (int h = 0; h < idx_heads; ++h) {
            float dot = 0.0f;
#pragma unroll
            for (int e = lane; e < key_dim; e += 32) dot +=
                s_iq[h * key_dim + e] * pk[e];
            dot = warp_sum(dot);
            acc += sycl::fmax(dot, 0.0f) * s_iw[h];
        }
        if (lane == 0) score[(size_t) t * score_ld + p] = acc;
    }
}

// The same scores as a register-tiled FP32 GEMM (idx_heads 32, key_dim 128): a block takes 4 tokens' 128 (token, head)
// query rows against 64 pools, k in chunks of 32 through shared memory, 8 x 4 accumulators a thread; the epilogue sums
// relu(dot) * w over each token's 32 heads.  FP32 throughout - only the summation order differs from dsa_score_kernel
// (which split each 128-long dot across a warp and shuffled it down once a head and pool: ~0.9 TFLOPS on a 3090,
// 111 ms for 4096 tokens at position 10240; this one ~15x faster).
constexpr int TS_T = 4, TS_P = 64, TS_K = 32;
/* DPCT1110: The total declared local variable size in device function dsa_score_tiled_kernel exceeds 128 bytes and may cause high register pressure. Consult with your hardware vendor to find the total register size available and adjust the code, or use smaller sub-group size to avoid high register pressure. */
__dpct_inline__ void
dsa_score_tiled_kernel(const float *__restrict__ iq,
                       const float *__restrict__ pooled,
                       const float *__restrict__ iw, int p0, int kpool, int T,
                       int max_vis, float *__restrict__ score, int score_ld) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    constexpr int H = 32, K = 128, R = TS_T * H; // 128 query rows
    auto &As = *sycl::ext::oneapi::group_local_memory_for_overwrite<
        float[TS_K][R + 4]>(
        sycl::ext::oneapi::this_work_item::get_work_group<3>()); // [k][row]
    auto &Bs = *sycl::ext::oneapi::group_local_memory_for_overwrite<
        float[TS_K][TS_P + 4]>(
        sycl::ext::oneapi::this_work_item::get_work_group<3>()); // [k][pool]
    auto &red = *sycl::ext::oneapi::group_local_memory_for_overwrite<
        float[4][TS_T][TS_P]>(sycl::ext::oneapi::this_work_item::get_work_group<
                              3>()); // the 4 head quarters' partial sums
    const int t0 = item_ct1.get_group(1) * TS_T,
              pbeg = item_ct1.get_group(2) * TS_P;
    const int t_last = sycl::min(T, t0 + TS_T) - 1;
    if (pbeg >= (p0 + t_last + 1) / kpool) return;   // no pool of this tile is visible to any of its tokens
    const int tid = item_ct1.get_local_id(2), ty = tid >> 4,
              tx = tid & 15; // rows ty*8 .. +7, pools tx*4 .. +3
    float acc[8][4];
#pragma unroll
    for (int i = 0; i < 8; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j) acc[i][j] = 0.0f;
    for (int k0 = 0; k0 < K; k0 += TS_K) {
        // A: 128 rows x 32 k = 1024 float4, 4 a thread (row = token-in-tile * 32 + head)
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            const int idx = tid + 256 * q, r = idx >> 3, kk = (idx & 7) * 4;
            const int t = t0 + (r >> 5);
            sycl::float4 v = sycl::float4(0.f, 0.f, 0.f, 0.f);
            if (t < T) v =
                *(const sycl::float4 *)(iq + ((size_t)t * H + (r & 31)) * K +
                                        k0 + kk);
            As[kk + 0][r] = v.x();
            As[kk + 1][r] = v.y();
            As[kk + 2][r] = v.z();
            As[kk + 3][r] = v.w();
        }
        // B: 64 pools x 32 k = 512 float4, 2 a thread
#pragma unroll
        for (int q = 0; q < 2; ++q) {
            const int idx = tid + 256 * q, pp = idx >> 3, kk = (idx & 7) * 4;
            const int p = pbeg + pp;
            sycl::float4 v = sycl::float4(0.f, 0.f, 0.f, 0.f);
            if (p < max_vis) v =
                *(const sycl::float4 *)(pooled + (size_t)p * K + k0 + kk);
            Bs[kk + 0][pp] = v.x();
            Bs[kk + 1][pp] = v.y();
            Bs[kk + 2][pp] = v.z();
            Bs[kk + 3][pp] = v.w();
        }
        /* DPCT1118: SYCL group functions and algorithms must be encountered in converged control flow. You may need to adjust the code. */
        item_ct1.barrier(sycl::access::fence_space::local_space);
#pragma unroll 8
        for (int kk = 0; kk < TS_K; ++kk) {
            const sycl::float4 a0 = *(const sycl::float4 *)&As[kk][ty * 8],
                               a1 = *(const sycl::float4 *)&As[kk][ty * 8 + 4];
            const sycl::float4 b = *(const sycl::float4 *)&Bs[kk][tx * 4];
            const float a[8] = {a0.x(), a0.y(), a0.z(), a0.w(),
                                a1.x(), a1.y(), a1.z(), a1.w()},
                        bb[4] = {b.x(), b.y(), b.z(), b.w()};
#pragma unroll
            for (int i = 0; i < 8; ++i)
#pragma unroll
                for (int j = 0; j < 4; ++j) acc[i][j] =
                    sycl::fma((float)(a[i]), (float)(bb[j]), acc[i][j]);
        }
        /* DPCT1118: SYCL group functions and algorithms must be encountered in converged control flow. You may need to adjust the code. */
        item_ct1.barrier(sycl::access::fence_space::local_space);
    }
    // epilogue: this thread's 8 heads (quarter ty & 3 of token ty >> 2) -> relu * w, summed; then the 4 quarters
    const int tt = ty >> 2, qh = ty & 3, t = t0 + tt;
    float wv[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) wv[i] = t < T ? iw[(size_t) t * H + qh * 8 + i] : 0.0f;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        float sum = 0.0f;
#pragma unroll
        for (int i = 0; i < 8; ++i) sum += sycl::fmax(acc[i][j], 0.0f) * wv[i];
        red[qh][tt][tx * 4 + j] = sum;
    }
    item_ct1.barrier(sycl::access::fence_space::local_space);
    // 256 threads = 4 tokens x 64 pools
    {
        const int ot = tid >> 6, op = tid & 63, tok = t0 + ot, p = pbeg + op;
        if (tok < T && p < (p0 + tok + 1) / kpool)
            score[(size_t) tok * score_ld + p] = red[0][ot][op] + red[1][ot][op] + red[2][ot][op] + red[3][ot][op];
    }
}

__dpct_inline__ void
dsa_select_kernel(const float *__restrict__ score, int score_ld, int p0,
                  int kpool, int top_pools_max, int tail, int n_sel_max,
                  int *__restrict__ cells_all, int *__restrict__ n_sel_out) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    const int t = item_ct1.get_group(2);
    const int pos = p0 + t;
    const int n_vis = (pos + 1) / kpool;
    const int top = sycl::min(top_pools_max, n_vis);
    const int n_sel = kpool * top + (tail ? kpool - 1 : 0);
    int* cells = cells_all + (size_t) t * n_sel_max;
#pragma unroll
    for (int i = item_ct1.get_local_id(2); i < n_sel;
         i += item_ct1.get_local_range(2)) cells[i] = -1;
    if (item_ct1.get_local_id(2) == 0) n_sel_out[t] = n_sel;
    /* DPCT1065: Consider replacing sycl::nd_item::barrier() with sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better performance if there is no access to global memory. */
    item_ct1.barrier();
    if (n_vis <= top_pools_max) {
#pragma unroll
        for (int i = item_ct1.get_local_id(2); i < n_vis * kpool;
             i += item_ct1.get_local_range(2)) cells[i] = i;
    } else {
        // the top pools in rank order, O(n_vis) - src/kernels/cuda/dsa_topk.cuh
        /* DPCT1118: SYCL group functions and algorithms must be encountered in converged control flow. You may need to adjust the code. */
        maya::kernels::dsa::select_top_pools(score + (size_t)t * score_ld,
                                             n_vis, top, kpool, cells);
    }
    /* DPCT1065: Consider replacing sycl::nd_item::barrier() with sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better performance if there is no access to global memory. */
    item_ct1.barrier();
    if (item_ct1.get_local_id(2) == 0 && tail) {
        for (int m = 0; m < kpool - 1; ++m) {
            const int cell = n_vis * kpool + m;
            if (cell <= pos) cells[top * kpool + m] = cell;
        }
    }
}

// MLA attention for a chunk: block = (token, 16 heads).  The token's cells are walked in chunks of 32 latent rows
// (loaded into shared memory once for the 16 heads), with an online softmax per head; thread c owns the context
// columns c and c + 256 of all 16 heads.  The rows stay FP16 in shared memory, as in the cache (read as F32, the
// same values): 34 KB, under the 48 KB every card gives without an opt-in - F32 rows (66 KB) were over Turing's
// 64 KB, and every launch failed there (issue #8).
constexpr int MB_HG = 16, MB_CH = 32;
/* DPCT1083: The size of local memory in the migrated code may be different from the original code. Check that the allocated memory size in the migrated code is correct. */
constexpr size_t kF32Smem = (size_t)MB_CH * 512 * sizeof(uint16_t) +
                            (size_t)MB_HG * MB_CH * sizeof(float);
static_assert(kF32Smem <= 48 * 1024, "the F32 prompt attention must fit the default 48 KB of shared memory");
/* DPCT1110: The total declared local variable size in device function mla_attn_kernel exceeds 128 bytes and may cause high register pressure. Consult with your hardware vendor to find the total register size available and adjust the code, or use smaller sub-group size to avoid high register pressure. */
__dpct_inline__ void mla_attn_kernel(const float *__restrict__ q_abs,
                                     const uint16_t *__restrict__ lat,
                                     const int *__restrict__ cells_all,
                                     const int *__restrict__ n_sel_arr,
                                     int n_sel_max, int n_head, float scale,
                                     float *__restrict__ ctx, bool q8,
                                     uint8_t *dpct_local) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    constexpr int KV = 512;
    auto sm = (float *)dpct_local;
    uint16_t* sL = (uint16_t*) sm;   // MB_CH x KV, FP16
    float* sP = sm + MB_CH * KV / 2; // MB_HG x MB_CH
    auto &s_m =
        *sycl::ext::oneapi::group_local_memory_for_overwrite<float[MB_HG]>(
            sycl::ext::oneapi::this_work_item::get_work_group<3>());
    auto &s_l =
        *sycl::ext::oneapi::group_local_memory_for_overwrite<float[MB_HG]>(
            sycl::ext::oneapi::this_work_item::get_work_group<3>());
    auto &s_scale =
        *sycl::ext::oneapi::group_local_memory_for_overwrite<float[MB_HG]>(
            sycl::ext::oneapi::this_work_item::get_work_group<3>());
    auto &s_cell =
        *sycl::ext::oneapi::group_local_memory_for_overwrite<int[MB_CH]>(
            sycl::ext::oneapi::this_work_item::get_work_group<3>());
    const int t = item_ct1.get_group(2), h0 = item_ct1.get_group(1) * MB_HG,
              tid = item_ct1.get_local_id(2), lane = tid & 31, warp = tid >> 5;
    const int ns = n_sel_arr[t];
    const int* cl = cells_all + (size_t) t * n_sel_max;
    float q0[16], q1[16];
    {
        const float* qa = q_abs + ((size_t) t * n_head + h0 + 2 * warp) * KV;
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            q0[j] = qa[lane + 32 * j];
            q1[j] = qa[KV + lane + 32 * j];
        }
    }
    float acc0[MB_HG], acc1[MB_HG];
#pragma unroll
    for (int hh = 0; hh < MB_HG; ++hh) acc0[hh] = acc1[hh] = 0.0f;
    if (tid < MB_HG) {
        s_m[tid] = -INFINITY;
        s_l[tid] = 0.0f;
    }
    for (int s0 = 0; s0 < ns; s0 += MB_CH) {
        /* DPCT1118: SYCL group functions and algorithms must be encountered in converged control flow. You may need to adjust the code. */
        /* DPCT1113: Consider replacing sycl::nd_item::barrier(sycl::access::fence_space::local_space) with sycl::nd_item::barrier() if function "mla_attn_kernel" is called in a multidimensional kernel. */
        item_ct1.barrier(sycl::access::fence_space::local_space);
        if (tid < MB_CH) s_cell[tid] = s0 + tid < ns ? cl[s0 + tid] : -1;
        /* DPCT1118: SYCL group functions and algorithms must be encountered in converged control flow. You may need to adjust the code. */
        /* DPCT1113: Consider replacing sycl::nd_item::barrier(sycl::access::fence_space::local_space) with sycl::nd_item::barrier() if function "mla_attn_kernel" is called in a multidimensional kernel. */
        item_ct1.barrier(sycl::access::fence_space::local_space);
        for (int i = tid; i < MB_CH * KV / 4;
             i += item_ct1.get_local_range(2)) {
            const int s = i / (KV / 4), c4 = i - s * (KV / 4);
            const int cell = s_cell[s];
            ((sycl::uint2 *)sL)[i] =
                cell < 0 ? sycl::uint2(0u, 0u)
                : q8     ? lat8_h4(lat8_rec(lat, KV, cell), KV, c4)
                         : ((const sycl::uint2 *)(lat + (size_t)KV * cell))[c4];
        }
        /* DPCT1118: SYCL group functions and algorithms must be encountered in converged control flow. You may need to adjust the code. */
        /* DPCT1113: Consider replacing sycl::nd_item::barrier(sycl::access::fence_space::local_space) with sycl::nd_item::barrier() if function "mla_attn_kernel" is called in a multidimensional kernel. */
        item_ct1.barrier(sycl::access::fence_space::local_space);
        for (int s = 0; s < MB_CH; ++s) {
            float a0 = 0.0f, a1 = 0.0f;
#pragma unroll
            for (int j = 0; j < 16; ++j) {
                const float l = lat_f(sL[s * KV + lane + 32 * j]);
                a0 += q0[j] * l;
                a1 += q1[j] * l;
            }
            a0 = warp_sum(a0);
            a1 = warp_sum(a1);
            if (lane == 0) {
                const bool ok = s_cell[s] >= 0;
                sP[(2 * warp) * MB_CH + s] = ok ? a0 * scale : -INFINITY;
                sP[(2 * warp + 1) * MB_CH + s] = ok ? a1 * scale : -INFINITY;
            }
        }
        /* DPCT1118: SYCL group functions and algorithms must be encountered in converged control flow. You may need to adjust the code. */
        /* DPCT1113: Consider replacing sycl::nd_item::barrier(sycl::access::fence_space::local_space) with sycl::nd_item::barrier() if function "mla_attn_kernel" is called in a multidimensional kernel. */
        item_ct1.barrier(sycl::access::fence_space::local_space);
#pragma unroll
        for (int hh = 0; hh < 2; ++hh) {
            const int h = 2 * warp + hh;
            const float v = sP[h * MB_CH + lane];
            const float m_old = s_m[h];
            const float m_new = sycl::fmax(m_old, warp_max(v));
            const float e =
                (v == -INFINITY) ? 0.0f : sycl::native::exp(v - m_new);
            const float l = warp_sum(e);
            sP[h * MB_CH + lane] = e;
            sycl::group_barrier(
                sycl::ext::oneapi::this_work_item::get_sub_group());
            if (lane == 0) {
                const float sc = (m_old == -INFINITY)
                                     ? 0.0f
                                     : sycl::native::exp(m_old - m_new);
                s_scale[h] = sc;
                s_l[h] = s_l[h] * sc + l;
                s_m[h] = m_new;
            }
        }
        /* DPCT1118: SYCL group functions and algorithms must be encountered in converged control flow. You may need to adjust the code. */
        /* DPCT1113: Consider replacing sycl::nd_item::barrier(sycl::access::fence_space::local_space) with sycl::nd_item::barrier() if function "mla_attn_kernel" is called in a multidimensional kernel. */
        item_ct1.barrier(sycl::access::fence_space::local_space);
#pragma unroll
        for (int hh = 0; hh < MB_HG; ++hh) {
            const float sc = s_scale[hh];
            acc0[hh] *= sc;
            acc1[hh] *= sc;
        }
        for (int s = 0; s < MB_CH; ++s) {
            const float l0 = lat_f(sL[s * KV + tid]), l1 = lat_f(sL[s * KV + tid + 256]);
#pragma unroll
            for (int hh = 0; hh < MB_HG; ++hh) {
                const float p = sP[hh * MB_CH + s];
                acc0[hh] += p * l0;
                acc1[hh] += p * l1;
            }
        }
    }
    /* DPCT1113: Consider replacing sycl::nd_item::barrier(sycl::access::fence_space::local_space) with sycl::nd_item::barrier() if function "mla_attn_kernel" is called in a multidimensional kernel. */
    item_ct1.barrier(sycl::access::fence_space::local_space);
#pragma unroll
    for (int hh = 0; hh < MB_HG; ++hh) {
        const float L = s_l[hh];
        const float inv = L > 0.0f ? 1.0f / L : 0.0f;
        float* o = ctx + ((size_t) t * n_head + h0 + hh) * KV;
        o[tid] = acc0[hh] * inv;
        o[tid + 256] = acc1[hh] * inv;
    }
}

#if !defined(MAYA_USE_HIP)
// The same attention on the tensor cores (sm_70+): block = (token, 16 heads), 8 warps.  The token's cells are walked
// in chunks of 32: their latent rows go to FP16 in shared memory, the scores S = Q16 . L^T come from the tensor cores
// (two 16-cell tiles, the K = 512 split in four quarters across the warps and summed), the softmax is the online one
// above in F32, and the context O (F32, in shared memory) is rescaled and O += P . L (32 column tiles, 4 a warp).
// FP16 operands with F32 accumulation, as flash attention: the context is within ~1e-3 of the F32 kernel's.
// 91 KB of shared memory a block - more than Turing allows (64 KB): there the register variant below runs.
constexpr int TC_HG = 16, TC_CH = 32;
constexpr size_t kTcSmem = (size_t) TC_HG * 512 * 4 + (size_t) TC_HG * 512 * 2 + (size_t) TC_CH * 512 * 2 +
                           (size_t) 4 * TC_HG * TC_CH * 4 + (size_t) TC_HG * TC_CH * 2;
/* DPCT1110: The total declared local variable size in device function mla_attn_tc_kernel exceeds 128 bytes and may cause high register pressure. Consult with your hardware vendor to find the total register size available and adjust the code, or use smaller sub-group size to avoid high register pressure. */
__dpct_inline__ void mla_attn_tc_kernel(const float *__restrict__ q_abs,
                                        const uint16_t *__restrict__ lat,
                                        const int *__restrict__ cells_all,
                                        const int *__restrict__ n_sel_arr,
                                        int n_sel_max, int n_head, float scale,
                                        float *__restrict__ ctx, bool q8,
                                        uint8_t *dpct_local) {
#if defined(DPCT_COMPATIBILITY_TEMP) && DPCT_COMPATIBILITY_TEMP < 700
    // Pascal (sm_6x): no tensor cores - mla_attn takes the F32 kernel there (major < 7), never this one
#else
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();

    constexpr int KV = 512;
    auto tc_sm = (unsigned char *)dpct_local;
    float* sO = (float*) tc_sm;                          // TC_HG x KV, F32
    sycl::half *sQ = (sycl::half *)(sO + TC_HG * KV);    // TC_HG x KV
    sycl::half *sL = sQ + TC_HG * KV;                    // TC_CH x KV
    float* sPart = (float*) (sL + TC_CH * KV);           // 4 x TC_HG x TC_CH: the scores' K quarters
    sycl::half *sP =
        (sycl::half *)(sPart + 4 * TC_HG * TC_CH); // TC_HG x TC_CH: exp(s - m)
    auto &s_m =
        *sycl::ext::oneapi::group_local_memory_for_overwrite<float[TC_HG]>(
            sycl::ext::oneapi::this_work_item::get_work_group<3>());
    auto &s_l =
        *sycl::ext::oneapi::group_local_memory_for_overwrite<float[TC_HG]>(
            sycl::ext::oneapi::this_work_item::get_work_group<3>());
    auto &s_sc =
        *sycl::ext::oneapi::group_local_memory_for_overwrite<float[TC_HG]>(
            sycl::ext::oneapi::this_work_item::get_work_group<3>());
    auto &s_cell =
        *sycl::ext::oneapi::group_local_memory_for_overwrite<int[TC_CH]>(
            sycl::ext::oneapi::this_work_item::get_work_group<3>());
    const int t = item_ct1.get_group(2), h0 = item_ct1.get_group(1) * TC_HG,
              tid = item_ct1.get_local_id(2), warp = tid >> 5, lane = tid & 31;
    const int ns = n_sel_arr[t];
    const int* cl = cells_all + (size_t) t * n_sel_max;
    const float* qa = q_abs + ((size_t) t * n_head + h0) * KV;
#pragma unroll
    for (int i = tid; i < TC_HG * KV; i += item_ct1.get_local_range(2)) {
        sQ[i] = sycl::vec<float, 1>(qa[i])
                    .convert<sycl::half, sycl::rounding_mode::automatic>()[0];
        sO[i] = 0.0f;
    }
    if (tid < TC_HG) {
        s_m[tid] = -INFINITY;
        s_l[tid] = 0.0f;
    }
    // a chunk's latent rows travel through registers (32 rows x 64 uint4 = 8 a thread): the next chunk's loads are
    // issued before this chunk's arithmetic, so they arrive while it runs
    constexpr int PRE = TC_CH * (KV / 8) / 256;
    sycl::uint4 pre[PRE];
    const auto issue = [&](int c0) {
#pragma unroll
        for (int k = 0; k < PRE; ++k) {
            const int i = tid + k * 256, s = i / (KV / 8), c8 = i - s * (KV / 8);
            const int cell = c0 + s < ns ? cl[c0 + s] : -1;
            pre[k] = cell < 0 ? sycl::uint4(0u, 0u, 0u, 0u)
                     : q8
                         ? lat8_h8(lat8_rec(lat, KV, cell), KV, c8)
                         : ((const sycl::uint4 *)(lat + (size_t)KV * cell))[c8];
        }
    };
    issue(0);
    for (int s0 = 0; s0 < ns; s0 += TC_CH) {
        /* DPCT1118: SYCL group functions and algorithms must be encountered in converged control flow. You may need to adjust the code. */
        item_ct1.barrier(
            sycl::access::fence_space::
                local_space); // the previous chunk's product has read sL and sP
        if (tid < TC_CH) s_cell[tid] = s0 + tid < ns ? cl[s0 + tid] : -1;
#pragma unroll
        for (int k = 0; k < PRE; ++k) {
            const int i = tid + k * 256, s = i / (KV / 8), c8 = i - s * (KV / 8);
            ((sycl::uint4 *)(sL + s * KV))[c8] = pre[k];
        }
        if (s0 + TC_CH < ns) issue(s0 + TC_CH);
        /* DPCT1118: SYCL group functions and algorithms must be encountered in converged control flow. You may need to adjust the code. */
        item_ct1.barrier(sycl::access::fence_space::local_space);
        {
            const int n0 = (warp & 1) * 16, kq = (warp >> 1) * (KV / 4);
            /* DPCT1135: Please check if joint_matrix implementations support the combination of data type and matrix shape type in the target hardware. */
            dpct::experimental::matrix::joint_matrix<
                dpct::experimental::matrix::accumulator, 16, 16, 16, float>
                acc;
            sycl::ext::oneapi::experimental::matrix::joint_matrix_fill(
                sycl::ext::oneapi::this_work_item::get_sub_group(), acc.get(),
                0.0f);
#pragma unroll
            for (int k = 0; k < KV / 4; k += 16) {
                /* DPCT1135: Please check if joint_matrix implementations support the combination of data type and matrix shape type in the target hardware. */
                dpct::experimental::matrix::joint_matrix<
                    dpct::experimental::matrix::a, 16, 16, 16, sycl::half,
                    dpct::experimental::matrix::row_major>
                    a;
                /* DPCT1135: Please check if joint_matrix implementations support the combination of data type and matrix shape type in the target hardware. */
                dpct::experimental::matrix::joint_matrix<
                    dpct::experimental::matrix::b, 16, 16, 16, sycl::half,
                    dpct::experimental::matrix::col_major>
                    b;
                sycl::ext::oneapi::experimental::matrix::joint_matrix_load(
                    sycl::ext::oneapi::this_work_item::get_sub_group(), a.get(),
                    sycl::address_space_cast<
                        sycl::access::address_space::generic_space,
                        sycl::access::decorated::no, const sycl::half>(sQ + kq +
                                                                       k),
                    KV);
                sycl::ext::oneapi::experimental::matrix::joint_matrix_load(
                    sycl::ext::oneapi::this_work_item::get_sub_group(), b.get(),
                    sycl::address_space_cast<
                        sycl::access::address_space::generic_space,
                        sycl::access::decorated::no, const sycl::half>(
                        sL + (size_t)n0 * KV + kq + k),
                    KV);
                sycl::ext::oneapi::experimental::matrix::joint_matrix_mad(
                    sycl::ext::oneapi::this_work_item::get_sub_group(),
                    acc.get(), a.get(), b.get(), acc.get());
            }
            sycl::ext::oneapi::experimental::matrix::joint_matrix_store(
                sycl::ext::oneapi::this_work_item::get_sub_group(), acc.get(),
                sycl::address_space_cast<
                    sycl::access::address_space::generic_space,
                    sycl::access::decorated::no, float>(
                    sPart + (warp >> 1) * TC_HG * TC_CH + n0),
                TC_CH,
                sycl::ext::oneapi::experimental::matrix::layout::row_major);
        }
        /* DPCT1118: SYCL group functions and algorithms must be encountered in converged control flow. You may need to adjust the code. */
        item_ct1.barrier(sycl::access::fence_space::local_space);
#pragma unroll
        for (int hh = 0; hh < 2; ++hh) {
            const int h = 2 * warp + hh;
            float v = 0.0f;
#pragma unroll
            for (int q = 0; q < 4; ++q) v += sPart[q * TC_HG * TC_CH + h * TC_CH + lane];
            v = s_cell[lane] >= 0 ? v * scale : -INFINITY;
            const float m_old = s_m[h];
            const float m_new = sycl::fmax(m_old, warp_max(v));
            const float e =
                (v == -INFINITY) ? 0.0f : sycl::native::exp(v - m_new);
            const float l = warp_sum(e);
            sP[h * TC_CH + lane] =
                sycl::vec<float, 1>(e)
                    .convert<sycl::half, sycl::rounding_mode::automatic>()[0];
            if (lane == 0) {
                const float sc = (m_old == -INFINITY)
                                     ? 0.0f
                                     : sycl::native::exp(m_old - m_new);
                s_sc[h] = sc;
                s_l[h] = s_l[h] * sc + l;
                s_m[h] = m_new;
            }
        }
        /* DPCT1118: SYCL group functions and algorithms must be encountered in converged control flow. You may need to adjust the code. */
        item_ct1.barrier(sycl::access::fence_space::local_space);
#pragma unroll
        for (int i = tid; i < TC_HG * KV; i += item_ct1.get_local_range(2))
            sO[i] *= s_sc[i / KV];
        /* DPCT1118: SYCL group functions and algorithms must be encountered in converged control flow. You may need to adjust the code. */
        item_ct1.barrier(sycl::access::fence_space::local_space);
        {
            /* DPCT1135: Please check if joint_matrix implementations support the combination of data type and matrix shape type in the target hardware. */
            dpct::experimental::matrix::joint_matrix<
                dpct::experimental::matrix::a, 16, 16, 16, sycl::half,
                dpct::experimental::matrix::row_major>
                a0, a1;
            sycl::ext::oneapi::experimental::matrix::joint_matrix_load(
                sycl::ext::oneapi::this_work_item::get_sub_group(), a0.get(),
                sycl::address_space_cast<
                    sycl::access::address_space::generic_space,
                    sycl::access::decorated::no, const sycl::half>(sP),
                TC_CH);
            sycl::ext::oneapi::experimental::matrix::joint_matrix_load(
                sycl::ext::oneapi::this_work_item::get_sub_group(), a1.get(),
                sycl::address_space_cast<
                    sycl::access::address_space::generic_space,
                    sycl::access::decorated::no, const sycl::half>(sP + 16),
                TC_CH);
#pragma unroll
            for (int j = 0; j < KV / 16 / 8; ++j) {
                const int c0 = (warp * (KV / 16 / 8) + j) * 16;
                /* DPCT1135: Please check if joint_matrix implementations support the combination of data type and matrix shape type in the target hardware. */
                dpct::experimental::matrix::joint_matrix<
                    dpct::experimental::matrix::accumulator, 16, 16, 16, float>
                    acc;
                /* DPCT1135: Please check if joint_matrix implementations support the combination of data type and matrix shape type in the target hardware. */
                dpct::experimental::matrix::joint_matrix<
                    dpct::experimental::matrix::b, 16, 16, 16, sycl::half,
                    dpct::experimental::matrix::row_major>
                    b0, b1;
                sycl::ext::oneapi::experimental::matrix::joint_matrix_load(
                    sycl::ext::oneapi::this_work_item::get_sub_group(),
                    acc.get(),
                    sycl::address_space_cast<
                        sycl::access::address_space::generic_space,
                        sycl::access::decorated::no, const float>(sO + c0),
                    KV,
                    sycl::ext::oneapi::experimental::matrix::layout::row_major);
                sycl::ext::oneapi::experimental::matrix::joint_matrix_load(
                    sycl::ext::oneapi::this_work_item::get_sub_group(),
                    b0.get(),
                    sycl::address_space_cast<
                        sycl::access::address_space::generic_space,
                        sycl::access::decorated::no, const sycl::half>(sL + c0),
                    KV);
                sycl::ext::oneapi::experimental::matrix::joint_matrix_load(
                    sycl::ext::oneapi::this_work_item::get_sub_group(),
                    b1.get(),
                    sycl::address_space_cast<
                        sycl::access::address_space::generic_space,
                        sycl::access::decorated::no, const sycl::half>(
                        sL + 16 * KV + c0),
                    KV);
                sycl::ext::oneapi::experimental::matrix::joint_matrix_mad(
                    sycl::ext::oneapi::this_work_item::get_sub_group(),
                    acc.get(), a0.get(), b0.get(), acc.get());
                sycl::ext::oneapi::experimental::matrix::joint_matrix_mad(
                    sycl::ext::oneapi::this_work_item::get_sub_group(),
                    acc.get(), a1.get(), b1.get(), acc.get());
                sycl::ext::oneapi::experimental::matrix::joint_matrix_store(
                    sycl::ext::oneapi::this_work_item::get_sub_group(),
                    acc.get(),
                    sycl::address_space_cast<
                        sycl::access::address_space::generic_space,
                        sycl::access::decorated::no, float>(sO + c0),
                    KV,
                    sycl::ext::oneapi::experimental::matrix::layout::row_major);
            }
        }
    }
    item_ct1.barrier(sycl::access::fence_space::local_space);
    float* o = ctx + ((size_t) t * n_head + h0) * KV;
    for (int i = tid; i < TC_HG * KV; i += item_ct1.get_local_range(2)) {
        const float L = s_l[i / KV];
        o[i] = L > 0.0f ? sO[i] / L : 0.0f;
    }
#endif
}

// Auto generated SYCL kernel wrapper used to migration kernel function pointer.
void mla_attn_tc_kernel_wrapper(const float *__restrict q_abs,
                                const uint16_t *__restrict lat,
                                const int *__restrict cells_all,
                                const int *__restrict n_sel_arr, int n_sel_max,
                                int n_head, float scale, float *__restrict ctx,
                                bool q8) {
    sycl::queue queue = *dpct::kernel_launcher::_que;
    unsigned int localMemSize = dpct::kernel_launcher::_local_mem_size;
    sycl::nd_range<3> nr = dpct::kernel_launcher::_nr;

    auto exp_props = sycl::ext::oneapi::experimental::properties{
        sycl::ext::oneapi::experimental::use_root_sync};
    dpct::has_capability_or_fail(queue.get_device(), {sycl::aspect::fp16});

    queue.submit([&](sycl::handler &cgh) {
        sycl::local_accessor<uint8_t, 1> dpct_local_acc_ct1(
            sycl::range(localMemSize), cgh);

        cgh.parallel_for<dpct_kernel_name<class mla_attn_tc_kernel_>>(
            nr, exp_props,
            [=](sycl::nd_item<3> item_ct1) [[sycl::reqd_sub_group_size(32)]] {
                mla_attn_tc_kernel(
                    q_abs, lat, cells_all, n_sel_arr, n_sel_max, n_head, scale,
                    ctx, q8,
                    dpct_local_acc_ct1
                        .get_multi_ptr<sycl::access::decorated::no>()
                        .get());
            });
    });
}

// The same attention, two passes and 32 heads a block (DeepSeek-V4's prompt attention, glm_dsv4.cu rows_attn_tc): block
// = (token, 32 heads), 256 threads, tiles of 32 cells (their latent rows FP16 in shared memory, read once a pass for 32
// heads instead of 16).  Pass 1 the exact softmax max / sum per head; pass 2 P = exp(s - m) (FP16) . L straight into
// wmma accumulators - no per-chunk rescale of a context in shared memory - then / sum.  FP16 operands, F32 sums.
constexpr int T2_H = 32, T2_C = 32, T2_LD = 512 + 8, T2_CP = T2_C + 8;
constexpr int T2_RT = T2_H / 16, T2_KP = 8 / (2 * T2_RT), T2_KW = 512 / T2_KP;   // row tiles; score k-parts; width
constexpr int T2_CPT = T2_H * T2_C / 256, T2_TPH = T2_C / T2_CPT;               // softmax: columns a thread, threads a head
constexpr int T2_CT = 32 * T2_RT / 8;                                           // PV: output tiles a warp
constexpr size_t kT2Smem = (size_t) (T2_H + T2_C) * T2_LD * 2 + (size_t) T2_KP * T2_H * T2_C * 4 +
                           (size_t) T2_H * T2_CP * 2 + (size_t) 2 * T2_H * 4;
/* DPCT1110: The total declared local variable size in device function mla_attn_tc2_kernel exceeds 128 bytes and may cause high register pressure. Consult with your hardware vendor to find the total register size available and adjust the code, or use smaller sub-group size to avoid high register pressure. */
__dpct_inline__ void mla_attn_tc2_kernel(const float *__restrict__ q_abs,
                                         const uint16_t *__restrict__ lat,
                                         const int *__restrict__ cells_all,
                                         const int *__restrict__ n_sel_arr,
                                         int n_sel_max, int n_head, float scale,
                                         float *__restrict__ ctx, bool q8,
                                         uint8_t *dpct_local) {
#if defined(DPCT_COMPATIBILITY_TEMP) && DPCT_COMPATIBILITY_TEMP < 700
    // Pascal (sm_6x): no tensor cores - mla_attn takes the F32 kernel there (major < 7), never this one
#else
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();

    constexpr int KV = 512;
    auto t2_sm = (unsigned char *)dpct_local;
    sycl::half *sq = (sycl::half *)t2_sm; // T2_H x T2_LD
    sycl::half *srow =
        sq + T2_H * T2_LD; // T2_C x T2_LD (the end: T2_H x 256 floats over it)
    float* spart = (float*) (srow + T2_C * T2_LD);          // T2_KP x T2_H x T2_C
    sycl::half *sp16 =
        (sycl::half *)(spart + T2_KP * T2_H * T2_C);        // T2_H x T2_CP
    float* sm = (float*) (sp16 + T2_H * T2_CP);             // T2_H max
    float* sl = sm + T2_H;                                  // T2_H sums
    auto &s_cell =
        *sycl::ext::oneapi::group_local_memory_for_overwrite<int[T2_C]>(
            sycl::ext::oneapi::this_work_item::get_work_group<3>());
    const int t = item_ct1.get_group(2), h0 = item_ct1.get_group(1) * T2_H,
              tid = item_ct1.get_local_id(2), wp = tid >> 5;
    const int ns = n_sel_arr[t];
    const int* cl = cells_all + (size_t) t * n_sel_max;
    const float* qa = q_abs + ((size_t) t * n_head + h0) * KV;
#pragma unroll
    for (int i = tid; i < T2_H * KV; i += 256) sq[(i / KV) * T2_LD + i % KV] =
        sycl::vec<float, 1>(qa[i])
            .convert<sycl::half, sycl::rounding_mode::rte>()[0];
    if (tid < T2_H) {
        sm[tid] = -INFINITY;
        sl[tid] = 0.0f;
    }
    const int st_c = wp & 1, st_r = (wp >> 1) % T2_RT, kp = wp / (2 * T2_RT);
    const int hh = tid / T2_TPH, c0 = (tid % T2_TPH) * T2_CPT;
    const int pr = wp % T2_RT, pc0 = (wp / T2_RT) * T2_CT;
    /* DPCT1135: Please check if joint_matrix implementations support the combination of data type and matrix shape type in the target hardware. */
    dpct::experimental::matrix::joint_matrix<
        dpct::experimental::matrix::accumulator, 16, 16, 16, float>
        oacc[T2_CT];
#pragma unroll
    for (int i = 0; i < T2_CT; ++i)
        sycl::ext::oneapi::experimental::matrix::joint_matrix_fill(
            sycl::ext::oneapi::this_work_item::get_sub_group(), oacc[i].get(),
            0.0f);
    for (int pass = 0; pass < 2; ++pass) {
        for (int i0 = 0; i0 < ns; i0 += T2_C) {
            /* DPCT1118: SYCL group functions and algorithms must be encountered in converged control flow. You may need to adjust the code. */
            item_ct1.barrier(sycl::access::fence_space::local_space);
            if (tid < T2_C) s_cell[tid] = i0 + tid < ns ? cl[i0 + tid] : -1;
            /* DPCT1118: SYCL group functions and algorithms must be encountered in converged control flow. You may need to adjust the code. */
            item_ct1.barrier(sycl::access::fence_space::local_space);
            for (int i = tid; i < T2_C * (KV / 8); i += 256) {
                const int rr = i / (KV / 8), c8 = i % (KV / 8), cell = s_cell[rr];
                const sycl::uint4 v =
                    cell < 0 ? sycl::uint4(0u, 0u, 0u, 0u)
                    : q8     ? lat8_h8(lat8_rec(lat, KV, cell), KV, c8)
                         : ((const sycl::uint4 *)(lat + (size_t)KV * cell))[c8];
                *(sycl::uint4 *)(srow + rr * T2_LD + c8 * 8) = v;
            }
            /* DPCT1118: SYCL group functions and algorithms must be encountered in converged control flow. You may need to adjust the code. */
            item_ct1.barrier(sycl::access::fence_space::local_space);
            {
                /* DPCT1135: Please check if joint_matrix implementations support the combination of data type and matrix shape type in the target hardware. */
                dpct::experimental::matrix::joint_matrix<
                    dpct::experimental::matrix::accumulator, 16, 16, 16, float>
                    sacc;
                sycl::ext::oneapi::experimental::matrix::joint_matrix_fill(
                    sycl::ext::oneapi::this_work_item::get_sub_group(),
                    sacc.get(), 0.0f);
#pragma unroll
                for (int kk = 0; kk < T2_KW; kk += 16) {
                    /* DPCT1135: Please check if joint_matrix implementations support the combination of data type and matrix shape type in the target hardware. */
                    dpct::experimental::matrix::joint_matrix<
                        dpct::experimental::matrix::a, 16, 16, 16, sycl::half,
                        dpct::experimental::matrix::row_major>
                        fa;
                    /* DPCT1135: Please check if joint_matrix implementations support the combination of data type and matrix shape type in the target hardware. */
                    dpct::experimental::matrix::joint_matrix<
                        dpct::experimental::matrix::b, 16, 16, 16, sycl::half,
                        dpct::experimental::matrix::col_major>
                        fb;
                    sycl::ext::oneapi::experimental::matrix::joint_matrix_load(
                        sycl::ext::oneapi::this_work_item::get_sub_group(),
                        fa.get(),
                        sycl::address_space_cast<
                            sycl::access::address_space::generic_space,
                            sycl::access::decorated::no, const sycl::half>(
                            sq + st_r * 16 * T2_LD + kp * T2_KW + kk),
                        T2_LD);
                    sycl::ext::oneapi::experimental::matrix::joint_matrix_load(
                        sycl::ext::oneapi::this_work_item::get_sub_group(),
                        fb.get(),
                        sycl::address_space_cast<
                            sycl::access::address_space::generic_space,
                            sycl::access::decorated::no, const sycl::half>(
                            srow + st_c * 16 * T2_LD + kp * T2_KW + kk),
                        T2_LD);
                    sycl::ext::oneapi::experimental::matrix::joint_matrix_mad(
                        sycl::ext::oneapi::this_work_item::get_sub_group(),
                        sacc.get(), fa.get(), fb.get(), sacc.get());
                }
                sycl::ext::oneapi::experimental::matrix::joint_matrix_store(
                    sycl::ext::oneapi::this_work_item::get_sub_group(),
                    sacc.get(),
                    sycl::address_space_cast<
                        sycl::access::address_space::generic_space,
                        sycl::access::decorated::no, float>(
                        spart + kp * T2_H * T2_C + st_r * 16 * T2_C +
                        st_c * 16),
                    T2_C,
                    sycl::ext::oneapi::experimental::matrix::layout::row_major);
            }
            /* DPCT1118: SYCL group functions and algorithms must be encountered in converged control flow. You may need to adjust the code. */
            item_ct1.barrier(sycl::access::fence_space::local_space);
            float sv[T2_CPT];
#pragma unroll
            for (int jj = 0; jj < T2_CPT; ++jj) {
                const int c = c0 + jj;
                float v = 0.0f;
#pragma unroll
                for (int pp = 0; pp < T2_KP; ++pp) v += spart[pp * T2_H * T2_C + hh * T2_C + c];
                sv[jj] = s_cell[c] >= 0 ? v * scale : -INFINITY;
            }
            if (pass == 0) {
                float mt = -INFINITY;
#pragma unroll
                for (int jj = 0; jj < T2_CPT; ++jj) mt = sycl::fmax(mt, sv[jj]);
#pragma unroll
                /* DPCT1108: '__shfl_xor_sync' was migrated with the experimental feature masked sub_group function which may not be supported by all compilers or runtimes. You may need to adjust the code. */
                for (int o = T2_TPH / 2; o > 0; o >>= 1) mt = sycl::fmax(
                    mt, dpct::experimental::permute_sub_group_by_xor(
                            0xffffffffu,
                            sycl::ext::oneapi::this_work_item::get_sub_group(),
                            mt, o));
                const float mo = sm[hh], mn = sycl::fmax(mo, mt);
                float ps = 0.0f;
                if (mn > -INFINITY)
#pragma unroll
                    for (int jj = 0; jj < T2_CPT; ++jj) ps +=
                        sv[jj] > -INFINITY ? sycl::native::exp(sv[jj] - mn)
                                           : 0.0f;
#pragma unroll
                /* DPCT1108: '__shfl_xor_sync' was migrated with the experimental feature masked sub_group function which may not be supported by all compilers or runtimes. You may need to adjust the code. */
                for (int o = T2_TPH / 2; o > 0; o >>= 1) ps +=
                    dpct::experimental::permute_sub_group_by_xor(
                        0xffffffffu,
                        sycl::ext::oneapi::this_work_item::get_sub_group(), ps,
                        o);
                sycl::group_barrier(
                    sycl::ext::oneapi::this_work_item::get_sub_group());
                if (tid % T2_TPH == 0 && mn > -INFINITY) {
                    sl[hh] =
                        (mo > -INFINITY ? sl[hh] * sycl::native::exp(mo - mn)
                                        : 0.0f) +
                        ps;
                    sm[hh] = mn;
                }
            } else {
                const float m = sm[hh];
#pragma unroll
                for (int jj = 0; jj < T2_CPT; ++jj)
                    sp16[hh * T2_CP + c0 + jj] =
                        sycl::vec<float, 1>(sv[jj] > -INFINITY
                                                ? sycl::native::exp(sv[jj] - m)
                                                : 0.0f)
                            .convert<sycl::half, sycl::rounding_mode::rte>()[0];
                /* DPCT1118: SYCL group functions and algorithms must be encountered in converged control flow. You may need to adjust the code. */
                item_ct1.barrier(sycl::access::fence_space::local_space);
#pragma unroll
                for (int kk = 0; kk < T2_C; kk += 16) {
                    /* DPCT1135: Please check if joint_matrix implementations support the combination of data type and matrix shape type in the target hardware. */
                    dpct::experimental::matrix::joint_matrix<
                        dpct::experimental::matrix::a, 16, 16, 16, sycl::half,
                        dpct::experimental::matrix::row_major>
                        fa;
                    sycl::ext::oneapi::experimental::matrix::joint_matrix_load(
                        sycl::ext::oneapi::this_work_item::get_sub_group(),
                        fa.get(),
                        sycl::address_space_cast<
                            sycl::access::address_space::generic_space,
                            sycl::access::decorated::no, const sycl::half>(
                            sp16 + pr * 16 * T2_CP + kk),
                        T2_CP);
#pragma unroll
                    for (int i = 0; i < T2_CT; ++i) {
                        /* DPCT1135: Please check if joint_matrix implementations support the combination of data type and matrix shape type in the target hardware. */
                        dpct::experimental::matrix::joint_matrix<
                            dpct::experimental::matrix::b, 16, 16, 16,
                            sycl::half, dpct::experimental::matrix::row_major>
                            bv;
                        sycl::ext::oneapi::experimental::matrix::
                            joint_matrix_load(
                                sycl::ext::oneapi::this_work_item::
                                    get_sub_group(),
                                bv.get(),
                                sycl::address_space_cast<
                                    sycl::access::address_space::generic_space,
                                    sycl::access::decorated::no,
                                    const sycl::half>(srow + kk * T2_LD +
                                                      (pc0 + i) * 16),
                                T2_LD);
                        sycl::ext::oneapi::experimental::matrix::
                            joint_matrix_mad(sycl::ext::oneapi::this_work_item::
                                                 get_sub_group(),
                                             oacc[i].get(), fa.get(), bv.get(),
                                             oacc[i].get());
                    }
                }
            }
        }
    }
    item_ct1.barrier(sycl::access::fence_space::local_space);
    // the end, in two halves of the 512 dims (T2_H x 256 floats over the cell tile)
    float* so = (float*) srow;
    for (int half = 0; half < 2; ++half) {
        /* DPCT1118: SYCL group functions and algorithms must be encountered in converged control flow. You may need to adjust the code. */
        /* DPCT1065: Consider replacing sycl::nd_item::barrier() with sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better performance if there is no access to global memory. */
        item_ct1.barrier();
#pragma unroll
        for (int i = 0; i < T2_CT; ++i) {
            const int col = (pc0 + i) * 16 - half * (KV / 2);
            if (col >= 0 && col < KV / 2)
                sycl::ext::oneapi::experimental::matrix::joint_matrix_store(
                    sycl::ext::oneapi::this_work_item::get_sub_group(),
                    oacc[i].get(),
                    sycl::address_space_cast<
                        sycl::access::address_space::generic_space,
                        sycl::access::decorated::no, float>(
                        so + pr * 16 * (KV / 2) + col),
                    KV / 2,
                    sycl::ext::oneapi::experimental::matrix::layout::row_major);
        }
        /* DPCT1118: SYCL group functions and algorithms must be encountered in converged control flow. You may need to adjust the code. */
        /* DPCT1065: Consider replacing sycl::nd_item::barrier() with sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better performance if there is no access to global memory. */
        item_ct1.barrier();
        for (int i = tid; i < T2_H * KV / 2; i += 256) {
            const int hl = i / (KV / 2), d = i % (KV / 2);
            const float L = sl[hl];
            ctx[((size_t) t * n_head + h0 + hl) * KV + half * (KV / 2) + d] = L > 0.0f ? so[hl * (KV / 2) + d] / L : 0.0f;
        }
    }
#endif
}

// The tc2 attention in ONE pass (Volta's default; MAYA_GLM_PREFILL_ATTN=tc2 runs tc2).  tc2 walks a token's cells
// twice - the gather and Q.K^T once for the softmax's max / sum and again for P - because a wmma accumulator's layout
// is not known on Volta, so O could not be rescaled in registers.  mma.sync.m8n8k4's is (the layout measured on a
// V100): here Q.K^T stays on wmma (into shared memory, as tc2), the online softmax keeps each head's max and sum and
// writes P (FP16) and the rescale factor, and P.V runs on mma.m8n8k4 with O in registers - warp w owns heads 16 (w & 1)
// .. +15 and dims 128 (w >> 1) .. +127 (8 groups of 16: 64 floats a lane), rescaled by its rows' factors each tile. The
// next tile's latent rows are read into registers while this one computes (Volta has no cp.async).  The design follows
// 1CatAI/1Cat-vLLM #1092 / #1125 (one pass, FP32 scores and softmax, FP16 operands, F32 sums); the code is this file's.
// Same block, tiles and shared memory as tc2: block = (token, 32 heads), 256 threads.
// The m8n8k4 layout (sm_70): a warp's 4 quad pairs qp = (L >> 2) & 3 each compute an 8 x 8 block - rows 8 (qp & 1) ..,
// columns 8 (qp >> 1) ..; A row 8 rb + (L & 3) + 4 (L >= 16) holds k 0..3; .row B: lane L holds k row L & 3, columns
// 4 (L >= 16) + i of its block; accumulator c[i]: row (L & 1) + (i & 2) + 4 (L >= 16), column (i & 4) + (L & 2) + (i & 1).
__dpct_inline__ void v7_mma884rr(float *c, uint32_t a0, uint32_t a1,
                                 uint32_t b0, uint32_t b1) {
#if defined(DPCT_COMPATIBILITY_TEMP) && DPCT_COMPATIBILITY_TEMP < 700
    (void) c, (void) a0, (void) a1, (void) b0, (void) b1;   // Pascal: never launched (major == 7 only)
#else
    /* DPCT1053: Migration of device assembly code is not supported. */
    asm volatile("mma.sync.aligned.m8n8k4.row.row.f32.f16.f16.f32 "
                 "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, "
                 "{%0,%1,%2,%3,%4,%5,%6,%7};"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]), "+f"(c[4]),
                   "+f"(c[5]), "+f"(c[6]), "+f"(c[7])
                 : "r"(a0), "r"(a1), "r"(b0), "r"(b1));
#endif
}
constexpr size_t kV7Smem = kT2Smem + (size_t) T2_H * 4;   // tc2's, and the heads' rescale factors
// SPLIT (the decode, mla_decode_v70): one token's cells in splits of cblk, block (split, 32 heads) - its context
// unnormalised and its heads' max and sum go to part[split][head][KV + 2] for mla_dec_combine_kernel (n_sel_max is the
// token's cell count, n_sel_arr unused); else the prompt's block (token, 32 heads) over all its cells
template <bool SPLIT>
/* DPCT1110: The total declared local variable size in device function mla_attn_v70_kernel exceeds 128 bytes and may cause high register pressure. Consult with your hardware vendor to find the total register size available and adjust the code, or use smaller sub-group size to avoid high register pressure. */
__dpct_inline__ void mla_attn_v70_kernel(
    const float *__restrict__ q_abs, const uint16_t *__restrict__ lat,
    const int *__restrict__ cells_all, const int *__restrict__ n_sel_arr,
    int n_sel_max, int n_head, float scale, float *__restrict__ ctx, bool q8,
    uint8_t *dpct_local, int cblk = 0, float *__restrict__ part = nullptr) {
#if defined(DPCT_COMPATIBILITY_TEMP) && DPCT_COMPATIBILITY_TEMP < 700
    // Pascal (sm_6x): no tensor cores - mla_attn launches this on Volta only
#else
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();

    constexpr int KV = 512, RPT = T2_C * (KV / 8) / 256;   // a tile's 16-byte row pieces a thread
    static_assert(T2_H == 32 && T2_C == 32 && T2_KP == 2 && T2_TPH == 8 && T2_CPT == 4, "the v70 roles assume tc2's tiles");
    auto v7_sm = (unsigned char *)dpct_local;
    sycl::half *sq = (sycl::half *)v7_sm;                   // T2_H x T2_LD
    sycl::half *srow = sq + T2_H * T2_LD;                   // T2_C x T2_LD
    float* spart = (float*) (srow + T2_C * T2_LD);          // T2_KP x T2_H x T2_C
    sycl::half *sp16 =
        (sycl::half *)(spart + T2_KP * T2_H * T2_C);        // T2_H x T2_CP
    float* sm = (float*) (sp16 + T2_H * T2_CP);             // T2_H max
    float* sl = sm + T2_H;                                  // T2_H sums
    float* sc = sl + T2_H;                                  // T2_H this tile's rescale
    auto &s_cell =
        *sycl::ext::oneapi::group_local_memory_for_overwrite<int[T2_C]>(
            sycl::ext::oneapi::this_work_item::get_work_group<3>());
    const int t = SPLIT ? 0 : item_ct1.get_group(2),
              h0 = item_ct1.get_group(1) * T2_H, tid = item_ct1.get_local_id(2),
              wp = tid >> 5, L = tid & 31;
    // the cells [cb0, ns) of the token: all of them, or the split's
    const int cb0 = SPLIT ? item_ct1.get_group(2) * cblk : 0;
    const int ns = SPLIT ? sycl::min(n_sel_max, cb0 + cblk) : n_sel_arr[t];
    const int* cl = cells_all + (size_t) t * n_sel_max;
    const float* qa = q_abs + ((size_t) t * n_head + h0) * KV;
#pragma unroll
    for (int i = tid; i < T2_H * KV; i += 256) sq[(i / KV) * T2_LD + i % KV] =
        sycl::vec<float, 1>(qa[i])
            .convert<sycl::half, sycl::rounding_mode::rte>()[0];
    if (tid < T2_H) {
        sm[tid] = -INFINITY;
        sl[tid] = 0.0f;
    }
    // Q.K^T roles (tc2's): score tile (st_r, st_c), k-part kp
    const int st_c = wp & 1, st_r = (wp >> 1) & 1, kp = wp >> 2;
    // softmax roles: head hh, its columns c0 .. c0 + 3
    const int hh = tid / T2_TPH, c0 = (tid % T2_TPH) * T2_CPT;
    // P.V roles: the warp's 16 heads (pr) and 128 dims (cbase); the lane's quad pair (rb, cb), j, hi
    const int pr = wp & 1, cbase = (wp >> 1) * 128;
    const int j = L & 3, hi = L >> 4, qp = (L >> 2) & 3, rb = qp & 1, cb = qp >> 1;
    const int ra = 8 * rb + (L & 1) + 4 * hi;   // the lane's accumulator rows ra, ra + 2 of the warp's 16
    float o[8][8];
#pragma unroll
    for (int g = 0; g < 8; ++g)
#pragma unroll
        for (int i = 0; i < 8; ++i) o[g][i] = 0.0f;
    sycl::uint4 pre[RPT];
    const auto fetch = [&](int i0) {
#pragma unroll
        for (int r = 0; r < RPT; ++r) {
            const int i = tid + 256 * r, rr = i / (KV / 8), c8 = i % (KV / 8);
            const int cell = i0 + rr < ns ? cl[i0 + rr] : -1;
            pre[r] = cell < 0 ? sycl::uint4(0u, 0u, 0u, 0u)
                     : q8
                         ? lat8_h8(lat8_rec(lat, KV, cell), KV, c8)
                         : ((const sycl::uint4 *)(lat + (size_t)KV * cell))[c8];
        }
    };
    if (ns > cb0) fetch(cb0);
    for (int i0 = cb0; i0 < ns; i0 += T2_C) {
        /* DPCT1118: SYCL group functions and algorithms must be encountered in converged control flow. You may need to adjust the code. */
        item_ct1.barrier(
            sycl::access::fence_space::local_space); // (the last tile's P.V has
                                                     // read srow and sp16)
#pragma unroll
        for (int r = 0; r < RPT; ++r) {
            const int i = tid + 256 * r, rr = i / (KV / 8), c8 = i % (KV / 8);
            *(sycl::uint4 *)(srow + rr * T2_LD + c8 * 8) = pre[r];
        }
        if (tid < T2_C) s_cell[tid] = i0 + tid < ns ? cl[i0 + tid] : -1;
        /* DPCT1118: SYCL group functions and algorithms must be encountered in converged control flow. You may need to adjust the code. */
        item_ct1.barrier(sycl::access::fence_space::local_space);
        if (i0 + T2_C < ns) fetch(i0 + T2_C);   // in flight while this tile computes
        {
            /* DPCT1135: Please check if joint_matrix implementations support the combination of data type and matrix shape type in the target hardware. */
            dpct::experimental::matrix::joint_matrix<
                dpct::experimental::matrix::accumulator, 16, 16, 16, float>
                sacc;
            sycl::ext::oneapi::experimental::matrix::joint_matrix_fill(
                sycl::ext::oneapi::this_work_item::get_sub_group(), sacc.get(),
                0.0f);
#pragma unroll
            for (int kk = 0; kk < T2_KW; kk += 16) {
                /* DPCT1135: Please check if joint_matrix implementations support the combination of data type and matrix shape type in the target hardware. */
                dpct::experimental::matrix::joint_matrix<
                    dpct::experimental::matrix::a, 16, 16, 16, sycl::half,
                    dpct::experimental::matrix::row_major>
                    fa;
                /* DPCT1135: Please check if joint_matrix implementations support the combination of data type and matrix shape type in the target hardware. */
                dpct::experimental::matrix::joint_matrix<
                    dpct::experimental::matrix::b, 16, 16, 16, sycl::half,
                    dpct::experimental::matrix::col_major>
                    fb;
                sycl::ext::oneapi::experimental::matrix::joint_matrix_load(
                    sycl::ext::oneapi::this_work_item::get_sub_group(),
                    fa.get(),
                    sycl::address_space_cast<
                        sycl::access::address_space::generic_space,
                        sycl::access::decorated::no, const sycl::half>(
                        sq + st_r * 16 * T2_LD + kp * T2_KW + kk),
                    T2_LD);
                sycl::ext::oneapi::experimental::matrix::joint_matrix_load(
                    sycl::ext::oneapi::this_work_item::get_sub_group(),
                    fb.get(),
                    sycl::address_space_cast<
                        sycl::access::address_space::generic_space,
                        sycl::access::decorated::no, const sycl::half>(
                        srow + st_c * 16 * T2_LD + kp * T2_KW + kk),
                    T2_LD);
                sycl::ext::oneapi::experimental::matrix::joint_matrix_mad(
                    sycl::ext::oneapi::this_work_item::get_sub_group(),
                    sacc.get(), fa.get(), fb.get(), sacc.get());
            }
            sycl::ext::oneapi::experimental::matrix::joint_matrix_store(
                sycl::ext::oneapi::this_work_item::get_sub_group(), sacc.get(),
                sycl::address_space_cast<
                    sycl::access::address_space::generic_space,
                    sycl::access::decorated::no, float>(
                    spart + kp * T2_H * T2_C + st_r * 16 * T2_C + st_c * 16),
                T2_C,
                sycl::ext::oneapi::experimental::matrix::layout::row_major);
        }
        /* DPCT1118: SYCL group functions and algorithms must be encountered in converged control flow. You may need to adjust the code. */
        item_ct1.barrier(sycl::access::fence_space::local_space);
        {
            float sv[T2_CPT];
            float mt = -INFINITY;
#pragma unroll
            for (int jj = 0; jj < T2_CPT; ++jj) {
                const int c = c0 + jj;
                const float v = spart[hh * T2_C + c] + spart[T2_H * T2_C + hh * T2_C + c];
                sv[jj] = s_cell[c] >= 0 ? v * scale : -INFINITY;
                mt = sycl::fmax(mt, sv[jj]);
            }
#pragma unroll
            /* DPCT1108: '__shfl_xor_sync' was migrated with the experimental feature masked sub_group function which may not be supported by all compilers or runtimes. You may need to adjust the code. */
            for (int x = T2_TPH / 2; x > 0; x >>= 1) mt = sycl::fmax(
                mt,
                dpct::experimental::permute_sub_group_by_xor(
                    0xffffffffu,
                    sycl::ext::oneapi::this_work_item::get_sub_group(), mt, x));
            const float mo = sm[hh], mn = sycl::fmax(mo, mt);
            float ps = 0.0f;
#pragma unroll
            for (int jj = 0; jj < T2_CPT; ++jj) {
                const float p =
                    sv[jj] > -INFINITY ? sycl::native::exp(sv[jj] - mn) : 0.0f;
                ps += p;
                sp16[hh * T2_CP + c0 + jj] =
                    sycl::vec<float, 1>(p)
                        .convert<sycl::half, sycl::rounding_mode::rte>()[0];
            }
#pragma unroll
            /* DPCT1108: '__shfl_xor_sync' was migrated with the experimental feature masked sub_group function which may not be supported by all compilers or runtimes. You may need to adjust the code. */
            for (int x = T2_TPH / 2; x > 0; x >>= 1) ps +=
                dpct::experimental::permute_sub_group_by_xor(
                    0xffffffffu,
                    sycl::ext::oneapi::this_work_item::get_sub_group(), ps, x);
            sycl::group_barrier(
                sycl::ext::oneapi::this_work_item::get_sub_group());
            if (tid % T2_TPH == 0) {
                const float corr =
                    mo > -INFINITY ? sycl::native::exp(mo - mn) : 0.0f;
                sl[hh] = sl[hh] * corr + ps;
                sm[hh] = mn;
                sc[hh] = corr;
            }
        }
        /* DPCT1118: SYCL group functions and algorithms must be encountered in converged control flow. You may need to adjust the code. */
        item_ct1.barrier(sycl::access::fence_space::local_space);
        // O = O * corr + P V: A = P's row (16 pr +) 8 rb + j + 4 hi, cells 4 st ..; B (.row) = the latent row 4 st + j,
        // dims cbase + 16 g + 8 cb + 4 hi ..
        {
            const float k0 = sc[pr * 16 + ra], k1 = sc[pr * 16 + ra + 2];
#pragma unroll
            for (int g = 0; g < 8; ++g)
#pragma unroll
                for (int i = 0; i < 8; ++i) o[g][i] *= ((i >> 1) & 1) ? k1 : k0;
#pragma unroll
            for (int st = 0; st < T2_C / 4; ++st) {
                const sycl::uint2 a =
                    *(const sycl::uint2 *)(sp16 +
                                           (pr * 16 + 8 * rb + j + 4 * hi) *
                                               T2_CP +
                                           4 * st);
#pragma unroll
                for (int g = 0; g < 8; ++g) {
                    const sycl::uint2 b = *(
                        const sycl::uint2 *)(srow + (4 * st + j) * T2_LD +
                                             cbase + 16 * g + 8 * cb + 4 * hi);
                    v7_mma884rr(o[g], a.x(), a.y(), b.x(), b.y());
                }
            }
        }
    }
    item_ct1.barrier(sycl::access::fence_space::local_space);
    if constexpr (SPLIT) {   // the split's partial: the context as summed (unnormalised), then each head's max and sum
#pragma unroll
        for (int x = 0; x < 2; ++x) {
            const int hl = pr * 16 + ra + 2 * x;
            float *orow =
                part +
                ((size_t)item_ct1.get_group(2) * n_head + h0 + hl) * (KV + 2) +
                cbase;
#pragma unroll
            for (int g = 0; g < 8; ++g)
#pragma unroll
                for (int i = 0; i < 8; i += 2) {
                    if (((i >> 1) & 1) != x) continue;
                    orow[16 * g + 8 * cb + (i & 4) + (L & 2)] = o[g][i];
                    orow[16 * g + 8 * cb + (i & 4) + (L & 2) + 1] = o[g][i + 1];
                }
        }
        if (tid < T2_H) {
            float *ph =
                part +
                ((size_t)item_ct1.get_group(2) * n_head + h0 + tid) * (KV + 2);
            ph[KV] = sm[tid];
            ph[KV + 1] = sl[tid];
        }
    } else {
#pragma unroll
        for (int x = 0; x < 2; ++x) {
            const int hl = pr * 16 + ra + 2 * x;
            const float Ls = sl[hl];
            const float inv = Ls > 0.0f ? 1.0f / Ls : 0.0f;
            float* orow = ctx + ((size_t) t * n_head + h0 + hl) * KV + cbase;
#pragma unroll
            for (int g = 0; g < 8; ++g)
#pragma unroll
                for (int i = 0; i < 8; i += 2) {
                    if (((i >> 1) & 1) != x) continue;
                    *(sycl::float2 *)(orow + 16 * g + 8 * cb + (i & 4) +
                                      (L & 2)) =
                        sycl::float2(o[g][i] * inv, o[g][i + 1] * inv);
                }
        }
    }
#endif
}

// mla_decode_v70's merge of its splits' partials: a block per (head, 128 columns), the splits' weights once into shared
// memory (exp(m_split - M)), then one coalesced pass over the splits' rows; ctx = sum w O / sum w l
__dpct_inline__ void mla_dec_combine_kernel(const float *__restrict__ part,
                                            int n_split, int n_head,
                                            float *__restrict__ ctx) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    constexpr int KV = 512;
    auto &s_w = *sycl::ext::oneapi::group_local_memory_for_overwrite<float[64]>(
        sycl::ext::oneapi::this_work_item::get_work_group<3>());
    auto &s_L = *sycl::ext::oneapi::group_local_memory_for_overwrite<float>(
        sycl::ext::oneapi::this_work_item::get_work_group<3>());
    const int h = item_ct1.get_group(2), tid = item_ct1.get_local_id(2);
    const size_t st = (size_t) n_head * (KV + 2);
    const float* ph = part + (size_t) h * (KV + 2);
    if (tid < 32) {
        float M = -INFINITY;
#pragma unroll
        for (int b = tid; b < n_split; b += 32)
            M = sycl::fmax(M, ph[b * st + KV]);
#pragma unroll
        /* DPCT1108: '__shfl_xor_sync' was migrated with the experimental feature masked sub_group function which may not be supported by all compilers or runtimes. You may need to adjust the code. */
        for (int o = 16; o > 0; o >>= 1) M = sycl::fmax(
            M, dpct::experimental::permute_sub_group_by_xor(
                   0xffffffffu,
                   sycl::ext::oneapi::this_work_item::get_sub_group(), M, o));
        float Lsum = 0.0f;
        for (int b = tid; b < n_split; b += 32) {
            const float mb = ph[b * st + KV];
            const float w = mb == -INFINITY ? 0.0f : sycl::native::exp(mb - M);
            s_w[b] = w;
            Lsum += w * ph[b * st + KV + 1];
        }
#pragma unroll
        /* DPCT1108: '__shfl_xor_sync' was migrated with the experimental feature masked sub_group function which may not be supported by all compilers or runtimes. You may need to adjust the code. */
        for (int o = 16; o > 0; o >>= 1) Lsum +=
            dpct::experimental::permute_sub_group_by_xor(
                0xffffffffu, sycl::ext::oneapi::this_work_item::get_sub_group(),
                Lsum, o);
        if (tid == 0) s_L = Lsum;
    }
    item_ct1.barrier(sycl::access::fence_space::local_space);
    const float invL = s_L > 0.0f ? 1.0f / s_L : 0.0f;
    const int c = item_ct1.get_group(1) * 128 + tid;
    float acc = 0.0f;
#pragma unroll 8
    for (int b = 0; b < n_split; ++b) acc += s_w[b] * ph[b * st + c];
    ctx[(size_t) KV * h + c] = acc * invL;
}

// the batched rows' v70 attention (glmf's mla_attend_rows on Volta): a row's partial slots, as glm_fast's MLA_NC, so
// the rows' partials buffer (mla_rows_part_floats) is this kernel's own
constexpr int kV7NC = 16;
// a row's cells a slot: whole 32-cell tiles, at most kV7NC slots - a function of the row's cell count alone, so a row's
// sums are the same whichever rows share its launch (mla_cblk's rule, the v70 tile instead of the mma chunk)
__dpct_inline__ int v7_rblk(int n_sel) {
    const int tiles = (n_sel + T2_C - 1) / T2_C;
    return T2_C *
           sycl::max(
               1,
               (tiles + kV7NC - 1) /
                   kV7NC); // (the CUDA max: std::max miscompiles on the device)
}
// a launch's rows, as glm_fast's MlaToks: each row's own cell count, latent cache and selected cells (rows of different
// conversations: a streamed layer's slot rows)
constexpr int kV7RTok = 8;   // as glmf::kMlaTokMax
struct MlaV7Rows {
    int n_sel[kV7RTok];
    const uint16_t* lat[kV7RTok];
    const int* cells[kV7RTok];
};
// mla_attn_v70_kernel<true>'s arithmetic with the row axis of glm_fast's mla_split_mma_kernel: a block (slot, 32 heads,
// row) over that row's cells [blockIdx.x * rblk, + rblk), its partial to part[(row * kV7NC + slot)][head] (the rows'
// layout glm_fast.cu merges), merged by mla_dec_combine_rows_v70 below
/* DPCT1110: The total declared local variable size in device function mla_attn_rows_v70_kernel exceeds 128 bytes and may cause high register pressure. Consult with your hardware vendor to find the total register size available and adjust the code, or use smaller sub-group size to avoid high register pressure. */
__dpct_inline__ void mla_attn_rows_v70_kernel(const float *__restrict__ q_abs,
                                              int64_t q_stride, MlaV7Rows rt,
                                              int n_head, float scale,
                                              float *__restrict__ part, bool q8,
                                              uint8_t *dpct_local) {
#if defined(DPCT_COMPATIBILITY_TEMP) && DPCT_COMPATIBILITY_TEMP < 700
    // Pascal (sm_6x): no tensor cores - the rows' v70 path runs on Volta only
#else
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();

    constexpr int KV = 512, RPT = T2_C * (KV / 8) / 256;   // a tile's 16-byte row pieces a thread
    static_assert(T2_H == 32 && T2_C == 32 && T2_KP == 2 && T2_TPH == 8 && T2_CPT == 4, "the v70 roles assume tc2's tiles");
    auto v7_sm = (unsigned char *)dpct_local;
    sycl::half *sq = (sycl::half *)v7_sm;                   // T2_H x T2_LD
    sycl::half *srow = sq + T2_H * T2_LD;                   // T2_C x T2_LD
    float* spart = (float*) (srow + T2_C * T2_LD);          // T2_KP x T2_H x T2_C
    sycl::half *sp16 =
        (sycl::half *)(spart + T2_KP * T2_H * T2_C);        // T2_H x T2_CP
    float* sm = (float*) (sp16 + T2_H * T2_CP);             // T2_H max
    float* sl = sm + T2_H;                                  // T2_H sums
    float* sc = sl + T2_H;                                  // T2_H this tile's rescale
    auto &s_cell =
        *sycl::ext::oneapi::group_local_memory_for_overwrite<int[T2_C]>(
            sycl::ext::oneapi::this_work_item::get_work_group<3>());
    const int tk = item_ct1.get_group(0), h0 = item_ct1.get_group(1) * T2_H,
              tid = item_ct1.get_local_id(2), wp = tid >> 5, L = tid & 31;
    const int n_sel = rt.n_sel[tk], cblk = v7_rblk(n_sel);
    // the cells [cb0, ns) of this row: the slot's
    const int cb0 = item_ct1.get_group(2) * cblk;
    if (cb0 >= n_sel) return;   // (an empty slot: the combine reads only this row's n_chunks slots)
    const int ns = sycl::min(n_sel, cb0 + cblk);
    const int* cl = rt.cells[tk];
    const uint16_t* lat = rt.lat[tk];
    const float* qa = q_abs + (size_t) tk * q_stride + (size_t) h0 * KV;
#pragma unroll
    for (int i = tid; i < T2_H * KV; i += 256) sq[(i / KV) * T2_LD + i % KV] =
        sycl::vec<float, 1>(qa[i])
            .convert<sycl::half, sycl::rounding_mode::rte>()[0];
    if (tid < T2_H) {
        sm[tid] = -INFINITY;
        sl[tid] = 0.0f;
    }
    // Q.K^T roles (tc2's): score tile (st_r, st_c), k-part kp
    const int st_c = wp & 1, st_r = (wp >> 1) & 1, kp = wp >> 2;
    // softmax roles: head hh, its columns c0 .. c0 + 3
    const int hh = tid / T2_TPH, c0 = (tid % T2_TPH) * T2_CPT;
    // P.V roles: the warp's 16 heads (pr) and 128 dims (cbase); the lane's quad pair (rb, cb), j, hi
    const int pr = wp & 1, cbase = (wp >> 1) * 128;
    const int j = L & 3, hi = L >> 4, qp = (L >> 2) & 3, rb = qp & 1, cb = qp >> 1;
    const int ra = 8 * rb + (L & 1) + 4 * hi;   // the lane's accumulator rows ra, ra + 2 of the warp's 16
    float o[8][8];
#pragma unroll
    for (int g = 0; g < 8; ++g)
#pragma unroll
        for (int i = 0; i < 8; ++i) o[g][i] = 0.0f;
    sycl::uint4 pre[RPT];
    const auto fetch = [&](int i0) {
#pragma unroll
        for (int r = 0; r < RPT; ++r) {
            const int i = tid + 256 * r, rr = i / (KV / 8), c8 = i % (KV / 8);
            const int cell = i0 + rr < ns ? cl[i0 + rr] : -1;
            pre[r] = cell < 0 ? sycl::uint4(0u, 0u, 0u, 0u)
                     : q8
                         ? lat8_h8(lat8_rec(lat, KV, cell), KV, c8)
                         : ((const sycl::uint4 *)(lat + (size_t)KV * cell))[c8];
        }
    };
    if (ns > cb0) fetch(cb0);
    for (int i0 = cb0; i0 < ns; i0 += T2_C) {
        /* DPCT1118: SYCL group functions and algorithms must be encountered in converged control flow. You may need to adjust the code. */
        /* DPCT1065: Consider replacing sycl::nd_item::barrier() with sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better performance if there is no access to global memory. */
        item_ct1.barrier(); // (the last tile's P.V has read srow and sp16)
#pragma unroll
        for (int r = 0; r < RPT; ++r) {
            const int i = tid + 256 * r, rr = i / (KV / 8), c8 = i % (KV / 8);
            *(sycl::uint4 *)(srow + rr * T2_LD + c8 * 8) = pre[r];
        }
        if (tid < T2_C) s_cell[tid] = i0 + tid < ns ? cl[i0 + tid] : -1;
        /* DPCT1118: SYCL group functions and algorithms must be encountered in converged control flow. You may need to adjust the code. */
        /* DPCT1065: Consider replacing sycl::nd_item::barrier() with sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better performance if there is no access to global memory. */
        item_ct1.barrier();
        if (i0 + T2_C < ns) fetch(i0 + T2_C);   // in flight while this tile computes
        {
            /* DPCT1135: Please check if joint_matrix implementations support the combination of data type and matrix shape type in the target hardware. */
            dpct::experimental::matrix::joint_matrix<
                dpct::experimental::matrix::accumulator, 16, 16, 16, float>
                sacc;
            sycl::ext::oneapi::experimental::matrix::joint_matrix_fill(
                sycl::ext::oneapi::this_work_item::get_sub_group(), sacc.get(),
                0.0f);
#pragma unroll
            for (int kk = 0; kk < T2_KW; kk += 16) {
                /* DPCT1135: Please check if joint_matrix implementations support the combination of data type and matrix shape type in the target hardware. */
                dpct::experimental::matrix::joint_matrix<
                    dpct::experimental::matrix::a, 16, 16, 16, sycl::half,
                    dpct::experimental::matrix::row_major>
                    fa;
                /* DPCT1135: Please check if joint_matrix implementations support the combination of data type and matrix shape type in the target hardware. */
                dpct::experimental::matrix::joint_matrix<
                    dpct::experimental::matrix::b, 16, 16, 16, sycl::half,
                    dpct::experimental::matrix::col_major>
                    fb;
                sycl::ext::oneapi::experimental::matrix::joint_matrix_load(
                    sycl::ext::oneapi::this_work_item::get_sub_group(),
                    fa.get(),
                    sycl::address_space_cast<
                        sycl::access::address_space::generic_space,
                        sycl::access::decorated::no, const sycl::half>(
                        sq + st_r * 16 * T2_LD + kp * T2_KW + kk),
                    T2_LD);
                sycl::ext::oneapi::experimental::matrix::joint_matrix_load(
                    sycl::ext::oneapi::this_work_item::get_sub_group(),
                    fb.get(),
                    sycl::address_space_cast<
                        sycl::access::address_space::generic_space,
                        sycl::access::decorated::no, const sycl::half>(
                        srow + st_c * 16 * T2_LD + kp * T2_KW + kk),
                    T2_LD);
                sycl::ext::oneapi::experimental::matrix::joint_matrix_mad(
                    sycl::ext::oneapi::this_work_item::get_sub_group(),
                    sacc.get(), fa.get(), fb.get(), sacc.get());
            }
            sycl::ext::oneapi::experimental::matrix::joint_matrix_store(
                sycl::ext::oneapi::this_work_item::get_sub_group(), sacc.get(),
                sycl::address_space_cast<
                    sycl::access::address_space::generic_space,
                    sycl::access::decorated::no, float>(
                    spart + kp * T2_H * T2_C + st_r * 16 * T2_C + st_c * 16),
                T2_C,
                sycl::ext::oneapi::experimental::matrix::layout::row_major);
        }
        /* DPCT1118: SYCL group functions and algorithms must be encountered in converged control flow. You may need to adjust the code. */
        /* DPCT1065: Consider replacing sycl::nd_item::barrier() with sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better performance if there is no access to global memory. */
        item_ct1.barrier();
        {
            float sv[T2_CPT];
            float mt = -INFINITY;
#pragma unroll
            for (int jj = 0; jj < T2_CPT; ++jj) {
                const int c = c0 + jj;
                const float v = spart[hh * T2_C + c] + spart[T2_H * T2_C + hh * T2_C + c];
                sv[jj] = s_cell[c] >= 0 ? v * scale : -INFINITY;
                mt = sycl::fmax(mt, sv[jj]);
            }
#pragma unroll
            /* DPCT1108: '__shfl_xor_sync' was migrated with the experimental feature masked sub_group function which may not be supported by all compilers or runtimes. You may need to adjust the code. */
            for (int x = T2_TPH / 2; x > 0; x >>= 1) mt = sycl::fmax(
                mt,
                dpct::experimental::permute_sub_group_by_xor(
                    0xffffffffu,
                    sycl::ext::oneapi::this_work_item::get_sub_group(), mt, x));
            const float mo = sm[hh], mn = sycl::fmax(mo, mt);
            float ps = 0.0f;
#pragma unroll
            for (int jj = 0; jj < T2_CPT; ++jj) {
                const float p =
                    sv[jj] > -INFINITY ? sycl::native::exp(sv[jj] - mn) : 0.0f;
                ps += p;
                sp16[hh * T2_CP + c0 + jj] =
                    sycl::vec<float, 1>(p)
                        .convert<sycl::half, sycl::rounding_mode::rte>()[0];
            }
#pragma unroll
            /* DPCT1108: '__shfl_xor_sync' was migrated with the experimental feature masked sub_group function which may not be supported by all compilers or runtimes. You may need to adjust the code. */
            for (int x = T2_TPH / 2; x > 0; x >>= 1) ps +=
                dpct::experimental::permute_sub_group_by_xor(
                    0xffffffffu,
                    sycl::ext::oneapi::this_work_item::get_sub_group(), ps, x);
            sycl::group_barrier(
                sycl::ext::oneapi::this_work_item::get_sub_group());
            if (tid % T2_TPH == 0) {
                const float corr =
                    mo > -INFINITY ? sycl::native::exp(mo - mn) : 0.0f;
                sl[hh] = sl[hh] * corr + ps;
                sm[hh] = mn;
                sc[hh] = corr;
            }
        }
        /* DPCT1118: SYCL group functions and algorithms must be encountered in converged control flow. You may need to adjust the code. */
        /* DPCT1065: Consider replacing sycl::nd_item::barrier() with sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better performance if there is no access to global memory. */
        item_ct1.barrier();
        // O = O * corr + P V: A = P's row (16 pr +) 8 rb + j + 4 hi, cells 4 st ..; B (.row) = the latent row 4 st + j,
        // dims cbase + 16 g + 8 cb + 4 hi ..
        {
            const float k0 = sc[pr * 16 + ra], k1 = sc[pr * 16 + ra + 2];
#pragma unroll
            for (int g = 0; g < 8; ++g)
#pragma unroll
                for (int i = 0; i < 8; ++i) o[g][i] *= ((i >> 1) & 1) ? k1 : k0;
#pragma unroll
            for (int st = 0; st < T2_C / 4; ++st) {
                const sycl::uint2 a =
                    *(const sycl::uint2 *)(sp16 +
                                           (pr * 16 + 8 * rb + j + 4 * hi) *
                                               T2_CP +
                                           4 * st);
#pragma unroll
                for (int g = 0; g < 8; ++g) {
                    const sycl::uint2 b = *(
                        const sycl::uint2 *)(srow + (4 * st + j) * T2_LD +
                                             cbase + 16 * g + 8 * cb + 4 * hi);
                    v7_mma884rr(o[g], a.x(), a.y(), b.x(), b.y());
                }
            }
        }
    }
    /* DPCT1065: Consider replacing sycl::nd_item::barrier() with sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better performance if there is no access to global memory. */
    item_ct1.barrier();
    // the slot's partial: the context as summed (unnormalised), then each head's max and sum - part's rows layout
    // (row * kV7NC + slot) * n_head + head, as glm_fast's mla_split_mma_kernel writes it
#pragma unroll
    for (int x = 0; x < 2; ++x) {
        const int hl = pr * 16 + ra + 2 * x;
        float *orow =
            part +
            (((size_t)tk * kV7NC + item_ct1.get_group(2)) * n_head + h0 + hl) *
                (KV + 2) +
            cbase;
#pragma unroll
        for (int g = 0; g < 8; ++g)
#pragma unroll
            for (int i = 0; i < 8; i += 2) {
                if (((i >> 1) & 1) != x) continue;
                orow[16 * g + 8 * cb + (i & 4) + (L & 2)] = o[g][i];
                orow[16 * g + 8 * cb + (i & 4) + (L & 2) + 1] = o[g][i + 1];
            }
    }
    if (tid < T2_H) {
        float *ph =
            part +
            (((size_t)tk * kV7NC + item_ct1.get_group(2)) * n_head + h0 + tid) *
                (KV + 2);
        ph[KV] = sm[tid];
        ph[KV + 1] = sl[tid];
    }
#endif
}

// the rows' merge (mla_dec_combine_kernel with the row axis): a block per (head, 128 columns, row), this row's
// slots' weights once into shared memory, then one coalesced pass over them; ctx = sum w O / sum w l
__dpct_inline__ void mla_dec_combine_rows_v70(const float *__restrict__ part,
                                              MlaV7Rows rt, int n_head,
                                              float *__restrict__ ctx,
                                              int64_t ctx_stride) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    constexpr int KV = 512;
    auto &s_w = *sycl::ext::oneapi::group_local_memory_for_overwrite<float[64]>(
        sycl::ext::oneapi::this_work_item::get_work_group<3>());
    auto &s_L = *sycl::ext::oneapi::group_local_memory_for_overwrite<float>(
        sycl::ext::oneapi::this_work_item::get_work_group<3>());
    const int h = item_ct1.get_group(2), tk = item_ct1.get_group(0),
              tid = item_ct1.get_local_id(2);
    const int n_split = (rt.n_sel[tk] + v7_rblk(rt.n_sel[tk]) - 1) / v7_rblk(rt.n_sel[tk]);
    const size_t st = (size_t) n_head * (KV + 2);
    const float* ph = part + (size_t) tk * kV7NC * st + (size_t) h * (KV + 2);
    if (tid < 32) {
        float M = -INFINITY;
#pragma unroll
        for (int b = tid; b < n_split; b += 32)
            M = sycl::fmax(M, ph[b * st + KV]);
#pragma unroll
        /* DPCT1108: '__shfl_xor_sync' was migrated with the experimental feature masked sub_group function which may not be supported by all compilers or runtimes. You may need to adjust the code. */
        for (int o = 16; o > 0; o >>= 1) M = sycl::fmax(
            M, dpct::experimental::permute_sub_group_by_xor(
                   0xffffffffu,
                   sycl::ext::oneapi::this_work_item::get_sub_group(), M, o));
        float Lsum = 0.0f;
        for (int b = tid; b < n_split; b += 32) {
            const float mb = ph[b * st + KV];
            const float w = mb == -INFINITY ? 0.0f : sycl::native::exp(mb - M);
            s_w[b] = w;
            Lsum += w * ph[b * st + KV + 1];
        }
#pragma unroll
        /* DPCT1108: '__shfl_xor_sync' was migrated with the experimental feature masked sub_group function which may not be supported by all compilers or runtimes. You may need to adjust the code. */
        for (int o = 16; o > 0; o >>= 1) Lsum +=
            dpct::experimental::permute_sub_group_by_xor(
                0xffffffffu, sycl::ext::oneapi::this_work_item::get_sub_group(),
                Lsum, o);
        if (tid == 0) s_L = Lsum;
    }
    /* DPCT1065: Consider replacing sycl::nd_item::barrier() with sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better performance if there is no access to global memory. */
    item_ct1.barrier();
    const float invL = s_L > 0.0f ? 1.0f / s_L : 0.0f;
    const int c = item_ct1.get_group(1) * 128 + tid;
    float acc = 0.0f;
#pragma unroll 8
    for (int b = 0; b < n_split; ++b) acc += s_w[b] * ph[b * st + c];
    ctx[(size_t) tk * ctx_stride + (size_t) KV * h + c] = acc * invL;
}

// The same tensor-core attention with the context O in the wmma accumulator registers (four 16-wide column tiles a
// warp) instead of shared memory: 58368 bytes a block, so Turing (64 KB) runs it - by @dummerjindabin (#10).  The
// per-chunk rescale multiplies the fragments' elements by their rows, which assumes the sm_75+ accumulator layout
// (lane l holds rows l/4 and l/4 + 8); Volta's differs (a V100 measured rel L2 0.8-7.9 against the F32 kernel), so
// mla_attn picks it only where the shared-memory kernel does not fit, or with MAYA_GLM_PREFILL_ATTN=tcreg.
constexpr size_t kTcRegSmem = (size_t) TC_HG * 512 * 2 + (size_t) TC_CH * 512 * 2 +
                              (size_t) 4 * TC_HG * TC_CH * 4 + (size_t) TC_HG * TC_CH * 2;
/* DPCT1110: The total declared local variable size in device function mla_attn_tc_reg_kernel exceeds 128 bytes and may cause high register pressure. Consult with your hardware vendor to find the total register size available and adjust the code, or use smaller sub-group size to avoid high register pressure. */
__dpct_inline__ void mla_attn_tc_reg_kernel(
    const float *__restrict__ q_abs, const uint16_t *__restrict__ lat,
    const int *__restrict__ cells_all, const int *__restrict__ n_sel_arr,
    int n_sel_max, int n_head, float scale, float *__restrict__ ctx, bool q8,
    uint8_t *dpct_local) {
#if defined(DPCT_COMPATIBILITY_TEMP) && DPCT_COMPATIBILITY_TEMP < 700
    // Pascal (sm_6x): no tensor cores - never picked there (it needs sm_75's fragment layout)
#else
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();

    constexpr int KV = 512;
    auto tc_sm = (unsigned char *)dpct_local;
    sycl::half *sQ = (sycl::half *)tc_sm;                // TC_HG x KV
    sycl::half *sL = sQ + TC_HG * KV;                    // TC_CH x KV
    float* sPart = (float*) (sL + TC_CH * KV);           // 4 x TC_HG x TC_CH: the scores' K quarters
    sycl::half *sP =
        (sycl::half *)(sPart + 4 * TC_HG * TC_CH); // TC_HG x TC_CH: exp(s - m)
    auto &s_m =
        *sycl::ext::oneapi::group_local_memory_for_overwrite<float[TC_HG]>(
            sycl::ext::oneapi::this_work_item::get_work_group<3>());
    auto &s_l =
        *sycl::ext::oneapi::group_local_memory_for_overwrite<float[TC_HG]>(
            sycl::ext::oneapi::this_work_item::get_work_group<3>());
    auto &s_sc =
        *sycl::ext::oneapi::group_local_memory_for_overwrite<float[TC_HG]>(
            sycl::ext::oneapi::this_work_item::get_work_group<3>());
    auto &s_cell =
        *sycl::ext::oneapi::group_local_memory_for_overwrite<int[TC_CH]>(
            sycl::ext::oneapi::this_work_item::get_work_group<3>());
    const int t = item_ct1.get_group(2), h0 = item_ct1.get_group(1) * TC_HG,
              tid = item_ct1.get_local_id(2), warp = tid >> 5, lane = tid & 31;
    const int ns = n_sel_arr[t];
    const int* cl = cells_all + (size_t) t * n_sel_max;
    const float* qa = q_abs + ((size_t) t * n_head + h0) * KV;
#pragma unroll
    for (int i = tid; i < TC_HG * KV; i += item_ct1.get_local_range(2))
        sQ[i] = sycl::vec<float, 1>(qa[i])
                    .convert<sycl::half, sycl::rounding_mode::automatic>()[0];
    // the context O: four 16-wide column tiles a warp, held in registers for the whole cell walk
    constexpr int TC_OT = KV / 16 / 8;
    /* DPCT1135: Please check if joint_matrix implementations support the combination of data type and matrix shape type in the target hardware. */
    dpct::experimental::matrix::joint_matrix<
        dpct::experimental::matrix::accumulator, 16, 16, 16, float>
        accO[TC_OT];
#pragma unroll
    for (int j = 0; j < TC_OT; ++j)
        sycl::ext::oneapi::experimental::matrix::joint_matrix_fill(
            sycl::ext::oneapi::this_work_item::get_sub_group(), accO[j].get(),
            0.0f);
    if (tid < TC_HG) {
        s_m[tid] = -INFINITY;
        s_l[tid] = 0.0f;
    }
    // a chunk's latent rows travel through registers (32 rows x 64 uint4 = 8 a thread): the next chunk's loads are
    // issued before this chunk's arithmetic, so they arrive while it runs
    constexpr int PRE = TC_CH * (KV / 8) / 256;
    sycl::uint4 pre[PRE];
    const auto issue = [&](int c0) {
#pragma unroll
        for (int k = 0; k < PRE; ++k) {
            const int i = tid + k * 256, s = i / (KV / 8), c8 = i - s * (KV / 8);
            const int cell = c0 + s < ns ? cl[c0 + s] : -1;
            pre[k] = cell < 0 ? sycl::uint4(0u, 0u, 0u, 0u)
                     : q8
                         ? lat8_h8(lat8_rec(lat, KV, cell), KV, c8)
                         : ((const sycl::uint4 *)(lat + (size_t)KV * cell))[c8];
        }
    };
    issue(0);
    for (int s0 = 0; s0 < ns; s0 += TC_CH) {
        /* DPCT1118: SYCL group functions and algorithms must be encountered in converged control flow. You may need to adjust the code. */
        /* DPCT1065: Consider replacing sycl::nd_item::barrier() with sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better performance if there is no access to global memory. */
        item_ct1.barrier(); // the previous chunk's product has read sL and sP
        if (tid < TC_CH) s_cell[tid] = s0 + tid < ns ? cl[s0 + tid] : -1;
#pragma unroll
        for (int k = 0; k < PRE; ++k) {
            const int i = tid + k * 256, s = i / (KV / 8), c8 = i - s * (KV / 8);
            ((sycl::uint4 *)(sL + s * KV))[c8] = pre[k];
        }
        if (s0 + TC_CH < ns) issue(s0 + TC_CH);
        /* DPCT1118: SYCL group functions and algorithms must be encountered in converged control flow. You may need to adjust the code. */
        /* DPCT1065: Consider replacing sycl::nd_item::barrier() with sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better performance if there is no access to global memory. */
        item_ct1.barrier();
        {
            const int n0 = (warp & 1) * 16, kq = (warp >> 1) * (KV / 4);
            /* DPCT1135: Please check if joint_matrix implementations support the combination of data type and matrix shape type in the target hardware. */
            dpct::experimental::matrix::joint_matrix<
                dpct::experimental::matrix::accumulator, 16, 16, 16, float>
                acc;
            sycl::ext::oneapi::experimental::matrix::joint_matrix_fill(
                sycl::ext::oneapi::this_work_item::get_sub_group(), acc.get(),
                0.0f);
#pragma unroll
            for (int k = 0; k < KV / 4; k += 16) {
                /* DPCT1135: Please check if joint_matrix implementations support the combination of data type and matrix shape type in the target hardware. */
                dpct::experimental::matrix::joint_matrix<
                    dpct::experimental::matrix::a, 16, 16, 16, sycl::half,
                    dpct::experimental::matrix::row_major>
                    a;
                /* DPCT1135: Please check if joint_matrix implementations support the combination of data type and matrix shape type in the target hardware. */
                dpct::experimental::matrix::joint_matrix<
                    dpct::experimental::matrix::b, 16, 16, 16, sycl::half,
                    dpct::experimental::matrix::col_major>
                    b;
                sycl::ext::oneapi::experimental::matrix::joint_matrix_load(
                    sycl::ext::oneapi::this_work_item::get_sub_group(), a.get(),
                    sycl::address_space_cast<
                        sycl::access::address_space::generic_space,
                        sycl::access::decorated::no, const sycl::half>(sQ + kq +
                                                                       k),
                    KV);
                sycl::ext::oneapi::experimental::matrix::joint_matrix_load(
                    sycl::ext::oneapi::this_work_item::get_sub_group(), b.get(),
                    sycl::address_space_cast<
                        sycl::access::address_space::generic_space,
                        sycl::access::decorated::no, const sycl::half>(
                        sL + (size_t)n0 * KV + kq + k),
                    KV);
                sycl::ext::oneapi::experimental::matrix::joint_matrix_mad(
                    sycl::ext::oneapi::this_work_item::get_sub_group(),
                    acc.get(), a.get(), b.get(), acc.get());
            }
            sycl::ext::oneapi::experimental::matrix::joint_matrix_store(
                sycl::ext::oneapi::this_work_item::get_sub_group(), acc.get(),
                sycl::address_space_cast<
                    sycl::access::address_space::generic_space,
                    sycl::access::decorated::no, float>(
                    sPart + (warp >> 1) * TC_HG * TC_CH + n0),
                TC_CH,
                sycl::ext::oneapi::experimental::matrix::layout::row_major);
        }
        /* DPCT1118: SYCL group functions and algorithms must be encountered in converged control flow. You may need to adjust the code. */
        /* DPCT1065: Consider replacing sycl::nd_item::barrier() with sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better performance if there is no access to global memory. */
        item_ct1.barrier();
#pragma unroll
        for (int hh = 0; hh < 2; ++hh) {
            const int h = 2 * warp + hh;
            float v = 0.0f;
#pragma unroll
            for (int q = 0; q < 4; ++q) v += sPart[q * TC_HG * TC_CH + h * TC_CH + lane];
            v = s_cell[lane] >= 0 ? v * scale : -INFINITY;
            const float m_old = s_m[h];
            const float m_new = sycl::fmax(m_old, warp_max(v));
            const float e =
                (v == -INFINITY) ? 0.0f : sycl::native::exp(v - m_new);
            const float l = warp_sum(e);
            sP[h * TC_CH + lane] =
                sycl::vec<float, 1>(e)
                    .convert<sycl::half, sycl::rounding_mode::automatic>()[0];
            if (lane == 0) {
                const float sc = (m_old == -INFINITY)
                                     ? 0.0f
                                     : sycl::native::exp(m_old - m_new);
                s_sc[h] = sc;
                s_l[h] = s_l[h] * sc + l;
                s_m[h] = m_new;
            }
        }
        /* DPCT1118: SYCL group functions and algorithms must be encountered in converged control flow. You may need to adjust the code. */
        /* DPCT1065: Consider replacing sycl::nd_item::barrier() with sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better performance if there is no access to global memory. */
        item_ct1.barrier();
        // rescale the register context by this chunk's factor: lane l holds rows (l>>2) and (l>>2)+8
        {
            const int grp = lane >> 2;
            const float lo = s_sc[grp], hi = s_sc[grp + 8];
#pragma unroll
            for (int j = 0; j < TC_OT; ++j) {
                float* x = accO[j].x;
                x[0] *= lo; x[1] *= lo; x[4] *= lo; x[5] *= lo;
                x[2] *= hi; x[3] *= hi; x[6] *= hi; x[7] *= hi;
            }
        }
        {
            /* DPCT1135: Please check if joint_matrix implementations support the combination of data type and matrix shape type in the target hardware. */
            dpct::experimental::matrix::joint_matrix<
                dpct::experimental::matrix::a, 16, 16, 16, sycl::half,
                dpct::experimental::matrix::row_major>
                a0, a1;
            sycl::ext::oneapi::experimental::matrix::joint_matrix_load(
                sycl::ext::oneapi::this_work_item::get_sub_group(), a0.get(),
                sycl::address_space_cast<
                    sycl::access::address_space::generic_space,
                    sycl::access::decorated::no, const sycl::half>(sP),
                TC_CH);
            sycl::ext::oneapi::experimental::matrix::joint_matrix_load(
                sycl::ext::oneapi::this_work_item::get_sub_group(), a1.get(),
                sycl::address_space_cast<
                    sycl::access::address_space::generic_space,
                    sycl::access::decorated::no, const sycl::half>(sP + 16),
                TC_CH);
#pragma unroll
            for (int j = 0; j < TC_OT; ++j) {
                const int c0 = (warp * TC_OT + j) * 16;
                /* DPCT1135: Please check if joint_matrix implementations support the combination of data type and matrix shape type in the target hardware. */
                dpct::experimental::matrix::joint_matrix<
                    dpct::experimental::matrix::b, 16, 16, 16, sycl::half,
                    dpct::experimental::matrix::row_major>
                    b0, b1;
                sycl::ext::oneapi::experimental::matrix::joint_matrix_load(
                    sycl::ext::oneapi::this_work_item::get_sub_group(),
                    b0.get(),
                    sycl::address_space_cast<
                        sycl::access::address_space::generic_space,
                        sycl::access::decorated::no, const sycl::half>(sL + c0),
                    KV);
                sycl::ext::oneapi::experimental::matrix::joint_matrix_load(
                    sycl::ext::oneapi::this_work_item::get_sub_group(),
                    b1.get(),
                    sycl::address_space_cast<
                        sycl::access::address_space::generic_space,
                        sycl::access::decorated::no, const sycl::half>(
                        sL + 16 * KV + c0),
                    KV);
                sycl::ext::oneapi::experimental::matrix::joint_matrix_mad(
                    sycl::ext::oneapi::this_work_item::get_sub_group(),
                    accO[j].get(), a0.get(), b0.get(), accO[j].get());
                sycl::ext::oneapi::experimental::matrix::joint_matrix_mad(
                    sycl::ext::oneapi::this_work_item::get_sub_group(),
                    accO[j].get(), a1.get(), b1.get(), accO[j].get());
            }
        }
    }
    float* o = ctx + ((size_t) t * n_head + h0) * KV;
#pragma unroll
    for (int j = 0; j < TC_OT; ++j) {
        const int c0 = (warp * TC_OT + j) * 16;
        sycl::ext::oneapi::experimental::matrix::joint_matrix_store(
            sycl::ext::oneapi::this_work_item::get_sub_group(), accO[j].get(),
            sycl::address_space_cast<sycl::access::address_space::generic_space,
                                     sycl::access::decorated::no, float>(o +
                                                                         c0),
            KV, sycl::ext::oneapi::experimental::matrix::layout::row_major);
    }
    /* DPCT1065: Consider replacing sycl::nd_item::barrier() with sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better performance if there is no access to global memory. */
    item_ct1.barrier(); // every warp's tiles must be in ctx before the row
                        // normalization reads them
    for (int i = tid; i < TC_HG * KV; i += item_ct1.get_local_range(2)) {
        const float L = s_l[i / KV];
        o[i] = L > 0.0f ? o[i] / L : 0.0f;
    }
#endif
}

// Auto generated SYCL kernel wrapper used to migration kernel function pointer.
void mla_attn_tc_reg_kernel_wrapper(const float *__restrict q_abs,
                                    const uint16_t *__restrict lat,
                                    const int *__restrict cells_all,
                                    const int *__restrict n_sel_arr,
                                    int n_sel_max, int n_head, float scale,
                                    float *__restrict ctx, bool q8) {
    sycl::queue queue = *dpct::kernel_launcher::_que;
    unsigned int localMemSize = dpct::kernel_launcher::_local_mem_size;
    sycl::nd_range<3> nr = dpct::kernel_launcher::_nr;

    auto exp_props = sycl::ext::oneapi::experimental::properties{
        sycl::ext::oneapi::experimental::use_root_sync};
    dpct::has_capability_or_fail(queue.get_device(), {sycl::aspect::fp16});

    queue.submit([&](sycl::handler &cgh) {
        sycl::local_accessor<uint8_t, 1> dpct_local_acc_ct1(
            sycl::range(localMemSize), cgh);

        cgh.parallel_for<dpct_kernel_name<class mla_attn_tc_reg_kernel_>>(
            nr, exp_props,
            [=](sycl::nd_item<3> item_ct1) [[sycl::reqd_sub_group_size(32)]] {
                mla_attn_tc_reg_kernel(
                    q_abs, lat, cells_all, n_sel_arr, n_sel_max, n_head, scale,
                    ctx, q8,
                    dpct_local_acc_ct1
                        .get_multi_ptr<sycl::access::decorated::no>()
                        .get());
            });
    });
}

// The same attention on Ampere and newer (sm_80+: mma.sync m16n8k16 and ldmatrix), FlashAttention-2 style: block =
// (token, 32 heads), 8 warps.  The 32 heads' queries and each tile of 32 selected latent rows sit in shared memory as
// FP16 (rows padded by 16 bytes: the ldmatrix row addresses then fall in distinct banks); S = Q . L^T and O += P . L
// run as mma.sync with F32 accumulators and O in registers (72 KB of shared memory a block); each gathered latent
// tile serves twice the heads of the kernel above.  The softmax is online per head row, its rescale applied to the O
// fragments (m16n8's C layout: a thread's rows are lane / 4 and lane / 4 + 8).  The absorbed queries are not bounded,
// so each head's row is scaled by a power of two to a largest magnitude near 2^14 (exact; undone on its scores) -
// FP16's mantissa then keeps the result within ~1e-3 of the F32 kernel (rel L2 1.1e-4 over a 7.8K-token prompt).
// RTX 3090, one GPU: prompts of 14.8K / 26.6K tokens 674 / 832 tok/s with the 91 KB kernel, 759 / 966 with this.
constexpr int MT_H = 32, MT_C = 32, MT_KV = 512, MT_LD = MT_KV + 8;   // heads, cells a tile, latent, padded row (fp16)

// ldmatrix needs sm_75 and this mma sm_80: below sm_80 (a build for Volta or Turing) the helpers compile to nothing -
// mla_attn picks this kernel only on Ampere and newer
__dpct_inline__ void mt_ldsm_x4(uint32_t &r0, uint32_t &r1, uint32_t &r2,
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
__dpct_inline__ void mt_ldsm_x2(uint32_t &r0, uint32_t &r1, const void *p) {
#if defined(DPCT_COMPATIBILITY_TEMP) && DPCT_COMPATIBILITY_TEMP >= 800
    auto a = p;
#if defined(__SYCL_DEVICE_ONLY__) && defined(__NVPTX__)
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
                 : "=r"(r0), "=r"(r1)
                 : "r"(a));
#else
    dpct::experimental::matrix::ldmatrix((uintptr_t)a, &r0, &r1);
#endif
#else
    (void) p;
    r0 = r1 = 0u;
#endif
}
__dpct_inline__ void mt_ldsm_x2_t(uint32_t &r0, uint32_t &r1, const void *p) {
#if defined(DPCT_COMPATIBILITY_TEMP) && DPCT_COMPATIBILITY_TEMP >= 800
    auto a = p;
#if defined(__SYCL_DEVICE_ONLY__) && defined(__NVPTX__)
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];\n"
        : "=r"(r0), "=r"(r1)
        : "r"(a));
#else
    dpct::experimental::matrix::ldmatrix((uintptr_t)a, &r0, &r1, true);
#endif
#else
    (void) p;
    r0 = r1 = 0u;
#endif
}
__dpct_inline__ void mt_mma(float *d, uint32_t a0, uint32_t a1, uint32_t a2,
                            uint32_t a3, uint32_t b0, uint32_t b1) {
#if defined(DPCT_COMPATIBILITY_TEMP) && DPCT_COMPATIBILITY_TEMP >= 800
#if defined(__SYCL_DEVICE_ONLY__) && defined(__NVPTX__)
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                 "{%0,%1,%2,%3};\n"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#else
    {
        volatile void *d_mat_frag_ct1[4] = {&d[0], &d[1], &d[2], &d[3]};
        sycl::vec<uint32_t, 4> a_mat_frag_ct1(a0, a1, a2, a3);
        sycl::vec<uint32_t, 2> b_mat_frag_ct1(b0, b1);
        sycl::vec<float, 4> c_mat_frag_ct1(d[0], d[1], d[2], d[3]);
        dpct::experimental::matrix::mma<16, 8, 16, sycl::half, float>(
            reinterpret_cast<volatile void **>(d_mat_frag_ct1), &a_mat_frag_ct1,
            &b_mat_frag_ct1, &c_mat_frag_ct1);
    }
#endif
#endif
}

/* DPCT1083: The size of local memory in the migrated code may be different from the original code. Check that the allocated memory size in the migrated code is correct. */
constexpr size_t kMtSmem =
    ((size_t)(MT_H + MT_C) * MT_LD + (size_t)MT_H * (MT_C + 8)) *
        sizeof(sycl::half) +
    (size_t)MT_H * MT_C * sizeof(float);
/* DPCT1110: The total declared local variable size in device function mla_attn_mma_kernel exceeds 128 bytes and may cause high register pressure. Consult with your hardware vendor to find the total register size available and adjust the code, or use smaller sub-group size to avoid high register pressure. */
__dpct_inline__ void mla_attn_mma_kernel(const float *__restrict__ q_abs,
                                         const uint16_t *__restrict__ lat,
                                         const int *__restrict__ cells_all,
                                         const int *__restrict__ n_sel_arr,
                                         int n_sel_max, int n_head, float scale,
                                         float *__restrict__ ctx, bool q8,
                                         uint8_t *dpct_local) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    auto mt_sm = (unsigned char *)dpct_local;
    sycl::half *sQ = (sycl::half *)mt_sm; // MT_H x MT_LD
    sycl::half *sL = sQ + MT_H * MT_LD;   // MT_C x MT_LD
    sycl::half *sP = sL + MT_C * MT_LD;   // MT_H x (MT_C + 8)
    float* sS = (float*) (sP + MT_H * (MT_C + 8));              // MT_H x MT_C
    auto &s_m =
        *sycl::ext::oneapi::group_local_memory_for_overwrite<float[MT_H]>(
            sycl::ext::oneapi::this_work_item::get_work_group<3>());
    auto &s_l =
        *sycl::ext::oneapi::group_local_memory_for_overwrite<float[MT_H]>(
            sycl::ext::oneapi::this_work_item::get_work_group<3>());
    auto &s_sc =
        *sycl::ext::oneapi::group_local_memory_for_overwrite<float[MT_H]>(
            sycl::ext::oneapi::this_work_item::get_work_group<3>());
    auto &s_qs =
        *sycl::ext::oneapi::group_local_memory_for_overwrite<float[MT_H]>(
            sycl::ext::oneapi::this_work_item::get_work_group<3>());
    auto &s_cell =
        *sycl::ext::oneapi::group_local_memory_for_overwrite<int[MT_C]>(
            sycl::ext::oneapi::this_work_item::get_work_group<3>());
    const int t = item_ct1.get_group(2), h0 = item_ct1.get_group(1) * MT_H,
              tid = item_ct1.get_local_id(2), lane = tid & 31, warp = tid >> 5;
    const int ns = n_sel_arr[t];
    const int* cl = cells_all + (size_t) t * n_sel_max;
    // the 32 heads' queries -> FP16, each row scaled by 2^e to a largest magnitude in [2^13, 2^14) (warp w: rows 4w..)
    for (int rr = 0; rr < MT_H / 8; ++rr) {
        const int r = warp * (MT_H / 8) + rr;
        const float* qr = q_abs + ((size_t) t * n_head + h0 + r) * MT_KV;
        float mx = 0.f;
#pragma unroll
        for (int c = lane; c < MT_KV; c += 32)
            mx = sycl::fmax(mx, sycl::fabs(qr[c]));
        mx = warp_max(mx);
        int ex = 0;
        if (mx > 0.f) {
            /* DPCT1017: The sycl::frexp call is used instead of the frexpf call. These two calls do not provide exactly the same functionality. Check the potential precision and/or performance issues for the generated code. */
            sycl::frexp(mx, sycl::address_space_cast<
                                sycl::access::address_space::generic_space,
                                sycl::access::decorated::yes>(
                                &ex)); // mx in [2^(ex-1), 2^ex)
            ex = sycl::max(-60,
                           sycl::min(60, 14 - ex)); // mx * 2^ex in [2^13, 2^14)
        }
        const float f = sycl::ldexp(1.0f, ex);
#pragma unroll
        for (int c = 2 * lane; c < MT_KV; c += 64)
            *(sycl::half2 *)(sQ + r * MT_LD + c) =
                sycl::float2(qr[c] * f, qr[c + 1] * f)
                    .convert<sycl::half, sycl::rounding_mode::rte>();
        if (lane == 0) s_qs[r] = sycl::ldexp(1.0f, -ex);
    }
    if (tid < MT_H) {
        s_m[tid] = -INFINITY;
        s_l[tid] = 0.0f;
    }
    // O fragments: warp w owns columns [64 w, 64 w + 64) - 8 n-tiles - of both m-tiles (rows 0-15, 16-31)
    float acc[2][8][4];
#pragma unroll
    for (int a = 0; a < 2; ++a)
#pragma unroll
        for (int b = 0; b < 8; ++b)
#pragma unroll
            for (int c = 0; c < 4; ++c) acc[a][b][c] = 0.0f;
    const int g = lane >> 2, q2 = (lane & 3) * 2;
    for (int s0 = 0; s0 < ns; s0 += MT_C) {
        /* DPCT1118: SYCL group functions and algorithms must be encountered in converged control flow. You may need to adjust the code. */
        item_ct1.barrier(sycl::access::fence_space::local_space);
        if (tid < MT_C) s_cell[tid] = s0 + tid < ns ? cl[s0 + tid] : -1;
        /* DPCT1118: SYCL group functions and algorithms must be encountered in converged control flow. You may need to adjust the code. */
        item_ct1.barrier(sycl::access::fence_space::local_space);
        for (int i = tid; i < MT_C * MT_KV / 8;
             i += item_ct1.get_local_range(2)) {
            const int r = i / (MT_KV / 8), c8 = i - r * (MT_KV / 8);
            const int cell = s_cell[r];
            sycl::uint4 v = sycl::uint4(0u, 0u, 0u, 0u);
            if (cell >= 0)
                v = q8 ? lat8_h8(lat8_rec(lat, MT_KV, cell), MT_KV, c8)
                       : ((const sycl::uint4 *)(lat +
                                                (size_t)MT_KV * cell))[c8];
            *(sycl::uint4 *)(sL + r * MT_LD + 8 * c8) = v;
        }
        /* DPCT1118: SYCL group functions and algorithms must be encountered in converged control flow. You may need to adjust the code. */
        item_ct1.barrier(sycl::access::fence_space::local_space);
        // S = Q . L^T: warp w -> m-tile w / 4 (16 heads), n-tile w % 4 (8 cells); 32 k-steps of 16
        {
            const int mt = warp >> 2, nt = warp & 3;
            float sacc[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll 4
            for (int ks = 0; ks < MT_KV / 16; ++ks) {
                uint32_t a0, a1, a2, a3, b0, b1;
                mt_ldsm_x4(a0, a1, a2, a3, sQ + (mt * 16 + (lane & 15)) * MT_LD + ks * 16 + (lane >> 4) * 8);
                mt_ldsm_x2(b0, b1, sL + (nt * 8 + (lane & 7)) * MT_LD + ks * 16 + ((lane >> 3) & 1) * 8);
                mt_mma(sacc, a0, a1, a2, a3, b0, b1);
            }
            const int r0 = mt * 16 + g, c0 = nt * 8 + q2;
            const float fa = scale * s_qs[r0], fb = scale * s_qs[r0 + 8];
            sS[r0 * MT_C + c0] = sacc[0] * fa;
            sS[r0 * MT_C + c0 + 1] = sacc[1] * fa;
            sS[(r0 + 8) * MT_C + c0] = sacc[2] * fb;
            sS[(r0 + 8) * MT_C + c0 + 1] = sacc[3] * fb;
        }
        /* DPCT1118: SYCL group functions and algorithms must be encountered in converged control flow. You may need to adjust the code. */
        item_ct1.barrier(sycl::access::fence_space::local_space);
        // the online softmax: 8 threads a head row, 4 cells each
        {
            const int r = tid >> 3, j0 = (tid & 7) * 4;
            float v[4], mx = -INFINITY;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                v[j] = s_cell[j0 + j] >= 0 ? sS[r * MT_C + j0 + j] : -INFINITY;
                mx = sycl::fmax(mx, v[j]);
            }
#pragma unroll
            /* DPCT1108: '__shfl_xor_sync' was migrated with the experimental feature masked sub_group function which may not be supported by all compilers or runtimes. You may need to adjust the code. */
            for (int o = 4; o > 0; o >>= 1) mx = sycl::fmax(
                mx,
                dpct::experimental::permute_sub_group_by_xor(
                    0xffffffffu,
                    sycl::ext::oneapi::this_work_item::get_sub_group(), mx, o));
            const float m_old = s_m[r], m_new = sycl::fmax(m_old, mx);
            float sum = 0.f;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float e =
                    v[j] == -INFINITY ? 0.f : sycl::native::exp(v[j] - m_new);
                sum += e;
                sP[r * (MT_C + 8) + j0 + j] =
                    sycl::vec<float, 1>(e)
                        .convert<sycl::half,
                                 sycl::rounding_mode::automatic>()[0];
            }
#pragma unroll
            /* DPCT1108: '__shfl_xor_sync' was migrated with the experimental feature masked sub_group function which may not be supported by all compilers or runtimes. You may need to adjust the code. */
            for (int o = 4; o > 0; o >>= 1) sum +=
                dpct::experimental::permute_sub_group_by_xor(
                    0xffffffffu,
                    sycl::ext::oneapi::this_work_item::get_sub_group(), sum, o);
            sycl::group_barrier(
                sycl::ext::oneapi::this_work_item::get_sub_group());
            if ((tid & 7) == 0) {
                const float sc =
                    m_old == -INFINITY ? 0.f : sycl::native::exp(m_old - m_new);
                s_sc[r] = sc;
                s_l[r] = s_l[r] * sc + sum;
                s_m[r] = m_new;
            }
        }
        /* DPCT1118: SYCL group functions and algorithms must be encountered in converged control flow. You may need to adjust the code. */
        item_ct1.barrier(sycl::access::fence_space::local_space);
        // O = O * scale(row) + P . L: warp w's 8 n-tiles of both m-tiles, 2 k-steps of 16 cells
#pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
            const float sa = s_sc[mt * 16 + g], sb = s_sc[mt * 16 + g + 8];
#pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                acc[mt][nt][0] *= sa;
                acc[mt][nt][1] *= sa;
                acc[mt][nt][2] *= sb;
                acc[mt][nt][3] *= sb;
            }
        }
#pragma unroll
        for (int ks = 0; ks < MT_C / 16; ++ks) {
            uint32_t pa[2][4];
#pragma unroll
            for (int mt = 0; mt < 2; ++mt)
                mt_ldsm_x4(pa[mt][0], pa[mt][1], pa[mt][2], pa[mt][3],
                           sP + (mt * 16 + (lane & 15)) * (MT_C + 8) + ks * 16 + (lane >> 4) * 8);
#pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                uint32_t b0, b1;
                mt_ldsm_x2_t(b0, b1, sL + (ks * 16 + (lane & 15)) * MT_LD + warp * 64 + nt * 8);
#pragma unroll
                for (int mt = 0; mt < 2; ++mt) mt_mma(acc[mt][nt], pa[mt][0], pa[mt][1], pa[mt][2], pa[mt][3], b0, b1);
            }
        }
    }
    item_ct1.barrier(sycl::access::fence_space::local_space);
#pragma unroll
    for (int mt = 0; mt < 2; ++mt) {
        const int ra = mt * 16 + g, rb = ra + 8;
        const float ia = s_l[ra] > 0.f ? 1.f / s_l[ra] : 0.f, ib = s_l[rb] > 0.f ? 1.f / s_l[rb] : 0.f;
        float* oa = ctx + ((size_t) t * n_head + h0 + ra) * MT_KV;
        float* ob = ctx + ((size_t) t * n_head + h0 + rb) * MT_KV;
#pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            const int c = warp * 64 + nt * 8 + q2;
            *(sycl::float2 *)(oa + c) =
                sycl::float2(acc[mt][nt][0] * ia, acc[mt][nt][1] * ia);
            *(sycl::float2 *)(ob + c) =
                sycl::float2(acc[mt][nt][2] * ib, acc[mt][nt][3] * ib);
        }
    }
}

// Auto generated SYCL kernel wrapper used to migration kernel function pointer.
void mla_attn_mma_kernel_wrapper(const float *__restrict q_abs,
                                 const uint16_t *__restrict lat,
                                 const int *__restrict cells_all,
                                 const int *__restrict n_sel_arr, int n_sel_max,
                                 int n_head, float scale, float *__restrict ctx,
                                 bool q8) {
    sycl::queue queue = *dpct::kernel_launcher::_que;
    unsigned int localMemSize = dpct::kernel_launcher::_local_mem_size;
    sycl::nd_range<3> nr = dpct::kernel_launcher::_nr;

    auto exp_props = sycl::ext::oneapi::experimental::properties{
        sycl::ext::oneapi::experimental::use_root_sync};
    dpct::has_capability_or_fail(queue.get_device(), {sycl::aspect::fp16});

    queue.submit([&](sycl::handler &cgh) {
        sycl::local_accessor<uint8_t, 1> dpct_local_acc_ct1(
            sycl::range(localMemSize), cgh);

        cgh.parallel_for<dpct_kernel_name<class mla_attn_mma_kernel_>>(
            nr, exp_props,
            [=](sycl::nd_item<3> item_ct1) [[sycl::reqd_sub_group_size(32)]] {
                mla_attn_mma_kernel(
                    q_abs, lat, cells_all, n_sel_arr, n_sel_max, n_head, scale,
                    ctx, q8,
                    dpct_local_acc_ct1
                        .get_multi_ptr<sycl::access::decorated::no>()
                        .get());
            });
    });
}

// 64-head prefetched mma.sync prompt attention (sm_80+, 94,464 B dyn smem <= 99 KB sm_86/89/120):
// 1 block owns all 64 heads (512 threads = 16 warps, tiles of 16 cells with register prefetching of the next 16
// cells), cutting scattered latent DRAM gathers and INT8 dequants in half vs the 32-head kernel.
constexpr int M64_H = 64, M64_C = 16, M64_KV = 512, M64_LD = M64_KV + 8;
/* DPCT1083: The size of local memory in the migrated code may be different from the original code. Check that the allocated memory size in the migrated code is correct. */
constexpr size_t kM64Smem =
    ((size_t)(M64_H + M64_C) * M64_LD + (size_t)M64_H * (M64_C + 8)) *
        sizeof(sycl::half) +
    (size_t)2 * M64_H * M64_C * sizeof(float);
/* DPCT1110: The total declared local variable size in device function mla_attn_mma64_kernel exceeds 128 bytes and may cause high register pressure. Consult with your hardware vendor to find the total register size available and adjust the code, or use smaller sub-group size to avoid high register pressure. */
__dpct_inline__ void mla_attn_mma64_kernel(const float *__restrict__ q_abs,
                                           const uint16_t *__restrict__ lat,
                                           const int *__restrict__ cells_all,
                                           const int *__restrict__ n_sel_arr,
                                           int n_sel_max, int n_head,
                                           float scale, float *__restrict__ ctx,
                                           bool q8, uint8_t *dpct_local) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    auto m64_sm = (unsigned char *)dpct_local;
    sycl::half *sQ = (sycl::half *)m64_sm;
    sycl::half *sL = sQ + M64_H * M64_LD;
    sycl::half *sP = sL + M64_C * M64_LD;
    float* sS = (float*) (sP + M64_H * (M64_C + 8));
    auto &s_m =
        *sycl::ext::oneapi::group_local_memory_for_overwrite<float[M64_H]>(
            sycl::ext::oneapi::this_work_item::get_work_group<3>());
    auto &s_l =
        *sycl::ext::oneapi::group_local_memory_for_overwrite<float[M64_H]>(
            sycl::ext::oneapi::this_work_item::get_work_group<3>());
    auto &s_sc =
        *sycl::ext::oneapi::group_local_memory_for_overwrite<float[M64_H]>(
            sycl::ext::oneapi::this_work_item::get_work_group<3>());
    auto &s_qs =
        *sycl::ext::oneapi::group_local_memory_for_overwrite<float[M64_H]>(
            sycl::ext::oneapi::this_work_item::get_work_group<3>());
    auto &s_cell =
        *sycl::ext::oneapi::group_local_memory_for_overwrite<int[M64_C]>(
            sycl::ext::oneapi::this_work_item::get_work_group<3>());

    const int t = item_ct1.get_group(2), h0 = item_ct1.get_group(1) * M64_H,
              tid = item_ct1.get_local_id(2), lane = tid & 31, warp = tid >> 5;
    const int ns = n_sel_arr[t];
    const int* cl = cells_all + (size_t) t * n_sel_max;

    for (int rr = 0; rr < M64_H / 16; ++rr) {
        const int r = warp * (M64_H / 16) + rr;
        const float* qr = q_abs + ((size_t) t * n_head + h0 + r) * M64_KV;
        float mx = 0.f;
#pragma unroll
        for (int c = lane; c < M64_KV; c += 32)
            mx = sycl::fmax(mx, sycl::fabs(qr[c]));
        mx = warp_max(mx);
        int ex = 0;
        if (mx > 0.f) {
            /* DPCT1017: The sycl::frexp call is used instead of the frexpf call. These two calls do not provide exactly the same functionality. Check the potential precision and/or performance issues for the generated code. */
            sycl::frexp(mx, sycl::address_space_cast<
                                sycl::access::address_space::generic_space,
                                sycl::access::decorated::yes>(&ex));
            ex = sycl::max(-60, sycl::min(60, 14 - ex));
        }
        const float f = sycl::ldexp(1.0f, ex);
#pragma unroll
        for (int c = 2 * lane; c < M64_KV; c += 64)
            *(sycl::half2 *)(sQ + r * M64_LD + c) =
                sycl::float2(qr[c] * f, qr[c + 1] * f)
                    .convert<sycl::half, sycl::rounding_mode::rte>();
        if (lane == 0) s_qs[r] = sycl::ldexp(1.0f, -ex);
    }
    if (tid < M64_H) {
        s_m[tid] = -INFINITY;
        s_l[tid] = 0.0f;
    }

    float acc[2][8][4];
#pragma unroll
    for (int a = 0; a < 2; ++a)
#pragma unroll
        for (int b = 0; b < 8; ++b)
#pragma unroll
            for (int c = 0; c < 4; ++c) acc[a][b][c] = 0.0f;

    const int r_a = tid >> 6, c8_a = tid & 63;
    const int r_b = (tid + 512) >> 6, c8_b = (tid + 512) & 63;
    sycl::uint4 pre0 = sycl::uint4(0u, 0u, 0u, 0u),
                pre1 = sycl::uint4(0u, 0u, 0u, 0u);
    auto fetch = [&](int base) {
        const int cell_a = base + r_a < ns ? cl[base + r_a] : -1;
        const int cell_b = base + r_b < ns ? cl[base + r_b] : -1;
        pre0 =
            cell_a < 0 ? sycl::uint4(0u, 0u, 0u, 0u)
            : q8       ? lat8_h8(lat8_rec(lat, M64_KV, cell_a), M64_KV, c8_a)
                 : ((const sycl::uint4 *)(lat + (size_t)M64_KV * cell_a))[c8_a];
        pre1 =
            cell_b < 0 ? sycl::uint4(0u, 0u, 0u, 0u)
            : q8       ? lat8_h8(lat8_rec(lat, M64_KV, cell_b), M64_KV, c8_b)
                 : ((const sycl::uint4 *)(lat + (size_t)M64_KV * cell_b))[c8_b];
    };
    if (ns > 0) fetch(0);

    const int g = lane >> 2, q2 = (lane & 3) * 2;
    const int kp = warp >> 3, w8 = warp & 7;
    const int s_mt = w8 >> 1, s_nt = w8 & 1;
    const int wg = warp >> 3, cw = warp & 7;

    for (int s0 = 0; s0 < ns; s0 += M64_C) {
        /* DPCT1118: SYCL group functions and algorithms must be encountered in converged control flow. You may need to adjust the code. */
        item_ct1.barrier(sycl::access::fence_space::local_space);
        if (tid < M64_C) s_cell[tid] = s0 + tid < ns ? cl[s0 + tid] : -1;
        *(sycl::uint4 *)(sL + r_a * M64_LD + 8 * c8_a) = pre0;
        *(sycl::uint4 *)(sL + r_b * M64_LD + 8 * c8_b) = pre1;
        /* DPCT1118: SYCL group functions and algorithms must be encountered in converged control flow. You may need to adjust the code. */
        item_ct1.barrier(sycl::access::fence_space::local_space);
        if (s0 + M64_C < ns) fetch(s0 + M64_C);

        {
            float sacc[4] = {0.f, 0.f, 0.f, 0.f};
            const int ks0 = kp * 16;
#pragma unroll 4
            for (int ks = 0; ks < 16; ++ks) {
                uint32_t a0, a1, a2, a3, b0, b1;
                mt_ldsm_x4(a0, a1, a2, a3, sQ + (s_mt * 16 + (lane & 15)) * M64_LD + (ks0 + ks) * 16 + (lane >> 4) * 8);
                mt_ldsm_x2(b0, b1, sL + (s_nt * 8 + (lane & 7)) * M64_LD + (ks0 + ks) * 16 + ((lane >> 3) & 1) * 8);
                mt_mma(sacc, a0, a1, a2, a3, b0, b1);
            }
            const int r0 = s_mt * 16 + g, c0 = s_nt * 8 + q2;
            float* sSk = sS + kp * M64_H * M64_C;
            sSk[r0 * M64_C + c0] = sacc[0];
            sSk[r0 * M64_C + c0 + 1] = sacc[1];
            sSk[(r0 + 8) * M64_C + c0] = sacc[2];
            sSk[(r0 + 8) * M64_C + c0 + 1] = sacc[3];
        }
        /* DPCT1118: SYCL group functions and algorithms must be encountered in converged control flow. You may need to adjust the code. */
        item_ct1.barrier(sycl::access::fence_space::local_space);

        {
            const int r = tid >> 3, j0 = (tid & 7) * 2;
            const float fa = scale * s_qs[r];
            const float v0 = s_cell[j0] >= 0 ? (sS[r * M64_C + j0] + sS[(M64_H + r) * M64_C + j0]) * fa : -INFINITY;
            const float v1 = s_cell[j0 + 1] >= 0 ? (sS[r * M64_C + j0 + 1] + sS[(M64_H + r) * M64_C + j0 + 1]) * fa : -INFINITY;
            float mx = sycl::fmax(v0, v1);
#pragma unroll
            /* DPCT1108: '__shfl_xor_sync' was migrated with the experimental feature masked sub_group function which may not be supported by all compilers or runtimes. You may need to adjust the code. */
            for (int o = 4; o > 0; o >>= 1) mx = sycl::fmax(
                mx,
                dpct::experimental::permute_sub_group_by_xor(
                    0xffffffffu,
                    sycl::ext::oneapi::this_work_item::get_sub_group(), mx, o));
            const float m_old = s_m[r], m_new = sycl::fmax(m_old, mx);
            const float e0 =
                v0 == -INFINITY ? 0.f : sycl::native::exp(v0 - m_new);
            const float e1 =
                v1 == -INFINITY ? 0.f : sycl::native::exp(v1 - m_new);
            float sum = e0 + e1;
            *(sycl::half2 *)(sP + r * (M64_C + 8) + j0) =
                sycl::float2(e0, e1)
                    .convert<sycl::half, sycl::rounding_mode::rte>();
#pragma unroll
            /* DPCT1108: '__shfl_xor_sync' was migrated with the experimental feature masked sub_group function which may not be supported by all compilers or runtimes. You may need to adjust the code. */
            for (int o = 4; o > 0; o >>= 1) sum +=
                dpct::experimental::permute_sub_group_by_xor(
                    0xffffffffu,
                    sycl::ext::oneapi::this_work_item::get_sub_group(), sum, o);
            sycl::group_barrier(
                sycl::ext::oneapi::this_work_item::get_sub_group());
            if ((tid & 7) == 0) {
                const float sc =
                    m_old == -INFINITY ? 0.f : sycl::native::exp(m_old - m_new);
                s_sc[r] = sc;
                s_l[r] = s_l[r] * sc + sum;
                s_m[r] = m_new;
            }
        }
        /* DPCT1118: SYCL group functions and algorithms must be encountered in converged control flow. You may need to adjust the code. */
        item_ct1.barrier(sycl::access::fence_space::local_space);

        const int hbase = wg * 32;
#pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
            const float sa = s_sc[hbase + mt * 16 + g], sb = s_sc[hbase + mt * 16 + g + 8];
#pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                acc[mt][nt][0] *= sa;
                acc[mt][nt][1] *= sa;
                acc[mt][nt][2] *= sb;
                acc[mt][nt][3] *= sb;
            }
        }
        uint32_t pa[2][4];
#pragma unroll
        for (int mt = 0; mt < 2; ++mt)
            mt_ldsm_x4(pa[mt][0], pa[mt][1], pa[mt][2], pa[mt][3],
                       sP + (hbase + mt * 16 + (lane & 15)) * (M64_C + 8) + (lane >> 4) * 8);
#pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            uint32_t b0, b1;
            mt_ldsm_x2_t(b0, b1, sL + (lane & 15) * M64_LD + cw * 64 + nt * 8);
#pragma unroll
            for (int mt = 0; mt < 2; ++mt) mt_mma(acc[mt][nt], pa[mt][0], pa[mt][1], pa[mt][2], pa[mt][3], b0, b1);
        }
    }
    item_ct1.barrier(sycl::access::fence_space::local_space);
    const int hbase = wg * 32;
#pragma unroll
    for (int mt = 0; mt < 2; ++mt) {
        const int ra = hbase + mt * 16 + g, rb = ra + 8;
        const float ia = s_l[ra] > 0.f ? 1.f / s_l[ra] : 0.f, ib = s_l[rb] > 0.f ? 1.f / s_l[rb] : 0.f;
        float* oa = ctx + ((size_t) t * n_head + h0 + ra) * M64_KV;
        float* ob = ctx + ((size_t) t * n_head + h0 + rb) * M64_KV;
#pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            const int c = cw * 64 + nt * 8 + q2;
            *(sycl::float2 *)(oa + c) =
                sycl::float2(acc[mt][nt][0] * ia, acc[mt][nt][1] * ia);
            *(sycl::float2 *)(ob + c) =
                sycl::float2(acc[mt][nt][2] * ib, acc[mt][nt][3] * ib);
        }
    }
}

// Auto generated SYCL kernel wrapper used to migration kernel function pointer.
void mla_attn_mma64_kernel_wrapper(const float *__restrict q_abs,
                                   const uint16_t *__restrict lat,
                                   const int *__restrict cells_all,
                                   const int *__restrict n_sel_arr,
                                   int n_sel_max, int n_head, float scale,
                                   float *__restrict ctx, bool q8) {
    sycl::queue queue = *dpct::kernel_launcher::_que;
    unsigned int localMemSize = dpct::kernel_launcher::_local_mem_size;
    sycl::nd_range<3> nr = dpct::kernel_launcher::_nr;

    auto exp_props = sycl::ext::oneapi::experimental::properties{
        sycl::ext::oneapi::experimental::use_root_sync};
    dpct::has_capability_or_fail(queue.get_device(), {sycl::aspect::fp16});

    queue.submit([&](sycl::handler &cgh) {
        sycl::local_accessor<uint8_t, 1> dpct_local_acc_ct1(
            sycl::range(localMemSize), cgh);

        cgh.parallel_for<dpct_kernel_name<class mla_attn_mma64_kernel_>>(
            nr, exp_props,
            [=](sycl::nd_item<3> item_ct1) [[sycl::reqd_sub_group_size(32)]] {
                mla_attn_mma64_kernel(
                    q_abs, lat, cells_all, n_sel_arr, n_sel_max, n_head, scale,
                    ctx, q8,
                    dpct_local_acc_ct1
                        .get_multi_ptr<sycl::access::decorated::no>()
                        .get());
            });
    });
}

#endif

#if defined(MAYA_USE_HIP)
// mla_attn_tc_kernel on RDNA3 WMMA (rocWMMA).  RDNA allows 64 KiB of LDS a workgroup, the CUDA kernel takes 91,
// so Q (FP16, from the q_abs product) stays in registers - each warp holds its 64-wide K slice of the 16 heads as four
// A fragments - and the cells go in chunks of 16: O 32 KiB (F32) + L 16 KiB + score partials 8 KiB + P 0.5 KiB.
// Same arithmetic as the CUDA kernel: FP16 operands, F32 accumulation, the online softmax in F32.
constexpr int HW_HG = 16, HW_CH = 16;
constexpr size_t kHwSmem = (size_t) HW_HG * 512 * 4 + (size_t) HW_CH * 512 * 2 + (size_t) 8 * HW_HG * HW_CH * 4 +
                           (size_t) HW_HG * HW_CH * 2;
__global__ void __launch_bounds__(256) mla_attn_wmma_kernel(const _Float16* __restrict__ q16,
                                                            const uint16_t* __restrict__ lat,
                                                            const int* __restrict__ cells_all,
                                                            const int* __restrict__ n_sel_arr, int n_sel_max,
                                                            int n_head, float scale, float* __restrict__ ctx, bool q8) {
#if !MAYA_ROCWMMA
    __builtin_trap();   // (a device pass without rocWMMA: never launched there)
#else
    namespace wm = rocwmma;
    constexpr int KV = 512;
    extern __shared__ __align__(128) unsigned char hw_sm[];
    float* sO = (float*) hw_sm;                              // HW_HG x KV, F32
    _Float16* sL = (_Float16*) (sO + HW_HG * KV);            // HW_CH x KV
    float* sPart = (float*) (sL + HW_CH * KV);               // 8 x HW_HG x HW_CH: the scores' K eighths
    _Float16* sP = (_Float16*) (sPart + 8 * HW_HG * HW_CH);  // HW_HG x HW_CH: exp(s - m)
    __shared__ float s_m[HW_HG], s_l[HW_HG], s_sc[HW_HG];
    __shared__ int s_cell[HW_CH];
    const int t = blockIdx.x, h0 = blockIdx.y * HW_HG, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int ns = n_sel_arr[t];
    const int* cl = cells_all + (size_t) t * n_sel_max;
    const _Float16* qa = q16 + ((size_t) t * n_head + h0) * KV;
    for (int i = tid; i < HW_HG * KV; i += blockDim.x) sO[i] = 0.0f;
    if (tid < HW_HG) {
        s_m[tid] = -INFINITY;
        s_l[tid] = 0.0f;
    }
    wm::fragment<wm::matrix_a, 16, 16, 16, _Float16, wm::row_major> qf[4];
#pragma unroll
    for (int k = 0; k < 4; ++k) wm::load_matrix_sync(qf[k], qa + warp * 64 + k * 16, KV);
    constexpr int PRE = HW_CH * (KV / 8) / 256;
    uint4 pre[PRE];
    const auto issue = [&](int c0) {
#pragma unroll
        for (int k = 0; k < PRE; ++k) {
            const int i = tid + k * 256, s = i / (KV / 8), c8 = i - s * (KV / 8);
            const int cell = c0 + s < ns ? cl[c0 + s] : -1;
            pre[k] = cell < 0 ? make_uint4(0u, 0u, 0u, 0u)
                     : q8 ? lat8_h8(lat8_rec(lat, KV, cell), KV, c8)
                          : ((const uint4*) (lat + (size_t) KV * cell))[c8];
        }
    };
    issue(0);
    for (int s0 = 0; s0 < ns; s0 += HW_CH) {
        __syncthreads();   // the previous chunk's product has read sL and sP
        if (tid < HW_CH) s_cell[tid] = s0 + tid < ns ? cl[s0 + tid] : -1;
#pragma unroll
        for (int k = 0; k < PRE; ++k) {
            const int i = tid + k * 256, s = i / (KV / 8), c8 = i - s * (KV / 8);
            ((uint4*) (sL + s * KV))[c8] = pre[k];
        }
        if (s0 + HW_CH < ns) issue(s0 + HW_CH);
        __syncthreads();
        {
            wm::fragment<wm::accumulator, 16, 16, 16, float> acc;
            wm::fill_fragment(acc, 0.0f);
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                wm::fragment<wm::matrix_b, 16, 16, 16, _Float16, wm::col_major> b;
                wm::load_matrix_sync(b, sL + warp * 64 + k * 16, KV);
                wm::mma_sync(acc, qf[k], b, acc);
            }
            wm::store_matrix_sync(sPart + warp * HW_HG * HW_CH, acc, HW_CH, wm::mem_row_major);
        }
        __syncthreads();
#pragma unroll
        for (int hh = 0; hh < 2; ++hh) {
            const int h = 2 * warp + hh;
            float v = -INFINITY;
            if (lane < HW_CH) {
                float a = 0.0f;
#pragma unroll
                for (int q = 0; q < 8; ++q) a += sPart[q * HW_HG * HW_CH + h * HW_CH + lane];
                v = s_cell[lane] >= 0 ? a * scale : -INFINITY;
            }
            const float m_old = s_m[h];
            const float m_new = fmaxf(m_old, warp_max(v));
            const float e = (v == -INFINITY) ? 0.0f : expf(v - m_new);
            const float l = warp_sum(e);
            if (lane < HW_CH) sP[h * HW_CH + lane] = (_Float16) e;
            if (lane == 0) {
                const float sc = (m_old == -INFINITY) ? 0.0f : expf(m_old - m_new);
                s_sc[h] = sc;
                s_l[h] = s_l[h] * sc + l;
                s_m[h] = m_new;
            }
        }
        __syncthreads();
        for (int i = tid; i < HW_HG * KV; i += blockDim.x) sO[i] *= s_sc[i / KV];
        __syncthreads();
        {
            wm::fragment<wm::matrix_a, 16, 16, 16, _Float16, wm::row_major> a;
            wm::load_matrix_sync(a, sP, HW_CH);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int c0 = (warp * 4 + j) * 16;
                wm::fragment<wm::accumulator, 16, 16, 16, float> acc;
                wm::fragment<wm::matrix_b, 16, 16, 16, _Float16, wm::row_major> b;
                wm::load_matrix_sync(acc, sO + c0, KV, wm::mem_row_major);
                wm::load_matrix_sync(b, sL + c0, KV);
                wm::mma_sync(acc, a, b, acc);
                wm::store_matrix_sync(sO + c0, acc, KV, wm::mem_row_major);
            }
        }
    }
    __syncthreads();
    float* o = ctx + ((size_t) t * n_head + h0) * KV;
    for (int i = tid; i < HW_HG * KV; i += blockDim.x) {
        const float L = s_l[i / KV];
        o[i] = L > 0.0f ? sO[i] / L : 0.0f;
    }
#endif
}

using mla2_h16 = _Float16 __attribute__((ext_vector_type(16)));
using mla2_f8 = float __attribute__((ext_vector_type(8)));
__device__ __forceinline__ mla2_f8 mla2_wmma(mla2_h16 a, mla2_h16 b, mla2_f8 c) {
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1150__) || defined(__gfx1151__)
    return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, c);
#elif defined(__gfx1200__) || defined(__gfx1201__)
    using h8 = _Float16 __attribute__((ext_vector_type(8)));
    const int k0 = (threadIdx.x & 31) / 16 * 8;
    h8 aa, bb;
#pragma unroll
    for (int i = 0; i < 8; ++i) { aa[i] = a[k0 + i]; bb[i] = b[k0 + i]; }
    return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(aa, bb, c);
#else
    __builtin_trap();
    return c;
#endif
}
__device__ __forceinline__ int mla2_wmma_row(int i, int hi) {
#if defined(__gfx1200__) || defined(__gfx1201__)
    return 8 * hi + i;
#else
    return 2 * i + hi;
#endif
}

// One token, 16 heads, 16 selected cells per step. Eight waves split QK's
// 512 columns and own 64 output columns apiece. The FP32 query and softmax
// probability are each split into FP16 high + residual: both products go
// through WMMA with FP32 accumulation, retaining substantially more precision
// than a single FP16 attention product. FP16 latents are loaded directly;
// INT8 records are expanded to the same FP16 tile, shared by QK and PV.
// Padded sl[16][520] eliminates 16-way LDS bank conflicts; pre[4] prefetches
// the next 16 cells across QK+softmax+PV (0-ULP identical to unpadded).
__global__ void __launch_bounds__(256) mla_attn_wmma2_kernel(
        const float* __restrict__ q_abs, const uint16_t* __restrict__ lat,
        const int* __restrict__ cells_all, const int* __restrict__ n_sel_arr,
        int n_sel_max, int n_head, float scale, float* __restrict__ ctx, bool q8) {
    constexpr int SL_LD = 520;
    __shared__ __align__(16) _Float16 sl[16][SL_LD];
    __shared__ __align__(16) _Float16 ph[16][16], pl[16][16];
    __shared__ float scores[8][16][16], qi[8][16];
    __shared__ float sm[16], denom[16], rescale[16];
    const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5, l16 = lane & 15, hi = lane >> 4;
    const int t = blockIdx.x, h0 = blockIdx.y * 16, ns = n_sel_arr[t];
    const int* cl = cells_all + (size_t)t * n_sel_max;
    const float* qr = q_abs + ((size_t)t * n_head + h0 + l16) * 512 + wave * 64;
    float mx = 0;
#pragma unroll
    for (int k = 0; k < 64; ++k) mx = fmaxf(mx, fabsf(qr[k]));
    int ex = 0;
    if (mx > 0) { frexpf(mx, &ex); ex = max(-60, min(60, 14 - ex)); }
    const float f = ldexpf(1.0f, ex);
    if (hi == 0) qi[wave][l16] = ldexpf(1.0f, -ex);
    mla2_h16 qh[4], ql[4];
#pragma unroll
    for (int k = 0; k < 4; ++k)
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            const float v = qr[16 * k + j] * f;
            qh[k][j] = (_Float16)v;
            ql[k][j] = (_Float16)(v - (float)qh[k][j]);
        }
    mla2_f8 acc[4] = {};
    if (tid < 16) { sm[tid] = -INFINITY; denom[tid] = 0; }
    uint4 pre[4];
    const auto issue = [&](int c0) {
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int i = tid + 256 * k, r = i >> 6, c8 = i & 63;
            const int cell = c0 + r < ns ? cl[c0 + r] : -1;
            pre[k] = cell < 0 ? make_uint4(0, 0, 0, 0)
                : q8 ? lat8_h8(lat8_rec(lat, 512, cell), 512, c8)
                     : *(const uint4*)(lat + (size_t)cell * 512 + c8 * 8);
        }
    };
    if (ns > 0) issue(0);
    for (int s0 = 0; s0 < ns; s0 += 16) {
        __syncthreads();
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int i = tid + 256 * k, r = i >> 6, c8 = i & 63;
            *(uint4*)(&sl[r][c8 * 8]) = pre[k];
        }
        __syncthreads();
        if (s0 + 16 < ns) issue(s0 + 16);
        mla2_f8 dot = {};
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const mla2_h16 b = *(const mla2_h16*)(&sl[l16][wave * 64 + 16 * k]);
            dot = mla2_wmma(qh[k], b, dot);
            dot = mla2_wmma(ql[k], b, dot);
        }
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int row = mla2_wmma_row(i, hi);
            scores[wave][row][l16] = dot[i] * qi[wave][row];
        }
        __syncthreads();
        const int r = tid >> 4, col = tid & 15;
        float v = 0;
#pragma unroll
        for (int w = 0; w < 8; ++w) v += scores[w][r][col];
        const bool valid = s0 + col < ns && cl[s0 + col] >= 0;
        v = valid ? v * scale : -INFINITY;
        float m = v;
#pragma unroll
        for (int o = 8; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
        const float old_m = sm[r], new_m = fmaxf(old_m, m);
        const float p = v == -INFINITY ? 0 : expf(v - new_m);
        float sum = p;
#pragma unroll
        for (int o = 8; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
        ph[r][col] = (_Float16)p;
        pl[r][col] = (_Float16)(p - (float)ph[r][col]);
        if (col == 0) {
            const float sc = old_m == -INFINITY ? 0 : expf(old_m - new_m);
            rescale[r] = sc; denom[r] = denom[r] * sc + sum; sm[r] = new_m;
        }
        __syncthreads();
        const mla2_h16 a_hi = *(const mla2_h16*)ph[l16], a_lo = *(const mla2_h16*)pl[l16];
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
#pragma unroll
            for (int i = 0; i < 8; ++i) acc[nt][i] *= rescale[mla2_wmma_row(i, hi)];
            mla2_h16 b;
#pragma unroll
            for (int k = 0; k < 16; ++k) b[k] = sl[k][wave * 64 + nt * 16 + l16];
            acc[nt] = mla2_wmma(a_hi, b, acc[nt]);
            acc[nt] = mla2_wmma(a_lo, b, acc[nt]);
        }
    }
    __syncthreads();
#pragma unroll
    for (int nt = 0; nt < 4; ++nt)
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            // Keep all matrix lanes live before the output mask/normalization.
            asm volatile("" :: "v"(acc[nt][i]));
            const int r = mla2_wmma_row(i, hi);
            const float inv = denom[r] > 0 ? 1 / denom[r] : 0;
            ctx[((size_t)t * n_head + h0 + r) * 512 + wave * 64 + nt * 16 + l16] = acc[nt][i] * inv;
        }
}

// 32 heads per block (2x fewer INT8 latent dequants/loads and shared PV loads),
// per-wave-quarter exponent-scaled FP16 Q + FP16 P with FP32 accumulation and online softmax.
__global__ void __launch_bounds__(256) mla_attn_wmma2_32h_kernel(
        const float* __restrict__ q_abs, const uint16_t* __restrict__ lat,
        const int* __restrict__ cells_all, const int* __restrict__ n_sel_arr,
        int n_sel_max, int n_head, float scale, float* __restrict__ ctx, bool q8) {
    constexpr int SL_LD = 520;
    __shared__ __align__(16) _Float16 sl[16][SL_LD];
    __shared__ __align__(16) _Float16 p_sm[2][16][16];
    __shared__ float scores[8][16][16], qi[2][8][16];
    __shared__ float sm[2][16], denom[2][16], rescale[2][16];
    const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5, l16 = lane & 15, hi = lane >> 4;
    const int t = blockIdx.x, h0 = blockIdx.y * 32, ns = n_sel_arr[t];
    const int* cl = cells_all + (size_t)t * n_sel_max;

    mla2_h16 q0[4], q1[4];
    for (int hg = 0; hg < 2; ++hg) {
        const float* qr = q_abs + ((size_t)t * n_head + h0 + hg * 16 + l16) * 512 + wave * 64;
        float mx = 0;
#pragma unroll
        for (int k = 0; k < 64; ++k) mx = fmaxf(mx, fabsf(qr[k]));
        int ex = 0;
        if (mx > 0) { frexpf(mx, &ex); ex = max(-60, min(60, 14 - ex)); }
        const float f = ldexpf(1.0f, ex);
        if (hi == 0) qi[hg][wave][l16] = ldexpf(1.0f, -ex);
#pragma unroll
        for (int k = 0; k < 4; ++k)
#pragma unroll
            for (int j = 0; j < 16; ++j) {
                const _Float16 hv = (_Float16)(qr[16 * k + j] * f);
                if (hg == 0) q0[k][j] = hv; else q1[k][j] = hv;
            }
    }
    mla2_f8 acc0[4] = {}, acc1[4] = {};
    if (tid < 32) { sm[tid >> 4][tid & 15] = -INFINITY; denom[tid >> 4][tid & 15] = 0; }
    uint4 pre[4];
    const auto issue = [&](int c0) {
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int i = tid + 256 * k, r = i >> 6, c8 = i & 63;
            const int cell = c0 + r < ns ? cl[c0 + r] : -1;
            pre[k] = cell < 0 ? make_uint4(0, 0, 0, 0)
                : q8 ? lat8_h8(lat8_rec(lat, 512, cell), 512, c8)
                     : *(const uint4*)(lat + (size_t)cell * 512 + c8 * 8);
        }
    };
    if (ns > 0) issue(0);
    for (int s0 = 0; s0 < ns; s0 += 16) {
        __syncthreads();
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int i = tid + 256 * k, r = i >> 6, c8 = i & 63;
            *(uint4*)(&sl[r][c8 * 8]) = pre[k];
        }
        __syncthreads();
        if (s0 + 16 < ns) issue(s0 + 16);
        mla2_f8 dot0 = {}, dot1 = {};
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const mla2_h16 b = *(const mla2_h16*)(&sl[l16][wave * 64 + 16 * k]);
            dot0 = mla2_wmma(q0[k], b, dot0);
            dot1 = mla2_wmma(q1[k], b, dot1);
        }
        const int r = tid >> 4, col = tid & 15;
        const bool valid = s0 + col < ns && cl[s0 + col] >= 0;
#pragma unroll
        for (int hg = 0; hg < 2; ++hg) {
            const mla2_f8& dot = hg == 0 ? dot0 : dot1;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int row = mla2_wmma_row(i, hi);
                scores[wave][row][l16] = dot[i] * qi[hg][wave][row];
            }
            __syncthreads();
            float v = 0;
#pragma unroll
            for (int w = 0; w < 8; ++w) v += scores[w][r][col];
            v = valid ? v * scale : -INFINITY;
            float m = v;
#pragma unroll
            for (int o = 8; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
            const float old_m = sm[hg][r], new_m = fmaxf(old_m, m);
            const float p = v == -INFINITY ? 0 : expf(v - new_m);
            float sum = p;
#pragma unroll
            for (int o = 8; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
            p_sm[hg][r][col] = (_Float16)p;
            if (col == 0) {
                const float sc = old_m == -INFINITY ? 0 : expf(old_m - new_m);
                rescale[hg][r] = sc; denom[hg][r] = denom[hg][r] * sc + sum; sm[hg][r] = new_m;
            }
            __syncthreads();
        }
        const mla2_h16 a0 = *(const mla2_h16*)p_sm[0][l16];
        const mla2_h16 a1 = *(const mla2_h16*)p_sm[1][l16];
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int rr = mla2_wmma_row(i, hi);
                acc0[nt][i] *= rescale[0][rr];
                acc1[nt][i] *= rescale[1][rr];
            }
            mla2_h16 b;
#pragma unroll
            for (int k = 0; k < 16; ++k) b[k] = sl[k][wave * 64 + nt * 16 + l16];
            acc0[nt] = mla2_wmma(a0, b, acc0[nt]);
            acc1[nt] = mla2_wmma(a1, b, acc1[nt]);
        }
    }
    __syncthreads();
#pragma unroll
    for (int nt = 0; nt < 4; ++nt)
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            asm volatile("" :: "v"(acc0[nt][i]));
            asm volatile("" :: "v"(acc1[nt][i]));
            const int r = mla2_wmma_row(i, hi);
            const float inv0 = denom[0][r] > 0 ? 1 / denom[0][r] : 0;
            const float inv1 = denom[1][r] > 0 ? 1 / denom[1][r] : 0;
            ctx[((size_t)t * n_head + h0 + r) * 512 + wave * 64 + nt * 16 + l16] = acc0[nt][i] * inv0;
            ctx[((size_t)t * n_head + h0 + 16 + r) * 512 + wave * 64 + nt * 16 + l16] = acc1[nt][i] * inv1;
        }
}

// The wmma2 attention on CDNA matrix cores (gfx942 / gfx950, wave64 MFMA 16x16x16 f16): one token, 16 heads,
// 16 selected cells per step, four waves.  Each wave takes a 128-wide quarter of QK's K = 512 (partial scores summed
// in LDS) and owns 128 output columns (eight 16-column tiles).  Same arithmetic as mla_attn_wmma2_kernel: the F32
// query (scaled by a power of two per wave quarter and head) and the softmax probabilities are split into FP16
// high + residual, both products accumulate in F32, the online softmax is F32.
// MFMA 16x16x16 f16 operand layout (lane l, item i < 4): A[row = l % 16][k = 4 (l / 16) + i],
// B[k = 4 (l / 16) + i][col = l % 16], D[row = 4 (l / 16) + i][col = l % 16].
// The latent tile rows are padded by 4 halves so the PV B reads (4 rows apart per lane group) hit distinct banks.
constexpr int MF_LD = 512 + 4;
using mf_h4 = _Float16 __attribute__((ext_vector_type(4)));
using mf_f4 = float __attribute__((ext_vector_type(4)));
__global__ void __launch_bounds__(256) mla_attn_mfma_kernel(
        const float* __restrict__ q_abs, const uint16_t* __restrict__ lat,
        const int* __restrict__ cells_all, const int* __restrict__ n_sel_arr,
        int n_sel_max, int n_head, float scale, float* __restrict__ ctx, bool q8) {
#if defined(__gfx942__) || defined(__gfx950__)
    __shared__ __align__(16) _Float16 sl[16 * MF_LD];
    __shared__ __align__(16) _Float16 ph[16][16], pl[16][16];
    __shared__ float scores[4][16][16], qi[4][16], qmx[4][4][16];
    __shared__ float sm[16], denom[16], rescale[16];
    __shared__ int cells[16];
    const int tid = threadIdx.x, lane = tid & 63, wave = tid >> 6, l16 = lane & 15, g = lane >> 4;
    const int t = blockIdx.x, h0 = blockIdx.y * 16, ns = n_sel_arr[t];
    const int* cl = cells_all + (size_t) t * n_sel_max;
    // this lane's query values: head h0 + l16, columns wave * 128 + 16 kk + 4 g + i
    const float* qr = q_abs + ((size_t) t * n_head + h0 + l16) * 512 + wave * 128 + 4 * g;
    float qv[8][4];
    float mx = 0;
#pragma unroll
    for (int kk = 0; kk < 8; ++kk) {
        const float4 v = *(const float4*) (qr + 16 * kk);
        qv[kk][0] = v.x; qv[kk][1] = v.y; qv[kk][2] = v.z; qv[kk][3] = v.w;
        mx = fmaxf(mx, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
    }
    qmx[wave][g][l16] = mx;
    if (tid < 16) { sm[tid] = -INFINITY; denom[tid] = 0; }
    __syncthreads();
    mx = fmaxf(fmaxf(qmx[wave][0][l16], qmx[wave][1][l16]), fmaxf(qmx[wave][2][l16], qmx[wave][3][l16]));
    int ex = 0;
    if (mx > 0) { frexpf(mx, &ex); ex = max(-60, min(60, 14 - ex)); }
    const float f = ldexpf(1.0f, ex);
    if (g == 0) qi[wave][l16] = ldexpf(1.0f, -ex);
    mf_h4 qh[8], ql[8];
#pragma unroll
    for (int kk = 0; kk < 8; ++kk)
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float v = qv[kk][i] * f;
            qh[kk][i] = (_Float16) v;
            ql[kk][i] = (_Float16) (v - (float) qh[kk][i]);
        }
    mf_f4 acc[8];
#pragma unroll
    for (int nt = 0; nt < 8; ++nt) acc[nt] = mf_f4{0, 0, 0, 0};
    for (int s0 = 0; s0 < ns; s0 += 16) {
        __syncthreads();
        if (tid < 16) cells[tid] = s0 + tid < ns ? cl[s0 + tid] : -1;
        __syncthreads();
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int i = tid + 256 * k, r = i >> 6, col = (i & 63) * 8, cell = cells[r];
            const uint4 v = cell < 0 ? make_uint4(0, 0, 0, 0)
                : q8 ? lat8_h8(lat8_rec(lat, 512, cell), 512, col / 8)
                     : *(const uint4*) (lat + (size_t) cell * 512 + col);
            uint2* d = (uint2*) (&sl[r * MF_LD + col]);   // row stride 1032 bytes: 8-byte aligned only
            d[0] = make_uint2(v.x, v.y);
            d[1] = make_uint2(v.z, v.w);
        }
        __syncthreads();
        mf_f4 dot = {0, 0, 0, 0};
#pragma unroll
        for (int kk = 0; kk < 8; ++kk) {
            const mf_h4 b = *(const mf_h4*) (&sl[l16 * MF_LD + wave * 128 + 16 * kk + 4 * g]);
            dot = __builtin_amdgcn_mfma_f32_16x16x16f16(qh[kk], b, dot, 0, 0, 0);
            dot = __builtin_amdgcn_mfma_f32_16x16x16f16(ql[kk], b, dot, 0, 0, 0);
        }
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int row = 4 * g + i;
            scores[wave][row][l16] = dot[i] * qi[wave][row];
        }
        __syncthreads();
        {
            const int r = tid >> 4, col = tid & 15;
            float v = scores[0][r][col] + scores[1][r][col] + scores[2][r][col] + scores[3][r][col];
            v = cells[col] < 0 ? -INFINITY : v * scale;
            float m = v;
#pragma unroll
            for (int o = 8; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor(m, o, 16));
            const float old_m = sm[r], new_m = fmaxf(old_m, m);
            const float p = v == -INFINITY ? 0 : expf(v - new_m);
            float sum = p;
#pragma unroll
            for (int o = 8; o > 0; o >>= 1) sum += __shfl_xor(sum, o, 16);
            ph[r][col] = (_Float16) p;
            pl[r][col] = (_Float16) (p - (float) ph[r][col]);
            // every lane of the row group has read sm[r] above (the shuffles are a wave-wide exchange)
            if (col == 0) {
                const float sc = old_m == -INFINITY ? 0 : expf(old_m - new_m);
                rescale[r] = sc; denom[r] = denom[r] * sc + sum; sm[r] = new_m;
            }
        }
        __syncthreads();
        const mf_h4 a_hi = *(const mf_h4*) (&ph[l16][4 * g]), a_lo = *(const mf_h4*) (&pl[l16][4 * g]);
        float rs[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) rs[i] = rescale[4 * g + i];
#pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
#pragma unroll
            for (int i = 0; i < 4; ++i) acc[nt][i] *= rs[i];
            const int c = wave * 128 + nt * 16 + l16;
            mf_h4 b;
#pragma unroll
            for (int i = 0; i < 4; ++i) b[i] = sl[(4 * g + i) * MF_LD + c];
            acc[nt] = __builtin_amdgcn_mfma_f32_16x16x16f16(a_hi, b, acc[nt], 0, 0, 0);
            acc[nt] = __builtin_amdgcn_mfma_f32_16x16x16f16(a_lo, b, acc[nt], 0, 0, 0);
        }
    }
    __syncthreads();
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int r = 4 * g + i;
        const float inv = denom[r] > 0 ? 1 / denom[r] : 0;
        float* o = ctx + ((size_t) t * n_head + h0 + r) * 512 + wave * 128 + l16;
#pragma unroll
        for (int nt = 0; nt < 8; ++nt) o[nt * 16] = acc[nt][i] * inv;
    }
#else
    __builtin_trap();   // (only gfx942/gfx950 launch it: mla_wmma2_arch() == 5)
#endif
}

// Per device, the wave32 WMMA path (5: the wave64 MFMA twin on gfx942/gfx950): 0 not probed yet, 1 gfx12, 2 other gfx11 (gfx1100/1101/1102/1150),
// 4 gfx1151 (Strix Halo), 3 anything else (unsupported).
// Default wmma2 on gfx12 and gfx1151; other gfx11 stay on f16q.
int mla_wmma2_arch() {
    static std::atomic<int> cache[64]{};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) return 3;
    int c = cache[dev].load(std::memory_order_relaxed);
    if (!c) {
        cudaDeviceProp prop{};
        c = 3;
        if (cudaGetDeviceProperties(&prop, dev) == cudaSuccess) {
            const char* arch = prop.gcnArchName;
            if (std::strncmp(arch, "gfx1200", 7) == 0 || std::strncmp(arch, "gfx1201", 7) == 0)
                c = 1;
            else if (std::strncmp(arch, "gfx1151", 7) == 0)
                c = 4;
            else if (std::strncmp(arch, "gfx1100", 7) == 0 || std::strncmp(arch, "gfx1101", 7) == 0 ||
                     std::strncmp(arch, "gfx1102", 7) == 0 || std::strncmp(arch, "gfx1150", 7) == 0)
                c = 2;
            else if (std::strncmp(arch, "gfx950", 6) == 0 || std::strncmp(arch, "gfx942", 6) == 0)
                c = 5;
        }
        cache[dev].store(c, std::memory_order_relaxed);
    }
    return c;
}
#endif

// ---------------------------------------------------------------- the NextN block's caches over a prompt
// NV values a thread: 16 (n_embd <= 4096, glm5-next) or 32 (up to kMaxEmbd 8192); the same sums for n_embd <= 4096
// h[t] = rms(mean_s R[t][s]) * w (the final hidden state the draft block reads; head_prep's arithmetic)
template <int NV>
/* DPCT1110: The total declared local variable size in device function head_rows_kernel exceeds 128 bytes and may cause high register pressure. Consult with your hardware vendor to find the total register size available and adjust the code, or use smaller sub-group size to avoid high register pressure. */
__dpct_inline__ void head_rows_kernel(const float *__restrict__ R,
                                      const float *__restrict__ w, float eps,
                                      int E, float *__restrict__ h) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
auto &sred = *sycl::ext::oneapi::group_local_memory_for_overwrite<float[32]>(
    sycl::ext::oneapi::this_work_item::get_work_group<3>());
    const int t = item_ct1.get_group(2), tid = item_ct1.get_local_id(2);
    const float* Rt = R + (size_t) t * 4 * E;
    float v[NV];
    float ss = 0.0f;
    const int per = E / (int)item_ct1.get_local_range(2);
#pragma unroll
    for (int i = 0; i < NV; ++i) {
        if (i >= per) break;
        const int e = tid + i * (int)item_ct1.get_local_range(2);
        float acc = 0.0f;
#pragma unroll
        for (int s = 0; s < 4; ++s) acc += Rt[e + (size_t)E * s];
        acc = acc / 4.0f;
        v[i] = acc;
        ss += acc * acc;
    }
    ss = block_sum(ss, sred);
    const float inv = sycl::rsqrt(ss / (float)E + eps);
#pragma unroll
    for (int i = 0; i < NV; ++i) {
        if (i >= per) break;
        const int e = tid + i * (int)item_ct1.get_local_range(2);
        h[(size_t) t * E + e] = v[i] * inv * w[e];
    }
}
// out16[t] = [rms(emb[t]) * enorm, rms(h[t]) * hnorm] (FP16, 2E per row)
template <int NV>
/* DPCT1110: The total declared local variable size in device function mtp_in_rows_kernel exceeds 128 bytes and may cause high register pressure. Consult with your hardware vendor to find the total register size available and adjust the code, or use smaller sub-group size to avoid high register pressure. */
__dpct_inline__ void
mtp_in_rows_kernel(const float *__restrict__ emb, const float *__restrict__ h,
                   const float *__restrict__ enorm,
                   const float *__restrict__ hnorm, float eps, int E,
                   sycl::half *__restrict__ out) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
auto &sred = *sycl::ext::oneapi::group_local_memory_for_overwrite<float[32]>(
    sycl::ext::oneapi::this_work_item::get_work_group<3>());
    const int t = item_ct1.get_group(2), tid = item_ct1.get_local_id(2);
    float a[NV], b[NV];
    float sa = 0.0f, sb = 0.0f;
    const int per = E / (int)item_ct1.get_local_range(2);
#pragma unroll
    for (int i = 0; i < NV; ++i) {
        if (i >= per) break;
        const int e = tid + i * (int)item_ct1.get_local_range(2);
        a[i] = emb[(size_t) t * E + e];
        b[i] = h[(size_t) t * E + e];
        sa += a[i] * a[i];
        sb += b[i] * b[i];
    }
    sa = block_sum(sa, sred);
    sb = block_sum(sb, sred);
    const float ia = sycl::rsqrt(sa / (float)E + eps),
                ib = sycl::rsqrt(sb / (float)E + eps);
#pragma unroll
    for (int i = 0; i < NV; ++i) {
        if (i >= per) break;
        const int e = tid + i * (int)item_ct1.get_local_range(2);
        out[(size_t)t * 2 * E + e] =
            sycl::vec<float, 1>(a[i] * ia * enorm[e])
                .convert<sycl::half, sycl::rounding_mode::automatic>()[0];
        out[(size_t)t * 2 * E + E + e] =
            sycl::vec<float, 1>(b[i] * ib * hnorm[e])
                .convert<sycl::half, sycl::rounding_mode::automatic>()[0];
    }
}
// x[t] = rms(in[t]) * w, F32 and FP16
template <int NV>
/* DPCT1110: The total declared local variable size in device function rms_rows_kernel exceeds 128 bytes and may cause high register pressure. Consult with your hardware vendor to find the total register size available and adjust the code, or use smaller sub-group size to avoid high register pressure. */
__dpct_inline__ void rms_rows_kernel(const float *__restrict__ in,
                                     const float *__restrict__ w, float eps,
                                     int E, float *__restrict__ x,
                                     sycl::half *__restrict__ x16) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
auto &sred = *sycl::ext::oneapi::group_local_memory_for_overwrite<float[32]>(
    sycl::ext::oneapi::this_work_item::get_work_group<3>());
    const int t = item_ct1.get_group(2), tid = item_ct1.get_local_id(2);
    float v[NV];
    float ss = 0.0f;
    const int per = E / (int)item_ct1.get_local_range(2);
#pragma unroll
    for (int i = 0; i < NV; ++i) {
        if (i >= per) break;
        const int e = tid + i * (int)item_ct1.get_local_range(2);
        v[i] = in[(size_t) t * E + e];
        ss += v[i] * v[i];
    }
    ss = block_sum(ss, sred);
    const float inv = sycl::rsqrt(ss / (float)E + eps);
#pragma unroll
    for (int i = 0; i < NV; ++i) {
        if (i >= per) break;
        const int e = tid + i * (int)item_ct1.get_local_range(2);
        const float xv = v[i] * inv * w[e];
        x[(size_t) t * E + e] = xv;
        x16[(size_t)t * E + e] =
            sycl::vec<float, 1>(xv)
                .convert<sycl::half, sycl::rounding_mode::automatic>()[0];
    }
}

// ---------------------------------------------------------------- the routed experts
inline void topk_argmax(float *sel, int E, int k, int *out, float *s_bv,
                        int *s_bi) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    const int tid = item_ct1.get_local_id(2), lane = tid & 31, warp = tid >> 5,
              nw = item_ct1.get_local_range(2) >> 5;
    for (int r = 0; r < k; ++r) {
        float bv = -INFINITY;
        int bi = 0x7fffffff;
        for (int e = tid; e < E; e += item_ct1.get_local_range(2)) {
            const float v = sel[e];
            if (v > bv || (v == bv && e < bi)) {
                bv = v;
                bi = e;
            }
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            /* DPCT1108: '__shfl_xor_sync' was migrated with the experimental feature masked sub_group function which may not be supported by all compilers or runtimes. You may need to adjust the code. */
            const float ov = dpct::experimental::permute_sub_group_by_xor(
                0xffffffffu, sycl::ext::oneapi::this_work_item::get_sub_group(),
                bv, o);
            /* DPCT1108: '__shfl_xor_sync' was migrated with the experimental feature masked sub_group function which may not be supported by all compilers or runtimes. You may need to adjust the code. */
            const int oi = dpct::experimental::permute_sub_group_by_xor(
                0xffffffffu, sycl::ext::oneapi::this_work_item::get_sub_group(),
                bi, o);
            if (ov > bv || (ov == bv && oi < bi)) {
                bv = ov;
                bi = oi;
            }
        }
        if (lane == 0) {
            s_bv[warp] = bv;
            s_bi[warp] = bi;
        }
        /* DPCT1118: SYCL group functions and algorithms must be encountered in converged control flow. You may need to adjust the code. */
        /* DPCT1065: Consider replacing sycl::nd_item::barrier() with sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better performance if there is no access to global memory. */
        item_ct1.barrier();
        if (tid == 0) {
            float v = s_bv[0];
            int i = s_bi[0];
#pragma unroll
            for (int w = 1; w < nw; ++w)
                if (s_bv[w] > v || (s_bv[w] == v && s_bi[w] < i)) {
                    v = s_bv[w];
                    i = s_bi[w];
                }
            out[r] = i >= 0 && i < E && sycl::isfinite(v) ? i : -1;
            if (out[r] >= 0) sel[i] = -INFINITY;
        }
        /* DPCT1118: SYCL group functions and algorithms must be encountered in converged control flow. You may need to adjust the code. */
        /* DPCT1065: Consider replacing sycl::nd_item::barrier() with sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better performance if there is no access to global memory. */
        item_ct1.barrier();
    }
}

__dpct_inline__ void route_kernel(const float *__restrict__ logits,
                                  const float *__restrict__ bias, int E, int k,
                                  float w_scale, int norm_w,
                                  int *__restrict__ ids,
                                  float *__restrict__ w) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    const int t = item_ct1.get_group(2), tid = item_ct1.get_local_id(2);
    auto &s_p =
        *sycl::ext::oneapi::group_local_memory_for_overwrite<float[512]>(
            sycl::ext::oneapi::this_work_item::get_work_group<3>());
    auto &s_sel =
        *sycl::ext::oneapi::group_local_memory_for_overwrite<float[512]>(
            sycl::ext::oneapi::this_work_item::get_work_group<3>());
    auto &s_ids = *sycl::ext::oneapi::group_local_memory_for_overwrite<int[8]>(
        sycl::ext::oneapi::this_work_item::get_work_group<3>());
    auto &s_bv =
        *sycl::ext::oneapi::group_local_memory_for_overwrite<float[32]>(
            sycl::ext::oneapi::this_work_item::get_work_group<3>());
    auto &s_bi = *sycl::ext::oneapi::group_local_memory_for_overwrite<int[32]>(
        sycl::ext::oneapi::this_work_item::get_work_group<3>());
    auto &bad = *sycl::ext::oneapi::group_local_memory_for_overwrite<int>(
        sycl::ext::oneapi::this_work_item::get_work_group<3>());
    if (tid == 0) bad = 0;
    item_ct1.barrier(sycl::access::fence_space::local_space);
    for (int e = tid; e < E; e += item_ct1.get_local_range(2)) {
        const float p =
            1.0f / (1.0f + sycl::native::exp(-logits[(size_t)t * E + e]));
        s_p[e] = p;
        s_sel[e] = bias ? p + bias[e] : p;
        if (!sycl::isfinite((float)(logits[(size_t)t * E + e])) ||
            !sycl::isfinite(s_sel[e]))
            dpct::atomic_exchange<sycl::access::address_space::generic_space>(
                &bad, 1);
    }
    item_ct1.barrier(sycl::access::fence_space::local_space);
    topk_argmax(s_sel, E, k, s_ids, s_bv, s_bi);
    if (tid == 0) {
#pragma unroll
        for (int i = 0; i < k; ++i) bad |= s_ids[i] < 0 || s_ids[i] >= E;
        if (bad) {
            // Invalid rows contribute no counts. The host rejects them before planning/scattering.
#pragma unroll
            for (int i = 0; i < k; ++i) {
                ids[(size_t) t * k + i] = -1;
                w[(size_t) t * k + i] = 0.0f;
            }
            return;
        }
        double sum = 0.0;
#pragma unroll
        for (int i = 0; i < k; ++i) sum += (double)s_p[s_ids[i]];
        const float inv =
            (float)(norm_w ? 1.0 / sycl::fmax(sum, 6.103515625e-5) : 1.0);
#pragma unroll
        for (int i = 0; i < k; ++i) {
            ids[(size_t) t * k + i] = s_ids[i];
            w[(size_t) t * k + i] = (float) ((double) s_p[s_ids[i]] * inv * w_scale);
        }
    }
}

__dpct_inline__ void expert_count_kernel(const int *__restrict__ ids, int n,
                                         int *__restrict__ counts,
                                         int *__restrict__ rank) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    const int e = item_ct1.get_group(2), tid = item_ct1.get_local_id(2),
              lane = tid & 31, warp = tid >> 5;
    auto &s_wc = *sycl::ext::oneapi::group_local_memory_for_overwrite<int[8]>(
        sycl::ext::oneapi::this_work_item::get_work_group<3>());
    int base = 0;
    for (int c0 = 0; c0 < n; c0 += 256) {
        const int i = c0 + tid;
        const bool m = i < n && ids[i] == e;
        const unsigned ballot = sycl::reduce_over_group(
            sycl::ext::oneapi::this_work_item::get_sub_group(),
            (0xffffffffu &
             (0x1 << sycl::ext::oneapi::this_work_item::get_sub_group()
                         .get_local_linear_id())) &&
                    m
                ? (0x1 << sycl::ext::oneapi::this_work_item::get_sub_group()
                              .get_local_linear_id())
                : 0,
            sycl::ext::oneapi::plus<>());
        if (lane == 0) s_wc[warp] = sycl::popcount(ballot);
        /* DPCT1118: SYCL group functions and algorithms must be encountered in converged control flow. You may need to adjust the code. */
        /* DPCT1065: Consider replacing sycl::nd_item::barrier() with sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better performance if there is no access to global memory. */
        item_ct1.barrier();
        int off = base;
#pragma unroll
        for (int w2 = 0; w2 < warp; ++w2) off += s_wc[w2];
        if (m) rank[i] = off + sycl::popcount(ballot & ((1u << lane) - 1u));
        int tot = 0;
#pragma unroll
        for (int w2 = 0; w2 < 8; ++w2) tot += s_wc[w2];
        base += tot;
        /* DPCT1118: SYCL group functions and algorithms must be encountered in converged control flow. You may need to adjust the code. */
        /* DPCT1065: Consider replacing sycl::nd_item::barrier() with sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better performance if there is no access to global memory. */
        item_ct1.barrier();
    }
    if (tid == 0) counts[e] = base;
}

__dpct_inline__ void expert_scatter_kernel(const int *__restrict__ ids,
                                           const int *__restrict__ rank,
                                           const int *__restrict__ base, int n,
                                           int k, int *__restrict__ row_tok,
                                           int *__restrict__ pos) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    const int i = item_ct1.get_group(2) * item_ct1.get_local_range(2) +
                  item_ct1.get_local_id(2);
    if (i >= n) return;
    const int row = base[ids[i]] + rank[i];
    row_tok[row] = i / k;
    pos[i] = row;
}

// (h may be gu: each thread reads its gate and up values before it writes the one place they came from)
__dpct_inline__ void swiglu_rows_kernel(const float *gu, float *h, int rows,
                                        int n_ff, int ld_h, float limit) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    const int64_t i =
        (int64_t)item_ct1.get_group(2) * item_ct1.get_local_range(2) +
        item_ct1.get_local_id(2);
    if (i >= (int64_t) rows * n_ff) return;
    const int64_t r = i / n_ff;
    const int c = (int) (i - r * n_ff);
    const float* row = gu + r * 2 * n_ff;
    const float g = sycl::fmin(row[c], limit);
    const float u = sycl::fmin(sycl::fmax(row[n_ff + c], -limit), limit);
    h[r * ld_h + c] = (g / (1.0f + sycl::native::exp(-g))) * u;
}

// the same rows, FP16 out with its own stride (the Volta grouped-WMMA down product reads its activations as FP16)
__dpct_inline__ void swiglu_rows_h16_kernel(const float *gu, uint16_t *h,
                                            int rows, int n_ff, int ld_h,
                                            float limit) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    const int64_t i =
        (int64_t)item_ct1.get_group(2) * item_ct1.get_local_range(2) +
        item_ct1.get_local_id(2);
    if (i >= (int64_t) rows * n_ff) return;
    const int64_t r = i / n_ff;
    const int c = (int) (i - r * n_ff);
    const float* row = gu + r * 2 * n_ff;
    const float g = sycl::fmin(row[c], limit);
    const float u = sycl::fmin(sycl::fmax(row[n_ff + c], -limit), limit);
    h[r * ld_h + c] = sycl::bit_cast<unsigned short, sycl::half>(
        sycl::vec<float, 1>((g / (1.0f + sycl::native::exp(-g))) * u)
            .convert<sycl::half, sycl::rounding_mode::rte>()[0]);
}

__dpct_inline__ void swiglu_f16_kernel(const float *__restrict__ gate,
                                       const float *__restrict__ up,
                                       sycl::half *__restrict__ h, int64_t n,
                                       float limit) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    const int64_t i =
        (int64_t)item_ct1.get_group(2) * item_ct1.get_local_range(2) +
        item_ct1.get_local_id(2);
    if (i >= n) return;
    const float g = sycl::fmin(gate[i], limit);
    const float u = sycl::fmin(sycl::fmax(up[i], -limit), limit);
    h[i] = sycl::vec<float, 1>((g / (1.0f + sycl::native::exp(-g))) * u)
               .convert<sycl::half, sycl::rounding_mode::automatic>()[0];
}

// ffn[t] += sum over t's routes j whose sorted row is in [lo, hi) of w[j] * out[row - base] (in route order)
__dpct_inline__ void moe_combine_add_kernel(const float *__restrict__ out,
                                            int base, int lo, int hi,
                                            const int *__restrict__ pos,
                                            const float *__restrict__ w, int k,
                                            int E, float *__restrict__ ffn) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    const int t = item_ct1.get_group(2);
    auto &s_pos = *sycl::ext::oneapi::group_local_memory_for_overwrite<int[8]>(
        sycl::ext::oneapi::this_work_item::get_work_group<3>());
    auto &s_w = *sycl::ext::oneapi::group_local_memory_for_overwrite<float[8]>(
        sycl::ext::oneapi::this_work_item::get_work_group<3>());
    auto &s_n = *sycl::ext::oneapi::group_local_memory_for_overwrite<int>(
        sycl::ext::oneapi::this_work_item::get_work_group<3>());
    if (item_ct1.get_local_id(2) == 0) {
        int n = 0;
        for (int j = 0; j < k; ++j) {
            const int p = pos[t * k + j];
            if (p >= lo && p < hi) {
                s_pos[n] = p - base;
                s_w[n] = w[t * k + j];
                ++n;
            }
        }
        s_n = n;
    }
    /* DPCT1065: Consider replacing sycl::nd_item::barrier() with sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better performance if there is no access to global memory. */
    item_ct1.barrier();
    const int n = s_n;
    if (n == 0) return;
    for (int e = item_ct1.get_local_id(2); e < E;
         e += item_ct1.get_local_range(2)) {
        float m = 0.0f;
#pragma unroll
        for (int j = 0; j < n; ++j) m += s_w[j] * out[(size_t)s_pos[j] * E + e];
        ffn[(size_t) t * E + e] += m;
    }
}

__dpct_inline__ void moe_combine_kernel(const float *__restrict__ out,
                                        const int *__restrict__ pos,
                                        const float *__restrict__ w,
                                        const float *__restrict__ sh, int k,
                                        int E, float *__restrict__ ffn) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    const int t = item_ct1.get_group(2);
    auto &s_pos = *sycl::ext::oneapi::group_local_memory_for_overwrite<int[8]>(
        sycl::ext::oneapi::this_work_item::get_work_group<3>());
    auto &s_w = *sycl::ext::oneapi::group_local_memory_for_overwrite<float[8]>(
        sycl::ext::oneapi::this_work_item::get_work_group<3>());
    if (item_ct1.get_local_id(2) < k) {
        s_pos[item_ct1.get_local_id(2)] = pos[t * k + item_ct1.get_local_id(2)];
        s_w[item_ct1.get_local_id(2)] = w[t * k + item_ct1.get_local_id(2)];
    }
    item_ct1.barrier(sycl::access::fence_space::local_space);
    for (int e = item_ct1.get_local_id(2); e < E;
         e += item_ct1.get_local_range(2)) {
        float m = 0.0f;
#pragma unroll
        for (int j = 0; j < k; ++j) m += s_w[j] * out[(size_t)s_pos[j] * E + e];
        ffn[(size_t) t * E + e] = m + (sh ? sh[(size_t) t * E + e] : 0.0f);
    }
}

}  // namespace

int launch_errors() { return g_errors.load(std::memory_order_relaxed); }

void bf16_to_f32(const uint16_t *src, float *dst, int64_t n,
                 dpct::queue_ptr s) {
    if (n <= 0) return;
    {
        auto exp_props = sycl::ext::oneapi::experimental::properties{
            sycl::ext::oneapi::experimental::use_root_sync};

        s->parallel_for<dpct_kernel_name<class bf16_to_f32_kernel_98ab6b>>(
            sycl::nd_range<3>(sycl::range(1, 1, nblk(n)) *
                                  sycl::range(1, 1, 256),
                              sycl::range(1, 1, 256)),
            exp_props, [=](sycl::nd_item<3> item_ct1) {
                bf16_to_f32_kernel(src, dst, n);
            });
    }
    check("bf16_to_f32");
}

void bf16_to_f16(const uint16_t *src, void *dst, int64_t n, dpct::queue_ptr s) {
    if (n <= 0) return;
    {
        auto exp_props = sycl::ext::oneapi::experimental::properties{
            sycl::ext::oneapi::experimental::use_root_sync};
        dpct::has_capability_or_fail(s->get_device(), {sycl::aspect::fp16});

        s->parallel_for<dpct_kernel_name<class bf16_to_f16_kernel_662f63>>(
            sycl::nd_range<3>(sycl::range(1, 1, nblk(n)) *
                                  sycl::range(1, 1, 256),
                              sycl::range(1, 1, 256)),
            exp_props, [=](sycl::nd_item<3> item_ct1) {
                bf16_to_f16_kernel(src, (sycl::half *)dst, n);
            });
    }
    check("bf16_to_f16");
}

void f32_to_f16(const float *src, void *dst, int64_t n, dpct::queue_ptr s) {
    if (n <= 0) return;
    {
        auto exp_props = sycl::ext::oneapi::experimental::properties{
            sycl::ext::oneapi::experimental::use_root_sync};
        dpct::has_capability_or_fail(s->get_device(), {sycl::aspect::fp16});

        s->parallel_for<dpct_kernel_name<class f32_to_f16_kernel_d70b2a>>(
            sycl::nd_range<3>(sycl::range(1, 1, nblk(n)) *
                                  sycl::range(1, 1, 256),
                              sycl::range(1, 1, 256)),
            exp_props, [=](sycl::nd_item<3> item_ct1) {
                f32_to_f16_kernel(src, (sycl::half *)dst, n);
            });
    }
    check("f32_to_f16");
}

void embed_rows(const float *emb, float *R, int T, int n_embd,
                dpct::queue_ptr s) {
    if (T <= 0) return;
    {
        auto exp_props = sycl::ext::oneapi::experimental::properties{
            sycl::ext::oneapi::experimental::use_root_sync};

        s->parallel_for<dpct_kernel_name<class embed_rows_kernel_3497e5>>(
            sycl::nd_range<3>(sycl::range(1, 1, nblk((int64_t)T * 4 * n_embd)) *
                                  sycl::range(1, 1, 256),
                              sycl::range(1, 1, 256)),
            exp_props, [=](sycl::nd_item<3> item_ct1) {
                embed_rows_kernel(emb, R, T, n_embd);
            });
    }
    check("embed_rows");
}

void hc_update(const float *block_out, float *R, const float *post,
               const float *comb, float *ss, int T, int n_embd,
               dpct::queue_ptr s) {
    if (T <= 0) return;
    {
        auto exp_props = sycl::ext::oneapi::experimental::properties{
            sycl::ext::oneapi::experimental::use_root_sync};

        s->parallel_for<dpct_kernel_name<class hc_update_kernel_5cf96a>>(
            sycl::nd_range<3>(sycl::range(1, 1, T) * sycl::range(1, 1, 256),
                              sycl::range(1, 1, 256)),
            exp_props,
            [=](sycl::nd_item<3> item_ct1) [[sycl::reqd_sub_group_size(32)]] {
                hc_update_kernel(block_out, R, post, comb, ss, n_embd);
            });
    }
    check("hc_update");
}

void hc_finish(const HcFinishArgs &a, dpct::queue_ptr s) {
    if (a.T <= 0) return;
    if (a.n_embd > 16 * 256 || a.n_embd % 256 != 0) {
        std::fprintf(stderr, "glm_batch hc_finish: n_embd %d unsupported\n", a.n_embd);
        g_errors.fetch_add(1, std::memory_order_relaxed);
        return;
    }
    {
        auto exp_props = sycl::ext::oneapi::experimental::properties{
            sycl::ext::oneapi::experimental::use_root_sync};
        dpct::has_capability_or_fail(s->get_device(), {sycl::aspect::fp16});

        s->parallel_for<dpct_kernel_name<class hc_finish_kernel_6980cf>>(
            sycl::nd_range<3>(sycl::range(1, 1, a.T) * sycl::range(1, 1, 256),
                              sycl::range(1, 1, 256)),
            exp_props,
            [=](sycl::nd_item<3> item_ct1) [[sycl::reqd_sub_group_size(32)]] {
                hc_finish_kernel(a);
            });
    }
    check("hc_finish");
}

void kda_conv(const float *const proj[3], const float *const conv_w[3],
              const float *conv_state, float *const out[3], int T, int d_inner,
              int d_conv, dpct::queue_ptr s) {
    if (T <= 0) return;
    Ptr3 p{{proj[0], proj[1], proj[2]}}, w{{conv_w[0], conv_w[1], conv_w[2]}};
    WPtr3 o{{out[0], out[1], out[2]}};
    const dpct::dim3 grid(nblk(d_inner),
                          (unsigned)((T + kConvRun - 1) / kConvRun), 3);
    switch (d_conv - 1) {
    case 0: {
        auto exp_props = sycl::ext::oneapi::experimental::properties{
            sycl::ext::oneapi::experimental::use_root_sync};

        s->parallel_for<dpct_kernel_name<class kda_conv_kernel_e21db1,
                                         dpct_kernel_scalar<0>>>(
            sycl::nd_range<3>(grid * sycl::range(1, 1, 256),
                              sycl::range(1, 1, 256)),
            exp_props, [=](sycl::nd_item<3> item_ct1) {
                kda_conv_kernel<0>(p, w, conv_state, o, T, d_inner);
            });
    } break;
    case 1: {
        auto exp_props = sycl::ext::oneapi::experimental::properties{
            sycl::ext::oneapi::experimental::use_root_sync};

        s->parallel_for<dpct_kernel_name<class kda_conv_kernel_74a6ed,
                                         dpct_kernel_scalar<1>>>(
            sycl::nd_range<3>(grid * sycl::range(1, 1, 256),
                              sycl::range(1, 1, 256)),
            exp_props, [=](sycl::nd_item<3> item_ct1) {
                kda_conv_kernel<1>(p, w, conv_state, o, T, d_inner);
            });
    } break;
    case 2: {
        auto exp_props = sycl::ext::oneapi::experimental::properties{
            sycl::ext::oneapi::experimental::use_root_sync};

        s->parallel_for<dpct_kernel_name<class kda_conv_kernel_7d5f6a,
                                         dpct_kernel_scalar<2>>>(
            sycl::nd_range<3>(grid * sycl::range(1, 1, 256),
                              sycl::range(1, 1, 256)),
            exp_props, [=](sycl::nd_item<3> item_ct1) {
                kda_conv_kernel<2>(p, w, conv_state, o, T, d_inner);
            });
    } break;
    case 3: {
        auto exp_props = sycl::ext::oneapi::experimental::properties{
            sycl::ext::oneapi::experimental::use_root_sync};

        s->parallel_for<dpct_kernel_name<class kda_conv_kernel_c96478,
                                         dpct_kernel_scalar<3>>>(
            sycl::nd_range<3>(grid * sycl::range(1, 1, 256),
                              sycl::range(1, 1, 256)),
            exp_props, [=](sycl::nd_item<3> item_ct1) {
                kda_conv_kernel<3>(p, w, conv_state, o, T, d_inner);
            });
    } break;
    case 4: {
        auto exp_props = sycl::ext::oneapi::experimental::properties{
            sycl::ext::oneapi::experimental::use_root_sync};

        s->parallel_for<dpct_kernel_name<class kda_conv_kernel_89dcf8,
                                         dpct_kernel_scalar<4>>>(
            sycl::nd_range<3>(grid * sycl::range(1, 1, 256),
                              sycl::range(1, 1, 256)),
            exp_props, [=](sycl::nd_item<3> item_ct1) {
                kda_conv_kernel<4>(p, w, conv_state, o, T, d_inner);
            });
    } break;
    case 5: {
        auto exp_props = sycl::ext::oneapi::experimental::properties{
            sycl::ext::oneapi::experimental::use_root_sync};

        s->parallel_for<dpct_kernel_name<class kda_conv_kernel_e1cf91,
                                         dpct_kernel_scalar<5>>>(
            sycl::nd_range<3>(grid * sycl::range(1, 1, 256),
                              sycl::range(1, 1, 256)),
            exp_props, [=](sycl::nd_item<3> item_ct1) {
                kda_conv_kernel<5>(p, w, conv_state, o, T, d_inner);
            });
    } break;
    case 6: {
        auto exp_props = sycl::ext::oneapi::experimental::properties{
            sycl::ext::oneapi::experimental::use_root_sync};

        s->parallel_for<dpct_kernel_name<class kda_conv_kernel_60d8a7,
                                         dpct_kernel_scalar<6>>>(
            sycl::nd_range<3>(grid * sycl::range(1, 1, 256),
                              sycl::range(1, 1, 256)),
            exp_props, [=](sycl::nd_item<3> item_ct1) {
                kda_conv_kernel<6>(p, w, conv_state, o, T, d_inner);
            });
    } break;
    case 7: {
        auto exp_props = sycl::ext::oneapi::experimental::properties{
            sycl::ext::oneapi::experimental::use_root_sync};

        s->parallel_for<dpct_kernel_name<class kda_conv_kernel_23f2b4,
                                         dpct_kernel_scalar<7>>>(
            sycl::nd_range<3>(grid * sycl::range(1, 1, 256),
                              sycl::range(1, 1, 256)),
            exp_props, [=](sycl::nd_item<3> item_ct1) {
                kda_conv_kernel<7>(p, w, conv_state, o, T, d_inner);
            });
    } break;
        default:
            std::fprintf(stderr, "glm batch: kda_conv: d_conv %d unsupported (1..8)\n", d_conv);
            g_errors.fetch_add(1, std::memory_order_relaxed);
            break;
    }
    check("kda_conv");
}

void kda_conv_state(const float *const proj[3], float *conv_state, int T,
                    int d_inner, int d_conv, dpct::queue_ptr s) {
    if (T <= 0) return;
    Ptr3 p{{proj[0], proj[1], proj[2]}};
    {
        auto exp_props = sycl::ext::oneapi::experimental::properties{
            sycl::ext::oneapi::experimental::use_root_sync};

        s->parallel_for<dpct_kernel_name<class kda_conv_state_kernel_513201>>(
            sycl::nd_range<3>(sycl::range(1, 1, nblk(3 * (int64_t)d_inner)) *
                                  sycl::range(1, 1, 256),
                              sycl::range(1, 1, 256)),
            exp_props, [=](sycl::nd_item<3> item_ct1) {
                kda_conv_state_kernel(p, conv_state, T, d_inner, d_conv);
            });
    }
    check("kda_conv_state");
}

void kda_rec(const float *q, const float *k, const float *v,
             const float *g1_raw, const float *dt_bias, const float *ssm_a,
             float lower_bound, const float *beta_raw, float *state,
             const float *g2_raw, const float *norm_w, float eps, int n_head,
             int T, void *out16, dpct::queue_ptr s) {
    if (T <= 0) return;
    {
        auto exp_props = sycl::ext::oneapi::experimental::properties{
            sycl::ext::oneapi::experimental::use_root_sync};
        dpct::has_capability_or_fail(s->get_device(), {sycl::aspect::fp16});

        s->parallel_for<dpct_kernel_name<class kda_rec_kernel_bcf433>>(
            sycl::nd_range<3>(sycl::range(1, 1, n_head) *
                                  sycl::range(1, 1, 256),
                              sycl::range(1, 1, 256)),
            exp_props,
            [=](sycl::nd_item<3> item_ct1) [[sycl::reqd_sub_group_size(32)]] {
                kda_rec_kernel(q, k, v, g1_raw, dt_bias, ssm_a, lower_bound,
                               beta_raw, state, g2_raw, norm_w, eps, n_head, T,
                               (sycl::half *)out16);
            });
    }
    check("kda_rec");
}

void kda_rec_split(float *q, float *k, float *v, float *g1_raw,
                   const float *dt_bias, const float *ssm_a, float lower_bound,
                   const float *beta_raw, float *state, const float *g2_raw,
                   const float *norm_w, float eps, int n_head, int T,
                   void *out16, dpct::queue_ptr s, int kv_split) {
    if (T <= 0) return;
#if defined(MAYA_USE_HIP)
    const unsigned nblk = (unsigned) ((T * n_head + 3) / 4);
    kda_prep_hip_kernel<<<nblk, 128, 0, s>>>(q, k, g1_raw, dt_bias, ssm_a, lower_bound, n_head, T);
#else
    {
        auto exp_props = sycl::ext::oneapi::experimental::properties{
            sycl::ext::oneapi::experimental::use_root_sync};

        s->parallel_for<dpct_kernel_name<class kda_prep_kernel_d80552>>(
            sycl::nd_range<3>(sycl::range(1, (unsigned)n_head, (unsigned)T) *
                                  sycl::range(1, 1, 128),
                              sycl::range(1, 1, 128)),
            exp_props,
            [=](sycl::nd_item<3> item_ct1) [[sycl::reqd_sub_group_size(32)]] {
                kda_prep_kernel(q, k, g1_raw, dt_bias, ssm_a, lower_bound,
                                n_head);
            });
    }
#endif
    if (maya::gpuport::kda_rec_chunked(q, k, v, g1_raw, beta_raw, state, n_head, T, s)) {
        // the port's kernel wrote the raw outputs over the values and the state
    } else if (kv_split == 8)
    {
        auto exp_props = sycl::ext::oneapi::experimental::properties{
            sycl::ext::oneapi::experimental::use_root_sync};

        s->parallel_for<dpct_kernel_name<class kda_rec_split_kernel_133814,
                                         dpct_kernel_scalar<16>>>(
            sycl::nd_range<3>(sycl::range(1, 8, (unsigned)n_head) *
                                  sycl::range(1, 1, 256),
                              sycl::range(1, 1, 256)),
            exp_props, [=](sycl::nd_item<3> item_ct1) {
                kda_rec_split_kernel<16>(q, k, v, g1_raw, beta_raw, state,
                                         n_head, T);
            });
    } else {
        auto exp_props = sycl::ext::oneapi::experimental::properties{
            sycl::ext::oneapi::experimental::use_root_sync};

        s->parallel_for<dpct_kernel_name<class kda_rec_split_kernel_a0cced,
                                         dpct_kernel_scalar<32>>>(
            sycl::nd_range<3>(sycl::range(1, 4, (unsigned)n_head) *
                                  sycl::range(1, 1, 256),
                              sycl::range(1, 1, 256)),
            exp_props, [=](sycl::nd_item<3> item_ct1) {
                kda_rec_split_kernel<32>(q, k, v, g1_raw, beta_raw, state,
                                         n_head, T);
            });
    }
#if defined(MAYA_USE_HIP)
    kda_out_hip_kernel<<<nblk, 128, 0, s>>>(v, g2_raw, norm_w, eps, n_head, T, (__half*) out16);
#else
    {
        auto exp_props = sycl::ext::oneapi::experimental::properties{
            sycl::ext::oneapi::experimental::use_root_sync};
        dpct::has_capability_or_fail(s->get_device(), {sycl::aspect::fp16});

        s->parallel_for<dpct_kernel_name<class kda_out_kernel_a2d9ad>>(
            sycl::nd_range<3>(sycl::range(1, (unsigned)n_head, (unsigned)T) *
                                  sycl::range(1, 1, 128),
                              sycl::range(1, 1, 128)),
            exp_props,
            [=](sycl::nd_item<3> item_ct1) [[sycl::reqd_sub_group_size(32)]] {
                kda_out_kernel(v, g2_raw, norm_w, eps, n_head,
                               (sycl::half *)out16);
            });
    }
#endif
    check("kda_rec_split");
}

void dsa_prep(const DsaPrepArgs &a, dpct::queue_ptr s) {
    if (a.T <= 0) return;
    /* DPCT1049: The work-group size passed to the SYCL kernel may exceed the limit. To get the device limit, query info::device::max_work_group_size. Adjust the work-group size if needed. */
    {
        auto exp_props = sycl::ext::oneapi::experimental::properties{
            sycl::ext::oneapi::experimental::use_root_sync};
        dpct::has_capability_or_fail(s->get_device(), {sycl::aspect::fp16});

        s->parallel_for<dpct_kernel_name<class dsa_prep_kernel_603f46>>(
            sycl::nd_range<3>(sycl::range(1, 3, (unsigned)a.T) *
                                  sycl::range(1, 1, 512),
                              sycl::range(1, 1, 512)),
            exp_props,
            [=](sycl::nd_item<3> item_ct1) [[sycl::reqd_sub_group_size(32)]] {
                dsa_prep_kernel(a);
            });
    }
    check("dsa_prep");
}

void dsa_pool(const float *ik_cache, const float *ig_cache, const float *ape,
              float *pooled, int idx_key, int kpool, int pool0, int n,
              dpct::queue_ptr s, int ring) {
    if (n <= 0) return;
    /* DPCT1049: The work-group size passed to the SYCL kernel may exceed the limit. To get the device limit, query info::device::max_work_group_size. Adjust the work-group size if needed. */
    {
        auto exp_props = sycl::ext::oneapi::experimental::properties{
            sycl::ext::oneapi::experimental::use_root_sync};

        s->parallel_for<dpct_kernel_name<class dsa_pool_kernel_449085>>(
            sycl::nd_range<3>(sycl::range(1, 1, n) *
                                  sycl::range(1, 1, ((idx_key + 31) / 32) * 32),
                              sycl::range(1, 1, ((idx_key + 31) / 32) * 32)),
            exp_props, [=](sycl::nd_item<3> item_ct1) {
                dsa_pool_kernel(ik_cache, ig_cache, ape, pooled, idx_key, kpool,
                                pool0, ring);
            });
    }
    check("dsa_pool");
}

#if !defined(MAYA_USE_HIP)
// The tiled kernel's scores on the FP16 tensor cores (the default on CUDA; MAYA_GLM_DSA_SCORE=2 as well): the same tile - 4 tokens' 128 (token,
// head) query rows against 64 pools, the whole 128-long k in shared memory as FP16 - eight warps of 16 rows x 64 pools
// (four m16n16k16 accumulators), FP32 sums; the epilogue as the tiled one's (relu(dot) * w over the 32 heads, FP32).
constexpr int TC_LDA = 128 + 8, TC_LDC = 64 + 4;
constexpr size_t dsa_tc_smem() {
    return std::max((size_t) (128 + 64) * TC_LDA * 2, (size_t) 128 * TC_LDC * 4);
}
/* DPCT1110: The total declared local variable size in device function dsa_score_tc_kernel exceeds 128 bytes and may cause high register pressure. Consult with your hardware vendor to find the total register size available and adjust the code, or use smaller sub-group size to avoid high register pressure. */
__dpct_inline__ void dsa_score_tc_kernel(const float *__restrict__ iq,
                                         const float *__restrict__ pooled,
                                         const float *__restrict__ iw, int p0,
                                         int kpool, int T, int max_vis,
                                         float *__restrict__ score,
                                         int score_ld, uint8_t *dpct_local) {
#if defined(DPCT_COMPATIBILITY_TEMP) && DPCT_COMPATIBILITY_TEMP < 700
    // Pascal (sm_6x): no tensor cores - dsa_score takes the FP32 tiled kernel there (major < 7), never this one
#else
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();

    constexpr int H = 32, K = 128;
    auto sm_raw = (unsigned char *)dpct_local;
    sycl::half *As = (sycl::half *)sm_raw;   // [128 rows][TC_LDA]
    sycl::half *Bs = As + 128 * TC_LDA;      // [64 pools][TC_LDA]
    float* Cs = (float*) sm_raw;             // [128 rows][TC_LDC] (after the products)
    const int t0 = item_ct1.get_group(1) * TS_T,
              pbeg = item_ct1.get_group(2) * TS_P;
    const int t_last = sycl::min(T, t0 + TS_T) - 1;
    if (pbeg >= (p0 + t_last + 1) / kpool) return;
    const int tid = item_ct1.get_local_id(2), warp = tid >> 5;
    for (int i = tid; i < 128 * (K / 4); i += 256) {
        const int r = i / (K / 4), k = (i % (K / 4)) * 4, t = t0 + (r >> 5);
        sycl::float4 v = sycl::float4(0.f, 0.f, 0.f, 0.f);
        if (t < T) v =
            *(const sycl::float4 *)(iq + ((size_t)t * H + (r & 31)) * K + k);
        sycl::half2 *d = (sycl::half2 *)(As + r * TC_LDA + k);
        d[0] = sycl::float2(v.x(), v.y())
                   .convert<sycl::half, sycl::rounding_mode::rte>();
        d[1] = sycl::float2(v.z(), v.w())
                   .convert<sycl::half, sycl::rounding_mode::rte>();
    }
    for (int i = tid; i < 64 * (K / 4); i += 256) {
        const int pp = i / (K / 4), k = (i % (K / 4)) * 4, p = pbeg + pp;
        sycl::float4 v = sycl::float4(0.f, 0.f, 0.f, 0.f);
        if (p < max_vis) v =
            *(const sycl::float4 *)(pooled + (size_t)p * K + k);
        sycl::half2 *d = (sycl::half2 *)(Bs + pp * TC_LDA + k);
        d[0] = sycl::float2(v.x(), v.y())
                   .convert<sycl::half, sycl::rounding_mode::rte>();
        d[1] = sycl::float2(v.z(), v.w())
                   .convert<sycl::half, sycl::rounding_mode::rte>();
    }
    item_ct1.barrier(sycl::access::fence_space::local_space);
    /* DPCT1135: Please check if joint_matrix implementations support the combination of data type and matrix shape type in the target hardware. */
    dpct::experimental::matrix::joint_matrix<
        dpct::experimental::matrix::accumulator, 16, 16, 16, float>
        acc[4];
#pragma unroll
    for (int n = 0; n < 4; ++n)
        sycl::ext::oneapi::experimental::matrix::joint_matrix_fill(
            sycl::ext::oneapi::this_work_item::get_sub_group(), acc[n].get(),
            0.0f);
#pragma unroll
    for (int k = 0; k < K; k += 16) {
        /* DPCT1135: Please check if joint_matrix implementations support the combination of data type and matrix shape type in the target hardware. */
        dpct::experimental::matrix::joint_matrix<
            dpct::experimental::matrix::a, 16, 16, 16, sycl::half,
            dpct::experimental::matrix::row_major>
            a;
        sycl::ext::oneapi::experimental::matrix::joint_matrix_load(
            sycl::ext::oneapi::this_work_item::get_sub_group(), a.get(),
            sycl::address_space_cast<sycl::access::address_space::generic_space,
                                     sycl::access::decorated::no,
                                     const sycl::half>(As + warp * 16 * TC_LDA +
                                                       k),
            TC_LDA);
#pragma unroll
        for (int n = 0; n < 4; ++n) {
            /* DPCT1135: Please check if joint_matrix implementations support the combination of data type and matrix shape type in the target hardware. */
            dpct::experimental::matrix::joint_matrix<
                dpct::experimental::matrix::b, 16, 16, 16, sycl::half,
                dpct::experimental::matrix::col_major>
                b;
            sycl::ext::oneapi::experimental::matrix::joint_matrix_load(
                sycl::ext::oneapi::this_work_item::get_sub_group(), b.get(),
                sycl::address_space_cast<
                    sycl::access::address_space::generic_space,
                    sycl::access::decorated::no, const sycl::half>(
                    Bs + n * 16 * TC_LDA + k),
                TC_LDA);
            sycl::ext::oneapi::experimental::matrix::joint_matrix_mad(
                sycl::ext::oneapi::this_work_item::get_sub_group(),
                acc[n].get(), a.get(), b.get(), acc[n].get());
        }
    }
    item_ct1.barrier(
        sycl::access::fence_space::local_space); // (the operands are dead: the
                                                 // same storage holds the dots)
#pragma unroll
    for (int n = 0; n < 4; ++n)
        sycl::ext::oneapi::experimental::matrix::joint_matrix_store(
            sycl::ext::oneapi::this_work_item::get_sub_group(), acc[n].get(),
            sycl::address_space_cast<sycl::access::address_space::generic_space,
                                     sycl::access::decorated::no, float>(
                Cs + warp * 16 * TC_LDC + n * 16),
            TC_LDC, sycl::ext::oneapi::experimental::matrix::layout::row_major);
    item_ct1.barrier(sycl::access::fence_space::local_space);
    {   // 256 threads = 4 tokens x 64 pools: relu(dot) * w summed over the token's 32 heads
        const int ot = tid >> 6, op = tid & 63, tok = t0 + ot, p = pbeg + op;
        if (tok < T && p < (p0 + tok + 1) / kpool) {
            float sum = 0.0f;
#pragma unroll
            for (int h = 0; h < H; ++h) sum +=
                sycl::fmax(Cs[(ot * 32 + h) * TC_LDC + op], 0.0f) *
                iw[(size_t)tok * H + h];
            score[(size_t) tok * score_ld + p] = sum;
        }
    }
#endif
}
#endif

void dsa_score(const float *iq, const float *pooled, const float *iw,
               int key_dim, int idx_heads, int p0, int kpool, int T,
               int max_vis, float *score, int score_ld, dpct::queue_ptr s) {
    if (T <= 0 || max_vis <= 0) return;
    // MAYA_GLM_DSA_SCORE=0: the warp-per-pool kernel (the tiled one needs idx_heads 32 and key_dim 128)
    static const bool tiled = [] {
        const char* v = getenv("MAYA_GLM_DSA_SCORE");
        return v == nullptr || std::atoi(v) != 0;
    }();
#if !defined(MAYA_USE_HIP)
    // (the default on CUDA; MAYA_GLM_DSA_SCORE=1: the FP32 tiled kernel, 0: the warp kernel) - 27K prompt dsa_index
    // 826 / 826 -> 495 / 495 ms, prompt 36.9 / 37.0 -> 36.6 / 36.6 s, the needle answered
    static const bool tc = getenv("MAYA_GLM_DSA_SCORE") == nullptr || std::atoi(getenv("MAYA_GLM_DSA_SCORE")) == 2;
    if (tc && idx_heads == 32 && key_dim == 128) {
        // per device (a split's cards each need the shared-memory opt-in; Pascal has no tensor cores): 0 not looked
        // at yet, 1 the tensor-core kernel, -1 the FP32 tiled one
        static int tc_dev[16] = {};
        int dev = 0;
        dev = dpct::get_current_device_id();
        if (dev < 0 || dev >= 16) dev = 0;
        if (tc_dev[dev] == 0) {
            int major = 0;
            major = dpct::get_device(dev).get_major_version();
            /* DPCT1027: The call to cudaFuncSetAttribute was replaced with 0 because SYCL currently does not support corresponding setting. */
            tc_dev[dev] = major >= 7 && 0 == 0 ? 1 : -1;
            /* DPCT1026: The call to cudaGetLastError was removed because this functionality is redundant in SYCL. */
        }
        if (tc_dev[dev] > 0) {
            {
                auto exp_props = sycl::ext::oneapi::experimental::properties{
                    sycl::ext::oneapi::experimental::use_root_sync};
                dpct::has_capability_or_fail(s->get_device(),
                                             {sycl::aspect::fp16});

                s->submit([&](sycl::handler &cgh) {
                    sycl::local_accessor<uint8_t, 1> dpct_local_acc_ct1(
                        sycl::range(dsa_tc_smem()), cgh);

                    cgh.parallel_for<
                        dpct_kernel_name<class dsa_score_tc_kernel_dcb8e2>>(
                        sycl::nd_range<3>(
                            sycl::range(
                                1, (unsigned)((T + TS_T - 1) / TS_T),
                                (unsigned)((max_vis + TS_P - 1) / TS_P)) *
                                sycl::range(1, 1, 256),
                            sycl::range(1, 1, 256)),
                        exp_props, [=](sycl::nd_item<3> item_ct1) {
                            dsa_score_tc_kernel(
                                iq, pooled, iw, p0, kpool, T, max_vis, score,
                                score_ld,
                                dpct_local_acc_ct1
                                    .get_multi_ptr<
                                        sycl::access::decorated::no>()
                                    .get());
                        });
                });
            }
            check("dsa_score_tc");
            return;
        }
    }
#endif
    if (tiled && idx_heads == 32 && key_dim == 128) {
        {
            auto exp_props = sycl::ext::oneapi::experimental::properties{
                sycl::ext::oneapi::experimental::use_root_sync};

            s->parallel_for<
                dpct_kernel_name<class dsa_score_tiled_kernel_6f6912>>(
                sycl::nd_range<3>(
                    sycl::range(1, (unsigned)((T + TS_T - 1) / TS_T),
                                (unsigned)((max_vis + TS_P - 1) / TS_P)) *
                        sycl::range(1, 1, 256),
                    sycl::range(1, 1, 256)),
                exp_props, [=](sycl::nd_item<3> item_ct1) {
                    dsa_score_tiled_kernel(iq, pooled, iw, p0, kpool, T,
                                           max_vis, score, score_ld);
                });
        }
        check("dsa_score_tiled");
        return;
    }
    /* DPCT1083: The size of local memory in the migrated code may be different from the original code. Check that the allocated memory size in the migrated code is correct. */
    const size_t smem =
        ((size_t)idx_heads * key_dim + idx_heads) * sizeof(float);
    {
        auto exp_props = sycl::ext::oneapi::experimental::properties{
            sycl::ext::oneapi::experimental::use_root_sync};

        s->submit([&](sycl::handler &cgh) {
            sycl::local_accessor<uint8_t, 1> dpct_local_acc_ct1(
                sycl::range(smem), cgh);

            cgh.parallel_for<dpct_kernel_name<class dsa_score_kernel_f6530e>>(
                sycl::nd_range<3>(
                    sycl::range(
                        1, (unsigned)T,
                        (unsigned)((max_vis + SCORE_POOLS - 1) / SCORE_POOLS)) *
                        sycl::range(1, 1, 256),
                    sycl::range(1, 1, 256)),
                exp_props,
                [=](sycl::nd_item<3> item_ct1)
                    [[sycl::reqd_sub_group_size(32)]] {
                        dsa_score_kernel(
                            iq, pooled, iw, key_dim, idx_heads, p0, kpool,
                            score, score_ld,
                            dpct_local_acc_ct1
                                .get_multi_ptr<sycl::access::decorated::no>()
                                .get());
                    });
        });
    }
    check("dsa_score");
}

void dsa_select(const float *score, int score_ld, int p0, int kpool,
                int top_pools_max, int tail, int T, int n_sel_max, int *cells,
                int *n_sel, dpct::queue_ptr s) {
    if (T <= 0) return;
    /* DPCT1049: The work-group size passed to the SYCL kernel may exceed the limit. To get the device limit, query info::device::max_work_group_size. Adjust the work-group size if needed. */
    {
        auto exp_props = sycl::ext::oneapi::experimental::properties{
            sycl::ext::oneapi::experimental::use_root_sync};

        s->parallel_for<dpct_kernel_name<class dsa_select_kernel_b6b20e>>(
            sycl::nd_range<3>(sycl::range(1, 1, T) * sycl::range(1, 1, 1024),
                              sycl::range(1, 1, 1024)),
            exp_props, [=](sycl::nd_item<3> item_ct1) {
                dsa_select_kernel(score, score_ld, p0, kpool, top_pools_max,
                                  tail, n_sel_max, cells, n_sel);
            });
    }
    check("dsa_select");
}

#if !defined(MAYA_USE_HIP)
#include "glm_prompt_dsa_engine.dp.hpp" // dsa_indexer
#else
bool dsa_indexer(const float*, const float*, const float*, int, int, int, int, int, int, float*, int, int, int, int,
                 int*, int*, cudaStream_t) {
    return false;
}
#endif

bool mla_decode_v70(const float *q_abs, const uint16_t *lat, const int *cells,
                    int n_sel, int n_head, int kv_lora, float scale, float *ctx,
                    float *part, int part_cap, dpct::queue_ptr s, bool lat_q8) {
#if defined(MAYA_USE_HIP)
    (void) q_abs, (void) lat, (void) cells, (void) n_sel, (void) n_head, (void) kv_lora, (void) scale, (void) ctx;
    (void) part, (void) part_cap, (void) s, (void) lat_q8;
    return false;   // (Volta only)
#else
    // Volta (sm_70 / sm_72) only, and the v70 kernel's shapes; MAYA_GLM_MLA_V70=0: the F32 split kernel (A/B)
    static const bool want = [] {
        const char* v = getenv("MAYA_GLM_MLA_V70");
        return v == nullptr || std::atoi(v) != 0;
    }();
    if (!want || kv_lora != 512 || n_head % T2_H != 0 || n_sel <= 0 || part == nullptr) return false;
    int dev = 0;
    dev = dpct::get_current_device_id();
    if (dev >= 16) return false;
    static int ok[16] = {};
    static int sms[16] = {};
    if (ok[dev] == 0) {
        int major = 0, minor = 0;
        major = dpct::get_device(dev).get_major_version();
        minor = dpct::get_device(dev).get_minor_version();
        sms[dev] = dpct::get_device(dev).get_max_compute_units();
        ok[dev] = major == 7 && minor < 5 &&
                          /* DPCT1027: The call to cudaFuncSetAttribute was replaced with 0 because SYCL currently does not support corresponding setting. */
                          0 == 0
                      ? 1
                      : -1;
        /* DPCT1026: The call to cudaGetLastError was removed because this functionality is redundant in SYCL. */
        if (ok[dev] == 1)
            std::fprintf(stderr,
                         "glm_batch: CUDA%d decode attention: the split "
                         "one-pass kernel (mma.m8n8k4)\n",
                         dev);
    }
    if (ok[dev] != 1) return false;
    // splits of whole 32-cell tiles, about one block a multiprocessor over the head groups (MAYA_GLM_MLA_V70_SPLITS:
    // the splits a head group wants), at most 64 (the combine's weights) and the partial buffer's capacity
    static const int want_splits = [] {
        const char* v = getenv("MAYA_GLM_MLA_V70_SPLITS");
        return v ? std::max(1, std::atoi(v)) : 0;
    }();
    const int groups = n_head / T2_H;
    const int target = std::min(64, std::min(part_cap, want_splits > 0 ? want_splits : std::max(1, sms[dev] / groups)));
    const int tiles = (n_sel + T2_C - 1) / T2_C;
    const int cblk = T2_C * ((tiles + target - 1) / target);
    const int n_split = (n_sel + cblk - 1) / cblk;
    {
        auto exp_props = sycl::ext::oneapi::experimental::properties{
            sycl::ext::oneapi::experimental::use_root_sync};
        dpct::has_capability_or_fail(s->get_device(), {sycl::aspect::fp16});

        s->submit([&](sycl::handler &cgh) {
            sycl::local_accessor<uint8_t, 1> dpct_local_acc_ct1(
                sycl::range(kV7Smem), cgh);

            cgh.parallel_for<dpct_kernel_name<class mla_attn_v70_kernel_1d5c84,
                                              dpct_kernel_scalar<true>>>(
                sycl::nd_range<3>(
                    sycl::range(1, (unsigned)groups, (unsigned)n_split) *
                        sycl::range(1, 1, 256),
                    sycl::range(1, 1, 256)),
                exp_props,
                [=](sycl::nd_item<3> item_ct1)
                    [[sycl::reqd_sub_group_size(32)]] {
                        mla_attn_v70_kernel<true>(
                            q_abs, lat, cells, nullptr, n_sel, n_head, scale,
                            ctx, lat_q8,
                            dpct_local_acc_ct1
                                .get_multi_ptr<sycl::access::decorated::no>()
                                .get(),
                            cblk, part);
                    });
        });
    }
    {
        auto exp_props = sycl::ext::oneapi::experimental::properties{
            sycl::ext::oneapi::experimental::use_root_sync};

        s->parallel_for<dpct_kernel_name<class mla_dec_combine_kernel_c4589e>>(
            sycl::nd_range<3>(
                sycl::range(1, (unsigned)(kv_lora / 128), (unsigned)n_head) *
                    sycl::range(1, 1, 128),
                sycl::range(1, 1, 128)),
            exp_props,
            [=](sycl::nd_item<3> item_ct1) [[sycl::reqd_sub_group_size(32)]] {
                mla_dec_combine_kernel(part, n_split, n_head, ctx);
            });
    }
    return true;
#endif
}

// whether the rows' v70 attention runs on this device (Volta sm_70/sm_72, the kernel's shared memory); the device
// check once, shared by mla_rows_v70_ok and mla_attend_rows_v70 (as mla_decode_v70's ok[16])
#if !defined(MAYA_USE_HIP)
static bool v70_rows_ready(int dev) {
    static int ok[16] = {};
    if (ok[dev] == 0) {
        int major = 0, minor = 0;
        major = dpct::get_device(dev).get_major_version();
        minor = dpct::get_device(dev).get_minor_version();
        ok[dev] = major == 7 && minor < 5 &&
                          /* DPCT1027: The call to cudaFuncSetAttribute was replaced with 0 because SYCL currently does not support corresponding setting. */
                          0 == 0
                      ? 1
                      : -1;
        /* DPCT1026: The call to cudaGetLastError was removed because this functionality is redundant in SYCL. */
        if (ok[dev] == 1)
            std::fprintf(stderr, "glm_batch: CUDA%d the rows' attention: the split one-pass kernel (mma.m8n8k4)\n", dev);
    }
    return ok[dev] == 1;
}
#endif

// glmf's mla_rows_ok's Volta tier: this device runs mla_attend_rows_v70 (sm_70, kv_lora 512, the opt-outs as
// mla_decode_v70's: MAYA_GLM_MLA_V70=0 keeps the rows per-row)
bool mla_rows_v70_ok(int kv_lora) {
#if defined(MAYA_USE_HIP)
    (void) kv_lora;
    return false;   // (Volta only)
#else
    static const bool want = [] {
        const char* v = getenv("MAYA_GLM_MLA_V70");
        return v == nullptr || std::atoi(v) != 0;
    }();
    if (!want || kv_lora != 512) return false;
    int dev = 0;
    dev = dpct::get_current_device_id();
    if (dev >= 16) return false;
    return v70_rows_ready(dev);
#endif
}

// the batched rows' attention on Volta (glmf::mla_attend_rows's second tier, as mla_split_attend's): up to kV7RTok
// rows a launch, each its own latents and cells, at most kV7NC splits a row into the caller's part
// (mla_rows_part_floats a token) and the merge into ctx.  The arithmetic is mla_decode_v70's per tile; a row's
// splits are its own 16 slots (mla_decode_v70 targets the SM count), so its sums match mla()'s only to rounding
bool mla_attend_rows_v70(const float *q_abs, int64_t q_stride,
                         const uint16_t *const *lat, const int *const *cells,
                         const int *n_sel, int T, int n_head, int qk_nope,
                         int kv_lora, float *ctx, int64_t ctx_stride,
                         float *part, int part_tokens, dpct::queue_ptr s,
                         bool lat_q8) {
#if defined(MAYA_USE_HIP)
    (void) q_abs, (void) q_stride, (void) lat, (void) cells, (void) n_sel, (void) T, (void) n_head, (void) qk_nope;
    (void) kv_lora, (void) ctx, (void) ctx_stride, (void) part, (void) part_tokens, (void) s, (void) lat_q8;
    return false;   // (Volta only)
#else
    if (T < 1 || n_head % T2_H != 0 || part == nullptr || part_tokens < 1 || !mla_rows_v70_ok(kv_lora)) return false;
    const int G = std::max(1, std::min(part_tokens, kV7RTok));
    const float scale = 1.0f / std::sqrt((float) qk_nope);   // (mla_split_attend's v70 tier's scale)
    for (int t0 = 0; t0 < T; t0 += G) {
        const int nt = std::min(G, T - t0);
        MlaV7Rows rt{};
        for (int i = 0; i < nt; ++i) {
            rt.n_sel[i] = n_sel[t0 + i];
            rt.lat[i] = lat[t0 + i];
            rt.cells[i] = cells[t0 + i];
        }
        {
            auto exp_props = sycl::ext::oneapi::experimental::properties{
                sycl::ext::oneapi::experimental::use_root_sync};
            dpct::has_capability_or_fail(s->get_device(), {sycl::aspect::fp16});

            s->submit([&](sycl::handler &cgh) {
                sycl::local_accessor<uint8_t, 1> dpct_local_acc_ct1(
                    sycl::range(kV7Smem), cgh);

                auto q_abs_size_t_t0_q_stride_ct0 =
                    q_abs + (size_t)t0 * q_stride;

                cgh.parallel_for<
                    dpct_kernel_name<class mla_attn_rows_v70_kernel_43e580>>(
                    sycl::nd_range<3>(sycl::range((unsigned)nt,
                                                  (unsigned)(n_head / T2_H),
                                                  (unsigned)kV7NC) *
                                          sycl::range(1, 1, 256),
                                      sycl::range(1, 1, 256)),
                    exp_props,
                    [=](sycl::nd_item<3> item_ct1) [[sycl::reqd_sub_group_size(
                        32)]] {
                        mla_attn_rows_v70_kernel(
                            q_abs_size_t_t0_q_stride_ct0, q_stride, rt, n_head,
                            scale, part, lat_q8,
                            dpct_local_acc_ct1
                                .get_multi_ptr<sycl::access::decorated::no>()
                                .get());
                    });
            });
        }
        {
            auto exp_props = sycl::ext::oneapi::experimental::properties{
                sycl::ext::oneapi::experimental::use_root_sync};

            s->submit([&](sycl::handler &cgh) {
                auto ctx_size_t_t0_ctx_stride_ct3 =
                    ctx + (size_t)t0 * ctx_stride;

                cgh.parallel_for<
                    dpct_kernel_name<class mla_dec_combine_rows_v70_6e4956>>(
                    sycl::nd_range<3>(sycl::range((unsigned)nt,
                                                  (unsigned)(kv_lora / 128),
                                                  (unsigned)n_head) *
                                          sycl::range(1, 1, 128),
                                      sycl::range(1, 1, 128)),
                    exp_props,
                    [=](sycl::nd_item<3> item_ct1)
                        [[sycl::reqd_sub_group_size(32)]] {
                            mla_dec_combine_rows_v70(
                                part, rt, n_head, ctx_size_t_t0_ctx_stride_ct3,
                                ctx_stride);
                        });
            });
        }
    }
    return true;
#endif
}

void mla_attn(const float *q_abs, const uint16_t *lat, const int *cells,
              const int *n_sel, int n_sel_max, int n_head, int kv_lora,
              float scale, int T, float *ctx, dpct::queue_ptr s,
              bool lat_q8) try {
    if (T <= 0) return;
    if (kv_lora != 512 || n_head % MB_HG != 0) {
        std::fprintf(stderr, "glm_batch mla_attn: kv_lora %d / n_head %d unsupported\n", kv_lora, n_head);
        g_errors.fetch_add(1, std::memory_order_relaxed);
        return;
    }
    const dpct::dim3 grid((unsigned)T, (unsigned)(n_head / MB_HG));
#if !defined(MAYA_USE_HIP)
    // per device, the prompt attention kernel: 0 not chosen yet, 1 tensor cores with O in shared memory (91 KB: Volta,
    // and Ampere+ with MAYA_GLM_PREFILL_ATTN=wmma), 2 tensor cores with O in registers (58 KB: Turing, sm_75 - its
    // rescale assumes the sm_75+ fragment layout), 3 mma.sync, 32 heads a block (Ampere and newer), -1 the F32 kernel
    static int tc_ok[16] = {};
    int dev = 0;
    dev = dpct::get_current_device_id();
    if (dev < 0 || dev >= 16) dev = 0;
    // MAYA_GLM_PREFILL_ATTN=f32: the F32 kernel; =tcreg: the register kernel on sm_75+ (A/B, e.g. on Ampere); =wmma:
    // the 91 KB kernel on Ampere+ instead of the mma.sync one;
    // MAYA_GLM_PREFILL_ATTN_CHECK=1 (debug): the chosen tensor-core kernel and the F32 one, compared
    static const char* attn_mode = getenv("MAYA_GLM_PREFILL_ATTN");
    static const bool f32_only = attn_mode != nullptr && std::strcmp(attn_mode, "f32") == 0;
    static const bool want_reg = attn_mode != nullptr && std::strcmp(attn_mode, "tcreg") == 0;
    static const bool want_wmma = attn_mode != nullptr && std::strcmp(attn_mode, "wmma") == 0;
    static const bool want_mma64 = attn_mode != nullptr && std::strcmp(attn_mode, "mma64") == 0;
    static const bool check_tc = getenv("MAYA_GLM_PREFILL_ATTN_CHECK") != nullptr;
    if (tc_ok[dev] == 0) {
        int major = 0, minor = 0;
        major = dpct::get_device(dev).get_major_version();
        minor = dpct::get_device(dev).get_minor_version();
        const bool reg_layout = major * 10 + minor >= 75;   // the register kernel's fragment layout
        const auto fits = [](const void* k, size_t bytes) {
            /* DPCT1027: The call to cudaFuncSetAttribute was replaced with 0 because SYCL currently does not support corresponding setting. */
            const bool ok = 0 == 0;
            /* DPCT1026: The call to cudaGetLastError was removed because this functionality is redundant in SYCL. */
            return ok;
        };
        tc_ok[dev] = -1;
        if (major >= 8 && want_mma64 && n_head % M64_H == 0 &&
            fits((const void *)dpct::wrapper_register(
                     mla_attn_mma64_kernel_wrapper)
                     .get(),
                 kM64Smem))
            tc_ok[dev] = 4;
        else if (major >= 8 && !want_reg && !want_wmma && n_head % MT_H == 0 &&
                 fits((const void *)dpct::wrapper_register(
                          mla_attn_mma_kernel_wrapper)
                          .get(),
                      kMtSmem))
            tc_ok[dev] = 3;
        else if (major >= 7 && !(want_reg && reg_layout) &&
                 fits((const void *)dpct::wrapper_register(
                          mla_attn_tc_kernel_wrapper)
                          .get(),
                      kTcSmem))
            tc_ok[dev] = 1;
        else if (reg_layout && fits((const void *)dpct::wrapper_register(
                                        mla_attn_tc_reg_kernel_wrapper)
                                        .get(),
                                    kTcRegSmem))
            tc_ok[dev] = 2;
        std::fprintf(stderr, "glm_batch: CUDA%d prompt attention on the %s\n", dev,
                     f32_only || tc_ok[dev] < 0 ? "F32 cores"
                     : tc_ok[dev] == 2          ? "tensor cores (context in registers)"
                     : tc_ok[dev] == 4          ? "tensor cores (mma.sync, 64 heads a block)"
                     : tc_ok[dev] == 3          ? "tensor cores (mma.sync, 32 heads a block)"
                                                : "tensor cores");
    }
    if (tc_ok[dev] > 0 && !f32_only) {
        // Volta: the two-pass kernel, 32 heads a block, unless MAYA_GLM_PREFILL_ATTN=tc (the 16-head one).  V100,
        // Maya-S24, 27K prompts: dsa_attn 22.5 / 23.2 -> 12.2 / 12.5 s, the prompt's GPU time 78.5 / 82.1 -> 70.5 /
        // 72.3 s; rel L2 against the F32 kernel 4.4-5.2e-5 (the 16-head one's)
        static const bool want_tc2 = attn_mode == nullptr || std::strcmp(attn_mode, "tc") != 0;
        // the shared-memory attribute is per GPU: set on each one (once set only on the first, a split's later GPUs
        // failed the launch and their layers read stale attention)
        static int tc2_ok[16] = {};
        if (tc2_ok[dev] == 0) {
            /* DPCT1027: The call to cudaFuncSetAttribute was replaced with 0 because SYCL currently does not support corresponding setting. */
            tc2_ok[dev] = 0 == 0 ? 1 : -1;
            /* DPCT1026: The call to cudaGetLastError was removed because this functionality is redundant in SYCL. */
        }
        // the one-pass kernel (mla_attn_v70_kernel) by default on Volta (sm_70 / sm_72); MAYA_GLM_PREFILL_ATTN=tc2:
        // the two-pass one.  Maya-S24, one V100: dsa_attn of a 27K prompt 6.87 -> 4.09 s, prompts 2K / 8K / 27K +4 / +9 /
        // +9 %; KL against tc2 0.0119 where the exact F32 kernel's is 0.0124; needles 6 / 6 at 40K and 100K (128K context)
        static const bool want_v70 = attn_mode == nullptr || std::strcmp(attn_mode, "v70") == 0;
        static int v70_ok[16] = {};
        if (v70_ok[dev] == 0) {
            int major = 0, minor = 0;
            major = dpct::get_device(dev).get_major_version();
            minor = dpct::get_device(dev).get_minor_version();
            v70_ok[dev] =
                want_v70 && major == 7 && minor < 5 &&
                        /* DPCT1027: The call to cudaFuncSetAttribute was replaced with 0 because SYCL currently does not support corresponding setting. */
                        0 == 0
                    ? 1
                    : -1;
            /* DPCT1026: The call to cudaGetLastError was removed because this functionality is redundant in SYCL. */
            if (v70_ok[dev] == 1)
                std::fprintf(stderr, "glm_batch: CUDA%d prompt attention: the one-pass kernel (mma.m8n8k4)\n", dev);
        }
        if (tc_ok[dev] == 1 && v70_ok[dev] == 1 && n_head % T2_H == 0)
        {
            auto exp_props = sycl::ext::oneapi::experimental::properties{
                sycl::ext::oneapi::experimental::use_root_sync};
            dpct::has_capability_or_fail(s->get_device(), {sycl::aspect::fp16});

            s->submit([&](sycl::handler &cgh) {
                sycl::local_accessor<uint8_t, 1> dpct_local_acc_ct1(
                    sycl::range(kV7Smem), cgh);

                cgh.parallel_for<
                    dpct_kernel_name<class mla_attn_v70_kernel_24ae6c,
                                     dpct_kernel_scalar<false>>>(
                    sycl::nd_range<3>(
                        sycl::range(1, (unsigned)(n_head / T2_H), (unsigned)T) *
                            sycl::range(1, 1, 256),
                        sycl::range(1, 1, 256)),
                    exp_props,
                    [=](sycl::nd_item<3> item_ct1) [[sycl::reqd_sub_group_size(
                        32)]] {
                        mla_attn_v70_kernel<false>(
                            q_abs, lat, cells, n_sel, n_sel_max, n_head, scale,
                            ctx, lat_q8,
                            dpct_local_acc_ct1
                                .get_multi_ptr<sycl::access::decorated::no>()
                                .get(),
                            0, nullptr);
                    });
            });
        } else if (tc_ok[dev] == 1 && want_tc2 && tc2_ok[dev] == 1 &&
                   n_head % T2_H == 0)
        {
            auto exp_props = sycl::ext::oneapi::experimental::properties{
                sycl::ext::oneapi::experimental::use_root_sync};
            dpct::has_capability_or_fail(s->get_device(), {sycl::aspect::fp16});

            s->submit([&](sycl::handler &cgh) {
                sycl::local_accessor<uint8_t, 1> dpct_local_acc_ct1(
                    sycl::range(kT2Smem), cgh);

                cgh.parallel_for<
                    dpct_kernel_name<class mla_attn_tc2_kernel_6da606>>(
                    sycl::nd_range<3>(
                        sycl::range(1, (unsigned)(n_head / T2_H), (unsigned)T) *
                            sycl::range(1, 1, 256),
                        sycl::range(1, 1, 256)),
                    exp_props,
                    [=](sycl::nd_item<3> item_ct1) [[sycl::reqd_sub_group_size(
                        32)]] {
                        mla_attn_tc2_kernel(
                            q_abs, lat, cells, n_sel, n_sel_max, n_head, scale,
                            ctx, lat_q8,
                            dpct_local_acc_ct1
                                .get_multi_ptr<sycl::access::decorated::no>()
                                .get());
                    });
            });
        } else if (tc_ok[dev] == 4)
            /* DPCT1049: The work-group size passed to the SYCL kernel may exceed the limit. To get the device limit, query info::device::max_work_group_size. Adjust the work-group size if needed. */
        {
            auto exp_props = sycl::ext::oneapi::experimental::properties{
                sycl::ext::oneapi::experimental::use_root_sync};
            dpct::has_capability_or_fail(s->get_device(), {sycl::aspect::fp16});

            s->submit([&](sycl::handler &cgh) {
                sycl::local_accessor<uint8_t, 1> dpct_local_acc_ct1(
                    sycl::range(kM64Smem), cgh);

                cgh.parallel_for<
                    dpct_kernel_name<class mla_attn_mma64_kernel_4d6333>>(
                    sycl::nd_range<3>(sycl::range(1, (unsigned)(n_head / M64_H),
                                                  (unsigned)T) *
                                          sycl::range(1, 1, 512),
                                      sycl::range(1, 1, 512)),
                    exp_props,
                    [=](sycl::nd_item<3> item_ct1) [[sycl::reqd_sub_group_size(
                        32)]] {
                        mla_attn_mma64_kernel(
                            q_abs, lat, cells, n_sel, n_sel_max, n_head, scale,
                            ctx, lat_q8,
                            dpct_local_acc_ct1
                                .get_multi_ptr<sycl::access::decorated::no>()
                                .get());
                    });
            });
        } else if (tc_ok[dev] == 3)
        {
            auto exp_props = sycl::ext::oneapi::experimental::properties{
                sycl::ext::oneapi::experimental::use_root_sync};
            dpct::has_capability_or_fail(s->get_device(), {sycl::aspect::fp16});

            s->submit([&](sycl::handler &cgh) {
                sycl::local_accessor<uint8_t, 1> dpct_local_acc_ct1(
                    sycl::range(kMtSmem), cgh);

                cgh.parallel_for<
                    dpct_kernel_name<class mla_attn_mma_kernel_a5ecf5>>(
                    sycl::nd_range<3>(
                        sycl::range(1, (unsigned)(n_head / MT_H), (unsigned)T) *
                            sycl::range(1, 1, 256),
                        sycl::range(1, 1, 256)),
                    exp_props,
                    [=](sycl::nd_item<3> item_ct1) [[sycl::reqd_sub_group_size(
                        32)]] {
                        mla_attn_mma_kernel(
                            q_abs, lat, cells, n_sel, n_sel_max, n_head, scale,
                            ctx, lat_q8,
                            dpct_local_acc_ct1
                                .get_multi_ptr<sycl::access::decorated::no>()
                                .get());
                    });
            });
        } else if (tc_ok[dev] == 2)
        {
            auto exp_props = sycl::ext::oneapi::experimental::properties{
                sycl::ext::oneapi::experimental::use_root_sync};
            dpct::has_capability_or_fail(s->get_device(), {sycl::aspect::fp16});

            s->submit([&](sycl::handler &cgh) {
                sycl::local_accessor<uint8_t, 1> dpct_local_acc_ct1(
                    sycl::range(kTcRegSmem), cgh);

                cgh.parallel_for<
                    dpct_kernel_name<class mla_attn_tc_reg_kernel_10561b>>(
                    sycl::nd_range<3>(grid * sycl::range(1, 1, 256),
                                      sycl::range(1, 1, 256)),
                    exp_props,
                    [=](sycl::nd_item<3> item_ct1) [[sycl::reqd_sub_group_size(
                        32)]] {
                        mla_attn_tc_reg_kernel(
                            q_abs, lat, cells, n_sel, n_sel_max, n_head, scale,
                            ctx, lat_q8,
                            dpct_local_acc_ct1
                                .get_multi_ptr<sycl::access::decorated::no>()
                                .get());
                    });
            });
        } else {
            auto exp_props = sycl::ext::oneapi::experimental::properties{
                sycl::ext::oneapi::experimental::use_root_sync};
            dpct::has_capability_or_fail(s->get_device(), {sycl::aspect::fp16});

            s->submit([&](sycl::handler &cgh) {
                sycl::local_accessor<uint8_t, 1> dpct_local_acc_ct1(
                    sycl::range(kTcSmem), cgh);

                cgh.parallel_for<
                    dpct_kernel_name<class mla_attn_tc_kernel_9981ad>>(
                    sycl::nd_range<3>(grid * sycl::range(1, 1, 256),
                                      sycl::range(1, 1, 256)),
                    exp_props,
                    [=](sycl::nd_item<3> item_ct1) [[sycl::reqd_sub_group_size(
                        32)]] {
                        mla_attn_tc_kernel(
                            q_abs, lat, cells, n_sel, n_sel_max, n_head, scale,
                            ctx, lat_q8,
                            dpct_local_acc_ct1
                                .get_multi_ptr<sycl::access::decorated::no>()
                                .get());
                    });
            });
        }
        check("mla_attn_tc");
        if (check_tc) {
            const size_t n = (size_t) T * n_head * 512;
            float* ref = nullptr;
            if (DPCT_CHECK_ERROR(ref = sycl::malloc_device<float>(
                                     n, dpct::get_in_order_queue())) == 0) {
                {
                    auto exp_props =
                        sycl::ext::oneapi::experimental::properties{
                            sycl::ext::oneapi::experimental::use_root_sync};
                    dpct::has_capability_or_fail(s->get_device(),
                                                 {sycl::aspect::fp16});

                    s->submit([&](sycl::handler &cgh) {
                        sycl::local_accessor<uint8_t, 1> dpct_local_acc_ct1(
                            sycl::range(kF32Smem), cgh);

                        cgh.parallel_for<
                            dpct_kernel_name<class mla_attn_kernel_97a1f6>>(
                            sycl::nd_range<3>(grid * sycl::range(1, 1, 256),
                                              sycl::range(1, 1, 256)),
                            exp_props,
                            [=](sycl::nd_item<3> item_ct1)
                                [[sycl::reqd_sub_group_size(32)]] {
                                    mla_attn_kernel(
                                        q_abs, lat, cells, n_sel, n_sel_max,
                                        n_head, scale, ref, lat_q8,
                                        dpct_local_acc_ct1
                                            .get_multi_ptr<
                                                sycl::access::decorated::no>()
                                            .get());
                                });
                    });
                }
                std::vector<float> A(n), B(n);
                s->wait();
                dpct::get_in_order_queue().memcpy(A.data(), ctx,
                                                  n * sizeof(float)).wait();
                dpct::get_in_order_queue()
                    .memcpy(B.data(), ref, n * sizeof(float))
                    .wait();
                sycl::free((void *) ref, dpct::get_in_order_queue());
                double num = 0, den = 0, worst = 0;
                for (size_t r = 0; r < (size_t) T * n_head; ++r) {
                    double rn = 0, rd = 0;
                    for (int j = 0; j < 512; ++j) {
                        const double d = (double) A[r * 512 + j] - B[r * 512 + j];
                        rn += d * d;
                        rd += (double) B[r * 512 + j] * B[r * 512 + j];
                    }
                    num += rn;
                    den += rd;
                    worst = std::max(worst, std::sqrt(rn / std::max(1e-30, rd)));
                }
                std::fprintf(stderr, "glm_batch attention check: %d tokens, rel L2 %.3e, worst head %.3e\n", T,
                             std::sqrt(num / std::max(1e-30, den)), worst);
            }
            /* DPCT1026: The call to cudaGetLastError was removed because this functionality is redundant in SYCL. */
        }
        return;
    }
#endif
    if (maya::gpuport::prompt_attn_xmx(q_abs, lat, cells, n_sel, n_sel_max, T, n_head, scale, ctx, lat_q8, s)) {
        check("mla_attn");
        return;
    }
    {
        auto exp_props = sycl::ext::oneapi::experimental::properties{
            sycl::ext::oneapi::experimental::use_root_sync};
        dpct::has_capability_or_fail(s->get_device(), {sycl::aspect::fp16});

        s->submit([&](sycl::handler &cgh) {
            sycl::local_accessor<uint8_t, 1> dpct_local_acc_ct1(
                sycl::range(kF32Smem), cgh);

            cgh.parallel_for<dpct_kernel_name<class mla_attn_kernel_c8072c>>(
                sycl::nd_range<3>(grid * sycl::range(1, 1, 256),
                                  sycl::range(1, 1, 256)),
                exp_props,
                [=](sycl::nd_item<3> item_ct1)
                    [[sycl::reqd_sub_group_size(32)]] {
                        mla_attn_kernel(
                            q_abs, lat, cells, n_sel, n_sel_max, n_head, scale,
                            ctx, lat_q8,
                            dpct_local_acc_ct1
                                .get_multi_ptr<sycl::access::decorated::no>()
                                .get());
                    });
        });
    }
    check("mla_attn");
}
catch (sycl::exception const &exc) {
  std::cerr << exc.what() << "Exception caught at file:" << __FILE__
            << ", line:" << __LINE__ << std::endl;
  std::exit(1);
}

#if defined(MAYA_USE_HIP)
void mla_attn_f16q(const uint16_t* q16, const uint16_t* lat, const int* cells, const int* n_sel, int n_sel_max,
                   int n_head, int kv_lora, float scale, int T, float* ctx, cudaStream_t s, bool lat_q8) {
    if (T <= 0) return;
    if (kv_lora != 512 || n_head % HW_HG != 0) {
        std::fprintf(stderr, "glm_batch mla_attn_f16q: kv_lora %d / n_head %d unsupported\n", kv_lora, n_head);
        g_errors.fetch_add(1, std::memory_order_relaxed);
        return;
    }
    // kHwSmem is below the 64 KiB a workgroup may take without opting in
    const dim3 grid((unsigned) T, (unsigned) (n_head / HW_HG));
    mla_attn_wmma_kernel<<<grid, 256, kHwSmem, s>>>((const _Float16*) q16, lat, cells, n_sel, n_sel_max, n_head, scale, ctx,
                                                    lat_q8);
    check("mla_attn_wmma");
}

bool mla_wmma2_supported() { const int a = mla_wmma2_arch(); return a == 1 || a == 2 || a == 4; }
bool mla_wmma2_default() { const int a = mla_wmma2_arch(); return a == 1 || a == 2 || a == 4; }
bool mla_mfma_supported() { return mla_wmma2_arch() == 5; }

void mla_attn_wmma2(const float* q_abs, const uint16_t* lat, const int* cells, const int* n_sel, int n_sel_max,
                    int n_head, int kv_lora, float scale, int T, float* ctx, cudaStream_t s, bool lat_q8) {
    if (T <= 0) return;
    if (kv_lora != 512 || n_head % 16 != 0) {
        std::fprintf(stderr, "glm_batch mla_attn_wmma2: kv_lora %d / n_head %d unsupported\n", kv_lora, n_head);
        g_errors.fetch_add(1, std::memory_order_relaxed);
        return;
    }
    const dim3 grid((unsigned) T, (unsigned) (n_head / 16));
    if (mla_wmma2_arch() == 5)
        mla_attn_mfma_kernel<<<grid, 256, 0, s>>>(q_abs, lat, cells, n_sel, n_sel_max, n_head, scale, ctx, lat_q8);
    else {
        static const bool use_32h = [] {
            const char* v = std::getenv("MAYA_GLM_MLA_W2_32H");
            return v == nullptr || std::atoi(v) != 0;
        }();
        if (use_32h && lat_q8 && n_head % 32 == 0) {
            const dim3 grid32((unsigned) T, (unsigned) (n_head / 32));
            mla_attn_wmma2_32h_kernel<<<grid32, 256, 0, s>>>(q_abs, lat, cells, n_sel, n_sel_max, n_head, scale, ctx,
                                                             lat_q8);
        } else {
            mla_attn_wmma2_kernel<<<grid, 256, 0, s>>>(q_abs, lat, cells, n_sel, n_sel_max, n_head, scale, ctx, lat_q8);
        }
    }
    check("mla_attn_wmma2");
}
#endif

// the row norms take n_embd a multiple of 256 up to 32 x 256 = 8192 (kMaxEmbd); anything else is refused and counted
bool rows_shape_ok(const char* what, int n_embd) {
    if (n_embd > 0 && n_embd <= 32 * 256 && n_embd % 256 == 0) return true;
    refused(what, n_embd);
    return false;
}

void head_rows(const float *R, const float *w, float eps, int T, int n_embd,
               float *h, dpct::queue_ptr s) {
    if (T <= 0) return;
    if (!rows_shape_ok("head_rows", n_embd)) return;
    if (n_embd <= 16 * 256) {
        auto exp_props = sycl::ext::oneapi::experimental::properties{
            sycl::ext::oneapi::experimental::use_root_sync};

        s->parallel_for<dpct_kernel_name<class head_rows_kernel_1fcfe9,
                                         dpct_kernel_scalar<16>>>(
            sycl::nd_range<3>(sycl::range(1, 1, T) * sycl::range(1, 1, 256),
                              sycl::range(1, 1, 256)),
            exp_props,
            [=](sycl::nd_item<3> item_ct1) [[sycl::reqd_sub_group_size(32)]] {
                head_rows_kernel<16>(R, w, eps, n_embd, h);
            });
    } else {
        auto exp_props = sycl::ext::oneapi::experimental::properties{
            sycl::ext::oneapi::experimental::use_root_sync};

        s->parallel_for<dpct_kernel_name<class head_rows_kernel_84d17c,
                                         dpct_kernel_scalar<32>>>(
            sycl::nd_range<3>(sycl::range(1, 1, T) * sycl::range(1, 1, 256),
                              sycl::range(1, 1, 256)),
            exp_props,
            [=](sycl::nd_item<3> item_ct1) [[sycl::reqd_sub_group_size(32)]] {
                head_rows_kernel<32>(R, w, eps, n_embd, h);
            });
    }
    check("head_rows");
}

void mtp_in_rows(const float *emb, const float *h, const float *enorm,
                 const float *hnorm, float eps, int T, int n_embd, void *out16,
                 dpct::queue_ptr s) {
    if (T <= 0) return;
    if (!rows_shape_ok("mtp_in_rows", n_embd)) return;
    if (n_embd <= 16 * 256) {
        auto exp_props = sycl::ext::oneapi::experimental::properties{
            sycl::ext::oneapi::experimental::use_root_sync};
        dpct::has_capability_or_fail(s->get_device(), {sycl::aspect::fp16});

        s->parallel_for<dpct_kernel_name<class mtp_in_rows_kernel_b32270,
                                         dpct_kernel_scalar<16>>>(
            sycl::nd_range<3>(sycl::range(1, 1, T) * sycl::range(1, 1, 256),
                              sycl::range(1, 1, 256)),
            exp_props,
            [=](sycl::nd_item<3> item_ct1) [[sycl::reqd_sub_group_size(32)]] {
                mtp_in_rows_kernel<16>(emb, h, enorm, hnorm, eps, n_embd,
                                       (sycl::half *)out16);
            });
    } else {
        auto exp_props = sycl::ext::oneapi::experimental::properties{
            sycl::ext::oneapi::experimental::use_root_sync};
        dpct::has_capability_or_fail(s->get_device(), {sycl::aspect::fp16});

        s->parallel_for<dpct_kernel_name<class mtp_in_rows_kernel_6eba5a,
                                         dpct_kernel_scalar<32>>>(
            sycl::nd_range<3>(sycl::range(1, 1, T) * sycl::range(1, 1, 256),
                              sycl::range(1, 1, 256)),
            exp_props,
            [=](sycl::nd_item<3> item_ct1) [[sycl::reqd_sub_group_size(32)]] {
                mtp_in_rows_kernel<32>(emb, h, enorm, hnorm, eps, n_embd,
                                       (sycl::half *)out16);
            });
    }
    check("mtp_in_rows");
}

void rms_rows(const float *in, const float *w, float eps, int T, int n_embd,
              float *x, void *x16, dpct::queue_ptr s) {
    if (T <= 0) return;
    if (!rows_shape_ok("rms_rows", n_embd)) return;
    if (n_embd <= 16 * 256) {
        auto exp_props = sycl::ext::oneapi::experimental::properties{
            sycl::ext::oneapi::experimental::use_root_sync};
        dpct::has_capability_or_fail(s->get_device(), {sycl::aspect::fp16});

        s->parallel_for<dpct_kernel_name<class rms_rows_kernel_f8741f,
                                         dpct_kernel_scalar<16>>>(
            sycl::nd_range<3>(sycl::range(1, 1, T) * sycl::range(1, 1, 256),
                              sycl::range(1, 1, 256)),
            exp_props,
            [=](sycl::nd_item<3> item_ct1) [[sycl::reqd_sub_group_size(32)]] {
                rms_rows_kernel<16>(in, w, eps, n_embd, x, (sycl::half *)x16);
            });
    } else {
        auto exp_props = sycl::ext::oneapi::experimental::properties{
            sycl::ext::oneapi::experimental::use_root_sync};
        dpct::has_capability_or_fail(s->get_device(), {sycl::aspect::fp16});

        s->parallel_for<dpct_kernel_name<class rms_rows_kernel_3593c5,
                                         dpct_kernel_scalar<32>>>(
            sycl::nd_range<3>(sycl::range(1, 1, T) * sycl::range(1, 1, 256),
                              sycl::range(1, 1, 256)),
            exp_props,
            [=](sycl::nd_item<3> item_ct1) [[sycl::reqd_sub_group_size(32)]] {
                rms_rows_kernel<32>(in, w, eps, n_embd, x, (sycl::half *)x16);
            });
    }
    check("rms_rows");
}

void route(const float *logits, const float *bias, int n_expert, int k,
           float w_scale, bool norm_w, int T, int *ids, float *w,
           dpct::queue_ptr s) {
    if (T <= 0) return;
    {
        auto exp_props = sycl::ext::oneapi::experimental::properties{
            sycl::ext::oneapi::experimental::use_root_sync};
        dpct::has_capability_or_fail(s->get_device(), {sycl::aspect::fp64});

        s->parallel_for<dpct_kernel_name<class route_kernel_f73b54>>(
            sycl::nd_range<3>(sycl::range(1, 1, T) * sycl::range(1, 1, 256),
                              sycl::range(1, 1, 256)),
            exp_props,
            [=](sycl::nd_item<3> item_ct1) [[sycl::reqd_sub_group_size(32)]] {
                route_kernel(logits, bias, n_expert, k, w_scale, norm_w ? 1 : 0,
                             ids, w);
            });
    }
    check("route");
}

__dpct_inline__ void copy_i32_kernel(const int *__restrict__ src, int *dst,
                                     int n) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    const int i = item_ct1.get_group(2) * item_ct1.get_local_range(2) +
                  item_ct1.get_local_id(2);
    if (i < n) dst[i] = src[i];
}

void copy_i32(const int *src, int *dst, int n, dpct::queue_ptr s) {
    if (n <= 0) return;
    {
        auto exp_props = sycl::ext::oneapi::experimental::properties{
            sycl::ext::oneapi::experimental::use_root_sync};

        s->parallel_for<dpct_kernel_name<class copy_i32_kernel_7266b6>>(
            sycl::nd_range<3>(sycl::range(1, 1, nblk(n)) *
                                  sycl::range(1, 1, 256),
                              sycl::range(1, 1, 256)),
            exp_props, [=](sycl::nd_item<3> item_ct1) {
                copy_i32_kernel(src, dst, n);
            });
    }
    check("copy_i32");
}

void expert_count(const int *ids, int n, int n_expert, int *counts, int *rank,
                  dpct::queue_ptr s) {
    {
        auto exp_props = sycl::ext::oneapi::experimental::properties{
            sycl::ext::oneapi::experimental::use_root_sync};

        s->parallel_for<dpct_kernel_name<class expert_count_kernel_5ca478>>(
            sycl::nd_range<3>(sycl::range(1, 1, n_expert) *
                                  sycl::range(1, 1, 256),
                              sycl::range(1, 1, 256)),
            exp_props,
            [=](sycl::nd_item<3> item_ct1) [[sycl::reqd_sub_group_size(32)]] {
                expert_count_kernel(ids, n, counts, rank);
            });
    }
    check("expert_count");
}

void expert_scatter(const int *ids, const int *rank, const int *base, int n,
                    int k, int *row_tok, int *pos, dpct::queue_ptr s) {
    if (n <= 0) return;
    {
        auto exp_props = sycl::ext::oneapi::experimental::properties{
            sycl::ext::oneapi::experimental::use_root_sync};

        s->parallel_for<dpct_kernel_name<class expert_scatter_kernel_ab1590>>(
            sycl::nd_range<3>(sycl::range(1, 1, nblk(n)) *
                                  sycl::range(1, 1, 256),
                              sycl::range(1, 1, 256)),
            exp_props, [=](sycl::nd_item<3> item_ct1) {
                expert_scatter_kernel(ids, rank, base, n, k, row_tok, pos);
            });
    }
    check("expert_scatter");
}

void swiglu_rows(const float *gu, float *h, int rows, int n_ff, float limit,
                 dpct::queue_ptr s, int ld_h) {
    if (rows <= 0) return;
    {
        auto exp_props = sycl::ext::oneapi::experimental::properties{
            sycl::ext::oneapi::experimental::use_root_sync};

        s->submit([&](sycl::handler &cgh) {
            auto ld_h_ld_h_n_ff_ct4 = ld_h > 0 ? ld_h : n_ff;

            cgh.parallel_for<dpct_kernel_name<class swiglu_rows_kernel_50d12c>>(
                sycl::nd_range<3>(
                    sycl::range(1, 1, nblk((int64_t)rows * n_ff)) *
                        sycl::range(1, 1, 256),
                    sycl::range(1, 1, 256)),
                exp_props, [=](sycl::nd_item<3> item_ct1) {
                    swiglu_rows_kernel(gu, h, rows, n_ff, ld_h_ld_h_n_ff_ct4,
                                       limit);
                });
        });
    }
    check("swiglu_rows");
}

void swiglu_rows_h16(const float *gu, void *h16, int rows, int n_ff,
                     float limit, dpct::queue_ptr s, int ld_h) {
    if (rows <= 0) return;
    {
        auto exp_props = sycl::ext::oneapi::experimental::properties{
            sycl::ext::oneapi::experimental::use_root_sync};

        s->submit([&](sycl::handler &cgh) {
            auto ld_h_ld_h_n_ff_ct4 = ld_h > 0 ? ld_h : n_ff;

            cgh.parallel_for<
                dpct_kernel_name<class swiglu_rows_h16_kernel_2a0352>>(
                sycl::nd_range<3>(
                    sycl::range(1, 1, nblk((int64_t)rows * n_ff)) *
                        sycl::range(1, 1, 256),
                    sycl::range(1, 1, 256)),
                exp_props, [=](sycl::nd_item<3> item_ct1) {
                    swiglu_rows_h16_kernel(gu, (uint16_t *)h16, rows, n_ff,
                                           ld_h_ld_h_n_ff_ct4, limit);
                });
        });
    }
    check("swiglu_rows_h16");
}

void swiglu_f16(const float *gate, const float *up, void *h16, int64_t n,
                float limit, dpct::queue_ptr s) {
    if (n <= 0) return;
    {
        auto exp_props = sycl::ext::oneapi::experimental::properties{
            sycl::ext::oneapi::experimental::use_root_sync};
        dpct::has_capability_or_fail(s->get_device(), {sycl::aspect::fp16});

        s->parallel_for<dpct_kernel_name<class swiglu_f16_kernel_723054>>(
            sycl::nd_range<3>(sycl::range(1, 1, nblk(n)) *
                                  sycl::range(1, 1, 256),
                              sycl::range(1, 1, 256)),
            exp_props, [=](sycl::nd_item<3> item_ct1) {
                swiglu_f16_kernel(gate, up, (sycl::half *)h16, n, limit);
            });
    }
    check("swiglu_f16");
}

void moe_combine_add(const float *out, int base, int lo, int hi, const int *pos,
                     const float *w, int T, int k, int n_embd, float *ffn,
                     dpct::queue_ptr s) {
    if (T <= 0 || hi <= lo) return;
    {
        auto exp_props = sycl::ext::oneapi::experimental::properties{
            sycl::ext::oneapi::experimental::use_root_sync};

        s->parallel_for<dpct_kernel_name<class moe_combine_add_kernel_8e0da7>>(
            sycl::nd_range<3>(sycl::range(1, 1, T) * sycl::range(1, 1, 256),
                              sycl::range(1, 1, 256)),
            exp_props, [=](sycl::nd_item<3> item_ct1) {
                moe_combine_add_kernel(out, base, lo, hi, pos, w, k, n_embd,
                                       ffn);
            });
    }
    check("moe_combine_add");
}

void moe_combine(const float *out, const int *pos, const float *w,
                 const float *sh, int T, int k, int n_embd, float *ffn,
                 dpct::queue_ptr s) {
    if (T <= 0) return;
    {
        auto exp_props = sycl::ext::oneapi::experimental::properties{
            sycl::ext::oneapi::experimental::use_root_sync};

        s->parallel_for<dpct_kernel_name<class moe_combine_kernel_6781e5>>(
            sycl::nd_range<3>(sycl::range(1, 1, T) * sycl::range(1, 1, 256),
                              sycl::range(1, 1, 256)),
            exp_props, [=](sycl::nd_item<3> item_ct1) {
                moe_combine_kernel(out, pos, w, sh, k, n_embd, ffn);
            });
    }
    check("moe_combine");
}

}  // namespace maya::kernels::glmb
